(ns contraction-cuda
  "A restricted SM80+ target for the projected-sum experiment."
  (:require [checked-ad :refer [admit!]] [joint-contraction :as c]))

(def mma-policy
  {:sum-policy :unordered :product :mma-bf16-f32 :accumulator :float})

(defn- matrix [{:keys [extents reduce operands result dtype]}]
  (admit! (and (= dtype :float) (every? #(= :bf16 (:encoding %)) operands)) :precision)
  (admit! (and (= 3 (count extents)) (= [2] reduce)) :axes)
  (let [[n m k] extents
        by-stride (into {} (map (juxt :strides :port)) operands)
        w (by-stride [0 k 1]) x (by-stride [k 0 1])]
    (admit! (and w x (= [1 n 0] result)) :strides)
    (admit! (and (zero? (rem m 16)) (zero? (rem k 32)) (#{8 16 24 32} n)
                 (<= (max (*' m k) (*' n k) (*' m n)) Integer/MAX_VALUE)) :fragment)
    {:ports [w x] :shape [m n k]}))

(defn- schedule [{[m n k] :shape :as matrix}
                 {:keys [sm warp-size max-threads max-shared max-grid]}]
  (admit! (and (every? pos-int? [sm warp-size max-threads max-shared max-grid])
               (>= sm 80) (= warp-size 32)) :device)
  ;; Prefer the smallest row tile and four stripes. Permit fewer warps
  ;; under a resource limit and larger row tiles under a grid limit.
  (or (first
       (for [rows [16 32 64] warps [4 2 1]
             :let [blocks (quot m rows) threads (* warp-size warps)
                   shared (* 4 rows n warps)]
             :when (and (zero? (rem m rows)) (<= blocks max-grid)
                        (<= threads max-threads) (<= shared max-shared))]
         (assoc matrix :blocks blocks :threads threads :shared-bytes shared
                :rows rows :warps warps :unroll 2
                :fragments (vec (for [r (range 0 rows 16) col (range 0 n 8)] [r col]))
                :stripe-elements 32 :stripe-step (* 32 warps) :extent k)))
      (admit! false :resources)))

(defn plan [graph {:keys [lanes ports arithmetic device] :as request}]
  (admit! (= #{:lanes :ports :arithmetic :device} (set (keys request))) :request)
  (admit! (= mma-policy arithmetic) :arithmetic)
  (let [ir (c/bind-batch (c/recover graph) lanes ports)]
    {:ir ir :arithmetic arithmetic :schedule (schedule (matrix ir) device)}))

(defn- emit! [{[m n k] :shape :keys [rows fragments warps unroll stripe-elements stripe-step]}]
  ;; Four threads cover a stripe. Each uint4 holds eight BF16 elements.
  (let [pitch (quot k 8)
        load-row (fn [name ptr row]
                   (println (str "uint4 " name "=" ptr "[(" row ")*" pitch "+v];")))]
    (println (str "extern \"C\" __global__ void warp_dot(const uint4* __restrict__ w,
 const uint4* __restrict__ x, float* y){
 int lane=threadIdx.x%32, warp=threadIdx.x/32, row=blockIdx.x*" rows "+lane/4;
 float acc[" (count fragments) "][4]={};
 #pragma unroll " unroll "
 for(int v=warp*" (quot stripe-elements 8) "+lane%4; v<" pitch "; v+=" (quot stripe-step 8) "){"))
    (doseq [col (distinct (map second fragments))]
      (load-row (str "x" col) "x" (str "lane/4+" col)))
    (doseq [r (distinct (map first fragments))]
      (doseq [offset [r (+ r 8)]]
        (load-row (str "w" offset) "w" (str "row+" offset))))
    (doseq [[i [r col]] (map-indexed vector fragments)
            [a b] [["x" "y"] ["z" "w"]]]
      (println (str "mma(acc[" i "],w" r "." a ",w" (+ r 8) "." a
                    ",w" r "." b ",w" (+ r 8) "." b ",x" col "." a ",x" col "." b ");")))
    (println (str "}\n__shared__ float tmp[" warps "][" (* rows n) "];"))
    (doseq [[i [r col]] (map-indexed vector fragments) j (range 4)]
      (println (str "tmp[warp][(lane/4+" (+ r (* 8 (quot j 2))) ")*" n
                    "+2*(lane%4)+" (+ col (mod j 2)) "]=acc[" i "][" j "];")))
    (println (str "__syncthreads();
 for(int i=threadIdx.x;i<" (* rows n) ";i+=blockDim.x){
   float p=0;
   #pragma unroll
   for(int j=0;j<" warps ";j++) p+=tmp[j][i];
   y[blockIdx.x*" (* rows n) "+i]=p;
 }
}"))))

(defn compile-graph [graph request]
  ;; Emit only from freshly derived facts. The launch harness links the MMA primitive.
  (let [{:keys [schedule] :as checked} (plan graph request)]
    (assoc checked :source (with-out-str (emit! schedule)))))
