(ns contraction-cuda
  "A restricted SM80+ target for the projected-sum experiment."
  (:require [checked-ad :refer [admit!]] [joint-contraction :as c]))

(def mma-policy
  {:sum-policy :unordered :product :mma-bf16-f32 :accumulator :float})

(defn- matrix [{:keys [extents operands result dtype] axes :reduce}]
  (admit! (and (= dtype :float) (every? #(= :bf16 (:encoding %)) operands)) :precision)
  (admit! (and (= 3 (count extents)) (= 1 (count axes))) :axes)
  (let [r (first axes)
        [j i] (sort-by result (remove #{r} (range 3)))
        [m n k] (mapv extents [i j r])
        side (fn [outer inner extent]
               (let [arg (first (filter #(zero? (get-in % [:strides inner])) operands))
                     strides (when arg (mapv (:strides arg) [outer r]))]
                 (admit! (or (= [k 1] strides) (= [1 extent] strides)) :strides)
                 {:port (:port arg) :transposed? (not= [k 1] strides)}))]
    (admit! (= [n 1 0] (mapv result [i j r])) :strides)
    (admit! (<= (max (*' m k) (*' n k) (*' m n)) Integer/MAX_VALUE) :index-range)
    (let [args [(side i j m) (side j i n)]]
      {:ports (mapv :port args) :transpose (mapv :transposed? args) :shape [m n k]})))

(defn- tile [{[m n k] :shape :as matrix}
             {:keys [sm warp-size max-threads max-shared max-grid]}]
  (admit! (and (every? pos-int? [sm warp-size max-threads max-shared max-grid])
               (>= sm 80) (= warp-size 32)) :device)
  (admit! (and (zero? (rem m 16)) (zero? (rem k 8)) (zero? (rem n 8))) :fragment)
  (or (first
       (for [cols [32 24 16 8] :when (zero? (rem n cols))
             rows (if (every? true? (:transpose matrix)) [32 16 64] [16 32 64])
             warps [4 2 1]
             :let [blocks (* (quot m rows) (quot n cols)) threads (* warp-size warps)
                   shared (* 4 rows cols warps)]
             :when (and (<= warps (quot (+ k 31) 32)) (zero? (rem m rows)) (<= blocks max-grid)
                        (<= threads max-threads) (<= shared max-shared))]
         (assoc matrix :blocks blocks :threads threads :shared-bytes shared
                :rows rows :cols cols :warps warps :unroll 2
                :fragments (vec (for [r (range 0 rows 16) col (range 0 cols 8)] [r col]))
                :padded-k (* 32 (quot (+ k 31) 32)) :stripe-elements 32 :stripe-step (* 32 warps) :extent k)))
      (admit! false :resources)))

(defn- schedule [{[m n k] :shape :as matrix} device]
  ;; When only the other orientation fits a 16x8 instruction, exchange
  ;; A and B locally. Preserve the original ABI and transpose the stores.
  (if (and (= 8 (rem m 16)) (zero? (rem n 16)))
    (assoc (tile (assoc matrix :shape [n m k]) device)
           :shape [m n k] :swap? true)
    (tile matrix device)))

(defn- analyze [graph {:keys [lanes ports arithmetic pull] :as request}]
  (admit! (= (cond-> #{:lanes :ports :arithmetic :device} pull (conj :pull))
             (set (keys request))) :request)
  (admit! (= mma-policy arithmetic) :arithmetic)
  (when pull
    (admit! (and (map? pull) (= #{:port :seed-encoding} (set (keys pull)))) :pull)
    ;; Gradients are for logical BF16 operands. No quantizer derivative.
    (admit! (every? #(= :bf16 (:encoding %)) (vals ports)) :precision))
  (let [ir (cond-> (c/bind-batch (c/recover graph) lanes ports)
             pull (c/pullback (:port pull) (:seed-encoding pull)))]
    {:ir ir :arithmetic arithmetic :matrix (matrix ir)}))

(defn plan [graph request]
  (let [{:keys [matrix] :as a} (analyze graph request)]
    (assoc (dissoc a :matrix) :schedule (schedule matrix (:device request)))))

(defn- load-tile! [ptr base extent tile pitch transposed?]
  ;; For a transposed axis read adjacent pairs across the outer dimension.
  ;; Group four pairs per thread on complete 32-element tiles. This
  ;; permutes the outer coordinates, inverted by local-index below.
  (let [wide? (and transposed? (= tile 32))
        fields ["x" "y" "z" "w"]
        ;; Mask loads only. All 32 lanes execute movmatrix and MMA.
        guard (fn [expr zero]
                (if (zero? (rem pitch 4))
                  expr
                  (str "(" (if transposed? "v/4*4+lane/8" "v") "<" pitch "?"
                       expr ":" zero ")")))]
    (doseq [offset (range 0 tile 8)]
      (if transposed?
        (println (str "uint4 " ptr offset ";"))
        (println (str "uint4 " ptr offset "="
                      (guard (str ptr "[(" base "+lane/4+" offset ")*" pitch "+v]")
                             "make_uint4(0,0,0,0)") ";"))))
    (when transposed?
      (doseq [i (range 4)]
        (let [inner (str "(v/4*32+lane/8*8+lane/4%2+" (* 2 i) ")")]
          (when wide?
            (println (str "uint4 " ptr "v" i "="
                          (guard (str ptr "[" inner "*" (quot extent 8) "+" base "/8+lane%4]")
                                 "make_uint4(0,0,0,0)") ";")))
          (doseq [offset (range 0 tile 8)]
            (let [value (if wide?
                          (str ptr "v" i "." (fields (quot offset 8)))
                          (guard (str ptr "[" inner "*" (quot extent 2) "+(" base "+" offset ")/2+lane%4]")
                                 "0u"))]
              (println (str "asm(\"movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\" : \"=r\"("
                            ptr offset "." (fields i) ") : \"r\"(" value "));")))))))))

(defn- local-index [coord tile transposed?]
  (if (and transposed? (= tile 32))
    (str "((" coord "%8/2)*8+(" coord "/8)*2+" coord "%2)")
    coord))

(defn- emit! [entry {:keys [shape transpose padded-k swap? rows cols fragments warps unroll
                      stripe-elements stripe-step]}]
  (let [[m n k] shape
        [height width] (if swap? [n m] [m n])
        orient #(if swap? (reverse %) %)
        [ta tb] (orient transpose)
        pitch (quot k 8) tiles (quot width cols)
        param (fn [name t size]
                (str "const " (if (and t (not= size 32)) "unsigned" "uint4") "* __restrict__ " name))
        [left right] (orient ["a" "b"])
        [a b] (orient [(param left ta rows) (param right tb cols)])]
    (println (str "extern \"C\" __global__ void " entry "(" a "," b ", float* y){
 const auto *w=" left ";
 const auto *x=" right ";
 int lane=threadIdx.x%32, warp=threadIdx.x/32;
 int row=blockIdx.x/" tiles "*" rows ", col=blockIdx.x%" tiles "*" cols ";
 float acc[" (count fragments) "][4]={};
 #pragma unroll " unroll "
 for(int v=warp*" (quot stripe-elements 8) "+lane%4; v<" (quot padded-k 8) "; v+=" (quot stripe-step 8) "){"))
    (load-tile! "x" "col" width cols pitch tb)
    (load-tile! "w" "row" height rows pitch ta)
    (doseq [[i [r col]] (map-indexed vector fragments)
            [a b] [["x" "y"] ["z" "w"]]]
      (println (str "mma(acc[" i "],w" r "." a ",w" (+ r 8) "." a
                    ",w" r "." b ",w" (+ r 8) "." b ",x" col "." a ",x" col "." b ");")))
    (println (str "}\n__shared__ float tmp[" warps "][" (* rows cols) "];"))
    (doseq [[i [r col]] (map-indexed vector fragments) j (range 4)]
      (println (str "tmp[warp][(lane/4+" (+ r (* 8 (quot j 2))) ")*" cols
                    "+2*(lane%4)+" (+ col (mod j 2)) "]=acc[" i "][" j "];")))
    (println (str "__syncthreads();
 for(int i=threadIdx.x;i<" (* rows cols) ";i+=blockDim.x){
   int r=i/" cols ", c=i%" cols ";
   int local=" (local-index "r" rows ta) "*" cols "+" (local-index "c" cols tb) ";
   float p=0;
   #pragma unroll
   for(int j=0;j<" warps ";j++) p+=tmp[j][local];
   y[" (if swap? "(col+c)" "(row+r)") "*" n "+" (if swap? "row+r" "col+c") "]=p;
 }
}"))))

(defn- scalar [entry {[m n k] :shape [ta tb] :transpose :as matrix}
               {:keys [max-threads max-grid]} reason]
  ;; One thread per output. No conversion of FP32 inputs to BF16.
  (let [threads (min max-threads 128)
        total (* m n)
        blocks (quot (+ total threads -1) threads)
        index (fn [t axis width]
                (if t (str "i*" width "+" axis) (str axis "*" k "+i")))]
    (admit! (<= blocks max-grid) :resources)
    {:schedule (assoc matrix :fallback reason :threads threads :blocks blocks :shared-bytes 0)
     :source (str "extern \"C\" __global__ void " entry "(const unsigned short *a,
 const unsigned short *b, float *y){
 unsigned idx=blockIdx.x*blockDim.x+threadIdx.x;
 if(idx>=" total ") return;
 int r=idx/" n ", c=idx%" n ";
 float acc=0;
 for(int i=0;i<" k ";++i){
   float x=__uint_as_float(unsigned(a[" (index ta "r" m) "])<<16);
   float z=__uint_as_float(unsigned(b[" (index tb "c" n) "])<<16);
   acc=__fadd_rn(acc,__fmul_rn(x,z));
 }
 y[idx]=acc;
}")}))

(defn compile-best
  "Within the authorized BF16 family only, allow a slower FP32 sum for
  incomplete fragments or insufficient tile resources."
  ([graph request] (compile-best graph request "warp_dot"))
  ([graph {:keys [device] :as request} entry]
   (admit! (and (string? entry) (re-matches #"[a-zA-Z_][a-zA-Z0-9_]*" entry)) :entry)
   (let [{:keys [matrix] :as a} (analyze graph request)
         compiled (try
                   (let [s (schedule matrix device)]
                     {:schedule s :source (with-out-str (emit! entry s))})
                   (catch clojure.lang.ExceptionInfo e
                     (let [reason (:declined (ex-data e))]
                       (if (#{:fragment :resources} reason)
                         (scalar entry matrix device reason)
                         (throw e)))))]
     (merge (dissoc a :matrix) compiled))))

(defn compile-graph [graph request]
  ;; Emit only from freshly derived facts. The launch harness links the MMA primitive.
  (let [{:keys [schedule] :as checked} (plan graph request)]
    (assoc checked :source (with-out-str (emit! "warp_dot" schedule)))))
