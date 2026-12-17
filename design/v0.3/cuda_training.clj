(ns cuda-training
  "Native CUDA transport experiment. One fixed-shape dense layer with
  half squared error, explicit BF16 round-to-nearest and FP32 SGD."
  (:require [clojure.java.io :as io] [clojure.string :as str]
            [checked-ad :refer [admit!]]
            [contraction-cuda :as cuda] [contraction-fixtures :as fixture]
            [command-plan :as plan]
            [training-plan :as training]
            [d2.owner :as memory]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.compiler.ir.kernel-artifact :as artifact]
            [raster.compiler.ir.kernel-call :as call]
            [raster.compiler.ir.kernel-launch :as launch]
            [raster.gpu.cuda-runtime :as cu]))

(defn device []
  (let [{[major minor] :compute-capability :keys [warp-size max-workgroup-size
                                                  max-block-dimensions shared-local-memory
                                                  max-grid-dimensions]} (cu/execution-device-info)]
    {:sm (+ (* 10 major) minor) :warp-size warp-size :max-shared shared-local-memory
     :max-threads (min max-workgroup-size (first max-block-dimensions))
     :max-grid (first max-grid-dimensions)}))

(defn- spec [id dtype n]
  ;; BF16 is opaque storage in the inherited ABI. Never label it IEEE half.
  {:id id :dtype dtype :elements (if (= dtype :byte) (* 2 n) n)})

(defn- entry [] (str "train_" (clojure.lang.RT/nextID)))

(defn- stage [entry inputs output threads blocks source]
  (let [slot (fn [{:keys [id dtype]} kind c-name]
               (abi/slot (symbol (name id)) kind dtype :c-name c-name
                         :alignment (if (= :byte dtype) 16 4)
                         :aliasing (when (= kind :input) :no-write-alias)))
        slots (conj (mapv #(slot %1 :input %2) inputs ["a" "b"]) (slot output :output "y"))]
    {:inputs inputs :output output
     :kernel (artifact/make
              {:kernel-name entry :target :cuda-c :source source
               :abi slots :arguments (mapv :name slots)
               :launch (launch/spec {:workgroup-size [threads 1 1] :group-count [blocks 1 1]})})}))

(defn- contraction [graph request port output]
  (let [entry (entry)
        options (cond-> request (some? port) (assoc :pull {:port port :seed-encoding :bf16}))
        {:keys [source schedule ir]} (cuda/compile-best graph options entry)
        {:keys [ports blocks threads shape]} schedule
        ids {0 :x 1 :weight :seed :seed}
        by-id (into {} (map (juxt :port identity)) (:operands ir))
        inputs (mapv #(spec (ids %) :byte (get-in by-id [% :planes 0 :elements])) ports)
        [m n] shape]
    (stage entry inputs (spec output :float (* m n)) threads blocks
           (str (slurp (io/resource "mma.cuh")) source))))

(defn- pointwise [inputs {:keys [elements dtype] :as output} expression]
  (let [entry (entry)
        n (if (= dtype :byte) (quot elements 2) elements)
        _ (admit! (and (<= 1 (count inputs) 2)
                       (every? #(and (= :float (:dtype %)) (= n (:elements %))) inputs)) :pointwise)
        args (mapv #(str "const float *" %) (take (count inputs) ["a" "b"]))
        signature (str/join "," (conj args (if (= dtype :byte) "unsigned short *y" "float *y")))]
    (stage entry inputs output 128 (quot (+ n 127) 128)
           (str "__device__ __forceinline__ unsigned short bf(float x){
 unsigned short y; asm(\"cvt.rn.bf16.f32 %0, %1;\" : \"=h\"(y) : \"f\"(x)); return y;
}
extern \"C\" __global__ void " entry "(" signature "){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<" n ") y[i]=" expression ";
}"))))

(defn program [m k n rate]
  (admit! (and (instance? Float rate) (Float/isFinite rate) (pos? rate)) :rate)
  (let [g (fixture/projection m k)
        request (fixture/request (device) n)
        y (contraction g request nil :y)
        dx (contraction g request 0 :dx)
        dw (contraction g request 1 :dw)
        master (spec :current :float (* m k))]
    {:round-bf16 (pointwise [master] (spec :weight :byte (* m k)) "bf(a[i])")
     :projection y
     :residual-bf16 (pointwise [(:output y) (spec :target :float (* m n))] (spec :seed :byte (* m n))
                               "bf(__fsub_rn(a[i],b[i]))")
     :input-gradient dx
     :weight-gradient dw
     :sgd (pointwise [master (:output dw)] (assoc master :id :next)
                     (str "__fsub_rn(a[i],__fmul_rn(" rate "f,b[i]))"))}))

(defn- with-all [xs acquire release f]
  (letfn [(step [todo held]
            (if-let [xs (seq todo)]
              (let [v (acquire (first xs))]
                (try (step (rest xs) (conj held v)) (finally (release v))))
              (f held)))]
    (step xs [])))

(defn- layout [schedule implementations]
  (let [{:keys [values commands]} (:program schedule)
        slots (into {} (for [[id {:keys [dtype elements]}] values]
                         [id (spec id (if (= dtype :bf16) :byte dtype) elements)]))
        stages (mapv (fn [{:keys [op reads write]}]
                       (let [{:keys [inputs output] :as stage} (implementations op)]
                         (admit! (and (= (mapv slots reads) inputs) (= (slots write) output)) :binding)
                         stage))
                     commands)]
    [slots stages]))

(defn- placements [schedule buffers]
  (let [roots (update-vals buffers #(vector 0 (:byte-size %)))
        views (into {} (map (fn [id] [id [id 0]]) (keys buffers)))]
    (admit! (= (:bytes schedule) (update-vals buffers :byte-size)) :extent)
    (mapv #(plan/bind (:program schedule) schedule roots %)
          [views (assoc views :current [:next 0] :next [:current 0])])))

(defn- with-replays [stages buffers bindings mode f]
  (let [arena (cu/make-kernel-arena!)
        bind (fn [[{:keys [spans]} {:keys [reads write]} {:keys [kernel]}]]
               (call/make kernel (mapv #(buffers (first (spans %))) (conj reads write))))]
    (try
      (doseq [{:keys [kernel]} stages]
        (cu/register-kernel! (:kernel-name kernel) kernel arena))
      (with-all (for [placement bindings
                      [cmd stage] (map vector (get-in placement [:plan :program :commands]) stages)]
                  [placement cmd stage])
        (comp cu/bind-kernel-call bind) cu/destroy-prepared!
        (fn [calls]
          (with-all (partition (count stages) calls)
            #(cu/record-graph! (vec %) {:mode mode}) cu/destroy-graph! f)))
      (finally (cu/close-kernel-arena! arena)))))

(defn- span [buffers id] [id [0 (:byte-size (buffers id))]])

(defn- invoke! [owner reads writes submit await placement]
  (try
    (or (memory/invoke! owner reads writes (constantly nil) (fn [_] (submit)) await placement)
        (throw (ex-info "Conflicting or stale use" {:writes writes})))
    (catch clojure.lang.ExceptionInfo e
      (when-let [op (:op (ex-data e))]
        (try (cu/synchronize-async!) (memory/signal! owner op :failed)
             (catch Throwable cause (.addSuppressed e cause))))
      (throw e))))

(defn- upload! [owner buffers id data]
  (first (invoke! owner [] [(span buffers id)]
                  #(cu/array->buffer! (buffers id) data) (constantly :success) nil)))

(defn- release! [owner token]
  (admit! (memory/release! owner token) :release))

(defn- replay! [owner graph inputs {:keys [writes] :as placement} verify? submit-ns]
  (let [outputs (mapv first writes)]
    (zipmap outputs
            (invoke! owner inputs writes
                     #(let [start (System/nanoTime)
                            event (cu/submit-graph! graph)]
                        (vreset! submit-ns (- (System/nanoTime) start))
                        event)
                     (fn [event]
                       (try
                         (when verify?
                           (admit! (nil? (memory/reserve! owner [] writes)) :pending-write)
                           (admit! (not (memory/close! owner :dx)) :early-close))
                         (cu/await-event! event)
                         :success
                         (finally (cu/release-event! event))))
                     placement))))

(defn- snapshot [owner buffers leases]
  (let [data (volatile! nil)]
    (invoke! owner (vec (vals leases)) []
             #(vreset! data (into {} (for [id (keys leases)] [id (cu/buffer->array (buffers id))])))
             (constantly :success) nil)
    @data))

(defn- run-steps! [bindings buffers graphs {:keys [x target current]} steps checkpoints]
  (let [owner (memory/owner (update-vals buffers :byte-size))
        x-token (upload! owner buffers :x x)
        t-token (upload! owner buffers :target target)]
    (loop [i 0 master (upload! owner buffers :current current) snapshots {} elapsed []]
      (let [start (System/nanoTime)
            {:keys [spans] :as placement} (bindings (mod i 2))
            dest (first (spans :next))
            verify? (contains? checkpoints (inc i))
            submit-ns (volatile! nil)
            leases (replay! owner (graphs (mod i 2)) [master x-token t-token]
                            placement verify? submit-ns)
            elapsed (conj elapsed {:total (- (System/nanoTime) start) :submit @submit-ns})
            snapshots (if verify? (assoc snapshots (inc i) (snapshot owner buffers leases)) snapshots)]
        (release! owner master)
        (doseq [id (keys leases) :when (not= id dest)] (release! owner (leases id)))
        (when verify?
          (admit! (nil? (memory/reserve! owner [master] [])) :stale-read)
          (admit! (nil? (memory/reserve! owner [] [(span buffers dest)])) :live-weight))
        (if (< (inc i) steps)
          (recur (inc i) (leases dest) snapshots elapsed)
          (do
            (doseq [t [x-token t-token (leases dest)]] (release! owner t))
            (doseq [id (keys buffers)] (admit! (memory/close! owner id) :close))
            (with-meta snapshots {:replay-ns elapsed})))))))

(defn train!
  "Synchronous fixed-batch probe. Return selected post-update snapshots.
  :current and :target are FP32, :x is little-endian BF16 byte storage.
  :replay-ns measures submission and the enclosing reserve-to-publish interval."
  ([m k n rate inputs steps checkpoints] (train! m k n rate inputs steps checkpoints :ordered))
  ([m k n rate inputs steps checkpoints mode]
   (admit! (and (pos-int? steps) (set? checkpoints)
                (every? #(and (pos-int? %) (<= % steps)) checkpoints)) :steps)
   (let [schedule (training/schedule m k n)
         [slots stages] (layout schedule (program m k n rate))]
     (admit! (= #{:current :target :x} (set (keys inputs))) :inputs)
     (doseq [[id data] inputs]
       (admit! (and (if (= id :x) (instance? byte/1 data) (instance? float/1 data))
                    (= (alength data) (:elements (slots id)))) :inputs))
     (with-all (vals slots) #(cu/make-buffer (:elements %) (:dtype %)) cu/free-buffer!
       (fn [bufs]
         (let [buffers (zipmap (map :id (vals slots)) bufs)
               bindings (placements schedule buffers)]
           (with-replays stages buffers bindings mode #(run-steps! bindings buffers % inputs steps checkpoints))))))))
