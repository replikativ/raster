(ns training-device
  "Shared resident execution experiment. One fixed-shape dense layer with
  half squared error, explicit BF16 round-to-nearest and FP32 SGD."
  (:require [checked-ad :refer [admit!]]
            [contraction-fixtures :as fixture]
            [command-plan :as plan]
            [training-plan :as training]
            [d2.owner :as memory]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.compiler.ir.kernel-artifact :as artifact]
            [raster.compiler.ir.kernel-call :as call]
            [raster.compiler.ir.kernel-launch :as launch]))

(defn spec [id dtype n]
  ;; BF16 is opaque storage in the inherited ABI. Never label it IEEE half.
  {:id id :dtype dtype :elements (if (= dtype :byte) (* 2 n) n)})

(defn operands [ir ports]
  (let [ids {0 :x 1 :weight :seed :seed}
        by-id (into {} (map (juxt :port identity)) (:operands ir))]
    (mapv #(spec (ids %) :byte (get-in by-id [% :planes 0 :elements])) ports)))

(defn entry [] (str "train_" (clojure.lang.RT/nextID)))

(defn stage [target entry inputs output threads blocks source]
  (let [slot (fn [{:keys [id dtype]} kind c-name]
               (abi/slot (symbol (name id)) kind dtype :c-name c-name
                         :alignment (if (= :byte dtype) 16 4)
                         :aliasing (when (= kind :input) :no-write-alias)))
        slots (conj (mapv #(slot %1 :input %2) inputs ["a" "b"]) (slot output :output "y"))]
    {:inputs inputs :output output
     :kernel (artifact/make
              {:kernel-name entry :target target :source source
               :abi slots :arguments (mapv :name slots)
               :launch (launch/spec {:workgroup-size [threads 1 1] :group-count [blocks 1 1]})})}))

(defn program [m k n rate contraction pointwise]
  (admit! (and (instance? Float rate) (Float/isFinite rate) (pos? rate)) :rate)
  (let [g (fixture/projection m k)
        y (contraction g n nil :y)
        dx (contraction g n 0 :dx)
        dw (contraction g n 1 :dw)
        master (spec :current :float (* m k))]
    {:round-bf16 (pointwise [master] (spec :weight :byte (* m k)) :round-bf16 rate)
     :projection y
     :residual-bf16 (pointwise [(:output y) (spec :target :float (* m n))] (spec :seed :byte (* m n))
                               :residual-bf16 rate)
     :input-gradient dx
     :weight-gradient dw
     :sgd (pointwise [master (:output dw)] (assoc master :id :next)
                     :sgd rate)}))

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

(defn- with-replays [rt stages buffers bindings options f]
  (let [arena ((:make-kernel-arena! rt))
        bind (fn [[{:keys [spans]} {:keys [reads write]} {:keys [kernel]}]]
               (call/make kernel (mapv #(buffers (first (spans %))) (conj reads write))))]
    (try
      (doseq [{:keys [kernel]} stages]
        ((:register-kernel! rt) (:kernel-name kernel) kernel arena))
      (with-all (for [placement bindings
                      [cmd stage] (map vector (get-in placement [:plan :program :commands]) stages)]
                  [placement cmd stage])
        (comp (:bind-kernel-call rt) bind) (:destroy-prepared! rt)
        (fn [calls]
          (with-all (partition (count stages) calls)
            #((:record-graph! rt) (vec %) options) (:destroy-graph! rt) f)))
      (finally ((:close-kernel-arena! rt) arena)))))

(defn- span [buffers id] [id [0 (:byte-size (buffers id))]])

(defn- invoke! [rt owner reads writes submit await placement]
  (try
    (or (memory/invoke! owner reads writes (constantly nil) (fn [_] (submit)) await placement)
        (throw (ex-info "Conflicting or stale use" {:writes writes})))
    (catch clojure.lang.ExceptionInfo e
      (when-let [op (:op (ex-data e))]
        (try ((:synchronize-async! rt)) (memory/signal! owner op :failed)
             (catch Throwable cause (.addSuppressed e cause))))
      (throw e))))

(defn- upload! [rt owner buffers id data]
  (first (invoke! rt owner [] [(span buffers id)]
                  #((:array->buffer! rt) (buffers id) data) (constantly :success) nil)))

(defn- release! [owner token]
  (admit! (memory/release! owner token) :release))

(defn- replay! [rt owner graph inputs {:keys [writes] :as placement} verify? submit-ns]
  (let [outputs (mapv first writes)]
    (zipmap outputs
            (invoke! rt owner inputs writes
                     #(let [start (System/nanoTime)
                            event ((:submit-graph! rt) graph)]
                        (vreset! submit-ns (- (System/nanoTime) start))
                        event)
                     (fn [event]
                       (try
                         (when verify?
                           (admit! (nil? (memory/reserve! owner [] writes)) :pending-write)
                           (admit! (not (memory/close! owner :dx)) :early-close))
                         ((:await-event! rt) event)
                         :success
                         (finally ((:release-event! rt) event))))
                     placement))))

(defn- snapshot [rt owner buffers leases]
  (let [data (volatile! nil)]
    (invoke! rt owner (vec (vals leases)) []
             #(vreset! data (into {} (for [id (keys leases)] [id ((:buffer->array rt) (buffers id))])))
             (constantly :success) nil)
    @data))

(defn- run-steps! [rt bindings buffers graphs {:keys [x target current]} steps checkpoints]
  (let [owner (memory/owner (update-vals buffers :byte-size))
        x-token (upload! rt owner buffers :x x)
        t-token (upload! rt owner buffers :target target)]
    (loop [i 0 master (upload! rt owner buffers :current current) snapshots {} elapsed []]
      (let [start (System/nanoTime)
            {:keys [spans] :as placement} (bindings (mod i 2))
            dest (first (spans :next))
            verify? (contains? checkpoints (inc i))
            submit-ns (volatile! nil)
            leases (replay! rt owner (graphs (mod i 2)) [master x-token t-token]
                            placement verify? submit-ns)
            elapsed (conj elapsed {:total (- (System/nanoTime) start) :submit @submit-ns})
            snapshots (if verify? (assoc snapshots (inc i) (snapshot rt owner buffers leases)) snapshots)]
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

(defn train! [rt options implementations m k n inputs steps checkpoints]
  (admit! (and (pos-int? steps) (set? checkpoints)
               (every? #(and (pos-int? %) (<= % steps)) checkpoints)) :steps)
  (let [schedule (training/schedule m k n)
        [slots stages] (layout schedule implementations)]
    (admit! (= #{:current :target :x} (set (keys inputs))) :inputs)
    (doseq [[id data] inputs]
      (admit! (and (if (= id :x) (instance? byte/1 data) (instance? float/1 data))
                   (= (alength data) (:elements (slots id)))) :inputs))
    (with-all (vals slots) #((:make-buffer rt) (:elements %) (:dtype %)) (:free-buffer! rt)
      (fn [bufs]
        (let [buffers (zipmap (map :id (vals slots)) bufs)
              bindings (placements schedule buffers)]
          (with-replays rt stages buffers bindings options #(run-steps! rt bindings buffers % inputs steps checkpoints)))))))
