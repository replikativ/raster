(ns training-device
  "Shared resident execution experiment. One fixed-shape dense layer with
  half squared error, explicit BF16 round-to-nearest and FP32 SGD."
  (:require [checked-ad :refer [admit!]]
            [contraction-fixtures :as fixture]
            [command-plan :as plan]
            [training-plan :as training]
            [raster.runtime.owner :as memory]
            [command-device :refer [spec stage entry with-all layout with-replays
                                    span invoke! upload! release!]]))

(defn operands [ir ports]
  (let [ids {0 :x 1 :weight :seed :seed}
        by-id (into {} (map (juxt :port identity)) (:operands ir))]
    (mapv #(spec (ids %) :byte (get-in by-id [% :planes 0 :elements])) ports)))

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

(defn- placements [schedule buffers]
  (let [roots (update-vals buffers #(vector 0 (:byte-size %)))
        views (into {} (map (fn [id] [id [id 0]]) (keys buffers)))]
    (admit! (= (:bytes schedule) (update-vals buffers :byte-size)) :extent)
    (mapv #(plan/bind (:program schedule) schedule roots %)
          [views (assoc views :current [:next 0] :next [:current 0])])))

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
