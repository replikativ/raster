(ns raster.compiler.passes.workspace
  "Where the values of a device schedule live, and which launches run, for one
  binding of its sizes. Arrays that the caller gives or gets have buffers of their
  own. Every other value has a place in one workspace, which two values share
  when no launch needs both. `verify!` computes again what follows from the
  program, its module, the sizes and the cut, and replays the launches to check
  the places."
  (:require [raster.compiler.passes.launch :as launch]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.input-storage :as storage]
            [raster.compiler.passes.schedule :as schedule]))

(def ^:private alignment 64)

(defn- aligned [bytes] (* alignment (quot (+ bytes (dec alignment)) alignment)))

(defn- accesses
  "What a kernel reads and what it writes, as names of values."
  [{:keys [parameters]}]
  {:reads (vec (for [{:keys [name kind]} parameters :when (#{:input :inout} kind)] name))
   :writes (vec (for [{:keys [name kind]} parameters :when (#{:output :inout} kind)] name))})

(defn- lives
  "[first last] launch of each value of `names`: from its writer to its last reader."
  [names launches]
  (reduce (fn [lives [i launch]]
            (let [{:keys [reads writes]} (accesses launch)]
              (reduce (fn [lives x] (if (names x) (update lives x (fn [[from]] [(or from i) i])) lives))
                      lives (concat writes reads))))
          {} (map-indexed vector launches)))

(defn- pack
  "The lowest free place for each value, largest first. Returns [offsets size]."
  [lives bytes]
  (reduce (fn [[offsets size] x]
            (let [[from to] (lives x) n (bytes x)
                  taken (sort (for [[y at] offsets :let [[f t] (lives y)] :when (and (<= f to) (<= from t))] [at (+ at (bytes y))]))
                  at (reduce (fn [at [lo hi]] (if (<= (+ at n) lo) (reduced at) (max at hi))) 0 taken)]
              [(assoc offsets x at) (max size (+ at n))]))
          [{} 0] (sort-by (juxt (comp - bytes) lives str) (keys lives))))

(defn own-outputs
  "Distinct buffer outputs that neither alias inputs nor write into them."
  ([program] (own-outputs program nil))
  ([[_ {:keys [inputs destinations]} _ outputs :as program] resident-scalars]
   (let [schedule {:program program :resident-scalars resident-scalars}]
     (into [] (comp (distinct) (filter #(launch/buffer? schedule %))
                    (remove (into (set inputs) (keys destinations)))) outputs))))

(defn- derived
  "The part of a plan that is no choice: all but the places."
  [{:keys [program values resident-scalars input-storage]} {:keys [kernels]} sizes cut]
  (let [[_ {:keys [inputs]}] program
        size #(get sizes % %)
        elements (fn [{:keys [elements]}]
                   (if (= :blocks (first elements))
                     (:groups (launch/sizes {:kind :blocks} (schedule/units size (second elements)) cut))
                     (reduce *' (map size elements))))
        own (own-outputs program resident-scalars)]
    {:launches (into [] (comp (map (fn [{:keys [extent] :as k}] (merge k (launch/sizes k (schedule/units size extent) cut))))
                              (filter (comp pos? :groups)))
                     kernels)
     :bytes (merge (update-vals values (fn [v] (* (elements v) (ir/element-bytes (:dtype v)))))
                   (into {} (for [[x encoding] input-storage]
                              [x (storage/byte-count encoding (get-in (second program) [:values x]))])))
     :outputs own
     :outside (into (set inputs) own)}))

(defn verify!
  "The plan, if it computes the outputs of the schedule. Its launches, with their
  groups and numbers, and the bytes of each value are those of the module for
  these sizes and this cut, whose width is that of the module. Each
  launch, and the caller after the last one, reads only what an input holds or
  what the last writer of these bytes put there. No launch writes bytes of
  another value that it uses."
  [{:keys [launches offsets workspace bytes outside] :as plan} {:keys [program] :as schedule} {:keys [width] :as module} sizes cut]
  (let [[_ {:keys [inputs destinations]} _ outputs] program
        fail! (fn [reason x] (throw (ex-info "Invalid workspace" {:reason reason :value x})))
        _ (when-not (= width (:width cut)) (fail! :width [width (:width cut)]))
        _ (when-not (= (:kernels module) (launch/kernels schedule width)) (fail! :kernels (:kernels module)))
        _ (doseq [[k x] (derived schedule module sizes cut) :when (not= x (plan k))] (fail! k (plan k)))
        span (fn [x] [(offsets x) (+ (offsets x) (bytes x))])
        meet? (fn [x y] (when (and (offsets x) (offsets y))
                          (let [[a b] (span x) [c d] (span y)] (< (max a c) (min b d)))))
        check-reads! (fn [live xs] (doseq [x xs] (when-not (or (live x) (zero? (bytes x))) (fail! :lost x))))]
    (doseq [[x at] offsets]
      (when-not (and (zero? (rem at alignment)) (<= 0 at (+ at (bytes x)) workspace)) (fail! :range x)))
    (let [live (reduce (fn [live launch]
                         (let [{:keys [reads writes]} (accesses launch)]
                           (doseq [x (concat reads writes) :when (not (or (offsets x) (outside x)))] (fail! :no-place x))
                           (check-reads! live reads)
                           (doseq [x writes y (concat reads writes) :when (and (not= x y) (meet? x y))] (fail! :overlap [x y]))
                           (into (into #{} (remove (fn [y] (some #(meet? % y) writes))) live) writes)))
                       (set inputs) launches)]
      (check-reads! live (map #(get destinations % %) outputs)))
    plan))

(defn plan
  "The plan of a schedule and its module (`kernel/module`) for `sizes`, a map from
  each size of the program to a number, and a `cut` (`schedule/blocks`) of the width of the module:
  :launches   the kernels that run, each with its :groups and :numbers,
  :bytes      of every value,
  :outputs    the array outputs with a buffer of their own, each once,
  :outside    these and the inputs,
  :workspace  the bytes of the workspace, and :offsets the values in it."
  [{:keys [program] :as schedule} {:keys [kernels] :as module} sizes cut]
  (let [[_ _ _ outputs] program
        {:keys [launches bytes outside] :as derived} (derived schedule module sizes cut)
        inside (into #{} (comp (mapcat (comp :writes accesses)) (remove outside)) kernels)
        ;; A scalar output is read once more, after the last launch.
        launches* (conj launches {:parameters (for [x (distinct outputs) :when (inside x)] {:name x :kind :input})})
        room (update-vals bytes aligned)
        [offsets workspace] (pack (lives inside launches*) room)]
    (verify! (assoc derived :offsets offsets :workspace workspace) schedule module sizes cut)))
