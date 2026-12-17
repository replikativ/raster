(ns command-plan
  "Pure local command schedules. No artifacts, addresses or runtime handles.")

(defn- check [ok reason]
  (when-not ok (throw (ex-info "Invalid command plan" {:declined reason}))))

(defn- extent [{:keys [dtype elements] :as value}]
  (let [width ({:byte 1 :bf16 2 :float 4 :double 8 :int 4 :long 8} dtype)]
    (check (and (= #{:dtype :elements} (set (keys value))) width (pos-int? elements)
                (<= (*' width elements) Long/MAX_VALUE)) :value)
    (* width elements)))

(defn schedule [{:keys [values inputs commands exports] :as program}]
  (check (and (= #{:values :inputs :commands :exports} (set (keys program)))
              (map? values) (every? keyword? (keys values))
              (vector? inputs) (= (count inputs) (count (distinct inputs)))
              (every? values inputs) (vector? commands) (seq commands)
              (vector? exports) (every? values exports)) :interface)
  (let [sizes (update-vals values extent)
        [producers waits sinks]
        (reduce-kv
         (fn [[defined waits sinks] i {:keys [op reads write] :as cmd}]
           (check (and (= #{:op :reads :write} (set (keys cmd)))
                       (keyword? op) (vector? reads) (every? #(contains? defined %) reads)
                       (values write) (not (contains? defined write))) :flow)
           (let [deps (vec (distinct (keep defined reads)))]
             [(assoc defined write i) (conj waits deps) (conj (reduce disj sinks deps) i)]))
         [(zipmap inputs (repeat nil)) [] (sorted-set)] commands)]
    (check (= (set (keys producers)) (set (keys values))) :coverage)
    {:program program :bytes sizes :waits waits :sinks (vec sinks)
     :writes (mapv :write commands)}))

(defn verify! [program candidate]
  (check (= (schedule program) candidate) :stale-plan)
  candidate)

(defn bind
  "Bind named slots to [root byte-offset] within [generation capacity] roots.
  The first subset permits shared reads and disjoint writes only."
  [program candidate roots views]
  (let [{:keys [bytes writes]} (verify! program candidate)
        _ (check (= (set (keys bytes)) (set (keys views))) :views)
        spans (into {}
                    (for [[id size] bytes
                          :let [[root start :as view] (views id)
                                [generation capacity :as spec] (roots root)]]
                      (do (check (and (vector? view) (= 2 (count view))
                                      (vector? spec) (= 2 (count spec))
                                      (nat-int? generation) (pos-int? capacity) (nat-int? start)
                                      (zero? (rem start (quot size (get-in program [:values id :elements]))))
                                      (<= (+' start size) capacity)) :range)
                          [id [root [start (+ start size)]]])))
        written (set writes)]
    ;; Sort once per root. A read may overlap earlier reads only.
    (doseq [entries (vals (group-by (comp first val) spans))]
      (reduce (fn [[end last-write] [id [_ [lo hi]]]]
                (check (>= lo (if (written id) end last-write)) :alias)
                [(max end hi) (if (written id) hi last-write)])
              [0 0] (sort-by #(get-in (val %) [1 0]) entries)))
    {:plan candidate :roots roots :spans spans
     :reads (mapv spans (:inputs program)) :writes (mapv spans writes)}))

(defn interpret
  "Sequential value interpreter. Implementations are supplied separately."
  [program candidate operations arguments]
  (verify! program candidate)
  (check (= (set (:inputs program)) (set (keys arguments))) :arguments)
  (let [result (reduce (fn [env {:keys [reads write op]}]
                         (assoc env write (apply (operations op) (map env reads))))
                       arguments (:commands program))]
    (select-keys result (:exports program))))
