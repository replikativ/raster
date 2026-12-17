(ns command-plan
  "Pure local command schedules. No artifacts, addresses or runtime handles.")

(defn- check [ok reason]
  (when-not ok (throw (ex-info "Invalid command plan" {:declined reason}))))

(defn- extent [{:keys [dtype elements] :as value}]
  (let [width ({:byte 1 :bf16 2 :float 4 :double 8 :int 4 :long 8} dtype)]
    (check (and (= #{:dtype :elements} (set (keys value))) width (pos-int? elements)
                (<= (*' width elements) Long/MAX_VALUE)) :value)
    (* width elements)))

(defn- pool-access
  "Pools are persistent storage addressed through a host-known descriptor.
  Their effects never define values. The invocation derives the exact byte
  sets from the named access function. The plan only orders the effects."
  [{:keys [values inputs commands pools access]}]
  (when (or pools access)
    (let [{:keys [function descriptor] ids :pools} access]
      (check (and (map? pools) (seq pools) (every? keyword? (keys pools))
                  (not-any? values (keys pools))
                  (= #{:function :descriptor :pools} (set (keys access)))
                  (keyword? function) (vector? ids) (= (set ids) (set (keys pools)))
                  (= (count ids) (count (distinct ids)))
                  (some #{descriptor} inputs) (= :int (get-in values [descriptor :dtype])))
             :pools)
      (update-vals pools extent))))

(defn- hazards
  "Order every pool effect after the last writer, and a writer after every
  reader since that writer. Disjointness is never assumed."
  [pools commands]
  (first
   (reduce-kv
    (fn [[deps state] i {:keys [effects]}]
      (let [[mine state]
            (reduce (fn [[mine state] [pool mode]]
                      (let [{:keys [writer readers]} (state pool)]
                        (if (= mode :write)
                          [(into mine (cond-> readers writer (conj writer)))
                           (assoc state pool {:writer i :readers []})]
                          [(cond-> mine writer (conj writer))
                           (update-in state [pool :readers] (fnil conj []) i)])))
                    [[] state] effects)]
        [(conj deps mine) state]))
    [[] (zipmap (keys pools) (repeat {}))] commands)))

(defn schedule [{:keys [values inputs commands exports pools] :as program}]
  (check (and (#{#{:values :inputs :commands :exports}
                 #{:values :inputs :commands :exports :pools :access}} (set (keys program)))
              (map? values) (every? keyword? (keys values))
              (vector? inputs) (= (count inputs) (count (distinct inputs)))
              (every? values inputs) (vector? commands) (seq commands)
              (vector? exports) (every? values exports)) :interface)
  (let [sizes (update-vals values extent)
        pool-bytes (pool-access program)
        _ (doseq [{:keys [write effects] :as cmd} commands]
            (check (and (#{#{:op :reads :write} #{:op :reads :write :effects}} (set (keys cmd)))
                        (or (nil? effects)
                            (and pools (vector? effects) (seq effects)
                                 (every? #(and (vector? %) (= 2 (count %))
                                               (contains? pools (first %))
                                               (#{:read :write} (second %))) effects)
                                 (apply distinct? (map first effects))))
                        (or (some? write) (some #(= :write (second %)) effects))) :effects))
        _ (when pools
            (let [touched (group-by first (mapcat :effects commands))]
              ;; Appended rows must be completely written before any causal read.
              (check (= (set (keys touched)) (set (keys pools))) :unused-pool)
              (doseq [[pool uses] touched
                      :let [first-mode (second (first (filter #(= pool (first %))
                                                              (mapcat :effects commands))))]]
                (check (or (= :write first-mode) (not-any? #(= :write (second %)) uses))
                       :read-before-write))))
        pool-deps (if pools (hazards pools commands) (vec (repeat (count commands) [])))
        [producers waits sinks]
        (reduce-kv
         (fn [[defined waits sinks] i {:keys [op reads write] :as cmd}]
           (check (and (keyword? op) (vector? reads) (every? #(contains? defined %) reads)
                       (or (nil? write)
                           (and (values write) (not (contains? defined write))))) :flow)
           (let [deps (vec (distinct (concat (keep defined reads) (pool-deps i))))]
             [(cond-> defined write (assoc write i)) (conj waits deps)
              (conj (reduce disj sinks deps) i)]))
         [(zipmap inputs (repeat nil)) [] (sorted-set)] commands)]
    (check (= (set (keys producers)) (set (keys values))) :coverage)
    (cond-> {:program program :bytes sizes :waits waits :sinks (vec sinks)
             :writes (filterv some? (mapv :write commands))}
      pools (assoc :pool-bytes pool-bytes))))

(defn verify! [program candidate]
  (check (= (schedule program) candidate) :stale-plan)
  candidate)

(defn bind
  "Bind named slots to [root byte-offset] within [generation capacity] roots.
  The first subset permits shared reads and disjoint writes only. A pool
  occupies its whole root exclusively and carries no direct span."
  [program candidate roots views]
  (let [{:keys [bytes writes pool-bytes]} (verify! program candidate)
        _ (check (= (set (concat (keys bytes) (keys pool-bytes))) (set (keys views))) :views)
        pool-roots (into {}
                         (for [[id size] pool-bytes
                               :let [[root start :as view] (views id)
                                     [generation capacity :as spec] (roots root)]]
                           (do (check (and (vector? view) (= 2 (count view)) (= 0 start)
                                           (vector? spec) (= 2 (count spec))
                                           (nat-int? generation) (= size capacity)) :pool-range)
                               [id root])))
        _ (check (or (empty? pool-roots) (apply distinct? (vals pool-roots))) :pool-alias)
        spans (into {}
                    (for [[id size] bytes
                          :let [[root start :as view] (views id)
                                [generation capacity :as spec] (roots root)]]
                      (do (check (and (vector? view) (= 2 (count view))
                                      (not (some #{root} (vals pool-roots)))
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
    (cond-> {:plan candidate :roots roots :spans spans
             :reads (mapv spans (:inputs program)) :writes (mapv spans writes)}
      pool-bytes (assoc :pools pool-roots))))

(defn interpret
  "Sequential value interpreter. Implementations are supplied separately.
  Pool programs need an effectful interpreter and are declined here."
  [program candidate operations arguments]
  (verify! program candidate)
  (check (not (:pools program)) :pool-interpretation)
  (check (= (set (:inputs program)) (set (keys arguments))) :arguments)
  (let [result (reduce (fn [env {:keys [reads write op]}]
                         (assoc env write (apply (operations op) (map env reads))))
                       arguments (:commands program))]
    (select-keys result (:exports program))))
