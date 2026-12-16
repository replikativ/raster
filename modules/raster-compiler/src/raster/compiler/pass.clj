(ns raster.compiler.pass
  "Closed pipelines of pure transformations over immutable facts."
  (:require [clojure.set :as set]))

(defn- contract! [ok id reason]
  (when-not ok
    (throw (ex-info "Invalid compiler pass contract" {:pass id :contract reason}))))

(defn- names? [xs]
  (and (vector? xs) (every? keyword? xs) (= (count xs) (count (set xs)))))

(defn pipeline
  "Preflight once. Each result depends conservatively on every read.
  Replacing a fact kills all its descendants, even for equal values.
  Dialect names check sequencing. Language validators are ordinary passes."
  [dialect inputs stages]
  (contract! (and (keyword? dialect) (names? inputs)) nil :inputs)
  (loop [current dialect deps (zipmap inputs (repeat #{})) seen #{} steps [] todo (seq stages)]
    (if todo
      (let [{:keys [pass from to reads options provides replaces run]
             :or {replaces []} :as stage} (first todo)
            available (set (keys deps))]
        (contract! (and (keyword? pass) (not (seen pass)) (fn? run)) pass :identity)
        (contract! (and (= current from) (keyword? to)) pass :dialect)
        (contract! (every? names? [reads options provides replaces]) pass :declarations)
        (contract! (every? available reads) pass :missing-fact)
        (contract! (and (= (set replaces) (set/intersection available (set provides)))
                        (every? (set reads) replaces)) pass :replacement)
        (let [changed (set replaces)
              stale (into #{} (for [[k ancestors] deps :when (some changed ancestors)] k))
              ;; New results are computed together. Keep dependencies on
              ;; surviving inputs, never edges to obsolete generations.
              killed (into stale changed)
              ancestors (apply set/union (set reads) (map deps reads))
              lineage (into (set/difference ancestors killed) changed)
              next-deps (merge (apply dissoc deps killed)
                               (into {} (for [k provides] [k (disj lineage k)])))]
          (recur to next-deps (conj seen pass)
                 (conj steps (assoc stage :invalidates (vec (sort (set/difference stale changed)))))
                 (next todo))))
      {:inputs inputs :steps steps})))

(defn describe [pipeline]
  (mapv #(dissoc % :run) (:steps pipeline)))

(defn run
  "Only declared inputs enter. Publish a complete result or throw.
  The optional observer receives successful deltas in execution order."
  [{:keys [inputs steps]} source opts observe]
  (contract! (every? #(contains? source %) inputs) nil :missing-input)
  (reduce
   (fn [state {:keys [pass from reads options provides invalidates run] :as step}]
     (let [delta (try
                   (let [out (run (select-keys state reads) (select-keys opts options))]
                     (contract! (and (map? out) (= (set provides) (set (keys out)))) pass :results)
                     out)
                   (catch Exception e
                     (throw (ex-info (.getMessage e) (assoc (ex-data e) :pass pass :from from) e))))]
       (when observe (observe (assoc (dissoc step :run) :facts delta)))
       (merge (apply dissoc state invalidates) delta)))
   (select-keys source inputs) steps))
