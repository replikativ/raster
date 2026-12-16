(ns checked-coverage
  "Deterministic structural audit. No numerical body invocation."
  (:require [raster.core :as core]
            [raster.compiler.core.inference :as inf]))

(load-file "design/v0.3/checked_frontend.clj")
(require '[checked-frontend :as b])

(def corpus '[raster.numeric raster.math raster.arrays raster.random raster.sci.special
              raster.ode.core raster.linalg.core raster.dl.array-ops raster.dp5-fixture])
(doseq [n corpus] (require n))

(defn sample [n]
  (let [vs (vec (sort-by (comp str :name meta)
                         (filter #(::core/deftm (meta %)) (vals (ns-interns n)))))
        k (min 12 (count vs))]
    (mapv #(nth vs (quot (* % (count vs)) k)) (range k))))

(defn children [node]
  (mapcat (fn [k] (let [x (get node k)] (if (vector? x) x [x]))) (:children node)))

(defn audit [v]
  (let [observations (volatile! {})]
    (try
      (let [ast (b/checked v)
            nodes (filter map? (tree-seq map? children ast))
            calls (filter #(= :invoke (:op %)) nodes)
            hosts (filter #(#{:instance-call :static-call} (:op %)) nodes)
            binds (filter #(and (= :binding (:op %)) (#{:let :loop} (:local %))) nodes)]
        (vreset! observations
                 {:checked 1 :bindings (count binds)
                  :binding-tags (count (filter inf/checked-node-tag binds))
                  :hosts (count hosts)
                  :host-tags (count (filter inf/checked-node-tag hosts))
                  :host-args (count (mapcat :args hosts))
                  :host-arg-tags (count (filter inf/checked-node-tag (mapcat :args hosts)))
                  :calls (count calls) :var-callees (count (filter #(= :var (get-in % [:fn :op])) calls))
                  :unanalyzed (count (filter #(= :unanalyzed (get-in % [:fn :op])) calls))})
        (let [program (b/import-region ast)]
          (vswap! observations assoc :imported 1)
          (b/specialize (b/verify-abi program (meta v)))
          (assoc @observations :status :selected :selected 1)))
      (catch clojure.lang.ExceptionInfo ex
        (let [{:keys [declined op]} (ex-data ex)]
          (when-not declined (throw ex))
          (assoc @observations :status [declined op]))))))

(doseq [n corpus]
  (let [rows (mapv (fn [v]
                     (let [r (audit v)] (prn :method (symbol v) r) r)) (sample n))]
    (prn :summary n (count rows) (apply merge-with + {} (map #(dissoc % :status) rows))
         (frequencies (map :status rows)))
    (flush)))
(shutdown-agents)
