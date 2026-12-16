;; Run with clojure -M design/v0.3/audit.clj from the repository root.
;; Count direct JVM ns dependencies only. Do not load or evaluate Raster.
(require '[clojure.java.io :as io] '[clojure.string :as str])

(def core-files
  (filter #(re-find #"\.cljc?$" (.getName %)) (file-seq (io/file "modules/raster-core/src"))))

(def ledger
  (let [entries (rest (str/split-lines (slurp "design/v0.3/ledger_03.tsv")))
        m (into {} (for [line entries :let [[module n] (str/split line #"\t")]]
                     [(symbol n) module]))]
    (assert (= (count entries) (count m)))
    ;; The historical ledger stays fixed. Current module ownership overrides
    ;; proposed destinations and includes newly extracted namespaces.
    (into m (for [file core-files]
              (with-open [r (java.io.PushbackReader. (io/reader file))]
                (binding [*read-eval* false] [(second (read r)) "core"]))))))

(defn declared [file]
  (with-open [r (java.io.PushbackReader. (io/reader file))]
    (binding [*read-eval* false]
      (let [[op n & clauses] (read {:read-cond :allow :features #{:clj}} r)]
        (when-not (= 'ns op) (throw (ex-info "Expected ns" {:file file})))
        [n (set (for [c clauses :when (and (seq? c) (#{:require :use} (first c)))
                      spec (rest c) :when (not (keyword? spec))
                      :let [target (if (symbol? spec) spec (first spec))]
                      :when (str/starts-with? (str target) "raster.")]
                  (do
                    (when (or (not (contains? ledger target))
                              (and (sequential? spec) (sequential? (second spec))))
                      (throw (ex-info "Unknown namespace or prefix" {:ns n :spec spec})))
                    target)))]))))

(let [files (filter #(re-find #"\.cljc?$" (.getName %)) (concat core-files (file-seq (io/file "src"))))
      graph (into {} (map declared files))
      edges (for [[n deps] graph, d deps :when (not= (ledger n) (ledger d))] [n d])]
  (assert (= (count files) (count graph)))
  (assert (= (set (keys graph)) (set (keys ledger))))
  (prn (frequencies (vals ledger)))
  (doseq [[[from to] pairs] (sort-by key (group-by #(mapv ledger %) edges))]
    (println from "->" to (count pairs) "edges from" (count (set (map first pairs))) "namespaces"))
  (when (= "--edges" (first *command-line-args*))
    (doseq [[n d] (sort edges)] (println (ledger n) n "->" (ledger d) d))))
