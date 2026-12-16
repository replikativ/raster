;; Run with clojure -M design/v0.3/audit.clj from the repository root.
;; Count direct JVM ns dependencies only. Do not load or evaluate Raster.
(require '[clojure.edn :as edn] '[clojure.set :as set] '[clojure.java.io :as io] '[clojure.string :as str])

(defn sources [dir]
  (filter #(re-find #"\.cljc?$" (.getName %)) (file-seq (io/file dir))))

(def ports (edn/read-string (slurp "design/v0.3/ports.edn")))
(def core-files (sources "modules/raster-core/src"))
(def core-tests (sources "modules/raster-core/test"))
(def planned (mapcat :sources (:units ports)))

(defn check-set! [kind expected actual]
  (when-not (= expected actual)
    (throw (ex-info "Port inventory mismatch"
                    {:kind kind :unlisted (set/difference actual expected)
                     :missing (set/difference expected actual)}))))

(def ledger
  (let [entries (rest (str/split-lines (slurp "design/v0.3/ledger_03.tsv")))
        m (into {} (for [line entries :let [[module n] (str/split line #"\t")]]
                     [(symbol n) module]))]
    (assert (= (count entries) (count m)))
    ;; Only explicit inventory entries override the historical destinations.
    (into m (map #(vector % "core") planned))))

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

(check-set! :modules #{'raster-core}
            (set (for [dir (.listFiles (io/file "modules"))
                       :when (.isDirectory (io/file dir "src"))]
                   (symbol (.getName dir)))))

(let [files (concat core-files (sources "src"))
      declarations (into {} (map (juxt identity declared)) files)
      graph (into {} (vals declarations))
      extracted (set (map (comp first declarations) core-files))
      leaks (for [n extracted, d (graph n) :when (not (extracted d))] [n d])
      edges (for [[n deps] graph, d deps :when (not= (ledger n) (ledger d))] [n d])]
  (let [units (:units ports)
        tests (set (map (comp first declared) core-tests))
        oversized (into {} (for [f core-files :let [n (count (str/split-lines (slurp f)))]
                                 :when (> n 1500)] [(first (declarations f)) n]))]
    (when-not (and (= 'raster-core (:module ports))
                   (apply distinct? (map :owner units))
                   (every? #(and (qualified-keyword? (:owner %)) (seq (:sources %)) (seq (:tests %))) units)
                   (apply distinct? planned))
      (throw (ex-info "Each port unit needs a unique owner, sources and tests" {})))
    (when-not (= (count tests) (count core-tests))
      (throw (ex-info "Duplicate module test namespace" {})))
    (check-set! :sources (set planned) extracted)
    (check-set! :tests (set (mapcat :tests units)) tests)
    (check-set! :pending-splits (set (keys (:pending-splits ports))) (set (keys oversized)))
    (prn :extracted-units (count units) :pending-splits oversized))
  (assert (= (count files) (count graph)))
  (check-set! :repository (set (keys ledger)) (set (keys graph)))
  ;; The ledger includes future moves. Check the actual source boundary too.
  (when (seq leaks)
    (throw (ex-info "Standalone core requires external Raster namespaces" {:edges (vec leaks)})))
  (println "Standalone core:" (count extracted) "namespaces, no external Raster requires")
  (prn (frequencies (vals ledger)))
  (doseq [[[from to] pairs] (sort-by key (group-by #(mapv ledger %) edges))]
    (println from "->" to (count pairs) "edges from" (count (set (map first pairs))) "namespaces"))
  (when (= "--edges" (first *command-line-args*))
    (doseq [[n d] (sort edges)] (println (ledger n) n "->" (ledger d) d))))
