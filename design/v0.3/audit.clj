;; Run with clojure -M design/v0.3/audit.clj from the repository root.
;; Count direct JVM ns dependencies only. Do not load or evaluate Raster.
(require '[clojure.edn :as edn] '[clojure.set :as set] '[clojure.java.io :as io] '[clojure.string :as str])

(defn sources [dir]
  (filter #(re-find #"\.cljc?$" (.getName %)) (file-seq (io/file dir))))

(def ports (edn/read-string (slurp "design/v0.3/ports.edn")))
(defn module-files [module dir] (sources (str "modules/" module "/" dir)))
(defn planned [port] (mapcat :sources (:units port)))
(def inventory (into {} (map (juxt :module (comp set planned))) ports))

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
    (into m (for [port ports n (planned port)] [n (:layer port)]))))

(defn declared [file & [test-peers]]
  (with-open [r (java.io.PushbackReader. (io/reader file))]
    (binding [*read-eval* false]
      (let [[op n & clauses] (read {:read-cond :allow :features #{:clj}} r)]
        (when-not (= 'ns op) (throw (ex-info "Expected ns" {:file file})))
        [n (set (for [c clauses :when (and (seq? c) (#{:require :use} (first c)))
                      spec (rest c) :when (not (keyword? spec))
                      :let [target (if (symbol? spec) spec (first spec))]
                      :when (str/starts-with? (str target) "raster.")]
                  (do
                    (when (or (not (or (contains? ledger target) (contains? test-peers target)))
                              (and (sequential? spec) (sequential? (second spec))))
                      (throw (ex-info "Unknown namespace or prefix" {:ns n :spec spec})))
                    target)))]))))

(assert (= {'raster-core #{} 'raster-compiler #{'raster-core}}
            (into {} (map (juxt :module :requires)) ports)))
(check-set! :modules (set (keys inventory))
            (set (for [dir (.listFiles (io/file "modules"))
                       :when (.isDirectory (io/file dir "src"))]
                   (symbol (.getName dir)))))

(let [files (concat (mapcat #(module-files % "src") (keys inventory)) (sources "src"))
      declarations (into {} (map (juxt identity declared)) files)
      graph (into {} (vals declarations))
      edges (for [[n deps] graph, d deps :when (not= (ledger n) (ledger d))] [n d])]
  (doseq [{:keys [module requires units pending-splits] :as port} ports]
    (let [files (module-files module "src")
          tests-files (module-files module "test")
          extracted (set (map (comp first declarations) files))
          allowed (apply set/union extracted (map inventory requires))
          leaks (for [n extracted d (graph n) :when (not (allowed d))] [n d])
          peers (set (mapcat :tests units))
          tests (set (map #(first (declared % peers)) tests-files))
          oversized (into {} (for [f files :let [n (count (str/split-lines (slurp f)))]
                                   :when (> n 1500)] [(first (declarations f)) n]))]
      (when-not (and (seq units)
                     (apply distinct? (map :owner units))
                     (every? #(and (qualified-keyword? (:owner %)) (seq (:sources %)) (seq (:tests %))) units)
                     (apply distinct? (planned port)))
        (throw (ex-info "Each port unit needs a unique owner, sources and tests" {})))
      (when-not (= (count tests) (count tests-files))
        (throw (ex-info "Duplicate module test namespace" {})))
      (check-set! :sources (inventory module) extracted)
      (check-set! :tests peers tests)
      (check-set! :pending-splits (set (keys pending-splits)) (set (keys oversized)))
      (when (seq leaks)
        (throw (ex-info "Illegal module dependency" {:module module :edges (vec leaks)})))
      (prn module :extracted-units (count units) :pending-splits oversized)))
  (assert (= (count files) (count graph)))
  (check-set! :repository (set (keys ledger)) (set (keys graph)))
  (prn (frequencies (vals ledger)))
  (doseq [[[from to] pairs] (sort-by key (group-by #(mapv ledger %) edges))]
    (println from "->" to (count pairs) "edges from" (count (set (map first pairs))) "namespaces"))
  (when (= "--edges" (first *command-line-args*))
    (doseq [[n d] (sort edges)] (println (ledger n) n "->" (ledger d) d))))
