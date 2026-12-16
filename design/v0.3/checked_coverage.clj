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

(def evidence? (= "inline" (first *command-line-args*)))
(def evidence :typed.clj.checker.check/checked-invoke)

(defn checked [v]
  (if-not evidence?
    (b/checked v)
    ;; Request evidence only in this single-threaded diagnostic process.
    (let [provider @#'inf/tc-check-form-info]
      (with-redefs-fn
        {#'inf/tc-check-form-info
         (fn [scope]
           (let [check (provider scope)]
             (fn [form opts]
               (check form (assoc-in opts [:check-config :typed.clj.checker.check/retain-checked-invoke] true)))))}
        #(b/checked v)))))

(defn token [node]
  (or (:typed.clj.checker.check/checked-binding node) (:atom node)))

(defn scoped-uses [scope node]
  (let [n (or (evidence node) node)]
    (case (:op n)
      :local (if (and (token n) (contains? scope (token n))) 1 0)
      :fn-method (scoped-uses (into scope (keep token (:params n))) (:body n))
      (:let :loop)
      (loop [env scope total 0 [b & more] (:bindings n)]
        (if b
          (recur (conj env (token b)) (+ total (scoped-uses env (:init b))) more)
          (+ total (scoped-uses env (:body n)))))
      (reduce + 0 (map #(scoped-uses scope %) (children n))))))

(defn source-stats [ast hosts]
  (let [nodes (tree-seq map? #(children (or (evidence %) %)) ast)
        calls (keep evidence nodes)
        bindings (filter #(= :binding (:op %)) nodes)
        atoms (set (keep :atom bindings))
        tokens (frequencies (keep token bindings))
        names (set (keep :name bindings))
        locals (filter #(= :local (:op %)) nodes)
        args (mapcat :args calls)]
    (doseq [c calls a (:args c) :when (nil? (inf/checked-node-tag a))]
      (prn :missing (some-> c :fn :var symbol) (:op a)
           (some-> a :typed.cljc.checker.utils/expr-type :t class .getSimpleName)))
    {:scoped (scoped-uses #{} ast)
     :hosts-with-source (count (filter evidence hosts))
     :locals (count locals) :matched-atoms (count (filter #(atoms (:atom %)) locals))
     :matched-tokens (count (filter #(= 1 (tokens (token %))) locals))
     :matched-names (count (filter #(names (:name %)) locals))
     :source-calls (count calls)
     :source-vars (count (filter #(= :var (get-in % [:fn :op])) calls))
     :source-args (count args)
     :source-tags (count (filter inf/checked-node-tag args))
     :source-complete (count (filter #(and (= :var (get-in % [:fn :op]))
                                           (inf/checked-node-tag %)
                                           (every? inf/checked-node-tag (:args %))) calls))}))

(defn audit [v]
  (let [observations (volatile! {})]
    (try
      (let [ast (checked v)
            nodes (filter map? (tree-seq map? children ast))
            by-atom (group-by :atom (filter #(= :binding (:op %)) nodes))
            operand (fn [n]
                      (or (inf/checked-node-tag n)
                          (and (= :local (:op n)) (:atom n)
                               (let [bs (by-atom (:atom n))]
                                 (and (= 1 (count bs)) (inf/checked-node-tag (first bs)))))))
            calls (filter #(= :invoke (:op %)) nodes)
            hosts (filter #(#{:instance-call :static-call} (:op %)) nodes)
            binds (filter #(and (= :binding (:op %)) (#{:let :loop} (:local %))) nodes)]
        (vreset! observations
                 (merge (when evidence? (source-stats ast hosts))
                        {:checked 1 :bindings (count binds)
                         :binding-tags (count (filter inf/checked-node-tag binds))
                         :hosts (count hosts)
                         :validated (count (filter :validated? hosts))
                         :operand-evidence (count (filter operand (mapcat :args hosts)))
                         :exact-static (count (filter #(and (= :static-call (:op %))
                                                            (try (#'b/static-target %)
                                                                 (catch clojure.lang.ExceptionInfo _ nil))) hosts))
                         :host-tags (count (filter inf/checked-node-tag hosts))
                         :host-args (count (mapcat :args hosts))
                         :host-arg-tags (count (filter inf/checked-node-tag (mapcat :args hosts)))
                         :calls (count calls) :var-callees (count (filter #(= :var (get-in % [:fn :op])) calls))
                         :unanalyzed (count (filter #(= :unanalyzed (get-in % [:fn :op])) calls))}))
        (let [program (b/import-region ast)]
          (vswap! observations assoc :imported 1)
          (b/specialize (b/verify-abi program (meta v)))
          (assoc @observations :status :selected :selected 1)))
      (catch clojure.lang.ExceptionInfo ex
        (let [{:keys [declined op host]} (ex-data ex)]
          (when-not declined (throw ex))
          (when host (prn :refused-host (symbol v) declined host))
          (assoc @observations :status [declined op]))))))

(doseq [n corpus]
  (let [rows (mapv (fn [v]
                     (let [r (audit v)] (prn :method (symbol v) r) r)) (sample n))]
    (prn :summary n (count rows) (apply merge-with + {} (map #(dissoc % :status) rows))
         (frequencies (map :status rows)))
    (flush)))
(shutdown-agents)
