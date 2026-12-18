(ns raster.compiler.passes.stage
  "Stage the array operations of a checked deftm into an ordered program
  (V2). Each array parameter starts with its own size parameter. An
  operation over several arrays makes their sizes one; the remaining
  distinct sizes are the program's :sizes. A decline is returned as data.
  A staged program is valid at its guard boundary."
  (:require [raster.core :as core]
            [raster.compiler.core.checked :as checked]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.tc-extensions :as tc]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn- decline!
  ([ok reason] (decline! ok reason nil))
  ([ok reason data]
   (when-not ok
     (throw (ex-info "Outside the staged array fragment" (assoc data :declined reason))))))

(defn- slot [i] (symbol (str "s" i)))

(def ^:private carriers '{float :float double :double})
(def ^:private array-carriers '{floats :float doubles :double})

(defn- operation
  "The region term of a call site, as a function of its operand terms.
  A region operation is the generic function's qualified symbol, at the
  carrier of its result. Admitted when scalar-op admits it there and the
  selected method is homogeneous: its parameter tags (the entry's :tags)
  and its return tag are one floating scalar tag. The entry has no return
  tag; checked/specialize requires the result slot's tag to equal the
  selected signature's :return-tag, so the slot tag is read. A declared
  conversion is `convert` between two floating carriers, and its operand
  when both are one; the op must be the `scalar-op/converter` of its
  target, the one generic function the lowering calls for it."
  [tags {:keys [var entry result]}]
  (let [op (some-> var symbol)
        ret (tags result)
        dtype (carriers ret)
        evidence {:op op :tags (:tags entry) :return-tag ret}]
    (if-let [to (scalar-op/conversion op)]
      (let [[from & more] (:tags entry)]
        (decline! (and (carriers from) (empty? more) (= to dtype) (= op (scalar-op/converter to)))
                  :conversion evidence)
        (if (= from ret)
          first
          #(list 'convert {:from (carriers from) :to to} (first %))))
      (do (decline! (and op dtype (scalar-op/operation op) (scalar-op/accepts? op dtype)
                         (every? #{ret} (:tags entry)))
                    :operation evidence)
          #(apply list op %)))))

(defn- transition [tags {:keys [params body]} ops scan?]
  ;; A term that is a bare symbol (a conversion to its own carrier) names
  ;; its operand instead of a new local.
  (let [{:keys [bindings exit]} body
        _ (decline! (= :return (first exit)) :control)
        term (fn [names id] (get names id (slot id)))
        [locals names]
        (reduce (fn [[locals names] [id [op arg xs]]]
                  (case op
                    :call (let [x ((ops arg) (mapv (partial term names) xs))]
                            (if (symbol? x)
                              [locals (assoc names id x)]
                              [(conj locals (list 'let-value (slot id) (carriers (tags id)) x)) names]))
                    :const (do (decline! (ir/real-literal? arg) :constant)
                               [(conj locals (list 'let-value (slot id) (ir/literal-dtype arg) arg)) names])
                    (decline! false :control)))
                [[] {}] bindings)
        result (term names (second exit))]
    (list 'lambda (mapv slot params)
          (list 'region locals (if scan? [result result] [result])))))

(defn- tensor [dtype shape]
  {:kind :tensor :shape shape :dtype dtype :effects #{} :representation {:kind :plain}})

(defn- bind [env binding id]
  (let [key (:atom binding)]
    (decline! (and (= :binding (:op binding)) (instance? clojure.lang.Atom key)
                   (not (contains? env key))) :binder)
    (assoc env key {:binding binding :id id})))

(defn- local [env node]
  (let [id (:id (get env (:atom node)))]
    (decline! (and (= :local (:op node)) id) :unbound)
    id))

(defn- selected
  "The checker's selection at an admitted site, keyed as the lowering
  looks the method up: `scalar-op/method` of :op at :dtype, or
  `scalar-op/conversion-method` of :conversion."
  [tags {:keys [var entry result implementation]}]
  (let [op (symbol var)
        to (scalar-op/conversion op)]
    (cond-> {:op op :implementation implementation :typed-impl (:typed-impl entry)}
      to (assoc :conversion {:from (carriers (first (:tags entry))) :to to})
      (not to) (assoc :dtype (carriers (tags result))))))

(defn- compile-step [program scan?]
  (let [{:keys [region sites tags]} (checked/specialize program)
        ops (update-vals sites (partial operation tags))]
    {:region region
     :selected (mapv (partial selected tags) (vals sites))
     :checks (mapv (fn [{:keys [args] :as site}]
                     (let [check (checked/selection-check site)
                           zeros (mapv #(ir/literal (carriers %) 0) args)]
                       #(check zeros)))
                   (vals sites))
     :result-dtype (carriers (tags (second (:exit (:body region)))))
     :lambda (transition tags region ops scan?)}))

;; Size equalities as a union-find over size symbols.
(defn- root [same d] (if-let [p (same d)] (recur same p) d))

(defn- unify [same ds]
  (let [[r & more] (distinct (map (partial root same) ds))]
    (reduce #(assoc %1 %2 r) same more)))

(defn- append-region
  [state env {step :body :keys [elements kind carry]}]
  (let [{:keys [values equations same]} @state
        shape #(:shape (values %))
        ports (mapv #(local env (get-in % [:init :args 0])) elements)
        params (into (if carry [carry] []) elements)
        program (checked/import-open-body params step nil (comp :binding env))
        scalars (mapv (comp :id env) (:captures program))
        init (when carry
               (let [node (:init carry)]
                 (case (:op node)
                   :const (do (decline! (ir/real-literal? (:val node)) :initial) (:val node))
                   :local (local env node)
                   (decline! false :initial))))
        _ (decline! (and (= (boolean carry) (not= kind :map)) (seq ports)
                         (every? #(= 1 (count (shape %))) ports)
                         (every? #(= [] (shape %)) scalars)
                         (or (not (symbol? init)) (= [] (shape init)))) :operands)
        same (unify same (map (comp first shape) ports))
        extent (root same (first (shape (first ports))))
        {:keys [region checks lambda result-dtype selected]} (compile-step program (= :scan kind))
        allocated (:dtype (values (first ports)))
        ;; The walker narrows a literal seed to the carrier of the first
        ;; array operand; the checker keeps the literal's own. Until core
        ;; has one rule, a literal seed of another carrier is not staged.
        _ (decline! (or (symbol? init) (nil? init)
                        (= (ir/literal-dtype init) allocated))
                    :seed-carrier {:seed init :elements allocated})
        ;; The lazy JIT allocates a map's rows like its first operand
        ;; (core's broadcast, against the declared type). Until it allocates
        ;; by the checked element type, a carrier change is not staged.
        _ (decline! (or (= kind :reduce) (= result-dtype allocated)) :carrier-change
                    {:kind kind :dtype result-dtype :allocated allocated})
        i (count equations)
        id (symbol (str "e" i))
        row (symbol (str "row" i))
        final (symbol (str "end" i))
        results (case kind :map [row] :reduce [final] :scan [final row])
        attrs (cond-> {:index 'i :extent extent}
                carry (assoc :identities [init] :accumulators [(first (second lambda))]
                             :order :left :dtypes [result-dtype]))
        equation (list '= id results (list (symbol (name kind)) attrs ports scalars lambda))]
    (vswap! state (fn [s]
                    (-> s
                        (assoc :same same)
                        (update :checks into checks)
                        (update :selected into selected)
                        (update :regions conj region)
                        (update :equations conj equation)
                        (cond-> carry (assoc-in [:values final] (tensor result-dtype []))
                                (not= kind :reduce) (assoc-in [:values row] (tensor result-dtype [extent]))))))
    (peek results)))

(declare expression)

(def ^:private expr-type :typed.cljc.checker.utils/expr-type)

(defn- append-scalar
  "A call outside the array regions whose operands are rank-zero staged
  values or real literals: one scalar equation, imported, selected and
  guarded as a region is. Each staged operand enters the import as a fresh
  outer binding with the checker's type of the operand expression. A
  conversion to its own carrier is its operand, with its guard kept."
  [state env node]
  (let [operands (mapv (fn [arg]
                         (if (= :const (:op arg))
                           {:node arg}
                           (let [id (expression state env arg)
                                 t (assoc (select-keys arg [expr-type]) :atom (atom nil))]
                             {:id id :node (assoc t :op :local) :binding (assoc t :op :binding)})))
                       (:args node))
        staged (filter :binding operands)
        {:keys [values equations]} @state
        _ (decline! (every? #(= [] (:shape (values (:id %)))) staged) :operands)
        outer (into {} (map (juxt (comp :atom :binding) :binding)) staged)
        program (checked/import-open-body [] (assoc node :args (mapv :node operands)) nil outer)
        ids (into {} (map (juxt (comp :atom :binding) :id)) staged)
        args (mapv ids (:captures program))
        {:keys [region checks lambda result-dtype selected]} (compile-step program false)
        [_ params [_ locals [result]]] lambda
        i (count equations)
        out (symbol (str "val" i))
        equation (list '= (symbol (str "e" i)) [out]
                       (list 'scalar {:index 'i :extent 1} args [] lambda))
        alias (when (empty? locals) (some (fn [[p a]] (when (= p result) a)) (map vector params args)))]
    (vswap! state (fn [s]
                    (cond-> (-> s (update :checks into checks) (update :selected into selected))
                      (not alias) (-> (update :regions conj region)
                                      (update :equations conj equation)
                                      (assoc-in [:values out] (tensor result-dtype []))))))
    (or alias out)))

(defn- expression [state env node]
  ;; The checker owns each expansion. Its generated loops are opaque here.
  (if-let [region (tc/array-region node)]
    (append-region state env region)
    (case (:op node)
      :local (local env node)
      :do (do (decline! (empty? (:statements node)) :statements)
              (expression state env (:ret node)))
      :let (let [_ (decline! (not (::tc/array-region node)) :region-shape)
                 scope (reduce (fn [scope b]
                                 (bind scope b (expression state scope (:init b))))
                               env (:bindings node))]
             (expression state scope (:body node)))
      :invoke (append-scalar state env node)
      (decline! false :array-expression {:op (:op node)}))))

(defn- symbolic
  "Replace every size by its representative. The program's sizes are the
  representatives of the input arrays, in input order."
  [same inputs values equations]
  (let [r (partial root same)
        values (update-vals values #(update % :shape (partial mapv r)))]
    {:sizes (vec (distinct (mapcat #(:shape (values %)) inputs)))
     :values values
     :equations (mapv (fn [[q id results [kind attrs & more]]]
                        (list q id results (apply list kind (update attrs :extent r) more)))
                      equations)}))

(defn- stage* [source]
  (let [owner (checked/lineage source)
        _ (decline! (me/source-entry-current? owner) :stale-source)
        ast (checked/checked source)
        [{:keys [params body]}] (:methods ast)
        tags (mapv inf/checked-node-tag params)
        _ (decline! (and (= :fn (:op ast)) (= 1 (count (:methods ast)))
                         (not (:variadic? ast)) (some array-carriers tags)
                         (every? (some-fn array-carriers carriers) tags) (= tags (:tags owner)))
                    :array-signature {:tags tags})
        inputs (mapv #(symbol (str "a" %)) (range (count params)))
        env (reduce (fn [e [p id]] (bind e p id)) {} (map vector params inputs))
        ports (map-indexed (fn [i tag]
                             (if (carriers tag)
                               (tensor (carriers tag) [])
                               (tensor (array-carriers tag) [(symbol (str "n" i))])))
                           tags)
        state (volatile! {:same {} :regions [] :equations [] :checks [] :selected []
                          :values (zipmap inputs ports)})
        result (expression state env body)
        {:keys [regions equations values checks same selected]} @state
        {:keys [shape dtype]} (values result)
        _ (decline! (and (seq equations) (not (some #{result} inputs))
                         (= dtype (get (if (empty? shape) carriers array-carriers) (:return-tag owner))))
                    :array-result)
        {:keys [sizes values equations]} (symbolic same inputs values equations)
        facts {:inputs inputs :values values :effects #{} :sizes sizes
               :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
        program (ir/validate! (list 'soac-program facts equations [result]))
        guard! (fn []
                 (decline! (me/source-entry-current? owner) :stale-source)
                 (decline! (checked/current-lookups? source) :stale-lookup)
                 (doseq [check checks] (check)))]
    (guard!)
    (cond-> {:guard! guard! :regions regions :program program :selected selected}
      (= 1 (count regions)) (assoc :region (first regions)))))

(defn- method-var
  "The backing method Var of a deftm Var, through the one canonical
  resolver. A parametric (All [T]) method resolves to its specialization
  for `dtype`. More than one candidate without a dtype is a decline."
  [source dtype]
  (try (core/resolve-deftm-var source {:dtype dtype :on-miss :self})
       (catch clojure.lang.ExceptionInfo e
         (decline! false :method {:var source :message (ex-message e)}))))

(defn stage
  "Stage checked array operations, sequential lexical bindings and scalar
  calls over their rank-zero results (one `scalar` equation per call) of
  the deftm Var `source`. Scalar arguments and fold results are rank-zero
  ports. A declared conversion (`raster.numeric/to-double`, `to-float`)
  between float and double is `convert`. Returns {:program :guard!
  :regions :selected} (and :region for one), or {:declined reason …} when the
  method is outside the staged fragment. :selected is the checker's
  method per call site (see `selected`). Call :guard! before using the
  program as a live specialization; bind
  sizes with ir/bind-sizes or ir/infer-sizes. `source` is a deftm Var,
  generic or backing; `:dtype` (:double or :float) selects the overload or
  the specialization of a parametric (All [T]) method."
  ([source] (stage source {}))
  ([source {:keys [dtype]}]
   (try (stage* (method-var source dtype))
        (catch clojure.lang.ExceptionInfo e
          (if (contains? (ex-data e) :declined) (ex-data e) (throw e))))))
