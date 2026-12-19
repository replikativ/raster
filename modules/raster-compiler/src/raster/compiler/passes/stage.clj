(ns raster.compiler.passes.stage
  "Stage the array operations of a checked deftm into an ordered program
  (V2). Each array parameter starts with its own size parameter. An
  operation over several arrays makes their sizes one; the remaining
  distinct sizes are the program's :sizes. A decline is returned as data.
  A staged program is valid at its guard boundary."
  (:require [raster.core :as core]
            [raster.compiler.core.checked :as checked]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.dtype :as dtype]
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

(defn- bind
  "An env entry is {:binding :id} for a staged value, or {:binding
  :literal} for a `let`-bound number literal, which each use adapts on its
  own (the importer re-materializes it)."
  [env binding id]
  (let [key (:atom binding)]
    (decline! (and (= :binding (:op binding)) (instance? clojure.lang.Atom key)
                   (not (contains? env key))) :binder)
    (assoc env key (if (map? id) (assoc id :binding binding) {:binding binding :id id}))))

(defn- local [env node]
  (let [id (:id (get env (:atom node)))]
    (decline! (and (= :local (:op node)) id) :unbound)
    id))

(defn- literal
  "The number literal of a constant node or of a local bound to one, or nil."
  [env node]
  (case (:op node)
    :const (when (number? (:val node)) (:val node))
    :local (:literal (get env (:atom node)))
    nil))

(def ^:private tags-of '{:float float :double double})

;; The lazy JIT (the walker) adapts literals by four mechanisms, not by the
;; rule (raster.compiler.core.checked, adapt-literals). A literal of a
;; `broadcast` or `reduce!` body, or a `reduce!` seed, takes the carrier of
;; the operation's first array when that is float. Otherwise a decimal
;; literal is float when the method's element dtype is float, and stays
;; double when it is double or when the method has no primitive scalar
;; annotation (it is walked once at definition, without a dtype). An integer
;; literal stays long, and the walker selects its call with a long operand.
;; That call agrees with the rule only where the method it selects is a
;; registered promotion of the method the rule selects (dispatch/promotion:
;; the mixed arithmetic of raster.numeric converts the long by the pair's
;; conversion, as the rule converts the literal). `n/max`, `n/pow` at float
;; and a user generic have no such method; the lazy JIT throws or computes
;; something else, and the program is not staged (:integer-operand).
;; Where the rule gives another carrier, the program is not staged.

(defn- walker-carrier [{:keys [dtype]} macro value origin]
  (let [m1? (and (= :float macro) (= :source origin))]
    (cond m1? 'float
          (integer? value) 'long
          (= :float dtype) 'float
          :else 'double)))

(defn- route-case [{:keys [definition-walk? mixed?]} wider-seed?]
  (cond wider-seed? :seed definition-walk? :definition-walk mixed? :mixed-arrays :else :operand))

(defn- operand-site
  "The call site that consumes literal slot id: its op, its operand tags
  as the walker selects the call (each literal at its walker carrier) and
  as the rule does. nil when no call consumes it."
  [route macro {:keys [literals sites tags]} id]
  (some (fn [{:keys [var arguments]}]
          (when (and var (some #{id} arguments))
            {:var var
             :rule (mapv tags arguments)
             :walker (mapv (fn [a]
                             (if-let [{:keys [value origin]} (literals a)]
                               (walker-carrier route macro value origin)
                               (tags a)))
                           arguments)}))
        (vals sites)))

(defn- consumer-conversion
  "The target carrier of a conversion site that consumes literal slot id."
  [sites id]
  (some (fn [{:keys [var arguments]}]
          (when (and var (some #{id} arguments)) (some-> (symbol var) scalar-op/conversion tags-of)))
        (vals sites)))

(defn- literal-route!
  "Decline when the lazy JIT gives a literal of the imported program, or
  the literal seed of its fold, another carrier than the rule. A literal
  consumed by a conversion only matters by its converted value. An integer
  operand (the walker keeps it long) is admitted where the walker's method
  is a registered promotion of the rule's (see above), else declined as
  :integer-operand with the site's op and the walker's operand tags.
  `macro` is the first array's carrier of a broadcast or reduce!; `seed`,
  when the fold's seed is a literal, {:value :origin :carrier :elements}."
  [route macro {:keys [literals sites] :as program} seed]
  (doseq [[id {:keys [value carrier origin term]}] literals
          :let [walker (walker-carrier route macro value origin)]
          :when (not= walker carrier)]
    (let [to (consumer-conversion sites id)
          same (fn [c] (Double/doubleToRawLongBits
                        (double (checked/literal-value (checked/literal-value value c) to))))]
      (when-not (and to (= (same walker) (same carrier)))
        (if (and (integer? value) (= 'long walker) (not term))
          (let [{:keys [var rule] :as site} (operand-site route macro program id)]
            (decline! (and var (= rule (dispatch/promotion var (:walker site))))
                      :literal-route {:case :integer-operand :literal value :carrier carrier
                                      :op (some-> var symbol) :walker (:walker site)}))
          (decline! false :literal-route {:case (route-case route false) :literal value
                                          :carrier carrier :walker walker})))))
  (when-let [{:keys [value origin carrier elements]} seed]
    (let [walker (walker-carrier route macro value origin)]
      (decline! (= walker carrier) :literal-route
                {:case (route-case route (not= carrier (tags-of elements))) :literal value
                 :carrier carrier :walker walker}))))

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
  (let [{:keys [values equations same route]} @state
        shape #(:shape (values %))
        ports (mapv #(local env (get-in % [:init :args 0])) elements)
        params (into (if carry [carry] []) elements)
        program (checked/import-open-body params step nil (comp :binding env))
        scalars (mapv (comp :id env) (:captures program))
        seed (when carry (literal env (:init carry)))
        init (when (and carry (not seed))
               (let [node (:init carry)]
                 (decline! (= :local (:op node)) :initial)
                 (local env node)))
        _ (decline! (and (= (boolean carry) (not= kind :map)) (seq ports)
                         (every? #(= 1 (count (shape %))) ports)
                         (every? #(= [] (shape %)) scalars)
                         (or (nil? init) (= [] (shape init)))) :operands)
        same (unify same (map (comp first shape) ports))
        extent (root same (first (shape (first ports))))
        allocated (:dtype (values (first ports)))
        ;; Parameters carry the staged values' carriers, which the rule can
        ;; make other than the checker's types.
        slots (get-in program [:region :params])
        program (checked/adapt-literals
                 program
                 {:carriers (zipmap slots (map (comp tags-of :dtype values)
                                               (concat (when carry [init]) ports scalars)))
                  :carry (when carry {:slot (first slots) :literal seed})})
        carried (when carry (carriers ((:tags program) (first slots))))
        {:keys [region checks lambda result-dtype selected]} (compile-step program (= :scan kind))
        _ (decline! (or (not carry) (= carried result-dtype)) :carry-carrier
                    {:carry carried :dtype result-dtype})
        ;; The lazy JIT allocates a map's rows like its first operand
        ;; (core's broadcast, against the declared type). Until it allocates
        ;; by the checked element type, a carrier change is not staged.
        _ (decline! (or (= kind :reduce) (= result-dtype allocated)) :carrier-change
                    {:kind kind :dtype result-dtype :allocated allocated})
        ;; The walker casts the literals of broadcast and reduce! (not scan).
        macro (when-not (= kind :scan) allocated)
        _ (literal-route! route macro program
                          (when seed {:value seed :carrier (tags-of carried) :elements allocated
                                      :origin (if (= :const (:op (:init carry))) :source :capture)}))
        init (if seed (checked/literal-value seed (tags-of carried)) init)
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
  values or number literals: one scalar equation, imported, selected and
  guarded as a region is. Each staged operand enters the import as a fresh
  outer binding with the checker's type of the operand expression, and its
  staged carrier. A conversion to its own carrier is its operand, with its
  guard kept."
  [state env node]
  (let [operands (mapv (fn [arg]
                         (if (some? (literal env arg))
                           {:node (if (= :const (:op arg)) arg (:init (:binding (get env (:atom arg)))))}
                           (let [id (expression state env arg)
                                 t (assoc (select-keys arg [expr-type]) :atom (atom nil))]
                             {:id id :node (assoc t :op :local) :binding (assoc t :op :binding)})))
                       (:args node))
        staged (filter :binding operands)
        {:keys [values equations route]} @state
        _ (decline! (every? #(= [] (:shape (values (:id %)))) staged) :operands)
        outer (into {} (map (juxt (comp :atom :binding) :binding)) staged)
        program (checked/import-open-body [] (assoc node :args (mapv :node operands)) nil outer)
        ids (into {} (map (juxt (comp :atom :binding) :id)) staged)
        args (mapv ids (:captures program))
        program (checked/adapt-literals
                 program
                 {:carriers (zipmap (get-in program [:region :params])
                                    (map (comp tags-of :dtype values) args))})
        {:keys [region checks lambda result-dtype selected]} (compile-step program false)
        _ (literal-route! route nil program nil)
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

(defn- widen-result
  "A rank-zero float result declared double: an exact conversion equation,
  as checked/verify-abi adds a conversion site for a declared result."
  [state value]
  (let [{:keys [equations]} @state
        i (count equations)
        out (symbol (str "val" i))
        lambda (list 'lambda '[s0]
                     (list 'region [(list 'let-value 's1 :double (list 'convert {:from :float :to :double} 's0))]
                           '[s1]))]
    (vswap! state (fn [s] (-> s
                              (update :equations conj (list '= (symbol (str "e" i)) [out]
                                                            (list 'scalar {:index 'i :extent 1} [value] [] lambda)))
                              (assoc-in [:values out] (tensor :double [])))))
    out))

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
                                 (let [init (:init b)]
                                   (bind scope b (if (and (= :const (:op init)) (number? (:val init)))
                                                   {:literal (:val init)}
                                                   (expression state scope init)))))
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
        arrays (set (keep array-carriers tags))
        route {:dtype (when (::core/typed-source-entry (meta source))
                        (dtype/infer-dtype-from-tags (:tags owner)))
               :definition-walk? (boolean (::core/clojure-source-entry (meta source)))
               :mixed? (< 1 (count arrays))}
        state (volatile! {:same {} :regions [] :equations [] :checks [] :selected []
                          :values (zipmap inputs ports) :route route})
        result (expression state env body)
        result (if (and (= (tensor :float []) ((:values @state) result))
                        (= 'double (:return-tag owner)))
                 (widen-result state result)
                 result)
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
  method per call site (see `selected`). A number literal takes the
  carrier of the value it meets (`checked/adapt-literals`); where the lazy
  JIT gives it another carrier, the method declines with :literal-route
  and the case as data. A float result declared double is widened by a
  `convert` equation. Call :guard! before using the
  program as a live specialization; bind
  sizes with ir/bind-sizes or ir/infer-sizes. `source` is a deftm Var,
  generic or backing; `:dtype` (:double or :float) selects the overload or
  the specialization of a parametric (All [T]) method."
  ([source] (stage source {}))
  ([source {:keys [dtype]}]
   (try (stage* (method-var source dtype))
        (catch clojure.lang.ExceptionInfo e
          (if (contains? (ex-data e) :declined) (ex-data e) (throw e))))))
