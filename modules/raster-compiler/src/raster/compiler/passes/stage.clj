(ns raster.compiler.passes.stage
  "Stage the array operations of a checked method into an ordered program
  (V2). Each array parameter starts with its own size parameter. An
  operation over several arrays makes their sizes one; the remaining
  distinct sizes are the program's :sizes. A decline is returned as data.
  A staged program is valid at its guard boundary."
  (:require [typed.cljc.analyzer.ast :as ast]
            [raster.core :as core]
            [raster.compiler.core.checked :as checked]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.typed-calls :as calls]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes]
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
(def ^:private tags-of '{:float float :double double})

;; ================================================================
;; The methods of a program
;; ================================================================

(defn- method
  "The typed program of the method in the Var `source`, with its parameters,
  its body and the check that it is still the one there."
  [source]
  (let [owner (checked/lineage source)
        check (fn []
                (decline! (me/source-entry-current? owner) :stale-source)
                (decline! (checked/lookups-in-place? source) :stale-lookup))
        _ (check)
        {:keys [ast] :as program} (checked/checked source)
        {:keys [params body]} (first (:methods ast))]
    (assoc (select-keys owner [:tags :return-tag]) :program program :params params :body body :check check)))

(defn- called
  "Give `run` the `method` that a generic site calls, in place of the call. `path`
  are the Vars of the methods around it, and `:path` of the method those with its
  own. A decline inside says under :in through which calls it was reached."
  [{:keys [var entry]} path run]
  (let [source (dispatch/backing-var var entry)
        evidence {:op (symbol var) :tags (:tags entry)}]
    (decline! (some? (::core/deftm (meta source))) :callee evidence)
    (decline! (not-any? #{source} path) :recursion evidence)
    (decline! (not (dispatch/no-inline? source)) :no-inline evidence)
    (try (run (assoc (method source) :path (conj path source)))
         (catch clojure.lang.ExceptionInfo e
           (throw (if (:declined (ex-data e))
                    (ex-info (ex-message e) (update (ex-data e) :in (partial cons (symbol var))) e)
                    e))))))

;; ================================================================
;; Regions
;; ================================================================

(defn- selected
  "The checker's selection at an admitted site, keyed as the lowering looks the
  method up: `scalar-op/method` or `scalar-op/comparison-method` of :op at
  :dtype, or `scalar-op/conversion-method` of :conversion."
  [{:keys [var entry implementation]}]
  (let [op (symbol var)
        to (scalar-op/conversion op)
        from (carriers (first (:tags entry)))]
    (cond-> {:op op :implementation implementation :typed-impl (:typed-impl entry)}
      to (assoc :conversion {:from from :to to})
      (not to) (assoc :dtype from))))

(declare terms)

(defn- call
  "The term of a call site over the terms `args`: an atom, an operation or a
  comparison. A region operation is the generic function's qualified symbol, at
  the carrier of its operands. Admitted when scalar-op admits it there and the
  selected method is homogeneous: its parameter tags (the entry's :tags) are one
  floating scalar tag, and its return tag that or, of a comparison, boolean. A
  conversion that the checker made, or a call of the `scalar-op/converter` of
  its target, is `convert` between two floating carriers, and the operand of
  such a call when both are one. A call with a `scalar-op/spelling` is that. The
  body of any other method over floating scalars stands for its call. The step
  `out` takes the guards, and the locals of such a body."
  [out path tags {:keys [var method conversion entry result] :as site} args]
  (let [op (some-> var symbol)
        ret (tags result)
        [from & more :as operands] (if conversion (butlast conversion) (:tags entry))
        dtype (carriers from)
        homogeneous? (and dtype (every? #{from} more))
        evidence {:op (or op (str method)) :tags (some-> operands vec) :return-tag ret}
        guard! (fn []
                 (let [check (checked/selection-check site)
                       zeros (mapv #(ir/literal (carriers %) 0) (:args site))]
                   (vswap! out update :checks conj #(check zeros))))
        admit! (fn [] (guard!) (vswap! out update :selected conj (selected site)))]
    (if-let [to (or conversion (scalar-op/conversion op))]
      (do (decline! (and dtype (carriers ret) (empty? more)
                         (or conversion (and (= to (carriers ret)) (= op (scalar-op/converter to)))))
                    :conversion evidence)
          ;; The lowering guards the methods of the conversions that the checker made.
          (when-not conversion (admit!))
          (if (= from ret) (first args) (list 'convert {:from dtype :to (carriers ret)} (first args))))
      (let [spelling (when (and homogeneous? (contains? #{from 'boolean} ret)) (scalar-op/spelling op (count args)))]
        (cond
          spelling (do (guard!)
                       (map #(cond (= 'x %) (first args) (int? %) (ir/literal dtype %) :else %) spelling))
          (and homogeneous? (or (and (= ret from) (scalar-op/operation op) (scalar-op/accepts? op dtype))
                                (and (= ret 'boolean) (scalar-op/comparison op))))
          (do (admit!) (apply list op args))
          :else
          (do (decline! (and var (not (scalar-op/described? op)) (seq operands) (every? carriers operands))
                        :operation evidence)
              (guard!)
              (called site path
                      (fn [{:keys [program params body return-tag path check]}]
                        (vswap! out update :checks conj check)
                        (let [{:keys [tags] :as program}
                              (checked/specialize (checked/import-open-body program params body {:ret return-tag}))
                              base (:names @out)]
                          (vswap! out update :names + (count tags))
                          (terms out path program #(slot (+ base %)) args))))))))))

(defn- terms
  "Append the locals of an imported region over the terms `args` to the step
  `out`, each under the name that `naming` gives its slot. Returns the term of
  its result. A term that is an atom (a conversion to its own carrier) names its
  operand instead of a new local, and so does a comparison, which is no value of
  a region. An `if` is a `select`: every operation of a region is total, so both
  arms are computed."
  [out path {:keys [region tags sites]} naming args]
  (letfn [(term [names id] (get names id (naming id)))
          (result [names id]
            (let [x (term names id)]
              (decline! (or (symbol? x) (seq? x)) :constant)
              x))
          (local! [id dtype x]
            (decline! dtype :control)
            (vswap! out update :locals conj (list 'let-value (naming id) dtype x)))
          (bind [names id x]
            (if (or (not (seq? x)) (scalar-op/comparison (first x)))
              (assoc names id x)
              (do (local! id (carriers (tags id)) x) names)))
          (step [names [id [op arg xs]]]
            (case op
              :call (bind names id (call out path tags (sites arg) (mapv (partial term names) xs)))
              ;; Another constant can only be an operand of what declines.
              :const (if (ir/real-literal? arg)
                       (do (local! id (ir/literal-dtype arg) arg) names)
                       (assoc names id arg))
              :block (bind names id (block names arg))
              (decline! false :control)))
          (block [names {:keys [bindings exit]}]
            (let [names (reduce step names bindings)
                  [kind x yes no] exit]
              (case kind
                :return (result names x)
                :if (list 'select (result names x) (block names yes) (block names no))
                (decline! false :control))))]
    (block (zipmap (:params region) args) (:body region))))

(defn- compile-step
  "What an equation needs of an imported region: its :lambda, the :dtype of its
  value, and the :selected methods with the :checks that guard them."
  [program path scan?]
  (let [{:keys [region tags] :as program} (checked/specialize program)
        out (volatile! {:locals [] :checks [] :selected [] :names (count tags)})
        params (mapv slot (:params region))
        result (terms out path program slot params)
        tag (loop [{[kind x yes] :exit} (:body region)] (if (= :if kind) (recur yes) (tags x)))
        {:keys [locals checks selected]} @out]
    (decline! (carriers tag) :carrier {:tag tag})
    {:region region :dtype (carriers tag) :selected selected :checks checks
     :lambda (list 'lambda params (list 'region locals (if scan? [result result] [result])))}))

;; ================================================================
;; Values
;; ================================================================

(defn- tensor [dtype shape]
  {:kind :tensor :shape shape :dtype dtype :effects #{} :representation {:kind :plain}})

;; Size equalities as a union-find over size symbols.
(defn- root [same d] (if-let [p (same d)] (recur same p) d))

(defn- unify [same ds]
  (let [[r & more] (distinct (map (partial root same) ds))]
    (reduce #(assoc %1 %2 r) same more)))

(defn- append
  "Append an equation and what `compile-step` gives for its region. `results`
  are its values, by name."
  [state {:keys [region checks selected]} results equation]
  (vswap! state #(-> %
                     (update :checks into checks)
                     (update :selected into selected)
                     (update :regions conj region)
                     (update :equations conj equation)
                     (update :values into results))))

;; A scope is where an expression stands: the typed `:program` of its method, the
;; `:path` of calls to it and its `:names`. A name stands for a staged value,
;; {:id}, for the size of a staged array, {:size}, or for the node of a constant,
;; which each region has for itself.

(defn- constant
  "The node of the number that a node is or names, or nil."
  [{:keys [names]} {:keys [op name val] :as node}]
  (case op
    :const (when (number? val) node)
    :local (let [bound (names name)] (when (= :const (:op bound)) bound))
    nil))

(defn- staged
  "The staged value that a name stands for."
  [{:keys [names]} name]
  (let [id (:id (names name))]
    (decline! id :unbound {:name name})
    id))

(defn- size
  "The size that a node is, the length of a staged array or a name for one, or nil."
  [state {:keys [names]} {:keys [op name args] f :fn}]
  (case op
    :local (:size (names name))
    :invoke (when (and (:var f) ('#{raster.arrays/alength clojure.core/alength} (symbol (:var f))))
              (some-> (names (:name (first args))) :id ((:values @state)) :shape first))
    nil))

(declare expression)

(defn- bound
  "What a name for the value of `node` stands for."
  [state scope node]
  (or (constant scope node)
      (some->> (size state scope node) (hash-map :size))
      {:id (expression state scope node)}))

;; ================================================================
;; Scalar equations
;; ================================================================

(defn- append-scalar
  "A call, a conversion, a conditional or a constant outside the array
  operations: one scalar equation, imported, selected and guarded as a region
  is. The operands of a call or conversion are numbers or rank-zero staged
  values, each a name of its own, that of the staged value; a conditional is
  over the names in scope. A value that is an operand (of a conversion to its
  own carrier) stays that, with its guard kept."
  [state {:keys [program path names] :as scope} node]
  (let [value? #(= [] (:shape ((:values @state) %)))
        operand (fn [part]
                  (or (constant scope part)
                      (let [id (expression state scope part)]
                        (decline! (value? id) :operands {:form (:form part)})
                        (assoc part :op :local :name id :children []))))
        [node value-of]
        (case (:op node)
          (:if :const) [node (partial staged scope)]
          ::nodes/convert [(update node :expr operand) identity]
          [(update node :args (partial mapv operand)) identity])
        outer (if (= identity value-of) (into {} (map (fn [id] [id {:id id}])) (keys (:values @state))) names)
        {:keys [captures] :as program} (checked/import-open-body program [] node {:outer outer})
        ports (mapv value-of captures)
        _ (decline! (every? value? ports) :operands {:form (:form node)})
        {:keys [lambda dtype] :as step} (compile-step program path false)
        [_ params [_ _ [result]]] lambda
        i (count (:equations @state))
        out (symbol (str "val" i))
        known (map (:literals @state) ports)]
    (if-let [operand ((zipmap params ports) result)]
      (do (vswap! state #(-> % (update :checks into (:checks step)) (update :selected into (:selected step))))
          operand)
      (do (append state step {out (tensor dtype [])}
                  (list '= (symbol (str "e" i)) [out] (list 'scalar {:index 'i :extent 1} ports [] lambda)))
          ;; Over numbers alone it is a number, that of the interpreter.
          (when (every? some? known)
            (vswap! state assoc-in [:literals out]
                    (first (ir/region lambda (map ir/literal-dtype known) known
                                      {:apply (fn [op args dtype] (scalar-op/apply-op op dtype args))}))))
          out))))

(defn- converted
  "The staged value `id` of `node` at the carrier of `tag`, if it is a number."
  [state scope node id tag]
  (let [{:keys [shape dtype]} ((:values @state) id)]
    (if (or (seq shape) (nil? (carriers tag)) (= dtype (carriers tag)))
      id
      (append-scalar state (assoc scope :names {id {:id id}})
                     {:op ::nodes/convert :carrier tag :env (:env node) :form (:form node)
                      :expr (assoc node :op :local :name id :children [])}))))

(defn- array-call
  "The generic site of a call that takes or gives an array, or nil."
  [{f :fn ::calls/keys [call] :as node}]
  (when (and (:definition call) (::core/dispatch-table (meta (:var f)))
             (some array-carriers (conj (:tags call) (:return call))))
    (checked/generic-site node nil)))

(defn- append-call
  "The equations of the method that `site` calls, over the staged arguments."
  [state {:keys [path] :as scope} {:keys [args] ::nodes/keys [cast] :as node} site]
  (let [arguments (mapv (partial bound state scope) args)]
    (called site path
            (fn [{:keys [program params body return-tag path check]}]
              (vswap! state update :checks conj check (checked/call-check site))
              (let [scope {:program program :path path :names (zipmap (map :name params) arguments)}
                    id (converted state scope body (expression state scope body) return-tag)]
                (converted state scope node id cast))))))

;; ================================================================
;; Array operations
;; ================================================================

(defn- element-reads
  "`body`, whose elements are read at the index named `index`, with a name for
  each array read there: the new body and pairs of an array's name and the
  binding node of its element."
  [body index]
  (let [reads (volatile! [])
        read (fn read [{:keys [op args] f :fn :as node}]
               (let [[array at] args]
                 (if (and (= :invoke op) (:var f) ('#{raster.arrays/aget clojure.core/aget} (symbol (:var f)))
                          (= :local (:op array)) (= [:local index] ((juxt :op :name) at)))
                   (let [known (some (fn [[name element]] (when (= name (:name array)) element)) @reads)
                         name (gensym "element__")
                         element (or known (assoc node :op :binding :name name :form name :children []))]
                     (when-not known (vswap! reads conj [(:name array) element]))
                     (assoc element :op :local))
                   (ast/update-children node read))))]
    [(read body) @reads]))

(defn- array-operation
  "What a kept form computes: `:kind`, the binding nodes `:elements` of the
  elements it reads with the names `:arrays` of their arrays, the `:body` over
  them, for a fold its `:carry` and `:seed`, and the `:bound` of its index
  where it has one. V2 reads only the element at the index."
  [{:keys [kept binders outer form env] [{:keys [params bodies]}] :scopes}]
  (let [[body & more] bodies
        [part & options] outer
        indexed (fn [index operation]
                  (let [[body reads] (element-reads body (:name index))]
                    (assoc operation :body body :elements (mapv second reads) :arrays (mapv first reads))))
        over (fn [names elements operation]
               (assoc operation :body body :elements (vec elements) :arrays (mapv #(expansion/local % env) names)))]
    (decline! (empty? more) :array-expression {:op kept :form form})
    (case kept
      raster.core/broadcast (do (decline! (empty? outer) :options {:form form})
                                (over (first binders) params {:kind :map}))
      (raster.core/reduce! raster.core/scan)
      (do (decline! (empty? options) :options {:form form})
          (over (rest (first binders)) (rest params)
                {:kind (if (= 'raster.core/scan kept) :scan :reduce) :carry (first params) :seed part}))
      raster.par/map (do (decline! (every? #(= :local (:op %)) options) :options {:form form})
                         (indexed (first params) {:kind :map :bound part}))
      raster.par/reduce (indexed (second params) {:kind :reduce :carry (first params) :seed part :bound (first options)})
      (decline! false :array-expression {:op kept :form form}))))

(defn- append-region
  "An equation of an array operation. Returns its value, of a scan the array."
  [state {:keys [program path names] :as scope} node]
  (let [{:keys [kind elements arrays body carry seed bound]} (array-operation node)
        shape #(:shape ((:values @state) %))
        ports (mapv (partial staged scope) arrays)
        init (when carry (or (:val (constant scope seed))
                             (let [id (expression state scope seed)] (get-in @state [:literals id] id))))
        {:keys [captures] :as program}
        (checked/import-open-body program (into (if carry [carry] []) elements) body {:outer names})
        scalars (mapv (partial staged scope) captures)
        _ (decline! (and (seq ports) (every? #(= 1 (count (shape %))) ports) (every? #(= [] (shape %)) scalars)
                         (or (not (symbol? init)) (= [] (shape init)))) :operands {:form (:form node)})
        sizes (map (comp first shape) ports)
        same (:same @state)
        _ (decline! (or (nil? bound)
                        (when-let [n (size state scope bound)] (apply = (root same n) (map (partial root same) sizes))))
                    :extent {:form (:form bound)})
        same (unify same sizes)
        extent (root same (first sizes))
        {:keys [lambda dtype] :as step} (compile-step program path (= :scan kind))
        i (count (:equations @state))
        row (symbol (str "row" i))
        final (symbol (str "end" i))
        results (case kind :map [row] :reduce [final] :scan [final row])
        attrs (cond-> {:index 'i :extent extent}
                carry (assoc :identities [init] :accumulators [(first (second lambda))] :order :left :dtypes [dtype]))]
    (vswap! state assoc :same same)
    (append state step (zipmap results (map #(tensor dtype %) (case kind :map [[extent]] :reduce [[]] :scan [[] [extent]])))
            (list '= (symbol (str "e" i)) results (list (symbol (name kind)) attrs ports scalars lambda)))
    (peek results)))

;; ================================================================
;; A method
;; ================================================================

(defn- expression
  "Append the equations of a value. Returns its name."
  [state scope {:keys [op form] :as node}]
  (case op
    :local (staged scope (:name node))
    ::expansion/kept (append-region state scope node)
    :invoke (if-let [site (array-call node)] (append-call state scope node site) (append-scalar state scope node))
    (::nodes/convert :if :const) (append-scalar state scope node)
    :do (do (decline! (empty? (:statements node)) :statements {:form form})
            (expression state scope (:ret node)))
    :let (expression state
                     (reduce (fn [scope {:keys [name init]}] (assoc-in scope [:names name] (bound state scope init)))
                             scope (:bindings node))
                     (:body node))
    (decline! false :array-expression {:op op :form form})))

(defn- without-unread
  "The equations without those of a literal that no other one reads."
  [literals result equations]
  (second
   (reduce (fn [[read kept] [_ _ [id] :as eq]]
             (if (or (read id) (not (literals id)))
               [(into read (ir/operands eq)) (cons eq kept)]
               [read kept]))
           [#{result} ()] (rseq equations))))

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
  (let [{:keys [tags return-tag program params body check]} (method source)
        _ (decline! (and (some array-carriers tags) (every? (some-fn array-carriers carriers) tags))
                    :array-signature {:tags tags})
        inputs (mapv #(symbol (str "a" %)) (range (count params)))
        ports (map-indexed (fn [i tag]
                             (if (carriers tag)
                               (tensor (carriers tag) [])
                               (tensor (array-carriers tag) [(symbol (str "n" i))])))
                           tags)
        scope {:program program :path [source] :names (zipmap (map :name params) (map #(hash-map :id %) inputs))}
        state (volatile! {:same {} :regions [] :equations [] :checks [check] :selected [] :literals {}
                          :values (zipmap inputs ports)})
        result (converted state scope body (expression state scope body) return-tag)
        {:keys [regions equations values checks same selected literals]} @state
        equations (vec (without-unread literals result equations))
        {:keys [shape dtype]} (values result)
        _ (decline! (and (seq equations) (not (some #{result} inputs))
                         (= dtype (get (if (empty? shape) carriers array-carriers) return-tag)))
                    :array-result)
        values (select-keys values (into inputs (mapcat #(nth % 2)) equations))
        {:keys [sizes values equations]} (symbolic same inputs values equations)
        facts {:inputs inputs :values values :effects #{} :sizes sizes
               :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
        program (ir/validate! (list 'soac-program facts equations [result]))
        guard! (fn [] (doseq [check checks] (check)))]
    (guard!)
    (cond-> {:guard! guard! :regions regions :program program :selected selected}
      (= 1 (count regions)) (assoc :region (first regions)))))

(defn method-var
  "The backing method Var of a deftm Var, through the one canonical
  resolver. A parametric (All [T]) method resolves to its specialization
  for `dtype`. More than one candidate without a dtype is a decline."
  [source dtype]
  (try (core/resolve-deftm-var source {:dtype dtype :on-miss :self})
       (catch clojure.lang.ExceptionInfo e
         (decline! false :method {:var source :message (ex-message e)}))))

(defn stage
  "Stage the array operations of the typed program of the deftm Var `source`,
  its sequential bindings and the scalar calls and conditionals over rank-zero
  values (one `scalar` equation each). A call of another method is that
  method's operations, unless it is ^:no-inline or calls itself. Scalar
  arguments and fold results are rank-zero ports. `broadcast`, `reduce!` and `scan` are staged, and `par/map` and
  `par/reduce` over the whole length of the arrays they read at their index. A
  conversion between float and double is `convert`: a declared one
  (`raster.numeric/to-double`, `to-float`), one that the checker made, and that
  of the value to the declared result. Returns {:program :guard! :regions
  :selected} (and :region for one), or {:declined reason …} when the method is
  outside the staged fragment. :selected is the checker's method per call site
  (see `selected`). Call :guard! before using the program as a live
  specialization; bind sizes with ir/bind-sizes or ir/infer-sizes. `source` is
  a deftm Var, generic or backing; `:dtype` (:double or :float) selects the
  overload or the specialization of a parametric (All [T]) method."
  ([source] (stage source {}))
  ([source {:keys [dtype]}]
   (try (stage* (method-var source dtype))
        (catch clojure.lang.ExceptionInfo e
          (if (contains? (ex-data e) :declined) (ex-data e) (throw e))))))
