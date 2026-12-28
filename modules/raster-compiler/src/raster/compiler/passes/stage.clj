(ns raster.compiler.passes.stage
  "Stage the array operations of a checked method into an ordered program
  (V2). Each array parameter starts with its own size parameter. An
  operation over several arrays makes their sizes one; the remaining
  distinct sizes are the program's :sizes. A decline is returned as data.
  A staged program is valid at its guard boundary."
  (:require [clojure.string :as str]
            [typed.cljc.analyzer.ast :as ast]
            [raster.core :as core]
            [raster.compiler.core.checked :as checked]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.tensor-class :as tensor-class]
            [raster.compiler.core.typed-calls :as calls]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.places :as places]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn- decline!
  ([ok reason] (decline! ok reason nil))
  ([ok reason data]
   (when-not ok
     (throw (ex-info "Outside the staged array fragment" (assoc data :declined reason))))))

(defn- slot [i] (symbol (str "s" i)))

(def ^:private carriers '{float :float double :double})
(def ^:private array-carriers '{floats :float doubles :double longs :long})

(defn- array-type
  "{:dtype :rank} of the tag of an array or a tensor of numbers or positions, or nil."
  [tag]
  (if-let [dtype (array-carriers tag)]
    {:dtype dtype :rank 1}
    (let [{:keys [array rank]} (tensor-class/described tag)]
      (when-let [dtype (array-carriers array)] {:dtype dtype :rank rank}))))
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

;; Size equalities as a union-find over size symbols. A number stands for itself.
(defn- root [same d] (if-let [p (same d)] (recur same p) d))

(defn- unify [same ds]
  (let [[r & more] (sort-by (complement int?) (distinct (map (partial root same) ds)))]
    (decline! (not-any? int? more) :size {:sizes (vec ds)})
    (reduce #(assoc %1 %2 r) same more)))

(defn- append
  "Append an equation and what `compile-step` gives for its region. `results`
  are its values, by name."
  [state {:keys [region checks selected]} results equation]
  (vswap! state #(-> %
                     (update :checks into checks)
                     (update :selected into selected)
                     (update :regions into (when region [region]))
                     (update :equations conj equation)
                     (update :values into results))))

;; A scope is where an expression stands: the typed `:program` of its method, the
;; `:path` of calls to it, the `:axes` around it, pairs of a name and its extent, and its `:names`. A name stands for
;;
;;   {:id}       a staged value
;;   {:index}    an index expression over the axes and the sizes: a place, or a size. With :place? it is nothing but an index
;;   {:read}     what an equation reads there
;;   {:region}   a value of the region with this token
;;   {:shape}    the dimensions of a tensor
;;   a node      a constant, which each region has for itself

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

(defn- callee [{f :fn :keys [op]}] (when (= :invoke op) (some-> (:var f) symbol)))

(defn- shape-at
  "The dimensions of the staged array that a node names, or nil."
  [state {:keys [names]} {:keys [op name]}]
  (when (= :local op) (some-> (:id (names name)) ((:values @state)) :shape)))

(defn- assume
  "Takes the sizes x and d as equal. The caller of the program has to ask."
  [state x d]
  (when (not= (root (:same @state) x) (root (:same @state) d))
    (vswap! state #(-> % (update :same unify [x d]) (update :assumed conj [x d])))))

(defn- place
  "The index expressions `at` as a place in a value of `shape`. An axis that is an index
  has the dimension as its extent: where they are two sizes, they are assumed to be equal."
  [state {:keys [axes]} at shape form]
  (decline! (and (every? some? at) (= (count at) (count shape))) :index {:form form})
  (doseq [[e d] (map vector at shape) :let [n (some (fn [[i n]] (when (= i e) n)) axes)]]
    (when (and (symbol? n) (symbol? d)) (assume state n d)))
  (vec at))

(defn- guard-call
  "Adds the check that a call which stands for no operation of a region still selects its method."
  [state {f :fn ::calls/keys [call] :as node}]
  (when (and (:definition call) (::core/dispatch-table (meta (:var f))))
    (let [{:keys [var entry] :as site} (checked/generic-site node nil) key [var (:tags entry)]]
      (when-not (get-in @state [:guarded-calls key])
        (vswap! state #(-> % (update :guarded-calls conj key) (update :checks conj (checked/call-check site))))))))

(def ^:private elements-of "The reads of an element." '#{raster.arrays/aget clojure.core/aget})
(def ^:private lengths "The length of an array." '#{raster.arrays/alength clojure.core/alength})

(defn- index
  "The index expression that a node is, over the axes and sizes in scope, or nil. Its arithmetic is that of integers, so one that
  may leave the numbers of 64 bits, where the method has an error, is declined."
  [state {:keys [names] :as scope} {:keys [op name args form] :as node}]
  (let [part (partial index state scope)
        parts (fn [make] (let [es (mapv part args)] (when (and (seq es) (every? some? es)) (apply make es))))
        number (:val (constant scope node))
        [a k] args
        f (callee node)
        e (cond
            number (when (integer? number) (long number))
            (= :local op) (:index (names name))
            (= :do op) (when (empty? (:statements node)) (part (:ret node)))
            (nil? f) nil
            (lengths f) (first (shape-at state scope a))
            (= 'raster.tensor/dim f) (let [k (part k) shape (shape-at state scope a)] (when (int? k) (nth shape k nil)))
            (= 'clojure.core/nth f) (let [k (part k)] (when (and (int? k) (= :local (:op a))) (nth (:shape (names (:name a))) k nil)))
            (= 'clojure.core/long f) (parts identity)
            (= 'clojure.core/int f) (parts #(when (<= (places/magnitude %) ir/most-elements) %))
            (str/ends-with? (str f) "-int") nil
            (descriptor/addition-op? f) (parts (fn [& es] (cons '+ es)))
            (descriptor/subtraction-op? f) (parts (fn ([a] (list '- 0 a)) ([a b & more] (reduce #(list '- %1 %2) (list '- a b) more))))
            (descriptor/multiplication-op? f) (parts (fn [& es] (cons '* es)))
            (descriptor/increment-op? f) (parts #(list '+ % 1))
            (descriptor/decrement-op? f) (parts #(list '- % 1))
            (and (elements-of f) (= :local (:op a)) (= :long (:dtype ((:values @state) (:id (names (:name a)))))))
            (list 'at (:id (names (:name a))) (place state scope (mapv part (rest args)) (shape-at state scope a) form)))]
    (when e
      (places/magnitude e)
      (when f (guard-call state node)))
    e))

(defn- total?
  "Whether an index expression has a number at every point of the axes, without a check."
  [state {:keys [axes]} e]
  (let [r (partial root (:same @state))
        axes (mapv (fn [[i n]] [i (r n)]) axes)]
    (or (empty? (ir/tables e))
        (let [[op table at] e]
          (and (= 'at op) (every? (comp empty? ir/tables) at)
               (every? true? (map (fn [e d] (boolean (ir/within? axes (ir/map-index identity r e) (r d)))) at (:shape ((:values @state) table)))))))))

(defn- derived
  "The size that the caller computes from others by the expression e."
  [state e]
  (or (some (fn [[size of]] (when (= e of) size)) (:derived @state))
      (let [size (symbol (str "m" (count (:derived @state))))]
        (vswap! state update :derived conj [size e])
        size)))

(defn- extent
  "The size that a node is: a size of the program, a number, or a new size that the caller computes from others."
  [state scope {:keys [form] :as node}]
  (let [e (index state scope node)
        named (fn named [e] (cond (symbol? e) [e] (seq? e) (mapcat named (rest e))))]
    (decline! (and e (empty? (ir/tables e)) (not-any? (set (map first (:axes scope))) (named e)) (or (not (int? e)) (nat-int? e)))
              :extent {:form form})
    (if (seq? e) (derived state e) e)))

(defn- view
  "The input that `(raster.tensor/of xs n …)` or `(raster.tensor/elements a)` is: the array of another one with dimensions of
  its own. The value of an equation has only its own."
  [state {:keys [names] :as scope} {[{:keys [op name]} & dimensions] :args :keys [form] :as node}]
  (let [id (when (= :local op) (:id (names name)))
        {:keys [shape] :as value} ((:values @state) id)
        whole (when shape (if (next shape) (cons '* shape) (first shape)))
        dimensions (cond dimensions (mapv (partial extent state scope) dimensions)
                         (next shape) [(derived state whole)]
                         :else shape)
        source ((:sources @state) id)
        r (partial root (:same @state))
        known (some (fn [[x from]] (when (and (= from source) (= (map r dimensions) (map r (:shape ((:values @state) x))))) x)) (:sources @state))]
    (guard-call state node)
    (cond (nil? shape) (decline! false :view {:form form})
          (= (map r shape) (map r dimensions)) id
          (nil? source) (decline! false :view {:form form})
          known known
          :else (let [out (symbol (str "v" (count (:sources @state))))]
                  (vswap! state #(-> % (assoc-in [:values out] (assoc value :shape dimensions))
                                     (assoc-in [:sources out] source)
                                     (update :inputs conj out)
                                     (update :assumed conj [whole (cons '* dimensions)])))
                  out))))

(declare expression lifted)

(defn- known
  "What a name for the value of `node` stands for, if there is nothing to compute, or nil."
  [state {:keys [names] :as scope} {:keys [op name args] :as node}]
  (or (constant scope node)
      (when-let [e (index state scope node)] (when (total? state scope e) {:index e}))
      (case (callee node)
        raster.tensor/shape (when-let [shape (shape-at state scope (first args))] (guard-call state node) {:shape shape})
        (raster.tensor/of raster.tensor/elements) {:id (view state scope node)}
        nil)
      (when (= :local op) (names name))))

(defn- bound
  "What a name for the value of `node` stands for."
  [state scope node]
  (or (known state scope node)
      (do (decline! (nil? (index state scope node)) :range {:form (:form node)})
          {:id (expression state scope node)})))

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
                  (list '= (symbol (str "e" i)) [out] (list 'map {:axes []} (mapv (fn [x] [x []]) ports) lambda)))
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
             (some array-type (conj (:tags call) (:return call))))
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

(defn- array-operation
  "What an operation over whole arrays computes: `:kind`, the binding nodes `:elements` of the
  elements it reads with the names `:arrays` of their arrays, the `:body` over
  them, and for a fold its `:carry` and `:seed`."
  [{:keys [kept binders outer form env] [{:keys [params bodies]}] :scopes}]
  (let [[body & more] bodies
        [seed & options] outer
        over (fn [names elements operation]
               (assoc operation :body body :elements (vec elements) :arrays (mapv #(expansion/local % env) names)))]
    (decline! (empty? more) :array-expression {:op kept :form form})
    (case kept
      raster.core/broadcast (do (decline! (empty? outer) :options {:form form})
                                (over (first binders) params {:kind :map}))
      (raster.core/reduce! raster.core/scan)
      (do (decline! (empty? options) :options {:form form})
          (over (rest (first binders)) (rest params)
                {:kind (if (= 'raster.core/scan kept) :scan :reduce) :carry (first params) :seed seed}))
      (decline! false :array-expression {:op kept :form form}))))

(defn- initial
  "What a fold starts from: a number or a staged one."
  [state scope seed]
  (or (:val (constant scope seed))
      (let [id (expression state scope seed)] (get-in @state [:literals id] id))))

(defn- append-region
  "An equation of an array operation. Returns its value, of a scan the array."
  [state {:keys [program path names] :as scope} node]
  (let [{:keys [kind elements arrays body carry seed]} (array-operation node)
        shape #(:shape ((:values @state) %))
        ports (mapv (partial staged scope) arrays)
        init (when carry (initial state scope seed))
        {:keys [captures] :as program}
        (checked/import-open-body program (into (if carry [carry] []) elements) body {:outer names})
        scalars (mapv (partial staged scope) captures)
        _ (decline! (and (seq ports) (every? #(= 1 (count (shape %))) ports) (every? #(= [] (shape %)) scalars)
                         (or (not (symbol? init)) (= [] (shape init)))) :operands {:form (:form node)})
        sizes (map (comp first shape) ports)
        same (unify (:same @state) sizes)
        equal (when (next sizes) (map vector sizes (rest sizes)))
        extent (root same (first sizes))
        {:keys [lambda dtype] :as step} (compile-step program path (= :scan kind))
        i (count (:equations @state))
        row (symbol (str "row" i))
        final (symbol (str "end" i))
        results (case kind :map [row] :reduce [final] :scan [final row])
        attrs (if carry (ir/line-attrs extent {:identities [init] :order :left :dtypes [dtype]}) (ir/line-attrs extent))
        reads (into (mapv (fn [x] [x '[i]]) ports) (map (fn [x] [x []])) scalars)]
    (vswap! state #(-> % (assoc :same same) (update :equal into equal)))
    (append state step (zipmap results (map #(tensor dtype %) (case kind :map [[extent]] :reduce [[]] :scan [[] [extent]])))
            (list '= (symbol (str "e" i)) results (list (symbol (name kind)) attrs reads lambda)))
    (peek results)))

;; ================================================================
;; Loops over named axes
;; ================================================================

;; A form that names its axes is one equation over the axes around it and its own. A fold within the
;; body of another form is an equation of its own, and so is a value in the body that a fold within it uses.

(defn- iteration
  "The `:axes` of a form that names them, pairs of a name and the node of its extent, its `:body` and
  for a fold its `:carry` and `:seed`. nil for other forms."
  [{:keys [kept outer form] [{:keys [params bodies]}] :scopes}]
  (let [[a & more] outer
        over (fn [params extents] (mapv (fn [{:keys [name]} n] [name n]) params extents))
        described (case kept
                    raster.tensor/tabulate {:axes (over params outer)}
                    raster.par/map (do (decline! (every? #(= :local (:op %)) more) :options {:form form})
                                       {:axes (over params [a])})
                    (raster.tensor/fold raster.par/reduce) {:carry (first params) :seed a :axes (over (rest params) more)}
                    nil)]
    (when described
      (decline! (and (= 1 (count bodies)) (= (count (:axes described)) (- (count params) (if (:carry described) 1 0))))
                :array-expression {:op kept :form form})
      (assoc described :body (first bodies)))))

(defn- within-axes
  "The scope of the body of a form with these axes."
  [state {:keys [axes] :as scope} own]
  (let [named (mapv (fn [k [_ n]] [(symbol (str "i" k)) (extent state scope n)]) (iterate inc (count axes)) own)]
    (-> (assoc scope :axes (into (vec axes) named))
        (update :names into (map (fn [[name] [i]] [name {:index i}]) own named)))))

(defn- needed
  "The names that the forms that stay within `node` use, and those that the values of these use."
  [{:keys [op bindings body] :as node}]
  (let [children (comp seq ast/children)
        locals (fn [node] (into #{} (comp (filter #(= :local (:op %))) (map :name)) (tree-seq children ast/children node)))]
    (case op
      ::expansion/kept (locals node)
      :let (reduce (fn [names {:keys [name init]}] (into names (if (names name) (locals init) (needed init))))
                   (needed body) (rseq (vec bindings)))
      (into #{} (mapcat needed) (ast/children node)))))

(defn- checks?
  "Whether the place of a read, or an index expression or several, is one that a table gives."
  [e]
  (cond (vector? e) (boolean (some checks? e))
        (seq? e) (or (= 'at (first e)) (boolean (some checks? (rest e))))
        :else false))

(defn- used-always?
  "Whether `node` uses the name wherever it is computed."
  [name {:keys [op test] :as node}]
  (case op
    :local (= name (:name node))
    ::expansion/kept (boolean (some (partial used-always? name) (:outer node)))
    :if (used-always? name test)
    (boolean (some (partial used-always? name) (ast/children node)))))

(declare folded computed)

(defn- rewritten
  "`node` as the body of an equation over the axes of its scope: the `:node`, in which every read has a name,
  and the `:reads`, pairs of what is read and the binding node of its name. `token` is that of the
  region."
  [state scope token node]
  (let [reads (volatile! [])
        read! (fn [{:keys [guarded]} read node]
                ;; A table is checked at each point, those included where a branch does not read there.
                (decline! (not (and guarded (checks? read))) :guarded-index {:form (:form node)})
                (let [known (some (fn [[r element]] (when (= read r) element)) @reads)
                      element (or known (let [name (gensym "element__")] (assoc node :op :binding :name name :form name :children [])))]
                  (when-not known (vswap! reads conj [read element]))
                  (assoc element :op :local)))]
    (letfn [(walk [{:keys [names] :as scope} {:keys [op name args form] :as node}]
              (let [e (when (not= :const op) (index state scope node))
                    walk-in #(walk scope %)]
                (cond
                  (constant scope node) (constant scope node)
                  ;; An element of a table that is no index is read as any other. There is no arithmetic on it, but for a place.
                  e (let [element? (and (seq? e) (= 'at (first e)))]
                      (decline! (or (:place? scope) (and (or element? (not (checks? e))) (not (:place? (names name))))) :operation {:form form})
                      (read! scope (if element? (vec (rest e)) e) node))
                  (= :local op) (let [{:keys [id read region] :as bound} (names name)]
                                  (cond read (read! scope read node)
                                        id (do (decline! (= [] (:shape ((:values @state) id))) :operands {:form form}) (read! scope [id []] node))
                                        :else (do (decline! (and bound (= region token)) :nested-local {:form form}) node)))
                  (elements-of (callee node))
                  (let [[array & at] args shape (shape-at state scope array)]
                    (decline! shape :array-expression {:form form})
                    (guard-call state node)
                    (read! scope [(:id (names (:name array))) (place state scope (mapv #(index state scope %) at) shape form)] node))
                  (= ::expansion/kept op) (let [{:keys [carry] :as loops} (iteration node)]
                                            (decline! carry :nested-array {:form form})
                                            (read! scope (folded state scope loops) node))
                  (= :if op) (let [arm #(walk (assoc scope :guarded true) %)]
                               (-> node (update :test walk-in) (update :then arm) (update :else arm)))
                  (= :let op) (let-node scope node)
                  :else (ast/update-children node walk-in))))
            (let-node [scope {:keys [bindings body] :as node}]
              (let [needed (needed node)
                    rest-of (into {} (map (fn [k] [(:name (nth bindings k)) (assoc node :bindings (subvec (vec bindings) (inc k)))])) (range (count bindings)))
                    [scope kept] (reduce (fn [[scope kept] {:keys [name init] :as binding}]
                                           (let [e (index state scope init)
                                                 bound (cond (and e (not (total? state scope e)))
                                                             ;; Its check has to stay, whether the place is used or not.
                                                             (if (used-always? name (rest-of name)) {:index e} (computed state scope init))
                                                             :else (or (known state scope init) (when (needed name) (lifted state scope init))))]
                                             ;; An alias of a value of the region stays one.
                                             (if (and bound (not (:region bound)))
                                               [(assoc-in scope [:names name] bound) kept]
                                               [(assoc-in scope [:names name] {:region token}) (conj kept (assoc binding :init (walk scope init)))])))
                                         [scope []] bindings)]
                (assoc node :bindings kept :body (walk scope body))))]
      {:node (walk scope node) :reads @reads})))

(defn- equation-over
  "What `compile-step` gives for `node` over the axes of its scope, with the `:reads`. When the node is one of
  the reads, `:read` is that and there is nothing to compute."
  [state {:keys [program path] :as scope} carry node]
  (let [token (gensym "region__")
        {:keys [node reads]} (rewritten state (cond-> scope carry (assoc-in [:names (:name carry)] {:region token})) token node)
        node (loop [{:keys [op bindings statements] :as node} node]
               (cond (and (= :let op) (empty? bindings)) (recur (:body node))
                     (and (= :do op) (empty? statements)) (recur (:ret node))
                     :else node))
        read (when (= :local (:op node)) (some (fn [[read element]] (when (= (:name element) (:name node)) read)) reads))]
    (if (and read (nil? carry))
      {:read read}
      (-> (checked/import-open-body program (into (if carry [carry] []) (map second) reads) node nil)
          (compile-step path false)
          (assoc :reads (mapv first reads))))))

(defn- named-in
  "The axes among `axes` that the reads name, or all of them if a table is read, whose check is one of every point."
  [axes reads]
  (let [named (fn named [e] (cond (symbol? e) [e] (seq? e) (mapcat named (rest e))))
        at (mapcat #(if (vector? %) (second %) [%]) reads)]
    (if (some checks? reads) axes (filterv (comp (set (mapcat named at)) first) axes))))

(defn- reading
  "The step of an equation that gives what it reads."
  [state read]
  {:dtype (ir/read-dtype (:values @state) read) :reads [read] :lambda '(lambda [s0] (region [] [s0]))})

(defn- append-over
  "Appends an equation with one result over the `axes`. Returns how it is read there."
  [state axes {:keys [dtype reads lambda] :as step} kind prefix attrs]
  (let [i (count (:equations @state)) out (symbol (str prefix i))]
    (append state step {out (tensor dtype (mapv second axes))}
            (list '= (symbol (str "e" i)) [out] (list kind (assoc attrs :axes axes) reads lambda)))
    [out (mapv first axes)]))

(defn- lifted
  "What a name for the value of `node` at each point of the axes stands for. A place that a table gives
  is checked there, whether the value is read or not."
  [state {:keys [axes] :as scope} node]
  (let [{:keys [read reads] :as step} (equation-over state scope nil node)]
    {:read (cond (checks? read) (append-over state axes (reading state read) 'map "row" {})
                 read read
                 :else (append-over state (named-in axes reads) step 'map "row" {}))}))

(defn- computed
  "What a name for the place that `node` gives stands for: that of an equation for each point of the axes, in which it is checked."
  [state {:keys [axes] :as scope} node]
  (let [{:keys [read] :as step} (equation-over state (assoc scope :place? true) nil node)
        [x at] (append-over state axes (if read (reading state read) step) 'map "row" {})]
    {:index (list 'at x at) :place? (not (vector? read))}))

(defn- folded
  "An equation of a fold for each point of the axes around it. Returns how it is read there."
  [state {:keys [axes] :as scope} {:keys [carry seed body] own :axes}]
  (let [seed (if (or (empty? axes) (constant scope seed))
               (initial state scope seed)
               (let [id (when (= :local (:op seed)) (:id ((:names scope) (:name seed))))]
                 (decline! (= [] (:shape ((:values @state) id))) :seed {:form (:form seed)})
                 id))
        inner (within-axes state scope own)
        {:keys [dtype reads] :as step} (equation-over state inner carry body)]
    (append-over state (named-in axes reads) step 'reduce "end"
                 {:over (subvec (:axes inner) (count axes)) :order :left :identities [seed] :dtypes [dtype]})))

(defn- append-loops
  "The equations of a form that names its axes, outside of others. Returns its value."
  [state scope {:keys [carry axes body] :as loops}]
  (if carry
    (first (folded state scope loops))
    (let [{:keys [axes] :as inner} (within-axes state scope axes)
          {:keys [read] :as step} (equation-over state inner nil body)
          [x at] (when (vector? read) read)
          step (if read (reading state read) step)
          same-size? (fn [a b] (= (map (partial root (:same @state)) a) (map (partial root (:same @state)) b)))]
      (if (and x (= at (mapv first axes)) (not (some #{x} (:inputs @state))) (same-size? (map second axes) (:shape ((:values @state) x))))
        x
        (first (append-over state axes step 'map "row" {}))))))

;; ================================================================
;; A method
;; ================================================================

(defn- expression
  "Append the equations of a value. Returns its name."
  [state scope {:keys [op form] :as node}]
  (case op
    :local (staged scope (:name node))
    ::expansion/kept (if-let [loops (iteration node)] (append-loops state scope loops) (append-region state scope node))
    :invoke (case (callee node)
              (raster.tensor/of raster.tensor/elements) (view state scope node)
              (if-let [site (array-call node)] (append-call state scope node site) (append-scalar state scope node)))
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
  "Replace every size by its representative. The program's sizes are those that it uses among the
  representatives of `sizes`, in their order."
  [same sizes values equations]
  (let [r (partial root same)
        values (update-vals values #(update % :shape (partial mapv r)))
        equations (mapv (partial ir/map-names identity r) equations)
        used (into #{} (filter symbol?) (concat (mapcat :shape (vals values))
                                                (mapcat (fn [[_ _ _ [_ attrs reads]]] (tree-seq coll? seq [(ir/axes-of attrs) reads])) equations)))]
    {:sizes (into [] (comp (map r) (distinct) (filter used)) sizes)
     :values values
     :equations equations}))

(defn- parameter
  "What the parameter i of a method with this tag is: the input `:id` of the program with its `:value`, or a size.
  `:sizes` are its dimensions, or itself where it is a size."
  [i tag]
  (let [n (str "n" i) id (symbol (str "a" i))
        {:keys [dtype rank]} (array-type tag)]
    (cond (carriers tag) {:kind :number :sizes [] :id id :value (tensor (carriers tag) [])}
          (= 'long tag) {:kind :size :sizes [(symbol n)]}
          :else (let [sizes (if (= 1 rank) [(symbol n)] (mapv #(symbol (str n "_" %)) (range rank)))]
                  {:kind (if (= 1 rank) :array :tensor) :sizes sizes :id id :value (tensor dtype sizes)}))))

(defn- stage* [source]
  (let [{:keys [tags return-tag program params body check]} (method source)
        _ (decline! (and (some array-type (conj tags return-tag)) (every? (some-fn array-type carriers #{'long}) tags))
                    :array-signature {:tags tags})
        parameters (vec (map-indexed parameter tags))
        inputs (into [] (keep :id) parameters)
        scope {:program program :path [source] :axes []
               :names (zipmap (map :name params) (map (fn [{:keys [id sizes]}] (if id {:id id} {:index (first sizes)})) parameters))}
        state (volatile! {:same {} :regions [] :equations [] :checks [check] :selected [] :literals {}
                          :inputs inputs :sources (into {} (keep-indexed (fn [i {:keys [id]}] (when id [id i]))) parameters)
                          :assumed [] :equal [] :derived [] :guarded-calls #{}
                          :values (into {} (keep (fn [{:keys [id value]}] (when id [id value]))) parameters)})
        result (converted state scope body (expression state scope body) return-tag)
        {:keys [regions equations values checks same selected literals assumed equal derived sources]} @state
        equations (vec (without-unread literals result equations))
        ;; An array that is read by its views alone is no input.
        read (into #{result} (mapcat ir/operands) equations)
        viewed (set (map sources (remove (set inputs) (:inputs @state))))
        inputs (filterv #(or (read %) (not (viewed (sources %)))) (:inputs @state))
        {:keys [shape dtype]} (values result)
        _ (decline! (and (seq equations) (not (some #{result} inputs))
                         (if (empty? shape) (= dtype (carriers return-tag)) (= {:dtype dtype :rank (count shape)} (array-type return-tag))))
                    :array-result)
        values (select-keys values (into inputs (mapcat #(nth % 2)) equations))
        {:keys [sizes values equations]} (symbolic same (concat (mapcat :sizes parameters) (map first derived)) values equations)
        facts {:inputs inputs :values values :effects #{} :sizes sizes
               :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
        program (ir/validate! (list 'soac-program facts equations [result]))
        guard! (fn [] (doseq [check checks] (check)))]
    (guard!)
    (cond-> {:guard! guard! :regions regions :program program :selected selected
             :call {:parameters (mapv #(select-keys % [:kind :sizes]) parameters) :arguments (mapv sources inputs) :derived derived :assumed assumed :equal equal
                    :result {:tag return-tag :shape (:shape (values result))}}}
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
  arguments and fold results are rank-zero ports. `broadcast`, `reduce!` and `scan` are staged, and the loops over
  named axes: `raster.tensor/tabulate`, `fold` and `sum`, `par/map` and `par/reduce`. Those read elements at index
  expressions (`raster.compiler.ir.ordered`), and a fold within the body of another is an equation of its own. A
  tensor is an input with a size for each axis, and a `Long` argument is a size. A
  conversion between float and double is `convert`: a declared one
  (`raster.numeric/to-double`, `to-float`), one that the checker made, and that
  of the value to the declared result. Returns {:program :guard! :regions
  :selected} (and :region for one), or {:declined reason …} when the method is
  outside the staged fragment. :call says how a call of the method becomes one of the program: its :parameters
  with their :sizes, the parameter that each input is from (:arguments), the sizes that are :derived from others, the pairs of sizes that are :assumed to be equal, since an axis
  of one extent is the index of another dimension, those that are :equal by the meaning of an operation, and the :result. Where an assumption does not hold the program
  is not the method. :selected is the checker's method per call site
  (see `selected`). Call :guard! before using the program as a live
  specialization; bind sizes with ir/bind-sizes or ir/infer-sizes. `source` is
  a deftm Var, generic or backing; `:dtype` (:double or :float) selects the
  overload or the specialization of a parametric (All [T]) method."
  ([source] (stage source {}))
  ([source {:keys [dtype]}]
   (try (stage* (method-var source dtype))
        (catch clojure.lang.ExceptionInfo e
          (if (contains? (ex-data e) :declined) (ex-data e) (throw e))))))
