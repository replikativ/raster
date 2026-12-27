(ns raster.compiler.passes.stage
  "Stage the array operations of a checked method into an ordered program
  (V2). Each array parameter starts with its own size parameter. An
  operation over several arrays makes their sizes one; the remaining
  distinct sizes are the program's :sizes. A decline is returned as data.
  A staged program is valid at its guard boundary."
  (:require [typed.cljc.analyzer.ast :as ast]
            [raster.core :as core]
            [raster.compiler.core.checked :as checked]
            [raster.compiler.core.method-entry :as me]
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
;; Regions
;; ================================================================

(defn- operation
  "The region term of a call site, as a function of its operand terms.
  A region operation is the generic function's qualified symbol, at the
  carrier of its result. Admitted when scalar-op admits it there and the
  selected method is homogeneous: its parameter tags (the entry's :tags)
  and its return tag are one floating scalar tag. A conversion that the
  checker made, or a call of the `scalar-op/converter` of its target, is
  `convert` between two floating carriers, and the operand of such a call
  when both are one."
  [tags {:keys [var method conversion entry result]}]
  (let [op (some-> var symbol)
        ret (tags result)
        dtype (carriers ret)
        convert (fn [from] #(list 'convert {:from from :to dtype} (first %)))
        evidence {:op (or op (str method)) :tags (:tags entry) :return-tag ret}]
    (if-let [to (or conversion (scalar-op/conversion op))]
      (let [[from & more] (if conversion (butlast conversion) (:tags entry))]
        (decline! (and (carriers from) dtype (empty? more) (or conversion (and (= to dtype) (= op (scalar-op/converter to)))))
                  :conversion (cond-> evidence conversion (assoc :tags [from])))
        (if (= from ret) first (convert (carriers from))))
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

(defn- compile-step
  "What an equation needs of an imported region: its :lambda, the :dtype of its
  value, and the :selected methods with the :checks that guard them. The
  lowering guards the methods of the conversions that the checker made."
  [program scan?]
  (let [{:keys [region sites tags]} (checked/specialize program)
        ops (update-vals sites (partial operation tags))
        generic (remove :conversion (vals sites))
        result (tags (second (:exit (:body region))))
        lambda (transition tags region ops scan?)]
    (decline! (carriers result) :carrier {:tag result})
    {:region region :lambda lambda :dtype (carriers result)
     :selected (mapv (partial selected tags) generic)
     :checks (mapv (fn [{:keys [args] :as site}]
                     (let [check (checked/selection-check site)
                           zeros (mapv #(ir/literal (carriers %) 0) args)]
                       #(check zeros)))
                   generic)}))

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

;; The names in scope stand for a staged value, {:id}, for the size of a
;; staged array, {:size}, or for the node of a constant, which each region has
;; for itself.

(defn- constant
  "The node of the number that a node is or names, or nil."
  [env {:keys [op name val] :as node}]
  (case op
    :const (when (number? val) node)
    :local (let [bound (env name)] (when (= :const (:op bound)) bound))
    nil))

(defn- staged
  "The staged value that a name stands for."
  [env name]
  (let [id (:id (env name))]
    (decline! id :unbound {:name name})
    id))

(defn- size
  "The size that a node is, the length of a staged array or a name for one, or nil."
  [state env {:keys [op name args] f :fn}]
  (case op
    :local (:size (env name))
    :invoke (when (and (:var f) ('#{raster.arrays/alength clojure.core/alength} (symbol (:var f))))
              (some-> (env (:name (first args))) :id ((:values @state)) :shape first))
    nil))

;; ================================================================
;; Scalar equations
;; ================================================================

(declare expression)

(defn- append-scalar
  "A call or a conversion outside the array operations, whose operands are
  numbers or rank-zero staged values: one scalar equation, imported, selected
  and guarded as a region is. Such a value is a name of its own, that of the
  staged value. A conversion to its own carrier is its operand, with its guard
  kept."
  [state env node]
  (let [operand (fn [part]
                  (or (constant env part)
                      (let [id (expression state env part)]
                        (decline! (= [] (:shape ((:values @state) id))) :operands {:form (:form part)})
                        (assoc part :op :local :name id :children []))))
        node (if (= ::nodes/convert (:op node)) (update node :expr operand) (update node :args (partial mapv operand)))
        outer (into {} (map (fn [id] [id {:id id}])) (keys (:values @state)))
        {:keys [captures] :as program} (checked/import-open-body (:program @state) [] node {:outer outer})
        {:keys [lambda dtype] :as step} (compile-step program false)
        [_ params [_ locals [result]]] lambda
        i (count (:equations @state))
        out (symbol (str "val" i))]
    (if (empty? locals)
      (do (vswap! state #(-> % (update :checks into (:checks step)) (update :selected into (:selected step))))
          ((zipmap params captures) result))
      (do (append state step {out (tensor dtype [])}
                  (list '= (symbol (str "e" i)) [out] (list 'scalar {:index 'i :extent 1} captures [] lambda)))
          out))))

(defn- returned
  "The staged value of `node`, a number, at the carrier of the declared result."
  [state node id tag]
  (let [{:keys [shape dtype]} ((:values @state) id)]
    (if (or (seq shape) (= dtype (carriers tag)))
      id
      (append-scalar state {id {:id id}} {:op ::nodes/convert :carrier tag :env (:env node) :form (:form node)
                                          :expr (assoc node :op :local :name id :children [])}))))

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
  [state env node]
  (let [{:keys [kind elements arrays body carry seed bound]} (array-operation node)
        shape #(:shape ((:values @state) %))
        ports (mapv (partial staged env) arrays)
        init (when carry (or (:val (constant env seed)) (expression state env seed)))
        {:keys [captures] :as program}
        (checked/import-open-body (:program @state) (into (if carry [carry] []) elements) body {:outer env})
        scalars (mapv (partial staged env) captures)
        _ (decline! (and (seq ports) (every? #(= 1 (count (shape %))) ports) (every? #(= [] (shape %)) scalars)
                         (or (not (symbol? init)) (= [] (shape init)))) :operands {:form (:form node)})
        sizes (map (comp first shape) ports)
        same (:same @state)
        _ (decline! (or (nil? bound)
                        (when-let [n (size state env bound)] (apply = (root same n) (map (partial root same) sizes))))
                    :extent {:form (:form bound)})
        same (unify same sizes)
        extent (root same (first sizes))
        {:keys [lambda dtype] :as step} (compile-step program (= :scan kind))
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

(defn- expression [state env {:keys [op form] :as node}]
  (case op
    :local (staged env (:name node))
    ::expansion/kept (append-region state env node)
    (:invoke ::nodes/convert) (append-scalar state env node)
    :do (do (decline! (empty? (:statements node)) :statements {:form form})
            (expression state env (:ret node)))
    :let (expression state
                     (reduce (fn [env {:keys [name init]}]
                               (assoc env name (or (constant env init)
                                                   (some->> (size state env init) (hash-map :size))
                                                   {:id (expression state env init)})))
                             env (:bindings node))
                     (:body node))
    (decline! false :array-expression {:op op :form form})))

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
  (let [{:keys [tags return-tag] :as owner} (checked/lineage source)
        _ (decline! (me/source-entry-current? owner) :stale-source)
        _ (decline! (and (some array-carriers tags) (every? (some-fn array-carriers carriers) tags))
                    :array-signature {:tags tags})
        {:keys [ast] :as program} (checked/checked source)
        {:keys [params body]} (first (:methods ast))
        inputs (mapv #(symbol (str "a" %)) (range (count params)))
        ports (map-indexed (fn [i tag]
                             (if (carriers tag)
                               (tensor (carriers tag) [])
                               (tensor (array-carriers tag) [(symbol (str "n" i))])))
                           tags)
        env (zipmap (map :name params) (map #(hash-map :id %) inputs))
        state (volatile! {:program program :same {} :regions [] :equations [] :checks [] :selected []
                          :values (zipmap inputs ports)})
        result (returned state body (expression state env body) return-tag)
        {:keys [regions equations values checks same selected]} @state
        {:keys [shape dtype]} (values result)
        _ (decline! (and (seq equations) (not (some #{result} inputs))
                         (= dtype (get (if (empty? shape) carriers array-carriers) return-tag)))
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
  "Stage the array operations of the typed program of the deftm Var `source`,
  its sequential bindings and the scalar calls over rank-zero values (one
  `scalar` equation per call). Scalar arguments and fold results are rank-zero
  ports. `broadcast`, `reduce!` and `scan` are staged, and `par/map` and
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
