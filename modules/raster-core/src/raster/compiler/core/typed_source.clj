(ns raster.compiler.core.typed-source
  "The source that a typed program stands for: that of its method, expanded to
  the closed core, with every conversion written out.

  A name bound by `let*`, `loop*` or `letfn*` and the carry of a fold have
  under `:raster.type/binding` the unique name of their binding, which is the
  key of `binding-kinds`. A list whose value is a number or an array of numbers
  has its tag under `:raster.type/tag`, and so has the receiver and each
  operand of a host member. The call has the names of the classes of the
  member's parameters under `:raster.host/parameters` and the resolved static
  receiver under `:raster.host/owner`. Calls of Vars and host methods carry
  `:raster.effect/object-operand` if an operand is not known to be a primitive
  number. It may be an object, whose conversion runs the method of its class."
  (:require [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.type-rep :as r]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-forms :as forms]
            [raster.compiler.core.typed-nodes :as nodes])
  (:import [java.lang.reflect Executable]))

(declare emit)

(defn- same
  "`out` as a list with the metadata of the form of a node, its tag, and the
  classes of the parameters of the host member it calls."
  [{:keys [form] ::keys [tag] {:keys [definition]} :raster.compiler.core.typed-calls/call} out]
  (with-meta (apply list out)
    (cond-> (meta form)
      tag (assoc :raster.type/tag tag)
      (instance? Executable definition)
      (assoc :raster.host/parameters (mapv #(symbol (.getName ^Class %)) (.getParameterTypes ^Executable definition))))))

(defn- body-forms
  "The forms of a body, which the analyzer holds in one `do`."
  [{:keys [op body? statements ret] :as node}]
  (if (and (= :do op) body?) (mapv emit (concat statements [ret])) [(emit node)]))

(defn- binder
  "The name that a binding node binds, marked with the binding."
  [{:keys [form name]}]
  (cond-> form name (vary-meta assoc :raster.type/binding name)))

(defn- bindings-form [bindings] (into [] (mapcat (juxt binder (comp emit :init))) bindings))

(defn- arities-form
  "`arities` of the source, each with the body of its checked method. `before`
  is what stands in front of the body."
  [arities before methods]
  (map (fn [arity {:keys [body]}] (with-meta (concat (take before arity) (body-forms body)) (meta arity))) arities methods))

(defn- function-form [{[head & more] :form :keys [methods] :as node}]
  (let [[self arities] (split-with symbol? more)]
    (same node (concat [head] self
                       (if (vector? (first arities))
                         (first (arities-form [arities] 1 methods))
                         (arities-form arities 1 methods))))))

(defn- case-form [{:keys [form test default thens] :as node}]
  (let [[head _ shift mask _ clauses & more] form
        arms (map (fn [[k [constant]] {:keys [then]}] [k [constant (emit then)]]) clauses thens)]
    (same node (list* head (emit test) shift mask (emit default) (into (empty clauses) arms) more))))

(defn- try-form [{:keys [body catches finally] :as node}]
  (same node (concat ['try] (body-forms body)
                     (map (fn [{[head c e] :form :keys [body] :as clause}] (same clause (list* head c e (body-forms body))))
                          catches)
                     (when finally [(cons 'finally (body-forms finally))]))))

(defn- host-form
  "A call of a host member or a constructor, in the syntax it was written in."
  [{:keys [op target args] ::expansion/keys [written] :as node}]
  (let [[head receiver member] (or written (:form node))
        args (map emit args)]
    (cond (and written (or (= :new op) (not (.startsWith (name head) ".")))) (cons head args)
          written (list* head (emit target) args)
          (= :new op) (list* head receiver args)
          (seq? member) (list head (emit target) (with-meta (cons (first member) args) (meta member)))
          :else (list* head (emit target) member args))))

(defn- cast-of [carrier] (symbol "clojure.core" (name carrier)))

(defn- primitive?
  [{:keys [op val] ::keys [tag]}]
  (or (rule/carrier? tag) (and (= :const op) (number? val))))

(defn- invoke-form
  "A call, in the cast it needs unless that is written around it."
  [{f :fn :keys [args] :as node}]
  (let [call (fn [node args]
               (cond-> (same node (cons (emit (:fn node)) args))
                 (and (= :var (:op (:fn node))) (not-every? primitive? (:args node)))
                 (vary-meta assoc :raster.effect/object-operand true)))
        [{::nodes/keys [cast] :as arg}] args]
    (cond (::nodes/cast node) (same node (list (cast-of (::nodes/cast node)) (call node (map emit args))))
          (and cast (= :var (:op f)) (= (cast-of cast) (symbol (:var f))))
          (call node [(call arg (map emit (:args arg)))])
          :else (call node (map emit args)))))

(defn- scope-bodies [{:keys [bodies methods]}]
  (if methods (body-forms (:body (first methods))) (mapv emit bodies)))

(defn- with-carry
  "The form `out` of a kept node, with the carry of a fold marked."
  [{:keys [kept scopes]} [head a b & more :as out]]
  (let [carry (some-> scopes first :params first)
        marked (case kept
                 (raster.core/reduce! raster.core/scan raster.tensor/fold) (list* head (assoc a 0 (binder carry)) b more)
                 raster.par/reduce (list* head (binder carry) b more)
                 raster.par/scan (list* head a (binder carry) more)
                 out)]
    (with-meta marked (meta out))))

(defn- kept-form [{:keys [scopes outer rebuild] ::forms/keys [element] :as node}]
  (let [out (with-carry node (rebuild (mapv scope-bodies scopes) (mapv emit outer)))]
    (cond element (vary-meta out assoc :raster.type/element element)
          (contains? node ::forms/element) (vary-meta out dissoc :raster.type/element)
          :else out)))

(defn- with-metadata
  "A collection or function whose metadata is an expression."
  [{:keys [expr meta]}]
  (let [out (emit expr), metadata (emit meta)]
    (if (and (map? metadata) (instance? clojure.lang.IObj out) (= (coll? (:form expr)) (coll? out))
             (= (seq? (:form expr)) (seq? out)))
      (with-meta out metadata)
      (list 'clojure.core/with-meta out metadata))))

(defn- emit [{:keys [op form args] :as node}]
  (case op
    ::nodes/convert (list (rule/converter (:carrier node)) (emit (:expr node)))
    ::expansion/kept (kept-form node)
    :const (cond (::nodes/at node) (:val node)
                 (class? form) (symbol (.getName ^Class form))
                 :else form)
    (:local :var :the-var :quote :maybe-class :maybe-host-form ::expansion/as-written) form
    :do (same node (cons 'do (concat (map emit (:statements node)) [(emit (:ret node))])))
    (:let :loop :letfn) (same node (list* (first form) (bindings-form (:bindings node)) (body-forms (:body node))))
    :recur (same node (cons 'recur (map emit (:exprs node))))
    :if (same node (concat ['if (emit (:test node)) (emit (:then node))] (when (= 4 (count form)) [(emit (:else node))])))
    :case (case-form node)
    :try (try-form node)
    :fn (function-form node)
    :reify (same node (concat (take 2 form) (arities-form (drop 2 form) 2 (:methods node))))
    :invoke (invoke-form node)
    (:host-call :host-field :host-interop :new)
    ;; The checker retains a static receiver as a singleton Class value even
    ;; when the operands have not selected an overload. Keep its identity
    ;; across both imported names and dot syntax.
    (let [target (:target node) t (when (nodes/typed? target) (nodes/type-of target))
          owner (when (r/Value? t) (:val t))]
      (cond-> (same node (host-form node))
        (class? owner) (vary-meta assoc :raster.host/owner (symbol (.getName ^Class owner)))
        (not-every? primitive? args) (vary-meta assoc :raster.effect/object-operand true)))
    :set! (same node (list 'set! (emit (:target node)) (emit (:val node))))
    :throw (same node (list 'throw (emit (:exception node))))
    (:monitor-enter :monitor-exit) (same node (list (first form) (emit (:target node))))
    :with-meta (with-metadata node)
    ;; `emit-form` of the analyzer orders the entries of a map anew and drops
    ;; equal elements of a set.
    (:vector :set) (mex/rebuild-collection form (mapv emit (:items node)))
    :map (mex/rebuild-collection form (interleave (map emit (:keys node)) (map emit (:vals node))))
    (throw (ex-info "No source for a node of a typed program" {:reason :raster/bug :op op :form form}))))

(defn binding-kinds
  "The kind of every name that a checked program binds, by its binding."
  [{:keys [ast kind-of]}]
  (into {} (keep (fn [{:keys [op name] :as node}] (when (= :binding op) [name (dissoc (kind-of node) :const)])))
        (tree-seq (comp seq ast/children) ast/children ast)))

(defn- tagged
  "The tree with the tag of every value that is a number or an array of them, and
  of what selects a host member."
  [{:keys [op] :as node} kind-of selects?]
  (let [kind (kind-of node)
        tag (or (rule/held-carrier kind) (when (or selects? (rule/element-of kind)) (:tag kind)))
        host? (contains? #{:host-call :host-field :host-interop :new} op)]
    (cond-> (ast/update-children node #(tagged % kind-of host?)) tag (assoc ::tag tag))))

(defn source
  "The body of a checked program as its source forms."
  [{:keys [ast kind-of]}]
  (body-forms (:body (first (:methods (cond-> ast kind-of (tagged kind-of false)))))))

(defn- unconverted
  "The tree without the conversions of its literals and without what its types
  tell."
  [{:keys [op expr] ::nodes/keys [written] :as node}]
  (cond (= ::nodes/convert op) (unconverted expr)
        written {:op ::expansion/as-written :form written}
        :else (dissoc (ast/update-children node unconverted) :name ::nodes/cast ::forms/element :raster.compiler.core.typed-calls/call)))

(defn expansion
  "The body of a checked program as it was written, expanded to the closed core
  by the expansion that was checked."
  [{:keys [ast]}]
  (body-forms (unconverted (:body (first (:methods ast))))))

;; ================================================================
;; Source for Clojure's compiler
;; ================================================================

(defn- carrier-of
  "The carrier of an operand of a walked call, nil where it is not known."
  [x]
  (let [head (when (seq? x) (first x))]
    (cond (number? x) (:tag (rule/value-kind x))
          (and (symbol? head) (nil? (:raster.type/tag (meta x)))) ('#{int long float double} (symbol (name head)))
          :else (:raster.type/tag (meta x)))))

(defn- at [carrier x]
  (if (and (seq? x) (= (cast-of carrier) (first x))) x (list (cast-of carrier) x)))

(defn- narrowed
  "A value that Clojure holds in `double` or `long`, back at its carrier."
  [carrier x]
  (list (if (= 'float carrier) 'clojure.core/unchecked-float (cast-of carrier)) x))

(def ^:private int-operations
  "What wraps as the operations of `int` do, by operator and number of operands."
  '{["+" 2] clojure.core/unchecked-add-int, ["-" 2] clojure.core/unchecked-subtract-int
    ["*" 2] clojure.core/unchecked-multiply-int, ["-" 1] clojure.core/unchecked-negate-int
    ["quot" 2] clojure.core/unchecked-divide-int, ["rem" 2] clojure.core/unchecked-remainder-int
    ["abs" 1] Math/abs})

(defn- operation
  "One operation of `clojure.core` at the carrier of its result, nil for one
  that is no arithmetic at a known carrier."
  [op operands]
  (let [method (get arithmetic/host-method (name op) (name op))
        carrier (when (arithmetic/host-methods method)
                  (some-> (arithmetic/host-result method (map (comp keyword carrier-of) operands)) symbol))]
    (when ('#{int long float double} carrier)
      (let [operands (map #(at carrier %) operands)
            exact (when (= 'int carrier) (int-operations [(name op) (count operands)]))]
        (with-meta (cond exact (list* exact operands)
                         ('#{int float} carrier) (narrowed carrier (list* op operands))
                         :else (list* op operands))
          {:raster.type/tag carrier})))))

(defn- operations
  "A call of `clojure.core` as single operations, from left to right."
  [[op & [a & more :as operands] :as form]]
  (or (cond (next more) (reduce #(or (operation op [%1 %2]) (reduced nil)) operands)
            (or more (#{"-" "inc" "dec" "abs"} (name op))) (operation op operands))
      form))

(defn- held
  "`expr` where the names `binders` have their carriers."
  [binders expr]
  (let [narrow (filter #('#{int float} (:raster.type/tag (meta %))) binders)]
    (if (seq narrow) (list 'let* (into [] (mapcat (juxt identity #(narrowed (:raster.type/tag (meta %)) %))) narrow) expr) expr)))

(defn- carrying
  "A fold or scan whose last part sees its carry `acc` at the carrier it has."
  [form acc]
  (replace {acc (vary-meta acc dissoc :raster.type/tag)} (concat (butlast form) [(held [acc] (last form))])))

(defn- for-clojure [[head a b :as form]]
  (let [tag (:raster.type/tag (meta form))]
    (case head
      loop* (let [names (take-nth 2 a)
                  inits (map-indexed (fn [i init] (held (take i names) init)) (take-nth 2 (rest a)))]
              (list head (vec (interleave names inits)) (held names (list* 'do (drop 2 form)))))
      try (if ('#{int long float double} tag) (at tag form) form)
      raster.par/reduce (cond->> (carrying form a) ('#{int float} tag) (narrowed tag))
      (raster.par/scan raster.par/scan-exclusive) (carrying form b)
      (if (and (symbol? head) (= "clojure.core" (namespace head))) (operations form) form))))

(defn clojure-source
  "A walked body as source from which Clojure's compiler makes the same values.
  It computes `float` and `int` arithmetic in `double` and `long`, holds a loop
  local of these in them too, and boxes the value of a `try`. An `ftm` inside
  stays as it is, its macro does the same for its body."
  [form]
  (cond (and (seq? form) (contains? '#{quote ftm raster.core/ftm} (first form))) form
        (and (seq? form) (seq form)) (let [out (for-clojure (mex/walk-preserving-meta clojure-source identity form))]
                                       (cond-> out (nil? (meta out)) (with-meta (meta form))))
        (coll? form) (mex/walk-preserving-meta clojure-source identity form)
        :else form))
