(ns raster.compiler.core.inference
  "Type inference, dispatch resolution, typed macros, and expansion helpers.

  This is the layer between dispatch and the walker. Contains:
  - Literal/hint type inference
  - Field type registry
  - SoA registry helpers
  - Dispatch resolution (devirtualization)
  - Compatibility entry points for typed macros
  - Public API functions used by the walker

  All functions that need type information accept a unified type-env:
    {sym → {:tag dispatch-tag, :fn-info map?, :element dispatch-tag?}}
  This is the walker's canonical type representation."
  (:require [clojure.string :as str]
            [clojure.walk]
            [raster.compiler.core.applicability :as app]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.tensor-class :as tensor-class]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.typed-macros :as macros]
            [raster.compiler.core.value-completion :as completion]
            [raster.compiler.core.world :as world]
            [raster.compiler.ir.form :as form]))

;; ================================================================
;; Type-env accessors
;; ================================================================

(defn type-env-tag [env sym] (macros/type-env-tag env sym))

(defn type-env-fn-info
  "Look up fn-info for a symbol in the type-env."
  [type-env sym]
  (get-in type-env [sym :fn-info]))

(defn type-env-element
  "Look up the element type for an Object[] symbol in the type-env."
  [type-env sym]
  (get-in type-env [sym :element]))

;; ================================================================
;; Literal type inference
;; ================================================================

(defn literal-tag [form]
  (types/literal-tag form))

(defn hint-tag [form]
  (when-let [m (meta form)]
    (or (:raster.type/tag m)
        (:tag m))))

;; ================================================================
;; Field type registry
;; ================================================================

(defonce field-type-registry (atom {}))

(defn fields-of
  "The tags of the fields of a type by their names, or nil."
  [type-tag]
  (or (get @field-type-registry type-tag) (:fields (tensor-class/described type-tag))))
(defonce ^{:doc "Source declaration order for registered aggregate fields. A map is sufficient
for field lookup but is not an ABI: wide persistent maps need not retain insertion order. Scalar
replacement and resident value projection consume this vector so a logical aggregate has one
stable physical-leaf order on every backend."}
  field-order-registry
  (atom {}))

(defn register-field-types!
  "Register field types for a record/value type."
  ([type-tag fields]
   (register-field-types! type-tag fields (vec (keys fields))))
  ([type-tag fields field-order]
   (swap! field-type-registry assoc type-tag fields)
   (swap! field-order-registry assoc type-tag (vec field-order))
   fields))

(defn register-record-fields!
  "Auto-register field types for a defrecord class via Java reflection.
  Reads field names and type hints from the class's declared fields.
  Call after defrecord to enable keyword→field devirtualization."
  [^Class record-class]
  (let [type-tag (symbol (.getSimpleName record-class))
        declared-fields (->> (.getDeclaredFields record-class)
                             (remove #(java.lang.reflect.Modifier/isStatic
                                       (.getModifiers ^java.lang.reflect.Field %)))
                             ;; Skip Clojure's internal defrecord fields
                             (remove #(.startsWith (.getName ^java.lang.reflect.Field %) "__"))
                             vec)
        fields (reduce (fn [m ^java.lang.reflect.Field f]
                         (let [fname (.getName f)
                               ftype (.getType f)
                               tag (cond
                                     (= ftype Double/TYPE) 'double
                                     (= ftype Long/TYPE) 'long
                                     (= ftype Float/TYPE) 'float
                                     (= ftype Integer/TYPE) 'int
                                     (= ftype Boolean/TYPE) 'boolean
                                     (= ftype Byte/TYPE) 'byte
                                     (= ftype Short/TYPE) 'short
                                     (= ftype Character/TYPE) 'char
                                     (.isArray ftype) (symbol (.getSimpleName ftype))
                                     :else (symbol (.getName ftype)))]
                           (assoc m fname tag)))
                       {} declared-fields)]
    (register-field-types! type-tag fields
                           (mapv #(.getName ^java.lang.reflect.Field %) declared-fields))
    fields))

;; ================================================================
;; SoA registry helpers
;; ================================================================

(defn register-soa!
  "Register an auto-generated SoA companion for a scalar defvalue type."
  [scalar-tag soa-tag fields]
  (swap! types/soa-registry assoc scalar-tag {:soa-type-tag soa-tag :fields fields})
  (swap! types/soa-reverse-registry assoc soa-tag scalar-tag))

(defn soa-field-eligible?
  "Returns true if ftag is a primitive or a recursively SoA-eligible defvalue type."
  [ftag]
  (or (contains? types/primitive->array-tag ftag)
      (boolean (when-let [nested (get @field-type-registry ftag)]
                 (every? (fn [[_n t]] (soa-field-eligible? t)) nested)))))

(defn soa-eligible?
  "Returns true if all field tags are primitive or recursively SoA-eligible."
  [field-types]
  (and (seq field-types)
       (every? (fn [[_name tag]] (soa-field-eligible? tag)) field-types)))

(defn flatten-one-field
  "Recursively flatten a field to primitive leaves."
  [flat-prefix ftag get-path]
  (if-let [arr-tag (get types/primitive->array-tag ftag)]
    [{:name flat-prefix :element-tag ftag :array-tag arr-tag :get-path get-path}]
    (when-let [nested-fields (get @field-type-registry ftag)]
      (vec (mapcat (fn [[fname2 ftag2]]
                     (let [sname2 (clojure.core/name fname2)]
                       (flatten-one-field (str flat-prefix "_" sname2)
                                          ftag2
                                          (conj get-path sname2))))
                   nested-fields)))))

(defn build-aget-expr
  "Build code to read a value from SoA at index."
  [ftag flat-prefix soa-sym i-sym]
  (if (get types/primitive->array-tag ftag)
    (if (#{'double 'float 'long 'int} ftag)
      `(~ftag (aget (~(symbol (str "." flat-prefix)) ~soa-sym) ~i-sym))
      `(aget (~(symbol (str "." flat-prefix)) ~soa-sym) ~i-sym))
    (let [nested-fields (get @field-type-registry ftag)]
      `(~(symbol (str "->" (clojure.core/name ftag)))
        ~@(map (fn [[fname2 ftag2]]
                 (let [sname2 (clojure.core/name fname2)]
                   (build-aget-expr ftag2 (str flat-prefix "_" sname2) soa-sym i-sym)))
               nested-fields)))))

;; ================================================================
;; Field type inference
;; ================================================================

(def ^:private defrecord-method-names
  #{"size" "count" "empty" "get" "values" "clear" "put" "remove" "replace"
    "merge" "equals" "hashCode" "toString" "meta" "seq" "iterator"
    "entrySet" "keySet" "containsKey" "containsValue" "isEmpty"})

(defn infer-field-type
  "Infer the type of a record field access.
  type-env: {sym → {:tag, :fn-info, :element}}"
  [form type-env]
  (let [[accessor receiver interop?]
        (cond
          (and (seq? form) (= 2 (count form))
               (symbol? (first form))
               (let [n (clojure.core/name (first form))]
                 (and (str/starts-with? n ".") (> (count n) 1))))
          (let [n (clojure.core/name (first form))
                field (if (str/starts-with? n ".-") (subs n 2) (subs n 1))]
            [field (second form) (not (str/starts-with? n ".-"))])

          (and (seq? form) (= 2 (count form)) (keyword? (first form)))
          [(clojure.core/name (first form)) (second form) false]

          :else nil)]
    (when (and accessor (symbol? receiver))
      (when-let [receiver-tag (type-env-tag type-env receiver)]
        (when-let [fields (fields-of receiver-tag)]
          (when-not (and interop?
                         (contains? defrecord-method-names accessor)
                         (try
                           (let [cls (types/resolve-type-ref->class receiver-tag)]
                             (and cls (.isAssignableFrom clojure.lang.IRecord cls)))
                           (catch Exception _ false)))
            (get fields accessor)))))))

;; ================================================================
;; Dispatch resolution (for devirtualization)
;; ================================================================

(defn generic-fn?
  "Check if sym resolves to a generic function. Uses bare resolve (caller must bind *ns*)."
  [sym]
  (when (symbol? sym)
    (when-let [v (resolve sym)]
      (:raster.core/generic-function (meta v)))))

(defn generic-fn?*
  "Like generic-fn? but resolves sym in the given namespace."
  [source-ns sym]
  (when (symbol? sym)
    (when-let [v (ns-resolve source-ns sym)]
      (:raster.core/generic-function (meta v)))))

(defn dispatch-forms
  "Diagnostic scan of walked IR. Report typed calls and surviving calls to
   actual generic Vars, including application namespaces. Never load a
   namespace or dereference a Var. Unknown calls require separate backend
   admission checks."
  [expression]
  (letfn [(children [x]
            (cond
              (and (seq? x) (= 'quote (first x))) nil
              (completion/canonical-form? x) [(:operand (completion/canonical-parts x))]
              :else (seq x)))]
    (reduce (fn [out x]
              (let [head (when (seq? x) (first x))]
                (cond
                  (= '.invk head) (update out :typed conj x)
                  (and (qualified-symbol? head)
                       (when-let [ns (find-ns (symbol (namespace head)))]
                         (:raster.core/generic-function
                          (meta (.findInternedVar ns (symbol (name head)))))))
                  (update out :generic conj x)
                  :else out)))
            {:typed [] :generic []}
            (tree-seq coll? children expression))))

(defn- get-dispatch-table [sym]
  (when-let [v (resolve sym)]
    (when (var? v) (some-> (dispatch/live-table v) deref))))

(defn- tag-matches?
  ([inferred-tag ^Class method-cls]
   (tag-matches? inferred-tag method-cls nil))
  ([inferred-tag ^Class method-cls method-tag]
   (cond
     (nil? inferred-tag) true
     (= method-cls Object) true
     :else
     (let [inferred-cls (types/tag->check-class inferred-tag)
           class-ok? (and inferred-cls
                          (or (.isAssignableFrom method-cls inferred-cls)
                              (and (types/abstract-dispatch? method-cls)
                                   (app/assignable-from? method-cls inferred-cls))
                              (contains? (get types/numeric-widening inferred-cls) method-cls)))]
       (if (and class-ok? method-tag (types/compound-tag? method-tag))
         (if (types/compound-tag? inferred-tag)
           (= (types/compound-tag-params inferred-tag) (types/compound-tag-params method-tag))
           false)
         class-ok?)))))

(defn- resolve-method-entry-exact
  "Try to find an exact (or JVM-widening) match in the dispatch table."
  [methods arg-tags]
  (if (some nil? arg-tags)
    (let [matches (filterv (fn [entry]
                             (every? true? (map tag-matches? arg-tags
                                                (:check-classes entry)
                                                (:tags entry))))
                           methods)]
      (if (<= (count matches) 1)
        (first matches)
        (let [known-idxs (keep-indexed (fn [i t] (when t i)) arg-tags)]
          (if (empty? known-idxs)
            (when (= 1 (count matches)) (first matches))
            (let [dominated? (fn [entry]
                               (some (fn [other]
                                       (and (not (identical? entry other))
                                            (every? (fn [idx]
                                                      (let [ec (nth (:check-classes entry) idx)
                                                            oc (nth (:check-classes other) idx)]
                                                        (and (not (.equals ec oc))
                                                             (.isAssignableFrom ^Class ec oc))))
                                                    known-idxs)))
                                     matches))
                  refined (filterv (complement dominated?) matches)]
              (when (= 1 (count refined)) (first refined)))))))
    (let [matches (filterv (fn [entry]
                             (every? true? (map tag-matches? arg-tags
                                                (:check-classes entry)
                                                (:tags entry))))
                           methods)]
      ;; Prefer an entry whose tags EXACTLY equal the concrete arg-tags over one
      ;; that matches only via Object wildcards (the parametric `objects`/type-var
      ;; fallback). Both match float args, but the concrete `_m_floats_..` method
      ;; is the one to devirtualize to — otherwise resolution is order-dependent
      ;; (a freshly-registered specialization is appended AFTER the generic).
      (if (app/logical? methods)
        (app/select matches (mapv types/tag->check-class arg-tags))
        (or (first (filter #(= (:tags %) arg-tags) matches))
            (first matches))))))

(defn- resolve-method-entry
  "Match the supplied tuple. Conversion belongs to the caller or to an
  applicable method body. A missing method must remain a dispatch miss."
  [dispatch-table arg-tags]
  (when-let [methods (get dispatch-table (count arg-tags))]
    (when-let [entry (resolve-method-entry-exact methods arg-tags)]
      {:entry entry})))

(defn- choice
  "What of a selected method a caller depends on."
  [v entry]
  (when entry
    [(dispatch/method-identity entry) (:mangled-ns entry) (:typed-iface entry) (:promotion entry)
     (:raster.core/return-tag (meta (dispatch/backing-var v entry)))]))

(defn- select-method
  "The registered method of the generic `fn-sym` that these tags select, as
  `resolve-method-entry` gives it. A question of the basis."
  [fn-sym arg-tags]
  (let [v (resolve fn-sym)
        arg-tags (vec arg-tags)]
    (world/ask v [:method arg-tags]
               #(some-> (:raster.core/dispatch-table (meta v)) deref (resolve-method-entry arg-tags))
               #(choice v (:entry %)))))

(defn exact-method
  "The registered method of the generic in v at exactly these tags, or nil. A
  question of the basis."
  [v tags]
  (world/ask v [:exact tags] #(dispatch/method-at v tags) #(choice v %)))

(declare try-parametric-specialize!)

(defn promoted
  "The method of the generic in `v` to call instead of `selected`, with the
  walked operands for it. For a method that is a promotion these are the method
  it promotes to and the operands converted: `(* i k)` of a long and an int is
  `(* i (long k))`, one multiplication and not a call of the mixed method."
  [v {:keys [tags promotion] :as selected} operands]
  (if-let [to (when promotion (exact-method v promotion))]
    [to (mapv (fn [operand from to] (if (= from to) operand (list (symbol "clojure.core" (name to)) operand)))
              operands tags promotion)]
    [selected operands]))

(defn exact-or-specialized-method
  "`exact-method`, made from a parametric template first where there is none."
  [v tags]
  (when-not (dispatch/method-at v tags)
    (try-parametric-specialize! (symbol v) tags))
  (exact-method v tags))

(defn- parametric-template-registered?
  "True when a parametric (All [T]) template is registered for `fn-sym` (bare or
  namespace-qualified). Used to decide whether a specialization failure is a real
  hazard worth surfacing vs an expected speculative miss on a non-parametric fn."
  [fn-sym]
  (boolean
   (let [m @dispatch/parametric-registry
         fq (when-let [v (resolve fn-sym)]
              (symbol (str (:ns (meta v))) (str (:name (meta v)))))]
     (or (get m fn-sym) (and fq (get m fq))))))

(defn try-parametric-specialize!
  "When a concrete dispatch entry is not found but a parametric template exists,
  trigger specialization and return the new entry. This is the Julia model:
  specialize on first use at compile time, not just at runtime."
  [fn-sym arg-tags]
  (when (every? some? arg-tags)
    ;; Build fake args with the right types for dispatch to unify against
    (let [fake-args (mapv (fn [tag]
                            (case tag
                              doubles (double-array 0)
                              floats  (float-array 0)
                              ints    (int-array 0)
                              longs   (long-array 0)
                              double  0.0
                              float   (float 0.0)
                              long    0
                              int     (int 0)
                              ;; For user-defined types, try to find a constructor
                              nil))
                          arg-tags)]
      (when (every? some? fake-args)
        (try
          ;; Registration-only trigger: compile + register the concrete method
          ;; without INVOKING it. Invoking (try-parametric-dispatch) on these
          ;; degenerate trigger args (zero-length arrays, 0 scalars) crashes any
          ;; body that divides by a scalar param — a spurious specialization
          ;; "failure" that would silently drop the call to boxed dispatch.
          (some? (dispatch/try-parametric-register! fn-sym fake-args))
          (catch Exception e
            ;; try-parametric-dispatch returns nil (no throw) when no template
            ;; matches — an expected speculative miss. If it THREW, a parametric
            ;; template matched but its concrete specialization failed to compile.
            ;; The caller then falls back to the boxed parametric generic: correct
            ;; but unfused/slow. That is exactly the invisible-devirtualization-hole
            ;; failure mode, so surface it (only when a template is actually
            ;; registered, to avoid noise on unrelated speculative errors).
            (when (parametric-template-registered? fn-sym)
              (binding [*out* *err*]
                (println (str "WARNING: compile-time parametric specialization of "
                              fn-sym " " (vec arg-tags)
                              " failed — falling back to boxed generic dispatch (slow)."
                              " Cause: " (.getMessage e)))))
            nil))))))

(defn- parametric-fallback-entry?
  "True when a matched method entry is the GENERIC parametric fallback — an
  `objects`-tagged array param — at a position where the concrete arg tag
  carries a specific primitive-array element type (floats/doubles/…). In that
  case the `objects` entry only matches by boxing; a concrete specialization
  (T := that element type) is a strictly better, fusable, unboxed match. This is
  what lets an inner parametric call inside a monomorphized body resolve to the
  concrete `_m_floats_…-impl` instead of stopping at the boxed `_m_objects_T_`."
  [entry arg-tags]
  (boolean
   (some (fn [[et at]]
           (and (= 'objects et)
                (contains? '#{floats doubles ints longs bytes} at)))
         (map vector (:tags entry) arg-tags))))

(declare var-ref-tag)

(defn- method-signature
  "Project a selected registered method through its actual implementation Var.
   This projection does not specialize, register or execute a method."
  [fn-sym result]
  (when result
    (let [entry (:entry result)
          resolved (dispatch/backing-var (if (var? fn-sym) fn-sym (resolve fn-sym)) entry)
          actual-sym (when resolved
                       (symbol (str (:ns (meta resolved)))
                               (str (:name (meta resolved)))))]
      (when actual-sym
        (cond-> {:mangled-sym actual-sym
                 :tags (:tags entry)
                 :typed-impl (:typed-impl entry)
                 :typed-iface (:typed-iface entry)
                 :has-fn-params (boolean (:raster.core/has-fn-params (meta resolved)))
                 :return-tag (:raster.core/return-tag (meta resolved))}
          (:promotion entry) (assoc :promotion (:promotion entry))
          (contains? (:warning-meta entry) ::dispatch/parametric-bindings)
          (assoc :parametric-provenance
                 (select-keys (:warning-meta entry)
                              [::dispatch/parametric-bindings
                               ::dispatch/parametric-annotations])))))))

(defn promoted-call
  "`promoted` for a signature that `try-resolve-call` gave."
  [v signature operands]
  (let [[to operands] (promoted v signature operands)]
    [(if (identical? to signature) signature (method-signature v {:entry to})) operands]))

(defn registered-call-selection
  "Retain selected method priority even if implementation evidence is unavailable.
   Never invokes or specializes the method."
  [fn-sym arg-tags]
  (when (and (symbol? fn-sym) (every? some? arg-tags))
    (when (get-dispatch-table fn-sym)
      (when-let [selected (select-method fn-sym arg-tags)]
        {:tags (get-in selected [:entry :tags])
         :signature (method-signature fn-sym selected)}))))

(defn registered-call-signature
  "Query existing compiler dispatch selection for an exact argument-tag tuple.
   Returns selected implementation and declared result tag.
   Requires known tags; unlike try-resolve-call, never synthesizes arguments or
   specializes a parametric template. A nil result is not evidence of safety."
  [fn-sym arg-tags]
  (:signature (registered-call-selection fn-sym arg-tags)))

(defn try-resolve-call
  "Try to resolve a deftm call to a direct mangled call.
  type-env: {sym → {:tag, :fn-info, :element}}

  When no concrete entry exists but arg types are known, triggers parametric
  specialization (Julia-style JIT specialization at compile time). When only a
  generic parametric fallback (`objects`-tagged) matches concrete primitive-array
  args, it ALSO specializes and prefers the concrete entry — so a monomorphized
  compile pass devirtualizes inner parametric calls to their concrete element
  type instead of the boxed fallback.

  :promotion is in the answer only where every operand has exactly the tag of
  its parameter: a caller can then convert the operands itself."
  ([fn-sym arg-forms type-env]
   (try-resolve-call fn-sym arg-forms type-env nil))
  ([fn-sym arg-forms type-env extra-tags]
   (when-let [table (get-dispatch-table fn-sym)]
     (let [arg-tags (mapv (fn [form extra]
                            (or (when (symbol? form) (type-env-tag type-env form))
                                ;; A qualified primitive constant Var is typed by its declaration,
                                ;; just like the same reference in infer-arg-tag.  This keeps
                                ;; overload resolution independent of whether constant folding has
                                ;; already replaced the reference with its value.
                                (when (and (symbol? form) (namespace form))
                                  (var-ref-tag form))
                                (literal-tag form)
                                (hint-tag form)
                                ;; Cast expressions: (double x), (long x), etc.
                                (when (and (seq? form) (contains? types/primitive-info (first form)))
                                  (first form))
                                extra))
                          arg-forms (or extra-tags (repeat nil)))
           direct (:entry (resolve-method-entry table arg-tags))]
       ;; Without an entry, or with a generic parametric fallback that matched
       ;; concrete array args, specialize to the concrete element type.
       (when (or (nil? direct) (parametric-fallback-entry? direct arg-tags))
         (try-parametric-specialize! fn-sym arg-tags))
       ;; Asked last: a specialization made above is part of the answer.
       (let [signature (method-signature fn-sym (select-method fn-sym arg-tags))]
         (cond-> signature (not= arg-tags (:tags signature)) (dissoc :promotion)))))))

;; ================================================================
;; aget/rewritten-tag inference
;; ================================================================

(defn infer-aget-element-type
  "Infer the element type of an aget expression using element type from type-env."
  [form type-env]
  (when (and (seq? form) (descriptor/aget-op? (first form)) (>= (count form) 3))
    (let [arr-sym (second form)]
      (when (symbol? arr-sym)
        (type-env-element type-env arr-sym)))))

(defn- infer-array-element-type
  [array type-env]
  (when (symbol? array)
    (let [env-tag (type-env-tag type-env array)]
      (or (type-env-element type-env array)
          ;; Element dispatch tag carried on the symbol survives a re-walk whose environment
          ;; does not reach a captured array.
          (:raster.type/element (meta array))
          (get types/primitive-array-element-types env-tag)
          (get types/primitive-array-element-types (:tag (meta array)))
          (get @types/soa-reverse-registry env-tag)))))

(defn infer-aget-type
  "Infer the result type of an aget expression.
  type-env: {sym → {:tag, :fn-info, :element}}"
  [form type-env]
  (when (and (seq? form)
             (descriptor/aget-op? (first form))
             (>= (count form) 3))
    (let [arr-sym (second form)]
      (infer-array-element-type arr-sym type-env))))

(defn infer-atomic-add-type
  "Infer the old-value result of atomic-add! from its destination array element type.

  This is a dependent primitive contract, not arithmetic promotion: the atomic storage type
  fixes both the accepted update and the returned value."
  [form type-env]
  (when (and (seq? form)
             (descriptor/atomic-add-op? (descriptor/semantic-op form))
             (= 3 (count (descriptor/call-args form))))
    (let [destination (first (descriptor/call-args form))]
      (infer-array-element-type destination type-env))))

(def ^:private long-ops
  "The operations of Clojure on integers whose result is a `long`, as passes
   write them in the code they make."
  (into #{} (mapcat (fn [op] [op (symbol "clojure.core" (name op))]))
        '[bit-and bit-or bit-xor bit-not bit-shift-left bit-shift-right unsigned-bit-shift-right
          unchecked-add unchecked-subtract unchecked-multiply unchecked-negate unchecked-inc unchecked-dec]))

(def ^:private integer-division-ops
  '#{clojure.core/quot clojure.core/rem clojure.core/mod quot rem mod})

(defn- arithmetic-tag
  "Carrier of a clojure.core operator over operands with these tags. Nil unless
   every operand is known to be a primitive number: one unknown operand can be
   a dual, a symbol or a BigDecimal, and then the result is one too."
  [op tags]
  (when (and (seq tags) (every? #{'double 'float 'long 'int} tags))
    (cond (some #{'double} tags) 'double
          (some #{'float} tags) (if (some #{'long 'int} tags) 'double 'float)
          (contains? '#{/ clojure.core//} op) 'double
          (every? #{'int} tags) 'int
          :else 'long)))

(defn- join-tags
  "Tag of a value that has one of these tags, nil when that is not one number
   type. A branch that yields nil or false has no tag here, so the join has
   none either and later calls dispatch on the value."
  [tags]
  (cond (apply = tags) (first tags)
        (every? #{'double 'float 'long 'int} tags) (arithmetic-tag nil tags)))

(defn- value-branches
  "The branches of an `if` whose value the form can have. A missing else yields
   nil; recur and throw yield nothing."
  [[_ _ then else]]
  (remove #(and (seq? %) (contains? '#{recur throw} (first %))) [then else]))

(defn infer-expr-tag
  "Infer the type tag of an arbitrary expression given type-env.
  Handles symbols, literals, casts, aget, and deftm calls recursively.
  Used by infer-binding-tag to determine arg types of compound expressions."
  [expr type-env source-ns]
  (cond
    ;; Symbol: look up in type-env
    (symbol? expr)
    (or (type-env-tag type-env expr)
        ;; Const var
        (when (namespace expr)
          (try (when-let [v (ns-resolve source-ns expr)]
                 (when (and (var? v) (not (fn? @v)))
                   (literal-tag @v)))
               (catch Exception _ nil))))
    ;; Literal
    (not (seq? expr)) (literal-tag expr)
    ;; Seq expression
    :else
    (let [head (first expr)]
      (cond
        ;; Cast: (double x) → double
        (contains? types/primitive-info head) head
        ;; aget on typed array
        (descriptor/aget-op? head)
        (infer-aget-type expr type-env)
        ;; Value-returning atomic RMW: its old value has the destination element type.
        (descriptor/atomic-add-op? (descriptor/semantic-op expr))
        (infer-atomic-add-type expr type-env)
        (contains? long-ops head) 'long
        (contains? integer-division-ops head)
        (arithmetic-tag head (map #(infer-expr-tag % type-env source-ns) (rest expr)))
        ;; deftm generic call: resolve dispatch and get return tag
        (and (symbol? head) (generic-fn?* source-ns head))
        (let [arg-tags (mapv #(infer-expr-tag % type-env source-ns) (rest expr))]
          (when-let [resolved (binding [*ns* source-ns]
                                (try-resolve-call head (rest expr) type-env arg-tags))]
            (let [v (resolve (:mangled-sym resolved))]
              (when v
                (let [ret (or (:raster.core/return-tag (meta v))
                              (:tag (meta v)))]
                  (when (and ret (not= ret 'Object)) ret))))))
        ;; Scalar arithmetic (clojure.core/Math * + - / min max, …) over
        ;; primitive operands. Mirrors infer-arg-tag's scalar-op rule (the late
        ;; pipeline has it; this walk-time typer was missing it). Without this a
        ;; head-dim product `(* (long nq) (long hd))` — a Long dim arg to an
        ;; (All [T]) kernel like linear-nb — types as nil, so the call's overload
        ;; can't be confirmed, its (Array T) result stays UNtyped, and the walker
        ;; then devirtualizes the downstream parametric kernel (rope/gqa) to its
        ;; T=double DEFAULT — a double attention output that a float linear-nb
        ;; can't consume (the F5 composed-attention-block non-residency root).
        (descriptor/scalar-op? head)
        (if (descriptor/alength-op? head)
          'long
          (arithmetic-tag head (map #(infer-expr-tag % type-env source-ns) (rest expr))))
        ;; Unknown
        :else nil))))

(declare infer-rewritten-tag)

(defn- rewritten-scalar-op-tag
  "Tag of a REWRITTEN scalar-op form — clojure.core arithmetic (+ - * / min max …),
   aget, alength — by unifying its OPERAND tags.

   infer-rewritten-tag's var-resolution clause cannot type these: clojure.core's
   arithmetic vars carry no :tag, so `(clojure.core/+ (aget a i) 1.0)` resolved to
   the #'clojure.core/+ var, found no :tag, and typed as NIL. Every raster.numeric
   call CONSUMING that result (e.g. `(n/sqrt (+ …))`) then lost its operand tag, so
   its overload could not be confirmed and the call stayed UNDEVIRTUALIZED — which on
   a GPU target trips the fixpoint typedness census (CPU silently falls back to the
   ~100x-slower IFn.invoke). This is the same scalar-op typing gap d915365 closed in
   infer-expr-tag; the REWRITTEN-form reader needed it too.

   SCOPE — this fallback types ARITHMETIC forms only, but its OPERAND reader also
   understands aget/alength (element reads under arithmetic): `clojure.core/aget` —
   the spelling the walker leaves behind after lowering `raster.arrays/aget` — is in
   aget-op? but NOT in known-scalar-ops, and infer-rewritten-tag's var clause can't
   type it, so `(+ (aget a i) (aget a j))` stayed untyped whenever neither operand
   was a literal. A BARE top-level aget deliberately still returns nil here: typing
   it flips the value from the boxed emission the bytecode emitter currently pairs
   with untyped case*/loop merges to a primitive one — matrix-norm's `(aget S 0)`
   2-norm branch then expects a primitive double at the case merge while the sibling
   loop branches still box theirs → 'Stack size mismatch' VerifyError. That is a
   pre-existing case*-merge boxing inconsistency in the emitter (see
   bc-compiler known issues), not a reason to lose the arithmetic coverage; when the
   emitter unifies case-branch boxing this can graduate to a plain infer-aget-type
   branch.

   SOUNDNESS: the unification only fires when EVERY operand's tag is known AND
   primitive-numeric. Both relaxations are miscompiles, found the hard way (7 suite
   errors on the keep-over-partial-info draft of this rule):
     * partial coverage — `(* x 2.0)` with x UNTYPED unified over just the literal
       to 'double; but x is a Sym/Dual in the Dual{Sym} initiality flows and the ODE
       Dual sensitivity path, so the consuming op devirtualized to a Number-casting
       specialization → ClassCastException (Sym/Dual cannot be cast to Number).
     * non-primitive tags — operands tagged Dual/Sym/etc. fell through a
       primitives-only cond to a bogus default. A boxed-carrier scalar op is exactly
       what runtime dispatch is FOR; this rule must stay out of its way (nil)."
  [head form type-env]
  (when (and (descriptor/scalar-op? head)
             (not (descriptor/aget-op? head))
             (not (descriptor/alength-op? head)))
    (let [operand-tag (fn operand-tag [a]
                        (or (when (seq? a)
                              (let [h (first a)]
                                (cond
                                  (descriptor/alength-op? h) 'long
                                  (descriptor/aget-op? h) (infer-aget-type a type-env)
                                  :else (infer-rewritten-tag a nil type-env))))
                            (literal-tag a)
                            (when (symbol? a) (type-env-tag type-env a))))]
      (arithmetic-tag head (map operand-tag (rest form))))))

(defn- prim-class->tag
  "Map a (boxed or primitive) numeric Class to a raster type tag, else nil."
  [c]
  (condp = c
    Double/TYPE 'double Float/TYPE 'float Long/TYPE 'long Integer/TYPE 'int
    java.lang.Double 'double java.lang.Float 'float java.lang.Long 'long java.lang.Integer 'int
    nil))

(defn static-method-return-tag
  "Return tag of a Java static-method call (Class/method args…) via reflection,
   resolving overloads by the args' inferred tags. nil if the class/method can't be
   resolved or the overload stays ambiguous. This lets the inference type interop
   like (Math/floor x) → double, so arithmetic over it devirtualizes AT WALK TIME
   (and thus carries :raster.type/tag), rather than falling back to a later,
   weaker-typed resolution. TC reflects the same return type into :tag; this is the
   raster-side equivalent that feeds :raster.type/tag."
  [head args type-env]
  (when (and (symbol? head) (namespace head))
    (when-let [cls (try (resolve (symbol (namespace head))) (catch Throwable _ nil))]
      (when (class? cls)
        (let [mn (name head)
              n  (count args)
              cand (filter (fn [^java.lang.reflect.Method m]
                             (and (= mn (.getName m))
                                  (java.lang.reflect.Modifier/isStatic (.getModifiers m))
                                  (= n (.getParameterCount m))))
                           (.getMethods cls))
              rets (distinct (map (fn [^java.lang.reflect.Method m] (prim-class->tag (.getReturnType m))) cand))]
          (cond
            ;; unambiguous (e.g. floor, sqrt) — every overload returns the same prim
            (and (= 1 (count rets)) (first rets)) (first rets)
            ;; overloaded (e.g. abs, min, max) — pick by the args' inferred tags
            (seq cand)
            (let [atags (mapv (fn [a] (or (when (symbol? a) (type-env-tag type-env a))
                                          (literal-tag a)
                                          (when (seq? a) (infer-rewritten-tag a nil type-env))))
                              args)]
              (some (fn [^java.lang.reflect.Method m]
                      (when (= atags (mapv prim-class->tag (.getParameterTypes m)))
                        (prim-class->tag (.getReturnType m))))
                    cand))
            :else nil))))))

(defn infer-rewritten-tag
  "Infer the return type tag of a rewritten expression.
  type-env: {sym → {:tag, :fn-info, :element}} (optional, for dispatched calls)"
  ([rewritten-form]
   (infer-rewritten-tag rewritten-form nil nil))
  ([rewritten-form original-form type-env]
   (when (seq? rewritten-form)
     (let [head (first rewritten-form)]
       (or
        (cond
           ;; Primitive cast — (double x), (long x), etc.
          (and (not (contains? type-env head))
               (or (descriptor/cast-result-tag head)
                   (contains? types/primitive-info head)))
          (or (descriptor/cast-result-tag head) head)

           ;; if/when expression — result type = numeric unification of the
           ;; branch types (widen mismatched numeric branches to the larger).
           ;; MUST precede the symbol-head clause below, which would otherwise
           ;; match 'if (a symbol) and short-circuit to nil. Without this, a
           ;; local bound to (if …) is untyped → downstream mixed-precision
           ;; arithmetic on it (double gc × float diff) falls to the boxing
           ;; variadic dispatch (~96x Valhalla / ~888x GraalVM in float kernels).
          (= 'if head)
          (let [branch-tag (fn [b] (or (infer-rewritten-tag b nil type-env)
                                       (literal-tag b)
                                       (when (symbol? b) (type-env-tag type-env b))))]
            (some->> (value-branches rewritten-form) seq (map branch-tag) join-tags))

           ;; Devirtualized call (a var) — or a Java static method (Class/method)
          (and (symbol? head) (not= '.invk head))
          (or (when-let [v (try (resolve head) (catch Throwable _ nil))]
                (or (:raster.core/return-tag (meta v))
                    (:tag (meta v))))
              (static-method-return-tag head (rest rewritten-form) type-env)
              ;; LAST — a scalar op whose var carries no :tag (clojure.core arithmetic).
              ;; Placed as a fallback so it can never shadow a var's declared return tag
              ;; or a resolved static-method overload: it only fills a slot that was nil.
              (rewritten-scalar-op-tag head rewritten-form type-env))

           ;; .invk call
          (and (= '.invk head) (symbol? (second rewritten-form)))
          (let [impl-sym (second rewritten-form)
                impl-name (name impl-sym)
                impl-ns (namespace impl-sym)]
            (or
               ;; Check impl-sym metadata first (fn-param .invk has :raster.type/ret-tag)
             (:raster.type/ret-tag (meta impl-sym))
               ;; Resolve from method var (mangled deftm -impl convention)
             (when (and impl-ns (.endsWith ^String impl-name "-impl"))
               (let [method-name (subs impl-name 0 (- (count impl-name) 5))
                     method-var (resolve (symbol impl-ns method-name))]
                 (when method-var
                   (or (:raster.core/return-tag (meta method-var))
                       (:tag (meta method-var))))))))

           ;; Dispatched call (original form with known arg types)
          (and original-form type-env (seq? original-form) (symbol? (first original-form)))
          (when (get-dispatch-table (first original-form))
            (let [arg-tags (mapv (fn [a] (or (when (symbol? a) (type-env-tag type-env a))
                                             (literal-tag a)))
                                 (rest original-form))]
              (when-let [{:keys [entry]} (select-method (first original-form) arg-tags)]
                (let [v (dispatch/backing-var (resolve (first original-form)) entry)]
                  (when v
                    (or (:raster.core/return-tag (meta v))
                        (:tag (meta v))))))))

          :else nil)
         ;; Fallback: form-level :raster.type/tag metadata (set by walker handlers,
         ;; e.g. par/reduce sets {:raster.type/tag acc-tag} on the walked result)
        (:raster.type/tag (meta rewritten-form)))))))

;; ================================================================
;; Array constructor inference
;; ================================================================

(def ^:private alloc-sym->array-tag
  "Array constructor symbol -> array type tag (from centralized registry)."
  descriptor/alloc-sym->array-tag)

;; ================================================================
;; Compound inference helpers (used by walker)
;; ================================================================

(def ^:dynamic *trace-inference*
  "When true, infer-binding-tag prints provenance information for each
  inferred type. Useful for debugging inference failures."
  false)

(defn- trace-inferred [sym tag provenance]
  (when *trace-inference*
    (println (str "  INFER " sym " → " tag " [" provenance "]")))
  tag)

(defn infer-binding-tag
  "Infer the dispatch tag for a let binding.
  type-env: {sym → {:tag, :fn-info, :element}}

  The walker asks for a binding that the typed program gives no type, and for
  source that is not checked."
  [sym init rewritten-init type-env {:keys [source-ns]}]
  (or
   ;; Explicit ^tag metadata — user override, authoritative
   (when-let [t (hint-tag sym)]
     (trace-inferred sym t :hint))
   (when-let [t (literal-tag init)]
     (trace-inferred sym t :literal))
   ;; Symbol alias — propagate known type
   (when-let [t (when (symbol? init) (type-env-tag type-env init))]
     (trace-inferred sym t :env))
   ;; Object[] element type
   (when-let [t (infer-aget-element-type init type-env)]
     (trace-inferred sym t :element))
   ;; Typed array aget
   (when-let [t (infer-aget-type init type-env)]
     (trace-inferred sym t :aget))
   ;; An atomic RMW returns the destination's old element value. Derive it from the same
   ;; authoritative array fact as aget; do not guess from the update operand or consumer.
   (when-let [t (or (infer-atomic-add-type init type-env)
                    (infer-atomic-add-type rewritten-init type-env))]
     (trace-inferred sym t :atomic-old-value))
   ;; Record field type
   (when-let [t (infer-field-type init type-env)]
     (trace-inferred sym t :field))
   ;; Primitive cast — cheap structural check
   (when-let [t (when (and (seq? init) (contains? types/primitive-info (first init)))
                  (first init))]
     (trace-inferred sym t :cast))
   ;; Array allocation — cheap structural check
   (when-let [t (when (and (seq? init) (contains? alloc-sym->array-tag (first init)))
                  (get alloc-sym->array-tag (first init)))]
     (trace-inferred sym t :array-alloc))
   ;; if/when result — type from the (walked) branches (see infer-rewritten-tag).
   ;; A local bound to (if …) is otherwise untyped, forcing downstream
   ;; mixed-precision arithmetic onto the boxing variadic path.
   (when-let [t (when (and (seq? rewritten-init) (= 'if (first rewritten-init)))
                  (infer-rewritten-tag rewritten-init init type-env))]
     (trace-inferred sym t :if))
   ;; Fn-info return type
   (when-let [t (when (and (seq? init) (symbol? (first init)))
                  (when-let [info (type-env-fn-info type-env (first init))]
                    (let [ret (:ret-tag info)]
                      (when (and ret (not= ret 'void) (not= ret 'Object)) ret))))]
     (trace-inferred sym t :fn-ret))
   ;; Deftm call return type — needed during incremental walk for typed
   ;; macros (broadcast!, reduce!) that run mid-walk and need to know
   ;; which bindings are arrays.
   (when-let [t (when (and (seq? init) (symbol? (first init)))
                  (let [fn-sym (first init)
                        src-ns (or source-ns *ns*)]
                    (when (generic-fn?* src-ns fn-sym)
                      (let [arg-tags (mapv (fn [a]
                                             (infer-expr-tag a type-env src-ns))
                                           (rest init))]
                        (when-let [resolved (binding [*ns* src-ns]
                                              (try-resolve-call fn-sym (rest init) type-env arg-tags))]
                          (let [v (resolve (:mangled-sym resolved))]
                            (when v
                              (let [ret (or (:raster.core/return-tag (meta v))
                                            (:tag (meta v)))]
                                (when (and ret (not= ret 'Object)) ret)))))))))]
     (trace-inferred sym t :deftm-return))
   ;; .invk return type — check both rewritten-init (walker just devirtualized)
   ;; and init (fixpoint re-walk of already-devirtualized code).
   (when-let [t (let [invk-form (cond
                                  (and (seq? rewritten-init) (= '.invk (first rewritten-init)))
                                  rewritten-init
                                  (and (seq? init) (= '.invk (first init)))
                                  init
                                  :else nil)]
                  (when (and invk-form (symbol? (second invk-form)))
                    (let [impl-sym (second invk-form)
                          ret-from-meta (:raster.type/ret-tag (meta impl-sym))]
                      (or (when (and ret-from-meta (not= ret-from-meta 'Object))
                            ret-from-meta)
                          (let [v (try (ns-resolve (or source-ns *ns*) impl-sym)
                                       (catch Exception _ nil))]
                            (when v
                              (let [ret (or (:raster.core/return-tag (meta v))
                                            (:tag (meta v)))]
                                (when (and ret (not= ret 'Object)) ret))))))))]
     (trace-inferred sym t :invk-return))
   ;; Mangled deftm call return type — after fixpoint re-walks AD-generated code,
   ;; calls may be already-mangled (e.g. raster.arrays/zeros-like_m_floats_long)
   ;; rather than generic names or .invk forms. Look up the var's return-tag directly.
   (when-let [t (when (and (seq? init) (symbol? (first init)))
                  (let [fn-sym (first init)
                        src-ns (or source-ns *ns*)]
                    (when-not (generic-fn?* src-ns fn-sym)
                      (let [v (try (ns-resolve src-ns fn-sym) (catch Exception _ nil))]
                        (when (and v (var? v))
                          (let [ret (or (:raster.core/return-tag (meta v))
                                        (:tag (meta v)))]
                            (when (and ret (not= ret 'Object)) ret)))))))]
     (trace-inferred sym t :mangled-return))
   ;; Compound shape inference — Raster-specific shape lattice
   (when-let [t (when (seq? init)
                  (let [arg-tags (mapv (fn [a]
                                         (cond (symbol? a) (type-env-tag type-env a)
                                               :else (literal-tag a)))
                                       (rest init))]
                    (when (some types/compound-tag? arg-tags)
                      (types/infer-shape-from-rules (first init) arg-tags))))]
     (trace-inferred sym t :shape-rules))))

(defn infer-element-tag
  "Infer the element type for a let binding (for Object[] parametric dispatch).
  Returns the element tag to store, or nil if not applicable.
  Only propagates element types from direct aliasing or aget — never inherits
  from unrelated type-env entries."
  [init tag type-env]
  (cond
    ;; Direct alias: x = y where y has an element type
    (and (symbol? init) (type-env-element type-env init))
    (type-env-element type-env init)
    ;; aget on typed Object[]: element type from the array's element
    (and (= tag 'objects) (infer-aget-element-type init type-env))
    (infer-aget-element-type init type-env)
    :else nil))

(defn compute-binding-hint
  "Compute the :tag metadata hint for a let binding, or nil."
  [tag sym]
  (when (and tag (not (hint-tag sym)))
    (case tag
      ;; Primitive arrays: always hint (Clojure needs these for aget/aset)
      (doubles longs ints floats bytes shorts chars booleans) tag
      ;; Bare primitives: never hint (conflicts with primitive initializers)
      (long double int float boolean byte short char) nil
      ;; Boxed primitives: never hint (conflicts with primitive initializers
      ;; in loop bindings like [best-val (double expr)])
      (Double Long Float Integer Boolean Byte Short Character
              java.lang.Double java.lang.Long java.lang.Float java.lang.Integer
              java.lang.Boolean java.lang.Byte java.lang.Short java.lang.Character
              Number) nil
      ;; Reference types: resolve to class name
      (let [cls (types/tag->check-class tag)]
        (if (and cls (not= cls Object))
          (symbol (.getName ^Class cls))
          tag)))))

;; ================================================================
;; Type environment construction — single source of truth
;; ================================================================

(defn build-param-type-env
  "Build a walker type-env from deftm parameter annotations.
  Returns {sym → {:tag dispatch-tag, :element element-tag?, :fn-info map?}}.

  This is the SINGLE source of truth for param→type-env construction.
  Used by: prepare-typed-body (core.clj), walk-body-with-tc (pipeline.clj),
  pe-rewalk (rewalk.clj). All three MUST use this function — divergent
  type-env construction causes devirtualization inconsistencies."
  ([params tags]
   (build-param-type-env params tags nil))
  ([params tags annotations]
   (reduce (fn [te [p ann tag]]
             (let [;; Extract element type from (Array Class) annotations
                   element (when (and (sequential? ann) (= 'Array (first ann)))
                             (let [elem (second ann)]
                               (when (and elem (symbol? elem) (not= elem 'Object)
                                          (not (contains? types/primitive-array-element-types elem)))
                                 elem)))
                   ;; Extract fn-info from (Fn [...]) annotations
                   fn-info (when ann (types/annotation->fn-info ann))]
               (cond-> te
                 (or (and tag (not= tag 'Object)) element fn-info)
                 (assoc (with-meta p nil)
                        (cond-> {:tag (or tag 'Object)}
                          element (assoc :element element)
                          fn-info (assoc :fn-info fn-info))))))
           {} (map vector params
                   (or annotations (repeat nil))
                   (or tags (repeat 'Object))))))

;; ================================================================
;; Symbol qualification (moved from inline.clj to break cycle)
;; ================================================================

(defn qualify-body-symbols
  "Qualify unqualified symbols in a walked body to their source namespace.
	Skips: params, special forms, Java classes, already-qualified symbols."
  [body source-ns param-set]
  (let [;; Symbols that should not be namespace-qualified: form heads,
        ;; cast/alloc/array ops, and special literals. Uses centralized
        ;; registries so adding a new form/op automatically excludes it.
        non-qualifiable?
        (fn [sym]
          (or (contains? form/known-form-heads sym)
              (descriptor/cast-op? sym)
              (descriptor/alloc-op? sym)
              (descriptor/aget-op? sym)
              (descriptor/aset-op? sym)
              (= 'alength sym)))
        qualify (fn qualify [expr bound]
                  (cond
                    (symbol? expr)
                    (cond
                      (or (contains? param-set expr)
                          (contains? bound expr)
                          (non-qualifiable? expr))
                      expr
                      (and (not (namespace expr))
                           (let [name-str (name expr)]
                             (and (seq name-str)
                                  (Character/isUpperCase ^char (first name-str)))))
                      (let [resolved (try (ns-resolve source-ns expr) (catch Exception _ nil))]
                        (cond
                          (var? resolved)
                          (symbol (str (.name (.ns ^clojure.lang.Var resolved)))
                                  (str (.sym ^clojure.lang.Var resolved)))
                          ;; Bare class name (e.g. (new Foo ...), (catch Foo e),
                          ;; or a class in value position): qualify to its FQN so
                          ;; the backend resolves it with no ns context.
                          (class? resolved)
                          (symbol (.getName ^Class resolved))
                          :else expr))
                      (and (namespace expr)
                           (try (the-ns (symbol (namespace expr))) true
                                (catch Exception _ false)))
                      expr
                      ;; Java static-call head `Class/method` where the namespace
                      ;; part is a simple (imported) class name, not a loaded ns:
                      ;; qualify Class to its FQN so the backend resolves it with no
                      ;; ns context (e.g. MemorySegment/ofArray ->
                      ;; java.lang.foreign.MemorySegment/ofArray when inlined out of
                      ;; the ns that imported it).
                      (and (namespace expr)
                           (class? (try (ns-resolve source-ns (symbol (namespace expr)))
                                        (catch Exception _ nil))))
                      (symbol (.getName ^Class (ns-resolve source-ns (symbol (namespace expr))))
                              (name expr))
                      :else
                      (if-let [v (try (ns-resolve source-ns expr) (catch Exception _ nil))]
                        (cond
                          ;; var: qualify to ns/sym
                          (var? v) (symbol (str (.name (.ns ^clojure.lang.Var v)))
                                           (str (.sym ^clojure.lang.Var v)))
                          ;; bare class name (e.g. macroexpand canonicalized (X. a)
                          ;; -> (new X a), exposing X): qualify to its FQN
                          (class? v) (symbol (.getName ^Class v))
                          :else expr)
                        expr))
                    (seq? expr)
                    (let [h (first expr)]
                      (case (when (symbol? h) (symbol (name h)))
                        (let* loop*)
                        (let [bindings (second expr)
                              pairs (partition 2 bindings)
                              new-bindings
                              (loop [ps (seq pairs) b bound acc []]
                                (if-not ps
                                  (vec (mapcat identity acc))
                                  (let [[sym init] (first ps)
                                        qinit (qualify init b)
                                        b' (conj b sym)]
                                    (recur (next ps) b' (conj acc [sym qinit])))))
                              new-bound (into bound (map first pairs))
                              body-forms (drop 2 expr)
                              qbody (map #(qualify % new-bound) body-forms)]
                          (with-meta (apply list h new-bindings qbody) (meta expr)))
                        fn*
                        (let [arities (rest expr)
                              qualify-arity
                              (fn [arity]
                                (let [params-vec (first arity)
                                      fn-bound (into bound (filter symbol? params-vec))
                                      qbody (map #(qualify % fn-bound) (rest arity))]
                                  (apply list params-vec qbody)))]
                          (with-meta
                            (if (vector? (first arities))
                              (let [params-vec (first arities)
                                    fn-bound (into bound (filter symbol? params-vec))
                                    qbody (map #(qualify % fn-bound) (rest arities))]
                                (apply list h params-vec qbody))
                              (apply list h (map qualify-arity arities)))
                            (meta expr)))
                        (with-meta (apply list (map #(qualify % bound) expr)) (meta expr))))
                    (vector? expr) (mapv #(qualify % bound) expr)
                    :else expr))]
    (qualify body #{})))

;; ================================================================
;; Late-pipeline type inference (moved from inline.clj to break cycle)
;; ================================================================

(defn- var-ref-tag
  "Type tag for a QUALIFIED symbol that resolves to a constant Var — taken from
  the var's declared `:tag` (e.g. `(def ^{:tag 'double} pi ...)`) or, for a
  `:const` var, its numeric value's class. Returns nil for functions, generic
  dispatch vars, classes, and untagged non-const vars.

  This is the robust path for typing references to numeric constants like
  `raster.numeric/pi`: it does not depend on the (context-sensitive) constant
  fold firing — the declared tag alone lets dispatch on the reference
  devirtualize. Only consulted as a fallback after env + symbol metadata miss."
  [sym]
  (try
    (when-let [v (resolve sym)]
      (when (and (var? v) (not (:raster.core/generic-function (meta v))))
        (let [m (meta v)
              t (:tag m)]
          (cond
            (contains? '#{double float long int} t) t
            (:const m) (condp instance? @v
                         Double 'double
                         Float  'float
                         Long   'long
                         Integer 'int
                         nil)))))
    (catch Throwable _ nil)))

(defn- late-env-tag
  "Return `sym`'s dispatch tag from either compiler type-environment shape.

   The walker carries the canonical rich entry
   `{sym {:tag tag :element element-tag ...}}`; later scalar passes retain the
   historical compact `{sym tag}` projection.  `infer-arg-tag` is shared by both
   layers, so environment access belongs here instead of at individual operation
   cases."
  [env sym]
  (let [entry (get env sym)]
    (if (map? entry) (:tag entry) entry)))

(defn- late-env-element-tag
  "Return the explicitly retained element tag from a rich type environment."
  [env sym]
  (let [entry (get env sym)]
    (when (map? entry) (:element entry))))

(defn mask-unknown-local
  "Remove stale use-site type metadata only for an explicitly unknown lexical local.
   Shares the walker's policy across rich and compact compiler environments."
  [expression environment]
  (if (and (symbol? expression) (contains? environment expression)
           (nil? (late-env-tag environment expression)))
    (vary-meta expression dissoc :tag :raster.type/tag
               :raster.type/element :raster.type/fn-info)
    expression))

(defn infer-scalar-intrinsic-dtype
  "Infer a fixed-arity value intrinsic result from independently proved operand dtypes.
   JVM-representable operands use the ordinary dispatch inference. Homogeneous half
   arithmetic is a closed kernel-language domain, not a fictitious JVM primitive tag.
   A mixed floating domain widens half to Float before ordinary promotion; mixed
   non-floating domains require explicit conversion. Unknown operands prove nothing."
  [operation operand-dtypes source-ns]
  (when (and (seq operand-dtypes) (every? some? operand-dtypes)
             (let [intrinsic (intrinsics/descriptor (intrinsics/canonical operation))]
               (and intrinsic (= (:arity intrinsic) (count operand-dtypes))
                    (not= :cmp (:kind intrinsic)))))
    (let [operand-dtypes (mapv dtype/canon operand-dtypes)
          canonical (intrinsics/canonical operation)
          tags (mapv #(get (dtype/info %) :scalar-tag) operand-dtypes)
          tags (if (and (some #{:half} operand-dtypes)
                        (every? dtype/fp-dtype? operand-dtypes))
                 (mapv #(or % 'float) tags)
                 tags)]
      (cond
        (and (some #{:half} operand-dtypes)
             (not (intrinsics/accepts-scalar-dtype? canonical :half)))
        nil

        (and canonical (= :half (first operand-dtypes))
             (apply = operand-dtypes)
             (not= :cmp (:kind (intrinsics/descriptor canonical)))
             (intrinsics/accepts-scalar-dtype? canonical :half))
        :half

        (every? some? tags)
        (let [parameters (mapv #(symbol (str "%source-operand" %))
                               (range (count tags)))
              environment (into {} (map (fn [id tag] [id {:tag tag}]) parameters tags))]
          (some-> (infer-expr-tag (apply list operation parameters) environment source-ns)
                  dtype/dtype-for-scalar-tag))

        :else nil))))

(defn infer-arg-tag
  "Infer the type tag of an expression in the late pipeline.
   Priority: env lookup → :tag metadata → resolved-var tag → structural analysis.
   Metadata-based inference is the primary mechanism."
  [expr env]
  (cond
    ;; A present local with unknown type masks outer/retained evidence, exactly as
    ;; the walker masks nil-tag local records. Absence and unknown are not the same.
    (symbol? expr) (if (contains? env expr)
                     (late-env-tag env expr)
                     (or (:raster.type/tag (meta expr))
                         (:tag (meta expr))
                         (when (namespace expr) (var-ref-tag expr))))
    (number? expr) (condp instance? expr
                     Double 'double
                     Float 'float
                     Long 'long
                     Integer 'int
                     nil)
    (not (seq? expr)) nil
    :else
    (or (:raster.type/tag (meta expr))
        (:tag (meta expr))
        (let [head (first expr)]
          (cond
            ;; A lexical operator is not its same-named global/cast descriptor.
            (contains? env head) nil
            (and (not (contains? env head))
                 (descriptor/cast-result-tag head))
            (descriptor/cast-result-tag head)
            (contains? #{'short 'char 'boolean} head) head
            ;; par/reduce needs no arm here — the :result-type facet arm below
            ;; types it ([:arg 1], the init accumulator; see op-descriptor).
            ;; par/scan stays inline: it returns its OUT array (arg 0) looked up
            ;; via env/:tag only — a bespoke rule that also SHADOWS the generic
            ;; form-info :return-type-arg arm near the end of this cond (whose
            ;; non-mutating default of arg 1 would be wrong for scan).
            (contains? #{'raster.par/scan 'par/scan} head)
            (let [out-sym (second expr)]
              (when (symbol? out-sym)
                (or (late-env-tag env out-sym) (:tag (meta out-sym)))))
            ;; Allocations: handle both direct (double-array size)
            ;; and devirtualized (.invk zeros-like_m_...-impl ref size) forms.
            ;; Stays inline rather than a :result-type facet entry: the rule is a
            ;; COMPOUND (fixed constructor tag from alloc-sym->array-tag — data
            ;; that already lives in op-descriptor — else same-as-first-arg for
            ;; dynamic allocators) resolved over mangled deftm names via
            ;; alloc-op?/name-stripping, which exact-symbol facet lookup can't do.
            (let [op (form/effective-op expr)]
              (and (symbol? op) (descriptor/alloc-op? op)))
            (let [op (form/effective-op expr)
                  args (form/effective-args expr)]
              (or (get descriptor/alloc-sym->array-tag (symbol (name op)))
                  ;; Dynamic allocators (zeros-like, aclone, alloc-like, similar):
                  ;; return the same array type as their first argument
                  (when-let [ref-arg (first args)]
                    (infer-arg-tag ref-arg env))))
            ;; aget stays inline rather than :element-of-first-arg: its element
            ;; map covers short/char/boolean arrays, which have no dtype-info row
            ;; (the facet derives from dtype-info), and its array tag is looked up
            ;; via env/:tag only — routing through the facet would narrow it.
            (descriptor/aget-op? head)
            (when (symbol? (second expr))
              (let [arr-sym (second expr)
                    arr-tag (or (late-env-tag env arr-sym) (:tag (meta arr-sym)))]
                (or (late-env-element-tag env arr-sym)
                    (:raster.type/element (meta arr-sym))
                    (get types/primitive-array-element-types arr-tag))))
            ;; :result-type facet — ops whose result tag derives from their arg
            ;; tags via a registry rule (op-descriptor): oftype → the ELEMENT
            ;; type of its ref (first arg) — `(n/oftype Q x)` is a float at
            ;; :float (Q a float[]), a double at :double; par/reduce → its init
            ;; accumulator; grad-acc → its first typed arg. Without the oftype
            ;; rule, oftype-seeded scalars (a reduction's neg-inf/zero seed, an
            ;; attention scale) stay untyped, so a downstream `(- score mx)` /
            ;; `(* exp inv)` can't devirtualize on the composed/inlined re-walk
            ;; → a bare raster.numeric op that pass-late-cleanup rejects on GPU.
            ;; The impl's own return-tag is the generic T, so the `.invk` branch
            ;; below can't supply it. Register new ops in op-descriptor, not here.
            (some? (descriptor/result-type-rule
                    (or (:raster.op/original (meta expr)) (form/effective-op expr))))
            (let [op (or (:raster.op/original (meta expr)) (form/effective-op expr))
                  arg-tags (map #(infer-arg-tag % env) (form/effective-args expr))]
              (or (dispatch/signature-result-tag op arg-tags)  ; signature first
                  (descriptor/result-tag op arg-tags)))

            (= '.invk head)
            (when-let [impl-sym (second expr)]
              (try (when-let [v (resolve impl-sym)]
                     (let [m (meta v)]
                       (or (:raster.core/return-tag m)
                           (let [n (name impl-sym)
                                 base (when (.endsWith n "-impl") (subs n 0 (- (count n) 5)))]
                             (when base
                               (when-let [bv (ns-resolve (or (some-> (namespace impl-sym) symbol find-ns)
                                                             *ns*)
                                                         (symbol base))]
                                 (:raster.core/return-tag (meta bv))))))))
                   (catch Exception _ nil)))
            (and (symbol? head) (namespace head)
                 (.contains ^String (name head) "_m_"))
            (try (when-let [v (resolve head)]
                   (or (:raster.core/return-tag (meta v))
                       (:tag (meta v))))
                 (catch Exception _ nil))
            (= 'if head)
            (some->> (value-branches expr) seq (map #(infer-arg-tag % env)) join-tags)
            (= 'do head)
            (when-let [last-expr (last (rest expr))]
              (infer-arg-tag last-expr env))
            (contains? #{'let 'let*} head)
            (let [bindings (second expr)
                  pairs (partition 2 bindings)
                  let-env (reduce (fn [e [sym init]]
                                    (assoc e sym (or (hint-tag sym) (infer-arg-tag init e))))
                                  env pairs)
                  body (drop 2 expr)
                  last-body (last body)]
              (when last-body
                (infer-arg-tag last-body let-env)))
            (contains? #{'loop 'loop*} head)
            (let [bindings (second expr)
                  pairs (partition 2 bindings)
                  loop-env (reduce (fn [e [sym init]]
                                     (assoc e sym (or (hint-tag sym) (infer-arg-tag init e))))
                                   env pairs)
                  body (drop 2 expr)
                  last-body (last body)]
              (when last-body
                (infer-arg-tag last-body loop-env)))
            (some? (:return-type-arg (form/form-info expr)))
            (let [arg-idx (:return-type-arg (form/form-info expr))
                  type-arg (nth (rest expr) arg-idx nil)]
              (when type-arg (infer-arg-tag type-arg env)))
            (descriptor/scalar-op? head)
            (if (descriptor/alength-op? head)
              'long
              (arithmetic-tag head (map #(infer-arg-tag % env) (rest expr))))
            (= 'new head) (when-let [cls-sym (second expr)] (symbol (str cls-sym)))
            ;; Constructor sugar (ClassName. args) → the class name. The guard
            ;; must EXCLUDE the degenerate dot heads that also end in ".":
            ;; the host dot special form `.` itself (stripping it yields the
            ;; EMPTY symbol — tag poison the bytecode emitter once trusted as
            ;; :verified → VerifyError) and `..`/`...`-style member-access
            ;; heads (stripping yields "."/".." — equally meaningless as a
            ;; class tag). A real constructor head has a non-"." class name
            ;; before the trailing dot, so require length>1 and no leading dot.
            (and (symbol? head)
                 (let [nm (name head)]
                   (and (> (count nm) 1)
                        (.endsWith nm ".")
                        (not (.startsWith nm ".")))))
            (symbol (subs (name head) 0 (dec (count (name head)))))
            (and (symbol? head) (namespace head))
            (try
              (when-let [v (resolve head)]
                (or (:raster.core/return-tag (meta v))
                    (when (dispatch/live-table v)
                      (let [arg-tags (mapv #(infer-arg-tag % env) (rest expr))]
                        (when (every? some? arg-tags)
                          (when-let [match (exact-method v arg-tags)]
                            (when-let [mv (dispatch/backing-var v match)]
                              (or (:raster.core/return-tag (meta mv))
                                  (:tag (meta mv))))))))))
              (catch Exception _ nil))
            :else nil)))))

(defn infer-result-tags
  "Retain alternatives at result positions instead of choosing one branch's tag.
   Leaf typing delegates to infer-arg-tag. Unknowns remain nil; loop carries need
   their own fixed-point evidence and are not inferred from initializers here."
  [expression environment source-ns]
  (binding [*ns* source-ns]
    (letfn [(result-tags [expression env alternatives]
              (cond
                (symbol? expression)
                (or (get alternatives expression) [(infer-arg-tag expression env)])
                (not (seq? expression)) [(infer-arg-tag expression env)]
                :else
                (let [[head & args] expression]
                  (cond
                    (= 'if head)
                    (case (form/constant-if-branch (first args))
                      :then (result-tags (second args) env alternatives)
                      :else (result-tags (nth args 2 nil) env alternatives)
                      (into (result-tags (second args) env alternatives)
                            (result-tags (nth args 2 nil) env alternatives)))
                    (= 'do head) (result-tags (last args) env alternatives)
                    (contains? form/let-heads head)
                    (let [[bindings & body] args
                          [env alternatives]
                          (reduce (fn [[env alternatives] [id init]]
                                    (let [tags (vec (distinct (result-tags init env alternatives)))
                                          env (if (and (= 1 (count tags)) (first tags))
                                                (assoc env id (first tags)) (assoc env id nil))]
                                      [env (assoc alternatives id tags)]))
                                  [env alternatives] (partition 2 bindings))]
                      (result-tags (last body) env alternatives))
                    (or (contains? form/loop-heads head) (= 'recur head)) [nil]
                    :else
                    (let [;; Retained metadata cannot resurrect unknown/shadowed
                          ;; locals inside a leaf call; lexical nil masks remain in env.
                          expression (clojure.walk/postwalk
                                      #(mask-unknown-local % env) expression)]
                      [(or (infer-arg-tag expression env)
                           (when-not (contains? env head)
                             (infer-rewritten-tag expression nil env)))])))))]
      (vec (distinct (result-tags expression environment {}))))))
