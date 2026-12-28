(ns raster.compiler.ir.scalar-op
  "What a region operation is. A namespace-qualified Raster generic function
  with an intrinsics descriptor, in a namespace that is already loaded.
  Host arithmetic such as clojure.core/+ is not one: it has no typed
  dispatch and other carrier rules. Nothing here loads code. Laws come from
  the descriptor's :algebra."
  (:require [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]))

(def ^:private admitted-kinds #{:infix :fn})

(defn- source-var [op]
  (when (and (qualified-symbol? op) (find-ns (symbol (namespace op))))
    (when-let [v (find-var op)]
      (when (and (bound? v) (:raster.core/generic-function (meta v))) v))))

(defn- admitted [kinds op]
  (when-let [key (and (qualified-symbol? op) (intrinsics/canonical op))]
    (let [{:keys [kind arity]} (intrinsics/descriptor key)]
      (when (and (kinds kind) (source-var op))
        {:op op :key key :arity arity}))))

(defn operation
  "{:op :key :arity} for an admitted operation, otherwise nil."
  [op]
  (admitted admitted-kinds op))

(defn comparison
  "{:op :key :arity} for a comparison of two operands of one carrier, otherwise
  nil. Its value is a boolean, which no region holds: it stands only as the
  flag of a `select`."
  [op]
  (admitted #{:cmp} op))

(defn comparison-key
  "What an operator compares, as :lt or :eq, also one of the host such as clojure.core/<, or nil."
  [op]
  (when-let [key (and (qualified-symbol? op) (intrinsics/canonical op))]
    (when (= :cmp (:kind (intrinsics/descriptor key))) key)))

(defn generic-comparison
  "The comparison of `raster.numeric` that says the same of two :long as the operator op, or nil."
  [op]
  (when-let [key (comparison-key op)]
    (let [generic (symbol "raster.numeric" (:c (intrinsics/descriptor key)))]
      (when (= key (:key (comparison generic))) generic))))

(defn library-call?
  "Whether an operation costs a call of a mathematical function, and not an
  instruction or a few."
  [op]
  (boolean (when-let [{:keys [key]} (operation op)]
             (= :target-library (:kernel-body-math-realization (intrinsics/descriptor key))))))

(defn described?
  "Whether the registry says what op means. Then its body is not what it means."
  [op]
  (boolean (when (qualified-symbol? op)
             (or (intrinsics/canonical op) (intrinsics/spelling op 1) (intrinsics/conversion op)))))

(defn spelling
  "The meaning of a call of op with n operands in region operations
  (`intrinsics/spelling`), or nil."
  [op n]
  (when (source-var op) (intrinsics/spelling op n)))

(defn conversion
  "The target dtype of a declared carrier conversion (intrinsics
  :conversion facet), or nil. A conversion is not a region operation:
  `operation` refuses it and a region spells it `convert`."
  [op]
  (when (source-var op) (intrinsics/conversion op)))

(defn accepts?
  "Whether op takes operands of dtype and gives a value of it. An operation
  whose descriptor declares another result, as `round` does, is none of a
  region: its operands and its result have one carrier."
  [op dtype]
  (boolean (when-let [{:keys [key]} (operation op)]
             (and (intrinsics/accepts-scalar-dtype? op dtype)
                  (= dtype (get-in (intrinsics/descriptor key) [:source-signatures dtype] dtype))))))

(defn law
  "Whether law k (:associative or :commutative) holds for op in exact
  arithmetic. Permission to use it on floating point is the caller's, unless
  the operation is :exact: then its laws hold for every number."
  [op k]
  {:pre [(#{:associative :commutative :exact} k)]}
  (boolean (when-let [{:keys [key]} (operation op)]
             (get-in (intrinsics/descriptor key) [:algebra k]))))

(def ^:private carrier {:float Float :double Double})
(def ^:private scalar-tag {:float 'float :double 'double :long 'long})

(defn- exact-method
  "The registered method of generic `op` with parameter tags `tags` and
  return tag `ret`: an exact lookup in its dispatch table, never overload
  ranking. The implementation is the method's mangled name plus `-impl`,
  confirmed by `method-entry/selected-definition`."
  [op tags ret]
  (when-let [v (source-var op)]
    (when-let [entry (when (dispatch/live-table v) (inf/exact-method v tags))]
      (let [impl (symbol (str (symbol (dispatch/backing-var v entry)) "-impl"))
            selected (me/selected-definition op impl (count tags))]
        (when (and selected (= ret (:return-tag selected)) (:typed-iface entry))
          (assoc selected :typed-iface (:typed-iface entry)))))))

(defn method
  "The method an admitted operation denotes at carrier `dtype`: the one
  whose parameter and return tags are all the scalar tag of `dtype`.
  Returns the `selected-definition` projection plus `:typed-iface`, or nil."
  [op dtype]
  (when-let [{:keys [arity]} (and (accepts? op dtype) (operation op))]
    (let [tag (scalar-tag dtype)]
      (exact-method op (vec (repeat arity tag)) tag))))

(defn comparison-method
  "The method of a comparison at carrier `dtype`, as `method` returns it."
  [op dtype]
  (when (comparison op)
    (let [tag (scalar-tag dtype)] (exact-method op [tag tag] 'boolean))))

(defn converter
  "The generic function that spells a conversion to carrier `to`: the one
  loaded generic declaring `{:conversion to}`, or nil when none or several
  do. A call site converts to `to` only through it, from either carrier,
  including `to` itself (where the conversion is its operand)."
  [to]
  (let [ops (filter #(= to (conversion %)) (descriptor/registered-op-descriptors))]
    (when (= 1 (count ops)) (first ops))))

(defn conversion-method
  "The method of the `converter` of `to` taking `from`, as `method` returns it."
  [{:keys [from to]}]
  (when-let [op (converter to)]
    (exact-method op [(scalar-tag from)] (scalar-tag to))))

(def accumulation
  "The operation that cotangents (`passes.reverse`) and the interpreter's
  `scatter-add` accumulate with."
  'raster.numeric/+)

(defn apply-op
  "Invoke the source operation. The result must already have the carrier
  of dtype. A coercion here would hide a semantic difference."
  [op dtype args]
  (let [v (when (operation op) (source-var op))
        _ (when-not v (throw (ex-info "Not a region operation" {:declined :operation :op op})))
        result (apply v args)]
    (when-not (some-> (carrier dtype) (instance? result))
      (throw (ex-info "Operation result has another carrier"
                      {:declined :result-carrier :op op :dtype dtype :carrier (class result)})))
    result))
