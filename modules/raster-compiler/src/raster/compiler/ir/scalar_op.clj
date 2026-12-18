(ns raster.compiler.ir.scalar-op
  "What a region operation is. A namespace-qualified Raster generic function
  with an intrinsics descriptor, in a namespace that is already loaded.
  Host arithmetic such as clojure.core/+ is not one: it has no typed
  dispatch and other carrier rules. Nothing here loads code. Laws come from
  the descriptor's :algebra."
  (:require [raster.compiler.backend.intrinsics :as intrinsics]))

(def ^:private admitted-kinds #{:infix :fn})

(defn- source-var [op]
  (when (and (qualified-symbol? op) (find-ns (symbol (namespace op))))
    (when-let [v (find-var op)]
      (when (and (bound? v) (:raster.core/generic-function (meta v))) v))))

(defn operation
  "{:op :key :arity} for an admitted operation, otherwise nil."
  [op]
  (when-let [key (and (qualified-symbol? op) (intrinsics/canonical op))]
    (let [{:keys [kind arity]} (intrinsics/descriptor key)]
      (when (and (admitted-kinds kind) (source-var op))
        {:op op :key key :arity arity}))))

(defn conversion
  "The target dtype of a declared carrier conversion (intrinsics
  :conversion facet), or nil. A conversion is not a region operation:
  `operation` refuses it and a region spells it `convert`."
  [op]
  (when (source-var op) (intrinsics/conversion op)))

(defn accepts? [op dtype]
  (boolean (and (operation op) (intrinsics/accepts-scalar-dtype? op dtype))))

(defn law
  "Whether law k (:associative or :commutative) holds for op in exact
  arithmetic. Permission to use it on floating point is the caller's."
  [op k]
  {:pre [(#{:associative :commutative} k)]}
  (boolean (when-let [{:keys [key]} (operation op)]
             (get-in (intrinsics/descriptor key) [:algebra k]))))

(def ^:private carrier {:float Float :double Double})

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
