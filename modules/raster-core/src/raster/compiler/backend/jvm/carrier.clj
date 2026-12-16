(ns raster.compiler.backend.jvm.carrier
  "Physical stack results for retained JVM operations. A missing proof forbids
   primitive transport. This never infers a source type or removes evaluation."
  (:require [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.value-completion :as completion]))

(defn- literal-result
  "Physical primitive carrier of a supported retained numeric literal. Magnitude
   is not permission to narrow Long, nor is Float interchangeable with Double.
   Byte/Short use the JVM int stack; this does not establish their Object boxing
   class or literal identity. Nonprimitive numbers require a reference lowering."
  [value]
  (when (number? value)
    (cond
      (instance? Long value) :long
      (or (instance? Integer value) (instance? Byte value) (instance? Short value)) :int
      (instance? Float value) :float
      (instance? Double value) :double
      :else nil)))

(defn numeric-literal-stack-type [value]
  (when (number? value)
    (or (literal-result value)
        (throw (ex-info "Numeric literal requires an owned JVM reference lowering"
                        {:reason :unsupported-jvm-numeric-literal
                         :literal-class (class value)})))))

(defn- load-result [tag]
  ({'doubles :double 'floats :float 'longs :long 'ints :int
    'bytes :int 'shorts :int 'objects :ref} tag))

(defn array-read-stack-type
  "Translate a retained array operand type to its JVM load result type."
  [arr locals]
  (let [tag (or (:tag (meta arr)) (:raster.type/tag (meta arr))
                (when (symbol? arr) (:hint (get locals arr))))]
    (load-result tag)))

(defn class-type->stack
  "Map a Java Class to its stack type keyword."
  [^Class c]
  (cond (.equals c Double/TYPE) :double
        (.equals c Long/TYPE) :long
        (.equals c Integer/TYPE) :int
        (.equals c Float/TYPE) :float
        (.equals c Boolean/TYPE) :bool
        ;; byte, short, char are all int at JVM bytecode level
        (.equals c Byte/TYPE) :int
        (.equals c Short/TYPE) :int
        (.equals c Character/TYPE) :int
        (.equals c Void/TYPE) :void
        :else :ref))

(defn completion-result [{:keys [contract]}]
  (when (#{:jvm-bytecode-floating-input :jvm-bytecode-integral-input} (:source-context contract))
    (class-type->stack (:target-carrier contract))))

(defn primitive-result
  "On normal return, which primitive would the let initializer emit?
   hints describes array operands. Only earlier proven locals in carriers
   can supply scalar evidence. Unknown calls may return arbitrary references."
  [expr hints carriers]
  (cond
    (number? expr) (literal-result expr)
    (symbol? expr) (get carriers expr)
    (seq? expr)
    (let [[head & args] expr
          result #(primitive-result % hints carriers)]
      (cond
        (= head completion/completion-symbol) (completion-result (completion/canonical-parts expr))
        (= head 'do) (result (last args))
        (and (qualified-symbol? head) (= "clojure.core" (namespace head))
             (not (contains? hints head)))
        (cond
          (and (= head 'clojure.core/aget) (= 2 (count args)))
          (let [arr (first args)
                tag (get hints arr)]
            (when (and (symbol? arr) tag
                       (every? #{tag} (vals (select-keys (meta arr) [:tag :raster.type/tag]))))
              (#{:int :long :float :double} (load-result tag))))

          (and (= 1 (count args)) (= :reject (op/cast-integral-narrowing head)))
          (#{:float :double :long :int} (dtype/dtype-for-scalar-tag (op/cast-result-tag head)))

          (and (op/arithmetic-op? head) (next args))
          (reduce (fn [left arg]
                    (if-let [right (and left (result arg))]
                      (:result-carrier (arithmetic/binary-plan (name head) left right))
                      (reduced nil)))
                  (result (first args)) (next args)))))))
