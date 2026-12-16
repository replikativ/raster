(ns raster.compiler.backend.jvm.carrier
  "Physical stack results for retained JVM operations. A missing proof forbids
   primitive transport. This never infers a source type or removes evaluation."
  (:require [raster.compiler.core.types :as types]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.value-completion :as completion])
  (:import [java.lang.constant ClassDesc MethodTypeDesc]
           [java.lang.reflect Method]))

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

(defn class-desc-of ^ClassDesc [^Class c]
  (ClassDesc/ofDescriptor (.descriptorString c)))

(defn method-desc ^MethodTypeDesc [^Method method]
  (MethodTypeDesc/of (class-desc-of (.getReturnType method))
                     (into-array ClassDesc (map class-desc-of (.getParameterTypes method)))))

(defn typed-interface? [tag]
  (and tag (.contains (str tag) "IFn__")))

(defn- layout [^Class cls]
  {:class cls :class-desc (class-desc-of cls) :stack-type (class-type->stack cls)})

(defn static-signature [owner ^Method method]
  {:owner (class-desc-of owner)
   :method-name (.getName method)
   :method-type (method-desc method)
   :param-infos (mapv layout (.getParameterTypes method))
   :return-stack-type (class-type->stack (.getReturnType method))})

(defn- named-class [tag]
  (when tag
    (try (Class/forName (str tag) false (.getClassLoader (class named-class)))
         (catch ClassNotFoundException _ nil))))

(defn- common-class [tag]
  (case tag
    objects (Class/forName "[Ljava.lang.Object;")
    Void Void/TYPE
    (get types/tag->java-class tag)))

(defn specialized-info
  "Physical ABI for specialized methods, hoisted fields and wrapper methods.
   The incoming hints are already normalized. Preserve narrow descriptors
   even when their operand stack representation is int."
  [tag]
  (layout (or (when (class? tag) tag)
              (common-class tag)
              (when (#{'Byte 'Short 'Character} tag)
                (get types/tag->java-class (types/boxed->primitive-tag tag)))
              (named-class tag)
              Object)))

(defn deftm-info
  "Physical ABI for discovered deftm siblings. Dispatch annotations use
   boxed names for numeric scalars and erase callable parameters so a plain
   IFn can still take the guarded branch. Keep the original source namespace
   for unqualified reference hints."
  [tag source-ns]
  (layout
   (cond
     (or (nil? tag) (typed-interface? tag)) Object
     (= 'Number tag) Number
     :else
     ;; Discovered sibling methods historically erase the narrow integral
     ;; hints. Changing that ABI requires updating their bridges as well.
     (or (when-not (#{'byte 'short 'char} tag)
           (common-class tag))
         (when (#{'Double 'Float 'Integer 'Long} tag)
           (get types/tag->java-class (types/boxed->primitive-tag tag)))
         (named-class tag)
         (when source-ns
           (let [resolved (ns-resolve source-ns (symbol (str tag)))]
             (when (class? resolved) resolved)))
         Object))))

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
