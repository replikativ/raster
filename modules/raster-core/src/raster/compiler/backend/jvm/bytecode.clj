(ns raster.compiler.backend.jvm.bytecode
  "Bytecode specialization — compiles devirtualized Clojure forms to JVM
  static methods, eliminating IFn.invoke overhead entirely.

  Architecture: macroexpand-all first, then handle only Clojure's ~12
  special forms + function calls.  Same approach as partial-cps/ioc.clj.
  This generalizes to arbitrary Clojure code in deftm bodies."
  (:require [raster.compiler.backend.jvm.carrier :as carrier :refer [class-type->stack class-desc-of typed-interface?]]
            [raster.compiler.backend.jvm.invocation :as invocation]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.ir.par :as par]
            [raster.compiler.ir.form :as form-ir]
            [raster.compiler.passes.parallel.materialize :as materialize]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.value-completion :as completion]
            [raster.compiler.core.source-arithmetic :as source-arithmetic]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.util :as util]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.world :as world]
            [raster.compiler.backend.jvm.split :as split]
            [raster.runtime.callsites :as callsites])
  (:import (java.lang.classfile ClassFile ClassFile$ClassHierarchyResolverOption ClassFile$Option)
           (java.lang.classfile.attribute SourceFileAttribute)
           (java.lang.constant ClassDesc MethodTypeDesc
                               DirectMethodHandleDesc$Kind
                               MethodHandleDesc ConstantDesc
                               DynamicConstantDesc DynamicCallSiteDesc ConstantDescs)))

;; ================================================================
;; ClassFile with Clojure-aware class hierarchy resolver
;; ================================================================

(defn- compilation-loader
  "Get classloader for defining compiled classes.
  Uses *compilation-classloader* when bound (from compile-aot),
  otherwise creates a fresh DCL from thread context CL."
  []
  (or me/*compilation-classloader*
      (clojure.lang.DynamicClassLoader.
       (.getContextClassLoader (Thread/currentThread)))))

(defn- resolved-class
  "The class that a tag or a class name of the source names, nil for none."
  ^Class [tag ctx]
  (when (and tag (pos? (count (str tag))))
    (let [ns (or (:source-ns ctx) *ns*)]
      (or (try (Class/forName (str tag) false (.getClassLoader (class resolved-class)))
               (catch Exception _ nil))
          (try (let [r (types/resolve-type-reference-symbol ns (symbol (str tag)) false)]
                 (when (class? r) r))
               (catch Exception _ nil))
          (binding [*ns* ns] (rule/tag-class (symbol (str tag))))))))

(defn- clojure-classfile
  "Create a ClassFile builder that can resolve Clojure DynamicClassLoader classes.
  When the CL can't find a class (e.g., defrecord loaded by a different DCL),
  falls back to treating it as extending Object (conservative: enables virtual
  dispatch instead of interface dispatch, preventing AbstractMethodError)."
  []
  (let [cl (compilation-loader)
        base (java.lang.classfile.ClassHierarchyResolver/ofClassLoading cl)
        ;; Fallback: treat unresolvable classes as extending Object.
        ;; Without this, the ClassFile API may treat them as interfaces,
        ;; generating invokeinterface instead of invokevirtual for methods
        ;; like meta() — causing AbstractMethodError at runtime.
        obj-info (java.lang.classfile.ClassHierarchyResolver$ClassHierarchyInfo/ofClass
                  (java.lang.constant.ClassDesc/of "java.lang" "Object"))
        safe (reify java.lang.classfile.ClassHierarchyResolver
               (getClassInfo [_ cd]
                 (try (.getClassInfo base cd)
                      (catch Throwable _ obj-info))))]
    (ClassFile/of (into-array ClassFile$Option [(ClassFile$ClassHierarchyResolverOption/of safe)]))))

;; ================================================================
;; ClassDesc constants
;; ================================================================

(def ^:private obj-cd   (ClassDesc/ofDescriptor "Ljava/lang/Object;"))
(def ^:private objarr-cd (ClassDesc/ofDescriptor "[Ljava/lang/Object;"))
(def ^:private dblarr-cd (ClassDesc/ofDescriptor "[D"))
(def ^:private number-cd (ClassDesc/ofDescriptor "Ljava/lang/Number;"))
(def ^:private math-cd   (ClassDesc/ofDescriptor "Ljava/lang/Math;"))
(def ^:private D-cd (ClassDesc/ofDescriptor "D"))
(def ^:private I-cd (ClassDesc/ofDescriptor "I"))
(def ^:private J-cd (ClassDesc/ofDescriptor "J"))
(def ^:private V-cd (ClassDesc/ofDescriptor "V"))
(def ^:private no-cd (into-array ClassDesc []))
(def ^:private F-cd (ClassDesc/ofDescriptor "F"))
(def ^:private Z-cd (ClassDesc/ofDescriptor "Z"))
(def ^:private fltarr-cd (ClassDesc/ofDescriptor "[F"))
(def ^:private lngarr-cd (ClassDesc/ofDescriptor "[J"))
(def ^:private intarr-cd (ClassDesc/ofDescriptor "[I"))
(def ^:private flt-box-cd (ClassDesc/ofDescriptor "Ljava/lang/Float;"))
(def ^:private int-box-cd  (ClassDesc/ofDescriptor "Ljava/lang/Integer;"))
(def ^:private long-box-cd (ClassDesc/ofDescriptor "Ljava/lang/Long;"))
(def ^:private dbl-box-cd  (ClassDesc/ofDescriptor "Ljava/lang/Double;"))
(def ^:private bool-box-cd (ClassDesc/ofDescriptor "Ljava/lang/Boolean;"))
(def ^:private char-box-cd (ClassDesc/ofDescriptor "Ljava/lang/Character;"))
(def ^:private byte-box-cd (ClassDesc/ofDescriptor "Ljava/lang/Byte;"))
(def ^:private short-box-cd (ClassDesc/ofDescriptor "Ljava/lang/Short;"))
(def ^:private ifn-cd (ClassDesc/ofDescriptor "Lclojure/lang/IFn;"))
(def ^:private iseq-cd (ClassDesc/ofDescriptor "Lclojure/lang/ISeq;"))
(def ^:private var-cd (ClassDesc/ofDescriptor "Lclojure/lang/Var;"))
(def ^:private rt-cd  (ClassDesc/ofDescriptor "Lclojure/lang/RT;"))
(def ^:private numbers-cd (ClassDesc/ofDescriptor "Lclojure/lang/Numbers;"))

;; ================================================================
;; Stack type predicates — centralized instead of inline #{} literals
;; ================================================================

(defn- two-slot?
  "True if this stack type occupies two JVM stack/local slots (double, long)."
  [t] (or (identical? t :double) (identical? t :long)))

(defn- primitive?
  "True if this stack type is a JVM primitive (not :ref, :void, or :diverge)."
  [t] (case t (:double :float :int :long :bool) true false))

(defn- diverge?
  "True if this form never completes normally (throw, recur).
  Distinguished from :void which means 'no value but execution continues'."
  [t] (identical? t :diverge))

(defn- emit-numeric-literal [code value]
  (let [carrier (carrier/numeric-literal-stack-type value)]
    (case carrier
      :long (.ldc code (long value))
      :int (.ldc code (int value))
      :float (.ldc code (float value))
      :double (.ldc code (double value)))
    carrier))

;; ================================================================
(def ^:private class-cd (ClassDesc/of "java.lang" "Class"))
(def ^:private string-cd (ClassDesc/ofDescriptor "Ljava/lang/String;"))

;; A Var as a dynamic constant: resolved once per call site by RT.var(ns, name)
;; (ConstantBootstraps.invoke), instead of interning the namespace and symbol
;; on every execution. The Var's root is still read at each use, so a
;; redefinition (`def` keeps the Var) is seen as before.
(def ^:private rt-var-handle
  (MethodHandleDesc/ofMethod DirectMethodHandleDesc$Kind/STATIC
                             (ClassDesc/ofDescriptor "Lclojure/lang/RT;") "var"
                             (MethodTypeDesc/of (ClassDesc/ofDescriptor "Lclojure/lang/Var;")
                                                (into-array ClassDesc [(ClassDesc/ofDescriptor "Ljava/lang/String;")
                                                                       (ClassDesc/ofDescriptor "Ljava/lang/String;")]))))

(defn- emit-var-constant!
  "Push the Var `ns-name`/`sym-name` (a dynamic constant of the class)."
  [code ^String ns-name ^String sym-name]
  (.ldc code ^ConstantDesc
        (DynamicConstantDesc/ofNamed ConstantDescs/BSM_INVOKE "_"
                                     (ClassDesc/ofDescriptor "Lclojure/lang/Var;")
                                     (into-array ConstantDesc [rt-var-handle ns-name sym-name]))))

(defn- emit-var-read!
  "Push the current value of `v`, as Clojure's compiler does: the binding of the
   thread for a dynamic Var, otherwise the root."
  [code ^clojure.lang.Var v]
  (emit-var-constant! code (str (.name (.ns v))) (str (.sym v)))
  (.invokevirtual code (ClassDesc/ofDescriptor "Lclojure/lang/Var;")
                  (if (world/ask v :dynamic #(.isDynamic v)) "get" "getRawRoot")
                  (MethodTypeDesc/of obj-cd no-cd)))

(defn- constant-root
  "The number in `v` that compiled code holds itself, or nil. The value of a
   dynamic Var belongs to a thread."
  [^clojure.lang.Var v]
  (when-not (.isDynamic v)
    (let [root (.getRawRoot v)]
      (when (or (instance? Double root) (instance? Long root) (instance? Float root) (instance? Integer root))
        root))))

(defn- emit-root-read!
  "Push the current root of the Var `ns-name`/`sym-name`, read through an
   invokedynamic site whose target is that root as a constant. A root
   change relinks the site (raster.runtime.callsites/root-bootstrap)."
  [code ^String ns-name ^String sym-name]
  (.invokedynamic code (DynamicCallSiteDesc/of (callsites/root-bootstrap-handle) "root"
                                               (MethodTypeDesc/of obj-cd no-cd)
                                               (into-array ConstantDesc [ns-name sym-name]))))

(def ^:private tag-stack-types '{double :double float :float long :long int :int boolean :bool byte :int short :int})

(declare infer-arg-stack-type-structural)

(defn- infer-arg-stack-type
  "Infer the stack type of a form WITHOUT emitting bytecode.
  Used to select the correct overloaded method (e.g. Math.abs(int) vs Math.abs(double))."
  [form locals]
  (cond
    (nil? form) :ref
    (true? form) :bool
    (false? form) :bool
    (number? form) (carrier/numeric-literal-stack-type form)
    (symbol? form) (or (when-let [{:keys [type]} (get locals form)] type)
                       ;; Fallback: read walker/AD-stamped type tag
                       (when-let [tag (or (:raster.type/tag (meta form))
                                          (:tag (meta form)))]
                         (get {'double :double 'long :long 'int :int
                               'float :float 'doubles :ref 'longs :ref
                               'floats :ref 'ints :ref} tag)))
    (seq? form)
    (let [h (first form)]
      (cond
        (not (symbol? h)) nil
        :else
        (or
         ;; A validated bytecode completion owns the physical result.
         (carrier/completion-result (completion/canonical-parts form))
         ;; Tags first (A1): the walker stamps composed forms (.invk ret-tags,
         ;; casts, control-form results) — read the stamp before any structural
         ;; guessing. Kills the conservative :double guess on opaque-but-tagged
         ;; calls (e.g. int8->long chains in integer reductions).
         (when-let [tag (:raster.type/tag (meta form))]
           (tag-stack-types tag))
         (infer-arg-stack-type-structural form h locals))))
    :else nil))

(defn- lexical-binding-types
  "Extend lexical scope in binding order; unknown locals still shadow outer types."
  [locals bindings]
  (reduce (fn [ls [sym init]]
            (let [tag (or (:tag (meta sym)) (:raster.type/tag (meta sym))
                          (when (symbol? init) (:hint (get ls init))))
                  t (or (tag-stack-types tag)
                        (infer-arg-stack-type init ls))]
              (assoc ls sym (cond-> {:type (or t :ref)} tag (assoc :hint tag)))))
          locals (partition 2 bindings)))

(defn- infer-arg-stack-type-structural
  "Structural fallback of infer-arg-stack-type for UNTAGGED seq forms."
  [form h locals]
  (cond
    ;; A lexical callee is not a primitive operation, even when its spelling
    ;; coincides with a core cast/arithmetic function. Unknown return stays unknown.
    (contains? locals h) nil
    ;; Only the explicit closed-core intrinsic is authority here. A bare `aget`
    ;; may be a local or source-namespace function; this helper has no source
    ;; context and must not resolve it using the caller's ambient namespace.
    (= 'clojure.core/aget h)
    (carrier/array-read-stack-type (second form) locals)
        ;; Cast expressions
    (= (name h) "double") :double
    (= (name h) "long")   :long
    (= (name h) "int")    :int
    (= (name h) "float")  :float
        ;; Arithmetic: JVM numeric promotion — all-float → float, all-integer
        ;; → int/long (any long ⇒ long), anything unknown/mixed-float → double.
        ;; The old rule hard-defaulted every non-float case to :double, typing
        ;; genuinely integer loops (e.g. fft's (recur (* size 2)) with
        ;; bit-shift-right in the body) into double slots — the false-positive
        ;; class of the A2 stamp-vs-LUB census, where the STAMP (long) was
        ;; right and this guess was wrong.
    (contains? #{"+" "-" "*" "/"} (name h))
    (let [ts (mapv #(infer-arg-stack-type % locals) (rest form))]
      (cond
        (and (seq ts) (every? #(= :float %) ts)) :float
        (and (seq ts) (every? #(contains? #{:int :long} %) ts))
        (if (some #(= :long %) ts) :long :int)
        :else :double))
        ;; Core bitwise operations return long, including int/Object inputs, and
        ;; so do sizes. Width is an operation contract, not the first operand's
        ;; stack slot.
    (contains? '#{clojure.core/alength clojure.core/count
                  clojure.core/bit-and clojure.core/bit-or clojure.core/bit-xor
                  clojure.core/bit-not clojure.core/bit-shift-left
                  clojure.core/bit-shift-right clojure.core/unsigned-bit-shift-right} h)
    :long
        ;; Comparison ops produce primitive :bool (int 0/1) — see emit-comparison.
    (contains? #{"<" "<=" ">" ">=" "==" "not="} (name h)) :bool
        ;; if → infer from branches (enables skip-box for nested ifs)
        ;; Only returns a primitive type when BOTH branches are known
        ;; to produce the same primitive. Conservative: returns nil when
        ;; either branch is unknown, forcing the caller to box.
    (= (name h) "if")
    (let [[_ _pred then else] form
          t1 (infer-arg-stack-type then locals)
          t2 (infer-arg-stack-type else locals)]
      (when (and t1 t2 (= t1 t2) (primitive? t1)) t1))
        ;; do → type of last form
    (= (name h) "do")
    (when-let [last-form (last (rest form))]
      (infer-arg-stack-type last-form locals))
        ;; let/let* → type of last body form
    (contains? #{"let" "let*"} (name h))
    (when-let [last-form (last (nnext form))]
      (infer-arg-stack-type last-form (lexical-binding-types locals (second form))))
        ;; loop/loop* → type of the non-recur branch (a nested reduction used
        ;; as a recur arg is common — without this rule it fell to nil and the
        ;; caller guessed :double, mistyping all-integer tile kernels)
    (contains? #{"loop" "loop*"} (name h))
    (let [locals' (reduce (fn [ls [sym init]]
                            (if-let [t (infer-arg-stack-type init ls)]
                              (assoc ls sym {:type t})
                              ls))
                          locals (partition 2 (second form)))
          tail (last (nnext form))]
      (when (and (seq? tail) (= 4 (count tail))
                 (= "if" (name (first tail))))
        (let [[_ _ then els] tail
              recur? (fn r? [f] (and (seq? f)
                                     (or (= 'recur (first f))
                                         (and (contains? '#{do let let*} (first f))
                                              (r? (last f))))))]
          (cond
            (recur? then) (infer-arg-stack-type els locals')
            (recur? els)  (infer-arg-stack-type then locals')
            :else nil))))
        ;; inc/dec → input type, a long for an int
    (contains? #{"inc" "dec" "unchecked-inc" "unchecked-dec"} (name h))
    (let [t (infer-arg-stack-type (second form) locals)] (if (contains? #{nil :int} t) :long t))
        ;; min/max → preserves first arg type
    (contains? #{"min" "max"} (name h))
    (or (infer-arg-stack-type (second form) locals) :double)
        ;; Unchecked int ops
    (contains? #{"unchecked-int" "unchecked-add-int" "unchecked-inc-int" "unchecked-dec-int"
                 "unchecked-subtract-int" "unchecked-multiply-int"} (name h)) :int
        ;; .invk: return type from walker metadata on the impl symbol.
        ;; Handles both pre-expand (.invk impl args) and post-expand (. impl invk args).
    (or (= (str h) ".invk")
        (and (= (str h) ".") (= 'invk (nth form 2 nil))))
    (let [impl-sym (if (= (str h) ".") (second form) (second form))]
      (when (symbol? impl-sym)
        (let [ret (or (:raster.type/ret-tag (meta impl-sym))
                      (try (when-let [v (resolve impl-sym)]
                             (:raster.core/return-tag (meta v)))
                           (catch Exception _ nil)))]
          (case ret
            (double Double) :double
            (long Long) :long
            (float Float) :float
            (int Integer) :int
            nil))))
        ;; Math static methods — infer from the first arg type
        ;; (Math/abs, Math/sqrt, Math/fma all preserve arg type)
    (let [s (str h)] (and (.contains s "/") (.startsWith s "Math")))
    (or (infer-arg-stack-type (second form) locals) :double)
        ;; deftm calls: infer return type from var metadata
    (namespace h)
    (try (when-let [v (ns-resolve *ns* h)]
           (when (var? v)
             (when-let [rt (:raster.core/return-tag (meta v))]
               (case rt
                 Double :double Long :long Float :float
                 (double) :double (long) :long (float) :float (int) :int
                 nil))))
         (catch Exception _ nil))
        ;; Default: unknown
    :else nil))

;; ================================================================
;; Bytecode coercion
;; ================================================================

(defn- emit-unbox-double
  "Emit unbox from :ref to double via Number.doubleValue()."
  [code]
  (.checkcast code number-cd)
  (.invokevirtual code number-cd "doubleValue" (MethodTypeDesc/of D-cd no-cd)))

(defn- emit-unbox-to-prim
  "Unbox Object on stack to a primitive type via Number.xxxValue()."
  [code target-type]
  (case target-type
    :double (emit-unbox-double code)
    :float  (do (.checkcast code number-cd)
                (.invokevirtual code number-cd "floatValue" (MethodTypeDesc/of F-cd no-cd)))
    :long   (do (.checkcast code number-cd)
                (.invokevirtual code number-cd "longValue" (MethodTypeDesc/of J-cd no-cd)))
    :int    (do (.checkcast code number-cd)
                (.invokevirtual code number-cd "intValue" (MethodTypeDesc/of I-cd no-cd)))
    :bool   (let [bool-cd (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")]
              (.checkcast code bool-cd)
              (.invokevirtual code bool-cd "booleanValue"
                              (MethodTypeDesc/of (ClassDesc/ofDescriptor "Z") no-cd)))))

(defn- emit-box-to-ref
  "Box a primitive stack value to Object. Returns :ref."
  [code stack-type]
  (case stack-type
    :double (do (.invokestatic code dbl-box-cd "valueOf"
                               (MethodTypeDesc/of dbl-box-cd (into-array ClassDesc [D-cd])))
                :ref)
    :float  (do (.invokestatic code flt-box-cd "valueOf"
                               (MethodTypeDesc/of flt-box-cd (into-array ClassDesc [F-cd])))
                :ref)
    :int    (do (.invokestatic code int-box-cd "valueOf"
                               (MethodTypeDesc/of int-box-cd (into-array ClassDesc [I-cd])))
                :ref)
    :bool   (do (.invokestatic code (ClassDesc/ofDescriptor "Ljava/lang/Boolean;") "valueOf"
                               (MethodTypeDesc/of (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")
                                                  (into-array ClassDesc [(ClassDesc/ofDescriptor "Z")])))
                :ref)
    :long   (do (.invokestatic code long-box-cd "valueOf"
                               (MethodTypeDesc/of long-box-cd (into-array ClassDesc [J-cd])))
                :ref)
    :ref     :ref
    :void    :void
    :diverge :diverge))

(def ^:private box-descs
  {"D" dbl-box-cd "F" flt-box-cd "J" long-box-cd "I" int-box-cd "Z" bool-box-cd
   "B" byte-box-cd "S" short-box-cd "C" char-box-cd})

(defn- emit-exact-box
  "The object of the JVM type `desc` on the stack: a narrow one in its own class,
  a `void` as nil and a reference as it is."
  [code ^ClassDesc desc]
  (let [d (.descriptorString desc), box (box-descs d)]
    (cond (= "V" d) (.aconst_null code)
          box (.invokestatic code box "valueOf" (MethodTypeDesc/of box (into-array ClassDesc [desc]))))
    :ref))

(defn- emit-coerce
  "Emit type coercion bytecode. Returns the target type."
  [code from-type to-type]
  (case [from-type to-type]
    ;; A Boolean is no number: the cast to Number throws, as in Clojure.
    ([:bool :double] [:bool :long] [:bool :float])
    (emit-coerce code (emit-box-to-ref code :bool) to-type)
    [:ref :double]  (do ;; Cast to Number (throws CCE for non-Number) and unbox
                      (.checkcast code number-cd)
                      (.invokevirtual code number-cd "doubleValue" (MethodTypeDesc/of D-cd no-cd))
                      :double)
    [:int :double]  (do (.i2d code) :double)
    [:long :double] (do (.l2d code) :double)
    [:float :double] (do (.f2d code) :double)
    [:double :int]  (do (.d2i code) :int)
    [:long :int]    (do (.l2i code) :int)
    [:float :int]   (do (.f2i code) :int)
    [:bool :int]    :int  ;; same JVM representation
    [:int :long]    (do (.i2l code) :long)
    [:double :long] (do (.d2l code) :long)
    [:float :long]  (do (.f2l code) :long)
    [:double :float] (do (.d2f code) :float)
    [:int :float]   (do (.i2f code) :float)
    [:long :float]  (do (.l2f code) :float)
    [:ref :float]   (do (.checkcast code number-cd)
                        (.invokevirtual code number-cd "floatValue" (MethodTypeDesc/of F-cd no-cd))
                        :float)
    [:ref :int]     (let [bool-cd (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")
                          num-label (.newLabel code)
                          end-label (.newLabel code)]
                      ;; Boolean is not a Number — handle it specially:
                      ;; instanceof Boolean → booleanValue, else → Number.intValue
                      (.dup code)
                      (.instanceOf code bool-cd)
                      (.ifeq code num-label)
                      ;; Boolean path: Boolean.booleanValue() → int (true=1, false=0)
                      (.checkcast code bool-cd)
                      (.invokevirtual code bool-cd "booleanValue"
                                      (MethodTypeDesc/of (ClassDesc/ofDescriptor "Z") no-cd))
                      (.goto_ code end-label)
                      ;; Number path
                      (.labelBinding code num-label)
                      (.checkcast code number-cd)
                      (.invokevirtual code number-cd "intValue" (MethodTypeDesc/of I-cd no-cd))
                      (.labelBinding code end-label)
                      :int)
    [:ref :bool]    (let [bool-cd (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")]
                      (.checkcast code bool-cd)
                      (.invokevirtual code bool-cd "booleanValue"
                                      (MethodTypeDesc/of (ClassDesc/ofDescriptor "Z") no-cd))
                      :bool)
    [:int :bool]    :bool  ;; same JVM representation
    [:ref :long]    (do (.checkcast code number-cd)
                        (.invokevirtual code number-cd "longValue" (MethodTypeDesc/of J-cd no-cd))
                        :long)
    ;; Boxing: primitive → ref
    [:double :ref]  (do (emit-box-to-ref code :double) :ref)
    [:float :ref]   (do (emit-box-to-ref code :float) :ref)
    [:int :ref]     (do (emit-box-to-ref code :int) :ref)
    [:bool :ref]    (do (emit-box-to-ref code :bool) :ref)
    [:long :ref]    (do (emit-box-to-ref code :long) :ref)
    ;; already the right type
    to-type))

;; Metadata-preserving walk + macroexpand live in the shared leaf ns
;; raster.compiler.core.macroexpand (the wasm backend uses them too).
(def ^:private macroexpand-all-preserving mex/macroexpand-all-preserving)

(defn desugar-invk
  "Process walker .invk forms for bytecode compilation.
  (.invk ^IFace ns/fn-impl args...) is kept as-is — the bytecode compiler's
  . handler emits invokeinterface using the -impl var's :tag metadata.
  This preserves typed dispatch through the interface instead of falling back
  to IFn.invoke via var lookup."
  [form]
  (cond
    (and (seq? form) (contains? #{'quote 'clojure.core/quote} (first form))) form
    (seq? form) (with-meta (apply list (map desugar-invk form)) (meta form))
    (vector? form) (with-meta (mapv desugar-invk form) (meta form))
    :else form))

(defn ^:no-doc retain-invocation-occurrences
  "Give each executable call occurrence an emission-local identity.
   Run after semantic source transforms, before backend macroexpansion. This
   catalog is private to the owning emission, not a source/cache identity or
   authority reconstructed by comparing expressions. Quoted values stay opaque."
  [body]
  (let [catalog (atom {}) scopes (atom {}) reductions (atom {})]
    (letfn [(visit [expression]
              (if (and (seq? expression)
                       (contains? #{'quote 'clojure.core/quote} (first expression)))
                expression
                (let [node (mex/walk-preserving-meta
                            visit identity
                            (if (instance? clojure.lang.IObj expression)
                              (vary-meta expression dissoc ::call-occurrence ::binding-scope-occurrence
                                         ::reduction-occurrence ::reduction-witness ::reduction-role)
                              expression))]
                  (cond
                    (par/par-reduce-form? node)
                    (let [token (Object.)
                          owned (vary-meta node assoc ::reduction-occurrence token)]
                      (swap! reductions assoc token owned)
                      owned)
                    (form-ir/binding-form? node)
                    (let [token (Object.)
                          owned (vary-meta node assoc ::binding-scope-occurrence token)]
                      (swap! scopes assoc token owned)
                      owned)
                    (not (form-ir/call-form? node)) node
                    :else
                    (let [token (Object.)
                          owned (vary-meta node assoc ::call-occurrence token)]
                      (swap! catalog assoc token owned)
                      owned)))))]
      (let [owned (with-meta (mapv visit body) {::body-occurrence (Object.)})]
        {:body owned :catalog @catalog :binding-catalog @scopes :reduction-catalog @reductions}))))

(defn- retain-reduction-observation! [ctx role observation]
  (when (and me/*emission-inputs* (= role (::reduction-role ctx)))
    (when-let [witness (::reduction-witness ctx)]
      (let [key [witness role]
            record (assoc observation :status :known :witness witness
                          :expression (::call-expression ctx))]
        (swap! me/*emission-inputs* update :reduction-contexts
               (fn [contexts]
                 (assoc contexts key (if (contains? contexts key)
                                       {:status :ambiguous} record))))))))

(defn- reduction-label-id! [label]
  ;; Label implementations may retain the entire mutable CodeBuilder. Retain
  ;; only an opaque identity in published observations; this request-local
  ;; registry dies with emission and is never copied into the artifact.
  (when me/*emission-inputs*
    (let [^java.util.IdentityHashMap labels
          (or (:reduction-labels @me/*emission-inputs*)
              (let [labels (java.util.IdentityHashMap.)]
                (swap! me/*emission-inputs* assoc :reduction-labels labels)
                labels))]
      (or (.get labels label)
          (let [id (Object.)] (.put labels label id) id)))))

(defn- expand-owned-reduction [form]
  (let [token (::reduction-occurrence (meta form))
        source (when me/*emission-inputs* (get-in @me/*emission-inputs* [:reduction-sources token]))]
    (if-not source
      (par/expand-par-reduce form)
      (let [witness (Object.)
            nodes (atom {})
            expanded (par/expand-par-reduce
                      form (fn [role node]
                             (let [owned (vary-meta node assoc ::reduction-witness witness ::reduction-role role)]
                               (swap! nodes assoc role owned)
                               owned)))
            record {:status :known :source source :source-token token :witness witness
                    :expanded expanded :nodes @nodes}]
        (swap! me/*emission-inputs* update :reduction-expansions
               (fn [expansions]
                 (assoc expansions token (if (contains? expansions token)
                                          {:status :ambiguous} record))))
        expanded))))

(defn ^:no-doc retained-reduction-emission
  "Collect actual expansion/slot/backedge observations for an ORIGINAL region.
   This is not permission to reparse source or differentiate arbitrary loops.
   A consumer still owes count/init/control, read, replay and step proofs."
  [emission original]
  (let [token (::reduction-occurrence (meta original))
        expansion (get (:reduction-expansions emission) token)
        witness (:witness expansion)
        contexts (:reduction-contexts emission)
        bound (get contexts [witness :bound-scope])
        loop-entry (get contexts [witness :loop])
        backedge (get contexts [witness :recur])
        exit (get contexts [witness :exit])
        variables (:variables loop-entry)]
    (when (and (= :jvm-bytecode (:backend emission)) token witness
               (identical? original (get (:reduction-catalog emission) token))
               (identical? original (:source expansion))
               (every? #(= :known (:status %)) [expansion bound loop-entry backedge exit])
               (every? #(identical? witness (:witness %)) [bound loop-entry backedge exit])
               ;; Macroexpansion rebuilds the generated node. Attest its actual
               ;; emitted parent/child edges, not equality to pre-expansion code.
               (some #(identical? (:expression exit) %) (:body loop-entry))
               (identical? (nth (:expression exit) 2 nil) (:expression backedge))
               (= (second variables) (:value exit))
               (= (get-in loop-entry [:locals (second variables)]) (:local exit))
               (= 1 (:binding-count bound))
               (= :int (get-in bound [:after :type]))
               (= (:after bound) (get-in loop-entry [:outer-locals (:binder bound)]))
               (= [(nth original 3) (nth original 1)] variables)
               (= (mapv #(get (:locals loop-entry) %) variables) (:targets backedge))
               (some? (:label-id loop-entry))
               (identical? (:label-id loop-entry) (:label-id backedge)))
      (me/assert-emission-inputs-current! emission)
      {:source original :expansion expansion :bound bound :loop loop-entry :recur backedge :exit exit})))

(defn- retain-binding-context! [ctx binding-count index binder initializer before after]
  (when-let [token (::binding-scope-occurrence ctx)]
    (when-let [inputs me/*emission-inputs*]
      (let [key [token index]
            record {:status :known :binding-count binding-count :binder binder :initializer initializer
                    :before before :after after}]
        (swap! inputs update :binding-contexts
               (fn [contexts]
                 (if (contains? contexts key)
                   (assoc contexts key {:status :ambiguous})
                   (assoc contexts key record))))))))

(defn ^:no-doc retained-binding-context
  "Query a sequential binding of an exact original owned lexical scope.
   Slot/carrier facts come from actual emission, not inferred source syntax."
  [emission scope index]
  (let [token (::binding-scope-occurrence (meta scope))
        record (get (:binding-contexts emission) [token index])]
    (when (and (= :jvm-bytecode (:backend emission)) token
               (identical? scope (get (:binding-catalog emission) token))
               (= :known (:status record))
               ;; Backend macroexpansion may retag a binder. Its identity is
               ;; the exact owned scope plus its ordinal, not the newly tagged
               ;; Symbol object. Refuse expansions that change binding layout.
               (= (:binding-count record) (quot (count (second scope)) 2))
               (<= 0 index) (< index (:binding-count record))
               (= (:binder record) (nth (second scope) (* 2 index))))
      (me/assert-emission-inputs-current! emission)
      record)))

(defn ^:no-doc retained-body-context
  "Original parameter locals of this emission's actual whole numerical body."
  [emission]
  (let [token (::body-occurrence (meta (:body emission)))
        record (get (:body-contexts emission) token)]
    (when (and (= :jvm-bytecode (:backend emission)) token
               (= :known (:status record))
               (identical? (:body emission) (:body record)))
      (me/assert-emission-inputs-current! emission)
      record)))

(defn- retained-return-bridge
  "Validate the shared actual wrapper/body edge, without choosing a return recipe."
  [emission]
  (let [implementation (:implementation emission)
        candidates (filterv #(and (identical? implementation (:implementation %))
                                  (identical? (:body emission) (:body %)))
                            (:typed-return-bridges emission))
        context (retained-body-context emission)]
    (when (and implementation context (= 1 (count candidates)))
      (let [{:keys [result-carrier interface invocation-method
                    compute-method parameter-carriers compute-parameter-carriers] :as bridge}
            (first candidates)]
        (when (and (identical? Object result-carrier)
                   (class? interface) (.isInterface ^Class interface)
                   (.isInstance ^Class interface implementation)
                   (instance? java.lang.reflect.Method invocation-method)
                   (instance? java.lang.reflect.Method compute-method)
                   (= compute-method (:method context))
                   (= (.descriptorString (.getReturnType ^java.lang.reflect.Method compute-method))
                      (:return-descriptor context))
                   (= "invk" (.getName ^java.lang.reflect.Method invocation-method))
                   (identical? interface (.getDeclaringClass ^java.lang.reflect.Method invocation-method))
                   (identical? Object (.getReturnType ^java.lang.reflect.Method invocation-method))
                   (java.lang.reflect.Modifier/isStatic (.getModifiers ^java.lang.reflect.Method compute-method))
                   (= "compute_static" (.getName ^java.lang.reflect.Method compute-method))
                   (vector? parameter-carriers)
                   (= parameter-carriers compute-parameter-carriers
                      (vec (.getParameterTypes ^java.lang.reflect.Method invocation-method))
                      (vec (.getParameterTypes ^java.lang.reflect.Method compute-method)))
                   (= (count (:params emission)) (count parameter-carriers))
                   (every? true? (map (fn [parameter carrier]
                                       (= (class-type->stack carrier)
                                          (get-in context [:locals parameter :type])))
                                     (:params emission) parameter-carriers))
                   (completion/bytecode-operand-context? (:result-context context)))
          (me/assert-emission-inputs-current! emission)
          (assoc bridge :body-context context))))))

(defn ^:no-doc retained-typed-return-bridge
  "Observe an actual unguarded primitive-static-return → Object invk boxing edge.
   This is payload correspondence, not permission to erase an Object use or
   change a parent's arithmetic overload. Missing/legacy/split emissions abstain.
   Actual body emission must already match its primitive return without a hidden
   reference conversion. Consumers additionally own the selected receiver and
   all original argument completions and definition guards."
  [emission]
  (when-let [{:keys [kind payload-carrier compute-method parameter-carriers body-context] :as bridge}
             (retained-return-bridge emission)]
    (when (and (= :boxed-primitive-static-return kind)
               (contains? #{Double/TYPE Float/TYPE Long/TYPE} payload-carrier)
               (identical? payload-carrier (.getReturnType ^java.lang.reflect.Method compute-method))
               (every? #{Double/TYPE Float/TYPE Long/TYPE} parameter-carriers)
               (= (class-type->stack payload-carrier)
                  (:return-stack-type body-context) (:emitted-result-type body-context))
               (= (completion/bytecode-operand-context {}) (:result-context body-context)))
      bridge)))

(defn ^:no-doc retained-reference-return-bridge
  "Observe an actual unguarded reference-static-return → Object invk pass-through.
   This preserves reference identity, not a primitive payload or non-nullness.
   The consumer must replay the whole body under its saved result context AND
   retain the static Method's actual return CHECKCAST when its Class is not Object.
   No selected-call, argument completion, imported-body or placement proof follows."
  [emission]
  (when-let [{:keys [kind body-return-carrier compute-method body-context] :as bridge}
             (retained-return-bridge emission)]
    (when (and (= :reference-static-return kind)
               (class? body-return-carrier) (not (.isPrimitive ^Class body-return-carrier))
               (identical? body-return-carrier (.getReturnType ^java.lang.reflect.Method compute-method))
               (= :ref (:return-stack-type body-context) (:emitted-result-type body-context)))
      bridge)))

(defn- retain-call-observation!
  "Retain one actual emitter observation per original call occurrence.
   Repeated emission is ambiguous, never repaired by structural equality."
  [ctx family observation repeated-reason]
  (when-let [token (::call-occurrence ctx)]
    (when me/*emission-inputs*
      (let [record (assoc observation :expression (::call-expression ctx))]
        (swap! me/*emission-inputs* update family
               (fn [contexts]
                 (assoc contexts token
                        (if (contains? contexts token)
                          (cond-> {:status :ambiguous}
                            repeated-reason (assoc :reason repeated-reason))
                          record))))))))

(defn- retained-call-observation
  [emission original family]
  (let [token (::call-occurrence (meta original))
        record (get (get emission family) token)]
    (when (and (= :jvm-bytecode (:backend emission)) token
               (identical? original (get (:invocation-catalog emission) token))
               (= :known (:status record)))
      (me/assert-emission-inputs-current! emission)
      record)))

(defn- typed-sibling [head {:keys [source-ns typed-sibling-methods]}]
  (when (and (seq typed-sibling-methods) (symbol? head))
    (get typed-sibling-methods (ns-resolve (or source-ns *ns*) head))))

(defn- operation-method
  "The method in this class for the global receiver `impl` of a scalar
  operation: a method of a generic that the registry describes as one, which
  gives a number or a flag, such as `+` of two longs. Its body is in this class
  and in the basis of the code, which is made again when the operation is
  defined again. Every other callee is called through its receiver."
  [impl ctx]
  (let [n (name impl)]
    (when (.endsWith n "-impl")
      (let [{:keys [source-var return-tag] :as method}
            (typed-sibling (symbol (namespace impl) (subs n 0 (- (count n) 5))) ctx)]
        (when (and method (contains? '#{int long float double boolean} return-tag)
                   (some-> (:raster.core/generic (meta source-var)) intrinsics/operation?))
          method)))))

(defn- method-local-callee-candidate?
  "Conservative denial for operands whose original method-local callees are
   not retained by the input outliner. Match the emitter's actual lookup keys;
   this is not a function registry, dispatch proof or purity analysis."
  [expression ctx]
  (cond
    (and (seq? expression) (contains? #{'quote 'clojure.core/quote} (first expression))) false
    (completion/canonical-parts expression)
    (method-local-callee-candidate? (:operand (completion/canonical-parts expression)) ctx)
    :else
    (boolean
     (or (and (seq? expression) (symbol? (first expression))
              (or (typed-sibling (first expression) ctx)
                  (contains? (:sibling-methods ctx) (str (first expression)))))
         (and (coll? expression)
              (some #(method-local-callee-candidate? % ctx) expression))))))

(defn- physical-operand-input
  "Describe an operand using its actual lexical ports and retained context."
  [operand locals ctx]
  (let [visible (set (keys locals))
        free (binding [util/*shadowing-locals* visible]
               (util/free-syms operand))]
    {:operand operand :context (completion/bytecode-operand-context ctx)
     :unretained-sibling-calls? (method-local-callee-candidate? operand ctx)
     ;; A logical hint does not prove a reference nonnull or an exact payload.
     :ports (select-keys locals (filter visible free))}))

(defn- retain-invocation-context!
  [method receiver arguments mode return-carrier locals ctx]
  (when-let [token (::call-occurrence ctx)]
    (when me/*emission-inputs*
      (let [input #(physical-operand-input % locals ctx)
            guarded? (= mode :guarded-local-typed-interface)
            record (cond-> {:status (if guarded? :unsupported :known)
                    :method method :receiver receiver :expression (::call-expression ctx)
                    :receiver-input (input receiver)
                    :invocation-mode mode :return-carrier return-carrier
                    :element-type (:element-type ctx)
                    :inputs (mapv input arguments)}
                     guarded? (assoc :reason :runtime-selected-input-context))]
        (retain-call-observation! ctx :invocation-contexts record
                                  :repeated-emitted-invocation-context)))))

(defn ^:no-doc retained-invocation-context
  "Query one ORIGINAL occurrence from a trusted, guarded bytecode emission.
   The caller separately owns selected-definition/implementation correspondence.
   Copies, missing/cloned contexts and stale dependencies cannot establish it."
  [emission expression]
  (retained-call-observation emission expression :invocation-contexts))

(defn ^:no-doc retained-input-call-context
  "Follow an actual emitted input edge to its nested invocation context.
   Expanded operands are not the source catalog's original objects. Their
   authority comes from exact parent-input/child-emission identity, never a
   copied occurrence annotation or structural expression equality."
  [emission original input-index]
  (when-let [parent (retained-invocation-context emission original)]
    (when (and (integer? input-index) (<= 0 input-index) (< input-index (count (:inputs parent))))
      (let [operand (get-in parent [:inputs input-index :operand])
            child (get (:invocation-contexts emission) (::call-occurrence (meta operand)))]
        (when (and (= :known (:status child)) (identical? operand (:expression child)))
          (assoc child :source-original
                 (get (:invocation-catalog emission) (::call-occurrence (meta operand)))))))))

(defn ^:no-doc retained-input-source-context
  "Associate a compound input with its ORIGINAL owned source occurrence.
   This proves correspondence, not semantic equivalence of arbitrary expanded
   syntax. Consumers must still close the admitted lexical/read/call region.
   A transformed wrapper without the same immediate occurrence refuses."
  [emission original input-index]
  (when-let [parent (retained-invocation-context emission original)]
    (let [arguments (vec (util/call-args original))]
      (when (and (integer? input-index) (<= 0 input-index)
                 (= (count arguments) (count (:inputs parent)))
                 (< input-index (count arguments)))
        (let [source (nth arguments input-index)
              input (nth (:inputs parent) input-index)
              actual (:operand input)
              scope-token (::binding-scope-occurrence (meta source))
              call-token (::call-occurrence (meta source))
              reduction (retained-reduction-emission emission source)]
          (when (or (and scope-token
                         (identical? source (get (:binding-catalog emission) scope-token))
                         (identical? scope-token (::binding-scope-occurrence (meta actual))))
                    (and call-token
                         (identical? source (get (:invocation-catalog emission) call-token))
                         (identical? call-token (::call-occurrence (meta actual))))
                    ;; Reduction expansion changes the immediate input's
                    ;; syntax. Its actual emitted bound scope, not a copied
                    ;; source token, establishes this parent/region edge.
                    (and reduction (identical? actual (get-in reduction [:bound :expression]))))
            (assoc input :source-original source)))))))

(defn- retain-floating-conversion! [ctx operand input-type target-carrier locals]
  (when-let [token (::call-occurrence ctx)]
    (when me/*emission-inputs*
      (let [free (binding [util/*shadowing-locals* (set (keys locals))] (util/free-syms operand))
            record {:status :known :expression (::call-expression ctx)
                    :operand operand :input-type input-type :target-carrier target-carrier
                    :context (completion/bytecode-operand-context ctx)
                    :ports (select-keys locals free)}]
        (retain-call-observation! ctx :floating-conversion-contexts record nil)))))

(defn ^:no-doc retained-floating-conversion
  "Actual emitted FP conversion of an exact original source occurrence.
   Consumers separately prove their admitted operand domain; the source name
   or logical result tag alone cannot establish this evidence."
  [emission original]
  (retained-call-observation emission original :floating-conversion-contexts))

(defn- pre-expand-par-forms
  "Pre-process forms for bytecode compilation:
  1. Replace raster.par/map! and reduce with int-counted loop* expansions
  2. Replace clojure.core/dotimes with int-counted loop* (dotimes promotes
     to long, preventing C2 counted loop recognition)
  The par macros and dotimes use long counters for Clojure eval, but the
  bytecode compiler needs int counters for IF_ICMPGE."
  [form]
  (cond
    ;; Quoted values are owned data, never executable syntax to rebuild.
    (and (seq? form) (contains? #{'quote 'clojure.core/quote} (first form))) form
    ;; Keep conditional bindings intact here. Only the scoped emitter can
    ;; establish the identity of a comparison and the lifetime of its value.
    (par/par-map-form? form)
    (try (par/expand-par-map! form)
         (catch Throwable _ form))
    ;; map-void! → dotimes (side-effect only, no output array)
    (par/par-map-void-form? form)
    (let [[_ idx-sym bound-expr body-expr] form]
      (pre-expand-par-forms
       (list 'clojure.core/dotimes [idx-sym bound-expr] body-expr)))

    (par/par-reduce-form? form)
    (expand-owned-reduction form)

    ;; Replace (dotimes [i n] body) with int-counted loop*
    (and (seq? form)
         (let [h (first form)]
           (or (= h 'clojure.core/dotimes) (= h 'dotimes)))
         (vector? (second form))
         (= 2 (count (second form))))
    (let [[_ [i-sym bound-expr] & body] form
          n-sym (gensym "n__")]
      (pre-expand-par-forms
       (list 'let* [n-sym (list 'clojure.core/int bound-expr)]
             (list 'loop* [i-sym '(clojure.core/int 0)]
                   (list 'if (list 'clojure.core/< i-sym n-sym)
                         (apply list 'do (concat body
                                                 [(list 'recur (list 'clojure.core/unchecked-inc-int i-sym))]))
                         nil)))))
    (seq? form)
    (with-meta (apply list (map pre-expand-par-forms form)) (meta form))
    (vector? form)
    (with-meta (mapv pre-expand-par-forms form) (meta form))
    :else form))

(defn- same-frame-loop?
  "Does evaluating this value enter a loop in the current JVM frame?
   Data and nested method bodies are opaque. This predicate never rewrites source."
  [form]
  (cond
    (seq? form) (let [h (first form)]
                  (cond (contains? '#{quote clojure.core/quote fn fn* clojure.core/fn
                                     reify reify* clojure.core/reify deftype deftype*
                                     clojure.core/deftype} h) false
                        (contains? '#{loop loop* clojure.core/loop} h) true
                        :else (boolean (some same-frame-loop? form))))
    (vector? form) (boolean (some same-frame-loop? form))
    (map? form) (boolean (some same-frame-loop? (concat (keys form) (vals form))))
    (set? form) (boolean (some same-frame-loop? form))
    :else false))

(defn- materialize-form
  "Run the `materialize` pass on a single form: pure par/pmap (value-producing,
  no output buffer — e.g. from `broadcast`) → alloc + par/map!. Used in the
  lazy-JIT compile chain AFTER macroexpand-all, so it sees only plain-symbol
  let* (the pass's input dialect) — running it earlier would rewrite a `let`
  with destructuring to `let*` and orphan the destructured symbols. Keeps the
  JIT path lowering pure par forms via the same pass compile-aot uses, so they
  can't diverge (otherwise pure par/pmap leaks unlowered to the emitter)."
  [form]
  (:form (materialize/materialize-pass form nil)))

;; Forward declarations for mutual recursion
(declare emit-form emit-input emit-object-value emit-boxed emit-boxed-ifn-call narrow-class)

(defn- emit-result-form [code expression locals ctx]
  (if (:object-result? ctx)
    (emit-object-value code expression locals (dissoc ctx :object-result? :void-context))
    (emit-form code expression locals ctx)))
(declare compile-and-cache-deftm!)
(declare no-inline-deftm?)

(defn- emit-operand
  "Emit an operand of arithmetic. A form that leaves its number boxed, such as a
  `try`, gives it at the carrier of its type."
  [code form locals ctx]
  (let [t (emit-form code form locals ctx)
        carrier (when (= :ref t) (#{:int :long :float :double} (keyword (:raster.type/tag (meta form)))))]
    (if carrier (do (emit-coerce code t carrier) carrier) t)))

(defn- emit-body
  "Emit a sequence of body forms, popping intermediate results.
  Returns the stack type of the last form (or :void if empty).
  This is the correct way to emit multi-form bodies (let*, loop*, do, try, etc.).
  Non-last forms are emitted in :void-context (result discarded), allowing
  intrinsics like aset to skip temp storage of the return value."
  [code forms locals ctx]
  (let [stmts (butlast forms)
        last-form (last forms)
        void-ctx (assoc (dissoc ctx :object-result?) :void-context true)]
    (doseq [s stmts]
      (let [t (emit-form code s locals void-ctx)]
        (when-not (#{:void :diverge} t)
          (if (two-slot? t) (.pop2 code) (.pop code)))))
    (if (seq forms)
      ;; Preserve void-context if the enclosing form is already in void context.
      ;; Otherwise dissoc so the last form's value is kept on the stack.
      (emit-result-form code last-form locals
                 (if (:void-context ctx) ctx (dissoc ctx :void-context)))
      :void)))

;; Counter for unique anonymous class names
;; The names it numbers outlive a reload of this namespace.
(defonce ^:private anon-counter (atom 0))

;; ================================================================
;; fn* support — anonymous function / closure compilation
;; ================================================================

(defn- collect-free-vars
  "Walk arity bodies to find symbols referenced from `locals`.
  Correctly tracks scoping: let*/loop* bindings, fn*/ftm params,
  letfn* mutual recursion, and try/catch exception bindings shadow
  outer names and are NOT counted as free variables.
  Returns a sorted vector of [sym local-info] for closed-over vars."
  [arities locals]
  (let [free (atom {})]
    (letfn [(walk-form [form bound]
              (cond
                (symbol? form)
                (when (and (contains? locals form)
                           (not (contains? bound form)))
                  (swap! free assoc form (get locals form)))

                (seq? form)
                (let [h (first form)]
                  (case (when (symbol? h) h)
                    ;; let*/loop*: sequential bindings — each sym visible
                    ;; in subsequent init exprs and in the body
                    (let* loop*)
                    (let [bindings (second form)
                          pairs (partition 2 bindings)
                          body (nnext form)]
                      (loop [ps (seq pairs) b bound]
                        (when ps
                          (let [[sym init] (first ps)]
                            (walk-form init b)
                            (recur (next ps) (conj b sym)))))
                      (let [all-bound (into bound (map first pairs))]
                        (doseq [f body] (walk-form f all-bound))))

                    ;; let: macroexpand to let* (handles destructuring)
                    let
                    (let [expanded (macroexpand-1 (list* 'let (rest form)))]
                      (walk-form expanded bound))

                    ;; fn*/fn: params bind in body, each arity independent
                    (fn* fn)
                    (let [rest-args (rest form)
                          ;; skip optional name symbol
                          arities (cond
                                    (symbol? (first rest-args))
                                    (let [r (rest rest-args)]
                                      (if (vector? (first r)) [r] r))
                                    (vector? (first rest-args))
                                    [rest-args]
                                    :else rest-args)]
                      (doseq [arity arities]
                        (let [params (first arity)
                              body (rest arity)
                              inner (into bound (remove #{'&} params))]
                          (doseq [f body] (walk-form f inner)))))

                    ;; letfn*: all names visible in all fn bodies + body
                    letfn*
                    (let [bindings (second form)
                          pairs (partition 2 bindings)
                          body (nnext form)
                          all-bound (into bound (map first pairs))]
                      (doseq [[_ fn-form] pairs]
                        (walk-form fn-form all-bound))
                      (doseq [f body] (walk-form f all-bound)))

                    ;; try/catch/finally: exception sym binds in catch body
                    try
                    (doseq [sub (rest form)]
                      (if (and (seq? sub) (= 'catch (first sub)))
                        (let [[_ _ex-class ex-sym & catch-body] sub
                              catch-bound (conj bound ex-sym)]
                          (doseq [f catch-body] (walk-form f catch-bound)))
                        (walk-form sub bound)))

                    ;; default: walk all subforms with current bound set
                    (doseq [f form] (walk-form f bound))))

                (vector? form)
                (doseq [f form] (walk-form f bound))

                (map? form)
                (doseq [[k v] form]
                  (walk-form k bound)
                  (walk-form v bound))

                (set? form)
                (doseq [f form] (walk-form f bound))))]
      (doseq [arity arities]
        (let [params (first arity)
              body   (rest arity)
              bound  (set (remove #{'&} params))]
          (doseq [b body] (walk-form b bound)))))
    (vec (sort-by (comp str first) @free))))

(defn- capture-field-desc
  "Translate an actual captured stack carrier once for fields and constructors.
   Boolean is an integer-width JVM local but a Z descriptor, not Object."
  [info]
  (case (:type info)
    :double D-cd :long J-cd :int I-cd :float F-cd :bool Z-cd
    obj-cd))

(defn- closed-tries
  "`form` with every `try` below which operands wait on the stack as the call of a
  closure: a handler starts with an empty stack."
  [form empty-stack?]
  (letfn [(all [forms] (mapv #(closed-tries % empty-stack?) forms))
          (bindings [bs] (into [] (mapcat (fn [[b init]] [b (closed-tries init empty-stack?)])) (partition 2 bs)))
          (clause [[head c e & body :as form]]
            (apply list (if (= 'catch head) (list* head c e (map #(closed-tries % true) body))
                            (cons head (map #(closed-tries % true) (rest form))))))]
    (cond (map? form) (into (empty form) (map (fn [[k v]] [(closed-tries k false) (closed-tries v false)])) form)
          (coll? form)
          (if-not (seq? form)
            (with-meta (into (empty form) (map #(closed-tries % false)) form) (meta form))
            (let [[head & args] form]
              (with-meta
                (case head
                  (quote clojure.core/quote fn* reify* letfn*) form
                  try (let [body (map #(if (and (seq? %) (#{'catch 'finally} (first %))) (clause %) (closed-tries % true)) args)
                            form (with-meta (apply list head body) (meta form))]
                        (if empty-stack? form (list (list 'fn* [] form))))
                  (let let* loop loop*) (list* head (bindings (first args)) (all (rest args)))
                  (do if throw) (apply list head (all args))
                  case* (let [[ge shift mask default clauses & more] args]
                          (list* head (closed-tries ge empty-stack?) shift mask (closed-tries default empty-stack?)
                                 (into (empty clauses) (map (fn [[k [c then]]] [k [c (closed-tries then empty-stack?)]])) clauses) more))
                  (apply list (closed-tries head false) (map #(closed-tries % false) args)))
                (meta form))))
          :else form)))

(defn- placed-tries [forms]
  (let [code? #(and (coll? %) (not (and (seq? %) (contains? '#{quote clojure.core/quote} (first %)))))]
    (if (some #(= 'try %) (tree-seq code? seq forms)) (mapv #(closed-tries % true) forms) forms)))

(defn- expanded
  "The forms of a function body as the emitter takes them."
  [body]
  (placed-tries (map macroexpand-all-preserving body)))

(defn- emit-anon-fn-class
  "Generate an anonymous IFn class with captured fields and invoke methods.
  A body calls the function itself by the name self, if it has one. The
  fields of the captured names `late` are set after the construction.
  Returns {:class-desc ClassDesc, :class Class, :field-names [str...],
           :field-types [ClassDesc...]}"
  [self free-vars late arities ctx]
  (let [class-num  (swap! anon-counter inc)
        class-name (str "raster.compiler.backend.jvm.bytecode.AnonFn__" class-num)
        dot-idx    (.lastIndexOf ^String class-name (int \.))
        pkg        (subs class-name 0 dot-idx)
        simple     (subs class-name (inc dot-idx))
        class-desc (ClassDesc/of pkg simple)
        ;; Field info for captured vars
        field-names (mapv (fn [[sym _]] (str sym)) free-vars)
        field-types (mapv (comp capture-field-desc second) free-vars)
        cf (clojure-classfile)
        bytes (.build cf class-desc
                      (reify java.util.function.Consumer
                        (accept [_ cb]
                          (.withFlags cb (int 0x0001))  ;; PUBLIC
                          (.withVersion cb (ClassFile/latestMajorVersion) (ClassFile/latestMinorVersion))
                    ;; Implement AFn (which implements IFn)
                          (.withSuperclass cb (ClassDesc/ofDescriptor "Lclojure/lang/AFn;"))
                    ;; Fields for captured vars
                          (doseq [[[sym _] fname ftype] (map vector free-vars field-names field-types)]
                            (.withField cb fname ftype (int (if (contains? late sym) 0x0001 0x0012)))) ;; PUBLIC, PRIVATE FINAL
                    ;; Constructor: (captured1, captured2, ...)
                          (let [ctor-mt (MethodTypeDesc/of V-cd (into-array ClassDesc field-types))]
                            (.withMethodBody cb "<init>" ctor-mt
                                             (int 0x0001)  ;; PUBLIC
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                           ;; super()
                                                 (.aload code 0)
                                                 (.invokespecial code
                                                                 (ClassDesc/ofDescriptor "Lclojure/lang/AFn;")
                                                                 "<init>" (MethodTypeDesc/of V-cd no-cd))
                                           ;; Store fields
                                                 (loop [idx 0, slot 1]
                                                   (when (< idx (count field-names))
                                                     (let [fname (nth field-names idx)
                                                           ftype (nth field-types idx)]
                                                       (.aload code 0)
                                                       (cond
                                                         (.equals ftype D-cd) (.dload code slot)
                                                         (.equals ftype J-cd) (.lload code slot)
                                                         (or (.equals ftype I-cd) (.equals ftype Z-cd)) (.iload code slot)
                                                         (.equals ftype F-cd) (.fload code slot)
                                                         :else (.aload code slot))
                                                       (.putfield code class-desc fname ftype)
                                                       (recur (inc idx)
                                                              (+ slot (if (or (.equals ftype D-cd)
                                                                              (.equals ftype J-cd))
                                                                        2 1))))))
                                                 (.return_ code)))))
                    ;; Invoke methods for each arity
                          (doseq [arity arities]
                            (let [params (first arity)
                                  body   (rest arity)
                                  n      (count params)
                                  invoke-mt (MethodTypeDesc/of obj-cd
                                                               (into-array ClassDesc (repeat n obj-cd)))]
                              (.withMethodBody cb "invoke" invoke-mt
                                               (int 0x0001)  ;; PUBLIC
                                               (reify java.util.function.Consumer
                                                 (accept [_ code]
                                             ;; Build locals: slot 0 = this, slots 1..n = params (Object)
                                                   (let [next-slot (atom (inc n))
                                                   ;; Captured vars → load from fields
                                                         captured-locals
                                                         (reduce
                                                          (fn [locs [sym info]]
                                                            (let [fname (str sym)
                                                                  ftype (capture-field-desc info)
                                                                  st (:type info)
                                                                  slot (let [s @next-slot]
                                                                         (swap! next-slot + (if (two-slot? st) 2 1))
                                                                         s)]
                                                        ;; Load field from this
                                                              (.aload code 0)
                                                              (.getfield code class-desc fname ftype)
                                                              ;; Checkcast ref captures with known types. Array-typed
                                                              ;; captures (floats/doubles/ints/longs) are stored in
                                                              ;; Object fields but used as [F/[D/[I/[J (e.g. Vector API
                                                              ;; .intoArray) → checkcast to the array type, else the
                                                              ;; verifier rejects Object-not-assignable-to-[F.
                                                              (when (and (= st :ref) (:hint info)
                                                                         (not= (:hint info) 'Object))
                                                                (let [hint (:hint info)
                                                                      arr-cd (case hint
                                                                               floats  fltarr-cd
                                                                               doubles dblarr-cd
                                                                               ints    intarr-cd
                                                                               longs   lngarr-cd
                                                                               nil)]
                                                                  (if arr-cd
                                                                    (.checkcast code arr-cd)
                                                                    (let [cls (or (try (Class/forName (str hint))
                                                                                       (catch Exception _ nil))
                                                                                  (when-let [r (ns-resolve
                                                                                                (or (:source-ns ctx) *ns*)
                                                                                                (symbol (str hint)))]
                                                                                    (when (class? r) r)))]
                                                                      (when cls
                                                                        (.checkcast code (class-desc-of cls)))))))
                                                              (case st
                                                                :double (.dstore code slot)
                                                                :long   (.lstore code slot)
                                                                (:int :bool) (.istore code slot)
                                                                :float  (.fstore code slot)
                                                                (.astore code slot))
                                                              (assoc locs sym {:slot slot :type st
                                                                               :hint (:hint info)})))
                                                          (if self {self {:slot 0 :type :ref}} {}) free-vars)
                                                   ;; Params → Object refs at slots 1..n
                                                         param-locals
                                                         (reduce
                                                          (fn [locs [i p]]
                                                            (assoc locs p {:slot (inc i) :type :ref}))
                                                          captured-locals
                                                          (map-indexed vector params))
                                                         inner-ctx {:class-desc class-desc
                                                                    :literal-owner (:literal-owner ctx)
                                                                    :object-result? true
                                                                    :next-slot  next-slot
                                                                    :source-ns  (:source-ns ctx)
                                                                    ;; Propagate typing/sibling context from the enclosing
                                                                    ;; method — without :element-type the body compiles
                                                                    ;; float ops as double (stray Double local → bad
                                                                    ;; stack-map frame → VerifyError in SIMD closures).
                                                                    :element-type          (:element-type ctx)
                                                                    :sibling-methods       (:sibling-methods ctx)
                                                                    :typed-sibling-methods (:typed-sibling-methods ctx)}
                                                         expanded-body (expanded body)
                                                         ret-type (emit-body code expanded-body param-locals inner-ctx)]
                                               ;; Box and return
                                                     (case ret-type
                                                       :ref    nil
                                                       :double (.invokestatic code dbl-box-cd "valueOf"
                                                                              (MethodTypeDesc/of dbl-box-cd (into-array ClassDesc [D-cd])))
                                                       :float  (.invokestatic code flt-box-cd "valueOf"
                                                                              (MethodTypeDesc/of flt-box-cd (into-array ClassDesc [F-cd])))
                                                       :int    (.invokestatic code int-box-cd "valueOf"
                                                                              (MethodTypeDesc/of int-box-cd (into-array ClassDesc [I-cd])))
                                                       :bool   (.invokestatic code bool-box-cd "valueOf"
                                                                              (MethodTypeDesc/of bool-box-cd (into-array ClassDesc [Z-cd])))
                                                       :long   (.invokestatic code long-box-cd "valueOf"
                                                                              (MethodTypeDesc/of long-box-cd (into-array ClassDesc [J-cd])))
                                                       :void   (.aconst_null code)
                                                       :diverge nil)
                                                     (.areturn code))))))))))
        ;; Verify bytecode before loading
        _ (try (.verify (java.lang.classfile.ClassFile/of) bytes)
               (catch Exception e
                 (println "WARNING: Bytecode verification failed for" class-name ":" (.getMessage e))))
        _ (when-let [dir (System/getProperty "raster.dumpdir")]
            (try (java.nio.file.Files/write
                  (.toPath (java.io.File. dir (str (clojure.string/replace class-name "." "_") ".class")))
                  bytes (make-array java.nio.file.OpenOption 0))
                 (catch Throwable _ nil)))
        loader (compilation-loader)
        cls (.defineClass loader class-name bytes nil)]
    {:class-desc class-desc
     :class      cls
     :field-names field-names
     :field-types field-types}))

;; ================================================================
;; reify* support — typed interface implementation with closures
;; ================================================================

(defn- resolve-interface-class
  "Resolve an interface symbol/class to a Class object."
  [iface-sym source-ns]
  (let [s (str iface-sym)]
    (or (try (Class/forName s) (catch Exception _ nil))
        (try (Class/forName (.replace s "/" ".")) (catch Exception _ nil))
        (when source-ns
          (when-let [r (ns-resolve source-ns (symbol s))]
            (when (class? r) r))))))

(defn- find-interface-method
  "Find a method by name and param count (excluding `this`) in a list of interface classes.
  Returns the java.lang.reflect.Method or nil."
  [method-name n-params iface-classes]
  (some (fn [^Class cls]
          (first (filter (fn [^java.lang.reflect.Method m]
                           (and (= (.getName m) method-name)
                                (= (.getParameterCount m) n-params)))
                         (.getMethods cls))))
        iface-classes))

(defn- emit-reify-class
  "Generate a class implementing the given interfaces with typed methods.
  Free variables are captured as fields, same as fn* closures.
  Implements IObj/IMeta for vary-meta compatibility (needed by ftm expansion).
  Returns {:class-desc ClassDesc, :field-names [...], :field-types [...]}"
  [iface-syms method-specs free-vars ctx]
  (let [class-num  (swap! anon-counter inc)
        class-name (str "raster.compiler.backend.jvm.bytecode.Reify__" class-num)
        dot-idx    (.lastIndexOf ^String class-name (int \.))
        pkg        (subs class-name 0 dot-idx)
        simple     (subs class-name (inc dot-idx))
        class-desc (ClassDesc/of pkg simple)
        source-ns  (or (:source-ns ctx) *ns*)
        ;; Resolve interface classes
        iface-classes (mapv #(resolve-interface-class % source-ns) iface-syms)
        _  (doseq [[sym cls] (map vector iface-syms iface-classes)]
             (when-not cls
               (throw (ex-info (str "Cannot resolve interface: " sym) {:interface sym}))))
        ;; Determine superclass: if IFn is among interfaces, extend AFn
        has-ifn? (some #(= clojure.lang.IFn %) iface-classes)
        super-cd (if has-ifn?
                   (ClassDesc/ofDescriptor "Lclojure/lang/AFn;")
                   obj-cd)
        ;; Interface ClassDescs (exclude IFn if extending AFn, since AFn implements IFn)
        ;; Always add IObj for vary-meta compatibility
        iobj-cd (ClassDesc/ofDescriptor "Lclojure/lang/IObj;")
        iface-cds (-> (mapv (fn [^Class c] (class-desc-of c))
                            (if has-ifn?
                              (remove #(= clojure.lang.IFn %) iface-classes)
                              iface-classes))
                      (conj iobj-cd))
        ;; ClassDescs for IObj/IMeta support
        ipmap-cd (ClassDesc/ofDescriptor "Lclojure/lang/IPersistentMap;")
        ;; Field info for captured vars
        field-names (mapv (fn [[sym _]] (str sym)) free-vars)
        field-types (mapv (comp capture-field-desc second) free-vars)
        ;; Full constructor takes all captured fields + __meta as last param
        all-ctor-types (conj field-types ipmap-cd)
        cf (clojure-classfile)
        bytes (.build cf class-desc
                      (reify java.util.function.Consumer
                        (accept [_ cb]
                          (.withFlags cb (int 0x0001))  ;; PUBLIC
                          (.withVersion cb (ClassFile/latestMajorVersion) (ClassFile/latestMinorVersion))
                          (.withSuperclass cb super-cd)
                    ;; Add interfaces (including IObj)
                          (.withInterfaceSymbols cb (into-array ClassDesc iface-cds))
                    ;; Fields for captured vars
                          (doseq [[fname ftype] (map vector field-names field-types)]
                            (.withField cb fname ftype (int 0x0012))) ;; PRIVATE FINAL
                    ;; __meta field for IObj
                          (.withField cb "__meta" ipmap-cd (int 0x0012)) ;; PRIVATE FINAL
                    ;; Primary constructor: (captured1, captured2, ...) — sets __meta=null
                          (let [ctor-mt (MethodTypeDesc/of V-cd (into-array ClassDesc field-types))]
                            (.withMethodBody cb "<init>" ctor-mt
                                             (int 0x0001)  ;; PUBLIC
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                           ;; super()
                                                 (.aload code 0)
                                                 (.invokespecial code super-cd
                                                                 "<init>" (MethodTypeDesc/of V-cd no-cd))
                                           ;; Store captured fields
                                                 (loop [idx 0, slot 1]
                                                   (when (< idx (count field-names))
                                                     (let [fname (nth field-names idx)
                                                           ftype (nth field-types idx)]
                                                       (.aload code 0)
                                                       (cond
                                                         (.equals ftype D-cd) (.dload code slot)
                                                         (.equals ftype J-cd) (.lload code slot)
                                                         (or (.equals ftype I-cd) (.equals ftype Z-cd)) (.iload code slot)
                                                         (.equals ftype F-cd) (.fload code slot)
                                                         :else (.aload code slot))
                                                       (.putfield code class-desc fname ftype)
                                                       (recur (inc idx)
                                                              (+ slot (if (or (.equals ftype D-cd)
                                                                              (.equals ftype J-cd))
                                                                        2 1))))))
                                           ;; __meta = null
                                                 (.aload code 0)
                                                 (.aconst_null code)
                                                 (.putfield code class-desc "__meta" ipmap-cd)
                                                 (.return_ code)))))
                    ;; Full constructor: (captured1, ..., __meta) — for withMeta
                          (let [full-ctor-mt (MethodTypeDesc/of V-cd (into-array ClassDesc all-ctor-types))]
                            (.withMethodBody cb "<init>" full-ctor-mt
                                             (int 0x0001)  ;; PUBLIC
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                           ;; super()
                                                 (.aload code 0)
                                                 (.invokespecial code super-cd
                                                                 "<init>" (MethodTypeDesc/of V-cd no-cd))
                                           ;; Store captured fields
                                                 (loop [idx 0, slot 1]
                                                   (when (< idx (count field-names))
                                                     (let [fname (nth field-names idx)
                                                           ftype (nth field-types idx)]
                                                       (.aload code 0)
                                                       (cond
                                                         (.equals ftype D-cd) (.dload code slot)
                                                         (.equals ftype J-cd) (.lload code slot)
                                                         (or (.equals ftype I-cd) (.equals ftype Z-cd)) (.iload code slot)
                                                         (.equals ftype F-cd) (.fload code slot)
                                                         :else (.aload code slot))
                                                       (.putfield code class-desc fname ftype)
                                                       (recur (inc idx)
                                                              (+ slot (if (or (.equals ftype D-cd)
                                                                              (.equals ftype J-cd))
                                                                        2 1))))))
                                           ;; Store __meta (last ctor param)
                                                 (let [meta-slot (loop [idx 0, slot 1]
                                                                   (if (>= idx (count field-names))
                                                                     slot
                                                                     (let [ftype (nth field-types idx)]
                                                                       (recur (inc idx)
                                                                              (+ slot (if (or (.equals ftype D-cd)
                                                                                              (.equals ftype J-cd))
                                                                                        2 1))))))]
                                                   (.aload code 0)
                                                   (.aload code meta-slot)
                                                   (.putfield code class-desc "__meta" ipmap-cd))
                                                 (.return_ code)))))
                    ;; meta() method — returns __meta field
                          (.withMethodBody cb "meta"
                                           (MethodTypeDesc/of ipmap-cd no-cd)
                                           (int 0x0001)  ;; PUBLIC
                                           (reify java.util.function.Consumer
                                             (accept [_ code]
                                               (.aload code 0)
                                               (.getfield code class-desc "__meta" ipmap-cd)
                                               (.areturn code))))
                    ;; withMeta(IPersistentMap) — creates new instance with same captures + new meta
                          (.withMethodBody cb "withMeta"
                                           (MethodTypeDesc/of iobj-cd (into-array ClassDesc [ipmap-cd]))
                                           (int 0x0001)  ;; PUBLIC
                                           (reify java.util.function.Consumer
                                             (accept [_ code]
                                         ;; new ThisClass(field1, field2, ..., newMeta)
                                               (.new_ code class-desc)
                                               (.dup code)
                                         ;; Load all captured fields from this
                                               (doseq [[fname ftype] (map vector field-names field-types)]
                                                 (.aload code 0)
                                                 (.getfield code class-desc fname ftype))
                                         ;; Load newMeta from arg slot 1
                                               (.aload code 1)
                                         ;; Invoke full constructor
                                               (.invokespecial code class-desc "<init>"
                                                               (MethodTypeDesc/of V-cd (into-array ClassDesc all-ctor-types)))
                                               (.areturn code))))
                    ;; Emit each method
                          (doseq [method-spec method-specs]
                            (let [meth-name-sym (first method-spec)
                                  meth-name-str (str meth-name-sym)
                                  params        (second method-spec)
                                  body          (nnext method-spec)
                                  this-sym      (first params)
                                  method-params (vec (rest params))
                                  n-params      (count method-params)
                            ;; Find the matching method via reflection
                                  method        (find-interface-method meth-name-str n-params iface-classes)]
                              (if-not method
                          ;; No interface method found — emit as Object invoke
                          ;; (fallback for IFn.invoke which may not appear in reflection
                          ;;  if AFn is the superclass)
                                (let [invoke-mt (MethodTypeDesc/of obj-cd
                                                                   (into-array ClassDesc (repeat n-params obj-cd)))]
                                  (.withMethodBody cb meth-name-str invoke-mt
                                                   (int 0x0001) ;; PUBLIC
                                                   (reify java.util.function.Consumer
                                                     (accept [_ code]
                                                       (let [next-slot (atom (inc n-params))
                                                       ;; Load captured vars from fields
                                                             captured-locals
                                                             (reduce
                                                              (fn [locs [sym info]]
                                                                (let [fname (str sym)
                                                                      ftype (capture-field-desc info)
                                                                      st (:type info)
                                                                      slot (let [s @next-slot]
                                                                             (swap! next-slot + (if (two-slot? st) 2 1))
                                                                             s)]
                                                                  (.aload code 0)
                                                                  (.getfield code class-desc fname ftype)
                                                                  (when (and (= st :ref) (:hint info)
                                                                             (not= (:hint info) 'Object))
                                                                    (let [hint (:hint info)
                                                                          cls (or (try (Class/forName (str hint))
                                                                                       (catch Exception _ nil))
                                                                                  (when-let [r (ns-resolve source-ns (symbol (str hint)))]
                                                                                    (when (class? r) r)))]
                                                                      (when cls (.checkcast code (class-desc-of cls)))))
                                                                  (case st
                                                                    :double (.dstore code slot)
                                                                    :long   (.lstore code slot)
                                                                    (:int :bool) (.istore code slot)
                                                                    :float  (.fstore code slot)
                                                                    (.astore code slot))
                                                                  (assoc locs sym {:slot slot :type st :hint (:hint info)})))
                                                              {this-sym {:slot 0 :type :ref}} free-vars)
                                                       ;; Params: all Object for IFn.invoke
                                                             param-locals
                                                             (reduce
                                                              (fn [locs [i p]]
                                                                (assoc locs p {:slot (inc i) :type :ref}))
                                                              captured-locals
                                                              (map-indexed vector method-params))
                                                             inner-ctx {:class-desc class-desc
                                                                        :literal-owner (:literal-owner ctx)
                                                                        :object-result? true
                                                                        :next-slot  next-slot
                                                                        :source-ns  source-ns}
                                                             expanded-body (expanded body)
                                                             ret-type (emit-body code expanded-body param-locals inner-ctx)]
                                                   ;; Box and return Object
                                                         (case ret-type
                                                           :ref     nil
                                                           :double  (.invokestatic code dbl-box-cd "valueOf"
                                                                                   (MethodTypeDesc/of dbl-box-cd (into-array ClassDesc [D-cd])))
                                                           :float   (.invokestatic code flt-box-cd "valueOf"
                                                                                   (MethodTypeDesc/of flt-box-cd (into-array ClassDesc [F-cd])))
                                                           :int     (.invokestatic code int-box-cd "valueOf"
                                                                                   (MethodTypeDesc/of int-box-cd (into-array ClassDesc [I-cd])))
                                                           :bool    (.invokestatic code bool-box-cd "valueOf"
                                                                                   (MethodTypeDesc/of bool-box-cd (into-array ClassDesc [Z-cd])))
                                                           :long    (.invokestatic code long-box-cd "valueOf"
                                                                                   (MethodTypeDesc/of long-box-cd (into-array ClassDesc [J-cd])))
                                                           :void    (.aconst_null code)
                                                           :diverge nil)
                                                         (.areturn code))))))
                          ;; Found interface method — emit with correct types
                                (let [^java.lang.reflect.Method method method
                                      param-types  (.getParameterTypes method)
                                      ret-class    (.getReturnType method)
                                      ret-st       (class-type->stack ret-class)
                                      param-cds    (mapv class-desc-of param-types)
                                      ret-cd       (class-desc-of ret-class)
                                      meth-mt      (MethodTypeDesc/of ret-cd (into-array ClassDesc param-cds))]
                                  (.withMethodBody cb meth-name-str meth-mt
                                                   (int 0x0001) ;; PUBLIC
                                                   (reify java.util.function.Consumer
                                                     (accept [_ code]
                                                 ;; Build locals: slot 0 = this (ref)
                                                 ;; Typed params get correct slot widths
                                                       (let [;; Calculate param slots accounting for double/long width
                                                             param-slot-info
                                                             (loop [i 0, slot 1, acc []]
                                                               (if (>= i n-params)
                                                                 acc
                                                                 (let [^Class pt (aget param-types i)
                                                                       st (class-type->stack pt)]
                                                                   (recur (inc i)
                                                                          (+ slot (if (two-slot? st) 2 1))
                                                                          (conj acc {:slot slot :type st})))))
                                                             first-free-slot (if (seq param-slot-info)
                                                                               (let [{:keys [slot type]} (last param-slot-info)]
                                                                                 (+ slot (if (two-slot? type) 2 1)))
                                                                               1)
                                                             next-slot (atom first-free-slot)
                                                       ;; Load captured vars from fields
                                                             captured-locals
                                                             (reduce
                                                              (fn [locs [sym info]]
                                                                (let [fname (str sym)
                                                                      ftype (capture-field-desc info)
                                                                      st (:type info)
                                                                      slot (let [s @next-slot]
                                                                             (swap! next-slot + (if (two-slot? st) 2 1))
                                                                             s)]
                                                                  (.aload code 0)
                                                                  (.getfield code class-desc fname ftype)
                                                                  (when (and (= st :ref) (:hint info)
                                                                             (not= (:hint info) 'Object))
                                                                    (let [hint (:hint info)
                                                                          cls (or (try (Class/forName (str hint))
                                                                                       (catch Exception _ nil))
                                                                                  (when-let [r (ns-resolve source-ns (symbol (str hint)))]
                                                                                    (when (class? r) r)))]
                                                                      (when cls (.checkcast code (class-desc-of cls)))))
                                                                  (case st
                                                                    :double (.dstore code slot)
                                                                    :long   (.lstore code slot)
                                                                    (:int :bool) (.istore code slot)
                                                                    :float  (.fstore code slot)
                                                                    (.astore code slot))
                                                                  (assoc locs sym {:slot slot :type st :hint (:hint info)})))
                                                              {this-sym {:slot 0 :type :ref}} free-vars)
                                                       ;; Build param locals with correct types from interface
                                                             param-locals
                                                             (reduce
                                                              (fn [locs [i p]]
                                                                (let [{:keys [slot type]} (nth param-slot-info i)]
                                                                  (assoc locs p {:slot slot :type type})))
                                                              captured-locals
                                                              (map-indexed vector method-params))
                                                             inner-ctx {:class-desc class-desc
                                                                        :literal-owner (:literal-owner ctx)
                                                                        :object-result? (= :ref ret-st)
                                                                        :next-slot  next-slot
                                                                        :source-ns  source-ns}
                                                             expanded-body (expanded body)
                                                             body-type (emit-body code expanded-body param-locals inner-ctx)]
                                                   ;; Coerce body result to method return type
                                                         (when (and (not= body-type ret-st)
                                                                    (not (diverge? body-type)))
                                                           (cond
                                                       ;; void return — pop the value
                                                             (= ret-st :void)
                                                             (when-not (#{:void :diverge} body-type)
                                                               (if (two-slot? body-type) (.pop2 code) (.pop code)))
                                                       ;; need to coerce
                                                             :else
                                                             (emit-coerce code body-type ret-st)))
                                                   ;; Return with correct instruction
                                                         (case ret-st
                                                           :double  (.dreturn code)
                                                           :long    (.lreturn code)
                                                           (:int :bool) (.ireturn code)
                                                           :float   (.freturn code)
                                                           :void    (.return_ code)
                                                           (.areturn code)))))))))))))
        loader (compilation-loader)
        cls (.defineClass loader class-name bytes nil)]
    {:class-desc class-desc
     :class      cls
     :field-names field-names
     :field-types field-types}))

;; ================================================================
;; emit-core-intrinsic — clojure.core function bytecode
;; ================================================================

(defn- emit-floating-order
  "Compare completed floating operands. Choose the unordered result for the
   ORIGINAL predicate, including when its branch is subsequently inverted."
  [code type operator]
  (let [unordered-low? (contains? #{">" ">="} operator)]
    (case type
      :float (if unordered-low? (.fcmpl code) (.fcmpg code))
      :double (if unordered-low? (.dcmpl code) (.dcmpg code)))))

(defn- emit-branch-if-false!
  "Consume an evaluated Clojure predicate. Only nil and false are falsy.
   Numeric zero is truthy even when an int and a boolean share a JVM slot kind."
  [code t target]
  (case t
    :bool (.ifeq code target)
    :ref (let [non-null (.newLabel code)]
           (.dup code)
           (.ifnonnull code non-null)
           (.pop code)
           (.goto_ code target)
           (.labelBinding code non-null)
           (.getstatic code (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")
                       "FALSE" (ClassDesc/ofDescriptor "Ljava/lang/Boolean;"))
           (.if_acmpeq code target))
    (:int :float) (.pop code)
    (:long :double) (.pop2 code)))

(defn- emit-narrow-cast
  "Clojure's checked cast to a byte, a short or a char, an `int` slot."
  [code carrier arg locals ctx]
  (let [t (emit-form code arg locals ctx)
        operand ({:double D-cd :float F-cd :long J-cd :int I-cd} t obj-cd)
        result (class-desc-of ({"byte" Byte/TYPE "short" Short/TYPE "char" Character/TYPE} carrier))]
    (if (= :diverge t)
      t
      (do (case t :bool (emit-box-to-ref code t) :void (.aconst_null code) nil)
          (.invokestatic code rt-cd (str carrier "Cast") (MethodTypeDesc/of result (into-array ClassDesc [operand])))
          :int))))

(defn- emit-predicate-intrinsic
  "Emit bytecode for type predicates, boolean logic, coercions, and
   sign/parity predicates."
  [code head-name args locals ctx]
  (case head-name
    ;; ---- Type predicates ----
    "nil?"
    (let [null-label (.newLabel code)
          end-label  (.newLabel code)]
      (emit-boxed code (first args) locals ctx)
      (.ifnull code null-label)
      (.ldc code (int 0)) (.goto_ code end-label)
      (.labelBinding code null-label) (.ldc code (int 1))
      (.labelBinding code end-label) :bool)

    "some?"
    (let [null-label (.newLabel code)
          end-label  (.newLabel code)]
      (emit-boxed code (first args) locals ctx)
      (.ifnull code null-label)
      (.ldc code (int 1)) (.goto_ code end-label)
      (.labelBinding code null-label) (.ldc code (int 0))
      (.labelBinding code end-label) :bool)

    "identical?"
    (do
      (emit-object-value code (first args) locals ctx)
      (emit-object-value code (second args) locals ctx)
      (let [eq-label  (.newLabel code)
            end-label (.newLabel code)]
        (.if_acmpeq code eq-label)
        (.ldc code (int 0)) (.goto_ code end-label)
        (.labelBinding code eq-label) (.ldc code (int 1))
        (.labelBinding code end-label) :bool))

    "instance?"
    (let [[tested value] args
          c (if (symbol? tested) (when-not (contains? locals tested) (resolved-class tested ctx)) (when (class? tested) tested))]
      (if c
        (do (emit-object-value code value locals ctx)
            (.instanceOf code (class-desc-of c)))
        (do (emit-object-value code tested locals ctx)
            (.checkcast code class-cd)
            (emit-object-value code value locals ctx)
            (.invokevirtual code class-cd "isInstance" (MethodTypeDesc/of Z-cd (into-array ClassDesc [obj-cd])))))
      :bool)

    "boolean?"
    (do
      (emit-boxed code (first args) locals ctx)
      (.instanceOf code (ClassDesc/ofDescriptor "Ljava/lang/Boolean;"))
      :bool)

    "number?"
    (do
      (emit-boxed code (first args) locals ctx)
      (.instanceOf code number-cd)
      :bool)

    "string?"
    (do
      (emit-boxed code (first args) locals ctx)
      (.instanceOf code (ClassDesc/ofDescriptor "Ljava/lang/String;"))
      :bool)

    ;; ---- Boolean logic ----
    "not"
    (let [t (emit-form code (first args) locals ctx)
          false-label (.newLabel code)
          end-label   (.newLabel code)]
      (emit-branch-if-false! code t false-label)
      (.ldc code (int 0))
      (.goto_ code end-label)
      (.labelBinding code false-label)
      (.ldc code (int 1))
      (.labelBinding code end-label)
      :bool)

    ;; ---- Numeric coercions ----
    ("byte" "short" "char") (emit-narrow-cast code head-name (first args) locals ctx)
    "boolean" (let [t (emit-form code (first args) locals ctx)
                    true-label (.newLabel code)
                    end-label  (.newLabel code)]
                (case t
                  :bool :bool  ;; already a boolean, no-op
                  :int  (do (.ifne code true-label)
                            (.ldc code (int 0)) (.goto_ code end-label)
                            (.labelBinding code true-label) (.ldc code (int 1))
                            (.labelBinding code end-label))
                  :ref  (let [not-null (.newLabel code)]
                          (.dup code)
                          (.ifnonnull code not-null)
                          (.pop code)
                          (.ldc code (int 0)) (.goto_ code end-label)
                          (.labelBinding code not-null)
                          (.getstatic code (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")
                                      "FALSE" (ClassDesc/ofDescriptor "Ljava/lang/Boolean;"))
                          (.if_acmpeq code true-label)
                          ;; truthy
                          (.ldc code (int 1)) (.goto_ code end-label)
                          (.labelBinding code true-label) (.ldc code (int 0))
                          (.labelBinding code end-label))
                  :double (do (.ldc code 0.0) (.dcmpl code)
                              (.ifne code true-label)
                              (.ldc code (int 0)) (.goto_ code end-label)
                              (.labelBinding code true-label) (.ldc code (int 1))
                              (.labelBinding code end-label))
                  :float  (do (.ldc code (float 0.0)) (.fcmpl code)
                              (.ifne code true-label)
                              (.ldc code (int 0)) (.goto_ code end-label)
                              (.labelBinding code true-label) (.ldc code (int 1))
                              (.labelBinding code end-label))
                  :long   (do (.ldc code (long 0)) (.lcmp code)
                              (.ifne code true-label)
                              (.ldc code (int 0)) (.goto_ code end-label)
                              (.labelBinding code true-label) (.ldc code (int 1))
                              (.labelBinding code end-label)))
                :bool)

    ;; ---- Array constructors ----
    "make-array"    (let [src-ns (or (:source-ns ctx) *ns*)
                          cls (or (try (Class/forName (str (first args))) (catch Exception _ nil))
                                  (when-let [r (ns-resolve src-ns (symbol (str (first args))))]
                                    (when (class? r) r))
                                  Object)]
                      (let [t (emit-form code (second args) locals ctx)]
                        (when (not= t :int) (emit-coerce code t :int)))
                      (.anewarray code (class-desc-of cls)) :ref)

    ;; ---- abs (polymorphic) ----
    "abs" (let [t (emit-operand code (first args) locals ctx)]
            (case t
              :double (do (.invokestatic code math-cd "abs"
                                         (MethodTypeDesc/of D-cd (into-array ClassDesc [D-cd])))
                          :double)
              :long   (do (.invokestatic code math-cd "abs"
                                         (MethodTypeDesc/of J-cd (into-array ClassDesc [J-cd])))
                          :long)
              :int    (do (.invokestatic code math-cd "abs"
                                         (MethodTypeDesc/of I-cd (into-array ClassDesc [I-cd])))
                          :int)
              :float  (do (.invokestatic code math-cd "abs"
                                         (MethodTypeDesc/of F-cd (into-array ClassDesc [F-cd])))
                          :float)
              ;; ref → unbox to double, abs, result double
              (do (emit-unbox-double code)
                  (.invokestatic code math-cd "abs"
                                 (MethodTypeDesc/of D-cd (into-array ClassDesc [D-cd])))
                  :double)))

    ;; ---- zero? ----
    "zero?"
    (let [t (emit-form code (first args) locals ctx)
          zero-label (.newLabel code)
          end-label  (.newLabel code)]
      (case t
        :int    (do (.ifeq code zero-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code zero-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :long   (do (.ldc code (long 0)) (.lcmp code) (.ifeq code zero-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code zero-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :double (do (.ldc code 0.0) (.dcmpl code) (.ifeq code zero-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code zero-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :float  (do (.ldc code (float 0.0)) (.fcmpl code) (.ifeq code zero-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code zero-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        ;; ref → unbox and compare
        (do (emit-unbox-double code) (.ldc code 0.0) (.dcmpl code) (.ifeq code zero-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code zero-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)))

    ;; ---- pos? / neg? ----
    "pos?"
    (let [t (emit-form code (first args) locals ctx)
          true-label (.newLabel code)
          end-label  (.newLabel code)]
      (case t
        :int    (do (.ifgt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :long   (do (.ldc code (long 0)) (.lcmp code) (.ifgt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :float  (do (.ldc code (float 0.0)) (emit-floating-order code :float ">") (.ifgt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :double (do (.ldc code 0.0) (emit-floating-order code :double ">") (.ifgt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        (do (emit-unbox-double code) (.ldc code 0.0) (emit-floating-order code :double ">") (.ifgt code true-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code true-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)))

    "neg?"
    (let [t (emit-form code (first args) locals ctx)
          true-label (.newLabel code)
          end-label  (.newLabel code)]
      (case t
        :int    (do (.iflt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :long   (do (.ldc code (long 0)) (.lcmp code) (.iflt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :float  (do (.ldc code (float 0.0)) (emit-floating-order code :float "<") (.iflt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        :double (do (.ldc code 0.0) (emit-floating-order code :double "<") (.iflt code true-label)
                    (.ldc code (int 0)) (.goto_ code end-label)
                    (.labelBinding code true-label) (.ldc code (int 1))
                    (.labelBinding code end-label) :bool)
        (do (emit-unbox-double code) (.ldc code 0.0) (emit-floating-order code :double "<") (.iflt code true-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code true-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)))

    ;; ---- even? / odd? ----
    "even?"
    (let [t (emit-form code (first args) locals ctx)
          true-label (.newLabel code)
          end-label  (.newLabel code)]
      (if (= t :long)
        (do (.ldc code (long 1)) (.land code) (.l2i code)
            (.ifeq code true-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code true-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)
        (do (when (not= t :int) (emit-coerce code t :int))
            (.ldc code (int 1)) (.iand code)
            (.ifeq code true-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code true-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)))

    "odd?"
    (let [t (emit-form code (first args) locals ctx)
          true-label (.newLabel code)
          end-label  (.newLabel code)]
      (if (= t :long)
        (do (.ldc code (long 1)) (.land code) (.l2i code)
            (.ifne code true-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code true-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)
        (do (when (not= t :int) (emit-coerce code t :int))
            (.ldc code (int 1)) (.iand code)
            (.ifne code true-label)
            (.ldc code (int 0)) (.goto_ code end-label)
            (.labelBinding code true-label) (.ldc code (int 1))
            (.labelBinding code end-label) :bool)))

    ;; Not handled here
    nil))

(defn- retain-primitive-index-route!
  "Close one actually emitted primitive index node. Unrecognized routes stay
   open, so inactive ports alone cannot hide reads, writes or fallback calls."
  [ctx route type]
  (when (and (::index-proof ctx) (contains? #{:int :long} type))
    (swap! (::index-proof ctx)
           (fn [proof]
             (-> proof (update :open dissoc (::index-node ctx))
                 (update :routes conj {:route route :type type})))))
  type)

(defn- emit-arith-op
  "Emit ordinary arithmetic for the given type and op string. Plain long add/subtract/multiply
   preserve Clojure's checked semantics; explicit unchecked forms have separate emitters below."
  [code op type]
  (case type
    (:int :bool) (case op "+" (.iadd code) "-" (.isub code) "*" (.imul code) "/" (.idiv code))
    :long   (if (= op "/")
              (.ldiv code)
              (.invokestatic code math-cd
                             (case op "+" "addExact" "-" "subtractExact" "*" "multiplyExact")
                             (MethodTypeDesc/of J-cd (into-array ClassDesc [J-cd J-cd]))))
    :float  (case op "+" (.fadd code) "-" (.fsub code) "*" (.fmul code) "/" (.fdiv code))
    :double (case op "+" (.dadd code) "-" (.dsub code) "*" (.dmul code) "/" (.ddiv code))))

(defn- emit-arithmetic
  "Emit arithmetic from actual operand carriers, never logical result hints.
   Direct core arithmetic is a left fold, matching its nary-inline contract.
   Reference-carried Numbers retain generic arithmetic rather than rounding
   through double. Primitive operands retain the existing numerical recipe."
  [code op args locals ctx]
  (cond
    ;; These arities are not inlined by core. Preserve identity, Number
    ;; validation, invalid arities, and unary division's generic zero check.
    (or (empty? args) (and (= 1 (count args)) (not= op "-")))
    (do
      (emit-var-constant! code "clojure.core" op)
      (.invokevirtual code var-cd "getRawRoot" (MethodTypeDesc/of obj-cd no-cd))
      (.checkcast code ifn-cd)
      (emit-boxed-ifn-call code args locals ctx))

    ;; Unary negation is itself a source inline operation.
    (and (= op "-") (= 1 (count args)))
    (let [t (emit-operand code (first args) locals ctx)]
      (case t
        :diverge :diverge
        :void (throw (ex-info "Arithmetic operand has no retained value"
                              {:reason :void-arithmetic-operand :operator op}))
        :int (do (.ineg code) :int)
        :long   (do (.invokestatic code math-cd "negateExact"
                                  (MethodTypeDesc/of J-cd (into-array ClassDesc [J-cd]))) :long)
        :float  (do (.fneg code) :float)
        :double (do (.dneg code) :double)
        (:ref :bool) (do (when (= t :bool) (emit-box-to-ref code t))
                         (.invokestatic code (ClassDesc/of "clojure.lang.Numbers") (source-arithmetic/host-method op)
                                (MethodTypeDesc/of number-cd (into-array ClassDesc [obj-cd])))
                 :ref)))

    :else
    (let [t1 (emit-operand code (first args) locals ctx)]
      (loop [remaining (rest args) cur t1]
        (cond
          (diverge? cur) :diverge
          (= cur :void) (throw (ex-info "Arithmetic operand has no retained value"
                                       {:reason :void-arithmetic-operand :operator op}))
          (empty? remaining)
          cur

          :else
          (let [t2 (emit-operand code (first remaining) locals ctx)
                plan (when-not (contains? #{:diverge :void} t2)
                       (source-arithmetic/binary-plan op cur t2))]
            (cond
              (diverge? t2) :diverge
              (= t2 :void) (throw (ex-info "Arithmetic operand has no retained value"
                                          {:reason :void-arithmetic-operand :operator op}))
              (= :numbers (:kind plan))
              (let [[left right] (:input-carriers plan)
                    descriptor #(case % :long J-cd :double D-cd :ref obj-cd)
                    result (:result-carrier plan)
                    tmp @(:next-slot ctx)]
                (if (= t2 :bool) (emit-box-to-ref code t2)
                    (when (not= t2 right) (emit-coerce code t2 right)))
                (swap! (:next-slot ctx) + (if (two-slot? right) 2 1))
                (case right :long (.lstore code tmp) :double (.dstore code tmp) :ref (.astore code tmp))
                (if (= cur :bool) (emit-box-to-ref code cur)
                    (when (not= cur left) (emit-coerce code cur left)))
                (case right :long (.lload code tmp) :double (.dload code tmp) :ref (.aload code tmp))
                (.invokestatic code (ClassDesc/of "clojure.lang.Numbers")
                               (:method-name plan)
                               (MethodTypeDesc/of (if (= result :double) D-cd number-cd)
                                                  (into-array ClassDesc [(descriptor left) (descriptor right)])))
                (recur (rest remaining) result))

              :else
              (let [target (:result-carrier plan)]
                (when (not= t2 target)
                  (emit-coerce code t2 target))
                ;; Expose the left value for widening without reevaluation.
                (when (not= cur target)
                  (let [tmp @(:next-slot ctx)]
                    (case target
                      (:double :long) (do (swap! (:next-slot ctx) + 2)
                                          (if (= target :double) (.dstore code tmp) (.lstore code tmp)))
                      (do (swap! (:next-slot ctx) inc)
                          (if (= target :float) (.fstore code tmp) (.istore code tmp))))
                    (emit-coerce code cur target)
                    (case target
                      :double (.dload code tmp) :long (.lload code tmp)
                      :float (.fload code tmp) (:int :bool) (.iload code tmp))))
                (emit-arith-op code op target)
                (recur (rest remaining) target)))))))))

(declare emit-completed-value-spill! reload-completed-value!)

(defn- emit-comparison-branch!
  "One lowering for core predicates in value and branch positions. Choose
   the carrier from actual operands, including literals and nested calls.
   Preserve evaluation order and the predicate's original unordered sense."
  [code op args locals ctx label invert?]
  (let [ctx (dissoc ctx :void-context :object-result?)
        operand (if (= op "not=") emit-object-value emit-form)
        left (operand code (first args) locals ctx)
        right (if (diverge? left) left (operand code (second args) locals ctx))
        target (if (diverge? right) right (source-arithmetic/comparison-carrier left right))
        branch (if invert?
                 (case op "<" ">=" "<=" ">" ">" "<=" ">=" "<" "==" "not=" "not=" "==")
                 op)]
    (when-not (diverge? target)
      ;; Only the right operand needs spilling when converting the lower value.
      (when (not= left target)
        (let [saved (emit-completed-value-spill! code ctx (constantly right))]
          (emit-coerce code left target)
          (reload-completed-value! code saved)))
      (when (not= right target) (emit-coerce code right target))
      (case target
        :ref
        (let [unequal? (= op "not=")]
          ;; Core not= complements general equivalence, including nil and
          ;; collection values. Numeric == instead uses Numbers.equiv.
          (.invokestatic code (ClassDesc/of (if unequal? "clojure.lang.Util" "clojure.lang.Numbers"))
                         (source-arithmetic/host-method op)
                         (MethodTypeDesc/of Z-cd (into-array ClassDesc [obj-cd obj-cd])))
          (if (= unequal? invert?) (.ifne code label) (.ifeq code label)))
        :int
        (case branch
          "<" (.if_icmplt code label) "<=" (.if_icmple code label)
          ">" (.if_icmpgt code label) ">=" (.if_icmpge code label)
          "==" (.if_icmpeq code label) "not=" (.if_icmpne code label))
        (:long :float :double)
        (do
          (if (= target :long) (.lcmp code) (emit-floating-order code target op))
          (case branch
            "<" (.iflt code label) "<=" (.ifle code label)
            ">" (.ifgt code label) ">=" (.ifge code label)
            "==" (.ifeq code label) "not=" (.ifne code label)))))))

(defn- emit-division
  "rem and quot with clojure.core's results at the common carrier of both
   operands. Two Floats stay Float."
  [code op args locals ctx]
  (when-not (= 2 (count args))
    (throw (ex-info (str op " requires exactly 2 args, got " (count args))
                    {:op op :arg-count (count args)})))
  (let [ctx (dissoc ctx :void-context :object-result?)
        left (emit-operand code (first args) locals ctx)
        right (if (diverge? left) left (emit-operand code (second args) locals ctx))
        carrier (if (diverge? right) right (source-arithmetic/comparison-carrier left right))
        ;; Clojure computes the floating forms in double.
        input (if (= carrier :float) :double carrier)
        numbers (fn [result cd]
                  (.invokestatic code (ClassDesc/of "clojure.lang.Numbers")
                                 (source-arithmetic/host-method op)
                                 (MethodTypeDesc/of result (into-array ClassDesc [cd cd]))))]
    (when-not (diverge? carrier)
      (when (not= left input)
        (let [saved (emit-completed-value-spill! code ctx (constantly right))]
          (emit-coerce code left input)
          (reload-completed-value! code saved)))
      (when (not= right input) (emit-coerce code right input))
      (case carrier
        :int (if (= op "rem") (.irem code) (.idiv code))
        :long (if (= op "rem") (.lrem code) (.ldiv code))
        :ref (numbers number-cd obj-cd)
        (:float :double) (do (numbers D-cd D-cd)
                             (when (= carrier :float) (emit-coerce code :double :float)))))
    carrier))

(defn- emit-comparison [code op args locals ctx]
  (when-not (= 2 (count args))
    (throw (ex-info "Binary comparison required" {:op op :arg-count (count args)})))
  (let [end-label (.newLabel code)
        true-label (.newLabel code)]
    (emit-comparison-branch! code op args locals ctx true-label false)
    ;; Produce primitive int 0/1 (:bool), NOT a boxed Boolean — matching the
    ;; type-predicate emitters above and Clojure's own intrinsic comparison
    ;; codegen. Consumers branch on :bool directly (if/when/loop → ifeq, 0=false)
    ;; or box at an Object boundary via emit-coerce [:bool :ref] (Boolean.valueOf,
    ;; 0→Boolean.FALSE preserves truthiness). Eager Boolean.TRUE/FALSE boxing made
    ;; every comparison impl a 22-byte box→unbox round-trip C2 won't inline.
    (.ldc code (int 0))
    (.goto_ code end-label)
    (.labelBinding code true-label)
    (.ldc code (int 1))
    (.labelBinding code end-label)
    :bool))

(defn- emit-minmax
  "Emit min/max bytecode. Variadic: (min a b c) → Math.min(Math.min(a, b), c).
   Selects Math.min/max overload based on first arg's actual emitted type:
   int → int, long → long, float → float, else → double."
  [code op args locals ctx]
  (let [t1 (emit-operand code (first args) locals ctx)
        target (case t1 (:int :bool) :int :long :long :float :float :double)
        ret-cd (case target (:int :bool) I-cd :long (ClassDesc/ofDescriptor "J")
                     :float (ClassDesc/ofDescriptor "F") D-cd)
        mm-mt (MethodTypeDesc/of ret-cd (into-array ClassDesc [ret-cd ret-cd]))]
    (when (not= t1 target) (emit-coerce code t1 target))
    (doseq [arg (rest args)]
      (let [t (emit-form code arg locals ctx)]
        (when (not= t target) (emit-coerce code t target)))
      (.invokestatic code math-cd op mm-mt))
    target))

(declare emit-boxed-ifn-call)

(defn- emit-retained-array-checkcast
  [code tag stack-type verified? ctx]
  (when (and (= stack-type :ref) (not verified?))
    (.checkcast code (:class-desc (carrier/deftm-info tag (:source-ns ctx))))))

(defn- emit-untyped-array-call
  "Use Clojure's existing runtime array dispatch when no array storage type is retained.
   Unknown reference storage is not evidence of Object[]. Evaluate operands once in source
   order through the shared boxed-call emitter; known array types never enter this path."
  [code operation args locals ctx]
  (emit-var-constant! code "clojure.core" operation)
  (.invokevirtual code var-cd "getRawRoot" (MethodTypeDesc/of obj-cd no-cd))
  (.checkcast code ifn-cd)
  (emit-boxed-ifn-call code args locals ctx))

(defn- emit-checked-integral
  "Complete a source conversion on the stack. Array indices use the same
   check as explicit int, including when outlined for the reverse pass."
  [code input result]
  (cond
    (= input result) nil
    (= [input result] [:int :long]) (.i2l code)
    ;; Keep the existing checked primitive Long narrowing, including
    ;; its ArithmeticException behavior, distinct from unchecked-int.
    (= [input result] [:long :int])
    (.invokestatic code math-cd "toIntExact"
                   (MethodTypeDesc/of I-cd (into-array ClassDesc [J-cd])))
    :else
    (let [descriptor (case input
                       :float F-cd :double D-cd :ref obj-cd
                       ;; Boolean's int-shaped stack slot is not a number.
                       :bool (do (emit-box-to-ref code input) obj-cd)
                       ;; A void operand completes its effects, then yields nil.
                       :void (do (.aconst_null code) obj-cd))]
      (.invokestatic code rt-cd (str (name result) "Cast")
                     (MethodTypeDesc/of (if (= :int result) I-cd J-cd)
                                        (into-array ClassDesc [descriptor])))))
  result)

(defn- retain-array-read! [ctx array index index-type result-type locals proof]
  (when-let [token (::call-occurrence ctx)]
    (when me/*emission-inputs*
      (let [record {:status :known :expression (::call-expression ctx)
                    :array array :array-local (get locals array)
                    :result-type result-type
                    :input (assoc (physical-operand-input index locals ctx)
                                  :type index-type :completion :checked-int)
                    :primitive-index? (and (contains? #{:int :long} index-type) (empty? (:open proof)))
                    :index-routes (:routes proof)
                    :element-type (:element-type ctx)}]
        (retain-call-observation! ctx :array-read-contexts record nil)))))

(defn ^:no-doc retained-array-read
  "Actual original array read and its evaluated index carrier/context.
   This observation grants no activity, purity or source-projection permission."
  [emission original]
  (retained-call-observation emission original :array-read-contexts))

(defn- retain-zero-array-allocation! [ctx array-class count-source count-type locals proof]
  (when me/*emission-inputs*
    (retain-call-observation!
       ctx :array-allocation-contexts
       {:status :known :array-class array-class :fresh? true :initialization :jvm-zero
        :element-type (:element-type ctx)
        :primitive-count? (and (contains? #{:int :long} count-type) (empty? (:open proof)))
        :count-routes (:routes proof)
        :count (assoc (physical-operand-input count-source locals ctx)
                      :input-type count-type :completed-type :int
                      :completion :checked-int)} nil)))

(defn ^:no-doc retained-zero-array-allocation
  "Actual fresh, zero-filled newarray operation, with its original count input.
   This grants no count purity, replay, alias-escape or AD activity permission.
   Filled/literal allocations and copied source occurrences have no observation."
  [emission original]
  (retained-call-observation emission original :array-allocation-contexts))

(defn- emit-aget-intrinsic
  "Emit bytecode for aget (array read). Handles typed array checkcast and
   dispatches to the correct JVM *aload instruction based on arr-tag."
  [code args locals ctx]
  (if-not (and (= 2 (count args)) (carrier/array-read-stack-type (first args) locals))
    (emit-untyped-array-call code "aget" args locals ctx)
    (let [[arr idx] args
        arr-tag (or (:tag (meta arr))
                    (:raster.type/tag (meta arr))
                    (when (symbol? arr) (:hint (get locals arr))))
        ;; Skip checkcast when the local's type is verified by the
        ;; JVM method descriptor (typed param, not Object)
        arr-verified? (when (symbol? arr) (:verified (get locals arr)))
        arr-type (emit-form code arr locals ctx)]
    ;; Checkcast array to correct type when on stack as Object ref.
    ;; Skip when the type is already verified by the method descriptor.
    (emit-retained-array-checkcast code arr-tag arr-type arr-verified? ctx)
    (let [proof (atom {:open {} :routes []})
          t (emit-form code idx locals (assoc ctx ::index-proof proof))]
      (retain-array-read! ctx arr idx t (carrier/array-read-stack-type arr locals) locals @proof)
      (emit-checked-integral code t :int))
    (case (carrier/array-read-stack-type arr locals)
      :double (do (.daload code) :double)
      :float  (do (.faload code) :float)
      :long   (do (.laload code) :long)
      :int    (do (case arr-tag bytes (.baload code) shorts (.saload code) (.iaload code)) :int)
      :ref    (do (.aaload code) :ref)))))

(defn- emit-aset-completed-spills
  "Spill only this store's completed operands, at their original evaluation
   positions. The value loop then carries none of aset's operands on its stack;
   an incoming parent's stack is deliberately not rewritten or claimed empty."
  [code [arr idx value] locals ctx arr-tag arr-verified?]
  (let [operand-ctx (dissoc ctx :void-context)
        array (emit-completed-value-spill!
               code ctx
               (fn []
                 (let [t (emit-form code arr locals operand-ctx)]
                   (emit-retained-array-checkcast code arr-tag t arr-verified? ctx)
                   t)))
        index (when-not (diverge? (:type array))
                (emit-completed-value-spill!
                 code ctx
                 (fn []
                   (let [t (emit-form code idx locals operand-ctx)]
                     (if (diverge? t) t
                       (emit-checked-integral code t :int))))))
        target (case arr-tag doubles :double floats :float longs :long
                     (ints bytes shorts) :int :ref)
        completed (when (and index (not (diverge? (:type index))))
                    (emit-completed-value-spill!
                     code ctx
                     (fn []
                       (if (= target :ref)
                         (emit-object-value code value locals operand-ctx)
                         (let [t (emit-form code value locals operand-ctx)]
                           (if (diverge? t) t
                             (if (= t target) t (emit-coerce code t target))))))))]
    (if (some #(diverge? (:type %)) [array index completed])
      :diverge
      (do
        ;; Null, bounds and reference-store checks belong to the existing store,
        ;; after the value and its element completion, never to an earlier spill.
        (reload-completed-value! code array)
        (reload-completed-value! code index)
        (reload-completed-value! code completed)
        (case arr-tag
          doubles (.dastore code) floats (.fastore code) longs (.lastore code)
          ints (.iastore code) bytes (.bastore code) shorts (.sastore code)
          (.aastore code))
        (if (:void-context ctx)
          :void
          (do (reload-completed-value! code completed) (:type completed)))))))

(defn- emit-aset-intrinsic
  "Emit bytecode for aset (array write). Handles typed array checkcast,
   void-context optimization (plain store vs temp-local for return value),
   and dispatches to the correct JVM *astore instruction based on arr-tag."
  [code args locals ctx]
  (if-not (and (= 3 (count args)) (carrier/array-read-stack-type (first args) locals))
    (emit-untyped-array-call code "aset" args locals ctx)
    (let [[arr idx val] args
        arr-tag (or (:tag (meta arr))
                    (:raster.type/tag (meta arr))
                    (when (symbol? arr) (:hint (get locals arr))))
        arr-verified? (when (symbol? arr) (:verified (get locals arr)))]
    (if (same-frame-loop? val)
      (emit-aset-completed-spills code args locals ctx arr-tag arr-verified?)
      (let [arr-type (emit-form code arr locals ctx)]
    ;; Known storage only; unknown references use runtime dispatch above.
    (emit-retained-array-checkcast code arr-tag arr-type arr-verified? ctx)
    (emit-checked-integral code (emit-form code idx locals (dissoc ctx :void-context)) :int)
    ;; In void context (non-last statement), emit plain store (1 instr).
    ;; In value context (result used), use temp local to preserve
    ;; the value across the store (Clojure semantics: aset returns val).
    (let [void? (:void-context ctx)]
      (case arr-tag
        doubles (let [t (emit-input code val locals ctx Double/TYPE)]
                  (when (not= t :double) (emit-coerce code t :double))
                  (if void?
                    (do (.dastore code) :void)
                    (let [tmp @(:next-slot ctx)]
                      (swap! (:next-slot ctx) + 2)
                      (.dstore code tmp) (.dload code tmp)
                      (.dastore code) (.dload code tmp) :double)))
        floats  (let [t (emit-input code val locals ctx Float/TYPE)]
                  (when (not= t :float) (emit-coerce code t :float))
                  (if void?
                    (do (.fastore code) :void)
                    (let [tmp @(:next-slot ctx)]
                      (swap! (:next-slot ctx) inc)
                      (.fstore code tmp) (.fload code tmp)
                      (.fastore code) (.fload code tmp) :float)))
        longs   (let [t (emit-form code val locals ctx)]
                  (when (not= t :long) (emit-coerce code t :long))
                  (if void?
                    (do (.lastore code) :void)
                    (let [tmp @(:next-slot ctx)]
                      (swap! (:next-slot ctx) + 2)
                      (.lstore code tmp) (.lload code tmp)
                      (.lastore code) (.lload code tmp) :long)))
        ints    (let [t (emit-form code val locals ctx)]
                  (when (not= t :int) (emit-coerce code t :int))
                  (if void?
                    (do (.iastore code) :void)
                    (let [tmp @(:next-slot ctx)]
                      (swap! (:next-slot ctx) inc)
                      (.istore code tmp) (.iload code tmp)
                      (.iastore code) (.iload code tmp) :int)))
        bytes  (let [t (emit-form code val locals ctx)]
                 (when (not= t :int) (emit-coerce code t :int))
                 (if void?
                   (do (.bastore code) :void)
                   (let [tmp @(:next-slot ctx)]
                     (swap! (:next-slot ctx) inc)
                     (.istore code tmp) (.iload code tmp)
                     (.bastore code) (.iload code tmp) :int)))
        shorts (let [t (emit-form code val locals ctx)]
                 (when (not= t :int) (emit-coerce code t :int))
                 (if void?
                   (do (.sastore code) :void)
                   (let [tmp @(:next-slot ctx)]
                     (swap! (:next-slot ctx) inc)
                     (.istore code tmp) (.iload code tmp)
                     (.sastore code) (.iload code tmp) :int)))
        (do (emit-object-value code val locals ctx)
              (if void?
                (do (.aastore code) :void)
                ;; dup_x2: [arr, idx, val] → [val, arr, idx, val]
                ;; aastore pops [arr, idx, val], leaving [val] as result
                (do (.dup_x2 code) (.aastore code) :ref))))))))))

(defn- emit-alength-intrinsic
  "Emit bytecode for alength. Uses arraylength when the array type is known,
   falls back to Array.getLength for untyped references."
  [code args locals ctx]
  (let [arg (first args)
        arg-tag (or (:tag (meta arg))
                    (when (symbol? arg) (:hint (get locals arg))))
        t (emit-form code arg locals ctx)]
    (if (and (= t :ref) arg-tag)
      ;; Known array type from hint — checkcast then arraylength
      (let [arr-cls (cond (= arg-tag 'objects) (Class/forName "[Ljava.lang.Object;")
                          (= arg-tag 'doubles) (Class/forName "[D")
                          (= arg-tag 'floats) (Class/forName "[F")
                          :else nil)]
        (if arr-cls
          (do (.checkcast code (class-desc-of arr-cls))
              (.arraylength code) :int)
          ;; Unknown hint, use Array.getLength
          (do (.invokestatic code
                             (ClassDesc/ofDescriptor "Ljava/lang/reflect/Array;")
                             "getLength"
                             (MethodTypeDesc/of I-cd (into-array ClassDesc [obj-cd])))
              :int)))
      (if (= t :ref)
        ;; No hint at all, use Array.getLength for safety
        (do (.invokestatic code
                           (ClassDesc/ofDescriptor "Ljava/lang/reflect/Array;")
                           "getLength"
                           (MethodTypeDesc/of I-cd (into-array ClassDesc [obj-cd])))
            :int)
        ;; Already a typed array on the stack
        (do (.arraylength code) :int)))))

(defn- emit-source-integral-cast
  "Record checked source casts in the index computation proof."
  [code head-name args locals ctx]
  (when (= 1 (count args))
    (let [input (emit-form code (first args) locals ctx)
          result (if (= "int" head-name) :int :long)]
      (if (= :diverge input)
        :diverge
        (do
          (emit-checked-integral code input result)
          (when (contains? #{:int :long} input)
            (retain-primitive-index-route! ctx :integer-cast result))
          result)))))

(def ^:private array-constructors
  "The element class of each, and the function of Clojure's runtime behind it."
  {"object-array" [Object rt-cd "object_array"]
   "double-array" [Double/TYPE numbers-cd "double_array"] "float-array" [Float/TYPE numbers-cd "float_array"]
   "long-array" [Long/TYPE numbers-cd "long_array"] "int-array" [Integer/TYPE numbers-cd "int_array"]
   "byte-array" [Byte/TYPE numbers-cd "byte_array"] "short-array" [Short/TYPE numbers-cd "short_array"]
   "char-array" [Character/TYPE numbers-cd "char_array"] "boolean-array" [Boolean/TYPE numbers-cd "boolean_array"]})

(defn- emit-array-constructor
  "`(double-array n)`, `(double-array [x y])`, `(double-array xs)` or
  `(double-array n init)`. An object may be a size or a sequence. A `long` size
  is converted with a check, so the length is the number that is given."
  [code head-name [arg init :as args] locals ctx]
  (let [[^Class element owner method] (array-constructors head-name)
        array-cd (.arrayType (class-desc-of element))
        carrier (class-type->stack element)
        new-array (fn []
                    (if (.isPrimitive element)
                      (.newarray code (java.lang.classfile.TypeKind/from (class-desc-of element)))
                      (.anewarray code (class-desc-of element))))
        as-size (fn [t] (emit-checked-integral code t :int))
        runtime-call (fn [& operands]
                       (.invokestatic code owner method (MethodTypeDesc/of array-cd (into-array ClassDesc operands))))]
    (cond (next args)
          (do (as-size (emit-form code arg locals ctx))
              (emit-object-value code init locals ctx)
              (runtime-call I-cd obj-cd))
          (and (vector? arg) (contains? #{Object Double/TYPE Float/TYPE Long/TYPE Integer/TYPE} element))
          (do (.ldc code (int (count arg)))
              (new-array)
              (doseq [[i x] (map-indexed vector arg)]
                (.dup code)
                (.ldc code (int i))
                (case carrier
                  :ref (do (emit-object-value code x locals ctx) (.aastore code))
                  (let [t (emit-input code x locals ctx element)]
                    (when (not= t carrier) (emit-coerce code t carrier))
                    (case carrier :double (.dastore code) :float (.fastore code) :long (.lastore code) :int (.iastore code))))))
          :else
          (let [proof (atom {:open {} :routes []})
                t (emit-form code arg locals (assoc ctx ::index-proof proof))]
            (if (= :ref t)
              (runtime-call obj-cd)
              (do (as-size t)
                  (when (contains? #{Double/TYPE Float/TYPE} element)
                    (retain-zero-array-allocation! ctx (class (make-array element 0)) arg t locals @proof))
                  (new-array)))))
    :ref))

(defn- emit-core-intrinsic
  "Emit bytecode for clojure.core intrinsic functions."
  [code head-name args locals ctx]
  (case head-name
    ;; Array ops
    "aget"    (emit-aget-intrinsic code args locals ctx)
    "aset"    (emit-aset-intrinsic code args locals ctx)
    "alength" (emit-coerce code (emit-alength-intrinsic code args locals ctx) :long)
    ;; nth — RT.nth(coll, idx) for vector/seq access
    "nth"          (let [[coll idx] args
                         t-coll (emit-form code coll locals ctx)]
                     (when (= t-coll :ref)
                       (let [t-idx (emit-form code idx locals ctx)]
                         (when (not= t-idx :int) (emit-coerce code t-idx :int))
                         (.invokestatic code rt-cd "nth"
                                        (MethodTypeDesc/of obj-cd (into-array ClassDesc [obj-cd I-cd])))
                         :ref)))
    ;; get — RT.get(map, key) or RT.get(map, key, default)
    "get"          (if (= 3 (count args))
                     (let [[map-form key-form default-form] args]
                       (emit-boxed code map-form locals ctx)
                       (emit-boxed code key-form locals ctx)
                       (emit-boxed code default-form locals ctx)
                       (.invokestatic code rt-cd "get"
                                      (MethodTypeDesc/of obj-cd (into-array ClassDesc [obj-cd obj-cd obj-cd])))
                       :ref)
                     (let [[map-form key-form] args]
                       (emit-boxed code map-form locals ctx)
                       (emit-boxed code key-form locals ctx)
                       (.invokestatic code rt-cd "get"
                                      (MethodTypeDesc/of obj-cd (into-array ClassDesc [obj-cd obj-cd])))
                       :ref))
    ;; aclone — direct array clone
    "aclone"       (let [arg (first args)
                         arg-tag (or (:tag (meta arg))
                                     (when (symbol? arg) (:hint (get locals arg))))
                         t (emit-form code arg locals ctx)]
                     (let [arr-cd (case arg-tag
                                    doubles dblarr-cd
                                    floats  fltarr-cd
                                    longs   lngarr-cd
                                    ints    intarr-cd
                                    nil)]
                       (if arr-cd
                         (do (when (= t :ref) (.checkcast code arr-cd))
                             (.invokevirtual code arr-cd "clone" (MethodTypeDesc/of obj-cd no-cd))
                             (.checkcast code arr-cd)
                             :ref)
                         (do (.invokevirtual code obj-cd "clone" (MethodTypeDesc/of obj-cd no-cd))
                             :ref))))
    ("object-array" "double-array" "float-array" "long-array" "int-array"
     "byte-array" "short-array" "char-array" "boolean-array")
    (emit-array-constructor code head-name args locals ctx)
    ;; Casts
    "double" (let [t (emit-form code (first args) locals ctx)]
               (retain-floating-conversion! ctx (first args) t Double/TYPE locals)
               (if (= t :double) t (do (emit-coerce code t :double) :double)))
    "float"  (let [t (emit-form code (first args) locals ctx)]
               (retain-floating-conversion! ctx (first args) t Float/TYPE locals)
               (if (= t :float) t (do (emit-coerce code t :float) :float)))
    ("int" "long") (emit-source-integral-cast code head-name args locals ctx)
    ;; Wraps, as the function does: an index calculated in 64 bits needs no call and no check.
    "unchecked-int" (let [t (emit-form code (first args) locals ctx)]
                      (case t
                        :int nil
                        :long (.l2i code)
                        (let [descriptor (case t :float F-cd :double D-cd (do (when (primitive? t) (emit-box-to-ref code t)) obj-cd))]
                          (.invokestatic code rt-cd "uncheckedIntCast" (MethodTypeDesc/of I-cd (into-array ClassDesc [descriptor])))))
                      :int)
    ;; Arithmetic — dispatched to emit-arithmetic helper
    ("+" "-" "*" "/") (retain-primitive-index-route! ctx :primitive-arithmetic
                                                       (emit-arithmetic code head-name args locals ctx))
    ;; Inc/dec (polymorphic, including unchecked variants)
    ;; NOTE: IINC optimization is NOT safe here because (unchecked-inc-int i)
    ;; may appear in a multi-arg recur where other args reference i.
    ;; IINC modifies i in-place before other args are emitted.
    ;; IINC should only be used in the recur handler for single-arg cases.
    ("inc" "dec" "unchecked-inc" "unchecked-dec" "unchecked-inc-int" "unchecked-dec-int")
    (let [t    (emit-operand code (first args) locals ctx)
          inc? (contains? #{"inc" "unchecked-inc" "unchecked-inc-int"} head-name)
          long-step! (fn []
                       (.ldc code (long 1))
                       (if (contains? #{"inc" "dec"} head-name)
                         (emit-arith-op code (if inc? "+" "-") :long)
                         (if inc? (.ladd code) (.lsub code)))
                       :long)]
      (case t
        (:int :bool) (if (contains? #{"unchecked-inc-int" "unchecked-dec-int"} head-name)
                       (do (.ldc code (int 1)) (if inc? (.iadd code) (.isub code)) :int)
                       (do (.i2l code) (long-step!)))
        :long   (long-step!)
        :double (do (.ldc code 1.0)      (if inc? (.dadd code) (.dsub code)) :double)
        :float  (do (.ldc code (float 1.0)) (if inc? (.fadd code) (.fsub code)) :float)
        :ref    (do (emit-coerce code :ref :long) (long-step!))))
    ;; Comparisons → int 0/1 — dispatched to emit-comparison helper
    ("<" "<=" ">" ">=" "==" "not=") (emit-comparison code head-name args locals ctx)
    ;; min/max — dispatched to emit-minmax helper
    ("min" "max") (emit-minmax code head-name args locals ctx)
    ;; str — StringBuilder chain
    "str" (let [sb-cd (ClassDesc/ofDescriptor "Ljava/lang/StringBuilder;")
                str-cd (ClassDesc/ofDescriptor "Ljava/lang/String;")]
            (.new_ code sb-cd)
            (.dup code)
            (.invokespecial code sb-cd "<init>" (MethodTypeDesc/of V-cd no-cd))
            (doseq [a args]
              (emit-boxed code a locals ctx)
              ;; The string of nil is empty.
              (let [present (.newLabel code)]
                (.dup code)
                (.ifnonnull code present)
                (.pop code)
                (.ldc code "")
                (.labelBinding code present))
              (.invokevirtual code sb-cd "append"
                              (MethodTypeDesc/of sb-cd (into-array ClassDesc [obj-cd]))))
            (.invokevirtual code sb-cd "toString" (MethodTypeDesc/of str-cd no-cd))
            :ref)
    ;; count — for strings (.length), for collections RT.count
    "count" (let [arg (first args)
                  t (emit-form code arg locals ctx)]
              (if (and (= t :ref)
                       (or (string? arg)
                           (let [tag (or (:tag (meta arg))
                                         (when (symbol? arg) (:hint (get locals arg))))]
                             (= tag 'String))))
                ;; Known string → .length()
                (do (.checkcast code (ClassDesc/ofDescriptor "Ljava/lang/String;"))
                    (.invokevirtual code (ClassDesc/ofDescriptor "Ljava/lang/String;")
                                    "length" (MethodTypeDesc/of I-cd no-cd))
                    (emit-coerce code :int :long))
                ;; Generic → RT.count
                (do (when (primitive? t) (emit-box-to-ref code t))
                    (.invokestatic code rt-cd "count"
                                   (MethodTypeDesc/of I-cd (into-array ClassDesc [obj-cd])))
                    (emit-coerce code :int :long))))
    ;; ---- Unchecked integer ops ----
    ("unchecked-add-int" "unchecked-subtract-int" "unchecked-multiply-int"
                         "unchecked-divide-int" "unchecked-negate-int")
    (case head-name
      "unchecked-negate-int"
      (let [t (emit-form code (first args) locals ctx)]
        (when (not= t :int) (emit-coerce code t :int))
        (.ineg code) :int)
      ;; binary ops
      (let [t1 (emit-form code (first args) locals ctx)]
        (when (not= t1 :int) (emit-coerce code t1 :int))
        (let [t2 (emit-form code (second args) locals ctx)]
          (when (not= t2 :int) (emit-coerce code t2 :int)))
        (case head-name
          "unchecked-add-int"      (do (.iadd code) :int)
          "unchecked-subtract-int" (do (.isub code) :int)
          "unchecked-multiply-int" (do (.imul code) :int)
          "unchecked-divide-int"   (do (.idiv code) :int))))

    ("unchecked-add" "unchecked-subtract" "unchecked-multiply" "unchecked-negate")
    (case head-name
      "unchecked-negate"
      (let [t (emit-form code (first args) locals ctx)]
        (when (not= t :long) (emit-coerce code t :long))
        (.lneg code) :long)
      (let [t1 (emit-form code (first args) locals ctx)]
        (when (not= t1 :long) (emit-coerce code t1 :long))
        (let [t2 (emit-form code (second args) locals ctx)]
          (when (not= t2 :long) (emit-coerce code t2 :long)))
        (case head-name
          "unchecked-add"      (do (.ladd code) :long)
          "unchecked-subtract" (do (.lsub code) :long)
          "unchecked-multiply" (do (.lmul code) :long))))

    ;; ---- Bitwise operations ----
    ("bit-and" "bit-or" "bit-xor" "bit-not"
     "bit-shift-left" "bit-shift-right" "unsigned-bit-shift-right")
    (let [arity (if (= "bit-not" head-name) 1 2)]
      ;; Clojure inlines variadic and/or/xor as a left-associated expression:
      ;; a failing inner call runs before later operands. Do not replace that
      ;; with an eager variadic IFn call or silently truncate the operand list.
      (if (and (contains? #{"bit-and" "bit-or" "bit-xor"} head-name)
               (< 2 (count args)))
        (emit-form code (reduce (fn [left right]
                                 (list (symbol "clojure.core" head-name) left right)) args) locals ctx)
        ;; Invalid arities fall through to the core Var without emitting inputs.
        (when (= arity (count args))
          (let [method-name (case head-name
                              "bit-and" "and" "bit-or" "or" "bit-xor" "xor" "bit-not" "not"
                              "bit-shift-left" "shiftLeft" "bit-shift-right" "shiftRight"
                              "unsigned-bit-shift-right" "unsignedShiftRight")
                inputs (mapv (fn [argument]
                               (let [t (emit-form code argument locals
                                                  (assoc ctx :preserve-source-call-results? true))]
                                 (case t
                                   :long J-cd
                                   :int (do (emit-coerce code :int :long) J-cd)
                                   ;; Preserve Object input validation and its timing.
                                   ;; Number.longValue would accept floating inputs and
                                   ;; could throw before later argument effects execute.
                                   (do (when (not= t :ref) (emit-box-to-ref code t)) obj-cd)))) args)]
            (.invokestatic code (ClassDesc/of "clojure.lang.Numbers") method-name
                           (MethodTypeDesc/of J-cd (into-array ClassDesc inputs)))
            :long))))

    ;; ---- rem / quot ----
    ("rem" "quot") (emit-division code head-name args locals ctx)

    ;; Delegate remaining intrinsics to sub-function
    (emit-predicate-intrinsic code head-name args locals ctx)))

;; ================================================================
;; emit-fn-call — function/method call dispatch
;; ================================================================

(defn- is-clojure-core? [head ctx]
  (and (symbol? head)
       (let [src-ns (or (:source-ns ctx) *ns*)]
         (or (= (namespace head) "clojure.core")
             (and (nil? (namespace head))
                  (when-let [v (ns-resolve src-ns head)]
                    (when (var? v)
                      ;; Both positive and negative lookup results choose an
                      ;; emission route. Preserve the original alias edge, not
                      ;; a new observation made by a later body analysis.
                      (me/observe-definition-input! v src-ns head)
                      ;; The enclosing emitter validates ALL observations at
                      ;; publication, after lazy child materialization. An
                      ;; unrelated whole-owner assertion here would interrupt
                      ;; that existing retry boundary.
                      (and (identical? (the-ns 'clojure.core) (.ns ^clojure.lang.Var v))
                           (= head (.sym ^clojure.lang.Var v))))))))))

(defn- emit-static-call!
  "Generated helpers and reflected methods carry a complete physical
   signature. Never infer the stack type again from the descriptor."
  [code {:keys [owner method-name method-type param-infos return-stack-type]} args locals ctx]
  (when-not (= (count args) (count param-infos))
    (throw (ex-info "Wrong number of JVM static call operands"
                    {:reason :jvm-static-arity :method method-name
                     :expected (count param-infos) :actual (count args)})))
  (doseq [[arg {:keys [class-desc stack-type]}] (map vector args param-infos)]
    (let [t (if (= class-desc obj-cd)
              (emit-object-value code arg locals ctx)
              (emit-form code arg locals ctx))]
      (cond
        (not= t stack-type) (emit-coerce code t stack-type)
        (and (= t :ref) (not= class-desc obj-cd)) (.checkcast code class-desc))))
  (.invokestatic code owner method-name method-type)
  return-stack-type)

(defn- emit-argument-value
  "Honor the resolved JVM input carrier, not a logical scalar result hint."
  [code expression ^Class carrier locals ctx]
  (if (= Object carrier)
    (emit-object-value code expression locals ctx)
    (emit-input code expression locals ctx carrier)))

;; ================================================================
;; Host members
;; ================================================================

(defn- slot-class
  "The class of the primitive in a slot of `stack-type` that `expression` leaves."
  ^Class [stack-type expression locals]
  (case stack-type
    :double Double/TYPE :float Float/TYPE :long Long/TYPE :bool Boolean/TYPE
    :int (narrow-class expression locals)
    nil))

(defn- emit-boxed
  "The value of a form as an object of its own class."
  [code form locals ctx]
  (let [t (emit-form code form locals ctx)]
    (if (primitive? t) (emit-exact-box code (class-desc-of (slot-class t form locals))) t)))

(defn- operand-kind
  "What is known of an operand or a receiver: a kind of `literal-rule`."
  [form locals ctx]
  (let [{:keys [type hint reference-class]} (when (symbol? form) (get locals form))
        tag (when (or (symbol? form) (seq? form))
              (or (:raster.type/tag (meta form)) (:tag (meta form)) hint))
        carrier (slot-class (or type (when (seq? form) (infer-arg-stack-type form locals))) form locals)]
    (cond (rule/collection-kind form) (rule/collection-kind form)
          (or (number? form) (string? form) (boolean? form) (char? form) (keyword? form)) (rule/value-kind form)
          carrier (rule/instance-kind carrier)
          tag (or (some-> (resolved-class tag ctx) rule/class-kind) (rule/tag-kind tag))
          reference-class (rule/class-kind reference-class)
          (and (symbol? form) (namespace form) (not type))
          (let [r (try (ns-resolve (or (:source-ns ctx) *ns*) form) (catch Exception _ nil))]
            (or (when (var? r) (some-> (:tag (meta r)) (resolved-class ctx) rule/class-kind))
                (some-> (resolved-class (namespace form) ctx) (rule/class-field (name form)))
                {:unknown :undeclared}))
          :else {:unknown :undeclared})))

(defn- adapted?
  "Whether a parameter of class c may get an object of the interface c for a
  function, which `Reflector` makes, from an operand of `kind`, a delay."
  [^Class c kind]
  (and (.isInterface c) (.isAnnotationPresent c java.lang.FunctionalInterface)
       (not (.isAssignableFrom c clojure.lang.AFunction))
       (not (some->> @kind :tag rule/tag-class (.isAssignableFrom c)))))

(defn- selected-executable
  "The one of `signatures` that the call selects (`rule/signature-decision`),
  nil where the JVM has to select it when the call runs. The checker has marked
  its calls with it; one that a pass has made is decided here."
  ^java.lang.reflect.Executable [signatures args locals ctx]
  (let [marked (:raster.host/parameters (meta (::call-expression ctx)))
        classes #(.getParameterTypes ^java.lang.reflect.Executable (:definition %))
        kinds (delay (mapv #(operand-kind % locals ctx) args))
        selected (cond (not (next signatures)) (first signatures)
                       marked (first (filter (fn [s] (= marked (mapv #(symbol (.getName ^Class %)) (classes s)))) signatures))
                       :else (rule/signature-decision signatures @kinds))]
    (when (and (:definition selected) (not (some true? (map-indexed (fn [i c] (adapted? c (delay (nth @kinds i)))) (classes selected)))))
      (:definition selected))))

(defn- emit-primitive-operand
  "The value on the stack, a primitive of class `from` or an object where that
  is nil, as a primitive parameter of class c takes it from Clojure's compiler.
  A conversion that would lose the number throws."
  [code ^Class from ^Class c]
  (let [stack #(class-type->stack %)
        integer? #{Byte/TYPE Short/TYPE Integer/TYPE Long/TYPE}
        unboxed (fn [box method] (.checkcast code box)
                  (.invokevirtual code box method (MethodTypeDesc/of (class-desc-of c) no-cd)))]
    (cond (= from c) nil
          (= [from c] [Long/TYPE Integer/TYPE]) (emit-checked-integral code :long :int)
          (or (and (integer? from) (= Long/TYPE c))
              (and (#{Byte/TYPE Short/TYPE} from) (= Integer/TYPE c))
              (and (or (integer? from) (= Float/TYPE from)) (= Double/TYPE c))
              (= [from c] [Double/TYPE Float/TYPE]))
          (when (not= (stack from) (stack c)) (emit-coerce code (stack from) (stack c)))
          :else
          (do (when from (emit-exact-box code (class-desc-of from)))
              (cond (= Boolean/TYPE c) (unboxed (ClassDesc/of "java.lang.Boolean") "booleanValue")
                    (= Character/TYPE c) (unboxed char-box-cd "charValue")
                    :else (do (.checkcast code number-cd)
                              (.invokestatic code rt-cd (str (.getName c) "Cast")
                                             (MethodTypeDesc/of (class-desc-of c) (into-array ClassDesc [obj-cd])))))))))

(defn- emit-primitive-input
  "An expression as the operand of a primitive parameter of class c."
  [code expression ^Class c locals ctx]
  (let [t (emit-argument-value code expression c locals ctx)
        t (if (= :void t) (do (.aconst_null code) :ref) t)]
    (if (diverge? t)
      t
      (do (emit-primitive-operand code (slot-class t expression locals) c)
          (class-type->stack c)))))

(defn- emit-operands
  "The operands of a member with parameters of `classes`, as those take them."
  [code args classes locals ctx]
  (doseq [[arg ^Class c] (map vector args classes)]
    (if (.isPrimitive c)
      (emit-primitive-input code arg c locals ctx)
      (when-not (or (diverge? (emit-object-value code arg locals ctx)) (= c Object))
        (.checkcast code (class-desc-of c))))))

(defn- emit-operand-array
  "The operands as an `Object[]`, each evaluated once and in order."
  [code args locals ctx]
  (.ldc code (int (count args)))
  (.anewarray code obj-cd)
  (doseq [[index arg] (map-indexed vector args)]
    (.dup code)
    (.ldc code (int index))
    (emit-object-value code arg locals ctx)
    (.aastore code)))

(defn- emit-member-value
  "The value of a member of class c on the stack. A narrow one is an `int` slot
  where a number is computed, and its own object everywhere else."
  [code ^Class c object? ^Class consumer]
  (if (or (and consumer (.isPrimitive consumer))
          (not (or (= c Character/TYPE) (and object? (contains? #{Byte/TYPE Short/TYPE} c)))))
    (class-type->stack c)
    (emit-exact-box code (class-desc-of c))))

(def ^:private reflector-cd (ClassDesc/of "clojure.lang" "Reflector"))

(defn- warn-reflective [member ctx]
  (dispatch/warn-boxed-call member (::call-expression ctx) "a host member that is selected when it runs"))

(defn- emit-reflective-call
  "A call that the JVM selects when it runs, as Clojure does it. `parameters` are
  the classes in front of the array of the operands, which are on the stack."
  [code method parameters args member locals ctx]
  (warn-reflective member ctx)
  (emit-operand-array code args locals ctx)
  (.invokestatic code reflector-cd method
                 (MethodTypeDesc/of obj-cd (into-array ClassDesc (conj parameters (ClassDesc/ofDescriptor "[Ljava/lang/Object;")))))
  :ref)

(defn- emit-java-static-call
  "A static method `Class/method`, or the static field of that name where there
  are no operands and no such method."
  [code head args locals ctx consumer]
  (let [owner (namespace head)
        member (name head)
        ^Class c (or (resolved-class owner ctx)
                     ;; Any name that is no Var comes here, a misspelled one too.
                     (throw (ex-info
                             (if (find-ns (symbol owner))
                               (str "Unresolved operator `" head "`: namespace `" owner
                                    "` has no var `" member "`. It is not a deftm, "
                                    "intrinsic, or Java static method — check the name "
                                    "(e.g. `raster.arrays/aset`, not `aset!`) or add a require.")
                               (str "Cannot resolve operator `" head "`: `" owner
                                    "` is neither a class nor a loaded namespace."))
                             {:symbol head :class owner :method member})))
        signatures (rule/method-signatures c (munge member) true (count args))
        ^java.lang.reflect.Method m (selected-executable signatures args locals ctx)
        ^java.lang.reflect.Field field (when (and (empty? args) (empty? signatures))
                                         (try (.getField c (munge member)) (catch NoSuchFieldException _ nil)))
        object? (:object-call-result? ctx)
        ctx (dissoc ctx :object-call-result?)]
    (cond m (do (emit-operands code args (.getParameterTypes m) locals ctx)
                (.invokestatic code (class-desc-of c) (.getName m) (carrier/method-desc m) (.isInterface c))
                (let [t (emit-member-value code (.getReturnType m) object? consumer)]
                  (if (= :void t) (do (.aconst_null code) :ref) t)))
          field (do (.getstatic code (class-desc-of c) (.getName field) (class-desc-of (.getType field)))
                    (emit-member-value code (.getType field) object? consumer))
          (seq signatures) (do (.ldc code (class-desc-of c))
                               (.ldc code (munge member))
                               (emit-reflective-call code "invokeStaticMethod" [class-cd string-cd]
                                                     args head locals ctx))
          :else (throw (ex-info (str "Cannot resolve static method or field: " head)
                                {:class (.getName c) :method member :arity (count args)})))))

(defn- consumed-static-input!
  [source artifact]
  (when me/*emission-inputs*
    (swap! me/*emission-inputs* update :static conj {:source-var source :artifact artifact}))
  (world/include! (:basis artifact))
  artifact)

(defn- current-cached-deftm!
  "Reuse owned static code, or renew legacy/stale entries through the emitter."
  [v cached]
  (let [current (try (me/assert-static-emission-current! v cached)
                     (catch clojure.lang.ExceptionInfo e
                       (if (contains? #{:unowned-static-emission-inputs :stale-static-emission-source
                                        :stale-emission-inputs :unstable-emission-inputs
                                        :missing-emission-input-observations}
                                      (:reason (ex-data e)))
                         nil (throw e))))]
    (if (and current (world/holds? (:basis current))) current (compile-and-cache-deftm! v))))

(defn- emit-deftm-call
  "Use the same invocation boundary on cache miss and hit. The call owns
   operand evaluation even when the callee ultimately delegates to Java."
  [code head args locals ctx]
  (let [v (ns-resolve (or (:source-ns ctx) *ns*) head)
        artifact (if-let [cached (:raster.core/deftm-bytecode (meta v))]
                   (current-cached-deftm! v cached)
                   (compile-and-cache-deftm! v))
        {:keys [class method]} (consumed-static-input! v artifact)]
    (emit-static-call! code (carrier/static-signature class method) args locals ctx)))

(defn- emit-boxed-ifn-call
  "Consume an IFn already on the stack, evaluating each argument once in source order.
   IFn has positional invoke overloads only through twenty arguments; wider calls use
   its existing applyTo contract, including typed wrappers with wide compute_static methods."
  [code args locals ctx]
  (if (<= (count args) 20)
    (do
      (doseq [arg args]
        (emit-object-value code arg locals ctx))
      (.invokeinterface code ifn-cd "invoke"
                        (MethodTypeDesc/of obj-cd
                                           (into-array ClassDesc (repeat (count args) obj-cd)))))
    (do
      (emit-operand-array code args locals ctx)
      (.invokestatic code rt-cd "seq"
                     (MethodTypeDesc/of iseq-cd (into-array ClassDesc [obj-cd])))
      (.invokeinterface code ifn-cd "applyTo"
                        (MethodTypeDesc/of obj-cd (into-array ClassDesc [iseq-cd])))))
  :ref)

(def ^:private source-call-validator "__raster_source_callable")

(defn- owned-source-call
  "Use the actual source callable, never its retained body.
   Preserve its erased Object inputs/result while giving C2 the concrete
   callable class, guarded at execution. The collector limits rollout scope,
   not soundness: no definition/type/dispatch proof is used by this route."
  [head args locals ctx]
  (when (and me/*emission-inputs* (symbol? head) (not (contains? locals head)))
    (let [source-ns (or (:source-ns ctx) *ns*)
          v (ns-resolve source-ns head)
          metadata (when (var? v) (meta v))
          target (when (and (var? v) (bound? v)) (var-get v))]
      (when (and (:raster.core/deftm metadata) (instance? clojure.lang.IFn target))
        (let [^Class callable-class (class target)
              visible (try (.loadClass ^ClassLoader (compilation-loader) (.getName callable-class))
                           (catch ClassNotFoundException _ nil))
              methods (filter (fn [^java.lang.reflect.Method method]
                                (and (= "invoke" (.getName method))
                                     (not (java.lang.reflect.Modifier/isStatic (.getModifiers method)))
                                     (= Object (.getReturnType method))
                                     (= (vec (.getParameterTypes method)) (vec (repeat (count args) Object)))))
                              (.getMethods callable-class))]
          (when (and (identical? callable-class visible) (= 1 (count methods))
                     (java.lang.reflect.Modifier/isPublic (.getModifiers callable-class)))
            {:source v :callable-class (class-desc-of callable-class)
             :method-type (MethodTypeDesc/of obj-cd (into-array ClassDesc (repeat (count args) obj-cd)))}))))))

(defn- emit-concrete-source-call!
  "The receiver has passed its class guard and every operand is in an
   Object slot. Invoke that exact instance with the original erased ABI."
  [code {:keys [callable-class method-type]} receiver-slot argument-slots _ctx]
  (.aload code receiver-slot)
  (.checkcast code callable-class)
  (doseq [slot argument-slots] (.aload code slot))
  (.invokevirtual code callable-class "invoke" method-type))

(defn- emit-fn-call
  "Emit bytecode for function calls (Java static, deftm, sibling, var, local IFn)."
  [code head head-name args locals ctx consumer]
  (let [object-call-result? (or (:object-call-result? ctx) (:preserve-source-call-results? ctx))
        ctx (dissoc ctx :object-call-result?)
        source-call (when object-call-result? (owned-source-call head args locals ctx))
        sibling (when-not (contains? locals head) (typed-sibling head ctx))]
  ;; Try clojure.core intrinsic first (returns nil for unhandled fns → fallthrough)
  (or (when (and (not (contains? locals head)) (is-clojure-core? head ctx))
        (emit-core-intrinsic code head-name args locals ctx))
      (cond
        ;; Lexical scope wins over namespace resolution, including core Vars.
        (and (symbol? head) (contains? locals head))
        (let [{:keys [slot]} (get locals head)]
          (.aload code slot)
          (.checkcast code ifn-cd)
          (emit-boxed-ifn-call code args locals ctx))

        source-call
        (let [{:keys [source callable-class method-type]} source-call
              reserve! #(let [slot @(:next-slot ctx)] (swap! (:next-slot ctx) inc) slot)
              receiver-slot (reserve!) fast-slot (reserve!) checked-slot (reserve!)
              argument-slots (mapv (fn [_] (reserve!)) args)
              validated (.newLabel code) slow (.newLabel code) done (.newLabel code)
              validator-owner (:literal-owner ctx)]
          (reset! (:needs-source-call-validator? validator-owner) true)
          ;; Capture once BEFORE operands. A replacement made by an operand
          ;; must not change which callable this invocation selected.
          (emit-var-constant! code (str (.name (.ns ^clojure.lang.Var source))) (str (.sym ^clojure.lang.Var source)))
          (.invokevirtual code var-cd "getRawRoot" (MethodTypeDesc/of obj-cd no-cd))
          (.astore code receiver-slot)
          (.aconst_null code)
          (.astore code checked-slot)
          (.aload code receiver-slot)
          (.instanceOf code callable-class)
          (.istore code fast-slot)
          (.iload code fast-slot)
          (.ifne code validated)
          ;; The sole cold helper does only the original receiver cast. It
          ;; preserves invalid-callee traps before operands, and nil's later
          ;; invocation trap, without hiding generic invocation on the hot path.
          (.aload code receiver-slot)
          (.invokestatic code (:owner validator-owner) source-call-validator
                         (MethodTypeDesc/of ifn-cd (into-array ClassDesc [obj-cd])))
          (.astore code checked-slot)
          (.labelBinding code validated)
          (doseq [[argument slot] (map vector args argument-slots)]
            (emit-object-value code argument locals ctx)
            (.astore code slot))
          (.iload code fast-slot)
          (.ifeq code slow)
          (emit-concrete-source-call! code source-call receiver-slot argument-slots ctx)
          (.goto_ code done)
          (.labelBinding code slow)
          (.aload code checked-slot)
          (doseq [slot argument-slots] (.aload code slot))
          (.invokeinterface code ifn-cd "invoke" method-type)
          (.labelBinding code done)
          :ref)

        ;; In Object result context the source Var is authoritative. A typed
        ;; sibling/static replacement may return a primitive and destroy the
        ;; identity of an actual boxed result. Lexical callees still win above.
        (and object-call-result? (symbol? head)
             (when-let [v (ns-resolve (or (:source-ns ctx) *ns*) head)]
               (and (var? v) (:raster.core/deftm (meta v)))))
        (let [^clojure.lang.Var v (ns-resolve (or (:source-ns ctx) *ns*) head)]
          (emit-var-constant! code (str (.name (.ns v))) (str (.sym v)))
          (.invokevirtual code var-cd "getRawRoot" (MethodTypeDesc/of obj-cd no-cd))
          (.checkcast code ifn-cd)
          (emit-boxed-ifn-call code args locals ctx))

    ;; .method sugar → rewrite to (. obj method args...) and recurse
        (and (symbol? head) (.startsWith (str head) ".") (not= (str head) "."))
        (let [meth-sym (symbol (subs (str head) 1))
              [obj & margs] args]
          (emit-input code (with-meta (list* '. obj meth-sym margs) (meta (::call-expression ctx))) locals
                      (cond-> ctx object-call-result? (assoc :object-call-result? true)) consumer))

    ;; ---- Java static method: ClassName/method ----
    ;; Skip if it resolves to a Clojure var (e.g. raster.nn/dense_m_doubles_doubles_doubles)
        (and (symbol? head)
             (let [s (str head)]
               (and (.contains s "/") (not (.startsWith s "."))
                    (not (when-let [v (or (ns-resolve (or (:source-ns ctx) *ns*) head)
                                         ;; Fully qualified: resolve namespace directly
                                          (when-let [ns-sym (namespace head)]
                                            (when-let [ns-obj (find-ns (symbol ns-sym))]
                                              (ns-resolve ns-obj (symbol (name head))))))]
                           (var? v))))))
        (emit-java-static-call code head args locals (cond-> ctx object-call-result? (assoc :object-call-result? true)) consumer)

    ;; ---- Typed deftm sibling method (same-class, JIT-friendly) ----
        sibling
        (emit-static-call! code sibling args locals ctx)

    ;; ---- External deftm call ----
    ;; Skip ^:no-inline deftms (BLAS, etc.) — call via IFn fallback
        (and (symbol? head)
             (when-let [v (ns-resolve (or (:source-ns ctx) *ns*) head)]
               (and (:raster.core/deftm (meta v))
                    (not (no-inline-deftm? v)))))
        (emit-deftm-call code head args locals ctx)

    ;; ---- Sibling method call ----
        (and (symbol? head) (get (:sibling-methods ctx) (str head)))
        (emit-static-call! code (get (:sibling-methods ctx) (str head)) args locals ctx)

    ;; ---- Bytecode-compiled var (has ::bytecode-class metadata) ----
        (and (symbol? head)
             (when-let [v (ns-resolve (or (:source-ns ctx) *ns*) head)]
               (:raster.core/bytecode-class (meta v))))
        (let [v   (ns-resolve (or (:source-ns ctx) *ns*) head)
              m   (meta v)
              signature (carrier/static-signature (:raster.core/bytecode-class m)
                                                  (:raster.core/bytecode-method m))]
          (emit-static-call! code signature args locals ctx))

    ;; ---- Deftype/defvalue factory fn (->ClassName args...) → new ClassName ----
    ;; Emit `new ClassName(...)` instead of var-deref + IFn.invoke.
    ;; Only safe when the class is resolvable from any classloader in the
    ;; DCL chain (e.g., Valhalla value classes defined via defineClass on TCL).
    ;; defrecord classes live in ephemeral eval DCLs that can't be reached
    ;; from the compiled class's classloader — for those, we must fall back
    ;; to var-deref so the factory creates the correct class instance.
        (and (symbol? head)
             (let [hn (name head)]
               (and (.startsWith hn "->")
                    (> (count hn) 2)
                    (when-let [v (ns-resolve (or (:source-ns ctx) *ns*) head)]
                      (when (var? v)
                        (let [cls-name (subs hn 2)
                              full-name (str (ns-name (.ns ^clojure.lang.Var v)) "." cls-name)
                              factory-cl (try (.getClassLoader (class (.getRawRoot ^clojure.lang.Var v)))
                                              (catch Exception _ nil))
                              ;; Resolve via factory's classloader (correct class)
                              cls-via-factory (when factory-cl
                                                (try (Class/forName full-name true factory-cl)
                                                     (catch Exception _ nil)))
                              ;; Resolve via the COMPILATION classloader — this is where
                              ;; the compiled bytecode will live, so its `new DP5()` resolves
                              ;; from this CL at runtime. If this CL can't see the class
                              ;; (defrecord in a sibling DCL branch), fall through to var-deref.
                              comp-cl (compilation-loader)
                              cls-via-comp (try (Class/forName full-name true comp-cl)
                                                (catch Exception _ nil))]
                          ;; Only emit `new` when both resolve to the SAME class.
                          (and cls-via-factory cls-via-comp
                               (identical? cls-via-factory cls-via-comp))))))))
        (let [hn (name head)
              cls-name (subs hn 2)
              src-ns (or (:source-ns ctx) *ns*)
              v (ns-resolve src-ns head)
              full-name (str (ns-name (.ns ^clojure.lang.Var v)) "." cls-name)
              factory-cl (.getClassLoader (class (.getRawRoot ^clojure.lang.Var v)))
              cls (Class/forName full-name true factory-cl)
              cls-cd (class-desc-of cls)]
          (.new_ code cls-cd)
          (.dup code)
          (let [ctor (first (filter #(= (.getParameterCount %) (count args))
                                    (.getConstructors cls)))
                param-types (.getParameterTypes ctor)]
            (doseq [[arg ^Class pt] (map vector args param-types)]
              (let [t      (emit-argument-value code arg pt locals ctx)
                    target (class-type->stack pt)]
                (when (not= t target) (emit-coerce code t target))))
            (.invokespecial code cls-cd "<init>"
                            (MethodTypeDesc/of V-cd (into-array ClassDesc (mapv class-desc-of param-types)))))
          :ref)

    ;; ---- Fallback: Clojure var call via IFn.invoke ----
        (and (symbol? head)
             (when-let [v (or (ns-resolve (or (:source-ns ctx) *ns*) head)
                              (when-let [ns-sym (namespace head)]
                                (when-let [ns-obj (find-ns (symbol ns-sym))]
                                  (ns-resolve ns-obj (symbol (name head))))))]
               (var? v)))
        (let [v (or (ns-resolve (or (:source-ns ctx) *ns*) head)
                    (when-let [ns-sym (namespace head)]
                      (when-let [ns-obj (find-ns (symbol ns-sym))]
                        (ns-resolve ns-obj (symbol (name head))))))]
          (emit-var-read! code v)
          (.checkcast code ifn-cd)
          (emit-boxed-ifn-call code args locals ctx))

    ;; ---- Expression in call position: ((f x) y z) ----
    ;; The head is a sub-expression that evaluates to an IFn.
    ;; Emit it, checkcast to IFn, invoke with args.
        :else
        (let [ht (emit-form code head locals ctx)]
          (when (primitive? ht) (emit-box-to-ref code ht))
          (.checkcast code ifn-cd)
          (emit-boxed-ifn-call code args locals ctx))))))

;; ================================================================
;; emit-form — the core bytecode emitter
;; ================================================================
;;
;; Input:  a macroexpanded, walked Clojure form (only special forms)
;; Output: the JVM stack type left on the operand stack
;;
;; Split into handler functions to stay under the JVM 64KB method limit.

(declare emit-form)

(defn- alloc-slot!
  "Allocate a local variable slot in the current method. Double/long take 2 slots."
  [ctx type]
  (let [s @(:next-slot ctx)]
    (swap! (:next-slot ctx) + (if (two-slot? type) 2 1))
    s))

(defn- emit-completed-value-spill!
  "Evaluate and complete an operand through its existing emitter callback.
   Only the actual resulting JVM carrier selects a private local; this creates
   no source binding, inferred type, Class proof or new completion operation."
  [code ctx complete!]
  (let [t (complete!)]
    (when-not (contains? #{:double :float :long :int :bool :ref :diverge} t)
      (throw (ex-info "completed operand spill requires an actual JVM value"
                      {:reason :bytecode-completed-spill-value :type t})))
    (if (diverge? t)
      {:type t}
      (let [slot (alloc-slot! ctx t)]
        (case t
          :double (.dstore code slot) :float (.fstore code slot)
          :long (.lstore code slot) (:int :bool) (.istore code slot)
          :ref (.astore code slot))
        {:slot slot :type t}))))

(defn- emit-store! [code type slot]
  (case type
    :double (.dstore code slot) :float (.fstore code slot)
    :long (.lstore code slot) (:int :bool) (.istore code slot)
    (.astore code slot)))

(defn- reload-completed-value! [code {:keys [slot type]}]
  (case type
    :double (.dload code slot) :float (.fload code slot)
    :long (.lload code slot) (:int :bool) (.iload code slot)
    :ref (.aload code slot))
  type)

;; ---------------------------------------------------------------------------
;; Extracted emit-form handlers (each compiles to its own JVM class method,
;; keeping emit-form itself under the 64KB method size limit).
;; ---------------------------------------------------------------------------

(defn- emit-let*-handler
  "Emit bytecode for (let* [bindings...] body...).
  Handles type inference for let bindings including:
  - Explicit :tag metadata, alias inheritance, deftm return-tag
  - Java static field/method return types
  - Instance method return types
  - CHECKCAST for typed bindings (arrays, records, etc.)"
  [code args locals ctx]
  (let [[bindings & body] args
        pairs (partition 2 bindings)
        binding-idx (atom 0)
        new-locals (reduce
                    (fn [locs [sym init]]
                      (swap! binding-idx inc)
                      ;; Emit line number from source metadata if available,
                      ;; otherwise use binding index as synthetic line number
                      (let [line-num (or (:line (meta init))
                                         (:line (meta sym))
                                         @binding-idx)]
                        (try (.lineNumber code (int line-num))
                             (catch Exception _)))
                      ;; Binding inits must always produce a value (for the local
                      ;; variable slot), so strip :void-context from ctx.
                      (let [initializer-ctx (assoc (dissoc ctx :void-context :object-result?)
                                                   :preserve-source-call-results? true)
                            t (emit-form code init locs initializer-ctx)
                             ;; Handle type hints on let bindings
                             ;; ^objects → checkcast [Ljava/lang/Object;
                             ;; ^doubles → checkcast [D
                             ;; ^ClassName → checkcast to that class
                            ;; Infer tag: explicit hint, CARRIED :raster.type/tag stamp
                            ;; (AD emission / walker — emitters read stamps, never
                            ;; re-infer), alias source, deftm return-tag, .invk
                            ;; return-tag, or Java static field/method return type
                            tag (or (:tag (meta sym))
                                    (:raster.type/tag (meta sym))
                                    ;; Alias: inherit from source
                                    (when (symbol? init)
                                      (:hint (get locs init)))
                                    ;; Call to deftm: use return-tag from var metadata
                                    (when (and (seq? init) (symbol? (first init)))
                                      (try (when-let [v (ns-resolve (or (:source-ns ctx) *ns*) (first init))]
                                             (when (var? v)
                                               (:raster.core/return-tag (meta v))))
                                           (catch Exception _ nil)))
                                    ;; .invk call: read return-tag from walker metadata on impl symbol
                                    (when (and (seq? init) (= '.invk (first init))
                                               (symbol? (second init)))
                                      (:raster.type/ret-tag (meta (second init))))
                                    ;; Java static field/method return type (ClassName/name)
                                    ;; Only for actual Java classes (not Clojure vars)
                                    (when (and (seq? init) (symbol? (first init))
                                               (let [s (str (first init))]
                                                 (and (.contains s "/") (not (.startsWith s "."))))
                                               ;; Skip if it resolves to a Clojure var
                                               (not (try (when-let [v (ns-resolve (or (:source-ns ctx) *ns*) (first init))]
                                                           (var? v))
                                                         (catch Exception _ false))))
                                      (try
                                        (let [s (str (first init))
                                              slash (.indexOf ^String s "/")]
                                          (when (pos? slash)
                                            (let [cls-name (subs s 0 slash)
                                                  meth-name (subs s (inc slash))
                                                  src-ns (or (:source-ns ctx) *ns*)
                                                  cls (or (try (Class/forName cls-name) (catch Exception _ nil))
                                                          (when-let [r (ns-resolve src-ns (symbol cls-name))]
                                                            (when (class? r) r)))
                                                  n-args (dec (count init))]
                                              (when cls
                                                (or ;; Static field (0 args)
                                                 (when (zero? n-args)
                                                   (try (symbol (.getName (.getType (.getField cls meth-name))))
                                                        (catch Exception _ nil)))
                                                    ;; Static method
                                                 (when-let [m (first (filter #(and (= (.getName ^java.lang.reflect.Method %) meth-name)
                                                                                   (= n-args (.getParameterCount ^java.lang.reflect.Method %)))
                                                                             (.getMethods cls)))]
                                                   (let [ret (.getReturnType ^java.lang.reflect.Method m)]
                                                     (when-not (.isPrimitive ret)
                                                       (symbol (.getName ret))))))))))
                                        (catch Exception _ nil)))
                                    ;; Instance method: (. obj method args...) or (.method obj args...)
                                    ;; Infer return type from the method's declaring class
                                    (when (and (seq? init) (symbol? (first init)))
                                      (let [h (first init)]
                                        (cond
                                          ;; (.method obj args...)
                                          (and (.startsWith (str h) ".") (not= "." (str h)))
                                          (let [meth-str (subs (str h) 1)
                                                obj-form (second init)
                                                obj-tag (when (symbol? obj-form) (:hint (get locs obj-form)))
                                                src-ns (or (:source-ns ctx) *ns*)
                                                cls (when obj-tag
                                                      (or (try (Class/forName (str obj-tag)) (catch Exception _ nil))
                                                          (when-let [r (ns-resolve src-ns (symbol (str obj-tag)))]
                                                            (when (class? r) r))))]
                                            (when cls
                                              ;; Find most specific return type among matching methods
                                              ;; Java bridge methods return the erased type; prefer
                                              ;; the non-bridge overload with the most specific return
                                              (let [matches (seq (filter #(= (.getName ^java.lang.reflect.Method %) meth-str)
                                                                         (.getMethods cls)))
                                                    best (or (first (remove #(.isBridge ^java.lang.reflect.Method %) matches))
                                                             (first matches))]
                                                (when best
                                                  (let [ret (.getReturnType ^java.lang.reflect.Method best)]
                                                    (when-not (.isPrimitive ret)
                                                      (symbol (.getName ret))))))))
                                          ;; (. obj method args...)
                                          (= '. h)
                                          (let [obj-form (second init)
                                                meth-sym (nth init 2 nil)
                                                obj-tag (when (symbol? obj-form) (:hint (get locs obj-form)))
                                                src-ns (or (:source-ns ctx) *ns*)
                                                cls (when obj-tag
                                                      (or (try (Class/forName (str obj-tag)) (catch Exception _ nil))
                                                          (when-let [r (ns-resolve src-ns (symbol (str obj-tag)))]
                                                            (when (class? r) r))))]
                                            (when (and cls meth-sym)
                                              (let [matches (seq (filter #(= (.getName ^java.lang.reflect.Method %) (str meth-sym))
                                                                         (.getMethods cls)))
                                                    best (or (first (remove #(.isBridge ^java.lang.reflect.Method %) matches))
                                                             (first matches))]
                                                (when best
                                                  (let [ret (.getReturnType ^java.lang.reflect.Method best)]
                                                    (when-not (.isPrimitive ret)
                                                      (symbol (.getName ret))))))))
                                          :else nil)))
                                    ;; (new ClassName ...) → ClassName
                                    (when (and (seq? init) (= 'new (first init)))
                                      (let [cls-sym (second init)]
                                        (when cls-sym (symbol (str cls-sym)))))
                                    ;; Fallback: use infer-arg-tag for if/do/loop/etc.
                                    ;; This covers forms the bytecode handler's
                                    ;; pattern matching doesn't handle.
                                    (try
                                      (let [local-env (into {} (keep (fn [[k v]]
                                                                       (when-let [h (:hint v)]
                                                                         [k h]))
                                                                     locs))]
                                        (inf/infer-arg-tag init local-env))
                                      (catch Throwable _ nil)))
                            ;; A degenerate empty-symbol tag (infer-arg-tag's ctor arm
                            ;; misfires on host `(. obj meth …)` dot forms: (name '.)
                            ;; ends with ".") is POISON: it would mark the local
                            ;; :verified (≠ 'Object) while emitting no checkcast, so a
                            ;; downstream aget skips its checkcast too → VerifyError
                            ;; (aaload on Object). Treat it as absent.
                            tag (if (and (symbol? tag) (zero? (count (name tag)))) nil tag)
                            ;; Checkcast for typed let bindings (arrays, records, etc.)
                            ;; These CHECKCASTs are redundant when getfield already returns
                            ;; the typed value, but C2 uses them as type proofs for downstream
                            ;; optimizations. Removing them causes 2x regression.
                            ;; Skip IFn__ types — handled by wrapper guard.
                            ;; A primitive tag on a reference is an inferred numeric
                            ;; domain, not the class of the box: no cast.
                            reference-class (when (and tag (= t :ref)
                                         (not (typed-interface? tag))
                                         (not (types/primitive-info tag)))
                                (let [src-ns (or (:source-ns ctx) *ns*)
                                      cls (cond
                                            (= tag 'objects)
                                            (Class/forName "[Ljava.lang.Object;")
                                            (= tag 'doubles)
                                            (Class/forName "[D")
                                            (= tag 'floats)
                                            (Class/forName "[F")
                                            (= tag 'ints)
                                            (Class/forName "[I")
                                            (= tag 'longs)
                                            (Class/forName "[J")
                                            (= tag 'bytes)
                                            (Class/forName "[B")
                                            (= tag 'shorts)
                                            (Class/forName "[S")
                                            :else
                                            (let [tag-str (str tag)]
                                              (when (pos? (count tag-str))
                                                (or (try (Class/forName tag-str)
                                                         (catch Exception _ nil))
                                                    (when-let [r (ns-resolve src-ns (symbol tag-str))]
                                                      (when (class? r) r))
                                                    ;; A tag its reader cannot resolve names the class
                                                    ;; its defining namespace recorded for it.
                                                    (get @types/tag-class-registry tag)))))]
                                  ;; Object is the existing verifier carrier, not a
                                  ;; narrower type proof. Keep all real array/record
                                  ;; casts, but do not emit this no-op instruction.
                                  (when (and cls (not= cls Object))
                                    (.checkcast code (class-desc-of cls))
                                    cls)))
                            ;; Skip store for void results (effectful calls like Arrays.fill)
                            slot (when-not (#{:void :diverge} t) (alloc-slot! ctx t))]
                        (when slot
                          (case t
                            :double (.dstore code slot)
                            :long   (.lstore code slot)
                            (:int :bool) (.istore code slot)
                            :float  (.fstore code slot)
                            (.astore code slot)))
                        (if slot
                          ;; A reference local is verified only by the cast above (or the
                          ;; typed-interface wrapper guard). A tag whose class does not
                          ;; resolve here emitted no cast, so later uses must cast.
                          (let [new-locs (assoc locs sym (cond-> {:slot slot :type t :hint tag
                                                          :verified (boolean (and tag (not= tag 'Object)
                                                                                  (or (not= :ref t) reference-class
                                                                                      (typed-interface? tag))))}
                                                         (= :ref t) (assoc :reference-class (or reference-class Object))))]
                            (retain-binding-context! ctx (count pairs) (dec @binding-idx) sym init locs (get new-locs sym))
                            (retain-reduction-observation! ctx :bound-scope
                                                           {:binder sym :initializer init :before locs
                                                            :context (completion/bytecode-operand-context initializer-ctx)
                                                            :after (get new-locs sym) :binding-count (count pairs)})
                            (when (and (System/getProperty "raster.debug.locals")
                                       (or (.startsWith (str sym) "K_")
                                           (.startsWith (str sym) "V_")
                                           (.startsWith (str sym) "Q_")))
                              (println (str "  [bind] " sym " → slot " slot " type " t)))
                            new-locs)
                          locs)))
                    locals pairs)]
    (emit-body code body new-locals ctx)))

(defn- emit-if-handler
  "Emit bytecode for (if pred then else).
  Handles branch folding for int/long/double comparisons, Clojure truthiness
  for refs, and type merging between branches (boxing only when needed)."
  [code args locals ctx]
  (let [[pred then else] args
        ;; Distinguish a PRESENT else expression from a falsy else VALUE: `else`
        ;; can legitimately be the literal `false` or `nil`, so truthiness would wrongly
        ;; treat those as "no else branch" and push null instead of emitting them
        ;; — a latent bug that surfaced as a stack-map mismatch once comparison
        ;; then-branches became primitive :bool. Key off the arg count instead.
        has-else? (>= (count args) 3)
        else-label (.newLabel code)
        end-label  (.newLabel code)
        ;; A lexical function, user overload or late-bound .invk retains
        ;; its ordinary callable semantics even when named like a comparison.
        h (when (seq? pred) (first pred))
        branch-folded? (and (symbol? h) (= 3 (count pred))
                            (#{"<" "<=" ">" ">=" "==" "not="} (name h))
                            (not (contains? locals h)) (is-clojure-core? h ctx))
        _ (when branch-folded?
            (emit-comparison-branch! code (name h) (rest pred) locals ctx else-label true))
        ;; Predicate must always produce a value (to branch on),
        ;; so strip :void-context from ctx.
        pred-type (when-not branch-folded?
                    (emit-form code pred locals (dissoc ctx :void-context :object-result?)))]
    (when-not branch-folded?
      (emit-branch-if-false! code pred-type else-label))
    (let [then-type (emit-result-form code then locals ctx)]
      (cond
        (diverge? then-type)
        ;; Then branch diverges (throw/recur) — never falls through.
        ;; No goto needed. Else branch is the only value-producing path.
        (do (.labelBinding code else-label)
            (let [else-type (if has-else?
                              (emit-result-form code else locals ctx)
                              (do (.aconst_null code) :ref))]
              (when (primitive? else-type)
                (emit-box-to-ref code else-type))
              ;; Record the real carry load and merge conversion. A logical
              ;; Double carry alone does not prove a primitive loop result.
              (retain-reduction-observation!
                ctx :exit {:value else :local (get locals else) :input-type else-type
                           :result-type (if (primitive? else-type) :ref else-type)
                           :context (completion/bytecode-operand-context ctx)})
              (.labelBinding code end-label)
              (if (primitive? else-type) :ref else-type)))
        ;; Normal case: both branches produce values.
        ;; Predict else type to avoid unnecessary boxing.
        ;; When both branches return the same primitive type, keeping
        ;; them unboxed also preserves the distinction between :bool and :int.
        :else
        (let [else-type-pred (cond
                               (:object-result? ctx) :ref
                               (not has-else?) :ref
                               (symbol? else) (:type (get locals else))
                               :else (infer-arg-stack-type else locals))
              skip-box? (and (primitive? then-type)
                             (= then-type else-type-pred))]
          ;; Handle :void then-branch: push null so both paths have a
          ;; value on the stack at the join point.
          (cond
            (= then-type :void) (.aconst_null code)
            (and (primitive? then-type) (not skip-box?))
            (emit-box-to-ref code then-type))
          (.goto_ code end-label)
          (.labelBinding code else-label)
          (let [else-type (if has-else?
                            (emit-result-form code else locals ctx)
                            (do (.aconst_null code) :ref))]
            (cond
              ;; Else diverges (recur/throw) — then is the only value path
              (diverge? else-type)
              (do (.labelBinding code end-label)
                  (if (= then-type :void) :ref
                      (if skip-box? then-type
                          (if (primitive? then-type) :ref then-type))))
              ;; Both void — push null for else too (then already has null)
              (and (= then-type :void) (= else-type :void))
              (do (.aconst_null code)
                  (.labelBinding code end-label) :ref)
              ;; Same primitive type confirmed — keep unboxed
              (and skip-box? (= then-type else-type))
              (do (.labelBinding code end-label)
                  then-type)
              ;; :void else outside void-context: push null
              (= else-type :void)
              (do (.aconst_null code)
                  (.labelBinding code end-label)
                  :ref)
              ;; Prediction was wrong. The skip-box? path already committed the
              ;; then-branch to an UNBOXED primitive (then-type); boxing else to
              ;; :ref here would leave a 1-slot ref on the else path against a
              ;; 1-or-2-slot primitive on the then path => branch-merge stack
              ;; mismatch (the bug). Reconcile by COERCING else to then-type.
              ;; When not skip-box?, then is already :ref, so box else to match.
              :else
              (if skip-box?
                (do (when (not= else-type then-type)
                      (emit-coerce code else-type then-type))
                    (.labelBinding code end-label)
                    then-type)
                (do (when (primitive? else-type)
                      (emit-box-to-ref code else-type))
                    (.labelBinding code end-label)
                    :ref)))))))))

(defn- emit-field-read
  "The value of a field of the object on the stack. A field of a value type has
  the type its declaration names."
  [code ^Class c ^java.lang.reflect.Field field object? consumer]
  (.getfield code (class-desc-of c) (.getName field) (class-desc-of (.getType field)))
  (let [declared (when (= Object (.getType field))
                   (get-in @inf/field-type-registry [(symbol (.getSimpleName c)) (.getName field)]))
        ^Class declared (some-> declared rule/tag-class)]
    (cond (nil? declared) (emit-member-value code (.getType field) object? consumer)
          (.isPrimitive declared) (let [t (class-type->stack declared)] (emit-unbox-to-prim code t) t)
          :else (do (.checkcast code (class-desc-of declared)) :ref))))

(defn- emit-instance-member
  "`(. object member args…)`: the method or field that the class of the object and
  the operands select, else the one that Clojure's reflector finds when it runs.
  `-name` is always a field."
  [code object member args locals ctx consumer]
  (let [object? (:object-call-result? ctx)
        ctx (dissoc ctx :object-call-result?)
        field-only? (.startsWith (name member) "-")
        member (munge (cond-> (name member) field-only? (subs 1)))
        {:keys [tag]} (operand-kind object locals ctx)
        declared (resolved-class tag ctx)
        found (when (and declared (not field-only?)) (rule/method-signatures declared member false (count args)))
        ;; An interface has the methods of `Object` too, but does not list them.
        c (if (and declared (empty? found) (.isInterface declared)) Object declared)
        signatures (if (and (= Object c) (not field-only?)) (rule/method-signatures c member false (count args)) found)
        ^java.lang.reflect.Method m (selected-executable signatures args locals ctx)
        field (when (and c (empty? args) (empty? signatures))
                (try (.getField ^Class c member) (catch NoSuchFieldException _ nil)))
        t (emit-form code object locals ctx)
        proven (when (symbol? object) (let [{:keys [verified reference-class]} (get locals object)] (when verified reference-class)))]
    (when (primitive? t) (emit-exact-box code (class-desc-of (slot-class t object locals))))
    (when (and (or m field) (not (and proven (.isAssignableFrom ^Class c proven))))
      (.checkcast code (class-desc-of c)))
    (cond m (do (emit-operands code args (.getParameterTypes m) locals ctx)
                (if (.isInterface ^Class c)
                  (.invokeinterface code (class-desc-of c) (.getName m) (carrier/method-desc m))
                  (.invokevirtual code (class-desc-of c) (.getName m) (carrier/method-desc m)))
                (emit-member-value code (.getReturnType m) object? consumer))
          field (emit-field-read code c field object? consumer)
          (seq args) (do (.ldc code member)
                         (emit-reflective-call code "invokeInstanceMethod" [obj-cd string-cd] args member locals ctx))
          :else (do (warn-reflective member ctx)
                    (.ldc code member)
                    (if field-only? (.iconst_1 code) (.iconst_0 code))
                    (.invokestatic code reflector-cd "invokeNoArgInstanceMember"
                                   (MethodTypeDesc/of obj-cd (into-array ClassDesc [obj-cd string-cd Z-cd])))
                    :ref))))

(def ^{:private true :arglists '([code args locals ctx consumer])
       :doc "Emit bytecode for (. obj method args...) — instance method or field access.
  Handles two paths:
  - typed interface call with the selected receiver on the stack
  - Regular path: invokeinterface/invokevirtual with optional instanceof guard"}
  emit-dot-handler
  (fn emit-dot-handler
  [code args locals ctx consumer]
  (let [[obj member & margs] args
        whole-ctx ctx
        object-call-result? (or (:object-call-result? ctx) (:preserve-source-call-results? ctx))
        ctx (dissoc ctx :object-call-result?)
        [meth-name method-args] (if (seq? member)
                                  [(first member) (rest member)]
                                  [member margs])
        meth-str (str meth-name)
        ;; Lookup may load/link Classes, but must not execute their initializers.
        member-loader (.getClassLoader (class emit-dot-handler))]
    (if (and (= meth-str "invk") (symbol? obj)
             (typed-interface? (or (:raster.type/tag (meta obj)) (:tag (meta obj))
                                   (:hint (get locals obj)))))
      (let [tag (or (:raster.type/tag (meta obj)) (:tag (meta obj)) (:hint (get locals obj)))
            iface (or (try (Class/forName (str tag) false member-loader)
                           (catch ClassNotFoundException _ nil))
                      (let [r (ns-resolve (or (:source-ns ctx) *ns*) (symbol (str tag)))]
                        (when (class? r) r))
                      (throw (ex-info "Cannot resolve typed receiver" {:obj obj :tag tag})))
            global? (and (qualified-symbol? obj) (not (contains? locals obj)))
            mode (cond global? :global-typed-interface
                       (:verified (get locals obj)) :local-typed-interface
                       :else :guarded-local-typed-interface)
            operands (vec method-args)
            plan (invocation/plan iface (count operands) mode (:raster.type/ret-tag (meta obj))
                                  object-call-result? consumer)]
        (retain-invocation-context! (:method plan) obj operands mode (:return-carrier plan) locals ctx)
        (if-let [{:keys [owner method-name method-type param-infos return-stack-type]}
                 (when global? (operation-method obj ctx))]
          (do (emit-operands code operands (mapv :class param-infos) locals ctx)
              (.invokestatic code owner method-name method-type)
              return-stack-type)
          (invocation/emit!
         code plan
         #(if global?
            (emit-root-read! code (namespace obj) (name obj))
            (emit-form code obj locals ctx))
         (fn [i ^Class pt]
           (if (.isPrimitive pt)
             (emit-primitive-input code (operands i) pt locals ctx)
             (let [t (emit-argument-value code (operands i) pt locals ctx)]
               (if (not= :ref t)
                 (emit-coerce code t :ref)
                 (when (not= pt Object) (.checkcast code (class-desc-of pt)))))))
         #(emit-boxed-ifn-call code operands locals ctx)
         #(emit-unbox-to-prim code %))))
      (emit-instance-member code obj meth-name method-args locals whole-ctx consumer)))))

;; ================================================================
;; emit-form handlers — extracted from the main dispatch for clarity
;; Each handler takes [code form/args locals ctx] → stack-type
;; ================================================================

(declare emit-form)

(defn- emit-symbol
  "Emit bytecode for a symbol: local variable load, var deref, constant fold, or static field."
  [code form locals ctx]
  (when (and (System/getProperty "raster.debug.locals")
             (symbol? form)
             (or (.startsWith (str form) "K_")
                 (.startsWith (str form) "V_")
                 (.startsWith (str form) "Q_")))
    (println (str "  [lookup] " form " → " (if (contains? locals form) "FOUND" "MISSING")
                  " (locals has " (count locals) " entries)"))
    (when-not (contains? locals form)
      (println "  [lookup-fail] all locals: " (sort (map str (keys locals))))))
  (if-let [{:keys [slot type]} (get locals form)]
    (do (case type
          :double (.dload code slot)
          :long   (.lload code slot)
          (:int :bool) (.iload code slot)
          :float  (.fload code slot)
          (.aload code slot))
        type)
    (if-let [v (try (ns-resolve (or (:source-ns ctx) *ns*) form)
                    (catch Exception _ nil))]
      (if (var? v)
        (let [root (when (constant-root v) (world/read-value! v))
              _ (when (and me/*emission-inputs* root)
                  (let [snapshot (assoc (me/emission-definition-snapshot v)
                                        :value root
                                        :lookups #{[(or (:source-ns ctx) *ns*) form]})]
                    (swap! me/*emission-inputs* update :values conj snapshot)))]
          (cond
            (instance? Double root)  (do (.ldc code (double root)) :double)
            (instance? Long root)    (do (.ldc code (long root)) :long)
            (instance? Float root)   (do (.ldc code (float root)) :float)
            (instance? Integer root) (do (.ldc code (int root)) :int)
            :else
            (do (emit-var-read! code v) :ref)))
        (if (class? v)
          (do (.ldc code (class-desc-of v)) :ref)
          (throw (ex-info (str "Unresolved symbol in bytecode emit: " form)
                          {:symbol form :locals (keys locals)}))))
      (if-let [slash-idx (when (namespace form) (.indexOf ^String (str form) "/"))]
        (let [s (str form)
              cls-name (subs s 0 slash-idx)
              field-name (subs s (inc slash-idx))
              src-ns (or (:source-ns ctx) *ns*)
              cls (or (try (Class/forName cls-name) (catch Exception _ nil))
                      (when-let [r (ns-resolve src-ns (symbol cls-name))]
                        (when (class? r) r)))]
          (if (and cls (pos? (count field-name)))
            (let [field (try (.getField cls field-name) (catch Exception _ nil))]
              (if field
                (let [^Class ftype (.getType field)]
                  (.getstatic code (class-desc-of cls) field-name (class-desc-of ftype))
                  (class-type->stack ftype))
                (throw (ex-info (str "Cannot resolve static field: " form)
                                {:class cls-name :field field-name}))))
            (throw (ex-info (str "Unresolved symbol in bytecode emit: " form)
                            {:symbol form :locals (keys locals)}))))
        (throw (ex-info (str "Unresolved symbol in bytecode emit: " form)
                        {:symbol form :locals (keys locals)}))))))

(def ^{:private true :arglists '([code head args locals ctx])
       :doc "Emit bytecode for (:key obj) or (:key obj default) — keyword invocation."}
  emit-keyword-invoke
  (fn emit-keyword-invoke
  [code head args locals ctx]
  (let [obj-form (first args)
        obj-hint (when (symbol? obj-form) (:hint (get locals obj-form)))
        field-name (name head)
        jvm-field-name (.replace ^String field-name "-" "_")
        src-ns (or (:source-ns ctx) *ns*)
        member-loader (.getClassLoader (class emit-keyword-invoke))
        field-cls (when obj-hint
                    (or (try (Class/forName (str obj-hint) false member-loader) (catch Exception _ nil))
                        (when-let [r (types/resolve-type-reference-symbol src-ns (symbol (str obj-hint)) false)]
                          (when (class? r) r))))
        ;; A read with a default gives it where the receiver is nil.
        field (when (and field-cls (= 1 (count args)) (nil? (namespace head)))
                (try (.getField ^Class field-cls jvm-field-name) (catch Exception _ nil)))]
    (if field
      (let [obj-type (emit-form code obj-form locals ctx)
            _ (when (and (= obj-type :ref)
                         (not (and (:verified (get locals obj-form))
                                   (when-let [^Class proven (:reference-class (get locals obj-form))]
                                     (.isAssignableFrom ^Class field-cls proven)))))
                (.checkcast code (class-desc-of field-cls)))
            ^Class ftype (.getType ^java.lang.reflect.Field field)
            fcd (class-desc-of ftype)]
        (.getfield code (class-desc-of field-cls) jvm-field-name fcd)
        (class-type->stack ftype))
      (let [kw-cd (ClassDesc/of "clojure.lang" "Keyword")
            kw-intern-mt (MethodTypeDesc/of kw-cd (into-array ClassDesc [(ClassDesc/ofDescriptor "Ljava/lang/String;") (ClassDesc/ofDescriptor "Ljava/lang/String;")]))]
        (if (namespace head)
          (.ldc code (namespace head))
          (.aconst_null code))
        (.ldc code (name head))
        (.invokestatic code kw-cd "intern" kw-intern-mt)
        (emit-boxed code (first args) locals ctx)
        (if (second args)
          (do
            (emit-boxed code (second args) locals ctx)
            (.invokeinterface code ifn-cd "invoke"
                              (MethodTypeDesc/of obj-cd (into-array ClassDesc [obj-cd obj-cd])))
            :ref)
          (do (.invokeinterface code ifn-cd "invoke"
                                (MethodTypeDesc/of obj-cd (into-array ClassDesc [obj-cd])))
              :ref)))))))

(defn- loop-recur-value-type
  "A recurrence may join different numeric branch widths even when the emitted
   if is boxed. Preserve that numeric join without changing general if emission."
  [form locals]
  (cond
    (and (seq? form) (contains? #{'let 'let*} (first form)))
    (loop-recur-value-type (last (drop 2 form))
                           (lexical-binding-types locals (second form)))

    (and (seq? form) (= 'do (first form)))
    (loop-recur-value-type (last (rest form)) locals)

    (and (seq? form) (= 'if (first form)) (= 4 (count form)))
    (let [a (loop-recur-value-type (nth form 2) locals)
          b (loop-recur-value-type (nth form 3) locals)]
      (cond
        (= a b) a
        (and (contains? #{:int :long :float :double} a)
             (contains? #{:int :long :float :double} b))
        (source-arithmetic/loop-carrier-join a b)))

    :else (infer-arg-stack-type form locals)))

(defn- loop-recur-arg-types
  "Infer, for each of the n loop vars, the widest stack type its recur values
  produce — without emitting. Scans only recur forms that target THIS loop
  (skips nested loop*/fn* which retarget recur). Used to widen loop-var slots."
  [body n locals]
  (let [acc (atom (vec (repeat n nil)))
        widest (fn [a b] (cond (nil? a) b (nil? b) a
                               :else (source-arithmetic/loop-carrier-join a b)))]
    (letfn [(scan [form ls]
              (cond
                (and (seq? form) (= 'recur (first form)))
                (doseq [[i a] (map-indexed vector (rest form))]
                  (when (< i n)
                    (swap! acc update i widest (loop-recur-value-type a ls))))
                (and (seq? form) (symbol? (first form))
                     (contains? #{"loop*" "fn*"} (name (first form)))) nil
                ;; let/let*: extend the env with binding types (stamp first,
                ;; else inferred init) so recur args referencing let-bound
                ;; locals (e.g. (+ a (* act nib))) type instead of guessing
                (and (seq? form) (symbol? (first form))
                     (contains? #{"let" "let*"} (name (first form))))
                (let [[_ bindings & bbody] form
                      ls' (lexical-binding-types ls bindings)]
                  (run! #(scan % ls') bbody))
                (seq? form) (run! #(scan % ls) (rest form))
                (vector? form) (run! #(scan % ls) form)
                :else nil))]
      (run! #(scan % locals) body))
    @acc))

(defn- loop-recur-types-in-scope
  "Compute recurrence widths in the loop's own scope, propagating dependent
   carry widening to a fixed point in the finite numeric stack-type lattice."
  [pairs body locals]
  (let [seed (lexical-binding-types locals (mapcat identity pairs))]
    (loop [ls seed]
      (let [types (loop-recur-arg-types body (count pairs) ls)
            widened (reduce (fn [env [[sym _] rt]]
                              (if-let [t (:type (get env sym))]
                                (assoc-in env [sym :type] (source-arithmetic/loop-carrier-join t rt))
                                env))
                            ls (map vector pairs types))]
        (if (= ls widened)
          (mapv (fn [[sym _] rt]
                  (let [t (:type (get widened sym))]
                    (if (contains? #{:int :long :float :double} t)
                      (source-arithmetic/loop-carrier-join t rt) rt)))
                pairs types)
          (recur widened))))))

(defn- emit-loop*
  "Emit bytecode for (loop* [bindings] body...)."
  [code args locals ctx]
  (let [[bindings & body] args
        pairs (vec (partition 2 bindings))
        loop-label (.newLabel code)
        ;; Type each loop var as LUB(init, recur values) so a long-recurring
        ;; counter isn't pinned to int (which blocks vectorization).
        ;; Recurrence expressions see this loop's bindings, not merely the outer
        ;; scope. Expanded scalar arithmetic may lack a result stamp; omitting
        ;; its Float accumulator made that expression guess Double and silently
        ;; widened otherwise typed Float carries in the lazy-JIT path.
        recur-types (loop-recur-types-in-scope pairs body locals)
        initializers (when (= :loop (::reduction-role ctx)) (atom []))
        loop-locals (reduce
                     (fn [locs [[sym init] rt]]
                       (let [initializer-ctx (assoc (dissoc ctx :void-context :object-result?)
                                                    :preserve-source-call-results? true)
                             t (emit-form code init locs initializer-ctx)
                             ;; A scalar declaration does not prove a boxed
                             ;; source initializer has primitive slot semantics.
                             ;; Preserve its reference; conversions remain at
                             ;; actual consumers and explicit source casts.
                             slot-t (source-arithmetic/loop-carrier-join t rt)]
                         ;; A2 differential: the walker stamps loop-var types
                         ;; (TC-fed); this backend still derives its own via
                         ;; LUB(init, recur). A PRIMITIVE mismatch between the
                         ;; two is a front-half stamping bug OR a recur-widening
                         ;; the stamp missed — surface it. (Ref types skipped:
                         ;; stamps carry class names, slots carry :ref.)
                         (when-let [stag (:raster.type/tag (meta sym))]
                           (let [stamp-t ({'double :double 'float :float
                                           'long :long 'int :int
                                           'boolean :bool} stag)]
                             (when (and stamp-t
                                        (contains? #{:double :float :long :int :bool} slot-t)
                                        ;; only CLASS mismatches (float vs int)
                                        ;; are miscompile signals — width picks
                                        ;; (int↔long, f32↔f64) are backend-legit
                                        (not= (contains? #{:double :float} stamp-t)
                                              (contains? #{:double :float} slot-t)))
                               (binding [*out* *err*]
                                 (println (str "WARNING: bytecode loop-var " sym
                                               " stamped " stag " but derived "
                                               slot-t " (LUB of init+recur) — "
                                               "front-half stamp diverges from "
                                               "backend derivation. init=" (pr-str init)
                                               " recur-types=" (pr-str rt)))))))
                         (when (not= t slot-t) (emit-coerce code t slot-t))
                         (let [slot (alloc-slot! ctx slot-t)]
                           (emit-store! code slot-t slot)
                           (let [facts {:slot slot :type slot-t}]
                             (when initializers
                               (swap! initializers conj {:binder sym :initializer init :before locs
                                                         :context (completion/bytecode-operand-context initializer-ctx)
                                                         :input-type t :after facts}))
                             (assoc locs sym facts)))))
                     locals (map vector pairs recur-types))
        loop-var-syms (mapv first pairs)]
    (when initializers
      (retain-reduction-observation! ctx :loop
                                     {:outer-locals locals :locals loop-locals :initializers @initializers
                                      :variables loop-var-syms :label-id (reduction-label-id! loop-label)
                                      :body (vec body)}))
    (.labelBinding code loop-label)
    (let [ctx (assoc ctx :loop-label loop-label
                     :loop-vars (mapv #(get loop-locals %) loop-var-syms)
                     :preserve-source-call-results? true)]
      (emit-body code body loop-locals ctx))))

(defn- emit-recur
  "Emit bytecode for (recur args...) — loop back-edge with IINC optimization."
  [code args locals ctx]
  (let [{:keys [loop-label loop-vars]} ctx
        single-iinc?
        (and (= 1 (count args) (count loop-vars))
             (seq? (first args))
             (let [arg (first args)
                   lv (first loop-vars)
                   h (first arg)
                   operand (second arg)]
               (and (= :int (:type lv))
                    (or (= h 'clojure.core/unchecked-inc-int)
                        (= h 'unchecked-inc-int)
                        (= h 'clojure.core/unchecked-dec-int)
                        (= h 'unchecked-dec-int))
                    (symbol? operand)
                    (when-let [info (get locals operand)]
                      (= (:slot info) (:slot lv))))))]
    (if single-iinc?
      (let [slot (:slot (first loop-vars))
            h (first (first args))
            delta (if (or (= h 'clojure.core/unchecked-inc-int) (= h 'unchecked-inc-int)) 1 -1)]
        (.iinc code slot (int delta))
        (.goto_ code loop-label)
        :diverge)
      (let [vals (mapv (fn [arg loop-var]
                         ;; Only the selected loop slot supplies a conversion.
                         ;; All operands still see the previous iteration's locals.
                         (let [target (:type loop-var)
                               carrier (case target :float Float/TYPE :double Double/TYPE nil)
                               t (emit-input code arg locals (dissoc ctx :object-result?) carrier)]
                           (when (not= t target)
                             (emit-coerce code t target))
                           {:type target :input-type t :operand arg
                            :context (completion/bytecode-operand-context (dissoc ctx :object-result?))
                            :locals locals}))
                       args loop-vars)]
        (when (= :recur (::reduction-role ctx))
          (retain-reduction-observation! ctx :recur
                                         {:label-id (reduction-label-id! loop-label)
                                          :targets loop-vars :values vals}))
        (doseq [[_ {:keys [slot type]}]
                (reverse (map vector vals loop-vars))]
          (emit-store! code type slot))
        (.goto_ code loop-label)
        :diverge))))

(defn- emit-new
  "`(new Class args…)`."
  [code [class-name & args :as form] locals ctx]
  (let [^Class c (or (resolved-class class-name ctx)
                     (throw (ex-info (str "Cannot resolve class for new: " class-name) {:form (list* 'new form)})))
        signatures (rule/constructor-signatures c (count args))
        ^java.lang.reflect.Constructor m (selected-executable signatures args locals ctx)]
    (cond m (let [classes (.getParameterTypes m)]
              (.new_ code (class-desc-of c))
              (.dup code)
              (emit-operands code args classes locals ctx)
              (.invokespecial code (class-desc-of c) "<init>" (MethodTypeDesc/of V-cd (into-array ClassDesc (map class-desc-of classes))))
              :ref)
          (seq signatures) (do (.ldc code (class-desc-of c))
                               (emit-reflective-call code "invokeConstructor" [class-cd] args class-name locals ctx))
          :else (throw (ex-info (str "No constructor of " (.getName c) " takes " (count args) " operands")
                                {:class (.getName c) :arity (count args)})))))

(defn- emit-try
  "`(try body… (catch Class e handler…)… (finally …))`. The value waits in a slot
  of its own carrier while `finally` runs, which also ends a failing handler."
  [code args locals ctx]
  (let [clause? (fn [head form] (and (seq? form) (= head (first form))))
        [body clauses] (split-with #(not (or (clause? 'catch %) (clause? 'finally %))) args)
        catches (filter #(clause? 'catch %) clauses)
        cleanup (rest (first (filter #(clause? 'finally %) clauses)))
        result (or (when-not (:object-result? ctx) (tag-stack-types (:raster.type/tag (meta (::call-expression ctx))))) :ref)
        slot (alloc-slot! ctx result)
        after (.newLabel code)
        clean! (fn []
                 (doseq [form cleanup :let [t (emit-form code form locals (dissoc ctx :object-result?))]]
                   (when-not (#{:void :diverge} t) (if (two-slot? t) (.pop2 code) (.pop code)))))
        ;; Emits a protected region, which gives the value, and `finally` behind it.
        region! (fn [forms locals]
                  (let [start (.newLabel code) end (.newLabel code)]
                    (.labelBinding code start)
                    (let [t (emit-body code (or (seq forms) [nil]) locals ctx)
                          ends? (not= :diverge t)]
                      (when ends?
                        (when (= :void t) (.aconst_null code))
                        (let [t (if (= :void t) :ref t)] (when (not= t result) (emit-coerce code t result)))
                        (emit-store! code result slot))
                      (.labelBinding code end)
                      (when ends? (clean!) (.goto_ code after))
                      {:start start :end end :ends? ends?})))
        {:keys [start end] :as tried} (region! body locals)
        handlers (doall (for [[_ class-name binder & handler] catches]
                          (let [label (.newLabel code)
                                ^Class c (or (resolved-class class-name ctx)
                                             (throw (ex-info (str "Cannot resolve class for catch: " class-name) {:class class-name})))
                                caught (alloc-slot! ctx :ref)]
                            (.exceptionCatch code start end label (class-desc-of c))
                            (.labelBinding code label)
                            (.astore code caught)
                            (region! handler (assoc locals binder {:slot caught :type :ref :hint (symbol (.getName c))
                                                                   :reference-class c :verified true})))))]
    (when (seq cleanup)
      (let [label (.newLabel code) caught (alloc-slot! ctx :ref)]
        (doseq [{:keys [start end]} (cons tried handlers)] (.exceptionCatchAll code start end label))
        (.labelBinding code label)
        (.astore code caught)
        (clean!)
        (.aload code caught)
        (.athrow code)))
    (if-not (some :ends? (cons tried handlers))
      :diverge
      (do (.labelBinding code after)
          (reload-completed-value! code {:slot slot :type result})))))

(defn- statically-diverges?
  "True if a branch expression provably does not fall through to the merge —
  it transfers control elsewhere (throw) or back-edges a loop (recur). Such
  branches leave nothing on the operand stack and must be excluded from the
  merge result-type vote."
  [form]
  (and (seq? form) (symbol? (first form))
       (contains? #{"throw" "recur"} (name (first form)))))

(defn- emit-case*
  "Emit bytecode for (case* ge shift mask default imap &rest)."
  [code args locals ctx]
  (let [[ge shift mask default-expr imap & _rest] args
        after-label (.newLabel code)]
    (let [t (emit-form code ge locals (dissoc ctx :object-result?))]
      (when (not= t :int)
        (if (= t :ref)
          ;; case* dispatches on hashCode, not intValue — keywords, strings, etc.
          (.invokevirtual code (ClassDesc/of "java.lang" "Object") "hashCode"
                          (MethodTypeDesc/of I-cd no-cd))
          (emit-coerce code t :int))))
    (when (and shift (not (zero? shift)))
      (.ldc code (int shift)) (.iushr code))
    (when (and mask (not (zero? mask)) (not= mask -1))
      (.ldc code (int mask)) (.iand code))
    (let [sorted-entries (sort-by first (seq imap))
          case-labels (mapv (fn [_] (.newLabel code)) sorted-entries)
          default-label (.newLabel code)
          switch-cases (java.util.ArrayList.)]
      (doseq [[hash-key label] (map vector (mapv first sorted-entries) case-labels)]
        (.add switch-cases (java.lang.classfile.instruction.SwitchCase/of (int hash-key) label)))
      (.lookupswitch code default-label switch-cases)
      (let [branch-exprs (mapv (fn [[_ [_ result-expr]]] result-expr) sorted-entries)
            all-exprs (conj branch-exprs default-expr)
            ;; Only branches that actually reach the merge vote on the result type;
            ;; statically-diverging branches (throw/recur) leave nothing on the stack.
            ;; Require EVERY reaching branch to have a KNOWN, matching primitive type.
            ;; If any is unknown (e.g. a loop, whose result infer-arg-stack-type can't
            ;; predict), fall to :ref and box all primitive branch results so the
            ;; operand stack is uniform at the merge. (Predicting > emitting would
            ;; otherwise leave one branch primitive and another boxed → JVM verifier
            ;; "stack size mismatch".)
            value-exprs (remove statically-diverges? all-exprs)
            inferred-types (mapv #(infer-arg-stack-type % locals) value-exprs)
            uniform-prim? (and (not (:object-result? ctx)) (seq inferred-types)
                               (every? some? inferred-types)
                               (apply = inferred-types)
                               (primitive? (first inferred-types)))
            result-type (if uniform-prim? (first inferred-types) :ref)
            emit-result (fn [t]
                          (cond
                            (diverge? t) nil
                            (= t :void)
                            (if (= result-type :ref)
                              (.aconst_null code)
                              (throw (ex-info "case branch does not produce its predicted value"
                                              {:reason :case-result-type :expected result-type})))
                            (not= t result-type)
                            (if (or (and (= result-type :ref) (primitive? t))
                                    (and (primitive? result-type)
                                         (or (= t :ref)
                                             (and (primitive? t)
                                                  (or (not= result-type :bool)
                                                      (contains? #{:int :bool} t))))))
                              (emit-coerce code t result-type)
                              (throw (ex-info "case branch cannot produce its predicted stack type"
                                              {:reason :case-result-type
                                               :actual t :expected result-type})))))]
        (doseq [[[_ [test-val result-expr]] label] (map vector sorted-entries case-labels)]
          (.labelBinding code label)
          (let [t (emit-result-form code result-expr locals ctx)]
            ;; Prediction selects the merge type, not the actual stack shape.
            ;; A loop may still emit a boxed primitive; reconcile every reaching
            ;; branch (including the default) with the chosen merge type.
            (emit-result t)
            (when-not (diverge? t)
              (.goto_ code after-label))))
        (.labelBinding code default-label)
        (let [t (emit-result-form code default-expr locals ctx)]
          (emit-result t)
          (when-not (diverge? t)
            (.goto_ code after-label)))
        (.labelBinding code after-label)
        result-type))))

(defn- emit-quote
  "Emit bytecode for (quote v) — literal values.
  Handles atoms (nil, keywords, symbols, strings, numbers) natively.
  For complex data structures (vectors, lists, maps), uses RT.readString
  with the pr-str serialization as a general fallback."
  [code args locals ctx]
  (let [v (first args)]
    (cond
      (nil? v)     (do (.aconst_null code) :ref)
      (keyword? v) (let [kw-cd (ClassDesc/of "clojure.lang" "Keyword")
                         str-cd (ClassDesc/ofDescriptor "Ljava/lang/String;")]
                     (if (namespace v)
                       (.ldc code (namespace v))
                       (.aconst_null code))
                     (.ldc code (name v))
                     (.invokestatic code kw-cd "intern"
                                    (MethodTypeDesc/of kw-cd (into-array ClassDesc [str-cd str-cd])))
                     :ref)
      (symbol? v)  (let [sym-cd (ClassDesc/of "clojure.lang" "Symbol")
                         str-cd (ClassDesc/ofDescriptor "Ljava/lang/String;")]
                     (if (namespace v)
                       (.ldc code (namespace v))
                       (.aconst_null code))
                     (.ldc code (name v))
                     (.invokestatic code sym-cd "intern"
                                    (MethodTypeDesc/of sym-cd (into-array ClassDesc [str-cd str-cd])))
                     :ref)
      (string? v)  (do (.ldc code v) :ref)
      (number? v) (emit-numeric-literal code v)
      (true? v)    (do (.getstatic code (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")
                                   "TRUE" (ClassDesc/ofDescriptor "Ljava/lang/Boolean;"))
                       :ref)
      (false? v)   (do (.getstatic code (ClassDesc/ofDescriptor "Ljava/lang/Boolean;")
                                   "FALSE" (ClassDesc/ofDescriptor "Ljava/lang/Boolean;"))
                       :ref)
      ;; Complex data structures: serialize to string, reconstruct at runtime
      ;; via RT.readString. Handles vectors, lists, maps, sets, nested forms.
      :else        (do (.ldc code (pr-str v))
                       (.invokestatic code rt-cd "readString"
                                      (MethodTypeDesc/of obj-cd (into-array ClassDesc
                                                                            [(ClassDesc/ofDescriptor "Ljava/lang/String;")])))
                       :ref))))

(defn- emit-closure
  "Emit bytecode that constructs the function (fn* name? arities...). Returns
  its class desc and the locals it captures, see `emit-anon-fn-class`."
  [code args late locals ctx]
  (let [[self args] (if (symbol? (first args)) [(first args) (rest args)] [nil args])
        arities (if (vector? (first args))
                  [(cons (first args) (rest args))]
                  args)
        free-vars (collect-free-vars arities (dissoc locals self))
        anon-info (emit-anon-fn-class self free-vars late arities ctx)]
    (.new_ code (:class-desc anon-info))
    (.dup code)
    (doseq [[sym info] free-vars]
      (let [{:keys [slot type]} (get locals sym)]
        (case type
          :double (.dload code slot)
          :long   (.lload code slot)
          (:int :bool) (.iload code slot)
          :float  (.fload code slot)
          (.aload code slot))))
    (.invokespecial code (:class-desc anon-info) "<init>"
                    (MethodTypeDesc/of V-cd (into-array ClassDesc (:field-types anon-info))))
    {:class-desc (:class-desc anon-info) :captured (mapv first free-vars)}))

(defn- emit-fn*
  "Emit bytecode for (fn* name? arities...) — function/closure."
  [code args locals ctx]
  (emit-closure code args #{} locals ctx)
  :ref)

(defn- emit-letfn*
  "Emit bytecode for (letfn* [bindings] body...) — mutually recursive local fns.
  Each function is constructed, and then given the other ones it calls."
  [code args locals ctx]
  (let [[bindings & body] args
        pairs (partition 2 bindings)
        fn-locals (reduce
                   (fn [locs [sym _fn-form]]
                     (let [slot (let [s @(:next-slot ctx)]
                                  (swap! (:next-slot ctx) inc) s)]
                       (.aconst_null code)
                       (.astore code slot)
                       (assoc locs sym {:slot slot :type :ref})))
                   locals pairs)
        slot-of (comp :slot fn-locals)
        late (set (map first pairs))
        closures (mapv (fn [[sym fn-form]]
                         (let [closure (emit-closure code (rest (macroexpand-all-preserving fn-form)) late fn-locals ctx)]
                           (.astore code (slot-of sym))
                           (assoc closure :sym sym)))
                       pairs)]
    (doseq [{:keys [sym class-desc captured]} closures, other captured :when (contains? late other)]
      (.aload code (slot-of sym))
      (.checkcast code class-desc)
      (.aload code (slot-of other))
      (.putfield code class-desc (str other) obj-cd))
    (emit-body code body fn-locals ctx)))

(defn- emit-set!
  "Emit bytecode for (set! (. obj field) val) — field mutation."
  [code args locals ctx]
  (let [[target val-form] args]
    (if (and (seq? target) (= '. (first target)))
      (let [[_ obj field-name] target
            field-str (str field-name)
            obj-type (emit-form code obj locals ctx)
            obj-tag  (or (:tag (meta obj))
                         (when (symbol? obj) (:hint (get locals obj))))
            src-ns   (or (:source-ns ctx) *ns*)
            cls      (when obj-tag
                       (or (try (Class/forName (str obj-tag)) (catch Exception _ nil))
                           (when-let [r (ns-resolve src-ns (symbol (str obj-tag)))]
                             (when (class? r) r))))
            cls-cd   (when cls (class-desc-of cls))
            field    (when cls (.getField cls field-str))
            ft       (when field (.getType field))]
        (when cls-cd
          (when (= obj-type :ref) (.checkcast code cls-cd)))
        (let [vt (emit-argument-value code val-form ft locals ctx)]
          (if (and ft cls-cd)
            (let [target-st (class-type->stack ft)]
              (when (not= vt target-st) (emit-coerce code vt target-st))
              (.putfield code cls-cd field-str (class-desc-of ft))
              :void)
            (throw (ex-info (str "Cannot resolve field for set!: " field-str)
                            {:target target})))))
      (throw (ex-info (str "set! only supports field mutation: (set! (. obj field) val)")
                      {:target target})))))

(defn- emit-ftm
  "Emit bytecode for (ftm [params :- Types] body...) — strip annotations, delegate to fn*."
  [code args locals ctx]
  (let [param-vec (first args)
        rest-args (rest args)
        [_ret-type after] (if (= :- (first rest-args))
                            [(second rest-args) (nnext rest-args)]
                            [nil rest-args])
        ;; Strip walker `:raster.walker/source-body <vec>` markers: bytecode emits
        ;; the WALKED (devirtualized) body, never the raw source body (which is kept
        ;; only for AD transparency and contains bare, unqualified deftm calls).
        ;; Loop handles >1 marker if an ftm was walked more than once.
        body (loop [a after]
               (if (= :raster.walker/source-body (first a)) (recur (nnext a)) a))
        plain-params (vec (loop [items (seq param-vec) result []]
                            (if-not items
                              result
                              (let [item (first items)]
                                (if (and (next items) (= :- (second items)))
                                  (recur (nnext (next items)) (conj result item))
                                  (recur (next items) (conj result item)))))))
        fn-form (list* 'fn* (list (cons plain-params body)))]
    (emit-form code fn-form locals ctx)))

(defn- emit-reify*
  "Emit bytecode for (reify* [ifaces] method-forms...) — interface implementation."
  [code args locals ctx]
  (let [iface-syms   (first args)
        method-forms (rest args)
        pseudo-arities (mapv (fn [mf]
                               (let [[_name params & body] mf]
                                 (cons params body)))
                             method-forms)
        free-vars  (collect-free-vars pseudo-arities locals)
        reify-info (emit-reify-class iface-syms method-forms free-vars ctx)]
    (.new_ code (:class-desc reify-info))
    (.dup code)
    (doseq [[sym _info] free-vars]
      (let [{:keys [slot type]} (get locals sym)]
        (case type
          :double (.dload code slot)
          :long   (.lload code slot)
          (:int :bool) (.iload code slot)
          :float  (.fload code slot)
          (.aload code slot))))
    (.invokespecial code (:class-desc reify-info) "<init>"
                    (MethodTypeDesc/of V-cd (into-array ClassDesc (:field-types reify-info))))
    :ref))

(defn- emit-map-literal
  "Emit bytecode for a map literal → RT.mapUniqueKeys(k1,v1,k2,v2,...)."
  [code form locals ctx]
  (let [entries (seq form)
        n (* 2 (count entries))]
    (.ldc code (int n))
    (.anewarray code obj-cd)
    (doseq [[i [k v]] (map-indexed vector entries)]
      (.dup code)
      (.ldc code (int (* 2 i)))
      (emit-object-value code k locals ctx)
      (.aastore code)
      (.dup code)
      (.ldc code (int (inc (* 2 i))))
      (emit-object-value code v locals ctx)
      (.aastore code))
    (.invokestatic code rt-cd "mapUniqueKeys"
                   (MethodTypeDesc/of
                    (ClassDesc/ofDescriptor "Lclojure/lang/IPersistentMap;")
                    (into-array ClassDesc [objarr-cd])))
    :ref))

(def ^:private literal-field "__raster_literals")
(def ^:private literal-getter "__raster_literal")

(defn- emit-source-call-validator! [cb]
  ;; Exactly one checked reference return. Only a failed concrete-class guard
  ;; calls this; no Var lookup, allocation, operand evaluation or invocation.
  (.withMethodBody
   cb source-call-validator (MethodTypeDesc/of ifn-cd (into-array ClassDesc [obj-cd])) (int 0x0009)
   (reify java.util.function.Consumer
     (accept [_ code]
       (.aload code 0)
       (.checkcast code ifn-cd)
       (.areturn code)))))

(defn- emit-literal-pool-accessor! [cb owner]
  (.withField cb literal-field objarr-cd (int 0x004A)) ; private static volatile
  (.withMethodBody
   cb literal-getter (MethodTypeDesc/of obj-cd (into-array ClassDesc [I-cd])) (int 0x0009)
   (reify java.util.function.Consumer
     (accept [_ code]
       (let [ready (.newLabel code)]
         (.getstatic code owner literal-field objarr-cd)
         (.dup code)
         (.ifnonnull code ready)
         (.pop code)
         (.new_ code (ClassDesc/of "java.lang.IllegalStateException"))
         (.dup code)
         (.ldc code "JVM literal owner is not initialized")
         (.invokespecial code (ClassDesc/of "java.lang.IllegalStateException") "<init>"
                         (MethodTypeDesc/of V-cd (into-array ClassDesc [string-cd])))
         (.athrow code)
         (.labelBinding code ready)
         (.iload code 0)
         (.aaload code)
         (.areturn code))))))

(defn- object-literal? [value]
  ;; Only source literal categories; never capture an arbitrary mutable Number
  ;; or an executable as a compiler constant. The pool has artifact lifetime.
  (or (nil? value) (boolean? value) (char? value) (string? value) (keyword? value)
      (contains? #{Long Integer Short Byte Float Double java.math.BigInteger
                   java.math.BigDecimal clojure.lang.BigInt clojure.lang.Ratio}
                 (class value))))

(defn- quoted-object-literal? [value]
  ;; Quote is opaque data, not a serialization request. The owning identity
  ;; pool retains the original collection itself; traversing its contents is
  ;; unnecessary and could execute a lazy producer during compilation.
  (or (object-literal? value) (symbol? value) (coll? value)))

(defn- emit-literal-reference [code value ctx]
  (let [{:keys [owner indices values]} (:literal-owner ctx)]
    (when-not (and owner (instance? java.util.IdentityHashMap indices) values)
      (throw (ex-info "Object literal has no owning compilation"
                      {:reason :unclosed-jvm-literal-owner})))
    (let [index (if (.containsKey ^java.util.IdentityHashMap indices value)
                  (.get ^java.util.IdentityHashMap indices value)
                  (let [index (count @values)]
                    (.put ^java.util.IdentityHashMap indices value index)
                    (swap! values conj value)
                    index))]
      (.ldc code (int index))
      (.invokestatic code owner literal-getter
                     (MethodTypeDesc/of obj-cd (into-array ClassDesc [I-cd])))
      :ref)))

(defn- initialize-literals! [^Class owner values]
  ;; Only the compiler owns this write. A volatile private field publishes the
  ;; complete array; no callable artifact is returned before this succeeds.
  (locking owner
    (let [field (.getDeclaredField owner literal-field)]
      (.setAccessible field true)
      (when (some? (.get field nil))
        (throw (ex-info "JVM literal owner is already initialized"
                        {:reason :jvm-literal-owner-initialized})))
      (.set field nil (object-array values)))))

(defn- emit-bytecode-primitive-completion
  "Use precisely the original bytecode invocation's argument/conversion path.
   Never reinterpret a Clojure source-policy contract as this context."
  [code {:keys [contract operand]} locals ctx]
  (let [carrier (:target-carrier contract)
        original-context (merge (apply dissoc ctx completion/bytecode-operand-context-keys)
                                (:operand-context contract))]
    (emit-primitive-input code operand carrier locals original-context)))

(defn- narrow-class
  "The class of the value in an `int` slot that `expression` leaves."
  ^Class [expression locals]
  (let [cast? '#{byte short char clojure.core/byte clojure.core/short clojure.core/char}
        head (when (seq? expression) (cast? (first expression)))]
    (get {'byte Byte/TYPE 'short Short/TYPE 'char Character/TYPE}
         (cond
           (char? expression) 'char
           (and head (not (contains? locals head)))
           (symbol (name head))
           :else
           (or (:raster.type/tag (meta expression)) (:tag (meta expression)) (:hint (get locals expression))))
         Integer/TYPE)))

(defn- emit-object-value
  "Consume the ORIGINAL operand in Object context. Result-position regions
   retain that context; their tests, initializers and call arguments do not.
   Logical scalar tags do not authorize primitive-return substitution here."
  [code expression locals ctx]
  (let [;; Intermediate Object-return calls can escape through lexical aliases,
        ;; not only at the last expression. Keep their physical source ABI
        ;; throughout this region; logical scalar tags alone do not prove
        ;; those references unobservable. Primitive input conversions still
        ;; belong to their resolved consumers, not this result context.
        ctx (assoc (dissoc ctx :object-result? :void-context :object-call-result?)
                   :preserve-source-call-results? true)
        parts (completion/canonical-parts expression)
        head (when (seq? expression) (first expression))
        t (cond
            (object-literal? expression) (emit-literal-reference code expression ctx)
            (contains? #{'quote 'clojure.core/quote} head)
            (if (and (= 2 (count expression)) (quoted-object-literal? (second expression)))
              (emit-literal-reference code (second expression) ctx)
              (throw (ex-info "Object completion has an unsupported quoted literal"
                              {:reason :unsupported-jvm-object-literal})))
            parts (case (get-in parts [:contract :source-context])
                    :jvm-object-input (emit-object-value code (:operand parts) locals ctx)
                    (:jvm-bytecode-floating-input :jvm-bytecode-integral-input)
                    (emit-bytecode-primitive-completion code parts locals ctx)
                    (throw (ex-info "JVM completion consumer has no input-conversion authority"
                                    {:reason :unsupported-jvm-value-completion :contract (:contract parts)})))
            (contains? #{'let 'let* 'letfn* 'loop* 'do 'if 'try 'case*} head)
            (emit-form code expression locals (assoc ctx :object-result? true))
            (seq? expression)
            (emit-form code expression locals (assoc ctx :object-call-result? true))
            :else (emit-form code expression locals ctx))]
    (cond
      (= :diverge t) :diverge
      (= :void t) (do (.aconst_null code) :ref)
      (= :int t) (emit-exact-box code (class-desc-of (narrow-class expression locals)))
      (primitive? t) (do (emit-box-to-ref code t) :ref)
      :else t)))

(defn- emit-form [code form locals ctx]
  (emit-input code form locals ctx nil))

(defn- emit-input
  "Emit bytecode for a macroexpanded, walked Clojure form.
  code:   CodeBuilder
  form:   the Clojure form (after macroexpand-all)
  consumer: immediate JVM input carrier, never inherited by child expressions.
  Only a direct invocation can absorb the caller's pending conversion.
  locals: {symbol -> {:slot int, :type (:ref :double :long :int)}}
  ctx:    {:class-desc ClassDesc, :element-type symbol,
           :sibling-methods {name-str -> {:method-name str, :method-type MethodTypeDesc}},
           :next-slot (atom int), :loop-label Label, :loop-vars [...],
           :source-ns Namespace (for symbol resolution)}
  Returns :ref :double :long :int :void"
  [code form locals ctx consumer]
  ;; Coerce lazy seqs to proper lists — SIMD codegen may produce lazy seqs
  ;; from map/for that need to be materialized for pattern matching
  (let [form (if (and (seq? form) (not (list? form)))
               (with-meta (apply list form) (meta form))
               form)
        ;; This node's occurrence never leaks into an unannotated child.
        ctx (assoc ctx ::call-occurrence (::call-occurrence (meta form))
                       ::binding-scope-occurrence (::binding-scope-occurrence (meta form))
                       ::reduction-witness (::reduction-witness (meta form))
                       ::reduction-role (::reduction-role (meta form))
                       ::call-expression form)
        ctx (if (::index-proof ctx)
              (let [node (Object.)]
                (swap! (::index-proof ctx) assoc-in [:open node] form)
                (assoc ctx ::index-node node)) ctx)]
    (cond
      ;; --- Atoms ---
      (nil? form)     (do (.aconst_null code) :ref)
      (true? form)    (do (.ldc code (int 1)) :bool)
      (false? form)   (do (.ldc code (int 0)) :bool)
      (number? form)  (retain-primitive-index-route! ctx :literal (emit-numeric-literal code form))
      (char? form)    (if (and consumer (.isPrimitive ^Class consumer))
                        (do (.ldc code (int form)) :int)
                        (emit-literal-reference code form ctx))
      (string? form)  (do (.ldc code form) :ref)
      (keyword? form) (let [kw-cd (ClassDesc/of "clojure.lang" "Keyword")
                            str-cd (ClassDesc/ofDescriptor "Ljava/lang/String;")]
                        (if (namespace form)
                          (.ldc code (namespace form))
                          (.aconst_null code))
                        (.ldc code (name form))
                        (.invokestatic code kw-cd "intern"
                                       (MethodTypeDesc/of kw-cd (into-array ClassDesc [str-cd str-cd])))
                        :ref)

      (symbol? form) (let [type (emit-symbol code form locals ctx)]
                       (when (and (contains? locals form) (contains? #{:int :long} (:type (get locals form))))
                         (retain-primitive-index-route! ctx :local type))
                       type)

      ;; Reserved contexts are interpreted, never called as runtime functions.
      (and (seq? form) (= completion/completion-symbol (first form)))
      (if (completion/canonical-form? form)
        (let [parts (completion/canonical-parts form)]
          (if (carrier/completion-result parts)
            (emit-bytecode-primitive-completion code parts locals ctx)
            (emit-object-value code form locals ctx)))
        (throw (ex-info "Malformed reserved JVM value completion"
                        {:reason :invalid-value-completion :expression form})))

      ;; --- List (special form or function call) ---
      (seq? form)
      (let [[head & args] form
            head-name (when (symbol? head) (name head))]
        (if (keyword? head)
          (emit-keyword-invoke code head args locals ctx)
        ;; .method and .-field sugar: (.method obj args...) → (. obj method args...)
        ;; The walker may not macroexpand these forms, so handle them here.
          (if (and (symbol? head) head-name
                   (.startsWith head-name ".") (not= head-name "."))
            (let [member-sym (symbol (subs head-name 1))]
              (emit-dot-handler code (cons (first args) (cons member-sym (rest args))) locals ctx consumer))

            (case (when (symbol? head) head)

          ;; let*
              let*
              (emit-let*-handler code args locals ctx)

          ;; let — macroexpand to let* (handles destructuring → nth calls)
              let
              (let [expanded (macroexpand-1 (list* 'let args))
                    [_ bindings & body] expanded]
                (emit-let*-handler code (list* bindings body) locals ctx))

          ;; do
              do
              (let [stmts (butlast args)
                    last-form (last args)
                    void-ctx (assoc (dissoc ctx :object-result?) :void-context true)]
                (doseq [s stmts]
                  (let [t (emit-form code s locals void-ctx)]
                    (when-not (#{:void :diverge} t)
                      (if (two-slot? t) (.pop2 code) (.pop code)))))
                (if (seq args)
                  (emit-result-form code last-form locals
                             (if (:void-context ctx) ctx (dissoc ctx :void-context)))
                  :void))

          ;; if — both branches must produce same stack type for verifier
              if
              (emit-if-handler code args locals ctx)

              loop*
              (emit-loop* code args locals ctx)

              recur
              (emit-recur code args locals ctx)

          ;; throw — unconditional transfer, returns :diverge (not :void)
              throw
              (do
                (emit-boxed code (first args) locals ctx)
                (.checkcast code (ClassDesc/of "java.lang" "Throwable"))
                (.athrow code)
                :diverge)

              new
              (emit-new code args locals ctx)

          ;; . (dot) — instance method or field access
              .
              (emit-dot-handler code args locals ctx consumer)

              try
              (emit-try code args locals ctx)

              case*
              (emit-case* code args locals ctx)

              quote
              (emit-quote code args locals ctx)

              fn*
              (emit-fn* code args locals ctx)

              letfn*
              (emit-letfn* code args locals ctx)

              set!
              (emit-set! code args locals ctx)

              ftm
              (emit-ftm code args locals ctx)

          ;; import* — class import at macroexpansion time. No-op in BC.
          ;; May appear qualified as clojure.core/import* after macroexpand-all.
              (import* clojure.core/import*)
              :void

              reify*
              (emit-reify* code args locals ctx)

          ;; var — (var x) returns the Var itself
              var
              (let [sym (first args)
                    v   (ns-resolve (or (:source-ns ctx) *ns*) sym)]
                (if (and v (var? v))
                  (do (emit-var-constant! code (str (.name (.ns ^clojure.lang.Var v))) (str (.sym ^clojure.lang.Var v)))
                      :ref)
                  (throw (ex-info (str "Cannot resolve var: " sym)
                                  {:symbol sym}))))

          ;; Default: function call dispatch
              (emit-fn-call code head head-name args locals ctx consumer))
        ;; close the (if (.startsWith ...) and (if (keyword? head) ...) from above
            )))

      ;; --- Vector literal → RT.vector(elements...) ---
      (vector? form)
      (let [n (count form)]
        ;; Create Object array, populate, call RT.vector
        (.ldc code (int n))
        (.anewarray code obj-cd)
        (doseq [[i elem] (map-indexed vector form)]
          (.dup code)
          (.ldc code (int i))
          (emit-object-value code elem locals ctx)
          (.aastore code))
        (.invokestatic code rt-cd "vector"
                       (MethodTypeDesc/of
                        (ClassDesc/ofDescriptor "Lclojure/lang/IPersistentVector;")
                        (into-array ClassDesc [objarr-cd])))
        :ref)

      (map? form) (emit-map-literal code form locals ctx)

      ;; --- Set literal → RT.set(elements...) ---
      (set? form)
      (let [elems (seq form)
            n (count elems)]
        (.ldc code (int n))
        (.anewarray code obj-cd)
        (doseq [[i elem] (map-indexed vector elems)]
          (.dup code)
          (.ldc code (int i))
          (emit-object-value code elem locals ctx)
          (.aastore code))
        (.invokestatic code rt-cd "set"
                       (MethodTypeDesc/of
                        (ClassDesc/ofDescriptor "Lclojure/lang/IPersistentSet;")
                        (into-array ClassDesc [objarr-cd])))
        :ref)

      ;; --- Anything else ---
      :else
      (throw (ex-info (str "Unknown form type in bytecode: " (type form) " " (pr-str form))
                      {:form form})))))

;; ================================================================
;; scan-deftm-refs — discover deftm vars referenced in walked code
;; ================================================================

(defn- no-inline-deftm?
  "Check if a deftm var or its dispatch parent has ^:no-inline.
  Delegates to the single source of truth (dispatch/no-inline?)."
  [v]
  (dispatch/no-inline? v))

(defn- scan-deftm-inputs
  "Walk forms to retain referenced deftm Vars and their actual lookup sites.
  Handles both direct calls (ns/fn args...) and .invk forms
  (.invk ^IFace ns/fn-impl args...)."
  [forms source-ns]
  (let [refs (atom #{})]
    (letfn [(scan [form]
              (cond
                ;; Quoted bodies are data, not additional compilation inputs.
                ;; Traversing them can even realize a quoted lazy sequence.
                (and (seq? form) (contains? #{'quote 'clojure.core/quote} (first form))) nil
                (and (seq? form) (symbol? (first form)))
                (let [h (first form)]
                  (if (= h '.invk)
                    ;; .invk form: extract deftm var from -impl symbol
                    (when-let [impl-sym (second form)]
                      (when (and (symbol? impl-sym) (namespace impl-sym)
                                 (.endsWith (name impl-sym) "-impl"))
                        (let [base-name (subs (name impl-sym) 0 (- (count (name impl-sym)) 5))
                              base-sym (symbol (namespace impl-sym) base-name)]
                          (when-let [v (try (ns-resolve source-ns base-sym) (catch Exception _ nil))]
                            (when (and (var? v)
                                       (:raster.core/deftm (meta v))
                                       (not (no-inline-deftm? v)))
                              (swap! refs conj {:var v :lookup [source-ns base-sym]})))))
                      (doseq [f (drop 2 form)] (scan f)))
                    ;; Normal call
                    (do (when-let [v (try (ns-resolve source-ns h) (catch Exception _ nil))]
                          (when (and (var? v)
                                     (:raster.core/deftm (meta v))
                                     (not (no-inline-deftm? v)))
                            (swap! refs conj {:var v :lookup [source-ns h]})))
                        (doseq [f (rest form)] (scan f)))))
                (seq? form) (doseq [f form] (scan f))
                (vector? form) (doseq [f form] (scan f))
                :else nil))]
      (doseq [f forms] (scan f)))
    @refs))

(defn- scan-deftm-refs
  "Project the emitter's reference discovery onto its static sibling Var set."
  [forms source-ns]
  (into #{} (map :var) (scan-deftm-inputs forms source-ns)))

;; ================================================================
;; Retained method inputs
;; ================================================================

(defn ^:no-doc emission-input-snapshots
  "Observe retained global deftm inputs before emitting static/sibling methods.
   Reuse the emitter's reference discovery; do not invent another callee table.
   Traversal never invokes or materializes a numerical body. A missing walked
   body can be filled by emission itself, which then invalidates this snapshot
   and requires a fresh original emission before paired re-emission is admitted."
  [walked-body source-ns]
  (loop [pending (seq (scan-deftm-inputs walked-body source-ns)) observations {}]
    (if-let [{v :var lookup :lookup} (first pending)]
      (if (contains? observations v)
        (recur (next pending) (update-in observations [v :lookups] conj lookup))
        (let [snapshot (assoc (me/emission-definition-snapshot v) :lookups #{lookup})
              metadata (:metadata snapshot)
              body (:raster.core/deftm-walked-body metadata)
              nested (when body (scan-deftm-inputs body (or (:ns metadata) source-ns)))]
          (recur (concat (next pending) nested) (assoc observations v snapshot))))
      (mapv observations (sort-by str (keys observations))))))

(defn- physical-tag [source-ns tag]
  ;; External subtype registrations imply no JVM interface implementation.
  (if (and (symbol? tag)
           (types/abstract-dispatch?
            (types/resolve-type-reference-symbol (or source-ns *ns*) tag false)))
    'Object tag))

;; ================================================================
;; compile-specialized-class!
;; ================================================================

(defn compile-specialized-class!
  "Compile multiple specialized functions into a single class with static methods.
  Each function becomes a static method. Calls between them use invokestatic.
  Bodies are macroexpand-all'd before bytecode emission.

  Auto-discovers deftm vars referenced in walked bodies and compiles them as
  typed static methods in the same class. HotSpot decides whether to
  inline each static call using the compiled code and runtime profile.

  fn-specs: [{:name sym, :params [...], :walked-body [...], :element-type sym,
              :source-ns Namespace (for symbol resolution)}]

  Returns {:class Class, :methods {fn-name -> Method}}. The requested class name
  is a diagnostic prefix: each actual owner has a fresh binary name. Runtime
  literal references are owner-private captures, not reconstructible from bytes
  alone. All emitted children share that owner's actual compilation loader."
  [class-name fn-specs]
  (when-let [reserved (some #(when (contains? #{literal-getter source-call-validator} (str (:name %)))
                              (str (:name %))) fn-specs)]
    (throw (ex-info "JVM method name is reserved for compiler-owned reference support"
                    {:reason :reserved-jvm-method-name :method reserved})))
  (binding [me/*compilation-classloader* (compilation-loader)]
  (let [class-name (str class-name "$Owner_" (clojure.lang.RT/nextID))
        cf         (clojure-classfile)
        dot-idx    (.lastIndexOf ^String class-name (int \.))
        pkg        (subs class-name 0 dot-idx)
        simple     (subs class-name (inc dot-idx))
        class-desc (ClassDesc/of pkg simple)
        literal-owner {:owner class-desc :indices (java.util.IdentityHashMap.) :values (atom [])
                       :needs-source-call-validator? (atom false)}
        ;; Erase logical interface parameters before choosing descriptors
        ;; and emitting entry casts, including helper and sibling methods.
        fn-specs (mapv (fn [{:keys [source-ns] :as spec}]
                         (update spec :params
                                 (fn [ps] (mapv #(if (and (symbol? %) (:tag (meta %)))
                                                  (vary-meta % update :tag (partial physical-tag source-ns))
                                                  %) ps))))
                       fn-specs)
        ;; Build method type descriptors for fn-specs
        ;; Handle both symbol params and destructuring vectors
        ;; Detect ^double/^long hints to generate primitive param types
        method-specs (mapv (fn [{:keys [name params return-tag]}]
                             (let [method-name (clojure.lang.Compiler/munge (str name))
                                   ;; Each param is either a symbol or a vector (destructuring)
                                   ;; Both become a single method param
                                   method-params (filterv #(or (symbol? %) (vector? %)) params)
                                   param-jvm-infos (mapv (fn [p]
                                                           (if (symbol? p)
                                                             (carrier/specialized-info (:tag (meta p)))
                                                             ;; destructuring vector → Object
                                                             {:class-desc obj-cd :stack-type :ref}))
                                                         method-params)
                                   param-descs (mapv :class-desc param-jvm-infos)
                                   param-stack-types (mapv :stack-type param-jvm-infos)
                                   ret-jvm (carrier/specialized-info return-tag)
                                   ret-cd (:class-desc ret-jvm)
                                   ret-st (:stack-type ret-jvm)
                                   mt (MethodTypeDesc/of ret-cd
                                                         (into-array ClassDesc param-descs))]
                               {:name name
                                :method-name method-name
                                :method-type mt
                                :params method-params
                                :param-infos param-jvm-infos
                                :param-descs param-descs
                                :param-reference-classes
                                (mapv #(when (= :ref (:stack-type %)) (:class %)) param-jvm-infos)
                                :param-stack-types param-stack-types
                                :return-stack-type ret-st}))
                           fn-specs)
        sibling-methods (into {} (map (fn [ms] [(str (:name ms)) (assoc ms :owner class-desc)]) method-specs))
        ;; Auto-discover deftm vars referenced in fn-spec bodies
        deftm-refs (into #{} (mapcat (fn [{:keys [walked-body source-ns]}]
                                      (scan-deftm-refs walked-body (or source-ns *ns*)))) fn-specs)
        names (invocation/sibling-names deftm-refs (into #{literal-getter source-call-validator}
                                                        (map :method-name) method-specs))
        deftm-method-specs (mapv
                            (fn [v]
                              (let [m (meta v)
                                    deftm-ns (or (:ns m) *ns*)
                                    deftm-params (:raster.core/deftm-params m)
                                    deftm-tags (mapv (partial physical-tag deftm-ns) (:raster.core/deftm-tags m))
                                    return-tag (:raster.core/return-tag m)
                                    param-infos (mapv #(carrier/deftm-info % deftm-ns) deftm-tags)
                                    return-info (carrier/deftm-info (or return-tag 'Object) deftm-ns)
                                    param-cds (mapv :class-desc param-infos)
                                    mt (MethodTypeDesc/of (:class-desc return-info)
                                                          (into-array ClassDesc param-cds))
                                ;; Qualify symbols in the walked body using the deftm's source ns
                                    param-set (set (map #(if (symbol? %) % (symbol (name %))) deftm-params))
                                    original-body ((requiring-resolve 'raster.core/ensure-walked-body!) v)
                                    qualified-wb (mapv #(inf/qualify-body-symbols % deftm-ns param-set)
                                                       original-body)]
                                {:source-var v :original-body original-body
                                 :owner class-desc :method-name (names v)
                                 :method-type mt
                                 :params deftm-params
                                 :tags deftm-tags
                                 :return-tag return-tag
                                 :param-infos param-infos
                                 :return-info return-info
                                 :return-stack-type (:stack-type return-info)
                                 :walked-body qualified-wb
                                 :source-ns deftm-ns}))
                            (sort-by str deftm-refs))
        typed-sibling-methods (into {} (map (juxt :source-var identity)) deftm-method-specs)
        source-file (or (:source-file (first fn-specs))
                        (when-let [ns-obj (:source-ns (first fn-specs))]
                          (some-> ns-obj str
                                  (.replace "." "/")
                                  (str ".clj")))
                        "compiled.clj")
        bytes (.build cf class-desc
                      (reify java.util.function.Consumer
                        (accept [_ cb]
                          (.withFlags cb (int 0x0011))  ;; PUBLIC + FINAL
                          (.withVersion cb (ClassFile/latestMajorVersion) (ClassFile/latestMinorVersion))
                          (emit-literal-pool-accessor! cb class-desc)
                          ;; SourceFile — shows filename in stack traces
                          (let [^java.lang.classfile.ClassBuilder cb cb]
                            (.with cb ^java.lang.classfile.ClassElement
                                   (SourceFileAttribute/of (str source-file))))
                    ;; Emit fn-spec methods (with typed params)
                          (doseq [[{:keys [method-name method-type params param-descs param-stack-types param-reference-classes
                                           return-stack-type]}
                                   {:keys [walked-body element-type source-ns]
                                    input-port-layout ::input-port-layout
                                    body-input-context ::body-input-context
                                    expected-body-type ::expected-body-type
                                    int-completion ::int-completion}]
                                  (map vector method-specs fn-specs)]
                            (.withMethodBody cb method-name method-type
                                             (int 0x0009)  ;; PUBLIC + STATIC
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                                 (let [;; JVM params occupy slots with double/long taking 2 slots.
                                  ;; Compute slot assignments respecting primitive widths.
                                                       slot-assignments (loop [idx 0, slot 0, acc []]
                                                                          (if (>= idx (count params))
                                                                            acc
                                                                            (let [st (nth param-stack-types idx :ref)
                                                                                  width (if (two-slot? st) 2 1)]
                                                                              (recur (inc idx) (+ slot width)
                                                                                     (conj acc {:slot slot :stack-type st})))))
                                  ;; Destructured elements go into slots after all params
                                                       next-slot (atom (if (seq slot-assignments)
                                                                         (+ (:slot (last slot-assignments))
                                                                            (let [st (:stack-type (last slot-assignments))]
                                                                              (if (two-slot? st) 2 1)))
                                                                         0))
                                                       locals (reduce
                                                               (fn [locs [idx p]]
                                                                 (let [{:keys [slot stack-type]} (nth slot-assignments idx)]
                                                                   (if (symbol? p)
                                                                     (let [tag (:tag (meta p))
                                                                       ;; Checkcast ref params with known types at entry.
                                                                       ;; Skip IFn__ types — the .invk handler has its own
                                                                       ;; instanceof guard for typed/untyped callers.
                                                                           checked-reference (when (and (= stack-type :ref) tag
                                                                                  (not (contains? #{'Object 'doubles 'floats
                                                                                                    'longs 'ints 'objects} tag))
                                                                                  (not (typed-interface? tag)))
                                                                         (let [cls (or (try (Class/forName (str tag))
                                                                                            (catch Exception _ nil))
                                                                                       (when-let [r (ns-resolve
                                                                                                     (or source-ns *ns*)
                                                                                                     (symbol (str tag)))]
                                                                                         (when (class? r) r)))]
                                                                           (when cls
                                                                             (.aload code slot)
                                                                             (.checkcast code (class-desc-of cls))
                                                                             (.astore code slot)
                                                                             cls)))]
                                                                       (assoc locs p {:slot slot :type stack-type
                                                                                      :hint (when (#{:ref :int} stack-type) tag)
                                                                                      :reference-class (or checked-reference (nth param-reference-classes idx))
                                                                                      ;; Verified only for non-Object, non-IFn__ ref types
                                                                                      ;; (Object needs checkcast to array type for aget)
                                                                                      :verified (boolean (and (= stack-type :ref) tag
                                                                                                              (not= tag 'Object)
                                                                                                              (not (typed-interface? tag))))}))
                                                 ;; Vector destructuring: p is [t0 tf ...]
                                                 ;; The JVM param at slot is Object (a seq/vector)
                                                 ;; Generate RT.nth calls to extract elements
                                                                     (reduce
                                                                      (fn [locs2 [i sym]]
                                                                        (let [s (int @next-slot)]
                                                                          (swap! next-slot inc)
                                                       ;; Emit: local_s = RT.nth(param_slot, i)
                                                                          (.aload code slot)
                                                                          (.ldc code (int i))
                                                                          (.invokestatic code rt-cd "nth"
                                                                                         (MethodTypeDesc/of obj-cd
                                                                                                            (into-array ClassDesc [obj-cd I-cd])))
                                                                          (.astore code s)
                                                                          (assoc locs2 sym {:slot s :type :ref})))
                                                                      locs
                                                                      (map-indexed vector p)))))
                                                               {} (map-indexed vector params))
                                                       ;; An outlined original input has a physical ABI
                                                       ;; distinct from its logical tangent declarations.
                                                       ;; Rebase slots; never reuse the parent's slot numbers
                                                       ;; or turn an Object port into a primitive by its hint.
                                                       locals
                                                       (if-not input-port-layout locals
                                                         (let [reference-classes (zipmap params param-reference-classes)]
                                                           (when-not (= (set params) (set (keys input-port-layout)))
                                                             (throw (ex-info "Outlined input has an open lexical ABI"
                                                                             {:reason :open-bytecode-input-ports})))
                                                           (reduce-kv
                                                            (fn [result parameter original]
                                                              (when-not (= (:type original) (get-in result [parameter :type]))
                                                                (throw (ex-info "Outlined input changed a physical port"
                                                                                {:reason :bytecode-input-port-carrier
                                                                                 :parameter parameter})))
                                                              (when (and (= :ref (:type original))
                                                                         (not (identical? (or (:reference-class original) Object)
                                                                                          (get reference-classes parameter))))
                                                                (throw (ex-info "Outlined input changed a verifier reference carrier"
                                                                                {:reason :bytecode-input-reference-carrier
                                                                                 :parameter parameter})))
                                                              (update result parameter merge
                                                                      (select-keys original [:hint :verified :reference-class])))
                                                            locals input-port-layout)))
                                                       ctx {:class-desc       class-desc
                                                            :literal-owner literal-owner
                                                            :object-result? (= :ref return-stack-type)
                                                            :element-type     element-type
                                                            :sibling-methods  sibling-methods
                                                            :typed-sibling-methods typed-sibling-methods
                                                            :next-slot        next-slot
                                                            :source-ns        source-ns}
                                                       ctx (merge ctx body-input-context)
                                                       expanded-body (binding [*ns* source-ns]
                                                                       (placed-tries (mapv (comp pre-expand-par-forms materialize-form macroexpand-all-preserving desugar-invk pre-expand-par-forms) walked-body)))
                                                       _ (when-let [token (::body-occurrence (meta walked-body))]
                                                           (when me/*emission-inputs*
                                                             (swap! me/*emission-inputs* update :body-contexts
                                                                    (fn [contexts]
                                                                      (if (contains? contexts token)
                                                                        (assoc contexts token {:status :ambiguous})
                                                                        (assoc contexts token {:status :known :body walked-body
                                                                                              :locals locals
                                                                                              :return-stack-type return-stack-type
                                                                                              :result-context (completion/bytecode-operand-context ctx)}))))))
                                                       ret-type (emit-body code expanded-body locals ctx)
                                                       _ (when-let [token (::body-occurrence (meta walked-body))]
                                                           (when me/*emission-inputs*
                                                             (swap! me/*emission-inputs* update-in [:body-contexts token]
                                                                    (fn [record]
                                                                      (if (and (= :known (:status record))
                                                                               (identical? walked-body (:body record)))
                                                                        (assoc record :emitted-result-type ret-type)
                                                                        record)))))
                                                       _ (when (and expected-body-type (not= expected-body-type ret-type))
                                                           (throw (ex-info "Outlined operand changed its emitted carrier"
                                                                           {:reason :bytecode-input-result-carrier
                                                                            :expected expected-body-type :actual ret-type})))]
                              ;; Return according to method signature type
                                                   (when-not (#{:void :diverge} ret-type)
                                                     (case return-stack-type
                                                       ;; void method, value-producing body: discard + RETURN
                                                       :void (do (if (two-slot? ret-type) (.pop2 code) (.pop code))
                                                                 (.return_ code))
                                                       :double (do (when (not= ret-type :double)
                                                                     (emit-coerce code ret-type :double))
                                                                   (.dreturn code))
                                                       :long   (do (when (not= ret-type :long)
                                                                     (emit-coerce code ret-type :long))
                                                                   (.lreturn code))
                                                       (:int :bool) (do (if int-completion
                                                                          (emit-checked-integral code ret-type :int)
                                                                          (when (not= ret-type return-stack-type)
                                                                            (emit-coerce code ret-type return-stack-type)))
                                                                        (.ireturn code))
                                                       :float  (do (when (not= ret-type :float)
                                                                     (emit-coerce code ret-type :float))
                                                                   (.freturn code))
                                  ;; :ref or default — box primitives, checkcast typed return, areturn
                                                       (do (case ret-type
                                                             :ref    nil
                                                             :double (.invokestatic code dbl-box-cd "valueOf"
                                                                                    (MethodTypeDesc/of dbl-box-cd (into-array ClassDesc [D-cd])))
                                                             :float  (.invokestatic code flt-box-cd "valueOf"
                                                                                    (MethodTypeDesc/of flt-box-cd (into-array ClassDesc [F-cd])))
                                                             (:int :bool) (emit-box-to-ref code ret-type)
                                                             :long   (.invokestatic code long-box-cd "valueOf"
                                                                                    (MethodTypeDesc/of long-box-cd (into-array ClassDesc [J-cd])))
                                                             :void   (.aconst_null code))
                                                           ;; Checkcast when method declares typed ref return
                                                           ;; (e.g. Dual) but stack has generic Object
                                                           (let [ret-cd (.returnType ^MethodTypeDesc method-type)]
                                                             (when (and (not (.equals ^ClassDesc ret-cd obj-cd))
                                                                        (= ret-type :ref))
                                                               (.checkcast code ret-cd)))
                                                           (.areturn code))))
                                                   (when (= ret-type :void)
                                                     (case return-stack-type
                                                       :void (.return_ code)
                                                       ;; void body but ref-returning method: null
                                                       (:double :long :int :bool :float)
                                                       (throw (ex-info "void body for primitive-returning method"
                                                                       {:method method-name
                                                                        :return-stack-type return-stack-type}))
                                                       (do (.aconst_null code) (.areturn code)))))))))
                    ;; Emit typed deftm methods as same-class siblings
                          (doseq [{:keys [method-name method-type params tags param-infos
                                          return-info walked-body source-ns]} deftm-method-specs]
                            (.withMethodBody cb method-name method-type
                                             (int 0x0009)  ;; PUBLIC + STATIC
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                                 (let [next-slot (atom 0)
                                                       locals (reduce
                                                               (fn [locs [p info tag]]
                                                                 (let [slot (int @next-slot)
                                                                       st (:stack-type info)]
                                                                   (swap! next-slot + (if (two-slot? st) 2 1))
                                                                   ;; Checkcast ref params at entry.
                                                                   ;; Skip IFn__ types — handled by instanceof guard in .invk
                                                                   (when (and (= st :ref) tag
                                                                              (not= tag 'Object)
                                                                              (not (typed-interface? tag)))
                                                                     (let [cls (or (try (Class/forName (str tag))
                                                                                        (catch Exception _ nil))
                                                                                   (when-let [r (ns-resolve
                                                                                                 (or source-ns *ns*)
                                                                                                 (symbol (str tag)))]
                                                                                     (when (class? r) r)))]
                                                                       (when cls
                                                                         (.aload code slot)
                                                                         (.checkcast code (class-desc-of cls))
                                                                         (.astore code slot))))
                                                                   (assoc locs p {:slot slot :type st
                                                                                  :hint (when (#{:ref :int} st) tag)
                                                                                  :reference-class (when (= st :ref) (:class info))
                                                                                  :verified (boolean (and (= st :ref) tag
                                                                                                          (not= tag 'Object)
                                                                                                          (not (typed-interface? tag))))})))
                                                               {} (map vector params param-infos tags))
                                                       ctx {:class-desc class-desc
                                                            :literal-owner literal-owner
                                                            :object-result? (= :ref (:stack-type return-info))
                                                            :next-slot  next-slot
                                                            :source-ns  source-ns
                                                            :typed-sibling-methods typed-sibling-methods}
                                                       expanded-body (binding [*ns* source-ns]
                                                                       (placed-tries (mapv (comp pre-expand-par-forms materialize-form macroexpand-all-preserving desugar-invk pre-expand-par-forms) walked-body)))
                                                       ret-type (emit-body code expanded-body locals ctx)
                                                       target-st (:stack-type return-info)
                                                       ret-cd (:class-desc return-info)]
                                                   (when-not (#{:void :diverge} ret-type)
                                                     (when (not= ret-type target-st)
                                                       (emit-coerce code ret-type target-st))
                                                     ;; Checkcast when method declares typed reference return
                                                     ;; (e.g. Dual) but body returns generic Object
                                                     (when (and (= target-st :ref)
                                                                (= ret-type :ref)
                                                                ret-cd
                                                                (not (.equals ^ClassDesc ret-cd obj-cd)))
                                                       (.checkcast code ret-cd))
                                                     (case target-st
                                                       :double (.dreturn code) :long (.lreturn code)
                                                       (:int :bool) (.ireturn code) :float (.freturn code)
                                                       :void (.return_ code)
                                                       :ref (.areturn code)))
                                                   (when (= ret-type :void)
                                                     (.return_ code)))))))
                          (when @(:needs-source-call-validator? literal-owner)
                            (emit-source-call-validator! cb)))))
        ;; Verify bytecode before loading
        _ (try (.verify (java.lang.classfile.ClassFile/of) bytes)
               (catch Exception e
                 (println "WARNING: Bytecode verification failed for" class-name ":" (.getMessage e))))
        _ (when-let [dir (System/getProperty "raster.debug.dump-class-dir")]
            (let [safe-name (clojure.string/replace class-name "." "_")
                  path (str dir "/" safe-name ".class")]
              (java.nio.file.Files/write
               (java.nio.file.Paths/get path (into-array String []))
               bytes
               (into-array java.nio.file.OpenOption []))
              (binding [*out* *err*]
                (println "[dump-class]" class-name "->" path))))
        loader (compilation-loader)
        cls (.defineClass loader class-name bytes nil)
        _ (initialize-literals! cls @(:values literal-owner))
        methods (into {} (map (fn [ms]
                              [(:name ms)
                               (first (filter #(= (.getName %) (:method-name ms))
                                              (.getMethods cls)))])
                            method-specs))
        _ (when me/*emission-inputs*
            (doseq [spec fn-specs
                    :let [body (:walked-body spec)
                          token (::body-occurrence (meta body))
                          method (get methods (:name spec))]
                    :when token]
              (swap! me/*emission-inputs* update-in [:body-contexts token]
                     (fn [record]
                       (if (and (= :known (:status record))
                                (identical? body (:body record)))
                         (assoc record :method method
                                :return-descriptor (.descriptorString
                                                    (.getReturnType ^java.lang.reflect.Method method)))
                         record)))))]
    {:class cls :bytes bytes :methods methods})))

;; ================================================================
;; deftm bytecode compilation
;; ================================================================
;;
;; Compiles arbitrary deftm bodies to typed JVM static methods.
;; Called on-demand when the bytecode compiler encounters a deftm
;; call with a complex body (not a single Java static call).

(defn compile-deftm-method!
  "Compile a deftm body to a typed JVM static method.
  Delegates to compile-specialized-class! with a single fn-spec,
  ensuring one code path for param handling, body expansion, and return coercion.
  Returns {:class Class, :method Method, :class-desc ClassDesc,
           :method-type MethodTypeDesc, :return-stack-type keyword}"
  [class-name method-name params tags return-tag walked-body source-ns]
  (let [;; Build fn-spec with tagged params
        tagged-params (mapv (fn [p t] (vary-meta p assoc :tag t)) params tags)
        spec {:name (symbol method-name)
              :params tagged-params
              :return-tag (or return-tag 'Object)
              :walked-body walked-body
              :source-ns source-ns}
        result (compile-specialized-class! class-name [spec])
        method-sym (symbol method-name)
        method (get (:methods result) method-sym)
        ;; Report the descriptor actually emitted, including erased parameters.
        mt (carrier/method-desc method)]
    {:class (:class result)
     :method method
     :class-desc (class-desc-of (:class result))
     :method-type mt
     :return-stack-type (class-type->stack (.getReturnType ^java.lang.reflect.Method method))
     :bytes (:bytes result)}))

(defn- fresh-input-method-name
  "A generated method must not capture a source callee named `input` (or a
   predictable generated name). Include qualified names and lexical binders;
   free-variable analysis alone omits both relevant classes of collision."
  [spec]
  (let [nodes (tree-seq
               #(and (coll? %)
                     (not (and (seq? %) (contains? #{'quote 'clojure.core/quote} (first %)))))
               #(if-let [parts (completion/canonical-parts %)] [(:operand parts)] (seq %))
               [(:params spec) (:walked-body spec)])
        used (into #{} (keep #(when (symbol? %) (name %))) nodes)]
    (loop [candidate (gensym "__raster_input_")]
      (if (contains? used (name candidate))
        (recur (gensym "__raster_input_"))
        candidate))))

(defn- compile-owned-input-region
  "Shared physical ABI, guarded compilation and invocation for owned operands.
   The caller owns the operand occurrence and its exact completion recipe."
  [emission input carrier spec-options guard]
    ;; Historical source guards authenticate the ORIGINAL class, not recompiling
    ;; its operands without its same-class method environment. Never silently
    ;; rebind an original sibling call to an unchanged same-named global.
    (when-not (boolean? (:unretained-sibling-calls? input))
      (throw (ex-info "Input outlining lacks original method dependency closure"
                      {:reason :unowned-bytecode-input-dependencies})))
    (when (:unretained-sibling-calls? input)
      (throw (ex-info "Input outlining needs the original method-local callees"
                      {:reason :unsupported-bytecode-input-callees})))
    (let [ports (:ports input)
          parameters (mapv key (sort-by (comp :slot val) ports))
          physical-parameters
          (mapv (fn [parameter]
                  (let [tag (case (get-in ports [parameter :type])
                              :double 'double :float 'float :long 'long
                              :int 'int :bool 'boolean
                              :ref (or (get-in ports [parameter :reference-class])
                                       (when-not (get-in ports [parameter :verified]) Object)
                                       (throw (ex-info "Input region lacks its original verifier carrier"
                                                       {:reason :bytecode-input-reference-carrier
                                                        :parameter parameter})))
                              (throw (ex-info "Input region has an unsupported physical port"
                                              {:reason :bytecode-input-port-carrier
                                               :parameter parameter})))]
                    (with-meta parameter (assoc (meta parameter) :tag tag)))) parameters)
          spec (merge {:params physical-parameters
                       :source-ns (:source-ns emission) ::input-port-layout ports} spec-options)
          method-name (fresh-input-method-name spec)
          spec (assoc spec :name method-name)
          _ (guard)
          result (binding [me/*compilation-classloader*
                           (.getClassLoader (class (:implementation emission)))]
                   (compile-specialized-class! "raster.compiled.InvocationInput" [spec]))
          compiled-method (get-in result [:methods method-name])
          actual-classes (vec (.getParameterTypes ^java.lang.reflect.Method compiled-method))
          _ (when-not (and (= (count parameters) (count actual-classes))
                           (every? true?
                                   (map (fn [parameter ^Class actual]
                                          (let [port (get ports parameter)]
                                            (and (= (:type port) (class-type->stack actual))
                                                 (or (not= :ref (:type port))
                                                     (identical? (or (:reference-class port) Object) actual)))))
                                        parameters actual-classes))
                           (identical? carrier (.getReturnType ^java.lang.reflect.Method compiled-method)))
              (throw (ex-info "Outlined input resolved a different runtime ABI"
                              {:reason :bytecode-input-method-carrier})))
          _ (guard)]
      {:kind :owned-bytecode-input-region :parameters parameters :physical-ports ports
       :input input :spec spec :method compiled-method
       :guard guard
       :invoke (fn [& arguments]
                 (guard)
                 (let [value (try
                               (.invoke ^java.lang.reflect.Method compiled-method nil (object-array arguments))
                               (catch java.lang.reflect.InvocationTargetException e
                                 (throw (.getCause e))))]
                   (guard)
                   value))}))

(defn ^:no-doc compile-invocation-input-region
  "Outline one original completed FP or Int/Long input through its bytecode emitter.
   Physical ports and historical guards are preserved; this is not portable
   source, a derivative rule or permission to flatten the region."
  [emission original input-index]
  (let [record (retained-invocation-context emission original)
        input (when (and record (integer? input-index)
                         (<= 0 input-index) (< input-index (count (:inputs record))))
                (nth (:inputs record) input-index))]
    (when-not input
      (throw (ex-info "Input outlining requires an original owned invocation occurrence"
                      {:reason :unowned-bytecode-input-region :input-index input-index})))
    (let [^java.lang.reflect.Method method (:method record)
          carrier (nth (vec (.getParameterTypes method)) input-index)
          contract (if (contains? #{Integer/TYPE Long/TYPE} carrier)
                     (completion/bytecode-integral-input-contract carrier (:context input))
                     (completion/bytecode-floating-input-contract carrier (:context input)))
          guard (fn []
                  (when-not (identical? record (retained-invocation-context emission original))
                    (throw (ex-info "Input region lost its owning invocation"
                                    {:reason :unowned-bytecode-input-region}))))]
      (assoc (compile-owned-input-region
              emission input carrier
              {:return-tag (symbol (.getName ^Class carrier))
               :walked-body [(completion/complete-value contract (:operand input))]
               :element-type (:element-type record)} guard)
             :input-contract contract))))

(defn- compile-int-input-region
  [emission input input-type element-type guard]
  (compile-owned-input-region
   emission input Integer/TYPE
   {:return-tag 'int :walked-body [(:operand input)]
    :element-type element-type
    ::int-completion (:completion input)
    ::body-input-context (:context input) ::expected-body-type input-type} guard))

(defn ^:no-doc compile-array-index-region
  "Outline the evaluated index with its original checked Int completion.
   Activity belongs to the AD caller. The read stays outside this region."
  [emission original]
  (let [record (retained-array-read emission original)]
    (when-not (= :checked-int (get-in record [:input :completion]))
      (throw (ex-info "Index outlining requires an original owned array read"
                      {:reason :unowned-bytecode-array-index-region})))
    (let [input (:input record)
          guard (fn []
                  (when-not (identical? record (retained-array-read emission original))
                    (throw (ex-info "Index region lost its owning array read"
                                    {:reason :unowned-bytecode-array-index-region}))))]
      (compile-int-input-region emission input (:type input) (:element-type record) guard))))

(defn ^:no-doc compile-array-count-region
  "Outline the actual count input and checked Int completion of an owned newarray.
   The allocation remains outside this region. There is no count purity, replay,
   movement, activity or successful-allocation permission in this projection."
  [emission original]
  (let [record (retained-zero-array-allocation emission original)]
    (when-not record
      (throw (ex-info "Count outlining requires an original zero-array allocation"
                      {:reason :unowned-bytecode-array-count-region})))
    (let [input (:count record)
          guard (fn []
                  (when-not (identical? record (retained-zero-array-allocation emission original))
                    (throw (ex-info "Count region lost its owning array allocation"
                                    {:reason :unowned-bytecode-array-count-region}))))]
      (compile-int-input-region emission input (:input-type input) (:element-type record) guard))))

(def ^:dynamic *compiling-deftms*
  "Set of deftm var symbols currently being compiled, for cycle detection."
  #{})

(defn- compile-and-cache-deftm!
  "Emit static code with actual historical input lineage, then cache it.
   Lazy child compilation can change input metadata. Retry that materialization
   boundary, never bless the first emission using fresh post-hoc snapshots."
  [deftm-var]
  (let [var-sym (symbol (str (ns-name (:ns (meta deftm-var)))) (str (:name (meta deftm-var))))]
    (when (contains? *compiling-deftms* var-sym)
      (throw (ex-info (str "Cycle detected compiling deftm: " var-sym)
                      {:var var-sym})))
    (loop [attempt 0]
      (let [[walked-body walk-basis] (world/recording #((requiring-resolve 'raster.core/ensure-walked-body!) deftm-var))
          m (meta deftm-var)
          params      (:raster.core/deftm-params m)
          tags        (:raster.core/deftm-tags m)
          return-tag  (:raster.core/return-tag m)
          source-ns   (:ns m)
          source-snapshot (me/emission-definition-snapshot deftm-var)
          dependency-snapshots (emission-input-snapshots walked-body source-ns)
          emitted-inputs (atom {:static [] :values []})
          definition-revision (world/revision)
          class-name  (str (ns-name source-ns) "." (:name m) (gensym "__DeftmBC"))
          [bc-info basis] (binding [*compiling-deftms* (conj *compiling-deftms* var-sym)
                                    me/*emission-inputs* emitted-inputs]
                            (world/recording
                             (fn []
                               (world/include! walk-basis)
                               (compile-deftm-method! class-name "invoke"
                                                      params tags return-tag walked-body source-ns))))
          bc-info (assoc bc-info :basis basis :raster.compiler/emission-inputs
                         {:source-snapshot source-snapshot
                          :body walked-body :params params :tags tags :return-tag return-tag
                          :dependency-snapshots (into dependency-snapshots (:values @emitted-inputs))
                          :static-inputs (:static @emitted-inputs)
                          :definition-revision definition-revision
                          :completed-definition-revision (world/revision)})
          failure (try (me/assert-static-emission-current! deftm-var bc-info) nil
                       (catch clojure.lang.ExceptionInfo e e))]
        (if (and failure (< attempt 2)
                 (me/retryable-emission-change? failure))
          (recur (inc attempt))
          (do
            (when failure (throw failure))
            (alter-meta! deftm-var assoc :raster.core/deftm-bytecode bc-info)
            bc-info))))))

;; ================================================================
;; compile-typed-impl! — replace deftm deftype with bytecode-compiled impl
;; ================================================================


;; ================================================================
;; Body splitting for large methods
;; ================================================================

(defn- free-syms-in
  "Collect unqualified free symbols in a form. Delegates to the canonical
   scope-aware util/free-syms which handles all binding forms and correctly
   includes unqualified symbols in function position (local fn calls)."
  [form bound]
  (util/free-syms form bound))

(defn- split-body-into-helpers
  "Extract par forms from a let-body into helper static methods.
   Scans both body forms and let-binding init expressions for par forms.
   Par forms are self-contained array loops with clear inputs (free variables)
   and outputs (array or scalar). Non-par forms stay in the main method.

   Uses descriptors/par-form? for detection (centralized, not hardcoded).
   Each helper receives only its free variables as typed params.
   Primitive-constant vars are excluded (bytecoder constant-folds them to LDC).
   Extracted forms retain their typed call boundaries. Replacing a typed call
   with generic arithmetic can lose operand conversions and recurrence width;
   method partitioning must not change the numerical program.

   Returns {:main-bindings [sym init ...], :main-body [forms], :helpers [fn-spec...]}"
  [body-forms let-bindings fn-params fn-tags source-ns _target-chunk-size]
  (let [par-desc (requiring-resolve 'raster.compiler.passes.parallel.descriptors/par-form-info)
        ;; Build type env from walker-annotated symbol metadata + fn-params
        let-pairs (vec (partition 2 let-bindings))
        let-type-env (into {}
                           (for [[sym _init] let-pairs
                                 :let [tag (or (:raster.type/tag (meta sym))
                                               (:tag (meta sym)))]
                                 :when tag]
                             [sym tag]))
        ;; Parent locals remain free inputs of an extracted method. Retain
        ;; their lexical identities even when they shadow global core names.
        body-visible-locals (into (set fn-params) (map first let-pairs))
        ;; Infer tag for a symbol from fn-params, walker metadata, or let env
        tag-for-sym (fn [sym]
                      (let [idx (.indexOf (vec fn-params) sym)]
                        (if (>= idx 0)
                          (nth fn-tags idx)
                          (or (get let-type-env sym)
                              (:raster.type/tag (meta sym))
                              (:tag (meta sym))
                              'Object))))
        ;; Exclude primitive-constant vars — bytecoder constant-folds them to LDC
        primitive-const? (fn [sym visible-locals]
                           (when-not (contains? visible-locals sym)
                             (when-let [v (try (ns-resolve source-ns sym)
                                               (catch Exception _ nil))]
                               (when (var? v)
                                 (constant-root v)))))
        helpers (atom [])
        helper-counter (atom 0)
        extract-par (fn [form visible-locals]
                      (let [info (par-desc form)]
                        (if info
                          ;; Extract par form as helper
                          (let [helper-name (symbol (str "par_" (swap! helper-counter inc)))
                                ;; Empty bound set: helpers are separate methods, all
                                ;; referenced symbols must be passed as params.
                                ;; Use the shared lexical dependency analysis:
                                ;; true globals may be excluded, parent locals may not.
                                free (binding [util/*shadowing-locals*
                                               (into util/*shadowing-locals* visible-locals)]
                                       (util/free-syms form #{}))
                                free (set (remove #(primitive-const? % visible-locals) free))
                                ordered-free (vec (concat
                                                   (filter free (vec fn-params))
                                                   (sort (remove (set fn-params) free))))
                                helper-params (mapv (fn [p]
                                                      (vary-meta p assoc :tag (tag-for-sym p)))
                                                    ordered-free)
                                ;; Infer array tag from :cast field (float → floats, double → doubles)
                                cast->arr-tag (fn [cast-sym]
                                                (case cast-sym
                                                  float 'floats
                                                  (double nil) 'doubles))
                                ;; Return type from par-form-info :type + output array tag
                                ret-tag (case (:type info)
                                          :reduce (or (when-let [et (:elem-type info)]
                                                        (case et :float 'float :double 'double nil))
                                                      (let [init (:init info)]
                                                        (when (and (seq? init) (= 'float (first init)))
                                                          'float))
                                                      (throw (ex-info "par/reduce missing :elem-type — type metadata lost in pipeline"
                                                                      {:init (:init info)})))
                                          :map-void 'Object
                                          :map2 'Object
                                          :butterfly 'Object
                                          ;; :map, :stencil — return type matches the output array
                                          (or (when-let [out-sym (:out info)]
                                                (let [t (tag-for-sym out-sym)]
                                                  (when (not= t 'Object) t)))
                                              (cast->arr-tag (:cast info))
                                              'doubles))]
                            (swap! helpers conj
                                   {:name helper-name
                                    :params helper-params
                                    :return-tag ret-tag
                                    :walked-body [form]
                                    :source-ns source-ns})
                            (apply list helper-name ordered-free))
                          ;; Not a par form — keep as-is
                          form)))
        ;; Rewrite let-binding init expressions
        rewritten-bindings
        (first (reduce (fn [[bindings visible-locals] [sym init]]
                         [(conj bindings sym (extract-par init visible-locals))
                          (conj visible-locals sym)])
                       [[] (set fn-params)] let-pairs))
        ;; Rewrite body forms
        rewritten-body (mapv #(extract-par % body-visible-locals) body-forms)]
    {:main-bindings rewritten-bindings
     :main-body rewritten-body
     :helpers @helpers}))

(defn compile-typed-impl!
  "Compile a deftm walked body into a class implementing the typed interface.
  Returns an instance of the compiled class, or nil on failure.

  The compiled class has a single `invk` method that:
  1. Checkcasts Object params to the types expected by the static method
  2. Calls invokestatic on the compiled static method
  3. Returns the result

  This replaces the Clojure-compiled deftype body with optimized bytecode
  (branch folding, int loops, checkcast elimination)."
  [class-name params tags return-tag walked-body source-ns typed-iface-name
  & [fallback-ns fallback-name owned-siblings]]
  ;; Note: clojure.lang.IFn caps positional invoke at 20 args, but the JVM
  ;; method limit is 255. For >20 typed params we still emit compute_static
  ;; and the typed `invk` method as usual; the `invoke(Object…)` overloads
  ;; are skipped (existing guard) and the applyTo path uses a reflective
  ;; fallback into compute_static (emitted below).
  (let [;; Par-extraction splitting: extract par/map! and par/reduce forms into
        ;; separate static methods. Keeps scalar code in the main method.
        ;; Uses size estimate to avoid splitting small bodies unnecessarily.
        form (first walked-body)
        needs-split? (and (seq? form)
                          (contains? #{'let 'let*} (first form))
                          (let [[_ binds & body] form]
                            (let [par-form? (requiring-resolve 'raster.compiler.passes.parallel.descriptors/par-form?)
                                  bind-inits (map second (partition 2 binds))
                                  all-forms (concat bind-inits body)]
                              (and (some par-form? all-forms)
                                   (> (reduce + (map split/estimate-form-size all-forms))
                                      split/TARGET-SIZE)))))
        ;; Step 1: compile walked body to static method(s)
        result (if needs-split?
                 ;; Split path: extract par forms into helper methods
                 (let [[_ binds & body] form
                       {:keys [main-bindings main-body helpers]}
                       (split-body-into-helpers body binds params tags source-ns 2)
                       ;; Rebuild let with rewritten bindings (par forms replaced by helper calls)
                       main-form (list* 'let main-bindings main-body)
                       ;; Tag main fn-spec params
                       tagged-params (mapv (fn [p t]
                                             (vary-meta p assoc :tag t))
                                           params tags)
                       main-spec {:name 'compute_static
                                  :params tagged-params
                                  :return-tag (or return-tag 'Object)
                                  :walked-body [main-form]
                                  :source-ns source-ns}
                       all-specs (into (vec (cons main-spec helpers)) owned-siblings)
                       compiled (compile-specialized-class! class-name all-specs)]
                   {:class (:class compiled)
                    :method (get (:methods compiled) 'compute_static)
                    :bytes (:bytes compiled)})
                 ;; Simple path: single method
                 (if (seq owned-siblings)
                   (let [main-spec {:name 'compute_static
                                    :params (mapv #(vary-meta %1 assoc :tag %2) params tags)
                                    :return-tag (or return-tag 'Object)
                                    :walked-body walked-body :source-ns source-ns}
                         compiled (compile-specialized-class! class-name (into [main-spec] owned-siblings))]
                     {:class (:class compiled) :method (get-in compiled [:methods 'compute_static])
                      :bytes (:bytes compiled)})
                   (compile-deftm-method!
                    class-name "compute_static"
                    params tags return-tag
                    walked-body source-ns)))
        statics-class (:class result)
        compute-method (:method result)
        ;; Step 2: generate wrapper class implementing the typed interface
        iface-class (if (class? typed-iface-name)
                      typed-iface-name
                      (Class/forName (str typed-iface-name)))
        iface-invk (first (filter #(= "invk" (.getName %))
                                  (.getDeclaredMethods iface-class)))
        iface-param-types (.getParameterTypes iface-invk)
        param-cds (mapv class-desc-of iface-param-types)
        ret-cd (class-desc-of (.getReturnType iface-invk))
        compute-params (.getParameterTypes compute-method)
        compute-param-cds (mapv class-desc-of compute-params)
        compute-ret-cd (class-desc-of (.getReturnType compute-method))
        cf (ClassFile/of)
        wrapper-name (str class-name "$TI")
        wdot (.lastIndexOf ^String wrapper-name (int \.))
        wrapper-cd (ClassDesc/of (subs wrapper-name 0 wdot)
                                 (subs wrapper-name (inc wdot)))
        iface-cd (class-desc-of iface-class)
        statics-cd (class-desc-of statics-class)
        invk-mt (MethodTypeDesc/of ret-cd (into-array ClassDesc param-cds))
        compute-mt (MethodTypeDesc/of compute-ret-cd
                                      (into-array ClassDesc compute-param-cds))
        return-bridge (atom nil)
        bytes (.build cf wrapper-cd
                      (reify java.util.function.Consumer
                        (accept [_ cb]
                          (.withFlags cb (int 0x0011)) ;; PUBLIC FINAL
                          (.withVersion cb (ClassFile/latestMajorVersion)
                                        (ClassFile/latestMinorVersion))
                    ;; Implement both the typed interface AND IFn so the
                    ;; compiled impl can be used as a regular Clojure function.
                    ;; This enables deftm vars to hold the impl directly.
                          (.withInterfaceSymbols cb (into-array ClassDesc [iface-cd ifn-cd]))
                    ;; No-arg constructor
                          (.withMethodBody cb "<init>"
                                           (MethodTypeDesc/of V-cd (into-array ClassDesc []))
                                           (int 0x0001)
                                           (reify java.util.function.Consumer
                                             (accept [_ code]
                                               (.aload code 0)
                                               (.invokespecial code obj-cd "<init>"
                                                               (MethodTypeDesc/of V-cd (into-array ClassDesc [])))
                                               (.return_ code))))
                    ;; Shared helper: load params, checkcast IFn__ types, call compute_static
                          (let [;; Find IFn__ params: iface=Object but compute expects IFn__
                                param-slots (loop [i 0, slot 1, acc []]
                                              (if (>= i (count param-cds))
                                                acc
                                                (let [pd (.descriptorString ^ClassDesc (nth param-cds i))
                                                      w (if (#{"D" "J"} pd) 2 1)]
                                                  (recur (inc i) (+ slot w) (conj acc slot)))))
                                guarded-indices (vec (keep (fn [i]
                                                             (let [ipd (.descriptorString ^ClassDesc (nth param-cds i))
                                                                   cpd (.descriptorString ^ClassDesc (nth compute-param-cds i))]
                                                               (when (and (= ipd "Ljava/lang/Object;")
                                                                          (typed-interface? cpd))
                                                                 i)))
                                                           (range (count param-cds))))
                                emit-load-and-cast
                                (fn [code]
                                  (loop [slot 1 i 0]
                                    (when (< i (count param-cds))
                                      (let [iface-pd (.descriptorString ^ClassDesc (nth param-cds i))
                                            compute-pd (.descriptorString ^ClassDesc (nth compute-param-cds i))]
                                        (cond
                                          (= iface-pd "D") (do (.dload code slot) (recur (+ slot 2) (inc i)))
                                          (= iface-pd "J") (do (.lload code slot) (recur (+ slot 2) (inc i)))
                                          (= iface-pd "F") (do (.fload code slot) (recur (+ slot 1) (inc i)))
                                          (#{"I" "Z" "B" "S" "C"} iface-pd)
                                          (do (.iload code slot)
                                              ;; compute takes a REF here → box with the
                                              ;; exact wrapper (Byte/valueOf, not Integer)
                                              ;; so downstream type dispatch stays correct
                                              (when-not (#{"I" "Z" "B" "S" "C"} (.descriptorString ^ClassDesc (nth compute-param-cds i)))
                                                (emit-exact-box code (nth param-cds i)))
                                              (recur (+ slot 1) (inc i)))
                                          :else (do (.aload code slot)
                                                    (when (not= iface-pd compute-pd)
                                                      (.checkcast code (nth compute-param-cds i)))
                                                    (recur (+ slot 1) (inc i)))))))
                                  (.invokestatic code statics-cd "compute_static" compute-mt))]
                      ;; invk: IFn__ interface method. For IFn__ params, emit instanceof
                      ;; guard since callers may pass plain dispatch functions (not IFn__).
                            (.withMethodBody cb "invk" invk-mt (int 0x0001)
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                                 (if (empty? guarded-indices)
                                                   (do (emit-load-and-cast code)
                                                       ;; Record this actual unguarded wrapper edge,
                                                       ;; not a logical return-tag interpretation.
                                                       (when (= ret-cd obj-cd)
                                                         (let [carrier (.getReturnType compute-method)]
                                                           (cond
                                                             (contains? #{Double/TYPE Float/TYPE Long/TYPE} carrier)
                                                             (reset! return-bridge
                                                                     {:kind :boxed-primitive-static-return
                                                                      :payload-carrier carrier :result-carrier Object})
                                                             (not (.isPrimitive ^Class carrier))
                                                             (reset! return-bridge
                                                                     {:kind :reference-static-return
                                                                      :body-return-carrier carrier :result-carrier Object}))))
                                                       (do (emit-exact-box code compute-ret-cd)
                                                           (.areturn code)))
                              ;; Has IFn__ params — instanceof guard at boundary
                                                   (let [boxed-label (.newLabel code)]
                                                     (doseq [gi guarded-indices]
                                                       (.aload code (nth param-slots gi))
                                                       (.instanceOf code (nth compute-param-cds gi))
                                                       (.ifeq code boxed-label))
                                                     (emit-load-and-cast code)
                                                     (do (emit-exact-box code compute-ret-cd)
                                                         (.areturn code))
                                ;; Boxed fallback
                                                     (.labelBinding code boxed-label)
                                                     (emit-var-constant! code (or fallback-ns (str (ns-name source-ns))) (or fallback-name (str class-name)))
                                                     (.invokevirtual code var-cd "getRawRoot"
                                                                     (MethodTypeDesc/of obj-cd no-cd))
                                                     (.checkcast code ifn-cd)
                                                     (doseq [i (range (count param-cds))]
                                                       (let [pd (.descriptorString ^ClassDesc (nth param-cds i))
                                                             slot (nth param-slots i)]
                                                         (cond (= pd "D") (.dload code slot)
                                                               (= pd "J") (.lload code slot)
                                                               (= pd "F") (.fload code slot)
                                                               (#{"I" "Z" "B" "S" "C"} pd) (.iload code slot)
                                                               :else (.aload code slot))
                                                         (emit-exact-box code (nth param-cds i))))
                                                     (.invokeinterface code ifn-cd "invoke"
                                                                       (MethodTypeDesc/of obj-cd (into-array ClassDesc (repeat (count param-cds) obj-cd))))
                                                     (.areturn code))))))
                      ;; Compatibility entry for previously emitted invokedynamic callers.
                      ;; New callers invoke the selected receiver's interface.
                      ;; where the walker guarantees typed arguments.
                            (let [crd (.descriptorString ^ClassDesc compute-ret-cd)]
                              (when (#{"D" "J" "F" "I" "Z" "B" "S" "C"} crd)
                                (let [prim-mt (MethodTypeDesc/of compute-ret-cd (into-array ClassDesc param-cds))]
                                  (.withMethodBody cb "compute_prim" prim-mt (int 0x0001)
                                                   (reify java.util.function.Consumer
                                                     (accept [_ code]
                                                       (emit-load-and-cast code)
                                                       (cond
                                                         (= crd "D") (.dreturn code)
                                                         (= crd "J") (.lreturn code)
                                                         (= crd "F") (.freturn code)
                                                         (#{"I" "Z" "B" "S" "C"} crd) (.ireturn code)))))))))
                    ;; IFn.invoke(Object...) → Object: unbox args, call compute_static, box result.
                    ;; For IFn__ params: checkcast to the typed interface. If the caller
                    ;; passes a plain fn, this throws ClassCastException — the contractual
                    ;; behavior for the typed path. Plain fn callers should use IFn.invoke
                    ;; on the dispatch var (which routes through the boxed dispatch fn).
                          (when (<= (count param-cds) 20)
                            (let [invoke-param-cds (into-array ClassDesc (repeat (count param-cds) obj-cd))
                                  invoke-mt (MethodTypeDesc/of obj-cd invoke-param-cds)]
                              (.withMethodBody cb "invoke" invoke-mt (int 0x0001)
                                               (reify java.util.function.Consumer
                                                 (accept [_ code]
                              ;; Unbox each Object arg to the compute_static param type
                                                   (loop [slot 1 i 0]
                                                     (when (< i (count compute-param-cds))
                                                       (let [cpd (.descriptorString ^ClassDesc (nth compute-param-cds i))]
                                                         (.aload code slot)
                                                         (cond
                                                           (= cpd "D")
                                                           (do (.checkcast code number-cd)
                                                               (.invokevirtual code number-cd "doubleValue"
                                                                               (MethodTypeDesc/of D-cd no-cd)))
                                                           (= cpd "J") (do (.checkcast code number-cd)
                                                                           (.invokevirtual code number-cd "longValue"
                                                                                           (MethodTypeDesc/of J-cd no-cd)))
                                                           (= cpd "F") (do (.checkcast code number-cd)
                                                                           (.invokevirtual code number-cd "floatValue"
                                                                                           (MethodTypeDesc/of F-cd no-cd)))
                                                           (= cpd "Z")
                                                           (let [bool-cd (ClassDesc/of "java.lang" "Boolean")]
                                                             (.checkcast code bool-cd)
                                                             (.invokevirtual code bool-cd "booleanValue"
                                                                             (MethodTypeDesc/of (ClassDesc/ofDescriptor "Z") no-cd)))
                                                           (= cpd "C")
                                                           (do (.checkcast code char-box-cd)
                                                               (.invokevirtual code char-box-cd "charValue"
                                                                               (MethodTypeDesc/of (nth compute-param-cds i) no-cd)))
                                                           (#{"I" "B" "S"} cpd)
                                                           (do (.checkcast code number-cd)
                                                               (.invokevirtual code number-cd "intValue"
                                                                               (MethodTypeDesc/of I-cd no-cd)))
                                      ;; Ref types: checkcast if not Object
                                                           :else (when (not= cpd "Ljava/lang/Object;")
                                                                   (.checkcast code (nth compute-param-cds i))))
                                                         (recur (inc slot) (inc i)))))
                              ;; Call compute_static (invokestatic — cheapest call)
                                                   (.invokestatic code statics-cd "compute_static" compute-mt)
                              ;; Box primitive return to Object
                                                   (emit-exact-box code compute-ret-cd)
                                                   (.areturn code))))))
                      ;; applyTo for varargs.
                      ;; For ≤20 params: AFn.applyToHelper unpacks the seq and
                      ;; routes to one of the IFn.invoke(Object…) overloads.
                      ;; For >20 params: AFn.applyToHelper caps at 20, so we
                      ;; emit a custom body that builds an Object[N] from the
                      ;; seq and invokes compute_static reflectively.
                          (let [afn-cd (ClassDesc/of "clojure.lang" "AFn")
                                iseq-cd (ClassDesc/of "clojure.lang" "ISeq")
                                reflector-cd (ClassDesc/of "clojure.lang" "Reflector")
                                obj-arr-cd (ClassDesc/ofDescriptor "[Ljava/lang/Object;")
                                apply-mt (MethodTypeDesc/of obj-cd (into-array ClassDesc [ifn-cd iseq-cd]))
                                reflect-mt (MethodTypeDesc/of obj-cd (into-array ClassDesc [class-cd string-cd obj-arr-cd]))
                                small? (<= (count param-cds) 20)
                                load-int (fn [code n]
                                           (cond (<= -128 n 127) (.bipush code (int n))
                                                 (<= -32768 n 32767) (.sipush code (int n))
                                                 :else (.ldc code (int n))))]
                            (.withMethodBody cb "applyTo"
                                             (MethodTypeDesc/of obj-cd (into-array ClassDesc [iseq-cd]))
                                             (int 0x0001)
                                             (reify java.util.function.Consumer
                                               (accept [_ code]
                                                 (if small?
                                                   (do (.aload code 0)
                                                       (.aload code 1)
                                                       (.invokestatic code afn-cd "applyToHelper" apply-mt)
                                                       (.areturn code))
                                                   (let [n (count param-cds)]
                                                     (load-int code n)
                                                     (.anewarray code obj-cd)
                                                     (.astore code 2)
                                                     (.aload code 1)
                                                     (.astore code 3)
                                                     (dotimes [i n]
                                                       (.aload code 2)
                                                       (load-int code i)
                                                       (.aload code 3)
                                                       (.invokeinterface code iseq-cd "first"
                                                                         (MethodTypeDesc/of obj-cd no-cd))
                                                       (.aastore code)
                                                       (.aload code 3)
                                                       (.invokeinterface code iseq-cd "next"
                                                                         (MethodTypeDesc/of iseq-cd no-cd))
                                                       (.astore code 3))
                                                     ;; Use the actual emitted owner, including its unique
                                                     ;; literal-capture suffix, in this wrapper's loader.
                                                     ;; The requested source name is not a loadable class.
                                                     (.ldc code statics-cd)
                                                     (.ldc code "compute_static")
                                                     (.aload code 2)
                                                     (.invokestatic code reflector-cd "invokeStaticMethod" reflect-mt)
                                                     (.areturn code))))))))))
        loader (compilation-loader)
        wrapper-class (.defineClass loader wrapper-name bytes nil)
        implementation (.newInstance (.getDeclaredConstructor wrapper-class (into-array Class []))
                                     (into-array Object []))]
    (when (and me/*emission-inputs* @return-bridge)
      (swap! me/*emission-inputs* update :typed-return-bridges (fnil conj [])
             (assoc @return-bridge :implementation implementation :body walked-body
                    :interface iface-class :invocation-method iface-invk
                    :compute-method compute-method
                    :parameter-carriers (vec iface-param-types)
                    :compute-parameter-carriers (vec compute-params))))
    implementation))

;; ================================================================
;; compile-pipeline! — batch recompilation into a single class
;; ================================================================

(defn compile-pipeline!
  "Recompile specialized functions into a single JVM class.
  All inter-function calls become same-class invokestatic with typed params.

  vars: a sequence of vars that have ::pipeline-fn-spec metadata
  (set by specialize-fn! in core.clj).

  Returns {:class Class, :methods {fn-name -> Method}}"
  [class-name vars]
  (let [fn-specs (mapv (fn [v]
                         (let [m (meta v)
                               spec (:raster.core/pipeline-fn-spec m)]
                           (when-not spec
                             (throw (ex-info (str "Var " v " has no ::pipeline-fn-spec metadata. "
                                                  "Was it created with specialize?")
                                             {:var v})))
                           spec))
                       vars)
        bc-result (compile-specialized-class! class-name fn-specs)]
    ;; Update each var's metadata and wrapper function
    (doseq [v vars]
      (let [m (meta v)
            spec (:raster.core/pipeline-fn-spec m)
            fn-name (:name spec)
            bc-method (get (:methods bc-result) fn-name)
            _ (when-not bc-method
                (throw (ex-info (str "compile-pipeline!: method not found for " fn-name)
                                {:fn-name fn-name :available (keys (:methods bc-result))})))
            source-params (:params spec)
            param-syms (filterv #(or (symbol? %) (vector? %)) source-params)
            n (count param-syms)
            wrapper (case n
                      0 (fn [] (.invoke bc-method nil (object-array 0)))
                      1 (fn [a] (.invoke bc-method nil (object-array [a])))
                      2 (fn [a b] (.invoke bc-method nil (object-array [a b])))
                      3 (fn [a b c] (.invoke bc-method nil (object-array [a b c])))
                      4 (fn [a b c d] (.invoke bc-method nil (object-array [a b c d])))
                      5 (fn [a b c d e] (.invoke bc-method nil (object-array [a b c d e])))
                      6 (fn [a b c d e f] (.invoke bc-method nil (object-array [a b c d e f])))
                      (fn [& args] (.invoke bc-method nil (object-array args))))
            target-ns (or (:source-ns spec) *ns*)]
        ;; Replace the var's root binding with the new wrapper
        (.bindRoot ^clojure.lang.Var v wrapper)
        ;; Update metadata to point to the new class/method
        (alter-meta! v assoc
                     :raster.core/bytecode-class (:class bc-result)
                     :raster.core/bytecode-method bc-method
                     :raster.core/bytecode-bytes (:bytes bc-result))))
    bc-result))
