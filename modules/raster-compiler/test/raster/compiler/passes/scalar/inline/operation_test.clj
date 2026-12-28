(ns raster.compiler.passes.scalar.inline.operation-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.backend.jvm.bytecode :as bc]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.scalar.inline.operation :as operation]
            [raster.numeric]
            [raster.math]
            [raster.arrays]))

(defn- calls [form]
  (filter #(and (seq? %) (= '.invk (first %))) (tree-seq coll? seq form)))

(defn- expand [form] (operation/expand-scalar-operations form))

(defn- evaluate [form bindings]
  (eval (list 'let bindings form)))

(deftest min-and-pow-become-their-primitive-bodies
  (doseq [[call x y expected]
          [['(.invk raster.numeric/min_m_double_double-impl x y) 3.0 -2.5 -2.5]
           ['(.invk raster.numeric/pow_m_double_double-impl x y) 2.0 -0.5 (Math/pow 2.0 -0.5)]]]
    (let [{:keys [form stats]} (expand call)]
      (is (empty? (calls form)) (pr-str form))
      (is (= 1 (:scalar-operations-expanded stats)))
      (is (= 'double (:raster.type/tag (meta form))))
      (is (= expected (evaluate form ['x x 'y y]))))))

(deftest closed-core-spelling-and-nesting
  (let [{:keys [form stats]}
        (expand '(. raster.numeric/max_m_double_double-impl invk
                    (.invk raster.numeric/abs_m_double-impl x) y))]
    (is (empty? (calls form)))
    (is (not-any? #(and (seq? %) (= '. (first %)) (= 'invk (nth % 2 nil)))
                  (tree-seq coll? seq form)))
    (is (= 2 (:scalar-operations-expanded stats)))
    (is (= 4.0 (evaluate form ['x -4.0 'y 1.0])))))

(deftest arguments-are-evaluated-once-in-order
  (let [{:keys [form]}
        (expand '(.invk raster.numeric/min_m_double_double-impl
                        (do (vswap! log conj :x) 3.0)
                        (do (vswap! log conj :y) 2.0)))
        [result log] (evaluate (list 'vector form '@log) ['log '(volatile! [])])]
    (is (= 2.0 result))
    (is (= [:x :y] log))
    (is (= 'let* (first form)) "effectful arguments are bound before the body")
    (is (= 1 (count (filter #{'(vswap! log conj :x)} (tree-seq coll? seq form)))))))

(deftest operations-without-a-primitive-body-stay-calls
  (testing "an array read is not in the scalar operation registry"
    (let [call '(.invk raster.arrays/aget_m_doubles_long-impl values 1)
          {:keys [form stats]} (expand call)]
      (is (= call form))
      (is (= 1 (:scalar-operations-kept stats)))))
  (testing "calls that are not scalar operations are not inspected"
    (let [call '(.invk f k u t)
          {:keys [form stats]} (expand call)]
      (is (= call form))
      (is (= {:scalar-operations-expanded 0 :scalar-operations-kept 0} stats))))
  (is (operation/primitive-expression? '(Math/min (clojure.core/double x) y) #{'x 'y}))
  (is (not (operation/primitive-expression? '(Math/min x z) #{'x}))
      "a free reference is not a parameter")
  (is (not (operation/primitive-expression? '(raster.numeric/+ x y) #{'x 'y}))
      "a dispatch call is not primitive")
  (is (not (operation/primitive-expression? '(if (clojure.core/< x y) x y) #{'x 'y})))
  (testing "static calls of a pure owner and primitive conversions are primitive"
    (is (operation/primitive-expression? '(float (Math/cbrt (double x))) #{'x}))
    (is (operation/primitive-expression? '(clojure.core/unchecked-float (clojure.core/double x)) #{'x}))
    (is (not (operation/primitive-expression? '(Math/random) #{})) "no operand")
    (is (operation/primitive-expression? '(StrictMath/hypot x x) #{'x}))
    (is (not (operation/primitive-expression? '(Double/valueOf x) #{'x})) "not a pure owner")
    (is (not (operation/primitive-expression? '(clojure.core/str x) #{'x})) "not a conversion")))

(deftest the-replacing-definition-is-a-definition-input
  (let [call '(.invk raster.numeric/min_m_double_double-impl x y)
        source #'raster.numeric/min_m_double_double
        inputs (atom {:static [] :values []})]
    (binding [me/*emission-inputs* inputs] (expand call))
    (is (= #{source} (set (keys (:definition-proofs @inputs)))))
    (testing "a redefinition before publication fails the compilation"
      (try
        (is (= :stale-definition-proof-input
               (try (me/call-with-definition-inputs
                     (fn [] (expand call) (alter-meta! source update ::redefinitions (fnil inc 0)) :published))
                    (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))
        (finally (alter-meta! source dissoc ::redefinitions))))))

(def ^:private admitted
  "Every admitted operation at each carrier, and every declared conversion,
  as [op from-carrier method]."
  (for [op (sort-by str (descriptor/registered-op-descriptors))
        dtype [:float :double]
        :let [to (scalar-op/conversion op)
              m (cond (scalar-op/operation op) (scalar-op/method op dtype)
                      to (scalar-op/conversion-method {:from dtype :to to}))]
        :when m]
    [op dtype m]))

(defn- method-call [{:keys [implementation-op typed-iface return-tag tags]}]
  (util/make-invk (vary-meta implementation-op assoc :tag typed-iface)
                  (vec (take (count tags) '[x y z])) {:raster.type/tag return-tag}))

(def ^:private operands
  {:double [-2.5 0.37 1.25 -0.0 ##Inf ##NaN 3e38]
   :float (mapv unchecked-float [-2.5 0.37 1.25 -0.0 ##Inf ##NaN 3e38])})

(defn- outcome
  "The result's bits, or the class of what it threw."
  [f]
  (try (let [x (f)] (if (instance? Float x) (Float/floatToRawIntBits x) (Double/doubleToRawLongBits x)))
       (catch java.lang.reflect.InvocationTargetException e (class (.getCause e)))
       (catch Exception e (class e))))

(defn- compiled
  "The expanded form as a typed static method, by the JVM emitter that
  compiles the method itself."
  [form {:keys [tags return-tag]}]
  (let [method (:method (bc/compile-deftm-method! "raster.compiled.OperationProbe" "probe"
                                                  (vec (take (count tags) '[x y z])) tags return-tag
                                                  [form] (the-ns 'raster.compiler.passes.scalar.inline.operation-test)))]
    (fn [args] (.invoke ^java.lang.reflect.Method method nil (object-array args)))))

(deftest every-admitted-pair-with-a-primitive-body-expands
  ;; Kept, exactly: bodies with a branch or a local, those that call one, and the identity conversions, whose
  ;; body is the bare parameter (staging writes their operand instead).
  (let [results (for [[op dtype m] admitted]
                  [[op dtype] m (expand (method-call m))])
        kept (set (for [[pair _ {:keys [stats]}] results
                        :when (pos? (:scalar-operations-kept stats))] pair))]
    (is (< 80 (count results)))
    (is (= '#{[raster.math/trunc :float] [raster.math/trunc :double]
              [raster.math/flipsign :float] [raster.math/flipsign :double]
              [raster.math/asinh :float] [raster.math/asinh :double]
              [raster.math/acosh :float] [raster.math/acosh :double]
              [raster.math/atanh :float] [raster.math/atanh :double]
              [raster.numeric/to-double :double] [raster.numeric/to-float :float]}
           kept))
    (doseq [[[op dtype :as pair] {:keys [tags] :as m} {:keys [form stats]}] results
            :when (not (kept pair))
            :let [arity (count tags)
                  values (operands dtype)
                  expanded (compiled form m)]]
      (is (= {:scalar-operations-expanded 1 :scalar-operations-kept 0} stats) (pr-str pair))
      (is (empty? (calls form)) (pr-str pair form))
      ;; The body computes what the method computes, bit for bit, and throws
      ;; where it throws (a `float` cast out of range, `clamp` with lo > hi).
      (doseq [args (for [a values b (take (if (< 1 arity) 3 1) values)
                         c (take (if (< 2 arity) 2 1) values)]
                     (vec (take arity [a b c])))]
        (is (= (outcome #(apply (find-var op) args))
               (outcome #(expanded args)))
            (pr-str pair args))))))
