(ns raster.compiler.passes.scalar.inline.operation-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.passes.scalar.inline.operation :as operation]
            [raster.numeric]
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
  (is (not (operation/primitive-expression? '(if (clojure.core/< x y) x y) #{'x 'y}))))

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
