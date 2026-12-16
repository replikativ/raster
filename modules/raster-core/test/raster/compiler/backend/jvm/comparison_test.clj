(ns raster.compiler.backend.jvm.comparison-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.jvm.bytecode :as bc]))

(defn- check-both [params tags pred args expected]
  (doseq [branch? [false true]]
    (let [body (if branch? (list 'if pred 1 0) pred)
          {:keys [method]} (bc/compile-deftm-method!
                            "raster.compiled.Compare" "run" params tags 'Object [body]
                            (the-ns 'raster.compiler.backend.jvm.comparison-test))]
      (is (= (if branch? (if expected 1 0) expected)
             (.invoke method nil (object-array args))) (pr-str body)))))

(deftest comparisons-preserve-integral-precision
  (check-both '[x] '[long] '(clojure.core/< x 9007199254740993) [9007199254740992] true)
  (check-both '[x y] '[long long] '(clojure.core/< x (clojure.core/inc y))
              [9007199254740992 9007199254740992] true)
  (check-both '[x y] '[Object Object] '(clojure.core/== x y)
              [9007199254740992 9007199254740993] false))

(deftest lexical-comparison-is-a-call
  (check-both '[< x y] '[clojure.lang.IFn long long] '(< x y) [> 1 2] false))

(deftest not-equal-respects-value-categories
  (check-both '[x y] '[long double] '(clojure.core/not= x y) [1 1.0] true)
  (check-both '[x y] '[Object Object] '(clojure.core/not= x y) [nil "text"] true))

(deftest renamed-comparison
  (let [scope (create-ns (gensym "raster.renamed"))]
    (try
      (binding [*ns* scope]
        (refer 'clojure.core :only '[>] :rename '{> <})
        (doseq [form '[(< x y) (if (< x y) true false)]]
          (let [{:keys [method]} (bc/compile-deftm-method!
                                  "raster.compiled.Rename" "run" '[x y] '[long long]
                                  'Object [form] scope)]
            (is (false? (.invoke method nil (object-array [1 2])))))))
      (finally (remove-ns (ns-name scope))))))

(deftest mixed-primitive-comparisons
  (doseq [[tags x y] [['[float long] (float 16777216) 16777217]
                      ['[long float] 16777217 (float 16777216)]
                      ['[long int] -10 (int 2)]
                      ['[int long] (int 2) -10]]]
    (check-both '[x y] tags '(clojure.core/< x y) [x y] (< x y))))

(deftest truthiness-is-independent-of-the-carrier
  (doseq [[tag values] [['int [(int 0) (int -1)]]
                        ['long [0 1]]
                        ['float [(float 0) (float -0.0) Float/NaN]]
                        ['double [0.0 -0.0 Double/NaN]]
                        ['boolean [true false]]
                        ['Object [nil false true 0 0.0 ""]]]
          [form expected] [['(if x true false) boolean] ['(clojure.core/not x) not]]]
    (let [{:keys [method]} (bc/compile-deftm-method!
                            "raster.compiled.Truth" "run" '[x] [tag] 'Object [form] *ns*)]
      (doseq [value values]
        (is (= (expected value) (.invoke method nil (object-array [value]))) (pr-str [tag value form]))))))

(deftest numeric-predicates-still-evaluate
  (doseq [form '[(if (clojure.core/aget xs 0) 1 2)
                 (clojure.core/not (clojure.core/aget xs 0))]]
    (let [{:keys [method]} (bc/compile-deftm-method!
                            "raster.compiled.CheckedPredicate" "run" '[xs] '[doubles] 'Object [form] *ns*)]
      (is (thrown? IndexOutOfBoundsException
                   (try (.invoke method nil (object-array [(double-array 0)]))
                        (catch java.lang.reflect.InvocationTargetException e
                          (throw (.getCause e)))))))))

(deftest generated-loop-control-is-independent-of-caller-bindings
  ;; Deliberately shadow all three operations. Only the supplied body
  ;; should see the user's +, including in the offset variant.
  (doseq [[form expected]
          [['(raster.par/map! out i 2 clojure.core/double (+ i 7)) [7.0 6.0 0.0]]
           ['(raster.par/map! out i 2 :offset 1 clojure.core/double (+ i 7)) [0.0 7.0 6.0]]
           ['(clojure.core/dotimes [i 2]
               (clojure.core/aset out i (clojure.core/double (+ i 7)))) [7.0 6.0 0.0]]
           ['(clojure.core/aset out 0
               (raster.par/reduce acc 0.0 i 2 (clojure.core/+ acc (clojure.core/double (+ i 7)))))
            [13.0 0.0 0.0]]]]
    (let [{:keys [method]} (bc/compile-deftm-method!
                            "raster.compiled.LoopControl" "run" '[out < int +]
                            '[doubles clojure.lang.IFn clojure.lang.IFn clojure.lang.IFn]
                            'doubles [form 'out] *ns*)
          out (double-array 3)
          unexpected (fn [& _] (throw (AssertionError. "captured generated loop control")))]
      (is (identical? out (.invoke method nil (object-array [out unexpected unexpected #(- %2 %1)]))))
      (is (= expected (vec out)) (pr-str form)))))
