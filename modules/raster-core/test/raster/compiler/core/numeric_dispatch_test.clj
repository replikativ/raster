(ns raster.compiler.core.numeric-dispatch-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]))

(deftm combine [x :- Long y :- Long] :- Double (double x))
(deftm combine [x :- Double y :- Long] :- Double (+ x (double y)))
(dispatch/set-reducible! #'combine)

(deftest registered-arithmetic
  (doseq [[ann body result] '[[Integer (n/+ x x) int]
                              [Long (n// x x) double]
                              [Long (n// x x x x) double]
                              [Double (n/* x x x) double]
                              [Integer (n/- x x x) int]
                              [Long (combine x x x x x) double]]]
    (testing (str ann " " body)
      (let [r (inf/check-method-form 'probe '[x] [ann] [body] (the-ns 'raster.compiler.core.numeric-dispatch-test))]
        (is (nil? (:ex r)))
        (is (empty? (:type-errors r)))
        (is (= result (inf/checked-node-tag (get-in r [:checked-ast :methods 0 :body :ret])))))))
  (is (= 8.0 (combine 2 2 2 2 2))))

(deftest integer-arithmetic
  (doseq [op [n/+ n/- n/* n/quot]]
    (is (instance? Integer (op (int 5) (int 2)))))
  (is (= Integer/MIN_VALUE (n/+ Integer/MAX_VALUE (int 1))))
  (doseq [f [int long]]
    (is (= 1.5 (n// (f 3) (f 2))))
    (is (= -1 (n/quot (f -3) (f 2))))
    (is (= Double/POSITIVE_INFINITY (n// (f 1) (f 0))))
    (is (Double/isNaN (n// (f 0) (f 0))))
    (is (thrown? ArithmeticException (n/quot (f 1) (f 0)))))
  (is (thrown? ArithmeticException (n/quot Long/MIN_VALUE -1)))
  (is (thrown? ArithmeticException (n/quot Integer/MIN_VALUE (int -1))))
  (is (= 9007199254740993 (n/quot 9007199254740993 1))))

(deftm policy [x :- Double y :- Double] :- Long 1)
(deftm policy [x :- Number y :- Number] :- Long 2)
(deftm via-policy [x :- Float y :- Double] (policy x y))
(deftm via-add [x :- Float y :- Long] (n/+ x y))

(deftest preserve-applicable-method
  (is (= 2 (policy (float 1) 2.0) (via-policy (float 1) 2.0)))
  (doseq [tags '[[float long] [long float] [float int] [int float] [float double]]]
    (let [sig (inf/registered-call-signature 'raster.numeric/+ tags)]
      (is (= '[Number Number] (:tags sig)))
      (is (nil? (:promotion-casts sig)))))
  (let [x (float 16777216) y 1 result (via-add x y)]
    (is (instance? Float result))
    (is (= x (n/+ x y) result))))
