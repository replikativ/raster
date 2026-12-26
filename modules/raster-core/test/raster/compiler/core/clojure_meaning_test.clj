(ns raster.compiler.core.clojure-meaning-test
  "A deftm body means what the same Clojure code means."
  (:refer-clojure :exclude [aget])
  (:require [clojure.test :refer [deftest is testing]]
            [raster.arrays :refer [aget]]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inference]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]))

(deftm kind [x :- Long] :- Long 10)
(deftm kind [x :- Double] :- Long 20)
(deftm kind [x :- Float] :- Long 30)
(deftm kind [x :- Boolean] :- Long 40)
(deftm kind [x :- Object] :- Long 50)

(deftm shadowed-operand [x :- Long] :- Boolean (n/< (let* [x 1] x) x 10))
(deftm shadowed-binding [x :- Long] :- Long
  (let [a (let* [x 1] (n/+ x 1))
        b (let* [x 20 count 7] (n/+ x count))]
    (n/+ (n/* 100 a) (n/+ (n/* 10 b) x))))

(deftest inner-names-stay-inside
  (is (true? (shadowed-operand 5)))
  (is (false? (shadowed-operand 11)))
  (is (= 473 (shadowed-binding 3))))

(deftm or-false [c :- Boolean] :- Long (let [y (if c 2.0 false)] (kind y)))
(deftm or-nil [c :- Boolean] :- Long (let [y (if c 2.0 nil)] (kind y)))
(deftm or-missing [c :- Boolean] :- Long (let [y (if c 2.0)] (kind y)))
(deftm bound-false [c :- Boolean] :- Object (let [y (if c 2.0 false)] y))

(deftest a-branch-without-a-number-leaves-the-type-open
  (is (= [20 40] [(or-false true) (or-false false)]))
  (is (= [20 50] [(or-nil true) (or-nil false)]))
  (is (= [20 50] [(or-missing true) (or-missing false)]))
  (is (= [2.0 false] [(bound-false true) (bound-false false)])))

(deftm rest-of-object [x :- Object] :- Long (let [a (rem x 2.0)] (kind a)))
(deftm sum-with-object [x :- Object] :- Long (let [a (+ x 1)] (kind a)))

(deftest arithmetic-over-an-unknown-operand-has-no-assumed-type
  (is (= 20 (rest-of-object 2.5)))
  (is (= [10 20 50] (mapv sum-with-object [1 1.5 2N])))
  (is (= 'double (inference/infer-expr-tag '(rem 3.5 2.0) {} *ns*)))
  (is (= 'double (inference/infer-expr-tag '(quot 3 2.0) {} *ns*)))
  (is (= 'long (inference/infer-expr-tag '(rem 3 2) {} *ns*)))
  (is (nil? (inference/infer-expr-tag '(+ unknown 2) {} *ns*))))

(deftm same-double [x :- Double] :- Double x)
(deftm apply-double [f :- (Fn [Double] Double) x :- Boolean] :- Double (f x))
(deftm cast-boolean [x :- Boolean] :- Double (double x))
(deftm cast-boolean-long [x :- Boolean] :- Long (long x))

(deftest a-boolean-is-no-number
  (doseq [call [#(apply-double same-double false) #(cast-boolean false)
                #(cast-boolean-long true)]]
    (is (thrown? ClassCastException (call)))))

(deftm throwing-divisor [x :- Long e :- Throwable] :- Object (rem x (throw e)))
(deftm throwing-dividend [x :- Long e :- Throwable] :- Object (quot (throw e) x))
(deftm throwing-comparison [x :- Long e :- Throwable] :- Object (< x (throw e)))
(deftm throwing-test [x :- Long e :- Throwable] :- Object (if (< (throw e) x) 1 2))

(deftest an-operand-can-throw
  (doseq [f [throwing-divisor throwing-dividend throwing-comparison throwing-test]]
    (is (thrown-with-msg? Exception #"STOP" (f 3 (Exception. "STOP"))))))

(deftype Interval [low high])
(deftm within [x :- Interval y :- Interval] :- Interval x)
(deftm within [x :- Long y :- Long] :- Boolean (< x y))
(dispatch/set-variadic! #'within :chain)
(deftm within-three [a :- Interval b :- Interval c :- Interval] :- Object (within a b c))
(deftm within-longs [a :- Long b :- Long c :- Long] :- Boolean (within a b c))

(deftest a-chain-needs-boolean-links
  (is (= [true false] [(within-longs 1 2 3) (within-longs 1 3 2)]))
  (let [i (->Interval 0 1)]
    (is (thrown? clojure.lang.ExceptionInfo (within-three i i i)))))

(deftm boxed-step [x :- Object] :- Object
  (loop [u x k 0]
    (if (>= k 2) u
        (let [half (* 1 1)
              next-u (n/+ u (n/* half u))]
          (recur next-u (inc k))))))
(deftm boxed-index [n :- Long] :- Long
  (let [w (int n)
        i (quot (int 7) w)
        j (if (zero? i) (unchecked-subtract-int w 1) (unchecked-subtract-int i 1))]
    (long j)))

(deftest a-reference-is-not-cast-to-an-assumed-box
  (is (= 12N (boxed-step 3N)))
  (is (= 12.0 (boxed-step 3.0)))
  (is (= [2 9] [(boxed-index 2) (boxed-index 10)])))

(deftest a-float-to-an-integer-power-stays-float
  (is (= (float 8.0) (n/pow (float 2.0) 3)))
  (is (instance? Float (n/pow (float 2.0) 3))))
