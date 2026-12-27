(ns raster.compiler.core.numeric-dispatch-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.par]
            [raster.types.promote :as promote]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.typed-program :as typed-program]))

(deftm combine [x :- Long y :- Long] :- Double (double x))
(deftm combine [x :- Double y :- Long] :- Double (+ x (double y)))
(dispatch/set-variadic! #'combine :fold)

(deftest registered-arithmetic
  (doseq [[ann body result] '[[Integer (n/+ x x) int]
                              [Long (n// x x) double]
                              [Long (n// x x x x) double]
                              [Double (n/* x x x) double]
                              [Integer (n/- x x x) int]
                              [Long (combine x x x x x) double]]]
    (testing (str ann " " body)
      (is (= {:result {:tag result} :undecided [] :failures []}
             (select-keys (typed-program/check-program {:params '[x] :annotations [ann] :body [body]
                                                        :ns 'raster.compiler.core.numeric-dispatch-test})
                          [:result :undecided :failures])))))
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
  (is (= '[Number Number]
         (:tags (inf/registered-call-signature
                 'raster.compiler.core.numeric-dispatch-test/policy '[float double]))))
  (let [x (float 16777216) y 1 result (via-add x y)]
    (is (instance? Float result))
    (is (= x (n/+ x y) result))))

(deftest mixed-arithmetic-agrees-with-promotion
  (doseq [[op f] [['raster.numeric/+ n/+] ['raster.numeric/- n/-]
                  ['raster.numeric/* n/*] ['raster.numeric// n//]]
          :let [values {'int (int 16777217) 'long 16777219 'double 3.125 'float (float 1.5)
                        'byte (byte -7) 'short (short 300)}
                narrow '#{byte short}]
          [left x] values [right y] values
          :let [tags [left right]]
          :when (and (not= left right) (or (not-any? narrow tags) (some '#{int long} tags)))]
    (let [sig (inf/registered-call-signature op tags)
          [a b] (promote/promote x y)
          result (f x y)]
      (is (= tags (:tags sig)))
      (is (= (class (f a b)) (class result) (types/tag->check-class (:return-tag sig))))
      (is (= (f a b) result)))))

(deftm only-double [x :- Double y :- Double] :- Double (+ x y))
(deftm missing-call [x :- Float y :- Double] (only-double x y))
(deftm converted-call [x :- Float y :- Double] (only-double (double x) y))

(deftm fold-or-three [x :- Long y :- Long] :- Long (+ x y))
(deftm fold-or-three [x :- Double y :- Double z :- Double] :- Double (+ x y z))
(dispatch/set-variadic! #'fold-or-three :fold)
(deftm missing-three [x :- Long] (fold-or-three x x x))

(defn- miss [f & args]
  (try (apply f args)
       (catch clojure.lang.ExceptionInfo e
         (select-keys (ex-data e) [:types :available-methods]))))

(deftest conversion-is-explicit
  (dotimes [_ 2]
    (is (= {:types [Float Double] :available-methods '[[double double]]}
           (miss only-double (float 1) 2.0)
           (miss missing-call (float 1) 2.0)))
    (is (= 3.0 (converted-call (float 1) 2.0)))
    (is (= {:types [Long Long Long] :available-methods '[[double double double]]}
           (miss fold-or-three 1 1 1)
           (miss missing-three 1)))
    (is (= 4 (fold-or-three 1 1 1 1)))))

(deftest signed-byte-product-widens
  (is (= 'long (:return-tag (inf/registered-call-signature 'raster.numeric/* '[byte byte]))))
  (doseq [x [Byte/MIN_VALUE (byte -1) (byte 0) Byte/MAX_VALUE]
          y [Byte/MIN_VALUE (byte -1) (byte 0) Byte/MAX_VALUE]]
    (let [product (n/* x y)]
      (is (instance? Long product))
      (is (= (* (long x) (long y)) product)))))

(deftm round-result [x :- Double] :- Float x)
(deftm round-then-widen [x :- Double] :- Double (double (round-result x)))

(deftest ieee-float-result
  (let [token (promote/type-tag Float)]
    (doseq [x [0.0 -0.0 16777217.0 16777219.0 Double/MIN_VALUE Double/MAX_VALUE
               Double/NEGATIVE_INFINITY Double/POSITIVE_INFINITY Double/NaN]]
      (let [expected (unchecked-float x)]
        (is (java.util.Objects/equals expected (promote/convert token x)))
        (is (java.util.Objects/equals expected (round-result x)))
        (is (java.util.Objects/equals (double expected) (round-then-widen x)))))))

(deftm first-g (All [T] [xs :- (Array T)] :- (Array T) (raster.core/broadcast [xs] (n/+ xs xs))))
(deftm second-g (All [T] [xs :- (Array T)] :- T (raster.core/reduce! [m 0.0] [xs] (n/max m xs))))

(deftest a-compiled-method-replaces-no-other
  (let [implementation (fn [v tags]
                         (some #(when (= tags (:tags %)) (:typed-impl %))
                               (get @(:raster.core/dispatch-table (meta v)) 1)))
        before (implementation #'first-g '[doubles])]
    (is (= 2.0 (double (second-g (float-array [1 2])))))
    (is (identical? before (implementation #'first-g '[doubles])))
    (is (= [2.0 4.0] (vec (first-g (double-array [1 2])))))))
