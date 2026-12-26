(ns raster.numeric-host-test
  "raster.numeric in place of clojure.core's operators. The contract is in
  design/v0.3/numerical-model.md, Raster's operators beside Clojure's."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :refer [deftm remove-method!]]
            [raster.numeric :as n]))

(def ^:private operands
  [0 7 -3 Long/MAX_VALUE 9007199254740992 0.0 -0.0 2.5 -7.5 0.1 1e19 1e300 ##NaN ##Inf 4.9e-324
   (float 1.1) (float 3) (int 3) (int -2) 10N 9007199254740993N 1.5M nil])

(def ^:private host-type? #{Long Double clojure.lang.BigInt java.math.BigDecimal})
(defn- narrow? [x] (or (instance? Float x) (instance? Integer x)))

(defn- outcome [f args]
  (try (let [x (apply f args)]
         [(class x) (if (instance? Double x) (Double/doubleToLongBits x) x)])
       (catch Exception _ :throws)))

(defn- floating-zero-division? [args]
  (and (some #(instance? Double %) args) (every? some? args)))

(defn- operator [sym] [(ns-resolve 'clojure.core sym) (ns-resolve 'raster.numeric sym)])

(deftest the-operators-agree-with-clojure
  (doseq [op '[+ - * min max mod rem quot < <= > >= == bit-and bit-or bit-xor]
          :let [[host raster] (operator op)]
          a operands b operands
          :when (not-any? narrow? [a b])
          :let [args [a b] expected (outcome host args) actual (outcome raster args)]]
    (is (or (= expected actual)
            ;; min and max of mixed operands have the promoted type.
            (and ('#{min max} op) (not= (class a) (class b))
                 (vector? expected) (vector? actual)
                 (== (apply host args) (apply raster args)))
            ;; Clojure's own compiled and boxed forms differ in the sign of
            ;; a zero, (- -0.0 0) for example.
            (and (vector? expected) (vector? actual)
                 (= Double (first expected) (first actual))
                 (== 0.0 (apply host args) (apply raster args)))
            ;; They also differ in whether nil beside a NaN throws.
            (and (some nil? args) (some #(and (double? %) (Double/isNaN %)) args)
                 (some #{:throws} [expected actual])))
        (pr-str op args))))

(deftest division
  (doseq [a operands b operands :when (not-any? narrow? [a b])
          :let [args [a b] expected (outcome / args) actual (outcome n// args)]]
    (cond
      (every? #(instance? Long %) args)
      (is (= [Double (Double/doubleToLongBits (clojure.core// (double a) (double b)))] actual) (pr-str args))
      ;; Clojure's compiled division of doubles is IEEE division; only its
      ;; boxed form throws at zero.
      (and (floating-zero-division? args) (zero? b) (every? #(or (instance? Double %) (instance? Long %)) args))
      (is (= [Double (Double/doubleToLongBits (clojure.core// (double a) (double b)))] actual) (pr-str args))
      ;; Beside a NaN, Clojure's compiled form throws and its boxed form
      ;; does not.
      (some nil? args) (is (or (= :throws actual) (= expected actual)) (pr-str args))
      :else (is (= expected actual) (pr-str args)))))

(deftest one-operand
  (doseq [op '[+ - * min max abs zero? pos? neg? even? odd? < == bit-not]
          :let [[host raster] (operator op)]
          x operands
          ;; clojure.core/< and == accept anything alone, also nil.
          :when (not (or (narrow? x) (and (nil? x) ('#{< == min max} op))))]
    (is (= (outcome host [x]) (outcome raster [x])) (pr-str op x)))
  (is (= [0.25 0.25 Double/POSITIVE_INFINITY] [(n// 4) (n// 4.0) (n// 0)])))

(deftest any-number-of-operands
  (doseq [op '[+ - * min max < <= > >= == bit-and bit-or bit-xor]
          :let [[host raster] (operator op)]
          args [[] [1 2 3] [3 2 1] [1 1 1] [1 3 2] [5 4 4 2] [1 2 3 4 5] [2 1 3 4 5 6]]
          :when (or (seq args) ('#{+ *} op))]
    (is (= (outcome host args) (outcome raster args)) (pr-str op args)))
  (is (= [6 0 [4 6] '(1 2 3) '(3 2 1)]
         [(reduce n/+ [1 2 3]) (reduce n/+ []) (mapv n/+ [1 2] [3 4])
          (sort n/< [3 1 2]) (sort-by - n/< [3 1 2])]))
  (is (fn? n/+)))

(deftest float-and-integer-stay-narrow
  (doseq [op [n/+ n/- n/* n// n/min n/max n/mod n/rem n/quot]
          other [(float 2) 2 (int 2)]]
    (is (instance? Float (op (float 7) other)))
    (is (instance? Float (op other (float 7)))))
  (is (instance? Double (n/+ (float 1) 1.0)))
  (is (= [Integer Integer Integer] (map class [(n/+ (int 1) (int 2)) (n/max (int 1)) (n/quot (int 7) (int 2))])))
  ;; Comparison does not round a Long to Float.
  (is (n/> 16777217 (float 16777216)))
  (is (n/< 9007199254740992 9007199254740993N)))

;; The same operators compiled.
(deftm chain-d [x :- Double y :- Double z :- Double] :- Boolean (n/< x y z))
(deftm within [x :- Double] :- Boolean (n/<= 0.0 x 1.0))
(deftm rem-ld [x :- Long y :- Double] :- Double (rem x y))
(deftm quot-ld [x :- Long y :- Double] :- Double (quot x y))
(deftm rem-dl [x :- Double y :- Long] :- Double (rem x y))
(deftm rem-ff [x :- Float y :- Float] :- Float (rem x y))
(deftm rem-ol [x :- Object y :- Long] (rem x y))
(deftm rem-let [x :- Double] :- Double (let [r (rem x 1.0)] (n/+ r 0.5)))
(deftm order [seen :- Object x :- Double]
  (n/< (do (vswap! seen conj 1) x) (do (vswap! seen conj 2) 0.0) (do (vswap! seen conj 3) 1.0)))

(deftest compiled-forms
  (doseq [x [1.0 2.0 ##NaN] y [1.0 2.0] z [0.0 2.0 3.0]]
    (is (= (< x y z) (chain-d x y z))))
  (is (= [true true true false false] (map within [0.0 0.5 1.0 1.5 -0.1])))
  ;; Each operand is evaluated once, before the first comparison decides.
  (let [seen (volatile! [])]
    (is (false? (order seen 5.0)))
    (is (= [1 2 3] @seen)))
  (testing "rem and quot take their carrier from both operands"
    (is (= (rem 7 2.5) (rem-ld 7 2.5)))
    (is (= (quot 1 0.5) (quot-ld 1 0.5)))
    (is (= (rem 7.5 2) (rem-dl 7.5 2)))
    (is (= (float (rem (float 7) (float 2.3))) (rem-ff (float 7) (float 2.3))))
    (is (= (rem 99999999999 7) (rem-ol 99999999999 7)))
    (is (= 0.75 (rem-let 3.25)))
    (is (thrown? ArithmeticException (rem-dl 1.0 0)))))

(deftm scalar-d [x :- Double] :- Double x)
(deftm array-d [xs :- (Array double)] :- Boolean (nil? xs))

(deftest nil-is-no-number
  (dotimes [_ 2]
    (is (thrown? clojure.lang.ExceptionInfo (scalar-d nil)))
    (is (true? (array-d nil)))
    (is (thrown? NullPointerException (n/* 2.0 nil)))))

(deftm revised [x :- Long] :- Long 1)
(deftm revised-number [x :- Number] :- Long 1)

(deftest a-remembered-selection-follows-definitions
  (is (= [1 1] [(revised 5) (revised-number 5)]))
  (try
    (binding [*ns* (the-ns 'raster.numeric-host-test)]
      (eval '(raster.core/deftm revised [x :- Long] :- Long 2))
      (eval '(raster.core/deftm revised-number [x :- Long] :- Long 2)))
    (is (= [2 2 1] [(revised 5) (revised-number 5) (revised-number 5N)]))
    (finally (remove-method! #'revised-number '[long])))
  (is (= 1 (revised-number 5))))

(deftm two-ways [x :- Double] :- Boolean (if (n/< x 1.0) true false))
(deftm or-false [x :- Double] :- Object (if (n/< x 1.0) 1 false))

(deftest a-literal-false-is-a-branch
  (is (= [true false 1 false] [(two-ways 0.0) (two-ways 2.0) (or-false 0.0) (or-false 2.0)])))
