(ns raster.numeric-host-test
  "raster.numeric in place of clojure.core's operators. The contract is in
  design/v0.3/numerical-model.md, Raster's operators beside Clojure's."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :refer [deftm remove-method!]]
            [raster.numeric :as n]))

(def ^:private operands
  [0 7 -3 Long/MAX_VALUE 9007199254740992 0.0 -0.0 2.5 -7.5 0.1 1e19 1e300 ##NaN ##Inf 4.9e-324
   (float 1.1) (float 3) (int 3) (int -2) 10N 9007199254740993N 1.5M nil])

(defn- power [b e] (reduce *' (repeat e b)))
(def ^:private integers
  [0 7 -3 Long/MAX_VALUE Long/MIN_VALUE (int 3) (int -2) (int 0) (short 5) (byte -4) (byte 0)
   0N 10N 9007199254740993N (biginteger 12) (biginteger 0) (power 10N 400) (- (power 10N 399)) (power 2N 1000)])

(def ^:private host-type? #{Long Double clojure.lang.BigInt java.math.BigDecimal})
(defn- narrow? [x] (or (instance? Float x) (instance? Integer x)))

(defn- observed [x] [(class x) (if (instance? Double x) (Double/doubleToLongBits x) x)])

(defn- outcome [f args]
  (try (observed (apply f args)) (catch Exception _ :throws)))

(defn- operator [sym] [(ns-resolve 'clojure.core sym) (ns-resolve 'raster.numeric sym)])

(defn- zero-valued? [x] (and (number? x) (== 0 x)))

(deftest the-operators-agree-with-clojure
  (doseq [op '[+ - * mod rem quot < <= > >= == bit-and bit-or bit-xor]
          :let [[host raster] (operator op)]
          a operands b operands
          :when (not-any? narrow? [a b])
          :let [args [a b] expected (outcome host args) actual (outcome raster args)]]
    (if (and (= ['- 0] [op b]) (= (observed -0.0) (observed a)))
      ;; IEEE subtraction, as in Clojure's compiled form. Its boxed form
      ;; adds the negated operand and loses the sign.
      (is (= (observed -0.0) actual))
      (is (= expected actual) (pr-str op args)))))

(def ^:private rank {Integer 0 Long 1 clojure.lang.BigInt 2 java.math.BigDecimal 3 Double 4})
(def ^:private converter
  {Integer int Long long clojure.lang.BigInt bigint java.math.BigDecimal bigdec Double double Float float})

(defn- promoted-class [a b]
  (let [classes [(class a) (class b)]]
    (cond (apply = classes) (class a)
          (some #{Float} classes) (if (every? #{Float Integer Long} classes) Float Double)
          :else (apply max-key rank classes))))

(defn- nil-and-nan?
  "Clojure returns NaN for nil and NaN. Here nil also fits the reference
  parameter of a loaded extension such as Dual, whose method then throws."
  [args]
  (and (some nil? args) (some #(and (double? %) (Double/isNaN %)) args)))

(deftest extrema-have-the-promoted-class
  (doseq [op '[min max] :let [[host raster] (operator op)]
          a operands b operands :let [args [a b] actual (outcome raster args)]]
    (cond
      (nil-and-nan? args) (is (contains? #{(observed ##NaN) :throws} actual) (pr-str op args))
      (some nil? args) (is (= (outcome host args) actual) (pr-str op args))
      ;; Math.min orders the two zeros; Clojure returns either operand.
      (and (every? zero-valued? args) (some double? args))
      (is (and (= Double (first actual)) (== 0.0 (raster a b))) (pr-str op args))
      :else (let [convert (converter (promoted-class a b))]
              (is (= (observed (convert (host a b))) actual) (pr-str op args)))))
  ;; Both operands are compared exactly and only the result is rounded.
  (is (= [9007199254740992N 9007199254740993N 9007199254740992.0]
         [(n/min 9007199254740992 9007199254740993N) (n/max 9007199254740992 9007199254740993N)
          (n/max 9007199254740993N 1.0)]))
  (is (= [1N 2N 1M 2M 2.0 3.0 1.0]
         [(n/min 1 2N) (n/min 3 2N) (n/min 1 2M) (n/min 3 2M) (n/max 1.0 2M) (n/max 3.0 2M) (n/min 1 2N 3.0)])))

(defn- quotient [a b]
  (let [x (double a) y (double b)]
    (if (or (zero? y) (and (Double/isFinite x) (Double/isFinite y)))
      (clojure.core// x y)
      (double (clojure.core// a b)))))

(deftest division
  (testing "two integers of any class"
    (doseq [a integers b integers]
      (is (= (observed (quotient a b)) (outcome n// [a b])) (pr-str a b)))
    (doseq [a integers]
      (is (= (observed (quotient 1 a)) (outcome n// [a])) (pr-str a)))
    (is (= [0.5 2.0 0.5 0.25 10.0 1e300 0.0 ##Inf ##-Inf ##Inf]
           [(n// 1N 2N) (n// 4N 2N) (n// 1N 2) (n// 4N) (n// (power 10N 400) (power 10N 399))
            (n// (power 10N 400) (power 10N 100)) (n// 3 (power 10N 400)) (n// (power 10N 400) 3)
            (n// (- (power 10N 400)) 3) (n// (power 10N 400) 0N)])))
  (doseq [a operands b operands
          :when (not (or (some narrow? [a b]) (every? integer? [a b])))
          :let [args [a b] expected (outcome / args) actual (outcome n// args)]]
    (cond
      ;; Clojure's compiled division of doubles is IEEE division; only its
      ;; boxed form throws at zero.
      (and (zero-valued? b) (some double? args) (every? #(or (double? %) (int? %)) args))
      (is (= (observed (clojure.core// (double a) (double b))) actual) (pr-str args))
      (nil-and-nan? args) (is (contains? #{(observed ##NaN) :throws} actual) (pr-str args))
      :else (is (= expected actual) (pr-str args)))))

(deftm big-quotient [x :- clojure.lang.BigInt y :- Long] :- Object (n// x y))
(deftm big-minimum [x :- clojure.lang.BigInt y :- Long] :- Object (n/min x y))

(deftest compiled-calls-promote-alike
  (is (= [2.5 2N 3N] [(big-quotient 5N 2) (big-minimum 3N 2) (big-minimum 3N 4)])))

(deftest arrays-without-a-method-are-refused
  (doseq [op [n/+ n/- n/* n//]
          args [[(long-array [1]) (long-array [2])] [(object-array [1]) (object-array [2])]
                [(double-array [1]) (float-array [2])]]]
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"No (method|promotion rule)" (apply op args))))
  (is (= [3.0] (vec (n/+ (double-array [1]) (double-array [2]))))))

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
