(ns raster.compiler.core.literal-test
  "The literal rule in imported programs: a number literal takes the carrier
  of the value it meets. Checked scalar methods through the differential JVM
  consumer, against the lazy JIT bit for bit, and the rule's own cases."
  (:require [clojure.test :refer [deftest is]]
            [raster.arrays :as arrays]
            [raster.core :as r]
            [raster.numeric :as n]
            [typed.cljc.analyzer.ast :as ast]
            [raster.compiler.core.checked :as c]
            [raster.compiler.core.checked-jvm :as b]
            [raster.compiler.core.specialize :as specialize]
            [raster.compiler.core.typed-expansion :as expansion]))

;; Scalar forms. Generic (-g) at float and at double;
;; concrete float (-f) with a declared result.
(r/deftm addt (All [T] [a :- T, b :- T] :- T (n/+ a b)))
(r/deftm muld [a :- Double, b :- Double] :- Double (n/* a b))
(r/deftm muld [a :- Double, b :- Float] :- Double (n/* a b))
(r/deftm ovl [a :- Double] :- Double (n/* a 3.0))
(r/deftm ovl [a :- Float] :- Float (n/* a (float 3.0)))

(r/deftm smul-g (All [T] [x :- T] :- T (n/* 0.1 x)))
(r/deftm sadd-g (All [T] [x :- T] :- T (n/+ x 1.0)))
(r/deftm imul-g (All [T] [x :- T] :- T (n/* 2 x)))
(r/deftm slet-g (All [T] [x :- T] :- T (let [h 0.1] (n/* h x))))
(r/deftm call-t-g (All [T] [x :- T] :- T (addt 0.1 x)))
(r/deftm call-d-g (All [T] [x :- T] :- Double (muld 0.1 x)))
(r/deftm call-o-g (All [T] [x :- T] :- T (n/* (ovl 0.1) x)))
(r/deftm relu-g (All [T] [x :- T] :- T (if (n/> x 0.0) x 0.0)))
(r/deftm loop-g (All [T] [x :- T, k :- Long] :- T
                  (loop [i 0 acc 0.0] (if (< i k) (recur (inc i) (n/+ acc (n/* 0.1 x))) acc))))

(r/deftm smul-f [x :- Float] :- Float (n/* 0.1 x))
(r/deftm sadd-f [x :- Float] :- Float (n/+ x 1.0))
(r/deftm imul-f [x :- Float] :- Float (n/* 2 x))
(r/deftm slet-f [x :- Float] :- Float (let [h 0.1] (n/* h x)))

(r/deftm both [x :- Float, y :- Double] :- Double
  (let [h 0.1] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm wide-int [x :- Float] :- Float (n/+ 16777217 x))
(r/deftm overflow [x :- Float] :- Float (n/* 1e40 x))
(r/deftm underflow [x :- Float] :- Float (n/* 1e-50 x))
(r/deftm near-range [x :- Float] :- Float (n/* -1.0e38 x))
(r/deftm rounded [x :- Float] :- Float (n/* 0.1 x))
(r/deftm constant-term [x :- Float] :- Float (n/* (n/+ 0.1 0.2) x))

(def ^:private inputs
  (concat (map #(unchecked-float (- (* 0.37 %) 1.1)) (range 17))
          (map unchecked-float [##NaN -0.0 0.0 ##Inf ##-Inf 1.4e-45 3e38 -3.4e38 -1e-40])))

(defn- raw [x]
  (cond (instance? Float x) [:f (Float/floatToRawIntBits x)]
        (instance? Double x) [:d (Double/doubleToRawLongBits x)]
        :else x))

(defn- method [v dtype] (r/resolve-deftm-var v (cond-> {:on-miss :self} dtype (assoc :dtype dtype))))

(defn- constants [v dtype]
  (keep (fn [[_ [op x]]] (when (= :const op) x)) (get-in (b/prepare (method v dtype)) [:program :region :body :bindings])))

(defn- declined
  "Why v is not imported, without the form."
  [v dtype]
  (dissoc (b/prepare (method v dtype)) :form :origin))

(defn- equals-lazy-jit [v dtype & extra]
  (let [{:keys [reference jvm declined]} (b/prepare (method v dtype))]
    (is (fn? jvm) (str v " " dtype " " declined))
    (when jvm
      (doseq [x (if (= :double dtype) (map double inputs) inputs)
              :let [args (cons x extra) lazy (raw (apply v args))]]
        (is (= lazy (raw (apply reference args)) (raw (apply jvm args))) (str v " " dtype " " x))))))

(deftest scalar-literals-take-the-operand-carrier
  (doseq [v [#'smul-g #'sadd-g #'imul-g #'slet-g #'call-t-g #'call-d-g #'call-o-g #'relu-g]]
    (equals-lazy-jit v :float)
    (equals-lazy-jit v :double))
  (equals-lazy-jit #'loop-g :float 3)
  (equals-lazy-jit #'loop-g :double 3)
  (doseq [v [#'smul-f #'sadd-f #'imul-f #'slet-f #'constant-term]]
    (equals-lazy-jit v nil))
  ;; No double slot is left in a float program.
  (doseq [v [#'smul-g #'sadd-g #'slet-g #'call-t-g #'relu-g]]
    (is (not-any? #{'double} (:tags (:program (b/prepare (method v :float))))) (str v))))

(deftest generic-callee-accepts-a-literal
  (is (= [[:f (Float/floatToRawIntBits (unchecked-float 0.1))]] (map raw (constants #'call-t-g :float)))))

(deftest literal-of-a-double-parameter-stays-double
  ;; muld [Double Float]: the literal is passed to a Double parameter.
  (let [{:keys [program]} (b/prepare (method #'call-d-g :float))]
    (is (= '[float double double] (:tags program)))))

(deftest let-bound-literal-adapts-per-use
  ;; Each use of h is its own constant: h·x in float, h·y in double.
  (let [{:keys [reference jvm program]} (b/prepare (method #'both nil))
        x (unchecked-float -0.73) y 0.3
        rule (+ (double (unchecked-float (* (unchecked-float 0.1) x))) (* 0.1 y))]
    (is (= #{'float 'double}
           (set (keep (fn [[id [op]]] (when (= :const op) ((:tags program) id)))
                      (get-in program [:region :body :bindings])))))
    (is (= rule (reference x y) (jvm x y) (both x y)))))

(r/deftm weigh [xs :- (Array Object) w :- (Array float)]
  (loop [i 0 acc 0.0]
    (if (n/< i (arrays/alength w)) (recur (inc i) (n/+ acc (n/* 0.1 (arrays/aget w i)))) acc)))

(deftest literals-meet-a-float-array-without-a-declared-result
  ;; Every product and every sum is rounded to float.
  (let [ws [1 2 3]
        arguments [(object-array ["a"]) (float-array ws)]
        expected (reduce #(float (+ %1 (float (* (float 0.1) %2)))) (float 0) ws)
        specialized (specialize/specialize-fn! #'weigh {:element-type 'String :element-class String})]
    (is (= (raw (float 0.6)) (raw expected)))
    (is (= (raw expected) (raw (apply weigh arguments))))
    (is (= (raw expected)
           (raw (apply (ns-resolve 'raster.compiler.core.literal-test specialized) arguments))))))

(deftest literal-range
  ;; 16777217 has no exact float, 1e40 and 1e-50 have none at all.
  (doseq [[v reason lit] [[#'wide-int :constant-inexact :integer] [#'overflow :constant-range :decimal]
                          [#'underflow :constant-range :decimal]]]
    (is (= {:declined :undecided-literal :reason reason :operands [lit 'float]} (dissoc (declined v nil) :op)) (str v)))
  (equals-lazy-jit #'near-range nil)
  (is (= [(unchecked-float 0.1)] (constants #'rounded nil))))

;; Fold seeds: a carry is typed by its seed and its updates.
(r/deftm const-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m 0.0] [xs] (n/max m xs))))
(r/deftm let-seed (All [T] [xs :- (Array T)] :- T (let [z 0.0] (r/reduce! [m z] [xs] (n/max m xs)))))
(r/deftm term-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m (n/neg-inf-val 0.0)] [xs] (n/max m xs))))
(r/deftm param-seed (All [T] [a :- T, xs :- (Array T)] :- T (r/reduce! [m a] [xs] (n/max m xs))))
(r/deftm int-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m 0] [xs] (n/max m xs))))

(defn- carries
  "The carrier of the carry of each fold."
  [v dtype]
  (let [{:keys [ast kind-of]} (c/checked (method v dtype))]
    (vec (for [{:keys [op scopes]} (tree-seq (comp seq ast/children) ast/children ast) :when (= ::expansion/kept op)]
           (:tag (kind-of (first (:params (first scopes)))))))))

(defn- refused [v dtype]
  (try (carries v dtype) (catch clojure.lang.ExceptionInfo e (select-keys (ex-data e) [:declined :reason :operands]))))

(deftest literal-seeded-carry
  (doseq [v [#'const-seed #'let-seed #'term-seed #'int-seed #'param-seed] d '[float double]]
    (is (= [d] (carries v (keyword d))) (str v " " d)))
  ;; An integer seed takes the element carrier, a decimal one is no long, and
  ;; max has no method for a double and a long.
  (is (= '[long] (carries #'int-seed :long)))
  (is (= '{:declined :undecided-literal :reason :no-method :operands [double long]} (refused #'const-seed :long))))

;; Literal terms: a call of literals is a literal value where its method
;; returns the carrier of its operands. A conversion of a literal is not one:
;; it is a value of the conversion's carrier.
(r/deftm sqrt-term-g (All [T] [x :- T] :- T (n/* (n/sqrt 2.0) x)))
(r/deftm conversion-operand [y :- Double] :- Double (n/* (n/to-float 0.1) y))
(r/deftm conversion-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m (n/to-float 0.0)] [xs] (n/max m xs))))
(r/deftm conversion-fold [xs :- (Array double)] :- Double (r/reduce! [a (n/to-float 0.0)] [xs] (n/+ a xs)))
(r/deftm cast-fold [xs :- (Array double)] :- Double (r/reduce! [a (float 0.0)] [xs] (n/+ a xs)))

(deftest literal-terms
  ;; A term is computed at the carrier of its literals and converted as one value.
  (is (= '[float double double float float] (:tags (:program (b/prepare (method #'sqrt-term-g :float))))))
  (doseq [d [:float :double]] (equals-lazy-jit #'sqrt-term-g d))
  ;; The product is d2f(0.1)·y in double.
  (is (= [0.1] (constants #'conversion-operand nil)))
  (let [{:keys [jvm]} (b/prepare (method #'conversion-operand nil))]
    (doseq [y [3.0 -0.7 1e300]]
      (is (= (* (double (unchecked-float 0.1)) y) (jvm y) (conversion-operand y)))))
  ;; A converted seed is a value of its carrier: a float carry over float
  ;; elements, which a double update widens. max has no method for both.
  (is (= '[float] (carries #'conversion-seed :float)))
  (is (= '{:declined :undecided-literal :reason :no-method :operands [float double]} (refused #'conversion-seed :double)))
  (doseq [v [#'conversion-fold #'cast-fold]]
    (is (= '[double] (carries v nil)) (str v))
    (is (= 3.5 (v (double-array [1.0 2.5]))) (str v))))

;; A literal value under a name.
(r/deftm aliased [x :- Float y :- Double] :- Double
  (let [a 0.1 h a] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm shared-term [x :- Float y :- Double] :- Double
  (let [h (n/+ 0.1 0.2)] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm through-a-term [x :- Float k :- Long] :- Double
  (loop [i 0 a 0.0] (if (< i k) (recur (inc i) (n/+ a 0.1)) (n/to-double (n/* (n/+ a 0.1) x)))))

(defn- rounded-to-float [x] (double (float x)))

(deftest a-named-literal-value-is-converted-where-it-is-used
  (let [answers (fn [v & args] (let [{:keys [jvm reference]} (b/prepare (method v nil))] (map #(apply % args) [v jvm reference])))
        tenths (fn [round k] (nth (iterate #(round (+ % 0.1)) 0.0) k))]
    (doseq [[v value] [[#'aliased 0.1] [#'shared-term (+ 0.1 0.2)]]]
      (is (= (repeat 3 (rounded-to-float value)) (answers v (float 1) 0.0)) (str v))
      (is (= (repeat 3 value) (answers v (float 0) 1.0)) (str v)))
    ;; The carry of literals stays double and is rounded once, at the product.
    (doseq [k [1 1000]]
      (is (= (repeat 3 (rounded-to-float (tenths double (inc k)))) (answers #'through-a-term (float 1) k)) (str k)))
    (is (= 3 (count (set [(tenths double 1001) (rounded-to-float (tenths double 1001)) (tenths rounded-to-float 1001)]))))))

;; Literal-seeded carries: the least carrier all updates and uses fit, as a
;; fixpoint over all carries at once.
(r/deftm two-carries [xf :- Float, yd :- Double, k :- Long] :- Double
  (loop [i 0 a 0.0 b 0.0]
    (if (< i k)
      (if (n/> xf (float 0)) (recur (inc i) (n/+ a b) (n/+ b yd)) (recur (inc i) (n/+ a xf) b))
      (n/+ a b))))
(r/deftm two-carries-swapped [xf :- Float, yd :- Double, k :- Long] :- Double
  (loop [i 0 b 0.0 a 0.0]
    (if (< i k)
      (if (n/> xf (float 0)) (recur (inc i) (n/+ b yd) (n/+ a b)) (recur (inc i) b (n/+ a xf)))
      (n/+ a b))))
;; The review's c1b: the use (n/to-double a) is also a demand on a.
(r/deftm two-carries-use [xf :- Float, yd :- Double, k :- Long] :- Double
  (loop [i 0 a 0.0 b 0.0]
    (if (< i k)
      (if (n/> xf (float 0)) (recur (inc i) (n/+ a b) (n/+ b yd)) (recur (inc i) (n/+ a xf) b))
      (n/+ (n/to-double a) b))))
;; The review's c1: a recurrence that converts is not a literal.
(r/deftm converted-recurrence [xf :- Float, yd :- Double, k :- Long] :- Double
  (loop [i 0 a 0.0 b 0.0]
    (if (< i k)
      (if (n/> xf (float 0)) (recur (inc i) (n/+ a xf) b) (recur (inc i) (n/to-double (n/+ a b)) (n/+ b yd)))
      (n/+ (n/to-double a) b))))
(r/deftm float-and-double [xf :- Float, yd :- Double, k :- Long] :- Double
  (loop [i 0 a 0.0 b 0.0]
    (if (< i k) (recur (inc i) (n/+ a xf) (n/+ b yd)) (n/+ (n/to-double (n/* a xf)) b))))
(r/deftm float-and-double-swapped [xf :- Float, yd :- Double, k :- Long] :- Double
  (loop [i 0 b 0.0 a 0.0]
    (if (< i k) (recur (inc i) (n/+ b yd) (n/+ a xf)) (n/+ (n/to-double (n/* a xf)) b))))

(defn- two-carries-reference
  "Hand-written: both carries in double."
  [first-branch? xf yd k]
  (loop [i 0 a 0.0 b 0.0]
    (if (< i k)
      (if (first-branch? xf) (recur (inc i) (+ a b) (+ b yd)) (recur (inc i) (+ a (double xf)) b))
      [a b])))

(defn- loop-carriers [v]
  (let [{:keys [program declined]} (b/prepare (method v nil))
        exits (fn exits [{:keys [bindings exit]}]
                (concat (mapcat (fn [[_ [op arg]]] (when (= :block op) (exits arg))) bindings)
                        (case (first exit)
                          :loop (cons (second exit) (exits (nth exit 3)))
                          :if (concat (exits (nth exit 2)) (exits (nth exit 3)))
                          nil)))]
    (is (nil? declined) (str v " " declined))
    (mapv (:tags program) (first (exits (get-in program [:region :body]))))))

(deftest literal-seeded-carries-are-a-least-fixpoint
  (is (= '[long double double] (loop-carriers #'two-carries) (loop-carriers #'two-carries-swapped)
         (loop-carriers #'two-carries-use) (loop-carriers #'converted-recurrence)))
  (is (= '[long float double] (loop-carriers #'float-and-double)))
  (is (= '[long double float] (loop-carriers #'float-and-double-swapped)))
  (doseq [xf (map unchecked-float [0.1 -0.1 0.37]) yd [0.1 -1.7] k [0 1 2 5]
          :let [[a b] (two-carries-reference #(> % 0) xf yd k)]]
    (doseq [v [#'two-carries #'two-carries-swapped]
            :let [{:keys [jvm reference]} (b/prepare (method v nil))]]
      (is (= (raw (+ a b)) (raw (jvm xf yd k)) (raw (reference xf yd k)) (raw (v xf yd k))) (str v " " xf " " yd " " k)))
    (let [{:keys [jvm]} (b/prepare (method #'two-carries-use nil))]
      (is (= (raw (+ a b)) (raw (jvm xf yd k)) (raw (two-carries-use xf yd k)))))
    ;; c1 takes the branches the other way round.
    (let [{:keys [jvm]} (b/prepare (method #'converted-recurrence nil))
          [a b] (loop [i 0 a 0.0 b 0.0]
                  (if (< i k)
                    (if (> xf 0) (recur (inc i) (+ a (double xf)) b) (recur (inc i) (+ a b) (+ b yd)))
                    [a b]))]
      (is (= (raw (+ a b)) (raw (jvm xf yd k)) (raw (converted-recurrence xf yd k)))))))
