(ns raster.compiler.core.literal-test
  "The literal rule in the checked importer (adapt-literals) and the
  checker: a number literal takes the carrier of the value it meets.
  Checked scalar methods through the differential JVM consumer, against
  the lazy JIT bit for bit, and the rule's own cases."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.core.checked :as c]
            [raster.compiler.core.checked-jvm :as b]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.tc-extensions :as tc]))

;; Research section A, scalar forms. Generic (-g) at float and at double;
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
  (doseq [v [#'smul-g #'sadd-g #'slet-g #'call-t-g #'call-o-g #'relu-g]]
    (is (not-any? #{'double} (:tags (:program (b/prepare (method v :float))))) (str v))))

(deftest generic-callee-accepts-a-literal
  ;; The checker unifies (addt 0.1 x) at T = float: the literal is checked
  ;; against the parameter, not as (Val 0.1).
  (is (some? (c/checked (method #'call-t-g :float))))
  (let [{:keys [program]} (b/prepare (method #'call-t-g :float))]
    (is (= [:f (Float/floatToRawIntBits (unchecked-float 0.1))]
           (raw (some (fn [[_ [op v]]] (when (= :const op) v)) (get-in program [:region :body :bindings])))))))

(deftest literal-of-a-double-parameter-stays-double
  ;; muld [Double Float]: the literal is passed to a Double parameter.
  (let [{:keys [program]} (b/prepare (method #'call-d-g :float))]
    (is (= '[float double double] (:tags program)))))

(deftest let-bound-literal-adapts-per-use
  ;; Each use of h is its own constant: h·x in float, h·y in double. The
  ;; lazy JIT narrows h for the whole method (dtype float) and differs.
  (let [{:keys [reference jvm program]} (b/prepare (method #'both nil))
        x (unchecked-float -0.73) y 0.3
        rule (+ (double (unchecked-float (* (unchecked-float 0.1) x))) (* 0.1 y))]
    (is (= #{'float 'double}
           (set (keep (fn [[id [op]]] (when (= :const op) ((:tags program) id)))
                      (get-in program [:region :body :bindings])))))
    (is (= rule (reference x y) (jvm x y)))
    (is (not= rule (both x y)))))

(deftest integer-literal-rounds-to-nearest-like-l2f
  ;; The specification: an integer literal adapts to a floating carrier by
  ;; the conversion of that pair, rounded to nearest. 16777217 at float is
  ;; 16777216.
  (is (= (float 16777216) (c/literal-value 16777217 'float)))
  (let [{:keys [program jvm]} (b/prepare (method #'wide-int nil))]
    (is (= [(float 1.6777216E7)]
           (keep (fn [[_ [op v]]] (when (= :const op) v)) (get-in program [:region :body :bindings]))))
    (is (= (raw (wide-int (float 0.5))) (raw (jvm (float 0.5)))))))

(deftest literal-range
  (is (= {:declined :literal-range :literal 1e40 :carrier 'float} (b/prepare (method #'overflow nil))))
  (is (= {:declined :literal-range :literal 1e-50 :carrier 'float} (b/prepare (method #'underflow nil))))
  (equals-lazy-jit #'near-range nil)
  (let [{:keys [program]} (b/prepare (method #'rounded nil))]
    (is (= [(unchecked-float 0.1)]
           (keep (fn [[_ [op v]]] (when (= :const op) v)) (get-in program [:region :body :bindings])))))
  ;; Non-finite literals keep their value.
  (is (= Float/NEGATIVE_INFINITY (c/literal-value ##-Inf 'float)))
  (is (Float/isNaN (c/literal-value ##NaN 'float)))
  (is (= 2.0 (c/literal-value 2 'double)))
  (is (= {:declined :literal-range :literal 3000000000 :carrier 'int}
         (try (c/literal-value 3000000000 'int) (catch clojure.lang.ExceptionInfo e (ex-data e))))))

;; Fold seeds. The checker types a carry seeded by a literal by its
;; recurrence; the seed is a literal by the importer's own decision
;; (c/literal-seed).
(r/deftm const-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m 0.0] [xs] (n/max m xs))))
(r/deftm let-seed (All [T] [xs :- (Array T)] :- T (let [z 0.0] (r/reduce! [m z] [xs] (n/max m xs)))))
(r/deftm term-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m (n/neg-inf-val 0.0)] [xs] (n/max m xs))))
(r/deftm param-seed (All [T] [a :- T, xs :- (Array T)] :- T (r/reduce! [m a] [xs] (n/max m xs))))
(r/deftm int-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m 0] [xs] (n/max m xs))))

(defn- carries [v dtype]
  (let [out (volatile! [])]
    (letfn [(walk [n]
              (when (and (map? n) (:op n))
                (when-let [{:keys [carry recurrence]} (tc/array-region n)]
                  (vswap! out conj [(inf/checked-node-tag carry) recurrence]))
                (doseq [k (:children n) :let [x (get n k)]]
                  (if (vector? x) (run! walk x) (walk x)))))]
      (walk (c/checked (method v dtype))))
    @out))

(deftest literal-seeded-carry
  (doseq [v [#'const-seed #'let-seed #'term-seed] d '[float double]]
    (is (= [[d d]] (carries v (keyword d))) (str v " " d)))
  ;; A decimal seed over long elements: the carry is double, and max has no
  ;; typed [double long] method. An integer seed takes the element carrier.
  (is (= :checker (try (c/checked (method #'const-seed :long)) (catch clojure.lang.ExceptionInfo e (:declined (ex-data e))))))
  (doseq [d '[float double long]]
    (is (= [[d d]] (carries #'int-seed (keyword d))) (str d)))
  ;; A parameter seed keeps its own type.
  (is (= '[[float nil]] (carries #'param-seed :float))))

(deftest literal-seed-is-the-importers-decision
  (let [ast (c/checked (method #'term-seed :float))
        seed (volatile! nil)]
    (letfn [(walk [n]
              (when (and (map? n) (:op n))
                (when-let [{:keys [carry]} (tc/array-region n)] (vreset! seed (:init carry)))
                (doseq [k (:children n) :let [x (get n k)]]
                  (if (vector? x) (run! walk x) (walk x)))))]
      (walk ast))
    (is (= {:lit :decimal} (c/literal-seed @seed {})))
    (is (= {:lit :decimal} (c/literal-seed (first (:args @seed)) {})))
    (is (= 'float (c/carry-carrier {:lit :decimal} '[float])))
    (is (= 'double (c/carry-carrier {:lit :decimal} '[long])))
    (is (= 'long (c/carry-carrier {:lit :integer} '[long])))
    (is (= 'double (c/carry-carrier {:lit :decimal} '[float double])))
    (is (nil? (c/carry-carrier {:lit :decimal} '[Number])))))

;; Literal terms. A call of literals is a literal term when, for each
;; carrier its literals fit, the method there returns that carrier. A
;; conversion of a literal is not one: it is a value of the conversion's
;; carrier.
(r/deftm sqrt-term-g (All [T] [x :- T] :- T (n/* (n/sqrt 2.0) x)))
(r/deftm conversion-operand [y :- Double] :- Double (n/* (n/to-float 0.1) y))
(r/deftm conversion-seed (All [T] [xs :- (Array T)] :- T (r/reduce! [m (n/to-float 0.0)] [xs] (n/max m xs))))
(r/deftm conversion-fold [xs :- (Array double)] :- Double (r/reduce! [a (n/to-float 0.0)] [xs] (n/+ a xs)))
(r/deftm cast-fold [xs :- (Array double)] :- Double (r/reduce! [a (float 0.0)] [xs] (n/+ a xs)))

(defn- literals [v dtype]
  (set (map (juxt :value :carrier :term) (vals (:literals (:program (b/prepare (method v dtype))))))))

(deftest literal-terms
  ;; n/sqrt, n/+ and a generic with [Float] and [Double] methods returning
  ;; their own carrier: terms, taken at the consumer's carrier.
  (is (= #{[2.0 'float true]} (literals #'sqrt-term-g :float)))
  (is (= #{[2.0 'double true]} (literals #'sqrt-term-g :double)))
  (is (= #{[0.1 'float true]} (literals #'call-o-g :float)))
  (is (= #{[0.1 'float true] [0.2 'float true]} (literals #'constant-term nil)))
  (equals-lazy-jit #'sqrt-term-g :float)
  (equals-lazy-jit #'sqrt-term-g :double)
  ;; (n/to-float 0.1) is a float: its literal meets to-float alone and
  ;; defaults to double; the product is d2f(0.1)·y in double.
  (is (= #{[0.1 'double false]} (literals #'conversion-operand nil)))
  (let [{:keys [jvm]} (b/prepare (method #'conversion-operand nil))]
    (doseq [y [3.0 -0.7 1e300]]
      (is (= (* (double (unchecked-float 0.1)) y) (jvm y) (conversion-operand y)))))
  ;; A seed that converts a literal keeps its carrier: the carry is typed as
  ;; written, float over float elements; over doubles max has no
  ;; [float double] method.
  (is (= '[[float nil]] (carries #'conversion-seed :float)))
  (is (= :checker (try (c/checked (method #'conversion-seed :double))
                       (catch clojure.lang.ExceptionInfo e (:declined (ex-data e))))))
  ;; A float seed over a double fold, as for a host cast: the checker
  ;; declines it (the recurrence is double, the carry float).
  (doseq [v [#'conversion-fold #'cast-fold]]
    (is (= :checker (try (c/checked (method v nil)) (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))
        (str v))))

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
