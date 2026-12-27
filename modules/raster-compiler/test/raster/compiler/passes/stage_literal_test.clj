(ns raster.compiler.passes.stage-literal-test
  "The literal rule on both routes: a number literal takes the carrier of the
  value it meets. The staged program, compiled, and the lazy JIT return what the
  rule says, written out by hand, in class and bits."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast reduce! scan]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.stage :as s]
            [raster.compiler.passes.stage-workloads :as w]))

;; Generic (-g) and concrete float (-f).
(r/deftm seed-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a xs))))
(r/deftm seed-f [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a xs)))
(r/deftm mulc-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* 0.1 xs))))
(r/deftm mulc-f [xs :- (Array float)] :- (Array float) (broadcast [xs] (n/* 0.1 xs)))
(r/deftm mulc-fold-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/* 0.1 xs)))))
(r/deftm mulc-fold-f [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/* 0.1 xs))))
(r/deftm addc-fold-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/+ xs 1.0)))))
(r/deftm addc-fold-f [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/+ xs 1.0))))
(r/deftm imul-map-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* 2 xs))))
(r/deftm imul-map-f [xs :- (Array float)] :- (Array float) (broadcast [xs] (n/* 2 xs)))
(r/deftm let-map-g (All [T] [xs :- (Array T)] :- (Array T) (let [h 0.1] (broadcast [xs] (n/* h xs)))))
(r/deftm let-fold-g (All [T] [xs :- (Array T)] :- Double (let [z 0.0] (reduce! [a z] [xs] (n/+ a xs)))))
(r/deftm halved-g (All [T] [xs :- (Array T)] :- T (n/* 0.5 (reduce! [a 0.0] [xs] (n/+ a xs)))))
(r/deftm scan-g (All [T] [xs :- (Array T)] :- (Array T) (scan [a 0.0] [xs] (n/+ a xs))))
(r/deftm alpha-t (All [T] [alpha :- T, xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* alpha xs))))
(r/deftm near-range-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* -1.0e38 xs))))
;; A literal seed whose update has no method for mixed carriers.
(r/deftm max-fold-g (All [T] [xs :- (Array T)] :- T (reduce! [m 0.0] [xs] (n/max m xs))))
(r/deftm max-scan-g (All [T] [xs :- (Array T)] :- (Array T) (scan [m 0.0] [xs] (n/max m xs))))
;; Two steps, as nn/cross-entropy's floor.
(r/deftm floor-fold-g (All [T] [xs :- (Array T)] :- T (reduce! [a 0.0] [xs] (n/+ a (n/max 1e-15 xs)))))

;; An integer literal operand.
(r/deftm int-scale-g (All [T] [xs :- (Array T)] :- T (n/* 2 (reduce! [a 0.0] [xs] (n/+ a xs)))))
(r/deftm int-max-g (All [T] [xs :- (Array T)] :- T (n/max 3 (reduce! [a 0.0] [xs] (n/+ a xs)))))
(r/deftm int-pow-g (All [T] [xs :- (Array T)] :- T (n/pow (reduce! [a 0.0] [xs] (n/+ a xs)) 2)))

;; Outside the staged fragment for reasons other than literals.
(r/deftm relu-map-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (if (n/> xs 0.0) xs 0.0))))
(r/deftm const-map-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] 1.0)))
(r/deftm max-from-g (All [T] [a :- Double, xs :- (Array T)] :- Double (reduce! [m a] [xs] (n/max m xs))))
(r/deftm alpha-fold-g (All [T] [alpha :- Double, xs :- (Array T)] :- Double
                       (reduce! [a 0.0] [xs] (n/+ a (n/* alpha xs)))))

;; A literal beside a value or a fold of another carrier than the elements.
(r/deftm let-map-f [xs :- (Array float)] :- (Array float) (let [h 0.1] (broadcast [xs] (n/* h xs))))
(r/deftm scan-f [xs :- (Array float)] :- (Array float) (scan [a 0.0] [xs] (n/+ a xs)))
(r/deftm widened-fold [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/to-double xs))))
(r/deftm widened-fold-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/to-double xs)))))
(r/deftm alpha-d-fold [alpha :- Double, xs :- (Array float)] :- Double
  (reduce! [a 0.0] [xs] (n/+ a (n/* alpha xs))))
(r/deftm mixed-lit [xs :- (Array float), ys :- (Array double)] :- Double
  (reduce! [a 0.0] [ys] (n/+ a (n/* 0.1 ys))))
(r/deftm mixed-let [xs :- (Array float), ys :- (Array double)] :- Double
  (let [h 0.1] (reduce! [a 0.0] [ys] (n/+ a (n/* h ys)))))
(r/deftm long-half [xs :- (Array long)] (broadcast [xs] (n/* 0.5 xs)))
(r/deftm scaled-sum (All [T] [xs :- (Array T)] :- Double
                      (n/* 0.1 (n/to-double (reduce! [a 0.0] [xs] (n/+ a xs))))))
(r/deftm overflow-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* 1e40 xs))))
(r/deftm both-carriers [xs :- (Array float), ys :- (Array double)] :- Double
  (let [h 0.1]
    (n/+ (n/to-double (reduce! [a 0.0] [xs] (n/+ a (n/* h xs))))
         (reduce! [b 0.0] [ys] (n/+ b (n/* h ys))))))

;; ---- the rule by hand ----------------------------------------------

(defn- sum [T xs] (reduce #(T (+ %1 %2)) (T 0.0) xs))
(defn- times [T c xs] (map #(T (* (T c) %)) xs))
(defn- plus [T c xs] (map #(T (+ (T c) %)) xs))
(defn- maximum [T x y] (T (Math/max (double (T x)) (double y))))

(def ^:private by-rule
  "The value of each method, given the rounding T to the carrier of its elements."
  {#'seed-g (fn [T xs] (double (sum T xs)))
   #'let-fold-g (fn [T xs] (double (sum T xs)))
   #'mulc-g (fn [T xs] (times T 0.1 xs))
   #'let-map-g (fn [T xs] (times T 0.1 xs))
   #'mulc-fold-g (fn [T xs] (double (sum T (times T 0.1 xs))))
   #'addc-fold-g (fn [T xs] (double (sum T (plus T 1.0 xs))))
   #'imul-map-g (fn [T xs] (times T 2 xs))
   #'halved-g (fn [T xs] (T (* (T 0.5) (sum T xs))))
   #'scan-g (fn [T xs] (rest (reductions #(T (+ %1 %2)) (T 0.0) xs)))
   #'near-range-g (fn [T xs] (times T -1.0e38 xs))
   #'max-fold-g (fn [T xs] (reduce #(maximum T %1 %2) (T 0.0) xs))
   #'max-scan-g (fn [T xs] (rest (reductions #(maximum T %1 %2) (T 0.0) xs)))
   #'floor-fold-g (fn [T xs] (sum T (map #(maximum T 1e-15 %) xs)))
   #'const-map-g (fn [T xs] (map (constantly (T 1.0)) xs))
   #'int-scale-g (fn [T xs] (T (* (T 2) (sum T xs))))
   #'int-max-g (fn [T xs] (maximum T 3 (sum T xs)))
   #'int-pow-g (fn [T xs] (T (Math/pow (double (sum T xs)) 2.0)))
   ;; In double whatever the elements are.
   #'widened-fold-g (fn [_ xs] (sum double xs))
   #'scaled-sum (fn [T xs] (* 0.1 (double (sum T xs))))})

(def ^:private at-float
  "The concrete methods over float arrays, as the generic ones."
  {#'seed-f #'seed-g, #'mulc-f #'mulc-g, #'mulc-fold-f #'mulc-fold-g, #'addc-fold-f #'addc-fold-g
   #'imul-map-f #'imul-map-g, #'let-map-f #'let-map-g, #'scan-f #'scan-g, #'widened-fold #'widened-fold-g})

;; ---- the comparison ------------------------------------------------

(def ^:private rounding {:float unchecked-float :double double})
(def ^:private specials [##NaN -0.0 0.0 ##Inf ##-Inf 1.4e-45 3e38 -3.4e38 0.37 -2.5 2e19 -1e-40 1.25])
(def ^:private inputs
  (vec (for [values [#(w/values % 0) #(mapv (fn [i] (specials (mod (* 5 i) (count specials)))) (range %))]
             k [0 1 17]]
         (values k))))
(defn- array [dtype xs] (if (= :float dtype) (float-array (map unchecked-float xs)) (double-array xs)))
(defn- seen [y] [(class y) (lt/bits [y])])

(defn- returns
  "`f`, a route of v, returns `expected`, a function of the arrays, on the
  arguments that `args` makes from numbers."
  [f v dtype args expected]
  (doseq [xs inputs
          :let [xs (args xs)
                y (apply expected (map #(if (number? %) % (vec %)) xs))
                y (if (number? y) y (array (if (or (= :double dtype) (instance? Double (first y))) :double :float) y))]]
    (is (= (seen y) (seen (apply f xs))) (str v " " dtype " " (mapv #(if (number? %) % (vec %)) xs)))))

(defn- agree
  "Both routes return `expected`."
  [v dtype args expected]
  (let [{f :fn :as compiled} (jvm/compile-staged v :dtype dtype)]
    (is (some? f) (str v " " dtype " " (dissoc compiled :fn)))
    (doseq [f (remove nil? [v f])] (returns f v dtype args expected))))

(deftest generic-methods-by-the-rule
  (doseq [[v expected] by-rule, dtype [:float :double]]
    (agree v dtype #(vector (array dtype %)) (partial expected (rounding dtype)))))

(deftest concrete-methods-by-the-rule
  (doseq [[v g] at-float]
    (agree v nil #(vector (array :float %)) (partial (by-rule g) unchecked-float))))

(deftest a-scalar-argument-keeps-its-carrier
  (doseq [dtype [:float :double] :let [T (rounding dtype)]]
    (agree #'alpha-t dtype #(vector (T 0.3) (array dtype %)) (fn [alpha xs] (times T alpha xs))))
  (agree #'max-from-g :double #(vector 0.5 (array :double %)) (fn [a xs] (reduce #(maximum double %1 %2) a xs)))
  (agree #'alpha-fold-g :double #(vector 0.3 (array :double %)) (fn [a xs] (sum double (times double a xs)))))

(deftest arrays-of-two-carriers
  ;; Each use of a literal, bound by a name or not, has the carrier it meets there.
  (let [both #(vector (array :float %) (array :double (map (partial * 1.1) %)))]
    (doseq [v [#'mixed-lit #'mixed-let]] (agree v nil both (fn [_ ys] (sum double (times double 0.1 ys)))))
    (agree #'both-carriers nil both
           (fn [xs ys] (+ (double (sum unchecked-float (times unchecked-float 0.1 xs))) (sum double (times double 0.1 ys)))))))

(deftest par-folds-at-float
  (agree #'par/sum :float #(vector (array :float %)) (comp double (partial sum unchecked-float)))
  (agree #'par/norm :float #(vector (array :float %))
         (fn [xs] (Math/sqrt (double (sum unchecked-float (map #(unchecked-float (* % %)) xs)))))))

(deftest a-float-program-holds-float-constants
  (let [{[_ facts [[_ _ _ [_ attrs]]]] :program} (s/stage #'mulc-fold-g {:dtype :float})]
    (is (= [:float] (:dtypes attrs)))
    (is (instance? Float (first (:identities attrs))))
    ;; The declared Double result is the one double value.
    (is (= {:float 2 :double 1} (frequencies (map :dtype (vals (:values facts)))))))
  (let [{:keys [program]} (s/stage #'mulc-g {:dtype :float})]
    (is (= [(Float/floatToRawIntBits (unchecked-float 0.1))]
           (keep #(when (instance? Float %) (Float/floatToRawIntBits %)) (tree-seq coll? seq (nth program 2)))))))

(deftest outside-the-fragment
  (let [declined (fn [v dtype] (dissoc (s/stage v {:dtype dtype}) :origin))
        array (fn [xs] [(array :float xs)])]
    ;; Comparisons are not admitted as region operations yet.
    (doseq [d '[float double]]
      (is (= {:declined :operation :op `n/> :tags [d d] :return-tag 'boolean} (declined #'relu-map-g (keyword d)))))
    (returns relu-map-g #'relu-map-g :float array (fn [xs] (map #(if (> % 0.0) % (float 0.0)) xs)))
    ;; A Double scalar times a float element is a mixed operation, in double.
    (doseq [[v d] [[#'alpha-d-fold nil] [#'alpha-fold-g :float]]]
      (is (= {:declined :operation :op `n/* :tags '[double float] :return-tag 'double} (declined v d)))
      (returns v v :float #(into [0.3] (array %)) (fn [a xs] (sum double (times double a xs)))))
    (is (= {:declined :array-signature :tags '[longs]} (declined #'long-half nil)))
    (is (= [0.5 1.0 1.5] (vec (long-half (long-array [1 2 3])))))))

(deftest refused-literals
  ;; 1e40 is no float: there is no method at float to stage.
  (is (= :method (:declined (s/stage #'overflow-g {:dtype :float}))))
  (agree #'overflow-g :double #(vector (array :double %)) (partial times double 1e40))
  (is (= {:declined :undecided-literal :reason :no-method :form '(n/max m xs) :op `n/max :operands '[double float]}
         (s/stage #'max-from-g {:dtype :float}))))
