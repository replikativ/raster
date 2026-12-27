(ns raster.ad.float-carry-test
  "Gradients through a scan, a reduction and a loop whose carry is a `float`:
  against finite differences and against the same program at `double`."
  (:refer-clojure :exclude [aget aset alength + - * /])
  (:require [clojure.test :refer [deftest is testing]]
            [raster.ad.jvp :as jvp]
            [raster.ad.reverse :as rev]
            [raster.arrays :refer [aget alength aset]]
            [raster.compiler.pipeline :as pipeline]
            [raster.core :refer [deftm]]
            [raster.numeric :refer [+ - * /]]
            [raster.par :as par]))

(deftm float-scan [w :- Float xs :- (Array float) n :- Long] :- Float
  (let [out (float-array n)
        hs (par/scan out h 0.0 i n float (+ (* w h) (* (aget xs i) (aget xs i))))]
    (aget hs (clojure.core/dec n))))
(deftm double-scan [w :- Double xs :- (Array double) n :- Long] :- Double
  (let [out (double-array n)
        hs (par/scan out h 0.0 i n double (+ (* w h) (* (aget xs i) (aget xs i))))]
    (aget hs (clojure.core/dec n))))

(deftm float-reduce [w :- Float xs :- (Array float) n :- Long] :- Float
  (par/reduce h 1.0 i n (+ (* w h) (* (aget xs i) (aget xs i)))))
(deftm double-reduce [w :- Double xs :- (Array double) n :- Long] :- Double
  (par/reduce h 1.0 i n (+ (* w h) (* (aget xs i) (aget xs i)))))

(deftm float-sum [w :- Float xs :- (Array float) n :- Long] :- Float
  (par/reduce h 0.0 i n (+ h (* w (* (aget xs i) (aget xs i))))))
(deftm double-sum [w :- Double xs :- (Array double) n :- Long] :- Double
  (par/reduce h 0.0 i n (+ h (* w (* (aget xs i) (aget xs i))))))

(deftm float-loop [w :- Float xs :- (Array float) n :- Long] :- Float
  (loop [i 0 h 0.5]
    (if (< i n) (recur (inc i) (+ (* w h) (/ (aget xs i) (+ 2.0 (* h h))))) h)))
(deftm double-loop [w :- Double xs :- (Array double) n :- Long] :- Double
  (loop [i 0 h 0.5]
    (if (< i n) (recur (inc i) (+ (* w h) (/ (aget xs i) (+ 2.0 (* h h))))) h)))

(deftest a-fold-in-clojure-code-keeps-its-carrier
  (doseq [[x expected] [[1.0e-3 (float (clojure.core/+ (float 1.001) 1.0e-3))] [3.0e38 Float/POSITIVE_INFINITY]]]
    (let [acc (with-meta 'h {:raster.type/tag 'float})
          sum (eval (list 'fn '[x] (list `par/reduce acc '(float 1.0) 'i 2 '(clojure.core/+ h (clojure.core/double x)))))]
      (is (= Float (class (sum x))))
      (is (= expected (sum x)) "rounded after every step"))))

(def ^:private w 0.75)
(def ^:private xs [0.5 -1.25 2.0 0.375 -0.625])
(def ^:private n 5)

(defn- close? [a b tolerance]
  (<= (Math/abs (clojure.core/- (double a) (double b)))
      (clojure.core/* tolerance (max 1.0 (Math/abs (double b))))))

(defn- central
  "Central differences of the double program in `w` and every element."
  [f]
  (let [h 1e-6
        slope (fn [at] (clojure.core// (clojure.core/- (at h) (at (clojure.core/- h))) (clojure.core/* 2.0 h)))]
    [(slope #(f (clojure.core/+ w %) (double-array xs) n))
     (mapv (fn [j] (slope #(f w (double-array (update xs j clojure.core/+ %)) n))) (range n))]))

(deftest gradients-through-a-float-carry
  (doseq [[at-float at-double] [[#'float-scan #'double-scan] [#'float-reduce #'double-reduce]
                                [#'float-sum #'double-sum] [#'float-loop #'double-loop]]]
    (testing (:name (meta at-float))
      (let [args [(float w) (float-array xs) n]
            [value dw dxs] (apply (rev/value+grad at-float :wrt [0 1]) args)
            [wide wide-dw wide-dxs] ((rev/value+grad at-double :wrt [0 1]) w (double-array xs) n)
            [slope slopes] (central at-double)]
        (is (= (apply at-float args) value) "the primal is that of the float program")
        (is (= [Float Float] (map class [value dw])))
        (is (= (class (float-array 0)) (class dxs)))
        (is (close? wide-dw slope 1e-8))
        (is (close? dw wide-dw 1e-6))
        (is (close? value wide 1e-6))
        (doseq [j (range n)]
          (is (close? (nth wide-dxs j) (nth slopes j) 1e-8))
          (is (close? (nth dxs j) (nth wide-dxs j) 1e-6)))
        (testing "forward mode agrees with the transpose"
          (let [direction [0.5 -1.0 0.25 2.0 1.5]
                [primal tangent] (apply (jvp/jvp at-float) (into args [(float 2.0) (float-array direction)]))]
            (is (= value primal))
            (is (= Float (class tangent)))
            (is (close? tangent (reduce clojure.core/+ (clojure.core/* 2.0 wide-dw)
                                        (map clojure.core/* direction wide-dxs))
                        2e-6))))))))

(deftm float-scan-gradient [w :- Float xs :- (Array float) n :- Long] :- Float
  (nth ((rev/value+grad #'float-scan) w xs n) 1))
(deftm float-reduce-gradient [w :- Float xs :- (Array float) n :- Long] :- Float
  (nth ((rev/value+grad #'float-reduce) w xs n) 1))
(deftm float-loop-gradient [w :- Float xs :- (Array float) n :- Long] :- Float
  (nth ((rev/value+grad #'float-loop) w xs n) 1))

(deftest compiled-gradients-equal-those-computed-directly
  (doseq [[gradient source] [[#'float-scan-gradient #'float-scan] [#'float-reduce-gradient #'float-reduce]
                             [#'float-loop-gradient #'float-loop]]]
    (let [args [(float w) (float-array xs) n]
          expected (nth (apply (rev/value+grad source) args) 1)]
      (doseq [[route f] {:lazy-jit gradient :aot (pipeline/compile-aot gradient)}]
        (let [actual (apply f args)]
          (is (= Float (class actual)) (str route))
          (is (close? actual expected 1e-6) (str route " " (:name (meta source)))))))))
