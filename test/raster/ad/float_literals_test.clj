(ns raster.ad.float-literals-test
  "The numbers that rules, seeds and zeros add to a gradient program have the
  carrier of the values they meet."
  (:require [clojure.test :refer [deftest is]]
            [raster.ad.jvp :as jvp]
            [raster.ad.reverse :as rev]
            [raster.core :as r]
            [raster.math :as m]
            [raster.numeric :as n]))

(r/deftm atan [x :- Float] :- Float (m/atan x))
(r/deftm tan [x :- Float] :- Float (m/tan x))
(r/deftm tanh [x :- Float] :- Float (m/tanh x))
(r/deftm root [x :- Float] :- Float (n/sqrt x))
(r/deftm log1p [x :- Float] :- Float (m/log1p x))
(r/deftm asin [x :- Float] :- Float (m/asin x))
(r/deftm cube [x :- Float] :- Float (n/pow x 3.0))
(r/deftm tenths [x :- Float] :- Float (n/+ (n/* 0.1 x) (n/* 0.3 (n/* x x))))

(def ^:private functions [#'atan #'tan #'tanh #'root #'log1p #'asin #'cube #'tenths])

(def ^:private points (map #(float (/ % 101)) (range 1 101)))

(defmacro ^:private in-float
  "Nested calls of two operands, each result rounded to float."
  [form]
  (if (seq? form)
    (let [[op & args] form]
      (list 'float (cons op (map #(list `in-float %) args))))
    (list 'float form)))

(def ^:private slopes
  "The derivatives as the rules write them, in float arithmetic."
  {#'atan #(let [x (float %)] (in-float (/ 1.0 (+ 1.0 (* x x)))))
   #'log1p #(let [x (float %)] (in-float (/ 1.0 (+ 1.0 x))))
   #'root #(let [r (float (Math/sqrt %))] (in-float (/ 1.0 (* 2.0 r))))
   #'asin #(let [x (float %)] (in-float (/ 1.0 (Math/sqrt (- 1.0 (* x x))))))})

(deftest the-slope-of-a-rule-is-in-float-arithmetic
  (doseq [[f slope] slopes :let [reverse-mode (rev/value+grad f) forward-mode (jvp/jvp f)]]
    (is (= (map slope points) (map #(second (reverse-mode %)) points)) (str f))
    (is (= (map slope points) (map #(second (forward-mode % (float 1))) points)) (str f))))

(deftest both-modes-have-the-same-float-slope
  (doseq [f functions :let [reverse-mode (rev/value+grad f) forward-mode (jvp/jvp f)]
          x points :let [slope (second (reverse-mode x))]]
    (is (= Float (class slope)) (str f))
    (is (.equals slope (second (forward-mode x (float 1)))) (str f " at " x))))

(deftest a-second-derivative-is-a-float
  (doseq [f functions :let [[[slope] [curve]] ((jvp/hvp f) (float 0.5) (float 1))
                            h 1e-3 slope-at #(double (second ((rev/value+grad f) (float (+ 0.5 %)))))]]
    (is (= [Float Float] [(class slope) (class curve)]) (str f))
    (is (< (Math/abs (- curve (/ (- (slope-at h) (slope-at (- h))) (* 2 h)))) 2e-3) (str f))))
