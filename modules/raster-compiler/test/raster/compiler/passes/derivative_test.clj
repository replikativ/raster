(ns raster.compiler.passes.derivative-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.passes.derivative :as derivative]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.reverse :as r]))

(defn- dot [xs ys] (reduce + 0.0 (map * (flatten xs) (flatten ys))))
(defn- shift [args v h] (mapv (fn [a d] (mapv #(+ %1 (* h %2)) a d)) args v))
(defn- bits [xs] (mapv #(Double/doubleToRawLongBits %) xs))
(defn- declined [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (select-keys (ex-data e) [:declined :op]))))

(deftest subtraction-and-division
  ;; y = 1e-3 divides by a value near zero: dq/dy = -x/y^2 is about 1.5e6.
  (let [p (fixture/quotients :double 4)
        args [[0.75 -1.5 2.0 0.3] [1.25 1e-3 -0.5 3.0]]
        dir [[0.5 -0.25 1.0 0.125] [-0.75 0.5 0.25 1.0]]
        weights [[1.0 -0.5 0.25 2.0] 0.75]
        primal (ir/interpret p args)
        [q r dq dr] (ir/interpret (f/jvp p) (into args dir))
        h 1e-7
        [qp rp] (ir/interpret p (shift args dir h))
        [qm rm] (ir/interpret p (shift args dir (- h)))
        fd (conj (mapv #(/ (- %1 %2) (* 2 h)) qp qm) (/ (- rp rm) (* 2 h)))
        [_ _ dx dy] (ir/interpret (r/vjp p) (into args weights))
        jv (dot weights [dq dr])
        vj (dot dir [dx dy])]
    (is (= primal [q r]))
    (doseq [[exact approx] (map vector (conj dq dr) fd)]
      (is (<= (abs (- exact approx)) (* 1e-6 (max 1.0 (abs exact)))) (pr-str exact approx)))
    (is (<= (abs (- jv vj)) (* 1e-12 (max 1.0 (abs jv)))) (pr-str jv vj))))

(deftest negation-keeps-signed-zero
  ;; The cotangent of y in x - y is -1 * dz, never 0 - dz.
  (let [v (fixture/tensor [2])
        p (list 'soac-program
                {:inputs '[x y] :effects #{} :values {'x v 'y v 'z v}
                 :equations {'a {:effects #{} :aliases {}}}}
                ['(= a [z] (map {:axes [[i 2]]} [[x [i]] [y [i]]]
                                (lambda [x y] (region [] [(raster.numeric/- x y)]))))]
                '[z])
        [_ dx dy] (ir/interpret (r/vjp p) [[1.0 2.0] [3.0 4.0] [0.0 -0.0]])
        [_ dz] (ir/interpret (f/jvp p) [[1.0 2.0] [3.0 4.0] [0.0 -0.0] [-0.0 -0.0]])]
    (is (= (bits [0.0 -0.0]) (bits dx)))
    (is (= (bits [-0.0 0.0]) (bits dy)))
    (is (= (bits [0.0 0.0]) (bits dz)))))

(defn- pointwise
  "z = term over the elements of x and y."
  [n term]
  (let [v (fixture/tensor [n])]
    (list 'soac-program
          {:inputs '[x y] :effects #{} :values {'x v 'y v 'z v} :equations {'a {:effects #{} :aliases {}}}}
          [(list '= 'a '[z] (list 'map {:axes [['i n]]} '[[x [i]] [y [i]]] (list 'lambda '[x y] (list 'region [] [term]))))]
          '[z])))

(deftest operation-without-rule
  (let [p (pointwise 2 '(raster.numeric/abs x))
        expected {:declined :derivative :op 'raster.numeric/abs}]
    (is (nil? (derivative/rule 'raster.numeric/abs)))
    (is (= expected (declined #(f/jvp p))))
    (is (= expected (declined #(r/vjp p))))))

(deftest root-at-the-boundary
  (doseq [op '[raster.numeric/sqrt raster.math/sqrt]
          :let [p (pointwise 5 (list op 'x))
                x [4.0 0.0 -0.0 -1.0 ##Inf] one [1.0 1.0 1.0 1.0 1.0]]
          dx [(second (ir/interpret (f/jvp p) [x one one one]))
              (second (ir/interpret (r/vjp p) [x one one]))]]
    (is (= (bits [0.25 ##Inf ##-Inf]) (bits (take 3 dx))))
    (is (NaN? (nth dx 3)))
    (is (= [0] (bits (drop 4 dx))))))

(deftest exponential-and-logarithm
  (let [[_ dx dy] (ir/interpret (r/vjp (pointwise 2 '(raster.numeric/+ (raster.math/exp x) (raster.math/log y))))
                                [[0.5 -1.0] [2.0 0.25] [3.0 1.0]])]
    (is (= [(* 3.0 (Math/exp 0.5)) (Math/exp -1.0)] dx))
    (is (= [1.5 4.0] dy)))
  (let [[_ dz] (ir/interpret (f/jvp (pointwise 1 '(raster.numeric/* (raster.math/exp x) (raster.math/log y))))
                             [[0.5] [2.0] [1.0] [1.0]])]
    (is (< (abs (- (first dz) (+ (* (Math/exp 0.5) (Math/log 2.0)) (/ (Math/exp 0.5) 2.0)))) 1e-15))))

(deftest a-choice-has-the-derivative-of-its-operand
  ;; At a tie the first operand. The other one has no cotangent, so an
  ;; infinite one behind it gives no NaN.
  (doseq [[op dx dy] [['raster.numeric/max [0.0 3.0 1.0] [2.0 0.0 0.0]]
                      ['raster.numeric/min [2.0 0.0 1.0] [0.0 3.0 0.0]]]]
    (let [p (pointwise 3 (list op 'x 'y)) args [[1.0 5.0 2.0] [4.0 -1.0 2.0]]]
      (is (= [dx dy] (rest (ir/interpret (r/vjp p) (conj args [2.0 3.0 1.0])))))
      (is (= [(mapv + dx dy)] (rest (ir/interpret (f/jvp p) (into args [[2.0 3.0 1.0] [2.0 3.0 1.0]])))))))
  ;; NaN is the value of a choice, and its operand has the derivative, the first of two.
  (doseq [op ['raster.numeric/max 'raster.numeric/min]]
    (let [p (pointwise 3 (list op 'x 'y)) args [[##NaN 1.0 ##NaN] [2.0 ##NaN ##NaN]]]
      (is (= [[1.0 0.0 1.0] [0.0 1.0 0.0]] (rest (ir/interpret (r/vjp p) (conj args [1.0 1.0 1.0])))))
      (is (= [[2.0 5.0 2.0]] (rest (ir/interpret (f/jvp p) (into args [[2.0 2.0 2.0] [5.0 5.0 5.0]])))))))
  (let [p (pointwise 1 '(raster.numeric/max 1.0 (raster.math/log x)))]
    (is (= [[1.0] [0.0] [0.0]] (ir/interpret (r/vjp p) [[0.0] [0.0] [1.0]])))))

(deftest hyperbolic-tangent
  (let [p (pointwise 5 '(raster.math/tanh x))
        x [-1.25 0.0 0.25 ##Inf ##NaN] seed [0.5 -2.0 3.0 1.0 1.0]]
    (doseq [d [(second (ir/interpret (f/jvp p) [x seed seed seed]))
               (second (ir/interpret (r/vjp p) [x seed seed]))]]
      (doseq [i (range 3)]
        (is (< (abs (- (d i) (/ (seed i) (Math/pow (Math/cosh (x i)) 2)))) 1e-14)))
      (is (zero? (d 3)))
      (is (NaN? (d 4))))))
