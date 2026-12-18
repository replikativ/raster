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
                ['(= a [z] (map {:index i :extent 2} [x y] []
                                (lambda [x y] (region [] [(raster.numeric/- x y)]))))]
                '[z])
        [_ dx dy] (ir/interpret (r/vjp p) [[1.0 2.0] [3.0 4.0] [0.0 -0.0]])
        [_ dz] (ir/interpret (f/jvp p) [[1.0 2.0] [3.0 4.0] [0.0 -0.0] [-0.0 -0.0]])]
    (is (= (bits [0.0 -0.0]) (bits dx)))
    (is (= (bits [-0.0 0.0]) (bits dy)))
    (is (= (bits [0.0 0.0]) (bits dz)))))

(deftest operation-without-rule
  (let [p (fixture/roots 2)
        expected {:declined :derivative :op 'raster.numeric/sqrt}]
    (is (nil? (derivative/rule 'raster.numeric/sqrt)))
    (is (= expected (declined #(f/jvp p))))
    (is (= expected (declined #(r/vjp p))))))
