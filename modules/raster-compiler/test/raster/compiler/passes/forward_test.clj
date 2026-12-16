(ns raster.compiler.passes.forward-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixtures]
            [raster.compiler.passes.forward :as forward]))

(deftest composable-forward
  (let [p (fixtures/example 3)
        d (forward/jvp p)
        x [1.0 2.0 3.0] dx [2.0 1.0 -1.0]
        y [[2.0 6.0 12.0] 20.0 8.0]
        dy [[6.0 5.0 -7.0] 4.0 11.0]]
    (is (= d (forward/jvp p)))
    (is (= (into y dy) (ir/interpret d [x dx])))
    (is (= (concat y dy dy [[8.0 2.0 2.0] 12.0 10.0])
           (ir/interpret (forward/jvp d) [x dx dx [0.0 0.0 0.0]]))))
  (is (= [[] 0.0 -0.0 [] 0.0 0.0]
         (ir/interpret (forward/jvp (fixtures/example 0)) [[] []]))))

(deftest nonlinear-carry
  ;; With the map in fixtures/example, this computes the product of
  ;; x_i^2 + x_i. Differentiate by omitting one factor at a time. This
  ;; oracle still works at zero factors and never divides by the primal.
  (let [random (java.util.Random. 109)]
    (doseq [n (range 9)]
      (let [[tag facts [m [_ id results [_ attrs arrays]]] outputs] (fixtures/example n)
            eq (list '= id results
                     (list 'reduce (assoc attrs :identities [1.0 0.0]) arrays []
                           '(lambda [a b x] (region [] [(raster.numeric/* a x) a]))))
            d (forward/jvp (list tag facts [m eq] outputs))]
        (dotimes [_ 8]
          (let [draw #(vec (repeatedly n (fn [] (double (- (.nextInt random 5) 2)))))
                x (draw) dx (draw)
                factors (mapv #(+ (* % %) %) x)
                tangents (mapv #(* (+ 1.0 (* 2.0 %1)) %2) x dx)
                product #(reduce * 1.0 %)
                expected (reduce + 0.0 (for [i (range n)]
                                         (product (assoc factors i (tangents i)))))
                [_ primal _ _ tangent _] (ir/interpret d [x dx])]
            (is (= (product factors) primal))
            (is (= expected tangent))))))))
