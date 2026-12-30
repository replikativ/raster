(ns raster.compiler.passes.forward-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixtures]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.simplify :as simplify]))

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
      (let [[tag facts [m [_ id results [_ attrs reads]]] outputs] (fixtures/example n)
            eq (list '= id results
                     (list 'reduce (assoc attrs :identities [1.0 0.0]) reads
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

(deftest a-literal-has-no-tangent
  ;; Its term is left out: a zero in its place gives NaN beside an infinity.
  (doseq [[expression x expected]
          [['(raster.numeric/* a 2.0) ##Inf 2.0]
           ['(raster.numeric/* 2.0 a) ##-Inf 2.0]
           ['(raster.numeric/+ a 1.0) ##Inf 1.0]
           ['(raster.numeric/- a 1.0) ##Inf 1.0]
           ['(raster.numeric/- 1.0 a) ##Inf -1.0]
           ['(raster.numeric// a 2.0) ##Inf 0.5]
           ['(raster.numeric// 1.0 a) 2.0 -0.25]
           ['(raster.numeric/* a (raster.numeric/+ 1.0 1.0)) ##Inf 2.0]
           ['(raster.numeric/* a (select a 2.0 3.0)) ##Inf 2.0]
           ['(select a 2.0 3.0) ##Inf 0.0]
           ['(select a a 3.0) 2.0 1.0]
           [1.0 ##Inf 0.0]]]
    (is (= [[expected]] (rest (ir/interpret (forward/jvp (fixtures/maps 'x 1 '[y0] expression)) [[x] [1.0]])))
        (pr-str expression x))))

(defn- product [order identity kind]
  (let [values {'x (fixtures/tensor '[n]) 'z (fixtures/tensor [])}
        input? (symbol? identity)
        rows? (= 'scan kind)
        results (if rows? '[z ys] '[z])
        attrs {:axes [] :over '[[i n]] :order order :identities [identity] :dtypes [:double]}
        step '(raster.numeric/* a x)]
    (list 'soac-program
          {:inputs (cond-> '[x] input? (conj identity)) :effects #{} :sizes '[n]
           :values (cond-> values input? (assoc identity (fixtures/tensor [])) rows? (assoc 'ys (fixtures/tensor '[n])))
           :equations {'e {:effects #{} :aliases {}}}}
          [(list '= 'e results (list kind attrs '[[x [i]]]
                                     (list 'lambda '[a x] (list 'region [] (if rows? [step step] [step])))))]
          results)))

(deftest a-literal-start-is-absent
  ;; C1a, finding 13. A caller's zero seed is still a contribution. It
  ;; multiplies the infinity, whereas the tangent of a literal never does.
  (doseq [order [:left :right]]
    (let [literal (forward/jvp (product order 2.0 'reduce))
          input (forward/jvp (product order 'start 'reduce))]
      (is (= [##Inf 2.0] (ir/interpret literal [[##Inf] [1.0]])))
      (is (= [2.0 0.0] (ir/interpret literal [[] []])))
      (is (= [2.0 3.0] (ir/interpret input [[] 2.0 [] 3.0])))
      (is (Double/isNaN (second (ir/interpret input [[##Inf] 2.0 [1.0] 0.0]))))
      ;; A real first contribution can also be zero.
      (is (Double/isNaN (second (ir/interpret literal [[##Inf ##Inf] [0.0 1.0]]))))
      (is (= Long/MIN_VALUE (Double/doubleToRawLongBits (second (ir/interpret literal [[1.0] [-0.0]]))))))
    (let [p (forward/jvp (product order 2.0 'scan))
          row (fn [xs] (if (= order :right) (vec (reverse xs)) xs))]
      (is (= [##Inf (row [##Inf ##Inf]) ##Inf (row [2.0 ##Inf])]
             (ir/interpret p [(row [##Inf 3.0]) [1.0 1.0]]))))))

(deftest carries-change-activity-independently
  ;; First step sets a to x and b to the literal 2. On the second step
  ;; b * a has just one term, and on the third b becomes absent again.
  (let [p '(= e [s t] (reduce {:axes [] :over [[i 3]] :order :left :identities [1.0 1.0] :dtypes [:double :double]}
                             [[x [i]]]
                             (lambda [a b x] (region [] [x (select x 2.0 (raster.numeric/* b a))]))))
        d (forward/jvp (list 'soac-program
                             {:inputs '[x] :effects #{}
                              :values {'x (fixtures/tensor [3]) 's (fixtures/tensor []) 't (fixtures/tensor [])}
                              :equations {'e {:effects #{} :aliases {}}}}
                             [p] '[t]))]
    (is (= [2.0 0.0] (ir/interpret d [[##Inf 0.0 1.0] [1.0 0.0 1.0]])))
    (is (= [##Inf 2.0] (ir/interpret d [[1.0 ##Inf 0.0] [1.0 1.0 1.0]])))))

(defn- program [shapes equations outs]
  (list 'soac-program {:sizes '[n] :inputs '[x] :effects #{}
                       :values (update-vals shapes fixtures/tensor)
                       :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
        equations outs))

(deftest activity-survives-equation-boundaries
  (let [named (program '{x [n] init [] z []}
                       '[(= seed [init] (map {:axes []} [] (lambda [] (region [] [2.0]))))
                         (= e [z] (reduce {:axes [] :over [[i n]] :order :left :identities [init] :dtypes [:double]}
                                         [[x [i]]] (lambda [a x] (region [] [(raster.numeric/* a x)]))))] '[z])
        optional (program '{x [n] y [n] z []}
                          '[(= seed [y] (map {:axes [[i n]]} [[x [i]]] (lambda [x] (region [] [(select x 2.0 x)]))))
                            (= e [z] (reduce {:axes [] :over [[i n]] :order :left :identities [0.0] :dtypes [:double]}
                                            [[x [i]] [y [i]]] (lambda [a x b] (region [] [(raster.numeric/+ a (raster.numeric/* b x))]))))] '[z])]
    (doseq [p [named optional] transform [identity simplify/simplify fusion/fuse]]
      (is (= [##Inf 2.0] (ir/interpret (forward/jvp (transform p)) [[##Inf] [1.0]])))
      (is (= [##Inf 2.0] (ir/interpret (transform (forward/jvp p)) [[##Inf] [1.0]]))))))

(deftest fallback-and-scatter
  ;; A read outside the input has no tangent. Neither does an untouched
  ;; destination, while the scatter to the first place adds both seeds.
  (let [p (program '{x [n] s [n] y [n] z [n]}
                   '[(= a [s] (scatter-add {:axes [[i n]] :to [0]} [[x [i]]] (lambda [x] (region [] [x]))))
                     (= b [y z] (map {:axes [[i n]]} [[x [i]] [x [(+ i 1)] 2.0] [s [i]]]
                                     (lambda [x next s] (region [] [(raster.numeric/* x next)
                                                                    (raster.numeric/* s x)]))))]
                   '[y z])
        [_ _ dy dz] (ir/interpret (forward/jvp p) [[1.0 ##Inf] [0.0 1.0]])]
    (is (Double/isNaN (first dy)))
    (is (= 2.0 (second dy)))
    (is (Double/isNaN (first dz)))
    (is (= 0.0 (second dz)))))

(deftest conditional-start-and-fixed-activity
  ;; The first fold sets a literal as its last value. The second fold
  ;; receives its presence separately even though the result has a name.
  (let [p (program '{x [n] init [] z []}
                   '[(= seed [init] (reduce {:axes [] :over [[i n]] :order :left :identities [1.0] :dtypes [:double]}
                                            [[x [i]]] (lambda [a x] (region [] [(select x 2.0 x)]))))
                     (= e [z] (reduce {:axes [] :over [[i n]] :order :left :identities [init] :dtypes [:double]}
                                     [[x [i]]] (lambda [a x] (region [] [(raster.numeric/* a x)]))))] '[z])
        d (forward/jvp p)]
    (is (= [##Inf 2.0] (ir/interpret d [[##Inf] [1.0]])))
    (is (= [1.0 0.0] (ir/interpret d [[] []]))))
  ;; An input seed and its product are always active. No flag is needed.
  (let [[_ _ [[_ _ ys]] outs] (forward/jvp (product :left 'start 'reduce))]
    (is (= 2 (count ys) (count outs)))))
