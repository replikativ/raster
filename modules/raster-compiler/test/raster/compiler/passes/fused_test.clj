(ns raster.compiler.passes.fused-test
  "Products and sums with one rounding: only by permission, where the target has the instruction, and as the program says."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.ir.axes-test :as at]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.fused :as fused]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.target :as target]))

(def ^:private dot
  "The sum of x y."
  (at/program '[n] '[x y] '{x [n] y [n] s []}
              '[[e [s] (reduce {:axes [] :over [[i n]] :order :left :identities [0.0] :dtypes [:double]} [[x [i]] [y [i]]]
                               (lambda [r a b] (region [(let-value p :double (raster.numeric/* a b))] [(raster.numeric/+ r p)])))]] '[s]))

(defn- region-of [results locals dtype]
  (let [p (at/program '[n] '[a b c] {'a [dtype '[n]] 'b [dtype '[n]] 'c [dtype '[n]] 'y [dtype '[n]]}
                      [['e '[y] (list 'map '{:axes [[i n]]} '[[a [i]] [b [i]] [c [i]]] (list 'lambda '[a b c] (list 'region locals results)))]] '[y])
        [eq n] (fused/contract (:values (second (ir/validate! p))) (first (nth p 2)))]
    [n (nth (nth (nth eq 3) 3) 2)]))

(deftest which-sums-take-a-product
  (is (= '[1 (region [(let-value v1 :double (raster.math/fma a0 a1 a2))] [v1])]
         (region-of '[(raster.numeric/+ (raster.numeric/* a b) c)] [] :double)
         (region-of '[(raster.numeric/+ c (raster.numeric/* a b))] [] :double)))
  (testing "Of two products the last one, and the other one is computed"
    (is (= '[1 (region [(let-value v0 :double (raster.numeric/* a0 a1)) (let-value v2 :double (raster.math/fma a1 a2 v0))] [v2])]
           (region-of '[(raster.numeric/+ (raster.numeric/* a b) (raster.numeric/* b c))] [] :double))))
  (testing "Differences stay"
    (is (= 0 (first (region-of '[(raster.numeric/- (raster.numeric/* a b) c)] [] :double))))))

(deftest only-by-permission
  (let [x [0.1 0.2 0.3] y [0.7 -0.6 0.9]
        run (fn [permissions target] (let [{:keys [decisions] :as s} (schedule/schedule dot permissions {:target target})]
                                       [(first (schedule/interpret s [x y] schedule/default-cut nil)) (first decisions)]))
        twice (reduce + (map * x y)) once (reduce (fn [r [a b]] (Math/fma (double a) (double b) (double r))) 0.0 (map vector x y))]
    (is (not= twice once))
    (is (= [once {:equation 'e :launches [:sequential] :reason :order :fused 1}] (run #{:contract} {:fused? true})))
    (is (= [twice twice twice] (map (comp first (partial apply run)) [[#{} {:fused? true}] [#{:contract} {}] [#{:contract} nil]])))
    (testing "The states of groups are combined by the sum itself"
      (is (= {:equation 'e :launches [:blocks :combine]} (second (run #{:contract :reassociate} {:fused? true})))))))

(deftest what-a-fused-equation-does-not-read
  (testing "Without the read that it does not need it is over one axis, and has a launch of its own"
    (let [p (at/program [] '[x] '{x [2] y [2]}
                        '[[e [y] (map {:axes [[i 2]]} [[x [i]] [x [0]]] (lambda [u v] (region [] [(raster.numeric/+ (raster.numeric/* u u) u)])))]] '[y])
          {:keys [decisions] :as s} (schedule/schedule p #{:contract} {:target {:fused? true}})]
      (is (= [{:equation 'e :launches [:map] :fused 1}] decisions))
      (is (= [[6.0 12.0]] (schedule/interpret s [[2.0 3.0]] schedule/default-cut nil))))))

(deftest what-this-machine-says
  (let [{:keys [vector-bytes vector-registers l1 l2] :as facts} (target/host)]
    (is (every? #{:vector-bytes :vector-registers :fused? :l1 :l2} (keys facts)))
    (is (every? #(or (nil? %) (pos-int? %)) [vector-bytes vector-registers l1 l2]))))
