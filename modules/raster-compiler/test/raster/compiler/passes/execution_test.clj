(ns raster.compiler.passes.execution-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.execution :as execution]
            [raster.compiler.passes.schedule :as schedule]))

(defn- inputs [p n]
  (let [s (schedule/device p #{:reassociate} nil 4)]
    [s (kernel/module s :cuda-c 8) {'n n} {:width 8 :limit 4}]))

(def chain
  (axes/program '[n] '[x z] '{x [n] z [n] a [n] b [n] c [n] d [n] y [n] t [n]}
                (mapv (fn [[id from to]]
                        [id [to] (list 'map {:axes '[[i n]]} [[from '[i]]] '(lambda [x] (region [] [x])))])
                      '[[e x a] [f a b] [g z c] [h c d] [j b y] [k d t]])
                '[y t]))

(deftest reuse-orders-independent-values
  (let [args (inputs chain 17)
        {:keys [views commands sinks] :as p} (apply execution/plan args)]
    (is (= (views 'a) (views 'c)))
    ;; g reads z alone, but may overwrite a only after f has read it.
    (is (some #{1} (:waits (commands 2))))
    (is (= [4 5] sinks))
    (is (= [:workspace 'y 't] (:fresh p)))
    (is (= p (apply execution/verify! p args)))
    (is (vector? (:fresh (apply execution/verify! (update p :fresh seq) args))))
    (doseq [bad [(assoc p :sinks [5])
                 (assoc-in p [:commands 2 :waits] [])
                 (assoc-in p [:commands 0 :args 0] [:address :workspace 0])
                 (update-in p [:capacities :workspace] dec)]]
      (is (thrown? clojure.lang.ExceptionInfo (apply execution/verify! bad args))))))

(deftest active-shape-only
  (let [p (axes/program '[n] '[x] '{x [2 n] y [2]}
                        '[[e [y] (reduce {:axes [[i 2]] :over [[j n]] :order :left :identities [0.0] :dtypes [:double]}
                                         [[x [i j]]] (lambda [c u] (region [] [(raster.numeric/+ c u)])))]] '[y])]
    (doseq [[n kinds waits] [[0 [:grid] [[]]] [8 [:grid] [[]]] [100 [:blocks :combine] [[] [0]]]]
            :let [{:keys [commands sinks]} (apply execution/plan (inputs p n))]]
      (is (= kinds (mapv (comp :kind :launch) commands)))
      (is (= waits (mapv :waits commands)))
      (is (= [(dec (count kinds))] sinks))))
  (is (= [[] []] ((juxt :commands :sinks) (apply execution/plan (inputs chain 0))))))

(deftest placed-results-order-both-sides-of-an-update
  (let [p (ir/place
           (axes/program '[n] '[x] '{x [n] a [n] b [n] c [n]}
                         '[[e [a] (map {:axes [[i n]]} [[x [i]]] (lambda [u] (region [] [u])))]
                           [f [b] (map {:axes [[i n]]} [[x [i]]] (lambda [u] (region [] [(raster.numeric/+ u u)])))]
                           [g [c] (map {:axes [[i n]]} [[b [i]]] (lambda [u] (region [] [u])))]]
                         '[a b c]) 'b 'x)
        {:keys [commands sinks]} (apply execution/plan (inputs p 12))]
    (is (= [[] [0] [1]] (mapv :waits commands)))
    (is (= [2] sinks))
    (doseq [n [0 12] :let [plan (apply execution/plan (inputs p n))]]
      (is (= '[x] (:updates plan)))
      (is (= [] (:reads plan)))
      (is (= '[:workspace a c] (:fresh plan)))
      (is (= (* 8 n) (get-in plan [:capacities 'x]))))))

(deftest invalid-shapes-are-not-plans
  (let [[s m _ cut] (inputs chain 1)]
    (doseq [sizes [{} {'n -1} {'n 2.0} {'n 2147483648} {'n 1 1 2}]]
      (is (thrown? clojure.lang.ExceptionInfo (execution/plan s m sizes cut))))))
