(ns raster.compiler.passes.nest-test
  "Trees of loops: which are planned, that they compute what the equations say, and which are refused."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [raster.compiler.ir.axes-test :as at]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.loops :as loops]
            [raster.compiler.passes.nest :as nest]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]))

(def layer
  "c = a b, then d = c w for each element, and the sum of each row of d."
  (at/program '[n m k] '[a b w] '{a [n k] b [k m] w [] c [n m] d [n m] s [n]}
              '[[e [c] (reduce {:axes [[i n] [j m]] :over [[l k]] :order :left :identities [0.0] :dtypes [:double]}
                               [[a [i l]] [b [l j]]]
                               (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]
                [f [d] (map {:axes [[p n] [q m]]} [[c [p q]] [w []]] (lambda [x y] (region [] [(raster.numeric/* x y)])))]
                [g [s] (reduce {:axes [[i n]] :over [[j m]] :order :right :identities [0.0] :dtypes [:double]}
                               [[d [i j]]] (lambda [r x] (region [] [(raster.numeric/+ r x)])))]]
              '[s]))

(def binned
  "Additions to the places that a table gives, and what is read from them."
  (at/program '[n m] '[x t] '{x [n] t [:long [n]] h [m] y [n]}
              '[[e [h] (scatter-add {:axes [[i n]] :to [(at t [i])]} [[x [i]]] (lambda [v] (region [] [v])))]
                [f [y] (map {:axes [[i n]]} [[h [(at t [i])]]] (lambda [v] (region [] [v])))]]
              '[y]))

(def shifted
  "What a row has one place before."
  (at/program '[n] '[x] '{x [n] y [n] z [n]}
              '[[e [y] (map {:axes [[i n]]} [[x [i]]] (lambda [v] (region [] [v])))]
                [f [z] (map {:axes [[i n]]} [[y [(- i 1)] 0.0]] (lambda [v] (region [] [v])))]]
              '[z]))

(deftest the-trees-of-the-default
  (testing "The axis of the columns runs inside. What follows a row is in its loop, and a row that nobody else reads is the only one."
    (let [[group & more] (nest/plan layer)]
      (is (nil? more))
      (is (= '[[:for [t0 n] :up
                [:for [t1 m] :up [:start e]]
                [:for [t2 k] :up [:for [t1 m] :up [:step e]]]
                [:for [t4 m] :up [:point f]]
                [:fold g]]]
             (:tree group)))
      (is (= '{c #{0} d #{0}} (:private group)))))
  (testing "A value that is an output has all of its room"
    (is (= '[{}] (map :private (nest/plan at/product)))))
  (testing "A value is complete before other places of it are read"
    (is (= '[[[:for [t0 n] :up [:point e]]] [[:for [t1 n] :up [:point f]]]] (map :tree (nest/plan shifted))))
    (is (= '[[[:for [t0 n] :up [:add e]]] [[:for [t1 n] :up [:point f]]]] (map :tree (nest/plan binned))))))

;; ================================================================
;; What is refused
;; ================================================================

(def ^:private rows
  '[[:for [t0 n] :up [:for [t1 m] :up [:start e]] [:for [t2 k] :up [:for [t1 m] :up [:step e]]] [:for [t4 m] :up [:point f]] [:fold g]]])

(defn- refusal [program & groups]
  (try (nest/verify! program groups) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest trees-that-compute-something-else
  (let [[group] (nest/plan layer) with (fn [tree] (refusal layer (assoc group :tree tree :private {})))]
    (is (nil? (with rows)))
    (testing "The loops of a map may be in any order"
      (is (nil? (with '[[:for [t1 m] :down [:for [t0 n] :down [:start e]]]
                        [:for [t0 n] :down [:for [t2 k] :up [:for [t1 m] :down [:step e]]]
                         [:for [t4 m] :down [:point f]] [:fold g]]]))))
    (doseq [[reason tree]
            '{:steps [[:for [t0 n] :up [:for [t1 m] :up [:start e]] [:for [t2 k] :down [:for [t1 m] :up [:step e]]] [:for [t4 m] :up [:point f]] [:fold g]]]
              :leaves [[:for [t0 n] :up [:for [t1 m] :up [:start e]] [:for [t2 k] :up [:for [t1 m] :up [:step e]]] [:for [t4 m] :up [:point f]]]]
              :points [[:for [t0 n] :up [:for [t1 m] :up [:start e]] [:for [t2 k] :up [:for [t1 m] :up [:step e]]] [:point f] [:fold g]]]
              :order [[:for [t0 n] :up [:for [t1 m] :up [:start e]] [:for [t2 k] :up [:for [t1 m] :up [:step e]]] [:fold g] [:for [t4 m] :up [:point f]]]]}]
      (is (= reason (with tree))))
    (testing "The initial values once, before the first step"
      (is (= :steps (with '[[:for [t0 n] :up [:for [t2 k] :up [:for [t1 m] :up [:start e]] [:for [t1 m] :up [:step e]]] [:for [t4 m] :up [:point f]] [:fold g]]])))
      (is (= :leaves (with '[[:for [t0 n] :up [:for [t2 k] :up [:for [t1 m] :up [:step e]]] [:for [t1 m] :up [:start e]] [:for [t4 m] :up [:point f]] [:fold g]]]))))
    (testing "A row that is read before all of it is there"
      (let [group {:equations (nth shifted 2) :private {}}]
        (is (nil? (refusal shifted (assoc group :tree '[[:for [i n] :up [:point e]] [:for [i n] :up [:point f]]]))))
        (is (= :round (refusal shifted (assoc group :tree '[[:for [i n] :up [:point e] [:point f]]]))))))
    (testing "Another equation than the program has"
      (is (= :equation (refusal layer (update-in group [:equations 0] (fn [[tag id ys [kind attrs reads lambda]]] (list tag id ys (list kind (assoc attrs :identities [1.0]) reads lambda))))))))
    (testing "Room that a reader needs"
      (is (= :room (refusal layer (assoc group :private '{c #{0 1}}))))
      (is (= :private (refusal layer (assoc group :private '{s #{0}}))))
      (is (= :room (refusal layer (assoc (walk/postwalk-replace '{t4 t1} group) :private '{c #{0 1}} :tree '[[:for [t0 n] :up [:for [t1 m] :up [:start e] [:for [t2 k] :up [:step e]] [:point f]] [:fold g]]])))))
    (testing "The additions of a scatter have an order"
      (let [[g h] (nest/plan binned)]
        (is (nil? (refusal binned g h)))
        (is (= :points (refusal binned (assoc-in g [:tree 0 2] :down) h)))
        (is (= :order (refusal binned h g)))
        (is (= :equations (refusal binned g) (refusal binned g g h)))))))

(deftest what-looks-like-the-same-program
  (let [same '(lambda [v] (region [] [v]))]
    (testing "One name for loops of two lengths"
      (let [p (at/program '[] '[a b] '{a [2] b [3] c [2] d [3]} [['e '[c] (list 'map '{:axes [[i 2]]} '[[a [i]]] same)] ['f '[d] (list 'map '{:axes [[i 3]]} '[[b [i]]] same)]] '[c d])]
        (is (= :extent (refusal p {:equations (nth p 2) :private {} :tree '[[:for [i 2] :up [:point e]] [:for [i 3] :up [:point f]]]})))))
    (testing "An axis with the name of a size"
      (let [p (at/program '[k] '[t] '{t [:long [k]] y [:long [2]]} [['e '[y] (list 'map '{:axes [[i 2]]} '[k] same)]] '[y])
            [g] (nest/plan p) called (fn [i read] (list 'map {:axes [[i 2]]} [read] same))]
        (is (nil? (refusal p g)))
        (is (= :equation (refusal p {:equations [(list '= 'e '[y] (called 'k 'k))] :private {} :tree '[[:for [k 2] :up [:point e]]]})))))
    (testing "Zeros with another sign"
      (let [p (at/program '[n] '[x] '{x [n] y [n]} '[[e [y] (map {:axes [[i n]]} [[x [(- i 1)] 0.0]] (lambda [v] (region [] [v])))]] '[y]) [g] (nest/plan p)]
        (is (= :equation (refusal p (walk/postwalk #(if (= 0.0 %) -0.0 %) g))))))
    (testing "An input that is overwritten before it is read"
      (let [[tag facts body outputs] (at/program '[n] '[x] '{x [n] y [n] z [n]}
                                                 [['e '[y] (list 'map '{:axes [[i n]]} '[[x [i]]] same)] ['f '[z] '(map {:axes [[i n]]} [] (lambda [] (region [] [0.0])))]] '[y z])
            p (ir/validate! (list tag (-> facts (assoc :destinations '{z x}) (assoc :effects '#{[:write x]}) (assoc-in [:equations 'f :effects] '#{[:write x]})) body outputs))
            [g h] (nest/plan p) one {:equations (nth p 2) :private {} :tree '[[:for [i n] :up [:point e]] [:for [i n] :up [:point f]]]}]
        (is (nil? (refusal p g h)))
        (is (= :order (refusal p h g)))
        (is (= :destination (refusal p one)))
        (is (= :private (refusal p g (assoc h :private '{z #{0}}))))))))

(deftest a-table-that-has-no-place
  (let [p (at/program '[n] '[x t] '{x [n] t [:long [n]] y [n]} '[[e [y] (map {:axes [[i n]]} [[x [(at t [i])] 1.0]] (lambda [v] (region [] [v])))]] '[y])
        run (fn [t] (try (mapv ir/data (nest/interpret p (nest/plan p) [[2.0] [t]])) (catch clojure.lang.ExceptionInfo e (ex-data e))))]
    (is (= [[[2.0]] [[1.0]] '{:reason :index :value t}] (map run [0 1 2147483648])))))

;; ================================================================
;; What the backends make of them
;; ================================================================

(deftest a-group-is-one-launch
  (let [{:keys [launches values decisions]} (schedule/schedule layer #{}) [{:keys [equations extent points locals]}] launches]
    (is (= '[{:equation e :launches [:nest]} {:equation f :launches [:nest]} {:equation g :launches [:nest]}] decisions))
    (is (= '[1 [e f g] n] [(count launches) equations extent]))
    (testing "What one row takes: the zeros, the product, the numbers after it and their sum"
      (is (= '[[m] [k m] [m] [m]] points)))
    (testing "Rows with room for one round"
      (is (= '{c [m] d [m] s [n]} (update-vals (select-keys values '[c d s]) :elements)))
      (is (= #{} locals)))))

(deftest what-a-loop-does-not-change-is-before-it
  (let [calls (fn [form op] (count (filter #(and (seq? %) (= op (first %))) (tree-seq coll? seq form))))
        innermost (filter #(and (seq? %) (= 'loop* (first %)) (= 1 (calls % 'loop*))) (tree-seq coll? seq (:form (loops/lower at/product))))]
    (testing "A step of the product loads from its row and from one of b. The element of a and the places of the rows are there already."
      (is (= [[2 1 0]] (filter #(= 2 (first %)) (map (fn [form] (mapv (partial calls form) '[clojure.core/aget clojure.core/aset clojure.core/unchecked-multiply])) innermost)))))))

;; ================================================================
;; Random programs
;; ================================================================

(defn check-random
  "The groups of the programs of these seeds, and of their gradients, compute what the equations say. Returns how many were compared."
  [seeds]
  (let [counts (volatile! {})]
    (doseq [seed seeds :let [program (#'at/random-program seed)] :when program
            [kind p] {:program program :gradient (try (reverse/vjp program) (catch clojure.lang.ExceptionInfo _ nil))} :when p
            :let [[_ {:keys [inputs values]} :as p] (fusion/fuse (simplify/simplify p)) groups (nest/plan p)]
            [n m q] [[3 2 2] [2 3 4] [0 2 1] [1 1 0]]
            :let [r (java.util.Random. seed) sizes {'n n 'm m 'q q}
                  like (fn [x] (let [{:keys [shape dtype]} (values x) shape (map #(get sizes % %) shape)]
                                 (ir/tensor shape (repeatedly (reduce * shape) #(if (= :long dtype) (long (.nextInt r (max n 1))) (ir/literal dtype (* 0.25 (- (.nextInt r 9) 4))))))))
                  args (into (mapv like inputs) (map sizes) (ir/free-sizes p))
                  outcome (fn [f] (try (lt/bits (map ir/data (f)))
                                       (catch clojure.lang.ExceptionInfo e (if (= :index (or (:declined (ex-data e)) (:reason (ex-data e)))) :index (throw e)))))
                  want (outcome #(ir/interpret p args))]]
      (vswap! counts update (if (= :index want) :refused kind) (fnil inc 0))
      (is (= want (outcome #(nest/interpret p groups args))) (pr-str seed kind n m q (map :tree groups))))
    @counts))

(deftest random-programs
  (println "trees of loops:" (check-random (range 60))))
