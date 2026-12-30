(ns raster.compiler.passes.nest-test
  "Trees of loops: which are planned, that they compute what the equations say, and which are refused."
  (:require [clojure.test :refer [deftest is testing]]
            [clojure.walk :as walk]
            [raster.compiler.ir.axes-test :as at]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.native :as native]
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

(defn- nest-program
  "The sum of a product over the last axis for rows and columns, with these reads of a and b."
  [reads]
  (at/program '[n m k] '[a b] {'a (mapv '{i n j m l k} (second (first reads))) 'b (mapv '{i n j m l k} (second (second reads))) 'c '[n m]}
              [['e '[c] (list 'reduce '{:axes [[i n] [j m]] :over [[l k]] :order :left :identities [0.0] :dtypes [:double]} reads
                              '(lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]] '[c]))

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

(defn- rooms [program group names] (update-vals (select-keys (:values (nest/rooms program group)) names) :shape))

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
      (is (= '#{c d} (:private group)))
      (is (= '{c [m] d [m]} (rooms layer group '[c d])))))
  (testing "A value that is an output has all of its room"
    (is (= [#{}] (map :private (nest/plan at/product)))))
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
  (let [[group] (nest/plan layer) with (fn [tree] (refusal layer (assoc group :tree tree :private #{})))]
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
      (let [group {:equations (nth shifted 2) :private #{}}]
        (is (nil? (refusal shifted (assoc group :tree '[[:for [i n] :up [:point e]] [:for [i n] :up [:point f]]]))))
        (is (= :round (refusal shifted (assoc group :tree '[[:for [i n] :up [:point e] [:point f]]]))))))
    (testing "Another equation than the program has"
      (is (= :equation (refusal layer (update-in group [:equations 0] (fn [[tag id ys [kind attrs reads lambda]]] (list tag id ys (list kind (assoc attrs :identities [1.0]) reads lambda))))))))
    (testing "Room that a reader needs"
      (is (= :private (refusal layer (assoc group :private '#{s}))))
      (is (= :private (refusal layer (assoc group :private '#{other}))))
      (is (= :room (refusal layer (assoc (walk/postwalk-replace '{t4 t1} group) :private '#{c} :tree '[[:for [t0 n] :up [:for [t1 m] :up [:start e] [:for [t2 k] :up [:step e]] [:point f]] [:fold g]]])))))
    (testing "The additions of a scatter have an order"
      (let [[g h] (nest/plan binned)]
        (is (nil? (refusal binned g h)))
        (is (= :points (refusal binned (assoc-in g [:tree 0 2] :down) h)))
        (is (= :order (refusal binned h g)))
        (is (= :equations (refusal binned g) (refusal binned g g h)))))))

(def ^:private small "A machine whose tiles have 2 rows, 4 columns and 2 steps, and 4 rows in a block." {:vector-bytes 16 :vector-registers 8 :l1 128 :l2 64})

(def ^:private tiles
  "The product of `layer` in tiles, and what follows for each block of rows."
  '[[:block [g1 i 4] :up
     [:for [i n] :up [:for [j m] :up [:start e]]]
     [:block [f1 l 2] :up
      [:block [e1 j 4] :up
       [:copy [b [l j]] :in
        [:block [d1 i 2] :up
         [:copy [c [i j]] :back
          [:for [l k] :up [:for [i n] :up [:for [j m] :up [:step e]]]]]]]]]
     [:for [i n] :up [:for [q m] :up [:point f]] [:fold g]]]])

(deftest the-tiles-of-the-default
  (testing "What a target has decides the sizes: whole vectors, and registers for the results, what is read by columns, a number and a product"
    (is (= {:rows 6 :columns 16 :depth 256 :height 252} (nest/tile-sizes {:vector-bytes 32 :vector-registers 16 :l1 32768 :l2 262144} [:float])))
    (is (= {:rows 6 :columns 8 :depth 256 :height 126} (nest/tile-sizes {:vector-bytes 32 :vector-registers 16 :l1 32768 :l2 262144} [:double])))
    (is (= {:rows 2 :columns 4 :depth 2 :height 4} (nest/tile-sizes small [:double])))
    (is (= [nil nil nil] (map #(nest/tile-sizes % [:double]) [nil (dissoc small :l2) (assoc small :vector-bytes 8)]))))
  (let [[group & more] (nest/plan layer small)
        names (zipmap (distinct (filter symbol? (flatten (:tree group)))) (range)) renamed (zipmap (distinct (filter symbol? (flatten tiles))) (range))]
    (is (nil? more))
    (is (= (walk/postwalk-replace renamed tiles) (walk/postwalk-replace names (:tree group))))
    (testing "Four rows of the product are there at a time, and one of what follows"
      (is (= '#{c d} (:private group)))
      (is (= '{c [4 m] d [m]} (rooms layer group '[c d])))
      (is (= #{[2 4]} (set (keep #(when (map? %) (:extents %)) (tree-seq sequential? seq (:tree (nest/rooms layer group)))))))))
  (testing "A sum that uses each element once stays in rows"
    (is (= (nest/plan (nest-program '[[a [i l]] [b [i l]]])) (nest/plan (nest-program '[[a [i l]] [b [i l]]]) small)))))

(deftest copies-and-blocks-that-are-refused
  (let [group (assoc (first (nest/plan layer)) :private #{}) equations (walk/postwalk-replace '{t0 i t1 j t2 l t3 l2 t4 q t5 j2} (:equations group))
        with (fn [change] (refusal layer (assoc group :equations equations :tree (walk/postwalk change tiles))))
        node (fn [tag x f] (fn [form] (if (and (vector? form) (= [tag x] (take 2 form))) (f form) form)))]
    (is (nil? (with identity)))
    (doseq [[reason change]
            {:blocks (node :block '[f1 l 2] #(assoc % 1 '[g1 l 2]))
             :copy (node :copy '[b [l j]] #(assoc % 2 :back))}]
      (is (= reason (with change))))
    (testing "The mode of a copy says whether its value is written there"
      (is (= :copy (with (node :copy '[c [i j]] #(assoc % 2 :in))))))
    (testing "The axes of a copy are those that are left, in any order"
      (is (nil? (with (node :copy '[b [l j]] #(assoc % 1 '[b [j l]])))))
      (is (= :copy (with (node :copy '[b [l j]] #(assoc % 1 '[b [l]])))))
      (is (= :copy (with (node :copy '[b [l j]] #(assoc % 1 '[b [l j i]])))))
      (is (= :copy (with (node :copy '[b [l j]] #(assoc % 1 '[w []]))))))
    (testing "A table is there before the copy that is read through it"
      (let [p (at/program '[] '[x u] '{x [2] u [:long [2]] t [:long [2]] y [2]}
                          '[[e [t] (map {:axes [[i 2]]} [[u [i]]] (lambda [v] (region [] [v])))] [f [y] (map {:axes [[j 2]]} [[x [(at t [j])]]] (lambda [v] (region [] [v])))]] '[y])
            with (fn [tree] (refusal p {:equations (nth p 2) :private #{} :tree tree}))]
        (is (= :order (with '[[:copy [x [j]] :in [:for [i 2] :up [:point e]] [:for [j 2] :up [:point f]]]])))
        (is (nil? (with '[[:for [i 2] :up [:point e]] [:copy [x [j]] :in [:for [j 2] :up [:point f]]]])))))
    (testing "A copy has a size that is known"
      (is (= :room (with (node :block '[e1 j 4] #(nth % 3)))) "no block of the columns")
      (is (= :blocks (with (node :block '[e1 j 4] #(assoc % 1 '[e1 j 0]))))))
    (testing "The steps keep their order, also across blocks"
      (is (= :steps (with (node :block '[f1 l 2] #(assoc % 2 :down))))))
    (testing "A block of an axis is around its loop, and only of an axis that a leaf has"
      (is (= :points (with (node :for '[q m] (fn [[_ x order & more]] [:block '[h1 l 2] :up (into [:for x order] more)])))))
      (is (= :points (with (node :for '[q m] (fn [[_ x order & more]] [:for x order (into [:block '[h1 q 2] :up] more)]))))))))

(deftest what-looks-like-the-same-program
  (let [same '(lambda [v] (region [] [v]))]
    (testing "One name for loops of two lengths"
      (let [p (at/program '[] '[a b] '{a [2] b [3] c [2] d [3]} [['e '[c] (list 'map '{:axes [[i 2]]} '[[a [i]]] same)] ['f '[d] (list 'map '{:axes [[i 3]]} '[[b [i]]] same)]] '[c d])]
        (is (= :extent (refusal p {:equations (nth p 2) :private #{} :tree '[[:for [i 2] :up [:point e]] [:for [i 3] :up [:point f]]]})))))
    (testing "An axis with the name of a size"
      (let [p (at/program '[k] '[t] '{t [:long [k]] y [:long [2]]} [['e '[y] (list 'map '{:axes [[i 2]]} '[k] same)]] '[y])
            [g] (nest/plan p) called (fn [i read] (list 'map {:axes [[i 2]]} [read] same))]
        (is (nil? (refusal p g)))
        (is (= :equation (refusal p {:equations [(list '= 'e '[y] (called 'k 'k))] :private #{} :tree '[[:for [k 2] :up [:point e]]]})))))
    (testing "Zeros with another sign"
      (let [p (at/program '[n] '[x] '{x [n] y [n]} '[[e [y] (map {:axes [[i n]]} [[x [(- i 1)] 0.0]] (lambda [v] (region [] [v])))]] '[y]) [g] (nest/plan p)]
        (is (= :equation (refusal p (walk/postwalk #(if (= 0.0 %) -0.0 %) g))))))
    (testing "An input that is overwritten before it is read"
      (let [[tag facts body outputs] (at/program '[n] '[x] '{x [n] y [n] z [n]}
                                                 [['e '[y] (list 'map '{:axes [[i n]]} '[[x [i]]] same)] ['f '[z] '(map {:axes [[i n]]} [] (lambda [] (region [] [0.0])))]] '[y z])
            p (ir/validate! (list tag (-> facts (assoc :destinations '{z x}) (assoc :effects '#{[:write x]}) (assoc-in [:equations 'f :effects] '#{[:write x]})) body outputs))
            [g h] (nest/plan p) one {:equations (nth p 2) :private #{} :tree '[[:for [i n] :up [:point e]] [:for [i n] :up [:point f]]]}]
        (is (nil? (refusal p g h)))
        (is (= :order (refusal p h g)))
        (is (= :destination (refusal p one)))
        (is (= :private (refusal p g (assoc h :private '#{z}))))))))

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

(defn- both
  "What the trees compute in the interpreter and in C, or why they are refused."
  [program args private tree]
  (let [groups [{:equations (nth program 2) :private private :tree tree}] vectors (fn [xs] (mapv #(if (number? %) % (vec %)) xs))]
    (or (refusal program (first groups))
        (let [f (native/compile-program program {:target small :loops (fn [program _] [(assoc (first groups) :equations (nth program 2))])}) one? (= 1 (count (last program)))]
          [(mapv #(if (map? %) (:data %) %) (nest/interpret program groups args))
           (if (= :compiler (:declined f)) :no-compiler
               (vectors (cond-> (with-redefs-fn {#'native/step-elements 1} #(apply f (lt/native program args))) one? vector)))]))))

(defn- same? [want [interpreted compiled]] (and (= want interpreted) (contains? #{want :no-compiler} compiled)))

(deftest what-a-copy-gets
  (let [same '(lambda [v] (region [] [v])) sum '(lambda [s v] (region [] [(raster.numeric/+ s v)]))
        fold (fn [axes over initial] {:axes axes :over [over] :order :left :identities [initial] :dtypes [:double]})]
    (testing "An equation in it that only starts there reads its value elsewhere"
      (let [p (at/program [] '[x] '{x [2] y [2] z [2]} [['e '[y] (list 'reduce (fold '[[i 2]] '[j 1] 0.0) '[[x [0]]] sum)] ['f '[z] (list 'map '{:axes [[i 2]]} '[[x [i]]] same)]] '[y z])]
        (is (same? [[3.0 3.0] [3.0 5.0]] (both p [[3.0 5.0]] #{} '[[:copy [x [i]] :in [:for [i 2] :up [:start e] [:point f]]] [:for [j 1] :up [:for [i 2] :up [:step e]]]])))))
    (testing "An equation may have the name of an axis"
      (let [p (at/program [] '[x] '{x [2] y [2] z [2]} [['i '[y] (list 'map '{:axes [[h 2]]} '[[x [0]]] same)] ['f '[z] (list 'map '{:axes [[i 2]]} '[[x [i]]] same)]] '[y z])]
        (is (same? [[3.0 3.0] [3.0 5.0]] (both p [[3.0 5.0]] #{} '[[:for [h 2] :up [:point i]] [:copy [x [i]] :in [:for [i 2] :up [:point f]]]])))))
    (testing "Two copies with the same axes have their own blocks"
      (let [p (at/program [] '[x] '{x [2] y [2] z [2]} [['e '[y] (list 'map '{:axes [[i 2]]} '[[x [i]]] same)] ['f '[z] (list 'map '{:axes [[i 2]]} '[[x [i]]] same)]] '[y z])]
        (is (same? [[3.0 5.0] [3.0 5.0]] (both p [[3.0 5.0]] #{} '[[:block [a i 1] :up [:copy [x [i]] :in [:for [i 2] :up [:point e]]]] [:block [b i 2] :up [:copy [x [i]] :in [:for [i 2] :up [:point f]]]]])))))
    (testing "The initial value of a fold is not in a copy"
      (let [p (at/program [] '[x] '{x [1] a [] b []} [['e '[a] (list 'reduce (fold [] '[i 1] 0.0) '[[x [i]]] sum)] ['f '[b] (list 'reduce (fold [] '[i 1] 'a) '[[x [i]]] sum)]] '[a b])]
        (is (= :copy (both p [[3.0]] #{} '[[:copy [a []] :back [:fold e] [:fold f]]])))))
    (testing "An equation without points says nothing about its places"
      (let [p (fn [read n] (at/program '[n] '[x t] {'x [1] 't '[:long [1]] 'u '[:long [n]] 'y [1 n]} [['g '[u] (list 'map '{:axes [[h n]]} '[h] same)] ['e '[y] (list 'map {:axes [['i 1] ['j n]]} [read] same)]] '[y]))
            tree (fn [n] [[:for ['h 'n] :up [:point 'g]] [:copy '[x [i]] :in [:for '[i 1] :up [:for ['j n] :up [:point 'e]]]]])
            with (fn [read n] (try (nest/verify! (p read n) [{:equations (nth (p read n) 2) :private #{} :tree (tree n)}]) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))]
        (is (= :copy (with '[x [(at t [i])]] 'n)))
        (is (nil? (with '[x [i]] 'n)))
        (is (nil? (with '[x [(* 5 i)] 0.0] 'n)))))
    (testing "A table with the name of an axis is no axis"
      (let [p (fn [table axis]
                (at/program [] ['a 'b table] {'a [1 1] 'b [1 1] table '[:long [1]] 'c [1 1] 's [1]}
                            [['e '[c] (list 'reduce (fold '[[i 1] [j 1]] '[l 1] 0.0) [['a '[i l]] ['b [(list 'at table '[l]) 'j]]]
                                            '(lambda [r x y] (region [] [(raster.numeric/+ r (raster.numeric/* x y))])))]
                             ['f '[s] (list 'reduce (fold '[[i 1]] [axis 1] 0.0) [['c ['i axis]]] sum)]] '[s]))
            tree (fn [axes] [[:copy ['b axes] :in '[:for [i 1] :up [:for [j 1] :up [:fold e]]]] '[:for [i 1] :up [:fold f]]])]
        (is (= :copy (both (p 'h 'h) [(ir/tensor [1 1] [2.0]) (ir/tensor [1 1] [3.0]) [0]] #{} (tree '[l j h]))))
        (is (same? [[6.0]] (both (p 'h 'h) [(ir/tensor [1 1] [2.0]) (ir/tensor [1 1] [3.0]) [0]] #{} (tree '[l j]))))
        (is (= (map :tree (nest/plan (p 'table 'k) small)) (map :tree (nest/plan (p 't4 'k) small))))))
    (testing "A number that is made in a copy is there after it"
      (let [p (at/program [] '[x] '{x [2] y [2] z [2] w [2]}
                          [['e '[y z] '(reduce {:axes [[i 2]] :over [[j 1]] :order :left :identities [0.0 0.0] :dtypes [:double :double]} [[x [i]]] (lambda [s t v] (region [] [(raster.numeric/+ v v) v])))]
                           ['f '[w] (list 'map '{:axes [[i 2]]} '[[y [i]]] same)]] '[z w])]
        (is (same? [[3.0 5.0] [6.0 10.0]] (both p [[3.0 5.0]] '#{y} '[[:for [i 2] :up [:copy [z []] :back [:fold e]] [:point f]]])))))
    (testing "A copy at the top is made once in each call"
      (let [p (at/program '[m] '[x] '{x [2] y [1]} [['e '[y] (list 'scatter-add '{:axes [[i 2] [j m]] :to [0]} '[[x [i]]] same)]] '[y])]
        (is (same? [[15.0]] (both p [[1.0 2.0] 5] #{} '[[:copy [x [i]] :in [:for [i 2] :up [:for [j m] :up [:add e]]]]])))))
    (testing "What is copied has the room of the copy, and a number has none"
      (let [p (at/program [] '[x] '{x [2] y [2] z [2]} [['e '[y] (list 'reduce (fold '[[i 2]] '[j 1] 0.0) '[[x [i]]] sum)] ['f '[z] (list 'map '{:axes [[i 2]]} '[[y [i]]] same)]] '[z])]
        (is (= :copy (both p [[3.0 5.0]] '#{y} '[[:for [i 2] :up [:copy [y []] :back [:fold e] [:point f]]]])))
        (is (same? [[3.0 5.0]] (both p [[3.0 5.0]] '#{y} '[[:copy [y [i]] :back [:block [b i 1] :up [:for [i 2] :up [:fold e]] [:for [i 2] :up [:point f]]]]])))))
    (testing "An axis has not the name of a size, which another equation may read"
      (let [p (at/program '[n] '[x] '{x [n] y [:long [2]] z [:long [2]]} [['e '[y] (list 'map '{:axes [[n 2]]} '[n] same)] ['f '[z] (list 'map '{:axes [[j 2]]} '[n] same)]] '[y z])]
        (is (= :extent (both p [[3.0 5.0 4.0]] #{} '[[:for [n 2] :up [:point e]] [:for [j 2] :up [:point f]]])))))
    (testing "Reads that differ in the sign of a zero have no copy together"
      (let [p (at/program [] '[a b] '{a [1 1] b [1 1] c [1 1]}
                          [['e '[c] (list 'reduce (fold '[[i 1] [j 1]] '[l 1] 0.0) '[[a [i l]] [b [l (- j 1)] 0.0] [b [l (- j 1)] -0.0]]
                                          '(lambda [r x y z] (region [] [(raster.numeric/+ r (raster.numeric/* x (raster.numeric/- y z)))])))]] '[c])]
        (is (= '#{c} (set (keep #(when (map? %) (:value %)) (tree-seq sequential? seq (:tree (nest/rooms p (first (nest/plan p small)))))))))))))

(deftest random-programs
  (println "trees of loops:" (check-random (range 60))))

;; Trees that were changed at random. Whatever the checker lets through has to give the same bits.

(defn- pick [^java.util.Random r xs] (nth (vec xs) (.nextInt r (count xs))))

(def folds
  "Programs with a fold that tiles are for."
  {:layer layer :rows at/product
   :transposed (nest-program '[[a [l i]] [b [j l]]])
   :last-first (walk/postwalk-replace '{:left :right} (nest-program '[[a [i l]] [b [l j]]]))
   :each (nest-program '[[a [i l j]] [b [l j]]])
   ;; A product for each p, with two results, one of them of neighbours.
   :batch (at/program '[p n m k] '[a b] '{a [p n k] b [p k m] c [p n m] d [p n m] s [p m]}
                      '[[e [c d] (reduce {:axes [[h p] [i n] [j m]] :over [[l k]] :order :left :identities [0.0 1.0] :dtypes [:double :double]}
                                         [[a [h i l]] [b [h l j]] [a [h i (- l 1)] 0.5]]
                                         (lambda [r q x y z] (region [(let-value v :double (raster.numeric/* x y))] [(raster.numeric/+ r v) (raster.numeric/- z (raster.numeric/* q y))])))]
                        [f [s] (reduce {:axes [[h p] [j m]] :over [[i n]] :order :right :identities [0.0] :dtypes [:double]}
                                       [[c [h i j]] [d [h i j]]] (lambda [r x y] (region [] [(raster.numeric/- (raster.numeric/* r x) y)])))]]
                      '[d s])
   ;; What reads a row at other places of it than its own, and through a table with the name that a plan has for an axis.
   :neighbours (at/program '[n m k] '[a b t4] '{a [n k] b [k m] t4 [:long [m]] c [n m] d [n m]}
                           '[[e [c] (reduce {:axes [[i n] [j m]] :over [[l k]] :order :left :identities [0.0] :dtypes [:double]} [[a [i l]] [b [l j]]]
                                            (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]
                             [f [d] (map {:axes [[i n] [j m]]} [[c [i (+ j 1)] 9.0] [c [i (at t4 [j])]] [c [i j]]]
                                         (lambda [x y z] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ p z)])))]]
                           '[d])
   :chain (at/program '[n m k q] '[a b w] '{a [n k] b [k m] w [m q] c [n m] d [n q]}
                      '[[e [c] (reduce {:axes [[i n] [j m]] :over [[l k]] :order :left :identities [0.0] :dtypes [:double]} [[a [i l]] [b [l j]]]
                                       (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]
                        [f [d] (reduce {:axes [[i n] [j q]] :over [[l m]] :order :left :identities [0.0] :dtypes [:double]} [[c [i l]] [w [l j]]]
                                       (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]]
                      '[d])
   ;; Equations with the names that a plan has for axes, two that read b at one place, and a number that starts a fold.
   :names (at/program '[n m k] '[a b] '{a [n k] b [k m] s [] c [n m] d [n m] g [k m]}
                      '[[t3 [s] (reduce {:axes [] :over [[l k]] :order :left :identities [0.5] :dtypes [:double]} [[a [0 l] 0.25]] (lambda [r x] (region [] [(raster.numeric/+ r x)])))]
                        [t1 [c] (reduce {:axes [[i n] [j m]] :over [[l k]] :order :left :identities [s] :dtypes [:double]} [[a [i l]] [b [l j]] [s []]]
                                        (lambda [r x y z] (region [(let-value p :double (raster.numeric/* x y)) (let-value q :double (raster.numeric/+ r p))] [(raster.numeric/- q z)])))]
                        [t0 [d] (map {:axes [[i n] [j m]]} [[c [i j]] [s []] [b [0 j] 0.125]] (lambda [x y z] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/- p z)])))]
                        [t2 [g] (map {:axes [[l k] [j m]]} [[b [l j]]] (lambda [x] (region [] [(raster.numeric/* x x)])))]]
                      '[d g])
   ;; Lengths that are numbers, one of them 0 or 1 for some, and sums at places that a table gives.
   :binned (at/program '[n m] '[a t b] '{a [n 3] t [:long [n]] b [4 3] h [4 3] c [n 3] e [2 3]}
                       '[[f [h] (scatter-add {:axes [[i n] [j 3] [q m]] :to [(at t [i]) j]} [[a [i j]] [b [(at t [i]) j]]] (lambda [x y] (region [] [(raster.numeric/- x y)])))]
                         [g [c] (map {:axes [[i n] [j 3]]} [[h [(at t [i]) j] 0.5] [a [i j]] [a [i j]]] (lambda [x y z] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/- p z)])))]
                         [k [e] (reduce {:axes [[i 2] [j 3]] :over [[l 4]] :order :right :identities [0.0] :dtypes [:double]} [[h [l j]] [h [(+ i 1) j]]]
                                        (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]]
                       '[c e])
   ;; Any part of it may be in a copy, and what is read of a row is one number, a block or all.
   :constant (at/program [] '[a b] '{a [3 2] b [2 4] c [3 4] d [3 4] s [3]}
                         '[[e [c] (reduce {:axes [[i 3] [j 4]] :over [[l 2]] :order :left :identities [0.0] :dtypes [:double]} [[a [i l]] [b [l j]]]
                                          (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]
                           [f [d] (map {:axes [[i 3] [j 4]]} [[c [i j]] [b [0 j]]] (lambda [x y] (region [] [(raster.numeric/* x y)])))]
                           [g [s] (reduce {:axes [[i 3]] :over [[j 4]] :order :right :identities [0.0] :dtypes [:double]} [[d [i j]] [c [i j]]]
                                          (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]]
                         '[s])})

(defn- a-program
  "One of `folds`, or a random program."
  [^java.util.Random r]
  (or (when (zero? (.nextInt r 3))
        (let [seed (.nextInt r 100000)] (when-let [program (some-> (#'at/random-program seed) simplify/simplify fusion/fuse)] (when (seq (nth program 2)) [[:random seed] program]))))
      (pick r folds)))

(defn- random-arguments
  "Arguments of the program for these extents. A table may have a place that does not exist."
  [^java.util.Random r [_ {:keys [inputs values]} :as program] extents]
  (into (mapv (fn [x] (let [{:keys [shape dtype]} (values x) shape (map #(get extents % %) shape)]
                        (ir/tensor shape (repeatedly (reduce * shape) (if (= :long dtype) #(long (- (.nextInt r (+ 1 (long (first shape)))) (if (zero? (.nextInt r 6)) 1 0))) #(ir/literal dtype (* 0.37 (- (.nextInt r 9) 4))))))))
              inputs)
        (map extents) (ir/free-sizes program)))

(defn- outcome [f] (try (lt/bits (f)) (catch clojure.lang.ExceptionInfo e (if (= :index (or (:reason (ex-data e)) (:declined (ex-data e)))) :index (throw e)))))

(defn edited
  "The group with one change of its tree at random, or of what is private. It may compute something else, or nothing."
  [^java.util.Random r {:keys [equations tree] :as group}]
  (let [inner? (fn [node] (#{:for :block :copy} (first node)))
        paths ((fn paths [path nodes] (cons path (mapcat (fn [k node] (when (inner? node) (paths (conj path k) (drop 3 node)))) (range) nodes))) [] tree)
        at (fn at [nodes [k & more] f] (if k (update nodes k #(into (subvec % 0 3) (at (subvec % 3) more f))) (vec (f nodes))))
        axes (distinct (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs)) equations))
        accesses (for [[_ _ ys [_ {:keys [axes]} reads]] equations, x (concat (filter vector? reads) (map (fn [y] [y (mapv first axes)]) ys))] x)
        fresh (first (remove (set (flatten tree)) (map #(symbol (str "b" %)) (range))))
        way #(pick r [:up :up :up :down])
        ;; Some neighbours among the nodes, put into another one.
        wrap (fn [head] (fn [nodes] (let [from (.nextInt r (count nodes)) to (+ from 1 (.nextInt r (- (count nodes) from)))]
                                      (concat (take from nodes) [(into head (subvec nodes from to))] (drop to nodes)))))
        here (fn [f] (update group :tree at (pick r paths) f))
        one (fn [f] (here (fn [nodes] (let [k (.nextInt r (count nodes))] (concat (take k nodes) (f (nodes k)) (drop (inc k) nodes))))))]
    (case (long (.nextInt r 9))
      (0 1) (if (seq axes) (here (wrap [:block [fresh (first (pick r axes)) (inc (.nextInt r 3))] (way)])) group)
      (2 3) (let [[y place] (pick r accesses) used (filterv (set (map first axes)) (distinct (flatten place)))]
              (here (wrap [:copy [y (vec (filter (fn [_] (< (.nextDouble r) 0.9)) (if (.nextBoolean r) used (rseq used))))] (pick r [:in :back])])))
      4 (one (fn [[tag x order & [[tag* x* order* & more* :as only] & others] :as node]]
               (if (and (inner? node) (nil? others) (inner? only)) [[tag* x* order* (into [tag x order] more*)]] [node])))
      5 (one (fn [node] (if (inner? node) [(assoc node 2 (way))] [node])))
      6 (one (fn [[tag x order & nodes :as node]] (if (inner? node) (let [k (.nextInt r (inc (count nodes)))] (for [part (split-at k nodes) :when (seq part)] (into [tag x order] part))) [node])))
      7 (here (fn [nodes] (let [k (.nextInt r (count nodes)) [a b] (drop k nodes)]
                            (if (and b (inner? a) (= (take 3 a) (take 3 b))) (concat (take k nodes) [(into a (drop 3 b))] (drop (+ 2 k) nodes)) nodes))))
      8 (update group :private (fn [private] (let [y (pick r (mapcat #(nth % 2) equations))] (if (contains? private y) (disj private y) (conj private y))))))))

(defn random-groups
  "Groups for the program after some changes that the checker lets through, two of them made one now and then, from the default for no target or for `small`."
  [^java.util.Random r program changes]
  (reduce (fn [groups _]
            (let [k (.nextInt r (count groups)) [a b] (drop k groups)
                  groups* (if (and b (zero? (.nextInt r 12)))
                            (into (conj (subvec groups 0 k) (merge-with into a b)) (drop (+ 2 k) groups))
                            (update groups k #(edited r %)))]
              (try (nest/verify! program groups*) (catch clojure.lang.ExceptionInfo e (when-not (:reason (ex-data e)) (throw e)) groups))))
          (nest/plan program (pick r [nil small])) (range changes)))

(defn check-edits
  "Random legal groups for `folds` and random programs give the bits of the equations. Returns how many had what."
  [seeds]
  (let [counts (volatile! {})]
    (doseq [seed seeds :let [r (java.util.Random. seed) [label program] (a-program r) [_ {:keys [sizes]}] program groups (random-groups r program 25)
                             kinds (frequencies (filter #{:block :copy :back} (flatten (map :tree groups))))]
            k (range 3)
            :let [extents (zipmap sizes (repeatedly #(pick r (if (zero? k) [0 1 5] [1 2 3 5]))))
                  args (random-arguments r program extents)]]
      (vswap! counts (partial merge-with +) (update-vals kinds (constantly 1)) {:all 1})
      (is (= (outcome #(map ir/data (ir/interpret program args))) (outcome #(map ir/data (nest/interpret program groups args)))) (pr-str seed label extents (map :tree groups))))
    @counts))

(defn check-compiled
  "The C of the default and of random groups for `folds` and random programs gives the bits of the equations, also with fused steps and in calls of a few points. Returns how many programs were compiled."
  [seeds]
  (count
   (for [seed seeds :let [r (java.util.Random. seed) [label program] (if (zero? (mod seed 4)) (a-program r) (nth (vec folds) (mod seed (count folds)))) permissions (if (.nextBoolean r) #{:contract} #{}) changed? (odd? (quot seed (count folds)))
                          f (native/compile-program program {:permissions permissions :target (assoc small :fused? true) :loops (when changed? (fn [program _] (random-groups r program 25)))})
                          {[_ {:keys [sizes]} :as equations] :program :keys [groups]} (:schedule (meta f))]
         :when (not (or (= :compiler (:declined f)) (and (vector? label) (:declined f))))
         _ [(is (fn? f) (pr-str seed label f))] :when (fn? f)
         :let [results (doall
                        (for [k (range 6)
                              :let [extents (zipmap sizes (repeatedly #(pick r (if (zero? k) [0 1 5] [1 2 4 5 9]))))
                                    args (random-arguments r program extents)
                                    want (outcome #(map ir/data (ir/interpret equations args)))
                                    got (with-redefs-fn {#'native/step-elements (pick r [7 262144])}
                                          (fn [] (outcome #(let [y (apply f (lt/native program args))] (map (fn [y] (if (number? y) [y] (vec y))) (if (= 1 (count (last program))) [y] y))))))]]
                          (is (= want got) (pr-str seed label extents permissions (map :tree groups)))))]]
     (count results))))

(deftest other-choices
  (let [tree (fn [choice] (map :tree (nest/plan layer nil choice)))]
    (testing "Each fold by itself, or a mapped axis inside"
      (is (= '[[:for [t0 n] :up [:for [t1 m] :up [:fold e] [:point f]] [:fold g]]] (first (tree '{:folds {e :points}}))))
      (is (= (tree nil) (tree {}) (tree '{:folds {e :rows}}))))
    (testing "An equation that joins no other"
      (is (= [2 '[[:for [t3 n] :up [:for [t4 m] :up [:point f]] [:fold g]]]] ((juxt count second) (tree '{:apart #{f}})))))
    (testing "Sizes of tiles need no facts of a machine"
      (is (= (map :tree (nest/plan layer small)) (tree '{:folds {e {:rows 2 :columns 4 :depth 2 :height 4}}})))
      (is (= '[c] (keep #(when (= :copy (first %)) (first (second %))) (filter vector? (tree-seq vector? seq (first (tree '{:folds {e {:rows 2 :columns 4 :depth 2 :height 4 :pack? false}}}))))))))
    (testing "What cannot be followed"
      (doseq [[at choice] '{x {:folds {x :rows}} f {:folds {f :rows}} e {:folds {e {:rows 2}}} g {:folds {g {:rows 2 :columns 4 :depth 2 :height 4}}} y {:apart #{y}} :fold {:fold {}}
                           :apart {:apart [f]} :folds {:folds [[e :rows]]}}]
        (is (= [:choice at] (try (tree choice) (catch clojure.lang.ExceptionInfo e ((juxt :reason :at) (ex-data e))))))))
    (testing "The row loop has one block height, unless the two folds are kept apart"
      (let [p (:chain folds) sizes (nest/tile-sizes small [:double])
            conflict {:folds {'e sizes 'f (assoc sizes :height 8)}}
            height #(get-in % [:tree 0 1 2])]
        (is (= [4] (map height (nest/plan p small {:folds {'f sizes}}))))
        (is (= [:choice 'f] (try (nest/plan p small conflict) (catch clojure.lang.ExceptionInfo e ((juxt :reason :at) (ex-data e))))))
        (is (= [4 8] (map height (nest/plan p small (assoc conflict :apart '#{f})))))))
    (testing "A missing vector fact leaves the other choices available for explicit tiles"
      (let [choice {:folds {'e (nest/tile-sizes small [:double])}}
            ways (fn [target] (set (map (comp second first) (nest/choices layer target choice))))]
        (is (contains? (ways {:vector-registers 16 :vector-bytes 32}) :shape))
        (doseq [target [{:vector-registers 16} {:vector-bytes 32}]]
          (is (= (ways nil) (ways target)))
          (is (contains? (ways target) :depth)))))
    (testing "One step from a choice"
      (is (= '[[e :loops] [e :loops] [e :rows] [e :rows] [e :depth] [e :depth] [e :height] [e :height] [e :pack] [g :loops] [f :apart] [g :apart]] (map (comp (partial take 2) first) (nest/choices layer small nil))))
      (is (= '[[e :loops] [g :loops] [f :apart] [g :apart]] (map (comp (partial take 2) first) (nest/choices layer nil nil))))
      (is (= '#{} (:apart (second (last (nest/choices layer nil '{:apart #{g}})))))))
    (testing "All of them give the bits of the equations"
      (doseq [[label program] folds [change choice] (nest/choices program small nil) seed (range 3)
              :let [r (java.util.Random. seed) args (random-arguments r program (zipmap (:sizes (second program)) (repeatedly #(pick r [1 2 3 5]))))]]
        (is (= (outcome #(map ir/data (ir/interpret program args))) (outcome #(map ir/data (nest/interpret program (nest/plan program small choice) args)))) (pr-str label change seed))))))

(deftest compiled-trees
  (println "compiled trees:" (check-compiled (range 28)))
  (testing "Loops of a caller that compute something else"
    (is (= :leaves (try (native/compile-program layer {:loops (fn [_ groups] (update-in groups [0 :tree 0] #(into (subvec % 0 3) (reverse (drop 3 %)))))}) (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))))

(deftest random-changes
  (println "changed trees:" (check-edits (range 200))))
