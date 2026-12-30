(ns raster.compiler.passes.workspace-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.schedule-test :as st]
            [raster.compiler.passes.workspace :as workspace]))

(def ^:private program @#'ft/program)
(def ^:private fold @#'ft/fold)

(def ^:private cut {:width 8 :limit 4})

(defn- planned
  "The plan, with what `verify!` needs beside it as metadata."
  [p permissions n]
  (let [s (schedule/schedule p permissions) m (kernel/module s :cuda-c 8)]
    (with-meta (workspace/plan s m {'n n 'm n} cut) {:for [s m {'n n 'm n} cut]})))

(defn- reason [plan]
  (try (apply workspace/verify! plan (:for (meta plan))) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest every-plan-replays
  ;; `plan` verifies what it returns. Places are shared where that is possible.
  (let [shared (volatile! 0)]
    (dotimes [seed 80]
      (doseq [p (st/random-programs seed) permissions st/permission-sets n [0 1 100]
              :let [{:keys [offsets workspace bytes]} (planned p permissions n)]]
        (is (every? (fn [[x at]] (<= (+ at (bytes x)) workspace)) offsets))
        (when (< workspace (reduce + (map bytes (keys offsets)))) (vswap! shared inc))))
    (is (<= 5 @shared) (pr-str @shared))))

(deftest a-wrong-plan-is-found
  (let [plans (for [seed (range 40) p (st/random-programs seed)] (planned p #{:reassociate :target-functions} 100))
        without (fn [xs i] (into (subvec xs 0 i) (subvec xs (inc i))))
        moved (frequencies (for [{:keys [offsets] :as plan} plans [x at] offsets [_ other] offsets :when (not= at other)]
                             (reason (assoc-in plan [:offsets x] other))))]
    (is (every? #(< 5 (moved % 0)) [:lost :overlap]) (pr-str moved))
    (is (every? #(nil? (reason %)) plans))
    (is (= :range (reason (-> (first (filter (comp seq :offsets) plans)) (assoc :workspace 0)))))
    (is (= #{:launches}
           (set (for [plan plans change (into [(when (next (:launches plan)) #(update % :launches (comp vec rseq)))]
                                              (mapcat (fn [i] [#(update % :launches without i) #(update-in % [:launches i :groups] dec)
                                                               #(update-in % [:launches i :numbers :n] dec) #(assoc-in % [:launches i :extent] 7)]))
                                              (range (count (:launches plan))))
                      :when change]
                  (reason (change plan))))))
    (is (= #{:bytes} (set (for [plan plans x (keys (:bytes plan))] (reason (update-in plan [:bytes x] dec))))))
    (is (= #{:outputs :outside} (set (for [plan plans [k change] {:outputs pop :outside #(disj % (first %))} :when (seq (plan k))] (reason (update plan k change))))))))

(deftest a-cut-is-that-of-the-module
  (let [s (schedule/schedule (program [['e '[s] 'reduce (fold :left [0.0]) '[x] [] '[c u] '[(raster.numeric/max c u)]]] '[s]) #{})]
    (is (= {:reason :width :value [2 4]}
           (try (workspace/plan s (kernel/module s :cuda-c 2) {'n 3 'm 3} {:width 4 :limit 2}) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e)))))))

(deftest the-caller-reads-last
  ;; Two numbers for the caller, which no launch reads.
  (let [p (program [['e '[s] 'reduce (fold :left [0.0]) '[x] [] '[c u] '[(raster.numeric/max c u)]]
                       ['f '[t] 'reduce (fold :left [0.0]) '[y] [] '[c u] '[(raster.numeric/max c u)]]]
                      '[s t])
        plan (planned p #{} 100)]
    (is (nil? (reason plan)))
    (is (= :lost (reason (assoc-in plan [:offsets 't] (get-in plan [:offsets 's])))))))

(deftest empty-grid-with-large-leading-axes
  (let [p (axes/program '[n z] [] '{y [n n n z]}
                        '[[e [y] (map {:axes [[i n] [j n] [k n] [l z]]} [] (lambda [] (region [] [1.0])))]] '[y])
        s (schedule/device p #{} nil 8)
        m (kernel/module s :cuda-c 8)
        plan (workspace/plan s m '{n 3000000 z 0} cut)]
    (is (= [:grid] (mapv :kind (:launches s)) (get-in s [:decisions 0 :launches])))
    (is (= 0 (get-in plan [:bytes 'y]) (:workspace plan)))
    (is (empty? (:launches plan)))))

(deftest shared-strips-follow-the-selected-width
  (let [s (assoc (schedule/device axes/product #{} nil 3 {'e 4}) :map-width 4)
        m (kernel/module s :cuda-c 8)
        p (workspace/plan s m '{n 2 m 5 k 7} cut)]
    (is (= '[:grid n m] (get-in s [:launches 0 :extent])))
    (is (= '[:strips 4 n m] (get-in m [:kernels 0 :extent])))
    (is (= 4 (get-in p [:launches 0 :groups])))))

(deftest a-module-must-match-its-schedule
  (let [s (schedule/device axes/product #{} nil 4 {'e 4})
        m (kernel/module s :cuda-c 8)
        sizes '{n 2 m 5 k 7}
        p (workspace/plan s m sizes cut)]
    (doseq [stale [(assoc s :map-width 3) (schedule/device axes/product #{} nil 4)]]
      (is (= :kernels (try (workspace/verify! p stale m sizes cut) nil
                           (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))))))

(deftest tile-discovery
  (is (= {'e 8} (schedule/tile-options (schedule/device axes/product #{} nil 4))))
  (is (empty? (schedule/tile-options (schedule/device axes/product #{} nil 4 {'e 4}))))
  ;; Only the left operand has unit stride along the reduction.
  (is (= :grid (-> (schedule/device axes/product #{:reassociate} nil 4) :launches first :kind))))

(deftest one-partition-per-mapped-point
  (let [p (axes/program '[n m k] '[u start] '{u [n m k] start [] y [n]}
                        '[[e [y] (reduce {:axes [[i n]] :over [[j m] [l k]] :order :right
                                          :identities [start] :dtypes [:double]}
                                         [[u [i j (+ l 1)] -1.0]]
                                         (lambda [x a] (region [] [(raster.numeric/+ x a)])))]] '[y])
        s (schedule/device p #{:reassociate} nil 4)
        module (kernel/module s :cuda-c 8)]
    (is (= [:blocks :combine :grid] (mapv :kind (:launches s))))
    (doseq [[room kinds] [[63 [:grid]] [64 [:blocks :combine :grid]]]]
      (let [target {:group-width 8 :shared-local-memory room}]
        (is (= kinds (mapv :kind (:launches (schedule/device p #{:reassociate} target 4)))))))
    (is (= [:grid] (mapv :kind (:launches (schedule/device p #{} nil 4)))))
    (doseq [[n m k] [[0 3 5] [0 100000 100000] [3 0 4] [2 4 0] [3 1 1] [1 1 8] [4 3 5] [5 9 11]]
            :let [xs [(ir/tensor [n m k] (mapv double (range (* n m k)))) 3.0]
                  plan (workspace/plan s module {'n n 'm m 'k k} cut)
                  blocks (if (> (* m k) (:width cut)) (* n (:blocks (schedule/blocks (* m k) cut))) 0)]]
      (is (= (ir/interpret p xs) (schedule/interpret s xs cut nil)))
      (is (= (* 8 blocks) (get-in plan [:bytes [:block 'e 0 0]])))
      (is (= (cond (zero? n) [] (zero? blocks) [1] :else [blocks n]) (mapv :groups (:launches plan)))))
    (is (= {:n 2 :segments 1}
           (schedule/partition-for :grid {:segments 2 :n 10000000000} cut)))
    (is (nil? (schedule/partition-for :blocks {:segments 1000000000 :n 128} cut)))))
