(ns raster.compiler.storage-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.dataflow :as flow]
            [raster.compiler.storage :as storage]))

(deftest ordered-ports
  (is (= {:live #{0 1} :users [[[1 0] [1 1]] [] []]}
         (flow/index [[] [0 0] [1]] [1 1])))
  (doseq [[args roots] [[[[] [1]] [0]] [[[1] []] [1]] [[[]] [-1]]]]
    (is (thrown? Exception (flow/index args roots)))))

(deftest independently-check-last-reads
  (let [args [[] [0] [1] [0] [2 3]] roots [4 3] sizes [4 4 4 4 4] material [1 3 4]
        intervals (flow/intervals args roots sizes material)
        valid (storage/allocate intervals true)
        verify #(storage/verify! args roots sizes material %)]
    (is (= [[1 4 4] [3 5 4] [4 5 4]] intervals))
    (is (verify valid))
    ;; A broken analysis ended 1 at the inline node, prior to execution.
    (doseq [invalid [(storage/allocate (assoc-in intervals [0 1] 2) true)
                     (assoc-in valid [:slots 4] 0)
                     (assoc-in valid [:buffers 1 1] 3)
                     (update valid :slots dissoc 1)]]
      (is (thrown? Exception (verify invalid))))
    (is (thrown? Exception (storage/verify! [[] [0] [0]] [1 2] [1 1 1] [1 2]
                                           {:slots {1 0 2 0} :buffers [[3 1]]})))))

;; Original exhaustive search provides a small independent oracle.
(defn reference-allocate [intervals reuse?]
  (reduce
   (fn [{:keys [slots buffers]} [i end size]]
     (let [choices (when reuse?
                     (keep-indexed (fn [k [until capacity]]
                                     (when (and (< until i) (<= size capacity)) [capacity k]))
                                   buffers))
           slot (or (second (first (sort choices))) (count buffers))
           capacity (get-in buffers [slot 1] size)]
       {:slots (assoc slots i slot) :buffers (assoc buffers slot [end capacity])}))
   {:slots {} :buffers []} intervals))

(deftest generated-regions
  (let [rng (java.util.Random. 545)]
    (dotimes [_ 120]
      (let [n (+ 3 (.nextInt rng 40))
            args (into [[]] (for [i (range 1 n)] [(.nextInt rng i) (.nextInt rng i)]))
            roots [(dec n) (.nextInt rng n)]
            live (:live (flow/index args roots))
            sizes (mapv (fn [_] (inc (.nextInt rng 8))) args)
            material (vec (filter #(and (live %) (or ((set roots) %) (.nextBoolean rng))) (range 1 n)))
            intervals (flow/intervals args roots sizes material)]
        (doseq [reuse? [true false]]
          (let [result (storage/allocate intervals reuse?)]
            (is (= (reference-allocate intervals reuse?) result))
            (is (storage/verify! args roots sizes material result))))))))

(deftest iteration-ownership
  ;; 1 is used twice by 2 and again by 3. All reads feed loop 4.
  (let [args [[] [0] [1 1] [1 2] [3] [1]]
        owners (fn [roots pointwise]
                 (flow/iteration-owners (:users (flow/index args roots)) roots pointwise #{4 5}))]
    (is (= {1 4 2 4 3 4} (owners [4] #{1 2 3})))
    (is (= {2 4 3 4} (owners [4 5] #{1 2 3})))
    (is (= {3 4} (owners [2 4] #{1 2 3})))
    ;; A non-pointwise path back to the same loop blocks shared producer 1.
    (is (= {3 4} (owners [4] #{1 3})))))
