(ns raster.compiler.passes.workspace-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.schedule-test :as st]
            [raster.compiler.passes.workspace :as workspace]))

(def ^:private program @#'ft/program)
(def ^:private fold @#'ft/fold)

(defn- planned
  "The plan, with what `verify!` needs beside it as metadata."
  [p permission n]
  (let [s (schedule/schedule p permission) m (kernel/module s :cuda-c 8)]
    (with-meta (workspace/plan s m {'n n 'm n} {:width 8 :limit 4}) {:for [s m]})))

(defn- reason [plan]
  (try (apply workspace/verify! plan (:for (meta plan))) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest every-plan-replays
  ;; `plan` verifies what it returns. Places are shared where that is possible.
  (let [shared (volatile! 0)]
    (dotimes [seed 80]
      (doseq [p (st/random-programs seed) permission [nil :reassociate] n [0 1 100]
              :let [{:keys [offsets workspace bytes]} (planned p permission n)]]
        (is (every? (fn [[x at]] (<= (+ at (bytes x)) workspace)) offsets))
        (when (< workspace (reduce + (map bytes (keys offsets)))) (vswap! shared inc))))
    (is (<= 5 @shared) (pr-str @shared))))

(deftest a-wrong-plan-is-found
  (let [plans (for [seed (range 40) p (st/random-programs seed)] (planned p :reassociate 100))
        without (fn [xs i] (into (subvec xs 0 i) (subvec xs (inc i))))
        moved (frequencies (for [{:keys [offsets] :as plan} plans [x at] offsets [_ other] offsets :when (not= at other)]
                             (reason (assoc-in plan [:offsets x] other))))]
    (is (every? #(< 5 (moved % 0)) [:lost :overlap]) (pr-str moved))
    (is (every? #(nil? (reason %)) plans))
    (is (= :range (reason (-> (first (filter (comp seq :offsets) plans)) (assoc :workspace 0)))))
    (is (= #{:missing} (set (for [plan plans i (range (count (:launches plan)))] (reason (update plan :launches without i))))))
    (is (= #{:order} (set (for [plan plans :when (next (:launches plan))] (reason (update plan :launches (comp vec rseq)))))))))

(deftest the-caller-reads-last
  ;; Two numbers for the caller, which no launch reads.
  (let [p (program [['e '[s] 'reduce (fold :left '[c] [0.0]) '[x] [] '[c u] '[(raster.numeric/max c u)]]
                       ['f '[t] 'reduce (fold :left '[c] [0.0]) '[y] [] '[c u] '[(raster.numeric/max c u)]]]
                      '[s t])
        plan (planned p nil 100)]
    (is (nil? (reason plan)))
    (is (= :lost (reason (assoc-in plan [:offsets 't] (get-in plan [:offsets 's])))))))
