(ns page-choice-cases
  "Page choice decides how many leases a route holds: one per run of
  physically contiguous pages and root. Pure checks of paged-pool/choose."
  (:require [clojure.test :refer [deftest is run-tests testing]]
            [paged-access :as access]
            [paged-pool :as pool]))

(defn- state [free routes]
  {:free (into (sorted-set) free) :routes (update-vals routes #(hash-map :pages %))})

(defn- run-count [pages] (count (access/runs 1 pages (count pages))))

(defn- refused? [f]
  (try (f) false (catch clojure.lang.ExceptionInfo e (= :capacity (:declined (ex-data e))))))

(deftest chosen-pages-are-free-and-distinct
  (let [rng (java.util.Random. 7)]
    (dotimes [_ 2000]
      (let [free (filter (fn [_] (< (.nextDouble rng) 0.6)) (range 24))
            n (.nextInt rng 8)
            after (when (.nextBoolean rng) (.nextInt rng 24))
            grow? (.nextBoolean rng)
            s (state free {:x [(.nextInt rng 24)]})]
        (if (<= n (count free))
          (let [pages (pool/choose s n after grow?)]
            (is (= n (count pages) (count (distinct pages))))
            (is (every? (set free) pages))
            (when (and after (pos? n) (contains? (:free s) (inc after)))
              (is (= (inc after) (first pages)) "continues the route's run")))
          (is (refused? #(pool/choose s n after grow?))))))))

(deftest restores-fit-whole-runs
  (testing "the smallest free run that holds the request, whole, lowest first"
    (is (= [6 7] (pool/choose (state [0 1 2 3 4 6 7 9 10] {}) 2 nil false)))
    (is (= [0 1 2 3 4] (pool/choose (state [0 1 2 3 4 6 7 9 10] {}) 5 nil false))))
  (testing "no run is large enough: largest first, then the best fit"
    (is (= [0 1 2 3 4 6 7] (pool/choose (state [0 1 2 3 4 6 7 9 10] {}) 7 nil false))))
  (testing "a restore continues its shared prefix"
    (is (= [5 6] (pool/choose (state [5 6 7 20 21] {}) 2 4 false)))))

(deftest appends-leave-room-to-grow
  ;; Route :a ends at page 1 and may grow into page 2, so a new route starts
  ;; in the middle of the free run rather than right after it.
  (is (= [7] (pool/choose (state (range 2 12) {:a [0 1]}) 1 nil true)))
  (is (= [2] (pool/choose (state (range 2 12) {:a [0 1]}) 1 1 true))))

(defn- grow
  "Routes append one page each per round, interleaved like decode lanes."
  [choose routes rounds pages]
  (loop [s (state (range pages) (zipmap (range routes) (repeat []))) r 0]
    (if (= r rounds)
      (mapv #(run-count (get-in s [:routes % :pages])) (range routes))
      (recur (reduce (fn [s i]
                       (let [pg (first (choose s (peek (get-in s [:routes i :pages]))))]
                         (-> s (update :free disj pg) (update-in [:routes i :pages] conj pg))))
                     s (range routes))
             (inc r)))))

(deftest interleaved-growth-stays-contiguous
  (let [chosen #(pool/choose %1 1 %2 true)
        first-free (fn [s _] [(first (:free s))])]
    (doseq [[routes rounds] [[3 15] [4 15] [8 7]]]
      (is (every? #{1} (grow chosen routes rounds 64)) "one run, so one lease per root")
      (is (every? #{rounds} (grow first-free routes rounds 64)) "first free: one run per page"))
    ;; Near capacity runs must split, but stay few.
    (is (every? #(<= % 3) (grow chosen 3 21 64)))))

(let [{:keys [fail error]} (run-tests 'page-choice-cases)]
  (when (pos? (+ fail error)) (System/exit 1)))
