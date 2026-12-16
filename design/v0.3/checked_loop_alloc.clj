(ns checked-loop-alloc)
(load-file "../../design/v0.3/checked_ad_cases.clj")
(require '[checked-ad-cases :as cases] '[checked-ad :as ad] '[checked-loop :as loops])

;; HotSpot, calling thread only. Each sample is one invocation, not live bytes.
(def mx (java.lang.management.ManagementFactory/getThreadMXBean))
(defn median-bytes [f]
  (let [sample (fn []
                 (let [start (.getCurrentThreadAllocatedBytes mx)]
                   (f)
                   (- (.getCurrentThreadAllocatedBytes mx) start)))]
    (nth (sort (repeatedly 7 sample)) 3)))

(doseq [v [#'cases/sum-x #'cases/iterate-x]
        :let [p (cases/plan v)]
        [mode f] [[:trace ad/linearize] [:structured loops/linearize]]]
  (let [build #(f p [0.125 1000])
        l (build)
        back #(ad/pull l 1.0)]
    (dotimes [_ 6] (build) (back))
    (prn {:method (:name (meta v)) :mode mode
          :linearize (median-bytes build) :pull (median-bytes back)})))
