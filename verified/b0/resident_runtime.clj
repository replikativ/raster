(ns b0.resident-runtime
  "Differential tests at two inherited boundaries. No live device required."
  (:require [b0.resident :as r]
            [b0.resident-check :as cases]
            [clojure.test :refer [deftest is run-tests]]
            [raster.compiler.ir.buffer-view :as bv]
            [raster.gpu.cuda-execution :as cuda]
            [raster.gpu.cuda-execution-test :as fake]
            [raster.gpu.link-module :as link]
            [raster.gpu.resource-cleanup :as cleanup]
            [raster.gpu.runtime-root :as root]))

(defn- admitted? [left right]
  ;; Isolate the exact check invoked before writes. This test does not
  ;; manufacture a public linked plan or submit any unsafe kernel.
  (let [owner (#'link/sealed :owner
               {:module {:spine {:nodes {:left {:view left} :right {:view right}}}}
                :state (atom {:leases {0 {:phase :live :nodes [:left]}}})})]
    (try (#'link/assert-no-leased-write! owner [:right]) true
         (catch clojure.lang.ExceptionInfo e
           (if (= :link-module-runtime-lease-active (:reason (ex-data e))) false (throw e))))))

(deftest aliased-lease-admission
  (let [ids [[:gpu0 :a] [:gpu0 :b] [:gpu1 :a]]
        views (fn [[device id]]
                (let [a (bv/allocation {:id id :device device :memory-space :device :byte-size 16})]
                  (for [i (range 5) j (range i 5)]
                    [[(* 4 i) (* 4 j)] (bv/view a {:dtype :float :shape [(- j i)]
                                                   :byte-offset (* 4 i)})])))
        s (cases/write! (r/executor (zipmap ids (repeat 16))) (first ids) [0 16])]
    (doseq [[span left] (views (first ids))
            :let [[held _] (r/retain s (first ids) span)]
            id ids [target right] (views id)]
      (is (= (admitted? left right) (some? (r/reserve held [] [[id target]])))))))

(deftest submitted-and-released
  (doseq [lost? [false true]]
    (let [{:keys [state native! failure prepared]} (#'fake/fixture)
          p (prepared "vjp")
          graph (cuda/record-graph! state [p] {})
          [s lease] (r/retain (cases/initial) :x [0 8])
          [s op] (r/reserve s [lease] [])
          token (cuda/submit-graph! state graph native!)
          pending (-> s (r/signal op :submit) (r/release lease))]
      (is (= (some? @(:submission-state graph)) (nil? (r/close pending :x))))
      (if lost?
        (let [unknown (r/signal pending op :uncertain)]
          (reset! failure :stream-sync)
          (is (thrown? clojure.lang.ExceptionInfo (cuda/await-event! token native!)))
          (is (thrown? clojure.lang.ExceptionInfo (cuda/destroy-graph! graph)))
          (is (some? @(:submission-state graph)))
          (is (nil? (r/close unknown :x)))
          (is (nil? (r/signal unknown op :reject)))
          ;; Failed drain is terminal for this fake runtime. Do not pretend
          ;; that retrying a destroy supplies completion evidence.
          (is (= :owner-in-use
                 (try (cleanup/release! (::cleanup/owner p)) nil
                      (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))))
        (do (cuda/await-event! token native!)
            (cuda/release-event! token)
            (is (nil? @(:submission-state graph)))
            (is (some? (r/close (r/signal pending op :complete) :x)))
            (is (thrown? clojure.lang.ExceptionInfo (cuda/release-event! token)))
            (cuda/destroy-graph! graph)
            (cleanup/release! (::cleanup/owner p))
            (is (zero? (root/lease-count state))))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'b0.resident-runtime 'raster.gpu.cuda-execution-test)]
    (shutdown-agents)
    (System/exit (+ fail error))))
