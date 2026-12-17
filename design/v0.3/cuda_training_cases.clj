(ns cuda-training-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [cuda-training :as train]
            [training-cpu :refer [bf packed]]
            [training-checks :as checks]
            [raster.gpu.cuda-runtime :as cu]
            [raster.gpu.runtime-root :as root]))

(defn- check-steps [mode m k n steps]
  (checks/check-steps #(train/train! %1 %2 %3 %4 %5 %6 %7 mode) mode m k n steps)
  (is (zero? (root/lease-count cu/state))))

(deftest resident-sgd
  (doseq [mode [:ordered :batch :native]]
    (check-steps mode 64 96 32 5)
    (check-steps mode 32 40 8 4)
    (check-steps mode 9 13 7 5)))

(deftest failure-cleanup
  (let [inputs {:x (byte-array 512) :target (float-array 256) :current (float-array 1024)}
        run #(train/train! 32 32 8 (float 0.01) inputs 2 #{})
        bind cu/bind-kernel-call
        calls (atom 0)]
    (with-redefs [cu/bind-kernel-call (fn [call]
                                       (when (= 4 (swap! calls inc))
                                         (throw (ex-info "injected bind" {})))
                                       (bind call {}))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"injected bind" (run))))
    (is (zero? (root/lease-count cu/state)))
    (with-redefs [cu/await-event! (fn [_] (throw (ex-info "injected wait" {})))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Completion unknown" (run))))
    (is (zero? (root/lease-count cu/state)))
    (is (empty? (run)))
    (is (zero? (root/lease-count cu/state)))))

(defn projection-probe [mode]
  ;; Basis vectors give an independent scalar recurrence for every
  ;; nonzero weight without building a second dense training graph.
  (let [m 4096 k 3840 n 32 steps 400 rate (float 0.00390625)
        x (float-array (* n k))
        _ (dotimes [i n] (aset-float x (+ (* i k) i) 1.0))
        inputs {:x (packed x) :current (float-array (* m k)) :target (float-array (* m n) 1)}
        result (train/train! m k n rate inputs steps #{steps} mode)
        ^floats w (:current (result steps))
        expected (nth (iterate #(float (- % (* rate (bf (- (bf %) 1.0))))) 0.0) steps)
        times (partition 100 (:replay-ns (meta result)))
        medians (fn [key]
                  (mapv (fn [window]
                          (let [xs (vec (sort (map key window)))]
                            (/ (+ (xs 49) (xs 50)) 2000.0)))
                        times))]
    (dotimes [i (alength w)]
      (when-not (== (aget w i) (if (< (rem i k) n) expected 0.0))
        (throw (ex-info "Incorrect update" {:index i}))))
    (when-not (zero? (root/lease-count cu/state)) (throw (ex-info "Outstanding leases" {})))
    (prn {:mode mode :shape [m k n] :steps steps :weight expected
          :median-replay-us (medians :total) :median-submit-us (medians :submit)})))

(try
  (if (= ["--probe"] (vec *command-line-args*))
    (doseq [mode [:ordered :batch :native :native :batch :ordered]] (projection-probe mode))
    (let [result (run-tests 'cuda-training-cases)]
      (when (pos? (+ (:fail result) (:error result))) (System/exit 1))))
  (finally (shutdown-agents)))
