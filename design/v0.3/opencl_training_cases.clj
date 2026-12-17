(ns opencl-training-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [opencl-training :as train]
            [training-checks :as checks]
            [raster.gpu.ocl-runtime :as ocl]
            [raster.gpu.runtime-root :as root]))

(defn- retired? []
  (and (empty? @ocl/kernel-registry)
       (zero? (root/lease-count @#'ocl/state))))

(deftest resident-sgd
  (prn (:device (ocl/execution-device-info)))
  (doseq [[m k n steps] [[64 96 32 5] [32 40 8 4] [9 13 7 5] [17 19 3 9]]]
    (checks/check-steps train/train! :opencl m k n steps)
    (is (retired?))))

(deftest resident-transfers
  (let [calls (atom {})
        count-call (fn [k f] (fn [& args] (swap! calls update k (fnil inc 0)) (apply f args)))
        inputs {:x (byte-array 512) :target (float-array 256) :current (float-array 1024)}]
    (with-redefs [ocl/array->buffer! (count-call :upload ocl/array->buffer!)
                  ocl/buffer->array (count-call :download ocl/buffer->array)
                  ocl/record-graph! (count-call :record ocl/record-graph!)
                  ocl/submit-graph! (count-call :submit ocl/submit-graph!)
                  ocl/await-event! (count-call :await ocl/await-event!)]
      (is (empty? (train/train! 32 32 8 (float 0.01) inputs 31 #{}))))
    (is (= {:upload 3 :record 2 :submit 31 :await 31} @calls))
    (is (retired?))))

(deftest failure-cleanup
  (let [inputs {:x (byte-array 512) :target (float-array 256) :current (float-array 1024)}
        run #(train/train! 32 32 8 (float 0.01) inputs 2 #{})
        bind ocl/bind-kernel-call
        submit ocl/submit-graph!
        calls (atom 0)]
    (with-redefs [ocl/bind-kernel-call (fn [call]
                                        (when (= 8 (swap! calls inc))
                                          (throw (ex-info "injected bind" {})))
                                        (bind call {}))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"injected bind" (run))))
    (is (retired?))
    (reset! calls 0)
    (with-redefs [ocl/submit-graph! (fn [graph] (swap! calls inc) (submit graph))
                  ocl/await-event! (fn [_] (throw (ex-info "injected wait" {})))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Completion unknown" (run))))
    (is (= 1 @calls))
    (is (retired?))
    (is (empty? (run)))
    (is (retired?))))

(try
  (let [{:keys [fail error]} (run-tests 'opencl-training-cases)]
    (when (pos? (+ fail error)) (System/exit 1)))
  (finally (shutdown-agents)))
