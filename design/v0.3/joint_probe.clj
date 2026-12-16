(ns joint-probe
  (:require [joint-examples :as ex] [joint-runner :as runner] [joint-plan :as jp]
            [raster.gpu.ocl-runtime :as ocl]))

(defn median-us [call]
  (dotimes [_ 6] (call))
  (let [sample (fn [] (let [start (System/nanoTime)]
                        (call)
                        (/ (- (System/nanoTime) start) 1000.0)))]
    (nth (sort (repeatedly 21 sample)) 10)))

(defn- device-time [{:keys [data out steps n plan]}]
  (runner/with-kernel
   plan
   (fn [name]
     (let [x (ocl/buffer-of-array data)]
       (try
         (let [y (ocl/make-buffer (alength ^doubles out) :double)]
           (try
             (let [us (median-us #(ocl/invoke-registered-kernel name [x] y [steps] n))]
               (assert (java.util.Arrays/equals ^doubles out ^doubles (ocl/buffer->array y)))
               us)
             (finally (ocl/free-buffer! y))))
         (finally (ocl/free-buffer! x)))))))

(defn measure []
  (doseq [[m k n steps] [[31 7 512 12] [608 4 128 5]]
          :let [{:keys [graph] :as spec} (ex/optimizer m k)
                a (mapv #(Math/sin (double %)) (range (* m k)))
                y (mapv #(Math/cos (double %)) (range m))
                lanes (mapv (fn [i] [a (vec (repeat k (/ (double i) n))) y [1.0] [(/ -0.05 m)]])
                            (range n))
                expected (atom nil)]
          [mode opts] [[:material {:fuse? false :reuse? false}]
                       [:fused {:reuse? false}] [:reused {}] [:factored {:factored? true}]]
          :let [plan (jp/plan graph (merge spec opts))]
          :when (try (jp/source plan :c) true
                     (catch clojure.lang.ExceptionInfo e
                       (if (= :budget (:declined (ex-data e)))
                         (do (prn {:shape [m k] :mode mode :declined :budget}) false)
                         (throw e))))]
    (let [batch (runner/batch plan lanes steps)
          call (runner/native-call batch)
          us (median-us call)]
      (when-not @expected (reset! expected (:out batch)))
      (assert (java.util.Arrays/equals ^doubles @expected ^doubles (:out batch)))
      (prn {:shape [m k] :steps steps :lanes n :mode mode :scratch (:scratch plan)
            :cpu-us us :opencl-us (device-time batch)}))))
