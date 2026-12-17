(ns joint-probe
  (:require [joint :as j] [joint-passes :as passes]
            [joint-examples :as ex] [joint-runner :as runner] [joint-plan :as jp]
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
   (fn [launch]
     (let [x (ocl/buffer-of-array data)]
       (try
         (let [y (ocl/make-buffer (alength ^doubles out) :double)]
           (try
             (let [us (median-us #(launch [x] y steps n))]
               (when-not (java.util.Arrays/equals ^doubles out ^doubles (ocl/buffer->array y))
                 (throw (ex-info "OpenCL disagrees with native execution" {:reason :device})))
               us)
             (finally (ocl/free-buffer! y))))
         (finally (ocl/free-buffer! x)))))))

(def alternatives
  [[:material {:fuse? false :reuse? false}] [:fused {:reuse? false}]
   [:reused {}] [:recompute {:rematerialize? true}]
   [:factored {:factored? true}] [:groups {:parallel? true}]])

(defn candidates
  "No driver calls. Declines stay visible alongside accepted proposals."
  [graph options]
  (mapv (fn [[mode opts]]
          (let [{:keys [plan] :as result} (passes/inspect graph (merge options opts))]
            (assoc
             (if-not plan result
               (try (jp/source plan :c) result
                    (catch clojure.lang.ExceptionInfo e
                      (if (= :budget (:declined (ex-data e)))
                        (assoc (dissoc result :plan) :failure {:pass :emit :declined :budget})
                        (throw e)))))
             :mode mode)))
        alternatives))

(defn- reference [plan args steps]
  (let [{:keys [feedback inputs outs]} plan]
    (loop [i 1 args args]
      (let [result (j/run plan args)]
        (if (= i steps) result
            (let [update-ports (zipmap outs result)]
              (recur (inc i) (mapv (fn [id x] (if-let [out (feedback id)] (update-ports out) x))
                                   inputs args))))))))

(defn- bits [vv] (mapv (fn [v] (mapv (fn [x] (Double/doubleToLongBits x)) v)) vv))

(defn explore!
  "Check each candidate on the actual batch and return measured plans.
  Never install a winner. A disagreement fails the experiment."
  [graph options lanes steps]
  (let [cases (candidates graph options)
        baseline (some :plan cases)
        expected (when baseline
                   (mapv #(bits (reference baseline % steps)) lanes))]
    (mapv
     (fn [{:keys [plan mode] :as result}]
       (if-not plan result
         (let [batch (runner/batch plan lanes steps)
               call (runner/native-call batch)
               cpu (median-us call)
               actual (mapv bits (runner/unpack batch))]
           (when-not (= expected actual)
             (throw (ex-info "Schedule disagrees with interpreter" {:mode mode})))
           (assoc result :cpu-us cpu :opencl-us (device-time batch)))))
     cases)))

(defn rank [results metric]
  (sort-by metric (filter metric results)))

(defn measure []
  (doseq [[m k n steps] [[31 7 512 12] [608 4 128 5] [512 64 4 1]]
          :let [contraction? (= 1 steps)
                {:keys [graph] :as spec}
                (if contraction?
                  {:graph (j/program [(* m k) k] (fn [e [a x]] [(j/matvec e m k a x)]))}
                  (ex/optimizer m k))
                a (mapv #(Math/sin (double %)) (range (* m k)))
                y (mapv #(Math/cos (double %)) (range m))
                lanes (mapv (fn [i] (cond-> [a (vec (repeat k (/ (double i) n)))]
                                      (not contraction?) (into [y [1.0] [(/ -0.05 m)]])))
                            (range n))]
          {:keys [mode plan failure cpu-us opencl-us]} (explore! graph spec lanes steps)]
    (prn (merge {:shape [m k] :lanes n :steps steps :mode mode}
                (or failure {:scratch (:scratch plan) :items (:work-items plan)
                             :cpu-us cpu-us :opencl-us opencl-us})))))
