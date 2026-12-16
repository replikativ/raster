(ns float-probe
  "Run with bin/core-with-checker ../../design/v0.3/float_probe.clj."
  (:import [java.lang.management ManagementFactory]
           [com.sun.management ThreadMXBean]))
(load-file "test/raster/compiler/backend/jvm/float_test.clj")
(require '[raster.compiler.backend.jvm.float-test :as f])

(defn batch [run args n]
  (let [^ThreadMXBean bean (ManagementFactory/getThreadMXBean)
        tid (.threadId (Thread/currentThread))
        start (.getThreadAllocatedBytes bean tid)
        result (loop [i 0 sum 0.0]
                 (if (< i n)
                   (recur (inc i) (+ sum (double (run args))))
                   sum))
        end (.getThreadAllocatedBytes bean tid)]
    (when (neg? start) (throw (ex-info "Allocation accounting unavailable" {})))
    {:bytes-per-call (/ (double (- end start)) n) :sum result}))

(doseq [v [#'f/affine #'f/reduce-sum #'f/dot #'f/mixed]]
  (let [{:keys [typed-calls run]} (f/inspect v)]
    (prn (symbol v) typed-calls)
    (when (#{#'f/reduce-sum #'f/dot} v)
      (doseq [size [0 64 4096 64]]
        (let [xs (float-array size 0.5)
              args (if (= v #'f/dot) [xs xs (float 0)] [xs (float 0)])
              expected (* size (if (= v #'f/dot) 0.25 0.5))
              n 1000]
          (batch run args 3000)
          (let [samples (mapv (fn [_] (batch run args n)) (range 3))]
            (assert (every? #(== (* n expected) (:sum %)) samples))
            (prn size (mapv :bytes-per-call samples))))))))
(shutdown-agents)
