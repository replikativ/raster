(ns contraction-cost
  "CPU contraction probe. Measure execution after compiling and warming the call."
  (:require [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.pipeline :as pipeline]
            [raster.dl.nn :as nn]
            [raster.sym.core]
            [clojure.string :as str]))

(defn measure [run]
  (let [iterations 25
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        bytes (.getCurrentThreadAllocatedBytes bean)
        start (System/nanoTime)]
    (dotimes [_ iterations] (run))
    {:ns (quot (- (System/nanoTime) start) iterations)
     :bytes (quot (- (.getCurrentThreadAllocatedBytes bean) bytes) iterations)}))

(doseq [[dtype array] [[:double double-array] [:float float-array]]]
  (let [f (pipeline/compile-aot #'nn/linear :dtype dtype)
        x (array 32 1) w (array 128 2) b (array 16 3)
        run #(f x w b 4 8 16)
        expected (vec (repeat 64 19.0))]
    (dotimes [_ 10]
      (when-not (= expected (mapv double (run)))
        (throw (ex-info "Unexpected contraction result" {:dtype dtype}))))
    (let [trace (with-out-str (binding [dispatch/*trace-dispatch* true] (run)))]
      (prn dtype :additions (count (filter #(str/starts-with? % "DISPATCH + ")
                                           (str/split-lines trace)))
           :samples (mapv (fn [_] (measure run)) (range 5))))))
(shutdown-agents)
