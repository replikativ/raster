(ns dispatch-cost
  "Run in a fresh process. Loading symbolic methods changes the live table."
  (:require [raster.numeric :as n]
            [raster.compiler.core.applicability :as app]))

(defn trial [f]
  (let [a (long 3) b (long 7) iterations 20000
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        b0 (.getCurrentThreadAllocatedBytes bean)
        t0 (System/nanoTime)]
    (dotimes [_ iterations]
      (when-not (= 21 (f a b)) (throw (ex-info "Wrong product" {}))))
    {:ns-per-call (quot (- (System/nanoTime) t0) iterations)
     :bytes-per-call (quot (- (.getCurrentThreadAllocatedBytes bean) b0) iterations)}))

(defn measure []
  (let [ms (get @(:raster.core/dispatch-table (meta #'n/*)) 2)]
    (prn :entries (count ms) :logical (boolean (app/logical? ms)))
    (dotimes [_ 4] (prn (trial n/*)))))

(n/* 3 7)
(measure)
(require 'raster.sym.core)
(measure)
(shutdown-agents)
