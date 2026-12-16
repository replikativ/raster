(ns raster.phase-a-timing
  "Shared-host admission for baseline recording. No Raster dependencies.")

(defn idle! []
  (let [load (.getSystemLoadAverage (java.lang.management.ManagementFactory/getOperatingSystemMXBean))
        limit (/ (.availableProcessors (Runtime/getRuntime)) 4.0)]
    (when-not (<= 0 load limit)
      (throw (ex-info "Machine busy or load unavailable"
                      {:reason :machine-load :load load :limit limit})))
    load))

(defn measure [f warm samples]
  (idle!)
  (dotimes [_ warm] (f))
  (let [bean (java.lang.management.ManagementFactory/getThreadMXBean)
        times (long-array samples)
        before (.getCurrentThreadAllocatedBytes bean)]
    (dotimes [i samples]
      (let [start (System/nanoTime)]
        (f)
        (aset times i (- (System/nanoTime) start))))
    (let [bytes (- (.getCurrentThreadAllocatedBytes bean) before)]
      (java.util.Arrays/sort times)
      {:warmup warm :samples samples :median-us (/ (aget times (quot samples 2)) 1e3)
       :caller-bytes (/ (double bytes) samples) :load (idle!)})))
