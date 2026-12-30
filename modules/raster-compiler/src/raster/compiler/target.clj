(ns raster.compiler.target
  "What a schedule may know of the machine it is made for, as data. No pass asks a machine: a caller gives the facts, so a program can be
  compiled for another one, and a test can give any.

    :vector-bytes      the length of a vector register
    :vector-registers  how many there are
    :fused?            whether a multiply and an add are one instruction
    :l1 :l2            the bytes of the caches of one core, for data

  A fact that is not known is not there, and what needs it is not done. The facts say what is worth trying. What is
  allowed follows from the program alone, and what is best is a matter of measurements."
  (:require [clojure.string :as str])
  (:import [java.io File]))

(defn- lines
  "The lines of a file that the kernel makes, or nil."
  [path]
  (try (with-open [r (java.io.BufferedReader. (java.io.FileReader. ^String path))] (vec (line-seq r)))
       (catch java.io.IOException _ nil)))

(defn- caches
  "{level bytes} of the caches for data, as Linux has them for the first core."
  []
  (into {} (for [^File dir (.listFiles (File. "/sys/devices/system/cpu/cpu0/cache"))
                 :let [fact (fn [name] (first (lines (str dir "/" name))))
                       [_ n unit] (some->> (fact "size") (re-matches #"(\d+)([KMG]?)"))]
                 :when (and n (#{"Data" "Unified"} (fact "type")))]
             [(parse-long (fact "level")) (* (parse-long n) ({"" 1 "K" 1024 "M" 1048576 "G" 1073741824} unit))])))

(defn- vectors
  "The vector registers that a C compiler uses for this machine. It takes those of 32 bytes also where there are longer ones, but then has 32 of them."
  []
  (let [flags (some #(when (str/starts-with? % "flags") (set (str/split % #"\s+"))) (lines "/proc/cpuinfo"))]
    (cond (= "aarch64" (System/getProperty "os.arch")) {:vector-bytes 16 :vector-registers 32 :fused? true}
          (nil? flags) nil
          (flags "avx512vl") {:vector-bytes 32 :vector-registers 32 :fused? (contains? flags "fma")}
          (flags "avx2") {:vector-bytes 32 :vector-registers 16 :fused? (contains? flags "fma")}
          (flags "sse2") {:vector-bytes 16 :vector-registers 16 :fused? false})))

(def ^:private facts (delay (let [{l1 1 l2 2} (caches)] (cond-> (or (vectors) {}) l1 (assoc :l1 l1) l2 (assoc :l2 l2)))))

(defn processor "The architecture and model for a measurement. Architecture alone does not identify a processor." []
  (let [model (some #(second (re-matches #"model name\s*:\s*(.*)" %)) (lines "/proc/cpuinfo"))]
    (when-not (str/blank? model)
      {:arch (System/getProperty "os.arch") :cpu model})))

(defn host "The facts of this machine, as far as it tells them." [] @facts)

(def ^:private rates [:memory-bandwidth-gb-s :peak-flops-sp :peak-flops-dp :launch-ns])

(defn- finite-positive? [x]
  (and (number? x) (Double/isFinite (double x)) (pos? (double x))))

(defn device-profile
  "Construct a portable device description from data supplied by the caller.
  Only the driver supplies limits and identity. The catalogue (one matching
  entry from raster.runtime.hardware-catalogue) supplies estimates, and
  measurements override rates only. Each retained key has an origin.
  Neither native handles nor transient free memory belong in the profile."
  [dialect driver catalogue measured]
  (let [limits (select-keys driver [:max-workgroup-size :max-block-dimensions :max-grid-dimensions :shared-local-memory])
        identity (select-keys driver [:name :driver-api-version :compute-capability :total-memory-bytes])
        estimates (fn [m] (into {} (filter (comp finite-positive? val)) (select-keys m rates)))
        hints (fn [m] (merge (into {} (filter (comp pos-int? val)) (select-keys m [:warp-size :multiprocessor-count]))
                             (estimates m)))
        catalogued (hints (assoc catalogue :multiprocessor-count (or (:multiprocessor-count catalogue) (:sm-count catalogue))))
        probed (merge identity (hints driver))
        calibrated (estimates measured)
        origins (fn [m source] (zipmap (keys m) (repeat source)))]
    {:dialect dialect :limits limits :facts (merge catalogued probed calibrated)
     :origins (merge (origins catalogued :catalogue) (origins (merge probed limits) :driver) (origins calibrated :measured))}))

(defn candidate-widths
  "Widths to try for a one-dimensional map. Keep the baseline first when it
  fits. Suggest whole warps only within a known limit. Kernel-specific
  admission still applies after compilation."
  [{:keys [limits facts]} baseline-width]
  (let [caps (keep identity [(:max-workgroup-size limits) (first (:max-block-dimensions limits))])
        cap (when (seq caps) (apply min caps))
        warp (:warp-size facts)]
    (into [] (comp (filter #(and (pos-int? %) (or (nil? cap) (<= % cap)))) (distinct))
          (cons baseline-width (when (and cap warp) (map #(*' warp %) [1 2 4 8 16 32]))))))

(defn estimate-ns
  "A roofline estimate for ranking schedules. Memory traffic (decimal GB/s,
  i.e. bytes/ns) overlaps arithmetic. Sum the two precisions' compute times
  and add the launch overhead outside the overlap. Omitted work is zero.
  Return nil for invalid counts or a missing rate needed for nonzero work."
  [{:keys [facts]} {:keys [bytes flops-sp flops-dp launches]
                    :or {bytes 0 flops-sp 0 flops-dp 0 launches 0}}]
  (let [time (fn [n rate scale]
               (let [x (get facts rate)]
                 (cond (zero? n) 0.0
                       (finite-positive? x) (* scale (/ (double n) (double x))))))
        latency (:launch-ns facts)]
    (when (every? #(and (number? %) (<= 0 %) (Double/isFinite (double %))) [bytes flops-sp flops-dp launches])
      (let [memory (time bytes :memory-bandwidth-gb-s 1.0)
            single (time flops-sp :peak-flops-sp 1e9)
            double-time (time flops-dp :peak-flops-dp 1e9)]
        (when (and memory single double-time (or (zero? launches) (finite-positive? latency)))
          (let [ns (+ (max memory (+ single double-time)) (if (zero? launches) 0.0 (* (double latency) (double launches))))]
            (when (Double/isFinite ns) ns)))))))
