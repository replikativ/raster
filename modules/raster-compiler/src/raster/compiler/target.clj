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
