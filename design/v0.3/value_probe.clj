(ns value-probe
  "Compare identical Raster structured-value code on stock and preview JDKs."
  (:require [raster.core :refer [defvalue]]))

(defvalue Pair [x :- Double y :- Double])
(def size 65536)
(defn fill [^objects a]
  (dotimes [i (alength a)]
    (aset a i (->Pair (double i) (- (double i)))))
  a)
(defn scan [^objects a]
  (loop [i 0 s 0.0]
    (if (< i (alength a))
      (let [^Pair p (aget a i)]
        (recur (inc i) (+ s (- (.-x p) (.-y p)))))
      s)))
(defn ephemeral [^long n]
  (loop [i 0 s 0.0]
    (if (< i n)
      (let [^Pair p (->Pair (double i) (- (double i)))]
        (recur (inc i) (+ s (- (.-x p) (.-y p)))))
      s)))
(def allocation-bean (java.lang.management.ManagementFactory/getThreadMXBean))
(defn allocated [] (.getCurrentThreadAllocatedBytes ^com.sun.management.ThreadMXBean allocation-bean))
(defn batch [f]
  (let [before (allocated) start (System/nanoTime)]
    (dotimes [_ 20] (assert (== (* size (dec size)) (double (f)))))
    (let [elapsed (- (System/nanoTime) start) bytes (- (allocated) before)]
      [(/ elapsed (* 20.0 size)) (/ bytes (* 20.0 size))])))
(let [a (make-array Pair size)
      _ (fill a)
      probes [[:temporary #(ephemeral size)] [:scan #(scan a)] [:fill-scan #(scan (fill a))]]]
  (prn :runtime (str (Runtime/version)) :flags (str (.accessFlags Pair)))
  (dotimes [_ 5] (doseq [[_ f] probes] (batch f)))
  (dotimes [_ 7] (doseq [[label f] probes] (prn label (batch f)))))
(shutdown-agents)
