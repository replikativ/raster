(ns effect-cost
  "Count tools.analyzer JVM namespace snapshots for repeated effect queries.
   Run in an isolated JVM. The wrapper delegates every call unchanged."
  (:require [raster.compiler.passes.scalar.effects :as effects]
            [clojure.tools.analyzer.jvm :as analyzer]))

(defn measure [forms]
  (let [^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        tid (.threadId (Thread/currentThread))
        snapshots (atom 0) ns-time (atom 0) build analyzer/build-ns-map
        bytes (.getThreadAllocatedBytes bean tid)
        start (System/nanoTime)
        results (with-redefs [analyzer/build-ns-map
                              (fn []
                                (let [t (System/nanoTime) result (build)]
                                  (swap! ns-time + (- (System/nanoTime) t))
                                  (swap! snapshots inc)
                                  result))]
                  (mapv effects/descriptor forms))]
    (prn {:queries (count forms) :snapshots @snapshots
          :bytes-per-query (quot (- (.getThreadAllocatedBytes bean tid) bytes) (count forms))
          :snapshot-ms (/ @ns-time 1e6) :total-ms (/ (- (System/nanoTime) start) 1e6)
          :effects (frequencies (map :effect results))})
    results))

(defn chain [n]
  (mapv (fn [i]
          (list 'clojure.core/+ (list 'clojure.core/* (symbol (str "x" i)) (+ 1.0 (/ i 1e4)))
                (list 'clojure.core/* (symbol (str "y" i)) -0.25)))
        (range n)))

(try
  (let [pipeline? (some #{"--pipeline"} *command-line-args*)]
    (when pipeline? (require 'raster.compiler.pipeline))
    (effects/descriptor '(clojure.core/+ x y))
    (prn :loaded-namespaces (count (all-ns))
         :beichte (str (clojure.java.io/resource "beichte/analyze.clj")))
    (doseq [i (range (if pipeline? 4 1))]
      ;; Distinct local names keep each first pass cold in the descriptor cache.
      (let [forms (subvec (chain (* (inc i) 100)) (* i 100))]
        (assert (= (measure forms) (measure forms))))))
  (finally (shutdown-agents)))
