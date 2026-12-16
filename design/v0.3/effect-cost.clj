(ns effect-cost
  "Count tools.analyzer JVM namespace snapshots for repeated effect queries.
   Run in an isolated JVM. The wrapper delegates every call unchanged."
  (:require [raster.compiler.passes.scalar.effects :as effects]
            [clojure.tools.analyzer.jvm :as analyzer]))

(defn measure [forms]
  (let [snapshots (atom 0) ns-time (atom 0) build analyzer/build-ns-map
        start (System/nanoTime)
        results (with-redefs [analyzer/build-ns-map
                              (fn []
                                (let [t (System/nanoTime) result (build)]
                                  (swap! ns-time + (- (System/nanoTime) t))
                                  (swap! snapshots inc)
                                  result))]
                  (mapv effects/descriptor forms))]
    (prn {:queries (count forms) :snapshots @snapshots
          :snapshot-ms (/ @ns-time 1e6) :total-ms (/ (- (System/nanoTime) start) 1e6)
          :effects (frequencies (map :effect results))})
    results))

(defn chain [n]
  (mapv (fn [i]
          (list 'clojure.core/+ (list 'clojure.core/* (symbol (str "x" i)) (+ 1.0 (/ i 1e4)))
                (list 'clojure.core/* (symbol (str "y" i)) -0.25)))
        (range n)))

(try
  (effects/descriptor '(clojure.core/+ x y))
  (let [forms (chain 100)]
    (prn :loaded-namespaces (count (all-ns)))
    (assert (= (measure forms) (measure forms))))
  (finally (shutdown-agents)))
