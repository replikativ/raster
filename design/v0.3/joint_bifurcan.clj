(ns joint-bifurcan
  "Optional graph-index comparison. The dependency is isolated to this probe."
  (:require [raster.compiler.dataflow :as flow])
  (:import [io.lacuna.bifurcan DirectedGraph IGraph]))

(defn- index [nodes live]
  ;; In a graph with one edge per pair, the payload must retain all ports.
  ;; Normalize int and long IDs before crossing into Java equality.
  (let [^IGraph g (.linear (DirectedGraph.))]
    (doseq [i live] (.add g (Long/valueOf (long i))))
    (reduce-kv (fn [_ i [_ xs]]
                 (when (live i)
                   (reduce-kv (fn [_ port src]
                                (let [x (Long/valueOf (long src)) y (Long/valueOf (long i))]
                                  (.link g x y (conj (.edge g x y []) port))))
                              nil xs)))
               nil nodes)
    (.forked g)))

(defn- ports [^IGraph g id]
  (let [x (Long/valueOf (long id))]
    (vec (for [y (sort (seq (.out g x))) k (.edge g x y)] [y k]))))

(defn- median [build]
  (dotimes [_ 20] (build))
  (nth (sort (repeatedly 51 (fn [] (let [start (System/nanoTime)]
                                    (build)
                                    (/ (- (System/nanoTime) start) 1e3))))) 25))

(defn measure []
  (doseq [n [32 256 2048]]
    (let [nodes (into [[:input [] 1]]
                      (map (fn [i] [:multiply [(dec i) (if (odd? i) (dec i) 0)] nil]))
                      (range 1 n))
          live (set (range n))
          dense #(flow/occurrences (mapv second nodes) live)
          graph #(index nodes live)
          ^IGraph g (graph)]
      (assert (= (dense) (mapv #(ports g %) (range n))))
      (assert (= [[1 0] [1 1]] (take 2 (ports g 0))))
      (assert (= 2 (count (seq (.in g (Long/valueOf (long 2)))))))
      (prn {:nodes n :vector-us (median dense) :graph-us (median graph)}))))
