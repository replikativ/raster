(ns checked-bench
  "Differential checks and diagnostic timings for two ordinary library methods."
  (:require [raster.sci.special :as sci]
            [raster.compiler.core.types :as types]))

(load-file "design/v0.3/checked_frontend.clj")
(require '[checked-frontend :as b])

(defn batch [f xs n]
  (let [start (System/nanoTime)
        sum (loop [i 0 acc 0.0]
              (if (< i n)
                (recur (inc i) (+ acc (double (f (nth xs (mod i (count xs)))))))
                acc))]
    [sum (/ (double (- (System/nanoTime) start)) n)]))

(doseq [[v xs] [[#'sci/erfc [-2.0 -0.0 0.1 0.5 2.0]]
                [#'sci/logit [0.01 0.1 0.5 0.9 0.99]]]]
  (let [method (ns-resolve (:ns (meta v)) (types/mangle (:name (meta v)) '[double]))
        p (b/prepare method)]
    (if (:declined p)
      (prn :decline (symbol v) p)
      (let [paths [[:ordinary @v] [:reference (:reference p)] [:jvm (:jvm p)]]]
        (doseq [x xs]
          (let [expected (v x)]
            (doseq [[label f] paths]
              (assert (java.util.Objects/equals expected (f x)) (str label " " x)))))
        (doseq [[_ f] paths] (batch f xs 1000))
        (let [rows (mapv (fn [i]
                           (into {} (for [[label f] (take 3 (drop i (cycle paths)))]
                                      [label (batch f xs 5000)])))
                         (range 5))]
          (doseq [row rows] (assert (apply = (map first (vals row)))))
          (prn :median-ns (symbol v)
               (into {} (for [[label _] paths]
                          [label (nth (sort (map #(second (label %)) rows)) 2)]))))))))
(shutdown-agents)
