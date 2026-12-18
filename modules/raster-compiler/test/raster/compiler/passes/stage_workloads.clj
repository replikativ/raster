(ns raster.compiler.passes.stage-workloads
  "The six C1 slice-1 workloads and par/sum. Five are raster.par methods;
  two are defined here. Each entry builds its arguments for a length n as vectors."
  (:require [raster.core :as r :refer [broadcast reduce!]]
            [raster.numeric :as n]
            [raster.par :as par]))

(r/deftm chain [xs :- (Array double) ys :- (Array double)] :- Double
  (let [zs (broadcast [xs ys] (n/+ xs ys))]
    (reduce! [a 0.0] [zs] (n/+ a (n/* zs zs)))))

(r/deftm two-maps [xs :- (Array double) ys :- (Array double)] :- (Array double)
  (let [zs (broadcast [xs ys] (n/+ xs ys))]
    (broadcast [zs xs] (n/* zs xs))))

(defn values
  "Non-symmetric doubles that are not exactly representable sums."
  [n k]
  (mapv #(- (* 0.37 (+ % k)) 1.1) (range n)))

(def workloads
  [{:var #'par/dot-product :args (fn [n] [(values n 0) (values n 1)])}
   {:var #'par/norm :args (fn [n] [(values n 0)])}
   {:var #'par/sum :args (fn [n] [(values n 0)])}
   {:var #'par/axpy :args (fn [n] [0.3 (values n 0) (values n 1)])}
   {:var #'par/cumsum :args (fn [n] [(values n 0)])}
   {:var #'chain :args (fn [n] [(values n 0) (values n 1)])}
   {:var #'two-maps :args (fn [n] [(values n 0) (values n 1)])}])
