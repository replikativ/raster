(ns tree-probe
  (:require [raster.params :as rp]))

(def form
  '(rp/defmodel difference
     [w :- (Params (HMap :mandatory {:k/w (Param (Array double))
                                     :q/w (Param (Array double))}))]
     :- Double
     (clojure.core/- (clojure.core/aget (:k/w w) 0) (clojure.core/aget (:q/w w) 0))))

(eval form)
(let [actual ((resolve 'difference) {:k/w (double-array [5.0])
                                     :q/w (double-array [2.0])})]
  (prn {:expected 3.0 :ordinary actual})
  (assert (= 3.0 actual)))
