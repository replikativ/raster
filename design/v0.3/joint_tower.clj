(ns joint-tower
  "Interpret a primal or derived array program over Raster's existing
  Dual or Taylor coefficients. The direction can include seed ports."
  (:require [joint :as j] [checked-ad :as ad] [raster.numeric :as num]
            [raster.ad.forward :as dual] [raster.ad.jet :as jet]))

(defn directional [graph args directions mode]
  (let [widths (mapv count args)
        _ (ad/admit! (and (= widths (mapv count directions))
                          (every? double? (mapcat identity (concat args directions)))) :direction)
        [lift read orders]
        (case mode
          :dual [dual/dual (fn [x i] (if (zero? i) (num/real-value x) (num/derivative-value x))) 2]
          :jet2 [(fn [x dx] (jet/jet-from-coeffs (double-array [x dx 0.0])))
                 jet/taylor-derivative 3])
        zero (lift 0.0 0.0)
        fields (mapv #(mapv lift %1 %2) args directions)
        results (j/interpret graph fields {:plus num/+ :times num/* :zero zero
                                           :element? #(= (class zero) (class %))})]
    (mapv (fn [i] (mapv (fn [v] (mapv #(read % i) v)) results)) (range orders))))
