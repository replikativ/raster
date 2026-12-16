(ns raster.ad.math-test
  (:require [clojure.test :refer [deftest is]]
            [raster.ad.reverse :as reverse]
            [raster.core :as core]
            [raster.math :as math]))

(core/deftm sqrt-cube [x :- Double] :- Double
  (math/pow (math/sqrt x) 3.0))

(deftest sqrt-pow-differentiate-test
  (let [[v dx] ((reverse/value+grad #'sqrt-cube) 4.0)]
    (is (< (abs (- 8.0 v)) 1e-12))
    (is (< (abs (- 3.0 dx)) 1e-12))))
