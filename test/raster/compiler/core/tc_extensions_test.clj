(ns raster.compiler.core.tc-extensions-test
  (:require [clojure.test :refer [are deftest]]
            [raster.ad.jet]
            [raster.compiler.core.typed-program :as typed]
            [raster.ga.core]))

(deftest annotations-take-as-many-arguments-as-the-functions
  (are [form] (= [] (:failures (typed/check-program {:params '[a b c] :annotations '[Object Object Object]
                                                     :tags '[Object Object Object] :body [form]
                                                     :ns (the-ns 'raster.ga.core)})))
    '(raster.ad.jet/jet-const a b)
    '(raster.ad.jet/->Jet a b)
    '(raster.ga.core/get-compiled-filtered a b c)
    '(raster.ga.core/get-compiled-involution a b)
    '(raster.ga.core/get-compiled-grade-select a b)))
