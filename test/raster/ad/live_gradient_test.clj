(ns raster.ad.live-gradient-test
  "A gradient in a compiled method follows the function it differentiates."
  (:require [clojure.test :refer [deftest is]]
            [raster.ad.reverse :as rev]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]))

(def ^:private square '(raster.core/deftm subject [x :- Double] :- Double (raster.numeric/* x x)))
(def ^:private line '(raster.core/deftm subject [x :- Double] :- Double (raster.numeric/* 5.0 x)))

(defn- define! [form]
  (binding [*ns* (the-ns 'raster.ad.live-gradient-test)] (eval form)))

(define! square)

(deftm slope [x :- Double] :- Double
  (let [result ((rev/value+grad (var subject)) x)]
    (double (nth result 1))))

(deftest a-compiled-gradient-follows-its-function
  (try
    (is (= 6.0 (slope 3.0)))
    (define! line)
    (is (= 5.0 (slope 3.0)))
    (finally (define! square)))
  (is (= 6.0 (slope 3.0))))
