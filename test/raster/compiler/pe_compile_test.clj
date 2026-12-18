(ns raster.compiler.pe-compile-test
  "Partial evaluation of a falsy branch value through the full compile-aot route.
   Unit cases for the pass live with it in modules/raster-compiler."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.pipeline :as pipeline]
            [raster.core :refer [deftm]]))

(deftm falsy-branch-numeric-consumer [value :- Long] :- Long
  (if (if (> value 0) true false) 7 9))

(deftest compiled-falsy-branch-consumer-test
  (let [compiled (pipeline/compile-aot #'falsy-branch-numeric-consumer)]
    (doseq [value [-1 0 1]]
      (is (= (falsy-branch-numeric-consumer value) (compiled value))))))
