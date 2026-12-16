(ns math-coverage
  "Check all retained scalar library bodies in fresh JVMs before and after changes."
  (:require [raster.core :as r]
            [raster.math]
            [raster.numeric]
            [raster.compiler.core.inference :as inf]))

(doseq [namespace '[raster.math raster.numeric]
        v (sort-by str (vals (ns-interns namespace)))
        :let [m (meta v)]
        :when (and (::r/deftm m) (seq (::r/deftm-source-body m))
                   (some some? (::r/deftm-annotations m)))]
  (let [r (inf/check-method-form (:name m) (::r/deftm-params m)
                                 (::r/deftm-annotations m) (::r/deftm-source-body m) (:ns m))
        body (get-in r [:checked-ast :methods 0 :body])
        clean (and body (nil? (:ex r)) (empty? (:type-errors r))
                   (some? (get-in r [:ret :t]))
                   (not= "TCError" (some-> r :ret :t class .getSimpleName)))]
    (prn :method (symbol v) (if clean :checked :declined)
         (when clean (inf/checked-node-tag body)) (::r/return-tag m))))
(shutdown-agents)
