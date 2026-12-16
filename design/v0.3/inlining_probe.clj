(ns inlining-probe
  "Characterize inherited passes independently of the checked B2 experiment."
  (:require [raster.core :as r]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.backend.jvm.bytecode :as bc]
            [raster.ad.reverse :as reverse]))

(r/deftm rounded [x :- Double] :- Float (let [copy x] copy))
(r/deftm widened [x :- Double] :- Double (let [y (rounded x)] (double y)))
(r/deftm nested [x :- Double] :- Double (double (rounded x)))

(defn compile-body [param body]
  (let [spec {:name 'run :params [(vary-meta param assoc :tag 'double)]
              :return-tag 'double :walked-body [body] :source-ns *ns*}
        owner (bc/compile-specialized-class! "raster.compiled.InlineProbe" [spec])
        method (get-in owner [:methods 'run])]
    (fn [x] (.invoke ^java.lang.reflect.Method method nil (object-array [x])))))

(defn compare-paths [v]
  (let [inputs [16777217.0 -0.0 Double/MAX_VALUE Double/NaN]
        expected (mapv #(double (unchecked-float %)) inputs)
        direct (mapv v inputs)
        form (first (r/ensure-walked-body! v))
        param (first (::r/deftm-params (meta (r/resolve-deftm-var v))))
        paths [[:original form] [:pre-ad (inline/lower-to-ad-primitives form)]
               [:backend (inline/expand-for-backends form)]]
        grad (reverse/value+grad v)]
    (assert (java.util.Objects/equals expected direct))
    (prn :caller (symbol v) :direct direct)
    (doseq [[stage body] paths]
      (let [values (mapv (compile-body param body) inputs)]
        (prn stage :matches (java.util.Objects/equals expected values) :values values :body body)))
    (prn :reverse (mapv grad inputs))))

(try
  (doseq [v [#'widened #'nested]] (compare-paths v))
  (finally (shutdown-agents)))
