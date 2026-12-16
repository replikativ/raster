(ns raster.inspection
  "Check that inspecting an ODE constructor and compiling a caller preserve class identity.
   Run in a fresh JVM. With -Xlog:class+load=info count the DP5 loads too."
  (:require [raster.dp5-fixture :as dp]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.compiler.pipeline :as pipe]
            [raster.ode.core :as ode]))

(defn -main []
  (let [original (class (ode/->DP5 1e-8 1e-6))
        observe (fn [stage]
                  (prn {:stage stage
                        :same-factory (identical? original (class (ode/->DP5 1e-8 1e-6)))
                        :same-resolved (identical? original (resolve 'raster.ode.core.DP5))}))]
    (observe :start)
    (prn (effects/descriptor '(raster.ode.core/->DP5 0.1 0.2)))
    (observe :after-inspection)
    (pipe/compile-aot #'dp/solve-dp5-aot :simd? false)
    (observe :after-compile)
    (prn :lazy-result (vec (dp/solve-dp5-deftm dp/lorenz-ftm dp/u0 0.0 1.0 0.01 1e-8 1e-6)))
    (when-not (and (identical? original (class (ode/->DP5 1e-8 1e-6)))
                   (identical? original (resolve 'raster.ode.core.DP5)))
      (throw (ex-info "Compilation changed DP5 class identity" {})))))
