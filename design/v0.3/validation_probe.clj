;; Run in an isolated JVM. with-redefs changes process-wide Var roots.
(ns validation-probe
  (:require [raster.compiler.core.hardware :as hardware]
            [raster.compiler.fixtures.distributed-training :as training]
            [raster.compiler.ir.distributed-plan :as plan]
            [raster.compiler.ir.distributed-compute :as compute]
            [raster.compiler.ir.kernel-artifact :as artifact]
            [raster.compiler.ir.kernel-body :as body]
            [raster.compiler.ir.link-plan :as link]
            [raster.compiler.ir.soac-dialect :as soac]
            [raster.compiler.ir.static-validation :as validation]
            [raster.gpu.core :as gpu]))

(def checks {:access #'link/value-accesses :facts #'link/instance-access-facts
             :artifact #'artifact/validate-uncached! :body #'body/validate!
             :soac #'soac/validate!})

;; Experimental reuse for stable compiler inputs only. Each function
;; below has one argument except bindings, whose exact plan AND caller intent
;; must agree. Never install this wrapper in a user process.
(defn scoped [mode f]
  (let [bindings compute/bindings
        first-call (volatile! nil)
        same-bindings (fn [p opts]
                        (let [[old policy facts] @first-call]
                          (if (and old (identical? p old) (= opts policy))
                            facts
                            (let [result (bindings p opts)]
                              (vreset! first-call [p opts result])
                              result))))
        cached (fn [v] (let [original @v] (fn [x] (validation/validate original x))))
        replacements (cond-> {}
                       (#{:structural :both} mode)
                       (assoc #'body/validate! (cached #'body/validate!)
                              #'soac/validate! (cached #'soac/validate!))
                       (#{:bindings :both} mode)
                       (assoc #'compute/bindings same-bindings))]
    (if (= mode :ordinary) (f)
        (with-redefs-fn replacements #(validation/with-validation-scope f)))))

(defn measure [label mode f]
  (let [counts (atom {})
        seen (update-vals checks (fn [_] (java.util.IdentityHashMap.)))
        wrap (fn [[k v]]
               (let [original @v]
                 [v (fn [x & args]
                      (swap! counts update k (fnil inc 0))
                      (.put (get seen k) x true)
                      (apply original x args))]))
        result (with-redefs-fn (into {} (map wrap checks))
                 #(scoped mode f))]
    (prn label mode
         (into (sorted-map) (for [[k n] @counts] [k [n (.size (get seen k))]])))
    result))

(def device :ocl:analytic)
(defn forbidden [& _] (throw (ex-info "hardware requested" {})))

(with-redefs [hardware/descriptor-for (constantly {:device-id device :device-type :gpu :backend :ocl
                                                  :subgroup-dialect :opencl-portable :max-workgroup-size 256})
              gpu/make-session forbidden gpu/alloc! forbidden]
  (doseq [sizes [[1 3] [1 2 4]]]
    (let [p (training/training-plan device sizes)
          ordinary (measure [sizes :certify] :ordinary #(plan/certify p))]
      (doseq [mode [:existing :bindings :structural :both]]
        (assert (= ordinary (measure [sizes :certify] mode #(plan/certify p)))))
      (measure [sizes :verify] :ordinary #(plan/verify! ordinary))
      ;; Time uninstrumented certification only, with a fresh scope per call.
      (doseq [order [[:ordinary :both] [:both :ordinary] [:ordinary :both]] mode order]
        (let [start (System/nanoTime)
              checked (scoped mode #(plan/certify p))
              ms (/ (- (System/nanoTime) start) 1e6)]
          (assert (= ordinary checked))
          (prn sizes mode :ms ms))))))
