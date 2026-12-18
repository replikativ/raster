(ns raster.compiler.ir.dialects
  "Parallel-program dialects (TypedSOAC, SegOp and structured control) and the
  pipeline's dialect registry. The scalar S-expression dialects are defined in
  raster.compiler.ir.scalar-dialects; this registry adds the program stages."
  (:require [raster.compiler.ir.parallel-program :as parallel-program]
            [raster.compiler.ir.scalar-dialects :as scalar]
            [raster.compiler.ir.segop :as segop]
            [raster.compiler.ir.soac-dialect :as soac-dialect]
            [raster.compiler.passes.parallel.structured-control-route :as structured-route]))

;; ================================================================
;; Parallel-program validators
;; ================================================================

(defn valid-segop-program?
  [value]
  (try
    (and (= :segop (:dialect value))
         (parallel-program/validate! value segop/segop-node?)
         true)
    (catch clojure.lang.ExceptionInfo _ false)))

(defn validate-segop-program
  [value]
  (try
    (parallel-program/validate! value segop/segop-node?)
    :ok
    (catch clojure.lang.ExceptionInfo e
      {:fail :segop-program :details (ex-data e) :message (.getMessage e)})))

(defn valid-scheduled-program?
  [value]
  (or (valid-segop-program? value)
      (structured-route/valid-scheduled-program? value)))

(defn validate-scheduled-program
  [value]
  (cond
    (valid-segop-program? value) :ok
    (structured-route/valid-scheduled-program? value) :ok
    :else {:fail :scheduled-parallel-program
           :segop (validate-segop-program value)
           :structured-control
           (try
             (structured-route/validate-scheduled-program! value)
             :ok
             (catch clojure.lang.ExceptionInfo exception
               {:details (ex-data exception) :message (.getMessage exception)}))}))

(defn valid-host-or-scheduled-program?
  [value]
  (or (scalar/valid-let*-ordered? value)
      (valid-scheduled-program? value)))

(defn validate-host-or-scheduled-program
  [value]
  (if (valid-scheduled-program? value)
    :ok
    (scalar/validate-let*-ordered value)))

(defn valid-typed-soac-program?
  [value]
  (try
    (and (= :typed-soac (:dialect value))
         (parallel-program/validate!
          value
          (fn [operation]
            (let [body (when (and (seq? operation) (= '= (first operation))
                                  (= 4 (count operation)))
                         (nth operation 3))]
              (and (seq? body)
                   (contains? #{'scalar 'map 'scatter 'effect-map 'stencil 'reduce
                                'segmented-reduce 'contract 'product-reduce 'segmented-fold-map 'scan}
                              (first body)))))
          (fn [_ algorithm]
            (= algorithm (soac-dialect/validate! algorithm))))
         (scalar/valid-let*-ordered? (:source value))
         true)
    (catch clojure.lang.ExceptionInfo _ false)))

(defn valid-source-or-typed-soac?
  [value]
  (or (scalar/valid-let*-ordered? value)
      (valid-typed-soac-program? value)
      (structured-route/valid-typed-program? value)))

(defn validate-source-or-typed-soac
  [value]
  (if (or (valid-typed-soac-program? value)
          (structured-route/valid-typed-program? value))
    :ok
    (scalar/validate-let*-ordered value)))

(def dialect-checkers
  "Map from dialect keyword to [valid? validate] function pairs.
  Used by run-passes to validate IR at pass boundaries."
  (merge
   scalar/checkers
   {:soac-fused       [valid-source-or-typed-soac? validate-source-or-typed-soac]
    :materialized     [valid-source-or-typed-soac? validate-source-or-typed-soac]
    :segop-lowered    [valid-scheduled-program? validate-scheduled-program]
    :compound-detected [valid-source-or-typed-soac? validate-source-or-typed-soac]
    ;; The ordinary JVM backend consumes the envelope and returns a host let*. Monolithic C/SIMD
    ;; deliberately preserves scheduled equations around that same host projection through its
    ;; source-only memory passes.
    :backend-applied  [valid-host-or-scheduled-program? validate-host-or-scheduled-program]
    :alength-resolved [valid-host-or-scheduled-program? validate-host-or-scheduled-program]
    :mem-merged       [valid-host-or-scheduled-program? validate-host-or-scheduled-program]}))
