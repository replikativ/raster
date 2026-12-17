(ns joint-schedule
  "Inspect alternatives from one checked program without loading a device.
  Target constraints never authorize a change of arithmetic."
  (:require [raster.compiler.passes.workgroup :as tree]
            [raster.runtime.hardware-catalogue :as catalogue]
            [joint-passes :as passes] [joint-soac :as bridge]))

(defn cooperative [program policy device n budget]
  (let [warp (:warp-size (catalogue/find-gpu-spec (:name device)))]
    (assoc (tree/candidates program policy (update device :preferred-width #(or % warp)) n budget)
           :device (:name device) :catalogue-warp warp)))

(defn inspect
  "The program is already differentiated if required. Private arrays are
  per lane, local memory is per workgroup and workspace is per batch."
  ([program] (inspect program {}))
  ([program {:keys [policy device batch-size array-budget-bytes workspace-bytes]
             :or {policy :ordered batch-size 1 array-budget-bytes passes/array-limit
                  workspace-bytes 0}}]
   (when-not (nat-int? array-budget-bytes)
     (throw (ex-info "Invalid private array limit" {:declined :array-budget})))
   (let [trees (cooperative program policy device batch-size workspace-bytes)
         ordered (try
                   (bridge/inspect-storage program (min array-budget-bytes passes/array-limit))
                   (catch clojure.lang.ExceptionInfo e
                     (if (:declined (ex-data e)) {:failure (ex-data e)} (throw e))))]
     {:ordered ordered :cooperative trees})))
