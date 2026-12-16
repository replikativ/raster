(ns raster.compiler.core.frontend
  "Shared entry to the typed source walker for lazy JIT and AOT."
  (:require [raster.compiler.core.inference :as inf]
            [raster.compiler.core.source-region :as region]
            [raster.compiler.core.walker :as walker]))

(defn walk-source
  "Use resolved regions to prove that the binding-tag query has no consumers.
  Keep original nesting and metadata for lowering. Always perform the required
  source walk, even when the optional checker query is empty."
  [body params annotations {:keys [label source-ns type-env element-dtype diagnostics?]}]
  (let [source-ns (or source-ns *ns*)
        plan (when (and annotations (not diagnostics?) (not inf/*tc-warn-on-error?*))
               (region/prepare params body source-ns))
        tags (when (and annotations (not (region/current? plan)))
               (inf/safe-tc-binding-tags label params annotations body source-ns))
        opts (cond-> {:type-env type-env :source-ns source-ns}
               (seq tags) (assoc :tc-binding-tags tags)
               (#{:float :double} element-dtype) (assoc :element-dtype element-dtype))]
    (mapv #(walker/walk-body % opts) body)))
