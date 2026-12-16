(ns raster.compiler.core.frontend
  "Shared entry to the typed source walker for lazy JIT and AOT."
  (:require [raster.compiler.core.inference :as inf]
            [raster.compiler.core.walker :as walker]))

(defn walk-source
  "Request binding evidence from TypedClojure before walking annotated source.
  JIT and AOT supply their parameter environments and element representations."
  [body params annotations {:keys [label source-ns type-env element-dtype]}]
  (let [source-ns (or source-ns *ns*)
        tags (when annotations
               (inf/safe-tc-binding-tags label params annotations body source-ns))
        opts (cond-> {:type-env type-env :source-ns source-ns}
               (seq tags) (assoc :tc-binding-tags tags)
               (#{:float :double} element-dtype) (assoc :element-dtype element-dtype))]
    (mapv #(walker/walk-body % opts) body)))
