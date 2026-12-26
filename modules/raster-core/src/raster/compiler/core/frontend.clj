(ns raster.compiler.core.frontend
  "The way from the source of a method to its walked body. The lazy JIT, the
  specializers, `ftm`, `defn*` and AOT compilation all take it."
  (:require [raster.compiler.core.inference :as inf]
            [raster.compiler.core.walker :as walker]))

(defn analyze-source
  "What the walker needs to know of a body with concrete parameter types:
  {:body :source-ns :element-dtype :binding-tags :ret-tag}. Without :check?
  or annotations nothing is asked from Typed Clojure, and the walker infers
  from the structure alone."
  [body params annotations {:keys [label source-ns element-dtype check?] :or {check? true}}]
  (let [source-ns (or source-ns *ns*)
        types (when (and check? annotations)
                (inf/safe-tc-analysis label params annotations body source-ns))]
    {:body body
     :source-ns source-ns
     :element-dtype (#{:float :double} element-dtype)
     :binding-tags (not-empty (:binding-tags types))
     :ret-tag (:ret-tag types)}))

(defn walk-analyzed
  "Walk an analyzed body in a parameter environment."
  [{:keys [body source-ns element-dtype binding-tags]} type-env]
  (let [opts (cond-> {:type-env type-env :source-ns source-ns}
               binding-tags (assoc :tc-binding-tags binding-tags)
               element-dtype (assoc :element-dtype element-dtype))]
    (mapv #(walker/walk-body % opts) body)))

(defn walk-source
  "`analyze-source`, then `walk-analyzed`."
  [body params annotations {:keys [type-env] :as opts}]
  (walk-analyzed (analyze-source body params annotations opts) type-env))
