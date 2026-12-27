(ns raster.compiler.core.frontend
  "The way from the source of a method to its walked body. The lazy JIT, the
  specializers, `ftm`, `defn*` and AOT compilation all take it."
  (:require [raster.compiler.core.walker :as walker]))

(def ^:private checker
  ;; Typed Clojure takes seconds to load, and the checker requires raster.core.
  (delay (mapv requiring-resolve '[raster.compiler.core.typed-program/check-program
                                   raster.compiler.core.typed-source/source
                                   raster.compiler.core.typed-source/binding-kinds
                                   raster.compiler.core.typed-source/expansion
                                   raster.compiler.core.typed-source/clojure-source])))

(defn- without-failures
  "`program`, unless something failed inside the checker. A form that is refused
  with a reason of its own has that error."
  [{[{:keys [failure form cause] :as failed}] :failures :as program}]
  (when (:reason (ex-data cause)) (throw cause))
  (when failed
    (throw (ex-info (str "The type checker failed at " (binding [*print-length* 8 *print-level* 4] (pr-str form)) ": " failure)
                    {:reason :raster/bug :form form} cause)))
  program)

(defn analyze-source
  "The checked source of a method (`typed-program`), given by its body and
  parameters with their annotations. `:tags` are the dispatch tags of the
  parameters and `:ret` that of the declared result. Returns

    :body       the source with its literals converted
    :bindings   the kind of each binding (`typed-source/binding-kinds`)
    :result     the kind of the value
    :undecided  the calls and forms whose literals stay as they are written
    :source-ns  the namespace it was written in
    :expansion  a delay of the source as it is written, expanded to the closed core

  Without :check? the source is given back as it is, with none of the others."
  [body params annotations {:keys [source-ns tags ret check?] :or {check? true}}]
  (let [source-ns (or source-ns *ns*)]
    (if-not check?
      {:body body :source-ns source-ns}
      (let [[check source binding-kinds expansion] @checker
            {:keys [result undecided] :as program}
            (without-failures (check {:params params :annotations annotations :tags tags :ret ret :body body :ns source-ns}))]
        (run! walker/warn-undecided undecided)
        {:body (source program) :bindings (binding-kinds program) :result result :undecided undecided
         :source-ns source-ns :expansion (delay (expansion program))}))))

(defn analyze-expression
  "The checked source of one expression that a pass makes, with its literals
  converted. `tags` maps its free names to their dispatch tags, nil for one
  that is not known; the literals beside such a value stay as they are."
  [form tags source-ns]
  (let [names (vec (keys tags))]
    (first (:body (analyze-source [form] (mapv #(with-meta % nil) names) nil
                                  {:source-ns (the-ns source-ns) :tags (mapv tags names)})))))

(defn walk-analyzed
  "Walk an analyzed body in a parameter environment."
  [{:keys [body source-ns bindings]} type-env]
  (mapv #(walker/walk-body % {:type-env type-env :source-ns source-ns :bindings bindings}) body))

(defn walk-source
  "`analyze-source`, then `walk-analyzed`."
  [body params annotations {:keys [type-env] :as opts}]
  (walk-analyzed (analyze-source body params annotations opts) type-env))

(defn clojure-body
  "A walked body for Clojure's compiler (`typed-source/clojure-source`)."
  [body]
  (mapv (peek @checker) body))
