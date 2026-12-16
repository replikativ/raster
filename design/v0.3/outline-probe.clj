(ns outline-probe
  "Isolate the inherited outliner's admission and frame transport.
   Small budgets force a boundary between producer and consumer."
  (:require [raster.compiler.core.outline :as outline]))

(defn probe [tag array-tag]
  (let [x (with-meta 'x {:tag tag})
        y (with-meta 'y {:tag tag})
        producer (with-meta '(clojure.core/aget xs i) {:probe :read})
        program (list 'loop* [(with-meta 'i {:tag 'long}) 0]
                      (list 'let* [x producer y x] y))
        result (outline/outline program {:size-of (constantly 10) :block-threshold 1
                                         :chunk-budget 10 :new-name #(gensym "chunk_")
                                         :env {'xs array-tag}})
        reads (filter #(= producer %) (tree-seq coll? seq result))]
    {:helpers (count (:helpers result))
     :read-count (count reads)
     :read-metadata (mapv (comp :probe meta) reads)}))

(doseq [[tag array-tag] '[[double doubles] [float floats] [Object objects]]]
  (prn tag (probe tag array-tag)))
