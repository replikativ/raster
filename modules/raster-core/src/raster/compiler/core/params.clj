(ns raster.compiler.core.params
  "Per-leaf semantics for parameter trees.

  `(Param T)` marks a tunable leaf — gradient target, optimizer-updated.
  `(Frozen T)` marks a leaf that participates structurally but receives no gradient.

  The structure of the tree (HMap, HVec) is general TypedClojure and carries no
  trainability semantics; that lives entirely on the leaves via these wrappers.
  Consumers (AD, optimizers, serialization) dispatch on `leaf-kind`."
  (:require [clojure.string :as str]
            [raster.compiler.core.types :as types]))

(defn param?
  "True iff annotation is (Param T)."
  [annotation]
  (and (sequential? annotation) (= 'Param (first annotation))))

(defn frozen?
  "True iff annotation is (Frozen T)."
  [annotation]
  (and (sequential? annotation) (= 'Frozen (first annotation))))

(defn leaf-kind
  "Return :param, :frozen, or :plain for an annotation."
  [annotation]
  (cond
    (param? annotation)  :param
    (frozen? annotation) :frozen
    :else                :plain))

(defn inner-type
  "Strip leaf wrappers, returning the underlying annotation. Idempotent on plain types."
  [annotation]
  (types/unwrap-leaf-wrapper annotation))

(defn path-key
  "Keep :layers.0.Wq for ordinary paths. Escape delimiters inside keyword
  components so nested fields and qualified keys have distinct optimizer state."
  [path]
  (let [escape (fn [s] (-> s (str/replace "%" "%25") (str/replace "." "%2E")
                           (str/replace "/" "%2F")))
        component (fn [p]
                    (if (keyword? p)
                      (str (when-let [ns (namespace p)] (str (escape ns) "%3A"))
                           (escape (name p)))
                      (str p)))]
    (keyword (str/join "." (map component path)))))

(defn allocate-slots
  "Assign one symbol to each distinct [root path]. Reserve source names and
  JVM field spellings. A readable path is only a preferred display name."
  [paths reserved display-name]
  (first
   (reduce (fn [[slots used :as state] [root path :as id]]
             (if (contains? slots id)
               state
               (let [preferred (display-name root path)
                     sym (loop [s preferred i (count slots)]
                           (if (or (contains? used (munge (str s)))
                                   (not (re-matches #"[a-zA-Z_][a-zA-Z_0-9-]*" (str s))))
                             (recur (symbol (str "tree_slot__" i)) (inc i))
                             s))]
                 [(assoc slots id sym) (conj used (munge (str sym)))])))
           [{} (into #{} (map (comp munge str)) reserved)]
           paths)))
