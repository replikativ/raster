(ns raster.compiler.ir.contract
  "Shared source operations for sequential contraction and scheduled lowering.
  No physical launch, storage or accelerator dependencies."
  (:require [raster.compiler.core.op-descriptor :as od]
            [raster.compiler.core.util :as util]))

(def default-combine
  "The implicit contraction sum must survive projection into any caller namespace."
  'clojure.core/+)

(defn extent-product
  "Product that folds literals and stays symbolic otherwise."
  [xs]
  (let [xs (remove #(= 1 %) xs)]
    (cond (empty? xs) 1
          (every? number? xs) (reduce * xs)
          (= 1 (count xs)) (first xs)
          :else (let [nums (filter number? xs) syms (remove number? xs)
                      k (reduce * 1 nums)]
                  (if (= 1 k) (cons 'clojure.core/* syms)
                      (cons 'clojure.core/* (cons k syms)))))))

(defn group-extent [group] (extent-product (map second group)))

(defn- rowmajor
  "Row-major flat index over `[[expr extent] …]` outer→inner: Σ_p expr_p × Π_{q>p} extent_q.
   Folds literals; emits `clojure.core` index arithmetic (integer index math, per CLAUDE.md)."
  [pairs]
  (let [v (vec pairs)
        n (count v)
        terms (keep-indexed
               (fn [p [e _]]
                 (let [suf (extent-product (map second (subvec v (inc p) n)))]
                   (cond (= 0 e) nil
                         (= 1 suf) e
                         :else (list 'clojure.core/* e suf))))
               v)
        ;; Flatten nested sums so that two maps with the same ATOMIC order produce a
        ;; STRUCTURALLY identical index expression — that syntactic equality is what makes
        ;; "a regroup is a pure reinterpretation, no data movement" checkable by `=`.
        terms (mapcat (fn [t] (if (and (seq? t) (= 'clojure.core/+ (first t))) (rest t) [t]))
                      (remove nil? terms))]
    (case (count terms)
      0 0
      1 (first terms)
      (cons 'clojure.core/+ terms))))

(defn index-expr
  "The operand's flat physical index as an S-expression of the iteration-axis symbols.
   Row-major across groups; row-major within each group (so a merged group `[c h]` contributes
   `c*H + h`). This is THE row-major decomposition — emitters call it instead of re-deriving."
  [amap]
  (rowmajor (for [g (:groups amap)]
              [(rowmajor (for [[a e] g] [a e])) (group-extent g)])))

(defn coordinate-exprs
  "Return one row-major coordinate expression per physical axis-map group.

  Unlike `index-expr`, this preserves physical rank for scheduled storage whose KernelParameter
  is not flattened. A merged group still becomes one coordinate."
  [amap]
  (mapv (fn [group]
          (rowmajor (for [[axis extent] group] [axis extent])))
        (:groups amap)))

(defn flatten-contract-axes
  "Normalize one or more contraction axes to the single reduced coordinate consumed by SegRed.
   Returns `[index extent body]`, with original axis references replaced by row-major coordinate
   decomposition. This is part of semantic fact construction, not an emitter-specific rewrite."
  [contract-axes body]
  (if (= 1 (count contract-axes))
    (let [[[index extent]] contract-axes]
      [index extent body])
    (let [flat-index (gensym "contract_index__")
          extents (mapv second contract-axes)
          multiply (fn [values]
                     (if (every? number? values)
                       (reduce * values)
                       (reduce (fn [left right]
                                 (list 'clojure.core/* left right))
                               values)))
          flat-extent (multiply extents)
          suffix (fn [position]
                   (let [remaining (subvec extents (inc position))]
                     (if (empty? remaining) 1 (multiply remaining))))
          substitutions
          (into {}
                (map-indexed
                 (fn [position [index _]]
                   [index (list 'clojure.core/rem
                                (list 'clojure.core/quot flat-index (suffix position))
                                (nth extents position))])
                 contract-axes))]
      [flat-index flat-extent (util/subst-syms substitutions body)])))

(defn apply-load-transforms
  "Apply per-operand scalar load transforms to the core summand only.
   The raw-load binder x is substituted capture-avoidingly; stage lifts and result
   transforms are separate regions and must not receive these transformations."
  [expression decodes]
  (if (empty? decodes)
    expression
    (od/rewrite-aget-reads
     ;; Decode declarations close over the surrounding scope, not locals in the summand.
     ;; Freshen the summand first: its binders cannot capture decode captures, and a locally
     ;; shadowed array must not acquire the outer array's load transform.
     (util/alpha-convert expression)
     (fn [read]
       (when-let [decode (get decodes (od/aget-array-sym read))]
         (util/subst-syms {'x read} decode))))))
