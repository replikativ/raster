(ns raster.compiler.passes.fused
  "Where a product goes into a sum, both as one operation with one rounding. This changes the numbers, so a caller has to permit it
  (`:contract` of `raster.compiler.passes.schedule`). The program then says which sums these are, and no compiler of a target chooses:
  the numbers are the same wherever the program is contracted.

  Which operations go together is what the registry says of `raster.math/fma` (`:rounds-once`)."
  (:require [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.rewrite :as rewrite]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.math]))

(def ^:private fused 'raster.math/fma)

(defn contract
  "[equation n], where n sums of the equation took the product that was one of their operands, the last one if both are. A product that others read too is computed for these."
  [values [tag id ids [kind attrs reads lambda] :as eq]]
  (let [[inner outer] (:rounds-once (intrinsics/descriptor (:key (scalar-op/operation fused))))
        key-of (comp :key scalar-op/operation)
        {:keys [read! bind finish]} (rewrite/builder)
        products (volatile! {}) n (volatile! 0)
        apply-op (fn [op args dtype]
                   (let [k (when (and (= outer (key-of op)) (scalar-op/accepts? fused dtype)) (last (filter #(@products (nth args %)) [0 1])))]
                     (if k
                       (do (vswap! n inc) (apply bind dtype fused (conj (@products (nth args k)) (nth args (- 1 k)))))
                       (let [x (apply bind dtype op args)]
                         (when (= inner (key-of op)) (vswap! products assoc x (vec args)))
                         x))))
        carries (mapv #(symbol (str "c" %)) (range (count (:identities attrs))))
        terms (ir/region lambda (ir/parameter-dtypes values eq) (into carries (map read!) reads)
                         {:apply apply-op :select (fn [flag yes no dtype] (bind dtype 'select flag yes no))
                          :compare (fn [op args _] (apply list op args)) :convert (fn [attrs x] (bind (:to attrs) 'convert attrs x))})
        [reads lambda] (finish carries terms)]
    (if (zero? @n) [eq 0] [(list tag id ids (list kind attrs reads lambda)) @n])))
