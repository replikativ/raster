(ns raster.compiler.passes.checkpoint
  "Uniform segmentation for two pure ordered scans sharing a private history."
  (:require [raster.compiler.ir.ordered :as ir]))

(defn- smallest [n carries rows]
  ;; For fixed floor((n-1)/block), only the smallest block can win.
  ;; The first checkpoint is already available as the initial tuple.
  (loop [b 1 best nil]
    (let [q (quot (dec n) b)
          bytes (*' 8 (+' (*' q carries) (*' b rows)))
          candidate {:block b :checkpoints q :array-bytes bytes}
          best (if (or (nil? best) (< bytes (:array-bytes best))) candidate best)]
      (if (zero? q) best (recur (inc (quot (dec n) q)) best)))))

(defn plan
  "Only replay deterministic FP64 regions on immutable inputs. The second
  traversal may read forward terminal scalars and private row results."
  [program budget]
  (let [[_ {:keys [values]} body outputs] (ir/validate! program)
        [[_ _ ids [op a]] [_ _ _ [back b arrays]]] body
        n (:extent a)
        k (count (:identities a))
        rows (vec (distinct (filter (set (drop k ids)) arrays)))]
    (if-not (and (= 2 (count body)) (= 'scan op back)
                 (pos-int? n) (= n (:extent b)) (not= (:order a) (:order b))
                 (every? #(= :double (:dtype %)) (vals values))
                 (seq rows) (not-any? (set outputs) rows))
      {:kind :declined :reason :scan-pair}
      (let [s (smallest n k (count rows))]
        (if (and (nat-int? budget) (<= (:array-bytes s) budget))
          (assoc s :kind :segmented :extent n :rows rows :order (:order a)
                 :full-bytes (*' 8 n (count rows)))
          {:kind :declined :reason :array-budget :required (:array-bytes s)})))))
