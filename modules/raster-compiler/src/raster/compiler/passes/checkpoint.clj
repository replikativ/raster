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

(defn- eligible [[_ {:keys [values]} body outputs]]
  (let [[[_ _ ids [op a]] [_ _ _ [back b arrays]]] body
        n (:extent a)
        k (count (:identities a))
        rows (vec (distinct (filter (set (drop k ids)) arrays)))]
    (when (and (= 2 (count body)) (= 'scan op back)
                 (pos-int? n) (= n (:extent b)) (not= (:order a) (:order b))
                 (every? #(= :double (:dtype %)) (vals values))
                 (seq rows) (not-any? (set outputs) rows))
      {:extent n :rows rows :order (:order a) :carries k})))

(defn plan
  "Only replay deterministic FP64 regions on immutable inputs. The second
  traversal may read forward terminal scalars and private row results."
  [program budget]
  (if-let [{:keys [extent rows carries] :as facts} (eligible (ir/validate! program))]
    (let [s (smallest extent carries (count rows))]
      (if (and (nat-int? budget) (<= (:array-bytes s) budget))
        (assoc (merge facts s) :kind :segmented :full-bytes (*' 8 extent (count rows)))
        {:kind :declined :reason :array-budget :required (:array-bytes s)}))
    {:kind :declined :reason :scan-pair}))

(defn- operands [[_ _ _ [_ attrs arrays captures]]]
  (concat arrays captures (filter symbol? (:identities attrs))))

(defn regions
  "Partition checked SSA into single equations and closed adjacent scan
  pairs. Preserve every externally read result. No motion across equations."
  [program]
  (let [[tag facts body outputs] (ir/validate! program)
        last-use (reduce-kv (fn [uses i eq]
                              (reduce #(assoc %1 %2 i) uses (operands eq)))
                            {} body)
        users (merge last-use (zipmap outputs (repeat (count body))))
        rank (zipmap (distinct outputs) (range))
        pair (fn [i]
               (let [end (inc i)
                     eqs (subvec body i (inc end))
                     ids (mapv second eqs)
                     results (vec (mapcat #(nth % 2) eqs))
                     inputs (vec (distinct (remove (set results) (mapcat operands eqs))))
                     outs (->> results
                               (filter #(< end (get users % -1)))
                               (sort-by #(get rank % (count outputs)))
                               vec)]
                 (when (seq outs)
                   (let [sub (list tag {:inputs inputs :effects #{}
                                        :equations (select-keys (:equations facts) ids)
                                        :values (select-keys (:values facts) (into inputs results))}
                                   eqs outs)]
                     (when (eligible sub)
                       {:program sub :ids ids})))))]
    (loop [i 0 acc []]
      (if (= i (count body)) acc
        (let [scan? #(= 'scan (first (last (get body %))))
              region (when (and (scan? i) (scan? (inc i))) (pair i))]
          (if region
            (recur (+ i 2) (conj acc region))
            (recur (inc i) (conj acc {:equation (body i)}))))))))
