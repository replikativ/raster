(ns joint-contraction
  "Recover a sum of products from checked array equations. Axes run from
  slow to fast. A zero stride denotes broadcast. All strides count elements."
  (:require [checked-ad :refer [admit!]] [joint :as j] [joint-storage :as storage]))

(defn- operand [nodes id]
  (let [[op [src] attr] (nodes id)]
    (case op
      :input {:port id}
      :gather (do (admit! (and (:stride attr) (= :input (first (nodes src)))) :operand)
                  {:port src :projection attr})
      (admit! false :operand))))

(defn- bounds [{:keys [stride groups]}]
  [stride (*' stride groups)])

(defn- access [places projection]
  ;; floor(i / lo) mod (hi / lo) retains exactly the digits in [lo,hi).
  (if projection
    (let [[lo hi] (bounds projection)]
      (mapv #(if (and (<= lo %) (< % hi)) (quot % lo) 0) places))
    places))

(defn recover [graph]
  (let [{:keys [nodes outs inputs widths dtype]} (j/check graph)
        [op [product] {:keys [length stride] :as output}] (nodes (first outs))]
    (admit! (and (empty? (j/index-limits nodes)) (= 1 (count outs)) (= :scatter op) stride) :projected-sum)
    (let [[kind args] (nodes product)]
      (admit! (= :multiply kind) :product)
      (let [operands (mapv #(operand nodes %) args)
            projections (cons output (keep :projection operands))
            cuts (vec (reverse (into (sorted-set 1 length) (mapcat bounds projections))))
            places (subvec cuts 1)]
        (admit! (and (= length (first cuts))
                     (every? zero? (map rem cuts places))) :unaligned-axes)
        (admit! (and (= 2 (count inputs)) (= (set inputs) (set (map :port operands))))
                :ports)
        (let [result (access places output)]
          {:dtype (or dtype :double) :extents (mapv quot cuts places)
           :reduce (vec (keep-indexed #(when (zero? %2) %1) result))
           :result result
           :operands (mapv (fn [{:keys [port projection]}]
                             {:port port :size (widths port) :strides (access places projection)})
                           operands)})))))

(defn bind-batch
  "Prepend a lane axis. Layouts describe already stored inputs, never casts."
  [{:keys [dtype operands] :as ir} lanes ports]
  (admit! (and (pos-int? lanes) (<= lanes Integer/MAX_VALUE) (map? ports)
               (= (set (map :port operands)) (set (keys ports)))) :batch-ports)
  (letfn [(bind-one [{:keys [port strides size] :as arg}]
            (let [{:keys [layout encoding] :as spec} (ports port)]
              (admit! (and (map? spec) (= #{:layout :encoding} (set (keys spec)))) :layout)
              (assoc arg :encoding encoding
                     :planes (storage/planes dtype encoding (if (= layout :shared) size (*' size lanes)))
                     :strides (case layout
                                :shared (into [0] strides)
                                :lane-major (into [size] strides)
                                :interleaved (into [1] (map #(*' lanes %) strides))
                                (admit! false :layout)))))]
    (-> ir
        (update :extents #(into [lanes] %))
        (update :reduce #(mapv inc %))
        (update :result #(into [1] (map (partial *' lanes) %)))
        (assoc :operands (mapv bind-one operands)))))

(defn pullback
  "Transpose a bound bilinear map. A zero stride on the active input
  becomes a reduction, including the lane axis of shared parameters.
  This is the formal real-valued pullback, before numerical lowering."
  [{:keys [operands result extents dtype] :as ir} port seed-encoding]
  (let [[active other] (sort-by #(not= port (:port %)) operands)
        strides (:strides active)
        size (reduce *' (map #(if (zero? %1) 1 %2) result extents))]
    (admit! (= port (:port active)) :active-inputs)
    (assoc ir :result strides
           :reduce (vec (keep-indexed #(when (zero? %2) %1) strides))
           :operands [other {:port :seed :encoding seed-encoding :strides result
                             :planes (storage/planes dtype seed-encoding size)}])))

(defn bf16-matrix [{:keys [extents operands result dtype] axes :reduce}]
  (admit! (and (= dtype :float) (every? #(= :bf16 (:encoding %)) operands)) :precision)
  (admit! (and (= 3 (count extents)) (= 1 (count axes))) :axes)
  (let [r (first axes)
        [j i] (sort-by result (remove #{r} (range 3)))
        [m n k] (mapv extents [i j r])
        side (fn [outer inner extent]
               (let [arg (first (filter #(zero? (get-in % [:strides inner])) operands))
                     strides (when arg (mapv (:strides arg) [outer r]))]
                 (admit! (or (= [k 1] strides) (= [1 extent] strides)) :strides)
                 {:port (:port arg) :transposed? (not= [k 1] strides)}))]
    (admit! (= [n 1 0] (mapv result [i j r])) :strides)
    (admit! (<= (max (*' m k) (*' n k) (*' m n)) Integer/MAX_VALUE) :index-range)
    (let [args [(side i j m) (side j i n)]]
      {:ports (mapv :port args) :transpose (mapv :transposed? args) :shape [m n k]})))
