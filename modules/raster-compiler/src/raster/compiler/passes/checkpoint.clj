(ns raster.compiler.passes.checkpoint
  "Checkpoint plans for private scan histories and repeated immutable steps."
  (:require [raster.compiler.ir.ordered :as ir]))

(defn- smallest [n carry-bytes row-bytes]
  ;; For fixed floor((n-1)/block), only the smallest block can win.
  ;; The first checkpoint is already available as the initial tuple.
  (loop [b 1 best nil]
    (let [q (quot (dec n) b)
          bytes (+' (*' q carry-bytes) (*' b row-bytes))
          candidate {:block b :checkpoints q :array-bytes bytes}
          best (if (or (nil? best) (< bytes (:array-bytes best))) candidate best)]
      (if (zero? q) best (recur (inc (quot (dec n) q)) best)))))

(defn- eligible [[_ {:keys [values]} body outputs]]
  (let [[[_ _ ids [op a] :as forward] [_ _ _ [back b reads] :as backward]] body
        n (ir/line forward) arrays (map first (filter ir/element? reads))
        k (count (:identities a))
        rows (vec (distinct (filter (set (drop k ids)) arrays)))]
    (when (and (= 2 (count body)) (= 'scan op) (#{'scan 'reduce} back)
                 (pos-int? n) (= n (ir/line backward)) (not= (:order a) (:order b))
                 (every? #(#{:float :double} (:dtype %)) (vals values))
                 (seq rows) (not-any? (set outputs) rows))
      {:extent n :rows rows :order (:order a) :carries k
       ;; Element sizes are per value: a checkpoint holds the carries, a block the rows.
       :carry-bytes (reduce + (map ir/element-bytes (:dtypes a)))
       :row-bytes (reduce + (map #(ir/element-bytes (:dtype (values %))) rows))})))

(defn plan
  "Only replay deterministic floating regions on immutable inputs. The second
  traversal may read forward terminal scalars and private row results.
  Replay recomputes rows, so a declared write (`:destinations`) declines."
  [program budget]
  (if-let [{:keys [extent carry-bytes row-bytes] :as facts}
           (and (ir/concrete? (ir/validate! program)) (not (:destinations (second program)))
                (eligible program))]
    (let [s (smallest extent carry-bytes row-bytes)]
      (if (and (nat-int? budget) (<= (:array-bytes s) budget))
        (assoc (merge (dissoc facts :carry-bytes :row-bytes) s)
               :kind :segmented :full-bytes (*' extent row-bytes))
        {:kind :declined :reason :array-budget :required (:array-bytes s)}))
    ;; Segment sizes need numbers. The caller binds size parameters first.
    {:kind :declined :reason (cond (not (ir/concrete? program)) :symbolic-extent
                                   (:destinations (second program)) :destination
                                   :else :scan-pair)}))

(defn regions
  "Partition checked SSA into single equations and closed pairs of a
  scan and the fold after it. Preserve every externally read result. No motion across equations.
  Segment sizes need numbers: bind size parameters first."
  [program]
  (when-not (ir/concrete? program)
    (throw (ex-info "Checkpoint regions need concrete extents" {:declined :symbolic-extent})))
  (when (:destinations (second program))
    (throw (ex-info "Checkpoint regions of a program with declared writes" {:declined :destination})))
  (let [[tag facts body outputs] (ir/validate! program)
        last-use (reduce-kv (fn [uses i eq]
                              (reduce #(assoc %1 %2 i) uses (ir/operands eq)))
                            {} body)
        users (merge last-use (zipmap outputs (repeat (count body))))
        rank (zipmap (distinct outputs) (range))
        pair (fn [i]
               (let [end (inc i)
                     eqs (subvec body i (inc end))
                     ids (mapv second eqs)
                     results (vec (mapcat #(nth % 2) eqs))
                     inputs (vec (distinct (remove (set results) (mapcat ir/operands eqs))))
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
        (let [kind #(first (last (get body %)))
              region (when (and (= 'scan (kind i)) (#{'scan 'reduce} (kind (inc i)))) (pair i))]
          (if region
            (recur (+ i 2) (conj acc region))
            (recur (inc i) (conj acc {:equation (body i)}))))))))

(defn- minimum-height [n]
  ;; The largest trajectory with h state slots has blocks h, h-1, ..., 1.
  (loop [lo 1 hi n]
    (if (= lo hi) lo
      (let [m (+ lo (quot (- hi lo) 2))]
        (if (< (quot (*' m (inc m)) 2) n)
          (recur (inc m) hi)
          (recur lo m))))))

(defn trajectory
  "Plan a positive number of identical steps. Costs are live allocation
  capacities for one complete invocation, including its inputs and scratch.
  state-bytes is the extra cost per retained state (zero for aliases).
  A seed costs one state plus optional mask-bytes during replay. Minimize additional
  forward calls among partitions that replay each block once. Both limits
  are optional. No storage proportional to the trajectory is allocated."
  [steps costs limits]
  (when-not (and (map? costs) (or (nil? limits) (map? limits)))
    (throw (ex-info "Expected trajectory costs and limits as maps" {:costs costs :limits limits})))
  (let [{:keys [state-bytes forward-bytes reverse-bytes mask-bytes] :or {mask-bytes 0}} costs
        {:keys [max-live-bytes max-replays]} limits]
    (when-not (and (pos-int? steps) (nat-int? state-bytes) (nat-int? mask-bytes)
                   (<= mask-bytes state-bytes)
                   (pos-int? forward-bytes) (pos-int? reverse-bytes)
                   (<= state-bytes (min forward-bytes reverse-bytes))
                   (every? #{:max-live-bytes :max-replays} (keys limits))
                   (every? nat-int? (vals limits)))
      (throw (ex-info "Invalid trajectory costs or limits"
                      {:steps steps :costs costs :limits limits})))
    (let [base (max forward-bytes reverse-bytes)
          ;; With k starts, m = first block length. Only replay blocks
          ;; pay for the extra mask. They can fit m-1, m-2, ... extra
          ;; steps, so choose the smallest m covering steps-k.
          first-length #(if (= steps %) 1 (inc (minimum-height (- steps %))))
          peak (fn [k]
                 (let [m (first-length k)]
                   (max (+' base (*' state-bytes (dec k)))
                        (if (= m 1) 0 (+' forward-bytes mask-bytes (*' state-bytes (dec m)))))))
          least (max (minimum-height steps) (- steps (or max-replays steps)))
          ;; m <= k and the mask costs at most S. Thus peak(k) is at
          ;; most base + k*S, the lower bound on peak(k+1).
          required (peak least)]
      (if (and max-live-bytes (< max-live-bytes required))
        {:kind :declined :reason :live-budget :required required}
        (let [k (if (and max-live-bytes (pos? state-bytes))
                  (inc (min (dec steps) (quot (- max-live-bytes base) state-bytes)))
                  steps)]
          {:kind :trajectory :steps steps :checkpoints k :first-length (first-length k)
           :replays (- steps k) :peak-bytes (peak k)})))))

(defn block-lengths
  "Fill the earliest blocks first, reserving one step for each later
  block. Each earlier start costs a slot during reverse traversal."
  [{:keys [steps checkpoints first-length kind]}]
  {:pre [(= :trajectory kind)]}
  (letfn [(blocks [n k m]
            (lazy-seq
             (when (pos? k)
               (let [length (min m (- n (dec k)))]
                 (cons length (blocks (- n length) (dec k) (max 1 (dec m))))))))]
    (blocks steps checkpoints first-length)))
