(ns b0.resident
  "Finite byte oracle for one executor. Every transition is pure. Nil refuses.
  Reuse B0 reservations for both retained handles and per-submission accesses.

  A byte's stamp is its version. Byte i of an owned write stamps
  [:write ticket i]. A sealed import stamps [:content id offset]. Stamps
  are positional, so equal stamps imply equal bytes even after a copy moves
  part of a write. A copy propagates the stamps it
  read, so the identity of copied content survives transfers. Any other
  write produces a fresh ticket. See external-memory.md."
  (:require [b0.model :as m]))

(defn- blank [n] (vec (repeat n nil)))

(defn- fresh [a]
  (assoc a :bytes (blank (:size a))))

(defn content-stamps [cid n] (mapv #(vector :content cid %) (range n)))

(defn executor
  "A new executor over {id capacity}. Invalid configuration throws."
  [sizes]
  (when-not (and (map? sizes) (not (sorted? sizes)) (every? nat-int? (vals sizes)))
    (throw (ex-info "Invalid capacities" {:sizes sizes})))
  (let [owner (Object.)]
    {:owner owner :ops {} :next 0
     :allocations (into {} (map (fn [[id n]] [id (assoc (fresh (m/allocation [owner id] n)) :origin :owned)])
                                sizes))}))

(defn allocation-id [ticket] (second (first ticket)))

(defn- index [x] (when (int? x) (long x)))

(defn- parse-span
  "A fixed-precision [lo hi] with 0 <= lo <= hi, rebuilt from its scalars."
  [x]
  (when (and (vector? x) (= 2 (count x)))
    (let [lo (index (nth x 0)) hi (index (nth x 1))]
      (when (and lo hi (<= 0 lo hi)) [lo hi]))))

(defn- plain-map? [m] (and (map? m) (not (sorted? m))))

(defn- ticket?
  "A handle of this executor: [[owner id] generation serial]."
  [s t]
  (and (vector? t) (= 3 (count t)) (vector? (first t)) (= 2 (count (first t)))
       (identical? (:owner s) (nth (nth t 0) 0)) (int? (nth t 1)) (int? (nth t 2))))

(defn- change [s id f]
  (when-let [a (get-in s [:allocations id])]
    (when-let [b (f a)] (assoc-in s [:allocations id] b))))

(defn close [s id] (change s id m/close))

(defn reopen
  "Recycle volatile owned storage. External roots return through attach."
  [s id]
  (change s id #(when (= :owned (:origin %)) (some-> % m/reopen fresh))))

(defn attach
  "Open a root with a declared origin. A new ID may take any origin. A
  closed ID keeps its origin. Persistent roots keep their visible and
  durable bytes across close, as an unmapped file keeps its page cache.
  Only recover drops what was not durable.

    {:kind :owned}                     uninitialized volatile storage
    {:kind :sealed :content cid}       immutable imported content
    {:kind :persistent}                writable, tracked durability"
  [s id n descriptor]
  (let [old (get-in s [:allocations id])
        {:keys [kind content]} (when (plain-map? descriptor) descriptor)]
    (when (and (nat-int? n) (keyword? kind) (#{:owned :sealed :persistent} kind)
               (or (nil? old)
                   (and (not (:open? old)) (= n (:size old)) (= kind (:origin old))
                        (or (not= kind :sealed) (= content (:sealed old)))))
               (or (not= kind :sealed) (some? content)))
      (let [base (if old (m/reopen old) (m/allocation [(:owner s) id] n))]
        (assoc-in s [:allocations id]
                  (case kind
                    :owned (-> (fresh base) (assoc :origin :owned) (dissoc :durable :sealed))
                    :sealed (let [c (content-stamps content n)]
                              (assoc base :origin :sealed :sealed content :bytes c :durable c))
                    :persistent (if old
                                  base
                                  (assoc base :origin :persistent :bytes (blank n) :durable (blank n)))))))))

(defn- acquire [s id mode span]
  (when-let [a (get-in s [:allocations id])]
    (when (and (vector? span) (= 2 (count span))
               ;; Sealed content is immutable for the root's lifetime.
               (not (and (= mode :write) (= :sealed (:origin a)))))
      (when-let [[b ticket] (m/reserve a mode span)]
        [(assoc-in s [:allocations id] b) ticket]))))

(defn retain
  "Capture an initialized, currently readable version. Aliases share the same
  byte stamps. Copy them here to make the invariant independently observable."
  [s id span]
  (when-let [[lo hi :as span] (parse-span span)]
    (when-let [[next ticket] (acquire s id :lease span)]
      (let [stamps (vec (subvec (get-in s [:allocations id :bytes]) lo hi))]
        (when (every? some? stamps)
          [(assoc-in next [:allocations id :holds ticket :stamps] stamps) ticket])))))

(defn held [s ticket]
  (when (ticket? s ticket)
   (let [a (get-in s [:allocations (allocation-id ticket)])
        {:keys [phase span stamps] :as h} (get-in a [:holds ticket])]
    (when (and (= :held phase) (= stamps (apply subvec (:bytes a) span))) h))))

(defn fork [s ticket]
  (when-let [h (held s ticket)] (retain s (allocation-id ticket) (:span h))))

(defn release [s ticket]
  (when (ticket? s ticket)
    (change s (allocation-id ticket) #(m/step % ticket :release))))

(defn- width [[lo hi]] (- hi lo))


(defn read-view
  "A read names a live handle, for its whole span, or {:lease h :span s}
  for a subspan of it. The handle pins the version; the read is the range
  one operation accesses. Any other map is refused."
  [s r]
  (let [[t span] (cond (ticket? s r) [r nil]
                       (and (plain-map? r) (= 2 (count r)) (contains? r :lease) (contains? r :span))
                       (when-let [span (parse-span (get r :span))] [(get r :lease) span]))]
    (when-let [{[hlo hhi] :span stamps :stamps} (held s t)]
      (let [[lo hi :as span] (or span [hlo hhi])]
        (when (<= hlo lo hi hhi)
          {:id (allocation-id t) :span span
           :stamps (subvec stamps (- lo hlo) (- hi hlo))})))))

(defn- parse-write
  "[id span] or [id span k], rebuilt from its fields."
  [w]
  (when (vector? w)
    (let [n (count w)]
      (when (#{2 3} n)
        (let [id (nth w 0) span (parse-span (nth w 1)) k (when (= 3 n) (index (nth w 2)))]
          (when (and span (or (= 2 n) (and k (<= 0 k))))
            (if k [id span k] [id span])))))))

(defn- ordered
  "Parse a caller collection once. Order matters, since a copy names a
  read by position."
  [f xs]
  (when (or (nil? xs) (sequential? xs) (instance? clojure.core.Eduction xs))
    (let [v (mapv f xs)] (when (every? some? v) v))))

(defn- use-up
  "Resolve writes {:update h}: the span of the live handle h, which is retired.
  From here on h is the state's own key, since the caller may change theirs."
  [s writes]
  (reduce (fn [[s places used] w]
            (if-not (map? w)
              [s (conj places w) used]
              (let [given (:update w) hold (held s given)]
                (if hold
                  (let [h (key (find (get-in s [:allocations (allocation-id given) :holds]) given))]
                    [(release s h) (conj places [(allocation-id h) (:span hold)]) (assoc used h hold)])
                  (reduced nil)))))
          [s [] {}] writes))

(defn- reserve*
  [s reads writes extra]
  (let [views (ordered #(read-view s %) reads)
        writes (ordered #(if (plain-map? %) (when (= [:update] (keys %)) %) (parse-write %)) writes)
        [s writes used] (when writes (use-up s writes))
        extra (cond-> extra (seq used) (assoc :used used))]
    (when (and views writes
               (every? (fn [[_ span k]]
                         (or (nil? k)
                             (and (< k (count views))
                                  (= (width span) (width (:span (views k)))))))
                       writes))
      (let [requests (concat (map (fn [{:keys [id span]}] [id :read span]) views)
                             (map (fn [[id span]] [id :write span]) writes))]
        (when (seq requests)
          (loop [state s tickets [] todo (seq requests)]
            (if-let [[id mode span] (first todo)]
              (when-let [[next-state t] (acquire state id mode span)]
                (recur next-state (conj tickets t) (next todo)))
              (let [op [(:owner s) (:next s)]
                    copies (into {} (for [[t [_ _ k]] (map vector (drop (count views) tickets) writes)
                                          :when k]
                                      [t (:stamps (views k))]))]
                [(-> state
                     (assoc-in [:ops op] (merge {:tickets tickets :copies copies} extra))
                     (update :next inc))
                 op]))))))))

(defn reserve
  "Reserve a group atomically. Reads must name live handles or subspans of
  them (read-view). Each write is a complete overwrite of a contiguous
  range. A write [id span k] copies the k-th read, which must have the same
  width. Inputs are parsed once; malformed input is refused. A write
  {:update h} replaces the bytes that the live handle h holds, in place: it
  retires h, and a rejected operation brings h back."
  [s reads writes]
  (reserve* s reads writes {}))

(defn persist
  "Request durability for a leased range of a writable persistent root.
  Completion evidence (msync, fsync) makes those bytes durable."
  [s lease]
  (when (held s lease)
    (when (= :persistent (get-in s [:allocations (allocation-id lease) :origin]))
      (reserve* s [lease] [] {:persist true}))))

(defn- finish [a ticket event copied]
  (let [{:keys [mode span]} (get-in a [:holds ticket])
        terminal? (#{:complete :failed} event)]
    (when-let [next (m/step a ticket (if terminal? :complete event))]
      (if (and terminal? (= :write mode))
        ;; A drained failure may have overwritten any subset. Never restore
        ;; the old stamp or publish a partially initialized result.
        (let [stamps (cond (= event :failed) (repeat nil)
                           copied copied
                           :else (map #(vector :write ticket %) (range)))]
          (update next :bytes #(reduce (fn [v [i st]] (assoc v i st)) %
                                       (map vector (apply range span) stamps))))
        next))))

(defn- reads-done
  "Evidence that every read of a submitted operation finished, for example
  a staging copy or a sent message. Writes stay reserved until completion."
  [s op]
  (let [{:keys [tickets persist]} (get-in s [:ops op])
        mode #(get-in s [:allocations (allocation-id %) :holds % :mode])
        reads (filterv #(= :read (mode %)) tickets)]
    (when (and (seq reads) (not persist))
      (when-let [next (reduce (fn [state t]
                                (or (change state (allocation-id t) #(m/step % t :complete))
                                    (reduced nil)))
                              s reads)]
        (let [left (filterv #(not= :read (mode %)) tickets)]
          (if (seq left)
            (assoc-in next [:ops op :tickets] left)
            (update next :ops dissoc op)))))))

(defn- op? [s op]
  (and (vector? op) (= 2 (count op)) (identical? (:owner s) (nth op 0)) (int? (nth op 1))))

(defn signal [s op event]
  (when-let [{:keys [tickets copies persist used]} (and (op? s op) (keyword? event) (get-in s [:ops op]))]
    (if (= event :reads-done)
      (reads-done s op)
      (let [spans (mapv #(get-in s [:allocations (allocation-id %) :holds % :span]) tickets)]
        (when-let [next (reduce (fn [state t]
                                  (or (change state (allocation-id t) #(finish % t event (copies t)))
                                      (reduced nil)))
                                s tickets)]
          (cond-> next
            (= event :reject)
            (as-> st (reduce (fn [st [h hold]] (assoc-in st [:allocations (allocation-id h) :holds h] hold)) st used))
            (and persist (= event :complete))
            (as-> st (reduce (fn [st [t [lo hi]]]
                               (let [id (allocation-id t)]
                                 (update-in st [:allocations id :durable]
                                            #(into (into (subvec % 0 lo)
                                                         (subvec (get-in st [:allocations id :bytes]) lo hi))
                                                   (subvec % hi)))))
                             st (map vector tickets spans)))
            (#{:reject :complete :failed} event) (update :ops dissoc op)))))))

(defn publish
  "Successful completion and retention of all outputs in one transition.
  Use bare :complete for unretained internal writes only."
  [s op]
  (when-let [done (signal s op :complete)]
    (reduce (fn [[state leases] t]
              (let [id (allocation-id t)
                    {:keys [mode span]} (get-in s [:allocations id :holds t])]
                (if (= mode :write)
                  (if-let [[updated lease] (retain state id span)]
                    [updated (conj leases lease)] (reduced nil))
                  [state leases])))
            [done []] (get-in s [:ops op :tickets]))))

(defn seal
  "Freeze a fully durable persistent root under an application-supplied
  content identity, such as a hash. No handle may be outstanding, because
  every byte receives a new stamp."
  [s id cid]
  (let [{:keys [open? holds bytes durable origin]} (get-in s [:allocations id])]
    (when (and open? (= :persistent origin) (empty? holds) (some? cid)
               (every? some? bytes) (= bytes durable))
      (let [c (content-stamps cid (count bytes))]
        (update-in s [:allocations id] assoc :origin :sealed :sealed cid :bytes c :durable c)))))

(defn recover
  "Process restart. Every address, handle and operation is gone. A byte of
  a persistent root keeps its durable stamp only if its visible stamp
  equals it and no write was outstanding over it. Writeback may already
  have stored a later or partial write, so every other byte becomes
  unknown, in both views. Volatile contents are lost."
  [s]
  (-> s
      (assoc :ops {})
      (update :allocations update-vals
              (fn [{:keys [durable bytes holds size] :as a}]
                (let [writing (set (for [{:keys [mode span]} (vals holds) :when (= mode :write)
                                         i (apply range span)]
                                     i))
                      kept (when durable
                             (mapv (fn [i] (when (and (= (bytes i) (durable i)) (not (writing i)))
                                             (durable i)))
                                   (range size)))]
                  (cond-> (assoc a :holds {} :open? false :bytes (or kept (blank size)))
                    durable (assoc :durable kept)))))))
