(ns b0.resident
  "Finite byte oracle for one executor. Every transition is pure. Nil refuses.
  Reuse B0 reservations for both retained handles and per-submission accesses."
  (:require [b0.model :as m]))

(defn- fresh [a]
  (assoc a :bytes (vec (repeat (:size a) nil))))

(defn executor [sizes]
  (let [owner (Object.)]
    {:owner owner :ops {} :next 0
     :allocations (into {} (map (fn [[id n]] [id (fresh (m/allocation [owner id] n))]) sizes))}))

(defn allocation-id [ticket] (second (first ticket)))

(defn- change [s id f]
  (when-let [a (get-in s [:allocations id])]
    (when-let [b (f a)] (assoc-in s [:allocations id] b))))

(defn close [s id] (change s id m/close))
(defn reopen [s id] (change s id #(some-> % m/reopen fresh)))

(defn- acquire [s id mode span]
  (when-let [a (get-in s [:allocations id])]
    (when (and (vector? span) (= 2 (count span)))
      (when-let [[b ticket] (m/reserve a mode span)]
        [(assoc-in s [:allocations id] b) ticket]))))

(defn retain
  "Capture an initialized, currently readable version. Aliases share the same
  byte stamps. Copy them here to make the invariant independently observable."
  [s id [lo hi :as span]]
  (when-let [[next ticket] (acquire s id :lease span)]
    (let [stamps (vec (subvec (get-in s [:allocations id :bytes]) lo hi))]
      (when (every? some? stamps)
        [(assoc-in next [:allocations id :holds ticket :stamps] stamps) ticket]))))

(defn held [s ticket]
  (let [a (get-in s [:allocations (allocation-id ticket)])
        {:keys [phase span stamps] :as h} (get-in a [:holds ticket])]
    (when (and (= :held phase) (= stamps (apply subvec (:bytes a) span))) h)))

(defn fork [s ticket]
  (when-let [h (held s ticket)] (retain s (allocation-id ticket) (:span h))))

(defn release [s ticket]
  (change s (allocation-id ticket) #(m/step % ticket :release)))

(defn reserve
  "Reserve a group atomically. Reads must name live handles. Each write is a
  complete overwrite of a contiguous range. No in-place kernels in this slice."
  [s reads writes]
  (let [requests (concat (map (fn [t] [(allocation-id t) :read (:span (held s t))]) reads)
                         (map (fn [[id span]] [id :write span]) writes))]
    (when (and (seq requests) (every? #(held s %) reads))
      (loop [state s tickets [] todo (seq requests)]
        (if-let [[id mode span] (first todo)]
          (when-let [[next-state t] (acquire state id mode span)]
            (recur next-state (conj tickets t) (next todo)))
          (let [op [(:owner s) (:next s)]]
            [(-> state (assoc-in [:ops op] tickets) (update :next inc)) op]))))))

(defn- finish [a ticket event]
  (let [{:keys [mode span]} (get-in a [:holds ticket])
        terminal? (#{:complete :failed} event)]
    (when-let [next (m/step a ticket (if terminal? :complete event))]
      (if (and terminal? (= :write mode))
        ;; A drained failure may have overwritten any subset. Never restore
        ;; the old stamp or publish a partially initialized result.
        (let [stamp (when (= event :complete) ticket)]
          (update next :bytes #(reduce (fn [v i] (assoc v i stamp)) % (apply range span))))
        next))))

(defn signal [s op event]
  (when-let [tickets (get-in s [:ops op])]
    (when-let [next (reduce (fn [state t] (or (change state (allocation-id t) #(finish % t event))
                                              (reduced nil)))
                            s tickets)]
      (if (#{:reject :complete :failed} event) (update next :ops dissoc op) next))))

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
            [done []] (get-in s [:ops op]))))
