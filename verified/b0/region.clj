(ns b0.region
  "Finite resource oracle above b0.resident. One serialized authority, one
   private arena. Nil refuses without changing the input state. Tokens are
   meaningful only against the latest committed state of their issuer."
  (:require [b0.resident :as r]))

;; Each lane reads old bytes before writing its whole interval once. External
;; operands are separate resident leases. Coordinates are absolute byte offsets.
(defn- span? [s]
  (and (vector? s) (= 2 (count s)) (every? integer? s)
       (<= 0 (first s) (second s))))

(defn- inside? [[a b] s]
  (and (span? s) (<= a (first s) (second s) b)))

(defn covers?
  "Exact partition. Disallow empty pieces, except that no pieces cover an
   empty domain. Accept arbitrary lane order."
  [[lo hi :as domain] spans]
  (and (span? domain)
       (every? #(and (inside? domain %) (apply < %)) spans)
       (loop [cursor lo more (seq (sort-by first spans))]
         (if-let [[a b] (first more)]
           (and (= a cursor) (recur b (next more)))
           (= cursor hi)))))

(defn independent?
  "Sufficient condition for arbitrary lane interleaving under the read-then-
   write contract. A refused plan may still run with a separate destination."
  [domain lanes]
  (and (vector? lanes)
       (every? (fn [{:keys [write old] :as lane}]
                 (and (map? lane) (= #{:write :old} (set (keys lane)))
                      (span? write) (vector? old) (every? #(inside? write %) old)))
               lanes)
       (covers? domain (map :write lanes))))

(defn- issue [s span]
  (let [cap (Object.)]
    [(assoc-in s [:rights cap] span) cap]))

(defn arena [size budget]
  (when (and (nat-int? size) (integer? budget) (<= size budget) (<= size Integer/MAX_VALUE))
    (issue {:memory (r/executor {:arena size}) :rights {} :busy {}} [0 size])))

(defn- consume [s cap] (update s :rights dissoc cap))

(defn move [s cap]
  (when-let [span (get-in s [:rights cap])]
    (issue (consume s cap) span)))

(defn split [s cap at]
  (when-let [[a b] (get-in s [:rights cap])]
    (when (and (integer? at) (< a at b))
      (let [[s left] (issue (consume s cap) [a at])
            [s right] (issue s [at b])]
        [s left right]))))

(defn join [s left right]
  (when-let [[a b] (get-in s [:rights left])]
    (when-let [[c d] (get-in s [:rights right])]
      (when (and (not= left right) (= b c))
        (issue (-> s (consume left) (consume right)) [a d])))))

(defn borrow [s cap span]
  (when-let [domain (get-in s [:rights cap])]
    (when (inside? domain span)
      (when-let [[m lease] (r/retain (:memory s) :arena span)]
        [(assoc s :memory m) lease]))))

(defn- live-lease? [s lease]
  (= :held (get-in s [:memory :allocations :arena :holds lease :phase])))

(defn fork [s lease]
  (when (live-lease? s lease)
    (when-let [[m sibling] (r/fork (:memory s) lease)]
      [(assoc s :memory m) sibling])))

(defn release [s lease]
  (when (live-lease? s lease)
    (when-let [m (r/release (:memory s) lease)] (assoc s :memory m))))

(defn reserve
  "Move exactly one destination right into an exclusive reservation. The
   old-value accesses are internal to it. An old-value read requires a
   defined version even when the write will cover the entire destination."
  [{:keys [memory] :as s} cap inputs lanes]
  (when-let [domain (get-in s [:rights cap])]
    (when (and (vector? inputs) (every? #(live-lease? s %) inputs)
               (independent? domain lanes)
               (every? #(r/retain memory :arena %) (mapcat :old lanes)))
      (when-let [[m op] (r/reserve memory inputs [[:arena domain]])]
        [(-> s (consume cap) (assoc :memory m) (assoc-in [:busy op] domain)) op]))))

(defn signal
  "Return [state fresh-right-or-nil published-lease-or-nil]. Only trusted
   completion evidence can retire submitted work. Rejection also rotates
   the token so copies of the original authority stay stale."
  [{:keys [memory] :as s} op event]
  (when-let [domain (get-in s [:busy op])]
    (when-let [[m outputs] (case event
                             :publish (r/publish memory op)
                             (:submit :uncertain :reject :failed :complete)
                             (when-let [m (r/signal memory op event)] [m nil])
                             nil)]
      (let [s (assoc s :memory m)]
        (if (contains? (:ops m) op)
          [s nil nil]
          (conj (issue (update s :busy dissoc op) domain) (first outputs)))))))

(defn close [s cap]
  (when (and (= #{cap} (set (keys (:rights s)))) (empty? (:busy s)))
    (when-let [m (r/close (:memory s) :arena)]
      (assoc (consume s cap) :memory m))))
