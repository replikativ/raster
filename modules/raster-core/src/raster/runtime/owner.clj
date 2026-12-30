(ns raster.runtime.owner
  "Who may read or write which bytes of which root, now. A root is a buffer on
  a device or a stretch of memory outside the heap; the owner knows its name and
  capacity, never its address. No native calls or callbacks inside transitions.
  Handles and operation tokens are local capabilities of type Token. Nil
  means refused, including for malformed input.

  Runs map a start offset to the version of the bytes from there. A version
  is nil, an owned write {:write [id generation serial] :offset k} or
  imported content {:content cid :offset k}, where byte p of a run starting
  at s has offset k + p - s. Versions are positional, so a copy of part of
  a write keeps the identity of each byte. Copies carry versions to their
  destination. See
  design/v0.3/resident-model.md and external-memory.md, and the oracle
  b0.resident in verified/.")

(deftype Token [])

(defn- token? [x] (instance? Token x))

(defn- allocation [size generation]
  (when-not (nat-int? size)
    (throw (ex-info "Invalid byte capacity" {:size size})))
  {:size size :generation generation :open? true :serial 0
   :origin :owned :runs (sorted-map 0 nil) :uses {} :writes (sorted-map) :shared (sorted-map 0 0)})

(defn owner
  "A new owner over {id capacity}. Invalid configuration throws, like the
  oracle's executor."
  [sizes]
  (when-not (and (map? sizes) (not (sorted? sizes)) (every? nat-int? (vals sizes)))
    (throw (ex-info "Invalid capacities" {:sizes sizes})))
  (atom {:memory (update-vals sizes #(allocation % 0)) :ops {} :leases {}}))

(defn- commit! [owner transition]
  (loop []
    (let [before @owner]
      (when-let [[after result] (transition before)]
        (if (compare-and-set! owner before after) result (recur))))))

;; Versions

(declare parse-span)

(defn- shift [v d] (if (map? v) (update v :offset + d) v))

(defn- value-at [runs p]
  (let [[s v] (first (rsubseq runs <= p))] (shift v (- p s))))

(defn stamp-at
  "The version of byte p in the oracle's per-byte notation. runs come from
  the owner's own state; this is a test helper."
  [runs p]
  (when (nat-int? p)
   (let [v (value-at runs p)]
    (cond (contains? v :content) [:content (:content v) (:offset v)]
          (contains? v :write) [:write (:write v) (:offset v)]
          :else v))))

(defn- pieces
  "The versions of [lo hi) as offsets relative to lo."
  [runs [lo hi]]
  (if (= lo hi) []
      (into [[0 (value-at runs lo)]] (for [[s v] (subseq runs > lo < hi)] [(- s lo) v]))))

(defn versions
  "The versions of [lo hi) of a root, relative to lo. Equal versions imply
  equal bytes, because every write gets a fresh ticket and content
  versions name immutable bytes."
  [o id span]
  (when-let [[_ hi :as span] (parse-span span)]
    (let [{:keys [runs size]} (get-in @o [:memory id])]
      (when (and runs (<= hi size)) (pieces runs span)))))

(defn- initialized? [runs span]
  (every? (comp some? second) (pieces runs span)))

(defn- put
  "Replace [lo hi) by one version starting at lo. Coalesce continuations."
  [runs size [lo hi] value]
  (if (= lo hi) runs
      (let [left (first (rsubseq runs < lo))
            right (when (< hi size) (value-at runs hi))
            trimmed (reduce dissoc runs (map key (subseq runs >= lo <= hi)))]
        (cond-> trimmed
          (or (nil? left) (not= (shift (val left) (- lo (key left))) value)) (assoc lo value)
          (and (< hi size) (not= (shift value (- hi lo)) right)) (assoc hi right)))))

(defn- put-pieces [runs size [lo hi] parts]
  (reduce (fn [runs [[off v] [next]]]
            (put runs size [(+ lo off) (+ lo (or next (- hi lo)))] v))
          runs (map vector parts (concat (rest parts) [nil]))))

;; Uses
;;
;; Uses are indexed so admission does not scan them. Nonempty write spans
;; are pairwise disjoint, so a sorted map from start to end finds an overlap
;; from the last start below hi. Read and lease spans may overlap each other,
;; so they are kept as coverage counts in coalesced runs, like versions.
;; Empty spans never conflict and are not indexed.

(defn- at [runs p] (val (first (rsubseq runs <= p))))

(defn- cover [runs [lo hi] d]
  (if (= lo hi) runs
      (let [split (-> runs (assoc lo (at runs lo)) (assoc hi (at runs hi)))
            bumped (reduce (fn [m [k v]] (assoc m k (+ v d))) split (subseq split >= lo < hi))
            merge-at (fn [m p] (if-let [[_ v] (first (rsubseq m < p))] (if (= v (m p)) (dissoc m p) m) m))]
        (-> bumped (merge-at hi) (merge-at lo)))))

(defn- covered? [runs [lo hi]]
  (or (pos? (at runs lo)) (some (comp pos? val) (subseq runs > lo < hi))))

(defn- written? [writes [lo hi]]
  (when-let [[_ end] (first (rsubseq writes < hi))] (> end lo)))

(defn- conflict? [{:keys [writes shared]} [lo hi :as span] mode]
  (and (< lo hi)
       (or (written? writes span) (and (= mode :write) (covered? shared span)))))

(defn- add-use [state id token {:keys [mode span] :as use}]
  (let [[lo hi] span]
    (update-in state [:memory id]
               #(cond-> (assoc-in % [:uses token] use)
                  (and (= mode :write) (< lo hi)) (update :writes assoc lo hi)
                  (not= mode :write) (update :shared cover span 1)))))

(defn- drop-use [state id token]
  (if-let [{:keys [mode span]} (get-in state [:memory id :uses token])]
    (update-in state [:memory id]
               #(cond-> (update % :uses dissoc token)
                  (and (= mode :write) (< (first span) (second span))) (update :writes dissoc (first span))
                  (not= mode :write) (update :shared cover span -1)))
    state))

(defn- acquire
  "span is a parsed [lo hi] of longs with 0 <= lo <= hi."
  [state token id [lo hi :as span] mode]
  (let [{:keys [size open? serial generation runs] :as a} (get-in state [:memory id])]
    (when (and open? (<= hi size)
               (not (and (= mode :write) (= :sealed (:origin a))))
               (or (= mode :write) (initialized? runs span))
               (not (conflict? a span mode)))
      (-> state
          (update-in [:memory id :serial] inc')
          (add-use id token {:mode mode :span span :stamp [id generation serial]})))))

;; Requests
;;
;; Every caller input is parsed once, before the transaction and outside its
;; retry loop, into fresh data rebuilt from scalar fields. Transitions see
;; only parsed requests, so validation, placement and admission agree on one
;; request, and no caller code runs inside a transaction. Handles must be
;; Tokens before any lookup. Spans are fixed-precision [lo hi] with
;; 0 <= lo <= hi, so width arithmetic cannot overflow. Sorted maps are
;; refused, since keyword lookup in them can throw. Root IDs are values.

(defn- index [x] (when (int? x) (long x)))

(defn- parse-span [x]
  (when (vector? x)
    (let [n (count x)]
      (when (= 2 n)
        (let [lo (index (nth x 0)) hi (index (nth x 1))]
          (when (and lo hi (<= 0 lo hi)) [lo hi]))))))

(defn- plain-map? [m] (and (map? m) (not (sorted? m))))

(defn- ordered
  "Parse an ordered caller collection once: nil, sequential or an eduction."
  [f xs]
  (when (or (nil? xs) (sequential? xs) (instance? clojure.core.Eduction xs))
    (let [v (mapv f xs)] (when (every? some? v) v))))

(defn- read-request
  "A lease token, or {:lease t :span [lo hi]} for a subspan of it."
  [r]
  (cond (token? r) {:lease r}
        (and (plain-map? r) (= 2 (count r)) (contains? r :lease) (contains? r :span))
        (let [t (get r :lease) span (parse-span (get r :span))]
          (when (and (token? t) span) {:lease t :span span}))))

(defn- place-request
  "[id span], or [id span k] for a copy of the k-th read."
  [w]
  (when (vector? w)
    (let [n (count w)]
      (when (#{2 3} n)
        (let [id (nth w 0) span (parse-span (nth w 1)) k (when (= 3 n) (index (nth w 2)))]
          (when (and span (or (= 2 n) (and k (<= 0 k))))
            (if k [id span k] [id span])))))))

(defn- write-request
  "A place, or {:update t} for the span of the lease t, which the write uses up."
  [w]
  (if (plain-map? w)
    (let [t (get w :update)] (when (and (= 1 (count w)) (token? t)) {:update t}))
    (place-request w)))

(defn- view-request [v]
  (when (vector? v)
    (let [n (count v)]
      (when (= 2 n)
        (when-let [span (parse-span (nth v 1))] [(nth v 0) span])))))

(defn- roots-request
  "{id [generation size]} rebuilt from scalars."
  [roots]
  (when (plain-map? roots)
    (let [parsed (mapv (fn [[id d]]
                         (when (vector? d)
                           (let [n (count d)]
                             (when (= 2 n)
                               (let [g (index (nth d 0)) size (index (nth d 1))]
                                 (when (and g size) [id [g size]]))))))
                       roots)]
      (when (every? some? parsed) (into {} parsed)))))

(defn- request [reads writes expected]
  (let [rs (ordered read-request reads)
        ws (ordered write-request writes)
        placement (when (plain-map? expected)
                    (let [er (ordered view-request (get expected :reads))
                          ew (ordered place-request (get expected :writes))
                          roots (roots-request (get expected :roots))]
                      (when (and er ew roots)
                        {:reads er :writes ew :roots roots})))]
    (when (and rs ws (or (nil? expected) placement))
      {:reads rs :writes ws :expected placement})))

(defn- retain [s id span]
  (let [t (Token.)]
    (when-let [held (acquire s t id span :lease)]
      [(assoc-in held [:leases t] [id span]) t])))

(defn retain! [o id span]
  (when-let [span (parse-span span)] (commit! o #(retain % id span))))

(defn retain-all!
  "Retain several [id span] views in one transaction: all leases, in
  order, or none."
  [o views]
  (when-let [views (ordered view-request views)]
   (commit! o (fn [s]
               (loop [s s vs (seq views) out []]
                 (if-let [[id span] (first vs)]
                   (when-let [[s t] (retain s id span)] (recur s (next vs) (conj out t)))
                   [s out]))))))

(defn holds?
  "Whether the lease is held, so that its holder may read its bytes."
  [o lease]
  (contains? (:leases @o) lease))

(defn placement
  "Snapshot the generation and capacity of each named open root. Nil if
  any is unavailable. This grants no access. Pass the snapshot as :roots
  in the expected placement of reserve! to detect reuse before admission."
  [o ids]
  (when (or (sequential? ids) (set? ids))
    (let [memory (:memory @o)]
      (reduce (fn [out id]
                (let [{:keys [open? generation size]} (memory id)]
                  (if open? (assoc out id [generation size]) (reduced nil))))
              {} ids))))

(defn fork! [o lease]
  (when (token? lease)
   (commit! o (fn [s] (when-let [[id span] (get-in s [:leases lease])]
                       (retain s id span))))))

(defn narrow!
  "Atomically exchange an existing lease for ordered disjoint subranges
  of that same version. An empty selection releases the parent."
  [o lease spans]
  (when-let [spans (when (and (token? lease) (vector? spans)) (ordered parse-span spans))]
    (commit! o
      (fn [s]
        (when-let [[id [lo hi]] (get-in s [:leases lease])]
          (loop [state (-> s (update :leases dissoc lease) (drop-use id lease))
                 remaining (seq spans) end lo tokens []]
            (if remaining
              (let [span (first remaining)]
                (when (and (<= end (first span)) (< (first span) (second span))
                           (<= (second span) hi))
                  (when-let [[next-state token] (retain state id span)]
                    (recur next-state (next remaining) (second span) (conj tokens token)))))
              [state tokens])))))))

(defn release! [o lease]
  (when (token? lease)
    (commit! o (fn [s] (when-let [[id] (get-in s [:leases lease])]
                         [(-> s (update :leases dissoc lease) (drop-use id lease)) true])))))

(defn release-all!
  "Release several leases in one transaction: all, or none if any is stale."
  [o leases]
  (when-let [leases (ordered #(when (token? %) %) leases)]
   (commit! o (fn [s]
               (when (and (every? #(get-in s [:leases %]) leases) (apply distinct? nil leases))
                 [(reduce (fn [s l] (let [[id] (get-in s [:leases l])]
                                      (-> s (update :leases dissoc l) (drop-use id l))))
                          s leases)
                  true])))))

(defn- width [[lo hi]] (- hi lo))

(defn- read-view
  "A read is a lease token, for its whole span, or {:lease t :span s} for a
  subspan of it. The lease pins the version; the read is the range one
  operation accesses. Nil if the lease is stale or s leaves it."
  [s {:keys [lease span]}]
  (when-let [[id [hlo hhi] :as view] (get-in s [:leases lease])]
    (if span
      (let [[lo hi] span] (when (<= hlo lo hi hhi) [id span]))
      view)))

(defn- matches? [s views writes expected]
  (or (nil? expected)
      (and (= writes (:writes expected))
           (= views (:reads expected))
           (every? (fn [[id _]]
                     (let [{:keys [generation size]} (get-in s [:memory id])]
                       (= [generation size] (get-in expected [:roots id]))))
                   (concat views writes)))))

(defn- use-up
  "The state without the leases that the writes update, those writes as places,
  and the leases with their views. Nil if one of them is stale."
  [s writes]
  (reduce (fn [[s places used] {t :update :as w}]
            (if-not t
              [s (conj places w) used]
              (if-let [[id span :as view] (get-in s [:leases t])]
                [(-> s (update :leases dissoc t) (drop-use id t)) (conj places [id span]) (assoc used t view)]
                (reduced nil))))
          [s [] {}] writes))

(defn- reserve-places
  [s views {:keys [writes expected]} extra]
  ;; Views are resolved once per attempt; placement and admission share them.
  (let [requests (into (mapv #(vector :read %) views) (map #(vector :write %) writes))
        source (fn [k] (get views k))]
    (when (and (seq requests) (every? some? views) (matches? s views writes expected)
               (every? (fn [[_ span k :as w]]
                         (or (= 2 (count w))
                             (and (< k (count views))
                                  (= (width span) (width (second (source k)))))))
                       writes))
      (loop [state s todo (seq requests) accesses [] copies {}]
        (if-let [[mode arg] (first todo)]
          (let [[id span k] arg
                t (Token.)]
            (when-let [next-state (acquire state t id span mode)]
              (recur next-state (next todo) (conj accesses [id t])
                     (if k
                       (let [[sid sspan] (source k)]
                         ;; Capture the source versions at admission.
                         (assoc copies t (pieces (get-in s [:memory sid :runs]) sspan)))
                       copies))))
          (let [op (Token.)]
            [(assoc-in state [:ops op] (merge {:phase :reserved :accesses accesses :copies copies} extra))
             op]))))))

(defn- reserve [s {:keys [reads writes] :as req} extra]
  (let [views (mapv #(read-view s %) reads)]
    (when-let [[s places used] (use-up s writes)]
      (reserve-places s views (assoc req :writes places) (cond-> extra (seq used) (assoc :used used))))))

(defn reserve!
  "Optional fixed placement is checked in the same transaction as admission.
  A write [id span k] copies the k-th read and inherits its versions. A write
  {:update t} replaces what the lease t holds, and may read it first: an update
  in place. It uses the lease up. Any other lease or read of those bytes
  refuses it. If the operation is rejected the lease is back."
  ([o reads writes] (reserve! o reads writes nil))
  ([o reads writes expected]
   (when-let [req (request reads writes expected)]
     (commit! o #(reserve % req {})))))

(defn persist!
  "Request durability of a leased range of a writable persistent root."
  [o lease]
  (when (token? lease)
   (commit! o (fn [s]
               (when-let [[id] (get-in s [:leases lease])]
                 (when (= :persistent (get-in s [:memory id :origin]))
                   (reserve s {:reads [{:lease lease}] :writes []} {:persist true})))))))

(defn- finish [s op accesses copies persist event]
  (reduce
   (fn [[state outputs] [id t]]
     (let [{:keys [mode span stamp]} (get-in state [:memory id :uses t])
           {:keys [runs size]} (get-in state [:memory id])
           free (drop-use state id t)]
       (cond
         (= event :reject) [free outputs]
         (= mode :read)
         [(cond-> free
            (and persist (#{:complete :publish} event))
            (update-in [:memory id :durable] put-pieces size span (pieces runs span)))
          outputs]
         :else
         (let [written (update-in free [:memory id :runs]
                                  (fn [runs]
                                    (cond (= event :failed) (put runs size span nil)
                                          (copies t) (put-pieces runs size span (copies t))
                                          :else (put runs size span {:write stamp :offset 0}))))]
           (if (= event :publish)
             (let [[held handle] (retain written id span)]
               (if held [held (conj outputs handle)] (reduced nil)))
             [written outputs])))))
   [(update s :ops dissoc op) []] accesses))

(defn- give-back
  "The state with the leases that a rejected operation had used up."
  [s used]
  (reduce-kv (fn [s t [id span]]
               (let [{:keys [generation serial]} (get-in s [:memory id])]
                 (-> s (assoc-in [:leases t] [id span])
                     (add-use id t {:mode :lease :span span :stamp [id generation serial]}))))
             s used))

(defn- reads-done [s op {:keys [phase accesses persist]}]
  (let [read? (fn [[id t]] (= :read (get-in s [:memory id :uses t :mode])))
        reads (filter read? accesses)
        left (vec (remove read? accesses))]
    (when (and (#{:pending :unknown} phase) (seq reads) (not persist))
      [(cond-> (reduce (fn [st [id t]] (drop-use st id t)) s reads)
         (seq left) (assoc-in [:ops op :accesses] left)
         (empty? left) (update :ops dissoc op))
       true])))

(defn signal!
  "Only the driver supplies completion evidence. :failed requires a drain.
  :publish returns owned leases in write order in the same commit.
  :reads-done retires the reads of a submitted operation early."
  [o op event]
  (when (and (token? op) (keyword? event))
   (commit! o
    (fn [s]
      (when-let [{:keys [phase accesses copies persist used] :as entry} (get-in s [:ops op])]
        (case event
          :submit (when (= phase :reserved) [(assoc-in s [:ops op :phase] :pending) true])
          :uncertain (when (#{:reserved :pending} phase)
                       [(assoc-in s [:ops op :phase] :unknown) true])
          :reads-done (reads-done s op entry)
          :reject (when (= phase :reserved)
                    (update (finish s op accesses copies persist event) 0 give-back used))
          (:complete :publish :failed) (when (#{:pending :unknown} phase)
                                         (finish s op accesses copies persist event))
          nil))))))

(defn close! [o id]
  (commit! o (fn [s] (let [{:keys [open? uses]} (get-in s [:memory id])]
                       (when (and open? (empty? uses))
                         [(assoc-in s [:memory id :open?] false) true])))))

(defn reopen!
  "Recycle volatile owned storage. External roots return through attach!."
  [o id]
  (commit! o (fn [s] (let [{:keys [open? size generation origin]} (get-in s [:memory id])]
                       (when (and (false? open?) (= :owned origin))
                         [(assoc-in s [:memory id] (allocation size (inc' generation))) true])))))

(defn attach!
  "Open a root with a declared origin, as b0.resident/attach."
  [o id size descriptor]
  (when (and (nat-int? size) (plain-map? descriptor))
   (let [kind (get descriptor :kind) content (get descriptor :content)]
    (when (and (keyword? kind) (#{:owned :sealed :persistent} kind)
               (or (not= kind :sealed) (some? content)))
     (commit! o
    (fn [s]
      (let [old (get-in s [:memory id])]
        (when (and (#{:owned :sealed :persistent} kind)
                   (or (not= kind :sealed) (some? content))
                   (or (nil? old)
                       (and (false? (:open? old)) (= size (:size old)) (= kind (:origin old))
                            (or (not= kind :sealed) (= content (:sealed old))))))
          (let [base (allocation size (if old (inc' (:generation old)) 0))
                sealed (sorted-map 0 {:content content :offset 0})]
            [(assoc-in s [:memory id]
                       (case kind
                         :owned base
                         :sealed (assoc base :origin :sealed :sealed content :runs sealed :durable sealed)
                         :persistent (if old
                                       (assoc base :origin :persistent :runs (:runs old) :durable (:durable old))
                                       (assoc base :origin :persistent :durable (sorted-map 0 nil)))))
             true])))))))))

(defn seal!
  "Freeze a fully durable persistent root under a content identity."
  [o id cid]
  (commit! o
    (fn [s]
      (let [{:keys [open? uses runs durable origin size]} (get-in s [:memory id])]
        (when (and open? (= :persistent origin) (empty? uses) (some? cid)
                   (initialized? runs [0 size]) (= runs durable))
          (let [c (sorted-map 0 {:content cid :offset 0})]
            [(update-in s [:memory id] assoc :origin :sealed :sealed cid :runs c :durable c) true]))))))

(defn- dirty
  "Spans where runs and durable differ, plus outstanding write spans. Both
  maps continue versions between their change points, so equality at a
  segment's start holds for the whole segment."
  [{:keys [runs durable size writes]}]
  (let [points (vec (into (sorted-set size) (filter #(< % size)) (concat (keys runs) (keys durable))))]
    (concat (for [[p q] (partition 2 1 points)
                  :when (not= (value-at runs p) (value-at durable p))]
              [p q])
            (map vec writes))))

(defn recover
  "A new owner after a process restart. A byte keeps its durable version
  only if nothing wrote it since it became durable. Writeback may already
  have stored a later or partial write, so any other byte of a persistent
  root becomes unknown, in both views. Volatile contents are lost. o must
  be an owner."
  [o]
  (atom (-> @o
            (assoc :ops {} :leases {})
            (update :memory update-vals
                    (fn [{:keys [durable size] :as a}]
                      (let [kept (if durable
                                   (reduce #(put %1 size %2 nil) durable (dirty a))
                                   (sorted-map 0 nil))]
                        (cond-> (assoc a :uses {} :writes (sorted-map) :shared (sorted-map 0 0) :open? false
                                       :runs kept)
                          durable (assoc :durable kept))))))))

(defn invoke!
  "Synchronous driver boundary. Preparation cannot touch device contents.
  A submit or wait error is ambiguous. Only an explicit drained failure
  invalidates writes and retires the operation. No callback runs twice."
  ([o reads writes prepare! submit! await!] (invoke! o reads writes prepare! submit! await! nil))
  ([o reads writes prepare! submit! await! expected]
   ;; Callbacks must accept the arity they are called with (precondition).
   (when-let [op (and (ifn? prepare!) (ifn? submit!) (ifn? await!)
                      (reserve! o reads writes expected))]
     (let [prepared (try (prepare!)
                         (catch Throwable e (signal! o op :reject) (throw e)))
           result (try
                    (let [event (submit! prepared)]
                      (signal! o op :submit)
                      (case (await! event)
                        :success :publish
                        :drained-failure :failed))
                    (catch Throwable e
                      (signal! o op :uncertain)
                      (throw (ex-info "Completion unknown" {:op op} e))))]
       (let [outputs (signal! o op result)]
         (when (= :failed result)
           (throw (ex-info "Drained driver failure" {:reason :failed})))
         outputs)))))
