(ns d2.owner
  "Experimental interval owner. No native calls or callbacks inside transitions.
  Handles and operation tokens are local capabilities. Nil means refused.")

(defn- allocation [size generation]
  (when-not (and (integer? size) (<= 0 size Long/MAX_VALUE))
    (throw (ex-info "Invalid byte capacity" {:size size})))
  {:size size :generation generation :open? true :serial 0
   :runs (sorted-map 0 nil) :uses {}})

(defn owner [sizes]
  (atom {:memory (update-vals sizes #(allocation % 0)) :ops {} :leases {}}))

(defn- commit! [owner transition]
  (loop []
    (let [before @owner]
      (when-let [[after result] (transition before)]
        (if (compare-and-set! owner before after) result (recur))))))

(defn- at [runs offset] (val (first (rsubseq runs <= offset))))

(defn- initialized? [runs [lo hi]]
  (or (= lo hi)
      (and (at runs lo) (every? val (subseq runs > lo < hi)))))

(defn- replace-range [{:keys [runs size] :as a} [lo hi] stamp]
  (if (= lo hi) a
      (let [left (first (rsubseq runs < lo))
            right (when (< hi size) (at runs hi))
            trimmed (reduce dissoc runs (map key (subseq runs >= lo <= hi)))]
        (assoc a :runs
               (cond-> trimmed
                 (or (nil? left) (not= (val left) stamp)) (assoc lo stamp)
                 (and (< hi size) (not= stamp right)) (assoc hi right))))))

(defn- acquire [state token id [lo hi :as span] mode]
  (let [{:keys [size open? serial generation uses runs]} (get-in state [:memory id])]
    (when (and open? (vector? span) (= 2 (count span))
               (integer? lo) (integer? hi) (<= 0 lo hi size)
               (or (= mode :write) (initialized? runs span))
               (not-any? (fn [{[x y] :span other :mode}]
                           (and (or (= mode :write) (= other :write))
                                (< (max x lo) (min y hi))))
                         (vals uses)))
      (-> state
          (update-in [:memory id :serial] inc')
          (assoc-in [:memory id :uses token]
                    {:mode mode :span span :stamp [generation serial]})))))

(defn- retain [s id span]
  (let [t (Object.)]
    (when-let [held (acquire s t id span :lease)]
      [(assoc-in held [:leases t] [id span]) t])))

(defn retain! [o id span] (commit! o #(retain % id span)))

(defn fork! [o lease]
  (commit! o (fn [s] (when-let [[id span] (get-in s [:leases lease])]
                       (retain s id span)))))

(defn narrow!
  "Atomically exchange an existing lease for ordered disjoint subranges
  of that same version. An empty selection releases the parent."
  [o lease spans]
  (when (vector? spans)
    (commit! o
      (fn [s]
        (when-let [[id [lo hi]] (get-in s [:leases lease])]
          (loop [state (-> s (update :leases dissoc lease)
                           (update-in [:memory id :uses] dissoc lease))
                 remaining (seq spans) end lo tokens []]
            (if remaining
              (let [span (first remaining)]
                (when (and (vector? span) (= 2 (count span)) (every? integer? span)
                           (<= end (first span)) (< (first span) (second span))
                           (<= (second span) hi))
                  (when-let [[next-state token] (retain state id span)]
                    (recur next-state (next remaining) (second span) (conj tokens token)))))
              [state tokens])))))))

(defn release! [o lease]
  (commit! o (fn [s] (when-let [[id] (get-in s [:leases lease])]
                       [(-> s (update :leases dissoc lease)
                            (update-in [:memory id :uses] dissoc lease)) true]))))

(defn- matches? [s reads writes expected]
  (or (nil? expected)
      (and (= writes (:writes expected))
           (= (mapv (:leases s) reads) (:reads expected))
           (every? (fn [[id _]]
                     (let [{:keys [generation size]} (get-in s [:memory id])]
                       (= [generation size] (get-in expected [:roots id]))))
                   (concat (:reads expected) writes)))))

(defn reserve!
  "Optional fixed placement is checked in the same transaction as admission."
  ([o reads writes] (reserve! o reads writes nil))
  ([o reads writes expected]
   (let [requests (into (mapv #(vector :read %) reads) (map #(vector :write %) writes))]
     (when (seq requests)
       (commit! o
         (fn [s]
           (when (matches? s reads writes expected)
             (loop [state s todo (seq requests) accesses []]
               (if-let [[mode arg] (first todo)]
                 (let [[id span :as view] (if (= mode :read) (get-in s [:leases arg]) arg)
                       t (Object.)]
                   (when (and (vector? view) (= 2 (count view)))
                     (when-let [next-state (acquire state t id span mode)]
                       (recur next-state (next todo) (conj accesses [id t])))))
                 (let [op (Object.)]
                   [(assoc-in state [:ops op] {:phase :reserved :accesses accesses}) op]))))))))))

(defn- finish [s op accesses event]
  (reduce
   (fn [[state outputs] [id t]]
     (let [{:keys [mode span stamp]} (get-in state [:memory id :uses t])
           free (update-in state [:memory id :uses] dissoc t)]
       (if (or (= mode :read) (= event :reject))
         [free outputs]
         (let [written (update-in free [:memory id] replace-range span
                                  (when-not (= event :failed) stamp))]
           (if (= event :publish)
             (let [[held handle] (retain written id span)]
               (if held [held (conj outputs handle)] (reduced nil)))
             [written outputs])))))
   [(update s :ops dissoc op) []] accesses))

(defn signal!
  "Only the driver supplies completion evidence. :failed requires a drain.
  :publish returns owned leases in write order in the same commit."
  [o op event]
  (commit! o
    (fn [s]
      (when-let [{:keys [phase accesses]} (get-in s [:ops op])]
        (case event
          :submit (when (= phase :reserved) [(assoc-in s [:ops op :phase] :pending) true])
          :uncertain (when (#{:reserved :pending} phase)
                       [(assoc-in s [:ops op :phase] :unknown) true])
          :reject (when (= phase :reserved) (finish s op accesses event))
          (:complete :publish :failed) (when (#{:pending :unknown} phase)
                                         (finish s op accesses event))
          nil)))))

(defn close! [o id]
  (commit! o (fn [s] (let [{:keys [open? uses]} (get-in s [:memory id])]
                       (when (and open? (empty? uses))
                         [(assoc-in s [:memory id :open?] false) true])))))

(defn reopen! [o id]
  (commit! o (fn [s] (let [{:keys [open? size generation]} (get-in s [:memory id])]
                       (when (false? open?)
                         [(assoc-in s [:memory id] (allocation size (inc' generation))) true])))))

(defn invoke!
  "Synchronous driver boundary. Preparation cannot touch device contents.
  A submit or wait error is ambiguous. Only an explicit drained failure
  invalidates writes and retires the operation. No callback runs twice."
  ([o reads writes prepare! submit! await!] (invoke! o reads writes prepare! submit! await! nil))
  ([o reads writes prepare! submit! await! expected]
   (when-let [op (reserve! o reads writes expected)]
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
