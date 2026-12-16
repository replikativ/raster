(ns b0.model)

;; One owned allocation. Half-open byte spans conservatively include stride holes.
(defn overlap? [[a b] [c d]]
  (< (max a c) (min b d)))

(defn allocation [id size]
  {:id id :size size :generation 0 :next 0 :open? true :holds {}})

(defn reserve [{:keys [size open? generation next holds] :as state} mode [lo hi :as span]]
  (when (and open? (#{:read :write :lease} mode)
             (integer? lo) (integer? hi) (<= 0 lo hi size)
             (not-any? #(and (or (= mode :write) (= :write (:mode %)))
                             (overlap? span (:span %)))
                       (vals holds)))
    (let [ticket [(:id state) generation next]]
      [(-> state (update :next inc)
           (assoc-in [:holds ticket] {:mode mode :span span
                                      :phase (if (= mode :lease) :held :reserved)}))
       ticket])))

;; nil means refused. A completion is evidence for this exact ticket.
(def transitions
  {[:reserved :submit] :pending
   [:reserved :reject] :retire
   [:reserved :uncertain] :unknown
   [:pending :uncertain] :unknown
   [:unknown :complete] :retire
   [:pending :complete] :retire
   [:held :release] :retire})

(defn step [state ticket event]
  (let [path [:holds ticket :phase]]
    (when-let [phase (transitions [(get-in state path) event])]
      (if (= phase :retire)
        (update state :holds dissoc ticket)
        (assoc-in state path phase)))))

(defn close [state]
  (when (and (:open? state) (empty? (:holds state)))
    (assoc state :open? false)))

(defn reopen [state]
  (when-not (:open? state)
    (-> state (update :generation inc) (assoc :next 0 :open? true))))

;; Fixed registry, monotone revisions. Executable illustration only.
(defn stamp [{:keys [table body laws]}] (+' table body laws))

(defn specialize [world signature]
  (when-let [method (get (:methods world) signature (:default world))]
    {:registry (:registry world) :stamp (stamp world) :signature signature :method method}))

(defn reusable? [entry world signature]
  (and (some? entry) (identical? (:registry entry) (:registry world))
       (= (:signature entry) signature) (= (:stamp entry) (stamp world))))

;; One transfer between distinct allocations. This models the obligations of
;; a coordinator with a private destination, not a distributed atomic operation.
(defn transfer [source target epoch version span]
  (when-let [[src r] (when (not= (:id source) (:id target)) (reserve source :read span))]
    (when-let [[dst w] (reserve target :write span)]
      {:key [epoch version r w] :source (step src r :submit)
       :target (step dst w :submit) :ready? false})))

(defn signal [{:keys [key] :as op} observed endpoint event]
  (when (and (= observed key) (#{:source :target} endpoint)
             (#{:complete :uncertain} event))
    (let [[_ _ r w] key]
      (when-let [updated (step (endpoint op) (if (= endpoint :source) r w) event)]
        (cond-> (assoc op endpoint updated)
          (and (= endpoint :target) (= event :complete)) (assoc :ready? true))))))
