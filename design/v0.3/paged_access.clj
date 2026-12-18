(ns paged-access
  "Specialize a fixed paged append followed by causal reads. The caller owns
  the live prospective lease and the reservation through completion.")

(defn- check [ok reason]
  (when-not ok (throw (ex-info "Invalid paged invocation" {:declined reason}))))

(defn- positive [x] (and (pos-int? x) (<= x Integer/MAX_VALUE)))

(defn- lane
  [{:keys [page-size physical-pages pages-per-sequence rows]}
   {:keys [route position reservation continuation-id]}]
  (let [{:keys [pages token-count start-position]} route
        before (:expected-token-count reservation)]
    (check (and (some? continuation-id) (= continuation-id (:continuation-id route))
                (nat-int? before) (= rows (:token-count reservation))
                (positive token-count) (= (+' before rows) token-count)
                (nat-int? start-position) (nat-int? position)
                (= position (+' start-position before))
                (<= (+' position (dec rows)) Integer/MAX_VALUE)) :position)
    (check (and (vector? pages) (= (count pages) (inc (quot (dec token-count) page-size)))
                (<= (count pages) pages-per-sequence)
                (every? #(and (nat-int? %) (< % physical-pages)) pages)
                (= (count pages) (count (distinct pages)))) :pages)
    (let [slots (mapv (fn [t] (let [p (quot t page-size)]
                                {:logical-page p :physical-page (pages p)
                                 :page-offset (rem t page-size)}))
                      (range before token-count))]
      ;; Decode reads the first slot directly, while bulk prefill uses :slots.
      (check (and (= slots (:slots reservation))
                  (= (first slots) (select-keys reservation [:logical-page :physical-page :page-offset])))
             :reservation)
      {:slots (mapv #(+ (* page-size (:physical-page %)) (:page-offset %)) slots)
       :positions (vec (range position (+ position rows)))
       :pages pages :length token-count :start start-position
       :prefix before :written-pages (set (map :physical-page slots))})))

(defn- merge-adjacent
  "Join spans, in order, where one ends exactly where the next begins."
  [spans]
  (reduce (fn [acc [lo hi]]
            (let [[plo phi] (peek acc)]
              (if (= phi lo) (conj (pop acc) [plo hi]) (conj acc [lo hi]))))
          [] spans))

(defn runs
  "The physical rows [lo hi) of a route's first `used` tokens, as maximal
  physically contiguous runs in logical order. This is the canonical
  partition: derived reads use it, and the pool holds one lease per run
  and root, so every derived read names a held lease exactly."
  [page-size pages used]
  (merge-adjacent (for [[i page] (map-indexed vector pages)
                        :let [n (min page-size (- used (* i page-size)))]
                        :when (pos? n)]
                    [(* page page-size) (+ (* page page-size) n)])))

(defn- intervals
  "Reads are the canonical runs of the rows before this submission. Writes
  are the appended rows, joined where pages are physically contiguous. An
  appended row is a write even when the subsequent attention operation
  reads it within this submission."
  [page-size {:keys [pages prefix length]}]
  (concat (for [span (runs page-size pages prefix)] [:reads span])
          (for [span (merge-adjacent
                      (for [[i page] (map-indexed vector pages)
                            :let [base (* page page-size) logical (* i page-size)
                                  used (min page-size (- length logical))
                                  old (max 0 (min used (- prefix logical)))]
                            :when (< old used)]
                        [(+ base old) (+ base used)]))]
            [:writes span])))

(defn specialize
  "A fixed lane vector contains nil for inactive decode lanes. A prefill
  tile uses one active lane with multiple rows. Slabs map root IDs to
  [allocation-generation bytes-per-token] for every participating layer."
  [{:keys [page-size physical-pages pages-per-sequence batch rows slabs] :as geometry} lanes]
  (check (and (every? positive [page-size physical-pages pages-per-sequence batch rows])
              (or (= batch 1) (= rows 1))
              (<= (*' physical-pages page-size) Integer/MAX_VALUE)
              (<= (*' batch pages-per-sequence) Integer/MAX_VALUE)
              (map? slabs) (seq slabs)
              (every? (fn [[id entry]]
                        (and (some? id) (vector? entry) (= 2 (count entry))
                             (nat-int? (first entry)) (positive (second entry)))) slabs)) :geometry)
  (check (and (vector? lanes) (= batch (count lanes))
              (every? #(or (nil? %) (map? %)) lanes)
              (some some? lanes)
              (apply distinct? (map :continuation-id (remove nil? lanes)))) :lanes)
  (let [active (mapv #(when % (lane geometry %)) lanes)
        counts (frequencies (mapcat :pages active))
        _ (check (every? #(= 1 (counts %)) (mapcat :written-pages active)) :shared-write)
        table (fn [item] (let [pages (vec (:pages item))]
                           (into pages (repeat (- pages-per-sequence (count pages)) -1))))
        spans (group-by first (mapcat #(intervals page-size %) (remove nil? active)))
        expand (fn [mode]
                 (vec (for [[root [_ width]] slabs
                            [lo hi] (distinct (map second (spans mode)))]
                        [root [(* width lo) (* width hi)]])))]
    {:descriptor {:slots (vec (mapcat #(or (:slots %) [-1]) active))
                  :positions (vec (mapcat #(or (:positions %) [0]) active))
                  :row-offsets (vec (range 0 (inc (* batch rows)) rows))
                  :page-table (vec (mapcat table active))
                  :lengths (mapv #(get % :length 0) active)
                  :start-positions (mapv #(get % :start 0) active)}
     :roots (update-vals slabs (fn [[generation width]]
                                 [generation (* width page-size physical-pages)]))
     :reads (expand :reads) :writes (expand :writes)}))

(defn materialize
  "Only use under a pinned snapshot. Recompute before creating fresh
  transport arrays. The returned placement is suitable for D2 admission."
  [geometry lanes candidate]
  (let [current (specialize geometry lanes)]
    (check (= current candidate) :stale)
    {:uploads (update-vals (:descriptor current) int-array)
     :placement (dissoc current :descriptor)}))
