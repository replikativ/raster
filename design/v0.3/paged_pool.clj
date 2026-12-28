(ns paged-pool
  "Application stand-in for pretrained-rstr's page pool. It owns page choice,
  copy-on-write, prospective routes, commit and rollback. Raster only checks
  the access set and completion. Single caller."
  (:require [raster.runtime.owner :as mem]
            [paged-access :as access]
            [paged-device :as pd]))

(defn- check [ok reason]
  (when-not ok (throw (ex-info "Invalid page pool operation" {:declined reason}))))

;; A route holds one lease per root and canonical run (paged-access/runs) of
;; its used rows, as {[root span] lease}. Every change of pages or tokens
;; goes through settle, so derived reads always name held leases exactly.

(defn make [physical-pages]
  (atom {:free (apply sorted-set (range physical-pages)) :refs {} :routes {}
         :resident {} :holders {}}))

(defn- roots [{:keys [config]}]
  (for [l (range (:layers config)) kind [:k :v]] (pd/root kind l)))

(defn- page-bytes [{:keys [config]}] (* 4 (:d config) (:page-size config)))

(defn views
  "The [root span] of every lease a route over `pages` with n used tokens
  holds."
  [{:keys [config] :as ctx} pages n]
  (let [row (* 4 (:d config))]
    (set (for [root (roots ctx) [lo hi] (access/runs (:page-size config) pages n)]
           [root [(* lo row) (* hi row)]]))))

(defn- union
  "Per root, the union of spans as sorted disjoint intervals."
  [views]
  (update-vals (group-by first views)
               (fn [vs] (reduce (fn [acc [lo hi]]
                                  (let [[plo phi] (peek acc)]
                                    (if (and phi (<= lo phi)) (conj (pop acc) [plo (max phi hi)]) (conj acc [lo hi]))))
                                [] (sort (map second vs))))))

(defn covers?
  "Does the union of `views` contain every span of `targets`?"
  [views targets]
  (let [u (union views)]
    (every? (fn [[root [lo hi]]] (some (fn [[a b]] (<= a lo hi b)) (u root))) targets)))

(defn- settle
  "Hold exactly the leases of a route over `pages` with n tokens. `held`
  ([[root span] lease]) passes to the route. Every run must lie in the
  union of held spans and `known`, spans whose content the caller has
  established otherwise. Missing runs are retained in one transaction while
  everything held is still held, so they read the same versions. Then the
  rest is released. Refused before any change unless covered."
  [{:keys [owner] :as ctx} pages n held known]
  (let [target (views ctx pages n)
        kept (reduce (fn [m [view t]] (if (and (target view) (not (m view))) (assoc m view t) m)) {} held)
        extra (vec (for [[view t] held :when (not (identical? t (kept view)))] t))
        missing (vec (remove kept target))]
    (check (covers? (concat (map first held) known) target) :coverage)
    (let [ts (if (seq missing) (or (mem/retain-all! owner missing) (check false :retain)) [])]
      (check (mem/release-all! owner extra) :release)
      (into kept (map vector missing ts)))))

(defn tokens [p id] (get-in @p [:routes id :tokens]))

(defn allocate! [p id start]
  (check (and (nat-int? start) (not (get-in @p [:routes id]))) :allocate)
  (swap! p assoc-in [:routes id] {:pages [] :tokens [] :start start :leases {}}))

(defn fork!
  "Share every page. Leases are forked, so the source can be dropped first."
  [p {:keys [owner]} src dst]
  (let [r (get-in @p [:routes src])]
    (check (and r (not (get-in @p [:routes dst]))) :fork)
    (let [leases (update-vals (:leases r) #(mem/fork! owner %))]
      (check (every? some? (vals leases)) :stale)
      (swap! p (fn [s] (-> s (assoc-in [:routes dst] (assoc r :leases leases))
                           (update :refs #(reduce (fn [m pg] (update m pg inc)) % (:pages r)))))))))

(defn- free-pages!
  "Return unreferenced pages and poison them so stale reads stay detectable."
  [p ctx pages]
  (doseq [page pages id (roots ctx)
          :let [lo (* page (page-bytes ctx))]]
    (pd/poison! ctx id [lo (+ lo (page-bytes ctx))]))
  (swap! p (fn [s] (-> s (update :free into pages) (update :resident #(apply dissoc % pages))))))

(defn drop! [p {:keys [owner] :as ctx} id]
  (let [{:keys [pages leases] :as r} (get-in @p [:routes id])]
    (check r :drop)
    (check (mem/release-all! owner (vec (vals leases))) :release)
    (let [refs (reduce (fn [m pg] (update m pg dec)) (:refs @p) pages)
          freed (filterv #(zero? (refs %)) (distinct pages))]
      (swap! p (fn [s] (-> s (update :routes dissoc id) (assoc :refs (apply dissoc refs freed)))))
      (free-pages! p ctx freed)
      freed)))

(defn- free-runs
  "Maximal runs of consecutive free pages, as [start length]."
  [free]
  (reduce (fn [acc pg]
            (let [[start n] (peek acc)]
              (if (and start (= pg (+ start n))) (conj (pop acc) [start (inc n)]) (conj acc [pg 1]))))
          [] free))

(defn- tails
  "Pages a route may grow from: every route's last page."
  [s]
  (set (keep (comp peek :pages) (vals (:routes s)))))

(defn choose
  "Page choice only: n free pages for one route, as few runs as possible,
  since a route holds one lease per run and root. `after` is the page the
  route continues from, if any. A request continues that run first. The rest
  fits the smallest free run that holds it whole. When none does, it fills
  the largest run and repeats. An append (`grow?`) also needs room after
  it, so it starts the largest free run instead, or that run's middle when
  another route's last page could grow into its start."
  [s n after grow?]
  (check (<= n (count (:free s))) :capacity)
  (loop [n n free (:free s) after after out []]
    (if (zero? n)
      out
      (let [runs (free-runs free)
            [start len] (or (when (and after (contains? free (inc after)))
                              [(inc after) (count (take-while free (iterate inc (inc after))))])
                            (if grow?
                              (let [[start len :as r] (apply max-key second (reverse runs))]
                                (if (and (contains? (tails s) (dec start)) (> len 1))
                                  [(+ start (quot len 2)) (- len (quot len 2))]
                                  r))
                              (or (first (sort-by second (filter #(<= n (second %)) runs)))
                                  (apply max-key second (reverse runs)))))
            k (min n len)
            pgs (range start (+ start k))]
        (recur (- n k) (reduce disj free pgs) (last pgs) (into out pgs))))))

(defn- take-chosen!
  "Remove chosen pages from the free set. Nothing is published yet."
  [p n after grow?]
  (let [pages (choose @p n after grow?)]
    (swap! p update :free #(reduce disj % pages))
    pages))

(defn- copy-on-write!
  "A shared partial tail page cannot receive private rows. Copy the used rows
  of every slab to a fresh page and switch only this route to it."
  [p {:keys [owner config] :as ctx} id]
  (let [{:keys [pages tokens leases]} (get-in @p [:routes id])
        old (peek pages)
        used (- (count tokens) (* (:page-size config) (dec (count pages))))
        lo (* old (page-bytes ctx)) hi (+ lo (* used 4 (:d config)))
        fresh (first (take-chosen! p 1 (peek (pop pages)) true))
        dst (* fresh (page-bytes ctx))
        ;; The copy reads an exact lease of the tail rows, under the run's.
        sources (or (mem/retain-all! owner (mapv #(vector % [lo hi]) (roots ctx)))
                    (do (swap! p update :free conj fresh) (check false :retain)))
        moved (try
                (into {} (for [[root t] (map vector (roots ctx) sources)]
                           [[root [dst (+ dst (- hi lo))]] (pd/copy-rows! ctx t root [lo hi] [dst])]))
                (catch Throwable e (swap! p update :free conj fresh) (throw e))
                (finally (check (mem/release-all! owner sources) :release)))
        pages (conj (pop pages) fresh)
        leases (settle ctx pages (count tokens) (concat leases moved) [])]
    (swap! p (fn [s]
               (-> s
                   (update-in [:refs old] dec)
                   (assoc-in [:refs fresh] 1)
                   (assoc-in [:routes id :pages] pages)
                   (assoc-in [:routes id :leases] leases))))
    1))

(defn prepare!
  "Reserve pages for `new-tokens` appended to route `id`. Returns the lane
  for paged-access and the pending pages for commit or abort."
  [p {:keys [config] :as ctx} id new-tokens]
  (let [{:keys [page-size pages-per-sequence]} config
        before (count (tokens p id))
        rows (count new-tokens)
        end (+ before rows)
        shared-tail? #(let [{:keys [pages]} (get-in @p [:routes id])]
                        (and (pos? (rem before page-size)) (> (get-in @p [:refs (peek pages)]) 1)))]
    (check (and (get-in @p [:routes id]) (pos? rows)
                (<= (quot (+ end page-size -1) page-size) pages-per-sequence)) :capacity)
    (let [copies (if (shared-tail?) (copy-on-write! p ctx id) 0)
          {:keys [pages start]} (get-in @p [:routes id])
          needed (- (quot (+ end page-size -1) page-size) (count pages))
          fresh (take-chosen! p needed (peek pages) true)
          pages (into pages fresh)
          slot (fn [t] {:logical-page (quot t page-size) :physical-page (pages (quot t page-size))
                        :page-offset (rem t page-size)})
          slots (mapv slot (range before end))]
      {:copies copies
       :pending {:id id :fresh fresh :tokens new-tokens}
       :lane {:continuation-id id :position (+ start before)
              :route {:continuation-id id :start-position start :token-count end :pages pages}
              :reservation (merge (first slots)
                                  {:expected-token-count before :token-count rows :slots slots})}})))

(defn abort!
  "Re-poison every row the failed invocation could have written. A refused
  poison means a use may still be outstanding, so that page is not reused."
  [p ctx {:keys [fresh]} lane]
  (let [row (* 4 (:d (:config ctx)))
        clean? (fn [id span] (try (pd/poison! ctx id span) true (catch clojure.lang.ExceptionInfo _ false)))]
    (doseq [{:keys [physical-page page-offset]} (get-in lane [:reservation :slots])
            :when (not (some #{physical-page} fresh))
            id (roots ctx)
            :let [lo (* row (+ (* physical-page (:page-size (:config ctx))) page-offset))]]
      (clean? id [lo (+ lo row)]))
    (swap! p update :free into
           (filter (fn [page] (every? #(let [lo (* page (page-bytes ctx))]
                                         (clean? % [lo (+ lo (page-bytes ctx))]))
                                      (roots ctx)))
                   fresh))))

(defn commit!
  "Publish all lanes of one completed invocation. Each route settles its
  previous leases and its published writes into its new runs."
  [p ctx pendings lanes published]
  (let [owner-of (into {} (for [{:keys [lane]} lanes s (get-in lane [:reservation :slots])]
                            [(:physical-page s) (:continuation-id lane)]))
        pb (page-bytes ctx)
        by-lane (group-by (fn [[[_ [lo]] _]] (owner-of (quot lo pb))) published)]
    (doseq [{:keys [id fresh] :as pending} pendings
            :let [r (get-in @p [:routes id])
                  pages (into (:pages r) fresh)
                  tokens (into (:tokens r) (:tokens pending))
                  leases (settle ctx pages (count tokens) (concat (:leases r) (by-lane id)) [])]]
      (swap! p (fn [s] (-> s (assoc-in [:routes id :pages] pages)
                           (assoc-in [:routes id :tokens] tokens)
                           (assoc-in [:routes id :leases] leases)
                           (update :refs #(reduce (fn [m pg] (assoc m pg 1)) % fresh))))))))

(defn lease-for
  "Any held lease with exactly this span pins the same bytes."
  [p]
  (let [index (into {} (for [r (vals (:routes @p)) [view t] (:leases r)] [view t]))]
    (fn [view] (index view))))

(defn step!
  "Append one block per active lane through the recording for `shape`.
  `work` holds nil or {:id :tokens} per lane. Returns the published direct
  output leases and the copy count. Rolls back every pending page on failure."
  [p ctx shape work qkv]
  (let [prepared (reduce (fn [acc w]
                           (if (nil? w) (conj acc nil)
                               (conj acc (try (prepare! p ctx (:id w) (:tokens w))
                                              (catch Throwable e
                                                (doseq [x (remove nil? acc)] (abort! p ctx (:pending x) (:lane x)))
                                                (throw e))))))
                         [] work)
        active (remove nil? prepared)]
    (try
      (let [{:keys [pool outputs descriptor]}
            (pd/invoke! ctx shape (mapv :lane prepared) qkv (lease-for p))]
        (commit! p ctx (map :pending active) active pool)
        {:outputs outputs :copies (reduce + (map :copies active)) :descriptor descriptor})
      (catch Throwable e
        (doseq [x active] (abort! p ctx (:pending x) (:lane x)))
        (throw e)))))

(defn route [p id] (get-in @p [:routes id]))

(defn take-pages!
  "Remove n free pages for a restore, chosen contiguously where possible,
  continuing from page `after` if given. Nothing is published yet."
  ([p n] (take-pages! p n nil))
  ([p n after] (take-chosen! p n after false)))

(defn return-pages!
  "Give back pages of a failed restore after poisoning them, so a partial
  write cannot leak into a later route. A refused poison means a transfer
  may still be outstanding, so that page is withheld."
  [p ctx pages]
  (let [clean? (fn [id page]
                 (let [lo (* page (page-bytes ctx))]
                   (try (pd/poison! ctx id [lo (+ lo (page-bytes ctx))]) true
                        (catch clojure.lang.ExceptionInfo _ false))))]
    (swap! p (fn [s] (-> s (update :free into (filter (fn [page] (every? #(clean? % page) (roots ctx))) pages))
                         (update :resident #(apply dissoc % pages)))))))

(defn install!
  "Publish a restored route. `held` ([[root span] lease]) passes to the
  route and must cover its rows together with `known`, the spans of shared
  pages whose content was checked by residency. Settles to the route's runs."
  [p ctx id {:keys [start tokens pages held known]}]
  (check (and (not (get-in @p [:routes id])) (nat-int? start) (seq tokens)
              (= (count pages) (quot (+ (count tokens) (:page-size (:config ctx)) -1)
                                     (:page-size (:config ctx)))))
         :install)
  (let [leases (settle ctx pages (count tokens) held known)]
    (swap! p (fn [s] (-> s (assoc-in [:routes id] {:pages pages :tokens tokens :start start :leases leases})
                         (update :refs #(reduce (fn [m pg] (update m pg (fnil inc 0))) % pages)))))))

;; Residency. A hint, never trusted: an entry records the D2 versions of the
;; rows it names, and is honoured only while they are unchanged. Any write,
;; including the poison of a freed page, gives those rows new versions.

(defn- capture [{:keys [owner config] :as ctx} page rows]
  (let [lo (* page (page-bytes ctx))]
    (into {} (for [root (roots ctx)]
               [root (mem/versions owner root [lo (+ lo (* rows 4 (:d config)))])]))))

(defn note-chunk!
  "The first `rows` rows of `page` hold chunk `cid`, as of now."
  [p ctx page rows cid]
  (let [versions (capture ctx page rows)]
    (swap! p (fn [s] (-> s (assoc-in [:resident page rows] {:chunk cid :versions versions})
                         (update-in [:holders [cid rows]] (fnil conj #{}) page))))))

(defn chunk-at
  "The chunk held by the first rows of page, if its versions are unchanged.
  With `wanted?`, versions are compared only for a chunk it accepts."
  ([p ctx page rows] (chunk-at p ctx page rows (constantly true)))
  ([p ctx page rows wanted?]
   (when-let [{:keys [chunk versions]} (get-in @p [:resident page rows])]
     (when (and (wanted? chunk) (= versions (capture ctx page rows))) chunk))))

(defn resident-page
  "A routed page whose first rows still hold chunk cid."
  [p ctx cid rows]
  (some #(when (and (pos? (get-in @p [:refs %] 0)) (= cid (chunk-at p ctx % rows))) %)
        (get-in @p [:holders [cid rows]])))
