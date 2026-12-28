(ns snapshot-cases
  "Export paged routes into a content-addressed store, then restore them in
  fresh sessions through every realization the provider offers. A fork's
  shared prefix is stored once and, once resident, restored by sharing
  pages. Each restore is checked three ways: the D2 version of every
  restored row against its pack and chunk offset, every pool byte against
  the routes, and one more decode step against the FP64 reference."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is run-tests testing]]
            [raster.runtime.owner :as mem]
            [host-transfer :as ht]
            [paged-access :as access]
            [kv-snapshot :as kv]
            [paged-device :as pd]
            [paged-fixture :as fx]
            [paged-pool :as pool])
  (:import (java.nio.file CopyOption Files OpenOption Path)
           (java.nio.file.attribute FileAttribute)))

(def config {:layers 2 :d 5 :page-size 4 :physical-pages 12 :pages-per-sequence 4
             :shapes [{:batch 3 :rows 1} {:batch 1 :rows 6}]})
;; Chunks of 4 tokens restored into pages of 8, and into pages of 2.
(def wide (assoc config :page-size 8 :physical-pages 6 :pages-per-sequence 2))
(def narrow (assoc config :page-size 2 :physical-pages 24 :pages-per-sequence 8))
(def decode {:batch 3 :rows 1})
(def prefill {:batch 1 :rows 6})
(def page-bytes (* 4 (:d config) (:page-size config)))

(def a [1 2 3 4 5 6 7 8 9])
(def b [20 21 22 23 24 25 26 27 28])

(defn- refusal [f] (:declined (ex-data (try (f) nil (catch Exception e e)))))

(defn- build!
  "Two routes, one over two runs of pages, a fork sharing two full pages and
  a partial page, then a copy-on-write of the partial page."
  [ctx p]
  (pool/allocate! p :a 0)
  (pool/allocate! p :b 50)
  (fx/run! ctx p prefill [{:id :a :tokens (subvec a 0 6)}])
  ;; Block the page :a would grow into, so its pages form two runs.
  (let [blocker (pool/take-pages! p 1 (peek (:pages (pool/route p :a))))]
    (fx/run! ctx p prefill [{:id :b :tokens (subvec b 0 6)}])
    (doseq [j (range 6 9)]
      (fx/run! ctx p decode [{:id :a :tokens [(a j)]} {:id :b :tokens [(b j)]} nil]))
    (pool/return-pages! p ctx blocker))
  (pool/fork! p ctx :a :c)
  (fx/run! ctx p decode [nil nil {:id :c :tokens [40]}]))

(defn- runs [{:keys [owner]} root] (get-in @owner [:memory root :runs]))

(defn- check-versions!
  "Every restored row carries the content version of its pack and offset."
  [{:keys [config] :as ctx} p routes packs]
  (let [{:keys [d page-size]} config row (* 4 d)]
    (doseq [[id route] routes
            :let [{:keys [pages]} (pool/route p id) C (route "chunk-tokens")]
            [i root] (map-indexed vector (kv/roots config))
            t (range (route "tokens"))
            :let [{:strs [pack index]} (get-in route ["chunks" (quot t C)])
                  [off] ((kv/chunk-ranges config (:manifest (packs pack)) index) i)
                  lo (+ (* (pages (quot t page-size)) page-size row) (* (rem t page-size) row))]]
      (is (= [:content pack (+ off (* (rem t C) row))] (mem/stamp-at (runs ctx root) lo))
          (str id root t))
      (is (empty? (subseq (runs ctx root) > lo < (+ lo row)))))))

(defn- delete-tree [^Path dir]
  (doseq [f (iterator-seq (.iterator (Files/list dir)))] (Files/delete f))
  (Files/delete dir))

(defn- export-session [rt target dir]
  (let [downloads (atom 0)
        rt (update rt :download-range! (fn [f] (fn [& args] (swap! downloads inc) (apply f args))))
        store (kv/store dir {})]
    (try
      (pd/with-pool rt target config
        (fn [{:keys [owner] :as ctx}]
          (let [p (pool/make (:physical-pages config))
                roots (count (kv/roots config))
                export! (fn [id] (reset! downloads 0)
                          (assoc (kv/export! ctx p id store) :downloads @downloads))]
            (build! ctx p)
            (let [ea (export! :a) eb (export! :b) ec (export! :c) again (export! :a)]
              (testing "fresh routes store every chunk"
                (is (= [3 0] [(:fresh ea) (:reused ea)]))
                (is (= [3 0] [(:fresh eb) (:reused eb)]))
                ;; The blocked page splits :a into two runs: one download each.
                (is (= 2 (count (access/runs (:page-size config) (:pages (pool/route p :a)) 9))))
                (is (= (* 2 roots) (:downloads ea))))
              (testing "a fork stores only its own tail, without reading the prefix"
                (is (= [1 2] [(:fresh ec) (:reused ec)]))
                (is (= roots (:downloads ec))))
              (testing "re-export is content addressed and writes nothing"
                (is (= (:route ea) (:route again)))
                (is (nil? (:pack again)))
                (is (zero? (:downloads again))))
              (is (= 3 (count (filter #(.endsWith (str %) ".kvpack")
                                      (iterator-seq (.iterator (Files/list dir)))))))
              (is (every? #(= :sealed (:origin (val %)))
                          (filter #(= :export (first (key %))) (:memory @owner)))
                  "every pack root ends sealed")
              (when (= target :cuda-c)
                (testing "a ring-staged export, cutting chunks across slots, names the same bytes"
                  (let [dir2 (Files/createTempDirectory "kvsnap-ring" (make-array FileAttribute 0))
                        store2 (kv/store dir2 {})
                        ring (ht/make-ring! ctx 3 (quot (* 3 page-bytes) 2))]
                    (try
                      ;; A long device copy ahead of each export keeps the stream
                      ;; busy, so a consumer that does not wait for a slot's
                      ;; event reads stale bytes and names the wrong content.
                      (let [native! @(requiring-resolve 'raster.gpu.cuda-runtime/native!)
                            stream (:stream @@(requiring-resolve 'raster.gpu.cuda-runtime/state))
                            big (bit-shift-left 1 30)
                            [x y] (repeatedly 2 #(native! :allocate [big]))
                            ex #(try (native! :copy [x y big stream])
                                     (kv/export! ctx p % store2 {:download (ht/ring-download ring)})
                                     (finally (native! :stream-sync [stream])))
                            ra (ex :a) rb (ex :b) rc (ex :c)]
                        (is (= (mapv :route [ea eb ec]) (mapv :route [ra rb rc])))
                        (is (= (mapv :pack [ea eb ec]) (mapv :pack [ra rb rc])))
                        (is (= [1 2] [(:fresh rc) (:reused rc)]))
                        (native! :free [x])
                        (native! :free [y]))
                      (finally (ht/free-ring! ctx ring)
                               (kv/close-store! store2)
                               (delete-tree dir2))))))
              (doseq [id [:a :b :c]] (pool/drop! p ctx id))
              (is (empty? (:leases @owner)))
              (is (empty? (:ops @owner)))
              {:routes {:a (:route ea) :b (:route eb) :c (:route ec)}}))))
      (finally (kv/close-store! store)))))

(defn- tampered-store
  "A copy of one pack in a fresh directory, with one byte flipped."
  [^Path dir ^String name offset]
  (let [other (Files/createTempDirectory "kvsnap-tamper" (make-array FileAttribute 0))
        copy (.resolve other name)]
    (Files/copy (.resolve dir name) copy (make-array CopyOption 0))
    (.setWritable (.toFile copy) true)
    (let [bytes (Files/readAllBytes copy)]
      (aset bytes offset (byte (bit-xor (aget bytes offset) 1)))
      (Files/write copy bytes (make-array OpenOption 0)))
    other))

(defn- with-tampered
  "f gets a store holding a tampered copy and a context with its own owner,
  since the genuine pack is attached under the same identity."
  [ctx dir pack-cid offset f]
  (let [other (tampered-store dir (str pack-cid ".kvpack") offset)
        s (kv/store other {})]
    (try (f s (assoc ctx :owner (mem/owner {})))
         (finally (kv/close-store! s) (delete-tree other)))))

(defn- negative! [{:keys [owner config] :as ctx} p dir routes packs]
  (let [route (routes :a)
        pack-cid (get-in route ["chunks" 0 "pack"])
        pack (packs pack-cid)
        [[off]] (kv/chunk-ranges config (:manifest pack) 1)]
    (testing "a flipped chunk byte is refused by that chunk's identity"
      (with-tampered ctx dir pack-cid (+ off 3)
        (fn [s ctx]
          (let [h (kv/open-pack! ctx s pack-cid {})]
            (try (is (= :content (refusal #(kv/verify! s h [0 1 2]))))
                 (is (nil? (refusal #(kv/verify! s h [0 2]))) "other chunks still verify")
                 (finally (kv/close-pack! ctx h)))))))
    (testing "a flipped header byte is refused at open"
      (with-tampered ctx dir pack-cid 20
        (fn [s ctx] (is (#{:content :manifest :header} (refusal #(kv/open-pack! ctx s pack-cid {})))))))
    (testing "nonzero padding is refused"
      (let [{:strs [offset bytes]} (first ((:manifest pack) "slabs"))]
        (with-tampered ctx dir pack-cid (+ offset bytes 1)
          (fn [s ctx]
            (let [h (kv/open-pack! ctx s pack-cid {})]
              (try (is (= :padding (refusal #(kv/verify! s h [0 1 2]))))
                   (finally (kv/close-pack! ctx h))))))))
    (testing "manifests for another geometry are refused"
      (is (= :manifest (refusal #(kv/check-pack-manifest (assoc config :d 6) (:manifest pack) (:size pack)))))
      (is (= :manifest (refusal #(kv/read-route (atom {:dir dir}) (assoc config :d 6) (route "cid"))))))
    (testing "sealed roots refuse writes"
      (is (nil? (mem/reserve! owner [] [[(:root pack) [0 4]]]))))
    (testing "residency is honoured only while versions are unchanged"
      (let [page (first (:free @p))]
        (pool/note-chunk! p ctx page 1 "x")
        (is (= "x" (pool/chunk-at p ctx page 1)))
        (pd/poison! ctx (pd/root :k 0) [(* page page-bytes) (* (inc page) page-bytes)])
        (is (nil? (pool/chunk-at p ctx page 1)))))
    (testing "restoring into a page with a conflicting reservation rolls back"
      (let [page (first (:free @p))
            held (mem/reserve! owner [] [[(pd/root :v 1) [(* page page-bytes) (+ 4 (* page page-bytes))]]])
            free (:free @p)]
        (is held)
        (is (thrown? clojure.lang.ExceptionInfo
                     (ht/restore! ctx p :x route packs {:realization :inherited})))
        (is (nil? (pool/route p :x)))
        ;; The reserved page is withheld; the others were poisoned and returned.
        (is (= (disj free page) (:free @p)))
        (is (mem/signal! owner held :reject))
        (pd/poison! ctx (pd/root :v 1) [(* page page-bytes) (* (inc page) page-bytes)])
        (swap! p update :free conj page)
        (is (= free (:free @p)))))))

(defn- ring-check! [{:keys [owner] :as ctx} p packs ring pb]
  (testing "a ring slot cannot be rewritten while its device copy is outstanding"
    (let [src (mem/retain! owner (:root (first (vals packs))) [0 pb])
          host (mem/reserve! owner [src] [[(:root ring) [0 pb] 0]])
          _ (mem/release! owner src)
          _ (mem/signal! owner host :submit)
          slot (first (mem/signal! owner host :publish))
          page (first (:free @p))
          dev (mem/reserve! owner [slot] [[(pd/root :k 0) [(* page pb) (* (inc page) pb)] 0]])]
      (mem/release! owner slot)
      (is dev)
      (is (nil? (mem/reserve! owner [] [[(:root ring) [0 4]]])))
      (is (mem/signal! owner dev :reject))
      (let [again (mem/reserve! owner [] [[(:root ring) [0 4]]])]
        (is again "free after retirement")
        (mem/signal! owner again :reject)))))

(defn- pin-check! [{:keys [owner] :as ctx} p packs pb]
  (testing "registration pins the mapping and outlives no DMA"
    (let [h (first (vals packs))
          page (first (:free @p))
          src (mem/retain! owner (:root h) [0 pb])
          op (mem/reserve! owner [src] [[(pd/root :k 0) [(* page pb) (* (inc page) pb)] 0]])]
      (mem/release! owner src)
      (is (= :in-flight (refusal #(ht/unregister! ctx h))))
      (is (mem/signal! owner op :reject))
      (is (= :close (refusal #(kv/close-pack! ctx h)))))))

(defn- exercise! [{:keys [config] :as ctx} p dir routes packs {:keys [realization] :as opts} ring negative?]
  (let [pb (* 4 (:d config) (:page-size config))
        aligned? (= (:page-size config) (:page-size snapshot-cases/config))]
    (when negative? (negative! ctx p dir routes packs))
    (when (= :direct realization)
      (testing "unregistered sources are refused"
        (is (= :unregistered (refusal #(ht/restore! ctx p :x (routes :a) (update-vals packs (fn [h] (dissoc h :pin)))
                                                    {:realization :direct}))))
        (is (nil? (pool/route p :x)))))
    (let [ids (filter routes [:c :b :a])
          stats (into {} (for [id ids] [id (ht/restore! ctx p id (routes id) packs (assoc opts :ring ring))]))]
      (when aligned?
        (testing "a resident prefix is shared, not transferred"
          (is (= [0 0 2] (mapv (comp :shared stats) [:c :b :a])))
          (is (= (subvec (:pages (stats :c)) 0 2) (subvec (:pages (stats :a)) 0 2)))
          (is (= 7 (count (distinct (mapcat :pages (vals stats))))))))
      (is (= (set (range (:physical-pages config)))
             (into (:free @p) (concat (distinct (mapcat :pages (vals stats))) (:aside @p)))))
      (check-versions! ctx p (select-keys routes ids) packs)
      (fx/check-pools! ctx p)
      (fx/run! ctx p decode (mapv #(when (routes %) {:id % :tokens [({:a 10 :b 29 :c 41} %)]}) [:a :b :c]))
      (is (= (into a [10]) (pool/tokens p :a)))
      (when (routes :b) (is (= 50 (:start (pool/route p :b)))))
      (when aligned?
        (testing "pages freed and rewritten by another route lose residency"
          (let [freed (set (concat (pool/drop! p ctx :a) (pool/drop! p ctx :c)))
                other (remove freed (:free @p))]
            ;; Only freed pages are free, so the new route must reuse them.
            (swap! p update :free #(reduce disj % other))
            (pool/allocate! p :z 0)
            (fx/run! ctx p prefill [{:id :z :tokens [60 61 62 63 64 65]}])
            (swap! p update :free into other))
          (is (some (set (:pages (stats :a))) (:pages (pool/route p :z))) "a freed page was reused")
          (let [s (ht/restore! ctx p :a2 (routes :a) packs (assoc opts :ring ring))]
            (is (zero? (:shared s)))
            (fx/check-pools! ctx p)
            (pool/drop! p ctx :a2)
            (pool/drop! p ctx :z))))
      (when ring (ring-check! ctx p packs ring pb))
      (when (= :direct realization) (pin-check! ctx p packs pb))
      (doseq [id ids :when (pool/route p id)] (pool/drop! p ctx id))
      stats)))

(defn- restore-session
  [rt target config dir {:keys [routes]} {:keys [realization] :as opts} negative?]
  (let [store (kv/store dir {})]
    (try
      (pd/with-pool rt target config
        (fn [{:keys [owner] :as ctx}]
          (let [p (pool/make (:physical-pages config))
                routes (update-vals routes #(kv/read-route store config %))
                direct? (= :direct realization)
                ;; Without read-only registration, register a private mapping
                ;; and verify afterwards: the hashed bytes are the DMA source.
                private? (and direct? (not (ht/read-only-registration?)))
                packs (into {} (for [c (apply set/union (map ht/route-packs (vals routes)))]
                                 [c (kv/open-pack! ctx store c (if private? {:mapping :private} {}))]))
                pb (* 4 (:d config) (:page-size config))
                ring (when (= :staged realization) (ht/make-ring! ctx 3 (* 2 pb)))
                packs (cond-> packs direct? (update-vals #(ht/register! ctx %)))]
            ;; Set even pages aside so a route's pages are never consecutive.
            (when (:interleave? opts)
              (let [all (pool/take-pages! p (:physical-pages config))]
                (swap! p assoc :free (into (sorted-set) (filter odd? all)) :aside (filterv even? all))))
            (try
              (doseq [h (vals packs)] (kv/verify! store h (range (count ((:manifest h) "chunks")))))
              (exercise! ctx p dir routes packs opts ring negative?)
              (finally
                (let [packs (cond-> packs direct? (update-vals #(ht/unregister! ctx %)))]
                  (doseq [h (vals packs)] (kv/close-pack! ctx h))
                  (when ring (ht/free-ring! ctx ring))
                  (is (empty? (:leases @owner)))
                  (is (empty? (:ops @owner)))))))))
      (finally (kv/close-store! store)))))

(defn- realizations [provider]
  (case provider
    "opencl" [{:realization :inherited}]
    "cuda" [{:realization :inherited} {:realization :pageable} {:realization :staged}
            {:realization :direct :coalesce? false} {:realization :direct}]))

(deftest content-addressed-restore
  (let [provider (first *command-line-args*)
        [runtime target] (case provider
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])
        rt @(requiring-resolve runtime)
        dir (Files/createTempDirectory "kvsnap" (make-array FileAttribute 0))]
    (try
      (let [exported (export-session rt target dir)]
        (doseq [[i opts] (map-indexed vector (realizations provider))]
          (testing (str opts)
            (let [stats (restore-session rt target config dir exported opts (zero? i))]
              (println opts (update-vals stats #(select-keys % [:pages :shared :transfers :bytes]))))))
        (testing "restore into a pool with another page size, joining pieces per page"
          (let [opts (assoc (last (remove #(= :direct (:realization %)) (realizations provider))) :coalesce? false)
                stats (restore-session rt target wide dir (update exported :routes select-keys [:a :c]) opts false)]
            (println "wide" opts (update-vals stats #(select-keys % [:pages :transfers])))))
        (testing "restore into smaller, scattered pages, cutting chunks per page"
          (let [opts (assoc (last (remove #(= :direct (:realization %)) (realizations provider))) :interleave? true)
                stats (restore-session rt target narrow dir (update exported :routes select-keys [:a :c]) opts false)]
            (println "narrow" opts (update-vals stats #(select-keys % [:pages :transfers]))))))
      (finally (delete-tree dir)))))

(try
  (let [{:keys [fail error]} (run-tests 'snapshot-cases)]
    (when (pos? (+ fail error)) (System/exit 1)))
  (finally (shutdown-agents)))
