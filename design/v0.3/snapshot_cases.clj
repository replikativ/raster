(ns snapshot-cases
  "Export paged routes to sealed snapshots, then restore them in fresh
  sessions through every realization the provider offers. Each restore is
  checked three ways: D2 versions of every restored page against the
  snapshot identity and slab offset, every pool byte against the routes, and
  one more decode step against the FP64 reference."
  (:require [clojure.test :refer [deftest is run-tests testing]]
            [d2.owner :as mem]
            [host-transfer :as ht]
            [kv-snapshot :as kv]
            [paged-device :as pd]
            [paged-fixture :as fx]
            [paged-pool :as pool])
  (:import (java.lang.foreign ValueLayout)
           (java.nio.file CopyOption Files Path StandardCopyOption)
           (java.nio.file.attribute FileAttribute)))

(def config {:layers 2 :d 5 :page-size 4 :physical-pages 12 :pages-per-sequence 4
             :shapes [{:batch 3 :rows 1} {:batch 1 :rows 6}]})
;; Token-major slabs do not depend on the exporting page size.
(def wide (assoc config :page-size 8 :physical-pages 6 :pages-per-sequence 2))
(def decode {:batch 3 :rows 1})
(def prefill {:batch 1 :rows 6})
(def page-bytes (* 4 (:d config) (:page-size config)))
(def fx-config config)

(def a [1 2 3 4 5 6 7 8 9])
(def b [20 21 22 23 24 25 26 27 28])

(defn- build!
  "Interleaved pages, a fork sharing a partial page, and a copy-on-write."
  [ctx p]
  (pool/allocate! p :a 0)
  (pool/allocate! p :b 50)
  (fx/run! ctx p prefill [{:id :a :tokens (subvec a 0 6)}])
  (fx/run! ctx p prefill [{:id :b :tokens (subvec b 0 6)}])
  (doseq [j (range 6 9)]
    (fx/run! ctx p decode [{:id :a :tokens [(a j)]} {:id :b :tokens [(b j)]} nil]))
  (pool/fork! p ctx :a :c)
  (fx/run! ctx p decode [nil nil {:id :c :tokens [40]}]))

(defn- runs [{:keys [owner]} root] (get-in @owner [:memory root :runs]))

(defn- check-versions!
  "Every restored page is one run of content versions at its slab offset."
  [{:keys [config] :as ctx} p opened]
  (let [{:keys [d page-size]} config row (* 4 d)]
    (doseq [[id {:keys [cid manifest]}] opened
            :let [{:keys [pages leases]} (pool/route p id)]
            slab (manifest "slabs")
            :let [root (kv/slab-root slab)]
            [j page] (map-indexed vector pages)
            :let [[[lo hi]] (leases [root page])
                  want (+ (slab "offset") (* j page-size row))]]
      (is (= [:content cid want] (mem/stamp-at (runs ctx root) lo)) (str id root page))
      (is (= [:content cid (+ want (- hi lo 1))] (mem/stamp-at (runs ctx root) (dec hi))))
      (is (empty? (subseq (runs ctx root) > lo < hi))))))

(defn- export-session [rt target dir]
  (pd/with-pool rt target config
    (fn [{:keys [owner] :as ctx}]
      (let [p (pool/make (:physical-pages config))]
        (build! ctx p)
        (let [snaps (into {} (for [id [:a :b :c]]
                               [id (assoc (kv/export! ctx p id dir) :pages (:pages (pool/route p id)))]))
              again (kv/export! ctx p :a dir)]
          (is (= (:cid (snaps :a)) (:cid again)) "content addressed and deterministic")
          (is (= 3 (count (set (map :cid (vals snaps))))))
          (is (= [] (vec (keep (fn [[id m]] (when (not= :sealed (:origin m)) id))
                               (filter #(= :export (first (key %))) (:memory @owner)))))
              "every export root ends sealed")
          (doseq [id [:a :b :c]] (pool/drop! p ctx id))
          (is (empty? (:leases @owner)))
          (is (empty? (:ops @owner)))
          snaps)))))

(defn- negative! [{:keys [owner config] :as ctx} p {:keys [path]} opened]
  (testing "tampered content is refused under its identity"
    (let [other (Files/createTempDirectory "kvsnap-tamper" (make-array FileAttribute 0))
          copy (.resolve other (str (.getFileName path)))]
      (Files/copy path copy (make-array CopyOption 0))
      (.setWritable (.toFile copy) true)
      (let [bytes (Files/readAllBytes copy)
            k (+ ((first ((:manifest opened) "slabs")) "offset") 3)]
        (aset bytes k (byte (bit-xor (aget bytes k) 1)))
        (Files/write copy bytes (make-array java.nio.file.OpenOption 0)))
      (is (= :content (:declined (ex-data (try (kv/open! ctx copy {}) (catch Exception e e))))))
      (Files/delete copy) (Files/delete other)))
  (testing "a manifest for another geometry is refused"
    (is (= :manifest (:declined (ex-data (try (kv/check-manifest (assoc config :d 6) (:manifest opened)
                                                                 (:size opened))
                                              (catch Exception e e)))))))
  (testing "sealed roots refuse writes"
    (is (nil? (mem/reserve! owner [] [[(:root opened) [0 4]]]))))
  (testing "restoring into a page with a conflicting reservation rolls back"
    (let [page (first (:free @p))
          held (mem/reserve! owner [] [[(pd/root :v 1) [(* page page-bytes) (+ 4 (* page page-bytes))]]])
          free (:free @p)]
      (is held)
      (is (thrown? clojure.lang.ExceptionInfo (ht/restore! ctx p :x opened {:realization :inherited})))
      (is (nil? (pool/route p :x)))
      ;; The reserved page is withheld; the others were poisoned and returned.
      (is (= (disj free page) (:free @p)))
      (is (mem/signal! owner held :reject))
      (pd/poison! ctx (pd/root :v 1) [(* page page-bytes) (* (inc page) page-bytes)])
      (swap! p update :free conj page)
      (is (= free (:free @p))))))

(defn- restore-session
  [rt target config dir snaps {:keys [realization] :as opts} negative?]
  (pd/with-pool rt target config
    (fn [{:keys [owner] :as ctx}]
      (let [P (:page-size config)
            p (pool/make (:physical-pages config))
            direct? (= :direct realization)
            ;; Without read-only registration, register a private mapping and
            ;; verify afterwards: the hashed bytes are then the DMA source.
            private? (and direct? (not (ht/read-only-registration?)))
            opened (into {} (for [[id {:keys [path]}] snaps]
                              [id (kv/open! ctx path (if private? {:mapping :private :verify? false} {}))]))
            pb (* 4 (:d config) P)
            ring (when (= :staged realization) (ht/make-ring! ctx 3 (* 2 pb)))
            opened (cond-> opened direct? (update-vals #(ht/register! ctx %)))
            _ (when private? (doseq [s (vals opened)] (kv/verify! s)))]
        (try
          (when negative? (negative! ctx p (snaps :a) (opened :a)))
          (when (= :direct realization)
            (testing "unregistered sources are refused"
              (is (= :unregistered (:declined (ex-data (try (ht/restore! ctx p :x (dissoc (opened :a) :pin)
                                                                         {:realization :direct})
                                                            (catch Exception e e))))))
              (is (nil? (pool/route p :x)))))
          (let [ids (filter snaps [:c :b :a])
                stats (into {} (for [id ids]
                                 [id (ht/restore! ctx p id (opened id) (assoc opts :ring ring))]))]
            (is (= (set (range (:physical-pages config)))
                   (into (:free @p) (mapcat :pages (vals stats)))))
            (when (= P (:page-size fx-config))
              (is (not= (update-vals snaps :pages) (update-vals stats :pages)) "placement differs"))
            (check-versions! ctx p opened)
            (fx/check-pools! ctx p)
            (fx/run! ctx p decode (mapv #(when (snaps %) {:id % :tokens [({:a 10 :b 29 :c 41} %)]}) [:a :b :c]))
            (is (= (into a [10]) (pool/tokens p :a)))
            (when (snaps :b) (is (= 50 (:start (pool/route p :b)))))
            (when (= :staged realization)
              (testing "a ring slot cannot be rewritten while its device copy is outstanding"
                (let [snap (opened :a)
                      src (mem/retain! owner (:root snap) [0 pb])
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
            (when (= :direct realization)
              (testing "registration pins the mapping and outlives no DMA"
                (let [snap (opened :a)
                      page (first (:free @p))
                      src (mem/retain! owner (:root snap) [0 pb])
                      op (mem/reserve! owner [src] [[(pd/root :k 0) [(* page pb) (* (inc page) pb)] 0]])]
                  (mem/release! owner src)
                  (is (= :in-flight (:declined (ex-data (try (ht/unregister! ctx snap) (catch Exception e e))))))
                  (is (mem/signal! owner op :reject))
                  (is (= :close (:declined (ex-data (try (kv/close! ctx snap) (catch Exception e e)))))))))
            (doseq [id ids] (pool/drop! p ctx id))
            stats)
          (finally
            (let [opened (cond-> opened (= :direct realization) (update-vals #(ht/unregister! ctx %)))]
              (doseq [s (vals opened)] (kv/close! ctx s))
              (when ring (ht/free-ring! ctx ring))
              (is (empty? (:leases @owner)))
              (is (empty? (:ops @owner))))))))))

(defn- realizations [provider]
  (case provider
    "opencl" [{:realization :inherited}]
    "cuda" [{:realization :inherited} {:realization :pageable} {:realization :staged}
            {:realization :direct :coalesce? false} {:realization :direct}]))

(deftest sealed-snapshot-restore
  (let [provider (first *command-line-args*)
        [runtime target] (case provider
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])
        rt @(requiring-resolve runtime)
        dir (Files/createTempDirectory "kvsnap" (make-array FileAttribute 0))]
    (try
      (let [snaps (export-session rt target dir)]
        (doseq [[i opts] (map-indexed vector (realizations provider))]
          (testing (str opts)
            (let [stats (restore-session rt target config dir snaps opts (zero? i))]
              (println opts (into {} (for [[id s] stats] [id (select-keys s [:pages :transfers :bytes])]))))))
        (testing "restore into a pool with another page size"
          (restore-session rt target wide dir (select-keys snaps [:a :c])
                           (last (filter #(not= :direct (:realization %)) (realizations provider))) false)))
      (finally
        (doseq [f (iterator-seq (.iterator (Files/list dir)))] (Files/delete f))
        (Files/delete dir)))))

(try
  (let [{:keys [fail error]} (run-tests 'snapshot-cases)]
    (when (pos? (+ fail error)) (System/exit 1)))
  (finally (shutdown-agents)))
