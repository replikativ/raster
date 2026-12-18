(ns snapshot-probe
  "Export and restore throughput for one 1008-token route of 8 layers at
  d=1024 (63 MiB of K/V) through each realization, warm and cold page cache.
  Pool contents come from direct uploads, not attention, so the probe times
  only movement. Between repetitions the route's leases are released
  without poisoning, since the next restore overwrites the same pages."
  (:require [command-device :as dev]
            [d2.owner :as mem]
            [host-transfer :as ht]
            [kv-snapshot :as kv]
            [paged-device :as pd]
            [paged-pool :as pool])
  (:import (java.lang.foreign Arena FunctionDescriptor Linker Linker$Option MemorySegment ValueLayout)
           (java.nio.file Files)
           (java.nio.file.attribute FileAttribute)))

(def config {:layers 8 :d 1024 :page-size 16 :physical-pages 64 :pages-per-sequence 64
             :shapes [{:batch 1 :rows 1}]})
(def tokens 1008)

(defn- fill!
  "Upload every root's rows for pages 0..62 and install the route."
  [{:keys [rt owner buffers config] :as ctx} p]
  (let [{:keys [d page-size]} config
        pages (pool/take-pages! p (quot tokens page-size))
        row (* 4 d) pb (* row page-size)]
    (pool/install! p ctx :r
                   {:start 0 :tokens (vec (range tokens)) :pages pages
                    :leases (into {} (for [[i root] (map-indexed vector (kv/roots config))
                                           :let [data (float-array (* tokens d))
                                                 _ (dotimes [k (alength data)] (aset data k (float (Math/sin (+ i k)))))
                                                 lease (first (dev/invoke! rt owner [] [[root [0 (* tokens row)]]]
                                                                           #((:upload-range! rt) (buffers root) data
                                                                             {:elements (alength data)})
                                                                           (constantly :success) nil))
                                                 parts (mem/narrow! owner lease (mapv #(vector (* % pb) (* (inc %) pb)) pages))]
                                           [pg t] (map vector pages parts)]
                                       [[root pg] [[(* pg pb) (* (inc pg) pb)] t]]))})))

(defn- discard! [{:keys [owner]} p id]
  (doseq [[_ t] (vals (:leases (pool/route p id)))] (mem/release! owner t))
  (swap! p (fn [s] (-> s (update :free into (:pages (get-in s [:routes id])))
                       (update :routes dissoc id)
                       (update :refs #(apply dissoc % (:pages (get-in s [:routes id]))))))))

(def ^:private libc
  (let [l (Linker/nativeLinker) f #(.get (.find (.defaultLookup l) %))]
    {:open (.downcallHandle l (f "open") (FunctionDescriptor/of ValueLayout/JAVA_INT (into-array java.lang.foreign.MemoryLayout [ValueLayout/ADDRESS ValueLayout/JAVA_INT])) (make-array Linker$Option 0))
     :fadvise (.downcallHandle l (f "posix_fadvise") (FunctionDescriptor/of ValueLayout/JAVA_INT (into-array java.lang.foreign.MemoryLayout [ValueLayout/JAVA_INT ValueLayout/JAVA_LONG ValueLayout/JAVA_LONG ValueLayout/JAVA_INT])) (make-array Linker$Option 0))
     :close (.downcallHandle l (f "close") (FunctionDescriptor/of ValueLayout/JAVA_INT (into-array java.lang.foreign.MemoryLayout [ValueLayout/JAVA_INT])) (make-array Linker$Option 0))}))

(defn- evict!
  "Drop the file's clean, unmapped pages from the page cache."
  [path]
  (with-open [a (Arena/ofConfined)]
    (let [call (fn [k & args] (.invokeWithArguments ^java.lang.invoke.MethodHandle (libc k) ^objects (into-array Object args)))
          fd (int (call :open (.allocateFrom a (str path)) (int 0)))]
      (assert (not (neg? fd)))
      (assert (zero? (int (call :fadvise fd (long 0) (long 0) (int 4)))))
      (call :close fd))))

(defn- ms [ns] (/ ns 1e6))
(defn- gbs [bytes ns] (/ (double bytes) ns))

(defn- time-ms [f] (let [t0 (System/nanoTime) v (f)] [v (ms (- (System/nanoTime) t0))]))

(defn- restore-runs
  "Median of reps. Cold runs evict before mapping, so restore pays the reads."
  [ctx p store route path {:keys [realization] :as opts} cold? reps]
  (let [private? (= :direct realization)
        pack-cid (first (ht/route-packs route))
        runs (doall
              (for [_ (range reps)]
                (do (when cold? (evict! path))
                    (let [[h open-ms] (time-ms #(kv/open-pack! ctx store pack-cid {:mapping (if private? :private :read-only)}))
                          [h reg-ms] (if private? (time-ms #(ht/register! ctx h)) [h 0.0])
                          ring (when (= :staged realization) (ht/make-ring! ctx 4 (* 2 1024 1024)))
                          clock (atom {})
                          [{:keys [ns bytes transfers]} wall]
                          (binding [ht/*clock* clock]
                            (time-ms #(ht/restore! ctx p :r route {pack-cid h} (assoc opts :ring ring :share? false))))]
                      (discard! ctx p :r)
                      (when ring (ht/free-ring! ctx ring))
                      (kv/close-pack! ctx (if private? (ht/unregister! ctx h) h))
                      {:open open-ms :register reg-ms :transfer (ms ns) :wall wall :gbs (gbs bytes ns)
                       :transfers transfers :native (ms (:native @clock 0)) :emit (ms (:emit @clock 0))}))))
        med (fn [k] (nth (sort (map k runs)) (quot reps 2)))]
    (into {} (for [k [:open :register :transfer :wall :gbs :native :emit]] [k (med k)]))))

(defn- median-ms [reps f] (nth (sort (repeatedly reps #(second (time-ms f)))) (quot reps 2)))

(defn- temp-dir [base]
  (if base
    (Files/createTempDirectory (java.nio.file.Path/of base (make-array String 0)) "kvsnap-probe"
                               (make-array FileAttribute 0))
    (Files/createTempDirectory "kvsnap-probe" (make-array FileAttribute 0))))

(defn- delete-tree [dir]
  (doseq [f (iterator-seq (.iterator (Files/list dir)))] (Files/delete f))
  (Files/delete dir))

(defn -main [provider & [only]]
  (let [[runtime target] (case provider
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])
        rt @(requiring-resolve runtime)
        ;; Default tmpdir is often tmpfs, where eviction and force mean nothing.
        base (System/getenv "KVSNAP_DIR")
        dir (temp-dir base)
        store (kv/store dir {:hash-threads 8})]
    (try
      (pd/with-pool rt target config
        (fn [ctx]
          (let [p (pool/make (:physical-pages config))]
            (fill! ctx p)
            (let [;; Fresh exports into new directories: the store holds no
                  ;; chunk, so every page is downloaded, hashed and written.
                  export-ms (fn [threads download]
                              (let [ring (when (= download :ring) (ht/make-ring! ctx 4 (* 4 1048576)))
                                    opts (if ring {:download (ht/ring-download ring)} {})]
                                (try
                                  (median-ms 5 #(let [d (temp-dir base) s (kv/store d {:hash-threads threads})]
                                                  (try (kv/export! ctx p :r s opts)
                                                       (finally (kv/close-store! s)
                                                                (doseq [f (iterator-seq (.iterator (Files/list d)))]
                                                                  (Files/delete f))
                                                                (Files/delete d)))))
                                  (finally (when ring (ht/free-ring! ctx ring))))))
                  _ (export-ms 8 :inherited)
                  ex (into {} (for [k (if (= provider "cuda")
                                        [[8 :inherited] [1 :inherited] [8 :ring] [1 :ring]]
                                        [[8 :inherited] [1 :inherited]])]
                                [k (apply export-ms k)]))
                  e8 (kv/export! ctx p :r store)
                  _ (pool/fork! p ctx :r :f)
                  [ef fork-ms] (time-ms #(kv/export! ctx p :f store))
                  route (kv/read-route store config (:route e8))
                  pack-cid (first (ht/route-packs route))
                  path (.resolve dir (str pack-cid ".kvpack"))
                  bytes (Files/size path)
                  verify (fn [s threads cold?]
                           (median-ms 3 #(do (when cold? (evict! path))
                                             (let [h (kv/open-pack! ctx s pack-cid {})]
                                               (try (kv/verify! s h (range (count ((:manifest h) "chunks"))))
                                                    (finally (kv/close-pack! ctx h)))))))
                  v8w (verify store 8 false) v8c (verify store 8 true)
                  s1 (kv/store dir {:hash-threads 1})
                  v1w (try (verify s1 1 false) (finally (kv/close-store! s1)))
                  ;; Every chunk is resident in :r, so a restore only shares.
                  h (kv/open-pack! ctx store pack-cid {})
                  share! #(let [r (ht/restore! ctx p :s route {pack-cid h} {:realization :pageable})]
                            (pool/drop! p ctx :s)
                            r)
                  shared (share!)
                  _ (dotimes [_ 20] (share!))
                  share-ms (median-ms 9 share!)]
              (kv/close-pack! ctx h)
              (pool/drop! p ctx :f)
              (println (format "pack %.1f MiB; fork export %.1f ms (%d fresh, %d reused)"
                               (/ bytes 1048576.0) fork-ms (:fresh ef) (:reused ef)))
              (doseq [[[threads download] t] (sort-by key ex)]
                (println (format "export, %s download, %d hash threads: %.1f ms" (name download) threads t)))
              (println (format "open+verify, 8 threads warm %.1f ms cold %.1f ms; 1 thread warm %.1f ms"
                               v8w v8c v1w))
              (println (format "restore with every chunk resident (and drop), median of 9: %.2f ms, %d pages shared, %d transfers"
                               share-ms (:shared shared) (:transfers shared)))
              (discard! ctx p :r)
              (println "| Realization | Transfers | Cache | Open ms | Register ms | Transfer ms | GB/s | Restore wall ms | Native ms | Narrow ms |")
              (println "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
              (doseq [opts (case provider
                             "opencl" [{:realization :inherited}]
                             "cuda" [{:realization :inherited} {:realization :pageable}
                                     {:realization :staged} {:realization :direct}])
                      :when (or (nil? only) (= only (name (:realization opts))))
                      coalesce? [true false]
                      cold? [false true]
                      :let [opts (assoc opts :coalesce? coalesce?)
                            r (restore-runs ctx p store route path opts cold? 5)]]
                (println (format "| %s | %s | %s | %.1f | %.1f | %.2f | %.2f | %.1f | %.2f | %.2f |"
                                 (name (:realization opts)) (if coalesce? 16 1008) (if cold? "cold" "warm")
                                 (:open r) (:register r) (:transfer r) (:gbs r) (:wall r) (:native r) (:emit r))))))))
      (finally
        (kv/close-store! store)
        (delete-tree dir)
        (shutdown-agents)))))
