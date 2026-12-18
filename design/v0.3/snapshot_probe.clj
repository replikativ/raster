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
  [ctx p path {:keys [realization] :as opts} cold? reps]
  (let [private? (= :direct realization)
        runs (doall
              (for [_ (range reps)]
                (do (when cold? (evict! path))
                    (let [[snap open-ms] (time-ms #(kv/open! ctx path {:verify? false :mapping (if private? :private :read-only)}))
                          [snap reg-ms] (if private? (time-ms #(ht/register! ctx snap)) [snap 0.0])
                          ring (when (= :staged realization) (ht/make-ring! ctx 4 (* 2 1024 1024)))
                          clock (atom {})
                          [{:keys [ns bytes transfers]} wall] (binding [ht/*clock* clock]
                                                                (time-ms #(ht/restore! ctx p :r snap (assoc opts :ring ring))))]
                      (discard! ctx p :r)
                      (when ring (ht/free-ring! ctx ring))
                      (let [snap (if private? (ht/unregister! ctx snap) snap)]
                        (kv/close! ctx snap))
                      {:open open-ms :register reg-ms :transfer (ms ns) :wall wall :gbs (gbs bytes ns)
                       :transfers transfers :native (ms (:native @clock 0)) :emit (ms (:emit @clock 0))}))))
        med (fn [k] (nth (sort (map k runs)) (quot reps 2)))]
    (into {} (for [k [:open :register :transfer :wall :gbs :native :emit]] [k (med k)]))))

(defn -main [provider & [only]]
  (let [[runtime target] (case provider
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])
        rt @(requiring-resolve runtime)
        ;; Default tmpdir is often tmpfs, where eviction and force mean nothing.
        base (System/getenv "KVSNAP_DIR")
        dir (if base
              (Files/createTempDirectory (java.nio.file.Path/of base (make-array String 0)) "kvsnap-probe"
                                         (make-array FileAttribute 0))
              (Files/createTempDirectory "kvsnap-probe" (make-array FileAttribute 0)))]
    (try
      (pd/with-pool rt target config
        (fn [ctx]
          (let [p (pool/make (:physical-pages config))]
            (fill! ctx p)
            (let [{:keys [path bytes ms cid]} (kv/export! ctx p :r dir)
                  _ (discard! ctx p :r)
                  _ (evict! path)
                  [_ cold-hash] (time-ms #(let [s (kv/open! ctx path {})] (kv/close! ctx s)))
                  [_ warm-hash] (time-ms #(let [s (kv/open! ctx path {})] (kv/close! ctx s)))]
              (println (format "snapshot %.1f MiB, export %.1f ms (%.2f GB/s), open+verify cold %.1f ms warm %.1f ms"
                               (/ bytes 1048576.0) ms (gbs bytes (* ms 1e6)) cold-hash warm-hash))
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
                            r (restore-runs ctx p path opts cold? 5)]]
                (println (format "| %s | %s | %s | %.1f | %.1f | %.2f | %.2f | %.1f | %.2f | %.2f |"
                                 (name (:realization opts)) (if coalesce? 16 1008) (if cold? "cold" "warm")
                                 (:open r) (:register r) (:transfer r) (:gbs r) (:wall r) (:native r) (:emit r))))))))
      (finally
        (doseq [f (iterator-seq (.iterator (Files/list dir)))] (Files/delete f))
        (Files/delete dir)
        (shutdown-agents)))))
