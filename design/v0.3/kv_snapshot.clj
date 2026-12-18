(ns kv-snapshot
  "Write-once, content-addressed snapshots of paged K/V routes.

  File layout. A header region of whole 4096-byte pages holds the magic
  RSTRKV02, the manifest length as a little-endian int32 and a Boring
  manifest. One slab per root follows, token-major [token][d] float32 little
  endian, each starting at a 4096-aligned offset and padded with zeros to the
  next one. The file length is therefore a multiple of 4096, so the whole
  file can be mapped and registered. The identity is the SHA-256 of the whole
  file, which is also its name.

  Slabs are token-major rather than page-major, so a snapshot does not depend
  on the exporting pool's page size or physical placement.

  Export writes through D2 into a persistent root: a host write for the
  header and padding, one copy per contiguous pool run, then persist, hash
  under a lease, seal and an atomic rename. Import maps read-only, optionally
  verifies the identity, checks the manifest against the pool and attaches
  a sealed root. See external-memory.md."
  (:require [boring.core :as boring]
            [command-device :as dev]
            [d2.owner :as mem]
            [paged-device :as pd]
            [paged-pool :as pool])
  (:import (java.lang.foreign Arena FunctionDescriptor Linker Linker$Option MemorySegment ValueLayout)
           (java.nio ByteOrder)
           (java.nio.channels FileChannel FileChannel$MapMode)
           (java.nio.file CopyOption Files OpenOption Path StandardCopyOption StandardOpenOption)
           (java.nio.file.attribute PosixFilePermissions)
           (java.security MessageDigest)))

(def align 4096)
(def ^:private magic (.getBytes "RSTRKV02" "US-ASCII"))
(def ^:private int-le (.withOrder ValueLayout/JAVA_INT ByteOrder/LITTLE_ENDIAN))

(defn- refuse [reason & [data]]
  (throw (ex-info "Invalid snapshot" (merge {:declined reason} data))))

(defn- check [ok reason] (when-not ok (refuse reason)))

(defn- up [n] (* align (quot (+ n align -1) align)))

(defn roots
  "Slab order: layer-major, K before V."
  [{:keys [layers]}]
  (vec (for [l (range layers) kind [:k :v]] (pd/root kind l))))

(defn- manifest [{:keys [d] :as config} {:keys [start tokens]} header]
  (let [n (count tokens) bytes (* n d 4)]
    {"format" "raster.kv-snapshot" "version" 2 "dtype" "float32" "byte-order" "little-endian"
     "layout" "token-major" "d" d "tokens" n "token-ids" (vec tokens) "start-position" start
     "header-bytes" header
     "slabs" (vec (map-indexed (fn [i [kind l]]
                                 {"root" [(name kind) l] "offset" (+ header (* i (up bytes))) "bytes" bytes})
                               (roots config)))}))

(defn- encode-header
  "The manifest records its own header size, so grow until it fits."
  [config route]
  (loop [h align]
    (let [m (manifest config route h) bs (boring/encode m)]
      (if (<= (+ 12 (alength bs)) h) [m bs] (recur (up (+ 12 (alength bs))))))))

(defn file-bytes [m]
  (let [{:strs [offset bytes]} (peek (m "slabs"))] (+ offset (up bytes))))

(defn slab-root [{:strs [root]}] (pd/root (keyword (first root)) (second root)))

(defn copy-plan
  "Contiguous transfers between a token-major slab at `offset` and the pool
  pages of a route with n tokens. A coalesced transfer joins logical pages
  whose physical pages are consecutive. Every page but the last is full, so
  such a run is contiguous on both sides."
  [{:keys [d page-size]} pages n offset coalesce?]
  (let [row (* 4 d) pb (* row page-size)
        groups (if coalesce?
                 (reduce (fn [gs j]
                           (if (and (seq gs) (= (pages j) (inc (pages (peek (peek gs))))))
                             (conj (pop gs) (conj (peek gs) j))
                             (conj gs [j])))
                         [] (range (count pages)))
                 (mapv vector (range (count pages))))]
    (vec (for [g groups
               :let [t0 (* (first g) page-size) t1 (min n (* (inc (peek g)) page-size))
                     lo (* (pages (first g)) pb)]]
           {:file [(+ offset (* t0 row)) (+ offset (* t1 row))]
            :pool [lo (+ lo (* (- t1 t0) row))]
            :pages (mapv pages g)}))))

(defn page-spans
  "Per-page subranges of a transfer's pool span, in page order."
  [{:keys [d page-size]} {:keys [pool pages]}]
  (let [pb (* 4 d page-size) [_ hi] pool]
    (mapv (fn [pg] [(* pg pb) (min hi (* (inc pg) pb))]) pages)))

(defn sha256 [^MemorySegment seg]
  (let [md (MessageDigest/getInstance "SHA-256")]
    (.update md (.asByteBuffer seg))
    (apply str (map #(format "%02x" (bit-and % 0xff)) (.digest md)))))

(defn- fsync-directory! [^Path dir]
  (with-open [c (FileChannel/open dir (into-array OpenOption [StandardOpenOption/READ]))]
    (.force c true)))

(defn- options [& xs] (into-array OpenOption xs))

;; Export

(defn export!
  "Persist route `id` of page pool p into directory `dir` (a Path) and seal
  it. Returns {:cid :path :bytes :ms}. The route's leases pin the source rows
  throughout. The file root is a persistent D2 root until sealed."
  [{:keys [rt owner buffers config] :as ctx} p id ^Path dir]
  (let [{:keys [pages tokens leases] :as r} (pool/route p id)
        _ (check (and r (seq tokens)) :route)
        [m mbytes] (encode-header config r)
        header (m "header-bytes")
        size (file-bytes m)
        root [:export (str (random-uuid))]
        tmp (.resolve dir (str "." (second root) ".tmp"))
        n (count tokens)
        t0 (System/nanoTime)
        hold (fn [root span]
               (or (mem/retain! owner root span) (refuse :lease {:root root :span span})))
        transfer! (fn [reads writes f]
                    (doseq [t (dev/invoke! rt owner reads writes f (constantly :success) nil)]
                      (dev/release! owner t)))]
    (check (= (set (keys leases)) (set (for [root (roots config) page pages] [root page]))) :route)
    (check (mem/attach! owner root size {:kind :persistent}) :attach)
    (let [cid (with-open [ch (FileChannel/open tmp (options StandardOpenOption/CREATE_NEW
                                                           StandardOpenOption/READ
                                                           StandardOpenOption/WRITE))
                          arena (Arena/ofShared)]
                (let [^MemorySegment seg (.map ch FileChannel$MapMode/READ_WRITE 0 size arena)
                      pads (for [{:strs [offset bytes]} (m "slabs")
                                 :when (< bytes (up bytes))]
                             [(+ offset bytes) (+ offset (up bytes))])]
                  ;; Header and padding are host writes with ordinary tickets.
                  (transfer! [] (into [[root [0 header]]] (map #(vector root %) pads))
                             (fn []
                               (.fill (.asSlice seg 0 (long header)) (byte 0))
                               (MemorySegment/copy (MemorySegment/ofArray magic) 0 seg 0 8)
                               (.set seg ^java.lang.foreign.ValueLayout$OfInt int-le 8 (int (alength mbytes)))
                               (MemorySegment/copy (MemorySegment/ofArray mbytes) 0 seg 12 (long (alength mbytes)))
                               (doseq [[lo hi] pads] (.fill (.asSlice seg (long lo) (long (- hi lo))) (byte 0)))))
                  ;; Slabs are copies, so the file carries the pool versions until sealed.
                  (doseq [slab (m "slabs")
                          :let [src (slab-root slab)]
                          {[flo fhi] :file [plo] :pool :as item} (copy-plan config pages n (slab "offset") true)]
                    (let [held (hold src (:pool item))]
                      (try
                        (transfer! [held] [[root [flo fhi] 0]]
                                   #((:download-range! rt) (buffers src) seg
                                     {:src-element (quot plo 4) :dst-element (quot flo 4)
                                      :elements (quot (- fhi flo) 4)}))
                        (finally (dev/release! owner held)))))
                  ;; Persist the whole file, then hash it under the same lease.
                  (let [held (hold root [0 size])
                        op (or (mem/persist! owner held) (refuse :persist))
                        cid (try (.force seg)
                                 (mem/signal! owner op :submit)
                                 (check (mem/signal! owner op :complete) :persist)
                                 (sha256 seg)
                                 (catch Throwable e
                                   (mem/signal! owner op :uncertain)
                                   (throw e))
                                 (finally (dev/release! owner held)))]
                    (check (mem/seal! owner root cid) :seal)
                    (check (mem/close! owner root) :close)
                    cid)))
          target (.resolve dir (str cid ".kvsnap"))]
      (Files/setPosixFilePermissions tmp (PosixFilePermissions/fromString "r--r--r--"))
      (if (Files/exists target (make-array java.nio.file.LinkOption 0))
        (Files/delete tmp) ; same identity, same bytes
        (Files/move tmp target (into-array CopyOption [StandardCopyOption/ATOMIC_MOVE])))
      (fsync-directory! dir)
      {:cid cid :path target :bytes size :ms (/ (- (System/nanoTime) t0) 1e6)})))

;; Import

(defn check-manifest
  "The plan's expectations, checked before any transfer."
  [{:keys [d page-size pages-per-sequence] :as config} m size]
  (let [{:strs [tokens slabs header-bytes]} m
        bytes (when (int? tokens) (* tokens d 4))]
    (check (and (= "raster.kv-snapshot" (m "format")) (= 2 (m "version"))
                (= "float32" (m "dtype")) (= "little-endian" (m "byte-order"))
                (= ByteOrder/LITTLE_ENDIAN (ByteOrder/nativeOrder))
                (= "token-major" (m "layout")) (= d (m "d"))
                (pos-int? tokens) (= tokens (count (m "token-ids")))
                (nat-int? (m "start-position"))
                (<= (quot (+ tokens page-size -1) page-size) pages-per-sequence)
                (pos-int? header-bytes) (zero? (rem header-bytes align))
                (= (roots config) (mapv slab-root slabs))
                (every? (fn [[i {:strs [offset] :as s}]]
                          (and (= bytes (s "bytes")) (= offset (+ header-bytes (* i (up bytes))))))
                        (map-indexed vector slabs))
                (= size (file-bytes m)))
           :manifest)
    m))

(defn- libc [name ret & args]
  (let [f (.find (.defaultLookup (Linker/nativeLinker)) name)]
    (.downcallHandle (Linker/nativeLinker) (.get f) (FunctionDescriptor/of ret (into-array java.lang.foreign.MemoryLayout args))
                     (make-array Linker$Option 0))))

(def ^:private posix
  (delay {:open (libc "open" ValueLayout/JAVA_INT ValueLayout/ADDRESS ValueLayout/JAVA_INT)
          :close (libc "close" ValueLayout/JAVA_INT ValueLayout/JAVA_INT)
          :mmap (libc "mmap" ValueLayout/ADDRESS ValueLayout/ADDRESS ValueLayout/JAVA_LONG ValueLayout/JAVA_INT
                      ValueLayout/JAVA_INT ValueLayout/JAVA_INT ValueLayout/JAVA_LONG)
          :munmap (libc "munmap" ValueLayout/JAVA_INT ValueLayout/ADDRESS ValueLayout/JAVA_LONG)}))

(defn- call [k & args]
  (.invokeWithArguments ^java.lang.invoke.MethodHandle (@posix k) ^objects (into-array Object args)))

(defn- map-private
  "A copy-on-write mapping of a read-only descriptor. Writes, including the
  write pin a driver takes to register it, copy pages privately, so the file
  never changes through this mapping. Java maps privately only through a
  writable channel, hence libc."
  ^MemorySegment [^Path path size ^Arena arena]
  (with-open [scratch (Arena/ofConfined)]
    (let [fd (int (call :open (.allocateFrom scratch (str path)) (int 0)))]
      (check (not (neg? fd)) :open)
      (try
        (let [addr ^MemorySegment (call :mmap MemorySegment/NULL (long size) (int 3) (int 2) fd (long 0))]
          (check (not= -1 (.address addr)) :mmap)
          (.reinterpret addr (long size) arena
                        (reify java.util.function.Consumer
                          (accept [_ s] (call :munmap s (long size))))))
        (finally (call :close fd))))))

(defn verify!
  "Hash the mapped bytes against the identity. After a private mapping is
  registered, these are exactly the bytes the device will read."
  [{:keys [cid segment]}]
  (check (= cid (sha256 segment)) :content))

(defn open!
  "Map a sealed snapshot and attach it under [:snapshot cid]. :mapping is
  :read-only (default) or :private. With :verify? the whole file is hashed
  against its name first."
  [{:keys [owner config]} ^Path path {:keys [verify? mapping] :or {verify? true mapping :read-only}}]
  (let [file (str (.getFileName path))
        cid (second (re-matches #"([0-9a-f]{64})\.kvsnap" file))
        _ (check cid :name)
        arena (Arena/ofShared)]
    (try
      (let [^MemorySegment seg (case mapping
                                 :read-only (with-open [ch (FileChannel/open path (options StandardOpenOption/READ))]
                                              (.map ch FileChannel$MapMode/READ_ONLY 0 (.size ch) arena))
                                 :private (map-private path (Files/size path) arena))
            size (.byteSize seg)
            _ (check (and (pos? size) (zero? (rem size align))) :size)
            _ (check (= (seq magic) (seq (.toArray (.asSlice seg 0 8) ValueLayout/JAVA_BYTE))) :magic)
            n (.get seg ^java.lang.foreign.ValueLayout$OfInt int-le 8)
            _ (check (<= 0 n (- size 12)) :header)
            m (check-manifest config (boring/decode (.toArray (.asSlice seg 12 (long n)) ValueLayout/JAVA_BYTE)) size)
            _ (check (<= (+ 12 n) (m "header-bytes")) :header)
            t0 (System/nanoTime)
            _ (when verify? (check (= cid (sha256 seg)) :content))
            verify-ms (/ (- (System/nanoTime) t0) 1e6)
            root [:snapshot cid]]
        (check (mem/attach! owner root size {:kind :sealed :content cid}) :attach)
        {:root root :cid cid :segment seg :arena arena :manifest m :size size :mapping mapping
         :verify-ms verify-ms})
      (catch Throwable e (.close arena) (throw e)))))

(defn close!
  "Unmap. Refused while any use, including a registration pin, remains."
  [{:keys [owner]} {:keys [root ^Arena arena]}]
  (check (mem/close! owner root) :close)
  (.close arena))
