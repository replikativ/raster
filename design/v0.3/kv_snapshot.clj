(ns kv-snapshot
  "A content-addressed K/V store of chunks, packs and routes.

  A chunk is the rows of one logical page across every root. Its identity is
  the BLAKE3 hash of a geometry tag followed by those rows, root by root,
  so chunks hash independently and in parallel. Every identity in the store
  is a BLAKE3 hash, through the C library (see blake3 below).

  A pack is a write-once file holding chunks. A header region of whole
  4096-byte pages holds the magic RSTRKP04, the manifest length as a
  little-endian int32 and a Boring manifest. The manifest lists the
  chunks with their identities and row counts, and one slab per root.
  Each slab starts 4096-aligned and holds the pack's chunks for that root
  back to back, [row][d] float32 little endian, zero padded to the next
  boundary. The pack's identity is the hash of its header region. The
  header commits to the chunk identities and the padding must be zero, so
  the identity determines every byte. The pack is named by its identity.

  A route is a small Boring file listing token ids, the start position and
  for every logical page its chunk, pack and index. It is named by the
  hash of its bytes. A fork's route refers to its parent's chunks, so
  shared prefixes are stored once.

  Export writes only chunks the store lacks. A page the pool knows to hold
  a stored chunk, by unchanged D2 versions, is neither downloaded nor
  hashed. The rest stream from a download realization through host
  staging: each piece is written with pwrite while its rows feed the
  chunks' hashers, and its writeback starts at once. The header follows
  with the final identities, then fsync and seal. See external-memory.md."
  (:require [boring.core :as boring]
            [command-device :as dev]
            [d2.owner :as mem]
            [paged-device :as pd]
            [paged-pool :as pool])
  (:import (java.lang.foreign Arena FunctionDescriptor Linker Linker$Option MemoryLayout MemorySegment
                            SymbolLookup ValueLayout)
           (java.lang.invoke MethodHandle)
           (java.nio ByteOrder)
           (java.nio.channels FileChannel FileChannel$MapMode)
           (java.nio.file CopyOption Files LinkOption OpenOption Path StandardCopyOption StandardOpenOption)
           (java.nio.file.attribute PosixFilePermissions)
           (java.util.concurrent Callable ExecutorService Executors ThreadFactory)))

(def align 4096)
(def ^:private magic (.getBytes "RSTRKP04" "US-ASCII"))
(def ^:private int-le (.withOrder ValueLayout/JAVA_INT ByteOrder/LITTLE_ENDIAN))

(defn- refuse [reason & [data]]
  (throw (ex-info "Invalid snapshot" (merge {:declined reason} data))))

(defn- check [ok reason & [data]] (when-not ok (refuse reason data)))

(defn- up [n] (* align (quot (+ n align -1) align)))

(defn- options [& xs] (into-array OpenOption xs))

(defn roots
  "Slab order: layer-major, K before V."
  [{:keys [layers]}]
  (vec (for [l (range layers) kind [:k :v]] (pd/root kind l))))

(defn- root-names [config] (mapv (fn [[kind l]] [(name kind) l]) (roots config)))

(defn slab-root [{:strs [root]}] (pd/root (keyword (first root)) (second root)))

(defn- hex [bytes] (apply str (map #(format "%02x" (bit-and % 0xff)) bytes)))

(def ^:private blake3
  "BLAKE3 from its C library, which selects SSE4.1, AVX2 or AVX-512 at run
  time. RASTER_BLAKE3 names the library file; otherwise libblake3.so is
  found on the loader path. See external-memory.md for building it."
  (delay
    (let [linker (Linker/nativeLinker)
          ^String lib (or (System/getenv "RASTER_BLAKE3") "libblake3.so")
          lookup (try (SymbolLookup/libraryLookup lib (Arena/global))
                      (catch IllegalArgumentException _
                        (refuse :blake3 {:library lib :hint "set RASTER_BLAKE3 or LD_LIBRARY_PATH"})))
          f (fn [sym & args]
              (.downcallHandle linker (.get (.find lookup sym))
                               (FunctionDescriptor/ofVoid (into-array MemoryLayout args))
                               (make-array Linker$Option 0)))]
      {:init (f "blake3_hasher_init" ValueLayout/ADDRESS)
       :update (f "blake3_hasher_update" ValueLayout/ADDRESS ValueLayout/ADDRESS ValueLayout/JAVA_LONG)
       :finalize (f "blake3_hasher_finalize" ValueLayout/ADDRESS ValueLayout/ADDRESS ValueLayout/JAVA_LONG)})))

;; sizeof(blake3_hasher) is 1912 bytes in 1.8; the allocation leaves room.
(def ^:private hasher-bytes 4096)

(defn- invoke [k & args]
  (.invokeWithArguments ^MethodHandle (k @blake3) ^objects (into-array Object args)))

(defn- native-copy ^MemorySegment [^Arena arena ^MemorySegment s]
  (if (.isNative s) s (.copyFrom (.allocate arena (.byteSize s)) s)))

(defn- hasher
  "A BLAKE3 hasher in arena, already fed `prefix`."
  ^MemorySegment [^Arena arena ^bytes prefix]
  (let [h (.allocate arena (long hasher-bytes) 64)]
    (invoke :init h)
    (invoke :update h (native-copy arena (MemorySegment/ofArray prefix)) (long (alength prefix)))
    h))

(defn- hasher-update! [^MemorySegment h ^MemorySegment s]
  (invoke :update h s (.byteSize s)))

(defn- hasher-hex [^MemorySegment h]
  (with-open [a (Arena/ofConfined)]
    (let [out (.allocate a 32)]
      (invoke :finalize h out (long 32))
      (hex (.toArray out ValueLayout/JAVA_BYTE)))))

(defn hash-segments
  "BLAKE3 of the concatenated segments, as hex. Heap segments are copied to
  native memory first, since the downcalls are not critical."
  [segments]
  (with-open [a (Arena/ofConfined)]
    (let [h (hasher a (byte-array 0))]
      (doseq [s segments] (hasher-update! h (native-copy a s)))
      (hasher-hex h))))

(defn content-id [^MemorySegment seg] (hash-segments [seg]))

(defn- fsync-directory! [^Path dir]
  (with-open [c (FileChannel/open dir (options StandardOpenOption/READ))]
    (.force c true)))

(defn- libc
  "A libc downcall, or nil where the symbol is absent. `variadic` is the
  index of the first variadic argument."
  [name ret & args]
  (let [[variadic args] (if (integer? (first args)) [(first args) (rest args)] [nil args])
        f (.find (.defaultLookup (Linker/nativeLinker)) name)]
    (when (.isPresent f)
      (.downcallHandle (Linker/nativeLinker) (.get f)
                       (FunctionDescriptor/of ret (into-array MemoryLayout args))
                       (if variadic
                         (into-array Linker$Option [(Linker$Option/firstVariadicArg (int variadic))])
                         (make-array Linker$Option 0))))))

(def ^:private posix
  (delay {:open (libc "open" ValueLayout/JAVA_INT ValueLayout/ADDRESS ValueLayout/JAVA_INT)
          :create (libc "open" ValueLayout/JAVA_INT 2 ValueLayout/ADDRESS ValueLayout/JAVA_INT ValueLayout/JAVA_INT)
          :pwrite (libc "pwrite" ValueLayout/JAVA_LONG ValueLayout/JAVA_INT ValueLayout/ADDRESS
                        ValueLayout/JAVA_LONG ValueLayout/JAVA_LONG)
          :fsync (libc "fsync" ValueLayout/JAVA_INT ValueLayout/JAVA_INT)
          ;; Linux only. A writeback hint: absent, it changes nothing but time.
          :sync-file-range (libc "sync_file_range" ValueLayout/JAVA_INT ValueLayout/JAVA_INT
                                 ValueLayout/JAVA_LONG ValueLayout/JAVA_LONG ValueLayout/JAVA_INT)
          :close (libc "close" ValueLayout/JAVA_INT ValueLayout/JAVA_INT)
          :mmap (libc "mmap" ValueLayout/ADDRESS ValueLayout/ADDRESS ValueLayout/JAVA_LONG ValueLayout/JAVA_INT
                      ValueLayout/JAVA_INT ValueLayout/JAVA_INT ValueLayout/JAVA_LONG)
          :munmap (libc "munmap" ValueLayout/JAVA_INT ValueLayout/ADDRESS ValueLayout/JAVA_LONG)}))

(defn- call [k & args]
  (.invokeWithArguments ^java.lang.invoke.MethodHandle (@posix k) ^objects (into-array Object args)))

(defn- create-file!
  "A new file opened for writing. Refuses an existing path."
  [^Path path]
  (with-open [a (Arena/ofConfined)]
    ;; O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode 0644
    (let [fd (int (call :create (.allocateFrom a (str path)) (int 02000301) (int 0644)))]
      (check (not (neg? fd)) :io {:call "open" :path (str path)})
      fd)))

(defn- write-at!
  "pwrite all of a native segment at pos, then start its writeback, so the
  final fsync waits only for the tail."
  [fd ^MemorySegment seg pos]
  (loop [off 0]
    (when (< off (.byteSize seg))
      (let [n (long (call :pwrite (int fd) (.asSlice seg (long off)) (long (- (.byteSize seg) off)) (long (+ pos off))))]
        (check (pos? n) :io {:call "pwrite"})
        (recur (+ off n)))))
  (when (:sync-file-range @posix)
    (call :sync-file-range (int fd) (long pos) (.byteSize seg) (int 2)))) ; SYNC_FILE_RANGE_WRITE

(defn- fsync! [fd] (check (zero? (int (call :fsync (int fd)))) :io {:call "fsync"}))

(deftype ^:private Fd [fd]
  java.io.Closeable
  (close [_] (call :close (int fd))))

;; Store

(defn- scan-pack-headers [^Path dir]
  (with-open [files (Files/newDirectoryStream dir "*.kvpack")]
    (doall
     (for [^Path path files
           :let [cid (second (re-matches #"([0-9a-f]{64})\.kvpack" (str (.getFileName path))))]
           :when cid]
       (with-open [arena (Arena/ofConfined)]
         (let [^MemorySegment seg (with-open [ch (FileChannel/open path (options StandardOpenOption/READ))]
                                    (.map ch FileChannel$MapMode/READ_ONLY 0 (.size ch) arena))
               n (.get seg ^java.lang.foreign.ValueLayout$OfInt int-le 8)
               m (boring/decode (.toArray (.asSlice seg 12 (long n)) ValueLayout/JAVA_BYTE))]
           [cid (m "chunks")]))))))

(defn store
  "Open a store directory. Chunk locations come from the pack headers.
  Hashing runs on `hash-threads` daemon threads."
  [^Path dir {:keys [hash-threads] :or {hash-threads 8}}]
  (let [factory (reify ThreadFactory
                  (newThread [_ r] (doto (Thread. ^Runnable r "kv-hash") (.setDaemon true))))]
    (atom {:dir dir
           :executor (Executors/newFixedThreadPool hash-threads factory)
           :chunks (into {} (for [[pack chunks] (scan-pack-headers dir)
                                  [k {:strs [cid]}] (map-indexed vector chunks)]
                              [cid [pack k]]))})))

(defn close-store! [store] (.shutdown ^ExecutorService (:executor @store)))

(defn- submit-all
  "Start thunks on the store's hashing threads."
  [store thunks]
  (mapv #(.submit ^ExecutorService (:executor @store) ^Callable (reify Callable (call [_] (%)))) thunks))

(defn- await-all [futures] (mapv #(.get ^java.util.concurrent.Future %) futures))

(defn- in-parallel
  "Run thunks on the store's hashing threads and return their results."
  [store thunks]
  (await-all (submit-all store thunks)))

;; Chunks and packs

(defn- chunk-tag [{:keys [d] :as config} rows]
  (.getBytes (str "raster.kv-chunk/4 blake3 float32 little-endian d=" d " roots=" (count (roots config))
                  " rows=" rows "\n") "US-ASCII"))

(defn- chunk-digest
  "Identity of one chunk from its row range in every slab."
  [config ^MemorySegment seg rows ranges]
  (hash-segments (cons (MemorySegment/ofArray ^bytes (chunk-tag config rows))
                       (for [[off len] ranges] (.asSlice seg (long off) (long len))))))

(defn- pack-manifest [{:keys [d page-size] :as config} chunks header]
  (let [row (* 4 d)
        bytes (* row (reduce + (map #(% "rows") chunks)))]
    {"format" "raster.kv-pack" "version" 4 "hash" "blake3" "dtype" "float32" "byte-order" "little-endian"
     "layout" "root-major" "d" d "chunk-tokens" page-size "header-bytes" header
     "chunks" (vec chunks)
     "slabs" (vec (map-indexed (fn [i r] {"root" r "offset" (+ header (* i (up bytes))) "bytes" bytes})
                               (root-names config)))}))

(defn- encode-header
  "The manifest records its own header size, so grow until it fits.
  Identities have a fixed length, so distinct placeholders bound the final
  size."
  [config chunks]
  (loop [h align]
    (let [m (pack-manifest config chunks h) bs (boring/encode m)]
      (if (<= (+ 12 (alength bs)) h) [m bs] (recur (up (+ 12 (alength bs))))))))

(defn- pack-bytes [m]
  (let [{:strs [offset bytes]} (peek (m "slabs"))] (+ offset (up bytes))))

(defn row-starts
  "Rows preceding each chunk of pack manifest m, plus the total."
  [m]
  (vec (reductions + 0 (map #(% "rows") (m "chunks")))))

(defn chunk-ranges
  "Byte ranges of chunk k in every slab of pack manifest m. Pass the
  row-starts of m when calling repeatedly."
  ([config m k] (chunk-ranges config m (row-starts m) k))
  ([{:keys [d]} m starts k]
   (let [row (* 4 d)
         before (starts k)
         rows (- (starts (inc k)) before)]
     (mapv (fn [{:strs [offset]}] [(+ offset (* before row)) (* rows row)]) (m "slabs")))))

(defn- header-bytes
  "The header region: magic, manifest length, manifest, zero fill."
  ^bytes [^bytes mbytes header]
  (let [out (byte-array header)
        seg (MemorySegment/ofArray out)]
    (System/arraycopy magic 0 out 0 8)
    (.set seg ^java.lang.foreign.ValueLayout$OfInt (.withByteAlignment ^java.lang.foreign.ValueLayout$OfInt int-le 1)
          8 (int (alength mbytes)))
    (System/arraycopy mbytes 0 out 12 (alength mbytes))
    out))

(defn- seal-file!
  "Make a written file read-only and publish it under its identity."
  [^Path tmp ^Path dir name]
  (let [target (.resolve dir ^String name)]
    (Files/setPosixFilePermissions tmp (PosixFilePermissions/fromString "r--r--r--"))
    (if (Files/exists target (make-array LinkOption 0))
      (Files/delete tmp)                  ; same identity, same bytes
      (Files/move tmp target (into-array CopyOption [StandardCopyOption/ATOMIC_MOVE])))
    (fsync-directory! dir)
    target))

;; Download realizations deliver the pieces of an export to `consume!`,
;; strictly in the order given: (consume! piece lease segment). The lease
;; is a published read of host staging holding the piece's bytes, which
;; consume! releases. A realization is (fn [ctx pieces consume!]).

(def ^:private staging-bytes (* 4 1024 1024))

(defn inherited-download
  "gpu/core range downloads into one native staging buffer, an owned D2
  root. Both providers."
  [{:keys [rt owner buffers]} pieces consume!]
  (let [root [:staging (str (random-uuid))]]
    (check (mem/attach! owner root staging-bytes {:kind :owned}) :attach)
    (with-open [arena (Arena/ofShared)]   ; hashed on the store's threads
      (let [staging (.allocate arena (long staging-bytes) (long align))]
        (doseq [{:keys [src pool] :as piece} pieces
                [lo hi] (for [o (range (first pool) (second pool) staging-bytes)]
                          [o (min (second pool) (+ o staging-bytes))])
                :let [n (- hi lo)
                      flo (+ (first (:file piece)) (- lo (first pool)))
                      held (or (mem/retain! owner src [lo hi]) (refuse :lease {:root src :span [lo hi]}))
                      [lease] (try (dev/invoke! rt owner [held] [[root [0 n] 0]]
                                                #((:download-range! rt) (buffers src) staging
                                                  {:src-element (quot lo 4) :elements (quot n 4)})
                                                (constantly :success) nil)
                                   (finally (dev/release! owner held)))]]
          (consume! (assoc piece :pool [lo hi] :file [flo (+ flo n)]) lease (.asSlice staging 0 (long n))))))
    (check (mem/close! owner root) :staging)))

(defn- write-pack!
  "Write the chunks of logical pages `js` of a route into one sealed pack.
  Pieces arrive from `download` in file order. Each piece is hashed into its
  chunks' hashers while it is in staging, then written with pwrite. Header
  last, then force, seal and publish. Returns {:cid :cids :bytes}."
  [{:keys [owner config] :as ctx} {:keys [pages]} rows-of js store download]
  (let [{:keys [d page-size]} config
        row (* 4 d) pb (* row page-size)
        ;; Distinct placeholders: Boring shares repeated strings, so equal
        ;; ones would undersize the header.
        placeholder (mapv (fn [k j] {"cid" (format "%064x" k) "rows" (rows-of j)}) (range) js)
        [m0] (encode-header config placeholder)
        starts (row-starts m0)
        header (m0 "header-bytes")
        size (pack-bytes m0)
        dir (:dir @store)
        root [:export (str (random-uuid))]
        tmp (.resolve ^Path dir (str "." (second root) ".tmp"))
        ranges (mapv #(chunk-ranges config m0 starts %) (range (count js)))
        ;; Consecutive chunks on consecutive pages form one contiguous
        ;; piece per root. Every page of a route but the last is full; the
        ;; fullness test only states that assumption.
        runs (reduce (fn [rs [k j]]
                       (let [[k0 j0 c :as r] (peek rs)]
                         (if (and r (= j (+ j0 c)) (= (pages j) (inc (pages (dec j))))
                                  (= page-size (rows-of (dec j))))
                           (conj (pop rs) [k0 j0 (inc c)])
                           (conj rs [k j 1]))))
                     [] (map-indexed vector js))
        pieces (vec (for [[i slab] (map-indexed vector (m0 "slabs"))
                          [k j n] runs
                          :let [flo (first ((ranges k) i))
                                bytes (reduce + (map #(* row (rows-of (+ j %))) (range n)))
                                plo (* (pages j) pb)]]
                      {:src (slab-root slab) :slab i :pool [plo (+ plo bytes)] :file [flo (+ flo bytes)]}))
        host-write! (fn [reads writes f]
                      (doseq [t (dev/invoke! (:rt ctx) owner reads writes f (constantly :success) nil)]
                        (dev/release! owner t)))]
    (check (mem/attach! owner root size {:kind :persistent}) :attach)
    (let [result
          (with-open [arena (Arena/ofShared)
                      file (Fd. (create-file! tmp))]
            (let [fd (.-fd file)
                  hashers (mapv #(hasher arena (chunk-tag config (rows-of %))) js)
                  cursor (volatile! header)
                  consume! (fn [{:keys [slab] [flo fhi] :file} lease ^MemorySegment bytes]
                             (try
                               (check (<= @cursor flo) :order)
                               (vreset! cursor fhi)
                               ;; Every chunk this piece covers is hashed in parallel
                               ;; while the piece is written. Both read under the lease.
                               (let [hashing (submit-all store
                                                         (for [[k r] (map-indexed vector ranges)
                                                               :let [[off len] (r slab) lo (max flo off) hi (min fhi (+ off len))]
                                                               :when (< lo hi)]
                                                           #(hasher-update! (hashers k) (.asSlice bytes (long (- lo flo)) (long (- hi lo))))))]
                                 (try (host-write! [lease] [[root [flo fhi] 0]] #(write-at! fd bytes flo))
                                      (finally (await-all hashing))))
                               (finally (dev/release! owner lease))))]
              (download ctx pieces consume!)
              (check (= @cursor (second (:file (peek pieces)))) :order)
              (doseq [{:strs [offset bytes]} (m0 "slabs") :when (< bytes (up bytes))
                      :let [lo (+ offset bytes) n (- (up bytes) bytes)]]
                (host-write! [] [[root [lo (+ lo n)]]]
                             #(write-at! fd (.allocate arena (long n)) lo)))
              (let [cids (mapv hasher-hex hashers)
                    m (pack-manifest config (mapv #(hash-map "cid" %1 "rows" (rows-of %2)) cids js) header)
                    mbytes (boring/encode m)
                    _ (check (<= (+ 12 (alength mbytes)) header) :header)
                    hbytes (header-bytes mbytes header)
                    _ (host-write! [] [[root [0 header]]]
                                   #(write-at! fd (.copyFrom (.allocate arena (long header)) (MemorySegment/ofArray hbytes)) 0))
                    held (or (mem/retain! owner root [0 size]) (refuse :lease {:root root}))
                    op (or (mem/persist! owner held) (refuse :persist))
                    cid (try (fsync! fd)
                             (mem/signal! owner op :submit)
                             (check (mem/signal! owner op :complete) :persist)
                             (content-id (MemorySegment/ofArray hbytes))
                             (catch Throwable e (mem/signal! owner op :uncertain) (throw e))
                             (finally (dev/release! owner held)))]
                (check (mem/seal! owner root cid) :seal)
                (check (mem/close! owner root) :close)
                {:cid cid :cids cids :bytes size})))]
      (seal-file! tmp dir (str (:cid result) ".kvpack"))
      (swap! store update :chunks
             (fn [index] (reduce (fn [ix [k c]] (if (ix c) ix (assoc ix c [(:cid result) k])))
                                 index (map-indexed vector (:cids result)))))
      result)))

(defn export!
  "Persist route `id` of page pool p into the store. Chunks the store
  already holds are referenced, not written. Returns {:route :pack :fresh
  :reused :ms}. `download` realizes the device-to-host transfers, by default
  inherited-download."
  ([ctx p id store] (export! ctx p id store {}))
  ([{:keys [config] :as ctx} p id store {:keys [download] :or {download inherited-download}}]
  (let [{:keys [pages tokens start leases] :as r} (pool/route p id)
        _ (check (and r (seq tokens)) :route)
        {:keys [page-size]} config
        n (count tokens)
        rows-of (fn [j] (min page-size (- n (* j page-size))))
        t0 (System/nanoTime)
        _ (check (= (set (keys leases)) (set (for [root (roots config) page pages] [root page]))) :route)
        known (mapv #(pool/chunk-at p ctx (pages %) (rows-of %) (:chunks @store)) (range (count pages)))
        fresh (vec (remove known (range (count pages))))
        pack (when (seq fresh) (write-pack! ctx r rows-of fresh store download))
        cids (reduce (fn [v [j c]] (assoc v j c)) known (map vector fresh (:cids pack)))
        manifest {"format" "raster.kv-route" "version" 4 "hash" "blake3" "d" (:d config) "roots" (root-names config)
                  "chunk-tokens" page-size "tokens" n "token-ids" (vec tokens) "start-position" start
                  "chunks" (mapv (fn [j c] (let [[pk k] (get-in @store [:chunks c])]
                                             {"cid" c "pack" pk "index" k "rows" (rows-of j)}))
                                 (range (count pages)) cids)}
        bytes (boring/encode manifest)
        cid (content-id (MemorySegment/ofArray ^bytes bytes))
        dir (:dir @store)
        tmp (.resolve ^Path dir (str "." (random-uuid) ".tmp"))]
    (with-open [ch (FileChannel/open tmp (options StandardOpenOption/CREATE_NEW StandardOpenOption/WRITE))]
      (.write ch (java.nio.ByteBuffer/wrap bytes))
      (.force ch true))
    (seal-file! tmp dir (str cid ".kvroute"))
    (doseq [j fresh] (pool/note-chunk! p ctx (pages j) (rows-of j) (cids j)))
    {:route cid :pack (:cid pack) :fresh (count fresh) :reused (- (count pages) (count fresh))
     :ms (/ (- (System/nanoTime) t0) 1e6)})))

;; Import

(defn read-route
  "Read and check a route against its name and the pool geometry."
  [store {:keys [d page-size pages-per-sequence] :as config} cid]
  (let [bytes (Files/readAllBytes (.resolve ^Path (:dir @store) (str cid ".kvroute")))
        _ (check (= cid (content-id (MemorySegment/ofArray ^bytes bytes))) :content {:route cid})
        m (boring/decode bytes)
        {:strs [tokens chunks] C "chunk-tokens"} m]
    (check (and (= "raster.kv-route" (m "format")) (= 4 (m "version")) (= "blake3" (m "hash")) (= d (m "d"))
                (= (root-names config) (m "roots")) (pos-int? C) (pos-int? tokens)
                (= tokens (count (m "token-ids"))) (nat-int? (m "start-position"))
                (= (count chunks) (quot (+ tokens C -1) C))
                (every? (fn [[j {:strs [rows]}]] (= rows (min C (- tokens (* j C))))) (map-indexed vector chunks))
                (<= (quot (+ tokens page-size -1) page-size) pages-per-sequence))
           :manifest {:route cid})
    (assoc m "cid" cid)))

(defn check-pack-manifest
  "The plan's expectations, checked before any transfer."
  [{:keys [d] :as config} m size]
  (let [{:strs [chunks slabs header-bytes]} m
        rows (reduce + (map #(% "rows") chunks))
        bytes (* rows d 4)]
    (check (and (= "raster.kv-pack" (m "format")) (= 4 (m "version")) (= "blake3" (m "hash"))
                (= "float32" (m "dtype")) (= "little-endian" (m "byte-order"))
                (= ByteOrder/LITTLE_ENDIAN (ByteOrder/nativeOrder))
                (= "root-major" (m "layout")) (= d (m "d")) (pos-int? (m "chunk-tokens"))
                (seq chunks) (every? #(<= 1 (% "rows") (m "chunk-tokens")) chunks)
                (pos-int? header-bytes) (zero? (rem header-bytes align))
                (= (root-names config) (mapv #(% "root") slabs))
                (every? (fn [[i {:strs [offset] :as s}]]
                          (and (= bytes (s "bytes")) (= offset (+ header-bytes (* i (up bytes))))))
                        (map-indexed vector slabs))
                (= size (pack-bytes m)))
           :manifest)
    m))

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
  "Hash chunks k of an open pack in parallel against their identities, and
  check that the padding is zero. After a private mapping is registered,
  these are exactly the bytes the device will read."
  [store {:keys [segment manifest config starts]} ks]
  (let [^MemorySegment seg segment
        results (in-parallel store
                             (for [k ks :let [{:strs [cid rows]} (get-in manifest ["chunks" k])]]
                               #(= cid (chunk-digest config seg rows (chunk-ranges config manifest starts k)))))
        bad (keep (fn [[k ok]] (when-not ok k)) (map vector ks results))]
    (check (empty? bad) :content {:chunks (mapv #(get-in manifest ["chunks" % "cid"]) bad)})
    (doseq [{:strs [offset bytes]} (manifest "slabs")
            :let [lo (+ offset bytes) n (- (up bytes) bytes)]
            :when (pos? n)]
      (check (= -1 (.mismatch (.asSlice seg (long lo) (long n))
                              (MemorySegment/ofArray (byte-array n))))
             :padding))))

(defn open-pack!
  "Map a pack and attach it as a sealed root [:pack cid]. The header is
  always checked against the name. Chunks are verified by verify!.
  :mapping is :read-only (default) or :private."
  [{:keys [owner config]} store cid {:keys [mapping] :or {mapping :read-only}}]
  (let [path (.resolve ^Path (:dir @store) (str cid ".kvpack"))
        arena (Arena/ofShared)]
    (try
      (let [^MemorySegment seg (case mapping
                                 :read-only (with-open [ch (FileChannel/open path (options StandardOpenOption/READ))]
                                              (.map ch FileChannel$MapMode/READ_ONLY 0 (.size ch) arena))
                                 :private (map-private path (Files/size path) arena))
            size (.byteSize seg)
            _ (check (and (> size 12) (zero? (rem size align))) :size)
            _ (check (= (seq magic) (seq (.toArray (.asSlice seg 0 8) ValueLayout/JAVA_BYTE))) :magic)
            n (.get seg ^java.lang.foreign.ValueLayout$OfInt int-le 8)
            _ (check (<= 0 n (- size 12)) :header)
            m (check-pack-manifest config (boring/decode (.toArray (.asSlice seg 12 (long n)) ValueLayout/JAVA_BYTE)) size)
            header (m "header-bytes")
            _ (check (<= (+ 12 n) header) :header)
            _ (check (= cid (content-id (.asSlice seg 0 (long header)))) :content {:pack cid})
            root [:pack cid]]
        (check (mem/attach! owner root size {:kind :sealed :content cid}) :attach)
        {:root root :cid cid :segment seg :arena arena :manifest m :size size :mapping mapping
         :config config :starts (row-starts m)})
      (catch Throwable e (.close arena) (throw e)))))

(defn close-pack!
  "Unmap. Refused while any use, including a registration pin, remains."
  [{:keys [owner]} {:keys [root ^Arena arena]}]
  (check (mem/close! owner root) :close)
  (.close arena))
