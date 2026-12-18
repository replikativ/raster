(ns host-transfer
  "Realizations of one logical transfer: sealed host root -> device pool,
  and device pool -> pack for export.
  Every transfer is a D2 copy write, so restored bytes carry the snapshot's
  content versions. The realizations differ only in how and when the
  completion facts arrive.

    :inherited  gpu/core range upload. Pinned staging allocated per call,
                stream synchronized, complete at return. Both providers.
    :pageable   cuMemcpyHtoDAsync from the mapping. The driver stages, so
                the source reads are done at return. Complete at an event.
    :staged     Explicit pinned ring, an owned D2 root. Host copy into a slot,
                then an async copy to the device. Slot reuse waits for the
                slot's event, and D2 refuses a reuse that does not.
    :direct     The mapping is registered once (read-only) and the device
                reads it by DMA. Reads end only at completion. Registration
                is an address-only pin, a lease held until unregistration.

  Export runs the other way. `ring-download` copies device pages into the
  same pinned ring and hands each slot to the pack writer as a published
  lease, oldest first (see kv-snapshot/write-pack!).

  The CUDA realizations issue into the runtime's stream through its
  ledger-aware native entry, so they order with recorded graphs."
  (:require [command-device :as dev]
            [d2.owner :as mem]
            [kv-snapshot :as kv]
            [paged-pool :as pool])
  (:import (java.lang.foreign MemorySegment)))

(defn- refuse [reason & [data]]
  (throw (ex-info "Invalid transfer" (merge {:declined reason} data))))

(defn- check [ok reason] (when-not ok (refuse reason)))

(defn- width [[lo hi]] (- hi lo))

;; CUDA access. Resolved lazily so OpenCL runs never load the CUDA runtime.

(def ^:dynamic *clock*
  "Diagnostic: nanoseconds per category, when bound to an atom."
  nil)

(defn- timed [k f]
  (if-let [c *clock*]
    (let [t0 (System/nanoTime) v (f)] (swap! c update k (fnil + 0) (- (System/nanoTime) t0)) v)
    (f)))

(defn- native! [op args]
  (timed :native #(@(requiring-resolve 'raster.gpu.cuda-runtime/native!) op args)))
(defn- cuda-state [] @@(requiring-resolve 'raster.gpu.cuda-runtime/state))
(defn- stream [] (:stream (cuda-state)))

(defn- driver! [symbol layouts args]
  (let [raw @(requiring-resolve 'raster.gpu.cuda-driver/raw!)
        in-context @(requiring-resolve 'raster.gpu.cuda-driver/in-context)]
    (in-context (:context (cuda-state)) #(raw symbol layouts args))))

(def ^:private read-only-registration 0x08) ; CU_MEMHOSTREGISTER_READ_ONLY

(defn read-only-registration?
  "CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED on device 0."
  []
  (let [PTR @(requiring-resolve 'raster.gpu.cuda-driver/PTR)
        I32 @(requiring-resolve 'raster.gpu.cuda-driver/I32)]
    (with-open [arena (java.lang.foreign.Arena/ofConfined)]
      (let [out (.allocate arena java.lang.foreign.ValueLayout/JAVA_INT)]
        (driver! "cuDeviceGetAttribute" [PTR I32 I32] [out (int 113) (int 0)])
        (= 1 (.get out java.lang.foreign.ValueLayout/JAVA_INT 0))))))

(defn register!
  "Page-lock the whole mapping once. The pin lease keeps the root open and
  its range readable for as long as the registration exists. A read-only
  mapping needs read-only registration. Without it, the driver's write pin
  requires a private mapping and copies every page at registration."
  [{:keys [owner]} {:keys [root size segment mapping] :as snap}]
  (check (or (= mapping :private) (read-only-registration?)) :read-only-registration)
  (let [pin (or (mem/retain! owner root [0 size]) (refuse :pin))
        PTR @(requiring-resolve 'raster.gpu.cuda-driver/PTR)
        I64 @(requiring-resolve 'raster.gpu.cuda-driver/I64)
        I32 @(requiring-resolve 'raster.gpu.cuda-driver/I32)]
    (try (driver! "cuMemHostRegister_v2" [PTR I64 I32]
                  [segment (long size) (int (if (= mapping :private) 0 read-only-registration))])
         (assoc snap :pin pin)
         (catch Throwable e (mem/release! owner pin) (throw e)))))

(defn unregister!
  "Refused while an operation still reads the root: it may be a DMA source."
  [{:keys [owner]} {:keys [root pin segment] :as snap}]
  (check pin :pin)
  (check (every? #(= :lease (:mode %)) (vals (get-in @owner [:memory root :uses]))) :in-flight)
  (driver! "cuMemHostUnregister" [@(requiring-resolve 'raster.gpu.cuda-driver/PTR)] [segment])
  (check (mem/release! owner pin) :pin)
  (dissoc snap :pin))

;; Staging ring

(defn make-ring!
  "slots x slot-bytes of page-locked host memory as one owned D2 root."
  [{:keys [owner]} slots slot-bytes]
  (let [root [:ring (str (random-uuid))]
        bytes (* slots slot-bytes)
        seg (.reinterpret ^MemorySegment (native! :host-allocate [bytes]) (long bytes))]
    (check (mem/attach! owner root bytes {:kind :owned}) :attach)
    {:root root :segment seg :slots slots :slot-bytes slot-bytes
     :events (vec (repeatedly slots #(native! :event-create [])))}))

(defn free-ring!
  [{:keys [owner]} {:keys [root segment events]}]
  (check (mem/close! owner root) :ring-busy)
  (doseq [e events] (native! :event-destroy [e]))
  (native! :host-free [segment]))

;; Transfers

(defn- reserve-copy!
  "A copy from a host range to a destination range. The op holds its own
  read, so the temporary source lease is released at once."
  [owner src span dst dst-span]
  (let [held (or (mem/retain! owner src span) (refuse :source {:root src :span span}))
        op (mem/reserve! owner [held] [[dst dst-span 0]])]
    (mem/release! owner held)
    (or op (refuse :conflict {:root dst :span dst-span}))))

(defn- drain!
  "Native failure with operations outstanding. Mark them ambiguous, drain
  the stream, then invalidate their destinations."
  [{:keys [rt owner]} ops e]
  (doseq [op ops] (mem/signal! owner op :uncertain))
  (try ((:synchronize-async! rt))
       (doseq [op ops] (mem/signal! owner op :failed))
       (catch Throwable cause (.addSuppressed e cause)))
  (throw e))

(defn- publish! [owner op]
  (or (first (mem/signal! owner op :publish)) (refuse :publish)))

(defn upload-arrays!
  "Explicit staging of heap arrays into whole device buffers. Each array is
  a host write into its own ring slot, then an async copy of that slot to
  its buffer. One event completes all of them. Replaces the inherited path's
  pinned allocation and stream synchronization per call. Returns one
  published lease per upload, in order."
  [{:keys [owner buffers] :as ctx} {:keys [root slots slot-bytes events] :as ring} uploads]
  (check (<= (count uploads) slots) :ring)
  (let [live (volatile! [])]
    (try
      (doseq [[k [id data]] (map-indexed vector uploads)
              :let [src (MemorySegment/ofArray data)
                    n (.byteSize src)
                    lo (* k slot-bytes)]]
        (check (and (<= n slot-bytes) (= n (:byte-size (buffers id)))) :upload-size)
        (let [host (or (mem/reserve! owner [] [[root [lo (+ lo n)]]]) (refuse :conflict {:root root}))]
          (vswap! live conj host)
          (MemorySegment/copy src 0 ^MemorySegment (:segment ring) (long lo) (long n))
          (check (mem/signal! owner host :submit) :submit)
          (let [slot (publish! owner host)
                _ (vswap! live pop)
                op (mem/reserve! owner [slot] [[id [0 n] 0]])]
            (mem/release! owner slot)
            (check op :conflict)
            (vswap! live conj op)
            (native! :upload-async [(:device-pointer (buffers id))
                                    (.asSlice ^MemorySegment (:segment ring) (long lo) (long n)) n (stream)])
            (check (mem/signal! owner op :submit) :submit))))
      (native! :event-record [(events 0) (stream)])
      (native! :event-sync [(events 0)])
      (catch Throwable e (drain! ctx @live e)))
    (mapv #(publish! owner %) @live)))

(defn with-upload-ring
  "Run f with ctx carrying :upload!, a ring-staged replacement for
  per-call uploads."
  [ctx slots slot-bytes f]
  (let [ring (make-ring! ctx slots slot-bytes)]
    (try (f (assoc ctx :upload! #(upload-arrays! ctx ring %)))
         (finally (free-ring! ctx ring)))))

(defn- inherited [{:keys [rt owner buffers]} items _ emit!]
  (doseq [{:keys [file pool src] dst :root :as item} items]
    (let [held (or (mem/retain! owner (:root src) file) (refuse :source))]
      (try
        (emit! item (first (dev/invoke! rt owner [held] [[dst pool 0]]
                                        #((:upload-range! rt) (buffers dst) (:segment src)
                                          {:src-element (quot (first file) 4)
                                           :dst-element (quot (first pool) 4)
                                           :elements (quot (width file) 4)})
                                        (constantly :success) nil)))
        (finally (mem/release! owner held))))))

(defn- streamed
  "Issue every copy, then one event: the in-order stream completes all of
  them before it. `reads-done?` says whether the source is consumed at
  return (pageable) or only at completion (registered DMA)."
  [reads-done?]
  (fn [{:keys [owner buffers] :as ctx} items _ emit!]
    (let [ops (volatile! [])
          event (native! :event-create [])]
      (try
        (try
          (doseq [{:keys [file pool src] dst :root :as item} items]
            (let [op (reserve-copy! owner (:root src) file dst pool)]
              (vswap! ops conj [op item])
              (native! :upload-async [(+ (:device-pointer (buffers dst)) (first pool))
                                      (.asSlice ^MemorySegment (:segment src) (long (first file)) (long (width file)))
                                      (width file) (stream)])
              (check (mem/signal! owner op :submit) :submit)
              (when reads-done? (check (mem/signal! owner op :reads-done) :reads-done))))
          (native! :event-record [event (stream)])
          (native! :event-sync [event])
          (catch Throwable e (drain! ctx (map first @ops) e)))
        (doseq [[op item] @ops] (emit! item (publish! owner op)))
        (finally (native! :event-destroy [event]))))))

(defn- staged
  [{:keys [owner buffers] :as ctx} items {:keys [slots slot-bytes events] :as ring} emit!]
  (check ring :ring)
  (let [pending (volatile! (vec (repeat slots nil)))
        live (volatile! #{})
        reserve! (fn [op] (vswap! live conj op) op)
        publish (fn [op] (let [t (publish! owner op)] (vswap! live disj op) t))
        settle! (fn [i]
                  (when-let [[op item] (@pending i)]
                    (native! :event-sync [(events i)])
                    (vswap! pending assoc i nil)
                    (emit! item (publish op))))]
    (try
      (doseq [[k {:keys [file pool src] dst :root :as item}] (map-indexed vector items)
              :let [i (rem k slots) lo (* i slot-bytes) n (width file)]]
        (check (<= n slot-bytes) :chunk)
        (settle! i)
        ;; Host copy into the slot. Complete when the copy returns.
        (let [host (reserve! (reserve-copy! owner (:root src) file (:root ring) [lo (+ lo n)]))
              _ (MemorySegment/copy ^MemorySegment (:segment src) (long (first file))
                                    ^MemorySegment (:segment ring) (long lo) (long n))
              _ (check (mem/signal! owner host :submit) :submit)
              slot (publish host)
              op (mem/reserve! owner [slot] [[dst pool 0]])]
          (mem/release! owner slot)
          (check op :conflict)
          (reserve! op)
          (vswap! pending assoc i [op item])
          (native! :upload-async [(+ (:device-pointer (buffers dst)) (first pool))
                                  (.asSlice ^MemorySegment (:segment ring) (long lo) (long n)) n (stream)])
          (check (mem/signal! owner op :submit) :submit)
          (native! :event-record [(events i) (stream)])))
      (doseq [i (range slots)] (settle! i))
      (catch Throwable e (drain! ctx @live e)))))

(defn- direct [ctx items ring emit!]
  (check (every? (comp :pin :src) items) :unregistered)
  ((streamed false) ctx items ring emit!))

(def realizations
  {:inherited inherited :pageable (streamed true) :staged staged :direct direct})

(defn- split
  "Split transfers into pieces of at most slot-bytes."
  [slot-bytes items]
  (mapcat (fn [{[flo fhi] :file [plo] :pool :as item}]
            (for [o (range 0 (- fhi flo) slot-bytes)
                  :let [m (min slot-bytes (- fhi flo o))]]
              (assoc item :file [(+ flo o) (+ flo o m)] :pool [(+ plo o) (+ plo o m)])))
          items))

(defn ring-download
  "Export realization: device-to-host copies into the pinned ring, one
  piece per slot, each completing at its slot's event. Pieces are handed to
  consume! in order, as the published lease of their slot. A slot is
  rewritten only after its consumer released that lease, which D2 enforces."
  [{:keys [root slots slot-bytes events] :as ring}]
  (fn [{:keys [owner buffers] :as ctx} pieces consume!]
    (let [pieces (split slot-bytes pieces)
          queue (volatile! clojure.lang.PersistentQueue/EMPTY)
          settle! (fn []
                    (let [[i op piece] (peek @queue)
                          lo (* i slot-bytes) n (width (:pool piece))]
                      (native! :event-sync [(events i)])
                      (vswap! queue pop)
                      (consume! piece (publish! owner op)
                                (.asSlice ^MemorySegment (:segment ring) (long lo) (long n)))))]
      (try
        (doseq [[k {:keys [src pool] :as piece}] (map-indexed vector pieces)
                :let [i (rem k slots) lo (* i slot-bytes) n (width pool)]]
          (when (= slots (count @queue)) (settle!))
          (let [op (reserve-copy! owner src pool root [lo (+ lo n)])]
            (vswap! queue conj [i op piece])
            (native! :download-async [(+ (:device-pointer (buffers src)) (first pool))
                                      (.asSlice ^MemorySegment (:segment ring) (long lo) (long n)) n (stream)])
            (check (mem/signal! owner op :submit) :submit)
            (native! :event-record [(events i) (stream)])))
        (while (seq @queue) (settle!))
        (catch Throwable e (drain! ctx (map second @queue) e))))))

(defn plan
  "Transfers restoring the chunks `js` of a route into `pages`, root by
  root. A chunk's rows are cut at pool page boundaries, so chunk and page
  sizes may differ. Coalescing joins pieces contiguous in both the pack and
  the pool."
  [{:keys [config]} route packs pages js coalesce?]
  (let [{:keys [d page-size]} config
        row (* 4 d) P page-size
        C (route "chunk-tokens")
        roots (kv/roots config)
        pieces (for [i (range (count roots))
                     :let [root (roots i)]
                     j js
                     :let [{:strs [pack index rows]} (get-in route ["chunks" j])
                           src (or (packs pack) (refuse :pack {:pack pack}))
                           [off] ((kv/chunk-ranges config (:manifest src) (:starts src) index) i)
                           t0 (* j C)]
                     ;; The chunk's first token, then every page boundary inside it.
                     ta (take-while #(< % (+ t0 rows)) (iterate #(* P (inc (quot % P))) t0))
                     :let [tb (min (+ t0 rows) (* P (inc (quot ta P))))
                           lo (+ (* (pages (quot ta P)) P row) (* (rem ta P) row))
                           flo (+ off (* (- ta t0) row))]]
                 {:root root :src src :file [flo (+ flo (* (- tb ta) row))] :pool [lo (+ lo (* (- tb ta) row))]})]
    (if coalesce?
      (reduce (fn [acc {:keys [root src file pool] :as x}]
                (let [y (peek acc)]
                  (if (and y (= root (:root y)) (identical? src (:src y))
                           (= (second (:file y)) (first file)) (= (second (:pool y)) (first pool)))
                    (conj (pop acc) (assoc y :file [(first (:file y)) (second file)]
                                           :pool [(first (:pool y)) (second pool)]))
                    (conj acc x))))
              [] pieces)
      (vec pieces))))

(defn- page-pieces
  "A transfer's pool span cut at page boundaries, as [page span]."
  [pb [lo hi]]
  (for [pg (range (quot lo pb) (inc (quot (dec hi) pb)))]
    [pg [(max lo (* pg pb)) (min hi (* (inc pg) pb))]]))

(defn route-packs
  "The packs a restore of `route` would read, given the chunks it reuses."
  [route]
  (set (map #(% "pack") (route "chunks"))))

(defn restore!
  "Install route manifest `route` as route `id` of page pool p. When chunk
  and page sizes agree, a chunk still resident in a routed page is shared,
  as a fork shares pages. Every other chunk is transferred into fresh pages
  from the open packs in `packs` (cid to handle). Published leases are cut
  to one lease per page. On failure every lease is released and fresh pages
  are poisoned before they return."
  [{:keys [owner config] :as ctx} p id route packs
   {:keys [realization coalesce? ring share?] :or {coalesce? true share? true}}]
  (let [{:keys [d page-size]} config
        row (* 4 d) pb (* row page-size)
        n (route "tokens")
        chunks (route "chunks")
        aligned? (= page-size (route "chunk-tokens"))
        ;; A page serves at most one logical page of the route.
        shared (if (and share? aligned?)
                 (timed :lookup #(first (reduce (fn [[out used] {:strs [cid rows]}]
                                  (let [pg (pool/resident-page p ctx cid rows)
                                        pg (when-not (used pg) pg)]
                                    [(conj out pg) (conj used pg)]))
                                [[] #{}] chunks)))
                 (vec (repeat (count chunks) nil)))
        needed (quot (+ n page-size -1) page-size)
        fresh (pool/take-pages! p (- needed (count (filter some? shared))))
        pages (loop [j 0 fresh (seq fresh) out []]
                (if (= j needed) out
                    (if-let [pg (get shared j)]
                      (recur (inc j) fresh (conj out pg))
                      (recur (inc j) (next fresh) (conj out (first fresh))))))
        rows-of (fn [j] (min page-size (- n (* j page-size))))
        js (vec (remove #(get shared %) (range (count chunks))))
        parts (volatile! {})
        emit! (fn [{dst :root :keys [pool]} lease]
                (timed :emit
                       #(let [cut (page-pieces pb pool)
                              ts (or (mem/narrow! owner lease (mapv second cut)) (refuse :narrow))]
                          (vswap! parts (fn [m] (reduce (fn [m [[pg span] t]] (update m [dst pg] (fnil conj []) [span t]))
                                                        m (map vector cut ts)))))))
        items (cond->> (timed :plan #(plan ctx route packs pages js coalesce?))
                (= realization :staged) (split (:slot-bytes ring)))
        t0 (System/nanoTime)]
    (try
      ;; Shared pages are retained in one transaction, all or none.
      (timed :share
             #(let [views (vec (for [[j pg] (map-indexed vector shared) :when pg root (kv/roots config)]
                                 [root pg [(* pg pb) (+ (* pg pb) (* row (rows-of j)))]]))
                    ts (or (mem/retain-all! owner (mapv (fn [[root _ span]] [root span]) views)) (refuse :share))]
                (vswap! parts into (map (fn [[root pg span] t] [[root pg] [[span t]]]) views ts))))
      ((or (realizations realization) (refuse :realization)) ctx items ring emit!)
      (let [ns (- (System/nanoTime) t0)
            ;; Pieces of one page from different transfers become one lease.
            leases (timed :join #(into {}
                         (for [[[root pg :as k] ps] @parts]
                           (let [ps (sort-by ffirst ps)
                                 lo (ffirst (first ps)) hi (second (first (peek (vec ps))))]
                             (check (every? (fn [[[_ a] [b]]] (= a b)) (partition 2 1 (map first ps))) :gap)
                             (if (= 1 (count ps))
                               [k (first ps)]
                               (let [t (or (mem/retain! owner root [lo hi]) (refuse :join))]
                                 (doseq [[_ x] ps] (mem/release! owner x))
                                 [k [[lo hi] t]]))))))]
        (vreset! parts (update-vals leases vector))
        (doseq [[[root pg] [[lo hi]]] leases]
          (check (= [lo hi] [(* pg pb) (+ (* pg pb) (* row (rows-of (.indexOf ^java.util.List pages pg))))]) :span))
        (timed :install #(pool/install! p ctx id {:start (route "start-position") :tokens (vec (route "token-ids"))
                                 :pages pages :leases leases}))
        (when aligned?
          (timed :note #(doseq [j js] (pool/note-chunk! p ctx (pages j) (rows-of j) (get-in chunks [j "cid"])))))
        {:pages pages :shared (count (filter some? shared)) :transfers (count items) :ns ns
         :bytes (reduce + (map (comp width :file) items))})
      (catch Throwable e
        (doseq [ps (vals @parts) [_ t] ps] (mem/release! owner t))
        (pool/return-pages! p ctx fresh)
        (throw e)))))
