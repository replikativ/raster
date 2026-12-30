(ns raster.gpu.device
  "Arrays that live on a device, and compiled programs that take and give them.

    (with-open [gpu (device/open)]
      (let [step (device/load gpu program {:permissions #{:reassociate :target-functions}})
            x (device/put gpu (float-array …)) t (device/put gpu (float-array …))]
        (let [[loss x] (step x t 0.1)]
          (device/fetch x))))

  `raster.runtime.owner` admits every access. An array that a program writes in
  place is used up by the call, which gives the new one; an old handle is
  refused, as is one array for two arguments of which one is written. Nothing
  copies an array but `put` and `fetch`.

  A device does one operation at a time, on whichever thread, and an operation
  returns when the device is done. When a launch or a copy fails, nobody knows
  what still runs, so its buffers stay out of use until the device is closed, and
  its host memory stays reserved until a confirmed drain."
  (:refer-clojure :exclude [load])
  (:require [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.input-storage :as storage]
            [raster.compiler.passes.execution :as execution]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.scope :as scope]
            [raster.compiler.passes.simplify :as simplify]
            [raster.compiler.target :as target]
            [raster.runtime.hardware-catalogue :as catalogue]
            [raster.runtime.owner :as owner])
  (:import [java.lang.foreign Arena MemorySegment]))

(set! *warn-on-reflection* true)

;; For encoded input handles the length counts physical octets.
(defn- bytes-of [dtype] (if (map? dtype) 1 (ir/element-bytes dtype)))

(defn host-dtype
  "Device carrier of a supported primitive array, or nil."
  [xs]
  (condp instance? xs float/1 :float double/1 :double long/1 :long nil))

(defn- new-array [dtype n]
  (if (map? dtype) (byte-array n)
      (case dtype :float (float-array n) :double (double-array n) :long (long-array n))))

(defn- on-heap ^MemorySegment [xs]
  (case (host-dtype xs) :float (MemorySegment/ofArray ^float/1 xs) :double (MemorySegment/ofArray ^double/1 xs)
        :long (MemorySegment/ofArray ^long/1 xs)
        (MemorySegment/ofArray ^byte/1 xs)))

(defn- attempt!
  "Try every cleanup exactly once and preserve the original failure."
  [failure f]
  (try (f)
       (catch Throwable e
         (if-let [^Throwable first @failure]
           (when-not (identical? first e) (.addSuppressed first e))
           (vreset! failure e)))))

;; `state` has {:addresses {root [address capacity]} :free {capacity [root …]} :next n}.
;; Its monitor covers each operation from the admission to the last clean-up.
(defn- close-device! [provider state]
  (locking state
    (when-not (:closed @state)
      (let [{:keys [addresses modules pending-host recordings pending-graphs]} @state
            failure (volatile! nil)
            attempt (partial attempt! failure)]
        ;; Nothing is tried twice: a free that failed may have happened.
        (swap! state assoc :closed true :addresses {} :free {} :modules [] :pending-host [] :recordings {} :pending-graphs [])
        (attempt (:wait provider))
        ;; While something may still run, only the end of the context ends the
        ;; use of its buffers and its code.
        (when-not @failure
          (doseq [graph (concat pending-graphs (keep :graph (mapcat val recordings)))]
            (attempt #((:destroy-recording provider) graph)))
          (doseq [^Arena arena pending-host] (attempt #(.close arena)))
          (doseq [[_ [address]] addresses] (attempt #((:free provider) address)))
          (doseq [m modules] (attempt #((:unload provider) m))))
        (attempt (:close provider))
        (some-> ^Throwable @failure throw)))))

(deftype Device [provider memory state cut]
  java.io.Closeable
  (close [_] (close-device! provider state)))

;; An array on a device: `lease` lets its holder read the bytes from 0 to its size.
(deftype DeviceArray [^Device device root dtype ^long length lease])

(defmethod print-method DeviceArray [^DeviceArray a ^java.io.Writer w]
  (.write w (str "#<DeviceArray " (if (map? (.-dtype a)) (.-dtype a) (name (.-dtype a))) " " (.-length a) ">")))

(defn- refuse! [reason data] (throw (ex-info "Refused by the device" (assoc data :reason reason))))

(defn cut "The fixed partition of cooperative folds on this device." [^Device device] (.-cut device))

(defn toolchain
  "The provider's compiler identity for explicit tuning only. Unknown disables persistence."
  [^Device device]
  (when-let [identify (:toolchain (.-provider device))] (identify)))

(defn profile
  "Portable facts of this device, optionally including explicit measured rates.
  A model substring can designate a different chip. Use only exact catalogue matches."
  ([device] (profile device nil))
  ([^Device device measured]
   (let [{:keys [target facts]} (.-provider device)]
     (target/device-profile target facts (get catalogue/gpu-catalogue (:name facts)) measured))))

(defn- width-limit [{:keys [max-workgroup-size max-block-dimensions]}]
  (let [limits (keep identity [max-workgroup-size (first max-block-dimensions)])]
    (when (seq limits) (apply min limits))))

(defn open
  "A device from `provider`, by default the first CUDA device. `cut` says
  how a fold is cut for work-groups (`schedule/blocks`), whose width is one of the device."
  ([] (open ((requiring-resolve 'raster.gpu.cuda-provider/open)) schedule/default-cut))
  ([provider cut]
   (let [{:keys [width]} (schedule/check-cut cut) most (width-limit (:facts provider))]
     (when (and most (< most width)) (refuse! :cut {:cut cut :max-workgroup-size most}))
     (Device. provider (owner/owner {}) (atom {:addresses {} :free {} :next 0 :modules []}) cut))))

(defn- operation
  "Run f as the only operation of the device, which has to be open."
  [^Device device f]
  (locking (.-state device)
    (when (:closed @(.-state device)) (refuse! :closed {}))
    (f)))

(defn- pool-bytes [{:keys [addresses free]}]
  (let [reserved (reduce + 0 (map second (vals addresses)))
        available (reduce-kv (fn [total size roots] (+ total (* size (count roots)))) 0 free)]
    {:reserved reserved :free available :in-use (- reserved available)}))

(defn measure-memory
  "Run a zero-argument function and report :result, :start, :end and
  componentwise :peak capacities in bytes. Counts every change to this
  device's buffer pool during the interval, including other threads.
  :reserved includes reusable :free buffers. :in-use includes workspace
  and any buffers held after a failed operation. Excludes driver overhead,
  modules and host allocations. Observation adds work to each pool change."
  [^Device device f]
  (let [state (.-state device)
        key (Object.)
        peak (volatile! {})
        observe (fn [_ _ _ after] (vswap! peak (partial merge-with max) (pool-bytes after)))
        start (operation device
                         (fn []
                           (vreset! peak (pool-bytes @state))
                           (add-watch state key observe)
                           @peak))]
    (try
      (let [result (f)]
        (locking state
          {:result result :start start :end (pool-bytes @state) :peak @peak}))
      (finally (locking state (remove-watch state key))))))

(defn- capacity [bytes] (* 256 (max 1 (quot (+ bytes 255) 256))))

(defn pool-capacities
  "Rounded bytes per logical allocation of an execution plan. Count each
  fresh allocation once. Inputs may already be held or alias each other."
  [plan]
  (update-vals (:capacities plan) capacity))

(defn- release-free! [^Device device]
  (let [state (.-state device)]
    ;; An idle executable can reference a pool address. Forget it
    ;; before any physical allocation goes back to the provider.
    (let [entries (mapcat val (:recordings @state))
          failure (volatile! nil)]
      (swap! state assoc :recordings {})
      (doseq [g (keep :graph entries)]
        (attempt! failure #((:destroy-recording (.-provider device)) g)))
      (some-> ^Throwable @failure throw))
    (doseq [root (mapcat val (:free @state)) :let [[address size] (get-in @state [:addresses root])]]
      ;; It leaves the pool first: a free that failed may have happened.
      (swap! state #(-> % (update :addresses dissoc root) (update-in [:free size] (partial filterv (complement #{root})))))
      ((:free (.-provider device)) address))))

(defn- take-root!
  "A root of at least `bytes`, with no contents. A buffer that was given back serves again."
  [^Device device bytes]
  (let [state (.-state device) memory (.-memory device) size (capacity bytes)]
    (if-let [root (peek (get-in @state [:free size]))]
      (do (swap! state update-in [:free size] pop)
          (owner/reopen! memory root)
          root)
      (let [allocate #((:allocate (.-provider device)) size)
            address (try (allocate) (catch clojure.lang.ExceptionInfo _ (release-free! device) (allocate)))
            root (:next @state)]
        (swap! state #(-> % (assoc-in [:addresses root] [address size]) (update :next inc)))
        (owner/attach! memory root size {:kind :owned})
        root))))

(defn- give-root!
  "Return a root that nobody uses. One in use stays with its last user."
  [^Device device root]
  (let [state (.-state device)]
    (when (owner/close! (.-memory device) root)
      (swap! state update-in [:free (second (get-in @state [:addresses root]))] (fnil conj []) root))))

(defn- address [^Device device root] (first (get-in @(.-state device) [:addresses root])))

(defn release!
  "Give the array up. Returns whether it was still held, on a device that is open."
  [^DeviceArray a]
  (let [device ^Device (.-device a) state (.-state device)]
    (locking state
      (boolean (when (and (not (:closed @state)) (owner/release! (.-memory device) (.-lease a)))
                 (give-root! device (.-root a))
                 true)))))

(defn- transfer!
  "Stage host memory before submission. Only a provider failure can leave
  a transfer outstanding. A different thread may drain and close later."
  [^Device device op pointer xs bytes reads writes expected]
  (let [memory (.-memory device)
        copy (op (.-provider device))
        arena (when (pos? bytes) (Arena/ofShared))
        pending (volatile! false)
        downloaded (volatile! nil)
        prepare (fn []
                  (when arena
                    (let [host (.allocate ^Arena arena (long bytes) 8)]
                      (when (= op :upload)
                        (MemorySegment/copy (on-heap xs) 0 host 0 bytes))
                      host)))
        submit (fn [host]
                 (when host
                   (vreset! pending true)
                   (copy pointer host)
                   (vreset! pending false))
                 host)]
    (try
      (let [leases (owner/invoke! memory reads writes prepare submit
                                  (fn [host] (vreset! downloaded host) :success)
                                  expected)]
        ;; A JVM copy failure cannot undo confirmed device completion.
        (when (and leases @downloaded (= op :download))
          (MemorySegment/copy ^MemorySegment @downloaded 0 (on-heap xs) 0 bytes))
        leases)
      (finally
        (when arena
          (if @pending
            (swap! (.-state device) update :pending-host (fnil conj []) arena)
            (.close ^Arena arena)))))))

(defn- upload! [^Device device dtype xs]
  (let [n (java.lang.reflect.Array/getLength xs) bytes (long (* n (bytes-of dtype)))]
    (operation device
      (fn []
        (let [root (take-root! device bytes)]
          (try
            (let [[lease] (or (transfer! device :upload (address device root) xs bytes [] [[root [0 bytes]]] nil)
                              (refuse! :in-use {}))]
              (DeviceArray. device root dtype n lease))
            (finally (give-root! device root))))))))

(defn put
  "A copy of a primitive array on the device."
  [device xs]
  (upload! device (or (host-dtype xs) (refuse! :argument {:class (class xs)})) xs))

(defn put-encoded
  "Upload immutable little-endian records. fetch returns the original
  bytes. Only a matching :input-storage port can consume this handle."
  [device encoding xs]
  (let [[_ size] (storage/record-size encoding)]
    (when-not (and (instance? byte/1 xs) (zero? (mod (alength ^byte/1 xs) size)))
      (refuse! :input-storage {:storage encoding}))
    (upload! device encoding xs)))

(defn- download!
  "Read a range under its own reservation. If the provider throws, releasing
  the caller's lease must not allow the pool to recycle the source."
  [^Device device root lease offset dtype n]
  (let [memory (.-memory device)
        bytes (* n (bytes-of dtype))
        span [offset (+ offset bytes)]
        expected {:roots (owner/placement memory [root]) :reads [[root span]] :writes []}
        xs (new-array dtype n)]
    (when-not (transfer! device :download (+ (address device root) offset) xs bytes
                         [{:lease lease :span span}] [] expected)
      (refuse! :released {:root root}))
    xs))

(defn fetch
  "The array as a new primitive array."
  [^DeviceArray a]
  (let [device ^Device (.-device a)]
    (operation device
      (fn []
        (when-not (owner/holds? (.-memory device) (.-lease a)) (refuse! :released {:array a}))
        (download! device (.-root a) (.-lease a) 0 (.-dtype a) (.-length a))))))

;; Programs.

(defn- argument
  "An argument as the program takes it: an array of this device, or a number,
  converted to the carrier of its input as a primitive parameter would be."
  [device id {:keys [dtype shape]} storage x]
  (cond (empty? shape) (if (if (= :long dtype) (int? x) (number? x)) (ir/literal dtype x) (refuse! :argument {:input id :class (class x)}))
        (and (instance? DeviceArray x) (identical? device (.-device ^DeviceArray x)) (= (or storage dtype) (.-dtype ^DeviceArray x))) x
        :else (refuse! :argument {:input id :argument x})))

(defn- admit!
  "Refuse a handle that was given up or used up, and an array that is written
  and is another argument too, also when it is empty."
  [^Device device destinations arrays]
  (doseq [[id ^DeviceArray a] arrays]
    (when-not (owner/holds? (.-memory device) (.-lease a)) (refuse! :released {:input id})))
  (doseq [d (vals destinations) [id ^DeviceArray a] arrays]
    (when (and (not= id d) (= (.-root a) (.-root ^DeviceArray (arrays d))))
      (refuse! :alias {:destination d :input id}))))

(defn- bind-commands
  "Resolve the fixed argument layout under reservation, before submission.
  A failure here has touched no device contents."
  [commands addresses given]
  (mapv (fn [{:keys [launch waits args]}]
          [(assoc launch :waits waits)
           (mapv (fn [[kind x y]]
                   (case kind
                     :address [:long (+ (addresses x) y)]
                     :input [x (given y)]
                     :literal [x y]))
                 args)])
        commands))

(defn- scalar-bits [x]
  (cond (instance? Float x) (Float/floatToRawIntBits x)
        (instance? Double x) (Double/doubleToRawLongBits x)
        :else x))

(defn- prepare-joined!
  "A recording stores argument bits, never admission. Root IDs fix
  addresses until physical free. The owner checks the current generation
  of every root on every invocation, including cache hits."
  [^Device device {:keys [key mode]} loaded roots given bind submitted]
  (let [state (.-state device)
        {:keys [launch-joined record replay destroy-recording]} (.-provider device)
        stream (fn [] (let [batch (bind)] #(launch-joined loaded batch)))]
    (if (= :joined mode)
      (stream)
      (let [signature [roots (into {} (for [[id x] given :when (number? x)] [id (scalar-bits x)]))]
            ;; Two recent bindings cover immutable state alternating
            ;; between two pools. A third binding evicts the oldest.
            path [:recordings key]
            entries (get-in @state path)
            hit (first (filter #(= signature (:signature %)) entries))
            other (first (remove #(identical? hit %) entries))
            evicted (when-not hit (second entries))
            remember! (fn [entry]
                        (swap! state assoc-in path (cond-> [entry] other (conj other))))]
        (when evicted
          (swap! state assoc-in path [other])
          (when-let [g (:graph evicted)] (destroy-recording g)))
        (if (and (= :auto mode) (not hit))
          (let [submit (stream)]
            (remember! {:signature signature})
            submit)
          (let [graph (or (:graph hit) (record loaded (bind)))
                entry {:signature signature :graph graph}]
            (remember! entry)
            (fn [] (vreset! submitted entry) (replay graph))))))))

(defn- execute!
  "Rebind the plan to this call's allocations. Reads can alias each other.
  Every update consumes its own input. Private workspace is one exclusive
  reservation for the whole batch, including waits and all terminal work."
  [^Device device loaded {:keys [commands fresh updates reads capacities submission]} roots arrays given]
  (let [memory (.-memory device)
        {:keys [launch wait]} (.-provider device)
        placement (owner/placement memory (vals roots))
        addresses (:addresses @(.-state device))
        pointers (update-vals roots #(first (addresses %)))
        _ (doseq [[id root] roots
                  :let [[_ size] (get placement root)]]
            (when-not (and size (= size (second (addresses root))) (<= (capacities id) size))
              (refuse! :placement {:allocation id})))
        span (fn [x] [(roots x) [0 (capacities x)]])
        lease #(.-lease ^DeviceArray (arrays %))
        writes (into (mapv span fresh) (map #(hash-map :update (lease %))) updates)
        expected {:roots placement :reads (mapv span reads) :writes (mapv span (into fresh updates))}]
    (let [submitted (volatile! nil)
          bind #(bind-commands commands pointers given)
          prepare (if submission
                    #(prepare-joined! device submission loaded roots given bind submitted)
                    #(let [batch (bind)] (fn [] (launch loaded batch))))]
      (try
        (or (owner/invoke! memory (mapv lease reads) writes prepare (fn [submit] (submit))
                           (fn [_] (wait) :success) expected)
            (refuse! :in-use {}))
        (catch Throwable e
          ;; Once submission was attempted, only a confirmed drain can
          ;; retire the executable. Do not replay or evict it on a miss.
          (when-let [entry @submitted]
            (swap! (.-state device)
                   #(-> %
                        (update-in [:recordings (:key submission)]
                                   (fn [entries] (filterv (fn [x] (not (identical? x entry))) entries)))
                        (update :pending-graphs (fnil conj []) (:graph entry)))))
          (throw e))))))

(defn- check-grid! [^Device device plan]
  (when-let [limit (first (:max-grid-dimensions (:facts (.-provider device))))]
    (doseq [{{:keys [name groups]} :launch} (:commands plan) :when (> groups limit)]
      (refuse! :grid {:kernel name :groups groups :limit limit})))
  plan)

(defn- plan-for [^Device device {:keys [program schedule module plans input-facts array-inputs dimensions]} lengths sizes-given]
  (let [where (:where (second program))
        _ (when-not (and (= (count array-inputs) (count lengths)) (= (count dimensions) (count sizes-given))
                         (every? nat-int? lengths))
            (refuse! :size {:lengths lengths :dimensions sizes-given}))
        ;; A dead result may still impose a size constraint on the input domain.
        sizes (ir/flat-sizes input-facts where array-inputs lengths (zipmap dimensions sizes-given))]
    (or (get @plans sizes)
        (let [plan (check-grid! device (execution/plan schedule module sizes (.-cut device)))]
          (get (swap! plans assoc sizes plan) sizes)))))

(defn execution-plan
  "Inspect the same checked plan used at launch, without allocating buffers.
  Give lengths of array inputs in order, then the ir/given-sizes vector."
  [loaded lengths dimensions]
  ((:plan-for (meta loaded)) lengths dimensions))

(defn- batch!
  "Run one checked batch with caller-supplied fresh roots. Return only
  newly produced values, one lease per array. The workspace lease ends
  after copying scalars. The caller still owns the physical roots."
  [^Device device loaded program {:keys [capacities views fresh updates] :as plan} given allocated]
  (let [[_ {:keys [destinations values]} _ outputs] program
        memory (.-memory device)
        arrays (select-keys given (into (:reads plan) updates))
        roots (into (update-vals arrays #(.-root ^DeviceArray %)) (zipmap fresh allocated))
        leases (execute! device loaded plan roots arrays given)
        published (into (subvec fresh 1) updates)
        lease-of (zipmap published (rest leases))]
    (try
      (into {}
            (for [x (distinct outputs) :when (not (contains? given x))
                  :let [id (get destinations x x) dtype (:dtype (values x))]]
              [x (if-let [lease (lease-of id)]
                   (DeviceArray. device (roots id) dtype (quot (capacities id) (bytes-of dtype)) lease)
                   (let [[root [offset]] (views x)]
                     (java.lang.reflect.Array/get
                      (download! device (roots root) (first leases) offset dtype 1) 0)))]))
      (catch Throwable e
        (run! (partial owner/release! memory) (rest leases))
        (doseq [id updates] (give-root! device (roots id)))
        (throw e))
      (finally (owner/release! memory (first leases))))))

(defn- export!
  "Move the first owned occurrence. Fork each borrow and each repeat."
  [^Device device given produced outputs]
  (let [memory (.-memory device)]
    (first
     (reduce (fn [[results seen] id]
               (let [x (get produced id (given id))
                     fork? (and (instance? DeviceArray x) (or (seen id) (contains? given id)))]
                 [(conj results
                        (if fork?
                          (let [^DeviceArray a x]
                            (DeviceArray. device (.-root a) (.-dtype a) (.-length a)
                                          (or (owner/fork! memory (.-lease a)) (refuse! :released {:input id}))))
                          x))
                  (conj seen id)]))
             [[] #{}] outputs))))

(defn- with-roots
  "Return every unleased, drained root to the pool, including on a
  partial allocation failure. A pending reservation prevents recycling."
  [device f]
  (let [taken (volatile! [])
        take! (fn [bytes] (let [root (take-root! device bytes)] (vswap! taken conj root) root))]
    (try (f take!)
         (finally (run! (partial give-root! device) (rseq @taken))))))

(defn- call [^Device device {:keys [program loaded array-inputs dimensions] :as p} args]
  (let [[_ {:keys [inputs destinations] facts :values} _ outputs] program
        _ (when-not (= (+ (count inputs) (count dimensions)) (count args))
            (refuse! :arity {:inputs inputs :arguments (count args)}))
        given (zipmap inputs (map (fn [id x] (argument device id (facts id) nil x)) inputs args))
        arrays (select-keys given array-inputs)
        _ (admit! device destinations arrays)
        {:keys [capacities fresh] :as plan}
        (plan-for device p (mapv #(.-length ^DeviceArray (arrays %)) array-inputs) (drop (count inputs) args))]
    (with-roots device
      (fn [take!]
        (let [produced (batch! device loaded program plan given (mapv (comp take! capacities) fresh))
              results (export! device given produced outputs)]
          (if (next results) results (first results)))))))

(defn lower
  "Plan the device program without compilation or allocation. The optional
  :map-width changes only independent work. :tiles maps equation names after
  fusion to the depth of a shared copy for an ordered fold."
  [^Device device program {:keys [permissions map-width tiles] :or {permissions schedule/default-permissions tiles {}}}]
  (let [{:keys [target facts]} (.-provider device)
        width (:width (cut device))
        independent (if (nil? map-width) width map-width)
        most (width-limit facts)]
    (or (ir/declined-extent (ir/validate! program))
        (when (or (not (pos-int? independent)) (and most (> independent most)))
          {:declined :width :width independent :max-workgroup-size most})
        (let [program (fusion/fuse (simplify/simplify program))
              [_ {:keys [destinations]} _ outputs] program
              unreturned (first (remove (set outputs) (keys destinations)))
              machine {:fused? (= :cuda-c target) :group-width width :shared-local-memory (:shared-local-memory facts)}
              schedule (schedule/device program permissions machine independent tiles)
              module (if (:declined schedule) schedule (kernel/module schedule target width))
              shared (reduce max 0 (map :shared-bytes (:kernels module)))
              room (:shared-local-memory facts)]
          (cond
            (:declined module) module
            unreturned {:declined :destination :rule :not-returned :at unreturned}
            (and room (< room shared)) {:declined :width :width width :shared-bytes shared :shared-local-memory room}
            :else {:program program :schedule schedule :module module})))))

(defn- install!
  "Compile a group atomically under the device monitor. No executable
  escapes on a late width refusal or a failure compiling another leaf."
  [^Device device modules]
  (let [{:keys [compile unload]} (.-provider device)
        staged (volatile! [])
        failure (volatile! nil)]
    (try
      (let [result
            (reduce-kv
             (fn [acc id {:keys [source kernels]}]
               (let [{:keys [widths] :as loaded} (compile source (mapv :name kernels))]
                 (vswap! staged conj loaded)
                 (if-let [[width most] (some (fn [{:keys [name width]}]
                                                (when (< (get widths name width) width)
                                                  [width (widths name)])) kernels)]
                   (reduced {:declined :width :width width :max-workgroup-size most})
                   (assoc-in acc [:loaded id] loaded))))
             {:loaded {}} modules)]
        (when-not (:declined result)
          (swap! (.-state device) update :modules into @staged)
          (vreset! staged []))
        result)
      (catch Throwable e (vreset! failure e))
      (finally
        (doseq [m @staged] (attempt! failure #(unload m)))
        (some-> ^Throwable @failure throw)))))

(defn load
  "Compile a program for this device or return the decline of a pass.
  Takes the options of `lower`. The returned function takes resident arrays
  and numbers followed by the dimensions in ir/given-sizes order. Tensor
  storage is flat, last axis fastest. Metadata gives the schedule, kernels, cut and source."
  [^Device device program options]
  (let [{:keys [module schedule] :as plan} (lower device program options)]
    (if (:declined plan)
      plan
      (operation device
        (fn []
          (let [{:keys [loaded] :as result} (install! device {:program module})
                {:keys [inputs values]} (second (:program plan))
                p (assoc plan :loaded (:program loaded) :plans (atom {}) :input-facts (:values (second program))
                         :dimensions (ir/given-sizes (:program plan))
                         :array-inputs (filterv (fn [x] (seq (:shape (values x)))) inputs))]
            (if (:declined result)
              result
              (with-meta (fn [& args] (operation device #(call device p args)))
                {:plan-for (partial plan-for device p) :schedule schedule :functions (:functions module)
                 :source (:source module) :kernels (:kernels module) :cut (cut device)}))))))))

;; Finite ordered scopes. The compiler owns value identities, retirement
;; and placement. The device owns actual roots and the leases on them.

(defn- scope-arguments [device {:keys [inputs types bytes]} args]
  (when-not (= (count inputs) (count args))
    (refuse! :arity {:inputs inputs :arguments (count args)}))
  (let [given (zipmap inputs (map #(argument device %1 (types %1) (:storage (types %1)) %2) inputs args))
        arrays (select-keys given (filter bytes inputs))]
    (doseq [[id ^DeviceArray a] arrays]
      (when-not (= (bytes id) (* (.-length a) (bytes-of (.-dtype a))))
        (refuse! :size {:input id :length (.-length a)})))
    (admit! device nil arrays)
    given))

(defn- run-scope!
  [^Device device {:keys [layout batches retire leaves abi]} programs loaded args]
  (let [{:keys [outputs calls capacities slots external]} layout
        given (scope-arguments device layout args)
        live (volatile! {})
        drop! (fn [x]
                (when (instance? DeviceArray x)
                  (owner/release! (.-memory device) (.-lease ^DeviceArray x))))]
    (with-roots device
      (fn [take!]
        (let [pool (mapv take! capacities)
              exported (update-vals (apply dissoc external (:inputs layout)) take!)
              root #(if-some [slot (slots %)] (pool slot) (exported %))]
          (try
            (doseq [[{:keys [callee args fresh results]} expired] (map vector calls retire)]
              (let [[_ {:keys [inputs]} _ names :as program] (programs (leaves callee))
                    local (zipmap inputs (map #(get @live % (given %)) args))
                    produced (batch! device (loaded (abi callee)) program (batches callee) local (mapv root fresh))
                    ids (zipmap names results)]
                (vswap! live into (map (fn [[id value]] [(ids id) value])) produced)
                (doseq [id expired] (drop! (@live id)))
                (vswap! live #(apply dissoc % expired))))
            (export! device given @live outputs)
            (catch Throwable e
              (run! drop! (vals @live))
              (throw e))))))))

(defn- run-joined!
  [^Device device {:keys [outputs types] :as layout}
   {:keys [reads fresh exports capacities] :as graph} loaded args]
  (let [given (scope-arguments device layout args)
        arrays (select-keys given reads)
        memory (.-memory device)]
    (with-roots device
      (fn [take!]
        ;; Allocate exports first. After release, a LIFO pool can supply
        ;; the exact same addresses for the next invocation.
        (let [roots (into (update-vals arrays #(.-root ^DeviceArray %))
                          (map (fn [id] [id (take! (capacities id))])) (rseq fresh))
              leases (execute! device loaded graph roots arrays given)
              returned (zipmap fresh leases)
              array? #(seq (:shape (types %)))
              results (filterv array? exports)]
          (try
            ;; Only public scalar results cross the host boundary, once
            ;; per distinct definition, after all graph sinks have drained.
            (let [produced (into {} (for [id exports :let [dtype (:dtype (types id))]]
                                      [id (if (array? id)
                                            (DeviceArray. device (roots id) dtype
                                                          (quot (capacities id) (bytes-of dtype)) (returned id))
                                            (java.lang.reflect.Array/get
                                             (download! device (roots id) (returned id) 0 dtype 1) 0))]))]
              (export! device given produced outputs))
            (catch Throwable e
              (run! (partial owner/release! memory) (map returned results))
              (throw e))
            (finally
              (run! (partial owner/release! memory) (map returned (remove (set results) fresh))))))))))

(defn- submission [provider prepared mode]
  (let [stream? (some? (:launch-joined provider))
        graph? (and (#{:auto :graph} mode)
                    (every? provider [:record :replay :destroy-recording])
                    (if-let [supported? (:graph-supported? provider)] (supported?) true))
        auto? (= mode :auto)]
    (cond
      (= mode :ordered) nil
      (and auto? (not stream?)) nil
      (or (and (= mode :graph) (not graph?)) (and (= mode :joined) (not stream?)))
      {:declined :submission :mode mode}
      :else
      (let [plan (execution/join prepared)]
        (cond
          (and auto? (or (:declined plan) (< (count (:commands plan)) 2))) nil
          (:declined plan) plan
          (empty? (:commands plan)) {:declined :empty-graph}
          :else (assoc plan :submission {:mode (if (and auto? (not graph?)) :joined mode)
                                         :key (Object.)}))))))

(defn- scope-bytes [{{:keys [capacities external inputs]} :layout}]
  (reduce + 0 (map capacity (concat capacities (vals (apply dissoc external inputs))))))

(defn- install-scope [^Device device plans tree mode limit encodings]
  (let [provider (.-provider device)
        artifacts (update-vals plans (fn [{:keys [schedule module]}] [schedule module {} (cut device)]))
        auto? (= mode :auto)
        join? (if auto? (some? (:launch-joined provider)) (not= :ordered mode))
        {:keys [layout batches modules] :as prepared} (scope/prepare artifacts tree join? encodings)
        extra (scope-bytes prepared)
        graph (submission provider prepared mode)
        specialized? (and auto? (:resident-scalars? prepared))
        over? (and limit (> extra limit))
        ordered #(install-scope device plans tree :ordered limit encodings)]
    (doseq [batch (vals batches)] (check-grid! device batch))
    (cond
      ;; Materialized scalar ports can cost additional pool capacity.
      (and specialized? (or (nil? graph) over?)) (ordered)
      over? {:declined :live-budget :required extra}
      (:declined graph) graph
      :else
      (operation device
        (fn []
          (let [{:keys [loaded] :as result} (install! device modules)]
            (cond
              ;; install! has already unloaded the whole rejected group.
              (and specialized? (= :width (:declined result))) (ordered)
              (:declined result) result
              :else
              (let [bodies (update-vals plans :program)
                    run (if graph
                          #(run-joined! device layout graph loaded %)
                          #(run-scope! device prepared bodies loaded %))]
                (with-meta (fn [& args] (operation device #(run args)))
                  {:layout layout :extra-bytes extra :graph (dissoc graph :submission)
                   :submission-mode (get-in graph [:submission :mode] :ordered)})))))))))

(defn load-scope
  "Compile concrete immutable programs and an ordered scope for this device.
  :input-storage maps root names to physical encodings for put-encoded.
  Takes the options of lower and an optional :max-extra-bytes for additional
  in-use pool capacity, excluding the caller's arrays. Declines before
  provider compilation when over budget. The function takes resident arrays
  and numbers in input order and always returns a vector. :submission-mode
  defaults to :auto. :ordered drains each call, :joined uses one stream
  batch and :graph requires native replay. Release every
  returned array occurrence independently. Metadata describes the layout
  and the extra bytes reserved per invocation."
  [^Device device programs tree {:keys [max-extra-bytes submission-mode] :or {submission-mode :auto} :as options}]
  (when-not (and (#{:auto :ordered :joined :graph} submission-mode)
                 (map? programs) (every? keyword? (keys programs))
                 (or (nil? max-extra-bytes) (nat-int? max-extra-bytes)))
    (refuse! :scope {}))
  (let [plans (update-vals programs #(if (ir/concrete? %) (lower device % options)
                                         {:declined :symbolic-extent}))]
    (or (some #(when (:declined %) %) (vals plans))
        (install-scope device plans tree submission-mode max-extra-bytes (get options :input-storage {})))))
