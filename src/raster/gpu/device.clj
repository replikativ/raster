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
  its memory on the host is never freed."
  (:refer-clojure :exclude [load])
  (:require [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]
            [raster.compiler.passes.workspace :as workspace]
            [raster.compiler.target :as target]
            [raster.runtime.hardware-catalogue :as catalogue]
            [raster.runtime.owner :as owner])
  (:import [java.lang.foreign Arena MemorySegment]))

(set! *warn-on-reflection* true)

(def ^:private bytes-of {:float 4 :double 8 :long 8})

(defn- dtype-of [xs]
  (condp instance? xs float/1 :float double/1 :double long/1 :long nil))

(defn- new-array [dtype n]
  (case dtype :float (float-array n) :double (double-array n) :long (long-array n)))

(defn- on-heap ^MemorySegment [xs]
  (case (dtype-of xs) :float (MemorySegment/ofArray ^float/1 xs) :double (MemorySegment/ofArray ^double/1 xs)
        :long (MemorySegment/ofArray ^long/1 xs)))

;; `state` has {:addresses {root [address capacity]} :free {capacity [root …]} :next n}.
;; Its monitor covers each operation from the admission to the last clean-up.
(defn- close-device! [provider state]
  (locking state
    (when-not (:closed @state)
      (let [{:keys [addresses modules]} @state
            failure (volatile! nil)
            attempt (fn [f] (try (f) (catch Throwable e (if-let [^Throwable first @failure] (.addSuppressed first e) (vreset! failure e)))))]
        ;; Nothing is tried twice: a free that failed may have happened.
        (swap! state assoc :closed true :addresses {} :free {} :modules [])
        (attempt (:wait provider))
        ;; While something may still run, only the end of the context ends the
        ;; use of its buffers and its code.
        (when-not @failure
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
  (.write w (str "#<DeviceArray " (name (.-dtype a)) " " (.-length a) ">")))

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

(defn- release-free! [^Device device]
  (let [state (.-state device)]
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

(defn- operate!
  "Run `work` under a reservation of leases and writes; the leases of what it
  wrote, or nil when the owner refuses."
  [^Device device reads writes work]
  (owner/invoke! (.-memory device) reads writes (constantly nil) (fn [_] (work)) (fn [_] :success)))

(defn- with-host-memory
  "Call f with `bytes` bytes of host memory for a copy. When it fails, the device
  may still be at work on them, so they are not freed."
  [bytes f]
  (let [arena (Arena/ofConfined) y (f (.allocate arena (long bytes) 8))]
    (.close arena)
    y))

(defn put
  "A copy of a primitive array on the device."
  [^Device device xs]
  (let [dtype (or (dtype-of xs) (refuse! :argument {:class (class xs)}))
        n (java.lang.reflect.Array/getLength xs) bytes (long (* n (bytes-of dtype)))]
    (operation device
      (fn []
        (let [root (take-root! device bytes)
              copy (fn [^MemorySegment host]
                     (MemorySegment/copy (on-heap xs) 0 host 0 bytes)
                     ((:upload (.-provider device)) (address device root) host))]
          (try
            (let [[lease] (operate! device [] [[root [0 bytes]]] #(when (pos? bytes) (with-host-memory bytes copy)))]
              (DeviceArray. device root dtype n lease))
            (finally (give-root! device root))))))))

(defn- download!
  "A new primitive array of n numbers from an address."
  [^Device device from dtype n]
  (let [xs (new-array dtype n) bytes (long (* n (bytes-of dtype)))]
    (when (pos? bytes)
      (with-host-memory bytes
        (fn [^MemorySegment host]
          ((:download (.-provider device)) from host)
          (MemorySegment/copy host 0 (on-heap xs) 0 bytes))))
    xs))

(defn fetch
  "The array as a new primitive array."
  [^DeviceArray a]
  (let [device ^Device (.-device a)]
    (operation device
      (fn []
        ;; No launch runs, so a lease that is held is all that the copy needs.
        (when-not (owner/holds? (.-memory device) (.-lease a)) (refuse! :released {:array a}))
        (download! device (address device (.-root a)) (.-dtype a) (.-length a))))))

;; Programs.

(defn- argument
  "An argument as the program takes it: an array of this device, or a number,
  converted to the carrier of its input as a primitive parameter would be."
  [device id {:keys [dtype shape]} x]
  (cond (empty? shape) (if (if (= :long dtype) (int? x) (number? x)) (ir/literal dtype x) (refuse! :argument {:input id :class (class x)}))
        (and (instance? DeviceArray x) (identical? device (.-device ^DeviceArray x)) (= dtype (.-dtype ^DeviceArray x))) x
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

(defn- call [^Device device {:keys [program schedule module loaded plans input-facts]} args]
  (let [[_ {:keys [inputs destinations where] facts :values} _ outputs] program
        dimensions (ir/given-sizes program)
        _ (when-not (= (+ (count inputs) (count dimensions)) (count args))
            (refuse! :arity {:inputs inputs :arguments (count args)}))
        array? #(seq (:shape (facts %)))
        given (zipmap inputs (map (fn [id x] (argument device id (facts id) x)) inputs args))
        names (filterv array? inputs)
        arrays (select-keys given names)
        ;; A dead result may still impose a size constraint on the input domain.
        sizes (ir/flat-sizes input-facts where names (mapv #(.-length ^DeviceArray (arrays %)) names)
                             (zipmap dimensions (drop (count inputs) args)))
        _ (admit! device destinations arrays)
        {:keys [launches bytes offsets] own :outputs room :workspace}
        (or (get @plans sizes)
            (get (swap! plans assoc sizes (workspace/plan schedule module sizes (.-cut device))) sizes))
        max-grid (first (:max-grid-dimensions (:facts (.-provider device))))
        _ (when max-grid
            (doseq [{:keys [name groups]} launches :when (> groups max-grid)]
              (refuse! :grid {:kernel name :groups groups :limit max-grid})))
        written (set (vals destinations))
        {:keys [launch wait]} (.-provider device)
        memory (.-memory device)
        taken (volatile! [])
        take! (fn [bytes] (let [root (take-root! device bytes)] (vswap! taken conj root) root))]
    (try
      (let [scratch (take! room)
            roots (into {} (map (fn [x] [x (take! (bytes x))])) own)
            base (address device scratch)
            addresses (-> (update-vals offsets #(+ base %))
                          (into (map (fn [[x root]] [x (address device root)])) roots)
                          (into (map (fn [[id ^DeviceArray a]] [id (address device (.-root a))])) arrays))
            work (fn []
                   (launch loaded (mapv (fn [{:keys [parameters numbers] :as l}]
                                          [l (mapv (fn [{:keys [name dtype kind]}]
                                                     (if (= :scalar kind)
                                                       [dtype (if (vector? name) (sizes (second name)) (get numbers name (given name)))]
                                                       [:long (addresses name)]))
                                                   parameters)])
                                        launches))
                   (wait))
            updated (vec (distinct (vals destinations)))
            writes (-> [[scratch [0 room]]]
                       (into (map (fn [x] [(roots x) [0 (bytes x)]])) own)
                       (into (map (fn [d] {:update (.-lease ^DeviceArray (arrays d))})) updated))
            reads (vec (for [[id ^DeviceArray a] arrays :when (not (written id))] (.-lease a)))
            leases (or (operate! device reads writes work) (refuse! :in-use {}))
            lease-of (zipmap (concat own updated) (rest leases))
            place #(get destinations % %)
            array (fn [x lease]
                    (let [^DeviceArray a (arrays (place x)) dtype (:dtype (facts x))]
                      (DeviceArray. device (if a (.-root a) (roots x)) dtype (if a (.-length a) (quot (bytes x) (bytes-of dtype))) lease)))
            ;; The launches are done: what fails from here on fails for good.
            scalars (try (into {} (for [x (distinct outputs) :when (and (not (array? x)) (offsets x))]
                                    [x (java.lang.reflect.Array/get (download! device (addresses x) (:dtype (facts x)) 1) 0)]))
                         (catch Throwable e
                           (doseq [x (concat own updated)] (release! (array x (lease-of x))))
                           (throw e))
                         (finally (owner/release! memory (first leases))))
            results (first
                     (reduce (fn [[out seen] x]
                               (let [lease (when (array? x) (or (lease-of (place x)) (.-lease ^DeviceArray (arrays x))))]
                                 [(conj out (cond (nil? lease) (if (contains? given x) (given x) (scalars x))
                                                  ;; An input, or an output for the second time.
                                                  (or (seen x) (not (lease-of (place x)))) (array x (owner/fork! memory lease))
                                                  :else (array x lease)))
                                  (conj seen x)]))
                             [[] #{}] outputs))]
        (if (next results) results (first results)))
      (finally (run! (partial give-root! device) @taken)))))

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

(defn load
  "Compile a program for this device or return the decline of a pass.
  Takes the options of `lower`. The returned function takes resident arrays
  and numbers followed by the dimensions in ir/given-sizes order. Tensor
  storage is flat, last axis fastest. Metadata gives the schedule, kernels, cut and source."
  [^Device device program options]
  (let [{:keys [compile unload]} (.-provider device)
        {:keys [module schedule] :as plan} (lower device program options)
        {:keys [source kernels]} module]
    (if (:declined plan)
      plan
      (operation device
        #(let [{:keys [widths] :as loaded} (compile source (mapv :name kernels))
               ;; A kernel with many registers runs in smaller groups only.
               most (some (fn [{:keys [name width]}] (when (< (get widths name width) width) [width (widths name)])) kernels)
               p (assoc plan :loaded loaded :plans (atom {}) :input-facts (:values (second program)))]
           (if most
             (do (unload loaded) {:declined :width :width (first most) :max-workgroup-size (second most)})
             (do (swap! (.-state device) update :modules conj loaded)
                 (with-meta (fn [& args] (operation device (fn [] (call device p args)))) {:schedule schedule :functions (:functions module) :source source :kernels kernels :cut (cut device)}))))))))
