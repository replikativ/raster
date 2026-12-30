(ns raster.gpu.cuda-driver
  "CUDA Driver API transport. Runtime ownership belongs to resource-cleanup/root;
   this leaf marshals native calls and brackets the calling thread's context stack."
  (:require [raster.gpu.resource-cleanup :as cleanup])
  (:import [java.lang.foreign Arena FunctionDescriptor Linker Linker$Option
            MemoryLayout MemorySegment SymbolLookup ValueLayout]
           [java.lang.invoke MethodHandleProxies MethodType]))

(def I32 ValueLayout/JAVA_INT)
(def I64 ValueLayout/JAVA_LONG)
(def PTR ValueLayout/ADDRESS)
(def ^:dynamic *invoke* nil)
(def ^:dynamic *context* nil)

(def ^:private library
  (delay
    (or (some (fn [name]
                (try (SymbolLookup/libraryLookup name (Arena/global))
                     (catch Exception _ nil))) ["libcuda.so.1" "libcuda.so"])
        (throw (ex-info "CUDA driver is unavailable" {:reason :cuda-driver-unavailable})))))

(defn graph-supported?
  "Check the entire recording lifecycle before advertising native replay."
  []
  (and (= 8 (.byteSize ValueLayout/ADDRESS))
       (every? #(.isPresent (.find ^SymbolLookup @library ^String %))
               ["cuGraphCreate" "cuGraphAddKernelNode" "cuGraphInstantiateWithFlags"
                "cuGraphLaunch" "cuGraphExecDestroy" "cuGraphDestroy"])))

(def ^:private handles (atom {}))

(definterface NativeCall (^Object invoke [^"[Ljava.lang.Object;" arguments]))

(defn- native-call
  "A driver function as an object with one method, called without looking at the
   types of the arguments again as `invokeWithArguments` does."
  ^raster.gpu.cuda_driver.NativeCall [symbol layouts]
  (let [found (.find ^SymbolLookup @library symbol) n (count layouts)]
    (when-not (.isPresent found)
      (throw (ex-info "CUDA driver symbol is unavailable"
                      {:reason :cuda-driver-symbol-unavailable :symbol symbol})))
    (MethodHandleProxies/asInterfaceInstance
     raster.gpu.cuda_driver.NativeCall
     (-> (.downcallHandle (Linker/nativeLinker) ^MemorySegment (.get found)
                          (FunctionDescriptor/of I32 (into-array MemoryLayout layouts))
                          (into-array Linker$Option []))
         (.asType (MethodType/genericMethodType n))
         (.asSpreader (class (object-array 0)) n)))))

(defn- raw! [symbol layouts arguments]
  (let [key [symbol layouts]
        ^raster.gpu.cuda_driver.NativeCall call
        (or (get @handles key)
            (let [call (native-call symbol layouts)] (swap! handles assoc key call) call))
        result (int (.invoke call (object-array arguments)))]
    (when-not (zero? result)
      (throw (ex-info "CUDA driver operation failed"
                      {:reason :cuda-driver-error :operation symbol :error-code result})))
    nil))

(defn- output! [^Arena arena ^MemoryLayout layout symbol layouts args]
  (let [out (.allocate arena layout)]
    (raw! symbol (into [PTR] layouts) (into [out] args))
    (cond
      (= layout PTR) (.get out ValueLayout/ADDRESS 0)
      (= layout I32) (.get out ValueLayout/JAVA_INT 0)
      (= layout I64) (.get out ValueLayout/JAVA_LONG 0)
      :else (throw (ex-info "Unknown CUDA output layout" {:layout layout})))))

(defn- in-context
  ([context f] (in-context context f nil))
  ([context f rollback]
   (if-not context
     (f)
     (do
       (raw! "cuCtxPushCurrent_v2" [PTR] [context])
       (let [failure (volatile! nil)
             pop-attempted? (volatile! false)
             restore! (fn []
                        (when-not @pop-attempted?
                          ;; A failed pop has an indeterminate stack outcome. Never
                          ;; retry it and accidentally remove the caller's context.
                          (vreset! pop-attempted? true)
                          (with-open [arena (Arena/ofConfined)]
                            (let [popped (output! arena PTR "cuCtxPopCurrent_v2" [] [])]
                              (when-not (= (.address ^MemorySegment context) (.address ^MemorySegment popped))
                                (throw (ex-info "CUDA context stack changed during operation"
                                                {:reason :cuda-context-stack-mismatch})))))))]
         (try
           (if rollback
             ;; Capture the result before restoring the context. Publication failure
             ;; retires it; failed retirement remains owned by the common exception
             ;; contract instead of losing an unpublished native handle.
             (:native-result
              (cleanup/construct! :cuda-acquisition f
                                  #(in-context context (fn [] (rollback %)))
                                  (fn [result _] (restore!) {:native-result result})))
             (f))
           (catch Throwable e (vreset! failure e) (throw e))
           (finally
             (try (restore!)
                  (catch Throwable e
                    (if-let [primary @failure]
                      (when-not (identical? primary e) (.addSuppressed primary e))
                      (throw e)))))))))))

(defn- initialize! [ordinal]
  (with-open [arena (Arena/ofConfined)]
    (raw! "cuInit" [I32] [(int 0)])
    (let [device (output! arena I32 "cuDeviceGet" [I32] [(int ordinal)])
          context-slot (cleanup/acquisition-slot)
          stream-slot (cleanup/acquisition-slot)
          owner (cleanup/owner
                 [{:id :stream
                   :release #(cleanup/release-native!
                              stream-slot
                              (fn [stream]
                                (in-context (:resource @context-slot)
                                            (fn [] (raw! "cuStreamDestroy_v2" [PTR] [stream])))))}
                  {:id :context :after #{:stream}
                   :release #(cleanup/release-native!
                              context-slot
                              (fn [_] (raw! "cuDevicePrimaryCtxRelease_v2" [I32] [device])))}])]
      ;; Keep context and stream in one reserved dependency plan until publication,
      ;; including the final context pop. Failed stream retirement retains context.
      (dissoc
       (cleanup/build!
        owner
        (fn []
          (let [context (cleanup/acquire-native!
                         context-slot #(output! arena PTR "cuDevicePrimaryCtxRetain" [I32] [device]))]
            (in-context context
              (fn []
                (let [stream (cleanup/acquire-native!
                              stream-slot #(output! arena PTR "cuStreamCreate" [I32] [(int 1)]))
                      major (.allocate arena I32) minor (.allocate arena I32)
                      name (.allocate arena (long 256))
                      version (output! arena I32 "cuDriverGetVersion" [] [])
                      free (.allocate arena I64) total (.allocate arena I64)
                      attribute (fn [id] (output! arena I32 "cuDeviceGetAttribute" [I32 I32] [(int id) device]))]
                  (raw! "cuDeviceComputeCapability" [PTR PTR I32] [major minor device])
                  (raw! "cuDeviceGetName" [PTR I32 I32] [name (int 256) device])
                  (raw! "cuMemGetInfo_v2" [PTR PTR] [free total])
                  {:context context :stream stream :device device
                   :name (.getString name (long 0)) :driver-api-version version
                   :max-workgroup-size (attribute 1)
                   :max-block-dimensions (mapv attribute [2 3 4])
                   :max-grid-dimensions (mapv attribute [5 6 7])
                   :shared-local-memory (attribute 8) :warp-size (attribute 10)
                   :multiprocessor-count (attribute 16)
                   :compute-capability [(.get major I32 (long 0)) (.get minor I32 (long 0))]
                   :free-memory-bytes (.get free I64 (long 0))
                   :total-memory-bytes (.get total I64 (long 0))})))))
        nil)
       ::cleanup/owner))))

(defn- kernel-dimensions [geometry]
  (let [xyz #(take 3 (concat % [1 1 1]))]
    (mapv int (concat (xyz (:group-count geometry)) (xyz (:workgroup-size geometry))
                      [(:shared-memory-bytes geometry)]))))

(defn- add-node! [^Arena arena graph parents {:keys [function geometry parameters]}]
  ;; Unversioned driver symbol takes CUDA_KERNEL_NODE_PARAMS_v1.
  ;; On the 64-bit ABI: pointer, seven uints, padding, params, null extra.
  (let [p (.allocate arena 56 8)
        n (count parents)
        ^MemorySegment deps (if (pos? n) (.allocate arena (long (* n 8)) 8) MemorySegment/NULL)]
    (.set p ValueLayout/ADDRESS 0 ^MemorySegment function)
    (doseq [[i v] (map-indexed vector (kernel-dimensions geometry))]
      (.set p ValueLayout/JAVA_INT (long (+ 8 (* i 4))) (int v)))
    (.set p ValueLayout/ADDRESS 40 ^MemorySegment parameters)
    (dotimes [i n] (.setAtIndex deps ValueLayout/ADDRESS (long i) ^MemorySegment (nth parents i)))
    (output! arena PTR "cuGraphAddKernelNode" [PTR PTR I64 PTR]
             [graph deps (long n) p])))

(defn- native-invoke [operation args]
  (with-open [arena (Arena/ofConfined)]
    (case operation
      :initialize (initialize! (first args))
      :destroy-runtime (let [{:keys [context stream device]} (first args)]
                         (in-context context #(raw! "cuStreamDestroy_v2" [PTR] [stream]))
                         (raw! "cuDevicePrimaryCtxRelease_v2" [I32] [device]))
      :allocate (output! arena I64 "cuMemAlloc_v2" [I64] [(long (first args))])
      :free (raw! "cuMemFree_v2" [I64] [(long (first args))])
      :host-allocate (output! arena PTR "cuMemHostAlloc" [I64 I32] [(long (first args)) (int 0)])
      :host-free (raw! "cuMemFreeHost" [PTR] args)
      :module-load (let [bytes (first args) data (.allocate arena (long (alength bytes)))]
                     (MemorySegment/copy (MemorySegment/ofArray bytes) (long 0) data (long 0) (long (alength bytes)))
                     (output! arena PTR "cuModuleLoadData" [PTR] [data]))
      :module-function (let [[module name] args]
                         (output! arena PTR "cuModuleGetFunction" [PTR PTR]
                                  [module (.allocateFrom arena (str name))]))
      :module-unload (raw! "cuModuleUnload" [PTR] args)
      ;; CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
      :function-width (output! arena I32 "cuFuncGetAttribute" [I32 PTR] [(int 0) (first args)])
      :launch (let [[function geometry parameters stream] args]
                (raw! "cuLaunchKernel" [PTR I32 I32 I32 I32 I32 I32 I32 PTR PTR PTR]
                      (into [function] (concat (kernel-dimensions geometry)
                                               [stream parameters MemorySegment/NULL]))))
      :launch-batch (let [[commands stream] args]
                      (doseq [{:keys [function geometry parameters]} commands]
                        (native-invoke :launch [function geometry parameters stream])))
      :graph-create (do
                      (when-not (= 8 (.byteSize ValueLayout/ADDRESS))
                        (throw (ex-info "CUDA graph requires a 64-bit pointer ABI" {})))
                      (output! arena PTR "cuGraphCreate" [I32] [(int 0)]))
      :graph-add (let [[graph previous call] args]
                   (add-node! arena graph (if previous [previous] []) call))
      :graph-add-batch
      (let [[graph calls] args]
        ;; One context and arena for the entire topologically ordered batch.
        (reduce (fn [nodes {:keys [waits] :as call}]
                  (conj nodes (add-node! arena graph (mapv nodes waits) call)))
                [] calls)
        nil)
      :graph-instantiate (output! arena PTR "cuGraphInstantiateWithFlags" [PTR I64]
                                  [(first args) (long 0)])
      :graph-launch (raw! "cuGraphLaunch" [PTR PTR] args)
      :graph-destroy (raw! "cuGraphDestroy" [PTR] args)
      :executable-destroy (raw! "cuGraphExecDestroy" [PTR] args)
      :stream-sync (raw! "cuStreamSynchronize" [PTR] args)
      :upload (let [[pointer segment bytes] args]
                (raw! "cuMemcpyHtoD_v2" [I64 PTR I64] [(long pointer) segment (long bytes)]))
      :download (let [[pointer segment bytes] args]
                  (raw! "cuMemcpyDtoH_v2" [PTR I64 I64] [segment (long pointer) (long bytes)]))
      :upload-async (let [[pointer segment bytes stream] args]
                      (raw! "cuMemcpyHtoDAsync_v2" [I64 PTR I64 PTR] [(long pointer) segment (long bytes) stream]))
      :download-async (let [[pointer segment bytes stream] args]
                        (raw! "cuMemcpyDtoHAsync_v2" [PTR I64 I64 PTR] [segment (long pointer) (long bytes) stream]))
      :copy (let [[dst src bytes stream] args]
              (raw! "cuMemcpyDtoDAsync_v2" [I64 I64 I64 PTR] [(long dst) (long src) (long bytes) stream]))
      :event-create (output! arena PTR "cuEventCreate" [I32] [(int 0)])
      :event-record (raw! "cuEventRecord" [PTR PTR] args)
      :event-sync (raw! "cuEventSynchronize" [PTR] args)
      :event-destroy (raw! "cuEventDestroy_v2" [PTR] args)
      :event-query (try (raw! "cuEventQuery" [PTR] args) true
                        (catch clojure.lang.ExceptionInfo e
                          (if (= 600 (:error-code (ex-data e))) false (throw e))))
      :event-elapsed (let [[start end] args
                           out (.allocate arena ValueLayout/JAVA_FLOAT)]
                       (raw! "cuEventElapsedTime" [PTR PTR PTR] [out start end])
                       (* 1000000.0 (double (.get out ValueLayout/JAVA_FLOAT (long 0)))))
      (throw (ex-info "Unsupported CUDA transport operation"
                      {:reason :cuda-unsupported-operation :backend :cuda :operation operation})))))

(defn invoke!
  "Invoke one driver operation under the exact runtime context on this thread.
   The dynamic seam is for contract/fault tests; production always uses the Driver API."
  [operation arguments]
  (if *invoke*
    (*invoke* operation arguments)
    (let [release-operation (case operation
                              :allocate :free
                              :host-allocate :host-free
                              :module-load :module-unload
                              :graph-create :graph-destroy
                              :graph-instantiate :executable-destroy
                              :event-create :event-destroy
                              nil)]
      (in-context (when-not (contains? #{:initialize :destroy-runtime} operation) *context*)
                  #(native-invoke operation arguments)
                  (when release-operation #(native-invoke release-operation [%]))))))
