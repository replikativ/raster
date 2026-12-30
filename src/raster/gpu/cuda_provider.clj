(ns raster.gpu.cuda-provider
  "One CUDA device for `raster.gpu.device`: compile, allocate, copy, launch, wait."
  (:require [raster.gpu.cuda-driver :as driver]
            [raster.gpu.cuda-nvrtc :as nvrtc])
  (:import [java.lang.foreign Arena MemorySegment ValueLayout]))

(defn- parameters
  "The arguments [dtype x] of one launch: pointers to their values."
  ^MemorySegment [^Arena arena arguments]
  (let [n (count arguments) values (.allocate arena (long (* 8 n)) 8) slots (.allocate arena (long (* 8 n)) 8)]
    (dotimes [i n]
      (let [[dtype x] (nth arguments i) at (* 8 i)]
        (case dtype
          :float (.set values ValueLayout/JAVA_FLOAT at (float x))
          :double (.set values ValueLayout/JAVA_DOUBLE at (double x))
          :long (.set values ValueLayout/JAVA_LONG at (long x)))
        (.set slots ValueLayout/ADDRESS at (.asSlice values at 8))))
    slots))

(defn- command [arena functions [{:keys [name groups width waits]} arguments]]
  {:waits waits :function (functions name) :parameters (parameters arena arguments)
   :geometry {:group-count [groups] :workgroup-size [width] :shared-memory-bytes 0}})

(defn- commands [arena modules launches]
  (mapv (fn [[{:keys [callee]} :as launch]]
          (command arena (:functions (modules callee)) launch))
        launches))

(defn- record!
  "The driver copies kernel argument values at node addition. Retire the
  definition once instantiated. Only the executable survives recording."
  [native! modules launches]
  (with-open [arena (Arena/ofConfined)]
    (let [graph (native! :graph-create)
          cleanup (fn [^Throwable e op x]
                    (try (native! op x)
                         (catch Throwable u (when-not (identical? u e) (.addSuppressed e u))))
                    (throw e))
          executable
          (try
            (native! :graph-add-batch graph (commands arena modules launches))
            (native! :graph-instantiate graph)
            (catch Throwable e (cleanup e :graph-destroy graph)))]
      (try
        (native! :graph-destroy graph)
        executable
        (catch Throwable e (cleanup e :executable-destroy executable))))))

(defn open
  "The operations on device 0. An address is a number. Launch and replay
  return before the device is done. `:wait` covers all copies and launches."
  []
  (let [{:keys [context stream compute-capability] :as state} (driver/invoke! :initialize [0])
        native! (fn [operation & args] (binding [driver/*context* context] (driver/invoke! operation args)))
        architecture (str "compute_" (apply str compute-capability))]
    {:target :cuda-c
     :facts (dissoc state :context :stream)
     :toolchain #(when (nvrtc/available?)
                   {:nvrtc-version (nvrtc/version)
                    :compiler-options (nvrtc/compiler-options architecture [])
                    :virtual-header-version nvrtc/virtual-header-version})
     :compile (fn [source names]
                (when (seq names)
                  (let [module (native! :module-load (:ptx (nvrtc/compile-ptx source "module" architecture)))]
                    (try (let [functions (into {} (map (fn [n] [n (native! :module-function module n)])) names)]
                           ;; :widths has the widest group of each kernel.
                           {:module module :functions functions :widths (update-vals functions (partial native! :function-width))})
                         (catch Throwable e
                           (try (native! :module-unload module) (catch Throwable u (.addSuppressed e u)))
                           (throw e))))))
     :unload (fn [{:keys [module]}] (when module (native! :module-unload module)))
     :allocate (fn [bytes] (native! :allocate bytes))
     :free (fn [address] (native! :free address))
     ;; Both directions use the batch stream. If either copy throws,
     ;; the same drain at teardown covers a possibly outstanding copy.
     :upload (fn [address ^MemorySegment host]
               (native! :upload-async address host (.byteSize host) stream)
               (native! :stream-sync stream))
     :download (fn [address ^MemorySegment host]
                 (native! :download-async address host (.byteSize host) stream)
                 (native! :stream-sync stream))
     :launch (fn [{:keys [functions]} launches]
               (with-open [arena (Arena/ofConfined)]
                 (native! :launch-batch (mapv #(command arena functions %) launches) stream)))
     :launch-joined (fn [modules launches]
                      (with-open [arena (Arena/ofConfined)]
                        (native! :launch-batch (commands arena modules launches) stream)))
     :graph-supported? driver/graph-supported?
     :record (partial record! native!)
     :replay #(native! :graph-launch % stream)
     :destroy-recording #(native! :executable-destroy %)
     :wait (fn [] (native! :stream-sync stream))
     :close (fn [] (driver/invoke! :destroy-runtime [state]))}))
