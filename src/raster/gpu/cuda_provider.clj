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

(defn open
  "The operations on device 0. An address is a number. `:launch` and nothing else
  returns before the device is done. `:wait` covers all copies and launches."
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
     ;; Launches [kernel arguments], one after the other.
     :launch (fn [{:keys [functions]} launches]
               (with-open [arena (Arena/ofConfined)]
                 ;; The driver copies the arguments before it returns.
                 (native! :launch-batch
                          (mapv (fn [[{:keys [name groups width]} arguments]]
                                  {:function (functions name) :parameters (parameters arena arguments)
                                   :geometry {:group-count [groups] :workgroup-size [width] :shared-memory-bytes 0}})
                                launches)
                          stream)))
     :wait (fn [] (native! :stream-sync stream))
     :close (fn [] (driver/invoke! :destroy-runtime [state]))}))
