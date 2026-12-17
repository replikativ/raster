(ns checkpoint-cases
  "CPU checkpoint acceptance test. Caller supplies immutable tensor files."
  (:require [clojure.java.shell :refer [sh]]
            [clojure.test :refer [deftest is run-tests]]
            [joint :as j] [joint-storage :as storage] [joint-plan :as plan]
            [pretrained.safetensors :as st] [pretrained.safetensors.mapped :as mapped])
  (:import [java.lang.foreign Arena FunctionDescriptor Linker Linker$Option
            MemoryLayout MemorySegment SymbolLookup ValueLayout]
           [java.nio ByteOrder]
           [java.nio.file Path]))

(def tmp (first *command-line-args*))

(defn encoding [{:keys [dtype byte-order segment]}]
  (let [[fmt alignment] (case dtype "F16" [:f16 2] "BF16" [:bf16 2] "F32" [:plain 4])]
    (when-not (and (= byte-order :little-endian) (= ByteOrder/LITTLE_ENDIAN (ByteOrder/nativeOrder))
                   (zero? (mod (.address ^MemorySegment segment) alignment)))
      (throw (ex-info "Unsupported byte order or alignment" {:dtype dtype})))
    fmt))

(defn projection-plan [[w a b :as weights]]
  (let [[rows cols] (:shape w)
        [rank in] (:shape a)]
    (when-not (and (= 3 (count weights)) (every? #(= 2 (count (:shape %))) weights)
                   (= cols in) (= [rows rank] (:shape b)))
      (throw (ex-info "Incompatible projection shapes" {:shapes (mapv :shape weights)})))
    (let [g (j/extend-graph
             {:dtype :float :nodes []}
             (fn [emit]
               (let [x (emit :input [] cols)
                     [base down up] (mapv #(emit :input [] (reduce *' (:shape %))) weights)
                     y (j/matvec emit rows cols base x)
                     z (j/matvec emit rank cols down x)
                     delta (j/matvec emit rows rank up z)]
                 [(emit :add [y delta] nil)])))]
      (plan/plan g {:streams (mapv (fn [i] [[i ((:widths g) i)]]) (:inputs g))
                    :stream-encodings (into [:plain] (map encoding weights))
                    :shared-streams #{1 2 3} :factored? true}))))

(defn compile! [^Arena arena p]
  (let [file (str tmp "/" (random-uuid) ".so")
        {:keys [exit err]} (sh (or (System/getenv "RASTER_CC") "cc")
                               "-shared" "-fPIC" "-O3" "-ffp-contract=off"
                               "-x" "c" "-" "-o" file :in (plan/source p :c))]
    (when-not (zero? exit) (throw (ex-info err {:exit exit})))
    (let [lib (SymbolLookup/libraryLookup (Path/of file (make-array String 0)) arena)
          sig (FunctionDescriptor/ofVoid
               (into-array MemoryLayout (concat (repeat 5 ValueLayout/ADDRESS)
                                                [ValueLayout/JAVA_INT ValueLayout/JAVA_INT])))]
      (.downcallHandle (Linker/nativeLinker) (.orElseThrow (.find lib "joint_step"))
                       sig (make-array Linker$Option 0)))))

(defn reference [[w a b] x lanes]
  (let [mv (fn [{:keys [segment shape dtype]} data]
             (ProjectionOracle/apply segment dtype (first shape) (second shape) data lanes))
        ^floats base (mv w x)
        ^floats delta (mv b (mv a x))]
    (dotimes [i (alength base)]
      (aset-float base i (unchecked-float (+ (aget base i) (aget delta i)))))
    base))

(defn inputs [cols lanes salt]
  (float-array (map #(float (/ (- (mod (+ (* 13 %) salt) 31) 15) 16.0)) (range (* cols lanes)))))

(defn- median-ms [call]
  (dotimes [_ 3] (call))
  (let [times (repeatedly 15 #(let [start (System/nanoTime)]
                               (call)
                               (- (System/nanoTime) start)))]
    (/ (nth (sort times) 7) 1e6)))

(defn device-check! [{:keys [shape segment] :as w}]
  ;; Compare identical row-parallel kernels with staged and resident weights.
  (let [[rows cols] shape
        graph (j/extend-graph {:dtype :float :nodes []}
                              (fn [emit]
                                (let [input (emit :input [] cols)
                                      matrix (emit :input [] (* rows cols))]
                                  [(j/matvec emit rows cols matrix input)])))
        p (plan/plan graph {:streams [[[0 cols]] [[1 (* rows cols)]]]
                            :stream-encodings [:plain (encoding w)]
                            :shared-streams #{1} :parallel? true})
        staged (requiring-resolve 'joint-runner/with-kernel)
        resident (requiring-resolve 'joint-resident/with-shared!)
        examples (mapv (fn [[lanes salt]]
                         (let [x (inputs cols lanes salt)]
                           [lanes x (ProjectionOracle/apply segment (:dtype w) rows cols x lanes)]))
                       [[1 0] [3 0] [1 7]])
        measure (fn [launch]
                  (mapv (fn [[lanes x expected]]
                          (let [output (float-array (* rows lanes))
                                elapsed (median-ms #(launch x output lanes))]
                            (is (java.util.Arrays/equals ^floats expected ^floats output))
                            elapsed))
                        examples))
        held (resident p [segment]
                       (fn [run!] (measure (fn [x out n] (run! [x] out 1 n)))))
        data (.toArray ^MemorySegment segment (if (= :plain (encoding w))
                                                ValueLayout/JAVA_FLOAT ValueLayout/JAVA_BYTE))
        copied (staged p (fn [launch]
                           (is (thrown? Exception (launch [(inputs cols 1 0) (byte-array 1)]
                                                         (float-array rows) 1 1)))
                           (measure (fn [x out n] (launch [x data] out 1 n)))))]
    (is (zero? (:array-bytes p)))
    (println :opencl-base (select-keys ((requiring-resolve 'raster.gpu.ocl-runtime/selected-device-info)) [:name])
             {:lanes (mapv first examples) :resident-ms held :staged-ms copied})))

(defn exercise [base-file base-name adapter-file a-name b-name]
  (with-open [arena (Arena/ofConfined)]
    (let [w (get (mapped/map-tensors arena base-file [base-name]) base-name)
          adapters (mapped/map-tensors arena adapter-file [a-name b-name])
          weights [w (adapters a-name) (adapters b-name)]
          p (projection-plan weights)
          [rows cols] (:shape w)
          f (compile! arena p)]
      (is (= [1 2 3] (sort (:shared-streams p))))
      (is (every? #(<= % (max rows (first (:shape (second weights))))) (map second (:buffers p))))
      (println (select-keys w [:dtype :shape :offset :bytes])
               (select-keys p [:stream-bytes :array-bytes]))
      (when (= "1" (System/getenv "RASTER_CHECK_OPENCL")) (device-check! w))
      (doseq [lanes [1 3]]
        (let [x (inputs cols lanes 0)
              input (.allocateFrom arena ValueLayout/JAVA_FLOAT x)
              output (.allocate arena (* 4 lanes rows) 4)
              buffers (into [input] (map :segment weights))
              expected (reference weights x lanes)]
          (when-not (= (storage/allocated-bytes p lanes) (mapv #(.byteSize ^MemorySegment %) buffers))
            (throw (ex-info "Buffer extent mismatch" {})))
          (.invokeWithArguments ^java.lang.invoke.MethodHandle f
                                ^java.util.List (conj buffers output (int 1) (int lanes)))
          (is (java.util.Arrays/equals ^floats expected ^floats (.toArray output ValueLayout/JAVA_FLOAT))))))))

(deftest projection
  (let [args (next *command-line-args*)]
    (if args
      (apply exercise args)
      (let [path (str tmp "/tiny.safetensors")]
        (st/save-safetensors
         {"w" {:shape [5 7] :data (float-array (range 35))}
          "a" {:shape [2 7] :data (float-array (range 14))}
          "b" {:shape [5 2] :data (float-array (range 10))}} path)
        (exercise path "w" path "a" "b")))))

(let [{:keys [fail error]} (run-tests 'checkpoint-cases)]
  (shutdown-agents)
  (System/exit (+ fail error)))
