(ns joint-runner
  "Fresh-process device harness for checked array programs."
  (:require [joint-storage :as storage] [joint-plan :as jp] [joint-passes :as passes] [joint :as j] [checked-ad :as ad]
            [raster.compiler.backend.cpu.codegen :as cpu]
            [raster.compiler.passes.workgroup :as tree]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.gpu.ocl-runtime :as ocl]))

(defn batch [{:keys [inputs widths in-size out-size] :as plan} lanes steps]
  (ad/admit! (= :double (:dtype plan)) :precision)
  (let [n (count lanes)]
    (ad/admit! (and (pos-int? steps) (<= steps Integer/MAX_VALUE)
                    (<= 1 (* n (max in-size out-size)) Integer/MAX_VALUE)) :batch)
    (let [data (double-array (* n in-size))
          limits (j/index-limits (:nodes plan))]
      (doseq [[lane args] (map-indexed vector lanes)]
        (ad/admit! (and (= (mapv widths inputs) (mapv count args))
                        (every? vector? args) (every? double? (mapcat identity args))) :arguments)
        (j/check-indices! limits (zipmap inputs args))
        (doseq [[i x] (map-indexed vector (mapcat identity args))]
          (aset-double data (+ (* i n) lane) x)))
      {:data data :out (double-array (* n out-size)) :plan plan :steps (int steps) :n (int n)})))

(defn unpack [{:keys [plan n out]}]
  (let [sizes (mapv (:widths plan) (:outs plan))]
    (mapv (fn [lane]
            (mapv (fn [base w]
                    (mapv #(aget ^doubles out (+ (* (+ base %) n) lane)) (range w)))
                  (reductions + 0 sizes) sizes))
          (range n))))

(defn- validate! [{:keys [plan n steps data out]}]
  (ad/admit! (= :double (:dtype plan)) :precision)
  (ad/admit! (and (= 1 (count (:streams plan))) (every? some? (map first (first (:streams plan))))
                  (= (:inputs plan) (mapv first (first (:streams plan))))
                  (= [(:in-size plan)] (:sizes plan)) (pos-int? n) (pos-int? steps) (<= steps Integer/MAX_VALUE)
                  (= (* n (:in-size plan)) (alength ^doubles data))
                  (= (* n (:out-size plan)) (alength ^doubles out))
                  (not (identical? data out))) :buffers))

(defn native-call [{:keys [plan n steps data out] :as batch}]
  (validate! batch)
  (let [so (cpu/compile-source! (jp/source plan :c))
        f (cpu/load-kernel so "joint_step" 2 2 :void {:pointer-access [:read :write]})]
    #(f data out (int steps) (int n))))

(defn upload-compatible? [{:keys [bytes dtype]} x]
  (cond
    (instance? java.lang.foreign.MemorySegment x)
    (= bytes (.byteSize ^java.lang.foreign.MemorySegment x))
    (= dtype :byte) (and (instance? byte/1 x) (= bytes (alength ^bytes x)))
    (= dtype :float) (and (instance? float/1 x) (= bytes (* 4 (alength ^floats x))))))

(defn- valid-input? [n arr {:keys [bytes shared? dtype] :as plane}]
  (if (ocl/device-buffer? arr)
    (and shared? (= dtype (:dtype arr)) (= bytes (:byte-size arr)) (ocl/assert-buffer-live! arr) true)
    (and (not (instance? java.lang.foreign.MemorySegment arr))
         (upload-compatible? (assoc plane :bytes (*' bytes (if shared? 1 n))) arr))))

(defn with-kernel [plan f]
  (let [{:keys [width groups local-bytes]} (tree/limits-1d (ocl/selected-device-info))
        dtype (:dtype plan)
        extensions (if (= dtype :double) #{"cl_khr_fp64"} #{})
        planes (storage/device-planes plan)
        _ (ad/admit! (and width (every? (:extensions (ocl/execution-device-info)) extensions)) :launch)
        reduction (:reduction plan)
        _ (when reduction
            (ad/admit! (and (<= (:width reduction) width)
                            (<= (:local-bytes (passes/tree-geometry reduction (:out-size plan)))
                                (or local-bytes tree/local-budget))) :launch))
        width (or (:width reduction) (min 64 width))
        arena (ocl/make-kernel-arena!)
        name (str "joint_step_" (clojure.lang.RT/nextID))]
    (try
      (ocl/register-kernel!
       name {:kernel-name name :source (jp/source plan :opencl name) :dtype dtype
             :target :opencl-c :workgroup-size width
             :attributes {:compilation {:language-standard "CL1.2" :extensions extensions}}
             :abi (into (mapv #(abi/slot (:name %) :input (:dtype %)) planes)
                        [(abi/slot 'out :output dtype :role :result)
                         (abi/slot 'steps :scalar :int)
                         (abi/slot 'n :scalar :int :role :bound)])} arena)
      (f (fn launch [inputs out steps n]
           (when reduction (ad/admit! (= n (:lanes reduction)) :batch))
           (let [bound (* (if reduction width n) (:work-items plan))]
             (ad/admit! (and (<= 1 bound Integer/MAX_VALUE)
                             (or (nil? groups) (<= bound (*' groups width)))) :launch)
             (when (= dtype :float)
               (ad/admit! (and (pos-int? n) (pos-int? steps)
                               (= (count inputs) (count planes))
                               (instance? float/1 out) (= (alength ^floats out) (*' n (:out-size plan)))
                               (every? true?
                                       (map #(and (not (identical? out %1)) (valid-input? n %1 %2))
                                            inputs planes))) :buffers))
             (ocl/invoke-registered-kernel name inputs out [steps] (int bound)))))
      (finally (ocl/close-kernel-arena! arena)))))

(defn gpu! [{:keys [plan n steps data out] :as batch}]
  (validate! batch)
  (with-kernel plan #(% [data] out steps n)))
