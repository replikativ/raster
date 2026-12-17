(ns joint-runner
  "Fresh-process device harness for checked array programs."
  (:require [joint-plan :as jp] [joint :as j] [checked-ad :as ad]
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

(defn with-kernel [plan f]
  (let [{:keys [width groups]} (tree/limits-1d (ocl/selected-device-info))
        _ (ad/admit! (and width (contains? (:extensions (ocl/execution-device-info)) "cl_khr_fp64")) :launch)
        width (min 64 width)
        arena (ocl/make-kernel-arena!)
        name (str "joint_step_" (clojure.lang.RT/nextID))]
    (try
      (ocl/register-kernel!
       name {:kernel-name name :source (jp/source plan :opencl name) :dtype :double
             :target :opencl-c :workgroup-size width
             :attributes {:compilation {:language-standard "CL1.2" :extensions #{"cl_khr_fp64"}}}
             :abi (into (mapv #(abi/slot (symbol (str "a" %)) :input :double)
                              (range (count (:streams plan))))
                        [(abi/slot 'out :output :double :role :result)
                         (abi/slot 'steps :scalar :int)
                         (abi/slot 'n :scalar :int :role :bound)])} arena)
      (f (fn launch [inputs out steps n]
           (let [bound (* n (:work-items plan))]
             (ad/admit! (and (<= 1 bound Integer/MAX_VALUE)
                             (or (nil? groups) (<= bound (*' groups width)))) :launch)
             (ocl/invoke-registered-kernel name inputs out [steps] (int bound)))))
      (finally (ocl/close-kernel-arena! arena)))))

(defn gpu! [{:keys [plan n steps data out] :as batch}]
  (validate! batch)
  (with-kernel plan #(% [data] out steps n)))
