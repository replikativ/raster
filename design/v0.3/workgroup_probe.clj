(ns workgroup-probe
  "Experimental OpenCL lowering. Each problem owns one complete group.
  Plan from the original program and independent arithmetic policy."
  (:require [raster.compiler.passes.workgroup :as tree]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.gpu.ocl-runtime :as ocl]
            [raster.runtime.hardware-catalogue :as catalogue]
            [joint-plan :as jp] [joint-runner :as runner] [joint-soac :as bridge]
            [joint-probe :as probe] [ordered-probe :as examples]))

(defn- literal [x]
  (when-not (Double/isFinite x) (throw (ex-info "Nonfinite literal" {:declined :literal})))
  (Double/toHexString x))

(defn- combine [op a b]
  (str "(" a (case op raster.numeric/+ "+" raster.numeric/* "*") b ")"))

(defn- kernel [entry {:keys [width kind operators initial inputs shapes element outputs
                             order extent offsets]}]
  (let [scan? (= kind :scan)
        ids (range (count operators))
        sizes (mapv #(or (first %) 1) shapes)
        sources (mapv #(str "in[base+" %1 (when (seq %2) "+i") "]") (reductions + 0 sizes) shapes)
        ports (zipmap inputs sources)
        links (volatile! -1)
        bind (fn [op x y]
               (let [id (str "v" (vswap! links inc))]
                 (println (str "double " id "=" (combine op x y) ";"))
                 id))
        at (fn [j i] (str "buf[" j "][" i "]"))
        carry #(str "carry" %)
        prefix #(combine (operators %1) (carry %1) (at %1 %2))
        out-sizes (mapv #(if (= :final (first %)) 1 extent) outputs)
        stores (map vector outputs (reductions + 0 out-sizes))]
    (with-out-str
      (println "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF")
      (println (str "__attribute__((reqd_work_group_size(" width ",1,1)))"
                    "__kernel void " entry "(__global const double *in,__global double *out,int bound){"
                    "size_t p=get_group_id(0), base=p*" (reduce + sizes) ", dst=p*" (reduce + out-sizes) ";"
                    "int t=get_local_id(0); __local double buf[" (count ids) "][" width "];"))
      (doseq [j ids :let [x (initial j)]]
        (println (str "double " (carry j) "=" (if (symbol? x) (ports x) (literal x)) ";")))
      (println (str "for(size_t b=0;b<" extent ";b+=" width "){"
                    "int m=min((size_t)" width ",(size_t)" extent "-b);"
                    "size_t i=" (if (= order :right) (str (dec extent) "-(b+t)") "b+t") ";"
                    "if(t<m){"))
      (let [xs (ir/region element sources {:constant literal :plus (partial bind 'raster.numeric/+)
                                           :times (partial bind 'raster.numeric/*)})]
        (doseq [j ids] (println (str (at j "t") "=" (xs j) ";"))))
      (println "} barrier(CLK_LOCAL_MEM_FENCE);")
      (doseq [d offsets]
        (let [mask (if scan? (str "t<m && t>=" d) (str "t%" (* 2 d) "==0 && t+" d "<m"))
              a (if scan? (str "t-" d) "t")
              b (if scan? "t" (str "t+" d))]
          (println (str "{int active=" mask ";"))
          (doseq [j ids]
            (println (str "double x" j "; if(active) x" j "="
                          (combine (operators j) (at j a) (at j b)) ";")))
          (println "barrier(CLK_LOCAL_MEM_FENCE);")
          (doseq [j ids] (println (str "if(active) " (at j "t") "=x" j ";")))
          (println "barrier(CLK_LOCAL_MEM_FENCE);}")))
      (doseq [[[role j] offset] stores :when (not= role :final)]
        (println (str "if(t<m) out[dst+" offset "+i]="
                      (case role
                        :inclusive (prefix j "t")
                        :exclusive (str "t==0?" (carry j) ":" (prefix j "t-1"))) ";")))
      (doseq [j ids]
        (println (str (carry j) "=" (prefix j (if scan? "m-1" "0")) ";")))
      (println "barrier(CLK_LOCAL_MEM_FENCE);}")
      (doseq [[[role j] offset] stores :when (= role :final)]
        (println (str "if(t==0) out[dst+" offset "]=" (carry j) ";")))
      (println "}"))))

(defn- with-batch [program policy width batch f]
  (let [{:keys [kind inputs shapes extent outputs] :as plan} (tree/plan program policy width)]
    (when (= :sequential kind) (throw (ex-info "Requires ordered execution" plan)))
    (doseq [args batch] (ir/check-arguments! inputs shapes args))
    (let [device (ocl/selected-device-info)
          n (count batch)
          sizes (mapv #(if (= :final (first %)) 1 extent) outputs)
          total (reduce + sizes)
          bound (*' n width)]
      (when-not (and (pos? n) (seq inputs) (<= width (:max-work-group-size device))
                     (contains? (:extensions (ocl/execution-device-info)) "cl_khr_fp64")
                     (<= (max bound (*' n total) (*' n (reduce + (map #(or (first %) 1) shapes))))
                         Integer/MAX_VALUE))
        (throw (ex-info "Unsupported launch" {:declined :launch})))
      (let [data (double-array (flatten batch))
            out (double-array (* n total))
            name (str "tree_" (clojure.lang.RT/nextID))
            source (kernel name plan)
            arena (ocl/make-kernel-arena!)]
        (try
          (ocl/register-kernel!
           name {:kernel-name name :source source :dtype :double :target :opencl-c
                 :workgroup-size width
                 :attributes {:compilation {:language-standard "CL1.2" :extensions #{"cl_khr_fp64"}}}
                 :abi [(abi/slot 'in :input :double) (abi/slot 'out :output :double :role :result)
                       (abi/slot 'bound :scalar :int :role :bound)]} arena)
          (f data out sizes outputs (fn [x y] (ocl/invoke-registered-kernel name [x] y [] (int bound))))
          (finally (ocl/close-kernel-arena! arena)))))))

(defn execute! [program policy width batch]
  (with-batch program policy width batch
    (fn [data ^doubles out sizes outputs launch]
      (launch data out)
      (mapv (fn [p]
              (mapv (fn [[role _] offset size]
                      (let [a (+ (* p (reduce + sizes)) offset)]
                        (if (= role :final) (aget out a)
                            (mapv #(aget out %) (range a (+ a size))))))
                    outputs (reductions + 0 sizes) sizes))
            (range (count batch))))))

(defn trials
  "Propose widths for measurement. Catalogue data supplies a preference
  only. Keep generic controls even when a device matches a known model."
  [program policy {:keys [name max-work-group-size]}]
  (let [warp (:warp-size (catalogue/find-gpu-spec name))
        suggested (when (pos-int? warp) (map #(*' warp %) [1 2 3 4]))
        widths (distinct (concat suggested [32 128] (when (pos-int? max-work-group-size)
                                                     [(min max-work-group-size 32)])))]
    {:device name :catalogue-warp warp
     :widths (filterv (fn [w]
                        (and (pos-int? max-work-group-size) (<= w max-work-group-size)
                             (not= :sequential (:kind (tree/plan program policy w)))))
                      widths)}))

(defn measure []
  ;; One problem gives identical contiguous layouts. Dyadic inputs
  ;; ensure that both legal numerical orders have the same exact answer.
  (doseq [n [608 65537 262144]
          :let [p (examples/loss n)
                search (trials p :reassociate (ocl/selected-device-info))]
          width (:widths search)]
    (let [batch [[(vec (repeat n 0.5)) (vec (repeat n 0.25))]]
          expected (* n 0.5625)]
      (with-batch p :reassociate width batch
        (fn [data _ _ _ cooperative]
          (runner/with-kernel (jp/plan (bridge/lower p))
            (fn [ordered]
              (let [x (ocl/buffer-of-array data)]
                (try
                  (let [y (ocl/make-buffer 1 :double)
                        time-call (fn [launch]
                                    (let [us (probe/median-us launch)]
                                      (when-not (= expected (first (ocl/buffer->array y)))
                                        (throw (ex-info "Wrong result" {:n n})))
                                      us))]
                    (try
                      (prn (assoc search :n n :width width
                                  :ordered-us (time-call #(ordered [x] y 1 1))
                                  :tree-us (time-call #(cooperative x y))))
                      (finally (ocl/free-buffer! y))))
                  (finally (ocl/free-buffer! x)))))))))))
