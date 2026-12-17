(ns workgroup-probe
  "Experimental OpenCL lowering. Contiguous one- and multi-group schedules.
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
                             order extent offsets tiles partials]}]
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
                    "size_t p=get_group_id(0)" (when tiles (str "/" tiles)) ", base=p*" (reduce + sizes) ", dst=p*" (reduce + out-sizes) ";"
                    "int t=get_local_id(0); __local double buf[" (count ids) "][" width "];"))
      (doseq [j ids :when (nil? tiles) :let [x (initial j)]]
        (println (str "double " (carry j) "=" (if (symbol? x) (ports x) (literal x)) ";")))
      (println (str (if tiles (str "{size_t tile=get_group_id(0)%" tiles ", b=tile*" width ";")
                                (str "for(size_t b=0;b<" extent ";b+=" width "){"))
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
      (if tiles
        (do
          (doseq [j ids]
            (println (if scan?
                       (str "if(t<m)out[p*" partials "+" (* j extent) "+b+t]=" (at j "t") ";")
                       (str "if(t==0)out[p*" partials "+" (* j tiles) "+tile]=" (at j "0") ";"))))
          (println "}"))
        (do
          (doseq [[[role j] offset] stores :when (not= role :final)]
            (println (str "if(t<m) out[dst+" offset "+i]="
                          (case role
                            :inclusive (prefix j "t")
                            :exclusive (str "t==0?" (carry j) ":" (prefix j "t-1"))) ";")))
          (doseq [j ids]
            (println (str (carry j) "=" (prefix j (if scan? "m-1" "0")) ";")))
          (println "barrier(CLK_LOCAL_MEM_FENCE);}")
          (doseq [[[role j] offset] stores :when (= role :final)]
            (println (str "if(t==0) out[dst+" offset "]=" (carry j) ";")))))
      (println "}"))))

(defn- continuation [entry stage {:keys [kind inputs initial operators extent shapes outputs
                                         tiles partials carries width order]}]
  (let [scan? (= kind :scan)
        ids (range (count operators))
        sizes (mapv #(or (first %) 1) shapes)
        ports (zipmap inputs (map #(str "in[base+" % "]") (reductions + 0 sizes)))
        lengths (mapv #(if (= :final (first %)) 1 extent) outputs)
        stores (map vector outputs (reductions + 0 lengths))
        carry #(str "c" %)
        position #(str "p*" carries "+" (* % (inc tiles)) "+q")
        row #(str "tmp[p*" partials "+" (* %1 (if scan? extent tiles)) "+" %2 "]")]
    (with-out-str
      (println "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF")
      (println (str "__kernel void " entry "(__global const double *in,__global const double *tmp,"
                    "__global double *out,int bound){"))
      (case stage
        :carry
        (do
          (println (str "size_t p=get_global_id(0),base=p*" (reduce + sizes)
                        ",dst=p*" (reduce + lengths) ";"))
          (doseq [j ids :let [x (initial j)]]
            (println (str "double " (carry j) "=" (if (symbol? x) (ports x) (literal x)) ";")))
          (println (str "size_t q=0;for(;q<" tiles ";++q){"))
          (doseq [j ids]
            (when scan? (println (str "out[" (position j) "]=" (carry j) ";")))
            (let [ix (if scan? (str "min((q+1)*" width ",(size_t)" extent ")-1") "q")]
              (println (str (carry j) "=" (combine (operators j) (carry j) (row j ix)) ";"))))
          (println "}")
          (if scan?
            (doseq [j ids] (println (str "out[" (position j) "]=" (carry j) ";")))
            (doseq [[[_ j] offset] stores]
              (println (str "out[dst+" offset "]=" (carry j) ";")))))
        :inject
        (do
          (println (str "size_t p=get_group_id(0)/" tiles ",q=get_group_id(0)%" tiles
                        ",t=get_local_id(0),u=q*" width "+t,dst=p*" (reduce + lengths) ";"
                        "if(u>=" extent ")return; size_t i="
                        (if (= order :right) (str (dec extent) "-u") "u") ";"))
          (doseq [[[role j] offset] stores
                  :let [prior (str "in[" (position j) "]")
                        prefix #(combine (operators j) prior (row j %))]]
            (if (= role :final)
              (println (str "if(u==0)out[dst+" offset "]=in[p*" carries "+"
                            (+ (* j (inc tiles)) tiles) "];"))
              (println (str "out[dst+" offset "+i]="
                            (if (= role :inclusive) (prefix "u")
                                (str "t==0?" prior ":" (prefix "u-1"))) ";"))))))
      (println "}"))))

(defn- register! [arena plan stage bound]
  (let [name (str "tree_" (clojure.lang.RT/nextID))
        first? (#{:single :tiles} stage)
        args (if first? '[in] '[in tmp])]
    (ocl/register-kernel!
     name {:kernel-name name :source (if first? (kernel name plan) (continuation name stage plan))
           :dtype :double :target :opencl-c :workgroup-size (if (= stage :carry) 1 (:width plan))
           :attributes {:compilation {:language-standard "CL1.2" :extensions #{"cl_khr_fp64"}}}
           :abi (into (mapv #(abi/slot % :input :double) args)
                      [(abi/slot 'out :output :double :role :result)
                       (abi/slot 'bound :scalar :int :role :bound)])} arena)
    (fn [xs y] (ocl/invoke-registered-kernel name xs y [] (int bound)))))

(defn- workspace [size f]
  (if (zero? size) (f nil)
    (let [b (ocl/make-buffer size :double)]
      (try (f b) (finally (ocl/free-buffer! b))))))

(defn- with-batch [program policy width batch multi? f]
  (let [{:keys [kind inputs shapes extent outputs tiles partials carries stages] :as plan}
        ((if multi? tree/multi-group-plan tree/plan) program policy width)]
    (when (= :sequential kind) (throw (ex-info "Requires ordered execution" plan)))
    (doseq [args batch] (ir/check-arguments! inputs shapes args))
    (let [device (ocl/selected-device-info)
          n (count batch)
          sizes (mapv #(if (= :final (first %)) 1 extent) outputs)
          total (reduce + sizes)
          bound (*' n width (or tiles 1))
          tmp (*' n (or partials 0))
          sums (*' n (or carries 0))]
      (when-not (and (pos? n) (seq inputs) (<= width (:max-work-group-size device))
                     (contains? (:extensions (ocl/execution-device-info)) "cl_khr_fp64")
                     (<= (max bound tmp sums (*' n total) (*' n (reduce + (map #(or (first %) 1) shapes))))
                         Integer/MAX_VALUE))
        (throw (ex-info "Unsupported launch" {:declined :launch})))
      (let [data (double-array (flatten batch))
            out (double-array (* n total))
            arena (ocl/make-kernel-arena!)]
        (try
          (let [launch (into {} (for [s (or stages [:single])]
                                  [s (register! arena plan s (if (= s :carry) n bound))]))]
            (workspace tmp
              (fn [t]
                (workspace sums
                  (fn [c]
                    (f data out sizes outputs
                       (fn [x y]
                         (if multi?
                           (do ((:tiles launch) [x] t)
                               ((:carry launch) [x t] (or c y))
                               (when c ((:inject launch) [c t] y)))
                           ((:single launch) [x] y)))))))))
          (finally (ocl/close-kernel-arena! arena)))))))

(defn execute!
  ([program policy width batch] (execute! program policy width batch false))
  ([program policy width batch multi?]
   (with-batch program policy width batch multi?
    (fn [data ^doubles out sizes outputs launch]
      (launch data out)
      (mapv (fn [p]
              (mapv (fn [[role _] offset size]
                      (let [a (+ (* p (reduce + sizes)) offset)]
                        (if (= role :final) (aget out a)
                            (mapv #(aget out %) (range a (+ a size))))))
                    outputs (reductions + 0 sizes) sizes))
            (range (count batch)))))))

(defn trials
  "Propose widths for measurement. Catalogue data supplies a preference
  only. Keep generic controls even when a device matches a known model."
  [program policy {:keys [name max-work-group-size]}]
  (let [warp (:warp-size (catalogue/find-gpu-spec name))
        suggested (when (pos-int? warp) (map #(*' warp %) [1 2 3 4]))
        per-pair (:local-bytes (tree/plan program policy 2))
        cap (when (and per-pair (pos-int? max-work-group-size))
              (min max-work-group-size (quot (* 2 tree/local-budget) per-pair)))
        widths (distinct (concat suggested [32 128] (when cap [(min cap 32)])))]
    {:device name :catalogue-warp warp
     :widths (filterv (fn [w]
                        (and (pos-int? max-work-group-size) (<= w max-work-group-size)
                             (not= :sequential (:kind (tree/plan program policy w)))))
                      widths)}))

(defn candidates
  "Declared extra global workspace is per batch. Local storage is per group."
  [program policy device n budget]
  (when-not (and (pos-int? n) (nat-int? budget))
    (throw (ex-info "Invalid batch or workspace limit" {:declined :workspace})))
  (let [search (trials program policy device)]
    (assoc search :candidates
           (vec (for [w (:widths search)
                      :let [p (tree/multi-group-plan program policy w)]
                      multi? [false true]
                      :let [bytes (if multi? (*' n (:workspace-bytes p)) 0)
                            reason (cond
                                     (empty? (:inputs p)) :no-input
                                     (and multi? (= 1 (:tiles p))) :one-tile
                                     (> bytes budget) :workspace
                                     (> (*' n w (if multi? (:tiles p) 1)) Integer/MAX_VALUE) :launch)]]
                  (cond-> {:width w :multi? multi? :workspace-bytes bytes :local-bytes (:local-bytes p)}
                    reason (assoc :declined reason)))))))

(defn- time-checked [program policy batch expected {:keys [width multi?] :as candidate}]
  (with-batch program policy width batch multi?
    (fn [data ^doubles out _ _ launch]
      (let [x (ocl/buffer-of-array data)]
        (try
          (workspace (alength out)
            (fn [y]
              (let [us (probe/median-us #(launch x y))
                    ^doubles result (ocl/buffer->array y)]
                (when-not (java.util.Arrays/equals ^doubles expected result)
                  (throw (ex-info "Device disagrees with scheduled tree" candidate)))
                (assoc candidate :median-us us))))
          (finally (ocl/free-buffer! x)))))))

(defn explore!
  "Measure resident buffers, including synchronization after each launch.
  The winner is specific to this invocation. Keep declined schedules visible."
  [program policy batch budget]
  (let [device (ocl/selected-device-info)
        search (candidates program policy device (count batch) budget)
        fp64? (contains? (:extensions (ocl/execution-device-info)) "cl_khr_fp64")
        oracle (memoize (fn [width]
                          (double-array (flatten (mapv #(tree/interpret program % policy width) batch)))))
        runs (mapv (fn [c]
                     (cond (:declined c) c
                           (not fp64?) (assoc c :declined :fp64)
                           :else (time-checked program policy batch (oracle (:width c)) c)))
                   (:candidates search))]
    (assoc search :driver (:driver-version device) :candidates runs
           :winner (first (sort-by :median-us (filter :median-us runs))))))

(defn measure []
  (doseq [n [608 65537 262144]]
    (let [p (examples/loss n)
          batch [[(vec (repeat n 0.5)) (vec (repeat n 0.25))]]]
      (runner/with-kernel (jp/plan (bridge/lower p))
        (fn [ordered]
          (let [x (ocl/buffer-of-array (double-array (flatten batch)))]
            (try
              (workspace 1
                (fn [y]
                  (let [us (probe/median-us #(ordered [x] y 1 1))]
                    (when-not (= (* n 0.5625) (first (ocl/buffer->array y)))
                      (throw (ex-info "Ordered baseline mismatch" {:n n})))
                    (prn (assoc (explore! p :reassociate batch (* 64 1024 1024))
                                :n n :ordered-us us)))))
              (finally (ocl/free-buffer! x)))))))))
