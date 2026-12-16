(ns checked-loop-device
  (:require [raster.gpu.ocl-runtime :as ocl]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.compiler.backend.cpu.codegen :as cpu]))
(load-file "design/v0.3/checked_ad_cases.clj")
(load-file "design/v0.3/checked_loop_c.clj")
(require '[checked-loop-c :as c] '[checked-ad-cases :as cases]
         '[checked-loop :as loops] '[checked-ad :as ad])

(defn gpu! [{:keys [data out n] :as b}]
  (let [arena (ocl/make-kernel-arena!)
        name "derive"]
    (try
      (ocl/register-kernel!
       name {:kernel-name name :source (c/source b :opencl) :dtype :double
             :target :opencl-c :workgroup-size 64
             :attributes {:compilation {:language-standard "CL1.2" :extensions #{"cl_khr_fp64"}}}
             :abi (vec (concat [(abi/slot 'a :input :double)
                                (abi/slot 'out :output :double :role :result)]
                               (map #(abi/slot (symbol (first %)) :scalar :int) (c/bounds b))
                               [(abi/slot 'n :scalar :int :role :bound)]))} arena)
      (ocl/invoke-registered-kernel name [data] out (mapv second (c/bounds b)) (int n))
      (finally (ocl/close-kernel-arena! arena)))))

(defn native-call [{:keys [data out n] :as b}]
  (let [so (cpu/compile-source! (c/source b :c))
        args (conj (mapv second (c/bounds b)) (int n))
        f (cpu/load-kernel so "derive" 2 (count args) :void {:pointer-access [:read :write]})]
    #(apply f data out args)))

(defn cpu! [b] ((native-call b)))

(defn signature [x] [(class x) (cases/bits x)])

(defn check! [v args]
  (let [p (cases/plan v)
        traces (mapv #(ad/linearize p %) args)
        ls (mapv #(loops/linearize p %) args)]
    (doseq [reverse? [true false]
            :let [seeds (mapv (fn [i l]
                                (if reverse?
                                  [(when (pos? (mod i 5))
                                     (let [s (nth [-0.0 0.0 0.7 -1.25] (mod i 4))]
                                       (if (instance? Float (:value l)) (float s) s)))]
                                  (mapv #((if (= % Float) float double) (- 0.25 (* 0.01 i))) (:domain l))))
                              (range) ls)
                  b (c/batch reverse? ls seeds)
                  expected (mapv (fn [l s] (mapv signature ((if reverse? (:backward l) (:forward l)) s)))
                                 traces seeds)]
            run [cpu! gpu!]]
      (java.util.Arrays/fill ^doubles (:out b) Double/NaN)
      (run b)
      (let [actual (mapv #(mapv signature %) (c/unpack b))]
        (when-not (= expected actual)
          (let [i (first (keep-indexed #(when (not= %2 (actual %1)) %1) expected))]
            (throw (ex-info "Derivative mismatch" {:method v :reverse reverse? :runner run :lane i
                                                   :expected (expected i) :actual (actual i)})))))))
  (println "Passed" v (count args) "lanes, both directions and targets"))

(defn check-boundaries! []
  (let [p (cases/plan #'cases/iterate-x)
        a (loops/linearize p [0.125 5])
        b (loops/linearize p [0.125 6])
        damaged (update a :runs (fn [runs] (mapv #(assoc % :frames []) runs)))]
    (assert (= :cohort (cases/decline #(c/batch true [a b] [[1.0] [1.0]]))))
    (assert (= :frames (cases/decline #(c/batch false [damaged] [[1.0]]))))
    (assert (= :seed (cases/decline #(c/batch true [a] [[(float 1.0)]]))))
    (assert (= :lanes (cases/decline #(c/batch true [a] []))))
    (assert (= :feedback (cases/decline
                          #(c/batch true [(assoc-in a [:runs 0 :count] 2147483648)] [[1.0]]))))
    (doseq [target [:c :opencl] reverse? [true false]]
      (assert (= (c/source (c/batch reverse? [a] [[1.0]]) target)
                 (c/source (c/batch reverse? [b] [[1.0]]) target))))))

(defn allocation-probe []
  (let [p (cases/plan #'cases/sum-x)
        mx (java.lang.management.ManagementFactory/getThreadMXBean)
        batch #(c/batch true [(loops/linearize p [0.25 %])] [[1.0]])
        batches (mapv batch [10 1000 10000])]
    (doseq [target [:c :opencl]]
      (assert (apply = (map #(c/source % target) batches))))
    (doseq [[steps b] (map vector [10 1000 10000] batches)]
      (let [call (native-call b)]
        (dotimes [_ 1000] (call))
        (let [start (.getCurrentThreadAllocatedBytes mx)]
          (dotimes [_ 1000] (call))
          (prn {:steps steps :native-call-bytes (/ (- (.getCurrentThreadAllocatedBytes mx) start) 1000.0)}))
        (assert (= [[(double (inc steps))]] (c/unpack b)))))))

(try
  (check-boundaries!)
  (allocation-probe)
  (prn (select-keys (ocl/selected-device-info) [:name :driver-version]))
  (let [xs (vec (take 67 (cycle [0.125 -0.0 Double/POSITIVE_INFINITY 0.0 -0.37
                                 Double/MIN_VALUE Double/NaN 0.4999])))]
    (doseq [[v extra] [[#'cases/sum-x [10000]] [#'cases/iterate-x [13]]
                       [#'cases/square-sum [31]] [#'cases/rounded-exit [7]]
                       [#'cases/reset-carry [2 5]] [#'cases/reset-carry [9 3]]
                       [#'cases/switch-carry [0.125 3 11]]
                       [#'cases/invariant-factor [-0.25 6]]
                       [#'cases/coupled [0.375 0]]]]
      (check! v (mapv #(into [%] extra) (if (= v #'cases/sum-x) (take 3 xs) xs)))))
  (finally (shutdown-agents)))
