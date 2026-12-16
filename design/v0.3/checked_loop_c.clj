(ns checked-loop-c
  "Experimental C-family lowering of one cohort of equal checked loop schedules.
  No source forms or user identifiers enter the emitter."
  (:require [clojure.string :as str] [checked-linear :as lin] [checked-ad :as ad]))

(defn- describe [reverse? {:keys [kernel frames stable count]}]
  (let [p (lin/validate (if reverse? @(:transpose kernel) (:program kernel)))
        fixed (vec (sort (keys stable)))
        varying (vec (sort (remove (set fixed) (keys (:residuals p)))))
        domain (mapv second (:inputs p))
        range-types (mapv second (:outputs p))]
    (ad/admit! (and (pos-int? count) (<= count Integer/MAX_VALUE)
                    (or (= 1 count) (= domain range-types))) :feedback)
    (ad/admit! (and (= (update-vals stable class) (select-keys (:residuals p) fixed))
                    (= (clojure.core/count frames) (if (seq varying) count 0))
                    (every? #(= (update-vals % class) (select-keys (:residuals p) varying)) frames))
               :frames)
    {:program p :fixed fixed :varying varying :trips count :reverse? reverse?
     :domain domain :range range-types}))

(defn- schedule [reverse? runs]
  (ad/admit! (<= 1 (count runs) 64) :run-budget)
  (let [plan (mapv #(describe reverse? %) (if reverse? (rseq runs) runs))]
    (doseq [[a b] (partition 2 1 plan)]
      (ad/admit! (= (:range a) (:domain b)) :connection))
    plan))

(defn- pack-run [{:keys [fixed varying]} {:keys [stable frames]}]
  (concat (map stable fixed) (mapcat #(map % varying) frames)))

(defn batch
  "Pack adjacent lanes together. Each slot has a distinct presence bit.
  Store frames in execution order even for reverse traversal."
  [reverse? linearizations seeds]
  (let [n (count seeds)
        _ (ad/admit! (and (pos? n) (= n (count linearizations))) :lanes)
        plan (schedule reverse? (:runs (first linearizations)))
        inputs (:domain (first plan))
        outputs (:range (peek plan))
        width (reduce + (* 2 (count inputs))
                      (for [{:keys [fixed varying trips]} plan]
                        (+ (count fixed) (* trips (count varying)))))
        out-size (* n 2 (count outputs))
        _ (ad/admit! (and (<= 1 (* n width) Integer/MAX_VALUE)
                           (<= 1 out-size Integer/MAX_VALUE)) :extent)
        data (double-array (* n width))]
    (doseq [lane (range n)]
      (let [runs (:runs (nth linearizations lane))
            args (nth seeds lane)]
        (ad/admit! (= plan (schedule reverse? runs)) :cohort)
        (ad/admit! (and (= (count inputs) (count args))
                        (every? true? (map #(or (nil? %1) (= (class %1) %2)) args inputs))) :seed)
        (let [xs (concat (mapcat #(if (nil? %) [0.0 0.0] [1.0 %]) args)
                         (mapcat pack-run plan (if reverse? (rseq runs) runs)))]
          (doseq [[i x] (map-indexed vector xs)]
            (aset-double data (+ lane (* i n)) (double x))))))
    {:plan plan :n n :data data :out (double-array out-size)}))

(defn unpack [{:keys [plan n out]}]
  (mapv (fn [lane]
          (mapv (fn [i c]
                  (let [at (+ lane (* 2 i n))]
                    (when (pos? (aget ^doubles out at))
                      (let [x (aget ^doubles out (+ n at))]
                        (if (= c Float) (unchecked-float x) x)))))
                (range) (:range (peek plan))))
        (range n)))

(defn- ctype [c] (if (= c Float) "float" "double"))
(defn- decl [id c flag value]
  (println (str "int p" id "=" flag "; " (ctype c) " v" id "=" value ";")))

(defn- row [[id c terms]]
  (decl id c 0 0)
  (doseq [[src k] terms]
    (ad/admit! (or (nil? k) (vector? k)) :literal-coefficient)
    (let [x (str "(double)v" src (when k (str "*r" (second k))))]
      (println (str "if(p" src "){ " (ctype c) " x=(" (ctype c) ")(" x ");"
                    " v" id "=p" id "?(" (ctype c) ")((double)v" id "+(double)x):x;"
                    " p" id "=1; }")))))

(defn- bound [j trips] (if (= 1 trips) "1" (str "steps" j)))

(defn bounds [{:keys [plan]}]
  (keep-indexed (fn [j {:keys [trips]}]
                  (when (> trips 1) [(bound j trips) (int trips)]))
                plan))

(defn- segment [j {:keys [program fixed varying trips reverse?]}]
  (let [{:keys [inputs outputs rows]} program
        state #(str "s" %1 "_" %2)
        limit (bound j trips)]
    (println "{")
    (doseq [id fixed] (println (str "double r" id "=a[offset++*n+lane];")))
    (doseq [[i [id c]] (map-indexed vector inputs)]
      (decl id c (str "p" (state j i)) (str "v" (state j i))))
    (println (str "for(int t=0;t<" limit ";++t){"))
    (doseq [[i id] (map-indexed vector varying)]
      (println (str "double r" id "=a[(offset+" i "+" (count varying) "*"
                    (if reverse? (str "(" limit "-1-t)") "t") ")*n+lane];")))
    (doseq [r rows] (row r))
    ;; Stage every destination before changing any old carry.
    (doseq [[i [id _]] (map-indexed vector outputs)
            :let [dst (state (inc j) i)]]
      (println (str "p" dst "=" (if id (str "p" id) 0) "; v" dst "=" (if id (str "v" id) 0) ";")))
    (when (> trips 1)
      (doseq [[i [id]] (map-indexed vector inputs)
              :let [dst (state (inc j) i)]]
        (println (str "p" id "=p" dst "; v" id "=v" dst ";"))))
    (println (str "} offset+=" limit "*" (count varying) "; }"))))

(defn source [{:keys [plan] :as b} target]
  (with-out-str
    (let [params (str/join (map (fn [[name]] (str "int " name ",")) (bounds b)))]
      (case target
        :opencl (println (str "#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__kernel void derive(__global const double *a,__global double *out," params "int n){
size_t lane=get_global_id(0); if(lane>=(size_t)n)return;"))
        :c (println (str "void derive(const double *a,double *out," params "int n){
for(int lane=0;lane<n;++lane){"))))
    (println "int offset=0;")
    (doseq [[i c] (map-indexed vector (:domain (first plan)))]
      (decl (str "s0_" i) c "(int)a[offset++*n+lane]" "a[offset++*n+lane]"))
    (doseq [[j run] (map-indexed vector plan)]
      (doseq [[i c] (map-indexed vector (:range run))]
        (decl (str "s" (inc j) "_" i) c 0 0))
      (segment j run))
    (doseq [i (range (count (:range (peek plan))))
            :let [id (str "s" (count plan) "_" i)]]
      (println (str "out[" (* 2 i) "*n+lane]=p" id ";out[" (inc (* 2 i)) "*n+lane]=v" id ";")))
    (println (if (= target :c) "}}" "}"))))
