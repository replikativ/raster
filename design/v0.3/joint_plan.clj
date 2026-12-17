(ns joint-plan
  "Schedule pure array equations. The same plan feeds host C and OpenCL."
  (:require [raster.compiler.ir.ordered :as ordered]
            [clojure.string :as str] [joint :as j] [joint-passes :as passes] [checked-ad :as ad]))

(def verify-storage! passes/verify-storage!)

(defn plan
  ([g] (plan g {}))
  ([g opts] (passes/run g opts nil)))

(defn delayed [{:keys [primal residuals] :as bundle}]
  (let [[_ backward] (j/split bundle)
        {:keys [inputs widths outs]} primal
        saved (vec (remove (set (concat inputs outs)) residuals))
        forward (plan (assoc primal :outs (into outs saved)))
        refs (zipmap residuals (:inputs backward))
        planes (fn [ids] (mapv #(vector (refs %) (widths %)) ids))
        seeds (subvec (:inputs backward) (count residuals))
        result-planes (mapv (fn [i id]
                              [(when (and (not ((set inputs) id))
                                          (= i (.indexOf ^java.util.List (:outs forward) id)))
                                 (refs id))
                               (widths id)])
                            (range) (:outs forward))
        streams [(planes inputs) result-planes
                 (mapv #(vector % ((:widths backward) %)) seeds)]]
    {:forward forward :backward (plan backward {:streams streams})
     :borrowed (filterv (set inputs) residuals) :saved saved}))

(defn- loop! [n body]
  (println (str "for(int i=0;i<" n ";++i){ " body " }")))

(defn- address [id {:keys [stride groups indices]} ix]
  (if indices (str "idx" id "[" ix "]") (str "((" ix "/" stride ")%" groups ")")))

(defn- scatter! [factored? id {:keys [length stride groups] :as attr} dst value]
  ;; If the domain is a whole number of periods, enumerate it in exactly
  ;; the original order. The middle counter is the projected index.
  (let [period (when stride (* stride groups))]
    (loop! groups (str (dst "i") "=0.0;"))
    (if (and factored? period (zero? (mod length period)))
      (println (str "for(int q=0;q<" (quot length period) ";++q)"
                    "for(int g=0;g<" groups ";++g){"
                    "double acc=" (dst "g") ";"
                    "for(int k=0;k<" stride ";++k){"
                    "int i=(q*" groups "+g)*" stride "+k;"
                    "acc+=" value ";}"
                    (dst "g") "=acc;}"))
      (loop! length (str (dst (address id attr "i")) "+=" value ";")))))

(defn literal [x]
  (ad/admit! (Double/isFinite x) :constant)
  (Double/toHexString x))

(defn- choose [flag yes no] (str "((" flag ")!=0.0?(" yes "):(" no "))"))

(defn step!
  "Emit one simultaneous transition. Store each emission before the carry commit."
  [lambda names operands store!]
  (let [ids (range (count names))
        serial (volatile! -1)
        bind (fn [expr]
               (let [v (str "tmp" (vswap! serial inc))]
                 (println (str "double " v "=" expr ";"))
                 v))
        binary (fn [op x y] (bind (str x op y)))]
    (let [next-values (ordered/region lambda operands
                                      {:plus (partial binary "+") :times (partial binary "*")
                                       :select #(bind (choose %1 %2 %3)) :constant literal})
          k (count ids)]
      (doseq [[row value] (map-indexed vector (drop k next-values))]
        (store! row value))
      ;; Snapshot even a bare carry reference before updating any carry.
      (doseq [i ids] (println (str "double next" i "=" (next-values i) ";")))
      (doseq [i ids] (println (str (names i) "=next" i ";"))))))

(defn- fold! [[_ {:keys [inputs]} [equation]] sources dst emit-locals!]
  (let [[_ _ _ [_ {:keys [extent identities order]} arrays captures lambda]] equation
        ids (range (count identities))
        names (mapv #(str "carry" %) ids)
        env (zipmap inputs sources)
        operands (into names (map env (into arrays captures)))]
    (println "{")
    (doseq [i ids]
      (let [x (identities i)]
        (println (str "double " (names i) "=" (if (symbol? x) (env x) (literal x)) ";"))))
    (println (if (= order :right)
               (str "for(int i=" (dec extent) ";i>=0;--i){")
               (str "for(int i=0;i<" extent ";++i){")))
    (emit-locals!)
    (step! lambda names operands
           (fn [row value]
             (println (str (dst (str (+ (count ids) (* row extent)) "+i")) "=" value ";"))))
    (println "}")
    (doseq [i ids] (println (str (dst i) "=" (names i) ";")))
    (println "}")))

(defn- body! [{:keys [nodes locations widths outs feedback factored? parallel? live fused owners slots buffers intervals]}]
  (let [at locations
        locals (group-by owners (sort (keys owners)))
        local #(str "element" %)
        state #(str "s" %1 "[" %2 "]")
        temp #(str "b" (slots %1) "[" %2 "]")
        input (fn [id ix] (let [[k offset] (at id)] (str "a" k "[(" offset "+" ix ")*n+lane]")))]
    (letfn [(expression [id ix]
              (cond
                (contains? feedback id) (state id ix)
                (contains? at id) (input id ix)
                (owners id) (local id)
                (fused id) (rhs id ix)
                :else (temp id ix)))
            (rhs [id ix]
              (let [[op [x y z] attr] (nodes id)]
                (case op
                  (:add :multiply) (str "(" (expression x ix) (if (= op :add) "+" "*")
                                        (expression y ix) ")")
                  :select (choose (expression x ix) (expression y ix) (expression z ix))
                  :constant (literal (:value attr))
                  :shift (let [left? (= attr :left)
                               edge (if left? 0 (dec (widths x)))
                               prev (str "((" ix ")" (if left? "-1" "+1") ")")]
                           (str "((" ix ")==" edge "?" (expression y "0") ":" (expression x prev) ")"))
                  :slice (expression x (str "(" (:offset attr) "+" ix ")"))
                  :indexed-gather (expression x (str "((int)" (expression y ix) ")"))
                  :gather (expression x (address id attr ix)))))]
      ;; Raw kernel callers can bypass host packing. Guard conversion
      ;; and indirect memory access before any output or feedback writes.
      (doseq [[id limit] (sort (j/index-limits nodes))]
        (loop! (widths id) (str "double ix=" (input id "i") ";"
                                "if(!(ix>=0.0 && ix<" limit " && ix==(int)ix))return;")))
      (doseq [id (sort live) :let [idx (:indices (last (nodes id)))] :when idx]
        (println (str "const int idx" id "[]={" (str/join "," idx) "};")))
      (if parallel?
        (let [[_ [src] {:keys [length stride groups]}] (nodes (first outs))]
          (println (str "double acc=0.0;"
                        "for(int q=0;q<" (quot length (* groups stride)) ";++q)"
                        "for(int k=0;k<" stride ";++k){"
                        "int i=(q*" groups "+g)*" stride "+k;"
                        "acc+=" (expression src "i") ";}"
                        "out[g*n+lane]=acc;")))
        (do
          (doseq [[k [_ size]] (map-indexed vector buffers)]
            (println (str "double b" k "[" size "];")))
          (doseq [id (sort (keys feedback))]
            (println (str "double s" id "[" (widths id) "];"))
            (loop! (widths id) (str (state id "i") "=" (input id "i") ";")))
          (println "for(int step=0;step<steps;++step){")
          (doseq [[id _ w] intervals :let [[op [x] attr] (nodes id)]]
            (case op
              :fold (let [scalar (set (j/scalar-ports attr))
                          args (second (nodes id))
                          sources (mapv #(expression %2 (if (scalar %1) "0" "i")) (range) args)]
                      (fold! attr sources #(temp id %)
                           (fn []
                             (doseq [v (locals id)]
                               (println (str "double " (local v) "=" (rhs v "i") ";"))))))
              :indexed-add
              (let [index (second (second (nodes id)))]
                (loop! w (str (temp id "i") "=0.0;"))
                (loop! (widths index)
                       (str (temp id (str "(int)" (expression index "i"))) "+="
                            (expression x "i") ";")))
              :scatter (scatter! factored? id attr #(temp id %) (expression x "i"))
              :scan
              (let [ix (if (= attr :prefix) "i" (str "(" (dec w) "-i)"))]
                (println "{double carry=0.0;")
                (loop! w (str "carry+=" (expression x ix) ";" (temp id ix) "=carry;"))
                (println "}"))
              (loop! w (str (temp id "i") "=" (rhs id "i") ";"))))
          (println "if(step==steps-1){")
          (doseq [[id offset] (map vector outs (reductions + 0 (map widths outs)))]
            (loop! (widths id) (str "out[(" offset "+i)*n+lane]=" (expression id "i") ";")))
          (println "}else{")
          (doseq [[id src] (sort feedback)]
            (loop! (widths id) (str (state id "i") "=" (expression src "i") ";")))
          (println "}}"))))))

(defn- emit-source [proposal target entry]
  ;; Recompute all storage decisions at the boundary. Never accept offsets
  ;; from a proposed schedule without checking the data dependencies.
  (let [{:keys [nodes scratch state live] :as p} (plan proposal proposal)]
    (ad/admit! (= proposal p) :stale-plan)
    (ad/admit! (and (<= (count nodes) 256) (<= (+ scratch state) 8192)
                    (<= (reduce + (map #(count (:indices (last (nodes %)))) live)) 4096)) :budget)
    (with-out-str
      (let [params (str/join (for [i (range (count (:streams p)))]
                               (str (when (= target :opencl) "__global ") "const double *a" i ",")))]
        (case target
          :opencl (println (str "#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
__kernel void " entry "(" params "__global double *out,int steps,int n){
size_t lane=get_global_id(0); if(lane>=(size_t)n)return;"
                                (when (:parallel? p)
                                  (str "n/=" (:work-items p) "; int g=lane/n; lane%=n;"))))
          :c (println (str "void joint_step(" params "double *out,int steps,int n){
" (when (:parallel? p) (str "for(int g=0;g<" (:work-items p) ";++g)"))
                           "for(int lane=0;lane<n;++lane){"))))
      (body! p)
      (println (if (= target :c) "}}" "}")))))


(defn source
  ([proposal target] (emit-source proposal target "joint_step"))
  ([proposal target entry]
   (ad/admit! (and (= target :opencl) (string? entry)
                   (re-matches #"joint_step_[0-9]+" entry)) :entry)
   (emit-source proposal target entry)))
