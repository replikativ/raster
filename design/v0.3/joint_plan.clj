(ns joint-plan
  "Schedule pure array equations. The same plan feeds host C and OpenCL."
  (:require [joint-region :refer [literal choose step!]] [joint-segments :as segments]
            [clojure.string :as str] [joint-storage :as storage] [joint :as j] [joint-passes :as passes] [checked-ad :as ad]))

(def verify-storage! passes/verify-storage!)

(defn plan
  ([g] (plan g {}))
  ([g opts] (passes/run g opts nil)))

(defn bind-inputs [p input-ids encodings]
  (passes/rebind p (storage/input-layout p input-ids encodings)))

(defn delayed-layout
  "Project forward allocations onto backward ports. A live plane keeps its
  whole root resident, including holes. Leases count only referenced planes."
  [forward backward input-ids output-ids dependencies]
  (ad/admit! (and (= (:dtype forward) (:dtype backward))
                  (= (count input-ids) (count (:inputs forward)))
                  (= (count output-ids) (count (:outs forward)))
                  (< (count dependencies) (count (:inputs backward)))) :physical-layout)
  (let [refs (zipmap dependencies (:inputs backward))
        dtype (:dtype forward)
        widths (:widths forward)
        names (zipmap (:inputs forward) input-ids)
        inputs (mapv (fn [k encoding stream]
                       [(if (zero? k) :input [:input k]) encoding
                        (mapv (fn [[slot w]] [(refs (names slot)) w]) stream)])
                     (range) (:stream-encodings forward) (:streams forward))
        results (first (reduce (fn [[out remaining] [id slot]]
                                 [(conj out [(remaining id) (widths slot)]) (dissoc remaining id)])
                               [[] (reduce dissoc refs input-ids)]
                               (map vector output-ids (:outs forward))))
        seeds (mapv #(vector % ((:widths backward) %))
                    (subvec (:inputs backward) (count dependencies)))
        bound (filterv #(some first (last %))
                       (conj inputs [:saved :plain results] [:seed :plain seeds]))
        borrowed (into {} (keep-indexed
                            (fn [i [root]]
                              (let [k (cond (= root :input) 0 (vector? root) (second root))]
                                (when ((:shared-streams forward) k) [k i]))) bound))
        transposes (into {} (for [[k tile] (:transposes forward) :when (borrowed k)]
                              [(borrowed k) tile]))
        b (passes/rebind backward {:streams (mapv last bound) :shared-streams (set (vals borrowed))
                                   :transposes transposes
                                   :stream-encodings (mapv second bound)})
        leases (for [[_ encoding stream] (pop bound) [slot w] stream :when slot]
                 (storage/stream-bytes (storage/planes dtype encoding w)))]
    {:forward forward :backward b :roots (mapv first bound)
     :resident-bytes (reduce +' (pop (:stream-bytes b)))
     :leased-bytes (reduce +' 0 leases)}))

(defn delayed [{:keys [primal residuals] :as bundle}]
  (let [[_ backward] (j/split bundle)
        {:keys [inputs outs]} primal
        saved (vec (remove (set (concat inputs outs)) residuals))
        forward (plan (assoc primal :outs (into outs saved)))]
    (assoc (delayed-layout forward (plan backward) inputs (:outs forward) residuals)
           :borrowed (filterv (set inputs) residuals) :saved saved)))

(defn- loop! [n body]
  (println (str "for(int i=0;i<" n ";++i){ " body " }")))

(defn- address [id {:keys [stride groups indices]} ix domain]
  ;; At the original projection coordinate i=(q*G+g)*S+k, k in [0,S).
  ;; Only pointwise edges preserve that fact. A new index drops it.
  (cond
    indices (str "idx" id "[" ix "]")
    (and (= stride 1) (= groups (:stride domain))) "((int)k)"
    (and (= stride (:stride domain)) (= groups (:groups domain))) "g"
    :else (str "((" ix "/" stride ")%" groups ")")))

(defn- scatter! [ctype factored? id {:keys [length stride groups] :as attr} dst value]
  ;; If the domain is a whole number of periods, enumerate it in exactly
  ;; the original order. The middle counter is the projected index.
  (let [period (when stride (* stride groups))]
    (loop! groups (str (dst "i") "=0;"))
    (if (and factored? period (zero? (mod length period)))
      (println (str "for(int q=0;q<" (quot length period) ";++q)"
                    "for(int g=0;g<" groups ";++g){"
                    ctype " acc=" (dst "g") ";"
                    "for(int k=0;k<" stride ";++k){"
                    "int i=(q*" groups "+g)*" stride "+k;"
                    "acc+=" value ";}"
                    (dst "g") "=acc;}"))
      (loop! length (str (dst (address id attr "i" nil)) "+=" value ";")))))

(defn- fold! [ctype [_ {:keys [inputs]} [equation]] sources dst emit-locals!]
  (let [[_ _ _ [_ {:keys [extent identities order]} arrays captures lambda]] equation
        ids (range (count identities))
        names (mapv #(str "carry" %) ids)
        env (zipmap inputs sources)
        operands (into names (map env (into arrays captures)))]
    (println "{")
    (doseq [i ids]
      (let [x (identities i)]
        (println (str ctype " " (names i) "=" (if (symbol? x) (env x) (literal x)) ";"))))
    (println (if (= order :right)
               (str "for(int i=" (dec extent) ";i>=0;--i){")
               (str "for(int i=0;i<" extent ";++i){")))
    (emit-locals!)
    (step! ctype lambda names operands
           (fn [row value]
             (println (str (dst (str (+ (count ids) (* row extent)) "+i")) "=" value ";"))))
    (println "}")
    (doseq [i ids] (println (str (dst i) "=" (names i) ";")))
    (println "}")))

(defn- emit-tree!
  "One workgroup per rectangle of projection groups and batch lanes.
  Mask only the edges. Every thread must reach every tree barrier."
  [{:keys [width lanes] :as tree} {:keys [stride length groups]} value]
  (let [{:keys [rows cols blocks]} (passes/tree-geometry tree groups)
        cells (* rows cols)
        guard (when (or (pos? (rem groups rows)) (pos? (rem lanes cols)))
                (str "if(g<" groups " && lane<" lanes ") "))]
    (println (str "int j=get_local_id(0), id=get_group_id(0);
int g0=id/" blocks "*" rows ", l0=id%" blocks "*" cols ";
float acc[" cells "]={0};
__local float partial[" cells "][" width "];
for(int q=0;q<" (quot length (* groups stride)) ";++q){
#pragma unroll 4
for(size_t k=j;k<" stride ";k+=" width "){
  #pragma unroll
  for(int a=0;a<" rows ";++a){
    int g=g0+a;
    #pragma unroll
    for(int b=0;b<" cols ";++b){
      int lane=l0+b;
      " guard "{
        int i=(q*" groups "+g)*" stride "+k;
        acc[a*" cols "+b]+=" value ";
      }
    }
  }
}}
for(int b=0;b<" cells ";++b) partial[b][j]=acc[b];
for(int w=" (quot width 2) ";w>0;w/=2){
  barrier(CLK_LOCAL_MEM_FENCE);
  if(j<w) for(int b=0;b<" cells ";++b) partial[b][j]+=partial[b][j+w];
}
if(j==0) for(int b=0;b<" cells ";++b){
  int g=g0+b/" cols ", lane=l0+b%" cols ";
  " guard "out[g*" lanes "+lane]=partial[b][0];
}"))))

(defn- body! [target {:keys [nodes locations widths outs feedback factored? parallel? live fused owners slots buffers intervals segments direct checkpoint-bytes dtype] :as p}]
  (let [ctype (name dtype)
        at locations
        locals (group-by owners (sort (keys owners)))
        local #(str "element" %)
        state #(str "s" %1 "[" %2 "]")
        temp #(str "b" (slots %1) "[" %2 "]")
        input (fn [id ix]
                (let [[k offset] (at id)]
                  (storage/load-expr target p k offset ix)))]
    (letfn [(expression
              ([id ix] (expression id ix nil))
              ([id ix domain]
                (cond
                  (contains? feedback id) (state id ix)
                  (contains? at id) (input id ix)
                  (owners id) (local id)
                  (fused id) (rhs id ix domain)
                  :else (temp id ix))))
            (segment! [id dst]
              (let [[_ args sub] (nodes id)
                    scalar (set (j/scalar-ports sub))
                    sources (mapv #(expression %2 (if (scalar %1) "0" "i")) (range) args)]
                (segments/emit! sub (segments id) sources dst)))
            (rhs
              ([id ix] (rhs id ix nil))
              ([id ix domain]
                (let [[op [x y z] attr] (nodes id)]
                  (case op
                    (:add :multiply) (str "(" (expression x ix domain) (if (= op :add) "+" "*")
                                          (expression y ix domain) ")")
                    :select (choose (expression x ix domain) (expression y ix domain) (expression z ix domain))
                    :constant (literal (:value attr))
                    :shift (let [left? (= attr :left)
                                 edge (if left? 0 (dec (widths x)))
                                 prev (str "((" ix ")" (if left? "-1" "+1") ")")]
                             (str "((" ix ")==" edge "?" (expression y "0") ":" (expression x prev) ")"))
                    :slice (expression x (str "(" (:offset attr) "+" ix ")"))
                    :indexed-gather (expression x (str "((int)" (expression y ix) ")"))
                    :gather (expression x (address id attr ix domain))))))]
      ;; Raw kernel callers can bypass host packing. Guard conversion
      ;; and indirect memory access before any output or feedback writes.
      (doseq [[id limit] (sort (j/index-limits nodes))]
        (loop! (widths id) (str "double ix=" (input id "i") ";"
                                "if(!(ix>=0.0 && ix<" limit " && ix==(int)ix))return;")))
      (doseq [id (sort live) :let [idx (:indices (last (nodes id)))] :when idx]
        (println (str "const int idx" id "[]={" (str/join "," idx) "};")))
      (if parallel?
        (let [[_ [src] {:keys [length stride groups] :as domain}] (nodes (first outs))]
          (if-let [tree (:reduction p)]
            (emit-tree! tree domain (expression src "i" domain))
            (println (str ctype " acc=0;"
                        "for(int q=0;q<" (quot length (* groups stride)) ";++q)"
                        "for(int k=0;k<" stride ";++k){"
                        "int i=(q*" groups "+g)*" stride "+k;"
                        "acc+=" (expression src "i" domain) ";}"
                        "out[g*n+lane]=acc;"))))
        (do
          (when (pos? checkpoint-bytes)
            (println (str ctype " checkpoints[" (quot checkpoint-bytes (j/element-bytes p)) "];")))
          (doseq [[k [_ size]] (map-indexed vector buffers)]
            (println (str ctype " b" k "[" size "];")))
          (doseq [id (sort (keys feedback))]
            (println (str ctype " s" id "[" (widths id) "];"))
            (loop! (widths id) (str (state id "i") "=" (input id "i") ";")))
          (println "for(int step=0;step<steps;++step){")
          (doseq [[id _ w] intervals :let [[op [x] attr] (nodes id)]]
            (case op
              :segment (segment! id #(temp id %))
              :fold (let [scalar (set (j/scalar-ports attr))
                          args (second (nodes id))
                          sources (mapv #(expression %2 (if (scalar %1) "0" "i")) (range) args)]
                      (fold! ctype attr sources #(temp id %)
                           (fn []
                             (doseq [v (locals id)]
                               (println (str ctype " " (local v) "=" (rhs v "i") ";"))))))
              :indexed-add
              (let [index (second (second (nodes id)))]
                (loop! w (str (temp id "i") "=0.0;"))
                (loop! (widths index)
                       (str (temp id (str "(int)" (expression index "i"))) "+="
                            (expression x "i") ";")))
              :scatter (scatter! ctype factored? id attr #(temp id %) (expression x "i"))
              :scan
              (let [ix (if (= attr :prefix) "i" (str "(" (dec w) "-i)"))]
                (println "{double carry=0.0;")
                (loop! w (str "carry+=" (expression x ix) ";" (temp id ix) "=carry;"))
                (println "}"))
              (loop! w (str (temp id "i") "=" (rhs id "i") ";"))))
          (println "if(step==steps-1){")
          (if direct
            (segment! direct #(str "out[(" % ")*n+lane]"))
            (doseq [[id offset] (map vector outs (reductions + 0 (map widths outs)))]
              (loop! (widths id) (str "out[(" offset "+i)*n+lane]=" (expression id "i") ";"))))
          (println "}else{")
          (doseq [[id src] (sort feedback)]
            (loop! (widths id) (str (state id "i") "=" (expression src "i") ";")))
          (println "}}"))))))

(defn- emit-source [proposal target entry]
  ;; Recompute all storage decisions at the boundary. Never accept offsets
  ;; from a proposed schedule without checking the data dependencies.
  (let [p (plan proposal proposal)
        ctype (name (:dtype p))]
    (ad/admit! (= proposal p) :stale-plan)
    (ad/admit! (or (nil? (:reduction p)) (= target :opencl)) :reduction-target)
    (passes/admit-source! p)
    (with-out-str
      (storage/emit-decoders! target (:stream-encodings p))
      (let [params (str/join (map-indexed #(storage/parameters %1 %2 target) (:stream-planes p)))]
        (case target
          :opencl (println (str (when (= :double (:dtype p)) "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n")
                                "#pragma OPENCL FP_CONTRACT OFF\n"
                                (when-let [w (get-in p [:reduction :width])]
                                  (str "__attribute__((reqd_work_group_size(" w ",1,1)))\n"))
                                "__kernel void " entry "(" params "__global " ctype " *out,int steps,int n){\n"
                                (if-let [{:keys [width lanes]} (:reduction p)]
                                  (str "if(n!=" (* width (:work-items p)) " || get_group_id(0)>="
                                       (:work-items p) ")return; n=" lanes ";")
                                  (str "size_t lane=get_global_id(0); if(lane>=(size_t)n)return;"
                                       (when (:parallel? p)
                                         (str "n/=" (:work-items p) "; int g=lane/n; lane%=n;"))))))
          :c (println (str "void joint_step(" params ctype " *out,int steps,int n){
" (when (:parallel? p) (str "for(int g=0;g<" (:work-items p) ";++g)"))
                           "for(int lane=0;lane<n;++lane){"))))
      (body! target p)
      (println (if (= target :c) "}}" "}")))))


(defn source
  ([proposal target] (emit-source proposal target "joint_step"))
  ([proposal target entry]
   (ad/admit! (and (= target :opencl) (string? entry)
                   (re-matches #"joint_step_[0-9]+" entry)) :entry)
   (emit-source proposal target entry)))
