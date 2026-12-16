(ns joint-plan
  "Schedule pure array equations. The same plan feeds host C and OpenCL."
  (:require [clojure.string :as str] [joint :as j] [checked-ad :as ad]))

(defn- reachable [nodes outs]
  (reduce (fn [live i] (if (live i) (into live (second (nodes i))) live))
          (set outs) (reverse (range (count nodes)))))

(defn- lifetimes [{:keys [nodes widths outs inputs]} fuse?]
  (let [live (reachable nodes outs)
        results (set outs)
        uses (frequencies (mapcat #(second (nodes %)) live))
        fused (if fuse?
                (set (filter #(and (= 1 (uses %)) (not (results %))
                                   (#{:add :multiply :gather} (first (nodes %)))) live))
                #{})
        ;; A fused equation reads its leaves when its consumer executes.
        last-use (reduce (fn [ends i]
                           (if (live i)
                             (let [at (if (fused i) (ends i) i)]
                               (reduce #(update %1 %2 (fnil max 0) at) ends (second (nodes i))))
                             ends))
                         (zipmap outs (repeat (count nodes))) (reverse (range (count nodes))))
        material (remove (into fused inputs) (sort live))]
    {:live live :fused fused
     :intervals (mapv #(vector % (last-use %) (widths %)) material)}))

(defn- allocate [intervals reuse?]
  (reduce
   (fn [{:keys [slots buffers]} [i end size]]
     (let [choices (when reuse?
                     (keep-indexed (fn [k [until capacity]]
                                     (when (and (< until i) (<= size capacity)) [capacity k]))
                                   buffers))
           slot (or (second (first (sort choices))) (count buffers))
           capacity (get-in buffers [slot 1] size)]
       {:slots (assoc slots i slot) :buffers (assoc buffers slot [end capacity])}))
   {:slots {} :buffers []} intervals))

(defn verify-storage! [{:keys [slots buffers intervals]}]
  (reduce (fn [until [i end width]]
            (let [slot (slots i)]
              (ad/admit! (and (nat-int? slot) (< slot (count buffers))
                              (< (get until slot -1) i)
                              (<= width (second (buffers slot)))) :storage)
              (assoc until slot end)))
          {} intervals)
  true)

(defn- layout [{:keys [inputs widths]} streams]
  ;; [nil width] skips an unrelated plane of a borrowed allocation.
  (let [streams (or streams [(mapv #(vector % (widths %)) inputs)])
        entries (for [[k planes] (map-indexed vector streams)
                      [[id w] base] (map vector planes (reductions + 0 (map second planes)))]
                  (do (ad/admit! (and (pos-int? w) (or (nil? id) (= w (get widths id)))) :plane)
                      [id [k base]]))
        ids (keep first entries)]
    (ad/admit! (and (every? seq streams) (= (sort ids) (sort inputs))) :layout)
    {:locations (dissoc (into {} entries) nil)
     :streams streams :sizes (mapv #(reduce + (map second %)) streams)}))

(defn plan
  "Feedback maps an input ID to a materialized output ID. Every state
  update reads the completed previous step, including multi-state updates."
  ([g] (plan g {}))
  ([g {:keys [feedback fuse? reuse? streams factored?]
       :or {feedback {} fuse? true reuse? true factored? false}}]
   (let [{:keys [nodes inputs widths outs] :as graph} (j/check g)
         _ (ad/admit! (and (seq inputs) (map? feedback)
                           (every? (fn [[i o]] (and ((set inputs) i) ((set outs) o)
                                                    (not ((set inputs) o))
                                                    (= (widths i) (widths o)))) feedback)) :feedback)
         {:keys [intervals] :as life} (lifetimes graph fuse?)
         {:keys [buffers] :as allocation} (allocate intervals reuse?)
         scratch (reduce + (map second buffers))
         state (reduce + (map widths (keys feedback)))
         p (merge graph life allocation (layout graph streams)
                  {:factored? factored? :fuse? fuse? :reuse? reuse? :feedback feedback
                   :scratch scratch :state state :in-size (reduce + (map widths inputs))
                   :out-size (reduce + (map widths outs))})]
     (verify-storage! p)
     p)))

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

(defn- body! [{:keys [nodes locations widths outs feedback factored? live fused slots buffers intervals]}]
  (let [at locations
        state #(str "s" %1 "[" %2 "]")
        temp #(str "b" (slots %1) "[" %2 "]")
        input (fn [id ix] (let [[k offset] (at id)] (str "a" k "[(" offset "+" ix ")*n+lane]")))]
    (letfn [(expression [id ix]
              (cond
                (contains? feedback id) (state id ix)
                (contains? at id) (input id ix)
                (fused id) (rhs id ix)
                :else (temp id ix)))
            (rhs [id ix]
              (let [[op [x y] attr] (nodes id)]
                (case op
                  (:add :multiply) (str "(" (expression x ix) (if (= op :add) "+" "*")
                                        (expression y ix) ")")
                  :gather (expression x (address id attr ix)))))]
      (doseq [id (sort live) :let [idx (:indices (last (nodes id)))] :when idx]
        (println (str "const int idx" id "[]={" (str/join "," idx) "};")))
      (doseq [[k [_ size]] (map-indexed vector buffers)]
        (println (str "double b" k "[" size "];")))
      (doseq [id (sort (keys feedback))]
        (println (str "double s" id "[" (widths id) "];"))
        (loop! (widths id) (str (state id "i") "=" (input id "i") ";")))
      (println "for(int step=0;step<steps;++step){")
      (doseq [[id _ w] intervals :let [[op [x] attr] (nodes id)]]
        (case op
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
        (loop! (widths id) (str (state id "i") "=" (temp src "i") ";")))
      (println "}}"))))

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
size_t lane=get_global_id(0); if(lane>=(size_t)n)return;"))
          :c (println (str "void joint_step(" params "double *out,int steps,int n){
for(int lane=0;lane<n;++lane){"))))
      (body! p)
      (println (if (= target :c) "}}" "}")))))


(defn source
  ([proposal target] (emit-source proposal target "joint_step"))
  ([proposal target entry]
   (ad/admit! (and (= target :opencl) (string? entry)
                   (re-matches #"joint_step_[0-9]+" entry)) :entry)
   (emit-source proposal target entry)))
