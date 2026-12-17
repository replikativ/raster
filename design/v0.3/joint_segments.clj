(ns joint-segments
  "Experimental direct-output schedule for a pair of opposite scans."
  (:require [raster.compiler.passes.checkpoint :as cp]
            [checked-ad :as ad] [joint :as j] [joint-plan :as jp]))

(defn plan [program budget]
  (let [s (cp/plan program budget)
        [_ {:keys [values inputs]} _ outs] program
        widths (update-vals values j/width)
        total #(reduce +' (map widths %))
        size (total inputs)]
    (when-not (= :segmented (:kind s))
      (throw (ex-info "Checkpoint schedule unavailable" (assoc s :declined (:reason s)))))
    (ad/admit! (and (seq inputs) (every? pos-int? (vals widths))
                    (<= (max size (total outs) (:extent s)) Integer/MAX_VALUE)
                    (<= (:array-bytes s) 65536)) :budget)
    (assoc s :program program :budget budget :inputs inputs :outs outs :widths widths
           :streams [(mapv #(vector % (widths %)) inputs)] :work-items 1
           :sizes [size] :in-size size :out-size (total outs))))

(defn- loop-info [[_ _ ids [_ attrs arrays captures f]] prefix]
  (let [init (:identities attrs)
        k (count init)]
    {:names (mapv #(str prefix %) (range k)) :initial init :lambda f
     :finals (subvec ids 0 k) :emissions (subvec ids k) :args (into arrays captures)}))

(defn- initialize! [{:keys [names initial]} env]
  (doseq [[v x] (map vector names initial)]
    (println (str "double " v "=" (if (symbol? x) (env x) (jp/literal x)) ";"))))

(defn- transition! [{:keys [names args lambda emissions]} env store!]
  (jp/step! lambda names (into names (map env args))
            (fn [j x] (store! (emissions j) x))))

(defn- body! [{:keys [program inputs widths outs extent order block checkpoints rows]}]
  (let [[forward backward] (nth program 2)
        a (loop-info forward "f")
        b (loop-info backward "b")
        offsets #(reductions + 0 (map widths %))
        ref (fn [array id offset]
              (str array "[(" offset (when (seq (get-in (second program) [:values id :shape])) "+i") ")*n+lane]"))
        env (zipmap inputs (map #(ref "a0" %1 %2) inputs (offsets inputs)))
        out (fn [id value]
              (doseq [[x offset] (map vector outs (offsets outs)) :when (= id x)]
                (println (str (ref "out" x offset) "=" value ";"))))
        index (fn [pos] (str "int i=" (if (= order :left) pos (str (dec extent) "-(" pos ")")) ";"))
        tape (zipmap rows (map #(str "tape[" (* block %) "+j]") (range)))
        saved #(str "saved[" (* checkpoints %) "+s-1]")
        names (:names a)]
    (when (pos? checkpoints)
      (println (str "double saved[" (* checkpoints (count names)) "];")))
    (println (str "double tape[" (* block (count rows)) "];"))
    (initialize! a env)
    (println (str "for(int t=0;t<" extent ";++t){" (index "t")))
    (when (pos? checkpoints)
      (println (str "if(t && t%" block "==0){int s=t/" block ";"))
      (doseq [[j name] (map-indexed vector names)] (println (str (saved j) "=" name ";")))
      (println "}"))
    (transition! a env out)
    (println "}")
    (let [finals (zipmap (:finals a) (map #(str "end" %) (range)))
          sources (merge env finals tape)]
      (doseq [[id name] (map vector (:finals a) names)]
        (println (str "double " (finals id) "=" name ";")))
      (initialize! b sources)
      (println (str "for(int s=" checkpoints ";s>=0;--s){int start=s*" block
                    ", len=" extent "-start; if(len>" block ")len=" block ";"))
      (doseq [[j v init] (map vector (range) names (:initial a))]
        (println (str v "=" (when (pos? checkpoints) (str "s?" (saved j) ":"))
                      (if (symbol? init) (env init) (jp/literal init)) ";")))
      (println (str "for(int j=0;j<len;++j){" (index "start+j")))
      (transition! a env (fn [id x] (when (tape id) (println (str (tape id) "=" x ";")))))
      (println (str "}for(int j=len-1;j>=0;--j){" (index "start+j")))
      (transition! b sources out)
      (println "}}")
      (doseq [[id x] (merge finals (zipmap (:finals b) (:names b)))] (out id x))
      (doseq [id inputs :when (some #{id} outs)]
        (println (str "for(int i=0;i<" (widths id) ";++i){"))
        (out id (env id))
        (println "}")))))

(defn source [{:keys [program budget] :as proposal} target name]
  (ad/admit! (= proposal (plan program budget)) :stale-plan)
  (ad/admit! (re-matches #"joint_step(_[0-9]+)?" name) :entry)
  (with-out-str
    (case target
      :opencl (println (str "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n"
                            "__kernel void " name "(__global const double *a0,__global double *out,int steps,int n){"
                            "size_t lane=get_global_id(0); if(lane>=(size_t)n)return;{"))
      :c (println "void joint_step(const double *a0,double *out,int steps,int n){for(int lane=0;lane<n;++lane){"))
    (body! proposal)
    (println "}}")))
