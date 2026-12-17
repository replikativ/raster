(ns joint-segments
  "One scheduled operation in the shared C-family emitter."
  (:require [joint :as j] [joint-region :as region]))

(defn- loop-info [[_ _ ids [_ attrs arrays captures f]] prefix]
  (let [init (:identities attrs)
        k (count init)]
    {:names (mapv #(str prefix %) (range k)) :initial init :lambda f
     :finals (subvec ids 0 k) :emissions (subvec ids k) :args (into arrays captures)}))

(defn- initialize! [{:keys [names initial]} env]
  (doseq [[v x] (map vector names initial)]
    (println (str "double " v "=" (if (symbol? x) (env x) (region/literal x)) ";"))))

(defn- transition! [{:keys [names args lambda emissions]} env store!]
  (region/step! lambda names (into names (map env args))
            (fn [j x] (store! (emissions j) x))))

(defn emit! [[_ {:keys [inputs values]} [forward backward] outs]
             {:keys [extent order block checkpoints rows]} sources dst]
  (let [a (loop-info forward "forward")
        b (loop-info backward "backward")
        env (zipmap inputs sources)
        offsets (reductions + 0 (map #(j/width (values %)) outs))
        out (fn [id value]
              (doseq [[x offset] (map vector outs offsets) :when (= id x)]
                (let [ix (if (seq (:shape (values id))) (str offset "+i") offset)]
                  (println (str (dst ix) "=" value ";")))))
        index (fn [pos] (str "int i=" (if (= order :left) pos (str (dec extent) "-(" pos ")")) ";"))
        base (* checkpoints (count (:names a)))
        tape (zipmap rows (map #(str "checkpoints[" (+ base (* block %)) "+j]") (range)))
        saved #(str "checkpoints[" (* checkpoints %) "+s-1]")
        names (:names a)]
    (println "{")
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
                      (if (symbol? init) (env init) (region/literal init)) ";")))
      (println (str "for(int j=0;j<len;++j){" (index "start+j")))
      (transition! a env (fn [id x] (when (tape id) (println (str (tape id) "=" x ";")))))
      (println (str "}for(int j=len-1;j>=0;--j){" (index "start+j")))
      (transition! b sources out)
      (println "}}")
      (doseq [[id x] (merge finals (zipmap (:finals b) (:names b)))] (out id x))
      (println "}"))))
