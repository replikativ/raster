(ns raster.compiler.passes.scan-fusion
  "Compose consumers of ordered scan rows. Only the checked, pure V2
  language enters. No assumption of associativity or of unique storage."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.pass :as pass]))

(defn- placement
  "Place each group at its first scan. A consumer may join the latest
  producer of its array arguments. Initial carries must be available
  before the loop starts, including when the domain is empty."
  [body]
  (reduce-kv
   (fn [{:keys [owners] :as plan} i [_ id results [kind attrs arrays captures]]]
     (let [source (reduce max -1 (keep owners arrays))
           [_ _ _ [producer domain]] (get body source)
           reason (cond
                    (not= producer 'scan) :no-scan
                    (not (#{'map 'scan 'reduce} kind)) :consumer
                    (not (ir/same-dimension? (:extent attrs) (:extent domain))) :extent
                    (and (:order attrs) (not= (:order attrs) (:order domain))) :direction
                    (some #(>= (get owners % -1) source) (:identities attrs)) :initial-state
                    (some #(>= (get owners % -1) source) captures) :capture
                    :else :compose)
           anchor (if (= :compose reason) source i)]
       (-> plan
           (assoc :owners (into owners (map #(vector % anchor) results)))
           (update-in [:groups anchor] (fnil conj []) i)
           (update :decisions conj {:id id :anchor (second (body anchor)) :reason reason}))))
   {:owners {} :groups (sorted-map) :decisions []} body))

(defn- boundary [body outputs owners]
  (reduce (fn [visible [_ _ results [_ _ arrays]]]
            (let [anchor (owners (first results))]
              (into visible (remove #(= anchor (owners %))) arrays)))
          (set outputs) body))

(defn- compose
  "Rebuild one lexical scope by interpreting the old regions over SSA
  names. All transition results read the incoming tuple. Row uses refer
  to the producer's computed expression, never to its next iteration."
  [values members visible]
  (let [[_ id _ [_ domain]] (first members)
        results (mapcat #(nth % 2) members)
        internal (set results)
        arrays (vec (distinct (remove internal (mapcat #(nth (last %) 2) members))))
        captures (vec (distinct (mapcat #(nth (last %) 3) members)))
        ports (into arrays captures)
        fresh (let [n (volatile! -1)] (fn [] (symbol (str "s" (vswap! n inc)))))
        params (mapv (fn [_] (fresh)) ports)
        locals (volatile! [])
        bind (fn [dtype op & args]
               (let [x (fresh)]
                 (vswap! locals conj (list 'let-value x dtype (apply list op args)))
                 x))
        algebra {:select (fn [flag yes no dtype] (bind dtype 'select flag yes no))
                 :convert (fn [attrs x] (bind (:to attrs) 'convert attrs x))
                 :apply (fn [op args dtype] (apply bind dtype op args))}
        step (fn [state [_ _ ids [_ attrs inputs scalars lambda] :as member]]
               (let [init (:identities attrs)
                     k (count init)
                     carries (mapv (fn [_] (fresh)) init)
                     args (into carries (map (:env state)) (into inputs scalars))
                     row (ir/region lambda (ir/parameter-dtypes values member) args algebra)]
                 (-> state
                     (update :env into (zipmap ids row))
                     (update :initial into init)
                     (update :dtypes into (:dtypes attrs))
                     (update :accs into carries)
                     (update :final into (take k ids))
                     (update :rows into (filter visible) (drop k ids)))))
        {:keys [env initial dtypes accs final rows]}
        (reduce step {:env (zipmap ports params) :initial [] :dtypes [] :accs [] :final [] :rows []} members)
        ids (into final rows)
        attrs {:index 'i :extent (:extent domain) :order (:order domain)
               :accumulators accs :identities initial :dtypes dtypes}
        lambda (list 'lambda (into accs params) (list 'region @locals (mapv env ids)))]
    (list '= id ids (list 'scan attrs arrays captures lambda))))

(defn- rewrite [[tag facts body outputs :as program] {:keys [owners groups decisions]}]
  (let [visible (boundary body outputs owners)
        ;; Even a singleton scan can lose private emissions when a
        ;; delayed schedule moves its history into the pullback. Keep
        ;; partially visible tuples intact for shifted carry views.
        rewrite? (fn [i group]
                   (let [[_ _ ids [kind attrs]] (body i)
                         rows (drop (count (:identities attrs)) ids)]
                     (or (next group)
                         (and (= 'scan kind) (seq rows) (not-any? visible rows)))))
        fused (mapv (fn [[i group]]
                      (if (rewrite? i group) (compose (:values facts) (mapv body group) visible) (body i)))
                    groups)
        retained (into (set (:inputs facts)) (mapcat #(nth % 2)) fused)
        removed (vec (remove retained (mapcat #(nth % 2) body)))
        equations (into {} (for [[i group] groups
                                 :let [id (second (body i))]]
                             [id (if (rewrite? i group) {:effects #{} :aliases {}}
                                     (get-in facts [:equations id]))]))
        next-facts (assoc facts :equations equations :values (select-keys (:values facts) retained))]
    {:program (if (and (empty? removed) (= (count body) (count fused))) program
                  (ir/validate! (list tag next-facts fused outputs)))
     :decisions decisions :removed removed}))

(def ^:private pipeline
  (pass/pipeline
   :ordered [:program]
   [{:pass :place :from :ordered :to :placed :reads [:program] :options [] :provides [:placement]
     :run (fn [{:keys [program]} _] {:placement (placement (nth (ir/validate! program) 2))})}
    {:pass :compose :from :placed :to :ordered :reads [:program :placement] :options []
     :replaces [:program] :provides [:program :decisions :removed]
     :run (fn [{:keys [program placement]} _] (rewrite program placement))}]))

(defn inspect [program] (pass/run pipeline {:program program} {} nil))
(defn fuse [program] (:program (inspect program)))
