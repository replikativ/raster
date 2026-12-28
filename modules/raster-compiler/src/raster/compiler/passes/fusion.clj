(ns raster.compiler.passes.fusion
  "Compose consumers into the map or scan that produces their arrays, so
  that a value read only inside one loop is never an array. Only the
  checked V2 language enters; its one effect, a row placed in an input,
  stays a visible row of the fused equation. Every element is computed by the same
  operations in the same order and each fold visits elements in its own
  order: no associativity is assumed, no unique storage."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.pass :as pass]))

(defn- placement
  "Place each group at its first equation. A consumer may join the group
  of the latest producer of its array arguments when that group starts
  with a map or a scan. A group of maps has no order until an ordered
  member joins. Initial carries must be available before the loop starts,
  including when the domain is empty. A consumer that writes an input
  does not move above a group that reads the input's old contents."
  [body destinations]
  (reduce-kv
   (fn [{:keys [owners orders] :as plan} i [_ id results [kind attrs arrays captures]]]
     (let [source (reduce max -1 (keep owners arrays))
           [_ _ _ [producer domain]] (get body source)
           order (get orders source)
           written (set (keep destinations results))
           overtaken? (fn [j] (let [[_ _ ids :as eq] (body j)]
                                (and (< source (owners (first ids))) (some written (ir/operands eq)))))
           reason (cond
                    (not (#{'map 'scan} producer)) :no-producer
                    (not (#{'map 'scan 'reduce} kind)) :consumer
                    (not (ir/same-dimension? (:extent attrs) (:extent domain))) :extent
                    (and order (:order attrs) (not= (:order attrs) order)) :direction
                    (some #(>= (get owners % -1) source) (:identities attrs)) :initial-state
                    (some #(>= (get owners % -1) source) captures) :capture
                    (some overtaken? (range (inc source) i)) :destination
                    :else :compose)
           anchor (if (= :compose reason) source i)]
       (-> plan
           (assoc :owners (into owners (map #(vector % anchor) results)))
           (assoc-in [:orders anchor] (or (get orders anchor) (:order attrs)))
           (update-in [:groups anchor] (fnil conj []) i)
           (update :decisions conj {:id id :anchor (second (body anchor)) :reason reason}))))
   {:owners {} :orders {} :groups (sorted-map) :decisions []} body))

(defn- boundary
  "Outputs, placed rows and values read outside their group stay arrays."
  [body outputs owners destinations]
  (reduce (fn [visible [_ _ results [_ _ arrays]]]
            (let [anchor (owners (first results))]
              (into visible (remove #(= anchor (owners %))) arrays)))
          (into (set outputs) (keys destinations)) body))

(defn- compose
  "Rebuild one lexical scope by interpreting the old regions over SSA
  names. All transition results read the incoming tuple. Row uses refer
  to the producer's computed expression, never to its next iteration.
  The kind follows from the result: no carries, a map; carries and no
  visible row, a reduce (only a left one, as the validator admits);
  otherwise a scan. Nil when nothing of the group is visible."
  [values members visible order]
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
                 :compare (fn [op args _] (apply list op args))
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
        kind (cond (empty? accs) 'map (and (empty? rows) (= :left order)) 'reduce :else 'scan)
        attrs (cond-> {:index 'i :extent (:extent domain)}
                (seq accs) (assoc :order order :accumulators accs :identities initial :dtypes dtypes))
        lambda (list 'lambda (into accs params) (list 'region @locals (mapv env ids)))]
    (when (seq ids)
      (list '= id ids (list kind attrs arrays captures lambda)))))

(defn- rewrite [[tag facts body outputs :as program] {:keys [owners orders groups decisions]}]
  (let [destinations (get facts :destinations {})
        visible (boundary body outputs owners destinations)
        ;; Even a singleton scan can lose private emissions when a
        ;; delayed schedule moves its history into the pullback. Keep
        ;; partially visible tuples intact for shifted carry views.
        rewrite? (fn [i group]
                   (let [[_ _ ids [kind attrs]] (body i)
                         rows (drop (count (:identities attrs)) ids)]
                     (or (next group)
                         (and (= 'scan kind) (seq rows) (not-any? visible rows)))))
        writes (fn [ids] (into #{} (keep #(some->> (destinations %) (vector :write))) ids))
        fused (keep (fn [[i group]]
                      (if (rewrite? i group)
                        (when-let [eq (compose (:values facts) (mapv body group) visible (orders i))]
                          [eq {:effects (writes (nth eq 2)) :aliases {}}])
                        [(body i) (get-in facts [:equations (second (body i))])]))
                    groups)
        retained (into (set (:inputs facts)) (mapcat #(nth (first %) 2)) fused)
        positions (select-keys (ir/index-values (:values facts)) (mapcat (comp ir/operands first) fused))
        removed (vec (remove retained (mapcat #(nth % 2) body)))
        next-facts (assoc facts
                          :equations (into {} (map (fn [[eq f]] [(second eq) f])) fused)
                          :values (into positions (select-keys (:values facts) retained)))]
    {:program (if (and (empty? removed) (= (count body) (count fused))) program
                  (ir/validate! (list tag next-facts (mapv first fused) outputs)))
     :decisions decisions :removed removed}))

(def ^:private pipeline
  (pass/pipeline
   :ordered [:program]
   [{:pass :place :from :ordered :to :placed :reads [:program] :options [] :provides [:placement]
     :run (fn [{:keys [program]} _] {:placement (let [[_ facts body] (ir/validate! program)]
                                     (placement body (get facts :destinations {})))})}
    {:pass :compose :from :placed :to :ordered :reads [:program :placement] :options []
     :replaces [:program] :provides [:program :decisions :removed]
     :run (fn [{:keys [program placement]} _] (rewrite program placement))}]))

(defn inspect
  "The fused program, a decision {:id :anchor :reason} per equation
  (`:compose`, or why it starts its own group: `:no-producer`, `:consumer`,
  `:extent`, `:direction`, `:initial-state`, `:capture`, `:destination`
  when a group between reads the old contents of an input the consumer
  writes) and the values no
  longer materialized."
  [program]
  (pass/run pipeline {:program program} {} nil))

(defn fuse [program] (:program (inspect program)))
