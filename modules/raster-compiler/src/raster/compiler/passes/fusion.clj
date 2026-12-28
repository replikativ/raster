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
  does not move above a group that reads the input's old contents. Only
  equations over one axis that read at their place (`ir/line`) are composed."
  [body destinations]
  (reduce-kv
   (fn [{:keys [owners orders] :as plan} i [_ id results [_ attrs reads] :as eq]]
     (let [latest #(reduce max -1 (keep owners %))
           source (latest (mapcat ir/read-values (remove ir/rank-zero? reads)))
           [_ _ _ [producer] :as from] (get body source)
           order (get orders source)
           written (set (keep destinations results))
           overtaken? (fn [j] (let [[_ _ ids :as eq] (body j)]
                                (and (< source (owners (first ids))) (some written (ir/operands eq)))))
           reason (cond
                    (or (nil? from) (not (#{'map 'scan} producer)) (= :none (ir/line from))) :no-producer
                    (= :none (ir/line eq)) :consumer
                    (not (and (ir/line eq) (ir/line from))) :index-map
                    (not (ir/same-dimension? (ir/line eq) (ir/line from))) :extent
                    (and order (:order attrs) (not= (:order attrs) order)) :direction
                    (some #(>= (get owners % -1) source) (:identities attrs)) :initial-state
                    (>= (latest (map first (filter ir/rank-zero? reads))) source) :capture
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
  (reduce (fn [visible [_ _ results :as eq]]
            (let [anchor (owners (first results))]
              (into visible (remove #(= anchor (owners %))) (ir/operands eq))))
          (into (set outputs) (keys destinations)) body))

(defn- compose
  "Rebuild one lexical scope by interpreting the old regions over SSA
  names. All transition results read the incoming tuple. Row uses refer
  to the producer's computed expression, never to its next iteration.
  The kind follows from the result: no carries, a map; carries and no
  visible row, a reduce; otherwise a scan. Nil when nothing of the group is visible."
  [values members visible order]
  (let [[_ id] (first members)
        internal (set (mapcat #(nth % 2) members))
        reads-of (fn [[_ _ _ [_ _ reads]]] (map ir/at-i reads))
        reads (vec (distinct (remove #(and (vector? %) (internal (first %))) (mapcat reads-of members))))
        fresh (let [n (volatile! -1)] (fn [] (symbol (str "s" (vswap! n inc)))))
        params (mapv (fn [_] (fresh)) reads)
        locals (volatile! [])
        bind (fn [dtype op & args]
               (let [x (fresh)]
                 (vswap! locals conj (list 'let-value x dtype (apply list op args)))
                 x))
        algebra {:select (fn [flag yes no dtype] (bind dtype 'select flag yes no))
                 :compare (fn [op args _] (apply list op args))
                 :convert (fn [attrs x] (bind (:to attrs) 'convert attrs x))
                 :apply (fn [op args dtype] (apply bind dtype op args))}
        step (fn [state [_ _ ids [_ attrs _ lambda] :as member]]
               (let [init (:identities attrs)
                     k (count init)
                     carries (mapv (fn [_] (fresh)) init)
                     args (into carries (map (:env state)) (reads-of member))
                     row (ir/region lambda (ir/parameter-dtypes values member) args algebra)]
                 (-> state
                     (update :env into (map (fn [x v] [[x '[i]] v]) ids row))
                     (update :initial into init)
                     (update :dtypes into (:dtypes attrs))
                     (update :accs into carries)
                     (update :final into (take k ids))
                     (update :rows into (filter visible) (drop k ids)))))
        {:keys [env initial dtypes accs final rows]}
        (reduce step {:env (zipmap reads params) :initial [] :dtypes [] :accs [] :final [] :rows []} members)
        ids (into final rows)
        kind (cond (empty? accs) 'map (empty? rows) 'reduce :else 'scan)
        extent (ir/line (first members))
        attrs (if (seq accs) (ir/line-attrs extent {:order order :identities initial :dtypes dtypes}) (ir/line-attrs extent))
        lambda (list 'lambda (into accs params) (list 'region @locals (mapv #(env [% '[i]]) ids)))]
    (when (seq ids)
      (list '= id ids (list kind attrs reads lambda)))))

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
                         (and (= 'scan kind) (ir/line (body i)) (not-any? visible rows)))))
        writes (fn [ids] (into #{} (keep #(some->> (destinations %) (vector :write))) ids))
        fused (keep (fn [[i group]]
                      (if (rewrite? i group)
                        (when-let [eq (compose (:values facts) (mapv body group) visible (orders i))]
                          [eq {:effects (writes (nth eq 2)) :aliases {}}])
                        [(body i) (get-in facts [:equations (second (body i))])]))
                    groups)
        retained (into (set (:inputs facts)) (mapcat #(nth (first %) 2)) fused)
        removed (vec (remove retained (mapcat #(nth % 2) body)))
        next-facts (assoc facts
                          :equations (into {} (map (fn [[eq f]] [(second eq) f])) fused)
                          :values (select-keys (:values facts) retained))]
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
  `:extent`, `:index-map` for one that is no `ir/line`, `:direction`, `:initial-state`, `:capture`, `:destination`
  when a group between reads the old contents of an input the consumer
  writes) and the values no
  longer materialized."
  [program]
  (pass/run pipeline {:program program} {} nil))

(defn fuse [program] (:program (inspect program)))
