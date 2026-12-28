(ns raster.compiler.passes.forward
  "Source-to-source JVP on closed ordered TypedSOAC. Differentiate every
  floating input. Input and output ports are primals followed by tangents. A
  position has no tangent."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.derivative :as derivative]))

(defn- lift-region [types result-dtypes lambda carry-count]
  ;; Rebind the entire lexical scope. Never derive a name from a user name.
  (let [counter (volatile! -1)
        fresh (fn [] (symbol (str "s" (vswap! counter inc))))
        locals (volatile! [])
        ;; Every local has the carrier of the binding it differentiates.
        bind (fn [dtype op & args]
               (let [name (fresh)]
                 (vswap! locals conj (list 'let-value name dtype (apply list op args)))
                 name))
        zero #(ir/literal % 0)
        ;; The tangent of a value that depends on no parameter is nil. It
        ;; becomes a zero only where a port or an arm needs a value.
        choose (fn [dtype flag da db]
                 (when (or da db) (bind dtype 'select flag (or da (zero dtype)) (or db (zero dtype)))))
        algebra {:select (fn [[flag _] [a da] [b db] dtype]
                           [(bind dtype 'select flag a b) (choose dtype flag da db)])
                 :compare (fn [op pairs _] [(apply list op (map first pairs)) nil])
                 :convert (fn [{:keys [to] :as attrs} [x dx]]
                            [(bind to 'convert attrs x) (when dx (bind to 'convert attrs dx))])
                 :constant (fn [x] [x nil])
                 :apply (fn [op pairs dtype]
                          (let [context {:bind (partial bind dtype) :literal (partial ir/literal dtype)}
                                args (mapv first pairs)
                                tangents (mapv second pairs)
                                result (apply bind dtype op args)]
                            [result (if (derivative/choice? op)
                                      (when (some some? tangents)
                                        (choose dtype (derivative/first? context op args) (tangents 0) (tangents 1)))
                                      (let [{:keys [jvp]} (derivative/rule! op)]
                                        (when (some some? tangents) (jvp context args tangents result))))]))}
        pairs (mapv (fn [dtype] (if (ir/floating dtype) [(fresh) (fresh)] [(fresh) nil])) types)
        flatten-ports (fn [xs] (into (mapv first xs) (keep second) xs))
        carries (flatten-ports (take carry-count pairs))
        parameters (into carries (flatten-ports (drop carry-count pairs)))
        values (mapv (fn [[x dx] dtype] [x (when (ir/floating dtype) (or dx (zero dtype)))])
                     (ir/region lambda types pairs algebra) result-dtypes)
        outputs (into (flatten-ports (take carry-count values))
                      (flatten-ports (drop carry-count values)))]
    (list 'lambda parameters (list 'region @locals outputs))))

(defn jvp [program]
  (let [[_ {:keys [inputs values] :as facts} body outs] (ir/validate! program)
        _ (when (:destinations facts)
            (throw (ex-info "JVP of a program with declared writes" {:declined :destination})))
        sizes (ir/sizes program)
        names (concat inputs (mapcat #(nth % 2) body))
        available (remove (-> (set (keys values)) (into names) (into sizes)) (map #(symbol (str "t" %)) (range)))
        real (ir/differentiable-inputs facts)
        tangent (zipmap (filter #(ir/floating (:dtype (values %))) names) available)
        spare (volatile! (remove (set (keys (:equations facts))) (drop (count tangent) available)))
        fresh (fn [] (let [id (first @spare)] (vswap! spare rest) id))
        both (fn [ids] (into ids (keep tangent) ids))
        tangent-read (fn [r]
                       (when (vector? r)
                         (let [[x at outside] r]
                           (when-let [t (tangent x)] (cond-> [t at] outside (conj (ir/literal (ir/literal-dtype outside) 0)))))))
        lift (fn [[_ id results [kind attrs reads lambda] :as eq]]
               (let [n (count (:identities attrs))
                     f (lift-region (ir/parameter-dtypes values eq) (mapv (comp :dtype values) results) lambda n)
                     zero #(if (symbol? %) (tangent %) (ir/literal (ir/literal-dtype %) 0))
                     moving (filter ir/floating (:dtypes attrs))
                     attributes (cond-> attrs
                                  (pos? n) (update :identities into (keep (fn [[d x]] (when (ir/floating d) (zero x)))) (map vector (:dtypes attrs) (:identities attrs)))
                                  (pos? n) (update :dtypes into moving))
                     reads (into reads (keep tangent-read) reads)]
                 (if (= 'scatter-add kind)
                   ;; It is linear in what it adds. One equation has one result.
                   (let [[_ params [_ locals [_ dv]]] f
                         used (set (filter symbol? (tree-seq sequential? seq [locals dv])))
                         ports (filter (comp used first) (map vector params reads))]
                     [eq (list '= (fresh) (mapv tangent results)
                               (list kind attrs (mapv second ports) (list 'lambda (mapv first ports) (list 'region locals [dv]))))])
                   [(list '= id (into (both (subvec results 0 n)) (both (subvec results n))) (list kind attributes reads f))])))
        equations (into [] (mapcat lift) body)
        ;; Transformation evidence from a prior optimizer belongs to its
        ;; original equations. Publish only facts justified by this pass.
        fresh-facts (cond-> {:inputs (into inputs (map tangent real)) :effects #{}
                     :values (into values (for [[id t] tangent] [t (values id)]))
                     :equations (zipmap (map second equations)
                                        (repeat {:effects #{} :aliases {} :provenance {} :attributes {}}))
                     :provenance {} :attributes {} :diagnostics []}
                      (seq sizes) (assoc :sizes sizes)
                      (:where facts) (assoc :where (:where facts)))]
    (ir/validate! (list 'soac-program fresh-facts equations (both outs)))))
