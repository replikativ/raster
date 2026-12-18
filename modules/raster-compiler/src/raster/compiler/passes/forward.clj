(ns raster.compiler.passes.forward
  "Source-to-source JVP on closed ordered TypedSOAC. Differentiate every
  floating input. Input and output ports are primals followed by tangents."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.derivative :as derivative]))

(defn- lift-region [dtype lambda carry-count array-count index]
  ;; Rebind the entire lexical scope. Never derive a name from a user name.
  (let [counter (volatile! -1)
        fresh (fn [] (loop [] (let [id (symbol (str "s" (vswap! counter inc)))]
                                (if (= index id) (recur) id))))
        locals (volatile! [])
        bind (fn [op & args]
               (let [name (fresh)]
                 (vswap! locals conj (list 'let-value name dtype (apply list op args)))
                 name))
        choose (partial bind 'select)
        context {:bind bind :literal (partial ir/literal dtype)}
        algebra {:select (fn [[flag _] [a da] [b db]]
                           [(choose flag a b) (choose flag da db)])
                 :constant (fn [x] [x (ir/literal dtype 0)])
                 :apply (fn [op pairs]
                          (let [{:keys [jvp]} (derivative/rule! op)
                                args (mapv first pairs)
                                result (apply bind op args)]
                            [result (jvp context args (mapv second pairs) result)]))}
        pairs (mapv (fn [_] [(fresh) (fresh)]) (second lambda))
        flatten-ports (fn [xs] (into (mapv first xs) (map second xs)))
        carries (flatten-ports (take carry-count pairs))
        [elements captures] (split-at array-count (drop carry-count pairs))
        parameters (into (into carries (flatten-ports elements)) (flatten-ports captures))
        values (ir/region lambda pairs algebra)
        outputs (into (flatten-ports (take carry-count values))
                      (flatten-ports (drop carry-count values)))]
    [carries (list 'lambda parameters (list 'region @locals outputs))]))

(defn jvp [program]
  (let [[_ {:keys [inputs values] :as facts} body outs] (ir/validate! program)
        dtype (ir/precision facts)
        sizes (ir/sizes program)
        names (concat inputs (mapcat #(nth % 2) body))
        available (remove (into (set names) sizes) (map #(symbol (str "t" %)) (range)))
        real (ir/differentiable-inputs facts)
        tangent (zipmap (filter #(= dtype (:dtype (values %))) names) available)
        spare (volatile! (remove (set (keys (:equations facts))) (drop (count tangent) available)))
        fresh (fn [] (let [id (first @spare)] (vswap! spare rest) id))
        both (fn [ids] (into ids (map tangent ids)))
        lift-region-op (fn [[_ id results [kind attrs arrays captures lambda]]]
               (let [n (count (:accumulators attrs))
                     [accs f] (lift-region dtype lambda n (count arrays) (:index attrs))
                     attributes (cond-> attrs
                                  (pos? n) (assoc :accumulators accs)
                                  (pos? n) (update :identities into (map #(get tangent % (ir/literal dtype 0)) (:identities attrs)))
                                  (pos? n) (update :dtypes into (repeat n dtype)))]
                 (list '= id (into (both (subvec results 0 n)) (both (subvec results n)))
                       (list kind attributes (both arrays) (both captures) f))))
        lift (fn [[_ _ results [kind attrs [x indices]] :as eq]]
               (if (ir/indexed-op? kind)
                 [eq (list '= (fresh) (mapv tangent results)
                           (list kind attrs [(tangent x) indices] []))]
                 [(lift-region-op eq)]))
        equations (into [] (mapcat lift) body)
        ;; Transformation evidence from a prior optimizer belongs to its
        ;; original equations. Publish only facts justified by this pass.
        fresh-facts (cond-> {:inputs (into inputs (map tangent real)) :effects #{}
                     :values (into values (for [[id t] tangent] [t (values id)]))
                     :equations (zipmap (map second equations)
                                        (repeat {:effects #{} :aliases {} :provenance {} :attributes {}}))
                     :provenance {} :attributes {} :diagnostics []}
                      (seq sizes) (assoc :sizes sizes))]
    (ir/validate! (list 'soac-program fresh-facts equations (both outs)))))
