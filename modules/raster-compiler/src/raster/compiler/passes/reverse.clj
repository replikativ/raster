(ns raster.compiler.passes.reverse
  "Seeded reverse AD. A step pullback is a scalar SSA region. A recurrent
  pullback is an ordinary scan in the opposite direction."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.derivative :as derivative]))

(defn- names [prefix n] (mapv #(symbol (str prefix %)) (range n)))

(defn- slice
  "Keep only bindings reaching the requested results, in evaluation order."
  [locals results]
  (reduce (fn [[needed kept] [_ id _ [_ & args] :as binding]]
            (if (needed id)
              [(into needed args) (conj kept binding)]
              [needed kept]))
          [(set results) ()] (rseq locals)))

(defn- active-results
  "A dependency on a carry parameter makes the corresponding result
  active on the preceding iteration. Close this relation over the loop."
  [primal params results k live]
  (loop [active live]
    (let [[needed] (slice primal (map results active))
          more (into active (filter #(needed (params %))) (range k))]
      (if (= active more) active (recur more)))))

(defn- add-bars
  "A cotangent is [value] when present, or [value presence] otherwise.
  Never use numerical addition with zero as a substitute for absence."
  [one bind [a ma] [b mb]]
  (let [sum (bind 'raster.numeric/+ a b)
        both (if mb (bind 'select mb sum a) sum)
        value (if ma (bind 'select ma both b) both)]
    (if (and ma mb) [value (bind 'select ma one mb)] [value])))

(defn- varying?
  "An unchanged set of live carries after one step is a fixed point
  for an unconditional region. Otherwise carry explicit presence bits."
  [primal params results k live optional]
  (or (seq optional)
      (some #(= 'select (first (last %))) primal)
      (let [[needed] (slice primal (map results live))]
        (some #(not= (contains? live %) (contains? needed (params %))) (range k)))))

(defn- transpose-binding [zero one context contribute env [_ id _ [op & args]]]
  (if-let [[dz mask :as bar] (env id)]
    (if (= 'select op)
      (let [[x y z] args
            bind (:bind context)]
        (-> env
            (contribute y [dz (bind 'select x (or mask one) zero)])
            (contribute z [dz (bind 'select x zero (or mask one))])))
      ;; The rule supplies the value part. Presence travels with the bar.
      (let [{:keys [vjp]} (derivative/rule! op)
            parts (vjp context (vec args) id dz)]
        (reduce (fn [env [x part]]
                  (if-some [v (force part)] (contribute env x (assoc bar 0 v)) env))
                env (map vector args parts))))
    env))

(defn- pull-region [dtype zero one lambda k live optional elements captures]
  (let [params (names "p" (count (second lambda)))
        locals (volatile! [])
        bind (fn [op & args]
               (let [id (symbol (str "v" (count @locals)))]
                 (vswap! locals conj (list 'let-value id dtype (apply list op args)))
                 id))
        results (ir/region lambda params {:apply (fn [op args] (apply bind op args))
                                          :select (partial bind 'select)})
        primal @locals
        active (active-results primal params results k live)
        ;; A captured scalar has no contribution before the first row,
        ;; including when the loop is empty.
        guarded? (boolean (or (seq captures) (varying? primal params results k live optional)))
        seeds (mapv (fn [i name]
                      (cond-> [name]
                        (or (and guarded? (< i k)) (optional i))
                        (conj (symbol (str "m" i)))))
                    (range) (names "d" (count results)))
        contribute (fn [env x bar]
                     (if (symbol? x)
                       (assoc env x (if-let [old (env x)] (add-bars one bind old bar) bar))
                       env))
        initial (reduce (fn [env i] (contribute env (results i) (seeds i))) {} (sort active))
        context {:bind bind :literal (partial ir/literal dtype)}
        adjoints (reduce (partial transpose-binding zero one context contribute) initial (rseq primal))
        sums (mapv vector (names "c" (count captures)) (names "b" (count captures)))
        bars (reduce (fn [env [i prior]]
                       (let [x (params i)]
                         (assoc env x (if-let [dx (env x)] (add-bars one bind prior dx) prior))))
                     adjoints (map vector captures sums))
        emit (fn [i]
               (let [[v mask] (get bars (params i) [zero zero])]
                 (cond (not guarded?) [v]
                       mask [(bind 'select mask v zero) mask]
                       :else [v one])))
        ports (vec (concat (range k) captures elements))
        outputs (into [] (mapcat emit) ports)
        [needed kept] (slice @locals outputs)
        reads (vec (keep-indexed #(when (needed %2) %1) params))
        row-seeds (filterv active (range k (count seeds)))
        accs (vec (mapcat identity (concat (take k seeds) sums)))
        arguments (into accs (mapcat seeds) row-seeds)]
    {:ports ports :reads reads :accumulators accs :row-seeds row-seeds :guarded? guarded?
     :active-params (set (keep-indexed #(when (contains? adjoints %2) %1) params))
     :lambda (list 'lambda (into arguments (map params reads)) (list 'region (vec kept) outputs))}))

(defn- save-carries [[_ id results [_ attrs arrays captures [_ params [_ locals row]]] :as eq] ports ids]
  (if (empty? ports) eq
      (list '= id (into results ids)
            (list 'scan attrs arrays captures
                  (list 'lambda params (list 'region locals (into row (map params ports))))))))

(defn- pointwise [zero one emit! shape a b]
  (let [args (into a b)
        params (names "x" (count args))
        outputs (if (seq args)
                  (add-bars one list (take (count a) params) (drop (count a) params))
                  [zero])]
    (emit! (repeat (count outputs) shape)
           (list (if (seq shape) 'map 'scalar) {:index 'i :extent (or (first shape) 1)}
                 args [] (list 'lambda params (list 'region [] outputs))))))

(defn- initial-bar [zero one guarded? bar]
  (if guarded?
    (case (count bar) 0 [zero zero] 1 [(first bar) one] bar)
    [(or (first bar) zero)]))

(defn- influenced
  "Conservative equation-level activity. Passive operands may still be
  primal reads, but never require adjoint storage."
  [body wrt]
  (reduce (fn [active [_ _ ids _ :as eq]]
            (if (some active (ir/operands eq))
              (into active ids) active))
          (set wrt) body))

(defn- joint [[_ {:keys [values inputs] :as program-facts} body outs] wrt]
  (let [dtype (ir/precision {:values values})
        zero (ir/literal dtype 0)
        one (ir/literal dtype 1)
        active (influenced body wrt)
        sizes (get program-facts :sizes [])
        reserved (-> (set (keys values)) (into (map second body)) (into sizes))
        counter (volatile! -1)
        fresh (fn [] (loop [] (let [x (symbol (str "r" (vswap! counter inc)))]
                                (if (reserved x) (recur) x))))
        types (volatile! values)
        shape #(:shape (values %))
        value! (fn [dims]
                 (let [id (fresh)]
                   (vswap! types assoc id {:kind :tensor :dtype dtype :shape dims
                                           :effects #{} :representation {:kind :plain}})
                   id))
        seeds (mapv #(value! (shape %)) outs)
        reverse-body (volatile! [])
        emit! (fn [shapes op]
                (let [ids (mapv value! shapes)]
                  (vswap! reverse-body conj (list '= (fresh) ids op))
                  ids))
        bars (volatile! {})
        add! (fn [x dx]
               (when (active x)
                 (let [dims (shape x)
                       total (if-let [old (@bars x)]
                               (pointwise zero one emit! dims old dx)
                               dx)]
                   (vswap! bars assoc x total))))
        bar (fn [x] (first (or (@bars x) (pointwise zero one emit! (shape x) [] []))))]
    (doseq [[x seed] (map vector outs seeds)] (add! x [seed]))
    (letfn [(transpose [[_ _ results [kind attrs arrays captures f] :as equation]]
              (cond
                (not (some @bars results)) equation
                (ir/indexed-op? kind)
                (let [[x indices] arrays
                      [dy mask] (@bars (first results))
                      gather? (= kind 'gather)
                      opposite (if gather? 'scatter-add 'gather)
                      apply-op (fn [v] (first (emit! [(shape x)] (list opposite attrs [v indices] []))))
                      ;; Count contributions separately. Unvisited groups
                      ;; have no adjoint, including before a nonfinite product.
                      presence (or mask
                                   (when gather?
                                     (first (emit! [(shape indices)]
                                                   (list 'map {:index 'i :extent (first (shape indices))}
                                                         [] [] (list 'lambda [] (list 'region [] [one])))))))]
                  (add! x (mapv apply-op (cond-> [dy] presence (conj presence))))
                  equation)
                :else
                (let [{:keys [extent identities order]} attrs
                      k (count identities)
                      live (set (keep-indexed #(when (@bars %2) %1) results))
                      optional (set (filter #(= 2 (count (@bars (results %)))) live))
                      operands (vec (concat identities arrays captures))
                      split (+ k (count arrays))
                      requested (fn [lo hi] (filterv #(active (operands %)) (range lo hi)))
                      elements (requested k split)
                      scalars (requested split (count operands))
                      {:keys [ports reads accumulators lambda row-seeds active-params guarded?]}
                      (pull-region dtype zero one f k live optional elements scalars)
                      stride (if guarded? 2 1)
                      saved (vec (take-while #(< % k) reads))
                      ;; An existing scan row may already expose the exact
                      ;; incoming carry. Reuse only that lexical reference.
                      [_ params [_ _ row]] f
                      existing (zipmap (drop k row) (drop k results))
                      missing (filterv #(not (existing (params %))) saved)
                      extra (mapv (fn [_] (value! [extent])) missing)
                      lookup (merge existing (zipmap (map params missing) extra))
                      tape (mapv #(lookup (params %)) saved)
                      initial (into (vec (mapcat #(initial-bar zero one guarded? (@bars %)) (take k results)))
                                    (repeat (* stride (count scalars)) zero))
                      [rows constants] (split-with #(< % split) (drop (count saved) reads))
                      sources (vec (concat (mapcat #(@bars (results %)) row-seeds)
                                           tape (map operands rows)))
                      op (if (seq initial) 'scan kind)
                      attrs (cond-> {:index 'i :extent extent}
                              (seq initial) (assoc :order (if (= order :left) :right :left)
                                                   :identities initial :accumulators accumulators
                                                   :dtypes (vec (repeat (count initial) dtype))))
                      shapes (concat (repeat (count initial) [])
                                     (mapcat #(repeat stride (shape (operands %))) elements))
                      gradients (when (seq shapes)
                                  (emit! shapes (list op attrs sources (mapv operands constants) lambda)))]
                  (doseq [[i dx] (map vector ports (partition stride gradients))
                          :when (or (active-params i) (and (< i k) (live i)))]
                    (add! (operands i) (vec dx)))
                  (save-carries equation missing extra))))]
      (let [forward (reverse (mapv transpose (rseq body)))
            outputs (into outs (map bar wrt))
            equations (into (vec forward) @reverse-body)
            facts (cond-> {:values @types :inputs (into inputs seeds) :effects #{}
                           :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
                    (seq sizes) (assoc :sizes sizes))]
        (ir/validate! (list 'soac-program facts equations outputs))))))

(defn vjp
  "Inputs are primals then one seed per output position. Results are
  primals then cotangents in :wrt order (defaults to floating inputs)."
  ([program] (vjp program {}))
  ([program options]
   (let [[_ facts] (ir/validate! program)
         inputs (ir/differentiable-inputs facts)
         wrt (get options :wrt inputs)]
     (when-not (and (map? options) (every? #{:wrt} (keys options))
                    (vector? wrt) (= (count wrt) (count (set wrt)))
                    (every? (set inputs) wrt))
       (throw (ex-info "Expected distinct input names in :wrt" {:declined :wrt})))
     (joint program wrt))))

(defn- subprogram [facts inputs body outputs]
  ;; Keep the size parameters this partition mentions. One that no
  ;; partition input fixes is a free size, supplied by the caller.
  (let [ids (into inputs (mapcat #(nth % 2)) body)
        values (select-keys (:values facts) ids)
        used (set (concat (mapcat :shape (vals values)) (map #(:extent (second (last %))) body)))
        sizes (filterv used (:sizes facts))]
    (ir/validate!
     (list 'soac-program
           (cond-> {:inputs inputs :effects #{} :values values
                    :equations (select-keys (:equations facts) (map second body))}
             (seq sizes) (assoc :sizes sizes))
           body outputs))))

(defn linearize
  "Partition a single VJP before scheduling. The forward outputs are the
  original result occurrences followed by private saved values. The backward
  inputs are borrowed arguments, retained results, private saves and seeds.
  Values remain immutable between calls. No storage or replay is implied.
  With no active inputs there is no backward program."
  ([program] (linearize program {}))
  ([program options]
   (let [[_ facts body outputs :as combined] (vjp program options)
         [_ {:keys [inputs]} original results] program
         ;; Transposition augments each original equation in place, then
         ;; appends the reverse equations. Split before any fusion or DCE.
         prefix (subvec body 0 (count original))
         suffix (subvec body (count original))
         gradients (subvec outputs (count results))
         seeds (subvec (:inputs facts) (count inputs))
         needed (if (seq gradients) (into (set gradients) (mapcat ir/operands) suffix) #{})
         borrowed (filterv needed inputs)
         visible (set (concat inputs results))
         retained (filterv (every-pred needed (complement (set inputs))) (distinct results))
         saved (into [] (comp (mapcat #(nth % 2)) (filter needed) (remove visible)) prefix)
         ports (vec (concat borrowed retained saved seeds))]
     {:combined combined :borrowed borrowed :retained retained :saved saved :seeds seeds
      :forward (subprogram facts inputs prefix (into results saved))
      :backward (when (seq gradients) (subprogram facts ports suffix gradients))})))

(defn- replay [program {:keys [forward backward seeds]}]
  ;; Recompute the dependency slice, stopping at immutable input values.
  ;; Include all results of a selected equation, even sibling scan rows.
  (let [[_ {:keys [inputs] :as facts} prefix] forward
        [_ bf suffix gradients] backward
        [live body] (reduce (fn [[live body] [_ _ ids :as eq]]
                              (if (some live ids)
                                [(into live (ir/operands eq)) (cons eq body)]
                                [live body]))
                            [(set (:inputs bf)) suffix] (rseq prefix))
        borrowed (filterv live inputs)
        facts (assoc (merge-with merge (select-keys facts [:values :equations])
                                 (select-keys bf [:values :equations]))
                     :sizes (ir/sizes program))]
    {:mode :replay :forward program :borrowed borrowed :retained [] :saved [] :seeds seeds
     :backward (subprogram facts (into borrowed seeds) (vec body) gradients)}))

(defn delayed-options
  "Produce a retained boundary first. Only construct a replay alternative
  on demand for closed, effect-free ordered IR. Replay reruns the required
  forward equations for each seed and can change the borrowed input set."
  [program options]
  (let [{:keys [backward retained saved] :as split} (linearize program options)]
    (cons (assoc (dissoc split :combined) :mode :retain)
          (when (and backward (or (seq retained) (seq saved)))
            (lazy-seq (list (replay program split)))))))
