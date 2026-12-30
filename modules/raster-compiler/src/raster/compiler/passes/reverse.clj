(ns raster.compiler.passes.reverse
  "Seeded reverse AD. A step pullback is a scalar SSA region. A recurrent
  pullback is an ordinary scan in the opposite direction.

  A cotangent that may be absent comes with a flag, 0 for absent. Absence is no
  zero: a zero times an infinite factor is NaN. The value beside a flag of 0 is
  any number and is read under the flag only; an output is 0 there. A sum takes
  -0 for an absent part, as -0 + x is x for every x, so that it stays a fold
  with + and its flag one with max.

  Equations over several axes, reads at other places and folds of a choice are those of
  `raster.compiler.passes.transpose`. Here is the equation over one axis, or none, that reads at its own place."
  (:require [clojure.walk :as walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.rewrite :refer [slice]]
            [raster.compiler.passes.derivative :as derivative]
            [raster.compiler.passes.transpose :as transpose
             :refer [active-results add-bars either known-rows names nothing one opened read-flag save-carries transpose-binding zero]]))

(defn- varying?
  "An unchanged set of live carries after one step is a fixed point
  for an unconditional region. Otherwise carry explicit presence bits."
  [primal params results k live optional]
  (or (seq optional)
      (some (fn [[_ _ _ [op]]] (or (= 'select op) (derivative/choice? op))) primal)
      (let [[needed] (slice primal (map results live))]
        (some #(not= (contains? live %) (contains? needed (params %))) (range k)))))

(defn- pull-region [types lambda k live optional elements captures]
  (let [{:keys [params results primal locals bind dtype-of]} (opened types lambda)
        active (active-results types primal params results k live)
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
                       (assoc env x (if-let [old (env x)] (add-bars (dtype-of x) bind old bar) bar))
                       env))
        initial (reduce (fn [env i] (contribute env (results i) (seeds i))) {} (sort active))
        adjoints (reduce (partial transpose-binding bind contribute) initial (rseq primal))
        sums (mapv vector (names "c" (count captures)) (names "b" (count captures)))
        bars (reduce (fn [env [i prior]]
                       (let [x (params i)]
                         ;; The sum so far, whose value the fold carries under no flag.
                         (assoc env x (if-let [[dx flag] (env x)]
                                        (let [[c b] prior [value] (add-bars (types i) bind [c] (cond-> [dx] flag (conj flag)))]
                                          [value (bind (types i) either b (or flag (one (types i))))])
                                        prior))))
                     adjoints (map vector captures sums))
        emit (fn [i]
               (let [d (types i)
                     [v mask] (get bars (params i) [(zero d) (zero d)])]
                 (cond (not guarded?) [v]
                       mask [v mask]
                       :else [v (one d)])))
        ports (vec (concat (range k) captures elements))
        outputs (into [] (mapcat emit) ports)
        ;; A row stands for its local under a name of its own, `q` and its index.
        row-name #(symbol (str "q" %))
        known (known-rows primal results k)
        reread (partial walk/postwalk-replace (update-vals known row-name))
        [needed kept] (slice (into [] (comp (remove #(known (second %))) (map reread)) @locals) (map reread outputs))
        rows (filterv (comp needed row-name) (sort (vals known)))
        reads (vec (keep-indexed #(when (needed %2) %1) params))
        row-seeds (filterv active (range k (count seeds)))
        accs (vec (mapcat identity (concat (take k seeds) sums)))
        arguments (-> accs (into (mapcat seeds) row-seeds) (into (map row-name) rows))]
    {:ports ports :reads reads :rows rows :accumulators accs :row-seeds row-seeds :guarded? guarded?
     :active-params (set (keep-indexed #(when (contains? adjoints %2) %1) params))
     :lambda (list 'lambda (into arguments (map params reads)) (list 'region (vec kept) (mapv reread outputs)))}))

(defn- everywhere
  "The attributes of a map over a value of this shape, and the place of its elements there."
  [shape]
  (let [axes (if (= 1 (count shape)) '[i] (mapv #(symbol (str "i" %)) (range (count shape))))]
    [{:axes (mapv vector axes shape)} axes]))

(defn- reads-of
  "The reads of a cotangent and its flag at `at`."
  [values [v flag] at]
  (cond-> [] v (conj [v at]) flag (conj (read-flag values flag at))))

(defn- pointwise [emit! values [shape dtype :as port] a b]
  (let [args (into a b)
        params (names "x" (count args))
        [attrs at] (everywhere shape)
        outputs (if (seq args)
                  (add-bars dtype (fn [_ op & xs] (apply list op xs))
                            (take (count a) params) (drop (count a) params))
                  [(zero dtype)])]
    (emit! (repeat (count outputs) port)
           (list 'map attrs (into (reads-of values a at) (reads-of values b at)) (list 'lambda params (list 'region [] outputs))))))

(defn- initial-bar [dtype guarded? bar]
  (if guarded?
    (case (count bar) 0 [(zero dtype) (zero dtype)] 1 [(first bar) (one dtype)] bar)
    [(or (first bar) (zero dtype))]))

(defn- in-place?
  "Whether an equation is a recurrence over one axis that reads whole arrays at its own place."
  [values bar [_ _ _ [_ _ reads] :as eq]]
  (when-let [extent (ir/line eq)]
    (and (every? #(or (not (vector? %)) (contains? #{[] [extent]} (:shape (values (first %))))) reads)
         (transpose/recurrent? values bar eq))))

(defn- reversed!
  "The pullback of a recurrence over one axis at its own place: one fold from its end, which gives the cotangents of elements as rows and adds up those of
  numbers. Returns the equation, with rows for carries that are needed."
  [{:keys [values active bar emit! add! value!]} [_ _ results [_ {:keys [identities order]} reads f] :as equation]]
  (let [extent (ir/line equation)
        k (count identities)
        dtype #(:dtype ((values) %))
        live (set (keep-indexed #(when (bar %2) %1) results))
        optional (set (filter #(= 2 (count (bar (results %)))) live))
        operands (into (vec identities) (map #(if (vector? %) (first %) ::position)) reads)
        requested (fn [here?] (filterv #(and (active (operands %)) (here? (reads (- % k)))) (range k (count operands))))
        elements (requested ir/element?)
        scalars (requested ir/rank-zero?)
        carriers (ir/parameter-dtypes (values) equation)
        {:keys [ports rows lambda row-seeds active-params guarded?] pulled :reads}
        (pull-region carriers f k live optional elements scalars)
        stride (if guarded? 2 1)
        saved (vec (take-while #(< % k) pulled))
        ;; An existing scan row may already expose the exact
        ;; incoming carry. Reuse only that lexical reference.
        [_ params [_ _ row]] f
        existing (zipmap (drop k row) (drop k results))
        missing (filterv #(not (existing (params %))) saved)
        extra (mapv #(value! [[extent] (carriers %)]) missing)
        lookup (merge existing (zipmap (map params missing) extra))
        tape (mapv #(lookup (params %)) saved)
        initial (into (vec (mapcat #(initial-bar (dtype %) guarded? (bar %)) (take k results)))
                      (mapcat #(vector (nothing (carriers %)) (zero (carriers %)))) scalars)
        initial-dtypes (into (vec (mapcat #(repeat stride (dtype %)) (take k results)))
                             (mapcat #(repeat stride (carriers %))) scalars)
        sources (-> (into [] (mapcat #(reads-of (values) (bar (results %)) '[i])) row-seeds)
                    (into (map (fn [x] [x '[i]])) (concat (map results rows) tape))
                    (into (map #(ir/at-i (reads (- % k)))) (drop (count saved) pulled)))
        ports-out (concat (map #(vector [] %) initial-dtypes)
                          (mapcat #(repeat stride [[extent] (carriers %)]) elements))
        gradients (emit! ports-out
                         (list (if (seq elements) 'scan 'reduce)
                               (ir/line-attrs extent {:order (if (= order :left) :right :left) :identities initial :dtypes initial-dtypes})
                               sources lambda))]
    (doseq [[i dx] (map vector ports (partition stride gradients))
            :when (or (active-params i) (and (< i k) (live i)))]
      (add! (operands i) (vec dx)))
    (save-carries equation missing extra)))

(defn- influenced
  "Conservative equation-level activity. Passive operands may still be
  primal reads, but never require adjoint storage."
  [values body wrt]
  (reduce (fn [active [_ _ ids _ :as eq]]
            (if (some active (ir/operands eq))
              (into active (filter #(ir/floating (:dtype (values %)))) ids) active))
          (set wrt) body))

(defn- joint [[_ {:keys [values inputs] :as program-facts} body outs] wrt mode]
  (let [active (influenced values body wrt)
        sizes (get program-facts :sizes [])
        reserved (-> (set (keys values)) (into (map second body)) (into sizes))
        counter (volatile! -1)
        fresh (fn [] (loop [] (let [x (symbol (str "r" (vswap! counter inc)))]
                                (if (reserved x) (recur) x))))
        types (volatile! values)
        shape #(:shape (values %))
        dtype #(:dtype (values %))
        port (juxt shape dtype)
        value! (fn [[dims d]]
                 (let [id (fresh)]
                   (vswap! types assoc id {:kind :tensor :dtype d :shape dims
                                           :effects #{} :representation {:kind :plain}})
                   id))
        numbers (filterv (comp ir/floating dtype) outs)
        seeds (mapv (comp value! port) numbers)
        mask (when (= :guarded mode) (value! (port (first numbers))))
        reverse-body (volatile! [])
        emit! (fn [ports op]
                (let [ids (mapv value! ports)]
                  (vswap! reverse-body conj (list '= (fresh) ids op))
                  ids))
        bars (volatile! {})
        add! (fn [x dx]
               (when (active x)
                 (let [total (if-let [old (@bars x)]
                               (pointwise emit! @types (port x) old dx)
                               dx)]
                   (vswap! bars assoc x total))))
        ;; A cotangent for a reader without its flag: 0 where it is absent.
        bar (fn [x [v flag :as dx]]
              (cond (nil? dx) (first (pointwise emit! @types (port x) [] []))
                    (nil? flag) v
                    :else (let [[attrs at] (everywhere (shape x))]
                            (first (emit! [(port x)]
                                          (list 'map attrs (reads-of @types dx at)
                                                (list 'lambda '[x0 x1] (list 'region [] [(list 'select 'x1 'x0 (zero (dtype x)))]))))))))]
    (doseq [[x seed] (map vector numbers seeds)] (add! x (cond-> [seed] mask (conj mask))))
    (let [context {:sizes sizes :where (:where program-facts) :values #(deref types) :active active :bar #(@bars %) :emit! emit! :add! add! :value! value!}
          pull (fn [[_ _ results :as equation]]
                 (cond (not-any? @bars results) equation
                       (in-place? values @bars equation) (reversed! context equation)
                       :else (transpose/transpose! context equation)))]
      (let [forward (reverse (mapv pull (rseq body)))
            ;; A repeated step has an internal boundary. Preserve absence
            ;; there, materializing a same-shape flag for optional ports.
            guarded (mapv #(and (some? mode) (not= 1 (count (@bars %)))) wrt)
            flag (fn [x]
                   (let [[_ m :as dx] (@bars x)]
                     (cond
                       (nil? dx) (bar x nil)
                       (= (shape x) (:shape (@types m))) m
                       :else (let [[attrs at] (everywhere (shape x))]
                               (first (emit! [(port x)]
                                             (list 'map attrs [(read-flag @types m at)]
                                                   '(lambda [m] (region [] [m])))))))))
            outputs (into outs (mapcat (fn [x optional?]
                                         (cond-> [(bar x (@bars x))] optional? (conj (flag x))))
                                       wrt guarded))
            equations (into (vec forward) @reverse-body)
            facts (cond-> {:values @types :inputs (cond-> (into inputs seeds) mask (conj mask)) :effects #{}
                           :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
                    (seq sizes) (assoc :sizes sizes)
                    (:where program-facts) (assoc :where (:where program-facts)))]
        {:program (ir/validate! (list 'soac-program facts equations outputs))
         :guarded guarded}))))

(defn vjp
  "Inputs are primals then one seed per output, but none for a position. Results
  are primals then cotangents in :wrt order (defaults to floating inputs)."
  ([program] (vjp program {}))
  ([program options]
   (let [[_ facts] (ir/validate! program)
         inputs (ir/differentiable-inputs facts)
         wrt (get options :wrt inputs)]
     (when (:destinations facts)
       (throw (ex-info "VJP of a program with declared writes" {:declined :destination})))
     (when-not (and (map? options) (every? #{:wrt} (keys options))
                    (vector? wrt) (= (count wrt) (count (set wrt)))
                    (every? (set inputs) wrt))
       (throw (ex-info "Expected distinct input names in :wrt" {:declined :wrt})))
     (:program (joint program wrt nil)))))

(defn step-vjp
  "One floating state in the first input and only output. Each gradient
  with a true entry in :guarded is followed by a same-shape presence flag.
  When the state needs a flag, consume one after the output seed as well.
  Re-transpose only if a present terminal seed can yield an absent carry."
  [program]
  (let [[_ {:keys [inputs values destinations] :as facts} _ outputs] (ir/validate! program)
        wrt (ir/differentiable-inputs facts)
        state (values (first inputs))
        result (values (first outputs))]
    (when destinations
      (throw (ex-info "Step declares writes" {:declined :destination})))
    (when-not (and (= 1 (count outputs)) (seq (:shape state))
                   (= (first wrt) (first inputs)) (= (:dtype state) (:dtype result))
                   (= (:shape state) (:shape result)))
      (throw (ex-info "Expected one repeated floating state" {:declined :state})))
    (let [dense (joint program wrt :step)]
      (if-not (first (:guarded dense)) dense
        (let [guarded (joint program wrt :guarded)]
          (when-not (first (:guarded guarded))
            (throw (ex-info "Inconsistent step adjoint" {:declined :recurrence})))
          guarded)))))

(defn- subprogram [facts inputs body outputs needed]
  ;; Keep the size parameters this partition mentions, and those `needed`. One that no
  ;; partition input fixes is a free size, supplied by the caller.
  (let [ids (into inputs (mapcat #(nth % 2)) body)
        values (select-keys (:values facts) ids)
        named (fn [[_ _ _ [_ {:keys [to] :as attrs} reads]]] (filter symbol? (tree-seq coll? seq [(map second (ir/axes-of attrs)) to reads])))
        used (set (concat needed (mapcat :shape (vals values)) (mapcat named body)))
        sizes (:sizes facts)]
    (ir/validate!
     (list 'soac-program
           (ir/related {:inputs inputs :effects #{} :values values :sizes (filterv used sizes)
                        :equations (select-keys (:equations facts) (map second body))}
                       sizes (:where facts))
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
      :forward (subprogram facts inputs prefix (into results saved) (:sizes facts))
      :backward (when (seq gradients) (subprogram facts ports suffix gradients nil))})))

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
                     :sizes (ir/sizes program) :where (:where (second program)))]
    {:mode :replay :forward program :borrowed borrowed :retained [] :saved [] :seeds seeds
     :backward (subprogram facts (into borrowed seeds) (vec body) gradients nil)}))

(defn delayed-options
  "Produce a retained boundary first. Only construct a replay alternative
  on demand for closed, effect-free ordered IR. Replay reruns the required
  forward equations for each seed and can change the borrowed input set."
  [program options]
  (let [{:keys [backward retained saved] :as split} (linearize program options)]
    (cons (assoc (dissoc split :combined) :mode :retain)
          (when (and backward (or (seq retained) (seq saved)))
            (lazy-seq (list (replay program split)))))))
