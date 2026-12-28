(ns raster.compiler.passes.reverse
  "Seeded reverse AD. A step pullback is a scalar SSA region. A recurrent
  pullback is an ordinary scan in the opposite direction.

  A cotangent that may be absent comes with a flag, 0 for absent. Absence is no
  zero: a zero times an infinite factor is NaN. The value beside a flag of 0 is
  any number and is read under the flag only; an output is 0 there. A sum takes
  -0 for an absent part, as -0 + x is x for every x, so that it stays a fold
  with + and its flag one with max.

  A fold with a choice, as the greatest element, gives one of its numbers. Its
  pullback finds the position of that number and keeps no carry (`chosen`)."
  (:require [clojure.walk :as walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.derivative :as derivative]))

(defn- names [prefix n] (mapv #(symbol (str prefix %)) (range n)))

;; A cotangent and its presence flag have the carrier of their primal.
(defn- zero [dtype] (ir/literal dtype 0))
(defn- one [dtype] (ir/literal dtype 1))
(defn- nothing "The neutral element of +, also for -0." [dtype] (ir/literal dtype -0.0))

(def ^:private either "The flag of a sum: one of its parts is present." 'raster.numeric/max)

(defn- slice
  "Keep only bindings reaching the requested results, in evaluation order."
  [locals results]
  (reduce (fn [[needed kept] [_ id _ [_ & args] :as binding]]
            (if (needed id)
              [(into needed (tree-seq seq? seq args)) (conj kept binding)]
              [needed kept]))
          [(set results) ()] (rseq locals)))

(defn- active-results
  "A dependency on a carry parameter makes the corresponding result
  active on the preceding iteration. Close this relation over the loop. A
  position is read and has no cotangent."
  [types primal params results k live]
  (loop [active live]
    (let [[needed] (slice primal (map results active))
          more (into active (filter #(and (ir/floating (types %)) (needed (params %)))) (range k))]
      (if (= active more) active (recur more)))))

(defn- add-bars
  "A cotangent is [value] when present, or [value flag] otherwise."
  [dtype bind [a ma] [b mb]]
  (let [part (fn [x flag] (if flag (bind dtype 'select flag x (nothing dtype)) x))
        value (bind dtype scalar-op/accumulation (part a ma) (part b mb))]
    (if (and ma mb) [value (bind dtype either ma mb)] [value])))

(defn- varying?
  "An unchanged set of live carries after one step is a fixed point
  for an unconditional region. Otherwise carry explicit presence bits."
  [primal params results k live optional]
  (or (seq optional)
      (some (fn [[_ _ _ [op]]] (or (= 'select op) (derivative/choice? op))) primal)
      (let [[needed] (slice primal (map results live))]
        (some #(not= (contains? live %) (contains? needed (params %))) (range k)))))

(defn- transpose-binding [bind contribute env [_ id d [op & args]]]
  (if-let [[dz mask :as bar] (env id)]
    (case (if (derivative/choice? op) 'select op)
      select
      (let [[x y z] (if (derivative/choice? op)
                      (cons (derivative/first? {:bind (partial bind d) :literal (partial ir/literal d)} op args) args)
                      args)]
        (-> env
            (contribute y [dz (bind d 'select x (or mask (one d)) (zero d))])
            (contribute z [dz (bind d 'select x (zero d) (or mask (one d)))])))
      ;; The transpose of a conversion converts back, presence included. A whole number has no cotangent.
      convert
      (let [[{:keys [from to]} x] args]
        (if (and (symbol? x) (ir/floating from))
          (contribute env x (mapv #(bind from 'convert {:from to :to from} %) bar))
          env))
      ;; The rule supplies the value part. Presence travels with the bar.
      (let [{:keys [vjp]} (derivative/rule! op)
            parts (vjp {:bind (partial bind d) :literal (partial ir/literal d)} (vec args) id dz)]
        (reduce (fn [env [x part]]
                  (if-some [v (force part)] (contribute env x (assoc bar 0 v)) env))
                env (map vector args parts))))
    env))

(defn- known-rows
  "The locals that a pullback can read from the rows its equation emitted, {local
  row}: each whose value costs a call of a mathematical function. A cheaper one is
  computed again, which keeps no array for it."
  [primal results k]
  (into {} (for [[i x] (map-indexed vector results)
                 :when (and (<= k i) (some #(= x (second %)) primal)
                            (some (fn [[_ _ _ [op]]] (scalar-op/library-call? op)) (second (slice primal [x]))))]
             [x i])))

(defn- pull-region [types lambda k live optional elements captures]
  (let [params (names "p" (count (second lambda)))
        locals (volatile! [])
        carrier (volatile! (zipmap params types))
        bind (fn [dtype op & args]
               (let [id (symbol (str "v" (count @locals)))]
                 (vswap! locals conj (list 'let-value id dtype (apply list op args)))
                 (vswap! carrier assoc id dtype)
                 id))
        results (ir/region lambda types params
                           {:apply (fn [op args dtype] (apply bind dtype op args))
                            :select (fn [flag yes no dtype] (bind dtype 'select flag yes no))
                            :compare (fn [op args _] (apply list op args))
                            :convert (fn [attrs x] (bind (:to attrs) 'convert attrs x))})
        primal @locals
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
                       (assoc env x (if-let [old (env x)] (add-bars (@carrier x) bind old bar) bar))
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

(defn- save-carries [[_ id results [_ attrs reads [_ params [_ locals row]]] :as eq] ports ids]
  (if (empty? ports) eq
      (list '= id (into results ids)
            (list 'scan attrs reads
                  (list 'lambda params (list 'region locals (into row (map params ports))))))))

(defn- element [x] [x '[i]])
(defn- number [x] [x []])

(defn- everywhere
  "The attributes of a map over a value of this shape, and the function that gives the read of a value there."
  [shape]
  (let [axes (if (= 1 (count shape)) '[i] (mapv #(symbol (str "i" %)) (range (count shape))))]
    [{:axes (mapv vector axes shape)} (fn [x] [x axes])]))

(defn- pointwise [emit! [shape dtype :as port] a b]
  (let [args (into a b)
        params (names "x" (count args))
        [attrs at] (everywhere shape)
        outputs (if (seq args)
                  (add-bars dtype (fn [_ op & xs] (apply list op xs))
                            (take (count a) params) (drop (count a) params))
                  [(zero dtype)])]
    (emit! (repeat (count outputs) port)
           (list 'map attrs (mapv at args) (list 'lambda params (list 'region [] outputs))))))

(defn- initial-bar [dtype guarded? bar]
  (if guarded?
    (case (count bar) 0 [(zero dtype) (zero dtype)] 1 [(first bar) (one dtype)] bar)
    [(or (first bar) (zero dtype))]))

(defn- choice-fold
  "What a fold of one choice between its carry and an element is, or nil:
  the :op, the array :from, the :carrier and whether the carry is its first operand."
  [[_ _ results [_ {:keys [identities dtypes]} reads [_ params [_ locals [out]]]] :as eq]]
  (when (and (= 1 (count identities) (count results)) (ir/line eq))
    (let [expr (if (symbol? out) (some (fn [[_ x _ expr]] (when (= x out) expr)) locals) out)
          [op & operands] (when (seq? expr) expr)
          carry (first params)
          from (into {} (map (fn [p r] (when (ir/element? r) [p (first r)])) (rest params) reads))]
      (when (and op (derivative/choice? op))
        (when-let [x (some from operands)]
          (when (some #{carry} operands)
            {:op op :from x :carrier (first dtypes) :carry-first? (= carry (first operands))}))))))

(defn- chosen
  "The fold that finds the position of the element that a fold of a choice gave,
  or -1 when that gave its initial value. At a tie the step takes its first
  operand, so the element is the first one of the traversal that is the result, or
  the last one if the element stands before the carry. A traversal that meets
  this one last lets the position be written over: the fold is a choice too, of
  a step that reads no carry."
  [extent {:keys [order identities]} {:keys [from carrier carry-first?]} result]
  (let [locals (volatile! [])
        bind (fn [dtype op & args]
               (let [id (symbol (str "v" (count @locals)))]
                 (vswap! locals conj (list 'let-value id dtype (apply list op args))) id))
        context {:bind (partial bind carrier) :literal (partial ir/literal carrier)}
        ;; The result m is one of the numbers, so the one that equals it, or is NaN.
        given? (fn [x] (derivative/nan-or context x (list 'raster.numeric/== x 'm)))
        [initial] identities
        dynamic (if (symbol? initial) [initial] [])
        gave (bind carrier 'select (given? 'x) (one carrier) (zero carrier))
        hit (if carry-first?
              (bind carrier 'select (given? (if (symbol? initial) 'x0 initial)) (zero carrier) gave)
              gave)
        next (bind :long 'select hit 'i 'p)]
    (list 'reduce (ir/line-attrs extent {:identities [-1] :dtypes [:long]
                                         :order (if carry-first? (if (= :left order) :right :left) order)})
          (into [(element from) 'i] (map number) (into [result] dynamic))
          (list 'lambda (into '[p x i m] (when (seq dynamic) '[x0])) (list 'region @locals [next])))))

(defn- indexed
  "What an equation is that only copies elements it reads through tables, or only adds numbers at places
  that one gives: {:form :gather or :scatter-add, :n extent, :parts [[result x table] …]}, or nil."
  [[_ _ ids [kind {:keys [axes over to]} reads [_ params [_ locals results]]]]]
  (let [[[i n] & others] axes
        through (fn [at] (let [[e & more] at] (when (and (nil? more) (seq? e) (= 'at (first e)) (= [i] (nth e 2))) (second e))))
        read-of (zipmap params reads)]
    (when (and i (nil? others) (empty? over) (empty? locals))
      (if (= 'scatter-add kind)
        (let [[r] reads]
          (when (and (= [params results] [results params]) (= [i] (second r)) (through to))
            {:form :scatter-add :n n :parts [[(first ids) (first r) (through to)]]}))
        (let [parts (map (fn [y p] (let [[x at outside :as r] (read-of p)]
                                     (when (and (vector? r) (nil? outside) (through at)) [y x (through at)])))
                         ids results)]
          (when (every? some? parts) {:form :gather :n n :parts (vec parts)}))))))

(defn- influenced
  "Conservative equation-level activity. Passive operands may still be
  primal reads, but never require adjoint storage."
  [values body wrt]
  (reduce (fn [active [_ _ ids _ :as eq]]
            (if (some active (ir/operands eq))
              (into active (filter #(ir/floating (:dtype (values %)))) ids) active))
          (set wrt) body))

(defn- joint [[_ {:keys [values inputs] :as program-facts} body outs] wrt]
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
        reverse-body (volatile! [])
        emit! (fn [ports op]
                (let [ids (mapv value! ports)]
                  (vswap! reverse-body conj (list '= (fresh) ids op))
                  ids))
        bars (volatile! {})
        add! (fn [x dx]
               (when (active x)
                 (let [total (if-let [old (@bars x)]
                               (pointwise emit! (port x) old dx)
                               dx)]
                   (vswap! bars assoc x total))))
        ;; The cotangent of x from that of its first `extent` elements: absent after them, which a flag says.
        whole (fn [x extent [v flag :as dx]]
                (let [[[d] dtype :as x-port] (port x)
                      axis (if (= 'i extent) 'j 'i) outside [[axis] (zero dtype)]]
                  (if (or (= :none extent) (= d extent)) dx
                      (emit! [x-port x-port]
                             (list 'map {:axes [[axis d]]} (into [(into [v] outside)] (if flag [(into [flag] outside)] [axis extent]))
                                   (if flag '(lambda [x m] (region [] [x m]))
                                       (list 'lambda '[x i n] (list 'region [] ['x (list 'select '(raster.numeric/< i n) (one dtype) (zero dtype))]))))))))
        ;; A cotangent for a reader without its flag: 0 where it is absent.
        bar (fn [x [v flag :as dx]]
              (cond (nil? dx) (first (pointwise emit! (port x) [] []))
                    (nil? flag) v
                    :else (let [[attrs at] (everywhere (shape x))]
                            (first (emit! [(port x)]
                                          (list 'map attrs (mapv at dx)
                                                (list 'lambda '[x0 x1] (list 'region [] [(list 'select 'x1 'x0 (zero (dtype x)))]))))))))]
    (doseq [[x seed] (map vector numbers seeds)] (add! x [seed]))
    (letfn [(transpose [[_ id results [kind attrs reads f] :as equation]]
              (cond
                (not (some @bars results)) equation
                (indexed equation)
                (let [{:keys [form n parts]} (indexed equation)
                      gather? (= :gather form)]
                  (doseq [[y x table] (rseq parts) :when (@bars y)]
                    (let [[dy mask] (cond-> (@bars y) gather? (assoc 0 (bar y (@bars y))))
                          through [(list 'at table '[i])]
                          apply-op (fn [v]
                                     (first (emit! [(if gather? (port x) [[n] (dtype x)])]
                                                   (if gather?
                                                     (list 'scatter-add {:axes [['i n]] :to through} [(element v)] '(lambda [x] (region [] [x])))
                                                     (list 'map {:axes [['i n]]} [[v through]] '(lambda [x] (region [] [x])))))))
                          ;; Count contributions separately. Unvisited groups
                          ;; have no adjoint, including before a nonfinite product.
                          presence (or mask
                                       (when gather?
                                         (first (emit! [[[n] (dtype x)]]
                                                       (list 'map {:axes [['i n]]} [] (list 'lambda [] (list 'region [] [(one (dtype x))])))))))]
                      (add! x (cond-> (mapv apply-op (cond-> [dy] presence (conj presence))) (not gather?) (->> (whole x n))))))
                  equation)
                (not (ir/line equation))
                (throw (ex-info "The derivative of an equation over several axes" {:declined :index-map :at id}))
                (choice-fold equation)
                (let [{:keys [from carrier] :as choice} (choice-fold equation)
                      extent (ir/line equation)
                      [initial] (:identities attrs)
                      [m] results
                      bar (@bars m)
                      [p] (emit! [[[] :long]] (chosen extent attrs choice m))
                      ;; The cotangent of the result, present where `test` holds.
                      scalars (mapv number (into [p] bar))
                      part (fn [test] (list 'region [] ['d0 (list 'select test (if (next bar) 'd1 (one carrier)) (zero carrier))]))
                      params (into '[p] (names "d" (count bar)))]
                  (when (active from)
                    (add! from (whole from extent
                                      (emit! (repeat 2 [[extent] (dtype from)])
                                             (list 'map (ir/line-attrs extent) (into ['i] scalars)
                                                   (list 'lambda (into '[i] params) (part '(raster.numeric/== i p))))))))
                  (when (active initial)
                    (add! initial (emit! (repeat 2 (port initial))
                                         (list 'map {:axes []} scalars (list 'lambda params (part '(raster.numeric/< p 0)))))))
                  equation)
                :else
                (let [{:keys [identities order]} attrs
                      extent (ir/line equation)
                      k (count identities)
                      live (set (keep-indexed #(when (@bars %2) %1) results))
                      optional (set (filter #(= 2 (count (@bars (results %)))) live))
                      operands (into (vec identities) (map #(if (vector? %) (first %) ::position)) reads)
                      requested (fn [here?] (filterv #(and (active (operands %)) (here? (reads (- % k)))) (range k (count operands))))
                      ;; Over no axis each number is read once, as an element is.
                      elements (requested (if (= :none extent) any? ir/element?))
                      scalars (requested (if (= :none extent) (constantly false) ir/rank-zero?))
                      carriers (ir/parameter-dtypes values equation)
                      {:keys [ports rows accumulators lambda row-seeds active-params guarded?] pulled :reads}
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
                      initial (into (vec (mapcat #(initial-bar (dtype %) guarded? (@bars %)) (take k results)))
                                    (mapcat #(vector (nothing (carriers %)) (zero (carriers %)))) scalars)
                      initial-dtypes (into (vec (mapcat #(repeat stride (dtype %)) (take k results)))
                                           (mapcat #(repeat stride (carriers %))) scalars)
                      here (if (= :none extent) number element)
                      sources (-> (mapv here (concat (mapcat #(@bars (results %)) row-seeds) (map results rows) tape))
                                  (into (map #(ir/at-i (reads (- % k)))) (drop (count saved) pulled)))
                      ports-out (concat (map #(vector [] %) initial-dtypes)
                                        (mapcat #(repeat stride [(if (= :none extent) [] [extent]) (dtype (operands %))]) elements))
                      gradients (when (seq ports-out)
                                  (emit! ports-out
                                         (if (empty? initial)
                                           (list 'map (ir/line-attrs extent) sources lambda)
                                           (list (if (seq elements) 'scan 'reduce)
                                                 (ir/line-attrs extent {:order (if (= order :left) :right :left) :identities initial :dtypes initial-dtypes})
                                                 sources lambda))))]
                  (doseq [[i dx] (map vector ports (partition stride gradients))
                          :when (or (active-params i) (and (< i k) (live i)))]
                    (let [x (operands i)] (add! x (if (some #{i} elements) (whole x extent (vec dx)) (vec dx)))))
                  (save-carries equation missing extra))))]
      (let [forward (reverse (mapv transpose (rseq body)))
            outputs (into outs (map #(bar % (@bars %))) wrt)
            equations (into (vec forward) @reverse-body)
            facts (cond-> {:values @types :inputs (into inputs seeds) :effects #{}
                           :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
                    (seq sizes) (assoc :sizes sizes)
                    (:where program-facts) (assoc :where (:where program-facts)))]
        (ir/validate! (list 'soac-program facts equations outputs))))))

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
     (joint program wrt))))

(defn- subprogram [facts inputs body outputs needed]
  ;; Keep the size parameters this partition mentions, and those `needed`. One that no
  ;; partition input fixes is a free size, supplied by the caller.
  (let [ids (into inputs (mapcat #(nth % 2)) body)
        values (select-keys (:values facts) ids)
        used (set (concat needed (mapcat :shape (vals values)) (mapcat (fn [[_ _ _ [_ attrs]]] (map second (ir/axes-of attrs))) body)))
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
