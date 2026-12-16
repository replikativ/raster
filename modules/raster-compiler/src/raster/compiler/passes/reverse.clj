(ns raster.compiler.passes.reverse
  "Seeded reverse AD. A step pullback is a scalar SSA region. A recurrent
  pullback is an ordinary scan in the opposite direction."
  (:require [raster.compiler.ir.ordered :as ir]))

(defn- names [prefix n] (mapv #(symbol (str prefix %)) (range n)))

(defn- slice
  "Keep only bindings reaching the requested results, in evaluation order."
  [locals results]
  (reduce (fn [[needed kept] [_ id _ [_ a b] :as binding]]
            (if (needed id)
              [(conj needed a b) (conj kept binding)]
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

(defn- pull-region [lambda k live]
  (let [params (names "p" (count (second lambda)))
        locals (volatile! [])
        bind (fn [op x y]
               (let [id (symbol (str "v" (count @locals)))]
                 (vswap! locals conj (list 'let-value id :double (list op x y)))
                 id))
        times (partial bind 'raster.numeric/*)
        plus (partial bind 'raster.numeric/+)
        results (ir/region lambda params {:plus plus :times times})
        seeds (names "d" (count results))
        contribute (fn [env x dz]
                     (if (symbol? x)
                       (assoc env x (if-let [old (env x)] (plus old dz) dz))
                       env))
        ;; Snapshot the primal spine before appending adjoint bindings.
        primal @locals
        active (active-results primal params results k live)
        initial (reduce (fn [env i] (contribute env (results i) (seeds i))) {} (sort active))
        adjoints (reduce (fn [env [_ id _ [op x y]]]
                           (if-let [dz (env id)]
                             (case op
                               raster.numeric/+ (-> env (contribute x dz) (contribute y dz))
                               raster.numeric/* (-> env (contribute x (times dz y))
                                                    (contribute y (times dz x))))
                             env))
                         initial (rseq primal))
        outputs (mapv #(get adjoints % 0.0) params)
        [needed kept] (slice @locals outputs)
        reads (vec (keep-indexed #(when (needed %2) %1) params))
        row-seeds (filterv active (range k (count seeds)))
        arguments (into (subvec seeds 0 k) (map seeds row-seeds))]
    {:reads reads :accumulators (subvec seeds 0 k) :row-seeds row-seeds
     :active-params (set (keep-indexed #(when (contains? adjoints %2) %1) params))
     :lambda (list 'lambda (into arguments (map params reads)) (list 'region (vec kept) outputs))}))

(defn- save-carries [[_ id results [_ attrs arrays _ [_ params [_ locals row]]] :as eq] ports ids]
  (if (empty? ports) eq
      (list '= id (into results ids)
            (list 'scan attrs arrays []
                  (list 'lambda params (list 'region locals (into row (map params ports))))))))

(defn- pointwise [shape args result]
  (list (if (seq shape) 'map 'scalar) {:index 'i :extent (or (first shape) 1)}
        args [] (list 'lambda (names "x" (count args)) (list 'region [] [result]))))

(defn vjp
  "Return a checked joint program. Inputs are primals then one seed per
  output position. Outputs are primals then cotangents in input order."
  [program]
  (let [[_ {:keys [values inputs]} body outs] (ir/validate! program)
        reserved (into (set (keys values)) (map second body))
        counter (volatile! -1)
        fresh (fn [] (loop [] (let [x (symbol (str "r" (vswap! counter inc)))]
                                (if (reserved x) (recur) x))))
        types (volatile! values)
        shape #(:shape (values %))
        value! (fn [dims]
                 (let [id (fresh)]
                   (vswap! types assoc id {:kind :tensor :dtype :double :shape dims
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
               (when (symbol? x)
                 (let [dims (shape x)
                       total (if-let [old (@bars x)]
                               (first (emit! [dims] (pointwise dims [old dx] '(raster.numeric/+ x0 x1))))
                               dx)]
                   (vswap! bars assoc x total))))
        bar (fn [x] (or (@bars x) (first (emit! [(shape x)] (pointwise (shape x) [] 0.0)))))]
    (doseq [[x seed] (map vector outs seeds)] (add! x seed))
    (letfn [(transpose [[_ _ results [kind attrs arrays _ f] :as equation]]
              (if-not (some @bars results) equation
                (let [{:keys [extent identities order]} attrs
                      k (count identities)
                      live (set (keep-indexed #(when (@bars %2) %1) results))
                      {:keys [reads accumulators lambda row-seeds active-params]} (pull-region f k live)
                      saved (vec (take-while #(< % k) reads))
                      ;; An existing scan row may already expose the exact
                      ;; incoming carry. Reuse only that lexical reference.
                      [_ params [_ _ row]] f
                      existing (zipmap (drop k row) (drop k results))
                      missing (filterv #(not (existing (params %))) saved)
                      extra (mapv (fn [_] (value! [extent])) missing)
                      lookup (merge existing (zipmap (map params missing) extra))
                      tape (mapv #(lookup (params %)) saved)
                      initial (mapv #(get @bars % 0.0) (take k results))
                      ports (into (mapv #(@bars (results %)) row-seeds)
                                  (concat tape (map #(arrays (- % k)) (drop (count saved) reads))))
                      op (if (zero? k) kind 'scan)
                      attrs (cond-> {:index 'i :extent extent}
                              (pos? k) (assoc :order (if (= order :left) :right :left)
                                              :identities initial :accumulators accumulators
                                              :dtypes (:dtypes attrs)))
                      shapes (concat (repeat k []) (map shape arrays))
                      gradients (when (seq shapes)
                                  (emit! shapes (list op attrs ports [] lambda)))]
                  (doseq [[i x dx] (map vector (range) (concat identities arrays) gradients)
                          :when (or (active-params i) (and (< i k) (live i)))]
                    (add! x dx))
                  (save-carries equation missing extra))))]
      (let [forward (reverse (mapv transpose (rseq body)))
            outputs (into outs (map bar inputs))
            equations (into (vec forward) @reverse-body)
            facts {:values @types :inputs (into inputs seeds) :effects #{}
                   :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}]
        (ir/validate! (list 'soac-program facts equations outputs))))))
