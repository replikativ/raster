(ns raster.compiler.passes.forward
  "Source-to-source JVP on closed ordered TypedSOAC. Differentiate every
  floating input. Input and output ports are primals followed by tangents. A
  position has no tangent."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.rewrite :as rewrite]
            [raster.compiler.passes.derivative :as derivative]))

;; A region tangent is nil (absent), [dx] (present) or [dx flag]. A flag
;; belongs to the primal's carrier. A port with no flag materializes absence
;; as +0, but a fold step must also tell the next step which terms exist.
(defn- presence [literal [dx flag]]
  (or flag (literal (if dx 1 0))))

(defn- choose [{:keys [bind literal]} test [x mx :as a] [y my :as b]]
  (when (or x y)
    ;; The number under an absent flag is immaterial until the port.
    (let [v (if (and x y) (bind 'select test x y) (or x y))]
      (if (and x y (= mx my))
        (cond-> [v] mx (conj mx))
        [v (bind 'select test (presence literal a) (presence literal b))]))))

(defn- push [context op args tangents result]
  ;; Specialize only this operation's rule, never the whole step. All rules
  ;; today have at most two operands. Bound the cases even for extensions.
  (let [{:keys [jvp]} (derivative/rule! op)
        flags (distinct (keep second tangents))]
    (when (> (count flags) 2)
      (throw (ex-info "Too many independent optional operands" {:declined :derivative :op op})))
    (letfn [(emit [[flag & more] ds]
              (if flag
                (choose context flag (emit more ds)
                        (emit more (mapv #(when (not= flag (second %1)) %2) tangents ds)))
                (when (some some? ds) [(jvp context args ds result)])))]
      (emit flags (mapv first tangents)))))

(defn- ports
  "Primals, then tangents, then flags. Used for both sides of every binding."
  [pairs]
  (into (into (mapv first pairs) (keep (comp first second)) pairs) (keep (comp second second)) pairs))

(defn- lift-region [types lambda widths n]
  ;; Rebind the entire lexical scope. Never derive a name from a user name.
  (let [counter (volatile! -1)
        fresh (fn [] (symbol (str "s" (vswap! counter inc))))
        locals (volatile! [])
        ;; Every local has the carrier of the binding it differentiates.
        bind (fn [dtype op & args]
               (let [name (fresh)]
                 (vswap! locals conj (list 'let-value name dtype (apply list op args)))
                 name))
        context (fn [dtype] {:bind (partial bind dtype) :literal (partial ir/literal dtype)})
        algebra {:select (fn [[flag _] [a da] [b db] dtype]
                           [(bind dtype 'select flag a b) (choose (context dtype) flag da db)])
                 :compare (fn [op pairs _] [(apply list op (map first pairs)) nil])
                 :convert (fn [{:keys [to] :as attrs} [x dx]]
                            [(bind to 'convert attrs x) (when dx (mapv #(bind to 'convert attrs %) dx))])
                 :constant (fn [x] [x nil])
                 :apply (fn [op pairs dtype]
                          (let [ctx (context dtype)
                                args (mapv first pairs)
                                tangents (mapv second pairs)
                                result (apply bind dtype op args)]
                            [result (if (derivative/choice? op)
                                      (when (some some? tangents)
                                        (choose ctx (derivative/first? ctx op args) (tangents 0) (tangents 1)))
                                      (push ctx op args tangents result))]))}
        pairs (mapv (fn [width] [(fresh) (when (pos? width) (vec (repeatedly width fresh)))]) widths)
        results (ir/region lambda types pairs algebra)
        ;; A constant carried out still has a numeric result port. Reserve
        ;; its incoming slot, unused by the step.
        params (mapv (fn [i [x d :as pair]]
                       (if (and (< i n) (ir/floating (types i)) (nil? d)) [x [(fresh)]] pair))
                     (range) pairs)]
    {:params params :locals locals :bind bind :results results}))

(defn- settle
  "The width of a tangent port is 0 for absent, 1 for present and 2 for
  conditional. A carry needs a flag if its presence can change. A change
  widens to conditional, never back, including for coupled carries."
  [types lambda starts reads]
  (let [fixed (mapv count reads)]
    (loop [widths (mapv count starts)]
      (let [region (lift-region types lambda (into widths fixed) (count starts))
            next-widths (mapv (fn [width [_ d]] (if (= width (count d)) width 2)) widths (:results region))]
        (if (= next-widths widths) (assoc region :widths widths) (recur next-widths))))))

(defn- write-ports
  "Every floating result has a numeric tangent port. A carry also has a
  flag if its activity can vary over the fold. Starts have already been
  zero-filled by the equation that produced them."
  [bind dtype width [v m :as d]]
  (when (ir/floating dtype)
    (let [literal (partial ir/literal dtype)]
      (cond-> [(if (and bind m) (bind dtype 'select m v (literal 0)) (or v (literal 0)))]
        (= 2 width) (conj (presence literal d))))))

(defn- initial-ports [{:keys [identities dtypes] :as attrs} widths starts]
  (if (empty? starts)
    attrs
    (let [initial (mapv (fn [x t w d] [x (write-ports nil t w d)]) identities dtypes widths starts)]
      (assoc attrs :identities (ports initial)
             :dtypes (ports (map (fn [[_ d] t] [t (repeat (count d) t)]) initial dtypes))))))

(defn- scatter!
  "A scatter has one result. A second scatter counts present contributions
  at each destination, so untouched elements are absent. A nonzero count
  stands for true, also when several points reach the same place."
  [emit! attrs reads [_ params [_ locals outputs]] results]
  (doseq [[id term] (map vector (next results) (next outputs))]
    (let [[needed kept] (rewrite/slice locals [term])
          used (filter (comp needed first) (map vector params reads))]
      (emit! [id] (list 'scatter-add attrs (mapv second used)
                        (list 'lambda (mapv first used) (list 'region (vec kept) [term])))))))

(defn jvp [program]
  (let [[_ {:keys [inputs values] :as facts} body outs] (ir/validate! program)
        _ (when (:destinations facts)
            (throw (ex-info "JVP of a program with declared writes" {:declined :destination})))
        sizes (ir/sizes program)
        names (concat inputs (mapcat #(nth % 2) body))
        reserved (into (into (set names) sizes) (keys (:equations facts)))
        available (remove reserved (map #(symbol (str "t" %)) (range)))
        real (ir/differentiable-inputs facts)
        dtype (comp :dtype values)
        tangent (zipmap (filter (comp ir/floating dtype) names) available)
        spare (volatile! (drop (count tangent) available))
        fresh (fn [] (let [id (first @spare)] (vswap! spare rest) id))
        flags (volatile! {})
        flag! (fn [x] (let [m (fresh)] (vswap! flags assoc m (values x)) m))
        used (set (mapcat ir/operands body))
        ;; Internal readers distinguish a missing derivative from a zero.
        ;; Only the public tangent ports always have a number.
        dual (volatile! (into {} (map #(vector % [(tangent %)])) real))
        both (fn [ids] (into ids (keep tangent) ids))
        equations (volatile! [])
        emit! (fn [ys op] (vswap! equations conj (list '= (fresh) ys op)))
        ;; A read with a literal fallback needs the same fallback on the
        ;; flag. Where no flag exists, use a shared tensor of ones.
        ones! (memoize (fn [port]
                         (let [m (fresh) {:keys [shape dtype]} port]
                           (vswap! flags assoc m port)
                           (emit! [m] (list 'map {:axes (mapv (fn [d] [(fresh) d]) shape)} []
                                            (list 'lambda [] (list 'region [] [(ir/literal dtype 1)]))))
                           m)))
        read! (fn [axes r]
                (when (vector? r)
                  (let [[x at outside] r]
                    (when-let [[dx m :as d] (@dual x)]
                      (if (and outside (not (rewrite/inside? values (:where facts) axes r)))
                        (mapv (fn [v] [v at (ir/literal (dtype x) 0)]) [dx (or m (ones! (values x)))])
                        (mapv (fn [v] [v at]) d))))))
        lift! (fn [[_ id results [kind attrs reads lambda] :as eq]]
                (let [scatter? (= kind 'scatter-add)
                      starts (mapv @dual (:identities attrs))
                      n (count starts)
                      sources (mapv (partial read! (ir/axes-of attrs)) reads)
                      {:keys [params locals bind widths] terms :results}
                      (settle (ir/parameter-dtypes values eq) lambda starts sources)
                      ;; For a scatter a statically present contribution can
                      ;; still miss the destination. A count supplies its flag.
                      out (mapv (fn [i y [x d]]
                                  (let [width (cond (< i n) (widths i)
                                                    (not (used y)) (min 1 (count d))
                                                    (and scatter? d) 2
                                                    :else (count d))
                                        port (write-ports bind (dtype y) width d)
                                        ids (when port (cond-> [(tangent y)] (= width 2) (conj (flag! y))))]
                                    (when (pos? width) (vswap! dual assoc y ids))
                                    [[y ids] [x port]]))
                                (range) results terms)
                      ordered (fn [xs] (into (ports (take n xs)) (ports (drop n xs))))
                      names (ordered (map first out))
                      f (list 'lambda (ordered params) (list 'region @locals (ordered (map second out))))
                      reads (ports (map vector reads sources))
                      attributes (initial-ports attrs widths starts)]
                  (if scatter?
                    (do (vswap! equations conj eq) (scatter! emit! attrs reads f names))
                    (vswap! equations conj (list '= id names (list kind attributes reads f))))))
        _ (run! lift! body)
        equations @equations
        ;; Transformation evidence from a prior optimizer belongs to its
        ;; original equations. Publish only facts justified by this pass.
        fresh-facts (cond-> {:inputs (into inputs (map tangent real)) :effects #{}
                     :values (into (into values @flags) (for [[id t] tangent] [t (values id)]))
                     :equations (zipmap (map second equations)
                                        (repeat {:effects #{} :aliases {} :provenance {} :attributes {}}))
                     :provenance {} :attributes {} :diagnostics []}
                      (seq sizes) (assoc :sizes sizes)
                      (:where facts) (assoc :where (:where facts)))]
    (ir/validate! (list 'soac-program fresh-facts equations (both outs)))))
