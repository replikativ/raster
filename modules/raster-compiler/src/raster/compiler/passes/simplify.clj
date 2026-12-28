(ns raster.compiler.passes.simplify
  "Remove from an ordered program what is known or read by nobody. A carry that
  each step gives on as it got it is its initial value, so its loop does not
  wait for it: a fold whose carries all are such is a map. A result that is a
  literal, or a scalar the loop reads, is replaced where it is read. A choice
  by a literal flag is its arm.

  No operation is computed, reordered or taken for another, so every number
  that remains has the bits it had. The names of rows stay."
  (:require [raster.compiler.ir.ordered :as ir]))

(defn- same?
  "One number with one sign: 0.0 and -0.0 are two."
  [a b]
  (or (and (symbol? a) (= a b)) (and (not (symbol? a)) (.equals ^Object a b))))

(defn- inline-region
  "The locals and the results of a lambda over the atoms `args`: names or literals."
  [lambda dtypes args fresh]
  (let [locals (volatile! [])
        bind (fn [dtype op & xs]
               (let [x (fresh)] (vswap! locals conj (list 'let-value x dtype (apply list op xs))) x))
        results (ir/region lambda dtypes args
                           {:apply (fn [op xs dtype] (apply bind dtype op xs))
                            :compare (fn [op xs _] (apply list op xs))
                            :convert (fn [attrs x] (bind (:to attrs) 'convert attrs x))
                            :select (fn [flag yes no dtype]
                                      (cond (ir/literal? flag) (if (zero? flag) no yes)
                                            (same? yes no) yes
                                            :else (bind dtype 'select flag yes no)))})]
    [@locals results]))

(defn- names-in [x] (filter symbol? (tree-seq seq? seq x)))

(defn- forward
  "The equation with what is known put in, and what is known of its results.
  `known` maps a value to the literal or the scalar that each of its elements is."
  [values {:keys [known] :as state} [tag id results [kind attrs arrays captures lambda] :as eq]]
  (if (ir/indexed-op? kind)
    (update state :body conj eq)
    (let [resolve #(if (symbol? %) (known % %) %)
          identities (mapv resolve (:identities attrs))
          k (count identities)
          dtypes (ir/parameter-dtypes values eq)
          scalar? (= 'scalar kind)
          ;; Every operand but an array that stands as it is, is one atom.
          operands (mapv resolve (into arrays captures))
          element? (if scalar? #{} (into #{} (filter (set arrays)) operands))
          step (fn [fixed]
                 (let [n (volatile! -1)
                       fresh #(symbol (str "s" (vswap! n inc)))
                       carries (mapv (fn [i] (when-not (contains? fixed i) (fresh))) (range k))
                       atoms (into (vec (vals fixed)) operands)
                       ports (vec (concat (filter element? (distinct atoms)) (remove element? (filter symbol? (distinct atoms)))))
                       param (zipmap ports (repeatedly fresh))
                       at #(if (symbol? %) (param %) %)
                       args (into (mapv (fn [i c] (or c (at (fixed i)))) (range) carries) (map at) operands)
                       [locals outs] (inline-region lambda dtypes args fresh)
                       still (for [i (range k) :when (carries i)
                                   :let [x (outs i) init (identities i)]
                                   :when (or (= x (carries i)) (if (symbol? init) (and (param init) (= x (param init))) (same? x init)))]
                               [i init])]
                   (if (seq still)
                     (recur (into fixed still))
                     {:fixed fixed :carries carries :ports ports :param param :locals locals :outs outs})))
          {:keys [fixed carries ports param locals outs]} (step (sorted-map))
          moving (filterv carries (range k))
          operand (into {} (for [p ports :when (not (element? p))] [(param p) p]))
          facts (into {} (for [[i r] (map-indexed vector results)
                               :let [x (outs i)
                                     v (cond (contains? fixed i) (fixed i)
                                             (< i k) nil
                                             (ir/literal? x) x
                                             :else (operand x))]
                               :when (some? v)]
                           [r v]))
          ;; A number that is known has no equation; a row keeps its own.
          kept (into moving (remove #(and scalar? (facts (results %)))) (range k (count results)))
          pick #(mapv % kept)]
      (-> state
          (update :known into facts)
          (update :body conj
                  (when (seq kept)
                    (list tag id (pick results)
                          (list (cond scalar? kind (empty? moving) 'map :else 'scan)
                                (cond-> {:index 'i :extent (:extent attrs)}
                                  (seq moving) (assoc :order (:order attrs) :accumulators (mapv carries moving)
                                                      :identities (mapv identities moving) :dtypes (mapv (vec (:dtypes attrs)) moving)))
                                (if scalar? ports (filterv element? ports))
                                (if scalar? [] (vec (remove element? ports)))
                                (list 'lambda (into (mapv carries moving) (map param) ports)
                                      (list 'region locals (pick outs)))))))))))

(defn- slice
  "The locals that the terms `xs` need, and every name they read."
  [locals xs]
  (reduce (fn [[needed kept] [_ x _ expr :as local]]
            (if (needed x) [(into needed (names-in expr)) (cons local kept)] [needed kept]))
          [(into #{} (mapcat names-in) xs) ()] (rseq locals)))

(defn- checking
  "The equations that are the first to read an array by its indices. One of them
  refuses an index that is out of range, also when nobody reads what it gives."
  [body]
  (:ids (reduce (fn [{:keys [seen] :as state} [_ id _ [kind {:keys [groups]} [_ indices]]]]
                  (if (and (ir/indexed-op? kind) (not (seen [indices groups])))
                    (-> state (update :seen conj [indices groups]) (update :ids conj id))
                    state))
                {:seen #{} :ids #{}} body)))

(defn- backward
  "The equation without the results, carries and operands that nobody reads."
  [checks {:keys [needed] :as state} [tag id results [kind attrs arrays captures lambda] :as eq]]
  (cond
    (and (not-any? needed results) (not (checks id))) state
    (ir/indexed-op? kind) (-> state (update :body conj eq) (update :needed into (ir/operands eq)))
    :else
    (let [k (count (:identities attrs))
          [_ params [_ locals outs]] lambda
          ;; A carry is read by its own next value alone, or by more.
          live (loop [live (set (filter (comp needed results) (range (count results))))]
                 (let [[used] (slice locals (map outs live))
                       more (into live (filter #(used (params %))) (range k))]
                   (if (= live more) live (recur more))))
          [used locals] (slice locals (map outs live))
          kept (vec (sort live)), moving (filterv #(< % k) kept)
          split (+ k (count arrays))
          ports (fn [ids lo] (keep-indexed (fn [i x] (when (used (params (+ lo i))) [x (params (+ lo i))])) ids))
          elements (ports arrays k), scalars (ports captures split)
          pick #(mapv (vec %) moving)
          rows? (< (count moving) (count kept))
          attrs (if (seq moving)
                  (merge attrs {:accumulators (pick params) :identities (pick (:identities attrs)) :dtypes (pick (:dtypes attrs))})
                  (dissoc attrs :accumulators :identities :dtypes :order))
          eq (list tag id (mapv results kept)
                   (list (cond (= 'scalar kind) kind (empty? moving) 'map (and (not rows?) (= :left (:order attrs))) 'reduce :else 'scan)
                         attrs (mapv first elements) (mapv first scalars)
                         (list 'lambda (-> (pick params) (into (map second) elements) (into (map second) scalars))
                               (list 'region (vec locals) (mapv outs kept)))))]
      (-> state (update :body conj eq) (update :needed into (ir/operands eq))))))

(defn simplify
  "The program with the same inputs and as many outputs, each with its value. An
  output that is another value by now is named by it."
  [[tag {:keys [values inputs sizes destinations] :as facts} body outputs :as program]]
  (ir/validate! program)
  (let [{:keys [known body]} (reduce (partial forward values) {:known {} :body []} body)
        ;; A literal that is an output has to be computed by an equation.
        array? #(seq (:shape (values %)))
        outputs (mapv #(if (or (array? %) (not (symbol? (known % %)))) % (known % %)) outputs)
        literals (distinct (filter #(and (known %) (not (array? %))) outputs))
        taken (into (set (keys values)) (concat sizes (keep second body)))
        ids (remove taken (map #(symbol (str "constant" %)) (range)))
        body (into (vec (remove nil? body))
                   (map (fn [id x] (list '= id [x] (list 'scalar {:index 'i :extent 1} [] []
                                                         (list 'lambda [] (list 'region [] [(known x)])))))
                        ids literals))
        {:keys [body]} (reduce (partial backward (checking body)) {:needed (into (set outputs) (keys destinations)) :body ()} (rseq body))
        writes (fn [results] (into #{} (keep #(some->> (get destinations %) (vector :write))) results))]
    (ir/validate!
     (list tag (assoc facts
                      :values (into (select-keys values (into (set inputs) (mapcat #(nth % 2)) body))
                                    (select-keys (ir/index-values values) (mapcat ir/operands body)))
                      :equations (into {} (map (fn [[_ id results]] [id {:effects (writes results) :aliases {}}])) body))
           (vec body) outputs))))
