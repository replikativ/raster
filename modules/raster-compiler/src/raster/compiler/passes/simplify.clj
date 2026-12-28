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

(defn- resolved
  "A read, or the atom that it is known to be. A read that checks an index or that
  says what is outside stays."
  [known r]
  (if (vector? r)
    (let [[x at & outside] r v (known x)]
      (cond (or (nil? v) outside (some (comp seq ir/tables) at)) r
            (symbol? v) [v []]
            :else v))
    r))

(defn- read-key
  "What two reads share when they give the same element: the numbers outside may differ in their sign alone."
  [r]
  (if (and (vector? r) (= 3 (count r))) (update r 2 str) r))

(defn- without-repeats [reads]
  (second (reduce (fn [[seen kept] r] (let [k (read-key r)] (if (seen k) [seen kept] [(conj seen k) (conj kept r)]))) [#{} []] reads)))

(defn- forward
  "The equation with what is known put in, and what is known of its results.
  `known` maps a value to the literal or the scalar that each of its elements is."
  [values {:keys [known] :as state} [tag id results [kind attrs reads lambda] :as eq]]
  (let [identities (mapv #(if (symbol? %) (known % %) %) (:identities attrs))
        k (count identities)
        dtypes (ir/parameter-dtypes values eq)
        ;; Every operand but an array that stands as it is, is one atom.
        operands (mapv (partial resolved known) reads)
        as-read #(if (symbol? %) [% []] %)
        ;; A fold for each point of other axes gives a row of a carry, which has no equation of its own.
        number? #(= [] (:shape (values %)))
        step (fn [fixed]
               (let [n (volatile! -1)
                     fresh #(symbol (str "s" (vswap! n inc)))
                     carries (mapv (fn [i] (when-not (contains? fixed i) (fresh))) (range k))
                     atoms (into (mapv as-read (vals fixed)) operands)
                     ports (vec (sort-by ir/rank-zero? (filter #(or (vector? %) (not (ir/literal? %))) (without-repeats atoms))))
                     param (comp (zipmap (map read-key ports) (repeatedly fresh)) read-key)
                     at #(or (param %) %)
                     args (into (mapv (fn [i c] (or c (at (as-read (fixed i))))) (range) carries) (map at) operands)
                     [locals outs] (inline-region lambda dtypes args fresh)
                     still (for [i (range k) :when (and (carries i) (number? (results i)))
                                 :let [x (outs i) init (identities i)]
                                 :when (or (= x (carries i)) (if (symbol? init) (and (param [init []]) (= x (param [init []]))) (same? x init)))]
                             [i init])]
                 (if (seq still)
                   (recur (into fixed still))
                   {:fixed fixed :carries carries :ports ports :param param :locals locals :outs outs})))
        {:keys [fixed carries ports param locals outs]} (step (sorted-map))
        moving (filterv carries (range k))
        operand (into {} (for [p ports :when (ir/rank-zero? p)] [(param p) (first p)]))
        facts (into {} (for [[i r] (map-indexed vector results)
                             :let [x (outs i)
                                   v (cond (= 'scatter-add kind) nil
                                           (contains? fixed i) (fixed i)
                                           (< i k) nil
                                           (ir/literal? x) x
                                           :else (operand x))]
                             :when (some? v)]
                         [r v]))
        ;; A number that is known has no equation; a row keeps its own.
        ;; One that checks an index stays for that, as a fold of what it began with if all its carries are fixed.
        rows (range k (count results))
        left (into moving (remove #(let [r (results %)] (and (number? r) (facts r)))) rows)
        for-checks? (and (empty? left) (ir/checks-index? eq))
        kept (if for-checks? (vec rows) left)
        pick #(mapv % kept)]
    (-> state
        (update :known into facts)
        (update :body conj
                (cond
                  (and for-checks? (pos? k))
                  (let [names (mapv #(symbol (str "s" %)) (range (+ k (count ports)))) carries (subvec names 0 k)]
                    (list tag id results (list kind (assoc attrs :identities identities) ports (list 'lambda names (list 'region [] carries)))))
                  (seq kept)
                  (list tag id (pick results)
                        (list (if (or (seq moving) (= 'scatter-add kind)) kind 'map)
                              (cond (seq moving) (assoc attrs :identities (mapv identities moving) :dtypes (mapv (vec (:dtypes attrs)) moving))
                                    (seq fixed) {:axes (ir/axes-of attrs)}
                                    :else attrs)
                              ports
                              (list 'lambda (into (mapv carries moving) (map param) ports)
                                    (list 'region locals (pick outs))))))))))

(defn- slice
  "The locals that the terms `xs` need, and every name they read."
  [locals xs]
  (reduce (fn [[needed kept] [_ x _ expr :as local]]
            (if (needed x) [(into needed (names-in expr)) (cons local kept)] [needed kept]))
          [(into #{} (mapcat names-in) xs) ()] (rseq locals)))

(defn- checks
  "What a table gives in an equation and what is checked of it when it is computed: each index
  expression with its scope and the extent of its axis, and each number of a table, which has to
  have the size of a place (:small) also where a read says what is outside."
  [values [_ _ [result] [_ {:keys [to] :as attrs} reads]]]
  (let [axes (ir/axes-of attrs)
        ;; The axes by their places, as their names are the equation's own.
        named (into {} (map-indexed (fn [i [a]] [a [i]])) axes)
        scope (mapv second axes)]
    (letfn [(check [e what] [scope (ir/map-index identity #(get named % %) e) what])
            (of [e] (cond (not (seq? e)) []
                          (= 'at (first e)) (let [[_ table at] e] (cons (check e :small) (places table at)))
                          :else (mapcat of (rest e))))
            (places [x at]
              (concat (mapcat of at)
                      (for [[e d] (map vector at (:shape (values x))) :when (seq (ir/tables e))] (check e d))))]
      {:reads (mapv #(set (cond (not (vector? %)) (of %)
                                (= 3 (count %)) (mapcat of (second %))
                                :else (places (first %) (second %)))) reads)
       :to (set (when to (places result to)))})))

(defn- checking
  "What each equation is the first to check: the numbers of its reads and :to.
  It refuses an index that is out of range, also when nobody reads what it gives."
  [values body]
  (:first (reduce (fn [state [_ id :as eq]]
                    (let [{:keys [reads to]} (checks values eq)]
                      (reduce (fn [{:keys [seen] :as state} [k found]]
                                (if (every? seen found) state
                                    (-> state (update :seen into found) (update-in [:first id] (fnil conj #{}) k))))
                              state (conj (vec (map-indexed vector reads)) [:to to]))))
                  {:seen #{} :first {}} body)))

(defn- backward
  "The equation without the results, carries and operands that nobody reads."
  [first-checks {:keys [needed] :as state} [tag id results [kind attrs reads lambda] :as eq]]
  (let [checked (get first-checks id #{})]
    (if (and (not-any? needed results) (empty? checked))
      state
      (let [k (count (:identities attrs))
            [_ params [_ locals outs]] lambda
            wanted (set (filter (comp needed results) (range (count results))))
            ;; A carry is read by its own next value alone, or by more.
            live (loop [live (if (seq wanted) wanted #{(dec (count results))})]
                   (let [[used] (slice locals (map outs live))
                         more (into live (filter #(used (params %))) (range k))]
                     (if (= live more) live (recur more))))
            [used locals] (slice locals (map outs live))
            kept (vec (sort live)), moving (filterv #(< % k) kept)
            ports (keep-indexed (fn [i r] (let [p (params (+ k i))] (when (or (used p) (checked i)) [r p]))) reads)
            pick #(mapv (vec %) moving)
            attrs (cond (seq moving) (merge attrs {:identities (pick (:identities attrs)) :dtypes (pick (:dtypes attrs))})
                        (pos? k) {:axes (ir/axes-of attrs)}
                        :else attrs)
            eq (list tag id (mapv results kept)
                     (list (cond (zero? k) kind (empty? moving) 'map (< (count moving) (count kept)) 'scan :else 'reduce)
                           attrs (mapv first ports)
                           (list 'lambda (into (pick params) (map second) ports)
                                 (list 'region (vec locals) (mapv outs kept)))))]
        (-> state (update :body conj eq) (update :needed into (ir/operands eq)))))))

(defn simplify
  "The program with the same inputs and as many outputs, each with its value. An
  output that is another value by now is named by it."
  [[tag {:keys [values inputs sizes destinations] :as facts} body outputs :as program]]
  (ir/validate! program)
  (let [{:keys [known body]} (reduce (partial forward values) {:known {} :body []} body)
        ;; A literal that is an output has to be computed by an equation.
        array? #(seq (:shape (values %)))
        outputs (mapv #(if (or (array? %) (not (symbol? (known % %)))) % (known % %)) outputs)
        made (into #{} (mapcat #(nth % 2)) body)
        literals (distinct (filter #(and (known %) (not (array? %)) (not (made %))) outputs))
        taken (into (set (keys values)) (concat sizes (keep second body)))
        ids (remove taken (map #(symbol (str "constant" %)) (range)))
        body (into (vec (remove nil? body))
                   (map (fn [id x] (list '= id [x] (list 'map {:axes []} []
                                                         (list 'lambda [] (list 'region [] [(known x)])))))
                        ids literals))
        {:keys [body]} (reduce (partial backward (checking values body)) {:needed (into (set outputs) (keys destinations)) :body ()} (rseq body))
        writes (fn [results] (into #{} (keep #(some->> (get destinations %) (vector :write))) results))]
    (ir/validate!
     (list tag (assoc facts
                      :values (select-keys values (into (set inputs) (mapcat #(nth % 2)) body))
                      :equations (into {} (map (fn [[_ id results]] [id {:effects (writes results) :aliases {}}])) body))
           (vec body) outputs))))
