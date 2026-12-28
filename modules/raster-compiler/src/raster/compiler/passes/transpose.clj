(ns raster.compiler.passes.transpose
  "The pullback of an equation over any axes, from that of one point.

  At a point, the region has a cotangent for each number that it reads. It belongs to the element that was read there, so
  the cotangent of an operand is, for each of its elements, the sum over all points that read it. `inverse`
  finds these from the index map of the read: a place [i l] of a product over i, j and l is read at each j, which gives a fold
  over j, and [(+ i 1) j] at one point, which gives a map again, a stencil for a stencil. Where the
  points are not found so, as with a table or a stride, the sum is a `scatter-add` with the same index map.

  A cotangent is [value], or [value flag] with a flag of 0 where it is absent. The flag is an array like the value, or one number
  for the whole array. See `raster.compiler.passes.reverse` for what absence means.

  The points that read an element add up in ascending order of the axes that its place leaves free, for a fold too, so that its pullback can
  run in the loop of the fold. Only a recurrence goes from its end. The reads of one equation add up before those of others."
  (:require [clojure.walk :as walk]
            [raster.compiler.ir.affine :as affine]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.derivative :as derivative]))

(defn names [prefix n] (mapv #(symbol (str prefix %)) (range n)))

;; A cotangent and its presence flag have the carrier of their primal.
(defn zero [dtype] (ir/literal dtype 0))
(defn one [dtype] (ir/literal dtype 1))
(defn nothing "The neutral element of +, also for -0." [dtype] (ir/literal dtype -0.0))

(def either "The flag of a sum: one of its parts is present." 'raster.numeric/max)

(defn slice
  "Keep only bindings reaching the requested results, in evaluation order."
  [locals results]
  (reduce (fn [[needed kept] [_ id _ [_ & args] :as binding]]
            (if (needed id)
              [(into needed (tree-seq seq? seq args)) (conj kept binding)]
              [needed kept]))
          [(set results) ()] (rseq locals)))

(defn add-bars
  "The sum of two cotangents, each [value] when present, or [value flag] otherwise. Parts under one flag are absent together, and
  their sum is then not read."
  [dtype bind [a ma] [b mb]]
  (if (and ma (= ma mb))
    [(bind dtype scalar-op/accumulation a b) ma]
    (let [part (fn [x flag] (if flag (bind dtype 'select flag x (nothing dtype)) x))
          value (bind dtype scalar-op/accumulation (part a ma) (part b mb))]
      (if (and ma mb) [value (bind dtype either ma mb)] [value]))))

(defn transpose-binding [bind contribute env [_ id d [op & args]]]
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

(defn known-rows
  "The locals that a pullback can read from the rows its equation emitted, {local
  row}: each whose value costs a call of a mathematical function. A cheaper one is
  computed again, which keeps no array for it."
  [primal results k]
  (into {} (for [[i x] (map-indexed vector results)
                 :when (and (<= k i) (some #(= x (second %)) primal)
                            (some (fn [[_ _ _ [op]]] (scalar-op/library-call? op)) (second (slice primal [x]))))]
             [x i])))

;; ================================================================
;; One point
;; ================================================================

(defn opened
  "A region as single operations over the parameters p0, p1 …: its `:locals` and `:results`. `:bind` appends another one, and
  `:dtype-of` gives the carrier of a name."
  [types lambda]
  (let [params (names "p" (count types))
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
                            :convert (fn [attrs x] (bind (:to attrs) 'convert attrs x))})]
    {:params params :results results :primal @locals :locals locals :bind bind :dtype-of #(@carrier %)}))

(defn active-results
  "A dependency on a carry parameter makes the corresponding result
  active on the preceding iteration. Close this relation over the loop. A
  position is read and has no cotangent."
  [types primal params results k live]
  (loop [active live]
    (let [[needed] (slice primal (map results active))
          more (into active (filter #(and (ir/floating (types %)) (needed (params %)))) (range k))]
      (if (= more active) active (recur more)))))

(defn- pullback
  "That of a region at one point: its `:locals`, and in `:bars` the cotangent of each parameter, or nil. `seeds` are those of the
  results, {index [name flag-name?]}. With `rows?`, the results after the first k are rows, one for each point, and a name q and an index is one that is read."
  [types lambda k seeds rows?]
  (let [{:keys [params results primal locals bind dtype-of]} (opened types lambda)
        contribute (fn [env x bar]
                     (if (symbol? x)
                       (assoc env x (if-let [old (env x)] (add-bars (dtype-of x) bind old bar) bar))
                       env))
        env (reduce (fn [env i] (contribute env (results i) (seeds i))) {} (sort (keys seeds)))
        env (reduce (partial transpose-binding bind contribute) env (rseq primal))
        known (if rows? (known-rows primal results k) {})
        reread (partial walk/postwalk-replace (update-vals known #(symbol (str "q" %))))]
    {:locals (into [] (comp (remove (comp known second)) (map reread)) @locals)
     :bars (mapv (comp reread env) params)}))

(defn- outside-names
  "What the terms need of a pullback that it does not compute."
  [{:keys [locals]} terms]
  (let [[needed kept] (slice locals terms)]
    (into [] (filter (every-pred simple-symbol? (complement (into #{'select 'convert} (map second) kept)))) needed)))

;; A region that is written. `read!` gives the name of a read and `bind` that of an operation, the same one for the same thing.

(defn- exact "A form that equals another one if they are the same to the bit: 0.0 and -0.0 are equal numbers." [form]
  (walk/postwalk #(if (float? %) [(class %) (str %)] %) form))

(defn- builder []
  (let [reads (volatile! []) locals (volatile! []) found (volatile! {})
        named (fn [to prefix k make]
                (let [k (exact k)]
                  (or (@found k)
                      (let [id (symbol (str prefix (count @to)))] (vswap! to conj (make id)) (vswap! found assoc k id) id))))]
    {:read! (fn [r] (if (integer? r) (long r) (named reads "a" [:read r] (fn [id] [r id]))))
     :bind (fn [dtype op & args] (let [expr (apply list op args)] (named locals "v" [dtype expr] (fn [id] (list 'let-value id dtype expr)))))
     :finish (fn [carries terms]
               ;; What gives the terms may still write.
               (let [terms (vec terms) [needed kept] (slice @locals terms) used (filterv (comp needed second) @reads)]
                 [(mapv first used) (list 'lambda (into (vec carries) (map second) used) (list 'region (vec kept) terms))]))}))

(defn- write
  "Terms of a pullback in the region of a builder. `source` gives the read that a name from outside stands for, unless `given` has a
  name of the region for it."
  [{:keys [read! bind]} {:keys [locals] :as pulled} terms source given]
  (let [env (into {} (map (fn [x] [x (or (given x) (read! (source x)))])) (outside-names pulled terms))
        env (reduce (fn [env [_ id dtype [op & args]]] (assoc env id (apply bind dtype op (walk/postwalk #(get env % %) args))))
                    env (second (slice locals terms)))]
    (mapv #(get env % %) terms)))

(defn- where-holds
  "The cotangent that is present only if the conditions hold, which are relations of reads."
  [{:keys [read! bind]} dtype conditions [v m :as bar]]
  (if (empty? conditions)
    bar
    [v (reduce (fn [flag [op a b]]
                 (bind dtype 'select (list ('{<= raster.numeric/<= < raster.numeric/< = raster.numeric/==} op) (read! a) (read! b)) flag (zero dtype)))
               (or m (one dtype)) conditions)]))

;; ================================================================
;; The points that read an element
;; ================================================================

(defn- inverse
  "The points of `axes` that read the element at the place `targets` of a value: {:point {axis expression}, with `:conditions` for
  it to be one, :rest, the axes that are free, :equal, relations of the place alone without which no point reads it, and :told, the
  axes of the value that the others follow from}. An axis is found from an entry that has it with the factor 1 or -1. In one with several it is
  the one that is `mapped`, if the others are folded, so that there are not more steps than points. nil if there is no such axis."
  [where axes mapped at targets]
  (let [axis? (into #{} (map first) axes)
        unknown (fn [form] (filterv axis? (keys form)))]
    (loop [left (mapv (fn [e [t n]] [t n (affine/linear e)]) at targets) point {} told [] equal []]
      (cond
        (some (comp nil? peek) left) nil
        (empty? left)
        (let [rest (into [] (remove (comp point first)) axes)
              implied? (fn [[op a b]] (affine/implied? where (into targets rest) nil (if (= '< op) ['<= (list '+ a 1) b] [op a b])))]
          {:point (update-vals point affine/expression) :rest rest :told (filterv (set told) targets) :equal equal
           :conditions (into [] (comp (mapcat (fn [[x n]] (when-let [form (point x)] (let [e (affine/expression form)] [['<= 0 e] ['< e n]])))) (remove implied?)) axes)})
        :else
        (let [[t n form :as entry] (or (first (remove #(next (unknown (peek %))) left)) (first left))
              xs (unknown form)
              x (if (next xs) (let [[x & more] (filter mapped xs)] (when-not more x)) (first xs))
              others (into [] (remove #{entry}) left)]
          (cond
            (empty? xs) (recur others point told (conj equal ['= t (affine/expression form)]))
            (contains? #{1 -1} (get form x))
            (let [found {x (affine/solved form x t)} in (partial affine/substituted found)]
              (recur (mapv #(update % 2 in) others) (merge (update-vals point in) found) (conj told [t n]) equal))
            :else nil))))))

(defn- moved
  "The read at the place that `point` gives, {axis expression}."
  [point r]
  (let [move (fn [e] (let [e (ir/map-index identity #(get point % %) e)] (if-let [form (affine/linear e)] (affine/expression form) e)))]
    (if (vector? r) (assoc r 1 (mapv move (second r))) (move r))))

(defn- inside? [values where axes [x at]]
  (every? true? (map (fn [e d] (and (empty? (ir/tables e)) (affine/within? where axes e d))) at (:shape (values x)))))

(defn- reachable
  "The read as one that can be done at every point of these axes, not only at those of the equation: with a number outside where the place may not exist. nil if
  it needs a table, as nothing is known of what that has at another point."
  [values where axes r]
  (cond (some (comp seq ir/tables) (if (vector? r) (second r) [r])) nil
        (or (not (vector? r)) (= 3 (count r)) (inside? values where axes r)) r
        :else (conj r (ir/literal (:dtype (values (first r))) 0))))

;; ================================================================
;; An equation
;; ================================================================

;; `context` has the `:sizes` and relations (`:where`) of the program, `:values`, a function that gives those that are there by now, `:active`, the values that
;; need a cotangent, `:bar`, a function that gives that of a value, `:emit!`, which appends an equation for ports, each [shape dtype], and gives the
;; names of its results, and `:add!`, which adds to the cotangent of a value.

(defn- fresh [sizes prefix n] (into [] (comp (remove (set sizes)) (take n)) (map #(symbol (str prefix %)) (range))))

(defn read-flag
  "The read of a flag that belongs to a value read at `at`."
  [values flag at]
  [flag (if (= [] (:shape (values flag))) [] at)])

(defn- some-point
  "The flag that says whether the axes have a point, or nil if it is known that they have."
  [{:keys [emit! where]} axes dtype]
  (let [open (into [] (comp (map second) (remove #(affine/implied? where [] nil ['<= 1 %])) (distinct)) axes)]
    (when (seq open)
      (let [{:keys [finish] :as b} (builder)
            [_ flag] (where-holds b dtype (map (fn [n] ['< 0 n]) open) [nil])
            [reads lambda] (finish [] [flag])]
        (first (emit! [[[] dtype]] (list 'map {:axes []} reads lambda)))))))

(defn- append!
  "Cotangents, each {:axes, those of the value, :rest, those to add up over, :dtype :term, which writes the one of a point with
  a builder, :then, which gets the names}. Those over the same axes are one equation. Each `then` is called in the order of the parts."
  [{:keys [emit!] :as context} parts]
  (let [parts (map-indexed (fn [i part] (assoc part :index i)) parts)
        summed
        (fn [[[axes rest] parts]]
          (let [{:keys [bind finish] :as b} (builder)
                bars (mapv #((:term %) b) parts)
                split (fn [xs] (second (reduce (fn [[xs out] bar] [(drop (count bar) xs) (conj out (vec (take (count bar) xs)))]) [xs []] bars)))
                dtypes (vec (mapcat (fn [{:keys [dtype]} bar] (repeat (count bar) dtype)) parts bars))
                ports (mapv (fn [d] [(mapv second axes) d]) dtypes)]
            (map vector parts
                 (if (empty? rest)
                   (let [[reads lambda] (finish [] (into [] cat bars))] (split (emit! ports (list 'map {:axes axes} reads lambda))))
                   (let [carries (split (names "s" (count ports)))
                         sums (mapcat (fn [{d :dtype} [sum any] [_ m :as bar]] (cond-> (add-bars d bind [sum] bar) m (conj (bind d either any m)))) parts carries bars)
                         [reads lambda] (finish (into [] cat carries) sums)
                         given (split (emit! ports (list 'reduce {:axes axes :over rest :order :left :dtypes dtypes
                                                                  :identities (into [] (mapcat (fn [[{d :dtype} bar]] (take (count bar) [(nothing d) (zero d)]))) (map vector parts bars))}
                                                         reads lambda)))
                         there (into {} (map (fn [d] [d (some-point context rest d)])) (distinct (keep (fn [[{:keys [dtype]} [_ m]]] (when-not m dtype)) (map vector parts bars))))]
                     (map (fn [{:keys [dtype]} [v m]] (if-let [flag (or m (there dtype))] [v flag] [v])) parts given))))))]
    (doseq [[{:keys [then]} bar] (sort-by (comp :index first) (mapcat summed (group-by (juxt :axes :rest) parts)))] (then bar))))

(defn- decline! [id reason] (throw (ex-info "Outside the reverse pass" {:declined reason :at id})))

(defn- spread!
  "Adds what the reads have to the cotangents of their operands. Each of `reads` is {:read, of the equation, :bar, by the names of the
  pullback, :conditions, relations of reads for a point to count}."
  [{:keys [values where sizes add! emit!] :as context} {:keys [id axes mapped pulled source]} reads]
  (append!
   context
   (doall
    (mapcat
     (fn [[x reads]]
       (let [{:keys [shape dtype]} ((values) x)
             targets (mapv vector (fresh sizes "j" (count shape)) shape)
             term (fn [{:keys [point conditions guarded?]} within {:keys [bar] extra :conditions} b]
                    ;; Without a condition each point is one of the equation, where also a table can be read.
                    (let [here (fn [r] (let [r (moved point r)] (or (reachable (values) where within r) (when-not guarded? r))))]
                      (where-holds b dtype (concat conditions (map (fn [[op p q]] [op (here p) (here q)]) extra))
                                   (write b pulled bar (comp here source) {}))))
             found (for [{:keys [read bar] extra :conditions :as r} reads
                         :let [{:keys [point rest conditions] :as p} (inverse where axes mapped (second read) targets)
                               needed (concat (map source (outside-names pulled bar)) (mapcat next extra))]]
                     [r (assoc p :guarded? (boolean (seq conditions))
                               :found? (and p (or (empty? conditions) (every? #(reachable (values) where (into targets rest) (moved point %)) needed))))])
             {at-one true folded false} (group-by (comp empty? :rest second) (filter (comp :found? second) found))]
         ;; What has no inverse is written through its index map, with a count of what is written where.
         (doseq [[{:keys [read] :as r} {:keys [point rest]}] (remove (comp :found? second) found)
                 :let [{:keys [bind finish] :as b} (builder)
                       [x at outside] read
                       [v m] (term {:point {}} axes r b)
                       ;; The free axes come first, so that the points add up as in a fold over them.
                       axes (if point (into rest (filter (comp point first)) axes) axes)
                       write! (fn [term] (let [[reads lambda] (finish [] [term])] (first (emit! [[shape dtype]] (list 'scatter-add {:axes axes :to at} reads lambda)))))]]
           (when (and outside (not (inside? (values) where axes read))) (decline! id :index-map))
           (add! x [(write! (if m (bind dtype 'select m v (nothing dtype)) v)) (write! (or m (one dtype)))]))
         (into (if (empty? at-one) []
                   [{:axes targets :rest [] :dtype dtype :then (partial add! x)
                     :term (fn [{:keys [bind] :as b}]
                             (reduce (partial add-bars dtype bind)
                                     (map (fn [[r p]] (term (update p :conditions into (:equal p)) targets r b)) at-one)))}])
               (map (fn [[r {:keys [rest equal told] :as p}]]
                      {:axes told :rest rest :dtype dtype :term (partial term p (into told rest) r)
                       :then (if (empty? equal)
                               (partial add! x)
                               ;; The other places read the same or nothing.
                               (fn [[v m]]
                                 (let [at (mapv first told)]
                                   (append! context
                                            [{:axes targets :rest [] :dtype dtype :then (partial add! x)
                                              :term (fn [{:keys [read!] :as b}] (where-holds b dtype equal (cond-> [(read! [v at])] m (conj (read! (read-flag (values) m at))))))}]))))}))
               folded)))
     (map (fn [x] [x (filterv #(= x (first (:read %))) reads)]) (distinct (map (comp first :read) reads)))))))

(defn choice-fold
  "What a fold of one choice between its carry and an element is, or nil:
  the :op, the index :from of the read, the :carrier and whether the carry is its first operand."
  [[_ _ results [_ {:keys [identities dtypes]} reads [_ params [_ locals [out]]]]]]
  (when (= 1 (count identities) (count results))
    (let [expr (if (symbol? out) (some (fn [[_ x _ expr]] (when (= x out) expr)) locals) out)
          [op & operands] (when (seq? expr) expr)
          carry (first params)
          from (into {} (keep-indexed (fn [i p] (when (vector? (reads i)) [p i]))) (rest params))]
      (when (and op (derivative/choice? op))
        (when-let [i (some from operands)]
          (when (some #{carry} operands)
            {:op op :from i :carrier (first dtypes) :carry-first? (= carry (first operands))}))))))

(defn- opposite [order] (if (= :left order) :right :left))

(defn- chosen!
  "The fold that finds the place of the element that a fold of a choice gave, one position for each of its axes,
  or -1 when that gave its initial value. At a tie the step takes its first
  operand, so the element is the first one of the traversal that is the result, or
  the last one if the element stands before the carry. A traversal that meets
  this one last lets the position be written over: the fold is a choice too, of
  a step that reads no carry."
  [{:keys [emit!]} {:keys [axes over order identities]} read {:keys [carrier carry-first?]} result]
  (let [{:keys [read! bind finish]} (builder)
        choose (partial bind carrier 'select)
        m (read! result)
        ;; The result m is one of the numbers, so the one that equals it, or is NaN.
        given? (fn [x] (derivative/nan-or {:bind (partial bind carrier) :literal (partial ir/literal carrier)} x (list 'raster.numeric/== x m)))
        [initial] identities
        gave (choose (given? (read! read)) (one carrier) (zero carrier))
        hit (if carry-first?
              (choose (given? (if (symbol? initial) (read! [initial []]) initial)) (zero carrier) gave)
              gave)
        carries (names "s" (count over))
        [reads lambda] (finish carries (mapv (fn [[i] s] (bind :long 'select hit (read! i) s)) over carries))
        k (count over)]
    (emit! (vec (repeat k [(mapv second axes) :long]))
           (list 'reduce {:axes axes :over over :identities (vec (repeat k -1)) :dtypes (vec (repeat k :long))
                          :order (if carry-first? (opposite order) order)}
                 reads lambda))))

(defn save-carries
  "The equation with rows for these of its carries, called `ids`."
  [[_ id results [_ attrs reads [_ params [_ locals row]]] :as eq] carries ids]
  (if (empty? carries) eq
      (list '= id (into results ids)
            (list 'scan attrs reads
                  (list 'lambda params (list 'region locals (into row (map params) carries)))))))

(defn- seed-names
  "The names of the cotangents of results in a pullback, {index [name flag-name?]}."
  [bar results indices]
  (into {} (map (fn [i] [i (cond-> [(symbol (str "d" i))] (next (bar (results i))) (conj (symbol (str "m" i))))])) indices))

(defn- recurrence!
  "Runs the pullback of a fold with a recurrent step from its last point to the first. Gives the equation with the carries that this needs as
  rows, the cotangent of each initial value, and the `:source` and `:bars` for `spread!`."
  [{:keys [values bar where emit! value!]} {:keys [k live types lambda source reads]} [_ _ results [_ {:keys [axes over order]}] :as eq]]
  (let [[[l n]] over at (mapv first axes) shape (mapv second axes)
        {:keys [primal params] outs :results} (opened types lambda)
        carried (vec (sort (filter #(< % k) (active-results types primal params outs k (set live)))))
        seeds (merge (into {} (map (fn [i] [i [(symbol (str "d" i)) (symbol (str "m" i))]])) carried)
                     (seed-names bar results (remove #(< % k) live)))
        {:keys [bars] :as pulled} (pullback types lambda k seeds true)
        ;; What the cotangents of the reads need of those of the carries is a row of the reverse fold.
        used (set (outside-names pulled (into [] (comp (map (fn [i] (bars (+ k i)))) cat) reads)))
        rows (filterv used (mapcat seeds carried))
        saved (filterv #(contains? (into used (outside-names pulled (mapcat bars carried))) (params %)) (range k))
        [_ parameters [_ _ row]] lambda
        given-rows (zipmap (drop k row) (drop k results))
        missing (filterv #(not (given-rows (parameters %))) saved)
        ids (mapv (fn [i] (value! [(conj shape n) (types i)])) missing)
        tape (merge (into {} (keep (fn [i] (when-let [y (given-rows (parameters i))] [(params i) y]))) saved) (zipmap (map params missing) ids))
        source (fn [x] (if-let [y (tape x)] [y (conj at l)] (source x)))
        {:keys [read! bind finish] :as b} (builder)
        accs (into {} (map (fn [i] [i [(symbol (str "c" i)) (symbol (str "b" i))]])) carried)
        first? (list 'raster.numeric/== (read! l) (read! (if (= :left order) (list '- n 1) 0)))
        incoming (into {} (mapcat (fn [i]
                                    (let [[c b] (accs i) choose (partial bind (types i) 'select first?) [y flag] (bar (results i))]
                                      (map vector (seeds i)
                                           (if y [(choose (read! [y at]) c) (choose (if flag (read! (read-flag (values) flag at)) (one (types i))) b)] [c b])))))
                       carried)
        back (mapcat (fn [i] (if-let [[v m] (bars i)]
                               (let [[v m] (write b pulled (cond-> [v] m (conj m)) source incoming)] [v (or m (one (types i)))])
                               [(zero (types i)) (zero (types i))]))
                     carried)
        dtypes (vec (mapcat (fn [i] (repeat 2 (types i))) carried))
        row-dtypes (zipmap (mapcat seeds carried) dtypes)
        [reads* lambda*] (finish (mapcat accs carried) (concat back (map incoming rows)))
        ;; There are none where the carries are positions.
        out (when (seq carried)
              (emit! (into (mapv (fn [d] [shape d]) dtypes) (map (fn [x] [(conj shape n) (row-dtypes x)])) rows)
                     (list (if (seq rows) 'scan 'reduce)
                           {:axes axes :over over :order (opposite order) :dtypes dtypes :identities (mapv zero dtypes)} reads* lambda*)))
        ends (zipmap carried (partition 2 out))
        row-of (zipmap rows (drop (count dtypes) out))
        a-point? (affine/implied? where [] nil ['<= 1 n])]
    {:equation (save-carries eq missing ids)
     :pulled pulled
     :source (fn [x] (if-let [y (row-of x)] [y (conj at l)] (source x)))
     ;; With no point the initial value is the result.
     :initial (fn [i] (when-let [[v m] (ends i)]
                        (fn [{:keys [read! bind]}]
                          (let [d (types i) [y flag] (bar (results i))
                                choose (if a-point? (fn [a _] a) (fn [a b] (bind d 'select (list 'raster.numeric/< 0 (read! n)) a b)))]
                            [(choose (read! [v at]) (if y (read! [y at]) (zero d)))
                             (choose (read! [m at]) (cond flag (read! (read-flag (values) flag at)) y (one d) :else (zero d)))]))))}))

(defn- independent?
  "Whether the points of an equation do not depend on each other in its pullback: the cotangent of each of its k carries stays what it was at the
  end, and that of a read needs no carry."
  [{:keys [bars] :as pulled} k seeds]
  (and (every? #(= (bars %) (seeds %)) (range k))
       (not-any? (set (names "p" k)) (outside-names pulled (into [] cat (drop k bars))))))

(defn recurrent?
  "Whether an equation is a fold whose pullback goes from step to step, as `bar` gives the cotangents of its results."
  [values bar [_ _ results [_ {:keys [over identities]} _ lambda] :as eq]]
  (let [k (count identities) seeds (seed-names bar results (filter #(bar (results %)) (range (count results))))]
    (boolean (and over (not (choice-fold eq)) (not (independent? (pullback (ir/parameter-dtypes values eq) lambda k seeds true) k seeds))))))

(defn transpose!
  "Adds the cotangents of what an equation reads, given those of its results. Returns the equation, with rows for carries that are needed."
  [{:keys [sizes values active bar add!] :as context} [tag id results [kind attrs reads lambda] :as eq]]
  (let [point (zipmap (map first (ir/axes-of attrs)) (fresh sizes "i" (count (ir/axes-of attrs))))
        move (fn [e] (ir/map-index identity #(get point % %) e))
        named (partial mapv (fn [[x n]] [(point x) n]))
        {:keys [axes over to identities] :as attrs} (cond-> (update attrs :axes named) (:over attrs) (update :over named) (:to attrs) (update :to (partial mapv move)))
        reads (mapv (fn [r] (if (vector? r) (assoc r 1 (mapv move (second r))) (move r))) reads)
        types (ir/parameter-dtypes (values) eq)
        k (count identities)
        all (ir/axes-of attrs)
        at-axes (mapv first axes)
        at (fn [i] (cond to to (< i k) at-axes :else (mapv first all)))
        live (filterv #(bar (results %)) (range (count results)))
        wanted (filterv #(let [r (reads %)] (and (vector? r) (active (first r)))) (range (count reads)))
        source (fn [x]
                 (let [prefix (subs (name x) 0 1) i (parse-long (subs (name x) 1)) y (when (< i (count results)) (results i))]
                   (case prefix
                     "p" (reads (- i k))
                     "q" [y (at i)]
                     "d" [(first (bar y)) (at i)]
                     "m" (read-flag (values) (second (bar y)) (at i)))))
        spread (partial spread! context)
        about {:id id :axes all :mapped (into #{} (map first) (if over axes all)) :source source}
        initial! (fn [i term]
                   (let [x (identities i)]
                     (when (and (symbol? x) (active x) term)
                       (append! context [{:axes [] :rest axes :dtype (types i) :term term :then (partial add! x)}]))))
        seeds (seed-names bar results live)
        given (fn [i] (fn [{:keys [read!]}] (mapv (comp read! source) (seeds i))))
        choice (when over (choice-fold (list '= id results (list kind attrs reads lambda))))
        ;; What a scatter gives is no row of a point.
        pulled (when-not choice (pullback types lambda k seeds (nil? to)))
        of-reads (fn [{:keys [bars]}] (for [j wanted :let [bar (bars (+ k j))] :when bar] {:read (reads j) :bar bar}))]
    (cond
      choice
      (let [{:keys [from]} choice
            places (chosen! context attrs (reads from) choice [(first results) at-axes])
            read-place (fn [p] [p at-axes])]
        (when (some #{from} wanted)
          (spread (assoc about :pulled {:locals []})
                  [{:read (reads from) :bar (seeds 0) :conditions (map (fn [[i] p] ['= i (read-place p)]) over places)}]))
        (initial! 0 (fn [b] (where-holds b (types 0) [['< (read-place (first places)) 0]] ((given 0) b))))
        eq)
      (independent? pulled k seeds)
      (do (spread (assoc about :pulled pulled) (of-reads pulled))
          (doseq [i live :when (< i k)] (initial! i (given i)))
          eq)
      (next over) (decline! id :recurrence)
      :else
      (let [{:keys [equation pulled source initial]}
            (recurrence! context {:k k :live live :types types :lambda lambda :source source :reads wanted} (list tag id results (list kind attrs reads lambda)))]
        (spread (assoc about :pulled pulled :source source) (of-reads pulled))
        (doseq [i (range k)] (initial! i (initial i)))
        equation))))
