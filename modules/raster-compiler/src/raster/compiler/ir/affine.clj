(ns raster.compiler.ir.affine
  "What is known of index expressions and sizes, and what follows from it.

  A relation is [<= a b] or [= a b] between sums of names with integer factors. A caller has facts of three kinds:
  the relations of the sizes (`where`), the axes, each [name extent] with 0 <= name < extent, and that no size is negative.
  `implied?` proves another relation from them, and `condition` says what the sizes have to
  satisfy for a place to exist at every point of the axes.

  The proof eliminates one name after the other (Fourier and Motzkin). A yes is always right. A no
  may also mean that the proof got too long, or that the relation holds for integers alone.")

(defn- scaled [k form] (update-vals form #(*' k %)))
(defn- plus [& forms] (into {} (remove (comp zero? val)) (apply merge-with +' forms)))
(defn- minus [a b] (plus a (scaled -1 b)))

(defn linear
  "An index expression without tables as {name factor, 1 constant} without zeros, or nil if it is no such sum.
  `named` gives the key of a name."
  ([e] (linear identity e))
  ([named e]
   (cond (integer? e) (plus {1 e})
         (symbol? e) {(named e) 1}
         (not (seq? e)) nil
         :else (let [[op & args] e
                     parts (when-not (= 'at op) (map (partial linear named) args))
                     number (fn [form] (when (every? #{1} (keys form)) (get form 1 0)))]
                 (when (and (seq parts) (every? some? parts))
                   (case op
                     + (apply plus parts)
                     - (when (= 2 (count parts)) (minus (first parts) (second parts)))
                     * (reduce (fn [a b] (cond (nil? a) nil (number a) (plus (scaled (number a) b)) (number b) (plus (scaled (number b) a)))) parts)
                     nil))))))

(defn substituted
  "The sum with other ones, {name sum}, in the place of names."
  [forms form]
  (apply plus (map (fn [[x k]] (if-let [other (forms x)] (scaled k other) {x k})) form)))

(defn solved
  "The sum that the name x is if `form` is y, where x has the factor 1 or -1 in it."
  [form x y]
  (let [k (form x)] (scaled k (minus {y 1} (dissoc form x)))))

(def most-elements "Exclusive limit on extents and the magnitude of a table entry used as an index." 2147483648)

(defn magnitude
  "An absolute bound on an index expression, or nil unless its evaluation
  stays within 2^62. Bound every prefix in evaluation order, since a later
  zero can hide overflow. A table read also evaluates its own indices."
  [e]
  (let [bounded (fn [n] (when (<= n (bit-shift-left 1 62)) n))]
    (cond (integer? e) (bounded (abs (bigint e)))
          (symbol? e) (dec most-elements)
          (= 'at (first e)) (when (every? magnitude (nth e 2)) (dec most-elements))
          :else (let [product? (= '* (first e))
                      combine (if product? *' +')]
                  (reduce (fn [bound x]
                            (or (when-let [n (magnitude x)] (bounded (combine bound n))) (reduced nil)))
                          (if product? 1 0) (rest e))))))

(defn relation?
  "Whether x is a relation between linear expressions over the names that `known?` has, each of 64 bits."
  [known? x]
  (and (vector? x) (= 3 (count x)) (contains? '#{<= =} (first x))
       (every? (fn [e] (when-let [form (linear e)] (and (every? known? (keys (dissoc form 1))) (magnitude e)))) (rest x))))

(defn holds?
  "Whether a relation holds for numbers. `value` gives that of an expression."
  [value [op a b]]
  ((case op <= <= = =) (value a) (value b)))

;; A fact is a form that is not negative.

(defn- tight
  "The strongest such form over the integers that follows from this one alone."
  [form]
  (let [names (dissoc form 1)
        g (reduce (fn [a b] (if (zero? b) a (recur b (mod a b)))) 0 (map abs (vals names)))]
    (if (< 1 g)
      (plus (update-vals names #(quot % g)) {1 (let [c (get form 1 0)] (quot (-' c (mod c g)) g))})
      form)))

(def ^:private most-facts "Beyond this many a proof is given up." 400)

(defn- contradictory?
  "Whether no numbers satisfy all of the facts."
  [facts]
  (loop [facts (into #{} (map tight) facts)]
    (let [{closed true open false} (group-by #(empty? (dissoc % 1)) facts)]
      (cond (some #(neg? (get % 1 0)) closed) true
            (or (empty? open) (< most-facts (count open))) false
            :else
            (let [sides (reduce (fn [sides form] (reduce-kv (fn [sides x k] (if (= 1 x) sides (update-in sides [x (pos? k)] (fnil inc 0)))) sides form)) {} open)
                  [x] (apply min-key (fn [[_ n]] (* (get n true 0) (get n false 0))) (sort-by (comp pr-str key) sides))
                  {above true below false} (group-by #(pos? (% x)) (filter #(contains? % x) open))]
              (recur (into (set (remove #(contains? % x) open))
                           (for [a above b below] (tight (plus (scaled (- (b x)) a) (scaled (a x) b)))))))))))

(defn- facts-of
  "The facts that a relation states, by `named`."
  [named [op a b]]
  (let [d (minus (linear named b) (linear named a))]
    (if (= '= op) [d (scaled -1 d)] [d])))

(defn- namer
  "The key of a name in an expression of an equation: an axis hides the size of its name."
  [axes]
  (let [axis? (into #{} (map first) axes)] (fn [x] (if (axis? x) [:axis x] x))))

(defn- known
  "The facts of `where`, of the axes and of the relations `also`, whose names are those of an expression over the axes."
  [where axes also]
  (let [named (namer axes)
        facts (concat (mapcat (partial facts-of identity) where)
                      (mapcat (fn [[i n]] [{[:axis i] 1} (plus (linear n) {[:axis i] -1 1 -1})]) axes)
                      (mapcat (partial facts-of named) also))]
    (into (vec facts) (comp (mapcat keys) (filter symbol?) (distinct) (map (fn [x] {x 1}))) facts)))

(defn- follows?
  "Whether a form is never negative where the facts hold."
  [facts form]
  (contradictory? (into (conj facts (plus (scaled -1 form) {1 -1}))
                        (comp (filter symbol?) (map (fn [x] {x 1}))) (keys form))))

(defn implied?
  "Whether a relation between expressions over the axes and the sizes follows from the facts."
  [where axes also relation]
  (let [facts (known where axes also)] (every? (partial follows? facts) (facts-of (namer axes) relation))))

(defn possible?
  "False if the relations `also` hold at no point of the axes."
  [where axes also]
  (not (contradictory? (known where axes also))))

(defn- bounds
  "The two forms that are not negative where e is a place on an axis of extent d, or nil if e is not linear."
  [axes e d]
  (when-let [form (linear (namer axes) e)] [form (minus (plus (linear d) {1 -1}) form)]))

(defn within?
  "Whether an index expression is a place on an axis of extent d at every point of the axes. `also` are
  relations that hold at the points in question."
  ([where axes e d] (within? where axes nil e d))
  ([where axes also e d]
   (boolean (or (some (fn [[i n]] (and (= i e) (= n d))) axes)
                (when-let [forms (bounds axes e d)]
                  (let [facts (known where axes also)] (every? (partial follows? facts) forms)))))))

(defn expression
  "The index expression of a sum as `linear` gives it."
  [form]
  (let [[a & more :as terms] (concat (for [[x k] (sort-by (comp str key) (dissoc form 1))] (if (= 1 k) x (list '* k x)))
                                     (when-let [c (form 1)] [c]))]
    (cond (empty? terms) 0 more (cons '+ terms) :else a)))

(defn condition
  "The relations of the sizes with which e is a place on an axis of extent d at every point of the
  axes, those that `where` does not imply. :never if no sizes give one at every point, and nil if e is not linear."
  [where axes e d]
  (when-let [forms (bounds axes e d)]
    (let [extent (into {} axes)
          facts (known where axes nil)
          ;; The least value over the points: a corner.
          least (fn [form]
                  (reduce-kv (fn [least x k]
                               (plus least (cond (not (vector? x)) {x k}
                                                 (neg? k) (scaled k (minus (linear (extent (second x))) {1 1}))
                                                 :else {})))
                             {} form))
          needed (into [] (comp (remove (partial follows? facts)) (map least)) forms)]
      (if (contradictory? (into facts needed))
        :never
        (mapv (fn [form]
                (let [{above true below false} (group-by (comp pos? val) form)]
                  ['<= (expression (scaled -1 (into {} below))) (expression (into {} above))]))
              needed)))))
