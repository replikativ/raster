(ns raster.compiler.ir.ordered
  "Array programs (V2): equations over named axes, in FP32 and FP64.

    (= id [results] (kind attrs [reads] (lambda [parameters] region)))

  `:axes` of the attributes are mapped and `:over` is folded, each [[axis extent] …], the last axis fastest:

    map          one row of results for each point of the axes
    reduce       the fold of all points of `:over`, for each point of the axes
    scan         the same over one axis, with a row for each of its points after the accumulators
    scatter-add  adds each number to the place `:to` of zeros, in the order of the axes

  A read is an element of a value with an index expression for each of its axes, or an index
  expression alone, which is a position:

    [x [i l]]           the element. It is proved that it exists
    [x [(+ i 1)] 0.0]   a number instead of an element that does not exist
    [x []]              a number
    i                   the place on the axis i, a :long

  An index expression is an axis, a size that no axis hides, an integer, (+ e…), (- a b), (* e…) with one factor that is no number,
  or (at table [e…]), an element of a value of positions, which is checked when the equation is computed.
  The parameters of a region are the accumulators and then the reads.

  Values are immutable, without alias promises or implicit effect roots. The one effect is a declared
  write: a row placed in an input array (`:destinations`, `place`). A region calls operations admitted by
  `raster.compiler.ir.scalar-op` at one carrier; only `(convert {:from f :to t} x)` changes the
  carrier of a value. A `:long` is a position. A region compares, chooses, carries and converts it, and does no
  arithmetic on it.

  `:where` in the facts has relations of the sizes, as [= m (- n 2)] and [<= n k] (`raster.compiler.ir.affine`). The proofs
  use them, and whoever binds the sizes checks them."
  (:require [pattern.nanopass.dialect :as dialect :refer [def-dialect]]
            [raster.compiler.ir.affine :as affine]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn real-literal? [x] (or (double? x) (instance? Float x)))

(def most-elements "No Java array has as many elements, and no axis is as long." affine/most-elements)

(def floating "The carriers of numbers." #{:float :double})

(defn literal? "A number or a position." [x] (or (real-literal? x) (instance? Long x)))

(defn single-carrier
  "The one floating dtype of all values, or nil when a program mixes carriers."
  [{:keys [values]}]
  (let [dtypes (disj (set (map :dtype (vals values))) :long)]
    (when (= 1 (count dtypes)) (first dtypes))))

(defn literal-dtype [x] (condp instance? x Float :float Long :long :double))

(defn element-bytes [dtype] (case dtype :float 4 (:double :long) 8))

(defn literal [dtype x]
  (case dtype :float (unchecked-float x) :double (double x) :long (long x)))

(defn- matches? [dtype x]
  (case dtype :float (instance? Float x) :double (double? x) :long (instance? Long x) false))

(defn- canonical?
  "Not NaN, or the canonical NaN of its carrier: the lowering embeds a
  literal as a number and the bytecode writes that NaN."
  [x]
  (condp instance? x
    Float (or (not (Float/isNaN x)) (= 0x7fc00000 (Float/floatToRawIntBits x)))
    Long true
    (or (not (Double/isNaN x)) (= 0x7ff8000000000000 (Double/doubleToRawLongBits x)))))

(defn- literal-of? [dtype x] (and (matches? dtype x) (canonical? x)))

(defn convert-value
  "Exact widening, or round to nearest-even as the JVM's d2f, l2d and l2f."
  [{:keys [to]} x]
  (case to :double (double x) :float (unchecked-float x)))

(defn index-expression? [e]
  (or (integer? e) (symbol? e)
      (and (seq? e)
           (let [[op & args] e]
             (case op
               at (let [[table at & more] args] (and (symbol? table) (vector? at) (nil? more) (every? index-expression? at)))
               (+ *) (and (seq args) (every? index-expression? args))
               - (and (= 2 (count args)) (every? index-expression? args))
               false)))))

(defn read? [r]
  (if (vector? r)
    (let [[x at outside] r]
      (and (<= 2 (count r) 3) (symbol? x) (vector? at) (every? index-expression? at)
           (or (= 2 (count r)) (literal? outside))))
    (index-expression? r)))

(def-dialect OrderedSOAC
  (terminals [sym symbol?] [m map?] [z literal?] [e read?])
  (Scalar [s :enforce]
          ?sym ?z
          (select ?s:flag ?s:yes ?s:no)
          (convert ?m ?s:x)
          (?sym:op (?:* ?s:args)))
  (Local [d :enforce] (let-value ?sym :double ?s) (let-value ?sym :float ?s) (let-value ?sym :long ?s))
  (Region [r :enforce] (region [(?:* d)] [(?:+ s)]))
  (Lambda [l :enforce] (lambda [(?:* ?sym:parameter)] ?r))
  (Operation [o :enforce]
             (map ?m [(?:* ?e:read)] ?l)
             (reduce ?m [(?:* ?e:read)] ?l)
             (scan ?m [(?:* ?e:read)] ?l)
             (scatter-add ?m [(?:* ?e:read)] ?l))
  (Equation [q :enforce] (= ?sym [(?:+ ?sym:result)] ?o))
  (Program [p :enforce] (soac-program ?m [(?:* q)] [(?:* ?sym:output)]))
  (entry Program))

(defn- require! [ok reason at]
  (when-not ok
    (throw (ex-info "Outside ordered TypedSOAC" {:declined reason :at at}))))

(defn- unique? [xs] (= (count xs) (count (set xs))))

(defn sizes
  "Size parameters of a program. A program is valid for every binding."
  [[_ facts]]
  (get facts :sizes []))

(defn concrete?
  "No symbolic dimension. A validated program uses each declared size."
  [program]
  (empty? (sizes program)))

(defn dimension?
  "A non-negative integer, or a size parameter from the set `declared`."
  [declared d]
  (or (nat-int? d) (and (symbol? d) (contains? declared d))))

(defn same-dimension?
  "Sharing a size parameter is the recorded equality between two extents."
  [a b]
  (= a b))

(defn same-shape? [a b]
  (and (= (count a) (count b)) (every? true? (map same-dimension? a b))))

(defn- tensor? [declared {:keys [kind dtype shape effects representation logical-layout] :as value}]
  (and (= :tensor kind) (vector? shape)
       (or (floating dtype) (= :long dtype))
       (every? #(dimension? declared %) shape)
       (= #{} effects) (nil? logical-layout)
       (= {:kind :plain} representation)
       (every? #(nil? (get value %)) [:memory-space :placement :sharding :ownership])
       (or (nil? (:attributes value)) (= {} (:attributes value)))))

;; Index expressions

(defn tables
  "The values that an index expression reads."
  [e]
  (cond (not (seq? e)) []
        (= 'at (first e)) (cons (second e) (mapcat tables (nth e 2)))
        :else (mapcat tables (rest e))))

(defn index-names
  "The axes and sizes in an index expression. A table may have the name of an axis and is none of them."
  [e]
  (cond (symbol? e) [e]
        (integer? e) []
        (= 'at (first e)) (mapcat index-names (nth e 2))
        :else (mapcat index-names (rest e))))

(defn map-index
  "The index expression with `value` applied to the tables in it, and `other` to the axes and sizes."
  [value other e]
  (cond (symbol? e) (other e)
        (integer? e) e
        (= 'at (first e)) (let [[at x es] e] (list at (value x) (mapv (partial map-index value other) es)))
        :else (cons (first e) (map (partial map-index value other) (rest e)))))

(defn read-values
  "The values that a read needs: what it reads, and tables."
  [r]
  (if (vector? r) (cons (first r) (mapcat tables (second r))) (tables r)))

;; Equations

(defn axes-of
  "All axes of an equation, the last one fastest."
  [{:keys [axes over]}]
  (into (vec axes) over))

(defn result-shapes
  "The shapes of `k` results of a map or a fold."
  [kind {:keys [axes over identities]} k]
  (let [mapped (mapv second axes)]
    (into (vec (repeat (if (= 'scan kind) (count identities) k) mapped))
          (when (= 'scan kind) (repeat (- k (count identities)) (into mapped (map second) over))))))

(defn read-dtype [values r] (if (vector? r) (:dtype (values (first r))) :long))

(defn parameter-dtypes
  "Carriers of a lambda's parameters: those of the accumulators, then of the reads."
  [values [_ _ _ [_ attrs reads]]]
  (into (vec (:dtypes attrs)) (map (partial read-dtype values)) reads))

(defn term-dtype
  "The carrier of a region term, given those of the names in it."
  [types x]
  (cond (symbol? x) (types x)
        (literal? x) (literal-dtype x)
        :else (let [[op a b] x]
                (case op select (term-dtype types b) convert (:to a) (term-dtype types a)))))

(defn- check-region!
  "Every operand of an operation, both arms of a select and every literal
  have the carrier of the value they produce. A flag is an atom of any
  carrier, or a comparison of two terms of one."
  [[_ params [_ locals results]] in out id]
  (require! (and (= (count in) (count params)) (= (count out) (count results))
                 (unique? params)) :arity id)
  (letfn [(check! [types x d]
            (cond (symbol? x) (do (require! (contains? types x) :unbound [id x])
                                  (require! (= d (types x)) :carrier [id x]))
                  (literal? x) (require! (literal-of? d x) :carrier id)
                  :else
                  (let [[op & args] x]
                    (case op
                      select (let [[flag & arms] args]
                               (require! (= 3 (count args)) :arity [id op])
                               (cond (symbol? flag) (require! (contains? types flag) :unbound [id flag])
                                     (literal? flag) (require! (canonical? flag) :carrier id)
                                     (scalar-op/comparison (first flag))
                                     (let [[compare & xs] flag c (term-dtype types (first xs))]
                                       (require! (and (= 2 (count xs)) c) :arity [id compare])
                                       (doseq [x xs] (check! types x c)))
                                     :else (check! types flag d))
                               (doseq [a arms] (check! types a d)))
                      convert (let [[{:keys [from to] :as attrs} y] args]
                                (require! (and (= #{:from :to} (set (keys attrs))) (or (floating from) (= :long from))
                                               (floating to) (not= from to) (= to d)) :carrier [id op])
                                (check! types y from))
                      (let [{:keys [arity]} (scalar-op/operation op)]
                        (require! arity :operation [id op])
                        (require! (pos? arity) :arity [id op])
                        (require! (= arity (count args)) :arity [id op])
                        (require! (and (floating d) (scalar-op/accepts? op d)) :operation-dtype [id op])
                        (doseq [a args] (check! types a d)))))))]
    (let [types (reduce (fn [types [_ name d expr]]
                          (require! (not (types name)) :shadow [id name])
                          (check! types expr d)
                          (assoc types name d))
                        (zipmap params in) locals)]
      (doseq [[x d] (map vector results out)] (check! types x d)))))

(defn operands
  "All value references of a checked equation, including dynamic fold seeds."
  [[_ _ _ [_ attrs reads]]]
  (concat (mapcat read-values reads) (filter symbol? (:identities attrs)) (mapcat tables (:to attrs))))

(defn differentiable-inputs [{:keys [inputs values]}]
  (filterv #(floating (:dtype (values %))) inputs))

(defn line
  "The extent of an equation over one axis that reads elements at its place there, numbers and the
  place itself, and :none for one over no axis that reads numbers. Else nil."
  [[_ _ _ [kind attrs reads]]]
  (let [[[i n] & more :as axes] (axes-of attrs)]
    (when (and (not= 'scatter-add kind) (nil? more) (or (= 'map kind) (empty? (:axes attrs)))
               (every? #(if (vector? %) (contains? #{[[]] [[i]]} (subvec % 1)) (= i %)) reads))
      (if (seq axes) n :none))))

(defn element?
  "Whether a read of a `line` is that of an element."
  [r]
  (and (vector? r) (= 1 (count (second r)))))

(defn rank-zero? "Whether a read is that of a number." [r] (and (vector? r) (= [] (second r))))

(defn at-i
  "The read of a `line` whose axis is called i."
  [r]
  (cond (not (vector? r)) 'i (element? r) [(first r) '[i]] :else r))

(defn line-attrs
  "The attributes of a `line` over the axis i, for a fold with its :order, :identities and :dtypes."
  ([extent] {:axes (if (= :none extent) [] [['i extent]])})
  ([extent fold] (assoc (select-keys fold [:order :identities :dtypes]) :axes [] :over [['i extent]])))

(defn- check-destinations!
  "`:destinations` {result input}: the array row `result` of a `map` or
  `scan` equation is placed in the program input `input` of its dtype and
  shape. The equation itself reads of that input only the element at the point
  that it computes, before it stores. The old contents may be read by earlier
  equations and by the writer; the input is neither shared with another
  result nor a program output. Returns the declared writes per equation,
  `#{[:write input]}`."
  [{:keys [destinations inputs values]} body outputs]
  (letfn [(refuse! [ok rule at]
            (when-not ok
              (throw (ex-info "Outside ordered TypedSOAC" {:declined :destination :rule rule :at at}))))]
    (when (some? destinations)
      (refuse! (and (map? destinations) (seq destinations)
                    (every? symbol? (keys destinations)) (every? symbol? (vals destinations))) :form :program)
      (refuse! (unique? (vals destinations)) :shared (vec (vals destinations))))
    (reduce-kv
     (fn [writes result input]
       (let [j (first (keep-indexed (fn [j [_ _ results]] (when (some #{result} results) j)) body))
             [_ id results [kind attrs reads]] (when j (body j))
             at [result input]
             {:keys [dtype shape]} (values result)]
         (refuse! (and j (#{'map 'scan} kind)
                       (<= (count (:identities attrs)) (.indexOf ^java.util.List results result))) :kind at)
         (refuse! (some #{input} inputs) :input at)
         (refuse! (and (seq shape) (= dtype (:dtype (values input)))
                       (same-shape? shape (:shape (values input)))) :type at)
         (refuse! (every? (fn [r] (or (= r [input (mapv first (axes-of attrs))]) (not-any? #{input} (read-values r)))) reads) :lane at)
         (refuse! (not-any? #{input} outputs) :output at)
         (refuse! (not-any? #(some #{input} (operands %)) (subvec body (inc j))) :later-read at)
         (update writes id (fnil conj #{}) [:write input])))
     {} (or destinations {}))))

(defn- check-index!
  "Every name of the expression is one of its scope, and every table has positions."
  [{:keys [values sizes where]} bound axes e id]
  (let [scope (into (set sizes) (map first) axes)]
    (letfn [(check [e]
              (cond (symbol? e) (require! (scope e) :index [id e])
                    (seq? e) (if (= 'at (first e))
                               (let [[_ table at] e {:keys [dtype shape]} (values table)]
                                 (require! (and (bound table) (= :long dtype) (= (count shape) (count at))) :index [id table])
                                 (doseq [[e d] (map vector at shape)] (check e) (require! (or (seq (tables e)) (affine/within? where axes e d)) :range [id table])))
                               (do (run! check (rest e))
                                   (require! (or (not= '* (first e)) (seq (tables e)) (affine/linear e)) :index [id e])))))]
      (check e))))

(defn- check-place!
  "The expressions `at` are a place in a value of `shape`, by proof, by the check of a
  table or because the read says what is outside."
  [facts bound axes at shape outside? id x]
  (require! (= (count at) (count shape)) :operand [id x])
  (doseq [[e d] (map vector at shape)]
    (check-index! facts bound axes e id)
    (require! (or outside? (seq (tables e)) (affine/within? (:where facts) axes e d)) :range [id x])))

(defn- check-equation! [writes {:keys [values equations sizes] :as facts} bound
                        [_ id results [kind attrs reads lambda] :as eq]]
  (let [{:keys [axes over identities dtypes order to]} attrs
        fold? (#{'reduce 'scan} kind)
        n (if (and fold? (vector? identities)) (count identities) 0)
        declared (set sizes)
        all (when (every? vector? [axes (or over [])]) (axes-of attrs))
        {:keys [effects aliases]} (equations id)
        out (mapv (comp :dtype values) results)]
    (require! (and (= (get writes id #{}) effects) (= {} aliases)) :effect id)
    (require! (and (unique? results) (not-any? bound results) (every? some? out)) :duplicate id)
    (require! (and (= (set (keys attrs)) (case kind map #{:axes} scatter-add #{:axes :to} #{:axes :over :identities :dtypes :order}))
                   (vector? all) (or (not fold?) (seq over))
                   (every? #(and (vector? %) (= 2 (count %)) (symbol? (first %)) (dimension? declared (second %))) all)
                   (unique? (map first all)))
              :domain id)
    (when fold?
      (require! (and (pos? n) (#{:left :right} order) (vector? dtypes) (= n (count dtypes))
                     (if (= 'scan kind) (and (= 1 (count over)) (< n (count results))) (= n (count results)))
                     (every? #(or (literal? %) (and (symbol? %) (bound %) (= [] (:shape (values %))))) identities)) :fold id)
      (require! (and (= dtypes (subvec out 0 n))
                     (every? (fn [[d x]] (if (symbol? x) (= d (:dtype (values x))) (literal-of? d x)))
                             (map vector dtypes identities))) :carrier id))
    (doseq [r reads]
      (if (vector? r)
        (let [[x at outside] r]
          (require! (bound x) :operand [id x])
          (check-place! facts bound all at (:shape (values x)) (some? outside) id x)
          (require! (or (nil? outside) (literal-of? (:dtype (values x)) outside)) :carrier [id x]))
        (check-index! facts bound all r id)))
    (if (= 'scatter-add kind)
      (let [[y & more] results {:keys [dtype shape]} (values y)]
        (require! (and (nil? more) (vector? to) (seq to) (every? index-expression? to) (floating dtype)) :scatter id)
        (check-place! facts bound all to shape false id y))
      (require! (every? true? (map #(same-shape? %1 (:shape (values %2))) (result-shapes kind attrs (count results)) results)) :shape id))
    (check-region! lambda (parameter-dtypes values eq) out id)
    (into bound results)))

(defn size-number
  "The number of an expression over sizes."
  [sizes e]
  (cond (symbol? e) (sizes e)
        (integer? e) e
        :else (apply (case (first e) + +' - -' * *') (map (partial size-number sizes) (rest e)))))

(defn- relation-names
  "The sizes in a relation."
  [[_ & sides]]
  (letfn [(names [e] (cond (symbol? e) [e] (seq? e) (mapcat names (rest e))))] (mapcat names sides)))

(defn broken-relation
  "The first relation in `:where` of a program that its sizes do not satisfy, or nil."
  [where sizes]
  (first (remove (partial affine/holds? (partial size-number sizes)) where)))

(defn- check-sizes!
  "Size parameters are fresh program-level names. One that no input shape
  mentions is free: the caller supplies it (see `free-sizes`). A region is a
  scope of its own that reads no size, so its parameters and locals may
  have the name of one."
  [{:keys [values equations inputs where] :as facts} body]
  (let [sizes (get facts :sizes [])
        declared (if (coll? sizes) (set sizes) #{})
        dims (concat (mapcat #(when (sequential? (:shape %)) (:shape %)) (vals values))
                     (mapcat (fn [[_ _ _ [_ attrs]]] (keep #(when (vector? %) (second %)) (axes-of attrs))) body))
        names (concat (keys values) (keys equations) inputs (map second body))]
    (require! (and (vector? sizes) (every? symbol? sizes) (unique? sizes)
                   (not-any? declared names)
                   (every? #(dimension? declared %) (filter symbol? dims))) :size :program)
    (require! (or (nil? where) (and (vector? where) (seq where) (every? (partial affine/relation? declared) where)
                                    ;; One of numbers alone holds or the program is for no sizes.
                                    (nil? (broken-relation (filter (comp empty? relation-names) where) {})))) :where :program)))

(defn- names
  "The names a program binds: inputs, sizes, equation ids, results, axes, and
  the parameters and locals of each lambda."
  [[_ {:keys [inputs sizes]} body]]
  (concat inputs (when (sequential? sizes) sizes)
          (mapcat (fn [[_ id results [_ {:keys [axes over]} _ [_ params [_ locals]]]]]
                    (concat [id] results (filter symbol? (mapcat #(when (sequential? %) (map first (filter vector? %))) [axes over]))
                            params (map second locals)))
                  body)))

(defn validate!
  "Return the original program after structural, lexical and shape checks.
  Every bound name is a simple symbol; operation heads are qualified."
  [program]
  (require! (and (seq? program) (dialect/valid? OrderedSOAC program)) :grammar :program)
  (let [[_ {:keys [values inputs equations effects] :as facts} body outs] program
        ids (mapv second body)]
    (require! (and (map? values) (map? equations) (vector? inputs) (every? map? (vals values))) :facts :program)
    (require! (every? simple-symbol? (names program)) :name :program)
    (check-sizes! facts body)
    (require! (and (every? symbol? inputs) (unique? inputs)
                   (every? (partial tensor? (set (sizes program))) (vals values))
                   (every? #(contains? values %) inputs)
                   (unique? ids) (= (set ids) (set (keys equations)))) :facts :program)
    (let [writes (check-destinations! facts body outs)
          _ (require! (= (reduce into #{} (vals writes)) effects) :facts :program)
          bound (reduce (partial check-equation! writes facts) (set inputs) body)]
      (require! (= bound (set (keys values))) :values :program)
      (require! (and (seq outs) (every? bound outs)) :outputs :program))
    program))

(defn place
  "The validated program with the array row `result` placed in the input
  `input`: a declared write, `[:write input]` in the effects of the
  writing equation and of the program. Values are unchanged; `interpret`
  returns the placed row as a value and mutates no argument."
  [[tag facts body outputs :as program] result input]
  (validate! program)
  (let [[_ id] (first (filter #(some #{result} (nth % 2)) body))
        write [:write input]]
    (validate!
     (list tag (cond-> (-> facts (assoc-in [:destinations result] input) (update :effects conj write))
                 id (update-in [:equations id :effects] conj write))
           body outputs))))

(defn finite-literals?
  "Check numeric literals in executable positions of validated equations.
  A backend restriction can use this without constraining interpretation."
  [[_ _ body]]
  (every? (fn [[_ _ _ [_ attrs reads lambda]]]
            (every? #(or (not (real-literal? %)) (Double/isFinite %))
                    (tree-seq sequential? seq [(:identities attrs) reads lambda])))
          body))

(defn select-value [flag yes no] (if (zero? flag) no yes))

(defn- compare-values [op args dtype]
  (literal dtype (if (apply (find-var op) args) 1 0)))

(defn region
  "Evaluate a checked region with the supplied scalar algebra
  {:apply (fn [op args dtype]) :select (fn [flag yes no dtype])
  :convert (fn [attrs x]) :constant :compare (fn [op args dtype])}, which gives
  the flag of a comparison at the carrier of its operands. `dtypes` are the parameter carriers
  (see `parameter-dtypes`); an operation or select receives the carrier of
  its result. Locals evaluate once in order. All results see the same
  incoming carry."
  [[_ params [_ locals results]] dtypes args {apply-op :apply :as algebra}]
  (let [types (into (zipmap params dtypes) (map (fn [[_ name d]] [name d])) locals)]
    (letfn [(term [env x]
              (cond (symbol? x) (get env x)
                    (literal? x) ((get algebra :constant identity) x)
                    :else
                    (let [[op a & xs] x]
                      (case op
                        convert ((get algebra :convert convert-value) a (term env (first xs)))
                        select (let [flag (if (and (seq? a) (scalar-op/comparison (first a)))
                                            ((get algebra :compare compare-values) (first a) (mapv #(term env %) (rest a))
                                                                                   (term-dtype types (second a)))
                                            (term env a))
                                     [yes no] (mapv #(term env %) xs)]
                                 ((get algebra :select (fn [f y n _] (select-value f y n)))
                                  flag yes no (term-dtype types x)))
                        (apply-op op (mapv #(term env %) (cons a xs)) (term-dtype types x))))))]
      (let [env (reduce (fn [env [_ name _ expr]] (assoc env name (term env expr)))
                        (zipmap params args) locals)]
        (mapv #(term env %) results)))))

(defn- elements [shape] (reduce *' shape))

(defn data
  "The elements of an interpreter value in a vector, the last axis fastest."
  [x]
  (cond (map? x) (:data x) (vector? x) x :else [x]))

(defn tensor
  "The interpreter value of elements in this order: a number, a vector, or for
  more axes {:shape :data}."
  [shape xs]
  (case (count shape) 0 (nth xs 0) 1 (vec xs) {:shape (vec shape) :data (vec xs)}))

(defn- shape-of [x] (cond (map? x) (:shape x) (vector? x) [(count x)] :else []))

(defn- place-in
  "The place of the indices `at` among the elements of a value of `shape`, or nil outside."
  [shape at]
  (reduce (fn [p [d i]] (if (< -1 i d) (+ (* p d) i) (reduced nil))) 0 (map vector shape at)))

(defn- indexer
  "The function of a point that an index expression is. `slot` has the place of each axis in a point."
  [shapes env slot e]
  (cond (integer? e) (constantly e)
        (symbol? e) (let [k (slot e)] (fn [p] (nth p k)))
        :else
        (let [[op & args] e]
          (if (= 'at op)
            (let [[table at] args at (mapv (partial indexer shapes env slot) at) shape (shapes table) xs (data (env table))]
              (fn [p] (let [k (place-in shape (map #(% p) at)) v (when k (nth xs k))]
                        (require! (and k (< (- most-elements) v most-elements)) :index table)
                        v)))
            (let [fs (mapv (partial indexer shapes env slot) args) f ({'+ + '- - '* *} op)]
              (fn [p] (reduce f (map #(% p) fs))))))))

(defn- reader [shapes env slot r]
  (if (vector? r)
    (let [[x at outside] r shape (shapes x) xs (data (env x)) at (mapv (partial indexer shapes env slot) at)
          tables (mapcat tables (second r))]
      (fn [p]
        (let [k (place-in shape (map #(% p) at))]
          (cond k (nth xs k)
                (some? outside) outside
                :else (require! false :index (or (first tables) x))))))
    (indexer shapes env slot r)))

(defn points
  "The points of the axes in order, the last one fastest."
  [axes]
  (if (some (comp zero? second) axes) []
      (reduce (fn [ps [_ n]] (for [p ps i (range n)] (conj p i))) [[]] axes)))

(defn operands-at
  "Given bound values and a checked leaf, read its operands at a logical point."
  [values env [_ _ _ [_ attrs reads]]]
  (let [slot (zipmap (map first (axes-of attrs)) (range))
        fetch (mapv (partial reader (update-vals values :shape) env slot) reads)]
    (fn [point] (mapv #(% point) fetch))))

(defn execute
  "`env` with the results of one equation. The shapes of `values` have no size."
  [algebra values env [_ _ results [kind {:keys [axes over identities order to] :as attrs} reads lambda] :as eq]]
  (let [shapes (update-vals values :shape)
        slot (zipmap (map first (axes-of attrs)) (range))
        dtypes (parameter-dtypes values eq)
        fetch (operands-at values env eq)
        row (fn [carry p] (region lambda dtypes (into carry (fetch p)) algebra))
        columns (fn [rows n] (mapv (fn [j] (mapv #(nth % j) rows)) (range n)))
        k (count identities)
        put (fn [env names columns] (into env (map (fn [x xs] [x (tensor (shapes x) xs)]) names columns)))
        mapped (points axes)
        steps (when (seq mapped) (points over))
        steps (if (= :right order) (reverse steps) steps)
        initial (mapv #(if (symbol? %) (env %) %) identities)]
    (case kind
      map (put env results (columns (mapv (partial row []) mapped) (count results)))
      scatter-add
      (let [[y] results {:keys [dtype shape]} (values y)
            zero ((get algebra :constant identity) (literal dtype 0))
            at (mapv (partial indexer shapes env slot) to)]
        (put env results
             [(reduce (fn [xs p]
                        (let [place (place-in shape (map #(% p) at))]
                          (require! place :index (or (first (mapcat tables to)) y))
                          (update xs place #((:apply algebra) scalar-op/accumulation [% (first (row [] p))] dtype))))
                      (vec (repeat (elements shape) zero)) mapped)]))
      (let [runs (mapv (fn [p]
                         (reduce (fn [[carry rows] q] (let [out (row carry (into p q))] [(subvec out 0 k) (conj rows (subvec out k))]))
                                 [initial []] steps))
                       mapped)
            rows (mapcat (fn [[_ rows]] (if (= :right order) (rseq rows) rows)) runs)]
        (-> env
            (put (take k results) (columns (map first runs) k))
            (put (drop k results) (columns rows (- (count results) k))))))))

(defn check-arguments!
  ([inputs shapes args] (check-arguments! :double inputs shapes args))
  ([dtype inputs shapes args]
   (require! (and (= (count inputs) (count shapes) (count args))
                  (every? (fn [[shape x]]
                            (and (if (next shape) (map? x) (= (vector? x) (= 1 (count shape))))
                                 (= shape (shape-of x)) (= (elements shape) (count (data x)))
                                 (every? (partial matches? dtype) (data x))))
                          (map vector shapes args))) :arguments :program)))

(defn map-names
  "The equation with `value` applied to the names of values in it, and `size` to those of sizes. An
  axis that has the name of a size hides it in index expressions. So one is renamed if it would hide
  a size that was another before."
  [value size [q id results [kind {:keys [axes over] :as attrs} reads lambda]]]
  (let [axis? (set (map first (concat axes over)))
        sizes (into #{} (comp (mapcat index-names) (remove axis?) (map size)) (concat (mapcat #(if (vector? %) (second %) [%]) reads) (:to attrs)))
        axis (reduce (fn [names i] (assoc names i (first (remove (some-fn sizes (set (vals names)) (disj axis? i)) (cons i (map #(symbol (str i "_" %)) (range)))))))
                     {} axis?)
        index (partial map-index value #(if (axis? %) (axis %) (size %)))
        domain (partial mapv (fn [[i n]] [(axis i) (size n)]))]
    (list q id (mapv value results)
          (list kind
                (cond-> (update attrs :axes domain)
                  over (update :over domain)
                  (:to attrs) (update :to (partial mapv index))
                  (:identities attrs) (update :identities (partial mapv #(if (symbol? %) (value %) %))))
                (mapv (fn [r] (if (vector? r) (let [[x at & outside] r] (into [(value x) (mapv index at)] outside)) (index r))) reads)
                lambda))))

(defn map-relations
  "The relations with `size` applied to the sizes, without those that say nothing."
  [size where]
  (into [] (comp (map (fn [[op a b]] [op (map-index identity size a) (map-index identity size b)])) (remove (fn [[_ a b]] (= a b))) (distinct)) where))

(defn related
  "The facts with those relations of `where` that say something of its sizes, and the sizes in
  them. `sizes` are all of a program, in their order."
  [{used :sizes :as facts} sizes where]
  (let [used (loop [used (set used)]
               (let [more (into used (comp (map relation-names) (filter (partial some used)) cat) where)] (if (= more used) used (recur more))))
        kept (filterv (comp (partial some used) relation-names) where)]
    (cond-> (dissoc facts :sizes :where)
      (seq used) (assoc :sizes (filterv used sizes))
      (seq kept) (assoc :where kept))))

(defn bind-sizes
  "Replace every size parameter by its non-negative integer in `binding`."
  [[tag facts body outputs :as program] binding]
  (validate! program)
  (require! (and (map? binding) (= (set (keys binding)) (set (sizes program)))
                 (every? nat-int? (vals binding))) :size :program)
  (when-let [r (broken-relation (:where (second program)) binding)] (require! false :size r))
  (let [dim #(get binding % %)]
    (validate!
     (list tag
           (-> facts (dissoc :sizes :where)
               (update :values update-vals #(update % :shape (partial mapv dim))))
           (mapv (partial map-names identity dim) body)
           outputs))))

(defn free-sizes
  "Size parameters that no input shape fixes, in declaration order. A
  pullback that reads only a seed has one: its caller passes the size."
  [[_ {:keys [inputs values]} :as program]]
  (filterv (complement (set (mapcat #(:shape (values %)) inputs))) (sizes program)))

(defn given-sizes
  "The sizes that a caller of flat arrays gives as numbers, in the order of declaration:
  those that are the length of no input with one axis."
  [[_ {:keys [inputs values]} :as program]]
  (filterv (complement (into #{} (comp (map #(:shape (values %))) (remove next) cat) inputs)) (sizes program)))

(defn elements
  "The number of elements for dimensions below `most-elements`, or that number if there are as many or more."
  [dimensions]
  (reduce (fn [p d] (min most-elements (* p d))) 1 dimensions))

(defn flat-sizes
  "The sizes of a program from the lengths of its arrays and those that are `given`. Every length is checked."
  [facts where arrays lengths given]
  (let [refuse! (fn [message data] (throw (ex-info message data)))]
    (doseq [[d n] given]
      (when-not (and (int? n) (< -1 n most-elements)) (refuse! "Not a size" {:reason :size :size d :given n})))
    (let [wide? #(next (:shape (facts %)))
          check! (fn [size expected n inputs]
                   (when-not (= expected n)
                     (refuse! "Array length differs from the program size" {:reason :size :size size :lengths [expected n] :inputs inputs})))
          [sizes] (reduce (fn [[sizes from] [id n]]
                            (let [[d] (:shape (facts id))]
                              (check! d (if (symbol? d) (get sizes d n) d) n (filterv some? [(from d) id]))
                              [(cond-> sizes (symbol? d) (assoc d n)) (cond-> from (symbol? d) (update d #(or % id)))]))
                          [given {}] (remove (comp wide? first) (map vector arrays lengths)))
          elements (fn [shape] (elements (map #(get sizes % %) shape)))]
      (doseq [shape (distinct (map :shape (vals facts)))]
        (when-not (< (elements shape) most-elements) (refuse! "More elements than an array may have" {:reason :size :size shape})))
      (doseq [[id n] (map vector arrays lengths) :when (wide? id) :let [{:keys [shape]} (facts id)]]
        (check! shape (elements shape) n [id]))
      (when-let [relation (broken-relation where sizes)]
        (refuse! "The sizes are not as the program needs them" {:reason :size :size relation}))
      sizes)))

(defn- indices
  "The index expressions evaluated by an equation, including positions read as numbers."
  [[_ _ _ [_ {:keys [to]} reads]]]
  (concat to (mapcat #(if (vector? %) (second %) [%]) reads)))

(defn checks-index?
  "Whether an equation reads or writes at a place that a table gives."
  [eq]
  (boolean (some (comp seq tables) (indices eq))))

(defn declined-extent
  "Decline an extent or element count too large for a JVM array, or an
  index calculation without a safe bound. Check before rewriting, since a
  rewrite can remove the equation and with it the failure."
  [[_ {:keys [values]} body]]
  (if-let [extent (->> (concat (mapcat (fn [[_ _ _ [_ attrs]]] (map second (axes-of attrs))) body)
                               (map #(reduce *' (filter integer? (:shape %))) (vals values)))
                       (some #(when (and (integer? %) (< Integer/MAX_VALUE %)) %)))]
    {:declined :extent :extent extent}
    (when-let [e (first (remove affine/magnitude (mapcat indices body)))]
      {:declined :index :expression e})))

(defn infer-sizes
  "Read the size binding from argument lengths, in input order. `given`
  supplies the free sizes and may repeat others; every length must agree."
  ([program args] (infer-sizes program args {}))
  ([program args given]
   (let [[_ {:keys [inputs values]}] program
         declared (set (sizes program))]
     (require! (and (sequential? args) (= (count inputs) (count args))) :arguments :program)
     (require! (and (map? given) (every? declared (keys given)) (every? nat-int? (vals given)))
               :size :program)
     (let [binding (reduce (fn [binding [id arg]]
                             (let [shape (:shape (values id)) found (shape-of arg)]
                               (if-not (some declared shape)
                                 binding
                                 (do (require! (= (count shape) (count found)) :arguments id)
                                     (reduce (fn [binding [d n]]
                                               (if (declared d)
                                                 (do (require! (= n (get binding d n)) :size d) (assoc binding d n))
                                                 binding))
                                             binding (map vector shape found))))))
                           given (map vector inputs args))]
       (doseq [d (sizes program)] (require! (contains? binding d) :size d))
       (when-let [r (broken-relation (:where (second program)) binding)] (require! false :size r))
       binding))))

(defn bind-arguments
  "The sizes of a valid program from interpreter arguments, each of which has
  to be of the carrier and the length of its input. The free sizes follow the inputs."
  [[_ {:keys [inputs values]} :as program] args]
  (let [[args given] (split-at (count inputs) args)
        free (free-sizes program)
        _ (require! (<= (count given) (count free)) :arguments :program)
        sizes (infer-sizes program args (zipmap free given))]
    (doseq [[id arg] (map vector inputs args)
            :let [{:keys [dtype shape]} (values id)]]
      (check-arguments! dtype [id] [(mapv #(get sizes % %) shape)] [arg]))
    sizes))

(defn interpret
  "The outputs for interpreter values (`tensor`). A symbolic program is bound to
  the shapes of the arguments first."
  ([program args] (interpret program args nil))
  ([program args algebra]
   (let [program (validate! program)
         sizes (bind-arguments program args)
         [_ {:keys [inputs values]} body outputs] (if (concrete? program) program (bind-sizes program sizes))
         algebra (or algebra {:apply (fn [op args dtype] (scalar-op/apply-op op dtype args))})]
     (mapv (reduce (partial execute algebra values)
                   (zipmap inputs args)
                   body)
           outputs))))
