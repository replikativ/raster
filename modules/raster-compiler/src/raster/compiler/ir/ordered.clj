(ns raster.compiler.ir.ordered
  "FP32 and FP64 fragment of TypedSOAC. Pointwise regions and bidirectional scans.
  Immutable tensors with explicit rank-zero captures, no alias promises or implicit effect roots.
  The one effect is a declared write: a row placed in an input array (`:destinations`, `place`).
  A region calls operations admitted by `raster.compiler.ir.scalar-op` at one carrier; only
  `(convert {:from f :to t} x)` changes the carrier of a value.
  A `:long` is a position. A region compares, chooses and carries it, and does no arithmetic on it.
  A value of the representation `{:kind :index}` is the array 0, 1, 2, … of its shape. It is no
  input, result or output, and has no storage: a loop that reads it reads the place it is at."
  (:require [pattern.nanopass.dialect :as dialect :refer [def-dialect]]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn real-literal? [x] (or (double? x) (instance? Float x)))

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
  "Exact widening, or round to nearest-even as the JVM's d2f."
  [{:keys [to]} x]
  (case to :double (double x) :float (unchecked-float x)))

(def-dialect OrderedSOAC
  (terminals [sym symbol?] [m map?] [z literal?])
  (Scalar [s :enforce]
          ?sym ?z
          (select ?s:flag ?s:yes ?s:no)
          (convert ?m ?s:x)
          (?sym:op (?:* ?s:args)))
  (Local [d :enforce] (let-value ?sym :double ?s) (let-value ?sym :float ?s) (let-value ?sym :long ?s))
  (Region [r :enforce] (region [(?:* d)] [(?:+ s)]))
  (Lambda [l :enforce] (lambda [(?:* ?sym:parameter)] ?r))
  (Operation [o :enforce]
             (gather ?m [?sym:data ?sym:indices] [])
             (scatter-add ?m [?sym:data ?sym:indices] [])
             (scalar ?m [(?:* ?sym:array)] [] ?l)
             (scan ?m [(?:* ?sym:array)] [(?:* ?sym:capture)] ?l)
             (map ?m [(?:* ?sym:array)] [(?:* ?sym:capture)] ?l)
             (reduce ?m [(?:* ?sym:array)] [(?:* ?sym:capture)] ?l))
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
       (<= (count shape) 1) (every? #(dimension? declared %) shape)
       (= #{} effects) (nil? logical-layout)
       (or (= {:kind :plain} representation)
           (and (= {:kind :index} representation) (= :long dtype) (= 1 (count shape))))
       (every? #(nil? (get value %)) [:memory-space :placement :sharding :ownership])
       (or (nil? (:attributes value)) (= {} (:attributes value)))))

(defn index-value? [value] (= {:kind :index} (:representation value)))

(defn index-values
  "Those of `values`, {name value}, that are positions of a loop."
  [values]
  (into {} (filter (comp index-value? val)) values))

(defn parameter-dtypes
  "Carriers of a lambda's parameters: carries (the fold's :dtypes), then
  elements and captures at the dtype of the operand each stands for."
  [values [_ _ _ [_ attrs arrays captures]]]
  (into (vec (:dtypes attrs)) (map (comp :dtype values)) (concat arrays captures)))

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
  [[_ params [_ locals results]] index in out id]
  (require! (and (= (count in) (count params)) (= (count out) (count results))
                 (unique? (conj params index))) :arity id)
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
                                (require! (and (= #{:from :to} (set (keys attrs))) (floating from)
                                               (floating to) (not= from to) (= to d)) :carrier [id op])
                                (check! types y from))
                      (let [{:keys [arity]} (scalar-op/operation op)]
                        (require! arity :operation [id op])
                        (require! (pos? arity) :arity [id op])
                        (require! (= arity (count args)) :arity [id op])
                        (require! (and (floating d) (scalar-op/accepts? op d)) :operation-dtype [id op])
                        (doseq [a args] (check! types a d)))))))]
    (let [types (reduce (fn [types [_ name d expr]]
                          (require! (and (not (types name)) (not= name index)) :shadow [id name])
                          (check! types expr d)
                          (assoc types name d))
                        (zipmap params in) locals)]
      (doseq [[x d] (map vector results out)] (check! types x d)))))

(defn operands
  "All value references of a checked equation, including dynamic fold seeds."
  [[_ _ _ [_ attrs arrays captures]]]
  (concat arrays captures (filter symbol? (:identities attrs))))

(defn differentiable-inputs [{:keys [inputs values]}]
  (filterv #(floating (:dtype (values %))) inputs))

(defn indexed-op? [op] (boolean (#{'gather 'scatter-add} op)))

(defn- check-indexed! [declared values bound [_ id results [kind attrs [x indices]]]]
  (let [groups (:groups attrs)
        rows (:shape (values indices))
        [from to] (if (= 'gather kind) [[groups] rows] [rows [groups]])]
    (require! (and (= #{:groups} (set (keys attrs))) (dimension? declared groups)
                   (= 1 (count results)) (bound indices) (= :long (:dtype (values indices))) (= 1 (count rows))
                   (bound x) (#{:float :double} (:dtype (values x)))
                   (same-shape? from (:shape (values x))) (same-shape? to (:shape (values (first results)))))
              :indexed id)
    (require! (= (:dtype (values x)) (:dtype (values (first results)))) :carrier id)))

(defn- check-destinations!
  "`:destinations` {result input}: the array row `result` of a `map` or
  `scan` equation is placed in the program input `input` of its dtype and
  shape. An iteration of either reads only its own lane of each array
  operand, before its stores. The old contents may be read by earlier
  equations and by the writer; the input is neither shared with another
  result nor a program output. Returns the declared writes per equation,
  `#{[:write input]}`. Captures and seeds are rank zero, so neither can be
  a destination."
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
             [_ id results [kind attrs]] (when j (body j))
             at [result input]
             {:keys [dtype shape]} (values result)]
         (refuse! (and j (#{'map 'scan} kind)
                       (<= (count (:identities attrs)) (.indexOf ^java.util.List results result))) :kind at)
         (refuse! (some #{input} inputs) :input at)
         (refuse! (and (seq shape) (= dtype (:dtype (values input)))
                       (same-shape? shape (:shape (values input)))) :type at)
         (refuse! (not-any? #{input} outputs) :output at)
         (refuse! (not-any? #(some #{input} (operands %)) (subvec body (inc j))) :later-read at)
         (update writes id (fnil conj #{}) [:write input])))
     {} (or destinations {}))))

(defn- check-equation! [writes {:keys [values equations] :as facts} bound
                         [_ id results [kind attrs arrays captures lambda] :as eq]]
  (let [{:keys [index extent accumulators identities dtypes order]} attrs
        fold? (#{'reduce 'scan} kind)
        scalar? (= 'scalar kind)
        n (if (and fold? (vector? accumulators)) (count accumulators) 0)
        shape (if scalar? [] [extent])
        declared (set (:sizes facts))
        facts (equations id)
        out (mapv (comp :dtype values) results)]
    (require! (and (= (get writes id #{}) (:effects facts)) (= {} (:aliases facts))) :effect id)
    (require! (and (unique? results) (not-any? bound results) (every? some? out)) :duplicate id)
    (if (indexed-op? kind)
      (check-indexed! declared values bound eq)
      (do
        (require! (and (symbol? index) (dimension? declared extent)
                       (every? #{:index :extent :attributes :accumulators :identities :dtypes :order}
                               (keys attrs))
                       (or (nil? (:attributes attrs))
                           (= {:stable-array-captures [] :pointwise-storage-inputs []} (:attributes attrs))))
                  :domain id)
        (when scalar? (require! (= 1 extent) :domain id))
        (if fold?
          (require! (and (pos? n) (if (= 'reduce kind)
                                    (and (= :left order) (= n (count results)))
                                    (and (#{:left :right} order) (<= n (count results))))
                         (vector? accumulators)
                         (= accumulators (vec (take n (second lambda))))
                         (vector? identities) (= n (count identities))
                         (every? #(or (literal? %) (and (symbol? %) (bound %) (= [] (:shape (values %)))))
                                 identities)
                         (vector? dtypes) (= n (count dtypes))) :fold id)
          (require! (every? #{:index :extent :attributes} (keys attrs)) :map id))
        (require! (every? #(and (bound %) (same-shape? shape (:shape (values %)))) arrays) :operand id)
        (require! (every? #(same-shape? (if (< % n) [] shape) (:shape (values (results %))))
                          (range (count results))) :shape id)
        (require! (every? #(and (bound %) (= [] (:shape (values %)))) captures) :capture id)
        (when fold?
          (require! (and (= dtypes (subvec out 0 n))
                         (every? (fn [[d x]] (if (symbol? x) (= d (:dtype (values x))) (literal-of? d x)))
                                 (map vector dtypes identities))) :carrier id))
        (check-region! lambda index (parameter-dtypes values eq) out id)))
    (into bound results)))

(defn- check-sizes!
  "Size parameters are fresh program-level names. One that no input shape
  mentions is free: the caller supplies it (see `free-sizes`). A region is a
  scope of its own that reads no size, so its index, parameters and locals may
  have the name of one."
  [{:keys [values equations inputs] :as facts} body]
  (let [sizes (get facts :sizes [])
        declared (if (coll? sizes) (set sizes) #{})
        dims (concat (mapcat #(when (sequential? (:shape %)) (:shape %)) (vals values))
                     (mapcat (fn [[_ _ _ [_ attrs]]] [(:extent attrs) (:groups attrs)]) body))
        names (concat (keys values) (keys equations) inputs (map second body))]
    (require! (and (vector? sizes) (every? symbol? sizes) (unique? sizes)
                   (not-any? declared names)
                   (every? #(dimension? declared %) (filter symbol? dims))) :size :program)))

(defn- names
  "The names a program binds: inputs, sizes, equation ids, results, and
  the index, parameters and locals of each lambda."
  [[_ {:keys [inputs sizes]} body]]
  (concat inputs (when (sequential? sizes) sizes)
          (mapcat (fn [[_ id results [_ attrs _ _ [_ params [_ locals]]]]]
                    (concat [id] results (when (contains? attrs :index) [(:index attrs)])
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
          positions (keys (index-values values))
          _ (require! (and (every? simple-symbol? positions) (not-any? (set positions) inputs)) :index :program)
          bound (reduce (partial check-equation! writes facts) (into (set inputs) positions) body)]
      (require! (= bound (set (keys values))) :values :program)
      (require! (and (seq outs) (every? #(and (bound %) (not (index-value? (values %)))) outs)) :outputs :program))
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
  (every? (fn [[_ _ _ [_ attrs _ _ lambda]]]
            (every? #(or (not (real-literal? %)) (Double/isFinite %))
                    (tree-seq sequential? seq [(:identities attrs) lambda])))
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

(defn- execute [algebra values env [_ _ results [kind attrs arrays captures lambda] :as eq]]
  (let [{:keys [extent identities order]} attrs
        dtypes (parameter-dtypes values eq)
        sources (mapv env arrays)
        constants (mapv env captures)]
    (case kind
      (gather scatter-add)
      (let [[data indices] sources
            groups (:groups attrs)
            dtype (:dtype (values (first results)))
            zero ((get algebra :constant identity) (literal dtype 0))]
        (require! (every? #(< -1 % groups) indices) :index (second arrays))
        (assoc env (first results)
               (if (= kind 'gather)
                 (mapv data indices)
                 (reduce-kv (fn [v i g] (update v g #((:apply algebra) scalar-op/accumulation [% (data i)] dtype)))
                            (vec (repeat groups zero)) indices))))
      scalar (into env (zipmap results (region lambda dtypes sources algebra)))
      (let [initial (mapv #(if (symbol? %) (env %) %) identities)
            k (count initial)
            indices (if (= :right order) (range (dec extent) -1 -1) (range extent))
            blank (vec (repeat extent nil))
            step (fn [[carry rows] i]
                   (let [args (into carry (map #(% i)) sources)
                         row (region lambda dtypes (into args constants) algebra)]
                     [(subvec row 0 k)
                      (mapv #(assoc %1 i %2) rows (subvec row k))]))
            [final rows] (reduce step [initial (vec (repeat (- (count results) k) blank))] indices)]
        (into env (zipmap results (into (vec final) rows)))))))

(defn check-arguments!
  ([inputs shapes args] (check-arguments! :double inputs shapes args))
  ([dtype inputs shapes args]
   (let [valid? (partial matches? dtype)]
     (require! (and (= (count inputs) (count shapes) (count args))
                    (every? (fn [[shape xs]]
                              (if (empty? shape) (valid? xs)
                                  (and (vector? xs) (= [(count xs)] shape) (every? valid? xs))))
                            (map vector shapes args))) :arguments :program))))

(defn bind-sizes
  "Replace every size parameter by its non-negative integer in `binding`."
  [[tag facts body outputs :as program] binding]
  (validate! program)
  (require! (and (map? binding) (= (set (keys binding)) (set (sizes program)))
                 (every? nat-int? (vals binding))) :size :program)
  (let [dim #(get binding % %)
        attrs (fn [a] (reduce #(if (contains? %1 %2) (update %1 %2 dim) %1) a [:extent :groups]))]
    (validate!
     (list tag
           (-> facts (dissoc :sizes)
               (update :values update-vals #(update % :shape (partial mapv dim))))
           (mapv (fn [[q id results [kind a & more]]]
                   (list q id results (apply list kind (attrs a) more)))
                 body)
           outputs))))

(defn free-sizes
  "Size parameters that no input shape fixes, in declaration order. A
  pullback that reads only a seed has one: its caller passes the size."
  [[_ {:keys [inputs values]} :as program]]
  (filterv (complement (set (mapcat #(:shape (values %)) inputs))) (sizes program)))

(defn declined-extent
  "The decline of a program with a constant extent, or a number of elements of
  one value, that is no index of a JVM array; else nil. Ask it of the program as
  given: a rewrite can remove the equation and with it the failure."
  [[_ {:keys [values]} body]]
  (when-let [extent (->> (concat (map (fn [[_ _ _ [_ attrs]]] (:extent attrs)) body)
                                 (map #(reduce *' (filter integer? (:shape %))) (vals values)))
                         (some #(when (and (integer? %) (< Integer/MAX_VALUE %)) %)))]
    {:declined :extent :extent extent}))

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
                             (let [[d] (:shape (values id))]
                               (if (declared d)
                                 (do (require! (vector? arg) :arguments id)
                                     (require! (= (count arg) (get binding d (count arg))) :size d)
                                     (assoc binding d (count arg)))
                                 binding)))
                           given (map vector inputs args))]
       (doseq [d (sizes program)] (require! (contains? binding d) :size d))
       binding))))

(defn bind-arguments
  "The sizes of a valid program from interpreter arguments, each of which has
  to be of the carrier and the length of its input."
  [[_ {:keys [inputs values]} :as program] args]
  (let [sizes (infer-sizes program args)]
    (doseq [[id arg] (map vector inputs args)
            :let [{:keys [dtype shape]} (values id) shape (mapv #(get sizes % %) shape)]]
      (if (= dtype :long)
        (require! (if (empty? shape) (int? arg) (and (vector? arg) (= shape [(count arg)]) (every? int? arg))) :index id)
        (check-arguments! dtype [id] [shape] [arg])))
    sizes))

(defn interpret
  "Arrays are vectors. Scans emit final scalars and rows at original indices.
  A symbolic program is bound to the argument lengths first."
  ([program args] (interpret program args nil))
  ([program args algebra]
   (let [program (validate! program)
         sizes (bind-arguments program args)
         [_ {:keys [inputs values]} body outputs] (if (concrete? program) program (bind-sizes program sizes))
         algebra (or algebra {:apply (fn [op args dtype] (scalar-op/apply-op op dtype args))})]
     (mapv (reduce (partial execute algebra values)
                   (into (update-vals (index-values values) #(vec (range (first (:shape %))))) (zipmap inputs args))
                   body)
           outputs))))
