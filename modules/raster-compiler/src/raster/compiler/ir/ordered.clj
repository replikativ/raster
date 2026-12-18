(ns raster.compiler.ir.ordered
  "Homogeneous FP32 or FP64 fragment of TypedSOAC. Pointwise regions and bidirectional scans.
  Immutable tensors with explicit rank-zero captures, no alias promises or implicit effect roots.
  A region calls operations admitted by `raster.compiler.ir.scalar-op`."
  (:require [pattern.nanopass.dialect :as dialect :refer [def-dialect]]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn real-literal? [x] (or (double? x) (instance? Float x)))

(defn precision
  "Floating carrier shared by all real ports of a validated program."
  [{:keys [values]}]
  (some (comp #{:float :double} :dtype) (vals values)))

(defn element-bytes [dtype] (case dtype :float 4 :double 8))

(defn literal [dtype x]
  (case dtype :float (unchecked-float x) :double (double x)))

(defn- matches? [dtype x]
  (case dtype :float (instance? Float x) :double (double? x)))

(def-dialect OrderedSOAC
  (terminals [sym symbol?] [m map?] [z real-literal?])
  (Scalar [s :enforce]
          ?sym ?z
          (select ?s:flag ?s:yes ?s:no)
          (?sym:op (?:* ?s:args)))
  (Local [d :enforce] (let-value ?sym :double ?s) (let-value ?sym :float ?s))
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
       (or (#{:double :float} dtype) (and (= :long dtype) (= 1 (count shape))))
       (<= (count shape) 1) (every? #(dimension? declared %) shape)
       (= #{} effects) (= {:kind :plain} representation) (nil? logical-layout)
       (every? #(nil? (get value %)) [:memory-space :placement :sharding :ownership])
       (or (nil? (:attributes value)) (= {} (:attributes value)))))

(defn- check-region! [[_ params [_ locals results]] index n results-count id dtype]
  (require! (and (= n (count params)) (= results-count (count results))
                 (unique? (conj params index))) :arity id)
  (letfn [(call! [[op & args]]
            (if (= 'select op)
              (require! (= 3 (count args)) :arity [id op])
              (let [{:keys [arity]} (scalar-op/operation op)]
                (require! arity :operation [id op])
                (require! (= arity (count args)) :arity [id op])
                (require! (scalar-op/accepts? op dtype) :operation-dtype [id op]))))
          (scope! [env x]
            (if (symbol? x)
              (require! (env x) :unbound [id x])
              (if (real-literal? x)
                (require! (matches? dtype x) :literal id)
                (do (call! x)
                    (doseq [arg (rest x)] (scope! env arg))))))]
    (let [bound (reduce (fn [env [_ name tag expr]]
                          (require! (= dtype tag) :local-type id)
                          (require! (and (not (env name)) (not= name index)) :shadow [id name])
                          (scope! env expr)
                          (conj env name))
                        (set params) locals)]
      (doseq [x results] (scope! bound x)))))

(defn operands
  "All value references of a checked equation, including dynamic fold seeds."
  [[_ _ _ [_ attrs arrays captures]]]
  (concat arrays captures (filter symbol? (:identities attrs))))

(defn differentiable-inputs [{:keys [inputs values]}]
  (filterv #(#{:float :double} (:dtype (values %))) inputs))

(defn indexed-op? [op] (boolean (#{'gather 'scatter-add} op)))

(defn- check-indexed! [declared values bound [_ id results [kind attrs [x indices]]]]
  (let [groups (:groups attrs)
        rows (:shape (values indices))
        [from to] (if (= 'gather kind) [[groups] rows] [rows [groups]])]
    (require! (and (= #{:groups} (set (keys attrs))) (dimension? declared groups)
                   (= 1 (count results)) (bound indices) (= :long (:dtype (values indices)))
                   (bound x) (#{:float :double} (:dtype (values x)))
                   (same-shape? from (:shape (values x))) (same-shape? to (:shape (values (first results)))))
              :indexed id)))

(defn- check-equation! [{:keys [values equations] :as facts} bound
                         [_ id results [kind attrs arrays captures lambda] :as eq]]
  (let [{:keys [index extent accumulators identities dtypes order]} attrs
        fold? (#{'reduce 'scan} kind)
        scalar? (= 'scalar kind)
        n (if (and fold? (vector? accumulators)) (count accumulators) 0)
        shape (if scalar? [] [extent])
        declared (set (:sizes facts))
        facts (equations id)
        dtype (:dtype (values (first results)))]
    (require! (and (= #{} (:effects facts)) (= {} (:aliases facts))) :effect id)
    (require! (and (unique? results) (not-any? bound results)
                   (every? #(#{:float :double} (:dtype (values %))) results)) :duplicate id)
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
                         (every? #(or (matches? dtype %)
                                      (and (symbol? %) (bound %) (= [] (:shape (values %)))))
                                 identities)
                         (vector? dtypes) (= dtypes (vec (repeat n dtype)))) :fold id)
          (require! (every? #{:index :extent :attributes} (keys attrs)) :map id))
        (require! (every? #(and (bound %) (#{:float :double} (:dtype (values %))) (same-shape? shape (:shape (values %)))) arrays) :operand id)
        (require! (every? #(same-shape? (if (< % n) [] shape) (:shape (values (results %))))
                          (range (count results))) :shape id)
        (require! (every? #(and (bound %) (= [] (:shape (values %)))) captures) :capture id)
        (check-region! lambda index (+ n (count arrays) (count captures)) (count results) id dtype)))
    (into bound results)))

(defn- check-sizes!
  "Size parameters are fresh program-level names. One that no input shape
  mentions is free: the caller supplies it (see `free-sizes`)."
  [{:keys [values equations inputs] :as facts} body]
  (let [sizes (get facts :sizes [])
        declared (if (coll? sizes) (set sizes) #{})
        dims (concat (mapcat #(when (sequential? (:shape %)) (:shape %)) (vals values))
                     (mapcat (fn [[_ _ _ [_ attrs]]] [(:extent attrs) (:groups attrs)]) body))
        names (concat (keys values) (keys equations) inputs (map second body)
                      (mapcat (fn [[_ _ _ [_ attrs _ _ lambda]]] (cons (:index attrs) (second lambda))) body))]
    (require! (and (vector? sizes) (every? symbol? sizes) (unique? sizes)
                   (not-any? declared names)
                   (every? #(dimension? declared %) (filter symbol? dims))) :size :program)))

(defn validate!
  "Return the original program after structural, lexical and shape checks."
  [program]
  (require! (and (seq? program) (dialect/valid? OrderedSOAC program)) :grammar :program)
  (let [[_ {:keys [values inputs equations effects] :as facts} body outs] program
        ids (mapv second body)]
    (require! (and (map? values) (map? equations) (vector? inputs) (every? map? (vals values))) :facts :program)
    (check-sizes! facts body)
    (require! (and (= #{} effects) (every? symbol? inputs) (unique? inputs)
                   (every? (partial tensor? (set (sizes program))) (vals values))
                   (every? #(contains? values %) inputs)
                   (unique? ids) (= (set ids) (set (keys equations)))) :facts :program)
    (require! (= 1 (count (disj (set (map :dtype (vals values))) :long))) :precision :program)
    (let [bound (reduce (partial check-equation! facts) (set inputs) body)]
      (require! (= bound (set (keys values))) :values :program)
      (require! (and (seq outs) (every? #(and (bound %) (#{:float :double} (:dtype (values %)))) outs)) :outputs :program))
    program))

(defn finite-literals?
  "Check numeric literals in executable positions of validated equations.
  A backend restriction can use this without constraining interpretation."
  [[_ _ body]]
  (every? (fn [[_ _ _ [_ attrs _ _ lambda]]]
            (every? #(or (not (real-literal? %)) (Double/isFinite %))
                    (tree-seq sequential? seq [(:identities attrs) lambda])))
          body))

(defn select-value [flag yes no] (if (zero? flag) no yes))

(defn region
  "Evaluate a checked region with the supplied scalar algebra
  {:apply (fn [op args]) :select :constant}. Locals evaluate once in
  order. All results see the same incoming carry."
  [[_ params [_ locals results]] args {apply-op :apply :as algebra}]
  (letfn [(term [env x]
            (cond (symbol? x) (get env x)
                  (real-literal? x) ((get algebra :constant identity) x)
                  :else
                  (let [[op & xs] x
                        vs (mapv #(term env %) xs)]
                    (if (= 'select op)
                      (let [[flag yes no] vs] ((get algebra :select select-value) flag yes no))
                      (apply-op op vs)))))]
    (let [env (reduce (fn [env [_ name _ expr]] (assoc env name (term env expr)))
                      (zipmap params args) locals)]
      (mapv #(term env %) results))))

(defn- execute [algebra env [_ _ results [kind attrs arrays captures lambda]]]
  (let [{:keys [extent identities order]} attrs
        sources (mapv env arrays)
        constants (mapv env captures)]
    (case kind
      (gather scatter-add)
      (let [[data indices] sources
            groups (:groups attrs)
            zero ((get algebra :constant identity) (:zero algebra 0.0))]
        (require! (every? #(< % groups) indices) :index (second arrays))
        (assoc env (first results)
               (if (= kind 'gather)
                 (mapv data indices)
                 (reduce-kv (fn [v i g] (update v g #((:apply algebra) 'raster.numeric/+ [% (data i)])))
                            (vec (repeat groups zero)) indices))))
      scalar (into env (zipmap results (region lambda sources algebra)))
      (let [initial (mapv #(if (symbol? %) (env %) %) identities)
            k (count initial)
            indices (if (= :right order) (range (dec extent) -1 -1) (range extent))
            blank (vec (repeat extent nil))
            step (fn [[carry rows] i]
                   (let [args (into carry (map #(% i)) sources)
                         row (region lambda (into args constants) algebra)]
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

(defn infer-sizes
  "Read the size binding from argument lengths, in input order. `given`
  supplies the free sizes and may repeat others; every length must agree."
  ([program args] (infer-sizes program args {}))
  ([program args given]
   (let [[_ {:keys [inputs values]}] (validate! program)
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

(defn interpret
  "Arrays are vectors. Scans emit final scalars and rows at original indices.
  A symbolic program is bound to the argument lengths first."
  ([program args] (interpret program args nil))
  ([program args algebra]
   (let [program (validate! program)
         [_ {:keys [inputs values] :as facts} body outputs]
         (if (concrete? program) program (bind-sizes program (infer-sizes program args)))
         dtype (precision facts)
         algebra (or algebra {:apply (fn [op args] (scalar-op/apply-op op dtype args))})
         algebra (assoc algebra :zero (literal dtype 0))]
     (require! (= (count inputs) (count args)) :arguments :program)
     (doseq [[id arg] (map vector inputs args)
             :let [{:keys [dtype shape]} (values id)]]
       (if (= dtype :long)
         (require! (and (vector? arg) (= shape [(count arg)]) (every? nat-int? arg)) :index id)
         (check-arguments! dtype [id] [shape] [arg])))
     (mapv (reduce (partial execute algebra) (zipmap inputs args) body) outputs))))
