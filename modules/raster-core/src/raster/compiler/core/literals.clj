(ns raster.compiler.core.literals
  "The literal pass: decides the carrier of every literal value of a method
  body and writes each conversion into its source
  (design/v0.3/numerical-model.md, \"Literals\").

  A forward walk over the expanded source gives each expression a node:
  `:form`, its converted source; `:kind`, what is known of its value; and
  `:tail` on a literal value whose number stands inside the form (`do`,
  `let*`, `if`), so that a conversion goes to the number and leaves what is
  evaluated before it in place. A kind is one of

    {:tag t}                          a value of dispatch tag t, with
                                      {:fn {:tags :ret}} on a typed function
    {:lit :decimal|:integer :const v} a literal value, held as a double or a
                                      long. `:const` only on a number and on
                                      a name bound to one
    {:unknown reason}                 a value without a static type
    {:none true}                      no value: `recur`, `throw`"
  (:require [raster.compiler.core.applicability :as applicability]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.types :as types]
            [raster.compiler.ir.form :as form]))

;; ================================================================
;; The rule
;; ================================================================

(def carriers
  "The number carriers, each promoting to every later one."
  '[int long float double])

(def ^:private rank (zipmap carriers (range)))

(defn carrier? [tag] (contains? rank tag))
(defn floating? [tag] (contains? '#{float double} tag))

(defn default-carrier
  "The carrier a literal value of kind k is held and computed at."
  [k]
  (if (= :decimal (:lit k)) 'double 'long))

(defn fit
  "The carrier a literal value of kind k takes where it meets carrier c: c,
  but a decimal beside an integer makes both `double`."
  [k c]
  (if (and (= :decimal (:lit k)) (carrier? c) (not (floating? c))) 'double c))

(defn join-carriers
  "The one tag of `tags`, or the carrier their carriers promote to."
  [tags]
  (let [tags (distinct tags)]
    (cond (= 1 (count tags)) (first tags)
          (and (seq tags) (every? carrier? tags)) (apply max-key rank tags))))

(defn literal-call?
  "Whether a call of literal values of `kinds` is one itself: its generic
  returns the operands' carrier at every carrier they all fit. `return`
  gives the result tag at a vector of tags."
  [return kinds]
  (let [cs (filter (fn [c] (every? #(= c (fit % c)) kinds)) carriers)]
    (boolean (and (seq kinds) (seq cs)
                  (every? #(= % (return (vec (repeat (count kinds) %)))) cs)))))

(defn constant-at
  "The number v at carrier c, rounded to nearest, as `:value`. `:refused` is
  `:constant-range` where a finite v would become infinite or a nonzero one
  zero, and `:constant-inexact` where c cannot hold an integer v."
  [v c]
  (let [x (case c
            double (double v)
            float (unchecked-float v)
            long (when (instance? Long v) v)
            int (when (and (instance? Long v) (<= Integer/MIN_VALUE v Integer/MAX_VALUE)) (int v))
            nil)
        finite? #(Double/isFinite (double %))]
    (cond
      (nil? x) {:refused :constant-inexact}
      (and (finite? v) (or (not (finite? x)) (not= (zero? v) (zero? x)))) {:refused :constant-range}
      (and (integer? v) (floating? c) (not (== (bigdec v) (BigDecimal. (double x)))))
      {:value x :refused :constant-inexact}
      :else {:value x})))

(defn- joint
  "The kind of literal values taken together: decimal when one of them is."
  [kinds]
  {:lit (if (some #(= :decimal (:lit %)) kinds) :decimal :integer)})

(defn- operand-carrier
  "The carrier the typed operands of a call promote to. An array counts with
  its elements, and an integer beside an array is an index."
  [kinds]
  (let [scalars (filter carrier? (map :tag kinds))
        elements (filter carrier? (keep #(types/primitive-array-element-types (:tag %)) kinds))]
    (join-carriers (if (seq elements) (concat elements (filter floating? scalars)) scalars))))

(defn- join-kinds
  "The kind of the parts of a carry: literal while all of them are, else the
  carrier the typed ones promote to."
  [kinds]
  (let [parts (remove :none kinds)
        literals (filter :lit parts)
        others (distinct (remove :lit parts))
        c (join-carriers (map :tag others))]
    (cond (empty? parts) {:none true}
          (some :unknown others) (first (filter :unknown others))
          (empty? others) (joint literals)
          (and (= 1 (count others)) (empty? literals)) (first others)
          (carrier? c) {:tag (fit (joint literals) c)}
          :else {:unknown :parts})))

;; ================================================================
;; Nodes and conversions
;; ================================================================

(def ^:private converter
  '{int raster.numeric/to-int long raster.numeric/to-long
    float raster.numeric/to-float double raster.numeric/to-double})

(defn- same
  "`out` with the metadata of `form`."
  [form out]
  (with-meta (apply list out) (meta form)))

(defn- bind [ctx names kinds] (update ctx :env into (map vector names kinds)))

(defn- note! [ctx reason form op kinds]
  (vswap! (:notes ctx) conj
          {:reason reason :form form :op op
           :operands (mapv #(or (:tag %) (:lit %) :unknown) kinds)}))

(defn- place
  "The form of a literal value with `f`, node to form, applied to the
  expressions that give its number."
  [node f]
  (if-let [tail (:tail node)] (tail f) (f node)))

(defn- number-at [ctx {:keys [form kind]} c]
  (let [{:keys [const]} kind
        {:keys [value refused]} (when const (constant-at const c))]
    (cond (= c (default-carrier kind)) form
          (not= c (fit kind c)) (do (note! ctx :decimal-at-integer form nil [kind {:tag c}]) form)
          refused (do (note! ctx refused form nil [kind {:tag c}]) form)
          const value
          :else (list (converter c) form))))

(defn- at
  "The form of a node where a value of carrier c is wanted. A literal value
  is converted and a narrower typed one widened."
  [ctx {:keys [form kind] :as node} c]
  (cond (:lit kind) (place node #(number-at ctx % c))
        (and (carrier? (:tag kind)) (carrier? c) (< (rank (:tag kind)) (rank c)))
        (list (converter c) form)
        :else form))

(defn- as-literal
  "A literal value as a part of literal kind k: an integer in a decimal
  whole becomes a double."
  [ctx {:keys [form kind tail] :as node} k]
  (cond (= (:lit kind) (:lit k)) node
        tail (let [tail (fn [f] (tail #(f (as-literal ctx % k))))]
               {:form (tail :form) :kind k :tail tail})
        :else {:form (number-at ctx node 'double)
               :kind (cond-> k (:const kind) (assoc :const (double (:const kind))))}))

(defn- for-kind
  "The form of a node as a part of a whole of kind k."
  [ctx node k]
  (let [literal? (:lit (:kind node))]
    (cond (and literal? (:lit k)) (:form (as-literal ctx node k))
          (carrier? (:tag k)) (at ctx node (:tag k))
          :else (:form node))))

(defn- through
  "The node of a form whose value is that of `node`; `build` makes the form
  from the node's."
  [node build]
  (cond-> {:form (build (:form node)) :kind (dissoc (:kind node) :const)}
    (:lit (:kind node)) (assoc :tail (fn [f] (build (place node f))))))

(defn- branches
  "The node of a form whose value is that of one of `nodes`. Beside one
  carrier the literal branches are converted to it."
  [ctx form nodes build]
  (let [live (remove :none (map :kind nodes))
        literals (filter :lit live)
        others (distinct (remove :lit live))
        plain (build (mapv :form nodes))
        head (first form)]
    (cond
      (empty? live) {:form plain :kind {:none true}}
      (empty? others)
      (let [k (joint literals)
            nodes (mapv #(if (:lit (:kind %)) (as-literal ctx % k) %) nodes)
            tail (fn [f] (build (mapv #(if (:lit (:kind %)) (place % f) (:form %)) nodes)))]
        {:form (tail :form) :kind k :tail tail})
      (:void ctx) {:form plain :kind {:unknown :void}}
      (and (= 1 (count others)) (empty? literals)) {:form plain :kind (first others)}
      (and (= 1 (count others)) (carrier? (:tag (first others))))
      (let [c (fit (joint literals) (:tag (first others)))]
        {:form (build (mapv #(at ctx % c) nodes)) :kind {:tag c}})
      :else
      (do (when (and (seq literals) (or (some :unknown others) (every? (comp carrier? :tag) others)))
            (note! ctx :beside-unknown form head live))
          {:form plain :kind {:unknown :branches}}))))

;; ================================================================
;; Kinds of tags, classes and values
;; ================================================================

(def ^:private nothing {:tag 'void})

(defn- tag-kind [tag]
  (let [tag (get types/boxed->primitive-tag tag tag)]
    (if (or (nil? tag) ('#{Object Number} tag)) {:unknown :undeclared} {:tag tag})))

(defn- declared-kind
  "The kind of a parameter from its annotation and dispatch tag."
  [annotation tag]
  (if-let [{:keys [param-tags ret-tag]} (types/annotation->fn-info annotation)]
    {:tag tag :fn {:tags param-tags :ret ret-tag}}
    (tag-kind tag)))

(def ^:private primitive-tag
  (into {} (map (fn [[tag c]] [c tag])) types/tag->java-class))

(def ^:private boxed-tag
  (into {} (map (fn [[tag c]] [c tag])) types/primitive-info))

(defn- class-tag [^Class c]
  (or (primitive-tag c)
      (let [simple (symbol (.getSimpleName c))]
        (when (contains? @inf/field-type-registry simple) simple))
      (symbol (.getName c))))

(defn- class-kind
  "The kind of a value declared to be of class c. A boxed one may be nil."
  [^Class c]
  (if (or (boxed-tag c) (= Object c) (= Number c)) {:unknown :undeclared} {:tag (class-tag c)}))

(defn- value-kind [v]
  (if (nil? v) nothing {:tag (or (boxed-tag (class v)) (class-tag (class v)))}))

(defn- tag-class ^Class [tag]
  (or (types/tag->java-class tag)
      (try (let [c (types/tag->check-class tag false)] (when-not (= Object c) c))
           (catch Exception _ nil))))

(defn- hint-kind
  "The kind a `:tag` hint declares. A boxed one may be nil."
  [tag]
  (cond (class? tag) (class-kind tag)
        (and (symbol? tag) (not (types/boxed->primitive-tag tag))) (tag-kind tag)
        :else {:unknown :undeclared}))

(defn- binder-kind [sym] (hint-kind (:tag (meta sym))))

(defn- resolve-class ^Class [ctx sym]
  (when-not (contains? (:env ctx) sym)
    (let [c (mex/resolve-head (:ns ctx) sym)] (when (class? c) c))))

(defn- field-kind [receiver field]
  (or (some-> (get-in @inf/field-type-registry [(:tag receiver) field]) tag-kind)
      (when-let [c (some-> (:tag receiver) tag-class)]
        (try (class-kind (.getType (.getField c (munge field)))) (catch Exception _ nil)))
      {:unknown :field}))

;; ================================================================
;; Signatures: the parameter and result tags a call may have
;; ================================================================

(defn- agree
  "Both maps merged, nil when one is nil or they differ at a key."
  [a b]
  (when (and a b (every? (fn [[k v]] (= v (get a k v))) b)) (merge a b)))

(defn- bind-variables
  "The type variables `tvs` of a parameter annotation at an operand of kind
  k: {} when it names none that k decides, nil when k does not match."
  [annotation {:keys [tag fn]} tvs]
  (let [[head a b] (when (sequential? annotation) annotation)
        element (types/primitive-array-element-types tag)]
    (cond (nil? tag) {}
          (tvs annotation) {annotation tag}
          (and (= 'Array head) (tvs a)) (when element {a element})
          (and (= 'Fn head) (some tvs (flatten [a b])))
          (when (= (count a) (count (:tags fn)))
            (reduce agree {} (map #(bind-variables %1 {:tag %2} tvs)
                                  (conj (vec a) b) (conj (vec (:tags fn)) (:ret fn)))))
          :else {})))

(defn- template-signature
  "The signature of a parametric template at operands of `kinds`. A variable
  that only literal values reach takes their fit at c."
  [{:keys [type-var-list annotations ret-annotation]} kinds c]
  (let [tvs (set type-var-list)]
    (when-let [bound (reduce agree {} (map #(bind-variables %1 %2 tvs) annotations kinds))]
      (let [open (fn [[a k]] (and (tvs a) (:lit k) (not (contains? bound a))))
            met (group-by first (filter open (map vector annotations kinds)))
            bound (into bound (map (fn [[v pairs]]
                                     (let [k (joint (map second pairs))]
                                       [v (fit k (or c (default-carrier k)))])))
                        met)
            tag (fn [annotation]
                  (let [a (dispatch/substitute-type-var annotation bound)]
                    (when-not (some tvs (flatten [a])) (types/annotation->tag a nil))))]
        {:tags (mapv tag annotations) :ret (when ret-annotation (tag ret-annotation))}))))

(defn- memo
  "A value looked up once per call of the pass."
  [ctx key f]
  (let [found (get @(:memo ctx) key ::none)]
    (if (= ::none found)
      (let [v (f)] (vswap! (:memo ctx) assoc key v) v)
      found)))

(defn- templates [v n]
  (filter #(= n (count (:annotations %))) (get @dispatch/parametric-registry (symbol v))))

(defn- method-tags [v n]
  (map :tags (get @(:raster.core/dispatch-table (meta v)) n)))

(defn- signatures [ctx v kinds c]
  (let [n (count kinds)]
    (concat (memo ctx [:methods v n] #(mapv (fn [tags] {:tags tags}) (method-tags v n)))
            (keep #(template-signature % kinds c) (templates v n)))))

(defn- return-tag
  "The declared result of the method a call of the generic v selects for
  typed operands of exactly these kinds."
  [ctx v kinds]
  (let [tags (mapv :tag kinds)]
    (memo ctx [:return v kinds]
          #(when (every? some? tags)
             (binding [*ns* (:ns ctx)]
               (or (:return-tag (dispatch/selected-call-signature
                                 (symbol v) tags (inf/registered-call-selection (symbol v) tags)))
                   (some (fn [t] (let [s (template-signature t kinds nil)]
                                   (when (= tags (:tags s)) (:ret s))))
                         (templates v (count tags)))))))))

(defn- open? [tag] (contains? '#{Object java.lang.Object java.lang.Number} tag))

(defn- accepts?
  "Whether a parameter of tag p takes a typed operand of kind k. A generic
  widens an `int` to `long`; `host` widens every carrier, and its value
  `:only` converts any, as for a method without overloads. `Number` takes no
  carrier here: a method for numbers in general is not a method at the
  operands' carriers."
  [host p {:keys [tag] :as k}]
  (cond (or (nil? p) (open? p) (= p tag)) true
        (and (carrier? p) (carrier? tag)) (case host
                                                :only true
                                                :overloaded (<= (rank tag) (rank p))
                                                nil (= '[int long] [tag p]))
        (carrier? tag) false
        (= 'void tag) (not (contains? types/primitive-info p))
        (:fn k) (contains? @types/fn-interface-by-name p)
        :else (let [pc (tag-class p) tc (tag-class tag)]
                (boolean (and pc tc (applicability/assignable-from? pc tc))))))

(defn- choose
  "The carrier of each literal operand (nil for the others) in one of
  `signatures`: its fit at c where a method has it, else the parameter all
  matching methods agree on. Methods whose parameters are the typed operands'
  tags hide the others. Beside an unknown operand all methods must agree.
  `open` is the carrier for an `Object` parameter: `:meet` or `:hold`."
  [signatures kinds c {:keys [open host]}]
  (let [typed? (fn [match] (fn [{:keys [tags]}]
                             (every? true? (map #(or (nil? (:tag %2)) (match %1 %2)) tags kinds))))
        matching (filter (typed? #(accepts? host %1 %2)) signatures)
        exact (filter (typed? #(= %1 (:tag %2))) matching)
        held (default-carrier (joint kinds))
        wish (fn [k] (fit k (or c held)))
        cell (fn [p k]
               (cond (not (:lit k)) :other
                     (carrier? p) (when (= p (fit k p)) p)
                     (or (open? p) (= 'Number p)) (if (= :hold open) (default-carrier k) (wish k))))
        rows (distinct (filter #(every? some? %)
                               (map #(mapv cell (:tags %) kinds) (or (seq exact) matching))))
        row (when (seq rows)
              (apply mapv (fn [k & column]
                            (cond (some #{(wish k)} column) (wish k)
                                  (apply = column) (first column)))
                     kinds rows))]
    (when (and (some #{row} rows)
               (or (= 1 (count rows)) (not-any? :unknown kinds)))
      (mapv #(when (carrier? %) %) row))))

;; ================================================================
;; Calls
;; ================================================================

(defn- as-written [form] {:form form :kind {:unknown :as-written}})

(defn- applied
  "The node of a call of `head` with its literal operands at `tags`, and any
  other operand whose tag is given there widened to it. A refused constant
  leaves the call without a kind."
  [ctx form head nodes tags kind]
  (let [notes (count @(:notes ctx))
        forms (mapv #(if %2 (at ctx %1 %2) (:form %1)) nodes tags)]
    {:form (same form (cons head forms))
     :kind (if (= notes (count @(:notes ctx))) kind {:unknown :refused})}))

(defn- plain
  "The node of a call whose operands need no conversion."
  [form nodes kind]
  {:form (same form (cons (first form) (map :form nodes))) :kind kind})

(defn- undecided [ctx reason form op nodes]
  (note! ctx reason form op (map :kind nodes))
  (plain form nodes {:unknown reason}))

(defn- typed-call
  "A generic call without a literal operand. One whose operands are all
  numbers or arrays needs a method at their carriers."
  [ctx form v nodes]
  (let [kinds (mapv :kind nodes)
        tags (mapv :tag kinds)
        kind (tag-kind (return-tag ctx v kinds))
        selected (when (every? some? tags)
                   (binding [*ns* (:ns ctx)] (:tags (inf/registered-call-selection (symbol v) tags))))]
    (if (and (:unknown kind) (some carrier? tags)
             (every? #(or (carrier? %) (types/primitive-array-element-types %)) tags)
             (if selected (some #{'Number} selected) (empty? (templates v (count tags)))))
      (undecided ctx :no-method form (symbol v) nodes)
      (plain form nodes kind))))

(defn- generic-call
  "A call of a generic at an arity it has."
  [ctx form v nodes]
  (let [kinds (mapv :kind nodes)
        c (operand-carrier kinds)
        pick (fn [kinds c] (choose (signatures ctx v kinds c) kinds c {:open :meet}))
        finish (fn [tags]
                 (applied ctx form (first form) nodes tags
                          (tag-kind (return-tag ctx v (mapv #(if %1 {:tag %1} %2) tags kinds)))))
        decimal? (some #(= :decimal (:lit %)) kinds)]
    (cond
      (not-any? :lit kinds) (typed-call ctx form v nodes)

      (and (every? :lit kinds) (literal-call? #(return-tag ctx v (mapv tag-kind %)) kinds))
      (let [k (joint kinds)]
        {:form (same form (cons (first form) (map #(:form (as-literal ctx % k)) nodes))) :kind k})

      :else
      (or (some-> (pick kinds c) finish)
          ;; A decimal beside an integer: both become double.
          (when (and decimal? c (not (floating? c)) (not-any? :unknown kinds)
                     (not-any? (comp types/primitive-array-element-types :tag) kinds))
            (let [wide (mapv #(if (carrier? (:tag %)) {:tag 'double} %) kinds)]
              (when-let [tags (pick wide 'double)]
                (finish (mapv #(or %1 (when (carrier? (:tag %2)) 'double)) tags kinds)))))
          (undecided ctx
                     (cond (some :unknown kinds) :beside-unknown
                           (and decimal? c (not (floating? c))) :decimal-at-integer
                           :else :no-method)
                     form (symbol v) nodes)))))

(defn- link-chain
  "`(f a b c)` as `(if (f a b) (f b c) false)`, each operand evaluated first
  and once, when every link is a Boolean; nil otherwise."
  [ctx form nodes call]
  (let [named (mapv (fn [{:keys [form kind] :as node}]
                      (if (or (number? form) (contains? (:env ctx) form))
                        [node]
                        (let [g (gensym "operand__")] [{:form g :kind (dissoc kind :const)} g form])))
                    nodes)
        notes (volatile! [])
        links (mapv #(call (assoc ctx :notes notes) %) (partition 2 1 (map first named)))
        bindings (into [] (mapcat rest) named)]
    (when (every? #(= 'boolean (:tag (:kind %))) links)
      (vswap! (:notes ctx) into @notes)
      (let [body (reduce (fn [later link] (list 'if link later false)) (reverse (map :form links)))]
        {:form (same form (if (seq bindings) (list 'let* bindings body) body)) :kind {:tag 'boolean}}))))

(defn- call-of-generic
  "More operands than any method takes are nested binary calls, folded or
  chained as the generic declares. Any other wrong count stays as written."
  [ctx form v nodes]
  (let [n (count nodes)
        variadic (when (> n 2) (:raster.core/variadic (meta v)))
        binary (fn [ctx pair] (generic-call ctx (list* (first form) (map :form pair)) v (vec pair)))]
    (cond
      (or (seq (method-tags v n)) (seq (templates v n))) (generic-call ctx form v nodes)
      (= :fold variadic) (update (reduce #(binary ctx [%1 %2]) nodes) :form #(same form %))
      (= :chain variadic) (or (link-chain ctx form nodes binary)
                              (if (some (comp :lit :kind) nodes)
                                (undecided ctx :beside-unknown form (symbol v) nodes)
                                (plain form nodes {:unknown :links})))
      :else (as-written form))))

(defn- signature-call
  "A call with the parameter types `signatures`, of a host method, a
  constructor or a typed function. `rebuild` makes its form."
  [ctx form op signatures nodes rebuild]
  (let [kinds (mapv :kind nodes)
        c (operand-carrier kinds)
        host (if (next signatures) :overloaded :only)
        options {:open :hold :host host}
        typed-tag #(when (carrier? (:tag %)) 'double)
        tags (when (some :lit kinds)
               (or (choose signatures kinds c options)
                   (when (and c (= 'double (fit (joint kinds) c)))
                     (some->> (choose signatures (mapv #(if (typed-tag %) {:tag 'double} %) kinds) c options)
                              (mapv #(or %2 (typed-tag %1)) kinds)))))
        operands (map #(or %1 (:tag %2)) (or tags (repeat nil)) kinds)
        accepted (filter (fn [{:keys [tags]}]
                           (every? true? (map #(or (nil? %2) (accepts? host %1 {:tag %2})) tags operands)))
                         signatures)
        rets (distinct (map :ret (or (seq (filter #(= operands (:tags %)) accepted)) accepted)))]
    (when (and (nil? tags) (some :lit kinds) (seq signatures))
      (note! ctx (if (some :unknown kinds) :beside-unknown :no-method) form op kinds))
    {:form (rebuild (if tags
                      (mapv #(if %2 (at ctx %1 %2) (:form %1)) nodes tags)
                      (mapv :form nodes)))
     :kind (if (= 1 (count rets)) (first rets) {:unknown :host-method})}))

(defn- executables
  "Signatures of the methods or constructors `ms` with n parameters."
  [ms n ret]
  (for [^java.lang.reflect.Executable m ms :when (= n (.getParameterCount m))]
    {:tags (mapv #(or (boxed-tag %) (class-tag %)) (.getParameterTypes m)) :ret (ret m)}))

(defn- method-signatures [ctx ^Class c method static? n]
  (memo ctx [:host c method static? n]
        #(vec (executables (filter (fn [^java.lang.reflect.Method m]
                                     (and (= method (.getName m)) (not (.isBridge m))
                                          (= static? (java.lang.reflect.Modifier/isStatic (.getModifiers m)))))
                                   (.getMethods c))
                           n (fn [^java.lang.reflect.Method m] (class-kind (.getReturnType m)))))))

(def ^:private host-arithmetic
  "The arithmetic of `clojure.core` by the host method its calls compile to,
  with the operator `source-arithmetic/binary-plan` knows it by or the rule
  of its result."
  {"add" "+" "minus" "-" "multiply" "*" "divide" "/"
   "quotient" :comparison "remainder" :comparison
   "inc" :operand "dec" :operand "abs" :operand "max" :operand "min" :operand
   "lt" 'boolean "lte" 'boolean "gt" 'boolean "gte" 'boolean "equiv" 'boolean
   "isZero" 'boolean "isPos" 'boolean "isNeg" 'boolean})

(defn- arithmetic-call
  "Host arithmetic: literal operands meet the typed ones as in a generic
  call, and the result is the bytecode compiler's."
  [ctx form method nodes rebuild]
  (let [rule (host-arithmetic method)
        kinds (mapv :kind nodes)
        c (or (operand-carrier kinds) (when (every? :lit kinds) (default-carrier (joint kinds))))
        wide? (and (= :operand rule) c (some #(= :decimal (:lit %)) kinds))
        tags (mapv #(cond (:lit %) (if c (fit % c) (default-carrier %))
                          (and wide? (carrier? (:tag %))) (fit (joint kinds) (:tag %))
                          :else (:tag %))
                   kinds)
        number? (every? carrier? tags)
        [a b] (map (comp keyword name) (when number? tags))
        kind (cond (symbol? rule) {:tag rule}
                   (not number?) {:unknown :operand}
                   (= :operand rule) (if (apply = tags) {:tag (first tags)} {:unknown :operand})
                   (= :comparison rule) {:tag (symbol (name (arithmetic/comparison-carrier a b)))}
                   (nil? b) {:tag (first tags)}
                   :else {:tag (symbol (name (:result-carrier (arithmetic/binary-plan rule a b))))})]
    (if (and (some :lit kinds) (some :unknown kinds))
      (do (note! ctx :beside-unknown form (symbol method) kinds)
          {:form (rebuild (mapv :form nodes)) :kind kind})
      {:form (rebuild (mapv #(if (or (:lit (:kind %1)) wide?) (at ctx %1 %2) (:form %1)) nodes tags))
       :kind kind})))

(declare walk walk-value)

(defn- static-call [ctx form ^Class c method nodes rebuild]
  (if (and (#{clojure.lang.Numbers clojure.lang.Util} c) (host-arithmetic method))
    (arithmetic-call ctx form method nodes rebuild)
    (signature-call ctx form (symbol (.getName c) method)
                    (method-signatures ctx c (munge method) true (count nodes)) nodes rebuild)))

(defn- inline-call
  "A call the compiler replaces by the inline expansion of its Var. The
  expansion is walked over names for the operands, and the operands take the
  carriers their names take there."
  [ctx form v nodes]
  (let [kinds (mapv #(dissoc (:kind %) :const) nodes)
        {:keys [kind tags notes]}
        (memo ctx [:inline v kinds]
              #(let [names (repeatedly (count kinds) gensym)
                     notes (volatile! [])
                     expansion (binding [*unchecked-math* false] (apply (:inline (meta v)) names))
                     out (walk-value (-> ctx (assoc :notes notes) (bind names kinds))
                                     (mex/expand-scoped expansion (:ns ctx) names))
                     conversions (into {} (for [f (tree-seq coll? seq (:form out))
                                                :when (and (seq? f) (= 2 (count f)))
                                                [c to] converter :when (= to (first f))]
                                            [(second f) c]))]
                 {:kind (:kind out) :tags (mapv conversions names) :notes (distinct (map :reason @notes))}))]
    (doseq [reason notes] (note! ctx reason form (symbol v) kinds))
    (applied ctx form (first form) nodes tags kind)))

(defn- constructor-call [ctx form ^Class c nodes rebuild]
  (let [kind {:tag (class-tag c)}]
    (assoc (signature-call ctx form (symbol (.getName c))
                           (executables (.getConstructors c) (count nodes) (constantly kind)) nodes rebuild)
           :kind kind)))

(defn- function-call
  "A call of something that declares its one signature. It is left as
  written at a wrong arity."
  [ctx form op {:keys [tags ret]} nodes rebuild]
  (if (= (count tags) (count nodes))
    (let [kind (tag-kind ret)]
      (assoc (signature-call ctx form op [{:tags tags :ret kind}] nodes rebuild) :kind kind))
    (as-written form)))

(defn- hinted-signature
  "The signature a function's argument list declares. Only a primitive hint
  is a typed parameter."
  [v n]
  (let [arglist (first (filter #(and (= n (count %)) (not-any? #{'&} %)) (:arglists (meta v))))]
    {:tags (mapv #(let [t (:tag (meta %))] (if ('#{double long} t) t 'Object))
                 (or arglist (repeat n nil)))
     :ret (hint-kind (or (:tag (meta arglist)) (:tag (meta v))))}))

(defn- takes?
  "Whether the function in v declares a call with n operands."
  [v n]
  (let [arglists (:arglists (meta v))]
    (or (empty? arglists)
        (some #(if (some #{'&} %) (<= (- (count %) 2) n) (= n (count %))) arglists))))

(defn- var-call [ctx form v nodes]
  (let [m (meta v) n (count nodes)
        inline? (fn [n] (and (:inline m) (or (nil? (:inline-arities m)) ((:inline-arities m) n))))
        rebuild #(same form (cons (first form) %))
        {:raster.core/keys [dispatch-table deftm-tags return-tag value-constructor]} m]
    (cond
      dispatch-table (call-of-generic ctx form v nodes)
      (not (takes? v n)) (as-written form)
      (inline? n) (inline-call ctx form v nodes)
      (and (> n 2) (inline? 2)
           (= {:tag 'boolean} (:kind (inline-call (assoc ctx :notes (volatile! [])) form v
                                                  (repeat 2 {:form 0 :kind {:tag 'long}})))))
      (link-chain ctx form nodes #(inline-call %1 (list* (first form) (map :form %2)) v (vec %2)))
      value-constructor (constructor-call ctx form (:class value-constructor) nodes rebuild)
      deftm-tags (function-call ctx form (symbol v) {:tags deftm-tags :ret return-tag} nodes rebuild)
      :else (signature-call ctx form (symbol v) [(hinted-signature v n)] nodes rebuild))))

(defn- member-call
  "Field access or a method call on an instance or a class."
  [ctx form target member args rebuild]
  (let [c (when (symbol? target) (resolve-class ctx target))
        receiver (if c {:form target :kind {:tag (class-tag c)}} (walk-value ctx target))
        nodes (mapv #(walk-value ctx %) args)
        member (name member)
        build #(rebuild (:form receiver) %)
        field (when (empty? args)
                (field-kind (:kind receiver) (cond-> member (.startsWith member "-") (subs 1))))
        host (or c (some-> (:tag (:kind receiver)) tag-class))]
    (cond
      (and (= "invk" member) (:fn (:kind receiver)))
      (function-call ctx form target (:fn (:kind receiver)) nodes build)
      (or (.startsWith member "-") (and field (not (:unknown field)))) {:form (build []) :kind field}
      c (static-call ctx form c member nodes build)
      host (signature-call ctx form (symbol member)
                           (method-signatures ctx host (munge member) false (count nodes)) nodes build)
      :else {:form (build (mapv :form nodes)) :kind {:unknown :host-call}})))

(defn- walk-call [ctx [head & args :as form]]
  (let [text (when (symbol? head) (str head))
        local (when text (get-in ctx [:env head]))
        v (when-not local (mex/resolve-head (:ns ctx) head))
        nodes #(mapv (partial walk-value ctx) args)
        rebuild #(same form (cons head %))
        class-of #(some->> text (re-matches %) second symbol (resolve-class ctx))
        constructed (class-of #"([^/]*[^./])\.")
        static (class-of #"([^/]+)/.+")
        [_ member] (some->> text (re-matches #"\.([^./].*)"))]
    (cond
      (:fn local) (function-call ctx form head (:fn local) (nodes) rebuild)
      local (plain form (nodes) {:unknown :local-call})
      (and (var? v) (:macro (meta v))) (do (note! ctx :unknown-form form (symbol v) []) (as-written form))
      (var? v) (var-call ctx form v (nodes))
      (and member (seq args)) (member-call ctx form (first args) member (rest args)
                                           #(rebuild (cons %1 %2)))
      constructed (constructor-call ctx form constructed (nodes) rebuild)
      static (static-call ctx form static (name head) (nodes) rebuild)
      text (plain form (nodes) {:unknown :unresolved})
      (keyword? head) (let [nodes (nodes)]
                        (plain form nodes (field-kind (:kind (first nodes)) (name head))))
      :else (let [f (walk-value ctx head)
                  form (same form (cons (:form f) args))]
              (if-let [signature (:fn (:kind f))]
                (function-call ctx form 'fn signature (nodes) #(same form (cons (:form f) %)))
                (plain form (nodes) {:unknown :call}))))))

;; ================================================================
;; Forms
;; ================================================================

(defn- value-context
  "The context of an expression whose value is used, out of tail position."
  [ctx]
  (dissoc ctx :void :target))

(defn- walk-value [ctx form] (walk (value-context ctx) form))
(defn- walk-effect [ctx form] (:form (walk (assoc (value-context ctx) :void true) form)))

(defn- walk-body
  "The node of a body; `build` makes the form around it from its forms."
  [ctx forms build]
  (if (empty? forms)
    {:form (build []) :kind nothing}
    (let [statements (mapv #(walk-effect ctx %) (butlast forms))]
      (through (walk ctx (last forms)) #(build (conj statements %))))))

(defn- settle
  "Repeat the walk of a loop or fold until the kinds of its carries stop
  growing. `step` walks it with the carries at given kinds and returns, with
  what it built, the `:parts` of each carry: the kinds of its seed and
  updates. Parts without a type count only once the others have settled,
  since they may get one from a carry that is still growing; a carry whose
  first seed had none then starts from its parts. A method missing at the
  settled carriers is what leaves a carry untyped, so it stays reported."
  [ctx kinds step]
  (loop [kinds kinds, all? false]
    (let [notes (volatile! [])
          {:keys [parts] :as run} (step (assoc ctx :notes notes) kinds)
          counted (if all? parts (map #(remove :unknown %) parts))
          late? (fn [k ps] (and (not all?) (:unknown k) (not= :parts (:unknown k))
                                (not-any? :unknown ps)))
          grown (mapv #(join-kinds (if (late? %1 %3) %2 (cons %1 %2))) kinds counted parts)]
      (when (and all? (not= grown kinds))
        (vswap! (:notes ctx) into (filter #(= :no-method (:reason %)) @notes)))
      (cond (not= grown kinds) (recur grown all?)
            (and (not all?) (some :unknown (apply concat parts))) (recur kinds true)
            :else (do (vswap! (:notes ctx) into @notes)
                      (doseq [[k ps] (map vector kinds parts) :when (and (:unknown k) (some :lit ps))]
                        (note! ctx :beside-unknown (:source run) (first (:source run)) ps))
                      run)))))

(defn- settle-fold
  "The initial value and the update of a fold over carry `acc`, converted to
  the carry's kind, and that kind. `ctx` binds the other names of `body`."
  [ctx form acc init inner body]
  (let [seed (walk-value ctx init)]
    (settle ctx [(dissoc (:kind seed) :const)]
            (fn [ctx [k]]
              (let [seed (walk-value ctx init)
                    update (walk-value (assoc (bind inner [acc] [k]) :notes (:notes ctx)) body)]
                {:parts [[(:kind seed) (:kind update)]] :source form :kind k
                 :init (for-kind ctx seed k) :body (for-kind ctx update k)})))))

(defn- held-carrier [k] (if (:lit k) (default-carrier k) (when (carrier? (:tag k)) (:tag k))))

(defn- with-element
  "Record the carrier of a map's body on its form."
  [form k]
  (cond-> form (held-carrier k) (vary-meta assoc :raster.type/element (held-carrier k))))

(defn- array-kind [k]
  (if-let [c (held-carrier k)] {:tag (types/primitive->array-tag c)} {:unknown :map-body}))

(defmulti ^:private walk-form
  "The node of a special form or kept form, by its canonical head. `scope`
  describes the names a kept form binds (`macroexpand/kept-form`)."
  (fn [_ctx op _form _scope] op))

(defmethod walk-form :default [ctx op form _]
  (note! ctx :unknown-form form op [])
  (as-written form))

(defmethod walk-form 'quote [_ _ form _] {:form form :kind (value-kind (second form))})
(defmethod walk-form 'var [_ _ form _] {:form form :kind {:tag 'clojure.lang.Var}})

(defmethod walk-form 'do [ctx _ form _]
  (walk-body ctx (rest form) #(same form (cons 'do %))))

(defn- bind-locals
  "The context after sequential bindings, and the converted bindings."
  [ctx bindings]
  (reduce (fn [[ctx bound] [s init]]
            (let [{:keys [form kind]} (walk-value ctx init)
                  hint (binder-kind s)]
              [(bind ctx [s] [(if (and (:unknown kind) (:tag hint)) hint kind)])
               (conj bound s form)]))
          [ctx []] (partition 2 bindings)))

(defmethod walk-form 'let* [ctx _ [head bindings & body :as form] _]
  (let [[ctx bound] (bind-locals ctx bindings)]
    (walk-body ctx body #(same form (list* head bound %)))))

(defmethod walk-form 'if [ctx _ [_ test then & [else :as more] :as form] _]
  (let [;; The nil that ends a `cond` with an `:else` is never the value.
        end? (and (nil? else) (= :then (form/constant-if-branch test)))
        nodes [(walk ctx then) (cond end? {:form nil :kind {:none true}}
                                     (seq more) (walk ctx else)
                                     :else {:form nil :kind nothing})]
        test (:form (walk-value ctx test))]
    (branches ctx form nodes
              (fn [[then else]] (same form (list* 'if test then (when (seq more) [else])))))))

(defmethod walk-form 'case* [ctx _ [head test shift mask default clauses & more :as form] _]
  (let [test (:form (walk-value ctx test))
        nodes (into [(walk ctx default)] (map (comp #(walk ctx %) second val)) clauses)]
    (branches ctx form nodes
              (fn [[default & arms]]
                (same form (list* head test shift mask default
                                  (into (empty clauses) (map (fn [[k [constant]] arm] [k [constant arm]]) clauses arms))
                                  more))))))

(defmethod walk-form 'try [ctx _ form _]
  (let [ctx (dissoc ctx :target)
        clause? #(and (seq? %) (#{'catch 'finally} (first %)))
        [body clauses] (split-with (complement clause?) (rest form))
        catches (filter #(= 'catch (first %)) clauses)
        finally (map (fn [c] (same c (cons 'finally (map #(walk-effect ctx %) (rest c)))))
                     (filter #(= 'finally (first %)) clauses))
        nodes (into [(walk-body ctx body identity)]
                    (map (fn [[head c e & body :as clause]]
                           (walk-body (bind ctx [e] [(if-let [c (resolve-class ctx c)] (class-kind c) {:unknown :class})])
                                      body #(same clause (list* head c e %)))))
                    catches)]
    (branches ctx form nodes
              (fn [[body & catches]] (same form (concat ['try] body catches finally))))))

(defmethod walk-form 'loop* [ctx _ [head bindings & body :as form] _]
  (let [names (vec (take-nth 2 bindings))
        inits (take-nth 2 (rest bindings))
        seed-in (fn [ctx kinds]
                  ;; A later initial value reads the slot of an earlier carry.
                  (first (reduce (fn [[seeds ctx] [s init i]]
                                   (let [seed (walk-value ctx init)]
                                     [(conj seeds seed)
                                      (bind ctx [s] [(or (get kinds i) (dissoc (:kind seed) :const))])]))
                                 [[] ctx] (map vector names inits (range)))))
        {:keys [seeds body]}
        (settle ctx (mapv #(dissoc (:kind %) :const) (seed-in (assoc ctx :notes (volatile! [])) nil))
                (fn [ctx kinds]
                  (let [updates (volatile! (mapv (constantly []) names))
                        seeds (seed-in ctx kinds)
                        body (walk-body (-> ctx (bind names kinds)
                                            (assoc :target {:kinds kinds :updates updates}))
                                        body vec)]
                    {:parts (mapv #(cons (:kind %1) %2) seeds @updates) :source form
                     :seeds (mapv #(for-kind ctx %1 %2) seeds kinds) :body body})))]
    (through body #(same form (list* head (vec (interleave names seeds)) %)))))

(defmethod walk-form 'recur [ctx _ [head & args :as form] _]
  (let [{:keys [kinds updates]} (:target ctx)
        nodes (mapv #(walk-value ctx %) args)]
    (assoc (cond (nil? kinds) {:form (same form (cons head (map :form nodes)))}
                 (not= (count kinds) (count nodes)) (as-written form)
                 :else (do (vswap! updates #(mapv conj % (map :kind nodes)))
                           {:form (same form (cons head (map #(for-kind ctx %1 %2) nodes kinds)))}))
           :kind {:none true})))

(defn- walk-function
  "The arities or methods of a function-like form, whose parameters have the
  types they are hinted with. `self` is the number of leading parameters
  that `recur` does not rebind."
  [ctx form self]
  (let [{:keys [scopes rebuild]} (form/scope-info form)]
    (rebuild (mapv (fn [{:keys [binders body] :as scope}]
                     (let [kinds (mapv binder-kind binders)
                           inner (-> (value-context ctx) (bind binders kinds)
                                     (assoc :target {:kinds (vec (drop self kinds))
                                                     :updates (volatile! [])}))]
                       (assoc scope :body (:form (walk-body inner body vec)))))
                   scopes)
             [])))

(defmethod walk-form 'fn* [ctx _ form _]
  (let [self (second form)]
    {:form (walk-function (cond-> ctx (symbol? self) (bind [self] [{:unknown :function}])) form 0)
     :kind {:unknown :function}}))

(defmethod walk-form 'reify* [ctx _ form _]
  {:form (walk-function ctx form 1) :kind {:unknown :function}})

(defmethod walk-form 'letfn* [ctx _ [head bindings & body :as form] _]
  (let [names (take-nth 2 bindings)
        ctx (bind ctx names (repeat {:unknown :function}))
        inits (map #(:form (walk-value ctx %)) (take-nth 2 (rest bindings)))]
    (walk-body ctx body #(same form (list* head (vec (interleave names inits)) %)))))

(defmethod walk-form 'ftm [ctx _ form {:keys [scopes rebuild]}]
  (let [[before [_ & after]] (split-with (complement vector?) form)
        parameters (first (filter vector? form))
        {:keys [params annotations]} (types/parse-typed-params parameters)
        annotation (if (= :- (first after)) (second after) (types/meta-type-annotation parameters))
        ret (when annotation (types/annotation->tag annotation nil))
        tags (types/extract-tags params annotations)
        kinds (mapv declared-kind annotations tags)
        inner (-> (value-context ctx) (bind (rest before) (repeat {:unknown :function}))
                  (bind params kinds) (assoc :target {:kinds kinds :updates (volatile! [])}))
        {:keys [kind] :as body} (walk-body inner (:body (first scopes)) vec)]
    {:form (rebuild [(assoc (first scopes) :body
                            (if (and (:lit kind) (carrier? ret)) (at ctx body ret) (:form body)))] [])
     :kind {:tag (:iface-name (types/ensure-fn-interface! tags))
            :fn {:tags tags :ret (or ret (held-carrier kind) (:tag kind))}}}))

(defmethod walk-form 'throw [ctx _ form _]
  {:form (same form (list 'throw (:form (walk-value ctx (second form))))) :kind {:none true}})

(defn- walk-monitor [ctx _ [head & args :as form] _]
  {:form (same form (cons head (map #(:form (walk-value ctx %)) args))) :kind nothing})
(defmethod walk-form 'monitor-enter [ctx op form scope] (walk-monitor ctx op form scope))
(defmethod walk-form 'monitor-exit [ctx op form scope] (walk-monitor ctx op form scope))

(defmethod walk-form 'set! [ctx _ [_ target value :as form] _]
  (let [{:keys [kind] :as target} (walk-value ctx target)
        value (walk-value ctx value)]
    {:form (same form (list 'set! (:form target) (for-kind ctx value kind)))
     :kind (if (:lit (:kind value)) kind (:kind value))}))

(defmethod walk-form 'new [ctx _ [_ c & args :as form] _]
  (let [nodes (mapv #(walk-value ctx %) args)
        build #(same form (list* 'new c %))]
    (if-let [resolved (resolve-class ctx c)]
      (constructor-call ctx form resolved nodes build)
      {:form (build (map :form nodes)) :kind {:unknown :class}})))

(defmethod walk-form '. [ctx _ [_ target member & args :as form] _]
  (if (and (seq? member) (empty? args))
    (member-call ctx form target (first member) (rest member)
                 #(same form (list '. %1 (same member (cons (first member) %2)))))
    (member-call ctx form target member args #(same form (list* '. %1 member %2)))))

(defmethod walk-form 'dotimes [ctx _ _ {:keys [scopes outer rebuild]}]
  (let [[{:keys [binders body] :as scope}] scopes
        inner (bind ctx binders [{:tag 'long}])]
    {:form (rebuild [(assoc scope :body (mapv #(walk-effect inner %) body))]
                    (mapv #(:form (walk-value ctx %)) outer))
     :kind nothing}))

;; ---- array forms -------------------------------------------------

(defn- bind-elements
  "The context of a body where the names of `arrays` stand for one element.
  A computing form reads a narrow element as a `long`."
  [ctx arrays compute?]
  (bind (value-context ctx) arrays
        (map (fn [s]
               (let [tag (get-in ctx [:env s :tag])]
                 (tag-kind (when tag
                             (or (when compute? (types/array-tag->compute-cast tag))
                                 (types/primitive-array-element-types tag))))))
             arrays)))

(defn- walk-outer [ctx outer] (mapv #(:form (walk-value ctx %)) outer))

(defmethod walk-form 'raster.core/broadcast [ctx _ _ {:keys [scopes outer rebuild]}]
  (let [[{:keys [binders body] :as scope}] scopes
        {:keys [form kind]} (walk (bind-elements ctx binders true) (first body))]
    {:form (with-element (rebuild [(assoc scope :body [form])] (walk-outer ctx outer)) kind)
     :kind (array-kind kind)}))

(defn- walk-array-fold [ctx form {:keys [scopes outer rebuild]} compute?]
  (let [[{[acc & arrays] :binders [body] :body :as scope}] scopes
        run (settle-fold ctx form acc (first outer) (bind-elements ctx arrays compute?) body)]
    (assoc run :form (rebuild [(assoc scope :body [(:body run)])]
                              (into [(:init run)] (walk-outer ctx (rest outer)))))))

(defmethod walk-form 'raster.core/reduce! [ctx _ form scope]
  (select-keys (walk-array-fold ctx form scope true) [:form :kind]))

(defmethod walk-form 'raster.core/scan [ctx _ form scope]
  (let [{:keys [form kind]} (walk-array-fold ctx form scope false)]
    {:form (with-element form kind) :kind (array-kind kind)}))

(defmethod walk-form 'raster.core/muladd [ctx _ _ {:keys [scopes rebuild]}]
  (walk-body ctx (:body (first scopes)) #(rebuild [{:body %}] [])))

(defn- walk-indexed
  "A `raster.par` form whose bodies see one index. Its value is that of the
  argument that says its type, when it has one."
  [ctx op form {:keys [scopes outer rebuild]}]
  (let [walk-in (if (= 'raster.par/map-void! op) #(array-map :form (walk-effect %1 %2)) walk-value)
        bodies (mapv (fn [{:keys [binders body]}]
                       (mapv #(walk-in (bind ctx binders (repeat {:tag 'long})) %) body))
                     scopes)
        [k & others] (map :kind (apply concat bodies))
        typed-by (:return-type-arg (form/form-info (cons op (rest form))))
        out (rebuild (mapv #(assoc %1 :body (mapv :form %2)) scopes bodies) (walk-outer ctx outer))]
    {:form (cond-> out (and k (empty? others)) (with-element k))
     :kind (cond typed-by (:kind (walk-value (assoc ctx :notes (volatile! [])) (nth form (inc typed-by))))
                 (= 'raster.par/map op) (if-let [like (second outer)] (:kind (walk-value ctx like)) (array-kind k))
                 :else {:unknown :array-form})}))

(doseq [op '[map map! pmap map2! map-void! stencil! butterfly! scatter! gather rng-fill!
             active-ids! collect! reduce-by-key atomic-add!]]
  (defmethod walk-form (symbol "raster.par" (name op)) [ctx op form scope]
    (walk-indexed ctx op form scope)))

(defmethod walk-form 'raster.core/stencil! [ctx _ form {:keys [scopes outer rebuild]}]
  (let [[{:keys [body] :as scope}] scopes
        body (walk-value (bind ctx '[i] [{:tag 'long}]) (first body))]
    {:form (with-element (rebuild [(assoc scope :body [(:form body)])] (walk-outer ctx outer)) (:kind body))
     :kind (get-in ctx [:env (first (second form))] {:unknown :array-form})}))

(defn- walk-par-fold [ctx op form {:keys [scopes outer rebuild]}]
  (let [[{[acc i] :binders [body] :body :as scope}] scopes
        reduce? (= 'raster.par/reduce op)
        slot (if reduce? 0 1)
        {:keys [init body kind]} (settle-fold ctx form acc (nth outer slot)
                                              (bind (value-context ctx) [i] [{:tag 'long}]) body)
        out (rebuild [(assoc scope :body [body])] (assoc (walk-outer ctx outer) slot init))]
    (if reduce?
      {:form out :kind kind}
      {:form (with-element out kind) :kind (:kind (walk-value ctx (first outer)))})))

(doseq [op '[reduce scan scan-exclusive]]
  (defmethod walk-form (symbol "raster.par" (name op)) [ctx op form scope]
    (walk-par-fold ctx op form scope)))

(defn- accumulator-kind
  "The kind an accumulator's declared `dtype` names. `:element` is that of
  the elements of `output`."
  [ctx dtype output]
  (let [c (if (= :element dtype)
            (types/primitive-array-element-types (get-in ctx [:env output :tag]))
            (symbol (name dtype)))]
    (if (carrier? c) {:tag c} {:unknown :dtype})))

(defn- walk-for-kinds [ctx forms kinds] (mapv #(for-kind ctx (walk-value ctx %1) %2) forms kinds))

(defmethod walk-form 'raster.par/product-reduce! [ctx _ form _]
  (let [[head outputs components segments i bound locals results parameters
         combine-locals combined algebra] form
        kinds (mapv (fn [[_ _ dtype] output] (accumulator-kind ctx dtype output)) components outputs)
        ctx (value-context ctx)
        inner (-> ctx (bind (cons i (map first segments)) (repeat {:tag 'long}))
                  (bind (map first components) kinds))
        region (fn [ctx locals results]
                 (let [[ctx locals] (bind-locals ctx locals)] [locals (walk-for-kinds ctx results kinds)]))
        [locals results] (region inner locals results)
        [combine-locals combined]
        (region (bind inner (mapcat identity parameters) (mapcat #(repeat 2 %) kinds)) combine-locals combined)
        [bound & bounds] (walk-outer ctx (cons bound (map second segments)))]
    {:form (same form [head outputs
                       (mapv #(assoc %1 1 %2) components (walk-for-kinds ctx (map second components) kinds))
                       (mapv #(assoc %1 1 %2) segments bounds)
                       i bound locals results parameters combine-locals combined algebra])
     :kind nothing}))

(defmethod walk-form 'raster.par/segmented-fold-map! [ctx _ form _]
  (let [[head outputs segments i extent folds results] form
        ctx (value-context ctx)
        inner (bind ctx (cons i (map first segments)) (repeat {:tag 'long}))
        [inner folds] (reduce (fn [[inner out] [acc identity dtype extent step & request]]
                                (let [kind (accumulator-kind ctx dtype (first outputs))
                                      then (bind inner [acc] [kind])
                                      [identity] (walk-for-kinds ctx [identity] [kind])
                                      [step] (walk-for-kinds then [step] [kind])]
                                  [then (conj out (into [acc identity dtype (:form (walk-value inner extent)) step]
                                                        request))]))
                              [inner []] folds)
        [extent & bounds] (walk-outer ctx (cons extent (map second segments)))]
    {:form (same form [head outputs (mapv #(assoc %1 1 %2) segments bounds) i extent folds
                       (walk-outer inner results)])
     :kind nothing}))

;; ================================================================
;; The walk
;; ================================================================

(defn- symbol-kind
  "The kind of a free name. A number in a Var is a value of its class, not a
  literal."
  [ctx sym]
  (let [v (mex/resolve-head (:ns ctx) sym)
        c (when (and (nil? v) (namespace sym)) (resolve-class ctx (symbol (namespace sym))))]
    (cond (and (var? v) (bound? v) (not (:dynamic (meta v))) (number? @v)) (value-kind @v)
          c (try (class-kind (.getType (.getField ^Class c (name sym))))
                 (catch Exception _ {:unknown :symbol}))
          :else {:unknown :symbol})))

(defn- walk [ctx form]
  (cond
    (symbol? form) {:form form :kind (or (get-in ctx [:env form]) (symbol-kind ctx form))}
    (instance? Double form) {:form form :kind {:lit :decimal :const form}}
    (instance? Long form) {:form form :kind {:lit :integer :const form}}
    (and (seq? form) (seq form))
    (let [head (first form)
          kept (mex/kept-form form (:ns ctx) (:env ctx))]
      (cond
        (and (symbol? head) (special-symbol? head))
        (if (mex/well-formed? form) (walk-form ctx head form nil) (as-written form))
        (:scope kept) (walk-form ctx (:op kept) form (:scope kept))
        kept (do (note! ctx :unknown-form form (:op kept) []) (as-written form))
        :else (walk-call ctx form)))
    (and (coll? form) (not (seq? form)) (not (record? form)))
    {:form (mex/rebuild-collection
            form (mapv #(:form (walk-value ctx %)) (if (map? form) (mapcat identity form) form)))
     :kind (value-kind form)}
    :else {:form form :kind (value-kind form)}))

(defn- run
  "Convert a body where `names` have `kinds`. `target` holds the kinds that
  a `recur` of the body rebinds."
  [ns names kinds target body ret]
  (let [ns (the-ns ns)
        notes (volatile! [])
        ctx {:ns ns :env (zipmap names kinds) :notes notes :memo (volatile! {}) :target target}
        {:keys [kind] :as node} (walk-body ctx (mapv #(mex/expand-scoped % ns names) body) vec)
        convert? (and (:lit kind) (carrier? ret))
        out (if convert? (at ctx node ret) (:form node))]
    {:body out :undecided (vec (distinct @notes)) :result (if convert? {:tag ret} kind)}))

(defn convert
  "Convert the literal values of a method body, given as its source forms in
  namespace `ns` with its parameters, their annotations and dispatch tags,
  and the tag of its declared result or nil. Returns `:body`, the converted
  forms in the closed core; `:undecided`, the calls and forms left as written
  as {:reason :form :op :operands}; and `:result`, the kind of the value."
  [{:keys [params annotations tags ret body ns]}]
  (let [kinds (mapv declared-kind annotations tags)]
    (run ns params kinds {:kinds kinds :updates (volatile! [])} body ret)))

(defn convert-expression
  "`convert` for one expression whose free names have the tags of the map
  `env`."
  [env form ns]
  (run ns (keys env) (map tag-kind (vals env)) nil [form] nil))
