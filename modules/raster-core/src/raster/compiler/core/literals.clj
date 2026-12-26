(ns raster.compiler.core.literals
  "The literal pass: decides the carrier of every literal value of a method
  body and writes each conversion into its source
  (design/v0.3/numerical-model.md, \"Literals\").

  A forward walk over the expanded source gives each expression a node:
  `:form`, its converted source; `:kind`, what is known of its value; and
  `:tail` where expressions inside the form give the value (`do`, `let*`,
  `if`), so that a conversion goes to them. A kind is one of

    {:tag t}                          a value of dispatch tag t
    {:lit :decimal|:integer :const v} a literal value, held as a double or a
                                      long. `:const` only on a number and on
                                      a name bound to one
    {:unknown reason}                 a value without a static type
    {:none true}                      no value: `recur`, `throw`

  and a function's holds the `:arities` it declares, {:tags :ret}. A kind is
  unknown unless dispatch, a declaration or the JVM tells it. A form is made
  by a function that is given all its parts, and what cannot be decided
  stays as written and is noted with a reason."
  (:require [clojure.walk :as walk]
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
  (mapv (comp symbol name) arithmetic/carriers))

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

(defn- joint
  "The kind of literal values taken together: decimal when one of them is."
  [kinds]
  {:lit (if (some #(= :decimal (:lit %)) kinds) :decimal :integer)})

(defn- element-of [kind] (types/primitive-array-element-types (:tag kind)))

(defn- operand-carrier
  "The carrier the typed operands of a call promote to. An array counts with
  its elements, and an integer beside an array is an index."
  [kinds]
  (let [scalars (filter carrier? (map :tag kinds))
        elements (filter carrier? (keep element-of kinds))]
    (join-carriers (if (seq elements) (concat elements (filter floating? scalars)) scalars))))

(defn- join-kinds
  "The kind of the parts of a carry or `if`: literal while all of them are,
  else the carrier the typed ones promote to."
  [kinds]
  (let [parts (map #(dissoc % :const) (remove :none kinds))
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
  (into {} (for [c carriers] [c (symbol "raster.numeric" (str "to-" c))])))

(def ^:private nothing {:tag 'void})
(def ^:private refused
  "The kind of a value that holds a refused conversion."
  {:unknown :refused})
(defn- refused? [node] (= refused (:kind node)))

(defn- same
  "`out` with the metadata of `form`."
  [form out]
  (with-meta (apply list out) (meta form)))

(defn- bind [ctx names kinds] (update ctx :env into (map vector names kinds)))

(defn- note! [ctx reason form op kinds]
  (vswap! (:notes ctx) conj
          {:reason reason :form form :op op
           :operands (mapv #(or (:tag %) (:lit %) :unknown) kinds)}))

(defn- refuse [ctx reason form op kinds node]
  (note! ctx reason form op kinds)
  (assoc node :kind refused))

(defn- place
  "The form of a node with `f`, node to form, applied to the expressions
  that give its value."
  [node f]
  (if-let [tail (:tail node)] (tail f) (f node)))

(defn- whole
  "The node of a form that has the value of one of `nodes`. `build` makes the
  form from theirs."
  [nodes kind build]
  {:form (build (mapv :form nodes))
   :kind (if (some refused? nodes) refused (dissoc kind :const))
   :tail (fn [f] (build (mapv #(if (:none (:kind %)) (:form %) (place % f)) nodes)))})

(defn- at-tails
  "`node` with `f`, node to node, applied to the expressions that give its
  value. Its kind is then `kind`, unless `f` refused one of them."
  [node kind f]
  (let [refusal? (volatile! false)
        form (place node (fn [leaf]
                           (let [out (f leaf)]
                             (when (refused? out) (vreset! refusal? true))
                             (:form out))))]
    {:form form :kind (if @refusal? refused kind) :tail (fn [g] (place node (comp g f)))}))

(defn- converted
  "`node` with its form converted to carrier c."
  [ctx {:keys [form]} c out]
  (some-> (:conversions ctx) (vswap! conj [form c (identical? form out)]))
  {:form out :kind {:tag c}})

(defn- number-at
  "A literal value whose number is the form itself, at carrier c. While the
  carries of a loop settle a refused constant keeps the kind it is meant to
  have, since they may move on to a carrier that holds it."
  [ctx {:keys [form kind] :as node} c]
  (let [{:keys [const]} kind
        {value :value reason :refused} (when const (arithmetic/constant-at const (keyword c)))]
    (cond (= c (default-carrier kind)) (converted ctx node c form)
          (not= c (fit kind c)) (refuse ctx :decimal-at-integer form nil [kind {:tag c}] node)
          reason (cond-> (refuse ctx reason form nil [kind {:tag c}] node)
                   (:settling? ctx) (assoc :kind {:tag c}))
          :else (converted ctx node c (if const value (list (converter c) form))))))

(defn- at
  "The node where a value of carrier c is wanted. A literal value is
  converted and a narrower typed one widened."
  [ctx {:keys [kind] :as node} c]
  (cond (:lit kind) (at-tails node {:tag c} #(number-at ctx % c))
        (and (carrier? (:tag kind)) (carrier? c) (< (rank (:tag kind)) (rank c)))
        (at-tails node {:tag c} #(converted ctx % c (list (converter c) (:form %))))
        :else node))

(defn- as-literal
  "A literal value as a part of literal kind k: an integer in a decimal
  whole becomes a double."
  [ctx node k]
  (if (= (:lit (:kind node)) (:lit k))
    node
    (at-tails node k (fn [{{:keys [const]} :kind :as leaf}]
                       (let [out (number-at ctx leaf 'double)]
                         (if (refused? out)
                           out
                           (assoc out :kind (cond-> k const (assoc :const (double const))))))))))

(defn- as-part
  "The node as a part of a whole of kind k."
  [ctx node k]
  (cond (and (:lit (:kind node)) (:lit k)) (as-literal ctx node k)
        (carrier? (:tag k)) (at ctx node (:tag k))
        :else node))

(defn- branches
  "The node of a form whose value is that of one of `nodes`. Beside one
  carrier the literal branches are converted to it."
  [ctx form nodes build]
  (let [live (remove :none (map :kind nodes))
        typed (distinct (remove :lit live))
        kind (cond (empty? live) {:none true}
                   (:void ctx) {:unknown :void}
                   (next typed) {:unknown :branches}
                   :else (join-kinds live))]
    (when (and (:unknown kind) (not (:void ctx)) (some :lit live) (not-any? refused? nodes)
               (or (some :unknown typed) (every? (comp carrier? :tag) typed)))
      (note! ctx :beside-unknown form (first form) live))
    (whole (mapv #(as-part ctx % kind) nodes) kind build)))

;; ================================================================
;; Kinds of tags, classes and values
;; ================================================================

(def ^:private primitive-tag
  (into {} (map (fn [[tag c]] [c tag])) types/tag->java-class))

(def ^:private boxed-tag
  (into {} (map (fn [[tag c]] [c tag])) types/primitive-info))

(defn- open? [tag] (contains? '#{Object java.lang.Object java.lang.Number} tag))

(defn- tag-class
  "The class a dispatch tag names, nil for `Object` and for no class."
  ^Class [tag]
  (or (types/tag->java-class tag)
      (try (let [c (types/tag->check-class tag false)] (when-not (= Object c) c))
           (catch Exception _ nil))))

(defn- tag-kind [tag]
  (let [tag (get types/boxed->primitive-tag tag tag)]
    (if (or (nil? tag) (= 'Number tag) (open? tag)
            (not (or (tag-class tag) (contains? @inf/field-type-registry tag))))
      {:unknown :undeclared}
      {:tag tag})))

(defn- declared-kind
  "The kind of a parameter from its annotation and dispatch tag."
  [annotation tag]
  (if-let [{:keys [param-tags ret-tag]} (types/annotation->fn-info annotation)]
    {:tag tag :arities [{:tags param-tags :ret ret-tag}]}
    (tag-kind tag)))

(defn- class-tag [^Class c]
  (let [simple (symbol (.getSimpleName c))]
    (cond (primitive-tag c) (primitive-tag c)
          (and (contains? @inf/field-type-registry simple) (= c (tag-class simple))) simple
          :else (symbol (.getName c)))))

(defn- class-kind
  "The kind of a value declared to be of class c. A boxed one may be nil."
  [^Class c]
  (if (or (boxed-tag c) (= Object c) (= Number c)) {:unknown :undeclared} {:tag (class-tag c)}))

(defn- value-kind [v]
  (if (nil? v) nothing {:tag (or (boxed-tag (class v)) (class-tag (class v)))}))

(defn- hint-kind
  "The kind a `:tag` hint written in namespace `ns` declares."
  [ns tag]
  (let [c (if (class? tag) tag (mex/resolve-head ns tag))]
    (cond (class? c) (class-kind c)
          (symbol? tag) (tag-kind tag)
          :else {:unknown :undeclared})))

(defn- hinted-arity
  "The arity a parameter vector with hints declares. Only a primitive hint is
  a typed parameter. `ret` is the hint that counts where the vector has none."
  [ns params ret]
  (let [fixed (take-while #(not= '& %) params)]
    {:tags (mapv #(let [t (:tag (meta %))] (if ('#{double long} t) t 'Object)) fixed)
     :least (when-not (= (count fixed) (count params)) (count fixed))
     :ret (:tag (hint-kind ns (or (:tag (meta params)) ret)))}))

(defn- arity-for
  "The one of `arities` that takes n operands, those of a rest parameter
  with a tag each."
  [arities n]
  (or (some #(when (and (nil? (:least %)) (= n (count (:tags %)))) %) arities)
      (some (fn [{:keys [least ret]}]
              (when (and least (<= least n)) {:tags (vec (repeat n 'Object)) :ret ret}))
            arities)))

(defn- resolve-class ^Class [ctx sym]
  (when-not (contains? (:env ctx) sym)
    (let [c (mex/resolve-head (:ns ctx) sym)] (when (class? c) c))))

(defn- class-field [^Class c field]
  (try (class-kind (.getType (.getField c (munge field)))) (catch Exception _ nil)))

(defn- field-kind [receiver field]
  (or (some-> (get-in @inf/field-type-registry [(:tag receiver) field]) tag-kind)
      (some-> (:tag receiver) tag-class (class-field field))
      {:unknown :field}))

(defn- key-kind
  "The kind of the value under keyword k in a value of kind `receiver`."
  [receiver k]
  (let [c (some-> (:tag receiver) tag-class)]
    (if (and (nil? (namespace k))
             (or (get-in @inf/field-type-registry [(:tag receiver) (name k)])
                 (and c (.isAssignableFrom clojure.lang.IRecord c))))
      (field-kind receiver (name k))
      {:unknown :key})))

;; ================================================================
;; The carriers of a call's literal operands
;; ================================================================

(defn- memo
  "A value looked up once per call of the pass."
  [ctx key f]
  (let [found (get @(:memo ctx) key ::none)]
    (if (= ::none found)
      (let [v (f)] (vswap! (:memo ctx) assoc key v) v)
      found)))

(defn- template-tags
  "The parameter tags of a parametric template at operands of `kinds`. A
  variable that only literal values reach takes their fit at c."
  [{:keys [type-var-list annotations] :as template} kinds c]
  (let [tvs (set type-var-list)]
    (when-let [bound (dispatch/type-bindings annotations kinds tvs)]
      (let [open? (fn [[a k]] (and (tvs a) (:lit k) (not (contains? bound a))))
            met (group-by first (filter open? (map vector annotations kinds)))
            fits (for [[v pairs] met :let [k (joint (map second pairs))]]
                   [v (fit k (or c (default-carrier k)))])]
        (:tags (dispatch/template-signature template (into bound fits)))))))

(defn- method-tags [v n]
  (map :tags (get @(:raster.core/dispatch-table (meta v)) n)))

(defn- generic-signatures [v kinds c]
  (let [n (count kinds)]
    (for [tags (concat (method-tags v n)
                       (keep #(template-tags % kinds c) (dispatch/parametric-templates (symbol v) n)))]
      {:tags tags})))

(defn- selected
  "What dispatch answers for a call of the generic v at operands of `kinds`,
  nil where it has no method or a tag is not known."
  [ctx v kinds]
  (memo ctx [:selected v kinds]
        #(let [tags (mapv :tag kinds)]
           (when (every? some? tags)
             (dispatch/selected-method (symbol v) kinds (inf/registered-call-selection (symbol v) tags))))))

(defn- accepts?
  "Whether a parameter of tag p takes an operand of tag `tag`. A generic
  widens an `int` to `long`; `host` widens every carrier, and its value
  `:only` converts any, as for a method without overloads. `Number` takes no
  carrier here: a method for numbers in general is not a method at the
  operands' carriers."
  [host p tag]
  (cond (or (nil? p) (open? p) (= p tag)) true
        (and (carrier? p) (carrier? tag)) (case host
                                            :only true
                                            :overloaded (<= (rank tag) (rank p))
                                            nil (= '[int long] [tag p]))
        (carrier? tag) false
        :else (dispatch/accepts-tag? p tag)))

(defn- takes? [match {:keys [tags]} operands]
  (every? true? (map #(or (nil? %2) (match %1 %2)) tags operands)))

(defn- choose
  "The carrier of each literal operand (nil for the others) in one of
  `signatures`: its fit at c where a method has it, else the parameter all
  matching methods agree on. Methods whose parameters are the typed operands'
  tags hide the others. Beside an unknown operand all methods must agree.
  `open` is the carrier for an `Object` parameter: `:meet` or `:hold`."
  [signatures kinds c {:keys [open host]}]
  (let [operands (map :tag kinds)
        matching (filter #(takes? (partial accepts? host) % operands) signatures)
        exact (filter #(takes? = % operands) matching)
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
    (when (and (some #{row} rows) (or (= 1 (count rows)) (not-any? :unknown kinds)))
      (mapv #(when (carrier? %) %) row))))

(defn- decide
  "The carriers operands of `kinds` are converted to in a call with one of
  the signatures that `signatures-at` gives at kinds and their carrier, nil
  where that is not decided. A decimal beside an integer makes both `double`
  where no method takes them as they are."
  [signatures-at kinds options]
  (let [c (operand-carrier kinds)
        pick (fn [kinds c] (choose (signatures-at kinds c) kinds c options))
        tags (pick kinds c)
        widen? (and c (not (floating? c)) (some #(= :decimal (:lit %)) kinds)
                    (not= tags (mapv #(when (:lit %) (fit % c)) kinds))
                    (not-any? :unknown kinds) (not-any? element-of kinds))
        wide (map #(if (carrier? (:tag %)) {:tag 'double} %) kinds)]
    (or (when widen?
          (some->> (pick wide 'double) (mapv #(or %2 (:tag %1)) wide)))
        tags)))

;; ================================================================
;; Calls
;; ================================================================

(defn- as-written [form] {:form form :kind {:unknown :as-written}})

(defn- call-node
  "The node of a call that `rebuild` makes from its operands, each converted
  to its one of `tags` where that is a carrier."
  [ctx nodes tags kind rebuild]
  (let [nodes (mapv #(if %2 (at ctx %1 %2) %1) nodes (or tags (repeat nil)))]
    {:form (rebuild (mapv :form nodes)) :kind (if (some refused? nodes) refused kind)}))

(defn- undecided
  "The node of a call left without conversions. Beside a refused operand the
  refusal is the reason, and noted already."
  [ctx reason form op nodes rebuild]
  (when-not (some refused? nodes) (note! ctx reason form op (map :kind nodes)))
  (call-node ctx nodes nil {:unknown reason} rebuild))

(defn- kinds-of [nodes] (mapv #(dissoc (:kind %) :const) nodes))

(defn- decided-call
  "A call whose literal operands take the carriers `decide` gives them among
  the signatures `signatures-at` returns. `answer` gives its kind for
  operands of given kinds, nil where the call has no method for them."
  [ctx form op signatures-at options answer nodes rebuild]
  (let [kinds (kinds-of nodes)
        c (operand-carrier kinds)
        literal? (some :lit kinds)
        tags (when literal? (decide signatures-at kinds options))
        kind (when (or tags (not literal?))
               (answer (mapv #(if %1 {:tag %1} %2) (or tags (repeat nil)) kinds)))
        integral? #(and (carrier? %) (not (floating? %)))
        decimal-at-integer? (fn [k p] (and (= :decimal (:lit k)) (or (integral? c) (integral? p))))]
    (if kind
      (call-node ctx nodes tags kind rebuild)
      (undecided ctx
                 (cond (some :unknown kinds) :beside-unknown
                       (some #(some true? (map decimal-at-integer? kinds (:tags %))) (signatures-at kinds c))
                       :decimal-at-integer
                       :else :no-method)
                 form op nodes rebuild))))

(defn- generic-call
  "A call of a generic at an arity it has. One whose operands are all numbers
  or arrays needs a method at their carriers, or one for numbers in general
  that declares its result."
  [ctx form v nodes]
  (let [kinds (kinds-of nodes)
        rebuild #(same form (cons (first form) %))
        number? #(or (carrier? (:tag %)) (element-of %))
        answer (fn [kinds]
                 (let [{:keys [tags return-tag]} (selected ctx v kinds)
                       kind (tag-kind return-tag)]
                   (when-not (and (:unknown kind) (some (comp carrier? :tag) kinds) (every? number? kinds)
                                  (or (nil? tags) (some #{'Number} tags)))
                     kind)))]
    (if (and (every? :lit kinds) (literal-call? #(:return-tag (selected ctx v (mapv tag-kind %))) kinds))
      (let [k (joint kinds)] (call-node ctx (map #(as-literal ctx % k) nodes) nil k rebuild))
      (decided-call ctx form (symbol v) (partial generic-signatures v) {:open :meet} answer nodes rebuild))))

(defn- chain-call
  "`(f a b c)` as `(if (f a b) (f b c) false)`, each operand evaluated first
  and once. `call` gives the node of a link from its form and operands. The
  chain stays as written unless every link is a Boolean."
  [ctx form nodes call]
  (let [named (mapv (fn [{:keys [form kind] :as node}]
                      (if (or (number? form) (contains? (:env ctx) form))
                        [node]
                        (let [g (gensym "operand__")
                              name {:form g :kind (dissoc kind :const)}]
                          ;; A link converts the name. The numbers it stands for are checked as in place.
                          [(assoc name :tail (fn [f] (place node f) (f name))) g form])))
                    nodes)
        links (mapv (fn [link operands] (call (list* (first form) (map :form link)) (vec operands)))
                    (partition 2 1 nodes) (partition 2 1 (map first named)))
        bindings (into [] (mapcat rest) named)
        body (reduce (fn [later link] (list 'if link later false)) (reverse (map :form links)))]
    (if (every? #(= 'boolean (:tag (:kind %))) links)
      {:form (same form (if (seq bindings) (list 'let* bindings body) body)) :kind {:tag 'boolean}}
      (call-node ctx nodes nil (if (some refused? links) refused {:unknown :links})
                 #(same form (cons (first form) %))))))

(defn- call-of-generic
  "More operands than any method takes are nested binary calls, folded or
  chained as the generic declares. Any other wrong count stays as written."
  [ctx form v nodes]
  (let [n (count nodes)
        variadic (when (> n 2) (:raster.core/variadic (meta v)))]
    (cond
      (or (seq (method-tags v n)) (seq (dispatch/parametric-templates (symbol v) n)))
      (generic-call ctx form v nodes)
      (= :fold variadic)
      (update (reduce #(generic-call ctx (list (first form) (:form %1) (:form %2)) v [%1 %2]) nodes)
              :form #(same form %))
      (= :chain variadic) (chain-call ctx form nodes #(generic-call ctx %1 v %2))
      :else (as-written form))))

(defn- signature-call
  "A call with the parameter types `signatures`, of a host method, a
  constructor or a typed function."
  [ctx form op signatures nodes rebuild]
  (let [host (if (next signatures) :overloaded :only)
        answer (fn [kinds]
                 (let [operands (map :tag kinds)
                       accepted (filter #(takes? (partial accepts? host) % operands) signatures)
                       exact (filter #(= operands (:tags %)) accepted)
                       rets (distinct (map :ret (or (seq exact) accepted)))]
                   (if (= 1 (count rets)) (first rets) {:unknown :host-method})))]
    (decided-call ctx form op (constantly signatures) {:open :hold :host host} answer nodes rebuild)))

(defn- function-call
  "A call of something that declares its `arities`. It is left as written at
  another count of operands."
  [ctx form op arities nodes rebuild]
  (if-let [arity (arity-for arities (count nodes))]
    (signature-call ctx form op [(update arity :ret tag-kind)] nodes rebuild)
    (as-written form)))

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

(defn- constructor-call [ctx form ^Class c nodes rebuild]
  (signature-call ctx form (symbol (.getName c))
                  (executables (.getConstructors c) (count nodes) (constantly {:tag (class-tag c)}))
                  nodes rebuild))

(defn- unknown-host-call
  "A call the JVM selects when it runs, which may convert a literal operand."
  [ctx form op nodes rebuild]
  (if (some (comp :lit :kind) nodes)
    (undecided ctx :beside-unknown form op nodes rebuild)
    (call-node ctx nodes nil {:unknown :host-call} rebuild)))

(defn- arithmetic-call
  "Host arithmetic: literal operands meet the typed ones as in a generic
  call, and the result is the bytecode compiler's."
  [ctx form method nodes rebuild]
  (let [kinds (kinds-of nodes)
        c (or (operand-carrier kinds) (when (every? :lit kinds) (default-carrier (joint kinds))))
        ;; A method for one carrier takes a decimal beside an integer when both are `double`.
        widen? (and c (= :operand (:result (arithmetic/host-methods method)))
                    (some #(= :decimal (:lit %)) kinds))
        tags (mapv #(cond (:lit %) (if c (fit % c) (default-carrier %))
                          (and widen? (carrier? (:tag %))) (fit (joint kinds) (:tag %))
                          :else (:tag %))
                   kinds)
        result (arithmetic/host-result method (map #(some-> % name keyword) tags))
        kind (case result nil {:unknown :operand} :bool {:tag 'boolean} {:tag (symbol (name result))})]
    (if (and (some :lit kinds) (some :unknown kinds))
      (cond-> (undecided ctx :beside-unknown form (symbol method) nodes rebuild)
        (:tag kind) (assoc :kind kind))
      (call-node ctx nodes tags kind rebuild))))

(defn- static-call [ctx form ^Class c method nodes rebuild]
  (if (and (#{clojure.lang.Numbers clojure.lang.Util} c) (arithmetic/host-methods method))
    (arithmetic-call ctx form method nodes rebuild)
    (signature-call ctx form (symbol (.getName c) method)
                    (method-signatures ctx c (munge method) true (count nodes)) nodes rebuild)))

(declare walk-node walk-value)

(defn- walk-inline
  "What the inline expansion of v does with operands of `kinds`: its `:kind`,
  the `:tags` it converts them to and the reasons of its `:notes`. Each
  occurrence of an operand is a name of its own. The conversions belong to
  the call only when all occurrences of an operand agree and nothing else in
  the expansion is converted."
  [ctx v kinds]
  (let [names (vec (repeatedly (count kinds) gensym))
        kind-of (zipmap names kinds)
        occurrences (volatile! {})
        occurrence #(if (contains? kind-of %) (let [g (gensym)] (vswap! occurrences assoc g %) g) %)
        expansion (try (binding [*unchecked-math* false] (apply (:inline (meta v)) names))
                       (catch Exception _ ::refused))
        expansion (walk/postwalk occurrence (mex/expand-scoped expansion (:ns ctx) names))
        ctx (-> ctx (assoc :notes (volatile! []) :conversions (volatile! []))
                (bind (keys @occurrences) (map kind-of (vals @occurrences))))
        {:keys [kind]} (walk-value ctx expansion)
        tag-of (into {} (map (fn [[form c]] [form c])) @(:conversions ctx))
        tags (mapv (fn [n] (distinct (for [[g operand] @occurrences :when (= n operand)] (tag-of g)))) names)]
    (cond
      (= ::refused expansion) nil
      (and (every? #(<= (count %) 1) tags)
           (every? (fn [[form _ unchanged?]] (or unchanged? (contains? @occurrences form)))
                   @(:conversions ctx)))
      {:kind kind :tags (mapv first tags) :notes (distinct (map :reason @(:notes ctx)))}
      :else {:kind {:unknown :inline-expansion} :notes [:inline-expansion]})))

(defn- inline-call
  "A call the compiler replaces by the inline expansion of its Var. One that
  its expander refuses stays as written."
  [ctx form v nodes]
  (let [kinds (kinds-of nodes)
        {:keys [kind tags notes]} (memo ctx [:inline v kinds (:settling? ctx)] #(walk-inline ctx v kinds))]
    (if (nil? kind)
      (as-written form)
      (do (when-not (some refused? nodes)
            (doseq [reason notes] (note! ctx reason form (symbol v) kinds)))
          (call-node ctx nodes tags kind #(same form (cons (first form) %)))))))

(defn- var-call [ctx form v nodes]
  (let [{:keys [ns inline inline-arities arglists tag]
         :raster.core/keys [dispatch-table deftm-tags return-tag value-constructor]} (meta v)
        op (symbol v)
        rebuild #(same form (cons (first form) %))]
    (cond
      dispatch-table (call-of-generic ctx form v nodes)
      (and inline (or (nil? inline-arities) (inline-arities (count nodes)))) (inline-call ctx form v nodes)
      (and (arithmetic/chained-comparisons op) (next nodes))
      (chain-call ctx form nodes #(inline-call ctx %1 v %2))
      value-constructor (constructor-call ctx form (:class value-constructor) nodes rebuild)
      deftm-tags (function-call ctx form op [{:tags deftm-tags :ret return-tag}] nodes rebuild)
      (seq arglists) (function-call ctx form op (map #(hinted-arity ns % tag) arglists) nodes rebuild)
      :else (call-node ctx nodes nil {:unknown :undeclared} rebuild))))

(defn- member-call
  "Field access or a method call on an instance or a class. Without operands
  a name is the method where there is one, and `-name` always the field."
  [ctx form target member args rebuild]
  (let [c (when (symbol? target) (resolve-class ctx target))
        {:keys [kind] :as receiver} (if c {:form target :kind {:tag (class-tag c)}} (walk-value ctx target))
        nodes (mapv #(walk-value ctx %) args)
        field? (.startsWith (name member) "-")
        member (cond-> (name member) field? (subs 1))
        build #(rebuild (:form receiver) %)
        host (or c (some-> (:tag kind) tag-class))
        signatures (when host (method-signatures ctx host (munge member) (some? c) (count nodes)))]
    (cond
      (and field? (seq args)) (as-written form)
      (and (= "invk" member) (:arities kind)) (function-call ctx form target (:arities kind) nodes build)
      (and (empty? args) (or field? (empty? signatures))) {:form (build []) :kind (field-kind kind member)}
      c (static-call ctx form c member nodes build)
      (seq signatures) (signature-call ctx form (symbol member) signatures nodes build)
      :else (unknown-host-call ctx form (symbol member) nodes build))))

(defn- walk-call [ctx [head & args :as form]]
  (let [text (when (symbol? head) (str head))
        local (when text (get-in ctx [:env head]))
        v (when-not local (mex/resolve-head (:ns ctx) head))
        nodes #(mapv (partial walk-value ctx) args)
        rebuild #(same form (cons head %))
        plain #(call-node ctx (nodes) nil {:unknown %} rebuild)
        class-of #(some->> text (re-matches %) second symbol (resolve-class ctx))
        constructed (class-of #"([^/]*[^./])\.")
        static (class-of #"([^/]+)/.+")
        [_ member] (some->> text (re-matches #"\.([^./].*)"))]
    (cond
      (:arities local) (function-call ctx form head (:arities local) (nodes) rebuild)
      local (plain :local-call)
      (and (var? v) (:macro (meta v))) (do (note! ctx :unknown-form form (symbol v) []) (as-written form))
      (var? v) (var-call ctx form v (nodes))
      (and member (seq args)) (member-call ctx form (first args) member (rest args)
                                           #(rebuild (cons %1 %2)))
      constructed (constructor-call ctx form constructed (nodes) rebuild)
      static (static-call ctx form static (name head) (nodes) rebuild)
      text (plain :unresolved)
      (keyword? head) (if (<= 1 (count args) 2)
                        (let [nodes (nodes)]
                          (call-node ctx nodes nil (key-kind (:kind (first nodes)) head) rebuild))
                        (as-written form))
      :else (let [{f :form {:keys [arities]} :kind} (walk-value ctx head)
                  form (same form (cons f args))
                  rebuild #(same form (cons f %))]
              (if arities
                (function-call ctx form 'fn arities (nodes) rebuild)
                (call-node ctx (nodes) nil {:unknown :call} rebuild))))))

;; ================================================================
;; Bodies, functions and carries
;; ================================================================

(defn- value-context
  "The context of an expression whose value is used, out of tail position."
  [ctx]
  (dissoc ctx :void :target))

(defn- walk-value [ctx form] (walk-node (value-context ctx) form))
(defn- walk-effect [ctx form] (:form (walk-node (assoc (value-context ctx) :void true) form)))
(defn- walk-values [ctx forms] (mapv #(walk-value ctx %) forms))

(defn- walk-body
  "The node of a body; `build` makes the form around it from its forms."
  [ctx forms build]
  (if (empty? forms)
    {:form (build []) :kind nothing}
    (let [statements (mapv #(walk-effect ctx %) (butlast forms))
          value (walk-node ctx (last forms))]
      (whole [value] (:kind value) #(build (into statements %))))))

(defn- held-carrier [k] (if (:lit k) (default-carrier k) (when (carrier? (:tag k)) (:tag k))))

(defn- conflict [ctx form kinds node]
  (refuse ctx :element-conflict form (when (seq? form) (first form)) kinds node))

(defn- declared
  "`node`, the value of `form`, where a value of tag `tag` is declared. A
  literal value takes it, and so do the elements of an array made from one."
  [ctx form {:keys [kind] :as node} tag]
  (let [element (types/primitive-array-element-types tag)]
    (cond (and (:lit kind) (carrier? tag)) (at ctx node tag)
          (and (element-of kind) (carrier? element) (not= tag (:tag kind)))
          (at-tails node {:tag tag}
                    (fn [{:keys [retyped] :as leaf}]
                      (if retyped (retyped ctx element) (conflict ctx form [(:kind leaf) {:tag tag}] leaf))))
          :else node)))

(defn- function-body
  "The body of a function whose parameters `recur` rebinds at `kinds`."
  [ctx names all kinds body]
  (walk-body (-> (value-context ctx) (bind names all)
                 (assoc :target {:kinds kinds :updates (volatile! [])}))
             body vec))

(defn- binder-kind [ctx sym] (hint-kind (:ns ctx) (:tag (meta sym))))

(defn- walk-function
  "The arities or methods of a function-like form, whose parameters have the
  types they are hinted with. `self` is the number of leading parameters
  that `recur` does not rebind, `returns` the result each arity declares."
  [ctx form self returns]
  (let [{:keys [scopes rebuild]} (form/scope-info form)]
    (rebuild (mapv (fn [{:keys [binders body] :as scope} ret]
                     (let [kinds (mapv #(binder-kind ctx %) binders)
                           value (function-body ctx binders kinds (vec (drop self kinds)) body)]
                       (assoc scope :body (:form (declared ctx form value ret)))))
                   scopes returns)
             [])))

(def ^:private unsettled
  "The kind of a carry that no part has typed yet."
  {:unknown :unsettled})

(defn- breadth
  "The place of a kind in the order in which carries take theirs."
  [{:keys [lit none tag]}]
  (cond (or lit none) 0 (carrier? tag) (inc (rank tag)) tag 5 :else 6))

(defn- settle
  "Repeat the walk of a loop or fold until its carries reproduce the kinds it
  was walked with. `step` walks it with the carries at `:kinds`, given or
  those of the seeds, and returns with them the `:parts` of each carry: the
  kinds of its seed and updates. Only these parts type a carry.

  A walk only moves the carries that reach the narrowest kind: a wider one
  may rest on a literal value that is about to get a type, and would then
  keep itself alive. Parts without a type count only once the others have
  settled, since they may still get one. A method missing at the settled
  carriers is what leaves a carry untyped, so it stays noted. Carries that
  come back to an earlier state without staying there are undecided."
  [ctx form step]
  (loop [given nil, seen [], all? false, unstable #{}]
    (let [notes (volatile! [])
          {:keys [kinds parts] :as run} (step (assoc ctx :notes notes :settling? true) given)
          joined (fn [all?]
                   (map (fn [i k ps]
                          (let [typed (remove :unknown ps)]
                            (cond (unstable i) {:unknown :unstable-carry}
                                  (or all? (= (count ps) (count typed))) (join-kinds ps)
                                  (:unknown k) (if (seq typed) (join-kinds typed) k)
                                  :else (join-kinds (cons k typed)))))
                        (range) kinds parts))
          moved (fn [all?]
                  (let [reached (joined all?)
                        narrowest (reduce min 6 (map breadth (mapcat #(when (not= %1 %2) [%2]) kinds reached)))]
                    (mapv #(if (= narrowest (breadth %2)) %2 %1) kinds reached)))
          grown (moved all?)
          settled? (= kinds grown)
          earlier (.indexOf ^java.util.List seen grown)]
      (cond
        (and settled? (nil? given) (some :unknown kinds)) (recur kinds seen all? unstable)
        (and settled? (= kinds (moved true)))
        (do (vswap! (:notes ctx) into @notes)
            (doseq [[i k ps] (map vector (range) kinds parts)
                    :when (and (:unknown k) (not-any? #{refused} ps) (or (unstable i) (some :lit ps)))]
              (note! ctx (if (unstable i) :unstable-carry :beside-unknown) form (first form) ps))
            (if (or (:settling? ctx) (not-any? (comp #{:constant-range :constant-inexact} :reason) @notes))
              run
              (step ctx kinds)))
        settled? (do (vswap! (:notes ctx) into (filter #(= :no-method (:reason %))) @notes)
                     (recur (moved true) [kinds] true unstable))
        (neg? earlier) (recur grown (conj seen kinds) all? unstable)
        :else
        (let [cycle (conj (subvec seen earlier) kinds)
              moving (filter (fn [i] (apply not= (map #(nth % i) cycle))) (range (count kinds)))]
          (recur (reduce #(assoc %1 %2 {:unknown :unstable-carry}) grown moving)
                 [] all? (into unstable moving)))))))

(defn- settle-fold
  "The nodes of the initial value and the update of a fold over carry `acc`,
  at the carry's `:kind`. `inner` binds the other names of `body`."
  [ctx form acc init inner body]
  (let [seed (walk-value ctx init)
        {:keys [nodes kinds]}
        (settle ctx form
                (fn [ctx given]
                  (let [[k :as kinds] (or given (kinds-of [seed]))
                        update (walk-value (assoc (bind inner [acc] [k]) :notes (:notes ctx)) body)]
                    {:kinds kinds :parts [[(:kind seed) (:kind update)]]
                     :nodes [(as-part ctx seed k) (as-part ctx update k)]})))]
    {:init (first nodes) :body (second nodes)
     :kind (if (some refused? nodes) refused (first kinds))}))

(defn- remembered
  "The node that `walk` gives a loop or fold, made once for the same kinds of
  the names in it: every repeated walk of a loop around it needs it again."
  [ctx form walk]
  (let [^java.util.Map walked (:walked ctx)
        {:keys [names nodes]} (or (.get walked form)
                                  {:names (set (filter symbol? (tree-seq coll? seq form)))})
        key [(:void ctx) (:settling? ctx) (select-keys (:env ctx) names)]
        [node notes] (or (get nodes key)
                         (let [notes (volatile! []) node (walk (assoc ctx :notes notes))]
                           [node @notes]))]
    (.put walked form {:names names :nodes (assoc nodes key [node notes])})
    (vswap! (:notes ctx) into notes)
    node))

;; ================================================================
;; Forms
;; ================================================================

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
            (let [{:keys [form kind] :as node} (walk-value ctx init)
                  hint (binder-kind ctx s)]
              [(bind ctx [s] [(if (and (:unknown kind) (:tag hint) (not (refused? node))) hint kind)])
               (conj bound s form)]))
          [ctx []] (partition 2 bindings)))

(defmethod walk-form 'let* [ctx _ [head bindings & body :as form] _]
  (let [[ctx bound] (bind-locals ctx bindings)]
    (walk-body ctx body #(same form (list* head bound %)))))

(defmethod walk-form 'if [ctx _ [_ test then & [else :as more] :as form] _]
  (let [;; The nil that ends a `cond` with an `:else` is never the value.
        end? (and (nil? else) (= :then (form/constant-if-branch test)))
        nodes [(walk-node ctx then) (cond end? {:form nil :kind {:none true}}
                                     (seq more) (walk-node ctx else)
                                     :else {:form nil :kind nothing})]
        test (:form (walk-value ctx test))]
    (branches ctx form nodes
              (fn [[then else]] (same form (list* 'if test then (when (seq more) [else])))))))

(defmethod walk-form 'case* [ctx _ [head test shift mask default clauses & more :as form] _]
  (let [test (:form (walk-value ctx test))
        nodes (into [(walk-node ctx default)] (map (comp #(walk-node ctx %) second val)) clauses)]
    (branches ctx form nodes
              (fn [[default & arms]]
                (same form (list* head test shift mask default
                                  (into (empty clauses) (map (fn [[k [constant]] arm] [k [constant arm]]) clauses arms))
                                  more))))))

(defmethod walk-form 'try [ctx _ form _]
  (let [ctx (dissoc ctx :target)
        clause? #(and (seq? %) (#{'catch 'finally} (first %)))
        [body clauses] (split-with (complement clause?) (rest form))
        [catches finally] (split-with #(= 'catch (first %)) clauses)
        finally (map (fn [c] (same c (cons 'finally (map #(walk-effect ctx %) (rest c))))) finally)
        arm (fn [[head c e & body :as clause]]
              (walk-body (bind ctx [e] [(if-let [c (resolve-class ctx c)] (class-kind c) {:unknown :class})])
                         body #(same clause (list* head c e %))))
        ;; The body is several expressions of `try`, so its node holds them in a vector.
        nodes (into [(walk-body ctx body vec)] (map arm) catches)]
    (branches ctx form nodes
              (fn [[body & catches]] (same form (concat ['try] body catches finally))))))

(defmethod walk-form 'loop* [ctx _ [head bindings & body :as form] _]
  (let [names (vec (take-nth 2 bindings))
        inits (take-nth 2 (rest bindings))
        seed-in (fn [ctx given]
                  ;; A later initial value reads the slot of an earlier carry.
                  (first (reduce (fn [[seeds ctx] [s init i]]
                                   (let [seed (walk-value ctx init)]
                                     [(conj seeds seed) (bind ctx [s] [(get given i unsettled)])]))
                                 [[] ctx] (map vector names inits (range)))))
        {:keys [seeds body updates]}
        (settle ctx form
                (fn [ctx given]
                  (let [seeds (seed-in ctx given)
                        kinds (or given (kinds-of seeds))
                        updates (volatile! [])
                        body (walk-body (-> ctx (bind names kinds)
                                            (assoc :target {:kinds kinds :updates updates}))
                                        body vec)]
                    {:kinds kinds
                     :parts (apply mapv vector (map :kind seeds) (map :parts @updates))
                     :seeds (mapv #(as-part ctx %1 %2) seeds kinds) :body body :updates @updates})))
        kind (if (or (some refused? seeds) (some :refused? updates)) refused (:kind body))]
    (whole [(assoc body :kind kind)] kind
           (fn [[body]] (same form (list* head (vec (interleave names (map :form seeds))) body))))))

(defmethod walk-form 'recur [ctx _ [head & args :as form] _]
  (let [{:keys [kinds updates]} (:target ctx)
        nodes (walk-values ctx args)
        counted? (= (count kinds) (count nodes))
        parts (if counted? (mapv #(as-part ctx %1 %2) nodes kinds) nodes)]
    (when (and updates counted?)
      (vswap! updates conj {:parts (map :kind nodes) :refused? (some refused? parts)}))
    {:form (same form (cons head (map :form parts))) :kind {:none true}}))

(defmethod walk-form 'fn* [ctx _ form _]
  (let [[self] (filter symbol? [(second form)])
        [first-arity :as arities] (cond-> (rest form) self rest)
        parameters (if (vector? first-arity) [first-arity] (map first arities))
        kind {:unknown :function :arities (mapv #(hinted-arity (:ns ctx) % nil) parameters)}]
    {:form (walk-function (cond-> ctx self (bind [self] [kind])) form 0
                          (map #('#{double long} (:tag (meta %))) parameters))
     :kind kind}))

(defmethod walk-form 'reify* [ctx _ form _]
  {:form (walk-function ctx form 1 (repeat nil)) :kind {:unknown :function}})

(defmethod walk-form 'letfn* [ctx _ [head bindings & body :as form] _]
  (let [names (take-nth 2 bindings)
        ctx (bind ctx names (repeat {:unknown :function}))
        functions (walk-values ctx (take-nth 2 (rest bindings)))]
    (walk-body (bind ctx names (map :kind functions)) body
               #(same form (list* head (vec (interleave names (map :form functions))) %)))))

(defmethod walk-form 'ftm [ctx _ form {:keys [scopes rebuild]}]
  (let [[before [_ & after]] (split-with (complement vector?) form)
        parameters (first (filter vector? form))
        {:keys [params annotations]} (types/parse-typed-params parameters)
        annotation (if (= :- (first after)) (second after) (types/meta-type-annotation parameters))
        ret (when annotation (types/annotation->tag annotation nil))
        tags (types/extract-tags params annotations)
        kinds (mapv declared-kind annotations tags)
        body (-> (bind ctx (rest before) (repeat {:unknown :function}))
                 (function-body params kinds kinds (:body (first scopes))))
        {:keys [kind] :as body} (cond->> body ret (#(declared ctx form % ret)))]
    {:form (rebuild [(assoc (first scopes) :body (:form body))] [])
     :kind {:tag (:iface-name (types/ensure-fn-interface! tags))
            :arities [{:tags tags :ret (or ret (held-carrier kind) (:tag kind))}]}}))

(defmethod walk-form 'throw [ctx _ form _]
  {:form (same form (list 'throw (:form (walk-value ctx (second form))))) :kind {:none true}})

(doseq [op '[monitor-enter monitor-exit]]
  (defmethod walk-form op [ctx _ [head & args :as form] _]
    (call-node ctx (walk-values ctx args) nil nothing #(same form (cons head %)))))

(defmethod walk-form 'set! [ctx _ [_ target value :as form] _]
  (let [target (walk-value ctx target)
        value (walk-value ctx value)
        written (as-part ctx value (:kind target))]
    (when (and (= {:unknown :field} (:kind target)) (:lit (:kind value)))
      (note! ctx :beside-unknown form 'set! [(:kind target) (:kind value)]))
    {:form (same form (list 'set! (:form target) (:form written))) :kind (dissoc (:kind written) :const)}))

(defmethod walk-form 'new [ctx _ [_ c & args :as form] _]
  (let [nodes (walk-values ctx args)
        build #(same form (list* 'new c %))]
    (if-let [resolved (resolve-class ctx c)]
      (constructor-call ctx form resolved nodes build)
      (unknown-host-call ctx form c nodes build))))

(defmethod walk-form '. [ctx _ [_ target member & args :as form] _]
  (if (seq? member)
    (member-call ctx form target (first member) (rest member)
                 #(same form (list '. %1 (same member (cons (first member) %2)))))
    (member-call ctx form target member args #(same form (list* '. %1 member %2)))))

(def ^:private index {:tag 'long})

(defmethod walk-form 'dotimes [ctx _ _ {:keys [scopes outer rebuild]}]
  (let [[{:keys [binders body] :as scope}] scopes
        inner (bind ctx binders [index])]
    {:form (rebuild [(assoc scope :body (mapv #(walk-effect inner %) body))]
                    (mapv :form (walk-values ctx outer)))
     :kind nothing}))

;; ---- array forms -------------------------------------------------

(defn- bind-elements
  "The context of a body where the names of `arrays` stand for one element.
  A computing form reads a narrow element as a `long`."
  [ctx arrays compute?]
  (bind (value-context ctx) arrays
        (map (fn [s]
               (let [{:keys [tag] :as kind} (get-in ctx [:env s])]
                 (tag-kind (or (when (and tag compute?) (types/array-tag->compute-cast tag)) (element-of kind)))))
             arrays)))

(defn- with-element
  "`form` with the carrier c of its elements recorded, or with none."
  [form c]
  (if c (vary-meta form assoc :raster.type/element c) (vary-meta form dissoc :raster.type/element)))

(defn- array-kind [c] (if c {:tag (types/primitive->array-tag c)} {:unknown :map-body}))

(defn- allocated
  "The node of a map that allocates its result, whose elements have the
  carrier of `body`. `retyped` gives it with a literal body at another."
  [body build]
  (let [c (held-carrier (:kind body))
        made (fn [body c] {:form (with-element (build (:form body)) c)
                           :kind (if (refused? body) refused (array-kind c))})]
    (cond-> (made body c)
      (:lit (:kind body)) (assoc :retyped (fn [ctx c] (made (at ctx body c) c))))))

(defn- stored
  "`node` as the value that `form` writes to elements of an array of kind
  `array`. A store does not convert: a literal value takes the element type
  and a typed one has to have it. A `cast` in the form is what is stored."
  [ctx form array cast {:keys [kind] :as node}]
  (let [element (element-of array)
        c (if cast (symbol (name cast)) (:tag kind))]
    (cond (and (nil? cast) (:lit kind) (carrier? element)) (at ctx node element)
          (and (nil? cast) (:lit kind) (:unknown array))
          (do (note! ctx :beside-unknown form (first form) [array kind]) node)
          (and (carrier? element) (carrier? c) (not= element c)) (conflict ctx form [array {:tag c}] node)
          :else node)))

(defmethod walk-form 'raster.core/broadcast [ctx _ _ {:keys [scopes outer rebuild]}]
  (let [[{:keys [binders body] :as scope}] scopes
        outer (mapv :form (walk-values ctx outer))]
    (allocated (walk-node (bind-elements ctx binders true) (first body))
               #(rebuild [(assoc scope :body [%])] outer))))

(defn- walk-array-fold [ctx form {:keys [scopes outer rebuild]} compute?]
  (let [[{[acc & arrays] :binders [body] :body :as scope}] scopes
        {:keys [init body kind]} (settle-fold ctx form acc (first outer) (bind-elements ctx arrays compute?) body)]
    {:form (rebuild [(assoc scope :body [(:form body)])]
                    (mapv :form (cons init (walk-values ctx (rest outer)))))
     :kind kind}))

(defmethod walk-form 'raster.core/reduce! [ctx _ form scope] (walk-array-fold ctx form scope true))

(defmethod walk-form 'raster.core/scan [ctx _ form scope]
  (let [{:keys [form kind]} (walk-array-fold ctx form scope false), c (held-carrier kind)]
    {:form (with-element form c) :kind (if (= refused kind) refused (array-kind c))}))

(defmethod walk-form 'raster.core/muladd [ctx _ _ {:keys [scopes rebuild]}]
  (walk-body ctx (:body (first scopes)) #(rebuild [{:body %}] [])))

(defmethod walk-form 'raster.par/map [ctx _ form {:keys [scopes outer rebuild]}]
  (let [[{:keys [binders body] :as scope}] scopes
        [_ like :as outer] (walk-values ctx outer)
        node (allocated (walk-value (bind ctx binders [index]) (first body))
                        #(rebuild [(assoc scope :body [%])] (mapv :form outer)))]
    (cond (nil? like) node
          (element-of (:kind like)) (declared ctx form node (:tag (:kind like)))
          :else (do (when (:retyped node) (note! ctx :beside-unknown form (first form) [(:kind like) (:kind node)]))
                    {:form (with-element (:form node) nil) :kind {:unknown :like}}))))

(defn- walk-indexed
  "A `raster.par` form whose bodies see one index. Its value is its first
  array where `form-info` says so."
  [ctx op form {:keys [scopes outer rebuild]}]
  (let [arrays (walk-values ctx outer)
        cast (case op raster.par/stencil! (nth outer 4)
                   (raster.par/map! raster.par/map2! raster.par/pmap) (peek outer) nil)
        body-node (fn [ctx body array]
                    (case op
                      raster.par/map-void! {:form (walk-effect ctx body)}
                      raster.par/pmap (walk-value ctx body)
                      (stored ctx form (:kind array) cast (walk-value ctx body))))
        bodies (mapv (fn [{:keys [binders body]}]
                       (let [inner (bind ctx binders (repeat index))] (mapv #(body-node inner %1 %2) body arrays)))
                     scopes)
        nodes (apply concat bodies)
        allocates? (= 'raster.par/pmap op)
        c (cond cast (symbol (name cast)) allocates? 'double :else (element-of (:kind (first arrays))))
        c (when (carrier? c) c)
        out (rebuild (mapv #(assoc %1 :body (mapv :form %2)) scopes bodies) (mapv :form arrays))]
    {:form (cond-> out (= 1 (count nodes)) (with-element (when-not (= 'raster.par/map-void! op) c)))
     :kind (cond (some refused? nodes) refused
                 allocates? (array-kind c)
                 (= 0 (:return-type-arg (form/form-info (cons op (rest form))))) (:kind (first arrays))
                 :else {:unknown :array-form})}))

(doseq [op '[map! pmap map2! map-void! stencil! butterfly! scatter! gather rng-fill! active-ids! reduce-by-key]]
  (defmethod walk-form (symbol "raster.par" (name op)) [ctx op form scope]
    (walk-indexed ctx op form scope)))

(defmethod walk-form 'raster.par/atomic-add! [ctx _ form {:keys [outer rebuild]}]
  (let [[array at value] (walk-values ctx outer)
        ;; The form casts the value to the element type itself.
        value (cond->> value (:lit (:kind value)) (stored ctx form (:kind array) nil))]
    {:form (rebuild [] (mapv :form [array at value])) :kind (tag-kind (element-of (:kind array)))}))

(defmethod walk-form 'raster.par/collect! [ctx _ form {:keys [outer rebuild]}]
  (let [[counter & pairs] (walk-values ctx outer)]
    {:form (rebuild [] (into [(:form counter)]
                             (mapcat (fn [[array value]]
                                       (map :form [array (stored ctx form (:kind array) nil value)])))
                             (partition 2 pairs)))
     :kind {:unknown :array-form}}))

(defmethod walk-form 'raster.core/stencil! [ctx _ form {:keys [scopes outer rebuild]}]
  (let [[{:keys [body] :as scope}] scopes
        array (:kind (walk-value ctx (first (second form))))
        node (stored ctx form array nil (walk-value (bind ctx '[i] [index]) (first body)))]
    {:form (with-element (rebuild [(assoc scope :body [(:form node)])] (mapv :form (walk-values ctx outer)))
             (held-carrier {:tag (element-of array)}))
     :kind (if (refused? node) refused array)}))

(defn- walk-par-fold [ctx op form {:keys [scopes outer rebuild]}]
  (let [[{[acc i] :binders [body] :body :as scope}] scopes
        reduce? (= 'raster.par/reduce op)
        [before [init & after]] (split-at (if reduce? 0 1) outer)
        {:keys [init body kind]} (settle-fold ctx form acc init (bind (value-context ctx) [i] [index]) body)
        [[array] after] (map #(walk-values ctx %) [before after])
        out (rebuild [(assoc scope :body [(:form body)])]
                     (mapv :form (concat (when array [array]) [init] after)))]
    (if reduce?
      {:form out :kind kind}
      (let [cast (peek outer)
            c (if cast (symbol (name cast)) (held-carrier kind))
            slot (stored ctx form (:kind array) cast {:kind (if (:lit kind) {:tag (held-carrier kind)} kind)})]
        {:form (with-element out (when (carrier? c) c)) :kind (if (refused? slot) refused (:kind array))}))))

(doseq [op '[reduce scan scan-exclusive]]
  (defmethod walk-form (symbol "raster.par" (name op)) [ctx op form scope]
    (walk-par-fold ctx op form scope)))

(defn- accumulator-kind
  "The kind an accumulator's declared `dtype` names. `:element` is that of
  the elements of `output`."
  [ctx dtype output]
  (let [c (if (= :element dtype) (element-of (get-in ctx [:env output])) (symbol (name dtype)))]
    (if (carrier? c) {:tag c} {:unknown :dtype})))

(defn- walk-for-kinds [ctx forms kinds] (mapv #(:form (as-part ctx (walk-value ctx %1) %2)) forms kinds))

(defmethod walk-form 'raster.par/product-reduce! [ctx _ form _]
  (let [[head outputs components segments i bound locals results parameters
         combine-locals combined algebra] form
        kinds (mapv (fn [[_ _ dtype] output] (accumulator-kind ctx dtype output)) components outputs)
        ctx (value-context ctx)
        inner (-> ctx (bind (cons i (map first segments)) (repeat index))
                  (bind (map first components) kinds))
        region (fn [ctx locals results]
                 (let [[ctx locals] (bind-locals ctx locals)] [locals (walk-for-kinds ctx results kinds)]))
        [locals results] (region inner locals results)
        [combine-locals combined]
        (region (bind inner (mapcat identity parameters) (mapcat #(repeat 2 %) kinds)) combine-locals combined)
        [bound & bounds] (map :form (walk-values ctx (cons bound (map second segments))))]
    {:form (same form [head outputs
                       (mapv #(assoc %1 1 %2) components (walk-for-kinds ctx (map second components) kinds))
                       (mapv #(assoc %1 1 %2) segments bounds)
                       i bound locals results parameters combine-locals combined algebra])
     :kind nothing}))

(defmethod walk-form 'raster.par/segmented-fold-map! [ctx _ form _]
  (let [[head outputs segments i extent folds results] form
        ctx (value-context ctx)
        inner (bind ctx (cons i (map first segments)) (repeat index))
        [inner folds] (reduce (fn [[inner out] [acc identity dtype extent step & request]]
                                (let [kind (accumulator-kind ctx dtype (first outputs))
                                      then (bind inner [acc] [kind])
                                      [identity] (walk-for-kinds ctx [identity] [kind])
                                      [step] (walk-for-kinds then [step] [kind])]
                                  [then (conj out (into [acc identity dtype (:form (walk-value inner extent)) step]
                                                        request))]))
                              [inner []] folds)
        [extent & bounds] (map :form (walk-values ctx (cons extent (map second segments))))]
    {:form (same form [head outputs (mapv #(assoc %1 1 %2) segments bounds) i extent folds
                       (mapv :form (walk-values inner results))])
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
          c (or (class-field c (name sym)) {:unknown :symbol})
          :else {:unknown :symbol})))

(def ^:private carrying
  "The forms with a carry, walked until it settles."
  '#{loop* raster.core/reduce! raster.core/scan raster.par/reduce raster.par/scan raster.par/scan-exclusive})

(defn- walk-parts [ctx op form scope]
  (if (carrying op)
    (remembered ctx form #(walk-form % op form scope))
    (walk-form ctx op form scope)))

(defn- walk-node [ctx form]
  (cond
    (symbol? form) {:form form :kind (or (get-in ctx [:env form]) (symbol-kind ctx form))}
    (instance? Double form) {:form form :kind {:lit :decimal :const form}}
    (instance? Long form) {:form form :kind {:lit :integer :const form}}
    (and (seq? form) (seq form))
    (let [head (first form)
          kept (mex/kept-form form (:ns ctx) (:env ctx))]
      (cond
        (and (symbol? head) (special-symbol? head))
        (if (mex/well-formed? form) (walk-parts ctx head form nil) (as-written form))
        (:scope kept) (walk-parts ctx (:op kept) form (:scope kept))
        kept (do (note! ctx :unknown-form form (:op kept) []) (as-written form))
        :else (walk-call ctx form)))
    (and (coll? form) (not (seq? form)) (not (record? form)))
    {:form (mex/rebuild-collection
            form (mapv :form (walk-values ctx (if (map? form) (mapcat identity form) form))))
     :kind {:tag (cond (vector? form) 'clojure.lang.IPersistentVector
                       (map? form) 'clojure.lang.IPersistentMap
                       (set? form) 'clojure.lang.IPersistentSet
                       :else 'clojure.lang.IPersistentCollection)}}
    :else {:form form :kind (value-kind form)}))

(defn- run
  "Convert a body where `names` have `kinds`. `target` holds the kinds that
  a `recur` of the body rebinds."
  [ns names kinds target body ret]
  (let [ns (the-ns ns)
        notes (volatile! [])
        ctx {:ns ns :env (zipmap names kinds) :notes notes :target target
             :memo (volatile! {}) :walked (java.util.IdentityHashMap.)}]
    (binding [*ns* ns]
      (let [node (walk-body ctx (mapv #(mex/expand-scoped % ns names) body) vec)
            {:keys [form kind]} (declared ctx (last body) node ret)]
        {:body form :undecided (vec (distinct @notes)) :result kind}))))

(defn convert
  "Convert the literal values of a method body, given as its source forms in
  namespace `ns` with its parameters, their annotations and dispatch tags,
  and the tag of its declared result or nil. Returns `:body`, the converted
  forms in the closed core; `:undecided`, the calls and forms left as written
  as {:reason :form :op :operands}; and `:result`, the kind of the value."
  [{:keys [params annotations tags ret body ns]}]
  (let [ns (the-ns ns)
        kinds (binding [*ns* ns] (mapv declared-kind (concat annotations (repeat nil)) tags))]
    (run ns params kinds {:kinds kinds :updates (volatile! [])} body ret)))

(defn convert-expression
  "`convert` for one expression whose free names have the tags of the map
  `env`."
  [env form ns]
  (run ns (keys env) (binding [*ns* (the-ns ns)] (mapv tag-kind (vals env))) nil [form] nil))
