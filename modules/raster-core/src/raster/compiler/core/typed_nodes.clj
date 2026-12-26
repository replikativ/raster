(ns raster.compiler.core.typed-nodes
  "The nodes of a typed program (design/v0.3/typed-program.md): what a checker
  type says as a kind of `literal-rule`, and the conversions of literal values.

  A node is one of TypedClojure's analyzer with its type under `u/expr-type`.
  A number constant has the checker's singleton type, and so has a name bound
  to one. Any other literal value has the type `(I Double DecimalLiteral)` or
  `(I Long IntegerLiteral)`. A value without a static type has the type
  Unchecked, whose symbol is the reason. A conversion is a node of its own:

    ::convert            the value of `:expr` at carrier `:carrier`
    :const with `::at`   a constant held at a carrier; `::reads` is the name
                         it stands for, if any

  `opts` are the checker's, with the state of one check:

    ::log        what is left undecided and what failed inside the checker
    ::cache      facts looked up once, by a key
    ::settling?  whether the carries of a loop around are still looked for"
  (:require [clojure.core.typed.util-vars :as vs]
            [typed.clj.checker.parse-unparse :as prs]
            [typed.cljc.runtime.env :as env]
            [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.check :as check]
            [typed.cljc.checker.check-below :as below]
            [typed.cljc.checker.check-impl :as impl]
            [typed.cljc.checker.datatype-env :as datatypes]
            [typed.cljc.checker.object-rep :as obj]
            [typed.cljc.checker.type-ctors :as c]
            [typed.cljc.checker.type-rep :as r]
            [typed.cljc.checker.utils :as u]
            [typed.cljc.checker.var-env :as var-env]
            [raster.compiler.core.literal-rule :as rule :refer [carrier? default-carrier fit]]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.util :as util])
  (:import [java.util IdentityHashMap]))

(definterface DecimalLiteral)
(definterface IntegerLiteral)

(def ^:private markers {:decimal [Double DecimalLiteral] :integer [Long IntegerLiteral]})

(defn cached
  "A fact looked up once per check."
  [opts key f]
  (let [found (get @(::cache opts) key ::none)]
    (if (= ::none found)
      (let [v (f)] (vswap! (::cache opts) assoc key v) v)
      found)))

;; ================================================================
;; Types and kinds
;; ================================================================

(defn unknown-type [reason] (r/-unchecked (symbol (name reason))))

(def refused
  "The type of a value that holds a refused conversion."
  (unknown-type :refused))

(defn- class-type [^Class c opts]
  (let [sym (symbol (.getName c))]
    ;; TypedClojure takes a `deftype` that is not annotated for one without
    ;; fields, and prints a warning each time.
    (when (and (c/isa-DataType? c) (nil? (datatypes/get-datatype (env/checker opts) sym opts)))
      (swap! (::c/RClass-of-cache opts) update sym #(or % (r/DataType-maker sym nil nil (array-map) (c/isa-Record? c)))))
    (c/RClass-of-with-unknown-params sym opts)))

(defn- literal-type [lit opts]
  (cached opts [:literal lit]
          #(r/Intersection-maker (into (r/sorted-type-set []) (map (fn [c] (class-type c opts))) (markers lit)))))

(defn- class-named
  "The class an RClass, DataType or Instance type names, nil for none."
  [t]
  (try (clojure.lang.RT/classForNameNonLoading (name (:the-class t))) (catch ClassNotFoundException _ nil)))

(declare kind-of)

(defn- function-arity
  "The arity of `literal-rule` that a function type declares."
  [{:keys [dom rng rest]} opts]
  (let [tag (fn [t]
              (let [t (c/fully-resolve-type t opts)]
                (cond (r/FnIntersection? t) nil
                      (and (r/RClass? t) (= 'java.lang.Number (:the-class t))) 'Number
                      :else (:tag (kind-of t opts)))))]
    {:tags (mapv #(or (tag %) 'Object) dom) :least (when rest (count dom)) :ret (tag (:t rng))}))

(defn- function-kind
  "The kind of a function type. One with several signatures for a count of
  operands declares none for it."
  [t opts]
  (let [arities (mapv #(function-arity % opts) (:types t))]
    (cond-> {:unknown :function}
      (apply distinct? (map (juxt :least (comp count :tags)) arities)) (assoc :arities arities))))

(defn- union-kind [kinds]
  (cond (every? :lit kinds) (rule/joint kinds)
        (and (:tag (first kinds)) (apply = kinds)) (first kinds)
        :else {:unknown :branches}))

(defn kind-of
  "The kind (`literal-rule`) of a type. A class has the tag it was declared by."
  [t opts]
  (let [t (c/fully-resolve-type t opts)]
    (cond
      (r/Unchecked? t) (let [reason (:vsym t)]
                         {:unknown (if (simple-symbol? reason) (keyword reason) :undeclared)})
      (r/Value? t) (let [v (:val t)]
                     (cond (instance? Double v) {:lit :decimal :const v}
                           (instance? Long v) {:lit :integer :const v}
                           :else (rule/value-kind v)))
      (r/Bottom? t) {:none true}
      (r/Union? t) (union-kind (map #(kind-of % opts) (:types t)))
      (r/Intersection? t) (or (some (fn [lit] (when (= t (literal-type lit opts)) {:lit lit})) (keys markers))
                              (let [kinds (map #(kind-of % opts) (:types t))]
                                (if (some :arities kinds) (dissoc (apply merge kinds) :unknown) {:unknown :type})))
      (r/FnIntersection? t) (function-kind t opts)
      (or (r/RClass? t) (r/DataType? t) (r/Instance? t))
      (cached opts [:kind (:the-class t)]
              #(if-let [c (class-named t)] (rule/instance-kind c) {:unknown :class}))
      (r/PrimitiveArray? t)
      (or (@(::cache opts) [:kind t])
          (let [^Class component (:jtype t)]
            (if (.isPrimitive component)
              {:tag (rule/class-tag (.arrayType component))}
              {:unknown :array})))
      (r/HeterogeneousMap? t) {:tag 'clojure.lang.IPersistentMap}
      (r/HeterogeneousVector? t) {:tag 'clojure.lang.IPersistentVector}
      (r/HSet? t) {:tag 'clojure.lang.IPersistentSet}
      :else {:unknown :type})))

(defn- array-type [^Class component opts]
  (prs/parse-type (list 'Array (symbol (.getName component))) (assoc opts ::prs/parse-type-in-ns 'clojure.core)))

(defn tag-type
  "The type of a value of a dispatch tag."
  [tag opts]
  (cached opts [:tag tag]
          #(let [c (when tag (rule/tag-class tag))
                 {:keys [unknown]} (rule/tag-kind tag)]
             (cond (= 'void tag) r/-nil
                   unknown (unknown-type unknown)
                   (nil? c) (unknown-type :class)
                   :else
                   (let [boxed (types/primitive-info tag)
                         t (cond boxed (class-type boxed opts)
                                 (.isArray c) (array-type (.getComponentType c) opts)
                                 :else (class-type c opts))
                         key [:kind (if (r/PrimitiveArray? t) t (:the-class t))]]
                     (when-not (contains? @(::cache opts) key)
                       (vswap! (::cache opts) assoc key {:tag tag}))
                     t)))))

(defn carrier-type [c opts] (tag-type c opts))

(defn- arity-type [{:keys [tags least ret]} opts]
  (let [dom (mapv #(if (= 'Number %) (class-type Number opts) (tag-type % opts)) tags)]
    (if least
      (r/make-Function dom (tag-type ret opts) :rest (unknown-type :undeclared))
      (r/make-Function dom (tag-type ret opts)))))

(defn kind-type
  "The type of a value of a kind."
  [{:keys [tag arities lit none unknown]} opts]
  (cond arities (let [function (apply r/make-FnIntersection (map #(arity-type % opts) arities))]
                  (if tag (r/Intersection-maker (r/sorted-type-set [function (tag-type tag opts)])) function))
        lit (literal-type lit opts)
        tag (tag-type tag opts)
        none r/-nothing
        :else (unknown-type unknown)))

(defn type-of [node] (r/ret-t (u/expr-type node)))
(defn kind [node opts] (kind-of (type-of node) opts))
(defn unknown? [t] (r/Unchecked? t))
(defn refused? [node] (= refused (type-of node)))
(defn diverges?
  "Whether a node has no value: `recur`, `throw`."
  [node]
  (r/Bottom? (type-of node)))

(defn computed
  "The type of a value that is computed: no constant any more."
  [t opts]
  (let [k (kind-of t opts)] (if (:lit k) (literal-type (:lit k) opts) t)))

(defn held
  "The type of a value that is passed on boxed. A literal value is then one of
  the class it is computed at."
  [t opts]
  (let [k (kind-of t opts)] (if (:lit k) (carrier-type (default-carrier k) opts) t)))

(defn- general
  "The type without what only one value or form of its tag tells."
  [t opts]
  (let [k (kind-of t opts)] (if (and (:tag k) (not (:arities k))) (tag-type (:tag k) opts) t)))

(defn join-types
  "The type of the parts of a carry or branch, by `rule/join-kinds` where one
  of them is a number and as the checker's union elsewhere."
  [ts opts]
  (let [ts (remove r/Bottom? ts)
        kinds (map #(kind-of % opts) ts)]
    (cond (empty? ts) r/-nothing
          (some unknown? ts) (first (filter unknown? ts))
          (some rule/held-carrier kinds) (kind-type (rule/join-kinds kinds) opts)
          (apply = ts) (first ts)
          :else (c/Un (mapcat (fn [t] (map #(general % opts) (if (r/Union? t) (:types t) [t]))) ts) opts))))

;; ================================================================
;; Nodes
;; ================================================================

(defn typed
  "The node with a type, and with nothing known by propositions."
  [node t]
  (assoc node u/expr-type (r/ret t)))

(defn retyped
  "The node with another type and the propositions it has."
  [node t]
  (update node u/expr-type assoc :t t :o obj/-empty))

(defn check
  "The checked node of an expression."
  [expr opts]
  ((::check/check-expr opts) expr nil opts))

(defn note!
  "Record what the rule leaves undecided."
  [opts reason form op kinds]
  (vswap! (::log opts) conj
          {:reason reason :form form :op op
           :operands (mapv #(or (:tag %) (:lit %) :unknown) kinds)}))

(defn failure
  "An exception of the checker, or an error it has collected as a map, at the
  source `form`."
  [cause form]
  (let [{:keys [message] :as error} (when (map? cause) cause)
        cause (if error (ex-info (str message) (dissoc error :message)) cause)]
    {:failure (or (ex-message cause) (str (class cause))) :form form :cause cause}))

(defn fail!
  "Record a failure inside the checker at a node."
  [opts {:keys [form]} cause]
  (vswap! (::log opts) conj (failure cause form)))

(defn- refuse [opts reason node c]
  (let [k (kind node opts)]
    (note! opts reason (:form node) nil [k {:tag c}])
    (typed node refused)))

(defn- tails
  "The paths to the expressions that give a node's value, nil where the node
  computes it."
  [{:keys [op] :as node}]
  (case op
    :do [[:ret]]
    (:let :letfn :loop :catch) [[:body]]
    :case-then [[:then]]
    :if [[:then] [:else]]
    :case (into [[:default]] (map #(vector :thens %)) (range (count (:thens node))))
    :try (into [[:body]] (map #(vector :catches %)) (range (count (:catches node))))
    (::tail node)))

(defn at-tails
  "`node` with `f`, node to node, applied to the expressions that give its
  value. Its type is then t, unless `f` refused one of them."
  [node t f]
  (if (diverges? node)
    node
    (if-let [paths (tails node)]
      (let [node (reduce #(update-in %1 %2 at-tails t f) node paths)]
        (retyped node (if (some #(refused? (get-in node %)) paths) refused t)))
      (f node))))

(defn- convert [node c t]
  (typed {:op ::convert :form (list (rule/converter c) (:form node)) :env (:env node)
          :carrier c :expr node :children [:expr]}
         t))

(defn- constant [{:keys [op env name] ::keys [reads]} v c t]
  (typed {:op :const :type :number :literal? true :val v :form v :env env :children []
          ::at c ::reads (if (= :local op) name reads)}
         t))

(defn- number-at
  "A literal value whose number is the node itself, at carrier c and of type
  t. While the carries of a loop settle a refused constant keeps the type it
  is meant to have, since they may move on to a carrier that holds it."
  [{::keys [stands-for] :as node} c t opts]
  (let [{:keys [const] :as k} (kind node opts)
        {:keys [value] reason :refused} (when const (arithmetic/constant-at const (keyword c)))]
    (cond (= c (default-carrier k)) (assoc (typed node t) ::at c)
          (not= c (fit k c)) (refuse opts :decimal-at-integer node c)
          reason (cond-> (refuse opts reason node c) (::settling? opts) (typed t))
          const (constant node value c t)
          ;; The numbers a name stands for are checked in place.
          (and stands-for (refused? (at-tails stands-for t #(number-at % c t opts)))) (typed node refused)
          :else (convert node c t))))

(defn at
  "The node where a value of carrier c is wanted. A literal value is
  converted and a narrower typed one widened."
  [node c opts]
  (let [k (kind node opts)
        t (carrier-type c opts)]
    (cond (:lit k) (at-tails node t #(number-at % c t opts))
          (and (carrier? (:tag k)) (carrier? c) (< (rule/rank (:tag k)) (rule/rank c)))
          (at-tails node t #(convert % c t))
          :else node)))

(defn- as-decimal
  "An integer literal value as a part of a decimal whole: a double."
  [node opts]
  (at-tails node (literal-type :decimal opts)
            (fn [leaf]
              (let [{:keys [const]} (kind leaf opts)]
                (number-at leaf 'double (if const (r/-val (double const)) (literal-type :decimal opts)) opts)))))

(defn as-part
  "The node as a part of a whole of type t."
  [node t opts]
  (let [whole (kind-of t opts)
        part (kind node opts)]
    (cond (and (= :decimal (:lit whole)) (= :integer (:lit part))) (as-decimal node opts)
          (carrier? (:tag whole)) (at node (:tag whole) opts)
          :else node)))

(defn conflict
  "`node` where elements of another type are declared."
  [node form kinds opts]
  (note! opts :element-conflict form (when (seq? form) (first form)) kinds)
  (typed node refused))

(defn declared
  "`node`, the value of `form`, where a value of tag `tag` is declared. A
  literal value takes it, and so do the elements of an array made from one."
  [node form tag opts]
  (let [k (kind node opts)
        element (types/primitive-array-element-types tag)]
    (cond (and (:lit k) (carrier? tag)) (at node tag opts)
          (and (rule/element-of k) (carrier? element) (not= tag (:tag k)))
          (at-tails node (tag-type tag opts)
                    (fn [{::keys [with-element] :as leaf}]
                      (if with-element (with-element element opts) (conflict leaf form [(kind leaf opts) {:tag tag}] opts))))
          :else node)))

(defn branches
  "`node` whose value is that of its tails. Beside one carrier the literal
  ones are converted to it. The value of a statement is not used."
  [{:keys [form op] :as node} opts]
  (let [paths (tails node)
        parts (map #(get-in node %) paths)
        types (map type-of parts)
        kinds (map #(kind % opts) parts)
        others (distinct (remove (some-fn :lit :none) kinds))
        literal? (some :lit kinds)
        statement? (= :ctx/statement (:context (:env node)))
        t (cond (some unknown? types) (first (filter unknown? types))
                (and literal? (or (next others) (and statement? (seq others)))) (unknown-type :branches)
                (next others) (c/Un types opts)
                :else (join-types types opts))]
    (when (and literal? (not statement?) (unknown? t) (not-any? refused? parts)
               (or (some :unknown others) (every? (comp carrier? :tag) others)))
      (note! opts :beside-unknown form (if (seq? form) (first form) op) (remove :none kinds)))
    (let [node (if statement? node (reduce #(update-in %1 %2 as-part t opts) node paths))]
      (retyped node (if (some #(refused? (get-in node %)) paths) refused t)))))

;; ================================================================
;; The checker's own rules
;; ================================================================

(defn with-names
  "`opts` where lexical names have types."
  [opts names types]
  (cond-> opts (seq names) (update-in [::vs/lexical-env :l] into (map vector names types))))

(defn- complete
  "`out`, what a rule of the checker made of `node`, with every child checked.
  `checked` holds those the rule asked for. TypedClojure does not check what
  follows a part whose types or propositions contradict each other, and gives
  it the empty type."
  [node out checked opts]
  (let [asked (volatile! (seq (map checked (ast/children node))))
        next-asked (fn [] (let [child (first @asked)] (vswap! asked next) child))
        bound (filter u/expr-type (:bindings out))
        opts (with-names opts (map :name bound) (map type-of bound))
        whole (fn [child]
                (let [found (next-asked)]
                  (cond (or (= :unanalyzed (:op child)) (nil? (u/expr-type child))) (check (dissoc child u/expr-type) opts)
                        (and found (diverges? child) (not (diverges? found))) found
                        :else child)))
        completed (ast/update-children out whole)]
    (if (diverges? completed) (typed completed (type-of (get-in completed (first (tails completed))))) completed)))

(defn attempt
  "What f gives, a step of the checker for `node`. Where it fails, the failure
  is recorded and `otherwise` returned."
  [node opts otherwise f]
  (let [failed (fn [e] (util/rethrow-compiler-invariant! e) (fail! opts node e) otherwise)]
    (try (f) (catch Exception e (failed e)) (catch AssertionError e (failed e)))))

(defn var-type
  "The type a Var is annotated with, nil for none. An annotation that does not
  resolve is a failure at `node`."
  [v node opts]
  (attempt node opts nil #(var-env/lookup-Var-nofail (symbol v) opts)))

(defn delegate
  "The checker's own rule for a node. `given` maps children to nodes that are
  checked already. Where the rule fails, the failure is recorded and the value
  has no type. A failure of our own rules for a child is not one of it."
  ([node opts] (delegate node nil opts))
  ([node given opts]
   (let [errors (atom [])
         seen (IdentityHashMap.)
         ours (volatile! nil)
         check-child (fn [expr expected child-opts]
                       (let [child-opts (merge child-opts (select-keys opts [::check/check-expr ::vs/type-errors]))
                             child (or (.get seen expr)
                                       (try (check expr child-opts)
                                            (catch Throwable e (vreset! ours e) (throw e))))]
                         (.put seen expr child)
                         (cond-> child
                           expected (update u/expr-type below/maybe-check-below expected child-opts))))
         failed (fn [e]
                  (when (identical? e @ours) (throw e))
                  (util/rethrow-compiler-invariant! e)
                  (swap! errors conj e)
                  nil)]
     (doseq [[expr child] given] (.put seen expr child))
     (let [out (try (impl/-check node nil (assoc opts ::check/check-expr check-child ::vs/type-errors errors))
                    (catch Exception e (failed e))
                    (catch AssertionError e (failed e)))
           result (some-> out u/expr-type)]
       (when-not (or (seq @errors) (and (r/TCResult? result) (not (r/TCError? (r/ret-t result)))))
         (failed (ex-info "The checker gives no type" {:type result})))
       (if-let [[cause] (seq @errors)]
         (do (fail! opts node cause)
             (typed (ast/update-children node #(or (.get seen %) (check % opts))) (unknown-type :failure)))
         (complete node out #(.get seen %) opts))))))
