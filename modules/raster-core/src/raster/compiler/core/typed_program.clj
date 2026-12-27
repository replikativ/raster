(ns raster.compiler.core.typed-program
  "The typed program of a method (design/v0.3/typed-program.md). TypedClojure's
  checker traverses it once, with Raster's rules for calls, carries, branches,
  functions and array forms. `check-program` and `check-expression` give the
  checked tree, `typed-source` the source it stands for.

  The nodes are described in `typed-nodes`, `typed-expansion`, `typed-calls`
  and `typed-forms`."
  (:require [typed.clj.checker.check-form :as check-form]
            [typed.clj.checker.check.unanalyzed :as unanalyzed]
            [typed.clj.checker.utils :refer [->opts]]
            [typed.cljc.analyzer :as ana]
            [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.check :as check]
            [typed.cljc.checker.check-form :as form-info]
            [typed.cljc.checker.check.if :as check-if]
            [typed.cljc.checker.lex-env :as lex]
            [typed.cljc.checker.type-rep :as r]
            [typed.cljc.checker.utils :as u]
            [typed.cljc.checker.var-env :as var-env]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.tc-extensions]
            [raster.compiler.core.typed-calls :as calls]
            [raster.compiler.core.typed-carries :as carries]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-forms :as forms]
            [raster.compiler.core.typed-nodes :as nodes :refer [check delegate kind type-of typed unknown-type]]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.world :as world]
            [raster.compiler.ir.form :as form])
  (:import [java.util IdentityHashMap]))

;; ================================================================
;; Branches
;; ================================================================

(defn- refined
  "`opts` with what a proposition about a test says of the names. A branch that
  the types make unreachable keeps them as they are: a declared class admits
  nil, so the branch may run."
  [proposition node opts]
  (nodes/attempt node opts opts
                 #(let [[env reachable?] (check-if/update-lex+reachable (lex/lexical-env opts) proposition opts)]
                    (cond-> opts reachable? (var-env/with-lexical-env env)))))

(defn- check-if [{:keys [test then else] :as node} opts]
  (let [test (check test opts)
        {then-f :then else-f :else :as fs} (r/ret-f (u/expr-type test))
        then-opts (refined then-f node opts)
        else-opts (refined else-f node opts)
        then (check then then-opts)
        else (check else else-opts)
        ;; The nil that ends a `cond` with an `:else` is never the value.
        end? (and (nil? (:form else)) (= :then (form/constant-if-branch (:form test))))
        else (cond-> else end? (typed r/-nothing))
        node (typed (assoc node :test test :then then :else else) (unknown-type :branches))
        propositions (nodes/attempt node opts nil
                                    #(check-if/combine-rets fs (u/expr-type then) (lex/lexical-env then-opts)
                                                            (u/expr-type else) (lex/lexical-env else-opts) opts))]
    (nodes/branches (cond-> node propositions (assoc u/expr-type propositions)) opts)))

(defn- check-case
  "A `case`. One arm for several constants is one node."
  [{:keys [test tests thens default] :as node} opts]
  (let [arms (IdentityHashMap.)
        arm (fn [{:keys [then]}]
              (or (.get arms (:form then))
                  (let [checked (check then opts)] (.put arms (:form then) checked) checked)))
        ;; TypedClojure takes a `long` and the Integer keys of `case*` for never
        ;; equal, and would skip the arm. So the test says nothing of the arms.
        thens (mapv #(let [then (arm %)] (typed (assoc % :then then) (type-of then))) thens)
        tests (mapv #(let [constant (check (:test %) opts)] (typed (assoc % :test constant) (type-of constant))) tests)]
    (nodes/branches (typed (assoc node :test (check test opts) :tests tests :thens thens :default (check default opts))
                           (unknown-type :branches))
                    opts)))

(defn- check-catch [{:keys [local body] c :class :as node} opts]
  (let [class (calls/class-named c)
        t (nodes/kind-type (if class (rule/class-kind class) {:unknown :class}) opts)
        local (typed (expansion/analyzed local opts) t)
        body (check body (nodes/with-names opts [(:name local)] [t]))]
    (typed (assoc node :class (check c opts) :local local :body body) (type-of body))))

;; ================================================================
;; Names and functions
;; ================================================================

(defn- check-binding
  "The binding of a `let`. A hint types a value that has no type."
  [{:keys [form init] :as node} opts]
  (let [init (check init opts)
        node (assoc node :init init u/expr-type (u/expr-type init))]
    (if (and (:tag (meta form)) (nodes/unknown? (type-of init)) (not (nodes/refused? init)) (not (:open (kind init opts))))
      (typed node (carries/hint-type node opts))
      node)))

(defn- check-local [{:keys [name] :as node} opts]
  (if (nodes/lookup name opts) (delegate node opts) (typed node (unknown-type :symbol))))

(defn- function-type
  "The type of a `fn*` as its parameter vectors declare it."
  [{:keys [form]} opts]
  (nodes/kind-type {:unknown :function :arities (mapv #(rule/hinted-arity *ns* % nil) (expansion/parameter-vectors form))} opts))

(defn- check-function
  "A `fn*`. A parameter has the type of its hint, and a primitive hint on the
  parameters declares the result."
  [{:keys [form methods local] :as node} opts]
  (let [t (function-type node opts)
        local (some-> local (expansion/analyzed opts) (typed t))
        opts (cond-> opts local (nodes/with-names [(:name local)] [t]))
        check-method (fn [method parameters]
                       (let [{:keys [params]} (expansion/analyzed method opts)
                             types (map #(carries/hint-type (expansion/analyzed % opts) opts) params)
                             {:keys [body] :as method} (carries/check-method method types opts)
                             body (nodes/declared body form ('#{double long} (:tag (meta parameters))) opts)]
                         (typed (assoc method :body body) (type-of body))))]
    (typed (cond-> (assoc node :methods (mapv check-method methods (expansion/parameter-vectors form))) local (assoc :local local)) t)))

(defn- check-reify [{:keys [methods] :as node} opts]
  (let [check-method (fn [method]
                       (let [{:keys [this params]} (expansion/analyzed method opts)
                             [this & params] (map #(expansion/analyzed % opts) (cons this params))
                             this (typed this (carries/hint-type this opts))]
                         (assoc (carries/check-method method (map #(carries/hint-type % opts) params)
                                                      (nodes/with-names opts [(:name this)] [(type-of this)]))
                                :this this)))]
    (typed (assoc node :methods (mapv check-method methods)) (unknown-type :function))))

(defn- check-letfn
  "A `letfn*`. Every function may call every other one, so what they declare is
  known before one of them is checked."
  [{:keys [bindings body] :as node} opts]
  (let [bindings (mapv #(expansion/analyzed % opts) bindings)
        types (mapv (fn [{:keys [init]}]
                      (let [{:keys [op] :as function} (expansion/analyzed init opts)]
                        (if (= :fn op) (function-type function opts) (unknown-type :function))))
                    bindings)
        opts (nodes/with-names opts (map :name bindings) types)
        body (check body opts)]
    (typed (assoc node :bindings (mapv #(typed (assoc %1 :init (check (:init %1) opts)) %2) bindings types) :body body)
           (type-of body))))

(defn- check-var
  "A Var as a value. A number in it is a value of its class, not a literal."
  [{v :var :as node} opts]
  (typed node (if (and (bound? v) (not (:dynamic (meta v))) (number? @v))
                (nodes/kind-type (rule/value-kind (world/read-value! v)) opts)
                (or (nodes/var-type v node opts) (unknown-type :symbol)))))

;; ================================================================
;; Every node
;; ================================================================

(defn- check-parts
  "`node` with its parts checked and a type of its own."
  [node t opts]
  (typed (ast/update-children node #(check % opts)) t))

(defn- check-collection
  "A collection literal. It holds its elements boxed, a literal value as one of
  its class. TypedClojure drops an unknown part of a union, so an unknown
  element counts as anything in the type of the collection. The collection has
  no type while an element waits."
  [node opts]
  (let [checked (ast/update-children node #(check % opts))
        element #(let [t (type-of %)]
                   (cond (nodes/unknown? t) (typed % r/-any) (:lit (kind % opts)) (typed % (nodes/held t opts)) :else %))
        names (rule/open-names (map #(kind % opts) (ast/children checked)))]
    (typed checked (if (seq names)
                     (nodes/waiting names)
                     (type-of (delegate node (map vector (ast/children node) (map element (ast/children checked))) opts))))))

(defn- check-as-written
  [{:keys [form] ::expansion/keys [unknown refused] :as node} opts]
  (when unknown (nodes/note! opts :unknown-form form unknown []))
  (when refused (nodes/fail! opts node refused))
  (typed node (unknown-type :as-written)))

(defn- check-node [{:keys [op] :as node} opts]
  (case op
    ::expansion/as-written (check-as-written node opts)
    ::expansion/kept (forms/check-kept node opts)
    :binding (check-binding node opts)
    :local (check-local node opts)
    :loop (carries/remembered node opts #(carries/check-loop node %))
    :recur (carries/check-recur node opts)
    :if (check-if node opts)
    :case (check-case node opts)
    :catch (check-catch node opts)
    :try (nodes/branches (delegate node opts) opts)
    :fn (check-function node opts)
    :reify (check-reify node opts)
    :letfn (check-letfn node opts)
    :invoke (calls/check-invoke node opts)
    (:host-call :host-field :host-interop) (calls/check-host node opts)
    :new (calls/check-new node opts)
    :set! (calls/check-set! node opts)
    :var (check-var node opts)
    :the-var (typed node (nodes/tag-type 'clojure.lang.Var opts))
    :quote (check-parts node (nodes/kind-type (rule/value-kind (second (:form node))) opts) opts)
    :throw (check-parts node r/-nothing opts)
    (:monitor-enter :monitor-exit) (check-parts node (nodes/tag-type 'void opts) opts)
    (:vector :map :set) (check-collection node opts)
    :with-meta (let [node (check-parts node r/-nothing opts)]
                 (assoc node u/expr-type (u/expr-type (:expr node))))
    :maybe-class (typed node (if-let [c (calls/class-named node)] (r/-val c) (unknown-type :symbol)))
    :maybe-host-form (typed node (nodes/kind-type (calls/static-field node) opts))
    (delegate node opts)))

(defn- check-expr
  "The checked node of an expression, for `::check/check-expr`. Only a number
  and a name bound to one are constants, and a node without a value makes
  nothing known."
  [expr _expected opts]
  (let [{:keys [op] :as node} (check-node (expansion/analyzed expr opts) opts)]
    (cond (nodes/diverges? node) (typed node r/-nothing)
          (#{:const :local :binding} op) node
          :else (update node u/expr-type update :t nodes/computed opts))))

;; ================================================================
;; The program
;; ================================================================

(defmacro ^:private program
  "The form by which a method reaches the checker, which has a rule for it."
  [_method]
  (throw (ex-info "Only the checker reads this form" {})))

(defn check-method
  "The rule of `program`: the checked `fn*` of the method. `::kind-of` tells
  the kind of a node in it."
  [{[_ {:keys [params tags annotations ret body]}] :form :keys [env]} _expected opts]
  (let [log (volatile! [])
        opts (assoc opts
                    ::check/check-expr check-expr
                    ;; `typed-expansion` has expanded what the analyzer sees.
                    ::ana/macroexpand-1 (fn [form _env _opts] form)
                    ::nodes/log log ::nodes/cache (volatile! {})
                    ::expansion/made (IdentityHashMap.) ::carries/remembered (IdentityHashMap.))
        node (expansion/analyzed (ana/unanalyzed (list* 'fn* (vec params) body) (assoc env :context :ctx/expr) opts) opts)
        types (mapv #(nodes/kind-type (rule/declared-kind %1 %2) opts) (concat annotations (repeat nil)) tags)
        method (carries/check-method (first (:methods node)) types opts)
        body (nodes/declared (:body method) (last body) ret opts)]
    (typed (assoc node :methods [(typed (assoc method :body body) (type-of body))]
                  ::kind-of #(dissoc (kind % opts) :const) ::log @log)
           (unknown-type :function))))

(unanalyzed/install-unanalyzed-special `program `check-method)

(defn- distinct-by [f xs] (vals (reduce (fn [m x] (update m (f x) #(or % x))) (array-map) xs)))

(defn check-program
  "Check the body of a method, given as its source forms in namespace `ns`,
  with its parameters, their annotations and dispatch tags, and the tag of its
  declared result or nil. Without tags the parameters have those of their
  annotations or hints. Returns

    :ast        the checked `fn*`
    :kind-of    a function of a node in it, the kind of its value (`literal-rule`)
    :result     the kind of the method's value
    :undecided  the calls and forms that the literal rule leaves open, as
                {:reason :form :op :operands}
    :failures   what failed inside the checker, as {:failure :form :cause}"
  [{:keys [params annotations tags ns] :as method}]
  (let [method (assoc method :tags (or tags (types/extract-tags params (or annotations (map (constantly nil) params)))))]
    (binding [*ns* (the-ns ns)]
      (let [{:keys [checked-ast ex type-errors]}
            (form-info/check-form-info-with-config
             (dissoc (check-form/config-map) :emit-form :runtime-check-expr)
             (list `program method) {:checked-ast true :check-config {:check-form-eval :never}}
             (->opts))]
        (when ex (throw ex))
        (let [kind-of (::kind-of checked-ast)
              {failures true undecided false} (group-by (comp boolean :failure) (::log checked-ast))
              failures (concat failures (map #(nodes/failure % (:form %)) type-errors))]
          {:ast (dissoc checked-ast ::log ::kind-of) :kind-of kind-of :result (kind-of (:body (first (:methods checked-ast))))
           :undecided (vec (distinct undecided))
           :failures (vec (distinct-by (juxt :failure :form) failures))})))))

(defn check-expression
  "`check-program` for one expression whose free names have the tags of the
  map `env`."
  [env form ns]
  (check-program {:params (vec (keys env)) :tags (vec (vals env)) :body [form] :ns ns}))
