(ns raster.compiler.core.typed-calls
  "The calls of a typed program. The kinds of the checked operands select the
  method (`literal-rule`), and its parameters convert the literal ones.

  A call node says under `::call` what it calls: `:definition`, the method
  entry or template of a generic, the Var, the member of a class, the symbol of
  host arithmetic at carriers that no member takes, or the function itself,
  with `:tags`, those of the operands as they are passed, and `:return`, the tag
  of the value. nil stands for a tag that is not known. `{:dynamic reason}` is
  a call that is selected when it runs.

  The call of an inline function has under `::expansion` what it stands for:
  `:params`, the unique names of its operands as they are passed, and `:body`,
  the checked expression over them."
  (:require [typed.cljc.analyzer :as ana]
            [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.type-ctors :as c]
            [typed.cljc.checker.type-rep :as r]
            [typed.cljc.checker.utils :as u]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.typed-carries :as carries]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes :refer [at cached check kind note! type-of typed]]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.world :as world])
  (:import [clojure.lang Numbers Util]))

;; ================================================================
;; A call and its operands
;; ================================================================

(defn- kinds-of [args opts] (mapv #(dissoc (kind % opts) :const :open) args))

(defn class-named
  "The class a node names, nil for any other expression."
  ^Class [{:keys [form env]}]
  (let [c (if (and (symbol? form) (not (contains? (:locals env) form))) (mex/resolve-head *ns* form) form)]
    (when (class? c) c)))

(defn- result-type
  "The type of a call of `args` from t, that of its method or declaration."
  [{:keys [target]} args t opts]
  (nodes/call-type t (cond->> args (and target (not (class-named target))) (cons target)) opts))

(defn- unknown-call
  "A call whose value has no type and whose operands stay as they are."
  [node args reason opts]
  (let [t (result-type node args (nodes/unknown-type reason) opts)]
    (typed (assoc node :args (vec args) ::call {:dynamic (:unknown (nodes/kind-of t opts))}) t)))

(defn- converted
  "A call with each operand converted to its one of `tags` where that is a
  carrier, and a value of `result`, a kind."
  [node args {:keys [tags definition] result :kind} opts]
  (let [t (result-type node args (nodes/kind-type result opts) opts)
        args (mapv #(if %2 (at %1 %2 opts) %1) args (or tags (repeat nil)))]
    (assoc (typed (assoc node :args args) (if (some nodes/refused? args) nodes/refused t))
           ::call (if definition
                    {:definition definition :return (or (rule/held-carrier result) (:tag result))
                     :tags (mapv #(let [k (kind % opts)] (or (rule/held-carrier k) (:tag k))) args)}
                    {:dynamic (:unknown result :host-method)}))))

(defn- undecided
  "A call left without conversions. Beside a refused operand the refusal is
  the reason, and noted already."
  [{:keys [form] :as node} args reason op opts]
  (let [{t ::call :as call} (unknown-call node args reason opts)]
    (when (= reason (:dynamic t)) (note! opts reason form op (map #(kind % opts) args)))
    call))

(defn- decided
  "The call as `literal-rule` decides it."
  [node args {:keys [reason] result :kind :as decision} op opts]
  (cond reason (let [call (undecided node args reason op opts)]
                 (cond-> call
                   (:tag result) (typed (result-type node args (nodes/kind-type result opts) opts))))
        ;; Literal operands of a literal call are one literal value each.
        (:lit result) (let [t (nodes/kind-type result opts)]
                        (converted node (mapv #(nodes/as-part % t opts) args) decision opts))
        :else (converted node args decision opts)))

(defn- signature-call
  "A call with one of `signatures`, those of a host member or a function. A
  result that they declare whatever the open operands become is known at once."
  [node args signatures op opts]
  (let [call (decided node args (rule/signature-decision signatures (kinds-of args opts)) op opts)]
    (if (:open (kind call opts))
      (let [waiting (map #(let [{:keys [open] :as k} (kind % opts)] (if open (rule/unsettled nil) (dissoc k :const))) args)
            {:keys [unknown] :as declared} (:kind (rule/signature-decision signatures waiting))]
        (cond-> call (and declared (not unknown)) (typed (nodes/kind-type declared opts))))
      call)))

(defn- function-call
  "A call of `definition`, which declares its `arities`. At another count of
  operands it is not known what happens."
  [node args arities definition op opts]
  (if-let [signature (rule/arity-signature arities (count args) definition)]
    (signature-call node args [signature] op opts)
    (unknown-call node args :arity opts)))

;; ================================================================
;; Generics
;; ================================================================

(defn- comparable
  "A decision without what a compile adds to the method it names."
  [{:keys [definition] :as decision}]
  (cond-> decision definition (assoc :definition (dispatch/method-identity definition))))

(defn- generic-call [node args v opts]
  (let [kinds (kinds-of args opts)
        decide #(world/ask v [:decision kinds]
                           (fn [] (rule/generic-decision v kinds (partial rule/selected-method v)))
                           comparable)]
    (decided node args (cached opts [:generic v kinds] decide) (symbol v) opts)))

(defn- chain
  "`(f a b c)` as `(if (f a b) (f b c) false)`, each operand evaluated first
  and once. `call` gives the node of a link from its operands. The call stays
  as it is unless every link is a Boolean."
  [{:keys [form env] f :fn :as node} args call opts]
  (let [named (mapv (fn [{:keys [op] :as arg}]
                      (if (or (= :local op) (and (= :const op) (number? (:val arg))))
                        [arg]
                        (let [g (gensym "operand__")
                              t (nodes/computed (type-of arg) opts)]
                          ;; A link converts the name. The numbers it stands for are checked as in place.
                          [(typed {:op :local :form g :name g :env env :children [] ::nodes/stands-for arg} t)
                           (typed {:op :binding :form g :name g :env env :init arg :local :let :children [:init]} t)])))
                    args)
        link (fn [pair names]
               (call {:op :invoke :form (list* (first form) (map :form pair)) :env env :fn f :children [:fn :args]} names))
        links (mapv link (partition 2 1 args) (partition 2 1 (map first named)))
        names (rule/open-names (map #(kind % opts) links))
        boolean? #(= {:tag 'boolean} (kind % opts))
        constant (fn [v] (typed {:op :const :val v :form v :env env :children []} (r/-val v)))
        branch (fn [later {:keys [form] :as link}]
                 (typed {:op :if :form (list 'if form (:form later) false) :env env
                         :test link :then later :else (constant false) :children [:test :then :else]}
                        (type-of link)))
        bindings (into [] (mapcat rest) named)
        body (reduce branch (reverse links))]
    (cond (some nodes/refused? links) (unknown-call node args :refused opts)
          (seq names) (typed (unknown-call node args :links opts) (nodes/waiting names))
          (not (every? boolean? links)) (unknown-call node args :links opts)
          (empty? bindings) (assoc body :form (with-meta (:form body) (meta form)))
          :else (typed {:op :let :form (with-meta (list 'let* (into [] (mapcat (juxt :form (comp :form :init))) bindings) (:form body))
                                         (meta form))
                        :env env :bindings bindings :body body :children [:bindings :body]}
                       (type-of body)))))

(defn- call-of-generic
  "More operands than any method takes are nested binary calls, folded or
  chained as the generic declares."
  [{:keys [form] :as node} args v opts]
  (let [n (count args)
        [takes? variadic] (world/ask v [:operands n]
                                     (fn [] [(rule/takes-operands? v n) (when (> n 2) (:raster.core/variadic (meta v)))]))
        binary (fn [a b] (generic-call (assoc node :form (list (first form) (:form a) (:form b))) [a b] v opts))]
    (cond takes? (generic-call node args v opts)
          (= :fold variadic) (assoc (reduce binary args) :form form)
          (= :chain variadic) (chain node args (fn [link pair] (generic-call link pair v opts)) opts)
          :else (unknown-call node args :arity opts))))

;; ================================================================
;; Inline functions
;; ================================================================

(defn- operand-carriers
  "The carrier of each occurrence of one of `names` in a checked expression,
  as [name carrier], with nil for one that has none, as a literal value. Any
  other conversion has the name nil."
  [{:keys [op form carrier expr] ::nodes/keys [at] :as node} names opts]
  (cond (contains? names form) [[form (let [{:keys [tag]} (kind node opts)] (when (rule/carrier? tag) tag))]]
        (= ::nodes/convert op) (if (contains? names (:form expr))
                                 [[(:form expr) carrier]]
                                 (cons [nil carrier] (operand-carriers expr names opts)))
        at [[nil at]]
        :else (mapcat #(operand-carriers % names opts) (ast/children node))))

(defn- over-passed
  "A checked expression over `names`, where these stand for operands that are
  converted already."
  [{:keys [op expr] :as node} names]
  (if (and (= ::nodes/convert op) (contains? names (:form expr)))
    (assoc expr u/expr-type (u/expr-type node))
    (ast/update-children node #(over-passed % names))))

(defn- check-inline
  "The decision about a call of v with operands of `kinds`, from the check of
  its inline expansion over names of these kinds, nil where the expander
  refuses them. A conversion belongs to the call only when it is that of an
  operand and all occurrences of the operand agree. With any other one the
  call is not known."
  [v kinds {:keys [ns]} opts]
  (let [names (vec (repeatedly (count kinds) gensym))]
    (when-let [[expansion] (try (binding [*unchecked-math* false] [(apply (:inline (meta v)) names)])
                                (catch Exception _ nil))]
      (let [log (volatile! [])
            opts (assoc opts ::nodes/log log)
            function (expansion/analyzed (ana/unanalyzed (list 'fn* names expansion)
                                                         {:context :ctx/expr :locals {} :ns ns} opts) opts)
            {:keys [params body]} (carries/check-method (first (:methods function)) (mapv #(nodes/kind-type % opts) kinds) opts)
            carriers (distinct (operand-carriers body (set names) opts))
            decision (if (or (some (comp nil? first) carriers) (some next (vals (group-by first carriers))))
                       {:kind {:unknown :inline-expansion} :reasons [:inline-expansion]}
                       {:kind (kind body opts) :type (type-of body) :definition v
                        :tags (mapv (into {} carriers) names) :reasons (distinct (keep :reason @log))
                        :expansion {:params (mapv :name params) :body (over-passed body (set names))}})]
        (assoc decision :failures (filter :failure @log))))))

(def ^:private sizes
  "The functions of Clojure that count in an `int`. A size is a `long`, so that
  arithmetic with sizes does not wrap."
  '#{clojure.core/alength clojure.core/count})

(defn- inline-call
  "A call the compiler replaces by the inline expansion of its Var."
  [{:keys [form env] :as node} args v opts]
  (let [kinds (mapv #(dissoc (kind % opts) :const) args)
        {:keys [reasons failures expansion] t :type :as decision}
        (cached opts [:inline v kinds (::nodes/settling? opts)] #(check-inline v kinds env opts))]
    (if (nil? decision)
      (unknown-call node args :arity opts)
      (do (when-not (some nodes/refused? args)
            (doseq [reason reasons] (note! opts reason form (symbol v) kinds)))
          (vswap! (::nodes/log opts) into (map #(assoc % :form form)) failures)
          (let [call (cond-> (converted node args decision opts) expansion (assoc ::expansion expansion))]
            (cond (nodes/refused? call) call
                  (sizes (symbol v)) (typed (assoc call ::nodes/cast 'long) (nodes/kind-type {:tag 'long} opts))
                  t (typed call t)
                  :else call))))))

;; ================================================================
;; Vars
;; ================================================================

(defn- annotated-tags
  "The tags of the n operands that the annotation of v takes, nil where it has
  not exactly one arity for them."
  [v n node opts]
  (let [{:keys [arities]} (some-> (nodes/var-type v node opts) (nodes/kind-of opts))]
    (:tags (rule/arity-signature arities n v))))

(defn- annotated-call
  "A call of a Clojure function by its annotation, as the checker types it.
  What it returns is no literal value, and it is not known to return nothing.
  An annotation that does not take the operands tells nothing of the call."
  [{f :fn :as node} {:keys [args] :as call} v opts]
  (let [t (when-not (some nodes/refused? args) (nodes/var-type v node opts))
        ;; A Var that may hold anything is not known to be a function.
        t (when-not (= r/-any t) t)
        n (count args)
        arities (when (r/FnIntersection? t) (filter #(or (= n (count (:dom %))) (:rest %)) (:types t)))
        anything? (fn [i] (and (seq arities) (every? (fn [{:keys [dom rest]}] (= r/-any (nth dom i rest))) arities)))
        ;; An operand that may be anything is looked at when the call runs. An
        ;; unknown one is of every type, so a predicate would hold for it.
        operands (map-indexed (fn [i arg]
                                (cond-> arg
                                  (or (= r/-any (type-of arg)) (nodes/unknown? (type-of arg)))
                                  (update u/expr-type assoc :t (if (anything? i) r/-any (nodes/unknown-type :undeclared)))))
                              args)
        ;; TypedClojure takes the first arity for an unknown operand, drops an
        ;; unknown part of a union and finds no bounds for the variables of
        ;; `deref`. So an annotation tells of an unknown operand only what all
        ;; its arities do, and nothing with type variables.
        tells? (or (not-any? (comp nodes/unknown? type-of) operands)
                   (= 1 (count (distinct (map (comp :t :rng) arities)))))
        log (volatile! [])
        out (when (and t tells?)
              (nodes/delegate node (cons [f (typed (expansion/analyzed f opts) t)] (map vector (:args node) operands))
                              (assoc opts ::nodes/log log)))
        misfit? #(:type-error (ex-data (:cause %)))]
    (vswap! (::nodes/log opts) into (remove misfit?) @log)
    (if (and out (not-any? misfit? @log) (not (nodes/diverges? out)))
      (assoc (nodes/retyped out (result-type node args (nodes/held (type-of out) opts) opts)) :args args ::call (::call call))
      call)))

(defn- part-type
  "The type of the element that `nth` reads at a constant index of a vector with
  known parts, nil for any other call."
  [v args opts]
  (when (and (= #'clojure.core/nth v) (<= 2 (count args) 3))
    (let [t (type-of (first args))
          vectors (if (r/Union? t) (:types t) [t])
          {i :val} (second args)]
      (when (and (nat-int? i) (every? #(and (r/HSequential? %) (< i (count (:types %)))) vectors))
        (nodes/held (c/Un (map #(nth (:types %) i) vectors) opts) opts)))))

(defn- declaration
  "The metadata of a Var that is called and is no generic, with what it
  declares of its operands and its result as a question of the basis. The
  functions of Clojure do not change."
  [v]
  (if (= "clojure.core" (namespace (symbol v)))
    (meta v)
    (world/ask (or (dispatch/owning-generic v) v) [:declared v] #(meta v)
               (fn [{:keys [inline inline-arities arglists tag] :raster.core/keys [deftm-tags return-tag value-constructor]}]
                 ;; Hints are metadata, which `=` ignores.
                 [inline inline-arities tag (for [arglist arglists] [(meta arglist) (map (juxt identity (comp :tag meta)) arglist)])
                  deftm-tags return-tag (:class value-constructor)]))))

(defn- var-call [node args v opts]
  (let [table (dispatch/live-table v)
        {:keys [ns inline inline-arities arglists tag]
         :raster.core/keys [dispatch-table deftm-tags return-tag value-constructor]} (when-not table (declaration v))
        op (symbol v)
        n (count args)]
    (cond
      table (call-of-generic node args v opts)
      (and inline (or (nil? inline-arities) (inline-arities n))) (inline-call node args v opts)
      (and (arithmetic/chained-comparisons op) (< 1 n)) (chain node args (fn [link pair] (inline-call link pair v opts)) opts)
      value-constructor (signature-call node args (rule/constructor-signatures (:class value-constructor) n) op opts)
      ;; The root of this generic is another function by now.
      dispatch-table (unknown-call node args :undeclared opts)
      deftm-tags (function-call node args [{:tags deftm-tags :ret return-tag}] v op opts)
      (seq arglists)
      (let [arities (map #(rule/hinted-arity ns % tag) arglists)
            signature (rule/arity-signature arities n v)
            domain (when (and signature (some #(:lit (kind % opts)) args)) (annotated-tags v n node opts))]
        (if signature
          (signature-call node args [(cond-> signature domain (update :tags (partial mapv #(if (= 'Object %2) %1 %2) domain)))] op opts)
          (unknown-call node args :arity opts)))
      :else (unknown-call node args :undeclared opts))))

(defn- tells-more?
  "Whether an annotation may say more of a call than what is known: its type,
  or what a test of an operand that is no number says of it."
  [node args opts]
  (let [{:keys [unknown tag]} (kind node opts)]
    (or (= :undeclared unknown)
        (and (= 'boolean tag) (not-any? #(rule/held-carrier (kind % opts)) args)))))

(defn check-invoke [{:keys [args form env] f :fn :as node} opts]
  (let [head (first form)
        v (when-not (contains? (:locals env) head) (mex/resolve-head *ns* head))
        args* (delay (mapv #(check % opts) args))]
    (cond
      (var? v)
      (let [call (var-call (assoc node :fn (typed (expansion/analyzed f opts) (nodes/unknown-type :function))) @args* v opts)]
        (if-let [part (part-type v (:args call) opts)]
          (typed call part)
          (if (and (= :invoke (:op call)) (not (:raster.core/dispatch-table (meta v))) (tells-more? call (:args call) opts))
            (annotated-call node call v opts)
            call)))
      (keyword? head)
      (let [node (assoc node :fn (check f opts))]
        (if (<= 1 (count args) 2)
          (let [[receiver default] @args*
                field (rule/key-kind (kind receiver opts) head)
                {:keys [tag unknown] :as result} (if default (rule/defaulted-kind field (dissoc (kind default opts) :const)) field)]
            (if (= :decimal-at-integer unknown)
              (undecided node @args* unknown head opts)
              (let [call (converted node @args* {:kind result :tags (when default [nil tag]) :definition head} opts)]
                ;; The field tells the type, whatever the default becomes.
                (cond-> call
                  (and (not default) (rule/carrier? tag)) (assoc ::nodes/cast tag)
                  (and tag (:open (kind call opts))) (typed (nodes/kind-type result opts))))))
          (unknown-call node @args* :arity opts)))
      :else
      (let [f (check f opts)
            node (assoc node :fn f)]
        (if-let [arities (:arities (kind f opts))]
          (function-call node @args* arities (:form f) (if (symbol? head) head 'fn) opts)
          (let [reason (cond (contains? (:locals env) head) :local-call (symbol? head) :unresolved :else :call)
                names (rule/open-names (map #(kind % opts) (cons f @args*)))]
            (cond-> (unknown-call node @args* reason opts)
              (:open (kind f opts)) (typed (nodes/waiting names)))))))))

;; ================================================================
;; Host members
;; ================================================================

(defn static-field
  "The kind of a static field written as a symbol."
  [{c :class :keys [field env]}]
  (or (some-> (class-named {:form c :env env}) (rule/class-field (name field))) {:unknown :symbol}))

(defn- member-call
  "A call the class of its receiver selects, or the JVM when it runs, which may
  then convert a literal operand."
  [node args ^Class c member static? opts]
  (let [signatures (when c (cached opts [:member c member static? (count args)]
                                   #(rule/method-signatures c (munge member) static? (count args))))]
    (cond (and static? (#{Numbers Util} c) (arithmetic/host-methods member))
          (let [{:keys [tags kind] :as decision} (rule/arithmetic-decision member (kinds-of args opts))
                ;; The compiler has operations at carriers for which there is no member.
                exact (some #(when (and (= tags (:tags %)) (= kind (:ret %))) (:definition %)) signatures)]
            (decided node args (assoc decision :definition (or exact (symbol (.getName c) member))) (symbol member) opts))
          (or static? (seq signatures))
          (signature-call node args signatures (if static? (symbol (.getName c) member) (symbol member)) opts)
          (some #(:lit (kind % opts)) args) (undecided node args :beside-unknown (symbol member) opts)
          :else (unknown-call node args :host-call opts))))

(defn check-host
  "Field access or a method call on an instance or a class. Without operands
  a name is the method where there is one, and `-name` always the field."
  [{:keys [target op] :as node} opts]
  (let [c (class-named target)
        receiver (if c (typed (expansion/analyzed target opts) (r/-val c)) (check target opts))
        {:keys [tag arities]} (kind receiver opts)
        member (name (or (:method node) (:field node) (:m-or-f node)))
        args (mapv #(check % opts) (:args node))
        node (assoc node :target receiver)
        host (or c (some-> tag rule/tag-class))
        field? (and (empty? args)
                    (or (= :host-field op)
                        (not (and host (seq (rule/method-signatures host (munge member) (some? c) 0))))))]
    (cond (and (= "invk" member) arities) (function-call node args arities (:form target) (:form target) opts)
          field? (typed node (if c
                               (nodes/kind-type (or (rule/class-field c member) {:unknown :field}) opts)
                               (nodes/call-type (nodes/kind-type (rule/field-kind (kind receiver opts) member) opts) [receiver] opts)))
          :else (member-call node args host member (some? c) opts))))

(defn check-new [{:keys [args] target :class :as node} opts]
  (let [args (mapv #(check % opts) args)
        c (class-named target)
        node (assoc node :class (typed (expansion/analyzed target opts) (if c (r/-val c) (nodes/unknown-type :symbol))))]
    (cond c (signature-call node args (rule/constructor-signatures c (count args)) (symbol (.getName c)) opts)
          (some #(:lit (kind % opts)) args) (undecided node args :beside-unknown (:form target) opts)
          :else (unknown-call node args :host-call opts))))

(defn check-set! [{:keys [target val form] :as node} opts]
  (let [target (check target opts)
        val (check val opts)
        written (nodes/as-part val (type-of target) opts)]
    (when (and (nodes/unknown? (type-of target)) (:lit (kind val opts)))
      (note! opts :beside-unknown form 'set! [(kind target opts) (kind val opts)]))
    (typed (assoc node :target target :val written) (nodes/computed (type-of written) opts))))
