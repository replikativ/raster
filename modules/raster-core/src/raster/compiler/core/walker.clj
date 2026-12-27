(ns raster.compiler.core.walker
  "Source-to-source walker for deftm bodies.

  Walks Clojure source forms, tracking types and rewriting:
  - Auto-adds type hints to let bindings
  - Devirtualizes calls to deftm functions (polymorphic → monomorphic)
  - Expands registered typed macros with type env
  - Emits .invk calls for (Fn ...) annotated parameters

  Each form type is handled by a defmethod of the `walk-form` multimethod,
  dispatched via `classify-form`. This makes the walker:
  - Readable: each form handler is a separate, named function
  - Testable: handlers can be unit-tested with synthetic contexts
  - Extensible: new form types can be added via defmethod"
  (:require [raster.compiler.core.callee-identity :as callee-identity]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.util :as util]
            [clojure.string :as str]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.typed-macros :as macros]
            [raster.compiler.ir.form :as form]
            [raster.compiler.ir.contract :as contract]
            [raster.compiler.core.macroexpand :as mex]))

(defn warn-undecided
  "Warn like `dispatch/warn-boxed-call` of a form whose literals the typed program
  leaves as they are written."
  [{:keys [reason form op operands]}]
  (when (dispatch/warn-on-boxed-dispatch?)
    (let [{:keys [file line]} (meta form)]
      (binding [*out* *err* *print-length* 8 *print-level* 4]
        (println (str "Undecided literal in `" (pr-str (or op form)) "`"
                      (when file (str " (" file ":" line ")"))
                      " — " (name reason) ", operands " (pr-str operands)))))))

;; ================================================================
;; Type Context
;;
;; The walker tracks type information in a unified type-env:
;;   {sym → {:tag dispatch-tag          ;; e.g. 'double, 'doubles, 'DP5Cache
;;           :fn-info {:iface-name ...} ;; for (Fn [...]) typed functions
;;           :element dispatch-tag}}    ;; element type for Object[] parametric
;;
;; This replaces the previous 5 separate env maps (env, fn-env,
;; element-env, fn-ret-env, tc-env). Each symbol has one type-record
;; that carries all type information, propagated through let bindings.
;;
;; Key benefit: fn-info automatically propagates through let bindings
;; when a tag is an IFn__ type, fixing the ODE devirtualization bug.
;; ================================================================

(declare ctx-assoc-type)

(defn make-ctx
  "Create a walker type context with unified type-env.
  type-env: {symbol → {:tag dispatch-tag, :fn-info map?, :element dispatch-tag?}}
  bindings: the kinds of the bindings of a checked source (`frontend/analyze-source`)
  NOTE: type-env entries are processed through ctx-assoc-type to ensure
  fn-info auto-derivation for IFn__ tagged parameters."
  [{:keys [type-env source-ns bindings]
    :or {type-env {} source-ns *ns*}}]
  ;; Build the context by adding each type-env entry through ctx-assoc-type,
  ;; which auto-derives fn-info from IFn__ tags (fixing the ODE fn-param bug).
  (reduce-kv (fn [ctx sym record]
               (ctx-assoc-type ctx sym (:tag record)
                               (:fn-info record)
                               (:element record)))
             {:type-env  {}
              :source-ns source-ns
              :bindings bindings}
             type-env))

(defn ctx-assoc-type
  "Add/update a symbol's type record in the context.
  Automatically derives fn-info from IFn__ tags."
  ([ctx sym tag]
   (ctx-assoc-type ctx sym tag nil nil))
  ([ctx sym tag fn-info]
   (ctx-assoc-type ctx sym tag fn-info nil))
  ([ctx sym tag fn-info element]
   (let [record (cond-> {:tag tag}
                  fn-info (assoc :fn-info fn-info)
                  element (assoc :element element)
                  ;; Auto-derive fn-info from IFn__ tags
                  (and (not fn-info) (types/fn-type-tag? tag))
                  (assoc :fn-info {:iface-name tag}))]
     (update ctx :type-env assoc sym record))))

(defn- stamp-type-meta
  "Stamp type metadata onto a symbol. Always sets :raster.type/tag (compiler
  canonical). Only sets Clojure :tag for non-primitive types (arrays, classes,
  interfaces) — Clojure rejects :tag on locals with primitive initializers.
  Also sets :raster.type/fn-info for typed function interfaces, and
  :raster.type/element for the element dispatch tag of Object[]/parametric arrays
  so it travels on the AST (survives re-walks that don't re-bind a captured var).
  This is the ONLY place type metadata should be attached to symbols."
  ([sym tag] (stamp-type-meta sym tag nil))
  ([sym tag element]
   (if tag
     (let [;; Clojure :tag is safe for arrays and classes, not bare primitives
           clj-hint (inf/compute-binding-hint tag sym)]
       (cond-> (vary-meta sym assoc :raster.type/tag tag)
         clj-hint (vary-meta assoc :tag clj-hint)
         (types/fn-type-tag? tag)
         (vary-meta assoc :raster.type/fn-info {:iface-name tag})
         element (vary-meta assoc :raster.type/element element)))
     sym)))

(defn- checked-record
  "What the typed program says of the binding of a name: its :tag, and the
  :fn-info of a function. nil where it gives the name no type."
  [ctx sym]
  (let [{:keys [tag arities] :as kind} (get (:bindings ctx) (:raster.type/binding (meta sym)))
        tag (cond (rule/held-carrier kind) (rule/held-carrier kind)
                  (= 'void tag) nil
                  ;; An array of references, whose class name is its tag there.
                  (and tag (str/starts-with? (name tag) "[")) 'objects
                  :else tag)]
    (when tag
      (cond-> {:tag tag}
        (types/fn-type-tag? tag) (assoc :fn-info (cond-> {:iface-name tag}
                                                   (:ret (first arities)) (assoc :ret-tag (:ret (first arities)))))))))

(defn- unmarked
  "A form whose names have no marks of their bindings, which hold for the walk
  of the checked source."
  [form]
  (if (symbol? form)
    (vary-meta form dissoc :raster.type/binding)
    (mex/walk-preserving-meta unmarked identity form)))

(defn ctx-get-tag
  "Get the dispatch tag for a symbol.

  Reads the ctx type-env first (the per-walk cache), then falls back to a tag
  carried on the symbol itself (`:raster.type/tag` metadata stamped at the
  reference site by a prior walk), only when the symbol is absent from the environment.
  An explicitly unknown lexical binding masks stale metadata. Carrying the type on the AST means a re-walk
  over restructured code (PE/CSE/inline) keeps a binding's type even when the
  re-derived ctx type-env doesn't reach into a nested scope (e.g. an ftm closure
  capturing an outer var)."
  [ctx sym]
  (if (contains? (:type-env ctx) sym)
    (get-in (:type-env ctx) [sym :tag])
    (when (symbol? sym) (:raster.type/tag (meta sym)))))

(defn ctx-get-fn-info
  "Get fn-info for a symbol."
  [ctx sym]
  (get-in (:type-env ctx) [sym :fn-info]))

(defn ctx-get-element
  "Get the element dispatch tag for an Object[]/parametric symbol. Reads the ctx
  type-env first, then a carried `:raster.type/element` on the symbol (stamped at
  the binding site) so the element survives a re-walk that doesn't re-bind a
  captured var — mirroring ctx-get-tag."
  [ctx sym]
  (or (get-in (:type-env ctx) [sym :element])
      (when (symbol? sym) (:raster.type/element (meta sym)))))

;; ================================================================
;; Form Classification
;; ================================================================

(declare resolve-aliased-symbol retain-source-callee-identity)

(defn- primitive-array-operation?
  "A primitive receiver and resolved intrinsic callee authorize JVM array realization.
   Existing hints are evidence, not a reason to skip realization on a later walk."
  [form ctx]
  (and (seq? form)
       (symbol? (first form))
       ;; Candidate filter only: the resolved Var identity below is authority.
       (contains? #{"aget" "aset" "aclone"} (name (first form)))
       (symbol? (second form))
       (not (contains? (:type-env ctx) (first form)))
       (contains? types/primitive-array-tags (ctx-get-tag ctx (second form)))
       (let [callee (:raster.op/resolved-callee
                     (meta (retain-source-callee-identity (first form) ctx)))]
         (or (descriptor/aget-op? callee)
             (descriptor/aset-op? callee)
             (contains? #{'clojure.core/aclone 'raster.arrays/aclone} callee)))))

(defn classify-form
  "Classify a source form for walker dispatch.
  Returns a keyword identifying which defmethod should handle it."
  [form ctx]
  (cond
    ;; Binding forms — ALL let/loop spellings (form/let-heads + loop-heads):
    ;; backtick `let expands to clojure.core/let, which appears in
    ;; macroexpanded input before the walker normalizes to let*.
    (and (seq? form) (or (form/let-head? (first form))
                         (form/loop-head? (first form))))
    :let

    (and (seq? form) (#{`fn 'fn 'fn*} (first form)))
    :fn

    (and (seq? form) (contains? '#{ftm raster.core/ftm} (first form)))
    :ftm

    ;; Parallel ops — resolve namespace aliases (par/reduce → raster.par/reduce)
    ;; so user code using aliases gets the typed handlers with proper type-env.
    (and (seq? form)
         (symbol? (first form))
         (= 'raster.par/contract
            (resolve-aliased-symbol (first form) (:source-ns ctx))))
    :par-contract

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/map! resolved)))
    :par-map

    (and (seq? form)
         (symbol? (first form))
         (= 'raster.par/map-void!
            (resolve-aliased-symbol (first form) (:source-ns ctx))))
    :par-map-void

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/reduce resolved)))
    :par-reduce

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/product-reduce! resolved)))
    :par-product-reduce

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/segmented-fold-map! resolved)))
    :par-segmented-fold-map

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/scan resolved)))
    :par-scan

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/stencil! resolved)))
    :par-stencil

    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/gather resolved)))
    :par-gather

    ;; Pure par/map — first-class IR form (NOT a typed macro)
    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (= 'raster.par/map resolved)))
    :par-map-pure

    ;; Also catch the IR form directly (raster.par/pmap)
    (and (seq? form) (contains? #{'raster.par/pmap 'par/pmap} (first form)))
    :par-map-pure

    ;; Typed function parameter call (Fn annotation) — must come before typed-macro
    ;; so that local fn parameters shadow global typed macros like 'broadcast
    (and (seq? form) (symbol? (first form)) (ctx-get-fn-info ctx (first form)))
    :fn-param-call

    ;; Typed macro — resolve aliases for qualified heads (e.g., par/map → raster.par/map)
    (and (seq? form)
         (let [head (first form)
               resolved (if (and (symbol? head) (namespace head))
                          (resolve-aliased-symbol head (:source-ns ctx))
                          head)]
           (macros/typed-macro? resolved)))
    :typed-macro

    ;; deftm generic call (devirtualization target)
    ;; Skip aget/aset/aclone on JVM primitive arrays — let :array-op handle those.
    ;; Array-like types (Multivector etc.) go through deftm dispatch.
    ;; alength always goes through deftm dispatch for Long return type.
    (and (seq? form)
         ;; A lexical callable (even unknown-typed) masks only its exact
         ;; executable symbol, never an unrelated qualified global callee.
         (not (contains? (:type-env ctx) (first form)))
         (inf/generic-fn?* (:source-ns ctx) (first form))
         (not (primitive-array-operation? form ctx)))
    :deftm-call

    ;; dotimes
    (and (seq? form) (contains? '#{dotimes clojure.core/dotimes} (first form)))
    :dotimes

    ;; Array op with known type — auto-hint for JVM primitive arrays only.
    ;; Array-like types (registered via register-array-like!) use deftm dispatch.
    ;; alength excluded: goes through deftm dispatch for Long return type.
    (primitive-array-operation? form ctx)
    :array-op

    ;; var reference — (var foo) / #'foo — resolve and pass through
    (and (seq? form) (= 'var (first form)) (= 2 (count form)))
    :var-ref

    ;; If with type guard — narrow types in branches for occurrence typing
    (and (seq? form) (= 'if (first form)) (>= (count form) 3))
    :if-form

    ;; Keyword field access on typed record — (:field record) → (.field record)
    ;; Safe when the env proves the receiver is a non-nil record type with that field.
    (and (seq? form) (= 2 (count form))
         (keyword? (first form))
         (symbol? (second form))
         (let [recv-tag (ctx-get-tag ctx (second form))]
           (and recv-tag
                (symbol? recv-tag)
                ;; Check if the receiver type has this field in the registry
                ;; Registry keys are strings, not symbols
                (get-in @inf/field-type-registry
                        [recv-tag (name (first form))]))))
    :keyword-field-access

    ;; Primitive cast — (double x), (long x), etc. — walk inner, don't re-cast
    (and (seq? form) (= 2 (count form))
         (not (contains? (:type-env ctx) (first form)))
         (descriptor/cast-op? (first form)))
    :cast

    ;; try/catch/finally
    (and (seq? form) (= 'try (first form)))
    :try

    ;; quote — opaque, don't walk contents (preserves literal data)
    (and (seq? form) (= 'quote (first form)))
    :leaf

    ;; reify — walk method bodies but not interface names or method signatures
    (and (seq? form) (#{'reify 'reify*} (first form)))
    :reify

    ;; letfn — mutual recursion with all names in scope for all bodies
    (and (seq? form) (#{'letfn 'letfn*} (first form)))
    :letfn

    ;; (. target member args...) — a member is no expression
    (and (seq? form) (= '. (first form)))
    :dot

    ;; case — walk test expr and result exprs but not dispatch constants.
    ;; Match by name: `case` is a macro, so inlining/qualification can yield
    ;; `clojure.core/case`; treating that as a generic call would walk (and
    ;; type-tag) the dispatch constants, e.g. 0 → (long 0), which then breaks
    ;; clojure.core/case macroexpansion downstream.
    (and (seq? form) (symbol? (first form)) (#{"case" "case*"} (name (first form))))
    :case

    ;; new — walk constructor args but not class name
    (and (seq? form) (= 'new (first form)))
    :new

    ;; Other function call
    (seq? form)
    :call

    ;; Collections
    (vector? form) :vector
    (map? form)    :map
    (set? form)    :set

    ;; Leaf
    :else :leaf))

;; ================================================================
;; Walker Entry Point
;; ================================================================

(declare walk-form)

(defn- resolve-aliased-symbol
  "Resolve a namespace-aliased symbol to its fully qualified name.
   e.g., n/neg-inf in raster.nn → raster.numeric/neg-inf.
   Returns the qualified symbol, or the original if not resolvable.
   Preserves metadata from the original symbol."
  [sym source-ns]
  (if-not (and (symbol? sym) (namespace sym))
    sym
    (try
      (let [v (ns-resolve source-ns sym)]
        (if (instance? clojure.lang.Var v)
          (let [resolved (symbol (str (.name (.ns ^clojure.lang.Var v)))
                                 (str (.sym ^clojure.lang.Var v)))]
            (if-let [m (meta sym)]
              (with-meta resolved m)
              resolved))
          sym))
      (catch Exception _ sym))))

(defn- value-tag
  "The tag of a walked form, nil where it is not known."
  [form type-env]
  (cond (symbol? form) (or (:raster.type/tag (meta form)) (inf/type-env-tag type-env form))
        (seq? form) (:raster.type/tag (meta form))
        :else (inf/literal-tag form)))

(defn- branch-results
  "The forms that can give a walked `if`, `case` or `try` its value."
  [[head & args]]
  (case head
    if (if (= 2 (count args)) [nil] (rest args))
    case (let [clauses (rest args)]
           (cond-> (map second (partition 2 clauses)) (odd? (count clauses)) (concat [(last clauses)])))
    case* (let [[_ _ _ default arms] args] (cons default (map second (vals arms))))
    try (let [clause? #(and (seq? %) (contains? '#{catch finally} (first %)))]
          (cons (last (take-while (complement clause?) args))
                (map last (filter #(and (seq? %) (= 'catch (first %))) args))))))

(defn- derived-tag
  "The tag of a walked list that brings none: its value is no number for the
  checker, or a later pass made it. It is that of the callee or of the parts."
  [[head & args :as form] {:keys [type-env source-ns]}]
  (let [local? (contains? type-env head)
        op (when-not local? (or (:raster.op/original (meta form)) (when (qualified-symbol? head) head)))]
    (cond
      local? nil
      ;; The result follows from the operands and not from the callee, whose
      ;; declared result can be a type variable.
      (and op (descriptor/result-type-rule op))
      (let [operands (if (= '.invk head) (rest args) args)
            tags (map #(value-tag % type-env) operands)]
        (or (dispatch/signature-result-tag op tags)
            (when (and (= :element-of-first-arg (descriptor/result-type-rule op)) (symbol? (first operands)))
              (inf/type-env-element type-env (first operands)))
            (descriptor/result-tag op tags)))
      (= '.invk head) (:raster.type/ret-tag (meta (first args)))
      (descriptor/aget-op? head) (inf/infer-aget-type form type-env)
      (descriptor/cast-op? head) (descriptor/cast-result-tag head)
      (contains? types/primitive-info head) head
      (contains? '#{if case case* try} head)
      (let [values (remove #(and (seq? %) (contains? '#{recur throw} (first %))) (branch-results form))
            tags (map #(value-tag % type-env) values)]
        (when (and (seq tags) (apply = tags)) (first tags)))
      (= 'do head) (value-tag (last args) type-env)
      (or (form/let-head? head) (form/loop-head? head))
      (let [result (last args)]
        (if-let [[bound] (last (filter #(= result (first %)) (partition 2 (first args))))]
          (:raster.type/tag (meta bound))
          (value-tag result type-env)))
      (qualified-symbol? head)
      (binding [*ns* (the-ns source-ns)] (inf/infer-rewritten-tag form nil type-env)))))

(defn walk
  "Walk a source form with type context. Returns the walked form.
  Preserves metadata and auto-hints field access on typed receivers.
  Resolves namespace-aliased symbols to fully qualified names."
  [form ctx]
  (let [;; An explicitly unknown local masks type evidence from an earlier scope.
        form (inf/mask-unknown-local form (:type-env ctx))
        ;; Resolve namespace-aliased symbols to fully qualified names
        form (if (and (symbol? form) (namespace form) (not (ctx-get-tag ctx form)))
               (resolve-aliased-symbol form (:source-ns ctx))
               form)
        ;; Qualify bare var references (e.g. GRAVITY → valley.typed-core/GRAVITY)
        ;; so downstream code can always resolve them. Only qualifies non-fn vars
        ;; (constants, def values). Skips locals, special forms, macros, and fns.
        form (if (and (symbol? form) (not (namespace form))
                      (not (contains? (:type-env ctx) form))
                      (not (ctx-get-tag ctx form))
                      (not (special-symbol? form)))
               (if-let [v (try (ns-resolve (:source-ns ctx) form) (catch Exception _ nil))]
                 (if (and (var? v)
                          (not (.isMacro ^clojure.lang.Var v))
                          (let [root (try (.getRawRoot ^clojure.lang.Var v) (catch Exception _ nil))]
                            (and (some? root) (not (ifn? root)))))
                   (symbol (str (.name (.ns ^clojure.lang.Var v)))
                           (str (.sym ^clojure.lang.Var v)))
                   form)
                 form)
               form)
        ;; #61: canonicalize the CALL-POSITION head once, before classification,
        ;; so dispatch and every handler see the canonical var symbol per op
        ;; (ra/aget → raster.arrays/aget, n/+ → raster.numeric/+). The array-op
        ;; family is NOT collapsed here: typed arrays get clojure.core/* from
        ;; the :array-op handler and parametric arrays must still reach
        ;; :deftm-call for dispatch — the walk's OUTPUT spellings per array op
        ;; are exactly {clojure.core/x (typed), .invk+:raster.op/original
        ;; (parametric)}. Bare heads, macros, special forms and locals are
        ;; untouched — macros must stay unqualified for macroexpansion.
        form (if (and (seq? form) (symbol? (first form)) (namespace (first form))
                      (not (ctx-get-tag ctx (first form))))
               (let [h  (first form)
                     h' (resolve-aliased-symbol h (:source-ns ctx))]
                 (if (identical? h' h)
                   form
                   (with-meta (cons (if-let [m (meta h)] (with-meta h' m) h')
                                    (rest form))
                     (meta form))))
               form)
        result (walk-form form ctx)
        ;; Preserve metadata from original form
        result (if-let [m (meta form)]
                 (if (instance? clojure.lang.IObj result)
                   (with-meta result (merge m (meta result)))
                   result)
                 result)]
    ;; Auto-hint field access on typed receivers: (.field sym) → ^FieldType (.field ^RecvType sym)
    (let [result
          (if (and (seq? result) (= 2 (count result))
                   (not (:tag (meta result)))
                   (symbol? (first result))
                   (let [n (name (first result))]
                     (and (str/starts-with? n ".") (> (count n) 1)
                          (not (str/starts-with? n ".-"))))
                   (symbol? (second result)))
            (if-let [field-tag (inf/infer-field-type result (:type-env ctx))]
              (vary-meta result assoc :tag field-tag :raster.type/tag field-tag)
              result)
            result)]
      (if-let [tag (when (seq? result)
                     (or (:raster.type/tag (meta form)) (derived-tag result ctx)))]
        (vary-meta result assoc :raster.type/tag tag)
        result))))

(defn walk-forms
  "Walk multiple forms with the same context. Returns a vector of walked forms."
  [forms ctx]
  (mapv #(walk % ctx) forms))

;; ================================================================
;; Multimethod
;; ================================================================

(defmulti walk-form
  "Walk a source form, returning the rewritten form.
  Dispatches on (classify-form form ctx)."
  (fn [form ctx] (classify-form form ctx)))

;; ================================================================
;; Branch: let/let*/loop
;; ================================================================

(defmethod walk-form :let [form ctx]
  (let [[let-sym bindings & body] form
        [new-bindings new-ctx]
        (reduce
         (fn [[binds ctx] [[sym init] & later]]
           (let [rewritten-init (walk init ctx)
                 ;; ANF flattening: if a typed-macro expansion returns (let* [...] body),
                 ;; splice the inner bindings into the parent let and use the body as
                 ;; the init. This keeps the IR flat for fusion and bytecode compilation.
                 ;; Never splice into a loop: each binding is also a recur parameter.
                 ;; A spliced name becomes visible to the later bindings and the
                 ;; body. If they mean another binding by it, rename first.
                 rewritten-init
                 (if (and (form/let-head? let-sym)
                          (seq? rewritten-init) (= 'let* (first rewritten-init))
                          (let [names (set (take-nth 2 (second rewritten-init)))]
                            (some (disj names sym)
                                  (binding [util/*shadowing-locals* names]
                                    (util/free-syms
                                     (list* 'let* (vec (mapcat identity later)) body))))))
                   (util/alpha-convert rewritten-init)
                   rewritten-init)
                 [extra-binds rewritten-init]
                 (if (and (form/let-head? let-sym)
                          (seq? rewritten-init) (= 'let* (first rewritten-init)))
                   (let [[_ inner-bindings & inner-body] rewritten-init
                         ;; CC10 fix: splice intermediate effectful forms as bindings
                         ;; so they are not silently dropped
                         effect-binds (vec (mapcat (fn [form]
                                                     [(gensym "_effect__") form])
                                                   (butlast inner-body)))]
                     [(into (vec inner-bindings) effect-binds) (last inner-body)])
                   [nil rewritten-init])
                 ;; Process extra bindings from flattened let*
                 [binds ctx]
                 (if extra-binds
                   (reduce (fn [[binds ctx] [esym einit]]
                             (let [etag (inf/infer-binding-tag esym einit einit (:type-env ctx)
                                                               {:source-ns (:source-ns ctx)})
                                   esym (if etag (stamp-type-meta esym etag) esym)]
                               [(conj binds esym einit)
                                (ctx-assoc-type ctx esym etag)]))
                           [binds ctx]
                           (partition 2 extra-binds))
                   [binds ctx])
                 type-env (:type-env ctx)
                 checked (checked-record ctx sym)
                 sym (unmarked sym)
                 tag (or (:tag checked)
                         (:raster.type/tag (meta rewritten-init))
                         (inf/infer-binding-tag sym init rewritten-init type-env
                                                {:source-ns (:source-ns ctx)}))
                 elem-tag (inf/infer-element-tag init tag type-env)
                 hint (inf/compute-binding-hint tag sym)
                 sym (stamp-type-meta sym (or hint tag) elem-tag)
                 ;; A form has the checked number type of the name it is bound to,
                 ;; so that no later pass gives it another. The carry of a loop
                 ;; may be wider than what it starts with.
                 rewritten-init (if (and (form/let-head? let-sym) (seq? rewritten-init)
                                         (types/primitive-info (:tag checked)))
                                  (vary-meta rewritten-init assoc :raster.type/tag (:tag checked))
                                  rewritten-init)]
             [(conj binds sym rewritten-init)
              (cond-> (ctx-assoc-type ctx sym tag (:fn-info checked))
                elem-tag (update-in [:type-env sym] assoc :element elem-tag))]))
         [[] ctx]
         (take-while seq (iterate next (partition 2 bindings))))]
    (list* let-sym (vec new-bindings) (walk-forms body new-ctx))))

;; ================================================================
;; Branch: fn/fn*
;; ================================================================

(defn- with-params
  "The context in the body of a function. A parameter has the type of its hint
  and hides a name around it."
  [ctx params]
  (reduce #(ctx-assoc-type %1 %2 (inf/hint-tag %2)) ctx (filter simple-symbol? params)))

(defmethod walk-form :fn [form ctx]
  (let [[fn-sym & rest-args] form
        [fname arities] (if (symbol? (first rest-args))
                          [(first rest-args) (rest rest-args)]
                          [nil rest-args])
        arities (if (vector? (first arities))
                  (list arities)
                  arities)
        rewritten-arities
        (for [arity arities]
          (let [params (first arity)]
            (cons params (walk-forms (rest arity) (with-params (cond-> ctx fname (ctx-assoc-type fname nil)) params)))))]
    (if fname
      (list* fn-sym fname rewritten-arities)
      (list* fn-sym rewritten-arities))))

;; ================================================================
;; Branch: try/catch/finally
;; ================================================================

(defmethod walk-form :try [form ctx]
  (let [[_ & body-and-clauses] form
        catch-or-finally? (fn [f] (and (seq? f) (contains? #{'catch 'finally} (first f))))
        [body-forms clauses] (split-with (complement catch-or-finally?) body-and-clauses)]
    (list* 'try
           (concat
            (walk-forms body-forms ctx)
            (map (fn [clause]
                   (if (= 'catch (first clause))
                     (let [[_ ex-class ex-sym & catch-body] clause
                           ex-tag (symbol (.getName ^Class (ns-resolve (:source-ns ctx) ex-class)))
                           catch-ctx (ctx-assoc-type ctx ex-sym ex-tag)]
                       (list* 'catch ex-class ex-sym (walk-forms catch-body catch-ctx)))
                 ;; finally
                     (let [[_ & fin-body] clause]
                       (list* 'finally (walk-forms fin-body ctx)))))
                 clauses)))))

;; ================================================================
;; Branch: ftm (typed anonymous function)
;; ================================================================

(defmethod walk-form :ftm [form ctx]
  (let [[written param-vec & body-args] form
        ;; The passes know the macro by its bare name. It stays qualified in a
        ;; namespace where the bare name does not mean it.
        ftm-sym (if (= 'raster.core/ftm (some-> (ns-resolve (:source-ns ctx) 'ftm) symbol)) 'ftm written)
        ;; Parse optional return type: (ftm [params] :- RetType body...)
        [ret-type tail] (if (= :- (first body-args))
                          [(second body-args) (nnext body-args)]
                          [nil body-args])
        ;; Idempotency: the pipeline walks ftms more than once (walk → inline →
        ;; pe-rewalk). An already-walked ftm carries its raw body in a
        ;; `:raster.walker/source-body <vec>` marker; preserve that original raw
        ;; body and re-walk only the walked body. Re-wrapping would NEST a second
        ;; source-body and double the (64KB-method-limit-sensitive) payload.
        already-walked? (= :raster.walker/source-body (first tail))
        src-body (if already-walked? (second tail) (mapv unmarked tail))
        body     (if already-walked? (nnext tail) tail)
        ;; Parse typed params: [a :- Double, b :- Long] → extract names + types
        {:keys [params annotations]} (types/parse-typed-params param-vec)
        ;; Add params to walker context with their type annotations
        param-ctx (reduce
                   (fn [ctx [p ann]]
                     (let [tag (when ann (types/annotation->tag ann p))
                           fn-info (when ann (types/annotation->fn-info ann))]
                       (ctx-assoc-type ctx p tag fn-info)))
                   ctx
                   (map vector params annotations))
        walked-body (walk-forms body param-ctx)
        ;; Pass original source body to ftm macro via :raster.walker/source-body
        ;; keyword arg. The ftm macro stores this for AD transparency — the source
        ;; body uses raster.numeric dispatch (handles Dual) unlike walked .invk calls.
        result (if ret-type
                 (list* ftm-sym param-vec :- ret-type
                        :raster.walker/source-body src-body
                        walked-body)
                 (list* ftm-sym param-vec
                        :raster.walker/source-body src-body
                        walked-body))]
    result))

;; ================================================================
;; Branch: dotimes
;; ================================================================

(defmethod walk-form :dotimes [form ctx]
  (let [[_ [i-sym bound-expr] & body] form
        walked-bound (walk bound-expr ctx)
        idx-ctx (ctx-assoc-type ctx i-sym 'long)]
    (list* 'dotimes [i-sym walked-bound] (walk-forms body idx-ctx))))

;; ================================================================
;; Branch: parallel ops (map!, reduce, scan, stencil!)
;; ================================================================

(defmethod walk-form :par-map-void [form ctx]
  ;; The bound is outside the induction-variable scope, just as for map!.
  ;; Keep the effect-only SOAC intact; its body does not determine a return type.
  (when-not (and (= 4 (count form)) (symbol? (second form)))
    (throw (ex-info "map-void! requires a symbol index, a bound, and a body"
                    {:reason :invalid-effect-map-form :form form})))
  (let [[_ i-sym bound-expr body-expr] form
        walked-bound (walk bound-expr ctx)
        idx-ctx (ctx-assoc-type ctx i-sym 'long)]
    (with-meta (list 'raster.par/map-void! i-sym walked-bound
                     (walk body-expr idx-ctx))
      (meta form))))

(declare retain-source-callee-identity)

(defmethod walk-form :par-map [form ctx]
  ;; Handle both standard and offset variants:
  ;;   Standard: (par/map! out idx bound cast body)
  ;;   Offset:   (par/map! out idx bound :offset base cast body)
  (let [offset? (and (>= (count form) 8) (= :offset (nth form 4)))
        [_ out-sym i-sym bound-expr] form
        [base-expr cast-fn body-expr]
        (if offset?
          [(nth form 5) (nth form 6) (nth form 7)]
          [nil (nth form 4) (nth form 5)])
        out-tag (ctx-get-tag ctx out-sym)
        hinted-out (if (and out-tag (types/array-tag? out-tag))
                     (stamp-type-meta out-sym out-tag)
                     out-sym)
        walked-bound (walk bound-expr ctx)
        idx-ctx (ctx-assoc-type ctx i-sym 'long)
        walked-body (walk body-expr idx-ctx)
        cast-fn (retain-source-callee-identity cast-fn idx-ctx)
        result (if offset?
                 (list 'raster.par/map! hinted-out i-sym walked-bound
                       :offset (walk base-expr ctx) cast-fn walked-body)
                 (list 'raster.par/map! hinted-out i-sym walked-bound cast-fn walked-body))
        elem-type (cond
                    (= cast-fn 'float) :float
                    (= cast-fn 'double) :double
                    (= cast-fn 'int) :int
                    (= cast-fn 'long) :long
                    (= out-tag 'floats) :float
                    (= out-tag 'doubles) :double
                    (= out-tag 'ints) :int
                    (= out-tag 'longs) :long
                    :else nil)]
    (if out-tag
      (with-meta result (cond-> {:tag out-tag :raster.type/tag out-tag}
                          elem-type (assoc :raster.type/elem-type elem-type)))
      (if elem-type
        (with-meta result {:raster.type/elem-type elem-type})
        result))))

(defn- stamp-operand-return
  [result arguments ctx]
  (let [index (:return-type-arg (form/form-info result))
        returned (when (some? index) (nth arguments index nil))
        tag (or (inf/hint-tag returned)
                (when (symbol? returned) (ctx-get-tag ctx returned)))]
    (if tag (vary-meta result assoc :raster.type/tag tag) result)))

(defn- compiler-cast [tag expression]
  (list (symbol "clojure.core" (name tag)) expression))

(defn- retain-source-callee-identity
  "Preserve execution spelling and derive pure callee evidence before scope is lost.
   Lexical bindings and failed resolution clear any incoming assertion."
  [callee ctx]
  (callee-identity/retain-source-callee-identity
   callee (:source-ns ctx) (:type-env ctx)))

(defn- load-transform-source
  "Resolve macros and free var names before load-lambda expansion, without assigning types.
   The shared lexical substitution protects locals and quoted data from var qualification."
  [body ctx]
  (binding [*ns* (the-ns (:source-ns ctx))]
    (let [expanded (mex/macroexpand-core body)
          names (into {}
                      (keep (fn [sym]
                              (when (and (symbol? sym) (not (contains? (:type-env ctx) sym)))
                                (let [v (try (ns-resolve *ns* sym) (catch Exception _ nil))]
                                  (when (and (var? v) (not (:macro (meta v))))
                                    [sym (symbol (str (ns-name (:ns (meta v))))
                                                 (str (:name (meta v))))])))))
                      (tree-seq coll? seq expanded))]
      (util/subst-syms names expanded
                       (fn [mapping sym]
                         (if-let [resolved (get mapping sym)]
                           (with-meta resolved (meta sym)) sym))))))

(defmethod walk-form :par-contract [source ctx]
  (let [[head output free-axes contract-axes body & options] source
        opts (apply hash-map options)
        axis-context (fn [axes]
                       (reduce (fn [env [axis _]] (ctx-assoc-type env axis 'long)) ctx axes))
        body-ctx (axis-context (concat free-axes contract-axes))
        ;; Resolve names, then expand load lambdas BEFORE typing their consumers.
        ;; Substitution after typing retains stale tags when a decode widens precision.
        body (if (seq (:decode opts))
               (contract/apply-load-transforms
                (load-transform-source body body-ctx)
                (into {} (map (fn [[operand expression]]
                                [operand (load-transform-source expression
                                                                (ctx-assoc-type body-ctx 'x nil))]))
                      (:decode opts)))
               body)
        opts (dissoc opts :decode)
        scalar-tag #(when (dtype/known? %) (dtype/scalar-tag-for-dtype %))
        stages (:stages opts)
        walked-options
        (reduce-kv
         (fn [result key value]
           (assoc result key
                  (case key
                    :stages
                    (mapv (fn [index stage]
                            (let [env (axis-context (concat free-axes (take (inc index) contract-axes)))
                                  env (ctx-assoc-type env 'inner
                                                      (scalar-tag (:dtype (get stages (inc index)))))]
                              (into (empty stage)
                                    (map (fn [[k v]] [k (walk v (if (= k :lift) env ctx))])) stage)))
                          (range) stages)
                    :epilogue
                    (let [acc-tag (or (scalar-tag (:dtype (first stages)))
                                      (scalar-tag (:acc-dtype opts))
                                      (some-> (ctx-get-tag ctx output) dtype/dtype-for-array-tag scalar-tag))
                          env (ctx-assoc-type (axis-context free-axes) (:acc value) acc-tag)]
                      (into (empty value)
                            (map (fn [[k v]] [k (walk v (if (= k :expr) env ctx))])) value))
                    (walk value ctx))))
         {} opts)]
    (let [result (with-meta
                   (apply list head (walk output ctx)
                          (mapv (fn [[axis extent]] [axis (walk extent ctx)]) free-axes)
                          (mapv (fn [[axis extent]] [axis (walk extent ctx)]) contract-axes)
                          (walk body body-ctx) (mapcat identity walked-options))
                   (meta source))]
      (stamp-operand-return result (rest result) ctx))))

(defn- carry-tag
  "The tag of the carry of a fold: that of its binding, or else of the walked
  initial value."
  [carry init ctx]
  (or (:tag (checked-record ctx carry))
      (inf/hint-tag carry)
      (value-tag init (:type-env ctx))))

(defmethod walk-form :par-reduce [form ctx]
  (let [[_ acc-sym init-expr i-sym bound-expr body-expr] form
        walked-init (walk init-expr ctx)
        walked-bound (walk bound-expr ctx)
        acc-tag (carry-tag acc-sym walked-init ctx)
        _ (when-not acc-tag
            (throw (ex-info (str "par/reduce: cannot infer accumulator type from init expression `"
                                 (pr-str init-expr) "`. "
                                 "Use a typed init like (double 0) or (float 0), "
                                 "or annotate the accumulator symbol with :- Type.")
                            {:form form :init init-expr})))
        body-ctx (-> ctx
                     (ctx-assoc-type i-sym 'long)
                     (ctx-assoc-type acc-sym acc-tag))]
    (with-meta
      (list 'raster.par/reduce (stamp-type-meta (unmarked acc-sym) acc-tag)
            walked-init i-sym walked-bound (walk body-expr body-ctx))
      {:tag acc-tag :raster.type/tag acc-tag :raster.type/elem-type (dtype/dtype-for-scalar-tag acc-tag)})))

(defmethod walk-form :par-product-reduce
  [form ctx]
  (let [[_ outputs components segment-axes idx-sym bound-expr
         element-bindings element-results combine-parameters
         combine-bindings combine-results algebra] form
        dtype-tag {:float 'float :double 'double :int 'int :long 'long :byte 'byte}
        acc-env (reduce (fn [env [acc _ dtype]]
                          (if-let [tag (get dtype-tag dtype)] (ctx-assoc-type env acc tag) env))
                        ctx components)
        index-env (reduce (fn [env [segment _]] (ctx-assoc-type env segment 'long))
                          (ctx-assoc-type acc-env idx-sym 'long)
                          segment-axes)
        [element-env walked-element-bindings]
        (reduce (fn [[env bindings] [sym init]]
                  (let [walked (walk init env)
                        tag (or (inf/hint-tag sym) (inf/infer-arg-tag walked (:type-env env)))
                        env' (if tag (ctx-assoc-type env sym tag) env)]
                    [env' (conj bindings (if tag (stamp-type-meta sym tag) sym) walked)]))
                [index-env []]
                (partition 2 element-bindings))
        combine-env
        (reduce (fn [env [[left right] [_ _ dtype]]]
                  (if-let [tag (get dtype-tag dtype)]
                    (-> env (ctx-assoc-type left tag) (ctx-assoc-type right tag))
                    env))
                ctx (map vector combine-parameters components))
        [combine-result-env walked-combine-bindings]
        (reduce (fn [[env bindings] [sym init]]
                  (let [walked (walk init env)
                        tag (or (inf/hint-tag sym) (inf/infer-arg-tag walked (:type-env env)))
                        env' (if tag (ctx-assoc-type env sym tag) env)]
                    [env' (conj bindings (if tag (stamp-type-meta sym tag) sym) walked)]))
                [combine-env []]
                (partition 2 combine-bindings))
        hinted-outputs
        (mapv (fn [out]
                (if-let [tag (and (symbol? out) (ctx-get-tag ctx out))]
                  (stamp-type-meta out tag)
                  out))
              outputs)]
    (list 'raster.par/product-reduce!
          hinted-outputs
          (mapv (fn [[acc neutral dtype]] [acc (walk neutral ctx) dtype]) components)
          (mapv (fn [[segment bound]] [segment (walk bound ctx)]) segment-axes)
          idx-sym (walk bound-expr ctx)
          (vec walked-element-bindings)
          (mapv #(walk % element-env) element-results)
          combine-parameters
          (vec walked-combine-bindings)
          (mapv #(walk % combine-result-env) combine-results)
          algebra)))

(defmethod walk-form :par-segmented-fold-map
  [form ctx]
  (let [[_ outputs segment-axes idx-sym map-extent folds map-results] form
        dtype-tag {:float 'float :double 'double :int 'int :long 'long :byte 'byte}
        ;; What `:element` names: the elements of the first output.
        element-dtype (dtype/dtype-for-array-tag (ctx-get-tag ctx (first outputs)))
        index-env (reduce (fn [env [segment _]] (ctx-assoc-type env segment 'long))
                          (ctx-assoc-type ctx idx-sym 'long)
                          segment-axes)
        [fold-env walked-folds]
        (reduce (fn [[env result] [acc identity component-dtype extent step
                                   schedule-request]]
                  (let [walked-identity (walk identity env)
                        tag (or (get dtype-tag component-dtype)
                                (when (= :element component-dtype)
                                  (get dtype-tag element-dtype))
                                (inf/hint-tag acc)
                                (inf/infer-arg-tag walked-identity (:type-env env)))
                        fold-ctx (cond-> env tag (ctx-assoc-type acc tag))
                        walked-step (walk step fold-ctx)]
                    [(cond-> env tag (ctx-assoc-type acc tag))
                     (conj result
                           (cond-> [acc walked-identity component-dtype
                                    (walk extent env) walked-step]
                             schedule-request (conj schedule-request)))]))
                [index-env []] folds)
        hinted-outputs
        (mapv (fn [out]
                (if-let [tag (and (symbol? out) (ctx-get-tag ctx out))]
                  (stamp-type-meta out tag)
                  out))
              outputs)
        result (list 'raster.par/segmented-fold-map!
                     hinted-outputs
                     (mapv (fn [[segment bound]] [segment (walk bound ctx)]) segment-axes)
                     idx-sym (walk map-extent ctx) (vec walked-folds)
                     (mapv #(walk % fold-env) map-results))]
    (if element-dtype
      (with-meta result {:raster.type/elem-type element-dtype})
      result)))

(defmethod walk-form :par-scan [form ctx]
  (let [[_ out-sym acc-sym init-expr i-sym bound-expr cast-fn body-expr] form
        out-tag (ctx-get-tag ctx out-sym)
        hinted-out (if (and out-tag (types/array-tag? out-tag))
                     (stamp-type-meta out-sym out-tag)
                     out-sym)
        walked-init (walk init-expr ctx)
        walked-bound (walk bound-expr ctx)
        acc-tag (carry-tag acc-sym walked-init ctx)
        _ (when-not acc-tag
            (throw (ex-info (str "par/scan: cannot infer accumulator type from init expression `"
                                 (pr-str init-expr) "`. "
                                 "Use a typed init like (double 0) or (float 0).")
                            {:form form :init init-expr})))
        body-ctx (-> ctx
                     (ctx-assoc-type i-sym 'long)
                     (ctx-assoc-type acc-sym acc-tag))
        ;; Keep execution spelling: requalification can change resolution when
        ;; the source namespace aliases a canonical namespace name. Clear any
        ;; incoming assertion, then retain the pure defining-symbol projection
        ;; of the actual source-resolved Var (never the runtime Var itself).
        cast-fn (retain-source-callee-identity cast-fn body-ctx)]
    (let [elem-type (cond
                      (contains? '#{float clojure.core/float} cast-fn) :float
                      (contains? '#{double clojure.core/double} cast-fn) :double
                      (= acc-tag 'float) :float
                      (= acc-tag 'double) :double
                      (= acc-tag 'long) :long
                      (= acc-tag 'int) :int
                      :else (throw (ex-info (str "par/scan: cannot determine element type from cast `"
                                                 cast-fn "` or acc-tag `" acc-tag "`")
                                            {:cast-fn cast-fn :acc-tag acc-tag :form form})))
          result (list 'raster.par/scan hinted-out
                       (vary-meta (unmarked acc-sym) assoc :raster.type/tag acc-tag)
                       walked-init i-sym walked-bound cast-fn
                       (walk body-expr body-ctx))]
      (with-meta result (cond-> {:raster.type/elem-type elem-type}
                          out-tag (assoc :tag out-tag :raster.type/tag out-tag))))))

(defmethod walk-form :par-stencil [form ctx]
  (let [[_ out-sym in-arrays radius boundary cast-fn i-sym bound-expr body-expr] form
        out-tag (ctx-get-tag ctx out-sym)
        hinted-out (if (and out-tag (types/array-tag? out-tag))
                     (stamp-type-meta out-sym out-tag)
                     out-sym)
        walked-bound (walk bound-expr ctx)
        idx-ctx (ctx-assoc-type ctx i-sym 'long)]
    (let [elem-type (cond
                      (= cast-fn 'float) :float
                      (= cast-fn 'double) :double
                      (= out-tag 'floats) :float
                      (= out-tag 'doubles) :double
                      (= out-tag 'longs) :long
                      (= out-tag 'ints) :int
                      out-tag (throw (ex-info (str "par/stencil: unrecognized out-tag `" out-tag "`")
                                              {:out-tag out-tag :form form}))
                      :else nil)
          result (list 'raster.par/stencil! hinted-out in-arrays radius boundary cast-fn
                       i-sym walked-bound (walk body-expr idx-ctx))]
      (if (or out-tag elem-type)
        (with-meta result (cond-> {}
                            out-tag (assoc :tag out-tag :raster.type/tag out-tag)
                            elem-type (assoc :raster.type/elem-type elem-type)))
        result))))

;; ================================================================
;; Branch: par/gather (first-class IR — preserved for the SIMD vgather pass,
;; not macroexpanded to a scalar loop)
;; ================================================================

(defmethod walk-form :par-gather [form ctx]
  ;; (raster.par/gather out src index n [stride]) — keep symbolic; the SIMD
  ;; pass emits a hardware vgather (DoubleVector.fromArray index-map form),
  ;; else expand-par-gather! lowers it to a scalar loop.
  (let [args       (vec (rest form))
        out-sym    (first args)
        out-tag    (ctx-get-tag ctx out-sym)
        hinted-out (if (and out-tag (types/array-tag? out-tag))
                     (stamp-type-meta out-sym out-tag)
                     out-sym)
        elem-type  (case out-tag
                     floats :float doubles :double longs :long ints :int
                     nil)
        result     (list* 'raster.par/gather hinted-out
                          (mapv #(walk % ctx) (rest args)))]
    (if (or out-tag elem-type)
      (with-meta result (cond-> {}
                          out-tag (assoc :tag out-tag :raster.type/tag out-tag)
                          elem-type (assoc :raster.type/elem-type elem-type)))
      result)))

;; ================================================================
;; Branch: pure par/map (first-class IR, not typed macro)
;; ================================================================

(defmethod walk-form :par-map-pure [form ctx]
  ;; Source form: (par/map [i n] body) or (par/map [i n] :like ref body)
  ;; IR form: (raster.par/pmap idx bound cast body)
  (let [[_ head & more] form
        source? (vector? head)
        [i-sym bound-expr] (if source? head [head (first more)])
        body-expr (last more)
        idx-ctx (ctx-assoc-type ctx i-sym 'long)
        store-cast (retain-source-callee-identity (if source? (macros/map-element form) (second more)) idx-ctx)
        element (or (descriptor/cast-result-tag store-cast) (symbol (name store-cast)))
        out-tag (types/array-elem->tag element)]
    (with-meta
      (list 'raster.par/pmap i-sym (walk bound-expr ctx) store-cast (walk body-expr idx-ctx))
      {:tag out-tag :raster.type/tag out-tag :raster.type/elem-type (dtype/dtype-for-scalar-tag element)})))

;; ================================================================
;; Branch: typed macro
;; ================================================================

(defmethod walk-form :typed-macro [form ctx]
  (let [head (first form)
        resolved (if (and (symbol? head) (namespace head))
                   (resolve-aliased-symbol head (:source-ns ctx))
                   head)
        expand (macros/get-typed-macro resolved)]
    (walk (expand form (:type-env ctx)) ctx)))

;; ================================================================
;; Branch: typed function parameter call (Fn annotation)
;; ================================================================

(defmethod walk-form :fn-param-call [form ctx]
  (let [fn-sym (first form)
        fn-info (ctx-get-fn-info ctx fn-sym)
        iface-name (:iface-name fn-info)
        rewritten-args (walk-forms (vec (rest form)) ctx)]
    (let [stamped (stamp-type-meta fn-sym iface-name)
          ret-tag (:ret-tag fn-info)]
      (with-meta
        (list* '.invk
               (if ret-tag (vary-meta stamped assoc :raster.type/ret-tag ret-tag) stamped)
               rewritten-args)
        {:raster.op/original fn-sym}))))

;; ================================================================
;; Branch: deftm call (devirtualization)
;; ================================================================

(defmethod walk-form :deftm-call [form ctx]
  (let [source-ns (:source-ns ctx)
        type-env (:type-env ctx)
        fn-sym (first form)
        rewritten-args (walk-forms (vec (rest form)) ctx)
        original-args (vec (rest form))
        ;; What the operands are known to give selects the overload.
        extra-tags (mapv (fn [orig rewr]
                           (or (when (seq? orig) (:raster.type/tag (meta orig)))
                               (when (seq? rewr) (:raster.type/tag (meta rewr)))))
                         original-args rewritten-args)]
    ;; A variadic deftm called with more than two arguments and no method of
    ;; that arity becomes nested binary calls, as in the dispatch function:
    ;; a fold (+ a b c) -> (+ (+ a b) c), a chain (< a b c) -> (< a b) and
    ;; (< b c). Each pair then devirtualizes on its own. A chain needs links
    ;; that return a Boolean; when one is not known to, the call stays generic
    ;; and the dispatch function checks the value.
    (if-let [variadic (when (> (count original-args) 2)
                        (when-let [v (ns-resolve source-ns fn-sym)]
                          (let [m (meta v)
                                table (some-> (:raster.core/dispatch-table m) deref)]
                            (when (and (get table 2) (not (get table (count original-args)))
                                       (or (not= :chain (:raster.core/variadic m))
                                           (binding [*ns* source-ns]
                                             (every? (fn [[args tags]]
                                                       (= 'Boolean (:return-tag (inf/try-resolve-call
                                                                                 fn-sym args type-env tags))))
                                                     (map vector (partition 2 1 original-args)
                                                          (partition 2 1 extra-tags))))))
                              (:raster.core/variadic m)))))]
      (walk (case variadic
              :fold (reduce (fn [acc arg] (list fn-sym acc arg)) original-args)
              :chain (let [names (mapv #(if (number? %) % (gensym "link__")) original-args)
                           links (map (fn [[a b]] (list fn-sym a b)) (partition 2 1 names))]
                       (list 'clojure.core/let
                             (vec (mapcat (fn [n a] (when (symbol? n) [n a])) names original-args))
                             (reduce (fn [later link] (list 'if link later false)) (reverse links)))))
            ctx)
      ;; Standard path: try exact arity resolution
      (if-let [resolved (binding [*ns* source-ns]
                          (let [r (inf/try-resolve-call fn-sym original-args type-env extra-tags)]
                            ;; Don't devirtualize to Object-tagged methods — they are
                            ;; untyped fallbacks that box everything.
                            (when (and r (not (some #{'Object} (:tags r))))
                              r)))]
        (let [{:keys [mangled-sym typed-iface has-fn-params]} resolved
              ;; Emit .invk when we have a typed-impl AND either:
              ;; (a) no (Fn ...) params, OR
              ;; (b) all (Fn ...) args are known typed fns in the walker env.
              ;; When a (Fn ...) arg is untyped (plain defn or opaque), the
              ;; typed-impl's body would ClassCastException on .invk, so we
              ;; fall back to the mangled defn which handles both via dispatch.
              fn-args-safe?
              (if-not has-fn-params
                true
                (let [tags (:tags resolved)]
                  (every? identity
                          (map (fn [tag arg]
                                 (if (and (symbol? tag)
                                          (.contains (str tag) "IFn__"))
                           ;; (Fn ...) param — check tag OR fn-info for typed fn tag
                                   (or (when-let [arg-tag (when (symbol? arg) (ctx-get-tag ctx arg))]
                                         (.contains (str arg-tag) "IFn__"))
                                       (when (symbol? arg)
                                         (ctx-get-fn-info ctx arg)))
                                   true))
                               tags (rest form)))))
              impl-var-sym (when (and typed-iface fn-args-safe?)
                             (let [s (symbol (namespace mangled-sym)
                                             (str (name mangled-sym) "-impl"))]
                               (when (ns-resolve source-ns s) s)))
              ;; Qualify the original op for downstream passes
              qualified-op (if-let [v (ns-resolve source-ns fn-sym)]
                             (symbol (str (.name (.ns ^clojure.lang.Var v)))
                                     (str (.sym ^clojure.lang.Var v)))
                             fn-sym)]
          (cond
            ;; Best: compile-time safe — all (Fn ...) args are known typed
            impl-var-sym
            (let [stamped (stamp-type-meta impl-var-sym typed-iface)
                  ret-tag (:return-tag resolved)
                  stamped (if ret-tag
                            (vary-meta stamped assoc :raster.type/ret-tag ret-tag)
                            stamped)]
              (with-meta
                (list* '.invk stamped rewritten-args)
                {:raster.op/original qualified-op}))
            ;; Middle: has (Fn ...) params but args are opaque (e.g. from Object field).
            ;; Use typed-target-fn which does runtime instanceof check → fast .invk path
            ;; when the arg IS a typed fn (which it almost always is at runtime).
            (and has-fn-params
                 (let [s (symbol (namespace mangled-sym)
                                 (str (name mangled-sym) "-typed-fn"))]
                   (ns-resolve source-ns s)))
            (let [typed-fn-sym (symbol (namespace mangled-sym)
                                       (str (name mangled-sym) "-typed-fn"))]
              (with-meta (cons typed-fn-sym rewritten-args)
                {:raster.op/original qualified-op}))
            ;; Fallback: plain defn (no typed path available)
            :else
            (do (dispatch/warn-boxed-call fn-sym form "resolved but no typed impl available")
                (with-meta (cons mangled-sym rewritten-args)
                  {:raster.op/original qualified-op}))))
        ;; Devirtualization failed — qualify symbol
        (do (dispatch/warn-boxed-call fn-sym form
                                      (delay (str "cannot resolve dispatch for arg types "
                                                  (mapv #(or (when (symbol? %) (ctx-get-tag ctx %)) (type %))
                                                        (rest form)))))
            (let [v (ns-resolve source-ns fn-sym)
                  qsym (if v
                         (symbol (str (.name (.ns ^clojure.lang.Var v))) (str (.sym ^clojure.lang.Var v)))
                         fn-sym)]
              (cons qsym rewritten-args)))))))

;; ================================================================
;; Branch: array op auto-hinting
;; ================================================================

(defmethod walk-form :array-op [form ctx]
  (let [[f arr-sym & rest-args] form
        arr-tag (ctx-get-tag ctx arr-sym)
        hinted-arr (stamp-type-meta arr-sym arr-tag)
        core-f (symbol "clojure.core" (name f))
        [index value :as walked-args] (map #(walk % ctx) rest-args)
        ;; The method of `raster.arrays/aset` for a `float[]` converts its value.
        walked-args (if (and (= "aset" (name f)) (= 'floats arr-tag) (= 2 (count walked-args))
                             (not= 'float (value-tag value (:type-env ctx))))
                      [index (compiler-cast 'float value)]
                      walked-args)]
    (apply list core-f hinted-arr walked-args)))

;; ================================================================
;; Branch: generic function call
;; ================================================================

;; ================================================================
;; If-form with occurrence typing — narrow types in branches
;; ================================================================

(def ^:private type-predicates
  "Map of type-checking predicates to the type they narrow to."
  {'instance?          :instance  ;; special: (instance? Class x)
   'clojure.core/instance? :instance
   'some?              {:narrow-to :non-nil}
   'clojure.core/some? {:narrow-to :non-nil}
   'nil?               {:narrow-to nil :else-narrow-to :non-nil}
   'clojure.core/nil?  {:narrow-to nil :else-narrow-to :non-nil}
   'number?            {:narrow-to 'Number}
   'clojure.core/number? {:narrow-to 'Number}
   'string?            {:narrow-to 'String}
   'clojure.core/string? {:narrow-to 'String}
   'double?            {:narrow-to 'double}
   'int?               {:narrow-to 'long}})

(clojure.core/defn- extract-type-guard
  "Extract type narrowing info from an if test expression.
  Returns {:var sym :then-tag tag :else-tag tag} or nil."
  [test-form type-env]
  (when (and (seq? test-form) (>= (count test-form) 2))
    (let [pred (first test-form)]
      (cond
        ;; (instance? ClassName x)
        (and (= :instance (get type-predicates pred))
             (= 3 (count test-form))
             (symbol? (nth test-form 2)))
        (let [cls-sym (second test-form)
              var-sym (nth test-form 2)]
          (when (inf/type-env-tag type-env var-sym)
            {:var var-sym :then-tag cls-sym}))

        ;; (predicate? x) — e.g. (number? x), (string? x)
        (and (get type-predicates pred)
             (= 2 (count test-form))
             (symbol? (second test-form)))
        (let [info (get type-predicates pred)
              var-sym (second test-form)]
          (when (and (map? info) (inf/type-env-tag type-env var-sym))
            (cond-> {:var var-sym}
              (:narrow-to info) (assoc :then-tag (:narrow-to info))
              (:else-narrow-to info) (assoc :else-tag (:else-narrow-to info)))))

        :else nil))))

(defmethod walk-form :if-form [form ctx]
  (let [[_ test then else] form
        walked-test (walk test ctx)
        guard (extract-type-guard test (:type-env ctx))
        ;; Narrow type-env for then-branch
        then-ctx (if-let [tag (:then-tag guard)]
                   (ctx-assoc-type ctx (:var guard) tag)
                   ctx)
        ;; Narrow type-env for else-branch
        else-ctx (if-let [tag (:else-tag guard)]
                   (ctx-assoc-type ctx (:var guard) tag)
                   ctx)
        walked-then (walk then then-ctx)
        ;; `false` is an else branch, not a missing one.
        walked-else (when (some? else) (walk else else-ctx))]
    (if (some? walked-else)
      (list 'if walked-test walked-then walked-else)
      (list 'if walked-test walked-then))))

;; ================================================================
;; Keyword field access → direct field access on typed records
;; (:health mob) → (double (.health mob)) when mob is a known record type
;; ================================================================

(defmethod walk-form :keyword-field-access [form ctx]
  (let [kw (first form)
        recv-sym (second form)
        recv-tag (ctx-get-tag ctx recv-sym)
        field-str (name kw)
        field-type (get-in @inf/field-type-registry [recv-tag field-str])
        ;; Build (.field receiver) form
        dot-field (symbol (str "." field-str))
        access-form (list dot-field recv-sym)]
    ;; Wrap with primitive cast if field type is known
    (if (and field-type (contains? types/primitive-info field-type))
      (list field-type access-form)
      access-form)))

(defmethod walk-form :call [form ctx]
  (let [type-env (:type-env ctx)
        source-ns (:source-ns ctx)
        [f & args] form
        ;; Qualify function symbols to their fully qualified namespace for downstream inlining.
        ;; Handles both unqualified symbols and namespace-aliased symbols (e.g. rev/value+grad).
        ;; Only qualify non-macro, non-special-form vars (macros like case/cond must stay unqualified
        ;; because the walker walks their raw args and cast-wrapping would corrupt macro semantics)
        f (if (and (symbol? f) (not (contains? type-env f)))
            (if-let [v (try (ns-resolve source-ns f) (catch Exception _ nil))]
              (if (and (var? v) (not (:macro (meta v))))
                (symbol (str (.name (.ns ^clojure.lang.Var v)))
                        (str (.sym ^clojure.lang.Var v)))
                f)
              f)
            f)
        f (or f (first form))  ;; fallback if ns-resolve returned nil
        static-call? (and (symbol? f) (some? (namespace f)))
        walked-args (map #(walk % ctx) args)
        cast-args (if static-call?
                    (map (fn [orig walked]
                           (let [tag (or (when (symbol? orig) (inf/type-env-tag type-env orig))
                                         (inf/literal-tag orig))]
                             (if (and tag (contains? types/primitive-info tag)
                                      ;; Don't re-wrap already-cast args
                                      (not (and (seq? walked)
                                                (descriptor/cast-op? (first walked)))))
                               (compiler-cast tag walked)
                               walked)))
                         args walked-args)
                    walked-args)
        result (apply list (walk f ctx) cast-args)]
    ;; Propagate operand-return contracts before a following binding is consumed.
    (stamp-operand-return result walked-args ctx)))

;; ================================================================
;; Branch: primitive cast (idempotent)
;; ================================================================

(defmethod walk-form :var-ref [form ctx]
  ;; (var foo) / #'foo — resolve to fully qualified, handling namespace aliases
  (let [sym (second form)
        resolved (if-let [v (try (ns-resolve (:source-ns ctx) sym) (catch Exception _ nil))]
                   (symbol (str (.name (.ns ^clojure.lang.Var v)))
                           (str (.sym ^clojure.lang.Var v)))
                   sym)]
    (list 'var resolved)))

(defmethod walk-form :cast [form ctx]
  ;; Primitive casts like (double x) — walk the inner form but don't add
  ;; another cast layer on re-walks (inner cast check is in :call handler).
  (let [[cast-sym inner] form
        walked (walk inner ctx)]
    ;; The walked read of a record field has its cast.
    (if (and (seq? inner) (keyword? (first inner)) (seq? walked) (= (name cast-sym) (str (first walked))))
      walked
      (list (retain-source-callee-identity cast-sym ctx) walked))))

;; ================================================================
;; Branch: Clojure special forms
;; ================================================================

(defmethod walk-form :reify [form ctx]
  ;; (reify Interface1 (method1 [this x] body1) Interface2 (method2 [this y] body2) ...)
  ;; Walk method bodies but preserve interface names and method signatures.
  (let [[head & specs] form]
    (list* head
           (loop [remaining specs result []]
             (if-not (seq remaining)
               result
               (let [item (first remaining)]
                 (if (symbol? item)
                   ;; Interface name — keep as-is
                   (recur (rest remaining) (conj result item))
                   (if (and (seq? item) (symbol? (first item)) (vector? (second item)))
                     ;; Method: (name [params...] body...) — walk body only
                     (let [[mname params & body] item]
                       (recur (rest remaining)
                              (conj result (list* mname params (walk-forms body (with-params ctx params))))))
                     ;; Unknown — pass through
                     (recur (rest remaining) (conj result item))))))))))

(defmethod walk-form :letfn [form ctx]
  ;; (letfn [(f [x] (g x)) (g [x] (f x))] body...) and its expansion
  ;; (letfn* [f (fn* f ([x] (g x))) ...] body...). All names are in scope in
  ;; all functions.
  (let [[head bindings & body] form
        expanded? (= 'letfn* head)
        names (if expanded? (take-nth 2 bindings) (map first bindings))
        ctx (reduce #(ctx-assoc-type %1 %2 nil) ctx names)
        functions (map #(walk % ctx) (if expanded? (take-nth 2 (rest bindings)) (map #(cons 'fn %) bindings)))]
    (list* head
           (if expanded? (vec (interleave (map unmarked names) functions)) (mapv rest functions))
           (walk-forms body ctx))))

(defmethod walk-form :dot [form ctx]
  (let [[_ target member & args] form]
    (list* '. (walk target ctx)
           (if (seq? member) (cons (first member) (walk-forms (rest member) ctx)) member)
           (walk-forms args ctx))))

(defmethod walk-form :case [form ctx]
  ;; (case test-expr const1 result1 const2 result2 ... default?)
  ;; Walk test-expr and result exprs, but NOT dispatch constants.
  ;; (case* test-expr shift mask default {key [const result]} ...) has them in
  ;; a map.
  (let [[head test-expr & clauses] form
        walked-test (walk test-expr ctx)]
    (cond
      (= "case*" (name head))
      (let [[shift mask default arms & more] clauses]
        (list* head walked-test shift mask (walk default ctx)
               (into (empty arms) (map (fn [[k [c r]]] [k [c (walk r ctx)]])) arms)
               more))
      (even? (count clauses))
      ;; No default: pairs of [const result]
      (list* head walked-test
             (mapcat (fn [[c r]] [c (walk r ctx)])
                     (partition 2 clauses)))
      ;; Has default: pairs + trailing default
      :else
      (let [pairs (butlast clauses)
            default (last clauses)]
        (list* head walked-test
               (concat (mapcat (fn [[c r]] [c (walk r ctx)])
                               (partition 2 pairs))
                       [(walk default ctx)]))))))

(defmethod walk-form :new [form ctx]
  ;; (new ClassName arg1 arg2 ...) — walk args but not class name
  (let [[head class-name & args] form]
    (list* head class-name (map #(walk % ctx) args))))

;; ================================================================
;; Branch: collections
;; ================================================================

(defmethod walk-form :vector [form ctx]
  (mapv #(walk % ctx) form))

(defmethod walk-form :map [form ctx]
  (into {} (map (fn [[k v]] [(walk k ctx) (walk v ctx)])) form))

(defmethod walk-form :set [form ctx]
  (into #{} (map #(walk % ctx)) form))

;; ================================================================
;; Branch: leaf (symbol / literal)
;; ================================================================

(defmethod walk-form :leaf [form ctx]
  (let [tag (when (symbol? form) (ctx-get-tag ctx form))]
    (if (and tag (types/array-tag? tag))
      (stamp-type-meta form tag)
      form)))

;; ================================================================
;; walk-body — convenience entry point for walking deftm bodies
;; ================================================================

(defn walk-body
  "Walk a deftm body, tracking types and rewriting:
   - Auto-adds type hints to let bindings via typedclojure inference
   - Devirtualizes calls to other deftm functions
   - Expands registered typed macros with type env
   - Emits .invk calls for (Fn ...) annotated parameters

  type-env: {symbol → {:tag dispatch-tag, :fn-info map?, :element dispatch-tag?}}
  bindings: the kinds of the bindings of a checked source (`frontend/analyze-source`)"
  [form {:keys [type-env source-ns bindings]}]
  (let [ctx (make-ctx {:type-env (or type-env {})
                       :source-ns (or source-ns *ns*)
                       :bindings bindings})
        walked (walk form ctx)]
    ;; Close the core: after type-directed walking (typed macros already expanded
    ;; to SOAC primitives), macroexpand the remaining macro zoo
    ;; (when/and/or/cond/-> + let/loop/case/fn/user-macros) to let*/loop*/fn*/if/
    ;; do/case*, preserving SOAC primitives + dotimes + ftm + interop. This is the
    ;; SINGLE canonical point that guarantees every walked body — lazy-JIT,
    ;; compile-aot, specialize, ftm, defn*, AD — is a finite, scope-tractable IR.
    ;; *ns* bound to source-ns so user macros resolve.
    (binding [*ns* (or (when source-ns (try (the-ns source-ns) (catch Throwable _ nil)))
                       *ns*)]
      (mex/macroexpand-core walked))))
