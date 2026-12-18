(ns raster.compiler.passes.scalar.inline.invk
  "Inlining of walker-devirtualized `.invk` calls, ANF lifting of nested
   sequential wrappers and let flattening for the scalar inliner."
  (:require [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.compiler.ir.par :as par]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.compiler.passes.scalar.inline.callee :as callee
             :refer [*inlining* *inline-size-limit* *param-env* *preserve-canonical-intrinsics?*
                     argument-substitution body-node-count canonical-callee check-inline-arity!
                     fusable-body? recursion-key safe-to-inline? subst-syms try-resolve-deftm]]))

(defn inline-invk
  "Inline .invk calls to deftm implementations (post-AD backend expansion).
   Recursive callees, canonical intrinsics under `*preserve-canonical-intrinsics?*`
   and callees over `*inline-size-limit*` stay calls."
  [form]
  (cond
     (and (seq? form) (= '.invk (first form)) (>= (count form) 2))
     (let [impl-sym (second form)
           rkey (recursion-key impl-sym)
           ;; recursive callee (already being inlined) → keep as a call, don't recurse
           deftm-info (when (and (not (contains? *inlining* rkey))
                                 ;; A canonical numeric call is already a first-class scalar
                                 ;; operator. The direct GPU helper expansion must not turn it
                                 ;; into an implementation body and lose its algebraic identity.
                                 (not (and *preserve-canonical-intrinsics?*
                                           (canonical-callee impl-sym))))
                        (try-resolve-deftm impl-sym))]
       (if deftm-info
         (let [{:keys [params walked-body]} deftm-info
               _ (check-inline-arity! impl-sym params (drop 2 form) form)
               body-form (first walked-body)
               safe? (safe-to-inline? deftm-info)
               ;; size policy: large straight-line callees become calls (wasm path);
               ;; fusable bodies (loop/par) always inline so fusion sees them.
               within-budget? (or (nil? *inline-size-limit*)
                                  (<= (body-node-count body-form) *inline-size-limit*)
                                  (fusable-body? body-form))]
           (if (or (not safe?) (not within-budget?))
             ;; Complex body OR over the size budget -- keep as .invk (a call),
             ;; recurse into arguments only.
             (let [args (drop 2 form)
                   new-args (map #(inline-invk %) args)]
               (util/make-invk impl-sym new-args (meta form)))
             ;; Simple body -- safe to inline
             (let [args (mapv #(inline-invk %) (drop 2 form))
                   {:keys [tags]} deftm-info
                   callee-params (mapv #(with-meta (if (symbol? %) % (symbol (name %))) nil) params)
                   ;; ANF lifting + typed bindings — same logic as inline-one-pass
                   lifted-bindings (atom [])
                   param-subst
                   (argument-substitution callee-params args tags *param-env*
                                          #(swap! lifted-bindings into %))
                   inlined (subst-syms param-subst body-form)
                   ;; mark this callee as on the inline stack while re-processing its
                   ;; body, so a recursive self-call inside stays a call (terminates)
                   result (binding [*inlining* (conj *inlining* rkey)]
                            (inline-invk inlined))]
               ;; Wrap in let* with lifted bindings if any were emitted
               (if (seq @lifted-bindings)
                 (list 'let* (vec @lifted-bindings) result)
                 result))))
         ;; Recursive, preserved or unresolved: keep call, recurse into arguments
         (let [args (drop 2 form)
               new-args (map #(inline-invk %) args)]
           (util/make-invk impl-sym new-args (meta form)))))

     ;; Binding forms -- recurse into bindings and body
     (and (seq? form) (form/binding-form? form))
     (let [[head bindings & body] form
           new-bindings (vec (mapcat (fn [[sym value]] [sym (inline-invk value)])
                                     (partition 2 bindings)))
           new-body (map #(inline-invk %) body)
           r (apply list head new-bindings new-body)]
       (if-let [m (meta form)] (with-meta r m) r))

     ;; Scope initializers and outer operands are values, but binder names and par
     ;; layout are structural. Reuse the shared decomposition without hoisting anything.
     (and (seq? form) (form/scope-form? form))
     (if-let [{:keys [scopes outer rebuild]} (form/scope-info form)]
       (let [transform #(mapv (fn [expression] (inline-invk expression)) %)]
         (rebuild (mapv #(-> % (update :inits transform) (update :body transform)) scopes)
                  (transform outer)))
       form)

     ;; do block -- recurse into all expressions
     (and (seq? form) (= 'do (first form)))
     (let [r (apply list 'do (map #(inline-invk %) (rest form)))]
       (if-let [m (meta form)] (with-meta r m) r))

     ;; Any other seq -- recurse into all elements
     (seq? form)
     (let [r (apply list (map #(inline-invk %) form))]
       (if-let [m (meta form)] (with-meta r m) r))

     (vector? form) (mapv #(inline-invk %) form)
     :else form))

(defn- anf-lift
  "Expose whole sequential let/do wrappers at their original evaluation position.
   Returns [lifted-bindings result-expr] where lifted-bindings is a vector
   of [sym expr] pairs and result-expr is the expression with lets replaced
   by their body symbols. Calls, vectors and execution scopes remain opaque:
   sibling effects, callee lookup and formal conversions cannot be reordered."
  [expr]
  (cond
    ;; Binding form in expression position → lift bindings out with renaming
    (form/binding-form? expr)
    (let [[_ inner-bindings & inner-body] expr
          inner-pairs (vec (map vec (partition 2 inner-bindings)))
          ;; Rename all symbols to avoid collisions
          rename-map (atom {})
          renamed-pairs (mapv (fn [[sym init]]
                                (if-not (symbol? sym)
                                  ;; Destructuring or non-symbol binding — keep as-is
                                  [sym (subst-syms @rename-map init)]
                                  (let [base (gensym (str (name sym) "_"))
                                        new-sym (if (meta sym)
                                                  (with-meta base (meta sym))
                                                  base)]
                                    ;; A sequential binding's initializer reads the preceding
                                    ;; environment, including an outer binding of the same name.
                                    (let [renamed-init (subst-syms @rename-map init)]
                                      (swap! rename-map assoc sym new-sym)
                                      [new-sym renamed-init]))))
                              inner-pairs)
          ;; Recursively ANF-lift each renamed binding value
          lifted-inner (mapcat (fn [[sym init]]
                                 (let [[lifted cleaned] (anf-lift init)]
                                   (concat lifted [[sym cleaned]])))
                               renamed-pairs)
          ;; CRITICAL: a binding-form with MULTIPLE body-exprs has earlier
          ;; statements that are side effects (Clojure semantics: do-style
          ;; eval, drop result of all but last). When we lift into expression
          ;; position, we must preserve those effects as lifted bindings —
          ;; previously they were silently dropped via (last inner-body),
          ;; which lost all asets/mutations from inlined deftm bodies.
          inner-body-vec (vec inner-body)
          effect-exprs (mapv #(subst-syms @rename-map %) (butlast inner-body-vec))
          effect-lifted (mapcat (fn [eff]
                                 (let [[lifted cleaned] (anf-lift eff)]
                                   (concat lifted
                                           [[(with-meta (gensym "_eff_")
                                               {:raster.effect/effectful true}) cleaned]])))
                               effect-exprs)
          ;; ANF-lift the final body expression (with renaming applied)
          body-expr (subst-syms @rename-map (last inner-body-vec))
          [body-lifted body-cleaned] (anf-lift body-expr)]
      [(vec (concat lifted-inner effect-lifted body-lifted)) body-cleaned])

    ;; A do is an ordered sequence, not a call whose operands may all be hoisted.
    (and (seq? expr) (= 'do (first expr)) (seq (rest expr)))
    (anf-lift (util/normalize-let-body expr))

    ;; leaf
    :else [[] expr]))

(defn flatten-nested-lets
  "Flatten whole sequential let/do initializers and final bodies into a top-level let*;
   calls, vectors, conditional and nested execution scopes remain opaque.
   Optional :binding-origins and :body-origin label lifted binders with their enclosing
   lexical origin; normalization must not turn an inner initializer into a body site."
  ([form] (flatten-nested-lets form {}))
  ([form {:keys [binding-origins body-origin]}]
  (if-not (form/binding-form? form)
    form
    (let [[_ bindings-vec & body-exprs] form
          pairs (partition 2 bindings-vec)
          retain-origin (fn [pairs origin]
                          (if (nil? origin) pairs
                              (map (fn [[sym init]]
                                     [(vary-meta sym assoc :raster.compiler/lexical-origin origin) init])
                                   pairs)))
          ;; ANF-lift each binding value
          new-pairs (vec (mapcat (fn [[sym init]]
                                   (let [[lifted cleaned] (anf-lift init)]
                                     (retain-origin (concat lifted [[sym cleaned]])
                                                    (get binding-origins sym))))
                                 pairs))
          ;; ANF-lift body expressions (only lift from the last one)
          [body-lifted final-body-expr]
          (if (= 1 (count body-exprs))
            (let [[lifted cleaned] (anf-lift (first body-exprs))]
              [(retain-origin lifted body-origin) [cleaned]])
            [[] body-exprs])
          all-pairs (vec (concat new-pairs body-lifted))
          ;; Inlining an effectful call can expose its typed result reference (e.g. an
          ;; array returned after stores). Carry that existing evidence onto the ANF
          ;; binder; do not reconstruct a function/type registry or infer from syntax.
          new-bindings (with-meta (vec (mapcat (fn [[sym init]]
                                     [(if (and (symbol? sym)
                                               (nil? (:raster.type/tag (meta sym))))
                                        (if-let [tag (:raster.type/tag (meta init))]
                                          (vary-meta sym assoc :raster.type/tag tag)
                                          sym)
                                        sym)
                                      init]) all-pairs)) (meta bindings-vec))]
      ;; Clojure equality ignores metadata: returning `form` on structural equality
      ;; would discard a type-only repair. Retain the enclosing metadata as well.
      (with-meta (list* (if (= new-bindings (vec bindings-vec)) (first form) 'let*)
                        new-bindings final-body-expr)
        (meta form))))))

(defn- expose-parallel-unary-spine
  [expression visible-locals]
  (loop [operand expression wrappers []]
    (let [{:keys [semantic-op arguments implementation-op dispatch? lexical-callee]}
          (op/call-description operand)]
      (cond
        (and (seq wrappers) (par/par-form? operand))
        (let [result (with-meta (gensym "parallel_operand_")
                       (select-keys (meta operand) [:raster.type/tag]))
              rebuilt (reduce (fn [value wrapper]
                                (util/remake-from wrapper (concat (butlast wrapper) [value])))
                              result (rseq wrappers))]
          (util/remake expression 'let* [result operand] rebuilt))

        (and (= 1 (count arguments))
             (op/scalar-op? semantic-op)
             (not lexical-callee)
             (symbol? implementation-op)
             (not (contains? visible-locals implementation-op))
             (not (contains? visible-locals semantic-op))
             (or (not dispatch?) (namespace implementation-op))
             (= :pure (effects/analyze-effect
                       (util/remake-from operand
                                         (concat (butlast operand) ['raster_scalar_operand__])))))
        (recur (first arguments) (conj wrappers operand))

        :else expression))))

(defn expose-parallel-unary-spines
  "Expose a parallel operand beneath a closed pure unary scalar chain exactly once.
   Only whole binding initializers are visited. Calls retain their executable spelling and
   metadata; lexical receivers, sibling operands, vectors and execution scopes stay opaque.
   This is ordered ANF exposure, not algebraic reassociation or a parallel scheduling rule."
  [expression external-locals]
  (if-not (form/binding-form? expression)
    expression
    (let [[head bindings & body] expression
          {:keys [pairs]}
          (reduce (fn [{:keys [locals] :as state} [id initializer]]
                    (-> state
                        (update :pairs conj [id (expose-parallel-unary-spine initializer locals)])
                        (update :locals conj id)))
                  {:locals (into (set util/*shadowing-locals*) external-locals) :pairs []}
                  (partition 2 bindings))]
      (util/remake-from expression
                        (concat [head (with-meta (vec (mapcat identity pairs)) (meta bindings))]
                                body)))))
