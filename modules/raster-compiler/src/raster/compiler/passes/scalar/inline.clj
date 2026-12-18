(ns raster.compiler.passes.scalar.inline
  "Cross-function inlining of deftm calls in walked let* forms, and the
   post-AD backend expansion entry.

   Callee resolution lives in `inline.callee`, `.invk` inlining and let
   flattening in `inline.invk`, late dispatch resolution in `inline.dispatch`.
   This namespace knows nothing about automatic differentiation: an AD client
   installs itself with `register-ad-client!`, and a route binds `*ad-client*`
   to choose it per compilation. With no client every
   resolvable deftm call is inlinable and AD application forms stay unchanged.
   It does not perform buffer reuse."
  (:require [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.compiler.passes.scalar.inline.callee :as callee
             :refer [*param-env* argument-substitution check-inline-arity!
                     safe-to-inline? subst-syms subst-syms-safe try-resolve-deftm]]
            [raster.compiler.passes.scalar.inline.invk :as invk]))

(def ^:private call-head util/call-head)
(def ^:private call-args util/call-args)

;; ================================================================
;; AD client
;; ================================================================

(defonce ^{:dynamic true
           :doc "The AD client the inliner consults, or nil. Its root value is the client
                 installed by `register-ad-client!`. A route without AD binds it to nil
                 around its pipeline: AD application forms then stay ordinary calls, as when
                 AD is not loaded."}
  *ad-client*
  nil)

(defn register-ad-client!
  "Install `client` as the root value of `*ad-client*`. The AD owner calls this
   when it loads; the inliner never loads AD to ask. A later registration
   replaces the earlier one. The client is a map of three functions:

   :keep-symbolic? (fn [callee]) -> truthy when a call to the qualified `callee`
     must stay a call so the AD transform can apply its rule. Asked only by the
     pre-AD deftm-call inliner (`lower-to-ad-primitives`).

   :application? (fn [form]) -> truthy when `form`, a whole deftm body that is
     not a binding form, is an AD application that needs its own binding.

   :expansion (fn []) -> a fresh expansion session for one pass over one let*:
     {:prepare (fn [bindings body]) -> {:bindings :body}
        before the pass, e.g. lifting nested applications into bindings;
      :expand (fn [sym init type-env]) -> nil, or {:pairs [[sym expr] ...]
        :inlined? bool} when the binding is an AD application form; type-env
        maps earlier binders to their tags;
      :finish (fn [pairs body]) -> {:pairs :body :inlined? bool}
        after the pass, over the emitted pairs and body expressions.}"
  [{:keys [keep-symbolic? application? expansion] :as client}]
  (when-not (and (ifn? keep-symbolic?) (ifn? application?) (ifn? expansion))
    (throw (ex-info "An AD client answers keep-symbolic?, application? and expansion"
                    {:reason :invalid-ad-client :keys (set (keys client))})))
  (alter-var-root #'*ad-client* (constantly client))
  nil)

(defn- keep-symbolic? [callee]
  (when-let [{:keys [keep-symbolic?]} *ad-client*]
    (keep-symbolic? callee)))

(defn- ad-application? [form]
  (when-let [{:keys [application?]} *ad-client*]
    (application? form)))

(def ^:private no-expansion
  {:prepare (fn [bindings body] {:bindings bindings :body body})
   :expand (constantly nil)
   :finish (fn [pairs body] {:pairs pairs :body body :inlined? false})})

(defn- expansion-session []
  (if-let [{:keys [expansion]} *ad-client*]
    (expansion)
    no-expansion))

;; ================================================================
;; Lexical and deftm-call inlining
;; ================================================================

(defn- parse-ftm-form
  "Parse an ftm form: (ftm [a :- Type, b :- Type] :- RetType body).
   Handles both typed [a :- T, b :- T] and untyped [a b] and mixed [a :- T, b] params.
   Returns {:params [a b] :body body} or nil."
  [form]
  (when (and (seq? form) (= 'ftm (first form)))
    (let [args (rest form)
          params-vec (first args)
          ;; Extract param names, handling both typed [a :- T] and untyped [a] params
          param-syms (loop [items (seq params-vec) result []]
                       (if-not items
                         result
                         (let [item (first items)]
                           (if (and (symbol? item) (not= item :-))
                             (if (and (next items) (= :- (second items)))
                               ;; typed param: sym :- Type — skip :- and type
                               (recur (nnext (next items)) (conj result item))
                               ;; untyped param: just sym
                               (recur (next items) (conj result item)))
                             ;; skip non-symbol tokens (stray :- or types)
                             (recur (next items) result)))))
          ;; Find body: after params-vec, skip :- RetType if present
          remaining (rest args)
          remaining (if (= :- (first remaining))
                      (drop 2 remaining)  ;; skip :- RetType
                      remaining)
          body (if (= 1 (count remaining))
                 (first remaining)
                 (cons 'do remaining))]
      (when (and (seq param-syms) body)
        {:params param-syms :body body}))))

(defn inline-transparent-lexical-calls
  "Prepare AD source callees using lexical scope, not global operator spelling.
   Only unannotated, unnamed, fixed-arity, single-use local fn lambdas in
   immutable let scopes are transparent. Reuse
   call-by-value argument substitution at the original call site; no effect moves
   across a branch or iteration. Recursive/escaping/opaque callees retain lexical
   identity and cannot acquire a global operation rule."
  [source param-env]
  (let [source (util/alpha-convert source)
        occurrences (frequencies (filter symbol? (tree-seq coll? seq source)))]
    (letfn [(lambda-info [binder expression]
              (when (and (seq? expression)
                         (= :lambda (:kind (form/form-info expression))))
                (let [tail (rest expression)
                      ;; Source fn and walked fn* use unwrapped and wrapped
                      ;; single arities respectively. Binder/body authority is
                      ;; still scope-info; this vector only checks source hints.
                      params (if (vector? (first tail)) (first tail)
                                 (when (and (= 1 (count tail)) (seq? (first tail)))
                                   (ffirst tail)))]
                  (when (and (= 2 (get occurrences binder 0))
                             ;; Typed ftm and primitive fn formals have a separate
                             ;; carrier/coercion contract; beta substitution cannot
                             ;; erase that contract merely because arity matches.
                             (contains? '#{fn fn* clojure.core/fn} (first expression))
                             (nil? (:tag (meta expression)))
                             ;; No named recursion, varargs, multi-arity or destructuring.
                             (vector? params)
                             (nil? (:tag (meta params)))
                             (every? #(and (symbol? %) (not= '& %)
                                           (nil? (:tag (meta %)))) params)
                             ;; Even an unnamed fn can recur to its own arity.
                             ;; Moving that recur would retarget it to a caller loop.
                             (not-any? #(and (seq? %) (= 'recur (first %)))
                                       (tree-seq coll? seq expression)))
                    (let [scopes (:scopes (form/scope-info expression))]
                      (when (= 1 (count scopes))
                        (let [{:keys [binders body]} (first scopes)]
                          {:params binders
                           :body (if (= 1 (count body)) (first body) (cons 'do body))})))))))
            (go [expression lexical known]
              (cond
                (and (seq? expression) (= 'quote (first expression))) expression
                (seq? expression)
                (if-let [{:keys [scopes outer rebuild sequential? rec?]} (form/scope-info expression)]
                  (rebuild
                   (mapv (fn [{:keys [binders inits body] :as region}]
                           (let [base-lexical (if rec? (into lexical binders) lexical)
                                 base-known (apply dissoc known binders)
                                 [local-lexical local-known transformed]
                                 (reduce (fn [[l k xs] [binder init]]
                                           (let [il (if (or sequential? rec?) l lexical)
                                                 ik (if (or sequential? rec?) k known)
                                                 init' (go init il ik)
                                                 ;; Loop carries are mutable at recur, even
                                                 ;; when the initializer is a lambda.
                                                 info (when (form/binding-form? expression)
                                                        (lambda-info binder init'))]
                                             [(conj l binder)
                                              (cond-> (dissoc k binder) info (assoc binder info))
                                              (conj xs init')]))
                                         [base-lexical base-known []] (map vector binders inits))
                                 uninitialized (drop (count inits) binders)
                                 local-known (apply dissoc local-known uninitialized)
                                 body' (mapv #(go % (into local-lexical binders) local-known) body)
                                 ;; A successfully substituted single-use lambda no
                                 ;; longer has a value use. Remove its pure closure
                                 ;; construction before activity sees its captures.
                                 ;; Only scopes that bind a transparent lambda can
                                 ;; drop a binding, so only they pay for the scan.
                                 references (when (some #(get local-known %) binders)
                                              (reduce into #{} (map util/free-syms (concat transformed body'))))
                                 pairs (filterv (fn [[binder _]]
                                                  (not (and (get local-known binder)
                                                            (not (contains? references binder)))))
                                                (mapv vector binders transformed))]
                             (assoc region
                                    :binders (if (form/binding-form? expression) (mapv first pairs) binders)
                                    :inits (if (form/binding-form? expression) (mapv second pairs) transformed)
                                    :body body'))) scopes)
                   (mapv #(go % lexical known) outer))
                  (let [clean (vary-meta expression dissoc :raster.op/lexical-callee)
                        {:keys [implementation-op arguments]} (op/call-description clean)
                        callee (when (contains? lexical implementation-op) implementation-op)
                        info (get known callee)]
                    ;; Walk the arguments only on the substitution path. The other
                    ;; path walks every child below, and walking arguments for both
                    ;; doubles the work at each nesting level (2^depth).
                    (if (and info (= (count (:params info)) (count arguments)))
                      (let [args (mapv #(go % lexical known) arguments)
                            argument-bindings (atom [])
                            subst (argument-substitution (:params info) args nil param-env
                                                         #(swap! argument-bindings conj %) true)
                            body (util/subst-syms subst (:body info))]
                        ;; Single use + immutable lexical identities prevent code duplication
                        ;; and capture. Keep evaluated arguments even if the body ignores them.
                        (list 'let* (vec (mapcat identity @argument-bindings)) body))
                      (let [result (with-meta (apply list (map #(go % lexical known) clean)) (meta clean))]
                        (cond-> result callee (vary-meta assoc :raster.op/lexical-callee callee))))))
                (vector? expression) (mapv #(go % lexical known) expression)
                (record? expression) (reduce-kv (fn [r k v] (assoc r k (go v lexical known))) expression expression)
                (map? expression) (into (empty expression) (map (fn [[k v]] [(go k lexical known) (go v lexical known)]) expression))
                (set? expression) (into (empty expression) (map #(go % lexical known) expression))
                :else expression))]
      (go source (set (keys param-env)) {}))))

(def ^:private alloc-sym->array-tag op/alloc-sym->array-tag)

(defn- inline-one-pass
  "Single pass of deftm inlining over a let* form's bindings. The AD client's
   expansion session sees every binding before ordinary inlining."
  ([form] (inline-one-pass form subst-syms false))
  ([form subst-fn] (inline-one-pass form subst-fn false))
  ([form subst-fn skip-ad-rule-check?]
   (let [[_ bindings-vec0 & body-exprs-raw0] form
         {:keys [prepare expand finish]} (expansion-session)
         ;; The AD client may first lift nested applications into bindings.
         {bindings-vec :bindings body-exprs-raw :body}
         (prepare bindings-vec0 body-exprs-raw0)
         ;; Lift body-position calls into bindings so they get inlined too.
         ;; Without this, a tail call like (dense W2 a b2) stays opaque because
         ;; inline-one-pass only processes let* binding pairs.
         [extra-body-pairs body-exprs]
         (if (and (= 1 (count body-exprs-raw))
                  (seq? (first body-exprs-raw))
                  (let [head (first (first body-exprs-raw))]
                    (and (symbol? head) (qualified-symbol? head)
                         (not (form/binding-form? (first body-exprs-raw))))))
           (let [expression (first body-exprs-raw)
                 result-sym (with-meta
                              (gensym "body_result_")
                              (cond-> (meta expression)
                                (util/effectful? expression)
                                (assoc :raster.effect/effectful true)))]
             [[[result-sym (first body-exprs-raw)]] [result-sym]])
           [nil body-exprs-raw])
         pairs (concat (partition 2 bindings-vec) extra-body-pairs)
         result-pairs (atom [])
         any-inlined? (atom false)
         ;; Type env for dispatch resolution when inlining multi-overload calls
         type-env (atom (or *param-env* {}))
         ;; Map from sym → {:params [syms...] :body form} for ftm-valued bindings.
         ;; Enables beta reduction: (let [f (ftm [a] body)] (f x)) → body[a:=x]
         ftm-bindings (atom {})
         ;; Pre-compute symbol use counts for safe beta reduction.
         ;; Only beta-reduce ftms that are single-use OR ^:inline.
         sym-uses (let [all-forms (concat (map second pairs) body-exprs)]
                    (frequencies
                     (mapcat (fn count-syms [f]
                               (cond (symbol? f) [f]
                                     (seq? f) (mapcat count-syms f)
                                     (vector? f) (mapcat count-syms f)
                                     :else []))
                             all-forms)))]
     (doseq [[sym init] pairs]
       (if-let [expanded (expand sym init @type-env)]
         (do (swap! result-pairs into (:pairs expanded))
           (when (:inlined? expanded) (reset! any-inlined? true)))
         ;; Beta reduction: (sym args...) where sym is bound to an ftm.
         ;; Only inline if the ftm is ^:inline OR used exactly once
         ;; (prevents code blowup from multi-use beta reduction).
         (let [beta-result
               (when (and (seq? init) (symbol? (first init))
                       (contains? @ftm-bindings (first init)))
                 (let [ftm-sym (first init)
                       {:keys [params body inline?]} (get @ftm-bindings ftm-sym)
                       args (vec (rest init))
                       single-use? (<= (get sym-uses ftm-sym 0) 1)]
                   (when (and (= (count params) (count args))
                           (or inline? single-use?))
                     (let [subst (argument-substitution
                                   params args nil @type-env #(swap! result-pairs conj %))]
                       {:body (subst-syms subst body)}))))]
           (if beta-result
             (do (swap! result-pairs conj [sym (:body beta-result)])
               (reset! any-inlined? true))
             (let [head (when-not (:lexical-callee (op/call-description init))
                          (call-head init))
                   ;; Ops the AD client keeps symbolic stay calls so the AD transform can use them.
                   has-ad-rule? (when (and head (not skip-ad-rule-check?))
                                  (keep-symbolic? head))
                   arg-tags (when (and head (not has-ad-rule?) (seq? init))
                              (let [tags (mapv #(inf/infer-arg-tag % @type-env) (call-args init))]
                                (when (every? some? tags) tags)))
                   deftm-info (when (and head (not has-ad-rule?))
                                (try-resolve-deftm head arg-tags))]
               (if (and deftm-info (safe-to-inline? deftm-info))
                 (let [{:keys [params walked-body tags]} deftm-info
                       args (call-args init)
                       ;; ARITY GATE. The substitution below pairs callee params with call
                       ;; args POSITIONALLY — `(nth args i)` over the param index. A call
                       ;; whose arg count doesn't match the resolved deftm's param count
                       ;; therefore died as a bare `IndexOutOfBoundsException: null` out of
                       ;; PersistentVector, naming neither the callee nor the arities — and
                       ;; only from inside the AD-prep inliner, which made it read like a
                       ;; compiler bug rather than the wrong-arity CALL it is. (The same
                       ;; stale call against a PARAMETRIC callee fails even more obscurely:
                       ;; no overload resolves, the call is left symbolic, and reverse-AD
                       ;; reports "No AD template for <callee>".) A deftm call with the wrong
                       ;; number of args is always a bug — say so, at the call.
                       _ (check-inline-arity! head params args init)
                       ;; Handle multi-form bodies: wrap in (do ...) if more than one form
                       body-form (if (> (count walked-body) 1)
                                   (list* 'do walked-body)
                                   (first walked-body))
                       callee-params (mapv #(with-meta (if (symbol? %) % (symbol (name %))) nil)
                                       params)
                       ;; ANF argument lifting + typed bindings for callee params.
                       ;; Two cases require lifting an argument to a preceding let binding:
                       ;; 1. Record/value-class params: preserves type info for bytecode backend
                       ;; 2. Non-trivial call expressions: prevents duplication when the param
                       ;;    appears multiple times in the callee body (e.g. inside par/pmap
                       ;;    where CSE can't extract the duplicate afterward)
                       param-subst
                       (argument-substitution callee-params args tags @type-env
                         #(swap! result-pairs conj %))]
                   (if (form/binding-form? body-form)
                     (let [[_ inner-bindings & inner-body] body-form
                           inner-pairs (partition 2 inner-bindings)
                           current-subst (atom param-subst)]
                       (doseq [[inner-sym inner-init] inner-pairs]
                         (let [base-renamed (gensym (str (name inner-sym) "_"))
                               substed (subst-fn @current-subst inner-init)
                               renamed (if (and (seq? substed)
                                             (symbol? (first substed))
                                             (op/alloc-op? (first substed)))
                                         (with-meta base-renamed
                                           {:raster.buffer/hoistable true
                                            :tag (get alloc-sym->array-tag (first substed))})
                                         (if (meta inner-sym)
                                           (vary-meta base-renamed merge (meta inner-sym))
                                           base-renamed))]
                           (swap! result-pairs conj [renamed substed])
                           (swap! current-subst assoc inner-sym renamed)))
                       (let [substed-body (mapv #(subst-fn @current-subst %) inner-body)]
                         (when (> (count substed-body) 1)
                           (doseq [effect (butlast substed-body)]
                             (swap! result-pairs conj [(with-meta (gensym "effect_") {:raster.effect/effectful true}) effect])))
                         (swap! result-pairs conj [sym (last substed-body)])))
                     ;; Handle do blocks: decompose into effect bindings + result
                     (if (and (seq? body-form) (= 'do (first body-form)))
                       (let [do-exprs (rest body-form)
                             substed-exprs (mapv #(subst-fn param-subst %) do-exprs)]
                         (doseq [effect (butlast substed-exprs)]
                           (swap! result-pairs conj [(with-meta (gensym "effect_") {:raster.effect/effectful true}) effect]))
                         (swap! result-pairs conj [sym (last substed-exprs)]))
                       (swap! result-pairs conj [sym (subst-fn param-subst body-form)])))
                   (reset! any-inlined? true)
                   ;; Record the inlined function's return type so subsequent
                   ;; backward calls can infer arg-tags through the binding chain
                   (when-let [ret-tag (:return-tag deftm-info)]
                     (swap! type-env assoc sym ret-tag)))
                 (do (swap! result-pairs conj [sym init])
                   ;; Track ftm-valued bindings for beta reduction.
                   ;; ^:inline on the sym or the ftm form enables multi-use inlining.
                   (when-let [ftm-info (parse-ftm-form init)]
                     (swap! ftm-bindings assoc sym
                       (assoc ftm-info :inline?
                         (or (:inline (meta sym))
                           (:inline (meta init))))))
                   (when-let [tag (inf/infer-arg-tag init @type-env)]
                     (swap! type-env assoc sym tag))))))))
       ;; Rebuild type-env from all result-pairs (covers inlined bindings)
       (doseq [[s e] @result-pairs]
         (when-not (contains? @type-env s)
           (when-let [tag (inf/infer-arg-tag e @type-env)]
             (swap! type-env assoc s tag)))))
     ;; The AD client finishes its applications over the emitted pairs and body.
     (let [{:keys [pairs body inlined?]} (finish @result-pairs body-exprs)]
       (when inlined? (reset! any-inlined? true))
       {:form (list* 'let* (vec (mapcat identity pairs)) body)
        :inlined? @any-inlined?}))))

(defn inline-deftm-calls
  "Inline deftm function bodies at call sites in let* forms."
  ([form] (inline-deftm-calls form 3))
  ([form max-depth] (inline-deftm-calls form max-depth false))
  ([form max-depth safe?] (inline-deftm-calls form max-depth safe? false))
  ([form max-depth safe? skip-ad-rule-check?]
   (cond
     ;; A body that IS a bare AD application has no let* binding for the AD
     ;; client's binding-level expansion to fire on. Give it a binding and
     ;; inline normally.
     (and (seq? form) (not (form/binding-form? form)) (ad-application? form))
     (let [result-sym (with-meta (gensym "vg_result_") (meta form))]
       (inline-deftm-calls (list 'let* [result-sym form] result-sym)
                           max-depth safe? skip-ad-rule-check?))

     (not (form/binding-form? form))
     form

     :else
     (let [subst-fn (if safe? subst-syms-safe subst-syms)]
       (loop [current-form form
              depth max-depth]
         (if (<= depth 0)
           current-form
           (let [{:keys [form inlined?]} (inline-one-pass current-form subst-fn skip-ad-rule-check?)]
             (if inlined?
               (recur form (dec depth))
               form))))))))

(defn lower-to-ad-primitives
  "Pre-AD lowering: expand compound deftm ops into primitive ops."
  ([form] (lower-to-ad-primitives form 3))
  ([form max-depth]
   (inline-deftm-calls form max-depth false)))

(defn expand-for-backends
  "Post-AD expansion: fully inline template-backed ops for backend optimization.
   param-env seeds the type environment with function parameter types."
  ([form] (expand-for-backends form 3 nil))
  ([form max-depth] (expand-for-backends form max-depth nil))
  ([form max-depth param-env]
   (-> (inline-deftm-calls form max-depth false true)
       invk/inline-invk
       invk/flatten-nested-lets)))
