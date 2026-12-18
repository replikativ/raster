(ns raster.ad.inline
  "The AD client of the scalar inliner.

   Installs itself with
   `raster.compiler.passes.scalar.inline/register-ad-client!` and answers which
   callees stay symbolic because they carry an explicit gradient rule, which
   forms are AD applications, and how they expand: `value+grad`/`grad`
   applications through the prepared reverse-gradient program, and the
   `D`/`partial-d` operators."
  (:require [raster.ad.templates :as rt]
            [raster.compiler.backend.jvm.source-owner :as source-owner]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.numeric-constant :as constant]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.inline.callee :as callee]
            [raster.core :as rcore]
            [raster.compiler.core.dispatch :as dispatch]))

(defn- known-vg-element [elements target index-expression]
  (let [index (:value (constant/value index-expression))
        values (get elements target)]
    (when (and (symbol? target) values (integer? index) (<= 0 index) (< index (count values)))
      (nth values index))))

(def ^:dynamic *owned-jvm-calls?*
  "Explicit JVM target admission for private owned AD calls. Portable source
   consumers and native/GPU entries must not extract their bytecode programs."
  false)

;; ================================================================
;; value+grad / grad inlining
;; ================================================================

(defn- ad-constructor-options
  [options]
  (when-not (and (even? (count options))
                 (every? #{:wrt :mode :compile?} (take-nth 2 options)))
    (throw (ex-info "compiled AD requires static :wrt/:mode keyword options"
                    {:reason :ad-inline-options :options options})))
  (let [options-map (apply hash-map options)
        wrt (:wrt options-map)]
    (when-not (and (= :reverse (get options-map :mode :reverse))
                   (or (nil? wrt) (and (vector? wrt) (every? integer? wrt))))
      (throw (ex-info "compiled AD requires reverse mode and literal :wrt indices"
                      {:reason :ad-inline-options :options options})))
    options))

(defn- value+grad-call?
  "Detect ((value+grad <var>) args...) or ((grad <var>) args...) call pattern.
   Returns {:var-sym, :args, :mode (:value+grad or :grad)} or nil."
  [init]
  (when (and (seq? init) (seq? (first init)) (>= (count init) 2))
    (let [callee (first init)
          args (vec (rest init))]
      (when (and (<= 2 (count callee))
                 (seq? (second callee)))
        (let [op (first callee)
              var-form (second callee)]
          (when (and (or (= op 'raster.ad.reverse/value+grad)
                         (= op 'raster.ad.reverse/grad))
                     (seq? var-form)
                     (= 'var (first var-form)))
            (let [var-sym (second var-form)]
              {:var-sym var-sym
               :args args
               :options (ad-constructor-options (vec (drop 2 callee)))
               :mode (if (= op 'raster.ad.reverse/value+grad)
                       :value+grad :grad)})))))))

(defn- hoist-nested-vg
  "F1 fix — make the value+grad/grad AD transform fire wherever the call appears.

   The binding-level AD machinery (value+grad-call? → inline-value+grad-call +
   vg-elements + resolve-vg-nth) only recognizes a value+grad APPLICATION when it
   is the WHOLE init of a let* binding. A call nested inside another form — e.g.
   `(nth ((value+grad #'f) x tgt) 1)` — is never AD-transformed: it survives the
   whole pipeline as a raw application. On the GPU-resident path it then gets
   misread as data (`[(value+grad (var f)) x tgt]`), and `(nth … 1)` returns the
   FIRST INPUT instead of the gradient — a silent wrong answer.

   This pre-pass lifts every value+grad/grad application that is a proper SUB-form
   (not the entire init) into its own fresh binding placed immediately before the
   binding (or, for the body, appended after all bindings) that referenced it. The
   ordinary binding loop then AD-transforms the lifted binding and resolve-vg-nth
   folds the outer `(nth vg N)` to the gradient element.

   Takes the raw bindings vector and body exprs; returns
   {:bindings <flat vec> :body <seq of body exprs> :changed? bool}."
  [bindings-vec body-exprs]
  (let [changed? (atom false)
        hoist-barrier? (fn [expression]
                         (and (seq? expression)
                              (or (contains? '#{quote clojure.core/quote} (first expression))
                                  (form/introduces-scope? expression)
                                  (form/binding-form? expression))))
        rebuild util/remake-if-changed
        lift-in (fn lift-in [expr]
                  ;; walk expr; lift nested vg apps. `expr` is NEVER the top-level
                  ;; init here (caller passes children), so any vg-app found is nested.
                  (let [lifted (atom [])
                        walk (fn walk [f]
                               (cond
                                 (value+grad-call? f)
                                 (let [g (gensym "vg_")]
                                   (swap! lifted conj [g f])
                                   (reset! changed? true)
                                   g)
                                 ;; Quoted forms are data, not AD applications.
                                 ;; Do NOT cross a scope boundary (inner let*/loop*/
                                 ;; fn*/par body): lifting a vg app that closes over an
                                 ;; inner-bound var to the outer level would break scope.
                                 ;; Leave it — the fail-loud backstop catches anything the
                                 ;; hoist can't safely reach.
                                 (hoist-barrier? f) f
                                 (seq? f)
                                 (rebuild f (mapv walk f))
                                 (vector? f)
                                 (rebuild f (mapv walk f))
                                 :else f))
                        new-expr (walk expr)]
                    [@lifted new-expr]))
        ;; process one init: if the init itself IS a vg app, leave it (binding loop
        ;; handles it); otherwise recurse into its children lifting nested apps.
        process-init (fn [init]
                       (if (or (value+grad-call? init)
                               (hoist-barrier? init))
                         [[] init]
                         (if (seq? init)
                           (let [[lifted children] (reduce (fn [[ls acc] child]
                                                             (let [[l c] (lift-in child)]
                                                               [(into ls l) (conj acc c)]))
                                                           [[] []] init)
                                 r (rebuild init children)]
                             [lifted r])
                           (lift-in init))))
        new-bindings (reduce (fn [acc [sym init]]
                               (let [[lifted new-init] (process-init init)]
                                 (-> acc (into lifted) (conj [sym new-init]))))
                             [] (partition 2 bindings-vec))
        ;; body exprs: lift nested vg apps into trailing bindings.
        body-lifted (atom [])
        new-body (mapv (fn [expr]
                         (let [[lifted new-expr] (process-init expr)]
                           (swap! body-lifted into lifted)
                           new-expr))
                       body-exprs)]
    {:bindings (vec (mapcat identity (into (vec new-bindings) @body-lifted)))
     :body new-body
     :changed? @changed?}))

(defn- unwrap-D
  "Unwrap nested D applications: (D (D (var f))) → {:var-form (var f) :order 2}.
   Handles raster.sym.fn-algebra/D and raster.core/D."
  [form]
  (if (and (seq? form) (= 'var (first form)))
    {:var-form form :order 0}
    (when (and (seq? form) (= 2 (count form))
               (contains? #{'raster.sym.fn-algebra/D 'raster.core/D} (first form)))
      (when-let [{:keys [var-form order]} (unwrap-D (second form))]
        {:var-form var-form :order (inc order)}))))

(defn- ensure-derivative-deftm!
  "For higher-order D^k, dynamically create intermediate deftm vars.
   D²f needs a deftm for f', D³f needs deftms for f' and f'', etc.
   Returns the var for the (k-1)th derivative deftm."
  [base-var-sym ^long order]
  (loop [k 1
         current-var-sym base-var-sym]
    (if (>= k order)
      current-var-sym
      ;; Create a deftm for the k-th derivative
      (let [v (resolve current-var-sym)
            m (meta v)
            ;; Get param info from the base or intermediate var
            params (or (:raster.core/deftm-params m)
                       (let [dt (:raster.core/dispatch-table m)]
                         (when dt
                           (let [entry (first (mapcat val @dt))
                                 mn (symbol (str (types/mangle (:name m) (:tags entry))))
                                 mv (ns-resolve (:ns m) mn)]
                             (:raster.core/deftm-params (meta mv))))))
            tags (or (:raster.core/deftm-tags m)
                     (let [dt (:raster.core/dispatch-table m)]
                       (when dt (:tags (first (mapcat val @dt))))))
            src-ns (or (:ns m) *ns*)
            ;; Build the derivative deftm name
            deriv-name (symbol (str (name current-var-sym) "__D" k))
            deriv-sym (symbol (str src-ns) (str deriv-name))
            ;; Build annotated params with :- type annotations.
            ;; Convert walker tags (double, doubles) to TC types (Double, (Array double))
            tag->tc {'double 'Double 'float 'Float 'long 'Long 'int 'Int
                     'doubles '(Array double) 'floats '(Array float)
                     'longs '(Array long) 'ints '(Array int)}
            _ (when-not tags
                (throw (ex-info (str "ensure-derivative-deftm!: cannot synthesize derivative for `"
                                     current-var-sym "` — no parameter type tags. "
                                     "All deftm functions must have :- Type annotations.")
                                {:var current-var-sym :order k})))
            annotated-params (vec (mapcat (fn [p t] [p :- (or (get tag->tc t)
                                                              (throw (ex-info (str "Unknown tag `" t "` for param `" p "`")
                                                                              {:param p :tag t})))])
                                          params tags))
            ;; Body: (let [vg ((value+grad (var current)) args...)] (nth vg 1))
            ;; Must use let binding so inline-one-pass detects the value+grad call
            vg-sym (gensym "vg_")
            body (list 'let
                       [vg-sym (apply list
                                      (list 'raster.ad.reverse/value+grad
                                            (list 'var current-var-sym))
                                      params)]
                       (list 'nth vg-sym 1))]
        (binding [*ns* src-ns]
          (eval (list #'rcore/deftm
                      deriv-sym annotated-params :- 'Double body)))
        (recur (inc k) deriv-sym)))))

(defn- fn-valued?
  "True if form is a D, partial-d, or var expression (produces a function value)."
  [form]
  (and (seq? form)
       (or (unwrap-D form)                        ;; (D ...) or (D (D ...))
           (and (= 'var (first form)))             ;; (var f)
           (and (seq? (first form))                ;; ((partial-d i) (var f))
                (let [op (first (first form))]
                  (contains? #{'raster.sym.fn-algebra/partial-d
                               'raster.core/partial-d} op))))))

(defn- distribute-fn-application
  "Distribute function application over function algebra.
   ((op f g) x y) → (op (f x y) (g x y)) when op is a pointwise function op
   and at least one argument is function-valued (D, var, partial-d).
   Scalar arguments (numbers, bare symbols) are passed through unchanged.
   Returns rewritten form or nil."
  [init]
  (when (and (seq? init) (seq? (first init)) (>= (count init) 2))
    (let [callee (first init)
          app-args (rest init)]
      (when (and (seq? callee) (>= (count callee) 2)
                 (symbol? (first callee))
                 (namespace (first callee))
                 (op/arithmetic-op? (first callee)))
        (let [op (first callee)
              fn-args (rest callee)]
          ;; Only distribute if at least one arg is function-valued
          (when (some fn-valued? fn-args)
            (apply list op
                   (map (fn [fa]
                          (if (fn-valued? fa)
                            (apply list fa app-args)
                            fa))
                        fn-args))))))))

(defn- D-call?
  "Detect D operator call patterns in walked bodies and rewrite to value+grad.

   Patterns detected:
     ((D (var f)) args...)                    → value+grad call + nth 1
     ((D (D (var f))) args...)               → creates intermediate deftm, then value+grad
     (((partial-d i) (var f)) args...)        → value+grad call + nth (inc i)
     ((op (D f) (D g)) args...)               → distributes application: (op ((D f) args) ((D g) args))

   Returns {:vg-call form, :nth-idx index} for decomposition into two bindings,
   or a rewritten form (for distribution), or nil."
  [init]
  (when (and (seq? init) (seq? (first init)) (>= (count init) 2))
    (let [callee (first init)
          args (rest init)]
      (or
       ;; ((op f g) x) — distribute application over function algebra
       ;; Returns a plain rewritten form (not {:vg-call ...})
       (when-let [distributed (distribute-fn-application init)]
         {:distributed distributed})

       ;; ((D ...) args...) — single or nested D
       (when-let [{:keys [var-form order]} (unwrap-D callee)]
         (when (pos? order)
           (let [var-sym (second var-form)
                 ;; For order>1, create intermediate deftms and use the last one
                 target-sym (if (= order 1)
                              var-sym
                              (ensure-derivative-deftm! var-sym order))]
             {:vg-call (apply list (list 'raster.ad.reverse/value+grad
                                         (list 'var target-sym)) args)
              :nth-idx 1})))

       ;; (((partial-d i) (var f)) args...) — partial derivative
       (when (and (seq? callee) (= 2 (count callee))
                  (seq? (first callee)) (= 2 (count (first callee))))
         (let [pd-form (first callee)
               pd-op (first pd-form)
               pd-arg (second pd-form)
               target (second callee)]
           (when (and (contains? #{'raster.sym.fn-algebra/partial-d 'raster.core/partial-d} pd-op)
                      (seq? target) (= 'var (first target)))
             (let [i (if (and (seq? pd-arg) (= 'long (first pd-arg)))
                       (second pd-arg)
                       pd-arg)]
               {:vg-call (apply list (list 'raster.ad.reverse/value+grad target) args)
                :nth-idx (list 'clojure.core/inc i)}))))))))

(defn- rewrite-D-calls-in-form
  "Walk a form and rewrite D-call subexpressions to value+grad.
   Returns {:form rewritten-form :bindings [[sym expr]...]} with any
   lifted vg bindings that need to be prepended."
  [form]
  (cond
    (not (seq? form))
    {:form form :bindings []}

    :else
    ;; Check if this form is a D-call at the top level
    (if-let [d-result (D-call? form)]
      (if-let [distributed (:distributed d-result)]
        ;; Distributed: recurse into the distributed form
        (rewrite-D-calls-in-form distributed)
        ;; D/partial-d: create vg binding + nth
        (let [{:keys [vg-call nth-idx]} d-result
              vg-sym (gensym "vg_D_")]
          {:form (list 'clojure.core/nth vg-sym nth-idx)
           :bindings [[vg-sym vg-call]]}))
      ;; Not a D-call — recurse into subforms
      (let [results (map rewrite-D-calls-in-form form)
            all-bindings (vec (mapcat :bindings results))
            new-children (map :form results)
            changed? (or (seq all-bindings) (not= (map :form results) (seq form)))]
        (if changed?
          {:form (let [r (apply list new-children)]
                   (if-let [m (meta form)] (with-meta r m) r))
           :bindings all-bindings}
          {:form form :bindings []})))))

(defn- resolve-deftm-for-ad
  "Resolve a var symbol to its walked body and params for AD transform.
   Handles dispatch table resolution for generic deftm functions.
   When arg-tags are provided, selects the matching overload.
   Returns {:walked-body, :params, :var} or nil."
  ([var-sym] (resolve-deftm-for-ad var-sym nil))
  ([var-sym arg-tags]
   (let [v (or (try (resolve var-sym) (catch Exception _ nil))
               ;; For unqualified symbols from inlined code, try all loaded namespaces
               (when-not (namespace var-sym)
                 (some (fn [ns-obj]
                         (try
                           (let [v (ns-resolve ns-obj var-sym)]
                             (when (and v (var? v)
                                        (or (:raster.core/deftm (meta v))
                                            (:raster.core/deftm (try (meta @v) (catch Exception _ nil)))
                                            (:raster.core/dispatch-table (meta v))))
                               v))
                           (catch Exception _ nil)))
                       (all-ns))))]
     (when v
       (let [;; Try direct metadata, deref'd value metadata, then dispatch table
             val-meta (when (var? v) (try (meta @v) (catch Exception _ nil)))
             _ (source-owner/assert-portable-source! (meta v))
             _ (source-owner/assert-portable-source! val-meta)
             resolved (cond
                        (:raster.core/deftm (meta v)) v
                        (:raster.core/deftm val-meta) @v
                        :else (when-let [dt (:raster.core/dispatch-table (meta v))]
                                (let [all-methods (mapcat val @dt)
                                      has-parametric? (contains? @dispatch/parametric-registry
                                                                 (symbol (namespace var-sym) (name var-sym)))
                                ;; Type-safe overload selection + parametric specialization
                                      method (or (when (seq arg-tags)
                                                   (or (first (filter #(= (vec arg-tags) (vec (:tags %))) all-methods))
                                                       (when (inf/try-parametric-specialize!
                                                              (symbol (namespace var-sym) (name var-sym)) arg-tags)
                                                         (let [new-methods (mapcat val @dt)]
                                                           (first (filter #(= (vec arg-tags) (vec (:tags %)))
                                                                          new-methods))))))
                                           ;; Non-parametric single method: safe (no other overloads possible)
                                                 (when (and (= 1 (count all-methods)) (not has-parametric?))
                                                   (first all-methods)))
                                      ns-obj (:ns (meta v))
                                      mangled (when method
                                                (symbol (str (types/mangle (:name (meta v))
                                                                           (:tags method)))))]
                                  (when mangled
                                    (try (ns-resolve ns-obj mangled) (catch Exception _ nil))))))]
         (when resolved
           (let [m (meta resolved)
                 _ (source-owner/assert-portable-source! m)
                 walked-body (rcore/ensure-walked-body! resolved)
                 params (:raster.core/deftm-params m)
                 tags   (:raster.core/deftm-tags m)]
             (when (and walked-body params)
               {:walked-body walked-body :params params :tags tags
                :var resolved}))))))))

(defn inline-value+grad-call
  "Inline a ((value+grad #'f) args...) call into flat let* bindings.

   Consumes the same prepared typed reverse-gradient program as runtime AD construction.
   Qualification, alpha-renaming and argument substitution retain its loss/gradient metadata.

   Returns {:bindings [[sym1 expr1] [sym2 expr2] ...]
            :result-sym   — symbol bound to the [loss, d_p1, d_p2, ...] vector
            :loss-sym     — symbol bound to the loss
            :grad-syms    — [d_p1, d_p2, ...] gradient symbols}
   or nil if the call cannot be inlined."
  [vg-info & {:keys [param-env]}]
  (let [{:keys [var-sym args mode options]} vg-info
        ;; Infer arg types from param-env to select the right overload
        arg-tags (when (and param-env (every? symbol? args))
                   (let [tags (mapv #(get param-env %) args)]
                     (when (every? some? tags) tags)))
        deftm-info (resolve-deftm-for-ad var-sym arg-tags)]
    (when deftm-info
      (let [;; One typed AD preparation owns activity, constant data, seed widths and padded
            ;; gradient slots for both runtime construction and compilation. The inliner only
            ;; qualifies, alpha-renames and substitutes this retained program; it does not
            ;; transform AD again or infer the gradient types from its consumers.
            prepared-body ((requiring-resolve 'raster.ad.reverse/prepare-value+grad)
                           (:var deftm-info) (:wrt (apply hash-map options)))
            owned? (contains? prepared-body :source-owner)]
        (if owned?
          (do
            (when-not (and *owned-jvm-calls?*
                           (= :jvm-bytecode (get-in prepared-body [:source-owner :backend])))
              (source-owner/assert-portable-source! prepared-body))
            ((requiring-resolve 'raster.ad.reverse/project-owned-value+grad-call) prepared-body args mode))
          (let [_ (source-owner/assert-portable-source! prepared-body)
            params (:params prepared-body)
            prepared-form (inf/qualify-body-symbols
                           (first (:walked-body prepared-body))
                           (:source-ns prepared-body) (set params))
            prepared-elements (last prepared-form)]
        (when prepared-body
          (let [flat-result {:form prepared-form :result-sym (first prepared-elements)
                             :param-adj-syms (vec (rest prepared-elements))}]
            (when flat-result
              (let [{:keys [form result-sym param-adj-syms]} flat-result
                    ;; form is the retained flat let* with a padded [primal grads...] tail.
                    ;; Extract bindings
                    [_ bindings-vec] form
                    pairs (partition 2 bindings-vec)
                    ;; Substitute actual args for formal params
                    param-names (mapv #(with-meta (if (symbol? %) % (symbol (name %))) nil)
                                      params)
                    _ (callee/check-inline-arity! var-sym param-names args vg-info)
                    argument-bindings (atom [])
                    ;; AD consumes the same call-by-value boundary as ordinary inlining.
                    ;; A prepared pullback may use an argument repeatedly or not at all;
                    ;; neither permits duplicating or dropping its evaluation.
                    param-subst (callee/argument-substitution
                                 param-names args nil param-env
                                 #(swap! argument-bindings conj %))
                    ;; Rename internal symbols to avoid conflicts, and substitute params
                    renamed-pairs
                    (let [subst (atom param-subst)]
                      (mapv (fn [[sym expr]]
                              (let [base (if (contains? (set param-names) sym)
                                           sym ;; don't rename param bindings
                                           (gensym (str (name sym) "_")))
                                    ;; Preserve metadata (AD type tags etc.)
                                    new-sym (if (and (not (identical? base sym)) (meta sym))
                                              (with-meta base (meta sym))
                                              base)
                                    substed-expr (callee/subst-syms @subst expr)]
                                (when-not (= sym new-sym)
                                  (swap! subst assoc sym new-sym))
                                [new-sym substed-expr]))
                            pairs))
                    ;; The loss symbol after substitution
                    final-subst (reduce (fn [m [old [new _]]]
                                          (if (= old new) m (assoc m old new)))
                                        param-subst
                                        (map vector
                                             (map first pairs)
                                             renamed-pairs))
                    loss-sym (get final-subst result-sym result-sym)
                    grad-syms (mapv #(get final-subst % %) param-adj-syms)
                    ;; Elements: loss + all gradient syms (DCE handles dead ones)
                    elements (if (= mode :value+grad)
                               (vec (cons loss-sym grad-syms))
                               (vec grad-syms))]
                {:bindings (into @argument-bindings renamed-pairs)
                 :result-sym nil
                 :loss-sym loss-sym
                 :grad-syms grad-syms
                 :scalar-result? (and (= :grad mode) (= 1 (count grad-syms)))
                 :elements elements}))))))))))

;; ================================================================
;; Inliner client
;; ================================================================

(defn- keep-symbolic?
  "Ops with an explicit AD gradient rule (template with :grads/:grads-fn) stay
   symbolic so the AD transform can use them."
  [head]
  (or (rt/has-ad-rule? head)
      ;; Also check via mangled-name resolution
      (when-let [[tmpl _] (rt/resolve-template head)]
        (or (:grads tmpl) (:grads-fn tmpl)))))

(defn- expansion-session
  "One expansion session over one let*, see `inline/register-ad-client!`.
   `ad-only?` expands only direct applications and their projections: no
   nested-application hoisting, no D rewriting, and projections are not resolved
   inside quoted data or execution scopes."
  [ad-only?]
  (let [;; Map from value+grad result sym → elements vector for nth resolution
        vg-elements (atom {})
        ;; Map from sym → {:var-form, :mode} for indirect value+grad calls
        ;; e.g. vg-fn = (value+grad f) ... result = (vg-fn args...)
        vg-fns (atom {})]
    {:prepare
     (fn [bindings-vec body-exprs]
       ;; F1: hoist nested value+grad/grad applications out of any init/body
       ;; sub-position into their own preceding binding, so the binding-level AD
       ;; machinery (value+grad-call? + vg-elements + resolve-vg-nth) fires. A
       ;; `(nth ((value+grad #'f) …) k)` otherwise never AD-transforms — silent
       ;; wrong answer (nth on the raw call → an input arg, not the gradient).
       (if ad-only?
         {:bindings bindings-vec :body body-exprs}
         (hoist-nested-vg bindings-vec body-exprs)))

     :expand
     (fn [sym init-raw type-env]
       (let [;; D-value rewriting is deferred — D-call? and distribution run first.
             init init-raw
             ;; Detect (value+grad f) or (grad f) partial application
             vg-partial (when (and (seq? init) (<= 2 (count init)))
                          (let [op (first init)]
                            (when (or (= op 'raster.ad.reverse/value+grad)
                                      (= op 'raster.ad.reverse/grad))
                              (let [arg (second init)]
                                (when (or (and (seq? arg) (= 'var (first arg)))
                                          (symbol? arg))
                                  {:var-or-form arg
                                   :options (ad-constructor-options (vec (drop 2 init)))
                                   :mode (if (= op 'raster.ad.reverse/value+grad)
                                           :value+grad :grad)})))))
             ;; Check for indirect call: (vg-fn args...) where vg-fn was (value+grad f)
             indirect-vg (when (and (not vg-partial) (seq? init) (symbol? (first init)))
                           (when-let [vg-entry (get @vg-fns (first init))]
                             (let [{:keys [var-or-form mode options]} vg-entry
                                   args (vec (rest init))
                                   var-form (if (symbol? var-or-form)
                                              (list 'var var-or-form)
                                              var-or-form)]
                               {:var-sym (second var-form)
                                :args args
                                :options options
                                :mode mode})))
             ;; Rewrite D/partial-d/fn-algebra calls recursively in init
             {:keys [form bindings] :as d-result}
             (when (and (not ad-only?) (not vg-partial)) (rewrite-D-calls-in-form init))
             d-rewritten? (and d-result (seq bindings))
             init (if d-rewritten? form init)
             ;; Check for direct ((value+grad f) args...) pattern
             vg-info (or indirect-vg (value+grad-call? init))]
         (cond
           ;; D/partial-d/fn-algebra → emit lifted bindings + rewritten init
           d-rewritten?
           {:pairs (conj (vec bindings) [sym form]) :inlined? true}

           ;; Partial application: track for later indirect call resolution
           vg-partial
           (do (swap! vg-fns assoc sym vg-partial)
               {:pairs [[sym init]] :inlined? true})

           ;; value+grad call → inline AD transform
           vg-info
           (if-let [vg-result (inline-value+grad-call vg-info :param-env type-env)]
             (let [pairs (mapv (fn [[bsym bexpr]] [bsym bexpr]) (:bindings vg-result))]
               ;; Track elements for resolve-vg-nth (handles nested nth refs)
               ;; For <=20 elements, also emit vector literal (CSE folds top-level nth)
               {:pairs (if (:scalar-result? vg-result)
                         (conj pairs [sym (first (:elements vg-result))])
                         (do (swap! vg-elements assoc sym (:elements vg-result))
                             (if (<= (count (:elements vg-result)) 20)
                               (conj pairs [sym (vec (:elements vg-result))])
                               pairs))) ;; >20: no vector literal, resolve-vg-nth handles all
                :inlined? true})
             ;; AD inlining failed, keep as-is
             {:pairs [[sym init]] :inlined? false})

           ;; Check for (nth <vg-sym> N) — resolve to element symbol
           :else
           (when-let [nth-resolved
                      (when (and (seq? init) (= 'clojure.core/nth (first init)) (= 3 (count init)))
                        (known-vg-element @vg-elements (second init) (nth init 2)))]
             {:pairs [[sym nth-resolved]] :inlined? true}))))

     :finish
     (fn [result-pairs body-exprs]
       ;; Resolve (nth <vg-sym> N) in body expressions for >20 param cases
       (let [inlined? (atom false)
             resolve-vg-nth (fn resolve-vg-nth [expr]
                              (cond
                                (and ad-only? (seq? expr)
                                     (or (= 'quote (first expr))
                                         (form/scope-info expr))) expr
                                (and (seq? expr) (= 'clojure.core/nth (first expr)) (= 3 (count expr)))
                                (or (known-vg-element @vg-elements (second expr) (nth expr 2)) expr)
                                (seq? expr) (let [r (apply list (map resolve-vg-nth expr))]
                                              (if-let [m (meta expr)] (with-meta r m) r))
                                (vector? expr) (mapv resolve-vg-nth expr)
                                :else expr))
             ;; Resolve nth in BOTH binding values and body expressions
             resolved-pairs (if (seq @vg-elements)
                              (mapv (fn [[s e]] [s (resolve-vg-nth e)]) result-pairs)
                              result-pairs)
             ;; Rewrite D-as-value and D-call patterns in body expressions.
             extra-bindings (atom [])
             d-rewritten-body (mapv (fn [expr]
                                      (let [{:keys [form bindings]}
                                            (if ad-only? {:form expr} (rewrite-D-calls-in-form expr))]
                                        (if (seq bindings)
                                          (do (swap! extra-bindings into bindings)
                                              (reset! inlined? true)
                                              form)
                                          expr)))
                                    body-exprs)
             resolved-body (if (seq @vg-elements)
                             (map resolve-vg-nth d-rewritten-body)
                             d-rewritten-body)]
         ;; Append extra bindings from D-call body rewrites
         {:pairs (if (seq @extra-bindings)
                   (into (vec resolved-pairs) @extra-bindings)
                   resolved-pairs)
          :body resolved-body
          :inlined? @inlined?}))}))

(defn inline-ad-applications
  "Normalize direct AD applications in a walked straight-line let, preserving other calls.

   Reuses prepared AD bodies and tuple projection authority without ordinary deftm/ftm/D
   expansion, retyping or nested application hoisting. Scope/branch-local applications and
   calls nested among other operands keep runtime semantics. `param-env` retains dispatch
   tags; no result types are guessed from consumers."
  [expression param-env]
  (if (and (seq? expression) (contains? '#{let let*} (first expression)))
    (binding [callee/*param-env* param-env]
      (let [[_ bindings-vec & body-exprs] expression
            {:keys [expand finish]} (expansion-session true)
            result-pairs (atom [])
            type-env (atom (or param-env {}))]
        (doseq [[sym init] (partition 2 bindings-vec)]
          (if-let [expanded (expand sym init @type-env)]
            (swap! result-pairs into (:pairs expanded))
            (do (swap! result-pairs conj [sym init])
                (when-let [tag (inf/infer-arg-tag init @type-env)]
                  (swap! type-env assoc sym tag))))
          ;; Rebuild type-env from all result-pairs (covers expanded bindings)
          (doseq [[s e] @result-pairs]
            (when-not (contains? @type-env s)
              (when-let [tag (inf/infer-arg-tag e @type-env)]
                (swap! type-env assoc s tag)))))
        (let [{:keys [pairs body]} (finish @result-pairs body-exprs)]
          (with-meta (list* 'let* (vec (mapcat identity pairs)) body)
            (meta expression)))))
    expression))

(inline/register-ad-client!
 {:keep-symbolic? keep-symbolic?
  :application? value+grad-call?
  :expansion #(expansion-session false)})
