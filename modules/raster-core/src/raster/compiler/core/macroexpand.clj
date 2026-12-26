(ns raster.compiler.core.macroexpand
  "Metadata-preserving macroexpansion, shared by code-gen backends.

   The walker is a non-macroexpanding source rewriter (it keeps `let`/`loop`/`case`/
   `or`/`and` etc. as high-level forms so passes can pattern-match them). Each
   backend macroexpands at the LAST moment, before emission, turning those into the
   ~12 special forms (`let*`/`loop*`/`case*`/`if`). `clojure.walk/macroexpand-all`
   would strip metadata (the :raster.type/tag, :raster.op/original the backends
   rely on), so we re-implement it preserving meta.

   `expand-scoped` expands method source with its lexical names, before the
   walker."
  (:refer-clojure :exclude [])
  (:require [raster.compiler.core.typed-macros :as typed-macros]
            [raster.compiler.core.types :as types]
            [raster.compiler.ir.form :as form]))

(defn walk-preserving-meta
  "Like clojure.walk/walk but preserves metadata on forms."
  [inner outer form]
  (let [m (meta form)
        result (cond
                 (list? form)   (outer (apply list (map inner form)))
                 (seq? form)    (outer (doall (map inner form)))
                 (vector? form) (outer (mapv inner form))
                 (record? form) (outer (reduce-kv (fn [r k v] (assoc r k (inner v))) form form))
                 (map? form)    (outer (into (empty form)
                                             (map (fn [[k v]] [(inner k) (inner v)]) form)))
                 (set? form)    (outer (into (empty form) (map inner form)))
                 :else          (outer form))]
    (if (and m (instance? clojure.lang.IObj result))
      (with-meta result (merge (meta result) m))
      result)))

(defn- carry-let-init-type-meta
  "Carry authoritative Raster type facts from an initializer to an untyped
   `let*` binder introduced by macro expansion.

   Clojure macros such as `and` and `or` introduce fresh single-evaluation
   locals after the typed walker has run.  Their binding is definitionally the
   initializer value, so copying retained type metadata is propagation, not
   inference.  Source binders already typed by the walker win.  Do not apply
   this to `loop*`: a loop-carried value requires a recurrence/LUB proof rather
   than merely the initializer type.  JVM `:tag` is deliberately not copied;
   primitive local hints can change host compilation and are not part of the
   Raster IR contract."
  [form]
  (if (and (seq? form) (= 'let* (first form)) (vector? (second form))
           (even? (count (second form))))
    (let [[head bindings & body] form
          bindings*
          (vec
           (mapcat
            (fn [[binder init]]
              (let [facts (select-keys (meta init)
                                       [:raster.type/tag :raster.type/element])
                    binder* (if (and (symbol? binder) (seq facts))
                              (with-meta binder (merge facts (meta binder)))
                              binder)]
                [binder* init]))
            (partition 2 bindings)))
          result (list* head bindings* body)]
      (with-meta result (meta form)))
    form))

(defn macroexpand-all-preserving
  "Like clojure.walk/macroexpand-all but preserves metadata on forms.

   `skip-head?` (optional) is a predicate on a form's head symbol; when it returns
   true that form is NOT macroexpanded at its top level (but its children still
   are). Backends use it to keep macros they lower specially — e.g. the wasm
   backend keeps `dotimes` so its SIMD vectorizer can match the counted-loop
   shape instead of the generic `loop*` expansion."
  ([form] (macroexpand-all-preserving form (constantly false)))
  ([form skip-head?]
   ;; `quote` is opaque: its body is code-as-data, not code. The walker classifies
   ;; (quote ...) as a :leaf and never descends; we must match that contract here, or
   ;; macroexpand would rewrite macros/classes sitting in head position INSIDE quoted
   ;; data (e.g. '(let [a 1] a) -> '(let* [a 1] a)), silently corrupting it.
   (if (and (seq? form) (contains? #{'quote 'clojure.core/quote} (first form)))
     form
     (let [expanded (if (and (seq? form)
                             (not (and (symbol? (first form)) (skip-head? (first form)))))
                      (macroexpand form)
                      form)
           m (meta form)
           result (walk-preserving-meta #(macroexpand-all-preserving % skip-head?)
                                        carry-let-init-type-meta expanded)]
       (if (and m (instance? clojure.lang.IObj result))
         (with-meta result (merge (meta result) m))
         result)))))

(defn core-skip-head?
  "Heads PRESERVED by macroexpand-core (not expanded at top level; children still
  expanded): interop forms (`.method`/`.-field`/`.invk`, head starts with `.`),
  the `dotimes` counted-loop primitive (the SIMD/loop-lift matchers key on it),
  `ftm` closures, and every `raster.par/*` SOAC primitive — these last are MACROS
  that would otherwise expand to scalar loops, destroying the structured form the
  fusion/segop/SIMD/GPU passes consume. Everything else in the macro zoo
  (when/and/or/cond/-> and let/loop/case/fn) expands to the closed core."
  [h]
  (and (symbol? h)
       (or (.startsWith (name h) ".")
           (= 'dotimes h)
           (= 'ftm h)
           ;; raster.par or raster.par.* — NOT raster.params (startsWith would
           ;; wrongly match the params ns and preserve its defmodel macro).
           (let [ns (namespace h)]
             (and ns (or (= ns "raster.par") (.startsWith ^String ns "raster.par.")))))))

(defn macroexpand-core
  "Macroexpand the open-ended macro zoo to a CLOSED CORE — `let*`/`loop*`/`fn*`/
  `if`/`do`/`case*`/`try`/`recur` + special forms — while PRESERVING the SOAC
  primitives (`raster.par/*`), `dotimes`, `ftm`, and interop. Run right after the
  walker so every downstream pass and the AD see a closed, scope-tractable IR
  (the finite binding-form set the scope foundation depends on). MUST run with
  `*ns*` bound to the source ns so user macros resolve."
  [form]
  (macroexpand-all-preserving form core-skip-head?))

(defn resugar-interop
  "Re-sugar canonical `(. obj method args...)` interop forms back into the
   `(.method obj args...)` reader-sugar form, preserving metadata.

   `macroexpand` canonicalizes the walker's devirtualized `(.invk impl a b)`
   dispatch nodes into `(. impl invk a b)`. The JVM bytecode backend matches the
   canonical `.` form directly, but the wasm backend (which has no general JVM
   interop) matches the `.method` sugar. Run this after macroexpand-all-preserving
   on the wasm path to restore the form the emitter expects."
  [form]
  (cond
    ;; flat form: (. obj method args...)
    (and (seq? form) (= '. (first form)) (>= (count form) 3) (symbol? (nth form 2)))
    (let [[_ obj method & args] form
          obj*  (resugar-interop obj)
          args* (map resugar-interop args)]
      (with-meta (apply list (symbol (str "." (name method))) obj* args*)
        (meta form)))

    ;; nested form: (. obj (method args...))
    (and (seq? form) (= '. (first form)) (= 3 (count form))
         (seq? (nth form 2)) (symbol? (first (nth form 2))))
    (let [[_ obj call] form
          method (first call)
          obj*  (resugar-interop obj)
          args* (map resugar-interop (rest call))]
      (with-meta (apply list (symbol (str "." (name method))) obj* args*)
        (meta form)))

    (seq? form)   (with-meta (apply list (map resugar-interop form)) (meta form))
    (vector? form) (with-meta (mapv resugar-interop form) (meta form))
    (record? form) (reduce-kv (fn [r k v] (assoc r k (resugar-interop v))) form form)
    (map? form)   (with-meta (into (empty form)
                                   (map (fn [[k v]] [(resugar-interop k) (resugar-interop v)]) form))
                    (meta form))
    :else form))

;; ================================================================
;; Scoped expansion of method source
;; ================================================================

(defn resolve-head
  "What a head symbol names in `ns` where it is no local: a Var, a class or
  nil."
  [ns head]
  (when (symbol? head)
    (try (ns-resolve ns head) (catch Exception _ nil))))

(defn- kept-op
  "The canonical name of a macro that stays in the closed core, or nil. The
  walker finds typed macros and `ftm` by their bare name too."
  [ns head]
  (let [v (resolve-head ns head)
        macro (when (and (var? v) (:macro (meta v))) (symbol v))]
    (cond
      (and (symbol? head) (nil? (namespace head)) (typed-macros/typed-macro? head))
      (symbol "raster.core" (name head))
      (or (= 'ftm head) (= 'raster.core/ftm macro)) 'ftm
      (or (= 'dotimes head) (= 'clojure.core/dotimes macro)) 'dotimes
      (nil? macro) nil
      (or (typed-macros/typed-macro? macro)
          (re-matches #"raster\.par(\..*)?" (namespace macro))) macro)))

(defn- directive
  "The scopes of `(head before... options... body)`, with `options` the
  keyword pairs before the body. `outer` holds the option values."
  [form n binders]
  (let [head (vec (take n form))
        more (drop n form)
        options (vec (take-while (comp keyword? first) (partition 2 more)))
        body (vec (drop (* 2 (count options)) more))]
    (when (= 1 (count body))
      {:scopes [{:binders binders :inits [] :body body}]
       :outer (mapv second options)
       :rebuild (fn [[{:keys [body]}] outer]
                  (with-meta (concat head (mapcat (fn [[k] v] [k v]) options outer) body)
                    (meta form)))})))

(defn- with-initial
  "`scope` with the second of the pair at position 1 as its first outer
  expression."
  [form {:keys [rebuild] :as scope}]
  (when scope
    (-> scope
        (update :outer #(into [(second (second form))] %))
        (assoc :rebuild (fn [scopes [init & outer]]
                          (let [[head pair & more] (rebuild scopes (vec outer))]
                            (with-meta (list* head [(first pair) init] more) (meta form))))))))

(defn- binding-pair? [x] (and (vector? x) (= 2 (count x)) (simple-symbol? (first x))))
(defn- symbols? [x] (and (vector? x) (seq x) (every? simple-symbol? x)))

(defn- arguments [form]
  {:scopes [] :outer (vec (rest form))
   :rebuild (fn [_ outer] (with-meta (list* (first form) outer) (meta form)))})

(defn- kept-scope
  "Scopes of a kept form as `form/scope-info` describes them, nil when its
  shape is not known or malformed."
  [op [head a b :as form]]
  (case op
    raster.core/broadcast (when (symbols? a) (directive form 2 a))
    (raster.core/reduce! raster.core/scan)
    (when (and (binding-pair? a) (symbols? b))
      (with-initial form (directive form 3 (into [(first a)] b))))
    raster.core/stencil! (when (symbols? a) (directive form 2 '[i]))
    raster.core/muladd {:scopes [{:binders [] :inits [] :body (vec (rest form))}] :outer []
                        :rebuild (fn [[{:keys [body]}] _]
                                   (with-meta (list* head body) (meta form)))}
    raster.par/map (when (binding-pair? a) (with-initial form (directive form 2 [(first a)])))
    (raster.par/scatter! raster.par/gather raster.par/rng-fill! raster.par/active-ids!
     raster.par/collect! raster.par/reduce-by-key raster.par/atomic-add!) (arguments form)
    (dotimes ftm raster.par/map! raster.par/pmap raster.par/map2! raster.par/reduce raster.par/scan
     raster.par/scan-exclusive raster.par/map-void! raster.par/butterfly! raster.par/stencil!
     raster.par/product-reduce! raster.par/segmented-fold-map!)
    (when-let [{:keys [rebuild scopes outer] :as scope}
               (try (form/scope-info (with-meta (list* op (rest form)) (meta form)))
                    (catch Exception _ nil))]
      (let [written (mapv :binders scopes)
            ;; The parameter vector of an ftm holds its types as well.
            names (if (= 'ftm op)
                    (mapv #(:params (types/parse-typed-params (first (filter vector? %)))) [form])
                    written)
            rebuild (fn [scopes outer]
                      (let [out (rebuild (mapv #(assoc %1 :binders %2) scopes written) outer)]
                        (with-meta (list* head (rest out)) (meta form))))]
        (when (and (= form (rebuild scopes outer)) (every? #(every? simple-symbol? %) names))
          (assoc scope :scopes (mapv #(assoc %1 :binders %2) scopes names) :rebuild rebuild))))
    nil))

(defn kept-form
  "Describe a form whose macro stays in the closed core: `:op`, the macro's
  canonical name, and `:scope`, nil when its shape is not known. Nil for any
  other form, and where the head is one of `locals`."
  [form ns locals]
  (let [head (first form)]
    (when-not (contains? locals head)
      (when-let [op (kept-op ns head)]
        {:op op :scope (kept-scope op form)}))))

(defn well-formed?
  "Whether a special form has the shape its compiler takes."
  [[head a & more :as form]]
  (let [arity? #(and (seq? %) (vector? (first %)) (every? symbol? (first %)))
        clause #(when (seq? %) (#{'catch 'finally} (first %)))
        member (first more)]
    (case head
      (let* loop* letfn*) (and (vector? a) (even? (count a)) (every? simple-symbol? (take-nth 2 a)))
      fn* (let [arities (if (symbol? a) more (rest form))]
            (or (arity? arities) (and (seq arities) (every? arity? arities))))
      reify* (and (vector? a) (every? #(and (seq? %) (symbol? (first %)) (arity? (rest %))) more))
      try (let [[catches last] (split-with #(= 'catch (clause %))
                                           (drop-while (complement clause) (rest form)))]
            (and (every? (fn [[_ c e]] (and (symbol? c) (simple-symbol? e))) catches)
                 (or (empty? last) (and (= 'finally (clause (first last))) (nil? (next last))))))
      case* (and (<= 7 (count form)) (map? (nth form 5)) (every? vector? (vals (nth form 5))))
      if (<= 3 (count form) 4)
      throw (= 2 (count form))
      set! (= 3 (count form))
      new (symbol? a)
      ;; Field syntax takes no operands.
      . (if (seq? member)
          (and (symbol? (first member)) (= 3 (count form)))
          (and (symbol? member) (or (= 3 (count form)) (not (.startsWith (name member) "-")))))
      true)))

(defn- local-binding [sym]
  (let [tag (:tag (meta sym))]
    (clojure.lang.Compiler$LocalBinding. 0 sym (when (symbol? tag) tag) nil false nil)))

(defn- add-locals [locals syms]
  (reduce (fn [m s] (assoc (dissoc m s) s (local-binding s))) locals syms))

(defn rebuild-collection
  "The collection literal `form` with `parts` as its element expressions, a
  map's keys and values alternating. They are evaluated in the order of
  `form`, also where two of them became the same expression."
  [form parts]
  (cond
    (empty? form) form
    (vector? form) (with-meta (vec parts) (meta form))
    (and (map? form) (apply distinct? (take-nth 2 parts)))
    (with-meta (apply array-map parts) (meta form))
    ;; A set has an order of its own, which matters to calls only.
    (and (set? form) (apply distinct? parts) (not-any? coll? parts))
    (with-meta (set parts) (meta form))
    :else
    (let [names (repeatedly (count parts) #(gensym "element__"))]
      (list 'let* (vec (interleave names parts))
            (with-meta (if (map? form) (apply array-map names) (set names)) (meta form))))))

(declare expand)

(defn- expand-scope
  "Expand the parts of a form with scopes. Initializers see the binders
  before them, or all of them where the scope is recursive."
  [ns locals {:keys [scopes outer rebuild sequential? rec?]}]
  (rebuild (mapv (fn [{:keys [binders inits] :as scope}]
                   (let [inner (add-locals locals binders)
                         [_ inits] (reduce (fn [[seen out] [b init]]
                                             [(cond-> seen sequential? (add-locals [b]))
                                              (conj out (expand ns (if rec? inner seen) init))])
                                           [locals []] (map vector binders inits))]
                     (-> scope
                         (assoc :inits inits)
                         (update :body #(mapv (partial expand ns inner) %)))))
                 scopes)
           (mapv (partial expand ns locals) outer)))

(defn- expand-case
  "The test, the default and each arm once: a clause of several constants
  holds the same arm several times."
  [ns locals [head test shift mask default clauses & more]]
  (let [arms (java.util.IdentityHashMap.)
        arm (fn [a] (if (.containsKey arms a)
                      (.get arms a)
                      (let [out (expand ns locals a)] (.put arms a out) out)))]
    (list* head (expand ns locals test) shift mask (expand ns locals default)
           (into (empty clauses) (map (fn [[k [constant a]]] [k [constant (arm a)]])) clauses) more)))

(defn- expand-special [ns locals [head a b & more :as form]]
  (let [ex (partial expand ns locals)]
    (case head
      (quote var import* def deftype*) form
      (let* loop* letfn* reify* catch) (expand-scope ns locals (form/scope-info form))
      fn* (expand-scope ns (cond-> locals (symbol? a) (add-locals [a])) (form/scope-info form))
      case* (expand-case ns locals form)
      new (list* head a (map ex (nnext form)))
      . (if (and (seq? b) (empty? more))
          (list head (ex a) (list* (first b) (map ex (rest b))))
          (list* head (ex a) b (map ex more)))
      (cons head (map ex (rest form))))))

(defn- expand-macro
  "The form its macro returns, or `form` itself when the macro refuses it."
  [ns locals v form]
  (try (let [out (binding [*ns* ns] (apply @v form (not-empty locals) (rest form)))]
         (if (or (identical? out form) (not (instance? clojure.lang.IObj out)))
           out
           (with-meta out (merge (meta out) (meta form)))))
       (catch Exception _ form)))

(defn- expand-seq [ns locals form]
  (let [head (first form)
        same (fn [out] (with-meta (apply list out) (meta form)))
        v (when-not (contains? locals head) (resolve-head ns head))
        kept (kept-form form ns locals)]
    (cond
      (and (symbol? head) (special-symbol? head))
      (if (well-formed? form) (same (expand-special ns locals form)) form)

      kept (if-let [scope (:scope kept)] (expand-scope ns locals scope) form)

      (and (var? v) (:macro (meta v)))
      (let [out (expand-macro ns locals v form)]
        (if (identical? out form) form (expand ns locals out)))

      :else (same (map (partial expand ns locals) form)))))

(defn- expand [ns locals form]
  (cond
    (and (seq? form) (seq form)) (expand-seq ns locals form)
    (record? form) form
    (and (coll? form) (not (seq? form)))
    (rebuild-collection form (doall (map (partial expand ns locals)
                                         (if (map? form) (mapcat identity form) form))))
    :else form))

(defn expand-scoped
  "Expand every macro call of `form` once, in namespace `ns`, where the
  symbols `locals` are lexical names: a local hides a macro of its name, and
  a macro sees them in `&env`. The result is the closed core, with
  `dotimes`, `ftm`, `raster.par` forms and typed macros kept as written and
  only their parts expanded. A form its macro or compiler would refuse stays
  as it is. Metadata is kept and quoted data is not touched."
  [form ns locals]
  (expand (the-ns ns) (add-locals {} (if (map? locals) (keys locals) locals)) form))
