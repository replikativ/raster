(ns raster.compiler.passes.scalar.inline.callee
  "Callee resolution, inlinability and call-by-value substitution for the scalar
   inliner. Resolves a deftm call to a walked body that a call site may splice;
   it never decides AD symbolism (see `raster.compiler.passes.scalar.inline`)."
  (:require [clojure.string :as str]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.backend.jvm.source-owner :as source-owner]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.numeric-constant :as constant]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.core :as rcore]
            [raster.compiler.core.dispatch :as dispatch]))

(defn- value-ctor-call?
  "True if body is a bare (->Type ...) constructor for a registered value type.
   These tail-constructor bodies are inlinable: inline-one-pass substitutes the
   args into the constructor and binds the result, which the soa-lower SROA pass
   then scalar-replaces field-by-field. Without this, a value-type helper deftm
   (e.g. (deftm cadd [a :- Cpx b :- Cpx] :- Cpx (->Cpx ...))) stays an opaque
   .invk that soa-lower cannot explode."
  [body]
  (and (seq? body) (symbol? (first body))
       (let [h (name (first body))]
         (and (.startsWith h "->")
              (contains? @types/soa-registry (symbol (subs h 2)))))))

(def ^:dynamic *inline-scalar-bodies?*
  "Opt in to bare pure scalar deftm helper tails at GPU frontend entries. Equation-first,
   resident and direct scheduling share this policy; other targets retain their existing policy."
  false)

(def ^:dynamic *preserve-canonical-intrinsics?*
  "Keep canonical scalar calls symbolic when entering scheduling from an already walked body.
   This is independent of admitting pure scalar helper tails: the ordinary representation
   pipeline still expands its existing numeric implementation bodies before SOAC discovery."
  false)

(defn- inlinable-body?
  "Check if a walked body form is suitable for inlining.
   Forms with decomposable structure (let*, loop, dotimes, do, .invk, par) are
   inlinable, as are bare value-type constructor tails (see value-ctor-call?)
   and branch forms (if / case*) whose whole body is a single value expression,
   or scalar intrinsic calls whose result is a single value expression,
   the inliner substitutes into the call site (e.g. predicate/lookup helpers like
   chunk-block, block-solid?), symbols and literal values. Other bare function calls
   are not — they need let* wrapping for the inliner to decompose."
  [body]
  (or (symbol? body) (number? body) (string? body) (keyword? body)
      (nil? body) (boolean? body) (char? body)
      (and (seq? body)
           (or (contains? #{:binding :scope :do :invk :par :branch}
                          (:kind (form/form-info body)))
               (and *inline-scalar-bodies?*
                    (op/scalar-op? (op/semantic-op body))
                    (not (util/effectful? body)))
               (value-ctor-call? body)))))

(def ^:private arg-subst-skip-tags
  "Param tags whose arguments are substituted DIRECTLY at an inline site, with no
   typed-binding lift. Covers primitives and ALL primitive-array element types.
   The lift exists only to carry type info for reference types (Dual/Complex/
   records) through substitution; aliasing a primitive array additionally breaks
   backends that key array metadata on the param symbol (the wasm emitter's
   :elems). Single source of truth for both inline-deftm-calls and inline-invk."
  #{'double 'long 'float 'int 'byte 'short 'char 'boolean
    'doubles 'floats 'longs 'ints 'objects 'bytes 'shorts 'chars 'booleans})

(def ^:dynamic *inlining*
  "Set of recursion-keys for deftm callees currently being inlined (the inline
   stack). A callee already on the stack is recursive — inlining it would not
   terminate — so it is kept as a call instead. Handles self- and mutual
   recursion. Backends that can't call (none currently) would need to reject."
  #{})

(def ^:dynamic *inline-size-limit*
  "When set (a node-count budget), a resolved callee whose body exceeds it is kept
   as a CALL instead of inlined — unless it is on a fusable path (contains a loop
   or par form), which must inline so SOAC/SIMD fusion can see it. nil (the JVM /
   GPU default) means inline regardless of size — those backends rely on full
   inlining for fusion + their own splitter (split.clj). Bound from the wasm path
   to a generous, V8-calibrated budget so deftm->function happens only for large
   straight-line callees (current kernels are far below it)."
  nil)

(defn body-node-count
  "Structural size of a form: total seq/coll nodes + leaves. Cheap proxy for
   emitted size, backend-independent (vs split.clj's JVM-byte estimator)."
  [form]
  (cond
    (seq? form)    (reduce + 1 (map body-node-count form))
    (vector? form) (reduce + 1 (map body-node-count form))
    (map? form)    (reduce + 1 (map body-node-count (mapcat identity form)))
    :else 1))

(defn fusable-body?
  "True if the body contains a loop/dotimes or a raster.par form — the constructs
   the SOAC/SIMD fusion + wasm vectorizer operate on. Such callees must be inlined
   (not outlined) so fusion can see their bodies; only large STRAIGHT-LINE callees
   are eligible to become calls."
  [form]
  (let [found (volatile! false)]
    ((fn scan [x]
       (when-not @found
         (when (seq? x)
           (let [h (first x)]
             (when (and (symbol? h)
                        (or (#{'loop 'loop* 'dotimes} h)
                            (.startsWith (str h) "raster.par/")))
               (vreset! found true)))
           (doseq [c x] (scan c)))))
     form)
    @found))

(defn recursion-key
  "Stable identity of a callee for recursion detection — the base dispatch symbol,
   independent of arity mangling and the -impl suffix. e.g.
   ns/fact_m_long-impl → ns/fact."
  [impl-sym]
  (let [n (name impl-sym)
        n (if (.endsWith ^String n "-impl") (subs n 0 (- (count n) 5)) n)
        n (if-let [i (str/index-of n "_m_")] (subs n 0 i) n)]
    (symbol (namespace impl-sym) n)))

(defn canonical-callee [callee]
  ;; Preserve semantic primitives, including array reads/lengths, at their shared descriptor
  ;; boundary. Their implementation bodies are not user scalar helpers.
  (or (intrinsics/canonical callee)
      (intrinsics/canonical (recursion-key callee))
      (when (op/scalar-op? (recursion-key callee)) (recursion-key callee))))

(defn- scalar-result?
  "Scalar-result helpers may read array inputs without owning array storage. Preserve
   the declared return fact when distinguishing them from array-returning helpers."
  [tags return-tag]
  (or (not-any? types/primitive-array-tags tags)
      (some? (dtype/dtype-for-scalar-tag
              (get types/boxed->primitive-tag return-tag return-tag)))))

(defn- inline-site-admits?
  "The inliner's rule: a decomposable body, or under `*inline-scalar-bodies?*` a bare
   pure scalar tail of a callee that is not a canonical operation."
  [{:keys [metadata tags return-tag body]}]
  (binding [*inline-scalar-bodies?*
            (and *inline-scalar-bodies?*
                 (scalar-result? tags return-tag)
                 (let [callee (symbol (str (:ns metadata)) (str (:name metadata)))]
                   (not (canonical-callee callee))))]
    (inlinable-body? body)))

(defn- needs-arg-lift?
  "Evaluate nonconstant expression arguments once before substitution, even when unused.
   Casts are expressions too: checked conversion may throw, and its operand may
   have effects. Only the shared checked constant evaluator may prove a call safe
   to substitute directly; a failing conversion never supplies that evidence."
  [arg]
  (and (coll? arg) (nil? (constant/value arg))))

(defn check-inline-arity! [callee params args call]
  (when (not= (count params) (count args))
    (throw (ex-info
            (str "Arity mismatch inlining `" callee "`: it takes "
                 (count params) " arg(s) but the call passes " (count args)
                 ". A deftm has no variadic or multi-arity form.")
            {:callee callee :expected-arity (count params) :actual-arity (count args)
             :params (vec params) :args (vec args) :form call}))))

(defn argument-substitution
  "Build a call-by-value substitution, emitting argument bindings in source order."
  [params args tags source-env emit! & [force-bindings?]]
  (into {}
        (map-indexed
         (fn [i p]
           (let [a (nth args i)
                 t (when tags (nth tags i nil))
                 typed? (and t (not (arg-subst-skip-tags t)) (symbol? a)
                             (not (.contains (str t) "IFn__")))]
             (if (or force-bindings? typed? (needs-arg-lift? a))
               ;; A new binder must retain the argument's actual source type. The formal
               ;; parameter may widen it; stamping that consumer type here loses precision
               ;; boundaries. Use the same metadata/environment authority as call resolution.
               (let [source-tag (when-not typed? (inf/infer-arg-tag a source-env))
                     id (with-meta (gensym (str "arg_" (name p) "_"))
                                   (if typed? {:tag t}
                                       (cond-> (meta a)
                                         source-tag (assoc :raster.type/tag source-tag))))]
                 (emit! [id a])
                 [p id])
               [p a])))
         params)))

(defn safe-to-inline?
  "Check if a resolved deftm body is safe to inline.
   Previously rejected bodies with scopes + non-primitive params, but
   ANF argument lifting now creates typed bindings for non-primitive args,
   preserving type info through substitution. Always returns true."
  [_deftm-info]
  true)

(defn- try-resolve-walked-body
  "Try to extract walked body from a var. Returns {:var :params :walked-body :tags} or nil;
  :var is the Var whose metadata supplied the body.
  Checks both var metadata (normal deftm) and the deref'd value's metadata
  (for value+grad/grad results stored in vars).
  :tags is the vector of deftm parameter type tags (e.g. ['doubles 'double ...]).
  `admit?` receives {:metadata :params :tags :return-tag :body} and decides whether the
  body may replace a call (the inliner's rule is `inline-site-admits?`)."
  ([v admit?]
   (source-owner/assert-portable-source! (meta v))
   (when (var? v)
     (source-owner/assert-portable-source! (try (meta @v) (catch Exception _ nil))))
   (let [;; Materialize the walked body FIRST: ensure-walked-body! lazily walks the
         ;; deftm and stamps deftm-params/deftm-tags/return-tag/typed-body onto the
         ;; var. Reading (meta v) before this returns stale meta with no params, so
         ;; a cold (never-JIT'd) callee like valley.core/chunk-block would fail the
         ;; guard below even though its body is perfectly inlinable.
         _ (when (instance? clojure.lang.Var v)
             (try (rcore/ensure-walked-body! v) (catch Exception _ nil)))
         metadata (meta v)
         ;; Also check the fn object's metadata (for value+grad results)
         val-metadata (when (instance? clojure.lang.Var v)
                        (try (meta @v) (catch Exception _ nil)))
         _ (source-owner/assert-portable-source! metadata)
         _ (source-owner/assert-portable-source! val-metadata)
         walked-body (or (:raster.core/deftm-walked-body-typed metadata)
                         (:raster.core/deftm-walked-body metadata)
                         (:raster.core/deftm-walked-body-typed val-metadata)
                         (:raster.core/deftm-walked-body val-metadata))
         params (or (:raster.core/deftm-params metadata)
                    (:raster.core/deftm-params val-metadata))
         tags (or (:raster.core/deftm-tags metadata)
                  (:raster.core/deftm-tags val-metadata))
         return-tag (or (:raster.core/return-tag metadata)
                        (:raster.core/return-tag val-metadata))]
     (when (and walked-body params (not (:no-inline metadata)))
       (let [effective-wb (if (> (count walked-body) 1)
                            [(apply list 'do walked-body)]
                            walked-body)]
         (when (admit? {:metadata metadata :params params :tags tags :return-tag return-tag
                        :body (first effective-wb)})
           (let [source-ns-sym (symbol (str (.name (.ns v))))
                 source-ns (try (the-ns source-ns-sym) (catch Exception _ nil))
                 param-set (set (map #(if (symbol? %) % (symbol (name %))) params))
                 ;; Qualify non-primitive tags to fully-qualified class names.
                 ;; e.g. DP5Cache → raster.ode.core.DP5Cache so the bytecode
                 ;; backend can resolve them in any namespace context.
                 prim-tags #{'double 'long 'float 'int 'Double 'Long 'Float 'Integer
                             'doubles 'floats 'longs 'ints 'objects}
                 qualified-tags
                 (when (and tags source-ns)
                   (mapv (fn [t]
                           (if (or (nil? t) (prim-tags t)
                                   (.contains (str t) "."))
                             t ;; already qualified or primitive
                             (if-let [cls (try (ns-resolve source-ns (symbol (str t)))
                                               (catch Exception _ nil))]
                               (if (class? cls)
                                 (symbol (.getName ^Class cls))
                                 t)
                               t)))
                         tags))
             ;; Alpha-rename the callee body's INTERNAL binders (let/loop/par
             ;; induction vars, accumulators) to fresh names on EVERY resolve, so a
             ;; splice into a caller cannot capture — or be captured by — a same-named
             ;; caller variable. Without this, e.g. rms-norm!'s `(par/map-void! r ...)`
             ;; row-index collides with a caller param `r` (LoRA rank) → the lowered
             ;; loop binder becomes the captured `r` → malformed `(dotimes [(long r) …])`
             ;; → the index never advances → infinite hang. util/alpha-convert renames
             ;; only bound vars (params stay free for subst); fresh-like preserves the
             ;; name prefix + tags, so name-based heuristics and dtype tags survive.
                 hygienic-wb (mapv util/alpha-convert effective-wb)]
             (if source-ns
               {:var v
                :params params
                :tags (or qualified-tags tags)
                :return-tag return-tag
                :walked-body (mapv #(inf/qualify-body-symbols % source-ns param-set)
                                   hygienic-wb)}
               {:var v :params params :tags tags :return-tag return-tag
                :walked-body hygienic-wb}))))))))

(defn- force-mangled-specialization!
  "Fresh-JVM determinism: a walked body may reference a mangled specialization
   (foo_m_floats_… / its -impl) that does not exist yet in THIS JVM — e.g. the
   dtype monomorphizer rewrote call names to the float mangle before the float
   specialization was ever forced. Parse the dispatch tags back out of the
   mangled name, verify the parse by re-mangling (never act on a mis-parse),
   and force the concrete specialization through the standard parametric entry
   point (inf/try-parametric-specialize!). Returns the now-resolved mangled var,
   or nil. Only simple tags parse unambiguously — compound (`_dot_`) and
   parametric-class (`__`) tag names are skipped (try-parametric-specialize!
   cannot fabricate trigger args for those anyway)."
  [base-sym]
  (let [nm (name base-sym)
        idx (str/index-of nm "_m_")]
    (when (and idx (namespace base-sym))
      (let [tag-str (subs nm (+ (long idx) 3))]
        (when-not (or (.contains ^String tag-str "__")
                      (.contains ^String tag-str "_dot_")
                      (str/blank? tag-str))
          (let [parent-name (subs nm 0 (long idx))
                tags (mapv symbol (str/split tag-str #"_"))
                parent-sym (symbol (namespace base-sym) parent-name)]
            ;; Round-trip check: mangling the parsed pieces must reproduce the name.
            (when (and (= nm (name (types/mangle parent-name tags)))
                       (try (resolve parent-sym) (catch Exception _ nil)))
              (inf/try-parametric-specialize! parent-sym tags)
              (try (resolve base-sym) (catch Exception _ nil)))))))))

(defn try-resolve-deftm
  "Try to resolve a symbol to a deftm var with an inlinable walked body.
   When arg-tags are provided, selects the matching overload from multi-method
   dispatch tables. Without arg-tags, only inlines single-method dispatch.
   `admit?` replaces the inliner's body admission (see `try-resolve-walked-body`)."
  ([sym] (try-resolve-deftm sym nil))
  ([sym arg-tags] (try-resolve-deftm sym arg-tags inline-site-admits?))
  ([sym arg-tags admit?]
   (when (qualified-symbol? sym)
     (let [name-str (name sym)
           base-sym (if (.endsWith ^String name-str "-impl")
                      (symbol (namespace sym) (subs name-str 0 (- (count name-str) 5)))
                      sym)
           ;; Single source of truth for inline opacity (direct + `_m_` parent).
           dispatch-no-inline? (dispatch/no-inline? base-sym)]
       (when-not dispatch-no-inline?
         (when-let [v (or (try (resolve base-sym) (catch Exception _ nil))
                          ;; Cold-compile gate: the mangled specialization does not
                          ;; exist yet in this JVM — force it deterministically so the
                          ;; FIRST compile behaves like every later one.
                          (force-mangled-specialization! base-sym))]
           (when-not (:no-inline (meta v))
             (let [parametric-sym (symbol (namespace base-sym) (name base-sym))
                   has-parametric? (contains? @dispatch/parametric-registry parametric-sym)]
               (or
                ;; For parametric (All [T]) functions, skip the var's parametric
                ;; template body — its literals are still T-generic. Force the
                ;; dispatch-table path so try-parametric-specialize! generates
                ;; (or finds) a concrete entry whose body has the literal-cast-fn
                ;; applied (e.g. `0.0` → `(float 0.0)` for T=float).
                (when-not has-parametric?
                  (try-resolve-walked-body v admit?))
                (when-let [dispatch-table (:raster.core/dispatch-table (meta v))]
                  (let [all-methods (mapcat identity (vals @dispatch-table))
                      ;; Type-safe overload selection with parametric specialization.
                      ;; Single-method fallback only when function is NOT parametric
                      ;; (i.e., the one method IS the only possible overload).
                        match (or (when (seq arg-tags)
                                    (or (first (filter #(= (vec arg-tags) (vec (:tags %))) all-methods))
                                      ;; No match — try parametric specialization
                                        (when (inf/try-parametric-specialize!
                                               parametric-sym arg-tags)
                                          (let [new-methods (mapcat identity
                                                                    (vals @(:raster.core/dispatch-table (meta v))))]
                                            (first (filter #(= (vec arg-tags) (vec (:tags %))) new-methods))))))
                                ;; Single method fallback: safe when no other overloads exist
                                ;; AND function is not parametric. Parametric functions
                                ;; may need a different specialization that hasn't been
                                ;; generated yet — inlining the only existing overload
                                ;; (e.g. doubles) into a float pipeline causes VerifyErrors.
                                  (when (and (= 1 (count all-methods))
                                             (not has-parametric?))
                                    (first all-methods)))]
                    (when match
                      (let [backing-sym (symbol (namespace base-sym)
                                                (str (types/mangle (name base-sym)
                                                                   (:tags match))))
                            backing-var (try (resolve backing-sym) (catch Exception _ nil))]
                        (when backing-var
                          (try-resolve-walked-body backing-var admit?)))))))))))))))

(def ^:private devirt->dispatch
  {'clojure.core/aget 'raster.arrays/aget
   'clojure.core/aset 'raster.arrays/aset
   'clojure.core/alength 'raster.arrays/alength})

(defn- subst-sym-leaf
  "Substitute a single symbol according to smap, preserving metadata."
  [smap expr]
  (let [replacement (get smap expr expr)]
    (if (and (not (identical? replacement expr))
             (symbol? replacement)
             (meta expr))
      (vary-meta replacement merge (meta expr))
      replacement)))

(defn subst-syms
  "Capture-avoiding symbol substitution — delegates to the unified
   `util/subst-syms` (generic over form/scope-info, so it correctly handles
   EVERY closed-core binder incl. all par variants — map2!/map-void!/scan/
   scan-exclusive/stencil!/butterfly! — plus letfn*/reify*/ftm and varargs `&`,
   all of which this pass's former hand-rolled version mis-handled or dropped
   into a capturing `:else`). `subst-sym-leaf` is passed as the leaf policy so
   use-site metadata is preserved onto the replacement (type-tag propagation)."
  [smap expr]
  (util/subst-syms smap expr subst-sym-leaf))

(defn subst-syms-safe
  "Like subst-syms but also rewrites devirtualized core array ops to
	dispatched raster.arrays versions."
  [smap expr]
  ;; Merge devirt->dispatch as base, smap overrides — then use
  ;; the scope-aware subst-syms which handles scoping correctly.
  (subst-syms (merge devirt->dispatch smap) expr))

(def ^:dynamic *param-env*
  "Function parameter types (symbol -> tag) seeding the inliner's type environment."
  nil)
