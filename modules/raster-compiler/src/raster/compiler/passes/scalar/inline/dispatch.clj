(ns raster.compiler.passes.scalar.inline.dispatch
  "Late resolution of generic deftm calls whose argument tags are statically
   known, to their mangled implementations or typed `.invk` receivers."
  (:require [raster.compiler.core.types :as types]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]))

(defn- try-resolve-dispatch
  "Try to resolve a generic deftm call using arg types from env.
   Returns resolved form or nil."
  [expr env]
  (when (and (seq? expr) (symbol? (first expr)) (namespace (first expr))
             (not (.contains ^String (name (first expr)) "_m_")))
    (when-let [v (try (resolve (first expr)) (catch Exception _ nil))]
      (when-let [dt-atom (:raster.core/dispatch-table (meta v))]
        (let [dt @dt-atom
              args (rest expr)
              arg-tags (mapv #(inf/infer-arg-tag % env) args)
              entries (get dt (count args))]
          (when (seq entries)
            ;; Only resolve when ALL arg types are known and concrete
            (let [all-known? (every? some? arg-tags)
                  match (when all-known?
                          (or (first (filter (fn [e]
                                               (= (vec arg-tags) (vec (:tags e))))
                                             entries))
                              ;; No exact match — try parametric specialization for (All [T]) functions
                              (when (inf/try-parametric-specialize!
                                     (symbol (namespace (first expr)) (name (first expr))) arg-tags)
                                (let [new-entries (get @dt-atom (count args))]
                                  (first (filter (fn [e]
                                                   (= (vec arg-tags) (vec (:tags e))))
                                                 new-entries))))))]
              (when match
                (let [mn (str (types/mangle (symbol (name (first expr))) (:tags match)))
                      ms (symbol (str (:mangled-ns match)) mn)
                      ms-impl (symbol (str (:mangled-ns match)) (str mn "-impl"))]
                  ;; Emit .invk form for typed dispatch (like the walker does)
                  ;; This avoids IFn boxing — calls the typed interface directly
                  (when (try (resolve ms) (catch Exception _ nil))
                    (let [impl-v (try (resolve ms-impl) (catch Exception _ nil))
                          typed-iface (:typed-iface match)
                          ret-tag (:raster.core/return-tag
                                   (try (meta (resolve ms)) (catch Exception _ nil)))
                          primitive-ret? (contains? #{'double 'float 'long 'int 'boolean} ret-tag)
                          ;; Bytecode-compiled deftm IFn stubs throw — must use .invk.
                          ;; Exclude alloc ops: hoisting/buffer-fusion pattern-match on
                          ;; mangled alloc calls, not .invk forms.
                          bc-compiled? (when (and impl-v (not primitive-ret?)
                                                  (not (op/alloc-op? (first expr))))
                                         (try (not (fn? @(resolve ms-impl)))
                                              (catch Exception _ false)))]
                      (if (and impl-v typed-iface (or primitive-ret? bc-compiled?))
                        ;; Full devirtualization: .invk impl-sym with typed interface tag.
                        ;; Carry the semantic return type as :raster.type/tag on the node
                        ;; (the walker does the same) so backends that read it — e.g. the
                        ;; wasm emitter's element-type selection — don't default to i32.
                        (util/make-invk (vary-meta ms-impl assoc :tag typed-iface) args
                                        (cond-> (or (meta expr) {})
                                          ret-tag (assoc :raster.type/tag ret-tag)))
                        ;; Mangled call — still resolved, just not .invk
                        (let [r (cons ms args)]
                          (if-let [m (meta expr)] (with-meta r m) r))))))))))))))

(defn resolve-call-with-tags
  "Resolve ONE generic deftm call whose argument tags are all statically
  known — from `env` (sym → tag), symbol :raster.type/tag metadata, or
  literals (via inf/infer-arg-tag). Returns the devirtualized form (.invk
  or mangled call, result tag stamped) or nil when any arg tag is unknown
  or no signature matches — the caller keeps the symbolic form unchanged.

  Emission-time seam for raster.ad.templates, so AD backward calls
  devirtualize AT EMISSION when the primal tags suffice, deterministically
  on the first compile (see pipeline.clj's fixpoint-finalize hazard note)."
  [expr env]
  (try-resolve-dispatch expr env))

(defn- resolve-dispatch-walk
  "Recursively resolve generic deftm calls in an expression.
   Tracks types through let/loop bindings for inner resolution.
   Also resolves constant var references (e.g. raster.numeric/neg-inf)."
  [expr env]
  (cond
    ;; Resolve constant var references (plain values like neg-inf, pi)
    ;; Skip: functions, generic dispatch vars, deftm impl singletons
    (and (symbol? expr) (namespace expr) (not (contains? env expr)))
    (or (try (when-let [v (resolve expr)]
               (let [val @v]
                 (when (and (var? v)
                            (not (fn? val))
                            (not (:raster.core/generic-function (meta v)))
                            ;; Only resolve primitive constants (numbers, strings, etc.)
                            ;; Don't resolve Java objects (impl singletons, arrays, etc.)
                            (or (number? val) (string? val) (boolean? val) (nil? val)))
                   val)))
             (catch Exception _ nil))
        expr)
    ;; Vectors in value position (e.g. a binding init `[result pullback-fn]`,
    ;; where the pullback is a (fn* ...) closure carrying gelu's `c` constant):
    ;; recurse element-wise so dispatch resolution and constant folding reach
    ;; inside. Binding vectors of let*/loop*/dotimes/par are destructured by
    ;; their own branches above and never reach here; a vector arriving here is
    ;; always a data/value vector, so element-wise mapping is sound.
    (vector? expr)
    (let [r (mapv #(resolve-dispatch-walk % env) expr)]
      (if-let [m (meta expr)] (with-meta r m) r))
    (not (seq? expr)) (inf/mask-unknown-local expr env)
    ;; Loop/loop*: propagate init types for loop vars into body
    (contains? #{'loop 'loop*} (first expr))
    (let [[head bindings-vec & body] expr
          pairs (partition 2 bindings-vec)
          [loop-env new-bindings]
          (reduce (fn [[e bindings] [sym init]]
                    (let [resolved (resolve-dispatch-walk init e)
                          tag (or (inf/hint-tag sym) (inf/infer-arg-tag resolved e))]
                      [(assoc e sym tag) (conj bindings sym resolved)]))
                  [env []] pairs)
          new-body (map #(resolve-dispatch-walk % loop-env) body)]
      (let [r (apply list head new-bindings new-body)]
        (if-let [m (meta expr)] (with-meta r m) r)))
    ;; Let/let*: propagate binding types
    (contains? #{'let 'let*} (first expr))
    (let [[head bindings-vec & body] expr
          pairs (partition 2 bindings-vec)
          [let-env new-bindings]
          (reduce (fn [[e acc] [sym init]]
                    (let [resolved (resolve-dispatch-walk init e)
                          tag (or (inf/hint-tag sym) (inf/infer-arg-tag resolved e))]
                      [(assoc e sym tag)
                       (conj acc sym resolved)]))
                  [env []] pairs)
          new-body (map #(resolve-dispatch-walk % let-env) body)
          r (apply list head (vec new-bindings) new-body)]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; dotimes: propagate loop counter type (long) into body
    (= 'dotimes (first expr))
    (let [[_ [sym bound] & body] expr
          resolved-bound (resolve-dispatch-walk bound env)
          loop-env (assoc env sym 'long)
          new-body (map #(resolve-dispatch-walk % loop-env) body)
          r (apply list 'dotimes [sym resolved-bound] new-body)]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; par/pmap: (raster.par/pmap idx bound cast body) — idx is long
    (and (symbol? (first expr))
         (contains? #{'raster.par/pmap 'par/pmap} (first expr)))
    (let [[head idx bound cast & body-forms] expr
          par-env (assoc env idx 'long)
          resolved-bound (resolve-dispatch-walk bound env)
          new-body (map #(resolve-dispatch-walk % par-env) body-forms)
          r (apply list head idx resolved-bound cast new-body)]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; par/map!: (raster.par/map! out idx bound [:offset off] cast body) — idx is long
    (and (symbol? (first expr))
         (contains? #{'raster.par/map! 'par/map!} (first expr)))
    (let [args (rest expr)
          ;; Parse: out idx bound [:offset off] cast body
          ;; Find idx — second symbol after head
          [out idx bound & rest-args] args
          par-env (assoc env idx 'long)
          ;; Walk all non-idx/non-out arguments
          resolved-args (map #(resolve-dispatch-walk % par-env) rest-args)
          resolved-bound (resolve-dispatch-walk bound env)
          r (apply list (first expr) out idx resolved-bound resolved-args)]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; par/reduce: (raster.par/reduce acc init idx bound body) — acc type from init, idx is long
    (and (symbol? (first expr))
         (contains? #{'raster.par/reduce 'par/reduce} (first expr)))
    (let [[head acc init idx bound & body-forms] expr
          acc-tag (inf/infer-arg-tag init env)
          par-env (assoc env idx 'long acc acc-tag)
          resolved-init (resolve-dispatch-walk init env)
          resolved-bound (resolve-dispatch-walk bound env)
          new-body (map #(resolve-dispatch-walk % par-env) body-forms)
          r (apply list head acc resolved-init idx resolved-bound new-body)]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; product-reduce!: accumulators, segment indices, reduction index and region locals are scoped.
    (and (symbol? (first expr))
         (contains? #{'raster.par/product-reduce! 'par/product-reduce!} (first expr)))
    (let [[head outputs components segment-axes idx bound
           element-bindings element-results combine-parameters
           combine-bindings combine-results algebra] expr
          acc-env (reduce (fn [e [acc init _dtype]]
                            (assoc e acc (or (inf/hint-tag acc) (inf/infer-arg-tag init env))))
                          env components)
          index-env (into (assoc acc-env idx 'long) (map (fn [[segment _]] [segment 'long]) segment-axes))
          [element-env element-bindings']
          (reduce (fn [[e bindings] [sym init]]
                    (let [resolved (resolve-dispatch-walk init e)
                          tag (or (inf/hint-tag sym) (inf/infer-arg-tag resolved e))]
                      [(assoc e sym tag) (conj bindings sym resolved)]))
                  [index-env []] (partition 2 element-bindings))
          combine-env (reduce (fn [e [[left right] [acc _ _]]]
                                (let [tag (inf/infer-arg-tag acc acc-env)]
                                  (assoc e left tag right tag)))
                              env (map vector combine-parameters components))
          [combine-result-env combine-bindings']
          (reduce (fn [[e bindings] [sym init]]
                    (let [resolved (resolve-dispatch-walk init e)
                          tag (or (inf/hint-tag sym) (inf/infer-arg-tag resolved e))]
                      [(assoc e sym tag) (conj bindings sym resolved)]))
                  [combine-env []] (partition 2 combine-bindings))
          r (list head outputs
                  (mapv (fn [[acc init dtype]]
                          [acc (resolve-dispatch-walk init env) dtype]) components)
                  (mapv (fn [[segment segment-bound]]
                          [segment (resolve-dispatch-walk segment-bound env)]) segment-axes)
                  idx (resolve-dispatch-walk bound env)
                  (vec element-bindings')
                  (mapv #(resolve-dispatch-walk % element-env) element-results)
                  combine-parameters
                  (vec combine-bindings')
                  (mapv #(resolve-dispatch-walk % combine-result-env) combine-results)
                  algebra)]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; segmented-fold-map!: each ordered accumulator is visible to later folds and the final map.
    (and (symbol? (first expr))
         (contains? #{'raster.par/segmented-fold-map! 'par/segmented-fold-map!} (first expr)))
    (let [[head outputs segment-axes idx map-extent folds map-results] expr
          index-env (into (assoc env idx 'long)
                          (map (fn [[segment _]] [segment 'long]) segment-axes))
          [fold-env folds']
          (reduce (fn [[current result] [acc init dtype extent step schedule-request]]
                    (let [init' (resolve-dispatch-walk init current)
                          tag (or (case dtype
                                    :float 'float :double 'double :int 'int :long 'long nil)
                                  (inf/infer-arg-tag init' current))
                          step-env (cond-> current tag (assoc acc tag))]
                      [(cond-> current tag (assoc acc tag))
                       (conj result
                             (cond-> [acc init' dtype
                                      (resolve-dispatch-walk extent current)
                                      (resolve-dispatch-walk step step-env)]
                               schedule-request (conj schedule-request)))]))
                  [index-env []] folds)
          r (list head outputs
                  (mapv (fn [[segment bound]]
                          [segment (resolve-dispatch-walk bound env)])
                        segment-axes)
                  idx (resolve-dispatch-walk map-extent env) (vec folds')
                  (mapv #(resolve-dispatch-walk % fold-env) map-results))]
      (if-let [m (meta expr)] (with-meta r m) r))
    ;; Qualified symbol call: try dispatch resolution then recurse into args
    (and (symbol? (first expr)) (namespace (first expr)))
    (let [;; First recurse into args so nested calls get resolved
          walked-args (map #(resolve-dispatch-walk % env) (rest expr))
          walked-expr (let [r (apply list (first expr) walked-args)]
                        (if-let [m (meta expr)] (with-meta r m) r))]
      ;; Then try dispatch resolution on the form with resolved args
      (or (try-resolve-dispatch walked-expr env)
          walked-expr))
    :else (let [r (map #(resolve-dispatch-walk % env) expr)]
            (if (= (seq r) (seq expr))
              expr
              (let [new-form (apply list r)]
                (if-let [m (meta expr)] (with-meta new-form m) new-form))))))

(defn resolve-generic-deftm-calls
  "Resolve all generic deftm dispatch calls in a flat let* to mangled
   implementations. Infers argument types from the binding context
   and optional param-env (function parameter types).
   Late pipeline step — no AD template concerns at this point."
  ([form] (resolve-generic-deftm-calls form {}))
  ([form param-env]
   (if-not (form/binding-form? form)
     form
     (let [[head bindings-vec & body] form
           pairs (vec (partition 2 bindings-vec))
          ;; Build type env incrementally from bindings, seeded with params
           [env new-pairs]
           (reduce (fn [[env acc] [sym expr]]
                     (let [resolved (resolve-dispatch-walk expr env)
                           tag (or (inf/hint-tag sym)
                                   (inf/infer-arg-tag resolved env))
                          ;; Stamp inferred tag on binding symbol so downstream
                          ;; passes (closure extraction, bytecode) see it
                           sym (if (and tag (not (:tag (meta sym))))
                                 (vary-meta sym assoc :tag tag :raster.type/tag tag)
                                 sym)]
                       [(assoc env sym tag)
                        (conj acc [sym resolved])]))
                   [(or param-env {}) []] pairs)
           new-body (map #(resolve-dispatch-walk % env) body)
           r (list* head (vec (mapcat identity new-pairs)) new-body)]
       (if-let [m (meta form)] (with-meta r m) r)))))
