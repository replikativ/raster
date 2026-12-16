(ns raster.compiler.core.model
  "Structured deftm expansion shared by the CPU frontend and training.
  Preserve raster.params metadata for downstream consumers."
  (:require [raster.compiler.core.params-flatten :as pf]
            [raster.compiler.core.types :as types]))

;; Model-metadata registry (avoids the 64KB-method limit)
;; ----------------------------------------------------------------------
;; A defmodel's structured metadata (treedefs, original-args, annotations,
;; containers) can be very large for big models (e.g. a 3-layer/16-dim GSDM has
;; 66 flat leaves). Splicing it as a quoted LITERAL into the expansion makes
;; stock Clojure compile a giant constructor method that overflows the JVM 64KB
;; per-method bytecode limit (it surfaces as "Method code too large!" when
;; compiling the synthesized `(alter-meta! ...)` form). Mirroring deftm's
;; walked-body-registry approach, we store the blob in a runtime atom at
;; macro-expansion time and look it up by a string key — so NO large literal is
;; ever compiled into a method.
(defonce ^:private model-meta-registry (atom {}))

(defn model-meta-for
  "Retrieve stored defmodel metadata by registry key (set at macroexpansion)."
  [key]
  (get @model-meta-registry key))

;; ----------------------------------------------------------------------
;; Adapter: structured args -> flat args
;; ----------------------------------------------------------------------

(defn compile-flatten-wrapper
  "Build a *fixed-arity* wrapper around inner-fn that splices each tree arg
  into per-leaf positional args via the callee's treedef. Generated via eval
  once per defmodel / compile-aot call — eliminates the per-call rest-args
  seq, transient loop, spec walk, and apply that the older runtime adapter
  performed.

  Validates that:
    - the runtime tree shape matches the spec (HVec lengths, HMap keys);
    - no two leaves of the same tree share JVM identity (naked weight tying)."
  [inner-fn original-args treedefs]
  (let [user-syms (mapv (fn [arg] (gensym (str (name arg) "_"))) original-args)
        validations
        (vec (for [[arg sym] (map vector original-args user-syms)
                   :when (get treedefs arg)]
               (let [td (get treedefs arg)]
                 `(do
                    (raster.compiler.core.params-flatten/assert-tree-shape!
                     '~(:spec td) ~sym)
                    (raster.compiler.core.params-flatten/assert-no-identity-collisions!
                     '~(:spec td) ~sym)))))
        flat-args (vec (mapcat (fn [arg sym]
                                 (if-let [td (get treedefs arg)]
                                   (mapv (fn [{:keys [path]}]
                                           (pf/access-expr-for-path sym path))
                                         (:leaves td))
                                   [sym]))
                               original-args
                               user-syms))
        ;; Use direct positional invocation when flat arity ≤ 20
        ;; (Clojure's positional-arg limit), else fall back to apply.
        ;; inner-fn-sym must be the SAME symbol the surrounding (fn [<sym>] …)
        ;; binds — we use an explicit gensym, not auto-gensyms (which differ
        ;; across separate syntax-quote scopes).
        inner-fn-sym (gensym "inner_fn_")
        call-form (if (<= (count flat-args) 20)
                    (cons inner-fn-sym flat-args)
                    (list 'apply inner-fn-sym (vec flat-args)))
        builder (eval (list 'fn [inner-fn-sym]
                            (list 'fn (vec user-syms)
                                  (cons 'do (concat validations [call-form])))))]
    (builder inner-fn)))

;; ----------------------------------------------------------------------
(defn expand-model [fn-name args]
  (let [[param-vec & forms] args
        [ret body] (if (= :- (first forms))
                     [(second forms) (drop 2 forms)]
                     [(types/meta-type-annotation param-vec) forms])
        {params :params anns :annotations} (types/parse-typed-params param-vec)
        reserved (set (filter symbol? params))
        public-args (mapv (fn [index parameter]
                            (if (symbol? parameter) parameter
                                (loop [label (symbol (str "arg" index))]
                                  (if (contains? reserved label)
                                    (recur (symbol (str label "_"))) label))))
                          (range) params)
        normalized (pf/normalize-parameter-bindings
                    params anns (if (= 1 (count body)) (first body) (cons 'do body)))
        params (:params normalized)
        prepared (pf/prepare-deftm params anns (:body normalized))
        treedefs    (:treedefs prepared)
        ;; The loss stays POSITIONAL — its leaf params are flattened by
        ;; prepare-deftm. (Containerization happens only at the top-level train
        ;; step, in compile-train-step, where the leaves would otherwise overflow
        ;; the JVM arg limit.)
        flat-params (:params prepared)
        flat-anns   (:annotations prepared)
        flat-body   (pf/elide-destructuring-aliases (:body prepared) normalized)
        flat-name   (symbol (str fn-name "--flat"))
        flat-param-vec (vec (mapcat (fn [p ann]
                                      (if ann [p :- ann] [p]))
                                    flat-params flat-anns))
        ;; Stash the (potentially huge) structured metadata in the runtime
        ;; registry at macro-expansion time so the emitted code only references
        ;; it by a small string key — never compiling it as an inline literal,
        ;; which would overflow the JVM 64KB per-method limit for large models.
        reg-key     (str *ns* "/" fn-name)
        _           (swap! model-meta-registry assoc reg-key
                           {:treedefs       treedefs
                            :original-args  params
                            :arg-annotations anns
                            :ret-type       ret})]
    `(do
       ;; Inner flat-arg deftm — what the compiler sees
       (raster.core/deftm ~flat-name ~flat-param-vec
         ~@(when ret [:- ret])
         ~flat-body)

       ;; User-facing var: wraps the flat deftm with a flatten-shim. The big
       ;; structured args are pulled from the registry at runtime (no literals).
       (let [mm# (model-meta-for ~reg-key)]
         (def ~(vary-meta fn-name assoc :raster.params/flat-var (list 'var flat-name))
           (compile-flatten-wrapper @(var ~flat-name)
                                      (:original-args mm#)
                                      (:treedefs mm#)))
         (alter-meta! (var ~fn-name) assoc
                      :raster.params/public-args '~public-args
                      :raster.params/treedefs       (:treedefs mm#)
                      :raster.params/flat-var       (var ~flat-name)
                      :raster.params/original-args  (:original-args mm#)
                      :raster.params/arg-annotations (:arg-annotations mm#)
                      :raster.params/ret-type       (:ret-type mm#)))
       (var ~fn-name))))
