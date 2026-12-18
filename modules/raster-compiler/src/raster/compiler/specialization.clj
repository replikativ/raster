(ns raster.compiler.specialization
  "Resolve one deftm specialization and walk its source for compilation.
   Every compiler entry starts here: the walked body, parameters, parameter
   tags and the defining namespace of the selected method."
  (:require [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.frontend :as frontend]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.util :as util]
            [raster.core :as rcore]))

(defn resolve-deftm-var
  "compile-aot's dispatch→impl resolution. Thin wrapper over the canonical
  raster.core/resolve-deftm-var: dtype-directed overload selection (monomorphizes
  parametric templates), throws on ambiguity, returns nil when f-var has no
  dispatch table."
  ([f-var] (resolve-deftm-var f-var nil))
  ([f-var dtype]
   (rcore/resolve-deftm-var f-var {:dtype dtype
                                   :ambiguity-hint "Specify :dtype to disambiguate."})))

(defn infer-dtype
  "Infer dtype from a resolved deftm var's parameter tags — delegates to the
   shared effective-dtype rule (dtype/infer-dtype-from-tags) so all
   monomorphized walk seams agree."
  [resolved-var]
  (dtype/infer-dtype-from-tags (:raster.core/deftm-tags (meta resolved-var))))

(defn walk-body-with-tc
  "Walk a deftm body with TC type inference. Used at compilation time
  (compile-aot, lazy JIT) when concrete types are known.
  Uses build-param-type-env — single source of truth for type-env.

  `element-dtype` (:float/:double, or nil) is the dtype this body is
  monomorphized to — threaded to the walker so CONTEXTUAL literal typing
  narrows untyped floating literals (e.g. a `0.0` loop-accumulator init in a
  float body → float, not double). ALL monomorphized walk seams must thread
  it: the definition-time specialization walk (core.clj parametric-specialize!)
  and the post-AD pe-rewalk (rewalk.clj) already do; omitting it HERE walked
  float bodies with double accumulator/loop tags that downstream passes then
  stamped onto loop* forms — silent double/float divergence inside one compile
  (the GPU emitters' `WARN loop-value-ctype` firings)."
  [body params tags annotations source-ns element-dtype]
  (frontend/walk-source body params annotations
                        {:label '<compile> :source-ns source-ns
                         :type-env (inf/build-param-type-env params tags annotations)
                         :element-dtype element-dtype}))

(defn get-walked-body [f-var & [dtype]]
  (let [resolved (or (resolve-deftm-var f-var dtype) f-var)
        m (meta resolved)]
    ;; Always re-walk with TC at compilation time for best type inference.
    ;; The definition-time walked body (without TC) is used for interpreted
    ;; dispatch; at compile-aot time we want TC binding tags.
    (or (when-let [raw-body (or (:raster.core/deftm-source-body m)
                                (:raster.core/deftm-raw-body m))]
          (let [params (:raster.core/deftm-params m)
                tags (:raster.core/deftm-tags m)
                annotations (or (:raster.core/deftm-annotations m)
                                ;; Reconstruct annotations from tags for older deftm
                                (when tags (mapv (fn [t] (if (= t 'Object) nil t)) tags)))
                src-ns-sym (:raster.core/deftm-source-ns m)
                src-ns (when src-ns-sym (try (the-ns src-ns-sym) (catch Exception _ *ns*)))
                ;; Element dtype of the body actually walked: the requested
                ;; dtype, else the RESOLVED var's own FP tags (a float
                ;; specialization resolved without an explicit :dtype is still
                ;; a float body). Same effective-dtype rule the pass pipeline
                ;; (pe-rewalk) applies to its re-walks of this body.
                element-dtype (or dtype (infer-dtype resolved))
                ;; Available source is authoritative. A failed fresh walk is a compiler failure,
                ;; not permission to execute a stale definition-time body with older type facts.
                walked (walk-body-with-tc (vec raw-body) params tags annotations src-ns element-dtype)]
            ;; SSA-normalize let* rebindings (seeded with the params) BEFORE the
            ;; pass pipeline: a rebinding like `x = (alloc-op x)` otherwise
            ;; conflates the op's input and freshly-allocated output buffer in
            ;; materialize/buffer analysis (the output alloc reuses `x`, so the
            ;; body's read of `x` hits the uninitialized output). Distinct names
            ;; remove the hazard; non-shadowing bindings are untouched.
            (when walked
              (let [param-syms (map #(if (symbol? %) (symbol (name %)) %) params)]
                (mapv #(util/uniquify-rebindings param-syms %) walked)))))
        ;; Legacy source-less metadata: use a pre-walked body only when no source was available.
        (:raster.core/deftm-walked-body-typed m)
        (:raster.core/deftm-walked-body m)
        (rcore/ensure-walked-body! resolved)
        (throw (ex-info "Var has no deftm walked body or raw body" {:var f-var})))))

(defn get-params [f-var & [dtype]]
  (let [resolved (or (resolve-deftm-var f-var dtype) f-var)]
    (or (:raster.core/deftm-params (meta resolved))
        (throw (ex-info "Var has no deftm params" {:var f-var})))))

(defn build-param-env
  "Build a {sym -> tag} type environment from deftm parameter tags.
  Maps each param symbol to its walker tag (e.g. 'doubles, 'double, 'longs).
  Falls back to nil (unknown) for params without tags."
  [f-var & [dtype]]
  (let [resolved (or (resolve-deftm-var f-var dtype) f-var)
        params (:raster.core/deftm-params (meta resolved))
        tags   (:raster.core/deftm-tags (meta resolved))]
    (when (and params tags (= (count params) (count tags)))
      (into {}
            (map (fn [p t]
                   [(with-meta (if (symbol? p) p (symbol (name p))) nil)
                    (symbol t)])
                 params tags)))))

(defn clean-params
  "Strip metadata (type hints) from param symbols for eval."
  [params]
  (vec (map #(with-meta (if (symbol? %) % (symbol (name %))) nil)
            params)))

(defn deftm-frontend-facts
  "Resolve one source specialization and retain its common frontend facts.
   Does not walk, schedule, emit or allocate. Parameter tags still come from
   deftm dispatch metadata; this is not another inference/type registry.
   Callers retain their own admission policy for a missing source namespace."
  [f-var requested-dtype]
  (let [resolved (or (resolve-deftm-var f-var requested-dtype) f-var)
        metadata (meta resolved)
        params (get-params resolved requested-dtype)
        parameters (clean-params params)
        param-env (build-param-env resolved requested-dtype)
        effective-dtype (or requested-dtype (infer-dtype resolved) :double)
        source-ns (or (some-> (:raster.core/deftm-source-ns metadata) find-ns)
                      (:ns metadata))]
    {:resolved-var resolved :params params :parameters parameters
     :param-env param-env
     :param-specs (mapv (fn [p] {:sym p :tag (get param-env p)}) parameters)
     :effective-dtype effective-dtype :source-ns source-ns
     :return-tag (:raster.core/return-tag metadata)}))

(defn param-annotations
  "Param annotations ({sym -> typedclojure annotation}), so the PE re-walk
   reconstructs the SAME type-env as walk-1 (array :element, (Fn ...) :fn-info)
   instead of a tag-only env that under-devirtualizes."
  [resolved-var]
  (let [m (meta resolved-var)
        ps (:raster.core/deftm-params m)
        anns (or (:raster.core/deftm-annotations m)
                 (when-let [tags (:raster.core/deftm-tags m)]
                   (mapv (fn [t] (if (= t 'Object) nil t)) tags)))]
    (when (and ps anns (= (count ps) (count anns)))
      (zipmap (map #(if (symbol? %) % (symbol (name %))) ps) anns))))
