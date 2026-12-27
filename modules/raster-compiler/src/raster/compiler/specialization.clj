(ns raster.compiler.specialization
  "Resolve one deftm specialization and walk its source for compilation.
   Every compiler entry starts here: the walked body, parameters, parameter
   tags and the defining namespace of the selected method."
  (:require [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.dtype :as dtype]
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

(defn selected-method
  "The method that a compile of `f-var` takes now, or nil: `f-var` holds another
  function, has no method or several, or its function has no source."
  [f-var dtype]
  (let [method (try (or (resolve-deftm-var f-var dtype) f-var)
                    (catch clojure.lang.ExceptionInfo e
                      (when-not (= :ambiguous-deftm-overload (:reason (ex-data e))) (throw e))))]
    (when (and method (:raster.core/deftm (rcore/source-metadata method))) method)))

(defn infer-dtype
  "Infer dtype from a resolved deftm var's parameter tags — delegates to the
   shared effective-dtype rule (dtype/infer-dtype-from-tags) so all
   monomorphized walk seams agree."
  [resolved-var]
  (dtype/infer-dtype-from-tags (:raster.core/deftm-tags (rcore/source-metadata resolved-var))))

(defn walk-body-with-tc
  "Check and walk the source of a method, with its parameters, their dispatch
  tags and annotations, and the tag of its declared result or nil. Used at
  compilation time (compile-aot), when concrete types are known.
  Uses build-param-type-env — single source of truth for type-env."
  [body params tags annotations source-ns return-tag]
  (frontend/walk-source body params annotations
                        {:source-ns source-ns :tags tags :ret return-tag
                         :type-env (inf/build-param-type-env params tags annotations)}))

(defn get-walked-body [f-var & [dtype]]
  (let [resolved (or (resolve-deftm-var f-var dtype) f-var)
        m (rcore/source-metadata resolved)]
    (or (when-let [raw-body (or (:raster.core/deftm-source-body m)
                                (:raster.core/deftm-raw-body m))]
          (let [params (:raster.core/deftm-params m)
                tags (:raster.core/deftm-tags m)
                annotations (or (:raster.core/deftm-annotations m)
                                ;; Reconstruct annotations from tags for older deftm
                                (when tags (mapv (fn [t] (if (= t 'Object) nil t)) tags)))
                src-ns-sym (:raster.core/deftm-source-ns m)
                src-ns (when src-ns-sym (try (the-ns src-ns-sym) (catch Exception _ *ns*)))
                _ (when src-ns
                    (dispatch/check-lookups! src-ns (:raster.core/deftm-lookups m) (:name m)))
                ;; Available source is authoritative. A failed fresh walk is a compiler failure,
                ;; not permission to execute a stale definition-time body with older type facts.
                walked (walk-body-with-tc (vec raw-body) params tags annotations src-ns
                                          (:raster.core/return-tag m))]
            ;; SSA-normalize let* rebindings (seeded with the params) BEFORE the
            ;; pass pipeline: a rebinding like `x = (alloc-op x)` otherwise
            ;; conflates the op's input and freshly-allocated output buffer in
            ;; materialize/buffer analysis (the output alloc reuses `x`, so the
            ;; body's read of `x` hits the uninitialized output). Distinct names
            ;; remove the hazard; non-shadowing bindings are untouched.
            (when walked
              (let [param-syms (map #(if (symbol? %) (symbol (name %)) %) params)]
                (mapv #(util/uniquify-rebindings param-syms %) walked)))))
        ;; Without a source this is the pre-walked body.
        (rcore/ensure-walked-body! resolved)
        (throw (ex-info "Var has no deftm walked body or raw body" {:var f-var})))))

(defn get-params [f-var & [dtype]]
  (let [resolved (or (resolve-deftm-var f-var dtype) f-var)]
    (or (:raster.core/deftm-params (rcore/source-metadata resolved))
        (throw (ex-info "Var has no deftm params" {:var f-var})))))

(defn build-param-env
  "Build a {sym -> tag} type environment from deftm parameter tags.
  Maps each param symbol to its walker tag (e.g. 'doubles, 'double, 'longs).
  Falls back to nil (unknown) for params without tags."
  [f-var & [dtype]]
  (let [resolved (or (resolve-deftm-var f-var dtype) f-var)
        params (:raster.core/deftm-params (rcore/source-metadata resolved))
        tags   (:raster.core/deftm-tags (rcore/source-metadata resolved))]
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
        metadata (rcore/source-metadata resolved)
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
  (let [m (rcore/source-metadata resolved-var)
        ps (:raster.core/deftm-params m)
        anns (or (:raster.core/deftm-annotations m)
                 (when-let [tags (:raster.core/deftm-tags m)]
                   (mapv (fn [t] (if (= t 'Object) nil t)) tags)))]
    (when (and ps anns (= (count ps) (count anns)))
      (zipmap (map #(if (symbol? %) % (symbol (name %))) ps) anns))))
