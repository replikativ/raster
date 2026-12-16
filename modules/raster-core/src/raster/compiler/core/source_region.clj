(ns raster.compiler.core.source-region
  "Recognize binding-free regions of retained deftm source. No macro expansion,
  evaluation or method selection. Unsupported source stays with the full frontend."
  (:require [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.resolved :as resolved]
            [raster.compiler.core.typed-macros :as macros]))

(defn- observe [source-ns head registry]
  (let [v (try (ns-resolve source-ns head) (catch ClassNotFoundException _ nil))
        m (meta v)
        table (:raster.core/dispatch-table m)]
    (when (and (var? v) (bound? v) (not (:macro m)) (not (:dynamic m))
               (or (and (instance? clojure.lang.Atom table) (not (:inline m)))
                   (and (= (:ns m) (find-ns 'clojure.core)) (fn? (var-get v))))
               (not (contains? registry (if (namespace head) (symbol v) head))))
      (assoc (me/emission-definition-snapshot v)
             :lookups #{[source-ns head]} :methods (some-> table deref)))))

(defn current?
  "A plan is reusable only under the original lookup, root and method set.
  In-place method registration can leave the generic Var unchanged."
  [{:keys [registry sites region owner]}]
  (and region (or (nil? owner) (me/var-snapshot-current? owner))
       (identical? registry @macros/typed-macros)
       (every? (fn [[_ snapshot]]
                 (and (me/var-snapshot-current? snapshot)
                      (identical? (:methods snapshot)
                                  (some-> snapshot :metadata :raster.core/dispatch-table deref))))
               sites)))

(defn prepare
  "Translate a single ordinary expression to ordered calls and tail branches.
  Parameters are lexical, including when shadowing a generic. Return nil on
  any unsupported form, including a form in a dead branch."
  [params body source-ns]
  (when (and (= 1 (count body)) (every? simple-symbol? params)
             (= (count params) (count (set params))))
    (let [ids (vec (range (count params)))
          env (zipmap params ids)
          registry @macros/typed-macros
          sites (volatile! {})
          next-id (volatile! (dec (count ids)))]
      (letfn [(bind-op [bindings op]
                (let [id (vswap! next-id inc)]
                  (vswap! bindings conj [id op])
                  id))
              (expr [form bindings]
                (cond
                  (symbol? form) (env form)
                  (resolved/scalar-literal? form) (bind-op bindings [:const form])
                  (and (seq? form) (symbol? (first form))
                       (not (contains? env (first form)))
                       (not (special-symbol? (first form))))
                  (let [head (first form)
                        site (keyword head)]
                    (when-let [entry (or (get @sites site) (observe source-ns head registry))]
                      (vswap! sites assoc site entry)
                      (let [args (mapv #(expr % bindings) (rest form))]
                        (when (every? some? args)
                          (bind-op bindings [:call site args])))))))
              (block [form]
                (let [bindings (volatile! [])]
                  (if (and (seq? form) (= 'if (first form)) (= 4 (count form)))
                    (when-let [test (expr (second form) bindings)]
                      (when-let [yes (block (nth form 2))]
                        (when-let [no (block (nth form 3))]
                          {:bindings @bindings :exit [:if test yes no]})))
                    (when-let [id (expr form bindings)]
                      {:bindings @bindings :exit [:return id]}))))]
        (when-let [b (block (first body))]
          (let [region {:params ids :body b}]
            (resolved/validate! region)
            {:region region :sites @sites :registry registry}))))))

(defn prepare-method
  "Capture a previously selected backing deftm Var for reference execution.
  The caller selects the overload. A changed owner requires fresh preparation."
  [v]
  (when (and (var? v) (bound? v))
    (let [{:keys [metadata] :as owner} (me/emission-definition-snapshot v)
          scope (:ns metadata)]
      (when (and (:raster.core/deftm metadata)
                 (= (ns-name scope) (:raster.core/deftm-source-ns metadata)))
        (when-let [plan (prepare (:raster.core/deftm-params metadata)
                                 (:raster.core/deftm-source-body metadata) scope)]
          (assoc plan :owner owner))))))

(defn interpret [plan args]
  (when-not (current? plan)
    (throw (ex-info "Resolved source dependencies changed" {:reason :stale-source-region})))
  (resolved/interpret (:region plan) (update-vals (:sites plan) :var) args))
