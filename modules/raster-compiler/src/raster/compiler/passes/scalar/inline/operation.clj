(ns raster.compiler.passes.scalar.inline.operation
  "Replace a scalar operation kept as a call by the primitive body of its selected
   method.

   The shared passes keep a scalar operation that has a descriptor as a call
   (`callee/canonical-callee`), so that they and the native backends see the
   operation and not its body. A backend without an emitter for the descriptor
   calls the method through its typed interface and receives a boxed `Object`.
   A route whose backend has no such emitter runs this step after every shared
   pass. It reuses the inliner's body resolution, alpha conversion and
   call-by-value substitution. It changes no policy of the inliner itself.

   The Var whose walked body replaces a call is recorded as a definition input
   of the enclosing compilation (`method-entry/observe-definition-input!`), so
   `method-entry/call-with-definition-inputs` detects a redefinition before
   publication. The compiled code keeps the body it was compiled with."
  (:require [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.util :as util]
            [raster.compiler.passes.scalar.inline.callee :as callee]))

(defn primitive-expression?
  "True when `body` is a pure expression built only from `params`, literals and
   host scalar operations (`op/scalar-op?` that are not dispatch calls). An
   interface call, a binding, control flow or an effect is not primitive."
  [body params]
  (letfn [(primitive? [x]
            (cond
              (symbol? x) (contains? params x)
              (or (number? x) (boolean? x) (char? x) (nil? x)) true
              (seq? x) (let [head (first x)]
                         (and (symbol? head)
                              (op/scalar-op? head)
                              (not (op/undevirtualized-call? head))
                              (every? primitive? (rest x))))
              :else false))]
    (and (seq? body) (primitive? body) (not (util/effectful? body)))))

(defn- admit-primitive-body [{:keys [params body]}]
  (primitive-expression? body (set (map #(symbol (name %)) params))))

(def ^:private walked-body-keys
  [:raster.core/deftm-walked-body-typed :raster.core/deftm-walked-body])

(defn- observe-body-definition!
  "Record `v`, whose metadata `read` supplied the body, as a definition input.
   Throws a stale-input failure when the observed definition no longer carries
   the walked body that was read."
  [v read]
  (when (me/observe-definition-input! v (:ns (meta v))
                                      (symbol (str (ns-name (:ns (meta v)))) (str (:name (meta v)))))
    (let [observed (get-in @me/*emission-inputs* [:definition-proofs v :metadata])]
      (when-not (every? #(identical? (get read %) (get observed %)) walked-body-keys)
        (throw (ex-info "scalar operation definition changed while its body was read"
                        {:reason :stale-definition-proof-input :source v}))))))

(defn- operation-call
  "[implementation arguments] of a typed-interface call in walked or closed-core
   spelling, else nil."
  [x]
  (when (seq? x)
    (let [[head target method & more] x]
      (cond
        (and (= '.invk head) (some? target)) [target (drop 2 x)]
        (and (= '. head) (= 'invk method)) [target more]
        (and (= '. head) (nil? more) (seq? method) (= 'invk (first method)))
        [target (rest method)]))))

(defn- expand-call
  "The primitive body of the selected method of `implementation` applied to
   `arguments`, or nil when the callee is not a scalar operation or its body is
   not primitive. Arguments are evaluated once, in order, before the body."
  [implementation arguments call-meta]
  (when (and (qualified-symbol? implementation)
             (callee/canonical-callee implementation))
    (when-let [{:keys [params tags walked-body return-tag]}
               (let [read (volatile! nil)
                     resolved (callee/try-resolve-deftm
                               implementation nil
                               (fn [{:keys [metadata] :as candidate}]
                                 (vreset! read metadata)
                                 (admit-primitive-body candidate)))]
                 (when resolved
                   (observe-body-definition! (:var resolved) @read))
                 resolved)]
      (callee/check-inline-arity! implementation params arguments
                                  (cons implementation arguments))
      (let [params (mapv #(symbol (name %)) params)
            lifted (volatile! [])
            substitution (callee/argument-substitution params (vec arguments) tags {}
                                                       #(vswap! lifted conj %))
            body (binding [*ns* (the-ns (symbol (namespace implementation)))]
                   (mex/macroexpand-core
                    (callee/subst-syms substitution (first walked-body))))
            tag (or (:raster.type/tag (meta body)) (:raster.type/tag call-meta) return-tag)
            body (cond-> body tag (vary-meta assoc :raster.type/tag tag))]
        (if (seq @lifted)
          (with-meta (list 'let* (vec (mapcat identity @lifted)) body) (meta body))
          body)))))

(defn expand-scalar-operations
  "Replace every scalar operation call whose selected method has a primitive body
   by that body. Other calls stay calls. Returns {:form :stats}."
  [form]
  (let [expanded (volatile! 0)
        kept (volatile! 0)
        rewrite
        (fn rewrite [x]
          (cond
            (and (seq? x) (= 'quote (first x))) x
            (seq? x)
            (let [rebuilt (with-meta (apply list (map rewrite x)) (meta x))]
              (if-let [[implementation arguments] (operation-call rebuilt)]
                (if-let [body (expand-call implementation arguments (meta x))]
                  (do (vswap! expanded inc) body)
                  (do (when (and (qualified-symbol? implementation)
                                 (callee/canonical-callee implementation))
                        (vswap! kept inc))
                      rebuilt))
                rebuilt))
            (vector? x) (with-meta (mapv rewrite x) (meta x))
            (map? x) (with-meta (into {} (map (fn [[k v]] [(rewrite k) (rewrite v)])) x) (meta x))
            :else x))
        result (rewrite form)]
    {:form result
     :stats {:scalar-operations-expanded @expanded
             :scalar-operations-kept @kept}}))
