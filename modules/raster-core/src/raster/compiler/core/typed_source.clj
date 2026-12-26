(ns raster.compiler.core.typed-source
  "The source that a typed program stands for: that of its method, expanded to
  the closed core, with every conversion written out."
  (:require [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-forms :as forms]
            [raster.compiler.core.typed-nodes :as nodes]))

(declare emit)

(defn- same
  "`out` as a list with the metadata of the form of a node."
  [{:keys [form]} out]
  (with-meta (apply list out) (meta form)))

(defn- body-forms
  "The forms of a body, which the analyzer holds in one `do`."
  [{:keys [op body? statements ret] :as node}]
  (if (and (= :do op) body?) (mapv emit (concat statements [ret])) [(emit node)]))

(defn- bindings-form [bindings] (into [] (mapcat (juxt :form (comp emit :init))) bindings))

(defn- arities-form
  "`arities` of the source, each with the body of its checked method. `before`
  is what stands in front of the body."
  [arities before methods]
  (map (fn [arity {:keys [body]}] (with-meta (concat (take before arity) (body-forms body)) (meta arity))) arities methods))

(defn- function-form [{[head & more] :form :keys [methods] :as node}]
  (let [[self arities] (split-with symbol? more)]
    (same node (concat [head] self
                       (if (vector? (first arities))
                         (first (arities-form [arities] 1 methods))
                         (arities-form arities 1 methods))))))

(defn- case-form [{:keys [form test default thens] :as node}]
  (let [[head _ shift mask _ clauses & more] form
        arms (map (fn [[k [constant]] {:keys [then]}] [k [constant (emit then)]]) clauses thens)]
    (same node (list* head (emit test) shift mask (emit default) (into (empty clauses) arms) more))))

(defn- try-form [{:keys [body catches finally] :as node}]
  (same node (concat ['try] (body-forms body)
                     (map (fn [{[head c e] :form :keys [body] :as clause}] (same clause (list* head c e (body-forms body))))
                          catches)
                     (when finally [(cons 'finally (body-forms finally))]))))

(defn- host-form
  "A call of a host member or a constructor, in the syntax it was written in."
  [{:keys [op target args] ::expansion/keys [written] :as node}]
  (let [[head receiver member] (or written (:form node))
        args (map emit args)]
    (cond (and written (or (= :new op) (not (.startsWith (name head) ".")))) (cons head args)
          written (list* head (emit target) args)
          (= :new op) (list* head receiver args)
          (seq? member) (list head (emit target) (with-meta (cons (first member) args) (meta member)))
          :else (list* head (emit target) member args))))

(defn- scope-bodies [{:keys [bodies methods]}]
  (if methods (body-forms (:body (first methods))) (mapv emit bodies)))

(defn- kept-form [{:keys [scopes outer rebuild] ::forms/keys [element] :as node}]
  (let [out (rebuild (mapv scope-bodies scopes) (mapv emit outer))]
    (cond element (vary-meta out assoc :raster.type/element element)
          (contains? node ::forms/element) (vary-meta out dissoc :raster.type/element)
          :else out)))

(defn- with-metadata
  "A collection or function whose metadata is an expression."
  [{:keys [expr meta]}]
  (let [out (emit expr), metadata (emit meta)]
    (if (and (map? metadata) (instance? clojure.lang.IObj out) (= (coll? (:form expr)) (coll? out))
             (= (seq? (:form expr)) (seq? out)))
      (with-meta out metadata)
      (list 'clojure.core/with-meta out metadata))))

(defn- emit [{:keys [op form args] :as node}]
  (case op
    ::nodes/convert (list (rule/converter (:carrier node)) (emit (:expr node)))
    ::expansion/kept (kept-form node)
    :const (cond (::nodes/at node) (:val node)
                 (class? form) (symbol (.getName ^Class form))
                 :else form)
    (:local :var :the-var :quote :maybe-class :maybe-host-form ::expansion/as-written) form
    :do (same node (cons 'do (concat (map emit (:statements node)) [(emit (:ret node))])))
    (:let :loop :letfn) (same node (list* (first form) (bindings-form (:bindings node)) (body-forms (:body node))))
    :recur (same node (cons 'recur (map emit (:exprs node))))
    :if (same node (concat ['if (emit (:test node)) (emit (:then node))] (when (= 4 (count form)) [(emit (:else node))])))
    :case (case-form node)
    :try (try-form node)
    :fn (function-form node)
    :reify (same node (concat (take 2 form) (arities-form (drop 2 form) 2 (:methods node))))
    :invoke (same node (cons (emit (:fn node)) (map emit args)))
    (:host-call :host-field :host-interop :new) (same node (host-form node))
    :set! (same node (list 'set! (emit (:target node)) (emit (:val node))))
    :throw (same node (list 'throw (emit (:exception node))))
    (:monitor-enter :monitor-exit) (same node (list (first form) (emit (:target node))))
    :with-meta (with-metadata node)
    ;; `emit-form` of the analyzer orders the entries of a map anew and drops
    ;; equal elements of a set.
    (:vector :set) (mex/rebuild-collection form (mapv emit (:items node)))
    :map (mex/rebuild-collection form (interleave (map emit (:keys node)) (map emit (:vals node))))
    (throw (ex-info "No source for a node of a typed program" {:reason :raster/bug :op op :form form}))))

(defn source
  "The body of a checked program as its source forms."
  [{:keys [ast]}]
  (body-forms (:body (first (:methods ast)))))
