(ns raster.compiler.passes.scalar.binding-types
  "Binding type tags and statement contracts on let* programs. Tags come from
   parameter types and the inference environment; a statement binding carries the
   void contract of its initializer. Shared by the scalar route and the device
   pipeline."
  (:require [clojure.set :as set]
            [clojure.walk :as walk]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]))

(defn- tag-expr-types
  "Recursively attach :tag metadata to expressions whose type is inferrable.
   Tags let/let* forms (recurse into bindings), par forms (from init/buffer),
   and loop forms. Does not descend into opaque calls."
  [expr env]
  (cond
    (not (seq? expr)) (inf/mask-unknown-local expr env)
    ;; let/let*: tag binding symbols + recurse into init exprs and body
    (form/binding-form? expr)
    (let [[head bindings-vec & body] expr
          pairs (partition 2 bindings-vec)
          [new-env new-bindings]
          (reduce
           (fn [[env acc] [sym init-expr]]
             (let [tagged-init (tag-expr-types init-expr env)
                   tag (or (inf/hint-tag sym) (inf/infer-arg-tag tagged-init env))
                   tagged-sym (cond-> sym
                                tag (vary-meta assoc :tag tag :raster.type/tag tag)
                                (util/void-form? tagged-init)
                                (vary-meta assoc :raster.effect/effectful true))
                   new-env (assoc env sym tag)]
               [new-env (conj acc tagged-sym tagged-init)]))
           [env []]
           pairs)
          tagged-body (map #(tag-expr-types % new-env) body)
          r (apply list head (vec new-bindings) tagged-body)]
      ;; Preserve original form metadata (source locations, :raster.op/original)
      (if-let [m (meta expr)]
        (with-meta r m)
        r))
    ;; Other forms: tag the form itself if type is inferrable
    :else
    (let [tag (inf/infer-arg-tag expr env)]
      (if (and tag (not (:tag (meta expr))))
        (try (with-meta expr (assoc (or (meta expr) {}) :tag tag))
             (catch Exception _ expr))
        expr))))

(defn tag-binding-types
  "Walk a form and attach :tag metadata to binding symbols and expressions.
   Entry point that initializes the env from param-env."
  [form param-env]
  (tag-expr-types form (or param-env {})))

(defn carry-void-binding-contracts
  "Carry statement effects through binding forms nested inside opaque control.

   Type tagging deliberately does not descend into loop bodies, but the fixpoint census sees every
   nested binder. This pass attaches only the authoritative void contract of the immediate RHS;
   it performs no type inference and leaves value-producing expressions untouched."
  [form]
  (walk/postwalk
   (fn [expression]
     (if-not (form/binding-form? expression)
       expression
       (let [[head bindings & body] expression
             pairs (vec (partition 2 bindings))
             bindings
             (vec
              (mapcat
               (fn [position [symbol initializer]]
                 (let [later (concat (map second (subvec pairs (inc position))) body)
                       unused? (not (contains? (apply set/union #{}
                                                       (map util/free-syms later))
                                                symbol))
                       statement? (or (util/void-form? initializer)
                                      (and unused? (util/effect-loop-statement? initializer)))]
                   [(cond-> symbol
                      statement? (vary-meta assoc :raster.effect/effectful true))
                    initializer]))
               (range) pairs))]
         (with-meta (list* head bindings body) (meta expression)))))
   form))

(defn ensure-let*-result
  "Normalize a form to a let* so the flat-let* dialects accept it. A multi-form
   deftm body walks to a bare `do`, and a single-expression body (a `loop`, `if`,
   call, …) is also valid IR — but PE collapses the empty `(let* [] …)` wrapper
   pass-lower adds (pe.clj returns the bare body when all bindings are eliminated),
   leaving a non-let* top form that fails validation. Re-wrap here (post-PE, so it
   survives): `do` → effect-binding let*; any other non-binding form → bind the
   result to a gensym. The final emission (compile!) likewise wraps non-let* forms."
  [form]
  (let [norm (util/normalize-let-body form)]
    (if (form/binding-form? norm)
      norm
      (let [g (gensym "_ret_")] (list 'let* [g norm] g)))))
