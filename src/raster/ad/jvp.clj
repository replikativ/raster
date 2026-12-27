(ns raster.ad.jvp
  "Forward-mode AD via source transform — the JVP fold (framework §13,
  Option A, phase A2).

  A SIBLING of the reverse engine's forward-pass: one pure reduce over the
  ANF bindings of the shared-prepped body (raster.ad.reverse/ad-prepare —
  the SAME lower-composites → materialize → hoist pipeline the reverse path
  uses), threading a tangent environment {primal-sym → tangent-sym}. Each
  active binding gets a PAIRED tangent binding emitted from the op's
  :jvp-fn — the forward contraction DERIVED from the one rule source
  (raster.ad.templates :structure / :grads-fn facets, §13 A1). No tape, no
  reversal: structurally simpler than reverse.

  Separate ns by design: reverse.clj is already 3000 lines and slated for
  decomposition; jvp only consumes reverse's shared pieces (ad-prepare,
  resolve-deftm-var, grad-acc as the ⊕ kernel).

  Double-carry par/scan and par/reduce, pure typed ordered counted recurrences,
  and pure maps into fresh buffers have forward rules. Other active loop/SOAC
  forms still fail loud."
  (:require [raster.ad.reverse :as rev]
            [raster.ad.templates :as tmpl]
            [raster.ad.tangent :as tangent]
            [raster.ad.purity :as purity]
            [raster.ad.reverse.normalize :as anf]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.util :as util]
            [raster.compiler.core.op-descriptor :as opdesc]
            [raster.compiler.core.value-completion :as completion]
            [raster.compiler.ir.form :as form]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.compiler.passes.parallel.patterns :as patterns]
            [raster.core :as rcore]
            [clojure.string :as string]
            [clojure.walk :as walk]
            ;; Kernel namespaces the derived rules emit calls into:
            [raster.par]      ;; dot-product — the scalar-loss frule contraction
            [raster.arrays])) ;; zeros-like/alength — typed zero tangents

;; ================================================================
;; Gensym
;; ================================================================

(def ^:private jvp-counter (atom 0))

(defn- jvp-gensym
  "Unique symbol for JVP-generated code. Optional type-tag stamps
  :raster.type/tag so downstream dispatch/devirtualization reads types
  without re-inference (the tag-carrying-emission hazard, §13 A2)."
  ([prefix] (symbol (str prefix "__jvp" (swap! jvp-counter inc))))
  ([prefix type-tag]
   (cond-> (symbol (str prefix "__jvp" (swap! jvp-counter inc)))
     (some? type-tag) (vary-meta assoc :raster.type/tag type-tag))))

;; ================================================================
;; The jvp-fold
;; ================================================================

(defn- extract-let-parts
  "Bindings + body of a prepared walked form (bare forms → no bindings)."
  [form]
  (if (and (seq? form) (symbol? (first form)) (#{'let 'let*} (first form)))
    [(second form) (nnext form)]
    [[] [form]]))

(defn- any-active?
  "Does `form` lexically reference any symbol with a tangent in tenv?
  Binder knowledge comes from the compiler's canonical scope grammar."
  [tenv form]
  (binding [util/*shadowing-locals* (into util/*shadowing-locals* (keys tenv))]
    (boolean (some #(contains? tenv %) (util/free-syms form)))))

(defn- branch-tangent-zero
  "Typed zero tangent for the INACTIVE branch of an if (tangent protocol):
  tagged branch syms get a static typed zero; untagged fall back to the
  runtime zero-like on the primal (dynamically-typed Π — cannot mis-shape)."
  [branch]
  (let [btag (when (symbol? branch) (:raster.type/tag (meta branch)))]
    (if (some? btag)
      (tangent/zero-expr btag (list 'raster.arrays/alength branch))
      (list 'raster.ad.tangent/zero-like branch))))

(def ^:private shape-read-heads
  "Shape/length reads: integer-valued, no tangent space — an active array
  reaching them is a shape REFERENCE, not a differentiable dependence."
  '#{raster.arrays/alength clojure.core/alength alength})

(def ^:private opaque-forward-scopes
  "These bind local values or carry closure state. A free-variable scan of their
   enclosing ANF binding cannot prove that a tangent is inactive: reverse AD's
   loop tape may contain pullback closures that capture an active parameter."
  '#{loop loop* dotimes raster.par/map! raster.par/reduce raster.par/scan})

(def ^:private unsupported-forward-heads
  "Differentiable-in-reverse forms with NO forward fold yet (follow-up):
  fail loud when they carry an active value, never silently drop a tangent."
  (into opaque-forward-scopes
        '#{fn* do case case* try letfn letfn* new monitor-enter monitor-exit}))

(defn- reject-unlinearized-hvp-scopes!
  "The gradient program can hide active values inside loop-tape pullback
   closures. Until those scopes have forward rules, HVP cannot establish that
   a zero tangent is valid merely because the outer binding appears inactive."
  [bindings]
  (when-let [form (some (fn [form]
                         (when (and (seq? form)
                                    (contains? opaque-forward-scopes (first form)))
                           form))
                       (tree-seq coll? seq bindings))]
    (throw (ex-info
            (str "hvp: forward linearization of `" (first form)
                 "` is not implemented; its pullback may capture active values")
            {:reason :hvp-unlinearized-scope
             :form-head (first form)
             :form form}))))

(defn- fold-call
  "Emit the paired tangent bindings for one active :call binding.
  Returns [tenv' extra-bindings]."
  [tenv sym init tag]
  (let [{op :operation args :arguments lexical :lexical-callee implementation :implementation-op}
        (opdesc/call-description init)
        args (cond->> args (symbol? implementation) (rev/carried-arguments implementation))
        tangent-args (mapv #(when (symbol? %) (get tenv %)) args)]
    (if-let [jf (tmpl/op-jvp-fn op)]
      (let [ctx {:bindings [] :gensym-fn jvp-gensym}
            [ctx' t-sym] (jf ctx args tangent-args sym jvp-gensym)
            ;; tangent carries exactly its primal's tag (tangent protocol)
            t-use (cond-> t-sym (some? tag) (vary-meta assoc :raster.type/tag tag))]
        [(assoc tenv sym t-use) (:bindings ctx')])
      (let [[template canonical] (or (tmpl/resolve-template op) [nil op])]
        (throw (ex-info
                (if template
                  (str "jvp: op `" canonical "` has a reverse template but no "
                       ":jvp-fn / :structure facet — hand frule pending (§13 A3). "
                       "Tag its Jacobian structure in raster.ad.templates/op-structures "
                       "or register an explicit :jvp-fn.")
                  (str "jvp: no AD rule for op `" (or lexical op) "` (bound to `" sym
                       "`) with active tangent inputs — un-templated deftm calls "
                       "should have been inlined by ad-prepare."))
                {:reason (if lexical :ad-active-lexical-callee :ad-missing-jvp-rule)
                 :callee lexical
                 :op op :canonical canonical :sym sym
                 :active-args (filterv identity tangent-args)}))))))

(declare jvp-fold)

(defn- alias-tangent
  "A binding masks its old tangent even when its initializer is inactive.
   Read before masking so a self-alias keeps its incoming tangent."
  [tenv sym source]
  (let [tangent (get tenv source)]
    (cond-> (dissoc tenv sym)
      (some? tangent) (assoc sym tangent))))

(defn- linearize-region
  "Keep primal and tangent work in one lexical region and evaluate it once."
  [expression tenv]
  (let [[bindings body] (extract-let-parts (util/alpha-convert expression))
        [normalized result] (anf/normalize-for-ad bindings body jvp-gensym)
        {linear-bindings :bindings local-tenv :tenv} (jvp-fold normalized tenv)]
    (list 'let* (vec linear-bindings)
          [result (or (get local-tenv result) (branch-tangent-zero result))])))

(defn- fresh-map-output?
  "A map! tangent may shadow only a private, zero-initialized allocation.
  Reject aliases and buffers with earlier uses: their prior contents could
  contribute to the result even when the map writes fewer than all elements."
  [prior-bindings out]
  (let [pairs (vec (partition 2 prior-bindings))
        alloc-idx (first (keep-indexed
                          (fn [i [s init]]
                            (when (= s out) i)) pairs))]
    (and (some? alloc-idx)
         (let [[_ init] (nth pairs alloc-idx)]
           (and (seq? init)
                (symbol? (first init))
                (= :zero (opdesc/allocation-initialization (first init)))
                (contains? '#{doubles floats (Array double) (Array float)}
                           (:raster.type/tag (meta out)))))
         (not-any? (fn [[_ init]]
                     (some #{out} (tree-seq coll? seq init)))
                   (subvec pairs (inc alloc-idx))))))

(defn- pure-map-step?
  "Ask shared effect analysis about the concrete implementation being replayed.
   A derivative rule or recorded source name is not a purity certificate."
  [body]
  (let [semantic-body
        (walk/postwalk
         (fn [form]
           (if (and (seq? form) (= '.invk (first form)))
             (let [{implementation :implementation-op args :arguments}
                   (opdesc/call-description form)]
               (if (and (symbol? implementation) (var? (resolve implementation)))
                 (with-meta (cons implementation args) (meta form))
                 form))
             form))
         body)]
    (effects/removable-expr? semantic-body)))

(defn- fold-fresh-map!
  "Linearize a pure indexed map into a freshly allocated buffer. The primal
  map has already run; the tangent map evaluates the same scalar step with
  tangent inputs, writing to an independent zero-initialized shadow."
  [tenv sym map-form tag]
  (let [[_ out idx bound & tail] map-form
        [cast body] (when (= 2 (count tail)) tail)]
    (rev/assert-map-store-callee! map-form true)
    (when-not (and (= 2 (count tail)) (symbol? out) (symbol? idx)
                   (pure-map-step? body)
                   (not (some #{out} (tree-seq coll? seq body))))
      (throw (ex-info "jvp: map! needs a floating cast, pure body and non-self-reading output"
                      {:reason :jvp-map-unverified-step :form map-form})))
    (let [[step-bindings step-result]
          (anf/normalize-for-ad [] [body] jvp-gensym)
          {:keys [bindings] step-tenv :tenv}
          (jvp-fold step-bindings (dissoc tenv idx))
          dstep (or (get step-tenv step-result)
                    (branch-tangent-zero step-result))
          dout (jvp-gensym (str "d_" (name out))
                            (or (:raster.type/tag (meta out)) tag))
          map-result (jvp-gensym (str "d_" (name sym)) tag)
          tangent-body (list 'let* (vec bindings) dstep)]
      [dout map-result
       [dout (list 'raster.arrays/zeros-like out
                   (list 'raster.arrays/alength out))
        map-result (list 'raster.par/map! dout idx bound cast tangent-body)]])))

(defn- in-carrier
  "The tangent value `x` of a carry at `carrier`, converted unless it has it."
  [x carrier]
  (if (= carrier (:raster.type/tag (meta x)))
    x
    (list (symbol "clojure.core" (name carrier)) x)))

(defn- fold-scan
  "Linearize an inclusive floating scan using its output as the primal carry
  tape. The tangent is another ordered scan at the carrier of the carry; at step
  i, the prior primal carry is init (i=0) or primal-out[i-1]. Narrowing casts
  require a separate unrounded carry tape and are deliberately not reconstructed
  this way."
  [tenv sym scan-form tag]
  (let [[_ out acc init idx bound cast body] scan-form
        carrier (:raster.type/tag (meta acc))]
    (when-not (rev/exact-scan-carry-checkpoint? out acc cast)
      (throw (ex-info "jvp: scan carry reconstruction requires storage and a cast of the carry's own carrier"
                      {:reason :jvp-scan-carry-precision
                       :cast cast
                       :carry-tag (:raster.type/tag (meta acc))
                       :out-tag (:raster.type/tag (meta out))
                       :form scan-form})))
    (when (and (seq? init) (any-active? tenv init))
      (throw (ex-info "jvp: active scan init must be bound before the scan"
                      {:reason :jvp-scan-active-init :init init})))
    (let [dout (jvp-gensym (str "d_" (name sym) "_out") tag)
          dacc (jvp-gensym (str "d_" (name acc) "_carry") carrier)
          step (jvp-gensym "scan_step" carrier)
          [body-bindings body-exprs] (extract-let-parts body)
          body-result (if (= 1 (count body-exprs))
                        (first body-exprs)
                        (cons 'do body-exprs))
          [step-bindings step-result]
          (anf/normalize-for-ad
           (vec (concat body-bindings [step body-result]))
           [step] jvp-gensym)
          {:keys [bindings] step-tenv :tenv}
          (jvp-fold step-bindings (assoc tenv acc dacc))
          dstep (or (get step-tenv step-result)
                    (branch-tangent-zero step-result))
          prior (list 'if (list 'clojure.core/zero? idx)
                      init
                      (list 'clojure.core/aget sym
                            (list 'clojure.core/dec idx)))
          step-body (list 'let* (vec (concat [acc prior] bindings)) (in-carrier dstep carrier))
          dinit (or (when (symbol? init) (get tenv init)) (tangent/zero-expr carrier nil))
          alloc (list 'raster.arrays/zeros-like sym
                      (list 'raster.arrays/alength sym))
          scan (list 'raster.par/scan dout dacc dinit idx bound cast step-body)
          result (jvp-gensym (str "d_" (name sym)) tag)]
      [result [dout alloc result scan]])))

(defn- fold-reduce
  "Run a reduction's primal and tangent carries together in one ordered loop.
  Each scalar step is ANF-normalized once, so effects and reads are not replayed.
  This is a forward rule for a carry of one floating carrier, not a reassociation
  of the fold."
  [tenv sym reduce-form tag]
  (let [[_ acc init idx bound body] reduce-form
        init-tag (or (:raster.type/tag (meta init))
                     (some (fn [p]
                             (when (= p init) (:raster.type/tag (meta p))))
                           (keys tenv))
                     (inf/literal-tag init)
                     (inf/infer-rewritten-tag init))]
    (when-not (and (contains? '#{double float} tag)
                   (= tag init-tag)
                   (= tag (or (:raster.type/tag (meta body))
                              (inf/infer-rewritten-tag body))))
      (throw (ex-info "jvp: reduction requires a proven carry of one floating carrier"
                      {:reason :jvp-reduce-carry-precision
                       :result-tag tag :init-tag init-tag
                       :body-tag (inf/infer-rewritten-tag body)
                       :form reduce-form})))
    (when (and (seq? init) (any-active? tenv init))
      (throw (ex-info "jvp: active reduction init must be bound before the fold"
                      {:reason :jvp-reduce-active-init :init init})))
    (let [dacc (jvp-gensym (str "d_" (name acc) "_carry") tag)
          step (jvp-gensym "reduce_step" tag)
          [body-bindings body-exprs] (extract-let-parts body)
          body-result (if (= 1 (count body-exprs))
                        (first body-exprs)
                        (cons 'do body-exprs))
          [step-bindings step-result]
          (anf/normalize-for-ad
           (vec (concat body-bindings [step body-result]))
           [step] jvp-gensym)
          {:keys [bindings] step-tenv :tenv}
          (jvp-fold step-bindings (assoc tenv acc dacc))
          dstep (or (get step-tenv step-result)
                    (branch-tangent-zero step-result))
          dinit (or (when (symbol? init) (get tenv init)) (tangent/zero-expr tag nil))
          loop-body (list 'let* (vec bindings)
                          (list 'recur (list 'clojure.core/inc idx)
                                step-result (in-carrier dstep tag)))
          count-sym (jvp-gensym "reduce_count" 'int)
          pair (jvp-gensym "reduce_pair")
          result (jvp-gensym (str "d_" (name sym)) tag)
          pair-expr (list 'loop* [idx 0 acc init dacc dinit]
                          (list 'if (list 'clojure.core/< idx count-sym)
                                loop-body
                                [acc dacc]))]
      [result [count-sym (list 'clojure.core/int bound)
               pair pair-expr
               sym (list 'nth pair 0)
               result (list 'nth pair 1)]])))

(defn- fold-ordered-loop
  "Linearize a pure, typed counted recurrence without turning it into a parallel fold.
   Keep the original induction domain, comparison, step and carry checkpoints.
   Return nil outside the existing ordered-loop grammar; unsupported loops stay fail-loud."
  [tenv sym loop-form tag]
  (when-let [{:keys [acc-sym acc-init index-sym index-init bound-expr test-expr
                     then-branch idx-update-expr update-expr scoped-update-expr else-expr]}
             (patterns/match-ordered-reduce-loop loop-form)]
    (when (and (contains? '#{double float} tag)
               (= tag (:raster.type/tag (meta acc-sym)))
               (= tag (:raster.type/tag (meta update-expr)))
               (purity/pure-object-result-region? else-expr)
               (not (any-active? tenv index-init))
               (not (patterns/contains-sym? index-init acc-sym))
               (not (patterns/contains-sym? acc-init index-sym))
               (not (patterns/contains-sym? bound-expr index-sym))
               (not (patterns/contains-sym? bound-expr acc-sym))
               (not (any-active? tenv bound-expr))
               (= :pure (effects/analyze-effect index-init))
               (= :pure (effects/analyze-effect acc-init))
               (= :pure (effects/analyze-effect scoped-update-expr)))
      (let [dacc (jvp-gensym "ordered_carry_tangent" tag)
            loop-tenv (assoc (dissoc tenv index-sym acc-sym) acc-sym dacc)
            init-pair (jvp-gensym "ordered_init_pair")
            step-pair (jvp-gensym "ordered_step_pair")
            origin (jvp-gensym "ordered_origin")
            index-next (jvp-gensym "ordered_index_next")
            pair (jvp-gensym "ordered_result_pair")
            result (jvp-gensym (str "d_" (name sym)) tag)
            original-bindings (partition 2 (second loop-form))
            init-bindings (vec (mapcat (fn [[id init]]
                                        (if (= id index-sym) [origin init]
                                            [init-pair (linearize-region init tenv)]))
                                      original-bindings))
            loop-bindings (vec (concat
                                (mapcat (fn [[id init]]
                                          [id (if (= id acc-sym)
                                                (list 'clojure.core/nth init-pair 0)
                                                origin)])
                                        original-bindings)
                                [dacc (list 'clojure.core/nth init-pair 1)]))
            recur-args (mapv (fn [[id _]]
                              (if (= id index-sym) index-next
                                  (list 'clojure.core/nth step-pair 0)))
                            original-bindings)
            ;; The source prelude executes before either recur argument.
            ;; Keep its scope, then evaluate those arguments in their original order.
            prelude (if (form/binding-form? then-branch) (second then-branch) [])
            [normalized-prelude _] (anf/normalize-for-ad prelude [acc-sym] jvp-gensym)
            {prelude-bindings :bindings step-tenv :tenv}
            (jvp-fold normalized-prelude loop-tenv)
            step (linearize-region update-expr step-tenv)
            step-bindings (into (vec prelude-bindings)
                                (mapcat (fn [[id _]]
                                          (if (= id index-sym) [index-next idx-update-expr]
                                              [step-pair step])) original-bindings))
            paired-loop (list 'loop* loop-bindings
                              (list 'if test-expr
                                    (list 'let* step-bindings
                                          (list* 'recur (conj recur-args
                                                             (list 'clojure.core/nth step-pair 1))))
                                    (linearize-region else-expr loop-tenv)))]
        [result (into init-bindings
                      [pair paired-loop
                       sym (list 'clojure.core/nth pair 0)
                       result (list 'clojure.core/nth pair 1)])]))))

(defn- jvp-fold
  "A2: ONE pure reduce over the normalized ANF bindings threading
  {:tenv (tangent env, sym → tangent-sym), :bindings (flat primal+tangent)}.
  Per binding: inactive → passthrough; alias → tangent alias; templated call
  → paired tangent bindings via the op's (derived) :jvp-fn; templated-but-no-
  jvp-fn or un-templated-active → FAIL LOUD; `if` → branch-selected tangent
  with a typed zero for the inactive branch; floating scans → a tangent scan;
  floating reductions and pure typed ordered loops → paired primal/tangent carries;
  pure fresh-buffer maps → an independent tangent map;
  other loops/par forms → FAIL LOUD."
  [norm-bindings param-tangents]
  (reduce
   (fn [{:keys [tenv bindings]} [sym init]]
     (let [prior-bindings bindings
           bindings (conj bindings sym init)
           tag (:raster.type/tag (meta sym))
           done (fn [tenv' extra] {:tenv tenv' :bindings (into bindings extra)})]
       (when (:raster.ad.reverse/inexact-source-scan-checkpoint (meta init))
         (rev/assert-source-scan-checkpoint! init (any-active? tenv init)))
       (cond
         ;; literal / constant — no tangent
         (and (anf/trivial-expr? init) (not (symbol? init)))
         (done tenv [])

         ;; alias — tangent alias
         (symbol? init)
         (done (alias-tangent tenv sym init) [])

         (seq? init)
         (let [head (first init)]
           (cond
             (= completion/completion-symbol head)
             (let [{:keys [contract operand]} (completion/canonical-parts init)]
               (when-not (and (= completion/object-input-contract contract)
                              (or (anf/trivial-expr? operand)
                                  (and (anf/closed-call? operand)
                                       (= :scalar (:kind (tangent/tangent-kind tag)))
                                       (= :pure (effects/analyze-effect operand)))))
                 (throw (ex-info "jvp: completion requires a closed Object input operand"
                                 {:reason :jvp-unclosed-value-completion :form init :sym sym})))
               (if (anf/trivial-expr? operand)
                 ;; The original primal completion remains in `bindings`.
                 ;; Its tangent is an identity, not a conversion of it.
                 (done (if (symbol? operand)
                         (alias-tangent tenv sym operand)
                         (dissoc tenv sym)) [])
                 (let [{local-tenv :tenv local-bindings :bindings}
                       (jvp-fold [sym operand] tenv)]
                   ;; Reuse the existing scalar call rule, but never its raw
                   ;; result initializer. A region-producing patch must own
                   ;; completion before it may change this binding layout.
                   (when-not (= [sym operand] (subvec (vec local-bindings) 0
                                                                  (min 2 (count local-bindings))))
                     (throw (ex-info "jvp: completion cannot discard a forward region patch"
                                     {:reason :jvp-unclosed-value-completion :form init :sym sym})))
                   {:tenv local-tenv
                    :bindings (into prior-bindings (assoc (vec local-bindings) 1 init))})))

             ;; Predicate snapshots retain their semantic operator; they are discrete,
             ;; not a differentiable call merely because their operands have tangents.
             (or (opdesc/comparison-op? (opdesc/semantic-op init))
                 (opdesc/comparison-kind (opdesc/semantic-op init)))
             (done tenv [])

             ;; A value without tangents, such as a length, has none in any branch.
             (and (= 'if head) (= :none (:kind (tangent/tangent-kind tag))))
             (done (dissoc tenv sym) [])

             ;; if: tangent = (if test Δthen Δelse), typed zero on the
             ;; inactive branch (tangent protocol).
             (= 'if head)
             (let [[_ test then else] init
                   t-then (and (symbol? then) (get tenv then))
                   t-else (and (symbol? else) (get tenv else))]
               (if (and (not (every? anf/trivial-expr? [then else]))
                        (or (any-active? tenv then) (any-active? tenv else)))
                 (let [pair (jvp-gensym "branch_pair")
                       dt (jvp-gensym (str "dt_" (name sym)) tag)]
                   {:tenv (assoc tenv sym dt)
                    :bindings (into prior-bindings
                                    [pair (list 'if test (linearize-region then tenv)
                                                       (linearize-region else tenv))
                                     sym (list 'clojure.core/nth pair 0)
                                     dt (list 'clojure.core/nth pair 1)])})
                 (if (or t-then t-else)
                   (let [dt (jvp-gensym (str "dt_" (name sym)) tag)]
                     (done (assoc tenv sym dt)
                           [dt (list 'if test
                                     (or t-then (branch-tangent-zero then))
                                     (or t-else (branch-tangent-zero else)))]))
                   (done tenv []))))

             (form/binding-form? init)
             (if (any-active? tenv init)
               (let [pair (jvp-gensym "region_pair")
                     dt (jvp-gensym (str "dt_" (name sym)) tag)]
                 {:tenv (assoc tenv sym dt)
                  :bindings (into prior-bindings
                                  [pair (linearize-region init tenv)
                                   sym (list 'clojure.core/nth pair 0)
                                   dt (list 'clojure.core/nth pair 1)])})
               (done tenv []))

             ;; A scan's output carries the prior primal states. Use it as
             ;; the tape for a second scan over the linearized recurrence.
             (= 'raster.par/scan head)
             (let [[_ out acc scan-init idx _bound _cast body] init
                   free-tenv (dissoc tenv acc idx)
                   active? (or (and (symbol? scan-init)
                                    (contains? free-tenv scan-init))
                               (and (seq? scan-init)
                                    (any-active? free-tenv scan-init))
                               (any-active? free-tenv body))]
               (cond
                 (contains? free-tenv out)
                 (throw (ex-info "jvp: scan mutates an active input buffer"
                                 {:reason :jvp-scan-active-output :out out}))

                 active?
                 (let [[dscan extra] (fold-scan tenv sym init tag)]
                   (done (assoc tenv sym dscan) extra))

                 :else (done tenv [])))

             (= 'raster.par/reduce head)
             (let [[_ acc reduce-init idx _bound body] init
                   free-tenv (dissoc tenv acc idx)
                   active? (or (and (symbol? reduce-init)
                                    (contains? free-tenv reduce-init))
                               (and (seq? reduce-init)
                                    (any-active? free-tenv reduce-init))
                               (any-active? free-tenv body))]
               (if active?
                 (let [[dreduce extra] (fold-reduce tenv sym init tag)]
                   {:tenv (assoc tenv sym dreduce)
                    :bindings (into prior-bindings extra)})
                 (done tenv [])))

             (= 'raster.par/map! head)
             (let [[_ out idx _bound & tail] init
                   body (last tail)
                   cast (when (= 2 (count tail)) (first tail))
                   active? (or (any-active? (dissoc tenv idx) body)
                               (any-active? (dissoc tenv idx) cast))]
               (cond
                 (contains? tenv out)
                 (throw (ex-info "jvp: map! mutates an active input buffer"
                                 {:reason :jvp-map-active-output :out out}))

                 (and active? (not (fresh-map-output? prior-bindings out)))
                 (throw (ex-info "jvp: map! output is not proven fresh"
                                 {:reason :jvp-map-unproven-output :out out}))

                 active?
                 (let [[dout dmap extra] (fold-fresh-map! tenv sym init tag)]
                   (done (assoc tenv out dout sym dmap) extra))

                 :else (done tenv [])))

             ;; A projection is linear in its collection, provided the index
             ;; is discrete. Keep the tangent collection separate from the
             ;; primal; this works for vector residuals and array tangents.
             (contains? '#{nth clojure.core/nth} head)
             (let [[_ coll index & more] init
                   dcoll (and (symbol? coll) (get tenv coll))]
               (cond
                 (or (seq more) (not= 3 (count init)))
                 (if (any-active? tenv init)
                   (throw (ex-info "jvp: only two-argument nth has a forward rule"
                                   {:reason :jvp-nth-arity :form init}))
                   (done tenv []))

                 (and (symbol? index) (contains? tenv index))
                 (throw (ex-info "jvp: an active nth index has no tangent rule"
                                 {:reason :jvp-active-index :form init}))

                 dcoll
                 (let [dt (jvp-gensym (str "d_" (name sym)) tag)]
                   (done (assoc tenv sym dt)
                         [dt (list 'clojure.core/nth dcoll index)]))

                 :else (done tenv [])))

             ;; An ordered recurrence is not evidence of reassociation consent.
             ;; Pair its primal and tangent in the same source-order loop.
             (contains? '#{loop loop*} head)
             (if (any-active? tenv init)
               (if-let [[dloop extra] (fold-ordered-loop tenv sym init tag)]
                 {:tenv (assoc tenv sym dloop)
                  :bindings (into prior-bindings extra)}
                 (throw (ex-info "jvp: active loop is outside the pure typed ordered-carry grammar"
                                 {:reason :jvp-ordered-loop-unsupported :form-head head :sym sym})))
               (done tenv []))

             ;; Remaining control flow has no forward rule yet.
             (or (contains? unsupported-forward-heads head)
                 (= :lambda (:kind (form/form-info init))))
             (if (any-active? tenv init)
               (throw (ex-info
                       (str "jvp: forward-mode rules for `" head "` (bound to `"
                            sym "`) are not implemented yet — forward loop/SOAC "
                            "rules are follow-up work (reverse mode supports "
                            "these; use vjp/value+grad).")
                       {:reason (case (:kind (form/form-info init))
                                  :lambda :ad-active-closure
                                  :do :ad-active-unlinearized-region
                                  nil)
                        :form-head head :sym sym}))
               (done tenv []))

             ;; Known scan/reduce/map handlers above own their scoped rules.
             ;; Other parallel captures must not disappear in argument-only
             ;; ordinary-call activity. Inactive effects still execute primal.
             (and (= :par (:kind (form/form-info init)))
                  ;; Reverse-template existence alone is not a forward rule.
                  ;; Explicit/structure-derived JVP rules reach fold-call below.
                  (not (tmpl/op-jvp-fn (:operation (opdesc/call-description init)))))
             (do (rev/assert-unhandled-parallel-region! init (any-active? tenv init) sym)
                 (done tenv []))

             ;; call (incl. devirtualized .invk)
             :else
             (let [{op-sym :operation args :arguments lexical :lexical-callee}
                   (opdesc/call-description init)]
               (cond
                 ;; Pure allocations (zeros-like / alloc-like / *-array …):
                 ;; a fresh zero/uninitialized buffer with NO differentiable
                 ;; dependence on any input — active syms reach them only as
                 ;; shape/dtype REFERENCES (e.g. the gradient program's
                 ;; (zeros-like tgt (alength tgt)) typed zeros). No tangent.
                 ;; aclone is a COPY, deliberately NOT covered — it carries a
                 ;; :linear structure tag (tangent = aclone of the tangent).
                 (and (symbol? op-sym)
                      (or (contains? shape-read-heads op-sym)
                          (and (opdesc/alloc-op? op-sym)
                               (not (string/starts-with? (name op-sym) "aclone")))))
                 (done tenv [])

                 (some #(and (symbol? %) (contains? tenv %))
                       (cond-> args lexical (conj lexical)))
                 (let [[tenv' extra] (fold-call tenv sym init tag)]
                   (done tenv' extra))

                 :else (done tenv [])))))

         ;; ANF leaves vector literals intact. Their tangent is the pointwise
         ;; tangent vector; inactive positions get zeros shaped like their
         ;; primals. Nested active expressions still require ANF lifting.
         (vector? init)
         (if (any-active? tenv init)
           (if (every? anf/trivial-expr? init)
             (let [dt (jvp-gensym (str "d_" (name sym)))
                   entries (mapv (fn [v]
                                   (or (and (symbol? v) (get tenv v))
                                       (branch-tangent-zero v)))
                                 init)]
               (done (assoc tenv sym dt) [dt entries]))
             (throw (ex-info
                     "jvp: active vector elements must be ANF values"
                     {:reason :jvp-unlinearized-structured-value
                      :sym sym :form init})))
           (done tenv []))

         ;; Maps and sets have no structural tangent rule yet. Treating an
         ;; active one as a constant would silently erase its dependence.
         :else (if (and (coll? init) (any-active? tenv init))
                 (throw (ex-info
                         "jvp: structured value containing an active value has no forward rule"
                         {:reason :jvp-unlinearized-structured-value
                          :sym sym :form init}))
                 (done tenv [])))))
   {:tenv param-tangents :bindings []}
   (partition 2 norm-bindings)))

;; ================================================================
;; Entry point
;; ================================================================

(defn- make-runtime-jvp-fn
  "Eval the transformed body into an IFn — the make-runtime-value+grad-fn
  pattern: (& args) + indexed unpack past Clojure's 20-positional limit, and
  clojure.core/alength → raster.arrays/alength so untyped INTERMEDIATE arrays
  don't reflect ambiguously."
  [form params]
  (let [body (walk/postwalk-replace {'clojure.core/alength 'raster.arrays/alength}
                                    (completion/project-to-jvm-source form))]
    (if (<= (count params) 20)
      (eval (list 'fn (vec params) body))
      (let [args-sym (gensym "jvp_args__")
            unpack (vec (mapcat (fn [p i] [p (list 'clojure.core/nth args-sym i)])
                                params (range)))]
        (eval (list 'fn ['& args-sym] (list 'let unpack body)))))))

(defn- ^clojure.lang.IFn source-jvp
  "Forward-mode value-and-directional-derivative for a deftm var.

  (jvp #'f) → (fn [p1 … pN Δp_a … Δp_k] -> [primal tangent])

  where Δp_a … Δp_k are tangent arguments for the selected DIFFERENTIABLE params only
  (⊥ slots — Long/index/etc. — have no tangent slot), in param order. Pass
  typed zero arrays/0.0 for unseeded directions (the JAX jvp contract). The
  tangent output is J·v — exact, one forward sweep, no tape. `wrt` is nil for
  all parameters or a sequence of original parameter indices; at least one
  selected parameter must have a known tangent space.

  The transformed body/params are exposed deftm-style as metadata
  (:raster.core/deftm-walked-body / -params / -tags) so compile-aot can
  consume the transform later, mirroring value+grad."
  ([f-var] (source-jvp f-var nil))
  ([f-var wrt]
   ;; Preparation and the scalar fold can both emit reverse-owned temporaries.
   ;; Keep one context across the complete construction, inheriting an outer
   ;; composer's counter exactly as HVP does, rather than resetting per phase.
   (rev/call-with-shared-ad-gensym
    (fn []
     (let [resolved (rev/resolve-deftm-var f-var)
           m (meta resolved)
           params (or (:raster.core/deftm-params m)
                      (throw (ex-info "jvp requires a deftm var" {:var f-var})))
           walked-body (or (rcore/ensure-walked-body! resolved)
                           (throw (ex-info "No walked body on var" {:var f-var})))
           tags (or (:raster.core/deftm-tags m) (vec (repeat (count params) nil)))
           all-params (vec (map-indexed
                            (fn [i p]
                              (let [tag (nth tags i nil)
                                    base (if (symbol? p) p (symbol (name p)))]
                                (if tag
                                  (with-meta base {:raster.type/tag tag})
                                  (with-meta base nil))))
                            params))
           parameter-plan (rev/tangent-parameter-plan all-params tags wrt)
           ;; Only positively known tangent spaces get tangent slots. Proven ⊥
           ;; parameters carry no tangent; Unknown was refused above.
           diff-params (:candidate-params parameter-plan)
           _ (when (empty? diff-params)
               (throw (ex-info (str "jvp: no differentiable params on " f-var
                                    " — source JVP requires at least one selected, known tangent space")
                               {:reason :ad-no-tangent-parameters
                                :var f-var :tags tags :wrt wrt})))
           ;; Shared pre-AD prep (identical to the reverse path).
           prepared (rev/ad-prepare (first walked-body)
                                    (zipmap all-params tags))
           [bindings body-exprs] (extract-let-parts prepared)
           [norm-bindings body-sym] (anf/normalize-for-ad bindings body-exprs jvp-gensym)
           ;; Tangent params: one per differentiable param, tagged like its primal.
           tangent-params (mapv (fn [p] (with-meta (symbol (str "d" (name p) "__jt"))
                                          (meta p)))
                                diff-params)
           {:keys [tenv bindings]} (jvp-fold norm-bindings
                                             (zipmap diff-params tangent-params))
           tangent-out (or (get tenv body-sym)
                           ;; output independent of every seeded input → typed 0̄
                           (branch-tangent-zero body-sym))
           jvp-form (list 'let* (vec bindings) [body-sym tangent-out])
           fn-params (into all-params tangent-params)
           source-ns (or (:ns m) *ns*)
           qualified (inf/qualify-body-symbols jvp-form source-ns (set fn-params))
           runtime-fn (make-runtime-jvp-fn qualified fn-params)
           out-tags (into (vec (take (count params) (concat tags (repeat nil))))
                          (mapv #(:raster.type/tag (meta %)) tangent-params))]
       (with-meta (fn [& args] (apply runtime-fn args))
         {::jvp true
          :raster.core/deftm true
          :raster.core/deftm-walked-body [qualified]
          :raster.core/deftm-params fn-params
          :raster.core/deftm-tags out-tags}))))))

(defn ^clojure.lang.IFn jvp
  "Construct value-and-directional-derivative. Default :representation :source retains
   existing AD. Opt-in :normalized-scalar uses the checked scalar bundle at runtime only;
   :wrt selects tangent inputs on either route. :compile? true is not yet supported."
  ([f-var] (source-jvp f-var))
  ([f-var & {:keys [representation wrt compile?] :or {representation :source}}]
   (case representation
     :source (do
               (when compile?
                 (throw (ex-info "source JVP does not support :compile?"
                                 {:reason :ad-source-jvp-options :wrt wrt :compile? compile?})))
               (source-jvp f-var wrt))
     :normalized-scalar
     (do
       (when compile?
         (throw (ex-info "normalized scalar JVP currently supports runtime construction only"
                         {:reason :normalized-scalar-compile-unsupported})))
       (let [bundle ((requiring-resolve 'raster.ad.normalized-scalar/prepare)
                     (rev/resolve-deftm-var f-var) wrt)
             {:keys [walked-body params tags source-ns]}
             ((requiring-resolve 'raster.ad.normalized-scalar/jvp-body) bundle)
             runtime-fn ((requiring-resolve 'raster.ad.normalized-scalar/guarded-runtime)
                         bundle params (first walked-body)
                         #(make-runtime-jvp-fn (first walked-body) params))]
         (with-meta runtime-fn
           {::jvp true :raster.core/deftm true
            :raster.core/deftm-walked-body walked-body
            :raster.core/deftm-params params :raster.core/deftm-tags tags
            :raster.core/deftm-source-ns (ns-name source-ns)
            :raster.ad/normalized-bundle bundle})))
     (throw (ex-info "unknown AD representation"
                     {:reason :ad-representation :representation representation})))))

;; ================================================================
;; HVP — forward-over-reverse (§13 A4, Pearlmutter 1994)
;; ================================================================

(defn ^clojure.lang.IFn hvp
  "Exact Hessian-vector product for a SCALAR-valued deftm var via
  forward-over-reverse: the jvp-fold applied to the GRADIENT PROGRAM.

  Mechanics: reify-pullback (the shared reverse engine) yields the flat
  forward bindings and the reverse bindings that compute [g_a … g_k]; the
  gradient program is their concatenation assembled with the unit adjoint
  (dy__rad = 1.0) — exactly compile-hvp-fn's combined form WITHOUT the
  v·grad dot. The jvp-fold then runs over THAT program with tangent seeds
  v on the differentiable params: the tangent of each gradient g_i is
  (H·v)_i. The pullback's kernels are linear/bilinear in dy (§13 classes
  b/c — including the backward kernels' own :structure tags), so no
  second-order rrules are needed.

  (hvp #'f) → (fn [p1 … pN Δp_a … Δp_k] -> [grads hv])

  where Δp_a … Δp_k are tangent (v) slots for the DIFFERENTIABLE params
  only (⊥ slots — Long dims etc. — have no tangent slot), in param order;
  `grads` is the gradient vector [∂f/∂p_a …] and `hv` its directional
  tangent [(H·v)_a …], both aligned with the differentiable params."
  [f-var]
  (let [resolved (rev/resolve-deftm-var f-var)
        m (meta resolved)
        params (or (:raster.core/deftm-params m)
                   (throw (ex-info "hvp requires a deftm var" {:var f-var})))
        walked-body (or (rcore/ensure-walked-body! resolved)
                        (throw (ex-info "No walked body on var" {:var f-var})))
        tags (or (:raster.core/deftm-tags m) (vec (repeat (count params) nil)))
        _ (rev/assert-scalar-loss-result-admissible!
           f-var resolved walked-body params tags)
        all-params (vec (map-indexed
                         (fn [i p]
                           (let [tag (nth tags i nil)
                                 base (if (symbol? p) p (symbol (name p)))]
                             (if tag
                               (with-meta base {:raster.type/tag tag})
                               (with-meta base nil))))
                         params))
        parameter-plan (rev/tangent-parameter-plan all-params tags nil)
        diff-params (:candidate-params parameter-plan)
        _ (when (empty? diff-params)
            (throw (ex-info (str "hvp: no differentiable params on " f-var
                                 " — every param tag is ⊥ (no tangent space)")
                            {:var f-var :tags tags})))
        ;; The gradient program: shared prep → reified pullback → flat
        ;; fwd + (dy = 1.0) + rev bindings, outputs [g_a … g_k].
        ;; ad-prepare (lower-composites) and reify-pullback each open their OWN
        ;; with-ad-gensym; run BOTH under one shared counter (like
        ;; compile-hvp-fn's enclosing binding) so reify-pullback continues from
        ;; ad-prepare's high-water mark instead of resetting *gensym-counter* to
        ;; 0 and re-minting colliding anf__ temps across the phase boundary.
        {:keys [fwd-bindings result-sym body-sym pullback-form]}
        (rev/call-with-shared-ad-gensym
         (fn [] (rev/reify-pullback
                 (rev/ad-prepare (first walked-body)
                                 (zipmap all-params tags))
                 diff-params)))
        [_ rev-bindings grad-vec] pullback-form
        grad-slots (vec grad-vec)
        ;; ANF-normalize: the reverse engine's grad-acc chains nest calls in
        ;; argument position; the fold's tangent lookup is symbol-only, so
        ;; un-lifted nested calls would silently DROP tangent contributions.
        grad-bindings (anf/anf-normalize-bindings
                       (vec (concat fwd-bindings
                                    [result-sym body-sym]
                                    ['dy__rad (tangent/seed-expr (rev/body-tail-tag (first walked-body)))]
                                    rev-bindings))
                       jvp-gensym)
        _ (reject-unlinearized-hvp-scopes! grad-bindings)
        ;; Seed tangents: one v per differentiable param, tagged like it.
        tangent-params (mapv (fn [p] (with-meta (symbol (str "d" (name p) "__jt"))
                                       (meta p)))
                             diff-params)
        {:keys [tenv bindings]} (jvp-fold grad-bindings
                                          (zipmap diff-params tangent-params))
        ;; Tangent of each gradient slot = the H·v row. Non-symbol slots
        ;; (nil / materialized typed-zero exprs for rule-frozen params) have
        ;; constant gradients → nil tangent (dynamic 0̄).
        hv-outs (mapv (fn [g]
                        (when (symbol? g)
                          (or (get tenv g) (branch-tangent-zero g))))
                      grad-slots)
        hvp-form (list 'let* (vec bindings)
                       (list 'clojure.core/vector grad-slots hv-outs))
        fn-params (into all-params tangent-params)
        source-ns (or (:ns m) *ns*)
        qualified (inf/qualify-body-symbols hvp-form source-ns (set fn-params))
        runtime-fn (make-runtime-jvp-fn qualified fn-params)]
    (with-meta (fn [& args] (apply runtime-fn args))
      {::hvp true
       :raster.core/deftm true
       :raster.core/deftm-walked-body [qualified]
       :raster.core/deftm-params fn-params
       :raster.core/deftm-tags (into (vec (take (count params)
                                                (concat tags (repeat nil))))
                                     (mapv #(:raster.type/tag (meta %))
                                           tangent-params))})))
