(ns raster.compiler.passes.scalar.fixpoint
  "The scalar middle end of compile-aot: lowering to let*, the inline fixpoint and
   late cleanup. Device policy is not decided here; an entry inspects the returned
   census and the surviving dispatch calls."
  (:require [raster.compiler.core.inference :as inf]
            [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.core.util :as util]
            [raster.compiler.core.value-completion :as value-completion]
            [raster.compiler.ir.form :as form]
            [raster.compiler.ir.semantic-fingerprint :as semantic-fingerprint]
            [raster.compiler.passes.scalar.binding-types :as binding-types]
            [raster.compiler.passes.scalar.cse :as cse]
            [raster.compiler.passes.scalar.dce :as dce]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.inline.callee :as inline-callee]
            [raster.compiler.passes.scalar.inline.dispatch :as inline-dispatch]
            [raster.compiler.passes.scalar.local-products :as local-products]
            [raster.compiler.passes.scalar.rewalk :as rewalk]
            [raster.compiler.passes.scalar.soa-lower :as soa-lower]))

(defn lower
  "Lower compound deftm ops into primitive ops for AD.
  Stops at rrule template boundaries — ops with templates are kept as calls.
  Wraps bare expressions in let* for dialect consistency.
  Converts multi-body let forms into single-body with effect bindings.
  Tags all binding symbols with inferred types via metadata.
  (=> :walked :lowered)"
  [form {:keys [inline? param-env]}]
  (let [;; Normalize multi-body let FIRST — before inlining can drop effects
        normalized (util/normalize-let-body form)
        result (if inline?
                 (binding [inline-callee/*param-env* param-env]
                   (inline/lower-to-ad-primitives normalized))
                 normalized)
        ;; Ensure result is a let* form (dialect requirement)
        let-form (if (form/binding-form? result)
                   result
                   (list 'let* [] result))]
    ;; Tag binding symbols with inferred types
    (binding-types/tag-binding-types let-form param-env)))

(defn- has-undevirtualized-calls?
  "Check if a form contains qualified raster.* dispatch calls that could be devirtualized."
  [form]
  (cond
    (and (seq? form) (= 'quote (first form))) false
    (value-completion/canonical-form? form)
    (has-undevirtualized-calls? (:operand (value-completion/canonical-parts form)))
    (seq? form)
    (or (op/undevirtualized-call? (first form))
        (some has-undevirtualized-calls? form))
    (vector? form) (some has-undevirtualized-calls? form)
    :else false))

(defn- fixpoint-equivalent?
  "Convergence includes retained type/operation metadata and numeric carriers.
   Runtime objects have no portable semantic encoding: keep iterating up to the
   existing cap rather than treating printing, class names or Clojure = as proof."
  [left right]
  (try
    (semantic-fingerprint/equivalent? left right)
    (catch clojure.lang.ExceptionInfo error
      (if (= :semantic-fingerprint-unsupported (:reason (ex-data error)))
        false
        (throw error)))))

(def ^:dynamic *log-tag-census*
  "When true (or env RASTER_TAG_CENSUS is set), pass-fixpoint prints the
  :final tag-census line to *err* when it is nonzero. The census is returned
  regardless."
  false)

(defn untagged-binding-pairs
  "Collect [sym init] for every let* binding whose sym lacks
  :raster.type/tag. fn* pullback bindings are excluded (closures are never
  tagged); loop*/dotimes binders are excluded (integer counters/carries are
  outside the let*-binding typedness contract)."
  [form]
  (cond
    (seq? form)
    (if (and (= 'let* (first form)) (vector? (second form)))
      (let [pairs (partition 2 (second form))]
        (concat (keep (fn [[s e]]
                        (when (and (symbol? s)
                                   (nil? (:raster.type/tag (meta s)))
                                   (not (and (seq? e) (= 'fn* (first e)))))
                          [s e]))
                      pairs)
                (mapcat (fn [[_ e]] (untagged-binding-pairs e)) pairs)
                (mapcat untagged-binding-pairs (drop 2 form))))
      (mapcat untagged-binding-pairs form))
    (vector? form) (mapcat untagged-binding-pairs form)
    :else nil))

(defn census-rhs-head
  "Classification key that makes an untagged binding actionable: the impl
  symbol for .invk calls (its mangled name shows the chosen dtype), the head
  symbol for other calls, :vector/:atom otherwise."
  [e]
  (cond
    (and (seq? e) (= '.invk (first e))) (second e)
    (seq? e) (first e)
    (vector? e) :vector
    :else :atom))

(defn census-entry
  "Tag-completeness at the fixpoint edge: untagged let* bindings by initializer head
   and calls still on generic dispatch."
  [label form]
  (let [untagged (untagged-binding-pairs form)
        undevirt (:generic (inf/dispatch-forms form))]
    {:label label
     :untagged-bindings (count untagged)
     :untagged-by-head (frequencies (map (comp census-rhs-head second) untagged))
     :undevirtualized (count undevirt)
     :undevirtualized-ops (frequencies (map first undevirt))}))

(defn- final-census-entry [form]
  (let [entry (census-entry :final form)]
    (when (and (or *log-tag-census* (System/getenv "RASTER_TAG_CENSUS"))
               (or (pos? (:untagged-bindings entry))
                   (pos? (:undevirtualized entry))))
      (binding [*out* *err*]
        (println (str "TAG-CENSUS fixpoint-final: " (:untagged-bindings entry)
                      " untagged binding(s) " (pr-str (:untagged-by-head entry))
                      "; " (:undevirtualized entry) " undevirtualized call(s) "
                      (pr-str (:undevirtualized-ops entry))))))
    entry))

(defn fixpoint
  "Fixpoint pass: expand → conditional rewalk → PE+CSE until stable.

  Handles composable AD operators (value+grad, grad) whose inlined bodies
  contain undevirtualized backward-pass calls. Each iteration:
  1. Expand (inline deftm/value+grad calls)
  2. Rewalk newly exposed undevirtualized calls, retaining selected typed calls
  3. PE+CSE (propagate constants, eliminate redundancy without erasing .invk)

  Converges in 1 iteration for simple AD, N iterations for N-level nesting.
  Max 5 iterations to prevent divergence.
  Returns {:form :stats :census}: one tag-completeness entry per iteration plus
  a :final entry (see `census-entry`). Device policy over the census belongs to
  the caller. (=> :* :fixpointed)"
  [form opts]
  ;; NOTE (plan D2): the former GPU-determinism finalize epilogue (re-tag +
  ;; resolve-generic-deftm-calls + re-expand at convergence, for cold-JVM
  ;; AD-emitted generic calls) was DELETED after instrumentation proved it a
  ;; no-op: 0 activations across the full fresh-JVM suite incl. every resident
  ;; GPU compile (2026-07-11). Phase-1c emission-time devirtualization
  ;; obsoleted it — AD-emitted calls now devirtualize at emission, so the
  ;; resolver never found anything left to do. The device pipeline's check of
  ;; the :final census guards the invariant: a regression shows up as a loud GPU
  ;; compile error, not a first-compile-fails flake.
  ;;
  ;; POSTSCRIPT (2026-07-12): deleting the epilogue was right, and the census DID
  ;; do its job — it caught a cold-JVM under-devirtualization (6 undevirtualized
  ;; raster.dl.nn/rms-norm on a fresh JVM, clean on a warm one). But the bug was
  ;; never IN the fixpoint: a parametric (All [T]) deftm registers only its
  ;; `double` specialization at definition time, so the var's TC signature —
  ;; built from the dispatch TABLE — rejected every float call site, and a body
  ;; with TC type-errors has ALL its binding types discarded, leaving the call's
  ;; arg tags nil so try-parametric-specialize! could not fire. Re-expanding here
  ;; would never have fixed that; declaring the template's float signature up
  ;; front does (dispatch/parametric-tc-sigs). The census is the messenger.
  (let [max-iters 5
        ;; Force simplify mode for the fixpoint — we always want normalize+rewalk
        opts (assoc opts :simplify? true)]
    (loop [current form
           iter 0
           total-stats {:fixpoint-iterations 0}
           census []]
      (if (>= iter max-iters)
        (let [final (-> (binding-types/ensure-let*-result current)
                        (binding-types/tag-binding-types (:param-env opts))
                        binding-types/carry-void-binding-contracts)]
          {:form final :stats total-stats :census (conj census (final-census-entry final))})
        (let [;; Step 1: Expand (inline deftm calls + value+grad AD inlining)
              expanded (inline/expand-for-backends current 3 (:param-env opts))
              ;; Local nonescaping value products have the same scalar meaning
              ;; on JVM, C and accelerators. Preserve escaping objects, exact
              ;; factory ownership and ordered argument/conversion obligations.
              expanded (soa-lower/lower-local-constructors
                        expanded {:source-ns (:source-ns opts)
                                  :locals (keys (:param-env opts))})
              ;; Literal presence and nonescaping local products are physical
              ;; representation facts, shared by JVM/C/GPU. Do not invoke broad
              ;; arithmetic PE or rewalk merely to remove a known presence arm.
              expanded (local-products/lower-local-products expanded)
              ;; Step 2: Normalize + Rewalk only if expand introduced NEW
              ;; undevirtualized calls (e.g. from composable AD body inlining).
              ;; Regular expand (compound deftm inlining) produces pre-walked code
              ;; that should NOT be rewalked — rewalk can change arithmetic behavior.
              needs-rewalk? (and (not= expanded current)
                                 (has-undevirtualized-calls? expanded))
              rewalked (if needs-rewalk?
                         ;; Retain selected typed-call boundaries. Generic
                         ;; operator normalization loses operand conversions
                         ;; and rounding, including inside nested loops/maps.
                         (let [rw-result (rewalk/pe-rewalk expanded opts)]
                           (if (map? rw-result) (:form rw-result) rw-result))
                         expanded)]
          (if (fixpoint-equivalent? rewalked current)
            (let [final (-> (binding-types/ensure-let*-result rewalked)
                            (binding-types/tag-binding-types (:param-env opts))
                            binding-types/carry-void-binding-contracts)]
              {:form final
               :stats (assoc total-stats :fixpoint-iterations iter)
               :census (conj census (final-census-entry final))})
            (recur rewalked (inc iter)
                   (assoc total-stats :fixpoint-iterations (inc iter))
                   (conj census (census-entry iter rewalked)))))))))

(defn late-cleanup
  "Late CSE + DCE + dispatch resolution after the fixpoint.
  Eliminates aliases and dead bindings, re-tags binding types (new bindings
  from the fixpoint need types), then resolves remaining generic dispatch
  calls to their mangled implementations. Expects a binding form.
  Returns {:form :stats}; the caller decides what a surviving dispatch means."
  [form param-env]
  (let [cse-result (cse/cse-let form)
        dce-result (dce/eliminate-dead-bindings (:form cse-result))
        tagged (binding-types/tag-binding-types (:form dce-result) param-env)]
    {:form (inline-dispatch/resolve-generic-deftm-calls tagged param-env)
     :stats {:cse-aliases (:cse-aliases (:stats cse-result))
             :bindings-removed (:bindings-removed (:stats dce-result))}}))

(defn surviving-dispatch
  "Calls in form that still go through generic dispatch."
  [form]
  (:generic (inf/dispatch-forms form)))

(defn warn-surviving-dispatch!
  "Print the surviving generic dispatch calls to *err*. Returns their count."
  [surviving]
  (let [remaining (count surviving)]
    (when (pos? remaining)
      (let [op-freq (frequencies (map first surviving))
            examples (mapv (fn [f] (let [s (pr-str f)] (subs s 0 (min 200 (count s)))))
                           (take 3 (distinct surviving)))]
        (binding [*out* *err*]
          (println (str "WARNING: " remaining " undevirtualized dispatch call(s) survive "
                        "late-cleanup. "
                        "Surviving ops: " (pr-str op-freq) " e.g. " (pr-str examples))))))
    remaining))
