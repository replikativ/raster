(ns raster.compiler.core.method-entry
  "MethodEntry — dispatch table entry as a plain map.

  Fields:
    :tags             — vector of type tags [doubles double ...]
    :arity            — argument count
    :check-classes    — vector of Class objects for runtime type checking
    :target-fn        — the backing function
    :specificity      — dispatch priority score
    :typed-impl       — deftype singleton for .invk, or nil
    :typed-iface      — typed interface symbol, or nil
    :typed-target-fn  — wrapper fn for typed dispatch, or nil
    :warning-meta     — metadata for warning suppression
    :has-compound-tags — true if any tag is compound
    :mangled-ns       — namespace symbol where mangled defn lives
    :promotion        — tags of the method this one is a promotion of, when
                        its registration records it (dispatch/record-promotion!)

  Previously a defrecord, now a plain map to avoid classloader conflicts.
  Maps use value equality across classloaders, eliminating ClassCastException
  when compiled (eval'd) code calls back into dispatch."
  (:require [raster.compiler.core.request :as request]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.world :as world]))

(defn var-snapshot
  "Observe an existing Var's effective value and retained definition metadata.
   This is compiler-owner data, not a portable or authenticated certificate."
  [v]
  (let [is-bound (bound? v)]
    {:var v :bound? is-bound :value (when is-bound (var-get v)) :metadata (meta v)}))

(defn same-var-snapshot?
  "Compare observations without resolving names or executing the definition.
   A staleness guard must supply an actual fresh observation, not asserted data."
  [a b]
  (and (var? (:var a)) (var? (:var b))
       (identical? (:var a) (:var b))
       (= (:bound? a) (:bound? b))
       (identical? (:value a) (:value b))
       (= (:metadata a) (:metadata b))))

(defn emission-definition-snapshot
  "Observe definition inputs, excluding only this emitter's static cache output.
   Actually consumed static artifacts are retained separately by the emitter."
  [v]
  (assoc (update (var-snapshot v) :metadata dissoc :raster.core/deftm-bytecode)
         :snapshot-kind :emission-definition))

(def ^:dynamic *emission-inputs*
  "Request-local collector {:static [...], :values [...]} of consumed inputs,
   including definitions consulted by normalization before emission. The owner
   must validate collected observations before publication (and retain a guard
   for dynamic execution). This is neither a registry nor a cache."
  nil)

(defn- var-reference-current?
  "Match historical Var identity and original lookup sites.
   A detached Var can retain its old root after ns-unmap/reintern or namespace
   recreation; reobserving that object alone would bless a different callee."
  [{:keys [var metadata lookups]}]
  (let [source-ns (:ns metadata)
        source-name (:name metadata)]
    (and (var? var) (instance? clojure.lang.Namespace source-ns)
         (symbol? source-name)
         (identical? source-ns (find-ns (ns-name source-ns)))
         (identical? var (.findInternedVar ^clojure.lang.Namespace source-ns source-name))
         (every? (fn [[lookup-ns lookup-symbol]]
                   (and (instance? clojure.lang.Namespace lookup-ns)
                        (symbol? lookup-symbol)
                        (identical? lookup-ns (find-ns (ns-name lookup-ns)))
                        (identical? var (ns-resolve lookup-ns lookup-symbol)))) lookups))))

(defn var-value-current?
  "Compare a historical observation directly to the effective live Var value.
   Equivalent to same-var-snapshot? against a fresh observation, without building
   that temporary map. Name/lookup identity remains the caller's responsibility.
   Definition observations exclude only this emitter's static cache output."
  [{:keys [var value metadata snapshot-kind] :as snapshot}]
  (and (var? var)
       (let [is-bound (bound? var)]
         (and (= (:bound? snapshot) is-bound)
              (identical? value (when is-bound (var-get var)))
              (= metadata (if (= :emission-definition snapshot-kind)
                            (dissoc (meta var) :raster.core/deftm-bytecode)
                            (meta var)))))))

(defn var-snapshot-current?
  "Match both the original lookup and its effective definition observation."
  [snapshot]
  (and (var-reference-current? snapshot)
       (var-value-current? snapshot)))

(defn observe-definition-input!
  "Retain a definition actually consulted by a normalization proof.
   Return false without a collecting owner: optional analysis must then decline.
   Keep the first observation and all lookup sites, never refresh a stale proof."
  [v lookup-ns lookup-symbol]
  (when *emission-inputs*
    (let [snapshot (assoc (emission-definition-snapshot v)
                          :lookups #{[lookup-ns lookup-symbol]})]
      (swap! *emission-inputs*
             (fn [inputs]
               (if-let [prior (get-in inputs [:definition-proofs v])]
                 (do
                   (when-not (same-var-snapshot? prior snapshot)
                     (throw (ex-info "definition changed while deriving a compiler proof"
                                     {:reason :unstable-definition-proof-input :source v})))
                   (let [updated (update prior :lookups into (:lookups snapshot))]
                     (-> inputs
                         (assoc-in [:definition-proofs v] updated)
                         ;; Emission artifacts serialize :values, not the
                         ;; request-local proof index. Retain every lookup edge.
                         (update :values
                                 (fn [values]
                                   (mapv #(if (identical? prior %) updated %) values))))))
                 (-> inputs
                     (assoc-in [:definition-proofs v] snapshot)
                     (update :values (fnil conj []) snapshot)))))
      true)))

(defn assert-definition-inputs-current!
  "Validate normalization's historical definition observations, not a fresh
   post-hoc source traversal. Sequential staleness fence, not an ABA guarantee."
  [inputs]
  (doseq [snapshot (vals (:definition-proofs inputs))]
    (when-not (var-snapshot-current? snapshot)
      (throw (ex-info "compiler proof inputs changed before publication or execution"
                      {:reason :stale-definition-proof-input :source (:var snapshot)}))))
  true)

(defn- same-definition?
  "Whether the Var of a snapshot still has the definition it had. What a
  compile adds to a method, its implementation and its walked body, is no
  part of that. A generic is compared by its flags: its methods are questions
  of their own (`dispatch`)."
  [{:keys [metadata] v :var :as snapshot}]
  (let [now (meta v)
        same (fn [& ks] (= (select-keys metadata ks) (select-keys now ks)))
        source #(or (:raster.core/deftm-source-body %) (:raster.core/deftm-raw-body %))]
    (and (var-reference-current? snapshot)
         (cond
           (:raster.core/deftm metadata)
           (and (identical? (source metadata) (source now))
                (same :raster.core/deftm-params :raster.core/deftm-tags :raster.core/return-tag :no-inline))
           (:raster.core/generic-function metadata) (same :raster.core/variadic :no-inline)
           (:raster.core/lazy metadata)
           (identical? (:raster.core/lazy metadata) (:raster.core/lazy now))
           :else (var-value-current? snapshot)))))

(defn ask-definitions
  "Make the definitions that a compile read, of which it kept snapshots in
  `inputs`, questions of the basis."
  [inputs]
  (doseq [[v snapshot] (:definition-proofs inputs)]
    (world/ask v :definition #(same-definition? snapshot))))

(defn call-with-optional-definition-inputs
  "Retain observations only when an optional proof returns a truthy result.
   A refused query is not an executable dependency. The child starts with the
   parent's HISTORICAL observations, so it cannot refresh an already stale proof.
   This request-local transaction assumes sequential ownership; a competing
   owner update retries construction rather than losing either observation."
  [prove!]
  (if-not *emission-inputs*
    (prove!)
    (let [owner *emission-inputs*
          historical @owner
          child (atom historical)
          result (binding [*emission-inputs* child] (prove!))]
      (when result
        (assert-definition-inputs-current! @child)
        (when-not (compare-and-set! owner historical @child)
          (throw (ex-info "compiler proof owner changed during optional analysis"
                          {:reason :unstable-definition-proof-input}))))
      result)))

(defn- prepare-observed-definition-inputs! [prepare! receivers pending-only?]
  (when-not *emission-inputs*
    (throw (ex-info "definition preparation requires a compiler owner"
                    {:reason :missing-definition-preparation-owner})))
  (let [historical @*emission-inputs*
        _ (assert-definition-inputs-current! historical)
        _ (when-not (or (and pending-only? (nil? receivers))
                        (and (vector? receivers) (every? var? receivers)))
            (throw (ex-info "definition preparation requires an ordered Var selection"
                            {:reason :invalid-definition-preparation-selection})))
        _ (doseq [v receivers]
            (when-not (contains? (:definition-proofs historical) v)
              (throw (ex-info "requested preparation has no original definition observation"
                              {:reason :unobserved-definition-preparation-input :source v}))))
        pending (into [] (keep (fn [[v snapshot]]
                                 (when (map? (get-in snapshot [:metadata :raster.core/jit-spec]))
                                   v)))
                      (:definition-proofs historical))
        selected (cond
                   (nil? receivers) pending
                   pending-only? (into [] (filter (set pending)) (distinct receivers))
                   :else (vec (distinct receivers)))]
    ;; One batch may promote several entries. Do not expose the deliberately
    ;; stale enclosing owner to each dependency's own compilation transaction.
    (binding [*emission-inputs* nil]
      (doseq [v selected] (prepare! v)))
    (assert-definition-inputs-current! historical)))

(defn prepare-pending-definition-inputs!
  "Prepare observed pending JIT receivers before publishing a long-lived artifact.
   `prepare!` is the existing non-evaluating compiler entry, not a numerical call.
   Preparation has separate ownership. Afterwards ORIGINAL observations are checked:
   a promotion must discard/retry construction, never refresh the rejected result.
   Refused optional queries must not contribute observations to this owner.
   Optional `receivers` selects an ordered subset of ALREADY observed Vars.
   Duplicates collapse by Var identity, warm entries are skipped, and an empty
   subset prepares nothing. No fresh metadata lookup supplies a missing input."
  ([prepare!] (prepare-pending-definition-inputs! prepare! nil))
  ([prepare! receivers]
   (prepare-observed-definition-inputs! prepare! receivers true)))

(defn prepare-owned-definition-inputs!
  "Explicitly prepare or renew an ordered selection of already observed receivers.
   Unlike pending-only preparation, call `prepare!` for warm receivers too: the
   existing bytecode owner can validate current emissions or emit NEW code from
   still-current frozen source after an earlier callee was promoted. The callback
   must not invoke numerical code or restamp old emissions. The producer remains
   responsible for authenticating which receivers need preparation.
   Original snapshots still fence the entire batch; promotion or renewal requires
   a fresh whole-producer attempt. No local owner refresh or execution grant."
  [prepare! receivers]
  (prepare-observed-definition-inputs! prepare! receivers false))

(defn call-with-definition-inputs
  "Own normalization and emission together for a static compiled artifact.
   Dynamic executables additionally retain these observations in their existing
   execution guard. A nested owner contributes to the enclosing collector.
   Lazy compilation may replace a consulted definition: retry the WHOLE owning
   compilation at most twice, never refresh observations around old output.
   Resource-producing owners supply their own discard! for rejected results;
   compile! remains responsible for cleanup when it throws before returning."
  ([compile!] (call-with-definition-inputs compile! nil))
  ([compile! discard!]
  (let [attempt! (fn []
                   (let [result (compile!)]
                     (try
                       (assert-definition-inputs-current! @*emission-inputs*)
                       result
                       (catch Throwable failure
                         (when discard!
                           (try (discard! result)
                                (catch Throwable discard-failure
                                  (.addSuppressed discard-failure failure)
                                  (throw (ex-info "rejected compiler result could not be released"
                                                  {:reason :definition-proof-discard-failed}
                                                  discard-failure)))))
                         (throw failure)))))]
    (if *emission-inputs*
      ;; An enclosing compilation must restart from its own earliest proof,
      ;; not keep its stale observations while an inner owner retries.
      (attempt!)
      (loop [attempt 0]
        (let [outcome (try
                        {:result (binding [*emission-inputs* (atom {:static [] :values []})]
                                   (request/start attempt!))}
                        (catch clojure.lang.ExceptionInfo failure {:failure failure}))]
          (if-let [failure (:failure outcome)]
            (if (and (< attempt 2)
                     (contains? #{:stale-definition-proof-input
                                  :unstable-definition-proof-input}
                                (:reason (ex-data failure))))
              (recur (inc attempt))
              (throw failure))
            (:result outcome))))))))

(declare validate-static-emission!)

(defn- validate-emission-inputs!
  "Fence reuse of an actual emitter's historical input observations.

   A fresh snapshot taken at differentiation time cannot certify an older
   emission. Require its original observations and reject a definition change
   across compilation, even if all currently observed roots happen to match.
   This checks sequential reuse, not concurrent mutation/ABA or call-site
   receiver correspondence; the owner must establish those separately."
  [{:keys [dependency-snapshots static-inputs definition-revision completed-definition-revision]
    :as emission} seen]
  (when-not (and (vector? dependency-snapshots)
                 (every? #(and (map? %) (var? (:var %))
                               (boolean? (:bound? %)) (map? (:metadata %))
                               (set? (:lookups %)) (seq (:lookups %))
                               (every? (fn [lookup]
                                         (and (vector? lookup) (= 2 (count lookup))
                                              (instance? clojure.lang.Namespace (first lookup))
                                              (symbol? (second lookup)))) (:lookups %)))
                         dependency-snapshots)
                 (vector? static-inputs)
                 (every? #(and (map? %) (var? (:source-var %)) (map? (:artifact %))) static-inputs)
                 (integer? definition-revision)
                 (integer? completed-definition-revision))
    (throw (ex-info "bytecode emission has no historical dependency observations"
                    {:reason :missing-emission-input-observations})))
  (when-not (= definition-revision completed-definition-revision)
    (throw (ex-info "compiler definitions changed during bytecode emission"
                    {:reason :unstable-emission-inputs
                     :before definition-revision :after completed-definition-revision})))
  (let [changed (filterv (complement var-snapshot-current?) dependency-snapshots)]
    (when (seq changed)
      (throw (ex-info "bytecode emission inputs no longer match their historical definitions"
                      {:reason :stale-emission-inputs
                       :dependencies (mapv (fn [{:keys [var]}]
                                             (symbol (str (:ns (meta var)))
                                                     (str (:name (meta var))))) changed)}))))
  (doseq [{:keys [source-var artifact]} static-inputs]
    (validate-static-emission! source-var artifact seen))
  emission)

(defn- validate-static-emission!
  [source cached ^java.util.IdentityHashMap seen]
  (let [{:keys [source-snapshot] :as inputs} (:raster.compiler/emission-inputs cached)]
      (when-not (and (map? inputs) (map? source-snapshot)
                     (identical? source (:var source-snapshot)))
        (throw (ex-info "static code has no historical input lineage"
                        {:reason :unowned-static-emission-inputs :source source})))
      ;; Owner correspondence is checked BEFORE memoization: the same artifact
      ;; cannot be attached to another Var and bypass its historical owner.
      (when-not (and (= :emission-definition (:snapshot-kind source-snapshot))
                     (var-snapshot-current? source-snapshot))
        (throw (ex-info "static code no longer matches its emitted source definition"
                        {:reason :stale-static-emission-source :source source})))
      (case (.get seen cached)
        :checked cached
        :checking (throw (ex-info "static emission input lineage is cyclic"
                                  {:reason :cyclic-static-emission-inputs}))
        (do
          (.put seen cached :checking)
          (validate-emission-inputs! inputs seen)
          (.put seen cached :checked)
          cached))))

(defn assert-emission-inputs-current!
  "Validate historical input observations and recursive static-code lineage.
   Sequential reuse fence only; not concurrent mutation/ABA authentication."
  [emission]
  (validate-emission-inputs! emission (java.util.IdentityHashMap.)))

(defn prepare-emission-input-guard!
  "Validate immutable historical lineage once, retaining its live reuse checks.
   Each invocation still checks the ORIGINAL lookup sites, effective Var values
   and metadata, including every consumed static source. No epoch shortcut or
   refreshed observation certifies old code. Sequential fence only, like
   assert-emission-inputs-current!; not concurrent mutation/ABA protection."
  [emission]
  (assert-emission-inputs-current! emission)
  (let [seen (java.util.IdentityHashMap.)
        checks (atom [])]
    (letfn [(retain! [inputs]
              (let [snapshots (:dependency-snapshots inputs)]
                (swap! checks conj
                       (fn [] (every? var-snapshot-current? snapshots))))
              (doseq [{:keys [source-var artifact]} (:static-inputs inputs)]
                (let [nested (:raster.compiler/emission-inputs artifact)
                      snapshot (:source-snapshot nested)]
                  ;; Owner correspondence and acyclicity were validated above.
                  ;; Retain the source check even on a shared artifact edge.
                  (swap! checks conj
                         (fn [] (var-snapshot-current? snapshot)))
                  (when-not (.containsKey seen artifact)
                    (.put seen artifact true)
                    (retain! nested)))))]
      (retain! emission)
      (let [checks @checks]
        (fn []
          ;; Keep the full validator as the single diagnostic authority. The
          ;; immutable shape is specialized, not its live success/failure.
          (when-not (every? (fn [check] (check)) checks)
            (assert-emission-inputs-current! emission))
          emission)))))

(defn retryable-emission-change?
  "Lazy compilation may materialize an input definition during emission. Only
   these historical-input failures authorize a bounded fresh emission, never
   blessing the already emitted code with a new snapshot."
  [failure]
  (contains? #{:stale-emission-inputs :stale-static-emission-source
               :unstable-emission-inputs :unowned-static-emission-inputs}
             (:reason (ex-data failure))))

(defn assert-static-emission-current!
  "Validate one actual static artifact against its historical source and inputs.
   A fresh observation cannot certify an older unowned cache entry."
  [source cached]
  (validate-static-emission! source cached (java.util.IdentityHashMap.)))

(defn- retained-global-var [callee]
  (when (and (symbol? callee) (namespace callee))
    (when-let [source-ns (find-ns (symbol (namespace callee)))]
      (.findInternedVar ^clojure.lang.Namespace source-ns (symbol (name callee))))))

(defn- registered-definition
  "The live registration of the method `source-op`, a mangled function of the
   generic `operation`: its entry, source Var and implementation Var. The entry
   must still hold the roots of both."
  [operation source-op argument-count]
  (let [generic (retained-global-var operation)
        source (retained-global-var source-op)
        implementation-op (some-> source-op (str "-impl") symbol)
        receiver (retained-global-var implementation-op)
        table (:raster.core/dispatch-table (meta generic))]
    (when (and table source receiver (bound? source) (bound? receiver))
      (some
       (fn [{:keys [tags mangled-ns typed-impl target-fn] :as entry}]
         (let [metadata (meta source)
               params (:raster.core/deftm-params metadata)]
           (when (and (= source-op (symbol (str mangled-ns) (str (types/mangle (symbol (name operation)) tags))))
                      (some? typed-impl)
                      (identical? typed-impl (var-get receiver))
                      (identical? target-fn (var-get source))
                      (= tags (:raster.core/deftm-tags metadata))
                      (= argument-count (count params) (count tags)))
             {:entry entry :operation operation :implementation-op implementation-op
              :source-var source :generic-var generic :receiver-var receiver :parameters params :tags tags
              :return-tag (:raster.core/return-tag metadata)
              :source-body (:raster.core/deftm-source-body metadata)
              :walked-body (:raster.core/deftm-walked-body metadata)})))
       (get @table argument-count)))))

(defn selected-definition
  "Project the live registered definition of an already selected typed call.
   This is correspondence evidence, not a purity, type-inference or result
   presence rule. No method is selected from guessed operand types or invoked.
   Both the receiver and its delegated source root must still match registration.
   Unresolved/generic calls and legacy mutable-Var entries have no projection."
  [operation implementation-op argument-count]
  (let [implementation (str implementation-op)]
    (when (and (symbol? implementation-op) (.endsWith implementation "-impl"))
      (registered-definition operation (symbol (subs implementation 0 (- (count implementation) 5)))
                             argument-count))))

(defn direct-selected-definition
  "Correspondence for an already selected plain call of a mangled function,
   which goes to the implementation of the same method. The generic must have
   its producer-owned root and table, since the call may have been selected
   through it. This selects no overload, executes nothing and does not infer
   presence or argument types."
  [operation source-op argument-count]
  (let [generic (retained-global-var operation)
        {:keys [var table root]} (:raster.core/dispatch-owner (meta generic))]
    (when (and generic (identical? generic var)
               (identical? table (:raster.core/dispatch-table (meta generic)))
               (bound? generic) (identical? (var-get generic) root))
      (registered-definition operation source-op argument-count))))

(defn capture-source-entry
  "Capture ORIGINAL inputs at the actual compiler producer, before publication.
   This owner-private lineage is not a portable certificate or a type registry.
   Mutable walked metadata/cache output are deliberately not source identity.
   Nil means the supplied plan does not correspond to this retained definition."
  [source-var {:keys [params tags annotations source-body source-ns typed-interface return-tag]}]
  (when (and (var? source-var) (bound? source-var)
             (instance? clojure.lang.Namespace source-ns))
    (let [{:keys [value metadata]} (var-snapshot source-var)]
      (when (and (:raster.core/deftm metadata)
                 (identical? source-ns (:ns metadata))
                 (= (ns-name source-ns) (:raster.core/deftm-source-ns metadata))
                 (= params (:raster.core/deftm-params metadata))
                 (= tags (:raster.core/deftm-tags metadata))
                 (= annotations (:raster.core/deftm-annotations metadata))
                 (= return-tag (or (:raster.core/return-tag metadata) 'Object))
                 (some? source-body)
                 (identical? source-body (:raster.core/deftm-source-body metadata))
                 (some? typed-interface))
        {:source-var source-var :source-root value :source-name (:name metadata)
         :params params :tags tags :annotations annotations :source-body source-body
         :source-ns source-ns :typed-interface typed-interface :return-tag return-tag}))))

(defn source-entry-current?
  "Validate historical source-entry lineage, not a fresh proof around old code.
   Exact raw-body identity preserves its metadata. Body-entry carriers do not
   grant successful invocation, totality, result presence or conversion motion."
  [lineage]
  (boolean
   (when (map? lineage)
     (let [{:keys [source-var source-root source-ns source-name]} lineage]
       (and (var? source-var) (bound? source-var)
            (instance? clojure.lang.Namespace source-ns)
            (symbol? source-name) (nil? (namespace source-name))
            (identical? source-ns (find-ns (ns-name source-ns)))
            (identical? source-var (.findInternedVar ^clojure.lang.Namespace source-ns source-name))
            (identical? source-root (var-get source-var))
            (some? (capture-source-entry source-var lineage)))))))

(defn assert-source-entry-current!
  "Fence publication of an actual captured source entry; sequential, not ABA-safe."
  [lineage]
  (when-not (source-entry-current? lineage)
    (throw (ex-info "typed source entry changed during compilation"
                    {:reason :stale-definition-proof-input :source (:source-var lineage)})))
  true)

(defn observed-selected-definition
  "Optional owner-local definition projection, observed BEFORE deriving facts.
   The first lookup discovers Vars only; never analyze its captured source.
   Reselect after historical snapshots, validate them, and return only the
   reselected definition. Consumers retain the enclosing owner's final guard
   after their analysis. This is a sequential staleness fence, not an ABA proof.
   Selection is :typed for an invk receiver or :direct for a mangled call."
  [selection operation implementation-op argument-count]
  (let [select! (case selection :typed selected-definition :direct direct-selected-definition)]
    (when *emission-inputs*
      (when-let [initial (select! operation implementation-op argument-count)]
        (doseq [[v lookup] [[(:generic-var initial) operation]
                            [(:receiver-var initial) (:implementation-op initial)]
                            [(:source-var initial)
                             (symbol (str (:ns (meta (:source-var initial))))
                                     (str (:name (meta (:source-var initial)))))]]]
          (observe-definition-input! v (:ns (meta v)) lookup))
        (let [definition (select! operation implementation-op argument-count)]
          (assert-definition-inputs-current! @*emission-inputs*)
          (when (and definition
                     (every? #(identical? (get initial %) (get definition %))
                             [:generic-var :receiver-var :source-var]))
            definition))))))

(defn selected-parameter-carriers
  "Observe the actual JVM interface of an already selected, registered invk.

   Owner-private correspondence evidence, not overload selection or a type-tag
   presence rule. Primitive parameters are primitive only INSIDE this method,
   after original argument completion. Reference parameters remain nullable and
   the actual Object return is never upgraded from a logical return annotation.
   The caller must establish that this is the source entry/call being analyzed,
   retain the owning definition observations, and preserve operand completion.
   No interface is generated, method invoked or registry added."
  [operation implementation-op argument-count]
  (when *emission-inputs*
    (when-let [{:keys [entry tags parameters] :as definition}
               (observed-selected-definition :typed operation implementation-op argument-count)]
      (let [{:keys [iface-name iface-class param-tags]}
            (get @types/fn-interface-by-name (:typed-iface entry))
            expected-tags (mapv types/tag->iface-type tags)
            expected-carriers (mapv types/tag->java-class expected-tags)]
        (when (and (= iface-name (:typed-iface entry))
                   (= expected-tags param-tags)
                   (class? iface-class) (.isInterface ^Class iface-class)
                   (.isInstance ^Class iface-class (:typed-impl entry))
                   (every? class? expected-carriers))
          (let [methods (filter #(= "invk" (.getName ^java.lang.reflect.Method %))
                                (.getDeclaredMethods ^Class iface-class))]
            (when (= 1 (count methods))
              (let [^java.lang.reflect.Method method (first methods)
                    carriers (vec (.getParameterTypes method))]
                (when (and (= expected-carriers carriers)
                           (= argument-count (count parameters) (count carriers))
                           (not (.isVarArgs method))
                           (not (java.lang.reflect.Modifier/isStatic (.getModifiers method))))
                  (assert-definition-inputs-current! @*emission-inputs*)
                  (when (identical? entry
                                    (:entry (selected-definition operation implementation-op argument-count)))
                    {:definition definition :invocation-method method
                     :parameters parameters :parameter-carriers carriers
                     :result-carrier (.getReturnType method)}))))))))))

(defn- usable-emission?
  "Optional analyses may abstain on unavailable historical evidence. Execution
   and publication still use the throwing guards; invariant failures propagate."
  [emission]
  (try
    (assert-emission-inputs-current! emission)
    true
    (catch clojure.lang.ExceptionInfo failure
      (if (or (retryable-emission-change? failure)
              (= :missing-emission-input-observations (:reason (ex-data failure))))
        false
        (throw failure)))))

(defn selected-source-entry-carriers
  "Project primitive formal facts INSIDE an exact retained typed source entry.
   Cold jit-spec and warm owned emission must correspond to the same source Var
   supplied by the frontend. Never compile/invoke merely to acquire evidence.
   Original argument completion stays outside these facts; reference formals
   remain nullable and the interface's Object result remains Object. Requires
   the existing enclosing definition owner and its final publication guard."
  [operation implementation-op argument-count expected-source-var]
  (when-let [{:keys [definition parameters parameter-carriers] :as projection}
             (selected-parameter-carriers operation implementation-op argument-count)]
    (let [{:keys [source-var receiver-var entry tags]} definition
          metadata (meta receiver-var)
          spec (:raster.core/jit-spec metadata)
          emission (:raster.core/bytecode-emission metadata)
          source-ns (:ns (meta source-var))
          lineage
          (when (identical? expected-source-var source-var)
            (if spec
              (when (and (symbol? (:mangled-sym spec))
                         (identical? source-var (ns-resolve source-ns (:mangled-sym spec)))
                         (= (ns-name source-ns) (:source-ns-name spec)))
                (capture-source-entry
                 source-var (assoc spec :source-ns source-ns
                                        :typed-interface (:typed-iface-name spec))))
              (when (and (= :jvm-bytecode (:backend emission))
                         (identical? (:typed-impl entry) (:implementation emission))
                         (= parameters (:params emission)) (= tags (:tags emission))
                         (= (str (:typed-iface entry)) (str (:typed-interface emission))))
                (when (and (source-entry-current? (:source-entry emission))
                           (usable-emission? emission))
                  (:source-entry emission)))))]
      (when (and lineage (identical? source-var (:source-var lineage))
                 (= parameters (:params lineage)) (= tags (:tags lineage))
                 (= (str (:typed-iface entry)) (str (:typed-interface lineage))))
        (assert-definition-inputs-current! @*emission-inputs*)
        (assoc projection :scope :typed-source-body-entry :source-entry lineage
               :pending-source? (boolean spec) :emission (when-not spec emission)
               :parameter-facts
               (zipmap parameters
                       (mapv (fn [^Class carrier]
                               {:carrier carrier :presence (if (.isPrimitive carrier) :present :unknown)})
                             parameter-carriers)))))))

(defn selected-definition-body
  "Historical body for an already observed selected definition, never current
   walked metadata: the source of a method that is not compiled yet, and else
   the body its implementation was emitted from.
   Missing historical evidence abstains without compiling or invoking anything."
  [{:keys [source-var operation implementation-op parameters] :as definition}]
  (when (and *emission-inputs* definition)
    (let [{lineage :source-entry :keys [pending-source? emission]}
          (selected-source-entry-carriers operation implementation-op (count parameters) source-var)
          body (when (and (identical? source-var (:source-var lineage))
                          (identical? (:source-body definition) (:source-body lineage))
                          (source-entry-current? lineage))
                 (if pending-source? (:source-body lineage) (:body emission)))]
      (when (seq body)
        (assert-definition-inputs-current! @*emission-inputs*)
        {:body body :parameters (:params lineage) :tags (:tags lineage)
         :source-var source-var :source-ns (:source-ns lineage)
         :pending-source? (boolean pending-source?)
         :dependency-snapshots (:dependency-snapshots emission)}))))

(defn observed-body-operation
  "Resolve a nonlexical call only with the selected body's lookup authority.
   Pending source may observe current resolution before its eventual compilation.
   An already compiled body needs its ORIGINAL lookup edge; a current namespace
   mapping cannot certify old code. Retain accepted historical inputs in the new
   artifact's existing owner. Missing legacy edges abstain."
  [{:keys [source-ns pending-source? dependency-snapshots]} operation locals]
  (when (and *emission-inputs* (instance? clojure.lang.Namespace source-ns)
             (symbol? operation) (not (special-symbol? operation))
             (not= '.invk operation) (not (contains? locals operation)))
    (let [lookup [source-ns operation]
          historical (when-not pending-source?
                       (some #(when (contains? (:lookups %) lookup) %) dependency-snapshots))
          v (if pending-source?
              (ns-resolve source-ns operation)
              (:var historical))]
      (when (and (var? v)
                 (or pending-source? (var-snapshot-current? historical)))
        (observe-definition-input! v source-ns operation)
        ;; Never refresh an old snapshot merely because a new observation was
        ;; possible. Both owners must describe the same historical lookup.
        (when (or pending-source? (var-snapshot-current? historical))
          (assert-definition-inputs-current! @*emission-inputs*)
          (let [metadata (if pending-source?
                           (get-in @*emission-inputs* [:definition-proofs v :metadata])
                           (:metadata historical))]
            (symbol (str (ns-name (:ns metadata))) (str (:name metadata)))))))))

(def ^:dynamic *compilation-classloader*
  "When bound, ALL defineClass calls during BC compilation use this DCL.
  Prevents class identity mismatches from nested eval/require."
  nil)

(def ^:dynamic *bytecode-compiler*
  "When bound, compile-typed-impl! function for lazy JIT bytecode upgrade.
  Set by bytecode.clj at load time. Used by core.clj's do-bytecode-upgrade!."
  nil)
