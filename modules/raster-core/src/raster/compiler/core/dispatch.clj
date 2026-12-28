(ns raster.compiler.core.dispatch
  "Dispatch engine for the raster typed multiple dispatch system.

  Contains:
  - MethodEntry record and dispatch table management
  - Subtype registry
  - Auto-specialization (JIT-style lazy specialization for Object[] args)
  - Generic function management
  - register-method! — the core registration API

  Uses :raster.core/ qualified keywords for metadata to maintain
  compatibility with bytecode.clj and tooling/inspect.clj."
  (:require [clojure.string :as str]
            [clojure.walk]
            [raster.compiler.core.applicability :as app]
            [raster.compiler.core.dispatch-errors :as errors]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.method-entry]
            [raster.compiler.core.selection]
            [raster.compiler.core.tensor-class :as tensor]
            [raster.compiler.core.typed-dispatch :as typed-dispatch]
            [raster.compiler.core.world :as world])
  (:import [java.util.concurrent.atomic AtomicReference]
           [raster.compiler.core.selection Selection]))

;; ================================================================
;; Calls that are selected when they run
;; ================================================================

(defn warn-on-boxed-dispatch? []
  (when-let [v (resolve 'raster.core/*warn-on-boxed-dispatch*)] @v))

(defn warn-boxed-call
  "Say of the call `form` of `callee` that it is selected when it runs, where
  `raster.core/*warn-on-boxed-dispatch*` asks for it. `reason` may be a delay."
  [callee form reason]
  (when (warn-on-boxed-dispatch?)
    (let [{:keys [file line]} (meta form)]
      (binding [*out* *err*]
        (println (str "Boxed dispatch call to `" callee "`" (when file (str " (" file ":" line ")"))
                      " — " (force reason)))))))

;; ================================================================
;; Method Entry & Dispatch Table
;; ================================================================

(defn- tag-specificity
  "Higher = more specific type. Object = 0."
  [tag]
  (let [cls (types/tag->check-class tag)
        base (if (= cls Object) 0 (inc (count (supers cls))))]
    (if (types/compound-tag? tag)
      (+ base (count (types/compound-tag-params tag)))
      base)))

(defn make-method-entry
  "Create a MethodEntry from tags and the specialized function."
  ([tags target-fn]
   (make-method-entry tags target-fn nil nil nil nil nil))
  ([tags target-fn typed-impl typed-iface]
   (make-method-entry tags target-fn typed-impl typed-iface nil nil nil))
  ([tags target-fn typed-impl typed-iface typed-target-fn]
   (make-method-entry tags target-fn typed-impl typed-iface typed-target-fn nil nil))
  ([tags target-fn typed-impl typed-iface typed-target-fn warning-meta]
   (make-method-entry tags target-fn typed-impl typed-iface typed-target-fn warning-meta nil))
  ([tags target-fn typed-impl typed-iface typed-target-fn warning-meta mangled-ns]
   (when (var? typed-impl)
     (throw (ex-info "MethodEntry requires a concrete typed implementation, not a Var"
                     {:reason :method-entry-mutable-implementation :tags tags})))
   {:tags tags
    :arity (count tags)
    :check-classes (mapv types/tag->check-class tags)
    :target-fn target-fn
    :specificity (reduce + (map tag-specificity tags))
    :typed-impl typed-impl
    ;; What the function objects of the generic call: the implementation of the
    ;; moment, shared by all of them.
    :receiver (when typed-impl (AtomicReference. typed-impl))
    :typed-iface typed-iface
    :typed-target-fn typed-target-fn
    :warning-meta warning-meta
    :has-compound-tags (boolean (some types/compound-tag? tags))
    :mangled-ns mangled-ns}))

;; ================================================================
;; Subtype Registry
;; ================================================================

(def subtype-registry app/subtype-registry)

(defn register-subtype!
  "Register an external class as a subtype of an abstract type."
  [child-class parent-abstract]
  (when-not (contains? (get @subtype-registry child-class) parent-abstract)
    (swap! subtype-registry update child-class (fnil conj #{}) parent-abstract)
    (world/advance!))
  @subtype-registry)

(def numeric-widening
  "JVM numeric widening conversions. Canonical copy in types.clj."
  types/numeric-widening)

(defn check-type
  "Check if arg matches expected-cls, considering instanceof, widening,
  and subtype registry."
  [^Class expected-cls arg]
  (cond
    (nil? arg) (not (.isPrimitive expected-cls))
    (instance? expected-cls arg) true
    :else
    (or (when-let [wider (get numeric-widening (class arg))]
          (contains? wider expected-cls))
        (and (contains? @types/fn-interface-by-name (symbol (.getName expected-cls)))
             (instance? clojure.lang.IFn arg))
        (app/assignable-from? expected-cls (class arg)))))

(def assignable-from? app/assignable-from?)

(defn- shape-matches?
  "Check if arg's runtime shape matches compound tag parameters."
  [tag arg]
  (if-let [params (types/compound-tag-params tag)]
    (and (satisfies? types/Shaped arg)
         (= (vec params) (types/shape arg)))
    true))

(defn- takes?
  "Whether a parameter with this tag and check class takes arg. Double and
  java.lang.Double share a check class, but only the second is passed as a
  reference and can be nil."
  [tag check-class arg]
  (if (nil? arg)
    (not (contains? types/primitive-info tag))
    (check-type check-class arg)))

(defn- entry-takes? [entry i arg]
  (takes? (nth (:tags entry) i) (nth (:check-classes entry) i) arg))

(defn- entry-matches?
  "Does this method entry match the given argument types?"
  [entry args]
  (let [n (:arity entry)]
    (when (= n (count args))
      (if (:has-compound-tags entry)
        (let [tags (:tags entry)]
          (loop [i 0]
            (if (>= i n)
              true
              (let [arg (nth args i)]
                (if (and (entry-takes? entry i arg)
                         (shape-matches? (nth tags i) arg))
                  (recur (inc i))
                  false)))))
        (loop [i 0]
          (if (>= i n)
            true
            (if (entry-takes? entry i (nth args i))
              (recur (inc i))
              false)))))))

(defn- entry-target
  "The function every call of this method runs."
  [entry]
  (or (:typed-target-fn entry) (:target-fn entry)))

(defn- invoke-entry
  "Invoke a matched method entry with the given args."
  [entry a0 a1 a2 a3 args n]
  (let [f (entry-target entry)]
    (case n
      0 (f)
      1 (f a0)
      2 (f a0 a1)
      3 (f a0 a1 a2)
      4 (f a0 a1 a2 a3)
      5 (f a0 a1 a2 a3 (nth args 4))
      6 (f a0 a1 a2 a3 (nth args 4) (nth args 5))
      7 (f a0 a1 a2 a3 (nth args 4) (nth args 5) (nth args 6))
      8 (f a0 a1 a2 a3 (nth args 4) (nth args 5) (nth args 6) (nth args 7))
      (apply f args))))

(defn- throw-no-method [fn-name args table]
  (errors/throw-no-method fn-name args table @subtype-registry))

(def ^:dynamic *trace-dispatch*
  "When true, dispatch calls print tracing info."
  false)

;; ================================================================
;; Auto-specialization
;; ================================================================

;; {:revision r, :caches {generic name -> atom of {[method function, element
;; class] -> state}}}. The function identifies one definition of one signature.
;; A specialization can contain the code of any generic it calls, so it holds in
;; one world. A later world has new caches, and a compile in flight completes in
;; a cache that nobody reads.
(defonce ^:private specialization-cache (atom nil))

(def ^:dynamic *auto-specialize*
  "When true (default), deftm dispatch auto-specializes methods with Object[]."
  true)

(def ^:dynamic *auto-specialization-limit*
  "Maximum automatic element-class specializations retained per generic function (default 32).
   Pending and failed attempts count toward the limit. At capacity dispatch uses its existing
   generic method; zero disables new attempts. This does not bound manually compiled methods,
   the number of generic functions, or total JVM classloader memory."
  32)

(defn- claim-specialization!
  [cache-atom key]
  (let [limit *auto-specialization-limit*]
    (when-not (and (integer? limit) (<= 0 limit))
      (throw (ex-info "automatic specialization limit must be a nonnegative integer"
                      {:reason :auto-specialization-limit :limit limit})))
    (loop []
      (let [entries @cache-atom
            claim (Object.)]
        (cond
          (contains? entries key) nil
          (<= limit (count entries)) nil
          (compare-and-set! cache-atom entries
                            (assoc entries key {:fn nil :pending? true :claim claim})) claim
          :else (recur))))))

(defn- complete-specialization!
  [cache-atom key claim compiled]
  (swap! cache-atom
         (fn [entries]
           ;; Clearing/redefining a function revokes its old claims. An old compiler task must
           ;; not repopulate the cleared cache or overwrite a newly admitted specialization.
           (if (identical? claim (get-in entries [key :claim]))
             (assoc entries key {:fn compiled :pending? false})
             entries))))

(defn- get-specialization-cache [fn-key]
  (let [revision (world/revision)
        known #(when (= revision (:revision %)) (get (:caches %) fn-key))]
    (or (known @specialization-cache)
        (get-in (swap! specialization-cache
                       (fn [cache]
                         ;; A later world has its caches already: this call goes without.
                         (if (or (known cache) (< revision (long (:revision cache -1))))
                           cache
                           {:revision revision
                            :caches (assoc (when (= revision (:revision cache)) (:caches cache))
                                           fn-key (atom {}))})))
                [:caches fn-key])
        (atom {}))))

(defn- specialization-key [entry elem-class]
  [(:target-fn entry) elem-class])

(defn- has-objects-tag? [entry]
  (some #{'objects} (:tags entry)))

(def ^:private object-array-class (class (object-array 0)))

(defn- one-element-class
  "The class of every element, given `found` for the elements before them.
  false when there are several, a nil or an array."
  [^objects elements found]
  (let [n (alength elements)]
    (loop [i 0 found found]
      (if (= i n)
        found
        (let [^Class cls (class (aget elements i))]
          (cond
            (nil? cls) false
            (identical? cls found) (recur (inc i) found)
            (or found (.isArray cls)) false
            :else (recur (inc i) cls)))))))

(defn- detect-element-type
  "The class that all elements of all Object[] arguments share, or nil. A
  primitive array has a fixed element type and takes the parametric path."
  [entry a0 a1 a2 a3 args]
  (let [tags (:tags entry)]
    (loop [i 0 found nil]
      (cond
        (false? found) nil
        (= i (count tags)) found
        :else
        (let [arg (when (= 'objects (nth tags i))
                    (case (int i) 0 a0 1 a1 2 a2 3 a3 (nth args i)))]
          (recur (inc i)
                 (if (instance? object-array-class arg) (one-element-class arg found) found)))))))

(def ^:private specialize-fn!
  "The specializer. It walks source, and the walker selects methods here."
  (delay (requiring-resolve 'raster.compiler.core.specialize/specialize-fn!)))

(defn- try-auto-specialize!
  "Compile the method for one element class in the background and remember
  the result. Returns the compiled function once there is one."
  [dispatch-var entry elem-class cache-atom]
  (let [key (specialization-key entry elem-class)
        cached (get @cache-atom key)]
    (cond
      (:fn cached) (:fn cached)
      (:pending? cached) nil
      :else
      (when-let [claim (claim-specialization! cache-atom key)]
        (let [var-ns (the-ns (:ns (meta dispatch-var)))]
          (future
            (try
              (binding [*ns* var-ns]
                (let [spec-sym (@specialize-fn!
                                dispatch-var {:tags (:tags entry) :element-class elem-class :ns-obj var-ns})]
                  (complete-specialization! cache-atom key claim
                                            (some->> spec-sym (ns-resolve var-ns) deref))))
              (catch Exception e
                (complete-specialization! cache-atom key claim nil)
                (binding [*out* *err*]
                  (println (str "Auto-specialization failed for " (:name (meta dispatch-var))
                                " [" (.getName ^Class elem-class) "]: " (.getMessage e))))))))
        nil))))

(declare try-parametric-dispatch)

(defn parametric-priority?
  "Runtime template selection precedes only an absent method or all-Object fallback."
  [entry]
  (or (nil? entry) (every? #(= 'Object %) (:tags entry))))

(defn- select-logical [methods classes values]
  (app/select (filterv #(entry-matches? % values) methods) classes))

(defn matching-entry
  "Select a registered entry from one indexed arity snapshot without
  invoking a target or specializing a template. Used to guard linked calls."
  [methods values]
  (if (app/logical? methods)
    (let [classes (mapv class values)]
      (or (app/exact-method methods classes)
          (select-logical methods classes values)))
    (first (filter #(entry-matches? % values) methods))))

(defn- dispatch-arity
  [fn-name methods a0 a1 a2 a3 args n dispatch-table dispatch-var]
  (loop [ms (if (app/logical? methods)
              (let [classes (case n
                              1 [(class a0)]
                              2 [(class a0) (class a1)]
                              3 [(class a0) (class a1) (class a2)]
                              (mapv class args))]
                (if-let [exact (app/exact-method methods classes)]
                  (list exact)
                  (let [xs (case n 1 [a0] 2 [a0 a1] 3 [a0 a1 a2] (vec args))]
                    (when-let [m (select-logical methods classes xs)]
                      (list m)))))
              (seq methods))]
    (if-not ms
      ;; No concrete match — try parametric specialization before throwing
      (let [full-args (case n 0 [] 1 [a0] 2 [a0 a1] 3 [a0 a1 a2]
                            4 [a0 a1 a2 a3] (vec args))
            qname (when dispatch-var
                    (let [m (meta dispatch-var)]
                      (symbol (str (ns-name (:ns m))) (str (:name m)))))]
        (if-let [boxed (when qname
                         (try-parametric-dispatch qname full-args))]
          (::result boxed)
          (throw-no-method fn-name full-args dispatch-table)))
      (let [m (first ms)]
        (if (or (app/logical? methods)
                (case n
                  1 (and (entry-takes? m 0 a0)
                         (or (not (:has-compound-tags m))
                             (shape-matches? (nth (:tags m) 0) a0)))
                  2 (and (entry-takes? m 0 a0)
                         (entry-takes? m 1 a1)
                         (or (not (:has-compound-tags m))
                             (and (shape-matches? (nth (:tags m) 0) a0)
                                  (shape-matches? (nth (:tags m) 1) a1))))
                  3 (and (entry-takes? m 0 a0)
                         (entry-takes? m 1 a1)
                         (entry-takes? m 2 a2)
                         (or (not (:has-compound-tags m))
                             (and (shape-matches? (nth (:tags m) 0) a0)
                                  (shape-matches? (nth (:tags m) 1) a1)
                                  (shape-matches? (nth (:tags m) 2) a2))))
                  (entry-matches? m (case n 0 [] 4 [a0 a1 a2 a3] args))))
          (do
            (when *trace-dispatch*
              (let [arg-types (case n 0 [] 1 [(type a0)] 2 [(type a0) (type a1)]
                                    3 [(type a0) (type a1) (type a2)]
                                    (mapv type (case n 4 [a0 a1 a2 a3] args)))]
                (println (str "DISPATCH " fn-name " "
                              (mapv errors/format-type-name arg-types)
                              " -> " (str/join " " (map name (:tags m)))
                              " [specificity=" (:specificity m) "]"))))
            (cond
              ;; Auto-specialize for array element types
              (and *auto-specialize* dispatch-var (has-objects-tag? m))
              (if-let [elem-class (detect-element-type m a0 a1 a2 a3 args)]
                (let [fn-key (let [vm (meta dispatch-var)]
                               (symbol (str (ns-name (:ns vm))) (str (:name vm))))
                      cache-atom (get-specialization-cache fn-key)
                      f (try-auto-specialize! dispatch-var m elem-class cache-atom)]
                  (if f
                    (case n 1 (f a0) 2 (f a0 a1) 3 (f a0 a1 a2)
                          4 (f a0 a1 a2 a3) (apply f args))
                    (invoke-entry m a0 a1 a2 a3 args n)))
                (invoke-entry m a0 a1 a2 a3 args n))

              ;; Try parametric dispatch before generic Object catch-all.
              ;; When the only match is [Object, Object, ...], a parametric template
              ;; (e.g., [Dual, Dual] with All [T]) may provide a more specific method.
              (and dispatch-var (parametric-priority? m))
              (let [full-args (case n 0 [] 1 [a0] 2 [a0 a1] 3 [a0 a1 a2]
                                    4 [a0 a1 a2 a3] (vec args))
                    qname (let [mv (meta dispatch-var)]
                            (symbol (str (ns-name (:ns mv))) (str (:name mv))))]
                (if-let [boxed (try-parametric-dispatch qname full-args)]
                  (::result boxed)
                  (invoke-entry m a0 a1 a2 a3 args n)))

              :else
              (invoke-entry m a0 a1 a2 a3 args n)))
          (recur (next ms)))))))

;; ================================================================
;; Generic Function Management
;; ================================================================

(defonce dispatch-tables (atom {}))

(defn publish-dispatch!
  "Publish an actually constructed dispatcher with its existing table owner.
   Queries must never bless an arbitrary current Var root after replacement.
   This is sequential correspondence, not an atomic concurrent mutation fence.
   With derived?, another function in the Var, as under `with-redefs`, stays: the
   function object of the generic reads the same table."
  [fn-var dispatcher table derived?]
  (locking fn-var
    (let [{:keys [root]} (:raster.core/dispatch-owner (meta fn-var))]
      (when (or (not derived?) (nil? root) (identical? root (.getRawRoot ^clojure.lang.Var fn-var)))
        (if derived?
          (world/put-derived! fn-var dispatcher)
          (alter-var-root fn-var (constantly dispatcher)))
        (alter-meta! fn-var assoc :raster.core/dispatch-table table
                     :raster.core/dispatch-owner {:var fn-var :root dispatcher :table table}))))
  fn-var)

(defn- gf-key [ns-sym fn-name]
  (symbol (str ns-sym) (str fn-name)))

(defn- get-or-create-table! [k]
  (or (get @dispatch-tables k)
      (do (swap! dispatch-tables
                 (fn [m] (if (contains? m k) m (assoc m k (atom {})))))
          (get @dispatch-tables k))))

(defn live-table
  "The method table atom of the generic in the Var v, nil for any other Var.
  A question of the basis: while the root of v is not the function object of
  that table, as under `with-redefs`, v holds an ordinary function."
  [v]
  ;; That there is no table is an answer too. The Vars of Clojure are fixed.
  (when (or (:raster.core/dispatch-table (meta v))
            (and (var? v) (not= 'clojure.core (some-> (:ns (meta v)) ns-name))))
    (world/ask v :dispatcher
               (fn []
                 (let [{:raster.core/keys [dispatch-table dispatch-owner]} (meta v)]
                   (when (or (nil? dispatch-owner)
                             (and (identical? dispatch-table (:table dispatch-owner))
                                  (identical? (:root dispatch-owner) (.getRawRoot ^clojure.lang.Var v))))
                     dispatch-table))))))

(defn method-arity?
  "Whether the generic in v has a registered method with n parameters."
  [v n]
  (world/ask v [:arity n] #(boolean (seq (get @(:raster.core/dispatch-table (meta v)) n)))))

(defn method-at
  "The registered method of the generic in v with parameters of exactly `tags`."
  [v tags]
  (first (filter #(= tags (:tags %))
                 (some-> (:raster.core/dispatch-table (meta v)) deref (get (count tags))))))

(defn backing-var
  "The Var of the mangled function of a method of the generic in v: in the
  namespace that defined the method, which can be another one than that of v."
  [v {:keys [tags mangled-ns]}]
  (let [{scope :ns n :name} (meta v)]
    (when-let [scope (if mangled-ns (find-ns mangled-ns) scope)]
      (when-let [found (.findInternedVar ^clojure.lang.Namespace scope (symbol (str (types/mangle n tags))))]
        ;; A namespace can define methods of two generics with the same name.
        (when (contains? #{nil (symbol v)} (:raster.core/generic (meta found))) found)))))

(defn owning-table
  "The method table atom of the generic that the method in a backing Var belongs to."
  [method-var]
  (get @dispatch-tables (:raster.core/generic (meta method-var))))

(defn owning-generic
  "The Var of that generic: what follows from a method is told through it."
  [method-var]
  (when-let [generic (:raster.core/generic (meta method-var))]
    (when-let [scope (find-ns (symbol (namespace generic)))]
      (let [v (.findInternedVar ^clojure.lang.Namespace scope (symbol (name generic)))]
        (when (:raster.core/dispatch-table (meta v)) v)))))

(defn source-lookups
  "The Vars the source names in `body` resolve to in `source-ns`: what these
  names mean in this definition, whatever is referred or aliased there later.
  Collect only resolved source names, without the parameters. This is
  conservative for other lexical shadows, never dispatch."
  [source-ns body params]
  (into {} (keep (fn [x]
                   (when (and (symbol? x) (not (some #{x} params)))
                     (when-let [v (ns-resolve source-ns x)]
                       (when (var? v) [x v])))))
        (tree-seq coll? seq body)))

(defn check-lookups!
  "Refuse to compile the source of `definition` where one of its names means
  another Var by now: the text no longer says what was defined."
  [source-ns lookups definition]
  (when-let [moved (seq (for [[sym target] lookups :when (not (identical? target (ns-resolve source-ns sym)))] sym))]
    (throw (ex-info (str "`" (first moved) "` in `" definition "` of " (ns-name source-ns)
                         " means another Var than when it was defined. Evaluate the definition again.")
                    {:reason :moved-names :definition definition :ns (ns-name source-ns) :names (vec moved)}))))

(defn method-identity
  "What tells a method of a generic from its others: its tags, or for one made
  from a template the template with its bindings. A method that is made from a
  template is no other choice than the template."
  [{:keys [tags warning-meta annotations]}]
  (or annotations (::parametric-annotations warning-meta) tags))

(defn- types-overlap? [^Class a ^Class b]
  (or (assignable-from? a b)
      (assignable-from? b a)
      (and (.isInterface a) (.isInterface b))))

(defn methods-ambiguous?
  [a b]
  (let [ca (:check-classes a) cb (:check-classes b) n (:arity a)]
    (when (= n (:arity b))
      (and (every? true? (map types-overlap? ca cb))
           (not (app/narrower? a b))
           (not (app/narrower? b a))))))

(defn- ifn-interface-tag?
  "True if tag names an auto-generated IFn__ typed dispatch interface.
   These are internal — ambiguity with user types is expected and harmless."
  [tag]
  (and (symbol? tag)
       (let [n (name tag)]
         (or (.startsWith n "IFn__")
             (.contains n ".IFn__")))))

(defn- check-ambiguities! [fn-name methods new-entry]
  (doseq [existing methods]
    (when (and (not= (:tags existing) (:tags new-entry))
               (methods-ambiguous? existing new-entry)
               ;; Suppress for auto-generated IFn__ interfaces
               (not (some ifn-interface-tag? (:tags existing)))
               (not (some ifn-interface-tag? (:tags new-entry)))
               (not (types/warning-suppressed? (:warning-meta existing) :ambiguous-methods))
               (not (types/warning-suppressed? (:warning-meta new-entry) :ambiguous-methods)))
      (types/emit-warning! (:warning-meta new-entry) :ambiguous-methods
                           (str "WARNING: Ambiguous methods for `" fn-name "`:\n"
                                "  " (:tags existing) " [specificity=" (:specificity existing) "]\n"
                                "  " (:tags new-entry) " [specificity=" (:specificity new-entry) "]\n"
                                "  Define a more specific method to resolve.")))))

(defn arrange-methods
  "The methods of one arity in the order and with the index selection uses."
  [methods]
  (app/index-methods
   (vec (sort (fn [a b]
                (let [sa (:specificity a) sb (:specificity b)]
                  (cond
                    (> sa sb) -1
                    (< sa sb) 1
                    (app/narrower? a b) -1
                    (app/narrower? b a) 1
                    :else 0)))
              methods))))

(defn- add-method!
  ([fn-name table-atom tags target-fn]
   (add-method! fn-name table-atom tags target-fn nil nil nil nil nil))
  ([fn-name table-atom tags target-fn typed-impl typed-iface]
   (add-method! fn-name table-atom tags target-fn typed-impl typed-iface nil nil nil))
  ([fn-name table-atom tags target-fn typed-impl typed-iface typed-target-fn]
   (add-method! fn-name table-atom tags target-fn typed-impl typed-iface typed-target-fn nil nil))
  ([fn-name table-atom tags target-fn typed-impl typed-iface typed-target-fn warning-meta]
   (add-method! fn-name table-atom tags target-fn typed-impl typed-iface typed-target-fn warning-meta nil))
  ([fn-name table-atom tags target-fn typed-impl typed-iface typed-target-fn warning-meta mangled-ns]
   (let [arity (count tags)
         entry (make-method-entry tags target-fn typed-impl typed-iface typed-target-fn warning-meta mangled-ns)
         ;; A function object made before calls the new definition too, also
         ;; when the method was removed in between.
         place [::receivers [tags typed-iface]]
         receiver (when typed-impl (get-in (meta @table-atom) place))
         entry (cond-> entry receiver (assoc :receiver receiver))]
     (swap! table-atom
            (fn [table]
              (cond-> (update table arity
                              (fn [methods]
                                (let [without (vec (remove #(= (:tags %) tags) (or methods [])))]
                                  (check-ambiguities! fn-name without entry)
                                  (arrange-methods (conj without entry)))))
                (:receiver entry) (vary-meta assoc-in place (:receiver entry)))))
     (when receiver (.set ^AtomicReference receiver typed-impl)))))

(defn- release-receivers!
  "Empty the receivers of removed methods: a typed call through a function
  object made before goes to the generic (`typed-dispatch/make-typed-dispatch`)."
  [table]
  (let [present (into #{} (comp (mapcat val) (map (juxt :tags :typed-iface))) table)]
    (doseq [[method ^AtomicReference receiver] (::receivers (meta table)) :when (not (present method))]
      (.set receiver nil))))

(defn- selected-target
  "The target every call with these argument classes reaches, or nil when the
  selection needs more than classes: shapes, element types, templates, nil
  or a function used as a typed function."
  [methods values]
  (when-not (or (some nil? values)
                (some #(instance? clojure.lang.IFn %) values)
                (some :has-compound-tags methods))
    (when-let [m (matching-entry methods values)]
      (when-not (or (parametric-priority? m) (has-objects-tag? m))
        (entry-target m)))))

(def ^:private selection-slots 16)

(defn- selection
  "The remembered selection for one arity snapshot and argument classes. It
  is replaced when the methods, the subtype registry or the classes differ."
  [^objects slots methods a0 a1 a2 n]
  (let [c0 (class a0) c1 (class a1) c2 (class a2)
        subtypes @subtype-registry
        slot (bit-and (unchecked-add-int (unchecked-multiply-int 31 (System/identityHashCode c0))
                                         (unchecked-add-int (unchecked-multiply-int 7 (System/identityHashCode c1))
                                                            (System/identityHashCode c2)))
                      (dec (long selection-slots)))
        ^Selection found (aget slots slot)]
    (if (and found
             (identical? methods (.-methods found)) (identical? subtypes (.-subtypes found))
             (identical? c0 (.-c0 found)) (identical? c1 (.-c1 found)) (identical? c2 (.-c2 found)))
      found
      (let [values (case (int n) 1 [a0] 2 [a0 a1] 3 [a0 a1 a2])
            made (Selection. methods subtypes c0 c1 c2 (selected-target methods values))]
        (aset slots slot made)
        made))))

(defn- chain
  "Whether f holds for each neighbouring pair, as clojure.core/< does.
  Refused for links that are no Boolean, such as a symbolic comparison."
  [fn-name f args]
  (loop [[a & [b :as more]] args]
    (let [link (f a b)]
      (cond (not (boolean? link))
            (throw (ex-info (str "`" fn-name "` with " (count args) " arguments needs Boolean results, but it returned "
                                 (if (nil? link) "nil" (str "a " (.getName (class link))))
                                 " for two of them. Combine binary comparisons instead.")
                            {:reason :non-boolean-chain :name fn-name :args [a b] :result link}))
            (and link (next more)) (recur more)
            :else link))))

(defn- variadic
  "What a call with more arguments than any method means, see set-variadic!.
  It is kept on the method table itself, so both change together."
  [table]
  (::variadic (meta table)))

(defn make-dispatch-fn
  "Create a dispatch function that reads from the dispatch table atom.
  `target-ns` is the namespace that defines the generic."
  ([fn-name table-atom]
   (make-dispatch-fn fn-name table-atom nil))
  ([fn-name table-atom target-ns]
   (let [dispatch-var-ref (delay (when target-ns (ns-resolve target-ns fn-name)))
         slots1 (object-array selection-slots)
         slots2 (object-array selection-slots)
         slots3 (object-array selection-slots)
         target (fn [slots methods a0 a1 a2 n]
                  (when-not *trace-dispatch*
                    (.-target ^Selection (selection slots methods a0 a1 a2 n))))
         template (fn [args]
                    (if-let [boxed (when-let [v @dispatch-var-ref]
                                     (let [m (meta v)]
                                       (try-parametric-dispatch
                                        (symbol (str (ns-name (:ns m))) (str (:name m))) args)))]
                      (::result boxed)
                      (throw-no-method fn-name args table-atom)))
         more-args (fn [dispatch table args]
                     (case (when (get table 2) (variadic table))
                       :fold (reduce dispatch args)
                       :chain (chain fn-name dispatch args)
                       (template args)))]
     (fn raster-dispatch
       ([]
        (if-let [ms (get @table-atom 0)]
          (invoke-entry (first ms) nil nil nil nil nil 0)
          (throw-no-method fn-name [] table-atom)))
       ([a0]
        (if-let [ms (get @table-atom 1)]
          (if-let [f (target slots1 ms a0 nil nil 1)]
            (f a0)
            (dispatch-arity fn-name ms a0 nil nil nil nil 1 table-atom @dispatch-var-ref))
          (template [a0])))
       ([a0 a1]
        (if-let [ms (get @table-atom 2)]
          (if-let [f (target slots2 ms a0 a1 nil 2)]
            (f a0 a1)
            (dispatch-arity fn-name ms a0 a1 nil nil nil 2 table-atom @dispatch-var-ref))
          (template [a0 a1])))
       ([a0 a1 a2]
        (let [t @table-atom]
          (if-let [ms (get t 3)]
            (if-let [f (target slots3 ms a0 a1 a2 3)]
              (f a0 a1 a2)
              (dispatch-arity fn-name ms a0 a1 a2 nil nil 3 table-atom @dispatch-var-ref))
            (more-args raster-dispatch t [a0 a1 a2]))))
       ([a0 a1 a2 a3]
        (let [t @table-atom args [a0 a1 a2 a3]]
          (if-let [ms (get t 4)]
            (dispatch-arity fn-name ms a0 a1 a2 a3 args 4 table-atom @dispatch-var-ref)
            (more-args raster-dispatch t args))))
       ([a0 a1 a2 a3 & more]
        (let [t @table-atom args (into [a0 a1 a2 a3] more) n (count args)]
          (if-let [ms (get t n)]
            (dispatch-arity fn-name ms a0 a1 a2 a3 args n table-atom @dispatch-var-ref)
            (more-args raster-dispatch t args))))))))

;; ================================================================
;; TC annotation helpers
;; ================================================================

(def primitive-tc-ann
  "Static map for primitive and core types → TC type forms."
  {'long 'Long, 'double 'Double, 'int 'Integer, 'float 'Float,
   'boolean 'Boolean, 'byte 'Byte, 'short 'Short, 'char 'Character,
   'String 'String, 'Number 'Number, 'Object 'clojure.core.typed/Any,
   'doubles '(Array double), 'longs '(Array long), 'ints '(Array int),
   'floats '(Array float), 'bytes '(Array byte), 'shorts '(Array short),
   'chars '(Array char), 'booleans '(Array boolean), 'objects '(Array Object)})

(defn- tag->tc-ann
  "Resolve a dispatch tag to a TC type form.
   Primitives use the static map. IFn__ interface names are converted to
   TC arrow function types. Reference types resolve via tag-class-registry."
  [tag]
  (or (get primitive-tc-ann tag)
      ;; IFn__ interface names → TC arrow function types
      (when (and (symbol? tag)
                 (let [s (str tag)] (.startsWith s "raster.fn.IFn__")))
        (when-let [entry (get @types/fn-interface-by-name tag)]
          (let [param-tags (:param-tags entry)
                param-types (mapv #(get primitive-tc-ann % 'clojure.core.typed/Any) param-tags)]
            (vec (concat param-types [:-> 'clojure.core.typed/Any])))))
      (when-let [^Class cls (get @types/tag-class-registry tag)]
        (symbol (.getName cls)))))

;; Forward decls — the parametric registry + its substitution helper are defined
;; further down (the parametric-dispatch section), but the TC annotation builder
;; below must consult them.
(declare parametric-registry substitute-type-var)

(def tc-parametric-element-types
  "The element types a parametric (All [T]) template is instantiated at when its
  TC signature is built. These are exactly the dtypes the compiler monomorphizes
  to (compile-aot / compile-gpu-program :dtype), i.e. the ones a call site can
  legitimately present."
  '[double float])

(defn- parametric-tc-sigs
  "TC signatures for the (All [T]) templates registered under `qsym`, instantiated
  at every element type in `tc-parametric-element-types`.

  TYPES ONLY — nothing is compiled here. This is what makes devirtualization
  LOAD-ORDER INDEPENDENT. A parametric deftm eagerly registers only its `double`
  specialization at definition time (core.clj), so a table-derived TC signature
  says `rms-norm : [(Array double) … :-> (Array double)]` and TC REJECTS every
  float call site. A rejected body reports type-errors, and inference.clj discards
  ALL binding types when a body has type-errors — so every arg tag at the call is
  nil, `try-parametric-specialize!` bails (it needs complete arg tags), the call
  survives undevirtualized, and the GPU fixpoint census throws. The same compile
  SUCCEEDS as soon as anything earlier in the JVM happens to have instantiated the
  float overload (which re-emits the annotation with a float signature) — a cold
  vs. warm divergence, i.e. a compile whose result depends on JVM history.

  Declaring the template's instantiations up front breaks that chicken-and-egg:
  TC type-checks a float body cleanly on a fresh JVM, the tags flow, and the
  concrete impl is then instantiated ON DEMAND at the devirtualization site by
  `inference/try-parametric-specialize!` — which is where instantiation belongs."
  [qsym]
  (when-let [templates (get @parametric-registry qsym)]
    (for [template templates
          elem tc-parametric-element-types
          :let [tvs (or (:type-var-list template) (vec (:type-vars template)))
                bindings (zipmap tvs (repeat elem))
                subst (fn [ann]
                        (clojure.walk/postwalk
                         #(if (contains? bindings %) (get bindings %) %)
                         (substitute-type-var ann bindings)))
                param-tags (mapv #(types/annotation->tag (subst %1) %2)
                                 (:annotations template) (:params template))
                param-types (mapv tag->tc-ann param-tags)
                ret-tag (when-let [ra (:ret-annotation template)]
                          (types/annotation->tag (subst ra) 'ret))]
          :when (and (seq tvs) (every? some? param-types))]
      {:tags param-tags
       :sig (vec (concat param-types
                         [:-> (or (tag->tc-ann ret-tag) 'clojure.core.typed/Any)]))})))

(defn- fold-signatures
  "A binary A,B -> R can consume more Bs if R,B -> R. A chain of A,A -> R
  takes more As. Only claim signatures for concrete scalar methods. An
  explicit higher arity bypasses both, even when that arity has no matching
  entry."
  [table ret-tags]
  (when-let [declared (when (not-any? #(> % 2) (keys table))
                        (variadic table))]
    (let [scalars (set (map primitive-tc-ann (keys types/primitive-info)))
          results (into {} (for [{:keys [tags]} (get table 2)
                                 :when (every? types/primitive-info tags)]
                             [(mapv primitive-tc-ann tags) (get ret-tags tags)]))]
      (for [[[a b] r] results
            :when (case declared
                    :fold (and (scalars r) (= r (get results [r b])))
                    :chain (= a b))]
        [a b b b :* :-> r]))))

(defn- build-tc-ann [table-atom ret-tags qsym]
  (let [table @table-atom
        sigs (vec (for [[_arity methods] table
                        {:keys [tags]} methods
                        :let [known-params? (every? tag->tc-ann tags)]
                        :when known-params?]
                    (let [param-types (mapv tag->tc-ann tags)
                          ret-type (get ret-tags tags 'clojure.core.typed/Any)]
                      (vec (concat param-types [:-> ret-type])))))
        ;; A REGISTERED specialization always wins over the synthesized template
        ;; signature (same tags ⇒ same types, but the registered one carries the
        ;; impl var's actual return tag).
        registered (into #{} (for [[_arity methods] table, {:keys [tags]} methods] tags))
        extra (->> (parametric-tc-sigs qsym)
                   (remove #(contains? registered (:tags %)))
                   (mapv :sig))
        all (into (into sigs extra) (fold-signatures table ret-tags))]
    (when (seq all)
      (list* 'typed.clojure/IFn all))))

(defn register-tc-ann!
  "Annotate a Var for the checker, once that is loaded."
  [ns-sym qualified-symbol type-form]
  (when (find-ns 'clojure.core.typed)
    (try ((requiring-resolve 'clojure.core.typed/-ann) [ns-sym qualified-symbol type-form {} nil nil])
         (catch Throwable _ nil))))

(defn- emit-tc-ann! [target-ns-obj simple-name table-atom]
  (try
    (let [ann-fn (requiring-resolve 'clojure.core.typed/-ann)]
      (let [ns-sym (ns-name target-ns-obj)
            qsym (symbol (str ns-sym) (str simple-name))
            ret-tags (reduce
                      (fn [m [_arity methods]]
                        (reduce
                         (fn [m {:keys [tags] :as method}]
                           (let [v (backing-var (.findInternedVar ^clojure.lang.Namespace target-ns-obj simple-name) method)
                                 ret (when v (or (:raster.core/return-tag (meta v))
                                                 (:tag (meta v))))]
                             (if ret (assoc m tags (or (tag->tc-ann ret) ret)) m)))
                         m methods))
                      {} @table-atom)
            type-form (build-tc-ann table-atom ret-tags qsym)]
        ;; An empty generic must not retain the checker's previous callable
        ;; signature after its methods have been unregistered.
        (ann-fn [ns-sym qsym (or type-form 'typed.clojure/Any) {} nil nil])))
    (catch Exception e
      (binding [*out* *err*]
        (println (str "WARNING: TC annotation failed for " simple-name ": " (.getMessage e)))))))

;; ================================================================
;; Compiler-facing deftm metadata — one source of truth across generic and mangled vars
;; ================================================================

(defn- deftm-metadata-flag?
  [v-or-sym flag]
  (let [[the-ns base-name direct-var]
        (cond
          (var? v-or-sym)
          [(:ns (meta v-or-sym)) (str (:name (meta v-or-sym))) v-or-sym]
          (qualified-symbol? v-or-sym)
          [(some-> (namespace v-or-sym) symbol find-ns) (name v-or-sym)
           (try (resolve v-or-sym) (catch Exception _ nil))]
          :else [nil nil nil])]
    (boolean
     (or (some-> direct-var meta flag)
         (when (and the-ns base-name)
           (when-let [idx (str/index-of base-name "_m_")]
             (when-let [parent (ns-resolve the-ns (symbol (subs base-name 0 idx)))]
               (get (meta parent) flag))))))))

(defn no-inline?
  "True if a deftm var (or the symbol naming it) is ^:no-inline — directly, or via its
   `_m_` dispatch parent (devirtualized impl/method names carry the mangle, e.g.
   `foo_m_double-impl` → parent `foo`). The one predicate every pass consults for inline
   opacity: the scalar inliner and the JVM bytecode backend call THIS rather than each
   re-parsing the `_m_` convention. Accepts a Var or a (qualified) symbol."
  [v-or-sym]
  (deftm-metadata-flag? v-or-sym :no-inline))

(defn host-only?
  "True when a deftm explicitly declares that its semantics require host values or effects.
   The contract follows mangled specializations exactly like ^:no-inline; GPU compiler entry
   points reject it before walking or target emission."
  [v-or-sym]
  (deftm-metadata-flag? v-or-sym :raster.compiler/host-only))

;; ================================================================
;; register-method!
;; ================================================================

(defn- make-dispatcher
  "The function object of a generic: its dispatch function, wrapped in a
  class with the typed interfaces of its methods."
  [simple-name table-atom target-ns]
  (let [f (make-dispatch-fn simple-name table-atom target-ns)]
    (try
      (typed-dispatch/make-typed-dispatch simple-name table-atom f)
      (catch Exception e
        (when (System/getProperty "raster.debug")
          (println "WARN: typed dispatch failed for" simple-name ":" (.getMessage e)))
        f))))

(defn publish-methods!
  "Publish what follows from the methods of a generic after they changed:
  its function object, arglists and flags, and the checker's signature.
  Compiled specializations are dropped. With derived?, what changed is a method
  made from a template that was counted. Call it under `world/definitions`."
  [fn-var table-atom & [derived?]]
  (let [target-ns (:ns (meta fn-var))
        simple-name (symbol (name (:name (meta fn-var))))
        table @table-atom
        methods (mapcat val table)]
    (release-receivers! table)
    (publish-dispatch! fn-var (make-dispatcher simple-name table-atom target-ns) table-atom derived?)
    (alter-meta! fn-var assoc
                 :raster.core/generic-function true
                 :raster.core/variadic (variadic table)
                 ;; A generic stays an opaque call when any method declares it,
                 ;; in whatever order methods and specializations arrive.
                 :no-inline (boolean (some #(get-in % [:warning-meta :no-inline]) methods))
                 ;; Host orchestration (JVM RNG objects, higher-order solver callbacks, mutable
                 ;; caches) is an explicit source capability, not failed GPU coverage. A
                 ;; generic is host-only only when every registered specialization is; the
                 ;; mangled method var retains its own capability independently.
                 :raster.compiler/host-only
                 (boolean (and (seq methods)
                               (every? #(true? (get-in % [:warning-meta :raster.compiler/host-only])) methods)))
                 ;; No primitive type hints: Clojure's compiler emits an IFn$ checkcast
                 ;; for ^long/^double arglists, but the dispatch class only implements
                 ;; our IFn__ interfaces. Compiled code uses .invk.
                 :arglists (seq (map (fn [{:keys [tags]}]
                                       (mapv #(symbol (str "arg" %)) (range (count tags))))
                                     methods)))
    (when (find-ns 'clojure.core.typed) (emit-tc-ann! target-ns simple-name table-atom))
    (if derived? (world/derived!) (world/advance! fn-var))
    fn-var))

(defn register-method!
  "Register a typed method and update the dispatch function."
  ([specialized-fn fn-name tags ns-obj]
   (register-method! specialized-fn fn-name tags ns-obj nil nil nil nil))
  ([specialized-fn fn-name tags ns-obj typed-impl typed-iface]
   (register-method! specialized-fn fn-name tags ns-obj typed-impl typed-iface nil nil))
  ([specialized-fn fn-name tags ns-obj typed-impl typed-iface typed-target-fn]
   (register-method! specialized-fn fn-name tags ns-obj typed-impl typed-iface typed-target-fn nil))
  ([specialized-fn fn-name tags ns-obj typed-impl typed-iface typed-target-fn warning-meta]
   (let [[target-ns-obj simple-name]
         (if (qualified-symbol? fn-name)
           [(the-ns (symbol (namespace fn-name))) (symbol (name fn-name))]
           [ns-obj fn-name])
         k (gf-key (ns-name target-ns-obj) simple-name)
         table-atom (get-or-create-table! k)]
     (locking world/definitions
       (add-method! simple-name table-atom tags specialized-fn typed-impl typed-iface typed-target-fn warning-meta
                    (ns-name ns-obj))
       ;; Register tag→Class mappings globally
       (doseq [tag tags]
         (let [cls (binding [*ns* ns-obj] (types/tag->check-class tag))]
           (when (and (symbol? tag) (not= cls Object))
             (swap! types/tag-class-registry assoc tag cls))))
       (publish-methods! (intern target-ns-obj simple-name) table-atom
                         (contains? warning-meta ::parametric-annotations))))))

(defn change-methods!
  "Give the generic in fn-var the method table `(f table)`."
  [fn-var f]
  (let [table-atom (:raster.core/dispatch-table (meta fn-var))]
    (locking world/definitions
      (swap! table-atom f)
      (publish-methods! fn-var table-atom))))

(defn check-method-name!
  "Refuse a method whose mangled name, in the namespace that defines it, is
  that of a method of another generic with the same simple name: the two would
  share one implementation."
  [scope mangled tags generic]
  (when-let [other (some-> (.findInternedVar ^clojure.lang.Namespace scope mangled) meta :raster.core/generic)]
    (when (and (not= other generic)
               (some #(and (= tags (:tags %)) (= (ns-name scope) (:mangled-ns %)))
                     (some-> (get @dispatch-tables other) deref (get (count tags)))))
      (throw (ex-info (str "`" (ns-name scope) "` already defines the method of `" other "` for " tags
                           ". Define that of `" generic "` in another namespace: both have the name `" mangled "`.")
                      {:reason :shared-method-name :generics [other generic] :tags tags})))))

(defn set-variadic!
  "Say what a call with more than two arguments means when no method has
  that arity: :fold applies the binary methods from the left, :chain
  requires them of each neighbouring pair."
  [fn-var variadic]
  (change-methods! fn-var #(vary-meta % assoc ::variadic variadic)))

(defn replace-implementation!
  "Put new-impl in place of old-impl in the method at exactly `tags` of the
  method table atom, and so in every function object of the generic. Takes no
  monitor of a Var."
  [table-atom tags old-impl new-impl]
  (let [arity (count tags)
        taken? (fn [entry] (and (= tags (:tags entry)) (identical? old-impl (:typed-impl entry))))]
    (when-let [{:keys [receiver]} (first (filter taken? (get @table-atom arity)))]
      (swap! table-atom
             (fn [table]
               (if-let [methods (get table arity)]
                 (assoc table arity (with-meta (mapv #(cond-> % (taken? %) (assoc :typed-impl new-impl)) methods)
                                      (meta methods)))
                 table)))
      (.compareAndSet ^AtomicReference receiver old-impl new-impl))))

;; ================================================================
;; Promotions
;; ================================================================

(defn record-promotion!
  "Record on the method of `fn-var` at exactly `tags` that it is a
  promotion of fn-var's method at `to`: it converts each operand whose tag
  differs from `to` by the exact conversion of that pair (`l2f`, `l2d`,
  `i2f`, `f2d`, ...) and applies the method at `to`. Only a registration
  that builds the method so records it (`raster.numeric`'s mixed
  arithmetic). The fact belongs to the entry: a method registered again at
  `tags` does not have it."
  [fn-var tags to]
  (let [table (:raster.core/dispatch-table (meta fn-var))]
    (when-not (some #(= tags (:tags %)) (get @table (count tags)))
      (throw (ex-info "No method to record as a promotion" {:var fn-var :tags tags})))
    (swap! table update (count tags)
           (fn [methods]
             (with-meta (mapv #(cond-> % (= tags (:tags %)) (assoc :promotion to)) methods)
               (meta methods))))
    (world/advance! fn-var)
    fn-var))

(defn promotion
  "The tags of the method that fn-var's method at exactly `tags` is a
  promotion of (record-promotion!), or nil."
  [fn-var tags]
  (some #(when (= tags (:tags %)) (:promotion %))
        (some-> (meta fn-var) :raster.core/dispatch-table deref (get (count tags)))))

;; ================================================================
;; Generic function helpers
;; ================================================================

(defn ensure-generic!
  "Ensure a generic function var exists. Creates if needed."
  [target-ns simple-name]
  (let [k (gf-key (ns-name target-ns) simple-name)]
    (get-or-create-table! k)
    (when-not (ns-resolve target-ns simple-name)
      (let [table-atom (get-or-create-table! k)
            dfn (make-dispatch-fn simple-name table-atom target-ns)
            v (intern target-ns simple-name dfn)]
        (publish-dispatch! v dfn table-atom false)
        (alter-meta! v assoc
                     :raster.core/generic-function true
                     :raster.core/dispatch-table table-atom)
        v))))

;; ================================================================
;; Parametric Dispatch (Julia-style where {T} specialization)
;; ================================================================

;; {qualified-fn-sym -> [{:type-vars [T], :annotations [...], :body ..., :ns ...}]}
(defonce parametric-registry (atom {}))

;; Maps parametric value type base names to their type variable lists.
;; e.g. {Dual [T], SparseVector [T]}
;; Used by unify-type-var to extract T from Dual__Sym matching Dual annotation.
(defonce parametric-value-type-vars (atom {}))

(defn register-parametric-value-type!
  "Register a parametric value type's type variables for dispatch unification.
   Called by defvalue (All [T]) at macro expansion time."
  [base-name type-vars]
  (when-not (= (vec type-vars) (get @parametric-value-type-vars base-name))
    (swap! parametric-value-type-vars assoc base-name (vec type-vars))
    (world/advance!))
  @parametric-value-type-vars)

(def ^:private array-element-types
  "Map from JVM array class to element type tag."
  {(Class/forName "[D") 'double
   (Class/forName "[F") 'float
   (Class/forName "[J") 'long
   (Class/forName "[I") 'int
   (Class/forName "[S") 'short
   (Class/forName "[B") 'byte})

(def ^:private element->array-tag
  {'double 'doubles 'float 'floats 'long 'longs 'int 'ints
   'short 'shorts 'byte 'bytes})

(def ^:private element->scalar-tag
  {'double 'Double 'float 'Float 'long 'Long 'int 'Int})

(defn- unify-type-var
  "Try to unify annotation pattern with concrete arg type.
   (Array T) matched against double[] → {T double}.
   T matched against Double → {T Double}.
   Returns binding map or nil on failure."
  [annotation arg-class type-vars]
  (cond
    ;; (Array T) — extract element type from array class or array-like registry
    (and (sequential? annotation) (= 'Array (first annotation))
         (symbol? (second annotation))
         (contains? type-vars (second annotation)))
    (let [elem (or (get array-element-types arg-class)
                   ;; Array-like types: bind T to the simple class name.
                   ;; The class is imported into the source namespace by
                   ;; try-parametric-dispatch before eval, so the short name resolves.
                   ;; Using the short name matches dispatch table entries (e.g. Multivector).
                   (when-not (.isArray arg-class)
                     (let [simple-tag (symbol (.getSimpleName ^Class arg-class))]
                       (when (contains? @types/array-like-registry simple-tag)
                         simple-tag))))]
      (when elem
        {(second annotation) elem}))

    ;; (Tensor T 2) — the element type of a tensor with so many axes
    (contains? type-vars (first (tensor/annotation annotation)))
    (let [[element rank] (tensor/annotation annotation) found (tensor/described arg-class)]
      (if (= 1 rank)
        (unify-type-var (list 'Array element) arg-class type-vars)
        (when (= rank (:rank found)) {element (:element found)})))

    ;; Bare type variable: T matched against a class
    (and (symbol? annotation) (contains? type-vars annotation))
    (let [tag (cond
                (= arg-class Double) 'double
                (= arg-class Double/TYPE) 'double
                (= arg-class Float) 'float
                (= arg-class Float/TYPE) 'float
                (= arg-class Long) 'long
                (= arg-class Long/TYPE) 'long
                (= arg-class Integer) 'int
                (= arg-class Integer/TYPE) 'int
                :else (symbol (.getName ^Class arg-class)))]
      {annotation tag})

    ;; Parametric value type: Dual annotation matched against Dual__Sym arg → {T Sym}
    ;; When a concrete annotation names a parametric value type and the arg is a
    ;; specialization of that type, extract the type suffix and bind it to the
    ;; matching type variable from the deftm's (All [T]) declaration.
    (and (symbol? annotation)
         (not (contains? type-vars annotation)))
    (let [arg-name (.getSimpleName ^Class arg-class)
          ann-name (name annotation)]
      (when (and (.contains ^String arg-name "__")
                 (.startsWith ^String arg-name (str ann-name "__")))
        (let [suffix-sym (symbol (subs arg-name (+ (count ann-name) 2)))]
          (when-let [pvt-vars (get @parametric-value-type-vars annotation)]
            ;; Find the first type variable that's also in the deftm's type-vars
            (when-let [matching-tv (first (filter type-vars (set pvt-vars)))]
              {matching-tv suffix-sym})))))

    ;; Concrete type (no variable) — just check match
    :else nil))

(defn- of-another-shape?
  "Whether arg cannot be what `(Array T)` or `(Tensor T n)` says for any T."
  [annotation arg]
  (when (and (some? arg) (sequential? annotation) (contains? '#{Array Tensor} (first annotation)))
    (let [c (class arg) [_ rank] (tensor/annotation annotation)]
      (if (and rank (< 1 rank))
        (not= rank (:rank (tensor/described c)))
        (not (or (.isArray c) (contains? @types/array-like-registry (symbol (.getSimpleName c)))))))))

(defn- unify-parametric
  "Try to unify all parametric annotations against concrete argument types.
   Returns unified type-var bindings {T elem-type} or nil on failure."
  [annotations args type-vars-set]
  (when (= (count annotations) (count args))
    (loop [bindings {}
           anns (seq annotations)
           args (seq args)]
      (if-not anns
        bindings
        (let [ann (first anns)
              arg (first args)
              arg-class (class arg)]
          (if-let [new-bindings (unify-type-var ann arg-class type-vars-set)]
            ;; Check consistency: if T was already bound, must agree
            (let [consistent? (every? (fn [[k v]]
                                        (or (not (contains? bindings k))
                                            (= (get bindings k) v)))
                                      new-bindings)]
              (if consistent?
                (recur (merge bindings new-bindings) (next anns) (next args))
                nil))  ;; Inconsistent binding
            ;; No type variable to bind — check if annotation contains
            ;; unresolved type vars (e.g. (Fn [(Array T)] Double)).
            ;; If so, skip validation — we'll verify after all vars are bound.
            (let [has-type-var? (some type-vars-set (flatten (if (sequential? ann) ann [ann])))
                  tag (when-not has-type-var? (types/annotation->tag ann nil))
                  expected-class (when-not has-type-var?
                                   (try (types/tag->check-class tag)
                                        (catch Exception _ Object)))]
              (if (or (if has-type-var?
                        (not (of-another-shape? ann arg))
                        (takes? tag (or expected-class Object) arg))
                      ;; Check if arg is a parametric specialization of the expected type.
                      ;; e.g. RK4Cache__Multivector matches annotation RK4Cache
                      ;; (Julia: RK4Cache{Multivector} <: RK4Cache)
                      (when (and (symbol? ann) expected-class)
                        (let [arg-name (.getSimpleName (class arg))
                              ann-name (name ann)]
                          (.startsWith ^String arg-name (str ann-name "__")))))
                (recur bindings (next anns) (next args))
                nil))))))))

(defn substitute-type-var-raw
  "Substitute type variable T with its raw bound value (element type, not scalar type).
   Used for recursive substitution inside type constructors.
   Collapses (Array X) → X when X is a registered array-like type."
  [annotation bindings]
  (cond
    ;; Bare T → raw element type (double, float, long, etc.)
    (and (symbol? annotation) (contains? bindings annotation))
    (get bindings annotation)

    ;; Vector: preserve structure
    (vector? annotation)
    (let [substituted (mapv #(substitute-type-var-raw % bindings) annotation)]
      (if (= substituted annotation) annotation substituted))

    ;; List: recurse, then collapse (Array ArrayLikeType) → ArrayLikeType
    (sequential? annotation)
    (let [substituted (map #(substitute-type-var-raw % bindings) annotation)]
      (if (= (seq substituted) (seq annotation))
        annotation
        (let [result (apply list substituted)]
          ;; Collapse: (Array Multivector) → Multivector for array-like types
          (if (and (= 'Array (first result))
                   (= 2 (count result))
                   (symbol? (second result))
                   (let [s (second result) simple (when (symbol? s) (symbol (last (clojure.string/split (str s) #"\."))))] (or (contains? @types/array-like-registry s) (contains? @types/array-like-registry simple))))
            (second result)
            result))))

    :else annotation))

(defn substitute-type-var
  "Substitute type variable T with its bound value in a TOP-LEVEL annotation.
   Bare T at top level → scalar TC type (Double, Float, etc.).
   Inside type constructors, uses raw element type (double, float, etc.)."
  [annotation bindings]
  (cond
    ;; Bare T at top level → scalar TC type (Double, Float)
    (and (symbol? annotation) (contains? bindings annotation))
    (get element->scalar-tag (get bindings annotation) (get bindings annotation))

    ;; Compound: recurse with RAW substitution to keep element types
    (vector? annotation)
    (let [substituted (mapv #(substitute-type-var-raw % bindings) annotation)]
      (if (= substituted annotation) annotation substituted))

    (sequential? annotation)
    (let [substituted (map #(substitute-type-var-raw % bindings) annotation)]
      (if (= (seq substituted) (seq annotation))
        annotation
        (let [result (apply list substituted)]
          ;; Collapse: (Array Multivector) → Multivector for array-like types
          (if (and (= 'Array (first result))
                   (= 2 (count result))
                   (symbol? (second result))
                   (let [s (second result) simple (when (symbol? s) (symbol (last (clojure.string/split (str s) #"\."))))] (or (contains? @types/array-like-registry s) (contains? @types/array-like-registry simple))))
            (second result)
            result))))

    :else annotation))

;; ================================================================
;; Signature-derived result typing (tag-level)
;;
;; The `unify-type-var` / `unify-parametric` machinery above unifies a
;; parametric (All [T]) signature against runtime CLASSES (for dispatch).
;; `type-bindings` is the compile-time TAG-level twin: it unifies the declared
;; signature against the argument dispatch TAGS a pass already knows
;; (floats/doubles/long/…). `selected-method` answers for a call with it, and
;; `signature-result-tag` substitutes the bound type vars into the RETURN
;; annotation to derive the op's result tag — deriving what a :result-type
;; op-descriptor facet would otherwise hand-restate. It is the single mechanism
;; the walker and late inference route through (facet is the fallback).
;; ================================================================

(defn- names-variable? [annotation type-vars]
  (some type-vars (flatten [annotation])))

(declare type-bindings)

(defn- bind-annotation
  "What a parameter ANNOTATION binds at an operand: {} when it names no
   variable or the operand's tag is not known, nil when it does not match."
  [annotation {:keys [tag arities]} type-vars]
  (let [[head a b] (when (sequential? annotation) annotation)]
    (cond
      (nil? tag) {}
      (contains? type-vars annotation) {annotation tag}
      (and (= 'Array head) (contains? type-vars a))
      (when-let [elem (get types/primitive-array-element-types tag)] {a elem})
      (and (= 'Tensor head) (contains? type-vars a))
      (if (= 1 b)
        (bind-annotation (list 'Array a) {:tag tag} type-vars)
        (let [{:keys [element rank]} (tensor/described tag)] (when (= b rank) {a element})))
      (and (= 'Fn head) (names-variable? [a b] type-vars))
      (when-let [{:keys [tags ret]} (or (first arities)
                                        (when-let [entry (get @types/fn-interface-by-name tag)]
                                          {:tags (:param-tags entry)}))]
        (when (= (count a) (count tags))
          ;; An interface keeps `Object` for a type it cannot name.
          (type-bindings (conj (vec a) b)
                         (map #(when-not (= 'Object %) {:tag %}) (conj (vec tags) ret))
                         type-vars)))
      :else {})))

(defn type-bindings
  "The type variables that parameter ANNOTATIONS bind at OPERANDS, or nil when
   one does not match or two disagree. An operand is a map of its dispatch
   `:tag`, absent when it is not known, and of the `:arities` {:tags :ret} of a
   function. A variable that no known tag reaches stays open."
  [annotations operands type-vars]
  (reduce (fn [bound [annotation operand]]
            (let [found (bind-annotation annotation operand type-vars)]
              (if (and found (every? (fn [[v tag]] (= tag (get bound v tag))) found))
                (merge bound found)
                (reduced nil))))
          {} (map vector annotations operands)))

(defn template-signature
  "The `:tags` and the `:return-tag` of a parametric template under BINDINGS.
   nil stands for one that keeps an open variable, or is not declared."
  [{:keys [type-var-list annotations ret-annotation]} bindings]
  (let [tag (fn [annotation]
              (let [a (substitute-type-var-raw annotation bindings)]
                (when-not (names-variable? a (set type-var-list)) (types/annotation->tag a nil))))]
    {:tags (mapv tag annotations) :return-tag (when ret-annotation (tag ret-annotation))}))

(defn- op->parametric-qname
  "Resolve an op (var or symbol) to the qualified symbol key used in
   `parametric-registry`. Returns nil when it cannot be resolved."
  [op]
  (cond
    (var? op)    (let [m (meta op)] (symbol (str (:ns m)) (str (:name m))))
    (symbol? op) (or (try (when-let [v (resolve op)]
                            (let [m (meta v)]
                              (when (and (:ns m) (:name m))
                                (symbol (str (:ns m)) (str (:name m))))))
                          (catch Exception _ nil))
                     op)
    :else nil))

(defn parametric-templates
  "The templates of the operation OP with N parameters, in registration order."
  [op n]
  (filter #(= n (count (:annotations %)))
          (or (get @parametric-registry (op->parametric-qname op))
              (when (symbol? op) (get @parametric-registry op)))))

(defn- applicable-templates
  "The templates that take OPERANDS, as {:template :bindings}. `takes?` decides
   for an annotation, a tag and the type variables where nothing is bound."
  [op operands takes?]
  (keep (fn [{:keys [type-var-list annotations] :as template}]
          (let [tvs (set type-var-list)
                bindings (type-bindings annotations operands tvs)]
            (when (and bindings
                       (every? true? (map (fn [annotation {:keys [tag]}]
                                            (boolean (or (contains? tvs annotation)
                                                         (and (sequential? annotation) (contains? '#{Array Tensor} (first annotation))
                                                              (contains? tvs (second annotation)))
                                                         (takes? annotation tag tvs))))
                                          annotations operands)))
              {:template template :bindings bindings})))
        (parametric-templates op (count operands))))

(defn- parametric-call-signatures
  "Applicable declared signatures in registration order, without execution.
   Every tag has to be known and to equal a parameter's, and every variable to
   be bound: a mismatch yields nothing, so that a facet speaks instead."
  [op arg-tags]
  (when (every? some? arg-tags)
    (for [{:keys [template bindings]}
          (applicable-templates op (map #(array-map :tag %) arg-tags)
                                (fn [annotation tag _] (= (types/annotation->tag annotation nil) tag)))
          :when (every? #(contains? bindings %) (:type-var-list template))
          :let [ret-annotation (:ret-annotation template)]]
      {:template template :bindings bindings
       :return-tag (when ret-annotation
                     (types/annotation->tag (substitute-type-var ret-annotation bindings) nil))})))

(defn parametric-call-signature
  "Query declared parametric applicability without specialization or execution.
   Unifies every argument position through the dispatch type-variable authority.
   A matching signature may have a nil :return-tag when no result is declared;
   that is distinct from no applicable signature (nil)."
  [op arg-tags]
  (some-> (first (parametric-call-signatures op arg-tags))
          (select-keys [:bindings :return-tag])))

(declare parametric-register)

(defn register-parametric-call-tags!
  "Materialize the first applicable declared signature from established tag facts.
   Uses the existing non-invoking register callback, with no synthetic arguments.
   This is compiler work (and may fail), not a pure signature query."
  [op arg-tags]
  (when-let [{:keys [template bindings]} (first (parametric-call-signatures op arg-tags))]
    (@parametric-register (op->parametric-qname op) template bindings [])))

(defn selected-call-signature
  "Project scalar call evidence using runtime's existing template priority.
   `selection` contains registered :tags and optional :signature from inference.
   An unprojectable selected method still blocks unrelated template evidence.
   Applicability alone is not proof that carrier specialization will compile."
  [op arg-tags selection]
  (when-let [v (and (symbol? op) (resolve op))]
    (when (:raster.core/dispatch-table (meta v))
      (if-let [parametric (when (parametric-priority? selection)
                           (parametric-call-signature op arg-tags))]
        (assoc parametric :selection :parametric)
        (when-let [registered (:signature selection)]
          (assoc registered :selection :registered))))))

(defn accepts-tag?
  "Whether a parameter of tag PARAM takes a value of tag TAG, as at run time."
  [param tag]
  (if (= 'void tag)
    (not (contains? types/primitive-info param))
    (let [expected (types/tag->check-class param false)
          actual (types/tag->check-class tag false)]
      (boolean (or (app/assignable-from? expected actual)
                   (contains? (get numeric-widening actual) expected))))))

(defn selected-method
  "The method a call of the generic OP selects at OPERANDS (`type-bindings`)
   whose tags are all known: its `:tags`, its `:return-tag`, nil when it
   declares no result, in `:selection` whether it is `:registered` or a
   `:parametric` template, and the method entry or the template itself as
   `:definition`. nil when no method takes them. `selection` is the registered
   method inference selects."
  [op operands selection]
  (or (when (parametric-priority? selection)
        (when-let [{:keys [template bindings]}
                   (first (applicable-templates
                           op operands
                           (fn [annotation tag type-vars]
                             ;; A function parameter that names a variable takes any function.
                             (or (names-variable? annotation type-vars)
                                 (accepts-tag? (types/annotation->tag annotation nil) tag)))))]
          (assoc (template-signature template bindings) :selection :parametric :definition template)))
      (when-let [{:keys [tags signature]} selection]
        {:tags tags :return-tag (:return-tag signature) :selection :registered
         :definition (first (filter #(= tags (:tags %))
                                    (get @(:raster.core/dispatch-table (meta (resolve op))) (count tags))))})))

(defn signature-result-tag
  "Derive a result tag from the applicable declared parametric signature.
   Nil means no matching signature or no declared result; callers may retain
   their existing result-type fallback. Never specializes or executes code."
  [op arg-tags]
  (some :return-tag (parametric-call-signatures op arg-tags)))

(declare parametric-register)

(defn current-template?
  "Whether `template` is still registered."
  [template]
  (boolean (some #(identical? template %) (mapcat val @parametric-registry))))

(defn register-parametric!
  "Register a parametric method template.
   type-vars: [T] — the type variables
   annotations: [(Array T) (Array T)] — with type vars
   ret-annotation: T or (Array T) — return type with vars
   body: the deftm source body (with T references)
   params: [a b] — parameter names
   fn-name: qualified symbol
   source-ns: namespace"
  [fn-name type-vars annotations ret-annotation params body source-ns]
  (let [new-entry {:type-vars (set type-vars)
                   :type-var-list (vec type-vars)
                   :annotations (vec annotations)
                   :ret-annotation ret-annotation
                   :params (vec params)
                   :body body
                   :lookups (source-lookups source-ns body params)
                   :source-ns source-ns}
        anns-key (vec annotations)]
    ;; Replace existing entry with matching annotations (REPL reload safety),
    ;; or append if no match exists.
    (let [[registered materialized]
          (locking world/definitions
            (let [;; Derived methods belong to a template signature, not merely to a dtype.
                  ;; Keep explicit overloads intact and rebuild only materialized bindings of
                  ;; the template being replaced. The registration callback updates
                  ;; the bytecode impl, current typed dispatch object and annotations.
                  materialized (into [] (comp (mapcat identity)
                                              (map :warning-meta)
                                              (filter #(= anns-key (::parametric-annotations %)))
                                              (map ::parametric-bindings)
                                              (distinct))
                                     (some->> (get @dispatch-tables fn-name) deref vals))
                  registered
                  (swap! parametric-registry update fn-name
                         (fn [entries]
                           (let [entries (or entries [])
                                 idx (some (fn [[i e]] (when (= (:annotations e) anns-key) i))
                                           (map-indexed vector entries))]
                             (if idx
                               (assoc entries idx new-entry)
                               (conj entries new-entry)))))]
              (world/advance! (when (and (qualified-symbol? fn-name) (find-ns (symbol (namespace fn-name))))
                                (find-var fn-name)))
              [registered materialized]))]
      (doseq [bindings materialized]
        (@parametric-register fn-name new-entry bindings []))
      registered)))

;; Callback for parametric specialization. Set by core.clj during loading.
;; Breaks the dispatch↔core cycle: dispatch defines the protocol,
;; core provides the implementation.
(defonce ^:private parametric-specializer
  (atom (fn [_fn-name _template _bindings _args]
          (throw (ex-info "Parametric specializer not initialized (core.clj not loaded)" {})))))

(defn set-parametric-specializer!
  "Set the callback for parametric specialization. Called by core.clj at load time."
  [f]
  (reset! parametric-specializer f))

;; Registration-only callback: generate + register the concrete specialization
;; WITHOUT invoking it. Used at compile time, where invoking the fn (as
;; try-parametric-dispatch does) is both unnecessary and unsafe — the trigger
;; args are degenerate placeholders (zero-length arrays, 0 scalars), so a body
;; that divides by a scalar param (e.g. head-dim = hidden/num-heads) would crash
;; even though the bytecode compiled fine.
(defonce ^:private parametric-register
  (atom (fn [_fn-name _template _bindings _args]
          (throw (ex-info "Parametric register not initialized (core.clj not loaded)" {})))))

(defn set-parametric-register!
  "Set the registration-only callback (register, do not invoke). Called by core.clj."
  [f]
  (reset! parametric-register f))

(defn- try-parametric-with
  "Shared core of parametric dispatch/registration: unify the first matching
  template against `args` and hand off to `callback` (which either invokes or
  just registers). Returns {::result r} (r = the callback's result) when a
  template matched, or nil when no template matches. The box distinguishes a
  matched method that legitimately returned nil — a Void deftm like
  residual-add! — from no-match; an unboxed nil here made every (All [T]) Void
  deftm throw no-matching-method on its FIRST eager dispatch for a fresh
  element type (after already running its side effect)."
  [callback fn-name args]
  (let [;; Resolve namespace aliases: nn/linear → raster.dl.nn/linear
        resolved-name (if-let [v (resolve fn-name)]
                        (symbol (str (:ns (meta v))) (str (:name (meta v))))
                        fn-name)]
    (when-let [templates (or (get @parametric-registry resolved-name)
                             (get @parametric-registry fn-name))]
      (some (fn [template]
              (when-let [bindings (unify-parametric
                                   (:annotations template) args
                                   (:type-vars template))]
                {::result (callback resolved-name template bindings args)}))
            templates))))

(defn try-parametric-dispatch
  "Try to dispatch via parametric specialization.
   If a parametric template matches, delegates to the specializer callback
   (provided by core.clj) to generate and register a concrete method,
   then INVOKES it. Returns {::result r} (r may be nil for Void methods)
   when a template matched, nil if no match — unwrap with ::result."
  [fn-name args]
  (try-parametric-with @parametric-specializer fn-name args))

(defn try-parametric-register!
  "Like try-parametric-dispatch, but only REGISTERS the concrete specialization
  (does not invoke it). This is the compile-time trigger: it makes the concrete
  mangled method available for devirtualization without running the fn on the
  degenerate trigger args. Returns a truthy registration result or nil if no
  template matches (throws if a template matches but compilation fails)."
  [fn-name args]
  (when-let [boxed (try-parametric-with @parametric-register fn-name args)]
    (or (::result boxed) true)))

(defn unregister!
  "Clear all overloads and parametric templates of a registered generic Var.
   Preserve the Var/table identities so ordinary deftm registration can reuse
   them. This is a sequential REPL operation, not a concurrent reload fence;
   previously captured implementations are not revoked or unloaded."
  [fn-var]
  (let [metadata (when (var? fn-var) (meta fn-var))
        table (:raster.core/dispatch-table metadata)
        scope (:ns metadata)
        simple-name (:name metadata)
        key (when scope (gf-key (ns-name scope) simple-name))]
    (when-not (and (:raster.core/generic-function metadata)
                   table (identical? table (get @dispatch-tables key))
                   (identical? fn-var (ns-resolve scope simple-name)))
      (throw (ex-info "unregister! requires a currently registered generic function Var"
                      {:reason :invalid-generic-function :var fn-var})))
    ;; Remove templates as well as their concrete instances: otherwise the
    ;; no-method path could silently recreate a supposedly removed overload.
    (locking world/definitions
      (swap! parametric-registry dissoc key)
      ;; The new table has no variadic declaration: a replacement generic must
      ;; not inherit the old one, as ordinary extension does.
      (swap! table #(with-meta {} (select-keys (meta %) [::receivers])))
      (publish-methods! fn-var table)
      (alter-meta! fn-var dissoc :raster.core/variadic))
    fn-var))
