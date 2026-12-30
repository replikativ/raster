(ns raster.compiler.passes.scalar.effects
  "Effect and exceptional-control classification for scalar compiler passes.

   Beichte is the sole authority for externally observable effect analysis.
   When beichte cannot analyze an expression, it is conservatively assumed
   effectful (:io). Only expressions beichte proves pure get :pure.

   Source operations may additionally carry semantic obligations which are not
   external effects. In particular, op-descriptor's checked integral casts can
   throw. Such expressions retain Beichte's effect level but carry a flag so
   DCE, CSE and algebraic simplification cannot erase or duplicate the possible
   exceptional control transfer.

   The raster context pre-registers raster.numeric and raster.math vars
   as :pure so beichte doesn't need to analyze their source each time.
   Other operation owners declare their contracts with `register-effects!`."
  (:require [beichte.core :as b]
            [beichte.registry :as beichte-registry]
            [clojure.string :as str]
            [clojure.walk :as walk]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.numeric-constant :as numeric-constant]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.request :as request]
            [raster.compiler.core.scalar-conversion :as scalar-conversion]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]))

;; Effect contracts are owned by the namespaces that define the operations. Core
;; numerics are declared here because every compiler client loads them; any other
;; owner (a loss library, the AD runtime) calls `register-effects!` when it loads.
;; The compiler never loads such an owner to discover its contracts: an operation
;; that is not loaded cannot appear in a walked program.

(def ^:private effect-levels #{:pure :local :mutation :io})

(defonce ^:private registered-effects
  ;; Var -> declared effect level, contributed by operation owners.
  (atom {}))

(declare descriptor-cache)

(defn register-effects!
  "Declare trusted effect contracts for `entries`, a map of Var to effect level
   (:pure, :local, :mutation or :io). Owners call this when they load, for
   operations whose contract Beichte cannot derive from source. A later
   declaration for the same Var replaces the earlier one."
  [entries]
  (doseq [[v effect] entries]
    (when-not (and (var? v) (contains? effect-levels effect))
      (throw (ex-info "Effect declarations map Vars to effect levels"
                      {:reason :invalid-effect-declaration :var v :effect effect}))))
  (swap! registered-effects merge entries)
  ;; Cached descriptors were proved against the earlier registry.
  (.clear ^java.util.Map descriptor-cache)
  nil)

(def ^:private core-namespaces
  "The namespaces whose public functions are declared here. All are pure, but
  the ones of `raster.arrays` that write an array have a local effect."
  '[raster.numeric raster.math raster.arrays])

(def ^:private numeric-hosts #{clojure.lang.RT clojure.lang.Numbers})
(def ^:private numeric-owners (into #{} (map #(symbol (.getName ^Class %))) numeric-hosts))

(def ^:private host-entries
  ;; Beichte does not know Clojure's unchecked arithmetic and casts, which
  ;; are inlined to these methods. The two divisions can fail and stay unknown.
  ;; What an operand that is an object adds is a flag, see `object-operand?`.
  (into {#'clojure.core/ex-info :pure}
        (for [^Class owner numeric-hosts
              ^java.lang.reflect.Method method (.getMethods owner)
              :let [method (.getName method)]
              :when (and (str/starts-with? method "unchecked")
                         (not (re-find #"divide|remainder" method)))]
          [[(.getName owner) (symbol method)] :pure])))

(defn- core-entries []
  (into host-entries
        (for [n core-namespaces, [sym v] (ns-publics n)]
          [v (if (and (= 'raster.arrays n) (contains? descriptor/array-mutating-base-names sym))
               :local :pure)])))

(def ^:private context-cache
  ;; {:inputs what the context was made of, :context Beichte context}
  (atom nil))

(defn- context-inputs
  "The declarations and the names of the core namespaces. Both are immutable
  values, so the same inputs mean the same context."
  []
  (into [@registered-effects]
        (map (fn [n] (when-not (find-ns n) (require n))
               (.getMappings ^clojure.lang.Namespace (the-ns n))))
        core-namespaces))

(defn get-raster-context
  "Return the declared Raster Beichte context. Its registry contains trusted
   contracts: core numerics plus every owner's registered declarations. A name
   added to a core namespace is declared too. Mutable helper analysis must use
   a fresh context."
  []
  (let [inputs (context-inputs)
        cached @context-cache]
    (if (and cached (every? true? (map identical? inputs (:inputs cached))))
      (:context cached)
      (let [registry (b/extend-registry (b/default-registry) (merge (core-entries) (first inputs)))
            context (b/make-context {:registry registry})]
        (reset! context-cache {:inputs inputs :context context})
        context))))

(defn init-raster-context!
  "Force initialization of the shared Raster Beichte context."
  []
  (get-raster-context)
  nil)

(defn- collect-locals
  "Collect free non-operator symbols from an expression for beichte's :locals.
   Excludes call-position symbols (they should resolve as vars, not locals)."
  [expr]
  (cond
    (symbol? expr)
    (when (and (not (namespace expr))
               (not (contains? form/known-form-heads expr)))
      #{expr})
    (seq? expr)
    ;; Skip head (operator position) — only collect from args
    (apply clojure.set/union #{} (map collect-locals (rest expr)))
    ;; A vector, a set or a map, whose entries are vectors.
    (coll? expr)
    (apply clojure.set/union #{} (map collect-locals expr))
    :else #{}))

(declare descriptor)

(defn analyze-effect
  "Analyze an expression and return its effect level (:pure, :local, :mutation, :io)."
  [expr]
  (:effect (descriptor expr)))

(defn analyze-var-effect
  "Analyze a var and return its effect level using fresh source evidence."
  [v]
  (b/analyze-var v (b/make-context {:registry (:registry (get-raster-context))})))

(defn- semantic-calls
  "Restore walker-devirtualized calls to the source-level operation recorded in
   their metadata before handing the expression to Beichte.  `.invk` is Raster
   dispatch IR, not a Clojure call Beichte can resolve; the carried
   :raster.op/original identity is the authoritative semantic seam.  Unknown
   `.invk` forms deliberately remain unchanged and therefore classify
   conservatively."
  [expr]
  (walk/postwalk
   (fn [node]
     (if (and (seq? node) (= '.invk (first node)))
       (if-let [operation (descriptor/semantic-op node)]
         (with-meta (apply list operation (descriptor/call-args node)) (meta node))
         node)
       node))
   expr))

(defn- proven-total-cast?
  "Use retained operand types or checked constant evidence, never a consumer's expected type."
  [expression]
  (when (= 1 (count (descriptor/call-args expression)))
    (let [operand (first (descriptor/call-args expression))
          source (some-> (when (instance? clojure.lang.IObj operand)
                           (types/sym-type-tag operand))
                         dtype/dtype-for-scalar-tag)
          target (some-> (descriptor/semantic-op expression) descriptor/cast-result-tag
                         dtype/dtype-for-scalar-tag)]
      (or (some? (numeric-constant/value expression))
          (and source target
               (= [:exact :exact] (scalar-conversion/policy source target)))))))

(defn- unchecked-operation?
  "Clojure's unchecked arithmetic and casts, also as the methods that they are
  inlined to."
  [operation]
  (and (symbol? operation)
       (contains? '#{nil "clojure.core" "clojure.lang.RT" "clojure.lang.Numbers"} (namespace operation))
       (str/starts-with? (name operation) "unchecked")))

(defn- object-operand?
  "Whether the typed program leaves an object conversion possible. A pure
  core function can still reject an argument or call a conversion method on
  it. Preserve that obligation even for core functions outside the scalar
  vocabulary. Array access has its own checks and expects an array object."
  [expression]
  (let [{:raster.effect/keys [object-operand] :raster.host/keys [parameters owner]} (meta expression)]
    (and (or object-operand (some '#{java.lang.Object} parameters))
         (let [op (descriptor/semantic-op expression)]
           (and (not (or (descriptor/aget-op? op) (descriptor/alength-op? op)))
                (or (and (symbol? op) (= "clojure.core" (namespace op)))
                    (contains? numeric-owners owner)
                    (unchecked-operation? op) (descriptor/cast-op? op)
                    (descriptor/comparison-op? op) (descriptor/scalar-op? op)))))))

(defn- source-cast-flags
  "Evaluation obligations for source casts derived from the shared descriptor.

   This deliberately derives from op-descriptor's closed conversion contract;
   it is not another function registry. Without retained operand dtypes here,
   checked integral casts remain conservatively non-removable. Local product
   lowering additionally retains its generic factory's reference conversion
   obligation explicitly. Untyped scoped binders require their own type evidence;
   this does not globally reinterpret their casts as reference conversions."
  [expr]
  (into #{}
   (mapcat (fn [node]
           (when (seq? node)
             (let [operation (descriptor/semantic-op node)]
               (if (not (descriptor/cast-op? operation))
                 (when (object-operand? node) [:object-operand])
                    (cond-> (if (object-operand? node) [:object-operand] [])
                        (and (not (proven-total-cast? node))
                             (= :reject (descriptor/cast-integral-narrowing operation))
                             (contains? '#{byte int long} (descriptor/cast-result-tag operation)))
                        (conj :checked-source-cast)
                        ;; This is denial-only evidence from the source factory:
                        ;; no optimizer may erase its conversion merely because
                        ;; the projected field is not otherwise used.
                        (true? (:raster.effect/source-reference-cast (meta node)))
                        (conj :source-reference-cast))))))
         (tree-seq coll? seq expr))))

(def ^:private descriptor-cache-capacity 65536)

(def ^:private descriptor-cache
  "Descriptors by expression key, least recently used evicted first. Scalar
   passes ask about the same expressions many times per fixpoint, and each
   analysis runs tools.analyzer over the whole expression."
  (java.util.Collections/synchronizedMap
   (proxy [java.util.LinkedHashMap] [1024 0.75 true]
     (removeEldestEntry [_]
       (> (.size ^java.util.Map this) (long descriptor-cache-capacity))))))

(defn- descriptor-key
  "Return a digest of `expr` including all of its metadata and `*ns*`.

   Metadata is part of the key because the analysis reads it: devirtualized
   calls carry their source operation there, and operand type tags decide
   whether a cast is total. Structural equality alone would ignore both.
   Unqualified symbols resolve in `*ns*`, so it is part of the key too."
  ^String [expr]
  (let [text (binding [*print-meta* true *print-length* nil *print-level* nil
                       *print-namespace-maps* false]
               (str (ns-name *ns*) "\n" (pr-str expr)))
        digest (.digest (java.security.MessageDigest/getInstance "SHA-256")
                        (.getBytes ^String text java.nio.charset.StandardCharsets/UTF_8))]
    (.formatHex (java.util.HexFormat/of) digest)))

(declare analyze-descriptor)

(defn- closed-registry-proof
  "Exact operation identities for expressions closed over declared contracts.
   Ordinary helpers, macros, special forms and interop need fresh analysis:
   Beichte's analyzed-Var cache is not a complete dependency footprint."
  [expr]
  (let [registry (:registry (get-raster-context))]
    (letfn [(proof [node]
              (cond
                (seq? node)
                (let [head (first node)
                      v (when (symbol? head) (resolve head))]
                  (when (and (var? v) (not (:macro (meta v)))
                             (some? (beichte-registry/lookup registry v)))
                    (let [children (mapv proof (rest node))]
                      (when (every? some? children)
                        (into [v] (mapcat identity children))))))

                ;; Collections may contain executable expressions, so their
                ;; analysis is deliberately not certified by a leaf proof.
                (coll? node) nil
                :else []))]
      (proof (semantic-calls expr)))))

(defn descriptor
  "Return the effect descriptor for a compiler IR expression.

   Uses beichte with :locals (free symbols treated as locally-bound)
   so it can analyze walked IR without var resolution failures.

   Conservative default: if beichte fails, returns {:effect :io :flags #{}}
   (assumed effectful). Only proven-pure expressions get :pure. Results are
   memoized only for closed declared-registry expressions, by metadata and
   exact resolved operation identities. Open expressions use a fresh Beichte
   context; cached source analysis must not survive helper redefinition."
  [expr]
  (if (not (seq? expr))
    {:effect :pure :flags #{}}
    (if-let [k (try
                 (when-let [proof (closed-registry-proof expr)]
                   [(descriptor-key expr) proof])
                 (catch Exception _ nil)
                 (catch StackOverflowError _ nil))]
      (or (.get ^java.util.Map descriptor-cache k)
          (let [result (analyze-descriptor expr)]
            (.put ^java.util.Map descriptor-cache k result)
            result))
      (analyze-descriptor expr))))

(defn- external-effect
  "What Beichte finds for `semantic-expr`. Passes ask about the same expression
  many times, so a compile request remembers it. Beichte resolves names in
  `*ns*` and reads host types from tags; both are part of the key."
  [semantic-expr]
  (let [tags (mapv #(:tag (meta %)) (tree-seq coll? seq semantic-expr))]
    (request/remember
     [::external-effect *ns* semantic-expr tags]
     #(b/analyze-full semantic-expr
                      (b/make-context {:registry (:registry (get-raster-context))})
                      (collect-locals semantic-expr)))))

(defn- analyze-descriptor
  [expr]
  (try
    (let [semantic-expr (semantic-calls expr)
          result (external-effect semantic-expr)
          result (if (map? result)
                   (update result :flags #(or % #{}))
                   {:effect (or result :io) :flags #{}})]
      (update result :flags into (source-cast-flags semantic-expr)))
    (catch Exception _
      ;; Conservative: unknown = effectful
      {:effect :io :flags #{}})
    (catch StackOverflowError _
      ;; Deep expressions overflow tools.analyzer — assume effectful
      {:effect :io :flags #{}})))

(defn removable-expr?
  "True if an unused expression can be dropped without changing semantics."
  [expr]
  (let [{:keys [effect flags]} (descriptor expr)]
    (and (= :pure effect)
         (empty? flags))))

(defn cse-safe-expr?
  "True if an expression is safe to common-subexpression eliminate.

   External purity is necessary but not sufficient: an allocator is removable
   when its result is dead, yet two live allocations have distinct mutable
   identities and must never be coalesced.  Keep that distinction here rather
   than teaching individual compiler markers or consumers to protect their
   operands. Declared storage writes, mutation and allocation also rule out CSE
   without reanalyzing the callee body. These contracts only deny sharing;
   their absence never substitutes for Beichte's purity proof."
  [expr]
  (and (seq? expr)
       (symbol? (first expr))
       (not (descriptor/alloc-op? (form/effective-op expr)))
       (not (when-let [op (descriptor/semantic-op expr)]
              (let [[contract] (descriptor/resolve-op-descriptor op)]
                (or (:buffer-write contract)
                    (true? (get-in contract [:effects :mutating?]))
                    (true? (get-in contract [:buffer :allocates?]))))))
       (removable-expr? expr)))

(defn replay-safe-value?
  "Stable scalar/identity operands safe to repeat or omit during substitution.
   This is not general purity or hoisting: open helpers, reads and arithmetic
   require an evaluate-once prefix. Only closed, proven-total source casts may
   wrap stable operands. Qualified Vars are not immutable local values."
  ([expression] (replay-safe-value? expression {}))
  ([expression environment]
   (let [expression (walk/postwalk
                     #(if-let [tag (and (symbol? %) (get environment %))]
                        (vary-meta % assoc :raster.type/tag tag) %) expression)]
     (or (nil? expression) (number? expression) (boolean? expression)
         (string? expression) (char? expression) (keyword? expression)
         (and (symbol? expression) (contains? environment expression))
         (and (seq? expression)
              (not (contains? environment (first expression)))
              (descriptor/cast-op? (descriptor/semantic-op expression))
              (some? (closed-registry-proof expression))
              (proven-total-cast? expression)
              (replay-safe-value? (first (descriptor/call-args expression)) environment))))))

;; ---- integers and sizes ---------------------------------------------

(def ^:private integer-operations
  "The operations of Clojure that make an integer of integers."
  (into #{} (mapcat #(vector % (symbol "clojure.core" (name %))))
        '[quot rem mod min max inc dec
          unchecked-add unchecked-subtract unchecked-multiply unchecked-negate unchecked-inc unchecked-dec
          unchecked-add-int unchecked-subtract-int unchecked-multiply-int unchecked-negate-int
          unchecked-inc-int unchecked-dec-int]))

(defn- integer-operation? [operation]
  (or (contains? integer-operations operation)
      (and (descriptor/arithmetic-op? operation) (not (descriptor/division-op? operation)))))

(defn integer-tag
  "`int` or `long`, the carrier of an `expression` that is known to be an
  integer, else nil. It is read from the checked type of a form or a name, or
  told by a constant, a cast or a length. `tags` has the dispatch tags of names.
  An operation without a type is a `long` when an operand is one; over `int`
  alone it may be either and is not told."
  [expression tags]
  (let [operation (when (seq? expression) (descriptor/semantic-op expression))
        checked (when (instance? clojure.lang.IObj expression) (types/sym-type-tag expression))
        tag (cond (integer? expression) (if (instance? Integer expression) 'int 'long)
                  checked checked
                  (symbol? expression) (get tags expression)
                  (descriptor/cast-result-tag operation) (descriptor/cast-result-tag operation)
                  (descriptor/alength-op? operation) 'long
                  (integer-operation? operation)
                  (let [operands (map #(integer-tag % tags) (descriptor/call-args expression))]
                    (cond (not-every? some? operands) nil
                          (str/ends-with? (name operation) "-int") 'int
                          (some '#{long} operands) 'long)))]
    (get '{int int, long long, byte int, short int} tag)))

(defn stable-integer?
  "Whether `expression` is an integer that is the same number each time it is
  evaluated, with no effect: a constant, a name of a primitive number, the
  length of a named array, or integer arithmetic over these. An object may
  convert to another number the next time."
  [expression tags]
  (letfn [(stable? [x]
            (let [operation (when (seq? x) (descriptor/semantic-op x))
                  operands (when operation (descriptor/call-args x))]
              (cond (symbol? x) (contains? '#{byte short int long float double}
                                           (or (types/sym-type-tag x) (get tags x)))
                    (descriptor/alength-op? operation) (and (= 1 (count operands)) (symbol? (first operands))
                                                            (nil? (namespace (first operands))))
                    (seq? x) (and (or (descriptor/cast-op? operation) (integer-operation? operation))
                                  (every? stable? operands))
                    :else (integer? x))))]
    (boolean (and (integer-tag expression tags) (stable? expression)))))

(defn allocated-length
  "The length of the array that a call of an allocator makes, as a
  `stable-integer?`. nil where it is none, or not known."
  [expression tags]
  (when (seq? expression)
    (let [operation (form/effective-op expression)
          [argument size :as arguments] (descriptor/call-args expression)
          length (cond (or (not (descriptor/alloc-op? operation)) (empty? arguments)) nil
                       (contains? descriptor/alloc-sym->array-tag operation) argument
                       (nil? size) (list 'clojure.core/alength argument)
                       (= 2 (count arguments)) size)]
      (when (stable-integer? length tags) length))))
