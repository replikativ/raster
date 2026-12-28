(ns raster.core
  "Typed multiple dispatch for Clojure.

  Quick start with ns-raster (experimental):

    (raster.core/ns-raster my.app
      \"Optional docstring.\"
      (:require [raster.linalg.core :as la]))

  This is equivalent to:

    (ns my.app
      (:refer-clojure :exclude [+ - * / zero? min max abs sqrt pow
                                mod rem quot
                                bit-and bit-or bit-xor bit-not
                                bit-shift-left bit-shift-right
                                unsigned-bit-shift-right
                                < <= > >= == even? odd? pos? neg?
                                aget aset alength aclone])
      (:require [raster.core :refer [deftm ftm defvalue defabstract defval
                 specialize
                                     methods-of ambiguities print-methods
                                     invoke prefer-method! remove-method! unregister!]]
                [raster.numeric :refer [+ - * / zero? min max abs sqrt pow
                                        mod rem quot
                                        bit-and bit-or bit-xor bit-not
                                        bit-shift-left bit-shift-right
                                        unsigned-bit-shift-right
                                        < <= > >= == even? odd? pos? neg?
                                        zero one sign clamp similar
                                        real-value derivative-value
                                        add! sub! scale! axpy!]]
                [raster.arrays :refer [aget aset alength aclone]]
                [raster.linalg.core :as la]))

  ns-raster is experimental — feedback welcome. You can always use plain ns
  with explicit :refer-clojure :exclude and :require forms instead.

  Inside deftm bodies, typed macros are available:
  - (broadcast [syms...] expr) — functional element-wise map over arrays
  - (muladd expr) — rewrite (+ a (* b c)) to (Math/fma b c a)

  Each deftm call adds a typed method to a generic function.
  Dispatch selects the most-specific matching method based on
  argument types, using instanceof checks at runtime."
  (:refer-clojure :exclude [defn])
  (:require [clojure.string :as str]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.world :as world]
            [raster.compiler.core.dispatch-errors :as errors]
            [raster.compiler.core.frontend :as frontend]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.util :as util]
            [raster.compiler.core.specialize :as specialize]
            [raster.compiler.backend.jvm.valhalla :as valhalla]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.typed-dispatch :as typed-dispatch]))

(def ^:private simplify-fn
  (delay (requiring-resolve 'raster.compiler.passes.scalar.simplify/simplify)))

(def ^:private simd-pass (atom nil))

(clojure.core/defn- simd-pass-fn
  "No part of raster-core. Without it a parallel form runs as a scalar loop. Not
  a delay: loading takes a lock, and a delay has one too."
  []
  (or @simd-pass
      (reset! simd-pass (try (requiring-resolve 'raster.compiler.backend.jvm.par-simd/simd-pass)
                             (catch java.io.FileNotFoundException _ (fn [form] {:form form}))))))

(def ^:private compile-typed-impl-fn
  (delay (requiring-resolve 'raster.compiler.backend.jvm.bytecode/compile-typed-impl!)))

(def ^:private inline-ad-applications-fn
  (delay (requiring-resolve 'raster.ad.inline/inline-ad-applications)))

(clojure.core/defn- simplify-form [form]
  (@simplify-fn form))

(def ^:dynamic ^:no-doc *simplify?*
  "When true, algebraic simplification is applied to walked deftm bodies.
  Eliminates identity operations (+0, *1, etc.) and folds constants."
  false)

(def ^:dynamic *warn-on-boxed-dispatch*
  "When true, warn when the walker cannot devirtualize a deftm call to a
  typed .invk path — analogous to Clojure's *warn-on-reflection*.
  This means the call will go through boxed IFn dispatch at runtime.
  Enable with (set! *warn-on-boxed-dispatch* true) in the ns form."
  false)

;; ================================================================
;; ns-raster — convenience namespace macro (experimental)
;; ================================================================

(def ^:no-doc raster-clojure-excludes
  "Clojure.core symbols that raster.numeric and raster.arrays replace."
  '[+ - * / zero? min max abs sqrt pow
    mod rem quot
    bit-and bit-or bit-xor bit-not
    bit-shift-left bit-shift-right
    unsigned-bit-shift-right
    < <= > >= == even? odd? pos? neg?
    aget aset alength aclone])

(def ^:no-doc raster-numeric-refers
  "Symbols to refer from raster.numeric."
  '[+ - * / zero? min max abs sqrt pow
    mod rem quot
    bit-and bit-or bit-xor bit-not
    bit-shift-left bit-shift-right
    unsigned-bit-shift-right
    < <= > >= == even? odd? pos? neg?
    zero one sign clamp similar
    real-value derivative-value
    add! sub! scale! axpy!])

(def ^:no-doc raster-core-refers
  "Symbols to refer from raster.core."
  '[defn deftm ftm defvalue defabstract defval
    specialize
    methods-of ambiguities print-methods
    invoke prefer-method! remove-method! unregister!])

(def ^:no-doc raster-array-refers
  "Symbols to refer from raster.arrays."
  '[aget aset alength aclone])

(defmacro ns-raster
  "Like clojure.core/ns, but auto-imports raster's polymorphic arithmetic,
  core macros, and typed arrays.  All standard ns clauses (:require, :import,
  :use, :refer-clojure, etc.) work as normal — they are merged with the
  raster defaults.

  EXPERIMENTAL — this macro may change based on user feedback.
  You can always use plain (ns ...) with explicit :refer-clojure/:require instead.

  Usage:
    (raster.core/ns-raster my.app
      \"My awesome app.\"
      (:require [raster.linalg.core :as la]
                [clojure.string :as str])
      (:import (java.util Date)))"
  {:arglists '([name docstring? attr-map? references*])}
  [name & references]
  (let [;; Parse optional docstring and attr-map (same as clojure.core/ns)
        docstring  (when (string? (first references)) (first references))
        references (if docstring (next references) references)
        metadata   (when (map? (first references)) (first references))
        references (if metadata (next references) references)
        ;; Group user references by kind
        user-refs (group-by first references)
        ;; Merge :refer-clojure excludes
        user-rc (first (get user-refs :refer-clojure))
        user-rc-filters (when user-rc (rest user-rc))
        ;; Extract user's :exclude list if any
        user-excludes (when user-rc-filters
                        (let [pairs (partition 2 user-rc-filters)
                              excl-pair (first (filter #(= :exclude (first %)) pairs))]
                          (when excl-pair (second excl-pair))))
        merged-excludes (vec (distinct (concat raster-clojure-excludes user-excludes)))
        ;; Rebuild :refer-clojure with merged excludes + any other filters (:only, :rename)
        other-rc-filters (when user-rc-filters
                           (mapcat identity
                                   (remove #(= :exclude (first %))
                                           (partition 2 user-rc-filters))))
        rc-clause `(:refer-clojure :exclude ~merged-excludes ~@other-rc-filters)
        ;; Merge :require — prepend raster requires before user's
        user-requires (mapcat rest (get user-refs :require))
        raster-requires [`[~'raster.core :refer ~raster-core-refers]
                         `[~'raster.numeric :refer ~raster-numeric-refers]
                         `[~'raster.arrays :refer ~raster-array-refers]]
        merged-require (when-let [all (seq (concat raster-requires user-requires))]
                         `(:require ~@all))
        ;; Pass through all other reference types unchanged
        other-refs (mapcat identity
                           (vals (dissoc user-refs :refer-clojure :require)))
        ;; Assemble final references
        all-refs (concat [rc-clause]
                         (when merged-require [merged-require])
                         other-refs)]
    `(ns ~(if (or docstring metadata)
            (cond-> name
              docstring (vary-meta assoc :doc docstring)
              metadata  (vary-meta merge metadata))
            name)
       ~@all-refs)))

(defn- build-walker-type-env
  "The parameter environment of the walker. With `:signatures? false` the
  signatures of function parameters are left out."
  [params annotations & {:keys [signatures?] :or {signatures? true}}]
  (let [env (inf/build-param-type-env params (types/extract-tags params annotations) annotations)]
    (if signatures? env (update-vals env #(dissoc % :fn-info)))))

(defn- validate-annotations!
  "Warn about type annotations that don't resolve to known types."
  [fn-label params tags]
  (doseq [[param tag] (map vector params tags)]
    (when (and tag (symbol? tag)
               (not= tag 'Object)
               (not (contains? #{'double 'long 'float 'int 'boolean
                                 'byte 'short 'char 'void
                                 'doubles 'longs 'floats 'ints
                                 'bytes 'shorts 'chars 'booleans
                                 'objects 'Double 'Long 'Float
                                 'Integer 'Boolean 'Byte 'Short
                                 'Character 'Void 'Object} tag))
               (not (try (Class/forName (str tag)) (catch Exception _ nil)))
               (not (try (let [resolved (ns-resolve *ns* tag)]
                           (when (class? resolved) resolved))
                         (catch Exception _ nil))))
      (binding [*out* *err*]
        (println (str "WARNING: " fn-label " — type annotation '" tag
                      "' on param '" param "' cannot be resolved. "
                      "Will dispatch as Object."))))))

(defn- parse-method
  "The signature and body of a method written as a parameter vector followed by
  `ret-args`: an optional `:- Ret` and the body. Without `:- Ret` the result
  type is that of the metadata `^{:- Ret}` on the vector. `:interface` is the
  typed interface that the method implements."
  [param-vec ret-args fn-label]
  (let [[ret-type body] (if (= :- (first ret-args))
                          [(second ret-args) (nnext ret-args)]
                          [(types/meta-type-annotation param-vec) ret-args])
        {:keys [params annotations]} (types/parse-typed-params param-vec)
        tags (types/extract-tags params annotations)]
    (validate-annotations! fn-label params tags)
    {:params params :annotations annotations :tags tags :body body
     :ret-tag (when ret-type (types/annotation->tag ret-type nil))
     :interface (types/ensure-fn-interface! tags)}))

(defn- walk-ftm
  "The `:walked` body of a parsed `ftm` and the `:source` it was made from, with
  its macros expanded. `locals` are the names around it, of which no type is
  known. `source` is given where the body is part of a checked source."
  [{:keys [params annotations tags ret-tag body]} locals source]
  (let [locals (vec (remove (set params) locals))
        analyzed (frontend/analyze-source body (into params locals) annotations
                                          {:tags (into tags (map (constantly 'Object)) locals)
                                           :ret ret-tag :check? (nil? source)})]
    {:walked (cond->> (frontend/walk-analyzed analyzed (build-walker-type-env params annotations :signatures? false))
               *simplify?* (mapv simplify-form))
     :source (or source @(:expansion analyzed))}))

;; ================================================================
;; Bytecode-compiled typed impls (opt-in, lazy-loaded)
;; ================================================================

(clojure.core/defn ^:no-doc jit-walk-with-tc
  "Check and walk the source of a method for JIT compilation.
  Julia model: type inference + devirtualization happens at first invocation,
  not at definition time."
  [source-body params tags annotations source-ns return-tag]
  (binding [*ns* (or source-ns *ns*)]
    (frontend/walk-source source-body params annotations
                          {:source-ns *ns* :tags tags :ret return-tag
                           :type-env (build-walker-type-env params annotations)})))

(def ^:dynamic *jit-simd?*
  "Opt-in: vectorize par/map and par/reduce in the lazy-JIT bytecode upgrade via
  the JDK Vector API (par-simd/simd-pass), the same codegen compile-aot uses.

  Default FALSE. The emitted vector bytecode is correct and identical to
  compile-aot's, but when a small kernel (e.g. a dim~50 cos-dist) is invoked
  through the deftm `.invk` interface inside a hot loop, C2's escape analysis
  fails to scalarize the per-call DoubleVector temporaries — they heap-allocate
  every call, and at millions of calls that is a large net regression (measured
  ~12x on UMAP kNN) despite the loop body being 'vectorized'. compile-aot does
  not hit this because it inlines the kernel into its caller so EA can see the
  whole region. Until lazy-JIT SIMD is made reliably scalarizable across the
  .invk boundary, SIMD out of the box lives in compile-aot; bind this to true to
  opt a lazy-JIT kernel into SIMD when you know it pays (large bounds, or the
  kernel is the whole hot method). simd-pass keeps a scalar tail + falls back to
  a scalar loop, so results stay correct (reductions reorder FP adds like BLAS)."
  false)

(defn- simd-expand-jit-body
  "Replace par forms in a lazy-JIT walked body with SIMD code when *jit-simd?*.
  Per-form: vectorize via simd-pass, else leave the par form for bytecode's
  scalar expansion. Never throws — a failed form keeps its scalar shape."
  [walked-body source-ns]
  (if-not *jit-simd?*
    walked-body
    (binding [*ns* (or source-ns *ns*)]
      (mapv (fn [form]
              (try (:form ((simd-pass-fn) form))
                   (catch Throwable _ form)))
            walked-body))))

(clojure.core/defn ^:private emit-owned-bytecode!
  "Emit against historical inputs and validate BEFORE publishing an impl.
   Lazy materialization can change dependency metadata on the first attempt;
   retry the emission, not its certificate, using the same bounded policy as
   static bytecode production. No numeric body executes here."
  [emitter class-name params tags return-tag body source-ns typed-interface mangled-sym]
  (loop [attempt 0]
    (let [{owned-body :body invocation-catalog :catalog binding-catalog :binding-catalog
           reduction-catalog :reduction-catalog}
          ((requiring-resolve 'raster.compiler.backend.jvm.bytecode/retain-invocation-occurrences) body)
          dependencies ((requiring-resolve 'raster.compiler.backend.jvm.bytecode/emission-input-snapshots)
                        body source-ns)
          revision (world/revision)
          inputs (atom {:static [] :values [] :reduction-sources reduction-catalog})
          implementation
          (binding [me/*emission-inputs* inputs]
            (emitter (str class-name (gensym "__owned")) params tags return-tag
                     owned-body source-ns typed-interface (str (ns-name source-ns)) (str mangled-sym)))
          emission {:backend :jvm-bytecode :implementation implementation
                    :params params :tags tags :return-tag return-tag :body owned-body :source-ns source-ns
                    :invocation-catalog invocation-catalog
                    :binding-catalog binding-catalog :binding-contexts (:binding-contexts @inputs)
                    :floating-conversion-contexts (:floating-conversion-contexts @inputs)
                    :array-read-contexts (:array-read-contexts @inputs)
                    :array-allocation-contexts (:array-allocation-contexts @inputs)
                    :reduction-catalog reduction-catalog
                    :reduction-expansions (:reduction-expansions @inputs)
                    :reduction-contexts (:reduction-contexts @inputs)
                    :body-contexts (:body-contexts @inputs)
                    :typed-return-bridges (:typed-return-bridges @inputs)
                    :invocation-contexts (:invocation-contexts @inputs)
                    :typed-interface typed-interface
                    :dependency-snapshots (into dependencies (:values @inputs))
                    :static-inputs (:static @inputs) :definition-revision revision
                    :completed-definition-revision (world/revision)}
          failure (when implementation
                    (try (me/assert-emission-inputs-current! emission) nil
                         (catch clojure.lang.ExceptionInfo e e)))]
      (if (and failure (< attempt 2) (me/retryable-emission-change? failure))
        (recur (inc attempt))
        (do (when failure (throw failure))
            {:implementation implementation :emission emission})))))

;; ----------------------------------------------------------------
;; An implementation in its Var
;;
;; The Var of an implementation holds a stub until the first call, then the
;; compiled code. A change of the world (`world/advance!`) puts the stub back,
;; and the next call asks whether the code still holds. `::jit-spec` is there
;; while the stub is, `::lazy` always:
;;
;;   :stub :spec  what stands there before the first call, and how to compile
;;   :generic     the symbol of the generic that the method belongs to
;;   :made        an atom with the code compiled last, as `world/settle` gives it
;; ----------------------------------------------------------------

(clojure.core/defn- load-compiler!
  "Load what a compile needs and `raster.core` cannot require. Loading takes a
  lock of its own, that of `requiring-resolve`, which a thread may hold that
  loads a namespace and compiles a method there. So this comes before
  `world/definitions` is taken, and resolves outside of a delay."
  []
  (run! requiring-resolve frontend/checker-parts)
  (requiring-resolve 'raster.compiler.backend.jvm.bytecode/compile-typed-impl!)
  (when *jit-simd?* (simd-pass-fn))
  (when (contains? (loaded-libs) 'raster.ad.reverse) (requiring-resolve 'raster.ad.inline/inline-ad-applications)))

(defmacro ^:private with-definitions
  "Evaluate body while no other thread changes a method or compiles one."
  [& body]
  `(do (load-compiler!) (locking world/definitions ~@body)))

(clojure.core/defn- put-implementation!
  "Put new in place of old in impl-var and in the method of its generic, and
  change the metadata of impl-var by f. Call it under the monitor of impl-var
  while old is its root. The root comes last: its watches run in this call, and
  one of them may change the method again. Compiled callers are linked to the
  new root by such a watch (`raster.runtime.callsites`)."
  [impl-var generic tags old new f]
  (when-let [table (get @dispatch/dispatch-tables generic)]
    (dispatch/replace-implementation! table tags old new))
  (alter-meta! impl-var f)
  (world/put-derived! impl-var new))

(clojure.core/defn- compiled-implementation [made]
  (get-in made [:result :implementation]))

(clojure.core/defn ^:no-doc restore-stub!
  "Put the stub back in impl-var if compiled code is there. A change of the
  world comes here under the monitor of the Var that changed, so this takes no
  monitor but that of impl-var."
  [impl-var]
  (locking impl-var
    (when-let [{:keys [stub spec generic made]} (::lazy (meta impl-var))]
      (let [compiled (compiled-implementation @made)]
        (when (and compiled (identical? compiled (.getRawRoot ^clojure.lang.Var impl-var)))
          (put-implementation! impl-var generic (:tags spec) compiled stub #(assoc % ::jit-spec spec)))))))

(clojure.core/defn- install-made!
  "Put the code of the settled `made` in place of old in impl-var, whose
  readers are registered (`world/read-by!`). It is put there only while its
  basis holds: a change that comes later finds it and puts the stub back. If the
  definition itself was replaced, or others keep changing, it is not put there.
  Returns the code. That is right for a call that began before the change and for
  no other."
  [impl-var generic tags old made f]
  (let [implementation (compiled-implementation made)]
    (loop [made made, attempt 0]
      (when-not (locking impl-var
                  (cond
                    (not (identical? old (.getRawRoot ^clojure.lang.Var impl-var))) :replaced
                    (world/current? made)
                    (do (when-let [{kept :made} (::lazy (meta impl-var))] (reset! kept made))
                        (put-implementation! impl-var generic tags old implementation #(f (dissoc % ::jit-spec)))
                        :installed)))
        (when-let [made (and (< attempt 8) (world/renewed made))]
          ;; The change that was counted meanwhile has dropped this reader.
          (world/read-by! impl-var (:basis made))
          (recur made (inc attempt)))))
    implementation))

(declare ensure-walked-body!)

(clojure.core/defn- compile-failure
  "A readable error message with source context."
  [e impl-var mangled-sym params tags return-tag source-ns]
  (let [text (str mangled-sym)
        idx (clojure.string/index-of text "_m_")
        base-name (when idx (subs text 0 idx))
        type-sig (when idx (subs text (+ idx 3)))
        cause-msg (loop [t e]
                    (if-let [c (.getCause ^Throwable t)] (recur c) (.getMessage ^Throwable t)))]
    (ex-info (str "Bytecode compilation failed for `"
                  (or base-name mangled-sym) "`"
                  (when type-sig (str " [" (clojure.string/replace type-sig "_" ", ") "]"))
                  " in " (ns-name source-ns) ".\n"
                  "  Cause: " cause-msg "\n"
                  "  Params: " (pr-str (mapv vector params tags)))
             {:var impl-var
              :function (or base-name mangled-sym)
              :ns (ns-name source-ns)
              :params params
              :tags tags
              :return-tag return-tag}
             e)))

(declare ensure-walked-body!)

(clojure.core/defn- compile-walked
  "Compile a walked method: {:implementation :emission}."
  [body mangled-sym params tags return-tag source-ns typed-iface-name]
  (let [;; Use the same retained AD program as AOT, without expanding ordinary
        ;; helper boundaries or rewalking its typed conversions. Lazy resolution
        ;; avoids the raster.ad.inline -> raster.core namespace cycle.
        body (if (some '#{raster.ad.reverse/value+grad raster.ad.reverse/grad} (tree-seq coll? seq body))
               (binding [*ns* source-ns]
                 (mapv #(@inline-ad-applications-fn % (zipmap params tags)) body))
               body)
        ;; Vectorize par/map + par/reduce out of the box (scalar fallback inside).
        body (simd-expand-jit-body body source-ns)
        class-name (str "raster.compiled.DT_" (.replace (str mangled-sym) "." "_")
                        "_" (bit-and (hash body) 0x7FFFFFFF)
                        "_" (mod (System/nanoTime) 1000000))]
    (emit-owned-bytecode! @compile-typed-impl-fn class-name params tags return-tag
                          body source-ns typed-iface-name mangled-sym)))

(clojure.core/defn- compile-method
  "Walk the method of impl-var and compile it: {:implementation :emission}.
  Required source walking must succeed before optional bytecode compilation;
  never uses a stale body after a failed walk."
  [impl-var mangled-sym params tags return-tag walked-body source-ns typed-iface-name annotations source-body lookups]
  (let [source-var (ns-resolve source-ns mangled-sym)
        source-entry (me/capture-source-entry
                      source-var {:params params :tags tags :annotations annotations
                                  :source-body source-body :source-ns source-ns
                                  :typed-interface typed-iface-name :return-tag return-tag})
        compile (fn [entry]
                  ;; The walked body is kept before the emission captures its
                  ;; dependencies: a later reader that fills this cache must not
                  ;; invalidate the code. It never holds the AD/SIMD-transformed body.
                  (let [body (cond entry (ensure-walked-body! source-var)
                                   (and source-body annotations)
                                   (do (dispatch/check-lookups! source-ns lookups mangled-sym)
                                       (jit-walk-with-tc (vec source-body) params tags annotations source-ns return-tag))
                                   :else walked-body)]
                    (try (compile-walked body mangled-sym params tags return-tag source-ns typed-iface-name)
                         (catch Exception e
                           (util/rethrow-compiler-invariant! e)
                           (throw (compile-failure e impl-var mangled-sym params tags return-tag source-ns))))))
        made (when source-entry
               (try (compile source-entry)
                    (catch Throwable e
                      (when (me/source-entry-current? source-entry) (throw e)))))]
    ;; Original source lineage was captured BEFORE walking. The emitted
    ;; :body is transformed code and cannot reconstruct this evidence.
    ;; Where another definition is being put in place, its walked body may
    ;; have been used: compile this one from its own source, without evidence.
    (if (and made (me/source-entry-current? source-entry))
      (assoc-in made [:emission :source-entry] source-entry)
      (compile nil))))

(clojure.core/defn ^:no-doc do-bytecode-upgrade!
  "Compile a deftm body to bytecode in the current world and swap the -impl var
  while its root is `old`, that of the definition the body belongs to.
  Julia model: checks and walks the source body at JIT time. Returns the
  implementation. Call it under `world/definitions`."
  [impl-var mangled-sym params tags return-tag walked-body source-ns typed-iface-name
   & {:keys [annotations source-body lookups old]
      :or {old (.getRawRoot ^clojure.lang.Var impl-var)}}]
  ;; Create a compilation DCL if not already in a compilation scope.
  ;; Required walking retains the same loader as subsequent emission.
  (binding [me/*compilation-classloader* (or me/*compilation-classloader*
                                             (clojure.lang.DynamicClassLoader.
                                              (.getContextClassLoader (Thread/currentThread))))]
    (let [{:keys [basis] {:keys [emission]} :result :as made}
          (world/settle nil #(compile-method impl-var mangled-sym params tags return-tag walked-body source-ns
                                             typed-iface-name annotations source-body lookups))]
      (world/read-by! impl-var basis)
      ;; Compiler-owner data for paired primal/residual emission.
      ;; This is the actual input consumed by the successful bytecode
      ;; emitter, not a reconstructed source body or a source-policy
      ;; assertion. Consumers must match the implementation by identity
      ;; and retain the ordinary selected-definition/dependency guards.
      (install-made! impl-var (::generic (meta (ns-resolve source-ns mangled-sym))) tags old made
                     #(assoc % ::bytecode-emission emission)))))

(clojure.core/defn ^:no-doc ensure-bytecode-implementation!
  "The implementation in impl-var, compiled if it is not yet or if what it was
  compiled from has changed. Does not invoke its numerical body. The code is
  that of a definition current during this call, and may be replaced by now."
  [impl-var]
  (if-not (::jit-spec (meta impl-var))
    (.getRawRoot ^clojure.lang.Var impl-var)
    (with-definitions
      (let [[{::keys [jit-spec lazy]} root] (locking impl-var
                                              [(meta impl-var) (.getRawRoot ^clojure.lang.Var impl-var)])
            kept (some-> (:made lazy) deref world/renewed)]
        (cond
          (nil? jit-spec) root
          kept (do (world/read-by! impl-var (:basis kept))
                   (install-made! impl-var (:generic lazy) (:tags jit-spec) root kept identity))
          :else
          (let [{:keys [mangled-sym params tags return-tag walked-body source-ns-name typed-iface-name
                        annotations source-body lookups]} jit-spec]
            (do-bytecode-upgrade!
             impl-var mangled-sym params tags return-tag walked-body (the-ns source-ns-name) typed-iface-name
             :annotations annotations :source-body source-body :lookups lookups :old root)))))))

(clojure.core/defn ^:no-doc ready-implementation
  "The current implementation in impl-var as a function, compiled if it is
  not yet. Every call of a typed method goes through here, so it sees a new
  root of the Var. The stub is no IFn."
  [impl-var]
  (loop [attempt 0]
    (let [implementation (.getRawRoot ^clojure.lang.Var impl-var)]
      (if (instance? clojure.lang.IFn implementation)
        implementation
        (let [compiled (ensure-bytecode-implementation! impl-var)]
          (cond
            (instance? clojure.lang.IFn compiled) compiled
            ;; Another thread is putting something in place: wait for it.
            (< attempt 1000) (do (locking impl-var) (recur (inc attempt)))
            :else (throw (ex-info (str "No implementation of " impl-var)
                                  {:reason :no-implementation :var impl-var}))))))))

(defonce ^:private stub-makers (atom {}))

(clojure.core/defn ^:no-doc lazy-implementation!
  "Give impl-var a stub, with the plan `spec` to compile the method. The stub
  is an object of the typed interface, whose call compiles the method and goes
  to its code. One class serves all methods with this interface."
  [impl-var generic {:keys [typed-iface-name] :as spec}]
  (let [make (or (get @stub-makers typed-iface-name)
                 (let [{:keys [param-tags]} (get @types/fn-interface-by-name typed-iface-name)
                       arguments (types/interface-params (repeatedly (count param-tags) #(gensym "arg__")) param-tags)
                       make (eval `(fn [v#]
                                     (reify ~typed-iface-name
                                       (~'invk [this# ~@arguments]
                                         ;; Clojure calls more than 20 arguments as a list.
                                         (~@(when (< 20 (count arguments)) [`apply]) (ready-implementation v#)
                                          ~@(map #(with-meta % nil) arguments)
                                          ~@(when (< 20 (count arguments)) [nil]))))))]
                   (get (swap! stub-makers #(if (contains? % typed-iface-name) % (assoc % typed-iface-name make)))
                        typed-iface-name)))
        stub (make impl-var)]
    (locking impl-var
      (alter-meta! impl-var #(-> % (dissoc ::bytecode-emission)
                                 (assoc ::jit-spec spec
                                        ::lazy {:stub stub :spec spec :generic generic :made (atom nil)})))
      (.bindRoot ^clojure.lang.Var impl-var stub))
    stub))

(clojure.core/defn ^:no-doc register-lazy-method!
  "`dispatch/register-method!` for the method whose implementation is in
  impl-var, returning the generic. The method table gets what stands there when it
  is registered: a call, or a change, may have come since the stub was put there."
  [source fn-name tags source-ns impl-var iface target warning-meta]
  (locking world/definitions
    (let [{:keys [stub generic]} (::lazy (meta impl-var))
          registered (dispatch/register-method! source fn-name tags source-ns stub iface target warning-meta)]
      (locking impl-var
        (dispatch/replace-implementation! (get @dispatch/dispatch-tables generic) tags stub
                                          (.getRawRoot ^clojure.lang.Var impl-var)))
      registered)))

(clojure.core/defn ^:no-doc ensure-current-owned-bytecode!
  "Realize or renew an owned implementation without executing numerical code.
   Renewal emits NEW code from still-current frozen source; it never refreshes
   an old artifact's observations. Enclosing owners must discard/retry after
   any dependency change, and previously returned executables remain stale."
  [impl-var]
  (with-definitions
    (binding [me/*emission-inputs* nil]
      (ensure-bytecode-implementation! impl-var))
    (let [emission (::bytecode-emission (meta impl-var))
          _ (when-not (and (= :jvm-bytecode (:backend emission))
                           (identical? (:implementation emission) (var-get impl-var)))
              (throw (ex-info "Current bytecode requires its actual owning implementation"
                              {:reason :unowned-bytecode-implementation :var impl-var})))
          failure (try (me/assert-emission-inputs-current! emission) nil
                       (catch clojure.lang.ExceptionInfo error error))
          ;; Older concrete producers may predate source-cache publication.
          ;; Renew from frozen source rather than restamping their observations.
          source-var (some-> (:source-entry emission) :source-var)
          missing-walk? (and source-var
                             (not (seq (::deftm-walked-body (meta source-var)))))]
      (if-not (or failure missing-walk?)
        emission
        (do
          (when (and failure (not (me/retryable-emission-change? failure)))
            (throw failure))
          (let [{:keys [source-name params tags return-tag source-ns typed-interface
                        annotations source-body] :as lineage} (:source-entry emission)]
            (me/assert-source-entry-current! lineage)
            (when-not (and (sequential? source-body) (seq source-body)
                           (sequential? annotations) (= (count params) (count annotations)))
              (throw (ex-info "Bytecode renewal requires its complete original source plan"
                              {:reason :unusable-bytecode-renewal-source :var impl-var})))
            (when-not (and (identical? source-ns (.ns ^clojure.lang.Var impl-var))
                           (= (.sym ^clojure.lang.Var impl-var) (symbol (str source-name "-impl")))
                           (= params (:params emission)) (= tags (:tags emission))
                           (= return-tag (:return-tag emission))
                           (= typed-interface (:typed-interface emission)))
              (throw (ex-info "Bytecode renewal lost its original source correspondence"
                              {:reason :unowned-bytecode-renewal :var impl-var})))
            ;; Do not lend an enclosing stale proof owner to dependency
            ;; compilation, and do not synthesize source from transformed body.
            (binding [me/*emission-inputs* nil
                      me/*compilation-classloader* (.getClassLoader (class (:implementation emission)))]
              (do-bytecode-upgrade! impl-var source-name params tags return-tag nil
                                    source-ns typed-interface
                                    :annotations annotations :source-body source-body
                                    :old (:implementation emission)))
            (let [fresh (::bytecode-emission (meta impl-var))]
              (when-not (and (not (identical? fresh emission))
                             (not (identical? (:implementation fresh) (:implementation emission)))
                             (identical? (:implementation fresh) (var-get impl-var)))
                (throw (ex-info "Bytecode renewal did not publish a new owned implementation"
                                {:reason :failed-bytecode-renewal :var impl-var})))
              (me/assert-emission-inputs-current! fresh)
              fresh)))))))

;; ================================================================
;; Walked body registry — avoids quoting large walked bodies into
;; macro expansions, which would hit Clojure's 64KB method limit when
;; the body has many .invk calls with metadata.
;; ================================================================

(defonce ^:private walked-body-registry
  (atom {}))

(clojure.core/defn walked-body-for
  "Retrieve a stored walked body by mangled symbol key."
  [key]
  (get @walked-body-registry key))

(clojure.core/defn ^:no-doc source-metadata
  "The metadata of the method in v, for a reader of its source. A function of
  `defn*` whose Var holds another one by now has none."
  [v]
  (world/ask (or (dispatch/owning-generic v) v) [:source v]
             #(let [{::keys [deftm-root] :as m} (meta v)]
                (if (or (nil? deftm-root) (identical? deftm-root (.getRawRoot ^clojure.lang.Var v)))
                  m
                  (dissoc m ::deftm ::deftm-raw-body ::deftm-walked-body)))
             #(world/very (or (::deftm-source-body %) (::deftm-raw-body %)))))

(declare walk-plain-source)

(clojure.core/defn- walk-source
  "Walk the source of a method, given its metadata. The names in it mean what
  they meant when it was defined."
  [{::keys [deftm-source-body deftm-raw-body deftm-source-ns deftm-params deftm-tags deftm-annotations deftm-lookups
            return-tag]
    :keys [ns name arglists]}]
  (let [source-ns (or (some-> deftm-source-ns find-ns)
                      (throw (ex-info "Retained source namespace is unavailable"
                                      {:reason :missing-deftm-source-namespace
                                       :var (ns-resolve ns name) :source-ns deftm-source-ns})))]
    (dispatch/check-lookups! source-ns deftm-lookups name)
    (vec (if deftm-source-body
           (jit-walk-with-tc (vec deftm-source-body) deftm-params deftm-tags deftm-annotations source-ns return-tag)
           (walk-plain-source deftm-raw-body deftm-params deftm-tags (:tag (meta (first arglists))) source-ns)))))

;; resolve-deftm-var is defined much later (it needs the parametric-monomorphize
;; machinery); ensure-walked-body! forward-references it to resolve-first.
(declare resolve-deftm-var)

(clojure.core/defn ^:no-doc ensure-walked-body!
  "Lazily check and walk a deftm var's source body. Returns walked body.
  Julia model: walking is deferred to first use. If the var already has
  a walked body, returns it immediately. Otherwise walks from source body
  and caches the result on the var metadata.
  Thread-safe via double-checked locking per var.

  Resolve-FIRST: the walked body lives on the backing (mangled) impl var, but
  the DISPATCH var is the ergonomic handle. Handed a dispatch var, resolve it to
  the impl var before reading the cache — otherwise this silently returned nil on
  a dispatch var, the debug-tooling footgun that misdiagnosed #78 (task #53). An
  already-resolved impl var (the hot path) skips the resolve entirely; a genuinely
  non-deftm var, or an ambiguous multi-overload dispatch var with no dtype, falls
  through to nil unchanged (preserving the 'not inlinable' contract of
  inline/op_descriptor/pe callers)."
  [v]
  (let [v (if (::deftm (meta v))
            v
            (or (try (resolve-deftm-var v nil)
                     (catch clojure.lang.ExceptionInfo e
                       (util/rethrow-compiler-invariant! e)
                       (when-not (= :ambiguous-deftm-overload (:reason (ex-data e)))
                         (throw e)))) v))]
    (let [{::keys [deftm-walked-body walk] :as m} (source-metadata v)
          ;; Another producer may have put its own body there.
          kept #(when (and %2 (identical? %1 (:result @%2))) @%2)
          made (kept deftm-walked-body walk)]
      (cond
        (and (seq deftm-walked-body) (nil? made)) deftm-walked-body
        (nil? (or (::deftm-source-body m) (::deftm-raw-body m))) nil
        :else
        (let [made (if (and made (world/current? made))
                     made
                     (with-definitions
                       (let [{::keys [deftm-walked-body walk] :as m} (meta v)
                             last (kept deftm-walked-body walk)
                             {:keys [result] :as made} (world/settle last #(walk-source m))]
                         (cond (identical? made last) nil
                               (identical? result (:result last)) (reset! walk made)
                               :else (alter-meta! v (fn [now]
                                                      (cond-> now
                                                        (and (identical? (::deftm-source-body m) (::deftm-source-body now))
                                                             (identical? (::deftm-raw-body m) (::deftm-raw-body now)))
                                                        (assoc ::deftm-walked-body result ::walk (atom made))))))
                         made)))]
          (world/include! (:basis made))
          (seq (:result made)))))))

;; ================================================================
;; Public API: defn — Clojure defn with walked body for compiler inlining
;; ================================================================

(clojure.core/defn- walk-plain-source
  "Walk the body of a Clojure function, whose parameters have the hints `tags`
  and whose result has the hint `ret`."
  [body params tags ret source-ns]
  (binding [*ns* source-ns]
    (frontend/walk-source (vec body) params nil
                          {:source-ns source-ns :tags tags :ret ('#{double long} ret)
                           :type-env (zipmap params (map #(array-map :tag %) tags))})))

(defmacro defn*
  "Like clojure.core/defn but stores walked body for compile-aot inlining.
  The body is walked at definition time and stored as ::deftm-walked-body.
  At runtime this is a regular Clojure function — no typed dispatch, no
  overhead. But the compiler can see through it and inline it into
  compiled call chains.

  Exported as `defn` — use (:refer-clojure :exclude [defn]) in ns form."
  [name & fdecl]
  (let [;; Parse optional docstring
        [docstring fdecl] (if (string? (first fdecl))
                            [(first fdecl) (rest fdecl)]
                            [nil fdecl])
        ;; Parse optional attr-map
        [attr-map fdecl] (if (map? (first fdecl))
                           [(first fdecl) (rest fdecl)]
                           [nil fdecl])
        ;; Multi-arity? If first element is a list, it's multi-arity
        multi-arity? (and (seq fdecl) (list? (first fdecl)))
        ;; For single arity: walk body for inlining
        ;; For multi-arity: skip walking (too complex to pick which arity)
        [params body tags clean-params walked]
        (if multi-arity?
          [nil nil nil nil nil]
          (let [params (first fdecl)
                body (rest fdecl)
                tags (mapv (fn [p]
                             (if (symbol? p)
                               (or (:tag (meta p)) 'Object)
                               'Object))
                           params)
                clean-params (mapv #(if (symbol? %) (with-meta % nil) %) params)
                ;; The body is closed to the core (let*/loop*/case*...) like every
                ;; other walked body, as the readers of ::deftm-walked-body expect.
                walked (try (world/settle nil #(vec (walk-plain-source body clean-params tags (:tag (meta params)) *ns*)))
                            (catch Exception e
                              ;; What the walker refuses has no body to inline.
                              (util/rethrow-compiler-invariant! e)))]
            [params body tags clean-params walked]))]
    ;; Build the defn form + metadata attachment
    (let [defn-form (cond
                      (and docstring attr-map) `(clojure.core/defn ~name ~docstring ~attr-map ~@fdecl)
                      docstring               `(clojure.core/defn ~name ~docstring ~@fdecl)
                      attr-map                `(clojure.core/defn ~name ~attr-map ~@fdecl)
                      :else                   `(clojure.core/defn ~name ~@fdecl))]
      (if walked
        (let [reg-key (str *ns* "/" (gensym (str name "__")))]
          ;; Store walked body in registry — avoids quoting large walked bodies
          ;; as literals, which hits Clojure's 64KB method limit when the body
          ;; has many .invk calls with metadata (same pattern as deftm).
          (swap! walked-body-registry assoc reg-key
                 {:walk walked
                  :lookups (dispatch/source-lookups *ns* body clean-params)
                  :source-body (vec body)})
          `(do ~defn-form
               (let [reg# (walked-body-for ~reg-key)]
                 (alter-meta! (var ~name) assoc
                              ::deftm true
                              ::deftm-walked-body (:result (:walk reg#))
                              ::walk (atom (:walk reg#))
                              ::deftm-raw-body (:source-body reg#)
                              ::deftm-root (.getRawRoot (var ~name))
                              ::deftm-lookups (:lookups reg#)
                              ::deftm-source-ns '~(symbol (str *ns*))
                              ::deftm-params '~(vec clean-params)
                              ::deftm-tags '~tags))
               (world/advance! (var ~name))
               (var ~name)))
        ;; Multi-arity or walk failed — store only params/tags
        (if clean-params
          `(do ~defn-form
               (alter-meta! (var ~name) assoc
                            ::deftm-source-ns '~(symbol (str *ns*))
                            ::deftm-params '~(vec clean-params)
                            ::deftm-tags '~tags)
               (world/advance! (var ~name))
               (var ~name))
          defn-form)))))

;; Export as `defn` — consumers use (:refer-clojure :exclude [defn])
(def ^{:macro true
       :doc "Like clojure.core/defn but stores walked body for compiler inlining.
  Use (:refer-clojure :exclude [defn]) to import this instead of clojure.core/defn."}
  defn #'defn*)

;; ================================================================
;; Public API: deftm macro
;; ================================================================

(defmacro deftm
  "Define a typed method with Julia-style multiple dispatch.

  Uses typedclojure-compatible :- inline annotations:

    (deftm foo [x :- Long] :- Long (* x x))
    (deftm foo [x :- String] (count x))

  Closed typed maps can use ordinary destructuring with an enclosing type:

    (deftm squared [{:keys [x]} :- (HMap {:x Double})] :- Double (* x x))

  The declared tree is flattened before typed dispatch. Annotations inside
  :keys are not supported; optional keys/defaults and whole-map aliases are
  outside this closed-tree contract.

  Annotations may equivalently be given as metadata (the Rich-Hickey /
  TypedClojure style). A param type goes on the param symbol; the return
  type goes on the arg vector, before it (mirroring Clojure's ^long [x]):

    (deftm foo ^{:- Long} [x :- Long] (* x x))           ; return via metadata
    (deftm foo [^{:- Long} x] :- Long (* x x))           ; param via metadata
    (deftm foo [^{:typed.clojure/type Long} x] ...)       ; TC's fully-qualified key

  Inline and metadata forms may be freely mixed; inline wins if both are
  present on the same position. The metadata annotation flows through the
  identical machinery, so (Array T), (Fn [..] R), (Param T) etc. all work.

  Type inference is automatic:
  - Record field types inferred via typedclojure (use :field keyword access)
  - Let bindings auto-hinted (no manual ^doubles needed)
  - Calls to other deftm functions devirtualized at compile time

  Also supports legacy ^Tag (:tag) metadata on parameters."
  {:arglists '([name [params...] :- RetType & body]
               [name docstring [params...] & body])}
  [fn-name & args]
  (let [;; Auto-qualify: if fn-name is unqualified but resolves to a generic function
        ;; var from another namespace (via :refer), use the qualified name so that
        ;; deftm extends the existing dispatch table instead of shadowing it.
        ;; This is the Julia semantics: `+(a::MyType, b::MyType) = ...` extends Base.+
        fn-name (if (and (not (qualified-symbol? fn-name))
                         (let [resolved (ns-resolve *ns* fn-name)]
                           (and resolved
                                (not= (the-ns (symbol (str (:ns (meta resolved)))))
                                      *ns*)
                                (:raster.core/generic-function (meta resolved)))))
                  (let [v (ns-resolve *ns* fn-name)]
                    (symbol (str (:ns (meta v))) (str (:name (meta v)))))
                  fn-name)
        ;; Parse optional docstring
        [docstring rest-args] (if (string? (first args))
                                [(first args) (rest args)]
                                [nil args])
        ;; Detect parametric: (deftm name (All [T] [params...] :- Ret body))
        ;; The All form wraps the entire signature + body
        parametric? (and (seq? (first rest-args)) (= 'All (ffirst rest-args)))
        ;; Detect tree-typed annotations in the param vector — these signal
        ;; that this deftm uses the tree pipeline (compile-time flattening +
        ;; structured-arg wrapper). Recognized forms:
        ;;   (HMap ...)       — bare HMap annotation
        ;;   (HVec [...])     — bare HVec annotation
        ;;   (Params <inner>) — back-compat alias; <inner> must be HMap/HVec
        ;; Use the same CPU frontend as raster.params/defmodel. The
        ;; owner is loaded lazily at expansion time; callers need only raster.core.
        tree-head? #{'Params 'HMap 'HVec}
        params-arg? (and (not parametric?)
                         (vector? (first rest-args))
                         (let [{:keys [params annotations]}
                               (types/parse-typed-params (first rest-args))]
                           (or (some map? params)
                               (some (fn [annotation]
                                       (and (sequential? annotation)
                                            (tree-head? (first annotation))))
                                     annotations))))]
    (cond
      params-arg?
      ((requiring-resolve 'raster.compiler.core.model/expand-model)
       (cond-> fn-name docstring (vary-meta assoc :doc docstring)) rest-args)
      parametric?
      ;; === Parametric deftm: register template + generate concrete double ===
      (do
        ;; Guard: body forms outside (All [T] ...) are silently dropped.
        ;; This catches the common mistake: (deftm f (All [T] [x :- T] :- T) body)
        ;; where body is OUTSIDE the All form. It should be:
        ;; (deftm f (All [T] [x :- T] :- T body))
        (when (> (count rest-args) 1)
          (throw (ex-info (str "deftm " fn-name ": body forms found outside (All [T] ...) form. "
                               "The body must be INSIDE the (All [T] [params...] :- Ret body) form, "
                               "not after it.")
                          {:fn-name fn-name :extra-forms (rest rest-args)})))
        (let [[_All type-vars & all-rest] (first rest-args)
              param-vec (first all-rest)
              after-params (rest all-rest)
              [ret-type body] (if (= :- (first after-params))
                                [(second after-params) (nnext after-params)]
                                [(types/meta-type-annotation param-vec) after-params])
              {:keys [params annotations]} (types/parse-typed-params param-vec)
            ;; Build annotation forms preserving type variables
              ann-forms (mapv (fn [ann] (or ann 'Object)) annotations)
              qname (if (qualified-symbol? fn-name) fn-name
                        (symbol (str *ns*) (str fn-name)))
            ;; Substitute T for the default concrete specialization.
            ;; Inside (Array T) → (Array double) (lowercase, for JVM array types).
            ;; Bare T → Double (boxed) in annotations, double (primitive cast) in body.
            ;; The annotation system handles Double→double lowering for ≤4 params.
              substitute-ann (fn subst [form]
                               (cond
                                 (and (symbol? form) (contains? (set type-vars) form))
                                 'Double  ;; bare T → Double (boxed, for annotations)
                                 (and (sequential? form) (contains? '#{Array Tensor} (first form))
                                      (contains? (set type-vars) (second form)))
                                 (list* (first form) 'double (nnext form))  ;; (Array T) → (Array double)
                                 (vector? form) (mapv subst form)
                                 (sequential? form) (apply list (map subst form))
                                 :else form))
              substitute-body (fn subst [form]
                                (cond
                                  (and (symbol? form) (contains? (set type-vars) form))
                                  'double  ;; bare T → double (primitive cast fn in body)
                                  (and (sequential? form) (contains? '#{Array Tensor} (first form))
                                       (contains? (set type-vars) (second form)))
                                  (list* (first form) 'double (nnext form))
                                  (vector? form) (mapv subst form)
                                  (sequential? form) (apply list (map subst form))
                                  :else form))
              concrete-params (mapv substitute-ann param-vec)
              concrete-ret (when ret-type (substitute-ann ret-type))
              concrete-body (map substitute-body body)]
          `(do
             (dispatch/ensure-generic! *ns* '~(symbol (name fn-name)))
             (dispatch/register-parametric!
              '~qname
              '~(vec type-vars)
              '~ann-forms
              '~(or ret-type 'Object)
              '~(vec params)
              '~(if (= 1 (count body)) (first body) (cons 'do body))
              *ns*)
           ;; Generate concrete double specialization so the dispatch table
           ;; has a concrete overload for AD inline expansion and compilation
             (deftm ~fn-name ~concrete-params
               ~@(when concrete-ret [:- concrete-ret])
               ~@concrete-body))))
      :else
      ;; === Normal deftm ===
      (let [param-vec (first rest-args)
            _ (assert (vector? param-vec)
                      (str "deftm requires a parameter vector, got: " (pr-str (first rest-args))))
            {:keys [params annotations tags ret-tag body interface]}
            (parse-method param-vec (rest rest-args) (str "deftm " fn-name))
            {:keys [iface-name]} interface
            simple-name (if (qualified-symbol? fn-name) (symbol (name fn-name)) fn-name)
            mangled (types/mangle simple-name tags)
            impl (symbol (str mangled "-impl"))
            qualified-impl (symbol (str (ns-name *ns*)) (str impl))
            ;; A macro expansion may be evaluated after another expansion of the
            ;; same name. Both emitted code and producer evidence must retain
            ;; THIS declaration's bodies, not a name-keyed replacement.
            body-registry-key (str (ns-name *ns*) "/" (gensym (str mangled "__")))
            fn-params? (some #(when % (types/annotation->fn-info %)) annotations)]
        ;; The body goes into the registry when the macro expands. Quoted into
        ;; the expansion, a large one would hit Clojure's 64KB method limit.
        (swap! walked-body-registry assoc body-registry-key
               {:lookups (dispatch/source-lookups *ns* body params)
                :source-body (vec body)})
        `(do
           (dispatch/check-method-name! *ns* '~mangled '~tags
                                        '~(symbol (or (namespace fn-name) (str *ns*)) (name fn-name)))
           ;; A plain call of the mangled name compiles the method on the first
           ;; one and goes to its implementation.
           (clojure.core/defn ~mangled ~@(when docstring [docstring])
             [& args#]
             (apply (ready-implementation (resolve '~qualified-impl)) args#))
           (let [reg# (walked-body-for ~body-registry-key)]
             (alter-meta! (var ~mangled) assoc
                          ::deftm true
                          ::generic '~(symbol (or (namespace fn-name) (str *ns*)) (name fn-name))
                          ::deftm-params '~params
                          ::deftm-tags '~tags
                          ::deftm-annotations '~(vec annotations)
                          ::deftm-source-ns '~(symbol (str *ns*))
                          ::deftm-source-body (:source-body reg#)
                          ::deftm-lookups (:lookups reg#)
                          :raster.compiler/host-only
                          ~(boolean (:raster.compiler/host-only (meta fn-name)))))
           ~(when ret-tag
              `(do (types/register-class-tag! *ns* '~ret-tag)
                   (alter-meta! (var ~mangled) assoc ::return-tag '~ret-tag)))
           ;; Freeze source correspondence at definition, before any later
           ;; checker or JIT can observe a rebound root under the same name.
           (let [source# (var ~mangled)
                 lineage# (me/capture-source-entry
                           source# {:params '~params :tags '~tags
                                    :annotations '~annotations
                                    :return-tag '~(or ret-tag 'Object)
                                    :source-body (:source-body (walked-body-for ~body-registry-key))
                                    :source-ns *ns* :typed-interface '~iface-name})]
             (alter-meta! source# assoc ::typed-source-entry lineage#))
           ~(when fn-params?
              `(alter-meta! (var ~mangled) assoc ::has-fn-params true))
           (import ~iface-name)
           ;; A `def` of a Var that exists drops its plan before the new one is there.
           (when-not (some-> (resolve '~qualified-impl) bound?) (def ~(vary-meta impl assoc :tag iface-name)))
           (lazy-implementation! (var ~impl) '~(symbol (or (namespace fn-name) (str *ns*)) (name fn-name))
                                 {:mangled-sym '~mangled
                                  :params '~params
                                  :tags '~tags
                                  :annotations '~annotations
                                  :return-tag '~(or ret-tag 'Object)
                                  :source-body (:source-body (walked-body-for ~body-registry-key))
                                  :lookups (:lookups (walked-body-for ~body-registry-key))
                                  :source-ns-name '~(ns-name *ns*)
                                  :typed-iface-name '~iface-name})
           (register-lazy-method! ~mangled '~fn-name '~tags *ns* (var ~impl) '~iface-name
                                      ~(let [ready `(ready-implementation (var ~impl))]
                                         (if (<= (count params) 20)
                                           (let [args (vec (repeatedly (count params) gensym))]
                                             `(fn ~args (~ready ~@args)))
                                           `(fn [& args#] (apply ~ready args#))))
                                      ~(meta fn-name)))))))

;; ================================================================
;; Public API: ftm macro (typed anonymous function)
;; ================================================================

(defn- typed-argument
  "How the plain call of an `ftm` gives the argument `arg` to a parameter with
  dispatch tag `tag`: the `:test` that the parameter takes it, or nil, the
  `:value` it takes, and the `:refused` test where `nil` is no value of it. A
  floating parameter takes every primitive number."
  [tag arg]
  (let [c (types/tag->check-class tag false)]
    {:test (cond ('#{double float} tag) `(or (float? ~arg) (int? ~arg))
                 ('#{long int short byte} tag) `(int? ~arg)
                 (types/primitive-info tag) `(instance? ~c ~arg)
                 (not= Object c) `(or (nil? ~arg) (instance? ~c ~arg)))
     :value (if (types/primitive-info tag) (list (symbol "clojure.core" (name tag)) arg) arg)
     :refused (when (types/primitive-info tag) `(nil? ~arg))}))

(defmacro ftm
  "Typed anonymous function via reify on a shared interface.
  Supports 5+ primitive args without boxing. Backward-compatible as IFn.

  Usage:
    (def f (ftm [du :- (Array double), u :- (Array double), t :- Double]
             (aset du 0 (* 10.0 (aget u 0)))))

    ;; Call via typed interface (primitive fast-path):
    (.invk f du u t)

    ;; Call via IFn, the same body for the arguments it is typed for:
    (f du u t)

  Other arguments of a plain call, such as dual numbers, go to the source of
  the body, which dispatches on them. A primitive parameter refuses nil.

  Supports optional return type:
    (ftm [x :- Double, y :- Double] :- Double (+ x y))"
  [param-vec & body-args]
  (let [;; Extract walker-injected source body if present.
        ;; The walker inserts :raster.walker/source-body [body] after the :- RetType.
        ;; body-args is: (:- RetType :raster.walker/source-body [body] walked-body...)
        ;; or: (:raster.walker/source-body [body] walked-body...) when no return type.
        ;; or just: (body...) when not from walker.
        [walker-source-body body-args]
        (let [;; Parse past optional :- RetType
              [after-ret rest-args] (if (= :- (first body-args))
                                      [nil (nnext body-args)]  ;; skip :- and RetType
                                      [nil body-args])]
          (if (= :raster.walker/source-body (first rest-args))
            [(second rest-args)
             ;; Reconstruct body-args: put back :- RetType + remaining body
             (if (= :- (first body-args))
               (list* :- (second body-args) (nnext rest-args))
               (nnext rest-args))]
            [nil body-args]))
        {:keys [params tags] {:keys [iface-name param-tags]} :interface :as method}
        (parse-method param-vec body-args "ftm")
        {:keys [walked source]} (walk-ftm method (keys &env) walker-source-body)
        invoke-params (mapv (fn [p] (gensym (str p "__"))) params)
        invoke-let-bindings (vec (interleave params invoke-params))
        arguments (map typed-argument tags invoke-params)
        this-sym (gensym "this__")]
    `(do
       (import ~iface-name)
       (vary-meta
        (reify
          ~iface-name  ;; extends raster.compiler.core.types.TypedFn (marker for function algebra dispatch)
          (~'invk [~this-sym ~@(types/interface-params params param-tags)] ~@(frontend/clojure-body walked))
          clojure.lang.IFn
          (~'invoke [~this-sym ~@invoke-params]
            (if (and ~@(keep :test arguments))
              (.invk ~(with-meta this-sym {:tag iface-name}) ~@(map :value arguments))
              (do (when (or ~@(keep :refused arguments)) (errors/throw-no-method '~'ftm ~invoke-params nil nil))
                  (let ~invoke-let-bindings ~@source)))))
        merge {::deftm true
               ::deftm-walked-body '~walked
               ;; The source for AD, whose calls dispatch on dual numbers.
               ::deftm-source-body '~(vec source)
               ::deftm-params '~(vec params)
               ::deftm-tags '~tags}))))

;; ================================================================
;; Public API: defvalue macro
;; ================================================================

(defmacro defabstract
  "Define an abstract type (Java interface) for dispatch hierarchy.

  Like Julia's `abstract type Foo <: Bar end`, creates a type that
  can be used in deftm dispatch but cannot be instantiated directly.

  Usage:
    (defabstract Algorithm)
    (defabstract AdaptiveAlgorithm :extends Algorithm)
    (defabstract ImplicitAlgorithm :extends [Algorithm Stiff])
    (defabstract Group :extends Monoid)"
  [name & body]
  (let [[doc opts] (if (string? (first body))
                     [(first body) (next body)]
                     [nil body])
        {:keys [extends]} (if (seq opts) (apply hash-map opts) {})
        ns-str (str/replace (str (ns-name *ns*)) "-" "_")
        full-name (symbol (str ns-str "." name))
        extend-spec (cond
                      (nil? extends) []
                      (symbol? extends) [extends]
                      (vector? extends) extends
                      :else (throw (ex-info "defabstract :extends must be a symbol or vector of symbols"
                                            {:extends extends})))
        resolve-parent (fn [s]
                         (if-let [cls (types/resolve-type-ref->class s)]
                           cls
                           (throw (ex-info (str "Cannot resolve abstract type: " s)
                                           {:name s}))))]
    `(let []
       (gen-interface :name ~full-name :extends ~(conj (mapv resolve-parent extend-spec) raster.compiler.core.types.AbstractDispatch))
       (import ~full-name)
       ~@(when doc
           [`(types/register-abstract-doc! ~(str full-name) ~doc)]))))

;; Registry of parametric defvalue templates. {name -> {:type-vars [...] :fields [...] :opts [...] :source-ns ns}}
(defonce parametric-value-registry (atom {}))

;; Cache of parametric value type classes. Keyed by fully-qualified class name string.
;; Ensures a single Class object is used across make-dual and parametric-specialize!,
;; avoiding classloader mismatches from separate eval calls.
(defonce parametric-class-cache (atom {}))

(clojure.core/defn get-or-create-parametric-class!
  "Get or create a parametric value type class. Returns the Class.
   `fqn` is the fully-qualified class name (e.g. \"raster.ad.forward.Dual__Sym\").
   `create-fn` is called with no args to create the class (via eval) if it doesn't exist.
   The class is cached to ensure all code uses the same Class object."
  [fqn create-fn]
  (or (get @parametric-class-cache fqn)
      (do (create-fn)
          ;; Resolve via a Clojure DynamicClassLoader, NOT the thread-context
          ;; loader: the class was just eval'd into the DynamicClassLoader's
          ;; static in-memory cache, which the context loader (AppClassLoader
          ;; under plain `clojure -e` / test runners) cannot see. RT/makeClassLoader
          ;; consults that cache first, so this works in both REPL and runner
          ;; contexts.
          (let [cl (clojure.lang.RT/makeClassLoader)
                cls (Class/forName fqn true cl)]
            (swap! parametric-class-cache assoc fqn cls)
            cls))))

;; Marker interface for parameter container value-classes (the composable unit
;; for nested model params). Only fields whose type :implements Parameters get
;; typed-value-class field treatment in defvalue — so GA/Dual/etc. value classes
;; (GradedAlgebra, …) are unaffected.
(defabstract Parameters)

(defn- implements-parameters?
  [^Class cls]
  (try (.isAssignableFrom (Class/forName "raster.core.Parameters") cls)
       (catch Throwable _ false)))

(defn- value-class-field-tag
  "If a defvalue field annotation names a (loaded) value-class that implements
  Parameters — bare `Name` or `(Array Name)` — return a JVM descriptor string so
  the generated value class has a TYPED field (a nested Parameters value-class or
  an array of them) instead of Object. Other types (boxed primitives, GA/Dual
  value classes, unknown tags) return nil (caller falls back to annotation->tag)."
  [ann]
  (let [boxed '#{Double Float Long Integer Short Byte Character Boolean
                 java.lang.Double java.lang.Float java.lang.Long java.lang.Integer
                 java.lang.Short java.lang.Byte java.lang.Character java.lang.Boolean}
        vc   (fn [sym]
               (when (and (symbol? sym) (not (boxed sym)))
                 (let [r (try (resolve sym) (catch Exception _ nil))]
                   (when (and (class? r) (not (.isPrimitive ^Class r))
                              (implements-parameters? r)) r))))
        ;; JVM field descriptor string (embeddable in the macro's output; the
        ;; generator's tag->desc resolves a descriptor string to a ClassDesc).
        desc (fn [^Class c] (str "L" (.replace (.getName c) "." "/") ";"))]
    (cond
      (and (sequential? ann) (= 'Array (first ann)) (vc (second ann)))
      (str "[" (desc (vc (second ann))))
      (vc ann)
      (desc (vc ann))
      :else nil)))

(defmacro defvalue
  "Define a structured value with :- Type annotations. Generates a JVM
  value class when available and uses deftype otherwise. Both support
  positional construction, field access, keyword lookup and dispatch.
  Storage layout and allocation depend on the VM and the use site.

  Supports :implements to participate in abstract type hierarchies:
    (defvalue Vec3 [x :- Double, y :- Double, z :- Double] :implements AbstractVector)

  Supports parametric types:
    (defvalue SparseVector (All [T]) [indices :- (Array int), values :- (Array T), length :- Long])
    ;; Registers template; base name is the double specialization."
  [name fields-or-all & opts]
  ;; Detect parametric: (defvalue Name (All [T]) [fields...] opts...)
  (if (and (seq? fields-or-all) (= 'All (first fields-or-all)))
    (let [type-vars (second fields-or-all)
          fields (first opts)
          rest-opts (rest opts)
          ;; Substitute T -> double for the default concrete specialization
          bindings (zipmap type-vars (repeat 'double))
          substitute (fn subst [form]
                       (cond
                         (and (symbol? form) (contains? bindings form))
                         (get bindings form)
                         (vector? form) (mapv subst form)
                         (sequential? form) (apply list (map subst form))
                         :else form))
          concrete-fields (mapv substitute fields)]
      `(do
         ;; Register the parametric template for JIT specialization of non-double types
         (swap! parametric-value-registry assoc '~name
                {:type-vars '~type-vars
                 :fields '~fields
                 :opts '~(vec rest-opts)
                 :source-ns *ns*})
         ;; Register type vars in dispatch for parametric unification
         ;; (enables Dual__Sym matching Dual annotation → T=Sym)
         (dispatch/register-parametric-value-type! '~name '~type-vars)
         ;; Generate the default double specialization under the base name
         (defvalue ~name ~concrete-fields ~@rest-opts)))
    ;; Concrete defvalue with :- Type annotations
    (let [fields fields-or-all
          {:keys [params annotations]} (types/parse-typed-params fields)
          ;; Build field-types map: {name-string -> dispatch-tag}
          field-types (into {}
                            (for [[p ann] (map vector params annotations)
                                  :when ann
                                  :let [tag (types/annotation->tag ann p)]
                                  :when (not= tag 'Object)]
                              [(clojure.core/name p) tag]))
          ;; Build field specs for Valhalla value class generation. Value-class
          ;; fields (nested Parameters) resolve to a ClassDesc tag so the field
          ;; is typed (not Object).
          field-specs (mapv (fn [p ann]
                              {:name (clojure.core/name p)
                               :tag (or (value-class-field-tag ann)
                                        (if ann (types/annotation->tag ann p) 'Object))})
                            params annotations)
          ;; A value class with any value-class-typed field is not SoA-eligible
          ;; (SoA needs primitive-array fields only).
          has-value-class-field? (boolean (some value-class-field-tag annotations))
          ;; Build hinted params for deftype fallback (Double→^double, etc.)
          hinted (types/build-record-hinted-params params annotations)
          ;; Parse :implements from opts
          [kv-opts rest-specs] (loop [items (seq opts) kvs {} specs []]
                                 (if (and items (keyword? (first items)))
                                   (recur (nnext items)
                                          (assoc kvs (first items) (second items))
                                          specs)
                                   [(apply hash-map (mapcat identity kvs))
                                    (vec items)]))
          implements (get kv-opts :implements)
          impls (cond
                  (nil? implements) []
                  (symbol? implements) [implements]
                  (vector? implements) implements
                  :else (throw (ex-info "defvalue :implements must be a symbol or vector of symbols"
                                        {:implements implements})))
          ;; SoA companion generation
          soa-eligible (and (not has-value-class-field?)
                            (inf/soa-eligible? field-types))
          flat-field-info (when soa-eligible
                            (vec (mapcat (fn [[p ann]]
                                           (when ann
                                             (let [tag (types/annotation->tag ann p)]
                                               (inf/flatten-one-field (clojure.core/name p) tag [(clojure.core/name p)]))))
                                         (map vector params annotations))))
          orig-field-pairs (vec (for [[p ann] (map vector params annotations)
                                      :when ann
                                      :let [tag (types/annotation->tag ann p)]]
                                  [(clojure.core/name p) tag]))
          soa-name (symbol (str name "SoA"))
          kebab-name (let [raw (str/lower-case
                                (str/replace (clojure.core/name name) #"([A-Z])" "-$1"))]
                       (if (str/starts-with? raw "-") (subs raw 1) raw))
          make-fn-sym   (symbol (str "make-" kebab-name "-soa"))
          aget-fn-sym   (symbol (str "aget-" kebab-name))
          aset-fn-sym   (symbol (str "aset-" kebab-name "!"))
          soa-fields (when soa-eligible
                       (vec (mapcat (fn [{:keys [name array-tag]}]
                                      [(symbol name) :- (list 'Array (get {'doubles 'double 'floats 'float
                                                                           'longs 'long 'ints 'int} array-tag array-tag))])
                                    flat-field-info)))
          soa-make-body (when soa-eligible
                          (let [array-ctor {'doubles 'double-array
                                            'floats  'float-array
                                            'longs   'long-array
                                            'ints    'int-array}]
                            `(~(symbol (str "->" soa-name))
                              ~@(map (fn [{:keys [array-tag]}]
                                       `(~(get array-ctor array-tag) ~'n))
                                     flat-field-info))))
          soa-aget-body (when soa-eligible
                          `(~(symbol (str "->" name))
                            ~@(map (fn [[fname ftag]]
                                     (inf/build-aget-expr ftag fname 'soa 'i))
                                   orig-field-pairs)))
          soa-aset-stmts (when soa-eligible
                           (map (fn [{:keys [name get-path]}]
                                  (let [arr-field (symbol (str "." name))
                                        val-accessor (reduce (fn [form fname]
                                                               `(~(symbol (str "." fname)) ~form))
                                                             'v
                                                             get-path)]
                                    `(aset (~arr-field ~'soa) ~'i ~val-accessor)))
                                flat-field-info))]
      (if valhalla/valhalla-available?
        ;; Generate real Valhalla value class bytecode
        (let [ns-str (str/replace (str (ns-name *ns*)) "-" "_")
              class-name (str ns-str "." name)
              iface-descs (mapv (fn [s]
                                  (let [cls (resolve s)]
                                    (when-not cls
                                      (throw (ex-info (str "Cannot resolve interface: " s) {:name s})))
                                    (let [cn (.getName ^Class cls)
                                          di (.lastIndexOf cn (int \.))
                                          pkg (subs cn 0 di)
                                          sn (subs cn (inc di))]
                                      [pkg sn])))
                                impls)]
          (let [factory-sym (symbol (str "->" name))
                factory-params (vec params)
                ;; Build TC annotation for the constructor
                tc-param-types (mapv (fn [ann]
                                       (if ann
                                         (let [tag (types/annotation->tag ann nil)]
                                           (get dispatch/primitive-tc-ann tag
                                                (or (when-let [^Class cls (get @types/tag-class-registry tag)]
                                                      (symbol (.getName cls)))
                                                    'clojure.core.typed/Any)))
                                         'clojure.core.typed/Any))
                                     annotations)
                tc-ann-form (vec (concat tc-param-types [:-> 'clojure.core.typed/Any]))]
            `(do
               (valhalla/load-value-class! ~class-name '~field-specs
                                           :interfaces ~(if (seq iface-descs)
                                                          `(mapv (fn [[p# n#]] (java.lang.constant.ClassDesc/of p# n#)) '~iface-descs)
                                                          []))
               (import '~(symbol class-name))
               ~(if (<= (count factory-params) 20)
                  `(defn ~factory-sym ~factory-params
                     (new ~name ~@factory-params))
                  ;; Clojure caps fns at 20 positional params; for wide value
                  ;; classes (e.g. a containerized model with >20 leaf fields)
                  ;; take varargs and nth-destructure. The JVM `new` (constructor
                  ;; invoke) itself permits up to 255 args, so the value class is
                  ;; still built positionally. Callers use (apply factory …).
                  (let [args-sym (gensym "args__")]
                    `(defn ~factory-sym [~'& ~args-sym]
                       (let [~@(mapcat (fn [p i] [p (list 'nth args-sym i)])
                                       factory-params (range))]
                         (new ~name ~@factory-params)))))
               (alter-meta! (var ~factory-sym) assoc
                            :raster.core/return-tag '~name
                            :raster.core/value-constructor
                            {:class ~name :fields '~(mapv clojure.core/name params)
                             :implementation (.getRawRoot (var ~factory-sym))})
               (try (dispatch/register-tc-ann!
                     '~(ns-name *ns*)
                     '~(symbol (str (ns-name *ns*)) (str factory-sym))
                     '~tc-ann-form)
                    (catch Exception _#))
               ~(when (seq field-types)
                  `(inf/register-field-types! '~name '~field-types
                                              '~(mapv first orig-field-pairs)))
               ~@(when soa-eligible
                   [`(defvalue ~soa-name ~soa-fields)
                    `(inf/register-soa! '~name '~soa-name '~(mapv #(dissoc % :get-path) flat-field-info))
                    `(defn ~make-fn-sym [~'n]
                       ~soa-make-body)
                    `(defn ~aget-fn-sym [~'soa ~'i]
                       ~soa-aget-body)
                    `(defn ~aset-fn-sym [~'soa ~'i ~'v]
                       (do ~@soa-aset-stmts))]))))
        ;; Stock JVM fallback
        (let [rest-specs (vec (remove #{:implements implements} rest-specs))
              factory-sym (symbol (str "->" name))
              tc-param-types (mapv (fn [ann]
                                     (if ann
                                       (let [tag (types/annotation->tag ann nil)]
                                         (get dispatch/primitive-tc-ann tag
                                              (or (when-let [^Class cls (get @types/tag-class-registry tag)]
                                                    (symbol (.getName cls)))
                                                  'clojure.core.typed/Any)))
                                       'clojure.core.typed/Any))
                                   annotations)
              tc-ann-form (vec (concat tc-param-types [:-> 'clojure.core.typed/Any]))]
          `(do
             ;; deftype (not defrecord) — a value type is a struct, not a Map.
             ;; This matches the Valhalla value-class path and avoids field/method
             ;; collisions (a field `size`/`count` would otherwise resolve to the
             ;; defrecord's java.util.Map .size()/.count). We regenerate the bits
             ;; the glue actually uses: ILookup (:field access), value
             ;; equals/hashCode (deftype defaults to identity), and print-method.
             (deftype ~name ~(vec hinted)
               ~@impls ~@rest-specs
               clojure.lang.ILookup
               (~'valAt [~'_ ~'k] (case ~'k ~@(mapcat (fn [p] [(keyword (clojure.core/name p)) p]) params) nil))
               (~'valAt [~'_ ~'k ~'nf] (case ~'k ~@(mapcat (fn [p] [(keyword (clojure.core/name p)) p]) params) ~'nf))
               Object
               (~'equals [~'_ ~'other]
                 (and (instance? ~name ~'other)
                      ~@(map (fn [p] `(clojure.core/= ~p (. ~'other ~(symbol (str "-" (clojure.core/name p)))))) params)))
               (~'hashCode [~'_] (clojure.core/hash [~@params])))
             (alter-meta! (var ~factory-sym) assoc
                          :raster.core/return-tag '~name
                          :raster.core/value-constructor
                          {:class ~name :fields '~(mapv clojure.core/name params)
                           :implementation (.getRawRoot (var ~factory-sym))})
             (defmethod print-method ~name [~'v ~'w]
               (.write ^java.io.Writer ~'w
                       (str "#" '~name
                            (array-map ~@(mapcat (fn [p] [(keyword (clojure.core/name p))
                                                          `(. ~'v ~(symbol (str "-" (clojure.core/name p))))]) params)))))
             (try (dispatch/register-tc-ann!
                   '~(ns-name *ns*)
                   '~(symbol (str (ns-name *ns*)) (str factory-sym))
                   '~tc-ann-form)
                  (catch Exception _#))
             ~(when (seq field-types)
                `(inf/register-field-types! '~name '~field-types
                                            '~(mapv first orig-field-pairs)))
             ~@(when soa-eligible
                 [`(defvalue ~soa-name ~soa-fields)
                  `(inf/register-soa! '~name '~soa-name '~(mapv #(dissoc % :get-path) flat-field-info))
                  `(defn ~make-fn-sym [~'n]
                     ~soa-make-body)
                  `(defn ~aget-fn-sym [~'soa ~'i]
                     ~soa-aget-body)
                  `(defn ~aset-fn-sym [~'soa ~'i ~'v]
                     (do ~@soa-aset-stmts))])))))))

(defmacro defval
  "Define a singleton value type (no fields).
  Like Julia's Val{x} pattern — zero-size type for dispatch.

  Usage:
    (defval InPlace)
    (defval OutOfPlace)
    (deftm make-cache [alg :- Euler, mode :- InPlace] ...)"
  [name & opts]
  `(defvalue ~name [] ~@opts))

;; ================================================================
;; Public API: Introspection
;; ================================================================

(clojure.core/defn methods-of
  "Returns the dispatch table for a generic function."
  [fn-name-or-var]
  (let [k (cond
            (var? fn-name-or-var)
            (let [m (meta fn-name-or-var)]
              (symbol (str (:ns m)) (str (:name m))))

            (qualified-symbol? fn-name-or-var)
            fn-name-or-var

            :else
            (throw (ex-info "methods-of requires a qualified symbol or var"
                            {:arg fn-name-or-var})))]
    (when-let [table-atom (get @dispatch/dispatch-tables k)]
      @table-atom)))

(clojure.core/defn ambiguities
  "Returns a seq of ambiguous method pairs for a generic function.
  Each pair is [{:tags [...] :specificity n} {:tags [...] :specificity n}].
  Empty seq means no ambiguities."
  [fn-name-or-var]
  (let [table (methods-of fn-name-or-var)]
    (when table
      (for [[_arity methods] table
            [i a] (map-indexed vector methods)
            b (subvec (vec methods) (inc i))
            :when (dispatch/methods-ambiguous? a b)]
        [(select-keys a [:tags :specificity])
         (select-keys b [:tags :specificity])]))))

(clojure.core/defn print-methods
  "Print all methods of a generic function in a readable format."
  [fn-name-or-var]
  (let [table (methods-of fn-name-or-var)
        fn-name (if (var? fn-name-or-var)
                  (let [m (meta fn-name-or-var)] (str (:ns m) "/" (:name m)))
                  (str fn-name-or-var))]
    (if (empty? table)
      (println "No methods defined for" fn-name)
      (doseq [[arity methods] (sort-by key table)]
        (doseq [m methods]
          (println (str "  " fn-name "("
                        (str/join ", " (map clojure.core/name (:tags m)))
                        ")  [specificity=" (:specificity m) "]")))))))

;; ================================================================
;; Public API: Method disambiguation
;; ================================================================

(clojure.core/defn invoke
  "Call a specific method by explicit type tags, bypassing dispatch.
  Useful when two methods are ambiguous and you want to select one explicitly.

  Usage:
    (invoke #'describe [FixedStepAlgorithm] (->RK4))
    (invoke #'+ [Long Long] 1 2)"
  [fn-var tags & args]
  (let [m (meta fn-var)
        table-atom (::dispatch-table m)
        _ (when-not table-atom
            (throw (ex-info "invoke requires a generic function var"
                            {:var fn-var})))
        arity (count tags)
        methods (get @table-atom arity)
        entry (some #(when (= (mapv symbol (map clojure.core/name (:tags %)))
                              (mapv symbol (map clojure.core/name tags)))
                       %)
                    methods)]
    (if entry
      (apply (:target-fn entry) args)
      (throw (ex-info (str "No method with tags " tags " for " (:name m))
                      {:name (:name m) :tags tags
                       :available (mapv :tags methods)})))))

(clojure.core/defn prefer-method!
  "Declare that method with `preferred-tags` should be preferred over
  `other-tags` when both match. Resolves ambiguity without defining
  a new method.

  Usage:
    (prefer-method! #'describe [FixedStepAlgorithm] [AdaptiveAlgorithm])"
  [fn-var preferred-tags other-tags]
  (let [table-atom (::dispatch-table (meta fn-var))
        _ (when-not table-atom
            (throw (ex-info "prefer-method! requires a generic function var"
                            {:var fn-var})))
        arity (count preferred-tags)]
    (dispatch/change-methods! fn-var
           (fn [table]
             (let [methods (get table arity)
                   position (fn [tags] (first (keep-indexed (fn [i m] (when (= tags (:tags m)) i)) methods)))
                   preferred (position preferred-tags)
                   other (position other-tags)]
               (if (and preferred other (> preferred other))
                 ;; Move preferred before other by bumping its specificity
                 (assoc table arity
                        (dispatch/arrange-methods
                         (update-in methods [preferred :specificity] max
                                    (inc (:specificity (nth methods other))))))
                 table))))))

(clojure.core/defn remove-method!
  "Remove a method with the given tags from a generic function.

  Usage:
    (remove-method! #'describe [Euler])"
  [fn-var tags]
  (let [table-atom (::dispatch-table (meta fn-var))
        _ (when-not table-atom
            (throw (ex-info "remove-method! requires a generic function var"
                            {:var fn-var})))
        arity (count tags)]
    (dispatch/change-methods! fn-var
           (fn [table]
             (let [methods (into [] (remove #(= (:tags %) tags)) (get table arity))]
               ;; An arity without methods is the same as one never defined.
               (if (seq methods)
                 (assoc table arity (dispatch/arrange-methods methods))
                 (dissoc table arity)))))))

(clojure.core/defn unregister!
  "Remove every overload, parametric template and variadic declaration
   of a deftm generic function.
   Keeps its Var available for redefinition, including a changed signature:

     (unregister! #'model-lp)
     (deftm model-lp [theta :- (Array double)] :- Double ...)

   Ordinary deftm redefinition already replaces an identical signature;
   use this only when replacing the whole generic, not extending it.
   Sequential REPL operation: does not revoke captured compiled functions,
   unload generated JVM classes, or synchronize with concurrent compilation."
  [fn-var]
  (dispatch/unregister! fn-var))

(clojure.core/defn ^:no-doc specialize-fn!
  "Specialize a deftm function for a given element type.
  Delegates to raster.compiler.core.specialize."
  [fn-var opts]
  (specialize/specialize-fn! fn-var opts))

(defmacro specialize
  "Specialize a deftm function for a specific element type.
  Generates a devirtualized version where all raster.numeric dispatch
  calls are resolved to concrete mangled implementations.

  Usage:
    (specialize generic-rk4-step {:element-type Complex
                                   :fn-bindings {f lotka-volterra}})"
  [fn-name opts]
  (let [element-type (:element-type opts)
        fn-bindings (:fn-bindings opts)
        param-hints (:param-hints opts)
        ;; Convert fn-bindings values from symbols to quoted symbols
        fn-bindings-form (when fn-bindings
                           (into {} (map (fn [[k v]] [`'~k `'~v]) fn-bindings)))
        param-hints-form (when param-hints
                           (into {} (map (fn [[k v]] [`'~k `'~v]) param-hints)))]
    `(specialize-fn! (var ~fn-name)
                     {:element-type '~element-type
                      :fn-bindings ~fn-bindings-form
                      :param-hints ~param-hints-form
                      :ns-obj *ns*})))

;; ================================================================
;; Typed macro stubs for clj-kondo
;; ================================================================
;; These are never called at runtime — the walker expands them before
;; Clojure's macro-expander ever sees them.  They exist so that
;; clj-kondo can resolve the symbols when they appear in deftm bodies.

(defmacro broadcast
  "Functional element-wise map over arrays — valid only inside deftm bodies.
  Returns a new array. Output allocation is handled by the compiler.

  (broadcast [x y] (+ x y))        ;; element-wise add, returns new array
  (broadcast [x] (* 2.0 x))        ;; scalar-array multiply

  Expanded by the typed walker into par/map! with compiler-managed output."
  [_syms & _args]
  (throw (ex-info "broadcast is only valid inside deftm bodies" {})))

(defmacro reduce!
  "Array fold — valid only inside deftm bodies.
  Expanded by the typed walker; this stub exists for tooling only."
  [_acc-binding _syms & _args]
  (throw (ex-info "reduce! is only valid inside deftm bodies" {})))

(defmacro scan
  "Functional prefix scan over arrays — valid only inside deftm bodies.
  Returns a new array. Output allocation is handled by the compiler.
  Expanded by the typed walker."
  [_acc-binding _syms & _args]
  (throw (ex-info "scan is only valid inside deftm bodies" {})))

(defmacro stencil!
  "Array stencil loop — valid only inside deftm bodies.
  Expanded by the typed walker; this stub exists for tooling only."
  [_syms & _args]
  (throw (ex-info "stencil! is only valid inside deftm bodies" {})))

(defmacro muladd
  "Fused multiply-add — valid only inside deftm bodies.
  Expanded by the typed walker; this stub exists for tooling only."
  [& _args]
  (throw (ex-info "muladd is only valid inside deftm bodies" {})))

;; ================================================================
;; Parametric specialization callback
;; Breaks dispatch↔core cycle: dispatch detects the parametric match,
;; core generates the concrete deftm.
;; ================================================================

(defn- declared-implementation
  "The implementation Var of the method that is declared at exactly `tags`,
  which no template replaces."
  [fn-name tags]
  (let [v (resolve fn-name)
        {:keys [warning-meta] :as method} (when v (dispatch/method-at v tags))]
    (when (and method (not (contains? warning-meta ::dispatch/parametric-bindings)))
      (when-let [backing (dispatch/backing-var v method)]
        (ns-resolve (:ns (meta backing)) (symbol (str (:name (meta backing)) "-impl")))))))

(defn- register-parametric-specialization!
  "Generate + register a concrete deftm specialization for a parametric template
  under the given type-var bindings, and return its bytecode-compiled -impl var.
  Does NOT invoke the impl — that is the caller's job (runtime dispatch invokes
  with args; compile-time specialization just wants the registration).

  Uses the bytecode compiler directly instead of Clojure eval. This ensures
  the invoke(Object) path is a bytecoded unboxing bridge (like manual deftm),
  not a Clojure-compiled fn with TC type hints that break array interop.

  Nil when the template was replaced or removed meanwhile: whoever found it has
  to look again."
  [fn-name template bindings args]
  (with-definitions
    (when (dispatch/current-template? template)
     (let [{:keys [annotations ret-annotation params body source-ns lookups]} template
        _ (dispatch/check-lookups! source-ns lookups fn-name)
        ;; Specialize parametric value types (defvalue with All [T])
        ;; Value-class specialization tag: any NON-double binding (float/int/long
        ;; or a non-primitive like Sym). double uses the base specialization;
        ;; every other element type needs its own Name__<tag> value class — else
        ;; e.g. float[] construction/field-access hits the double base and throws
        ;; [F cannot be cast to [D. (Previously this excluded float/long/int too,
        ;; so float parametric value classes silently fell back to double.)
        vc-spec-tag (first (filter #(and (symbol? %) (not= 'double %))
                                   (vals bindings)))
        cache-specs
        (when vc-spec-tag
          (into {} (keep (fn [[cname tmpl]]
                           (let [concrete-name (symbol (str cname "__" vc-spec-tag))]
                             [cname concrete-name]))
                         @parametric-value-registry)))
        ;; Unified substitution: type vars + parametric type names + constructors
        subst (fn [sym]
                (cond
                  (contains? bindings sym) (get bindings sym)
                  (and cache-specs (contains? cache-specs sym))
                  (get cache-specs sym)
                  (and cache-specs
                       (.startsWith ^String (name sym) "->")
                       (contains? cache-specs (symbol (subs (name sym) 2))))
                  (symbol (str "->" (get cache-specs (symbol (subs (name sym) 2)))))
                  :else sym))
        ;; Substitute in annotations
        concrete-anns (mapv (fn [ann]
                              (let [a (dispatch/substitute-type-var ann bindings)]
                                (clojure.walk/postwalk
                                 #(if (symbol? %) (subst %) %) a)))
                            annotations)
        concrete-ret (clojure.walk/postwalk
                      #(if (symbol? %) (subst %) %)
                      (dispatch/substitute-type-var ret-annotation bindings))
        ;; Substitute type vars in the body. The checker converts its literals.
        body-with-types (clojure.walk/postwalk
                         (fn [x] (if (symbol? x) (subst x) x))
                         body)
        ;; Templates retain one expression (multiple source forms are already do).
        ;; A symbol, literal or vector is a body, not a sequence of body forms.
        body-forms [body-with-types]
        ;; Compute tags and mangled name
        tags (mapv #(types/annotation->tag %1 %2) concrete-anns params)
        ret-tag (types/register-class-tag! source-ns (or (types/annotation->tag concrete-ret nil) 'Object))
        mangled (types/mangle fn-name tags)
        mangled-sym (symbol (str mangled))
        fq-mangled (symbol (str (ns-name source-ns)) (str mangled))
        ;; Typed interface for zero-boxing invocation
        iface-info (types/ensure-fn-interface! tags)
        typed-iface-name (symbol (.getName ^Class (:iface-class iface-info)))
        analyzed (frontend/analyze-source
                  body-forms params concrete-anns
                  {:source-ns source-ns :tags tags :ret ret-tag})
        walked-body (frontend/walk-analyzed analyzed (build-walker-type-env params concrete-anns :signatures? false))
        ;; Declaration substitution does not prove that the concrete body returns
        ;; the substituted carrier. Reject established boxing incompatibilities
        ;; before creating placeholder Vars or emitting/verifying bytecode. Keep
        ;; all reachable result alternatives: one acceptable branch is not proof.
        result-tags (inf/infer-result-tags (last walked-body)
                                          (zipmap params tags) source-ns)
        _ (when-let [actual (binding [*ns* source-ns]
                             (some #(when (types/boxed-return-incompatible? % ret-tag) %)
                                   result-tags))]
            (throw (ex-info "specialized body cannot return its declared reference carrier"
                            {:reason :specialization-return-incompatible
                             :operation fn-name :argument-tags tags
                             :declared-return ret-tag :actual-return actual
                             :result-tags result-tags :checked-return (:result analyzed)})))
        ;; Collect defvalue forms for parametric value types
        body-str (str body)
        ann-str (str annotations)
        defvalue-forms (when (and cache-specs vc-spec-tag)
                         (vec (keep (fn [[cname tmpl]]
                                      (when (or (.contains ^String body-str (str cname))
                                                (.contains ^String ann-str (str cname)))
                                        (let [concrete-name (get cache-specs cname)
                                              {:keys [type-vars fields opts]} tmpl
                                              sub-bindings (zipmap type-vars (repeat vc-spec-tag))
                                              substituted-fields (mapv (fn [f]
                                                                         (if (and (sequential? f) (= 'Array (first f)))
                                                                           (clojure.walk/postwalk
                                                                            #(if (contains? sub-bindings %) (get sub-bindings %) %) f)
                                                                           (if (and (symbol? f) (contains? sub-bindings f))
                                                                             (get sub-bindings f) f)))
                                                                       fields)]
                                          (when concrete-name
                                            (list* 'raster.core/defvalue concrete-name substituted-fields opts)))))
                                    @parametric-value-registry)))]
    ;; Import classes into source-ns so the walker can resolve them.
    ;; Also register parametric value type classes in tag-class-registry
    ;; from the actual args — this ensures we use the exact class/classloader
    ;; that the runtime instances have, avoiding classloader mismatches.
    (doseq [arg args]
      (when (and arg (not (number? arg)) (not (.isArray (class arg))))
        (let [cls (class arg)
              simple (symbol (.getSimpleName cls))]
          (when (contains? @types/array-like-registry simple)
            (.importClass ^clojure.lang.Namespace source-ns cls))
          ;; Register parametric value type classes from actual args.
          ;; Also populate the class cache so all paths use the same Class.
          (when (.contains ^String (str simple) "__")
            (.importClass ^clojure.lang.Namespace source-ns cls)
            (swap! types/tag-class-registry assoc simple cls)
            (swap! parametric-class-cache assoc (.getName cls) cls))
          ;; Import field type classes from parametric value instances
          ;; (e.g., Dual__Sym's .v field is Sym — import Sym into source-ns)
          (doseq [^java.lang.reflect.Field field (.getDeclaredFields cls)]
            (let [ftype (.getType field)]
              (when (and (not (.isPrimitive ftype))
                         (not (.isArray ftype))
                         (not= ftype Object))
                (try (.importClass ^clojure.lang.Namespace source-ns ftype)
                     (catch Exception _ nil))))))))
    ;; Bind a shared compilation classloader
    (let [shared-cl (or me/*compilation-classloader*
                        (let [tcl (.getContextClassLoader (Thread/currentThread))]
                          (if (instance? clojure.lang.DynamicClassLoader tcl)
                            tcl
                            (clojure.lang.DynamicClassLoader. tcl))))]
      (binding [me/*compilation-classloader* shared-cl]
        (let [prev-tcl (.getContextClassLoader (Thread/currentThread))]
          (.setContextClassLoader (Thread/currentThread) shared-cl)
          (try
            ;; Eval defvalue forms via shared class cache — ensures a single
            ;; Class object across make-dual and parametric-specialize!
            (binding [*ns* source-ns]
              (doseq [dv-form defvalue-forms]
                (let [concrete-name (second dv-form)
                      fqn (str (.replace (str source-ns) "-" "_") "." concrete-name)]
                  (get-or-create-parametric-class!
                   fqn
                   (fn []
                     (try (eval dv-form)
                          (catch Throwable e
                            (when-not (instance? LinkageError (.getCause e))
                              (binding [*out* *err*]
                                (println (str "WARNING: parametric defvalue failed: "
                                              concrete-name " — " (.getMessage e))))))))))))
            ;; Import specialized cache classes from the shared cache
            (when cache-specs
              (doseq [[_ specialized-name] cache-specs]
                (let [fqn (str (.replace (str source-ns) "-" "_") "." specialized-name)
                      cls (or (get @parametric-class-cache fqn)
                              (try (Class/forName fqn true shared-cl)
                                   (catch Exception _ nil)))]
                  (when cls
                    (.importClass ^clojure.lang.Namespace source-ns cls)
                    (swap! types/tag-class-registry assoc specialized-name cls)))))
            ;; Publish ONE stable delegating source root before emission. A
            ;; throwing placeholder replaced afterwards cannot describe the
            ;; original inputs consumed by the owned bytecode emitter. Keep the
            ;; variadic boundary for wide (>20 parameter) specializations.
            (or (declared-implementation fn-name tags)
             (let [impl-var-sym (symbol (str mangled-sym "-impl"))
                  impl-var (intern source-ns (with-meta impl-var-sym {:tag typed-iface-name}))
                  generic (symbol (or (namespace fn-name) (str (ns-name source-ns))) (name fn-name))
                  mangled-var (intern source-ns mangled-sym
                                      (fn [& call-args] (apply (ready-implementation impl-var) call-args)))]
              (alter-meta! mangled-var assoc
                           ::deftm true
                           ::generic generic
                           :arglists '([& args])
                           ::deftm-params (vec params)
                           ::deftm-tags tags
                           ::return-tag ret-tag
                           ::deftm-walked-body nil
                           ::deftm-source-body body-forms
                           ::deftm-annotations concrete-anns
                           ::deftm-lookups (dispatch/source-lookups source-ns body-forms params)
                           ::deftm-source-ns (ns-name source-ns))
              ;; The derived method's own source lineage: the template body with
              ;; T substituted and its concrete annotations. Redefining the
              ;; template rebuilds this Var's root, so the entry goes stale.
              (alter-meta! mangled-var assoc ::typed-source-entry
                           (me/capture-source-entry
                            mangled-var {:params (vec params) :tags tags :annotations concrete-anns
                                         :return-tag ret-tag :source-body body-forms
                                         :source-ns source-ns :typed-interface typed-iface-name}))
              ;; Compiled before it is registered: a template that does not
              ;; compile at these types gives no method.
              (lazy-implementation! impl-var generic
                                    {:mangled-sym mangled-sym :params params :tags tags :annotations concrete-anns
                                     :return-tag ret-tag :source-body body-forms
                                     :lookups (::deftm-lookups (meta mangled-var))
                                     :source-ns-name (ns-name source-ns) :typed-iface-name typed-iface-name})
              (ensure-bytecode-implementation! impl-var)
              ;; Match ordinary deftm registration: MethodEntry contains
              ;; concrete function/implementation objects, not a name and a
              ;; mutable Var.
              (register-lazy-method! @mangled-var fn-name tags source-ns impl-var typed-iface-name
                                           (fn
                                             ([] ((ready-implementation impl-var)))
                                             ([a] ((ready-implementation impl-var) a))
                                             ([a b] ((ready-implementation impl-var) a b))
                                             ([a b c] ((ready-implementation impl-var) a b c))
                                             ([a b c d] ((ready-implementation impl-var) a b c d))
                                             ([a b c d & more] (apply (ready-implementation impl-var) a b c d more)))
                                           ;; `:no-inline` belongs to the declared methods;
                                           ;; a copy here would outlive its removal.
                                           (assoc (dissoc (meta (ns-resolve source-ns (symbol (name fn-name)))) :no-inline)
                                                  ::dispatch/parametric-annotations annotations
                                                  ::dispatch/parametric-bindings bindings))
                ;; Return the compiled -impl var; the caller decides whether to
                ;; invoke it (runtime dispatch) or just keep the registration
                ;; (compile-time specialization).
                impl-var))
            (finally
              (.setContextClassLoader (Thread/currentThread) prev-tcl))))))))))

(defn- parametric-specialize!
  "Runtime dispatch entry: register the concrete specialization for these arg
  types, then invoke it directly (avoiding a re-dispatch through the generic
  function, which could fail on first call if the args predate the class cache)."
  [fn-name template bindings args]
  (if-let [impl-var (register-parametric-specialization! fn-name template bindings args)]
    (apply (ready-implementation impl-var) args)
    (apply (deref (resolve fn-name)) args)))

(def ^:dynamic *ensuring-specializations*
  "Set of [qualified-fn-sym dtype] pairs currently being ensured. Guards the
  bottom-up pre-specialization recursion in ensure-dtype-specialization! against
  infinite loops on self-recursive or mutually-recursive parametric deftms — the
  ns-resolve idempotency check alone is insufficient during descent, because the
  specialization is not yet registered while its callees are being processed."
  #{})

(defn- parametric-callee-vars
  "Scan a parametric template body for call heads that resolve (in source-ns) to
  a var whose qualified name is itself registered as a parametric template.
  Returns the set of those generic-function vars — the parametric callees that
  must be specialized BEFORE this deftm so their concrete (e.g. Float) TC
  signatures exist when this deftm's body is type-checked during registration.
  Concrete leaf ops (raster.numeric/*, raster.math/* — not in the registry)
  naturally terminate the recursion."
  [body source-ns]
  (let [reg @dispatch/parametric-registry
        src-ns-obj (if (instance? clojure.lang.Namespace source-ns)
                     source-ns (the-ns source-ns))
        vars (atom #{})]
    (clojure.walk/postwalk
     (fn [x]
       (when (and (seq? x) (symbol? (first x)))
         (when-let [v (try (ns-resolve src-ns-obj (first x)) (catch Exception _ nil))]
           (when (var? v)
             (let [fq (symbol (str (ns-name (:ns (meta v)))) (str (:name (meta v))))]
               (when (contains? reg fq) (swap! vars conj v))))))
       x)
     body)
    @vars))

(clojure.core/defn ensure-dtype-specialization!
  "Compile-time analogue of runtime parametric dispatch: ensure a concrete
  specialization of parametric deftm var `f-var` exists for element `dtype`
  (:float | :double | :int | :long), binding every type variable of the
  template to that element type. Returns the concrete mangled var, or nil when
  `f-var` is not parametric / dtype is nil (caller falls back to plain resolution).

  This is what makes :dtype a MONOMORPHIZATION directive for compile-aot — it
  narrows the parametric type var T for the whole compile pass (type inference
  AND dispatch resolution of inner parametric calls), not merely an emit-time
  leaf translation. Where runtime dispatch unifies T against concrete arg
  classes, here we bind T := dtype up front, with no runtime args needed
  (args are only used to import parametric value-class instances, absent for
  primitive element types).

  Specializes the reachable parametric call graph BOTTOM-UP (leaves first): every
  parametric callee is ensured at the same dtype before this deftm is registered,
  so each callee's concrete TC signature (rebuilt by register-method! →
  emit-tc-ann!) exists before any parent body is TC-analyzed. Without this, TC
  sees only the callee's `double` base signature, rejects the float args, and
  discards all binding types — leaving the parent under-devirtualized."
  [f-var dtype]
  (let [m (meta f-var)
        fq (symbol (str (ns-name (:ns m))) (str (:name m)))
        elem-sym (case dtype :float 'float :double 'double
                       :int 'int :long 'long nil)
        templates (get @dispatch/parametric-registry fq)]
    (when (and elem-sym (seq templates)
               (not (contains? *ensuring-specializations* [fq dtype])))
      ;; Single-arity parametric deftm: one template. Bind all its type vars to
      ;; the requested element type and register the concrete specialization.
      (let [template (first templates)
            type-vars (or (:type-var-list template) (vec (:type-vars template)))
            bindings (zipmap type-vars (repeat elem-sym))
            tags (mapv #(types/annotation->tag %1 %2)
                       (mapv (fn [ann]
                               (clojure.walk/postwalk
                                #(if (contains? bindings %) (get bindings %) %)
                                (dispatch/substitute-type-var ann bindings)))
                             (:annotations template))
                       (:params template))
            src-ns (:source-ns template)
            src-ns-obj (if (instance? clojure.lang.Namespace src-ns)
                         src-ns (the-ns src-ns))
            registered #(some->> (dispatch/method-at f-var tags) (dispatch/backing-var f-var))]
        ;; Idempotent: reuse an already-registered specialization.
        (or (registered)
            (binding [*ensuring-specializations*
                      (conj *ensuring-specializations* [fq dtype])]
              ;; Bottom-up: ensure every parametric callee at the same dtype
              ;; FIRST, so its concrete TC signature exists before this body is
              ;; TC-analyzed. The in-progress guard breaks recursive cycles.
              (doseq [callee-var (parametric-callee-vars (:body template) src-ns-obj)]
                (ensure-dtype-specialization! callee-var dtype))
              (register-parametric-specialization! fq template bindings [])
              (registered)))))))

;; Register the callbacks with dispatch — breaks the cycle. The specializer
;; invokes (runtime dispatch); the register-only path just compiles + registers
;; the concrete method (compile-time devirtualization, no invoke).
(dispatch/set-parametric-specializer! parametric-specialize!)
(dispatch/set-parametric-register! register-parametric-specialization!)

(clojure.core/defn resolve-deftm-var
  "Canonical `dispatch var → backing mangled impl var` resolution — the single
  source of truth. The impl var is the one that carries ::deftm metadata (params,
  tags, source/walked body); a dispatch (generic) var only carries a
  ::dispatch-table. Three call sites (pipeline compile-aot, ad/reverse
  value+grad, gpu kernel compile) previously each hand-rolled this with divergent
  mangling — manual `_m_`-join vs `types/mangle`, the latter being what DEFINITION
  time uses (core.clj:719/1558). The manual join is wrong for operator-named
  (`+` → `_plus_`) or compound/flattenable-tag deftms, a latent miscompile in the
  AD and GPU paths. This unifies mangling on `types/mangle` while keeping each
  caller's genuinely-distinct policy explicit via opts.

  opts (a map, or nil for defaults):
    :dtype          :float|:double — select that overload; if no concrete overload
                    exists yet, MONOMORPHIZE a parametric (All [T]) deftm to that
                    element type via ensure-dtype-specialization!. nil = agnostic.
    :ambiguity      :throw (default) — throw on >1 overload when no :dtype pins one;
                    :first — pick the first overload (GPU kernel compile: any
                    concrete overload's par-forms suffice).
    :ambiguity-hint string appended to the throw message — caller-specific
                    remediation (\"Specify :dtype\" vs \"use the mangled var\").
    :deref-value?   when true, also accept f-var if @f-var carries ::deftm meta
                    (value+grad / grad IFn results — ad/reverse only).
    :on-miss        :nil (default) — return nil when f-var is neither a deftm nor a
                    dispatch var; :self — return f-var unchanged (ad/reverse).

  Returns the backing var (::deftm on its meta), or per :on-miss."
  ([f-var] (resolve-deftm-var f-var nil))
  ([f-var {:keys [dtype ambiguity ambiguity-hint deref-value? on-miss]
           :or {ambiguity :throw on-miss :nil}}]
   (cond
     ;; already the backing var
     (::deftm (meta f-var)) f-var

     ;; value+grad / grad result: ::deftm meta lives on the deref'd IFn
     (and deref-value?
          (instance? clojure.lang.Var f-var)
          (::deftm (try (meta @f-var) (catch Exception _ nil))))
     @f-var

     :else
     (if-let [dt (dispatch/live-table f-var)]
       (world/ask
        f-var [:backing dtype ambiguity]
        (fn []
          (let [specialized (when dtype (ensure-dtype-specialization! f-var dtype))
                all-methods (mapcat val @dt)
                fn-name (:name (meta f-var))
                dtype-tag (case dtype :float 'floats :double 'doubles nil)
                direct (when dtype-tag
                         (first (filter #(some #{dtype-tag} (:tags %)) all-methods)))]
            ;; Bind the template's type variables, not any coincidentally matching fixed array
            ;; argument. A Float specialization may legitimately also contain Double scratch.
            (if specialized
              specialized
              (if (and dtype-tag (nil? direct))
              ;; dtype requested but no concrete overload: monomorphize the parametric
              ;; template (narrows T for the whole compile pass), else fall back to any
              ;; registered method (legacy non-parametric behavior).
              (or (ensure-dtype-specialization! f-var dtype)
                  (some->> (first all-methods) (dispatch/backing-var f-var)))
              (let [method (or direct
                               (if (= 1 (count all-methods))
                                 (first all-methods)
                                 (case ambiguity
                                   :first (first all-methods)
                                   (throw (ex-info
                                           (str "Ambiguous overload for `" fn-name "`: "
                                                (count all-methods) " overloads"
                                                (when ambiguity-hint (str ". " ambiguity-hint))
                                                "\nAvailable: " (mapv :tags all-methods))
                                           {:reason :ambiguous-deftm-overload
                                            :var f-var :methods (mapv :tags all-methods)})))))]
                (dispatch/backing-var f-var method))))))
        world/very)
       ;; no dispatch table
       (case on-miss :self f-var nil)))))
