(ns raster.compiler.core.specialize
  "Element-type specialization for deftm functions.

  Takes a deftm generic function and produces a devirtualized,
  bytecode-compiled version specialized for a specific element type."
  (:require [clojure.string :as str]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.core.walker :as walker]))

(defonce ^:private definitions
  ;; Counts the changes of any definition.
  (atom 0))

(defn definitions-changed!
  "Invalidate every specialization, also those still being compiled. One can
  contain the code of any generic it calls."
  []
  (locking definitions (swap! definitions inc)))

(def ^:dynamic *specializing*
  "Set of [fn-var tags element-type] triples currently being specialized.
  Used to detect and break circular deftm dependencies."
  #{})

;; ================================================================
;; Helpers
;; ================================================================

(defn- specializable-var?
  "Check if a var can be specialized."
  [v]
  (let [m (meta v)]
    (:raster.core/generic-function m)))

(defn- deftm-resolve-source
  "Resolve source body and hinted params of the method of a generic at
  exactly `tags`, or without tags of the one with the most Object[]
  parameters. Returns {:tags [...], :source-params [...], :source-body [...],
  :mangled-var Var} or nil."
  [dispatch-var tags]
  (let [m (meta dispatch-var)
        entries (some->> (:raster.core/dispatch-table m) deref vals (mapcat identity))
        entry (if tags
                (first (filter #(= tags (:tags %)) entries))
                (first (sort-by (fn [e] (- (count (filter #{'objects} (:tags e))))) entries)))
        mangled-var (when entry
                      (ns-resolve (or (some-> (:mangled-ns entry) find-ns) (the-ns (:ns m)))
                                  (types/mangle (:name m) (:tags entry))))]
    (when mangled-var
      (let [{:raster.core/keys [deftm-params deftm-tags deftm-source-body]} (meta mangled-var)]
        {:tags (:tags entry)
         ;; Hinted params: ^tag metadata on each param symbol
         :source-params (mapv (fn [p tag]
                                (if (and tag (not= tag 'Object))
                                  (vary-meta p assoc :tag tag)
                                  p))
                              deftm-params deftm-tags)
         :source-body deftm-source-body
         :mangled-var mangled-var}))))

(defn- version-key [target-ns tags element]
  [(ns-name target-ns) tags element])

(defn- current-version
  "The symbol of an up-to-date specialization of the generic, or nil."
  [fn-var key bindings]
  (let [version (get-in (meta fn-var) [:raster.core/specialized-versions key])]
    (when (and (= @definitions (:revision version)) (= bindings (:bindings version)))
      (:symbol version))))

(defn- call-static
  "Call a compiled static method. What the method throws is thrown as is."
  [^java.lang.reflect.Method method arguments]
  (try (.invoke method nil (object-array arguments))
       (catch java.lang.reflect.InvocationTargetException e (throw (.getCause e)))))

(declare specialize-fn!)

(defn- compile-specialization
  "Compile one method for one element type. Returns the function and the
  metadata of its Var."
  [deftm-source specialized-sym element-type element-class target-ns fn-bindings param-hints]
  (let [walk-body walker/walk-body
        source-ns (:ns (meta (:mangled-var deftm-source)))
        source-params (:source-params deftm-source)
        ;; Apply bytecode-only param hints (e.g. {t double, dt double})
        source-params (if param-hints
                        (mapv (fn [p]
                                (if-let [hint (get param-hints p)]
                                  (vary-meta p assoc :tag hint)
                                  p))
                              source-params)
                        source-params)
        source-body (:source-body deftm-source)
        ;; Fully qualify element-type for internal resolution.
        fq-element-type (let [resolved (or (ns-resolve target-ns element-type)
                                           (resolve element-type))]
                          (if (class? resolved)
                            (symbol (.getName ^Class resolved))
                            element-type))
        ;; Build unified type-env from param hints
        type-env (reduce (fn [te p]
                           (let [tag (:tag (meta p))]
                             (cond-> te
                               (and tag (not= tag 'Object))
                               (assoc p {:tag tag})
                               (= tag 'objects)
                               (update p assoc :element fq-element-type))))
                         {} (remove #{'&} source-params))
        ;; Add fn-binding return type info to type-env as fn-info :ret-tag
        type-env (reduce (fn [te [param-sym target-sym]]
                           (let [target-var (resolve target-sym)
                                 m (when target-var (meta target-var))
                                 ret (when m
                                       (or (:raster.core/return-tag m)
                                           (when (:raster.core/generic-function m)
                                             (when-let [src (deftm-resolve-source target-var nil)]
                                               (:raster.core/return-tag (meta (:mangled-var src)))))))]
                             (if ret
                               (update te param-sym (fnil assoc {}) :fn-info {:ret-tag ret})
                               te)))
                         type-env fn-bindings)
        ;; TC binding tags for the specialized body (concrete types now known)
        tc-binding-tags
        (let [params (mapv #(with-meta % nil) (remove #{'&} source-params))
              tags (mapv #(or (:tag (meta %)) 'Object) (remove #{'&} source-params))
              annotations (mapv (fn [t] (if (= t 'Object) nil t)) tags)]
          (inf/safe-tc-binding-tags '<specialize> params annotations source-body source-ns))
        ;; Walk the body with unified type-env + TC binding tags.
        ;; element-dtype: the concrete specialization tags are known here —
        ;; same effective-dtype rule as all other monomorphized walk seams,
        ;; so bare 0.0 accumulator inits narrow to the element dtype.
        element-dtype (dtype/infer-dtype-from-tags
                       (mapv #(or (:tag (meta %)) 'Object)
                             (remove #{'&} source-params)))
        walked-body (binding [*ns* source-ns]
                      (mapv #(walk-body % (cond-> {:type-env type-env :source-ns source-ns}
                                            (seq tc-binding-tags)
                                            (assoc :tc-binding-tags tc-binding-tags)
                                            (#{:float :double} element-dtype)
                                            (assoc :element-dtype element-dtype)))
                            source-body))
        ;; Apply fn-bindings: replace calls to bound params with specialized targets
        walked-body (if (seq fn-bindings)
                      (let [replace-fn-calls
                            (fn replace-fn-calls [form]
                              (cond
                            ;; fn-bound symbol as call head → specialize & replace
                                (and (seq? form) (symbol? (first form))
                                     (get fn-bindings (first form)))
                                (let [target-sym (get fn-bindings (first form))
                                      target-var (resolve target-sym)
                                      target-spec (when (and target-var
                                                             (specializable-var? target-var))
                                                    (specialize-fn! target-var
                                                                    {:element-type element-type
                                                                     :element-class element-class
                                                                     :ns-obj target-ns}))]
                                  (cons (or target-spec target-sym)
                                        (map replace-fn-calls (rest form))))
                            ;; fn-bound symbol in non-head position
                                (and (symbol? form) (get fn-bindings form))
                                (let [target-sym (get fn-bindings form)
                                      target-var (resolve target-sym)]
                                  (if target-var
                                    (symbol (str (.name (.ns ^clojure.lang.Var target-var)))
                                            (str (.sym ^clojure.lang.Var target-var)))
                                    target-sym))
                                (seq? form)
                                (apply list (map replace-fn-calls form))
                                (vector? form)
                                (mapv replace-fn-calls form)
                                :else form))]
                        (mapv replace-fn-calls walked-body))
                      walked-body)]
;; Recursively specialize any deftm calls found in the walked body
    (let [dependency-calls (atom #{})
          _ (binding [*ns* source-ns]
              (letfn [(find-dependency-calls [form]
                        (cond
                          (and (seq? form) (symbol? (first form)))
                          (do
                            (when-let [v (resolve (first form))]
                              (when (specializable-var? v)
                                (swap! dependency-calls conj (first form))))
                            (doseq [f (rest form)] (find-dependency-calls f)))
                          (seq? form) (doseq [f form] (find-dependency-calls f))
                          (vector? form) (doseq [f form] (find-dependency-calls f))
                          :else nil))]
                (doseq [b source-body] (find-dependency-calls b))))
      ;; Pre-specialize all deftm dependencies
          _ (binding [*ns* source-ns]
              (doseq [dep-sym @dependency-calls]
                (when-let [dep-var (resolve dep-sym)]
                  (when (specializable-var? dep-var)
                    (specialize-fn! dep-var {:element-type element-type
                                             :element-class element-class
                                             :ns-obj target-ns})))))
      ;; Build mapping from deftm mangled names → specialized names
          deftm-to-specialized
          (binding [*ns* source-ns]
            (into {} (keep (fn [dep-sym]
                             (when-let [dep-var (resolve dep-sym)]
                               (when (:raster.core/generic-function (meta dep-var))
                                 (when-let [src (deftm-resolve-source dep-var nil)]
                                   (when-let [spec-sym (current-version
                                                        dep-var
                                                        (version-key target-ns (:tags src)
                                                                     (or element-class element-type))
                                                        nil)]
                                     (let [mangled-var (:mangled-var src)
                                           mangled-sym (symbol (str (ns-name (:ns (meta mangled-var))))
                                                               (str (:name (meta mangled-var))))
                                           qualified-spec (symbol (str (ns-name target-ns))
                                                                  (str spec-sym))]
                                       [mangled-sym qualified-spec]))))))
                           @dependency-calls)))
      ;; Re-walk with all dependencies now specialized (TC tags available)
          walked-body (binding [*ns* source-ns]
                        (mapv #(walk-body % (cond-> {:type-env type-env :source-ns source-ns}
                                              (seq tc-binding-tags)
                                              (assoc :tc-binding-tags tc-binding-tags)))
                              source-body))
      ;; Replace deftm mangled names with specialized names
          walked-body (if (seq deftm-to-specialized)
                        (let [replace-deftm
                              (fn replace-deftm [form]
                                (cond
                                  (and (seq? form) (symbol? (first form))
                                       (get deftm-to-specialized (first form)))
                                  (cons (get deftm-to-specialized (first form))
                                        (map replace-deftm (rest form)))
                                  (seq? form)
                                  (apply list (map replace-deftm form))
                                  (vector? form)
                                  (mapv replace-deftm form)
                                  :else form))]
                          (mapv replace-deftm walked-body))
                        walked-body)
      ;; Re-apply fn-bindings after re-walk
          walked-body (if (seq fn-bindings)
                        (binding [*ns* source-ns]
                          (let [replace-fn-calls
                                (fn replace-fn-calls [form]
                                  (cond
                                ;; fn-bound symbol as call head
                                    (and (seq? form) (symbol? (first form))
                                         (get fn-bindings (first form)))
                                    (let [target-sym (get fn-bindings (first form))
                                          target-var (resolve target-sym)
                                          target-spec (when (and target-var
                                                                 (specializable-var? target-var))
                                                        (specialize-fn! target-var
                                                                        {:element-type element-type
                                                                         :element-class element-class
                                                                         :ns-obj target-ns}))]
                                      (cons (or target-spec target-sym)
                                            (mapv replace-fn-calls (rest form))))
                                ;; fn-bound symbol in non-head position
                                    (and (symbol? form) (get fn-bindings form))
                                    (let [target-sym (get fn-bindings form)
                                          target-var (resolve target-sym)]
                                      (if target-var
                                        (symbol (str (.name (.ns ^clojure.lang.Var target-var)))
                                                (str (.sym ^clojure.lang.Var target-var)))
                                        target-sym))
                                    (seq? form)
                                    (apply list (mapv replace-fn-calls form))
                                    (vector? form)
                                    (mapv replace-fn-calls form)
                                    :else form))]
                            (mapv replace-fn-calls walked-body)))
                        walked-body)]
  ;; Compile to JVM static method via bytecode generation
      (do (require 'raster.compiler.backend.jvm.bytecode)
          (let [compile-fn! (resolve 'raster.compiler.backend.jvm.bytecode/compile-specialized-class!)
                class-name (str (ns-name target-ns) "." specialized-sym "__BC")
                bc-result (compile-fn! class-name
                                       [{:name     specialized-sym
                                         :params   source-params
                                         :walked-body (vec walked-body)
                                         :element-type fq-element-type
                                         :source-ns source-ns}])
                bc-method (get (:methods bc-result) specialized-sym)]
        ;; Wrap the static method in an IFn
            (let [param-syms (filterv #(or (symbol? %) (vector? %)) source-params)
                  n (count param-syms)
                  wrapper (case n
                            0 (fn [] (call-static bc-method []))
                            1 (fn [a] (call-static bc-method [a]))
                            2 (fn [a b] (call-static bc-method [a b]))
                            3 (fn [a b c] (call-static bc-method [a b c]))
                            4 (fn [a b c d] (call-static bc-method [a b c d]))
                            (fn [& args] (call-static bc-method args)))]
              {:function wrapper
               ;; Bytecode metadata for direct invocation from other compiled methods
               :metadata {:raster.core/bytecode-class (:class bc-result)
                          :raster.core/bytecode-method bc-method
                          :raster.core/bytecode-bytes (:bytes bc-result)
                          :raster.core/pipeline-fn-spec {:name specialized-sym
                                                         :params source-params
                                                         :walked-body (vec walked-body)
                                                         :element-type fq-element-type
                                                         :return-tag (:raster.core/return-tag
                                                                      (meta (:mangled-var deftm-source)))
                                                         :source-ns source-ns}}}))))))

(defn- element-type-symbol
  "The short name of a class where it means that class in target-ns, and its
  full name otherwise."
  [^Class cls target-ns]
  (let [full (.getName cls)
        short (symbol (last (str/split full #"\.")))]
    (if (identical? cls (binding [*ns* target-ns] (types/tag->check-class short)))
      short
      (symbol full))))

(defn specialize-fn!
  "Specialize a method of a deftm function for a given element type.
  Walks the source body with element-env to devirtualize dispatch calls,
  then compiles to a JVM static method via bytecode generation.

  Returns the symbol of the specialized function. It is nil when there is no
  such method, when the method is being specialized already, or when
  definitions keep changing meanwhile.
  Remembers the result in ::specialized-versions metadata on the var until
  the next change of any definition.

  opts:
    :element-type — the element type tag (symbol, e.g. 'Complex)
    :element-class — the element class, instead of its tag
    :tags — the signature of the method (default: the one with the most
            Object[] parameters)
    :fn-bindings — {param-sym -> var-sym} for higher-order function params
    :ns-obj — namespace to intern the specialized fn (default: var's ns)
    :param-hints — {param-sym -> tag-sym} for bytecode-only primitive hints
                   (e.g. {t double, dt double}). These don't affect dispatch."
  [fn-var {:keys [element-type element-class tags fn-bindings ns-obj param-hints]}]
  (when-not (specializable-var? fn-var)
    (throw (ex-info (str "Cannot specialize: " (:name (meta fn-var)) " is not a deftm function")
                    {:var fn-var})))
  (let [target-ns (or ns-obj (the-ns (:ns (meta fn-var))))
        element-type (or element-type (element-type-symbol element-class target-ns))
        bindings (when (or (seq fn-bindings) (seq param-hints)) [fn-bindings param-hints])
        tags (:tags (deftm-resolve-source fn-var tags))
        key (version-key target-ns tags (or element-class element-type))
        specialized-sym (symbol (str (types/mangle (:name (meta fn-var)) tags)
                                     "__" (str/replace (str element-type) "." "_dot_")))
        in-progress [fn-var tags element-type]]
    (or (current-version fn-var key bindings)
        ;; Within a cycle the dependency uses the unspecialized version.
        (when (and tags (not (contains? *specializing* in-progress)))
          (binding [*specializing* (conj *specializing* in-progress)]
            (loop [attempt 0]
              (let [revision @definitions]
                (when-let [source (deftm-resolve-source fn-var tags)]
                  (let [{:keys [function metadata]}
                        (compile-specialization source specialized-sym element-type element-class
                                                target-ns fn-bindings param-hints)]
                    (or (locking definitions
                          (when (= revision @definitions)
                            (alter-meta! (intern target-ns specialized-sym function) merge metadata)
                            (alter-meta! fn-var assoc-in [:raster.core/specialized-versions key]
                                         {:symbol specialized-sym :revision revision :bindings bindings})
                            specialized-sym))
                        (when (< attempt 2) (recur (inc attempt)))))))))))))
