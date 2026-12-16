;; Loaded by training-calls.clj in a fresh experimental JVM only.
;; This tests a necessary guard. Body correspondence alone cannot certify
;; equivalent lowering of nested calls, so this never runs in production.
(in-ns 'training-calls)
(require '[raster.compiler.core.method-entry :as entry]
         '[raster.compiler.core.op-descriptor :as op]
         '[raster.compiler.support.mangled :as mangled])
(import '[java.lang.classfile CodeBuilder])

(defn candidate [source slots ctx]
  (let [name (symbol (str (.ns ^clojure.lang.Var source)) (str (.sym ^clojure.lang.Var source)))
        operation (mangled/impl->op name)
        dest (:in-place-arg (op/get-buffer-semantics operation))
        sibling (get (:typed-sibling-methods ctx) (munge (str (.sym ^clojure.lang.Var source))))
        {:keys [param-infos return-info original-body]} sibling]
    (when (and (nat-int? dest) (< dest (count slots))
               (= (:class-desc ctx) (:owner (:literal-owner ctx)))
               (identical? source (:source-var sibling))
               (= (count slots) (count param-infos))
               (every? (fn [{:keys [^Class class]}]
                         (and (.isArray class) (.isPrimitive (.getComponentType class))))
                       param-infos)
               (= (:class return-info) (:class (nth param-infos dest))))
      (let [definition (entry/observed-selected-definition :direct operation name (count slots))
            {:keys [body parameters tags]} (when definition (entry/selected-definition-body definition))
            lineage (:raster.core/clojure-source-entry (meta source))]
        (when (and (seq body) (identical? source (:source-var definition))
                   (identical? body (:clojure-body lineage))
                   (= parameters (:params sibling)) (= tags (:tags sibling))
                   (= (count body) (count original-body))
                   (every? true? (map identical? body original-body))
                   (entry/source-entry-current? lineage))
          (assoc sibling :root (:source-root lineage)))))))

(defn capture-receiver [original selected]
  ;; Resolve and cast at the original receiver position, then reuse the
  ;; emitter's verified interface path for arguments and Object return.
  (fn [^CodeBuilder code [obj member & operands :as args] locals ctx consumer]
    (let [tag (or (:raster.type/tag (meta obj)) (:tag (meta obj)))]
      (if (and (contains? @selected (:source-var ctx))
               (qualified-symbol? obj) (not (contains? locals obj))
               (= 'invk member) (#'bc/typed-interface? tag))
        (let [slot (#'bc/alloc-slot! ctx :ref)
              sym (with-meta (gensym "receiver__") {:tag tag})
              cd (java.lang.constant.ClassDesc/of (str tag))]
          (#'bc/emit-var-constant! code (namespace obj) (name obj))
          (.invokevirtual code @#'bc/var-cd "getRawRoot"
                          (java.lang.constant.MethodTypeDesc/of @#'bc/obj-cd @#'bc/no-cd))
          (.checkcast code cd)
          (.astore code slot)
          (original code (list* sym member operands)
                    (assoc locals sym {:slot slot :type :ref :hint tag :verified true})
                    ctx consumer))
        (original code args locals ctx consumer)))))

(defn guarded-build [ordered? build]
  (let [selected (atom #{})
        original @#'bc/emit-concrete-source-call!
        emit (fn [^CodeBuilder code call receiver slots ctx]
               (if-let [{:keys [root param-infos method-name method-type]}
                        (candidate (:source call) slots ctx)]
                 (let [miss (.newLabel code) done (.newLabel code)]
                   (swap! selected conj (:source call))
                   (prn :guard method-name)
                   (.aload code receiver)
                   (#'bc/emit-literal-reference code root ctx)
                   (.if_acmpne code miss)
                   (doseq [[slot info] (map vector slots param-infos)]
                     (.aload code slot)
                     (.instanceOf code (:class-desc info))
                     (.ifeq code miss))
                   (doseq [[slot info] (map vector slots param-infos)]
                     (.aload code slot)
                     (.checkcast code (:class-desc info)))
                   (.invokestatic code (:class-desc ctx) method-name method-type)
                   (.goto_ code done)
                   (.labelBinding code miss)
                   (original code call receiver slots ctx)
                   (.labelBinding code done))
                 (original code call receiver slots ctx)))]
    (let [result (with-redefs-fn
                   (cond-> {#'bc/emit-concrete-source-call! emit}
                     ordered? (assoc #'bc/emit-dot-handler (capture-receiver @#'bc/emit-dot-handler selected)))
                   build)]
      (assert (seq @selected) "No source-call guard emitted")
      result)))

(defn wrapped-call [head ordered?]
  (let [expression (list head '(argument) 'weights 'out)
        artifact (binding [entry/*emission-inputs* (atom {:static [] :values []})]
                   (guarded-build ordered?
                     #(bc/compile-deftm-method!
                       "raster.compiled.Guarded" "run" '[argument weights out]
                       '[Object Object Object] 'Object [expression] *ns*)))
        ^Method m (:method artifact)]
    (fn [argument weights out]
      (try (.invoke m nil (object-array [argument weights out]))
           (catch InvocationTargetException e (throw (.getCause e)))))))

(defn edge-check []
  (let [head 'raster.nn/dense-backward-dx-into!_m_doubles_doubles_doubles
        source (resolve head)
        live (fn [argument weights out]
               (let [f @source] (f (argument) weights out)))
        direct (wrapped-call head false)
        ordered (wrapped-call head true)
        add (resolve 'raster.numeric/_plus__m_double_double-impl)
        mul (resolve 'raster.numeric/_star__m_double_double-impl)
        constant (fn [v] (reify raster.fn.IFn__double_double (invk [_ _ _] v)))
        nested (fn [f mode]
                 (let [out (double-array [99.0 99.0])
                       times (reify raster.fn.IFn__double_double
                               (invk [_ x y]
                                 (when (= mode :change)
                                   (alter-var-root add (constantly (constant 7.0))))
                                 (* x y)))]
                   (with-redefs-fn {add (if (= mode :invalid) (Object.) @add) mul times}
                     #(try (f (constantly (double-array [2])) (double-array [3 4]) out)
                           (vec out)
                           (catch Exception e (class e))))))]
    (doseq [f [live direct ordered]] (f (constantly (double-array [2])) (double-array [3 4]) (double-array 2)))
    (doseq [mode [:stable :change :invalid :stable]]
      (let [[reference indy captured :as results] (mapv #(nested % mode) [live direct ordered])]
        (prn mode results)
        (assert (= reference captured))))
    (doseq [f [direct ordered]]
      (doseq [c cases]
        (assert (= (outcome @source c) (outcome (fn [a b d] (f (constantly a) b d)) c))))
      (let [calls (atom 0) replacement (fn [& _] :replaced)
            argument (fn [] (swap! calls inc) (alter-var-root source (constantly replacement))
                       (double-array [2]))
            out (double-array [0])]
        (with-redefs-fn {source @source}
          #(do (assert (identical? out (f argument (double-array [3]) out)))
               (assert (= [6.0] (vec out)))
               (assert (= :replaced (f argument nil nil)))
               (assert (= 2 @calls))))))))

(defn probe []
  (let [base (checked :base compile-step)
        fast (checked :guarded #(guarded-build false compile-step))
        ordered (checked :ordered #(guarded-build true compile-step))]
    (doseq [width [4 160]]
      (let [steps [[:base base] [:guarded fast] [:ordered ordered]]
            losses (for [[label f] (concat steps (reverse steps))]
                     (let [r (measure f width (if (= width 4) 20000 2000))]
                       (prn width label r)
                       (:loss r)))]
        (assert (apply = losses))))))
(probe)
(edge-check)
