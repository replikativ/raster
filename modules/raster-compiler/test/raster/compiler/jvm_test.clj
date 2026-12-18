(ns raster.compiler.jvm-test
  "G1 for DP5 Lorenz on the JVM route, and the generated class of its solver loop."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [raster.compiler.dp5-fixture :as fx]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.pass :as pass]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.local-products :as local-products])
  (:import [java.lang.classfile ClassFile ClassModel CodeModel MethodModel Opcode]
           [java.lang.classfile.instruction BranchInstruction InvokeInstruction LabelTarget
            TypeCheckInstruction]))

(defn- bits [values] (mapv #(Double/doubleToRawLongBits %) values))

(deftest dp5-lorenz-equals-the-lazy-jit-bitwise
  (let [compiled (jvm/compile-aot #'fx/solve)]
    (doseq [tf [0.05 1.0]]
      (is (= (bits (fx/solve fx/lorenz! fx/u0 0.0 tf 0.01 1e-8 1e-6))
             (bits (compiled fx/lorenz! fx/u0 0.0 tf 0.01 1e-8 1e-6)))
          (str "t=" tf)))))

(deftest the-route-declares-its-dialects
  (is (= [[:lower :walked :lowered] [:region-copy :lowered :region-copied]
          [:fixpoint :region-copied :fixpointed] [:dce :fixpointed :dce-cleaned]
          [:late-cleanup :dce-cleaned :late-cleaned]
          [:materialize :late-cleaned :host-materialized]
          [:sequential :host-materialized :sequential]
          [:scalar-operations :sequential :primitive-operations]]
         (mapv (juxt :pass :from :to) (pass/describe jvm/route)))))

(deftest the-route-consults-no-ad-client-and-no-accumulation-projection
  (let [client inline/*ad-client*
        projection local-products/*accumulation-projection*
        consulted (atom #{})
        refuse (fn [question]
                 (fn [& _]
                   (swap! consulted conj question)
                   (throw (ex-info "AD consulted on the JVM route" {:question question}))))]
    (try
      (inline/register-ad-client! {:keep-symbolic? (refuse :keep-symbolic?)
                                   :application? (refuse :application?)
                                   :expansion (refuse :expansion)})
      (local-products/register-accumulation-projection! {:facts (refuse :facts)
                                                         :project (refuse :project)})
      (testing "the registered client is live outside the entry"
        (let [{:keys [form options]} (#'jvm/facts #'fx/solve {})]
          (is (thrown? clojure.lang.ExceptionInfo (pass/run jvm/route {:form form} options nil))))
        (reset! consulted #{}))
      (let [compiled (jvm/compile-aot #'fx/solve)]
        (is (= (bits (fx/solve fx/lorenz! fx/u0 0.0 1.0 0.01 1e-8 1e-6))
               (bits (compiled fx/lorenz! fx/u0 0.0 1.0 0.01 1e-8 1e-6)))))
      (is (= #{} @consulted))
      (finally
        (alter-var-root #'inline/*ad-client* (constantly client))
        (alter-var-root #'local-products/*accumulation-projection* (constantly projection))))))

(deftest options-of-other-routes-are-refused
  (doseq [option [:simd? :target-device :target]]
    (is (= :unknown-option
           (try (jvm/compile-aot #'fx/lorenz! option nil) nil
                (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))))

;; ----------------------------------------------------------------
;; Class inspection

(def ^:private boxing
  #{"java/lang/Double.valueOf(D)Ljava/lang/Double;"
    "java/lang/Number.doubleValue()D"
    "clojure/lang/RT.intCast(Ljava/lang/Object;)I"})

(defn- elements [^MethodModel method]
  (vec (.elementList ^CodeModel (.orElseThrow (.code method)))))

(defn- label-positions [elements]
  (into {} (keep-indexed (fn [i e] (when (instance? LabelTarget e) [(.label ^LabelTarget e) i])))
        elements))

(defn- invocation [e]
  (when (instance? InvokeInstruction e)
    (let [i ^InvokeInstruction e]
      (str (.asInternalName (.owner i)) "." (.stringValue (.name i)) (.stringValue (.type i))))))

(defn- solver-loop
  "The widest backward branch of compute: [first last] element positions."
  [elements]
  (let [labels (label-positions elements)]
    (apply max-key (fn [[a b]] (- b a))
           (for [[i e] (map-indexed vector elements)
                 :when (instance? BranchInstruction e)
                 :let [target (labels (.target ^BranchInstruction e))]
                 :when (< target i)]
             [target i]))))

(defn- guard-fallbacks
  "Positions of the boxed `IFn.invoke` branch the backend emits beside each typed `invk`
   on an Fn parameter: `instanceof raster/fn/IFn__…` selects the typed call, the other
   branch boxes. That branch runs only when the argument does not implement the
   typed interface."
  [elements]
  (let [labels (label-positions elements)
        opcode #(when (instance? BranchInstruction %) (.opcode ^BranchInstruction %))
        target #(labels (.target ^BranchInstruction %))]
    (set
     (for [i (range (dec (count elements)))
           :let [check (nth elements i) branch (nth elements (inc i))]
           :when (and (instance? TypeCheckInstruction check)
                      (= Opcode/INSTANCEOF (.opcode ^TypeCheckInstruction check))
                      (str/starts-with? (.asInternalName (.type ^TypeCheckInstruction check))
                                        "raster/fn/IFn__")
                      (#{Opcode/IFEQ Opcode/IFNE} (opcode branch)))
           :let [[start end]
                 (if (= Opcode/IFNE (opcode branch))
                   ;; instanceof; ifne TYPED; boxed …; goto END; TYPED: …
                   [(+ i 2) (target branch)]
                   ;; instanceof; ifeq BOXED; typed …; goto END; BOXED: … END:
                   (let [start (target branch)
                         exit (first (filter #(= Opcode/GOTO (opcode (nth elements %)))
                                             (range (dec start) i -1)))]
                     [start (target (nth elements exit))]))]
           position (range start end)]
       position))))

(defn- loop-report [^bytes class-bytes]
  (let [model ^ClassModel (.parse (ClassFile/of) class-bytes)
        owner (.asInternalName (.thisClass model))
        methods (into {} (map (fn [^MethodModel m] [(.stringValue (.methodName m)) m]))
                      (.methods model))
        code (elements (get methods "compute"))
        [start end] (solver-loop code)
        fallback (guard-fallbacks code)
        executed (for [i (range start (inc end)) :when (not (fallback i))] (nth code i))
        calls (keep invocation executed)
        helpers (distinct (keep #(when (str/starts-with? % (str owner "."))
                                   (subs % (inc (count owner)) (str/index-of % "(")))
                                calls))]
    {:boxing (frequencies (filter boxing calls))
     :fallback-boxing (count (filter boxing (keep #(invocation (nth code %)) fallback)))
     :object-helper-parameters
     (vec (for [helper helpers
                :let [m ^MethodModel (get methods helper)]
                :when m
                :let [parameters (.parameterList (.methodTypeSymbol m))]
                :when (some #(= "Ljava/lang/Object;" (.descriptorString ^java.lang.constant.ClassDesc %))
                            parameters)]
            helper))}))

(deftest the-solver-loop-calls-no-boxing-scalar-operation
  (let [_ (jvm/compile-aot #'fx/solve)
        diagnostics (:raster.compiler/compiled-diagnostics (meta #'fx/solve))
        {:keys [boxing fallback-boxing object-helper-parameters]}
        (loop-report (:statics-bytes diagnostics))]
    (testing "every Fn call keeps its boxed IFn.invoke fallback beside the typed call"
      (is (= 7 fallback-boxing)))
    (is (empty? object-helper-parameters))
    ;; Remaining site, reported in the C2 slice 3 review: the reduce! result bound to
    ;; `err` is a loop* result. Normal-return cannot prove a loop result present, so
    ;; the closure gives its binder an Object carrier: one box and one unbox per step.
    (is (= {"java/lang/Double.valueOf(D)Ljava/lang/Double;" 1
            "java/lang/Number.doubleValue()D" 1}
           boxing))))
