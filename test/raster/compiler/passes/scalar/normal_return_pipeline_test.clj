(ns raster.compiler.passes.scalar.normal-return-pipeline-test
  "Normal-return presence against the checked scalar lowerer and through the
   compiled JVM and native routes."
  (:require [clojure.test :refer [deftest is use-fixtures]]
            [raster.core :as core :refer [deftm]]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.method-entry :as method-entry]
            [raster.compiler.core.inference :as inference]
            [raster.compiler.passes.parallel.scalar-expression-body :as scalar-body]
            [raster.compiler.passes.scalar.normal-return :as normal]
            [raster.compiler.passes.scalar.local-products :as products]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.pipeline :as pipeline]))

(use-fixtures :each
  (fn [test!]
    (binding [method-entry/*emission-inputs* (atom {:static [] :values []})]
      (test!))))

(deftm effectful-allocation [counter :- (Array long) n :- Long] :- (Array double)
  (let [out (clojure.core/double-array n)]
    (aset counter 0 (inc (aget counter 0)))
    out))

(defn- selected-call [v args]
  (let [m (meta v) operation (symbol (str (:ns m)) (str (:name m)))
        entry (first (get (core/methods-of v) (count args)))
        name (types/mangle (:name m) (:tags entry))]
    (with-meta (list* '.invk (symbol (str (:mangled-ns entry)) (str name "-impl")) args)
      {:raster.op/original operation})))

(deftest selected-scalar-presence-is-owned-and-does-not-bypass-definition-checks
  (let [operation 'raster.numeric/sqrt
        signature (inference/registered-call-signature operation '[double])
        implementation (symbol (str (:mangled-sym signature) "-impl"))
        call (with-meta (list '.invk implementation 'x) {:raster.op/original operation})
        definition (method-entry/selected-definition operation implementation 1)
        source (:source-var definition) saved @source
        inputs (atom {:static [] :values []})]
    (is (some? definition))
    (is (nil? (scalar-body/checked-primitive-result call {'x :double}))
        "known operands must not bypass the selected producer's definition")
    (binding [method-entry/*emission-inputs* nil]
      (is (nil? (scalar-body/checked-selected-primitive-result call))))
    (binding [method-entry/*emission-inputs* inputs]
      (is (= {:type :double} (scalar-body/checked-selected-primitive-result call))))
    (is (contains? (:definition-proofs @inputs) source))
    (try
      (alter-var-root source (constantly (fn [_] nil)))
      (binding [method-entry/*emission-inputs* (atom {:static [] :values []})]
        (is (nil? (scalar-body/checked-selected-primitive-result call))))
      (is (= :stale-definition-proof-input
             (try (method-entry/assert-definition-inputs-current! @inputs) nil
                  (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))
      (finally (alter-var-root source (constantly saved))))))

(deftm throwing-array [n :- Long] :- (Array double)
  (if (< n 0)
    (throw (ex-info "negative test input" {:n n}))
    (clojure.core/double-array n)))

(deftm throwing-array-guard [n :- Long] :- Long
  (let [out (throwing-array n)] (if (clojure.core/nil? out) 1 2)))

(deftest selected-throwing-producers-must-retain-the-original-call
  (let [call (selected-call #'throwing-array '[n])
        compiled (jvm/compile-aot #'throwing-array-guard :dtype :double)]
    (is (= :present (normal/presence call)))
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"negative test input"
                         (throwing-array-guard -1)))
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"negative test input" (compiled -1)))
    (is (= 2 (throwing-array-guard 0) (compiled 0)))))

(deftm allocation-guard [n :- Long] :- Long
  (let [out (clojure.core/double-array n)]
    (if (clojure.core/nil? out) 1 2)))

(deftm effectful-allocation-guard [counter :- (Array long) n :- Long] :- Long
  (let [out (effectful-allocation counter n)]
    (if (clojure.core/nil? out) 1 2)))

(deftest native-return-presence-retains-effects-and-changed-inputs
  (let [compiled (pipeline/compile-aot #'effectful-allocation-guard :target :c :dtype :double)
        reference (long-array [0]) actual (long-array [0])]
    (try
      (doseq [n [0 3 1]]
        (is (= 2 (effectful-allocation-guard reference n) (compiled actual n)))
        (is (= (vec reference) (vec actual))))
      (is (= [3] (vec actual)))
      (finally
        (when (instance? java.lang.AutoCloseable compiled)
          (.close ^java.lang.AutoCloseable compiled))))))

(deftest folding-presence-must-preserve-failing-allocation
  (let [source '(let* [out (clojure.core/double-array -1)]
                 (if (clojure.core/nil? out) 1 2))
        lowered (products/lower-local-products source)
        error-class (fn [f] (try (f) nil (catch Throwable e (class e))))]
    (is (= (second source) (second lowered)))
    (is (= NegativeArraySizeException
           (error-class #(eval source)) (error-class #(eval lowered))
           (error-class #(allocation-guard -1))))
    (doseq [compile [#(jvm/compile-aot #'allocation-guard :dtype :double)
                     #(pipeline/compile-aot #'allocation-guard :target :c :dtype :double)]]
      (let [compiled (compile)]
        (try
          (is (= NegativeArraySizeException (error-class #(compiled -1))))
          (is (= 2 (allocation-guard 0) (compiled 0)))
          (finally
            (when (instance? java.lang.AutoCloseable compiled)
              (.close ^java.lang.AutoCloseable compiled))))))))
