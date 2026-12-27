(ns raster.compiler.passes.scalar.inline-test
  "Scalar inliner contracts: call-by-value argument substitution, inlinability,
   `.invk` inlining, let flattening, parallel spine exposure and late dispatch
   resolution. AD application expansion is covered by `raster.ad.inline-test`."
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk]
            [raster.par]
            [raster.numeric]
            [raster.arrays]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.inline.callee :as callee]
            [raster.compiler.passes.scalar.inline.dispatch :as dispatch]
            [raster.compiler.passes.scalar.inline.invk :as invk]
            [raster.compiler.passes.scalar.effects :as effects]))

(deftest anf-bindings-carry-existing-result-types-without-reinference
  (let [result (with-meta 'rhs {:raster.type/tag 'doubles})
        effect (with-meta 'effect {:raster.effect/effectful true})
        source (with-meta (list 'let* (with-meta [effect result] {:bindings-marker :kept}) result)
                 {:source-marker :kept})
        flattened (invk/flatten-nested-lets source)
        binder (first (second flattened))]
    (is (= source flattened) "metadata-only propagation must survive structural equality")
    (is (= 'doubles (:raster.type/tag (meta binder))))
    (is (:raster.effect/effectful (meta binder)))
    (is (= {:source-marker :kept} (meta flattened)))
    (is (= {:bindings-marker :kept} (meta (second flattened))))
    (is (nil? (:tag (meta binder))) "compiler type evidence is not a JVM primitive hint")
    (let [already-typed (with-meta 'value {:raster.type/tag 'double})
          init (with-meta 'input {:raster.type/tag 'float})
          form (invk/flatten-nested-lets (list 'let* [already-typed init] already-typed))]
      (is (= 'double (:raster.type/tag (meta (first (second form)))))))
    (let [form (invk/flatten-nested-lets '(let* [unknown (unregistered-call)] unknown))]
      (is (nil? (:raster.type/tag (meta (first (second form)))))))))

(deftest sequential-wrapper-normalization-preserves-order-and-hygiene
  (doseq [source ['(let* [x 7 result (let* [x (+ x 1)] x)] result)
                  '(let* [result (let* [x 7] x) x 11] [result x])
                  '(let* [result (do (record! :prefix)
                                    (let* [x (record! :body)] x)
                                    (record! :suffix))] result)]]
    (let [normalized (invk/flatten-nested-lets source)
          run (fn [expression]
                (let [trace (atom [])
                      f (eval (list 'fn '[record!] expression))
                      value (f (fn [event] (swap! trace conj event) event))]
                  [value @trace]))]
      (is (= (run source) (run normalized)))))
  (doseq [opaque ['(f (record! :first) (let* [x (record! :second)] x))
                  '[(record! :first) (let* [x (record! :second)] x)]
                  '(if c (let* [x 1] x) 0)
                  '(loop* [i 0] (let* [x i] x))
                  '(fn* [a] (let* [x a] x))]]
    (let [source (list 'let* ['result opaque] 'result)]
      (is (= source (invk/flatten-nested-lets source))))))

(defn- run-normalization [source]
  (let [trace (atom [])
        callee (atom (fn [& arguments] [:original arguments]))
        record! (fn [event] (swap! trace conj event) event)
        replace-callee! (fn []
                          (swap! trace conj :replacement)
                          (reset! callee (fn [& arguments] [:replacement arguments]))
                          2)
        execute (eval (list 'fn '[record! callee replace-callee!] source))]
    (try {:value (execute record! callee replace-callee!) :trace @trace}
         (catch Throwable error {:error (class error) :trace @trace}))))

(deftest default-wrapper-normalization-preserves-operand-and-callee-order
  (doseq [source
          ['(let* [answer [(record! :first) (let* [value (record! :second)] 2)]] answer)
           '(let* [answer (vector (record! :first) (let* [value (record! :second)] 2))] answer)
           '(let* [answer (@callee 1 (let* [value (replace-callee!)] value))] answer)
           '(let* [answer (do (record! :first)
                             (let* [value (record! :second)] value)
                             (record! :third))] answer)]]
    (is (= (run-normalization source)
           (run-normalization (invk/flatten-nested-lets source)))))
  (let [source '(let* [answer [(record! :first) (let* [value (record! :second)] 2)]] answer)
        result (run-normalization (invk/flatten-nested-lets source))]
    (is (= {:value [:first 2] :trace [:first :second]} result)))
  (let [source '(let* [answer (@callee 1 (let* [value (replace-callee!)] value))] answer)
        result (run-normalization (invk/flatten-nested-lets source))]
    (is (= {:value [:original '(1 2)] :trace [:replacement]} result))))

(deftest default-wrapper-normalization-preserves-first-failure-and-formal-conversion
  (doseq [source
          ['(let* [answer [(throw (IllegalStateException. "first"))
                          (let* [value (record! :second)] value)]] answer)
           '(let* [answer (vector (aget (double-array 0) 0)
                                 (let* [value (record! :second)] value))] answer)
           ;; The ^long hint selects the primitive formal. Its implicit
           ;; unboxing must fail BEFORE the second argument's lexical region.
           '(let* [answer (Math/addExact ^long (identity nil)
                                        (let* [value (record! :second)] (long 1)))] answer)]]
    (let [original (run-normalization source)
          actual (run-normalization (invk/flatten-nested-lets source))]
      (is (class? (:error original)))
      (is (empty? (:trace original)))
      (is (= original actual)))))

(deftest pure-unary-spines-expose-the-parallel-leaf-once
  (let [leaf '(raster.par/reduce acc 0.0 i 3 (+ acc (double i)))
        wrapper (with-meta (list 'Math/sqrt (list 'double leaf)) {:source-marker :kept})
        source (list 'let* ['value wrapper] 'value)
        exposed (invk/expose-parallel-unary-spines source #{})
        initializer (nth (second exposed) 1)
        reference (eval (list 'fn [] source))
        transformed (eval (list 'fn [] exposed))]
    (is (= 'let* (first initializer)))
    (is (= leaf (nth (second initializer) 1)))
    (is (= (reference) (transformed)))
    (is (= {:source-marker :kept} (meta (last initializer)))))
  (let [leaf (with-meta '(raster.par/reduce acc (float 0.0) i 1 (float i))
               {:tag 'float :raster.type/tag 'float})
        wrapper (with-meta (list '.invk 'raster.numeric/sqrt_m_float-impl leaf)
                  {:raster.op/original 'raster.numeric/sqrt :raster.type/tag 'float})
        exposed (invk/expose-parallel-unary-spines (list 'let* ['value wrapper] 'value) #{})
        initializer (nth (second exposed) 1)
        binder (first (second initializer))
        result (last initializer)]
    (is (= 'float (:raster.type/tag (meta binder))))
    (is (nil? (:tag (meta binder))) "do not introduce a JVM primitive let hint")
    (is (= '.invk (first result)))
    (is (= 'raster.numeric/sqrt_m_float-impl (second result)))
    (is (= (meta wrapper) (meta result)))))

(deftest unary-exposure-stops-at-unproved-calls-and-scopes
  (let [leaf '(raster.par/reduce acc 0.0 i 3 (+ acc (double i)))
        retained (with-meta (list '.invk 'raster.numeric/sqrt_m_float-impl leaf)
                   {:raster.op/original 'raster.numeric/sqrt})
        lexical (vary-meta retained assoc :raster.op/lexical-callee true)]
    (doseq [[initializer locals]
            [[(list '+ '(record! :first) leaf) #{}]
             [(list 'double (list 'if 'condition leaf 0.0)) #{}]
             [(list 'double (list 'let* ['local leaf] 'local)) #{}]
             [(list 'double [leaf]) #{}]
             [(list 'unregistered-helper leaf) #{}]
             [(list 'double leaf) #{'double}]
             [retained #{'raster.numeric/sqrt_m_float-impl}]
             [lexical #{}]
             [(list '.invk 'raster.numeric/sqrt_m_float-impl leaf) #{}]]]
      (let [source (list 'let* ['result initializer] 'result)]
        (is (= source (invk/expose-parallel-unary-spines source locals)))))
    (let [source (list 'let* ['double '(fn* [x] x)
                            'result (list 'double leaf)] 'result)]
      (is (= source (invk/expose-parallel-unary-spines source #{}))))))

(deftest unary-exposure-requires-purity-and-keeps-checked-wrapper-order
  (let [leaf '(raster.par/reduce acc 0.0 i 3 (+ acc (double i)))
        wrapper (list 'int leaf)
        source (list 'let* ['value wrapper] 'value)]
    (with-redefs [effects/analyze-effect (constantly :io)]
      (is (= source (invk/expose-parallel-unary-spines source #{}))))
    (let [exposed (invk/expose-parallel-unary-spines source #{})
          initializer (nth (second exposed) 1)
          [result parallel] (second initializer)]
      (is (= leaf parallel))
      (is (= (list 'int result) (last initializer)))
      (is (= 1 (count (filter #(= leaf %) (tree-seq coll? seq exposed)))))
      (is (= ((eval (list 'fn [] source))) ((eval (list 'fn [] exposed))))))))

(deftest lifted-arguments-retain-source-types-not-formal-consumer-types
  (doseq [[argument environment] [['(float (aget a 0)) {'a 'doubles}]
                                 ['(clojure.core/aget a 0) {'a 'floats}]]]
    (let [bindings (atom [])
          substitution (#'callee/argument-substitution
                        ['x] [argument] ['double] environment #(swap! bindings conj %))
          id (get substitution 'x)]
      (is (= 'float (:raster.type/tag (meta id))))
      (is (= [[id argument]] @bindings)))))

(deftest checked-constant-evidence-avoids-unnecessary-argument-bindings
  (doseq [argument ['(float 0.0) '(float 1.0) '(long 4)]]
    (is (false? (#'callee/needs-arg-lift? argument))))
  (doseq [argument ['(int 4294967296) '(float (observe!))]]
    (is (#'callee/needs-arg-lift? argument))))

(deftest leaf-bodies-are-inlinable
  (doseq [body ['x 'java.lang.Float/NEGATIVE_INFINITY 42 1.5 nil true]]
    (is (#'callee/inlinable-body? body))))

(deftest lifted-tail-effect-retains-the-statement-binder-contract
  (let [result (:form (#'inline/inline-one-pass
                       '(let* [] (raster.par/map-void! i n nil))))
        binder (first (second result))]
    (is (:raster.effect/effectful (meta binder)))
    (is (= 'raster.par/map-void! (-> result second second first)))))

(deftest inlining-preserves-unused-checked-arguments
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [_] {:params ['x] :tags ['int] :walked-body [42]})}
    (fn []
      (let [inlined (#'invk/inline-invk '(.invk example/constant (int 4294967296)))]
        (is (thrown? ArithmeticException (eval inlined))
            "an unused checked argument still throws before entering the callee"))
      (let [inlined (#'invk/inline-invk
                    '(.invk example/constant (int (do (swap! calls inc) 3))))]
        (is (= [42 1] (eval (list 'let ['calls '(atom 0)]
                                 [inlined '(deref calls)]))))))))

(deftest direct-inline-arity-is-checked-before-substitution
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [_] {:params ['x] :tags ['long] :walked-body [42]})}
    (fn []
      (doseq [call ['(.invk example/constant)
                   '(.invk example/constant 1 (swap! calls inc))]]
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Arity mismatch"
                             (#'invk/inline-invk call)))))))

(deftest unused-collection-arguments-still-evaluate-their-elements
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [_] {:params ['x] :walked-body [42]})}
    (fn []
      (doseq [argument ['[(swap! calls inc)] '{:key (swap! calls inc)}
                       '#{(swap! calls inc)}]]
        (let [inlined (#'invk/inline-invk (list '.invk 'example/constant argument))]
          (is (= [42 1] (eval (list 'let ['calls '(atom 0)]
                                   [inlined '(deref calls)])))))))))

(deftest local-function-inlining-preserves-call-by-value
  (doseq [body [nil false 42 '(+ x x)]
          argument ['(int (do (swap! calls inc) 3))]]
    (let [source (list 'let* ['f (list 'ftm ['x] body)
                             'result (list 'f argument)] 'result)
          inlined (:form (#'inline/inline-one-pass source))
          ;; The local function declaration remains for later DCE; use a host fn
          ;; solely to execute this intermediate compiler form.
          executable (clojure.walk/postwalk
                      #(if (and (seq? %) (= 'ftm (first %)))
                         (cons 'fn (rest %)) %) inlined)]
      (is (= [(if (seq? body) 6 body) 1]
             (eval (list 'let ['calls '(atom 0)] [executable '(deref calls)])))))))

(deftest binding-inline-accepts-constant-leaves
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [& _] {:params ['x] :tags ['long] :walked-body [42]})}
    (fn []
      (let [inlined (:form (#'inline/inline-one-pass
                           '(let* [result (example/constant (int 4294967296))] result)))]
        (is (thrown? ArithmeticException (eval inlined)))))))

(deftest nested-argument-calls-are-expanded-before-lifting
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [_] {:params ['x] :tags ['long] :walked-body ['x]})}
    (fn []
      (let [inlined (#'invk/inline-invk
                    '(.invk example/identity (.invk example/identity (+ 1 2))))]
        (is (not-any? #(and (seq? %) (= '.invk (first %)))
                      (tree-seq coll? seq inlined)))
        (is (= 3 (eval inlined)))))))

(deftest inlining-visits-the-operands-of-an-atomic-store
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [_] {:params ['x] :tags ['long] :walked-body ['x]})}
    (fn []
      (is (= '(raster.par/atomic-add! counts slot (int 1))
             (#'invk/inline-invk
              '(raster.par/atomic-add! counts (.invk example/identity slot) (int 1))))))))

(deftest inlining-visits-loop-initializers-without-changing-binders
  (with-redefs-fn {#'callee/try-resolve-deftm
                  (fn [_] {:params ['x] :tags ['long] :walked-body ['x]})}
    (fn []
      (let [inlined (#'invk/inline-invk
                    '(loop* [i 0 acc (.invk example/identity (long (+ i 2)))]
                       (if (< i 3) (recur (inc i) (+ acc i)) acc)))]
        (is (= ['i 'acc] (vec (take-nth 2 (second inlined)))))
        (is (not-any? #(and (seq? %) (= '.invk (first %)))
                      (tree-seq coll? seq inlined)))
        (is (= 5 (eval inlined)))))))

(deftest late-dispatch-resolution-preserves-segmented-fold-schedule-requests
  (let [request {:association :implementation-defined}
        source
        `(let* [effect
                (raster.par/segmented-fold-map!
                 [out] [[row rows]] index width
                 [[sum 0.0 :float width
                   (clojure.core/+ sum (clojure.core/aget values index))
                   ~request]]
                 [(clojure.core/float sum)])]
           effect)
        resolved (dispatch/resolve-generic-deftm-calls source)
        fold (-> resolved second second (nth 5) first)]
    (is (= 6 (count fold)))
    (is (= request (nth fold 5)))))
