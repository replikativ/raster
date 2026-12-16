(ns raster.compiler.backend.jvm.float-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.backend.jvm.bytecode :as bc])
  (:import [java.lang.classfile ClassFile Instruction]
           [java.lang.classfile.instruction InvokeInstruction]))

(r/deftm affine [a :- Float x :- Float b :- Float] :- Float
  (n/+ (n/* a x) b))

(r/deftm reduce-sum [xs :- (Array float) a :- Float] :- Float
  (loop [i 0 acc a]
    (if (< i (alength xs))
      (recur (inc i) (n/+ acc (aget xs i))) acc)))

(r/deftm dot [xs :- (Array float) ys :- (Array float) a :- Float] :- Float
  (loop [i 0 acc a]
    (if (< i (alength xs))
      (recur (inc i) (n/+ acc (n/* (aget xs i) (aget ys i)))) acc)))

(r/deftm mixed [x :- Float y :- Double] :- Double (n/+ x y))

(defn- inspect-body [v body]
  (let [m (meta (r/resolve-deftm-var v))
        c (bc/compile-deftm-method! "raster.compiled.FloatProbe" "probe" (::r/deftm-params m)
                                     (::r/deftm-tags m) (::r/return-tag m) body (:ns m))
        instructions (for [method (.methods (.parse (ClassFile/of) ^bytes (:bytes c)))
                           :when (.isPresent (.code method))
                           ins (.elementList (.get (.code method)))
                           :when (instance? Instruction ins)] ins)
        method-name (fn [ins]
                      (when (instance? InvokeInstruction ins)
                        (.stringValue (.name ^InvokeInstruction ins))))]
    {:method (:method c)
     :run (fn [args] (.invoke ^java.lang.reflect.Method (:method c) nil (object-array args)))
     :opcodes (frequencies (map #(str (.opcode ^Instruction %)) instructions))
     :float-unboxes (count (for [[call cast unbox] (partition 3 1 instructions)
                                :when (and (= "invk" (method-name call))
                                           (= "CHECKCAST" (str (.opcode ^Instruction cast)))
                                           (= "floatValue" (method-name unbox)))]
                            call))
     :typed-calls (mapv #(.stringValue (.type ^InvokeInstruction %))
                        (filter #(= "invk" (method-name %)) instructions))}))

(defn inspect [v]
  (inspect-body v (r/ensure-walked-body! v)))

(deftest float-arithmetic-at-each-step
  ;; 4097² is 16785409. Binary32 rounds the product down before
  ;; cancellation. Fusing the two operations or widening both gives 1.
  (doseq [[v args ops] [[#'affine (mapv float [4097 4097 -16785408]) ["FMUL" "FADD"]]
                        [#'reduce-sum [(float-array [16777216 1 -16777216]) (float 0)]
                         ["FALOAD" "FADD"]]
                        [#'dot [(float-array [4097]) (float-array [4097]) (float -16785408)]
                         ["FALOAD" "FMUL" "FADD"]]]]
    (let [ordinary (apply v args)
          {:keys [run opcodes]} (inspect v)]
      (doseq [value [ordinary (run args)]]
        (is (instance? Float value))
        (is (= 0 (Float/floatToRawIntBits value))))
      (is (every? opcodes ops) (str v))
      (is (not-any? opcodes ["F2D" "DADD" "DMUL"]) (str v)))))

(deftest intentional-widening
  (let [args [(float 16777216) 1.0]
        expected (apply mixed args)
        {:keys [run opcodes]} (inspect #'mixed)]
    (is (= 16777217.0 expected (run args)))
    (is (instance? Double (run args)))
    (is (contains? opcodes "F2D"))))

(deftest live-float-callers-follow-same-signature-redefinition
  (let [scope (create-ns (gensym "raster.float.redefinition."))]
    (try
      (binding [*ns* scope]
        (refer 'clojure.core)
        (eval '(raster.core/deftm leaf [x :- Float] :- Float (raster.numeric/* x x)))
        (eval '(raster.core/deftm scalar [x :- Float] :- Float (leaf x)))
        (eval '(raster.core/deftm store [xs :- (Array float) x :- Float] :- Float
                 (let [_ (clojure.core/aset xs 0 (leaf x))]
                   (clojure.core/aget xs 0))))
        (let [scalar-var (ns-resolve scope 'scalar)
              scalar (:run (inspect scalar-var))
              ;; Reuse the typed call in the AOT pipeline's direct store
              ;; shape. Source walking may insert an extra float cast.
              call (last (r/ensure-walked-body! scalar-var))
              compile-store (fn [value]
                              (inspect-body (ns-resolve scope 'store)
                                            (list (list 'let* ['_ (list 'clojure.core/aset 'xs 0 value)]
                                                        '(clojure.core/aget xs 0)))))
              emitted (compile-store call)
              store (:run emitted)
              xs (float-array 1)
              check (fn [expected]
                      (is (= expected (scalar [(float 3)])))
                      (is (= expected (store [xs (float 3)])))
                      (is (= expected (aget xs 0))))]
          (is (some #{"(F)Ljava/lang/Object;"} (:typed-calls emitted)))
          (check (float 9))
          (eval '(raster.core/deftm leaf [x :- Float] :- Float (raster.numeric/+ x x)))
          (check (float 6))
          ;; A replacement typed receiver can return any Object. A primitive
          ;; array write currently observes Number.floatValue on that Object.
          (let [source (r/resolve-deftm-var (ns-resolve scope 'leaf))
                impl (ns-resolve scope (symbol (str (:name (meta source)) "-impl")))
                invoke #(store [xs (float 3)])
                returns (fn [value] (reify raster.fn.IFn__float (invk [_ _] value)))
                conversions (atom 0)
                custom (proxy [Number] []
                         (floatValue [] (swap! conversions inc) (float -0.0)))]
            (with-redefs-fn {impl (returns (double 7))}
              #(is (= (float 7) (invoke) (aget xs 0))))
            (with-redefs-fn {impl (returns custom)}
              #(is (= Integer/MIN_VALUE (Float/floatToRawIntBits (invoke)))))
            (is (= 1 @conversions))
            ;; The inner conversion can replace the root, but the outer
            ;; receiver was already selected before evaluating the operand.
            (let [nested (:run (compile-store (list (first call) (second call) call)))
                  switch (proxy [Number] []
                           (floatValue []
                             (alter-var-root impl (constantly (returns (double 13))))
                             (float 4)))]
              (with-redefs-fn {impl (returns switch)}
                #(do (is (= (float 4) (nested [xs (float 3)])))
                     (is (= (float 13) (nested [xs (float 3)]))))))
            ;; A bad receiver cast happens before the argument write. Null
            ;; passes the cast, evaluates the operand, then fails on invocation.
            (let [write-arg (:run (compile-store
                                   (list (first call) (second call)
                                         '(clojure.core/aset xs 0 x))))]
              (doseq [[root error expected] [[(Object.) ClassCastException 11]
                                             [nil NullPointerException 3]]]
                (aset xs 0 (float 11))
                (with-redefs-fn {impl root}
                  #(is (= error
                          (try (write-arg [xs (float 3)]) nil
                               (catch java.lang.reflect.InvocationTargetException e
                                 (class (.getCause e)))))))
                (is (= (float expected) (aget xs 0)))))
            (doseq [[root failure] [[(returns nil) NullPointerException]
                                    [(returns :invalid) ClassCastException]
                                    [(Object.) ClassCastException]
                                    [nil NullPointerException]]]
              (aset xs 0 (float 11))
              (with-redefs-fn {impl root}
                #(is (= failure
                        (try (invoke) nil
                             (catch java.lang.reflect.InvocationTargetException e
                               (class (.getCause e)))))))
              (is (= (float 11) (aget xs 0)))
              (is (= (float 6) (invoke)))))
          (check (float 6))))
      (finally (remove-ns (ns-name scope))))))

(deftest direct-float-recurrences-use-the-selected-slot
  (doseq [v [#'reduce-sum #'dot]]
    (let [{:keys [typed-calls opcodes float-unboxes]} (inspect v)]
      (is (seq typed-calls))
      (is (every? #{"(FF)Ljava/lang/Object;"} typed-calls))
      (is (= (count typed-calls) float-unboxes))
      (is (not-any? opcodes ["F2D" "D2F"])))))
