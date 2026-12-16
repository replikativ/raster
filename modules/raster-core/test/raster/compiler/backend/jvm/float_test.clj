(ns raster.compiler.backend.jvm.float-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.backend.jvm.bytecode :as bc])
  (:import [java.lang.classfile ClassFile Instruction]
           [java.lang.classfile.instruction InvokeDynamicInstruction]))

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
                           :when (instance? Instruction ins)] ins)]
    {:method (:method c)
     :run (fn [args] (.invoke ^java.lang.reflect.Method (:method c) nil (object-array args)))
     :opcodes (frequencies (map #(str (.opcode ^Instruction %)) instructions))
     :dynamic (mapv #(.stringValue (.type ^InvokeDynamicInstruction %))
                    (filter #(instance? InvokeDynamicInstruction %) instructions))}))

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
              body (list (list 'let* ['_ (list 'clojure.core/aset 'xs 0 call)]
                               '(clojure.core/aget xs 0)))
              store (:run (inspect-body (ns-resolve scope 'store) body))
              xs (float-array 1)
              check (fn [expected]
                      (is (= expected (scalar [(float 3)])))
                      (is (= expected (store [xs (float 3)])))
                      (is (= expected (aget xs 0))))]
          (check (float 9))
          (eval '(raster.core/deftm leaf [x :- Float] :- Float (raster.numeric/+ x x)))
          (check (float 6))
          ;; A replacement typed receiver can return any Object. A primitive
          ;; array write currently observes Number.floatValue on that Object.
          (let [source (r/resolve-deftm-var (ns-resolve scope 'leaf))
                impl (ns-resolve scope (symbol (str (:name (meta source)) "-impl")))
                replacement (reify raster.fn.IFn__float (invk [_ _] (double 7)))]
            (with-redefs-fn {impl replacement}
              #(is (= (float 7) (store [xs (float 3)]) (aget xs 0)))))
          (check (float 6))))
      (finally (remove-ns (ns-name scope))))))
