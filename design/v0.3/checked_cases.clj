(ns checked-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [raster.core :as r]
            [raster.compiler.core.applicability :as app]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.types :as types]
            [raster.numeric :as n]
            [raster.math :as math]
            [raster.compiler.core.inference :as inf]))

(load-file "../../design/v0.3/checked_frontend.clj")
(require '[checked-frontend :as b])

(r/deftm read-at [xs :- (Array double) i :- Long] :- Double
  (aget xs i))
(r/deftm explicit-index [xs :- (Array double) i :- Long] :- Double
  (aget xs (int i)))
(r/deftm write-read [xs :- (Array double) ys :- (Array double) i :- Long v :- Double] :- Double
  (do (aset xs i v) (aget ys i)))
(r/deftm written [xs :- (Array double) i :- Long v :- Double] :- (Array double)
  (do (aset xs i v) xs))
(r/deftm copied [xs :- (Array double) i :- Long] :- (Array double)
  (java.util.Arrays/copyOf xs (int i)))
(r/deftm size-of [xs :- (Array double)] :- Long (long (alength xs)))
(r/deftm choose-array [flag :- Boolean xs :- (Array double) ys :- (Array double)] :- (Array double)
  (if flag xs ys))
(r/deftm allocate [i :- Long] :- (Array double) (double-array i))
(r/deftm float-result [x :- Double] :- Float x)
(r/deftm widen-call [x :- Double] :- Double (let [y (float-result x)] y))
(r/deftm choose-call [flag :- Boolean x :- Double] :- Double
  (if flag (float-result x) (float-result (Math/abs x))))
(r/deftm log-result [x :- Float] :- Float (Math/log (double x)))
(r/deftm float-sign [x :- Float] :- Float (Math/signum (float x)))
(r/deftm int-abs [x :- Integer] :- Integer (Math/abs x))
(r/deftm checked-int [x :- Long] :- Integer (int x))
(r/deftm int-float [x :- Integer] :- Float (float x))
(r/deftm implicit-int [x :- Long] :- Integer (Integer/reverse x))
(r/deftm float-root [x :- Float] :- Float (float (Math/sqrt (double x))))
(r/deftm sine [x :- Double] :- Double (StrictMath/sin x))
(r/deftm hyp [x :- Double y :- Double] :- Double (StrictMath/hypot y x))
(r/deftm overloaded [x :- Double] :- Double (StrictMath/abs x))
(r/deftm rounded [x :- Double] :- Long (Math/round x))
(r/deftm magnitude [x :- Long] :- Long (Math/abs x))
(r/deftm converted-root [x :- Long] :- Double (Math/sqrt (double x)))
(r/deftm stepped [x :- Long] :- Long (Math/abs (inc x)))
(r/deftm cube [x :- Double] :- Double
  (let [y (n/* x x) z (n/* y x)] z))
(r/deftm shadow [x :- Double] :- Double
  (let [x (n/* x x)] (let [x (n/+ x 1.25)] x)))
(r/deftm long-sum [x :- Long y :- Long] :- Long (n/+ x y))
(r/deftm choose [b :- Boolean x :- Double] :- Double
  (if b (n/* x x) (n/+ x 1.0)))
(r/deftm widen [x :- Long] :- Double x)
(r/deftm constant [x :- Double] :- Double 1)
(r/deftm converted [x :- Double] :- Long x)
(r/deftm mixed [b :- Boolean x :- Double] :- Double (if b x 4))
(r/deftm identity-double [x :- Double] :- Double x)
(r/deftm counted [x :- Long] :- Long
  (loop [i 0 acc x] (if (< i x) (recur (inc i) (n/+ acc x)) acc)))
(r/deftm increment-leaf [x :- Long] :- Long (inc x))
(r/deftm guarded-call [flag :- Boolean x :- Long] :- Long
  (if flag (increment-leaf (inc x)) x))
(r/deftm count-call [x :- Long] :- Long (counted x))
(r/deftm rotate [x :- Long y :- Long limit :- Long] :- Long
  (loop [i 0 a x b y]
    (if (< i limit) (recur (inc i) b a) a)))
(r/deftm nested [x :- Long limit :- Long] :- Long
  (loop [i x j (inc i)]
    (if (< i limit)
      (recur (inc i) i)
      (loop [k x acc j]
        (if (< k i) (recur (inc k) (inc acc)) acc)))))
(r/deftm unused-carry [x :- Long limit :- Long] :- Long
  (loop [i 0 a x]
    (if (< i limit) (recur (inc i) (inc a)) x)))
(r/deftm branch-arg [x :- Long y :- Long] :- Long
  (n/+ (if (< x y) x y) x))
(r/deftm loop-arg [x :- Long y :- Long] :- Long
  (n/+ (loop [i x] (if (< i y) (recur (inc i)) i)) y))
(r/deftm carry-branch [x :- Long y :- Long] :- Long
  (loop [i x] (if (< i y) (recur (if (< x i) y (inc i))) i)))
(r/deftm branch-local [flag :- Boolean x :- Long] :- Double
  (let [v (if flag (inc x) x)] (n/+ v 0)))
(r/deftm nested-value [x :- Long y :- Long] :- Long
  (let [start (if (< x y) x y)]
    (n/+ (if (< start y)
           (loop [i start] (if (< i y) (recur (inc i)) i))
           (inc start))
         (if (< y x) y x))))
(r/deftm host-branch [x :- Long y :- Long] :- Long
  (inc (if (< x y) y x)))
(r/deftm discard [x :- Long] :- Long (do (n/+ x 1) x))
(r/deftm captured [x :- Double] :- Double ((fn [y] (n/+ y x)) x))
(r/deftm wide [x :- Double] :- Double
  (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x
    (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x
      (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x x))))))))))))))))))))))
(defn backing [v] (r/resolve-deftm-var v))
(defn plan [v] (b/prepare (backing v)))
(defn failure [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest differential
  (doseq [[v inputs] [[#'constant [[0.0]]]
                      [#'widen [[0] [9007199254740993] [Long/MAX_VALUE]]]
                      [#'mixed [[true -0.0] [false 1.0]]]
                      [#'overloaded [[-0.0] [-1.0] [Double/NaN]]]
                      [#'rounded [[0.5] [-1.5] [Double/NaN] [Double/POSITIVE_INFINITY]]]
                      [#'magnitude [[Long/MIN_VALUE] [-3] [0]]]
                      [#'converted-root [[-1] [0] [9007199254740993]]]
                      [#'stepped [[-3] [1]]]
                      [#'float-root [[(float -0.0)] [(float 2)] [(float -1)]]]
                      [#'float-sign [[(float -0.0)] [(float 2)] [Float/NaN] [Float/NEGATIVE_INFINITY]]]
                      [#'int-abs [[(int -7)] [Integer/MIN_VALUE]]]
                      [#'checked-int [[(long Integer/MIN_VALUE)] [(long Integer/MAX_VALUE)]]]
                      [#'int-float [[(int 16777217)] [Integer/MAX_VALUE]]]
                      [#'sine [[-0.0] [1.0] [Double/NaN] [Double/POSITIVE_INFINITY]]]
                      [#'hyp [[-2.0 4.0] [0.0 -0.0]]]
                      [#'cube [[2.5] [-0.0] [Double/NaN]]]
                      [#'shadow [[-1.0] [3.0]]]
                      [#'rotate [[3 7 0] [3 7 1] [3 7 2] [3 7 10001]]]
                      [#'nested [[3 0] [0 4] [-1 1]]]
                      [#'branch-arg [[1 4] [4 1] [-1 -1]]]
                      [#'nested-value [[1 5] [5 1] [1 1]]]
                      [#'loop-arg [[4 1] [1 4] [0 10001]]]
                      [#'carry-branch [[0 8] [4 4] [3 2]]]
                      [#'branch-local [[true 2] [false 3] [false Long/MAX_VALUE]]]
                      [#'counted [[0] [-2] [3] [1000]]]
                      [#'long-sum [[3 5] [0 -7]]]
                      [#'choose [[true 4.0] [false 4.0]]]
                      [#'wide [[2.0]]]]]
    (let [{:keys [reference jvm] :as p} (plan v)]
      (is (fn? jvm) (str v " " (:declined p)))
      (when jvm
        (doseq [args inputs]
          (let [a (apply jvm args) b (apply reference args) c (apply v args)]
            (is (java.util.Objects/equals c a))
            (is (java.util.Objects/equals c b))))))))

(defn reshuffle [x y] (throw (AssertionError. "invoked original Var")))
(alter-meta! #'reshuffle assoc :inline (fn [x y] (list 'StrictMath/atan2 y x)))
(defn repeat-first [x y] (throw (AssertionError. "invoked original Var")))
(alter-meta! #'repeat-first assoc :inline (fn [x _] (list 'StrictMath/atan2 x x)))

(deftest expansion-order
  (binding [*ns* (the-ns 'checked-cases)]
    (require 'clojure.core.typed)
    (eval '(clojure.core.typed/ann reshuffle [Double Double :-> Double]))
    (eval '(clojure.core.typed/ann repeat-first [Double Double :-> Double]))
    (doseq [[body ids answer] [['(reshuffle x y) [1 0] (StrictMath/atan2 2.0 1.0)]
                               ['(repeat-first x y) [0 0] (StrictMath/atan2 1.0 1.0)]]]
      (let [r (inf/check-method-form 'test '[x y] '[Double Double] [body] *ns*)]
        (is (empty? (:type-errors r)))
        (is (nil? (:ex r)))
        (is (some? (:checked-ast r)))
        (when (:checked-ast r)
          (let [program (b/import-region (:checked-ast r))]
            (is (= ids (:arguments (first (vals (:sites program))))))
            (is (= answer ((b/emit-jvm (b/specialize program)) 1.0 2.0)))))))))

(deftest host-conversion-boundaries
  (let [{:keys [reference jvm]} (plan #'checked-int)]
    (doseq [f [checked-int reference jvm]]
      (is (thrown? ArithmeticException (f (inc (long Integer/MAX_VALUE)))))))
  ;; Analyzer-selected parameters cannot supply missing operand evidence.
  (let [{:keys [declined host]} (plan #'implicit-int)]
    (is (= :static-signature declined))
    (is (= ["long"] (:operands host)))
    (is (= ["int"] (:parameters host)))))

(defn runners [v]
  (let [{:keys [jvm reference declined]} (plan v)]
    (is (fn? jvm) (str v " " declined))
    (if jvm [v reference jvm] [v])))

(deftest array-identity-and-order
  (doseq [f (runners #'write-read)]
    (let [a (double-array [1.0]) b (double-array [2.0])]
      (is (= 2.0 (f a b 0 3.0)))
      (is (= 3.0 (aget a 0)))
      (is (= 4.0 (f a a 0 4.0)))
      (is (thrown? ArrayIndexOutOfBoundsException (f a (double-array 0) 0 5.0)))
      (is (= 5.0 (aget a 0)))))
  (doseq [f (runners #'written)]
    (let [a (double-array 1)]
      (is (identical? a (f a 0 3.0)))
      (is (= 3.0 (aget a 0)))))
  (doseq [f (runners #'copied)]
    (let [a (double-array [4.0]) b (f a 1)]
      (is (not (identical? a b)))
      (is (= [4.0] (vec b)))
      (aset ^doubles b 0 5.0)
      (is (= 4.0 (aget a 0)))))
  (doseq [f (runners #'choose-array)]
    (let [a (double-array 0) b (double-array 0)]
      (is (identical? a (f true a b)))
      (is (identical? b (f false a b))))))

(deftest array-evidence
  (doseq [f (runners #'size-of)]
    (is (= 0 (f (double-array 0))))
    (is (= 2 (f (double-array 2)))))
  (doseq [f (runners #'read-at)]
    (is (thrown? ArrayIndexOutOfBoundsException (f (double-array 1) -1))))
  (let [{:keys [program jvm]} (plan #'read-at)
        cast (first (filter #(= "intCast" (some-> % :method .getName)) (vals (:sites program))))]
    (is (some? cast))
    (is (nil? (get-in program [:tags (:result cast)])))
    (is (= :host-carrier (failure #(b/specialize (assoc-in program [:tags (:result cast)] 'long)))))
    (is (= :argument-class (failure #(jvm (float-array 1) 0))))
    (is (= :argument-class (failure #(jvm nil 0)))))
  (is (= :static-signature (:declined (plan #'allocate)))))

(deftest array-guards-precede-effects
  (let [{:keys [jvm reference]} (plan #'write-read)
        a (double-array [1.0])]
    (doseq [f [reference jvm] other [nil (float-array 1) (object-array 1)]]
      (is (= :argument-class (failure #(f a other 0 3.0))))
      (is (= [1.0] (vec a))))))

(deftest inline-checked-calls
  (doseq [[caller callee copies inputs]
          [[#'widen-call #'float-result 1 [[16777217.0] [-0.0] [Double/MAX_VALUE] [Double/NaN]]]
           [#'choose-call #'float-result 2 [[true -16777217.0] [false -16777217.0]]]
           [#'count-call #'counted 1 [[0] [4] [1000]]]]]
    (let [v (backing callee)
          {:keys [reference jvm lowered declined]} (b/prepare-inline (backing caller) v)]
      (is (fn? jvm) (str caller " " declined))
      (when jvm
        (is (= copies (count (filter :guard (vals (:sites lowered))))))
        (doseq [args inputs]
          (let [expected (apply caller args)]
            (is (java.util.Objects/equals expected (apply reference args)))
            (is (java.util.Objects/equals expected (apply jvm args)))))
        (is (= :stale-callee (with-redefs-fn {v identity}
                               #(failure (fn [] (apply jvm (first inputs)))))))))))

(deftest inline-guard-order
  (let [v (backing #'increment-leaf)
        caller (backing #'guarded-call)
        {:keys [jvm declined]} (b/prepare-inline caller v)]
    (is (= :inline-miss (:declined (b/prepare-inline caller (backing #'counted)))))
    (is (fn? jvm) (str declined))
    (when jvm
      (is (= 3 (jvm true 1)))
      (with-redefs-fn {v identity}
        (fn []
          (is (= 1 (jvm false 1)))
          (is (thrown? ArithmeticException (jvm true Long/MAX_VALUE)))
          (is (= :stale-callee (failure #(jvm true 1)))))))))

(deftest ieee-result-conversion
  (let [{:keys [program reference jvm]} (plan #'float-result)]
    (is (= [['double 'float]] (vec (keep :conversion (vals (:sites program))))))
    (doseq [x [0.0 -0.0 16777217.0 16777219.0 Double/MIN_VALUE Double/MAX_VALUE
               Double/NEGATIVE_INFINITY Double/POSITIVE_INFINITY Double/NaN]
            run [reference jvm float-result]]
      (is (java.util.Objects/equals (unchecked-float x) (run x)))))
  (doseq [run (runners #'log-result)]
    (is (java.util.Objects/equals Float/NEGATIVE_INFINITY (run (float 0.0))))))

(deftest floating-narrowing-contracts
  ;; D2F in the current backend and checked RT.floatCast differ at infinity.
  (doseq [[v x legacy] [[#'math/log (float 0.0) Float/NEGATIVE_INFINITY]
                        [#'math/sqrt Float/POSITIVE_INFINITY Float/POSITIVE_INFINITY]]]
    (let [{:keys [ns name]} (meta v)
          method (ns-resolve ns (types/mangle name '[float]))
          {:keys [reference jvm]} (b/prepare method)]
      (is (= '[float] (::r/deftm-tags (meta method))))
      (is (= legacy (method x)))
      (doseq [f [reference jvm]]
        (is (thrown? IllegalArgumentException (f x)))))))

(deftest index-narrowing-contracts
  (let [wrap 4294967296
        a (double-array [1.0])]
    (doseq [f (concat (runners #'read-at) (runners #'explicit-index)
                      [(fn [^doubles arr ^long i] (aget arr i))])]
      (is (thrown? ArithmeticException (f a wrap))))
    (doseq [f (conj (runners #'written)
                    (fn [^doubles arr ^long i x] (aset arr i (double x))))]
      (is (thrown? ArithmeticException (f a wrap 3.0)))
      (is (= [1.0] (vec a))))))

(deftest host-validation
  (let [ast (b/checked (backing #'sine))
        path [:methods 0 :body :ret]]
    (is (= :descriptor (failure #(b/import-region (assoc-in ast (conj path :validated?) false)))))
    (is (= :static-signature (failure #(b/import-region (assoc-in ast (into path [:args 0 :tag]) Long/TYPE)))))
    (is (= :static-signature (failure #(b/import-region (assoc-in ast (into path [:args 0 :o-tag]) Long/TYPE)))))
    (is (= :static-signature (failure #(b/import-region (assoc-in ast (conj path :method) 'absent)))))))

(deftest return-conversion
  (let [{:keys [program jvm]} (plan #'mixed)]
    (is (= [['long 'double]] (vec (keep :conversion (vals (:sites program))))))
    (is (= 0 (count (get-in program [:region :body :exit 2 :bindings]))))
    (when jvm
      (with-redefs [raster.types.promote/type-tag (constantly nil)]
        (is (= 2.0 (jvm true 2.0)))
        (is (= :stale-conversion (failure #(jvm false 2.0))))))))

(deftest boundaries
  (doseq [v [#'converted]]
    (is (= :return-carrier (:declined (plan v))) (str v)))
  (doseq [v [#'captured]]
    (is (:declined (plan v)) (str v)))
  (let [v (backing #'identity-double) p (b/prepare v)]
    (doseq [run [(:reference p) (:jvm p)]]
      (is (= :argument-class (failure #(run 2))))
      (is (= :argument-class (failure #(run))))
      (is (= :stale-source (with-redefs-fn {v identity} #(failure (fn [] (run 1.0))))))))
  (let [p (plan #'shadow)]
    (is (= :stale (with-redefs [n/+ (fn [& _] -1.0)] (failure #((:jvm p) 1.0)))))))

(deftest checked-loop-boundaries
  (let [v (backing #'rotate)
        ast (b/checked v)
        program (b/import-region ast)
        loop-path [:methods 0 :body :ret]
        recur-path (into loop-path [:body :ret :then])
        slots (get-in program [:region :body :exit 1])]
    (is (= :recur-target
           (failure #(b/import-region (assoc-in ast (conj recur-path :loop-id)
                                                (get-in ast [:methods 0 :loop-id]))))))
    (is (= :loop-carrier
           (failure #(b/verify-abi (assoc-in program [:tags (first slots)] 'double) (meta v)))))
    (is (= :recur-carrier
           (failure #(b/verify-abi
                      (assoc-in program [:region :body :exit 3 :exit 2 :exit 1 0]
                                (get-in program [:region :body :exit 3 :exit 1]))
                      (meta v)))))))

(deftest expression-boundaries
  (let [v (backing #'branch-arg)
        program (b/import-region (b/checked v))
        id (ffirst (get-in program [:region :body :bindings]))]
    (doseq [bad [nil 'double]]
      (is (= :join-carrier
             (failure #(b/verify-abi (assoc-in program [:tags id] bad) (meta v)))))))
  (is (= :join-carrier (:declined (plan #'host-branch))))
  (let [{:keys [jvm reference]} (plan #'branch-local)]
    (doseq [run [jvm reference branch-local]]
      (is (thrown? ArithmeticException (run true Long/MAX_VALUE))))))

(deftest strict-loop
  (let [{:keys [jvm reference]} (plan #'unused-carry)]
    (is (fn? jvm))
    (when jvm
      (doseq [run [jvm reference unused-carry]]
        (is (= Long/MAX_VALUE (run Long/MAX_VALUE 0)))
        (is (thrown? ArithmeticException (run (dec Long/MAX_VALUE) 2)))))))

(deftest nested-overflow
  (let [p (plan #'stepped)]
    (doseq [f [(:reference p) (:jvm p) stepped]]
      (is (thrown? ArithmeticException (f Long/MAX_VALUE))))))

(deftest strictness
  (let [p (plan #'discard)]
    (is (:jvm p))
    (doseq [f [(:reference p) (:jvm p) discard]]
      (is (thrown? ArithmeticException (f Long/MAX_VALUE))))))

(r/defabstract Logical)

(deftest guard-obeys-runtime-priority
  (let [registry (atom {Long #{Logical}})
        broad (binding [*ns* (the-ns 'checked-cases)]
                (dispatch/make-method-entry '[Logical Logical] (constantly :broad)))
        exact (dispatch/make-method-entry '[long long] +)
        table (atom {2 (app/index-methods [broad exact])})
        dynamic (dispatch/make-dispatch-fn 'probe table false)
        linked (#'b/link {:args (:tags exact) :entry exact :table table
                          :owner (me/var-snapshot #'n/+) :subtypes @registry})]
    (with-redefs [app/subtype-registry registry dispatch/subtype-registry registry]
      (is (= 3 (dynamic 1 2) (linked 1 2)))
      (swap! table assoc-in [2 1 :target-fn] -)
      (is (= -1 (dynamic 1 2)))
      (is (= :runtime-selection (failure #(linked 1 2)))))))

(deftest lexical-evidence
  (let [ast (b/checked (backing #'shadow))]
    (is (= [[1 [:call :site-1 [0 0]]] [2 [:const 1.25]] [3 [:call :site-3 [1 2]]]]
           (get-in (b/import-region ast) [:region :body :bindings])))
    (is (= :unbound
           (failure #(b/import-region (assoc-in ast [:methods 0 :params 0 :atom] (atom {}))))))))

(let [{:keys [fail error]} (run-tests 'checked-cases)]
  (shutdown-agents)
  (when (pos? (+ fail error)) (System/exit 1)))
