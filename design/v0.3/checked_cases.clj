(ns checked-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [raster.core :as r]
            [raster.compiler.core.applicability :as app]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.method-entry :as me]
            [raster.numeric :as n]
            [raster.compiler.core.inference :as inf]))

(load-file "../../design/v0.3/checked_frontend.clj")
(require '[checked-frontend :as b])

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
    (is (= ["int"] (:parameters host))))
  (is (= :host-carrier (:declined (plan #'float-root)))))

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
