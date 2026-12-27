(ns raster.compiler.core.generic-function-test
  "What a call reaches when the methods, the implementations or the function
  object of a generic change."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.arrays :as arrays]
            [raster.core :as r :refer [deftm]]
            [raster.numeric :as n]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.typed-program :as typed-program]))

(def ^:private here (the-ns 'raster.compiler.core.generic-function-test))

(defn- define! [& forms] (binding [*ns* here] (run! eval forms)))

(defn- entry [v tags]
  (some #(when (= tags (:tags %)) %)
        (get @(:raster.core/dispatch-table (meta v)) (count tags))))

(defn- refusal [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (ex-message e))))

(defn- traced [f]
  (let [result (volatile! nil)]
    (with-out-str (binding [dispatch/*trace-dispatch* true] (vreset! result (f))))
    @result))

;; --- one call path -------------------------------------------------

(deftm same [x :- Double] :- Double x)
(deftm plus-three [x :- Double] :- Double (n/+ x 3.0))
(deftm relay [x :- Double] :- Double (same x))
(deftm template-first (All [T] [xs :- (Array T)] :- T (arrays/aget xs 0)))
(deftm own-target [x :- Long] :- Long 9)

(deftest a-warm-call-runs-what-a-cold-call-runs
  (dotimes [_ 3] (same 1.0) (plus-three 1.0) (relay 1.0) (template-first (float-array [1])))
  (testing "the root of an implementation Var changes"
    (with-redefs-fn {(ns-resolve here 'same_m_double-impl) @(ns-resolve here 'plus-three_m_double-impl)}
      #(is (= [4.0 4.0 4.0] [(same 1.0) (traced (fn [] (same 1.0))) (relay 1.0)])))
    (with-redefs-fn {(ns-resolve here 'template-first_m_floats-impl) (constantly 7)}
      #(is (= [7 7] [(template-first (float-array [1])) (traced (fn [] (template-first (float-array [1]))))])))
    (is (= [1.0 1.0] [(same 1.0) (template-first (float-array [1]))])))
  (testing "an entry with its own typed target"
    (dispatch/register-method! (constantly 8) 'own-target '[long] here (constantly 10) nil (constantly 12))
    (is (= [12 12 12] [(own-target 3) (own-target 3) (traced #(own-target 3))]))))

;; --- comparison chains ---------------------------------------------

(deftm near [x :- Long y :- Long] :- Object (if (= x y) :same (< x y)))
(dispatch/set-variadic! #'near :chain)

(deftest a-chain-needs-boolean-links
  (is (= [true false] [(near 1 2 3) (near 2 1 1)]))
  (doseq [args [[1 1 2] [1 2 2] [1 2 3 3]]]
    (is (re-find #"near.*Combine binary comparisons" (str (refusal #(apply near args)))) (pr-str args))))

;; --- specializations by element class ------------------------------

(deftm arities [xs :- (Array Object)] :- Long 1)
(deftm arities [xs :- (Array Object) y :- Long] :- Long 2)
(deftm revised [xs :- (Array Object)] :- Long 1)
(deftm overtaken [xs :- (Array Object)] :- Long 1)
(deftm helper [x :- Long] :- Long 1)
(deftm helped [xs :- (Array Object)] :- Long (helper 5))
(deftm inner [xs :- (Array Object)] (count xs))
(deftm outer [xs :- (Array Object)] (inner xs))
(deftm sum-heads [xs :- (Array Object) ys :- (Array Object)] :- Object
  (n/+ (arrays/aget xs 0) (arrays/aget ys 0)))
(deftm sum-two [xs :- (Array Object)] :- Object (n/+ (arrays/aget xs 0) (arrays/aget xs 1)))
(deftm halve [xs :- (Array Object)] :- Object (n/quot 1 (arrays/aget xs 0)))

(defn- compile-now [task] (task) nil)

(deftest a-specialization-belongs-to-one-definition-and-signature
  (let [xs (object-array [1])]
    (with-redefs [clojure.core/future-call compile-now]
      (testing "arity" (is (= [1 1 2 2 1] [(arities xs) (arities xs) (arities xs 1) (arities xs 1) (arities xs)])))
      (testing "redefinition"
        (is (= [1 1] [(revised xs) (revised xs)]))
        (define! '(raster.core/deftm revised [xs :- (Array Object)] :- Long 2))
        (is (= [2 2 2] [(revised xs) (revised xs) (revised xs)])))
      (testing "redefinition of a called generic"
        (is (= [1 1] [(helped xs) (helped xs)]))
        (define! '(raster.core/deftm helper [x :- Long] :- Long 2))
        (is (= [2 2 2] [(helped xs) (helped xs) (helped xs)]))
        (is (= [1 1] [(outer xs) (outer xs)]))
        (define! '(raster.core/deftm inner [xs :- (Array Object)] :second))
        (is (= [:second :second] [(outer xs) (outer xs)])))
      (testing "arguments with different element classes"
        (dotimes [_ 3]
          (is (= 3.0 (sum-heads (object-array [1]) (object-array [2.0])))))
        (dotimes [_ 3]
          (is (= 3 (sum-heads (object-array [1]) (object-array [2]))))))
      (testing "an array with several element classes"
        (dotimes [_ 3] (is (= 3.5 (sum-two (object-array [1 2.5])))))
        (is (= [3 3] (repeatedly 2 #(sum-two (object-array [1 2])))))
        (is (= 3.5 (sum-two (object-array [1 2.5])))))
      (testing "an exception of the body"
        (dotimes [_ 3] (is (thrown? ArithmeticException (halve (object-array [0])))))))
    (testing "a compile that a redefinition overtakes"
      (let [tasks (atom [])]
        (with-redefs [clojure.core/future-call (fn [task] (swap! tasks conj task) nil)]
          (is (= 1 (overtaken xs)))
          (define! '(raster.core/deftm overtaken [xs :- (Array Object)] :- Long 2))
          (is (= 2 (overtaken xs)))
          (run! compile-now (rseq @tasks))
          (is (= 2 (count @tasks)))
          (is (= [2 2] [(overtaken xs) (overtaken xs)])))))))

;; --- nil -----------------------------------------------------------

(deftm nullable [x :- java.lang.Double] :- Boolean (nil? x))
(deftm required [x :- Double] :- Boolean (nil? x))

(deftest nil-is-a-value-of-a-reference-parameter
  (dotimes [_ 2]
    (is (= [true false] [(nullable nil) (nullable 1.0)]))
    (is (false? (required 1.0)))
    (is (refusal #(required nil)))))

;; --- the function object -------------------------------------------

(deftm wide [a :- Long b :- Long c :- Long d :- Long e :- Long f :- Long g :- Long
             h :- Long i :- Long j :- Long k :- Long l :- Long m :- Long o :- Long
             p :- Long q :- Long s :- Long t :- Long u :- Long v :- Long w :- Long] :- Long
  (n/- w a))

(deftest a-direct-call-takes-more-than-twenty-arguments
  (is (= 231 (n/+ 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21)))
  (is (= 253 (n/+ 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22)))
  (is (true? (n/< 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21)))
  (is (false? (n/< 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 20)))
  (is (= 20 (wide 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21))))

(deftm twice [f :- (Fn [Double Double] Double) x :- Double] :- Double (f x x))
(deftm late [x :- Double y :- Double] :- Double (n/- x y))

(deftest metadata-keeps-the-function
  (let [plus (with-meta n/+ {:x 1}) again (vary-meta plus assoc :y 2)]
    (is (= [nil {:x 1} {:x 1 :y 2}] (map meta [n/+ plus again])))
    (is (nil? (meta (with-meta plus nil))))
    (doseq [f [plus again]]
      (is (= [4.0 3 6] [(twice f 2.0) (f 1 2) (f 1 2 3)]))
      (is (and (ifn? f) (fn? f) (instance? java.util.Comparator f)))))
  (is (= [1 2 3] (sort (with-meta n/< {:x 1}) [3 1 2])))
  (testing "a copy made before the first compile"
    (let [f (with-meta late {})]
      (is (= [0.0 0.0] [(twice f 2.0) (twice late 2.0)]))
      (is (= 0.0 (twice f 2.0))))))

(deftm negate [x :- Boolean] :- Boolean (not x))
(deftm call-boolean [f :- (Fn [Boolean] Boolean) x :- Boolean] :- Boolean (f x))
(deftm byte-id [x :- Byte] :- Object x)
(deftm call-byte [f :- (Fn [Byte] Object) x :- Byte] :- Object (f x))
(deftm size [xs :- (Array Object)] :- Long (alength xs))
(deftm call-objects [f :- (Fn [(Array Object)] Long) xs :- (Array Object)] :- Long (f xs))
(deftm flags [xs :- (Array boolean)] :- Long (alength xs))
(deftm call-flags [f :- (Fn [(Array boolean)] Long) xs :- (Array boolean)] :- Long (f xs))

(deftest every-declared-carrier-has-a-typed-bridge
  (is (= [true false] [(call-boolean negate false) (call-boolean negate true)]))
  (is (= 5 (call-byte byte-id (byte 5))))
  (is (= 2 (call-objects size (object-array 2))))
  (is (= 3 (call-flags flags (boolean-array 3)))))

;; --- methods removed, preferred and declared variadic --------------

(deftm head (All [T] [xs :- (Array T)] :- T (arrays/aget xs 0)))
(deftm head [x :- Long] :- Long x)
(r/defabstract Left)
(r/defabstract Right)
(deftm side [x :- Left] :- Long 1)
(deftm side [x :- Right] :- Long 2)
(deftm side (All [T] [xs :- (Array T)] :- T (arrays/aget xs 0)))
(deftype Both [])
(dispatch/register-subtype! Both Left)
(dispatch/register-subtype! Both Right)
(deftm ordered [x :- Long y :- Long] :- Boolean (< x y))
(deftm ordered [x :- Long y :- Long z :- Long] :- Boolean false)
(dispatch/set-variadic! #'ordered :chain)
(deftm checked-removal [x :- Long] :- Long x)
(deftm checked-removal [x :- Double] :- Double x)
(deftm dropped [x :- Double y :- Double] :- Double (n/- x y))
(deftm dropped [x :- Long y :- Long] :- Long (n/- x y))

(defn- result
  "The kind of `form` where x has the annotation `ann`."
  [form ann]
  (:result (typed-program/check-program {:params '[x] :annotations [ann] :body [form] :ns here})))

(deftest a-changed-method-table-keeps-the-generic
  (testing "templates"
    (r/remove-method! #'head '[long])
    (is (= (float 2) (head (float-array [2]))))
    (is (nil? (entry #'head '[long])))
    (let [first-side (side (Both.)) other (if (= 1 first-side) '[Right] '[Left])]
      (r/prefer-method! #'side other (if (= 1 first-side) '[Left] '[Right]))
      (is (= (if (= 1 first-side) 2 1) (side (Both.)) (side (Both.))))
      (is (= (float 2) (side (float-array [2]))))))
  (testing "an arity without methods is open to the variadic declaration"
    (is (false? (ordered 1 2 3)))
    (r/remove-method! #'ordered '[long long long])
    (is (= [true false true] [(ordered 1 2 3) (ordered 1 3 2) (apply ordered (range 5))]))
    (is (= '([arg0 arg1]) (:arglists (meta #'ordered)))))
  (testing "typed interfaces"
    (r/remove-method! #'dropped '[long long])
    (is (= 0.0 (twice dropped 2.0) (twice (with-meta dropped {}) 2.0))))
  (testing "what the checker selects"
    (is (= '[{:tag long} {:tag double}] (map #(result '(checked-removal x) %) '[Long Double])))
    (r/remove-method! #'checked-removal '[double])
    (is (= '[{:tag long} {:unknown :no-method}] (map #(result '(checked-removal x) %) '[Long Double])))))

(deftm reversed [x :- Long y :- Long] :- Boolean (< x y))
(dispatch/set-variadic! #'reversed :chain)

(deftest a-variadic-declaration-belongs-to-its-methods
  (let [saved reversed]
    (is (true? (saved 1 2 3)))
    (r/unregister! #'reversed)
    (define! '(raster.core/deftm reversed [x :- Long y :- Long] :- Boolean (> x y)))
    (doseq [f [saved reversed]]
      (is (true? (f 2 1)))
      (is (re-find #"No matching method" (str (refusal #(f 3 2 1))))))
    (dispatch/set-variadic! #'reversed :chain)
    (is (= [true true] [(saved 3 2 1) (reversed 3 2 1)]))
    (testing "ordinary extension and the first compile keep it"
      (define! '(raster.core/deftm reversed [x :- Double y :- Double] :- Boolean (> x y)))
      (is (= [true true false] [(reversed 3.0 2.0 1.0) (reversed 3 2 1) (saved 3 3 1)])))))

;; --- a method defined in another namespace --------------------------

(deftm extended [x :- Long] :- Long 1)

(deftest an-extension-gets-its-compiled-receiver
  (let [extension (create-ns (gensym "raster.extension."))]
    (try
      (binding [*ns* extension]
        (refer 'clojure.core)
        (eval '(raster.core/deftm raster.compiler.core.generic-function-test/extended
                 [x :- Double] :- Double x)))
      (is (= [1.0 1.0 1] [(extended 1.0) (extended 1.0) (extended 1)]))
      (let [implementation @(ns-resolve extension 'extended_m_double-impl)
            field (.getDeclaredField (class extended)
                                     (some #(when (= "raster.fn.IFn__double" (.getName (.getType %))) (.getName %))
                                           (.getDeclaredFields (class extended))))]
        (is (ifn? implementation))
        (is (identical? implementation (:typed-impl (entry #'extended '[double]))))
        (is (identical? implementation (.get field extended))))
      (finally (r/remove-method! #'extended '[double])
               (remove-ns (ns-name extension))))))

;; --- reloading the dispatcher ---------------------------------------

(deftest called-generics-survive-a-reload-of-dispatch
  (let [warm same]
    (is (= [1.0 4.0] [(warm 1.0) (plus-three 1.0)]))
    (require 'raster.compiler.core.dispatch :reload)
    (is (= [1.0 4.0] [(warm 1.0) (plus-three 1.0)]) "with what they remember")
    (define! '(raster.core/deftm same [x :- Double] :- Double (raster.numeric/* x 2.0)))
    (is (= 2.0 (same 1.0)))
    (define! '(raster.core/deftm same [x :- Double] :- Double x))))
