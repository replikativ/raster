(ns raster.compiler.core.literals-test
  "The literal rule of design/v0.3/numerical-model.md, \"Literals\", in typed
  programs. Converted source is compared as printed, or evaluated by Clojure."
  (:require [clojure.core.typed :as t]
            [clojure.test :refer [are deftest is testing]]
            [clojure.walk :as walk]
            [raster.arrays :as ra]
            [raster.core :as r :refer [broadcast defvalue deftm ftm reduce! scan]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.types.promote :as promote]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.typed-calls :as typed-calls]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]
            [raster.compiler.core.types :as types])
  (:import [clojure.lang ArityException]))

(def ^:private here (ns-name *ns*))

;; ---- converting and showing ----------------------------------------

(defn- shown
  "A form with the carrier of each number that prints like another:
  f0.1, 1i. Names made during conversion are numbered."
  [form]
  (let [names (volatile! {})
        rename #(or (@names %) (get (vswap! names assoc % (symbol (str "$" (count @names)))) %))]
    (walk/postwalk (fn [x]
                     (cond (instance? Float x) (symbol (str "f" x))
                           (instance? Integer x) (symbol (str "i" x))
                           (and (double? x) (= "-0.0" (str x))) (symbol "-0.0")
                           (and (symbol? x) (re-find #"__\d+" (name x))) (rename x)
                           :else x))
                   form)))

(defn- convert
  "A checked method with its converted `:body`."
  [method]
  (let [program (typed-program/check-program method)]
    (assoc program :body (typed-source/source program))))

(defn- convert-in [params ret body]
  (let [{:keys [params annotations]} (types/parse-typed-params params)
        method {:params params :annotations annotations
                :tags (types/extract-tags params annotations) :ret ret :body body :ns here}
        converted (convert method)
        again (convert (assoc method :body (:body converted)))]
    (is (= (shown (:body converted)) (shown (:body again))) "converting twice changes nothing")
    converted))

(defn- source
  "The converted form of a one-form body, or the reasons it is undecided."
  ([params form] (source params nil form))
  ([params ret form]
   (let [{:keys [body undecided]} (convert-in params ret [form])]
     (if (seq undecided) (mapv :reason undecided) (shown (first body))))))

(defn- reported [params form]
  (mapv (juxt :reason :op :operands) (:undecided (convert-in params nil [form]))))

(def ^:private events (atom []))
(defn log! [x] (swap! events conj x) x)

(defn- outcome [params body args]
  (reset! events [])
  (let [result (try (let [v (apply (eval (list* 'fn params body)) args)]
                      (if (some-> v class .isArray) (vec v) v))
                    (catch Throwable e
                      (class (last (take-while some? (iterate ex-cause e))))))]
    [(if (number? result) [(class result) result] result) @events]))

(defn- run
  "The outcome of the converted source: its value or the class of what it
  throws, and what it logged."
  [params form & args]
  (binding [*ns* (the-ns here)]
    (outcome (:params (types/parse-typed-params params))
             (:body (convert-in params nil [form])) args)))

(defn- written
  "The outcome of the source as it is."
  [params form & args]
  (binding [*ns* (the-ns here)]
    (outcome (:params (types/parse-typed-params params)) [form] args)))

(def ^:private x '[x :- Float])
(def ^:private xy '[x :- Float y :- Double])
(def ^:private float-xs '[xs :- (Array float)])

;; ---- the rule ------------------------------------------------------

(deftest what-a-literal-value-is
  (are [form result] (= result (:result (convert-in x nil [form])))
    '(let [a 0.1] a) '{:lit :decimal}
    '(let [a 1 b a] b) '{:lit :integer}
    '(n/+ 1 2) '{:lit :integer}
    '(n/* 1 0.5) '{:lit :decimal}
    '(n/sqrt 2.0) '{:lit :decimal}
    '(if (n/< x 0) 1 2.0) '{:lit :decimal}
    '(loop [a 0.0] (if (n/< a 1.0) (recur (n/+ a 0.1)) a)) '{:lit :decimal}
    '(n/to-float 0.0) '{:tag float}
    '(Math/sqrt 2.0) '{:tag double}
    '(+ 1 2) '{:tag long}
    '(n/* x 2) '{:tag float}
    '(f x) '{:unknown :unresolved}))

(deftest a-literal-takes-the-carrier-it-meets
  (testing "operands, branches, seeds, updates, typed parameters, results"
    (are [params form out] (= out (source params form))
      x '(n/* 0.1 x) '(n/* f0.1 x)
      x '(n/* 2 x) '(n/* f2.0 x)
      x '(if (n/< x 0.1) x 1) '(if (n/< x f0.1) x f1.0)
      '[x :- Float k :- Long] '(loop [i 0 a 0.0] (if (< i k) (recur (inc i) (n/+ a x)) a))
      '(loop* [i 0 a f0.0] (if (< i k) (recur (inc i) (n/+ a x)) a))
      '[f :- (Fn [Float] Float)] '(f 0.1) '(f f0.1)))
  (testing "a parameter that `recur` rebinds, and a field that `set!` writes"
    (is (= '(if (n/< x f1.0) (recur f2.0) x) (source x '(if (n/< x 1) (recur 2) x))))
    (is (= '(set! (.x p) i1) (source '[p :- java.awt.Point] '(set! (.x p) 1)))))
  (is (= 0.1 (source x '0.1)))
  (is (= 'f0.1 (source x 'float '0.1)))
  (is (= '(do (log! 1) f0.1) (source x 'float '(do (log! 1) 0.1)))))

(deftest sharing-changes-nothing
  (is (= '(let* [a 0.1 h a] (n/+ (n/to-double (n/* f0.1 x)) (n/* h y)))
         (source xy '(let [a 0.1 h a] (n/+ (n/to-double (n/* h x)) (n/* h y))))))
  (is (= '(let* [h (n/+ 0.1 0.2)] (n/+ (n/to-double (n/* (raster.numeric/to-float h) x)) (n/* h y)))
         (source xy '(let [h (n/+ 0.1 0.2)] (n/+ (n/to-double (n/* h x)) (n/* h y)))))))

(deftm blend [a :- Float t :- Double b :- Double] :- Double (n/+ (n/* (n/to-double a) t) b))
(deftm only-double [a :- Float t :- Double] :- Double t)
(deftm only-double [a :- Long t :- Double] :- Double t)

(deftest typed-operands-of-different-carriers
  (is (= '(blend x 0.5 y) (source xy '(blend x 0.5 y))))
  (testing "no method at the promoted carrier: the parameter all methods agree on"
    (is (= '(only-double x 0.5) (source x '(only-double x 0.5))))
    (is (= '(only-double x 2.0) (source x '(only-double x 2))))))

(deftest a-decimal-never-takes-an-integer-carrier
  (are [form out] (= out (source '[k :- Long] form))
    '(n/* 0.5 k) '(n/* 0.5 k)
    '(n/max 0.5 k) '(n/max 0.5 (raster.numeric/to-double k))
    '(if (n/> k 0) k 0.5) '(if (n/> k 0) (raster.numeric/to-double k) 0.5)
    '(loop [a k] (if (n/> a 9) a (recur 0.5)))
    '(loop* [a (raster.numeric/to-double k)] (if (n/> a 9.0) a (recur 0.5))))
  (is (= [:decimal-at-integer] (source '[ks :- (Array long)] '(ra/aset ks 0 0.5)))))

(deftest constants-are-checked
  (are [params form out] (= out (source params form))
    x '(n/* x 1e50) [:constant-range]
    x '(n/* x 1e-50) [:constant-range]
    x '(let [a 1e50 b a] (n/* b x)) [:constant-range]
    x '(n/* x 16777217) [:constant-inexact]
    x '(n/* x 16777217.0) '(n/* x f1.6777216E7)
    '[y :- Double] '(n/* y 9007199254740993) [:constant-inexact]
    x '(n/* x ##Inf) '(n/* x fInfinity)
    x '(n/* (n/* 1e20 1e20) x) '(n/* (raster.numeric/to-float (n/* 1e20 1e20)) x)))

(deftest a-comparison-converts-like-any-other-call
  (is (= '(n/< x f0.1) (source x '(n/< x 0.1))))
  (is (= [:constant-inexact] (source x '(n/< x 16777217)))))

(deftest conversion-goes-to-the-number
  (is (= '(n/+ (do (log! 1) f0.1) x) (source x '(n/+ (do (log! 1) 0.1) x))))
  (is (= '(n/+ (let* [a (log! 1)] (if a f0.1 f2.0)) x)
         (source x '(n/+ (let [a (log! 1)] (if a 0.1 2)) x))))
  (is (= '(n/+ (raster.numeric/to-float (n/* 0.1 0.2)) x) (source x '(n/+ (n/* 0.1 0.2) x)))))

(deftest carries
  (testing "the least carrier of all typed parts, in any order"
    (is (= '(loop* [a (raster.numeric/to-double x) k 0] (if (< k 1) (recur y (inc k)) (n/* 0.1 a)))
           (source xy '(loop [a x k 0] (if (< k 1) (recur y (inc k)) (n/* 0.1 a))))))
    (is (= '(loop* [k 0 a (raster.numeric/to-double x)] (if (< k 1) (recur (inc k) y) (n/* 0.1 a)))
           (source xy '(loop [k 0 a x] (if (< k 1) (recur (inc k) y) (n/* 0.1 a)))))))
  (testing "carries that type each other"
    (is (= '(loop* [a f0.0 b f1.0] (if (n/< a b) (recur b (n/* a x)) a))
           (source x '(loop [a 0.0 b 1.0] (if (n/< a b) (recur b (n/* a x)) a))))))
  (testing "a later initial value reads the converted slot"
    (is (= '(loop* [a f0.1 b (n/* a f10.0)] (if (n/< x f0.0) (recur x b) b))
           (source x '(loop [a 0.1 b (n/* a 10.0)] (if (n/< x 0.0) (recur x b) b))))))
  (testing "a constant refused only at the first carrier of an earlier carry"
    (is (= '(loop* [a (raster.numeric/to-double x) b (n/+ 1.6777217E7 a)] (if (n/< a 1.0) (recur y 0.1) b))
           (source xy '(loop [a x b (n/+ 16777217 a)] (if (n/< a 1.0) (recur y 0.1) b))))))
  (testing "a literal carry stays one and is rounded where it is used"
    (is (= '(loop* [i 0 a 0.0] (if (< i 9) (recur (inc i) (n/+ a 0.1))
                                   (n/* (raster.numeric/to-float a) x)))
           (source x '(loop [i 0 a 0.0] (if (< i 9) (recur (inc i) (n/+ a 0.1)) (n/* a x)))))))
  (testing "a decimal and an integer part make it decimal"
    (is (= '(loop* [a 0.0] (if (n/< a 1.0) (recur 0.5) a))
           (source x '(loop [a 0] (if (n/< a 1.0) (recur 0.5) a)))))
    (is (= '(if c 1.0 2.5) (source '[c :- Boolean] '(if c 1 2.5))))))

(deftest more-than-two-operands
  (is (= '(n/+ (n/+ x f0.1) f0.2) (source x '(n/+ x 0.1 0.2))))
  (is (= '(n/+ (raster.numeric/to-float (n/+ 0.1 0.2)) x) (source x '(n/+ 0.1 0.2 x))))
  (is (= '(if (n/< f0.0 x) (n/< x f1.0) false) (source x '(n/< 0 x 1))))
  (is (= '(let* [$0 (n/* x x)] (if (n/< f0.0 $0) (n/< $0 f1.0) false))
         (source x '(n/< 0 (n/* x x) 1)))))

(deftm pick [a :- (Array float) z :- Float] :- Double 1.0)
(deftm pick [a :- (Array float) z :- Double] :- Double 2.0)
(deftm shifted (All [T] [xs :- (Array T) i :- Long d :- T] :- T (n/+ (ra/aget xs i) d)))

(deftest an-array-counts-with-its-elements
  (are [params form out] (= out (source params form))
    '[xs :- (Array float) i :- Long] '(ra/aset xs i 0.1) '(ra/aset xs i f0.1)
    '[xs :- (Array float) i :- Long] '(aset xs i 0.1) '(aset xs i f0.1)
    '[xs :- (Array int) i :- Long] '(ra/aset xs i 1) '(ra/aset xs i i1)
    float-xs '(ra/aget xs 0) '(ra/aget xs 0)
    float-xs '(pick xs 0.1) '(pick xs f0.1)
    float-xs '(shifted xs 0 0.1) '(shifted xs 0 f0.1)
    float-xs '(n/* 0.1 (shifted xs 0 1)) '(n/* f0.1 (shifted xs 0 f1.0))))

(defvalue Pair [a :- Float b :- Double])
(defvalue Counted [n :- Long])

(deftest typed-parameters-of-other-callees
  (are [form out] (= out (source x form))
    '(->Pair 0.1 0.2) '(->Pair f0.1 0.2)
    '(Pair. 0.1 0.2) '(Pair. f0.1 0.2)
    '(new Pair 0.1 0.2) '(new Pair f0.1 0.2)
    '(.-a (->Pair 1e-50 1.0)) [:constant-range]
    '(n/* 0.1 (.-a (->Pair 0.1 1.0))) '(n/* f0.1 (.-a (->Pair f0.1 1.0)))
    '(Math/max x 0.1) '(Math/max x f0.1)
    '(Math/pow x 2) '(Math/pow x 2.0)
    '((ftm [q :- Float] :- Float 0.1) 0.2) '((ftm [q :- Float] :- Float f0.1) f0.2)))

(deftest refused-by-name
  (is (= '[[:no-method raster.numeric/sqrt [:integer]]] (reported x '(n/sqrt 2))))
  (is (some '#{[:no-method raster.numeric/max [double long]]}
            (reported '[xs :- (Array long)] '(reduce! [m 0.0] [xs] (n/max m xs)))))
  (is (= '(reduce! [m 0] [xs] (n/max m xs))
         (source '[xs :- (Array long)] '(reduce! [m 0] [xs] (n/max m xs))))))

(defn untyped [x] x)

(deftest undecided-literals-stay-as-written
  (let [form '(n/* 0.1 (untyped x))
        {:keys [body undecided]} (convert-in x nil [form])]
    (is (= [form] body))
    (is (= '[{:reason :beside-unknown :form (n/* 0.1 (untyped x)) :op raster.numeric/*
              :operands [:decimal :unknown]}]
           undecided)))
  (testing "an untyped function takes a literal as it is"
    (is (= '(untyped 0.1) (source x '(untyped 0.1)))))
  (testing "a type all methods agree on needs no other operand"
    (is (= '(ra/aget (untyped x) 0) (source x '(ra/aget (untyped x) 0))))))

(def third (/ 1.0 3.0))

(deftest a-value-is-not-a-literal-because-it-is-constant
  (is (= '(n/* third x) (source x '(n/* third x))))
  (is (= '{:tag double} (:result (convert-in x nil '[(n/* third x)])))))

(deftest host-arithmetic-keeps-the-operand-carrier
  (are [params form result] (= [result []] ((juxt :result :undecided) (convert-in params nil [form])))
    '[a :- Float b :- Float] '(* a b) '{:tag float}
    '[a :- Float] '(inc (/ a 3)) '{:tag float}
    '[a :- Float k :- Long] '(+ a k) '{:tag double}
    '[a :- Integer b :- Integer] '(+ a b) '{:tag int}
    '[a :- Long b :- Long] '(/ a b) '{:tag double}
    '[a :- Float] '(< 0 a 1) '{:tag boolean})
  (is (= '(+ x f0.1 f2.0) (source x '(+ x 0.1 2))))
  (is (= '(if (< f0.0 x) (< x f1.0) false) (source x '(< 0 x 1))))
  (is (= '(max f0.5 x) (source x '(max 0.5 x))))
  (is (= [:beside-unknown] (source x '(+ 1 (untyped x))))))

(deftest a-host-method-takes-its-operands-as-the-compiler-passes-them
  (are [params form result] (= [result []] ((juxt :result :undecided) (convert-in params nil [form])))
    '[k :- Long] '(unchecked-add-int k 1) '{:tag int}
    '[a :- Float] '(Math/sqrt a) '{:tag double}
    '[a :- Float b :- Double] '(Math/max a b) '{:tag double}
    '[s :- String] '(.length s) '{:tag int}
    '[s :- String] '(.charAt s 0) '{:tag char}
    '[s :- String] '(n/* 2 (count s)) '{:tag long}))

(deftest accumulators-of-a-declared-type
  (is (= '(par/product-reduce! [out] [[s 0.0 :double]] [[j 2]] i 3 [d (n/* f2.0 (ra/aget xs i))]
                               [(raster.numeric/to-double d)] [[l r]] [h (n/* 0.5 r)] [(n/+ l h)] {})
         (source '[xs :- (Array float) out :- (Array double)]
                 '(par/product-reduce! [out] [[s 0 :double]] [[j 2]] i 3 [d (n/* 2 (ra/aget xs i))]
                                       [d] [[l r]] [h (n/* 0.5 r)] [(n/+ l h)] {}))))
  (is (= '(par/segmented-fold-map! [out] [[j 2]] i 3 [[s f0.0 :element 3 (n/+ s (ra/aget xs i))]]
                                   [(n/* f0.5 s)])
         (source '[xs :- (Array float) out :- (Array float)]
                 '(par/segmented-fold-map! [out] [[j 2]] i 3 [[s 0.0 :element 3 (n/+ s (ra/aget xs i))]]
                                           [(n/* 0.5 s)])))))

(deftest a-map-records-the-carrier-of-its-body
  (let [element #(:raster.type/element (meta (first (:body (convert-in %1 nil [%2])))))]
    (are [form carrier] (= carrier (element float-xs form))
      '(broadcast [xs] (n/* xs 0.5)) 'float
      '(broadcast [xs] (n/* (n/to-double xs) 0.5)) 'double
      '(broadcast [xs] 1.0) 'double
      '(scan [a 0.0] [xs] (n/+ a (n/to-double xs))) 'double
      '(par/map [i 3] (n/* 0.5 (ra/aget xs i))) 'float
      '(par/map! xs i 3 float (n/* 0.5 (ra/aget xs i))) 'float))
  (is (= '(scan [a f0.0] [xs] (n/+ a xs)) (source float-xs '(scan [a 0.0] [xs] (n/+ a xs)))))
  (is (= '{:tag doubles}
         (:result (convert-in float-xs nil '[(broadcast [xs] (n/to-double xs))])))))

(deftest the-carriers-are-the-promotion-lattice
  (let [tag (into {} (map (fn [[t c]] [c t])) types/primitive-info)]
    (doseq [a rule/carriers b rule/carriers]
      (is (= (tag (promote/promote-type (types/primitive-info a) (types/primitive-info b)))
             (rule/join-carriers [a b]))))
    (is (= (set rule/carriers)
           (set (filter #(= Double (promote/promote-type (types/primitive-info %) Double))
                        (keys types/primitive-info)))))))

(deftest one-expression
  (is (= '(n/* f0.5 (n/+ a b))
         (shown (first (typed-source/source (typed-program/check-expression '{a float b float}
                                                                         '(n/* 0.5 (n/+ a b)) here)))))))

;; ---- evaluation is kept --------------------------------------------

(def ^:private one (float 1))

(deftest failures-stay
  (are [form] (= [ArithmeticException []] (run x form one))
    '(n/+ (do (n/quot 1 0) 0.1) x)
    '(n/+ (do (n/+ 9223372036854775807 1) 0.1) x)
    '(n/+ 0.5 (n/* 9223372036854775807 2)))
  (is (= [Exception []] (run x '(n/+ (do (throw (Exception. "stop")) 0.1) x) one))))

(deftest writes-stay
  (let [xs (float-array [1])]
    (is (= [[Float (float 2.1)] []]
           (run float-xs '(n/+ (do (ra/aset xs 0 2.0) 0.1) (ra/aget xs 0)) xs)))
    (is (= [2.0] (vec xs)))))

(deftest effects-stay-in-order
  (are [params form args out] (= out (second (apply run params form args)))
    x '(n/+ (do (log! :a) 0.1) (do (log! :b) x)) [one] [:a :b]
    x '(loop [i 0 a 0.0]
         (if (< i 2)
           (recur (inc i) (loop [j 0 b a]
                            (if (< j 1) (recur (inc j) (n/+ b (do (log! i) 0.1))) (n/+ b x))))
           a)) [one] [0 1]
    '[f :- (Fn [Float] Float)] '(f (do (log! :arg) 0.1)) [identity] [:arg]
    x '(n/* x (case (long x) 1 (do (log! :a) 0.1) (do (log! :b) 0.2))) [one] [:a]
    x '(let [t (do (log! :once) 0.1)] (n/+ (n/* t x) (n/* t x))) [one] [:once]
    x '(try (throw (Exception.)) (catch Exception e (log! :c) (n/* 0.1 x))
            (finally (log! (n/* 0.1 x)))) [one] [:c (float 0.1)]
    x '(n/< (do (log! 1) 0) (do (log! 2) x) (do (log! 3) 1)) [one] [1 2 3])
  (testing "a fold evaluates an operand just before the call that uses it"
    (is (= [ArithmeticException [1]]
           (run x '(n/+ (do (log! 1) 9223372036854775807) 1 (do (log! 2) x)) one)))))

(deftest collections-keep-their-evaluations
  (is (= [IllegalArgumentException [:first :second]]
         (run x '{(n/* 0.1 x) (log! :first) (n/* 0.1000000001 x) (log! :second)} one)))
  (is (= [{} []] (run x '{} one)))
  (is (= (range 12)
         (second (run x (apply array-map (mapcat (fn [i] [(list 'do (list 'log! i) (list 'n/* 0.1 'x (double i))) i])
                                                 (range 12))) one))))
  (is (= #{(float 0.1)} (first (run x '#{(n/* 0.1 x)} one)))))

;; ---- scope, arity and expansion ------------------------------------

(deftest names-hide-outer-names
  (is (= [[Double 7.0] []]
         (run '[f :- (Fn [Float] Float)] '((fn f [a b] (if (pos? a) (f 0.0 b) b)) 1.0 7.0) identity)))
  (is (= [[Float (float 0.1)] []] (run x '(let [a 0.1 h a a x] (n/* h a)) one)))
  (are [form out] (= out (source x form))
    '(let [x 0.1] (n/* x 2.0)) '(let* [x 0.1] (n/* x 2.0))
    '(fn [x] (n/* 0.1 x)) [:beside-unknown]))

(deftest malformed-forms-stay-as-written
  (are [params form args] (let [out (apply run params form args)]
                            (and (= out (apply written params form args)) (class? (first out))))
    '[f :- (Fn [Float] Float)] '(f 0.1 (do (log! :extra) 0.2)) [identity]
    x '(loop [a x] (if (pos? a) (recur (n/- a 1.0) (do (log! a) a)) a)) [one]
    x '(let [a 0.1 b] (n/* a x)) [one]
    x '(let* [a 0.1 b] (n/* a x)) [one]
    x '(if x 0.1 x (log! :extra)) [one]
    x '(n/sqrt x 0.1) [one]
    x '(inc x 0.1) [one])
  (is (= '(n/sqrt x 0.1) (source x '(n/sqrt x 0.1))))
  (is (= ArityException
         (first (run '[f :- (Fn [Float] Float)] '(f 0.1 (do (log! :extra) 0.2)) identity)))))

(defmacro lexical [] (if (contains? &env 'a) 1.0 2.0))
(defmacro tick [] (double (count (swap! events conj :expand))))

(deftest macros
  (is (= [[Float (float 1)] []] (run x '(let [a x] (n/* a (lexical))) one)))
  (testing "a loop walked several times expands its macros once"
    (reset! events [])
    (let [method {:params '[x] :annotations '[Float] :tags '[float] :ns here
                  :body '[(loop [i 0 a 0.0] (if (< i 1) (recur (inc i) (n/+ x (tick))) a))]}]
      (is (= '[(loop* [i 0 a f0.0] (if (< i 1) (recur (inc i) (n/+ x f1.0)) a))]
             (shown (:body (convert method)))))
      (is (= [:expand] @events)))))

;; ---- carriers that need the whole form -----------------------------

(def ^:private large (float 16777216))

(deftest every-executable-part-is-converted
  (are [form] (= [Float (float 0)] (first (run x form large)))
    '(n/- (n/+ x 1.0) x)
    '(try (throw (Exception.)) (catch Exception e (n/- (n/+ x 1.0) x)))
    '(letfn [(g [] (n/- (n/+ x 1.0) x))] (g))
    '((fn ([] (n/- (n/+ x 1.0) x)) ([a & more] a)))
    '(.invoke (reify clojure.lang.IFn (invoke [_] (n/- (n/+ x 1.0) x))))
    '(let [a (atom nil)] (try x (finally (reset! a (n/- (n/+ x 1.0) x)))) @a)
    '(first [(n/- (n/+ x 1.0) x)])
    '(:a {:a (n/- (n/+ x 1.0) x)})
    '(locking x (n/- (n/+ x 1.0) x))
    '(binding [*print-length* 1] (n/- (n/+ x 1.0) x))
    '(case 3 (1 2) x (n/- (n/+ x 1.0) x))))

(deftest reviewed-values
  (testing "a carry widened by an update"
    (is (= [[Double 0.1] []]
           (run xy '(loop [a x k 0] (if (< k 1) (recur y (inc k)) (n/* 0.1 a))) one 1.0))))
  (testing "a literal subtraction in double"
    (is (= [[Float (float 1)] []] (run x '(n/* (n/- 16777217.0 16777216.0) x) one))))
  (testing "one name at two carriers"
    (is (= [[Double (+ (double (float 0.1)) 0.1)] []]
           (run xy '(let [a 0.1] (n/+ (n/to-double (n/* a x)) (n/* a y))) one 1.0))))
  (testing "a decimal arm decides how an integer arm is held"
    (is (= [[Float (float (double 4611686293305294849))] []]
           (run '[x :- Float c :- Boolean]
                '(n/* (if c (n/+ 4611686293305294848 1) 0.0) x) one true))))
  (testing "a later seed reads the rounded slot"
    (is (= [[Float (float 0)] []]
           (run xy '(let [r (loop [a 16777217.0 b (n/- a (n/to-double 16777216.0))]
                              (if (n/< x 0.0) (recur x b) b))]
                      (n/* x (n/to-float r)))
                one 2.0))))
  (testing "stores and overloads"
    (is (= [[Double 1.0] []] (run float-xs '(pick xs 0.1) (float-array 1))))
    (is (= [[Float (float 0.1)] []]
           (run '[xs :- (Array float) i :- Long]
                '(do (ra/aset xs i 0.1) (ra/aget xs i)) (float-array 1) 0)))
    (is (= [:constant-range] (source '[xs :- (Array float) i :- Long] '(ra/aset xs i 1e-50)))))
  (testing "a record field"
    (is (= [[Float (float 0.1)] []] (run x '(.-a (->Pair 0.1 1.0)) one))))
  (testing "a comparison at the operand's carrier"
    (is (= [false []] (run x '(n/< x 0.1) (float 0.1)))))
  (testing "an integer product keeps its own overflow"
    (is (= [ArithmeticException []] (run x '(n/+ 0.5 (n/* 3037000500 3037000500)) one)))))

;; ---- forms keep their parts ----------------------------------------

(deftest a-conversion-goes-into-the-tail-of-a-typed-value
  (are [form out] (= out (source '[x :- Float y :- Double k :- Long c :- Boolean] form))
    '(try k (catch Exception e 0.5))
    '(try (raster.numeric/to-double k) (catch Exception e 0.5))
    '(try 0.5 (catch Exception e (log! :caught) k) (finally (log! :end)))
    '(try 0.5 (catch Exception e (log! :caught) (raster.numeric/to-double k)) (finally (log! :end)))
    '(if c (do (log! :a) k) 0.5) '(if c (do (log! :a) (raster.numeric/to-double k)) 0.5)
    '(loop [a 0.1] (if c (recur y) (let [b (log! 1)] x)))
    '(loop* [a 0.1] (if c (recur y) (let* [b (log! 1)] x)))
    '(loop [a y] (if c (recur (loop [b x] (if c (recur b) b))) a))
    '(loop* [a y] (if c (recur (loop* [b x] (if c (recur b) (raster.numeric/to-double b)))) a))
    '(n/max 0.5 (loop [b k] (if c (recur b) b)))
    '(n/max 0.5 (loop* [b k] (if c (recur b) (raster.numeric/to-double b)))))
  (is (= [[Double 1.6777217E7] []]
         (run '[k :- Long] '(try k (catch Exception e 0.5)) 16777217)))
  (is (= [[Double 3.0] [:caught :end]]
         (run '[k :- Long] '(try (if (n/< k 9) (throw (Exception.)) 0.5)
                                 (catch Exception e (log! :caught) k) (finally (log! :end))) 3))))

(deftest a-chain-keeps-its-operands-and-reasons
  (are [form] (= [[:constant-inexact nil [:integer 'float]]] (reported xy form))
    '(< (do (log! :a) x) 16777217 (do (log! :b) y))
    '(n/< (do (log! :a) x) 16777217 (do (log! :b) y))
    '(n/< x 16777217)
    '(n/< 1 x (do (log! :c) 16777217)))
  (doseq [form '[(< (do (log! :a) x) 16777217 (do (log! :b) y)) (n/< (do (log! :a) x) 16777217 (do (log! :b) y))]]
    (is (= form (first (:body (convert-in xy nil [form])))))
    (is (= '{:unknown :refused} (:result (convert-in xy nil [form]))))
    (is (= [true [:a :b]] (run xy form one 1e9))))
  (testing "a link beside an unknown value, by its own operands"
    (is (= '[[:beside-unknown raster.numeric/< [:unknown :integer]]]
           (reported x '(n/< x (untyped x) 1)))))
  (is (= [true [1 2 3]] (run x '(< (do (log! 1) 0) (do (log! 2) x) (do (log! 3) 2)) one))))

(deftest a-form-that-cannot-be-rebuilt-stays
  (are [form failure log]
       (let [out (run x form one)]
         (and (= form (first (:body (convert-in x nil [form]))))
              (= out (written x form one) [failure log])))
    '(.-a (->Pair 0.1 0.2) (log! 3)) IllegalArgumentException [3]
    '(. (->Pair 0.1 0.2) -a (log! 3)) IllegalArgumentException [3]
    '(try 0.0 (finally (log! 2)) (catch Exception e 1.0)) RuntimeException []
    '(try 0.0 (finally (log! 1)) (finally (log! 2))) RuntimeException []
    '(try 0.0 (catch Exception)) IllegalArgumentException []))

(deftest statements-stay-in-order
  (is (= [[Float one] [:a :b :c]] (run x '(do (log! :a) (log! :b) (log! :c) x) one)))
  (is (= '(do (log! :a) (log! :b) x) (source x '(do (log! :a) (log! :b) x)))))

;; ---- carries -------------------------------------------------------

(def ^:private carried '[x :- Float k :- Long c :- Boolean])

(deftest a-carry-has-only-the-parts-of-the-last-walk
  (are [form out] (= out (source carried form))
    '(loop [a 0.0 b 16777216.0] (if c (recur x (n/+ k a)) (n/- (n/+ b 1.0) b)))
    '(loop* [a f0.0 b f1.6777216E7] (if c (recur x (n/+ k a)) (n/- (n/+ b f1.0) b)))
    '(loop [b 16777216.0 a 0.0] (if c (recur (n/+ k a) x) (n/- (n/+ b 1.0) b)))
    '(loop* [b f1.6777216E7 a f0.0] (if c (recur (n/+ k a) x) (n/- (n/+ b f1.0) b)))
    '(loop [a 0.1 b (Math/abs a)] (if c (recur x b) b))
    '(loop* [a f0.1 b (Math/abs a)] (if c (recur x b) b))
    '(loop [a 0.0 b 0.0] (if c (recur (n/+ x b) (n/+ b (Math/abs a))) b))
    '(loop* [a f0.0 b f0.0] (if c (recur (n/+ x b) (n/+ b (Math/abs a))) b)))
  (is (= [[Float (float 0)] []]
         (run carried '(loop [a 0.0 b 16777216.0] (if c (recur x (n/+ k a)) (n/- (n/+ b 1.0) b))) one 1 false)))
  (let [{[map-form] :body :keys [result]}
        (convert-in carried nil '[(par/map [j 2] (loop [a 0.0 b 1.0] (if c (recur x (n/+ k a)) b)))])]
    (is (= '[float {:tag floats}] [(:raster.type/element (meta map-form)) result]))))

(deftm flip [a :- Float] :- Double (n/to-double a))
(deftm flip [a :- Double] :- Float (n/to-float a))

(deftest a-carry-is-as-wide-as-its-widest-part
  (are [form out] (= out (source carried form))
    '(loop [a 0.1] (if c (recur (flip a)) a))
    '(loop* [a 0.1] (if c (recur (raster.numeric/to-double (flip a))) a))
    '(loop [a x] (if c (recur (flip a)) a))
    '(loop* [a (raster.numeric/to-double x)] (if c (recur (raster.numeric/to-double (flip a))) a))
    '(loop [a 0.0 e 0.0] (if c (recur (flip e) (n/+ e (Math/abs a))) a))
    '(loop* [a 0.0 e 0.0] (if c (recur (raster.numeric/to-double (flip e)) (n/+ e (Math/abs a))) a))))

(deftm graded [a :- Float b :- Double] :- Double (n/* (n/to-double a) b))
(deftm graded [a :- Long b :- Double] :- Double (n/* (n/to-double a) b))

(deftest a-literal-has-its-own-carrier-where-no-other-fits
  (are [form out] (= out (source '[x :- Float] form))
    '(graded 1 2) '(graded 1 2.0)
    '(graded 1 2.0) '(graded 1 2.0)
    '(graded 1 0.5) '(graded 1 0.5)))

(deftest a-carry-has-its-type-from-those-that-have-one
  (testing "in any order"
    (are [form out] (= out (source carried form))
      '(loop [i 0 s 0.0 e 0.0] (if (< i k) (recur (inc i) (n/+ s (n/* x (inc i))) (n/+ e (Math/abs s))) e))
      '(loop* [i 0 s f0.0 e f0.0] (if (< i k) (recur (inc i) (n/+ s (n/* x (inc i))) (n/+ e (Math/abs s))) e))
      '(loop [e 0.0 s 0.0 i 0] (if (< i k) (recur (n/+ e (Math/abs s)) (n/+ s (n/* x (inc i))) (inc i)) e))
      '(loop* [e f0.0 s f0.0 i 0] (if (< i k) (recur (n/+ e (Math/abs s)) (n/+ s (n/* x (inc i))) (inc i)) e))
      '(loop [i 0 e 0.0 s 0.0] (if (< i k) (let [j (inc i) h (Math/abs s)] (recur j (n/+ e h) (n/+ s (n/* x j)))) e))
      '(loop* [i 0 e f0.0 s f0.0] (if (< i k) (let* [j (inc i) h (Math/abs s)] (recur j (n/+ e h) (n/+ s (n/* x j)))) e))))
  (testing "a call without a method in one round only"
    (is (= '{:tag double} (:result (convert-in '[x :- Float y :- Double c :- Boolean] nil
                                               '[(loop [a x b y] (if c (recur b (n/max a b)) a))]))))))

(deftest a-refused-part-leaves-the-loop-without-a-kind
  (are [form] (= [[:constant-range] {:unknown :refused}]
                 ((juxt (comp (partial mapv :reason) :undecided) :result) (convert-in carried nil [form])))
    '(loop [a 1e50] (if c (recur x) a))
    '(loop [a x] (if c (recur 1e-50) a))
    '(par/reduce a 1e50 j 2 (n/+ a x))))

;; ---- a kind needs evidence -----------------------------------------

(deftm hide [a :- Float] (n/to-double a))
(deftm hide (All [T] [a :- T] :- T a))
(deftm same-type (All [T] [a :- T b :- T] :- T a))
(deftm two-types (All [T U] [xs :- (Array T) ys :- (Array U) a :- T b :- U] :- T a))
(deftm applied (All [T] [f :- (Fn [T] T) a :- T] :- T (f a)))
(deftm mixed [a :- Long b :- Float] :- Float b)
(deftm mixed [a :- Double b :- Double] :- Double b)
(deftm alike [a :- Long b :- Long] :- Boolean (n/== a b))
(deftm alike [a :- Number b :- Number] :- Boolean false)

(deftest dispatch-selects-the-one-method
  (testing "a method without a declared result hides a template that has one"
    (is (= '[[:beside-unknown raster.numeric/+ [:decimal :unknown]]] (reported x '(n/+ 0.1 (hide x)))))
    (is (= '{:unknown :undeclared} (:result (convert-in x nil '[(hide x)]))))
    (is (= [[Double 1.1] []] (run x '(n/+ 0.1 (hide x)) one))))
  (testing "the template takes what the method does not"
    (is (= '(n/+ 0.1 (hide y)) (source xy '(n/+ 0.1 (hide y)))))
    (is (= '{:tag double} (:result (convert-in xy nil '[(hide y)])))))
  (testing "a template that no operands fit is no method"
    (is (= '[[:no-method raster.compiler.core.literals-test/same-type [float double]]]
           (reported xy '(same-type x y))))
    (is (= '(same-type x f0.1) (source xy '(same-type x 0.1)))))
  (testing "a method for numbers in general declares its result too"
    (is (= '{:tag boolean} (:result (convert-in xy nil '[(alike x y)]))))
    (is (= '(alike x y) (source xy '(alike x y)))))
  (testing "every variable by itself"
    (is (= '(two-types xs ys f0.1 0.2)
           (source '[xs :- (Array float) ys :- (Array double)] '(two-types xs ys 0.1 0.2))))
    (is (= '(two-types xs ys 0.1 f0.2)
           (source '[ys :- (Array float) xs :- (Array double)] '(two-types xs ys 0.1 0.2)))))
  (testing "a variable that a function tells"
    (is (= '(applied (ftm [q :- Float] :- Float q) f0.1)
           (source x '(applied (ftm [q :- Float] :- Float q) 0.1)))))
  (testing "a decimal beside an integer before the parameter all methods share"
    (is (= '(mixed (raster.numeric/to-double k) 0.1) (source '[k :- Long] '(mixed k 0.1))))
    (is (= '(mixed k f2.0) (source '[k :- Long] '(mixed k 2))))))

(deftest a-key-is-read-where-the-type-declares-it
  (let [pair '(->Pair 0.1 0.2)]
    (are [form out] (= out (:result (convert-in x nil [form])))
      (list :a pair) '{:tag float}
      (list :b pair 1.0) '{:tag double}
      (list :other/a pair 2.0) '{:unknown :key}
      (list :c pair 2.0) '{:unknown :key}
      '(:x (java.awt.Point.)) '{:unknown :key}))
  (testing "with a default as an `if`, since a value of a class may be nil"
    (let [r '[r :- Pair y :- Double o :- Object]]
      (are [form out] (= out (:result (convert-in r nil [form])))
        '(:a r 1.0) '{:tag float}
        '(:b r y) '{:tag double}
        '(:a r y) '{:unknown :branches}
        '(:a r nil) '{:unknown :branches}
        '(:a r o) '{:unknown :undeclared})
      (is (= '(n/+ (:a r f1.0) f0.1) (source r '(n/+ (:a r 1.0) 0.1))))
      (is (= [[Float (float (+ one (float 0.1)))] []] (run '[r :- Pair] '(n/+ (:a r 1.0) 0.1) nil)))
      (is (= [:constant-range] (source r '(:a r 1e50)))))
    (testing "and a decimal one does not fit a field of integers, which stays as it is"
      (let [counted '[o :- Counted]]
        (is (= [:decimal-at-integer] (source counted '(:n o 0.5))))
        (is (= {:unknown :decimal-at-integer} (:result (convert-in counted nil ['(:n o 0.5)]))))
        (is (= {:tag 'long} (:result (convert-in counted nil ['(:n o 1)])))))))
  (is (= [:beside-unknown] (source x '(n/+ 1.0 (:other/a (->Pair 0.1 0.2) 16777216.0)))))
  (is (= [[Double 16777217.0] []] (run x '(n/+ 1.0 (:other/a (->Pair 0.1 0.2) 16777216.0)) one))))

;; ---- calls of functions that are no generic ------------------------

(defn narrow [a] a)
(t/ann ^:no-check narrow [Float :-> Float])
(defn either [a] a)
(t/ann ^:no-check either (t/IFn [Float :-> Float] [Double :-> Double]))

(deftest an-annotated-function-takes-its-domain
  (are [form out] (= out (source x form))
    '(narrow 0.1) '(narrow f0.1)
    '(let [g narrow] (g 0.1)) '(let* [g narrow] (g f0.1))
    '(narrow 16777217) [:constant-inexact]
    '(let [g narrow] (g 16777217)) [:constant-inexact]
    '(n/+ (narrow 1) 0.1) '(n/+ (narrow f1.0) f0.1))
  (is (= [] (:failures (convert-in x nil '[(narrow 0.1)]))))
  (testing "two arities for one operand decide nothing of it"
    (is (= '(either 0.1) (source x '(either 0.1))))
    (is (:unknown (:result (convert-in '[o :- Object] nil '[(either o)]))))))

(deftest functions-of-a-letfn-know-each-other
  (doseq [functions '[[(f [] (g 9007199254740993)) (g [^double a] a)] [(g [^double a] a) (f [] (g 9007199254740993))]]]
    (is (= [:constant-inexact] (source x (list 'letfn functions '(f))))))
  (are [form out] (= out (source x form))
    '(letfn [(f [] (g 1)) (g [^double a] a)] (f)) '(letfn* [f (fn* f ([] (g 1.0))) g (fn* g ([a] a))] (f))
    '(letfn [(f [^double a] (if (n/< a 0) (f 1)))] (f 2)) '(letfn* [f (fn* f ([a] (if (n/< a 0.0) (f 1.0))))] (f 2.0))))

(deftm only-floats [a :- (Array float)] :- Float (ra/aget a 0))
(deftm silent [a :- Float] a)
(deftm of-text [a :- String k :- Long] :- Float 1.0)

(deftest no-method-is-not-an-undeclared-result
  (are [params form operands] (= [[:no-method (symbol (str here) (name (first form))) operands]] (reported params form))
    '[ys :- (Array double)] '(only-floats ys) '[doubles]
    '[s :- String] '(only-floats s) '[String]
    '[y :- Double] '(silent y) '[double]
    '[s :- CharSequence y :- Double] '(of-text s y) '[CharSequence double])
  (are [params form result] (= [[] result] ((juxt :undecided :result) (convert-in params nil [form])))
    '[xs :- (Array float)] '(only-floats xs) '{:tag float}
    '[o :- Object] '(only-floats o) '{:unknown :undeclared}
    '[s :- CharSequence i :- Integer] '(of-text s i) '{:unknown :undeclared}
    '[x :- Float] '(silent x) '{:unknown :undeclared}))

;; ---- arrays --------------------------------------------------------

(defn half-float [a] (float (/ a 2)))

(deftest a-cast-is-the-function-it-names
  (let [typed-and-run (fn [form]
                        [(:tag (:result (convert-in x nil [form])))
                         (binding [*ns* (the-ns here)]
                           (class (eval (list 'let ['x one] (first (:body (convert-in x nil [form])))))))])]
    (are [form tag array] (= [tag (class array)] (typed-and-run form))
      '(par/pmap i 1 float 0.1) 'floats (float-array 0)
      '(par/pmap i 1 clojure.core/float 0.1) 'floats (float-array 0)
      '(par/pmap i 1 clojure.core/int 1) 'ints (int-array 0)
      '(par/pmap i 1 short 1) 'shorts (short-array 0)
      '(par/pmap i 1 byte 1) 'bytes (byte-array 0)
      '(par/pmap i 1 nil 0.1) 'doubles (double-array 0)
      '(par/pmap i 1 half-float 0.1) 'doubles (double-array 0)
      '(let [float (fn [a] (clojure.core/double a))] (par/pmap i 1 float 0.1)) 'doubles (double-array 0)))
  (testing "what another function returns is not compared with the array"
    (are [form] (= [] (:undecided (convert-in float-xs nil [form])))
      '(par/map! xs i 1 half-float 0.1)
      '(par/map! xs i 1 clojure.core/float 0.1)
      '(par/scan xs a 0.0 i 1 half-float (n/+ a 0.1)))
    (is (= [:element-conflict] (source float-xs '(par/map! xs i 1 clojure.core/double 0.1))))))

(deftest an-element-type-that-is-no-carrier-is-refused-as-declared
  (are [ret form] (= [[:element-type] {:unknown :refused}]
                     ((juxt (comp (partial mapv :reason) :undecided) :result)
                      (convert-in '[x :- Float ss :- (Array short)] ret [form])))
    nil '(par/map [i 1] :like ss 1)
    nil '(par/map [i 1] :like ss x)
    'shorts '(par/map [i 1] 1)
    'bytes '(broadcast [ss] 0.5))
  (is (= '{:tag shorts} (:result (convert-in '[ss :- (Array short)] nil '[(par/map! ss i 1 short 1)]))))
  (is (= '(par/map! ss i 1 short 1) (source '[ss :- (Array short)] '(par/map! ss i 1 short 1)))))

(deftest elements-are-of-the-body-the-declaration-or-the-cast
  (let [both #(let [{[form] :body :keys [result undecided]} (convert-in '[x :- Float xs :- (Array float) o :- Object] %1 [%2])]
                [(:raster.type/element (meta form)) result (mapv :reason undecided)])]
    (are [ret form out] (= out (both ret form))
      nil '(par/map [j 2] 0.5) '[double {:tag doubles} []]
      nil '(par/map [j 2] (n/+ j 1)) '[long {:tag longs} []]
      'floats '(par/map [j 2] 0.5) '[float {:tag floats} []]
      'floats '(broadcast [xs] 1.0) '[float {:tag floats} []]
      'floats '(par/map [j 2] 1e50) '[float {:unknown :refused} [:constant-range]]
      'doubles '(par/map [j 2] x) '[float {:unknown :refused} [:element-conflict]]
      'floats '(broadcast [xs] (n/to-double xs)) '[double {:unknown :refused} [:element-conflict]]
      nil '(par/map [j 2] :like xs 0.5) '[float {:tag floats} []]
      nil '(par/map [j 2] :like xs x) '[float {:tag floats} []]
      nil '(par/map [j 2] :like xs (n/to-double x)) '[double {:unknown :refused} [:element-conflict]]
      nil '(par/map [j 2] :like o 0.5) '[nil {:unknown :like} [:beside-unknown]]
      nil '(par/pmap j 2 float (n/to-double x)) '[float {:tag floats} []]
      nil '(par/pmap j 2 nil x) '[double {:tag doubles} []]
      nil '(par/map! xs j 2 float (n/to-double x)) '[float {:tag floats} []]
      nil '(par/map! xs j 2 nil 0.5) '[float {:tag floats} []]
      nil '(par/map! xs j 2 nil (n/to-double x)) '[float {:unknown :refused} [:element-conflict]]
      nil '(par/map! xs j 2 double x) '[double {:unknown :refused} [:element-conflict]]
      nil '(par/map! o j 2 nil 0.5) '[nil {:unknown :undeclared} [:beside-unknown]]
      nil '(par/scan xs a 0.0 j 2 nil (n/+ a x)) '[float {:tag floats} []]
      nil '(par/scan xs a 0.0 j 2 nil (n/+ a (n/to-double x))) '[double {:unknown :refused} [:element-conflict]]))
  (is (= '(par/map [j 2] :like xs f0.5) (source '[xs :- (Array float)] '(par/map [j 2] :like xs 0.5))))
  (is (= '(let* [a (par/pmap j 2 float x)] (n/+ f0.1 (ra/aget a 0)))
         (source x '(let [a (par/pmap j 2 float x)] (n/+ 0.1 (ra/aget a 0))))))
  (testing "an annotation the pass does not prove is removed"
    (let [form (with-meta '(par/map [j 2] (untyped x)) {:raster.type/element 'float :line 7})]
      (is (= {:line 7} (meta (first (:body (convert-in x nil [form])))))))))

(deftest a-contraction-accumulates-at-one-carrier
  (let [params '[ys :- (Array float) zs :- (Array double) ks :- (Array long) x :- Float z :- Double k :- Long]
        contraction (fn [output body & options] (list* 'par/contract output '[[i 2]] '[[j 3]] body options))]
    (testing "that of the output's elements, where its zero starts"
      (are [form out] (= out (source params form))
        (contraction 'ys '(n/* 0.1 (ra/aget ys j)))
        (contraction 'ys '(n/* f0.1 (ra/aget ys j)) :init '(clojure.core/float 0.0))
        (contraction 'ys 0.1) (contraction 'ys 'f0.1 :init '(clojure.core/float 0.0))
        (contraction 'ys '(ra/aget ks j)) (contraction 'ys '(ra/aget ks j) :init '(clojure.core/float 0.0))
        (contraction 'zs '(ra/aget ys j)) (contraction 'zs '(ra/aget ys j))
        (contraction 'ks '(ra/aget ks j)) (contraction 'ks '(ra/aget ks j) :init 0)
        (contraction 'ys 'x :init 1.0 :combine 'n/*) (contraction 'ys 'x :init 'f1.0 :combine 'n/*)
        (contraction 'ys '(n/to-double x)) [:element-conflict]
        (contraction 'ks 0.5) [:decimal-at-integer]))
    (testing "or a declared one"
      (are [form out] (= out (source params form))
        (contraction 'ys '(n/* z (ra/aget zs j)) :acc-dtype :double) (contraction 'ys '(n/* z (ra/aget zs j)) :acc-dtype :double)
        (contraction 'zs 0.1 :acc-dtype :float) (contraction 'zs 'f0.1 :acc-dtype :float :init '(clojure.core/float 0.0))))
    (testing "which the epilogue reads"
      (are [epilogue out] (= out (:epilogue (apply hash-map (drop 5 (source params (contraction 'ys 'x :init '(float 0) :epilogue epilogue))))))
        '{:acc v :expr (n/* 0.5 v)} '{:acc v :expr (n/* f0.5 v)}
        '{:acc v :expr 0.5} '{:acc v :expr f0.5}
        '{:acc v :expr (n/* z v) :dtype :double} '{:acc v :expr (n/* z v) :dtype :double})
      (is (= [:element-conflict] (source params (contraction 'ys 'x :epilogue '{:acc v :expr (n/* z v)})))))
    (testing "and the stage around it"
      (let [stages (fn [lift] [{:axis 'j :extent 3 :dtype :double :lift lift} {:axis 'l :extent 4 :dtype :float}])
            staged (fn [body lift] (list 'par/contract 'zs '[[i 2]] '[[j 3] [l 4]] body :stages (stages lift)))]
        (is (= (staged 'f0.5 '(* inner f0.1)) (source params (staged 0.5 '(* inner 0.1)))))))
    (is (= '{:tag floats} (:result (convert-in params nil [(contraction 'ys 0.1)]))))))

(deftest a-local-function-keeps-its-hints
  (are [form out] (= out (source x form))
    '(let [f (fn [^double u] u)] (f 1)) '(let* [f (fn* ([u] u))] (f 1.0))
    '(let [f (fn [^double u] u)] (f 9007199254740993)) [:constant-inexact]
    '(let [f (fn [^long u] u)] (f 0.5)) [:decimal-at-integer]
    '((fn [^double u] u) 9007199254740993) [:constant-inexact]
    '(let [f (fn ^double [u] 1)] (n/+ x (f 0.1))) '(let* [f (fn* ([u] 1.0))] (n/+ x (f 0.1)))
    '(letfn [(g [^double u] u)] (g 1)) '(letfn* [g (fn* g ([u] u))] (g 1.0))
    '(let [f (fn ([^double u] u) ([^double u & more] u))] (f 1)) '(let* [f (fn* ([u] u) ([u & more] u))] (f 1.0))
    '(let [f (fn [u] u)] (f 9007199254740993)) '(let* [f (fn* ([u] u))] (f 9007199254740993)))
  (is (= '{:tag double} (:result (convert-in x nil '[(let [f (fn ^double [u] 1)] (f x))])))))

(deftest a-literal-for-an-unknown-target-is-reported
  (are [form op operands] (= [[:beside-unknown op operands]] (reported '[o :- Object] form))
    '(.setFloat o 0 0.1) 'setFloat [:integer :decimal]
    '(. o setFloat 0.1) 'setFloat [:decimal]
    '(set! (.-a o) 0.1) 'set! [:unknown :decimal]
    '(ra/aset o 0 0.1) 'raster.arrays/aset [:unknown :integer :decimal])
  (testing "a function takes it boxed"
    (are [form] (= form (source '[o :- Object] form))
      '(o 0.1) '(untyped 0.1) '(:k o 0.1) '(.close o))))

(deftest a-refused-conversion-leaves-no-kind
  (are [ret form] (= '{:unknown :refused} (:result (convert-in x ret [form])))
    'float '1e60
    'float '(do (log! 1) 1e60)
    nil '(n/* x 1e60)
    nil '(let [a (n/* x 1e60)] a)
    nil '(->Pair 1e60 0.1)
    nil '(Math/max x 1e60)
    nil '(if (n/< x 1) x 1e60)
    nil '(n/+ 0.1 9007199254740993))
  (is (= [[:constant-range nil [:decimal 'float]]] (reported x '(n/+ 1.0 (n/* x 1e60))))))

(definterface Sized (size []) (scaled [^float by]))
(deftype Field [^double size] Sized (size [_] "large") (scaled [_ by] by))
(defn ^{:inline (fn [a b c] `(raster.numeric/+ (raster.numeric/to-double (raster.numeric/* ~a ~b))
                                               (raster.numeric/* ~a ~c)))}
  at-two-types [a b c] [a b c])
(defn ^{:inline (fn [a] `(raster.numeric/* ~a ~a))} squared [a] a)
(defn ^{:inline (fn [a b] `(let [c# ~b] (raster.numeric/* ~a c#)))} renamed [a b] a)
(defn ^{:inline (fn [a b] `(raster.numeric/* ~a ~b))} multiplied [a b] a)
(definline add-ten [a] `(n/+ ~a 0.1))
(definline add-ten-narrowed [a] `(n/+ (n/to-float ~a) 0.1))

(deftest the-jvm-tells-the-rest
  (testing "a name without a dash is the method where there is one"
    (are [form out] (= out (:result (convert-in '[p :- Field s :- String] nil [form])))
      '(.-size p) '{:tag double}
      '(.size p) '{:unknown :undeclared}
      '(.length s) '{:tag int}))
  (testing "an operand of an inline expansion at two carriers, or converted under another name"
    (is (= [:inline-expansion] (source xy '(at-two-types 0.1 x y))))
    (is (= '(at-two-types f0.1 x x) (source x '(at-two-types 0.1 x x))))
    (is (= [:inline-expansion] (source x '(renamed x 0.1))))
    (is (= '(multiplied x f0.1) (source x '(multiplied x 0.1)))))
  (testing "a constant of the expansion itself that would be converted"
    (is (= [:inline-expansion] (source x '(add-ten x))))
    (is (= {:unknown :inline-expansion} (:result (convert-in x nil '[(add-ten x)]))))
    (is (= [:inline-expansion :beside-unknown] (source x '(n/+ (add-ten-narrowed x) 0.1))))
    (is (= '{:tag double} (:result (convert-in xy nil '[(add-ten y)])))))
  (is (= '{:tag float} (:result (convert-in x nil '[(squared x)]))))
  (testing "an integer beside an int makes both long, but is an int where one is declared"
    (are [form result] (= [result []] ((juxt :result :undecided) (convert-in '[i :- Integer k :- Long is :- (Array int)] nil [form])))
      '(n/+ i -1) '{:tag long}
      '(n/+ i 2147483648) '{:tag long}
      '(+ i 1) '{:tag long}
      '(inc i) '{:tag long}
      '(unchecked-inc-int i) '{:tag int}
      '(n/* i i) '{:tag int}
      '(* (alength is) (count is)) '{:tag long}
      '(if (< k 1) i 0) '{:tag long}
      '(if (< k 1) i k) '{:tag long}
      '(loop [j 0 best 0] (if (< j 9) (recur (inc j) (if (n/< i best) best i)) best)) '{:tag long}
      '(ra/aget is 1) '{:tag int}
      '(loop [j i] (if (< j 9) (recur (inc j)) j)) '{:tag long}
      '(loop [j 0 sum 0] (if (< j 9) (recur (inc j) (n/+ sum (ra/aget is j))) sum)) '{:tag long})
    (is (= [:constant-inexact] (source '[is :- (Array int)] '(ra/aset is 0 2147483648)))))
  (testing "the sign of zero"
    (is (= '(n/* x f-0.0) (source x '(n/* x -0.0))))
    (is (= Integer/MIN_VALUE (Float/floatToIntBits (second (ffirst (list (run x '(n/* x -0.0) one)))))))))

(deftest results-of-branches
  (are [form out] (= out (:result (convert-in xy nil [form])))
    '(case 3 (1 2) 0.1 x) '{:tag float}
    '(case 3 1 0.1 2) '{:lit :decimal}
    '(case 3 1 y 0.1) '{:tag double}
    '(try x (catch Exception e 0.1)) '{:tag float}
    '(if (n/< x y) x) '{:unknown :branches}))

(deftest a-nested-loop-is-walked-once-for-the-kinds-of-its-names
  (letfn [(nested [depth]
            (if (zero? depth)
              '(n/+ x 0.1)
              (let [[a b] (map #(symbol (str % depth)) "ab")]
                (list 'loop [a 0.0 b 1.0] (list 'if 'c (list 'recur b (nested (dec depth))) a)))))
          (walks [depth]
            (let [calls (atom 0), check-invoke typed-calls/check-invoke]
              (with-redefs [typed-calls/check-invoke (fn [node opts]
                                                       (when (= '(n/+ x 0.1) (:form node)) (swap! calls inc))
                                                       (check-invoke node opts))]
                (typed-program/check-expression '{x float c boolean} (nested depth) here))
              @calls))]
    (is (= '(loop* [a1 f0.0 b1 f1.0] (if c (recur b1 (n/+ x f0.1)) a1)) (source carried (nested 1))))
    (is (= (walks 2) (walks 3) (walks 8)) "the inner loop sees no carry of an outer one"))
  (testing "one form object under names of other constants"
    (let [shared '(loop* [a h] (if c (recur x) (n/* a h)))
          under (fn [& constants] (cons 'do (map #(list 'let* ['h %] shared) constants)))]
      (is (= (shown '(do (let* [h 0.0] (loop* [a f0.0] (if c (recur x) (n/* a f0.0))))
                         (let* [h -0.0] (loop* [a f-0.0] (if c (recur x) (n/* a f-0.0))))))
             (source carried (under 0.0 -0.0)))))))

;; ---- coverage ------------------------------------------------------

(def ^:private library
  "The parametric methods of this module at float and double: the qualified
  method, the tags of its parameters and declared result, and the tag of its
  value or why it is undecided."
  '#{[raster.arrays/alloc-like [floats long] floats floats]
     [raster.arrays/alloc-like [doubles long] doubles doubles]
     [raster.numeric/add! [floats floats floats] floats floats]
     [raster.numeric/add! [doubles doubles doubles] doubles doubles]
     [raster.numeric/axpy! [floats floats float floats] floats floats]
     [raster.numeric/axpy! [doubles doubles double doubles] doubles doubles]
     [raster.numeric/scale! [floats float floats] floats floats]
     [raster.numeric/scale! [doubles double doubles] doubles doubles]
     [raster.numeric/sub! [floats floats floats] floats floats]
     [raster.numeric/sub! [doubles doubles doubles] doubles doubles]
     [raster.par/amax [floats] double double]
     [raster.par/amax [doubles] double double]
     [raster.par/amin [floats] double double]
     [raster.par/amin [doubles] double double]
     [raster.par/axpy [float floats floats] floats floats]
     [raster.par/axpy [double doubles doubles] doubles doubles]
     [raster.par/dot-product [floats floats] double float]
     [raster.par/dot-product [doubles doubles] double double]
     [raster.par/fill [floats float] floats floats]
     [raster.par/fill [doubles double] doubles doubles]
     [raster.par/norm [floats] double double]
     [raster.par/norm [doubles] double double]
     [raster.par/scale [float floats] floats floats]
     [raster.par/scale [double doubles] doubles doubles]
     [raster.par/sum [floats] double double]
     [raster.par/sum [doubles] double double]})

(defn- instantiate
  "A parametric template at element type `elem` as an input of the pass."
  [{:keys [type-var-list annotations ret-annotation params body source-ns]} elem]
  (let [at (fn [form] (walk/postwalk #(if (some #{%} type-var-list) elem %) form))
        annotations (mapv at annotations)]
    {:params params :annotations annotations
     :tags (mapv types/annotation->tag annotations params)
     :ret (some-> ret-annotation at (types/annotation->tag nil))
     :body [(at body)] :ns source-ns}))

(deftest library-methods-convert
  (is (= library
         (set (for [[v templates] @dispatch/parametric-registry
                    template templates
                    :when ('#{raster.arrays raster.numeric raster.par} (ns-name (the-ns (:source-ns template))))
                    elem '[float double]
                    :let [method (instantiate template elem)
                          {:keys [undecided result]} (convert method)]]
                [v (:tags method) (:ret method) (or (seq (map :reason undecided)) (:tag result))])))))
