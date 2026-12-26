(ns raster.compiler.core.literals-test
  "The literal pass against design/v0.3/numerical-model.md, \"Literals\".
  Converted source is compared as printed, or evaluated by Clojure."
  (:require [clojure.test :refer [are deftest is testing]]
            [clojure.walk :as walk]
            [raster.arrays :as ra]
            [raster.core :as r :refer [broadcast defvalue deftm ftm reduce! scan]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.types.promote :as promote]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.literals :as literals]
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
                           (and (symbol? x) (re-find #"__\d+" (name x))) (rename x)
                           :else x))
                   form)))

(defn- convert-in [params ret body]
  (let [{:keys [params annotations]} (types/parse-typed-params params)
        method {:params params :annotations annotations
                :tags (types/extract-tags params annotations) :ret ret :body body :ns here}
        converted (literals/convert method)
        again (literals/convert (assoc method :body (:body converted)))]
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
    '[s :- String] '(n/* 2 (count s)) '{:tag int}))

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
    (doseq [a literals/carriers b literals/carriers]
      (is (= (tag (promote/promote-type (types/primitive-info a) (types/primitive-info b)))
             (literals/join-carriers [a b]))))
    (is (= (set literals/carriers)
           (set (filter #(= Double (promote/promote-type (types/primitive-info %) Double))
                        (keys types/primitive-info)))))))

(deftest one-expression
  (is (= '(n/* f0.5 (n/+ a b))
         (shown (first (:body (literals/convert-expression '{a float b float}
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
             (shown (:body (literals/convert method)))))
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

;; ---- coverage ------------------------------------------------------

(def ^:private undecided-methods
  "Generic methods of raster.par with an undecided literal, and why."
  {})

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
  (let [methods (for [[v templates] @dispatch/parametric-registry
                      :when (= "raster.par" (namespace v))
                      t templates elem '[float double]]
                  [[(symbol (name v)) elem] (literals/convert (instantiate t elem))])]
    (is (< 10 (count methods)))
    (is (= undecided-methods
           (into {} (for [[id {:keys [undecided]}] methods :when (seq undecided)]
                      [id (mapv :reason undecided)]))))))
