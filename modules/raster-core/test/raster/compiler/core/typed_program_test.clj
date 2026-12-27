(ns raster.compiler.core.typed-program-test
  "The contract of design/v0.3/typed-program.md, point by point."
  (:require [clojure.core.typed :as t]
            [clojure.test :refer [are deftest is testing]]
            [clojure.walk :as walk]
            [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.type-rep :as r]
            [typed.cljc.checker.utils :as u]
            [typed.cljc.checker.var-env :as var-env]
            [raster.arrays :as ra]
            [raster.core :as raster :refer [broadcast defvalue deftm ftm reduce! scan]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.typed-calls :as typed-calls]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]
            [raster.compiler.core.typed-values :as typed-values]
            [raster.compiler.core.types :as types]))

(def ^:private here (ns-name *ns*))

(defn- check
  "The program of a one-form body with these parameters."
  ([params form] (check params nil form))
  ([params ret form]
   (let [{:keys [params annotations]} (types/parse-typed-params params)]
     (typed-program/check-program {:params params :annotations annotations :ret ret :body [form] :ns here}))))

(defn- nodes-of [{:keys [ast]}] (tree-seq (comp seq ast/children) ast/children ast))
(defn- type-of [node] (:t (u/expr-type node)))
(defn- source [program] (first (typed-source/source program)))

(defn untyped [x] x)
(defvalue Point [a :- Float b :- Double])
(deftm shifted (All [T] [xs :- (Array T) d :- T] :- T (n/+ (ra/aget xs 0) d)))
;; Never called, so it has no registered method.
(deftm scaled (All [T] [xs :- (Array T) d :- T] :- T (n/* (ra/aget xs 0) d)))
(deftm half [x :- Double] :- Double (n/* 0.5 x))

(def ^:private programs
  "Hand-written methods: parameters, body, arguments and, where `ftm` does not
  take the body, what does."
  [['[x :- Float] '(n/* 0.5 (n/+ x 1)) [(float 2)]]
   ['[x :- Float y :- Double] '(let [a 0.1 b (n/* a x)] (n/+ (n/to-double b) (n/* a y))) [(float 2) 3.0]]
   ['[xs :- (Array float) n :- Long]
    '(loop [i 0 s 0.0] (if (< i n) (recur (inc i) (n/+ s (ra/aget xs i))) s)) [(float-array [1 2 3]) 3]]
   ['[xs :- (Array double)]
    '(let [n (ra/alength xs) out (double-array n)]
       (dotimes [i n] (ra/aset out i (n/* 2 (ra/aget xs i))))
       (ra/aget out 1))
    [(double-array [1 2 3])]]
   ['[x :- Float] '(let [p (->Point x 0.25)] (n/+ (n/to-double (.-a p)) (:b p))) [(float 2)]]
   ['[xs :- (Array float)] '(n/* 3 (shifted xs 1)) [(float-array [1 2])]]
   ['[x :- Double c :- Boolean] '(cond c (Math/sqrt x) (n/< x 0) 1 :else (half x)) [4.0 false]]
   ['[k :- Long] '(case k (1 2) 0.5 3 k 7) [3]]
   ['[s :- String] '(let [n (.length s)] (n/+ n (count (str s "ab")))) ["abc"]]
   ['[x :- Double] '(try (if (n/< x 1) (throw (Exception.)) x) (catch Exception e 0.5)) [0.0]]
   ['[x :- Float] '(let [f (ftm [y :- Float] :- Float (n/+ y 0.1))] (f (n/* 2 x))) [(float 2)]]
   ['[x :- Double] '(letfn [(g [^double u] (n/* 2 u))] (n/+ 1.0 x)) [1.0] `fn]
   ['[x :- Double] '(let [m {:a x :b [x 1]} [u v] (:b m)] (n/+ x (count m))) [1.0]]
   ['[x :- Float y :- Double] '(let [[a b n] [(n/* 2 x) y (count "ab")]] (n/+ (n/to-double a) (n/* b n))) [(float 2) 3.0]]
   ['[x :- Float y :- Double] '(let [sums (loop [i 0 s 0.0 t 0.0] (if (< i 3) (recur (inc i) (n/+ s x) (n/+ t y)) [s t]))]
                                 (n/* (nth sums 1) (nth sums 0))) [(float 2) 3.0]]
   ['[xs :- (Array double)] '(n/+ 1 (reduce! [a 0.0] [xs] (n/+ a (n/* 0.5 xs)))) [(double-array [1 2])] `deftm]
   ['[xs :- (Array float)] '(ra/aget (broadcast [xs] (n/* 0.5 xs)) 1) [(float-array [1 2])] `deftm]
   ['[xs :- (Array float)] '(ra/aget (scan [a 0.0] [xs] (n/+ a xs)) 1) [(float-array [1 2])] `deftm]
   ['[xs :- (Array float)] '(ra/aget (par/map [i 2] (n/* (ra/aget xs i) 0.5)) 1) [(float-array [1 2])] `deftm]
   ['[xs :- (Array float)] '(n/+ 1 (par/reduce a 0.0 i 2 (n/+ a (ra/aget xs i)))) [(float-array [1 2])]]])

;; ---- 1. types ------------------------------------------------------

(deftest every-node-has-a-type
  (doseq [[params form] (conj programs ['[o :- Object x :- Float] '(let [a (untyped o)] (n/+ x (if (n/< x 1) 0.1 x)))])
          node (nodes-of (check params form))]
    (is (r/Type? (type-of node)) (pr-str (:op node) (:form node)))))

(deftest an-unknown-value-stays-local
  (let [{:keys [failures result] :as program}
        (check '[o :- Object x :- Float] '(let [a (untyped o) b (n/+ a a) c (n/* x 2)] (n/+ c 1)))
        type-named (into {} (for [{:keys [op form] :as node} (nodes-of program) :when (= :binding op)] [form (type-of node)]))]
    (is (empty? failures))
    (is (= '{:tag float} result))
    (is (every? nodes/unknown? (map type-named '[o a b])))
    (is (= Float (resolve (:the-class (type-named 'c))))))
  (testing "anything Clojure returns is told apart by a test"
    (is (= '{:tag long} (:result (check '[xs :- (Array double)] '(let [f (first (vec xs))] (if (string? f) (.length f) 0)))))))
  (testing "a test says as much where it does not hold"
    (are [out form] (= out (:result (check '[xs :- (Array double)] (list 'let '[f (first (vec xs))] form))))
      '{:tag long} '(if (not (string? f)) 0 (.length f))
      '{:tag long} '(if (instance? String f) (.length f) 0)
      '{:unknown :field} '(if (not (string? f)) (.length f) 0)
      '{:unknown :type} '(let [p (string? f)] f)))
  (testing "an unknown part does not vanish from a union"
    (are [form] (:unknown (:result (check '[o :- Object] form)))
      '(nth o 0 nil) '(nth [o 1] 0 nil) '(first [o 1]) '(deref o) '(if (nil? o) nil o)))
  (testing "a function with several signatures says nothing of it"
    (are [form] (:unknown (:result (check '[o :- Object] form)))
      '(first (map inc o)) '(first (mapv identity o)) '(first (filter pos? o)))))

(deftest a-method-without-annotations-has-its-hints
  (is (= '{:tag float}
         (:result (typed-program/check-program
                   {:params [(with-meta 'xs {:tag 'floats}) (with-meta 'k {:tag 'long})] :body '[(ra/aget xs k)] :ns here})))))

;; ---- 2. numbers ----------------------------------------------------

(defn- held-as-typed?
  "Whether a number constant has the class of its type."
  [{:keys [kind-of]} {:keys [val] :as node}]
  (let [{:keys [lit tag]} (kind-of node)]
    (= (class val) (or ({:decimal Double :integer Long} lit) (types/primitive-info tag)))))

(deftest every-number-has-its-carrier
  (doseq [[params form] programs :let [{:keys [undecided] :as program} (check params form)]]
    (is (empty? undecided))
    (is (every? #(held-as-typed? program %)
                (filter #(and (= :const (:op %)) (number? (:val %))) (nodes-of program))))
    (testing "an operand has the tag that the call names"
      (doseq [{:keys [args] ::typed-calls/keys [call]} (nodes-of program)
              [arg tag] (map vector args (:tags call)) :when (rule/carrier? tag)
              :let [{:keys [lit] :as kind} ((:kind-of program) arg)]]
        (is (= tag (if lit (rule/default-carrier kind) (:tag kind))) (pr-str (:form arg))))))
  (testing "a conversion is a node"
    (is (= [['float '(n/+ 1.5 0.1)]]
           (for [{:keys [op carrier expr]} (nodes-of (check '[x :- Float] '(n/* x (n/+ 1.5 0.1)))) :when (= ::nodes/convert op)]
             [carrier (:form expr)])))))

(defn- run-with
  "The value for one or two arguments of the function that `head` makes of a
  body."
  [head params body [a :as args]]
  (let [method (gensym "method")]
    (binding [*ns* (the-ns here)]
      (try (let [f (eval (condp = head
                           `fn (list* head (:params (types/parse-typed-params params)) body)
                           `ftm (list* head params body)
                           `deftm (list 'do (list* head method params body) method)))]
             (if (next args) (f a (second args)) (f a)))
           (finally (ns-unmap here method))))))

(deftest types-are-the-classes-of-the-values
  (doseq [[params form args head] programs]
    (let [program (check params form)
          run #(run-with (or head `ftm) params % args)
          value (run (typed-source/source program))
          {:keys [seen wrong]} (typed-values/wrong-types program run)]
      (is (empty? wrong) (pr-str form))
      (is (pos? seen) (pr-str form))
      (is (= (class value) (types/primitive-info (or (rule/held-carrier (:result program)) 'void))) (pr-str form)))))

(deftest slots-are-of-their-types
  (are [form out] (= out (let [params '[x :- Float y :- Double k :- Long c :- Boolean]
                               {:keys [undecided] :as program} (check params form)]
                           (is (empty? undecided))
                           (typed-values/compiled program here params [(float 2) 1e9 3 false])))
    '(loop [a 16777216.0 b (Math/abs a)] (if c (recur x b) [a b (n/- (n/+ b 1.0) b)]))
    [(float 16777216) (float 16777216) (float 0)]
    '(loop [a 0.1 b a i 0] (if (< i 2) (recur (n/* x b) b (inc i)) [a b i])) [(float (* 2 (float 0.1))) (float 0.1) 2]
    '(loop [a 0.1 i 0] (if (< i k) (recur (n/+ a 0.1) (inc i)) [a (n/* a x)]))
    [(+ 0.1 0.1 0.1 0.1) (* (float 2) (float (+ 0.1 0.1 0.1 0.1)))]
    '(loop [a 0 b x] (if c (recur y (n/to-float a)) [a b])) [0.0 (float 2)]))

(deftest narrow-integers-are-of-their-class
  (are [form tag value] (= [{:tag tag} value (class value)]
                           (let [params '[bs :- (Array byte) k :- Long]
                                 program (check params form)
                                 out (run-with `fn params (typed-source/source program) [(byte-array [-3]) 7])]
                             [(:result program) out (class out)]))
    '(clojure.core/aget bs 0) 'byte (byte -3)
    '(byte k) 'byte (byte 7)
    '(Byte/parseByte "9") 'byte (byte 9)
    '(short k) 'short (short 7)
    '(let [b (byte k)] b) 'byte (byte 7))
  (testing "of a declared class"
    (let [program (check '[b :- Byte] '(let [a b] a))]
      (is (= '{:tag byte} (:result program)))
      (is (instance? Byte (run-with `fn '[b :- Byte] (typed-source/source program) [(byte 3)]))))))

(deftest a-part-of-a-vector-has-its-own-type
  (are [form result] (= result (:result (check '[x :- Float y :- Double k :- Long c :- Boolean] form)))
    '(nth [x y] 0) '{:tag float}
    '(let [[a b] [x y]] b) '{:tag double}
    '(let [[a [b c]] [x [k y]]] b) '{:tag long}
    '(let [sums (loop [i 0 s 0.0] (if (< i 3) (recur (inc i) (n/+ s y)) [s x]))] (nth sums 1)) '{:tag float}
    '(nth [0.5 x] 0) '{:tag double}
    '(nth [x x] k) '{:tag float})
  (is (:unknown (:result (check '[x :- Float y :- Double k :- Long] '(nth [x y] k))))))

(deftest parts-stay-where-they-were
  (is (= ["one" 2 "one"]
         (run-with `fn '[x :- Float]
                   (typed-source/source (check '[x :- Float] '(let [r (reify Object (toString [_] "one") (hashCode [_] 2))]
                                                                [(.toString r) (.hashCode r) (str r)])))
                   [(float 1)])))
  (is (= '(par/collect! n xs f0.5 is i)
         (walk/postwalk #(if (instance? Float %) (symbol (str "f" %)) %)
                        (source (check '[n :- (Array int) xs :- (Array float) is :- (Array int) i :- Integer]
                                       '(par/collect! n xs 0.5 is i)))))))

;; ---- 3. calls ------------------------------------------------------

(defn- calls [program]
  (into {} (for [{:keys [form] ::typed-calls/keys [call]} (nodes-of program) :when call] [(first form) call])))

(deftest a-static-call-names-what-dispatch-selects
  (let [program (check '[x :- Float xs :- (Array float) s :- String o :- Object g :- (Fn [Float] Double)]
                       '(do (n/+ x 0.1) (scaled xs 1) (half 2) (->Point x 1.0) (Math/max x 1)
                            (StringBuilder. s) (g 1) (+ x 1)))
        called (calls program)
        call (fn [head] (select-keys (called head) [:tags :return]))
        members (fn [c] (filter #(instance? c %) (map (comp :definition ::typed-calls/call) (nodes-of program))))]
    (testing "a method is the entry in the dispatch table, a template itself"
      (is (identical? (some #(when (= '[float float] (:tags %)) %) (get @(::raster/dispatch-table (meta #'n/+)) 2))
                      (:definition (called 'n/+))))
      (is (identical? (first (dispatch/parametric-templates `scaled 2)) (:definition (called 'scaled)))))
    (are [head out] (= out (call head))
      'scaled '{:tags [floats float] :return float}
      'half '{:tags [double] :return double}
      '->Point '{:tags [float double] :return Point}
      'g '{:tags [float] :return double}
      '+ '{:tags [float float] :return float})
    (testing "a host call names the member"
      (is (= [(.getMethod Math "max" (into-array Class [Float/TYPE Float/TYPE]))] (members java.lang.reflect.Method)))
      (is (= [(.getConstructor Point (into-array Class [Float/TYPE Double/TYPE]))
              (.getConstructor StringBuilder (into-array Class [String]))]
             (members java.lang.reflect.Constructor))))
    (testing "the call keeps the operation of the source"
      (is (= '[half 2.0] (some (fn [{f :fn [arg] :args}] (when (= 'half (:form f)) [(:form f) (:val arg)])) (nodes-of program)))))))

(deftest an-inline-call-holds-what-it-stands-for
  (let [{:keys [kind-of] :as program} (check '[x :- Double] '(+ x (n/+ 1 2)))
        {passed :args ::typed-calls/keys [expansion]} (some #(when (::typed-calls/expansion %) %) (nodes-of program))
        {:keys [params body]} expansion
        {:keys [args] :as sum} (:ret body body)]
    (is (= [:local ::nodes/convert] (map :op passed)))
    (testing "over its operands as they are passed"
      (is (= params (map :name args)))
      (is (= '[{:tag double} {:tag double}] (map kind-of args))))
    (testing "host arithmetic names the member that takes just these carriers"
      (is (= (.getMethod clojure.lang.Numbers "add" (into-array Class [Double/TYPE Double/TYPE]))
             (:definition (::typed-calls/call sum)))))))

(deftest a-dynamic-call-says-so
  (let [called (calls (check '[o :- Object x :- Float] '(do (n/+ o x) (o 1) (.foo o) (hash o))))]
    (is (contains? (called 'n/+) :dynamic))
    (is (contains? (called 'o) :dynamic)))
  (testing "every call is one or the other"
    (doseq [[params form] programs node (nodes-of (check params form))
            :when (#{:invoke :host-call :new} (:op node))]
      (let [{:keys [definition dynamic]} (::typed-calls/call node)]
        (is (not= (some? definition) (some? dynamic)) (pr-str (:form node)))))))

;; ---- 4. expansion --------------------------------------------------

(def ^:private expansions (atom 0))
(defmacro expanded [x] (swap! expansions inc) x)
(defmacro local-class
  "The class that Clojure's compiler knows a local by."
  [s]
  (let [^clojure.lang.Compiler$LocalBinding b (get &env s)]
    (when (.hasJavaClass b) (.getName (.getJavaClass b)))))

(defmacro local-type [s] (if (some-> (get &env s) .hasJavaClass) 1 2))

(deftest a-form-is-expanded-once
  (reset! expansions 0)
  (check '[x :- Float c :- Boolean]
         '(loop [a 0.0] (if c (recur (loop [b a] (if c (recur (n/+ x (expanded 0.1))) b))) (n/+ a (expanded 1)))))
  (is (= 2 @expansions)))

(deftest a-macro-sees-the-lexical-names-and-their-types
  (are [params form] (let [program (check params form)]
                       (= (peek (vec (source program)))
                          (binding [*ns* (the-ns here)]
                            ((eval (list `fn (:params (types/parse-typed-params params)) form))
                             (float 1)))))
    '[x :- Object] '(let [a "foo"] (local-class a))
    '[x :- Object] '(let [a "foo" a 1] (local-class a))
    '[x :- Object] '(let [a (StringBuilder.)] (local-class a))
    '[x :- Object] '(let [a x] (local-class a))
    '[x :- Object] (list 'let [(with-meta 'a {:tag 'CharSequence}) "foo"] '(local-class a))
    '[x :- Object] '(let [a "foo"] (local-type a))
    '[x :- Object] '(let [a (untyped x)] (local-type a)))
  (is (= "float" (source (check '[x :- Float] '(local-class x))))))

(deftest a-name-is-its-binding
  (let [program (check '[x :- Float] '(let [a x a (n/to-double a)] (let [x 1] (n/+ a (n/to-double x)))))
        names (for [{:keys [op name]} (nodes-of program) :when (= :binding op)] name)]
    (is (= 4 (count names) (count (distinct names))))
    (is (every? (set names) (for [{:keys [op name]} (nodes-of program) :when (= :local op)] name)))))

;; ---- 5. evaluation -------------------------------------------------

(deftest an-unreachable-branch-is-checked
  (are [params form out] (= out (binding [*print-meta* false] (pr-str (source (check params form)))))
    '[xs :- (Array float) x :- Float] '(if (nil? xs) (n/* x 0.1) x) "(if (nil? xs) (n/* x 0.1) x)"
    '[x :- Float] '(if false (n/* x 2) x) "(if false (n/* x 2.0) x)"
    '[c :- Boolean x :- Float] '(if c (if c x (n/* x 2)) x) "(if c (if c x (n/* x 2.0)) x)"
    '[c :- Boolean x :- Float] '(if c (do (when-not c (n/* x 2)) (n/* x 3)) x)
    "(if c (do (if c nil (do (n/* x 2.0))) (n/* x 3.0)) x)")
  (testing "what follows a part that cannot return"
    (let [program (check '[x :- Float] '(do (throw (Exception.)) (n/* x 2)))]
      (is (= '{:tag float} (:result program)))
      (is (= [Float] (keep #(when (number? (:val %)) (class (:val %))) (nodes-of program)))))))

(deftest a-case-converts-every-arm
  (is (= "(case* G 0 0 0.2 {1 [1 0.1], 2 [2 x]} :compact :int)"
         (-> (pr-str (last (source (check '[x :- Float k :- Long] '(case k 1 0.1 2 x 0.2)))))
             (.replaceAll "G__\\d+" "G"))))
  (is (= '{:tag float} (:result (check '[x :- Float k :- Long] '(case k 1 0.1 2 x 0.2))))))

;; ---- 6. failures ---------------------------------------------------

(defn misnamed [x] x)
(t/ann ^:no-check misnamed [NoSuchType :-> t/Any])

(deftest a-failure-is-reported-with-its-cause
  (let [{:keys [failures undecided result kind-of] :as program}
        (check '[x :- Float] '(let [a (misnamed x)] (n/* x 2)))]
    (is (= [['(misnamed x) true]] (map (juxt :form #(instance? Throwable (:cause %))) failures)))
    (is (re-find #"NoSuchType" (:failure (first failures))))
    (is (empty? undecided))
    (is (= '{:tag float} result))
    (is (:unknown (some #(when (= '(misnamed x) (:form %)) (kind-of %)) (nodes-of program)))))
  (testing "a value of unknown type is none"
    (is (= [] (:failures (check '[o :- Object] '(untyped o)))))))

(deftest a-broken-invariant-of-the-compiler-is-thrown
  (with-redefs [var-env/lookup-Var-nofail (fn [& _] (throw (ex-info "broken" {:reason :raster/bug})))]
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"broken" (check '[o :- Object] '(untyped o))))))

;; ---- annotations of Vars -------------------------------------------

(t/ann ^:no-check any-function t/Any)
(def any-function (fn [x] x))

(deftest a-var-annotated-any-may-be-called
  (is (= [[] {:unknown :undeclared}]
         ((juxt :failures :result) (check '[x :- Double] '(any-function x))))))

(deftest annotations-hold-whatever-was-loaded-before
  (are [class form] (= {:tag class} (:result (check '[xs :- (Array double)] form)))
    'clojure.lang.IPersistentCollection '(persistent! (conj! (transient []) 1))))

;; ---- loops ---------------------------------------------------------

(deftest what-a-test-tells-is-part-of-what-a-loop-is-checked-with
  ;; While `a` is nil, p says that f is a string. Once `a` may be anything it
  ;; does not. The types of f and p, which the inner loop reads, stay the same.
  (are [out test] (= out (:result (check '[xs :- (Array double) k :- Long]
                                         (list 'let '[f (first (vec xs))]
                                               (list 'loop '[a nil r 0]
                                                     (list 'let ['p test]
                                                           '(if (< r 1)
                                                              (recur f (loop [j 0 l 0]
                                                                         (if (< j 2) (recur (inc j) (if p (.length f) l)) l)))
                                                              r)))))))
    '{:tag long} '(string? f)
    '{:unknown :field} '(if (nil? a) (string? f) (zero? k))))

(deftest a-loop-with-many-carries-settles
  (let [n 40
        names (mapv #(symbol (str "a" %)) (range n))
        form (list 'loop (vec (mapcat (fn [a] [a 0.0]) names))
                   (list 'if 'c (list* 'recur '(n/+ a0 x) (butlast names)) (last names)))
        {:keys [undecided result] :as program} (check '[x :- Float c :- Boolean] form)]
    (is (empty? undecided))
    (is (= '{:tag float} result))
    (is (= {Float n} (frequencies (map class (take-nth 2 (rest (second (source program))))))))))
