(ns raster.compiler.core.literals-generator-test
  "The literals of random typed programs, against a small evaluator of
  the rule of design/v0.3/numerical-model.md, \"Literals\". The evaluator
  works on program trees, decides kinds before anything is printed as
  source, and shares no code with the pass.

  A tree is one of
    [:number v]           a literal          [:do ids e]    events, then e
    [:name s]             a name             [:let s a b]   a bound in b
    [:if test a b]        test is [name v], `(n/< name v)`
    [:case a b c]         `(case k 5 a 7 b c)`
    [:try id throws? a b] b where a throws, an event in `finally`
    [:call op a b ...]    a generic          [:host op a b] host arithmetic
    [:abs a]              a host method      [:element i]   of the array xs
    [:store a]            a stored in xs, then read
    [:method m a b]       a generic of `method-tables`
    [:loop n ss as us b]  carries ss with initial values as and updates us,
                          n times, then b
    [:function c a b]     a called at a parameter `p` of carrier c with
                          body b and result c"
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.arrays :as ra]
            [raster.core :refer [deftm ftm]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]
            [raster.compiler.core.typed-values :as typed-values]))

(def ^:private here (ns-name *ns*))
(def ^:private parameters '{x :float y :double k :long i :int xs :floats})
(def ^:private signature '{:params [x y k i xs] :annotations [Float Double Long Integer (Array float)]
                           :tags [float double long int floats]})
(defn- arguments [] {'x (float 1.7) 'y -0.3 'k 5 'i (int 3) 'xs (float-array [0.25 -2])})

(def ^:private events (atom []))
(defn log! [e] (swap! events conj e))

(deftm mixed [a :- Long b :- Float] :- Float b)
(deftm mixed [a :- Double b :- Double] :- Double (n/+ a b))
(deftm scaled [a :- Float b :- Double] :- Double (n/* (n/to-double a) b))
(deftm scaled [a :- Long b :- Double] :- Double (n/* (n/to-double a) b))
(deftm narrowing [a :- Double b :- Double] :- Float (n/to-float a))
(deftm narrowing [a :- Float b :- Float] :- Double (n/to-double b))

(def ^:private method-tables
  "The methods of the generics above: parameters, result and value."
  {'mixed [[[:long :float] :float (fn [_ b] b)] [[:double :double] :double +]]
   'scaled [[[:float :double] :double *] [[:long :double] :double *]]
   'narrowing [[[:double :double] :float (fn [a _] (unchecked-float a))] [[:float :float] :double (fn [_ b] (double b))]]})

;; ---- random trees --------------------------------------------------

(defn- pick [^java.util.Random random coll] (nth (vec coll) (.nextInt random (count coll))))

(def ^:private numbers
  [0.1 0.1 0.5 -1.5 2.0 1.0e-3 -0.0 16777217.0 0 1 2 3 7 -4 16777217 2147483648 1.0e-50 1.0e39])

(defn- tree
  "A tree of at most `depth` levels over the names in scope."
  [^java.util.Random random depth names]
  (let [sub #(tree random (dec depth) %)
        fresh #(symbol (str % (.nextInt random 1000000)))
        id #(.nextInt random 1000)]
    (if (or (zero? depth) (zero? (.nextInt random 6)))
      (case (.nextInt random 8)
        (0 1 2 3) [:number (pick random numbers)]
        4 [:element (.nextInt random 2)]
        [:name (pick random names)])
      (case (.nextInt random 17)
        (0 1) [:call (pick random '[+ - * + * max]) (sub names) (sub names)]
        2 [:call (pick random '[+ *]) (sub names) (sub names) (sub names)]
        3 [:host (pick random '[+ - *]) (sub names) (sub names)]
        (4 5) (let [s (fresh "a")] [:let s (sub names) (sub (conj names s))])
        6 [:if [(pick random '[x y k i]) (pick random [0 1 0.5 9])] (sub names) (sub names)]
        (7 8 9 10) (let [ss (vec (repeatedly (inc (.nextInt random 2)) #(fresh "c")))
                         inner (into names ss)]
                     [:loop (.nextInt random 4) ss
                      (vec (map-indexed (fn [i _] (sub (into names (take i ss)))) ss))
                      (vec (repeatedly (count ss) #(sub inner))) (sub inner)])
        11 [:function (pick random [:float :double :long]) (sub names) (sub (conj names 'p))]
        12 [:do [(id) (id)] (sub names)]
        13 [:case (sub names) (sub names) (sub names)]
        14 [:try (id) (zero? (.nextInt random 2)) (sub names) (sub names)]
        15 (pick random [[:abs (sub names)] [:store (sub names)]])
        16 [:method (pick random (keys method-tables)) (sub names) (sub names)]))))

(defn- with-events
  "The tree with an event of its own before each number."
  [t]
  (let [id (volatile! 1000)]
    (walk/postwalk #(if (and (vector? %) (= :number (first %))) [:do [(vswap! id inc)] %] %) t)))

;; ---- source --------------------------------------------------------

(defn- source [t]
  (let [[op a b & [c :as more]] t]
    (case op
      :number a
      :name a
      :element (list 'ra/aget 'xs a)
      :do (concat ['do] (map #(list 'log! %) a) [(source b)])
      :let (list 'let [a (source b)] (source c))
      :if (list 'if (list 'n/< (first a) (second a)) (source b) (source c))
      :case (list 'case 'k 5 (source a) 7 (source b) (source c))
      :try (list 'try (if b (list 'do (list 'log! :throws) (list 'if true '(throw (IllegalStateException.)) (source c)))
                          (source c))
                 (list 'catch 'IllegalStateException 'e (source (second more))) (list 'finally (list 'log! a)))
      :call (list* (symbol "n" (name a)) (map source (cons b more)))
      :host (list a (source b) (source c))
      :abs (list 'Math/abs (source a))
      :store (list 'do (list 'ra/aset 'xs 0 (source a)) '(ra/aget xs 0))
      :method (list a (source b) (source c))
      :loop (let [[seeds updates body] more, i (gensym "i")]
              (list 'loop (into [i 0] (interleave b (map source seeds)))
                    (list 'if (list '< i a) (list* 'recur (list 'inc i) (map source updates))
                          (source body))))
      :function (let [type ('{:float Float :double Double :long Long} a)]
                  (list (list 'ftm ['p :- type] :- type (source c)) (source b))))))

;; ---- the rule ------------------------------------------------------
;; A typed tree is {:kind :run :constants}. The kind is a carrier, :integer
;; or :decimal; `run` gives the value in an environment; `constants` are the
;; numbers that may be the value of a literal tree.

(def ^:private order [:integer :decimal :int :long :float :double])
(def ^:private place (zipmap order (range)))
(def ^:private literal? #{:integer :decimal})
(def ^:private integral? #{:int :long})

(defn- stop! [reason] (throw (ex-info "undecided" {::reason reason})))
(defn- attempt
  "The value of f, or {:stopped reason}."
  [f]
  (try (f) (catch clojure.lang.ExceptionInfo e (if-let [r (::reason (ex-data e))] {:stopped r} (throw e)))))

(defn- number-at [v carrier]
  (case carrier :int (int v) :long (long v) :double (double v)
        :float (if (instance? Double v) (.floatValue ^Double v) (.floatValue ^Number v))))

(def ^:private ^:dynamic *settled?*
  "False while the kinds of a loop's carries are looked for: a constant is
  only refused at the carrier it ends at."
  true)

(defn- check! [v carrier]
  (when *settled?*
    (if (= :int carrier)
      (when-not (= v (unchecked-int v)) (stop! :constant-inexact))
      (let [out (double (number-at v carrier))]
        (cond (instance? Long v) (when-not (= (bigdec v) (bigdec (BigDecimal. out))) (stop! :constant-inexact))
              (or (Double/isInfinite out) (not= (zero? v) (zero? out))) (stop! :constant-range))))))

(defn- meeting [kind carrier] (if (and (= :decimal kind) (integral? carrier)) :double carrier))

(defn- join [cs] (last (filter (set cs) order)))

(defn- at
  "The run of a tree at a carrier: a literal converted once, a typed value
  widened."
  [{:keys [kind run constants]} carrier]
  (when (and (= :decimal kind) (integral? carrier)) (stop! :decimal-at-integer))
  (when (literal? kind) (doseq [v constants] (check! v carrier)))
  (if (= kind carrier) run (fn [env] (number-at (run env) carrier))))

(defn- decimal
  "A literal tree as a part of a decimal whole."
  [{:keys [kind constants] :as t}]
  (if (= :decimal kind) t {:kind :decimal :run (at t :double) :constants (map double constants)}))

(defn- meet
  "The kind of trees of these kinds that meet each other."
  [kinds]
  (if-let [typed (seq (remove literal? kinds))]
    (reduce #(meeting %2 %1) (join typed) kinds)
    (join kinds)))

(defn- as-part [t kind]
  (case kind :integer (:run t) :decimal (:run (decimal t)) (at t kind)))

(defn- together [ts]
  (let [kind (meet (map :kind ts))] [kind (mapv #(as-part % kind) ts)]))

(defn- compute [op carrier a b]
  (case carrier
    :int (case op + (unchecked-add-int a b) - (unchecked-subtract-int a b) * (unchecked-multiply-int a b)
               max (int (max a b)))
    :long (case op + (Math/addExact (long a) (long b)) - (Math/subtractExact (long a) (long b))
                * (Math/multiplyExact (long a) (long b)) max (max (long a) (long b)))
    (let [a (double a) b (double b)]
      (number-at (case op + (+ a b) - (- a b) * (* a b) max (Math/max a b)) carrier))))

(defn- held [kind] (get {:integer :long :decimal :double} kind kind))

(declare typed)

(defn- call [op a b]
  (let [kinds (map :kind [a b])
        [kind [a' b']] (together [a b])]
    ;; Only the arithmetic has methods for two different typed carriers. An int widens to a long.
    (when (and (= 'max op) (not (some literal? kinds)) (not (apply = kinds)) (not (every? integral? kinds)))
      (stop! :no-method))
    {:kind kind :run (fn [env] (let [a (a' env)] (compute op (held kind) a (b' env))))}))

(defn- host-carrier
  "Clojure's inline arithmetic: only an int widens to a float beside it, and
  only as the left operand."
  [a b]
  (cond (= a b) a
        (every? integral? [a b]) :long
        (= [:int :float] [a b]) :float
        :else :double))

(defn- host-call [op a b]
  (let [kinds (map :kind [a b])
        c (if (every? literal? kinds) nil (join (remove literal? kinds)))
        [a b] (map (fn [{:keys [kind] :as t}]
                     (if (literal? kind)
                       (let [c (if c (meeting kind c) (held kind))] {:kind c :run (at t c)})
                       t))
                   [a b])
        c (host-carrier (:kind a) (:kind b))]
    {:kind c :run (fn [env] (let [v ((:run a) env)] (compute op c v ((:run b) env))))}))

(defn- method-for
  "The one of `methods` for operands of `kinds` that promote to c. A typed
  operand takes its own carrier, or else an int widens to a long. A literal
  one takes c where a method has it there, else the carrier that all of them
  have there. `allowed` are the only carriers wanted, if given."
  [methods kinds c allowed]
  (let [taking (fn [fits?]
                 (filter (fn [[ps]] (every? identity (map #(or (literal? %1) (fits? %1 %2)) kinds ps))) methods))
        possible (filter (fn [[ps]] (not-any? identity (map #(and (= :decimal %1) (integral? %2)) kinds ps)))
                         (or (seq (taking =)) (taking #(or (= %1 %2) (= [:int :long] [%1 %2])))))
        columns (apply mapv vector (map (constantly nil) kinds) (map first possible))
        wanted (map (fn [kind column]
                      (cond (not (literal? kind)) (first column)
                            (some #{(meeting kind c)} column) (meeting kind c)
                            (= 1 (count (distinct column))) (first column)))
                    kinds (map rest columns))]
    (when (or (nil? allowed) (allowed (map #(if (literal? %1) %2 %1) kinds wanted)))
      (first (filter #(= wanted (first %)) possible)))))

(defn- method-call
  "A decimal beside an integer makes both double, unless a method takes them
  as they are."
  [table a b]
  (let [methods (method-tables table)
        kinds (map :kind [a b])
        c (if (every? literal? kinds) (held (meet kinds)) (join (remove literal? kinds)))
        mixed? (and (integral? c) (some #{:decimal} kinds))
        [ps ret f] (or (method-for methods kinds c (when mixed? #{(map #(if (literal? %) (meeting % c) %) kinds)}))
                       (when mixed? (method-for methods (map #(if (integral? %) :double %) kinds) :double nil))
                       (when mixed? (method-for methods kinds c nil))
                       (stop! (if (some (fn [[ps]] (some identity (map #(and (= :decimal %1) (or mixed? (integral? %2))) kinds ps)))
                                        methods)
                                :decimal-at-integer
                                :no-method)))
        [a b] (map at [a b] ps)]
    {:kind ret :run (fn [env] (let [v (a env)] (f v (b env))))}))

(defn- least-assignment
  "The least kinds of a loop's carries that their parts reproduce. `parts`
  gives at an assignment the kinds of the seed and update of each carry, or
  {:stopped reason}. Only kinds that some part reaches are candidates."
  [n parts]
  (let [product (fn [sets] (reduce (fn [all ks] (for [a all k ks] (conj a k))) [[]] sets))
        parts (memoize parts)
        joined (fn [ps] (when-let [known (seq (remove :stopped ps))] (meet known)))
        reached (loop [sets (vec (repeat n #{}))]
                  (let [assignments (if (some empty? sets)
                                      (product (map #(if (empty? %) [nil] %) sets))
                                      (product sets))
                        grown (reduce (fn [sets a] (mapv #(if-let [k (joined %2)] (conj %1 k) %1) sets (parts a)))
                                      sets assignments)]
                    (if (= grown sets) sets (recur grown))))
        _ (when (some empty? reached) (stop! (some :stopped (mapcat identity (parts (vec (repeat n nil)))))))
        candidates (sort-by #(reduce + (map place %)) (product reached))
        stable (filter (fn [a] (let [ps (parts a)]
                                 (and (not-any? :stopped (apply concat ps)) (= a (mapv meet ps)))))
                       candidates)]
    (or (first stable)
        ;; What stops the widest one is what stays in the way.
        (stop! (or (some :stopped (mapcat #(apply concat (parts %)) (reverse candidates))) :unstable-carry)))))

(defn- loop-tree [n ss seeds updates body env]
  (let [slots (fn [kinds] (zipmap ss (map #(when % {:kind %}) kinds)))
        seed-in (fn [kinds i] (typed (seeds i) (into env (slots (take i kinds)))))
        update-in (fn [kinds i] (typed (updates i) (into env (slots kinds))))
        kind-of (fn [f] (binding [*settled?* false] (attempt #(:kind (f)))))
        parts (fn [kinds] (mapv (fn [i] [(kind-of #(seed-in kinds i)) (kind-of #(update-in kinds i))])
                                (range (count ss))))
        kinds (least-assignment (count ss) parts)
        as (mapv #(as-part (seed-in kinds %) (kinds %)) (range (count ss)))
        us (mapv #(as-part (update-in kinds %) (kinds %)) (range (count ss)))
        {:keys [run] :as body} (typed body (into env (slots kinds)))]
    (assoc body :run
           (fn [env]
             (loop [i 0 env (reduce (fn [env [s a]] (assoc env s (a env))) env (map vector ss as))]
               (if (< i n)
                 (recur (inc i) (into env (zipmap ss (mapv #(% env) us))))
                 (run env)))))))

(defn- one-of
  "The tree that has the value of one of `ts`; `run` gives it from their
  runs and the environment."
  [ts run]
  (when (< 1 (count (distinct (remove literal? (map :kind ts))))) (stop! :branches))
  (let [[kind runs] (together ts)]
    {:kind kind
     :constants (when (literal? kind) (mapcat #(:constants (if (= :decimal kind) (decimal %) %)) ts))
     :run #(run runs %)}))

(defn- typed
  "The typed tree of t under {name typed-tree}."
  [t env]
  (let [[op a b & [c :as more]] t]
    (case op
      :number {:kind (if (instance? Long a) :integer :decimal) :run (constantly a) :constants [a] :alias? true}
      :name (assoc (or (env a) (stop! :unsettled)) :run #(get % a))
      :element {:kind :float :run (fn [env] (aget ^floats (env 'xs) a))}
      :do (let [{:keys [run] :as t} (typed b env)]
            (-> t (dissoc :alias?) (assoc :run (fn [env] (run! log! a) (run env)))))
      :let (let [{init :run :as t} (typed b env)
                 {:keys [run] :as body} (typed c (assoc env a (cond-> t (not (:alias? t)) (dissoc :constants))))]
             (-> body (dissoc :alias?) (assoc :run (fn [env] (run (assoc env a (init env)))))))
      :if (let [[s v] a
                test (at (typed [:number v] env) (meeting (if (instance? Long v) :integer :decimal) (:kind (env s))))]
            (one-of [(typed b env) (typed c env)]
                    (fn [[b c] env] (if (< (double (env s)) (double (test env))) (b env) (c env)))))
      :case (one-of (map #(typed % env) [a b c]) (fn [[a b c] env] ((case (long (env 'k)) 5 a 7 b c) env)))
      :try (one-of [(typed c env) (typed (second more) env)]
                   (fn [[body handler] env]
                     (try (if b (do (log! :throws) (handler env)) (body env)) (finally (log! a)))))
      :call (reduce #(call a %1 %2) (map #(typed % env) (cons b more)))
      :host (host-call a (typed b env) (typed c env))
      :abs (let [{:keys [kind] :as t} (typed a env) c (held kind) run (at t c)]
             {:kind c :run (fn [env] (let [v (run env)] (number-at (abs v) c)))})
      :store (let [{:keys [kind] :as t} (typed a env)
                   _ (when-not (or (literal? kind) (= :float kind)) (stop! :argument))
                   run (at t :float)]
               {:kind :float :run (fn [env] (let [v (float (run env))] (aset ^floats (env 'xs) 0 v) v))})
      :method (method-call a (typed b env) (typed c env))
      :loop (let [[seeds updates body] more] (loop-tree a b seeds updates body env))
      :function (let [argument (typed b env)
                      _ (when-not (or (literal? (:kind argument)) (= a (:kind argument))) (stop! :argument))
                      argument (at argument a)
                      body (typed c (assoc env 'p {:kind a}))
                      run (if (or (literal? (:kind body)) (= a (:kind body))) (at body a) (stop! :result))]
                  {:kind a :run (fn [env] (run (assoc env 'p (argument env))))}))))

;; ---- comparing -----------------------------------------------------

(defn- host
  "Host arithmetic as the bytecode compiler has it. Clojure computes two
  boxed floats, or ints, in a wider carrier."
  [op]
  (fn [a b]
    (cond (and (instance? Float b) (or (instance? Float a) (instance? Integer a))) (unchecked-float (op (double a) (double b)))
          (and (instance? Integer a) (instance? Integer b)) (unchecked-int (op (long a) (long b)))
          (some float? [a b]) (op (double a) (double b))
          :else (op a b))))
(def host+ (host +))
(def host- (host -))
(def host* (host *))
(defn host-abs [a] (cond (instance? Float a) (Math/abs (float a)) (instance? Integer a) (Math/abs (int a)) :else (abs a)))

(defn- value [v]
  [(class v) (cond (instance? Float v) (Float/floatToIntBits v)
                   (instance? Double v) (Double/doubleToLongBits v) :else v)])

(defn- exact
  "A form with the class and bits of each number."
  [form]
  (walk/postwalk #(if (number? %) (value %) %) form))

(defn- outcome [run]
  (reset! events [])
  (let [result (try (value (run))
                    (catch ArithmeticException _ :overflow) (catch IllegalArgumentException _ :overflow)
                    (catch Exception _ :failed))]
    [result @events]))

(defn- evaluate [body]
  (let [body (walk/postwalk-replace `{~'+ host+ ~'- host- ~'* host* Math/abs host-abs} body)
        f (binding [*ns* (the-ns here)] (eval (list* 'fn (:params signature) body)))]
    (outcome #(apply f (map (arguments) (:params signature))))))

(defn- convert-body [body]
  (let [program (typed-program/check-program (assoc signature :body body :ns here))]
    (assoc program :body (typed-source/source program))))

(defn- convert [form] (convert-body [form]))

(def ^:private reported
  "The refusals of the rule that the pass notes. A program whose types do
  not fit each other apart from its literals is not compared."
  #{:constant-range :constant-inexact :decimal-at-integer :no-method :unstable-carry})

(defn- element-kinds
  "What the pass records of a map with this body: its elements and value."
  [form]
  (let [{[out] :body :keys [result]} (convert (list 'par/map '[j 2] form))]
    [(:raster.type/element (meta out)) (:tag result)]))

(defn- the-rule
  "What the evaluator makes of a program: its `:kind`, or why it `:stopped`."
  [t]
  (attempt #(typed t (update-vals parameters (fn [c] {:kind c})))))

(defn- check-program
  "What the rule says of a program, and nil or how the pass differs."
  [t]
  (let [form (source t)
        {:keys [body undecided result]} (convert form)
        reasons (set (map :reason undecided))
        rule (the-rule t)
        fail (fn [what & data] {:what what :form form :body body :undecided undecided :data data})]
    (cond
      (:stopped rule)
      ;; What follows from a refused constant is not reported again.
      [(:stopped rule) (when-not (or (not (reported (:stopped rule))) (reasons (:stopped rule))
                                     (and (= :no-method (:stopped rule)) (some reasons [:constant-range :constant-inexact])))
                         (fail :not-refused (:stopped rule) result))]
      (seq undecided) [:decided (fail :undecided (:kind rule))]
      :else
      (let [expected (outcome #((:run rule) (arguments)))
            converted (evaluate body)
            [source-result source-events] (evaluate [form])
            carrier (symbol (name (held (:kind rule))))
            elements [carrier (symbol (str carrier "s"))]]
        [:decided
         (cond (not= expected converted) (fail :value expected converted)
               (not (or (some #{:overflow :failed} [(first expected) source-result])
                       (= source-events (second converted))))
               (fail :effects source-events (second converted))
               (not= result (if (literal? (:kind rule)) {:lit (:kind rule)} {:tag carrier}))
               (fail :result (:kind rule) result)
               (not= elements (element-kinds form)) (fail :elements elements (element-kinds form))
               (not= (exact body) (exact (:body (convert-body body))))
               (fail :twice))]))))

(defn- check-programs [seeds change]
  (mapv (fn [seed]
          (let [random (java.util.Random. seed)]
            (check-program (change (tree random (+ 2 (.nextInt random 3)) '[x y k i])))))
        seeds))

(deftest random-programs-follow-the-rule
  (let [results (check-programs (range 500) identity)
        met (frequencies (map first results))]
    (is (empty? (take 3 (keep second results))))
    (is (< 200 (:decided met)) (pr-str met))
    (is (every? #(pos? (met % 0)) (disj reported :unstable-carry)) (pr-str met))))

(deftest every-literal-is-evaluated-as-often-and-in-the-order-it-was
  (let [results (check-programs (range 10000 10200) with-events)]
    (is (empty? (take 3 (keep second results))))
    (is (< 70 (count (filter #(= :decided (first %)) results))))))

(deftest every-binding-and-call-has-the-class-its-type-tells
  (let [results (for [seed (range 20000 20150)
                      :let [random (java.util.Random. seed)
                            t (tree random (+ 2 (.nextInt random 3)) '[x y k i])]
                      :when (:kind (the-rule t))
                      :let [form (source t)]]
                  (assoc (typed-values/wrong-types (convert form) evaluate) :form form))]
    (is (empty? (take 3 (filter (comp seq :wrong) results))))
    (is (< 500 (reduce + (map :seen results))))))
