(ns raster.compiler.core.literals-generator-test
  "Random programs through the literal pass, against a small evaluator of
  the rule of design/v0.3/numerical-model.md, \"Literals\". The evaluator
  works on program trees, decides kinds before anything is printed as
  source, and shares no code with the pass.

  A tree is one of
    [:number v]           a literal          [:do e]        an effect, then e
    [:name s]             a name             [:let s a b]   a bound in b
    [:if test a b]        test is [name v], `(n/< name v)`
    [:call op a b ...]    a generic          [:host op a b] host arithmetic
    [:loop n ss as us b]  carries ss with initial values as and updates us,
                          n times, then b
    [:function c a b]     a called at a parameter `p` of carrier c with
                          body b and result c"
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.core :refer [ftm]]
            [raster.numeric :as n]
            [raster.compiler.core.literals :as literals]))

(def ^:private here (ns-name *ns*))
(def ^:private parameters '{x :float y :double k :long})
(def ^:private arguments {'x (float 1.7) 'y -0.3 'k 5})

(def ^:private events (atom []))
(defn log! [e] (swap! events conj e))

;; ---- random trees --------------------------------------------------

(defn- pick [^java.util.Random random coll] (nth (vec coll) (.nextInt random (count coll))))

(def ^:private numbers [0.1 0.1 0.5 -1.5 2.0 1.0e-3 16777217.0 0 1 2 3 7 -4 16777217 1.0e-50])

(defn- tree
  "A tree of at most `depth` levels over the names in scope."
  [^java.util.Random random depth names]
  (let [sub #(tree random (dec depth) %)
        fresh #(symbol (str % (.nextInt random 1000000)))
        leaf #(if (< (.nextInt random 5) 3)
                (let [v [:number (pick random numbers)]] (if (zero? (.nextInt random 3)) [:do v] v))
                [:name (pick random names)])]
    (if (or (zero? depth) (zero? (.nextInt random 6)))
      (leaf)
      (case (.nextInt random 9)
        (0 1) [:call (pick random '[+ - * + * max]) (sub names) (sub names)]
        2 [:call (pick random '[+ *]) (sub names) (sub names) (sub names)]
        3 [:host (pick random '[+ - *]) (sub names) (sub names)]
        4 (let [s (fresh "a")] [:let s (sub names) (sub (conj names s))])
        5 [:if [(pick random '[x y k]) (pick random [0 1 0.5 9])] (sub names) (sub names)]
        (6 7) (let [ss (vec (repeatedly (inc (.nextInt random 2)) #(fresh "c")))
                    inner (into names ss)]
                [:loop (.nextInt random 4) ss
                 (vec (map-indexed (fn [i _] (sub (into names (take i ss)))) ss))
                 (vec (repeatedly (count ss) #(sub inner))) (sub inner)])
        8 [:function (pick random [:float :double :long]) (sub names) (sub (conj names 'p))]))))

;; ---- source --------------------------------------------------------

(defn- source [t]
  (let [[op a b & more] t]
    (case op
      :number a
      :name a
      :do (list 'do (list 'log! (list 'quote (gensym "e"))) (source a))
      :let (list 'let [a (source b)] (source (first more)))
      :if (list 'if (list 'n/< (first a) (second a)) (source b) (source (first more)))
      :call (list* (symbol "n" (name a)) (map source (cons b more)))
      :host (list a (source b) (source (first more)))
      :loop (let [[seeds updates body] more, i (gensym "i")]
              (list 'loop (into [i 0] (interleave b (map source seeds)))
                    (list 'if (list '< i a) (list* 'recur (list 'inc i) (map source updates))
                          (source body))))
      :function (let [type ('{:float Float :double Double :long Long} a)]
                  (list (list 'ftm ['p :- type] :- type (source (first more))) (source b))))))

;; ---- the rule ------------------------------------------------------
;; A typed tree is {:kind :run :constants}. The kind is a carrier, :integer
;; or :decimal; `run` gives the value in an environment; `constants` are the
;; numbers that may be the value of a literal tree.

(def ^:private carriers [:long :float :double])
(def ^:private literal? #{:integer :decimal})

(defn- stop! [reason] (throw (ex-info "undecided" {::reason reason})))

(defn- number-at [v carrier]
  (case carrier :long (long v) :double (double v)
        :float (if (instance? Long v) (.floatValue ^Long v) (.floatValue ^Double v))))

(def ^:private ^:dynamic *settled?*
  "False while the kinds of a loop's carries are still growing: a constant
  is only refused at the carrier it ends at."
  true)

(defn- check! [v carrier]
  (let [out (double (number-at v carrier))]
    (cond (not *settled?*) nil
          (instance? Long v) (when-not (= (bigdec v) (bigdec (BigDecimal. out))) (stop! :constant))
          (not= (zero? v) (zero? out)) (stop! :constant))))

(defn- meeting [kind carrier] (if (and (= :decimal kind) (= :long carrier)) :double carrier))

(defn- join [cs] (last (filter (set cs) carriers)))

(defn- at
  "The run of a tree at a carrier: a literal converted once, a typed value
  widened."
  [{:keys [kind run constants]} carrier]
  (when (literal? kind) (doseq [v constants] (check! v carrier)))
  (when (and (= :decimal kind) (= :long carrier)) (stop! :decimal-at-integer))
  (if (= kind carrier) run (fn [env] (number-at (run env) carrier))))

(defn- decimal
  "A literal tree as a part of a decimal whole."
  [{:keys [kind constants] :as t}]
  (if (= :decimal kind) t {:kind :decimal :run (at t :double) :constants (map double constants)}))

(defn- together
  "Trees that meet each other: all literal, or all at one carrier."
  [ts]
  (let [kinds (map :kind ts) typed (remove literal? kinds)]
    (cond (seq typed) (let [c (reduce #(meeting %2 %1) (join typed) kinds)]
                        [c (mapv #(at % c) ts)])
          (some #{:decimal} kinds) [:decimal (mapv (comp :run decimal) ts)]
          :else [:integer (mapv :run ts)])))

(defn- compute [op carrier a b]
  (if (= :long carrier)
    (case op + (Math/addExact (long a) (long b)) - (Math/subtractExact (long a) (long b))
          * (Math/multiplyExact (long a) (long b)) max (max (long a) (long b)))
    (let [a (double a) b (double b)]
      (number-at (case op + (+ a b) - (- a b) * (* a b) max (Math/max a b)) carrier))))

(defn- held [kind] (get {:integer :long :decimal :double} kind kind))

(declare typed)

(defn- call [op a b]
  (let [[kind [a' b']] (together [a b])]
    ;; Only the arithmetic has methods for two different typed carriers.
    (when (and (= 'max op) (not (some literal? [(:kind a) (:kind b)])) (not= (:kind a) (:kind b)))
      (stop! :no-method))
    {:kind kind :run (fn [env] (let [a (a' env)] (compute op (held kind) a (b' env))))}))

(defn- host-call [op a b]
  (let [kinds (map :kind [a b])
        [a b] (if (every? literal? kinds)
                (map #(assoc % :kind (held (:kind %))) [a b])
                (let [c (join (remove literal? kinds))]
                  (map #(if (literal? (:kind %)) {:kind (meeting (:kind %) c) :run (at % (meeting (:kind %) c))} %)
                       [a b])))
        ;; Clojure computes a float beside a long in double.
        c (if (= #{:long :float} (set (map :kind [a b]))) :double (join (map :kind [a b])))
        {a' :run} a {b' :run} b]
    {:kind c :run (fn [env] (let [a (a' env)] (compute op c a (b' env))))}))

(defn- carry-kind [kinds]
  (let [typed (remove literal? kinds)]
    (cond (seq typed) (reduce #(meeting %2 %1) (join typed) kinds)
          (some #{:decimal} kinds) :decimal
          :else :integer)))

(defn- as-part [t kind]
  (case kind :integer (:run t) :decimal (:run (decimal t)) (at t kind)))

(defn- loop-tree [n ss seeds updates body env]
  (let [slots (fn [kinds] (zipmap ss (map #(array-map :kind %) kinds)))
        seed-in (fn [kinds] (vec (map-indexed (fn [i t] (typed t (into env (slots (take i kinds))))) seeds)))
        parts (fn [kinds]
                [(seed-in kinds) (mapv #(typed % (into env (slots kinds))) updates)])
        growing (fn [f] (binding [*settled?* false] (f)))
        start (growing (fn [] (reduce (fn [kinds i] (conj kinds (:kind (nth (seed-in (into kinds (repeat (- (count ss) i) :integer))) i))))
                      [] (range (count ss)))))
        kinds (loop [kinds start]
                (let [[as us] (growing #(parts kinds))
                      next (mapv #(carry-kind [%1 (:kind %2) (:kind %3)]) kinds as us)]
                  (if (= next kinds) kinds (recur next))))
        [as us] (parts kinds)
        as (mapv as-part as kinds)
        us (mapv as-part us kinds)
        {:keys [kind run constants]} (typed body (into env (slots kinds)))]
    {:kind kind :constants constants
     :run (fn [env]
            (loop [i 0 env (reduce (fn [env [s a]] (assoc env s (a env))) env (map vector ss as))]
              (if (< i n)
                (recur (inc i) (into env (zipmap ss (mapv #(% env) us))))
                (run env))))}))

(defn- typed
  "The typed tree of t under {name typed-tree}."
  [t env]
  (let [[op a b & more] t]
    (case op
      :number {:kind (if (instance? Long a) :integer :decimal) :run (constantly a) :constants [a] :alias? true}
      :name (assoc (env a) :run #(get % a) :alias? (:alias? (env a)))
      :do (let [{:keys [run] :as t} (typed a env)]
            (-> t (dissoc :alias?) (assoc :run (fn [env] (log! :effect) (run env)))))
      :let (let [{init :run :as t} (typed b env)
                 {:keys [run] :as body} (typed (first more)
                                               (assoc env a (cond-> t (not (:alias? t)) (dissoc :constants))))]
             (-> body (dissoc :alias?) (assoc :run (fn [env] (run (assoc env a (init env)))))))
      :if (let [[s v] a
                test (at (typed [:number v] env) (meeting (if (instance? Long v) :integer :decimal) (:kind (env s))))
                [b c :as ts] [(typed b env) (typed (first more) env)]
                _ (when (< 1 (count (distinct (remove literal? (map :kind ts))))) (stop! :branches))
                [kind [b' c']] (together ts)]
            {:kind kind
             :constants (when (literal? kind)
                          (mapcat #(:constants (if (= :decimal kind) (decimal %) %)) [b c]))
             :run (fn [env] (if (< (double (env s)) (double (test env))) (b' env) (c' env)))})
      :call (reduce #(call a %1 %2) (map #(typed % env) (cons b more)))
      :host (host-call a (typed b env) (typed (first more) env))
      :loop (let [[seeds updates body] more] (loop-tree a b seeds updates body env))
      :function (let [argument (typed b env)
                      _ (when-not (or (literal? (:kind argument)) (= a (:kind argument))) (stop! :argument))
                      argument (at argument a)
                      body (typed (first more) (assoc env 'p {:kind a}))
                      run (if (or (literal? (:kind body)) (= a (:kind body))) (at body a) (stop! :result))]
                  {:kind a :run (fn [env] (run (assoc env 'p (argument env))))}))))

;; ---- comparing -----------------------------------------------------

(defn- host [op]
  ;; Clojure adds two boxed floats in double. In a deftm they stay float.
  (fn [a b] (if (and (instance? Float a) (instance? Float b)) (float (op a b)) (op a b))))
(def host+ (host +))
(def host- (host -))
(def host* (host *))

(defn- value [v]
  [(class v) (cond (instance? Float v) (Float/floatToIntBits v)
                   (instance? Double v) (Double/doubleToLongBits v) :else v)])

(defn- outcome [run]
  (reset! events [])
  (let [result (try (value (run)) (catch ArithmeticException _ :overflow))]
    [result @events]))

(defn- evaluate [body]
  (let [body (walk/postwalk-replace `{~'+ host+ ~'- host- ~'* host*} body)
        f (binding [*ns* (the-ns here)] (eval (list* 'fn '[x y k] body)))]
    (outcome #(f (arguments 'x) (arguments 'y) (arguments 'k)))))

(defn- check-program
  "What the rule says of a program, and nil or how the pass differs."
  [t]
  (let [form (source t)
        {:keys [body undecided] :as converted}
        (literals/convert {:params '[x y k] :annotations '[Float Double Long] :tags '[float double long]
                           :body [form] :ns here})
        rule (try (typed t (update-vals parameters #(array-map :kind %)))
                  (catch clojure.lang.ExceptionInfo e (or (::reason (ex-data e)) (throw e))))
        fail (fn [what & data] {:what what :form form :body body :undecided undecided :data data})]
    (cond
      (= :constant rule) [rule (when (empty? undecided) (fail :not-refused))]
      (keyword? rule) [rule nil]
      (seq undecided) [:decided (fail :undecided (:kind rule))]
      :else
      (let [[result log :as expected] (outcome #((:run rule) arguments))
            [converted-result converted-log] (evaluate body)
            [source-result source-log] (evaluate [form])
            again (:body (literals/convert (assoc converted :params '[x y k] :annotations '[Float Double Long]
                                                  :tags '[float double long] :ns here)))]
        [:decided
         (cond (not= [result (count log)] [converted-result (count converted-log)])
               (fail :value expected [converted-result converted-log])
               (and (not-any? #{:overflow} [result source-result]) (not= source-log converted-log))
               (fail :effects source-log converted-log)
               (not= (pr-str body) (pr-str again)) (fail :twice again))]))))

(deftest random-programs-follow-the-rule
  (let [results (mapv (fn [seed]
                        (let [random (java.util.Random. seed)]
                          (check-program (tree random (+ 2 (.nextInt random 3)) '[x y k]))))
                      (range 1500))
        decided (count (filter #(= :decided (first %)) results))]
    (is (empty? (take 3 (keep second results))))
    (is (< 700 decided) (pr-str (frequencies (map first results))))
    (is (< 50 (count (filter #(= :constant (first %)) results))))))
