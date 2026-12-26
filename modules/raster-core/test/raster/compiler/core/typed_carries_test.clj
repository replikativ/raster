(ns raster.compiler.core.typed-carries-test
  "How the carries of loops settle (design/v0.3/numerical-model.md,
  \"Literals\"): the step from round to round, and random loops against the
  evaluator of `literals-generator-test`."
  (:require [clojure.core.typed :as t]
            [clojure.test :refer [are deftest is testing]]
            [clojure.walk :as walk]
            [clojure.core.typed.util-vars :as vs]
            [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.lex-env :as lex]
            [typed.cljc.checker.proposition-rep :as fl]
            [typed.cljc.checker.type-rep :as r]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.literals-generator-test :as programs]
            [raster.compiler.core.typed-carries :as carries]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-values :as typed-values]))

;; ---- from round to round -------------------------------------------

(def ^:private float-kind {:tag 'float})
(def ^:private double-kind {:tag 'double})
(def ^:private long-kind {:tag 'long})
(def ^:private decimal {:lit :decimal})
(def ^:private integer {:lit :integer})
(def ^:private unsettled rule/unsettled)
(defn- open [kind] (assoc kind :open true))
(defn- union [ts] {:type (reduce into #{} ts)})

(defn- rounds
  "The carries of every round of n carries whose parts are `(parts carries)`
  and wait for `waits`, by default each for itself."
  ([n parts] (rounds n parts (mapv hash-set (range n))))
  ([n parts waits]
   (->> (iterate #(rule/next-round % (parts (:carries %)) (delay waits) union) (rule/first-round n))
        (take 50)
        (reduce (fn [seen {:keys [settled? carries]}]
                  (if settled? (reduced (conj seen :settled)) (conj seen carries)))
                []))))

(defn- settled [n parts & waits]
  (let [all (apply rounds n parts waits)] (is (= :settled (peek all))) (peek (pop all))))

(defn- waiting? [kind] (or (:open kind) (= unsettled kind)))

(deftest a-round-moves-all-carries-at-once
  (is (= [[unsettled unsettled] [float-kind unsettled] [float-kind float-kind] :settled]
         (rounds 2 (fn [[a]] [[float-kind] [a]]))))
  (is (= [[unsettled unsettled] [(open decimal) long-kind] [double-kind long-kind] :settled]
         (rounds 2 (fn [[_ b]] [[decimal (if (= unsettled b) unsettled double-kind)] [long-kind]])))))

(deftest literal-carries-stay-open-until-nothing-moves
  (testing "literal parts only"
    (is (= [[unsettled] [(open decimal)] [decimal] :settled] (rounds 1 (fn [[a]] [[decimal a]]))))
    (is (= [decimal] (settled 1 (fn [_] [[integer decimal]])))))
  (testing "a typed part takes a literal one with it"
    (is (= [float-kind] (settled 1 (fn [_] [[decimal float-kind]]))))
    (is (= [double-kind] (settled 1 (fn [_] [[decimal long-kind]])))))
  (testing "a call of open values has a type when they are closed"
    (is (= [decimal double-kind]
           (settled 2 (fn [[a]] [[decimal] [decimal (if (waiting? a) unsettled double-kind)]]) [#{} #{0}]))))
  (testing "a closed one meets a typed part at its own carrier"
    (is (= [double-kind] (settled 1 (fn [[a]] [[decimal (if (waiting? a) unsettled float-kind)]]))))))

(deftest a-carry-is-closed-after-those-it-waits-for
  (let [;; i counts, s has its type from x and i, e from s.
        parts (fn [[i s]] [[integer (if (waiting? i) unsettled long-kind)]
                           [decimal (if (waiting? i) unsettled float-kind)]
                           [decimal (if (waiting? s) unsettled s)]])
        turned (fn [[e s i]] (vec (reverse (parts [i s e]))))]
    (is (= [long-kind float-kind float-kind] (settled 3 parts [#{0} #{0 1} #{1 2}])))
    (is (= [float-kind float-kind long-kind] (settled 3 turned [#{0 1} #{1 2} #{2}]))))
  (testing "those that wait for each other together"
    (is (= [[unsettled unsettled unsettled] [(open decimal) (open decimal) (open integer)]
            [decimal decimal (open integer)] [decimal decimal integer] :settled]
           (rounds 3 (fn [_] [[decimal] [decimal] [integer]]) [#{1} #{0} #{0}]))))
  (testing "not one that waits for a carry of a loop around, nor what waits for it"
    (is (= [(open decimal) (open decimal) decimal]
           (settled 3 (fn [_] [[(open decimal)] [decimal] [decimal]]) [#{:outside} #{0} #{}])))))

(deftest a-carrier-only-gets-wider
  (is (= [double-kind] (settled 1 (fn [_] [[float-kind double-kind]]))))
  (is (= [double-kind] (settled 1 (fn [[a]] [[(if (= double-kind a) float-kind double-kind)]])))))

(deftest a-part-without-a-type-counts-when-nothing-else-moves
  (is (= [{:unknown :call}] (settled 1 (fn [_] [[float-kind {:unknown :call}]]))))
  (is (= [{:unknown :call} {:unknown :call} float-kind]
         (settled 3 (fn [[a]] [[decimal {:unknown :call}] [a] [float-kind]]))))
  (testing "not where only one round has it"
    (is (= [double-kind double-kind]
           (settled 2 (fn [[a b]] [[float-kind b] [double-kind (if (= a b) b {:unknown :call})]]))))
    (is (= [double-kind double-kind]
           (settled 2 (fn [[a b]] [[float-kind b] [double-kind (if (= a b) b {:type #{:a}})]]))))
    (is (= [float-kind] (settled 1 (fn [[a]] [[float-kind (if (:tag a) float-kind unsettled)]])))))
  (is (= [unsettled] (settled 1 (fn [_] [[unsettled]]))))
  (is (= [{:none true}] (settled 1 (fn [_] [[{:none true}]])))))

(deftest another-value-has-the-union-of-its-parts
  (is (= [{:type #{:a}}] (settled 1 (fn [_] [[{:type #{:a}} {:type #{:a}}]]))))
  (is (= [{:type #{:a :b}}] (settled 1 (fn [_] [[{:type #{:a}} {:type #{:b}}]]))))
  (is (= [{:unknown :parts}] (settled 1 (fn [_] [[{:type #{:a}} float-kind]])))))

(deftest notes-of-carries
  (are [kind parts reason] (= reason (rule/carry-note kind parts))
    decimal [decimal] nil
    {:unknown :call} [decimal {:unknown :call}] :beside-unknown
    {:unknown :call} [float-kind {:unknown :call}] nil
    unsettled [decimal unsettled] nil
    {:unknown :refused} [decimal {:unknown :refused}] nil))

;; ---- values without a carrier --------------------------------------

(t/ann ^:no-check wrap (t/All [a] [a :-> [:-> a]]))
(defn wrap [x] (fn [] x))

(defn- check [form]
  (typed-program/check-expression '{x float y double k long c boolean o Object ys doubles xs floats} form
                                  'raster.compiler.core.typed-carries-test))

(defn- nodes-of [{:keys [ast]}] (tree-seq (comp seq ast/children) ast/children ast))

(deftest a-type-that-grows-from-round-to-round-ends
  (doseq [form '[(loop [a nil] (if c (recur (constantly a)) a))
                 (loop [a nil] (if c (recur (wrap a)) a))
                 (loop [a nil] (if c (recur [a]) a))
                 (loop [a []] (if c (recur [a]) a))
                 (loop [a nil] (if c (recur {:a a}) a))
                 (loop [a nil b nil] (if c (recur (wrap b) (wrap a)) a))]
          :let [rounds (atom 0), next-round rule/next-round
                checked (with-redefs [rule/next-round (fn [& args]
                                                        (when (< 9 (swap! rounds inc)) (throw (Error. "does not end")))
                                                        (apply next-round args))]
                          (check form))]]
    (is (empty? (:failures checked)) (pr-str form))
    (is (<= @rounds 6) (pr-str form)))
  (testing "a number beside it still settles"
    (is (= '{:tag float} (:result (check '(loop [a nil s 0.0] (if c (recur (wrap a) (n/+ s x)) s))))))))

;; ---- random loops --------------------------------------------------

(defn- operations [t] (set (filter keyword? (tree-seq vector? seq t))))

(defn- random-loop
  "A loop of two to four carries that depend on each other or themselves."
  [seed]
  (let [random (java.util.Random. seed)
        ss (mapv #(symbol (str "s" %)) (range (+ 2 (.nextInt random 3))))
        names '[x y k]
        n (count ss)
        update #(programs/tree random (if (zero? (.nextInt random 4)) 2 1) (into names (concat ss ss)))]
    [:loop (.nextInt random 4) ss (vec (repeatedly n #(programs/tree random (.nextInt random 2) names)))
     (vec (repeatedly n update)) [:slots ss (programs/tree random 1 ss)]]))

(defn- rotated [[op n ss seeds updates body]]
  (let [turn #(vec (concat (rest %) [(first %)]))] [op n (turn ss) (turn seeds) (turn updates) body]))

(def ^:private loops
  (delay (mapv (fn [seed] (let [t (random-loop seed)] {:tree t :rule (programs/the-rule t) :program (programs/convert (programs/source t))}))
               (range 100))))

(defn- carries-of
  "The kinds of the carries of the outer loop by name."
  [{:keys [kind-of] :as program}]
  (into {} (map (juxt :form #(dissoc (kind-of %) :const)))
        (rest (:bindings (first (filter #(= :loop (:op %)) (nodes-of program)))))))

(defn- reasons [program] (frequencies (map :reason (:undecided program))))

(deftest carries-are-those-of-the-rule
  (let [results (for [{:keys [tree program] {:keys [kinds stopped]} :rule} @loops]
                  (if stopped
                    [stopped (or (not (programs/reported stopped)) (contains? (reasons program) stopped)) tree]
                    [:decided (and (empty? (:undecided program))
                                   (= (map #(if (programs/literal? %) {:lit %} {:tag (symbol (name %))}) (pop kinds))
                                      (map (carries-of program) (nth tree 2))))
                     tree]))]
    (is (empty? (take 3 (remove second results))))
    (is (every? #(< 5 (get (frequencies (map first results)) % 0)) [:decided :no-method :constant-range]))))

(deftest the-order-of-the-carries-does-not-matter
  (doseq [{:keys [tree program]} @loops :let [other (programs/convert (programs/source (rotated tree)))]]
    (is (= (carries-of program) (carries-of other)) (pr-str (programs/source tree)))
    (is (= (reasons program) (reasons other)) (pr-str (programs/source tree)))))

(deftest checking-the-converted-loop-again-changes-nothing
  ;; An integer value converted to be a part of a decimal carry is a typed
  ;; double, held as the literal one is.
  (doseq [{:keys [program]} @loops
          :when (empty? (:undecided program))
          :let [again (programs/convert-body (:body program))]]
    (is (= (programs/exact (:body program)) (programs/exact (:body again))))
    (is (= (update-vals (carries-of program) rule/held-carrier) (update-vals (carries-of again) rule/held-carrier))
        (pr-str (:body program)))))

(deftest slots-hold-what-their-types-tell
  ;; `deftm` computes the types of `try`, `case` and host arithmetic itself.
  (doseq [[tree rule] (take 20 (for [seed (range 2000 2200)
                                     :let [tree (random-loop seed)]
                                     :when (not-any? #{:try :case :host} (operations tree))
                                     :let [rule (programs/the-rule tree)]
                                     :when (:kind rule)]
                                 [tree rule]))
          :let [slots (typed-values/compiled (programs/convert (programs/source tree)) 'raster.compiler.core.literals-generator-test
                                             programs/typed-parameters (vals (programs/arguments)))]]
    (is (= (mapv programs/value ((:run rule) (programs/arguments))) (mapv programs/value slots)) (pr-str tree))))

;; ---- reuse ---------------------------------------------------------

(defn- facts
  "What a check says: the source and kind of every node, and the notes."
  [{:keys [kind-of] :as program}]
  (let [plain (fn [form] (walk/postwalk #(if (and (symbol? %) (re-find #"__\d+" (name %))) (symbol (.replaceAll (name %) "\\d+" "")) %)
                                        (programs/exact form)))]
    [(mapv (fn [{:keys [op form] :as node}] [op (plain form) (kind-of node)]) (nodes-of program))
     (frequencies (map #(update % :form plain) (:undecided program)))
     (:result program)]))

(defn- anew [check] (with-redefs [carries/remembered (fn [_ opts run] (run opts))] (check)))

(deftest a-check-is-remembered-by-the-propositions-too
  (let [checks (atom 0)
        remembered (volatile! (java.util.IdentityHashMap.))
        run (fn [props]
              (:count (carries/remembered :a-loop
                                          {::vs/lexical-env (lex/-PropEnv {'f r/-any} props)
                                           ::carries/remembered @remembered ::nodes/log (volatile! [])}
                                          (fn [opts] (nodes/lookup 'f opts) {:count (swap! checks inc)}))))
        present (fl/NotTypeProposition-maker r/-nil nil 'f)
        absent (fl/TypeProposition-maker r/-nil nil 'f)]
    (is (= [1 1 2 3 2] (mapv run [#{} #{} #{present} #{absent} #{present}])))))

(deftest a-remembered-check-is-that-of-a-new-one
  (doseq [form '[(loop [out xs]
                   (if c (recur ys)
                       (loop [a 0]
                         (par/product-reduce! [out] [[s 0.0 :element]] [[j 2]] i 3 [] [(n/+ s 0.1)] [[l r]] [] [(n/+ l r)] {}))))
                 (loop [out xs]
                   (if c (recur ys)
                       (loop [a 0]
                         (par/segmented-fold-map! [out] [[j 2]] i 3 [[s 0.0 :element 3 (n/+ s 0.1)]] [(n/* 0.5 s)]))))
                 (loop [a 0.1] (if c (recur x) (loop [b 0.1] (if c (recur (n/+ b a)) b))))
                 (loop [a 0.1] (if c (recur x) (loop [b 0] (if c (recur (loop [d 1] (if c (recur (n/+ d a)) d))) b))))]]
    (is (= (facts (check form)) (facts (anew #(check form)))) (pr-str form)))
  (doseq [seed (range 20000 20040)
          :let [t (programs/tree (java.util.Random. seed) 3 '[x y k i])]
          :when (contains? (operations t) :loop)
          :let [form (programs/source t), run #(programs/convert form)]]
    (is (= (facts (run)) (facts (anew run))) (pr-str seed))))
