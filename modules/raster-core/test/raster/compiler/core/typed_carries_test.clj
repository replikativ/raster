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
            [raster.arrays :as ra]
            [raster.core :refer [deftm defvalue ftm]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.literals-generator-test :as programs]
            [raster.compiler.core.typed-carries :as carries]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]
            [raster.compiler.core.typed-values :as typed-values]))

;; ---- from round to round -------------------------------------------

(def ^:private float-kind {:tag 'float})
(def ^:private double-kind {:tag 'double})
(def ^:private long-kind {:tag 'long})
(def ^:private decimal {:lit :decimal})
(def ^:private integer {:lit :integer})
(def ^:private unsettled (rule/unsettled nil))
(defn- open "A kind that waits for names." [kind & names] (assoc kind :open (set names)))
(defn- union [ts] {:type (reduce into #{} ts)})

(defn- rounds
  "The kinds of the carries `names` in every round where their parts are
  `(parts kinds)`."
  [names parts]
  (->> (iterate #(rule/next-round % (parts (mapv rule/carry-kind (:carries %))) union) (rule/first-round names))
       (take 50)
       (reduce (fn [seen {:keys [settled? carries]}]
                 (if settled? (reduced (conj seen :settled)) (conj seen (mapv rule/carry-kind carries))))
               [])))

(defn- settled [names parts]
  (let [all (rounds names parts)] (is (= :settled (peek all))) (peek (pop all))))

(defn- once
  "A kind that a value has when none of `operands` waits any more."
  [kind & operands]
  (if-let [names (not-empty (rule/open-names operands))] (rule/unsettled names) kind))

(deftest a-round-moves-all-carries-at-once
  (is (= [[(open unsettled 'a) (open unsettled 'b)] [float-kind (open unsettled 'b)] [float-kind float-kind] :settled]
         (rounds '[a b] (fn [[a]] [[float-kind] [a]]))))
  (is (= [[(open unsettled 'a) (open unsettled 'b)] [(open decimal 'a) long-kind] [double-kind long-kind] :settled]
         (rounds '[a b] (fn [[_ b]] [[decimal (once double-kind b)] [long-kind]])))))

(deftest literal-carries-stay-open-until-nothing-moves
  (testing "literal parts only"
    (is (= [[(open unsettled 'a)] [(open decimal 'a)] [decimal] :settled] (rounds '[a] (fn [[a]] [[decimal a]]))))
    (is (= [decimal] (settled '[a] (fn [_] [[integer decimal]])))))
  (testing "a typed part takes a literal one with it"
    (is (= [float-kind] (settled '[a] (fn [_] [[decimal float-kind]]))))
    (is (= [long-kind] (settled '[a] (fn [_] [[integer long-kind]])))))
  (testing "but a decimal beside an integer may still become a float"
    (is (= [[(open unsettled 'a)] [(open decimal 'a)] [double-kind] :settled] (rounds '[a] (fn [_] [[decimal long-kind]]))))
    (is (= [float-kind long-kind]
           (settled '[a b] (fn [[_ b]] [[decimal b (if (= long-kind b) float-kind b)] [long-kind]])))))
  (testing "a call of open values has a type when they are closed"
    (is (= [decimal double-kind] (settled '[a b] (fn [[a]] [[decimal] [decimal (once double-kind a)]])))))
  (testing "a closed one meets a typed part at its own carrier"
    (is (= [double-kind] (settled '[a] (fn [[a]] [[decimal (once float-kind a)]]))))))

(deftest a-carry-is-closed-after-those-it-waits-for
  (let [;; i counts, s has its type from x and i, e from s.
        parts (fn [[i s]] [[integer (once long-kind i)] [decimal (once float-kind i)] [decimal (if (:open s) (once nil s) s)]])
        turned (fn [[e s i]] (vec (reverse (parts [i s e]))))]
    (is (= [long-kind float-kind float-kind] (settled '[i s e] parts)))
    (is (= [float-kind float-kind long-kind] (settled '[e s i] turned))))
  (testing "those that wait for each other together"
    (let [all (rounds '[a b c] (fn [[a b]] [[decimal b] [decimal a] [integer (once integer a)]]))]
      (is (= [[(open decimal 'a) (open decimal 'b) (open integer 'c)] [decimal decimal (open integer 'c)] [decimal decimal integer] :settled]
             (subvec all 1)))))
  (testing "one that waits for a carry of a loop around has the name of that one, and so has what waits for it"
    (let [around (open decimal 'outer)]
      (is (= [(open decimal 'outer) (open decimal 'outer) decimal]
             (settled '[a b c] (fn [[a]] [[around] [decimal (once float-kind a)] [decimal]])))))))

(deftest a-carrier-only-gets-wider
  (is (= [double-kind] (settled '[a] (fn [_] [[float-kind double-kind]]))))
  (is (= [double-kind] (settled '[a] (fn [[a]] [[(if (= double-kind a) float-kind double-kind)]])))))

(deftest a-part-without-a-type-counts-when-nothing-else-moves
  (is (= [{:unknown :call}] (settled '[a] (fn [_] [[float-kind {:unknown :call}]]))))
  (is (= [{:unknown :call} {:unknown :call} float-kind]
         (settled '[a b c] (fn [[a]] [[decimal {:unknown :call}] [a] [float-kind]]))))
  (testing "not where only one round has it"
    (is (= [double-kind double-kind]
           (settled '[a b] (fn [[a b]] [[float-kind b] [double-kind (if (= a b) b {:unknown :call})]]))))
    (is (= [double-kind double-kind]
           (settled '[a b] (fn [[a b]] [[float-kind b] [double-kind (if (= a b) b {:type #{:a}})]]))))
    (is (= [float-kind] (settled '[a] (fn [[a]] [[float-kind (if (:tag a) float-kind a)]])))))
  (is (= [unsettled] (settled '[a] (fn [[a]] [[a]]))))
  (testing "and the reason is the one of the part"
    (is (= [{:unknown :call} {:unknown :call}] (settled '[a b] (fn [[a]] [[{:unknown :call}] [a]])))))
  (is (= [{:none true}] (settled '[a] (fn [_] [[{:none true}]])))))

(deftest another-value-has-the-union-of-its-parts
  (is (= [{:type #{:a}}] (settled '[a] (fn [_] [[{:type #{:a}} {:type #{:a}}]]))))
  (is (= [{:type #{:a :b}}] (settled '[a] (fn [_] [[{:type #{:a}} {:type #{:b}}]]))))
  (is (= [{:unknown :parts}] (settled '[a] (fn [_] [[{:type #{:a}} float-kind]])))))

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

;; ---- dependencies ------------------------------------------------------

(def ^:private in-turn
  "Updates of a sum that wait for the counter `i`: the counter is closed first,
  and the sum is a `float`. In `sum` only `i` counts, in `step` only the `i` of
  the counter's own update."
  {:sum '[(n/* x (inc i))
          (let [j (inc i)] (n/* x j))
          (loop [h 0.0] (if (neg? k) (recur (n/* x (inc i))) h))
          (loop [h (n/* x (inc i))] (if (neg? k) (recur 0.0) h))
          (loop [h 0.0] (if (neg? k) (recur (loop [g 0.0] (if (neg? k) (recur (n/* x (inc i))) g))) h))
          (n/* x (inc (first [i])))
          (n/* x (inc (nth [i] 0)))
          (n/* x (if (neg? k) (inc i) (inc i)))
          (n/* x (case k 0 (inc i) (inc i)))
          (n/* x (case k 0 1 2 (inc i) 3))
          (n/* x (try (inc i) (finally nil)))
          (n/* x (try 1 (catch IllegalStateException e (inc i))))
          (par/reduce h 0.0 j 1 (n/* x (inc i)))
          (par/reduce h (n/* x (inc i)) j 1 0.0)
          (let [a (par/map [j 1] (n/* x (inc i)))] (ra/aget a 0))
          (let [a (par/map [j 1] (n/* x (inc i)))] (raster.core/reduce! [h 0.0] [a] (n/+ h a)))
          (let [f (ftm [v :- Double] (n/* x (inc i)))] (f 0.5))
          (let [a (par/map [j 1] (n/* x (inc i)))] (ra/aget (par/map [j 1] :like a 0.0) 0))
          (let [^Object j (inc i)] (n/* x j))
          (of-truth (n/< x i 1))]
   :step '[(first-of i s) (try (inc i) (finally s)) (do s (inc i)) (let [u s] (inc i)) (case s 1 (inc i) (inc i)) (if (n/< s 1.0) (inc i) (inc i))]})

(defvalue Tally [q :- Long z :- Float])
(definline first-of [a _] `(inc ~a))
(definline too-large [a] `(n/* ~a 1e50))
(deftm of-truth [v :- Boolean] :- Float (n/to-float 1))

(deftest a-carry-waits-for-what-its-value-depends-on
  (doseq [[step sum] (concat (map #(vector '(inc i) %) (:sum in-turn)) (map #(vector % '(n/* x (inc i))) (:step in-turn)))
          form [(list 'loop '[i 0 s 16777216.0] (list 'if 'c (list 'recur step sum) '(n/- (n/+ s 1.0) s)))
                (list 'loop '[s 16777216.0 i 0] (list 'if 'c (list 'recur sum step) '(n/- (n/+ s 1.0) s)))]
          :let [{:keys [result undecided failures] :as program} (check form)]]
    (is (= [{:tag 'float} [] []] [result undecided failures]) (pr-str form))
    (let [[again] (typed-source/source program)]
      (is (= (programs/exact again) (programs/exact (first (typed-source/source (check again))))) (pr-str form))))
  (testing "also by way of a literal call"
    (is (= {:tag 'float} (:result (check '(loop [i 0 s 0.0 b 16777216.0] (if c (recur (inc i) (n/* x (inc i)) (n/+ s 1.0)) (n/- (n/+ b 1.0) b))))))))
  (testing "a call waits for every operand"
    (is (= {:tag 'float} (:result (check '(loop [i 0 s 16777216.0] (if c (recur (n/to-float i) (n/+ s i)) (n/- (n/+ s 1.0) s)))))))
    (is (= {:tag 'long} (:result (check '(loop [i 0 j 0 b 0] (if c (recur (inc i) (inc j) (if c (inc i) (inc j))) b)))))))
  (testing "but not where its type is declared"
    (doseq [form '[(loop [f (ftm [v :- Float] :- Float v) s 16777216.0] (if c (recur f (f s)) (n/- (n/+ s 1.0) s)))
                   (loop [s 16777216.0] (if c (recur (:z (->Tally k x) s)) (n/- (n/+ s 1.0) s)))]]
      (is (= {:tag 'float} (:result (check form))) (pr-str form))))
  (testing "and a constant of an inline function is refused after the loop too"
    (is (= {:unknown :refused} (:result (check '(loop [a x] (if c (recur a) (too-large x))))))))
  (testing "whatever the printer is set to"
    (binding [*print-length* 1, *print-level* 1]
      (is (= {:tag 'float} (:result (check '(loop [i 0 s 16777216.0] (if c (recur (inc i) (n/* x (inc i))) (n/- (n/+ s 1.0) s)))))))))
  (testing "so its seed is refused at the carrier that it gets"
    (is (= [:constant-range]
           (map :reason (:undecided (check '(loop [i 0 s 1e50] (if c (recur (inc i) (loop [h 0.0] (if (neg? k) (recur (n/* x (inc i))) h))) s)))))))))

(deftest an-open-decimal-beside-an-integer-is-not-double-yet
  (doseq [form '[(loop [w x a 0.0 b 16777216.0] (if c (recur w w (n/+ b (n/+ k a))) (n/- (n/+ b 1.0) b)))
                 (loop [b 16777216.0 a 0.0 w x] (if c (recur (n/+ b (n/+ k a)) w w) (n/- (n/+ b 1.0) b)))]]
    (is (= {:tag 'float} (:result (check form))) (pr-str form)))
  (testing "nor is one that a function of any type returns"
    (is (= {:tag 'float} (:result (check '(loop [w x a 0.0 b 16777216.0] (if c (recur w w (n/+ b (identity a))) (n/- (n/+ b 1.0) b))))))))
  (testing "a branch has no type when they turn out to differ"
    (is (:unknown (:result (check '(loop [w x a 0.0 b 0.0] (if c (recur w w (if (neg? k) k a)) b)))))))
  (testing "but is when it stays literal"
    (is (= {:tag 'double} (:result (check '(loop [s 0.0] (if c (recur (n/+ s k)) s))))))
    (is (= {:tag 'double} (:result (check '(loop [a 0.0 b 0.0] (if c (recur 0.5 (if (neg? k) k a)) b))))))
    (is (= {:tag 'double} (:result (check '(loop [i 0 s 0.0] (if c (recur (inc i) k) s))))))))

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
               (range 80))))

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
  ;; `deftm` computes the types of `try`, `case`, `first` and host arithmetic itself.
  (doseq [[tree rule] (take 20 (for [seed (range 2000 2200)
                                     :let [tree (random-loop seed)]
                                     :when (not-any? #{:try :case :host :first} (operations tree))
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
