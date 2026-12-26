(ns raster.compiler.open-defects-test
  "Known defects of package C1a as executable claims
  (design/v0.3/package_C1a_consolidation.md). A claim is data:

    :finding   its number in the package
    :claim     what is computed
    :run       a function of no arguments
    :today     the outcome of the code as it is
    :required  the outcome the specification requires, or a predicate of it

  An outcome is {:value v}, {:refused reason} or {:threw class}, see
  `observe`. A claim passes while its defect is as described. When the
  required outcome appears it fails and says so: make the claim a plain
  test of the owner and delete it here."
  (:require [clojure.test :as t :refer [deftest is]]
            [raster.core :as r :refer [broadcast]]
            [raster.math]
            [raster.numeric :as n]
            [raster.par]
            [raster.compiler.core.closure :as closure]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.reverse :as rev]))

(defn- show
  "A value as data that `=` compares: an array with its tag, a float
  apart from a double, NaN equal to itself."
  [x]
  (cond (nil? x) nil
        (.isArray (class x)) (into [(symbol (str (.getSimpleName (.getComponentType (class x))) "s"))] (map show) x)
        (vector? x) (mapv show x)
        (instance? Float x) [:float (show (double x))]
        (and (double? x) (Double/isNaN x)) :NaN
        :else x))

(defn- observe
  "The outcome of `run`. A refusal is an exception whose data, or whose
  cause's data, has a :reason or :declined."
  [run]
  (try {:value (show (run))}
       (catch Throwable e
         (let [causes (take-while some? (iterate ex-cause e))]
           (if-let [reason (some #(or (:reason (ex-data %)) (:declined (ex-data %))) causes)]
             {:refused reason}
             {:threw (symbol (.getName (class (last causes))))})))))

(defn- refused-for
  "Requires a refusal for one of `reasons`."
  [& reasons]
  (fn [outcome] (contains? (set reasons) (:refused outcome))))

(defn- verdict [{:keys [today required]} outcome]
  (cond (if (fn? required) (required outcome) (= required outcome)) :fixed
        (= today outcome) :open
        :else :changed))

(defn- check! [{:keys [finding claim run today] :as c}]
  (let [outcome (observe run)
        verdict (verdict c outcome)]
    (t/do-report
     {:type (if (= :open verdict) :pass :fail)
      :message (str "Finding " finding ", " claim ": "
                    (case verdict
                      :open "open"
                      :fixed "the defect is fixed. Make the claim a plain test and delete it here."
                      :changed "neither today's nor the required outcome."))
      :expected today :actual outcome})))

(deftest verdicts
  (let [c {:today {:value 1} :required {:value 2}}
        refusal {:today {:value 1} :required (refused-for :size)}]
    (is (= [:open :fixed :changed :changed]
           (map #(verdict c %) [{:value 1} {:value 2} {:value 3} {:refused :size}])))
    (is (= [:open :fixed :changed :changed]
           (map #(verdict refusal %) [{:value 1} {:refused :size} {:refused :alias} {:threw 'java.lang.Error}])))
    (is (= [{:value '[longs 0 1]} {:value [:float :NaN]} {:refused :size} {:refused :size}
            {:threw 'java.lang.ArithmeticException}]
           (map observe [#(long-array [0 1]) #(float ##NaN) #(throw (ex-info "" {:reason :size}))
                         #(throw (RuntimeException. (ex-info "" {:declined :size}))) #(quot 1 0)])))))

(defn- in-fresh-namespace
  "Evaluate `forms` in a namespace of their own, call `f` with a function
  that evaluates one more form there, and remove the namespace."
  [forms f]
  (let [home (create-ns (gensym "raster.compiler.open-defects-fixture"))
        run #(binding [*ns* home] (eval %))]
    (try (binding [*ns* home]
           (refer 'clojure.core)
           (require '[raster.core :refer [deftm broadcast reduce!]] '[raster.numeric :as n]))
         (run! run forms)
         (f run)
         (finally (remove-ns (ns-name home))))))

(defn- function
  "The compiled function, or the decline thrown."
  [result]
  (let [f (if (map? result) (:fn result) result)]
    (or f (throw (ex-info "Declined" result)))))

(defn- maps
  "Maps in a chain over input `in` of extent `n`; each expression reads
  the element a."
  [in n outputs & expressions]
  (let [rows (mapv #(symbol (str "y" %)) (range (count expressions)))
        ids (mapv #(symbol (str "m" %)) (range (count expressions)))
        t (fixture/tensor [n])]
    (list 'soac-program
          {:inputs [in] :effects #{} :sizes (if (symbol? n) [n] [])
           :values (into {in t} (map #(vector % t)) rows)
           :equations (zipmap ids (repeat {:effects #{} :aliases {}}))}
          (mapv (fn [id row from e]
                  (list '= id [row] (list 'map {:index 'k :extent n} [from] []
                                          (list 'lambda '[a] (list 'region [] [e])))))
                ids rows (cons in rows) expressions)
          outputs)))

(def ^:private twice '(raster.numeric/+ a a))
(def ^:private square '(raster.numeric/* a a))

;; 4. A compiled staged function after its source is redefined.

(defn- versioned [offset]
  (list 'deftm 'versioned
        (list 'All '[T] '[xs :- (Array T)] :- 'T
              (list 'n/+ offset '(reduce! [a 0.0] [xs] (n/+ a xs))))))

(defn- after-redefinition []
  (in-fresh-namespace
   [(versioned 3.0)]
   (fn [run]
     (let [v (run '(var versioned))
           f (function (jvm/compile-staged v :dtype :double))
           xs (double-array [1 2])]
       (is (= 6.0 (f xs) (v xs)))
       (run (versioned 9.0))
       (is (= 12.0 (v xs)))
       (f xs)))))

(def ^:private redefinition
  [{:finding 4 :claim "a compiled staged function after a redefinition"
    :run after-redefinition :today {:value 6.0}
    ;; The contract is open: the new answer or a refusal.
    :required #(or (= {:value 12.0} %) ((refused-for :stale-source) %))}])

;; 5. A dead equation that cannot be evaluated: round returns a long,
;; which no double row holds.

(def ^:private dead-failure
  (let [p (maps 'x 1 '[x] '(raster.math/round a) 'a)]
    [{:finding 5 :claim "a dead equation with a result of another carrier, interpreted and compiled"
      :run (fn [] [(observe #(ir/interpret p [[3.3]]))
                   (observe #((function (jvm/compile-program p)) (double-array [3.3])))])
      :today {:value [{:refused :result-carrier} {:value '[doubles 3.3]}]}
      ;; Refused by both, when it runs or when it is validated.
      :required (fn [{[interpreted compiled] :value}]
                  (and (= interpreted compiled)
                       ((refused-for :result-carrier :operation-dtype) interpreted)))}]))

;; 6. Names of a program that a pass or the JVM also uses.

(defn- through [pass p & args]
  #(ir/interpret (pass p) (vec args)))

(def ^:private size-names
  ;; [pass size expressions arguments result]
  (for [[pass label names expressions args result]
        [[fusion/fuse "fusion" '[i s0] [twice twice] [[2.0]] [[8.0]]]
         [f/jvp "jvp" '[s0] [twice twice] [[2.0] [1.0]] [[8.0] [4.0]]]
         [rev/vjp "vjp" '[i d0] [twice twice] [[2.0] [1.0]] [[8.0] [4.0]]]
         ;; The derivative of a product reads the primal parameter p0.
         [rev/vjp "vjp" '[p0] [square] [[2.0] [1.0]] [[4.0] [4.0]]]]
        n (cons 'n names)
        :let [last-row [(symbol (str "y" (dec (count expressions))))]]]
    {:name n :label label :result {:value result}
     :run (apply through pass (apply maps 'x n last-row expressions) args)}))

(deftest an-ordinary-size-name
  (doseq [{:keys [name label run result]} size-names :when (= 'n name)]
    (is (= result (observe run)) label)))

(def ^:private names
  (concat
   (for [{:keys [name label run result]} size-names :when (not= 'n name)]
     {:finding 6 :claim (str label " of a program with the size " name)
      :run run :today {:refused :size} :required result})
   (for [[input today] '[[a.b java.lang.ClassFormatError] [& clojure.lang.ExceptionInfo]]]
     {:finding 6 :claim (str "compilation of a program with the input " input)
      :run #((function (jvm/compile-program (maps input 'n '[y0] twice))) (double-array [2.0]))
      :today {:threw today} :required {:value '[doubles 4.0]}})))

;; 7. A constant extent has to be an index of the JVM. These programs
;; allocate nothing at that extent.

(defn- counted
  "`y` is `start` after `n` steps that keep it."
  [n]
  (list 'soac-program
        {:inputs '[start] :effects #{} :sizes [] :values (zipmap '[start y] (repeat (fixture/tensor [])))
         :equations {'m {:effects #{} :aliases {}}}}
        [(list '= 'm '[y]
               (list 'reduce {:index 'k :extent n :order :left :accumulators '[a]
                              :identities '[start] :dtypes [:double]}
                     [] [] '(lambda [a] (region [] [a]))))]
        '[y]))

(defn- beside-dead-maps
  "`counted` for one step, and two maps over `n` that fusion removes."
  [n]
  (let [[tag facts body outputs] (counted 1)
        constant (fn [id row from]
                   (list '= id [row] (list 'map {:index 'k :extent n} from []
                                           (list 'lambda from '(region [] [1.0])))))]
    (list tag (-> facts
                  (update :values into (zipmap '[u v] (repeat (fixture/tensor [n]))))
                  (update :equations into (zipmap '[d0 d1] (repeat {:effects #{} :aliases {}}))))
          (into [(constant 'd0 'u []) (constant 'd1 'v '[u])] body)
          outputs)))

(def ^:private extents
  (for [[claim program today] [["" counted {:threw 'java.lang.ArithmeticException}]
                               [" of an equation that fusion removes" beside-dead-maps {:value 0.5}]]]
    {:finding 7 :claim (str "compilation at the extent 2^31" claim)
     :run #(let [f (function (jvm/compile-program (program 2147483648)))]
             {:compiled (observe (fn [] (f 0.5)))})
     :today {:value {:compiled today}}
     ;; Refused before a rewrite can remove the equation.
     :required (refused-for :extent :size :domain)}))

(deftest the-largest-extent-compiles
  (doseq [program [counted beside-dead-maps]]
    (is (fn? (jvm/compile-program (program 2147483647))))))

;; 8. The derivative of a product with a literal, at infinity.

(defn- slope [pass expression x]
  #(first (last (ir/interpret (pass (maps 'x 1 '[y0] expression)) [[x] [1.0]]))))

(def ^:private scaled '[(raster.numeric/* a 2.0) (raster.numeric/* 2.0 a)])

(deftest reverse-of-a-literal-factor-at-infinity
  (doseq [e scaled x [##Inf ##-Inf]]
    (is (= {:value 2.0} (observe (slope rev/vjp e x))) (pr-str e x))))

(def ^:private at-infinity
  (for [e scaled x [##Inf ##-Inf]]
    {:finding 8 :claim (str "jvp of " (pr-str e) " at " x)
     :run (slope f/jvp e x) :today {:value :NaN} :required {:value 2.0}}))

;; 9. The inherited routes: the lazy JIT and compile-aot.

(r/deftm halves [xs :- (Array long)] (broadcast [xs] (n/* 0.5 xs)))
(r/deftm sums (All [T] [xs :- (Array T) ys :- (Array T)] :- (Array T) (broadcast [xs ys] (n/+ xs ys))))

(def ^:private routes
  {"lazy" (fn [v & _] v)
   "aot" (fn [v & options] (apply jvm/compile-aot v options))})

(defn- two-carries [route]
  (in-fresh-namespace
   '[(deftm two-carries [xs :- (Array double)] :- Double
       (reduce! [a 0.0 b 0.0] [xs] (n/+ a xs)))]
   (fn [run] ((route (run '(var two-carries))) (double-array [1 2])))))

(def ^:private inherited
  (mapcat
   (fn [[label route]]
     [{:finding 9 :claim (str label ": a decimal literal over an integer array")
       :run #((route #'halves) (long-array [1 3]))
       :today {:value '[longs 0 0]} :required {:value '[doubles 0.5 1.5]}}
      {:finding 9 :claim (str label ": a second array that is longer")
       :run #((route #'sums :dtype :double) (double-array [1 2]) (double-array [10 20 30]))
       :today {:value '[doubles 11.0 22.0]} :required (refused-for :size)}
      {:finding 9 :claim (str label ": a second array that is shorter")
       :run #((route #'sums :dtype :double) (double-array [1 2 3]) (double-array [10 20]))
       :today {:threw 'java.lang.ArrayIndexOutOfBoundsException} :required (refused-for :size)}
      ;; Refused at the definition or at the call.
      {:finding 9 :claim (str label ": reduce! with two accumulators and one result")
       :run #(two-carries route)
       :today {:value 3.0} :required (refused-for :arity :accumulators)}])
   routes))

;; 10. The parameters of the helpers that the JVM backend outlines.

(defn- helper-tags
  "The parameter tags of each hoisted helper of a program, and the result
  of one call."
  [program & args]
  (let [seen (atom nil) hoist closure/hoist-and-compile
        f (with-redefs [closure/hoist-and-compile (fn [& xs] (reset! seen (apply hoist xs)))]
            (binding [*err* (java.io.StringWriter.)] (function (jvm/compile-program program))))]
    {:result (show (apply f args))
     :parameters (vec (sort-by pr-str (map #(mapv (comp :tag meta) (:params %)) (vals (:helper-map @seen)))))}))

(def ^:private captures
  (let [p (@#'ft/program
           '[[e0 [a] reduce {:index i :extent n :order :left :accumulators [r] :dtypes [:double] :identities [0.0]}
              [x] [] [r x] [(+ r x)]]
             [e1 [b] map {:index i :extent n} [y] [a] [u v] [(+ u v)]]] '[b])
        helpers #(helper-tags p (double-array [5]) (double-array [2]) (double-array 0) 0.0 (long-array 1))]
    [{:finding 10 :claim "the parameter tags of a helper that captures a fold result"
      :run helpers
      :today {:value {:result '[doubles 7.0] :parameters '[[doubles doubles Object doubles] [doubles doubles] [doubles longs] [doubles]]}}
      :required (fn [{{:keys [result parameters]} :value}]
                  (let [tags (set (flatten parameters))]
                    (and (= '[doubles 7.0] result) (tags 'double) (not (tags 'Object)) (not (tags nil)))))}]))

(deftest open-claims
  (run! check! (concat redefinition dead-failure names extents at-infinity inherited captures)))
