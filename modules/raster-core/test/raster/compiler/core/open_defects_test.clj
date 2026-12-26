(ns raster.compiler.core.open-defects-test
  "Known defects of literal typing as executable claims
  (design/v0.3/package_C1a_consolidation.md, findings 2 and 3) and of the
  typed program (design/v0.3/typed-program.md). A claim is data: what is
  computed, today's outcome and the required one. It passes while its defect
  is as described. When the required outcome appears it fails and says so:
  move it into literal-test as a plain test and delete it here."
  (:require [clojure.test :as t :refer [deftest is]]
            [raster.arrays :as arrays]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.core.checked-jvm :as checked-jvm]
            [raster.compiler.core.specialize :as specialize]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]))

(defn- observe
  "The outcome of the checked method of `v`: {:value v}, {:refused reason}
  or {:threw class}."
  [v args]
  (try (let [{:keys [jvm declined]} (checked-jvm/prepare (r/resolve-deftm-var v {:on-miss :self}))]
         (if declined {:refused declined} {:value (apply jvm args)}))
       (catch Throwable e
         (if-let [reason (or (:reason (ex-data e)) (:declined (ex-data e)))]
           {:refused reason}
           {:threw (symbol (.getName (class e)))}))))

(defn- verdict [{:keys [today required]} outcome]
  (condp = outcome required :fixed today :open :changed))

(defn- check! [{:keys [finding claim method args call today] :as c}]
  (let [outcome (if call {:value (call)} (observe method args))
        verdict (verdict c outcome)]
    (t/do-report
     {:type (if (= :open verdict) :pass :fail)
      :message (str "Finding " finding ", " claim ": "
                    (case verdict
                      :open "open"
                      :fixed "the defect is fixed. Move the claim to literal-test."
                      :changed "neither today's nor the required outcome."))
      :expected today :actual outcome})))

(deftest verdicts
  (is (= [:open :fixed :changed :changed]
         (map #(verdict {:today {:value 1.0} :required {:value 2.0}} %)
              [{:value 1.0} {:value 2.0} {:value 3.0} {:refused :checker}]))))

(r/deftm direct [x :- Float y :- Double] :- Double
  (let [a 0.1] (n/+ (n/to-double (n/* a x)) (n/* a y))))
(r/deftm aliased [x :- Float y :- Double] :- Double
  (let [a 0.1 h a] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm shared-term [x :- Float y :- Double] :- Double
  (let [h (n/+ 0.1 0.2)] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm through-a-term [x :- Float k :- Long] :- Double
  (loop [i 0 a 0.0] (if (< i k) (recur (inc i) (n/+ a 0.1)) (n/to-double (n/* (n/+ a 0.1) x)))))

(r/deftm weigh [xs :- (Array Object) w :- (Array float)]
  (loop [i 0 acc 0.0]
    (if (n/< i (arrays/alength w)) (recur (inc i) (n/+ acc (n/* 0.1 (arrays/aget w i)))) acc)))

(def ^:private weights [(object-array ["a"]) (float-array [1 2 3])])

(defn- weigh-specialized []
  (let [name (specialize/specialize-fn! #'weigh {:element-type 'String :element-class String})]
    (apply (ns-resolve 'raster.compiler.core.open-defects-test name) weights)))

(defn- tenths
  "0.1 added `k` times to 0.0, each sum passed through `cast`."
  [cast k]
  (nth (iterate #(cast (+ % 0.1)) 0.0) k))

(def ^:private rounded #(double (float %)))

;; ---- the typed program ---------------------------------------------


(defn- program [form]
  (typed-program/check-expression '{x float y double k long c boolean bs bytes ss shorts} form
                                  'raster.compiler.core.open-defects-test))

(defn- answer
  "What the check of a form says: the class or kind of its value and why
  literals in it are undecided, for the form and again for its converted source."
  [form]
  (for [source [form (first (typed-source/source (program form)))] :let [{:keys [result undecided]} (program source)]]
    (or (seq (map :reason undecided)) (:tag result) result)))

(defn- run-as-written
  "The value of the converted source of a form that Clojure compiles."
  [form]
  (binding [*ns* (the-ns 'raster.compiler.core.open-defects-test)]
    ((eval (list 'fn '[x c] (first (typed-source/source (program form))))) (float 1) false)))

(def ^:private typed-program-claims
  [{:claim "a float that a later initial value has stays one in a slot that Clojure compiles"
    :call #(mapv class (run-as-written '(loop [a 0.1 b (Math/abs a)] (if c (recur x b) [a b]))))
    :today {:value [Float Double]} :required {:value [Float Float]}}
   ;; The bytecode compiler carries a byte as an int and boxes it as one.
   {:claim "a method that declares a Byte returns one"
    :call #(vector (:tag (:result (program '(arrays/aget bs 0)))) (class (arrays/aget (byte-array 1) 0)))
    :today {:value ['byte Integer]} :required {:value ['byte Byte]}}
   ;; The method of `aget` for arrays of objects has the parameter Object.
   {:claim "an array that `aget` cannot read has no method"
    :call #(answer '(arrays/aget ss 0))
    :today {:value (repeat 2 {:unknown :undeclared})} :required {:value '[(:no-method) (:no-method)]}}])

(def ^:private claims
  (concat
   [{:finding 2 :claim "an alias of a literal meets a float"
     :method #'aliased :args [(float 1) 0.0]
     :today {:value 0.1} :required {:value 0.10000000149011612}}
    {:finding 2 :claim "a shared term of literals meets a float"
     :method #'shared-term :args [(float 1) 0.0]
     :today {:value 0.30000000000000004} :required {:value 0.30000001192092896}}]
   ;; Without a declared result the JVM routes compute these at double. An
   ;; ordinary call and an element specialization must change together.
   (for [[route call] {"an ordinary call" #(apply weigh weights)
                       "an element specialization" weigh-specialized}]
     {:finding 2 :claim (str "literals meet a float array in " route)
      :call call :today {:value 0.6000000000000001} :required {:value (float 0.6)}})
   ;; The carry of literals stays double. The product is at float.
   (for [k [1 1000]]
     {:finding 3 :claim (str "a carry of literals meets a float after " k " steps")
      :method #'through-a-term :args [(float 1) k]
      :today {:value (tenths identity (inc k))}
      :required {:value (rounded (tenths identity (inc k)))}})))

(deftest a-literal-meets-a-float
  (is (= {:value 0.10000000149011612} (observe #'direct [(float 1) 0.0]))))

(deftest the-long-carry-shows-where-it-rounds
  ;; Double throughout, double rounded once, and float at every step differ.
  (is (= 3 (count (set [(tenths identity 1001) (rounded (tenths identity 1001)) (tenths rounded 1001)])))))

(deftest open-claims
  (run! check! claims)
  (run! check! (map #(assoc % :finding "of the typed program") typed-program-claims)))
