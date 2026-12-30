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
  (:require [clojure.test :as t :refer [deftest is]]))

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
