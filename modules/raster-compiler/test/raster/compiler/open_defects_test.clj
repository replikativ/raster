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
            [raster.math]
            [raster.numeric]
            [raster.par]
            [raster.compiler.core.closure :as closure]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.fusion-test :as ft]))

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

(defn- function
  "The compiled function, or the decline thrown."
  [result]
  (let [f (if (map? result) (:fn result) result)]
    (or f (throw (ex-info "Declined" result)))))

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

;; 13. The start of a fold that is a literal has no tangent, but the carry of
;; the tangent starts at a number.

(def ^:private seeds
  (let [p (@#'ft/program
           '[[e0 [a] reduce {:index i :extent n :order :left :accumulators [r] :dtypes [:double] :identities [2.0]}
              [x] [] [r x] [(* r x)]]] '[a])]
    [{:finding 13 :claim "the derivative of `(* 2.0 x)` at infinity, computed by a fold"
      :run #(ir/interpret (forward/jvp p) [[##Inf] [0.0] [0.0] 0.0 [0] [1.0] [0.0] [0.0] 0.0])
      :today {:value [##Inf :NaN]}
      :required {:value [##Inf 2.0]}}]))

(deftest open-claims
  (run! check! (concat captures seeds)))
