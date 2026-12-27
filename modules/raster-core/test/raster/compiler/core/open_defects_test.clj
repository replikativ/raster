(ns raster.compiler.core.open-defects-test
  "Known defects of the typed program (design/v0.3/typed-program.md) as
  executable claims. A claim is data: what is
  computed, today's outcome and the required one. It passes while its defect
  is as described. When the required outcome appears it fails and says so:
  move it into literal-test as a plain test and delete it here."
  (:require [clojure.test :as t :refer [deftest is]]
            [raster.arrays :as arrays]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]))

(defn- verdict [{:keys [today required]} outcome]
  (condp = outcome required :fixed today :open :changed))

(defn- check! [{:keys [claim call today] :as c}]
  (let [outcome {:value (call)}
        verdict (verdict c outcome)]
    (t/do-report
     {:type (if (= :open verdict) :pass :fail)
      :message (str claim ": "
                    (case verdict
                      :open "open"
                      :fixed "the defect is fixed. Move the claim to literal-test."
                      :changed "neither today's nor the required outcome."))
      :expected today :actual outcome})))

(deftest verdicts
  (is (= [:open :fixed :changed :changed]
         (map #(verdict {:today {:value 1.0} :required {:value 2.0}} %)
              [{:value 1.0} {:value 2.0} {:value 3.0} {:refused :checker}]))))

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

(def ^:private claims
  [{:claim "a float that a later initial value has stays one in a slot that Clojure compiles"
    :call #(mapv class (run-as-written '(loop [a 0.1 b (Math/abs a)] (if c (recur x b) [a b]))))
    :today {:value [Float Double]} :required {:value [Float Float]}}
   ;; The method of `aget` for arrays of objects has the parameter Object.
   {:claim "an array that `aget` cannot read has no method"
    :call #(answer '(arrays/aget ss 0))
    :today {:value (repeat 2 {:unknown :undeclared})} :required {:value '[(:no-method) (:no-method)]}}])

(deftest open-claims
  (run! check! claims))
