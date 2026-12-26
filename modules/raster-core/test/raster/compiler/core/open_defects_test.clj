(ns raster.compiler.core.open-defects-test
  "Known defects of the checked frontend as executable claims
  (design/v0.3/package_C1a_consolidation.md, findings 2 and 3). A claim is
  data: what is computed, today's outcome and the required one. It passes
  while its defect is as described. When the required outcome appears it
  fails and says so: move it into literal-test as a plain test and delete
  it here."
  (:require [clojure.test :as t :refer [deftest is]]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.core.checked-jvm :as checked-jvm]))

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

(defn- check! [{:keys [finding claim method args today] :as c}]
  (let [outcome (observe method args)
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

(defn- tenths
  "0.1 added `k` times to 0.0, each sum passed through `cast`."
  [cast k]
  (nth (iterate #(cast (+ % 0.1)) 0.0) k))

(def ^:private rounded #(double (float %)))

(def ^:private claims
  (concat
   [{:finding 2 :claim "an alias of a literal meets a float"
     :method #'aliased :args [(float 1) 0.0]
     :today {:value 0.1} :required {:value 0.10000000149011612}}
    {:finding 2 :claim "a shared term of literals meets a float"
     :method #'shared-term :args [(float 1) 0.0]
     :today {:value 0.30000000000000004} :required {:value 0.30000001192092896}}]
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
  (run! check! claims))
