(ns raster.compiler.core.open-defects-test
  "Known defects of the checked frontend as executable claims
  (design/v0.3/package_C1a_consolidation.md, findings 2 and 3). Each pins
  today's result and the required one. A fix fails its claim here: move
  the required result into literal-test and delete the claim."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.core.checked-jvm :as checked-jvm]))

(defn- run [v & args]
  (let [{:keys [jvm declined]} (checked-jvm/prepare (r/resolve-deftm-var v {:on-miss :self}))]
    (if declined [:declined declined] (apply jvm args))))

(r/deftm direct [x :- Float y :- Double] :- Double
  (let [a 0.1] (n/+ (n/to-double (n/* a x)) (n/* a y))))
(r/deftm aliased [x :- Float y :- Double] :- Double
  (let [a 0.1 h a] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm shared-term [x :- Float y :- Double] :- Double
  (let [h (n/+ 0.1 0.2)] (n/+ (n/to-double (n/* h x)) (n/* h y))))
(r/deftm through-a-term [x :- Float k :- Long] :- Double
  (loop [i 0 a 0.0] (if (< i k) (recur (inc i) (n/+ a 0.1)) (n/* (n/+ a 0.1) x))))

(def ^:private float-tenth (double (float 0.1)))

(deftest a-literal-value-meets-a-float
  (is (= float-tenth (run #'direct (float 1) 0.0)))
  (doseq [[finding v args today required]
          [[2 #'aliased [(float 1) 0.0] 0.1 float-tenth]
           [2 #'shared-term [(float 1) 0.0] (+ 0.1 0.2) (double (float (+ 0.1 0.2)))]
           [3 #'through-a-term [(float 1) 1] 0.2 (double (float (+ 0.1 0.1)))]]]
    (is (not= today required))
    (is (= today (apply run v args))
        (str "Finding " finding " changed. If it is fixed, move the claim to literal-test."))))
