(ns raster.compiler.core.host-call-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core]
            [raster.compiler.core.inference :as inf]))

(deftest typed-host-signatures
  (doseq [[ann body parameter result]
          '[[Long (Math/abs x) long long]
            [Double (Math/abs x) double double]
            [Double (Math/round x) double long]
            [Float (Math/round x) float int]
            [Long (Math/min x x) long long]
            [Double (StrictMath/abs x) double double]
            [Double (Math/sin x) double double]
            [Long (Math/sqrt (double x)) double double]
            [Long (Math/abs (inc x)) long long]]]
    (testing (str ann " " body)
      (let [r (inf/check-method-form 'probe '[x] [ann] [body] *ns*)
            call (get-in r [:checked-ast :methods 0 :body :ret])]
        (is (nil? (:ex r)))
        (is (empty? (:type-errors r)))
        (is (= :static-call (:op call)))
        (is (true? (:validated? call)))
        (is (= result (inf/checked-node-tag call)))
        (is (= (repeat (count (rest body)) (str parameter))
               (map #(some-> % :tag .getName) (:args call))))))))
