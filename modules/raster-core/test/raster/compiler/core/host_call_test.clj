(ns raster.compiler.core.host-call-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core]
            [typed.cljc.analyzer.ast :as ast]
            [raster.compiler.core.typed-calls :as typed-calls]
            [raster.compiler.core.typed-program :as typed-program]))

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
      (let [{:keys [ast] :as program} (typed-program/check-program {:params '[x] :annotations [ann] :body [body] :ns 'user})
            {:keys [definition tags]} (some ::typed-calls/call (tree-seq (comp seq ast/children) ast/children ast))]
        (is (= {:tag result} (:result program)))
        (is (= [] (:failures program)))
        (is (= (repeat (count (rest body)) parameter) tags))
        (is (= (map str tags) (map #(.getName ^Class %) (.getParameterTypes ^java.lang.reflect.Method definition))))
        (is (= (str result) (.getName (.getReturnType ^java.lang.reflect.Method definition))))))))
