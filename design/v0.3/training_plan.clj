(ns training-plan
  "One projection step, parameterized by the implementations of its operations."
  (:require [command-plan :as plan]))

(defn schedule [m k n]
  (let [fp (fn [size] {:dtype :float :elements size})
        bf (fn [size] {:dtype :bf16 :elements size})]
    (plan/schedule
     {:values {:current (fp (* m k)) :x (bf (* n k)) :target (fp (* m n))
               :weight (bf (* m k)) :y (fp (* m n)) :seed (bf (* m n))
               :dx (fp (* n k)) :dw (fp (* m k)) :next (fp (* m k))}
      :inputs [:current :x :target]
      :commands [{:op :round-bf16 :reads [:current] :write :weight}
                 {:op :projection :reads [:weight :x] :write :y}
                 {:op :residual-bf16 :reads [:y :target] :write :seed}
                 {:op :input-gradient :reads [:seed :weight] :write :dx}
                 {:op :weight-gradient :reads [:seed :x] :write :dw}
                 {:op :sgd :reads [:current :dw] :write :next}]
      :exports [:weight :y :seed :dx :dw :next]})))
