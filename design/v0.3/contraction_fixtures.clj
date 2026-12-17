(ns contraction-fixtures
  (:require [joint :as j] [contraction-cuda :as cuda]))

(defn projection [m k]
  (j/extend-graph {:dtype :float :nodes []}
                  (fn [emit]
                    (let [x (emit :input [] k)
                          w (emit :input [] (* m k))]
                      [(j/matvec emit m k w x)]))))

(defn request [device n]
  {:lanes n :device device :arithmetic cuda/mma-policy
   :ports {0 {:encoding :bf16 :layout :lane-major}
           1 {:encoding :bf16 :layout :shared}}})
