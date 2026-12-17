(ns contraction-fixtures
  (:require [joint :as j]))

(defn projection [m k]
  (j/extend-graph {:dtype :float :nodes []}
                  (fn [emit]
                    (let [x (emit :input [] k)
                          w (emit :input [] (* m k))]
                      [(j/matvec emit m k w x)]))))

(def ports
  {0 {:encoding :bf16 :layout :lane-major}
   1 {:encoding :bf16 :layout :shared}})

(defn request [device n arithmetic]
  {:lanes n :device device :arithmetic arithmetic :ports ports})
