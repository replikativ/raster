(ns joint-examples
  (:require [joint :as j]))

(defn least-squares [rows cols]
  (j/program [(* rows cols) cols rows]
             (fn [e [a x neg-y]]
               (let [pred (j/matvec e rows cols a x)
                     err (e :add [pred neg-y] nil)
                     square (e :multiply [err err] nil)]
                 [(e :scatter [square] (j/projection 1 1 rows))]))))

;; Data include negated observations. A seed of -1/2 yields the parameter
;; score of an independent unit-variance Gaussian likelihood.
(defn optimizer [rows cols]
  (let [loss (least-squares rows cols)
        {:keys [joint]} (j/derive loss [1] :pull)
        [value gradient] (:outs joint)
        step (j/extend-graph
              joint (fn [e]
                      (let [rate (e :input [] 1)
                            rates (e :gather [rate] (j/projection 1 1 cols))
                            delta (e :multiply [gradient rates] nil)
                            x (e :add [1 delta] nil)]
                        [value x])))]
    {:graph step :feedback {1 (second (:outs step))}}))

(defn irregular []
  (j/program [4 3]
             (fn [e [x weights]]
               (let [g (e :gather [x] (j/indexed 4 [3 0 3 2 1 1]))
                     s (e :scan [g] :prefix)
                     v (e :scatter [s] (j/indexed 3 [1 0 1 2 0 0]))
                     y (e :multiply [v weights] nil)]
                 [y (e :add [y v] nil)]))))
