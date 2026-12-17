(ns contraction-sources
  (:require [joint :as j] [joint-plan :as plan] [clojure.java.io :as io]))

(defn contraction [rows cols]
  (j/extend-graph {:dtype :float :nodes []}
                  (fn [emit]
                    (let [x (emit :input [] cols)
                          w (emit :input [] (* rows cols))]
                      [(j/matvec emit rows cols w x)]))))

(let [[dir & args] *command-line-args*
      [rows cols] (map parse-long args)
      g (contraction rows cols)
      opts {:parallel? true :streams [[[0 cols]] [[1 (* rows cols)]]]
            :shared-streams #{1} :stream-encodings [:plain :bf16]}
      emit (fn [key options]
             (spit (io/file dir (str key ".cl"))
                   (plan/source (plan/plan g (merge opts options)) :opencl)))]
  (doseq [tile (distinct [1 32 128 rows])
          :when (zero? (rem rows tile))]
    (emit tile {:transposes (if (= tile 1) {} {1 [tile cols]})}))
  (doseq [n (map parse-long (drop 2 args))
          :when (<= 1 n 32)]
    (emit (str "tree-" n) {:sum-policy :unordered :reduction {:lanes n :width 64}
                           :transposes {0 [cols n]}})))
(shutdown-agents)
