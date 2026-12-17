(ns contraction-driver
  (:require [contraction-fixtures :refer [projection request]]
            [contraction-cuda :as cuda] [clojure.java.io :as io] [clojure.string :as str]))

(let [[dir & args] *command-line-args*
      pull? (= "--pull" (first args))
      [m k sm warp threads shared grid & batches] (map parse-long (if pull? (rest args) args))
      device {:sm sm :warp-size warp :max-threads threads :max-shared shared :max-grid grid}
      graph (projection m k)]
  (doseq [n batches port (if pull? [nil 0 1] [nil])]
    (let [req (cond-> (request device n cuda/mma-policy) port (assoc :pull {:port port :seed-encoding :bf16}))
          {:keys [source schedule] :as compiled} (cuda/compile-best graph req)
          {:keys [blocks threads shared-bytes ports shape transpose fallback]} schedule
          stem (str n (when port (str "-d" port)))
          manifest (concat [blocks threads shared-bytes] shape (map #(if % 1 0) transpose)
                           (map #(if (= % :seed) "seed" %) ports) [(name (or fallback :mma))])]
      (spit (io/file dir (str stem ".edn")) (pr-str (dissoc compiled :source)))
      (spit (io/file dir (str stem ".cu")) source)
      (spit (io/file dir (str stem ".launch")) (str/join " " manifest)))))
(shutdown-agents)
