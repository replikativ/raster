(ns contraction-driver
  (:require [contraction-fixtures :refer [projection request]]
            [contraction-cuda :as cuda] [clojure.java.io :as io]))

(let [[dir & args] *command-line-args*
      [m k sm warp threads shared grid & batches] (map parse-long args)
      device {:sm sm :warp-size warp :max-threads threads :max-shared shared :max-grid grid}]
  (doseq [n batches]
    (let [{:keys [source schedule] :as compiled}
          (cuda/compile-graph (projection m k) (request device n))
          {:keys [blocks threads shared-bytes ports]} schedule]
      (when-not (= [1 0] ports) (throw (ex-info "Unexpected benchmark ABI" schedule)))
      (spit (io/file dir (str n ".edn")) (pr-str (dissoc compiled :source)))
      (spit (io/file dir (str n ".cu")) source)
      (spit (io/file dir (str n ".launch")) (str blocks " " threads " " shared-bytes)))))
(shutdown-agents)
