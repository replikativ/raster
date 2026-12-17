(ns raster.compiler.passes.checkpoint-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.passes.checkpoint :as cp]
            [raster.compiler.passes.reverse :as rev]
            [raster.compiler.ir.ordered-test :as fixture]))

(defn product [n]
  (let [v (fixture/tensor [n]) s (fixture/tensor [])]
    (list 'soac-program
          {:inputs '[x init] :values {'x v 'init s 'total s}
           :effects #{} :equations {'e {:effects #{} :aliases {}}}}
          [(list '= 'e '[total]
                 (list 'scan {:extent n :index 'i :order :left :identities '[init]
                              :accumulators '[a] :dtypes [:double]}
                       '[x] [] '(lambda [a x] (region [] [(raster.numeric/* a x)]))))]
          '[total])))

(deftest capacity
  (doseq [n [1 2 3 4 7 13 64 65 101 4097 65537]]
    (let [d (rev/vjp (product n))
          bytes (* 8 (apply min (for [b (range 1 (inc n))] (+ b (quot (dec n) b)))))
          s (cp/plan d bytes)]
      (is (= bytes (:array-bytes s)))
      (is (= :array-budget (:reason (cp/plan d (dec bytes)))))
      (is (= (* n 8) (:full-bytes s)))))
  (is (= :scan-pair (:reason (cp/plan (rev/vjp (product 0)) 100)))))

(deftest region-boundaries
  (let [[tag facts body outs :as d] (rev/vjp (product 25))
        tape (second (nth (first body) 2))
        escaped (list tag facts body (conj outs tape))
        [{:keys [program ids]}] (cp/regions d)]
    (is (= ids (mapv second body)))
    (is (= outs (last program)))
    (is (= (mapv #(hash-map :equation %) body) (cp/regions escaped)))))
