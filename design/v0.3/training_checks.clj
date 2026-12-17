(ns training-checks
  (:require [clojure.test :refer [is]]
            [training-cpu :as cpu :refer [packed]]))

(defn- step [m k n rate x target current]
  (let [{:keys [y weight seed next] :as result} (cpu/step m k n rate x target current)
        residual (mapv #(float (- %1 %2)) y target)]
    (assoc result :weight (packed weight) :seed (packed seed) :master next
           :loss (* 0.5 (reduce + (map #(* % %) residual))))))

(defn- dataset [m k n]
  (let [rng (java.util.Random. 721)
        draw (fn [len scale] (vec (repeatedly len #(float (/ (- (.nextInt rng 31) 15) scale)))))]
    [(draw (* n k) 32.0) (draw (* m n) 64.0) (draw (* m k) 128.0)]))

(defn check-steps [train! mode m k n steps]
  (let [[x target current] (dataset m k n)
        inputs {:x (packed x) :target (float-array target) :current (float-array current)}
        rate (float 0.0078125)
        observed (train! m k n rate inputs steps #{1 2 steps})
        reference (take steps (rest (iterate #(step m k n rate x target (:master %))
                                             {:master current})))
        losses (mapv :loss reference)]
    (is (= #{1 2 steps} (set (keys observed))))
    (is (= steps (count (:replay-ns (meta observed)))))
    (doseq [[i snapshot] observed
            :let [expected (nth reference (dec i))]]
      (doseq [id [:weight :seed]]
        (is (java.util.Arrays/equals ^bytes (expected id) ^bytes (snapshot id)) [i id]))
      (doseq [id [:y :dx :dw :master]
              :let [actual (snapshot (if (= id :master) (if (odd? i) :next :current) id))
                    error (reduce max (map #(abs (- %1 %2)) (expected id) actual))]]
        (is (< error 1e-5) [i id error])))
    (let [measured (mapv (fn [i]
                           (* 0.5 (reduce + (map (fn [y t] (let [d (- y t)] (* d d)))
                                                 (:y (observed i)) target))))
                         (sort (keys observed)))]
      (is (apply > measured))
      (prn {:mode mode :shape [m k n] :snapshot-losses measured}))
    (is (apply > losses))))
