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
                 (list 'reduce {:axes [] :over [['i n]] :order :left :identities '[init] :dtypes [:double]}
                       '[[x [i]]] '(lambda [a x] (region [] [(raster.numeric/* a x)]))))]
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

(defn- partitions [n]
  (if (zero? n) [[]]
    (for [k (range 1 (inc n)) tail (partitions (- n k))]
      (cons k tail))))

(deftest optimal-trajectory-partition
  ;; Enumerate actual call costs independently of the planner. Forward
  ;; overwrites no inputs. On replay the incoming seed is also live.
  (doseq [n (range 1 11) [f r] [[11 19] [19 11] [19 20]] mask [0 3]]
    (let [costs {:state-bytes 3 :mask-bytes mask :forward-bytes f :reverse-bytes r}
          peak (fn [lengths]
                 (apply max (for [[j l] (map-indexed vector lengths)
                                  i (range l)]
                              (max (+ f (* 3 (+ j (min 1 i))))
                                   (if (pos? i) (+ f mask (* 3 (+ j i))) 0)
                                   (+ r (* 3 (+ j i)))))))
          all (mapv #(vector (peak %) (- n (count %))) (partitions n))]
      (doseq [budget (range 18 (+ 20 (* 3 n))) replays (range (inc n))]
        (let [options (filter (fn [[_ r]] (<= r replays)) all)
              feasible (filter #(<= (first %) budget) options)
              p (cp/trajectory n costs {:max-live-bytes budget :max-replays replays})]
          (if (seq feasible)
            (let [ls (cp/block-lengths p)]
              (is (and (= n (reduce + ls)) (every? pos? ls)
                       (= (:checkpoints p) (count ls))
                       (= (:replays p) (- n (count ls)) (apply min (map second feasible)))
                       (<= (peak ls) budget) (= (:peak-bytes p) (peak ls)))))
            (is (= {:kind :declined :reason :live-budget :required (apply min (map first options))} p))))))))

(deftest trajectory-limits
  (let [costs {:state-bytes 2 :forward-bytes 4 :reverse-bytes 6}]
    (is (= [1 1 1] (cp/block-lengths (cp/trajectory 3 costs {}))))
    (is (= 4294967296 (:checkpoints (cp/trajectory Long/MAX_VALUE costs {:max-live-bytes 8589934596}))))
    (is (= (+' 4 (*' 2 Long/MAX_VALUE)) (:peak-bytes (cp/trajectory Long/MAX_VALUE costs {}))))
    (doseq [[n opts] [[0 {}] [1 {:max-replays -1}] [1 {:max-live-bytes nil}] [1 {:max-bytes 2}] [1 (list :max-replays 0)]]]
      (is (thrown? clojure.lang.ExceptionInfo (cp/trajectory n costs opts))))))
