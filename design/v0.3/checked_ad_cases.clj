(ns checked-ad-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [raster.core :as r] [raster.numeric :as n]))
(load-file "../../design/v0.3/checked_frontend.clj")
(load-file "../../design/v0.3/checked_ad.clj")
(require '[checked-frontend :as b] '[checked-ad :as ad])

(r/deftm iterate-x [x :- Double steps :- Long] :- Double
  (loop [i 0 a x] (if (< i steps) (recur (inc i) (n/+ (n/* a a) x)) a)))
(r/deftm sum-x [x :- Double steps :- Long] :- Double
  (loop [i 0 a x] (if (< i steps) (recur (inc i) (n/+ a x)) a)))
(r/deftm square-sum [x :- Double steps :- Long] :- Double
  (loop [i 0 a x]
    (if (< i steps) (recur (inc i) (n/+ a x)) (n/* a a))))
(r/deftm coupled [a :- Double b :- Double steps :- Long] :- Double
  (loop [i 0 x a y b]
    (if (< i steps)
      (recur (inc i) (n/+ (n/* x y) a) x)
      x)))
(r/deftm product [x :- Double y :- Double] :- Double (n/* x y))
(r/deftm narrow [x :- Double] :- Float x)
(r/deftm widen [x :- Double] :- Double (let [a (narrow x)] a))
(r/deftm lift-input [x :- Float] :- Double x)
(r/deftm select-square [flag :- Boolean x :- Double] :- Double
  (let [discarded (n/* x x)] (if flag discarded x)))
(r/deftm missing [x :- Double] :- Double (StrictMath/sin x))
(defn plan [v] (b/prepare (r/resolve-deftm-var v)))
(defn decline [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest recurrence
  (let [p (plan #'iterate-x) q (plan #'sum-x)]
    (doseq [n [-2 0 1 4 10] x [-0.125 0.125]]
      (let [l (ad/linearize p [x n])
            [value slope] (nth (iterate (fn [[a d]] [(+ (* a a) x) (+ (* 2 a d) 1)]) [x 1.0]) (max 0 n))]
        (is (= value (:value l) (iterate-x x n) ((:jvm p) x n)))
        (is (< (abs (- slope (ad/push l [1.0]))) 1e-12))
        (is (< (abs (- slope (first (ad/pull l 1.0)))) 1e-12))
        (is (= (max 0 n) (count (:saved l))))))
    (let [l (ad/linearize q [1.0 1000])]
      (is (empty? (:saved l)))
      (is (= [1001.0] (ad/pull l 1.0))))))

(deftest nonlinear-exit-needs-only-the-final-coefficient
  (let [p (plan #'square-sum)]
    (doseq [n [-1 0 1 37 1000]]
      (let [k (double (inc (max 0 n)))
            a (* k 0.5)
            l (ad/linearize p [0.5 n])]
        (is (= (* a a) (:value l) (square-sum 0.5 n) ((:jvm p) 0.5 n)))
        (is (= (* k k) (ad/push l [1.0])))
        (is (= [(* k k)] (ad/pull l 1.0)))
        ;; A repeated edge has two contributions but needs one saved value.
        (is (= [a] (vec (vals (:saved l)))))))))

(deftest simultaneous-carries-and-delayed-pullback
  ;; y reads the previous x. Updating x in place before that read would
  ;; change both the trajectory and the coefficients saved for the transpose.
  (let [p (plan #'coupled)
        rng (java.util.Random. 47)
        sample #(- (* 0.5 (.nextDouble rng)) 0.25)
        solve (fn [a b n]
                (first (nth (iterate (fn [[x y]] [(+ (* x y) a) x]) [a b]) (max 0 n))))
        h 1e-6]
    (doseq [n [-1 0 1 2 7 23] _ (range 5)]
      (let [[a b u v] (repeatedly 4 sample)
            l (ad/linearize p [a b n])
            d (ad/push l [u v])
            [da db] (ad/pull l 1.0)
            fd (/ (- (solve (+ a (* h u)) (+ b (* h v)) n)
                     (solve (- a (* h u)) (- b (* h v)) n)) (* 2 h))]
        (is (= (solve a b n) (:value l) (coupled a b n) ((:jvm p) a b n)))
        (is (< (abs (- d fd)) 1e-8))
        (is (< (abs (- d (+ (* u da) (* v (or db 0.0))))) 1e-12))
        (is (= (not (pos? n)) (nil? db)))
        ;; A second primal must not overwrite the first residuals.
        (ad/linearize p [b a (inc n)])
        (is (= [da db] (ad/pull l 1.0)))))))

(deftest pairing
  (let [p (plan #'product)
        rng (java.util.Random. 31)]
    (dotimes [_ 32]
      (let [[x y u v s] (repeatedly 5 #(- (.nextDouble rng) 0.5))
            l (ad/linearize p [x y]) [a b] (ad/pull l s)]
        (is (= [(* s y) (* s x)] [a b]))
        (is (< (abs (- (* s (ad/push l [u v])) (+ (* a u) (* b v)))) 1e-14))))
    (let [l (ad/linearize p [Double/POSITIVE_INFINITY 1.0])]
      (is (= [nil nil] (ad/pull l nil)))
      (is (Double/isNaN (second (ad/pull l 0.0)))))))

(deftest strict-primal-selective-residuals
  (let [p (plan #'select-square)
        dead (ad/linearize p [false Double/POSITIVE_INFINITY])
        live (ad/linearize p [true 3.0])]
    (is (empty? (:saved dead)))
    (is (= [0.0] (ad/pull dead 0.0)))
    (is (= 1 (count (:saved live))))
    (is (= [6.0] (ad/pull live 1.0)))
    (is (= [12.0] (ad/pull live 2.0))))
  (let [p (plan #'lift-input)
        l (ad/linearize p [(float 0.25)])
        [dx] (ad/pull l 16777217.0)]
    (is (instance? Float dx))
    (is (= 16777216.0 dx))
    (is (instance? Double (ad/push l [(float 1.0)])))))

(deftest method-boundary
  (let [v (r/resolve-deftm-var #'narrow)
        p (b/prepare-inline (r/resolve-deftm-var #'widen) v)
        l (ad/linearize p [16777217.0])]
    (is (= 16777216.0 (:value l)))
    (is (= 16777216.0 (ad/push l [16777217.0])))
    (is (= [16777216.0] (ad/pull l 16777217.0)))
    (is (= [Double/POSITIVE_INFINITY] (ad/pull l Double/MAX_VALUE)))
    (is (empty? (:saved l)))
    (is (= :seed (decline #(ad/pull l (float 1.0)))))
    (is (= :stale-callee (with-redefs-fn {v identity}
                          #(decline (fn [] (ad/linearize p [1.0])))))))
  (let [p (plan #'missing)]
    (is (= :missing-rule (decline #(ad/linearize p [1.0]))))))

(let [{:keys [fail error]} (run-tests 'checked-ad-cases)]
  (shutdown-agents)
  (when (pos? (+ fail error)) (System/exit 1)))
