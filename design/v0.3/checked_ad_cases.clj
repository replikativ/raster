(ns checked-ad-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [raster.core :as r] [raster.numeric :as n]))
(load-file "../../design/v0.3/checked_frontend.clj")
(load-file "../../design/v0.3/checked_linear.clj")
(load-file "../../design/v0.3/checked_ad.clj")
(load-file "../../design/v0.3/checked_loop.clj")
(require '[checked-loop :as loops])
(require '[checked-frontend :as b] '[checked-ad :as ad] '[checked-linear :as lin])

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

(deftest one-program-many-primals
  (let [p (plan #'product)
        a (ad/linearize p [2.0 3.0])
        b (ad/linearize p [7.0 11.0])]
    (is (= (:program a) (:program b)))
    (is (= 5.0 (ad/push a [1.0 1.0])))
    (is (not (realized? (:transpose a))))
    (is (= [3.0 2.0] (ad/pull a 1.0)))
    (is (= [11.0 7.0] (lin/run @(:transpose a) (:saved b) [1.0])))
    (is (= :residuals (decline #(lin/run @(:transpose a) {} [nil]))))
    (is (= :residuals (decline #(lin/run @(:transpose a) {0 1.0 1 (float 2)} [1.0]))))))

(deftest ordered-ports
  (let [p {:inputs [[4 Float] [7 Double]] :outputs [[4 Float] [8 Double] [8 Double]
                                                    [nil Double] [9 Double]]
           :residuals {} :rows [[8 Double [[4 nil]]] [9 Double [[4 nil]]]]}
        t (lin/transpose p)]
    ;; The direct seed arrives first, then row 9, then the two seeds for row 8.
    ;; Rounding the first addition in Float loses the unit.
    (is (= [(float 0) nil] (lin/run t {} [(float 16777216) -16777216.0 nil nil 1.0])))
    (is (= [(float 6) nil] (lin/run t {} [nil 2.0 4.0 100.0 nil])))
    (is (= [nil nil] (lin/run t {} [nil nil nil 1.0 nil])))
    (is (= Float (class (first (lin/run t {} [nil 1.0 nil nil nil])))))
    (is (= (Float/floatToRawIntBits -0.0)
           (Float/floatToRawIntBits (first (lin/run t {} [nil -0.0 nil nil nil])))))))

(deftest invalid-linear-programs
  (let [p {:inputs [[0 Double]] :outputs [[1 Double]] :residuals {}
           :rows [[1 Double [[0 nil]]]]}]
    (doseq [[path v reason] [[[:inputs] [[0 Double] [0 Float]] :definition]
                             [[:rows 0 0] 0 :definition]
                             [[:rows 0 2] [] :terms]
                             [[:rows 0 2 0 0] 1 :source]
                             [[:rows 0 2 0 1] [:read 0] :coefficient]
                             [[:rows 0 2 0 1] [:invoke 0] :coefficient]
                             [[:outputs 0] [1 Float] :output]
                             [[:outputs 0] [nil Long] :output]]]
      (is (= reason (decline #(lin/transpose (assoc-in p path v))))))))

(deftest transpose-agrees-with-dense-columns
  ;; Build small integer matrices by propagating basis columns independently
  ;; of either linear evaluator. Include shared subexpressions and dead rows.
  (let [rng (java.util.Random. 711)
        pick #(.nextInt rng %)
        seeds [2.0 -1.0 3.0 -2.0]
        basis [[1 0 0] [0 1 0] [0 0 1]]]
    (dotimes [_ 64]
      (let [rows (mapv (fn [id]
                         [id Double (mapv (fn [_] [(pick id) (double (- (pick 5) 2))])
                                          (range (inc (pick 4))))])
                       (range 3 (+ 3 (pick 10))))
            matrix (reduce (fn [m [_ _ terms]]
                             (conj m (reduce (partial mapv +)
                                             (for [[i k] terms] (mapv #(* (long k) %) (m i))))))
                           basis rows)
            ids (mapv (fn [_] (pick (count matrix))) seeds)
            ports (fn [ids] (mapv #(vector % Double) ids))
            p {:inputs (ports (range 3)) :outputs (ports ids) :rows rows :residuals {}}
            expected (apply mapv (fn [& col] (reduce + (map * seeds col))) (map matrix ids))]
        (is (= expected (mapv #(or % 0.0) (lin/run (lin/transpose p) {} seeds))))))))

(r/deftm switch-carry [x :- Double y :- Double split :- Long steps :- Long] :- Double
  (loop [i 0 a x b y]
    (if (< i steps)
      (if (< i split)
        (recur (inc i) b a)
        (recur (inc i) (n/* a b) (n/+ a x)))
      (n/+ (n/* b x) a))))

(r/deftm reset-carry [x :- Double split :- Long steps :- Long] :- Double
  (loop [i 0 a x]
    (if (< i steps)
      (if (< i split)
        (recur (inc i) 2.0)
        (recur (inc i) (n/* a x)))
      a)))

(r/deftm invariant-factor [x :- Double scale :- Double steps :- Long] :- Double
  (let [factor (n/+ scale scale)]
    (loop [i 0 a x]
      (if (< i steps) (recur (inc i) (n/* a factor)) a))))

(r/deftm rounded-exit [x :- Double steps :- Long] :- Float
  (loop [i 0 a x]
    (if (< i steps) (recur (inc i) (n/+ a x)) a)))

(defn bits [x] (when (some? x) (Double/doubleToLongBits x)))

(defn compare-loop [p args direction seed]
  (let [trace (ad/linearize p args)
        looped (loops/linearize p args)]
    (is (= (bits (:value trace)) (bits (:value looped))) (str args))
    (is (= (bits (ad/push trace direction)) (bits (ad/push looped direction))) (str args))
    (doseq [s [seed nil -0.0]]
      (is (= (mapv bits (ad/pull trace s)) (mapv bits (ad/pull looped s))) (str [args s])))))

(deftest structured-loop
  (let [p (plan #'rounded-exit)
        a (loops/linearize p [1.0 2])]
    (is (instance? Float (:value a)))
    (is (instance? Float (ad/push a [1.0])))
    (is (= (float 50331652) (ad/push a [16777217.0])))
    (is (= [3.0] (ad/pull a (float 1.0)))))
  (doseq [v [#'iterate-x #'sum-x #'square-sum]
          :let [p (plan v)] n [-1 0 1 2 5 17] x [0.125 -0.0 Double/POSITIVE_INFINITY]]
    (compare-loop p [x n] [-0.31] 0.7))
  (let [p (plan #'coupled) q (plan #'switch-carry) r (plan #'reset-carry)
        t (plan #'invariant-factor)
        rng (java.util.Random. 311)
        sample #(- (.nextDouble rng) 0.5)]
    (dotimes [i 32]
      (let [[x y u v s] (repeatedly 5 sample)
            y (if (even? i) x y)
            n (long (mod i 13)) split (long (mod i 6))]
        (compare-loop p [x y n] [u v] s)
        (compare-loop q [x y split n] [u v] s)
        (compare-loop r [x split n] [u] s)
        (compare-loop t [x y n] [u v] s)))))

(deftest storage-and-reuse
  (let [p (plan #'sum-x)
        small (loops/linearize p [2.0 10])
        big (loops/linearize p [2.0 10000])
        programs #(mapv (comp :program :kernel) (:runs %))]
    (is (= (programs small) (programs big)))
    (is (= [1 1 9999 1] (mapv :count (:runs big))))
    (is (every? #(and (empty? (:frames %)) (empty? (:stable %))) (:runs big)))
    (is (= [10001.0] (ad/pull big 1.0)))
    (is (= 20002.0 (ad/push big [2.0])))
    (is (= :direction (decline #(ad/push small []))))
    (is (= :seed (decline #(ad/pull small (float 1.0))))))
  (let [p (plan #'iterate-x)
        a (loops/linearize p [0.125 25])
        saved (mapcat :frames (:runs a))
        pull (ad/pull a -0.7)]
    (is (= 25 (count saved)))
    (is (every? #(= 1 (count %)) saved))
    (loops/linearize p [-0.25 23])
    (is (= pull (ad/pull a -0.7))))
  (let [p (plan #'square-sum)
        a (loops/linearize p [0.25 1000])]
    (is (= [250.25] (mapcat vals (mapcat :frames (:runs a))))))
  (is (= :loop-shape (decline #(loops/linearize (plan #'product) [1.0 1.0])))))

(let [{:keys [fail error]} (run-tests 'checked-ad-cases)]
  (shutdown-agents)
  (when (pos? (+ fail error)) (System/exit 1)))
