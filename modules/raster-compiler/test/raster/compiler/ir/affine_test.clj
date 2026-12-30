(ns raster.compiler.ir.affine-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.ir.affine :as affine]))

(deftest places-that-are-proved
  (doseq [[where axes also e d] '[[nil [[i n]] nil i n]
                                  [[[= m (- n 2)]] [[i m]] nil (+ i 2) n]
                                  [[[<= n k]] [[i n]] nil i k]
                                  [nil [[i n]] nil (- (- n 1) i) n]
                                  [nil [[i n]] nil (* 2 i) (* 2 n)]
                                  [nil [[i n]] [[<= 1 i]] (- i 1) n]
                                  [nil [[i 0]] nil 77 n]
                                  ;; An axis hides the size of its name.
                                  [[[<= n k]] [[n n]] nil n k]]]
    (is (affine/within? where axes also e d) (pr-str e d)))
  (doseq [[where axes e d] '[[nil [[i n]] (+ i 1) n] [nil [[i n]] i k] [[[= m (- n 2)]] [[i m]] (+ i 3) n] [nil [] 0 n] [nil [[i n]] (at t [i]) n]
                               ;; Factors whose sums leave 64 bits.
                               [[[<= 0 (+ (* 3 z) (* 2 a))] [<= z 4000000000000000000] [<= a 10]] [] 0 a]]]
    (is (not (affine/within? where axes e d)) (pr-str e d))))

(deftest what-the-sizes-have-to-satisfy
  (doseq [[want where axes e d] '[[[[<= n k]] nil [[i n]] i k]
                                  [[[<= 1 n]] nil [] 0 n]
                                  [[] [[= m (- n 2)]] [[i m]] (+ i 1) n]
                                  [:never nil [[i n]] (+ i n) n]
                                  [nil nil [[i m]] (at t [i]) n]]]
    (is (= want (affine/condition where axes e d)) (pr-str e d))))

(deftest relations-that-are-admitted
  (is (affine/relation? '#{n m} '[<= n (+ m 1)]))
  (is (not (affine/relation? '#{n} '[= n (* 4294967296 4294967296 0)])))
  (doseq [r '[[< n m] [<= n] (<= n m) [<= n k] [<= n (* n m)] [<= 1 (- n 0 -1)] [<= 1 (- n)] [= n (* 4611686018427387904 m)]]]
    (is (not (affine/relation? '#{n m} r)) (pr-str r))))

(deftest every-intermediate-must-fit
  (is (= 0 (affine/magnitude '(* 4294967296 0 4294967296))))
  (is (= Integer/MAX_VALUE (affine/magnitude 'i) (affine/magnitude '(at t [i]))))
  (is (= 4611686018427387904 (affine/magnitude '(* 2147483648 2147483648))))
  (doseq [e '[(* 4294967296 4294967296 0) (* 0 (* 4294967296 4294967296))
              (at t [(* 4294967296 4294967296 0)]) (* 0 9223372036854775808N)]]
    (is (nil? (affine/magnitude e)) (pr-str e))))

(defn- evaluate [env x]
  (cond (symbol? x) (env x) (integer? x) x :else (apply (case (first x) + + - - * *) (map (partial evaluate env) (rest x)))))

(deftest proofs-against-all-points
  (let [random (java.util.Random. 7)
        pick (fn [xs] (nth xs (.nextInt random (count xs))))
        expression (fn expression [depth]
                     (if (or (zero? depth) (zero? (.nextInt random 3)))
                       (pick '[i j n m 0 1 2])
                       (list (pick '[+ -]) (expression (dec depth)) (expression (dec depth)))))
        outcomes (atom #{})]
    (dotimes [_ 400]
      (let [where (vec (repeatedly (.nextInt random 3) #(vector (pick '[<= = <=]) (pick '[n m (+ n 1) 1 (- m 2)]) (pick '[n m k (- k 1) (+ m 1)]))))
            axes [['i (pick '[n m k 3])] ['j (pick '[n m k])]]
            e (expression 2) d (pick '[n m k 4])
            proved (affine/within? where axes e d)
            condition (affine/condition where axes e d)
            holds (fn [env relations] (every? (partial affine/holds? (partial evaluate env)) relations))
            points (fn [env] (for [i (range (evaluate env (second (axes 0)))) j (range (evaluate env (second (axes 1))))] (assoc env 'i i 'j j)))]
        (swap! outcomes conj (cond proved :proved (keyword? condition) condition :else :needed))
        (doseq [n (range 5) m (range 5) k (range 5)
                :let [env {'n n 'm m 'k k} all (points env)]
                :when (and (holds env where) (seq all))
                :let [exists (every? #(< -1 (evaluate % e) (evaluate env d)) all)]]
          (when proved (is exists (pr-str where axes e d env)))
          (is (= exists (case condition :never false (holds env condition))) (pr-str where axes e d condition env)))))
    (is (= #{:proved :never :needed} @outcomes))))
