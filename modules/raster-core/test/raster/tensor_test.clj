(ns raster.tensor-test
  "Tensors as values, as types of methods, and loops over named axes without a compiler."
  (:refer-clojure :exclude [aget])
  (:require [clojure.test :refer [are deftest is testing]]
            [raster.arrays :refer [aget]]
            [raster.core :as r :refer [deftm]]
            [raster.numeric :as n]
            [raster.tensor :as t :refer [dim elements fold shape sum tabulate tensor]]))

(defn- reason [thunk] (try (thunk) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest an-array-with-its-dimensions
  (let [xs (double-array (range 24)) a (tensor xs [2 3 4])]
    (testing "without a copy, the last axis fastest"
      (is (identical? xs (elements a)))
      (is (= [2 3 4] (shape a) (mapv #(dim a %) (range 3))))
      (is (= (map double (range 24)) (for [i (range 2) j (range 3) k (range 4)] (aget a i j k))))
      (aset xs 23 -1.0)
      (is (= -1.0 (aget a 1 2 3))))
    (testing "of each element type and up to six axes"
      (doseq [make [double-array float-array long-array int-array byte-array] n (range 2 7)]
        (is (= (vec (repeat n 1)) (shape (t/tensor-of (make 1) (repeat n 1)))) (str make n))))
    (testing "one axis is the array"
      (is (identical? xs (tensor xs [24])))
      (is (= [24] (shape xs)))
      (is (= 24 (dim xs 0))))
    (testing "a dimension may be zero"
      (is (= [0 5] (shape (tensor (float-array 0) [0 5])))))
    (is (= "#tensor[float [1 2] (1.0 2.0)]" (pr-str (tensor (float-array [1 2]) [1 2]))))))

(deftest what-is-refused
  (let [xs (double-array 6) a (tensor xs [2 3])]
    (are [form] (= :size (reason (fn [] form)))
      (tensor xs [2 2]) (tensor xs [5]) (tensor xs [-2 -3]) (tensor xs [4294967296 4294967296]))
    (are [i j] (thrown? IndexOutOfBoundsException (aget a i j)) 2 0, 0 3, -1 0, 0 -1)
    (are [i j x] (= x (t/aget-or a i j 7.0)) 1 2 0.0, 2 0 7.0, 0 3 7.0, -1 0 7.0, 0 -1 7.0)
    (is (= [0.0 7.0 7.0] (map #(t/aget-or xs % 7.0) [5 6 -1])))
    (is (thrown? IndexOutOfBoundsException (dim a 2)))
    (is (thrown? IndexOutOfBoundsException (dim xs 1)))
    (doseq [form '[(raster.tensor/tensor xs dims) (raster.tensor/tabulate [i 2] 0.0) (raster.tensor/sum [i 2] 0.0)]]
      (is (some? (try (macroexpand form) nil (catch Exception e e))) (str form)))
    (doseq [type '[(Tensor double 0) (Tensor double 17) (Tensor double) (Tensor double n)]]
      (is (thrown? Exception (binding [*ns* (the-ns 'raster.tensor-test)]
                               (eval (list 'raster.core/deftm 'refused ['a :- type] :- 'Long 1)))) (str type)))))

;; ================================================================
;; Methods
;; ================================================================

(deftm kind-of (All [T] [a :- (Array T)] :- Long 1))
(deftm kind-of (All [T] [a :- (Tensor T 2)] :- Long 2))
(deftm kind-of (All [T] [a :- (Tensor T 3)] :- Long 3))
(deftm kind-of [a :- (Tensor float 2)] :- Long 22)

(deftest a-method-is-chosen-by-the-number-of-axes-and-the-element-type
  (is (= [1 2 3 22] [(kind-of (double-array 4)) (kind-of (tensor (double-array 4) [2 2])) (kind-of (tensor (double-array 4) [2 2 1]))
                     (kind-of (tensor (float-array 4) [2 2]))]))
  (is (thrown? Exception (kind-of (tensor (double-array 1) [1 1 1 1]))))
  (is (thrown? Exception (kind-of 1.0))))

(deftm product (All [T] [a :- (Tensor T 2) b :- (Tensor T 2)] :- (Tensor T 2)
                    (tabulate [i (dim a 0) j (dim b 1)] (sum [l (dim a 1)] (n/* (aget a i l) (aget b l j))))))
(deftm swapped (All [T] [a :- (Tensor T 2)] :- (Tensor T 2)
                    (let [[n m] (shape a)] (tabulate [j m i n] (aget a i j)))))
(deftm ordered (All [T] [a :- (Tensor T 2) one :- T] :- T
                    (fold [x one] [i (dim a 0) j (dim a 1)] (n/+ (n/* x (aget a i j)) one))))
(deftm row (All [T] [a :- (Tensor T 2) i :- Long] :- (Array T) (tabulate [j (dim a 1)] (aget a i j))))
(deftm grid [n :- Long m :- Long x :- Double] :- (Tensor double 3) (tabulate [i n j m k 2] x))

(deftm places-of [a :- (Tensor double 3) n :- Long] :- Long (fold [k 0] [h n i (dim a 0) j (dim a 1)] (+ (* 10 k) (+ (* 2 i) j))))

(deftest loops-over-named-axes
  (is (= 1230123 (places-of (tensor (double-array 4) [2 2 1]) 2)) "a fold over several axes, the last one fastest")
  (doseq [make [double-array float-array] :let [a (tensor (make [1 2 3 4 5 6]) [2 3]) b (tensor (make [1 0 2 1 0 3]) [3 2])]]
    (is (= [[2 2] [5.0 11.0 14.0 23.0]] ((juxt shape (comp vec elements)) (product a b))))
    (is (= (class a) (class (product a b))) "the elements have the type of the body")
    (is (= [[3 2] [1.0 4.0 2.0 5.0 3.0 6.0]] ((juxt shape (comp vec elements)) (swapped a))))
    (is (== (reduce #(+ (* %1 %2) 1) 1 (range 1 7)) (ordered a (aget a 0 0))) "the last axis is the fastest")
    (is (= [4.0 5.0 6.0] (vec (row a 1))))
    (is (thrown? IndexOutOfBoundsException (row a 2))))
  (testing "nothing to compute"
    (is (= [[0 2] []] ((juxt shape (comp vec elements)) (product (tensor (double-array 0) [0 3]) (tensor (double-array 6) [3 2])))))
    (is (= [0.0 0.0] (vec (elements (product (tensor (double-array 0) [1 0]) (tensor (double-array 0) [0 2])))))))
  (is (= [2 3 2] (shape (grid 2 3 1.0))))
  (is (= :size (reason #(grid -1 3 1.0)))))
