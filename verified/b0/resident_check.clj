(ns b0.resident-check
  (:require [b0.resident :as r]
            [clojure.test :refer [deftest is run-tests]]))

(defn write! [s id span]
  (let [[reserved t] (r/reserve s [] [[id span]])]
    (-> reserved (r/signal t :submit) (r/signal t :complete))))

(defn initial [] (write! (r/executor {:x 8 :y 8}) :x [0 8]))

(deftest two-pullbacks
  (let [[s a] (r/retain (initial) :x [0 6])
        [s b] (r/fork s a)
        [s u] (r/reserve s [a] [[:y [0 4]]])
        [s v] (r/reserve s [b] [[:y [4 8]]])
        pending (-> s (r/release a) (r/signal u :submit) (r/signal v :submit)
                    (r/release b) (r/signal u :uncertain))
        [done [out]] (r/publish pending v)]
    (is (nil? (r/reserve pending [a] [])))
    (is (nil? (r/release pending b)))
    (is (nil? (r/signal pending u :reject)))
    (is (nil? (r/reserve done [] [[:x [5 8]]])))
    (is (some? (r/reserve done [] [[:x [6 8]]])))
    (is (nil? (r/retain done :y [0 8])))
    (is (nil? (r/reserve done [] [[:y [4 5]]])))
    (is (nil? (r/signal done v :complete)))
    (let [drained (r/signal done u :failed)]
      (is (some? (r/close drained :x)))
      (is (nil? (r/close drained :y)))
      (is (nil? (r/retain drained :y [0 8])))
      (is (r/held drained out))
      (is (some? (r/close (r/release drained out) :y))))))

(deftest rejected-versus-drained
  (let [s (initial)
        [p t] (r/reserve s [] [[:x [1 3]] [:y [1 4]]])
        rejected (r/signal p t :reject)
        unknown (r/signal p t :uncertain)
        failed (r/signal unknown t :failed)]
    (is (nil? (r/publish p t)))
    (is (nil? (r/reserve s [] [[:x [1 3]] [:x [2 5]]])))
    (is (nil? (r/reserve s [] [[:x [0 1]] [:y [0 9]]])))
    (is (some? (r/retain rejected :x [0 8])))
    (is (nil? (r/retain unknown :x [0 8])))
    (is (nil? (r/retain failed :x [0 8])))
    (is (some? (r/retain failed :x [3 8])))
    (let [fixed (write! failed :x [1 3])
          stamps #(get-in % [:allocations :x :bytes])]
      (is (some? (r/retain fixed :x [0 8])))
      (is (= [false true true false false false false false]
             (mapv not= (stamps s) (stamps fixed)))))))

(deftest generations
  (let [[s t] (r/retain (initial) :x [0 8])
        [other u] (r/retain (initial) :x [0 8])
        fresh (-> s (r/release t) (r/close :x) (r/reopen :x))
        [new v] (r/retain (write! fresh :x [0 8]) :x [0 8])]
    (is (nil? (r/release other t)))
    (is (nil? (r/fork s u)))
    (is (nil? (r/retain fresh :x [0 8])))
    (is (nil? (r/reserve new [t] [])))
    (is (nil? (r/release new t)))
    (is (not= (:stamps (r/held s t)) (:stamps (r/held new v))))
    (let [[p op] (r/reserve new [v] [])
          [q foreign] (r/reserve other [u] [])]
      (is (nil? (r/signal p foreign :submit)))
      (is (nil? (r/signal q op :submit))))))

(deftest completion-and-retirement
  ;; A bound executable retains the allocation, with no right to read its
  ;; contents between submissions. Represent that pin by an empty lease.
  (let [[s pin] (r/retain (initial) :x [0 0])
        [s x] (r/retain s :x [2 6])
        [s t] (r/reserve s [x] [])
        pending (-> s (r/signal t :submit) (r/release x))
        drained (r/signal pending t :complete)]
    (is (nil? (r/reserve pending [] [[:x [0 8]]])))
    (is (some? (r/reserve drained [] [[:x [0 8]]])))
    (is (nil? (r/close drained :x)))
    (is (some? (r/close (r/release drained pin) :x)))))

(deftest empty-view
  (let [[s t] (r/retain (initial) :x [2 2])]
    (is (nil? (r/close s :x)))
    (is (some? (r/reserve s [] [[:x [0 8]]])))
    (is (some? (r/close (r/release s t) :x)))))

(defn explore
  "All shuffles of two independent lease releases and two ordered chains.
  The callback receives independent counts derived from the remaining actions."
  [visit]
  (let [[s a] (r/retain (initial) :x [0 4])
        [s b] (r/fork s a)
        [s u] (r/reserve s [a] [])
        [s v] (r/reserve s [b] [])]
    (letfn [(walk [state chains]
              (let [ready (filter #(seq (chains %)) (range 4))]
                (visit state (count (filter #{0 1} ready)) (count (filter #{2 3} ready)))
                (if (empty? ready) 1
                    (reduce + (for [i ready
                                    :let [[f & more] (chains i)]]
                                (walk (f state) (assoc chains i more)))))))]
      (walk s [[#(r/release % a)] [#(r/release % b)]
               [#(r/signal % u :submit) #(r/signal % u :uncertain) #(r/signal % u :complete)]
               [#(r/signal % v :submit) #(r/signal % v :failed)]]))))

(deftest every-order
  (is (= 420 (explore
              (fn [s leases reads]
                (let [free? (zero? (+ leases reads))]
                  (is (= free? (some? (r/reserve s [] [[:x [3 5]]]))))
                  (is (= free? (some? (r/close s :x))))
                  (is (some? (r/reserve s [] [[:x [4 8]]])))))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'b0.resident-check)]
    (when (pos? (+ fail error)) (System/exit 1))))
