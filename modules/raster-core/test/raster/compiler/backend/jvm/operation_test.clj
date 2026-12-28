(ns raster.compiler.backend.jvm.operation-test
  "Scalar operations in lazily compiled methods: plain instructions, and still
  the definitions of the current world."
  (:refer-clojure :exclude [aget alength])
  (:require [clojure.test :refer [deftest is testing]]
            [raster.arrays :refer [aget alength]]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.op-descriptor :as operation]
            [raster.core :as core :refer [deftm]]
            [raster.numeric :as n]))

(defn- define [form]
  (binding [*ns* (the-ns 'raster.compiler.backend.jvm.operation-test)] (eval form)))

(defn- allocated
  "The bytes that the second call of f allocates: the first one compiles."
  [f]
  (f)
  (let [^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        id (.getId (Thread/currentThread))
        before (.getThreadAllocatedBytes bean id)]
    (f)
    (- (.getThreadAllocatedBytes bean id) before)))

(deftm long-sum [times :- Long, step :- Integer] :- Long
  (loop [k 0, sum 1000]
    (if (n/< k times)
      (recur (n/+ k 1) (let [s (n/* k step)] (n/+ (n/- sum s) (n/* 2 s))))
      sum)))

(deftm mixed-sum [xs :- (Array float), scale :- Double] :- Double
  (loop [k 0, sum 0.0]
    (if (n/< k (alength xs))
      (recur (n/+ k 1) (n/+ sum (n/* scale (aget xs k))))
      sum)))

(deftest operations-leave-no-boxes
  ;; Also before HotSpot compiles the method and could remove them.
  (is (= (+ 1000 (* 3 (reduce + (range 10000)))) (long-sum 10000 (int 3))))
  (is (> 10000 (allocated #(long-sum 10000 (int 3)))))
  (let [xs (float-array 10000 0.1)]
    (is (= (reduce + (map #(* 2.5 (double %)) xs)) (mixed-sum xs 2.5)))
    (is (> 10000 (allocated #(mixed-sum xs 2.5))))))

(deftm beyond [norm :- Number, limit :- Double] :- Boolean (n/> norm limit))

(deftest an-operation-on-numbers-of-any-class
  (is (= [true false true] [(beyond 2 1.5) (beyond 1/2 1.5) (beyond 2N 1.5)])))

(defn- walked-operation
  "The method and the operands of the call that is the body of the method of v at `tags`."
  [v tags]
  (let [body (last (core/ensure-walked-body! (dispatch/backing-var v (dispatch/method-at v tags))))]
    [(name (second body)) (vec (drop 2 body))]))

(deftm wide [x :- Long, k :- Integer] :- Long (n/* x k))
(deftm narrow [x :- Float, k :- Long] :- Float (n/- x k))
(deftm same [x :- Double, y :- Double] :- Double (n/+ x y))

(deftest a-promotion-is-a-conversion-at-the-operand
  (is (= ["_star__m_long_long-impl" '[x (clojure.core/long k)]] (walked-operation #'wide '[long int])))
  (is (= ["_minus__m_float_float-impl" '[x (clojure.core/float k)]] (walked-operation #'narrow '[float long])))
  (is (= ["_plus__m_double_double-impl" '[x y]] (walked-operation #'same '[double double])))
  (is (= [-6442450941 (float 1.5)] [(wide Integer/MAX_VALUE (int -3)) (narrow (float 3.5) 2)]))
  (testing "each operand is evaluated once and in order"
    (let [seen (atom [])]
      (define '(deftm ordered [f :- (Fn [Long] Long), g :- (Fn [Long] Long)] :- Long (n/- (f 1) (int (g 2)))))
      (is (= -20 ((define 'ordered) (core/ftm [x :- Long] :- Long (do (swap! seen conj x) (n/* 20 x)))
                                    (core/ftm [x :- Long] :- Long (do (swap! seen conj x) (n/* 20 x))))))
      (is (= [1 2] @seen)))))

(deftest a-caller-follows-the-definition-of-an-operation
  (define '(deftm combine [x :- Long, y :- Long] :- Long (n/+ x y)))
  (operation/register-op-descriptor! `combine {:intrinsic {:key :+}})
  (define '(deftm combine [x :- Long, y :- Integer] :- Long (combine x (long y))))
  (define '(dispatch/record-promotion! #'combine '[long int] '[long long]))
  (define '(deftm use-combine [x :- Long, y :- Long] :- Long (n/* 10 (combine x y))))
  (define '(deftm use-mixed [x :- Long, y :- Integer] :- Long (n/* 10 (combine x y))))
  (let [results #(vector ((define 'use-combine) 3 4) ((define 'use-mixed) 3 (int 4)))]
    (is (= [70 70] (results)))
    (define '(deftm combine [x :- Long, y :- Long] :- Long (n/- x y)))
    (is (= [-10 -10] (results)) "the operation")
    (define '(deftm combine [x :- Long, y :- Integer] :- Long 7))
    (is (= [-10 70] (results)) "a method that is a promotion no more")
    (define '(deftm combine [x :- Long, y :- Integer] :- Long (combine x (long y))))
    (define '(dispatch/record-promotion! #'combine '[long int] '[long long]))
    (is (= [-10 -10] (results)) "and one that is again")))
