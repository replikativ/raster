(ns raster.compiler.staged-live-test
  "Compiled staged functions follow the definitions they were made from
  (numerical-model.md, \"Live and linked code\")."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.jvm :as jvm]
            [raster.core]
            [raster.numeric]))

(defn- in-fresh-namespace
  "Call `f` with a function that evaluates a form in a namespace of its own."
  [f]
  (let [home (create-ns (gensym "raster.compiler.staged-live-fixture"))
        run #(binding [*ns* home] (eval %))]
    (try (run '(do (clojure.core/refer 'clojure.core)
                   (clojure.core/require '[raster.core :refer [deftm broadcast reduce! unregister!]]
                                         '[raster.numeric :as n])))
         (f run)
         (finally (remove-ns (ns-name home))))))

(defn- template [offset]
  (list 'deftm 'total (list 'All '[T] '[xs :- (Array T)] :- 'T
                            (list 'n/+ offset '(reduce! [a 0.0] [xs] (n/+ a xs))))))

(defn- concrete [offset]
  (list 'deftm 'total '[xs :- (Array double)] :- 'Double
        (list 'n/+ offset '(reduce! [a 0.0] [xs] (n/+ a xs)))))

(def ^:private xs (double-array [1 2]))

(defn- with-total
  "Call `f` with the evaluator, the generic and its staged compilation at double."
  [source f]
  (in-fresh-namespace
   (fn [run]
     (run source)
     (let [v (run '(var total))
           compiled (jvm/compile-staged v :dtype :double)]
       (is (nil? (:declined compiled)))
       (f run v compiled)))))

(deftest a-redefinition-reaches-the-compiled-function
  (with-total (template 3.0)
    (fn [run v {total :fn :keys [now]}]
      (is (= 6.0 (total xs) (v xs)))
      (let [program (:program (now))]
        (testing "an unrelated definition keeps the program"
          (run '(deftm other [x :- Double] :- Double (n/+ x 1.0)))
          (is (= 6.0 (total xs)))
          (is (identical? program (:program (now)))))
        (testing "a new alias or referral changes no definition"
          (run '(do (ns-unalias *ns* 'n) (alias 'n 'clojure.string)))
          (run '(def unrelated 1))
          (is (= 6.0 (total xs)))
          (is (identical? program (:program (now))))
          (run '(do (ns-unalias *ns* 'n) (alias 'n 'raster.numeric))))
        (testing "nor does a method for other operands of an operation in it"
          (run '(do (deftype Mine []) (deftm raster.numeric/+ [x :- Mine y :- Mine] :- Mine x)))
          (is (= 6.0 (total xs)))
          (is (identical? program (:program (now)))))
        (run (template 9.0))
        (is (= 12.0 (total xs) (v xs)))
        (is (not= program (:program (now))))))))

(deftest a-method-that-the-program-calls-is-followed
  (with-total '(do (deftm twice (All [T] [x :- T] :- T (n/* 2.0 x)))
                   (deftm doubled (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (twice xs))))
                   (deftm total (All [T] [xs :- (Array T)] :- T
                                  (let [ys (doubled xs)] (reduce! [a 0.0] [ys] (n/+ a ys))))))
    (fn [run v {total :fn :keys [now]}]
      (is (= 6.0 (total xs) (v xs)))
      (run '(deftm twice (All [T] [x :- T] :- T (n/* 4.0 x))))
      (is (= 12.0 (total xs) (v xs)))
      (run '(deftm doubled (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/- xs)))))
      (is (= -3.0 (total xs) (v xs)))
      (is (nil? (:declined (now))))
      ;; A better method for the array that the program passes.
      (run '(deftm doubled [xs :- (Array double)] :- (Array double) (broadcast [xs] xs)))
      (is (= 3.0 (total xs) (v xs)))
      (is (nil? (:declined (now)))))))

(deftest a-more-specific-method-is-reached
  (with-total (template 3.0)
    (fn [run v {total :fn}]
      (is (= 6.0 (total xs)))
      (run (concrete 5.0))
      (is (= 8.0 (v xs) (total xs))))))

(deftest a-definition-outside-the-staged-fragment-runs-as-a-method
  (with-total (concrete 3.0)
    (fn [run v {total :fn :keys [now]}]
      (run '(deftm total [xs :- (Array double)] :- Double
              (loop [i 0 a 100.0] (if (< i (alength xs)) (recur (inc i) (n/+ a (aget xs i))) a))))
      (is (= 103.0 (v xs) (total xs)))
      (is (some? (:declined (now))))
      (testing "and is compiled again when it can be"
        (run (concrete 4.0))
        (is (= 7.0 (v xs) (total xs)))
        (is (nil? (:declined (now))))))))

(deftest a-removed-method-is-gone
  (with-total (concrete 3.0)
    (fn [run v {total :fn}]
      (is (= 6.0 (total xs)))
      (run '(unregister! (var total)))
      (is (thrown-with-msg? Exception #"(?i)no .*method" (v xs)))
      (is (thrown-with-msg? Exception #"(?i)no .*method" (total xs))))))

(deftest without-the-explicit-method-the-template-is-taken
  (with-total (template 0.0)
    (fn [run v _]
      (run (concrete 5.0))
      (let [{total :fn} (jvm/compile-staged v :dtype :double)]
        (is (= 8.0 (v xs) (total xs)))
        (run '(raster.core/remove-method! (var total) '[doubles]))
        (is (= 3.0 (total xs) (v xs)))))))

(deftest a-replaced-root-is-noticed
  (with-total (concrete 3.0)
    (fn [_ v {total :fn :keys [now]}]
      (is (= 6.0 (total xs)))
      (with-redefs [raster.numeric/+ (fn [& _] 42.0)]
        (is (= 42.0 (v xs) (total xs)) "an ordinary function in its place is called")
        (is (:declined (now)) "staging selects no method of a replaced operation"))
      (is (= 6.0 (v xs) (total xs)))
      (is (nil? (:declined (now)))))))

(deftest a-conversion-that-the-checker-made-is-asked
  (in-fresh-namespace
   (fn [run]
     (run '(deftm total [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a xs))))
     (let [{:keys [now] :as compiled} (jvm/compile-staged (run '(var total)))]
       (is (nil? (:declined compiled)))
       (try
         (run '(raster.core/remove-method! (var n/to-double) '[float]))
         (is (:declined (now)))
         (finally (binding [*ns* (the-ns 'raster.numeric)]
                    (eval '(deftm to-double [x :- Float] :- Double (double x))))))
       (is (nil? (:declined (now))))))))
