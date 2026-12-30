(ns raster.compiler.array-lengths-test
  "The arrays of a `broadcast`, `reduce!` or `scan` have one length, which is
  checked before the loop on every route."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.ad.jvp :as jvp]
            [raster.ad.reverse :as rev]
            [raster.arrays :refer [aget aset alength]]
            [raster.compiler.equation-first :as equation-first]
            [raster.compiler.pipeline :as pipeline]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.core :as r :refer [broadcast reduce! scan]]
            [raster.numeric :as n]
            [raster.par :as par])
  (:import [clojure.lang RT])
  (:refer-clojure :exclude [aget aset alength]))

(r/deftm halves [xs :- (Array long)]
  (broadcast [xs] (n/* 0.5 xs)))
(r/deftm sums (All [T] [xs :- (Array T) ys :- (Array T)] :- (Array T)
                   (broadcast [xs ys] (n/+ xs ys))))
(r/deftm sums-of-three [xs :- (Array double) ys :- (Array double) zs :- (Array double)] :- (Array double)
  (broadcast [xs ys zs] (n/+ xs (n/* ys zs))))
(r/deftm inner [xs :- (Array double) ys :- (Array double)] :- Double
  (reduce! [acc 0.0] [xs ys] (n/+ acc (n/* xs ys))))
(r/deftm running [xs :- (Array double) ys :- (Array double)] :- (Array double)
  (scan [acc 0.0] [xs ys] (n/+ acc (n/* xs ys))))
(r/deftm first-inner [xs :- (Array double) ys :- (Array double) k :- Long] :- Double
  (reduce! [acc 0.0] [xs ys] :length k (n/+ acc (n/* xs ys))))
(r/deftm written-too-early [out :- (Array double) xs :- (Array double) ys :- (Array double)] :- Double
  (do (aset out 0 1.0)
      (let [s (reduce! [acc 0.0] [xs ys] (do (aset out 1 1.0) (n/+ acc (n/* xs ys))))] s)))

(r/deftm doubled-and-inner [out :- (Array float) xs :- (Array float) ys :- (Array float)] :- Float
  (do (par/map! out i (alength out) float (n/* (float 2.0) (aget out i)))
      (reduce! [acc 0.0] [xs ys] (n/+ acc (n/* xs ys)))))

(def ^:private routes
  {"lazy" (fn [v & _] v)
   "aot" (fn [v & options] (apply pipeline/compile-aot v options))})

(defn- outcome [f & args]
  (try (let [x (apply f args)] (if (some-> x class .isArray) (vec x) x))
       (catch clojure.lang.ExceptionInfo e (select-keys (ex-data e) [:reason :lengths]))))

(deftest the-element-of-a-map-is-that-of-its-body
  (doseq [[label route] routes]
    (is (= [Double 0.5 1.5] (let [ys ((route #'halves) (long-array [1 3]))] (into [(class (first ys))] ys))) label)))

(deftest unequal-lengths-are-refused
  (doseq [[label route] routes
          [v options] {#'sums [:dtype :double] #'inner [] #'running []}
          :let [f (apply route v options)]
          [m k] [[2 3] [3 2] [0 1] [1 0]]]
    (is (= {:reason :size :lengths [m k]} (outcome f (double-array m) (double-array k))) (str label " " v)))
  (doseq [[label route] routes :let [f (route #'sums-of-three)]]
    (testing label
      (is (= {:reason :size :lengths [2 2 3]} (outcome f (double-array 2) (double-array 2) (double-array 3))))
      (is (= {:reason :size :lengths [2 3 2]} (outcome f (double-array 2) (double-array 3) (double-array 2))))
      (is (= [13.0 26.0] (outcome f (double-array [3 6]) (double-array [2 4]) (double-array [5 5])))))))

(deftest nothing-of-the-loop-runs-before-the-check
  (doseq [[label route] routes :let [out (double-array 2)]]
    (is (= :size (:reason (outcome (route #'written-too-early) out (double-array 2) (double-array 1)))) label)
    (is (= [1.0 0.0] (vec out)) label)))

(deftest equal-lengths-and-a-given-length-are-accepted
  (doseq [[label route] routes]
    (testing label
      (is (= [11.0 22.0] (outcome (route #'sums :dtype :double) (double-array [1 2]) (double-array [10 20]))))
      (is (= 50.0 (outcome (route #'inner) (double-array [1 2]) (double-array [10 20]))))
      (is (= [10.0 50.0] (outcome (route #'running) (double-array [1 2]) (double-array [10 20]))))
      (is (= 0.0 (outcome (route #'inner) (double-array 0) (double-array 0))))
      (is (= 50.0 (outcome (route #'first-inner) (double-array [1 2 9]) (double-array [10 20]) 2))))))

(r/deftm sizes-that-wrap [x :- Long] :- Double
  (let [xs (double-array (long (quot (unchecked-int x) 4294967296)))
        ys (double-array (long (quot x 4294967296)))]
    (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys)))))
(r/deftm int-sizes [i :- Integer j :- Integer] :- Double
  (let [xs (double-array (* i j)) ys (double-array (* (long i) (long j)))]
    (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys)))))
(defn- next-size [log] (swap! log inc))
(r/deftm computed-size [log :- Object ys :- (Array double)] :- Double
  (let [xs (double-array (long (next-size log)))]
    (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys)))))
(r/deftm copied-elements [elements :- Object] :- Long (let [xs (double-array elements)] (alength xs)))
(r/deftm rejected [x :- Double] :- Double
  (let [v (if (== x x) x (throw (ex-info "rejected" {:reason :rejected})))] (+ v 1.0)))

(r/deftm either-array [x :- Long ys :- (Array double)] :- Double
  (let [a (double-array x) b (double-array 1) c (if (== x 2) a b)]
    (reduce! [s 0.0] [c ys] (n/+ s (n/* c ys)))))
(r/deftm products-of-two-widths [x :- Long] :- Double
  (let [i (int x)
        xs (double-array (long (quot (* (int (inc i)) i) 4294967296)))
        ys (double-array (long (quot (* (inc i) i) 4294967296)))]
    (reduce! [s 0.0] [xs ys] (n/+ s (n/* xs ys)))))
(defn bump [^java.util.concurrent.atomic.AtomicLong number] (.incrementAndGet number))
(r/deftm size-that-changes [x :- Object ys :- (Array double)] :- Double
  (let [xs (double-array (long x) 1.0) _ (bump x)] (reduce! [s 0.0] [xs ys] (n/+ s (n/* xs ys)))))

(r/deftm two-conversions [x :- Object] (let [i (unchecked-int x) j (unchecked-int x)] (- j i)))
(r/deftm unused-conversion [x :- Object] (let [_ (unchecked-int x)] 42))

(r/deftm checked-conversions [x :- Object] (let [i (double x) j (double x)] (- j i)))
(r/deftm unused-checked [x :- Object] (let [_ (double x)] 42))
(r/deftm unused-add [x :- Object] (let [_ (+ x 1)] 42))

(r/deftm unused-short [x :- Object] (let [_ (short x)] 42))
(r/deftm unused-comparison [x :- Object] (let [_ (< x 0)] 42))
(r/deftm unused-predicate [x :- Object] (let [_ (pos? x)] 42))
(r/deftm unused-host-cast [x :- Object] (let [_ (clojure.lang.RT/doubleCast x)] 42))
(r/deftm unused-host-add [x :- Object] (let [_ (clojure.lang.Numbers/add x 1)] 42))
(r/deftm unused-imported-cast [x :- Object] (let [_ (RT/doubleCast x)] 42))
(r/deftm unused-dot-add [x :- Object] (let [_ (. clojure.lang.Numbers add x 1)] 42))
(r/deftm unused-boolean-cast [x :- Boolean] (let [_ (double x)] 42))
(r/deftm unused-even [x :- Object] (let [_ (even? x)] 42))
(r/deftm unused-odd [x :- Object] (let [_ (odd? x)] 42))
(r/deftm unused-bit-and [x :- Object] (let [_ (bit-and x 1)] 42))
(r/deftm unused-bit-not [x :- Object] (let [_ (bit-not x)] 42))
(r/deftm unused-bigint [x :- Object] (let [_ (bigint x)] 42))

(deftest a-core-call-outside-the-scalar-vocabulary-can-still-reject-an-object
  (doseq [[label route] routes]
    (testing label
      (doseq [method [#'unused-even #'unused-odd]]
        (is (thrown? ClassCastException ((route method) "text")) (str method)))
      (doseq [method [#'unused-bit-and #'unused-bit-not]]
        (is (thrown? IllegalArgumentException ((route method) "text")) (str method)))
      (is (thrown? NumberFormatException ((route #'unused-bigint) "text")))))
  (doseq [read '[(clojure.core/aget xs i) (clojure.core/alength xs)
                 (raster.arrays/aget xs i) (raster.arrays/alength xs)]]
    (let [call (with-meta read {:raster.effect/object-operand true})]
      (is (not (contains? (:flags (effects/descriptor call)) :object-operand)) (str read)))))

(deftest a-static-member-keeps-its-owner-even-in-dot-syntax
  (let [[_ [_ call]] (:walked (pipeline/show-pipeline #'unused-dot-add))]
    (is (= 'clojure.lang.Numbers (:raster.host/owner (meta call))))
    (is (contains? (:flags (effects/descriptor call)) :object-operand))))

(deftest an-object-is-converted-as-often-as-it-is-written
  (doseq [[label route] routes]
    (testing label
      (let [calls (atom 0) number (proxy [Number] [] (intValue [] (int (swap! calls inc))))]
        (is (= [1 2] [(outcome (route #'two-conversions) number) @calls])))
      (let [calls (atom 0) number (proxy [Number] [] (doubleValue [] (double (swap! calls inc))))]
        (is (= [1.0 2] [(outcome (route #'checked-conversions) number) @calls])))
      (is (thrown? ClassCastException ((route #'unused-boolean-cast) true)))
      (doseq [method [#'unused-conversion #'unused-checked #'unused-add #'unused-short
                      #'unused-comparison #'unused-predicate #'unused-host-cast #'unused-host-add
                      #'unused-imported-cast]]
        (is (thrown? ClassCastException ((route method) "text")) (str method))))))

(deftest a-length-is-that-of-the-array
  (doseq [[label route] routes]
    (testing label
      (is (= 0.0 (outcome (route #'either-array) 2 (double-array 2))))
      (is (= {:reason :size :lengths [2 1]} (outcome (route #'either-array) 2 (double-array 1))))
      (is (= {:reason :size :lengths [0 1]} (outcome (route #'products-of-two-widths) 65536)))
      (is (= 2.0 (outcome (route #'size-that-changes) (java.util.concurrent.atomic.AtomicLong. 1) (double-array [2.0])))))))

(deftest a-check-that-could-fail-is-made
  (doseq [[label route] routes :let [log (atom 0)]]
    (testing label
      (is (= {:reason :size :lengths [0 1]} (outcome (route #'sizes-that-wrap) 4294967297)))
      (is (= 0.0 (outcome (route #'int-sizes) (int 2) (int 3))))
      (is (thrown? Exception ((route #'int-sizes) (int 65536) (int 65536))) "0 by `int` arithmetic, and more than an array holds")
      (is (= [0.0 1] [(outcome (route #'computed-size) log (double-array 1)) @log]) "a size is computed once")
      (is (= {:reason :size :lengths [2 1]} (outcome (route #'computed-size) log (double-array 1))))
      (is (= 3 (outcome (route #'copied-elements) [1 2 3])))
      (is (= {:reason :rejected} (outcome (route #'rejected) ##NaN)) "a check that is no matter of lengths"))))

(r/deftm caught-check [xs :- (Array double) ys :- (Array double)] :- Double
  (try (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys))) (catch clojure.lang.ExceptionInfo _ -1.0)))
(r/deftm caught-before [xs :- (Array double) ys :- (Array double) i :- Long] :- Double
  (try (let [v (aget xs i)] (n/+ v (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys)))))
       (catch ArrayIndexOutOfBoundsException _ -1.0)))
(r/deftm read-before [xs :- (Array double) ys :- (Array double) i :- Long] :- Double
  (let [v (aget xs i)] (n/+ v (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys))))))

(deftest a-call-that-succeeds-still-does
  (doseq [[label route] routes :let [one (double-array 1) two (double-array 2)]]
    (testing label
      (is (= -1.0 (outcome (route #'caught-check) one two)))
      (is (= -1.0 (outcome (route #'caught-before) one two 3)))
      (is (thrown? Exception ((route #'read-before) one two 3)) "with either error"))))

(deftest a-derivative-checks-the-lengths
  (let [xs (double-array [1 2]) ys (double-array [10 20]) long-ys (double-array [10 20 30])
        slope (rev/value+grad #'inner)
        [value dx dy] (slope xs ys)]
    (is (= [50.0 [10.0 20.0] [1.0 2.0]] [value (vec dx) (vec dy)]))
    (is (= {:reason :size :lengths [2 3]} (outcome slope xs long-ys)))
    (is (= {:reason :size :lengths [3 2]} (outcome slope long-ys xs)))
    (is (= {:reason :size :lengths [2 3]} (outcome (jvp/jvp #'inner) xs long-ys (double-array 2) (double-array 3))))))

(deftest a-program-for-a-device-checks-the-lengths
  (doseq [v [#'sums #'inner]
          :let [compiled (equation-first/compile v {:target :cuda:array-lengths-test :dtype :double})
                lowered #(outcome (comp map? :attributes equation-first/lower) compiled [(double-array %1) (double-array %2)])]]
    (is (true? (lowered 3 3)) (str v))
    (is (= {:reason :size :lengths [3 2]} (lowered 3 2)) (str v))))

(deftest a-device-computes-what-is-seen-before-the-check
  (let [[_ bindings] (:backend-applied (pipeline/show-pipeline #'doubled-and-inner :target-device :ocl:0 :dtype :float))
        steps (map #(cond (some #{'throw} (flatten %)) :check
                          (some '#{raster.gpu.ocl-runtime/invoke-registered-kernel raster.compiler.pipeline/invoke-scheduled-executable!}
                                (flatten %)) :kernel)
                   (take-nth 2 (rest bindings)))]
    (is (= [:kernel :check :kernel] (remove nil? steps)))))

(defn- defining
  "The reason a method with this body is refused, at the definition or its first call."
  [body]
  (let [home (create-ns (gensym "raster.compiler.array-lengths-fixture"))]
    (try (binding [*ns* home]
           (refer 'clojure.core)
           (require '[raster.core :refer [deftm reduce! scan]] '[raster.numeric :as n])
           (let [f (eval (list 'do (list 'deftm 'folds '[xs :- (Array double)] body) 'folds))]
             (f (double-array [1 2]))
             :accepted))
         (catch Throwable e (some (comp :reason ex-data) (take-while some? (iterate ex-cause e))))
         (finally (remove-ns (ns-name home))))))

(deftest a-second-accumulator-is-refused
  (is (= :accepted (defining '(reduce! [a 0.0] [xs] (n/+ a xs)))))
  (is (= :accumulators (defining '(reduce! [a 0.0 b 0.0] [xs] (n/+ a xs)))))
  (is (= :accumulators (defining '(scan [a 0.0 b 0.0] [xs] (n/+ a xs))))))
