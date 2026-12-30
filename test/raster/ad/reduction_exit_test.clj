(ns raster.ad.reduction-exit-test
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.arrays :as ra]
            [raster.ad.reverse :as rev]))

(deftm scaled-squares [x :- Double, scale :- Double, cnt :- Long] :- Double
  (loop [i 0 acc 1.0]
    (if (< i (int cnt))
      (let [term (n/* x x)]
        (recur (inc i) (n/+ acc term)))
      (n/* scale (n/* acc acc)))))

(deftest terminal-pullback
  (doseq [compile? [false true]]
    (let [f (rev/value+grad #'scaled-squares :wrt [0 1] :compile? compile?)]
      (when compile? (is (::rev/compiled? (meta f))))
      (is (= [3.0 0.0 1.0 nil] (vec (f 2.0 3.0 0))))
      (is (= [243.0 432.0 81.0 nil] (vec (f 2.0 3.0 2)))))))

(defn- rewrite [step exit]
  (#'rev/carry-loop->scan
   (list 'loop* '[i 0 s 0.0]
         (list 'if '(clojure.core/< i (clojure.core/int cnt))
               (list 'recur '(clojure.core/inc i) step) exit))))

(deftest terminal-eligibility
  (let [step '(raster.numeric/+ s x)
        exit '(raster.numeric/* scale s)
        result (rewrite step exit)]
    (is (= 1 (count (filter #{'raster.par/reduce} (tree-seq coll? seq result)))))
    (is (nil? (rewrite step '(raster.numeric/* i s))))
    (is (nil? (rewrite step '(unknown s))))
    (is (nil? (rewrite step '(if flag s 0.0))))
    (is (nil? (rewrite '(raster.numeric/+ s (unknown x)) exit)))
    (is (nil? (rewrite '(raster.numeric/* s x) exit)))))

(deftm grouped-loss [b :- Double, offsets :- (Array double), groups :- (Array long),
                     n-groups :- Long, cnt :- Long] :- Double
  (let [prior (loop [i 0 s (n/* b b)]
                (if (< i (int n-groups))
                  (let [z (ra/aget offsets i)]
                    (recur (inc i) (n/+ s (n/* z z))))
                  (n/* 0.25 s)))]
    (loop [i 0 s prior]
      (if (< i (int cnt))
        (let [r (n/+ b (ra/aget offsets (ra/aget groups i)))]
          (recur (inc i) (n/+ s (n/* r r))))
        (n/* -0.5 s)))))

(deftest repeated-gathers-and-two-reductions
  (doseq [compile? [false true]]
    (let [f (rev/value+grad #'grouped-loss :wrt [0 1] :compile? compile?)]
      (when compile? (is (::rev/compiled? (meta f))))
      (doseq [ids [[] [1 0 1] [0 0 0 0]]]
        (let [xs [1.0 -3.0 0.5]
              b 2.0
              [v db dx] (f b (double-array xs) (long-array ids) 3 (count ids))
              residuals (map #(+ b (xs %)) ids)
              squares #(reduce + 0.0 (map (fn [x] (* x x)) %))]
          (is (= (* -0.5 (+ (* 0.25 (squares (conj xs b))) (squares residuals))) v))
          (is (= (- (* -0.25 b) (reduce + 0.0 residuals)) db))
          (is (= (reduce (fn [grad i] (update grad i - (+ b (xs i))))
                         (mapv #(* -0.25 %) xs) ids)
                 (vec dx))))))))

(deftm nonlinear-exit [x :- Double, cnt :- Long] :- Double
  (loop [i 0 s x]
    (if (< i (int cnt))
      (let [z (n/* x x)]
        (recur (inc i) (n/+ s z)))
      (Math/log s))))

(deftest nonlinear-exit-and-active-initializer
  (let [f (rev/value+grad #'nonlinear-exit :wrt [0] :compile? true)]
    (is (::rev/compiled? (meta f)))
    (doseq [cnt [0 1 11]]
      (let [[v dx] (f 2.0 cnt)
            s (+ 2.0 (* cnt 4.0))]
        (is (< (abs (- v (Math/log s))) 1e-12))
        (is (< (abs (- dx (/ (+ 1.0 (* 4.0 cnt)) s))) 1e-12))))))

(deftest decline-unsupported-shapes
  (let [step '(raster.numeric/+ s x)
        exit '(raster.numeric/* scale s)]
    (is (nil? (rewrite step '(clojure.core/float s))))
    (is (nil? (rewrite (with-meta step {:raster.type/tag 'float}) exit)))
    (is (nil? (rewrite step (with-meta exit {:raster.op/lexical-callee true}))))
    (is (nil? (rewrite step '(raster.numeric/+ s (loop* [j 0] j)))))
    (is (nil? (rewrite '(raster.numeric/+ s (raster.numeric/* s x)) exit)))))

(deftest preserve-domain-replay-and-free-identifiers
  (let [loop-form '(loop* [i 0 s 0.0]
                     (if (clojure.core/< i 3)
                       (let* [z (raster.numeric/* x x)]
                         (recur (clojure.core/inc i) (raster.numeric/+ s z)))
                       (raster.numeric/* s scale)))]
    (doseq [bound [1.5 'unknown 2147483648 -2147483649]]
      (is (nil? (#'rev/carry-loop->scan (walk/postwalk-replace {3 bound} loop-form)))))
    (is (some? (#'rev/carry-loop->scan loop-form)))
    (is (nil? (rewrite '(raster.numeric/+ s (clojure.core/aget xs k))
                       '(raster.numeric/* s scale))))
    (let [result (with-bindings {#'rev/*gensym-counter* (atom 0)}
                   (rewrite '(raster.numeric/+ s carry_init__1)
                            '(raster.numeric/* s carry_result__3)))]
      (is (some? result))
      (is (not-any? #{'carry_init__1 'carry_result__3} (take-nth 2 (second result)))))))

(deftest lifted-reads-require-a-closed-array-root
  (let [form '(loop* [i 0 s 0.0]
                (if (clojure.core/< i 3)
                  (let* [a xs]
                    (recur (clojure.core/inc i)
                           (raster.numeric/+ s (clojure.core/aget a i))))
                  (raster.numeric/* s scale)))]
    (is (nil? (#'rev/carry-loop->scan form)))
    (is (some? (#'rev/carry-loop->scan
                (walk/postwalk-replace {'(clojure.core/aget a i) '(clojure.core/aget xs i)}
                                       form))))))
