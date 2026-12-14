(ns raster.ad.reduction-exit-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.ad.reverse :as rev]))

(deftm scaled-squares [x :- Double, scale :- Double, cnt :- Long] :- Double
  (loop [i 0 acc 1.0]
    (if (< i cnt)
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
         (list 'if '(clojure.core/< i cnt)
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
