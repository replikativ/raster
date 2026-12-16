(ns raster.compiler.core.index-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :refer [deftm]]))

(deftm read-index [xs :- (Array double) i :- Long] :- Double (aget xs i))
(deftm wrapping-index [xs :- (Array double) i :- Long] :- Double
  (aget xs (unchecked-int i)))
(deftm write-index [xs :- (Array double) i :- Long x :- Double] :- Double
  (aset xs i x))
(deftm write-loop [xs :- (Array double) i :- Long x :- Double] :- Double
  (aset xs i (loop [n 1] (if (pos? n) (recur (dec n)) x))))
(deftm two-writes [xs :- (Array double) i :- Long x :- Double] :- Double
  (aset xs i (aset xs 0 x)))

(deftest checked-index-before-array-access
  (let [a (double-array [2.0])]
    (doseq [i [Long/MIN_VALUE -4294967296 -2147483649 2147483648 4294967296 Long/MAX_VALUE]]
      (is (thrown? ArithmeticException (read-index a i)))
      (doseq [write [write-index write-loop two-writes]]
        (is (thrown? ArithmeticException (write a i 3.0)))
        (is (= [2.0] (vec a)))))
    (is (= 2.0 (wrapping-index a 4294967296)))
    (doseq [i [Integer/MIN_VALUE -1 1 Integer/MAX_VALUE]]
      (is (thrown? ArrayIndexOutOfBoundsException (read-index a (long i)))))
    ;; In-range Int conversion succeeds, then the value expression runs
    ;; before the JVM store performs its actual bounds check.
    (is (thrown? ArrayIndexOutOfBoundsException (two-writes a 1 4.0)))
    (is (= [4.0] (vec a)))
    (is (= 5.0 (write-loop a 0 5.0)))
    (is (= [5.0] (vec a)))))
