(ns division-probe
  "Compare ordinary and specialized Raster calls with the Julia fixtures."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]))

(deftm divide [x :- Long y :- Long] :- Double (n// x y))
(deftm divide [x :- Integer y :- Integer] :- Double (n// x y))
(deftm quotient [x :- Long y :- Long] :- Long (n/quot x y))
(deftm quotient [x :- Integer y :- Integer] :- Integer (n/quot x y))

(defn result [op x y]
  (try
    (let [z (op x y)]
      (cond
        (instance? Double z) [:double (Double/doubleToRawLongBits z)]
        (instance? Long z) [:long z]
        (instance? Integer z) [:int z]
        :else [:other (str (class z))]))
    (catch ArithmeticException _ :divide-error)))

(with-open [r (io/reader (first *command-line-args*))]
  (let [rows (mapv edn/read-string (line-seq r))
        errors (vec (for [[width a b d q] rows
                          :let [cast (case width 32 int 64 long)]
                          [label op expected] [[:divide n// d] [:quot n/quot q]
                                               [:nested-divide divide d] [:nested-quot quotient q]]
                          :let [actual (result op (cast a) (cast b))]
                          :when (not= actual expected)]
                      [width a b label expected actual]))]
    (prn :rows (count rows) :mismatches (count errors) :examples (take 5 errors))
    (assert (and (= 133 (count rows)) (empty? errors)))))
(shutdown-agents)
