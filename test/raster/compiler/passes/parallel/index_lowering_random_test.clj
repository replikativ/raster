(ns raster.compiler.passes.parallel.index-lowering-random-test
  "Random index programs: the lowered index against the value of the program.
  `(check-programs from n)` in a REPL compares as many as wanted."
  (:refer-clojure :exclude [+ - * quot rem])
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.index-expression :as index-expression]
            [raster.compiler.pipeline :as pipeline]
            [raster.core :refer [deftm]]
            [raster.numeric :refer [+ - * quot rem]]))

(def ^:private constants
  [0 1 2 3 7 255 65535 65536 46341 2147483646 2147483647 2147483648 4294967296 3037000500 9223372036854775807
   -1 -2 -2147483648 -2147483649])

(defn- program
  "An index over a `long` i and an `int` w, with two names or more."
  [^java.util.Random random]
  (letfn [(pick [xs] (nth xs (.nextInt random (count xs))))
          (gen [depth names]
            (if (or (zero? depth) (zero? (.nextInt random 5)))
              (if (< (.nextInt random 10) 6) (pick names) (pick constants))
              (let [arg #(gen (dec depth) names)
                    op (pick '[+ + * * - int long inc dec quot rem let sum wrap])]
                (case op
                  (int long inc dec) (list op (arg))
                  (quot rem) (list op (arg) (pick [2 3 4 0 65536]))
                  let (let [n (gensym "n")] (list 'let [n (arg)] (gen (dec depth) (conj names n))))
                  sum (list (pick '[+ *]) (arg) (arg) (arg))
                  wrap (case (int (.nextInt random 4))
                         0 (list 'unchecked-int (arg))
                         1 (list 'unchecked-inc-int (list 'int (arg)))
                         2 (list 'unchecked-add-int (list 'int (arg)) (list 'int (arg)))
                         3 (list 'unchecked-multiply-int (list 'int (arg)) (list 'int (arg))))
                  (list op (arg) (arg))))))]
    (let [a (gensym "a") b (gensym "b")]
      (list 'let [a (gen 2 '[i w]) b (gen 2 ['i 'w a])] (gen 2 ['i 'w a b])))))

(defn- value-of
  "A lowered index in unbounded integers."
  [index i w]
  (letfn [(value [x]
            (cond (integer? x) (bigint x)
                  (= 'i x) (bigint i)
                  (= 'w x) (bigint w)
                  (:argument x) (value (:argument x))
                  :else (let [operands (map value (:arguments x))]
                          (case (:op x)
                            :add (reduce +' operands) :sub (reduce -' operands) :mul (reduce *' operands)
                            :floor-div (clojure.core/quot (first operands) (second operands))
                            :mod (clojure.core/rem (first operands) (second operands))))))]
    (value index)))

(def ^:private points [[0 0] [1 -1] [0 1] [1 1] [5 70000] [123456 2147483647]])

(defn- compared [seed]
  (binding [*ns* (the-ns 'raster.compiler.passes.parallel.index-lowering-random-test)]
    (let [source (program (java.util.Random. seed))
          f (eval (list `deftm 'subject '[i :- Long w :- Integer] (list 'long source)))
          values (mapv (fn [[i w]] (try (bigint (f i (int w))) (catch ArithmeticException _) (catch IllegalArgumentException _)))
                       points)
          walked (:walked (pipeline/show-pipeline f))
          index (when-not (index-expression/requires-scalar-evaluation? walked)
                  (try (index-expression/lower walked '#{i w} (fn [_ message data] (throw (ex-info message (assoc data ::declined true)))))
                       (catch clojure.lang.ExceptionInfo e (when-not (::declined (ex-data e)) (throw e)))))
          lowered (when index (mapv (fn [[i w]] (value-of index i w)) points))]
      {:source source :values values :lowered lowered
       :result (cond (nil? index) :not-lowered
                     (every? nil? values) :lost-failure
                     (every? true? (map #(or (nil? %1) (= %1 %2)) values lowered)) :same
                     :else :wrong)})))

(defn check-programs [from n]
  (group-by :result (map compared (range from (clojure.core/+ from n)))))

(deftest a-lowered-index-is-the-number-of-the-program
  (let [{:keys [same wrong lost-failure]} (check-programs 0 120)]
    (is (empty? wrong))
    (is (empty? lost-failure) "a program that fails for every input is not lowered")
    (is (< 10 (count same)))))
