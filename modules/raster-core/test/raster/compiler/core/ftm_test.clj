(ns raster.compiler.core.ftm-test
  "An `ftm` that Clojure's compiler makes has the values and classes of a
  `deftm` with the same body."
  (:require [clojure.test :refer [deftest is]]
            [raster.arrays :as ra]
            [raster.core :refer [deftm ftm]]
            [raster.numeric :as n]
            [raster.par :as par]))

(def ^:private here *ns*)

(def ^:private values
  {'Integer (map int [Integer/MAX_VALUE Integer/MIN_VALUE -1 0]) 'Long [Long/MAX_VALUE -3 0]
   'Float (map float [1.6777216e7 1.1 0.0 ##NaN]) 'Double [1.1 0.0 1e300]})

(def ^:private operations
  '[(- (+ x y) x) (* x y x) (/ x y) (quot x y) (rem x y) (inc x) (dec x) (- x) (abs x) (Math/abs x) (+ 0.1 x) (* 2 x)
    (max x x) (min x (+ x x) x) (unchecked-add-int 1 (int 2)) (if (< x y) (+ x y) (- x y)) (String/valueOf (+ x y))
    ;; boxed by Clojure's compiler
    (+ (try x (finally nil)) y) (/ (try x (finally nil)) (try y (finally nil))) [(+ x x) (- y)]
    ;; loop locals, which it holds in a double or a long
    (loop [i 0 c x] (if (< i 3) (recur (inc i) (+ c x)) c)) (loop [i 0 c x d (+ c x)] (if (< i 2) (recur (inc i) d (+ d x)) [c d]))
    (loop [i 0 c x] (if (< i 3) (recur (inc i) (if (> c x) c x)) (str c))) (+ (loop [i 0] (if (< i 2) (recur (inc i)) x)) y)
    (par/reduce acc x i 3 (+ acc x)) (par/reduce acc x i 3 (if (> x acc) x acc))
    (let [out (int-array 3)] (par/scan out acc (int 1) i 3 int (* acc (int 65537))) (vec out))])

(defn- outcome [f & args]
  (try (let [v (apply f args)] (map (juxt class str) (if (vector? v) v [v]))) (catch Throwable e (class e))))

(defn- compiled [form]
  (binding [*ns* here, *err* (java.io.StringWriter.), *out* (java.io.StringWriter.)] (eval form)))

(deftest arithmetic-is-that-of-a-deftm
  (doseq [[a b] '[[Integer Integer] [Float Float] [Integer Float] [Float Integer] [Long Float] [Float Double] [Long Long] [Double Long]]
          :let [body [['k :- 'Long 'x :- a 'y :- b] (list* `case 'k (mapcat list (range) operations))]
                anonymous (compiled (list* `ftm body)) named (compiled (list* `deftm (gensym "named") body))]
          [k operation] (map-indexed vector operations) x (values a) y (values b)]
    (is (= (outcome named k x y) (outcome #(anonymous %1 %2 %3) k x y)) (pr-str a b operation x y))))

(def ^:private expansions (atom 0))
(defmacro ^:private counted [x] (let [k (swap! expansions inc)] `(n/+ ~x ~k)))

(deftest the-typed-body-and-the-one-for-other-arguments-are-one-expansion
  (reset! expansions 0)
  (let [f (compiled `(ftm [~'x :- ~'Double ~'xs :- (~'Array ~'double)] (counted (ra/aget ~'xs 0))))]
    (is (= 1 @expansions))
    (is (= [2.0 2.0] [(f 0.0 (double-array [1])) (f 0.0 (object-array [1.0]))])))
  (is (= [5/2 3.0] (map (compiled `(ftm [~'x :- ~'Double] (-> ~'x (n/+ 1) (n/+ 1)))) [1/2 1.0])) "The literals beside a Ratio stay"))

(deftest nil-is-no-value-of-a-primitive-parameter
  (doseq [type '[Double Long Integer Float Boolean Character Short Byte]
          :let [f (compiled `(ftm [~'x :- ~type ~'y :- ~'Double] :- ~'Double 1.0))]]
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"No matching method for `ftm` with argument types \[nil, Double\]" (f nil 1.0))
        (str type)))
  (doseq [type '[String (Array float) Object]]
    (is (= 1.0 ((compiled `(ftm [~'x :- ~type] :- ~'Double (if (nil? ~'x) 1.0 2.0))) nil)) (str type))))
