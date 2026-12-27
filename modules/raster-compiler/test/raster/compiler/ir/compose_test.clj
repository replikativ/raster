(ns raster.compiler.ir.compose-test
  "Two programs as one: its results are those of the second on the first's."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.compose :as compose]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.fusion :as fusion]))

(defn- program [sizes values inputs body outputs]
  (list 'soac-program
        {:inputs inputs :values (update-vals values fixture/tensor) :effects #{} :sizes sizes
         :equations (zipmap (map second body) (repeat {:effects #{} :aliases {}}))}
        body outputs))

(def ^:private scaled
  "z = x * c over n, and s, the sum of x."
  (program '[n] '{x [n] c [] z [n] s []} '[x c]
           '[(= e0 [z] (map {:index i :extent n} [x] [c] (lambda [x c] (region [] [(raster.numeric/* x c)]))))
             (= e1 [s] (reduce {:index i :extent n :identities [0.0] :dtypes [:double] :accumulators [a] :order :left} [x] []
                               (lambda [a x] (region [] [(raster.numeric/+ a x)]))))]
           '[z s]))

(def ^:private folded
  "t = c + the sum of x - y, from the start c. Its names are those of `scaled`."
  (program '[n m] '{x [n] y [n] z [m] c [] s [] e1 [m]} '[x y z c]
           '[(= e0 [s] (reduce {:index i :extent n :identities [c] :dtypes [:double] :accumulators [a] :order :left} [x y] []
                               (lambda [a x y] (region [(let-value d :double (raster.numeric/- x y))] [(raster.numeric/+ a d)]))))
             (= z0 [e1] (map {:index i :extent m} [z] [s] (lambda [z s] (region [] [(raster.numeric/* z s)]))))]
           '[s e1]))

(defn- reason [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest a-chain-is-the-second-after-the-first
  (let [x [1.0 -2.0 0.5] y [0.25 0.5 4.0] z [3.0 7.0]
        [zs s] (ir/interpret scaled [x 2.0])
        both (compose/chain scaled folded '{x z c s})]
    (is (= (into [zs s] (ir/interpret folded [zs y z s]))
           (ir/interpret both [x 2.0 y z])
           (ir/interpret (fusion/fuse both) [x 2.0 y z])))
    ;; The size of what is passed on is one, whatever it is called.
    (is (= 2 (count (ir/sizes both))))
    (is (= :size (reason #(ir/interpret both [x 2.0 [1.0] z]))))
    (let [[a b c d] ((jvm/compile-program both) (double-array x) 2.0 (double-array y) (double-array z))]
      (is (= (ir/interpret both [x 2.0 y z]) [(vec a) b c (vec d)])))
    ;; One value for two inputs makes their sizes one.
    (is (= '[n] (ir/sizes (compose/chain scaled folded '{x z y x z z}))))
    (is (= [s (first (ir/interpret folded [zs zs zs 1.0]))]
           (butlast (ir/interpret (compose/chain scaled folded '{x z y z z z} '[s]) [x 2.0 1.0]))))
    ;; A name of the second goes by another one, and is told.
    (let [{:keys [renamed]} (meta both)]
      (is (= 's (renamed 'c)))
      (is (= (map renamed '[s e1]) (drop 2 (last both)))))))

(deftest concrete-sizes
  (let [three (ir/bind-sizes scaled '{n 3}) two (ir/bind-sizes folded '{n 2 m 2})]
    (is (= '[m] (ir/sizes (compose/chain three folded '{x z}))))
    (is (= [3] (get-in (second (compose/chain three folded '{x z})) [:values 'y :shape])))
    (is (= :size (reason #(compose/chain three two '{x z}))))))

(deftest a-fixed-input-is-a-constant
  (let [p (compose/fix scaled 'c 2.0)]
    (is (= '[x] (:inputs (second p))))
    (is (= (ir/interpret scaled [[1.0 3.0] 2.0]) (ir/interpret p [[1.0 3.0]])))
    (is (= :input (reason #(compose/fix scaled 'x 2.0))))
    (is (= :input (reason #(compose/fix p 'c 2.0))))))

(deftest what-does-not-compose
  (is (= :wiring (reason #(compose/chain scaled folded '{x s}))))
  (is (= :wiring (reason #(compose/chain scaled folded '{x unknown}))))
  (is (= :wiring (reason #(compose/chain scaled folded '{unknown z}))))
  (is (= :output (reason #(compose/chain scaled folded '{x z} '[x]))))
  (is (= :destination (reason #(compose/chain (ir/place scaled 'z 'x) folded '{c s})))))
