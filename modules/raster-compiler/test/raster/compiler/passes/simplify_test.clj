(ns raster.compiler.passes.simplify-test
  "What `simplify` finds in small programs. That the values stay is checked on
  random programs by `raster.compiler.passes.differential-test`."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.simplify :as simplify]))

(def ^:private program @#'ft/program)
(def ^:private over @#'ft/over)
(def ^:private fold @#'ft/fold)

(defn- simplified
  "The simplified program, checked: the values and those of its compiled form."
  [p]
  (let [q (simplify/simplify p) f (jvm/compile-program p)]
    (doseq [k [0 1 4] adversarial? [false true]
            :let [args (lt/arguments p k adversarial?) want (lt/bits (ir/interpret p args)) y (apply f (lt/native p args))]]
      (is (= want (lt/bits (ir/interpret q args))))
      (is (= want (lt/bits (if (= 1 (count (last p))) [y] y)))))
    q))

(defn- shape
  "Each equation as [results kind number of locals], and the outputs."
  [[_ _ body outputs]]
  [(mapv (fn [[_ _ results [kind _ _ _ [_ _ [_ locals]]]]] [results kind (count locals)]) body) outputs])

(deftest a-carry-that-stays-is-its-initial-value
  (is (= '[[[[w] map 1]] [w]]
         (shape (simplified (program [['e '[s w] 'scan (fold :left '[a] [0.5]) '[x] [] '[a u] '[a (+ a u)]]] '[w])))))
  ;; b stays because a does.
  (is (= '[[[[w] map 1]] [start w]]
         (shape (simplified (program [['e '[s t w] 'scan (fold :left '[a b] '[start start]) '[x] '[start]
                                       '[a b u c] '[c (select 1.0 a u) (+ b u)]]] '[t w])))))
  ;; 0.0 and -0.0 are two numbers.
  (is (= '[[[[s] reduce 0]] [s]]
         (shape (simplified (program [['e '[s] 'reduce (fold :left '[a] [0.0]) '[x] [] '[a u] '[-0.0]]] '[s]))))))

(deftest what-is-known-is-put-in
  (is (= '[[[[b] map 1]] [b]]
         (shape (simplified (program [['e0 '[a] 'map (over 'n) '[x] [] '[u] '[1.0]]
                                      ['e1 '[b] 'map (over 'n) '[a x y] [] '[f u v] '[(select f (+ u v) (* u v))]]]
                                     '[b])))))
  ;; A literal that is an output has an equation.
  (is (= '[[[[s] scalar 0]] [s s]]
         (shape (simplified (program [['e '[s] 'reduce (fold :left '[a] [0.5]) '[x] [] '[a u] '[a]]] '[s s]))))))

(deftest what-nobody-reads-goes
  (is (= '[[[[t] reduce 1]] [t]]
         (shape (simplified (program [['e0 '[a] 'map (over 'n) '[y] [] '[u] '[(* u u)]]
                                      ['e1 '[s t w] 'scan (fold :left '[a b] [0.0 0.0]) '[x a] []
                                       '[a b u v] '[(+ a v) (+ b u) (* a u)]]]
                                     '[t])))))
  ;; A carry that another one reads is needed, and so is what is written.
  (is (= '[[[[s t] reduce 2]] [t]]
         (shape (simplified (program [['e '[s t] 'reduce (fold :left '[a b] [0.0 0.0]) '[x] []
                                       '[a b u] '[(+ a u) (+ a b)]]] '[t])))))
  (is (= '[[[[w] map 1] [[s] reduce 1]] [s]]
         (shape (simplified (ir/place (program [['e0 '[w] 'map (over 'n) '[x] [] '[u] '[(* u u)]]
                                                ['e1 '[s] 'reduce (fold :left '[a] [0.0]) '[x] [] '[a u] '[(+ a u)]]]
                                               '[s]) 'w 'y))))))
