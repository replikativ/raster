(ns raster.compiler.passes.scan-fusion-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.passes.scan-fusion :as fusion]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.reverse :as r]))

(defn- chain [n order consumer init outputs]
  (let [v (fixture/tensor [n]) s (fixture/tensor [])
        facts {:inputs '[x start] :effects #{}
               :values {'x v 'start s 'a s 'y v 'z v 'b s}
               :equations (zipmap '[s0 m s1] (repeat {:effects #{} :aliases {}}))}
        attrs {:index 'i :order order :extent n :identities '[start]
               :accumulators '[s0] :dtypes [:double]}]
    (list 'soac-program facts
          [(list '= 's0 '[a y]
                 (list 'scan attrs '[x] []
                       '(lambda [s0 x] (region [(let-value s1 :double (raster.numeric/+ s0 x))]
                                             [s1 s0]))))
           (list '= 'm '[z]
                 (list 'map {:index 'i :extent n} '[y y] []
                       '(lambda [s0 s1] (region [] [(raster.numeric/* s0 s1)]))))
           (list '= 's1 '[b]
                 (list (if (= consumer :reduce) 'reduce 'scan)
                       (assoc attrs :order (if (= consumer :reduce) :left consumer)
                              :identities [init])
                       '[z x] []
                       '(lambda [s0 x y]
                          (region [] [(raster.numeric/+ s0 (raster.numeric/+ x y))]))))]
          outputs)))

(defn- bits [xs] (mapv #(Double/doubleToRawLongBits %) (flatten xs)))

(deftest fusion-preserves-order-and-sharing
  (doseq [n [0 1 5 11] [order consumer] [[:left :left] [:right :right] [:left :reduce]]
          outputs ['[b a] '[y b z y a]]]
    (let [p (chain n order consumer 0.25 outputs)
          {:keys [program removed]} (fusion/inspect p)
          args [(vec (take n (cycle [1.0e20 1.0 -1.0e20 -0.0 0.25]))) -0.0]]
      (is (= 1 (count (nth program 2))))
      (is (= (if (= 2 (count outputs)) '[y z] []) removed))
      (is (= outputs (last program)))
      (is (= program (fusion/fuse program)))
      (is (= (bits (ir/interpret p args)) (bits (ir/interpret program args)))))))

(deftest barriers
  (doseq [[order init reason] [[:right 0.5 :direction] [:left 'a :initial-state]]]
    (let [p (chain 4 :left order init '[b])
          {:keys [program decisions removed]} (fusion/inspect p)
          args [[1.0 -0.5 2.0 -1.0] 0.5]]
      (is (= reason (:reason (last decisions))))
      (is (= '[y] removed))
      (is (= 2 (count (nth program 2))))
      (is (= (ir/interpret p args) (ir/interpret program args)))))
  (let [p (chain 3 :left :left 0.0 '[a b])]
    (is (thrown? Exception (fusion/fuse (apply list (update (vec p) 1 assoc :effects #{:io})))))))

(deftest commutes-with-differentiation-on-exact-inputs
  (doseq [order [:left :right] n [0 1 6]]
    (let [p (chain n order order 1.0 '[b a])
          args [(vec (take n (cycle [0.25 1.0 -0.5]))) 0.5]]
      (doseq [[transform seeds] [[f/jvp [(vec (repeat n 1.0)) 0.25]]
                                 [r/vjp [2.0 -0.5]]]]
        (let [run #(ir/interpret % (into args seeds))
              reference (run (transform p))]
          (is (= reference (run (transform (fusion/fuse p)))))
          (is (= reference (run (fusion/fuse (transform p))))))))))

(deftest preserve-ordered-cotangent-contributions
  ;; Fusion is scheduled after differentiation. Even when primals agree,
  ;; merging operand ports before VJP can change the order of additions.
  (let [v (fixture/tensor [1])
        p '(soac-program
            {}
            [(= a [s y] (scan {:index i :extent 1 :order :left :accumulators [t]
                               :identities [0.0] :dtypes [:double]}
                              [x] [] (lambda [t x] (region [] [t x]))))
             (= b [u v w] (map {:index i :extent 1} [y y y] []
                               (lambda [a b c] (region [] [c b a]))))]
            [u v w])
        facts {:inputs '[x] :effects #{}
               :values (assoc (zipmap '[x y u v w] (repeat v)) 's (fixture/tensor []))
               :equations (zipmap '[a b] (repeat {:effects #{} :aliases {}}))}
        program (apply list (assoc (vec p) 1 facts))
        result #(last (ir/interpret % [[3.0] [1e20] [-1e20] [1.0]]))]
    (is (= [0.0] (result (r/vjp program))))
    (is (= [0.0] (result (fusion/fuse (r/vjp program)))))))

(deftest capture-availability
  (doseq [capture '[start a] n [0 4]]
    (let [[tag facts [producer _ fold] outs] (chain n :left :left 0.0 '[b])
          consumer (list '= 'm '[z]
                         (list 'map {:index 'i :extent n} '[y] [capture capture]
                               '(lambda [x u v]
                                  (region [] [(raster.numeric/+ u (raster.numeric/* x v))]))))
          p (list tag facts [producer consumer fold] outs)
          args [(mapv double (range n)) 0.5]
          {:keys [program decisions]} (fusion/inspect p)]
      ;; A final carry is available only once its producing loop ends.
      (is (= (if (= capture 'a) :capture :compose) (:reason (second decisions))))
      (is (= (ir/interpret p args) (ir/interpret program args)))
      (let [d (r/vjp p {:wrt '[start]})]
        (is (= (ir/interpret d (conj args 1.0))
               (ir/interpret (fusion/fuse d) (conj args 1.0))))))))

(deftest terminal-only-scan
  (doseq [n [0 1 65] order [:left :right]]
    (let [[tag facts [step]] (chain n order order 0.0 '[a])
          p (list tag (-> facts (update :values select-keys '[x start a y])
                          (update :equations select-keys '[s0])) [step] '[a])
          {:keys [program removed]} (fusion/inspect p)
          args [(vec (repeat n 0.25)) -0.0]]
      (is (= '[y] removed))
      (is (= (bits (ir/interpret p args)) (bits (ir/interpret program args))))
      (is (= program (fusion/fuse program))))))
