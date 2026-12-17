(ns raster.compiler.passes.reverse-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.reverse :as r]))

(defn recurrence [n order]
  ;; Repeated array, duplicated scalar result, dynamic initial state,
  ;; observable intermediate and simultaneous cross-carry dependency.
  (let [scalar (fixture/tensor []) array (fixture/tensor [n])]
    (list 'soac-program
          {:inputs '[r0 start unused] :effects #{}
           :values {'r0 array 'start scalar 'unused array 'u scalar 'v scalar 'z array}
           :equations {'step {:effects #{} :aliases {}}}}
          [(list '= 'step '[u v z]
                 (list 'scan {:index 'i :extent n :order order :accumulators '[a b]
                              :identities '[start 0.25] :dtypes [:double :double]}
                       '[r0 r0] []
                       '(lambda [a b x y]
                          (region [(let-value t :double (raster.numeric/* a x))]
                                  [(raster.numeric/+ t b) (raster.numeric/+ a y) t]))))]
          '[u v z u])))

(defn- dot [xs ys] (reduce + 0.0 (map * (flatten xs) (flatten ys))))
(defn- shift [args tangent h]
  (letfn [(add [x v] (if (vector? x) (mapv add x v) (+ x (* h v))))]
    (mapv add args tangent)))

(deftest transpose-and-numerical-oracle
  (doseq [order [:left :right] n [0 1 2 7 15]]
    (let [p (recurrence n order) d (r/vjp p)
          xs (mapv #(Math/sin (* 0.4 %)) (range n))
          args [xs 0.75 xs]
          dir [(vec (repeat n 0.5)) -0.25 xs]
          seeds [1.0 0.5 xs -0.25]
          [u v z copy dx start unused] (ir/interpret d (into args seeds))
          jvp (drop 4 (ir/interpret (f/jvp p) (into args dir)))
          objective #(dot (ir/interpret p (shift args dir %)) seeds)
          fd (/ (- (objective 1e-5) (objective -1e-5)) 2e-5)
          pull (dot [dx start unused] dir)]
      (is (= (ir/interpret p args) [u v z copy]))
      (is (= (vec (repeat n 0.0)) unused))
      (is (< (abs (- pull (dot jvp seeds))) 1e-9))
      (is (< (abs (- pull fd)) (* 1e-6 (max 1.0 (abs pull)))))
      ;; Only a is read by a product. b never needs a checkpoint.
      (is (= 4 (count (nth (first (nth d 2)) 2)))))))

(deftest additive-no-tape
  (let [d (r/vjp (fixture/example 3))]
    (is (= 'reduce (first (last (second (nth d 2))))))
    (is (= [[2.0 6.0 12.0] 20.0 8.0 [9.0 15.0 7.0]]
           (ir/interpret d [[1.0 2.0 3.0] [0.0 0.0 0.0] 1.0 2.0])))
    (is (thrown? Exception (ir/interpret d [[1.0 2.0 3.0] [0.0 0.0 0.0] [1.0] 2.0])))))

(deftest higher-orders
  (let [p (recurrence 4 :left)
        d (r/vjp p)
        args [[0.5 -0.25 0.75 1.0] 0.5 [0.0 0.0 0.0 0.0] 1.0 -0.5 [0.5 1.0 1.5 2.0] 2.0]
        direction (mapv #(if (vector? %) (vec (repeat 4 0.25)) 0.5) args)
        weights (ir/interpret d args)
        jvp (drop 7 (ir/interpret (f/jvp d) (into args direction)))
        pull (drop 7 (ir/interpret (r/vjp d) (into args weights)))]
    (is (< (abs (- (dot weights jvp) (dot direction pull))) 1e-10))))

(deftest scan-validation
  (let [[op facts [[eq id outs [scan attrs arrays captures f]]] outputs] (recurrence 3 :left)]
    (doseq [bad [(assoc attrs :identities '[r0 0.5]) (assoc attrs :order :tree)
                 (assoc attrs :identities '[u 0.0]) (assoc attrs :identities '[unknown 0.0])]]
      (is (thrown? Exception
                   (ir/validate! (list op facts [(list eq id outs (list scan bad arrays captures f))]
                                       outputs)))))))

(deftest exact-row-reuse
  (let [[tag facts [[eq id results [kind attrs arrays captures [l params [region locals _]]]]] outputs]
        (recurrence 3 :left)
        source (list tag facts
                     [(list eq id results
                            (list kind attrs arrays captures
                                  (list l params (list region locals '[(raster.numeric/+ t b) a a]))))]
                     outputs)
        pull (r/vjp source)
        args [[2.0 1.0 3.0] 1.0 [0.0 0.0 0.0]]
        seeds [1.0 0.0 [1.0 0.0 0.0] 0.0]
        dir [[1.0 1.0 1.0] 1.0 [0.0 0.0 0.0]]]
    ;; The third output already holds incoming a. No fourth result needed.
    (is (= (nth source 2) (subvec (nth pull 2) 0 1)))
    (is (= (dot seeds (drop 4 (ir/interpret (f/jvp source) (into args dir))))
           (dot dir (drop 4 (ir/interpret pull (into args seeds))))))))

(deftest dead-nonlinear-carry
  (let [[tag facts [m [_ id results [_ attrs arrays]]] _] (fixture/example 3)
        eq (list '= id results
                 (list 'reduce attrs arrays []
                       '(lambda [a b x] (region [] [(raster.numeric/+ a x)
                                                    (raster.numeric/* b x)]))))
        p (list tag facts [m eq] '[total])
        d (r/vjp p)]
    (is (= eq (second (nth d 2))))
    (is (= [20.0 [3.0 5.0 7.0]] (ir/interpret d [[1.0 2.0 3.0] 1.0])))))

(defn product-history [order expose-final? mapped?]
  (let [v (fixture/tensor [2]) s (fixture/tensor [])
        inputs (if mapped? '[z] '[x])
        factor (if mapped? 'x '(raster.numeric/* x x))
        body (list 'lambda '[t x] (list 'region [] [(list 'raster.numeric/* 't factor) 't]))
        eq (list '= 'step '[final y]
                 (list 'scan {:index 'i :extent 2 :order order :accumulators '[t]
                              :identities '[start] :dtypes [:double]} inputs [] body))
        square '(= square [z] (map {:index i :extent 2} [x] []
                                    (lambda [x] (region [] [(raster.numeric/* x x)]))))
        equations (if mapped? [square eq] [eq])]
    (list 'soac-program
          {:inputs '[x start] :effects #{}
           :values (cond-> {'x v 'start s 'final s 'y v} mapped? (assoc 'z v))
           :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
          equations (if expose-final? '[y final] '[y]))))

(deftest absent-is-not-numeric-zero
  (doseq [order [:left :right] mapped? [true false]]
    (let [orient #(if (= order :left) % (vec (reverse %)))
          args [(orient [2.0 1e200]) 1.0 [1.0 1.0]]
          evaluate (fn [exposed?]
                     (ir/interpret (r/vjp (product-history order exposed? mapped?))
                                   (cond-> args exposed? (conj 0.0))))]
      (is (= [(orient [1.0 4.0]) (orient [4.0 0.0]) 5.0] (evaluate false)))
      ;; An explicitly supplied zero cotangent still multiplies infinity.
      (is (Double/isNaN (last (evaluate true)))))))
