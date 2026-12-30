(ns raster.gpu.adapter-fixture
  "One FP32 linear layer with a frozen base, two low-rank factors and Adam.
  The gradient comes from the ordinary ordered reverse transform."
  (:require [clojure.walk :as walk]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.passes.reverse :as reverse]))

(defn- program [inputs shapes equations outputs]
  (axes/program [] inputs (update-vals shapes #(vector :float %))
                (walk/postwalk #(if (double? %) (float %) %) equations) outputs))

(defn- fold [axes over reads step]
  (list 'reduce {:axes axes :over over :order :left :identities [(float 0)] :dtypes [:float]} reads step))

(defn- product [m k n a b]
  (fold [['i m] ['j n]] [['t k]] [[a '[i t]] [b '[t j]]]
        '(lambda [acc x y] (region [(let-value p :float (raster.numeric/* x y))] [(raster.numeric/+ acc p)]))))

(defn loss [batch width rank]
  (let [out [batch width]]
    (program '[x w target a b]
             {'x out 'w [width width] 'target out 'a [width rank] 'b [rank width]
              'base out 'hidden [batch rank] 'delta out 'errors [batch] 'total []}
             [['base-product '[base] (product batch width width 'x 'w)]
              ['down '[hidden] (product batch width rank 'x 'a)]
              ['up '[delta] (product batch rank width 'hidden 'b)]
              ['squares '[errors]
               (fold [['i batch]] [['j width]] '[[base [i j]] [delta [i j]] [target [i j]]]
                     '(lambda [acc u v t]
                        (region [(let-value p :float (raster.numeric/+ u v))
                                 (let-value e :float (raster.numeric/- p t))
                                 (let-value q :float (raster.numeric/* e e))]
                                [(raster.numeric/+ acc q)])))]
              ['sum '[total] (fold [] [['i batch]] '[[errors [i]]]
                                   '(lambda [acc e] (region [] [(raster.numeric/+ acc e)])))]]
             '[total])))

(defn- adam [m n]
  (let [shape [m n]]
    (program '[x g m v cm cv]
             {'x shape 'g shape 'm shape 'v shape 'cm [] 'cv [] 'y shape 'mm shape 'vv shape}
             [['update '[y mm vv]
               (list 'map {:axes [['i m] ['j n]]}
                     '[[x [i j]] [g [i j]] [m [i j]] [v [i j]] [cm []] [cv []]]
                     '(lambda [a d p q c h]
                        (region [(let-value m1 :float (raster.numeric/+ (raster.numeric/* 0.9 p) (raster.numeric/* 0.1 d)))
                                 (let-value v1 :float (raster.numeric/+ (raster.numeric/* 0.99 q)
                                                                         (raster.numeric/* 0.01 (raster.numeric/* d d))))
                                 (let-value m2 :float (raster.numeric// m1 c))
                                 (let-value v2 :float (raster.numeric// v1 h))]
                                [(raster.numeric/- a (raster.numeric// (raster.numeric/* 0.001 m2)
                                                                       (raster.numeric/+ (raster.math/sqrt v2) 1.0E-8)))
                                 m1 v1])))]]
             '[y mm vv])))

(def correction
  (program '[powers] '{powers [2] next [2] cm [] cv []}
           '[[advance [next] (map {:axes [[i 2]]} [[powers [i]] i]
                                  (lambda [p k] (region [] [(raster.numeric/* p (select (raster.numeric/== k 0) 0.9 0.99))])))]
             [correction [cm cv] (map {:axes []} [[next [0]] [next [1]]]
                                      (lambda [u v] (region [] [(raster.numeric/- 1.0 u) (raster.numeric/- 1.0 v)])))]]
           '[next cm cv]))

(def step
  '{:inputs [x w target seed a b ma va mb vb powers]
    :calls [[[loss da db] :grad [x w target a b seed]]
            [[next cm cv] :correction [powers]]
            [[ax am av] :adam-a [a da ma va cm cv]]
            [[bx bm bv] :adam-b [b db mb vb cm cv]]]
    :outputs [ax bx am av bm bv next]})

(defn programs [batch width rank]
  {:grad (reverse/vjp (loss batch width rank) {:wrt '[a b]})
   :correction correction :adam-a (adam width rank) :adam-b (adam rank width)})

(defn training [steps]
  (let [params '[x w target seed]
        state (fn [i] (mapv #(vector i %) '[a b ma va mb vb powers]))]
    {:inputs (into params (state 0))
     :calls (mapv (fn [i] [(state (inc i)) step (into params (state i))]) (range steps))
     :outputs (state steps)}))

(defn inputs [batch width rank]
  (let [r (java.util.Random. 77)
        random (fn [n scale] (float-array (repeatedly n #(* scale (- (.nextDouble r) 0.5)))))
        k (* width rank)]
    [(random (* batch width) 1.0) (random (* width width) (/ 2.0 (Math/sqrt width)))
     (random (* batch width) 0.5) (float (/ 0.5 batch))
     (random k 0.03) (random k 0.03)
     (float-array k) (float-array k) (float-array k) (float-array k)
     (float-array [1 1])]))
