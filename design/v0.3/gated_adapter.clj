(ns gated-adapter
  "A checkpoint-shaped gated MLP. The arithmetic and AD see FP32 tensors.
  The physical representation of a frozen operand is selected at binding."
  (:require [clojure.walk :as walk]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.compose :as compose]
            [raster.compiler.passes.reverse :as reverse]
            [raster.gpu.adapter-fixture :as optimizer]))

(def weights '[wg wu wd])
(def factors '[ag bg au bu ad bd])

(defn- fold [axes over reads step]
  (list 'reduce {:axes axes :over over :order :left :identities [(float 0)] :dtypes [:float]} reads step))

(defn- product [batch in out x w]
  (fold [['i batch] ['j out]] [['k in]] [[x '[i k]] [w '[j k]]]
        '(lambda [acc a b] (region [(let-value p :float (raster.numeric/* a b))] [(raster.numeric/+ acc p)]))))

(defn- projection [batch {:keys [in out rank scale]} x w a b y]
  (let [[base low delta] (map #(symbol (str y %)) ["base" "low" "delta"])
        shape [batch out]]
    [{w [out in] a [rank in] b [out rank] base shape low [batch rank] delta shape y shape}
     [[base [base] (product batch in out x w)]
      [low [low] (product batch in rank x a)]
      [delta [delta] (product batch rank out low b)]
      [y [y] (list 'map {:axes [['i batch] ['j out]]} [[base '[i j]] [delta '[i j]]]
                   (list 'lambda '[u v] (list 'region [] [(list 'raster.numeric/+ 'u
                                                                (list 'raster.numeric/* (float scale) 'v))])))]]]))

(defn- mlp [batch [gate up down]]
  (let [[g ge] (projection batch gate 'x 'wg 'ag 'bg 'gate)
        [u ue] (projection batch up 'x 'wu 'au 'bu 'up)
        [d de] (projection batch down 'z 'wd 'ad 'bd 'y)
        h (:out gate)
        n (:out down)
        shapes (merge g u d {'x [batch (:in gate)] 'z [batch h]})
        gelu (list 'map {:axes [['i batch] ['j h]]} '[[gate [i j]] [up [i j]]]
                   '(lambda [v u]
                      (region [(let-value p :float (raster.numeric/* 0.044715 v))
                               (let-value q :float (raster.numeric/* (raster.numeric/* p v) v))
                               (let-value t :float (raster.math/tanh (raster.numeric/* 0.7978845608028654 (raster.numeric/+ v q))))
                               (let-value a :float (raster.numeric/* (raster.numeric/* 0.5 v) (raster.numeric/+ 1.0 t)))]
                              [(raster.numeric/* a u)])))
        equations (vec (concat ge ue [['activation '[z] gelu]] de))]
    (axes/program [] (into '[x] (concat weights factors))
                  (update-vals shapes #(vector :float %))
                  (walk/postwalk #(if (double? %) (float %) %) equations) '[y])))

(defn- objective [batch n]
  (let [squares (fold [['i batch]] [['j n]] '[[y [i j]] [target [i j]]]
                      '(lambda [acc v t] (region [(let-value e :float (raster.numeric/- v t))]
                                                 [(raster.numeric/+ acc (raster.numeric/* e e))])))
        total (fold [] [['i batch]] '[[errors [i]]] '(lambda [acc e] (region [] [(raster.numeric/+ acc e)])))]
    (axes/program [] '[y target]
                  {'y [:float [batch n]] 'target [:float [batch n]] 'errors [:float [batch]] 'total [:float []]}
                  [['squares '[errors] squares] ['sum '[total] total]] '[total])))

(defn- stack [batch layers]
  (assert (and (seq layers) (zero? (rem (count layers) 3))))
  (let [[p & more] (map #(mlp batch %) (partition 3 layers))]
    (reduce (fn [[p ws fs] q]
              (let [r (compose/chain p q {'x (first (last p))} [])
                    rename (:renamed (meta r))]
                [r (into ws (map rename weights)) (into fs (map rename factors))]))
            [p weights factors] more)))

(defn training
  "Compose the stack before differentiation. The diagnostic call exports
  the objective and cotangents. The training call returns only new state."
  [batch layers]
  (let [[forward weights factors] (stack batch layers)
        prediction (first (last forward))
        p (compose/chain forward (objective batch (:out (last layers))) {'y prediction} [])
        n (count factors)
        gradients (mapv #(vector :gradient %) factors)
        grad (reverse/vjp p {:wrt (into '[x] factors)})
        predict-args (into '[x] (concat weights factors))
        args (into '[x target] (concat weights factors '[seed]))
        compute [(into '[loss dx] gradients) :grad (conj (:inputs (second p)) 'seed)]
        diagnostic {:inputs args :calls [compute] :outputs (first compute)}
        moments (fn [tag] (mapv #(vector tag %) factors))
        state (fn [tag] (into [] (concat (moments [tag :param]) (moments [tag :m]) (moments [tag :v]) [[tag :powers]])))
        [params ms vs] (partition n (state :old))
        inputs (into '[x target seed] (concat weights (state :old)))
        adam (mapv (fn [name] (get-in (second p) [:values name :shape])) factors)
        outputs (state :new)
        updates (mapv (fn [i shape g a m v]
                        [[(outputs i) (outputs (+ n i)) (outputs (+ n n i))]
                         (keyword (str "adam-" (first shape) "-" (second shape))) [a g m v 'cm 'cv]])
                      (range) adam gradients params ms vs)]
    {:weights weights
     :predict {:inputs predict-args :calls [['[y] :forward (:inputs (second forward))]] :outputs '[y]}
     :diagnostic diagnostic
     :step {:inputs inputs
            :calls (into [[(first compute) diagnostic (into '[x target] (concat weights params '[seed]))]
                          [[(last outputs) 'cm 'cv] :correction [[:old :powers]]]] updates)
            :outputs outputs}
     :programs (into {:forward forward :grad grad :correction optimizer/correction}
                     (for [[k shape] (zipmap (map second updates) adam)] [k (apply optimizer/adam shape)]))}))
