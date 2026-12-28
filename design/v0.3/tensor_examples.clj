(ns tensor-examples
  "The programs of tensors.md, section 8, for `tensor-probe`, each with something to compare it with:
  finite differences, another way to compute the same, or plain Clojure. `(check)` runs all."
  (:require [clojure.walk :as walk]
            [raster.math]
            [raster.numeric]
            [tensor-probe :as t]))

(def ^:private ops
  (into '{exp raster.math/exp log raster.math/log tanh raster.math/tanh sqrt raster.math/sqrt}
        (map (fn [op] [op (symbol "raster.numeric" (name op))])) '[+ - * / < <= min max]))

(defn- equation
  "[[results] (kind attrs [reads] [params] locals? [terms])], short for an equation."
  [k [results [kind attrs reads params & more]]]
  (let [id (symbol (str "e" k))]
    (list '= id results
          (cond (= 'loop kind) (list 'loop attrs (vec (map-indexed #(equation (str k "_" %1) %2) reads)))
                (= 'search kind) (list 'search attrs reads nil)
                :else (let [[locals terms] (if (next more) more [[] (first more)])
                            locals (mapv (fn [[x d term]] (list 'let-value x d (walk/postwalk-replace ops term))) (partition 3 locals))]
                        (list kind attrs reads (list 'lambda params (list 'region locals (walk/postwalk-replace ops terms)))))))))

(defn program [inputs body outputs]
  {:inputs inputs :body (vec (map-indexed equation body)) :outputs outputs})

(defn numbers
  "A tensor of numbers that look random."
  [seed & shape]
  (let [r (java.util.Random. seed)] (t/tensor shape (repeatedly (reduce * shape) #(- (.nextDouble r) 0.5)))))

(defn- flat [x] (if (number? x) [x] (:data x)))

(defn close? [tolerance a b]
  (and (= (:shape a) (:shape b)) (every? true? (map #(<= (abs (- %1 %2)) (* tolerance (+ 1.0 (abs %1)))) (flat a) (flat b)))))

(defn difference
  "The central differences of the number `(f args)` for each element of the input x."
  [f args x]
  (let [h 1e-5 at (fn [i d] (f (if (number? (args x)) (update args x + d) (update-in args [x :data i] + d))))
        ds (mapv #(/ (- (at % h) (at % (- h))) (* 2 h)) (range (count (flat (args x)))))]
    (if (number? (args x)) (first ds) (assoc (args x) :data ds))))

;; Two layers, softmax and cross-entropy

(def ^:private softmax
  ;; Of z over its last axis, for the axes before it.
  '[[[top] (reduce {:axes [[b B]] :over [[c C]] :identities [##-Inf]} [[z [b c]]] [m u] [(max m u)])]
    [[e] (map {:axes [[b B] [c C]]} [[z [b c]] [top [b]]] [u m] [(exp (- u m))])]
    [[total] (reduce {:axes [[b B]] :over [[c C]] :identities [0.0]} [[e [b c]]] [s u] [(+ s u)])]
    [[p] (map {:axes [[b B] [c C]]} [[e [b c]] [total [b]]] [u s] [(/ u s)])]])

(def layers
  (program '{x [:double B N] y [:double B C] w1 [:double N H] w2 [:double H C]}
           (concat '[[[z1] (reduce {:axes [[b B] [h H]] :over [[n N]] :identities [0.0]} [[x [b n]] [w1 [n h]]] [s u v] [(+ s (* u v))])]
                     [[a] (map {:axes [[b B] [h H]]} [[z1 [b h]]] [u] [(tanh u)])]
                     [[z] (reduce {:axes [[b B] [c C]] :over [[h H]] :identities [0.0]} [[a [b h]] [w2 [h c]]] [s u v] [(+ s (* u v))])]]
                   softmax
                   '[[[loss] (reduce {:axes [] :over [[b B] [c C]] :identities [0.0]} [[y [b c]] [z [b c]] [top [b]] [total [b]]]
                                     [s y u m n] [(- s (* y (- (- u m) (log n))))])]
                     ;; The pullback. Each product is a fold over the axis that the operand does not have.
                     [[dz] (map {:axes [[b B] [c C]]} [[p [b c]] [y [b c]]] [p y] [(- p y)])]
                     [[dw2] (reduce {:axes [[h H] [c C]] :over [[b B]] :identities [0.0]} [[a [b h]] [dz [b c]]] [s u v] [(+ s (* u v))])]
                     [[dz1] (reduce {:axes [[b B] [h H]] :over [[c C]] :identities [0.0]} [[dz [b c]] [w2 [h c]]] [s u v] [(+ s (* u v))])]
                     [[dw1] (reduce {:axes [[n N] [h H]] :over [[b B]] :identities [0.0]} [[x [b n]] [dz1 [b h]] [a [b h]]]
                                    [s u v a] [(+ s (* u (* v (- 1.0 (* a a)))))])]])
           '[loss dw1 dw2]))

(defn check-layers []
  (let [sizes '{B 3 N 4 H 5 C 3}
        args {'x (numbers 1 3 4) 'w1 (numbers 2 4 5) 'w2 (numbers 3 5 3) 'y (t/tensor [3 3] [1.0 0.0 0.0 0.0 0.0 1.0 0.0 1.0 0.0])}
        run #(t/interpret layers % sizes) [_ dw1 dw2] (run args)]
    (and (close? 1e-6 dw1 (difference (comp first run) args 'w1)) (close? 1e-6 dw2 (difference (comp first run) args 'w2)))))

;; Attention, for all positions at once and one by one with a cache

(defn- attention
  "The value for a query over the keys and values of the first `to` positions. q, and what is computed, have
  the axes of `at` first."
  [at to shape]
  (let [at-h (conj at '[h H]) i (mapv first at) ih (conj i 'h) l ['l to]]
    [['[score] (list 'reduce {:axes (conj at-h l) :over '[[d D]] :identities [0.0] :shape shape :else 0.0} [['q (conj ih 'd)] '[k2 [l h d]]] '[s u v] '[(+ s (* u v))])]
     ['[top] (list 'reduce {:axes at-h :over [l] :identities [##-Inf]} [['score (conj ih 'l)]] '[m u] '[(max m u)])]
     ['[total] (list 'reduce {:axes at-h :over [l] :identities [0.0]} [['score (conj ih 'l)] ['top ih]] '[s u m] '[(+ s (exp (- u m)))])]
     ['[out] (list 'reduce {:axes (conj at-h '[d D]) :over [l] :identities [0.0]}
                   [['score (conj ih 'l)] ['top ih] ['total ih] '[v2 [l h d]]] '[s u m n v] '[(+ s (* (/ (exp (- u m)) n) v))])]]))

(def all-positions
  (program '{q [:double T H D] k2 [:double T H D] v2 [:double T H D]} (attention '[[i T]] '(+ i 1) '[T H T]) '[out]))

(def with-cache
  ;; The arrays of the cache are longer than what is used of them.
  (program '{qs [:double T H D] ks [:double T H D] vs [:double T H D] k0 [:double M H D] v0 [:double M H D]}
           [['[k v outs]
             (list 'loop '{:index i :extent T :carries [[k k0 k2] [v v0 v2]] :stack [out]}
                   (into '[[[k2] (scatter {:axes [[h H] [d D]] :into k :by :set :to [i h d]} [[ks [i h d]]] [u] [u])]
                           [[v2] (scatter {:axes [[h H] [d D]] :into v :by :set :to [i h d]} [[vs [i h d]]] [u] [u])]
                           [[q] (map {:axes [[h H] [d D]]} [[qs [i h d]]] [u] [u])]]
                         (attention [] '(+ i 1) '[H M])))]]
           '[outs]))

(defn check-attention []
  (let [[q k v] (map #(numbers % 5 2 3) [1 2 3]) sizes '{T 5 H 2 D 3 M 8} empty (t/tensor [8 2 3] (repeat 48 ##NaN))]
    (= (t/interpret all-positions {'q q 'k2 k 'v2 v} sizes)
       (t/interpret with-cache {'qs q 'ks k 'vs v 'k0 empty 'v0 empty} sizes))))

;; A matrix of int8 with a scale for each block

(def quantized
  (program '{codes [:int8 M B S] scales [:float M B] xs [:int8 B S] x-scale [:float B]}
           '[[[part] (reduce {:axes [[m M] [b B]] :over [[s S]] :identities [0] :dtypes [:int32]} [[codes [m b s]] [xs [b s]]] [a u v]
                             [(+ a (* (convert {:from :int8 :to :int32} u) (convert {:from :int8 :to :int32} v)))])]
             [[y] (reduce {:axes [[m M]] :over [[b B]] :identities [#=(float 0.0)]} [[part [m b]] [scales [m b]] [x-scale [b]]] [a p s x]
                          [(+ a (* (convert {:from :int32 :to :float} p) (* s x)))])]]
           '[y]))

(defn check-quantized []
  (let [[M B S] [3 2 8] bytes (fn [seed n] (let [r (java.util.Random. seed)] (vec (repeatedly n #(long (- (.nextInt r 256) 128))))))
        codes (bytes 1 48) xs (bytes 2 16) scales (mapv float [0.5 0.25 1.0 0.125 2.0 0.5]) x-scale (mapv float [0.5 0.25])
        want (for [m (range M)]
               (reduce (fn [a b] (float (+ a (float (* (float (reduce + (for [s (range S)] (* (codes (+ (* 16 m) (* 8 b) s)) (xs (+ (* 8 b) s))))))
                                                      (float (* (scales (+ (* 2 m) b)) (x-scale b))))))))
                       (float 0.0) (range B)))]
    (= [(t/tensor [3] want)]
       (t/interpret quantized {'codes (t/tensor [M B S] codes) 'xs (t/tensor [B S] xs) 'scales (t/tensor [M B] scales) 'x-scale (t/tensor [B] x-scale)} '{M 3 B 2 S 8}))))

;; Diffusion on a plane, its loss, and the gradient for the rate and the start

(defn- laplacian [u border]
  (let [at (fn [i j] (case border
                       :zero [u [i j] 0.0]
                       :periodic [u [(list 'mod i 'M) (list 'mod j 'N)]]))]
    [(at 'i 'j) (at '(+ i -1) 'j) (at '(+ i 1) 'j) (at 'i '(+ j -1)) (at 'i '(+ j 1))]))

(def ^:private lap '(- (+ (+ a b) (+ c d)) (* 4.0 u)))

(defn diffusion [border]
  (program '{u0 [:double M N] rate [:double] seen [:double M N]}
           [['[u before]
             (list 'loop '{:index i-time :extent T :carries [[u u0 u2]] :stack [u]}
                   [['[u2] (list 'map '{:axes [[i M] [j N]]} (conj (laplacian 'u border) '[rate []]) '[u a b c d r] [(list '+ 'u (list '* 'r lap))])]])]
            '[[loss] (reduce {:axes [] :over [[i M] [j N]] :identities [0.0]} [[u [i j]] [seen [i j]]] [s u o] [(+ s (* (- u o) (- u o)))])]
            '[[g0] (map {:axes [[i M] [j N]]} [[u [i j]] [seen [i j]]] [u o] [(* 2.0 (- u o))])]
            '[[zero] (map {:axes []} [] [] [0.0])]
            ;; The same stencil, as it is its own transpose, over the time from the end.
            ['[g d-rate]
             (list 'loop '{:index back :extent T :carries [[g g0 g2] [r zero r2]]}
                   [['[r2] (list 'reduce '{:axes [] :over [[i M] [j N]] :identities [r]}
                                 (into '[[g [i j]]] (for [[u at & outside] (laplacian 'before border)]
                                                      (into [u (into '[(- T 1 back)] at)] outside)))
                                 '[s g u a b c d] [(list '+ 's (list '* 'g lap))])]
                    ['[g2] (list 'map '{:axes [[i M] [j N]]} (conj (laplacian 'g border) '[rate []]) '[u a b c d r] [(list '+ 'u (list '* 'r lap))])]])]]
           '[loss g d-rate u]))

(defn check-diffusion []
  (every? true?
          (for [border [:zero :periodic]]
            (let [p (diffusion border) sizes '{M 4 N 5 T 6} args {'u0 (numbers 1 4 5) 'rate 0.1 'seen (numbers 2 4 5)}
                  run #(t/interpret p % sizes) [_ du d-rate u] (run args)
                  ;; Members with a rate of their own and one start.
                  rates [0.05 0.1 0.2]
                  many (t/interpret (t/add-axis p '[member R] '#{rate}) (assoc args 'rate (t/tensor [3] rates)) (assoc sizes 'R 3))
                  each (apply map vector (map #(run (assoc args 'rate %)) rates))]
              (and (close? 1e-6 du (difference (comp first run) args 'u0)) (close? 1e-6 d-rate (difference (comp first run) args 'rate))
                   (= (map flat many) (map #(mapcat flat %) each))
                   (or (= :zero border) (close? 1e-12 (reduce + (flat u)) (reduce + (flat (args 'u0))))))))))

;; The energy of springs to neighbours, and its gradient

(def springs
  (program '{x [:double M D] nbr [:long M S] degree [:long M]}
           '[;; A row of neighbours is used up to its degree.
             [[r2] (reduce {:axes [[i M] [s (at degree [i])]] :shape [M S] :else 0.0 :over [[d D]] :identities [0.0]}
                           [[x [i d]] [x [(at nbr [i s]) d]]] [a u v] [(+ a (* (- u v) (- u v)))])]
             [[energy] (reduce {:axes [] :over [[i M] [s (at degree [i])]] :identities [0.0]} [[r2 [i s]]] [a r] [(+ a (* (- r 1.0) (- r 1.0)))])]
             [[own] (reduce {:axes [[i M] [d D]] :over [[s (at degree [i])]] :identities [0.0]}
                            [[r2 [i s]] [x [i d]] [x [(at nbr [i s]) d]]] [a r u v] [(+ a (* (* 4.0 (- r 1.0)) (- u v)))])]
             ;; A read through a table gives a write through it.
             [[force] (scatter {:axes [[i M] [s (at degree [i])] [d D]] :into own :by :add :to [(at nbr [i s]) d]}
                               [[r2 [i s]] [x [i d]] [x [(at nbr [i s]) d]]] [r u v] [(* (* 4.0 (- r 1.0)) (- v u))])]]
           '[energy force]))

(defn check-springs []
  (let [args {'x (numbers 1 4 2) 'nbr (t/tensor [4 3] [1 2 -1, 0 -1 -1, -1 -1 -1, 0 1 2]) 'degree (t/tensor [4] [2 1 0 3])}
        run #(t/interpret springs % '{M 4 D 2 S 3})]
    (close? 1e-6 (second (run args)) (difference (comp first run) args 'x))))

;; Particles drawn by their weights

(def resampling
  (program '{x [:double N D] w [:double N] u0 [:double]}
           '[[[total cumulative] (scan {:axes [] :over [[l N]] :identities [0.0]} [[w [l]]] [s u] [(+ s u) (+ s u)])]
             [[u] (map {:axes [[i N]]} [i [u0 []] [total []] n] [i u s n]
                       [(* s (/ (+ (convert {:from :long :to :double} i) u) (convert {:from :long :to :double} n)))])]
             [[from] (search {:axes [[i N]] :in [l N]} [[cumulative [l]] [u [i]]])]
             [[drawn] (map {:axes [[i N] [d D]]} [[x [(min (at from [i]) (- N 1)) d]]] [u] [u])]]
           '[drawn from]))

(defn check-resampling []
  (let [n 7 w (mapv abs (:data (numbers 4 n))) x (numbers 5 n 2) sums (vec (reductions + w)) total (peek sums)
        want (for [i (range n) :let [u (* total (/ (+ (double i) 0.25) n))]] (count (filter #(< % u) sums)))
        [drawn from] (t/interpret (walk/postwalk-replace '{n N} resampling) {'x x 'w (t/tensor [n] w) 'u0 0.25} {'N n 'D 2})]
    (and (= want (:data from)) (= (:data drawn) (mapcat #(subvec (:data x) (* 2 %) (* 2 (inc %))) want)))))

;; Solutions of an ODE with steps of their own

(def pendulum
  ;; Heun's method with Euler's for the error. A step that is refused changes only h.
  (program '{y0 [:double D] damping [:double] end [:double]}
           '[[[t0 h0 go0] (map {:axes []} [] [] [0.0 0.1 1.0])]
             [[y t h go]
              (loop {:index k :extent K :while go :carries [[y y0 y2] [t t0 t2] [h h0 h2] [go go0 go2]]}
                [[[f] (map {:axes [[d D]]} [[y [d]] [y [(- 1 d)]] d [damping []]] [u v d c] [(select (< d 1) v (- (* -1.0 v) (* c u)))])]
                 [[z] (map {:axes [[d D]]} [[y [d]] [f [d]] [h []]] [u f h] [(+ u (* h f))])]
                 [[g] (map {:axes [[d D]]} [[z [d]] [z [(- 1 d)]] d [damping []]] [u v d c] [(select (< d 1) v (- (* -1.0 v) (* c u)))])]
                 [[err] (reduce {:axes [] :over [[d D]] :identities [1e-300]} [[f [d]] [g [d]] [h []]] [m f g h]
                                [(max m (max (* 0.5 (* h (- g f))) (* 0.5 (* h (- f g)))))])]
                 [[y2] (map {:axes [[d D]]} [[y [d]] [f [d]] [g [d]] [h []] [err []]] [u f g h e] [(select (<= e 1e-4) (+ u (* (* 0.5 h) (+ f g))) u)])]
                 [[t2] (map {:axes []} [[t []] [h []] [err []]] [t h e] [(select (<= e 1e-4) (+ t h) t)])]
                 [[h2] (map {:axes []} [[t2 []] [h []] [err []] [end []]] [t h e end]
                            [(max 1e-9 (min (- end t) (* h (max 0.2 (min 5.0 (* 0.9 (sqrt (/ 1e-4 e))))))))])]
                 [[go2] (map {:axes []} [[t2 []] [end []]] [t end] [(select (< t end) 1.0 0.0)])]])]]
           '[y t]))

(defn check-pendulum []
  (let [sizes '{D 2 K 5000} args {'y0 (t/tensor [2] [1.0 0.0]) 'damping 0.1 'end 5.0} cs [0.0 0.1 2.0]
        each (map #(t/interpret pendulum (assoc args 'damping %) sizes) cs)
        [ys ts] (t/interpret (t/add-axis pendulum '[m R] '#{damping}) (assoc args 'damping (t/tensor [3] cs)) (assoc sizes 'R 3))]
    (and (= (:data ys) (mapcat (comp :data first) each)) (= (:data ts) (map second each))
         ;; Without damping the solution is a cosine.
         (< (abs (- (Math/cos 5.0) (first (:data ys)))) 1e-2))))

;; What the programs above do not use

(def rest-of-the-form
  (program '{values [:double Z] column [:long Z] starts [:long M1] x [:double N] w [:double W]}
           '[[[sparse] (reduce {:axes [[i (- M1 1)]] :over [[s (at starts [i]) (at starts [(+ i 1)])]] :identities [0.0]}
                               [[values [s]] [x [(at column [s])]]] [a u v] [(+ a (* u v))])]
             [[window] (reduce {:axes [[i N]] :over [[s W]] :identities [0.0]} [[x [(+ i s -1)] :skip] [w [s]]] [a u v] [(+ a (* u v))])]
             [[stride] (reduce {:axes [[i 2]] :over [[s W]] :identities [0.0]} [[x [(+ (* 2 i) s)]] [w [s]]] [a u v] [(+ a (* u v))])]
             [[total after] (scan {:axes [] :over [[i N]] :order :right :identities [0.0]} [[x [i]]] [a u] [(+ a u) a])]]
           '[sparse window stride total after]))

(defn check-rest []
  (= [(t/tensor [3] [21.0 0.0 39.0]) (t/tensor [5] [11.0 25.0 36.0 35.0 17.0]) (t/tensor [2] [25.0 35.0]) 22.0 (t/tensor [5] [21.0 18.0 12.0 5.0 0.0])]
     (let [args {'values (t/tensor [4] [2.0 3.0 4.0 5.0]) 'column (t/tensor [4] [1 4 2 1]) 'starts (t/tensor [4] [0 2 2 4])
                 'x (t/tensor [5] [1.0 3.0 6.0 7.0 5.0]) 'w (t/tensor [3] [1.0 2.0 3.0])}]
       (t/interpret rest-of-the-form args '{Z 4 M1 4 N 5 W 3}))))

(defn check []
  (into {} (for [[k f] {:layers check-layers :attention check-attention :quantized check-quantized :diffusion check-diffusion
                        :springs check-springs :resampling check-resampling :pendulum check-pendulum :rest check-rest}]
             [k (try (f) (catch Throwable e (str (ex-message e) " " (pr-str (ex-data e)) " " (first (filter #(re-find #"tensor" (str %)) (.getStackTrace e))))))])))
