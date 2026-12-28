(ns raster.compiler.ir.axes-test
  "Equations over several axes: what they compute, against loops written here, what is
  refused, and what the passes make of them."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]))

(defn- value [dtype shape] {:kind :tensor :dtype dtype :shape shape :effects #{} :representation {:kind :plain}})

(defn program
  "A program with the sizes `sizes`, `values` as {name shape or [dtype shape]}, and equations [id results operation]."
  [sizes inputs values equations outputs]
  (list 'soac-program
        {:inputs inputs :sizes sizes :effects #{}
         :values (update-vals values (fn [[d s :as shape]] (if (keyword? d) (value d s) (value :double shape))))
         :equations (zipmap (map first equations) (repeat {:effects #{} :aliases {}}))}
        (mapv (fn [[id results operation]] (list '= id results operation)) equations)
        outputs))

(def product
  "c = a b, and the sum of each row of c from the last element."
  (program '[n m k] '[a b start] '{a [n k] b [k m] start [] c [n m] s [n]}
           '[[e [c] (reduce {:axes [[i n] [j m]] :over [[l k]] :order :left :identities [0.0] :dtypes [:double]}
                            [[a [i l]] [b [l j]]]
                            (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))]
             [f [s] (reduce {:axes [[i n]] :over [[j m]] :order :right :identities [start] :dtypes [:double]}
                            [[c [i j]]] (lambda [r x] (region [] [(raster.numeric/- x r)])))]]
           '[c s]))

(def smooth
  "Neighbours of a row, zero outside of it, and the sum so far of each."
  (program '[n m] '[u] '{u [n m] v [n m] t [n] w [n m]}
           '[[e [v] (map {:axes [[i n] [j m]]} [[u [i (- j 1)] 0.0] [u [i j]] [u [i (+ j 1)] 0.0]]
                         (lambda [a b c] (region [(let-value d :double (raster.numeric/+ a c))] [(raster.numeric/- d b)])))]
             [f [t w] (scan {:axes [[i n]] :over [[j m]] :order :left :identities [1.0] :dtypes [:double]}
                            [[v [i j]]] (lambda [r x] (region [(let-value q :double (raster.numeric/+ r x))] [q q])))]]
           '[v t w]))

(def binned
  "What is at the places of a table, transposed, and its sum per place."
  (program '[n m g] '[x at] '{x [g n] at [:long [m]] y [n m] z [g]}
           '[[e [y] (map {:axes [[i n] [j m]]} [[x [(at at [j]) i]]] (lambda [u] (region [] [u])))]
             [f [z] (scatter-add {:axes [[i n] [j m]] :to [(at at [j])]} [[y [i j]] j]
                                 (lambda [u j] (region [] [(select (raster.numeric/== j 0) u (raster.numeric/* 2.0 u))])))]]
           '[y z]))

(defn- matrix [shape f] (ir/tensor shape (for [i (range (first shape)) j (range (second shape))] (f i j))))
(defn- wave [seed] (fn [i j] (- (* 0.25 (mod (+ (* 7 i) (* 3 j) seed) 11)) 1.0)))

(def cases
  "Each program with functions that give its arguments and the values wanted, of three extents."
  {:product [product
             (fn [n m k] [(matrix [n k] (wave 1)) (matrix [k m] (wave 5)) 0.5])
             (fn [n m k] (let [a (wave 1) b (wave 5) c (fn [i j] (reduce + 0.0 (for [l (range k)] (* (a i l) (b l j)))))]
                           [(matrix [n m] c) (mapv (fn [i] (reduce (fn [r j] (- (c i j) r)) 0.5 (reverse (range m)))) (range n))]))]
   :smooth [smooth
            (fn [n m _] [(matrix [n m] (wave 2))])
            (fn [n m _] (let [u (fn [i j] (if (< -1 j m) ((wave 2) i j) 0.0)) v (fn [i j] (- (+ (u i (dec j)) (u i (inc j))) (u i j)))
                              w (fn [i j] (reduce + 1.0 (map (partial v i) (range (inc j)))))]
                          [(matrix [n m] v) (mapv #(w % (dec m)) (range n)) (matrix [n m] w)]))]
   :binned [binned
            (fn [n m g] [(matrix [g n] (wave 3)) (mapv #(mod (* 2 %) (max g 1)) (range m))])
            (fn [n m g] (let [at #(mod (* 2 %) (max g 1)) y (fn [i j] ((wave 3) (at j) i))]
                          [(matrix [n m] y)
                           (mapv (fn [k] (reduce + 0.0 (for [i (range n) j (range m) :when (= k (at j))] (* (if (zero? j) 1.0 2.0) (y i j))))) (range g))]))]})

(def extents [[2 3 4] [1 1 1] [3 1 2] [0 2 3] [2 0 3] [4 5 2]])

(deftest what-they-compute
  (doseq [[label [p arguments wanted]] cases extents extents
          :let [args (apply arguments extents) want (apply wanted extents)]]
    (is (= want (ir/interpret p args)) (pr-str label extents))
    (is (= want (ir/interpret (simplify/simplify p) args)) (pr-str label extents))
    (is (= want (ir/interpret (ir/bind-sizes p (ir/infer-sizes p args)) args)) (pr-str label extents)))
  ;; No row at all is the initial value.
  (is (= [{:shape [2 3] :data (vec (repeat 6 0.0))} [-0.5 -0.5]]
         (ir/interpret product [(ir/tensor [2 0] []) (ir/tensor [0 3] []) 0.5]))))

(defn- scaled [a x b y] (if (number? x) (+ (* a x) (* b y)) (if (map? x) (update x :data (partial mapv #(+ (* a %1) (* b %2)) ) (:data y)) (mapv #(+ (* a %1) (* b %2)) x y))))

(deftest along-a-direction
  ;; Each output is linear in each input, so a difference is a derivative.
  (doseq [[label [p arguments]] cases
          :let [args (arguments 2 3 4) [x & more] args
                dx (if (map? x) (update x :data (partial mapv #(+ 0.5 (* % %)))) x)
                real (count (ir/differentiable-inputs (second p)))
                zeros (map #(scaled 0.0 % 0.0 %) (rest (take real args)))
                k (count (last p))
                along (drop k (ir/interpret (forward/jvp p) (concat args [dx] zeros)))
                difference (map #(scaled 1.0 %1 -1.0 %2) (ir/interpret p (cons (scaled 1.0 x 1.0 dx) more)) (ir/interpret p args))]
          [a b] (map vector (mapcat ir/data along) (mapcat ir/data difference))]
    (is (< (abs (- a b)) 1e-9) (pr-str label))))

(defn- reason [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest names-of-axes-and-sizes
  ;; An axis hides a size of its name, and a size that comes there has another axis beside it.
  (let [p (program '[n m] '[u] '{u [n m] v [n m]}
                   '[[e [v] (map {:axes [[m n] [n m]]} [[u [m n]] n] (lambda [a k] (region [] [(select (raster.numeric/== k 0) 0.0 a)])))]] '[v])
        u (matrix [2 3] (wave 0)) want [(update u :data (fn [xs] (map-indexed #(if (zero? (mod %1 3)) 0.0 %2) xs)))]
        late (program '[n] '[x] '{x [n] y [n]} '[[e [y] (map {:axes [[i n]]} [[x [(- (- n 1) i)]]] (lambda [a] (region [] [a])))]] '[y])]
    (is (= want (ir/interpret p [u])))
    (is (= want (ir/interpret (ir/bind-sizes p '{n 2 m 3}) [u])))
    (is (= [[3.0 2.0 1.0]] (ir/interpret late [[1.0 2.0 3.0]])))
    (let [[tag facts [eq]] late
          renamed (list tag (-> facts (assoc :sizes '[i]) (update :values update-vals #(assoc % :shape '[i]))) [(ir/map-names identity '{n i} eq)] '[y])]
      (is (= [[3.0 2.0 1.0]] (ir/interpret renamed [[1.0 2.0 3.0]]))))))

(deftest what-is-refused
  (let [read-of (fn [r] #(ir/validate! (program '[n m] '[x t c] '{x [n m] t [:long [n]] c [] y [n]}
                                                [['e '[y] (list 'map '{:axes [[i n]]} [r] '(lambda [u] (region [] [u])))]] '[y])))]
    (is (nil? (reason (read-of '[x [i 0] 1.0]))))
    (doseq [[expected r] '[[:range [x [i 0]]] [:range [x [i i]]] [:range [x [(+ i 1) i]]] [:operand [x [i]]] [:operand [z [i]]]
                           [:index [x [i k] 0.0]] [:index [x [i (* i n)] 0.0]] [:index [x [(at c [i]) i] 0.0]] [:range [x [i (at t [(+ i 1)])]]]
                           [:grammar [x [i (mod i 2)] 0.0]] [:carrier [x [i 0] 1]] [:carrier i]]]
      (is (= expected (reason (read-of r))) (pr-str r))))
  (let [fold (fn [kind attrs results shapes]
               #(ir/validate! (program '[n m] '[x] (merge '{x [n m]} (zipmap results shapes))
                                       [['e results (list kind (merge '{:axes [[i n]] :over [[j m]] :order :left :identities [0.0] :dtypes [:double]} attrs) '[[x [i j]]]
                                                          (list 'lambda '[a u] (list 'region [] (mapv (constantly '(raster.numeric/+ a u)) results))))]] results)))]
    (is (nil? (reason (fold 'reduce {} '[s] '[[n]]))))
    (is (nil? (reason (fold 'scan {} '[s r] '[[n] [n m]]))))
    (doseq [[expected f] [[:shape (fold 'reduce {} '[s] '[[]])] [:shape (fold 'scan {} '[s r] '[[n] [m]])]
                          [:fold (fold 'scan {} '[s] '[[n]])] [:fold (fold 'scan '{:axes [] :over [[i n] [j m]]} '[s r] '[[] [n m]])]
                          [:domain (fold 'reduce '{:over [[i m]]} '[s] '[[n]])] [:size (fold 'reduce '{:over [[j q]]} '[s] '[[n]])]]]
      (is (= expected (reason f))))))

(deftest a-table-that-leaves-the-range
  (let [x (matrix [2 3] (wave 0))]
    (doseq [at [[0 2] [-1 0]] p [binned (simplify/simplify binned)]]
      (is (= :index (reason #(ir/interpret p [x at])))))))

(deftest what-is-not-there-yet
  ;; No pass takes them for equations over one axis.
  (doseq [[label [p]] cases]
    (is (= :index-map (reason #(reverse/vjp p))) (pr-str label))
    (is (= {:declined :rank} (jvm/compile-program p) (schedule/schedule p #{})) (pr-str label))
    (is (every? #{:no-producer :index-map} (map :reason (:decisions (fusion/inspect p)))) (pr-str label))
    (is (= p (fusion/fuse p)))))
