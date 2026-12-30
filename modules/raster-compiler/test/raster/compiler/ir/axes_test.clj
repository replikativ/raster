(ns raster.compiler.ir.axes-test
  "Equations over several axes: what they compute, against loops written here, what is
  refused, and what the passes make of them."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.native :as native]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.loops-test :as lt]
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
      (is (= :index (reason #(ir/interpret p [x at]))))))
  ;; What a read says is outside is not for the tables in its place, also if nobody reads what it gives.
  (let [p (program '[n] '[x t] '{x [n] t [:long [n]] y [n]}
                   '[[e [y] (map {:axes [[i n]]} [[x [i]] [x [(at t [(at t [0])])] 0.5]] (lambda [a b] (region [] [a])))]] '[y])]
    (doseq [p [p (simplify/simplify p)]]
      (is (= [[1.0 2.0]] (ir/interpret p [[1.0 2.0] [1 7]])))
      (doseq [at [[-1 0] [7 0] [1 ir/most-elements]]]
        (is (= :index (reason #(ir/interpret p [[1.0 2.0] at]))))))))

(deftest what-is-not-there-yet
  ;; No pass takes them for equations over one axis.
  (doseq [[label [p]] cases]
    (is (= :nest (:declined (kernel/module (schedule/schedule p #{}) :cuda-c 4))) (pr-str label))
    (is (every? #{:no-producer :index-map} (map :reason (:decisions (fusion/inspect p)))) (pr-str label))
    (is (= p (fusion/fuse p)))))

;; The compiled programs.

(def ^:private routes
  "Functions that compile a program: for the JVM, and as C where the machine has a compiler."
  {:jvm jvm/compile-program
   ;; Tiles for so small a machine that programs of a few elements have some.
   :native #(let [f (native/compile-program % {:cut {:width 4 :limit 2} :target {:vector-bytes 16 :vector-registers 8 :l1 128 :l2 64}})]
              (cond (not (fn? f)) (when-not (= :compiler (:declined f)) f)
                    ;; In calls of a few points, each of which goes on where the last one stopped.
                    :else (fn [& args] (with-redefs-fn {#'native/step-elements 7} (fn [] (apply f args))))))})

(defn- found [f p args] (let [y (apply f (lt/native p args))] (lt/bits (map #(if (number? %) [%] (vec %)) (if (= 1 (count (last p))) [y] y)))))
(defn- wanted [p args] (lt/bits (map ir/data (ir/interpret p args))))

(deftest compiled
  (doseq [[label [p arguments]] cases [route compile!] routes :let [f (compile! p)] :when f]
    (is (fn? f) (pr-str label route f))
    (doseq [extents extents :let [args (apply arguments extents)]]
      (is (= (wanted p args) (found f p args)) (pr-str label route extents))))
  ;; A long computation is cut along its first axis.
  (with-redefs-fn {#'native/step-elements 7}
    (fn []
      (doseq [[label [p arguments]] cases :let [f ((:native routes) p)] :when f extents extents :let [args (apply arguments extents)]]
        (is (= (wanted p args) (found f p args)) (pr-str label extents))))))

(deftest what-a-call-refuses
  (doseq [[route compile!] routes
          :let [f (compile! product) g (compile! binned) data (fn [f & args] (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))
                a (fn [n] (double-array n))]
          :when f]
    ;; n m k are 2 3 4, and no array has one of them as its length.
    (is (= '[n m k] (ir/given-sizes product)))
    (is (nil? (data f (a 8) (a 12) 0.5 2 3 4)) route)
    (is (= '{:reason :size :size [n k] :lengths [8 9] :inputs [a]} (data f (a 9) (a 12) 0.5 2 3 4)) route)
    (is (= '{:reason :size :size m :given -1} (data f (a 8) (a 12) 0.5 2 -1 4)) route)
    (is (= '{:reason :size :size k :given 2147483648} (data f (a 8) (a 12) 0.5 2 3 2147483648)) route)
    (is (= '{:reason :size :size [n k]} (data f (a 0) (a 0) 0.5 65536 0 65536)) route)
    ;; The table of `binned` gives m. Its elements are places among g.
    (is (= '[n g] (ir/given-sizes binned)))
    (is (nil? (data g (a 6) (long-array [2 0]) 2 3)) route)
    (doseq [at [[3 0] [0 -1] [0 Long/MAX_VALUE]]]
      (is (= '{:reason :index :value at} (data g (a 6) (long-array at) 2 3)) route))))

(def ^:private placed
  "A row of the first input over two axes, and one through a table."
  (fn [r] (ir/place (program '[n m] '[u t] '{u [n m] t [:long [m]] v [n m]}
                             [['e '[v] (list 'map '{:axes [[i n] [j m]]} [r] '(lambda [a] (region [] [(raster.numeric/* 2.0 a)])))]] '[v])
                    'v 'u)))

(deftest written-in-place
  (is (= :lane (:rule (try (placed '[u [i (- j 1)] 0.0]) (catch clojure.lang.ExceptionInfo e (ex-data e))))))
  (doseq [[route compile!] routes :let [f (compile! (placed '[u [i j]]))] :when f :let [u (double-array (range 6)) t (long-array 3)]]
    (is (identical? u (f u t 2)))
    (is (= [0.0 2.0 4.0 6.0 8.0 10.0] (vec u))))
  ;; The check of an index would come after a write.
  (let [p (ir/place (program '[n m] '[u x t] '{u [n m] x [n m] t [:long [m]] v [n m]}
                             '[[e [v] (map {:axes [[i n] [j m]]} [[x [i (at t [j])]]] (lambda [a] (region [] [a])))]] '[v])
                    'v 'u)]
    (doseq [[_ compile!] routes :let [f (compile! p)] :when f] (is (= {:declined :checked-write} f)))))

(deftest overflow-before-a-zero-factor
  ;; Even a dead equation evaluates its indices. Check before it disappears.
  (doseq [outputs ['[y] '[x]]]
    (let [p (program [] '[x] '{x [] y [:long [2 2]]}
                     '[[e [y] (map {:axes [[i 2] [j 2]]} [(* 4294967296 4294967296 0 i)]
                                   (lambda [a] (region [] [a])))]] outputs)
          refusal {:declined :index :expression '(* 4294967296 4294967296 0 i)}]
      (is (thrown? ArithmeticException (ir/interpret p [1.0])))
      (is (= refusal (ir/declined-extent p) (jvm/compile-program p) (native/lower p {})))
      ;; Emission also guards the indices of the remaining, renamed loops.
      (when (= '[y] outputs)
        (is (= :index (:declined (kernel/module (schedule/device p #{} nil 4) :cuda-c 4))))))))

(deftest what-is-easily-lost
  (let [agree (fn [p args]
                (let [outcome (fn [f] (try (f) (catch clojure.lang.ExceptionInfo e (or (:declined (ex-data e)) (:reason (ex-data e))))))
                      want (outcome #(wanted p args))]
                  (doseq [[route compile!] routes :let [f (compile! p)] :when f] (is (= want (outcome #(found f p args))) (pr-str route)))
                  want))]
    ;; An axis with the name of a size, whose loop needs the size.
    (is (= (lt/bits [[2 2]]) (agree (program '[n] '[t] '{t [:long [n]] y [:long [2]]}
                                              '[[e [y] (reduce {:axes [[n 2]] :over [[j n]] :order :left :identities [-1] :dtypes [:long]} [j] (lambda [c x] (region [] [x])))]] '[y])
                                    [[0 0 0]])))
    ;; The check of an equation whose value is known, and one like that of another place.
    (is (= :index (agree (program '[] '[t] '{t [:long [1]] s [] y [2]}
                                  '[[e [s] (map {:axes []} [(at t [0])] (lambda [p] (region [] [7.0])))]
                                    [f [y] (map {:axes [[i 2]]} [[s []]] (lambda [a] (region [] [a])))]] '[y])
                         [[ir/most-elements]])))
    (is (= :index (agree (program '[] '[t] '{t [:long [2]] y [:long [2]] z [:long [2]]}
                                  '[[e [y] (map {:axes [[i 2]]} [(at t [0])] (lambda [p] (region [] [p])))]
                                    [f [z] (map {:axes [[i 2]]} [(at t [i])] (lambda [p] (region [] [p])))]] '[y])
                         [[0 ir/most-elements]])))
    ;; Two numbers outside that differ in their sign.
    (is (= (lt/bits [[0.0] [-0.0]]) (agree (program '[] '[x] '{x [1] y [1] z [1]}
                                                     '[[e [y z] (map {:axes [[i 1]]} [[x [-1] 0.0] [x [-1] -0.0]] (lambda [a b] (region [] [a b])))]] '[y z])
                                           [[1.0]])))))

;; Random programs of a few equations over a [n m], b [m n], x [n], a table t [n], start, the sizes, of which q is
;; the length of no input, and what earlier equations gave.

(defn- pick [^java.util.Random r xs] (nth (vec xs) (.nextInt r (count xs))))
(defn- shuffle-by [r xs] (let [l (java.util.ArrayList. ^java.util.Collection xs)] (java.util.Collections/shuffle l r) (vec l)))
(defn- likely? [^java.util.Random r p] (< (.nextDouble r) p))

(defn- random-index [r tables axes depth]
  (let [atoms (concat axes axes '[n m q 0 1 2]) more #(random-index r tables axes (dec depth))]
    (if (or (zero? depth) (likely? r 0.55))
      (pick r atoms)
      (case (long (.nextInt ^java.util.Random r 4))
        0 (list '+ (more) (more)) 1 (list '- (more) (more)) 2 (list '* (pick r [2 3 -1]) (more))
        3 (let [[t [_ shape]] (pick r tables)] (list 'at t (vec (repeatedly (count shape) more))))))))

(defn- random-equation
  "Equation number `e` over the values `known`, {name [dtype shape]}, as [id results operation], and its results like `known`."
  [^java.util.Random r e known number-dtype]
  (let [names (pick r '[[i j k] [i j k] [n j m]]) extents (into {} (map (fn [i] [i (pick r '[n m n m q 2])])) names)
        kind (pick r '[map map reduce reduce scan scatter-add])
        dtype (if (and (not= 'scatter-add kind) (likely? r 0.25)) :long number-dtype)
        number (fn [x] (if (= :long dtype) (long x) (ir/literal dtype x)))
        tables (filterv (fn [[_ [d shape]]] (and (= :long d) (seq shape))) known)
        [mapped folded] (split-at (.nextInt r 3) (take (+ 1 (.nextInt r 3)) (shuffle-by r names)))
        [mapped folded] (case kind map [(if (likely? r 0.15) [] (concat mapped folded)) []] scatter-add [(concat mapped folded) []] scan [mapped (take 1 folded)] [mapped folded])
        all (concat mapped folded) shape (partial mapv extents)
        read-of (fn []
                  (if (likely? r 0.2)
                    (random-index r tables all 2)
                    (let [[x [d shape]] (pick r (vec known)) place (vec (repeatedly (count shape) #(random-index r tables all 2)))]
                      (if (and (seq shape) (not= :long d) (.nextBoolean r))
                        [x place (ir/literal d (pick r [0.5 0.0 -0.0]))]
                        [x place]))))
        reads (vec (repeatedly (inc (.nextInt r 3)) read-of))
        params (mapv #(symbol (str "p" %)) (range (count reads)))
        carries (if (#{'reduce 'scan} kind) (vec (take (inc (.nextInt r 2)) '[c0 c1])) [])
        carrier (into (zipmap carries (repeat dtype)) (map (fn [p read] [p (if (vector? read) (first (known (first read))) :long)]) params reads))
        of (fn [d] (filterv #(= d (carrier %)) (concat carries params)))
        flag (fn [term d] (if-let [ps (and (likely? r 0.5) (seq (of :long)))] (list 'raster.numeric/< (pick r ps) (pick r (concat ps [1]))) (list 'raster.numeric/< (term d) (term d))))
        term (fn term [d]
               (cond (or (zero? d) (likely? r 0.2)) (if-let [xs (and (likely? r 0.9) (seq (of dtype)))] (pick r xs) (number (pick r [0 7 -1])))
                     (or (= :long dtype) (likely? r 0.25)) (list 'select (flag term (dec d)) (term (dec d)) (term (dec d)))
                     :else (list (pick r '[raster.numeric/+ raster.numeric/* raster.numeric/- raster.numeric/max]) (term (dec d)) (term (dec d)))))
        ends (mapv #(symbol (str "s" e "_" %)) (range (count carries)))
        rows (mapv #(symbol (str "r" e "_" %)) (range (case kind reduce 0 map (inc (.nextInt r 2)) 1)))
        starts (into [(number 0) (number 1.5)] (keep (fn [[x [d shape]]] (when (and (= d dtype) (= [] shape)) x))) known)
        to [(pick r '[m q])]
        attrs (cond-> {:axes (mapv (juxt identity extents) mapped)}
                (seq carries) (assoc :over (mapv (juxt identity extents) folded) :order (pick r [:left :right]) :dtypes (mapv (constantly dtype) carries)
                                     :identities (mapv (fn [_] (pick r starts)) carries))
                (= 'scatter-add kind) (assoc :to [(random-index r tables all 1)]))
        results (into ends rows)]
    [[(symbol (str "e" e)) results (list kind attrs reads (list 'lambda (into carries params) (list 'region [] (vec (repeatedly (count results) #(term 2))))))]
     (into {} (concat (map (fn [x] [x [dtype (shape mapped)]]) ends)
                      (map (fn [x] [x [dtype (if (= 'scatter-add kind) to (shape all))]]) rows)))]))

(defn- random-program
  "A valid program, or nil if no equation was found."
  [seed]
  (let [r (java.util.Random. seed) dtype (pick r [:float :double])
        inputs {'a [dtype '[n m]] 'b [dtype '[m n]] 'x [dtype '[n]] 't '[:long [n]] 'start [dtype []]}
        valid (fn [known equations outputs]
                (try (ir/validate! (program '[n m q] '[a b x t start] known equations outputs))
                     (catch clojure.lang.ExceptionInfo e (when-not (:declined (ex-data e)) (throw e)))))
        [known equations] (reduce (fn [[known equations] e]
                                    (or (first (for [_ (range 30) :let [[eq results] (random-equation r e known dtype) state [(merge known results) (conj equations eq)]]
                                                     :when (apply valid (conj state (second eq)))]
                                                 state))
                                        [known equations]))
                                  [inputs []] (range (inc (.nextInt r 3))))]
    (when (seq equations)
      (let [results (mapcat second equations)
            outputs (vec (distinct (cons (pick r (second (peek equations))) (filter (fn [_] (likely? r 0.3)) results))))]
        (valid known equations outputs)))))

(defn check-random
  "The interpreter, the passes and the compiled programs agree on the programs of these seeds. C gets one in
  `every`, as its compiler takes most of the time."
  [seeds every]
  (let [counts (volatile! {})]
    (doseq [seed seeds :let [p (random-program seed)] :when p
            :let [equations (nth p 2) simple (simplify/simplify p) fused (fusion/fuse simple)
                  compiled (for [[route compile!] routes :when (or (= :jvm route) (zero? (mod seed every))) :let [f (compile! p)] :when f] [route f])]]
      (doseq [[n m q] [[3 2 2] [2 3 4] [0 2 1] [1 1 0]]
              :let [r (java.util.Random. seed) dtype (:dtype ((:values (second p)) 'start)) number (fn [_] (ir/literal dtype (* 0.25 (- (.nextInt r 9) 4))))
                    args [(matrix [n m] (fn [_ _] (number 0))) (matrix [m n] (fn [_ _] (number 0))) (mapv number (range n))
                          (mapv (fn [_] (- (.nextInt r (+ n 2)) (if (likely? r 0.1) 1 0))) (range n)) (number 0) q]
                    outcome (fn [f] (try (f) (catch clojure.lang.ExceptionInfo e (if (= :index (or (:declined (ex-data e)) (:reason (ex-data e)))) :index (throw e)))))
                    want (outcome #(wanted p args))]]
        (doseq [k (if (= :index want) [:refused] (cons (count equations) (map (fn [[_ _ _ [kind]]] kind) equations)))] (vswap! counts update k (fnil inc 0)))
        (doseq [[pass p] {:simplify simple :fuse fused}] (is (= want (outcome #(wanted p args))) (pr-str seed pass n m q)))
        (doseq [[route f] compiled]
          (is (= want (if (fn? f) (outcome #(found f p args)) f)) (pr-str seed route n m q)))))
    @counts))

(deftest random-programs
  (println "programs over several axes:" (check-random (range 150) 5)))

(def ^:private inner
  "The sum of the neighbours of each inner place."
  (let [[tag facts & more] (program '[n m p q] '[u] '{u [n m] v [p q]}
                                    '[[e [v] (map {:axes [[i p] [j q]]} [[u [i (+ j 1)]] [u [(+ i 2) (+ j 1)]] [u [(+ i 1) j]] [u [(+ i 1) (+ j 2)]]]
                                                  (lambda [a b c d] (region [(let-value x :double (raster.numeric/+ a b)) (let-value y :double (raster.numeric/+ c d))]
                                                                            [(raster.numeric/+ x y)])))]] '[v])]
    (list* tag (assoc facts :where '[[= p (- n 2)] [= q (- m 2)]]) more)))

(defn- inner-product [xs ys] (reduce + 0.0 (map (fn [a b] (* (double a) (double b))) (mapcat ir/data xs) (mapcat ir/data ys))))

(defn check-gradients
  "Forward and reverse mode give one inner product for the programs of these seeds, and each route the same gradient. Gives how many had one, and why
  the others have none."
  [seeds every]
  (let [counts (volatile! {}) count! (fn [k] (vswap! counts update k (fnil inc 0)))]
    (doseq [seed seeds
            :let [p (random-program seed) [_ {:keys [values]} _ outs] p
                  outs (filterv #(ir/floating (:dtype (values %))) outs)
                  [tag facts body] p p (when (seq outs) (list tag facts body outs))
                  g (when p (try (reverse/vjp p) (catch clojure.lang.ExceptionInfo e (count! (:declined (ex-data e) (ex-message e))) nil)))]
            :when g
            :let [fused (fusion/fuse (simplify/simplify g)) along (forward/jvp p)
                  compiled (for [[route compile!] routes :when (or (= :jvm route) (zero? (mod seed every))) :let [f (compile! g)] :when f] [route f])]]
      (count! :gradient)
      (doseq [[n m q] [[3 2 2] [2 3 4] [0 2 1] [1 1 0]]
              :let [r (java.util.Random. seed) sizes {'n n 'm m 'q q} dtype (:dtype (values 'start)) number (fn [& _] (ir/literal dtype (* 0.25 (- (.nextInt r 9) 4))))
                    like (fn [x] (let [shape (map #(get sizes % %) (:shape (values x)))] (ir/tensor shape (repeatedly (reduce * shape) number))))
                    args (assoc (mapv like '[a b x t start]) 3 (mapv (fn [_] (long (.nextInt r (max n 1)))) (range n)))
                    outcome (fn [f] (try (f) (catch clojure.lang.ExceptionInfo e (if (= :index (or (:declined (ex-data e)) (:reason (ex-data e)))) :index (throw e)))))
                    direction (map like '[a b x start]) seeds (mapv like outs) given (cond-> (into args seeds) (seq (ir/free-sizes g)) (conj q))
                    want (outcome #(wanted g given))]]
        (if (= :index want)
          (count! :refused)
          (let [ahead (drop (count outs) (ir/interpret along (-> args (into direction) (conj q)))) back (drop (count outs) (ir/interpret g given))
                [a b] [(inner-product seeds ahead) (inner-product direction back)]]
            ;; Where numbers overflow, forward mode has 0 times infinity.
            (is (or (not (Double/isFinite a)) (< (abs (- a b)) (* (if (= :float dtype) 1e-3 1e-9) (+ 1.0 (abs a))))) (pr-str seed n m q a b))))
        (is (= want (outcome #(wanted fused given))) (pr-str seed :fused n m q))
        (doseq [[route f] compiled]
          (is (= want (if (fn? f) (outcome #(found f g given)) f)) (pr-str seed route n m q)))))
    @counts))

(deftest maps-in-their-only-reader
  (let [square '(map {:axes [[i n] [j m]]} [[x [i j]]] (lambda [a] (region [] [(raster.numeric/* a a)])))
        same '(lambda [a] (region [] [a]))
        run (fn [reader & [{:keys [first-one more outputs values where] :or {first-one square outputs '[z]}}]]
              (let [[tag facts & rest] (program '[n m k] '[x t] (merge '{x [n m] t [n] y [n m] z [n m]} values)
                                                (into [['e '[y] first-one] ['f '[z] reader]] more) outputs)
                    p (list* tag (cond-> (assoc-in facts [:values 't :dtype] :long) where (assoc :where where)) rest)
                    {fused :program inlined :inlined} (fusion/inspect p)
                    x (ir/tensor [3 2] [1.0 2.0 3.0 4.0 5.0 6.0])]
                (is (= (wanted p [x [2 0 1] 2]) (wanted fused [x [2 0 1] 2])))
                (doseq [[route compile!] routes :let [f (compile! p)] :when f] (is (= (wanted p [x [2 0 1] 2]) (found f p [x [2 0 1] 2])) (pr-str route)))
                [(mapv (juxt :id :into) inlined) (mapv (fn [[_ _ _ [_ _ reads]]] (mapv #(if (vector? %) (second %) %) reads)) (nth fused 2))]))
        with-reads (fn [& reads] (list 'map '{:axes [[i n] [j m]]} (vec reads) (if (next reads) '(lambda [a b] (region [] [(raster.numeric/- a b)])) same)))
        over (fn [axes over read] (list 'reduce {:axes axes :over over :order :left :identities [0.0] :dtypes [:double]} [read] '(lambda [r a] (region [] [(raster.numeric/+ r a)]))))]
    (testing "at its place, at another one, and with a number outside"
      (is (= '[[[e f]] [[[i j]]]] (run (with-reads '[y [i j]]))))
      (is (= '[[[e f]] [[[(+ i 1) j] (+ i 1) n]]] (run (with-reads '[y [(+ i 1) j] 7.0]))))
      (is (= '[[[e f]] [[[j i]]]] (run '(map {:axes [[i m] [j n]]} [[y [j i]]] (lambda [a] (region [] [a]))) {:values '{z [m n]}}))))
    (testing "two reads at one place are one, but two places compute the elements twice"
      (is (= '[[e f]] (first (run (with-reads '[y [i j]] '[y [i j]])))))
      (is (= [] (first (run (with-reads '[y [i j]] '[y [(- i 1) j] 0.0]))))))
    (testing "in a fold, but not in one that reads an element again for each of its points"
      (is (= '[[[e f]] [[[l j]]]] (run (over '[[j m]] '[[l n]] '[y [l j]]) {:values '{z [m]}})))
      (is (= [] (first (run (over '[[i n] [j m]] '[[l k]] '[y [i j]]))))))
    (testing "what others read stays"
      (is (= [] (first (run (with-reads '[y [i j]]) {:outputs '[y z]}))))
      (is (= [] (first (run (with-reads '[y [i j]]) {:more [['g '[w] (with-reads '[y [i j]])]] :values '{w [n m]} :outputs '[z w]})))))
    (testing "no index of a table is left out"
      (let [first-one '(map {:axes [[i n] [j m]]} [[x [(at t [i]) j]]] (lambda [a] (region [] [a])))]
        (is (= '[[e f]] (first (run (with-reads '[y [i j]]) {:first-one first-one}))))
        (is (= [] (first (run '(map {:axes [[j m]]} [[y [0 j] 0.0]] (lambda [a] (region [] [a]))) {:first-one first-one :values '{z [m]}}))))))))

(defn- steps
  "What the pullback of a program does for x, before its flags are applied: the kind, axes and folded axes of each equation that reads the seed."
  [p x]
  (let [[_ {:keys [inputs]} body] (simplify/simplify (reverse/vjp p {:wrt [x]})) seed (peek inputs)]
    (for [[_ _ _ [kind {:keys [axes over]} reads]] body :when (some #(and (vector? %) (= seed (first %))) reads)] [kind (mapv second axes) (mapv second over)])))

(deftest what-a-pullback-is
  (let [one (fn [sizes inputs values operation & [where]]
              (let [[tag facts & more] (program sizes inputs values [['e '[y] operation]] '[y])] (list* tag (cond-> facts where (assoc :where where)) more)))
        sum '(lambda [r a b] (region [(let-value p :double (raster.numeric/* a b))] [(raster.numeric/+ r p)]))
        same '(lambda [a] (region [] [a]))
        fold (fn [axes over] {:axes axes :over over :order :left :identities [0.0] :dtypes [:double]})
        matrix-product (one '[n m k] '[a b] '{a [n k] b [k m] y [n m]} (list 'reduce (fold '[[i n] [j m]] '[[l k]]) '[[a [i l]] [b [l j]]] sum))
        window (one '[n k s] '[x w] '{x [n] w [s] y [k]} (list 'reduce (fold '[[i k]] '[[t s]]) '[[x [(+ i t)]] [w [t]]] sum) '[[<= (+ k s) (+ n 1)]])
        patches (one '[n k s] '[x] '{x [n] y [k s]} (list 'map '{:axes [[i k] [t s]]} '[[x [(+ i t)]]] same) '[[<= (+ k s) (+ n 1)]])
        first-one (one '[n k] '[x] '{x [n] y [k]} (list 'map '{:axes [[i k]]} '[[x [0]]] same) '[[<= 1 n]])
        diagonal (one '[n k] '[x] '{x [n n] y [n k]} (list 'map '{:axes [[i n] [j k]]} '[[x [i i]]] same))
        back (fn [p args] (peek (ir/interpret (reverse/vjp p {:wrt '[x]}) args)))]
    (testing "a product gives the two products of its factors, a window one, and places that are not told apart by a sum a scatter"
      (is (= '[[reduce [n k] [m]]] (steps matrix-product 'a)))
      (is (= '[[reduce [k m] [n]]] (steps matrix-product 'b)))
      (is (= '[[reduce [n] [s]]] (steps window 'x)))
      (is (= '[[reduce [s] [k]]] (steps window 'w)))
      (is (= '[[map [n m] []]] (steps inner 'u)))
      (is (= 'scatter-add (ffirst (steps patches 'x)))))
    (testing "a place that is the same for all points gets one sum"
      (is (= '[[reduce [] [k]]] (steps first-one 'x)))
      (is (= '[[reduce [n] [k]]] (steps diagonal 'x)))
      (is (= [6.0 0.0 0.0] (back first-one [[1.0 1.0 1.0] [1.0 2.0 3.0]])))
      (is (= {:shape [2 2] :data [3.0 0.0 0.0 7.0]} (back diagonal [(ir/tensor [2 2] (repeat 4 1.0)) (ir/tensor [2 2] [1.0 2.0 3.0 4.0])]))))
    (testing "windows and patches"
      (is (= [10.0 120.0 220.0 200.0] (back window [[1.0 1.0 1.0 1.0] [10.0 100.0] [1.0 2.0 2.0]])))
      (is (= [1.0 5.0 9.0 6.0] (back patches [[1.0 1.0 1.0 1.0] (ir/tensor [3 2] [1.0 2.0 3.0 4.0 5.0 6.0])]))))))

(deftest the-greatest-over-several-axes
  (let [p (program '[n m k] '[x start] '{x [n m k] start [] y [n]}
                   '[[e [y] (reduce {:axes [[i n]] :over [[j m] [l k]] :order :left :identities [start] :dtypes [:double]} [[x [i j l]]]
                                    (lambda [r a] (region [] [(raster.numeric/max r a)])))]] '[y])
        x (ir/tensor [3 2 2] [1.0 5.0 5.0 2.0, -1.0 -2.0 -3.0 -4.0, 9.0 7.0 ##NaN 1.0]) args [x 0.0 [1.0 10.0 100.0]]
        [y dx start] (ir/interpret (reverse/vjp p) args)]
    (testing "the first of equal ones, the start, and NaN"
      (is (= [5.0 0.0] (pop y)))
      (is (Double/isNaN (peek y)))
      (is (= [0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 100.0 0.0] (:data dx)))
      (is (= 10.0 start)))))

(deftest a-recurrence-for-each-row
  ;; r = r x + w, so dr/dr0 is the product of a row, and with no element the start is the result.
  (let [p (program '[n m] '[x w start] '{x [n m] w [m] start [] y [n]}
                   '[[e [y] (reduce {:axes [[i n]] :over [[j m]] :order :left :identities [start] :dtypes [:double]} [[x [i j]] [w [j]]]
                                    (lambda [r a b] (region [(let-value p :double (raster.numeric/* r a))] [(raster.numeric/+ p b)])))]] '[y])
        run (fn [m x w] (ir/interpret (reverse/vjp p) [(ir/tensor [2 m] x) w 3.0 [1.0 10.0]]))]
    ;; The rows are 3, 16, 101 and 3, 7, 21.
    (is (= [[101.0 21.0] {:shape [2 2] :data [15.0 16.0 0.0 70.0]} [5.0 11.0] 10.0] (run 2 [2.0 5.0 -1.0 0.0] [10.0 21.0])))
    (is (= [[3.0 3.0] [] 11.0] (let [[y _ dw d0] (run 0 [] [])] [y dw d0])))))

(deftest absence-over-several-axes
  ;; The corners of u v are read by no point of the stencil, and an infinite factor there is not multiplied by 0.
  (let [[_ facts [stencil]] inner
        p (program '[n m p q] '[x f] '{x [n m] f [n m] u [n m] v [p q]}
                   [['g '[u] '(map {:axes [[i n] [j m]]} [[x [i j]] [f [i j]]] (lambda [a b] (region [(let-value c :double (raster.numeric/* a b))] [c])))] (vec (rest stencil))] '[v])
        p (list* (first p) (assoc (second p) :where (:where facts)) (drop 2 p))
        factors (assoc (vec (repeat 9 2.0)) 0 ##Inf 8 ##Inf)]
    (is (= [0.0 2.0 0.0 2.0 0.0 2.0 0.0 2.0 0.0]
           (:data (peek (ir/interpret (reverse/vjp p {:wrt '[x]}) [(ir/tensor [3 3] (repeat 9 1.0)) (ir/tensor [3 3] factors) (ir/tensor [1 1] [1.0])])))))))

(deftest pullbacks-that-are-easy-to-get-wrong
  (let [one (fn [sizes inputs values operation & [out]] (program sizes inputs values [['e (or out '[y]) operation]] [(peek (or out '[y]))]))
        back (fn [p wrt args] (drop 1 (ir/interpret (reverse/vjp p {:wrt wrt}) args)))
        positions (fn [x shape [tag facts & more]]
                    (list* tag (assoc-in facts [:values x] {:kind :tensor :dtype :long :shape shape :effects #{} :representation {:kind :plain}}) more))
        with-table (partial positions 't '[n])]
    (testing "what a scatter gives is no row of its points"
      (is (= [[1.0 1.0]] (back (one '[n] '[x] '{x [n] y [1]} '(scatter-add {:axes [[i n]] :to [0]} [[x [i]]] (lambda [a] (region [] [(raster.math/exp a)])))) '[x] [[0.0 0.0] [1.0]]))))
    (testing "0.0 and -0.0 are two numbers"
      (let [[[g]] (back (one '[n] '[x] '{x [n] y [n]} '(map {:axes [[i n]]} [[x [i]]] (lambda [a] (region [] [(raster.numeric/+ (raster.numeric// a 0.0) (raster.numeric// a -0.0))])))) '[x] [[1.0] [1.0]])]
        (is (Double/isNaN g))))
    (testing "a table is read at the points of the equation alone"
      (is (= [[4.0 0.0]] (back (positions 't [2] (one '[k] '[x w t] '{x [2] w [k] t [2] y [1]} '(map {:axes [[i 1]]} [[x [i]] [w [(at t [i])]]] (lambda [a b] (region [] [(raster.numeric/* a b)])))))
                               '[x] [[2.0 3.0] [4.0] [0 1] [1.0]]))))
    (testing "a scatter may not leave places out yet"
      (is (= :index-map (reason #(reverse/vjp (with-table (one '[n] '[x t] '{x [n] t [n] y [n]} '(map {:axes [[i n]]} [[x [(at t [i])] 0.0]] (lambda [a] (region [] [a]))))))))))
    (testing "the reads add up in their order, also when the first and the last one are one equation"
      (is (= [[1.0]] (back (one '[n] '[x] '{x [n] y [n n]} '(map {:axes [[i n] [j n]]} [[x [i]] [x [j]] [x [i]]]
                                                             (lambda [a b c] (region [] [(raster.numeric/+ (raster.numeric/+ (raster.numeric/* 1.0E20 a) (raster.numeric/* -1.0E20 b)) c)]))))
                           '[x] [[1.0] (ir/tensor [1 1] [1.0])]))))
    (testing "the points add up ascending, for a fold of either order, and by a table as by a place"
      (doseq [order [:left :right] place '[0 (at t [i])]]
        (is (= [1.0] (first (back (with-table (one '[n m] '[x w t] '{x [m] w [n] t [n] y []}
                                                   (list 'reduce {:axes [] :over '[[i n]] :order order :identities [0.0] :dtypes [:double]} [(cond-> ['x [place]] (= 0 place) (conj 0.0)) '[w [i]]]
                                                         '(lambda [r a b] (region [] [(raster.numeric/+ r (raster.numeric/* a b))])))))
                                  '[x] [[1.0] [1.0E20 -1.0E20 1.0] [0 0 0] 1.0]))) (pr-str order place))))
    (testing "a fold whose only carry is a position"
      (is (= [{:shape [1 2] :data [1.0 0.0]}]
             (map #(if (map? %) % {:shape [1 2] :data %})
                  (back (positions 'last '[m] (one '[n m] '[x] '{x [n] last [m] y [m n]} '(scan {:axes [[j m]] :over [[i n]] :order :left :identities [1] :dtypes [:long]} [[x [i]] i]
                                                                 (lambda [r a b] (region [] [b (raster.numeric/* a (convert {:from :long :to :double} r))]))) '[last y]))
                        '[x] [[3.0 4.0] (ir/tensor [1 2] [1.0 1.0])])))))
    (testing "a size that only an index names"
      (let [p (one '[k n] '[x] '{x [k] y [1]} '(map {:axes [[i 1]]} [[x [n] 0.0]] (lambda [a] (region [] [a]))))
            {:keys [backward]} (reverse/linearize p)]
        (is (= '[n] (filterv '#{n} (ir/free-sizes backward))))
        (is (= [0.0 4.0] (first (back p '[x] [[2.0 3.0] [4.0] 1]))))))))

(deftest what-has-no-pullback-yet
  (is (= :recurrence (reason #(reverse/vjp (program '[n m] '[x] '{x [n m] y []}
                                                    '[[e [y] (reduce {:axes [] :over [[i n] [j m]] :order :left :identities [1.0] :dtypes [:double]} [[x [i j]]]
                                                                     (lambda [r a] (region [] [(raster.numeric/* r a)])))]] '[y])))))
  (is (= :index-map (reason #(reverse/vjp (program '[n] '[x] '{x [n] y [n]}
                                                   '[[e [y] (map {:axes [[i n]]} [[x [(* 2 i)] 0.0]] (lambda [a] (region [] [a])))]] '[y]))))))

(deftest random-gradients
  (println "gradients over several axes:" (check-gradients (range 150) 10)))

(deftest relations-of-sizes
  (let [u [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0] want [{:shape [1 2] :data [24.0 28.0]}]
        cut (fn [where] (let [[tag facts & more] inner] (list* tag (if where (assoc facts :where where) (dissoc facts :where)) more)))]
    (is (= :range (reason #(ir/validate! (cut nil)))))
    (is (= :range (reason #(ir/validate! (cut '[[= p (- n 2)]])))))
    (is (some? (ir/validate! (cut '[[<= (+ p 2) n] [<= q (- m 2)]]))))
    (doseq [where '[[] [[< p n]] [[<= p k]] [[<= 1 0]] [[<= p (* n m)]] [[<= p (* 4611686018427387904 n)]] [<= p n]]]
      (is (#{:where :size} (reason #(ir/validate! (cut where)))) (pr-str where)))
    (is (= want (ir/interpret inner [(ir/tensor [3 4] u) 1 2])))
    (is (= :size (reason #(ir/interpret inner [(ir/tensor [3 4] u) 0 2]))))
    (doseq [[route f] {:jvm (jvm/compile-program inner) :c (native/compile-program inner {})}
            :let [run (fn [n m p q] (try (vec (f (double-array u) n m p q)) (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))]]
      (is (= [24.0 28.0] (run 3 4 1 2)) (str route))
      (is (= :size (run 3 4 2 2) (run 3 4 1 1)) (str route)))
    (is (= '[[= p (- n 2)] [= q (- m 2)]] (:where (second (forward/jvp inner))) (:where (second (fusion/fuse (simplify/simplify inner))))))))

(deftest the-gradient-of-a-part-of-an-array
  (let [part (fn [op] (let [[tag facts & more] (program '[n k] '[x w] '{x [k] w [n] s []}
                                                        [['e '[s] (list 'reduce '{:axes [] :over [[i n]] :order :left :identities [-9.0] :dtypes [:double]} '[[x [i]] [w [i]]]
                                                                        (list 'lambda '[r a b] (if op (list 'region '[(let-value p :double (raster.numeric/* a b))] ['(raster.numeric/+ r p)])
                                                                                                   '(region [] [(raster.numeric/max r a)]))))]] '[s])]
                        (list* tag (assoc facts :where '[[<= n k]]) more)))
        x [2.0 5.0 3.0 7.0] w [1.0 -1.0 4.0]]
    (doseq [[p dx] [[(part true) [1.0 -1.0 4.0 0.0]] [(part false) [0.0 1.0 0.0 0.0]]] :let [g (reverse/vjp p) args [x w 1.0]]]
      (is (= dx (second (ir/interpret g args)) (second (ir/interpret (fusion/fuse (simplify/simplify g)) args))))
      (is (= dx (vec (second ((jvm/compile-program g) (double-array x) (double-array w) 1.0)))))
      (let [{:keys [backward]} (reverse/linearize p)] (is (= '[[<= n k]] (:where (second backward))))))))

(deftest what-is-not-read-has-no-cotangent
  (testing "an absent cotangent is not a zero that meets an infinite factor"
    (let [[tag facts & more] (program '[n k] '[x w] '{x [k] w [k] y [k] s []}
                                      '[[e [y] (map {:axes [[i k]]} [[x [i]] [w [i]]] (lambda [a b] (region [(let-value p :double (raster.numeric/* a b))] [p])))]
                                        [f [s] (reduce {:axes [] :over [[i n]] :order :left :identities [0.0] :dtypes [:double]} [[y [i]]]
                                                       (lambda [r a] (region [(let-value p :double (raster.numeric/+ r a))] [p])))]] '[s])
          g (reverse/vjp (list* tag (assoc facts :where '[[<= n k]]) more) {:wrt '[x]}) x [1.0 1.0] w [2.0 ##Inf]]
      (is (= [2.0 0.0] (second (ir/interpret g [x w 1.0 1])) (vec (second ((jvm/compile-program g) (double-array x) (double-array w) 1.0 1)))))))
  (testing "added at places of a table"
    (let [[tag facts & more] (program '[n k m] '[x t] '{x [k] t [:long [n]] y [m]}
                                      '[[e [y] (scatter-add {:axes [[i n]] :to [(at t [i])]} [[x [i]]] (lambda [a] (region [] [a])))]] '[y])
          g (reverse/vjp (list* tag (assoc facts :where '[[<= n k]]) more) {:wrt '[x]})]
      (is (= [7.0 0.0] (second (ir/interpret g [[1.0 2.0] [1] [5.0 7.0]])))))))

(deftest a-split-derivative-has-the-relations
  (let [[tag facts & more] (program '[n] '[x] '{x [] y []} '[[e [y] (map {:axes []} [[x []]] (lambda [a] (region [(let-value b :double (raster.numeric/* a a))] [b])))]] '[y])
        p (list* tag (assoc facts :where '[[<= 1 n]]) more) {:keys [forward]} (reverse/linearize p)]
    (doseq [p [p forward]]
      (is (= 4.0 (first (ir/interpret p [2.0 1]))))
      (is (= :size (reason #(ir/interpret p [2.0 0])))))))

(deftest positions-as-numbers
  ;; Each element times a number made of its place, and the sum with that of its row.
  (let [p (program '[n m] '[u] '{u [n m] v [n m] s [n]}
                   '[[e [v] (map {:axes [[i n] [j m]]} [[u [i j]] i (+ j 1)]
                                 (lambda [a b c] (region [(let-value d :double (convert {:from :long :to :double} b)) (let-value e :double (convert {:from :long :to :double} c))
                                                         (let-value x :double (raster.numeric/* d e)) (let-value y :double (raster.numeric/* a x))] [y])))]
                     [f [s] (reduce {:axes [[i n]] :over [[j m]] :order :left :identities [0.0] :dtypes [:double]} [[v [i j]] i]
                                    (lambda [r a b] (region [(let-value x :double (convert {:from :long :to :double} b)) (let-value y :double (raster.numeric/+ a x)) (let-value z :double (raster.numeric/+ r y))] [z])))]] '[s])
        u [1.0 2.0 3.0 4.0 5.0 6.0] want [0.0 (+ 4.0 10.0 18.0 3.0)]]
    (doseq [p [p (fusion/fuse (simplify/simplify p))]]
      (is (= [want] (ir/interpret p [(ir/tensor [2 3] u)])))
      (is (= want (vec ((jvm/compile-program p) (double-array u) 2 3)) (vec ((native/compile-program p {}) (double-array u) 2 3)))))
    (is (= [0.0 32.0] (second (ir/interpret (forward/jvp p) [(ir/tensor [2 3] u) (ir/tensor [2 3] [1.0 1.0 1.0 4.0 5.0 6.0])]))))
    (let [g (reverse/vjp (program '[n] '[u] '{u [n] s []}
                                  '[[e [s] (reduce {:axes [] :over [[j n]] :order :left :identities [0.0] :dtypes [:double]} [[u [j]] j]
                                                   (lambda [r a b] (region [(let-value x :double (convert {:from :long :to :double} b)) (let-value y :double (raster.numeric/* a x)) (let-value z :double (raster.numeric/+ r y))] [z])))]] '[s]))]
      (is (= [8.0 [0.0 2.0 4.0]] (ir/interpret g [[1.0 2.0 3.0] 2.0]) (update ((jvm/compile-program g) (double-array [1 2 3]) 2.0) 1 vec))))))
