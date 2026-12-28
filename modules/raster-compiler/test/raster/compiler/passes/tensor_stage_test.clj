(ns raster.compiler.passes.tensor-stage-test
  "Loops over named axes, staged and compiled for the JVM, against the same methods without a compiler."
  (:refer-clojure :exclude [aget])
  (:require [clojure.test :refer [deftest is testing]]
            [raster.arrays :as arrays :refer [aget]]
            [raster.core :refer [broadcast deftm]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.tensor :as t :refer [dim elements fold shape sum tabulate tensor]]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.stage :as stage])
  (:import [raster.compiler.core.tensor_class Tensor]))

(def ^:private makers {:double double-array :float float-array})

(defn- numbers
  "A tensor, or an array for one axis, of numbers whose sums are rounded."
  [dtype & dims]
  (t/tensor-of ((makers dtype) (map #(/ (- (mod (* 37 (+ % (count dims))) 101) 50) 7.0) (range (reduce * dims)))) dims))

(defn- seen [x] (if (instance? Tensor x) [(class x) (shape x) (lt/bits [(elements x)])] [(class x) (lt/bits [x])]))

(defn- outcome [f args]
  (try (seen (apply f args)) (catch IndexOutOfBoundsException _ :index) (catch ArithmeticException _ :arithmetic)
       (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(defn- agrees
  "The compiled method gives the bits of the method for each of the arguments. Returns the equations."
  [v dtype & calls]
  (let [{f :fn :keys [declined program] :as compiled} (jvm/compile-staged v :dtype dtype)]
    (is (nil? declined) (pr-str v (dissoc compiled :fn)))
    (when f
      (doseq [args calls] (is (= (outcome @v args) (outcome f args)) (str v " " dtype " " (mapv #(if (number? %) % (shape %)) args)))))
    (nth program 2)))

(defn- declined [v] (select-keys (stage/stage v {:dtype :double}) [:declined :op]))

;; ================================================================
;; The three programs of the design
;; ================================================================

(deftm product (All [T] [a :- (Tensor T 2) b :- (Tensor T 2)] :- (Tensor T 2)
                    (tabulate [i (dim a 0) j (dim b 1)] (sum [l (dim a 1)] (n/* (aget a i l) (aget b l j))))))

(deftm contracted (All [T] [c :- (Array T) a :- (Array T) b :- (Array T) m :- Long k :- Long n :- Long] :- (Array T)
                       (par/contract c [[i m] [j n]] [[l k]]
                                     (n/* (aget a (+ (* i k) l)) (aget b (+ (* l n) j)))
                                     :combine raster.numeric/+)))

(deftest a-product-is-one-equation-and-equals-the-contraction
  (doseq [dtype [:float :double]]
    (let [[[_ _ _ [kind {:keys [axes over order]} reads]] & more]
          (agrees #'product dtype [(numbers dtype 5 7) (numbers dtype 7 4)] [(numbers dtype 1 1) (numbers dtype 1 1)]
                  [(numbers dtype 0 3) (numbers dtype 3 2)] [(numbers dtype 2 0) (numbers dtype 0 2)])]
      (is (= '[reduce 2 1 :left [[i0 i2] [i2 i1]] nil] [kind (count axes) (count over) order (mapv second reads) more])))
    (let [a (numbers dtype 5 7) b (numbers dtype 7 4)]
      (is (= (lt/bits [(contracted ((makers dtype) 20) (elements a) (elements b) 5 7 4)])
             (lt/bits [(elements ((:fn (jvm/compile-staged #'product :dtype dtype)) a b))]))))))

(deftm layer (All [T] [a :- (Tensor T 2) b :- (Tensor T 2) c :- (Array T)] :- (Tensor T 2)
                  (tabulate [i (dim a 0) j (dim b 1)]
                            (let [x (n/+ (sum [l (dim a 1)] (n/* (aget a i l) (aget b l j))) (aget c j))]
                              (n/max 0.0 (n/* x x x))))))

(deftest what-is-done-with-the-result-of-a-fold-is-an-equation-after-it
  (doseq [dtype [:float :double]]
    (is (= '[reduce map] (mapv (comp first #(nth % 3)) (agrees #'layer dtype [(numbers dtype 5 7) (numbers dtype 7 4) (numbers dtype 4)]))))))

(deftm blocks (All [T] [xs :- (Array T) scales :- (Array T) ys :- (Array T) m :- Long] :- T
                   (let [codes (tensor xs [m 4]) zs (tensor ys [m 4])]
                     (sum [b m] (n/* (aget scales b) (sum [s 4] (n/* (aget codes b s) (aget zs b s))))))))

(deftest a-fold-in-a-fold-gives-stages
  (doseq [dtype [:float :double]]
    (is (= '[[1 1] [0 1]]
           (mapv (fn [[_ _ _ [_ {:keys [axes over]}]]] [(count axes) (count over)])
                 (agrees #'blocks dtype [(numbers dtype 12) (numbers dtype 3) (numbers dtype 12) 3] [(numbers dtype 0) (numbers dtype 0) (numbers dtype 0) 0]
                         ;; These are errors, those of the method.
                         [(numbers dtype 12) (numbers dtype 3) (numbers dtype 12) 2] [(numbers dtype 12) (numbers dtype 2) (numbers dtype 12) 3]
                         [(numbers dtype 12) (numbers dtype 3) (numbers dtype 12) -3]))))))

;; ================================================================
;; What the source form allows
;; ================================================================

(deftm centered (All [T] [a :- (Tensor T 2)] :- (Tensor T 2)
                     (tabulate [i (dim a 0) j (dim a 1)]
                               (let [x (aget a i j) d (n/- x (sum [k (dim a 1)] (aget a i k))) e (n/* d d)]
                                 (n/* d (sum [k (dim a 1)] (n/* e (aget a i k))))))))
(deftm turned (All [T] [a :- (Tensor T 3)] :- (Tensor T 3) (let [[n m k] (shape a)] (tabulate [p k i n j m] (aget a i j p)))))
(deftm diagonal (All [T] [a :- (Tensor T 2)] :- T (let [n (dim a 0) b a] (sum [i n] (aget b i i)))))
(deftm chosen (All [T] [a :- (Tensor T 2) xs :- (Array T)] :- (Tensor T 2)
                   (tabulate [i (dim a 0) j (dim a 1)] (if (n/< (aget xs i) 0.0) (sum [k (dim a 1)] (aget a i k)) (aget a i j)))))
(deftm picked (All [T] [a :- (Tensor T 2) which :- (Array long) scale :- T] :- (Tensor T 2)
                   (tabulate [i (arrays/alength which) j (dim a 1)] (n/* scale (aget a (aget which i) j)))))
(deftm steps (All [T] [xs :- (Array T) m :- Long] :- (Tensor T 2)
                  (tabulate [i (- (arrays/alength xs) 1) j (* 2 m)] (n/* (aget xs i) (aget xs i)))))
(deftm chained (All [T] [a :- (Tensor T 2) b :- (Tensor T 2) xs :- (Array T)] :- (Array T)
                    (let [c (product a b) rows (tabulate [i (dim c 0)] (sum [j (dim c 1)] (aget c i j)))]
                      (broadcast [rows xs] (n/- rows xs)))))
(deftm power (All [T] [a :- (Tensor T 2) one :- T] :- (Array T)
                  (tabulate [i (dim a 0)] (fold [p one] [j (dim a 1)] (n/+ (n/* p (aget a i j)) one)))))
(deftm part (All [T] [a :- (Tensor T 2) n :- Long] :- (Tensor T 2) (tabulate [i n j (dim a 1)] (aget a i j))))

(deftm places [n :- Long m :- Long] :- (Tensor long 2) (tabulate [i n j m] (+ (* 2 i) j)))
(deftm copied [xs :- (Array long)] :- (Array long) (tabulate [i (arrays/alength xs)] (aget xs i)))
(deftm constant-sizes (All [T] [xs :- (Array T) a :- (Tensor T 2) one :- T] :- (Array T)
                  (let [ones (tabulate [i 3] (sum [j 3] one)) rows (tabulate [i (dim a 0)] (sum [j (dim a 1)] (aget a i j)))]
                    (broadcast [xs ones rows] (n/* xs (n/+ ones rows))))))

(deftm shorter [x :- Double] :- (Array double) (let [a (tabulate [i 3] x)] (tabulate [j 2] (aget a j))))
(deftm renamed (All [T] [a :- (Tensor T 2) n :- Long] :- (Array T)
                    (let [rows (tabulate [i (dim a 0)] (sum [j (dim a 1)] (aget a i j)))] (tabulate [k n] (aget rows k)))))
(deftm beside-its-view (All [T] [xs :- (Array T)] :- (Array T)
                            (let [a (tensor xs [2 3]) b (tensor xs [3 2])]
                              (tabulate [i (arrays/alength xs)] (n/+ (aget xs i) (sum [k 2 l 3] (n/* (aget a k l) (aget b l k))))))))
(deftm view-of-a-view (All [T] [a :- (Tensor T 2) n :- Long] :- (Tensor T 2)
                           (let [xs (elements a) b (tensor xs [n 2])] (tabulate [i (dim b 1) j n] (n/+ (aget b j i) (sum [k (arrays/alength xs)] (aget xs k)))))))

(deftm next-to (All [T] [a :- (Tensor T 2) at :- (Array long)] :- (Array T)
                    (tabulate [i (arrays/alength at)] (let [k (+ (aget at i) 1)] (sum [j (dim a 1)] (n/* (aget a k j) (aget a k 0)))))))

(deftest a-value-has-the-dimensions-of-its-own-name
  (agrees #'shorter nil [2.0])
  (doseq [dtype [:float :double] :let [some-numbers (partial numbers dtype)]]
    (testing "a result read by other axes"
      (agrees #'renamed dtype [(some-numbers 3 2) 3] [(some-numbers 3 2) 2] [(some-numbers 3 2) 4]))
    (testing "an array beside two views of it"
      (agrees #'beside-its-view dtype [(some-numbers 6)] [(some-numbers 5)]))
    (testing "a place computed from a table, with a name"
      (is (= 2 (count (agrees #'next-to dtype [(some-numbers 4 3) (long-array [2 0 1])] [(some-numbers 4 3) (long-array [3])])))))
    (agrees #'view-of-a-view dtype [(some-numbers 2 3) 3] [(some-numbers 2 3) 2] [(some-numbers 0 3) 0]))
  (testing "an array that is read by its view alone is no input"
    (is (= '[a1 v3 v4] (:inputs (second (:program (stage/stage #'blocks {:dtype :double}))))))))

(deftest sizes-that-are-numbers-and-elements-that-are-places
  (agrees #'places nil [2 3] [0 3] [2 -1])
  (agrees #'copied nil [(long-array [1 -1 9007199254740993])])
  (doseq [dtype [:float :double] :let [some-numbers (partial numbers dtype) one (aget (some-numbers 1) 0)]]
    (testing "equal by the meaning of broadcast, in every pair"
      (agrees #'constant-sizes dtype [(some-numbers 3) (some-numbers 3 2) one] [(some-numbers 4) (some-numbers 4 2) one] [(some-numbers 3) (some-numbers 4 0) one]))
    (agrees #'chained dtype [(some-numbers 4 0) (some-numbers 0 2) (some-numbers 3)])))

(deftest programs-of-the-source-form
  (doseq [dtype [:float :double] :let [some-numbers (partial numbers dtype)]]
    (testing "a value of the body that a fold in it uses is an equation"
      (agrees #'centered dtype [(some-numbers 4 3)] [(some-numbers 1 0)]))
    (agrees #'turned dtype [(some-numbers 2 3 4)] [(some-numbers 2 0 4)])
    (agrees #'diagonal dtype [(some-numbers 4 4)] [(some-numbers 3 5)] [(some-numbers 5 3)])
    (agrees #'chosen dtype [(some-numbers 4 3) (some-numbers 4)] [(some-numbers 4 3) (some-numbers 3)])
    (testing "a table"
      (agrees #'picked dtype [(some-numbers 4 3) (long-array [3 0 0 2 1]) (aget (some-numbers 1) 0)]))
    (testing "a size computed from others"
      (is (= [4 6] (shape ((:fn (jvm/compile-staged #'steps :dtype dtype)) (some-numbers 5) 3))))
      (agrees #'steps dtype [(some-numbers 1) 3] [(some-numbers 0) 3] [(some-numbers 5) -1]))
    (testing "methods and operations over whole arrays"
      (agrees #'chained dtype [(some-numbers 4 3) (some-numbers 3 2) (some-numbers 4)] [(some-numbers 4 3) (some-numbers 3 2) (some-numbers 3)]))
    (agrees #'power dtype [(some-numbers 4 3) (aget (some-numbers 1) 0)])
    (testing "a part of an array: another size than that of the array is the method's own business"
      (agrees #'part dtype [(some-numbers 4 3) 4] [(some-numbers 4 3) 2] [(some-numbers 4 3) 5]))))

(deftm unread [a :- (Array double) at :- (Array long) m :- Long] :- (Array double)
  (tabulate [i (arrays/alength at)] (let [half 0.5 x (aget a (aget at i))] (n/+ half (sum [j m] (n/* x half))))))
(deftm through [a :- (Array double) at :- (Array long) to :- (Array long) m :- Long] :- (Array double)
  (tabulate [i (arrays/alength at)] (let [k (aget to (aget at i))] (sum [j m] (aget a k)))))

(deftest a-check-stays-where-nothing-is-read
  (let [a (numbers :double 3) error (fn [f & args] (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))
        unread* (:fn (jvm/compile-staged #'unread)) through* (:fn (jvm/compile-staged #'through))]
    (agrees #'unread nil [a (long-array [2 0]) 4] [a (long-array [2 0]) 0])
    (agrees #'through nil [a (long-array [1 0]) (long-array [2 1]) 3] [a (long-array [1 0]) (long-array [2 7]) 0])
    (doseq [m [0 2]]
      (is (thrown? IndexOutOfBoundsException (unread a (long-array [3]) m)))
      (is (= :index (error unread* a (long-array [3]) m)))
      (is (= :index (error through* a (long-array [2]) (long-array [0 0]) m))))))

(deftest a-place-that-a-table-gives-is-checked
  (let [f (:fn (jvm/compile-staged #'picked :dtype :double))]
    (is (= :index (try (f (numbers :double 4 3) (long-array [4]) 1.0) (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))))

(deftm shifted [xs :- (Array double)] :- (Array double) (tabulate [i (arrays/alength xs)] (aget xs (+ i 1))))
(deftm guarded [a :- (Array double) at :- (Array long)] :- (Array double)
  (tabulate [i (arrays/alength a)] (if (n/< (aget a i) 0.0) 0.0 (aget a (aget at i)))))
(deftm guarded-by-name [a :- (Array double) at :- (Array long)] :- (Array double)
  (tabulate [i (arrays/alength a)] (let [k (aget at i)] (if (n/< (aget a i) 0.0) 0.0 (aget a k)))))
(deftm triangle [a :- (Tensor double 2)] :- (Array double) (tabulate [i (dim a 0)] (sum [j i] (aget a i j))))
(deftm carried [a :- (Tensor double 2)] :- Double (fold [x 1.0] [i (dim a 0)] (sum [j (dim a 1)] (n/* x (aget a i j)))))
(deftm flattened [a :- (Tensor double 2)] :- (Array double)
  (let [xs (elements (tabulate [i (dim a 0) j (dim a 1)] (aget a i j)))] (broadcast [xs] (n/* 2.0 xs))))
(deftm cubed [n :- Long] :- (Array double) (tabulate [i (- (* n n n) (* n n n))] 1.0))
(deftm narrowed [n :- Long] :- (Array double) (tabulate [i (- (int (* n n)) (* n n))] 1.0))
(deftm cubed-unread [n :- Long] :- (Array double) (tabulate [i 1] (let [x (* n n n)] 1.0)))
(deftm first-place [xs :- (Array long)] :- (Array double) (tabulate [i 1] (let [x (aget xs 0)] 1.0)))
(deftm first-place-before [xs :- (Array long)] :- (Array double) (let [x (aget xs 0)] (tabulate [i 1] 1.0)))
(deftm data [xs :- (Array long)] :- (Array long) (tabulate [i (arrays/alength xs)] (+ (aget xs i) i)))
(deftm nested [a :- (Array double)] :- (Array double) (tabulate [i (arrays/alength a)] (aget (tabulate [j 2] (aget a i)) 0)))

(deftest a-method-of-the-calls-in-it-is-watched
  (let [{:keys [guard!]} (stage/stage #'picked {:dtype :double})]
    (is (nil? (guard!)))
    (doseq [v [#'arrays/aget #'dim #'arrays/alength]]
      (is (= :stale (try (with-redefs-fn {v identity} guard!) (catch clojure.lang.ExceptionInfo e (:declined (ex-data e))))) (str v))))
  (is (= :stale (try (with-redefs-fn {#'shape identity} (:guard! (stage/stage #'turned {:dtype :double}))) (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))))

(deftest what-is-not-staged-says-why
  (is (= [:range :guarded-index :guarded-index :extent :nested-local :view :array-expression]
         (mapv (comp :declined declined) [#'shifted #'guarded #'guarded-by-name #'triangle #'carried #'flattened #'nested])))
  (testing "integers whose arithmetic may be an error, and a place that may not exist"
    (is (= [:index :extent :index :range :range :operation]
           (mapv (comp :declined declined) [#'cubed #'narrowed #'cubed-unread #'first-place #'first-place-before #'data])))))

;; ================================================================
;; Random methods
;; ================================================================

(defn- random-method
  "The body of a method over the arguments a and b, tensors of two axes, xs, an array, at, a table, m, a size, and c, a number."
  [^java.util.Random r]
  (let [pick (fn [xs] (nth (vec xs) (.nextInt r (count xs))))
        chance (fn [percent] (< (.nextInt r 100) percent))
        named (let [k (atom 0)] (fn [prefix] (symbol (str prefix (swap! k inc)))))
        extent (fn [] (if (chance 80) (pick '[(dim a 0) (dim a 1) (dim b 0) (arrays/alength xs) m]) (pick '[2 3 (- m 1) (* 1 m)])))]
    (letfn [(place [{:keys [axes places]}]
              (let [e (if (or (empty? axes) (chance 2)) (pick [0 1]) (pick axes))]
                (cond (and (seq places) (chance 20)) (pick places) (chance 12) (list 'aget 'at e) (chance 1) (list '+ e 1) :else e)))
            (element [{:keys [arrays] :as scope}]
              (let [[x rank] (pick (seq arrays))] (list* 'aget x (repeatedly rank #(place scope)))))
            (over [scope k]
              (let [names (vec (repeatedly k #(named "i")))] [(vec (mapcat (fn [i] [i (extent)]) names)) (update scope :axes into names)]))
            (number [scope depth]
              (if (or (zero? depth) (chance 25))
                (cond (chance 70) (element scope) (and (seq (:numbers scope)) (chance 80)) (pick (:numbers scope)) :else (pick '[c 0.5 -0.0]))
                (let [part #(number % (dec depth))]
                  (case (int (.nextInt r 7))
                    (0 1) (list (pick '[n/+ n/* n/- n/max]) (part scope) (part scope))
                    2 (list 'if (list 'n/< (part scope) (part scope)) (part scope) (part scope))
                    (3 4) (let [[axes inner] (over scope (pick [1 1 2]))] (list 'sum axes (part inner)))
                    5 (let [[axes inner] (over scope 1) x (named "carry")]
                        (list 'fold [x (pick '[1.0 c])] axes (list 'n/+ (list 'n/* 0.5 x) (part (cond-> inner (chance 40) (update :numbers conj x))))))
                    6 (if (chance 40)
                        (let [k (named "k")] (list 'let [k (place scope)] (part (update scope :places conj k))))
                        (let [x (named "x")] (list 'let [x (part scope)] (part (update scope :numbers conj x)))))))))
            (table [scope rank depth] (let [[axes inner] (over scope rank)] (list 'tabulate axes (number inner depth))))]
      (let [scope {:axes [] :places [] :numbers '[c] :arrays (cond-> '{a 2 b 2 xs 1} (chance 25) (assoc 'v 2))}
            [bindings scope] (reduce (fn [[bindings scope] _]
                                       (let [y (named "y") rank (pick [1 2])]
                                         [(conj bindings y (table scope rank 2)) (update scope :arrays assoc y rank)]))
                                     ['[v (tensor xs [1 (arrays/alength xs)])] scope] (range (.nextInt r 3)))]
        (list 'let bindings (table scope 2 3))))))

(defn- random-arguments [^java.util.Random r]
  (let [n (inc (.nextInt r 3)) size (fn [] (if (zero? (.nextInt r 12)) (.nextInt r 5) n))
        numbers (fn [k] (double-array (repeatedly k #(nth [-0.0 0.1 0.7 -1.3 2.5 3.3] (.nextInt r 6)))))
        matrix (fn [] (let [p (size) q (size)] (t/tensor-of (numbers (* p q)) [p q])))]
    [(matrix) (matrix) (numbers (size)) (long-array (repeatedly (size) #(.nextInt r (if (zero? (.nextInt r 12)) (inc n) n)))) (if (zero? (.nextInt r 25)) -1 (size)) 0.3]))

(defn check-random
  "Compares a random method, compiled, with itself. An error is the same as any other. Returns why it was declined, or how
  many of its calls gave a value."
  [seed]
  (let [r (java.util.Random. (* 7919 (long seed))) body (random-method r) name (symbol (str "random-" seed))
        method (binding [*ns* (the-ns 'raster.compiler.passes.tensor-stage-test)]
                 (try (eval (list 'raster.core/deftm name '[a :- (Tensor double 2) b :- (Tensor double 2) xs :- (Array double) at :- (Array long) m :- Long c :- Double]
                                  :- '(Tensor double 2) body))
                      (ns-resolve *ns* name)
                      (catch Throwable e (throw (ex-info (str "seed " seed) {:body body} e)))))
        outcome (fn [f args] (try (seen (apply f args)) (catch Exception _ :error)))
        {f :fn :keys [declined]} (jvm/compile-staged method)]
    (or declined
        (count (remove #{:error}
                       (for [args (repeatedly 12 #(random-arguments r)) :let [expected (outcome @method args)]]
                         (do (is (= expected (outcome f args)) (str seed " " (pr-str body) " " (pr-str (map #(if (number? %) % (seen %)) args))))
                             expected)))))))

(deftest random-methods
  (let [found (mapv check-random (range 12))]
    (is (< 3 (count (filter #(and (int? %) (pos? %)) found))) (pr-str found))))
