(ns raster.compiler.passes.tensor-stage-test
  "Loops over named axes, staged and compiled for the JVM, against the same methods without a compiler."
  (:refer-clojure :exclude [aget])
  (:require [clojure.test :refer [deftest is testing]]
            [raster.arrays :as arrays :refer [aget]]
            [raster.core :refer [broadcast deftm]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.tensor :as t :refer [dim elements fold shape sum tabulate tensor]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.reverse :as reverse]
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
  (testing "In the same loop over the rows, so that the product has room for one row"
    (is (= '[{:tree [[:for [t0 n0_0] :up
                      [:for [t1 n1_1] :up [:start e0]]
                      [:for [t2 n0_1] :up [:for [t1 n1_1] :up [:step e0]]]
                      [:for [t4 n1_1] :up [:point e1]]]]
              :private #{end0}}]
           (:loops (jvm/compile-staged #'layer :dtype :float)))))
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
(deftm narrowed-size [n :- Long] :- (Array double) (tabulate [i (int n)] 1.0))
(deftm narrowed-limit [n :- Long] :- (Array double) (tabulate [i (- (int 2147483648) n)] 1.0))
(deftm narrowed-next [n :- Long] :- (Array double) (tabulate [i (- (int (+ n 1)) n)] 1.0))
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

(deftest checked-int-needs-a-bound-below-two-to-the-31
  (is (:program (stage/stage #'narrowed-size {:dtype :double})))
  (is (= :extent (:declined (declined #'narrowed-limit))))
  (is (= :extent (:declined (declined #'narrowed-next)))))

(deftest what-is-not-staged-says-why
  (is (= [:range :guarded-index :guarded-index :extent :nested-local :view :array-expression]
         (mapv (comp :declined declined) [#'shifted #'guarded #'guarded-by-name #'triangle #'carried #'flattened #'nested])))
  (testing "integers whose arithmetic may be an error"
    (is (= [:index :extent :index :operation] (mapv (comp :declined declined) [#'cubed #'narrowed #'cubed-unread #'data])))))

;; ================================================================
;; Places that exist for some sizes, or where a test holds
;; ================================================================

(deftm inner (All [T] [u :- (Tensor T 2) k :- T] :- (Tensor T 2)
                  (tabulate [i (- (dim u 0) 2) j (- (dim u 1) 2)]
                    (let [c (aget u (+ i 1) (+ j 1))]
                      (n/+ c (n/* k (n/- (n/+ (n/+ (aget u i (+ j 1)) (aget u (+ i 2) (+ j 1))) (n/+ (aget u (+ i 1) j) (aget u (+ i 1) (+ j 2)))) (n/* 4.0 c))))))))
(deftm bordered (All [T] [u :- (Tensor T 2) k :- T] :- (Tensor T 2)
                     (tabulate [i (dim u 0) j (dim u 1)]
                       (if (and (< 0 i) (< i (- (dim u 0) 1)) (n/< 0 j) (not (= j (- (dim u 1) 1))))
                         (n/* k (n/+ (aget u (- i 1) j) (aget u i (+ j 1))))
                         (aget u i j)))))
(deftm walled (All [T] [u :- (Tensor T 2) k :- T] :- (Tensor T 2)
                   (tabulate [i (dim u 0) j (dim u 1)]
                     (n/* k (n/+ (n/+ (t/aget-or u (- i 1) j k) (t/aget-or u (+ i 1) j 0.0)) (n/+ (t/aget-or u i (- j 1) 0.0) (t/aget-or u i (+ j 1) (aget u i j))))))))
(deftm periodic (All [T] [u :- (Array T)] :- (Array T)
                     (tabulate [i (arrays/alength u)] (n/- (if (= i 0) (aget u (- (arrays/alength u) 1)) (aget u (- i 1))) (aget u i)))))
(deftm part-of-both (All [T] [u :- (Array T) w :- (Array T) n :- Long] :- T (sum [i n] (n/* (aget u i) (aget w (+ i 1))))))
(deftm below-the-diagonal (All [T] [a :- (Tensor T 2)] :- (Tensor T 2)
                               (tabulate [i (dim a 0) j (dim a 1)] (if (or (< i j) (not= i 2)) 0.0 (aget a i j)))))
(deftm with-the-first (All [T] [u :- (Array T) n :- Long] :- (Array T)
                           (tabulate [i n] (let [x (n/* 2.0 (aget u 0)) y (aget u (- n 1))] (sum [k 2] (n/+ (n/* x (aget u i)) y))))))
(deftm distance (All [T] [xs :- (Tensor T 2) i :- Long j :- Long] :- T
                     (sum [k (dim xs 1)] (let [d (n/- (aget xs i k) (aget xs j k))] (n/* d d)))))
(deftm distances (All [T] [xs :- (Tensor T 2) w :- (Array T)] :- (Array T)
                      (tabulate [i (dim xs 0)] (sum [j (dim xs 0)] (if (< j i) (n/* (aget w j) (distance xs i j)) 0.0)))))

(deftest places-that-exist-for-some-sizes-or-where-a-test-holds
  (doseq [dtype [:double :float] :let [k (aget (numbers dtype 1) 0) of-shape (partial numbers dtype)]]
    (testing "the inner part of a plane is one equation, whose places need no check"
      (is (= '[(+ i0 1) i1] (-> (agrees #'inner dtype [(of-shape 5 6) k] [(of-shape 2 2) k] [(of-shape 3 3) k] [(of-shape 1 4) k] [(of-shape 0 0) k])
                                first (nth 3) (nth 2) (nth 3) second))))
    (testing "tests of places"
      (agrees #'bordered dtype [(of-shape 5 6) k] [(of-shape 2 2) k] [(of-shape 3 3) k] [(of-shape 1 4) k] [(of-shape 0 0) k])
      (agrees #'walled dtype [(of-shape 5 6) k] [(of-shape 1 1) k] [(of-shape 0 3) k])
      (agrees #'periodic dtype [(of-shape 5)] [(of-shape 1)] [(of-shape 0)])
      (agrees #'below-the-diagonal dtype [(of-shape 5 4)] [(of-shape 0 0)]))
    (testing "a part of a longer array"
      (agrees #'part-of-both dtype [(of-shape 5) (of-shape 5) 4] [(of-shape 5) (of-shape 5) 5] [(of-shape 9) (of-shape 3) 0] [(of-shape 9) (of-shape 3) 2] [(of-shape 9) (of-shape 0) 0])
      (is (= '[[<= n1 n0_0]] (:assumed (jvm/compile-staged #'part :dtype dtype)))))
    (testing "a fixed place, which exists if there is any"
      (agrees #'with-the-first dtype [(of-shape 5) 3] [(of-shape 5) 6] [(of-shape 0) 0] [(of-shape 3) 0]))
    (testing "a method of places is an equation of its own"
      (is (= 2 (count (filter #(= 'reduce (first (nth % 3))) (agrees #'distances dtype [(of-shape 4 3) (of-shape 4)] [(of-shape 4 0) (of-shape 6)] [(of-shape 4 3) (of-shape 3)]))))))))

(deftm read-first (All [T] [u :- (Array T) n :- Long] :- (Array T) (tabulate [i n] (if (and (n/< (aget u i) 0.0) (< i 0)) 1.0 2.0))))
(deftm read-never (All [T] [u :- (Array T) n :- Long] :- (Array T) (tabulate [i n] (if (and (< i 0) (n/< (aget u i) 0.0)) 1.0 2.0))))

(deftest a-test-that-reads-has-its-errors
  (doseq [m [#'read-first #'read-never]] (agrees m :double [(numbers :double 0) 1] [(numbers :double 2) 2] [(numbers :double 3) 2])))

(deftest a-test-that-the-sizes-decide-is-gone
  (let [[[_ _ _ [_ _ reads [_ _ [_ locals]]]]] (nth (:program (stage/stage #'walled {:dtype :double})) 2)]
    (is (= '[(- i0 1) [a0 [(- i0 1) i1] 0.0] [a1 []]] reads) "of four comparisons one says something")
    (is (= 1 (count locals)))))

(deftest first-places-need-a-longer-array
  (is (= '[[[<= 1 n0]] [[<= 1 n0]]] (mapv #(:assumed (jvm/compile-staged %)) [#'first-place #'first-place-before])))
  (agrees #'first-place nil [(long-array 1)] [(long-array 0)]))

(deftm square-sum [u :- (Array double)] :- Double (sum [i (arrays/alength u)] (n/* (aget u i) (aget u i))))
(deftm mean [u :- (Array double)] :- Double (n// (sum [i (arrays/alength u)] (aget u i)) (double (arrays/alength u))))
(deftm unit [n :- Long] :- (Tensor double 2) (tabulate [i n j n] (if (== i j) 1.0 0.0)))
(deftm grid [n :- Long dx :- Double] :- (Array double) (tabulate [i n] (n/* dx (double (- i 1)))))
(deftm narrow-grid [n :- Long dx :- Float] :- (Array float) (tabulate [i n] (n/* dx (n/to-float (+ 16777216 i)))))

(deftm mean-of-squares [u :- (Array double)] :- Double (n// (square-sum (tabulate [i (arrays/alength u)] (n/+ 1.0 (aget u i)))) (double (arrays/alength u))))
(deftm first-distance [xs :- (Tensor double 2)] :- Double (n/+ (distance xs 0 1) (square-sum (t/elements xs))))

(deftest positions-and-sizes-are-numbers
  (testing "beside a method of a whole array"
    (agrees #'mean-of-squares nil [(numbers :double 5)] [(numbers :double 0)])
    (agrees #'first-distance nil [(numbers :double 2 3)] [(numbers :double 1 3)] [(numbers :double 1 0)]))
  (agrees #'mean nil [(numbers :double 5)] [(numbers :double 0)])
  (agrees #'unit nil [4] [0] [-1])
  (agrees #'grid nil [5 0.3] [0 0.3])
  (agrees #'narrow-grid nil [5 (float 0.3)]))

;; ================================================================
;; Gradients
;; ================================================================

(defn- of-method
  "The program of a method for a call: its inputs, as values of the interpreter, and sizes by name, or nil if it is not the method there."
  [{:keys [program call]} args]
  (when-let [sizes (#'jvm/sizes-of call args)]
    (let [values (:values (second program)) shape-of #(mapv (fn [d] (get sizes d d)) (:shape (values %)))]
      {:sizes sizes :shape-of shape-of
       :inputs (mapv (fn [id i] (let [x (args i)] (if (number? x) x (ir/tensor (shape-of id) (vec (if (instance? Tensor x) (elements x) x))))))
                     (:inputs (second program)) (:arguments call))})))

(defn- like [shape dtype k]
  (let [x (mapv #(ir/literal dtype (/ (- (mod (* 29 (+ k %)) 13) 6) 4.0)) (range (reduce * shape)))] (if (= [] shape) (first x) (ir/tensor shape x))))
(defn- inner-product [xs ys] (reduce + 0.0 (map (fn [a b] (* (double a) (double b))) (mapcat ir/data xs) (mapcat ir/data ys))))

(defn- gradient
  "The gradient of a method, for the inputs of its program, by the interpreter. The compiled one is the same, and along a direction it is that of forward mode."
  [{[_ {:keys [inputs values]} _ [y]] :program :as staged} args backward]
  (when-let [{:keys [sizes shape-of] given :inputs} (of-method staged args)]
    (let [dtype (:dtype (values y)) seed (like (shape-of y) dtype 3)
          wrt (ir/differentiable-inputs {:inputs inputs :values values})
          direction (map-indexed (fn [k x] (like (shape-of x) dtype k)) wrt)
          run (fn [p args] (rest (ir/interpret p (into args (map sizes) (ir/free-sizes p)))))
          {:keys [reversed f along]} backward
          back (run reversed (conj given seed))
          [a b] [(inner-product [seed] (run along (into given direction))) (inner-product direction back)]]
      (is (< (abs (- a b)) (* (if (= :float dtype) 1e-3 1e-9) (+ 1.0 (abs a)))) (pr-str a b))
      (is (= (lt/bits (map ir/data back))
             (lt/bits (map #(if (number? %) [%] (vec %)) (rest (apply f (lt/native reversed (into (conj given seed) (map sizes) (ir/free-sizes reversed)))))))))
      back)))

(defn- gradients
  "Those of a method for each of the arguments, or why it has none. The method is staged and compiled once."
  [v dtype calls]
  (let [{:keys [program declined] :as staged} (stage/stage v {:dtype dtype})
        reversed (when program (try (reverse/vjp program) (catch clojure.lang.ExceptionInfo e (:declined (ex-data e) e))))]
    (cond declined declined
          (seq? reversed) (let [f (jvm/compile-program reversed)]
                            (is (fn? f) (pr-str v f))
                            (mapv #(gradient staged % {:reversed reversed :f f :along (forward/jvp program)}) calls))
          :else reversed)))

(deftm swept (All [T] [a :- (Tensor T 2) xs :- (Array T)] :- (Array T)
                  (tabulate [i (dim a 0)] (fold [p 1.0] [j (dim a 1)] (n/+ (n/* p (aget a i j)) (aget xs i))))))

(deftest gradients-of-methods
  (doseq [dtype [:double :float] :let [of-shape (partial numbers dtype) k (aget (numbers dtype 1) 0)]]
    (doseq [[v & calls] [[#'product [(of-shape 5 7) (of-shape 7 4)] [(of-shape 2 0) (of-shape 0 2)]]
                         [#'layer [(of-shape 5 7) (of-shape 7 4) (of-shape 4)]]
                         [#'blocks [(of-shape 12) (of-shape 3) (of-shape 12) 3] [(of-shape 0) (of-shape 0) (of-shape 0) 0]]
                         [#'centered [(of-shape 4 3)]]
                         [#'turned [(of-shape 2 3 4)]]
                         [#'diagonal [(of-shape 4 4)]]
                         [#'chosen [(of-shape 4 3) (of-shape 4)]]
                         [#'chained [(of-shape 4 3) (of-shape 3 2) (of-shape 4)]]
                         [#'steps [(of-shape 5) 3] [(of-shape 1) 3]]
                         [#'part [(of-shape 4 3) 2]]
                         [#'picked [(of-shape 4 3) (long-array [3 0 0 2 1]) k]]
                         [#'power [(of-shape 4 3) k] [(of-shape 4 0) k]]
                         [#'swept [(of-shape 4 3) (of-shape 4)]]
                         [#'inner [(of-shape 5 6) k] [(of-shape 2 2) k]]
                         [#'bordered [(of-shape 5 6) k] [(of-shape 1 4) k]]
                         [#'walled [(of-shape 5 6) k] [(of-shape 1 1) k] [(of-shape 0 3) k]]
                         [#'periodic [(of-shape 5)] [(of-shape 1)]]
                         [#'below-the-diagonal [(of-shape 5 4)]]
                         [#'with-the-first [(of-shape 5) 3]]
                         [#'distances [(of-shape 4 3) (of-shape 4)]]
                         [#'next-to [(of-shape 4 3) (long-array [2 0 1])]]
                         [#'beside-its-view [(of-shape 6)]]]
            :let [found (gradients v dtype calls)]]
      (is (vector? found) (pr-str v found))))
  (testing "by hand"
    ;; The seed of a number is 0.75.
    (is (= [[[1.5 3.0 -4.5]]] (gradients #'square-sum nil [[(double-array [1.0 2.0 -3.0])]])))))

;; ================================================================
;; Random methods
;; ================================================================

(defn- random-method
  "The body of a method over the arguments a and b, tensors of two axes, xs, an array, at, a table, m, a size, and c, a number."
  [^java.util.Random r]
  (let [pick (fn [xs] (nth (vec xs) (.nextInt r (count xs))))
        chance (fn [percent] (< (.nextInt r 100) percent))
        named (let [k (atom 0)] (fn [prefix] (symbol (str prefix (swap! k inc)))))
        extent (fn [] (if (chance 80) (pick '[(dim a 0) (dim a 1) (dim b 0) (arrays/alength xs) m]) (pick '[2 3 (- m 1) (* 1 m) (- (dim a 0) 1)])))]
    (letfn [(place [{:keys [axes places]}]
              (let [e (if (or (empty? axes) (chance 2)) (pick [0 1]) (pick axes))]
                (cond (and (seq places) (chance 20)) (pick places) (chance 12) (list 'aget 'at e) (chance 1) (list '+ e 1) :else e)))
            (shifted [{:keys [axes]}] (if (empty? axes) 0 (list (pick '[+ -]) (pick axes) (pick [1 1 2]))))
            (test-of [{:keys [axes] :as scope}]
              (let [side #(if (or (empty? axes) (chance 20)) (pick [0 1 'm '(dim a 0)]) (if (chance 25) (shifted scope) (pick axes)))
                    one #(list (pick '[< <= > >= = not= == n/<]) (side) (side))]
                (case (int (.nextInt r 6)) (0 1) (one) 2 (list 'and (one) (one)) 3 (list 'or (one) (one)) 4 (list 'not (one))
                  5 (list* (pick '[and or]) (cond-> [(list 'n/< (element scope) 0.5) (one)] (chance 50) rseq)))))
            (element [{:keys [arrays] :as scope}]
              (let [[x rank] (pick (seq arrays)) at (repeatedly rank #(place scope))]
                (cond (chance 80) (list* 'aget x at)
                      (chance 50) (concat (list* 't/aget-or x (map #(if (chance 60) (shifted scope) %) at)) [(pick '[c 0.5])])
                      :else (let [at (vec (cons (shifted scope) (rest at)))]
                              (list 'if (list* 'and (map (fn [k] (list '< -1 (at k) (list 'dim x k))) (range (if (chance 90) rank 1)))) (list* 'aget x at) 'c)))))
            (over [scope k]
              (let [names (vec (repeatedly k #(named "i")))] [(vec (mapcat (fn [i] [i (extent)]) names)) (update scope :axes into names)]))
            (number [scope depth]
              (if (or (zero? depth) (chance 25))
                (cond (chance 70) (element scope) (and (seq (:numbers scope)) (chance 80)) (pick (:numbers scope)) (and (seq (:axes scope)) (chance 40)) (list 'double (if (chance 50) (shifted scope) (pick (:axes scope))))
                      :else (pick '[c 0.5 -0.0]))
                (let [part #(number % (dec depth))]
                  (case (int (.nextInt r 7))
                    (0 1) (list (pick '[n/+ n/* n/- n/max]) (part scope) (part scope))
                    2 (list 'if (if (chance 50) (test-of scope) (list 'n/< (part scope) (part scope))) (part scope) (part scope))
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

(defn- random-var [seed body]
  (binding [*ns* (the-ns 'raster.compiler.passes.tensor-stage-test)]
    (try (eval (list 'raster.core/deftm (symbol (str "random-" seed)) '[a :- (Tensor double 2) b :- (Tensor double 2) xs :- (Array double) at :- (Array long) m :- Long c :- Double]
                     :- '(Tensor double 2) body))
         (ns-resolve *ns* (symbol (str "random-" seed)))
         (catch Throwable e (throw (ex-info (str "seed " seed) {:body body} e))))))

(defn check-random-gradient
  "The gradient of a random method. Returns why there is none, or how many calls had one."
  [seed]
  (let [r (java.util.Random. (* 7919 (long seed))) body (random-method r) method (random-var seed body)
        calls (repeatedly 8 #(random-arguments r))
        ;; Where a place does not exist, the method is an error too.
        found (testing (str seed " " (pr-str body))
                (gradients method nil (filterv #(try (apply @method %) (catch Exception _ nil)) calls)))]
    (if (vector? found) (count (remove nil? found)) found)))

(defn check-random
  "Compares a random method, compiled, with itself. An error is the same as any other. Returns why it was declined, or how
  many of its calls gave a value."
  [seed]
  (let [r (java.util.Random. (* 7919 (long seed))) body (random-method r) method (random-var seed body)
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

(deftest gradients-of-random-methods
  (let [found (mapv check-random-gradient (range 100 110))]
    (is (< 3 (count (filter #(and (int? %) (pos? %)) found))) (pr-str found))))
