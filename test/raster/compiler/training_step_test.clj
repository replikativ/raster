(ns raster.compiler.training-step-test
  "One training step of softmax and cross-entropy from the source of raster.nn:
  staged, differentiated, followed by an update in place, fused and compiled. The
  reference is the closed form p - t, written here in double."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast]]
            [raster.nn :as nn]
            [raster.numeric :as n]
            [raster.compiler.ir.compose :as compose]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.native :as native]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.loops :as loops]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.stage :as stage]))

(r/deftm loss (All [T] [x :- (Array T) t :- (Array T)] :- T (nn/cross-entropy (nn/softmax x) t)))
(r/deftm descend (All [T] [p :- (Array T) g :- (Array T) rate :- T] :- (Array T)
                   (broadcast [p g] (n/- p (n/* rate g)))))

(defn- staged [v dtype]
  (let [{:keys [program declined] :as result} (stage/stage v {:dtype dtype})]
    (is (nil? declined) (pr-str (dissoc result :guard!)))
    program))

(defn gradient [dtype]
  (let [d (reverse/vjp (staged #'loss dtype) {:wrt '[a0]})]
    (compose/fix d (peek (:inputs (second d))) 1.0)))

(defn step
  "The program from x, t and the rate to the loss and the new x, placed in x."
  [dtype]
  (let [d (gradient dtype)
        [value dx] (peek (vec d))
        whole (compose/chain d (staged #'descend dtype) {'a0 'a0 'a1 dx} [value])]
    (ir/place whole (peek (peek (vec whole))) 'a0)))

(defn- reference [x t]
  (let [top (reduce max x) es (mapv #(Math/exp (- % top)) x) total (reduce + es) p (mapv #(/ % total) es) sum (reduce + t)]
    {:loss (- (reduce + (map (fn [p t] (if (zero? t) 0.0 (* t (Math/log p)))) p t)))
     :dx (mapv #(- (* sum %1) %2) p t)}))

(defn- bound
  "Of the error of the loss and of each part of the gradient, in first order. An
  exponent is off by u times its range, which its exponential has as a relative
  error; a sum of k terms by k u; the operations between, fewer than 24, by u
  each. The parts of the gradient that cancel are at most the sum of the targets."
  [u x t value]
  (let [k (count x) range (- (reduce max x) (reduce min x))
        relative (* u (+ k (* 2 range) 24))]
    (* relative (+ (reduce + (map abs t)) (abs value)))))

(def cases
  (let [r (java.util.Random. 7)
        xs (fn [k spread] (vec (repeatedly k #(* spread (- (.nextDouble r) 0.5)))))
        one-hot (fn [k j] (assoc (vec (repeat k 0.0)) j 1.0))]
    [[[0.5 -1.25 2.0 0.1 3.0] (one-hot 5 2)] [[0.3] [1.0]] [(xs 10 4.0) (one-hot 10 9)] [(xs 100 10.0) (one-hot 100 0)]
     ;; Equal greatest elements, targets that are no distribution, none at all.
     [[1.0 1.0 -1.0] [0.25 0.5 0.0]] [(xs 17 8.0) (mapv abs (xs 17 1.0))] [[1.0 2.0] [0.0 0.0]]]))

(defn within?
  "Whether the loss and the gradient found for x and t are those of the closed
  form up to `bound`. x and t are the numbers that the program got."
  [dtype x t value found]
  (let [[x t] (mapv (partial mapv double) [x t])
        {:keys [loss dx]} (reference x t)
        limit (bound (Math/pow 2 ({:float -24 :double -53} dtype)) x t loss)]
    (every? true? (map #(<= (abs (- (double %1) %2)) limit) (cons value found) (cons loss dx)))))

(deftest a-step-equals-the-closed-form
  (doseq [[dtype number array] [[:float unchecked-float float-array] [:double double double-array]]
          :let [f (jvm/compile-program (step dtype)) g (jvm/compile-program (gradient dtype)) rate (number 0.125)]
          [x t] cases
          :let [[x t] (mapv (partial mapv number) [x t])
                xs (array x)
                [value found] (g xs (array t))
                [stepped updated] (f xs (array t) rate)]]
    (is (within? dtype x t value found) (pr-str dtype x t value (vec found)))
    ;; The step takes that gradient, in the array of x.
    (is (= value stepped))
    (is (identical? xs updated))
    (is (= (mapv #(number (- (number %1) (number (* rate %2)))) x found) (vec updated)))))

(deftest what-a-step-refuses
  (let [f (jvm/compile-program (step :float)) xs (float-array [1 2 3])
        refused (fn [& args] (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))]
    (is (= :size (refused xs (float-array 2) (float 0.1))))
    (is (= :alias (refused xs xs (float 0.1))))
    (is (= [1.0 2.0 3.0] (vec xs)))))

(deftest derivatives-agree
  ;; Forward and reverse, interpreted: <dx, v> is the tangent of the loss.
  (let [p (staged #'loss :double) x [0.5 -1.25 2.0 0.1] t [0.0 0.25 0.75 0.0] v [1.0 -0.5 0.25 2.0]
        [value dx] (ir/interpret (gradient :double) [x t])
        [value' tangent] (ir/interpret (forward/jvp p) [x t v [0.0 0.0 0.0 0.0]])]
    (is (= value value'))
    (is (< (abs (- tangent (reduce + (map * dx v)))) 1e-14))))

(defn- calls [op form] (count (filter #{op} (tree-seq sequential? seq form))))

(deftest a-mathematical-function-is-called-once
  ;; The pullback reads the exponentials of the forward pass.
  (is (= 1 (calls 'raster.math/exp (nth (step :float) 2)) (calls 'raster.math/exp (nth (fusion/fuse (step :float)) 2))))
  ;; The logarithm is computed for a target that is not zero, and there only.
  (let [branches (fn [form] (filter #(and (seq? %) (= 'if (first %)) (= 4 (count %))) (tree-seq sequential? seq form)))
        log? (fn [form] (some #(and (symbol? %) (re-find #"^log_m_" (name %))) (tree-seq sequential? seq form)))
        innermost (last (filter log? (branches (:form (loops/lower (staged #'loss :float))))))]
    (is (some? innermost))
    (is (= 1 (count (filter log? (drop 2 innermost)))))
    (is (not (log? (second innermost))))))

(deftest native-code
  ;; Without a C compiler the program is declined, and there is nothing to compare.
  (let [host (fn [y] (mapv #(if (number? %) % (vec %)) y))]
    (doseq [dtype [:float :double]
            :let [p (step dtype) f (native/compile-program p {}) g (native/compile-program p {:permissions #{:reassociate :target-functions}})
                  j (jvm/compile-program p) number (partial ir/literal dtype)
                  array #((case dtype :float float-array :double double-array) %)]
            :when (fn? f)
            [x t] cases
            :let [run (fn [f] (host (f (array x) (array t) (number 0.125))))
                  [loss y] (run g) [loss2 y2] (run j)]]
      ;; In `float` every function of the step is the one of the JVM.
      (when (= :float dtype) (is (= (run j) (run f))))
      (is (every? #(< (abs %) 1e-5) (cons (- loss loss2) (map - y y2)))))
    ;; One function serves several threads, with other sizes in each call.
    (let [f (native/compile-program (step :float) {:permissions #{:reassociate :target-functions}})
          call (fn [k] (let [n (+ 100 (* 777 k))] (host (f (float-array (map #(mod (* k %) 7) (range n))) (float-array n (/ 1.0 n)) 0.1))))]
      (when (fn? f)
        (let [want (mapv call (range 8))]
          (is (every? #(= want %) (map deref (doall (for [_ (range 6)] (future (mapv call (range 8)))))))))))))
