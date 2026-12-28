(ns raster.compiler.native-test
  "Programs compiled by the C compiler against the interpreter of their schedule,
  bit for bit, and `exp` and `log` against `StrictMath`. Without a C compiler
  only the decline is tested."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.c :as c]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.carriers-test :as carriers]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.positions-test :as positions]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.native :as native]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.schedule-test :as st]))

(def ^:private program @#'ft/program)
(def ^:private over @#'ft/over)
(def ^:private fold @#'ft/fold)

(defn- compiled
  ([p options] (compiled p options native/compile-program))
  ([p options compile]
   (let [f (compile p options)] (when-not (fn? f) (throw (ex-info "declined" f))) f)))

(def ^:private compiler?
  (delay (let [f (native/compile-program (program [] '[x]) {})]
           (or (fn? f) (do (println "no C compiler:" (:message f)) false)))))

(defn- function-of
  "A map of terms over u as a function of an array."
  [terms dtype]
  (compiled (st/map-program terms dtype) {}))

(defn- function [term dtype] (function-of [term] dtype))

(def ^:private algebra
  ;; A program of numbers needs no groups.
  (delay (st/library-algebra #(compiled % {}))))

(defn- agrees! [label p permissions cut argument-lists]
  (let [p (st/returning p) f (compiled p {:permissions permissions :cut cut}) s (:schedule (meta f))]
    (doseq [args argument-lists]
      (let [y (apply f (lt/native p args))]
        (is (= (lt/bits (schedule/interpret s args cut @algebra))
               (lt/bits (map #(if (number? %) % (vec %)) (if (= 1 (count (peek (vec p)))) [y] y))))
            (pr-str label permissions args))))
    f))

(deftest random-programs
  (when @compiler?
    (dotimes [seed 14]
      (doseq [p (st/random-programs seed) permissions st/permission-sets]
        (agrees! seed p permissions ([{:width 8 :limit 3} {:width 5 :limit 2 :rounds 2}] (mod seed 2))
                 (for [k [0 1 7 61] adversarial? [false true]] (lt/arguments p k adversarial?)))))))

(deftest special-programs
  (when @compiler?
    (doseq [[label p] st/special-programs permissions st/permission-sets]
      (agrees! label p permissions {:width 5 :limit 2} (for [k [0 1 4 23] adversarial? [false true]] (lt/arguments p k adversarial?))))
    (doseq [n [1 3 30] permissions st/permission-sets
            :let [x (mapv #(float (- (* 0.1 (mod (* 5 %) 13)) 0.7)) (range n))
                  y (mapv #(* (- 0.3 (mod % 3)) ([1.0 1e-41 1e-60 1e300] (mod % 4))) (range n))]]
      (agrees! :mixed (carriers/mixed n) permissions {:width 4 :limit 2} [[x y 1.25] [x y 1e20]]))
    (doseq [order [:left :right] dtype [:float :double]]
      (agrees! [order dtype] (positions/latest order dtype) #{} {:width 4 :limit 3}
               (for [[xs c] positions/cases] [(mapv (partial ir/literal dtype) xs) (ir/literal dtype c)])))
    (doseq [[p xs] positions/limits] (agrees! :limits p #{} {:width 4 :limit 3} (map vector xs)))))

(deftest a-computation-in-parts
  ;; Long launches are cut into calls. The numbers do not depend on it.
  (when @compiler?
    (with-redefs-fn {#'native/step-elements 10}
      (fn []
        (doseq [seed [1 2 3 4] p (st/random-programs seed) permissions st/permission-sets]
          (agrees! [:parts seed] p permissions {:width 4 :limit 5}
                   (for [k [0 1 9 61]] (lt/arguments p k true))))))))

(defn wrong-values
  "The arguments, of every `step`th float, for which a function of one `float`
  is not that of `StrictMath` rounded, at most 100."
  [step term strict]
  (let [f (function term :float) n (min 1048576 (inc (quot 0xffffffff (long step)))) step (long step)
        ^java.util.function.DoubleUnaryOperator strict strict]
    (loop [from 0 wrong []]
      (if (or (< 0xffffffff from) (< 100 (count wrong)))
        wrong
        (let [xs (float-array n)]
          (dotimes [i n] (aset xs i (Float/intBitsToFloat (unchecked-int (min 0xffffffff (+ from (* step i)))))))
          (let [ys ^floats (f xs)]
            (recur (+ from (* step (long n)))
                   (loop [i 0 wrong wrong]
                     (cond (= i n) wrong
                           (= (Float/floatToIntBits (aget ys i))
                              (Float/floatToIntBits (unchecked-float (.applyAsDouble strict (double (aget xs i))))))
                           (recur (inc i) wrong)
                           :else (recur (inc i) (conj wrong (aget xs i))))))))))))

(defn check-functions [step]
  {:exp (wrong-values step '(raster.math/exp u) (reify java.util.function.DoubleUnaryOperator (applyAsDouble [_ x] (StrictMath/exp x))))
   :log (wrong-values step '(raster.math/log u) (reify java.util.function.DoubleUnaryOperator (applyAsDouble [_ x] (StrictMath/log x))))})

(deftest special-values
  (when @compiler? (is (= [] (st/special-values @algebra)))))

(deftest exp-and-log-of-a-float
  ;; `(check-functions 1)` takes every float, and some minutes.
  (when @compiler? (is (= {:exp [] :log []} (check-functions 4099)))))

(defn- refusal [f & args] (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))

(deftest a-size-is-checked-before-an-alias
  (let [value {:kind :tensor :dtype :double :shape [3] :effects #{} :representation {:kind :plain}}
        p (ir/place (list 'soac-program {:inputs '[x y] :effects #{} :equations '{e {:effects #{} :aliases {}}} :values (zipmap '[x y a] (repeat value))}
                          '[(= e [a] (map {:index i :extent 3} [x y] [] (lambda [u v] (region [] [(raster.numeric/+ u v)]))))] '[a])
                    'a 'x)
        short (double-array 2) long (double-array 3)]
    (doseq [f (cond-> [(jvm/compile-program p)] @compiler? (conj (compiled p {})))]
      (is (= [:size :alias] (mapv :reason [(refusal f short short) (refusal f long long)]))))))

(deftest what-is-refused
  (when @compiler?
    (let [p (ir/place (program [['e '[a] 'map (over 'n) '[x y] '[] '[u v] '[(+ u v)]]] '[a]) 'a 'x)
          f (compiled p {}) x (double-array [1 2]) y (double-array [3 4]) z (double-array 2) idx (long-array 2) args (fn [x y] (mapv {'x x 'y y 'z z 'idx idx 'start 1.0} (:inputs (second p))))]
      (is (identical? x (apply f (args x y))))
      (is (= [4.0 6.0] (vec x)))
      (is (= {:reason :alias :destination 'x :input 'y} (apply refusal f (args x x))))
      (is (= {:reason :size :size 'n :lengths [2 3] :inputs '[x y]} (apply refusal f (args x (double-array 3)))))
      (is (= :argument (:reason (apply refusal f (args x (float-array 2))))))
      (is (= :arity (:reason (refusal f x))))
      (is (= [4.0 6.0] (vec x)))))
  (is (= :compiler (:declined (with-redefs-fn {#'native/compiler (constantly "no-such-compiler")}
                                #(native/compile-program (program [] '[x]) {}))))))

(deftest what-a-c-compiler-would-change
  (when @compiler?
    ;; gcc evaluates exp of a literal itself, correctly rounded, unless it is told not to.
    (let [[a b] ((function-of '[(raster.math/exp 17.580645161290324) (raster.math/exp u)] :double) (double-array [17.580645161290324]))]
      (is (= (vec a) (vec b))))
    (let [x (fn [bits] (Float/intBitsToFloat bits)) a (x 0x3fc00000) b (x 0x3f800003) c (x 0x21800000)]
      ;; Computed in double and rounded, the sum would be rounded twice.
      (is (= (Math/fma a b c)
             (aget ^floats ((function (list 'raster.math/fma 'u b c) :float) (float-array [a])) 0))))))

(deftest which-function-is-called
  (let [plan (fn [target dtype permissions & terms]
               (let [s (schedule/schedule (st/map-program (vec terms) dtype) permissions)
                     m (if (= :c target) (c/module s 8) (kernel/module s target 8))]
                 (if (:declined m) m (mapv (juxt :op :function :numbers :why) (:functions m)))))
        exp '(raster.math/exp u) sin '(raster.math/sin u) root '(raster.math/sqrt u)]
    (is (= '[[raster.math/exp "expf" :target :permitted] [raster.math/sin "sinf" :target :only-one]]
           (plan :cuda-c :float #{:target-functions} exp root sin exp)))
    (is (= '[[raster.math/exp "rstr_exp_f32" :source :not-permitted]] (plan :cuda-c :float #{} exp root)))
    (is (= '[[raster.math/exp "rstr_exp_f32" :source :faster]] (plan :c :float #{} exp root) (plan :c :float #{:target-functions} exp root)))
    (doseq [target [:c :cuda-c]]
      (is (= [] (plan target :double #{} root)))
      (doseq [[dtype term op] [[:double exp 'raster.math/exp] [:float sin 'raster.math/sin]]]
        (is (= {:declined :function :op op :dtype dtype :permission :target-functions} (plan target dtype #{:reassociate} term)))))
    (doseq [permissions [nil :reassociate #{:fast}]]
      (is (= :permissions (:reason (refusal plan :c :float permissions exp)))))))

(deftest what-is-declined
  (is (= {:declined :extent :extent 2147483648} (native/compile-program (@#'lt/counted 2147483648) {})))
  (let [many (fn [k] (let [ys (mapv #(symbol (str "a" %)) (range k))]
                       (program [['e ys 'map (over 'n) '[x] [] '[u] (vec (repeat k 'u))]] ys)))]
    (is (= :arguments (:declined (native/compile-program (many 85) {}))))
    (when @compiler?
      (let [p (many 65) args (lt/arguments p 2 false)]
        (is (= (ir/interpret p args) (map vec (apply (compiled p {}) (lt/native p args))))))))
  (let [total (program [['e '[s] 'reduce (fold :left '[c] [0.0]) '[x] [] '[c u] '[(+ c u)]]] '[s])]
    (is (= :width (:declined (native/compile-program total {:permissions #{:reassociate} :cut {:width 1048576 :limit 1}}))))
    (doseq [cut [{:width 2 :limit 2 :rounds 1.5} {:width 0 :limit 1} {:width 4}]]
      (is (= :cut (:reason (refusal native/compile-program total {:permissions #{:reassociate} :cut cut})))))))
