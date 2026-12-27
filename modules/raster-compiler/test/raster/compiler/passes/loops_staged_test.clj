(ns raster.compiler.passes.loops-staged-test
  "Staged deftm methods compiled through the sequential lowering, against
  the lazy JIT."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast reduce!]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.stage :as stage]
            [raster.compiler.passes.stage-workloads :as w])
  (:import [java.lang.management ManagementFactory]))

(defn- finite
  "k values of carrier dtype from offset off; finite and not exact sums."
  [dtype k off]
  (cond->> (w/values k off) (= :float dtype) (mapv float)))

(def ^:private specials
  {:double [##NaN -0.0 0.0 ##Inf ##-Inf 4.9e-324 1e300 -1.7e308 0.37 -2.5 3e38 -1e-310 1.25]
   :float (mapv unchecked-float [##NaN -0.0 0.0 ##Inf ##-Inf 1.4e-45 3e38 -3.4e38 0.37 -2.5 2e19 -1e-40 1.25])})

(defn- special
  "k values of carrier dtype from offset off: NaN, signed zeros and
  infinities, subnormals and magnitudes near the carrier's range."
  [dtype k off]
  (let [pool (specials dtype)] (mapv #(pool (mod (+ off (* 5 %)) (count pool))) (range k))))

(defmacro ^:private scan
  "Shadows the directive's bare name, as raster.par's own IR form does."
  [& _]
  (throw (ex-info "not the scan directive" {})))

(r/deftm prefix-sum
  "The directive by its Var, raster.core/scan, beside a local `scan`."
  [xs :- (Array double)] :- (Array double)
  (r/scan [a 0.0] [xs] (n/+ a xs)))

(def ^:private gated
  [[#'w/chain (fn [xs k] [(xs :double k 0) (xs :double k 1)])]
   [#'w/two-maps (fn [xs k] [(xs :double k 0) (xs :double k 1)])]
   [#'par/axpy (fn [xs k] [(first (xs :double 1 3)) (xs :double k 0) (xs :double k 1)])]
   [#'par/sum (fn [xs k] [(xs :double k 0)])]
   [#'par/norm (fn [xs k] [(xs :double k 0)])]
   [#'w/float-sum (fn [xs k] [(xs :float k 0)])]
   [#'w/narrowed-sum (fn [xs k] [(conj (xs :double k 0) 3e38 3e38)])]
   [#'prefix-sum (fn [xs k] [(xs :double k 0)])]])

(deftest workloads-equal-the-lazy-jit
  (doseq [[v args] gated
          :let [{f :fn :keys [program declined] :as compiled} (jvm/compile-staged v :dtype :double)]]
    (is (nil? declined) (pr-str v compiled))
    (doseq [values [finite special] k [0 1 17]
            :let [xs (lt/native program (args values k))]]
      (is (= (lt/bits [(apply v xs)]) (lt/bits [(apply f xs)])) (str v " " k " " (args values k)))))
  ;; A staging decline is returned unchanged. par/cumsum adds with
  ;; clojure.core, which is no operation of a region.
  (is (= :operation (:declined (stage/stage #'par/cumsum {:dtype :double}))))
  (doseq [v [#'par/dot-product #'par/cumsum]]
    (is (= (stage/stage v {:dtype :double}) (jvm/compile-staged v :dtype :double)) (str v))))

(deftest float-specialization-equals-the-lazy-jit
  ;; A derived (All [T]) specialization stages and compiles at its carrier.
  (let [{f :fn :keys [program declined] :as compiled} (jvm/compile-staged #'par/axpy :dtype :float)]
    (is (nil? declined) (pr-str compiled))
    (doseq [values [finite special] k [0 1 17]
            :let [args [(first (values :float 1 3)) (values :float k 0) (values :float k 1)]
                  xs (lt/native program args)
                  y (apply f xs)]]
      (is (= (class (float-array 0)) (class y)))
      (is (= (lt/bits [(apply par/axpy xs)]) (lt/bits [y])) (str k " " args)))))

(deftest size-equality-is-checked-on-call
  (let [{f :fn} (jvm/compile-staged #'w/chain)]
    (is (= {:reason :size :size 'n0 :lengths [2 3] :inputs '[a0 a1]}
           (try (f (double-array 2) (double-array 3)) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e)))))))

(r/deftm added [xs :- (Array double) ys :- (Array double)] :- (Array double)
  (broadcast [xs ys] (n/+ xs ys)))
(r/deftm dotted [xs :- (Array double) ys :- (Array double)] :- Double
  (reduce! [a 0.0] [xs ys] (n/+ a (n/* xs ys))))

(defn- outcome [f & args]
  (try (let [y (apply f args)] (if (double? y) y (vec y)))
       (catch clojure.lang.ExceptionInfo e (ex-data e))))

(deftest equal-lengths-are-the-contract
  ;; The compiled entry checks the size equality staging records, the lazy JIT
  ;; the lengths before its loop.
  (let [short (double-array [1.0 2.0]) long (double-array [1.0 2.0 4.0])
        size {:reason :size :size 'n0 :inputs '[a0 a1]}]
    (doseq [v [#'added #'dotted]
            :let [{f :fn} (jvm/compile-staged v)]]
      (is (= (assoc size :lengths [2 3]) (outcome f short long)) (str v))
      (is (= (assoc size :lengths [3 2]) (outcome f long short)) (str v)))
    (doseq [f [added dotted]]
      (is (= {:reason :size :arrays "[xs ys]" :lengths [2 3]} (outcome f short long)))
      (is (= {:reason :size :arrays "[xs ys]" :lengths [3 2]} (outcome f long short))))))

(deftest selected-methods-are-the-lowered-methods
  ;; At every call site the lowering's exact lookup finds the method the
  ;; checker selected.
  (doseq [[v] gated
          :let [{:keys [selected declined]} (stage/stage v {:dtype :double})]]
    (is (and (nil? declined) (seq selected)) (str v))
    (doseq [{:keys [op dtype conversion typed-impl implementation] :as site} selected
            :let [m (cond conversion (scalar-op/conversion-method conversion)
                          (scalar-op/comparison op) (scalar-op/comparison-method op dtype)
                          :else (scalar-op/method op dtype))]]
      (is (some? typed-impl) (pr-str v site))
      (is (identical? typed-impl (get-in m [:entry :typed-impl])) (pr-str v site))
      (is (= (str implementation "-impl") (str (:implementation-op m))) (pr-str v site)))))

(defn allocated-per-call
  "Bytes the calling thread allocates per warm call of `f`."
  [f args]
  (let [bean (ManagementFactory/getThreadMXBean)
        id (.getId (Thread/currentThread))
        bytes #(.getThreadAllocatedBytes ^com.sun.management.ThreadMXBean bean id)
        calls 2000]
    (dotimes [_ 20000] (apply f args))
    (let [args (object-array args)
          before (bytes)]
      (dotimes [_ calls] (.applyTo ^clojure.lang.IFn f (seq args)))
      (/ (double (- (bytes) before)) calls))))

(deftest no-boxing-in-the-loop
  ;; Per call: the boxed return value and the argument seq, independent of
  ;; the length. axpy allocates its result array (32,784 bytes at 4,096).
  ;; float-sum's two conversions are primitive code: 56 bytes, against 152
  ;; when each kept call boxed its result.
  (let [xs (double-array (w/values 4096 0)) ys (double-array (w/values 4096 1))
        floats #(float-array (map float (w/values % 0)))
        float-sum (:fn (jvm/compile-staged #'w/float-sum :dtype :double))
        sum (allocated-per-call (:fn (jvm/compile-staged #'par/sum :dtype :double)) [xs])
        axpy (allocated-per-call (:fn (jvm/compile-staged #'par/axpy :dtype :double)) [0.3 xs ys])
        [short long] (map #(allocated-per-call float-sum [(floats %)]) [1024 4096])]
    (println "allocated bytes per call: sum" sum "axpy" axpy "float-sum" short long)
    (is (< sum 128))
    (is (< 32784 axpy (+ 32784 256)))
    (is (< short 128))
    (is (< long 128))))

(defn- shape [{:keys [program fusion]}]
  (let [[_ {:keys [inputs values]} body] program]
    {:kinds (mapv #(first (nth % 3)) body)
     :arrays (vec (sort (remove (set inputs) (filter #(seq (:shape (values %))) (keys values)))))
     :reasons (mapv :reason (:decisions fusion))}))

(deftest slice-2-fusion-gate
  ;; map then reduce: one reduce, no array besides the inputs, and a
  ;; small constant per call (the boxed result and the argument seqs of
  ;; `applyTo`; 152 bytes measured, 24 for a direct call). The smallest
  ;; array it could allocate, 1,024 doubles, is 8,208 bytes. map then map:
  ;; one map whose result is the one array (32,784 bytes at 4,096 doubles).
  (let [chain (jvm/compile-staged #'w/chain)
        two-maps (jvm/compile-staged #'w/two-maps)
        args #(vector (double-array (w/values % 0)) (double-array (w/values % 1)))
        [short long] (map #(allocated-per-call (:fn chain) (args %)) [1024 4096])
        maps (allocated-per-call (:fn two-maps) (args 4096))]
    (println "allocated bytes per call: chain" short long "two-maps" maps)
    (is (= {:kinds '[reduce] :arrays [] :reasons [:no-producer :compose]} (shape chain)))
    (is (= {:kinds '[map] :arrays '[row1] :reasons [:no-producer :compose]} (shape two-maps)))
    (is (= '[reduce scalar] (:kinds (shape (jvm/compile-staged #'par/norm :dtype :double)))))
    (is (< short 256))
    (is (< long 256))
    (is (< 32784 maps (+ 32784 256)))))

(r/deftm shifted [xs :- (Array double)] :- (Array double)
  (broadcast [xs] (n/+ xs 2.0)))

(defn- redefine! [op]
  (binding [*ns* (the-ns 'raster.compiler.passes.loops-staged-test)]
    (eval (list 'r/deftm 'shifted '[xs :- (Array double)] :- '(Array double)
                (list 'broadcast '[xs] (list op 'xs 2.0))))))

(deftest stale-definitions-are-not-reused
  (let [xs (double-array [1.0 2.0])]
    (try
      (redefine! 'n/+)
      (is (= [3.0 4.0] (vec ((:fn (jvm/compile-staged #'shifted)) xs))))
      ;; A redefinition of the staged method is staged again and used.
      (redefine! 'n/*)
      (is (= [2.0 4.0] (vec ((:fn (jvm/compile-staged #'shifted)) xs))))
      (finally (redefine! 'n/+))))
  ;; A replaced operation Var: staging selects again and declines, because
  ;; the live root is no longer the registered dispatcher and nothing is
  ;; known of its value.
  (is (= :unknown-value (:declined (with-redefs-fn {#'n/to-double identity}
                             #(jvm/compile-staged #'par/sum :dtype :double))))))
