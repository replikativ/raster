(ns float-oracle
  (:require [raster.compiler.backend.jvm.float-test :as f]
            [raster.core :as r] [raster.numeric :as n])
  (:import [probe FloatOracle]
           [java.util Random]
           [java.lang.invoke MethodHandles]))

(r/deftm divide [a :- Float b :- Float] :- Float (n// a b))
(r/deftm choose [a :- Float b :- Float] :- Float (if (< a b) a b))
(defn bits [x] (Float/floatToIntBits x))
(defn check [v expected actual]
  (when-not (and (instance? Float actual) (= (bits expected) (bits actual)))
    (throw (ex-info "Float mismatch" {:op v :expected expected :actual actual}))))
(def rng (Random. 314159))
(defn fp [] (Float/intBitsToFloat (.nextInt rng)))
(def edges (mapv unchecked-float [0.0 -0.0 1.0 -1.0 Float/MIN_VALUE (- Float/MIN_VALUE)
                                  Float/MIN_NORMAL Float/MAX_VALUE (- Float/MAX_VALUE)
                                  ##Inf ##-Inf ##NaN]))
(let [cases (vec (concat (for [a edges b edges] [a b (float -0.0)])
                         (repeatedly 10000 #(vector (fp) (fp) (fp)))))]
  (doseq [[v oracle arity] [[#'f/affine #(FloatOracle/affine %1 %2 %3) 3]
                            [#'divide #(FloatOracle/div %1 %2) 2]
                            [#'choose #(FloatOracle/choose %1 %2) 2]]]
    (let [run (:run (f/inspect v))]
      (doseq [args cases]
        (let [xs (subvec args 0 arity) expected (apply oracle xs)]
          (check v expected (apply v xs))
          (check v expected (run xs))))
      (prn :passed (symbol v) (count cases)))))

(let [{:keys [method run typed-calls]} (f/inspect #'f/dot)
      reference (.getMethod FloatOracle "dot" (.getParameterTypes method))
      handles (mapv #(.unreflect (MethodHandles/publicLookup) %) [reference method])]
  (prn :dot typed-calls)
  (doseq [n [0 1 7 63 513 4096]]
    (dotimes [_ 16]
      (let [xs (float-array (repeatedly n fp)) ys (float-array (repeatedly n fp))
            a (fp) expected (FloatOracle/dot xs ys a)]
        (check :dot expected (f/dot xs ys a))
        (check :dot expected (run [xs ys a])))))
  (doseq [n [64 4096 65536 64]]
    (let [make #(float-array (repeatedly n (fn [] (- (.nextFloat rng) 0.5))))
          x (make) y (make) calls (max 128 (quot 8000000 n))
          expected (* calls (double (FloatOracle/dot x y (float 0))))
          sample (fn [h] (let [[sum ns bytes] (FloatOracle/batch h x y calls)]
                           (assert (== expected sum))
                           [(/ ns n) bytes]))]
      (doseq [h handles] (sample h) (sample h))
      (let [pairs (mapv (fn [i] (if (even? i) (mapv sample handles)
                                    (vec (reverse (mapv sample (reverse handles)))))) (range 7))]
        (prn :size n :java-raster-ns-per-element-and-bytes-per-call
             (mapv (fn [k] (mapv #(nth (sort %) 3) (apply map vector (map k pairs))))
                   [first second]))))))
(r/deftm sgd [weights :- (Array float) grad :- (Array float) rate :- Float] :- (Array float)
  (loop [i 0]
    (if (< i (alength weights))
      (do (aset weights i (n/- (aget weights i) (n/* rate (aget grad i))))
          (recur (inc i)))
      weights)))

(let [{:keys [run]} (f/inspect #'sgd)]
  (doseq [size [0 1 63 513 4096 65536]]
    (let [make #(float-array (repeatedly size (fn [] (- (.nextFloat rng) 0.5))))
          weights (make) grad (make) rate (float 0.03)
          ref (aclone weights) direct (aclone weights) emitted (aclone weights)]
      (dotimes [_ 8]
        (FloatOracle/sgd ref grad rate)
        (assert (identical? direct (sgd direct grad rate)))
        (assert (identical? emitted (run [emitted grad rate])))
        (assert (java.util.Arrays/equals ^floats ref ^floats direct))
        (assert (java.util.Arrays/equals ^floats ref ^floats emitted)))))
  (prn :sgd :passed))
(shutdown-agents)
