(ns raster.compiler.passes.stage-test
  (:require [clojure.test :refer [are deftest is]]
            [raster.core :as r :refer [broadcast reduce!]]
            [raster.arrays :as arrays]
            [raster.math :as m]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as fw]
            [raster.compiler.passes.reverse :as rev]
            [raster.compiler.passes.stage :as s]
            [raster.compiler.passes.stage-workloads :as w]))

(r/deftm ratio [xs :- (Array double) ys :- (Array double)] :- Double
  (let [zs (broadcast [xs ys] (n// (n/- xs ys) ys))]
    (reduce! [a 1.0] [zs] (n/- (n// a 2.0) zs))))
(r/deftm apart [xs :- (Array double) ys :- (Array double)] :- Double
  (let [a (reduce! [s 0.0] [xs] (n/+ s xs))]
    (reduce! [t a] [ys] (n/* t ys))))
(r/deftm modded [xs :- (Array double)] :- (Array double)
  (broadcast [xs] (n/mod xs xs)))
(r/deftm discarded-mod [xs :- (Array double)] :- Double
  (let [unused (broadcast [xs] (n/mod xs xs))]
    (reduce! [a 0.0] [xs] (n/+ a xs))))
(r/deftm mixed [xs :- (Array float)] :- Double
  (reduce! [a 0.0] [xs] (n/+ a (double xs))))
(r/deftm implicit [xs :- (Array float) y :- Double] :- Double
  (reduce! [a y] [xs] (n/+ a xs)))
(r/deftm from-long [xs :- (Array double)] :- Double
  (n/+ (reduce! [a 0.0] [xs] (n/+ a xs)) (n/to-double 3)))
(r/deftm host-root [xs :- (Array double)] :- Double
  (Math/sqrt (reduce! [a 0.0] [xs] (n/+ a xs))))

(r/deftm widen [xs :- (Array float)] :- (Array double)
  (broadcast [xs] (n/to-double xs)))
(r/deftm narrow [xs :- (Array double)] :- (Array float)
  (broadcast [xs] (n/to-float xs)))
(r/deftm widened-seed [xs :- (Array float)] :- Double
  (reduce! [a 0.0] [xs] (n/+ a (n/to-double xs))))
(r/deftm rounded [x :- Double] :- Float
  (n/to-float x))
(r/deftm rounded-sum [xs :- (Array double)] :- Float
  (rounded (reduce! [a 0.0] [xs] (n/+ a xs))))

(def ^:private stage s/stage)
(defn- reason [thunk]
  (try (thunk) nil (catch clojure.lang.ExceptionInfo e (select-keys (ex-data e) [:declined :at]))))
(defn- bits [xs] (mapv #(Double/doubleToRawLongBits %) (flatten xs)))
(defn- lazy
  "The lazy JIT result of calling the deftm on double arrays."
  [v args]
  (let [y (apply v (map #(if (vector? %) (double-array %) %) args))]
    [(if (double? y) y (vec y))]))

(deftest subtraction-and-division
  ;; One staging serves every length.
  (let [{:keys [program guard!]} (stage #'ratio)]
    (guard!)
    (is (= '[n0] (ir/sizes program)))
    (is (= '#{raster.numeric/- raster.numeric//}
           (set (keep #(when (and (seq? %) (qualified-symbol? (first %))) (first %))
                      (tree-seq coll? seq (nth program 2))))))
    (doseq [k [1 3 17]
            :let [args [(w/values k 0) (mapv #(+ 2.0 %) (w/values k 3))]]]
      (is (= (bits (lazy #'ratio args)) (bits (ir/interpret program args)))))))

(deftest shared-size
  (let [{:keys [program]} (stage #'w/chain)
        x [1.0 -2.0 0.5] y [0.0 1.0 0.5] g [2.0 -2.0 2.0]]
    (is (= '[n0] (ir/sizes program)))
    (is (= '{n0 2} (ir/infer-sizes program [[1.0 2.0] [3.0 4.0]])))
    (is (= {:declined :size :at 'n0} (reason #(ir/infer-sizes program [[1.0 2.0] [3.0]]))))
    (is (= {:declined :size :at 'n0} (reason #(ir/interpret program [[1.0] []]))))
    ;; AD passes accept the symbolic program.
    (is (= [3.0 g g] (ir/interpret (rev/vjp program) [x y 1.0])))
    (is (= [3.0 4.0] (ir/interpret (fw/jvp program) [x y [1.0 1.0 1.0] [1.0 1.0 1.0]])))))

(deftest independent-sizes
  (let [{:keys [program]} (stage #'apart)]
    (is (= '[n0 n1] (ir/sizes program)))
    (doseq [[i j] [[0 3] [2 5] [4 1]]
            :let [args [(w/values i 0) (w/values j 2)]]]
      (is (= {'n0 i 'n1 j} (ir/infer-sizes program args)))
      (is (= (bits (lazy #'apart args)) (bits (ir/interpret program args)))))))

(r/deftm contracted [a :- (Array float) out :- (Array float)] :- (Array float)
  (par/contract out [[i 2]] [[j 2]] (n/* 0.5 (arrays/aget a (+ (* 2 i) j)))))
(r/deftm diffused [out :- (Array float) u :- (Array float)] :- (Array float)
  (r/stencil! [out u] :radius 1 (n/- (arrays/aget u (inc i)) (arrays/aget u i))))
(r/deftm reduced-rows [out :- (Array float) a :- (Array float)] :- Void
  (par/product-reduce! [out] [[s 0.0 :float]] [[j 2]] i 2 [] [(arrays/aget a (+ (* 2 j) i))] [[l r]] [] [(n/+ l r)] {}))
(r/deftm normalized-rows [out :- (Array float) a :- (Array float)] :- Void
  (par/segmented-fold-map! [out] [[j 2]] i 2 [[s 0.0 :float 2 (n/+ s (arrays/aget a (+ (* 2 j) i)))]]
                           [(n// (arrays/aget a (+ (* 2 j) i)) s)]))
(r/deftm fused-map [xs :- (Array float) ys :- (Array float)] :- (Array float)
  (broadcast [xs ys] (r/muladd (n/+ ys (n/* 0.5 xs)))))

(deftest forms-of-later-slices-decline-by-name
  (are [v op] (= op (:op (stage v)))
    #'contracted 'raster.par/contract
    #'diffused 'raster.core/stencil!
    #'reduced-rows 'raster.par/product-reduce!
    #'normalized-rows 'raster.par/segmented-fold-map!
    #'fused-map 'raster.core/muladd))

(deftest declines-are-data
  (is (= {:declined :operation :op 'raster.numeric/mod
          :tags '[double double] :return-tag 'double}
         (stage #'modded)))
  ;; A discarded initializer is still an equation of the program.
  (is (= :operation (:declined (stage #'discarded-mod))))
  ;; A cast of clojure.core is a call of a host member, which no equation makes.
  (is (= {:declined :operation :op "public static double clojure.lang.RT.doubleCast(float)"}
         (select-keys (stage #'mixed) [:declined :op])))
  ;; An implicit mixed operation of a double value selects the [double
  ;; float] method of +. It is not homogeneous, so it is never silently
  ;; converted. (A literal seed takes the element carrier instead.)
  (is (= {:declined :operation :op 'raster.numeric/+ :tags '[double float] :return-tag 'double}
         (stage #'implicit)))
  (let [v (r/resolve-deftm-var #'w/chain)
        {:keys [guard!]} (stage #'w/chain)]
    (is (= {:declined :stale-source} (with-redefs-fn {v identity} #(s/stage v))))
    (is (= :stale-source (:declined (with-redefs-fn {v identity} #(reason guard!)))))))

(deftest workloads
  ;; The C1 slice-1 gate set. A workload outside the fragment records its reason.
  ;; dot-product keeps host arithmetic: in raster.numeric the lazy JIT runs it
  ;; about 20% slower (C1 1.3e).
  (let [declined {#'par/dot-product {:declined :operation :op "public static double clojure.lang.Numbers.multiply(double,double)"}
                  #'par/cumsum {:declined :operation :op "public static double clojure.lang.Numbers.add(double,double)"}}]
    (doseq [{v :var args :args} w/workloads
            :let [{:keys [program guard!] :as staged} (stage v {:dtype :double})]]
      (if-let [expected (declined v)]
        (is (= expected (select-keys staged [:declined :op])) (str v))
        (do (guard!)
            (doseq [k [0 1 17]
                    :let [xs (args k)]]
              (is (= (bits (lazy v xs)) (bits (ir/interpret program xs))) (str v " " k))))))))

(deftest parametric-methods
  ;; An (All [T]) method is staged at a specialization. The backing Var
  ;; and the generic Var with a dtype give the same program.
  (let [generic (stage #'par/axpy {:dtype :double})
        backing (stage (r/resolve-deftm-var #'par/axpy {:dtype :double}))]
    (is (= '[n1] (ir/sizes (:program generic))))
    (is (= (:program generic) (:program backing))))
  ;; At float the bare 0.0 seed of sum takes the element carrier: a float
  ;; fold, as the lazy JIT's. dot-product keeps host arithmetic.
  (let [{:keys [program guard!]} (stage #'par/sum {:dtype :float})]
    (guard!)
    (doseq [k [0 1 17] :let [xs (mapv float (w/values k 0))]]
      (is (= (bits (lazy #'par/sum [(float-array xs)])) (bits (ir/interpret program [xs]))) (str k))))
  (is (= {:declined :static-signature :method "clojure.lang.Numbers/multiply" :operands '[float float]}
         (select-keys (stage #'par/dot-product {:dtype :float}) [:declined :method :operands]))))

(defn- raw-bits [xs]
  (mapv #(if (instance? Float %) [:f (Float/floatToRawIntBits %)] [:d (Double/doubleToRawLongBits %)])
        (flatten xs)))
(def ^:private float-specials (mapv unchecked-float [##NaN -0.0 0.0 ##Inf ##-Inf 1.25 -2.5]))

(deftest float-specialization
  ;; A derived specialization carries its template's lineage with T
  ;; substituted, so the checker types the float instance.
  (let [{:keys [program guard!]} (stage #'par/axpy {:dtype :float})
        special (fn [k off] (mapv #(float-specials (mod (+ off (* 3 %)) (count float-specials))) (range k)))
        finite (fn [k off] (mapv float (w/values k off)))]
    (guard!)
    (is (every? #{:float} (map :dtype (vals (:values (second program))))))
    (doseq [values [finite special] k [0 1 17]
            :let [alpha (float 0.3) xs (values k 0) ys (values k 1)
                  [out] (ir/interpret program [alpha xs ys])]]
      (is (every? #(instance? Float %) out))
      (is (= (raw-bits (vec (par/axpy alpha (float-array xs) (float-array ys)))) (raw-bits out))
          (str k " " xs " " ys)))))

(def ^:private local-axpy-source
  '(raster.core/deftm local-axpy
     (All [T] [alpha :- T, x :- (Array T), y :- (Array T)] :- (Array T)
          (raster.core/broadcast [x y] (raster.numeric/+ y (raster.numeric/* alpha x))))))
(eval local-axpy-source)

(deftest redefined-template-is-stale
  ;; Redefining the generic source rebuilds its float specialization.
  (let [{:keys [guard!]} (stage #'local-axpy {:dtype :float})]
    (guard!)
    (binding [*ns* (the-ns 'raster.compiler.passes.stage-test)] (eval local-axpy-source))
    (is (= {:declined :stale-source} (reason guard!)))
    (is (nil? (:declined (stage #'local-axpy {:dtype :float}))))))

(defn- heads [program]
  (set (keep #(when (seq? %) (first %)) (tree-seq coll? seq (nth program 2)))))

(deftest conversions
  ;; raster.numeric/to-float rounds like d2f; out of range it is infinite.
  (is (= Float/POSITIVE_INFINITY (n/to-float 1e40)))
  (is (= [:double :float nil] (mapv scalar-op/conversion '[raster.numeric/to-double raster.numeric/to-float
                                                           raster.numeric/+])))
  (is (nil? (scalar-op/operation 'raster.numeric/to-double)))
  ;; float -> double and double -> float, from source. The seed, a conversion
  ;; of a number, is that number.
  (let [{:keys [program guard!]} (stage #'w/float-sum)]
    (guard!)
    (is (= program (ir/validate! program)))
    (is (= '[:float :double] (mapv #(:dtype ((:values (second program)) (first (nth % 2)))) (nth program 2))))
    (is (contains? (heads program) 'convert))
    (doseq [k [0 1 17] :let [xs (mapv float (w/values k 0))]]
      (is (= (bits [(w/float-sum (float-array xs))]) (bits (ir/interpret program [xs]))) (str k))))
  (let [{:keys [program]} (stage #'w/narrowed-sum)]
    (doseq [xs [[] [0.3] (w/values 17 0) [3e38 3e38]]
            :let [[z] (ir/interpret program [xs])]]
      (is (instance? Float z))
      (is (= (bits [(w/narrowed-sum (double-array xs))]) (bits [z]))))
    (is (= [Float/POSITIVE_INFINITY] (ir/interpret program [[3e38 3e38]]))))
  ;; A conversion to its own carrier is its operand: one equation, guard kept.
  (let [{:keys [program guard!]} (stage #'par/sum {:dtype :double})]
    (is (= 1 (count (nth program 2))))
    (is (not (contains? (heads program) 'convert)))
    (is (= :stale (:declined (with-redefs-fn {#'n/to-double identity} #(reason guard!))))))
  ;; A whole number becomes a floating one in an equation of its own.
  (is (contains? (heads (:program (stage #'from-long))) 'convert))
  (is (= {:declined :array-expression :op :host-call} (select-keys (stage #'host-root) [:declined :op])))
  ;; A conversion is not a region operation: written inside a region, it is refused.
  (is (= {:declined :operation :at '[e raster.numeric/to-double]}
         (reason #(ir/validate!
                   (list 'soac-program
                         {:inputs '[x] :effects #{} :equations '{e {:effects #{} :aliases {}}}
                          :values {'x {:kind :tensor :shape [2] :dtype :float :effects #{} :representation {:kind :plain}}
                                   'y {:kind :tensor :shape [2] :dtype :double :effects #{} :representation {:kind :plain}}}}
                         '[(= e [y] (map {:axes [[i 2]]} [[x [i]]]
                                         (lambda [x] (region [] [(raster.numeric/to-double x)]))))]
                         '[y]))))))

(deftest mixed-derivatives
  ;; The staged float fold converted to double. Inputs are multiples of 1/8 and
  ;; directions are -1, 0, 1, so x + h*v is exact in float.
  (let [{:keys [program]} (stage #'w/float-sum)
        xs (mapv #(float (- (* 0.125 (mod (* 5 %) 13)) 0.75)) (range 7))
        dir (mapv #(float (- (mod % 3) 1)) (range 7))
        h (/ 1.0 4096)
        f #(first (ir/interpret program [(mapv (fn [x v] (float (+ (double x) (* % (double v))))) xs dir)]))
        fd (/ (- (f h) (f (- h))) (* 2 h))
        [y dy] (ir/interpret (fw/jvp program) [xs dir])
        [y' g] (ir/interpret (rev/vjp program) [xs 1.0])]
    (is (= (f 0) y y'))
    (is (instance? Double dy))
    (is (every? #(instance? Float %) g))
    (is (< (abs (- dy fd)) (* 1e-3 (max 1.0 (abs fd)))))
    (is (< (abs (- dy (reduce + (map #(* (double %1) (double %2)) dir g)))) 1e-4))))

(defn- agrees
  "Whether the staged program, compiled, and the lazy JIT return `expected`, a
  number or an array, in class and bits."
  [v dtype expected & args]
  (let [{f :fn :as compiled} (jvm/compile-staged v :dtype dtype)
        seen (fn [y] [(class y) (raw-bits [(if (number? y) y (vec y))])])]
    (is (some? f) (str v " " (dissoc compiled :fn)))
    (when f (is (= (seen expected) (seen (apply v args)) (seen (apply f args))) (str v " " dtype)))))

(deftest a-map-has-the-carrier-of-its-body
  (doseq [xs [[] [0.5] (w/values 17 0) [3e38 1e39]]]
    (agrees #'widen nil (double-array (map unchecked-float xs)) (float-array (map unchecked-float xs)))
    (agrees #'narrow nil (float-array (map unchecked-float xs)) (double-array xs))))

(deftest a-literal-seed-of-another-carrier
  ;; The seed takes the carrier of the update: the fold is in double.
  (let [xs (mapv float (w/values 17 0))]
    (agrees #'widened-seed nil (reduce #(+ %1 (double %2)) 0.0 xs) (float-array xs))))

(r/deftm index-map (All [T] [xs :- (Array T) ys :- (Array T)] :- (Array T)
                     (let [zs (broadcast [xs ys] (n/- xs ys))]
                       (par/map [i (arrays/alength xs)] (n/+ (arrays/aget zs i) (n/* 0.1 (arrays/aget ys i)))))))
(r/deftm index-fold (All [T] [xs :- (Array T)] :- T
                      (let [n (arrays/alength xs)]
                        (par/reduce acc 0.0 i n (n/+ acc (n/* (arrays/aget xs i) (arrays/aget xs i)))))))
(r/deftm index-shift (All [T] [xs :- (Array T)] :- (Array T)
                       (par/map [i (arrays/alength xs)] (arrays/aget xs (inc i)))))
(r/deftm index-part (All [T] [xs :- (Array T) ys :- (Array T)] :- (Array T)
                      (par/map [i (arrays/alength xs)] (arrays/aget ys i))))

(deftest index-forms-over-whole-arrays
  (doseq [xs [[] [1.0 2.5]]] (agrees #'from-long nil (from-long (double-array xs)) (double-array xs)))
  (doseq [d [:float :double] k [0 1 17]
          :let [array (fn [off] (let [xs (w/values k off)] (if (= :float d) (float-array xs) (double-array xs))))
                [xs ys] [(array 0) (array 3)]
                round (if (= :float d) unchecked-float double)
                tenth (round 0.1)
                fold (reduce (fn [a x] (round (+ a (round (* x x))))) (round 0.0) xs)
                mapped (map (fn [x y] (round (+ (round (- x y)) (round (* tenth y))))) xs ys)]]
    (agrees #'index-fold d fold xs)
    (agrees #'index-map d (if (= :float d) (float-array mapped) (double-array mapped)) xs ys))
  ;; The place of each read has to exist.
  (is (= {:declined :range :form '(arrays/aget xs (inc i))} (stage #'index-shift {:dtype :float})))
  ;; Another array may be longer. The program says for which lengths it is.
  (is (= '[[<= n0 n1]] (:assumed (:call (stage #'index-part {:dtype :float})))))
  (doseq [k [3 5]] (agrees #'index-part :float (float-array [0 1 2]) (float-array 3) (float-array (range k)))))

(deftest conversion-admission
  ;; A conversion site is admitted only for the one generic function that
  ;; declares its target, the one the lowering calls.
  (let [registry @#'descriptor/descriptor-registry
        before @registry]
    (is (nil? (:declined (stage #'rounded-sum))))
    (try
      (descriptor/register-op-descriptor! `rounded {:conversion :float})
      (is (nil? (scalar-op/converter :float)))
      (is (= {:declined :conversion :op `rounded :tags '[double] :return-tag 'float}
             (stage #'rounded-sum)))
      (is (= :conversion (:declined (stage #'w/narrowed-sum))))
      (finally (reset! registry before))))
  (is (= 'raster.numeric/to-float (scalar-op/converter :float)))
  (is (nil? (:declined (stage #'w/narrowed-sum)))))

(r/deftm hinge (All [T] [x :- T] :- T (if (n/> x 1.0) (if (n/pos? (n/- x 2.0)) (n/- x) (n/* 2.0 x)) (m/exp x))))
(r/deftm hinged (All [T] [xs :- (Array T) y :- T] :- (Array T)
                  (let [z (if (n/zero? y) 1.0 (hinge y))]
                    (broadcast [xs] (n/+ (hinge xs) z)))))
(r/deftm small? [x :- Double] :- Boolean (n/< x 0.5))
(r/deftm flagged [xs :- (Array double)] :- (Array double)
  (broadcast [xs] (if (small? xs) (if (n/neg? xs) -1.0 0.0) xs)))
(r/deftm centered (All [T] [xs :- (Array T) scale :- T] :- (Array T)
                    (let [top (reduce! [m (n/neg-inf-val 0.0)] [xs] (n/max m xs))]
                      (broadcast [xs] (n/* scale (n/- xs top))))))
(r/deftm centered-twice (All [T] [xs :- (Array T)] :- T
                          (let [once (centered xs 2.0)
                                twice (centered once (reduce! [m 1.0] [xs] (n/min m xs)))]
                            (reduce! [a 0.0] [twice] (n/+ a twice)))))

(deftest conditionals-are-selects
  (doseq [d [:float :double] y [0.0 -0.0 0.5 1.5 3.0 ##NaN]
          :let [round (if (= :float d) unchecked-float double)
                array (if (= :float d) float-array double-array)
                xs (map round [0.25 -1.0 1.0 1.5 2.0 2.5 ##Inf ##-Inf ##NaN -0.0])
                hinge (fn [x] (cond (not (> x 1.0)) (round (Math/exp x)) (> x 2.0) (- x) :else (* 2 x)))
                z (if (== 0.0 y) (round 1.0) (hinge (round y)))]]
    (agrees #'hinged d (array (map #(round (+ (hinge %) z)) xs)) (array xs) (round y)))
  ;; A method that gives a comparison is a flag too.
  (agrees #'flagged nil (double-array [-1.0 0.0 0.5 ##NaN]) (double-array [-3.0 0.25 0.5 ##NaN])))

(deftest calls-of-methods
  (doseq [d [:float :double]
          :let [round (if (= :float d) unchecked-float double)
                array (if (= :float d) float-array double-array)
                xs (map round [0.5 -1.25 3.0 2.0])
                center (fn [xs scale] (let [top (reduce max xs)] (map #(round (* scale (- % top))) xs)))
                sum (reduce #(round (+ %1 %2)) (center (center xs 2.0) -1.25))]]
    (agrees #'centered-twice d (round sum) (array xs)))
  (let [{:keys [program]} (stage #'centered-twice {:dtype :float})]
    ;; The infinity is the seed of the fold, no value of its own.
    (is (= '[reduce map reduce reduce map reduce] (mapv #(first (nth % 3)) (nth program 2))))
    (is (= [Float/NEGATIVE_INFINITY] (:identities (second (nth (first (nth program 2)) 3)))))))

(r/deftm countdown [xs :- (Array double) x :- Double] :- Double
  (if (n/> x 0.0) (countdown xs (n/- x 1.0)) x))
(r/deftm down [x :- Double] :- Double (if (n/> x 0.0) (down (n/- x 1.0)) x))
(r/deftm downs [xs :- (Array double)] :- (Array double) (broadcast [xs] (down xs)))
(r/deftm ^:no-inline opaque [xs :- (Array double)] :- (Array double) (broadcast [xs] (n/* xs xs)))
(r/deftm opaque-sum [xs :- (Array double)] :- Double
  (let [ys (opaque xs)] (reduce! [a 0.0] [ys] (n/+ a ys))))
(r/deftm outer-mod [xs :- (Array double)] :- (Array double) (modded xs))

(deftest calls-that-decline
  (is (= {:declined :recursion :op `down :tags '[double] :in [`down]} (stage #'downs)))
  (is (= {:declined :no-inline :op `opaque :tags '[doubles]} (stage #'opaque-sum)))
  (is (= {:declined :operation :op 'raster.numeric/mod :tags '[double double] :return-tag 'double :in [`modded]}
         (stage #'outer-mod)))
  ;; A call of an array method inside a conditional has no equation of its own.
  (is (some? (:declined (stage #'countdown)))))

(deftest a-spelling-is-the-operation
  ;; `scalar-op/spelling` asserts what a call means. NaNs are one value.
  (doseq [[op n] [['raster.numeric/- 1] ['raster.numeric/zero? 1] ['raster.numeric/pos? 1] ['raster.numeric/neg? 1]]
          literal [double unchecked-float] x [0.0 -0.0 1.5 -1.5 ##NaN ##Inf ##-Inf 1e-45]
          :let [x (literal x) [spelled & args] (scalar-op/spelling op n)
                value (fn [y] (if (number? y) (Double/doubleToLongBits y) y))]]
    (is (= (value ((find-var op) x)) (value (apply (find-var spelled) (map #(if (= 'x %) x (literal %)) args)))) (pr-str op x)))
  (is (nil? (scalar-op/spelling 'raster.numeric/- 2))))
