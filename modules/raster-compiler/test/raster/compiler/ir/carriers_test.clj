(ns raster.compiler.ir.carriers-test
  "Programs that mix :float and :double values. Only `convert` changes a carrier."
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as o]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.checkpoint :as cp]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.reverse :as r]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.workgroup :as wg]))

(defn- value [dtype shape] (assoc (o/tensor shape) :dtype dtype))
(def ^:private widen '{:from :float :to :double})
(def ^:private round '{:from :double :to :float})

(defn fold
  "A :float array widened and folded into a :double carry."
  [n]
  (list 'soac-program
        {:inputs '[x] :effects #{} :values {'x (value :float [n]) 's (value :double [])}
         :equations {'e {:effects #{} :aliases {}}}}
        [(list '= 'e '[s]
               (list 'reduce {:index 'i :extent n :order :left :identities [0.0]
                              :dtypes [:double] :accumulators '[a]} '[x] []
                     (list 'lambda '[a x]
                           (list 'region [(list 'let-value 'w :double (list 'convert widen 'x))]
                                 '[(raster.numeric/+ a (raster.numeric/* w w))]))))]
        '[s]))

(defn mixed
  "u = round(y*c) * x in float; s folds widened x*u in double; a right scan
  over float carries selects on a double flag; g widens the scan rows."
  [n]
  (list 'soac-program
        {:inputs '[x y c] :effects #{}
         :values {'x (value :float [n]) 'y (value :double [n]) 'c (value :double [])
                  'u (value :float [n]) 's (value :double []) 't (value :float [])
                  'h (value :float [n]) 'g (value :double [n])}
         :equations (zipmap '[e0 e1 e2 e3] (repeat {:effects #{} :aliases {}}))}
        [(list '= 'e0 '[u]
               (list 'map {:index 'i :extent n} '[x y] '[c]
                     (list 'lambda '[x y c]
                           (list 'region [(list 'let-value 'p :double '(raster.numeric/* y c))
                                          (list 'let-value 'q :float (list 'convert round 'p))]
                                 '[(raster.numeric/* q x)]))))
         (list '= 'e1 '[s]
               (list 'reduce {:index 'i :extent n :order :left :identities [0.25]
                              :dtypes [:double] :accumulators '[a]} '[x u] []
                     (list 'lambda '[a x u]
                           (list 'region [(list 'let-value 'w :double (list 'convert widen 'x))
                                          (list 'let-value 'z :double (list 'convert widen 'u))]
                                 '[(raster.numeric/+ a (raster.numeric/* w z))]))))
         (list '= 'e2 '[t h]
               (list 'scan {:index 'i :extent n :order :right :identities [(float 0.5)]
                            :dtypes [:float] :accumulators '[b]} '[u y] []
                     '(lambda [b u y]
                        (region [(let-value m :float (raster.numeric/* b u))]
                                [(select y m (raster.numeric/+ b u)) m]))))
         (list '= 'e3 '[g]
               (list 'map {:index 'i :extent n} '[h] []
                     (list 'lambda '[h] (list 'region [] [(list 'convert widen 'h)]))))]
        '[u s t h g]))

(defn- bits [xs] (mapv #(if (instance? Float %) (Float/floatToRawIntBits %) (Double/doubleToRawLongBits %))
                       (flatten xs)))
(defn- reason [p] (try (ir/validate! p) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest interpretation
  ;; 1e20 squared overflows float to infinity: the rounding is d2f, not a checked cast.
  (let [xs [(float 0.1) (float -3.0) (float 1e-3)]
        widened (reduce #(+ %1 (* (double %2) (double %2))) 0.0 xs)]
    (is (= [widened] (ir/interpret (fold 3) [xs])))
    (is (= [0.0] (ir/interpret (fold 0) [[]]))))
  (let [x [(float 0.1) (float 2.0) (float -1.5)] y [1e20 0.3 -0.7] c 1e20
        u (mapv #(unchecked-float (* (double (unchecked-float (* %2 c))) (double %1))) x y)
        [u' s t h g] (ir/interpret (mixed 3) [x y c])]
    (is (= (bits u) (bits u')))
    (is (= Float/POSITIVE_INFINITY (first u')))
    (is (instance? Double s))
    (is (every? #(instance? Float %) (conj h t)))
    (is (= (mapv double h) g))))

(deftest carrier-refusals
  (let [[tag facts [eq] outs] (fold 2)
        region (fn [f] (list tag facts [(apply list (assoc (vec eq) 3 (apply list (assoc (vec (nth eq 3)) 4 f))))] outs))
        body #(region (list 'lambda '[a x] (list 'region % '[(raster.numeric/+ a w)])))]
    (is (nil? (reason (fold 2))))
    (doseq [p [(region '(lambda [a x] (region [] [(raster.numeric/+ a x)])))
               (body [(list 'let-value 'w :double '(raster.numeric/* x 2.0))])
               (body [(list 'let-value 'w :double (list 'convert widen (float 1)))
                      (list 'let-value 'v :double (list 'raster.numeric/* 'w (float 2)))])
               (body [(list 'let-value 'w :double (list 'convert '{:from :double :to :double} 'a))])
               (body [(list 'let-value 'w :double (list 'convert widen 'a))])
               (body [(list 'let-value 'w :float (list 'convert widen 'x))])
               (body [(list 'let-value 'w :double (list 'convert '{:from :float :to :double :mode :exact} 'x))])
               (list tag (assoc-in facts [:values 's :dtype] :float) [eq] outs)
               (let [[tag facts body outs] (mixed 2)] (list tag (assoc-in facts [:values 'g :dtype] :float) body outs))
               (list tag facts [(apply list (assoc (vec eq) 3 (apply list (assoc-in (vec (nth eq 3)) [1 :identities] [(float 0)]))))] outs)]]
      (is (= :carrier (reason p)) (pr-str p)))))

(defn- dot [xs ys] (reduce + 0.0 (map #(* (double %1) (double %2)) (flatten xs) (flatten ys))))
(defn- shift
  "Perturb each input in its own carrier. The fixture's float inputs and
  directions make x + h*v exact in float."
  [args dir h]
  (letfn [(add [x v] (cond (vector? x) (mapv add x v)
                           (instance? Float x) (float (+ (double x) (* h (double v))))
                           :else (+ x (* h v))))]
    (mapv add args dir)))

(deftest forward-and-reverse
  (doseq [n [0 1 2 7]]
    (let [p (mixed n)
          x (mapv #(float (- (* 0.125 (mod (* 5 %) 13)) 0.75)) (range n))
          y (mapv #(+ 0.3 (Math/sin (* 0.7 %))) (range n))
          args [x y 1.25]
          dir [(mapv #(float (- (mod % 3) 1)) (range n)) (mapv #(Math/cos %) (range n)) -0.5]
          seeds [(mapv #(float (- 1.0 (* 0.25 %))) (range n)) 0.75 (float -1.5)
                 (mapv #(float (* 0.5 %)) (range n)) (mapv #(- 0.5 %) (range n))]
          h (/ 1.0 4096)
          jvp (drop 5 (ir/interpret (f/jvp p) (into args dir)))
          pull (drop 5 (ir/interpret (r/vjp p) (into args seeds)))
          fd (map (fn [a b] (if (vector? a) (mapv #(/ (- %1 %2) (* 2 h)) a b) (/ (- a b) (* 2 h))))
                  (map (partial mapv double) (map #(if (vector? %) % [%]) (ir/interpret p (shift args dir h))))
                  (map (partial mapv double) (map #(if (vector? %) % [%]) (ir/interpret p (shift args dir (- h))))))]
      ;; Tangents and cotangents have the carrier of their primals.
      (is (= (map class (flatten (take 5 (ir/interpret p args)))) (map class (flatten jvp))))
      (is (= (map class (flatten args)) (map class (flatten pull))))
      (doseq [[a b] (map vector (flatten jvp) (flatten fd))]
        (is (< (abs (- a b)) (* 1e-3 (max 1.0 (abs b)))) (pr-str n a b)))
      (is (< (abs (- (dot jvp seeds) (dot dir pull))) (* 1e-4 (max 1.0 (abs (dot dir pull)))))))))

(deftest fusion-and-planners
  (let [p (mixed 5)
        args [(mapv float [0.5 -1.0 2.0 0.25 1.5]) [0.3 -0.2 0.9 1.1 -0.4] 0.7]
        {:keys [program decisions]} (fusion/inspect p)]
    ;; The map widening the scan rows joins the float scan.
    (is (= :compose (:reason (last decisions))))
    (is (= [:float :double] (mapv #(:dtype ((:values (second program)) %)) '[h g])))
    (is (= (bits (ir/interpret p args)) (bits (ir/interpret program args))))
    (let [seeds [(mapv float (range 5)) 1.0 (float 1) (mapv float (range 5)) (mapv double (range 5))]]
      (is (= (bits (ir/interpret (r/vjp p) (into args seeds)))
             (bits (ir/interpret (fusion/fuse (r/vjp p)) (into args seeds)))))))
  ;; Workgroup trees are FP64: a float input or a conversion inside a region is refused.
  (is (= :domain (:reason (wg/plan (fold 4) :reassociate 4))))
  (let [[tag facts [eq] outs] (fold 4)
        lambda (list 'lambda '[a x]
                     (list 'region [(list 'let-value 'q :float (list 'convert round 'x))
                                    (list 'let-value 'w :double (list 'convert widen 'q))]
                           '[(raster.numeric/+ a w)]))
        p (list tag (assoc-in facts [:values 'x :dtype] :double)
                [(apply list (assoc (vec eq) 3 (apply list (assoc (vec (nth eq 3)) 4 lambda))))] outs)]
    (is (= :mixed-carrier (:reason (wg/plan p :reassociate 4)))))
  ;; A checkpoint holds the double carry (8 bytes), a block the float rows (4 each).
  (let [n 64
        p (list 'soac-program
                {:inputs '[x] :effects #{} :equations (zipmap '[e0 e1] (repeat {:effects #{} :aliases {}}))
                 :values {'x (value :float [n]) 'e (value :double []) 'r (value :float [n]) 'k (value :float [])}}
                [(list '= 'e0 '[e r]
                       (list 'scan {:index 'i :extent n :order :left :identities [1.0] :dtypes [:double]
                                    :accumulators '[a]} '[x] []
                             (list 'lambda '[a x]
                                   (list 'region [(list 'let-value 'w :double (list 'convert widen 'x))
                                                  (list 'let-value 'b :double '(raster.numeric/* a w))]
                                         ['b (list 'convert round 'b)]))))
                 (list '= 'e1 '[k]
                       (list 'scan {:index 'i :extent n :order :right :identities [(float 0)] :dtypes [:float]
                                    :accumulators '[c]} '[r] []
                             '(lambda [c r] (region [] [(raster.numeric/+ c r)]))))]
                '[e k])
        {:keys [kind block checkpoints array-bytes full-bytes]} (cp/plan p 4096)]
    (is (= :segmented kind))
    (is (= (* n 4) full-bytes))
    (is (= (+ (* 8 checkpoints) (* 4 block)) array-bytes))))

(defn- with-lambda [[tag facts [eq] outs] l]
  (list tag facts [(apply list (assoc (vec eq) 3 (apply list (assoc (vec (nth eq 3)) 4 l))))] outs))

(defn- with-identity [[tag facts [eq] outs] x]
  (list tag facts [(apply list (assoc (vec eq) 3 (apply list (assoc-in (vec (nth eq 3)) [1 :identities] [x]))))] outs))

(deftest literal-refusals
  ;; The lowering embeds a literal as a number and the bytecode writes the
  ;; carrier's canonical NaN, so only that NaN is a literal.
  (let [nan (Double/longBitsToDouble (unchecked-long 0x7ff8000000000abc))
        negative (Double/longBitsToDouble (unchecked-long 0xfff8000000000000))
        nanf (Float/intBitsToFloat (unchecked-int 0x7fc00abc))
        region #(with-lambda (fold 2) (list 'lambda '[a x] (list 'region % '[a])))]
    (is (nil? (reason (with-identity (fold 2) ##NaN))))
    (is (nil? (reason (region [(list 'let-value 'w :float (list 'raster.numeric/* 'x (float ##NaN)))]))))
    (doseq [p [(with-identity (fold 2) nan)
               (with-identity (fold 2) negative)
               (region [(list 'let-value 'w :double (list 'raster.numeric/+ 'a nan))])
               (region [(list 'let-value 'w :float (list 'raster.numeric/* 'x nanf))])
               (region [(list 'let-value 'w :double (list 'select nanf 'a 'a))])]]
      (is (= :carrier (reason p)) (pr-str p)))))

(deftest result-carrier-refusals
  ;; `round` of a double is a long, which no double row holds. It is refused
  ;; before a pass can remove the equation, also where nothing reads it.
  (is (= {:declined :operation-dtype :at '[m0 raster.math/round]}
         (try (ir/validate! (o/maps 'x 1 '[x] '(raster.math/round a) 'a))
              (catch clojure.lang.ExceptionInfo e (ex-data e))))))

(deftest name-refusals
  ;; Bound names are simple symbols; a qualified one names a Var.
  (let [symbolic (let [[tag facts body outs] (walk/postwalk-replace {2 'n} (fold 2))]
                   (list tag (assoc facts :sizes '[n]) body outs))]
    (is (nil? (reason symbolic)))
    (doseq [[from to] '{x p/x s p/s e p/e a p/a w p/w i p/i n p/n}]
      (is (= :name (reason (walk/postwalk-replace {from to} symbolic))) (str from)))))

(deftest nullary-operation-refusal
  (with-redefs [scalar-op/operation (fn [op] (when (= op 'raster.numeric/+) {:op op :key :add :arity 0}))]
    (is (= :arity (reason (with-lambda (fold 2) '(lambda [a x] (region [] [(raster.numeric/+)]))))))))

(defn- chosen
  "z = x < y ? c : 2 over double x and y and a float c, with `flag` as the flag."
  [n flag]
  (list 'soac-program
        {:inputs '[x y c] :effects #{}
         :values {'x (value :double [n]) 'y (value :double [n]) 'c (value :float []) 'z (value :float [n])}
         :equations {'e {:effects #{} :aliases {}}}}
        [(list '= 'e '[z] (list 'map {:index 'i :extent n} '[x y] '[c]
                                (list 'lambda '[x y c] (list 'region [] [(list 'select flag 'c (float 2.0))]))))]
        '[z]))

(deftest a-comparison-has-the-carrier-of-its-operands
  (let [p (chosen 4 '(raster.numeric/< x y))
        args [[1.0 2.0 ##NaN 1e300] [2.0 1.0 0.0 1e301] (float 0.5)]
        z (mapv float [0.5 2.0 2.0 0.5])]
    (is (= [z] (ir/interpret p args) (ir/interpret (fusion/fuse p) args)))
    ;; No derivative passes through the flag.
    (is (= [z [0.0 0.0 0.0 0.0] [0.0 0.0 0.0 0.0] (float 4.0)]
           (ir/interpret (r/vjp p) (conj args (mapv float [1 1 1 3])))))
    (is (= [z (mapv float [3 0 0 3])]
           (ir/interpret (f/jvp p) (into args [[1.0 1.0 1.0 1.0] [1.0 1.0 1.0 1.0] (float 3.0)])))))
  (is (= :carrier (reason (chosen 4 '(raster.numeric/< x c)))))
  (is (= :carrier (reason (chosen 4 (list 'raster.numeric/< 'x (float 1.0))))))
  (is (= :arity (reason (chosen 4 '(raster.numeric/< x)))))
  (is (= :unbound (reason (chosen 4 '(raster.numeric/< x q)))))
  ;; A comparison is a flag, not a value.
  (is (= :operation (reason (chosen 4 '(raster.numeric/+ c (raster.numeric/< c c))))))
  (let [[tag facts [[eq id results [kind attrs arrays captures]]] outs] (fold 4)
        positive '(lambda [a x] (region [] [(raster.numeric/+ a (select (raster.numeric/< 0.0 x) x 0.0))]))
        p (list tag (assoc-in facts [:values 'x :dtype] :double)
                [(list eq id results (list kind attrs arrays captures positive))] outs)]
    (is (= [4.0] (ir/interpret p [[1.0 -2.0 ##NaN 3.0]])))
    (is (= :conditional (:reason (wg/plan p :reassociate 4))))))
