(ns raster.compiler.passes.reverse-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.reverse :as r]
            [raster.compiler.passes.transpose :as transpose]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]))

(defn recurrence [n order]
  ;; Repeated array, duplicated scalar result, dynamic initial state,
  ;; observable intermediate and simultaneous cross-carry dependency.
  (let [scalar (fixture/tensor []) array (fixture/tensor [n])]
    (list 'soac-program
          {:inputs '[r0 start unused] :effects #{}
           :values {'r0 array 'start scalar 'unused array 'u scalar 'v scalar 'z array}
           :equations {'step {:effects #{} :aliases {}}}}
          [(list '= 'step '[u v z]
                 (list 'scan {:axes [] :over [['i n]] :order order :identities '[start 0.25] :dtypes [:double :double]}
                       '[[r0 [i]] [r0 [i]]]
                       '(lambda [a b x y]
                          (region [(let-value t :double (raster.numeric/* a x))]
                                  [(raster.numeric/+ t b) (raster.numeric/+ a y) t]))))]
          '[u v z u])))

(defn- dot [xs ys] (reduce + 0.0 (map * (flatten xs) (flatten ys))))
(defn- shift [args tangent h]
  (letfn [(add [x v] (if (vector? x) (mapv add x v) (+ x (* h v))))]
    (mapv add args tangent)))

(deftest transpose-and-numerical-oracle
  (doseq [order [:left :right] n [0 1 2 7 15]]
    (let [p (recurrence n order) d (r/vjp p)
          xs (mapv #(Math/sin (* 0.4 %)) (range n))
          args [xs 0.75 xs]
          dir [(vec (repeat n 0.5)) -0.25 xs]
          seeds [1.0 0.5 xs -0.25]
          [u v z copy dx start unused] (ir/interpret d (into args seeds))
          jvp (drop 4 (ir/interpret (f/jvp p) (into args dir)))
          objective #(dot (ir/interpret p (shift args dir %)) seeds)
          fd (/ (- (objective 1e-5) (objective -1e-5)) 2e-5)
          pull (dot [dx start unused] dir)]
      (is (= (ir/interpret p args) [u v z copy]))
      (is (= (vec (repeat n 0.0)) unused))
      (is (< (abs (- pull (dot jvp seeds))) 1e-9))
      (is (< (abs (- pull fd)) (* 1e-6 (max 1.0 (abs pull)))))
      ;; Only a is read by a product. b never needs a checkpoint.
      (is (= 4 (count (nth (first (nth d 2)) 2)))))))

(deftest additive-no-tape
  (let [d (r/vjp (fixture/example 3))]
    (is (= 'reduce (first (last (second (nth d 2))))))
    (is (= [[2.0 6.0 12.0] 20.0 8.0 [9.0 15.0 7.0]]
           (ir/interpret d [[1.0 2.0 3.0] [0.0 0.0 0.0] 1.0 2.0])))
    (is (thrown? Exception (ir/interpret d [[1.0 2.0 3.0] [0.0 0.0 0.0] [1.0] 2.0])))))

(deftest higher-orders
  (let [p (recurrence 4 :left)
        d (r/vjp p)
        args [[0.5 -0.25 0.75 1.0] 0.5 [0.0 0.0 0.0 0.0] 1.0 -0.5 [0.5 1.0 1.5 2.0] 2.0]
        direction (mapv #(if (vector? %) (vec (repeat 4 0.25)) 0.5) args)
        weights (ir/interpret d args)
        jvp (drop 7 (ir/interpret (f/jvp d) (into args direction)))
        pull (drop 7 (ir/interpret (r/vjp d) (into args weights)))]
    (is (< (abs (- (dot weights jvp) (dot direction pull))) 1e-10))))

(deftest scan-validation
  (let [[op facts [[eq id outs [scan attrs reads f]]] outputs] (recurrence 3 :left)]
    (doseq [bad [(assoc attrs :identities '[r0 0.5]) (assoc attrs :order :tree)
                 (assoc attrs :identities '[u 0.0]) (assoc attrs :identities '[unknown 0.0])]]
      (is (thrown? Exception
                   (ir/validate! (list op facts [(list eq id outs (list scan bad reads f))]
                                       outputs)))))))

(deftest exact-row-reuse
  (let [[tag facts [[eq id results [kind attrs reads [l params [region locals _]]]]] outputs]
        (recurrence 3 :left)
        source (list tag facts
                     [(list eq id results
                            (list kind attrs reads
                                  (list l params (list region locals '[(raster.numeric/+ t b) a a]))))]
                     outputs)
        pull (r/vjp source)
        args [[2.0 1.0 3.0] 1.0 [0.0 0.0 0.0]]
        seeds [1.0 0.0 [1.0 0.0 0.0] 0.0]
        dir [[1.0 1.0 1.0] 1.0 [0.0 0.0 0.0]]]
    ;; The third output already holds incoming a. No fourth result needed.
    (is (= (nth source 2) (subvec (nth pull 2) 0 1)))
    (is (= (dot seeds (drop 4 (ir/interpret (f/jvp source) (into args dir))))
           (dot dir (drop 4 (ir/interpret pull (into args seeds))))))))

(deftest dead-nonlinear-carry
  (let [[tag facts [m [_ id results [_ attrs reads]]] _] (fixture/example 3)
        eq (list '= id results
                 (list 'reduce attrs reads
                       '(lambda [a b x] (region [] [(raster.numeric/+ a x)
                                                    (raster.numeric/* b x)]))))
        p (list tag facts [m eq] '[total])
        d (r/vjp p)]
    (is (= eq (second (nth d 2))))
    (is (= [20.0 [3.0 5.0 7.0]] (ir/interpret d [[1.0 2.0 3.0] 1.0])))))

(defn product-history [order expose-final? mapped?]
  (let [v (fixture/tensor [2]) s (fixture/tensor [])
        reads (if mapped? '[[z [i]]] '[[x [i]]])
        factor (if mapped? 'x '(raster.numeric/* x x))
        body (list 'lambda '[t x] (list 'region [] [(list 'raster.numeric/* 't factor) 't]))
        eq (list '= 'step '[final y]
                 (list 'scan {:axes [] :over '[[i 2]] :order order :identities '[start] :dtypes [:double]} reads body))
        square '(= square [z] (map {:axes [[i 2]]} [[x [i]]]
                                    (lambda [x] (region [] [(raster.numeric/* x x)]))))
        equations (if mapped? [square eq] [eq])]
    (list 'soac-program
          {:inputs '[x start] :effects #{}
           :values (cond-> {'x v 'start s 'final s 'y v} mapped? (assoc 'z v))
           :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
          equations (if expose-final? '[y final] '[y]))))

(deftest absent-is-not-numeric-zero
  (doseq [order [:left :right] mapped? [true false]]
    (let [orient #(if (= order :left) % (vec (reverse %)))
          args [(orient [2.0 1e200]) 1.0 [1.0 1.0]]
          evaluate (fn [exposed?]
                     (ir/interpret (r/vjp (product-history order exposed? mapped?))
                                   (cond-> args exposed? (conj 0.0))))]
      (is (= [(orient [1.0 4.0]) (orient [4.0 0.0]) 5.0] (evaluate false)))
      ;; An explicitly supplied zero cotangent still multiplies infinity.
      (is (Double/isNaN (last (evaluate true)))))))

(defn- captured [n order]
  (let [scalar (fixture/tensor []) array (fixture/tensor [n])]
    (list 'soac-program
          {:inputs '[obs rate bias] :effects #{}
           :values {'obs array 'rate scalar 'bias scalar 'total scalar 'ys array}
           :equations {'step {:effects #{} :aliases {}}}}
          [(list '= 'step '[total ys]
                 (list 'scan {:axes [] :over [['i n]] :order order :identities '[bias] :dtypes [:double]}
                       '[[obs [i]] [rate []] [bias []] [rate []]]
                       '(lambda [a x r b r2]
                          (region [(let-value u :double (raster.numeric/+ x b))]
                                  [(raster.numeric/+ (raster.numeric/* a r) u)
                                   (raster.numeric/* u r2)]))))]
          '[total ys])))

(deftest selective-capture-transpose
  (doseq [n [0 1 2 7] order [:left :right]]
    (let [p (captured n order)
          xs (mapv double (range n))
          args [xs 0.75 0.25]
          dir [(vec (repeat n 0.0)) 0.25 -0.5]
          seeds [1.0 xs]
          joint (into args seeds)
          d (r/vjp p {:wrt '[bias rate]})
          [total ys db dr] (ir/interpret d joint)
          objective #(dot (ir/interpret p (shift args dir %)) seeds)
          fd (/ (- (objective 1e-5) (objective -1e-5)) 2e-5)
          pull (dot [dr db] (rest dir))]
      (is (= [total ys] (ir/interpret (r/vjp p {:wrt []}) joint)))
      (is (= [dr db] (take-last 2 (ir/interpret (r/vjp p) joint))))
      (is (= pull (dot seeds (drop 2 (ir/interpret (f/jvp p) (into args dir))))))
      (is (< (abs (- pull fd)) 1e-7))
      ;; One checkpoint for the nonlinear carry. No broadcast tape for
      ;; scalar inputs and no observation cotangent or mask planes.
      (is (= 3 (count (nth (first (nth d 2)) 2))))
      (is (every? #(empty? (get-in (second d) [:values % :shape]))
                  (mapcat #(nth % 2) (rest (nth d 2)))))))
  (doseq [opts [{:wrt '[missing]} {:wrt '[rate rate]} {:wrt nil} {:wtr '[rate]}]]
    (is (thrown? Exception (r/vjp (captured 2 :left) opts)))))

(deftest capture-contribution-order
  ;; An initial numeric zero would lose the sign of a lone -0.0.
  (doseq [[n xs expected] [[0 [] 0.0] [1 [-0.0] -0.0] [3 [1e20 -1e20 1.0] 1.0]]]
    (let [a (fixture/tensor [n]) s (fixture/tensor [])
          p (list 'soac-program
                  {:inputs '[x scale] :values {'x a 'scale s 'y a} :effects #{}
                   :equations {'m {:effects #{} :aliases {}}}}
                  [(list '= 'm '[y] (list 'map {:axes [['i n]]} '[[x [i]] [scale []]]
                                          '(lambda [x s] (region [] [(raster.numeric/* x s)]))))]
                  '[y])
          d (r/vjp p {:wrt '[scale]})
          [_ ds] (ir/interpret d [xs 2.0 (vec (repeat n 1.0))])]
      (is (= (Double/doubleToRawLongBits expected) (Double/doubleToRawLongBits ds))))))

(defn- indexed-program [n]
  (let [a (fixture/tensor [4]) b (fixture/tensor [n])]
    (list 'soac-program
          {:inputs '[theta group] :effects #{}
           :values {'theta a 'group (assoc b :dtype :long) 'rows b 'sums a}
           :equations (zipmap '[pick sum] (repeat {:effects #{} :aliases {}}))}
          [(list '= 'pick '[rows] (list 'map {:axes [['i n]]} '[[theta [(at group [i])]]] '(lambda [u] (region [] [u]))))
           (list '= 'sum '[sums] (list 'scatter-add {:axes [['i n]] :to '[(at group [i])]} '[[rows [i]]] '(lambda [u] (region [] [u]))))]
          '[rows sums])))

(deftest indexed-linear-transpose
  (doseq [group [[] [0] [2 1 2 2 0] [3 3 3]]]
    (let [n (count group)
          p (indexed-program n)
          theta [1.0 2.0 3.0 4.0]
          args [theta group]
          dir [2.0 -3.0 4.0 0.25]
          seeds [(mapv double (range n)) theta]
          [rows sums d] (ir/interpret (r/vjp p) (into args seeds))
          tangent (drop 2 (ir/interpret (f/jvp p) (conj args dir)))]
      (is (= rows (mapv theta group)))
      (is (= sums (mapv #(* (get (frequencies group) % 0) (theta %)) (range 4))))
      (is (= (dot dir d) (dot tangent seeds)))
      (is (= d (reduce-kv (fn [v i g] (update v g + i (theta g))) [0.0 0.0 0.0 0.0] group)))))
  (let [p (indexed-program 3)]
    (is (thrown? Exception (r/vjp p {:wrt '[group]})))
    (doseq [bad [[0 -1 1] [1 2 4] [1.0 2.0 3.0] [1 2]]]
      (is (thrown? Exception (ir/interpret p [[1.0 2.0 3.0 4.0] bad]))))))

(deftest indexed-presence-and-order
  (let [[tag facts [pick]] (indexed-program 3)
        facts (-> facts
                  (update :values assoc 'raw (fixture/tensor [4]) 'coef (fixture/tensor [4]))
                  (update :values dissoc 'sums)
                  (assoc :inputs '[raw coef group]
                         :equations (zipmap '[scale pick] (repeat {:effects #{} :aliases {}}))))
        p (list tag facts
                ['(= scale [theta] (map {:axes [[i 4]]} [[raw [i]] [coef [i]]]
                                        (lambda [a b] (region [] [(raster.numeric/* a b)]))))
                 pick]
                '[rows])
        d (r/vjp p {:wrt '[raw]})
        args [[1.0 2.0 3.0 4.0] [##Inf 1.0 ##Inf 1.0]]
        run (fn [index seeds] (last (ir/interpret d (conj args index seeds))))]
    ;; Only unvisited groups are absent. An explicit zero seed times
    ;; infinity at a visited group is still NaN.
    (is (= [0.0 1.0 0.0 0.0] (run [1 1 1] [1e20 -1e20 1.0])))
    (is (Double/isNaN (first (run [0 1 1] [0.0 0.0 0.0]))))
    (is (thrown? Exception (ir/validate! (list tag (assoc-in facts [:values 'group :dtype] :double)
                                               (nth p 2) '[rows]))))
    (is (some? (ir/validate! (list tag facts (nth p 2) '[group]))))))

(defn- delayed [bundle args seeds]
  (let [{:keys [forward backward borrowed retained saved]} bundle
        inputs (zipmap (:inputs (second forward)) args)
        values (ir/interpret forward args)
        results (zipmap (last forward) values)
        ports (vec (concat (map inputs borrowed) (map results retained) (map results saved) seeds))]
    (into (subvec values 0 (- (count values) (count saved))) (when backward (ir/interpret backward ports)))))

(deftest delayed-pullback
  (doseq [order [:left :right] n [0 1 7]]
    (let [p (recurrence n order)
          b (r/linearize p)
          xs (mapv double (range n))
          args [xs 0.5 xs]]
      (is (= '[r0] (:borrowed b)))
      (is (= 1 (count (:saved b))))
      (is (= 4 (count (distinct (:seeds b)))))
      (doseq [seeds [[1.0 0.5 xs -2.0] [-2.0 0.0 xs 1.0]]]
        (is (= (ir/interpret (:combined b) (into args seeds))
               (delayed b args seeds))))))
  (let [b (r/linearize (indexed-program 3))
        args [[1.0 2.0 3.0 4.0] [1 3 1]]
        seeds [[2.0 3.0 4.0] [1.0 0.0 0.0 0.5]]]
    (is (= '[group] (:borrowed b)))
    (is (empty? (:saved b)))
    (is (= (ir/interpret (:combined b) (into args seeds)) (delayed b args seeds))))
  (let [p (list 'soac-program {:inputs '[x] :effects #{} :equations {}
                               :values {'x (fixture/tensor [])}} [] '[x])
        b (r/linearize p)]
    (is (= [3.0 2.0] (delayed b [3.0] [2.0])))
    (is (empty? (:borrowed b)))
    (is (= [3.0] (delayed (r/linearize p {:wrt []}) [3.0] [2.0])))))

(deftest retain-visible-intermediate-once
  (let [p (list 'soac-program
                {:inputs '[x] :effects #{}
                 :values (zipmap '[x y z] (repeat (fixture/tensor [])))
                 :equations (zipmap '[a b] (repeat {:effects #{} :aliases {}}))}
                '[(= a [y] (map {:axes []} [[x []]]
                                   (lambda [u] (region [] [(raster.numeric/+ u u)]))))
                  (= b [z] (map {:axes []} [[y []]]
                                   (lambda [v] (region [] [(raster.numeric/* v v)]))))]
                '[y y z])
        b (r/linearize p)]
    (is (= '[y] (:retained b)))
    (is (empty? (:saved b)))
    (is (empty? (:borrowed b)))
    (is (= [4.0 4.0 16.0 22.0] (delayed b [2.0] [1.0 2.0 1.0])))))

(deftest delayed-replay
  (doseq [n [0 1 7] order [:left :right]]
    (let [p (recurrence n order)
          [keep replay] (r/delayed-options p {})
          xs (vec (repeat n 0.5))
          args [xs 0.75 xs]]
      (is (= [:retain :replay] (mapv :mode [keep replay])))
      (is (= '[r0 start] (:borrowed replay)))
      (is (empty? (:saved replay)))
      (doseq [seeds [[1.0 0.5 xs -2.0] [-2.0 0.0 xs 1.0]]]
        (is (= (delayed keep args seeds) (delayed replay args seeds))))))
  (is (= [:retain] (mapv :mode (r/delayed-options (indexed-program 3) {})))))

(deftest one-accumulation-operation
  ;; Cotangents and the interpreter's scatter-add accumulate with the one
  ;; operation scalar-op names. Rebinding it reaches both.
  (is (= 'raster.numeric/+ scalar-op/accumulation))
  (let [heads #(set (keep (fn [x] (when (seq? x) (first x))) (tree-seq coll? seq (nth % 2))))]
    (is (not (contains? (heads (r/vjp (fixture/example 3))) 'raster.numeric/-)))
    (with-redefs [scalar-op/accumulation 'raster.numeric/-]
      (is (contains? (heads (r/vjp (fixture/example 3))) 'raster.numeric/-))
      (is (= [[-2.0 -2.0 1.0] [-1.0 4.0 0.0 0.0]]
             (ir/interpret (indexed-program 3) [[1.0 -2.0 3.0 4.0] [1 1 0]]))))))

(defn- extremum
  "The greatest or least element of x, from `start` or a number."
  [{:keys [op order carry-first? initial]}]
  (list 'soac-program
        {:inputs '[x start] :sizes '[n] :effects #{} :equations '{e {:effects #{} :aliases {}}}
         :values {'x (fixture/tensor '[n]) 'start (fixture/tensor []) 'm (fixture/tensor [])}}
        [(list '= 'e '[m] (list 'reduce {:axes [] :over '[[i n]] :order order :identities [initial] :dtypes [:double]}
                                '[[x [i]]] (list 'lambda '[a u] (list 'region [] [(if carry-first? (list op 'a 'u) (list op 'u 'a))]))))]
        '[m]))

(defn- origin
  "Where the fold has its result from: an index, or :start. A step takes its first
  operand if that is NaN or wins or ties."
  [{:keys [op order carry-first?]} xs start]
  (let [wins? ({'raster.numeric/max >= 'raster.numeric/min <=} op)
        numbered (map vector xs (range))]
    (second (reduce (fn [a u] (let [[p q] (if carry-first? [a u] [u a])
                                    [v w] (map first [p q])]
                                (if (or (NaN? v) (wins? v w)) p q)))
                    [start :start] (if (= :left order) numbered (reverse numbered))))))

(deftest the-greatest-has-the-cotangent
  (let [random (java.util.Random. 3)
        pick (fn [xs] (nth xs (.nextInt random (count xs))))
        numbers [1.0 1.0 2.0 -1.0 0.0 -0.0 ##Inf ##-Inf ##NaN]
        bits (fn [x] (mapv #(Double/doubleToLongBits %) (flatten [x])))]
    (doseq [op '[raster.numeric/max raster.numeric/min] order [:left :right] carry-first? [true false]
            initial ['start ##-Inf 1.0 ##NaN]
            :let [case {:op op :order order :carry-first? carry-first? :initial initial}
                  p (extremum case)
                  d (r/vjp p)
                  general (with-redefs [transpose/choice-fold (constantly nil)] (r/vjp p))
                  compiled (jvm/compile-program d)
                  {:keys [decisions] :as launches} (schedule/schedule d #{})]]
      ;; No array beside the gradient, and no fold that waits for an order.
      (is (empty? (keep :reason decisions)))
      (is (= '[m] (nth (first (nth d 2)) 2)))
      (dotimes [_ 25]
        (let [xs (vec (repeatedly (.nextInt random 7) #(pick (if (.nextBoolean random) numbers (subvec numbers 0 6)))))
              start (pick numbers)
              from (origin case xs (if (symbol? initial) start initial))
              given (fn [here] (if (= here from) 3.0 0.0))
              want [(first (ir/interpret p [xs start])) (mapv given (range (count xs)))
                    (if (symbol? initial) (given :start) 0.0)]
              args [xs start 3.0]]
          (is (= (bits want) (bits (ir/interpret d args))) (pr-str case args))
          (is (= (bits want) (bits (ir/interpret general args))) (pr-str case args))
          (is (= (bits want) (bits (schedule/interpret launches args {:width 2 :limit 2} nil))) (pr-str case args))
          (is (= (bits want) (bits (update (compiled (double-array xs) start 3.0) 1 vec))) (pr-str case args)))))))

(deftest the-greatest-in-a-longer-program
  ;; m * m * start for the greatest element m of x, from start.
  (let [[tag facts body] (extremum {:op 'raster.numeric/max :order :left :carry-first? true :initial 'start})
        p (list tag (-> facts (assoc-in [:values 'y] (fixture/tensor [])) (assoc-in [:equations 's] {:effects #{} :aliases {}}))
                (conj body '(= s [y] (map {:axes []} [[m []] [start []]]
                                             (lambda [m c] (region [(let-value t :double (raster.numeric/* m m))]
                                                                   [(raster.numeric/* t c)])))))
                '[y])
        d (r/vjp p) args [[1.0 3.0 2.0 3.0] 0.5]
        whole (into args [1.0])]
    (is (= [4.5 [0.0 3.0 0.0 0.0] 9.0] (ir/interpret d whole)))
    ;; The gradient again, along v and as a pullback of w, by either mode.
    (let [v [[1.0 2.0 4.0 8.0] 0.25 0.0] w [0.0 [1.0 5.0 1.0 1.0] 2.0]
          along (drop 3 (ir/interpret (f/jvp d) (into whole v)))
          pulled (drop 3 (ir/interpret (r/vjp d) (into whole w)))]
      ;; dx1 = 2 m c, dc = m m: 2 c v1 + 2 m vc and 2 m v1, beside dy.
      (is (= [(+ (* 3.0 2.0) (* 9.0 0.25)) [0.0 (+ (* 2 0.5 2.0) (* 6.0 0.25)) 0.0 0.0] 12.0] along))
      (is (= (dot w along) (dot v pulled))))
    (let [[keep replay] (r/delayed-options p {})]
      (is (= [4.5 [0.0 3.0 0.0 0.0] 9.0] (delayed keep args [1.0])))
      (is (some? (:backward keep)))
      (when replay (is (= [4.5 [0.0 3.0 0.0 0.0] 9.0] (delayed replay args [1.0])))))
    ;; A pullback of the pullback for a later call. Fused, it saves the position.
    (is (= (ir/interpret (r/vjp d) (into whole [0.0 [1.0 5.0 1.0 1.0] 2.0]))
           (delayed (r/linearize d) whole [0.0 [1.0 5.0 1.0 1.0] 2.0])))
    (let [fused (fusion/fuse (simplify/simplify d)) {:keys [forward saved] :as split} (r/linearize fused) w [0.0 [1.0 5.0 1.0 1.0] 2.0]]
      (is (some #(= :long (get-in (second forward) [:values % :dtype])) saved))
      (is (= (ir/interpret (r/vjp fused) (into whole w)) (delayed split whole w))))))

(def gated-step
  (let [a (fixture/tensor [1])]
    (list 'soac-program
          {:inputs '[x p] :effects #{} :values {'x a 'p a 'y a}
           :equations {'e {:effects #{} :aliases {}}}}
          '[(= e [y] (map {:axes [[i 1]]} [[x [i]] [p [i]]]
                          (lambda [u v] (region [] [(select (raster.numeric/< u 0.0)
                                                           (raster.numeric/* u v) 0.0)]))))]
          '[y])))

(deftest repeated-step-keeps-absent-cotangents
  (let [{:keys [program guarded]} (r/step-vjp gated-step)]
    (is (= [true true] guarded))
    (doseq [p [-1.0 ##-Inf]]
      (let [[_ dx mx] (ir/interpret program [[1.0] [p] [1.0] [1.0]])
            [_ dx mx dp mp] (ir/interpret program [[-1.0] [p] dx mx])]
        (is (= [[0.0] [0.0] [0.0] [0.0]] [dx mx dp mp]))
        (is (zero? (Double/doubleToRawLongBits (first dx))))))
    ;; An explicit numeric zero still participates.
    (is (NaN? (first (second (ir/interpret program [[-1.0] [##-Inf] [0.0] [1.0]])))))))
