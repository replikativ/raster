(ns raster.compiler.ir.positions-test
  "Programs whose regions read the place they are at, by every route."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]))

(defn- typed [dtype shape] (assoc (fixture/tensor shape) :dtype dtype))

(defn latest
  "The last element x of a traversal that is above c. And for each element: 0
  if it is not above c, doubled if one was above c before it, with another sign
  at the place of that last one and where the traversal starts."
  [order dtype]
  (list 'soac-program
        {:inputs '[x c] :sizes '[n] :effects #{} :equations (zipmap '[a b] (repeat {:effects #{} :aliases {}}))
         :values {'x (typed dtype '[n]) 'c (typed dtype []) 'at (assoc (typed :long '[n]) :representation {:kind :index})
                  'p (typed :long []) 'q (typed :long []) 's (typed dtype []) 'before (typed :long '[n])
                  'y (typed dtype '[n]) 'z (typed dtype '[n])}}
        [(list '= 'a '[p s q before y]
               (list 'scan {:index 'i :extent 'n :order order :accumulators '[p0 s0 q0] :identities [-1 (ir/literal dtype 0) -1]
                            :dtypes [:long dtype :long]}
                     '[x at] '[c]
                     (list 'lambda '[p0 s0 q0 u k c]
                           (list 'region '[(let-value start :long (select (raster.numeric/< q0 0) k q0))]
                                 ['(select (raster.numeric/> u c) k p0) '(select (raster.numeric/> u c) u s0) 'start 'p0
                                  (list 'select '(raster.numeric/> u c) 'u (ir/literal dtype 0))]))))
         (list '= 'b '[z]
               (list 'map {:index 'i :extent 'n} '[y before at] '[p q]
                     (list 'lambda '[v b k p q]
                           (list 'region [(list 'let-value 'w dtype '(select (raster.numeric/< b 0) v (raster.numeric/+ v v)))
                                          (list 'let-value 'm dtype (list 'raster.numeric/* 'w (ir/literal dtype -1)))]
                                 '[(select (raster.numeric/== k p) m (select (raster.numeric/== k q) m w))]))))]
        '[s z]))

(defn- expected [order xs c]
  (let [places (cond-> (range (count xs)) (= :right order) reverse)
        above (filter #(< c (nth xs %)) places)
        place (zipmap places (range))
        signed (set (concat (take 1 places) (take-last 1 above)))]
    [(if (seq above) (nth xs (last above)) 0.0)
     (mapv (fn [i x] (cond-> (if (< c x) x 0.0)
                       (and (seq above) (< (place (first above)) (place i))) (* 2.0)
                       (signed i) -))
           (range) xs)]))

(def cases [[[] 0.5] [[1.0] 0.5] [[0.0] 0.5] [[0.0 2.0 0.25 3.0 1.0 0.0] 0.5] [[1.0 2.0 3.0] 5.0] [(mapv double (range 7)) 2.0]])

(deftest every-route-reads-the-place
  (doseq [order [:left :right] [dtype array number] [[:double double-array double] [:float float-array float]]
          :let [p (latest order dtype) both (fusion/fuse (simplify/simplify p))
                compiled (jvm/compile-program p) launches (schedule/schedule both #{})]]
    ;; The places take no storage.
    (is (not-any? #{'at} (map :name (mapcat :parameters (:kernels (kernel/module launches :cuda-c 4))))))
    (doseq [[xs c] cases :let [args [(mapv number xs) (number c)] want (expected order xs c)]]
      (is (== (first want) (first (ir/interpret p args))))
      (is (every? true? (map == (second want) (second (ir/interpret p args)))) (pr-str order dtype xs))
      (is (= (ir/interpret p args) (ir/interpret both args)
             (update (compiled (array xs) (number c)) 1 vec)
             (schedule/interpret launches args {:width 2 :limit 2} nil))
          (pr-str order dtype xs)))))

(deftest a-place-has-no-derivative
  (doseq [order [:left :right] :let [p (latest order :double)] [xs c] (rest cases)]
    (let [n (count xs) v (mapv #(+ 1.0 %) (range n)) w (mapv #(- 3.0 %) (range n))
          [_ _ ds dz] (ir/interpret (forward/jvp p) [xs c v 0.5])
          [_ _ dx dc] (ir/interpret (reverse/vjp p) [xs c 2.0 w])]
      (is (= 0.0 dc))
      (is (= (+ (* 2.0 ds) (reduce + (map * w dz))) (reduce + (map * dx v)))))))

(deftest what-a-position-is-not
  (let [[tag facts body outs] (latest :left :double)
        reason (fn [p] (try (ir/validate! p) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))
        region (fn [local] (list tag facts [(first body) (let [[q id results [k attrs arrays captures [l params [r locals [_]]]]] (second body)]
                                                           (list q id results (list k attrs arrays captures (list l params (list r (conj locals local) '[t])))))]
                                 outs))]
    (is (nil? (reason (list tag facts body outs))))
    ;; No arithmetic, no conversion, no comparison with a number.
    (is (= :operation-dtype (reason (region '(let-value t :long (raster.numeric/+ k p))))))
    (is (= :carrier (reason (region '(let-value t :double (convert {:from :long :to :double} k))))))
    (is (= :carrier (reason (region '(let-value t :double (select (raster.numeric/== k w) w w))))))
    (is (= :carrier (reason (region '(let-value t :double (select (raster.numeric/== k 0.0) w w))))))
    ;; What a loop reads its place from is neither an output nor an input.
    (is (nil? (reason (list tag facts body '[s before p]))))
    (is (= :outputs (reason (list tag facts body '[s at]))))
    (is (= :index (reason (list tag (update facts :inputs conj 'at) body outs))))
    (is (= :facts (reason (list tag (assoc-in facts [:values 'y :representation] {:kind :index}) body outs))))))

(defn scalar-program
  "One equation over the scalar `x` of dtype `from`, with the result y of dtype `to`."
  [from to term]
  (list 'soac-program {:inputs '[x] :effects #{} :equations '{e {:effects #{} :aliases {}}} :values {'x (typed from []) 'y (typed to [])}}
        [(list '= 'e '[y] (list 'scalar {:index 'i :extent 1} '[x] [] (list 'lambda '[u] (list 'region [] [term]))))] '[y]))

(def limits
  "Programs over the least and the greatest position, with arguments."
  (for [limit [Long/MIN_VALUE Long/MAX_VALUE] op '[raster.numeric/< raster.numeric/>= raster.numeric/==]]
    [(scalar-program :long :double (list 'select (list op 'u limit) 1.0 0.0)) [Long/MIN_VALUE -1 0 1 Long/MAX_VALUE]]))

(deftest the-least-and-the-greatest-position
  (doseq [[p xs] limits :let [f (jvm/compile-program p)] x xs]
    (is (= (first (ir/interpret p [x])) (f x)) (pr-str p x))))

(deftest a-pullback-with-saved-positions
  (let [run (fn [{:keys [forward backward borrowed retained saved]} args seeds]
              (let [env (into (zipmap (:inputs (second forward)) args) (zipmap (peek (vec forward)) (ir/interpret forward args)))]
                [(ir/interpret backward (into (mapv env (concat borrowed retained saved)) seeds)) (map env saved)]))
        long? (fn [x] (every? int? (if (vector? x) x [x])))
        chosen (list 'soac-program {:inputs '[x] :effects #{} :equations (zipmap '[e f] (repeat {:effects #{} :aliases {}}))
                                    :values {'x (typed :double []) 'p (typed :long []) 'y (typed :double [])}}
                     '[(= e [p] (scalar {:index i :extent 1} [x] [] (lambda [u] (region [] [(select u 1 0)]))))
                       (= f [y] (scalar {:index i :extent 1} [x p] [] (lambda [u j] (region [] [(select j u 0.0)]))))] '[y])]
    (doseq [[p args seeds kinds] [[chosen [3.0] [2.0] 1] [(latest :left :double) [[0.0 2.0 0.25 3.0] 0.5] [2.0 [1.0 2.0 3.0 4.0]] 3]]
            :let [d (reverse/vjp p) want (vec (drop (count (peek (vec p))) (ir/interpret d (into args seeds))))
                  [keep replay] (reverse/delayed-options p {}) [found saved] (run keep args seeds)]]
      (is (= kinds (count (filter long? saved))))
      (is (= want found (first (run replay args seeds)))))
    ;; An output that is a position takes no seed.
    (is (= [3.0 1 2.0] (ir/interpret (reverse/vjp (list 'soac-program (second chosen) (nth chosen 2) '[y p])) [3.0 2.0])))))

(deftest a-position-as-a-flag-of-a-carry
  (doseq [order [:left :right]]
    (let [p (list 'soac-program {:inputs '[x] :effects #{} :equations '{e {:effects #{} :aliases {}}}
                                 :values {'x (typed :double [3]) 'p (typed :long []) 'y (typed :double [3])}}
                  [(list '= 'e '[p y] (list 'scan {:index 'i :extent 3 :order order :identities [-1] :dtypes [:long] :accumulators '[c]}
                                            '[x] [] '(lambda [c u] (region [] [(select u c c) (select (raster.numeric/< c 0) u 0.0)]))))]
                  '[y])]
      (is (= [[1.0 2.0 3.0] [2.0 3.0 4.0]] (ir/interpret (reverse/vjp p) [[1.0 2.0 3.0] [2.0 3.0 4.0]]))))))

(deftest an-index-that-is-out-of-range
  (let [gather (fn [rows body outs]
                 (list 'soac-program {:inputs '[x i] :effects #{} :equations (zipmap (map second body) (repeat {:effects #{} :aliases {}}))
                                      :values (into {'x (typed :double [3]) 'i (typed :long rows)} (map (fn [[_ _ [y]]] [y (typed :double rows)])) body)}
                       body outs))
        dead (gather [3] '[(= e [y] (gather {:groups 3} [x i] [])) (= f [z] (gather {:groups 3} [x i] []))] '[x])
        refused (fn [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))]
    ;; One index for an array is no scalar.
    (is (= :indexed (refused #(ir/validate! (gather [] '[(= e [y] (gather {:groups 3} [x i] []))] '[y])))))
    ;; A row that nobody reads is removed, and the refusal is not.
    (let [simple (simplify/simplify dead)]
      (is (= '[e] (mapv second (nth simple 2))))
      (doseq [p [dead simple] index [[-1 0 1] [0 3 1]]]
        (is (= :index (refused #(ir/interpret p [[1.0 2.0 3.0] index]))))))))
