(ns raster.compiler.ir.sizes-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.dataflow :as flow]
            [raster.compiler.ir.carriers-test :as c]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as o]
            [raster.compiler.passes.checkpoint :as cp]
            [raster.compiler.passes.checkpoint-test :as cpt]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.reverse :as r]
            [raster.compiler.passes.reverse-test :as rt]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as st]
            [raster.compiler.storage :as storage]))

(def ^:private n 13)

(defn abstract
  "Replace the integer `from` by size parameter `sym` in every dimension
  position of a concrete program."
  ([p] (abstract p n 'n))
  ([[tag facts body outs] from sym]
   (let [dim #(if (= from %) sym %)]
     (list tag
           (-> facts (assoc :sizes [sym]) (update :values update-vals #(update % :shape (partial mapv dim))))
           (mapv (partial ir/map-names identity dim) body)
           outs))))

(defn- reason [thunk]
  (try (thunk) nil (catch clojure.lang.ExceptionInfo e (select-keys (ex-data e) [:declined :at]))))

;; Concrete fixtures of the pass tests, as functions of one length.
(def fixtures
  {:example o/example
   :quotients #(o/quotients :float %)
   :recurrence-left #(rt/recurrence % :left)
   :recurrence-right #(rt/recurrence % :right)
   :captured #(#'rt/captured % :right)
   :indexed #'rt/indexed-program
   :chain-left #(#'st/chain % :left :left 0.25 '[y b z y a])
   :chain-right #(#'st/chain % :right :right 'start '[b a])
   :chain-reduce #(#'st/chain % :left :reduce 0.5 '[b])
   :product cpt/product
   :mixed c/mixed})

(def bindings [0 1 2 3 7])

(deftest validation
  (let [s (abstract (o/example n))
        [tag facts body outs] s
        with-facts #(list tag % body outs)]
    (is (= s (ir/validate! s)))
    (is (= ['n] (ir/sizes s)))
    (is (not (ir/concrete? s)))
    (is (ir/concrete? (o/example n)))
    (doseq [[at p] [[:undeclared (with-facts (dissoc facts :sizes))]
                    [:other (with-facts (assoc facts :sizes '[m]))]
                    [:duplicate (with-facts (assoc facts :sizes '[n n]))]
                    [:value-id (abstract (o/example n) n 'y)]
                    [:equation-id (abstract (o/example n) n 'a)]
                    [:input (abstract (o/example n) n 't0)]]]
      (is (= {:declined :size :at :program} (reason #(ir/validate! p))) (name at)))
    (testing "a region reads no size, so its names are its own"
      (doseq [size '[x s0] :let [p (abstract (o/example 3) 3 size)]]
        (is (= p (ir/validate! p)))
        (is (= (ir/interpret (o/example 3) [[1.0 2.0 3.0]]) (ir/interpret p [[1.0 2.0 3.0]]))))))
  ;; A size that no input fixes is free. The caller supplies it.
  (let [v (o/tensor '[m]) s (o/tensor [])
        p (list 'soac-program
                {:inputs '[c] :effects #{} :sizes '[m]
                 :values {'c s 'y v} :equations {'e {:effects #{} :aliases {}}}}
                '[(= e [y] (map {:axes [[i m]]} [[c []]]
                                (lambda [c] (region [] [c]))))]
                '[y])]
    (is (= '[m] (ir/free-sizes p)))
    (is (= {:declined :size :at 'm} (reason #(ir/infer-sizes p [2.0]))))
    (is (= {:declined :size :at 'm} (reason #(ir/interpret p [2.0]))))
    (is (= {'m 3} (ir/infer-sizes p [2.0] {'m 3})))
    (is (= :size (:declined (reason #(ir/infer-sizes p [2.0] {'k 3})))))
    (is (= [[2.0 2.0 2.0]] (ir/interpret (ir/bind-sizes p {'m 3}) [2.0]))))
  ;; Operands of one map with different size parameters.
  (let [[tag facts body outs] (abstract (o/quotients :double n))]
    (is (= :range (:declined (reason #(ir/validate!
                                         (list tag (-> facts (assoc :sizes '[n k])
                                                       (assoc-in [:values 'y :shape] '[k]))
                                               body outs)))))))
  ;; What a table gives has the extent of the axis it is a place on, and a result that of its axes.
  (let [[tag facts body outs] (abstract (abstract (#'rt/indexed-program 5) 4 'g) 5 'n)
        facts (assoc facts :sizes '[g n])
        over (fn [i n]
               (update (vec body) i (fn [[q id rs op]]
                                      (list q id rs (apply list (assoc-in (vec op) [1 :axes] [['i n]]))))))]
    (is (ir/validate! (list tag facts body outs)))
    (doseq [[i n expected] [[0 'g :range] [0 5 :range] [1 'g :range] [1 5 :range]]]
      (is (= expected (:declined (reason #(ir/validate! (list tag facts (over i n) outs)))))))))

(deftest binding-and-inference
  (let [s (abstract (o/quotients :double n))]
    (doseq [k bindings
            :let [args [(vec (repeat k 1.0)) (vec (repeat k 2.0))]]]
      (is (= {'n k} (ir/infer-sizes s args)))
      (is (= (o/quotients :double k) (ir/bind-sizes s (ir/infer-sizes s args)))))
    (doseq [b [{} {'n 2 'm 2} {'n 2.0} {'n -1} nil]]
      (is (= :size (:declined (reason #(ir/bind-sizes s b)))) (pr-str b)))
    (is (= {:declined :size :at 'n} (reason #(ir/infer-sizes s [[1.0 2.0] [1.0 2.0 3.0]]))))
    (is (= {:declined :size :at 'n} (reason #(ir/interpret s [[1.0 2.0] [1.0 2.0 3.0]]))))
    (is (= (o/example 4) (ir/bind-sizes (o/example 4) {})))))

(deftest interpretation-at-every-length
  (doseq [k [0 1 3 7]
          :let [xs (mapv #(- (* 0.5 %) 1.0) (range k))
                group (mapv #(mod (* 3 %) 4) (range k))]
          [fixture args] [[:example [xs]]
                          [:recurrence-left [xs 0.5 xs]]
                          [:recurrence-right [xs 0.5 xs]]
                          [:chain-left [xs -0.0]]
                          [:chain-right [xs 0.25]]
                          [:indexed [[1.0 2.0 3.0 4.0] group]]
                          [:mixed [(mapv float xs) xs 0.75]]]
          :let [concrete ((fixtures fixture) k)
                symbolic (abstract ((fixtures fixture) n))]]
    (is (= (ir/interpret concrete args) (ir/interpret symbolic args)) (pr-str fixture k))))

(defn- same?
  "Whether two concrete programs are one, or compute the same: a pullback needs no flag for a fold that is known to have a step."
  [p q]
  (or (= p q)
      (let [[_ {:keys [inputs values]}] p
            args (map-indexed (fn [i x] (let [{:keys [dtype shape]} (values x)]
                                          (ir/tensor shape (map (fn [j] (ir/literal dtype (if (= :long dtype) 0 (- (* 0.5 (mod (+ (* 3 i) (* 5 j)) 7)) 1.0)))) (range (reduce * shape))))))
                              inputs)
            bits (fn [p] (mapv (fn [y] (mapv #(Double/doubleToLongBits (double %)) (ir/data y))) (ir/interpret p args)))]
        (and (= inputs (:inputs (second q))) (= (bits p) (bits q))))))

(defn- commutes? [pass s k]
  (let [b {'n k}
        bound (ir/bind-sizes s b)]
    (same? (pass bound) (ir/bind-sizes (pass s) b))))

(deftest structural-passes-commute-with-binding
  (doseq [[fixture make] fixtures
          :let [s (abstract (make n))]
          [label pass] [[:jvp f/jvp] [:vjp r/vjp] [:fuse fusion/fuse]
                        [:fuse-vjp (comp fusion/fuse r/vjp)] [:vjp-jvp (comp r/vjp f/jvp)]]
          k bindings]
    (is (= (make k) (ir/bind-sizes s {'n k})) (pr-str fixture k))
    (is (= ['n] (ir/sizes (pass s))) (pr-str fixture label))
    (is (commutes? pass s k) (pr-str fixture label k)))
  (doseq [[make wrt] [[(:captured fixtures) '[bias rate]] [(:captured fixtures) []]
                      [(:recurrence-left fixtures) '[start]] [(:indexed fixtures) '[theta]]]
          k bindings]
    (is (commutes? #(r/vjp % {:wrt wrt}) (abstract (make n)) k) (pr-str wrt k))))

(defn- bind-split [split b]
  (reduce #(update %1 %2 (fn [p] (some-> p (ir/bind-sizes (select-keys b (ir/sizes p))))))
          split [:combined :forward :backward]))

(deftest linearize-commutes-with-binding
  (doseq [[fixture make] fixtures
          :let [s (abstract (make n))]
          k bindings]
    (let [a (r/linearize (ir/bind-sizes s {'n k})) b (bind-split (r/linearize s) {'n k}) programs [:combined :forward :backward]]
      (is (= (apply dissoc a programs) (apply dissoc b programs)) (pr-str fixture k))
      (doseq [program programs] (is (same? (program a) (program b)) (pr-str fixture k program)))))
  ;; The pullback of a sum reads only its seed. No backward input fixes n,
  ;; so n is a free size of the backward program.
  (let [sum (fn [m]
              (list 'soac-program
                    {:inputs '[x] :effects #{} :values {'x (o/tensor [m]) 'total (o/tensor [])}
                     :equations {'e {:effects #{} :aliases {}}}}
                    [(list '= 'e '[total]
                           (list 'reduce {:axes [] :over [['i m]] :order :left :identities [0.0] :dtypes [:double]}
                                 '[[x [i]]] '(lambda [a x] (region [] [(raster.numeric/+ a x)]))))]
                    '[total]))]
    (is (= ['n] (ir/sizes (r/vjp (abstract (sum n))))))
    (is (empty? (:borrowed (r/linearize (sum 3)))))
    (let [split (r/linearize (abstract (sum n)))]
      (is (= [] (ir/free-sizes (:forward split))))
      (is (= '[n] (ir/free-sizes (:backward split))))
      (doseq [k bindings]
        (is (= (r/linearize (sum k)) (bind-split split {'n k})) (pr-str k))))))

(deftest planners-need-concrete-extents
  (let [s (r/vjp (abstract (cpt/product n)))
        declined (fn [thunk] (:declined (reason thunk)))]
    (is (= {:kind :declined :reason :symbolic-extent} (cp/plan s 4096)))
    (is (= :symbolic-extent (declined #(cp/regions s))))
    (doseq [k [1 7 65]]
      (is (= (cp/plan (r/vjp (cpt/product k)) 4096) (cp/plan (ir/bind-sizes s {'n k}) 4096)))
      (is (= (cp/regions (r/vjp (cpt/product k))) (cp/regions (ir/bind-sizes s {'n k}))))))
  ;; Storage plans read element counts, never a size parameter.
  (let [args [[] [0] [1] [0] [2 3]] roots [4 3] material [1 3 4]
        sizes '[4 n 4 n 4]
        bound (mapv #(if (= 'n %) 4 %) sizes)
        intervals (flow/intervals args roots bound material)]
    (is (= :symbolic-extent (:declined (reason #(flow/intervals args roots sizes material)))))
    (is (= :symbolic-extent (:declined (reason #(storage/allocate (assoc-in intervals [0 2] 'n) true)))))
    (is (= :symbolic-extent (:declined (reason #(storage/verify! args roots sizes material
                                                                 (storage/allocate intervals true))))))
    (is (= [[1 4 4] [3 5 4] [4 5 4]] intervals))
    (is (storage/verify! args roots bound material (storage/allocate intervals true)))))

(deftest a-pass-may-generate-the-name-of-a-size
  ;; The names that a pass gives to a region of its own.
  (let [twice '(raster.numeric/+ a a) square '(raster.numeric/* a a)]
    (doseq [[pass sizes expressions args result]
            [[fusion/fuse '[n i s0] [twice twice] [[2.0]] [[8.0]]]
             [f/jvp '[n s0] [twice twice] [[2.0] [1.0]] [[8.0] [4.0]]]
             [r/vjp '[n i d0] [twice twice] [[2.0] [1.0]] [[8.0] [4.0]]]
             ;; The derivative of a product reads the primal parameter p0.
             [r/vjp '[n p0] [square] [[2.0] [1.0]] [[4.0] [4.0]]]]
            size sizes
            :let [row (symbol (str "y" (dec (count expressions))))]]
      (is (= result (ir/interpret (pass (apply o/maps 'x size [row] expressions)) args)) (str size)))))
