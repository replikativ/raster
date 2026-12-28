(ns raster.compiler.passes.fusion-test
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.reverse :as r]))

(defn- chain [n order consumer init outputs]
  (let [v (fixture/tensor [n]) s (fixture/tensor [])
        facts {:inputs '[x start] :effects #{}
               :values {'x v 'start s 'a s 'y v 'z v 'b s}
               :equations (zipmap '[s0 m s1] (repeat {:effects #{} :aliases {}}))}
        attrs {:axes [] :over [['i n]] :order order :identities '[start] :dtypes [:double]}]
    (list 'soac-program facts
          [(list '= 's0 '[a y]
                 (list 'scan attrs '[[x [i]]]
                       '(lambda [s0 x] (region [(let-value s1 :double (raster.numeric/+ s0 x))]
                                             [s1 s0]))))
           (list '= 'm '[z]
                 (list 'map {:axes [['i n]]} '[[y [i]] [y [i]]]
                       '(lambda [s0 s1] (region [] [(raster.numeric/* s0 s1)]))))
           (list '= 's1 '[b]
                 (list 'reduce
                       (assoc attrs :order (if (= consumer :reduce) :left consumer)
                              :identities [init])
                       '[[z [i]] [x [i]]]
                       '(lambda [s0 x y]
                          (region [] [(raster.numeric/+ s0 (raster.numeric/+ x y))]))))]
          outputs)))

(defn- bits [xs] (mapv #(Double/doubleToRawLongBits %) (flatten xs)))

(deftest fusion-preserves-order-and-sharing
  (doseq [n [0 1 5 11] [order consumer] [[:left :left] [:right :right] [:left :reduce]]
          outputs ['[b a] '[y b z y a]]]
    (let [p (chain n order consumer 0.25 outputs)
          {:keys [program removed]} (fusion/inspect p)
          args [(vec (take n (cycle [1.0e20 1.0 -1.0e20 -0.0 0.25]))) -0.0]]
      (is (= 1 (count (nth program 2))))
      (is (= (if (= 2 (count outputs)) '[y z] []) removed))
      (is (= outputs (last program)))
      (is (= program (fusion/fuse program)))
      (is (= (bits (ir/interpret p args)) (bits (ir/interpret program args)))))))

(deftest barriers
  (doseq [[order init reason] [[:right 0.5 :direction] [:left 'a :initial-state]]]
    (let [p (chain 4 :left order init '[b])
          {:keys [program decisions removed]} (fusion/inspect p)
          args [[1.0 -0.5 2.0 -1.0] 0.5]]
      (is (= reason (:reason (last decisions))))
      (is (= '[y] removed))
      (is (= 2 (count (nth program 2))))
      (is (= (ir/interpret p args) (ir/interpret program args)))))
  (let [p (chain 3 :left :left 0.0 '[a b])]
    (is (thrown? Exception (fusion/fuse (apply list (update (vec p) 1 assoc :effects #{:io})))))))

(deftest commutes-with-differentiation-on-exact-inputs
  (doseq [order [:left :right] n [0 1 6]]
    (let [p (chain n order order 1.0 '[b a])
          args [(vec (take n (cycle [0.25 1.0 -0.5]))) 0.5]]
      (doseq [[transform seeds] [[f/jvp [(vec (repeat n 1.0)) 0.25]]
                                 [r/vjp [2.0 -0.5]]]]
        (let [run #(ir/interpret % (into args seeds))
              reference (run (transform p))]
          (is (= reference (run (transform (fusion/fuse p)))))
          (is (= reference (run (fusion/fuse (transform p))))))))))

(deftest preserve-ordered-cotangent-contributions
  ;; Fusion is scheduled after differentiation. Even when primals agree,
  ;; merging operand ports before VJP can change the order of additions.
  (let [v (fixture/tensor [1])
        p '(soac-program
            {}
            [(= a [s y] (scan {:axes [] :over [[i 1]] :order :left :identities [0.0] :dtypes [:double]}
                              [[x [i]]] (lambda [t x] (region [] [t x]))))
             (= b [u v w] (map {:axes [[i 1]]} [[y [i]] [y [i]] [y [i]]]
                               (lambda [a b c] (region [] [c b a]))))]
            [u v w])
        facts {:inputs '[x] :effects #{}
               :values (assoc (zipmap '[x y u v w] (repeat v)) 's (fixture/tensor []))
               :equations (zipmap '[a b] (repeat {:effects #{} :aliases {}}))}
        program (apply list (assoc (vec p) 1 facts))
        result #(last (ir/interpret % [[3.0] [1e20] [-1e20] [1.0]]))]
    (is (= [0.0] (result (r/vjp program))))
    (is (= [0.0] (result (fusion/fuse (r/vjp program)))))))

(deftest capture-availability
  (doseq [capture '[start a] n [0 4]]
    (let [[tag facts [producer _ fold] outs] (chain n :left :left 0.0 '[b])
          consumer (list '= 'm '[z]
                         (list 'map {:axes [['i n]]} [['y ['i]] [capture []] [capture []]]
                               '(lambda [x u v]
                                  (region [] [(raster.numeric/+ u (raster.numeric/* x v))]))))
          p (list tag facts [producer consumer fold] outs)
          args [(mapv double (range n)) 0.5]
          {:keys [program decisions]} (fusion/inspect p)]
      ;; A final carry is available only once its producing loop ends.
      (is (= (if (= capture 'a) :capture :compose) (:reason (second decisions))))
      (is (= (ir/interpret p args) (ir/interpret program args)))
      (let [d (r/vjp p {:wrt '[start]})]
        (is (= (ir/interpret d (conj args 1.0))
               (ir/interpret (fusion/fuse d) (conj args 1.0))))))))

(deftest terminal-only-scan
  (doseq [n [0 1 65] order [:left :right]]
    (let [[tag facts [step]] (chain n order order 0.0 '[a])
          p (list tag (-> facts (update :values select-keys '[x start a y])
                          (update :equations select-keys '[s0])) [step] '[a])
          {:keys [program removed]} (fusion/inspect p)
          args [(vec (repeat n 0.25)) -0.0]]
      (is (= '[y] removed))
      (is (= (bits (ir/interpret p args)) (bits (ir/interpret program args))))
      (is (= program (fusion/fuse program))))))

;; Map producers. Programs over sizes n and m, inputs x y [n], z [m],
;; start [] and idx [n] (long); regions with short operation names.

(def ^:private ops
  '{+ raster.numeric/+ * raster.numeric/* - raster.numeric/- / raster.numeric//
    < raster.numeric/< >= raster.numeric/>= == raster.numeric/== max raster.numeric/max min raster.numeric/min})

(defn- over [extent] {:extent extent})

(defn- fold [order inits]
  (assoc (over 'n) :order order :identities inits :dtypes (mapv (constantly :double) inits)))

(defn- shapes [[_ results kind {:keys [extent identities]}]]
  (map-indexed (fn [j r] [r (if (or (#{'reduce 'scalar} kind) (< j (count identities))) [] [extent])])
               results))

(defn- operation
  "The operation of an equation in the notation of `program`."
  [[_ _ kind {:keys [extent] :as attrs} arrays captures params outs]]
  (let [axis [['i extent]] through '[(at idx [i])] same '(lambda [u] (region [] [u]))
        reads (fn [at] (into (mapv #(vector % at) arrays) (map #(vector % [])) captures))
        lambda (list 'lambda params (list 'region [] (clojure.walk/postwalk-replace ops outs)))]
    (case kind
      gather (list 'map {:axes axis} [[(first arrays) through]] same)
      scatter-add (list 'scatter-add {:axes axis :to through} [[(first arrays) '[i]]] same)
      scalar (list 'map {:axes []} (reads []) lambda)
      map (list 'map {:axes axis} (reads '[i]) lambda)
      (list kind (assoc (dissoc attrs :extent) :axes [] :over axis) (reads '[i]) lambda))))

(defn- program
  "Each equation as [id results kind attrs arrays captures parameters terms]. A `scalar` is a map over
  no axis, a `gather` one that reads the first array through the second, idx."
  [body outputs]
  (let [values (into '{x [n] y [n] z [m] start [] idx [n]} (mapcat shapes) body)]
    (list 'soac-program
          {:inputs '[x y z start idx] :effects #{} :sizes '[n m]
           :values (-> (update-vals values fixture/tensor) (assoc-in '[idx :dtype] :long))
           :equations (zipmap (map first body) (repeat {:effects #{} :aliases {}}))}
          (mapv (fn [[id results :as eq]] (list '= id results (operation eq))) body)
          outputs)))

(def ^:private sum-xy ['e0 '[a] 'map (over 'n) '[x y] [] '[x y] '[(+ x y)]])
(def ^:private square-sum ['e2 '[s] 'reduce (fold :left [0.5]) '[b] [] '[r b] '[(+ r (* b b))]])

(def cases
  "Each program, the reason per equation, the kinds after fusion and the
  values no longer materialized."
  {:map-map-map
   [(program [sum-xy ['e1 '[b] 'map (over 'n) '[a x] [] '[a x] '[(* a x)]]
              ['e2 '[c] 'map (over 'n) '[b a] [] '[b a] '[(- b a)]]] '[c])
    [:no-producer :compose :compose] '[map] '[a b]]
   :map-map-reduce
   [(program [sum-xy ['e1 '[b] 'map (over 'n) '[a x] [] '[a x] '[(* a x)]] square-sum] '[s])
    [:no-producer :compose :compose] '[reduce] '[a b]]
   :map-scan-reduce
   [(program [sum-xy ['e1 '[t u] 'scan (fold :left '[start]) '[a] [] '[c a] '[(+ c a) (* c a)]]
              ['e2 '[s] 'reduce (fold :left [-0.0]) '[u y] [] '[r u y] '[(+ r (* u y))]]] '[s t])
    [:no-producer :compose :compose] '[reduce] '[a u]]
   :two-consumers
   [(program [sum-xy ['e1 '[b] 'map (over 'n) '[a] [] '[a] '[(* a a)]]
              ['e2 '[s] 'reduce (fold :left [0.0]) '[a] [] '[r a] '[(+ r a)]]] '[b s])
    [:no-producer :compose :compose] '[scan] '[a]]
   :map-is-output
   [(program [sum-xy (assoc square-sum 4 '[a] 6 '[r a] 7 '[(+ r (* a a))])] '[s a])
    [:no-producer :compose] '[scan] '[]]
   ;; c joins the latest group (b's); a stays a row of its own map.
   :two-groups
   [(program [sum-xy ['e1 '[b] 'map (over 'n) '[y] [] '[y] '[(* y 3.0)]]
              ['e2 '[c] 'map (over 'n) '[a b] [] '[a b] '[(- a b)]]] '[c])
    [:no-producer :no-producer :compose] '[map map] '[b]]
   ;; A consumer reads arrays of its own extent only: a group over m never
   ;; meets one over n, so :extent is never reached by a valid program.
   :two-extents
   [(program [sum-xy ['e1 '[b] 'map (over 'm) '[z] [] '[z] '[(* z z)]]
              ['e2 '[c] 'map (over 'n) '[a] [] '[a] '[(+ a 1.0)]]
              ['e3 '[d] 'map (over 'm) '[b z] [] '[b z] '[(* b z)]]] '[c d])
    [:no-producer :no-producer :compose :compose] '[map map] '[a b]]
   ;; A scalar has no extent and starts its own group. It does not block
   ;; the join of b; d captures its result, produced after the anchor.
   :scalar-between
   [(program [sum-xy ['e1 '[g] 'scalar (over 1) '[start] [] '[v] '[(* v v)]]
              ['e2 '[b] 'map (over 'n) '[a] [] '[a] '[(+ a a)]]
              ['e3 '[d] 'map (over 'n) '[a] '[g] '[a v] '[(* a v)]]] '[b d g])
    [:no-producer :no-producer :compose :capture] '[map map map] '[]]
   ;; The maps take the scan's right order; the left fold does not join.
   :direction
   [(program [sum-xy ['e1 '[t u] 'scan (fold :right [0.5]) '[a] [] '[c a] '[(* c a) (+ c a)]]
              ['e2 '[s] 'reduce (fold :left [0.0]) '[u] [] '[r u] '[(+ r u)]]] '[s t])
    [:no-producer :compose :direction] '[scan reduce] '[a]]
   ;; What a map reads through a table goes into the only reader of the map, whose equation still reads at another place than its own.
   :gather
   [(program [sum-xy ['e1 '[p] 'gather (over 'n) '[a idx] [] nil nil]
              ['e2 '[b] 'map (over 'n) '[p] [] '[p] '[(* p p)]]] '[b])
    [:no-producer :index-map] '[map map] '[p]]})

(deftest map-producers
  (doseq [[label [p reasons kinds removed]] cases
          :let [{:keys [program decisions] :as result} (fusion/inspect p)]]
    (is (= reasons (mapv :reason decisions)) (pr-str label))
    (is (= kinds (mapv #(first (nth % 3)) (nth program 2))) (pr-str label))
    (is (= removed (:removed result)) (pr-str label))
    ;; An array result is a visible value; a group without carries has no order.
    (doseq [[_ _ ids [_ attrs]] (nth program 2)]
      (is (every? (set (concat (last program) (mapcat ir/operands (nth program 2))))
                  (drop (count (:identities attrs)) ids)) (pr-str label))
      (is (= (contains? attrs :order) (contains? attrs :identities)) (pr-str label)))))
