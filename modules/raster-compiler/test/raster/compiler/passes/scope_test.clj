(ns raster.compiler.passes.scope-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.compose :as compose]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.execution :as execution]
            [raster.compiler.passes.execution-test :as execution-test]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.reverse-test :as fixture]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.scope :as scope]
            [raster.runtime.owner :as owner]))

(defn artifact [p]
  (let [s (schedule/device p #{} nil 8)]
    (when (:declined s) (throw (ex-info "Schedule refused" s)))
    [s (kernel/module s :cuda-c 8) {} {:width 8 :limit 4}]))

(defn- reason [f & args]
  (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(defn- interpret
  "Replay the placed program at whole-buffer granularity. Scratch
  overwrites any previous occupant, even for a scalar-only call."
  [{:keys [calls slots inputs outputs]} programs args]
  (let [place #(get slots % %)
        env (reduce (fn [env {:keys [callee args results fresh]}]
                      (let [xs (mapv (comp env place) args)
                            ys (ir/interpret (programs callee) xs)]
                        (into (assoc env (place (first fresh)) ::clobbered)
                              (map vector (map place results) ys))))
                    (zipmap inputs args) calls)]
    (mapv (comp env place) outputs)))

(defn twice [n]
  (axes/program [] '[x] {'x [n] 'y [n]}
                [['e '[y] (list 'map {:axes [['i n]]} '[[x [i]]]
                                '(lambda [a] (region [] [(raster.numeric/+ a a)])))]] '[y]))

(def pair '{:inputs [x] :calls [[[a] :double [x]] [[b] :double [a]]] :outputs [b a]})

(deftest lexical-escape
  (let [tree {:inputs '[x] :calls [['[a b] pair '[x]] ['[c d] pair '[a]] ['[e] :double '[b]]]
              :outputs '[e c x e]}
        programs {:double (twice 2)} artifacts (update-vals programs artifact)
        {:keys [slots capacities] :as plan} (scope/plan artifacts tree)
        verify #(scope/verify! % artifacts tree)]
    (is (= [[4.0 8.0] [16.0 32.0] [1.0 2.0] [4.0 8.0]] (interpret plan programs [[1.0 2.0]])))
    (is (= plan (verify plan)))
    (is (vector? (:calls (verify (update plan :calls seq)))))
    (is (= :artifact (reason scope/plan {:double {}} tree)))
    (is (= :target (reason scope/plan (update-in artifacts [:double 1] dissoc :target) tree)))
    (is (= :symbolic-extent (reason scope/pullbacks axes/product {} 1 false)))
    (is (< (count capacities) (count slots)))
    (is (= :overlap (reason verify (assoc-in plan [:slots [2 'y]] (slots [0 'y])))))
    (is (= :capacity (reason verify (assoc-in plan [:capacities (slots [0 'y])] 1))))
    (is (= :stale (reason verify (update plan :outputs pop))))
    (is (= :unbound (reason scope/plan artifacts (assoc tree :outputs '[y]))))
    (is (= :port (reason scope/plan (assoc artifacts :bad (artifact (twice 3)))
                         (assoc-in tree [:calls 2 1] :bad))))
    (is (= :destination (reason scope/plan {:double (artifact (ir/place (twice 2) 'y 'x))} tree)))))

(deftest nested-reverse
  (let [p (fixture/recurrence 4 :left)
        args [[0.5 -0.25 0.75 1.0] 0.5 [0.0 0.0 0.0 0.0]]
        seeds [1.0 -0.5 [0.5 1.0 1.5 2.0] 2.0]
        d (reverse/vjp p)]
    (doseq [[p args seeds] [[p args seeds] [d (into args seeds) (ir/interpret d (into args seeds))]]
            :let [joint (reverse/vjp p)
                  count-primal (count (last p))
                  run #(ir/interpret joint (into args %))
                  second-seed (mapv #(if (number? %) 2.0 (mapv - %)) seeds)
                  expected (into (run seeds) (drop count-primal (run second-seed)))]
            [n escape?] [[0 true] [1 false] [2 true] [2 false]]
            {:keys [scope programs]} (scope/pullbacks p {} n escape?)]
      (let [artifacts (update-vals programs artifact)
            plan (scope/plan artifacts scope)
            xs (into args (apply concat (take n [seeds second-seed])))
            ys (interpret plan programs xs)
            main (+ count-primal (* n (count args)))
            env (drop main ys)]
        (is (= (take main expected) (take main ys)))
        (is (= plan (scope/verify! plan artifacts scope)))
        (when escape?
          (is (= (drop count-primal (run seeds))
                 (ir/interpret (:backward programs) (vec (concat env seeds))))))))))

(defn- repeated-scope [n body params init]
  (let [state #(if (zero? %) init (mapv (fn [x] [% x]) init))]
    {:inputs (into params init)
     :calls (mapv (fn [i] [(state (inc i)) body (into params (state i))]) (range n))
     :outputs (state n)}))

(defn adjoint-examples []
  ;; At an accepted finite fixed point, solve the transpose
  ;; system by contraction, then apply the parameter VJP. The state seen
  ;; by every application of Dg is the same z*, never a solver iterate.
  (let [diagonal (axes/program [] '[z t] '{z [2] t [2] y [2]}
                               '[[e [y] (map {:axes [[i 2]]} [[z [i]] [t [i]]]
                                             (lambda [x a] (region [] [(raster.numeric/+ 1.0 (raster.numeric/* a x))])))]] '[y])
        ;; g(z,t) = [t0 + z1/2, t1]. Applying J instead of its
        ;; transpose would yield [2, 2] for seed [1, 2].
        coupled (axes/program [] '[z t] '{z [2] t [2] y [2]}
                              '[[e [y] (map {:axes [[i 2]]} [[z [(+ i 1)] 0.0] [t [i]]]
                                            (lambda [x a] (region [] [(raster.numeric/+ a (raster.numeric/* 0.5 x))])))]] '[y])
        add (axes/program [] '[x y] '{x [2] y [2] s [2]}
                          '[[e [s] (map {:axes [[i 2]]} [[x [i]] [y [i]]]
                                        (lambda [a b] (region [] [(raster.numeric/+ a b)])))]] '[s])
        body '{:inputs [z theta v lambda]
               :calls [[[y dz dt] :pull [z theta lambda]] [[next] :add [v dz]]]
               :outputs [next]}
        tree (fn [n] {:inputs '[z t v init]
                      :calls [['[lambda] (repeated-scope n body '[z theta v] '[lambda]) '[z t v init]]
                              '[[y dz dt] :pull [z t lambda]]]
                      :outputs '[dt]})
        seed [1.0 2.0]
        fixed [2.0 0.8]]
    (for [[g z theta expected] [[diagonal fixed [0.5 -0.25] (mapv * seed fixed fixed)]
                               [coupled [2.0 2.0] [1.0 2.0] [1.0 2.5]]]]
      {:update g :programs {:pull (reverse/vjp g) :add add} :tree tree
       :args [z theta seed [0.0 0.0]] :expected expected})))

(deftest implicit-adjoint
  (doseq [{:keys [update programs tree args expected]} (adjoint-examples)
          :let [artifacts (update-vals programs artifact)
                plan (scope/plan artifacts (tree 64))
                [grad] (interpret plan programs args)]]
    (is (= [(first args)] (ir/interpret update (subvec args 0 2))))
    (is (= (:capacities (scope/plan artifacts (tree 8))) (:capacities plan)))
    (is (= 2 (count grad)))
    (is (every? #(< (abs %) 1e-14) (map - grad expected)))))

(def adapter
  ;; W + A B, with frozen 2x2 W and rank one factors.
  (axes/program [] '[w a b] '{w [2 2] a [2] b [2] y [2 2]}
                '[[e [y] (map {:axes [[i 2] [j 2]]} [[w [i j]] [a [i]] [b [j]]]
                              (lambda [x u v] (region [] [(raster.numeric/+ x (raster.numeric/* u v))])))]] '[y]))

(def adam
  ;; One functional Adam update, with bias corrections supplied per step.
  (axes/program [] '[x g m v cm cv] '{x [2] g [2] m [2] v [2] cm [] cv [] y [2] mm [2] vv [2]}
                '[[e [y mm vv]
                   (map {:axes [[i 2]]} [[x [i]] [g [i]] [m [i]] [v [i]] [cm []] [cv []]]
                        (lambda [a d p q c h]
                          (region [(let-value m1 :double (raster.numeric/+ (raster.numeric/* 0.9 p) (raster.numeric/* 0.1 d)))
                                   (let-value v1 :double (raster.numeric/+ (raster.numeric/* 0.99 q)
                                                                           (raster.numeric/* 0.01 (raster.numeric/* d d))))
                                   (let-value m2 :double (raster.numeric// m1 c))
                                   (let-value v2 :double (raster.numeric// v1 h))]
                                  [(raster.numeric/- a (raster.numeric// (raster.numeric/* 0.01 m2)
                                                                         (raster.numeric/+ (raster.math/sqrt v2) 1.0E-8)))
                                   m1 v1])))]] '[y mm vv]))

(deftest frozen-base-and-adam
  (let [p (reverse/vjp adapter {:wrt '[a b]})
        programs {:grad p :adam adam}
        ;; Two independent parameter groups call the same implementation.
        step '{:inputs [w a b ma va mb vb dy cm cv]
               :calls [[[y da db] :grad [w a b dy]]
                       [[ax am av] :adam [a da ma va cm cv]]
                       [[bx bm bv] :adam [b db mb vb cm cv]]]
               :outputs [ax bx am av bm bv]}
        tree {:inputs '[w a b ma va mb vb dy c1 h1 c2 h2]
              :calls [['[x y m v r s] step '[w a b ma va mb vb dy c1 h1]]
                      ['[u z j k l n] step '[w x y m v r s dy c2 h2]]]
              :outputs '[w u z j k l n]}
        a [1.0 2.0] b [0.5 1.5] zeros [0.0 0.0]
        w (ir/tensor [2 2] [10.0 11.0 12.0 13.0])
        dy (ir/tensor [2 2] [1.0 0.0 0.0 1.0])
        plan (scope/plan (update-vals programs artifact) tree)
        [base & outputs] (interpret plan programs [w a b zeros zeros zeros zeros dy 0.1 0.01 0.19 0.0199])
        update-one (fn [x d m v c h]
                     (let [m (+ (* 0.9 m) (* 0.1 d)) v (+ (* 0.99 v) (* 0.01 d d))]
                       [(- x (/ (* 0.01 (/ m c)) (+ (Math/sqrt (/ v h)) 1e-8))) m v]))
        expected (for [[a b] (map vector a b)]
                   (let [[x m v] (update-one a b 0 0 0.1 0.01)
                         [y r s] (update-one b a 0 0 0.1 0.01)
                         [u j k] (update-one x y m v 0.19 0.0199)
                         [z l n] (update-one y x r s 0.19 0.0199)]
                     [u z j k l n]))]
    (is (= base w))
    (is (= (first (:inputs plan)) (first (:outputs plan))))
    (is (every? #(< (abs %) 1e-12) (map - (flatten outputs) (flatten (apply mapv vector expected)))))))

(deftest differentiate-through-adam
  ;; Two steps share the gradient. The first moments are needed by the
  ;; derivative of the second update, even when no caller exports them.
  (let [p (compose/chain adam adam '{x y g g m mm v vv} [])
        inputs [[1.0 2.0] [0.3 -0.9] [0.1 0.0] [0.05 0.03] 0.1 0.01 0.19 0.0199]
        seeds [[1.0 1.0] [0.0 0.0] [0.0 0.0]]
        loss #(reduce + (first (ir/interpret p %)))
        h 1e-6
        fd (mapv (fn [i] (/ (- (loss (update-in inputs [1 i] + h))
                               (loss (update-in inputs [1 i] - h))) (* 2 h))) [0 1])]
    (doseq [{:keys [programs scope]} (scope/pullbacks p {:wrt '[g]} 1 false)
            :let [plan (scope/plan (update-vals programs artifact) scope)
                  dx (last (interpret plan programs (into inputs seeds)))]]
      (is (= 2 (count dx)))
      (is (every? #(< (abs %) 1e-8) (map - dx fd))))))

(defn- admit-calls!
  "Check the planner with the runtime's real interval owner. Derive lease
  retirement from remaining consumers independently of the slot sweep."
  [{:keys [bytes external capacities slots inputs calls outputs]}]
  (let [roots (into external (map-indexed vector capacities))
        o (owner/owner roots)
        write #(vector (get slots % %) [0 (bytes %)])
        perform (fn [reads ids]
                  (let [op (owner/reserve! o reads (mapv write ids))]
                    (is (some? op))
                    (is (owner/signal! o op :submit))
                    (zipmap ids (owner/signal! o op :publish))))
        arrays (filterv bytes inputs)
        init (if (seq arrays) (perform [] arrays) {})
        live (reduce-kv
              (fn [env i {:keys [args fresh]}]
                (let [held (into env (perform (mapv env (filter bytes args)) fresh))
                      later (into (set outputs) (mapcat :args) (subvec calls (inc i)))
                      expired (remove later (keys held))]
                  (doseq [x expired] (is (owner/release! o (held x))))
                  (apply dissoc held expired)))
              init calls)]
    (is (= (set (filter bytes outputs)) (set (keys live))))
    (doseq [[id lease] live]
      (is (owner/holds? o lease))
      (is (not (owner/close! o (get slots id id))))
      (is (owner/release! o lease)))
    (doseq [id (keys roots)] (is (owner/close! o id)))))

(deftest physical-reservations
  (doseq [n [0 1 4] pulls [0 1 3]
          {:keys [scope programs]} (scope/pullbacks (fixture/recurrence n :left) {} pulls true)]
    (admit-calls! (scope/plan (update-vals programs artifact) scope)))
  (let [program (axes/program [] '[x] '{x [4]} [] '[x x])
        tree '{:inputs [a] :calls [[[x y] :alias [a]]] :outputs [x y a]}
        plan (scope/plan {:alias (artifact program)} tree)]
    (is (= 1 (count (:external plan))))
    (is (apply = (:outputs plan)))
    (admit-calls! plan)))

(deftest random-trees-and-slot-collisions
  ;; Producer fan-out, long gaps, repeated returns, aliases and dead calls.
  ;; Each invocation of the same subprogram has fresh local names.
  (let [programs {:double (twice 2) :alias (axes/program [] '[x] '{x [2]} [] '[x x])}
        artifacts (update-vals programs artifact)
        rng (java.util.Random. 633)
        pick #(nth % (.nextInt rng (count %)))
        found (volatile! 0)]
    (dotimes [_ 40]
      (let [[calls values] (reduce (fn [[calls values] _]
                                     (let [x (.nextInt rng (count values))
                                           v (values x)
                                           twice #(mapv + % %)
                                           [op result] (case (.nextInt rng 3)
                                                         0 [:double [(twice v)]]
                                                         1 [:alias [v v]]
                                                         [pair [(twice (twice v)) (twice v)]])
                                           ids (mapv #(+ % (count values)) (range (count result)))]
                                       [(conj calls [ids op [x]]) (into values result)]))
                                   [[] [[1.0 2.0] [3.0 4.0]]] (range 12))
            ;; Ensure both imports receive type evidence even when no
            ;; generated call refers to one of them.
            tree {:inputs [0 1] :outputs (vec (repeatedly 4 #(.nextInt rng (count values))))
                  :calls (into [['[a] :double [0]] ['[b] :double [1]]] calls)}
            {:keys [slots] :as plan} (scope/plan artifacts tree)
            bad (assoc-in plan [:slots (pick (vec (keys slots)))] (pick (vec (vals slots))))]
        (is (= (mapv values (:outputs tree)) (interpret plan programs (subvec values 0 2))))
        (if-let [failure (reason scope/verify! bad artifacts tree)]
          (do (vswap! found inc) (is (#{:capacity :overlap :unused-slot} failure)))
          (is (= (mapv values (:outputs tree)) (interpret bad programs (subvec values 0 2)))))))
    (is (> @found 10))))

(deftest joined-dependencies
  (let [a (artifact (twice 16))
        join #(execution/join (scope/prepare {:f a} %))
        {:keys [commands sinks]} (join '{:inputs [x] :calls [[[a] :f [x]] [[b] :f [a]]
                                                           [[c] :f [x]] [[d] :f [c]]] :outputs [d b]})]
    ;; c and a have no logical dependency. c reuses the slot last read
    ;; while producing b, so it must wait for b.
    (is (= [[] [0] [0 1] [2]] (mapv :waits commands)))
    (is (= [3] sinks))
    (is (= (second (:args (commands 0))) (second (:args (commands 2)))))
    (is (= [0 1] (:sinks (join '{:inputs [x] :calls [[[a] :f [x]] [[b] :f [x]]] :outputs [a b]})))))
  (let [p (fixture/recurrence 4 :left)
        tree '{:inputs [x c] :calls [[[a b v d] :p [x c x]]] :outputs [a v]}
        prepared #(scope/prepare {:p (artifact p)} %)]
    (is (= :scalar-boundary (:declined (execution/join (prepared tree)))))
    (is (seq (:commands (execution/join (prepared (assoc tree :outputs '[v]))))))))

(defn- accesses
  "Reconstruct physical reads and writes from local views, independent
  of the joined binding recipes."
  [{:keys [layout batches ports]}]
  (vec
   (mapcat
    (fn [{:keys [callee args fresh]}]
      (let [{:keys [commands views] :as batch} (batches callee)
            ids (merge (zipmap (ports callee) args) (zipmap (:fresh batch) fresh))]
        (for [{{:keys [parameters]} :launch} commands]
          (for [{:keys [name kind]} parameters :when (not= kind :scalar)
                :let [[root [a b]] (views name) id (ids root)] :when (< a b)]
            [(get (:slots layout) id id) a b (= kind :input)]))))
    (:calls layout))))

(defn- graph-safe? [prepared {:keys [commands sinks]}]
  (let [uses (accesses prepared)
        predecessors (reduce (fn [prev {:keys [waits]}]
                               (conj prev (into (set waits) (mapcat prev) waits))) [] commands)]
    (and (= (count commands) (count uses))
         (= (set (range (count uses))) (into (set sinks) (mapcat predecessors) sinks))
         (every? true?
                 (for [j (range (count uses)) i (range j)
                       [r a b read?] (uses i) [s c d other-read?] (uses j)
                       :when (and (= r s) (< a d) (< c b) (not (and read? other-read?)))]
                   (contains? (predecessors j) i))))))

(deftest all-physical-conflicts-ordered
  (doseq [{:keys [programs tree]} (adjoint-examples)
          :let [p (scope/prepare (update-vals programs artifact) (tree 6))
                graph (execution/join p)]]
    (is (graph-safe? p graph))
    (is (not (graph-safe? p (assoc graph :sinks []))))
    (is (not (graph-safe? p (update graph :commands #(mapv (fn [c] (assoc c :waits [])) %))))))
  (let [p (scope/prepare {:f (artifact (ir/bind-sizes execution-test/chain {'n 17}))}
                         '{:inputs [x] :calls [[[a b] :f [x x]] [[c d] :f [a b]]] :outputs [c d]})]
    (is (graph-safe? p (execution/join p)))))

(deftest materialized-scalar-ports
  (let [tree '{:inputs [x c] :calls [[[a b v d] :p [x c x]] [[h i j k] :p [v b x]]]
               :outputs [j a h h c]}
        artifacts {:p (artifact (fixture/recurrence 4 :left))}
        {:keys [layout modules] :as p} (scope/prepare artifacts tree true)
        graph (execution/join p)
        users (mapv (comp :parameters :launch) (:commands graph))
        kinds (mapv #(into {} (map (juxt :name :kind)) %) users)]
    (is (= layout (scope/verify! layout artifacts tree true)))
    (is (= :stale (reason scope/verify! layout artifacts tree)))
    (is (= 2 (count modules)))
    (is (= [:scalar :input] (mapv #(get % 'start) kinds)))
    (is (= 8 (get-in layout [:bytes [0 'v]])))
    (is (= 3 (count (:exports graph))))
    (is (= [0] (:waits (second (:commands graph)))))
    (is (graph-safe? p graph)))
  ;; Live and discarded scalar results need distinct storage plans, but
  ;; the input calling convention and compiled code are identical.
  (let [p (scope/prepare {:p (artifact (fixture/recurrence 4 :left))}
                         '{:inputs [x c] :calls [[[a b v d] :p [x c x]] [[h i j k] :p [v c x]]]
                           :outputs [j a]} true)]
    (is (= 2 (count (:batches p))))
    (is (= 1 (count (:modules p))))
    (is (graph-safe? p (execution/join p)))))

(deftest frozen-input-representation
  (let [program (fn [shape]
                  (axes/program [] '[x] {'x [:float shape] 'y [:float shape]}
                                [['e '[y] (list 'map {:axes [['i (first shape)] ['j (second shape)]]}
                                                '[[x [i j]]] '(lambda [a] (region [] [(raster.numeric/+ a a)])))]] '[y]))
        tree '{:inputs [x] :calls [[[u] :f [x]] [[v] :f [u]]] :outputs [v x x]}
        artifacts {:f (artifact (program [2 32]))}
        scaled {'x {:kind :scaled-int8 :block 32}}
        bf {'x {:kind :bf16}}]
    (doseq [join? [false true] [enc n] [[bf 128] [scaled 72]]]
      (let [{:keys [layout modules] :as prepared} (scope/prepare artifacts tree join? enc)]
        (is (= 2 (count modules)))
        (is (= n (get-in layout [:external [:input 'x]])))
        (is (= 256 (get-in layout [:external [1 'y]])))
        (is (= layout (scope/verify! layout artifacts tree join? enc)))
        (is (= :stale (reason scope/verify! layout artifacts tree join? {})))
        (is (= :stale (reason scope/verify! layout artifacts tree join? {'x {:kind :scaled-int8 :block 4}})))
        (is (= n (get-in (execution/join prepared) [:capacities [:input 'x]])))))
    (doseq [n [16 31 33]]
      (is (= :input-storage (reason scope/prepare {:f (artifact (program [2 n]))} tree true scaled))))
    (doseq [encoding [{'z {:kind :bf16}} {'x {:kind :f16}} {'x {:kind :scaled-int8 :block 0}}
                      {'x {:kind :bf16 :ignored true}} {'x nil}]]
      (is (= :input-storage (reason scope/prepare artifacts tree true encoding))))
    (is (= :input-storage (reason scope/prepare {:f (artifact (twice 2))} tree true bf)))))
