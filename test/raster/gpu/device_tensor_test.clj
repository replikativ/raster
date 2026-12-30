(ns raster.gpu.device-tensor-test
  "Flat resident storage, a checked map grid, and ordered folds within each cell."
  (:refer-clojure :exclude [aget])
  (:require [clojure.test :refer [deftest is]]
            [raster.arrays :refer [aget]]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.execution :as execution]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.forward :as forward]
            [raster.compiler.passes.reverse :as rev]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.stage :as stage]
            [raster.core :refer [deftm]]
            [raster.gpu.device :as d]
            [raster.numeric :as n]
            [raster.tensor :as t :refer [tabulate dim]]))

(defn- on-device [run]
  (when-let [gpu (try (d/open) (catch clojure.lang.ExceptionInfo e (println "CUDA unavailable" (ex-message e)) nil))]
    (with-open [gpu gpu] (run gpu))))

(defn- loaded [gpu p width]
  (let [f (d/load gpu p {:permissions #{} :map-width width})]
    (when-not (fn? f) (throw (ex-info "Unexpected decline" f)))
    f))

(deftest each-cell-keeps-its-fold
  (on-device
   (fn [gpu]
     (doseq [label [:product :smooth]
             :let [[p arguments] (axes/cases label)]
             width [1 32 128]
             :let [f (loaded gpu p width)]
             shape (conj axes/extents [3 5 0] [17 7 9])
             :let [xs (apply arguments shape)
                   expected (mapv ir/data (ir/interpret p xs))
                   args (mapv #(if (number? %) % (d/put gpu %)) (lt/native p xs))
                   outputs (apply f args)]]
       (is (= (lt/bits expected) (lt/bits (mapv d/fetch outputs))) (str label shape width))
       (run! d/release! (remove number? (concat args outputs)))))))

;; Reflecting boundaries. Each ensemble member has its own diffusivity.
(deftm step-plane (All [T] [u :- (Tensor T 3) rates :- (Array T)] :- (Tensor T 3)
  (tabulate [b (dim u 0) i (dim u 1) j (dim u 2)]
    (let [c (aget u b i j)
          x (n/+ (t/aget-or u b (- i 1) j (aget u b i j)) (t/aget-or u b (+ i 1) j (aget u b i j)))
          y (n/+ (t/aget-or u b i (- j 1) (aget u b i j)) (t/aget-or u b i (+ j 1) (aget u b i j)))]
      (n/+ c (n/* (aget rates b) (n/- (n/+ x y) (n/* 4.0 c))))))))

(defn- host-step [u k rows columns]
  (let [at (fn [i j] (u (+ (* columns (max 0 (min (dec rows) i))) (max 0 (min (dec columns) j)))))]
    (vec (for [i (range rows) j (range columns)]
           (let [c (at i j)]
             (+ c (* k (- (+ (+ (at (dec i) j) (at (inc i) j)) (+ (at i (dec j)) (at i (inc j)))) (* 4.0 c)))))))))

(defn- trajectory
  "Keep only block starts on the forward traversal. Replay each block up to
  its last input during the reverse traversal. Count live primal states,
  excluding the extra primal returned by the VJP, seeds and workspace."
  [gpu step back initial observed rates steps block]
  (let [live (atom 1) peak (atom 1) calls (atom 0)
        upload #(d/put gpu (double-array %))
        advance (fn [x] (let [y (step x)]
                          (swap! calls inc)
                          (swap! peak max (swap! live inc))
                          y))
        drop-state (fn [x] (is (d/release! x)) (swap! live dec))
        [last-state saved]
        (loop [i 0 x (upload initial) saved []]
          (if (= i steps)
            [x saved]
            (let [y (advance x) keep? (zero? (mod i block))]
              (when-not keep? (drop-state x))
              (recur (inc i) y (if keep? (conj saved [i x]) saved)))))
        terminal (vec (d/fetch last-state))
        residual (mapv - terminal observed)]
    (drop-state last-state)
    (loop [blocks (rseq saved) seed (upload residual) gradient (mapv (constantly 0.0) rates)]
      (if-let [[i start] (first blocks)]
        (let [states (vec (take (min block (- steps i)) (iterate advance start)))
              [seed gradient]
              (reduce (fn [[dy total] x]
                        (let [[primal dx dk] (back x dy)
                              total (mapv + total (d/fetch dk))]
                          (run! d/release! [dy dk primal])
                          (drop-state x)
                          [dx total]))
                      [seed gradient] (rseq states))]
          (recur (next blocks) seed gradient))
        (do (d/release! seed)
            (is (zero? @live))
            {:terminal terminal :gradient gradient :peak @peak :replayed (- @calls steps)})))))

(deftest resident-diffusion-and-its-pullback
  (on-device
   (fn [gpu]
     (let [p (:program (stage/stage #'step-plane {:dtype :double}))
           step (loaded gpu p 32)
           reverse (rev/vjp p)
           back (loaded gpu reverse 64)
           rows 5 columns 7 cells (* rows columns)
           initial (mapv #(Math/sin (double %)) (range cells))
           observed (mapv #(Math/cos (double %)) (range cells))
           rates [0.05 0.125 0.2] steps 17
           solve #(nth (iterate (fn [u] (host-step u % rows columns)) initial) steps)
           loss (fn [rate] (let [r (mapv - (solve rate) observed)] (* 0.5 (reduce + (map * r r)))))
           h 1e-6
           diff #(/ (- (loss (+ % h)) (loss (- % h))) (* 2 h))
           k (d/put gpu (double-array rates))
           repeat-planes #(vec (apply concat (repeat (count rates) %)))
           run (fn [block] (trajectory gpu #(step % k (count rates) rows columns)
                                       #(back %1 k %2 (count rates) rows columns)
                                       (repeat-planes initial) (repeat-planes observed) rates steps block))
           ;; Each reverse call holds one plane stack, the rates and one
           ;; seed, plus fresh outputs and workspace. Earlier saved states
           ;; are distinct allocations outside that invocation.
           {:keys [schedule module]} (d/lower gpu reverse {:permissions #{} :map-width 64})
           [_ {:keys [inputs values where]}] reverse
           n (* cells (count rates))
           sizes (ir/flat-sizes values where inputs [n (count rates) n]
                                (zipmap (ir/given-sizes reverse) [(count rates) rows columns]))
           capacities (d/pool-capacities (execution/plan schedule module sizes (d/cut gpu)))
           predicted (fn [block]
                       (let [retained (apply max (for [i (range 0 steps block)]
                                                   (+ (quot i block) (dec (min block (- steps i))))))]
                         (+ (reduce + (vals capacities)) (* retained (capacities (first inputs))))))
           retained (d/measure-memory gpu #(run 1))
           replay (d/measure-memory gpu #(run 4))
           full (:result retained) segmented (:result replay)
           results (juxt :terminal :gradient)
           actual (partition cells (:terminal full))]
       (is (= (lt/bits (results full)) (lt/bits (results segmented))))
       (is (= (mapv predicted [1 4]) (mapv #(get-in % [:peak :in-use]) [retained replay])))
       (is (< (get-in replay [:peak :in-use]) (get-in retained [:peak :in-use])))
       (doseq [profile [retained replay]]
         (is (= (get-in profile [:start :in-use]) (get-in profile [:end :in-use]))))
       (is (= [18 7] (mapv :peak [full segmented])))
       (is (= [0 12] (mapv :replayed [full segmented])))
       (is (= (lt/bits (mapv solve rates)) (lt/bits actual)))
       (doseq [plane actual] (is (< (abs (- (reduce + plane) (reduce + initial))) 1e-12)))
       (doseq [[g want] (map vector (:gradient full) (map diff rates))]
         (is (< (abs (- g want)) 1e-7) [g want]))
       (d/release! k)))))

(def ^:private right-scan
  (axes/program '[n k] '[u weights] '{u [n k] weights [k] s [n] w [n k]}
                '[[e [s w] (scan {:axes [[i n]] :over [[j k]] :order :right :identities [0.5] :dtypes [:double]}
                                 [[u [i j]] [weights [j]] [weights [(- j 1)] -1.0]]
                                 (lambda [r a b c]
                                   (region [(let-value q :double (raster.numeric/- r (raster.numeric/* a (raster.numeric/+ b c))))]
                                           [q q])))]]
                '[s w]))

(deftest ordered-shared-reads
  (on-device
   (fn [gpu]
     (doseq [[p arguments] [(axes/cases :product)
                            [right-scan (fn [n _ k]
                                          [(ir/tensor [n k] (mapv #(Math/cos (double %)) (range (* n k))))
                                           (mapv double (range k))])]]
             [width depth] [[3 7] [32 4] [64 1]]
             :let [f (d/load gpu p {:permissions #{} :map-width width :tiles {'e depth}})]
             dims [[0 3 2] [5 0 1] [3 5 0] [7 9 13] [33 65 8] [3 2 1]]
             :let [xs (apply arguments dims)
                   args (mapv #(if (number? %) % (d/put gpu %)) (lt/native p xs))
                   out (apply f args)]]
       (is (= (lt/bits (mapv ir/data (ir/interpret p xs))) (lt/bits (mapv d/fetch out))) [width depth dims])
       (run! d/release! (remove number? (concat args out)))))))

(deftest shared-reads-distinguish-the-sign-of-zero
  (on-device
   (fn [gpu]
     (let [p (axes/program [] '[x] '{x [1] s [5]}
                           '[[e [s] (reduce {:axes [[j 5]] :over [[l 1]] :order :left :identities [1.0] :dtypes [:double]}
                                           [[x [(- l 1)] 0.0] [x [(- l 1)] -0.0]]
                                           (lambda [acc a b] (region [] [(raster.numeric/- b a)])))]] '[s])
           f (d/load gpu p {:permissions #{} :tiles {'e 3}})
           x (d/put gpu (double-array [1.0]))
           y (f x)]
       (is (= (lt/bits [[-0.0 -0.0 -0.0 -0.0 -0.0]]) (lt/bits [(d/fetch y)])))
       (run! d/release! [x y])))))

(deftest cooperative-diffusion-pullback
  (on-device
   (fn [gpu]
     (let [p (rev/vjp (:program (stage/stage #'step-plane {:dtype :float})))
           f (d/load gpu p {:permissions #{:reassociate}})
           plan (:schedule (meta f))]
       (is (some :domain (:launches plan)))
       ;; Distinct planes, boundary reads, an incomplete round and multiple
       ;; groups per plane. Compare the exact tree, including rounding.
       (doseq [[b r c :as dims] [[0 2 3] [3 2 0] [2 1 1] [3 5 7] [2 65 67]]
               :let [cells (* b r c)
                     data (fn [f] (ir/tensor dims (mapv #(float (f (double %))) (range cells))))
                     xs [(data #(Math/sin %)) (mapv #(float (* 0.05 %)) (range b)) (data #(Math/cos %))]
                     ref (schedule/interpret plan xs (d/cut gpu) nil)
                     args (mapv #(if (number? %) % (d/put gpu %)) (lt/native p xs))
                     out (apply f args)]]
         (try (is (= (lt/bits (mapv ir/data ref)) (lt/bits (mapv d/fetch out))) dims)
              (finally (run! d/release! (remove number? (concat args out))))))))))

(deftest optional-tangent-of-a-row-sum
  (on-device
   (fn [gpu]
     (let [p (forward/jvp
              (axes/program '[n k] '[u] '{u [n k] s [n]}
                            '[[e [s] (reduce {:axes [[i n]] :over [[j k]] :order :right :identities [7.0] :dtypes [:double]}
                                             [[u [i j]]] (lambda [c x] (region [] [(raster.numeric/+ c x)])))]] '[s]))]
       (doseq [permissions [#{} #{:reassociate}]
               :let [f (d/load gpu p {:permissions permissions})
                     plan (:schedule (meta f))]]
         (is (fn? f))
         (when (permissions :reassociate)
           (is (some :presence (get-in plan [:launches 0 :carries]))))
         ;; The synthetic flag remains private even on the ordered path.
         (doseq [k [0 1 256 257 4101]
                 :let [data #(ir/tensor [3 k] (vec %))
                       xs [(data (repeat (* 3 k) 1.0))
                           (data (mapcat #(repeat k %) [-0.0 ##Inf 1.0]))]
                       args (mapv #(if (number? %) % (d/put gpu %)) (lt/native p xs))
                       out (apply f args)]]
           (try (is (= (lt/bits (mapv ir/data (ir/interpret p xs))) (lt/bits (mapv d/fetch out))) [permissions k])
                (finally (run! d/release! (remove number? (concat args out)))))))))))
