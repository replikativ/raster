(ns contraction-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [joint :as j] [joint-contraction :as c] [contraction-cuda :as cuda]
            [contraction-fixtures :refer [projection request]]))

(def device {:sm 86 :warp-size 32 :max-threads 1024 :max-shared 49152 :max-grid 65535})

(defn decline [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (or (:declined (ex-data e)) (throw e)))))

(defn coordinates [extents]
  (reduce (fn [prefixes n] (for [p prefixes i (range n)] (conj p i))) [[]] extents))

(defn index [digits strides] (reduce + (map * digits strides)))

(deftest projection-digits
  ;; Independent oracle for all input and result addresses, including
  ;; repeated periods, broadcast, scalar outputs and incompatible cuts.
  (doseq [length [1 8 12 24]
          :let [axes (for [s (range 1 (inc length)) g (range 1 (inc length))
                           :when (zero? (rem length (* s g)))]
                       (j/projection s g length))]
          a axes b axes
          :let [g (j/program [(:groups a) length]
                             (fn [emit [x y]]
                               [(emit :scatter [(emit :multiply [(emit :gather [x] a) y] nil)] b)]))
                ir (try (c/recover g) (catch clojure.lang.ExceptionInfo e (:declined (ex-data e))))
                cuts (sort [1 (:stride a) (* (:stride a) (:groups a))
                            (:stride b) (* (:stride b) (:groups b)) length])]]
    (if (every? zero? (map rem (rest cuts) cuts))
      (is (= (mapv (fn [i] [(j/group-at a i) i (j/group-at b i)]) (range length))
             (mapv (fn [digits] (mapv #(index digits %) (conj (mapv :strides (:operands ir)) (:result ir))))
                   (coordinates (:extents ir)))))
      (is (= :unaligned-axes ir)))))

(deftest contracts
  (let [g (projection 48 160)
        req (request device 24 cuda/mma-policy)
        p (cuda/plan g req)
        reject (fn [r] (decline #(cuda/plan g r)))]
    (is (= [24 48 160] (get-in p [:ir :extents])))
    (is (= [[0 160 1] [160 0 1]] (mapv :strides (get-in p [:ir :operands]))))
    (is (= [1 24 0] (get-in p [:ir :result])))
    (is (= (:schedule p) (:schedule (cuda/plan (update-in g [:nodes 3 1] #(vec (reverse %))) req))))
    (is (= :arithmetic (reject (assoc req :arithmetic {:sum-policy :unordered}))))
    (is (= :arithmetic (reject (assoc-in req [:arithmetic :sum-policy] :ordered))))
    (is (= :precision (reject (assoc-in req [:ports 0 :encoding] :plain))))
    (is (= [false true] (get-in (cuda/plan g (assoc-in req [:ports 0 :layout] :interleaved)) [:schedule :transpose])))
    (is (= :strides (reject (assoc-in req [:ports 1 :layout] :lane-major))))
    (is (= :device (reject (assoc-in req [:device :sm] 75))))
    (is (= :resources (reject (assoc-in req [:device :max-shared] 511))))
    (is (= :resources (reject (assoc-in req [:device :max-grid] 1))))
    (is (= :fragment (reject (assoc req :lanes 17))))
    (is (= :fragment (decline #(cuda/plan (projection 48 161) req))))
    (is (= :product (decline #(cuda/plan (assoc-in g [:nodes 3 0] :add) req))))
    (let [extra (j/extend-graph g (fn [emit]
                                    [(emit :scatter [(emit :multiply [3 1] nil)]
                                           (j/projection 160 48 (* 48 160)))]))]
      (is (= :operand (decline #(cuda/plan extra req)))))))

(deftest coverage
  (doseq [m [64 128] k [32 160 384] n [8 24 32] threads [32 64 128] grid [2 4 8]
          :let [req (request (assoc device :max-threads threads :max-grid grid) n cuda/mma-policy)
                {:keys [blocks rows warps fragments shared-bytes stripe-elements stripe-step]}
                (:schedule (cuda/plan (projection m k) req))]]
    (is (= m (* blocks rows)))
    (is (and (<= blocks grid) (<= (* 32 warps) threads)))
    (is (= shared-bytes (* 4 warps rows n)))
    (is (= (* rows n) (* 16 8 (count fragments))))
    (is (= (range k)
           (sort (for [w (range warps) start (range (* stripe-elements w) k stripe-step)
                       i (range stripe-elements)] (+ start i)))))))

(defn evaluate [{:keys [extents result operands]} env]
  (let [coords (coordinates extents)
        size (inc (index (mapv dec extents) result))]
    (reduce (fn [out ds]
              (update out (index ds result) +
                      (apply * (for [{:keys [port strides]} operands]
                                 ((env port) (index ds strides))))))
            (vec (repeat size 0.0)) coords)))

(deftest seeded-transpose
  ;; Compare with the independent, per-lane reverse pass. Only the weight
  ;; is shared, so only its cotangents must be added across lanes.
  (doseq [m [2 3] k [3 5] n [1 2 7] layout [:lane-major :interleaved]]
    (let [graph (dissoc (projection m k) :dtype)
          pull (:joint (j/derive graph [0 1] :pull))
          data (fn [count] (mapv #(double (- (mod % 11) 4)) (range count)))
          w (data (* m k)) x (data (* n k)) seed (data (* m n))
          env {0 x 1 w :seed seed}
          ir (c/bind-batch (c/recover graph) n {0 {:layout layout :encoding :plain}
                                                1 {:layout :shared :encoding :plain}})
          lane (fn [xs width i]
                 (mapv #(xs (if (= layout :lane-major) (+ (* width i) %) (+ i (* n %))))
                       (range width)))
          results (for [i (range n)]
                    (j/run pull [(lane x k i) w (mapv #(seed (+ (* n %) i)) (range m))]))
          pack (fn [rows order]
                 (vec (mapcat identity (if (= order :lane-major) rows (apply mapv vector rows)))))]
      (is (= (pack (map first results) :interleaved) (evaluate ir env)))
      (is (= (pack (map second results) layout) (evaluate (c/pullback ir 0 :plain) env)))
      (is (= (apply mapv + (map last results)) (evaluate (c/pullback ir 1 :plain) env))))))

(deftest pullback-scheduling
  (let [g (projection 64 96)
        req (request device 32 cuda/mma-policy)
        pull #(assoc req :pull {:port % :seed-encoding :bf16})
        plan #(:schedule (cuda/compile-best g %))]
    (is (= [32 96 64] (:shape (plan (pull 0)))))
    (is (= [64 96 32] (:shape (plan (pull 1)))))
    (is (= [true true] (:transpose (plan (pull 0)))))
    (is (:swap? (plan (assoc (pull 0) :lanes 8))))
    (is (= 1 (:warps (plan (pull 1)))))
    (is (= [false true] (:transpose (plan (pull 1)))))
    (is (= :fragment (:fallback (plan (assoc (pull 1) :lanes 7)))))
    (is (= :resources (:fallback (plan (assoc-in req [:device :max-shared] 100)))))
    (is (= :precision (decline #(plan (assoc-in (pull 0) [:pull :seed-encoding] :plain)))))
    (is (= :precision (decline #(plan (assoc-in (pull 1) [:ports 1 :encoding] :q8-signed-32)))))
    (doseq [n [8 16 24 40 56 72]]
      (let [{:keys [padded-k warps stripe-step fallback]} (plan (assoc (pull 1) :lanes n))]
        (is (nil? fallback))
        (is (<= n padded-k (+ n 31)))
        (is (= (range n)
               (sort (for [w (range warps) start (range (* 32 w) padded-k stripe-step)
                           item (range 32) :when (< (+ start item) n)]
                       (+ start item)))))))
    (is (= :request (decline #(plan (dissoc (pull 1) :arithmetic)))))
    (is (= :active-inputs (decline #(plan (pull 2)))))
    (doseq [n [8 24 32 40 64 96]]
      (let [{:keys [blocks rows cols fragments]} (plan (assoc req :lanes n))]
        (is (= (* 64 n) (* blocks rows cols)))
        (is (= (* rows cols) (* 128 (count (distinct fragments)))))))))

(let [result (run-tests 'contraction-cases)]
  (shutdown-agents)
  (when (pos? (+ (:fail result) (:error result))) (System/exit 1)))
