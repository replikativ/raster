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
        req (request device 24)
        p (cuda/plan g req)
        reject (fn [r] (decline #(cuda/plan g r)))]
    (is (= [24 48 160] (get-in p [:ir :extents])))
    (is (= [[0 160 1] [160 0 1]] (mapv :strides (get-in p [:ir :operands]))))
    (is (= [1 24 0] (get-in p [:ir :result])))
    (is (= (:schedule p) (:schedule (cuda/plan (update-in g [:nodes 3 1] #(vec (reverse %))) req))))
    (is (= :arithmetic (reject (assoc req :arithmetic {:sum-policy :unordered}))))
    (is (= :arithmetic (reject (assoc-in req [:arithmetic :sum-policy] :ordered))))
    (is (= :precision (reject (assoc-in req [:ports 0 :encoding] :plain))))
    (is (= :strides (reject (assoc-in req [:ports 0 :layout] :interleaved))))
    (is (= :strides (reject (assoc-in req [:ports 1 :layout] :lane-major))))
    (is (= :device (reject (assoc-in req [:device :sm] 75))))
    (is (= :resources (reject (assoc-in req [:device :max-shared] 1535))))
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
          :let [req (request (assoc device :max-threads threads :max-grid grid) n)
                {:keys [blocks rows warps fragments shared-bytes stripe-elements stripe-step]}
                (:schedule (cuda/plan (projection m k) req))]]
    (is (= m (* blocks rows)))
    (is (and (<= blocks grid) (<= (* 32 warps) threads)))
    (is (= shared-bytes (* 4 warps rows n)))
    (is (= (* rows n) (* 16 8 (count fragments))))
    (is (= (range k)
           (sort (for [w (range warps) start (range (* stripe-elements w) k stripe-step)
                       i (range stripe-elements)] (+ start i)))))))

(let [result (run-tests 'contraction-cases)]
  (shutdown-agents)
  (when (pos? (+ (:fail result) (:error result))) (System/exit 1)))
