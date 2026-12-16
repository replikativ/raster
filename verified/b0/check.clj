(ns b0.check
  (:require [b0.model :as m]
            [clojure.test :refer [deftest is run-tests]]
            [raster.compiler.core.method-entry :as method]
            [raster.compiler.core.params-flatten :as tree]
            [raster.compiler.ir.buffer-view :as buffer]
            [raster.compiler.ir.distributed-plan :as plan]))

(deftest spans
  (let [a (buffer/allocation {:id :a :device :gpu :memory-space :device :byte-size 16})
        views (for [i (range 5) j (range i 5)]
                [[(* 4 i) (* 4 j)] (buffer/view a {:dtype :float :shape [(- j i)]
                                                   :byte-offset (* 4 i)})])]
    (doseq [[s v] views [t w] views]
      (is (= (m/overlap? s t) (buffer/overlaps? v w)))
      (doseq [x [:read :lease :write] y [:read :lease :write]]
        (let [[state] (m/reserve (m/allocation :a 16) x s)]
          (is (= (and (buffer/overlaps? v w) (boolean (some #{:write} [x y])))
                 (nil? (m/reserve state y t)))))))))

(deftest lifetime
  (let [[s a] (m/reserve (m/allocation :a 8) :lease [0 8])
        [s b] (m/reserve s :lease [0 4])
        [s r] (m/reserve s :read [4 8])
        p (-> s (m/step a :release) (m/step r :submit) (m/step r :uncertain))]
    (is (nil? (m/step p a :release)))
    (is (nil? (m/step p r :reject)))
    (is (nil? (m/step p r :release)))
    (is (nil? (m/reserve p :write [0 4])))
    (is (nil? (m/reserve p :write [4 8])))
    (let [q (m/step p b :release)]
      (is (nil? (m/close q)))
      (is (some? (m/reserve q :write [0 4])))
      (let [closed (m/close (m/step q r :complete))
            [fresh _] (m/reserve (m/reopen closed) :lease [0 8])]
        (is (nil? (m/reserve closed :read [0 4])))
        (is (some? fresh))
        (is (nil? (m/step fresh a :release)))))))

(deftest structured
  (let [spec '(HMap :mandatory {:z (Frozen A) :a (HVec [(Param A) B])} :complete? true)
        a (float-array [1]) value {:z a :a [a nil]}]
    (tree/validate-tree-spec! spec)
    (tree/assert-tree-shape! spec value)
    (is (= [[[:a 0] :param] [[:a 1] :plain] [[:z] :frozen]]
           (mapv (juxt :path :kind) (tree/flatten-spec spec))))
    (let [leaves (tree/flatten-value spec value)]
      (is (= [a nil a] leaves))
      (is (= value (tree/unflatten-value spec leaves))))
    (doseq [v [(assoc value :extra nil) (dissoc value :z) (assoc value :a [a])]]
      (is (thrown? Exception (tree/assert-tree-shape! spec v))))
    (doseq [s ['(HMap :mandatory {:a A} :complete? false) '(HMap :optional {:a A})]]
      (is (thrown? Exception (tree/validate-tree-spec! s))))))

(def ^:dynamic *example* (Object.))

(deftest guard
  (let [snapshot (method/var-snapshot #'*example*)
        world {:registry (Object.) :table 0 :body 0 :laws 0 :default :generic}
        entry (m/specialize world [:float])
        next-world (-> world (assoc-in [:methods [:float]] :specific) (update :table inc))]
    (is (method/same-var-snapshot? snapshot (method/var-snapshot #'*example*)))
    (binding [*example* (Object.)]
      (is (not (method/same-var-snapshot? snapshot (method/var-snapshot #'*example*)))))
    (is (= :generic (:method entry)))
    (is (= :specific (:method (m/specialize next-world [:float]))))
    (is (m/reusable? entry world [:float]))
    (is (not (m/reusable? entry world [:double])))
    (doseq [other [next-world (update world :body inc) (update world :laws inc)
                   (assoc world :registry (Object.))]]
      (is (not (m/reusable? entry other [:float]))))))

(deftest directed-route
  (let [topology (plan/topology
                  (mapv #(plan/device {:id % :memory-capacity-bytes 4096}) [:a :b :c])
                  [(plan/link {:id :ab :source :a :target :b :bandwidth-bytes-s 2e9 :latency-ns 10})
                   (plan/link {:id :bc :source :b :target :c :bandwidth-bytes-s 1e9 :latency-ns 20})])
        send (plan/transfer-step {:id :send :source :a :target :c :route [:ab :bc]
                                  :value :gradient :bytes 100})]
    (is (= 130 (plan/transfer-duration-ns topology send)))
    (is (thrown? Exception (plan/transfer-duration-ns topology (assoc send :route [:bc :ab]))))))

(deftest delivery-evidence
  (let [op (m/transfer (m/allocation :a 8) (m/allocation :b 8) 12 :v3 [0 8])
        k (:key op)
        sent (m/signal op k :source :complete)
        lost (m/signal sent k :target :uncertain)]
    (is (nil? (m/step (:target op) (nth k 2) :complete)))
    (is (some? (m/close (:source sent))))
    (is (false? (:ready? sent)))
    (is (false? (:ready? lost)))
    (is (nil? (m/close (:target lost))))
    (is (nil? (m/reserve (:target lost) :write [0 8])))
    (is (nil? (m/signal lost (assoc k 0 11) :target :complete)))
    (is (nil? (m/signal lost (assoc k 1 :v2) :target :complete)))
    (let [done (m/signal lost k :target :complete)]
      (is (:ready? done))
      (is (nil? (m/signal done k :target :complete))))
    (let [received (m/signal op k :target :complete)]
      (is (:ready? received))
      (is (nil? (m/close (:source received)))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'b0.check)]
    (when (pos? (+ fail error)) (System/exit 1))))
