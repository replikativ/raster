(ns raster.compiler.passes.workgroup-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixtures]
            [raster.compiler.passes.workgroup :as tree]))

(defn prefix [n order]
  (let [v (fixtures/tensor [n]) s (fixtures/tensor [])]
    (list 'soac-program
          {:inputs '[x start] :values {'x v 'start s 'sum s 'before v 'after v}
           :effects #{} :equations {'e {:effects #{} :aliases {}}}}
          [(list '= 'e '[sum before after]
                 (list 'scan {:index 'i :extent n :order order :identities '[start]
                              :accumulators '[a] :dtypes [:double]}
                       '[x] [] '(lambda [a x] (region [(let-value t :double (raster.numeric/+ a x))]
                                                      [t a t]))))]
          '[after sum before sum])))

(deftest tails-and-direction
  (doseq [w [2 3 8 32] n [0 1 (dec w) w (inc w) (inc (* w w))] order [:left :right]]
    (let [p (prefix n order)
          args [(mapv double (range n)) 11.0]]
      (is (= (ir/interpret p args) (tree/interpret p args :reassociate w)))
      (is (= (if (zero? n) :sequential :scan) (:kind (tree/plan p :reassociate w)))))))

(deftest contract
  (let [p (prefix 4 :left) args [[1e20 1.0 -1e20 1.0] 0.0]]
    (is (= 1.0 (second (tree/interpret p args :ordered 4))))
    (is (= 0.0 (second (tree/interpret p args :reassociate 4))))
    (doseq [policy [nil false :ordered {:policy :reassociate}]]
      (is (= :ordered (:reason (tree/plan p policy 4)))))
    (doseq [width [1 0 129 2.5]]
      (is (= :width (:reason (tree/plan p :reassociate width))))))
  (let [p (prefix 5 :right) args [(vec (repeat 5 -0.0)) -0.0]]
    (is (every? #(= Long/MIN_VALUE (Double/doubleToRawLongBits %))
                (flatten (tree/interpret p args :reassociate 3)))))
  (is (= :dependent-carry (:reason (tree/plan (apply list (assoc (vec (fixtures/example 3)) 3 '[total prior])) :reassociate 4)))))

(deftest multi-group-storage
  (let [p (prefix 50 :right)
        s (tree/multi-group-plan p :reassociate 7)]
    (is (= [:tiles :carry :inject] (:stages s)))
    (is (= 8 (:tiles s)))
    (is (= (* 8 (+ 50 9)) (:workspace-bytes s)))
    (is (= :ordered (:reason (tree/multi-group-plan p :ordered 7))))))

(deftest resource-admission
  (let [p (prefix 65 :left)
        dev {:max-work-group-size 128 :local-mem-bytes 128}
        options #(tree/candidates p :reassociate % 2 2048)]
    (is (= [16] (:widths (options dev))))
    (is (= :local-storage (:declined (options (assoc dev :local-mem-bytes 8)))))
    (is (= [:fp64 :fp64] (mapv :declined (:candidates (options (assoc dev :fp64? false))))))
    (is (= :ordered (:declined (tree/candidates p :ordered dev 2 2048))))
    (is (= :launch (:declined (tree/launch (tree/plan p :reassociate 16)
                                           dev Integer/MAX_VALUE Long/MAX_VALUE))))))

(deftest observed-axis-and-grid-limits
  (let [p (prefix 65 :left)
        device {:max-work-group-size 128 :max-workgroup-size 64
                :max-block-dimensions [16 1 1] :max-grid-dimensions [4 1 1]
                :local-mem-bytes 1024 :shared-local-memory 128}
        search (tree/candidates p :reassociate device 1 4096)]
    (is (= [16] (:widths search)))
    (is (= [nil :grid] (mapv :declined (:candidates search))))
    (is (= :width (:declined (tree/launch (tree/plan p :reassociate 32) device 1 4096))))
    (is (= :local-storage (:declined (tree/launch (tree/plan p :reassociate 16)
                                                   (assoc device :shared-local-memory 64) 1 4096))))
    (is (thrown? Exception (tree/limits-1d (assoc device :max-grid-dimensions [0 1 1]))))))

(deftest non-associative-combine-stays-sequential
  (let [v (fixtures/tensor [5]) s (fixtures/tensor [])
        fold (fn [op]
               (list 'soac-program
                     {:inputs '[x] :values {'x v 'total s} :effects #{}
                      :equations {'e {:effects #{} :aliases {}}}}
                     [(list '= 'e '[total]
                            (list 'reduce {:index 'i :extent 5 :order :left :identities [0.0]
                                           :accumulators '[a] :dtypes [:double]}
                                  '[x] [] (list 'lambda '[a x] (list 'region [] [(list op 'a 'x)]))))]
                     '[total]))
        args [[1.0 2.0 3.0 4.0 5.0]]]
    (is (= {:kind :sequential :reason :operation} (tree/plan (fold 'raster.numeric/-) :reassociate 4)))
    (is (= [-15.0] (ir/interpret (fold 'raster.numeric/-) args)
           (tree/interpret (fold 'raster.numeric/-) args :reassociate 4)))
    (is (= :reduce (:kind (tree/plan (fold 'raster.numeric/+) :reassociate 4))))))
