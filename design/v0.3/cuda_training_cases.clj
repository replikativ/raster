(ns cuda-training-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [cuda-training :as train]
            [raster.gpu.cuda-runtime :as cu]
            [raster.gpu.runtime-root :as root])
  (:import [java.nio ByteBuffer ByteOrder]))

(defn- bits [x]
  ;; Round finite FP32 to BF16 using the retained least significant bit.
  (let [u (Float/floatToRawIntBits (float x))]
    (bit-and 65535 (bit-shift-right (+ u 32767 (if (bit-test u 16) 1 0)) 16))))

(defn- bf [x] (Float/intBitsToFloat (unchecked-int (bit-shift-left (bits x) 16))))

(defn- packed [xs]
  (let [buf (.order (ByteBuffer/allocate (* 2 (count xs))) ByteOrder/LITTLE_ENDIAN)]
    (doseq [x xs] (.putShort buf (unchecked-short (bits x))))
    (.array buf)))

(defn- tensor [m n f]
  (vec (for [i (range m) j (range n)] (float (f i j)))))

(defn- step [m k n rate x target current]
  ;; Independent scalar reference. Dot products accumulate in FP64.
  (let [w (mapv bf current)
        at (fn [v pitch i j] (double (v (+ (* i pitch) j))))
        dot (fn [len f] (reduce + 0.0 (map f (range len))))
        y (tensor m n (fn [i j] (dot k #(* (at w k i %) (at x k j %)))))
        residual (mapv #(float (- %1 %2)) y target)
        seed (mapv bf residual)
        dx (tensor n k (fn [i j] (dot m #(* (at seed n % i) (at w k % j)))))
        dw (tensor m k (fn [i j] (dot n #(* (at seed n i %) (at x k % j)))))
        next-w (mapv #(float (- %1 (float (* rate %2)))) current dw)]
    {:weight (packed w) :y y :seed (packed seed) :dx dx :dw dw :master next-w
     :loss (* 0.5 (reduce + (map #(* % %) residual)))}))

(defn- dataset [m k n]
  (let [rng (java.util.Random. 721)
        draw (fn [len scale] (vec (repeatedly len #(float (/ (- (.nextInt rng 31) 15) scale)))))]
    [(draw (* n k) 32.0) (draw (* m n) 64.0) (draw (* m k) 128.0)]))

(defn- check-steps [m k n steps]
  (let [[x target current] (dataset m k n)
        inputs {:x (packed x) :target (float-array target) :current (float-array current)}
        rate (float 0.0078125)
        observed (train/train! m k n rate inputs steps #{1 2 steps})
        reference (take steps (rest (iterate #(step m k n rate x target (:master %))
                                             {:master current})))
        losses (mapv :loss reference)]
    (doseq [[i snapshot] observed
            :let [expected (nth reference (dec i))]]
      (doseq [id [:weight :seed]]
        (is (java.util.Arrays/equals ^bytes (expected id) ^bytes (snapshot id)) [i id]))
      (doseq [id [:y :dx :dw :master]
              :let [actual (snapshot (if (= id :master) (if (odd? i) :next :current) id))
                    error (reduce max (map #(abs (- %1 %2)) (expected id) actual))]]
        (is (< error 1e-5) [i id error])))
    (let [measured (mapv (fn [i]
                           (* 0.5 (reduce + (map (fn [y t] (let [d (- y t)] (* d d)))
                                                 (:y (observed i)) target))))
                         (sort (keys observed)))]
      (is (apply > measured))
      (prn {:shape [m k n] :snapshot-losses measured}))
    (is (apply > losses))
    (is (zero? (root/lease-count cu/state)))))

(deftest resident-sgd
  (check-steps 64 96 32 5)
  (check-steps 32 40 8 4)
  (check-steps 9 13 7 5))

(deftest failure-cleanup
  (let [inputs {:x (byte-array 512) :target (float-array 256) :current (float-array 1024)}
        run #(train/train! 32 32 8 (float 0.01) inputs 2 #{})
        bind cu/bind-kernel-call
        calls (atom 0)]
    (with-redefs [cu/bind-kernel-call (fn [call]
                                       (when (= 4 (swap! calls inc))
                                         (throw (ex-info "injected bind" {})))
                                       (bind call {}))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"injected bind" (run))))
    (is (zero? (root/lease-count cu/state)))
    (with-redefs [cu/await-event! (fn [_] (throw (ex-info "injected wait" {})))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Completion unknown" (run))))
    (is (zero? (root/lease-count cu/state)))
    (is (empty? (run)))
    (is (zero? (root/lease-count cu/state)))))

(defn projection-probe []
  ;; Basis vectors give an independent scalar recurrence for every
  ;; nonzero weight without building a second dense training graph.
  (let [m 4096 k 3840 n 32 steps 400 rate (float 0.00390625)
        x (float-array (* n k))
        _ (dotimes [i n] (aset-float x (+ (* i k) i) 1.0))
        inputs {:x (packed x) :current (float-array (* m k)) :target (float-array (* m n) 1)}
        result (train/train! m k n rate inputs steps #{steps})
        ^floats w (:current (result steps))
        expected (nth (iterate #(float (- % (* rate (bf (- (bf %) 1.0))))) 0.0) steps)
        times (partition 100 (:replay-ns (meta result)))
        medians (fn [key]
                  (mapv (fn [window]
                          (let [xs (vec (sort (map key window)))]
                            (/ (+ (xs 49) (xs 50)) 2000.0)))
                        times))]
    (dotimes [i (alength w)]
      (when-not (== (aget w i) (if (< (rem i k) n) expected 0.0))
        (throw (ex-info "Incorrect update" {:index i}))))
    (when-not (zero? (root/lease-count cu/state)) (throw (ex-info "Outstanding leases" {})))
    (prn {:shape [m k n] :steps steps :weight expected
          :median-replay-us (medians :total) :median-submit-us (medians :submit)})))

(try
  (if (= ["--probe"] (vec *command-line-args*))
    (projection-probe)
    (let [result (run-tests 'cuda-training-cases)]
      (when (pos? (+ (:fail result) (:error result))) (System/exit 1))))
  (finally (shutdown-agents)))
