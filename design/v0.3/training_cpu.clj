(ns training-cpu
  "Small finite-input reference. Products accumulate in FP64."
  (:require [training-plan :as training] [command-plan :as plan])
  (:import [java.nio ByteBuffer ByteOrder]))

(defn- bits [x]
  ;; Round finite FP32 to BF16 using the retained least significant bit.
  (let [u (Float/floatToRawIntBits (float x))]
    (bit-and 65535 (bit-shift-right (+ u 32767 (if (bit-test u 16) 1 0)) 16))))

(defn bf [x] (Float/intBitsToFloat (unchecked-int (bit-shift-left (bits x) 16))))

(defn packed [xs]
  (let [buf (.order (ByteBuffer/allocate (* 2 (count xs))) ByteOrder/LITTLE_ENDIAN)]
    (doseq [x xs] (.putShort buf (unchecked-short (bits x))))
    (.array buf)))

(defn- tensor [m n f]
  (vec (for [i (range m) j (range n)] (float (f i j)))))

(defn step [m k n rate x target current]
  (let [schedule (training/schedule m k n)
        at (fn [v pitch i j] (double (v (+ (* i pitch) j))))
        dot (fn [len f] (reduce + 0.0 (map f (range len))))
        ops {:round-bf16 (fn [w] (mapv bf w))
             :projection (fn [w x]
                           (tensor m n (fn [i j] (dot k #(* (at w k i %) (at x k j %))))))
             :residual-bf16 (fn [y t] (mapv #(bf (- %1 %2)) y t))
             :input-gradient (fn [seed w]
                               (tensor n k (fn [i j] (dot m #(* (at seed n % i) (at w k % j))))))
             :weight-gradient (fn [seed x]
                                (tensor m k (fn [i j] (dot n #(* (at seed n i %) (at x k % j))))))
             :sgd (fn [w dw] (mapv #(float (- %1 (float (* rate %2)))) w dw))}
        args {:current current :target target :x (mapv bf x)}]
    (plan/interpret (:program schedule) schedule ops args)))
