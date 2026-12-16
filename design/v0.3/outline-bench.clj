(ns outline-bench
  "Run in a fresh JVM. Disable loop outlining only while building the control.
   Every method applies the same ordered Float32 fold to eight array elements."
  (:require [raster.compiler.core.closure :as closure]
            [raster.compiler.core.outline :as outline]))

(defn slot [i] (with-meta (symbol (str "v" i)) {:tag 'float}))

(defn program [n]
  (let [bindings (into [(slot 0) '(clojure.core/aget xs i)]
                       (mapcat (fn [k]
                                 [(slot k) (list 'do (list 'clojure.core/+ (slot (dec k)) (float 1)))])
                               (range 1 (inc n))))
        step (list 'let* bindings (list 'recur '(clojure.core/inc i)
                                         (list 'clojure.core/float (list 'clojure.core/+ 'acc (slot n)))))
        loop-form (list 'loop* [(with-meta 'i {:tag 'long}) 0 (with-meta 'acc {:tag 'float}) (float 0)]
                        (list 'if '(clojure.core/< i (clojure.core/alength xs)) step 'acc))]
    (list 'let* [(with-meta 'result {:tag 'float}) loop-form] 'result)))

(defn build [body]
  (closure/hoist-and-compile body '[xs] '[xs] {:param-env '{xs floats} :dtype :float :return-tag 'float}))

(defn measure [f xs reps]
  (let [^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        tid (.threadId (Thread/currentThread))
        before (.getThreadAllocatedBytes bean tid) t (System/nanoTime)
        result (loop [i 0 v 0.0] (if (< i reps) (recur (inc i) (+ v (double (f xs)))) v))]
    [(quot (- (System/nanoTime) t) reps) (quot (- (.getThreadAllocatedBytes bean tid) before) reps) result]))

(doseq [n [512 1536]]
  (let [body (program n)
        base (with-redefs [outline/outline (fn [form _] {:form form :helpers []})] (build body))
        split (build body)
        xs (float-array (range 8))]
    (let [counts (mapv #(count (:helper-map %)) [base split])]
      (assert (apply < counts))
      (prn :n n :helpers counts))
    (doseq [xs [[] [1 2] [16777216] (range 8)]]
      (let [expected (reduce (fn [total v]
                               (float (+ total (nth (iterate #(float (+ % 1)) (float v)) n))))
                             (float 0) xs)]
        (assert (= expected ((:fn base) (float-array xs)) ((:fn split) (float-array xs))))))
    (doseq [f [(:fn base) (:fn split)]] (measure f xs 12000))
    (doseq [label [:base :split :split :base]]
      (prn n label (measure (:fn (if (= label :base) base split)) xs 12000)))))
(shutdown-agents)
