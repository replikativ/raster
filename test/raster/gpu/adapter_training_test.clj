(ns raster.gpu.adapter-training-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.gpu.adapter-fixture :as fixture]
            [raster.gpu.cuda-provider :as cuda]
            [raster.gpu.device :as d]))

(defn- transpose [rows] (apply mapv vector rows))

(defn- mm [a b]
  (let [columns (transpose b)]
    (mapv (fn [row] (mapv #(reduce + (map * row %)) columns)) a)))

(deftest analytic-adapter-gradient
  (let [[batch width rank :as dims] [5 7 3]
        [x w y seed a b] (apply fixture/inputs dims)
        grad (:grad (apply fixture/programs dims))
        matrices (mapv ir/tensor [[batch width] [width width] [batch width] [width rank] [rank width]]
                       [x w y a b])
        [loss da db] (ir/interpret grad (conj matrices seed))
        [x w y a b] (mapv (fn [{[m n] :shape data :data}] (mapv vec (partition n (map double data)))) matrices)
        hidden (mm x a)
        errors (mapv (fn [u v target] (mapv - (mapv + u v) target))
                     (mm x w) (mm hidden b) y)
        residual (mapv (fn [row] (mapv #(/ % batch) row)) errors)
        expected [(mm (transpose x) (mm residual (transpose b)))
                  (mm (transpose hidden) residual)]]
    (is (< (abs (- loss (reduce + (map #(* % %) (flatten errors))))) 1e-5))
    (doseq [[got want] (map vector [da db] expected)]
      (is (= (count (ir/data got)) (count (flatten want))))
      (is (every? #(< (abs %) 1e-7) (map - (ir/data got) (flatten want)))))))

(deftest adam-corrections
  ;; Independently sum the gradient history with geometric weights.
  (let [adam (:adam-a (fixture/programs 1 1 1))
        tensor #(ir/tensor [1 1] [(float %)])
        zero (tensor 0)]
    (loop [gs [0.5 -0.25 1.0] history [] powers [(float 1) (float 1)]
           x (tensor 2) m zero v zero expected 2.0]
      (when-let [g (first gs)]
        (let [history (conj history g)
              average (fn [beta f]
                        (reduce + (map-indexed (fn [i h] (* (- 1 beta) (Math/pow beta i) (f h)))
                                               (rseq history))))
              a (average 0.9 identity)
              b (average 0.99 #(* % %))
              c (- 1 (Math/pow 0.9 (count history)))
              d (- 1 (Math/pow 0.99 (count history)))
              y (- expected (/ (* 0.001 (/ a c)) (+ (Math/sqrt (/ b d)) 1e-8)))
              [ps cm cv] (ir/interpret fixture/correction [powers])
              [x m v] (ir/interpret adam [x (tensor g) m v cm cv])]
          (doseq [[got want] (map vector [x m v cm cv] [y a b c d])]
            (is (< (abs (- (first (ir/data got)) want)) 1e-6)))
          (recur (next gs) history ps x m v y))))))

(defn- train [gpu f host]
  (let [args (mapv #(if (number? %) % (d/put gpu %)) host)
        fixed (subvec args 0 4)
        result (reduce (fn [state _]
                         (let [out (apply f (into fixed state))]
                           (run! d/release! state)
                           out))
                       (subvec args 4) (range 6))
        arrays (mapv d/fetch result)]
    (is (java.util.Arrays/equals ^floats (host 1) ^floats (d/fetch (fixed 1))))
    (run! d/release! (remove number? (concat fixed result)))
    (is (zero? (get-in (d/measure-memory gpu (constantly nil)) [:end :in-use])))
    arrays))

(deftest training-feedback
  (when-let [p (try (cuda/open) (catch clojure.lang.ExceptionInfo e
                                 (println "CUDA unavailable" (ex-message e)) nil))]
    (let [counts (atom {})
          counted (reduce (fn [m k]
                            (assoc m k (fn [& args]
                                         (swap! counts update k (fnil inc 0))
                                         (apply (p k) args))))
                          p [:record :replay :download :launch-joined])]
      (with-open [gpu (d/open counted {:width 32 :limit 64})]
        (let [dims [16 64 4]
              programs (apply fixture/programs dims)
              host (apply fixture/inputs dims)
              load #(d/load-scope gpu programs (fixture/training 2)
                                  {:permissions #{:target-functions} :submission-mode %})
              reference (train gpu (load :ordered) host)
              f (load :auto)]
          (reset! counts {})
          (let [out (train gpu f host)]
            ;; Seven final arrays and the explicit frozen-base check.
            (is (= 8 (:download @counts)))
            (when ((:graph-supported? p))
              (is (= {:launch-joined 2 :record 2 :replay 4} (dissoc @counts :download))))
            (is (= 7 (count out)))
            (doseq [[a b] (map vector reference out)]
              (is (java.util.Arrays/equals ^floats a ^floats b))
              (is (every? #(Float/isFinite (float %)) b)))
            (is (not (java.util.Arrays/equals ^floats (host 4) ^floats (first out))))
            (is (not (java.util.Arrays/equals ^floats (host 5) ^floats (second out))))))))))
