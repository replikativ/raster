(ns raster.gpu.device-tensor-test
  "Flat resident storage, a checked map grid, and ordered folds within each cell."
  (:refer-clojure :exclude [aget])
  (:require [clojure.test :refer [deftest is]]
            [raster.arrays :refer [aget]]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.reverse :as rev]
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

(deftest resident-diffusion-and-its-pullback
  (on-device
   (fn [gpu]
     (let [p (:program (stage/stage #'step-plane {:dtype :double}))
           step (loaded gpu p 32)
           back (loaded gpu (rev/vjp p) 64)
           rows 5 columns 7 cells (* rows columns)
           initial (mapv #(Math/sin (double %)) (range cells))
           rates [0.05 0.125 0.2] steps 4
           solve #(nth (iterate (fn [u] (host-step u % rows columns)) initial) steps)
           loss (fn [rate] (reduce + (map * initial (solve rate))))
           h 1e-6
           diff #(/ (- (loss (+ % h)) (loss (- % h))) (* 2 h))
           upload #(d/put gpu (double-array %))
           k (upload rates)
           xs (vec (apply concat (repeat (count rates) initial)))
           history (vec (take (inc steps) (iterate #(step % k (count rates) rows columns) (upload xs))))
           actual (partition cells (d/fetch (peek history)))]
       (is (= (lt/bits (mapv solve rates)) (lt/bits actual)))
       (doseq [plane actual] (is (< (abs (- (reduce + plane) (reduce + initial))) 1e-12)))
       ;; Only partial derivatives of the three rates leave the device during the backward sweep.
       (loop [states (rseq (pop history)) seed (upload xs) gradient [0.0 0.0 0.0]]
         (if (seq states)
           (let [[primal du dk] (back (first states) k seed (count rates) rows columns)
                 total (mapv + gradient (d/fetch dk))]
             (run! d/release! [seed dk primal])
             (recur (next states) du total))
           (do (d/release! seed)
               (doseq [[g want] (map vector gradient (map diff rates))]
                 (is (< (abs (- g want)) 1e-7) [g want])))))
       (run! d/release! (conj history k))))))
