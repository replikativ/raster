(ns paged-fixture
  "Shared oracle for paged K/V cases. Component values depend only on the
  layer and token, so expected pool contents and attention outputs follow
  from the routes alone."
  (:require [clojure.test :refer [is]]
            [paged-device :as pd]
            [paged-pool :as pool]))

(defn component [l token which i]
  ;; Unit amplitude keeps softmax soft, so every history row matters.
  (float (Math/sin (+ (* l 11) (* token 7) (* which 3) i))))

(defn qkv [{:keys [layers d]} {:keys [batch rows]} work]
  (let [out (float-array (* layers batch rows 3 d))]
    (doseq [l (range layers) [b w] (map-indexed vector work) :when w
            [j token] (map-indexed vector (:tokens w)) which (range 3) i (range d)]
      (aset out (+ (* (+ (* l batch rows) (* b rows) j) 3 d) (* which d) i) (component l token which i)))
    out))

(defn reference
  "Full-history double precision softmax, independent of pages."
  [{:keys [d]} l tokens i]
  (let [prefix (subvec tokens 0 (inc i))
        scores (mapv (fn [t] (/ (reduce + (for [j (range d)]
                                            (* (component l (tokens i) 0 j) (component l t 1 j))))
                                (Math/sqrt d))) prefix)
        peak (apply max scores)
        weights (mapv #(Math/exp (- % peak)) scores)]
    (for [j (range d)]
      (/ (reduce + (map #(* %1 (component l %2 2 j)) weights prefix)) (reduce + weights)))))

(defn expected-pools
  "Every routed slot holds its token's K or V. Everything else is NaN."
  [{:keys [layers d page-size physical-pages]} p]
  (let [out (into {} (for [l (range layers) kind [:k :v]]
                       [(pd/root kind l) (float-array (* physical-pages page-size d) Float/NaN)]))]
    (doseq [{:keys [pages tokens]} (vals (:routes @p))
            [t token] (map-indexed vector tokens)
            l (range layers) [kind which] [[:k 1] [:v 2]] i (range d)]
      (aset (out (pd/root kind l)) (+ (* d (+ (* page-size (pages (quot t page-size))) (rem t page-size))) i)
            (component l token which i)))
    out))

(defn check-leases!
  "Every route holds exactly one live lease per canonical run and root."
  [{:keys [owner] :as ctx} p]
  (doseq [[id {:keys [pages tokens leases]}] (:routes @p)]
    (is (= (pool/views ctx pages (count tokens)) (set (keys leases))) (str "runs of " id))
    (is (every? (fn [[view t]] (= view (get-in @owner [:leases t]))) leases) (str "live leases of " id))))

(defn check-pools!
  "Test oracle only: downloads outside D2 while no work is outstanding.
  Also checks the route leases."
  [{:keys [rt buffers config] :as ctx} p]
  (check-leases! ctx p)
  (doseq [[id expected] (expected-pools config p)]
    (let [actual ((:buffer->array rt) (buffers id))]
      (is (= (map #(Float/floatToRawIntBits %) expected) (map #(Float/floatToRawIntBits %) actual))
          (str "pool " id)))))

(defn run!
  "Step, compare outputs of the active lanes, check the pools."
  [{:keys [config] :as ctx} p shape work]
  (let [before (mapv #(when % (count (pool/tokens p (:id %)))) work)
        {:keys [outputs copies descriptor]} (pool/step! p ctx shape work (qkv config shape work))
        ys (pd/read-outputs! ctx shape outputs)
        {:keys [rows]} shape
        d (:d config)]
    (doseq [[b w] (map-indexed vector work) l (range (:layers config)) j (range rows)
            :let [row (vec (for [c (range d)] (aget (ys l) (+ (* d (+ (* b rows) j)) c))))]]
      (if w
        (let [want (reference config l (pool/tokens p (:id w)) (+ (before b) j))]
          (is (< (reduce max (map #(abs (- %1 %2)) want row)) 1e-4) (str "lane " b " layer " l)))
        (is (every? zero? row))))
    (check-pools! ctx p)
    {:copies copies :descriptor descriptor}))
