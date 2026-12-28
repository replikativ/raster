(ns kv-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [kv-device :as cache]
            [raster.runtime.owner :as mem]))

(def layers 2)
(def d 5)
(defn- component [l token which i]
  ;; Unit amplitude keeps softmax soft. At 4.0 it was nearly an argmax, and
  ;; dropping the newest row changed only rows with an otherwise empty history.
  (float (Math/sin (+ (* l 11) (* token 7) (* which 3) i))))

(defn- project [tokens]
  (float-array (for [l (range layers) token tokens which (range 3) i (range d)]
                 (component l token which i))))

(defn- reference [l tokens start]
  ;; Full-history double precision softmax, independent of chunk boundaries.
  (for [i (range start (count tokens))
        :let [prefix (subvec tokens 0 (inc i))
              scores (mapv (fn [t]
                             (/ (reduce + (for [j (range d)]
                                            (* (component l (tokens i) 0 j) (component l t 1 j))))
                                (Math/sqrt d))) prefix)
              peak (apply max scores)
              weights (mapv #(Math/exp (- % peak)) scores)]
        j (range d)]
    (/ (reduce + (map #(* %1 (component l %2 2 j)) weights prefix)) (reduce + weights))))

(defn- compare! [actual tokens start]
  (is (= layers (count actual)))
  (doseq [l (range layers)]
    (let [expected (reference l tokens start)]
      (is (= (count expected) (count (actual l))))
      (is (< (reduce max (map #(abs (- %1 %2)) expected (actual l))) 1e-4)))))

(defn- exercise! [c]
  (let [uploads (atom []) downloads (atom 0)
        rt (:rt c)
        c (assoc c :diagnostics? true :rt (assoc rt :buffer->array (fn [b] (swap! downloads inc) ((:buffer->array rt) b))))
        prefill (fn [id page tokens]
                  (cache/prefill! c id page tokens #(do (swap! uploads conj %) (project %))))
        decode (fn [id page token] (cache/append! c id page [token] (project [token])))]
    (compare! (prefill :a :p [3 7 4 9]) [3 7 4] 0)
    (is (nil? (prefill :a :p [3 7 4 9])))
    (is (thrown? Exception (prefill :a :p [3 8 4 9])))
    (cache/fork! c :a :b)
    (compare! (prefill :a :q [3 7 4 9 2 8]) [3 7 4 9 2] 3)
    (is (= [[3 7 4] [9 2]] @uploads))
    (compare! (decode :a :r 8) [3 7 4 9 2 8] 5)
    (is (thrown? Exception (decode :b :r 1)))
    (let [bad (assoc-in c [:rt :await-event!] (fn [_] (throw (ex-info "Injected wait" {}))))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Completion unknown"
                            (cache/append! bad :b :s [1] (project [1])))))
    (is (= [3 7 4] (cache/tokens c :b)))
    (is (= [3 7 4 9 2 8] (cache/tokens c :a)))
    (compare! (decode :b :s 1) [3 7 4 1] 3)
    (cache/drop-route! c :a)
    (compare! (decode :b :r 6) [3 7 4 1 6] 4)
    (cache/append! (assoc c :diagnostics? false) :b :q [5 8] (project [5 8]))
    (is (= [3 7 4 1 6 5 8] (cache/tokens c :b)))
    (is (= 10 @downloads))
    (cache/drop-route! c :b)
    (doseq [id (keys (:buffers c))] (is (mem/close! (:owner c) id)))))

(deftest resident-kv
  (let [[runtime target] (case (first *command-line-args*)
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])]
    (cache/with-cache @(requiring-resolve runtime) target layers d {:p 3 :q 2 :r 1 :s 1} exercise!)))

(try
  (let [{:keys [fail error]} (run-tests 'kv-cases)]
    (when (pos? (+ fail error)) (System/exit 1)))
  (finally (shutdown-agents)))
