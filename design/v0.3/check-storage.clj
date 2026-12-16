;; From modules/raster-compiler run
;; clojure -Srepro -Sdeps '{:paths ["src" "test"]}' -M ../../design/v0.3/check-storage.clj
(require '[raster.compiler.storage :as storage]
         '[raster.compiler.storage-test :as reference])

(defn median-ms [f]
  (dotimes [_ 15] (f))
  (nth (sort (repeatedly 11 #(let [start (System/nanoTime)]
                               (f)
                               (/ (- (System/nanoTime) start) 1e6)))) 5))

(doseq [n [128 2048] distance [2 (quot n 2)]]
  (let [xs (mapv (fn [i] [i (+ i distance) (inc (mod i 32))]) (range n))
        exhaustive #(reference/reference-allocate xs true)
        sweep #(storage/allocate xs true)]
    (assert (= (exhaustive) (sweep)))
    (prn {:definitions n :last-read-distance distance
          :search-ms (median-ms exhaustive) :sweep-ms (median-ms sweep)})))
