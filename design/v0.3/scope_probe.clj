;; Run with the root, compiler and compiler test paths on the classpath.
;; Times include owner admission, launch, wait and result release. Check
;; answers outside the timed region. Rotate order between rounds.
(require '[raster.compiler.passes.scope-test :as fixture]
         '[raster.gpu.cuda-provider :as cuda]
         '[raster.gpu.device :as device])

(with-open [gpu (device/open (cuda/open) {:width 8 :limit 4})]
  (let [{:keys [programs tree args expected]} (first (fixture/adjoint-examples))
        inputs (mapv #(device/put gpu (double-array %)) args)
        modes [:ordered :joined :graph :auto]
        load-mode (fn [mode]
                    (let [f (device/load-scope gpu programs (tree 64)
                                               {:permissions #{} :submission-mode mode})]
                      (when-not (fn? f) (throw (ex-info "Submission unavailable" f)))
                      f))
        runs (zipmap modes (map load-mode modes))
        check (fn [run]
                (let [[y] (apply run inputs)]
                  (try
                    (when-not (= expected (vec (device/fetch y)))
                      (throw (ex-info "Incorrect adjoint" {:expected expected})))
                    (finally (device/release! y)))))
        elapsed (fn [run]
                  (let [t (System/nanoTime) [y] (apply run inputs)]
                    (device/release! y)
                    (/ (- (System/nanoTime) t) 1e6)))]
    (doseq [mode modes]
      (let [run (runs mode)]
        (prn mode :initial-ms (elapsed run) :second-ms (elapsed run))
        (check run)
        (dotimes [_ 10] (elapsed run))))
    (let [times (reduce (fn [times mode]
                          (let [run (runs mode)
                                samples (vec (repeatedly 15 #(elapsed run)))]
                            (check run)
                            (update times mode into samples)))
                        (zipmap modes (repeat []))
                        (mapcat #(take 4 (drop % (cycle modes))) (range 5)))]
      (doseq [mode modes :let [ts (vec (sort (times mode)))]]
        (prn mode :median-ms (ts 37) :p10-ms (ts 7) :p90-ms (ts 67))))
    (run! device/release! inputs)))
