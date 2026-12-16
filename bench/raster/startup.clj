(ns raster.startup
  "Fresh-process diagnostic. Run without the bench alias to exclude dev dependencies.")

(defn- stage [label f]
  (let [start (System/nanoTime)
        result (f)
        elapsed (/ (- (System/nanoTime) start) 1e6)]
    (prn {:stage label :ms elapsed
          :checker (contains? (loaded-libs) 'typed.clj.checker.check)
          :raster (count (filter #(re-find #"^raster\." (str %)) (loaded-libs)))})
    (flush)
    result))

(defn -main [& [mode]]
  (prn {:jvm (System/getProperty "java.runtime.version")
        :to-main-ms (.getUptime (java.lang.management.ManagementFactory/getRuntimeMXBean))})
  (case mode
    "checker"
    (do (stage :api #(require 'clojure.core.typed))
        (stage :checker #(require 'typed.clj.checker.check))
        (stage :check #(do ((requiring-resolve 'clojure.core.typed/check-form-info)
                            1 {:check-config {:check-form-eval :never}}) nil)))
    ("scalar" "scalar-control" "scalar-then-let")
    (do (stage :core #(require 'raster.core))
        (stage :numeric #(require 'raster.numeric))
        (stage :definition #(eval '(raster.core/deftm square [x :- Double] :- Double
                                     (raster.numeric/* x x))))
        (let [square (resolve 'square)
              run (fn []
                    (doseq [label [:first-call :second-call]]
                      (assert (= 9.0 (stage label #(square 3.0))))))]
          ;; Exercise exactly the same walker with the optional proof declined.
          (if (= mode "scalar-control")
            (with-redefs-fn {(resolve 'raster.compiler.core.source-region/prepare)
                             (constantly nil)} run)
            (run)))
        (when (= mode "scalar-then-let")
          (assert (not (contains? (loaded-libs) 'typed.clj.checker.check)))
          (eval '(raster.core/deftm via-let [x :- Double] :- Double
                   (let [y (raster.numeric/* x x)] (raster.numeric/+ x y))))
          (assert (= 12.0 (stage :binding #(apply (resolve 'via-let) [3.0]))))
          (assert (contains? (loaded-libs) 'typed.clj.checker.check))))
    "aot" (do (stage :reverse #(require 'raster.ad.reverse))
              (stage :pipeline #(require 'raster.compiler.pipeline))
              (prn (sort (filter #(re-find #"^raster\.gpu\." (str %)) (loaded-libs)))))))
