(ns raster.compiler.jvm-route-isolation-test
  "G4 on the root classpath, where GPU, `dl` and reverse-AD namespaces exist: compiling
   through `raster.compiler.jvm/compile-aot` loads none of them. Other tests in the same
   JVM may have loaded such namespaces already, so the test compares `loaded-libs` before
   and after the compilation instead of inspecting the whole set."
  (:refer-clojure :exclude [alength])
  (:require [clojure.set :as set]
            [clojure.string :as str]
            [clojure.test :refer [deftest is]]
            [raster.arrays :refer [alength]]
            [raster.core :refer [deftm defvalue broadcast reduce!]]
            [raster.numeric :as n]
            [raster.compiler.jvm :as jvm]))

(defn- excluded?
  "A namespace that belongs to a device, driver, web target, `dl` or reverse AD."
  [library]
  (let [n (name library)]
    (or (str/starts-with? n "raster.dl.")
        (str/starts-with? n "raster.ad.")
        (boolean (re-find #"(^|[.\-])(gpu|opencl|ocl|cuda|ze|level-zero|wasm|wgsl)([.\-]|$)"
                          (str/lower-case n))))))

(deftest excluded-namespace-names-are-recognized
  (is (every? excluded? '[raster.gpu.core raster.gpu.ze-runtime raster.gpu.ocl-runtime
                          raster.compiler.backend.gpu.opencl-pass raster.runtime.cuda
                          raster.compiler.backend.wasm.emit raster.compiler.backend.gpu.wgsl
                          raster.dl.loss raster.ad.reverse]))
  (is (not-any? excluded? '[raster.compiler.jvm raster.core raster.compiler.ir.scalar-dialects])))

(defvalue Blend [scale :- Double, shift :- Double])

(deftm blended-norm
  "A record argument, a `broadcast` and a `reduce!`."
  [weights :- Blend, u :- (Array double), v :- (Array double)] :- Double
  (let [scale (:scale weights)
        shift (:shift weights)
        blended (broadcast [u v] (+ (* scale u) (* shift v)))
        total (reduce! [acc 0.0] [blended] (+ acc (* blended blended)))]
    (n/sqrt (/ total (alength u)))))

(deftest jvm-entry-loads-no-device-dl-or-ad-namespace
  (let [weights (->Blend 2.0 -1.0)
        u (double-array [1.0 2.0 3.0])
        v (double-array [0.5 0.25 4.0])
        before (set (loaded-libs))
        compiled (jvm/compile-aot #'blended-norm)
        loaded (set/difference (set (loaded-libs)) before)]
    (is (= (blended-norm weights u v) (compiled weights u v)))
    (is (empty? (filter excluded? loaded))
        (str "Loaded during compilation: " (vec (sort (filter excluded? loaded)))))))
