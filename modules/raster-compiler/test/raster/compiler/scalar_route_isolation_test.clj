(ns raster.compiler.scalar-route-isolation-test
  "G4 for the lifted scalar passes and the JVM entry: running each pass on a
   small form, and compiling fixtures through `raster.compiler.jvm/compile-aot`,
   loads no GPU, driver, WASM, WGSL, deep-learning or reverse-AD namespace."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is]]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.compiler.dp5-fixture :as fx]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.ir.scalar-dialects :as dialects]
            [raster.compiler.ir.semantic-fingerprint :as fingerprint]
            [raster.compiler.passes.region-copy :as region-copy]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.inline.callee :as inline-callee]
            [raster.compiler.passes.scalar.inline.dispatch :as inline-dispatch]
            [raster.compiler.passes.scalar.inline.invk :as inline-invk]
            [raster.compiler.passes.scalar.local-products :as local-products]
            [raster.compiler.passes.scalar.cse :as cse]
            [raster.compiler.passes.scalar.dce :as dce]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.compiler.passes.scalar.pe :as pe]
            [raster.compiler.passes.scalar.rewalk :as rewalk]
            [raster.compiler.passes.scalar.simplify :as simplify]
            [raster.compiler.passes.scalar.soa-lower :as soa-lower]))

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
  (is (not-any? excluded? '[raster.compiler.passes.scalar.local-products raster.core
                            raster.compiler.ir.scalar-dialects])))

(deftest scalar-passes-load-no-device-dl-or-ad-namespace
  (let [form '(let* [a (clojure.core/+ x 1.0)
                     b (clojure.core/+ x 1.0)
                     dead (clojure.core/* a 2.0)]
                (clojure.core/+ a b))]
    (is (dialects/valid-walked? form))
    (is (= :pure (effects/analyze-effect '(clojure.core/+ x 1.0))))
    (is (some? (:form (region-copy/expand-region-copies form :param-env {}))))
    (let [deduplicated (:form (cse/cse-let form))
          cleaned (:form (dce/eliminate-dead-bindings deduplicated))]
      (is (dialects/valid-let*-ordered? cleaned))
      (is (not-any? #{'dead} (take-nth 2 (second cleaned)))))
    (is (= 3.0 (pe/pe '(clojure.core/+ x 1.0) {'x 2.0})))
    (is (= 7.0 (simplify/simplify '(clojure.core/+ 3.0 4.0))))
    (is (= form (soa-lower/lower-local-constructors form {:source-ns *ns* :locals '[x]})))
    (is (= 'let* (first (:form (rewalk/pe-rewalk '(let* [a (raster.numeric/+ x y)] a)
                                                  {:simplify? true :active-params '[x y]
                                                   :dtype :double})))))
    (is (fingerprint/equivalent? form form))
    (let [source '(let* [a (raster.numeric/+ x y)
                         p [a (raster.numeric/* a x)]]
                    (if (clojure.core/nil? a) 0.0 (clojure.core/nth p 1)))]
      (binding [inline-callee/*param-env* '{x double y double}]
        (doseq [inlined [(inline/lower-to-ad-primitives source)
                         (inline/inline-deftm-calls source)
                         (inline/expand-for-backends source 3 '{x double y double})
                         (inline-dispatch/resolve-generic-deftm-calls source '{x double y double})]]
          (is (= 'let* (first inlined)))
          (is (= (first inlined) (first (inline-invk/flatten-nested-lets inlined))))))
      (is (= 'let* (first (inline/inline-transparent-lexical-calls source '{x double y double}))))
      (let [application '(let* [vg ((raster.ad.reverse/value+grad (var f)) x)] vg)]
        (is (= application (inline/inline-deftm-calls application))
            "with no AD client installed, AD applications stay unchanged"))
      (let [lowered (local-products/lower-local-products source)]
        (is (not-any? #{'clojure.core/nth} (tree-seq coll? seq lowered))
            "the nonescaping product is replaced by its fields")))
    (is (empty? (filter excluded? (loaded-libs)))
        (str "Loaded: " (vec (sort (filter excluded? (loaded-libs))))))))

(deftm bounded-scale [x :- Double y :- Double] :- Double
  (n/min (n/abs x) (n/* 2.0 y)))

(deftest jvm-entry-loads-no-device-dl-or-ad-namespace
  (is (= 2.0 ((jvm/compile-aot #'bounded-scale) -3.0 1.0)))
  (let [u ((jvm/compile-aot #'fx/solve) fx/lorenz! fx/u0 0.0 0.05 0.01 1e-8 1e-6)]
    (is (every? #(Double/isFinite %) u)))
  (is (empty? (filter excluded? (loaded-libs)))
      (str "Loaded: " (vec (sort (filter excluded? (loaded-libs)))))))
