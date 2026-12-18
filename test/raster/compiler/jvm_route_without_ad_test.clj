(ns raster.compiler.jvm-route-without-ad-test
  "The JVM route has no AD: what it produces does not depend on whether reverse AD,
   which installs an inliner client and an accumulation projection, is loaded."
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.math :as m]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.local-products :as local-products]))

(defn- modulo-gensyms
  "Rename every symbol with a numeric suffix by its order of first appearance."
  [form]
  (let [names (volatile! {})]
    (walk/postwalk
     (fn [x]
       (if (and (symbol? x) (re-find #"\d{2,}" (name x)))
         (or (get @names x)
             (let [renamed (symbol (str "g" (count @names)))]
               (vswap! names assoc x renamed)
               renamed))
         x))
     form)))

(deftm scaled-exp [x :- Double] :- Double
  (n/* x (m/exp x)))

(deftm ad-ruled-calls [x :- Double y :- Double] :- Double
  (n/+ (scaled-exp x) (m/sin (n/* x y))))

(defn- without-ad
  "Call `f` with no AD client and no accumulation projection installed, as before
   reverse AD is loaded."
  [f]
  (let [client inline/*ad-client*
        projection local-products/*accumulation-projection*]
    (try
      (alter-var-root #'inline/*ad-client* (constantly nil))
      (alter-var-root #'local-products/*accumulation-projection* (constantly nil))
      (f)
      (finally
        (alter-var-root #'inline/*ad-client* (constantly client))
        (alter-var-root #'local-products/*accumulation-projection* (constantly projection))))))

(defn- compiled-and-route-form [v & arguments]
  [(apply (jvm/compile-aot v) arguments) (modulo-gensyms (jvm/route-form v))])

(deftest the-route-does-not-depend-on-loaded-ad
  (let [before (compiled-and-route-form #'ad-ruled-calls 0.5 2.0)]
    (require 'raster.ad.reverse)
    (is (some? inline/*ad-client*) "loading reverse AD installs the inliner client")
    (is (some? local-products/*accumulation-projection*))
    (is (= before (compiled-and-route-form #'ad-ruled-calls 0.5 2.0)))
    (is (= before (without-ad #(compiled-and-route-form #'ad-ruled-calls 0.5 2.0))))))

(deftest an-ad-application-stays-an-ordinary-call
  (require 'raster.ad.reverse)
  (binding [*ns* (the-ns 'raster.compiler.jvm-route-without-ad-test)]
    (eval '(deftm cube [x :- Double] :- Double (n/* x (n/* x x))))
    (eval '(deftm cube-slope [x :- Double] :- Double
             (clojure.core/nth ((raster.ad.reverse/value+grad (var cube)) x) 1))))
  (let [v (resolve 'raster.compiler.jvm-route-without-ad-test/cube-slope)
        [value form :as compiled] (compiled-and-route-form v 3.0)]
    (is (== 27.0 value))
    (is (some #{'raster.ad.reverse/value+grad} (tree-seq coll? seq form))
        "the application is not expanded")
    (is (= compiled (without-ad #(compiled-and-route-form v 3.0))))))
