(ns raster.compiler.program-routes-test
  "Random programs have the value, the class and the effects that the literal
  rule tells as an `ftm`, as a `deftm` and compiled ahead of time."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.literals-generator-test :as generator]
            [raster.compiler.pipeline :as pipeline]
            [raster.core :refer [deftm ftm]]))

(defn- outcomes [form]
  (binding [*ns* (the-ns 'raster.compiler.core.literals-generator-test)
            *err* (java.io.StringWriter.), *out* (java.io.StringWriter.)]
    (let [method (gensym "program")
          anonymous (eval (list `ftm generator/typed-parameters form))
          _ (eval (list `deftm method generator/typed-parameters form))]
      (update-vals {:ftm anonymous :deftm @(ns-resolve *ns* method) :aot (pipeline/compile-aot (ns-resolve *ns* method))}
                   (fn [f] (generator/outcome #(let [[a b c d e] (map (generator/arguments) (:params generator/signature))] (f a b c d e))))))))

(deftest random-programs-agree-on-every-route
  (let [programs (generator/decided-programs (range 30000 30110))]
    (is (< 40 (count programs)))
    (doseq [{:keys [form expected]} programs]
      (is (= (zipmap [:ftm :deftm :aot] (repeat expected)) (outcomes form)) (pr-str form)))))

(deftest what-a-pass-has-to-keep
  (doseq [form '[;; the type of a loop, whose value is boxed
                 (+ (loop [i 0] (if (< i 2) (recur (inc i)) x)) x)
                 ;; a name that a `case` tests
                 (do (log! 1) (case k 5 y 7 1.5 -4))]
          :let [{:keys [ftm deftm aot]} (outcomes form)]]
    (is (= ftm deftm aot) (pr-str form))))
