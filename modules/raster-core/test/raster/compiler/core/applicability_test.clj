(ns raster.compiler.core.applicability-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :refer [defabstract]]
            [raster.compiler.core.applicability :as app]
            [raster.compiler.core.dispatch :as dispatch]))

(defabstract Logical)

(defn- entry [tag value]
  (binding [*ns* (the-ns 'raster.compiler.core.applicability-test)]
    (dispatch/make-method-entry [tag] (constantly value))))

(deftest exact-selection-uses-current-snapshot
  (let [logical (entry 'Logical :logical)
        concrete (entry 'long :long)
        methods (app/index-methods [logical concrete])
        table (atom {1 methods})
        f (dispatch/make-dispatch-fn 'probe table false)]
    (with-redefs [app/subtype-registry (atom {Long #{Logical}})]
      (is (identical? concrete (app/exact-method methods [Long])))
      (is (identical? concrete (app/select methods [Long])))
      (is (identical? concrete (dispatch/matching-entry methods [1])))
      (is (nil? (dispatch/matching-entry methods ["s"])))
      (is (= :long (f 1)))
      (is (thrown? clojure.lang.ExceptionInfo (f "s")))
      (swap! app/subtype-registry assoc String #{Logical})
      (is (identical? logical (dispatch/matching-entry methods ["s"])))
      (is (= :logical (f "s")))
      ;; Simulate replacement of the target without reordering methods.
      (swap! table assoc-in [1 1 :typed-target-fn] (constantly :updated))
      (is (= :updated (f 1)))
      (reset! table {1 (app/index-methods [concrete logical])})
      (is (= :long (f 1)))
      (reset! table {1 (app/index-methods [logical])})
      (is (= :logical (f 1))))))

(deftest value-dependent-or-ambiguous-selection-remains-dynamic
  (let [logical (entry 'Logical :logical)
        x (entry 'long :first)
        y (entry 'Long :second)]
    (is (nil? (app/exact-method (app/index-methods [logical x y]) [Long])))
    (is (nil? (app/exact-method (app/index-methods [logical (assoc x :has-compound-tags true)])
                                [Long])))
    (is (nil? (app/exact-method (app/index-methods [logical x]) [nil])))
    (is (nil? (app/exact-method (app/index-methods [logical x]) [Integer])))))
