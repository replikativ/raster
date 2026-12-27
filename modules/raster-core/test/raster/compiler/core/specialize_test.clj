(ns raster.compiler.core.specialize-test
  "The method of a generic for one element type."
  (:refer-clojure :exclude [aget aset alength])
  (:require [clojure.test :refer [deftest is]]
            [raster.arrays :refer [aget alength]]
            [raster.compiler.core.specialize :as specialize]
            [raster.core :as raster :refer [deftm broadcast]]
            [raster.numeric :as n]))

(deftm doubled [xs :- (Array Object), w :- (Array float)] :- (Array float)
  (broadcast [w] (n/* 2.0 w)))

(deftm applied [f :- Object, xs :- (Array Object), w :- (Array float)]
  (let [ys (doubled xs w), k (case (alength xs) 1 (f (aget ys 0)) 0.5)]
    (f (n/+ 0.1 (aget ys 0)))
    [k (aget w 0)]))

(def ^:private seen (atom []))
(defn- see [x] (swap! seen conj x) x)
(defn- calls [f & args] (reset! seen []) [(apply f args) @seen])

(defn- types-of
  "How often each type stands on a form of a body."
  [body]
  (frequencies (keep #(not-empty (select-keys (meta %) [:raster.type/tag :raster.type/element])) (tree-seq coll? seq body))))

(deftest a-specialized-body-keeps-the-types-of-its-forms
  (let [here (the-ns 'raster.compiler.core.specialize-test)
        specialized (ns-resolve here (specialize/specialize-fn! #'applied {:element-type 'String :element-class String
                                                                           :fn-bindings '{f see}}))
        ;; A dispatched call specializes `applied` without the binding, in the same Var.
        run @specialized
        generic (raster/ensure-walked-body! (ns-resolve here 'applied_m_Object_objects_floats))
        walked (:walked-body (:raster.core/pipeline-fn-spec (meta specialized)))
        arguments [(object-array ["a"]) (float-array [1.5])]]
    (is (= (types-of generic) (types-of walked)))
    (is (= (apply calls applied see arguments) (apply calls run nil arguments)))))
