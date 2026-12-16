(ns raster.compiler.core.resolved-dispatch-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.resolved :as resolved]
            [raster.core :as core]
            [raster.numeric :as n]))

;; The same lexical program uses ordinary generic dispatch in the interpreter
;; and Raster's existing typed method machinery when lowered.
(def affine
  {:params [0 1 2]
   :body {:bindings [[3 [:call :multiply [0 1]]] [4 [:call :add [3 2]]]]
          :exit [:return 4]}})

(defmacro define-affine [type]
  (let [locals '[a x b]
        form (resolved/emit-body affine {:multiply 'raster.numeric/* :add 'raster.numeric/+} locals)]
    (list 'raster.core/deftm 'affine-cpu (vec (mapcat #(vector % :- type) locals)) :- type form)))

(define-affine Double)
(define-affine Long)

(deftest typed-cpu-matches-generic-execution
  (doseq [args [[3 4 5] [3.0 4.5 -1.0] [0.0 -5.0 4.0]]]
    (let [expected (resolved/interpret affine {:multiply #'n/* :add #'n/+} args)
          actual (apply affine-cpu args)]
      (is (= expected actual))
      (is (= (class expected) (class actual))))))

(core/deftm structured-difference
  "Read two fields with the same unqualified name."
  [w :- (HMap {:k/w (Array double) :q/w (Array double)})]
  :- Double
  (n/- (aget (:k/w w) 0) (aget (:q/w w) 0)))

(deftest core-only-structured-call
  (is (= 3.0 (structured-difference {:k/w (double-array [5.0]) :q/w (double-array [2.0])})))
  (is (= "Read two fields with the same unqualified name." (:doc (meta #'structured-difference))))
  (is (thrown? clojure.lang.ExceptionInfo (structured-difference {:k/w (double-array [5.0])}))))
