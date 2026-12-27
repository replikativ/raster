(ns raster.compiler.core.resolved-dispatch-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.resolved :as resolved]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.typed-program :as typed-program]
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

(core/deftm choose-product [x :- Double y :- Double] :- Double
  (if (clojure.core/< x y) (n/+ (n/* x y) x) y))

(def here (the-ns 'raster.compiler.core.resolved-dispatch-test))

(deftest a-source-is-checked-before-it-is-walked
  (let [calls (atom [])
        check typed-program/check-program
        forms '[(n/* x x) (let [y x] y) (if (< x x) x (n/+ x 1.25))]]
    (with-redefs [typed-program/check-program (fn [method] (swap! calls conj method) (check method))]
      (doseq [form forms]
        (core/jit-walk-with-tc [form] '[x] '[double] '[Double] here 'double))
      (is (= (mapv #(hash-map :params '[x] :annotations '[Double] :tags '[double] :ret 'double :body [%] :ns here) forms)
             @calls)))))

(core/deftm offset-product [x :- Double] :- Double
  (n/+ 1.25 (n/* 2.0 x)))

(deftest typed-scalar-programs
  (is (= 9.25 (offset-product 4.0)))
  (is (= 8.0 (choose-product 2.0 3.0)))
  (is (= 1.0 (choose-product 5.0 1.0))))

(deftest diagnostics-count-walked-calls-without-evaluating-them
  (let [generic '(raster.compiler.core.resolved-dispatch-test/affine-cpu a x b)
        typed '(.invk impl a x b)
        literal (list 'quote [generic typed])
        expr (list 'do literal '(raster.numeric/missing x) '(.invkExtra f x)
                   (list 'clojure.core/identity generic) typed)]
    (is (= {:generic [generic] :typed [typed]} (inf/dispatch-forms expr)))))
