(ns raster.compiler.core.resolved-dispatch-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.resolved :as resolved]
            [raster.compiler.core.source-region :as source]
            [raster.compiler.core.inference :as inf]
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

(deftest ordinary-source-has-a-reference-execution
  (let [m (meta (core/resolve-deftm-var #'choose-product))
        plan (source/prepare (::core/deftm-params m) (::core/deftm-source-body m) here)]
    (is (source/current? plan))
    (doseq [args [[2.0 3.0] [5.0 1.0]]]
      (let [expected (source/interpret plan args)]
        (is (= expected (apply choose-product args)))))))

(deftest lexical-and-expansion-boundaries
  (doseq [body '[(let [x y] x) (if x y (do y x)) (unknown x) (quote x)
                 (when x y) (x y) (n/* x missing) (fn [z] z)]]
    (is (nil? (source/prepare '[x y] [body] here)) (pr-str body)))
  (is (nil? (source/prepare '[+ x] '[(+ x x)] here)))
  (is (nil? (source/prepare '[x] '[x x] here)))
  (let [registry inf/typed-macros old @registry]
    (try
      (let [plan (source/prepare '[x] '[(n/+ x x)] here)]
        (inf/register-typed-macro! 'raster.numeric/+ (fn [& _] (throw (AssertionError.))))
        (is (nil? (source/prepare '[x] '[(n/+ x x)] here)))
        (is (not (source/current? plan))))
      (finally (reset! registry old)))))

(deftest stale-lookups-and-in-place-method-changes
  (let [name (gensym "raster.region.")
        scope (create-ns name)
        table (atom {})
        v (intern scope 'op identity)
        plan! #(source/prepare '[x] '[(op x)] scope)]
    (try
      (alter-meta! v assoc ::core/dispatch-table table)
      (let [plan (plan!)]
        (is (= false (source/interpret plan [false])))
        (swap! table assoc 1 [])
        (is (not (source/current? plan)))
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"dependencies changed"
                              (source/interpret plan [1]))))
      (let [plan (plan!)]
        (alter-var-root v (constantly inc))
        (is (not (source/current? plan)))
        (is (= 2 (source/interpret (plan!) [1]))))
      (let [plan (plan!)]
        (ns-unmap scope 'op)
        (intern scope 'op inc)
        (is (not (source/current? plan))))
      (finally (remove-ns name)))))

(deftest binding-query-is-optional-but-diagnostics-are-preserved
  (let [calls (atom [])
        walk #(core/jit-walk-with-tc [%] '[x] '[double] '[Double] here)]
    (with-redefs [inf/safe-tc-binding-tags (fn [& args] (swap! calls conj args) nil)]
      (walk '(n/* x x))
      (is (empty? @calls))
      (walk '(let [y x] y))
      (binding [inf/*tc-warn-on-error?* true] (walk '(n/* x x)))
      (binding [core/*warn-on-boxed-dispatch* true] (walk '(n/* x x)))
      (is (= 3 (count @calls))))))

(core/deftm offset-product [x :- Double] :- Double
  (n/+ 1.25 (n/* 2.0 x)))

(deftest method-owner-and-literal-calls
  (let [v (core/resolve-deftm-var #'offset-product)
        expected (offset-product 4.0)
        plan (source/prepare-method v)]
    (is (= 9.25 expected (source/interpret plan [4.0])))
    (with-redefs-fn {v identity}
      #(is (thrown-with-msg? clojure.lang.ExceptionInfo #"dependencies changed"
                             (source/interpret plan [4.0]))))
    (is (nil? (source/prepare-method #'offset-product)))))

(deftest optional-query-preserves-walked-forms-and-metadata
  (let [forms '[(n/+ (n/* x y) x) (if (clojure.core/< x y) (n/+ x y) y)
                (n/* x x) (clojure.core/- y x) (clojure.core/+ 1 x)]
        capture (fn [body] (mapv #(vector % (meta %)) (tree-seq coll? seq body)))]
    (doseq [[tag ann] [['double 'Double] ['long 'Long] ['float 'Float]]
            form forms]
      (is (source/current? (source/prepare '[x y] [form] here)))
      (let [walk #(capture (core/jit-walk-with-tc [form] '[x y] [tag tag] [ann ann] here))
            ordinary (walk)
            checked (with-redefs [source/prepare (constantly nil)] (walk))]
        (is (= ordinary checked) (str tag " " form))))))
