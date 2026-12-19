(ns raster.compiler.core.checked-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r]
            [raster.compiler.core.checked :as b]
            [raster.numeric :as n]))

(r/deftm sine [x :- Double] :- Double (StrictMath/sin x))
(r/deftm shadow [x :- Double] :- Double
  (let [x (n/* x x)] (let [x (n/+ x 1.25)] x)))
(r/deftm rotate [x :- Long y :- Long limit :- Long] :- Long
  (loop [i 0 a x b y]
    (if (< i limit) (recur (inc i) b a) a)))
(defn backing [v] (r/resolve-deftm-var v))
(defn failure [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest host-validation
  (let [ast (b/checked (backing #'sine))
        path [:methods 0 :body :ret]]
    (is (= :descriptor (failure #(b/import-region (assoc-in ast (conj path :validated?) false)))))
    (is (= :static-signature (failure #(b/import-region (assoc-in ast (into path [:args 0 :tag]) Long/TYPE)))))
    (is (= :static-signature (failure #(b/import-region (assoc-in ast (into path [:args 0 :o-tag]) Long/TYPE)))))
    (is (= :static-signature (failure #(b/import-region (assoc-in ast (conj path :method) 'absent)))))))

(deftest checked-loop-boundaries
  (let [v (backing #'rotate)
        ast (b/checked v)
        program (b/import-region ast)
        loop-path [:methods 0 :body :ret]
        recur-path (into loop-path [:body :ret :then])
        slots (get-in program [:region :body :exit 1])]
    (is (= :recur-target
           (failure #(b/import-region (assoc-in ast (conj recur-path :loop-id)
                                                (get-in ast [:methods 0 :loop-id]))))))
    ;; The first carry is seeded by the literal 0 and re-typed by its
    ;; recurrence (adapt-literals); the second is seeded by a value.
    (is (= :loop-carrier
           (failure #(b/verify-abi (assoc-in program [:tags (second slots)] 'double) (meta v)))))
    (is (= :recur-carrier
           (failure #(b/verify-abi
                      (assoc-in program [:region :body :exit 3 :exit 2 :exit 1 0]
                                (get-in program [:region :body :exit 3 :exit 1]))
                      (meta v)))))))

(deftest lexical-evidence
  (let [ast (b/checked (backing #'shadow))]
    (is (= [[1 [:call :site-1 [0 0]]] [2 [:const 1.25]] [3 [:call :site-3 [1 2]]]]
           (get-in (b/import-region ast) [:region :body :bindings])))
    (is (= :unbound
           (failure #(b/import-region (assoc-in ast [:methods 0 :params 0 :atom] (atom {}))))))))
