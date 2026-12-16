(ns checked-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [raster.core :as r]
            [raster.numeric :as n]
            [raster.compiler.core.inference :as inf]))

(load-file "../../design/v0.3/checked_frontend.clj")
(require '[checked-frontend :as b])

(r/deftm cube [x :- Double] :- Double
  (let [y (n/* x x) z (n/* y x)] z))
(r/deftm shadow [x :- Double] :- Double
  (let [x (n/* x x)] (let [x (n/+ x 1.25)] x)))
(r/deftm long-sum [x :- Long y :- Long] :- Long (n/+ x y))
(r/deftm choose [b :- Boolean x :- Double] :- Double
  (if b (n/* x x) (n/+ x 1.0)))
(r/deftm constant [x :- Double] :- Double 1)
(r/deftm converted [x :- Double] :- Long x)
(r/deftm mixed [b :- Boolean x :- Double] :- Double (if b x 4))
(r/deftm identity-double [x :- Double] :- Double x)
(r/deftm counted [x :- Long] :- Long
  (loop [i 0 acc x] (if (< i x) (recur (inc i) (n/+ acc x)) acc)))
(r/deftm discard [x :- Long] :- Long (do (n/+ x 1) x))
(r/deftm captured [x :- Double] :- Double ((fn [y] (n/+ y x)) x))
(r/deftm wide [x :- Double] :- Double
  (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x
    (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x
      (n/+ x (n/+ x (n/+ x (n/+ x (n/+ x x))))))))))))))))))))))
(defn backing [v] (r/resolve-deftm-var v))
(defn plan [v] (b/prepare (backing v)))
(defn failure [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest differential
  (doseq [[v inputs] [[#'cube [[2.5] [-0.0] [Double/NaN]]]
                      [#'shadow [[-1.0] [3.0]]]
                      [#'long-sum [[3 5] [0 -7]]]
                      [#'choose [[true 4.0] [false 4.0]]]
                      [#'wide [[2.0]]]]]
    (let [{:keys [reference jvm] :as p} (plan v)]
      (is (fn? jvm) (str v " " (:declined p)))
      (when jvm
        (doseq [args inputs]
          (let [a (apply jvm args) b (apply reference args) c (apply v args)]
            (is (java.util.Objects/equals c a))
            (is (java.util.Objects/equals c b))))))))

(deftest boundaries
  (doseq [v [#'constant #'converted #'mixed]]
    (is (= :return-carrier (:declined (plan v))) (str v)))
  (doseq [v [#'counted #'captured]]
    (is (:declined (plan v)) (str v)))
  (let [v (backing #'identity-double) p (b/prepare v)]
    (doseq [run [(:reference p) (:jvm p)]]
      (is (= :argument-class (failure #(run 2))))
      (is (= :argument-class (failure #(run))))
      (is (= :stale-source (with-redefs-fn {v identity} #(failure (fn [] (run 1.0))))))))
  (let [p (plan #'shadow)]
    (is (= :stale (with-redefs [n/+ (fn [& _] -1.0)] (failure #((:jvm p) 1.0)))))))

(deftest strictness
  (let [p (plan #'discard)]
    (is (:jvm p))
    (doseq [f [(:reference p) (:jvm p) discard]]
      (is (thrown? ArithmeticException (f Long/MAX_VALUE))))))

(deftest lexical-evidence
  (let [ast (b/checked (backing #'shadow))]
    (is (= [[1 [:call :site-1 [0 0]]] [2 [:const 1.25]] [3 [:call :site-3 [1 2]]]]
           (get-in (b/import-region ast) [:region :body :bindings])))
    (is (= :unbound
           (failure #(b/import-region (assoc-in ast [:methods 0 :params 0 :atom] (atom {}))))))))

(let [{:keys [fail error]} (run-tests 'checked-cases)]
  (shutdown-agents)
  (when (pos? (+ fail error)) (System/exit 1)))
