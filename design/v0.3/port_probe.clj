(ns port-probe
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [raster.core :refer [deftm defvalue]]
            [raster.numeric :as n]
            [raster.arrays :as arr]
            [raster.types.number-types]
            [raster.types.promote :as p]
            [raster.compiler.pipeline :as pl])
  (:import [raster.types.number_types Real Signed AbstractFloat]))

(deftm route [x :- Real y :- Real] :- Long 1)
(deftm route [x :- Signed y :- Real] :- Long 2)
(deftm route [x :- Real y :- AbstractFloat] :- Long 3)
(deftm route [x :- Signed y :- AbstractFloat] :- Long 4)
(deftm route [x :- Long y :- Double] :- Long 5)
(deftm crossed [x :- Signed y :- Real] :- Long 6)
(deftm crossed [x :- Real y :- AbstractFloat] :- Long 7)
(defvalue Point [x :- Double y :- Double])
(deftm norm2 [p :- Point] :- Double
  (let [x (.-x p) y (.-y p)] (n/+ (n/* x x) (n/* y y))))
(deftm squares (All [T] [xs :- (Array T) len :- Long] :- T
                    (loop [i 0 s 0.0]
                      (if (< i len)
                        (let [x (arr/aget xs i)]
                          (recur (inc i) (n/+ s (n/* x x))))
                        s))))

(def casts {:i32 int :i64 long :f32 float :f64 double})
(def tags {:i32 'Integer :i64 'Long :f32 'Float :f64 'Double})
(defn encode [x]
  (cond
    (instance? Double x) [:f64 (Double/doubleToRawLongBits x)]
    (instance? Float x) [:f32 (Float/floatToRawIntBits x)]
    (instance? Long x) [:i64 x]
    (instance? Integer x) [:i32 x]
    :else (throw (ex-info "Unexpected carrier" {:value x}))))

(deftm only64 [x :- Double y :- Double] :- Double (+ x y))

(def ordinary
  {:missing only64 :converted #(only64 (double %1) %2)
   :route route :ambiguous crossed :add n/+ :overflow n/+
   :promote #(first (p/promote %1 %2))
   :widen #(p/convert (p/type-tag Double) %)
   :narrow #(p/convert (p/type-tag Long) %)
   :point norm2 :squares squares})

;; Generate closed, monomorphic call sites independently of the oracle's
;; expected result. Leave the result unannotated to expose its carrier.
(def nested
  (memoize
   (fn [op types]
     (if (= op :squares)
       (pl/compile-aot #'squares :dtype (case (first types) :f32 :float :f64 :double))
       (let [name (gensym "site")
             params (if (= op :point) '[x :- Point]
                        (vec (mapcat #(vector %1 :- (tags %2)) '[x y] types)))
             body (case op
                    :missing '(only64 x y)
                    :converted '(only64 (double x) y)
                    :route '(route x y)
                    :ambiguous '(crossed x y)
                    (:add :overflow) '(n/+ x y)
                    :promote '(first (p/promote x y))
                    :widen '(p/convert (p/type-tag Double) x)
                    :narrow '(p/convert (p/type-tag Long) x)
                    :point '(norm2 x))]
         (eval (list 'deftm name params body))
         (var-get (resolve name)))))))

(defn inputs [op types xs]
  (case op
    :point [(apply ->Point xs)]
    :squares [((case (first types) :f32 float-array :f64 double-array) xs) (long (count xs))]
    (mapv #((casts %1) %2) types xs)))

;; Pin both observations for the specific differences under discussion.
;; A new mismatch or a change in either implementation needs review.
(def differences
  {[:ambiguous [:i64 :f64] [3 2] :method-error] [:i64 6]
   [:overflow [:i64 :i64] [9223372036854775807 1] [:i64 -9223372036854775808]] :arithmetic
   [:narrow [:f64] [3.5] :inexact] [:i64 3]
   [:narrow [:f64] [-0.75] :inexact] [:i64 0]
   [:narrow [:f64] [1.0e20] :inexact] [:i64 9223372036854775807]})

(defn run-case [[op types xs expected :as row]]
  (let [run (fn [f]
              (try (encode (apply f (inputs op types xs)))
                   (catch clojure.lang.ExceptionInfo e
                     (if (and (= :missing op)
                              (= [Float Double] (:types (ex-data e)))
                              (= '[[double double]] (:available-methods (ex-data e))))
                       :method-error (throw e)))
                   (catch ArithmeticException e
                     (if (= :overflow op) :arithmetic (throw e)))))
        a (run (ordinary op))
        b (run (nested op types))
        target (get differences row expected)]
    (if (= target a b)
      (if (= expected a) :pass :documented)
      (do (prn :unexpected row :ordinary a :compiled b) :failure))))

(with-open [r (io/reader (first *command-line-args*))]
  (let [rows (mapv edn/read-string (line-seq r))]
    (when-not (= 82 (count rows) (count (set (map pop rows))))
      (throw (ex-info "Incomplete or duplicate fixtures" {})))
    (doseq [cases [rows (reverse rows)]]
      (let [summary (frequencies (map run-case cases))]
        (prn :summary summary)
        (when-not (= {:pass 77 :documented 5} summary)
          (throw (ex-info "Portability regression" summary)))))))
(shutdown-agents)
