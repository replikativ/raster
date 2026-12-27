(ns raster.compiler.ir.scalar-op-test
  (:require [clojure.test :refer [deftest is]]
            [raster.numeric]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.ir.scalar-op :as op]))

(defn- declined [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest admission
  (is (= {:op 'raster.numeric/+ :key :+ :arity 2} (op/operation 'raster.numeric/+)))
  (is (= {:op 'raster.numeric// :key :div :arity 2} (op/operation 'raster.numeric//)))
  (is (= {:op 'raster.numeric/sqrt :key :sqrt :arity 1} (op/operation 'raster.numeric/sqrt)))
  (is (op/accepts? 'raster.numeric/- :float))
  (is (op/accepts? 'raster.numeric/sqrt :double))
  ;; Admitted operation, but not defined on floating values.
  (is (some? (op/operation 'raster.numeric/bit-and)))
  (is (not (op/accepts? 'raster.numeric/bit-and :double))))

(deftest refusal
  ;; Unknown symbol, comparison, :special kind, unqualified, not a symbol.
  (doseq [x ['raster.numeric/no-such-op 'raster.numeric/< 'raster.numeric/mod
             '+ 'select "raster.numeric/+" :+]]
    (is (nil? (op/operation x)) (pr-str x))
    (is (not (op/accepts? x :double)) (pr-str x)))
  ;; A descriptor exists, but no loaded namespace holds the source operation.
  ;; Admission never loads one.
  (doseq [x ['java.lang.Math/sqrt 'raster.not-loaded/sqrt]]
    (is (nil? (find-ns (symbol (namespace x)))))
    (when (= 'java.lang.Math/sqrt x) (is (= :sqrt (intrinsics/canonical x))))
    (is (nil? (op/operation x)))
    (is (nil? (find-ns (symbol (namespace x)))))))

(deftest comparisons
  (is (= {:op 'raster.numeric/< :key :lt :arity 2} (op/comparison 'raster.numeric/<)))
  (doseq [x ['raster.numeric/+ 'raster.numeric/no-such-op 'clojure.core/< 'select '<]]
    (is (nil? (op/comparison x)) (pr-str x)))
  (doseq [dtype [:float :double]]
    (is (= 'boolean (:return-tag (op/comparison-method 'raster.numeric/<= dtype))))))

(deftest laws
  (doseq [o '[raster.numeric/+ raster.numeric/*] k [:associative :commutative]]
    (is (op/law o k)))
  (doseq [o '[raster.numeric/- raster.numeric// raster.numeric/sqrt raster.numeric/<]
          k [:associative :commutative]]
    (is (not (op/law o k)) (pr-str o k))))

(deftest carrier
  (doseq [[o expected] [['raster.numeric/+ 3.0] ['raster.numeric/- -1.0]
                        ['raster.numeric/* 2.0] ['raster.numeric// 0.5]]]
    (let [f (op/apply-op o :float [(float 1) (float 2)])
          d (op/apply-op o :double [1.0 2.0])]
      (is (instance? Float f))
      (is (= (float expected) f))
      (is (instance? Double d))
      (is (= expected d))))
  ;; Wrong carrier in, or a source operation that widens: never coerced.
  (is (= :result-carrier (declined #(op/apply-op 'raster.numeric/+ :float [1.0 2.0]))))
  ;; Host arithmetic is not a region operation, whatever its descriptor says.
  (is (= :+ (intrinsics/canonical 'clojure.core/+)))
  (is (nil? (op/operation 'clojure.core/+)))
  (is (= :operation (declined #(op/apply-op 'raster.numeric/< :double [1.0 2.0]))))
  (is (= :operation (declined #(op/apply-op 'raster.numeric/no-such-op :double [1.0])))))
