(ns raster.compiler.passes.parallel.index-expression-test
  (:require [clojure.test :refer [are deftest is]]
            [raster.compiler.ir.kernel-body :as body]
            [raster.compiler.ir.kernel-launch :as launch]
            [raster.compiler.ir.index-expression :as index-expression]))

(defn- fail!
  [reason message data]
  (throw (ex-info message (assoc data :reason reason))))

(deftest typed-launch-projection-widens-operands-before-arithmetic
  (let [dtypes {'rows :int 'width :int}
        lowered (index-expression/lower-typed
                 (with-meta '(clojure.core/* rows width) {:raster.type/tag 'long})
                 #{'rows 'width} dtypes :long fail!)
        projected (index-expression/to-launch-expression lowered fail!)]
    (is (= :mul (:op lowered)))
    (is (= [:long :long] (mapv :dtype (:arguments lowered))))
    (is (every? #(= :exact (:overflow %)) (:arguments lowered)))
    (is (= :long (launch/typed-expression-dtype projected dtypes)))
    (is (= #{'rows 'width} (launch/expression-references projected)))))

(deftest maximum-round-trips-from-kernel-index-to-launch-algebra
  (let [projected (index-expression/to-launch-expression
                   (body/expression :max 1 'rows) fail!)]
    (is (= #{'rows} (launch/expression-references projected)))
    (is (= 1 (launch/resolve-expression {'rows 0} projected)))
    (is (= 7 (launch/resolve-expression {'rows 7} projected)))))

(deftest checked-launch-algebra-projects-back-into-kernel-index-algebra
  (let [source (launch/product (launch/runtime-value 'rows)
                               (launch/maximum (launch/runtime-value 'heads) 1))
        lowered (index-expression/lower source #{'rows 'heads} fail!)]
    (is (= :mul (:op lowered)))
    (is (= 'rows (first (:arguments lowered))))
    (is (= :max (:op (second (:arguments lowered)))))))

(deftest typed-launch-projection-declines-int-overflow-semantics
  (let [reason (try
                 (index-expression/lower-typed
                  (with-meta '(clojure.core/* rows width) {:raster.type/tag 'int})
                  #{'rows 'width} {'rows :long 'width :long} :int fail!)
                 nil
                 (catch clojure.lang.ExceptionInfo error
                   (:reason (ex-data error))))]
    (is (= :index-expression-overflow reason))))

(deftest typed-launch-projection-requires-authoritative-compound-width
  (let [reason (try
                 (index-expression/lower-typed
                  '(clojure.core/* rows width)
                  #{'rows 'width} {'rows :int 'width :int} :long fail!)
                 nil
                 (catch clojure.lang.ExceptionInfo error
                   (:reason (ex-data error))))]
    (is (= :index-expression reason))))

(deftest wrapping-raster-int-arithmetic-is-not-exact-launch-algebra
  (let [reason (try
                 (index-expression/lower-typed
                  (with-meta '(raster.numeric/* rows width) {:raster.type/tag 'int})
                  #{'rows 'width} {'rows :int 'width :int} :int fail!)
                 nil
                 (catch clojure.lang.ExceptionInfo error
                   (:reason (ex-data error))))]
    (is (= :index-expression-overflow reason))))

(deftest explicit-floating-to-integer-index-cast-uses-typed-scalar-ssa
  (let [floating-product (with-meta '(clojure.core/* u 8.0)
                           {:raster.type/tag 'double})]
    (is (index-expression/requires-scalar-evaluation?
         (list 'clojure.core/int floating-product)))
    (is (not (index-expression/requires-scalar-evaluation?
              (list 'clojure.core/int
                    (with-meta '(clojure.core/rem i 4) {:raster.type/tag 'long})))))))

(deftest a-name-inside-an-index-stands-for-its-expression
  (is (= (body/expression :add (body/expression :mul 'i 'width) 'j)
         (index-expression/lower '(let* [n (int width) row (clojure.core/* i (long n))]
                                    (clojure.core/+ row j))
                                 '#{i j width} fail!))))

(def ^:private square
  "The square of an `int` n, which wraps."
  (with-meta '(clojure.core/* (clojure.core/int n) (clojure.core/int n)) {:raster.type/tag 'int}))

(deftest an-index-with-a-name-that-may-fail
  (doseq [index ['(let* [unused (clojure.core/quot 1 0)] i)
                 '(let* [unused (throw (ex-info "x" {}))] i)
                 '(let* [i (clojure.core/quot i 2)] i)
                 '(let* [k (clojure.core/int 4294967296)] k)
                 '(let* [k (clojure.core/int (clojure.core/+ 2147483647 1))] i)
                 '(let* [n (clojure.core/int 65536) k (clojure.core/int (clojure.core/* (long n) (long n)))] i)
                 '(let* [k (clojure.core/* (clojure.core/* 2147483647 2147483647) 3)] i)
                 '(let* [k 4294967296] (clojure.core/int k))
                 '(let* [k (clojure.core/unchecked-inc-int (clojure.core/int 2147483647))] (clojure.core/+ 2147483648 (long k)))
                 (list 'let* '[n (clojure.core/int 65536)] (list 'long square))
                 (list 'let* ['n '(clojure.core/int 65536)
                              'stride (with-meta '(clojure.core/* n n) {:raster.type/tag 'int})]
                       '(clojure.core/* i (long stride)))]]
    (is (= :index-expression
           (try (index-expression/lower index '#{i} fail!)
                (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))))

(deftest a-wrapping-index-is-computed-in-its-own-width
  (are [index needed?] (= needed? (index-expression/requires-scalar-evaluation? index))
    (list 'let* '[n (clojure.core/int 65536)] (list 'long square)) true
    (list 'let* '[n (clojure.core/int 256)] (list 'long square)) false
    '(let* [n (clojure.core/int 65536)] (clojure.core/* (clojure.core/int n) (clojure.core/int n))) false
    '(clojure.core/unchecked-int i) true
    '(clojure.core/unchecked-int 7) false
    '(clojure.core/+ (clojure.core/* i width) (clojure.core/int j)) false))
