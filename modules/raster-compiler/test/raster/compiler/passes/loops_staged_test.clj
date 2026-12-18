(ns raster.compiler.passes.loops-staged-test
  "Staged deftm methods compiled through the sequential lowering, against
  the lazy JIT."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.stage :as stage]
            [raster.compiler.passes.stage-workloads :as w])
  (:import [java.lang.management ManagementFactory]))

(def ^:private gated
  [[#'w/chain (fn [k] [(w/values k 0) (w/values k 1)])]
   [#'w/two-maps (fn [k] [(w/values k 0) (w/values k 1)])]
   [#'par/axpy (fn [k] [0.3 (w/values k 0) (w/values k 1)])]
   [#'par/sum (fn [k] [(w/values k 0)])]
   [#'par/norm (fn [k] [(w/values k 0)])]
   [#'w/float-sum (fn [k] [(mapv float (w/values k 0))])]
   [#'w/narrowed-sum (fn [k] [(conj (w/values k 0) 3e38 3e38)])]])

(deftest workloads-equal-the-lazy-jit
  (doseq [[v args] gated
          :let [{f :fn :keys [program declined] :as compiled} (jvm/compile-staged v :dtype :double)]]
    (is (nil? declined) (pr-str v compiled))
    (doseq [k [0 1 17]
            :let [xs (lt/native program (args k))]]
      (is (= (lt/bits [(apply v xs)]) (lt/bits [(apply f xs)])) (str v " " k))))
  ;; A staging decline is returned unchanged.
  (doseq [v [#'par/dot-product #'par/cumsum]]
    (is (= (stage/stage v {:dtype :double}) (jvm/compile-staged v :dtype :double)) (str v))))

(deftest size-equality-is-checked-on-call
  (let [{f :fn} (jvm/compile-staged #'w/chain)]
    (is (= {:reason :size :size 'n0 :lengths [2 3] :inputs '[a0 a1]}
           (try (f (double-array 2) (double-array 3)) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e)))))))

(defn- allocated-per-call [f args]
  (let [bean (ManagementFactory/getThreadMXBean)
        id (.getId (Thread/currentThread))
        bytes #(.getThreadAllocatedBytes ^com.sun.management.ThreadMXBean bean id)
        calls 2000]
    (dotimes [_ 20000] (apply f args))
    (let [args (object-array args)
          before (bytes)]
      (dotimes [_ calls] (.applyTo ^clojure.lang.IFn f (seq args)))
      (/ (double (- (bytes) before)) calls))))

(deftest no-boxing-in-the-loop
  ;; Per call: the boxed return value and the argument seq, independent of
  ;; the length. axpy allocates its result array (32,784 bytes at 4,096).
  (let [xs (double-array (w/values 4096 0)) ys (double-array (w/values 4096 1))
        sum (allocated-per-call (:fn (jvm/compile-staged #'par/sum :dtype :double)) [xs])
        axpy (allocated-per-call (:fn (jvm/compile-staged #'par/axpy :dtype :double)) [0.3 xs ys])]
    (println "allocated bytes per call: sum" sum "axpy" axpy)
    (is (< sum 128))
    (is (< 32784 axpy (+ 32784 256)))))

(r/deftm shifted [xs :- (Array double)] :- (Array double)
  (broadcast [xs] (n/+ xs 2.0)))

(defn- redefine! [op]
  (binding [*ns* (the-ns 'raster.compiler.passes.loops-staged-test)]
    (eval (list 'r/deftm 'shifted '[xs :- (Array double)] :- '(Array double)
                (list 'broadcast '[xs] (list op 'xs 2.0))))))

(deftest stale-definitions-are-not-reused
  (let [xs (double-array [1.0 2.0])]
    (try
      (redefine! 'n/+)
      (is (= [3.0 4.0] (vec ((:fn (jvm/compile-staged #'shifted)) xs))))
      ;; A redefinition of the staged method is staged again and used.
      (redefine! 'n/*)
      (is (= [2.0 4.0] (vec ((:fn (jvm/compile-staged #'shifted)) xs))))
      (finally (redefine! 'n/+))))
  ;; A replaced operation Var: staging selects again and declines, because
  ;; the live root is no longer the registered dispatcher.
  (is (= :dispatcher (:declined (with-redefs-fn {#'n/to-double identity}
                             #(jvm/compile-staged #'par/sum :dtype :double))))))
