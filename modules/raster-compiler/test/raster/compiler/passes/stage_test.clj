(ns raster.compiler.passes.stage-test
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast reduce!]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.tc-extensions :as tc]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.forward :as fw]
            [raster.compiler.passes.reverse :as rev]
            [raster.compiler.passes.stage :as s]
            [raster.compiler.passes.stage-workloads :as w]))

(r/deftm ratio [xs :- (Array double) ys :- (Array double)] :- Double
  (let [zs (broadcast [xs ys] (n// (n/- xs ys) ys))]
    (reduce! [a 1.0] [zs] (n/- (n// a 2.0) zs))))
(r/deftm apart [xs :- (Array double) ys :- (Array double)] :- Double
  (let [a (reduce! [s 0.0] [xs] (n/+ s xs))]
    (reduce! [t a] [ys] (n/* t ys))))
(r/deftm modded [xs :- (Array double)] :- (Array double)
  (broadcast [xs] (n/mod xs xs)))
(r/deftm discarded-mod [xs :- (Array double)] :- Double
  (let [unused (broadcast [xs] (n/mod xs xs))]
    (reduce! [a 0.0] [xs] (n/+ a xs))))
(r/deftm mixed [xs :- (Array float)] :- Double
  (reduce! [a 0.0] [xs] (n/+ a (double xs))))
(r/deftm implicit [xs :- (Array float)] :- Double
  (reduce! [a 0.0] [xs] (n/+ a xs)))

(def ^:private stage s/stage)
(defn- reason [thunk]
  (try (thunk) nil (catch clojure.lang.ExceptionInfo e (select-keys (ex-data e) [:declined :at]))))
(defn- bits [xs] (mapv #(Double/doubleToRawLongBits %) (flatten xs)))
(defn- jvm
  "The lazy JIT result of calling the deftm on double arrays."
  [v args]
  (let [y (apply v (map #(if (vector? %) (double-array %) %) args))]
    [(if (double? y) y (vec y))]))

(deftest subtraction-and-division
  ;; One staging serves every length.
  (let [{:keys [program guard!]} (stage #'ratio)]
    (guard!)
    (is (= '[n0] (ir/sizes program)))
    (is (= '#{raster.numeric/- raster.numeric//}
           (set (keep #(when (and (seq? %) (qualified-symbol? (first %))) (first %))
                      (tree-seq coll? seq (nth program 2))))))
    (doseq [k [1 3 17]
            :let [args [(w/values k 0) (mapv #(+ 2.0 %) (w/values k 3))]]]
      (is (= (bits (jvm #'ratio args)) (bits (ir/interpret program args)))))))

(deftest shared-size
  (let [{:keys [program]} (stage #'w/chain)
        x [1.0 -2.0 0.5] y [0.0 1.0 0.5] g [2.0 -2.0 2.0]]
    (is (= '[n0] (ir/sizes program)))
    (is (= '{n0 2} (ir/infer-sizes program [[1.0 2.0] [3.0 4.0]])))
    (is (= {:declined :size :at 'n0} (reason #(ir/infer-sizes program [[1.0 2.0] [3.0]]))))
    (is (= {:declined :size :at 'n0} (reason #(ir/interpret program [[1.0] []]))))
    ;; AD passes accept the symbolic program.
    (is (= [3.0 g g] (ir/interpret (rev/vjp program) [x y 1.0])))
    (is (= [3.0 4.0] (ir/interpret (fw/jvp program) [x y [1.0 1.0 1.0] [1.0 1.0 1.0]])))))

(deftest independent-sizes
  (let [{:keys [program]} (stage #'apart)]
    (is (= '[n0 n1] (ir/sizes program)))
    (doseq [[i j] [[0 3] [2 5] [4 1]]
            :let [args [(w/values i 0) (w/values j 2)]]]
      (is (= {'n0 i 'n1 j} (ir/infer-sizes program args)))
      (is (= (bits (jvm #'apart args)) (bits (ir/interpret program args)))))))

(deftest declines-are-data
  (is (= {:declined :operation :op 'raster.numeric/mod
          :tags '[double double] :return-tag 'double}
         (stage #'modded)))
  ;; A discarded initializer is still an equation of the program.
  (is (= :operation (:declined (stage #'discarded-mod))))
  ;; An explicit conversion does not reach staging. The element binding is
  ;; an Object on the JVM, so (double xs) is RT.doubleCast(Object), which
  ;; the importer refuses before any site exists. Owed to core.
  (let [{:keys [declined host]} (stage #'mixed)]
    (is (= [:static-signature 'doubleCast ["java.lang.Object"]]
           [declined (:method host) (:operands host)])))
  ;; An implicit mixed operation selects the [double float] method of +.
  ;; It is not homogeneous, so it is never silently converted.
  (is (= {:declined :operation :op 'raster.numeric/+ :tags '[double float] :return-tag 'double}
         (stage #'implicit)))
  (let [v (r/resolve-deftm-var #'w/chain)
        {:keys [guard!]} (stage #'w/chain)]
    (is (= {:declined :stale-source} (with-redefs-fn {v identity} #(s/stage v))))
    (is (= :stale-source (:declined (with-redefs-fn {v identity} #(reason guard!)))))))

(deftest workloads
  ;; The C1 slice-1 gate set. A workload outside the fragment records its reason.
  (let [declined {#'par/dot-product {:declined :descriptor :op :static-call}
                  #'par/sum {:declined :static-signature :op :static-call}
                  #'par/norm {:declined :array-expression :op :static-call}
                  #'par/cumsum {:declined :checker :op nil}}]
    (doseq [{v :var args :args} w/workloads
            :let [{:keys [program guard!] :as staged} (stage v {:dtype :double})]]
      (if-let [expected (declined v)]
        (is (= expected (select-keys staged [:declined :op])) (str v))
        (do (guard!)
            (doseq [k [0 1 17]
                    :let [xs (args k)]]
              (is (= (bits (jvm v xs)) (bits (ir/interpret program xs))) (str v " " k))))))))

(deftest parametric-methods
  ;; An (All [T]) method is staged at a specialization. The backing Var
  ;; and the generic Var with a dtype give the same program.
  (let [generic (stage #'par/axpy {:dtype :double})
        backing (stage (r/resolve-deftm-var #'par/axpy {:dtype :double}))]
    (is (= '[n1] (ir/sizes (:program generic))))
    (is (= (:program generic) (:program backing))))
  ;; Owed to core: a derived (non-base) specialization carries no source
  ;; lineage, so the importer cannot tell that it is current.
  (is (= :stale-source (:declined (stage #'par/axpy {:dtype :float}))))
  (is (= {:declined :stale-source} (stage #'par/dot-product {:dtype :float}))))

(deftest checked-carries
  ;; Execute the actual checker expansion, independently of the IR importer.
  (doseq [[op expected empty-value] [[:reduce 13.0 1.0] [:scan [4.0 8.0 13.0] []]
                                    [:map [3.0 4.0 5.0] []]]]
    (let [body (if (= :map op) '(+ xs __tc_i __tc_out) '(+ a xs __tc_i __tc_out))
          form (#'tc/array-expansion op (when-not (= :map op) '[a 1.0]) '[xs] body)
          run (eval (list 'fn '[xs __tc_i __tc_out] form))
          call #(let [v (run (double-array %) 1.0 1.0)] (if (= :reduce op) v (vec v)))]
      (is (= expected (call [1 2 3])))
      (is (= empty-value (call []))))))
