(ns raster.compiler.passes.scalar.fixpoint-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.semantic-fingerprint :as semantic-fingerprint]
            [raster.compiler.passes.scalar.binding-types :as binding-types]
            [raster.compiler.passes.scalar.fixpoint :as fixpoint]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.local-products :as local-products]
            [raster.compiler.passes.scalar.soa-lower :as soa-lower]))

(defn- isolated-fixpoint [input expand]
  ;; Isolate termination from producer behavior. Real compiled workloads remain
  ;; covered by pipeline-quality-test; these controls exercise metadata invisible
  ;; to Clojure = without asking another pass to invent that metadata for us.
  (with-redefs-fn
    {#'inline/expand-for-backends (fn [form & _] (expand form))
     #'soa-lower/lower-local-constructors (fn [form & _] form)
     #'local-products/lower-local-products identity
     #'binding-types/tag-binding-types (fn [form & _] form)
     #'binding-types/carry-void-binding-contracts identity}
    #(fixpoint/fixpoint input {})))

(deftest fixpoint-consumes-metadata-only-repairs
  (let [input '(let* [value 1.0] value)
        repaired (list 'let* (second input)
                       (with-meta 'value {:raster.type/tag 'double}))
        seen (atom [])
        result (isolated-fixpoint input (fn [form] (swap! seen conj form) repaired))]
    (is (= input repaired) "ordinary equality misses the retained reference type")
    (is (= 2 (count @seen)) "the next iteration must consume newly retained facts")
    (is (= 'double (:raster.type/tag (meta (last (second @seen))))))
    (is (= 'double (:raster.type/tag (meta (last (:form result))))))
    (is (= 1 (get-in result [:stats :fixpoint-iterations])))))

(deftest fixpoint-stability-retains-the-latest-form
  (let [input (with-meta '(let* [value 1.0] value) {:line 1})
        latest (with-meta input {:line 900 :column 12})
        seen (atom 0)
        result (isolated-fixpoint input (fn [_] (swap! seen inc) latest))]
    (is (= 1 @seen) "source locations alone do not require another iteration")
    (is (= {:line 900 :column 12} (meta (:form result))))))

(deftest fixpoint-compares-numeric-carriers-and-semantic-metadata
  (doseq [[left right] [[0.0 -0.0] [(float 1.0) (double 1.0)]
                       [(with-meta 'value {:raster.type/tag 'float})
                        (with-meta 'value {:raster.type/tag 'double})]
                       [(with-meta '[x] {:raster.type/element 'float})
                        (with-meta '[x] {:raster.type/element 'double})]]]
    (is (not (#'fixpoint/fixpoint-equivalent? left right))))
  (is (#'fixpoint/fixpoint-equivalent? Double/NaN Double/NaN)))

(deftest unsupported-fixpoint-evidence-does-not-certify-stability
  (let [input (with-meta '(let* [value 1.0] value) {:tag Double})
        seen (atom 0)
        result (isolated-fixpoint input
                 (fn [form] (vary-meta form assoc :line (swap! seen inc))))]
    (is (= 5 @seen) "unsupported runtime metadata uses the existing iteration cap")
    (is (= 5 (get-in result [:stats :fixpoint-iterations])))
    (is (= 5 (:line (meta (:form result)))))
    (is (identical? Double (:tag (meta (:form result))))))
  (let [failure (ex-info "unexpected fingerprint failure" {:reason :different-error})]
    (with-redefs [semantic-fingerprint/equivalent? (fn [& _] (throw failure))]
      (is (identical? failure
                     (try (#'fixpoint/fixpoint-equivalent? 'x 'x)
                          (catch clojure.lang.ExceptionInfo error error)))))))

(deftest binding-tagging-carries-the-void-statement-contract
  (doseq [expression [(with-meta '(dotimes [i n] (clojure.core/aset output i 0.0))
                         {:raster.type/tag 'float})
                      '(raster.par/segmented-fold-map!
                        [output] [[segment segment-count]] index width
                        [[sum 0.0 :float width sum]] [(float sum)])]]
    (let [tagged (binding-types/tag-binding-types
                  (list 'let* ['effect expression] 'output) {})
          binder (first (second tagged))]
      (is (:raster.effect/effectful (meta binder))
          (str "missing statement contract for " (first expression))))))

(deftest void-contract-carrying-reaches-bindings-inside-opaque-loops
  (let [form '(let* [outer
                     (dotimes [i n]
                       (let* [_ (dotimes [j i] (clojure.core/aset output j 0.0))]
                         nil))]
                output)
        carried (binding-types/carry-void-binding-contracts form)
        inner-binder (-> carried second second (nth 2) second first)]
    (is (:raster.effect/effectful (meta (first (second carried)))))
    (is (:raster.effect/effectful (meta inner-binder)))))

(deftest void-contract-carrying-marks-only-unused-effect-loop-results
  (let [effect-loop '(loop* [i 0]
                       (if (< i n)
                         (do (clojure.core/aset output i 0.0) (recur (inc i)))
                         nil))
        unused (binding-types/carry-void-binding-contracts
                (list 'let* ['_ effect-loop 'answer 1] 'answer))
        consumed (binding-types/carry-void-binding-contracts
                  (list 'let* ['result effect-loop 'answer '(if result 1 2)] 'answer))]
    (is (:raster.effect/effectful (meta (first (second unused)))))
    (is (not (:raster.effect/effectful (meta (first (second consumed)))))
        "an observable nil result is not silently reclassified as a GPU statement")))
