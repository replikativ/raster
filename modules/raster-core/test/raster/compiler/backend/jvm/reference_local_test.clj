(ns raster.compiler.backend.jvm.reference-local-test
  "A let-bound reference local is proven only by a cast to a resolved class."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :refer [deftm]]
            [raster.compiler.core.walker :as walker]
            [raster.compiler.backend.jvm.reference-owner-fixture :as owner]))

;; The selected method's return annotation names Cell by its simple name in
;; another namespace. This namespace does not import the class.
(deftm field-through-local [x :- Double] :- Double
  (let [c (owner/make-cell x)]
    (+ (.value c) (.weight c))))

(deftm keyword-through-local [x :- Double] :- Double
  (let [c (owner/make-cell x)]
    (+ (:value c) (:weight c))))

(deftest return-evidence-names-its-class
  (is (= 4.5 (field-through-local 1.5)))
  (is (= 4.5 (keyword-through-local 1.5))))

;; The return tag stays the simple name the field registry is keyed by, so
;; keyword access on the result is a direct field read in either namespace.
(deftest return-tag-reaches-the-field-registry
  (doseq [[source-ns form] [['raster.compiler.backend.jvm.reference-owner-fixture
                             '(let [c (make-cell x)] (:weight c))]
                            ['raster.compiler.backend.jvm.reference-local-test
                             '(let [c (owner/make-cell x)] (:weight c))]]]
    (let [walked (walker/walk-body form {:source-ns (the-ns source-ns)
                                         :type-env {'x {:tag 'double}}})
          heads (set (keep #(when (seq? %) (first %)) (tree-seq coll? seq walked)))]
      (is (contains? heads '.weight) (pr-str source-ns walked))
      (is (not (contains? heads :weight)) (pr-str source-ns walked)))))

;; opaque-slot declares no return, so the call proves nothing about s. The
;; hint names a class, and the binding casts to it before member access
;; trusts it. The hint is deliberate here.
(deftm hinted-local [x :- Double] :- Double
  (let [^Slot s (owner/opaque-slot x)]
    (.value s)))

(deftest unresolved-binding-tag-is-not-a-proof
  (is (= 3.0 (owner/slot-weight (owner/opaque-slot 1.5))))
  (is (= 1.5 (hinted-local 1.5))))
