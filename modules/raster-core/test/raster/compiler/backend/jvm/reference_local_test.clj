(ns raster.compiler.backend.jvm.reference-local-test
  "A let-bound reference local is proven only by a cast to a resolved class."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :refer [deftm]]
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

;; Member access can resolve the simple name through the dispatch registry
;; (slot-weight takes a Slot). The binding site cannot, so it emits no cast.
;; The local must then not count as proven. The hint is deliberate here.
(deftm hinted-local [x :- Double] :- Double
  (let [^Slot s (owner/opaque-slot x)]
    (.value s)))

(deftest unresolved-binding-tag-is-not-a-proof
  (is (= 3.0 (owner/slot-weight (owner/opaque-slot 1.5))))
  (is (= 1.5 (hinted-local 1.5))))
