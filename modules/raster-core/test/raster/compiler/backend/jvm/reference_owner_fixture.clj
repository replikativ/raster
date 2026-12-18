(ns raster.compiler.backend.jvm.reference-owner-fixture
  "Declares value types and methods whose annotations name them by simple
   name. Consumers in other namespaces do not import the classes."
  (:require [raster.core :refer [deftm defvalue]]))

;; Cell is only ever returned, so no dispatch table records its simple name.
(defvalue Cell [value :- Double, weight :- Double])

(deftm make-cell [x :- Double] :- Cell
  (->Cell x (* 2.0 x)))

;; Slot is also a parameter type, which registers its simple name globally.
(defvalue Slot [value :- Double, weight :- Double])

(deftm slot-weight [s :- Slot] :- Double
  (.weight s))

(deftm opaque-slot [x :- Double]
  (->Slot x (* 2.0 x)))
