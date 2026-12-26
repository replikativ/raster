(ns raster.compiler.core.typed-annotations
  "Annotations that typed programs need: of Clojure functions that have none or
  that take more than theirs says, and of Raster functions at all their
  parameters."
  (:require [clojure.core.typed :as t]
            [clojure.core.typed.load-if-needed :refer [load-if-needed]]
            [raster.compiler.core.tc-extensions])
  (:import [clojure.lang IPersistentCollection ITransientCollection]))

;; The checker registers its own annotations when it is first used, over those
;; made before.
(load-if-needed)

(t/ann ^:no-check clojure.core/transient [t/Any :-> (t/Instance ITransientCollection)])
(t/ann ^:no-check clojure.core/conj! [(t/Instance ITransientCollection) t/Any :-> (t/Instance ITransientCollection)])
(t/ann ^:no-check clojure.core/persistent! [(t/Instance ITransientCollection) :-> (t/Instance IPersistentCollection)])
(t/ann ^:no-check clojure.core/vec [t/Any :-> (t/AVec t/Any)])

(t/ann ^:no-check raster.ad.jet/jet-const [t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-filtered [t/Any t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-involution [t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-grade-select [t/Any t/Any :-> t/Any])
