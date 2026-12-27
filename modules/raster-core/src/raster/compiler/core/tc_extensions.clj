(ns raster.compiler.core.tc-extensions
  "The annotations that Raster adds to those of TypedClojure: for constants and
  helpers in the bodies of methods, and for functions of Clojure that have
  none. The rules of the typed program are in `typed-program`."
  (:require [clojure.core.typed :as t]
            [clojure.core.typed.load-if-needed :refer [load-if-needed]])
  (:import [clojure.lang IPersistentCollection ITransientCollection]))

;; The checker registers its own annotations when it is first used, over those
;; made before.
(load-if-needed)

;; ================================================================
;; Annotations for unannotated vars used in deftm bodies
;; ================================================================

;; Constants
(t/ann raster.numeric/pi Double)
(t/ann raster.numeric/e Double)
(t/ann raster.numeric/pos-inf Double)
(t/ann raster.numeric/neg-inf Double)
(t/ann raster.numeric/nan-val Double)

;; Clojure core missing annotations
(t/ann ^:no-check clojure.core/object-array [(t/U Long (t/Seqable t/Any)) :-> (Array Object)])
(t/ann ^:no-check clojure.core/long-array [(t/U Long (t/Seqable Long)) :-> (Array long)])
(t/ann ^:no-check clojure.core/float-array [(t/U Long (t/Seqable t/Num)) :-> (Array float)])

(t/ann ^:no-check clojure.core/transient [t/Any :-> (t/Instance ITransientCollection)])
(t/ann ^:no-check clojure.core/conj! [(t/Instance ITransientCollection) t/Any :-> (t/Instance ITransientCollection)])
(t/ann ^:no-check clojure.core/persistent! [(t/Instance ITransientCollection) :-> (t/Instance IPersistentCollection)])
(t/ann ^:no-check clojure.core/vec [t/Any :-> (t/AVec t/Any)])

;; Raster symbolic computation
(t/ann ^:no-check raster.sym.core/unwrap [t/Any :-> t/Any])
;; ->Sym is a record constructor, checked separately
(t/ann raster.sym.core/->Sym [t/Any :-> t/Any])

;; Raster AD
(t/ann ^:no-check raster.ad.reverse/value+grad [[t/Any :-> t/Any] :-> [t/Any :-> t/Any]])
(t/ann raster.ad.jet/->Jet [t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ad.jet/primal [t/Any :-> t/Any])
(t/ann ^:no-check raster.ad.jet/taylor-derivative [t/Any Long :-> t/Any])

;; Raster numeric internals
(t/ann ^:no-check raster.numeric/redispatch [t/Any t/Any :* :-> t/Any])

;; Raster LAPACK/BLAS helpers (int-seg takes 1 arg: value; byte-seg takes 2: alloc + capacity)
(t/ann ^:no-check raster.linalg.lapack/int-seg [Long :-> t/Any])
(t/ann ^:no-check raster.linalg.lapack/byte-seg [Long :-> t/Any])

;; ODE solver constants (SDIRK4 Butcher tableau coefficients)
(t/ann ^:no-check raster.ode.core/sdirk4-a31 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a32 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a41 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a42 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a43 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a51 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a52 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a53 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a54 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b1 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b2 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b3 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b4 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b5 Double)

;; Scientific computing constants
(t/ann ^:no-check raster.sci.distributions/LOG_2PI Double)
(t/ann ^:no-check raster.sci.distributions/SQRT_2 Double)
(t/ann ^:no-check raster.sci.distributions/INV_SQRT_2 Double)
(t/ann ^:no-check raster.sci.distributions/LOG_2 Double)
(t/ann ^:no-check raster.sci.distributions/INV_SQRT_PI Double)
(t/ann raster.sci.distributions/lgamma [Double :-> Double])
(t/ann raster.sci.distributions/regularized-beta-cf [Double Double Double :-> Double])
(t/ann ^:no-check raster.sci.special/INV_SQRT_PI Double)
(t/ann ^:no-check raster.sci.special/SQ2OPI Double)
(t/ann raster.sci.special/lgamma [Double :-> Double])
(t/ann raster.sci.special/digamma [Double :-> Double])
(t/ann raster.sci.special/trigamma [Double :-> Double])
(t/ann raster.sci.special/betainc [Double Double Double :-> Double])

;; Type promotion
(t/ann ^:no-check raster.types.promote/promote [t/Any t/Any :-> t/Any])

;; Symbolic computation
(t/ann ^:no-check raster.sym.fn-algebra/D t/Any)
(t/ann ^:no-check raster.sym.fn-algebra/partial-d [Long :-> t/Any])

;; Geometric algebra helpers
(t/ann ^:no-check raster.ga.core/blade-index [t/Any t/Any :-> Long])
(t/ann ^:no-check raster.ga.core/pseudoscalar [t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-product [t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-filtered [t/Any t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-involution [t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-grade-select [t/Any t/Any :-> t/Any])

;; AD internals
(t/ann ^:no-check raster.ad.jet/jet-const [t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ad.forward/zero-partials [t/Any :-> t/Any])

;; Par constants
(t/ann ^:no-check raster.par/SM-MIX2 Long)

;; BLAS/Panama FFI internals
(t/ann ^:no-check raster.linalg.blas/CBLAS_ROW_MAJOR Integer)
(t/ann ^:no-check raster.linalg.blas/CBLAS_NO_TRANS Integer)
(t/ann ^:no-check raster.linalg.blas/CBLAS_TRANS Integer)
(t/ann ^:no-check raster.linalg.blas/dgemm-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/sgemm-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/dgemv-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/sgemv-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/daxpy-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/saxpy-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/dger-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/sger-mh t/Any)

;; DL optimizer (used in deftm bodies)
(t/ann raster.dl.optim/sgd-step! [(Array double) (Array double) Long Double :-> t/Any])
