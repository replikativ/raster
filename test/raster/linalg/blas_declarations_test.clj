(ns raster.linalg.blas-declarations-test
  "The buffer and effect contract `raster.linalg.blas` declares for its in-place GEMMs.
   The module DCE test (`raster.compiler.passes.scalar.dce-test`) declares the same
   contract for stand-in symbols; this test keeps the real declarations in step with it.
   It loads the namespace only and calls no native code."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.passes.scalar.dce :as dce]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.linalg.blas]))

(deftest in-place-gemms-declare-their-output-buffer
  (doseq [op '[raster.linalg.blas/dgemm! raster.linalg.blas/dgemm-tn!]]
    (testing (str op)
      (is (= {:allocates? false :in-place-arg 2} (descriptor/get-buffer-semantics op)))
      (is (true? (get-in (descriptor/get-op-descriptor op) [:effects :mutating?])))
      (is (= {:mode :accumulate :buf-arg-idx 2} (descriptor/get-buffer-write-mode op)))))
  (let [mutation-targets @#'dce/extract-mutation-targets]
    (is (= '#{dW} (mutation-targets '(raster.linalg.blas/dgemm-tn! dy x dW out-f batch in-f 1.0 0.0))))
    (is (= '#{dx} (mutation-targets '(raster.linalg.blas/dgemm! dy W dx batch out-f in-f 1.0 0.0)))))
  (is (= :io (:effect (effects/descriptor
                       '(raster.linalg.blas/dgemm-tn! dy x dW_buf 2 2 2 1.0 0.0))))
      "the foreign GEMM has no local-only effect proof"))
