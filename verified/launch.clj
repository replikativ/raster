;; Run from the project root with the isolated dependency in design/v0.3/phase-a.md.
(ns ^:ansatz/lean raster.verified.launch
  (:require [ansatz.core :as a]
            [raster.compiler.ir.kernel-launch :as launch]))

(a/load-init!)

;; Natural-number specification. The implementation instead uses quotient and
;; remainder to avoid overflowing a long at n + 255.
(a/defn groups [n :- Nat] Nat (Nat.div (+ n 255) 256))

(a/theorem coverage [n :- Nat]
  (<= n (* (groups n) 256))
  (unfold groups)
  (omega))

(a/theorem minimal [n :- Nat]
  (< (* (groups n) 256) (+ n 256))
  (unfold groups)
  (omega))

(let [inputs (concat (range 4097) (range (- Long/MAX_VALUE 511) Long/MAX_VALUE) [Long/MAX_VALUE])]
  (doseq [n inputs]
    (let [actual (launch/resolve-expression identity (launch/ceil-div n 256))
          expected (groups (bigint n))]
      (when-not (= expected actual)
        (throw (ex-info "Ceiling division disagrees with model"
                        {:n n :expected expected :actual actual})))))
  (prn {:cases (count inputs)}))
