(ns ^:ansatz/lean raster.verified.linear-proofs
  (:require [ansatz.core :as a] [checked-linear :as lin]))
(a/load-init!)
(a/defn row [a :- Int b :- Int u :- Int v :- Int] Int (+ (* a u) (* b v)))
(a/defn accumulate [old :- Int k :- Int seed :- Int] Int (+ old (* k seed)))
(a/theorem row-pairing
  [a :- Int b :- Int u :- Int v :- Int x :- Int y :- Int s :- Int]
  (= (+ (row x y u v) (* s (row a b u v)))
     (row (accumulate x a s) (accumulate y b s) u v))
  (unfold row accumulate)
  (ring))

;; Two occurrences of the same source must contribute separately.
(a/theorem repeated-source-pairing
  [a :- Int b :- Int u :- Int x :- Int s :- Int]
  (= (+ (* x u) (* s (row a b u u)))
     (* (accumulate (accumulate x a s) b s) u))
  (unfold row accumulate)
  (ring))

;; Output ports for the inputs supply pre-existing adjoints. Use one saved
;; coefficient and one literal. All intermediate integers are exact doubles.
(let [domain [-2 0 1]]
  (doseq [alias? [false true] b domain
          :let [ports (if alias? [[0 Double]] [[0 Double] [1 Double]])
                p {:inputs ports :outputs (conj ports [2 Double])
                   :rows [[2 Double [[0 [:read 0]] [(if alias? 0 1) (double b)]]]]
                   :residuals {0 Double}}
                t (lin/transpose p)]
          [a u v] (for [a domain u domain v (if alias? [u] domain)] [a u v])
          [x y s] (for [x domain y (if alias? [0] domain) s domain] [x y s])]
    (let [saved {0 (double a)}
          tangent (mapv double (if alias? [u] [u v]))
          seeds (mapv double (if alias? [x s] [x y s]))
          fwd (lin/run p saved tangent)
          rev (lin/run t saved seeds)
          expected (if alias?
                     [(accumulate (accumulate x a s) b s)]
                     [(accumulate x a s) (accumulate y b s)])]
      (when-not (and (= fwd (conj tangent (double (row a b u v))))
                     (= rev (mapv double expected)))
        (throw (ex-info "Linear program disagrees with checked definitions"
                        {:program p :saved saved :tangent tangent :seeds seeds}))))))

(println "Two local transpose laws checked, 2430 comparisons passed")
