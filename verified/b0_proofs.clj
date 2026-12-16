;; Arithmetic fragment of design/v0.3/numerical-model.md, independent of drivers.
(ns ^:ansatz/lean raster.verified.b0-proofs
  (:require [ansatz.core :as a]))

(a/load-init!)

;; Counts for one generation. Each submitted read keeps its reservation
;; through uncertain delivery, until completion evidence arrives.
(a/defn holds [reads :- Nat writes :- Nat leases :- Nat] Nat
  (+ (+ reads writes) leases))

(a/theorem pending-reader [r :- Nat w :- Nat l :- Nat h :- (< 0 r)]
  (< 0 (holds r w l))
  (unfold holds)
  (omega))

(a/theorem sibling-survives [r :- Nat w :- Nat l :- Nat h :- (< 1 l)]
  (< 0 (holds r w (Nat.sub l 1)))
  (unfold holds)
  (omega))

;; Apply in either order to separate a writer and another access.
(a/theorem separate [x :- Nat n :- Nat y :- Nat i :- Nat
                     order :- (<= (+ x n) y) inside :- (< i (+ x n))]
  (< i y)
  (omega))

;; Only for the same registry and monotone unbounded revisions.
(a/defn stamp [table :- Nat body :- Nat laws :- Nat] Nat
  (+ (+ table body) laws))

(a/theorem no-stale-reuse [t :- Nat b :- Nat l :- Nat
                           u :- Nat c :- Nat m :- Nat
                           ht :- (<= t u) hb :- (<= b c) hl :- (<= l m)
                           hit :- (= (stamp t b l) (stamp u c m))]
  (And (= t u) (And (= b c) (= l m)))
  (unfold stamp at hit)
  (constructor)
  (omega)
  (constructor)
  (omega)
  (omega))

(println "B0 arithmetic lemmas checked")
