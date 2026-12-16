(ns ^:ansatz/lean raster.verified.resident-proofs
  (:require [ansatz.core :as a]
            [b0.resident :as r]
            [b0.resident-check :as cases]))

(a/load-init!)

;; Projection at a single byte of one generation. Count read reservations
;; once, including pending and uncertain ones. Rejection or definite drain
;; retires a read. Handle release only changes the separate lease count.
(a/defn readers [issued :- Nat retired :- Nat leases :- Nat] Nat
  (+ (Nat.sub issued retired) leases))

(a/theorem release-with-outstanding-read
  [i :- Nat d :- Nat l :- Nat pending :- (< d i)]
  (< 0 (readers i d (Nat.sub l 1)))
  (unfold readers)
  (omega))

(a/theorem reserve-before-release
  [i :- Nat d :- Nat l :- Nat valid :- (<= d i) held :- (< 0 l)]
  (= (readers (+ i 1) d (Nat.sub l 1)) (readers i d l))
  (unfold readers)
  (omega))

(a/theorem zero-requires-all-retired
  [i :- Nat d :- Nat l :- Nat valid :- (<= d i) free :- (= (readers i d l) 0)]
  (And (= i d) (= l 0))
  (unfold readers at free)
  (constructor)
  (omega)
  (omega))

;; Projection of two half-open byte spans. Models empty spans too.
(a/defn shared [x :- Nat y :- Nat u :- Nat v :- Nat] Nat
  (Nat.sub (Nat.min y v) (Nat.max x u)))

(a/theorem common-byte-blocks
  [x :- Nat y :- Nat u :- Nat v :- Nat b :- Nat
   xl :- (<= x b) yh :- (< b y) ul :- (<= u b) vh :- (< b v)]
  (< 0 (shared x y u v))
  (unfold shared)
  (omega))

;; Same generation, monotone reservation serials. A fresh writer follows
;; every issued stamp. A rejected reservation also consumes its serial.
(a/theorem fresh-byte-version
  [old :- Nat next :- Nat writer :- Nat issued :- (< old next)
   monotone :- (<= next writer)]
  (< old writer)
  (omega))

(println "Resident ownership lemmas checked")

;; Execute the very definitions above, on all prefixes of the bounded model.
(let [visits (atom 0)
      histories
      (cases/explore
       (fn [s leases outstanding]
         (swap! visits inc)
         (let [actual (count (get-in s [:allocations :x :holds]))
               expected (readers 2 (- 2 outstanding) leases)]
           (when-not (= expected actual)
             (throw (ex-info "Reservation accounting diverged" {:expected expected :actual actual}))))))]
  (prn {:histories histories :prefixes @visits}))

(let [s (cases/initial)
      spans (for [i (range 9) j (range i 9)] [i j])]
  (doseq [[x y :as kept] spans
          :let [[p _] (r/retain s :x kept)]
          [u v :as write] spans]
    (when-not (= (pos? (shared x y u v)) (nil? (r/reserve p [] [[:x write]])))
      (throw (ex-info "Span admission diverged" {:kept kept :write write}))))
  (prn {:pairs (* (count spans) (count spans))}))
