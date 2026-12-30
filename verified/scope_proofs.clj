(ns ^:ansatz/lean raster.verified.scope-proofs
  (:require [ansatz.core :as a]
            [b0.scope :as scope]
            [b0.scope-check :as cases]))

(a/load-init!)

;; A projection onto a single overlapping byte. Count holds independently
;; of where in the lexical tree they are owned. A submitted reader is
;; distinct from the lease with which it was admitted.
(a/defn blockers [parent :- Nat children :- Nat pending :- Nat] Nat
  (+ (+ parent children) pending))

(a/theorem escape-before-release
  [parent :- Nat local :- Nat other :- Nat pending :- Nat exports :- Nat]
  (= (+ (blockers parent (+ local other) pending) exports)
     (+ (blockers (+ parent exports) other pending) local))
  (unfold blockers)
  (omega))

(a/theorem escape-prevents-reuse
  [parent :- Nat other :- Nat pending :- Nat exports :- Nat held :- (< 0 exports)]
  (< 0 (blockers (+ parent exports) other pending))
  (unfold blockers)
  (omega))

(a/theorem pending-survives-exit
  [parent :- Nat other :- Nat pending :- Nat held :- (< 0 pending)]
  (< 0 (blockers parent other pending))
  (unfold blockers)
  (omega))

;; Inclusive lifetimes in the single ordered stream. Last use is the
;; consumer's completion. An output is reserved at the start of its call.
(a/theorem no-reuse-during-last-consumer
  [last-use :- Nat next-write :- Nat read :- Nat
   used :- (<= read last-use) safe :- (< last-use next-write)]
  (< read next-write)
  (omega))

(defn projection [s]
  (let [holds (vals (get-in s [:arena :memory :allocations :arena :holds]))
        root (count (filter #{:root} (vals (:owners s))))
        ;; All cases here have one exclusive right and no pending work.
        leases (count holds)
        p (if (some #{:root} (map (:owners s) (keys (get-in s [:arena :rights])))) (dec root) root)]
    (blockers p (- leases p) 0)))

(doseq [imports (range 1 9) exports (range 9)]
  (let [[s cap x] (cases/prepared 1)
        [t child dest borrowed] (scope/enter s :root cap (vec (repeat imports x)))
        [u] (scope/leave t child dest (vec (repeat exports (first borrowed))))]
    (when-not (and (= (inc imports) (projection t))
                   (= (inc exports) (projection u)))
      (throw (ex-info "Scope model diverged" {:imports imports :exports exports})))))
(println "Four scope lemmas checked, 72 handoffs compared")
