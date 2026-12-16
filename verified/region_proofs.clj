(ns ^:ansatz/lean raster.verified.region-proofs
  (:require [ansatz.core :as a]
            [b0.region :as region]))

(a/load-init!)

;; Spatial conservation also applies when a slice is unavailable to the
;; caller because it has moved into a live operation.
(a/defn width [lo :- Nat hi :- Nat] Nat (Nat.sub hi lo))

(a/theorem partition-preserves-capacity
  [lo :- Nat mid :- Nat hi :- Nat l :- (<= lo mid) r :- (<= mid hi)]
  (= (+ (width lo mid) (width mid hi)) (width lo hi))
  (unfold width)
  (omega))

;; If the right lane reads an old byte within its destination, no earlier
;; interval can overwrite it. The other direction is symmetric.
(a/theorem earlier-writer-excluded
  [end :- Nat start :- Nat read-lo :- Nat byte :- Nat
   sep :- (<= end start) inside :- (<= start read-lo) access :- (<= read-lo byte)]
  (<= end byte)
  (omega))

(a/theorem later-writer-excluded
  [end :- Nat start :- Nat read-hi :- Nat byte :- Nat
   sep :- (<= end start) inside :- (<= read-hi end) access :- (< byte read-hi)]
  (< byte start)
  (omega))

;; Run the checked width definition against the actual split transition.
(doseq [n (range 2 18) at (range 1 n)]
  (let [[s cap] (region/arena n n)
        [p left right] (region/split s cap at)
        size #(apply width (get-in p [:rights %]))]
    (when-not (= (width 0 n) (+ (size left) (size right)))
      (throw (ex-info "Partition disagrees with checked widths" {:size n :at at})))))
(println "Three region lemmas checked, 136 splits compared")
