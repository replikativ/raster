(ns b0.region-check
  (:require [b0.region :as g]
            [b0.resident :as r]
            [clojure.test :refer [deftest is run-tests]]))

(defn fill [span] [{:write span :old []}])
(defn modify [span] [{:write span :old [span]}])

(defn initialized [n]
  (let [[s cap] (g/arena n n)
        [s op] (g/reserve s cap [] (fill [0 n]))
        [s] (g/signal s op :submit)]
    (g/signal s op :complete)))

(defn conserved? [s]
  (let [n (get-in s [:memory :allocations :arena :size])
        live (concat (vals (:rights s)) (vals (:busy s)))]
    (and (= (set (keys (:busy s))) (set (keys (:ops (:memory s)))))
         (= (vec (range n)) (sort (mapcat #(apply range %) live))))))

(deftest arena-authority
  (is (nil? (g/arena 9 8)))
  (let [[s root] (g/arena 8 8)
        [p a b] (g/split s root 3)
        [p c] (g/move p a)
        [foreign other] (g/arena 8 8)]
    (is (conserved? p))
    (doseq [bad [nil root a other]]
      (is (nil? (g/move p bad)))
      (is (nil? (g/close p bad))))
    (is (nil? (g/close foreign root)))
    (is (nil? (g/join p c c)))
    (is (nil? (g/join p b c)))
    (is (nil? (g/fork p c)))
    (is (nil? (g/reserve p c [b] (fill [0 3]))))
    (is (nil? (g/borrow p c [0 1])))
    (is (nil? (g/reserve p c [] (modify [0 3]))))
    (is (nil? (g/reserve p c [] (fill [0 4]))))
    (let [[joined all] (g/join p c b)]
      (is (conserved? joined))
      (is (nil? (g/move joined c)))
      (is (empty? (:rights (g/close joined all))))))
  (let [[s cap] (g/arena 0 0)
        [p op] (g/reserve s cap [] [])
        [q new] (g/signal p op :reject)]
    (is (nil? (g/close p cap)))
    (is (some? (g/close q new)))))

(deftest forked-input-and-async-destination
  (let [[s cap] (initialized 8)
        [s left right] (g/split s cap 4)
        [s reader] (g/borrow s left [0 4])
        [s sibling] (g/fork s reader)
        [p op] (g/reserve s right [reader] (modify [4 8]))
        [q] (g/signal p op :submit)
        [u] (g/signal q op :uncertain)
        released (-> u (g/release reader) (g/release sibling))
        [done dest out] (g/signal released op :publish)]
    (is (nil? (g/borrow s left [0 5])))
    (is (nil? (g/reserve s left [reader] (fill [0 4]))))
    (is (nil? (g/reserve (g/release s reader) left [] (modify [0 4]))))
    (doseq [state [p q u released]]
      (is (conserved? state))
      (is (nil? (g/move state right)))
      (is (nil? (g/reserve state left [] (fill [0 4])))))
    (is (nil? (g/signal released op :reject)))
    (is (nil? (g/signal done op :complete)))
    (is (conserved? done))
    (is (some? (g/reserve done left [] (modify [0 4]))))
    (is (nil? (g/reserve done dest [] (modify [4 8]))))
    (is (r/held (:memory done) out))
    (let [[joined all] (g/join done left dest)]
      (is (nil? (g/close joined all)))
      (is (some? (g/close (g/release joined out) all))))))

(deftest rejection-versus-partial-write
  (let [[s cap] (initialized 6)
        [s a b] (g/split s cap 3)
        [s op] (g/reserve s a [] (modify [0 3]))
        [rejected restored] (g/signal s op :reject)
        [p] (g/signal s op :uncertain)
        [failed fresh] (g/signal p op :failed)]
    (is (every? conserved? [s rejected p failed]))
    (is (nil? (g/move rejected a)))
    (is (some? (g/borrow rejected restored [0 3])))
    (is (nil? (g/borrow failed fresh [0 3])))
    (is (nil? (g/reserve failed fresh [] (modify [0 3]))))
    (is (some? (g/reserve failed fresh [] (fill [0 3]))))
    (is (some? (g/borrow failed b [3 6])))))

(defn- assignments [n choices]
  (if (zero? n) [[]]
      (for [xs (assignments (dec n) choices) x choices] (conj xs x))))

(defn- orders [lanes]
  (if (empty? lanes) [[]]
      (for [i lanes more (orders (disj lanes i))] (cons i more))))

(deftest parallel-erasure
  ;; An independent executable countermodel. Lane i stores 1 + a selected
  ;; input byte, or 1 for a constant lane. Compare every serial lane order
  ;; against immutable reads. Distinct initial values expose stale reads.
  (doseq [n (range 1 5)
          :let [indices (range n) initial (mapv #(* 8 %) indices)
                schedules (orders (set indices))]
          reads (assignments n (cons nil indices))]
    (let [lanes (mapv (fn [i j] {:write [i (inc i)] :old (if j [[j (inc j)]] [])})
                      indices reads)
          value (fn [xs i] (if-let [j (reads i)] (inc (xs j)) 1))
          expected (mapv #(value initial %) indices)
          run (fn [order] (reduce #(assoc %1 %2 (value %1 %2)) initial order))]
      (is (= (g/independent? [0 n] lanes)
             (every? #(= expected (run %)) schedules)) (pr-str reads))))
  (is (g/independent? [2 6] [(first (modify [4 6])) (first (modify [2 4]))]))
  (doseq [lanes [[{:write [0 2] :old [[1 3]]} {:write [2 4] :old []}]
                 [{:write [0 3] :old []} {:write [2 4] :old []}]
                 [{:write [0 1] :old []} {:write [2 4] :old []}]
                 [{:write [0 4]}] [{:write [0 4] :old [] :unknown true}]
                 [{:write [0 4] :old [[-1 1]]}] [] nil]]
    (is (not (g/independent? [0 4] lanes)))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'b0.region-check)]
    (when (pos? (+ fail error)) (System/exit 1))))
