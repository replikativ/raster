(ns b0.scope
  "Finite lexical scopes over a single b0.region authority. Frames own
  tokens, never copies of the arena. Nil refuses the entire transition."
  (:require [b0.region :as region]))

(defn start [n]
  (when-let [[arena cap] (region/arena n n)]
    [{:arena arena :frames {:root {:parent nil}} :owners {cap :root}} cap]))

(defn- owns? [{:keys [owners]} frame token]
  (and (some? frame) (= frame (get owners token))))

(defn- transition [s frame token result]
  (when result
    (let [[arena & fresh] result]
      (into [(-> s (assoc :arena arena)
                 (update :owners #(into (dissoc % token) (for [t fresh :when t] [t frame]))))]
            fresh))))

(defn split [s frame cap at]
  (when (owns? s frame cap)
    (transition s frame cap (region/split (:arena s) cap at))))

(defn join [s frame a b]
  (when (and (owns? s frame a) (owns? s frame b))
    (transition (update s :owners dissoc b) frame a (region/join (:arena s) a b))))

(defn enter
  "Move one destination and fork the versions a child captures."
  [s frame cap leases]
  (when (and (owns? s frame cap) (vector? leases) (every? #(owns? s frame %) leases))
    (let [child (Object.)]
      (when-let [[s dest] (transition s child cap (region/move (:arena s) cap))]
        (loop [s (assoc-in s [:frames child] {:parent frame}) xs (seq leases) args []]
          (if-not xs [s child dest args]
            (when-let [[s copy] (transition s child nil (region/fork (:arena s) (first xs)))]
              (recur s (next xs) (conj args copy)))))))))

(defn release [s frame handle]
  (when (owns? s frame handle)
    (when-let [arena (region/release (:arena s) handle)]
      (-> s (assoc :arena arena) (update :owners dissoc handle)))))

(defn reserve [s frame cap inputs lanes]
  (when (and (owns? s frame cap) (vector? inputs) (every? #(owns? s frame %) inputs))
    (transition s frame cap (region/reserve (:arena s) cap inputs lanes))))

(defn signal [s frame op event]
  (when (owns? s frame op)
    (when-let [[arena :as result] (region/signal (:arena s) op event)]
      (if (contains? (:busy arena) op)
        [(assoc s :arena arena) nil nil]
        (transition s frame op result)))))

(defn leave
  "Return exactly one reassembled right and selected read leases. Scope
  exit releases other borrows. A live child or operation prevents exit."
  [s frame cap exports]
  (when-let [parent (get-in s [:frames frame :parent])]
    (let [tokens (set (for [[t f] (:owners s) :when (= f frame)] t))
          borrows (disj tokens cap)
          {:keys [busy rights]} (:arena s)]
      (when (and (tokens cap) (vector? exports) (every? borrows exports)
                 (not-any? #(= frame (:parent %)) (vals (:frames s)))
                 (not-any? #(or (busy %) (rights %)) borrows))
        (when-let [[s dest] (transition s parent cap (region/move (:arena s) cap))]
          (loop [s s remaining (seq exports) out []]
            (if remaining
              (when-let [[s copy] (transition s parent nil (region/fork (:arena s) (first remaining)))]
                (recur s (next remaining) (conj out copy)))
              (when-let [s (reduce #(or (release %1 frame %2) (reduced nil)) s borrows)]
                [(update s :frames dissoc frame) dest out]))))))))

(defn close [s cap]
  (when (and (= {:root {:parent nil}} (:frames s)) (= {cap :root} (:owners s)))
    (region/close (:arena s) cap)))
