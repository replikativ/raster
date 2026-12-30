(ns b0.scope-check
  (:require [b0.scope :as s] [b0.region-check :as r]
            [clojure.test :refer [is deftest run-tests]]))

(defn prepared [n]
  (let [[a root] (s/start n)
        [a op] (s/reserve a :root root [] (r/fill [0 n]))
        [a] (s/signal a :root op :submit)]
    (s/signal a :root op :publish)))

(deftest escaping-and-stale
  (doseq [n (range 1 10)]
    (let [[a cap x] (prepared n)
          [b c dest [h]] (s/enter a :root cap [x])
          [d e scratch [k]] (s/enter b c dest [h])
          [f dest2 [l]] (s/leave d e scratch [k])
          [g root [m o]] (s/leave f c dest2 [l l])]
      (is (nil? (s/leave d c dest [])))
      (is (nil? (s/enter b :root cap [])))
      (is (nil? (s/leave b c dest [x])))
      (is (nil? (s/leave b c dest [h (apply list h)])))
      (is (nil? (s/leave b c dest [(update h 2 bigint)])))
      (is (nil? (s/reserve b c dest 1 (r/fill [0 n]))))
      (is (nil? (s/release g :root h)))
      (is (nil? (s/release g :root k)))
      (is (nil? (s/release g :root l)))
      (is (not= m o))
      (let [s (-> g (s/release :root x) (s/release :root m))]
        (is (nil? (s/reserve s :root root [] (r/fill [0 n]))))
        (is (some? (s/close (s/release s :root o) root)))))))

(deftest pending-child
  (doseq [n (range 3 9) i (range 1 (dec n)) j (range (inc i) n)
          event [:complete :failed :publish]]
    (let [[a cap x] (prepared n)
          [a l rest] (s/split a :root cap i)
          [a m r] (s/split a :root rest j)
          ;; A retained view, then two siblings computing from that view.
          a (s/release a :root x)
          [a op] (s/reserve a :root l [] (r/fill [0 i]))
          [a] (s/signal a :root op :submit)
          [a l x] (s/signal a :root op :publish)
          [b c m [h]] (s/enter a :root m [x])
          [b d r [k]] (s/enter b :root r [x])
          [b p] (s/reserve b c m [h] (r/fill [i j]))
          [b q] (s/reserve b d r [k] (r/fill [j n]))
          [b] (s/signal b c p :submit)
          [b] (s/signal b d q :uncertain)
          b (-> b (s/release :root x) (s/release c h) (s/release d k))
          [f m] (s/signal b c p event)
          [f m] (s/leave f c m [])
          [g r] (s/signal f d q event)
          [g r] (s/leave g d r [])
          [g lm] (s/join g :root l m)
          [g all] (s/join g :root lm r)]
      (is (nil? (s/leave b c p [])))
      (is (nil? (s/signal b c q :complete)))
      (is (nil? (s/reserve f :root l [] (r/fill [0 i]))))
      (is (every? #(r/conserved? (:arena %)) [a b f g]))
      (is (some? (s/close g all))))))

(deftest valid-right-alone-is-insufficient
  (let [[a root] (s/start 2)
        [b c dest] (s/enter a :root root [])
        [b l r] (s/split b c dest 1)
        [child] (s/enter b c r [])
        [reserved op] (s/reserve b c r [] (r/fill [1 2]))
        [unknown] (s/signal reserved c op :uncertain)
        [rejected fresh] (s/signal reserved c op :reject)
        [joined all] (s/join rejected c l fresh)
        [done root] (s/leave joined c all [])]
    (doseq [state [b child reserved unknown]]
      (is (nil? (s/leave state c l []))))
    (is (nil? (s/join rejected c l r)))
    (is (nil? (s/signal rejected c op :reject)))
    (is (some? (s/close done root)))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'b0.scope-check)]
    (when (pos? (+ fail error)) (System/exit 1))))
