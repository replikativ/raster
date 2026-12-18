(ns b0.resident-check
  (:require [b0.resident :as r]
            [clojure.test :refer [deftest is run-tests]]))

(defn write! [s id span]
  (let [[reserved t] (r/reserve s [] [[id span]])]
    (-> reserved (r/signal t :submit) (r/signal t :complete))))

(defn initial [] (write! (r/executor {:x 8 :y 8}) :x [0 8]))

(deftest two-pullbacks
  (let [[s a] (r/retain (initial) :x [0 6])
        [s b] (r/fork s a)
        [s u] (r/reserve s [a] [[:y [0 4]]])
        [s v] (r/reserve s [b] [[:y [4 8]]])
        pending (-> s (r/release a) (r/signal u :submit) (r/signal v :submit)
                    (r/release b) (r/signal u :uncertain))
        [done [out]] (r/publish pending v)]
    (is (nil? (r/reserve pending [a] [])))
    (is (nil? (r/release pending b)))
    (is (nil? (r/signal pending u :reject)))
    (is (nil? (r/reserve done [] [[:x [5 8]]])))
    (is (some? (r/reserve done [] [[:x [6 8]]])))
    (is (nil? (r/retain done :y [0 8])))
    (is (nil? (r/reserve done [] [[:y [4 5]]])))
    (is (nil? (r/signal done v :complete)))
    (let [drained (r/signal done u :failed)]
      (is (some? (r/close drained :x)))
      (is (nil? (r/close drained :y)))
      (is (nil? (r/retain drained :y [0 8])))
      (is (r/held drained out))
      (is (some? (r/close (r/release drained out) :y))))))

(deftest rejected-versus-drained
  (let [s (initial)
        [p t] (r/reserve s [] [[:x [1 3]] [:y [1 4]]])
        rejected (r/signal p t :reject)
        unknown (r/signal p t :uncertain)
        failed (r/signal unknown t :failed)]
    (is (nil? (r/publish p t)))
    (is (nil? (r/reserve s [] [[:x [1 3]] [:x [2 5]]])))
    (is (nil? (r/reserve s [] [[:x [0 1]] [:y [0 9]]])))
    (is (some? (r/retain rejected :x [0 8])))
    (is (nil? (r/retain unknown :x [0 8])))
    (is (nil? (r/retain failed :x [0 8])))
    (is (some? (r/retain failed :x [3 8])))
    (let [fixed (write! failed :x [1 3])
          stamps #(get-in % [:allocations :x :bytes])]
      (is (some? (r/retain fixed :x [0 8])))
      (is (= [false true true false false false false false]
             (mapv not= (stamps s) (stamps fixed)))))))

(deftest generations
  (let [[s t] (r/retain (initial) :x [0 8])
        [other u] (r/retain (initial) :x [0 8])
        fresh (-> s (r/release t) (r/close :x) (r/reopen :x))
        [new v] (r/retain (write! fresh :x [0 8]) :x [0 8])]
    (is (nil? (r/release other t)))
    (is (nil? (r/fork s u)))
    (is (nil? (r/retain fresh :x [0 8])))
    (is (nil? (r/reserve new [t] [])))
    (is (nil? (r/release new t)))
    (is (not= (:stamps (r/held s t)) (:stamps (r/held new v))))
    (let [[p op] (r/reserve new [v] [])
          [q foreign] (r/reserve other [u] [])]
      (is (nil? (r/signal p foreign :submit)))
      (is (nil? (r/signal q op :submit))))))

(deftest completion-and-retirement
  ;; A bound executable retains the allocation, with no right to read its
  ;; contents between submissions. Represent that pin by an empty lease.
  (let [[s pin] (r/retain (initial) :x [0 0])
        [s x] (r/retain s :x [2 6])
        [s t] (r/reserve s [x] [])
        pending (-> s (r/signal t :submit) (r/release x))
        drained (r/signal pending t :complete)]
    (is (nil? (r/reserve pending [] [[:x [0 8]]])))
    (is (some? (r/reserve drained [] [[:x [0 8]]])))
    (is (nil? (r/close drained :x)))
    (is (some? (r/close (r/release drained pin) :x)))))

(deftest empty-view
  (let [[s t] (r/retain (initial) :x [2 2])]
    (is (nil? (r/close s :x)))
    (is (some? (r/reserve s [] [[:x [0 8]]])))
    (is (some? (r/close (r/release s t) :x)))))

(defn explore
  "All shuffles of two independent lease releases and two ordered chains.
  The callback receives independent counts derived from the remaining actions."
  [visit]
  (let [[s a] (r/retain (initial) :x [0 4])
        [s b] (r/fork s a)
        [s u] (r/reserve s [a] [])
        [s v] (r/reserve s [b] [])]
    (letfn [(walk [state chains]
              (let [ready (filter #(seq (chains %)) (range 4))]
                (visit state (count (filter #{0 1} ready)) (count (filter #{2 3} ready)))
                (if (empty? ready) 1
                    (reduce + (for [i ready
                                    :let [[f & more] (chains i)]]
                                (walk (f state) (assoc chains i more)))))))]
      (walk s [[#(r/release % a)] [#(r/release % b)]
               [#(r/signal % u :submit) #(r/signal % u :uncertain) #(r/signal % u :complete)]
               [#(r/signal % v :submit) #(r/signal % v :failed)]]))))

(deftest every-order
  (is (= 420 (explore
              (fn [s leases reads]
                (let [free? (zero? (+ leases reads))]
                  (is (= free? (some? (r/reserve s [] [[:x [3 5]]]))))
                  (is (= free? (some? (r/close s :x))))
                  (is (some? (r/reserve s [] [[:x [4 8]]])))))))))

(defn- bytes-of [s id] (get-in s [:allocations id :bytes]))

(deftest sealed-import
  ;; A mapped, write-once snapshot. Its content identity survives unmapping.
  (let [s (r/attach (r/executor {:dev 8}) :file 8 {:kind :sealed :content :c1})
        [s lease] (r/retain s :file [2 6])
        [s op] (r/reserve s [lease] [[:dev [0 4] 0]])
        [s [out]] (r/publish (r/signal s op :submit) op)]
    (is (= (r/content-stamps :c1 8) (bytes-of s :file)))
    (is (nil? (r/reserve s [] [[:file [0 1]]])))
    (is (nil? (r/reserve s [lease] [[:file [6 8] 0]])))
    (is (= [[:content :c1 2] [:content :c1 3] [:content :c1 4] [:content :c1 5]]
           (subvec (bytes-of s :dev) 0 4)))
    (is (nil? (r/attach s :file 8 {:kind :sealed :content :c1})))
    (is (nil? (r/close s :file)))
    (let [s (-> s (r/release lease) (r/close :file))]
      (is (nil? (r/reopen s :file)))
      (is (nil? (r/attach s :file 8 {:kind :sealed :content :c2})))
      (is (nil? (r/attach s :file 8 {:kind :owned})))
      (is (nil? (r/attach s :file 9 {:kind :sealed :content :c1})))
      (let [again (r/attach s :file 8 {:kind :sealed :content :c1})
            [again fresh] (r/retain again :file [2 6])]
        (is (nil? (r/release again lease)))
        (is (= (:stamps (r/held again fresh)) (:stamps (r/held again out))))
        (is (not= (get-in s [:allocations :file :generation])
                  (get-in again [:allocations :file :generation])))))
    (is (nil? (r/attach s :new 4 {:kind :sealed})))
    (is (nil? (r/attach s :new 4 {:kind :mapped})))))

(deftest copies-propagate-kernels-restamp
  (let [s (initial)
        [s x] (r/retain s :x [0 4])
        [s c] (r/reserve s [x] [[:y [4 8] 0]])
        [s k] (r/reserve s [x] [[:y [0 4]]])
        done (-> s (r/signal c :submit) (r/signal c :complete)
                 (r/signal k :submit) (r/signal k :complete))]
    (is (= (subvec (bytes-of done :x) 0 4) (subvec (bytes-of done :y) 4 8)))
    (is (not= (subvec (bytes-of done :x) 0 4) (subvec (bytes-of done :y) 0 4)))
    (is (nil? (r/reserve s [x] [[:y [0 3] 0]])))
    (is (nil? (r/reserve s [x] [[:y [0 4] 1]])))
    (let [failed (-> s (r/signal c :submit) (r/signal c :uncertain) (r/signal c :failed))]
      (is (every? nil? (subvec (bytes-of failed :y) 4 8))))))

(deftest two-phase-transfer
  ;; Provider-internal staging: the source may be reused before the
  ;; destination becomes visible.
  (let [s (r/attach (initial) :host 8 {:kind :persistent})
        s (write! s :host [0 8])
        [s h] (r/retain s :host [0 8])
        [s op] (r/reserve s [h] [[:x [0 8] 0]])
        source (bytes-of s :host)]
    (is (nil? (r/signal s op :reads-done)))
    (let [sent (r/signal s op :submit)
          staged (r/signal sent op :reads-done)]
      (is (nil? (r/reserve (r/release sent h) [] [[:host [0 8]]])))
      (is (some? staged))
      (is (nil? (r/signal staged op :reads-done)))
      (let [free (r/release staged h)]
        (is (some? (r/reserve free [] [[:host [0 8]]])))
        (is (some? (r/close free :host)))
        (is (nil? (r/retain free :x [0 8])))
        (is (nil? (r/close free :x)))
        (let [[done [out]] (r/publish (write! free :host [0 8]) op)]
          (is (= source (:stamps (r/held done out))))
          (is (not= source (bytes-of done :host)))))
      (let [lost (-> staged (r/signal op :uncertain) (r/signal op :failed))]
        (is (every? nil? (bytes-of lost :x)))
        (is (empty? (:ops lost)))))))

(deftest durability
  (let [s (r/attach (r/executor {}) :ckpt 8 {:kind :persistent})
        s (write! s :ckpt [0 8])
        [s l] (r/retain s :ckpt [0 8])
        [s p] (r/persist s l)
        written (bytes-of s :ckpt)]
    (is (every? nil? (get-in s [:allocations :ckpt :durable])))
    (is (nil? (r/signal (r/signal s p :submit) p :reads-done)))
    (is (nil? (r/reserve s [] [[:ckpt [0 1]]])))
    (let [s (-> s (r/signal p :submit) (r/signal p :complete) (r/release l))
          later (write! s :ckpt [4 8])]
      (is (= written (get-in s [:allocations :ckpt :durable])))
      (is (nil? (r/seal later :ckpt :h1)))
      (let [crashed (r/recover later)]
        ;; Bytes 4 to 8 were written after the persist. Writeback may have
        ;; stored them, so they are unknown, not restored.
        (is (= (into (subvec written 0 4) (repeat 4 nil)) (bytes-of crashed :ckpt)))
        (is (= (bytes-of crashed :ckpt) (get-in crashed [:allocations :ckpt :durable])))
        (is (nil? (r/retain crashed :ckpt [0 8])))
        (is (nil? (r/attach crashed :ckpt 8 {:kind :owned})))
        (let [back (r/attach crashed :ckpt 8 {:kind :persistent})]
          (is (some? (r/retain back :ckpt [0 4])))
          (is (nil? (r/retain back :ckpt [0 8])))
          (is (nil? (r/seal back :ckpt :h1)))))
      (let [[held t] (r/retain s :ckpt [0 1])]
        (is (nil? (r/seal held :ckpt :h1)))
        (is (some? (r/seal (r/release held t) :ckpt :h1))))
      (let [sealed (r/seal s :ckpt :h1)
            closed (r/close (r/recover sealed) :ckpt)]
        (is (= (r/content-stamps :h1 8) (bytes-of sealed :ckpt)))
        (is (nil? (r/reserve sealed [] [[:ckpt [0 8]]])))
        (is (nil? (r/persist (second (r/retain sealed :ckpt [0 8])) [])))
        (is (nil? closed))
        (is (= (r/content-stamps :h1 8)
               (bytes-of (r/attach (r/recover sealed) :ckpt 8 {:kind :sealed :content :h1}) :ckpt)))))
    (let [unmapped (-> s (r/signal p :reject) (r/release l) (r/close :ckpt)
                       (r/attach :ckpt 8 {:kind :persistent}))]
      (is (= written (bytes-of unmapped :ckpt)))
      (is (every? nil? (get-in unmapped [:allocations :ckpt :durable]))))
    (is (nil? (r/persist (second (r/retain (initial) :x [0 8])) [])))))

(defn explore-transfer
  "Every order of releasing the source lease and the transfer's events.
  The callback receives the state and the events taken so far."
  [visit]
  (let [s (r/attach (initial) :host 4 {:kind :persistent})
        s (write! s :host [0 4])
        [s h] (r/retain s :host [0 4])
        [s op] (r/reserve s [h] [[:y [0 4] 0]])
        step (fn [k f] [k f])]
    (letfn [(walk [state done chains]
              (let [ready (filter #(seq (chains %)) (range (count chains)))]
                (visit state (set done))
                (if (empty? ready) 1
                    (reduce + (for [i ready :let [[[k f] & more] (chains i)]]
                                (walk (f state) (conj done k) (assoc chains i more)))))))]
      (reduce + (for [ending [[:reads-done :complete] [:reads-done :uncertain :failed]
                              [:uncertain :reads-done :complete] [:complete]]]
                  (walk s [] [[(step :release #(r/release % h))]
                              (into [(step :submit #(r/signal % op :submit))]
                                    (map (fn [e] (step e #(r/signal % op e))) ending))]))))))

(deftest every-transfer-order
  ;; 4 + 5 + 5 + 3 interleavings of one release with each event chain.
  (is (= 17 (explore-transfer
             (fn [s done]
               (is (some? s))
               (let [read-over? (some done [:reads-done :complete :failed])
                     terminal? (some done [:complete :failed])]
                 ;; The source is reusable once its lease is gone and its read
                 ;; is over, independently of the destination.
                 (is (= (boolean (and (done :release) read-over?))
                        (some? (r/reserve s [] [[:host [0 4]]]))))
                 ;; The destination is free only after terminal evidence.
                 (is (= (boolean terminal?) (some? (r/reserve s [] [[:y [0 4]]]))))
                 (is (= (boolean (done :complete)) (some? (r/retain s :y [0 4]))))))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'b0.resident-check)]
    (when (pos? (+ fail error)) (System/exit 1))))
