(ns d2.owner-test
  (:require [clojure.test :refer [deftest is run-tests]]
            [b0.resident :as ref]
            [b0.region :as region]
            [d2.owner :as o])
  (:import [java.util Random]
           [java.util.concurrent CountDownLatch]))

(defn- compare-state [model owner]
  (let [{:keys [memory leases ops]} @owner]
    (doseq [[id {:keys [bytes holds generation next open?]}] (:allocations model)]
      (let [{:keys [runs uses] :as a} (memory id)
            expected (mapv #(when % (subvec % 1)) bytes)
            actual (mapv #(val (first (rsubseq runs <= %))) (range (count bytes)))
            facts #(frequencies (map (fn [h] [(:mode h) (:span h)]) (vals %)))]
        (is (= expected actual))
        (is (every? (fn [[x y]] (not= x y)) (partition 2 1 (vals runs))))
        (is (= [generation next open?] [(:generation a) (:serial a) (:open? a)]))
        (is (= (facts holds) (facts uses)))))
    (is (= (count leases) (count (filter #(= :lease (:mode %))
                                        (mapcat (comp vals :holds) (vals (:allocations model)))))))
    (is (= (count ops) (count (:ops model))))))

(defn- trace [seed steps]
  (let [rng (Random. seed)
        pick #(nth % (.nextInt rng (count %)))
        sizes {:x 12 :y 12} owner (o/owner sizes)
        span #(let [a (.nextInt rng 13) b (.nextInt rng 13)] [(min a b) (max a b)])]
    (loop [i 0 model (ref/executor sizes) handles {} ops {}]
      (compare-state model owner)
      (when (< i steps)
        (let [id (pick [:x :y]) s (span)
              h (when (seq handles) (pick (vec (keys handles))))
              op (when (seq ops) (pick (vec (keys ops))))
              event (pick [:complete :publish :publish :failed :reject :submit :uncertain])
              action (pick (cond-> [:write :write :retain :close :reopen]
                             h (into [:fork :release :release :read :release])
                             op (into (repeat 10 :signal))))
              reads (if (= action :read) [h] [])
              writes (if (and (seq reads) (zero? (.nextInt rng 2))) [] [[id s]])
              [expected actual]
              (case action
                :close [(ref/close model id) (o/close! owner id)]
                :reopen [(ref/reopen model id) (o/reopen! owner id)]
                :retain [(ref/retain model id s) (o/retain! owner id s)]
                :fork [(ref/fork model h) (o/fork! owner (handles h))]
                :release [(ref/release model h) (o/release! owner (handles h))]
                (:write :read) [(ref/reserve model reads writes)
                                (o/reserve! owner (mapv handles reads) writes)]
                :signal [(if (= :publish event) (ref/publish model op) (ref/signal model op event))
                         (o/signal! owner (ops op) event)])]
          (when-not (= (some? expected) (some? actual))
            (throw (ex-info "Admission diverged" {:seed seed :i i :action action :event event})))
          (let [new (if (vector? expected) (first expected) expected)]
            (recur (inc i) (or new model)
                   (cond (nil? new) handles
                         (#{:retain :fork} action) (assoc handles (second expected) actual)
                         (= :release action) (dissoc handles h)
                         (and (= :signal action) (= :publish event))
                         (into handles (map vector (second expected) actual))
                         :else handles)
                   (cond (nil? new) ops
                         (#{:read :write} action) (assoc ops (second expected) actual)
                         (and (= action :signal) (not (get-in new [:ops op]))) (dissoc ops op)
                         :else ops))))))))

(deftest byte-refinement
  (doseq [seed (range 12)] (trace seed 500)))

(defn- fill! [o id span]
  (let [t (o/reserve! o [] [[id span]])]
    (o/signal! o t :submit)
    (o/signal! o t :complete)))

(deftest exclusive-region-projection
  ;; Project only admitted kernels. D2 sees one exclusive destination
  ;; reservation and the external input leases, never a self-conflicting
  ;; read and write. The old-value proof stays a compiler obligation.
  (doseq [cut (range 1 8)
          events [[:reject] [:submit :complete] [:submit :publish]
                  [:uncertain :failed] [:submit :uncertain :publish]]]
    (let [owner (o/owner {:arena 8})
          _ (fill! owner :arena [0 8])
          [s root] (region/arena 8 8)
          [s init] (region/reserve s root [] [{:write [0 8] :old []}])
          [s] (region/signal s init :submit)
          [s root] (region/signal s init :complete)
          [s left right] (region/split s root cut)
          [s lease] (region/borrow s left [0 cut])
          input (o/retain! owner :arena [0 cut])
          out [cut 8]
          [s op] (region/reserve s right [lease] [{:write out :old [out]}])
          task (o/reserve! owner [input] [[:arena out]])
          s (region/release s lease)]
      (is (o/release! owner input))
      (compare-state (:memory s) owner)
      (loop [state s [event & more] events]
        (let [[next cap published] (region/signal state op event)
              result (o/signal! owner task event)]
          (is (some? result))
          (compare-state (:memory next) owner)
          (if more
            (do (is (nil? cap))
                (is (nil? (o/reserve! owner [] [[:arena [0 1]]])))
                (recur next more))
            (let [ready (if published (region/release next published) next)
                  [joined all] (region/join ready left cap)]
              (when published (is (o/release! owner (first result))))
              (is (o/close! owner :arena))
              (compare-state (:memory (region/close joined all)) owner))))))))

(deftest sparse-large-address-space
  (let [n Long/MAX_VALUE o (o/owner {:x n})]
    (fill! o :x [0 n])
    (fill! o :x [9 10])
    (is (= 3 (count (get-in @o [:memory :x :runs]))))
    (fill! o :x [0 n])
    (is (= 1 (count (get-in @o [:memory :x :runs]))))
    (is (nil? (o/reserve! o [] [[:x [0 (inc' n)]]])))
    (is (o/retain! o :x [(dec n) n]))))

(defn- race [f g]
  (let [start (CountDownLatch. 2)
        run (fn [task] (future (.countDown start) (.await start) (task)))
        a (run f) b (run g)]
    [@a @b]))

(deftest competing-transitions
  (dotimes [_ 100]
    (let [o (o/owner {:x 16 :y 16})
          req [[:x [0 8]] [:y [0 8]]]
          winners (race #(o/reserve! o [] req) #(o/reserve! o [] (vec (reverse req))))
          op (first (filter some? winners))]
      (is (= 1 (count (filter some? winners))))
      (is (o/signal! o op :submit))
      (let [[p q] (race #(o/signal! o op :publish) #(o/signal! o op :publish))
            leases (or p q)]
        (is (not= (nil? p) (nil? q)))
        (is (= 2 (count leases)))
        (is (nil? (o/reserve! o [] req)))
        (let [[read released] (race #(o/reserve! o leases []) #(o/release! o (first leases)))]
          (is released)
          (is (o/release! o (second leases)))
          (is (nil? (o/reserve! o leases [])))
          (when read
            (is (nil? (o/reserve! o [] req)))
            (is (o/signal! o read :reject)))
          (is (o/close! o :x))
          (is (o/close! o :y)))))))

(deftest fake-driver
  (doseq [failure [:prepare :submit :await :drained :success]]
    (let [o (o/owner {:x 8 :y 8})
          _ (doseq [id [:x :y]] (fill! o id [0 8]))
          x (o/retain! o :x [0 8])
          calls (atom [])
          stage (fn [k]
                  (swap! calls conj k)
                  (when (= k failure) (throw (ex-info "Injected failure" {:where k}))))
          result (try
                   (o/invoke! o [x] [[:y [0 8]]]
                              #(stage :prepare)
                              (fn [_] (stage :submit) :event)
                              (fn [_] (stage :await)
                                (if (= :drained failure) :drained-failure :success)))
                   (catch clojure.lang.ExceptionInfo e (ex-data e)))]
      (is (= (case failure :prepare [:prepare] :submit [:prepare :submit]
                   [:prepare :submit :await]) @calls))
      (is (o/release! o x))
      (case failure
        :prepare (is (o/retain! o :y [0 8]))
        (:submit :await)
        (do (is (nil? (o/close! o :x)))
            (is (nil? (o/retain! o :y [0 8])))
            (is (nil? (o/signal! o (:op result) :reject)))
            (is (o/signal! o (:op result) :failed))
            (is (nil? (o/retain! o :y [0 8]))))
        :drained (do (is (= :failed (:reason result)))
                     (is (nil? (o/retain! o :y [0 8]))))
        :success (do (is (nil? (o/reserve! o [] [[:y [1 2]]])))
                     (is (o/release! o (first result)))))
      (is (o/close! o :x)))))

(deftest stale-handles-and-refused-driver
  (let [a (o/owner {:x 2}) b (o/owner {:x 2})
        t (o/retain! a :x [0 0])]
    (is (nil? (o/release! b t)))
    (is (o/release! a t))
    (is (o/close! a :x))
    (is (o/reopen! a :x))
    (is (nil? (o/invoke! a [t] [] #(throw (Exception.)) identity identity)))
    (is (nil? (o/reserve! a [] [[:x [0 2]] [:x [1 2]]])))
    (is (o/close! a :x))))

(deftest narrow-delayed-lease
  (let [o (o/owner {:a 64 :b 16})
        [parent] (o/invoke! o [] [[:a [8 56]]] (constantly nil) identity (constantly :success))]
    (doseq [bad [[[0 16]] [[48 64]] [[8 24] [16 32]] [[32 48] [8 16]] [[8 8]] [nil]]]
      (let [before @o]
        (is (nil? (o/narrow! o parent bad)))
        (is (identical? before @o))))
    (let [[x y] (o/narrow! o parent [[8 16] [32 48]])
          hole (o/reserve! o [] [[:a [16 32]]])
          read (o/reserve! o [x y] [[:b [0 16]]])]
      (is hole)
      (is (o/signal! o hole :reject))
      (is (nil? (o/narrow! o parent [[8 16]])))
      (is (nil? (o/reserve! o [parent] [])))
      (is (o/signal! o read :submit))
      (is (o/signal! o read :uncertain))
      (is (o/release! o x))
      (is (o/release! o y))
      (is (nil? (o/reserve! o [] [[:a [8 16]]])))
      (is (nil? (o/close! o :a)))
      (is (nil? (o/close! o :b)))
      (is (o/signal! o read :failed))
      (is (nil? (o/retain! o :b [0 16])))
      (is (o/close! o :a))
      (is (o/reopen! o :a))
      (is (nil? (o/reserve! o [x] [])))
      (is (nil? (o/retain! o :a [8 16]))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'd2.owner-test)]
    (shutdown-agents)
    (System/exit (+ fail error))))
