(ns raster.runtime.owner-test
  "The interval owner against the byte oracle of verified/b0."
  (:require [clojure.test :refer [deftest is run-tests]]
            [b0.resident :as ref]
            [b0.region :as region]
            [raster.runtime.owner :as o])
  (:import [java.util Random]
           [java.util.concurrent CountDownLatch]))

(defn- per-byte
  "Oracle tickets carry the owner; D2 stamps carry the allocation ID."
  [stamp]
  (cond (nil? stamp) nil
        (= :content (first stamp)) stamp
        :else (let [[_ ticket i] stamp]
                [:write (into [(second (first ticket))] (rest ticket)) i])))

(defn- canonical? [runs]
  ;; No run may continue its predecessor's version.
  (every? (fn [[[s v] [t w]]]
            (not= w (if (map? v) (update v :offset + (- t s)) v)))
          (partition 2 1 runs)))

(defn- compare-state [model owner]
  (let [{:keys [memory leases ops]} @owner]
    (is (= (set (keys (:allocations model))) (set (keys memory))))
    (doseq [[id {:keys [bytes holds generation next open? durable origin sealed]}] (:allocations model)]
      (let [{:keys [runs uses] :as a} (memory id)
            actual (mapv #(o/stamp-at runs %) (range (count bytes)))
            facts #(frequencies (map (fn [h] [(:mode h) (:span h)]) (vals %)))]
        (is (= (mapv per-byte bytes) actual))
        (is (canonical? runs))
        (is (= (some->> durable (mapv per-byte))
               (when (:durable a) (mapv #(o/stamp-at (:durable a) %) (range (count bytes))))))
        (is (= [origin sealed] [(:origin a) (:sealed a)]))
        (is (= [generation next open?] [(:generation a) (:serial a) (:open? a)]))
        (is (= (facts holds) (facts uses)))
        ;; The admission indices are exactly derived from the uses.
        (is (= (:writes a) (into (sorted-map) (for [{:keys [mode] [lo hi] :span} (vals uses)
                                                   :when (and (= mode :write) (< lo hi))] [lo hi]))))
        (is (= (:shared a) (reduce #(@#'o/cover %1 %2 1) (sorted-map 0 0)
                                   (for [{:keys [mode span]} (vals uses) :when (not= mode :write)] span))))))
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
              event (pick [:complete :publish :publish :failed :reject :submit :uncertain :reads-done])
              action (pick (cond-> [:write :write :retain :close :reopen]
                             h (into [:fork :release :release :read :read :release])
                             op (into (repeat 10 :signal))))
              held-span #(get-in model [:allocations (ref/allocation-id %) :holds % :span] [0 0])
              ;; One or two reads. Half name a random span, inside or outside the lease.
              reads (if (= action :read)
                      (vec (for [t (repeatedly (inc (.nextInt rng 2)) #(pick (vec (keys handles))))]
                             (if (zero? (.nextInt rng 2))
                               [t nil]
                               (let [[lo hi] (held-span t)
                                     a (+ lo (.nextInt rng (inc (- hi lo)))) b (+ lo (.nextInt rng (inc (- hi lo))))]
                                 [t (if (zero? (.nextInt rng 4)) [(max 0 (dec lo)) b] [(min a b) (max a b)])]))))
                      [])
              read-width (fn [[t sub]] (let [[lo hi] (or sub (held-span t))] (- hi lo)))
              ;; Zero to two writes when reading, one or two otherwise. A
              ;; write may copy any read, sometimes a missing one or with
              ;; the wrong width.
              writes (vec (for [_ (range (if (seq reads) (.nextInt rng 3) (inc (.nextInt rng 2))))]
                            (let [wid (pick [:x :y]) ws (span)]
                              (if (and (seq reads) (zero? (.nextInt rng 2)))
                                (let [k (.nextInt rng (inc (count reads)))
                                      w (+ (if (< k (count reads)) (read-width (reads k)) 1)
                                           (if (zero? (.nextInt rng 5)) 1 0))
                                      lo (.nextInt rng (- 13 (min 12 w)))]
                                  [wid [lo (+ lo w)] k])
                                (if (and h (zero? (.nextInt rng 3)))
                                  {:update (if (zero? (.nextInt rng 3)) (pick (vec (keys handles))) h)}
                                  [wid ws])))))
              as-write (fn [w f] (if (map? w) (update w :update f) w))
              as-read (fn [[t sub] f] (if sub {:lease (f t) :span sub} (f t)))
              [expected actual]
              (case action
                :close [(ref/close model id) (o/close! owner id)]
                :reopen [(ref/reopen model id) (o/reopen! owner id)]
                :retain [(ref/retain model id s) (o/retain! owner id s)]
                :fork [(ref/fork model h) (o/fork! owner (handles h))]
                :release [(ref/release model h) (o/release! owner (handles h))]
                (:write :read) [(ref/reserve model (mapv #(as-read % identity) reads) writes)
                                (o/reserve! owner (mapv #(as-read % handles) reads) (mapv #(as-write % handles) writes))]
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

(deftest update-in-place
  (let [o (o/owner {:x 8})
        run (fn [op event] (and (o/signal! o op :submit) (o/signal! o op event)))
        [x] (run (o/reserve! o [] [[:x [0 8]]]) :publish)
        other (o/fork! o x)]
    (is (nil? (o/reserve! o [] [{:update x}])) "another lease of the bytes")
    (is (nil? (o/reserve! o [x] [{:update other}])) "a read of the bytes in the same operation")
    (is (o/release! o other))
    (is (nil? (o/reserve! o [] [{:update x} {:update x}])))
    (let [before @o op (o/reserve! o [] [{:update x}])]
      (is op)
      (is (nil? (o/release! o x)) "the operation has used it up")
      (is (nil? (o/reserve! o [] [[:x [0 1]]])))
      (is (o/signal! o op :reject))
      (is (= (:leases before) (:leases @o)) "a rejected operation gives it back"))
    (let [version (o/versions o :x [0 8])
          [y] (run (o/reserve! o [] [{:update x}]) :publish)]
      (is y)
      (is (not= version (o/versions o :x [0 8])))
      (is (nil? (o/reserve! o [x] [])))
      (is (run (o/reserve! o [] [{:update y}]) :failed))
      (is (nil? (o/retain! o :x [0 8])) "a failed update leaves nothing")
      (is (o/close! o :x)))))

;; The handles of the oracle are plain data, so a caller could change one.
(deftest the-oracle-keeps-its-own-handle
  (let [[s op] (ref/reserve (ref/executor {:x 2 :y 2}) [] [[:x [0 2]]])
        [s [x]] (ref/publish (ref/signal s op :submit) op)
        [root generation serial] x
        array (object-array root)
        [s op] (ref/reserve s [] [{:update [(vec array) generation serial]}])
        _ (aset array 1 :y)
        s (ref/signal s op :reject)]
    (is (ref/held s x))
    (is (nil? (ref/reserve s [] [[:x [0 2]]])))))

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

(defn- external-trace
  "Imports, copies with inherited versions, early read retirement,
  durability, sealing and restart against the oracle."
  [seed steps]
  (let [rng (Random. seed)
        pick #(nth % (.nextInt rng (count %)))
        n 12
        span #(let [a (.nextInt rng (inc n)) b (.nextInt rng (inc n))] [(min a b) (max a b)])]
    (loop [i 0 model (ref/executor {:x n}) owner (o/owner {:x n}) handles {} ops {} restarts 0]
      (compare-state model owner)
      (when (< i steps)
        (let [id (pick [:x :p :s])
              s (span)
              h (when (seq handles) (pick (vec (keys handles))))
              op (when (seq ops) (pick (vec (keys ops))))
              event (pick [:complete :publish :failed :reject :submit :uncertain :reads-done :reads-done])
              origin (case id :x {:kind :owned} :p {:kind :persistent}
                           :s {:kind :sealed :content (pick [:c1 :c2])})
              action (pick (cond-> [:write :write :retain :close :attach :reopen]
                             h (into [:copy :copy :release :persist :fork])
                             op (into (repeat 8 :signal))
                             true (into [:seal (if (< restarts 3) :recover :close)])))
              [expected actual]
              (case action
                :attach [(ref/attach model id n origin) (o/attach! owner id n origin)]
                :close [(ref/close model id) (o/close! owner id)]
                :reopen [(ref/reopen model id) (o/reopen! owner id)]
                :retain [(ref/retain model id s) (o/retain! owner id s)]
                :fork [(ref/fork model h) (o/fork! owner (handles h))]
                :release [(ref/release model h) (o/release! owner (handles h))]
                :write [(ref/reserve model [] [[id s]]) (o/reserve! owner [] [[id s]])]
                :copy (let [[hlo hhi] (:span (get-in model [:allocations (ref/allocation-id h) :holds h])
                                             [0 0])
                            ;; Copy the whole lease or a subspan of it.
                            a (+ hlo (.nextInt rng (inc (- hhi hlo))))
                            b (+ hlo (.nextInt rng (inc (- hhi hlo))))
                            [slo shi] (case (.nextInt rng 4)
                                        0 [hlo hhi]
                                        1 [(max 0 (dec hlo)) (max a b)] ; may leave the lease
                                        [(min a b) (max a b)])
                            w (- shi slo)
                            lo (.nextInt rng (inc (- n (min n w))))
                            ;; Sometimes a destination one byte wider than the read.
                            dst [id [lo (+ lo w (if (zero? (.nextInt rng 5)) 1 0))] 0]
                            read #(if (= [slo shi] [hlo hhi]) % {:lease % :span [slo shi]})]
                        [(ref/reserve model [(read h)] [dst]) (o/reserve! owner [(read (handles h))] [dst])])
                :persist [(ref/persist model h) (o/persist! owner (handles h))]
                :seal [(ref/seal model :p :h) (o/seal! owner :p :h)]
                :recover [(ref/recover model) ::restart]
                :signal [(if (= :publish event) (ref/publish model op) (ref/signal model op event))
                         (o/signal! owner (ops op) event)])]
          (when-not (or (= ::restart actual) (= (some? expected) (some? actual)))
            (throw (ex-info "Admission diverged" {:seed seed :i i :action action :event event})))
          (if (= ::restart actual)
            (recur (inc i) expected (o/recover owner) {} {} (inc restarts))
            (let [new (if (vector? expected) (first expected) expected)]
              (recur (inc i) (or new model) owner
                     (cond (nil? new) handles
                           (#{:retain :fork} action) (assoc handles (second expected) actual)
                           (= :release action) (dissoc handles h)
                           (and (= :signal action) (= :publish event))
                           (into handles (map vector (second expected) actual))
                           :else handles)
                     (cond (nil? new) ops
                           (#{:write :copy :persist} action) (assoc ops (second expected) actual)
                           (and (= action :signal) (not (get-in new [:ops op]))) (dissoc ops op)
                           :else ops)
                     restarts))))))))

(deftest batched-retain-and-release
  ;; Each batch equals its sequential steps, or changes nothing.
  (let [o (o/owner {:x 16})
        [w] (o/invoke! o [] [[:x [0 16]]] (constantly nil) (constantly :e) (constantly :success))
        _ (o/release! o w)
        seq-owner (o/owner {:x 16})
        [w2] (o/invoke! seq-owner [] [[:x [0 16]]] (constantly nil) (constantly :e) (constantly :success))
        _ (o/release! seq-owner w2)
        views [[:x [0 4]] [:x [4 8]] [:x [2 6]]]
        batch (o/retain-all! o views)
        steps (mapv (fn [[id span]] (o/retain! seq-owner id span)) views)
        facts #(frequencies (map (fn [u] [(:mode u) (:span u)]) (vals (get-in @% [:memory :x :uses]))))]
    (is (= 3 (count batch)))
    (is (= (facts o) (facts seq-owner)))
    (is (= (mapv (:leases @o) batch) (mapv (:leases @seq-owner) steps)))
    (let [held (o/reserve! o [] [[:x [8 12]]])
          before @o]
      (is (nil? (o/retain-all! o [[:x [0 4]] [:x [10 11]]])) "one conflict refuses the batch")
      (is (= before @o))
      (o/signal! o held :reject))
    (let [before @o]
      (is (nil? (o/release-all! o [(first batch) (Object.)])) "one stale lease refuses the batch")
      (is (nil? (o/release-all! o [(first batch) (first batch)])) "duplicates are refused")
      (is (= before @o)))
    (is (o/release-all! o batch))
    (is (empty? (:leases @o)))
    (is (= {} (get-in @o [:memory :x :uses])))
    (is (= (sorted-map 0 0) (get-in @o [:memory :x :shared])))))

(deftest external-memory-refinement
  (doseq [seed (range 24)] (external-trace seed 600)))

(deftest checkpoint-seal-restore
  ;; Simulator checkpoint: fill, persist, seal, restart, re-import, restore
  ;; into device memory and check that the content identity survives.
  (let [m (atom (ref/executor {:dev 8}))
        o (atom (o/owner {:dev 8}))
        handles (atom {})
        step (fn [f g]
               (let [expected (f @m) actual (g @o)]
                 (is (= (some? expected) (some? actual)))
                 (when expected
                   (reset! m (if (vector? expected) (first expected) expected))
                   (compare-state @m @o))
                 [expected actual]))
        op! (fn [f g]
              (let [[[_ x] y] (step f g)]
                (doseq [e [:submit :complete]]
                  (step #(ref/signal % x e) #(o/signal! % y e)))))
        lease! (fn [k id span]
                 (let [[[_ x] y] (step #(ref/retain % id span) #(o/retain! % id span))]
                   (swap! handles assoc k [x y])))
        drop! (fn [k] (let [[x y] (@handles k)] (step #(ref/release % x) #(o/release! % y))))]
    (step #(ref/attach % :ckpt 8 {:kind :persistent}) #(o/attach! % :ckpt 8 {:kind :persistent}))
    (op! #(ref/reserve % [] [[:ckpt [0 8]]]) #(o/reserve! % [] [[:ckpt [0 8]]]))
    (step #(ref/seal % :ckpt :h) #(o/seal! % :ckpt :h))
    (lease! :all :ckpt [0 8])
    (let [[x y] (@handles :all)]
      (op! #(ref/persist % x) #(o/persist! % y)))
    (step #(ref/seal % :ckpt :h) #(o/seal! % :ckpt :h))
    (drop! :all)
    (step #(ref/seal % :ckpt :h) #(o/seal! % :ckpt :h))
    (step #(ref/reserve % [] [[:ckpt [0 1]]]) #(o/reserve! % [] [[:ckpt [0 1]]]))
    (reset! m (ref/recover @m))
    (reset! o (o/recover @o))
    (compare-state @m @o)
    (step #(ref/attach % :ckpt 8 {:kind :persistent}) #(o/attach! % :ckpt 8 {:kind :persistent}))
    (step #(ref/attach % :ckpt 8 {:kind :sealed :content :other})
          #(o/attach! % :ckpt 8 {:kind :sealed :content :other}))
    (step #(ref/attach % :ckpt 8 {:kind :sealed :content :h}) #(o/attach! % :ckpt 8 {:kind :sealed :content :h}))
    (step #(ref/reopen % :dev) #(o/reopen! % :dev))
    (step #(ref/attach % :dev 8 {:kind :owned}) #(o/attach! % :dev 8 {:kind :owned}))
    (lease! :tail :ckpt [3 8])
    (let [[x y] (@handles :tail)]
      ;; Two copies of overlapping sealed content into the same device root.
      (op! #(ref/reserve % [x] [[:dev [0 5] 0]]) #(o/reserve! % [y] [[:dev [0 5] 0]]))
      (op! #(ref/reserve % [x] [[:dev [3 8] 0]]) #(o/reserve! % [y] [[:dev [3 8] 0]])))
    (is (= [[:content :h 3] [:content :h 4] [:content :h 5] [:content :h 3]]
           (mapv #(o/stamp-at (get-in @@o [:memory :dev :runs]) %) (range 4))))
    (is (= 2 (count (get-in @@o [:memory :dev :runs]))))))

(defn- paired
  "Run each transition on the oracle and the owner, require equal admission
  and compare states."
  [sizes]
  (let [m (atom (ref/executor sizes))
        o (atom (o/owner sizes))
        handles (atom {})
        step (fn [f g]
               (let [expected (f @m) actual (g @o)]
                 (is (= (some? expected) (some? actual)))
                 (when expected
                   (reset! m (if (vector? expected) (first expected) expected))
                   (compare-state @m @o))
                 [expected actual]))]
    {:step step :o o :m m :handles handles
     :op! (fn [f g]
            (let [[[_ x] y] (step f g)]
              (doseq [e [:submit :complete]]
                (step #(ref/signal % x e) #(o/signal! % y e)))))
     :lease! (fn [k id span]
               (let [[[_ x] y] (step #(ref/retain % id span) #(o/retain! % id span))]
                 (swap! handles assoc k [x y])))
     :drop! (fn [k] (let [[x y] (@handles k)] (step #(ref/release % x) #(o/release! % y))))}))

(deftest positional-versions
  ;; Byte 0 is persisted, then overwritten by byte 1 of the same write.
  ;; Equal unpositioned stamps would let the root seal with stale bytes.
  (let [{:keys [step op! lease! drop! handles]} (paired {:c 2})
        part (fn [k span] (let [[x y] (@handles k)] [{:lease x :span span} {:lease y :span span}]))]
    (op! #(ref/reserve % [] [[:c [0 2]]]) #(o/reserve! % [] [[:c [0 2]]]))
    (lease! :c :c [0 2])
    (step #(ref/attach % :p 1 {:kind :persistent}) #(o/attach! % :p 1 {:kind :persistent}))
    (let [[x y] (part :c [0 1])]
      (op! #(ref/reserve % [x] [[:p [0 1] 0]]) #(o/reserve! % [y] [[:p [0 1] 0]])))
    (lease! :p :p [0 1])
    (let [[x y] (@handles :p)] (op! #(ref/persist % x) #(o/persist! % y)))
    (drop! :p)
    (let [[x y] (part :c [1 2])]
      (op! #(ref/reserve % [x] [[:p [0 1] 0]]) #(o/reserve! % [y] [[:p [0 1] 0]])))
    (drop! :c)
    (let [[_ sealed] (step #(ref/seal % :p :h) #(o/seal! % :p :h))]
      (is (nil? sealed)))))

(deftest malformed-reads-and-sealed-identity
  (let [{:keys [step lease! drop! handles]} (paired {:x 4})]
    ;; A persistent root whose ID is nil: a wrapped read must not reach it.
    (step #(ref/attach % nil 4 {:kind :persistent}) #(o/attach! % nil 4 {:kind :persistent}))
    (step #(ref/attach % :s 4 {:kind :sealed :content false})
          #(o/attach! % :s 4 {:kind :sealed :content false}))
    (lease! :s :s [0 4])
    (let [[x y] (@handles :s)]
      (doseq [span [1 [0] [0 5] [3 1] nil [-1 1] [0 1N] [Long/MIN_VALUE 0]]]
        (is (= [nil nil] (step #(ref/reserve % [{:lease x :span span}] [])
                               #(o/reserve! % [{:lease y :span span}] [])))))
      (step #(ref/reserve % [{:lease (Object.) :span [0 1]}] [])
            #(o/reserve! % [{:lease (Object.) :span [0 1]}] []))
      ;; persist accepts only a lease, and only on a persistent root.
      (is (= [nil nil] (step #(ref/persist % {:lease x :span [0 1]}) #(o/persist! % {:lease y :span [0 1]}))))
      (is (= [nil nil] (step #(ref/persist % x) #(o/persist! % y))))
      ;; Other malformed reads, writes and handles are refused, not thrown.
      (doseq [r [(fn [_] (sorted-map 3 2)) #(hash-map :lease %) #(hash-map :lease % :span [0 1] :extra 1)
                 #(sorted-map :lease % :span [0 1]) (fn [_] (map inc [nil]))]]
        (is (= [nil nil] (step #(ref/reserve % [(r x)] []) #(o/reserve! % [(r y)] [])))))
      (doseq [w [[[:x 1]] [(list :x [0 1])] [[:x [0 1] -1]] [[:x [0 1] 0 1]] {:x [0 1]} #{[:x [0 1]]}
                 [1] [{}] [[:x [0 1]] 1] [[:x [Long/MIN_VALUE 0]]]]]
        (is (= [nil nil] (step #(ref/reserve % [] w) #(o/reserve! % [] w)))))
      ;; Copy widths are computed only on parsed, non-negative spans.
      (is (= [nil nil] (step #(ref/reserve % [x] [[:x [Long/MIN_VALUE 0] 0]])
                             #(o/reserve! % [y] [[:x [Long/MIN_VALUE 0] 0]]))))
      (doseq [[n d] [[-1 {:kind :owned}] [nil {:kind :owned}] [1N {:kind :owned}]
                     [4 (sorted-map 3 2)] [4 nil]]]
        (is (= [nil nil] (step #(ref/attach % :q n d) #(o/attach! % :q n d)))))
      (is (= [nil nil] (step #(ref/release % (Object.)) #(o/release! % (Object.)))))
      (is (nil? (o/reserve! (o/owner {:a 1}) [] [[:a [0 1]]] (sorted-map 1 2))))
      (is (nil? (o/reserve! (o/owner {:a 1}) [] [[:a [0 1]]]
                            {:reads [] :writes [[:a [0 1]]] :roots (sorted-map 1 2)})))
      (is (= [nil nil] (step #(ref/fork % (map inc [nil])) #(o/fork! % (map inc [nil])))))
      (is (= [nil nil] (step #(ref/retain % :x 1) #(o/retain! % :x 1)))))
    ;; Sealed content is immutable even under a falsy identity.
    (drop! :s)
    (let [[_ w] (step #(ref/reserve % [] [[:s [0 1]]]) #(o/reserve! % [] [[:s [0 1]]]))]
      (is (nil? w)))))

(deftest placement-enumerates-reads-once
  ;; A read collection that changes between traversals must not let
  ;; placement check one span while admission reserves another.
  (let [o (o/owner {:a 8})
        init (o/reserve! o [] [[:a [0 8]]])
        _ (o/signal! o init :submit)
        [lease] (o/signal! o init :publish)
        n (atom 0)
        reads (eduction (map (fn [_] {:lease lease :span (if (odd? (swap! n inc)) [0 4] [4 8])})) [nil])
        ;; The first traversal yields [0 4); placement names [4 8).
        op (o/reserve! o reads [] {:reads [[:a [4 8]]] :writes [] :roots {:a [0 8]}})]
    (is (= 1 @n))
    (is (nil? op))))

(defn- moving
  "A collection whose first traversal yields a and every later one b."
  [n a b]
  (eduction (map (fn [_] (if (= 1 (swap! n inc)) a b))) [nil]))

(deftest requests-are-traversed-once
  ;; Writes: reservation and width validation must see the same write.
  (let [{:keys [step lease! handles o]} (paired {:a 4})
        m (atom 0) n (atom 0)]
    (step #(ref/attach % :b 1 {:kind :sealed :content false})
          #(o/attach! % :b 1 {:kind :sealed :content false}))
    (lease! :b :b [0 1])
    (let [[x y] (@handles :b)
          [[_ op]] (step #(ref/reserve % [x] (moving m [:a [0 4] 0] [:a [0 1] 0]))
                         #(o/reserve! % [y] (moving n [:a [0 4] 0] [:a [0 1] 0])))]
      (is (= [1 1] [@m @n]))
      (is (nil? op))))
  ;; Placement: generations are checked on the views admission reserves.
  (let [o (o/owner {:a 4}) n (atom 0)
        _ (o/attach! o :s 4 {:kind :sealed :content false})
        l (o/retain! o :s [0 4])
        op (o/reserve! o [l] [] {:reads (moving n [:s [0 4]] [:a [0 4]]) :writes []
                                 :roots {:a [0 4] :s [42 4]}})]
    (is (= 1 @n))
    (is (nil? op)))
  ;; A retried transaction must not traverse the caller's reads again.
  (let [o (o/owner {:a 1 :d 1}) n (atom 0)
        _ (o/attach! o :s 2 {:kind :sealed :content :c})
        l (o/retain! o :s [0 2])
        reads (eduction (map (fn [_] (if (= 1 (swap! n inc))
                                       (do (o/close! o :a) {:lease l :span [0 1]})
                                       {:lease l :span [1 2]})))
                        [nil])
        op (o/reserve! o reads [[:d [0 1] 0]])]
    (o/signal! o op :submit)
    (o/signal! o op :complete)
    (is (= 1 @n))
    (is (= [[0 {:content :c :offset 0}]] (o/versions o :d [0 1])))))

(deftest handles-are-typed
  ;; With nine live leases the lease table is a hash map. A lazy sequence
  ;; passed as a handle must be refused without being hashed or realized.
  (let [o (o/owner {:a 16})
        init (o/reserve! o [] [[:a [0 16]]])
        _ (o/signal! o init :submit)
        leases (o/signal! o init :publish)
        more (o/retain-all! o (repeat 9 [:a [0 16]]))
        bad #(map inc [nil])]
    (is (= 10 (count (into leases more))))
    (is (nil? (o/release! o (bad))))
    (is (nil? (o/fork! o (bad))))
    (is (nil? (o/persist! o (bad))))
    (is (nil? (o/narrow! o (bad) [[0 1]])))
    (is (nil? (o/reserve! o [(bad)] [])))
    (is (nil? (o/release-all! o [(first leases) (bad)])))
    (is (o/release-all! o (into leases more)))))

(deftest requests-are-snapshots
  ;; A span is rebuilt from its scalars: mutating a caller's backing array
  ;; after admission changes nothing.
  (let [o (o/owner {:a 4}) arr (object-array [0 1])
        op (o/reserve! o [] [[:a (vec arr)]])]
    (aset arr 0 1) (aset arr 1 2)
    (o/signal! o op :submit)
    (o/signal! o op :complete)
    (let [[[_ v]] (o/versions o :a [0 1])]
      (is (= 0 (:offset v)))
      (is (some? (:write v))))
    (is (nil? (o/retain! o :a [1 2]))))
  ;; The oracle also keeps the span it parsed.
  (let [arr (object-array [0 1])
        [s op] (ref/reserve (ref/executor {:a 4}) [] [[:a (vec arr)]])]
    (aset arr 0 1) (aset arr 1 2)
    (let [done (-> s (ref/signal op :submit) (ref/signal op :complete))]
      (is (some? (get-in done [:allocations :a :bytes 0])))
      (is (nil? (get-in done [:allocations :a :bytes 1])))))
  ;; Placement roots are parsed before the transaction. A descriptor that
  ;; recycles the destination on its first traversal is checked as given.
  (let [o (o/owner {:a 4}) n (atom 0)
        roots {:a (eduction (map (fn [g] (when (= 1 (swap! n inc))
                                           (o/close! o :a) (o/reopen! o :a))
                                   g))
                            [0 4])}
        op (o/reserve! o [] [[:a [0 1]]] {:reads [] :writes [[:a [0 1]]] :roots roots})]
    (is (= 0 @n))
    (is (nil? op))
    (is (some? (o/reserve! o [] [[:a [0 1]]] {:reads [] :writes [[:a [0 1]]] :roots {:a [0 4]}})))))

(defn- moving-vector
  "A two-element vector whose first traversal runs on-first and yields a,
  and whose later traversals yield b."
  [a b on-first]
  (let [n (atom 0)]
    (proxy [clojure.lang.APersistentVector] []
      (count [] 2)
      (nth
        ([i] (let [k (swap! n inc)]
               (when (= k 1) (on-first))
               (nth (if (<= k 2) a b) i)))
        ([i nf] (.nth ^clojure.lang.Indexed this (int i)))))))

(deftest parsing-precedes-the-transaction
  ;; Each input changes the owner on its first traversal. Parsed inside the
  ;; retry loop, it would be traversed again and yield different values.
  (let [o (o/owner {:a 4 :b 1})
        init (o/reserve! o [] [[:a [0 4]]])
        _ (o/signal! o init :submit)
        [lease] (o/signal! o init :publish)
        bump #(do (o/close! o :b) (o/reopen! o :b))
        [part] (o/narrow! o lease [(moving-vector [0 1] [1 2] bump)])]
    (is (some? (o/reserve! o [part] [] {:reads [[:a [0 1]]] :writes [] :roots {:a [0 4]}})))
    (is (some? (o/reserve! o [] [[:a [2 3]]]
                           {:reads [] :writes [[:a [2 3]]]
                            :roots {:a (moving-vector [0 4] [1 4] bump)}})))))

(deftest operations-and-arguments
  (let [{:keys [step]} (paired {:x 4})]
    ;; Nine outstanding operations make the operation table a hash map.
    (dotimes [i 9] (step #(ref/reserve % [] [[:x [i i]]]) #(o/reserve! % [] [[:x [i i]]])))
    (is (= [nil nil] (step #(ref/signal % (map inc [nil]) :submit) #(o/signal! % (map inc [nil]) :submit))))
    (is (= [nil nil] (step #(ref/attach % :k 4 {:kind (map inc [nil])})
                           #(o/attach! % :k 4 {:kind (map inc [nil])})))))
  (is (thrown? clojure.lang.ArityException (ref/reserve (ref/executor {:x 1}) [] [] {})))
  (is (thrown? clojure.lang.ExceptionInfo (ref/executor {:x -1})))
  (is (thrown? clojure.lang.ExceptionInfo (o/owner {:x -1})))
  (is (thrown? clojure.lang.ExceptionInfo (o/owner (sorted-map :x 1))))
  (let [o (o/owner {:x 1})]
    (doseq [span [[-1 0] [1 0] [0 1N] [0 2] [0 1 2] nil]]
      (is (nil? (o/versions o :x span))))
    ;; A non-callable driver callback is refused before any reservation.
    (is (nil? (o/invoke! o [] [[:x [0 1]]] (constantly nil) nil (constantly :success))))
    (is (o/close! o :x))))

(deftest recovery-forgets-unpersisted-writes
  ;; Persist [0 4), then overwrite [2 4) without persisting, fail a write
  ;; to [4 6) and leave one to [6 8) outstanding. After a crash only [0 2)
  ;; keeps its version; writeback may have stored any of the rest.
  (let [{:keys [step op! lease! drop! handles o m]} (paired {})]
    (step #(ref/attach % :p 8 {:kind :persistent}) #(o/attach! % :p 8 {:kind :persistent}))
    (op! #(ref/reserve % [] [[:p [0 4]]]) #(o/reserve! % [] [[:p [0 4]]]))
    (lease! :l :p [0 4])
    (let [[x y] (@handles :l)] (op! #(ref/persist % x) #(o/persist! % y)))
    (drop! :l)
    (op! #(ref/reserve % [] [[:p [2 4]]]) #(o/reserve! % [] [[:p [2 4]]]))
    (let [[[_ x] y] (step #(ref/reserve % [] [[:p [4 6]]]) #(o/reserve! % [] [[:p [4 6]]]))]
      (step #(ref/signal % x :submit) #(o/signal! % y :submit))
      (step #(ref/signal % x :failed) #(o/signal! % y :failed)))
    (let [[[_ x] y] (step #(ref/reserve % [] [[:p [6 8]]]) #(o/reserve! % [] [[:p [6 8]]]))]
      (step #(ref/signal % x :submit) #(o/signal! % y :submit)))
    (let [durable (o/versions @o :p [0 2])]
      (reset! m (ref/recover @m))
      (reset! o (o/recover @o))
      (compare-state @m @o)
      (is (= 1 (count durable)))
      (is (some? (second (first durable))))
      (is (= durable (o/versions @o :p [0 2])))
      (is (= [[0 nil]] (o/versions @o :p [2 8])))
      (is (= (get-in @@o [:memory :p :runs]) (get-in @@o [:memory :p :durable]))))
    (step #(ref/attach % :p 8 {:kind :persistent}) #(o/attach! % :p 8 {:kind :persistent}))
    (is (= [nil nil] (step #(ref/seal % :p :h) #(o/seal! % :p :h))))
    (is (= [nil nil] (step #(ref/retain % :p [0 3]) #(o/retain! % :p [0 3]))))
    (lease! :kept :p [0 2])))

(deftest read-within-lease
  ;; The lease pins [0 16); one operation reads only [4 8) of it.
  (let [o (o/owner {:a 16 :b 16})
        init (o/reserve! o [] [[:a [0 16]]])
        _ (o/signal! o init :submit)
        [lease] (o/signal! o init :publish)
        before (o/versions o :a [4 8])]
    (is (nil? (o/reserve! o [{:lease lease :span [4 17]}] [])))
    (is (nil? (o/reserve! o [{:lease lease :span [8 4]}] [])))
    (is (nil? (o/reserve! o [{:lease (Object.) :span [4 8]}] [])))
    (let [copy (o/reserve! o [{:lease lease :span [4 8]}] [[:b [0 4] 0]])]
      (is (some? copy))
      ;; Placement names the read view, not the lease view.
      (is (some? (o/reserve! o [{:lease lease :span [0 2]}] []
                             {:reads [[:a [0 2]]] :writes [] :roots {:a [0 16]}})))
      (is (nil? (o/reserve! o [{:lease lease :span [0 2]}] []
                            {:reads [[:a [0 16]]] :writes [] :roots {:a [0 16]}})))
      (o/signal! o copy :submit)
      (is (o/release! o lease))
      ;; Released lease: the outstanding read still protects [4 8) only.
      (is (nil? (o/reserve! o [] [[:a [6 7]]])))
      (is (some? (o/reserve! o [] [[:a [8 16]]])))
      (o/signal! o copy :complete)
      (is (= before (o/versions o :b [0 4]))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'raster.runtime.owner-test)]
    (shutdown-agents)
    (System/exit (+ fail error))))

(deftest placement-is-evidence-only-for-this-generation
  (let [o (o/owner {:a 16 :b 8})
        before (o/placement o [:a :b])
        ws [[:a [0 12]]]
        reserve #(o/reserve! o [] ws {:reads [] :writes ws :roots %})]
    (is (= {:a [0 16] :b [0 8]} before))
    (is (nil? (o/placement o 42)))
    (is (o/close! o :a))
    (is (nil? (o/placement o [:b :a])))
    (is (o/reopen! o :a))
    (is (nil? (reserve before)))
    (is (nil? (reserve {:a [1 12]})))
    (let [op (reserve (o/placement o [:a]))]
      (is (some? op))
      (o/signal! o op :reject)
      (is (o/close! o :a)))))
