(ns paged-access-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [paged-access :as access]
            [raster.runtime.owner :as mem]))

(def geometry {:batch 1 :rows 1 :page-size 4 :pages-per-sequence 4 :physical-pages 6
               :slabs {:keys [0 8] :values [0 12]}})

(defn- work [{:keys [page-size rows]} id start before pages]
  (let [end (+ before rows)]
    {:continuation-id id :position (+ start before)
     :route {:continuation-id id :start-position start :token-count end :pages pages}
     :reservation {:logical-page (quot before page-size)
                   :physical-page (pages (quot before page-size))
                   :page-offset (mod before page-size)
                   :expected-token-count before :token-count rows
                   :slots (mapv (fn [t]
                                  {:logical-page (quot t page-size)
                                   :physical-page (pages (quot t page-size))
                                   :page-offset (mod t page-size)})
                                (range before end))}}))

(defn- bytes-of [spans]
  (set (for [[id [lo hi]] spans b (range lo hi)] [id b])))

(deftest footprint
  ;; Enumerate logical tokens independently of the interval splitter.
  ;; Scattered pages, and pages that are physically contiguous in part.
  (doseq [layout [[4 1 5 0] [1 2 3 5] [0 1 2 3]]
          page-size [1 2 3 4 7] before (range (* 3 page-size))
          rows (range 1 (inc page-size))]
    (let [g (assoc geometry :rows rows :page-size page-size)
          pages (subvec layout 0 (inc (quot (+ before rows -1) page-size)))
          lane (work g :a 11 before pages)
          r (access/specialize g [lane])
          physical (vec (take (+ before rows) (mapcat #(range (* % page-size) (* (inc %) page-size)) pages)))
          expected (fn [tokens]
                     (set (for [[id [_ width]] (:slabs g) t tokens i (range width)]
                            [id (+ (* t width) i)])))]
      (is (= (subvec physical before) (get-in r [:descriptor :slots])))
      ;; Reads are exactly the canonical runs, so the pool's run leases match.
      (doseq [[id [_ width]] (:slabs g)]
        (is (= (for [[lo hi] (access/runs page-size pages before)] [id [(* width lo) (* width hi)]])
               (filter #(= id (first %)) (:reads r))))
        (let [ws (sort (map second (filter #(= id (first %)) (:writes r))))]
          (is (not-any? (fn [[[_ a] [b _]]] (= a b)) (partition 2 1 ws)) "writes are maximal")))
      (is (= (expected (take before physical)) (bytes-of (:reads r))))
      (is (= (expected (drop before physical)) (bytes-of (:writes r)))))))

(deftest invalid-or-stale
  (let [a (work geometry :a 0 5 [2 3])
        two (assoc geometry :batch 2)
        candidate (access/specialize geometry [a])
        inputs #(access/materialize geometry [a] %)]
    (doseq [bad [(assoc a :position 6)
                 (assoc-in a [:route :pages] [2 2])
                 (assoc-in a [:route :pages] [6 3])
                 (assoc-in a [:reservation :slots 0 :page-offset] 0)
                 (assoc-in a [:reservation :physical-page] 1)
                 (assoc-in a [:route :continuation-id] :b)
                 (work geometry :a Integer/MAX_VALUE 5 [2 3])]]
      (is (thrown? clojure.lang.ExceptionInfo (access/specialize geometry [bad]))))
    (doseq [lanes [[nil nil] [a a] [a (work two :b 0 3 [3])]
                   [a (work two :b 0 5 [3 4])]]]
      (is (thrown? clojure.lang.ExceptionInfo (access/specialize two lanes))))
    (doseq [bad [(assoc candidate :writes [])
                 (assoc-in candidate [:descriptor :slots 0] 7)
                 (assoc-in candidate [:roots :keys 0] 1)]]
      (is (thrown? clojure.lang.ExceptionInfo (inputs bad))))
    (aset-int ^ints (get-in (inputs candidate) [:uploads :slots]) 0 -1)
    (is (= [13] (vec (get-in (inputs candidate) [:uploads :slots]))))))

(deftest reservation
  (let [lanes [(work geometry :a 0 5 [2 3])]
        plan (access/specialize geometry lanes)
        {:keys [placement]} (access/materialize geometry lanes plan)
        {:keys [reads writes roots]} placement
        o (mem/owner (update-vals roots second))
        initialize #(mem/invoke! o [] % (constantly nil) identity (constantly :success))
        leases (initialize reads)
        admit #(mem/reserve! o % writes placement)]
    (is (nil? (admit (vec (reverse leases)))))
    (let [op (admit leases)]
      (is op)
      (is (mem/signal! o op :submit))
      (is (nil? (admit leases)))
      (is (nil? (mem/reserve! o [] reads)))
      (let [other (mem/reserve! o [] [[:keys [0 8]]])]
        (is (mem/signal! o other :reject)))
      (is (mem/signal! o op :uncertain))
      (is (nil? (admit leases)))
      (is (mem/signal! o op :failed)))
    (is (mem/signal! o (admit leases) :reject))
    (doseq [lease leases] (mem/release! o lease))
    (is (mem/close! o :keys))
    (is (mem/reopen! o :keys))
    (let [fresh (initialize reads)]
      (is (nil? (admit fresh)))
      (doseq [lease fresh] (mem/release! o lease)))))

(let [{:keys [fail error]} (run-tests 'paged-access-cases)]
  (when (pos? (+ fail error)) (System/exit 1)))
