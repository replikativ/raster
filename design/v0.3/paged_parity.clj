(ns paged-parity
  "Optional differential gate against the sibling decoder. Only the device
  boundary and token embedding lookup are simulated."
  (:require [clojure.test :refer [deftest is run-tests]]
            [paged-access :as access]
            [pretrained.attention-state :as state]
            [pretrained.continuation.page-pool :as pool]
            [pretrained.continuation.paged-decoder :as decoder]
            [pretrained.decoder-gpu :as model]
            [raster.gpu.core :as gpu]
            [raster.gpu.link :as link]))

(def fields [:slots :row-offsets :positions :page-table :lengths :start-positions])
(def geometry {:page-size 4 :physical-pages 12 :pages-per-sequence 4
               :slabs {:k0 [0 8] :v0 [0 8] :k1 [0 8] :v1 [0 8]}})

(defn- compare-step! [decoder work rows fail?]
  (let [batch (get-in decoder [:decode-state :batch-size])
        config (assoc geometry :batch batch :rows rows)
        acquire pool/acquire-prospective-lease!
        result (atom nil)
        uploads (atom nil)]
    (with-redefs [pool/acquire-prospective-lease!
                  (fn [p entries]
                    (let [lease (acquire p entries)
                          items (map #(assoc %1 :route %2) entries (:routes lease))
                          by-id (into {} (map (juxt :continuation-id identity) items))
                          lanes (reduce (fn [xs {:keys [lane continuation-id] :as w}]
                                          (assoc xs lane (merge w (by-id continuation-id))))
                                        (vec (repeat batch nil)) work)]
                      (let [candidate (access/specialize config lanes)
                            {:keys [placement uploads]} (access/materialize config lanes candidate)]
                        (reset! result (assoc placement :descriptor (update-vals uploads vec))))
                      lease))
                  model/embed-row (fn [_ token] (float-array 4 (float token)))
                  gpu/upload-ranges! (fn [_ entries]
                                       (reset! uploads (into {} (for [[k a] entries :when (not= k :pr0)]
                                                                  [k (vec a)]))))
                  gpu/download (fn [_ _] (int-array batch))
                  link/run! (fn [_]
                              (is (some? @result))
                              (is (= (:descriptor @result) @uploads))
                              (when fail? (throw (ex-info "Injected failure" {}))))]
      (if (= 1 rows)
        (decoder/step-lanes! decoder work)
        (decoder/prefill-range! decoder (:continuation-id (first work))
                                (vec (range rows)) (:position (first work)))))
    @result))

(deftest decoder-compatibility
  (let [model {:n-layers 2 :n-kv 1 :head-dim 4 :d-model 4}
        p (pool/->DevicePagePool
           ::session (state/layout model) 4 12 :half
           {[:key 0] :k0 [:value 0] :v0 [:key 1] :k1 [:value 1] :v1}
           (atom {:free (apply sorted-set (range 12)) :refcounts {} :leases {} :routes {}}))
        keys (zipmap fields fields)
        d (decoder/map->PagedDecoder
           {:decode-state {:sess ::session :model model :maxpos 16 :batch-size 1}
            :pool p :executable :decode :descriptor-keys keys :pages-per-sequence 4
            :prefill-T 6 :prefill-executable :prefill :prefill-descriptor-keys keys
            :state (atom {})})
        batch (assoc-in d [:decode-state :batch-size] 3)
        copies (atom 0)]
    (pool/allocate-route! p :a 0 {:start-position 100})
    (compare-step! d [{:lane 0 :continuation-id :a :position 100}] 6 false)
    (pool/fork-route! p :a :b)
    (with-redefs [gpu/buffer-view (fn [_ k opts] [k opts])
                  gpu/copy-range! (fn [& _] (swap! copies inc))]
      (let [r (compare-step! batch [{:lane 2 :continuation-id :b :position 106}
                                    {:lane 0 :continuation-id :a :position 106}] 1 false)]
        (is (= 4 @copies))
        (is (= [7 0 7] (get-in r [:descriptor :lengths])))
        (is (= 12 (count (:reads r)))) ; shared full page and two private tails, four slabs
        (is (= 8 (count (:writes r))))))
    (let [work [{:lane 1 :continuation-id :b :position 107}]]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Injected failure"
                            (compare-step! batch work 1 true)))
      (is (= 7 (:token-count (pool/route p :b))))
      (is (empty? (:leases @(:state p))))
      (compare-step! batch work 1 false)
      (is (= 8 (:token-count (pool/route p :b)))))
    (compare-step! batch [{:lane 2 :continuation-id :b :position 108}] 1 false)
    (is (= 9 (:token-count (pool/route p :b))))))

(defn -main []
  (let [{:keys [fail error]} (run-tests 'paged-parity)]
    (shutdown-agents)
    (System/exit (+ fail error))))
