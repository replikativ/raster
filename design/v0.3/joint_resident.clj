(ns joint-resident
  "Delayed device pullbacks. This test owns four distinct root buffers."
  (:require [joint-plan :as jp] [joint-runner :as runner] [checked-ad :as ad]
            [raster.gpu.ocl-runtime :as ocl] [d2.owner :as memory]))

(defn evaluate!
  "Each seed array is in plane-major order. No device pointers escape."
  [bundle lanes seed-arrays]
  (let [{:keys [forward backward]} (jp/delayed bundle)
        {:keys [data n]} (runner/batch forward lanes 1)
        [ni nf ns] (mapv #(* n %) (:sizes backward))
        ng (* n (:out-size backward))
        sizes {:input ni :saved nf :seed ns :grad ng}
        _ (ad/admit! (and (= ni (alength ^doubles data)) (= nf (* n (:out-size forward)))
                          (every? #(<= 1 % Integer/MAX_VALUE) (vals sizes))
                          (every? #(= ns (alength ^doubles %)) seed-arrays)) :physical-layout)
        owner (memory/owner (update-vals sizes #(* 8 %)))
        span (fn [id] [id [0 (* 8 (sizes id))]])
        buffers (atom {})
        leases (atom {})]
    (letfn [(perform! [reads writes f]
              (let [tokens (memory/invoke! owner (mapv @leases reads) (mapv span writes)
                                           (constantly nil) (fn [_] (f)) (constantly :success))]
                (ad/admit! tokens :resource-conflict)
                (swap! leases into (zipmap writes tokens))))
            (download [id plan]
              (let [out (volatile! nil)]
                (perform! [id] [] #(vreset! out (ocl/buffer->array (@buffers id))))
                (runner/unpack {:out @out :n n :plan plan})))
            (drop! [id]
              (ad/admit! (memory/release! owner (@leases id)) :release)
              (swap! leases dissoc id))]
      (try
        (doseq [[id size] sizes] (swap! buffers assoc id (ocl/make-buffer size :double)))
        (let [{:keys [input saved seed grad]} @buffers]
          (perform! [] [:input] #(ocl/array->buffer! input data))
          (runner/with-kernel forward
            (fn [kernel]
              (perform! [:input] [:saved]
                        #(ocl/invoke-registered-kernel kernel [input] saved [1] n))))
          ;; A new upload must be refused while the old values are borrowed.
          (doseq [id [:saved :input]]
            (ad/admit! (nil? (memory/reserve! owner [] [(span id)])) :lease-violation))
          (let [grads
                (runner/with-kernel backward
                  (fn [kernel]
                    (mapv (fn [xs]
                            (perform! [] [:seed] #(ocl/array->buffer! seed xs))
                            (perform! [:input :saved :seed] [:grad]
                                      #(ocl/invoke-registered-kernel kernel [input saved seed] grad [1] n))
                            (let [result (download :grad backward)]
                              (drop! :grad)
                              (drop! :seed)
                              result))
                          seed-arrays)))]
            {:gradients grads :forward (download :saved forward)}))
        (finally
          (doseq [id (keys @leases)] (drop! id))
          ;; Unknown completion must leave involved storage quarantined.
          (doseq [[id buffer] @buffers]
            (when (memory/close! owner id) (ocl/free-buffer! buffer))))))))
