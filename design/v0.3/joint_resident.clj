(ns joint-resident
  "Shared inputs and delayed device pullbacks. Only the executor owns the OpenCL buffers."
  (:require [joint-storage :as storage] [joint-plan :as jp] [joint-ordered :as ordered]
            [joint-runner :as runner] [checked-ad :as ad]
            [raster.gpu.ocl-runtime :as ocl] [raster.runtime.owner :as memory]))

(defn- invoke! [owner reads writes f]
  (let [tokens (try
                 (memory/invoke! owner reads writes (constantly nil)
                                 (fn [_] (f)) (constantly :success))
                 (catch clojure.lang.ExceptionInfo e
                   ;; Only a confirmed drain permits retiring ambiguous work.
                   (when-let [op (:op (ex-data e))]
                     (try (ocl/synchronize-async!)
                          (memory/signal! owner op :failed)
                          (catch Throwable drain (.addSuppressed e drain))))
                   (throw e)))]
    (ad/admit! tokens :resource-conflict)
    tokens))

(defn- upload! [owner id {:keys [bytes dtype]} src]
  (let [elements (quot bytes (case dtype :byte 1 :float 4))
        buffer (ocl/make-buffer elements dtype)]
    (try
      [buffer (first (invoke! owner [] [[id [0 bytes]]]
                              #(ocl/upload-range! buffer src {:elements elements})))]
      (catch Throwable e
        (when (memory/close! owner id)
          (try (ocl/free-buffer! buffer) (catch Throwable close (.addSuppressed e close))))
        (throw e)))))

(defn- with-uploads [owner planes sources f]
  ;; Acquire in ABI order. Every successful acquisition gets a finally
  ;; before attempting the next plane, including a Q8 scale buffer.
  (letfn [(step [i buffers leases]
            (if (= i (count planes))
              (f buffers leases)
              (let [[buffer lease] (upload! owner i (planes i) (sources i))]
                (try
                  (step (inc i) (conj buffers buffer) (conj leases lease))
                  (finally
                    (memory/release! owner lease)
                    (when (memory/close! owner i) (ocl/free-buffer! buffer)))))))]
    (step 0 [] [])))

(defn- scoped-call [call f]
  ;; Clear the capability during use and at scope exit. Even an escaped
  ;; handle cannot retain the underlying buffers or kernel after close.
  (let [thread (Thread/currentThread)
        current (volatile! call)
        run! (fn [inputs out steps n]
               (ad/admit! (and (identical? thread (Thread/currentThread)) @current) :closed)
               (let [invoke @current]
                 (vreset! current nil)
                 (invoke inputs out steps n)
                 (vreset! current invoke)
                 out))]
    (try (f run!) (finally (vreset! current nil)))))

(defn with-shared!
  "Upload the immutable shared planes once from raw segments or typed arrays.
  The synchronous callback gets (run! lane-inputs out steps lanes). It is
  confined to the caller thread and expires on return or failed submission."
  [plan sources f]
  (let [planes (storage/device-planes plan)
        shared (filterv :shared? planes)
        positions (group-by #(get-in planes [% :shared?]) (range (count planes)))
        slots (positions false [])]
    (ad/admit! (and (= :float (:dtype plan)) (seq shared)
                    (vector? sources) (= (count shared) (count sources))
                    (every? true? (map runner/upload-compatible? shared sources))) :buffers)
    (runner/with-kernel plan
      (fn [launch]
        (let [owner (memory/owner (zipmap (range) (map :bytes shared)))]
          (with-uploads owner shared sources
            (fn [buffers leases]
              (let [base (mapv (zipmap (positions true) buffers) (range (count planes)))]
                (scoped-call
                 (fn [inputs out steps n]
                   (ad/admit! (= (count slots) (count inputs)) :buffers)
                   (let [args (reduce-kv #(assoc %1 %3 (nth inputs %2)) base slots)]
                     (invoke! owner leases [] #(launch args out steps n))))
                 f)))))))))

(defn- ranges [stream n]
  (let [sizes (mapv #(* 8 n (second %)) stream)]
    (into [] (keep (fn [[[slot] offset size]] (when slot [offset (+ offset size)])))
          (map vector stream (reductions + 0 sizes) sizes))))

(defn- execute!
  [{:keys [forward backward roots resident-bytes leased-bytes mode public-count]} lanes seed-arrays]
  (let [{:keys [data n]} (runner/batch forward lanes 1)
        streams (zipmap roots (:streams backward))
        sizes {:input (alength ^doubles data) :saved (* n (:out-size forward))
               :seed (* n (peek (:sizes backward))) :grad (* n (:out-size backward))}
        _ (ad/admit! (and (= (mapv sizes roots) (mapv #(* n %) (:sizes backward)))
                          (every? #(<= 1 % Integer/MAX_VALUE) (vals sizes))
                          (every? #(and (instance? double/1 %)
                                        (= (:seed sizes) (alength ^doubles %))) seed-arrays))
                     :physical-layout)
        owner (memory/owner (update-vals sizes #(* 8 %)))
        span (fn [id] [id [0 (* 8 (sizes id))]])
        buffers (atom {})
        leases (atom {})]
    (letfn [(allocate! [id] (swap! buffers assoc id (ocl/make-buffer (sizes id) :double)))
            (free! [id]
              ;; Unknown completion keeps reservations and prevents close.
              (when (memory/close! owner id)
                (let [buf (@buffers id)]
                  (swap! buffers dissoc id)
                  (ocl/free-buffer! buf))))
            (perform! [reads writes f]
              (let [held @leases
                    _ (ad/admit! (every? #(seq (held %)) reads) :stale-lease)
                    tokens (invoke! owner (vec (mapcat held reads)) (mapv span writes) f)]
                (swap! leases into (zipmap writes (map vector tokens)))))
            (download [id plan]
              (let [outs (if (and public-count (= :saved id))
                           (subvec (:outs plan) 0 public-count) (:outs plan))
                    count-out (* n (reduce + (map (:widths plan) outs)))
                    out (double-array count-out)]
                (perform! [id] [] #(ocl/download-range! (@buffers id) out {:elements count-out}))
                (runner/unpack {:out out :n n :plan (assoc plan :outs outs)})))
            (drop! [id]
              (doseq [lease (@leases id)] (ad/admit! (memory/release! owner lease) :release))
              (swap! leases dissoc id))
            (keep-planes! [id]
              (let [spans (ranges (streams id) n)
                    tokens (memory/narrow! owner (first (@leases id)) spans)]
                (ad/admit! tokens :stale-lease)
                (swap! leases assoc id tokens)
                (when (empty? tokens) (free! id))))]
      (try
        (doseq [id [:input :saved]] (allocate! id))
        (perform! [] [:input] #(ocl/array->buffer! (@buffers :input) data))
        (runner/with-kernel forward
          (fn [kernel]
            (perform! [:input] [:saved] #(kernel [(@buffers :input)] (@buffers :saved) 1 n))))
        (let [values (download :saved forward)]
          (doseq [id [:input :saved]] (keep-planes! id))
          (ad/admit! (= (* n resident-bytes) (reduce + (map #(* 8 (sizes %)) (keys @buffers))))
                     :resident-size)
          (doseq [id [:seed :grad]] (allocate! id))
          (let [grads
                (runner/with-kernel backward
                  (fn [kernel]
                    (mapv (fn [xs]
                            (perform! [] [:seed] #(ocl/array->buffer! (@buffers :seed) xs))
                            (perform! roots [:grad] #(kernel (mapv @buffers roots) (@buffers :grad) 1 n))
                            (let [result (download :grad backward)]
                              (drop! :grad)
                              (drop! :seed)
                              result))
                          seed-arrays)))]
            {:gradients grads :forward values :mode mode
             :resident-bytes (* n resident-bytes) :leased-bytes (* n leased-bytes)}))
        (finally
          (doseq [id (keys @leases)] (drop! id))
          (doseq [id (keys @buffers)] (free! id)))))))

(defn evaluate! [bundle lanes seed-arrays]
  (execute! (jp/delayed bundle) lanes seed-arrays))

(defn evaluate-ordered!
  "Select a checked schedule before allocation. Return only public primal
  values. Private saves never become caller-visible results."
  [program options lanes seed-arrays]
  (execute! (assoc (ordered/delayed program options) :public-count (count (last program)))
            lanes seed-arrays))
