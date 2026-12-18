(ns paged-probe
  "Host interval per single-lane decode step: one reusable paged recording
  versus a fresh specialization and recording per append (kv-device).
  Both include upload, submission, wait and publication. Neither downloads."
  (:require [command-device :as dev]
            [kv-device :as kv]
            [paged-device :as pd]
            [paged-pool :as pool]))

(def layers 2)
(def d 64)
(def prompt (vec (range 16)))
(def steps 48)
(def episodes 20)

(defn- project [tokens]
  (float-array (for [l (range layers) t tokens which (range 3) i (range d)]
                 (float (Math/sin (+ (* l 11) (* t 7) (* which 3) i))))))

(defn- median [xs] (let [v (vec (sort xs))] (v (quot (count v) 2))))

(defn- timed [f] (let [t (System/nanoTime)] (f) (/ (- (System/nanoTime) t) 1e3)))

(def phases (atom {}))

(defn- phase-timed
  "Accumulate host time per runtime entry point during one measured window."
  [rt]
  (reduce (fn [rt k]
            (update rt k (fn [f] (fn [& args]
                                   (let [t (System/nanoTime)]
                                     (try (apply f args)
                                          (finally (swap! phases update k (fnil conj [])
                                                          (/ (- (System/nanoTime) t) 1e3)))))))))
          rt [:array->buffer! :submit-graph! :await-event! :buffer->array]))

(def ^:dynamic *ring* false)

(declare episodes!)

(defn- paged [rt target]
  (let [config {:layers layers :d d :page-size 16 :physical-pages 8 :pages-per-sequence 8
                :shapes [{:batch 1 :rows 1} {:batch 1 :rows 16}]}]
    (pd/with-pool rt target config
      (fn [ctx]
        (if *ring*
          (@(requiring-resolve 'host-transfer/with-upload-ring) ctx 2 (pd/upload-bytes ctx) #(episodes! %))
          (episodes! ctx))))))

(defn- episodes! [ctx]
  (let [p (pool/make 8)
        step (fn [shape tokens]
               (let [w [{:id :a :tokens tokens}]
                     {:keys [outputs]} (pool/step! p ctx shape w (project tokens))]
                 (doseq [t outputs] (dev/release! (:owner ctx) t))))]
    ;; Whole episodes warm the JIT. Report the last one only.
    (last (for [_ (range episodes)]
            (do (reset! phases {})
                (pool/allocate! p :a 0)
                (step {:batch 1 :rows 16} prompt)
                (let [times (mapv #(timed (fn [] (step {:batch 1 :rows 1} [%]))) (range steps))]
                  (pool/drop! p ctx :a)
                  times))))))

(defn- chunked [rt target]
  ;; Every append compiles and records afresh, so a few samples suffice.
  (let [steps 8
        blocks (into {:prefill 16} (for [i (range (inc steps))] [i 1]))]
    (kv/with-cache rt target layers d blocks
      (fn [cache]
        (kv/prefill! cache :a :prefill (conj prompt 99) project)
        (let [times (mapv (fn [i] (timed #(kv/append! cache :a i [i] (project [i])))) (range (inc steps)))]
          (kv/drop-route! cache :a)
          (rest times))))))

(defn -main [provider]
  (let [[runtime target] (case provider
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])
        rt @(requiring-resolve runtime)]
    (doseq [[label f] (cond-> [[:paged paged] [:chunked chunked]]
                        (= provider "cuda") (conj [:paged-ring #(binding [*ring* true] (paged %1 %2))]))]
      (reset! phases {})
      (let [times (f (phase-timed rt) target)]
        (println provider label "per-call median µs:"
                 (update-vals @phases #(Math/round (double (median %)))))
        (println provider label "step median µs:" (Math/round (double (median times)))
                 "over" (count times) "steps")))
    (shutdown-agents)))
