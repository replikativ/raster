(ns diffusion-bench
  "Interleave two synchronous resident FP32 pullbacks of the same staged stencil.
  From the repository root, with CUDA and NVRTC configured, run
  clojure -J--enable-native-access=ALL-UNNAMED -Sdeps '{:aliases {:bench {:extra-paths [\"test\" \"modules/raster-compiler/test\" \"modules/raster-core/test\"]}}}' -M:bench design/v0.3/diffusion_bench.clj"
  (:require [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.stage :as stage]
            [raster.gpu.device :as device]
            [raster.gpu.device-tensor-test :as example]
            [raster.gpu.measurement :as measurement]))

(defn- pullback [gpu p permissions]
  (let [f (device/load gpu p {:permissions permissions})]
    (when-not (fn? f) (throw (ex-info "Cannot run benchmark" f)))
    f))

(defn- sample [f inputs check?]
  (let [t (System/nanoTime)
        out (apply f inputs)
        elapsed (- (System/nanoTime) t)]
    (try
      (if check? (mapv device/fetch out) elapsed)
      (finally (run! device/release! out)))))

(defn- reference
  "Independent FP64 rate derivative using the actual FP32 inputs."
  [^floats x ^floats seed [b r c]]
  (let [plane (* r c)]
    (mapv (fn [z]
            (let [start (* z plane)]
              (loop [j 0 sum 0.0]
                (if (= j plane) sum
                    (let [i (+ start j)
                          v (double (aget x i))
                          a (if (< j c) v (double (aget x (- i c))))
                          b (if (< (+ j c) plane) (double (aget x (+ i c))) v)
                          l (if (zero? (rem j c)) v (double (aget x (dec i))))
                          h (if (zero? (rem (inc j) c)) v (double (aget x (inc i))))]
                      (recur (inc j) (+ sum (* (double (aget seed i)) (- (+ a b l h) (* 4.0 v))))))))))
          (range b))))

(defn- compare-shape [gpu variants [b r c :as shape]]
  (let [n (* b r c)
        field (fn [f] (float-array (map #(f (double %)) (range n))))
        x (field #(Math/sin %))
        seed (field #(Math/cos %))
        rates (reference x seed shape)
        arrays (mapv #(device/put gpu %) [x (float-array (repeat b 0.1)) seed])
        args (into arrays shape)]
    (try
      (let [[[y dx dk] [y2 dx2 dk2]] (mapv #(sample (second %) args true) variants)
            _ (assert (measurement/same-bits? [y dx] [y2 dx2]))
            _ (assert (= b (count dk) (count dk2)))
            error (fn [ys] (reduce max 0.0 (map #(abs (- (double %1) (double %2))) rates ys)))
            errors {:ordered (error dk) :adaptive (error dk2)}
            _ (assert (every? #(Double/isFinite %) (vals errors)))
            entries (mapv (fn [[id f]] {:id id :sample-fn #(sample f args false)}) variants)
            result (measurement/measure-interleaved! entries :timing-source :host :rounds 41 :warmup-rounds 12)]
        (prn {:shape shape :median-ns (update-vals (:measurements result) :median-ns)
              :max-abs-rate-error errors :max-abs-reference-rate (reduce max 0.0 (map abs rates))}))
      (finally (run! device/release! arrays)))))

(defn run []
  (with-open [gpu (device/open)]
    (let [p (reverse/vjp (:program (stage/stage #'example/step-plane {:dtype :float})))
          variants [[:ordered (pullback gpu p #{})] [:adaptive (pullback gpu p #{:reassociate})]]]
      (assert (some :domain (get-in (meta (second (second variants))) [:schedule :launches])))
      (prn (get-in (device/profile gpu) [:facts :name]) (device/cut gpu))
      (doseq [dims [[3 5 7] [8 64 64] [8 256 256] [64 128 128] [8 256 256]]]
        (compare-shape gpu variants dims)))))

(run)
