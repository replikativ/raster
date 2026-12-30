(ns gemma-training
  "Gated MLPs, changed minibatches and an optimizer on one device.
  See check-gemma-training. No checkpoint is fetched from the network."
  (:require [gemma-checkpoint :as checkpoint]
            [gated-adapter :as model]
            [raster.gpu.cuda-provider :as cuda]
            [raster.gpu.device :as d])
  (:import [java.nio ByteBuffer ByteOrder]
           [java.util Arrays Random]))

(def bf {:kind :bf16})
(def scaled {:kind :scaled-int8 :block 32})

(defn- pack [storage {:keys [^shorts w in]}]
  (if (= storage bf)
    (let [b (byte-array (* 2 (alength w)))]
      (.put (.asShortBuffer (.order (ByteBuffer/wrap b) ByteOrder/LITTLE_ENDIAN)) w)
      b)
    (GemmaOracle/quantize w in)))

(defn- params [layers] (vec (mapcat (juxt :a :b) layers)))

(defn- state [layers optimizer]
  (let [ps (params layers)
        zeros #(mapv (fn [^floats a] (float-array (alength a))) ps)]
    (into ps (concat (or (:m optimizer) (zeros)) (or (:v optimizer) (zeros))
                     [(or (:powers optimizer) (float-array [1 1]))]))))

(defn- error
  "Max absolute error divided by the reference infinity norm."
  [^floats expected ^floats actual]
  (assert (= (alength expected) (alength actual)))
  (loop [i 0 peak 0.0 err 0.0]
    (if (= i (alength expected))
      (/ err (max 1e-12 peak))
      (let [a (double (aget expected i)) b (double (aget actual i))]
        (assert (and (Double/isFinite a) (Double/isFinite b)))
        (recur (inc i) (max peak (abs a)) (max err (abs (- a b))))))))

(defn- release [xs] (run! d/release! (remove number? xs)))
(defn- readback [xs] (mapv #(if (number? %) % (d/fetch %)) xs))
(defn- same! [xs ys]
  (assert (= (count xs) (count ys)))
  (doseq [[a b] (map vector xs ys)]
    (assert (Arrays/equals ^floats a ^floats b))
    (assert (Double/isFinite (error a b)))))

(defn- observe [f args]
  (let [out (apply f args)]
    (try (readback out) (finally (release out)))))

(defn- batches [batch width]
  (let [rng (Random. 704)
        sample #(float-array (repeatedly (* batch width) (fn [] (* % (.nextGaussian rng)))))]
    (mapv (fn [_] [(sample 0.2) (sample 0.1)]) (range 2))))

(defn- check-derivative [layers [x t] y [loss dx & gradients]]
  (let [{:keys [grads] :as expected} (checkpoint/reference layers x t)
        errors (mapv error (into [(:y expected) (:dx expected)] grads) (into [y dx] gradients))
        loss-error (/ (abs (- loss (:loss expected))) (max (:loss expected) 1e-12))]
    (prn :relative-errors :loss loss-error :y-dx-and-factor-gradients errors)
    (assert (and (= (+ 2 (* 2 (count layers))) (count errors)) (< loss-error 1e-4) (every? #(< % 1e-4) errors)))
    (apply state (checkpoint/step layers nil grads))))

(defn- track [provider stats]
  (reduce (fn [m k] (assoc m k (fn [& args]
                                 (vswap! stats update k (fnil inc 0))
                                 (apply (provider k) args))))
          provider [:record :replay :launch-joined :upload :download]))

(defn- trajectory [step! f first-result stats]
  (loop [i 1 current first-result times []]
    (when (= 5 i) (vreset! stats {}))
    (if (= i 16)
      (do (prn :mode (:submission-mode (meta f)) :median-ms (nth (sort times) 5) :events @stats)
          current)
      (let [t (System/nanoTime)
            out (step! f i current)]
        (release current)
        (recur (inc i) out (cond-> times (>= i 5) (conj (/ (- (System/nanoTime) t) 1e6))))))))

(defn- run [gpu storage layers batch stats]
  (let [packed (mapv #(pack storage %) layers)
        base (mapv #(d/put-encoded gpu storage %) packed)
        put #(mapv (partial d/put gpu) %)
        feed (batches batch (:in (first layers)))
        data (mapv put feed)
        seed (float (/ 0.5 batch))
        initial (put (state layers nil))
        {:keys [programs step diagnostic predict weights]} (model/training batch layers)
        load (fn [tree mode]
               (let [f (d/load-scope gpu programs tree
                                     {:input-storage (zipmap weights (repeat storage))
                                      :permissions #{:target-functions} :submission-mode mode})]
                 (when-not (fn? f) (throw (ex-info "Could not load training graph" f)))
                 f))
        pred (load predict :joined)
        grad (load diagnostic :joined)
        ordered (load step :ordered)
        train (load step :auto)
        args (into (first data) (concat base (take (* 2 (count layers)) initial)))
        y (first (observe pred (into [(first args)] (subvec args 2))))
        actual (observe grad (conj args seed))
        reference (check-derivative
                   (if (= storage bf) layers
                       (mapv #(assoc %1 :w (GemmaOracle/decode %2 (:in %1))) layers packed))
                   (first feed) y actual)
        step! (fn [f i state] (apply f (into (conj (data (mod i 2)) seed) (concat base state))))
        {:keys [result peak start]} (d/measure-memory gpu #(step! train 0 initial))
        expected (observe ordered (into (conj (data 0) seed) (concat base initial)))
        first-state (readback result)
        errors (mapv error reference first-state)
        extra (- (:in-use peak) (:in-use start))]
    (prn :max-adam-error (apply max errors))
    (assert (= (count initial) (count reference) (count first-state)))
    (assert (every? #(< % 0.001) errors))
    (same! expected first-state)
    (assert (= extra (:extra-bytes (meta train))))
    (prn :depth (quot (count layers) 3) :storage storage :batch batch :kernels (count (get-in (meta train) [:graph :commands]))
         :base-bytes (reduce + (map #(alength ^bytes %) packed)) :extra extra :peak (:in-use peak))
    (release initial)
    (let [final (trajectory step! train result stats)
          _ (assert (not-any? @stats [:upload :download]))
          _ (when (= :auto (:submission-mode (meta train)))
              (assert (= {:replay 11} @stats)))
          continued (observe train (into (conj (data 0) seed) (concat base final)))
          saved (readback final)
          _ (release final)
          baseline (trajectory step! ordered (put expected) stats)]
      (same! saved (readback baseline))
      (release baseline)
      (doseq [[old updated] (map vector (params layers) saved)]
        (assert (not (Arrays/equals ^floats old ^floats updated))))
      (let [restored (put saved)]
        (same! continued (observe ordered (into (conj (data 0) seed) (concat base restored))))
        (release restored)))
    (doseq [[b x] (map vector packed base)]
      (assert (Arrays/equals ^bytes b ^bytes (d/fetch x))))
    (release (concat base (mapcat identity data)))
    (assert (zero? (get-in (d/measure-memory gpu (constantly nil)) [:end :in-use])))
    y))

(defn probe [layers batch storage]
  (let [stats (volatile! {})]
    (with-open [gpu (d/open (track (cuda/open) stats) {:width 128 :limit 64})]
      (run gpu storage layers batch stats))))

(defn- synthetic [seed]
  (let [rng (Random. seed)
        numbers #(float-array (repeatedly % (fn [] (* 0.05 (.nextGaussian rng)))))
        layer (fn [in out]
                {:in in :out out :rank 4 :scale 0.5
                 :a (numbers (* 4 in)) :b (numbers (* 4 out))
                 :w (short-array (map #(unchecked-short (bit-shift-right (Float/floatToRawIntBits %) 16))
                                      (numbers (* in out))))})]
    [(layer 32 64) (layer 32 64) (layer 64 32)]))

(defn -main [& [base adapter-dir]]
  (let [load #(if base (checkpoint/load-mlp base adapter-dir %) (synthetic %))
        layers (load 0)
        y (probe layers 2 bf)
        q (probe layers 2 scaled)]
    (prn :relative-output-change-from-quantization (error y q))
    (probe (into layers (load 1)) 2 bf)
    (println "Gemma training checks passed")))
