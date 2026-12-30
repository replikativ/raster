(ns gemma-checkpoint
  "Load one text MLP from a single-shard Gemma 4 checkpoint and a matching
  PEFT adapter. The caller is responsible for pairing these immutable files.
  Compile GemmaOracle.java onto the classpath before loading this namespace."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [pretrained.safetensors.mapped :as mapped])
  (:import GemmaOracle$Projection
           [java.lang.foreign Arena MemorySegment ValueLayout]
           [java.nio ByteOrder]))

(defn- adapter-options [dir]
  (let [config (json/read-str (slurp (io/file dir "adapter_config.json")) :key-fn keyword)
        {:keys [peft_type r lora_alpha bias lora_dropout]} config]
    (when-not (and (= "LORA" peft_type) (pos-int? r) (number? lora_alpha)
                   (Float/isFinite (float (/ lora_alpha r)))
                   (= "none" bias) (zero? (or lora_dropout 0))
                   (not-any? config [:fan_in_fan_out :lora_bias :use_dora :use_rslora :use_qalora
                                     :use_bdlora :alora_invocation_tokens :layer_replication])
                   (every? empty? (map config [:rank_pattern :alpha_pattern :modules_to_save])))
      (throw (ex-info "Expected a standard additive LoRA adapter with uniform rank and alpha" {})))
    {:rank r :scale (float (/ lora_alpha r))}))

(defn- projection [rank scale [w a b]]
  (let [[out in] (:shape w)]
    (when-not (and (= ["BF16" "F32" "F32"] (mapv :dtype [w a b]))
                   (= [out in] (:shape w)) (pos-int? out) (pos-int? in)
                   (= [rank in] (:shape a)) (= [out rank] (:shape b))
                   (every? #(<= (reduce *' (:shape %)) Integer/MAX_VALUE) [w a b]))
      (throw (ex-info "Incompatible Gemma projection" {:name (:name w) :shapes (mapv :shape [w a b])})))
    {:w w :a a :b b :in in :out out :rank rank :scale scale}))

(defn- copy-plane [{:keys [dtype segment]}]
  (case dtype
    "BF16" (.toArray ^MemorySegment segment (.withOrder ValueLayout/JAVA_SHORT_UNALIGNED ByteOrder/LITTLE_ENDIAN))
    "F32" (.toArray ^MemorySegment segment (.withOrder ValueLayout/JAVA_FLOAT_UNALIGNED ByteOrder/LITTLE_ENDIAN))))

(defn load-mlp
  "Return [gate up down]. Each W[out,in] is short[] of raw BF16 bits.
  Each A[rank,in] and B[out,rank] is float[]. No mapping escapes."
  ([base-file adapter-dir] (load-mlp base-file adapter-dir 0))
  ([base-file adapter-dir layer]
   (when-not (nat-int? layer) (throw (ex-info "Invalid layer" {:layer layer})))
   (with-open [arena (Arena/ofConfined)]
     (let [{:keys [rank scale]} (adapter-options adapter-dir)
           names (mapv (fn [op]
                         (let [path (str ".layers." layer ".mlp." op "_proj")
                               prefix (str "base_model.model.model" path)]
                           [(str "model.language_model" path ".weight")
                            (str prefix ".lora_A.weight")
                            (str prefix ".lora_B.weight")]))
                       ["gate" "up" "down"])
           base (mapped/map-tensors arena (str base-file) (map first names))
           adapter (mapped/map-tensors arena (str (io/file adapter-dir "adapter_model.safetensors"))
                                       (mapcat rest names))
           [gate up down :as layers] (mapv #(projection rank scale (mapv (merge base adapter) %)) names)]
       (when-not (and (= (:in gate) (:in up) (:out down)) (= (:out gate) (:out up) (:in down)))
         (throw (ex-info "Incompatible Gemma MLP projections" {})))
       (mapv #(-> % (update :w copy-plane) (update :a copy-plane) (update :b copy-plane)) layers)))))

(defn reference
  "FP32 GELU MLP stack in flat [gate up down ...] order.
  W can also be a decoded float[] for a quantized reference.
  Loss is sum of squared errors. Gradients use loss / (2 * batch)."
  [layers x target]
  (let [projection (fn [{:keys [w a b in out rank scale]}]
                     (GemmaOracle$Projection. w a b in out rank scale))
        result (GemmaOracle/reference (into-array GemmaOracle$Projection (map projection layers)) x target)]
    {:y (.y result) :dx (.dx result) :grads (vec (.grads result)) :loss (.loss result)}))

(defn step
  "Advance all adapters [Ag Bg Au Bu Ad Bd ...] and return [layers state].
  Use nil initial state. The result shares frozen matrices with its input."
  [layers state grads]
  (let [params (mapv aclone (mapcat (juxt :a :b) layers))
        moments #(if state (mapv aclone (state %)) (mapv (fn [p] (float-array (alength ^floats p))) params))
        m (moments :m)
        v (moments :v)
        [p q] (or (:powers state) [1 1])
        p (float (* (float 0.9) p))
        q (float (* (float 0.99) q))]
    (when-not (and (seq layers) (zero? (mod (count layers) 3))
                   (= (count params) (count grads) (count m) (count v)))
      (throw (ex-info "Expected six parameters, gradients and moment pairs per MLP" {})))
    (doseq [[x a b g] (map vector params m v grads)]
      (GemmaOracle/adam x a b g (float (- 1 p)) (float (- 1 q))))
    [(mapv (fn [layer [a b]] (assoc layer :a a :b b)) layers (partition 2 params))
     {:m m :v v :powers (float-array [p q])}]))
