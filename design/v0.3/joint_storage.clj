(ns joint-storage
  "Physical input streams for the array experiment. A codec changes loads,
  never the arithmetic of the logical graph. Widths are per lane."
  (:require [checked-ad :as ad]))

(defn planes
  "Physical planes of one logical stream, in ABI order. Q8 training rows
  use signed codes and one FP32 scale per 32 columns."
  [dtype encoding n]
  (let [plane (fn [role type elements width]
                {:role role :ctype type :elements elements :bytes (*' elements width)})]
    (case [dtype encoding]
      [:double :plain] [(plane :data "double" n 8)]
      [:float :plain] [(plane :data "float" n 4)]
      ([:float :f16] [:float :bf16]) [(plane :data "uint16_t" n 2)]
      [:float :q8-signed-32]
      (do (ad/admit! (zero? (rem n 32)) :block-alignment)
          [(plane :codes "int8_t" n 1) (plane :scales "float" (quot n 32) 4)])
      (ad/admit! false :input-encoding))))

(defn stream-bytes [planes] (reduce +' (map :bytes planes)))

(defn input-layout
  "Keep ordinary inputs together. Give each encoded input its own allocation
  so a frozen row can survive independently of activations and other rows."
  [{:keys [inputs widths]} input-ids encodings]
  (ad/admit! (and (map? encodings) (= (count inputs) (count input-ids))
                  (= (count inputs) (count (set input-ids)))
                  (every? (set input-ids) (keys encodings))) :input-encoding)
  (let [ports (mapv (fn [id slot] [(get encodings id :plain) [slot (widths slot)]])
                    input-ids inputs)
        plain (mapv second (filter #(= :plain (first %)) ports))
        encoded (remove #(= :plain (first %)) ports)
        groups (into (if (seq plain) [[:plain plain]] [])
                     (map (fn [[encoding port]] [encoding [port]])) encoded)]
    {:streams (mapv second groups) :stream-encodings (mapv first groups)}))

(defn- pointer [k role] (str "a" k (when (= :scales role) "_scales")))

(defn parameters [k planes target]
  (apply str (for [{:keys [ctype role]} planes]
               (str (when (= target :opencl) "__global ") "const " ctype " *" (pointer k role) ","))))

(defn load-expr [encoding k offset ix]
  (let [pos (str "(" offset "+" ix ")")
        load-at (fn [role idx] (str (pointer k role) "[(" idx ")*n+lane]"))
        data (load-at :data pos)]
    (case encoding
      :plain data
      :f16 (str "raster_f16(" data ")")
      :bf16 (str "raster_bf16(" data ")")
      :q8-signed-32 (str "((float)" (load-at :codes pos) "*" (load-at :scales (str pos "/32")) ")"))))

(defn emit-decoders! [encodings]
  ;; Native-endian words. memcpy preserves bits without type punning. Each
  ;; nonzero subnormal is an exactly representable multiple of 2^-24.
  (let [used (set encodings)]
    (when (used :q8-signed-32) (println "#include <stdint.h>"))
    (when (some used [:f16 :bf16])
      (println "#include <stdint.h>
#include <string.h>
#include <float.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128, \"binary32 required\");
static inline float raster_bits(uint32_t u){
  float f; memcpy(&f, &u, sizeof f); return f;
}"))
    (when (used :bf16)
      (println "static inline float raster_bf16(uint16_t h){
  return raster_bits((uint32_t)h << 16);
}"))
    (when (used :f16)
      (println "static inline float raster_f16(uint16_t h){
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 31u, m = h & 1023u;
  if(e == 0) return (s ? -0x1p-24f : 0x1p-24f) * (float)m;
  return raster_bits(s | ((e == 31u ? 255u : e + 112u) << 23) | (m << 13));
}"))))
