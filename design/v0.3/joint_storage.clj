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

(defn device-planes [{:keys [stream-planes shared-streams]}]
  ;; The inherited OpenCL ABI has no unsigned word. Bind half and bfloat
  ;; storage as bytes, independent of native half arithmetic support.
  (vec (mapcat (fn [k planes]
                 (for [{:keys [role ctype bytes]} planes]
                   {:name (symbol (pointer k role)) :bytes bytes :shared? (contains? shared-streams k)
                    :dtype (case ctype "double" :double "float" :float ("int8_t" "uint16_t") :byte)}))
               (range) stream-planes)))

(defn parameters [k planes target]
  (apply str (for [{:keys [ctype role]} planes]
               (str (if (= target :opencl)
                      (str "__global const " (case ctype ("int8_t" "uint16_t") "char" ctype))
                      (str "const " ctype))
                    " *" (pointer k role) ","))))

(defn allocated-bytes
  "Count a shared allocation once and lane-major allocations per lane."
  [{:keys [stream-bytes shared-streams]} lanes]
  (ad/admit! (pos-int? lanes) :batch)
  (mapv (fn [k n] (if (shared-streams k) n (*' n lanes))) (range) stream-bytes))

(defn validate-transposes! [transposes shared streams encodings sizes lanes]
  ;; A fixed-size, single-plane stream can be a sequence of contiguous
  ;; [rows,cols] tiles. Physical order is [tile,col,row] within each tile.
  (ad/admit! (map? transposes) :transpose)
  (doseq [[k shape] transposes]
    (ad/admit! (and (nat-int? k) (< k (count sizes)) (or (shared k) lanes)
                    (= 1 (count (streams k)))
                    (not= :q8-signed-32 (encodings k))
                    (vector? shape) (= 2 (count shape)) (every? pos-int? shape)
                    (zero? (rem (*' (sizes k) (if (shared k) 1 lanes)) (reduce *' shape)))) :transpose)))

(defn- transpose-index [idx [rows cols]]
  (let [tile (* rows cols)]
    (str "((" idx "/" tile ")*" tile "+(" idx "%" cols ")*" rows "+(" idx "/" cols ")%" rows ")")))

(defn load-expr [target {:keys [stream-encodings shared-streams transposes reduction sizes]} k offset ix]
  (let [encoding (stream-encodings k)
        shared? (shared-streams k)
        pos (str "(" offset "+" ix ")")
        address (fn [idx]
                  (let [logical (str "((" idx ")" (when-not shared? "*n+lane") ")")
                        tile (transposes k)]
                    (cond
                      (nil? tile) logical
                      ;; Swapping the entire [element,lane] stream gives
                      ;; contiguous lane vectors without division or modulo.
                      (and (not shared?) (= tile [(sizes k) (:lanes reduction)]))
                      (str "(lane*" (sizes k) "+(" idx "))")
                      :else (transpose-index logical tile))))
        load-at (fn [role idx] (str (pointer k role) "[" (address idx) "]"))
        data (if (and (= target :opencl) (#{:f16 :bf16} encoding))
               (str "raster_word(" (pointer k :data) "," (address pos) ")")
               (load-at :data pos))]
    (case encoding
      :plain data
      :f16 (str "raster_f16(" data ")")
      :bf16 (str "raster_bf16(" data ")")
      :q8-signed-32 (str "((float)" (load-at :codes pos) "*" (load-at :scales (str pos "/32")) ")"))))

(defn emit-decoders! [target encodings]
  ;; Native-endian words. memcpy preserves bits without type punning. Each
  ;; nonzero subnormal is an exactly representable multiple of 2^-24.
  (let [used (set encodings)]
    (when (and (= target :c) (used :q8-signed-32)) (println "#include <stdint.h>"))
    (when (some used [:f16 :bf16])
      (if (= target :opencl)
        (println "typedef uint raster_uint;
typedef ushort raster_word_t;
static inline float raster_bits(uint u){return as_float(u);}
static inline ushort raster_word(__global const char *p, size_t i){
  return (ushort)((uchar)p[2*i] | ((uint)(uchar)p[2*i+1] << 8));
}")
        (println "#include <stdint.h>
typedef uint32_t raster_uint;
typedef uint16_t raster_word_t;
#include <string.h>
#include <float.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128, \"binary32 required\");
static inline float raster_bits(uint32_t u){
  float f; memcpy(&f, &u, sizeof f); return f;
}")))
    (when (used :bf16)
      (println "static inline float raster_bf16(raster_word_t h){
  return raster_bits((raster_uint)h << 16);
}"))
    (when (used :f16)
      (println "static inline float raster_f16(raster_word_t h){
  raster_uint s = ((raster_uint)h & 0x8000u) << 16;
  raster_uint e = (h >> 10) & 31u, m = h & 1023u;
  if(e == 0) return (s ? -0x1p-24f : 0x1p-24f) * (float)m;
  return raster_bits(s | ((e == 31u ? 255u : e + 112u) << 23) | (m << 13));
}"))))
