(ns raster.compiler.ir.input-storage
  "Physical representations for immutable FP32 inputs. All byte records
  are little endian. Shape and indexing stay in logical elements.")

(defn record-size
  "Return [elements bytes] per indivisible storage record. A scaled
  record holds one binary32 scale followed by signed byte coefficients."
  [{:keys [kind block] :as storage}]
  (cond
    (and (map? storage) (= storage {:kind :bf16})) [1 2]
    (and (map? storage) (= kind :scaled-int8) (= #{:kind :block} (set (keys storage)))
         (pos-int? block) (<= block (- Integer/MAX_VALUE 4))) [block (+ 4 block)]
    :else (throw (ex-info "Unsupported input storage" {:declined :input-storage :storage storage}))))

(defn byte-count [storage {:keys [dtype shape] :as fact}]
  (let [[n bytes] (record-size storage)]
    (when-not (and (= :float dtype) (seq shape) (every? nat-int? shape)
                   (zero? (mod (peek shape) n)))
      (throw (ex-info "Expected complete records in each FP32 row"
                      {:declined :input-storage :storage storage :value fact})))
    (*' bytes (quot (reduce *' shape) n))))
