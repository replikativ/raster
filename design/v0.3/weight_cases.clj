(ns weight-cases
  "Small inherited-stack witnesses, with no model or network dependency."
  (:require [clojure.data.json :as json]
            [clojure.test :refer [deftest is run-tests]]
            [pretrained.safetensors :as st]
            [raster.numeric :as n]
            [raster.types.float16 :as half]
            [raster.quant.ggml :as ggml]
            [raster.quant.pack :as pack]
            [raster.quant.train :as train]
            [raster.compiler.backend.cpu.quant :as cpu]
            [raster.quant.ggml-test] [raster.quant.pack-test] [raster.quant.train-test])
  (:import [java.nio ByteBuffer ByteOrder]
           [java.nio.file Files]
           [java.nio.charset StandardCharsets]))

(defn- bits [xs] (mapv #(Float/floatToRawIntBits %) xs))

(deftest half-storage-and-promotion
  (let [x (half/float16 1.5)]
    (is (= 3.0 (half/float16->float (n/+ x x))))
    (is (= Float (class (n/+ x (float 1.5)))))
    (is (= Double (class (n/* x 2.0))))
    (is (= 2.5 (half/float16->float (n/+ x 1)))))
  ;; Keep all half encodings including subnormals. NaN payload preservation
  ;; through arithmetic is outside this storage round-trip contract.
  (is (every? (fn [i]
                (let [h (half/->Float16 (unchecked-short i))
                      x (half/float16->float h)]
                  (if (Float/isNaN x)
                    (and (= 0x7c00 (bit-and 0x7c00 i)) (pos? (bit-and 0x03ff i)))
                    (= i (bit-and 0xffff (.bits (half/float16 x)))))))
              (range 65536))))

(deftest checkpoint-dtypes
  ;; The same bit pattern 0x3c00 means 1.0 in F16 and 0.0078125 in BF16.
  (let [header (json/write-str {"half" {:dtype "F16" :shape [3] :data_offsets [0 6]}
                                "brain" {:dtype "BF16" :shape [3] :data_offsets [6 12]}
                                "single" {:dtype "F32" :shape [1] :data_offsets [12 16]}})
        padded (str header (apply str (repeat (mod (- (count header)) 8) " ")))
        raw (.getBytes padded StandardCharsets/UTF_8)
        buf (doto (ByteBuffer/allocate (+ 24 (alength raw)))
              (.order ByteOrder/LITTLE_ENDIAN) (.putLong (alength raw)) (.put raw))
        file (java.io.File/createTempFile "raster-weights-" ".safetensors")]
    (try
      (doseq [v [0x3c00 0x8000 1 0x3c00 0x8000 0x3f80]]
        (.putShort buf (unchecked-short v)))
      (.putFloat buf (float -2.5))
      (Files/write (.toPath file) (.array buf) (make-array java.nio.file.OpenOption 0))
      (let [path (.getAbsolutePath file)
            eager (st/load-safetensors path)
            lazy-file (st/load-safetensors-lazy path)]
        (doseq [[id dtype expected] [["half" "F16" [1.0 -0.0 (Math/scalb (double 1.0) (int -24))]]
                                     ["brain" "BF16" [0.0078125 -0.0 1.0]]
                                     ["single" "F32" [-2.5]]]
                tensor [(eager id) (st/read-tensor lazy-file id)]]
          (is (= [dtype [(count expected)] (bits expected)]
                 [(:dtype tensor) (:shape tensor) (bits (:data tensor))]))))
      (finally (.delete file)))))

(deftest q8-representations
  (let [w (float-array (take 64 (cycle [1.0 -0.5 0.25 -0.25 0.0])))
        canonical (ggml/quantize :q8_0 w 32 2)
        offset (cpu/quantize-weight w cpu/q8-0)
        {:keys [wp ws]} (pack/quantize-one-q8 w 32 2 "weights")
        {:keys [codes scales]} (train/q8-quantize w 2 32)
        unpack (fn [i] (unchecked-byte (unsigned-bit-shift-right
                                         (aget ^ints wp (quot i 4)) (* 8 (mod i 4)))))]
    (is (= 68 (alength canonical)))
    (is (= [64 2] [(alength ^bytes (:wq offset)) (alength ^floats (:ws offset))]))
    (is (= [16 2] [(alength ^ints wp) (alength ^floats ws)]))
    (is (= (bits ws) (bits scales)))
    (is (= (vec codes) (mapv unpack (range 64))))
    (is (not= (vec codes) (vec (:wq offset))))))

(let [{:keys [fail error]} (run-tests 'weight-cases 'raster.quant.ggml-test
                                      'raster.quant.pack-test 'raster.quant.train-test)]
  (shutdown-agents)
  (System/exit (+ fail error)))
