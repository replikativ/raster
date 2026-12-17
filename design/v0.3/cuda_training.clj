(ns cuda-training
  "Native CUDA transport experiment. One fixed-shape dense layer with
  half squared error, explicit BF16 round-to-nearest and FP32 SGD."
  (:require [clojure.java.io :as io] [clojure.string :as str]
            [checked-ad :refer [admit!]]
            [contraction-cuda :as cuda] [contraction-fixtures :as fixture]
            [training-device :as device :refer [spec entry stage]]
            [raster.gpu.cuda-runtime :as cu]))

(defn device []
  (let [{[major minor] :compute-capability :keys [warp-size max-workgroup-size
                                                  max-block-dimensions shared-local-memory
                                                  max-grid-dimensions]} (cu/execution-device-info)]
    {:sm (+ (* 10 major) minor) :warp-size warp-size :max-shared shared-local-memory
     :max-threads (min max-workgroup-size (first max-block-dimensions))
     :max-grid (first max-grid-dimensions)}))

(defn- contraction [graph n port output]
  (let [entry (entry)
        options (cond-> (fixture/request (device) n cuda/mma-policy) (some? port) (assoc :pull {:port port :seed-encoding :bf16}))
        {:keys [source schedule ir]} (cuda/compile-best graph options entry)
        {:keys [ports blocks threads shape]} schedule
        inputs (device/operands ir ports)
        [m n] shape]
    (stage :cuda-c entry inputs (spec output :float (* m n)) threads blocks
           (str (slurp (io/resource "mma.cuh")) source))))

(defn- pointwise [inputs {:keys [elements dtype] :as output} op rate]
  (let [entry (entry)
        expression (case op
                     :round-bf16 "bf(a[i])"
                     :residual-bf16 "bf(__fsub_rn(a[i],b[i]))"
                     :sgd (str "__fsub_rn(a[i],__fmul_rn(" rate "f,b[i]))"))
        n (if (= dtype :byte) (quot elements 2) elements)
        _ (admit! (and (<= 1 (count inputs) 2)
                       (every? #(and (= :float (:dtype %)) (= n (:elements %))) inputs)) :pointwise)
        args (mapv #(str "const float *" %) (take (count inputs) ["a" "b"]))
        signature (str/join "," (conj args (if (= dtype :byte) "unsigned short *y" "float *y")))]
    (stage :cuda-c entry inputs output 128 (quot (+ n 127) 128)
           (str "__device__ __forceinline__ unsigned short bf(float x){
 unsigned short y; asm(\"cvt.rn.bf16.f32 %0, %1;\" : \"=h\"(y) : \"f\"(x)); return y;
}
extern \"C\" __global__ void " entry "(" signature "){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<" n ") y[i]=" expression ";
}"))))

(defn program [m k n rate]
  (device/program m k n rate contraction pointwise))

(def ^:private runtime
  {:array->buffer! #'cu/array->buffer!
   :await-event! #'cu/await-event!
   :bind-kernel-call #'cu/bind-kernel-call
   :buffer->array #'cu/buffer->array
   :close-kernel-arena! #'cu/close-kernel-arena!
   :destroy-graph! #'cu/destroy-graph!
   :destroy-prepared! #'cu/destroy-prepared!
   :free-buffer! #'cu/free-buffer!
   :make-buffer #'cu/make-buffer
   :make-kernel-arena! #'cu/make-kernel-arena!
   :record-graph! #'cu/record-graph!
   :register-kernel! #'cu/register-kernel!
   :release-event! #'cu/release-event!
   :submit-graph! #'cu/submit-graph!
   :synchronize-async! #'cu/synchronize-async!})

(defn train!
  "Synchronous fixed-batch probe. Return selected post-update snapshots.
  :current and :target are FP32, :x is little-endian BF16 byte storage.
  :replay-ns measures submission and the enclosing reserve-to-publish interval."
  ([m k n rate inputs steps checkpoints] (train! m k n rate inputs steps checkpoints :ordered))
  ([m k n rate inputs steps checkpoints mode]
   (device/train! runtime {:mode mode} (program m k n rate) m k n inputs steps checkpoints)))
