(ns opencl-training
  "In-order OpenCL realization. Scalar FP32 accumulation over BF16 operands."
  (:require [checked-ad :refer [admit!]]
            [contraction-fixtures :as fixture]
            [joint-contraction :as c]
            [training-device :as device :refer [spec entry stage]]
            [raster.compiler.passes.workgroup :as tree]
            [raster.gpu.ocl-runtime :as ocl]))

(def ^:private runtime
  {:array->buffer! #'ocl/array->buffer!
   :await-event! #'ocl/await-event!
   :bind-kernel-call #'ocl/bind-kernel-call
   :buffer->array #'ocl/buffer->array
   :close-kernel-arena! #'ocl/close-kernel-arena!
   :destroy-graph! #'ocl/destroy-graph!
   :destroy-prepared! #'ocl/destroy-prepared!
   :free-buffer! #'ocl/free-buffer!
   :make-buffer #'ocl/make-buffer
   :make-kernel-arena! #'ocl/make-kernel-arena!
   :record-graph! #'ocl/record-graph!
   :register-kernel! #'ocl/register-kernel!
   :release-event! #'ocl/release-event!
   :submit-graph! #'ocl/submit-graph!
   :synchronize-async! #'ocl/synchronize-async!})

(defn- kernel [inputs output count-items args body]
  (let [{:keys [width groups]} (tree/limits-1d (ocl/selected-device-info))
        _ (admit! (and width (<= 1 count-items Integer/MAX_VALUE)) :launch)
        threads (min 64 width)
        blocks (quot (+ count-items threads -1) threads)
        name (entry)]
    (admit! (or (nil? groups) (<= blocks groups)) :launch)
    (stage :opencl-c name inputs output threads blocks
           (str "#pragma OPENCL FP_CONTRACT OFF
#ifndef __ENDIAN_LITTLE__
#error Expected little-endian BF16 storage
#endif
inline ushort bf(float x) {
  uint u = as_uint(x);
  if (isnan(x)) return (ushort)((u >> 16) | 64u);
  return (ushort)((u + 32767u + ((u >> 16) & 1u)) >> 16);
}
__kernel void " name "(" args ") {
  size_t idx = get_global_id(0);
  if (idx >= " count-items ") return;
  " body "
}"))))

(defn- contraction [graph lanes port output]
  (let [ir (cond-> (c/bind-batch (c/recover graph) lanes fixture/ports)
             (some? port) (c/pullback port :bf16))
        {[m n k] :shape [ta tb] :transpose ports :ports} (c/bf16-matrix ir)
        inputs (device/operands ir ports)
        index (fn [t axis width]
                (if t (str "i*" width "+" axis) (str axis "*" k "+i")))]
    (kernel inputs (spec output :float (* m n)) (* m n)
            "__global const ushort *a, __global const ushort *b, __global float *y"
            (str "int r = idx/" n ", c = idx%" n ";
  float acc = 0.0f;
  for (int i=0; i<" k "; ++i) {
    float x = as_float(((uint)a[" (index ta "r" m) "]) << 16);
    float z = as_float(((uint)b[" (index tb "c" n) "]) << 16);
    acc += x*z;
  }
  y[idx] = acc;"))))

(defn- pointwise [inputs {:keys [elements dtype] :as output} op rate]
  (let [count-items (if (= dtype :byte) (quot elements 2) elements)
        expression (case op
                     :round-bf16 "bf(a[idx])"
                     :residual-bf16 "bf(a[idx]-b[idx])"
                     :sgd (str "a[idx]-" rate "f*b[idx]"))]
    (kernel inputs output count-items
            (str "__global const float *a, "
                 (when (= 2 (count inputs)) "__global const float *b, ")
                 "__global " (if (= dtype :byte) "ushort" "float") " *y")
            (str "y[idx] = " expression ";"))))

(defn train! [m k n rate inputs steps checkpoints]
  (device/train! runtime {} (device/program m k n rate contraction pointwise)
                 m k n inputs steps checkpoints))
