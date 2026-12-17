(ns opencl-commands
  (:require [raster.gpu.ocl-runtime :as ocl]))

(def runtime
  {:array->buffer! #'ocl/array->buffer!
   :await-event! #'ocl/await-event!
   :bind-kernel-call #'ocl/bind-kernel-call
   :buffer->array #'ocl/buffer->array
   :close-kernel-arena! #'ocl/close-kernel-arena!
   :destroy-graph! #'ocl/destroy-graph!
   :destroy-prepared! #'ocl/destroy-prepared!
   :download-range! #'ocl/download-range!
   :free-buffer! #'ocl/free-buffer!
   :make-buffer #'ocl/make-buffer
   :make-kernel-arena! #'ocl/make-kernel-arena!
   :record-graph! #'ocl/record-graph!
   :register-kernel! #'ocl/register-kernel!
   :release-event! #'ocl/release-event!
   :submit-graph! #'ocl/submit-graph!
   :synchronize-async! #'ocl/synchronize-async!
   :upload-range! #'ocl/upload-range!})
