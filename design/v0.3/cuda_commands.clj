(ns cuda-commands
  (:require [raster.gpu.cuda-runtime :as cu]))

(def runtime
  {:array->buffer! #'cu/array->buffer!
   :await-event! #'cu/await-event!
   :bind-kernel-call #'cu/bind-kernel-call
   :buffer->array #'cu/buffer->array
   :close-kernel-arena! #'cu/close-kernel-arena!
   :destroy-graph! #'cu/destroy-graph!
   :destroy-prepared! #'cu/destroy-prepared!
   :download-range! #'cu/download-range!
   :free-buffer! #'cu/free-buffer!
   :make-buffer #'cu/make-buffer
   :make-kernel-arena! #'cu/make-kernel-arena!
   :record-graph! #'cu/record-graph!
   :register-kernel! #'cu/register-kernel!
   :release-event! #'cu/release-event!
   :submit-graph! #'cu/submit-graph!
   :synchronize-async! #'cu/synchronize-async!
   :upload-range! #'cu/upload-range!})
