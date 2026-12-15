;; Run in a fresh process. 0.2 refuses teardown of an ever-live runtime root.
;; Exercise the existing transport below Compiled. No public fallback is installed.
(ns raster.cuda-handoff
  (:require [raster.compiler.public-hinted-array-test :as fixture]
            [raster.compiler.equation-first :as equation]
            [raster.compiler.ir.kernel-call :as call]
            [raster.gpu.cuda-runtime :as cu]
            [raster.gpu.runtime-root :as root]))

(defmacro ^:private with-resource [[name acquire release] & body]
  `(let [~name ~acquire]
     (try ~@body (finally (~release ~name)))))

(defn- run-pair [artifact n x tmp]
  (let [bind (fn [in out]
               (cu/bind-kernel-call
                (call/make artifact [in out {:type :float :value (float 0.5)}
                                     {:type :long :value n}])))]
    (with-resource [a (bind x tmp) cu/destroy-prepared!]
      (with-resource [b (bind tmp x) cu/destroy-prepared!]
        (with-resource [graph (cu/record-graph! [a b]) cu/destroy-graph!]
          (doseq [offset [-12 7]]
            (let [xs (float-array (range offset (+ offset n)))
                  expected (mapv #(float (/ % 64.0)) xs)]
              (cu/array->buffer! x xs)
              (dotimes [_ 3] (cu/replay-graph! graph))
              (when-not (= expected (vec (cu/buffer->array x)))
                (throw (ex-info "Wrong resident result" {:n n :offset offset}))))))))))

(defn -main []
  (let [compiled (equation/compile #'fixture/scale-hinted-array! {:target :cuda:0 :dtype :float})
        [artifact] (:kernels compiled)
        n 513]
    (when-not (and (= :none (get-in compiled [:stats :fallback]))
                   (= 1 (count (:kernels compiled)))
                   (= [:input :output :scalar :scalar] (mapv :kind (:abi artifact))))
      (throw (ex-info "Fixture lowering changed" {:stats (:stats compiled)})))
    (prn (cu/execution-device-info))
    (with-resource [arena (cu/make-kernel-arena!) cu/close-kernel-arena!]
      (cu/register-kernel! (:kernel-name artifact) artifact arena)
      (with-resource [x (cu/make-buffer n :float) cu/free-buffer!]
        (with-resource [tmp (cu/make-buffer n :float) cu/free-buffer!]
          (run-pair artifact n x tmp))))
    (let [leases (root/lease-count cu/state)]
      (when-not (zero? leases)
        (throw (ex-info "Child leases left after cleanup" {:leases leases})))
      (prn {:elements n :inputs 2 :replays-per-input 3 :launches-per-replay 2
            :root-leases leases}))))
