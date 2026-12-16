(ns cuda-ad
  "Fresh-process transport experiment. Uses the inherited normalized AD fixture."
  (:require [raster.ad.normalized-device-test :as fixture]
            [raster.compiler.equation-first :as eq]
            [raster.compiler.passes.parallel.typed-soac-fusion :as fusion]
            [raster.compiler.ir.kernel-call :as call]
            [raster.compiler.ir.soac-dialect :as soac]
            [raster.gpu.cuda-runtime :as cu]
            [raster.gpu.runtime-root :as root]))

(defn ensure! [ok data]
  (when-not ok (throw (ex-info "Unexpected CUDA AD result or interface" data))))

(defn kernel [program]
  (let [{:keys [kernels stats]} (eq/compile-typed program {:target :cuda:0
                                                          :schedule {:precision :f32-scalar}})]
    (ensure! (and (= 1 (count kernels)) (= :cuda-c (:target (first kernels))))
             {:stats stats})
    (first kernels)))

(defmacro holding [[id acquire release] & body]
  `(let [~id ~acquire] (try ~@body (finally (~release ~id)))))

(defn bind-call [artifact buffers n]
  (cu/bind-kernel-call
   (call/make artifact (conj buffers {:type :long :value n}))))

(defn check! [buffer expected phase]
  (let [actual (vec (cu/buffer->array buffer))]
    (ensure! (= (mapv float expected) actual) {:phase phase})))

(defn- expect-busy! [graph]
  ;; Even a physically finished launch still owns the replay slot until
  ;; the event is retired. Clean up a surprise success before reporting it.
  (let [second-token (try (cu/submit-graph! graph)
                          (catch clojure.lang.ExceptionInfo e
                            (when-not (= :submission-still-owned (:reason (ex-data e)))
                              (throw e))))]
    (when second-token
      (cu/release-event! second-token)
      (throw (ex-info "Replayed an owned submission" {})))))

(defn- checked-replay! [graph]
  (let [token (cu/submit-graph! graph)]
    (try
      (expect-busy! graph)
      (cu/await-event! token)
      (expect-busy! graph)
      (finally (cu/release-event! token)))))

(defn exercise! [f b n [x tape y seed dx]]
  (holding [forward (bind-call f [x tape y] n) cu/destroy-prepared!]
    (holding [backward (bind-call b [seed tape dx] n) cu/destroy-prepared!]
      (holding [p (cu/record-graph! [forward]) cu/destroy-graph!]
        (holding [vjp (cu/record-graph! [backward]) cu/destroy-graph!]
          (doseq [offset [-12 7]]
            (let [xs (range offset (+ offset n))]
              (cu/array->buffer! x (float-array xs))
              (cu/replay-graph! p)
              ;; Force a new version on device. The VJP must still see the old x.
              (cu/array->buffer! x (float-array n 99.0))
              (doseq [s [0.5 -2.0]]
                (cu/array->buffer! seed (float-array n s))
                (checked-replay! vjp)
                (check! dx (map #(* 2 % s) xs) :vjp))
              (check! y (map #(* % %) xs) :primal))))))))

(defn with-buffers [n k run]
  (if (zero? k) (run [])
      (holding [buf (cu/make-buffer n :float) cu/free-buffer!]
        (with-buffers n (dec k) #(run (conj % buf))))))

(defn joint-map [owner]
  ;; Closed test fixture. Residual #2 is the unmodified lane input. Remove
  ;; that output under the joint invocation's immutable input contract.
  (let [p (:primal owner) t (:transpose owner)
        [[eq id outs [op attrs arrays captures lam]]] (soac/equations p)
        [y saved] outs
        {:keys [parameters locals body-results]} (soac/lambda-parts lam)
        _ (ensure! (and (= 1 (count (soac/equations p))) (= op 'map)
                        (= '[x] arrays) (empty? captures) (= 1 (count parameters))
                        (= 2 (count outs) (count body-results))
                        (= (second body-results) (first parameters))
                        (= (assoc (get-in (soac/facts p) [:values 'x]) :ownership :owned)
                           (get-in (soac/facts p) [:values saved])
                           (get-in (soac/facts t) [:values saved])))
                   {:outputs outs})
        b (soac/remap-values t {saved 'x})
        pf (soac/facts p) bf (soac/facts b)
        simple (list eq id [y] (list op attrs arrays captures
                                    (soac/lambda-form parameters
                                      (soac/emit-locals locals)
                                      [(first body-results)])))]
    (soac/make (soac/default-program-facts
                {:inputs (vec (distinct (concat (:inputs pf) (:inputs bf))))
                 :values (dissoc (merge (:values bf) (:values pf)) saved)
                 :equations (merge (:equations pf) (:equations bf))})
               (into [simple] (soac/equations b)) (into [y] (soac/outputs b)))))

(defn exercise-joint! [a n seed-id grad-id [x seed y dx]]
  ;; The physical argument order is owned by the emitted ABI.
  (let [by-id {'x x seed-id seed 'y y grad-id dx}
        buffers (mapv (comp by-id :name) (butlast (:abi a)))]
    (holding [prepared (bind-call a buffers n) cu/destroy-prepared!]
      (holding [both (cu/record-graph! [prepared]) cu/destroy-graph!]
        (doseq [offset [-12 7] s [0.5 -2.0]]
          (let [xs (range offset (+ offset n))]
            (cu/array->buffer! x (float-array xs))
            (cu/array->buffer! seed (float-array n s))
            (checked-replay! both)
            (check! y (map #(* % %) xs) :joint-primal)
            (check! dx (map #(* 2 % s) xs) :joint-gradient)))))))

(defn probe! [n]
  (let [owner (#'fixture/canonical-owner '(raster.numeric/* element element))
        f (kernel (:primal owner)) b (kernel (:transpose owner))
        abi #(mapv (juxt :kind :dtype) (:abi %))
        names #(mapv :name (:abi %))
        residual (second (names f))
        [joint stats] (fusion/fusion-fixpoint (joint-map owner))
        _ (ensure! (= 1 (:horizontal stats)) {:fusion stats})
        a (kernel joint)
        seed-id (first (names b))
        grad-id (nth (names b) 2)]
    (ensure! (and (= [[:input :float] [:input :float] [:output :float] [:output :float] [:scalar :long]] (abi a))
                  (= #{'x seed-id} (set (take 2 (names a))))
                  (= #{'y grad-id} (set (take 2 (drop 2 (names a))))))
             {:joint (names a) :backward (names b)})
    (ensure! (and (= [[:input :float] [:output :float] [:output :float] [:scalar :long]] (abi f))
                  (= [[:input :float] [:input :float] [:output :float] [:scalar :long]] (abi b))
                  (= 'x (first (names f))) (= 'y (nth (names f) 2))
                  (= residual (second (names b))) (not= residual 'y))
             {:forward (names f) :backward (names b)})
    (holding [arena (cu/make-kernel-arena!) cu/close-kernel-arena!]
      (doseq [k [f b a]] (cu/register-kernel! (:kernel-name k) k arena))
      (with-buffers n 5 #(exercise! f b n %))
      (with-buffers n 4 #(exercise-joint! a n seed-id grad-id %)))
    (let [leases (root/lease-count cu/state)]
      (ensure! (zero? leases) {:leases leases})
      (prn {:n n :forward 2 :transpose 4 :residual-bytes (* 4 n) :fusion stats :joint-runs 4 :joint-residual-bytes 0 :child-leases leases}))))

(try (probe! 513) (finally (shutdown-agents)))
