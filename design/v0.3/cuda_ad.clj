(ns cuda-ad
  "Fresh-process transport experiment. Uses the inherited normalized AD fixture."
  (:require [raster.ad.normalized-device-test :as fixture]
            [raster.compiler.equation-first :as eq]
            [raster.compiler.passes.parallel.typed-soac-fusion :as fusion]
            [raster.compiler.ir.kernel-call :as call]
            [raster.compiler.ir.soac-dialect :as soac]
            [raster.gpu.cuda-runtime :as cu]
            [raster.gpu.runtime-root :as root]))

(load-file "design/v0.3/d2/owner.clj")
(require '[d2.owner :as memory])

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

(defn- transfer! [o reads writes f]
  (or (memory/invoke! o reads writes (constantly nil) (fn [_] (f)) (constantly :success))
      (throw (ex-info "Transfer refused" {:writes writes}))))

(defn- launch! [o reads writes graph]
  (or (memory/invoke!
       o reads writes (constantly graph) cu/submit-graph!
       (fn [token]
         (try
           (expect-busy! graph)
           (cu/await-event! token)
           (expect-busy! graph)
           :success
           (finally (cu/release-event! token)))))
      (throw (ex-info "Launch refused" {:writes writes}))))

(defn- upload! [o buf span xs]
  (first (transfer! o [] [[buf span]] #(cu/array->buffer! buf xs))))

(defn- release! [o t]
  (ensure! (memory/release! o t) {:phase :release}))

(defn- split-runs! [o n [x tape y seed dx] p vjp]
  (let [span [0 (* 4 n)]]
    (doseq [offset [-12 7]]
      (let [xs (range offset (+ offset n))
            input (upload! o x span (float-array xs))
            [saved result] (launch! o [input] [[tape span] [y span]] p)]
        (release! o input)
        ;; An attempted overwrite of a retained residual must never reach CUDA.
        (ensure! (nil? (memory/invoke! o [] [[tape span]]
                                       #(throw (ex-info "Reached driver" {})) identity identity))
                 {:phase :overlap})
        (release! o (upload! o x span (float-array n 99.0)))
        (doseq [s [0.5 -2.0]]
          (let [dy (upload! o seed span (float-array n s))
                [gradient] (launch! o [dy saved] [[dx span]] vjp)]
            (transfer! o [gradient] [] #(check! dx (map (fn [a] (* 2 a s)) xs) :vjp))
            (release! o gradient)
            (release! o dy)))
        (transfer! o [result] [] #(check! y (map (fn [a] (* a a)) xs) :primal))
        (release! o result)
        (release! o saved)))))

(defn- with-owner [n buffers run]
  ;; These root buffers are distinct. A general binder must resolve
  ;; subviews to their allocation ID and absolute byte range first.
  (let [o (memory/owner (zipmap buffers (repeat (* 4 n))))
        pins (mapv #(memory/retain! o % [0 0]) buffers)]
    (run o)
    (doseq [pin pins] (release! o pin))
    (doseq [buf buffers] (ensure! (memory/close! o buf) {:phase :close}))))

(defn exercise! [o f b n [x tape y seed dx :as buffers]]
  (holding [forward (bind-call f [x tape y] n) cu/destroy-prepared!]
    (holding [backward (bind-call b [seed tape dx] n) cu/destroy-prepared!]
      (holding [p (cu/record-graph! [forward]) cu/destroy-graph!]
        (holding [vjp (cu/record-graph! [backward]) cu/destroy-graph!]
          (split-runs! o n buffers p vjp))))))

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

(defn exercise-joint! [o a n seed-id grad-id [x seed y dx]]
  ;; The physical argument order is owned by the emitted ABI.
  (let [by-id {'x x seed-id seed 'y y grad-id dx}
        buffers (mapv (comp by-id :name) (butlast (:abi a)))]
    (holding [prepared (bind-call a buffers n) cu/destroy-prepared!]
      (holding [both (cu/record-graph! [prepared]) cu/destroy-graph!]
        (doseq [offset [-12 7] s [0.5 -2.0]]
          (let [xs (range offset (+ offset n))
                span [0 (* 4 n)]
                input (upload! o x span (float-array xs))
                dy (upload! o seed span (float-array n s))
                [result gradient] (launch! o [input dy] [[y span] [dx span]] both)]
            (transfer! o [result] [] #(check! y (map (fn [a] (* a a)) xs) :joint-primal))
            (transfer! o [gradient] [] #(check! dx (map (fn [a] (* 2 a s)) xs) :joint-gradient))
            (doseq [t [input dy result gradient]] (release! o t))))))))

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
      (with-buffers n 5 (fn [bufs] (with-owner n bufs #(exercise! % f b n bufs))))
      (with-buffers n 4 (fn [bufs] (with-owner n bufs #(exercise-joint! % a n seed-id grad-id bufs)))))
    (let [leases (root/lease-count cu/state)]
      (ensure! (zero? leases) {:leases leases})
      (prn {:n n :forward 2 :transpose 4 :residual-bytes (* 4 n) :fusion stats :joint-runs 4 :joint-residual-bytes 0 :child-leases leases}))))

(try (probe! 513) (finally (shutdown-agents)))
