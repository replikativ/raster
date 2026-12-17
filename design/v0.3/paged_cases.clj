(ns paged-cases
  "One reusable recording per shape with changing page tables. Compares
  attention against a full-history FP64 softmax and every pool byte against
  the contents implied by the routes. Unrouted rows must remain NaN."
  (:require [clojure.test :refer [deftest is run-tests]]
            [d2.owner :as mem]
            [paged-device :as pd]
            [paged-pool :as pool]))

(def config {:layers 2 :d 5 :page-size 4 :physical-pages 12 :pages-per-sequence 4
             :shapes [{:batch 3 :rows 1} {:batch 1 :rows 6}]})
(def decode {:batch 3 :rows 1})
(def prefill {:batch 1 :rows 6})
(def d (:d config))
(def P (:page-size config))

(defn- component [l token which i]
  ;; Unit amplitude keeps softmax soft, so every history row matters.
  (float (Math/sin (+ (* l 11) (* token 7) (* which 3) i))))

(defn- qkv [{:keys [batch rows]} work]
  (let [out (float-array (* (:layers config) batch rows 3 d))]
    (doseq [l (range (:layers config)) [b w] (map-indexed vector work) :when w
            [j token] (map-indexed vector (:tokens w)) which (range 3) i (range d)]
      (aset out (+ (* (+ (* l batch rows) (* b rows) j) 3 d) (* which d) i) (component l token which i)))
    out))

(defn- reference [l tokens i]
  ;; Full-history double precision softmax, independent of pages.
  (let [prefix (subvec tokens 0 (inc i))
        scores (mapv (fn [t] (/ (reduce + (for [j (range d)]
                                            (* (component l (tokens i) 0 j) (component l t 1 j))))
                                (Math/sqrt d))) prefix)
        peak (apply max scores)
        weights (mapv #(Math/exp (- % peak)) scores)]
    (for [j (range d)]
      (/ (reduce + (map #(* %1 (component l %2 2 j)) weights prefix)) (reduce + weights)))))

(defn- expected-pools
  "Every routed slot holds its token's K or V. Everything else is NaN."
  [p]
  (let [n (* (:physical-pages config) P d)
        out (into {} (for [l (range (:layers config)) kind [:k :v]]
                       [(pd/root kind l) (float-array n Float/NaN)]))]
    (doseq [{:keys [pages tokens]} (vals (:routes @p))
            [t token] (map-indexed vector tokens)
            l (range (:layers config)) [kind which] [[:k 1] [:v 2]] i (range d)]
      (aset (out (pd/root kind l)) (+ (* d (+ (* P (pages (quot t P))) (rem t P))) i)
            (component l token which i)))
    out))

(defn- check-pools!
  "Test oracle only: downloads outside D2 while no work is outstanding."
  [{:keys [rt buffers]} p]
  (doseq [[id expected] (expected-pools p)]
    (let [actual ((:buffer->array rt) (buffers id))]
      (is (= (map #(Float/floatToRawIntBits %) expected) (map #(Float/floatToRawIntBits %) actual))
          (str "pool " id)))))

(defn- run!
  "Step, compare outputs of the active lanes, check the pools."
  [ctx p shape work]
  (let [before (mapv #(when % (count (pool/tokens p (:id %)))) work)
        {:keys [outputs copies descriptor]} (pool/step! p ctx shape work (qkv shape work))
        ys (pd/read-outputs! ctx shape outputs)
        rows (:rows shape)]
    (doseq [[b w] (map-indexed vector work) l (range (:layers config)) j (range rows)
            :let [row (vec (for [c (range d)] (aget (ys l) (+ (* d (+ (* b rows) j)) c))))]]
      (if w
        (let [want (reference l (pool/tokens p (:id w)) (+ (before b) j))]
          (is (< (reduce max (map #(abs (- %1 %2)) want row)) 1e-4) (str "lane " b " layer " l)))
        (is (every? zero? row))))
    (check-pools! ctx p)
    {:copies copies :descriptor descriptor}))

(defn- over-read!
  "Negative control, outside D2: extend one lane's length by a single row
  inside its tail page. The extra row is poisoned, so the output must be NaN."
  [{:keys [rt buffers recordings]} shape descriptor lane]
  (let [{:keys [graph]} (recordings [(:batch shape) (:rows shape)])
        bumped (update-in descriptor [:lengths lane] inc)
        packed (pd/pack config shape (update-vals bumped int-array))
        route (buffers [:route [(:batch shape) (:rows shape)]])]
    ((:array->buffer! rt) route packed)
    (let [e ((:submit-graph! rt) graph)]
      (try ((:await-event! rt) e) (finally ((:release-event! rt) e))))
    (let [y ((:buffer->array rt) (buffers [:y [(:batch shape) (:rows shape)] 0]))]
      (every? #(Float/isNaN (aget y (+ (* d lane) %))) (range d)))))

(defn- exercise! [ctx counts]
  (let [p (pool/make (:physical-pages config))
        owner (:owner ctx)]
    (check-pools! ctx p)
    ;; Prefill crosses a page boundary.
    (pool/allocate! p :a 100)
    (run! ctx p prefill [{:id :a :tokens [3 7 4 9 2 8]}])
    (is (= 2 (count (get-in @p [:routes :a :pages]))))
    ;; A short tile violates the recorded row count and leaves no reservation.
    (let [free (:free @p)]
      (is (thrown? clojure.lang.ExceptionInfo (pool/step! p ctx prefill [{:id :a :tokens [1 2]}] (qkv prefill [nil]))))
      (is (= free (:free @p)))
      (is (= [3 7 4 9 2 8] (pool/tokens p :a))))
    ;; Two lanes append into the shared partial page; one copy suffices.
    (pool/fork! p ctx :a :b)
    (is (= 1 (:copies (run! ctx p decode [{:id :a :tokens [5]} nil {:id :b :tokens [1]}]))))
    (is (not= (peek (get-in @p [:routes :a :pages])) (peek (get-in @p [:routes :b :pages]))))
    ;; Ambiguous completion: drained, rolled back and re-poisoned.
    (let [free (:free @p)
          bad (assoc-in ctx [:rt :await-event!] (fn [_] (throw (ex-info "Injected wait" {}))))]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Completion unknown"
                            (pool/step! p bad decode [nil {:id :b :tokens [6]} nil]
                                        (qkv decode [nil {:id :b :tokens [6]} nil]))))
      (is (= free (:free @p)))
      (is (= [3 7 4 9 2 8 1] (pool/tokens p :b)))
      (check-pools! ctx p))
    ;; A conflicting write reservation refuses the step before native work.
    (let [slot (* 4 d (+ (* P (peek (get-in @p [:routes :a :pages]))) (rem 7 P)))
          held (mem/reserve! owner [] [[(pd/root :v 1) [slot (+ slot (* 4 d))]]])
          submits (:submits @counts)]
      (is held)
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Conflicting"
                            (pool/step! p ctx decode [{:id :a :tokens [2]} nil nil]
                                        (qkv decode [{:id :a :tokens [2]} nil nil]))))
      (is (= submits (:submits @counts)))
      (is (mem/signal! owner held :reject)))
    ;; A missing read lease is refused before any upload.
    (is (thrown? clojure.lang.ExceptionInfo
                 (pd/invoke! ctx decode
                             [(:lane (pool/prepare! p ctx :b [6])) nil nil]
                             (qkv decode [nil {:id :b :tokens [6]} nil]) (constantly nil))))
    (pool/abort! p ctx {:fresh []} {})
    ;; Retry, fill the page, then cross into a new one.
    (let [{:keys [descriptor]} (run! ctx p decode [nil {:id :b :tokens [6]} {:id :a :tokens [2]}])]
      (is (= [3 7 4 9 2 8 1 6] (pool/tokens p :b)))
      ;; :a has 8 tokens, :b has 8; neither tail is partial, so use the next step.
      descriptor)
    (let [{:keys [descriptor]} (run! ctx p decode [{:id :b :tokens [4]} {:id :a :tokens [9]} nil])]
      (is (= 3 (count (get-in @p [:routes :b :pages]))))
      ;; Lane 0 holds :b with 9 tokens; the 10th row is poisoned.
      (is (over-read! ctx decode descriptor 0))
      ;; Rewrite the same descriptor to restore the y buffers' provenance.
      (check-pools! ctx p))
    ;; Dropping :a frees its private pages, and :b reuses one.
    (let [freed (set (pool/drop! p ctx :a))]
      (is (= 2 (count freed)))
      (check-pools! ctx p)
      (doseq [token [5 3 8 1]] (run! ctx p decode [nil nil {:id :b :tokens [token]}]))
      (is (some freed (get-in @p [:routes :b :pages]))))
    (is (= [3 7 4 9 2 8 1 6 4 5 3 8 1] (pool/tokens p :b)))
    ;; A route at full capacity is refused without consuming pages.
    (let [free (:free @p)]
      (is (thrown? clojure.lang.ExceptionInfo
                   (pool/step! p ctx prefill [{:id :b :tokens [1 2 3 4 5 6]}] (qkv prefill [nil]))))
      (is (= free (:free @p))))
    (pool/drop! p ctx :b)
    (is (empty? (:leases @owner)))
    ;; Reallocating a pool invalidates the recording.
    (is (mem/close! owner (pd/root :k 0)))
    (is (mem/reopen! owner (pd/root :k 0)))
    (pool/allocate! p :c 0)
    (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Invalid paged realization"
                          (pool/step! p ctx prefill [{:id :c :tokens [1 2 3 4 5 6]}]
                                      (qkv prefill [{:id :c :tokens [1 2 3 4 5 6]}]))))
    (is (= 2 (:records @counts)))
    (is (empty? (:ops @owner)))
    (doseq [id (keys (:buffers ctx))] (is (mem/close! owner id)))))

(deftest reusable-paged-recording
  (let [[runtime target] (case (first *command-line-args*)
                           "cuda" ['cuda-commands/runtime :cuda-c]
                           "opencl" ['opencl-commands/runtime :opencl-c])
        rt @(requiring-resolve runtime)
        counts (atom {:records 0 :submits 0})
        rt (-> rt
               (update :record-graph! (fn [f] (fn [& args] (swap! counts update :records inc) (apply f args))))
               (update :submit-graph! (fn [f] (fn [& args] (swap! counts update :submits inc) (apply f args)))))]
    (pd/with-pool rt target config #(exercise! % counts))
    (println "recordings" (:records @counts) "submissions" (:submits @counts))))

(try
  (let [{:keys [fail error]} (run-tests 'paged-cases)]
    (when (pos? (+ fail error)) (System/exit 1)))
  (finally (shutdown-agents)))
