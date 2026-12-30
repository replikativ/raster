(ns raster.gpu.device-scope-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.reverse-test :as recurrence]
            [raster.compiler.passes.scope :as scope]
            [raster.compiler.passes.scope-test :as fixture]
            [raster.gpu.cuda-provider :as cuda]
            [raster.gpu.device :as d]))

(def cut {:width 8 :limit 4})
(def opts {:permissions #{}})
(defn- error [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))
(defn- in-use [gpu] (get-in (d/measure-memory gpu (constantly nil)) [:end :in-use]))

(defn- chain [n]
  {:inputs '[a] :outputs [n 'a n]
   :calls (mapv (fn [i] [[(inc i)] :double [(if (zero? i) 'a i)]]) (range n))})

(defn- instrumented []
  (let [events (atom []) fail (atom nil) n (atom 0)
        event (fn [k & args]
                (swap! events conj (into [k] args))
                (when (and @fail (@fail k))
                  (throw (ex-info "Injected" {:step k}))))
        provider {:target :cuda-c
                  :compile (fn [_ _] (event :compile) :module)
                  :unload #(event :unload %)
                  :allocate (fn [bytes] (event :allocate bytes) (* 4096 (swap! n inc)))
                  :free #(event :free %)
                  :upload (fn [p _] (event :upload p))
                  :download (fn [p _] (event :download p))
                  :launch (fn [_ batch] (event :launch batch))
                  :wait #(event :wait) :close #(event :close)}]
    {:provider provider :events events :fail fail}))

(deftest preflight-and-reuse
  (let [{:keys [provider events]} (instrumented)]
    (with-open [gpu (d/open provider cut)]
      (let [p {:double (fixture/twice 64)}
            load #(d/load-scope gpu (assoc p :unused (:double p)) (chain 8) (assoc opts :max-extra-bytes %))
            ;; workspace, two alternating destinations and one exported array
            needed (+ 256 (* 3 512))]
        (is (= {:declined :live-budget :required needed} (load (dec needed))))
        (is (empty? @events))
        (let [run (load needed)
              a (d/put gpu (double-array 64))
              short (d/put gpu (double-array 63))]
          (is (= needed (:extra-bytes (meta run))))
          (is (= 1 (count (filter #{[:compile]} @events))))
          (reset! events [])
          (is (= :size (:reason (error #(run short)))))
          (is (= :arity (:reason (error #(run a a)))))
          (is (= :argument (:reason (error #(run 1.0)))))
          (is (empty? @events))
          (doseq [k (range 2)]
            (reset! events [])
            (let [{:keys [result peak start]} (d/measure-memory gpu #(run a))
                  launches (keep (fn [[op batch]] (when (= op :launch) (second (first batch)))) @events)
                  ;; Input and output pointers precede the extent.
                  addresses (mapv #(mapv second (take 2 %)) launches)]
              (is (= needed (- (:in-use peak) (:in-use start))))
              (is (= (if (zero? k) 4 0) (count (filter #(= :allocate (first %)) @events))))
              (is (= 8 (count launches)))
              (is (= (mapv last (butlast addresses)) (mapv first (rest addresses))))
              (is (= 2 (count (distinct (map last (butlast addresses))))))
              (is (not-any? #(#{:download :upload} (first %)) @events))
              (doseq [x result] (is (d/release! x)))))
          (is (d/release! short))
          (is (d/release! a))
          (is (= :released (:reason (error #(run a)))))
          (is (zero? (in-use gpu))))))))

(deftest scoped-failures
  (doseq [step [:launch :wait]]
    (let [{:keys [provider fail]} (instrumented)
          count-step (atom 0)]
      (with-open [gpu (d/open provider cut)]
        (let [run (d/load-scope gpu {:double (fixture/twice 64)} (chain 8) opts)
              x (d/put gpu (double-array 64))]
          (reset! fail #(and (= step %) (= 3 (swap! count-step inc))))
          (is (some? (:op (error #(run x)))))
          (reset! fail nil)
          (is (d/release! x))
          ;; The third batch may still use its input, workspace and result.
          ;; Earlier successful calls hold no leases and later calls never ran.
          (is (= (+ 256 512 512) (in-use gpu)))
          (let [a (d/put gpu (double-array 64)) ys (run a)]
            (run! d/release! (conj ys a))
            (is (= (+ 256 512 512) (in-use gpu))))))))
  (let [{:keys [provider events fail]} (instrumented)
        compile-count (atom 0)]
    (with-open [gpu (d/open provider cut)]
      (let [p (fixture/twice 64)
            tree '{:inputs [x] :calls [[[a] :a [x]] [[b] :b [a]]] :outputs [b]}]
        (reset! fail #(and (= :compile %) (= 2 (swap! compile-count inc))))
        (is (= :compile (:step (error #(d/load-scope gpu {:a p :b p} tree opts)))))
        (is (= [:compile :compile :unload] (mapv first @events)))))))

(defn- release-all [xs]
  (doseq [a xs :when (not (number? a))] (is (d/release! a))))

(defn- fetch [xs]
  (mapv #(if (number? %) % (vec (d/fetch %))) xs))

(defn- resident-ad! [gpu p args seeds]
  (let [joint (reverse/vjp p)
        other (mapv #(if (number? %) (- %) (mapv - %)) seeds)
        pull #(ir/interpret joint (into args %))
        expected (into (pull seeds) (drop (count (last p)) (pull other)))]
    (doseq [{:keys [programs scope]} (scope/pullbacks p {} 2 true)]
      (let [run (d/load-scope gpu programs scope opts)
            back (d/load gpu (:backward programs) opts)
            upload #(if (number? %) % (d/put gpu (double-array %)))
            inputs (mapv upload (concat args seeds other))
            {:keys [result peak start]} (d/measure-memory gpu #(apply run inputs))
            values (take (count expected) result)
            captures (drop (count expected) result)]
        (is (= (:extra-bytes (meta run)) (- (:in-use peak) (:in-use start))))
        (release-all inputs)
        (is (= expected (fetch values)))
        (release-all values)
        ;; The environment is still callable after releasing all originals.
        (let [seed (mapv upload seeds)
              grads (apply back (concat captures seed))]
          (is (= (drop (count (last p)) (pull seeds)) (fetch grads)))
          (release-all (concat grads captures seed)))
        (is (zero? (in-use gpu)))))))

(defn- resident-adjoint! [gpu]
  (doseq [{:keys [programs tree args expected]} (fixture/adjoint-examples)]
    (let [xs (mapv #(d/put gpu (double-array %)) args)
          solve (fn [n]
                  (let [run (d/load-scope gpu programs (tree n) opts)
                        {:keys [result peak start]} (d/measure-memory gpu #(apply run xs))
                        extra (- (:in-use peak) (:in-use start))
                        [grad] (fetch result)]
                    (is (= (:extra-bytes (meta run)) extra))
                    (is (= 2 (count grad)))
                    ;; Eight steps only approximate the diagonal solve.
                    (is (every? #(< (abs %) (if (= n 64) 1e-14 0.02)) (map - grad expected)))
                    (release-all result)
                    (is (= (:in-use start) (in-use gpu)))
                    extra))]
      (is (= (solve 8) (solve 64)))
      (release-all xs)
      (is (zero? (in-use gpu))))))

(deftest resident-cuda
  (when-let [provider (try (cuda/open) (catch clojure.lang.ExceptionInfo e
                                        (println "CUDA unavailable" (ex-message e)) nil))]
    (with-open [gpu (d/open provider cut)]
      (resident-adjoint! gpu)
      (doseq [n [0 1 64]]
        (let [run (d/load-scope gpu {:double (fixture/twice n)} (chain 8) opts)
              xs (vec (range n))
              input (d/put gpu (double-array xs))
              [a b c] (run input)]
          (release-all [input a])
          (is (= [(mapv double xs) (mapv #(* 256.0 %) xs)] (fetch [b c])))
          (release-all [b c])
          (is (zero? (in-use gpu)))))
      (let [p (recurrence/recurrence 4 :left)
            args [[0.5 -0.25 0.75 1.0] 0.5 [0.0 0.0 0.0 0.0]]
            seeds [1.0 -0.5 [0.5 1.0 1.5 2.0] 2.0]
            derivative (reverse/vjp p)]
        (resident-ad! gpu p args seeds)
        (resident-ad! gpu derivative (into args seeds) (ir/interpret derivative (into args seeds)))))))

(deftest cleanup-continues-after-unload-failure
  (let [{:keys [provider]} (instrumented)
        n (atom 0) unloaded (atom [])
        provider (assoc provider
                        :compile (fn [_ _] (let [k (swap! n inc)]
                                             (if (= k 3) (throw (ex-info "compile" {})) k)))
                        :unload (fn [m] (swap! unloaded conj m)
                                  (when (= m 1) (throw (ex-info "unload" {})))))
        p (fixture/twice 2)
        tree '{:inputs [x] :calls [[[a] :a [x]] [[b] :b [a]] [[c] :c [b]]] :outputs [c]}]
    (with-open [gpu (d/open provider cut)]
      (let [e (try (d/load-scope gpu {:a p :b p :c p} tree opts) nil
                   (catch clojure.lang.ExceptionInfo e e))]
        (is (= "compile" (ex-message e)))
        (is (= ["unload"] (mapv ex-message (.getSuppressed ^Throwable e))))))
    (is (= [1 2] @unloaded))))

(deftest partial-allocation-and-scalar-download
  (let [{:keys [provider events fail]} (instrumented)]
    (with-open [gpu (d/open provider cut)]
      (let [x (d/put gpu (double-array 64))
            run (d/load-scope gpu {:double (fixture/twice 64)} (chain 8) opts)
            attempts (atom 0)]
        (reset! fail #(and (= :allocate %) (>= (swap! attempts inc) 3)))
        (is (= :allocate (:step (error #(run x)))))
        (is (not-any? #(= :launch (first %)) @events))
        (is (= 512 (in-use gpu)))
        (is (d/release! x))
        (is (zero? (in-use gpu))))))
  (let [{:keys [provider fail]} (instrumented)]
    (with-open [gpu (d/open provider cut)]
      (let [p (recurrence/recurrence 4 :left)
            run (d/load-scope gpu {:f p}
                              '{:inputs [x s] :calls [[[a b c d] :f [x s x]]
                                                     [[e f g h] :f [c b x]]] :outputs [g]} opts)
            x (d/put gpu (double-array 4))
            downloads (atom 0)]
        ;; A scalar copy in the second call fails after publishing its
        ;; fresh arrays. Only the workspace read may still be in flight.
        (reset! fail #(and (= :download %) (= 3 (swap! downloads inc))))
        (is (some? (:op (error #(run x 0.25)))))
        (is (d/release! x))
        (is (= 256 (in-use gpu)))))))

(defn- recording-provider []
  (let [{:keys [fail events] :as ctx} (instrumented)
        serial (atom 0)
        step (fn [k & xs]
               (swap! events conj (into [k] xs))
               (when (and @fail (@fail k)) (throw (ex-info "Injected" {:step k}))))]
    (update ctx :provider assoc
            :launch-joined (fn [_ batch] (step :joined batch))
            :record (fn [_ batch] (step :record batch) (swap! serial inc))
            :replay #(step :replay %)
            :destroy-recording #(step :destroy %))))

(defn- launches [events]
  (filterv #{:joined :launch :wait :record :replay :destroy} (map first @events)))

(def scale-program
  (axes/program
   [] '[x t] '{x [2] t [] y [2]}
   '[[e [y] (map {:axes [[i 2]]} [[x [i]] [t []]]
                 (lambda [a b] (region [] [(raster.numeric/* a b)])))]] '[y]))

(def scale-tree '{:inputs [x t] :calls [[[a] :scale [x t]] [[b] :scale [a t]]] :outputs [a b]})

(deftest replay-key-and-capabilities
  (let [{:keys [provider events]} (recording-provider)]
    (with-open [gpu (d/open provider cut)]
      (let [run (d/load-scope gpu {:scale scale-program} scale-tree opts)
            a (d/put gpu (double-array 2)) b (d/put gpu (double-array 2))
            call (fn [x t] (reset! events []) (release-all (run x t)) (launches events))]
        (is (= [:joined :wait] (call a 0.0)))
        (is (= [:record :replay :wait] (call a 0.0)))
        (is (= [:replay :wait] (call a 0.0)))
        (is (= [:joined :wait] (call a -0.0)))
        (is (= [:record :replay :wait] (call a -0.0)))
        (is (= [:destroy :joined :wait] (call b -0.0)))
        (is (= [:record :replay :wait] (call b -0.0)))
        (is (= [:replay :wait] (call a -0.0)))
        (is (= [:replay :wait] (call b -0.0)))
        (is (= [:destroy :joined :wait] (call a 0.0)))
        (is (d/release! b))
        (reset! events [])
        (is (= :released (:reason (error #(run b -0.0)))))
        (is (empty? @events))
        (release-all [a]))))
  (let [{:keys [provider events]} (recording-provider)]
    (with-open [gpu (d/open (assoc provider :graph-supported? (constantly false)) cut)]
      (let [load #(d/load-scope gpu {:double (fixture/twice 4)} (chain 2) (assoc opts :submission-mode %))
            f (load :auto) a (d/put gpu (double-array 4))]
        (is (= :submission (:declined (load :graph))))
        (dotimes [_ 3] (release-all (f a)))
        (is (= [:joined :wait :joined :wait :joined :wait] (launches events)))
        (release-all [a])))))

(deftest recording-failure-boundaries
  (doseq [step [:record :replay :wait]]
    (let [{:keys [provider events fail]} (recording-provider)]
      (with-open [gpu (d/open provider cut)]
        (let [run (d/load-scope gpu {:double (fixture/twice 8)} (chain 3) (assoc opts :submission-mode :graph))
              x (d/put gpu (double-array 8))]
          (reset! fail #{step})
          (let [e (error #(run x))]
            (if (= step :record)
              (do (is (= :record (:step e)))
                  (is (= [:record] (launches events)))
                  (is (= 256 (in-use gpu))))
              (do (is (some? (:op e)))
                  (is (= (if (= step :replay) [:record :replay] [:record :replay :wait]) (launches events)))
                  (is (= (+ 256 (:extra-bytes (meta run))) (in-use gpu))))))
          (reset! fail nil)
          (release-all (run x))
          (is (= 2 (count (filter #{:record} (launches events)))))
          (release-all [x])
          (reset! events [])))
      (is (= (if (= step :record) [:wait :destroy] [:wait :destroy :destroy]) (launches events)))
      (is (< (.indexOf (mapv first @events) :destroy) (.indexOf (mapv first @events) :free))))))

(def scalar-tree
  '{:inputs [x c] :calls [[[a b v d] :f [x c x]] [[h i j k] :f [v b x]]] :outputs [j]})

(deftest scalar-boundary
  (let [{:keys [provider events fail]} (recording-provider)]
    (with-open [gpu (d/open provider cut)]
      (let [p (recurrence/recurrence 4 :left)
            load #(d/load-scope gpu {:f p} %1 (merge opts %2))
            f (load scalar-tree {})
            x (d/put gpu (double-array 4))]
        (is (= :auto (:submission-mode (meta f))))
        (reset! events [])
        (dotimes [_ 3] (release-all (f x 0.25)))
        (is (= [:joined :wait :record :replay :wait :replay :wait] (launches events)))
        (is (not-any? #(= :download (first %)) @events))
        (let [tree (assoc scalar-tree :outputs '[a h h c j])
              g (load tree {:submission-mode :graph})
              ordered (load tree {:submission-mode :ordered})
              limit (:extra-bytes (meta ordered))]
          (is (< limit (:extra-bytes (meta g))))
          (is (= :ordered (:submission-mode (meta (load tree {:max-extra-bytes limit})))))
          (is (= :live-budget (:declined (load tree {:max-extra-bytes (dec limit)}))))
          (reset! events [])
          (release-all (g x 0.25))
          (is (= [:wait :download :download]
                 (filterv #{:wait :download} (map first @events))))
          (reset! fail #{:download})
          (is (:op (error #(g x 0.25))))
          (reset! fail nil))
        (release-all [x])
        ;; Only the failed transfer's source is quarantined.
        (is (= 256 (in-use gpu)))))))

(deftest width-fallback-before-submission
  (let [{:keys [provider events]} (recording-provider)
        p (axes/program [] '[t] '{t [] u []}
                        '[[e [u] (map {:axes []} [[t []]] (lambda [a] (region [] [(raster.numeric/+ a a)])))]] '[u])
        ;; Refuse the second module of each joined group. The ordered
        ;; retry can compile after both staged modules are unloaded.
        attempts (atom 0)
        compile (fn [_ names]
                  (if (#{2 4} (swap! attempts inc))
                    {:widths (zipmap names (repeat 4))}
                    :module))]
    (with-open [gpu (d/open (assoc provider :compile compile) cut)]
      (let [load #(d/load-scope gpu {:twice p :scale scale-program}
                                '{:inputs [x t] :calls [[[u] :twice [t]] [[y] :scale [x u]]] :outputs [y]}
                                (assoc opts :submission-mode %))]
        (is (= :width (:declined (load :graph))))
        (is (= :ordered (:submission-mode (meta (load :auto)))))
        (is (= 6 @attempts))
        (is (= 4 (count (filter #(= :unload (first %)) @events))))
        (is (empty? (launches events)))))))

(deftest native-replay
  (when-let [provider (try (cuda/open) (catch clojure.lang.ExceptionInfo _ nil))]
    (let [calls (atom [])
          counted (reduce (fn [p op] (assoc p op (fn [& args] (swap! calls conj op) (apply (provider op) args))))
                          provider [:record :replay :wait :launch :launch-joined :upload :download])]
      (with-open [gpu (d/open counted cut)]
        (when ((:graph-supported? provider))
          (let [{:keys [programs tree args expected]} (second (fixture/adjoint-examples))
                inputs (mapv #(d/put gpu (double-array %)) args)]
            (doseq [mode [:ordered :joined :graph]
                    :let [f (d/load-scope gpu programs (tree 8) (assoc opts :submission-mode mode))]
                    i (range 2)]
              (reset! calls [])
              (let [out (apply f inputs)]
                (is (= (case mode
                         :ordered (vec (mapcat identity (repeat 17 [:launch :wait])))
                         :joined [:launch-joined :wait]
                         :graph (if (zero? i) [:record :replay :wait] [:replay :wait])) @calls))
                (is (= [expected] (fetch out)))
                (release-all out)))
            (release-all inputs))
          (let [f (d/load-scope gpu {:scale scale-program} scale-tree (assoc opts :submission-mode :graph))]
            (doseq [t [2.0 2.0 -0.0 3.0] :let [x (d/put gpu (double-array [1.0 -2.0])) [a b] (f x t)]]
              (is (= (mapv #(Double/doubleToRawLongBits (* % t)) [1.0 -2.0])
                     (mapv #(Double/doubleToRawLongBits %) (d/fetch a))))
              (is (= [(* t t) (* -2.0 t t)] (vec (d/fetch b))))
              (release-all [a b x]))))))))

(deftest evict-before-physical-free
  (let [{:keys [provider events fail]} (recording-provider)]
    (with-open [gpu (d/open provider cut)]
      (let [run (d/load-scope gpu {:double (fixture/twice 8)} (chain 3) (assoc opts :submission-mode :graph))
            x (d/put gpu (double-array 8))
            y (d/put gpu (double-array 8))
            attempts (atom 0)]
        (release-all (run x))
        (release-all (run y))
        (reset! events [])
        (reset! fail #(and (= :allocate %) (= 1 (swap! attempts inc))))
        ;; A larger request must evict cached free buffers and retry.
        (let [a (d/put gpu (double-array 256))
              actions (mapv first @events)]
          (is (< -1 (.lastIndexOf actions :destroy) (.indexOf actions :free)))
          (release-all (run x))
          (is (= [:destroy :destroy :record :replay :wait] (launches events)))
          (release-all [x y a]))))))

(deftest failed-drain-keeps-executable
  (let [{:keys [provider events fail]} (recording-provider)
        gpu (d/open provider cut)
        run (d/load-scope gpu {:double (fixture/twice 8)} (chain 3) (assoc opts :submission-mode :graph))
        x (d/put gpu (double-array 8))]
    (reset! fail #{:wait})
    (is (:op (error #(run x))))
    (reset! events [])
    (is (= :wait (:step (error #(.close gpu)))))
    (is (= [[:wait] [:close]] @events))))

(defn- fp32-double [n]
  (axes/program [] '[x] {'x [:float [n]] 'y [:float [n]]}
                [['e '[y] (list 'map {:axes [['i n]]} '[[x [i]]]
                                '(lambda [a] (region [] [(raster.numeric/+ a a)])))]] '[y]))

(deftest encoded-input-admission
  (let [{:keys [provider events]} (recording-provider)
        bf {:kind :bf16}
        program (fixture/twice 4)
        ;; Untrusted metadata on a raw IR fact must never select an ABI.
        spoof (list* (first program) (assoc-in (second program) [:values 'x :storage] :long) (drop 2 program))]
    (with-open [gpu (d/open provider cut)]
      (let [plain (d/load gpu spoof opts)
            run (d/load-scope gpu {:double (fp32-double 4)} (chain 2) {:input-storage {'a bf}})
            wrong (d/put gpu (long-array 4))
            same-size (d/put-encoded gpu {:kind :scaled-int8 :block 4} (byte-array 8))
            short (d/put-encoded gpu bf (byte-array 6))
            a (d/put-encoded gpu bf (byte-array 8))]
        (is (= :argument (:reason (error #(plain wrong)))))
        (is (= :argument (:reason (error #(run same-size)))))
        (is (= :size (:reason (error #(run short)))))
        (is (= :input-storage (:reason (error #(d/put-encoded gpu bf (byte-array 3))))))
        (is (= :input-storage (:declined (error #(d/put-encoded gpu (java.util.HashMap. bf) (byte-array 8))))))
        (is (empty? (launches events)))
        (let [[y borrowed again] (run a)]
          (is (d/release! a))
          (is (= :released (:reason (error #(run a)))))
          (is (= 8 (alength ^bytes (d/fetch borrowed))))
          (release-all [borrowed y again short same-size wrong])
          (is (zero? (in-use gpu))))))))

(deftest encoded-input-cuda
  (when-let [provider (try (cuda/open) (catch clojure.lang.ExceptionInfo _ nil))]
    (with-open [gpu (d/open provider cut)]
      (doseq [[format bytes expected]
              [[{:kind :bf16} [0 -128 -128 63 0 -64 -128 127] [-0.0 1.0 -2.0 ##Inf]]
               ;; Two records, with scales 0.5 and -2, including -128.
               [{:kind :scaled-int8 :block 2} [0 0 0 63 -128 127 0 0 0 -64 -1 1] [-64.0 63.5 2.0 -2.0]]]
              :let [x (d/put-encoded gpu format (byte-array bytes))
                    bits #(mapv (fn [v] (Float/floatToRawIntBits (unchecked-float v))) %)]]
        (doseq [mode [:ordered :joined :auto]
                :let [f (d/load-scope gpu {:double (fp32-double 4)} (chain 2)
                                      {:input-storage {'a format} :submission-mode mode})]
                _ (range 3)]
          (let [[y z duplicate] (f x)]
            (is (= (bits (map #(* 4.0 %) expected)) (bits (d/fetch y)) (bits (d/fetch duplicate))))
            (is (= bytes (vec (d/fetch z))))
            (release-all [y z duplicate])))
        (release-all [x])))))
