(ns raster.gpu.device-test
  "Programs on a CUDA device against the interpreter of their schedule, bit for
  bit, and what a call admits. A mathematical function is the target's: the
  interpreter takes its values from the device. Without a device these do not
  run. What a call does when a step of it fails, or beside another thread, is
  tested on a provider that computes nothing and writes down what it is asked."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.carriers-test :as carriers]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.positions-test :as positions]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.schedule-test :as st]
            [raster.compiler.training-step-test :as training]
            [raster.gpu.cuda-provider :as cuda]
            [raster.gpu.trajectory :as traj]
            [raster.gpu.device :as device]))

(def ^:private provider
  (delay (try (cuda/open) (catch clojure.lang.ExceptionInfo e (println "no CUDA device:" (ex-message e)) nil))))

(defn- on-device
  "Call f with a device of the cut, if there is one."
  [cut f]
  (when @provider
    ;; The context of the provider serves every test.
    (with-open [gpu (device/open (assoc @provider :close (fn [])) cut)] (f gpu))))

(def ^:private program @#'ft/program)
(def ^:private over @#'ft/over)
(def ^:private fold @#'ft/fold)

(defn- call
  "The outputs of f for interpreter arguments, as `ir/interpret` gives them."
  [gpu f p args]
  (let [given (mapv #(if (number? %) % (device/put gpu %)) (lt/native p args))
        y (apply f given)
        ys (if (= 1 (count (peek (vec p)))) [y] y)
        host (mapv #(if (number? %) % (vec (device/fetch %))) ys)]
    (doseq [a (concat given ys) :when (not (number? a))] (device/release! a))
    host))

(defn- load! [gpu p permissions]
  (let [f (device/load gpu p {:permissions permissions})] (when-not (fn? f) (throw (ex-info "declined" f))) f))

(defn- algebra [gpu] (st/library-algebra #(load! gpu % schedule/default-permissions)))

(defn- agrees! [gpu cut label p permissions argument-lists]
  (let [p (st/returning p) f (load! gpu p permissions) s (:schedule (meta f)) algebra (algebra gpu)]
    (doseq [args argument-lists]
      (is (= (lt/bits (schedule/interpret s args cut algebra)) (lt/bits (call gpu f p args)))
          (pr-str label permissions args)))
    f))

(deftest random-programs
  (let [cut {:width 8 :limit 3}]
    (on-device cut
      (fn [gpu]
        (dotimes [seed 40]
          (doseq [p (st/random-programs seed) permissions st/permission-sets]
            (agrees! gpu cut seed p permissions
                     (for [k [0 1 7 61] adversarial? [false true]] (lt/arguments p k adversarial?)))))))))

(deftest what-the-random-programs-do-not-reach
  (let [cut {:width 5 :limit 2}]
    (on-device cut
      (fn [gpu]
        (doseq [[label p] st/special-programs permissions st/permission-sets]
          (agrees! gpu cut label p permissions
                   (for [k [0 1 4 23] adversarial? [false true]] (lt/arguments p k adversarial?))))))))

(deftest special-values
  (on-device {:width 8 :limit 2} (fn [gpu] (is (= [] (st/special-values (algebra gpu)))))))

(deftest more-than-one-carrier
  (let [cut {:width 4 :limit 2}]
    (on-device cut
      (fn [gpu]
        (doseq [n [1 3 30] permissions st/permission-sets
                :let [x (mapv #(float (- (* 0.1 (mod (* 5 %) 13)) 0.7)) (range n))
                      ;; Products that round to a subnormal, to a zero and to infinity in float.
                      y (mapv #(* (- 0.3 (mod % 3)) ([1.0 1e-41 1e-60 1e300] (mod % 4))) (range n))]]
          (agrees! gpu cut :mixed (carriers/mixed n) permissions [[x y 1.25] [x y 1e20]]))))))

(defn- refusal [f & args] (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))

(deftest a-place-in-a-loop
  (doseq [cut [{:width 4 :limit 3} {:width 256 :limit 256}]]
    (on-device cut
      (fn [gpu]
        (doseq [order [:left :right] dtype [:float :double]]
          (agrees! gpu cut [order dtype] (positions/latest order dtype) #{}
                   (for [[xs c] positions/cases] [(mapv (partial ir/literal dtype) xs) (ir/literal dtype c)])))
        ;; A position of a program is an output too.
        (let [[tag facts body] (positions/latest :left :float)]
          (agrees! gpu cut :given (list tag facts body '[before p z]) #{} [[[(float 1) (float 0) (float 2)] (float 0.5)]]))
        (doseq [[p xs] positions/limits] (agrees! gpu cut :limits p #{} (map vector xs)))
        (is (= :argument (:reason (refusal (load! gpu (ffirst positions/limits) #{}) 0.5))))))))

(deftest a-training-step
  (doseq [cut [{:width 16 :limit 4} {:width 256 :limit 64}]]
    (on-device cut
      (fn [gpu]
        (doseq [dtype [:float :double] permissions st/permission-sets
                :let [number (partial ir/literal dtype)
                      cases (for [xt training/cases] (mapv (partial mapv number) xt))]]
          (agrees! gpu cut :step (training/step dtype) permissions (map #(conj % (number 0.125)) cases))
          (let [p (training/gradient dtype) f (load! gpu p permissions)]
            (doseq [[x t :as args] cases :let [[value found] (call gpu f p args)]]
              (is (training/within? dtype x t value found) (pr-str dtype permissions cut x t value found)))))))))

(deftest the-numbers-of-the-source
  ;; Without permission for the functions of the target, a step in float gives
  ;; what the interpreter does with those of StrictMath.
  (let [cut {:width 16 :limit 4}]
    (on-device cut
      (fn [gpu]
        (doseq [permissions [#{} #{:reassociate}]
                :let [p (training/step :float) f (load! gpu p permissions) {s :schedule functions :functions} (meta f)]]
          (is (= #{:source} (set (map :numbers functions))))
          (doseq [[x t] training/cases :let [args [(mapv float x) (mapv float t) (float 0.125)]]]
            (is (= (lt/bits (schedule/interpret s args cut nil)) (lt/bits (call gpu f p args))) (pr-str permissions args))))
        (is (= {:declined :function :dtype :double} (select-keys (device/load gpu (training/step :double) {:permissions #{}}) [:declined :dtype])))
        (let [f (load! gpu (st/map-program '[(raster.math/exp u) (raster.math/log u)] :float) #{})
              n 1048576 xs (float-array n)]
          (dotimes [i n] (aset xs i (Float/intBitsToFloat (unchecked-int (* 4099 i)))))
          (let [x (device/put gpu xs) ys (f x)]
            (doseq [[y strict] (map vector ys [#(StrictMath/exp %) #(StrictMath/log %)])
                    :let [^floats y (device/fetch y)]]
              (is (= [] (take 5 (for [i (range n) :let [u (aget xs i)]
                                      :when (not= (Float/floatToIntBits (aget y i)) (Float/floatToIntBits (unchecked-float (strict (double u)))))]
                                  u)))))))))))

(deftest what-a-call-admits
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (let [step (load! gpu (training/step :float) #{:reassociate :target-functions})
            xs (float-array [0.5 -1.25 2.0]) x (device/put gpu xs) t (device/put gpu (float-array [0 1 0]))
            unchanged (fn [] (= (vec xs) (vec (device/fetch x))))]
        (is (= {:reason :size :size 'n1 :lengths [3 2] :inputs '[a0 a1]}
               (assoc (refusal step x (device/put gpu (float-array 2)) 0.1) :size 'n1)))
        (is (= {:reason :alias :destination 'a0 :input 'a1} (refusal step x x 0.1)))
        (is (= :argument (:reason (refusal step xs t 0.1)) (:reason (refusal step x (device/put gpu (double-array 3)) 0.1))
               (:reason (refusal step x t t))))
        (is (= :arity (:reason (refusal step x t))))
        (is (unchanged) "a refused call changes nothing")
        (let [[loss y] (step x t 0.1) [next-loss z] (step y t 0.1)]
          (is (< next-loss loss))
          (doseq [used [x y]]
            (is (= {:reason :released :input 'a0} (refusal step used t 0.1)))
            (is (= :released (:reason (refusal device/fetch used))))
            (is (not (device/release! used))))
          (is (= 3 (alength ^floats (device/fetch z))))
          (is (device/release! z)))))))

(deftest relations-of-sizes-are-checked
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (let [[tag facts & more] (axes/program '[k n] '[x w] '{x [k] w [n] y [n]}
                                                  '[[e [y] (map {:axes [[i n]]} [[x [i]] [w [i]]] (lambda [a b] (region [(let-value c :double (raster.numeric/* a b))] [c])))]] '[y])
            f (load! gpu (list* tag (assoc facts :where '[[<= n k]]) more) schedule/default-permissions)
            on #(device/put gpu (double-array %))]
        (is (= [2.0 6.0] (vec (device/fetch (f (on [1 2 9]) (on [2 3]))))))
        (is (= '{:reason :size :size [<= n k]} (refusal f (on [1]) (on [2 3]))))))))

(deftest what-is-no-program-of-a-device
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (is (= {:declined :destination :rule :not-returned :at 'a}
             (device/load gpu (ir/place (program [['e '[a] 'map (over 'n) '[x] [] '[u] '[(+ u u)]]] '[start]) 'a 'x) {}))))))

(deftest a-buffer-serves-again
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (let [step (load! gpu (training/step :float) #{:reassociate :target-functions})
            t (device/put gpu (float-array 100))
            buffers #(count (:addresses @(.-state ^raster.gpu.device.Device gpu)))]
        (loop [i 0 x (device/put gpu (float-array (range 100))) seen #{}]
          (if (< i 10)
            (let [[_ x] (step x t 0.1)] (recur (inc i) x (conj seen (buffers))))
            (is (= 1 (count seen)) (pr-str seen))))))))

(deftest widths-that-share-memory-to-the-limit
  ;; Four folds in double at width 1024 take 32 KB of the 48 KB of a group.
  (on-device {:width 1024 :limit 1}
    (fn [gpu]
      (let [p (program [['e '[a b c d] 'reduce (fold :left [0.0 0.0 0.0 0.0]) '[x] [] '[p q r s u]
                         '[(raster.numeric/max p u) (raster.numeric/max q (+ u 1.0)) (raster.numeric/max r (+ u 2.0)) (raster.numeric/max s (+ u 3.0))]]]
                       '[a b c d])
            f (load! gpu p #{})]
        (is (= [2.0 3.0 4.0 5.0] (call gpu f p [[1.0 2.0] [0.0 0.0] [0.0] 0.0 [0 0]]))))))
  (on-device {:width 1024 :limit 1}
    (fn [gpu]
      (let [n 7 names (fn [s] (mapv #(symbol (str s %)) (range n)))
            p (program [['e (names "a") 'reduce (fold :left (vec (repeat n 0.0))) '[x] [] (conj (names "p") 'u)
                         (mapv #(list 'raster.numeric/max % 'u) (names "p"))]]
                       (names "a"))]
        (is (= {:declined :width :width 1024 :shared-bytes (* n 8 1024) :shared-local-memory 49152} (device/load gpu p {}))))))
  (when @provider
    (is (= {:reason :cut :cut {:width 1025 :limit 2} :max-workgroup-size 1024}
           (refusal device/open @provider {:width 1025 :limit 2})))))

;; A provider without a device. `fail` is a set of steps, [:free 1] or :launch,
;; and `during` a function that is called in a launch.

(defn- recorded [fail during]
  (let [events (atom []) address (atom 0)
        step (fn [k & [x]]
               (swap! events conj (if x [k x] k))
               (when (or (@fail k) (@fail [k x])) (throw (ex-info "no" {:step k}))))]
    {:events events
     :provider {:target :cuda-c :compile (fn [_ _] (step :compile) :module) :unload (fn [_] (step :unload))
                :allocate (fn [_] (step :allocate) (swap! address inc))
                :free #(step :free %)
                :upload (fn [_ _] (step :upload)) :download (fn [_ _] (step :download))
                :launch (fn [_ _] (@during) (step :launch)) :wait #(step :wait) :close #(step :close)}}))

(defn- fake [] (let [fail (atom #{}) during (atom (fn []))] (merge (recorded fail during) {:fail fail :during during})))

(defn- pools
  "The buffers that wait for a use, and all."
  [^raster.gpu.device.Device gpu]
  (let [{:keys [free addresses]} @(.-state gpu)] [(count (mapcat val free)) (count addresses)]))

(defn- of-x-and-y [[tag facts & more]]
  (list* tag (-> facts (assoc :inputs '[x y] :sizes '[n]) (update :values dissoc 'z 'start 'idx)) more))
(def ^:private doubled (of-x-and-y (program [['e '[a] 'map (over 'n) '[x] [] '[u] '[(+ u u)]]] '[a x])))
(def ^:private in-place (ir/place (of-x-and-y (program [['e '[a s] 'scan (fold :left [0.0]) '[x y] [] '[c u v] '[(raster.numeric/max c u) (- u v)]]] '[a s])) 's 'x))

(deftest a-step-that-fails-leaves-nothing-behind
  (let [{:keys [provider fail events]} (fake) cut {:width 8 :limit 4}]
    (with-open [gpu (device/open provider cut)]
      (let [f (load! gpu in-place #{}) x (device/put gpu (double-array 100)) y (device/put gpu (double-array 100)) [_ all] (pools gpu)
            given [x y]]
        (is (= 2 all))
        ;; No room for the workspace, also after the free buffers went.
        (reset! fail #{:allocate})
        (is (= {:step :allocate} (apply refusal f given)))
        (is (= [0 2] (pools gpu)))
        ;; The number that goes to the host is lost, and with it the array that was written.
        (reset! fail #{:download})
        (is (:op (apply refusal f given)))
        (is (= [1 3] (pools gpu)) "x is free, the scalar download still holds workspace")
        (is (= :released (:reason (apply refusal f given))))
        (is (:op (refusal device/fetch y)))
        (reset! fail #{})
        (let [a (device/put gpu (double-array 100))]
          (is (= :in-use (:reason (refusal f y a))) "an uncertain read prevents overwriting y")
          (is (device/release! y))
          (is (device/release! a)))
        (let [[_ z] (f (device/put gpu (double-array 100)) (device/put gpu (double-array 100)))]
          (is (device/release! z)))
        ;; Nobody knows what a failed launch still does: its buffers wait for the end.
        (let [x (device/put gpu (double-array 100)) y (device/put gpu (double-array 100)) before (first (pools gpu))]
          (reset! fail #{:launch})
          (is (some? (apply refusal f [x y])))
          (is (= (dec before) (first (pools gpu))) "the workspace")
          (is (= :released (:reason (refusal device/fetch x))))
          (is (device/release! y))
          (is (= (dec before) (first (pools gpu))) "y is read"))
        (reset! fail #{:upload})
        (is (some? (refusal device/put gpu (double-array 100))))
        (reset! fail #{:compile})
        (is (= {:step :compile} (refusal device/load gpu in-place {})))
        (reset! fail #{})))
    (let [freed (filter vector? @events)]
      (is (= (count (filter #{:allocate} @events)) (+ 2 (count freed))) "two allocations failed")
      (is (apply distinct? freed))
      (is (= [:unload :close] (take-last 2 @events))))))

(deftest nothing-is-freed-while-it-may-be-in-use
  (let [{:keys [provider fail events]} (fake) host (atom nil)
        gpu (device/open (update provider :upload (fn [f] (fn [address memory] (reset! host memory) (f address memory)))) {:width 8 :limit 4})
        f (load! gpu doubled #{}) x (device/put gpu (double-array 100)) y (device/put gpu (double-array 100))
        alive? (fn [] (.isAlive (.scope ^java.lang.foreign.MemorySegment @host)))]
    (is (not (alive?)))
    (reset! fail #{:upload :wait})
    (is (some? (refusal device/put gpu (double-array 100))))
    (is (alive?) "the device may still read it")
    (is (some? (refusal f x y)))
    (reset! events [])
    (is (= {:step :wait} (refusal (fn [] (.close gpu)))))
    (is (= [:wait :close] @events) "no free and no unload")
    (is (alive?))))

(deftest a-kernel-that-needs-smaller-groups
  (let [{:keys [provider events]} (fake)]
    (with-open [gpu (device/open (assoc provider :compile (fn [_ names] {:widths (zipmap names (repeat 4))})) {:width 8 :limit 4})]
      (is (= {:declined :width :width 8 :max-workgroup-size 4} (device/load gpu doubled {})))
      (is (= [:unload] @events)))))

(deftest a-free-that-fails
  (let [{:keys [provider fail events]} (fake)
        gpu (device/open provider {:width 8 :limit 4})
        arrays (mapv #(device/put gpu (double-array %)) [10 100 1000])]
    (load! gpu doubled #{})
    (run! device/release! (take 2 arrays))
    ;; The next allocation fails, and then the second of the frees that make room.
    (reset! fail #{:allocate [:free 2]})
    (is (some? (refusal device/put gpu (double-array 5000))))
    (is (every? #(<= (count %) 1) (vals (group-by identity (filter vector? @events)))))
    (reset! fail #{[:free 3] :unload})
    (is (= {:step :free} (refusal (fn [] (.close gpu)))))
    (is (= #{[:free 1] [:free 2] [:free 3]} (set (filter vector? @events))))
    (is (apply distinct? (filter vector? @events)))
    (is (= [:unload :close] (take-last 2 @events)) "the others are tried")
    (let [before @events]
      (.close gpu)
      (is (= before @events)))))

(deftest one-operation-at-a-time
  (let [{:keys [provider during events]} (fake)
        gpu (device/open provider {:width 8 :limit 4})
        f (load! gpu doubled #{}) x (device/put gpu (double-array 100))
        inside (promise) go (promise)
        _ (reset! during (fn [] (deliver inside true) (deref go 10000 nil)))
        call (future (f x (device/put gpu (double-array 100))))]
    (is (deref inside 10000 false))
    ;; These come while the launch runs, and wait for the end of the call.
    (let [released (future (device/release! x))]
      (Thread/sleep 50)
      (is (not (realized? released)))
      (deliver go true)
      (let [[_ same] (deref call 10000 nil)]
        (is (true? (deref released 10000 nil)))
        (is (= 100 (alength ^doubles (device/fetch same))) "the array that was given back holds")))
    (let [inside (promise) go (promise) y (device/put gpu (double-array 100))
          _ (reset! during (fn [] (deliver inside true) (deref go 10000 nil)))
          call (future (f y (device/put gpu (double-array 100)))) _ (deref inside 10000 nil)
          closed (future (.close gpu))]
      (Thread/sleep 50)
      (is (not-any? #{:close} @events))
      (deliver go true)
      (let [[doubled] (deref call 10000 nil)]
        (deref closed 10000 nil)
        (is (= :close (peek @events)))
        (doseq [operation [#(device/fetch doubled) #(device/put gpu (double-array 1)) #(device/load gpu in-place {}) #(f y y)]]
          (is (= {:reason :closed} (refusal operation))))
        (is (false? (device/release! doubled)))))))

(deftest an-array-of-no-elements
  (let [{:keys [provider]} (fake)]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (let [f (load! gpu in-place #{}) x (device/put gpu (double-array 0))]
        (is (= {:reason :alias :destination 'x :input 'y} (refusal f x x)))
        (is (= 0 (alength ^doubles (device/fetch x))))))))

(deftest independent-width-and-driver-admission
  (let [{:keys [provider events]} (fake)
        facts {:max-workgroup-size 64 :max-block-dimensions [16 8 1] :max-grid-dimensions [2 1 1]}
        cut {:width 8 :limit 3}]
    (with-open [gpu (device/open (assoc provider :facts facts) cut)]
      (is (= facts (:limits (device/profile gpu {:max-workgroup-size 1024}))))
      (doseq [w [false 0 1.5 17]]
        (is (= :width (:declined (device/load gpu doubled {:map-width w})))))
      (is (empty? @events))
      (let [f (device/load gpu doubled {:map-width 4})
            x (device/put gpu (double-array 9))
            before @events]
        (is (= [4] (mapv :width (:kernels (meta f)))))
        (is (= :grid (:reason (refusal f x x))))
        (is (= before @events))
        (is (device/release! x)))))
  (on-device {:width 16 :limit 3}
    (fn [gpu]
      (let [f (device/load gpu doubled {:map-width 32})
            xs (mapv double (range 97))]
        (is (= [(mapv #(* 2.0 %) xs) xs] (call gpu f doubled [xs xs])))
        (is (= 16 (:width (device/cut gpu)))))
      (let [opts {:permissions #{:reassociate :target-functions} :map-width 32}
            kernels (get-in (device/lower gpu (training/step :float) opts) [:module :kernels])]
        (is (some #(= :blocks (:kind %)) kernels))
        (is (every? #(= 16 (:width %)) (filter #(#{:blocks :rows :combine} (:kind %)) kernels)))))))

(deftest flat-tensor-admission
  (let [{:keys [provider events]} (fake)]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (let [f (device/load gpu axes/smooth {})
            x (device/put gpu (double-array 6))
            before @events]
        (is (fn? f))
        (doseq [dims [[] [2] [2 3 4]]]
          (is (= :arity (:reason (apply refusal f x dims)))))
        (doseq [dims [[2 2] [0 3] [-2 -3] [2 3.0] [2147483648 0] [65536 65536]]]
          (is (= :size (:reason (apply refusal f x dims))) (pr-str dims)))
        (is (= :nest (:declined (device/load gpu axes/binned {}))))
        (is (= @events before))
        (device/release! x)))))

(deftest shared-read-admission
  (let [{:keys [provider events]} (fake)]
    (with-open [gpu (device/open (assoc provider :facts {:shared-local-memory 32}) {:width 8 :limit 4})]
      (doseq [tiles [nil [] '{wrong 4} '{e 0} '{e -1} '{e 1.5} '{f 4}]]
        (is (= :tile (:declined (device/load gpu axes/product {:tiles tiles}))) tiles))
      (is (= :tile (:declined (device/load gpu axes/smooth {:tiles '{e 4}}))))
      (is (= 40 (:shared-bytes (device/load gpu axes/product {:tiles '{e 5}}))))
      (is (empty? @events))
      (let [f (device/load gpu axes/product {:tiles '{e 4}})]
        (is (= [32 0] (mapv :shared-bytes (:kernels (meta f)))))
        (is (= [0] (get-in (meta f) [:schedule :launches 0 :grid :tile :ports])))))))

(deftest buffer-capacities-include-reuse-and-transient-peaks
  (let [{:keys [provider]} (fake)]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (let [cycle (fn []
                    (let [a (device/put gpu (double-array 33))
                          b (device/put gpu (double-array 1))]
                      (device/release! a)
                      (device/release! b)))
            first-use (device/measure-memory gpu cycle)
            reuse (device/measure-memory gpu cycle)]
        (is (true? (:result first-use)))
        (is (= {:reserved 0 :in-use 0 :free 0} (:start first-use)))
        (is (= {:reserved 768 :in-use 0 :free 768} (:end first-use) (:start reuse) (:end reuse)))
        (is (= {:reserved 768 :in-use 768 :free 768} (:peak first-use) (:peak reuse)))
        (is (thrown? Exception (device/measure-memory gpu #(throw (Exception. "stop")))))
        (is (empty? (.getWatches ^clojure.lang.IRef (.-state ^raster.gpu.device.Device gpu))))))))

(deftest an-uncertain-array-download-keeps-the-source
  (let [{:keys [provider fail events]} (fake)
        pending (atom nil)
        download (:download provider)
        provider (assoc provider :download (fn [p host] (reset! pending host) (download p host)))]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (let [x (device/put gpu (double-array 8))]
        (reset! fail #{:download})
        (is (:op (refusal device/fetch x)))
        (is (device/release! x))
        (is (= [0 1] (pools gpu)))
        (is (.isAlive (.scope ^java.lang.foreign.MemorySegment @pending)))
        (let [other (device/put gpu (double-array 8))]
          (is (= 2 (count (filter #{:allocate} @events))))
          (is (device/release! other))
          (is (= [1 2] (pools gpu))))))
    (is (not (.isAlive (.scope ^java.lang.foreign.MemorySegment @pending)))
        "a confirmed drain at close releases the pending host allocation")))

(deftest a-shape-plan-is-rebound-to-the-current-inputs
  (let [{:keys [provider]} (fake)
        calls (atom [])
        provider (assoc provider :launch (fn [_ batch] (swap! calls conj batch)))]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (let [f (device/load gpu doubled {})
            inputs (repeatedly 2 #(device/put gpu (double-array 8)))
            [x y] inputs]
        (doseq [a [x y x]]
          (let [out (f a a)] (run! device/release! out)))
        (let [[i j k] (map #(get-in % [0 1 0]) @calls)]
          (is (= :long (first i)))
          (is (= i k))
          (is (not= i j)))
        (run! device/release! inputs)))))

(deftest host-copy-errors-do-not-pin-device-storage
  (let [{:keys [provider events]} (fake)
        host-failure (fn [f] (with-redefs-fn {#'device/on-heap (fn [_] (throw (ex-info "host copy" {:step :host})))}
                               #(refusal f)))]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (is (= {:step :host} (host-failure #(device/put gpu (double-array 4)))))
      (is (= [:allocate] @events) "failed while preparing the upload")
      (is (= [1 1] (pools gpu)))
      (let [a (device/put gpu (double-array 4))]
        (is (= {:step :host} (host-failure #(device/fetch a))))
        (is (= [:allocate :upload :download] @events) "failed after successful download")
        (is (device/release! a))
        (is (= [1 1] (pools gpu)))))))

(deftest trajectory-admission-and-uncertain-transfer
  (let [{:keys [provider fail events]} (fake)
        p (axes/program '[n] '[x y] '{x [n] y [n] z [n]}
                        '[[e [z] (map {:axes [[i n]]} [[x [i]] [y [i]]]
                                      (lambda [u v] (region [] [(raster.numeric/* u v)])))]] '[z])]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (let [run (traj/load gpu p {:permissions #{}})
            args [(double-array 3) (double-array 3)]
            declined (run args [] 4 {:max-live-bytes 0} identity)]
        (is (= :live-budget (:reason declined)))
        (is (not-any? #{:upload :allocate :launch} @events))
        (let [profile (device/measure-memory gpu #(run args [] 4 {:max-live-bytes (:required declined)} identity))]
          (is (= 1 (get-in profile [:result :plan :replays])))
          (is (= (:required declined) (get-in profile [:peak :in-use])))
          (is (= 9 (count (filter #{:launch} @events))))
          (is (zero? (get-in profile [:end :in-use]))))
        (is (:op (refusal run args [] 4 {} (fn [x] (reset! fail #{:download}) x))))
        (is (= 256 (get-in (device/measure-memory gpu (constantly nil)) [:end :in-use]))
            "only the uncertain download stays pinned")))))

(deftest retained-inputs-share-their-root
  (let [{:keys [provider]} (fake)]
    (with-open [gpu (device/open provider {:width 8 :limit 4})]
      (doseq [out '[x p]]
        (let [program (axes/program '[n] '[x p] '{x [n] p [n]} [] [out])
              run (traj/load gpu program {:permissions #{}})
              args [(double-array 3) (double-array 3)]
              limit (:required (run args [] 1 {:max-live-bytes 0} identity))
              {:keys [result peak end]}
              (device/measure-memory gpu #(run args [] 17 {:max-live-bytes limit} identity))]
          (is (= 0 (get-in result [:plan :costs :state-bytes])))
          (is (= 0 (get-in result [:plan :replays])))
          (is (= limit (get-in result [:plan :peak-bytes]) (:in-use peak)))
          (is (zero? (:in-use end)))))
      (is (= :destination (:declined (traj/load gpu in-place {}))))
      (is (= :state (:declined (traj/load gpu doubled {})))))))
