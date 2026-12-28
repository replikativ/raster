(ns raster.gpu.device-test
  "Programs on a CUDA device against the interpreter of their schedule, bit for
  bit, and what a call admits. A mathematical function is the target's: the
  interpreter takes its values from the device. Without a device these do not
  run. What a call does when a step of it fails, or beside another thread, is
  tested on a provider that computes nothing and writes down what it is asked."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.carriers-test :as carriers]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.positions-test :as positions]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.schedule-test :as st]
            [raster.compiler.training-step-test :as training]
            [raster.gpu.cuda-provider :as cuda]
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

(defn- load! [gpu p permission]
  (let [f (device/load gpu p {:permission permission})] (when-not (fn? f) (throw (ex-info "declined" f))) f))

(defn- function-value
  "The value of a mathematical function on the device."
  [gpu]
  (let [function (memoize
                  (fn [op dtype n]
                    (let [xs (mapv #(symbol (str "x" %)) (range n))
                          value {:kind :tensor :dtype dtype :shape [] :effects #{} :representation {:kind :plain}}
                          p (list 'soac-program {:inputs xs :effects #{} :values (zipmap (conj xs 'y) (repeat value))
                                                 :equations '{e {:effects #{} :aliases {}}}}
                                  [(list '= 'e '[y] (list 'scalar {:index 'i :extent 1} xs []
                                                          (list 'lambda xs (list 'region [] [(apply list op xs)]))))]
                                  '[y])]
                      (load! gpu p nil))))
        known (volatile! {})]
    (fn [op dtype args]
      ;; Zeros of either sign are equal, and are two arguments.
      (let [k [op dtype (mapv lt/number-bits args)]]
        (or (get @known k)
            (get (vswap! known assoc k (apply (function op dtype (count args)) args)) k))))))

(defn- algebra [gpu]
  (let [value (function-value gpu)]
    {:apply (fn [op args dtype] (if (scalar-op/library-call? op) (value op dtype args) (scalar-op/apply-op op dtype args)))}))

(defn- returning
  "The program with every row that is placed in an input among its outputs."
  [[tag {:keys [destinations] :as facts} body outputs]]
  (list tag facts body (vec (distinct (concat outputs (keys destinations))))))

(defn- agrees! [gpu cut label p permission argument-lists]
  (let [p (returning p) f (load! gpu p permission) s (:schedule (meta f)) algebra (algebra gpu)]
    (doseq [args argument-lists]
      (is (= (lt/bits (schedule/interpret s args cut algebra)) (lt/bits (call gpu f p args)))
          (pr-str label permission args)))
    f))

(deftest random-programs
  (let [cut {:width 8 :limit 3}]
    (on-device cut
      (fn [gpu]
        (dotimes [seed 40]
          (doseq [p (st/random-programs seed) permission [nil :reassociate]]
            (agrees! gpu cut seed p permission
                     (for [k [0 1 7 61] adversarial? [false true]] (lt/arguments p k adversarial?)))))))))

(deftest what-the-random-programs-do-not-reach
  (let [cut {:width 5 :limit 2}
        one (fn [& outs] (program [['e (mapv #(symbol (str "a" %)) (range (count outs))) 'map (over 'n) '[x y] '[start] '[u v w] (vec outs)]]
                                  (mapv #(symbol (str "a" %)) (range (count outs)))))
        cases
        {:operations (one '(raster.math/sqrt u) '(raster.numeric/min u v) '(raster.numeric/max u v) '(raster.numeric/abs u)
                          '(raster.math/copysign u v) '(raster.math/floor u) '(raster.math/sin u) '(raster.math/pow u v))
         ;; Every next carry is computed from the old ones.
         :exchange (program [['e '[s t] 'reduce (fold :left '[a b] '[1.0 start]) '[x] [] '[a b u] '[b a]]] '[s t])
         :exchange-scan (program [['e '[s t w] 'scan (fold :right '[a b] '[1.0 start]) '[x] [] '[a b u] '[(+ b u) a (- a b)]]] '[s t w])
         :literals (one ##Inf ##-Inf ##NaN -0.0 '(- u ##Inf) '(* u 4.9e-324))
         ;; The names of the pass and of the program are two sets.
         :names (program [['e '[s] 'reduce (fold :left '[c] [0.0]) '[x] [] '[c e0] '[(raster.numeric/max c (+ (* e0 e0) e0))]]] '[s])
         :inputs-only (program [] '[x start start y])
         :placed (ir/place (program [['e '[a] 'map (over 'n) '[x] [] '[u] '[(+ u u)]]
                                     ['f '[b s] 'scan (fold :left '[c] [0.0]) '[a y] [] '[c u v] '[(raster.numeric/max c u) (- c v)]]]
                                    '[b a a]) 'a 'x)}]
    (on-device cut
      (fn [gpu]
        (doseq [[label p] cases permission [nil :reassociate]]
          (agrees! gpu cut label p permission
                   (for [k [0 1 4 23] adversarial? [false true]] (lt/arguments p k adversarial?))))))))

(deftest more-than-one-carrier
  (let [cut {:width 4 :limit 2}]
    (on-device cut
      (fn [gpu]
        (doseq [n [1 3 30] permission [nil :reassociate]
                :let [x (mapv #(float (- (* 0.1 (mod (* 5 %) 13)) 0.7)) (range n))
                      ;; Products that round to a subnormal, to a zero and to infinity in float.
                      y (mapv #(* (- 0.3 (mod % 3)) ([1.0 1e-41 1e-60 1e300] (mod % 4))) (range n))]]
          (agrees! gpu cut :mixed (carriers/mixed n) permission [[x y 1.25] [x y 1e20]]))))))

(defn- refusal [f & args] (try (apply f args) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))

(deftest a-place-in-a-loop
  (doseq [cut [{:width 4 :limit 3} {:width 256 :limit 256}]]
    (on-device cut
      (fn [gpu]
        (doseq [order [:left :right] dtype [:float :double]]
          (agrees! gpu cut [order dtype] (positions/latest order dtype) nil
                   (for [[xs c] positions/cases] [(mapv (partial ir/literal dtype) xs) (ir/literal dtype c)])))
        ;; A position of a program is an output too.
        (let [[tag facts body] (positions/latest :left :float)]
          (agrees! gpu cut :given (list tag facts body '[before p z]) nil [[[(float 1) (float 0) (float 2)] (float 0.5)]]))
        (doseq [[p xs] positions/limits] (agrees! gpu cut :limits p nil (map vector xs)))
        (is (= :argument (:reason (refusal (load! gpu (ffirst positions/limits) nil) 0.5))))))))

(deftest a-training-step
  (doseq [cut [{:width 16 :limit 4} {:width 256 :limit 64}]]
    (on-device cut
      (fn [gpu]
        (doseq [dtype [:float :double] permission [nil :reassociate]
                :let [number (partial ir/literal dtype)
                      cases (for [xt training/cases] (mapv (partial mapv number) xt))]]
          (agrees! gpu cut :step (training/step dtype) permission (map #(conj % (number 0.125)) cases))
          (let [p (training/gradient dtype) f (load! gpu p permission)]
            (doseq [[x t :as args] cases :let [[value found] (call gpu f p args)]]
              (is (training/within? dtype x t value found) (pr-str dtype permission cut x t value found)))))))))

(deftest what-a-call-admits
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (let [step (load! gpu (training/step :float) :reassociate)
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

(deftest what-is-no-program-of-a-device
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (is (= {:declined :destination :rule :not-returned :at 'a}
             (device/load gpu (ir/place (program [['e '[a] 'map (over 'n) '[x] [] '[u] '[(+ u u)]]] '[start]) 'a 'x) nil))))))

(deftest a-buffer-serves-again
  (on-device {:width 8 :limit 4}
    (fn [gpu]
      (let [step (load! gpu (training/step :float) :reassociate)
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
      (let [p (program [['e '[a b c d] 'reduce (fold :left '[p q r s] [0.0 0.0 0.0 0.0]) '[x] [] '[p q r s u]
                         '[(raster.numeric/max p u) (raster.numeric/max q (+ u 1.0)) (raster.numeric/max r (+ u 2.0)) (raster.numeric/max s (+ u 3.0))]]]
                       '[a b c d])
            f (load! gpu p nil)]
        (is (= [2.0 3.0 4.0 5.0] (call gpu f p [[1.0 2.0] [0.0 0.0] [0.0] 0.0 [0 0]])))))))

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
(def ^:private in-place (ir/place (of-x-and-y (program [['e '[a s] 'scan (fold :left '[c] [0.0]) '[x y] [] '[c u v] '[(raster.numeric/max c u) (- u v)]]] '[a s])) 's 'x))

(deftest a-step-that-fails-leaves-nothing-behind
  (let [{:keys [provider fail events]} (fake) cut {:width 8 :limit 4}]
    (with-open [gpu (device/open provider cut)]
      (let [f (load! gpu in-place nil) x (device/put gpu (double-array 100)) y (device/put gpu (double-array 100)) [_ all] (pools gpu)
            given [x y]]
        (is (= 2 all))
        ;; No room for the workspace, also after the free buffers went.
        (reset! fail #{:allocate})
        (is (= {:step :allocate} (apply refusal f given)))
        (is (= [0 2] (pools gpu)))
        ;; The number that goes to the host is lost, and with it the array that was written.
        (reset! fail #{:download})
        (is (= {:step :download} (apply refusal f given)))
        (is (= [2 3] (pools gpu)) "the workspace and x")
        (is (= :released (:reason (apply refusal f given))))
        (is (= {:step :download} (refusal device/fetch y)))
        (reset! fail #{})
        (let [[_ z] (f y (device/put gpu (double-array 100)))]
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

(deftest a-free-that-fails
  (let [{:keys [provider fail events]} (fake)
        gpu (device/open provider {:width 8 :limit 4})
        arrays (mapv #(device/put gpu (double-array %)) [10 100 1000])]
    (load! gpu doubled nil)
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
        f (load! gpu doubled nil) x (device/put gpu (double-array 100))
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
      (let [f (load! gpu in-place nil) x (device/put gpu (double-array 0))]
        (is (= {:reason :alias :destination 'x :input 'y} (refusal f x x)))
        (is (= 0 (alength ^doubles (device/fetch x))))))))
