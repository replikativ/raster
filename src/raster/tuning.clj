(ns raster.tuning
  "Which loops are the fastest for a program at given sizes on this machine, by measurements.

    (candidates program options)       what can be changed, one step at a time
    (measure program args options xs)  times of these choices, whose results have to be the same
    (search program args options)      steps to better choices, as long as there are any
    (keep! program args options found) stores what `search` found for this program, these sizes and this machine
    (kept program args options)        gives the choice back, or nil

  A choice is data (`raster.compiler.passes.nest/plan`), {} for the default. It is the option `:choice` of `native/compile-program`, whose other options and
  arguments these functions take. A choice never changes a number. Nothing here runs by itself: the compiler neither measures nor looks for what was kept."
  (:require [raster.compiler.ir.semantic-fingerprint :as fingerprint]
            [raster.compiler.native :as native]
            [raster.compiler.passes.nest :as nest]
            [raster.gpu.measurement :as measurement]
            [raster.gpu.tuning-cache :as cache])
  (:import [java.lang.foreign MemorySegment]
           [java.util IdentityHashMap]))

(defn- accepted! [x] (if (:declined x) (throw (ex-info "The program is declined" x)) x))

(defn candidates
  "The choices with one change to the `:choice` of the options, as {:change [equation what way] :choice}. Those with the same C text as an earlier one, or
  without any, are left out."
  [program {:keys [choice] :as options}]
  (let [lower (fn [choice] (native/lower program (assoc options :choice choice)))
        {:keys [schedule module]} (accepted! (lower choice))]
    (second
     (reduce (fn [[seen found] [change choice]]
               (let [{{:keys [source]} :module} (lower choice)]
                 (if (or (nil? source) (seen source)) [seen found] [(conj seen source) (conj found {:change change :choice choice})])))
             [#{(:source module)} []]
             (nest/choices (:program schedule) (:target schedule) choice)))))

(defn- copied [x]
  (condp instance? x float/1 (aclone ^float/1 x) double/1 (aclone ^double/1 x) long/1 (aclone ^long/1 x) x))

(defn- copied-arguments [args]
  ;; Each distinct array gets one copy per call. A destination alias must
  ;; still fail the same check as it does outside measurement.
  (let [copies (IdentityHashMap.)]
    (mapv #(.computeIfAbsent copies % copied) args)))

(defn- same-bits? [x y]
  (and (= (class x) (class y))
       (condp instance? x
         clojure.lang.IPersistentVector (and (= (count x) (count y)) (every? true? (map same-bits? x y)))
         float/1 (= -1 (.mismatch (MemorySegment/ofArray ^float/1 x) (MemorySegment/ofArray ^float/1 y)))
         double/1 (= -1 (.mismatch (MemorySegment/ofArray ^double/1 x) (MemorySegment/ofArray ^double/1 y)))
         long/1 (java.util.Arrays/equals ^long/1 x ^long/1 y)
         Float (= (Float/floatToRawIntBits x) (Float/floatToRawIntBits y))
         Double (= (Double/doubleToRawLongBits x) (Double/doubleToRawLongBits y))
         (= x y))))

(defn- middle [xs] (nth (sort xs) (quot (count xs) 2)))

(defn measure
  "The choices, the fastest first, each as {:choice :ratio :min-ns :median-ns :calls}. They run in turns on the arguments. A round has one time for each, and `:ratio` is the middle one of
  its times as parts of those of the first choice in the same round, so what else the machine does counts less. The results have to have the same bits as those of the first."
  ([program args options choices] (measure program args options choices {}))
  ([program args options choices {:keys [rounds] :or {rounds 12}}]
   (let [writes? (seq (:destinations (second program)))
         functions (mapv #(accepted! (native/compile-program program (assoc options :choice %))) choices)
         ;; What is overwritten is there again for each call.
         arguments (if writes? #(copied-arguments args) (constantly args))
         time-of (fn [f calls] (let [args (arguments) t (System/nanoTime)] (dotimes [_ calls] (apply f args)) (/ (- (System/nanoTime) t) (double calls))))
         ;; A destination is observable even when absent from the result.
         observe (fn [f] (let [xs (arguments)] [(apply f xs) xs]))
         _ (let [baseline (observe (first functions))]
             (doseq [[choice f] (map vector (next choices) (next functions))]
               (when-not (same-bits? baseline (observe f))
                 (throw (ex-info "A choice gives other numbers" {:reason :numbers :choice choice})))))
         ;; A time is that of at least two milliseconds.
         calls (if writes? 1 (max 1 (long (/ 2e6 (max 1.0 (apply min (repeatedly 3 #(time-of (first functions) 1))))))))
         names (mapv #(keyword (str "c" %)) (range (count choices)))
         {:keys [measurements]} (measurement/measure-interleaved! (mapv (fn [id f] {:id id :sample-fn #(time-of f calls)}) names functions)
                                                                  :rounds rounds :warmup-rounds 2 :timing-source :host)
         base (:samples-ns (measurements :c0))]
     (vec (sort-by :ratio (map (fn [id choice] (let [{:keys [min-ns median-ns samples-ns]} (measurements id)]
                                                 {:choice choice :ratio (middle (map / samples-ns base)) :min-ns min-ns :median-ns median-ns :calls (* calls rounds)}))
                               names choices))))))

(defn search
  "Steps from the `:choice` of the options to better ones: the best of its `candidates`, then the best of those of this one, until none takes `gain` less time or
  after `steps`. The last choice is then compared with the first one again, as the best of many times is too good. Returns {:choice :ratio :min-ns :steps}, where the steps have the change and its ratio."
  ([program args options] (search program args options {}))
  ([program args {:keys [choice] :as options} {:keys [gain steps rounds] :or {gain 0.03 steps 8 rounds 12}}]
   (loop [now (or choice {}) taken []]
     (let [found (when (< (count taken) steps) (candidates program (assoc options :choice now)))
           {best :choice :keys [ratio]} (when (seq found) (first (measure program args options (into [now] (map :choice) found) {:rounds rounds})))]
       (if (and best (not= best now) (< ratio (- 1 gain)))
         (recur best (conj taken {:change (:change (first (filter #(= best (:choice %)) found))) :ratio ratio}))
         (let [start (or choice {})
               times (into {} (map (juxt :choice identity)) (measure program args options (distinct [start now]) {:rounds (* 2 rounds)}))
               better? (or (= start now) (< (:ratio (times now)) (- 1 gain)))]
           (-> (times (if better? now start)) (select-keys [:choice :ratio :min-ns]) (assoc :steps taken))))))))

;; Different facts or permissions can change the alternatives even when
;; the default C text is the same.

(defn- identity-of [program args options]
  (when-let [toolchain (native/toolchain)]
    (let [{:keys [schedule module cut]} (accepted! (native/lower program (dissoc options :choice)))]
      {:tuning 2 :source (fingerprint/fingerprint (:source module))
       :target (:target schedule) :permissions (:permissions schedule)
       :cut cut :sizes (native/sizes program args) :toolchain toolchain})))

(defn- source-of [program options choice]
  (some-> (native/lower program (assoc options :choice choice)) (get-in [:module :source]) fingerprint/fingerprint))

(defn keep!
  "Stores what `search` or a person found, {:choice …}, for this program, the sizes of these arguments, the options and this machine.
  Refuses with :reason :toolchain if the compiler or processor cannot be identified."
  [program args options {:keys [choice] :as found}]
  (cache/write-entry! (or (identity-of program args options) (throw (ex-info "Unknown compiler or processor" {:reason :toolchain})))
                      (assoc (select-keys found [:choice :ratio :min-ns]) :source (or (source-of program options choice) (throw (ex-info "The choice is declined" {:choice choice})))))
  found)

(defn kept
  "The choice that was stored for this, or nil. It is nil as well if the compiler now makes something else of the choice than what was measured."
  [program args options]
  (when-let [key (identity-of program args options)]
    (let [{:keys [choice source]} (cache/read-entry key)]
      (when (and source (= source (try (source-of program options choice) (catch clojure.lang.ExceptionInfo _ nil)))) choice))))
