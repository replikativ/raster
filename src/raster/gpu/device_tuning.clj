(ns raster.gpu.device-tuning
  "Explicit search over independent widths and shared reads of a pure ordered program.
  Use a dedicated device scope. Inputs live there throughout a search.
  Leases are returned after use, compiled modules live until device close.
  Cache lookup and measurement are separate from normal execution."
  (:require [raster.compiler.ir.semantic-fingerprint :as fp]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.target :as target]
            [raster.gpu.device :as device]
            [raster.gpu.measurement :as measurement]
            [raster.gpu.tuning-cache :as cache])
  (:import [java.util IdentityHashMap]))

(defn- key-for [gpu program args profile baseline search-tiles?]
  (let [{:keys [name driver-api-version]} (:facts profile)
        n (count (:inputs (second program)))
        compiler (when (and name driver-api-version (:source baseline)) (device/toolchain gpu))]
    (when compiler
      ;; Extra arguments after the declared inputs are dimension values.
      (fp/fingerprint [:device-tuning/v3 compiler profile (device/cut gpu) program
                       (true? search-tiles?) (get-in baseline [:schedule :tiles])
                       (mapv #(if (number? %) :scalar [(.getName (class %)) (java.lang.reflect.Array/getLength %)]) (take n args))
                       (vec (drop n args)) (get-in baseline [:schedule :permissions]) (:source baseline)]))))

(defn- with-inputs [gpu args run]
  (let [arrays (IdentityHashMap.)]
    (try
      (run (mapv #(if (number? %) % (.computeIfAbsent arrays % (fn [xs] (device/put gpu xs)))) args))
      (finally (run! device/release! (.values arrays))))))

(defn- trial
  "One synchronous call. Only the untimed preflight downloads array results."
  [f inputs check?]
  (let [start (System/nanoTime)
        result (apply f inputs)
        elapsed (- (System/nanoTime) start)
        outputs (if (vector? result) result [result])]
    (try
      (if check? (mapv #(if (number? %) % (device/fetch %)) outputs) elapsed)
      (finally (run! device/release! (remove number? outputs))))))

(defn- tile-choices
  "Try one grid at a time at the starting width. Give grids a turn at
  one warp before trying shorter and longer copies. Bound module count."
  [{:keys [facts limits]} plan start]
  (let [warp (:warp-size facts)
        room (:shared-local-memory limits)]
    (when (and (pos-int? warp) (pos-int? room))
      (let [grids (sort-by key (schedule/tile-options plan))]
        (take 12
              (distinct
               (for [depth [warp (max 1 (quot warp 4)) (*' 2 warp)]
                     [id bytes] grids
                     :let [n (min depth (quot room bytes))]
                     :when (pos? n)]
                 {:map-width start :tiles (assoc (:tiles plan) id n)})))))))

(defn- choices [profile {:keys [kernels schedule]} start search-tiles?]
  (let [widths (when (some #(#{:map :grid} (:kind %)) kernels)
                 (remove #{start} (target/candidate-widths profile start)))]
    (concat (map #(hash-map :map-width %) (cons start widths))
            (when (true? search-tiles?) (tile-choices profile schedule start)))))

(defn- compare-choices [variants inputs rounds]
  (let [entries (mapv (fn [i [_ f]] {:id (keyword (str "v" i)) :sample-fn #(trial f inputs false)}) (range) variants)
        {:keys [measurements]} (measurement/measure-interleaved! entries :timing-source :host :rounds rounds :warmup-rounds 2)
        base (:samples-ns (measurements (:id (first entries))))]
    (mapv (fn [[choice] {:keys [id]}]
            (let [{:keys [samples-ns] :as m} (measurements id)]
              (assoc choice :measurement m :ratio (nth (sort (map / samples-ns base)) (quot rounds 2)))))
          variants entries)))

(defn- preflight
  "The baseline must run. A narrower map may require too many groups for this
  input size even when its kernel compiled. Skip only that admission failure."
  [reference inputs f choice]
  (if (:declined f)
    f
    (try
      (when-not (measurement/same-bits? reference (trial f inputs true))
        (throw (ex-info "A schedule gives different results" (assoc choice :reason :numbers))))
      f
      (catch clojure.lang.ExceptionInfo e
        (let [{:keys [reason kernel groups limit] :as data} (ex-data e)]
          (if (and (= :grid reason) kernel groups limit (> groups limit))
            (assoc data :declined :grid)
            (throw e)))))))

(defn search
  "Compile and compare whole programs on flat host arrays and scalars.
  Takes device/load options, optional :measured hardware rates, :rounds
  (12) and minimum fractional :gain (0.03). Merge :choice into the load
  options to use it. With :search-tiles? true also try up to twelve
  shared copies, each on one untiled grid at the starting width. Neither
  width nor shared copies change fold order."
  [gpu program args {:keys [measured gain rounds search-tiles?] :or {gain 0.03 rounds 12} :as options}]
  (when (seq (:destinations (second program)))
    (throw (ex-info "Device search requires read-only inputs" {:reason :destination})))
  (when-not (and (pos-int? rounds) (<= rounds (quot Integer/MAX_VALUE 2)) (number? gain) (<= 0 gain) (< gain 1))
    (throw (ex-info "Invalid search settings" {:reason :options :gain gain :rounds rounds})))
  (let [profile (device/profile gpu measured)
        start (if (nil? (:map-width options)) (:width (device/cut gpu)) (:map-width options))
        load! #(device/load gpu program (merge options %))
        baseline {:map-width start}
        f (load! baseline)
        _ (when (:declined f) (throw (ex-info "Baseline declined" f)))
        alternatives (rest (choices profile (meta f) start search-tiles?))]
    (with-inputs gpu args
      (fn [inputs]
        (let [reference (trial f inputs true)
              tried (mapv (fn [c] [c (preflight reference inputs (load! c) c)]) alternatives)
              variants (into [[baseline f]] (filter (comp fn? second)) tried)
              declined (filter (comp :declined second) tried)
              by-choice (into {} variants)
              trials (compare-choices variants inputs rounds)
              best (apply min-key :ratio trials)
              choice (select-keys best [:map-width :tiles])
              confirmation (when (< (:ratio best) (- 1 gain))
                             (compare-choices [(first variants) [choice (by-choice choice)]] inputs (* 2 rounds)))
              winner (if (and confirmation (< (:ratio (second confirmation)) (- 1 gain))) choice baseline)]
          (cond-> {:choice winner :trials trials :confirmation confirmation
                   :declined-widths (into {} (for [[{:keys [map-width tiles]} d] declined :when (not tiles)] [map-width d]))
                   :key (key-for gpu program args profile (meta f) search-tiles?)
                   :source (fp/fingerprint (:source (meta (by-choice winner))))}
            (true? search-tiles?) (assoc :declined-tiles (into {} (for [[{:keys [tiles]} d] declined :when tiles] [tiles d])))))))))

(defn keep!
  "Store the measured choice explicitly. A device without a stable identity cannot persist a choice."
  [{:keys [key] :as result}]
  (when-not key (throw (ex-info "Unknown device identity" {:reason :identity})))
  (cache/write-entry! key (select-keys result [:choice :source]))
  result)

(defn kept
  "The matching :choice or nil. Lower both sources again without compiling or running a kernel."
  [gpu program args {:keys [search-tiles? map-width measured] :as options}]
  (let [{:keys [schedule module]} (device/lower gpu program options)
        baseline (assoc module :schedule schedule)
        profile (device/profile gpu measured)
        start (if (nil? map-width) (:width (device/cut gpu)) map-width)]
    (when-let [key (key-for gpu program args profile baseline search-tiles?)]
      (let [{:keys [choice source]} (cache/read-entry key)]
        (when (and source (some #{choice} (choices profile baseline start search-tiles?))
                   (= source (some-> (device/lower gpu program (merge options choice)) :module :source fp/fingerprint)))
          choice)))))
