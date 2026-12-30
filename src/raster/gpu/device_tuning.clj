(ns raster.gpu.device-tuning
  "Explicit width search for independent maps of a pure ordered program.
  Use a dedicated device scope. Inputs live there throughout a search.
  Leases are returned after use, compiled modules live until device close.
  Cache lookup and measurement are separate from normal execution."
  (:require [raster.compiler.ir.semantic-fingerprint :as fp]
            [raster.compiler.target :as target]
            [raster.gpu.device :as device]
            [raster.gpu.measurement :as measurement]
            [raster.gpu.tuning-cache :as cache])
  (:import [java.util IdentityHashMap]))

(defn- key-for [gpu program args profile baseline]
  (let [{:keys [name driver-api-version]} (:facts profile)
        n (count (:inputs (second program)))
        compiler (when (and name driver-api-version (:source baseline)) (device/toolchain gpu))]
    (when compiler
      ;; Extra arguments after the declared inputs are dimension values.
      (fp/fingerprint [:device-tuning/v2 compiler profile (device/cut gpu) program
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

(defn- compare-widths [variants inputs rounds]
  (let [entries (mapv (fn [[width f]] {:id (keyword (str "w" width)) :sample-fn #(trial f inputs false)}) variants)
        {:keys [measurements]} (measurement/measure-interleaved! entries :timing-source :host :rounds rounds :warmup-rounds 2)
        base (:samples-ns (measurements (:id (first entries))))]
    (mapv (fn [[width] {:keys [id]}]
            (let [{:keys [samples-ns] :as m} (measurements id)]
              {:map-width width :measurement m
               :ratio (nth (sort (map / samples-ns base)) (quot rounds 2))}))
          variants entries)))

(defn- preflight
  "The baseline must run. A narrower map may require too many groups for this
  input size even when its kernel compiled. Skip only that admission failure."
  [reference inputs f width]
  (if (:declined f)
    f
    (try
      (when-not (measurement/same-bits? reference (trial f inputs true))
        (throw (ex-info "A width gives different results" {:reason :numbers :map-width width})))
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
  options to use it. Map width does not change fold order."
  [gpu program args {:keys [measured gain rounds] :or {gain 0.03 rounds 12} :as options}]
  (when (seq (:destinations (second program)))
    (throw (ex-info "Device search requires read-only inputs" {:reason :destination})))
  (when-not (and (pos-int? rounds) (<= rounds (quot Integer/MAX_VALUE 2)) (number? gain) (<= 0 gain) (< gain 1))
    (throw (ex-info "Invalid search settings" {:reason :options :gain gain :rounds rounds})))
  (let [profile (device/profile gpu measured)
        start (if (nil? (:map-width options)) (:width (device/cut gpu)) (:map-width options))
        load! #(device/load gpu program (assoc options :map-width %))
        f (load! start)
        _ (when (:declined f) (throw (ex-info "Baseline declined" f)))
        widths (remove #{start} (target/candidate-widths profile start))
        alternatives (when (some #(#{:map :grid} (:kind %)) (:kernels (meta f))) widths)]
    (with-inputs gpu args
      (fn [inputs]
        (let [reference (trial f inputs true)
              tried (mapv (fn [w] [w (preflight reference inputs (load! w) w)]) alternatives)
              variants (into [[start f]] (filter (comp fn? second)) tried)
              by-width (into {} variants)
              trials (compare-widths variants inputs rounds)
              best (apply min-key :ratio trials)
              width (:map-width best)
              confirmation (when (< (:ratio best) (- 1 gain))
                             (compare-widths [(first variants) [width (by-width width)]] inputs (* 2 rounds)))
              winner (if (and confirmation (< (:ratio (second confirmation)) (- 1 gain))) width start)]
          {:choice {:map-width winner} :trials trials :confirmation confirmation
           :declined-widths (into {} (filter (comp :declined second)) tried)
           :key (key-for gpu program args profile (meta f))
           :source (fp/fingerprint (:source (meta (by-width winner))))})))))

(defn keep!
  "Store the measured choice explicitly. A device without a stable identity cannot persist a choice."
  [{:keys [key] :as result}]
  (when-not key (throw (ex-info "Unknown device identity" {:reason :identity})))
  (cache/write-entry! key (select-keys result [:choice :source]))
  result)

(defn kept
  "The matching :choice or nil. Lower both sources again without compiling or running a kernel."
  [gpu program args options]
  (let [{:keys [schedule module]} (device/lower gpu program options)]
    (when-let [key (key-for gpu program args (device/profile gpu (:measured options)) (assoc module :schedule schedule))]
      (let [{:keys [choice source]} (cache/read-entry key)
            width (:map-width choice)]
        (when (and (pos-int? width) (= choice {:map-width width})
                   (= source (some-> (device/lower gpu program (merge options choice)) :module :source fp/fingerprint))
                   source)
          choice)))))
