(ns checked-ad
  "B2 executable oracle. Instrument the existing resolved interpreter. No new
  source parser, control-flow interpreter or production derivative registry."
  (:require [checked-frontend :as b]
            [checked-linear :as lin]
            [raster.core :as r]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.resolved :as ir]
            [raster.numeric :as n]))

(defn admit! [ok reason]
  (when-not ok (throw (ex-info "Outside checked AD experiment" {:declined reason}))))

;; Witnesses for this experiment only. Capture exact methods in a fresh JVM.
(defn- witness [v]
  (let [entry (first (filter #(= '[double double] (:tags %))
                             (get @(::r/dispatch-table (meta v)) 2)))]
    (admit! (:target-fn entry) :missing-method)
    [v (:target-fn entry)]))

(def ^:private rules {(witness #'n/+) :add (witness #'n/*) :multiply})
(def ^:private control
  (set (for [[name params] [["inc" [Long/TYPE]] ["lt" [Long/TYPE Long/TYPE]]]]
         (.getMethod clojure.lang.Numbers name (into-array Class params)))))

(defn- rule [{:keys [guard conversion method var entry]}]
  (cond guard :guard
        (control method) :passive
        (#{'[double float] '[float double]} conversion) :convert
        :else (or (rules [var (:target-fn entry)]) (admit! false :missing-rule))))

(defrecord Active [id value])
(defn- active? [x] (instance? Active x))
(defn- primal [x] (if (active? x) (:value x) x))
(defn fp? [c] (or (= Double c) (= Float c)))
(defn- project [c x] (if (= c Float) (unchecked-float x) (double x)))

;; Edges have the form [source-id coefficient]. A nil coefficient is the
;; identity. A dynamic coefficient refers to a particular execution of a slot.
(defn partials [op args]
  (case op
    (:guard :passive) []
    :multiply (let [[x y] args] [[x y] [y x]])
    (:add :convert) (mapv #(vector % nil) args)))

(defn edges [op args source coefficient]
  (into [] (keep (fn [[x k]]
                   (when-some [id (source x)]
                     [id (when (some? k) (coefficient k))])))
        (partials op args)))

(defn live-rows [nodes outputs]
  ;; Discard dead linear work only after executing all strict primal calls.
  (loop [rows (rseq nodes) live (set outputs) out ()]
    (if-let [[id _ terms :as row] (first rows)]
      (if (live id)
        (recur (next rows) (into live (map first terms)) (conj out row))
        (recur (next rows) live out))
      (vec out))))

(defn- compact [nodes result]
  (let [rows (live-rows nodes [result])
        coeffs (filter active? (map second (mapcat last rows)))
        freeze (fn [[src k]] [src (if (active? k) [:read (:id k)] k)])]
    {:rows (mapv (fn [[id c terms]] [id c (mapv freeze terms)]) rows)
     :saved (into {} (map (juxt :id :value)) coeffs)}))

(defn prepare-primal [{:keys [owner lowered]} args]
  (let [{:keys [sites parameters result]} lowered]
    (admit! (me/source-entry-current? owner) :stale-source)
    (admit! (and (fp? result) (= parameters (mapv class args))
                 (every? #{Double Float Long Boolean} parameters)) :signature)
    (assoc lowered :ops (update-vals sites rule) :targets (update-vals sites b/site-target))))

(defn linearize [plan args]
  (let [{:keys [region targets ops parameters result]} (prepare-primal plan args)
        inputs (mapv (fn [id x] (if (fp? (class x)) (->Active id x) x)) (range) args)
        nodes (volatile! [])
        targets (into {}
                      (for [[site f] targets]
                        [site
                         (fn [& xs]
                           (let [v (apply f (mapv primal xs))
                                 terms (edges (ops site) xs #(when (active? %) (:id %)) identity)]
                             (if (seq terms)
                               (let [id (+ (count inputs) (count @nodes))]
                                 (vswap! nodes conj [id (class v) terms])
                                 (->Active id v))
                               v)))]))
        y (ir/interpret region targets inputs)
        _ (admit! (= result (class (primal y))) :result)
        id (when (active? y) (:id y))
        {:keys [rows saved]} (compact @nodes id)
        program {:inputs (mapv (fn [{:keys [id]}] [id (parameters id)]) (filter active? inputs))
                 :outputs [[id result]] :rows rows :residuals (update-vals saved class)}
        {:keys [forward backward transpose]} (lin/prepare program)]
    {:value (primal y) :saved saved :program program :transpose transpose
     :domain (mapv second (:inputs program))
     :forward #(forward saved %)
     :backward #(backward saved %)}))

(defn push [{:keys [domain forward value]} direction]
  (admit! (= domain (mapv class direction)) :direction)
  (or (first (forward direction)) (project (class value) 0.0)))

(defn pull [{:keys [backward value]} seed]
  (admit! (or (nil? seed) (= (class value) (class seed))) :seed)
  (backward [seed]))
