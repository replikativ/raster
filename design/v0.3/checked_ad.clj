(ns checked-ad
  "B2 executable oracle. Instrument the existing resolved interpreter. No new
  source parser, control-flow interpreter or production derivative registry."
  (:require [checked-frontend :as b]
            [raster.core :as r]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.resolved :as ir]
            [raster.numeric :as n]))

(defn- admit! [ok reason]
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
(defn- fp? [c] (or (= Double c) (= Float c)))
(defn- project [c x] (if (= c Float) (unchecked-float x) (double x)))

;; Edges have the form [source-id coefficient]. A nil coefficient is the
;; identity. A dynamic coefficient refers to a particular execution of a slot.
(defn- edges [op xs]
  (keep-indexed
   (fn [i x]
     (when (active? x)
       [(:id x) (when (= op :multiply) (nth xs (- 1 i)))]))
   xs))

(defn- compact [nodes result]
  ;; Discard dead linear work only after executing all strict primal calls.
  (loop [rows (rseq nodes) live #{result} out () saved {}]
    (if-let [[id carrier terms :as row] (first rows)]
      (if (live id)
        (let [coeffs (filter active? (map second terms))]
          (recur (next rows) (into live (map first terms))
                 (conj out [id carrier (mapv (fn [[src k]] [src (if (active? k) [:read (:id k)] k)]) terms)])
                 (into saved (map (juxt :id :value) coeffs))))
        (recur (next rows) live out saved))
      {:rows (vec out) :saved saved})))

(defn linearize [{:keys [owner lowered]} args]
  (let [{:keys [region sites parameters result]} lowered
        _ (admit! (me/source-entry-current? owner) :stale-source)
        _ (admit! (and (fp? result) (= parameters (mapv class args))
                       (every? #{Double Float Long Boolean} parameters)) :signature)
        inputs (mapv (fn [id x] (if (fp? (class x)) (->Active id x) x)) (range) args)
        nodes (volatile! [])
        targets (update-vals
                 sites
                 (fn [site]
                   (let [op (rule site) f (b/site-target site)]
                     (fn [& xs]
                       (let [v (apply f (mapv primal xs))
                             terms (when-not (#{:guard :passive} op) (vec (edges op xs)))]
                         (if (seq terms)
                           (let [id (+ (count inputs) (count @nodes))]
                             (vswap! nodes conj [id (class v) terms])
                             (->Active id v))
                           v))))))
        y (ir/interpret region targets inputs)
        _ (admit! (= result (class (primal y))) :result)
        id (when (active? y) (:id y))]
    (assoc (compact @nodes id) :value (primal y) :output id :parameters parameters
           :active (mapv :id (filter active? inputs)))))

(defn- scale [saved k seed]
  (cond (nil? k) seed
        (vector? k) (* (saved (second k)) seed)
        :else (* k seed)))

(defn push [{:keys [rows saved output active parameters value]} direction]
  (admit! (= (mapv parameters active) (mapv class direction)) :direction)
  (if (nil? output) (project (class value) 0.0)
      (get (reduce (fn [ds [id c terms]]
                     (assoc ds id (project c (reduce + (map (fn [[i k]] (scale saved k (ds i))) terms)))))
                   (zipmap active direction) rows) output)))

(defn pull [{:keys [rows saved output active parameters value]} seed]
  (admit! (or (nil? seed) (= (class value) (class seed))) :seed)
  (let [carriers (into (zipmap active (mapv parameters active)) (map (juxt first second) rows))
        back (fn [ds [id _ terms]]
               (if-some [dy (ds id)]
                 (reduce (fn [ds [i k]]
                           (let [c (carriers i) dx (project c (scale saved k dy))]
                             (assoc ds i (if-some [prev (ds i)] (project c (+ prev dx)) dx))))
                         (dissoc ds id) terms)
                 ds))
        grads (reduce back (if (and output (some? seed)) {output seed} {}) (rseq rows))]
    (mapv grads active)))
