(ns raster.compiler.core.checked-jvm
  "Test support, outside the jar (B2): the differential JVM
  consumer of raster.compiler.core.checked. It links, emits and inlines
  checked programs for comparison only."
  (:require [raster.types.promote :as promote]
            [raster.compiler.core.checked :as c]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.resolved :as ir]
            [raster.compiler.core.types :as types]))

;; Declines share the importer's ex-data shape.
(def ^:private require! #'c/require!)

(defn- link [{:keys [guard entry] :as site}]
  (let [check (c/selection-check site)
        target (or (:typed-target-fn entry) (:target-fn entry))]
    (fn [& values]
      (check values)
      (when-not guard (apply target values)))))

(defn- bind-token [{:keys [token conversion]} f]
  (if-not conversion f
    (fn [v]
      (require! (identical? token (promote/type-tag (types/primitive-info (second conversion))))
                :stale-conversion nil)
      (f token v))))

(defn site-target [s]
  (bind-token s (or (:target s) (link s))))

(defn emit-jvm [{:keys [region sites]}]
  ;; Only generated locals, validated constants and control reach eval.
  ;; Capture functions as values so neither user names nor source forms are emitted.
  (let [ids (vec (ir/validate! region))
        locals (mapv (fn [_] (gensym "arg")) (:params region))
        targets (zipmap ids (repeatedly #(gensym "callee")))
        body (#'ir/emit* region targets locals)
        factory (binding [*ns* (the-ns 'raster.compiler.core.checked-jvm)]
                  (eval (list 'fn [(mapv targets ids)] (list 'fn locals body))))]
    (factory (mapv (comp site-target sites) ids))))

(defn- rewrite-block
  "Total traversal of validated V1 slots and sites. The replacement operation
  is already scoped and is never revisited during the same pass."
  [body slot call]
  (letfn [(block [{:keys [bindings exit]}]
            {:bindings (mapv (fn [[id [op arg ids :as rhs]]]
                               [(slot id) (case op
                                            :const rhs
                                            :block [:block (block arg)]
                                            :call (call arg (mapv slot ids)))])
                             bindings)
             :exit (let [[kind arg a b] exit]
                     (case kind
                       :return [:return (slot arg)]
                       :recur [:recur (mapv slot arg)]
                       :if [:if (slot arg) (block a) (block b)]
                       :loop [:loop (mapv slot arg) (mapv slot a) (block b)]))})]
    (block body)))

(defn- inline-selected
  "B2 experiment. Inline one named definition at matching sites, one level.
  Keep dispatch and source guards at the original point after argument evaluation."
  [program v]
  (let [owner (c/lineage v)
        _ (require! (and (me/source-entry-current? owner) (not (dispatch/no-inline? v)))
                    :inline-source nil)
        callee (c/specialize (c/verify-abi (c/import-region (c/checked v)) (meta v)))
        tags (volatile! (:tags program))
        sites (volatile! (:sites program))
        splice
        (fn [id args]
          (let [{:keys [entry result conversion] :as call} (get (:sites program) id)]
            (if-not (and entry (not conversion)
                         (= (symbol v) (:implementation call))
                         (identical? (:source-root owner) (:target-fn entry)))
              [:call id args]
              (let [base (count @tags)
                    slot #(+ base %)
                    site #(keyword (str "inline-" base) (name %))
                    guard-slot (+ base (count (:tags callee)))
                    {:keys [params body]} (:region callee)]
                (require! (and (= (:tags owner) (:args call))
                               (= (:return-tag owner) ((:tags program) result))
                               (not (dispatch/no-inline? (:var call)))) :inline-signature nil)
                (vswap! tags into (conj (:tags callee) nil))
                (vswap! sites assoc id (assoc call :guard owner :result guard-slot))
                (doseq [[k s] (:sites callee)]
                  (vswap! sites assoc (site k) (-> s (update :arguments #(mapv slot %))
                                                   (update :result slot))))
                ;; The local loop binds parameters simultaneously, including
                ;; repeated arguments, and owns any method-level recur.
                [:block {:bindings [[guard-slot [:call id args]]]
                         :exit [:loop (mapv slot params) args
                                (rewrite-block body slot (fn [k xs] [:call (site k) xs]))]}]))))
        region (update (:region program) :body rewrite-block identity splice)]
    (require! (> (count @tags) (count (:tags program))) :inline-miss nil)
    (require! (= (set (keys @sites)) (ir/validate! region)) :sites nil)
    (assoc program :region region :tags @tags :sites @sites)))

(defn- prepare* [v transform]
  (try
    (let [owner (c/lineage v)
          _ (require! (me/source-entry-current? owner) :source nil)
          program (c/verify-abi (c/import-region (c/checked v)) (meta v))
          selected (c/specialize program)
          lowered (transform selected)
          compiled (emit-jvm lowered)
          targets (update-vals (:sites selected) #(bind-token % (or (:target %) (:var %))))
          wrap (fn [f]
                 (fn [& xs]
                   (require! (me/source-entry-current? owner) :stale-source nil)
                   (require! (= (:parameters program) (mapv class xs)) :argument-class nil)
                   (let [value (apply f xs)]
                     (require! (= (:result program) (class value)) :result-class nil)
                     value)))]
      {:program program :lowered lowered :owner owner
       :reference (wrap (fn [& xs] (ir/interpret (:region program) targets xs)))
       :jvm (wrap compiled)})
    (catch clojure.lang.ExceptionInfo e
      (if (:declined (ex-data e)) (ex-data e) (throw e)))))

(defn prepare [v] (prepare* v identity))

(defn prepare-inline [v callee]
  (prepare* v #(inline-selected % callee)))
