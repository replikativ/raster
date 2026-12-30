(ns raster.compiler.passes.execution
  "Lower a checked workspace to one local, ordered command batch. Plans
  contain logical allocations and byte ranges, never pointers or leases.
  A provider can serialize all commands. Any weaker ordering must respect
  the waits and join every sink before publishing the results."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.launch :as launch]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.workspace :as workspace]))

(defn- conflicts? [[lo hi] [_ a b]]
  (and (< lo b) (< a hi)))

(defn- dependencies
  "Derive hazards after placement. An overwrite must wait for previous
  readers even if the overwritten value has a different name. Forget an
  access only when a later write covers its entire interval."
  [steps]
  (letfn [(step [[history waits sinks] i [views {:keys [parameters]}]]
            (let [uses (for [{:keys [kind name]} parameters
                             :when (not= :scalar kind)
                             :let [[root [lo hi]] (views name)]
                             :when (< lo hi)]
                         [root [lo hi] (if (= :input kind) :reads :writes)])
                  before (into (sorted-set)
                               (for [[root span mode] uses
                                     :let [{:keys [reads writes]} (history root)]
                                     access (if (= mode :reads) writes (concat reads writes))
                                     :when (conflicts? span access)]
                                 (first access)))
                  record (fn [history [root [lo hi] mode]]
                           (let [covered? (fn [[_ a b]] (<= lo a b hi))
                                 prune #(into [] (remove covered?) %)]
                             (-> (cond-> history
                                   (= mode :writes) (update-in [root :reads] prune)
                                   (= mode :writes) (update-in [root :writes] prune))
                                 (update-in [root mode] (fnil conj []) [i lo hi]))))]
              [(reduce record history uses) (conj waits (vec before))
               (conj (reduce disj sinks before) i)]))]
    (let [[_ waits sinks] (reduce-kv step [{} [] (sorted-set)] steps)]
      {:waits waits :sinks (vec sinks)})))

(defn- arguments [sizes views {:keys [parameters numbers]}]
  (mapv (fn [{:keys [name dtype kind]}]
          (cond
            (not= :scalar kind) (let [[root [lo]] (views name)] [:address root lo])
            (vector? name) [:literal dtype (sizes (second name))]
            (contains? numbers name) [:literal dtype (numbers name)]
            :else [:input dtype name]))
        parameters))

(defn plan
  "One plan per concrete shape and module. Command indices count only
  active launches. The first fresh allocation is the private workspace.
  Updates consume the original input leases, including for empty arrays."
  [{:keys [program] :as schedule} module sizes cut]
  (let [[_ {:keys [inputs destinations values where]}] program
        _ (schedule/check-cut cut)
        _ (when-not (and (map? sizes) (= (set (ir/sizes program)) (set (keys sizes))))
            (throw (ex-info "Incomplete shape binding" {:reason :size :sizes sizes})))
        _ (ir/flat-sizes values where [] [] sizes)
        {:keys [launches bytes outputs workspace offsets]} (workspace/plan schedule module sizes cut)
        arrays (filterv #(launch/buffer? schedule %) inputs)
        updated (set (vals destinations))
        fresh (into [:workspace] outputs)
        capacities (assoc (select-keys bytes (concat arrays outputs)) :workspace workspace)
        views (into (into {} (for [x (concat arrays outputs)] [x [x [0 (bytes x)]]]))
                    (for [[x start] offsets] [x [:workspace [start (+ start (bytes x))]]]))
        {:keys [waits sinks]} (dependencies (mapv #(vector views %) launches))]
    {:target (:target module) :views views :capacities capacities
     :reads (filterv (complement updated) arrays) :updates (filterv updated arrays)
     :fresh fresh :sinks sinks
     :commands (mapv (fn [launch deps]
                       {:launch launch :waits deps :args (arguments sizes views launch)})
                     launches waits)}))

(defn verify!
  "Check a proposed plan against the original schedule and module.
  A plan is local to that module and cannot identify its executable code."
  [candidate schedule module sizes cut]
  (let [checked (plan schedule module sizes cut)]
    (when-not (= candidate checked)
      (throw (ex-info "Stale execution plan" {:reason :execution})))
    checked))

(defn- relocated
  "Move each local view and argument onto the final root. Names inside
  a kernel stay local. Only the module key and the binding recipe cross
  the boundary."
  [slots batch inputs module-id {:keys [args fresh]}]
  (let [id (zipmap inputs args)
        place #(get slots % %)
        roots (into (update-vals id place) (zipmap (:fresh batch) (map place fresh)))
        views (update-vals (:views batch) (fn [[root span]] [(roots root) span]))
        relocate (fn [[kind x y :as arg]]
                   (case kind
                     :input [:input x (id y)]
                     :address [:address (roots x) y]
                     :literal arg))]
    (mapv (fn [{:keys [launch args]}]
            [views {:launch (assoc launch :callee module-id) :args (mapv relocate args)}])
          (:commands batch))))

(defn join
  "Compose checked immutable batches from scope/prepare. Scope inputs
  remain borrowed. Each private slot has one exclusive reservation and
  independent exports have their own. Recompute hazards globally,
  including writes that reuse an earlier call's workspace. Computed
  scalar ports must have been materialized by scope/prepare."
  [{:keys [batches ports abi] {:keys [slots inputs outputs external capacities calls bytes target]} :layout}]
  (let [given (set inputs)
        by-value? #(not (or (given %) (contains? bytes %)))]
    (if (some by-value? (concat outputs (mapcat :args calls)))
      {:declined :scalar-boundary}
      (let [items (into [] (mapcat (fn [{k :callee :as call}]
                                     (relocated slots (batches k) (ports k) (abi k) call))) calls)
            {:keys [waits sinks]} (dependencies (mapv (fn [[views cmd]] [views (:launch cmd)]) items))
            exports (into [] (comp (distinct) (remove given)) outputs)
            scratch (vec (range (count capacities)))]
        {:target target :sinks sinks :reads (filterv external inputs) :updates []
         :fresh (into scratch exports) :exports exports
         :capacities (into external (map-indexed vector capacities))
         :commands (mapv (fn [[_ cmd] deps] (assoc cmd :waits deps)) items waits)}))))
