(ns raster.compiler.passes.scope
  "Compose checked invocations in one address space. Lexical names stay
  local. Storage belongs to a definition and follows every use across
  calls. Joinable calls exchange computed scalars through typed buffers."
  (:require [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.input-storage :as encoding]
            [raster.compiler.passes.execution :as execution]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.storage :as storage]))

(defn- check! [ok reason at]
  (when-not ok (throw (ex-info "Invalid resource scope" {:declined reason :at at}))))

(defn- interface [args]
  (check! (and (vector? args) (= 4 (count args))) :artifact args)
  (let [[schedule module sizes cut] args
        [_ {:keys [inputs values destinations]} _ outputs] (ir/bind-sizes (:program schedule) sizes)]
    (check! (nil? destinations) :destination destinations)
    {:inputs inputs :outputs outputs :target (:target module)
     :types (update-vals (select-keys values (concat inputs outputs))
                         #(select-keys % [:dtype :shape]))}))

(defn- bind [env names ids]
  (check! (and (vector? names) (= (count names) (count ids))) :arity names)
  (reduce (fn [env [x id]]
            (check! (and (or (symbol? x) (keyword? x) (nat-int? x) (vector? x)) (not (contains? env x))) :name x)
            (assoc env x id))
          env (map vector names ids)))

(defn- lookup [env names]
  (check! (and (vector? names) (every? #(contains? env %) names)) :unbound names)
  (mapv env names))

(defn- invoke [state path callee {:keys [inputs outputs types]} args]
  (let [i (count (:calls state))
        ids (bind {} inputs args)
        value #(get ids % [i %])
        entry {:path path :callee callee :args args :results (mapv value outputs)}
        record (fn [table facts]
                 (reduce-kv (fn [table x fact]
                              (let [id (value x)]
                                (check! (= fact (get table id fact)) :port [path x])
                                (assoc table id fact))) table facts))]
    [(-> state (update :calls conj entry) (update :types record types))
     (:results entry)]))

(defn- expand [interfaces state path scope args]
  (check! (and (map? scope) (= #{:inputs :calls :outputs} (set (keys scope)))
               (vector? (:calls scope))) :scope path)
  (let [[state env]
        (reduce-kv
         (fn [[state env] i call]
           (let [path (conj path i)]
             (check! (and (vector? call) (= 3 (count call))) :call path)
             (let [[names op refs] call
                   args (lookup env refs)
                   [state ids] (if (map? op)
                                 (expand interfaces state path op args)
                                 (do (check! (contains? interfaces op) :callee op)
                                     (invoke state path op (interfaces op) args)))]
               [state (bind env names ids)])))
         [state (bind {} (:inputs scope) args)] (:calls scope))]
    [state (lookup env (:outputs scope))]))

(defn- link [artifacts scope]
  (check! (and (map? artifacts) (every? keyword? (keys artifacts))
               (vector? (:inputs scope))) :scope scope)
  (let [interfaces (update-vals artifacts interface)
        target (:target (first (vals interfaces)))
        inputs (mapv #(vector :input %) (:inputs scope))
        [{:keys [types] :as state} outputs]
        (expand interfaces {:calls [] :types {}} [] scope inputs)]
    (check! (and (keyword? target)
                 (= 1 (count (set (map :target (vals interfaces)))))) :target (keys artifacts))
    (check! (every? types inputs) :untyped inputs)
    [(assoc state :target target :inputs inputs :outputs outputs) interfaces]))

(defn- annotate [linked encodings]
  (check! (map? encodings) :input-storage encodings)
  (reduce-kv (fn [state x storage]
               (let [id [:input x] fact (get-in state [:types id])]
                 (check! fact :input-storage x)
                 (encoding/byte-count storage fact)
                 (assoc-in state [:types id :storage] storage)))
             linked encodings))

(defn- convention [callee indirect encodings]
  (if (or (seq indirect) (seq encodings))
    {:leaf callee :resident-scalars indirect :input-storage encodings}
    callee))

(defn- variants
  "Bind physical input conventions only after linking lexical aliases."
  [{:keys [calls types inputs outputs]} interfaces resident?]
  (let [live (into (set outputs) (mapcat :args) calls)
        resident (if resident?
                   (into #{} (comp (remove (set inputs)) (filter #(empty? (:shape (types %))))) live)
                   #{})]
    (mapv (fn [{:keys [callee args results]}]
            (let [{:keys [inputs outputs]} (interfaces callee)
                  ports (zipmap (concat inputs outputs) (concat args results))
                  indirect (into #{} (keep (fn [[name id]] (when (resident id) name))) ports)
                  encodings (into {} (for [[name id] (zipmap inputs args)
                                           :let [storage (:storage (types id))] :when storage]
                                       [name storage]))]
              (convention callee indirect encodings)))
          calls)))

(defn- leaf [key] (get key :leaf key))

(defn- specialize [artifacts interfaces conventions]
  ;; Result buffers change placement but leave the input ABI unchanged.
  (let [ports (into {} (for [k conventions] [k (:inputs (interfaces (leaf k)))]))
        abi (into {} (for [[k inputs] ports]
                       [k (convention (leaf k) (into #{} (filter (set inputs)) (:resident-scalars k))
                                      (:input-storage k))]))
        schedule-for (fn [k] (merge (first (artifacts (leaf k)))
                                    (when (map? k) (dissoc k :leaf))))
        modules (into {}
                      (for [id (distinct (vals abi))
                            :let [module (second (artifacts (leaf id)))
                                  m (if (keyword? id) module
                                        (kernel/module (schedule-for id) (:target module) (:width module)))]]
                        (do (check! (not (:declined m)) :module m) [id m])))
        batches (into {}
                      (for [k conventions :let [[_ _ sizes cut] (artifacts (leaf k))]]
                        [k (execution/plan (schedule-for k) (modules (abi k)) sizes cut)]))]
    {:ports ports :abi abi :modules modules :batches batches
     :leaves (zipmap conventions (map leaf conventions))
     :resident-scalars? (boolean (some (comp seq :resident-scalars) conventions))}))

(defn- demand [artifacts scope resident? encodings]
  (let [[state interfaces] (link artifacts scope)
        {:keys [calls inputs outputs] :as linked} (annotate state encodings)
        choices (variants linked interfaces resident?)
        {:keys [ports batches] :as physical} (specialize artifacts interfaces (distinct choices))
        place (fn [[calls bytes] i {:keys [args] :as call}]
                (let [k (choices i)
                      {:keys [fresh capacities]} (batches k)
                      given (zipmap (ports k) args)
                      value #(get given % [i %])
                      record (fn [m name n]
                               (let [id (value name)]
                                 (check! (= n (get m id n)) :capacity id)
                                 (assoc m id n)))]
                  [(conj calls (assoc call :callee k :fresh (mapv value fresh)))
                   (reduce-kv record bytes capacities)]))
        [calls bytes] (reduce-kv place [[] {}] calls)]
    [(assoc linked :calls calls :bytes bytes :external (select-keys bytes (concat inputs outputs)))
     physical]))

(defn- private-values [{:keys [outputs calls]}]
  ;; Each caller-visible array has an independent root. A repeated result
  ;; or a returned input keeps the original identity, even across scopes.
  (into [] (comp (mapcat :fresh) (remove (set outputs))) calls))

(defn- placement [{:keys [calls bytes] :as demand} last-use]
  ;; Give simultaneous definitions consecutive positions. Keep every
  ;; operand and result through the final position of the same call.
  (let [ids (private-values demand)
        positions (zipmap ids (range))
        ;; Every batch has a private workspace, including empty batches.
        ends (mapv #(apply max (keep positions (:fresh %))) calls)
        intervals (mapv (fn [id] [(positions id) (ends (last-use id)) (max 1 (bytes id))]) ids)
        {:keys [slots buffers]} (storage/allocate intervals true)]
    {:slots (zipmap ids (map slots (range (count ids))))
     :capacities (mapv second buffers)}))

(defn- replay!
  "Reserve every destination before checking the reads. An overwritten
  version must never be read, even by a sibling in a later scope."
  [{:keys [calls bytes] :as demand} {:keys [slots capacities] :as layout}]
  (let [ids (private-values demand)]
    (check! (and (map? slots) (vector? capacities) (every? pos-int? capacities)
                 (= (set ids) (set (keys slots)))
                 (every? #(and (nat-int? %) (< % (count capacities))) (vals slots))) :layout layout)
    (doseq [[id slot] slots]
      (check! (<= (bytes id) (capacities slot)) :capacity id))
    (reduce (fn [owners {:keys [args fresh path]}]
              (let [writes (filterv slots fresh)
                    next (reduce #(assoc %1 (slots %2) %2) owners writes)]
                (doseq [id (concat writes args) :when (slots id)]
                  (check! (= id (next (slots id))) :overlap [path id]))
                next))
            {} calls)
    (check! (= (count capacities) (count (set (vals slots)))) :unused-slot capacities)
    layout))

(defn prepare
  "Build one layout and its local batches together. With resident? true,
  route computed rank-zero ports through buffers for joined execution.
  The default ordered convention copies scalar results out of workspace."
  ([artifacts scope] (prepare artifacts scope false))
  ([artifacts scope resident?] (prepare artifacts scope resident? {}))
  ([artifacts scope resident? encodings]
   (let [[d physical] (demand artifacts scope resident? encodings)
         calls (:calls d)
         last-use (reduce-kv (fn [m i {:keys [args results fresh]}]
                               (reduce #(assoc %1 %2 i) m (concat args results [(first fresh)])))
                             {} calls)
         layout (merge d (replay! d (placement d last-use)))
         ;; The local batch retires its own workspace after copying scalars.
         kept (set (concat (:inputs d) (:outputs d) (map (comp first :fresh) calls)))
         retire (reduce-kv (fn [v id i] (if (kept id) v (update v i conj id)))
                           (vec (repeat (count calls) [])) last-use)]
     (assoc physical :layout layout :retire retire))))

(defn plan
  "Artifacts map keywords to [schedule module sizes cut]. A scope has
  :inputs, :calls of [results keyword-or-scope arguments] and :outputs.
  Return required logical byte capacities. Reserve distinct roots for
  :external, one per private slot in :capacities. Round per provider."
  [artifacts scope]
  (:layout (prepare artifacts scope)))

(defn verify!
  "Reconstruct all ports and uses from the original trusted compilation.
  A different safe slot assignment is legal."
  ([candidate artifacts scope] (verify! candidate artifacts scope false))
  ([candidate artifacts scope resident?] (verify! candidate artifacts scope resident? {}))
  ([candidate artifacts scope resident? encodings]
   (check! (and (map? candidate) (not (sorted? candidate)) (map? (:slots candidate))) :layout nil)
   (let [[d] (demand artifacts scope resident? encodings)
         layout {:slots (into {} (:slots candidate)) :capacities (:capacities candidate)}]
     (check! (= d (dissoc candidate :slots :capacities)) :stale nil)
     (merge d (replay! d layout)))))

(defn- pullback-tree
  [{:keys [mode forward backward borrowed retained saved seeds]} pulls escape?]
  (check! backward :pullback mode)
  (let [inputs (:inputs (second forward))
        outputs (last forward)
        captures (vec (concat borrowed retained saved))
        _ (check! (= (into captures seeds) (:inputs (second backward))) :captures captures)
        ;; Output occurrences can repeat and can return an input. Give
        ;; them local names then project captures through the same ports.
        names (vec (range (count outputs)))
        value (merge (zipmap outputs names) (zipmap inputs inputs))
        primal (subvec names 0 (- (count outputs) (count saved)))
        group (fn [role i xs] (mapv #(vector role i %) (range (count xs))))
        held (group :capture 0 captures)
        seed #(group :seed % seeds)
        grads #(group :gradient % (last backward))
        fwd {:inputs inputs :calls [[names :forward inputs]]
             :outputs (into primal (map value) captures)}]
    {:mode mode :programs {:forward forward :backward backward}
     :scope {:inputs (into inputs (mapcat seed) (range pulls))
             :calls (into [[(into primal held) fwd inputs]]
                          (for [i (range pulls)]
                            [(grads i) :backward (into held (seed i))]))
             :outputs (cond-> (into primal (mapcat grads) (range pulls)) escape? (into held))}}))

(defn pullbacks
  "Lazy scope alternatives for one concrete program, in delayed-options
  order. Lower each candidate's :programs under the corresponding keys.
  Supply primal arguments then one group of seeds for each pull. Returns
  primal results, each group of gradients and, if escaping, captures in
  backward input order. With zero pulls, export a delayed environment.
  Bind sizes before splitting, even if the seed alone fixes no extent."
  [program options pulls escape?]
  (check! (ir/concrete? program) :symbolic-extent (ir/sizes program))
  (check! (and (nat-int? pulls) (boolean? escape?) (or escape? (pos? pulls))) :pullback pulls)
  (map #(pullback-tree % pulls escape?) (reverse/delayed-options program options)))
