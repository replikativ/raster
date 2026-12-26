(ns raster.compiler.core.typed-carries
  "The carries of a typed program's loops and folds. A carry is typed by its
  seed and its updates: the loop is checked again until the types it was
  checked with are those of its parts (design/v0.3/numerical-model.md,
  \"Literals\")."
  (:require [typed.cljc.analyzer.ast :as ast]
            [typed.cljc.checker.lex-env :as lex]
            [typed.cljc.checker.object-rep :as obj]
            [typed.cljc.checker.proposition-rep :as fl]
            [typed.cljc.checker.type-rep :as r]
            [raster.compiler.core.literal-rule :as rule :refer [carrier?]]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes :refer [check join-types type-of]])
  (:import [java.util IdentityHashMap]))

;; ================================================================
;; A loop is checked once for what the checker knows
;; ================================================================

(defn- names-in
  "The names an object, an alias or a proposition speaks of."
  [x]
  (cond (obj/Path? x) [(:id x)]
        (symbol? x) [x]
        (or (fl/TypeProposition? x) (fl/NotTypeProposition? x)) [(:id x)]
        (or (fl/AndProposition? x) (fl/OrProposition? x)) (mapcat names-in (:fs x))
        (fl/ImpProposition? x) (mapcat names-in [(:a x) (:c x)])))

(defn- known
  "What the checker knows of `names` under `opts`: their types and the
  propositions that speak of them, or of a name one of these speaks of. A
  constant is told from another by its bits."
  [names opts]
  (let [{:keys [l aliases props]} (lex/lexical-env opts)
        spoken (map (juxt identity names-in) props)
        reach (fn [names]
                (into names (concat (mapcat (comp names-in aliases) names)
                                    (mapcat (fn [[_ in]] (when (some names in) in)) spoken))))
        reached (loop [names (set names)]
                  (let [more (reach names)] (if (= more names) names (recur more))))
        exact (fn [t] (let [v (when (r/Value? t) (:val t))] (if (double? v) (Double/doubleToRawLongBits v) t)))]
    [(update-vals (select-keys l reached) exact) (select-keys aliases reached)
     (set (keep (fn [[prop in]] (when (some reached in) prop)) spoken))]))

(defn- names-read
  "The names under `opts` that a checked node reads."
  [node opts]
  (let [{:keys [l aliases]} (lex/lexical-env opts)]
    (into #{} (comp (mapcat #(cons (when (= :local (:op %)) (:name %)) (cons (::nodes/reads %) (::nodes/arrays %))))
                    (filter #(or (contains? l %) (contains? aliases %))))
          (tree-seq (comp seq ast/children) ast/children node))))

(defn remembered
  "The node that `check-carries` gives for a loop or fold, made once for what
  the checker knows of the names in it: every repeated check of a loop around
  it needs it again."
  [expr opts check-carries]
  (let [^IdentityHashMap checked (::remembered opts)
        {:keys [names nodes]} (.get checked expr)
        key (fn [names] [(::nodes/settling? opts) (known names opts)])
        [node log] (or (when names (get nodes (key names)))
                       (let [log (volatile! [])
                             node (check-carries (assoc opts ::nodes/log log))
                             names (or names (names-read node opts))]
                         (.put checked expr {:names names :nodes (assoc nodes (key names) [node @log])})
                         [node @log]))]
    (vswap! (::nodes/log opts) into log)
    node))

;; ================================================================
;; Settling
;; ================================================================

(defn- breadth
  "The place of a type in the order in which carries take theirs."
  [t opts]
  (let [{:keys [lit none tag]} (nodes/kind-of t opts)]
    (cond (or lit none) 0 (carrier? tag) (inc (rule/rank tag)) tag 5 :else 6)))

(def ^:private unstable (nodes/unknown-type :unstable-carry))

(defn- settle
  "Repeat the check of a loop or fold until its carries reproduce the types it
  was checked with. `step` checks it with the carries at `:types`, given or
  those of the seeds, and returns with them the `:parts` of each carry: the
  types of its seed and updates. Only these parts type a carry.

  A check only moves the carries that reach the narrowest type: a wider one
  may rest on a literal value that is about to get a type, and would then
  keep itself alive. Parts without a type count only once the others have
  settled, since they may still get one. A method missing at the settled
  carriers is what leaves a carry untyped, so it stays noted. Carries that
  come back to an earlier state without staying there are undecided. Types
  only widen otherwise, and few are wider than a given one, so no limit of
  steps is needed."
  [{:keys [form]} opts step]
  (loop [given nil, seen [], all? false, lost #{}]
    (let [log (volatile! [])
          untyped? #(:unknown (nodes/kind-of % opts))
          {:keys [types parts] :as run} (step (assoc opts ::nodes/log log ::nodes/settling? true) given)
          joined (fn [all?]
                   (map (fn [i t ps]
                          (let [typed (remove untyped? ps)]
                            (cond (lost i) unstable
                                  (or all? (= (count ps) (count typed))) (join-types ps opts)
                                  (untyped? t) (if (seq typed) (join-types typed opts) t)
                                  :else (join-types (cons t typed) opts))))
                        (range) types parts))
          moved (fn [all?]
                  (let [reached (joined all?)
                        width #(breadth % opts)
                        narrowest (reduce min 6 (map width (mapcat #(when (not= %1 %2) [%2]) types reached)))]
                    (mapv #(if (= narrowest (width %2)) %2 %1) types reached)))
          grown (moved all?)
          settled? (= types grown)
          earlier (.indexOf ^java.util.List seen grown)]
      (cond
        (and settled? (nil? given) (some untyped? types)) (recur types seen all? lost)
        (and settled? (= types (moved true)))
        (do (vswap! (::nodes/log opts) into @log)
            (doseq [[i t ps] (map vector (range) types parts)
                    :let [kinds (map #(nodes/kind-of % opts) ps)]
                    :when (and (untyped? t) (not-any? #{nodes/refused} ps) (or (lost i) (some :lit kinds)))]
              (nodes/note! opts (if (lost i) :unstable-carry :beside-unknown) form (first form) kinds))
            (if (or (::nodes/settling? opts) (not-any? (comp #{:constant-range :constant-inexact} :reason) @log))
              run
              (step opts types)))
        settled? (do (vswap! (::nodes/log opts) into (filter #(= :no-method (:reason %))) @log)
                     (recur (moved true) [types] true lost))
        (neg? earlier) (recur grown (conj seen types) all? lost)
        :else
        (let [cycle (conj (subvec seen earlier) types)
              moving (filter (fn [i] (apply not= (map #(nth % i) cycle))) (range (count types)))]
          (recur (reduce #(assoc %1 %2 unstable) grown moving) [] all? (into lost moving)))))))

(defn- seed-type
  "The type of a carry that only its seed has typed."
  [seed opts]
  (nodes/computed (type-of seed) opts))

(defn check-loop [{:keys [bindings body loop-id] :as node} opts]
  (let [bindings (mapv #(expansion/analyzed % opts) bindings)
        names (mapv :name bindings)
        seed-in (fn [opts given]
                  ;; A later initial value reads the slot of an earlier carry.
                  (first (reduce (fn [[seeds opts] [{:keys [name init]} i]]
                                   [(conj seeds (check init opts))
                                    (nodes/with-names opts [name] [(get given i (nodes/unknown-type :unsettled))])])
                                 [[] opts] (map vector bindings (range)))))
        {:keys [seeds types body updates]}
        (settle node opts
                (fn [opts given]
                  (let [seeds (seed-in opts given)
                        types (or given (mapv #(seed-type % opts) seeds))
                        updates (volatile! [])
                        body (check body (assoc (nodes/with-names opts names types)
                                                ::target {:loop-id loop-id :types types :updates updates}))]
                    {:types types :body body :updates @updates
                     :parts (apply mapv vector (map #(seed-type % opts) seeds) (map :parts @updates))
                     :seeds (mapv #(nodes/as-part %1 %2 opts) seeds types)})))
        refused? (or (some nodes/refused? seeds) (some :refused? updates))]
    (nodes/typed (assoc node :body body
                        :bindings (mapv #(nodes/typed (assoc %1 :init %2) %3) bindings seeds types))
                 (if refused? nodes/refused (type-of body)))))

(defn check-recur [{:keys [exprs loop-id] :as node} opts]
  (let [{:keys [types updates] :as target} (::target opts)
        args (mapv #(check % opts) exprs)
        parts (if (= loop-id (:loop-id target)) (mapv #(nodes/as-part %1 %2 opts) args types) args)]
    (when updates
      (vswap! updates conj {:parts (mapv #(seed-type % opts) args) :refused? (some nodes/refused? parts)}))
    (nodes/typed (assoc node :exprs parts) r/-nothing)))

(defn settle-fold
  "The `:seed` and the `:body` of a fold as parts of its carry `:type`. `seed`
  is checked; `names`, the carry first and then names of `types`, are those of
  `body`."
  [node seed names types body opts]
  (let [{[t] :types [seed body] :nodes}
        (settle node opts
                (fn [opts given]
                  (let [[t :as carry] (or given [(seed-type seed opts)])
                        update (check body (nodes/with-names opts names (cons t types)))]
                    {:types carry :parts [[(seed-type seed opts) (seed-type update opts)]]
                     :nodes [(nodes/as-part seed t opts) (nodes/as-part update t opts)]})))]
    {:seed seed :body body :type t :refused? (or (nodes/refused? seed) (nodes/refused? body))}))

;; ================================================================
;; Functions
;; ================================================================

(defn hint-type
  "The type a parameter or `this` is hinted with."
  [{:keys [form]} opts]
  (nodes/kind-type (rule/hint-kind *ns* (:tag (meta form))) opts))

(defn check-method
  "A method of a function whose parameters have `types`. `recur` rebinds them
  at these."
  [method types opts]
  (let [{:keys [params body loop-id] :as method} (expansion/analyzed method opts)
        params (mapv #(nodes/typed (expansion/analyzed %1 opts) %2) params types)
        body (check body (assoc (nodes/with-names opts (map :name params) types)
                                ::target {:loop-id loop-id :types types}))]
    (nodes/typed (assoc method :params params :body body) (type-of body))))
