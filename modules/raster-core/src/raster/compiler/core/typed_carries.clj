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
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes :refer [check type-of]])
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
  constant is told from another by its bits, and a check while carries settle
  from the last one."
  [names opts]
  (let [{:keys [l aliases props]} (lex/lexical-env opts)
        spoken (map (juxt identity names-in) props)
        reach (fn [names]
                (into names (concat (mapcat (comp names-in aliases) names)
                                    (mapcat (fn [[_ in]] (when (some names in) in)) spoken))))
        reached (loop [names (set names)]
                  (let [more (reach names)] (if (= more names) names (recur more))))
        exact (fn [t] (let [v (when (r/Value? t) (:val t))] (if (double? v) (Double/doubleToRawLongBits v) t)))]
    [(::nodes/settling? opts) (update-vals (select-keys l reached) exact) (select-keys aliases reached)
     (set (keep (fn [[prop in]] (when (some reached in) prop)) spoken))]))

(defn remembered
  "The node that `check-carries` gives for a loop or fold, made once for what
  the checker knows of the names it looks up: every repeated check of a loop
  around it needs it again."
  [expr opts check-carries]
  (let [^IdentityHashMap checked (::remembered opts)
        results (.get checked expr)
        {:keys [node log names]}
        (or (some (fn [[names by-known]] (get by-known (known names opts))) results)
            (let [log (volatile! []), looked-up (volatile! #{})
                  node (check-carries (assoc opts ::nodes/log log ::nodes/looked-up looked-up))
                  {:keys [l aliases]} (lex/lexical-env opts)
                  names (into #{} (filter #(or (contains? l %) (contains? aliases %))) @looked-up)
                  result {:node node :log @log :names names}]
              (.put checked expr (assoc-in results [names (known names opts)] result))
              result))]
    (vswap! (::nodes/log opts) into log)
    (nodes/looked-up! opts names)
    node))

;; ================================================================
;; Settling
;; ================================================================

(defn- settle
  "Repeat the check of a loop or fold with n carries until these have the types
  of their parts (`rule/next-round`), and return the last check. `step` checks
  it with carries of given types, and returns with the rest the `:values` of
  each, which are its checked seed and updates. A carry is named by the loops
  around and its place, so that names of nested loops differ and those of a
  loop that is checked again do not.

  Only the notes of the last check count. But a carry that loses its type
  for want of a method leaves later checks with other operands for the call,
  so that note stays."
  [{:keys [form]} n opts step]
  (loop [state (rule/first-round (mapv #(str (::depth opts 0) "." %) (range n))), kept []]
    (let [log (volatile! [])
          carries (mapv rule/carry-kind (:carries state))
          types (mapv #(nodes/carry-type % opts) carries)
          opts (update opts ::depth (fnil inc 0))
          run (step (assoc opts ::nodes/log log ::nodes/settling? true) types)
          part #(nodes/carry-kind (nodes/computed (type-of %) opts) opts)
          parts (mapv #(mapv part %) (:values run))
          {:keys [settled?] :as after} (rule/next-round state parts #(nodes/class-union % opts))
          untyped #(count (filter :unknown %))]
      (if-not settled?
        (recur after (cond->> kept
                       (< (untyped (:carries state)) (untyped (:carries after)))
                       (into (filterv (comp #{:no-method :decimal-at-integer} :reason) @log))))
        (let [refused? (some (comp #{:constant-range :constant-inexact} :reason) @log)
              again? (and refused? (not (::nodes/settling? opts)))
              _ (vreset! log (if again? [] @log))
              run (if again? (step (assoc opts ::nodes/log log) types) run)
              noted (set (map (juxt :reason :form) @log))]
          (vswap! (::nodes/log opts) into (concat (remove (comp noted (juxt :reason :form)) kept) @log))
          (doseq [[carry ps] (map vector carries parts) :let [reason (rule/carry-note carry ps)] :when reason]
            (nodes/note! opts reason form (first form) ps))
          run)))))

(defn check-loop [{:keys [bindings body loop-id] :as node} opts]
  (let [bindings (mapv #(expansion/analyzed % opts) bindings)
        names (mapv :name bindings)
        {:keys [seeds types body updates]}
        (settle node (count bindings) opts
                (fn [opts types]
                  (let [;; A later initial value reads the slot of an earlier carry.
                        seeds (mapv (fn [i {:keys [init]}] (check init (nodes/with-names opts (take i names) (take i types))))
                                    (range) bindings)
                        updates (volatile! [])
                        body (check body (assoc (nodes/with-names opts names types)
                                                ::target {:loop-id loop-id :types types :updates updates}))]
                    {:types types :body body :updates @updates
                     :values (apply mapv vector seeds (map :values @updates))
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
      (vswap! updates conj {:values args :refused? (some nodes/refused? parts)}))
    (nodes/typed (assoc node :exprs parts) r/-nothing)))

(defn settle-fold
  "The `:seed` and the `:body` of a fold as parts of its carry `:type`. `seed`
  is checked; `names`, the carry first and then names of `types`, are those of
  `body`."
  [node seed names types body opts]
  (let [{t :type [seed body] :nodes}
        (settle node 1 opts
                (fn [opts [t]]
                  (let [update (check body (nodes/with-names opts names (cons t types)))]
                    {:type t :values [[seed update]]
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
