(ns raster.compiler.core.typed-values
  "Runs typed programs and compares what their trees say of a value with the
  value."
  (:require [typed.cljc.analyzer.ast :as ast]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.core.typed-source :as typed-source]))

(def ^:private observed (atom []))
(defn observe! [i v] (swap! observed conj [i v]) v)

(defn- of-kind?
  "Whether v is a value of kind k. A value of a class may be nil."
  [{:keys [tag none] :as k} v]
  (let [boxed (or (types/primitive-info (or (rule/held-carrier k) tag)) ({'boolean Boolean 'char Character} tag))]
    (cond boxed (= boxed (class v))
          (= 'void tag) (nil? v)
          none false
          :else (or (nil? v) (if-let [c (some-> tag rule/tag-class)] (instance? c v) true)))))

(defn- probed
  "The tree with every binding, call and conversion under `observe!`, and what
  `kind-of` tells of each. The bodies of array forms are typed code, which a
  call of an untyped function would change."
  [ast kind-of]
  (let [nodes (volatile! [])
        probe (fn [{:keys [form env] :as node} original]
                (vswap! nodes conj {:form form :kind (kind-of original)})
                {:op :invoke :form (list `observe! form) :env env
                 :fn {:op :var :form `observe!} :args [{:op :const :form (dec (count @nodes))} node]})
        walk (fn walk [{:keys [op kept] :as node}]
               (let [inner (cond (not= ::expansion/kept op) (ast/update-children node walk)
                                 (= 'dotimes kept) (-> node (update :outer (partial mapv walk))
                                                       (update-in [:scopes 0 :bodies] (partial mapv walk)))
                                 :else (update node :outer (partial mapv walk)))]
                 (cond (and (= :binding op) (:init node) (not= :letfn (:local node)))
                       (cond-> inner (not= `observe! (:form (:fn (:init inner)))) (assoc :init (probe (:init inner) (:init node))))
                       (#{:invoke :host-call :host-field :host-interop :new ::nodes/convert} op) (probe inner node)
                       :else inner)))]
    [(walk ast) @nodes]))

(defn wrong-types
  "Evaluates a checked program with `run`, a function of its source, and
  returns the values that are not of the kind that the tree gives them, with
  the number of values seen."
  [{:keys [ast kind-of]} run]
  (let [[ast nodes] (probed ast kind-of)]
    (reset! observed [])
    (run (typed-source/source {:ast ast}))
    {:seen (count @observed)
     :wrong (vec (distinct (for [[i v] @observed
                                 :let [{:keys [form kind]} (nth nodes i)] :when (not (of-kind? kind v))]
                             {:form form :kind kind :class (class v)})))}))
