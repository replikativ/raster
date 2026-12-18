(ns checked-array
  "Experimental bridge for a whole functional array method. A linked program
  is valid at the guard boundary. AOT source is a frozen specialization."
  (:require [raster.compiler.core.checked :as f] [checked-ad :as ad]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.ir.ordered :as ir]
            [raster.numeric :as n]
            [raster.compiler.core.tc-extensions :as tc]))

(defn- slot [i] (symbol (str "s" i)))

(defn- transition [dtype {:keys [params body]} ops scan?]
  (let [{:keys [bindings exit]} body
        result (slot (second exit))]
    (ad/admit! (= :return (first exit)) :control)
    (list 'lambda (mapv slot params)
          (list 'region
                (mapv (fn [[id [op arg xs]]]
                        (list 'let-value (slot id) dtype
                              (case op
                                :call (apply list (ops arg) (map slot xs))
                                :const (do (ad/admit! (ir/real-literal? arg) :constant) arg)
                                (ad/admit! false :control)))) bindings)
                (if scan? [result result] [result])))))

(defn- tensor [dtype shape]
  {:kind :tensor :shape shape :dtype dtype :effects #{} :representation {:kind :plain}})

(defn- bind [env binding id]
  (let [key (:atom binding)]
    (ad/admit! (and (= :binding (:op binding)) (instance? clojure.lang.Atom key)
                    (not (contains? env key))) :binder)
    (assoc env key {:binding binding :id id})))

(defn- local [env node]
  (let [id (:id (get env (:atom node)))]
    (ad/admit! (and (= :local (:op node)) id) :unbound)
    id))

(defn- compile-step [dtype program scan?]
  (ad/admit! (every? #{(symbol (name dtype))} (:tags program)) :scalar-type)
  (let [{:keys [region sites]} (f/specialize program)
        ops (update-vals sites
                         (fn [{:keys [var entry]}]
                           (case (n/floating-operation dtype var entry)
                             :add 'raster.numeric/+ :multiply 'raster.numeric/*
                             (ad/admit! false :missing-rule))))]
    {:region region :checks (mapv f/selection-check (vals sites))
     :lambda (transition dtype region ops scan?)}))

(defn- append-region
  [state env {step :body :keys [elements kind carry]}]
  (let [{:keys [extent values equations dtype]} @state
        shape #(:shape (values %))
        ports (mapv #(local env (get-in % [:init :args 0])) elements)
        params (into (if carry [carry] []) elements)
        program (f/import-open-body params step nil (comp :binding env))
        scalars (mapv (comp :id env) (:captures program))
        init (when carry
               (let [node (:init carry)]
                 (case (:op node)
                   :const (do (ad/admit! (ir/real-literal? (:val node)) :initial) (:val node))
                   :local (local env node)
                   (ad/admit! false :initial))))
        _ (ad/admit! (and (= (boolean carry) (not= kind :map))
                          (every? #(= [extent] (shape %)) ports)
                          (every? #(= [] (shape %)) scalars)
                          (or (not (symbol? init)) (= [] (shape init)))) :operands)
        {:keys [region checks lambda]} (compile-step dtype program (= :scan kind))
        i (count equations)
        id (symbol (str "e" i))
        row (symbol (str "row" i))
        final (symbol (str "end" i))
        results (case kind :map [row] :reduce [final] :scan [final row])
        attrs (cond-> {:index 'i :extent extent}
                carry (assoc :identities [init] :accumulators [(first (second lambda))]
                             :order :left :dtypes [dtype]))
        equation (list '= id results (list (symbol (name kind)) attrs ports scalars lambda))]
    (vswap! state (fn [s]
                    (-> s
                        (update :checks into checks)
                        (update :regions conj region)
                        (update :equations conj equation)
                        (cond-> carry (assoc-in [:values final] (tensor dtype []))
                                (not= kind :reduce) (assoc-in [:values row] (tensor dtype [extent]))))))
    (peek results)))

(defn- expression [state env node]
  ;; The checker owns each expansion. Its generated loops are opaque here.
  (if-let [region (tc/array-region node)]
    (append-region state env region)
    (case (:op node)
      :local (local env node)
      :do (do (ad/admit! (empty? (:statements node)) :statements)
              (expression state env (:ret node)))
      :let (let [_ (ad/admit! (not (::tc/array-region node)) :region-shape)
                 scope (reduce (fn [scope b]
                                 (bind scope b (expression state scope (:init b))))
                               env (:bindings node))]
             (expression state scope (:body node)))
      (ad/admit! false :array-expression))))

(defn stage
  "Stage checked array operations and sequential lexical bindings at a
  common extent. Scalar arguments and fold results are rank-zero ports."
  [source extent]
  (let [owner (f/lineage source)
        _ (ad/admit! (me/source-entry-current? owner) :stale-source)
        ast (f/checked source)
        [{:keys [params body]}] (:methods ast)
        tags (mapv inf/checked-node-tag params)
        [array-tag scalar-tag dtype] (if (some #{'floats} tags)
                                       ['floats 'float :float]
                                       ['doubles 'double :double])
        _ (ad/admit! (and (nat-int? extent) (= :fn (:op ast)) (= 1 (count (:methods ast)))
                          (not (:variadic? ast)) (some #{array-tag} tags)
                          (every? #{array-tag scalar-tag} tags) (= tags (:tags owner))) :array-signature)
        inputs (mapv #(symbol (str "a" %)) (range (count params)))
        env (reduce (fn [e [p id]] (bind e p id)) {} (map vector params inputs))
        state (volatile! {:extent extent :dtype dtype :regions [] :equations [] :checks []
                          :values (zipmap inputs (map #(tensor dtype (if (= scalar-tag %) [] [extent])) tags))})
        result (expression state env body)
        {:keys [regions equations values checks]} @state
        _ (ad/admit! (and (seq equations) (not (some #{result} inputs))
                          (= (if (empty? (:shape (values result))) scalar-tag array-tag)
                             (:return-tag owner))) :array-result)
        facts {:inputs inputs :values values :effects #{}
               :equations (zipmap (map second equations) (repeat {:effects #{} :aliases {}}))}
        program (ir/validate! (list 'soac-program facts equations [result]))
        guard! (fn []
                 (ad/admit! (me/source-entry-current? owner) :stale-source)
                 (ad/admit! (f/current-lookups? source) :stale-lookup)
                 (doseq [check checks] (check (vec (repeat 2 (ir/literal dtype 0))))))]
    (guard!)
    (cond-> {:guard! guard! :regions regions :program program}
      (= 1 (count regions)) (assoc :region (first regions)))))
