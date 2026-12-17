(ns checked-array
  "Experimental bridge for a whole functional array method. A linked program
  is valid at the guard boundary. AOT source is a frozen specialization."
  (:require [checked-frontend :as f] [checked-ad :as ad]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.ir.ordered :as ir]
            [raster.numeric :as n]))

(defn- slot [i] (symbol (str "s" i)))

(defn- transition [{:keys [params body]} ops scan?]
  (let [{:keys [bindings exit]} body
        result (slot (second exit))]
    (ad/admit! (= :return (first exit)) :control)
    (list 'lambda (mapv slot params)
          (list 'region
                (mapv (fn [[id [op arg xs]]]
                        (list 'let-value (slot id) :double
                              (case op
                                :call (apply list (ops arg) (map slot xs))
                                :const (do (ad/admit! (double? arg) :constant) arg)
                                (ad/admit! false :control)))) bindings)
                (if scan? [result result] [result])))))

(defn- ordered [kind extent inputs ports init lambda]
  (let [array {:kind :tensor :shape [extent] :dtype :double
               :representation {:kind :plain} :effects #{}}
        results (case kind :map '[rows] :reduce '[final] :scan '[final rows])
        attrs (cond-> {:index 'i :extent extent}
                (not= kind :map) (assoc :identities [init] :accumulators [(first (second lambda))]
                                  :order :left :dtypes [:double]))
        values (cond-> (zipmap (into inputs results) (repeat array))
                 (not= kind :map) (assoc-in ['final :shape] []))]
    (ir/validate!
     (list 'soac-program {:inputs inputs :values values :effects #{}
                          :equations {'step {:effects #{} :aliases {}}}}
           [(list '= 'step results (list (symbol (name kind)) attrs ports [] lambda))]
           [(peek results)]))))

(defn stage
  "Stage a single backing method at a known, common input length. The
  checked combinator binds element slots by identity, including permutations."
  [source extent]
  (let [owner (f/lineage source)
        _ (ad/admit! (me/source-entry-current? owner) :stale-source)
        ast (f/checked source)
        [{:keys [params body]}] (:methods ast)
        {step :body :keys [elements kind carry]}
        (get-in body [:ret :raster.compiler.core.tc-extensions/array-region])
        init (:init carry)
        inputs (mapv #(symbol (str "a" %)) (range (count params)))
        env (zipmap (map :atom params) inputs)
        ports (mapv #(get env (get-in % [:init :args 0 :atom])) elements)
        scalar-params (into (if carry [carry] []) elements)]
    (ad/admit! (and (nat-int? extent) (= 1 (count (:methods ast)))
                    (= :do (:op body)) (empty? (:statements body)) step
                    (seq params) (= (count inputs) (count ports)) (= (set inputs) (set ports))
                    (every? #(= 'doubles (inf/checked-node-tag %)) params)
                    (= (vec (repeat (count params) 'doubles)) (:tags owner))
                    (= (if (= kind :reduce) 'double 'doubles) (:return-tag owner))
                    (or (= kind :map) (and (= :const (:op init)) (double? (:val init)))))
               :array-signature)
    (let [program (f/import-body scalar-params step nil)
          _ (ad/admit! (every? #{'double} (:tags program)) :scalar-type)
          {:keys [region sites]} (f/specialize program)
          ops (update-vals sites
                           (fn [{:keys [var entry]}]
                             (case (n/double-operation var entry)
                               :add 'raster.numeric/+ :multiply 'raster.numeric/*
                               (ad/admit! false :missing-rule))))
          checks (mapv f/selection-check (vals sites))
          guard! (fn []
                   (ad/admit! (me/source-entry-current? owner) :stale-source)
                   (ad/admit! (f/current-lookups? source) :stale-lookup)
                   (doseq [check checks] (check [0.0 0.0])))]
      (guard!)
      {:guard! guard! :region region
       :program (ordered kind extent inputs ports (:val init)
                         (transition region ops (= kind :scan)))})))
