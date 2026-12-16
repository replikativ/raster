(ns joint-soac
  "A checked boundary to the inherited Pattern TypedSOAC map optimizer.
  Closed primitive equations only. Run after differentiation."
  (:require [joint :as j] [checked-ad :as ad]
            [raster.compiler.pass :as pass]
            [raster.compiler.ir.abstract-value :as av]
            [raster.compiler.ir.soac-dialect :as soac]
            [raster.compiler.passes.parallel.typed-soac-fusion :as fusion]))

(defn- value [i] (symbol (str "v" i)))

(defn export-maps [graph]
  (let [{:keys [nodes widths inputs outs]} (j/check graph)
        _ (ad/admit! (and (every? #(#{:input :add :multiply} (first %)) nodes)
                          (= (count outs) (count (distinct outs)))) :soac-domain)
        equations
        (vec (keep-indexed
              (fn [i [op args]]
                (when-not (= op :input)
                  (let [ids (vec (distinct args))
                        params (mapv #(symbol (str "x" %)) ids)
                        expr (apply list (case op :add 'raster.numeric/+ :multiply 'raster.numeric/*)
                                    (map (zipmap ids params) args))]
                    (list '= (symbol (str "e" i)) [(value i)]
                          (list 'map {:index 'i :extent (widths i)} (mapv value ids) []
                                (soac/lambda-form params [expr]))))))
              nodes))]
    (soac/make
     (soac/default-program-facts
      {:inputs (mapv value inputs)
       :values (into {} (map-indexed (fn [i w] [(value i) (av/tensor {:dtype :double :shape [w]})])
                                      widths))
       :equations (zipmap (map second equations) (repeat (soac/default-equation-facts)))})
     equations (mapv value outs))))

(defn- read-region [emit args lambda]
  (let [{:keys [parameters locals body-results effect-results]} (soac/lambda-parts lambda)]
    (ad/admit! (and (not effect-results) (= (count args) (count parameters))) :region)
    (letfn [(term [env x]
              (if (contains? env x) (env x)
                  (do
                    (ad/admit! (and (seq? x) (= 3 (count x))) :scalar)
                    (emit (case (first x)
                            raster.numeric/+ :add
                            raster.numeric/* :multiply
                            (ad/admit! false :scalar))
                          (mapv #(term env %) (rest x)) nil))))]
      (let [env (reduce (fn [e {:keys [id dtype init]}]
                          (ad/admit! (= dtype :double) :carrier)
                          (assoc e id (term e init)))
                        (zipmap parameters args) locals)]
        (mapv #(term env %) body-results)))))

(defn- import-maps [program]
  (soac/validate! program)
  (let [{:keys [values inputs effects equations]} (soac/facts program)]
    (ad/admit! (and (empty? effects) (every? #(empty? (:effects %)) (vals equations))
                    (every? #(and (= :double (:dtype %)) (= 1 (count (:shape %)))
                                  (empty? (:effects %))) (vals values))) :soac-domain)
    (j/program
     (mapv #(first (:shape (values %))) inputs)
     (fn [emit ids]
       (let [bind (fn [env eq]
                    (let [{:keys [kind arrays captures lambda]} (soac/operation-parts eq)]
                      (ad/admit! (and (= 'map kind) (empty? captures)) :soac-domain)
                      (let [results (read-region emit (mapv env arrays) lambda)]
                        (ad/admit! (= (count results) (count (nth eq 2))) :results)
                        (into env (zipmap (nth eq 2) results)))))
             env (reduce bind (zipmap inputs ids) (soac/equations program))]
         (mapv env (soac/outputs program)))))))

(defn verify-maps
  "Intern ordered arithmetic in a shared table for comparison ONLY.
  Accept new names and sharing. Reject reassociation, changed operands,
  input widths or output order. Only the rechecked graph can execute."
  [original candidate]
  (ad/admit! (every? #(#{:input :add :multiply} (first %)) (:nodes original)) :soac-domain)
  (let [table (volatile! {})
        intern! (fn [term]
                  (or (get @table term)
                      (let [n (count @table)] (vswap! table assoc term n) n)))
        number (fn [{:keys [nodes inputs outs widths]}]
                 (let [ports (zipmap inputs (range))
                       ids (reduce-kv
                            (fn [v i [op args]]
                              (conj v (intern! (if (= op :input) [:input (ports i)]
                                                  [op (mapv v args)]))))
                            [] nodes)]
                   [(mapv widths inputs) (mapv ids outs)]))
        imported (import-maps candidate)]
    (ad/admit! (= (number (j/check original)) (number imported)) :changed-arithmetic)
    imported))

(def ^:private optimizer
  (pass/pipeline
   :equations [:graph]
   [{:pass :export :from :equations :to :typed-soac
     :reads [:graph] :options [] :provides [:program]
     :run (fn [{:keys [graph]} _] {:program (export-maps graph)})}
    {:pass :propose :from :typed-soac :to :candidate
     :reads [:program] :options [] :provides [:proposal]
     :run (fn [{:keys [program]} _] {:proposal (fusion/fusion-fixpoint program)})}
    {:pass :verify :from :candidate :to :equations
     :reads [:graph :program :proposal] :options [] :replaces [:graph]
     :provides [:graph :before :after :stats]
     :run (fn [{:keys [graph program proposal]} _]
            (let [[after stats] proposal]
              {:before program :after after :stats stats :graph (verify-maps graph after)}))}]))

(defn optimize
  ([g] (optimize g nil))
  ([g observe] (pass/run optimizer {:graph g} {} observe)))
