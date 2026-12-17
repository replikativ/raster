(ns joint-soac
  "A checked boundary to the inherited Pattern TypedSOAC map optimizer.
  Closed primitive equations only. Run after differentiation."
  (:require [joint :as j] [checked-ad :as ad]
            [raster.compiler.pass :as pass]
            [raster.compiler.passes.checkpoint :as cp] [joint-passes :as passes]
            [raster.compiler.passes.scan-fusion :as scans]
            [raster.compiler.ir.ordered :as ordered]
            [raster.compiler.ir.abstract-value :as av]
            [raster.compiler.ir.soac-dialect :as soac]
            [raster.compiler.passes.parallel.typed-soac-fusion :as fusion]))

(defn- value [i] (symbol (str "v" i)))

(defn export-maps [graph]
  (let [{:keys [nodes widths inputs outs]} (j/check graph)
        _ (ad/admit! (every? #(#{:input :add :multiply} (first %)) nodes) :soac-domain)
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
    (ordered/validate!
     (list 'soac-program
           (soac/default-program-facts
            {:inputs (mapv value inputs)
             :values (into {} (map-indexed (fn [i w] [(value i) (av/tensor {:dtype :double :shape [w]})])
                                            widths))
             :equations (zipmap (map second equations) (repeat (soac/default-equation-facts)))})
           equations (mapv value outs)))))

(defn- pack-rows
  "Keep distinct terminals and literal rows. Share identical SSA rows.
  A carry input is a shifted view of an emitted next state with the
  initial value at the boundary. Require a non-carry source to exclude
  circular views for tuple permutations."
  [[_ id ids [kind attrs arrays captures [_ params [_ locals body]]] :as equation]]
  (let [initial (:identities attrs)
        k (count initial)
        carries (subvec params 0 k)
        carry? (set carries)
        rows (set (filter symbol? (drop k body)))
        shifts (into {} (for [[x next init] (map vector carries body initial)
                              :when (and (rows x) (rows next) (not (carry? next)))]
                          [x [next init]]))
        keys (mapv (fn [i x] (if (and (>= i k) (symbol? x)) x i)) (range) body)
        order (vec (distinct (remove shifts keys)))
        positions (mapv (zipmap keys (range)) order)
        lambda (list 'lambda params (list 'region locals (mapv body positions)))]
    {:equation (if (= (count order) (count ids)) equation
                   (list '= id (mapv ids positions) (list kind attrs arrays captures lambda)))
     :physical order :logical keys :shifts shifts}))

(defn- lower-fold [emit env facts source]
  ;; Keep a closed V2 equation as the loop body. The temporary backend
  ;; represents a tuple of final carries as one packed scratch value.
  (let [{:keys [equation physical logical shifts]} (pack-rows source)
        [_ id results [_ attrs arrays captures]] equation
        inputs (vec (distinct (concat arrays captures (filter symbol? (:identities attrs)))))
        sub (list 'soac-program
                  {:inputs inputs :effects #{}
                   :values (select-keys (:values facts) (into inputs results))
                   :equations (select-keys (:equations facts) [id])}
                  [equation] results)
        packed (emit :fold (mapv env inputs) sub)
        widths (mapv #(j/width (get-in facts [:values %])) results)
        slots (if (= 1 (count results)) [packed]
                  (mapv #(emit :slice [packed] {:offset %1 :length %2})
                        (reductions + 0 widths) widths))
        views (reduce-kv
               (fn [ports x [next init]]
                 (let [edge (if (symbol? init) (env init)
                                (emit :constant [] {:length 1 :value init}))]
                   (assoc ports x (emit :shift [(ports next) edge] (:order attrs)))))
               (zipmap physical slots) shifts)]
    (mapv views logical)))

(defn- lower-segment [emit env [_ {:keys [inputs values]} _ outs :as sub]]
  (let [packed (emit :segment (mapv env inputs) sub)
        widths (mapv #(j/width (values %)) outs)]
    (into env (map (fn [x offset w] [x (emit :slice [packed] {:offset offset :length w})])
                   outs (reductions + 0 widths) widths))))

(defn- lower-checked
  "Lower checked V2 to the experimental array backend."
  [program regions]
  (let [[_ {:keys [inputs values] :as facts} body outputs] program]
    (j/program
     (mapv #(j/width (values %)) inputs)
     (fn [emit ids]
       (let [algebra {:select #(emit :select [%1 %2 %3] nil)
                      :plus #(emit :add [%1 %2] nil) :times #(emit :multiply [%1 %2] nil)}
             bind (fn [env [_ _ results [kind attrs arrays captures lambda] :as equation]]
                    (let [ids (case kind
                                (gather scatter-add)
                                [(emit (if (= kind 'gather) :indexed-gather :indexed-add)
                                       (mapv env arrays) (:groups attrs))]
                                (map scalar)
                                (ordered/region lambda
                                                (into (mapv env arrays)
                                                      (map #(emit :gather [(env %)]
                                                                  (j/projection 1 1 (:extent attrs))))
                                                      captures)
                                                (assoc algebra :constant
                                                       #(emit :constant [] {:length (:extent attrs) :value %})))
                                (reduce scan) (lower-fold emit env facts equation))]
                      (into env (zipmap results ids))))
             step (fn [env {:keys [equation program]}]
                    (if equation (bind env equation) (lower-segment emit env program)))
             env (if regions (reduce step (zipmap inputs ids) regions)
                     (reduce bind (zipmap inputs ids) body))]
         (mapv env outputs))))))

(defn lower-unfused
  "Reference path for measuring the effect of scan composition."
  [program]
  (lower-checked (ordered/validate! program) nil))

(defn lower [program]
  (lower-checked (scans/fuse program) nil))

(defn inspect-storage
  "Try full history first. Retry with local replay only on a capacity
  refusal. All attempts use identical fused equations and byte limits."
  [program budget]
  (let [fused (scans/fuse program)
        attempt (fn [mode regions]
                  (assoc (passes/inspect (lower-checked fused regions) {:array-budget-bytes budget})
                         :mode mode))
        full (attempt :retain nil)
        regions (when (= :array-budget (get-in full [:failure :declined]))
                  (cp/regions fused))
        replay (when (some :program regions) (attempt :replay regions))
        attempts (cond-> [full] replay (conj replay))]
    (assoc (peek attempts) :attempts attempts :regions (vec (keep :ids regions)))))

(defn verify-maps
  "Intern ordered arithmetic in a shared table for comparison ONLY.
  Accept new names and sharing. Reject reassociation, changed operands,
  input widths or output order. Only the rechecked graph can execute."
  [original candidate]
  (ad/admit! (every? #(#{:input :add :multiply} (first %)) (:nodes original)) :soac-domain)
  ;; The physical ABI packs scalars into a one-element plane. They
  ;; remain distinct from rank-one tensors at the rewrite boundary.
  (ad/admit! (every? #(= 1 (count (:shape %))) (vals (:values (second candidate)))) :soac-domain)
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
        imported (lower candidate)]
    (ad/admit! (every? #(#{:input :add :multiply} (first %)) (:nodes imported)) :soac-domain)
    (ad/admit! (= (number (j/check original)) (number imported)) :changed-arithmetic)
    imported))

(defn- legacy-fusion [[_ facts body outputs]]
  ;; Legacy fusion takes unique roots. The public ABI is an ordered
  ;; projection and two partial derivatives can denote the same value.
  (let [roots (vec (distinct outputs))
        projection (mapv (zipmap roots (range)) outputs)
        [candidate stats] (fusion/fusion-fixpoint (soac/make facts body roots))
        [tag facts body results] (soac/validate! candidate)]
    (ad/admit! (= (count roots) (count results)) :results)
    [(list tag facts body (mapv results projection)) stats]))

(def ^:private optimizer
  (pass/pipeline
   :equations [:graph]
   [{:pass :export :from :equations :to :typed-soac
     :reads [:graph] :options [] :provides [:program]
     :run (fn [{:keys [graph]} _] {:program (export-maps graph)})}
    {:pass :propose :from :typed-soac :to :candidate
     :reads [:program] :options [] :provides [:proposal]
     :run (fn [{:keys [program]} _] {:proposal (legacy-fusion program)})}
    {:pass :verify :from :candidate :to :equations
     :reads [:graph :program :proposal] :options [] :replaces [:graph]
     :provides [:graph :before :after :stats]
     :run (fn [{:keys [graph program proposal]} _]
            (let [[after stats] proposal]
              {:before program :after after :stats stats :graph (verify-maps graph after)}))}]))

(defn optimize
  ([g] (optimize g nil))
  ([g observe] (pass/run optimizer {:graph g} {} observe)))
