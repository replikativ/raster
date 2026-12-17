(ns joint-ordered
  "Ordered IR lowering shared by the isolated CPU path and legacy comparisons."
  (:require [joint :as j] [checked-ad :as ad]
            [raster.compiler.passes.checkpoint :as cp] [joint-passes :as passes]
            [raster.compiler.passes.scan-fusion :as scans]
            [raster.compiler.ir.ordered :as ordered]))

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
                  (passes/storage-attempts (lower-checked fused regions) budget mode))
        full (attempt :retain nil)
        regions (when (= :array-budget (get-in (peek full) [:failure :declined]))
                  (cp/regions fused))
        attempts (cond-> full (some :program regions) (into (attempt :replay regions)))]
    (assoc (peek attempts) :attempts attempts :regions (vec (keep :ids regions)))))
