(ns joint-ordered
  "Ordered IR lowering shared by the isolated CPU path and legacy comparisons."
  (:require [joint :as j] [joint-plan :as jp]
            [raster.compiler.passes.reverse :as rev] [checked-ad :as ad]
            [raster.compiler.passes.checkpoint :as cp] [joint-passes :as passes]
            [raster.compiler.passes.fusion :as scans]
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
    ;; Values only: this backend would compute a placed row out of place.
    (ad/admit! (nil? (:destinations facts)) :destination)
    (ad/admit! (ordered/single-carrier facts) :mixed-carrier)
    (ad/admit! (or (= :double (ordered/single-carrier facts))
                   (every? #(= :float (:dtype %)) (vals values))) :precision)
    (j/extend-graph
     {:nodes [] :dtype (ordered/single-carrier facts)}
     (fn [emit]
       (let [ids (mapv #(emit :input [] (j/width (values %))) inputs)
             ;; The experimental backend knows two operations. Decline the rest.
             algebra {:select (fn [flag yes no _] (emit :select [flag yes no] nil))
                      :convert (fn [& _] (ad/admit! false :mixed-carrier))
                      :apply (fn [op args _]
                               (emit (case op
                                       raster.numeric/+ :add raster.numeric/* :multiply
                                       (throw (ex-info "No lowering" {:declined :operation :op op})))
                                     args nil))}
             bind (fn [env [_ _ results [kind attrs arrays captures lambda] :as equation]]
                    (let [ids (case kind
                                (gather scatter-add)
                                [(emit (if (= kind 'gather) :indexed-gather :indexed-add)
                                       (mapv env arrays) (:groups attrs))]
                                (map scalar)
                                (ordered/region lambda (ordered/parameter-dtypes values equation)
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

(defn placed
  "Bind physical input encodings by logical SSA name after arithmetic and
  private scratch planning. Encoded loads need no temporary array."
  [program budget encodings]
  (let [{:keys [plan failure]} (inspect-storage program budget)]
    (when-not plan (throw (ex-info "Placement declined" failure)))
    (jp/bind-inputs plan (:inputs (second program)) encodings)))

(defn- delayed-plan [{:keys [forward backward borrowed retained saved mode]} budget encodings]
  (ad/admit! backward :no-gradient)
  (let [layout (jp/delayed-layout (placed forward budget encodings) (placed backward budget {})
                                  (:inputs (second forward)) (last forward)
                                  (vec (concat borrowed retained saved)))]
    (assoc layout :mode mode :borrowed borrowed :retained retained :saved saved)))

(defn delayed
  "Per-lane budgets for packed roots surviving until the pullback and
  private kernel arrays. Retain first. Replay only after a capacity refusal."
  [program {:keys [resident-budget-bytes array-budget-bytes] :as options
            :or {resident-budget-bytes Long/MAX_VALUE array-budget-bytes passes/array-limit}}]
  (ad/admit! (and (nat-int? resident-budget-bytes) (nat-int? array-budget-bytes)
                  (every? #{:wrt :resident-budget-bytes :array-budget-bytes :input-encodings} (keys options))) :budget)
  (loop [plans (rev/delayed-options program (select-keys options [:wrt])) attempts []]
    (let [choice (first plans)
          attempt (try
                    (let [p (delayed-plan choice (min array-budget-bytes passes/array-limit)
                                          (:input-encodings options {}))]
                      (if (<= (:resident-bytes p) resident-budget-bytes)
                        {:plan p}
                        {:declined :resident-budget :required (:resident-bytes p)
                         :available resident-budget-bytes}))
                    (catch clojure.lang.ExceptionInfo e
                      (if (= :array-budget (:declined (ex-data e))) (ex-data e) (throw e))))]
      (if-let [plan (:plan attempt)]
        (assoc plan :refusals attempts)
        (let [remaining (next plans)
              attempts (conj attempts (assoc attempt :mode (:mode choice)))]
          (if remaining (recur remaining attempts)
              (throw (ex-info "No delayed schedule fits" (assoc attempt :refusals attempts)))))))))
