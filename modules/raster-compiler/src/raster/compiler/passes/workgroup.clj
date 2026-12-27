(ns raster.compiler.passes.workgroup
  "One workgroup per ordered FP64 problem. Preserve operand order, change
  parentheses only with explicit permission from the invocation."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn- require! [ok reason]
  (when-not ok (throw (ex-info "Workgroup tree unavailable" {:declined reason}))))

(defn- decompose
  "Evaluate the checked regions over symbolic parameters. A carry may
  participate in exactly one binary combine with a carry-free element.
  Keep the element calculation in the original scalar language."
  [[_ {:keys [inputs values] :as facts} body outs]]
  (let [[_ _ results [kind attrs arrays captures lambda]] (peek body)
        {:keys [extent identities order]} attrs
        k (count identities)
        maps (vec (butlast body))]
    ;; Combine steps and workspace sizes are FP64 throughout.
    (require! (and (every? #(= :double (:dtype (values %))) inputs) (= :double (ir/single-carrier facts))
                   (#{'scan 'reduce} kind)
                   (every? #(let [s (:shape (values %))] (or (empty? s) (= [extent] s))) inputs)
                   (every? (fn [[_ _ _ [op a]]] (and (= op 'map) (= extent (:extent a)))) maps)
                   (every? (set results) outs)) :domain)
    (let [params (mapv #(symbol (str "x" %)) (range (count inputs)))
          carry (mapv #(hash-map :old %) (range k))
          locals (volatile! [])
          ;; A tree regroups combine steps, so only an associative and
          ;; commutative operation may combine a carry with an element.
          call (fn [op [x y :as args] dtype]
                 (cond
                   (and (= 2 (count args)) (map? x) (contains? x :old) (not (map? y)))
                   (do (require! (and (scalar-op/law op :associative) (scalar-op/law op :commutative))
                                 :operation)
                       {:next (:old x) :op op :element y})
                   (some map? args) (require! false :dependent-carry)
                   :else (let [id (symbol (str "v" (count @locals)))]
                           (vswap! locals conj (list 'let-value id dtype (apply list op args)))
                           id)))
          algebra {:select (fn [& _] (require! false :conditional))
                   :compare (fn [& _] (require! false :conditional))
                   :convert (fn [& _] (require! false :mixed-carrier))
                   :apply call}
          env (reduce (fn [env [_ _ ids [_ _ args scalars f] :as eq]]
                        (into env (zipmap ids (ir/region f (ir/parameter-dtypes values eq)
                                                         (mapv env (into args scalars)) algebra))))
                      (zipmap inputs params) maps)
          row (ir/region lambda (ir/parameter-dtypes values (peek body))
                         (into carry (map env (into arrays captures))) algebra)
          updates (subvec row 0 k)
          _ (require! (= (range k) (map :next updates)) :dependent-carry)
          outputs (mapv (fn [id]
                          (let [i (.indexOf ^java.util.List results id)
                                x (row i)]
                            (cond
                              (< i k) [:final i]
                              (:old x) [:exclusive (:old x)]
                              (and (:next x) (identical? x (updates (:next x)))) [:inclusive (:next x)]
                              :else (require! false :emission))))
                        outs)]
      {:extent extent :order order :inputs inputs :shapes (mapv #(:shape (values %)) inputs)
       :initial identities :operators (mapv :op updates) :outputs outputs
       :element (list 'lambda params (list 'region @locals (mapv :element updates)))})))

(def local-budget 8192)

(defn- analyze [program policy]
  (ir/validate! program)
  ;; Tile counts need numbers. The caller binds size parameters first.
  (require! (ir/concrete? program) :symbolic-extent)
  (require! (not (:destinations (second program))) :destination)
  (try
    (require! (= policy :reassociate) :ordered)
    (require! (ir/finite-literals? program) :constant)
    (let [{:keys [extent outputs] :as facts} (decompose program)]
      (require! (pos? extent) :empty)
      (assoc facts :kind (if (some #(not= :final (first %)) outputs) :scan :reduce)))
    (catch clojure.lang.ExceptionInfo e
      (if-let [reason (:declined (ex-data e))]
        {:kind :sequential :reason reason}
        (throw e)))))

(defn- size-group [facts width]
  (cond
    (= :sequential (:kind facts)) facts
    (not (and (pos-int? width) (<= 2 width 128))) {:kind :sequential :reason :width}
    :else
    (let [local (* 8 width (count (:operators facts)))]
      (if (> local local-budget) {:kind :sequential :reason :local-storage}
        (assoc facts :width width :local-bytes local
               :offsets (vec (take-while #(< % width) (iterate #(* 2 %) 1))))))))

(defn plan
  "The caller supplies numerical policy independently of the proposed
  tile size. A sequential result preserves the original V2 program."
  [program policy width]
  (size-group (analyze program policy) width))

(defn- combine [ops a b]
  (mapv (fn [op x y] (scalar-op/apply-op op :double [x y])) ops a b))

(defn- level [ops scan? rows offset]
  (let [n (count rows)]
    (if scan?
      (mapv #(if (< % offset) (rows %) (combine ops (rows (- % offset)) (rows %))) (range n))
      (reduce (fn [next i] (assoc next i (combine ops (rows i) (rows (+ i offset)))))
              rows (range 0 (- n offset) (* 2 offset))))))

(defn interpret
  "Execute the selected tree with an immutable snapshot at each barrier.
  The sequential fallback is the ordered interpreter."
  [program args policy width]
  (let [{:keys [kind extent inputs initial operators outputs order element offsets shapes]}
        (plan program policy width)]
    (if (= kind :sequential) (ir/interpret program args)
      (let [_ (ir/check-arguments! inputs shapes args)
            env (zipmap inputs args)
            init (mapv #(if (symbol? %) (env %) %) initial)
            scan? (= :scan kind)
            indices (if (= order :right) (range (dec extent) -1 -1) (range extent))
            term (fn [i] (ir/region element (repeat (count args) :double) (mapv #(if (vector? %) (% i) %) args)
                                    {:apply #(scalar-op/apply-op %1 %3 %2)}))
            tile (fn [[carry history] ids]
                   (let [rows (reduce (partial level operators scan?) (mapv term ids) offsets)]
                     (if scan?
                       (let [prefix (mapv #(combine operators carry %) rows)]
                         [(peek prefix) (into history prefix)])
                       [(combine operators carry (first rows)) history])))
            [final history] (reduce tile [init []] (partition-all width indices))
            rows (fn [xs i] (mapv #(nth % i) (if (= order :right) (rseq xs) xs)))]
        (mapv (fn [[role i]]
                (case role
                  :final (final i)
                  :inclusive (rows history i)
                  :exclusive (rows (into [init] (pop history)) i)))
              outputs)))))

(defn- split-tiles
  "Each group computes one contiguous tile. The carry pass uses the same
  left fold over tile results as the single-group plan. A scan also needs
  carry injection. Workspace counts FP64 elements per problem."
  [{:keys [width kind operators extent] :as p}]
  (if (= kind :sequential) p
      (let [tiles (inc (quot (dec extent) width))
            scan? (= :scan kind)
            partials (*' (count operators) (if scan? extent tiles))
            carries (if scan? (*' (count operators) (inc tiles)) 0)]
        (assoc p :tiles tiles :partials partials :carries carries
               :workspace-bytes (*' 8 (+' partials carries))
               :stages (if scan? [:tiles :carry :inject] [:tiles :carry])))))

(defn multi-group-plan [program policy width]
  (split-tiles (plan program policy width)))

(defn limits-1d
  "Intersect supplied device limits for a one-dimensional launch.
  Unreported grid and memory limits remain unknown. Only the per-group
  thread limit is mandatory for proposing experimental widths."
  [{:keys [max-work-group-size max-workgroup-size max-block-dimensions
           max-grid-dimensions local-mem-bytes shared-local-memory]}]
  (let [totals (keep identity [max-work-group-size max-workgroup-size])
        local (keep identity [local-mem-bytes shared-local-memory])]
    (doseq [dims [max-block-dimensions max-grid-dimensions] :when (some? dims)]
      (require! (and (sequential? dims) (= 3 (count dims)) (every? pos-int? dims)) :dimensions))
    (require! (every? nat-int? local) :local-storage)
    {:width (when (and (seq totals) (every? pos-int? totals))
              (reduce min (concat totals (take 1 max-block-dimensions))))
     :groups (first max-grid-dimensions)
     :local-bytes (when (seq local) (reduce min local))}))

(defn launch
  "Check target constraints against an already sized tree. Sizes count
  FP64 elements, workspace counts bytes across the entire batch."
  [{:keys [inputs shapes extent outputs tiles partials carries width local-bytes] :as p}
   {:keys [fp64?] :as device} n budget]
  (let [limits (limits-1d device)
        sizes (mapv #(if (= :final (first %)) 1 extent) outputs)
        total (reduce +' 0 sizes)
        bound (*' n width (or tiles 1))
        tmp (*' n (or partials 0))
        sums (*' n (or carries 0))
        bytes (*' n (or (:workspace-bytes p) 0))
        reason (cond
                 (false? fp64?) :fp64
                 (empty? inputs) :no-input
                 (> width (or (:width limits) 0)) :width
                 (and (:groups limits) (> (*' n (or tiles 1)) (:groups limits))) :grid
                 (> local-bytes (or (:local-bytes limits) local-budget)) :local-storage
                 (> bytes budget) :workspace
                 (or (not (pos-int? n))
                     (> (max bound tmp sums (*' n total)
                             (*' n (reduce +' 0 (map #(or (first %) 1) shapes))))
                        Integer/MAX_VALUE)) :launch)]
    (cond-> {:sizes sizes :total total :bound bound :tmp tmp :sums sums
             :width width :local-bytes local-bytes :workspace-bytes bytes}
      reason (assoc :declined reason))))

(defn candidates
  "Analyze the region once. A preferred lane count is only a hint."
  [program policy {:keys [preferred-width] :as device} n budget]
  (require! (and (pos-int? n) (nat-int? budget)) :workspace)
  (let [{:keys [reason operators] :as facts} (analyze program policy)
        {max-work-group-size :width local-mem-bytes :local-bytes} (limits-1d device)
        limit (min local-budget (or local-mem-bytes local-budget))
        cap (when (and operators (pos-int? max-work-group-size))
              (min max-work-group-size (quot limit (* 8 (count operators)))))
        hints (when (pos-int? preferred-width) (map #(*' preferred-width %) [1 2 3 4]))
        widths (if cap (filterv #(<= 2 % (min 128 cap))
                                (distinct (concat hints [32 128 (min cap 32)]))) [])]
    (cond-> {:widths widths
             :candidates
             (vec (for [w widths
                        :let [single (size-group facts w)]
                        multi? [false true]
                        :let [p (if multi? (split-tiles single) single)
                              info (launch p device n budget)]]
                    (cond-> (assoc (select-keys info [:width :workspace-bytes :local-bytes :declined])
                                   :multi? multi?)
                      (= 1 (:tiles p)) (assoc :declined :one-tile))))}
      (empty? widths) (assoc :declined (or reason (if (and cap (> max-work-group-size cap))
                                                   :local-storage :width))))))
