(ns raster.compiler.passes.workgroup
  "One workgroup per ordered FP64 problem. Preserve operand order, change
  parentheses only with explicit permission from the invocation."
  (:require [raster.compiler.ir.ordered :as ir]))

(defn- require! [ok reason]
  (when-not ok (throw (ex-info "Workgroup tree unavailable" {:declined reason}))))

(defn- decompose
  "Evaluate the checked regions over symbolic parameters. A carry may
  participate in exactly one binary combine with a carry-free element.
  Keep the element calculation in the original scalar language."
  [[_ {:keys [inputs values]} body outs]]
  (let [[_ _ results [kind attrs arrays captures lambda]] (peek body)
        {:keys [extent identities order]} attrs
        k (count identities)
        maps (vec (butlast body))]
    (require! (and (every? #(= :double (:dtype (values %))) inputs)
                   (#{'scan 'reduce} kind)
                   (every? #(let [s (:shape (values %))] (or (empty? s) (= [extent] s))) inputs)
                   (every? (fn [[_ _ _ [op a]]] (and (= op 'map) (= extent (:extent a)))) maps)
                   (every? (set results) outs)) :domain)
    (let [params (mapv #(symbol (str "x" %)) (range (count inputs)))
          carry (mapv #(hash-map :old %) (range k))
          locals (volatile! [])
          binary (fn [op x y]
                   (cond
                     (and (map? x) (contains? x :old) (not (map? y)))
                     {:next (:old x) :op op :element y}
                     (or (map? x) (map? y)) (require! false :dependent-carry)
                     :else (let [id (symbol (str "v" (count @locals)))]
                             (vswap! locals conj (list 'let-value id :double (list op x y)))
                             id)))
          algebra {:select (fn [& _] (require! false :conditional))
                   :plus (partial binary 'raster.numeric/+)
                   :times (partial binary 'raster.numeric/*)}
          env (reduce (fn [env [_ _ ids [_ _ args scalars f]]]
                        (into env (zipmap ids (ir/region f (mapv env (into args scalars)) algebra))))
                      (zipmap inputs params) maps)
          row (ir/region lambda (into carry (map env (into arrays captures))) algebra)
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

(defn plan
  "The caller supplies numerical policy independently of the proposed
  tile size. A sequential result preserves the original V2 program."
  [program policy width]
  (ir/validate! program)
  (try
    (require! (= policy :reassociate) :ordered)
    (require! (and (pos-int? width) (<= 2 width 128)) :width)
    (let [{:keys [extent operators outputs] :as facts} (decompose program)
          local (* 8 width (count operators))
          scan? (some #(not= :final (first %)) outputs)]
      (require! (pos? extent) :empty)
      (require! (<= local local-budget) :local-storage)
      (assoc facts :kind (if scan? :scan :reduce) :width width :local-bytes local
             :offsets (vec (take-while #(< % width) (iterate #(* 2 %) 1)))))
    (catch clojure.lang.ExceptionInfo e
      (if-let [reason (:declined (ex-data e))]
        {:kind :sequential :reason reason}
        (throw e)))))

(defn- combine [ops a b]
  (mapv (fn [op x y] (case op raster.numeric/+ (+ x y) raster.numeric/* (* x y))) ops a b))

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
            term (fn [i] (ir/region element (mapv #(if (vector? %) (% i) %) args)
                                    {:plus + :times *}))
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

(defn multi-group-plan
  "Each group computes one contiguous tile. The carry pass uses the same
  left fold over tile results as the single-group plan. A scan also needs
  carry injection. Workspace counts FP64 elements per problem."
  [program policy width]
  (let [{:keys [kind operators extent] :as p} (plan program policy width)]
    (if (= kind :sequential) p
      (let [tiles (inc (quot (dec extent) width))
            scan? (= :scan kind)
            partials (*' (count operators) (if scan? extent tiles))
            carries (if scan? (*' (count operators) (inc tiles)) 0)]
        (assoc p :tiles tiles :partials partials :carries carries
               :workspace-bytes (*' 8 (+' partials carries))
               :stages (if scan? [:tiles :carry :inject] [:tiles :carry]))))))
