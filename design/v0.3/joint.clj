(ns joint
  "Closed floating array experiment. Slot IDs are topological indices. Array
  shapes are concrete widths. No method lookup or user callbacks at execution."
  (:refer-clojure :exclude [derive])
  (:require [raster.compiler.ir.ordered :as ordered]
            [raster.compiler.core.checked :as frontend] [checked-linear :as lin] [checked-ad :as ad]))

;; A projection maps each position in a flattened domain to one group.
;; The compact [stride groups length] form includes broadcast, rows and columns.
(defn projection [stride groups length] {:stride stride :groups groups :length length})
(defn indexed [groups indices] {:groups groups :length (count indices) :indices indices})
(defn group-at [{:keys [stride groups indices]} i]
  (if indices (indices i) (mod (quot i stride) groups)))

(defn- extent! [n]
  (ad/admit! (and (pos-int? n) (<= n Integer/MAX_VALUE)) :extent)
  n)

(defn- check-index! [{:keys [length groups indices stride] :as p}]
  (extent! length)
  (extent! groups)
  (if (contains? p :indices)
    (ad/admit! (and (= #{:indices :length :groups} (set (keys p)))
                    (vector? indices) (= length (count indices))
                    (every? #(and (nat-int? %) (< % groups)) indices)) :indices)
    (do (ad/admit! (= #{:length :groups :stride} (set (keys p))) :projection)
        (extent! stride))))

(defn width [v] (or (first (:shape v)) 1))

(defn scalar-ports [[_ {:keys [inputs values]}]]
  (keep-indexed #(when (empty? (:shape (values %2))) %1) inputs))

(defn element-bytes [{:keys [dtype] :or {dtype :double}}]
  (ordered/element-bytes dtype))

(defn- infer [dtype widths node]
  (ad/admit! (and (vector? node) (= 3 (count node))) :node)
  (let [[op xs attr] node]
    (ad/admit! (and (vector? xs) (every? #(and (nat-int? %) (< % (count widths))) xs))
               :scope)
    (when (= dtype :float)
      ;; Packed index streams currently use the floating ABI. A Float
      ;; cannot represent all valid indices.
      (ad/admit! (#{:input :fold :segment :shift :add :multiply :constant :select :slice :gather :scatter} op)
                 :precision))
    (let [[a b] (mapv widths xs)]
      (case op
        :input (do (ad/admit! (empty? xs) :arity) (extent! attr))
        (:add :multiply) (do (ad/admit! (and (= 2 (count xs)) (= a b) (nil? attr)) :binary) a)
        :select (do (ad/admit! (and (= 3 (count xs)) (apply = (map widths xs)) (nil? attr))
                                :select) a)
        :constant (do (ad/admit! (and (empty? xs) (map? attr) (= #{:length :value} (set (keys attr)))
                                       (case dtype :double (double? (:value attr)) :float (instance? Float (:value attr)))
                                       (Double/isFinite (:value attr))) :constant)
                      (extent! (:length attr)))
        :slice (let [{:keys [offset length]} attr]
                 (ad/admit! (and (= 1 (count xs)) (map? attr) (= #{:offset :length} (set (keys attr)))
                                 (nat-int? offset) (pos-int? length)
                                 (<= (+' offset length) a)) :slice)
                 (extent! length))
        :segment
        (let [[_ {:keys [inputs values]} body outputs] (ordered/validate! attr)]
          (ad/admit! (and (= 2 (count body))
                          (every? #(= 'scan (first (last %))) body)
                          (every? (set (mapcat #(nth % 2) body)) outputs)
                          (every? #(= dtype (:dtype %)) (vals values))
                          (= (mapv widths xs) (mapv #(width (values %)) inputs))
                          (every? #(<= (width %) Integer/MAX_VALUE) (vals values))) :segment)
          (extent! (reduce +' (map #(width (values %)) outputs))))
        :fold
        (let [[_ {:keys [inputs values]} body outputs] (ordered/validate! attr)
              [_ _ results [kind attrs]] (first body)]
          (ad/admit! (ordered/single-carrier (second attr)) :mixed-carrier)
          (ad/admit! (and (= dtype (ordered/single-carrier (second attr)))
                          (= 1 (count body)) (#{'reduce 'scan} kind) (= outputs results)
                          (= (mapv widths xs) (mapv #(width (values %)) inputs))
                          (<= (:extent attrs) Integer/MAX_VALUE)
                          (every? #(or (symbol? %) (Double/isFinite %)) (:identities attrs))) :fold)
          (extent! (reduce + (map #(width (values %)) outputs))))
        :shift (do (ad/admit! (and (= 2 (count xs)) (= 1 b) (#{:left :right} attr)) :shift) a)
        :scan (do (ad/admit! (and (= 1 (count xs)) (#{:prefix :suffix} attr)) :scan) a)
        (:indexed-gather :indexed-add)
        (let [groups (extent! attr)]
          (ad/admit! (and (= 2 (count xs)) (= a (if (= op :indexed-gather) groups b)))
                     :indexed-shape)
          (if (= op :indexed-gather) b groups))
        (:gather :scatter)
        (let [_ (check-index! attr)
              [from to] ((if (= op :gather) identity reverse) [(:groups attr) (:length attr)])]
          (ad/admit! (and (= 1 (count xs)) (= a from)) :projection-shape)
          to)
        (ad/admit! false :operation)))))

(defn index-limits
  "Each runtime index plane is an immutable input. Check it once against
  the tightest bound of all uses, even when a result is dead."
  [nodes]
  (reduce (fn [bounds [op [_ index] groups]]
            (if (#{:indexed-gather :indexed-add} op)
              (do (ad/admit! (= :input (first (nodes index))) :index-source)
                  (update bounds index (fnil min groups) groups))
              bounds))
          {} nodes))

(defn check-indices! [bounds env]
  (doseq [[i bound] bounds]
    (ad/admit! (every? #(and (double? %) (<= 0.0 %) (< % bound) (== % (long %))) (env i))
               :index)))

(defn check [{:keys [nodes outs dtype] :or {dtype :double}}]
  (ad/admit! (and (vector? nodes) (vector? outs) (seq outs)) :graph)
  (ad/admit! (#{:float :double} dtype) :precision)
  (let [widths (reduce #(conj %1 (infer dtype %1 %2)) [] nodes)]
    (index-limits nodes)
    (ad/admit! (every? #(and (nat-int? %) (< % (count nodes))) outs) :outputs)
    (cond-> {:nodes nodes :outs outs :widths widths
             :inputs (vec (keep-indexed #(when (= :input (first %2)) %1) nodes))}
      (= dtype :float) (assoc :dtype dtype))))

(defn extend-graph [graph build]
  (let [nodes (volatile! (:nodes graph))
        emit (fn [op xs attr] (let [id (count @nodes)] (vswap! nodes conj [op xs attr]) id))
        outs (build emit)]
    (check (assoc graph :nodes @nodes :outs outs))))

(defn program [widths build]
  (extend-graph {:nodes []} (fn [emit] (build emit (mapv #(emit :input [] %) widths)))))

(defn lift-map
  "Freeze one checked straight-line Double method at staging time. Re-stage
  after edits. The resulting closed graph does not dispatch at invocation."
  [prepared width]
  (let [params (get-in prepared [:lowered :parameters])
        _ (ad/admit! (and (seq params) (every? #{Double} params)) :map-domain)
        {:keys [region ops sites result]} (ad/prepare-primal prepared (repeat (count params) 0.0))
        {:keys [bindings exit]} (:body region)]
    (ad/admit! (and (= Double result) (= :return (first exit))
                    (every? #{:add :multiply} (vals ops))) :map-region)
    ;; These exact binary Double entries dispatch only on classes.
    (doseq [site (vals sites)] ((frontend/selection-check site) [0.0 0.0]))
    (program (repeat (count params) width)
             (fn [emit inputs]
               (let [env (reduce (fn [env [id [kind site xs]]]
                                   (ad/admit! (= :call kind) :map-binding)
                                   (assoc env id (emit (ops site) (mapv env xs) nil)))
                                 (zipmap (:params region) inputs) bindings)]
                 [(env (second exit))])))))

(defn matvec [emit rows cols a x]
  (let [n (* rows cols)
        tiled (emit :gather [x] (projection 1 cols n))
        products (emit :multiply [a tiled] nil)]
    (emit :scatter [products] (projection cols rows n))))

(defn- adjoint [[op attr]]
  (case op
    :read [op attr]
    :scan [:scan ({:prefix :suffix :suffix :prefix} attr)]
    :gather [:scatter attr]
    :scatter [:gather attr]))

(defn- differential [{:keys [nodes widths outs inputs]} wrt]
  (ad/admit! (and (vector? wrt) (seq wrt) (= wrt (vec (distinct wrt)))
                  (every? (set inputs) wrt)) :active-inputs)
  (let [ports #(mapv (fn [id] [id (widths id)]) %)
        [_ rows]
        (reduce-kv
         (fn [[live rows] id [op xs attr]]
           (let [edges (case op
                         :input []
                         (:segment :fold :slice :shift :constant :select :indexed-gather :indexed-add) (ad/admit! false :differentiate-before-lowering)
                         (:add :multiply) (ad/edges op xs live #(vector :read %))
                         (when (live (first xs)) [[(first xs) [op attr]]]))]
             (if (seq edges)
               [(conj live id) (conj rows [id (widths id) edges])]
               [live rows])))
         [(set wrt) []] nodes)]
    (ad/admit! (every? (into (set wrt) (map first rows)) outs) :passive-output)
    {:inputs (ports wrt) :outputs (ports outs) :rows (ad/live-rows rows outs)}))

(defn derive
  "Return ordinary equations for primal and seeded push or pull. Each seed
  is a new input. Materialization stays undecided until scheduling."
  [graph wrt mode]
  (let [{:keys [nodes outs] :as g} (check graph)
        d (differential g wrt)
        {:keys [inputs rows outputs]} (case mode :push d :pull (lin/transpose-rows d adjoint))
        joint
        (extend-graph
         g (fn [emit]
             (let [seeds (into {} (map (fn [[id w]] [id (emit :input [] w)]) inputs))
                   slots (reduce
                          (fn [env [id _ terms]]
                            (let [terms (mapv (fn [[src k]]
                                                (let [x (env src) [op a] k]
                                                  (case op
                                                    nil x
                                                    :read (emit :multiply [a x] nil)
                                                    (emit op [x] a)))) terms)]
                              (assoc env id (reduce #(emit :add [%1 %2] nil) terms))))
                          seeds rows)]
               (ad/admit! (every? #(some? (first %)) outputs) :unused-input)
               (into outs (map #(slots (first %))) outputs))))
        cut (count nodes)
        derivative (subvec (:outs joint) (count outs))
        reads (concat derivative (mapcat second (subvec (:nodes joint) cut)))]
    {:joint joint :cut cut :primal g :derivative derivative
     :residuals (vec (sort (set (filter #(< % cut) reads))))}))

(defn split
  "Expose just the primal values read across a delayed derivative boundary."
  [{:keys [joint cut primal derivative residuals]}]
  (let [{:keys [nodes widths]} joint
        backward (program
                  (mapv widths residuals)
                  (fn [emit ids]
                    (let [env (reduce (fn [e id]
                                        (let [[op xs a] (nodes id)]
                                          (assoc e id (emit op (mapv e xs) a))))
                                      (zipmap residuals ids) (range cut (count nodes)))]
                      (mapv env derivative))))]
    [(check (update primal :outs into residuals)) backward]))

(defn- evaluate [{:keys [plus times zero]} [op xs a] values]
  (let [[x y] (mapv values xs)]
    (case op
      :select (apply mapv ordered/select-value (map values xs))
      :constant (vec (repeat (:length a) (:value a)))
      :shift (if (= a :left) (into y (pop x)) (conj (subvec x 1) (first y)))
      :slice (subvec x (:offset a) (+ (:offset a) (:length a)))
      (:segment :fold) (let [args (reduce #(update %1 %2 first) (mapv values xs) (scalar-ports a))]
              (ad/admit! (double? zero) :fold-algebra)
              (into [] (mapcat #(if (vector? %) % [%]))
                    (ordered/interpret
                     a args {:apply (fn [op [x y] _]
                                      (case op
                                        raster.numeric/+ (plus x y) raster.numeric/* (times x y)
                                        (throw (ex-info "No fold algebra" {:declined :operation :op op}))))})))
      :add (mapv plus x y)
      :multiply (mapv times x y)
      :indexed-gather (mapv #(x (long %)) y)
      :indexed-add (reduce-kv (fn [v i g] (update v (long g) plus (x i)))
                              (vec (repeat a zero)) y)
      :gather (mapv #(x (group-at a %)) (range (:length a)))
      :scatter (reduce-kv (fn [v i z] (update v (group-at a i) plus z))
                          (vec (repeat (:groups a) zero)) x)
      :scan (let [order (if (= a :prefix) identity reverse)]
              (vec (order (rest (reductions plus zero (order x)))))))))

(defn interpret
  "Reference interpretation under a supplied scalar algebra. The native
  lowering never receives functions from this FP64 interpreter."
  [graph args {:keys [element?] :as algebra}]
  (ad/admit! (= :double (:dtype graph :double)) :precision)
  (let [{:keys [nodes outs widths inputs]} (check graph)
        env (zipmap inputs args)]
    (ad/admit! (and (= (count inputs) (count args))
                    (every? #(and (vector? (env %)) (= (widths %) (count (env %)))
                                  (every? element? (env %))) inputs)) :arguments)
    (check-indices! (index-limits nodes) env)
    (let [values (reduce-kv (fn [vs i node] (conj vs (or (env i) (evaluate algebra node vs)))) [] nodes)]
      (mapv values outs))))

(defn run [graph args]
  (interpret graph args {:element? double? :plus + :times * :zero 0.0}))
