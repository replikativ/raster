(ns raster.compiler.ir.ordered
  "Closed FP64 fragment of TypedSOAC. Pointwise regions and bidirectional scans.
  Immutable tensors with explicit rank-zero captures, no alias promises or implicit effect roots."
  (:require [pattern.nanopass.dialect :as dialect :refer [def-dialect]]))

(def-dialect OrderedSOAC
  (terminals [sym symbol?] [m map?] [z double?])
  (Scalar [s :enforce]
          ?sym ?z
          (select ?s:flag ?s:yes ?s:no)
          (raster.numeric/+ ?s:a ?s:b)
          (raster.numeric/* ?s:a ?s:b))
  (Local [d :enforce] (let-value ?sym :double ?s))
  (Region [r :enforce] (region [(?:* d)] [(?:+ s)]))
  (Lambda [l :enforce] (lambda [(?:* ?sym:parameter)] ?r))
  (Operation [o :enforce]
             (scalar ?m [(?:* ?sym:array)] [] ?l)
             (scan ?m [(?:* ?sym:array)] [(?:* ?sym:capture)] ?l)
             (map ?m [(?:* ?sym:array)] [(?:* ?sym:capture)] ?l)
             (reduce ?m [(?:* ?sym:array)] [(?:* ?sym:capture)] ?l))
  (Equation [q :enforce] (= ?sym [(?:+ ?sym:result)] ?o))
  (Program [p :enforce] (soac-program ?m [(?:* q)] [(?:* ?sym:output)]))
  (entry Program))

(defn- require! [ok reason at]
  (when-not ok
    (throw (ex-info "Outside ordered TypedSOAC" {:declined reason :at at}))))

(defn- unique? [xs] (= (count xs) (count (set xs))))

(defn- tensor? [{:keys [kind dtype shape effects representation logical-layout] :as value}]
  (and (= :tensor kind) (= :double dtype) (vector? shape)
       (<= (count shape) 1) (every? nat-int? shape)
       (= #{} effects) (= {:kind :plain} representation) (nil? logical-layout)
       (every? #(nil? (get value %)) [:memory-space :placement :sharding :ownership])
       (or (nil? (:attributes value)) (= {} (:attributes value)))))

(defn- check-region! [[_ params [_ locals results]] index n results-count id]
  (require! (and (= n (count params)) (= results-count (count results))
                 (unique? (conj params index))) :arity id)
  (letfn [(scope! [env x]
            (if (symbol? x)
              (require! (env x) :unbound [id x])
              (when-not (double? x) (doseq [arg (rest x)] (scope! env arg)))))]
    (let [bound (reduce (fn [env [_ name _ expr]]
                          (require! (and (not (env name)) (not= name index)) :shadow [id name])
                          (scope! env expr)
                          (conj env name))
                        (set params) locals)]
      (doseq [x results] (scope! bound x)))))

(defn- check-equation! [{:keys [values equations]} bound
                         [_ id results [kind attrs arrays captures lambda]]]
  (let [{:keys [index extent accumulators identities dtypes order]} attrs
        fold? (#{'reduce 'scan} kind)
        scalar? (= 'scalar kind)
        n (if (and fold? (vector? accumulators)) (count accumulators) 0)
        shape (if scalar? [] [extent])
        facts (equations id)]
    (require! (and (= #{} (:effects facts)) (= {} (:aliases facts))) :effect id)
    (require! (and (symbol? index) (nat-int? extent)
                   (every? #{:index :extent :attributes :accumulators :identities :dtypes :order}
                           (keys attrs))
                   (or (nil? (:attributes attrs))
                       (= {:stable-array-captures [] :pointwise-storage-inputs []} (:attributes attrs))))
              :domain id)
    (when scalar? (require! (= 1 extent) :domain id))
    (if fold?
      (require! (and (pos? n) (if (= 'reduce kind)
                                (and (= :left order) (= n (count results)))
                                (and (#{:left :right} order) (<= n (count results))))
                     (vector? accumulators)
                     (= accumulators (vec (take n (second lambda))))
                     (vector? identities) (= n (count identities))
                     (every? #(or (double? %)
                                  (and (symbol? %) (bound %) (= [] (:shape (values %)))))
                             identities)
                     (vector? dtypes) (= dtypes (vec (repeat n :double)))) :fold id)
      (require! (every? #{:index :extent :attributes} (keys attrs)) :map id))
    (require! (and (unique? results) (not-any? bound results)) :duplicate id)
    (require! (every? #(and (bound %) (= shape (:shape (values %)))) arrays) :operand id)
    (require! (= (mapv #(if (< % n) [] shape) (range (count results)))
                 (mapv #(:shape (values %)) results)) :shape id)
    (require! (every? #(and (bound %) (= [] (:shape (values %)))) captures) :capture id)
    (check-region! lambda index (+ n (count arrays) (count captures)) (count results) id)
    (into bound results)))

(defn validate!
  "Return the original program after structural, lexical and shape checks."
  [program]
  (require! (and (seq? program) (dialect/valid? OrderedSOAC program)) :grammar :program)
  (let [[_ {:keys [values inputs equations effects] :as facts} body outs] program
        ids (mapv second body)]
    (require! (and (map? values) (map? equations) (= #{} effects)
                   (vector? inputs) (every? symbol? inputs) (unique? inputs)
                   (every? tensor? (vals values))
                   (every? #(contains? values %) inputs)
                   (unique? ids) (= (set ids) (set (keys equations)))) :facts :program)
    (let [bound (reduce (partial check-equation! facts) (set inputs) body)]
      (require! (= bound (set (keys values))) :values :program)
      (require! (and (seq outs) (every? bound outs)) :outputs :program))
    program))

(defn select-value [flag yes no] (if (zero? flag) no yes))

(defn region
  "Evaluate a checked region with the supplied scalar algebra. Locals
  evaluate once in order. All results see the same incoming carry."
  [[_ params [_ locals results]] args {:keys [plus times] :as algebra}]
  (letfn [(term [env x]
            (cond (symbol? x) (get env x)
                  (double? x) ((get algebra :constant identity) x)
                  :else
                  (let [[op a b c] x]
                    (case op
                      select ((get algebra :select select-value) (term env a) (term env b) (term env c))
                      ((case op raster.numeric/+ plus raster.numeric/* times)
                       (term env a) (term env b))))))]
    (let [env (reduce (fn [env [_ name _ expr]] (assoc env name (term env expr)))
                      (zipmap params args) locals)]
      (mapv #(term env %) results))))

(defn- execute [algebra env [_ _ results [kind attrs arrays captures lambda]]]
  (let [{:keys [extent identities order]} attrs
        sources (mapv env arrays)
        constants (mapv env captures)]
    (if (= 'scalar kind)
      (into env (zipmap results (region lambda sources algebra)))
      (let [initial (mapv #(if (symbol? %) (env %) %) identities)
            k (count initial)
            indices (if (= :right order) (range (dec extent) -1 -1) (range extent))
            blank (vec (repeat extent nil))
            step (fn [[carry rows] i]
                   (let [args (into carry (map #(% i)) sources)
                         row (region lambda (into args constants) algebra)]
                     [(subvec row 0 k)
                      (mapv #(assoc %1 i %2) rows (subvec row k))]))
            [final rows] (reduce step [initial (vec (repeat (- (count results) k) blank))] indices)]
        (into env (zipmap results (into (vec final) rows)))))))

(defn check-arguments! [inputs shapes args]
  (require! (and (= (count inputs) (count shapes) (count args))
                 (every? (fn [[shape xs]]
                           (if (empty? shape) (double? xs)
                               (and (vector? xs) (= [(count xs)] shape) (every? double? xs))))
                         (map vector shapes args))) :arguments :program))

(defn interpret
  "Arrays are vectors. Scans emit final scalars and rows at original indices."
  ([program args] (interpret program args {:plus + :times *}))
  ([program args algebra]
   (let [[_ {:keys [inputs values]} body outputs] (validate! program)]
     (check-arguments! inputs (mapv #(:shape (values %)) inputs) args)
     (mapv (reduce (partial execute algebra) (zipmap inputs args) body) outputs))))
