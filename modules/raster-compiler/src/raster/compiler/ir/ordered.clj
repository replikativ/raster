(ns raster.compiler.ir.ordered
  "Closed FP64 fragment of TypedSOAC. Map and simultaneous left fold.
  Immutable tensors, no captures, alias promises or implicit effect roots."
  (:require [pattern.nanopass.dialect :as dialect :refer [def-dialect]]))

(def-dialect OrderedSOAC
  (terminals [sym symbol?] [m map?])
  (Scalar [s :enforce]
          ?sym
          (raster.numeric/+ ?s:a ?s:b)
          (raster.numeric/* ?s:a ?s:b))
  (Local [d :enforce] (let-value ?sym :double ?s))
  (Region [r :enforce] (region [(?:* d)] [(?:+ s)]))
  (Lambda [l :enforce] (lambda [(?:* ?sym:parameter)] ?r))
  (Operation [o :enforce]
             (map ?m [(?:* ?sym:array)] [] ?l)
             (reduce ?m [(?:* ?sym:array)] [] ?l))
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
              (doseq [arg (rest x)] (scope! env arg))))]
    (let [bound (reduce (fn [env [_ name _ expr]]
                          (require! (and (not (env name)) (not= name index)) :shadow [id name])
                          (scope! env expr)
                          (conj env name))
                        (set params) locals)]
      (doseq [x results] (scope! bound x)))))

(defn- check-equation! [{:keys [values equations]} bound
                         [_ id results [kind attrs arrays _ lambda]]]
  (let [{:keys [index extent accumulators identities dtypes order]} attrs
        fold? (= 'reduce kind)
        n (if fold? (count results) 0)
        facts (equations id)]
    (require! (and (= #{} (:effects facts)) (= {} (:aliases facts))) :effect id)
    (require! (and (symbol? index) (nat-int? extent)
                   (every? #{:index :extent :attributes :accumulators :identities :dtypes :order}
                           (keys attrs))
                   (or (nil? (:attributes attrs))
                       (= {:stable-array-captures [] :pointwise-storage-inputs []} (:attributes attrs))))
              :domain id)
    (if fold?
      (require! (and (= :left order) (vector? accumulators)
                     (= accumulators (vec (take n (second lambda))))
                     (vector? identities) (= n (count identities)) (every? double? identities)
                     (vector? dtypes) (= dtypes (vec (repeat n :double)))) :fold id)
      (require! (every? #{:index :extent :attributes} (keys attrs)) :map id))
    (require! (and (unique? results) (not-any? bound results)) :duplicate id)
    (require! (every? #(and (bound %) (= [extent] (:shape (values %)))) arrays) :operand id)
    (require! (every? #(= (if fold? [] [extent]) (:shape (values %))) results) :shape id)
    (check-region! lambda index (+ n (count arrays)) (count results) id)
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
                   (every? #(= 1 (count (:shape (values %)))) inputs)
                   (unique? ids) (= (set ids) (set (keys equations)))) :facts :program)
    (let [bound (reduce (partial check-equation! facts) (set inputs) body)]
      (require! (= bound (set (keys values))) :values :program)
      (require! (and (seq outs) (every? bound outs)) :outputs :program))
    program))

(defn region
  "Evaluate a checked region with the supplied scalar algebra. Locals
  evaluate once in order. All results see the same incoming carry."
  [[_ params [_ locals results]] args {:keys [plus times]}]
  (letfn [(term [env x]
            (if (symbol? x) (get env x)
                (let [[op a b] x]
                  ((case op raster.numeric/+ plus raster.numeric/* times)
                   (term env a) (term env b)))))]
    (let [env (reduce (fn [env [_ name _ expr]] (assoc env name (term env expr)))
                      (zipmap params args) locals)]
      (mapv #(term env %) results))))

(defn interpret
  "Reference semantics. Arrays are vectors. Reduction results are scalars."
  ([program args] (interpret program args {:plus + :times *}))
  ([program args algebra]
   (let [[_ {:keys [inputs values]} body outputs] (validate! program)]
     (require! (and (= (count inputs) (count args))
                    (every? (fn [[id xs]]
                              (and (vector? xs) (= [(count xs)] (:shape (values id)))
                                   (every? double? xs)))
                            (map vector inputs args))) :arguments :program)
     (letfn [(execute [env [_ _ results [kind attrs arrays _ lambda]]]
               (let [sources (mapv env arrays)
                     fold? (= 'reduce kind)
                     start (if fold? (:identities attrs) (vec (repeat (count results) [])))
                     step (fn [state i]
                            (let [args (mapv #(% i) sources)
                                  row (region lambda (if fold? (into state args) args) algebra)]
                              (if fold? row (mapv conj state row))))]
                 (into env (zipmap results (reduce step start (range (:extent attrs)))))))]
       (mapv (reduce execute (zipmap inputs args) body) outputs)))))
