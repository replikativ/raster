(ns joint-passes
  "Pure passes over immutable equations. Inspection and normal compilation
  run the same pass functions. No runtime, emitter or process-wide registry."
  (:require [raster.compiler.pass :as pass]
            [raster.compiler.dataflow :as flow]
            [raster.compiler.storage :as scratch]
            [joint :as j] [checked-ad :as ad]))

(defn- uses [{:keys [nodes outs]} _]
  (let [operands (mapv second nodes)]
    (assoc (flow/index operands outs) :operands operands)))

(defn- fusion [{:keys [nodes outs live users]} {:keys [fuse?] :or {fuse? true}}]
  (let [results (set outs)
        ;; Initial carries are read once outside the iteration domain.
        seeds (into #{} (mapcat (fn [[op xs attr]]
                                 (when (= op :fold) (map xs (j/scalar-ports attr))))) nodes)
        owners (if fuse?
                 (flow/iteration-owners users outs
                                        #(and (not (seeds %)) (#{:add :multiply} (first (nodes %))))
                                        #(= :fold (first (nodes %))))
                 {})
        decision (fn [id]
                   (cond
                     (not (live id)) :dead
                     (= :input (first (nodes id))) :input
                     ;; A read-only plane needs no copy even for visible
                     ;; outputs. Liveness keeps the packed owner through exit.
                     (and fuse? (= :slice (first (nodes id)))
                          (= :fold (first (nodes (first (second (nodes id))))))) :view
                     (results id) :visible
                     (not fuse?) :disabled
                     (owners id) :iteration-local
                     (not= 1 (count (users id))) :shared
                     (#{:add :multiply :gather :indexed-gather :slice :constant} (first (nodes id))) :inline
                     :else :ordered))
        decisions (mapv decision (range (count nodes)))]
    {:fuse? fuse? :decisions decisions :owners owners
     :fused (set (filter #(#{:inline :iteration-local :view} (decisions %)) live))}))

(defn- schedule [{:keys [nodes inputs outs widths live fused]}
                 {:keys [feedback factored? parallel?] :or {feedback {} factored? false parallel? false}}]
  (let [input? (set inputs) output? (set outs) indices (j/index-limits nodes)
        _ (ad/admit! (and (seq inputs) (map? feedback)
                          (every? (fn [[i o]] (and (input? i) (not (indices i)) (output? o) (not (input? o))
                                                   (= (widths i) (widths o)))) feedback)) :feedback)
        [op _ {:keys [length groups stride]}] (nodes (first outs))
        material (vec (remove (into fused inputs) (sort live)))]
    ;; Independent groups may change relative order. Terms inside one
    ;; group must visit the same indices in the same order.
    (when parallel?
      (ad/admit! (and (empty? feedback) (= 1 (count outs)) (= outs material)
                      (= op :scatter) stride (zero? (mod length (* groups stride)))) :parallel-domain))
    {:feedback feedback :factored? factored? :parallel? parallel?
     :work-items (if parallel? groups 1) :material material}))

(defn- lifetimes [{:keys [operands widths outs material parallel?]} _]
  {:intervals (if parallel? [] (flow/intervals operands outs widths material))})

(defn verify-storage! [{:keys [operands outs widths material parallel?] :as p}]
  (scratch/verify! operands outs widths (if parallel? [] material) p))

(defn- layout [{:keys [inputs widths]} streams]
  ;; [nil width] skips an unrelated plane of a borrowed allocation.
  (let [streams (or streams [(mapv #(vector % (widths %)) inputs)])
        entries (for [[k planes] (map-indexed vector streams)
                      [[id w] base] (map vector planes (reductions + 0 (map second planes)))]
                  (do (ad/admit! (and (pos-int? w) (or (nil? id) (= w (get widths id)))) :plane)
                      [id [k base]]))
        ids (keep first entries)]
    (ad/admit! (and (every? seq streams) (= (sort ids) (sort inputs))) :layout)
    {:locations (dissoc (into {} entries) nil)
     :streams streams :sizes (mapv #(reduce + (map second %)) streams)}))

(defn- storage [{:keys [intervals widths feedback] :as p} {:keys [reuse?] :or {reuse? true}}]
  (let [{:keys [buffers] :as a} (scratch/allocate intervals reuse?)]
    (verify-storage! (merge p a))
    (assoc a :reuse? reuse? :scratch (reduce + (map second buffers))
           :state (reduce + (map widths (keys feedback))))))

(defn- bindings [{:keys [widths inputs outs] :as p} {:keys [streams]}]
  (assoc (layout p streams) :in-size (reduce + (map widths inputs))
         :out-size (reduce + (map widths outs))))

(defn- stage [pass from to reads options provides f]
  {:pass pass :from from :to to :reads reads :options options :provides provides :run f})

(def ^:private stages
  [(stage :check :equations :typed [:nodes :outs] [] [:inputs :widths]
          (fn [g _] (select-keys (j/check g) [:inputs :widths])))
   (stage :uses :typed :indexed [:nodes :outs] [] [:operands :live :users] uses)
   (stage :fusion :indexed :placed [:nodes :outs :live :users] [:fuse?]
          [:fuse? :decisions :owners :fused] fusion)
   (stage :schedule :placed :scheduled [:nodes :inputs :outs :widths :live :fused]
          [:feedback :factored? :parallel?]
          [:feedback :factored? :parallel? :work-items :material] schedule)
   (stage :lifetimes :scheduled :intervals [:operands :widths :outs :material :parallel?]
          [] [:intervals] lifetimes)
   (stage :allocate :intervals :storage [:intervals :widths :feedback :operands :outs :material :parallel?] [:reuse?]
          [:slots :buffers :reuse? :scratch :state] storage)
   (stage :bind :storage :invocation [:inputs :widths :outs] [:streams]
          [:locations :streams :sizes :in-size :out-size] bindings)])

(def ^:private planner (pass/pipeline :equations [:nodes :outs] stages))

(defn pipeline [] (pass/describe planner))

(defn run [g opts observe]
  (pass/run planner {:nodes (:nodes g) :outs (:outs g)} opts observe))

(defn inspect
  "Preserve the successful prefix and the failing pass for a declined plan."
  ([g] (inspect g {}))
  ([g opts]
   (let [events (volatile! [])
         result (try {:plan (run g opts #(vswap! events conj %))}
                     (catch clojure.lang.ExceptionInfo e
                       (if (:declined (ex-data e)) {:failure (ex-data e)} (throw e))))]
     (assoc result :stages @events))))

(defn explain-value
  "Explain a slot of a completed plan, including reuse of its physical storage."
  [{:keys [nodes widths outs users decisions slots intervals parallel?]} id]
  (ad/admit! (and (nat-int? id) (< id (count nodes))) :value-id)
  (let [slot (slots id)
        interval (some (fn [[i end _]] (when (= i id) [i end])) intervals)]
    (cond-> {:id id :equation (nodes id) :width (widths id)
             :consumers (users id) :decision (decisions id)
             :outputs (vec (keep-indexed #(when (= id %2) %1) outs))}
      (some? slot)
      (assoc :buffer slot :lifetime interval
             :shares-with (vec (sort (for [[i s] slots :when (and (= slot s) (not= i id))] i))))
      (and parallel? (= id (first outs))) (assoc :write :direct))))
