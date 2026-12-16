(ns joint-passes
  "Pure passes over immutable equations. Inspection and normal compilation
  run the same pass functions. No runtime, emitter or process-wide registry."
  (:require [joint :as j] [checked-ad :as ad]))

(defn- reachable [nodes outs]
  (reduce (fn [live i] (if (live i) (into live (second (nodes i))) live))
          (set outs) (reverse (range (count nodes)))))

(defn occurrences
  "Retain operand positions in execution order. A repeated argument counts
  twice even though its producer and consumer IDs are the same."
  [nodes live]
  (reduce-kv
   (fn [users id [_ args]]
     (if (live id)
       (reduce-kv (fn [u k arg] (update u arg conj [id k])) users args)
       users))
   (vec (repeat (count nodes) [])) nodes))

(defn- uses [{:keys [nodes outs]} _]
  (let [live (reachable nodes outs)]
    {:live live :users (occurrences nodes live)}))

(defn- fusion [{:keys [nodes outs live users]} {:keys [fuse?] :or {fuse? true}}]
  (let [results (set outs)
        decision (fn [id]
                   (cond
                     (not (live id)) :dead
                     (= :input (first (nodes id))) :input
                     (results id) :visible
                     (not fuse?) :disabled
                     (not= 1 (count (users id))) :shared
                     (#{:add :multiply :gather} (first (nodes id))) :inline
                     :else :ordered))
        decisions (mapv decision (range (count nodes)))]
    {:fuse? fuse? :decisions decisions :fused (set (filter #(= :inline (decisions %)) live))}))

(defn- schedule [{:keys [nodes inputs outs widths live fused]}
                 {:keys [feedback factored? parallel?] :or {feedback {} factored? false parallel? false}}]
  (let [input? (set inputs) output? (set outs)
        _ (ad/admit! (and (seq inputs) (map? feedback)
                          (every? (fn [[i o]] (and (input? i) (output? o) (not (input? o))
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

(defn- lifetimes [{:keys [nodes widths outs live fused material parallel?]} _]
  (let [;; A fused equation reads its leaves when its consumer executes.
        last-use (reduce (fn [ends i]
                           (if (live i)
                             (let [at (if (fused i) (ends i) i)]
                               (reduce #(update %1 %2 (fnil max 0) at) ends (second (nodes i))))
                             ends))
                         (zipmap outs (repeat (count nodes))) (reverse (range (count nodes))))]
    ;; Group-parallel output goes directly to a disjoint output plane.
    {:intervals (if parallel? [] (mapv #(vector % (last-use %) (widths %)) material))}))

(defn- allocate [intervals reuse?]
  (reduce
   (fn [{:keys [slots buffers]} [i end size]]
     (let [choices (when reuse?
                     (keep-indexed (fn [k [until capacity]]
                                     (when (and (< until i) (<= size capacity)) [capacity k]))
                                   buffers))
           slot (or (second (first (sort choices))) (count buffers))
           capacity (get-in buffers [slot 1] size)]
       {:slots (assoc slots i slot) :buffers (assoc buffers slot [end capacity])}))
   {:slots {} :buffers []} intervals))

(defn verify-storage! [{:keys [slots buffers intervals]}]
  (reduce (fn [until [i end width]]
            (let [slot (slots i)]
              (ad/admit! (and (nat-int? slot) (< slot (count buffers))
                              (< (get until slot -1) i)
                              (<= width (second (buffers slot)))) :storage)
              (assoc until slot end)))
          {} intervals)
  true)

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
  (let [{:keys [buffers] :as a} (allocate intervals reuse?)]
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
   (stage :uses :typed :indexed [:nodes :outs] [] [:live :users] uses)
   (stage :fusion :indexed :placed [:nodes :outs :live :users] [:fuse?]
          [:fuse? :decisions :fused] fusion)
   (stage :schedule :placed :scheduled [:nodes :inputs :outs :widths :live :fused]
          [:feedback :factored? :parallel?]
          [:feedback :factored? :parallel? :work-items :material] schedule)
   (stage :lifetimes :scheduled :intervals [:nodes :widths :outs :live :fused :material :parallel?]
          [] [:intervals] lifetimes)
   (stage :allocate :intervals :storage [:intervals :widths :feedback] [:reuse?]
          [:slots :buffers :reuse? :scratch :state] storage)
   (stage :bind :storage :invocation [:inputs :widths :outs] [:streams]
          [:locations :streams :sizes :in-size :out-size] bindings)])

(defn pipeline [] (mapv #(dissoc % :run) stages))

(defn run
  "An optional observer receives immutable stage results. Its return value
  has no authority to change the pipeline. Only source equations enter."
  [g opts observe]
  (loop [p (select-keys g [:nodes :outs]) dialect :equations todo stages]
    (if-let [{:keys [pass from to reads options provides] f :run :as stage} (first todo)]
      (let [facts (try
                    (ad/admit! (= from dialect) :dialect)
                    (ad/admit! (every? #(contains? p %) reads) :missing-fact)
                    (let [out (f (select-keys p reads) (select-keys opts options))]
                      (ad/admit! (and (= (set provides) (set (keys out)))
                                      (not-any? #(contains? p %) provides)) :pass-contract)
                      out)
                    (catch clojure.lang.ExceptionInfo e
                      (throw (ex-info (.getMessage e) (assoc (ex-data e) :pass pass :from from) e))))]
        (when observe (observe (assoc (dissoc stage :run) :facts facts)))
        (recur (merge p facts) to (next todo)))
      p)))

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
