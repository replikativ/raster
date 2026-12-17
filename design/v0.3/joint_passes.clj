(ns joint-passes
  "Pure passes over immutable equations. Inspection and normal compilation
  run the same pass functions. No runtime, emitter or process-wide registry."
  (:require [raster.compiler.ir.ordered :as ordered]
            [raster.compiler.pass :as pass]
            [raster.compiler.passes.checkpoint :as cp]
            [raster.compiler.dataflow :as flow]
            [raster.compiler.storage :as scratch]
            [joint-storage :as storage] [joint :as j] [checked-ad :as ad]))

(def array-limit 65536)

(defn admit-source!
  "Static limits shared by inspection and the C-family source boundary.
  Validate only emitted operations. Never scan unrelated metadata."
  [{:keys [nodes array-bytes live]}]
  (ad/admit! (and (<= (count nodes) 256) (<= array-bytes array-limit)
                  (<= (reduce + (map #(count (:indices (last (nodes %)))) live)) 4096)) :budget)
  (doseq [i live
          :let [[op _ program] (nodes i)]
          :when (#{:fold :segment} op)]
    (ad/admit! (ordered/finite-literals? program) :constant)))

(defn- uses [{:keys [nodes outs]} _]
  (let [operands (mapv second nodes)]
    (assoc (flow/index operands outs) :operands operands)))

(defn- recomputable? [nodes id]
  (let [[op args] (nodes id)]
    (and (#{:add :multiply} op) (every? #(= :input (first (nodes %))) args))))

(defn- fusion [{:keys [nodes outs live users]} {:keys [fuse? rematerialize? feedback]
                                                        :or {fuse? true rematerialize? false}}]
  (let [results (set outs)
        writes (when (map? feedback) (set (vals feedback)))
        ;; Initial carries are read once outside the iteration domain.
        seeds (into #{} (mapcat (fn [[op xs attr]]
                                 (when (= op :fold) (map xs (j/scalar-ports attr))))) nodes)
        owners (if fuse?
                 (flow/iteration-owners users outs
                                        #(and (not (seeds %)) (#{:add :multiply} (first (nodes %))))
                                        #(= :fold (first (nodes %))))
                 {})
        packed? (fn [id]
                  (let [[op [source]] (nodes id)]
                    (and (= :slice op) (#{:fold :segment} (first (nodes source))))))
        decision (fn [id]
                   (cond
                     (not (live id)) :dead
                     (= :input (first (nodes id))) :input
                     ;; A read-only plane needs no copy even for visible
                     ;; outputs. Liveness keeps the packed owner through exit.
                     ;; A shifted boundary can depend on previous feedback state.
                     ;; Only the packed history is safe to expand repeatedly.
                     (and fuse? (= :shift (first (nodes id))) (not (contains? writes id))
                          (packed? (first (second (nodes id))))) :view
                     (and fuse? (packed? id)) :view
                     (results id) :visible
                     (not fuse?) :disabled
                     (owners id) :iteration-local
                     ;; Recompute only a single arithmetic operation
                     ;; on immutable inputs. No recursive duplication.
                     (and rematerialize? (> (count (users id)) 1)
                          (recomputable? nodes id)) :recompute
                     (not= 1 (count (users id))) :shared
                     (#{:add :multiply :gather :indexed-gather :slice :constant} (first (nodes id))) :inline
                     :else :ordered))
        decisions (mapv decision (range (count nodes)))]
    {:fuse? fuse? :rematerialize? rematerialize? :decisions decisions :owners owners
     :fused (set (filter #(#{:inline :iteration-local :view :recompute} (decisions %)) live))}))

(defn- direct-segment
  "A complete contiguous output projection needs no intermediate tuple.
  No internal reader or state update may observe the direct write."
  [nodes users outs widths fused]
  (let [id (first (second (nodes (first outs))))]
    (when (and id (= :segment (first (nodes id)))
               (= (set outs) (set (map first (users id))))
               (every? empty? (map users outs))
               (= (widths id) (reduce + (map widths outs)))
               (every? true?
                       (map (fn [x offset]
                              (let [[op args a] (nodes x)]
                                (and (contains? fused x) (= op :slice) (= [id] args)
                                     (= offset (:offset a)))))
                            outs (reductions + 0 (map widths outs)))))
      id)))

(defn tree-geometry
  "Count workgroups and local storage for a checked rectangular tile."
  [{:keys [width lanes tile]} groups]
  (let [[rows cols] (or tile [1 lanes])
        blocks (quot (+ lanes cols -1) cols)
        items (*' blocks (quot (+ groups rows -1) rows))]
    {:rows rows :cols cols :blocks blocks :items items
     :local-bytes (* 4 width rows cols)}))

(defn- schedule [{:keys [nodes inputs outs widths live fused users dtype]}
                 {:keys [feedback factored? parallel? reduction sum-policy] :or {sum-policy :ordered feedback {} factored? false parallel? false}}]
  (let [input? (set inputs) output? (set outs) indices (j/index-limits nodes)
        _ (ad/admit! (and (seq inputs) (map? feedback)
                          (every? (fn [[i o]] (and (input? i) (not (indices i)) (output? o) (not (input? o))
                                                   (= (widths i) (widths o)))) feedback)) :feedback)
        [op _ {:keys [length groups stride]}] (nodes (first outs))
        segments (into {} (for [i live :let [[op _ sub] (nodes i)] :when (= op :segment)]
                            (let [s (cp/plan sub Long/MAX_VALUE)]
                              (ad/admit! (= :segmented (:kind s)) :segment)
                              [i s])))
        direct (when (and (seq segments) (empty? feedback))
                 (direct-segment nodes users outs widths fused))
        material (vec (remove (conj (into fused inputs) direct) (sort live)))]
    ;; Ordered unless the caller separately permits permutation and regrouping.
    (ad/admit! (#{:ordered :unordered} sum-policy) :sum-policy)
    (when (some? reduction)
      (let [{:keys [width lanes tile]} reduction]
        (ad/admit! (and (= sum-policy :unordered) parallel? (= dtype :float)
                        (map? reduction) (every? #{:width :lanes :tile} (keys reduction))
                        (#{32 64 128} width) (pos-int? lanes) (<= lanes 32)
                        (pos-int? groups) (empty? indices)
                        (or (not (contains? reduction :tile))
                            (and (vector? tile) (= 2 (count tile)) (every? pos-int? tile)
                                 (<= (first tile) groups) (<= (second tile) lanes)
                                 (<= (apply *' tile) 64)))
                        (<= (*' width (:items (tree-geometry reduction groups))) Integer/MAX_VALUE)
                        (every? #(<= (*' lanes %) Integer/MAX_VALUE) widths))
                   :reduction)))
    (when parallel?
      (ad/admit! (and (empty? feedback) (= 1 (count outs)) (= outs material)
                      (= op :scatter) stride (zero? (mod length (* groups stride)))) :parallel-domain))
    {:reduction reduction :sum-policy sum-policy
     :feedback feedback :factored? factored? :parallel? parallel?
     :segments segments :direct direct :material material
     :work-items (cond reduction (:items (tree-geometry reduction groups))
                       parallel? groups
                       :else 1)}))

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

(defn- storage [{:keys [intervals widths feedback segments] :as p} {:keys [reuse? array-budget-bytes]
                                                        :or {reuse? true}}]
  (let [{:keys [buffers] :as a} (scratch/allocate intervals reuse?)
        scratch (reduce + (map second buffers))
        state (reduce + (map widths (keys feedback)))
        ;; Each segment completes before the next starts. The emitter
        ;; uses one arena disjoint from persistent slots and feedback.
        checkpoint-bytes (reduce max 0 (map :array-bytes (vals segments)))
        required (+' checkpoint-bytes (*' (j/element-bytes p) (+ scratch state)))]
    (verify-storage! (merge p a))
    (when (and (some? array-budget-bytes)
               (not (and (nat-int? array-budget-bytes) (<= required array-budget-bytes))))
      (throw (ex-info "Private arrays exceed the per-lane budget"
                      {:declined :array-budget :required required :available array-budget-bytes})))
    (assoc a :reuse? reuse? :scratch scratch :state state
           :checkpoint-bytes checkpoint-bytes :array-budget-bytes array-budget-bytes :array-bytes required)))

(defn- bindings [{:keys [dtype widths inputs outs] :as p} {:keys [streams stream-encodings shared-streams transposes] :or {shared-streams #{} transposes {}}}]
  (let [{:keys [sizes] :as bound} (layout p streams)
        encodings (or stream-encodings (vec (repeat (count sizes) :plain)))]
    (ad/admit! (and (vector? encodings) (= (count sizes) (count encodings))) :input-encoding)
    (ad/admit! (and (set? shared-streams)
                    (or (empty? shared-streams) (= dtype :float))
                    (every? #(and (nat-int? %) (< % (count sizes))) shared-streams))
               :shared-streams)
    (doseq [[encoding stream] (map vector encodings (:streams bound))]
      (when (not= :plain encoding)
        (ad/admit! (= 1 (count stream)) :encoded-stream)))
    (storage/validate-transposes! transposes shared-streams (:streams bound) encodings sizes (get-in p [:reduction :lanes]))
    (let [planes (mapv #(storage/planes dtype %1 %2) encodings sizes)]
      (assoc bound :in-size (reduce + (map widths inputs))
             :out-size (reduce + (map widths outs))
             :shared-streams shared-streams :transposes transposes :stream-encodings encodings :stream-planes planes
             :stream-bytes (mapv storage/stream-bytes planes)))))

(defn rebind
  "Rerun just the terminal binding pass on a scheduled plan. The emitter
  independently checks the complete proposal before generating code."
  [p opts]
  (merge p (bindings p opts)))

(defn- stage [pass from to reads options provides f]
  {:pass pass :from from :to to :reads reads :options options :provides provides :run f})

(def ^:private stages
  [(stage :check :equations :typed [:nodes :outs :dtype] [] [:inputs :widths]
          (fn [g _] (select-keys (j/check g) [:inputs :widths])))
   (stage :uses :typed :indexed [:nodes :outs] [] [:operands :live :users] uses)
   (stage :fusion :indexed :placed [:nodes :outs :live :users] [:fuse? :rematerialize? :feedback]
          [:fuse? :rematerialize? :decisions :owners :fused] fusion)
   (stage :schedule :placed :scheduled [:nodes :inputs :outs :widths :live :fused :users :dtype]
          [:feedback :factored? :parallel? :reduction :sum-policy]
          [:feedback :factored? :parallel? :reduction :sum-policy :work-items :material :segments :direct] schedule)
   (stage :lifetimes :scheduled :intervals [:operands :widths :outs :material :parallel?]
          [] [:intervals] lifetimes)
   (stage :allocate :intervals :storage [:dtype :intervals :widths :feedback :segments :operands :outs :material :parallel?] [:reuse? :array-budget-bytes]
          [:slots :buffers :reuse? :scratch :state :checkpoint-bytes :array-budget-bytes :array-bytes] storage)
   (stage :bind :storage :invocation [:dtype :inputs :widths :outs :reduction] [:streams :stream-encodings :shared-streams :transposes]
          [:locations :streams :shared-streams :transposes :stream-encodings :stream-planes :stream-bytes :sizes :in-size :out-size] bindings)])

(def ^:private planner (pass/pipeline :equations [:nodes :outs :dtype] stages))

(defn pipeline [] (pass/describe planner))

(defn run [g opts observe]
  (pass/run planner {:dtype (:dtype g :double) :nodes (:nodes g) :outs (:outs g)} opts observe))

(defn inspect
  "Preserve the successful prefix and the failing pass for a declined plan."
  ([g] (inspect g {}))
  ([g opts]
   (let [events (volatile! [])
         result (try {:plan (run g opts #(vswap! events conj %))}
                     (catch clojure.lang.ExceptionInfo e
                       (if (:declined (ex-data e)) {:failure (ex-data e)} (throw e))))]
     (let [report (assoc result :stages @events)]
       (if-let [p (:plan result)]
         (try (admit-source! p) report
              (catch clojure.lang.ExceptionInfo e
                (if (:declined (ex-data e))
                  (assoc (dissoc report :plan) :failure (assoc (ex-data e) :pass :emit))
                  (throw e))))
         report)))))

(defn storage-attempts
  "Retry only when the failed placement actually materialized a shared
  input expression eligible for recomputation. Reuse the lowered graph."
  [graph budget mode]
  (let [opts {:array-budget-bytes budget}
        attempt (assoc (inspect graph opts) :mode mode)
        decisions (some #(get-in % [:facts :decisions]) (:stages attempt))]
    (cond-> [attempt]
      (and (= :array-budget (get-in attempt [:failure :declined]))
           (some #(and (= :shared (decisions %)) (recomputable? (:nodes graph) %))
                 (range (count decisions))))
      (conj (assoc (inspect graph (assoc opts :rematerialize? true))
                   :mode mode :rematerialize? true)))))

(defn explain-value
  "Explain a slot of a completed plan, including reuse of its physical storage."
  [{:keys [nodes widths outs users decisions slots intervals parallel? direct segments]} id]
  (ad/admit! (and (nat-int? id) (< id (count nodes))) :value-id)
  (let [slot (slots id)
        interval (some (fn [[i end _]] (when (= i id) [i end])) intervals)]
    (cond-> {:id id :equation (nodes id) :width (widths id)
             :consumers (users id) :decision (decisions id)
             :outputs (vec (keep-indexed #(when (= id %2) %1) outs))}
      (some? slot)
      (assoc :buffer slot :lifetime interval
             :shares-with (vec (sort (for [[i s] slots :when (and (= slot s) (not= i id))] i))))
      (segments id) (assoc :checkpoint (segments id))
      (or (= id direct) (and parallel? (= id (first outs)))) (assoc :write :direct))))
