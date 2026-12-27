(ns raster.compiler.ir.distributed-plan
  "Certified, backend-neutral planning across a device topology.

   A DistributedPlan does not contain communicator, queue, event, or buffer handles.  It maps
   AbstractValues to checked shard rectangles, embeds optional shard-local LinkPlan/ExecutionPlan
   values, and orders compute and point-to-point transfer steps.  `simulate` interprets that
   explicit schedule over exclusive per-device compute lanes and directed links, allowing compute
   and communication to overlap while accounting for link bandwidth, latency, bytes, and device
   memory capacity.

   Native MPI/NCCL/RCCL/oneCCL/UCX resources are later realizations of this contract."
  (:require [clojure.set :as set]
            [raster.compiler.core.request :as request]
            [raster.compiler.core.dtype :as dtype]
            [raster.compiler.ir.abstract-value :as abstract-value]
            [raster.compiler.ir.buffer-view :as buffer-view]
            [raster.compiler.ir.distributed-compute :as compute]
            [raster.compiler.ir.distributed-readiness :as readiness]
            [raster.compiler.ir.execution-plan :as execution-plan]
            [raster.compiler.ir.link-plan :as link-plan]
            [raster.compiler.ir.numerical-contract :as numerical-contract]
            [raster.compiler.ir.scan :as scan]
            [raster.gpu.measurement :as measurement]
            [raster.compiler.passes.parallel.collective-combine :as collective-arithmetic]
            [raster.compiler.ir.validate :refer [fail! finite-number? non-negative-number?
                                                  positive-number? unique-by!]]))

(def shard-kinds #{:replicated :partitioned})
(def shard-ownerships #{:owned :replica})
(def step-kinds #{:compute :transfer})
(def collective-kinds #{:all-reduce :all-gather :reduce-scatter :broadcast})
(def halo-boundaries #{:nonperiodic :periodic})
(def halo-destination-modes #{:copy :combine})

(defrecord DeviceMesh [axes devices])
(defrecord DeviceResource [id memory-capacity-bytes descriptor attributes])
(defrecord TopologyLink [id source target kind bandwidth-bytes-s latency-ns attributes])
(defrecord ClusterTopology [devices links])
(defrecord ValueShard [id value device offsets shape ownership])
(defrecord CollectiveGroup [id devices])
(defrecord CommunicationLeg [source target route bytes attributes])
(defrecord CollectiveOperation [id kind group value reduction root attributes])
(defrecord CollectiveSchedule [algorithm rounds numerical-mode attributes])
(defrecord ScheduledCollective [operation schedule dependencies steps completions])
(defrecord CollectiveRefinement [operation group value numerical inputs nodes outputs])
(defrecord HaloExchange [id value axis width boundary combine attributes])
(defrecord ScheduledHalo [exchange routes dependencies steps completions])
(defrecord DistributedStep
           [id kind device source target route value bytes duration-ns dependencies
            peak-memory-bytes attributes])
(defrecord DistributedPlan
           [id mesh topology values shards collective-groups collectives
            halos device-plans copy-bindings refinements steps outputs attributes])
(defrecord DistributedPlanCertificate
           [plan-id mesh-shape shard-coverage collectives halos
            route-costs cost-vector device-plans copy-bindings refinements])
(defrecord CertifiedDistributedPlan [plan certificate])

(defn ^:no-doc caller-math-options
  "Canonical independent caller intent. Retained plans/artifacts are never consent."
  [options]
  (when-not (or (nil? options)
                (and (map? options) (set/subset? (set (keys options)) #{:scalar-math})))
    (fail! "distributed caller intent accepts only scalar-math"
           :distributed-math-options {:options options}))
  (let [policy (numerical-contract/validate-scalar-math-policy! (:scalar-math options))]
    ;; Empty intent preserves the existing default physical certificate representation:
    ;; absent and explicitly empty policies must not manufacture retained schedule attributes.
    (if (seq (:overrides policy)) {:scalar-math policy} {})))

(defn device-mesh? [value] (instance? DeviceMesh value))
(defn device-resource? [value] (instance? DeviceResource value))
(defn topology-link? [value] (instance? TopologyLink value))
(defn cluster-topology? [value] (instance? ClusterTopology value))
(defn value-shard? [value] (instance? ValueShard value))
(defn collective-group? [value] (instance? CollectiveGroup value))
(defn communication-leg? [value] (instance? CommunicationLeg value))
(defn collective-operation? [value] (instance? CollectiveOperation value))
(defn collective-schedule? [value] (instance? CollectiveSchedule value))
(defn scheduled-collective? [value] (instance? ScheduledCollective value))
(defn halo-exchange? [value] (instance? HaloExchange value))
(defn scheduled-halo? [value] (instance? ScheduledHalo value))
(defn distributed-step? [value] (instance? DistributedStep value))
(defn distributed-plan? [value] (instance? DistributedPlan value))
(defn certificate? [value] (instance? DistributedPlanCertificate value))
(defn certified-plan? [value] (instance? CertifiedDistributedPlan value))

(defn mesh
  "Construct a rectangular row-major device mesh.

   `axes` is an ordered vector such as `[{:name :data :size 2} {:name :model :size 4}]`.
   `devices` contains exactly the product of axis sizes."
  [axes devices]
  (let [axes (vec axes)
        devices (vec devices)]
    (when-not (and (seq axes)
                   (every? #(and (map? %) (keyword? (:name %))
                                 (pos-int? (:size %))) axes))
      (fail! "device mesh axes must have keyword names and positive integer sizes"
             :distributed-mesh-axes {:axes axes}))
    (unique-by! "device mesh axes" :distributed-mesh-axis-identities :name axes)
    (when (some nil? devices)
      (fail! "device mesh identities must be non-nil"
             :distributed-mesh-device {:devices devices}))
    (unique-by! "device mesh devices" :distributed-mesh-device-identities identity devices)
    (let [expected (reduce * 1 (map :size axes))]
      (when-not (= expected (count devices))
        (fail! "device mesh extent differs from its row-major device vector"
               :distributed-mesh-extent
               {:axes axes :expected expected :actual (count devices)})))
    (->DeviceMesh axes devices)))

(defn device
  [{:keys [id memory-capacity-bytes descriptor attributes]
    :or {attributes {}}}]
  (when (nil? id)
    (fail! "topology device requires an identity" :distributed-device-id {}))
  (when-not (and (integer? memory-capacity-bytes) (not (neg? memory-capacity-bytes)))
    (fail! "topology device memory capacity must be a non-negative integer byte count"
           :distributed-device-memory
           {:device id :memory-capacity-bytes memory-capacity-bytes}))
  (when-not (or (nil? descriptor) (map? descriptor))
    (fail! "topology device descriptor must be a map or nil"
           :distributed-device-descriptor {:device id :descriptor descriptor}))
  (when-not (map? attributes)
    (fail! "topology device attributes must be a map"
           :distributed-device-attributes {:device id :attributes attributes}))
  (->DeviceResource id memory-capacity-bytes descriptor attributes))

(defn link
  "Construct one directed topology link. Bidirectional fabrics use two directed links.

   Optional attributes :serialization-domains is a vector of distinct keyword identities.
   Links sharing a domain occupy the same exclusive physical service lane during transfer;
   this conservative model does not predict bandwidth sharing or congestion."
  [{:keys [id source target kind bandwidth-bytes-s latency-ns attributes]
    :or {kind :interconnect attributes {}}}]
  (when (or (nil? id) (nil? source) (nil? target) (= source target))
    (fail! "topology link requires distinct non-nil endpoints and an identity"
           :distributed-link-identity
           {:id id :source source :target target}))
  (when-not (keyword? kind)
    (fail! "topology link kind must be a keyword"
           :distributed-link-kind {:link id :kind kind}))
  (when-not (positive-number? bandwidth-bytes-s)
    (fail! "topology link bandwidth must be positive and finite"
           :distributed-link-bandwidth {:link id :bandwidth-bytes-s bandwidth-bytes-s}))
  (when-not (non-negative-number? latency-ns)
    (fail! "topology link latency must be non-negative and finite"
           :distributed-link-latency {:link id :latency-ns latency-ns}))
  (when-not (map? attributes)
    (fail! "topology link attributes must be a map"
           :distributed-link-attributes {:link id :attributes attributes}))
  (when (contains? attributes :serialization-domains)
    (let [domains (:serialization-domains attributes)]
      (when-not (and (vector? domains) (every? keyword? domains)
                     (= (count domains) (count (distinct domains))))
        (fail! "link serialization domains must be distinct keyword identities in a vector"
               :distributed-link-serialization-domains {:link id :domains domains}))))
  (->TopologyLink id source target kind bandwidth-bytes-s latency-ns attributes))

(defn topology
  "Construct a topology from DeviceResource and directed TopologyLink values.
   Revalidate their physical fields: a record type alone does not admit modified facts."
  [devices links]
  (let [devices (vec devices)
        links (vec links)]
    (when-not (every? device-resource? devices)
      (fail! "cluster topology devices must be DeviceResource values"
             :distributed-topology-device-type {:devices devices}))
    (when-not (every? topology-link? links)
      (fail! "cluster topology links must be TopologyLink values"
             :distributed-topology-link-type {:links links}))
    (doseq [candidate devices] (device candidate))
    (doseq [candidate links] (link candidate))
    (unique-by! "cluster topology devices" :distributed-topology-device-identities :id devices)
    (unique-by! "cluster topology links" :distributed-topology-link-identities :id links)
    (let [device-ids (set (map :id devices))]
      (doseq [candidate links]
        (when-not (and (contains? device-ids (:source candidate))
                       (contains? device-ids (:target candidate)))
          (fail! "topology link endpoint is not a declared device"
                 :distributed-link-endpoint
                 {:link (:id candidate) :source (:source candidate)
                  :target (:target candidate) :devices device-ids}))))
    (->ClusterTopology (into {} (map (juxt :id identity)) devices)
                       (into {} (map (juxt :id identity)) links))))

(defn shard
  [{:keys [id value device offsets shape ownership]
    :or {ownership :owned}}]
  (when (or (nil? id) (nil? value) (nil? device))
    (fail! "value shard requires shard, value, and device identities"
           :distributed-shard-identity {:id id :value value :device device}))
  (when-not (and (vector? offsets) (every? #(and (integer? %) (not (neg? %))) offsets)
                 (vector? shape) (every? pos-int? shape)
                 (= (count offsets) (count shape)))
    (fail! "value shard requires equal-rank non-negative offsets and positive shapes"
           :distributed-shard-shape {:id id :offsets offsets :shape shape}))
  (when-not (contains? shard-ownerships ownership)
    (fail! "value shard has an unsupported ownership contract"
           :distributed-shard-ownership
           {:id id :ownership ownership :allowed shard-ownerships}))
  (->ValueShard id value device offsets shape ownership))

(defn compute-step
  [{:keys [id device duration-ns dependencies peak-memory-bytes attributes]
    :or {dependencies [] peak-memory-bytes 0 attributes {}}}]
  (->DistributedStep id :compute device nil nil [] nil nil duration-ns
                     (vec dependencies) peak-memory-bytes attributes))

(defn transfer-step
  [{:keys [id source target route value bytes dependencies attributes]
    :or {dependencies [] attributes {}}}]
  (->DistributedStep id :transfer nil source target (vec route) value bytes nil
                     (vec dependencies) 0 attributes))

(defn collective-group
  [id devices]
  (let [devices (vec devices)]
    (when (or (nil? id) (< (count devices) 2) (some nil? devices)
              (not= (count devices) (count (distinct devices))))
      (fail! "collective group requires an identity and at least two unique devices"
             :distributed-collective-group {:id id :devices devices}))
    (->CollectiveGroup id devices)))

(defn communication-leg
  [{:keys [source target route bytes attributes] :or {attributes {}}}]
  (when-not (and source target (not= source target)
                 (vector? route) (seq route)
                 (integer? bytes) (not (neg? bytes))
                 (map? attributes))
    (fail! "communication leg requires distinct endpoints, a route, and non-negative bytes"
           :distributed-communication-leg
           {:source source :target target :route route :bytes bytes :attributes attributes}))
  (->CommunicationLeg source target route bytes attributes))

(defn collective-operation
  [{:keys [id kind group value reduction root attributes] :or {attributes {}}}]
  (when (or (nil? id) (not (contains? collective-kinds kind))
            (nil? group) (nil? value) (not (map? attributes)))
    (fail! "collective operation requires an identity, kind, group, value, and attributes"
           :distributed-collective-operation
           {:id id :kind kind :group group :value value :attributes attributes}))
  (when (and (contains? #{:all-reduce :reduce-scatter} kind)
             (not (scan/associative-scan? reduction)))
    (fail! "reducing collective requires a certified associative reduction"
           :distributed-collective-reduction {:id id :kind kind :reduction reduction}))
  (when (and (not (contains? #{:all-reduce :reduce-scatter} kind)) reduction)
    (fail! "non-reducing collective cannot carry a reduction contract"
           :distributed-collective-reduction {:id id :kind kind :reduction reduction}))
  (when (and (= :broadcast kind) (nil? root))
    (fail! "broadcast collective requires a root device"
           :distributed-collective-root {:id id}))
  (when (and (not= :broadcast kind) root)
    (fail! "only broadcast collectives may carry a root device"
           :distributed-collective-root {:id id :kind kind :root root}))
  (when reduction (scan/validate! reduction))
  (->CollectiveOperation id kind group value reduction root attributes))

(defn collective-schedule
  "Construct an analytical communication schedule. An empty numerical mode is unspecified,
   not execution consent. A declared mode uses the shared numerical-contract schema; validating
   that declaration does not prove that communication legs implement the reduction."
  [{:keys [algorithm rounds numerical-mode attributes]
    :or {numerical-mode {} attributes {}}}]
  (let [rounds (mapv (fn [round] (mapv communication-leg round)) rounds)]
    (when-not (and (keyword? algorithm) (seq rounds) (every? seq rounds)
                   (map? numerical-mode) (map? attributes))
      (fail! "collective schedule requires an algorithm and non-empty communication rounds"
             :distributed-collective-schedule
             {:algorithm algorithm :rounds rounds :numerical-mode numerical-mode
              :attributes attributes}))
    (when (seq numerical-mode)
      (numerical-contract/validate! numerical-mode
                                    {:reason :distributed-collective-numerical-contract
                                     :ir :collective-schedule}))
    (doseq [[round-index round] (map-indexed vector rounds)]
      (let [link-ids (mapcat :route round)]
        (when-not (= (count link-ids) (count (distinct link-ids)))
          (fail! "parallel collective legs cannot claim the same directed link"
                 :distributed-collective-round-link-conflict
                 {:round round-index :links (vec link-ids)}))))
    (->CollectiveSchedule algorithm rounds numerical-mode attributes)))

(defn schedule-collective
  "Expand a semantic collective's communication schedule to topology-routed transfer steps.

   Each round is a barrier: its legs may overlap, and the next round waits for all of them. The
   semantic CollectiveOperation is retained beside these cost/execution steps."
  [operation schedule dependencies]
  (let [operation (collective-operation operation)
        schedule (collective-schedule schedule)
        dependencies (vec dependencies)
        {:keys [steps completions]}
        (reduce
         (fn [{:keys [steps completions]} [round-index legs]]
           (let [waits (if (zero? round-index) dependencies completions)
                 round-steps
                 (mapv (fn [leg-index leg]
                         (transfer-step
                          {:id [(:id operation) :round round-index :leg leg-index]
                           :source (:source leg) :target (:target leg)
                           :route (:route leg) :value (:value operation) :bytes (:bytes leg)
                           :dependencies waits
                           :attributes (merge (:attributes leg)
                                              {:collective (:id operation)
                                               :collective-kind (:kind operation)
                                               :algorithm (:algorithm schedule)
                                               :round round-index :leg leg-index})}))
                       (range) legs)]
             {:steps (into steps round-steps)
              :completions (mapv :id round-steps)}))
         {:steps [] :completions []}
         (map-indexed vector (:rounds schedule)))]
    (->ScheduledCollective operation schedule dependencies steps completions)))

(defn refinement-facts
  "Independently check a full-array all-reduce's immutable contribution DAG.

   Inputs map fresh SSA identities to participants. Copy nodes preserve ancestry; local binary
   combine nodes union disjoint ancestry. Every participant output must contain every input once.
   Returned dependencies follow SSA producers, not caller assertions. This is an algorithm proof,
   not physical binding or transport admission; topology, generated combines, buffer ranges and
   readiness must still be checked when projecting it to an executable DistributedPlan."
  [{:keys [operation group value numerical inputs nodes outputs] :as refinement}]
  (when-not (and (instance? CollectiveRefinement refinement)
                 (= #{:operation :group :value :numerical :inputs :nodes :outputs}
                    (set (keys refinement))))
    (fail! "expected a closed CollectiveRefinement"
           :distributed-refinement-type {}))
  (when-not (and (collective-operation? operation) (collective-group? group))
    (fail! "refinement needs retained collective declarations"
           :distributed-refinement-declarations {}))
  (when-not (and (= operation (collective-operation operation))
                 (= group (collective-group (:id group) (:devices group)))
                 (= :all-reduce (:kind operation))
                 (= (:group operation) (:id group)))
    (fail! "refinement currently requires a complete all-reduce group"
           :distributed-refinement-declarations {:operation (:id operation)}))
  (abstract-value/validate! value)
  (let [participants (set (:devices group))
        algebra (:reduction operation)
        dt (:dtype value)]
    (when-not (and (= :tensor (:kind value)) (= {:kind :plain} (:representation value))
                   (every? pos-int? (:shape value))
                   (= dt (:dtype algebra))
                   (= :replicated (get-in value [:sharding :kind]))
                   (= participants (set (get-in value [:sharding :devices]))))
      (fail! "all-reduce refinement requires static plain tensors replicated over its group"
             :distributed-refinement-value {:value value}))
    (numerical-contract/validate! numerical {:reason :distributed-refinement-numerical
                                            :ir :collective-refinement})
    ;; A monoid certificate does not establish bitwise floating-point associativity. This first
    ;; tree refinement requires explicit reassociation with unchanged accumulation dtype.
    (when-not (and (= :reassociated (:mode numerical))
                   (= dt (:accumulator-dtype numerical)))
      (fail! "all-reduce tree requires explicit same-dtype reassociation policy"
             :distributed-refinement-numerical {:numerical numerical :dtype dt}))
    (when-not (and (map? inputs) (every? some? (keys inputs))
                   (= (count inputs) (count participants))
                   (= participants (set (vals inputs)))
                   (vector? nodes) (map? outputs)
                   (= participants (set (keys outputs))))
      (fail! "refinement needs exactly one input and output per participant"
             :distributed-refinement-boundary {:inputs inputs :outputs outputs}))
    (let [initial (into {} (map (fn [[id device]]
                                 [id {:device device :contributors #{device}
                                      :expression [:input id] :producer nil}])) inputs)
          {:keys [values dependencies]}
          (reduce
           (fn [{:keys [values dependencies]} {:keys [id kind input target route left right device]
                                              :as node}]
             (let [fields (case kind
                            :copy #{:id :kind :input :target :route}
                            :combine #{:id :kind :left :right :device}
                            nil)
                   operands (case kind :copy [input] :combine [left right] [])]
               (when-not (and fields (= fields (set (keys node)))
                              (some? id) (not (contains? values id))
                              (every? #(contains? values %) operands))
                 (fail! "refinement nodes need closed, fresh, earlier-only SSA definitions"
                        :distributed-refinement-node {:node node}))
               (let [facts
                     (case kind
                       :copy
                       (let [source (get values input)]
                         (when-not (and (contains? participants target)
                                        (not= target (:device source))
                                        (vector? route) (seq route) (every? some? route))
                           (fail! "copy needs another participant and an explicit route"
                                  :distributed-refinement-copy {:node node}))
                         (assoc source :device target :producer id))
                       :combine
                       (let [lhs (get values left) rhs (get values right)]
                         (when-not (and (= device (:device lhs) (:device rhs))
                                        (empty? (set/intersection (:contributors lhs)
                                                                  (:contributors rhs))))
                           (fail! "local combine requires co-located, disjoint contributions"
                                  :distributed-refinement-combine {:node node}))
                         {:device device
                          :contributors (set/union (:contributors lhs) (:contributors rhs))
                          :expression [(:combine algebra) (:expression lhs) (:expression rhs)]
                          :producer id}))]
                 {:values (assoc values id facts)
                  :dependencies (assoc dependencies id
                                       (vec (distinct (keep #(get-in values [% :producer])
                                                            operands))))})))
           {:values initial :dependencies {}} nodes)]
      (doseq [[device id] outputs]
        (let [facts (get values id)]
          (when-not (and (= device (:device facts)) (= participants (:contributors facts)))
            (fail! "each all-reduce output must contain every participant exactly once"
                   :distributed-refinement-output {:device device :output id :facts facts}))))
      {:values values :dependencies dependencies
       :outputs (into {} (map (fn [[device id]] [device (get values id)])) outputs)})))

(defn collective-refinement
  "Construct a checked semantic all-reduce contribution witness, without allocating or emitting.
   Copies and combines retain distinct immutable SSA identities; storage donation is a later
   liveness refinement. This witness is not yet an executable DistributedPlan."
  [options]
  (let [expected #{:operation :group :value :numerical :inputs :nodes :outputs}]
    (when-not (and (map? options) (= expected (set (keys options))))
      (fail! "collective refinement requires its closed semantic schema"
             :distributed-refinement-type {}))
    (let [refinement (map->CollectiveRefinement options)]
      (refinement-facts refinement)
      refinement)))

(defn halo-exchange
  "Declare a semantic neighbor exchange along one partitioned axis.

   `boundary` is `:nonperiodic` (only adjacent shards exchange) or `:periodic` (the last and first
   shards also exchange across the wrap edge). `combine` is nil for a copy into the target's ghost
   region, or a certified associative reduction when the source face accumulates into the target's
   owned face, as direct stiffness summation, deposition and force return require."
  [{:keys [id value axis width boundary combine attributes]
    :or {boundary :nonperiodic attributes {}}}]
  (when-not (and id value (integer? axis) (not (neg? axis))
                 (pos-int? width) (contains? halo-boundaries boundary) (map? attributes))
    (fail! "halo exchange requires a value, axis, positive width, and supported boundary policy"
           :distributed-halo-exchange
           {:id id :value value :axis axis :width width
            :boundary boundary :attributes attributes}))
  (when (and combine (not (scan/associative-scan? combine)))
    (fail! "accumulating halo exchange requires a certified associative reduction"
           :distributed-halo-combine {:id id :combine combine}))
  (when combine (scan/validate! combine))
  (->HaloExchange id value axis width boundary combine attributes))

(defn- halo-face
  "Global rectangle of a shard's owned face of `width` cells on `side` of `axis`."
  [candidate axis width side]
  (let [offsets (:offsets candidate)
        shape (:shape candidate)
        start (case side
                :lower (nth offsets axis)
                :upper (+ (nth offsets axis) (nth shape axis) (- width)))]
    {:offsets (assoc offsets axis start)
     :shape (assoc shape axis width)}))

(defn- halo-destination
  "Where a received face lands on the target.

   Copy mode writes the ghost strip beyond the target's owned extent, expressed in the target's
   local frame so a lower ghost has a negative offset. Combine mode accumulates into the target's
   owned face, expressed in the global frame."
  [target axis width side mode]
  (case mode
    :copy (let [rank (count (:shape target))
                offsets (vec (repeat rank 0))
                start (case side :lower (- width) :upper (nth (:shape target) axis))]
            {:frame :target-local
             :offsets (assoc offsets axis start)
             :shape (assoc (:shape target) axis width)})
    :combine (assoc (halo-face target axis width side) :frame :global)))

(defn- pack-halo-rounds
  "Greedily assign legs to the earliest round in which none of their directed links is claimed.

   Legs of one round overlap; a later round waits for the previous round's completions. The
   packing is deterministic in leg order, so a re-derived schedule reproduces the same rounds."
  [legs]
  (reduce
   (fn [rounds leg]
     (let [links (set (get-in leg [:leg :route]))
           index (or (some (fn [[i round]]
                             (when (empty? (set/intersection links (:links round))) i))
                           (map-indexed vector rounds))
                     (count rounds))
           round (get rounds index {:links #{} :legs []})]
       (assoc rounds index
              (-> round
                  (update :links set/union links)
                  (update :legs conj leg)))))
   []
   legs))

(defn schedule-halo
  "Derive a neighbor exchange from certified axis-partitioned shards.

   `routes` maps `[source-device target-device]` to an ordered directed-link path. Adjacent shard
   pairs exchange their faces in both directions; a periodic boundary adds the wrap edge between
   the last and first shards. Legs are packed into rounds so that no round claims one directed
   link twice; a later round depends on the completions of the previous one. Exact source
   rectangles, destination regions, byte counts and the round index are retained on each transfer
   step."
  [exchange abstract shards routes dependencies]
  (let [exchange (halo-exchange exchange)
        {:keys [id value axis width boundary combine]} exchange
        mode (if combine :combine :copy)
        sharding (:sharding abstract)
        global-shape (:shape abstract)
        candidates (if (and (vector? global-shape) (< axis (count global-shape)))
                     (vec (sort-by #(nth (:offsets %) axis) shards))
                     [])]
    (when-not (and (abstract-value/abstract-value? abstract)
                   (= :partitioned (:kind sharding)) (= axis (:axis sharding))
                   (< axis (count global-shape)) (>= (count candidates) 2))
      (fail! "halo exchange requires a matching axis-partitioned AbstractValue"
             :distributed-halo-sharding
             {:halo id :axis axis :sharding sharding :shards candidates}))
    (when (and combine (not= (:dtype combine) (:dtype abstract)))
      (fail! "halo combine dtype differs from its AbstractValue"
             :distributed-halo-combine-dtype
             {:halo id :combine (:dtype combine) :value (:dtype abstract)}))
    (when-not (map? routes)
      (fail! "halo schedule routes must be keyed by device pairs"
             :distributed-halo-routes {:halo id :routes routes}))
    (doseq [candidate candidates]
      (when (< (nth (:shape candidate) axis) width)
        (fail! "halo width exceeds a local owned shard"
               :distributed-halo-width
               {:halo id :shard (:id candidate) :width width
                :local-extent (nth (:shape candidate) axis)})))
    (let [face-elements (* width (reduce * 1 (keep-indexed
                                              (fn [i extent] (when (not= i axis) extent))
                                              global-shape)))
          bytes (* face-elements (dtype/bytes-of (:dtype abstract)))
          adjacent (map-indexed (fn [i pair] [i false pair]) (partition 2 1 candidates))
          edges (cond-> (vec adjacent)
                  (= :periodic boundary)
                  (conj [(dec (count candidates)) true [(peek candidates) (first candidates)]]))
          legs
          (vec
           (mapcat
            (fn [[edge-index wrap? [left right]]]
              (mapv
               (fn [[direction source target side destination-side]]
                 (let [route (get routes [(:device source) (:device target)])]
                   (when-not route
                     (fail! "halo schedule lacks a route for an adjacent shard pair"
                            :distributed-halo-route
                            {:halo id :source (:device source) :target (:device target)}))
                   {:edge edge-index :direction direction :wrap wrap?
                    :leg (communication-leg
                          {:source (:device source) :target (:device target)
                           :route (vec route) :bytes bytes
                           :attributes {:source-shard (:id source)
                                        :target-shard (:id target)
                                        :source-region (halo-face source axis width side)
                                        :destination-side destination-side
                                        :destination-mode mode
                                        :destination-region
                                        (halo-destination target axis width
                                                          destination-side mode)}})}))
               [[:forward left right :upper :lower]
                [:backward right left :lower :upper]]))
            edges))
          rounds (pack-halo-rounds legs)
          {:keys [steps completions]}
          (reduce
           (fn [{:keys [steps completions]} [round-index round]]
             (let [waits (if (zero? round-index) (vec dependencies) completions)
                   round-steps
                   (mapv (fn [{:keys [edge direction wrap leg]}]
                           (transfer-step
                            {:id [id :edge edge direction]
                             :source (:source leg) :target (:target leg) :route (:route leg)
                             :value value :bytes (:bytes leg) :dependencies waits
                             :attributes (merge (:attributes leg)
                                                {:halo id :axis axis :width width
                                                 :boundary boundary
                                                 :edge edge :direction direction
                                                 :wrap wrap :round round-index})}))
                         (:legs round))]
               {:steps (into steps round-steps)
                :completions (mapv :id round-steps)}))
           {:steps [] :completions []}
           (map-indexed vector rounds))]
      (->ScheduledHalo exchange routes (vec dependencies) steps completions))))

(defn- concrete-shape!
  [value-id value]
  (let [shape (:shape value)]
    ;; An explicit empty shape is a rank-zero tensor with one element, not an unknown shape.
    ;; It can be replicated; the ordinary partition-axis check rejects partitioning rank zero.
    (when-not (and (vector? shape) (every? #(and (integer? %) (pos? %)) shape))
      (fail! "distributed shard certification requires an explicit concrete shape with positive dimensions"
             :distributed-value-shape {:value value-id :shape shape}))
    shape))

(defn- validate-shard-bounds!
  [value-id global-shape candidate]
  (when-not (value-shard? candidate)
    (fail! "distributed value mapping contains a non-ValueShard"
           :distributed-shard-type {:value value-id :shard candidate}))
  (when-not (= value-id (:value candidate))
    (fail! "value shard names a different global value"
           :distributed-shard-value
           {:value value-id :shard (:id candidate) :actual (:value candidate)}))
  (when-not (= (count global-shape) (count (:shape candidate)) (count (:offsets candidate)))
    (fail! "value shard rank differs from its global value"
           :distributed-shard-rank
           {:value value-id :global-shape global-shape :shard (:id candidate)
            :offsets (:offsets candidate) :shape (:shape candidate)}))
  (doseq [[axis global offset extent]
          (map vector (range) global-shape (:offsets candidate) (:shape candidate))]
    (when (> (+ offset extent) global)
      (fail! "value shard lies outside its global value"
             :distributed-shard-bounds
             {:value value-id :shard (:id candidate) :axis axis
              :global global :offset offset :extent extent}))))

(defn- validate-replicated-shards!
  [mesh value-id global-shape sharding candidates]
  (let [expected-devices (vec (or (:devices sharding) (:devices mesh)))
        actual-devices (mapv :device candidates)]
    (when-not (= (set expected-devices) (set actual-devices))
      (fail! "replicated value does not cover its declared device group"
             :distributed-replication-coverage
             {:value value-id :expected expected-devices :actual actual-devices}))
    (when-not (= (count expected-devices) (count actual-devices))
      (fail! "replicated value has duplicate device placements"
             :distributed-replication-duplicate
             {:value value-id :devices actual-devices}))
    (doseq [candidate candidates]
      (when-not (and (= (vec (repeat (count global-shape) 0)) (:offsets candidate))
                     (= global-shape (:shape candidate))
                     (= :replica (:ownership candidate)))
        (fail! "replicated shard must cover the full value and carry replica ownership"
               :distributed-replication-shape
               {:value value-id :shard candidate :global-shape global-shape})))))

(defn- validate-partitioned-shards!
  [value-id global-shape sharding candidates]
  (let [axis (:axis sharding)
        rank (count global-shape)]
    (when-not (and (integer? axis) (<= 0 axis) (< axis rank))
      (fail! "partitioned sharding requires an in-range integer axis"
             :distributed-partition-axis {:value value-id :axis axis :rank rank}))
    (when-let [expected-devices (:devices sharding)]
      (when-not (= (set expected-devices) (set (map :device candidates)))
        (fail! "partitioned value does not use its declared device group"
               :distributed-partition-devices
               {:value value-id :expected expected-devices
                :actual (mapv :device candidates)})))
    (doseq [candidate candidates
            other-axis (range rank)
            :when (not= axis other-axis)]
      (when-not (and (zero? (nth (:offsets candidate) other-axis))
                     (= (nth global-shape other-axis)
                        (nth (:shape candidate) other-axis)))
        (fail! "an axis-partitioned shard must cover every unsharded dimension"
               :distributed-partition-orthogonal-shape
               {:value value-id :axis axis :shard candidate
                :global-shape global-shape})))
    (when-not (every? #(= :owned (:ownership %)) candidates)
      (fail! "partitioned shards must carry owned, non-replicated storage"
             :distributed-partition-ownership {:value value-id :shards candidates}))
    (let [intervals (sort-by first
                             (map (fn [candidate]
                                    [(nth (:offsets candidate) axis)
                                     (+ (nth (:offsets candidate) axis)
                                        (nth (:shape candidate) axis))
                                     (:id candidate)])
                                  candidates))]
      (loop [cursor 0 remaining intervals]
        (if-let [[start end shard-id] (first remaining)]
          (if (= cursor start)
            (recur end (next remaining))
            (fail! "partitioned shards contain a gap or overlap"
                   :distributed-partition-coverage
                   {:value value-id :axis axis :expected-start cursor
                    :actual-start start :shard shard-id :intervals intervals}))
          (when-not (= cursor (nth global-shape axis))
            (fail! "partitioned shards do not cover their complete global dimension"
                   :distributed-partition-coverage
                   {:value value-id :axis axis :covered cursor
                    :global (nth global-shape axis) :intervals intervals})))))))

(defn- validate-value-shards!
  [mesh topology values shards]
  (when-not (= (set (keys values)) (set (keys shards)))
    (fail! "distributed values and shard mappings must have identical identities"
           :distributed-shard-values
           {:values (set (keys values)) :shards (set (keys shards))}))
  (doseq [[value-id value] values]
    (abstract-value/validate! value)
    (let [global-shape (concrete-shape! value-id value)
          candidates (vec (get shards value-id))
          sharding (:sharding value)]
      (when-not (seq candidates)
        (fail! "distributed value requires at least one physical shard"
               :distributed-shard-empty {:value value-id}))
      (unique-by! "value shards" :distributed-shard-identities :id candidates)
      (unique-by! "value shard devices" :distributed-shard-device-identities :device candidates)
      (doseq [candidate candidates]
        (validate-shard-bounds! value-id global-shape candidate)
        (when-not (contains? (set (:devices mesh)) (:device candidate))
          (fail! "value shard is placed outside the device mesh"
                 :distributed-shard-device
                 {:value value-id :shard (:id candidate) :device (:device candidate)}))
        (when-not (contains? (set (keys (:devices topology))) (:device candidate))
          (fail! "value shard is placed outside the cluster topology"
                 :distributed-shard-topology-device
                 {:value value-id :shard (:id candidate) :device (:device candidate)})))
      (when-not (and (map? sharding) (contains? shard-kinds (:kind sharding)))
        (fail! "distributed value requires an explicit supported sharding facet"
               :distributed-value-sharding
               {:value value-id :sharding sharding :allowed shard-kinds}))
      (case (:kind sharding)
        :replicated (validate-replicated-shards! mesh value-id global-shape sharding candidates)
        :partitioned (validate-partitioned-shards! value-id global-shape sharding candidates)))))

(defn- route-links!
  [topology {:keys [id source target route]}]
  (when-not (and (seq route) (vector? route))
    (fail! "cross-device transfer requires a non-empty ordered route"
           :distributed-transfer-route {:step id :source source :target target :route route}))
  (loop [current source remaining route resolved []]
    (if-let [link-id (first remaining)]
      (let [candidate (get (:links topology) link-id)]
        (when-not candidate
          (fail! "transfer route names an undeclared topology link"
                 :distributed-transfer-link {:step id :link link-id}))
        (when-not (topology-link? candidate)
          (fail! "transfer route requires a TopologyLink value"
                 :distributed-topology-link-type {:step id :link link-id}))
        ;; Cost queries also occur before a whole plan is constructed. Revalidate only
        ;; visited links here, rather than rescanning the entire topology for each route.
        (link candidate)
        (when-not (= link-id (:id candidate))
          (fail! "transfer route link index does not match its record identity"
                 :distributed-topology-index {:step id :link link-id :record-id (:id candidate)}))
        (when-not (= current (:source candidate))
          (fail! "transfer route is not directionally contiguous"
                 :distributed-transfer-continuity
                 {:step id :link link-id :expected-source current
                  :actual-source (:source candidate)}))
        (recur (:target candidate) (next remaining) (conj resolved candidate)))
      (do
        (when-not (= current target)
          (fail! "transfer route does not terminate at its target device"
                 :distributed-transfer-target
                 {:step id :expected target :actual current :route route}))
        resolved))))

(defn transfer-duration-ns
  "Topology cost for one transfer: path latency plus bytes at the route bottleneck bandwidth.

   This cut-through model is an optimistic analytic seed. Measured route costs can later replace
   it without changing the plan or its byte accounting."
  [topology transfer]
  (let [links (route-links! topology transfer)
        latency (reduce + 0.0 (map :latency-ns links))
        bottleneck (reduce min (map :bandwidth-bytes-s links))
        serialization (* (/ (double (:bytes transfer)) bottleneck) 1.0e9)]
    (long (Math/ceil (+ latency serialization)))))

(defn project-refinement
  "Derive ordinary copy/compute steps and SSA storage declarations from a checked refinement.

   Input producers are retained compute steps, one per semantic input. Combine costs are explicit
   analytical estimates, not target defaults. Copy routes use the existing topology authority.
   The result is a structural projection, not execution admission: local generated arithmetic,
   physical endpoints, readiness and enclosing-plan certificate binding remain obligations."
  [refinement cluster input-producers combine-costs]
  (let [facts (refinement-facts refinement)
        inputs (:inputs refinement)
        nodes (:nodes refinement)
        combine-ids (into #{} (keep #(when (= :combine (:kind %)) (:id %))) nodes)
        elements (reduce *' 1 (get-in refinement [:value :shape]))
        bytes (*' elements (dtype/bytes-of (get-in refinement [:value :dtype])))]
    (when-not (and (cluster-topology? cluster)
                   (= cluster (topology (vals (:devices cluster)) (vals (:links cluster)))))
      (fail! "collective projection requires a revalidated topology"
             :distributed-refinement-topology {}))
    (when-not (and (map? input-producers) (= (set (keys inputs)) (set (keys input-producers)))
                   (every? (fn [[id producer]]
                             (and (distributed-step? producer) (= :compute (:kind producer))
                                  (= producer (compute-step producer))
                                  (= (get inputs id) (:device producer))
                                  (some? (:id producer))
                                  (positive-number? (:duration-ns producer))
                                  (integer? (:peak-memory-bytes producer))
                                  (not (neg? (:peak-memory-bytes producer))))) input-producers))
      (fail! "every collective input requires its retained same-device compute producer"
             :distributed-refinement-input-producers {}))
    (when-not (and (map? combine-costs) (= combine-ids (set (keys combine-costs)))
                   (every? (fn [cost]
                             (and (map? cost) (= #{:duration-ns :peak-memory-bytes} (set (keys cost)))
                                  (positive-number? (:duration-ns cost))
                                  (integer? (:peak-memory-bytes cost))
                                  (not (neg? (:peak-memory-bytes cost))))) (vals combine-costs)))
      (fail! "every combine requires an explicit closed resource estimate"
             :distributed-refinement-combine-costs {}))
    (when (> bytes Long/MAX_VALUE)
      (fail! "collective payload exceeds representable byte extents"
             :distributed-refinement-bytes {:bytes bytes}))
    (let [producer-ids (mapv :id (vals input-producers))
          node-ids (mapv :id nodes)]
      (when-not (= (count (concat producer-ids node-ids))
                   (count (distinct (concat producer-ids node-ids))))
        (fail! "collective producers and projected steps need distinct identities"
               :distributed-refinement-step-identities {})))
    (let [producer (fn [id] (or (get-in facts [:values id :producer])
                               (:id (get input-producers id))))
          values (into {} (map (fn [[id fact]]
                                [id (assoc (:value refinement)
                                           :sharding {:kind :replicated :devices [(:device fact)]})]))
                       (:values facts))
          shards (into {} (map (fn [[id value]]
                                [id [(shard {:id id :value id
                                             :device (get-in facts [:values id :device])
                                             :offsets (vec (repeat (count (:shape value)) 0))
                                             :shape (:shape value) :ownership :replica})]])) values)
          steps
          (mapv (fn [{:keys [id kind input target route left right device]}]
                  (let [dependencies (vec (distinct (map producer
                                                        (case kind :copy [input] :combine [left right]))))]
                    (case kind
                      :copy
                      (let [step (transfer-step {:id id :source (get-in facts [:values input :device])
                                                 :target target :route route :value input
                                                 :bytes (long bytes) :dependencies dependencies})]
                        (transfer-duration-ns cluster step)
                        step)
                      :combine
                      (compute-step (merge {:id id :device device :dependencies dependencies}
                                           (get combine-costs id)))))) nodes)]
      {:refinement refinement :input-producers input-producers
       :values values :shards shards :steps steps
       :completions (mapv (fn [device] (producer (get-in refinement [:outputs device])))
                          (get-in refinement [:group :devices]))})))

(defn- validate-collectives!
  [mesh topology values groups collectives steps]
  (when-not (and (map? groups) (every? collective-group? (vals groups))
                 (every? (fn [[id group]] (= id (:id group))) groups))
    (fail! "collective groups must map their identities to CollectiveGroup values"
           :distributed-collective-groups {:groups groups}))
  (doseq [[group-id group] groups]
    (when-not (set/subset? (set (:devices group)) (set (:devices mesh)))
      (fail! "collective group contains a device outside the mesh"
             :distributed-collective-group-device
             {:group group-id :devices (:devices group) :mesh (:devices mesh)})))
  (when-not (and (vector? collectives) (every? scheduled-collective? collectives))
    (fail! "distributed collectives must be an ordered vector of ScheduledCollective values"
           :distributed-collectives {:collectives collectives}))
  (unique-by! "distributed collectives" :distributed-collective-identities
              (comp :id :operation) collectives)
  (let [step-by-id (into {} (map (juxt :id identity)) steps)]
    (doseq [{:keys [operation schedule dependencies steps completions] :as scheduled} collectives]
      (let [{:keys [id kind group value reduction root]} operation
            group-value (get groups group)
            abstract (get values value)
            devices (set (:devices group-value))
            sharding (:sharding abstract)
            sharding-devices (set (or (:devices sharding) (:devices mesh)))
            expected (schedule-collective operation schedule dependencies)]
        (when-not group-value
          (fail! "collective names an undeclared group"
                 :distributed-collective-group-reference {:collective id :group group}))
        (when-not abstract
          (fail! "collective names an undeclared AbstractValue"
                 :distributed-collective-value {:collective id :value value}))
        (when-not (= devices sharding-devices)
          (fail! "collective group and value sharding devices disagree"
                 :distributed-collective-sharding-group
                 {:collective id :group devices :sharding sharding-devices}))
        (if (contains? #{:all-reduce :all-gather :broadcast} kind)
          (when-not (= :replicated (:kind sharding))
            (fail! "collective output requires replicated sharding"
                   :distributed-collective-output-sharding
                   {:collective id :kind kind :sharding sharding}))

          (when-not (= :partitioned (:kind sharding))
            (fail! "reduce-scatter output requires partitioned sharding"
                   :distributed-collective-output-sharding
                   {:collective id :kind kind :sharding sharding})))
        (when (and reduction (not= (:dtype reduction) (:dtype abstract)))
          (fail! "collective reduction dtype differs from its AbstractValue"
                 :distributed-collective-dtype
                 {:collective id :reduction (:dtype reduction) :value (:dtype abstract)}))
        (when (and (= :broadcast kind) (not (contains? devices root)))
          (fail! "broadcast root must belong to its collective group"
                 :distributed-collective-root {:collective id :root root :devices devices}))
        (let [participants (set (mapcat (juxt :source :target)
                                        (mapcat identity (:rounds schedule))))]
          (when-not (= devices participants)
            (fail! "collective schedule does not involve every group member"
                   :distributed-collective-participation
                   {:collective id :expected devices :actual participants})))
        (doseq [leg (mapcat identity (:rounds schedule))]
          (when-not (and (contains? devices (:source leg))
                         (contains? devices (:target leg)))
            (fail! "collective communication leg leaves its group"
                   :distributed-collective-leg-group
                   {:collective id :leg leg :devices devices}))
          (transfer-duration-ns topology
                                (transfer-step {:id [:collective-validation id]
                                                :source (:source leg) :target (:target leg)
                                                :route (:route leg) :value value
                                                :bytes (:bytes leg)})))
        (when-not (= expected scheduled)
          (fail! "scheduled collective does not match its semantic operation and rounds"
                 :distributed-collective-lowering
                 {:collective id :expected expected :actual scheduled}))
        (doseq [step steps]
          (when-not (= step (get step-by-id (:id step)))
            (fail! "collective expansion step is absent or differs from the distributed DAG"
                   :distributed-collective-step
                   {:collective id :step (:id step)})))
        (when-not (= completions (:completions expected))
          (fail! "collective completions differ from its final communication round"
                 :distributed-collective-completions
                 {:collective id :completions completions})))))
  collectives)

(defn- validate-halos!
  [topology values shards halos steps]
  (when-not (and (vector? halos) (every? scheduled-halo? halos))
    (fail! "distributed halos must be an ordered vector of ScheduledHalo values"
           :distributed-halos {:halos halos}))
  (unique-by! "distributed halos" :distributed-halo-identities
              (comp :id :exchange) halos)
  (let [step-by-id (into {} (map (juxt :id identity)) steps)]
    (doseq [{:keys [exchange routes dependencies steps] :as scheduled} halos]
      (let [value-id (:value exchange)
            abstract (get values value-id)
            candidates (get shards value-id)
            expected (schedule-halo exchange abstract candidates routes dependencies)]
        (when-not (= expected scheduled)
          (fail! "scheduled halo does not match its value shards and routes"
                 :distributed-halo-lowering
                 {:halo (:id exchange) :expected expected :actual scheduled}))
        (doseq [step steps]
          (transfer-duration-ns topology step)
          (when-not (= step (get step-by-id (:id step)))
            (fail! "halo expansion step is absent or differs from the distributed DAG"
                   :distributed-halo-step
                   {:halo (:id exchange) :step (:id step)})))))
    halos))

(defn- validate-device-plans!
  [mesh device-plans caller-options]
  (when-not (map? device-plans)
    (fail! "distributed device plans must be a map keyed by device identity"
           :distributed-device-plans {:device-plans device-plans}))
  (when-not (set/subset? (set (keys device-plans)) (set (:devices mesh)))
    (fail! "a shard-local plan is assigned outside the device mesh"
           :distributed-device-plan-device
           {:devices (set (keys device-plans)) :mesh (set (:devices mesh))}))
  (doseq [[device-id {:keys [link-plan execution-plan] :as local}]
          device-plans]
    (when-not (map? local)
      (fail! "a shard-local plan must be a map"
             :distributed-device-plan {:device device-id :plan local}))
    (when link-plan
      (link-plan/validate! link-plan caller-options)
      (when-not (= (get local :target device-id) (:target link-plan))
        (fail! "shard-local LinkPlan target differs from its mesh device"
               :distributed-device-link-target
               {:device device-id :target (:target link-plan)})))
    (when execution-plan
      (execution-plan/validate! execution-plan))))

(defn- validate-steps!
  [mesh topology values steps outputs]
  (when-not (and (vector? steps) (every? distributed-step? steps))
    (fail! "distributed steps must be an ordered vector of DistributedStep values"
           :distributed-steps {:steps steps}))
  (unique-by! "distributed steps" :distributed-step-identities :id steps)
  (let [mesh-devices (set (:devices mesh))
        topology-devices (set (keys (:devices topology)))]
    (loop [remaining steps available #{}]
      (if-let [step (first remaining)]
        (do
          (when (or (nil? (:id step)) (not (contains? step-kinds (:kind step))))
            (fail! "distributed step requires an identity and supported kind"
                   :distributed-step-kind {:step step :allowed step-kinds}))
          (when-not (and (vector? (:dependencies step))
                         (= (count (:dependencies step))
                            (count (distinct (:dependencies step))))
                         (set/subset? (set (:dependencies step)) available))
            (fail! "distributed step dependencies must be unique earlier step identities"
                   :distributed-step-dependencies
                   {:step (:id step) :dependencies (:dependencies step)
                    :available available}))
          (when-not (map? (:attributes step))
            (fail! "distributed step attributes must be a map"
                   :distributed-step-attributes {:step (:id step)}))
          (case (:kind step)
            :compute
            (do
              (when-not (and (contains? mesh-devices (:device step))
                             (contains? topology-devices (:device step)))
                (fail! "compute step device must belong to the mesh and topology"
                       :distributed-compute-device
                       {:step (:id step) :device (:device step)}))
              (when-not (and (positive-number? (:duration-ns step))
                             (or (not (integer? (:duration-ns step)))
                                 (<= (:duration-ns step) Long/MAX_VALUE)))
                (fail! "compute step duration must be positive and finite, with integer nanoseconds representable as a long"
                       :distributed-compute-duration
                       {:step (:id step) :duration-ns (:duration-ns step)}))
              (when-not (and (integer? (:peak-memory-bytes step))
                             (not (neg? (:peak-memory-bytes step))))
                (fail! "compute step peak memory must be a non-negative integer"
                       :distributed-compute-memory
                       {:step (:id step) :peak-memory-bytes (:peak-memory-bytes step)}))
              (let [capacity (get-in topology [:devices (:device step) :memory-capacity-bytes])]
                (when (> (:peak-memory-bytes step) capacity)
                  (fail! "compute step exceeds device memory capacity"
                         :distributed-device-memory-capacity
                         {:step (:id step) :device (:device step)
                          :required (:peak-memory-bytes step) :capacity capacity}))))

            :transfer
            (do
              (when-not (and (contains? mesh-devices (:source step))
                             (contains? mesh-devices (:target step))
                             (not= (:source step) (:target step)))
                (fail! "transfer endpoints must be distinct devices in the mesh"
                       :distributed-transfer-endpoints
                       {:step (:id step) :source (:source step) :target (:target step)}))
              (when-not (contains? values (:value step))
                (fail! "transfer step names an undeclared AbstractValue"
                       :distributed-transfer-value
                       {:step (:id step) :value (:value step)}))
              (when-not (and (integer? (:bytes step)) (not (neg? (:bytes step))))
                (fail! "transfer byte count must be a non-negative integer"
                       :distributed-transfer-bytes
                       {:step (:id step) :bytes (:bytes step)}))
              (let [links (route-links! topology step)
                    serialized-on (get-in step [:attributes :serialized-on])
                    route-devices (conj (set (map :source links)) (:target step))]
                (when (and (contains? (:attributes step) :serialized-on)
                           (not (and (vector? serialized-on)
                                     (= (count serialized-on)
                                        (count (distinct serialized-on)))
                                     (set/subset? (set serialized-on) route-devices))))
                  (fail! "transfer compute serialization must name unique devices on its route"
                         :distributed-transfer-serialization
                         {:step (:id step) :serialized-on serialized-on
                          :route-devices route-devices})))))
          (recur (next remaining) (conj available (:id step))))
        (do
          (when-not (and (vector? outputs) (seq outputs)
                         (= (count outputs) (count (distinct outputs)))
                         (set/subset? (set outputs) available))
            (fail! "distributed outputs must be unique completed step identities"
                   :distributed-outputs {:outputs outputs :available available})))))))

(declare simulate)

(defn- validate-copy-bindings! [{:keys [copy-bindings steps collectives halos]}]
  (when-not (map? copy-bindings)
    (fail! "explicit copy bindings must be a map" :distributed-copy-bindings {}))
  (let [by-id (into {} (map (juxt :id identity)) steps)
        semantic-steps (into #{} (map :id) (mapcat :steps (concat collectives halos)))]
    (doseq [[id binding] copy-bindings]
      (let [transfer (get by-id id)]
        (when-not (and (= :transfer (:kind transfer))
                       (not (contains? semantic-steps id))
                       (map? binding) (= #{:source :target} (set (keys binding))))
          (fail! "explicit copies require an ordinary transfer, not a semantic collective or halo"
                 :distributed-copy-binding {:step id}))
        (doseq [side [:source :target]
                :let [{:keys [step local-value region] :as endpoint} (get binding side)
                      owner (get by-id step)]]
          (when-not (and (map? endpoint) (= #{:step :local-value :region} (set (keys endpoint)))
                         (some? local-value) (= :compute (:kind owner))
                         (= (:device owner) (get transfer side))
                         (map? region) (= #{:offsets :shape} (set (keys region)))
                         (vector? (:offsets region)) (vector? (:shape region))
                         (seq (:shape region)) (= (count (:offsets region)) (count (:shape region)))
                         (every? #(and (integer? %) (not (neg? %))) (:offsets region))
                         (every? pos-int? (:shape region)))
            (fail! "copy endpoint requires an exact local rectangle on its endpoint worker"
                   :distributed-copy-endpoint {:step id :side side :endpoint endpoint})))))))

(defn- validate-structure!
  "Validate and return a DistributedPlan without realizing any runtime resource."
  [plan caller-options]
  (when-not (distributed-plan? plan)
    (fail! "expected a DistributedPlan value"
           :distributed-plan-type {:actual (type plan)}))
  (let [{:keys [id mesh topology values shards collective-groups collectives halos
                device-plans steps outputs attributes]} plan]
    (when (nil? id)
      (fail! "distributed plan requires a stable identity" :distributed-plan-id {}))
    (when-not (device-mesh? mesh)
      (fail! "distributed plan requires a DeviceMesh"
             :distributed-plan-mesh {:mesh mesh}))
    ;; Reconstructing re-runs all constructor invariants even for a modified record.
    (raster.compiler.ir.distributed-plan/mesh (:axes mesh) (:devices mesh))
    (when-not (cluster-topology? topology)
      (fail! "distributed plan requires a ClusterTopology"
             :distributed-plan-topology {:topology topology}))
    (when-not (and (map? (:devices topology)) (map? (:links topology)))
      (fail! "cluster topology requires device and link identity maps"
             :distributed-topology-index
             {:devices-type (type (:devices topology)) :links-type (type (:links topology))}))
    (let [canonical (raster.compiler.ir.distributed-plan/topology
                     (vals (:devices topology)) (vals (:links topology)))]
      (when-not (= (select-keys canonical [:devices :links])
                   (select-keys topology [:devices :links]))
        (fail! "cluster topology indexes must match their contained record identities"
               :distributed-topology-index
               {:devices (keys (:devices topology)) :links (keys (:links topology))})))
    (when-not (set/subset? (set (:devices mesh)) (set (keys (:devices topology))))
      (fail! "device mesh is not contained in the cluster topology"
             :distributed-plan-mesh-topology
             {:mesh (set (:devices mesh)) :topology (set (keys (:devices topology)))}))
    (when-not (and (map? values) (every? abstract-value/abstract-value? (vals values)))
      (fail! "distributed values must map identities to AbstractValue records"
             :distributed-values {:values values}))
    (when-not (map? shards)
      (fail! "distributed shard mappings must be a map"
             :distributed-shards {:shards shards}))
    (validate-value-shards! mesh topology values shards)
    (validate-collectives! mesh topology values collective-groups collectives steps)
    (validate-halos! topology values shards halos steps)
    (validate-device-plans! mesh device-plans caller-options)
    (validate-steps! mesh topology values steps outputs)
    (validate-copy-bindings! plan)
    (when-not (map? attributes)
      (fail! "distributed plan attributes must be a map"
             :distributed-plan-attributes {:attributes attributes})))
  plan)

(defn- validate-refinements! [{:keys [refinements topology values shards steps copy-bindings
                                    mesh collective-groups collectives]
                             :as plan} bound caller-options]
  (when-not (map? refinements)
    (fail! "collective realizations must be an explicit map" :distributed-refinements {}))
  (let [step-by-id (into {} (map (juxt :id identity)) steps)
        claimed (volatile! #{})
        ;; Exact-call memoization, not a global cache or a source-content snapshot.
        actions (delay (:actions (readiness/check plan caller-options)))]
    (doseq [[id {:keys [refinement input-producers combine-costs storage combines] :as realization}]
            refinements]
      (when-not (and (map? realization)
                     (= #{:refinement :input-producers :combine-costs :storage :combines}
                        (set (keys realization)))
                     (= id (get-in refinement [:operation :id]))
                     (= (:group refinement) (get collective-groups (get-in refinement [:group :id])))
                     (set/subset? (set (get-in refinement [:group :devices])) (set (:devices mesh)))
                     (not (some #(= id (get-in % [:operation :id])) collectives)))
        (fail! "realization must retain its closed semantic projection request"
               :distributed-refinement-realization {:id id}))
      (let [projected (project-refinement refinement topology input-producers combine-costs)
            facts (refinement-facts refinement)
            combine-ids (into #{} (keep #(when (= :combine (:kind %)) (:id %))) (:nodes refinement))
            projected-steps (concat (vals input-producers) (:steps projected))
            node-ids (set (map :id (:steps projected)))]
        (when-not (= :nearest-even (get-in refinement [:numerical :rounding]))
          (fail! "generated collective arithmetic currently requires nearest-even rounding"
                 :distributed-refinement-numerical {:id id}))
        (when (seq (set/intersection @claimed node-ids))
          (fail! "distinct collective realizations cannot share projected steps"
                 :distributed-refinement-step-identities {:id id}))
        (vswap! claimed into node-ids)
        (when-not (and (every? #(= % (get step-by-id (:id %))) projected-steps)
                       (every? (fn [[value abstract]] (= abstract (get values value))) (:values projected))
                       (every? (fn [[value placements]] (= placements (get shards value))) (:shards projected)))
          (fail! "realization projection differs from the actual distributed DAG or SSA storage declarations"
                 :distributed-refinement-projection {:id id}))
        (when-not (and (map? storage) (= (set (keys (:values facts))) (set (keys storage)))
                       (= (count storage) (count (distinct (vals storage))))
                       (map? combines) (= combine-ids (set (keys combines))))
          (fail! "realization needs complete SSA storage and generated combine evidence"
                 :distributed-refinement-storage {:id id}))
        (let [nodes
              (into {}
                    (map (fn [[ssa {:keys [step local-value] :as endpoint}]]
                           (let [entry (get bound step)
                                 local (:link-plan entry)
                                 value (get-in local [:values local-value])
                                 leaves (:leaves value)
                                 node (when (= 1 (count leaves))
                                        (get-in local [:nodes (:node (first leaves))]))
                                 binding (get-in entry [:values local-value])]
                             (when-not (and (map? endpoint) (= #{:step :local-value} (set (keys endpoint)))
                                            node (= ssa (:value binding)) (= ssa (:shard binding))
                                            (= (get-in facts [:values ssa :device]) (:device (get step-by-id step)))
                                            (= (get-in refinement [:value :shape]) (get-in node [:view :shape]))
                                            (= (get-in refinement [:value :dtype]) (get-in node [:view :dtype]))
                                            (buffer-view/contiguous? (:view node)))
                               (fail! "SSA storage must name its exact dense bound local value on its worker"
                                      :distributed-refinement-storage {:id id :ssa ssa :endpoint endpoint}))
                             [ssa node]))) storage)
              region {:offsets (vec (repeat (count (get-in refinement [:value :shape])) 0))
                      :shape (get-in refinement [:value :shape])}
              elements (reduce *' 1 (:shape region))]
          (doseq [[ssa producer] input-producers]
            (let [{:keys [step local-value]} (get storage ssa)]
              (when-not (and (= step (:id producer))
                             (contains? (set (link-plan/output-value-ids (get-in bound [step :link-plan]))) local-value))
                (fail! "collective input must be a public value of its retained producer"
                       :distributed-refinement-input-producers {:id id :ssa ssa}))))
          (doseq [{:keys [id kind input left right] :as node} (:nodes refinement)]
            (case kind
              :copy
              (when-not (= {:source (assoc (get storage input) :region region)
                            :target (assoc (get storage id) :region region)} (get copy-bindings id))
                (fail! "copy binding must realize the source and destination contribution SSA identities"
                       :distributed-refinement-copy-binding {:node node}))
              :combine
              (let [local (get-in bound [id :link-plan])
                    result-storage (get storage id)
                    request {:id (:id local) :nodes {:left (get nodes left) :right (get nodes right)
                                                     :result (get nodes id)}}]
                (when-not (and (= id (:step result-storage))
                               (contains? (set (link-plan/output-value-ids local)) (:local-value result-storage)))
                  (fail! "combine result must be its actual compute step's public output"
                         :distributed-refinement-combine-binding {:node node}))
                (collective-arithmetic/validate-local!
                 (get-in refinement [:operation :reduction]) elements request
                 {:emitted (get combines id) :link-plan local}))))
          ;; SSA ancestry is only a numerical proof if another entry cannot mutate its storage.
          ;; The shared readiness authority supplies complete physical write scopes for all calls
          ;; and transfers, as well as conditional initialization and actual DAG race checks.
          (let [actions @actions]
            (doseq [[ssa node] nodes
                    :let [producer (or (get-in facts [:values ssa :producer])
                                       (:id (get input-producers ssa)))]
                    action actions
                    write (:writes action)
                    :when (and (not= producer (:id action))
                               (buffer-view/overlaps? (:view node) write))]
              (fail! "contribution SSA storage cannot be written outside its declared producer"
                     :distributed-refinement-immutable
                     {:id id :ssa ssa :producer producer :writer (:id action)}))))))))

(defn- validated-compute-facts [plan options]
  (request/within
   #(let [caller-options (caller-math-options options)
          facts (compute/bindings (validate-structure! plan caller-options) caller-options)]
      (validate-refinements! plan (:bindings facts) caller-options)
      facts)))

(defn validate!
  "Validate distributed structure and local compute bindings without realizing resources."
  ([plan] (validate! plan nil))
  ([plan options]
   (validated-compute-facts plan options)
   plan))

(defn compute-bindings
  "Validate and resolve named local compute entries and qualified shard bindings.
   Returns `{:bindings {step-id ...} :unbound [compute-step-id ...]}`. This is a
   structural compiler contract, not a runtime executor or allocation/transfer proof.
   A binding is either `{:value id :shard id}` or an explicit `{:local-shape [...]
   :placements [{:kind :owned :value id :shard id :local-offsets [...]}]}`. The latter
   proves a dense equal-volume local coordinate domain and reports it under `:domain`.
   Copy-halo replicas may complete the domain with `{:kind :replica :transfer step-id}`;
   their geometry is derived from ScheduledHalo and their steps must precede the consumer.
   Exact disjoint coverage is checked. This is not freshness/initialization or execution proof;
   boundaries name an exact ABI-written local value of a preceding same-device compute step
   via `{:kind :boundary :region {...} :provider {:step id :local-value id}}`. Such private
   outputs are retained under the producer entry's `:boundary-outputs`, without a synthetic
   global shard. Combining transfers are not admitted as copy-replica placements."
  ([plan] (compute-bindings plan nil))
  ([plan options] (validated-compute-facts plan options)))

(defn resident-storage-plan
  "Independently validate and project the current finite runtime's owned LinkPlan root pool.
   Every compute step must be bound. Identical physical root contracts count once; all roots
   remain allocated until owner close. Remapped targets need explicit aggregate capacities.
   Returns validated bindings, root specs and declared allocation budgets, potentially retaining
   source objects. This is not a compact portable report, readiness/initialization admission,
   measured available VRAM, live-range recycling, or permission to allocate resources.
   Optional :include-graph-temporaries? adds conservative local prepared graph scratch bounds:
   variants coexist within one action, while synchronous actions release before the next action.
   Backend temporaries, host staging, alignment/driver overhead and available VRAM are excluded."
  ([plan] (resident-storage-plan plan {}))
  ([plan {:keys [device-capacities include-graph-temporaries?]
          :or {device-capacities {} include-graph-temporaries? false} :as options}]
   (when-not (and (map? options)
                  (set/subset? (set (keys options)) #{:device-capacities :include-graph-temporaries? :scalar-math})
                  (map? device-capacities) (boolean? include-graph-temporaries?))
     (fail! "physical device capacities must be a map"
            :distributed-runtime-physical-budget {:options options}))
   (let [caller-options (caller-math-options (select-keys options [:scalar-math]))
         {:keys [bindings unbound]} (compute-bindings plan caller-options)
         _ (when (seq unbound)
             (fail! "resident storage projection requires all compute steps to be bound"
                    :distributed-resident-unbound {:steps unbound}))
         remapped-targets (into #{} (keep (fn [[worker local]]
                                          (let [target (get local :target worker)]
                                            (when (not= worker target) target)))) (:device-plans plan))
         specs (reduce
                (fn [specs [_ {:keys [link-plan]}]]
                  (reduce
                   (fn [specs [_ {:keys [view]}]]
                     (let [a (:allocation view) device (:device a) id (:id a)
                           dt (dtype/canon (:dtype view)) bytes (dtype/bytes-of dt) key [device id]
                           spec {:allocation a :dtype dt}]
                       (when-not (and (= :owned (:ownership a)) (= device (:target link-plan))
                                      (zero? (mod (:byte-size a) bytes)))
                         (fail! "distributed owner needs explicit owned device storage"
                                :distributed-runtime-allocation {:allocation a}))
                       (when-let [previous (get specs key)]
                         (when-not (= previous spec)
                           (fail! "one resident allocation needs one exact storage contract"
                                  :distributed-runtime-storage-contract
                                  {:allocation key :previous previous :actual spec})))
                       (assoc specs key spec))) specs (:nodes link-plan))) {} bindings)
         temporary-plans (when include-graph-temporaries?
                           (update-vals bindings #(link-plan/temporary-storage-plan (:link-plan %) caller-options)))
         temporary-peaks (reduce (fn [peaks {:keys [target resident-bytes]}]
                                   (update peaks target (fnil max 0) resident-bytes))
                                 {} (vals temporary-plans))
         budgets
         (into {} (for [[device entries] (group-by (comp first key) specs)]
                    (let [bytes (reduce +' 0 (map (comp :byte-size :allocation val) entries))
                          scratch (get temporary-peaks device 0)
                          peak (+' bytes scratch)
                          capacity (get device-capacities device
                                        (when-not (contains? remapped-targets device)
                                          (get-in plan [:topology :devices device :memory-capacity-bytes])))]
                      (when-not (and (integer? capacity) (<= 0 capacity Long/MAX_VALUE))
                        (fail! "remapped devices require an explicit aggregate physical budget"
                               :distributed-runtime-physical-budget {:device device :capacity capacity}))
                      (when (> peak capacity)
                        (fail! "resident allocation pool exceeds the declared device budget"
                               :distributed-runtime-memory {:device device :bytes peak :capacity capacity}))
                      [device (cond-> {:capacity-bytes capacity :resident-bytes bytes}
                                include-graph-temporaries?
                                (assoc :graph-temporary-bytes scratch :planned-peak-bytes peak))])))]
     (cond-> {:bindings bindings :specs specs :allocation-budgets budgets}
       include-graph-temporaries? (assoc :graph-temporary-plans temporary-plans)))))

(defn transfer-bindings
  "Validate and project every transfer to exact physical source/target BufferViews.
   Supports contiguous plain ScheduledHalo copies and explicitly bound local graph regions.
   Unsupported or absent endpoints fail rather than acquiring guessed
   storage. Returns a map keyed by transfer step ID. This does not authorize execution:
   initialization/freshness, shared allocation and transport capabilities remain obligations."
  ([plan] (transfer-bindings plan nil))
  ([plan options]
   (let [caller-options (caller-math-options options)]
     (compute/transfer-bindings (validate! plan caller-options) caller-options))))

(defn check-readiness
  "Check conditional physical initialization, DAG effect ordering and replica/boundary freshness.
   Returns startup initializer obligations, action scopes and final initialized regions. Requires
   bound compute and strict copy endpoints; no allocation or execution occurs. Source snapshots,
   resource ownership, runtime input gates and event completion remain runtime obligations."
  ([plan] (check-readiness plan nil))
  ([plan options]
   (let [caller-options (caller-math-options options)]
     (readiness/check (validate! plan caller-options) caller-options))))

(defn check-retained-output-readiness
  "Check startup readiness and preserve every retained output through the complete schedule.
   A retained compute output may pass through initialized bytes, but no later compute or transfer
   may write an overlapping physical range. This is a pure conservative final-frontier check,
   not evidence of actual execution, authentication or temporal/communication lineage."
  ([plan] (check-retained-output-readiness plan nil))
  ([plan options]
  (let [ready (check-readiness plan options)
        bindings (:bindings (compute-bindings plan options))]
    (doseq [[index action] (map-indexed vector (:actions ready))
            :when (contains? (set (:outputs plan)) (:id action))
            :let [local (get-in bindings [(:id action) :link-plan])]
            node-id (:outputs local)
            later (drop (inc index) (:actions ready))
            write (:writes later)]
      (when (buffer-view/overlaps? (get-in local [:nodes node-id :view]) write)
        (fail! "a retained distributed output is overwritten before completion"
               :distributed-runtime-output-overwritten
               {:step (:id action) :node node-id :writer (:id later)})))
    ready)))

(defn plan
  ([request] (plan request nil))
  ([{:keys [id mesh topology values shards collective-groups collectives
           halos device-plans copy-bindings refinements steps outputs attributes]
    :or {values {} shards {} collective-groups {} collectives []
         halos [] device-plans {} copy-bindings {} refinements {} steps [] outputs [] attributes {}}} options]
  (validate!
   (->DistributedPlan id mesh topology values shards collective-groups collectives (vec halos)
                      device-plans copy-bindings refinements (vec steps) (vec outputs) attributes)
   options)))

(defn refinement-plan-fields
  "Construct ordinary DistributedPlan fields for one collective refinement.

   `device-plans`, `storage` and `combines` retain the actual local bindings and emitted
   arithmetic evidence. No input/export kernels, buffers or runtime resources are invented.
   `steps` contains only additional consumer compute steps; producers and collective steps are derived
   from the retained projection request. `values`/`shards` declare additional local boundaries.
   Conflicting declarations are rejected rather than overwritten. The ordinary plan validator
   independently checks projection, public producer outputs, arithmetic and immutable SSA.

   Returned fields are NOT a validated plan or certificate. Producers may depend on steps
   supplied by a containing DAG. Combine fields with explicitly coordinated identities and
   storage, then call `plan`/`certify` on the complete DAG; never execute fragments separately.

   This is assembly convenience, not a new IR or a training-specific scheduling policy."
  [{:keys [id mesh topology refinement input-producers combine-costs
           values shards device-plans storage combines steps outputs attributes]
    :or {values {} shards {} steps [] attributes {}} :as request}]
  (let [allowed #{:id :mesh :topology :refinement :input-producers :combine-costs
                  :values :shards :device-plans :storage :combines :steps :outputs :attributes}
        required #{:id :mesh :topology :refinement :input-producers :combine-costs
                   :device-plans :storage :combines :outputs}]
    (when-not (and (map? request) (set/subset? (set (keys request)) allowed)
                   (set/subset? required (set (keys request))))
      (fail! "collective assembly requires a closed projection/binding request"
             :distributed-refinement-assembly
             {:unexpected (set/difference (set (keys request)) allowed)
              :missing (set/difference required (set (keys request)))})))
  (let [projected (project-refinement refinement topology input-producers combine-costs)
        input-by-worker (set/map-invert (:inputs refinement))
        merge-declarations
        (fn [field declared retained]
          (when-not (map? declared)
            (fail! "collective assembly declarations must be maps"
                   :distributed-refinement-assembly {:field field}))
          (doseq [value (set/intersection (set (keys declared)) (set (keys retained)))]
            (when-not (= (get declared value) (get retained value))
              (fail! "collective assembly cannot replace projected SSA declarations"
                     :distributed-refinement-projection {:field field :value value})))
          (merge declared retained))
        region {:offsets (vec (repeat (count (get-in refinement [:value :shape])) 0))
                :shape (get-in refinement [:value :shape])}
        operation-id (get-in refinement [:operation :id])]
    {:id id :mesh mesh :topology topology
      :values (merge-declarations :values values (:values projected))
      :shards (merge-declarations :shards shards (:shards projected))
      :collective-groups {(get-in refinement [:group :id]) (:group refinement)}
      :device-plans device-plans
      :copy-bindings
      (into {} (for [{:keys [id kind input]} (:nodes refinement) :when (= :copy kind)]
                 [id {:source (assoc (get storage input) :region region)
                      :target (assoc (get storage id) :region region)}]))
      :refinements {operation-id {:refinement refinement :input-producers input-producers
                                 :combine-costs combine-costs :storage storage :combines combines}}
      :steps (into (into (mapv (fn [worker] (get input-producers (get input-by-worker worker)))
                              (get-in refinement [:group :devices]))
                         (:steps projected)) steps)
      :outputs outputs :attributes attributes}))

(defn refinement-plan
  "Assemble and validate one complete collective refinement through the ordinary plan authority.
   For compositional construction, `refinement-plan-fields` returns unvalidated fields; only
   the complete containing DAG can establish dependency, initialization and ownership proofs."
  ([request] (refinement-plan request nil))
  ([request options] (plan (refinement-plan-fields request) options)))

(defn compose-refinement-plans
  "Assemble multiple explicitly scoped collective requests into one validated ordinary DAG.
   The context owns id, mesh, topology, outputs and optional attributes. Request outputs
   are local construction choices, not public exports of the containing execution.
   Nonempty request attributes are rejected; containing metadata must be retained explicitly
   on the context rather than silently dropped or reconciled.
   Equal value/shard/group declarations may be shared; calls, copies and refinement identities
   must be distinct. Device entries may be shared only when exactly equal, under one target.
   No identities, aliases, parameter transitions or dependencies are inferred. Final `plan`
   validation checks the complete structure, bindings and retained immutable contributions.
   The ordinary readiness/certification/runtime boundaries retain their separate obligations;
   returning a plan is not proof that its caller-owned startup sources have been realized.
   This creates no execution owner and does not permit replay of a completed one-shot owner."
  ([context requests] (compose-refinement-plans context requests nil))
  ([context requests options]
  (let [allowed #{:id :mesh :topology :outputs :attributes}
        required #{:id :mesh :topology :outputs}
        _ (when-not (and (map? context) (set/subset? (set (keys context)) allowed)
                         (set/subset? required (set (keys context)))
                         (vector? requests) (seq requests))
            (fail! "refinement composition needs a closed context and nonempty request vector"
                   :distributed-refinement-composition {}))
        merge-map
        (fn [path left right equal-sharing?]
          (when-not (and (map? left) (map? right))
            (fail! "refinement field contributions must be maps"
                   :distributed-refinement-composition {:path path}))
          (doseq [id (set/intersection (set (keys left)) (set (keys right)))]
            (when-not (and equal-sharing? (= (get left id) (get right id)))
              (fail! "refinement composition cannot shadow a retained declaration or invocation"
                     :distributed-refinement-composition {:path path :id id})))
          (merge left right))
        merge-worker
        (fn [worker left right]
          (let [allowed #{:target :entries :steps :attributes}
                contributions (remove nil? [left right])
                _ (when-not (and (seq contributions)
                                 (every? #(and (map? %)
                                               (set/subset? (set (keys %)) allowed))
                                         contributions)
                                 (apply = (map #(get % :target worker) contributions))
                                 (apply = (map #(get % :attributes {}) contributions)))
                    (fail! "composed workers require one target and named compute entries"
                           :distributed-refinement-composition {:worker worker}))
                retained (first contributions)]
            {:target (get retained :target worker)
             :attributes (get retained :attributes {})
             :entries (merge-map [:device-plans worker :entries]
                                 (get left :entries {}) (get right :entries {}) true)
             :steps (merge-map [:device-plans worker :steps]
                               (get left :steps {}) (get right :steps {}) false)}))
        fields
        (reduce
         (fn [result request]
           (do
             (when-not (and (= (:mesh context) (:mesh request))
                            (= (:topology context) (:topology request)))
               (fail! "every refinement must retain the containing mesh and topology"
                      :distributed-refinement-composition {:request (:id request)}))
             (let [fields (refinement-plan-fields request)
                   _ (when-not (and (map? (:attributes fields)) (empty? (:attributes fields)))
                       (fail! "refinement metadata must be retained explicitly on the context"
                              :distributed-refinement-composition {:request (:id request)}))
                   _ (when-not (and (map? (:device-plans fields))
                                    (every? map? (vals (:device-plans fields))))
                       (fail! "refinement composition requires named worker plan maps"
                              :distributed-refinement-composition {:request (:id request)}))
                   workers (set/union (set (keys (:device-plans result)))
                                      (set (keys (:device-plans fields))))]
               (-> (reduce (fn [result field]
                             (assoc result field
                                    (merge-map [field] (get result field {}) (get fields field {})
                                               (contains? #{:values :shards :collective-groups} field))))
                           result [:values :shards :collective-groups :copy-bindings :refinements])
                   (assoc :device-plans
                          (into {} (map (fn [worker]
                                          [worker (merge-worker worker
                                                                 (get-in result [:device-plans worker])
                                                                 (get-in fields [:device-plans worker]))])) workers))
                   (update :steps into (:steps fields))))))
         {:values {} :shards {} :collective-groups {} :copy-bindings {} :refinements {}
          :device-plans {} :steps []} requests)]
    (plan (merge fields context) options))))

(defn- physical-target [plan worker]
  ;; One explicit placement projection, not recursive rewriting of target identities.
  (get-in plan [:device-plans worker :target] worker))

(defn- transfer-resources
  [plan step]
  (let [topology (:topology plan)]
  (vec (distinct
        (concat (map (fn [link-id] [:link link-id]) (:route step))
                (mapcat (fn [link-id]
                          (map (fn [domain] [:serialization-domain domain])
                               (get-in topology [:links link-id :attributes :serialization-domains])))
                        (:route step))
                (map (fn [device] [:compute (physical-target plan device)])
                     (get-in step [:attributes :serialized-on])))))))

(defn route-layout-description
  "Project physical view layout for empirical cost matching, excluding allocation identity.
   This metadata projection neither validates a view nor proves ownership or byte contents."
  [v]
  (assoc (select-keys v [:byte-offset :byte-length :dtype :shape :strides])
         :allocation (select-keys (:allocation v)
                                  [:device :byte-size :memory-space :alignment :coherence])))

(defn- valid-route-layout? [description bytes]
  (try
    (and (map? description)
         (= #{:byte-offset :byte-length :dtype :shape :strides :allocation} (set (keys description)))
         (map? (:allocation description))
         (= #{:device :byte-size :memory-space :alignment :coherence}
            (set (keys (:allocation description))))
         (every? #(and (integer? %) (<= 0 % Long/MAX_VALUE))
                 [(:byte-offset description) (:byte-length description)
                  (get-in description [:allocation :byte-size])])
         (= bytes (:byte-length description))
         (let [allocation (buffer-view/map->BufferAllocation
                           (assoc (:allocation description) :id ::cost-layout :ownership :borrowed))
               v (buffer-view/map->BufferView
                  (assoc description :id ::cost-layout :allocation allocation))]
           ;; Shared BufferView validation checks span, bounds, dtype and alignment. These
           ;; placeholder identities describe layout only; they grant no storage ownership.
           (buffer-view/contiguous? (buffer-view/validate-view! v))))
    (catch RuntimeException _ false)))

(defn- empirical-route-cost
  [plan step context profiles {:keys [now-ms max-age-ms min-samples cv-threshold cold-warm]}]
  (let [fallback (fn [reason] {:source :analytical :reason reason
                              :duration-ns (transfer-duration-ns (:topology plan) step)})
        id (:id step)
        layout (get-in context [:transfer-layouts id])
        endpoints (mapv #(get-in layout [% :allocation :device]) [:source :target])
        devices (select-keys (:devices context) endpoints)
        matching? (fn [report]
                    (let [observed (get-in report [:route-cost-context])
                          samples (when (sequential? (:steps report))
                                    (filter #(= id (:step %)) (:steps report)))
                          sample (first samples)]
                      (and (map? observed) (map? (:devices observed))
                           (map? (:devices-before report)) (map? (:devices-after report))
                           (every? map? (vals (select-keys (:devices-before report) endpoints)))
                           (sequential? (:steps report))
                           (= :synchronous-serialized (:execution-model report))
                           (= (:devices-before report) (:devices-after report))
                           (= (select-keys (:devices observed) endpoints)
                              (update-vals (select-keys (:devices-before report) endpoints)
                                           #(dissoc % :session-id)))
                           (= devices (select-keys (:devices observed) endpoints))
                           (= (:transport context) (:transport observed) (:transport sample))
                           (= (:transport context) (:transport report))
                           (= (:max-staging-bytes context) (:max-staging-bytes observed))
                           (= (:max-staging-bytes context) (:max-staging-bytes report))
                           (= layout (get-in observed [:transfer-layouts id]))
                           (map? (:source-view sample)) (map? (:target-view sample))
                           (map? (get-in sample [:source-view :allocation]))
                           (map? (get-in sample [:target-view :allocation]))
                           (= layout {:source (route-layout-description (:source-view sample))
                                      :target (route-layout-description (:target-view sample))})
                           (= 1 (count samples)) (= :transfer (:kind sample))
                           (= :host-monotonic (:route-timing-source sample))
                           (= :binding-execution-and-release (:host-timing-scope sample))
                           (= (:route step) (:route sample)) (= (:bytes step) (:bytes sample))
                           (= (mapv #(get-in plan [:topology :links %]) (:route step))
                              (mapv #(get-in report [:plan :topology :links %]) (:route step))))))
        stamps (map :observed-at profiles)
        sample-owners (map #(when (map? (:devices-before %))
                             (into {} (map (fn [[target info]] [target (:session-id info)]))
                                   (select-keys (:devices-before %) endpoints))) profiles)]
    (cond
      (or (nil? layout) (some nil? endpoints)
          (not (contains? #{:host-staged :resident-copy} (:transport context)))
          (and (= :resident-copy (:transport context)) (not (apply = endpoints)))
          (not (and (integer? (:max-staging-bytes context))
                    (<= 16 (:max-staging-bytes context) Long/MAX_VALUE)))
          (not (every? #(valid-route-layout? (get layout %) (:bytes step)) [:source :target]))
          (not= (get-in layout [:source :dtype]) (get-in layout [:target :dtype]))
          (not= endpoints (mapv #(physical-target plan %) [(:source step) (:target step)]))
          (not= (set endpoints) (set (keys devices)))
          (some (fn [[endpoint info]]
                  (not (and (map? (:device info)) (seq (:device info))
                            (map? (:hardware-evidence info))
                            (= endpoint (get-in info [:hardware-evidence :device-id])))))
                devices)) (fallback :missing-context)
      (< (count profiles) min-samples) (fallback :insufficient-samples)
      (not (every? matching? profiles)) (fallback :context-mismatch)
      (not (every? #(and (= :unix-epoch-ms (:clock %)) (integer? (:value %))
                        (<= 0 (:value %) Long/MAX_VALUE)
                        (<= 0 (- now-ms (:value %)) max-age-ms)) stamps)) (fallback :stale-or-clock-mismatch)
      (or (some #(or (empty? %) (some nil? (vals %))) sample-owners)
          (some (fn [endpoint]
                  (not= (count profiles) (count (distinct (map #(get % endpoint) sample-owners)))))
                endpoints)) (fallback :repeated-owner)
      :else
      (let [durations (mapv (fn [report]
                             (:host-wall-ns (first (filter #(= id (:step %)) (:steps report))))) profiles)]
        (if-not (every? #(and (positive-number? %) (< (double %) (double Long/MAX_VALUE))) durations)
          (fallback :invalid-duration)
          (let [summary (measurement/summarize durations :timing-source :host-monotonic
                                               :cv-threshold cv-threshold :cold-warm cold-warm)]
            (if-not (:stationary? summary)
              (assoc (fallback :noisy-samples) :measurement summary)
              {:source :empirical-host-step :duration-ns (long (Math/ceil (:median-ns summary)))
               :measurement summary :observed-at (vec stamps)
               :sample-owner-sessions (vec sample-owners)
               :timing-scope :binding-execution-and-release})))))))

(defn- simulate-validated
  "Derive simulation facts after this call's public boundary validated the plan.
   Never an externally supplied proof or a cache of runtime binding authority."
  [plan options]
  (let [policy (merge {:max-age-ms 60000 :min-samples 3 :cv-threshold 0.05} (:route-policy options))
        route-options (select-keys options [:route-context :profiles :route-policy])
        _ (when (seq route-options)
            (when-not (and (= #{:route-context :profiles :route-policy} (set (keys route-options)))
                           (map? (:route-context options))
                           (map? (get-in options [:route-context :devices] {}))
                           (map? (get-in options [:route-context :transfer-layouts] {}))
                           (vector? (:profiles options))
                           (every? map? (:profiles options)) (map? (:route-policy options))
                           (set/subset? (set (keys policy))
                                        #{:now-ms :max-age-ms :min-samples :cv-threshold :cold-warm})
                           (integer? (:now-ms policy)) (<= 0 (:now-ms policy) Long/MAX_VALUE)
                           (integer? (:max-age-ms policy)) (<= 0 (:max-age-ms policy) Long/MAX_VALUE)
                           (integer? (:min-samples policy)) (<= 3 (:min-samples policy) Long/MAX_VALUE)
                           (non-negative-number? (:cv-threshold policy))
                           (contains? #{:cold :warm} (:cold-warm policy)))
              (fail! "empirical simulation requires an explicit context, profiles and valid policy"
                     :distributed-cost-options {:options options})))
        pool (when (some #(contains? options %) [:device-capacities :include-graph-temporaries?])
               (resident-storage-plan plan (select-keys options [:device-capacities :include-graph-temporaries? :scalar-math])))
        costs (when (seq route-options)
                (into {} (for [step (:steps plan) :when (= :transfer (:kind step))]
                           [(:id step) (empirical-route-cost plan step (:route-context options)
                                                            (:profiles options) policy)])))
        topology (:topology plan)
        initial {:finish-by-step {}
                 :resource-free {}
                 :timeline {}
                 :device-compute-ns {}
                 :physical-compute-ns {}
                 :link-transfer-bytes {}
                 :link-busy-ns {}
                 :peak-memory-by-device {}}
        state
        (reduce
         (fn [state step]
           (let [dependency-ready (reduce max 0 (map #(get-in state [:finish-by-step %])
                                                     (:dependencies step)))
                 ;; a transfer an endpoint physically serializes with compute (a stated
                 ;; capability, carried as `:serialized-on`) occupies that compute lane too
                 resources (case (:kind step)
                             :compute [[:compute (physical-target plan (:device step))]]
                             :transfer (transfer-resources plan step))
                 resource-ready (reduce max 0 (map #(get-in state [:resource-free %] 0)
                                                   resources))
                 start (max dependency-ready resource-ready)
                 duration (case (:kind step)
                            :compute (let [duration (:duration-ns step)]
                                       ;; An explicit integer nanosecond estimate
                                       ;; is already rounded. Routing it through
                                       ;; double loses ticks above 2^53.
                                       (if (integer? duration) (long duration)
                                           (long (Math/ceil (double duration)))))
                            :transfer (if costs (get-in costs [(:id step) :duration-ns])
                                          (transfer-duration-ns topology step)))
                 finish (+ start duration)
                 state (reduce (fn [state resource]
                                 (assoc-in state [:resource-free resource] finish))
                               state resources)
                 state (-> state
                           (assoc-in [:finish-by-step (:id step)] finish)
                           (assoc-in [:timeline (:id step)]
                                     {:kind (:kind step) :start-ns start
                                      :duration-ns duration :finish-ns finish
                                      :resources resources}))]
             (case (:kind step)
               :compute
               (-> state
                   (update-in [:device-compute-ns (:device step)] (fnil + 0) duration)
                   (update-in [:physical-compute-ns (physical-target plan (:device step))]
                              (fnil + 0) duration)
                   (update-in [:peak-memory-by-device (:device step)]
                              (fnil max 0) (:peak-memory-bytes step)))

               :transfer
               (reduce (fn [state link-id]
                         (-> state
                             (update-in [:link-transfer-bytes link-id]
                                        (fnil + 0) (:bytes step))
                             (update-in [:link-busy-ns link-id] (fnil + 0) duration)))
                       state (:route step)))))
         initial (:steps plan))
        makespan (reduce max 0 (vals (:finish-by-step state)))
        transferred-bytes (reduce + 0 (map :bytes (filter #(= :transfer (:kind %))
                                                          (:steps plan))))
        capacities (into {} (map (fn [[id resource]] [id (:memory-capacity-bytes resource)]))
                         (get-in plan [:topology :devices]))
        peak-memory (:peak-memory-by-device state)]
    (cond-> {:plan-id (:id plan)
     :makespan-ns makespan
     :timeline (:timeline state)
     :device-compute-ns (:device-compute-ns state)
     :physical-compute-ns (:physical-compute-ns state)
     :link-transfer-bytes (:link-transfer-bytes state)
     :link-busy-ns (:link-busy-ns state)
     :peak-memory-by-device peak-memory
     :memory-headroom-by-device
     (into {} (map (fn [[device-id capacity]]
                     [device-id (- capacity (get peak-memory device-id 0))])) capacities)
     :transferred-bytes transferred-bytes
     :cost-vector {:latency-ns makespan
                   :peak-memory-bytes (reduce + 0 (vals peak-memory))
                   :peak-memory-by-device peak-memory
                   :transferred-bytes transferred-bytes}}
      costs (assoc :route-cost-evidence costs :route-context (:route-context options)
                   :route-policy policy :empirical-costs-certified? false)
      pool (assoc :resident-storage {:model (if (:include-graph-temporaries? options)
                                             :owned-roots-plus-serial-graph-temporaries
                                             :owned-link-plan-roots-until-close)
                                    :allocation-count (count (:specs pool))
                                    :allocation-budgets (:allocation-budgets pool)}))))

(defn simulate
  "Simulate an explicit DistributedPlan schedule.

   Compute steps serialize on their physical target compute lane, using the existing explicit
   worker placement (otherwise worker identity). Transfers serialize on every directed
   link in their route and on explicitly shared serialization domains. Absent endpoint claims,
   communication and compute resource classes are independent, so communication and compute
   overlap whenever dependencies permit. The result is deterministic and suitable as an analytic
   seed/pruner; measured costs should replace durations before production selection.
   Logical per-worker compute and peak-memory accounting is retained; physical-compute-ns
   additionally aggregates compute service time by placed target. This does not aggregate
   physical memory capacities or infer sharing between logical topology links.
   Optional :device-capacities invokes the shared resident-storage-plan projection for fully
   bound compute, exposing declared physical root budgets without changing logical peak estimates.
   Optional :include-graph-temporaries? includes the current serial runtime's conservative prepared
   graph scratch peak. This is not the memory model for a future prebound asynchronous runner.

   Optional {:route-context live-context :profiles [...] :route-policy {...}} admits explicit
   empirical whole-step costs for exact matching routes/layouts/transport/bytes. Policy requires
   :now-ms and :cold-warm; defaults are max-age-ms 60000, min-samples 3, cv-threshold 0.05.
   :cold-warm is caller-declared summary metadata, not independently observed sample warmness.
   Reports are supplied evidence, not authenticated measurements. Results retain per-route
   admission/fallback reasons. Synchronous samples do not prove overlap or calibrate contention;
   this diagnostic projection does not alter the plan or its analytical certificate."
  ([plan] (simulate plan {}))
  ([plan options]
   (when-not (and (map? options)
                  (set/subset? (set (keys options)) #{:route-context :profiles :route-policy :device-capacities
                                                    :include-graph-temporaries? :scalar-math}))
     (fail! "unsupported distributed simulation options" :distributed-cost-options {:options options}))
   (when (and (some #(contains? options %) [:route-context :profiles :route-policy])
              (not (map? (:route-policy options))))
     (fail! "empirical route policy must be a map" :distributed-cost-options {:options options}))
   (let [caller-options (caller-math-options (select-keys options [:scalar-math]))]
     (simulate-validated (validate! plan caller-options) options))))

(defn- shard-coverage
  [plan]
  (into {}
        (map (fn [[value-id candidates]]
               [value-id
                (mapv #(select-keys % [:id :device :offsets :shape :ownership]) candidates)]))
        (:shards plan)))

(defn- route-costs
  [plan]
  (into {}
        (keep (fn [step]
                (when (= :transfer (:kind step))
                  [(:id step) {:route (:route step) :bytes (:bytes step)
                               :resources (transfer-resources plan step)
                               :duration-ns (transfer-duration-ns (:topology plan) step)}])))
        (:steps plan)))

(defn- derive-certificate
  [plan caller-options]
  (let [simulation (simulate-validated plan {})]
    (cond-> (->DistributedPlanCertificate
     (:id plan)
     (mapv (juxt :name :size) (get-in plan [:mesh :axes]))
     (shard-coverage plan)
     (mapv (fn [{:keys [operation schedule steps completions]}]
             {:id (:id operation) :kind (:kind operation) :group (:group operation)
              :value (:value operation) :algorithm (:algorithm schedule)
              :reduction (:reduction operation) :root (:root operation)
              :numerical-mode (:numerical-mode schedule)
              :steps (mapv :id steps) :completions completions})
           (:collectives plan))
     (mapv (fn [{:keys [exchange steps completions]}]
             {:id (:id exchange) :value (:value exchange) :axis (:axis exchange)
              :width (:width exchange) :boundary (:boundary exchange)
              :combine (:combine exchange)
              :rounds (inc (reduce max 0 (map #(get-in % [:attributes :round]) steps)))
              :steps (mapv :id steps) :completions completions
              :bytes (reduce + 0 (map :bytes steps))})
           (:halos plan))
     (route-costs plan)
     (:cost-vector simulation)
     ;; A name and an operation count do not identify a local computation. Retain the
     ;; validated local plan values, including artifacts, scalar bindings, views and event
     ;; dependencies, so replacing an equally sized program invalidates the witness.
     ;; This is structural plan verification, not a digest of mutable buffer contents.
     (:device-plans plan)
     (:copy-bindings plan)
     (:refinements plan))
      ;; Default certificates retain their existing record/value identity. A nondefault
      ;; request is explicit witness data, never permission inferred during verification.
      (seq (get-in caller-options [:scalar-math :overrides]))
      (assoc :scalar-math (:scalar-math caller-options)))))

(defn certify
  "Validate a plan and attach coverage, route-cost, resource and structural local-plan witnesses.
   Local contracts are compared as compiler values, not portable hashes or buffer snapshots.
   Certificates retain their referenced objects but acquire no runtime ownership/arena lease."
  ([plan] (certify plan nil))
  ([plan options]
   (let [caller-options (caller-math-options options)
         plan (validate! plan caller-options)]
     (->CertifiedDistributedPlan plan (derive-certificate plan caller-options)))))

(defn verify!
  "Revalidate a CertifiedDistributedPlan and independently derive its certificate."
  ([certified] (verify! certified nil))
  ([certified options]
  (when-not (certified-plan? certified)
    (fail! "expected a CertifiedDistributedPlan"
           :distributed-certified-plan-type {:actual (type certified)}))
  (let [caller-options (caller-math-options options)
        plan (validate! (:plan certified) caller-options)
        certificate (:certificate certified)
        expected (derive-certificate plan caller-options)]
    (when-not (certificate? certificate)
      (fail! "distributed plan certificate has the wrong type"
             :distributed-certificate-type {:actual (type certificate)}))
    (when-not (= expected certificate)
      (fail! "distributed plan certificate does not match its plan"
             :distributed-certificate {:expected expected :actual certificate}))
    certified)))
