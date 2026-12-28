(ns paged-device
  "One fixed recording per batch shape over persistent K/V pools. Addresses,
  geometry and kernels stay fixed. Descriptor contents and the derived
  reservation change per invocation. The application supplies routes, read
  leases and page policy. No decoder or allocator dependency."
  (:require [clojure.string :as str]
            [command-plan :as plan]
            [command-device :as dev]
            [raster.runtime.owner :as mem]
            [paged-access :as access]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.compiler.ir.kernel-artifact :as artifact]
            [raster.compiler.ir.kernel-call :as call]
            [raster.compiler.ir.kernel-launch :as launch]))

(defn- admit! [ok reason]
  (when-not ok (throw (ex-info "Invalid paged realization" {:declined reason}))))

(def fields [:slots :positions :row-offsets :page-table :lengths :start-positions])

(defn- field-sizes [{:keys [batch rows pages-per-sequence]}]
  {:slots (* batch rows) :positions (* batch rows) :row-offsets (inc batch)
   :page-table (* batch pages-per-sequence) :lengths batch :start-positions batch})

(defn- offsets [shape]
  (assert (:pages-per-sequence shape))
  (zipmap (conj fields ::end) (reductions + 0 (map (field-sizes shape) fields))))

(defn- full [config shape] (assoc shape :pages-per-sequence (:pages-per-sequence config)))

(defn pack
  "One immutable descriptor version per invocation, in fixed field order."
  [config shape uploads]
  (let [shape (full config shape)]
  (admit! (= (set fields) (set (keys uploads))) :descriptor)
  (doseq [[k n] (field-sizes shape)] (admit! (= n (alength (ints (uploads k)))) :descriptor))
  (let [out (int-array ((offsets shape) ::end))]
    (doseq [k fields] (System/arraycopy (uploads k) 0 out ((offsets shape) k) (alength (ints (uploads k)))))
    out)))

(defn pool [kind layer] (keyword (str (name kind) layer)))
(defn root [kind layer] [kind layer])
(defn- shape-key [{:keys [batch rows]}] [batch rows])

(defn program
  "Two commands per layer. The append writes only the derived write set. The
  attention reads the derived read set and the rows appended before it."
  [{:keys [layers d page-size physical-pages] :as config} {:keys [batch rows] :as shape}]
  (let [n (* batch rows)
        f (fn [k] {:dtype :float :elements k})
        pools (into {} (for [l (range layers) kind [:k :v]] [(pool kind l) (f (* physical-pages page-size d))]))
        ys (mapv #(keyword (str "y" %)) (range layers))]
    {:values (into {:qkv (f (* layers n 3 d))
                    :route {:dtype :int :elements ((offsets (full config shape)) ::end)}}
                   (map #(vector % (f (* n d))) ys))
     :inputs [:qkv :route] :exports ys
     :pools pools
     :access {:function :paged-causal-append :descriptor :route
              :pools (vec (for [l (range layers) kind [:k :v]] (pool kind l)))}
     :commands (vec (mapcat (fn [l]
                              [{:op (keyword (str "append" l)) :reads [:qkv :route] :write nil
                                :effects [[(pool :k l) :write] [(pool :v l) :write]]}
                               {:op (keyword (str "attend" l)) :reads [:qkv :route] :write (ys l)
                                :effects [[(pool :k l) :read] [(pool :v l) :read]]}])
                            (range layers)))}))

;; Kernel source. The kernels trust descriptor entries because the host has
;; derived the exact access set from them. Every load is bounded by the
;; logical length, so padding entries of the page table are never read.

(defn- header [target entry args]
  (let [cl? (= target :opencl-c)]
    (str (if cl? "__kernel" "extern \"C\" __global__") " void " entry "("
         (str/join ", " (for [[ctype const? nm] args]
                          (str (when cl? "__global ") (when const? "const ") ctype " *" nm)))
         "){\n  int i=" (if cl? "(int)get_global_id(0)" "(int)(blockIdx.x*blockDim.x+threadIdx.x)") ";\n")))

(defn- append-source [target entry {:keys [d] :as config} {:keys [batch rows] :as shape} layer]
  (let [o (offsets (full config shape))]
    (str (header target entry [["float" true "qkv"] ["int" true "route"] ["float" false "k"] ["float" false "v"]])
         "  if(i >= " (* batch rows d) ") return;
  int r=i/" d ", c=i%" d ";
  int slot=route[" (o :slots) "+r];
  if(slot < 0) return;
  int q=(" (* layer batch rows) "+r)*" (* 3 d) ";
  k[slot*" d "+c]=qkv[q+" d "+c];
  v[slot*" d "+c]=qkv[q+" (* 2 d) "+c];
}")))

(defn- attend-source [target entry {:keys [d page-size pages-per-sequence] :as config} {:keys [batch rows] :as shape} layer]
  (let [o (offsets (full config shape))
        exp (if (= target :opencl-c) "exp" "expf")]
    (str (header target entry [["float" true "qkv"] ["int" true "route"] ["float" true "k"]
                               ["float" true "v"] ["float" false "y"]])
         "  if(i >= " (* batch rows d) ") return;
  int r=i/" d ", col=i%" d ", b=r/" rows ";
  if(route[" (o :slots) "+r] < 0){ y[i]=0; return; }
  int last=route[" (o :lengths) "+b]-" rows "+(r-route[" (o :row-offsets) "+b]);
  int q=(" (* layer batch rows) "+r)*" (* 3 d) ";
  float peak=0, mass=0, sum=0;
  for(int t=0;t<=last;++t){
    int p=route[" (o :page-table) "+b*" pages-per-sequence "+t/" page-size "]*" page-size "+t%" page-size ";
    float s=0;
    for(int c=0;c<" d ";++c) s+=qkv[q+c]*k[p*" d "+c];
    s*=" (float (/ 1.0 (Math/sqrt d))) "f;
    float top=(mass==0 || s>peak)?s:peak;
    float old=(mass==0)?0:" exp "(peak-top), add=" exp "(s-top);
    sum=sum*old+add*v[p*" d "+col];
    mass=mass*old+add;
    peak=top;
  }
  y[i]=sum/mass;
}")))

(defn- stage
  "Argument order: reads, then pools in effect order, then the direct write."
  [target config shape program {:keys [op reads write effects]}]
  (let [{:keys [values pools]} (:program program)
        entry (dev/entry)
        layer (parse-long (re-find #"\d+$" (name op)))
        kind (if (str/starts-with? (name op) "append") :append :attend)
        slot (fn [id dtype kind cname]
               (abi/slot (symbol (name id)) kind dtype :c-name cname :alignment 4
                         :aliasing (when (= kind :input) :no-write-alias)))
        n (* (:batch shape) (:rows shape) (:d config))
        slots (concat [(slot :qkv :float :input "qkv") (slot :route :int :input "route")]
                      (for [[[id mode] c] (map vector effects ["k" "v"])]
                        (slot id :float (if (= mode :write) :inout :input) c))
                      (when write [(slot write :float :output "y")]))]
    (admit! (and (= reads [:qkv :route]) (= 2 (count effects))
                 (= (map first effects) [(pool :k layer) (pool :v layer)])
                 (every? #(= :float (get-in pools [% :dtype])) (map first effects))
                 (or (nil? write) (= (* n) (get-in values [write :elements])))) :binding)
    {:roles (concat reads (map first effects) (when write [write]))
     :kernel (artifact/make
              {:kernel-name entry :target target
               :source ((if (= kind :append) append-source attend-source) target entry config shape layer)
               :abi (vec slots) :arguments (mapv :name slots)
               :launch (launch/spec {:workgroup-size [32 1 1] :group-count [(quot (+ n 31) 32) 1 1]})})}))

(defn- buffer-sizes [{:keys [layers d page-size physical-pages shapes] :as config}]
  (into {}
        (concat (for [l (range layers) kind [:k :v]] [(root kind l) [(* physical-pages page-size d) :float]])
                (for [{:keys [batch rows] :as s} shapes :let [k (shape-key s)]]
                  [[:qkv k] [(* layers batch rows 3 d) :float]])
                (for [s shapes] [[:route (shape-key s)] [((offsets (full config s)) ::end) :int]])
                (for [{:keys [batch rows] :as s} shapes l (range layers)]
                  [[:y (shape-key s) l] [(* batch rows d) :float]]))))

(defn- views [{:keys [layers]} shape]
  (let [k (shape-key shape)]
    (into {:qkv [[:qkv k] 0] :route [[:route k] 0]}
          (concat (for [l (range layers) kind [:k :v]] [(pool kind l) [(root kind l) 0]])
                  (for [l (range layers)] [(keyword (str "y" l)) [[:y k l] 0]])))))

(defn- roots [owner buffers]
  (into {} (for [[id b] buffers] [id [(get-in @owner [:memory id :generation]) (:byte-size b)]])))

(defn with-pool
  "Allocate pools and per-shape inputs, poison the pools, then record one
  executable per shape before calling f. Everything is released afterwards."
  [rt target {:keys [shapes] :as config} f]
  (admit! (and (#{:cuda-c :opencl-c} target) (vector? shapes) (seq shapes)
               (apply distinct? (map shape-key shapes))) :configuration)
  (let [sizes (buffer-sizes config)]
    (dev/with-all (vec sizes) (fn [[_ [n dtype]]] ((:make-buffer rt) n dtype)) (:free-buffer! rt)
      (fn [bufs]
        (let [buffers (zipmap (keys sizes) bufs)
              owner (mem/owner (update-vals buffers :byte-size))
              ctx {:rt rt :target target :config config :owner owner :buffers buffers}]
          ;; NaN poison: any read outside the reserved prefix that reaches the
          ;; arithmetic makes the output nonfinite.
          (doseq [l (range (:layers config)) kind [:k :v] :let [id (root kind l)]]
            (dev/release! owner (dev/upload! rt owner buffers id
                                             (float-array (:n-elements (buffers id)) Float/NaN))))
          (let [arena ((:make-kernel-arena! rt))
                built (into {}
                            (for [shape shapes
                                  :let [prog (program config shape)
                                        sched (plan/schedule prog)
                                        placement (plan/bind prog sched (roots owner buffers) (views config shape))]]
                              [(shape-key shape)
                               {:shape shape :placement placement
                                :stages (mapv #(stage target config shape sched %) (:commands prog))}]))]
            (try
              (doseq [{:keys [stages]} (vals built) {:keys [kernel]} stages]
                ((:register-kernel! rt) (:kernel-name kernel) kernel arena))
              (dev/with-all (for [[k {:keys [stages placement]}] built {:keys [roles kernel]} stages]
                              [k kernel (mapv (fn [role]
                                                (buffers (if-let [r (get-in placement [:pools role])] r
                                                           (first (get-in placement [:spans role])))))
                                              roles)])
                (fn [[_ kernel args]] ((:bind-kernel-call rt) (call/make kernel args)))
                (:destroy-prepared! rt)
                (fn [calls]
                  (let [by-shape (group-by first (map (fn [[k] c] [k c])
                                                      (for [[k {:keys [stages]}] built _ stages] [k])
                                                      calls))
                        opts (if (= target :cuda-c) {:mode :native} {})]
                    (dev/with-all (keys built)
                      (fn [k] [k ((:record-graph! rt) (mapv second (by-shape k)) opts)])
                      (fn [[_ g]] ((:destroy-graph! rt) g))
                      (fn [graphs]
                        (f (assoc ctx :recordings
                                  (into {} (for [[k g] graphs] [k (assoc (built k) :graph g)])))))))))
              (finally ((:close-kernel-arena! rt) arena)))))))))

(defn upload-bytes
  "The largest per-invocation upload, for sizing a staging ring."
  [{:keys [buffers]}]
  (reduce max (for [[[kind] b] buffers :when (#{:qkv :route} kind)] (:byte-size b))))

(defn geometry [{:keys [owner buffers config]} {:keys [batch rows]}]
  (let [{:keys [layers d page-size physical-pages pages-per-sequence]} config]
    {:page-size page-size :physical-pages physical-pages :pages-per-sequence pages-per-sequence
     :batch batch :rows rows
     :slabs (into {} (for [l (range layers) kind [:k :v] :let [id (root kind l)]]
                       [id [(get-in @owner [:memory id :generation]) (* 4 d)]]))}))

(defn invoke!
  "Submit one recording. `lanes` follows paged-access/specialize and must be
  checked under the caller's pinned snapshot. `lease-for` maps each derived
  [root span] read to a lease the caller holds. Returns the published pool
  write leases as [[root span] lease] and the direct output leases."
  [{:keys [rt owner buffers recordings] :as ctx} shape lanes qkv lease-for]
  (let [{:keys [placement graph]} (or (recordings (shape-key shape)) (admit! false :shape))
        ;; The only access function with a host evaluator so far.
        _ (admit! (= :paged-causal-append (get-in placement [:plan :program :access :function]))
                  :access-function)
        g (geometry ctx shape)
        candidate (access/specialize g lanes)
        {:keys [uploads] derived :placement} (access/materialize g lanes candidate)
        pool-roots (set (vals (:pools placement)))
        _ (admit! (and (= pool-roots (set (keys (:roots derived))))
                       (every? (fn [[id spec]] (= spec (get-in placement [:roots id]))) (:roots derived)))
                  :stale-recording)
        read-leases (mapv lease-for (:reads derived))
        _ (admit! (every? some? read-leases) :read-lease)
        qkv-buffer (first (get-in placement [:spans :qkv]))
        route-buffer (first (get-in placement [:spans :route]))
        packed (pack (:config ctx) shape uploads)
        [qkv-lease route-lease]
        (if-let [upload! (:upload! ctx)]
          (upload! [[qkv-buffer qkv] [route-buffer packed]])
          (let [qkv-lease (dev/upload! rt owner buffers qkv-buffer qkv)]
            [qkv-lease (try (dev/upload! rt owner buffers route-buffer packed)
                            (catch Throwable e (dev/release! owner qkv-lease) (throw e)))]))
        writes (into (vec (:writes derived)) (:writes placement))
        expected {:reads (into (vec (:reads placement)) (:reads derived))
                  :writes writes :roots (:roots placement)}]
    (try
      (let [published (dev/invoke! rt owner (into [qkv-lease route-lease] read-leases) writes
                                   #((:submit-graph! rt) graph)
                                   (fn [event]
                                     (try ((:await-event! rt) event) :success
                                          (finally ((:release-event! rt) event))))
                                   expected)
            [pool-leases outputs] (split-at (count (:writes derived)) published)]
        {:pool (mapv vector (:writes derived) pool-leases) :outputs (vec outputs)
         :descriptor (:descriptor candidate)})
      (finally
        (dev/release! owner qkv-lease)
        (dev/release! owner route-lease)))))

(defn read-outputs!
  "Diagnostic download of the direct outputs after publication. Releases them."
  [{:keys [rt owner buffers config]} shape outputs]
  (try
    (let [data (volatile! nil)]
      (dev/invoke! rt owner outputs []
                   #(vreset! data (mapv (fn [l] ((:buffer->array rt) (buffers [:y (shape-key shape) l])))
                                        (range (:layers config))))
                   (constantly :success) nil)
      @data)
    (finally (doseq [t outputs] (dev/release! owner t)))))

(defn copy-rows!
  "Host-mediated copy of [lo hi) bytes from a leased source range to a free
  destination range of the same root, used by the application for
  copy-on-write. Returns the destination lease."
  [{:keys [rt owner buffers]} source-lease id [lo hi] [dst _]]
  (let [n (quot (- hi lo) 4)
        host (float-array n)]
    (first (dev/invoke! rt owner [source-lease] [[id [dst (+ dst (- hi lo))]]]
                        #(do ((:download-range! rt) (buffers id) host {:src-element (quot lo 4) :elements n})
                             ((:upload-range! rt) (buffers id) host {:dst-element (quot dst 4) :elements n}))
                        (constantly :success) nil))))

(defn poison!
  "Overwrite a released byte range with NaN. Refused while any lease overlaps."
  [{:keys [rt owner buffers]} id [lo hi]]
  (let [n (quot (- hi lo) 4)]
    (dev/release! owner
                  (first (dev/invoke! rt owner [] [[id [lo hi]]]
                                      #((:upload-range! rt) (buffers id) (float-array n Float/NaN)
                                                            {:dst-element (quot lo 4) :elements n})
                                      (constantly :success) nil)))))
