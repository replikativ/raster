(ns kv-device
  "Fixed bindings and scalar online softmax for the resident cache experiment."
  (:require [clojure.string :as str]
            [command-plan :as plan]
            [command-device :as dev]
            [raster.runtime.owner :as mem]
            [kv-plan :as kv :refer [checked]]))

(defn- source [target name arity size body]
  (let [cl? (= target :opencl-c)
        space (if cl? "__global " "")
        args (for [i (range arity)] (str space "const float *" (dev/input-name i)))]
    (str (if cl? "__kernel" "extern \"C\" __global__") " void " name "("
         (str/join ", " (concat args [(str space "float *y")])) "){
  unsigned i=" (if cl? "get_global_id(0)" "blockIdx.x*blockDim.x+threadIdx.x") ";
  if(i >= " size ") return;
  " body "
}")))

(defn- attention [target layer d lengths]
  (let [n (peek lengths)
        exp (if (= target :opencl-c) "exp" "expf")
        scale (float (/ 1.0 (Math/sqrt d)))]
    (str "int row=i/" d ", col=i%" d ", q=(" (* layer n) "+row)*" (* 3 d) ";
  float peak=0, mass=0, sum=0;\n"
         (apply str
                (for [[block len] (map-indexed vector lengths)
                      :let [p (dev/input-name (inc block))]]
                  (str "  for(int j=0;j<" (if (= block (dec (count lengths))) "row+1" len) ";++j){
    int k=j*" (* 2 d) ";
    float s=0;
    for(int c=0;c<" d ";++c) s+=a[q+c]*" p "[k+c];
    s*=" scale "f;
    float top=(mass==0 || s>peak)?s:peak;
    float old=(mass==0)?0:" exp "(peak-top), add=" exp "(s-top);
    sum=sum*old+add*" p "[k+" d "+col];
    mass=mass*old+add;
    peak=top;
  }\n")))
         "  y[i]=sum/mass;")))

(defn- stages [target schedule layers d lengths]
  (let [{:keys [commands values]} (:program schedule)
        slot (fn [id] (dev/spec id :float (:elements (values id))))
        operations (into {} (mapcat (fn [l] [[(kv/result l) [:attention l]]
                                             [(kv/page l (dec (count lengths))) [:append l]]])
                                    (range layers)))
        emit (fn [{:keys [op reads write]}]
               (let [name (dev/entry) size (:elements (values write))
                     [kind layer] (operations op)
                     body (case kind
                            :attention (attention target layer d lengths)
                            :append (str "y[i]=a[" (* layer (peek lengths) 3 d) "+(i/" (* 2 d) ")*"
                                 (* 3 d) "+" d "+i%" (* 2 d) "];"))]
                 (dev/stage target name (mapv slot reads) (slot write) 32 (quot (+ size 31) 32)
                            (source target name (count reads) size body))))]
    (second (dev/layout schedule (into {} (map (juxt :op emit) commands))))))

(defn- sizes [layers d pages]
  (into {}
        (concat (for [[id n] pages l (range layers)] [[:kv id l] (* n 2 d)])
                (for [n (distinct (vals pages))] [[:qkv n] (* layers n 3 d)])
                (for [n (distinct (vals pages)) l (range layers)] [[:out n l] (* n d)]))))

(defn with-cache
  "Single caller, fixed page capacities. All buffers are owned by this scope."
  [rt target layers d pages f]
  (checked (and (#{:cuda-c :opencl-c} target) (map? pages) (seq pages)) :configuration)
  (kv/schedule layers d (vec (vals pages)))
  (let [sizes (sizes layers d pages)]
    (dev/with-all (vals sizes) #((:make-buffer rt) % :float) (:free-buffer! rt)
      (fn [bufs]
        (let [buffers (zipmap (keys sizes) bufs)
              owner (mem/owner (update-vals buffers :byte-size))]
          (f {:rt rt :target target :buffers buffers :owner owner :layers layers :d d
              :pages pages :routes (atom {})}))))))

(defn- leases [route] (mapcat :leases route))

(defn drop-route! [{:keys [owner routes]} id]
  (doseq [lease (leases (@routes id))] (dev/release! owner lease))
  (swap! routes dissoc id)
  nil)

(defn fork! [{:keys [owner routes]} source dest]
  (checked (and (@routes source) (not (contains? @routes dest))) :fork)
  (let [branch (mapv #(update % :leases (fn [xs] (mapv (partial mem/fork! owner) xs)))
                     (@routes source))]
    (checked (every? some? (leases branch)) :stale)
    (swap! routes assoc dest branch)
    nil))

(defn tokens [cache id] (vec (mapcat :tokens (get @(:routes cache) id))))

(defn- execute! [{:keys [rt owner buffers target]} stages placement reads]
  (let [opts (if (= target :cuda-c) {:mode :native} {})]
    (dev/with-replays rt stages buffers [placement] opts
      (fn [[graph]]
        (dev/invoke! rt owner reads (:writes placement)
                     #((:submit-graph! rt) graph)
                     (fn [event]
                       (try ((:await-event! rt) event) :success
                            (finally ((:release-event! rt) event))))
                     placement)))))

(defn append!
  "Consume one new block of projected [layer, token, Q/K/V, channel] inputs.
  Read back attention results for differential testing only."
  [{:keys [rt target owner buffers routes pages layers d] :as cache} id block token-ids qkv]
  (let [route (get @routes id [])
        n (count token-ids)
        lengths (conj (mapv #(count (:tokens %)) route) n)
        schedule (kv/schedule layers d lengths)
        input [:qkv n]
        ids (conj (mapv :id route) block)
        outs (mapv #(vector :out n %) (range layers))
        physical (into {:qkv input}
                       (concat (for [l (range layers) [b page] (map-indexed vector ids)]
                                 [(kv/page l b) [:kv page l]])
                               (map-indexed (fn [l root] [(kv/result l) root]) outs)))
        _ (checked (and (vector? token-ids) (= n (pages block))
                        (instance? float/1 qkv) (= (* n 3 layers d) (alength ^floats qkv))) :block)
        placement (plan/bind (:program schedule) schedule (update-vals buffers #(vector 0 (:byte-size %)))
                             (update-vals physical #(vector % 0)))
        stages (stages target schedule layers d lengths)
        upload (dev/upload! rt owner buffers input qkv)
        reads (into [upload] (for [l (range layers) page route] (nth (:leases page) l)))
        written (try (execute! cache stages placement reads)
                     (finally (dev/release! owner upload)))
        by-id (zipmap (:writes schedule) written)
        kvs (mapv #(by-id (kv/page % (count route))) (range layers))
        results (mapv #(by-id (kv/result %)) (range layers))]
    ;; Publish all layers in a single route update. Diagnostics are post-commit.
    (swap! routes assoc id (conj route {:id block :tokens token-ids :leases kvs}))
    (try
      (when (:diagnostics? cache)
        (let [data (volatile! nil)]
          (dev/invoke! rt owner results []
                       #(vreset! data (mapv (comp (:buffer->array rt) buffers) outs))
                       (constantly :success) nil)
          @data))
      (finally (doseq [t results] (dev/release! owner t))))))

(defn prefill! [cache id block prompt project]
  (let [suffix (kv/suffix (tokens cache id) prompt)]
    (when (seq suffix) (append! cache id block suffix (project suffix)))))
