(ns raster.compiler.passes.nest
  "Which loops the equations of a program run in: a group for equations that share loops, with a tree of loops as
  its order. The backends print the tree.

  A group is {:equations :tree :private}. The equations are those of the program with other names for their axes: a loop has one
  name, which all equations in it use. The nodes of the tree are

    [:for [i n] order node …]  a loop over the axis i, `order` is :up or :down
    [:block [b i t] order node …]
                               a loop over the blocks of t elements of the axis i, the last one shorter. A loop over i in it goes over
                               the block, and a block in it is a part of this one. b is the index of its first element
    [:copy [y [i …]] mode node …]
                               in it, the part of the value y that the loops and blocks around it leave is in an array of its own, whose
                               dimensions are the axes i …, the last one fastest. `mode` is :in, or :back if y is written in it
    [:point e]                 a point of a map: its results
    [:add e]                   a point of a scatter-add
    [:fold e]                  the whole fold of e at a point of its mapped axes, with its carries as numbers of their own
    [:start e] [:step e]       a fold whose carries are in the rows of its results: the initial values, and one step

  With the last two a mapped axis can run inside of a folded one. `:private` #{value …} has values that nobody
  outside of the group reads. Such a value has room for one round of the loops that are around its writer and all readers: it is a number, a row
  or a block (`rooms`). A copy has a constant size: each of its axes is in a block, or its extent is a number.

  A name of an axis has one extent in a group. `verify!` says whether groups compute what the equations say, whoever wrote them. `plan` is the default for the CPU."
  (:require [raster.compiler.ir.affine :as affine]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.rewrite :as rewrite]
            [raster.compiler.ir.scalar-op :as scalar-op]))

;; ================================================================
;; Trees
;; ================================================================

(defn- leaves
  "Each leaf of the nodes as {:kind :id :loops :path}: the loops around it, outermost first, and its place in the order of the tree."
  ([nodes] (leaves nodes [] []))
  ([nodes loops path]
   (mapcat (fn [i [tag x order & more]]
             (if (#{:for :block :copy} tag)
               (leaves more (conj loops [tag x order]) (conj path i))
               [{:kind tag :id x :loops loops :path (conj path i)}]))
           (range) nodes)))

(defn- over-axes
  "The loops and blocks among the nodes around a leaf, as {:axis :order :extent :start}. A block has the last two."
  [loops]
  (keep (fn [[tag x order]]
          (case tag
            :for {:axis (first x) :order order}
            :block {:axis (second x) :order order :extent (nth x 2) :start (first x)}
            nil))
        loops))

(defn- together
  "How many nodes two leaves are in together."
  [a b]
  (count (take-while true? (map (fn [_ x y] (= x y)) (:loops a) (:path a) (:path b)))))

(defn- around-all "The nodes that all of the leaves are in." [[a & more]]
  (take (apply min (count (:loops a)) (map (partial together a) more)) (:loops a)))

(defn- room
  "What a value of these axes needs for each dimension if its writer and readers are in these nodes together: :none, the block
  {:start :extent} that they are in, or nil, all."
  [axes loops]
  (let [loops (group-by :axis (over-axes loops))]
    (mapv (fn [[i n]]
            (let [{:keys [extent] :as innermost} (peek (vec (loops i)))]
              (cond (nil? innermost) nil (nil? extent) :none
                    :else {:start (:start innermost) :extent (if (integer? n) (min n extent) extent)})))
          axes)))

(defn- room-of "The `room` in these nodes for axes by their names." [axes extents loops] (room (map (juxt identity extents) axes) loops))

(defn- readers [equations y] (filter (fn [eq] (some #{y} (ir/operands eq))) equations))

(defn- round-room
  "The `room` of a value of a group, whose leaves are `leaf` by equation: that of the nodes around the equation that writes it and all of its readers. A copy of
  the value is made from this room and written back to it, so what is in the copy does not count."
  [equations leaf y]
  (let [[_ id _ [_ {:keys [axes]}]] (first (filter (fn [[_ _ ys]] (some #{y} ys)) equations))]
    (room axes (take-while (fn [[tag [x]]] (not (and (= :copy tag) (= x y)))) (around-all (mapcat leaf (cons id (map second (readers equations y)))))))))

(defn- one-number? "Whether this room is that of one number for each round." [room] (and (seq room) (every? #{:none} room)))

(defn- before? "Whether all of the leaf a is done when b begins, within the loops that they are in together." [a b]
  (let [k (together a b)] (< (nth (:path a) k) (nth (:path b) k))))

(defn- renamed
  "The equation with the names of `names`, {axis axis}, for its axes."
  [names [tag id results [kind attrs reads lambda]]]
  (let [move (partial ir/map-index identity #(get names % %))
        axes (partial mapv (fn [[i n]] [(get names i i) n]))]
    (list tag id results
          (list kind (cond-> (update attrs :axes axes) (:over attrs) (update :over axes) (:to attrs) (update :to (partial mapv move)))
                (mapv (fn [r] (if (vector? r) (assoc r 1 (mapv move (second r))) (move r))) reads) lambda))))

(defn- canonical
  "The equation with names for its axes that no size has, to compare it to the bit."
  [[_ _ _ [_ attrs] :as eq]]
  (rewrite/exact (renamed (zipmap (map first (ir/axes-of attrs)) (map #(keyword (str "axis-" %)) (range))) eq)))

;; ================================================================
;; The checker
;; ================================================================

(defn- way
  "Whether the axes are taken in this order, one after the other, all of them :up or :down."
  [loops axes order]
  (let [mine (filter (comp (set axes) :axis) (over-axes loops))]
    (and (every? #(= order (:order %)) mine) (= axes (dedupe (map :axis mine))))))

(defn- points?
  "Whether the nodes give each point of these axes once: one loop for each, and its blocks are around it."
  [loops axes]
  (let [loops (over-axes loops) fors (map :axis (remove :extent loops))]
    (and (= (set axes) (set fors)) (= (count axes) (count fors))
         (every? (fn [[_ of]] (and (nil? (:extent (last of))) (every? :extent (butlast of)))) (group-by :axis loops)))))

(defn- accesses
  "The reads and writes of an equation in a leaf of this kind, each [value index-map …], and as [value] what has another place than a copy may have."
  [[_ _ ys [_ {:keys [axes over identities to]} reads]] kind]
  (let [initial (map vector (filter symbol? identities))
        at (mapv first axes)
        writes (if (= :add kind) (map vector ys) (map-indexed (fn [j y] [y (if (< j (count identities)) at (mapv first (concat axes over)))]) ys))]
    {:writes writes
     :reads (if (= :start kind) initial
              (concat (when (= :fold kind) initial) (filter vector? reads)
                      (map vector (concat (mapcat ir/tables to) (mapcat ir/tables (mapcat #(if (vector? %) (second %) [%]) reads))))))}))

;; A program says that an element exists at the points of the equation that reads it. An equation without points says nothing.

(defn- packing
  "What a copy [y axes] with these nodes around it and these leaves in it gets, as {:read :equation :domain}, or nil if an element of it may not exist.
  The domain has the axes of the equation that have a point whenever the copy is made."
  [[_ {:keys [values where]}] equation around [y axes] under]
  (let [here (into (set axes) (map :axis) (over-axes around))
        found (for [{:keys [id kind]} under
                    :let [[_ _ _ [_ attrs] :as eq] (equation id) all (ir/axes-of attrs)]
                    [x at :as r] (:reads (accesses eq kind)) :when (and (= x y) at)]
                {:read r :equation id :all all :domain (filterv (fn [[i n]] (or (here i) (and (integer? n) (pos? n)))) all)})
        exists? (fn [{[_ at :as r] :read :keys [domain]}]
                  (and (empty? (mapcat ir/tables at))
                       (or (= 3 (count r)) (every? true? (map #(affine/within? where domain %1 %2) at (:shape (values y)))))))]
    (or (first (filter #(= (:all %) (:domain %)) found)) (first (filter exists? found)))))

(defn- verify-copies!
  "What is under a copy reads and writes its value at one place, for which the copy has room."
  [program fail! equation leaves extents]
  (doseq [k (range (apply max 0 (map (comp count :loops) leaves)))
          [_ under] (group-by #(take (inc k) (:path %)) (filter #(= :copy (first (get (:loops %) k))) leaves))
          :let [around (take k (:loops (first under)))
                [_ [y axes] mode] (nth (:loops (first under)) k)
                used (map #(accesses (equation (:id %)) (:kind %)) under)
                [reads writes] (map (fn [part] (filter #(= y (first %)) (mapcat part used))) [:reads :writes])
                [[_ at] :as all] (concat reads writes)
                done (into #{} (comp (remove :extent) (map :axis)) (over-axes around))
                left (when at (distinct (filter #(and (extents %) (not (done %))) (mapcat ir/index-names at))))]]
    ;; The part is read when the copy is made, and the tables of its place with it.
    (when (some (set (mapcat ir/tables at)) (map first (mapcat :writes used))) (fail! :order y))
    (when-not (and at (every? second all) (apply = (map #(rewrite/exact (second %)) all)) (>= 1 (count (distinct (map rewrite/exact reads))))
                   (= mode (if (seq writes) :back :in))
                   (apply distinct? nil axes) (= (set axes) (set left))
                   (not-any? (fn [[tag [x]]] (and (= :copy tag) (= x y))) around))
      (fail! :copy y))
    (when-not (or (= :back mode) (packing program equation around [y axes] under)) (fail! :copy y))
    (when-not (every? integer? (map #(or (:extent %1) (extents %2)) (room-of axes extents around) axes)) (fail! :room y))))

(defn- verify-group!
  "Each point of an equation of the group is computed once, the steps of a fold in their order, and a value is read after it is complete."
  [[_ {:keys [destinations sizes]} body outputs :as program] {:keys [equations tree private]}]
  (let [fail! (fn [reason x] (throw (ex-info "Invalid loops" {:reason reason :at x})))
        source (into {} (map (juxt second identity)) body)
        equation (into {} (map (juxt second identity)) equations)
        ids (map second equations)
        all (leaves tree)
        leaf (group-by :id all)
        writer (into {} (for [[_ id ys] equations, y ys] [y id]))
        ;; The leaf after which the values of an equation are there.
        last-of (fn [id] (peek (vec (leaf id))))
        nodes (filter vector? (tree-seq vector? #(drop 3 %) (into [:top nil nil] tree)))
        blocks (keep (fn [[tag x]] (when (= :block tag) x)) nodes)
        axes (distinct (concat (keep (fn [[tag x]] (when (= :for tag) x)) nodes) (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs)) equations)))]
    (when-not (and (seq ids) (apply distinct? ids)) (fail! :equations ids))
    (when-not (= (set ids) (set (keys leaf))) (fail! :leaves (keys leaf)))
    ;; A name is one loop with one length.
    (when-not (apply distinct? nil (map first axes)) (fail! :extent (map first axes)))
    (when-not (and (apply distinct? nil (map first blocks)) (not-any? (set (concat (map first axes) sizes)) (map first blocks)) (every? pos-int? (map peek blocks))) (fail! :blocks blocks))
    (doseq [[_ id _ [kind {:keys [axes over order]}] :as eq] equations
            :let [[a b & more] (leaf id) kinds (mapv :kind (leaf id)) axes (map first axes) over (map first over)]]
      (when-not (and (source id) (= (canonical eq) (canonical (source id)))) (fail! :equation id))
      (when-let [i (some (set sizes) (concat axes over))] (fail! :extent i))
      (when more (fail! :leaves id))
      (case kind
        map (when-not (and (= [:point] kinds) (points? (:loops a) axes)) (fail! :points id))
        ;; Additions to one place have an order.
        scatter-add (when-not (and (= [:add] kinds) (points? (:loops a) axes) (way (:loops a) axes :up)) (fail! :points id))
        (cond
          (= [:fold] kinds) (when-not (points? (:loops a) axes) (fail! :points id))
          (and (= [:start :step] kinds) (= 'reduce kind))
          (when-not (and (seq axes) (points? (:loops a) axes) (points? (:loops b) (concat axes over))
                         (way (:loops b) over (if (= :right order) :down :up))
                         (before? a b) (every? (set axes) (map :axis (over-axes (around-all [a b])))))
            (fail! :steps id))
          :else (fail! :leaves id))))
    (verify-copies! program fail! equation all (into {} axes))
    (when (and (some #(= :copy (first %)) nodes) (some #(some (set (keys destinations)) (nth % 2)) equations)) (fail! :copy (keys destinations)))
    (doseq [[_ id _ [_ {:keys [identities to]} reads] :as eq] equations
            y (distinct (ir/operands eq)) :when (writer y)
            :let [w (last-of (writer y)) [_ _ _ [kind {:keys [axes]}]] (equation (writer y))]
            l (leaf id)
            :let [shared (distinct (map :axis (over-axes (around-all [w l]))))
                  at (if (= 'scatter-add kind) [] (mapv first axes))]]
      (when-not (before? w l) (fail! :order [id y]))
      ;; In a loop of the writer only the part of this round is there.
      (when-not (and (every? (set at) shared)
                     (or (empty? shared)
                         (and (not-any? #{y} (concat (filter symbol? identities) (mapcat ir/tables to) (mapcat ir/tables (mapcat #(if (vector? %) (second %) [%]) reads))))
                              (every? (fn [[_ place]] (every? (fn [i] (= i (nth place (.indexOf ^java.util.List at i)))) shared))
                                      (filter #(and (vector? %) (= y (first %))) reads)))))
        (fail! :round [id y])))
    (let [outside (into (set outputs) (comp (remove (comp (set ids) second)) (mapcat ir/operands)) body)]
      (doseq [y private :let [[_ id _ [kind]] (equation (writer y))]]
        (when (or (nil? id) (outside y) (contains? destinations y) (not (#{'map 'reduce} kind))) (fail! :private y))
        ;; Between its steps a carry is in memory.
        (when (one-number? (round-room equations leaf y))
          (when (= :start (:kind (first (leaf id)))) (fail! :room y))
          (when (some (fn [[tag x]] (and (= :copy tag) (= y (first x)))) nodes) (fail! :copy y)))))))

(defn verify!
  "The groups, if they compute the program in this order: each equation once, and a value or an input that is overwritten where what it reads is there."
  [[_ {:keys [inputs destinations]} body :as program] groups]
  (let [fail! (fn [reason x] (throw (ex-info "Invalid loops" {:reason reason :at x})))
        ids (mapcat (comp (partial map second) :equations) groups)]
    (run! (partial verify-group! program) groups)
    (when-not (and (apply distinct? nil ids) (= (set ids) (set (map second body)))) (fail! :equations ids))
    (reduce (fn [there {:keys [equations]}]
              (let [results (mapcat #(nth % 2) equations) overwritten (keep #(get destinations %) results)]
                (when-let [lost (seq (remove (into there results) (mapcat ir/operands equations)))] (fail! :order lost))
                ;; What writes in an input shares no loop with a reader of it.
                (when (and (seq overwritten) (next equations)) (fail! :destination overwritten))
                (reduce disj (into there results) overwritten)))
            (set inputs) groups)
    groups))

;; ================================================================
;; What a backend prints
;; ================================================================

(defn rooms
  "The group as a backend needs it, with `:values`, those of the program where a private value has room for one round,
  and `:places` {result index-map}, where a point writes it. The reads of the equations are changed alike. A place in a block counts from its start.
  A copy is [:copy {:value :axes :extents :starts} mode node …] here: how long each dimension is, and the name of the block that it counts from, or nil.
  With the mode :in it has the :read that gives an element, the :equation of this read and its :domain, the axes that have a point when the copy is made."
  [[_ {:keys [values]} :as program] {:keys [equations tree private] :as group}]
  (let [leaf (group-by :id (leaves tree))
        equation (into {} (map (juxt second identity)) equations)
        lengths (into {} (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs))) equations)
        room (into {} (map (juxt identity (partial round-room equations leaf))) private)
        kept (fn [y xs f] (if-let [room (room y)] (into [] (mapcat (fn [r x] (case r nil [x] :none [] [(f r x)])) room xs)) xs))
        place (fn [y at] (kept y at (fn [{:keys [start]} e] (list '- e start))))
        reduced (fn [r] (if (vector? r) (assoc r 1 (place (first r) (second r))) r))
        nodes (fn nodes [around [tag x order & more :as node]]
                (case tag
                  (:for :block) (into [tag x order] (map (partial nodes (conj around [tag x order]))) more)
                  :copy (let [[y axes] x rooms (room-of axes lengths around)]
                          (into [tag (cond-> {:value y :axes axes :extents (mapv #(or (:extent %1) (lengths %2)) rooms axes) :starts (mapv :start rooms)}
                                       (= :in order) (merge (-> (packing program equation around x (leaves more)) (select-keys [:read :equation :domain]) (update :read reduced))))
                                 order]
                                (map (partial nodes (conj around [tag x order]))) more))
                  node))]
    (assoc group
           :tree (mapv (partial nodes []) tree)
           :values (reduce (fn [values y] (update-in values [y :shape] #(kept y % (fn [{:keys [extent]} _] extent)))) values (keys room))
           :places (into {} (for [[_ _ ys [kind attrs]] equations
                                  [j y] (map-indexed vector ys)
                                  :let [over? (<= (count (:identities attrs)) j)]]
                              [y (place y (cond (= 'scatter-add kind) (:to attrs)
                                                over? (mapv first (ir/axes-of attrs))
                                                :else (mapv first (:axes attrs))))]))
           :equations (mapv (fn [[tag id ys [kind attrs reads lambda]]] (list tag id ys (list kind attrs (mapv reduced reads) lambda))) equations))))

;; ================================================================
;; The default for a CPU
;; ================================================================

(defn access-stride
  "Classify movement of one row-major address as the inner axis advances."
  [x at]
  (let [here? (fn [e] (some #{x} (ir/index-names e)))]
    (cond (empty? at) :broadcast
          (some here? (pop at)) :other
          (not (here? (peek at))) :broadcast
          (#{1 -1} (get (affine/linear (peek at)) x)) :unit
          :else :other)))

(defn- strides
  "How many of these reads and writes, as [value index-map], go over an array in steps that are longer than one element when x is the axis inside."
  [x accesses]
  (count (for [[_ at] accesses :when (and (seq at) (= :other (access-stride x at)))] at)))

(defn- inside
  "The mapped axis that runs inside of the folded ones, if its elements are next to each other in memory and those of the folded axis are not, or if a choice says so."
  [folds [_ id [y] [kind {:keys [axes over]} reads]]]
  (when (and (= 'reduce kind) (seq axes))
    (let [accesses (filter vector? reads)
          cost (fn [[x]] (strides x (cons [y (mapv first axes)] accesses)))
          best (apply min-key cost (rseq axes))]
      (case (get folds id) :rows best :points nil
        (when (< (cost best) (strides (first (peek over)) accesses)) best)))))

(defn- nodes
  "The nodes of an equation that is in the loops of the names `done` already."
  [folds [_ id _ [kind {:keys [axes over order]}] :as eq] done]
  (let [in (inside folds eq)
        around (fn [axes order nodes] (reduce (fn [nodes axis] [(into [:for axis order] nodes)]) nodes (reverse axes)))
        left (remove (comp done first) axes)]
    (case kind
      map (around left :up [[:point id]])
      scatter-add (around left :up [[:add id]])
      (if (and in (not (done (first in))))
        (around (remove #{in} left) :up
                (into (around [in] :up [[:start id]])
                      (around over (if (= :right order) :down :up) (around [in] :up [[:step id]]))))
        (around left :up [[:fold id]])))))

(defn- spine
  "The loops around the last leaf, outermost first."
  [tree]
  (let [[tag axis _ & more] (peek tree)] (if (= :for tag) (into [axis] (spine (vec more))) [])))

(defn- hung
  "The tree with these nodes at the end of the innermost of k loops of the spine."
  [tree k nodes]
  (if (zero? k) (into tree nodes)
      (let [[tag axis order & more] (peek tree)] (conj (pop tree) (into [tag axis order] (hung (vec more) (dec k) nodes))))))

(defn- fitting
  "The equation with the names of those loops of the group in which it can be, and how many these are, or nil. In a loop of a value that it reads,
  it may read only what this round gives: the place has the loop's axis where the value has it."
  [folds {:keys [equations tree]} [_ _ _ [kind {:keys [axes identities to]} reads] :as eq]]
  (let [dimensions (into {} (for [[_ _ ys [kind {:keys [axes]}]] equations, y ys] [y (if (= 'scatter-add kind) [] (mapv first axes))]))
        mine (filter #(and (vector? %) (dimensions (first %))) reads)
        extent (into {} axes)
        in (first (inside folds eq))
        ;; The axis of the equation that is the loop over i.
        own (fn [[i n]]
              (let [[x & more] (distinct (map (fn [[y at]] (let [d (.indexOf ^java.util.List (dimensions y) i)] (when-not (neg? d) (nth at d)))) mine))]
                (when (and x (nil? more) (extent x) (not= x in) (ir/same-dimension? n (extent x))) x)))
        fits (into [] (comp (map (juxt first own)) (take-while second)) (spine tree))
        ;; The additions of a scatter keep their order.
        fits (if (= 'scatter-add kind) (mapv first (take-while (fn [[[_ x] [a]]] (= x a)) (map vector fits axes))) fits)]
    (when (and (seq fits) (apply distinct? (map second fits))
               (not-any? dimensions (concat (filter symbol? identities) (mapcat ir/tables to) (mapcat ir/tables (mapcat #(if (vector? %) (second %) [%]) reads)))))
      [(renamed (into {} (map (fn [[i x]] [x i])) fits) eq) (count fits)])))

(defn- privates
  "What nobody outside of the group reads and needs not all of its room."
  [[_ {:keys [destinations]} body outputs] {:keys [equations tree]}]
  (let [ids (set (map second equations))
        outside (-> (set outputs) (into (keys destinations)) (into (comp (remove (comp ids second)) (mapcat ir/operands)) body))
        leaf (group-by :id (leaves tree))]
    (into #{}
          (for [[_ _ ys [kind]] equations :when (#{'map 'reduce} kind)
                y ys :when (and (not (outside y)) (some some? (round-room equations leaf y)))]
            y))))

;; ================================================================
;; Tiles
;; ================================================================

(defn- tile-shapes
  "The :rows and :columns, one element of `bytes` each, for which the registers have room: those of `tile-sizes`, the one with the most products for each load and store first."
  [{:keys [vector-bytes vector-registers]} carries bytes]
  (when (and vector-bytes vector-registers)
    (let [lanes (quot vector-bytes bytes)]
      (when (< 1 lanes)
        (sort-by (fn [{:keys [rows columns]}] [(- (/ (* rows columns) (+ rows columns))) rows])
                 (for [vectors (range 2 vector-registers)
                       :let [rows (quot (- vector-registers vectors 2) (* vectors carries))] :when (< 1 rows)]
                   {:rows rows :columns (* vectors lanes)}))))))

(defn tile-sizes
  "The sizes of the tiles of a fold with these carries on a `target` (`raster.compiler.target`), or nil if it lacks a fact:
    :rows :columns  of the results that are in registers during the steps. The columns are whole vectors, at least two of them, and
                    beside the carries there is room for one row of what they multiply, one number and one product
    :depth          the steps between a load of these and a store. What they read of one block of columns takes half of the first cache
    :height         the rows for which a block of steps reads the same columns again. What they read by rows fits in the second one"
  [{:keys [l1 l2] :as target} dtypes]
  (when (and l1 l2)
    (let [bytes (apply max (map ir/element-bytes dtypes))]
      (when-let [{:keys [rows columns] :as shape} (first (tile-shapes target (count dtypes) bytes))]
        (let [depth (max 1 (quot l1 (* 2 columns bytes)))]
          (assoc shape :depth depth :height (* rows (max 1 (quot l2 (* depth bytes rows))))))))))

(defn- serves-many?
  "Whether a tile of the axes i and j uses what it reads more than once in both directions: a read lacks i, and one lacks j."
  [[_ _ _ [_ _ reads]] i j]
  (let [lacks? (fn [axis] (some (fn [r] (and (vector? r) (seq (second r)) (not-any? #{axis} (mapcat ir/index-names (second r))))) reads))]
    (and (lacks? i) (lacks? j))))

(defn- tile
  "The nodes of a fold in tiles. The caller has the loops over i and j, and whether i is in a block already."
  [{:keys [rows columns depth height pack?] :or {pack? true}} fresh [_ id ys [_ {:keys [axes over order]} reads] :as eq] i j in-block?]
  (let [[l] over way (if (= :right order) :down :up) at (mapv first axes)
        block (fn [axis t order nodes] [(into [:block [(fresh) (first axis) t] order] nodes)])
        within (fn [[y axes] mode nodes] [(into [:copy [y axes] mode] nodes)])
        loops (fn [nodes & axes] (reduce (fn [nodes axis] [(into [:for axis :up] nodes)]) nodes (reverse axes)))
        in? (fn [axis r] (some #{(first axis)} (mapcat ir/index-names (second r))))
        elements (filter vector? reads)
        ;; What has its columns in other lines at each step.
        packed (for [[y & more :as r] (distinct elements)
                     :when (and pack? (in? j r) (in? l r) (not (in? i r)) (= 1 (count (distinct (map rewrite/exact (filter #(= y (first %)) elements)))))
                                (not-any? #{y} (mapcat ir/tables (mapcat #(if (vector? %) (second %) [%]) reads))))]
                 [y (into [] (filter (set (mapcat ir/index-names (first more)))) (map first [l j]))])
        steps [(into [:for l way] (loops [[:step id]] i j))]
        kernel (reduce (fn [nodes y] (within [y (filterv #{(first i) (first j)} at)] :back nodes)) steps ys)
        nodes (into (loops [[:start id]] i j)
                    (block l depth way (block j columns :up (reduce (fn [nodes copy] (within copy :in nodes)) (block i rows :up kernel) packed))))]
    (if in-block? nodes (block i height :up nodes))))

(defn- useful-tiles
  "The sizes of the tiles for a fold in the loops over i and j, or nil if they are of no use there."
  [target {:keys [destinations]} [_ _ ys [_ {:keys [over dtypes]}] :as eq] i j]
  (when (and (= 1 (count over)) (= (count ys) (count dtypes)) (serves-many? eq i j) (not-any? (set (keys destinations)) ys))
    (tile-sizes target dtypes)))

(defn- tiled
  "The nodes with the first eligible fold of each loop in tiles. Folds sharing the row loop inherit its block height."
  [sizes fresh equations nodes block-height]
  (let [equation (into {} (map (juxt second identity)) equations)
        ;; [loop over j, its fold, what else is in this loop], if the node is that.
        whole (fn [[tag j _ [leaf id] & more]] (when (and (= :for tag) (= :fold leaf)) [j id more]))
        parted (fn [[tag j _ [leaf id] & more] [_ _ _ [_ j* _ step]]] (when (and (= :for tag) (= :start leaf) (nil? more) (= j j*) (= step [:step id])) [j id nil]))]
    (mapcat (fn [[tag i order & nodes :as node]]
              (if (not= :for tag)
                [node]
                (let [[k [j id more] size used]
                      (first (for [k (range (count nodes))
                                   :let [a (nth nodes k) b (nth nodes (inc k) nil) [found used] (if-let [w (whole a)] [w 1] [(when b (parted a b)) 2])
                                         size (when found (sizes (equation (second found)) (first i) (ffirst found) block-height))]
                                   :when size]
                               [k found size used]))
                      again (fn [nodes] (when (seq nodes) (tiled sizes fresh equations [(into [tag i order] nodes)] (or block-height (:height size)))))]
                  (if-not size
                    [(into [tag i order] (tiled sizes fresh equations nodes nil))]
                    (let [before (take k nodes) after (concat (when more [(into [:for j :up] more)]) (drop (+ k used) nodes))
                          [block :as made] (tile size fresh (equation id) i j block-height)
                          around (fn [made] (concat (when (seq before) [(into [tag i order] before)]) made (again after)))]
                      (if block-height (around made) [(into (subvec block 0 3) (around (subvec block 3)))]))))))
            nodes)))

(defn plan
  "The groups of a valid program in the order in which they run, each checked. An equation joins the group of the
  last one whose values it reads, if it can be in a loop of it. The axis inside is one whose elements are next to each other in memory.
  With the facts of a `target` (`raster.compiler.target`), folds that use what they read more than once are in tiles.

  A `choice` is data that says something else for some equations, by their names:
    :folds {e way}  :points, each fold by itself, :rows, a mapped axis inside of the folded ones, or the sizes of its tiles
                    {:rows :columns :depth :height} (`tile-sizes`), with :pack? false if what is read by columns stays where it is
    :apart #{e …}   these join no loops of what they read
  One that cannot be followed is refused. Tiled folds sharing a row block must agree on its height."
  ([program] (plan program nil))
  ([program target] (plan program target nil))
  ([[_ {:keys [destinations sizes] :as facts} body :as program] target choice]
   (let [fail! (fn [e] (throw (ex-info "A choice that cannot be followed" {:reason :choice :at e})))
         kinds (into {} (map (fn [[_ id _ [kind]]] [id kind])) body)
         _ (when-not (or (nil? choice) (map? choice)) (fail! choice))
         {:keys [folds apart]} choice
         _ (when (and (contains? choice :apart) (not (set? apart))) (fail! :apart))
         _ (when (and (contains? choice :folds) (not (map? folds))) (fail! :folds))
         _ (doseq [k (keys choice)] (when-not (#{:folds :apart} k) (fail! k)))
         _ (doseq [e apart] (when-not (kinds e) (fail! e)))
         _ (doseq [[e way] folds]
             (when-not (and (= 'reduce (kinds e))
                            (or (#{:points :rows} way)
                                (and (map? way)
                                     (every? pos-int? (map way [:rows :columns :depth :height]))
                                     (boolean? (get way :pack? true))
                                     (every? #{:rows :columns :depth :height :pack?} (keys way)))))
               (fail! e)))
         followed (volatile! (into #{} (keep (fn [[_ id _ [_ {:keys [axes]}]]] (when (or (= :points (get folds id)) (and (= :rows (get folds id)) (seq axes))) id))) body))
         tiles (fn [[_ id :as eq] i j block-height]
                 (let [way (get folds id)]
                   (cond (map? way) (do (when (and block-height (not= block-height (:height way))) (fail! id))
                                        (vswap! followed conj id)
                                        way)
                         (nil? way) (useful-tiles target facts eq i j))))
         counter (volatile! -1)
         fresh (fn [] (first (remove (set sizes) (repeatedly #(symbol (str "t" (vswap! counter inc)))))))
         made (fn [groups] (into {} (for [[g {:keys [equations]}] (map-indexed vector groups), [_ _ ys] equations, y ys] [y g])))
         groups
         (reduce (fn [groups [_ _ _ [_ attrs] :as eq]]
                   (let [owner (made groups) sources (sort (distinct (keep owner (ir/operands eq)))) g (peek (vec sources))
                         eq* (renamed (into {} (map (fn [[i]] [i (fresh)])) (ir/axes-of attrs)) eq)
                         [joined k] (when (and g (empty? destinations) (not (contains? apart (second eq)))) (fitting folds (groups g) eq*))]
                     (if joined
                       (let [done (set (map first (take k (spine (:tree (groups g))))))]
                         (update groups g (fn [group] (-> group (update :equations conj joined) (update :tree hung k (nodes folds joined done))))))
                       (conj groups {:equations [eq*] :tree (nodes folds eq* #{})}))))
                 [] body)
         groups (mapv (fn [{:keys [equations] :as group}]
                        (let [group (update group :tree #(vec (tiled tiles fresh equations % nil)))]
                          (assoc group :private (privates program group))))
                      groups)]
     (when-let [e (some #(when-not (@followed %) %) (keys folds))] (fail! e))
     (verify! program groups))))

(defn choices
  "The choices with one change to `choice` that give other groups for this program on this target, each as [change choice]. A change is [equation what way]. For tiles it takes
  the sizes of the default or of the choice and changes one of them."
  [[_ facts body :as program] target choice]
  (let [;; What `useful-tiles` says for any two of its axes.
        tiles (fn [[_ _ _ [_ {:keys [axes]}] :as eq]] (first (for [[i] axes [j] axes :when (not= i j) :let [sizes (useful-tiles target facts eq i j)] :when sizes] sizes)))
        near (fn [[_ _ _ [_ {:keys [dtypes]}]] {:keys [rows depth height] :as sizes}]
               (let [;; Whole tiles in a block of rows.
                     whole (fn [sizes] (update sizes :height #(* (:rows sizes) (max 1 (quot % (:rows sizes))))))]
                 (concat (for [r [(dec rows) (inc rows)] :when (pos? r)] [:rows (whole (assoc sizes :rows r))])
                         (for [shape (tile-shapes target (count dtypes) (apply max (map ir/element-bytes dtypes)))] [:shape (whole (merge sizes shape))])
                         (for [d [(quot depth 2) (* 2 depth)] :when (pos? d)] [:depth (assoc sizes :depth d)])
                         (for [h [(quot height 2) (* 2 height)] :when (pos? h)] [:height (whole (assoc sizes :height h))])
                         [[:pack (assoc sizes :pack? (false? (:pack? sizes)))]])))
        now (plan program target choice)
        changes (concat
                 (for [[_ id _ [kind] :as eq] body :when (= 'reduce kind)
                       :let [way (get-in choice [:folds id]) default (tiles eq) sizes (cond (map? way) way (nil? way) default)]
                       [what way*] (concat [[:loops :points] [:loops :rows]] (when default [[:loops default]]) (when sizes (near eq sizes)))]
                   [[id what way*] (assoc-in choice [:folds id] way*)])
                 (for [[_ id] body :let [apart (set (:apart choice))]]
                   [[id :apart (not (apart id))] (assoc choice :apart (if (apart id) (disj apart id) (conj apart id)))]))]
    (second
     (reduce (fn [[seen found] [change choice]]
               (let [groups (try (plan program target choice) (catch clojure.lang.ExceptionInfo e (when-not (:reason (ex-data e)) (throw e))))]
                 (if (or (nil? groups) (seen groups)) [seen found] [(conj seen groups) (conj found [change choice])])))
             [#{now} []] changes))))

;; ================================================================
;; What a tree computes
;; ================================================================

(defn interpret
  "The outputs of a program by its groups, as `ir/interpret` gives them by its equations: the loops in the order of the trees, and the
  values in the room that they have there."
  [[_ {:keys [inputs values]} _ outputs :as program] groups args]
  (let [sizes (ir/bind-arguments program args)
        size #(get sizes % %)
        algebra {:apply (fn [op args dtype] (scalar-op/apply-op op dtype args))}
        run-group
        (fn [env group]
          (let [{:keys [equations tree values places]} (rooms program group)
                equation (into {} (map (juxt second identity)) equations)
                shape (fn [y] (mapv size (:shape (values y))))
                state (volatile! (into env (for [[_ _ ys [kind]] equations, y ys :when (seq (shape y))]
                                             ;; What nobody has written yet is no number.
                                             [y (vec (repeat (reduce * (shape y)) (when (= 'scatter-add kind) (ir/literal (:dtype (values y)) 0))))])))
                offset (fn [y at] (reduce (fn [o [i n]] (+ (* o n) i)) 0 (map vector at (shape y))))
                put! (fn [y at x] (vswap! state (fn [state] (if (seq (shape y)) (assoc-in state [y (offset y at)] x) (assoc state y x)))))
                get! (fn [y at] (cond-> (@state y) (seq (shape y)) (nth (offset y at))))
                there? (fn [y at] (every? true? (map (fn [i n] (< -1 i n)) at (shape y))))
                load! (fn [y at] (if (there? y at) (get! y at) (throw (ex-info "Outside of the array" {:reason :index :value y}))))
                number (fn number [here e]
                         (cond (symbol? e) (get here e (size e))
                               (not (seq? e)) e
                               (= 'at (first e)) (let [x (load! (second e) (mapv (partial number here) (nth e 2)))]
                                                   (if (< (- ir/most-elements) x ir/most-elements) x (throw (ex-info "Not a place" {:reason :index :value (second e)}))))
                               :else (apply ({'+ + '- - '* *} (first e)) (map (partial number here) (rest e)))))
                fetch (fn [here r]
                        (if-not (vector? r) (number here r)
                                (let [[y at outside] r at (mapv (partial number here) at)]
                                  (cond (get-in here [:copies y]) (@(get-in here [:copies y :data]) (map here (get-in here [:copies y :axes])))
                                        (or (there? y at) (nil? outside)) (load! y at)
                                        :else outside))))
                point (fn [[_ _ _ [_ _ reads lambda] :as eq] here carries]
                        (ir/region lambda (ir/parameter-dtypes values eq) (into (vec carries) (map (partial fetch here)) reads) algebra))
                place (fn [here y] (mapv (partial number here) (places y)))
                ;; What is in a copy, by its axes.
                own (fn [here y] (when-let [{:keys [data axes]} (get-in here [:copies y])] [data (map here axes)]))
                fetch! (fn [here y] (if-let [[data at] (own here y)] (@data at) (get! y (place here y))))
                store! (fn [here ys xs] (doseq [[y x] (mapv vector ys xs)]
                                          (if-let [[data at] (own here y)] (vswap! data assoc at x) (put! y (place here y) x))))
                ;; The part of an axis that the blocks around it leave.
                span (fn [here i n] (get-in here [:spans i] [0 (size n)]))
                extents (into {} (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs))) equations)
                points (fn points [[[i n] & more]] (if i (for [v (range (size n)) here (points more)] (assoc here i v)) [{}]))
                run (fn run [here [tag x order & more]]
                      (case tag
                        :for (doseq [:let [[i n] x [lo hi] (span here i n)] v (if (= :up order) (range lo hi) (range (dec hi) (dec lo) -1)), node more]
                               (run (assoc here i v) node))
                        :block (doseq [:let [[b i t] x [lo hi] (span here i (extents i)) starts (range lo hi t)]
                                       v (if (= :up order) starts (reverse starts)), node more]
                                 (run (-> here (assoc b v) (assoc-in [:spans i] [v (min hi (+ v t))])) node))
                        :copy (let [{y :value :keys [axes read]} x data (volatile! {})
                                    each (reduce (fn [heres i] (for [here heres v (apply range (span here i (extents i)))] (assoc here i v))) [here] axes)]
                                (doseq [here each] (vswap! data assoc (map here axes) (if read (fetch here read) (get! y (place here y)))))
                                (run! (partial run (assoc-in here [:copies y] {:data data :axes axes})) more)
                                (when (= :back order) (doseq [here each] (put! y (place here y) (@data (map here axes))))))
                        (let [[_ _ [y :as ys] [_ {:keys [identities over order]}] :as eq] (equation x)
                              k (count identities)
                              initial (mapv #(if (symbol? %) (@state %) %) identities)]
                          (case tag
                            :point (store! here ys (point eq here []))
                            :add (let [at (place here y)]
                                   (when-not (there? y at) (throw (ex-info "Outside of the array" {:reason :index :value y})))
                                   (put! y at (scalar-op/apply-op scalar-op/accumulation (:dtype (values y)) [(get! y at) (first (point eq here []))])))
                            :start (store! here ys initial)
                            :step (store! here ys (point eq here (map #(fetch! here %) ys)))
                            :fold (store! here ys
                                          (reduce (fn [carries more]
                                                    (let [here (merge here more) out (point eq here carries)]
                                                      (store! here (drop k ys) (drop k out))
                                                      (subvec out 0 k)))
                                                  initial (cond-> (points over) (= :right order) reverse)))))))]
            (run! (partial run {}) tree)
            @state))
        env (reduce run-group (zipmap inputs (map #(if (map? %) (:data %) %) args)) groups)]
    (mapv (fn [y] (let [shape (mapv size (:shape (values y)))] (ir/tensor shape (if (seq shape) (env y) [(env y)])))) outputs)))
