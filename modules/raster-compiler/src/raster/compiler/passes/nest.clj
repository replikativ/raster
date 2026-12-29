(ns raster.compiler.passes.nest
  "Which loops the equations of a program run in: a group for equations that share loops, with a tree of loops as
  its order. The backends print the tree.

  A group is {:equations :tree :private}. The equations are those of the program with other names for their axes: a loop has one
  name, which all equations in it use. The nodes of the tree are

    [:for [i n] order node …]  a loop over the axis i, `order` is :up or :down
    [:point e]                 a point of a map: its results
    [:add e]                   a point of a scatter-add
    [:fold e]                  the whole fold of e at a point of its mapped axes, with its carries as numbers of their own
    [:start e] [:step e]       a fold whose carries are in the rows of its results: the initial values, and one step

  With the last two a mapped axis can run inside of a folded one. `:private` {value #{dimension …}} has the values that nobody
  outside of the group reads, with those of their dimensions that are loops around both the writer and all readers. Such a value
  needs no room for them: it is a number, or a row.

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
             (if (= :for tag)
               (leaves more (conj loops [x order]) (conj path i))
               [{:kind tag :id x :loops loops :path (conj path i)}]))
           (range) nodes)))

(defn- together
  "How many loops two leaves are in together."
  [a b]
  (count (take-while true? (map (fn [_ x y] (= x y)) (:loops a) (:path a) (:path b)))))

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

(defn- verify-group!
  "Each point of an equation of the group is computed once, the steps of a fold in their order, and a value is read after it is complete."
  [[_ {:keys [destinations]} body outputs] {:keys [equations tree private]}]
  (let [fail! (fn [reason x] (throw (ex-info "Invalid loops" {:reason reason :at x})))
        source (into {} (map (juxt second identity)) body)
        ids (map second equations)
        leaf (group-by :id (leaves tree))
        writer (into {} (for [[_ id ys] equations, y ys] [y id]))
        axes-in (fn [{:keys [loops]}] (mapv first loops))
        up (fn [{:keys [loops]} axes] (every? (fn [[[i] order]] (or (= :up order) (not-any? #(= i (first %)) axes))) loops))
        ;; The leaf after which the values of an equation are there.
        last-of (fn [id] (peek (vec (leaf id))))]
    (when-not (and (seq ids) (apply distinct? ids)) (fail! :equations ids))
    (when-not (= (set ids) (set (keys leaf))) (fail! :leaves (keys leaf)))
    ;; A name is one loop with one length.
    (let [names (map first (distinct (concat (mapcat (comp (partial map first) :loops) (leaves tree))
                                             (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs)) equations))))]
      (when-not (apply distinct? nil names) (fail! :extent names)))
    (doseq [[_ id _ [kind {:keys [axes over order]}] :as eq] equations
            :let [[a b & more] (leaf id) kinds (mapv :kind (leaf id))]]
      (when-not (and (source id) (= (canonical eq) (canonical (source id)))) (fail! :equation id))
      (when-not (and (apply distinct? nil (axes-in a)) (or (nil? b) (apply distinct? nil (axes-in b)))) (fail! :axes id))
      (when more (fail! :leaves id))
      (case kind
        map (when-not (and (= [:point] kinds) (= (set (axes-in a)) (set axes))) (fail! :points id))
        ;; Additions to one place have an order.
        scatter-add (when-not (and (= [:add] kinds) (= (axes-in a) axes) (up a axes)) (fail! :points id))
        (cond
          (= [:fold] kinds) (when-not (= (set (axes-in a)) (set axes)) (fail! :points id))
          (and (= [:start :step] kinds) (= 'reduce kind))
          (when-not (and (seq axes) (= (set (axes-in a)) (set axes))
                         (= (set (axes-in b)) (set (concat axes over)))
                         (= (vec over) (filterv (set over) (axes-in b)))
                         (every? (fn [[axis way]] (or (not (some #{axis} over)) (= way (if (= :right order) :down :up)))) (:loops b))
                         (before? a b) (every? (set axes) (take (together a b) (axes-in a))))
            (fail! :steps id))
          :else (fail! :leaves id))))
    (doseq [[_ id _ [_ {:keys [identities to]} reads] :as eq] equations
            y (distinct (ir/operands eq)) :when (writer y)
            :let [w (last-of (writer y))
                  [_ _ _ [kind {:keys [axes]}]] (first (filter #(= (writer y) (second %)) equations))]
            l (leaf id)
            :let [shared (axes-in (update l :loops (partial take (together w l))))
                  at (if (= 'scatter-add kind) [] (mapv first axes))]]
      (when-not (before? w l) (fail! :order [id y]))
      ;; In a loop of the writer only the part of this round is there.
      (when-not (and (every? (set (when (not= 'scatter-add kind) axes)) shared)
                     (or (empty? shared)
                         (and (not-any? #{y} (concat (filter symbol? identities) (mapcat ir/tables to) (mapcat ir/tables (mapcat #(if (vector? %) (second %) [%]) reads))))
                              (every? (fn [[_ place]] (every? (fn [[i]] (= i (nth place (.indexOf ^java.util.List at i)))) shared))
                                      (filter #(and (vector? %) (= y (first %))) reads)))))
        (fail! :round [id y])))
    (let [outside (into (set outputs) (comp (remove (comp (set ids) second)) (mapcat ir/operands)) body)]
      (doseq [[y dimensions] private
              :let [[_ id _ [kind {:keys [axes]}]] (first (filter #(= (writer y) (second %)) equations)) w (leaf id)
                    readers (mapcat #(leaf (second %)) (filter #(some #{y} (ir/operands %)) equations))]]
        ;; Between its steps a carry is in memory.
        (when (and (= :start (:kind (first w))) (every? (set dimensions) (range (count axes)))) (fail! :room y))
        (when (or (nil? id) (outside y) (contains? destinations y) (not (#{'map 'reduce} kind))) (fail! :private y))
        (doseq [d dimensions :let [axis (nth axes d nil)] l (concat w readers)]
          (when-not (some #{axis} (take (apply min (count (:loops l)) (map (partial together l) (concat w readers))) (axes-in l))) (fail! :room y)))))))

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
  "The group as a backend needs it, with `:values`, those of the program where a private value has only the dimensions that it needs,
  and `:places` {result index-map}, where a point writes it. The reads of the equations are as many entries shorter."
  [[_ {:keys [values]}] {:keys [equations private] :as group}]
  (let [kept (fn [y xs] (if-let [gone (private y)] (into [] (keep-indexed (fn [d x] (when-not (gone d) x))) xs) xs))
        reduced (fn [r] (if (vector? r) (assoc r 1 (kept (first r) (second r))) r))]
    (assoc group
           :values (reduce (fn [values y] (update-in values [y :shape] (partial kept y))) values (keys private))
           :places (into {} (for [[_ _ ys [kind attrs]] equations
                                  [j y] (map-indexed vector ys)
                                  :let [over? (<= (count (:identities attrs)) j)]]
                              [y (kept y (cond (= 'scatter-add kind) (:to attrs)
                                               over? (mapv first (ir/axes-of attrs))
                                               :else (mapv first (:axes attrs))))]))
           :equations (mapv (fn [[tag id ys [kind attrs reads lambda]]] (list tag id ys (list kind attrs (mapv reduced reads) lambda))) equations))))

;; ================================================================
;; The default for a CPU
;; ================================================================

(defn- strides
  "How many of these reads and writes, as [value index-map], go over an array in steps that are longer than one element when x is the axis inside."
  [x accesses]
  (count (filter (fn [[_ at]]
                   (let [here? (fn [e] (some #{x} (tree-seq sequential? seq e)))
                         form (affine/linear (peek at))]
                     (or (some here? (pop at)) (and (here? (peek at)) (not (#{1 -1} (get form x)))))))
                 (filter (comp seq second) accesses))))

(defn- inside
  "The mapped axis that runs inside of the folded ones, if its elements are next to each other in memory and those of the folded axis are not."
  [[_ _ [y] [kind {:keys [axes over]} reads]]]
  (when (and (= 'reduce kind) (seq axes))
    (let [accesses (filter vector? reads)
          cost (fn [[x]] (strides x (cons [y (mapv first axes)] accesses)))
          best (apply min-key cost (rseq axes))]
      (when (< (cost best) (strides (first (peek over)) accesses)) best))))

(defn- nodes
  "The nodes of an equation that is in the loops of the names `done` already."
  [[_ id _ [kind {:keys [axes over order]}] :as eq] done]
  (let [in (inside eq)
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
  [{:keys [equations tree]} [_ _ _ [kind {:keys [axes identities to]} reads] :as eq]]
  (let [dimensions (into {} (for [[_ _ ys [kind {:keys [axes]}]] equations, y ys] [y (if (= 'scatter-add kind) [] (mapv first axes))]))
        mine (filter #(and (vector? %) (dimensions (first %))) reads)
        extent (into {} axes)
        in (first (inside eq))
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
  "What nobody outside of the group reads, with the dimensions that need no room."
  [[_ {:keys [destinations]} body outputs] {:keys [equations tree]}]
  (let [ids (set (map second equations))
        outside (-> (set outputs) (into (keys destinations)) (into (comp (remove (comp ids second)) (mapcat ir/operands)) body))
        leaf (group-by :id (leaves tree))]
    (into {}
          (for [[_ id ys [kind {:keys [axes]}]] equations :when (#{'map 'reduce} kind)
                y ys :when (not (outside y))
                :let [all (mapcat leaf (cons id (keep (fn [[_ reader _ _ :as eq]] (when (some #{y} (ir/operands eq)) reader)) equations)))
                      k (apply min (map (partial together (first all)) all))
                      shared (set (map (comp first first) (take k (:loops (first all)))))]]
            [y (into #{} (keep-indexed (fn [d [i]] (when (shared i) d))) axes)]))))

(defn plan
  "The groups of a valid program in the order in which they run, each checked. An equation joins the group of the
  last one whose values it reads, if it can be in a loop of it. The axis inside is one whose elements are next to each other in memory."
  [[_ {:keys [destinations sizes]} body :as program]]
  (let [counter (volatile! -1)
        fresh (fn [] (first (remove (set sizes) (repeatedly #(symbol (str "t" (vswap! counter inc)))))))
        made (fn [groups] (into {} (for [[g {:keys [equations]}] (map-indexed vector groups), [_ _ ys] equations, y ys] [y g])))
        groups
        (reduce (fn [groups [_ _ _ [_ attrs] :as eq]]
                  (let [owner (made groups) sources (sort (distinct (keep owner (ir/operands eq)))) g (peek (vec sources))
                        eq* (renamed (into {} (map (fn [[i]] [i (fresh)])) (ir/axes-of attrs)) eq)
                        [joined k] (when (and g (empty? destinations)) (fitting (groups g) eq*))]
                    (if joined
                      (let [done (set (map first (take k (spine (:tree (groups g))))))]
                        (update groups g (fn [group] (-> group (update :equations conj joined) (update :tree hung k (nodes joined done))))))
                      (conj groups {:equations [eq*] :tree (nodes eq* #{})}))))
                [] body)]
    (verify! program (mapv #(assoc % :private (privates program %)) groups))))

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
                                  (if (or (there? y at) (nil? outside)) (load! y at) outside))))
                point (fn [[_ _ _ [_ _ reads lambda] :as eq] here carries]
                        (ir/region lambda (ir/parameter-dtypes values eq) (into (vec carries) (map (partial fetch here)) reads) algebra))
                place (fn [here y] (mapv (partial number here) (places y)))
                store! (fn [here ys xs] (doseq [[y x] (mapv vector ys xs)] (put! y (place here y) x)))
                points (fn points [[[i n] & more]] (if i (for [v (range (size n)) here (points more)] (assoc here i v)) [{}]))
                run (fn run [here [tag x order & more]]
                      (if (= :for tag)
                        (doseq [:let [[i n] x n (size n)] v (if (= :up order) (range n) (range (dec n) -1 -1)), node more] (run (assoc here i v) node))
                        (let [[_ _ [y :as ys] [_ {:keys [identities over order]}] :as eq] (equation x)
                              k (count identities)
                              initial (mapv #(if (symbol? %) (@state %) %) identities)]
                          (case tag
                            :point (store! here ys (point eq here []))
                            :add (let [at (place here y)]
                                   (when-not (there? y at) (throw (ex-info "Outside of the array" {:reason :index :value y})))
                                   (put! y at (scalar-op/apply-op scalar-op/accumulation (:dtype (values y)) [(get! y at) (first (point eq here []))])))
                            :start (store! here ys initial)
                            :step (store! here ys (point eq here (map #(get! % (place here %)) ys)))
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
