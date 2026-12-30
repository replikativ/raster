(ns raster.compiler.passes.schedule
  "The launches that compute an ordered program on a device. Each equation
  becomes one to three launches, as data: what they read and write, how many
  work-items they have, and their arithmetic as regions. Nothing here knows a
  target; `raster.compiler.backend.kernel` writes the source text and
  `interpret` says what the launches compute, in the order they do it.

  A map is one launch of independent work-items. A fold is one too when its
  steps compose: blocks of the domain are reduced side by side, one work-item
  combines the blocks in order from the initial value, and rows that read a
  carry follow in a third launch (`transition` lists the steps that compose).
  Composing steps of an operation that rounds changes the result, so it needs
  the permission `:reassociate` (`permissions`); `max` and a choice between values do not. Any
  other fold runs as it is written, on one work-item, and `:decisions` says why."
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.rewrite :as rewrite]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.fused :as fused]
            [raster.compiler.passes.nest :as nest]))

;; What a step does to one carry x, where everything else in it reads no carry:
;;   :step       (op x a)
;;   :optional   present ? (op x a) : a, with present set to one at every step
;;   :masked     p ? (op x a) : x
;;   :reset      k ? x : v
;;   :segmented  k ? (op x v) : v
;; Each kind is closed under composition. Its state is what one or more
;; consecutive steps do together.

(defn- lambda [params & results] (list 'lambda params (list 'region [] (vec results))))

(defn- laws
  "The state of a transition, how two consecutive states compose, and how a
  state applies to a carry."
  [{:keys [kind op a flag]} dtype]
  (let [one (ir/literal dtype 1) zero (ir/literal dtype 0)]
    (case kind
      :step {:state [a] :compose (lambda '[a b] (list op 'a 'b)) :apply (lambda '[x a] (list op 'x 'a))}
      :optional {:state [a] :compose (lambda '[a b] (list op 'a 'b))
                 :apply (lambda '[x p a] (list 'select 'p (list op 'x 'a) 'a))}
      :present {:state [one] :compose (lambda '[a b] 'b) :apply (lambda '[x a] 'a)}
      :masked {:state [flag a]
               :compose (lambda '[p a q b] (list 'select 'p one 'q)
                                (list 'select 'p (list 'select 'q (list op 'a 'b) 'a) 'b))
               :apply (lambda '[x p a] (list 'select 'p (list op 'x 'a) 'x))}
      :reset {:state [flag a]
              :compose (lambda '[k a l b] (list 'select 'l 'k zero) '(select l a b))
              :apply (lambda '[x k a] '(select k x a))}
      :segmented {:state [flag a]
                  :compose (lambda '[k a l b] (list 'select 'l 'k zero) (list 'select 'l (list op 'a 'b) 'b))
                  :apply (lambda '[x k a] (list 'select 'k (list op 'x 'a) 'a))})))

(defn- atom? [x] (or (symbol? x) (ir/literal? x)))

(defn- analyze
  "Evaluate the step of a fold over names. Returns the :locals that read no
  carry and, for each result, its atom, the transition of one carry, or
  :dependent."
  [values eq]
  (let [[_ _ _ [_ {:keys [identities]} _ [_ params :as f]]] eq
        k (count identities)
        locals (volatile! [])
        names (remove (set params) (map #(symbol (str "e" %)) (range)))
        bind (fn [dtype term]
               (let [x (nth names (count @locals))]
                 (vswap! locals conj (list 'let-value x dtype term)) x))
        law? (fn [op & ks] (every? #(scalar-op/law op %) ks))
        step (fn [op x a dtype]
               ;; x is a transition, a reads no carry.
               (cond (= :same (:kind x)) {:kind :step :carry (:carry x) :op op :a a}
                     (and (= :step (:kind x)) (= op (:op x))) (assoc x :a (bind dtype (list op (:a x) a)))
                     :else :dependent))
        apply-op (fn [op xs dtype]
                   (let [[x y] xs]
                     (cond (every? atom? xs) (bind dtype (apply list op xs))
                           (not (and (= 2 (count xs)) (law? op :associative))) :dependent
                           (and (map? x) (atom? y)) (step op x y dtype)
                           (and (map? y) (atom? x) (law? op :commutative)) (step op y x dtype)
                           :else :dependent)))
        choose (fn [flag yes no dtype]
                 (let [zero (ir/literal dtype 0) one (ir/literal dtype 1)
                       flag! (fn [yes no] (bind dtype (list 'select flag yes no)))
                       kinds (mapv #(if (atom? %) :atom (:kind %)) [yes no])]
                   (cond
                     ;; Check the companion output after all transitions are known.
                     (and (= :same (:kind flag)) (= [:step :atom] kinds)
                          (= (rewrite/exact (:a yes)) (rewrite/exact no)))
                     (assoc yes :kind :optional :presence (:carry flag))
                     (or (map? flag) (some #{:dependent} [flag yes no])) :dependent
                     (= [:atom :atom] kinds) (bind dtype (list 'select flag yes no))
                     (and (every? map? [yes no]) (not= (:carry yes) (:carry no))) :dependent
                     :else
                     (case kinds
                       [:same :same] yes
                       [:same :atom] {:kind :reset :carry (:carry yes) :flag (flag! one zero) :a no}
                       [:atom :same] {:kind :reset :carry (:carry no) :flag (flag! zero one) :a yes}
                       [:step :same] (assoc yes :kind :masked :flag (flag! one zero))
                       [:same :step] (assoc no :kind :masked :flag (flag! zero one))
                       [:step :step] (if (= (:op yes) (:op no)) (assoc yes :a (flag! (:a yes) (:a no))) :dependent)
                       [:step :atom] (assoc yes :kind :segmented :flag (flag! one zero) :a (flag! (:a yes) no))
                       [:atom :step] (assoc no :kind :segmented :flag (flag! zero one) :a (flag! yes (:a no)))
                       :dependent))))
        results (ir/region f (ir/parameter-dtypes values eq)
                           (into (mapv #(hash-map :kind :same :carry %) (range k)) (subvec params k))
                           {:apply apply-op
                            :compare (fn [op xs _] (if (every? atom? xs) (apply list op xs) :dependent))
                            :convert (fn [attrs x] (if (atom? x) (bind (:to attrs) (list 'convert attrs x)) :dependent))
                            :select choose})]
    {:locals @locals :results results :params (subvec params k)}))

(defn- sequential [[_ id results [_ {:keys [order identities dtypes]} reads f] :as eq] reason]
  (let [k (count identities)]
    {:kind :sequential :equation id :extent (ir/line eq) :order order :reads (mapv ir/at-i reads) :region f
     :identities identities :dtypes dtypes :finals (subvec results 0 k) :rows (subvec results k) :reason reason}))

(def permissions
  "What the numbers of a program may differ in from those of the source, if the
  caller allows it:
    :reassociate       a fold may be grouped in another way,
    :contract          a product and the sum that takes it may be rounded once (`raster.compiler.passes.fused`). This is done where the
                       target has it as one instruction, and not in a fold that is grouped,
    :target-functions  a mathematical function may be that of the target."
  #{:reassociate :contract :target-functions})

(def default-permissions
  "Those of a caller who names none. Without `:target-functions` a program is
  declined on a target that has no function with the numbers of the source."
  #{:target-functions})

(defn- check-permissions [xs]
  (when-not (and (set? xs) (every? permissions xs))
    (throw (ex-info "Not a set of permissions" {:reason :permissions :permissions xs :known permissions}))))

(defn- parallel-fold
  "The launches of a fold whose steps compose, or a keyword that says why not."
  [values permitted [_ id results [_ attrs reads f] :as eq]]
  (let [{:keys [order identities dtypes]} attrs
        line (ir/line eq)
        domain (when-not line (select-keys attrs [:axes :over]))
        extent (or line [:segments (mapv second (:axes attrs)) (mapv second (:over attrs))])
        reads (if line (mapv ir/at-i reads) reads)
        k (count identities)
        {:keys [locals params] outs :results} (analyze values eq)
        raw (subvec outs 0 k)
        flags (set (keep :presence raw))
        steps (mapv (fn [j s]
                      (if (and (flags j) (= s (ir/literal (dtypes j) 1)))
                        {:kind :present :carry j} s))
                    (range k) raw)
        rows (subvec results k)
        lawful? (fn [law] (every? #(or (nil? (:op %)) (scalar-op/law (:op %) law)) steps))]
    (cond
      (some (fn [{:keys [carry presence]}]
              (and presence (or (not= :present (:kind (steps presence)))
                                (not= (dtypes carry) (dtypes presence))))) steps) :carry-dependence
      (not-every? true? (map-indexed (fn [j s] (and (map? s) (= j (:carry s)) (not= :same (:kind s)))) steps))
      :carry-dependence
      (not (or (lawful? :exact) (permitted :reassociate))) :order
      :else
      (let [scan? (not-every? atom? (subvec outs k))
            rules (mapv laws steps dtypes)
            slots (vec (for [[j {:keys [state]}] (map-indexed vector rules) s (range (count state))] [:block id j s]))
            starts (if scan? (mapv #(vector :start id %) (range k)) [])
            common (cond-> {:equation id :extent extent :order order :reads [] :rows [] :dtypes dtypes
                    :slots slots :starts starts
                    :carries (mapv (fn [{:keys [state compose apply]} dtype {:keys [presence]}]
                                     (cond-> {:compose compose :apply apply :dtype dtype :width (count state)}
                                       presence (assoc :presence presence)))
                                   rules dtypes steps)}
                     domain (assoc :domain domain))
            element #(list 'lambda params (list 'region locals (into (into [] (mapcat :state) rules) %)))]
        (cond-> [(assoc common :kind :blocks :reads reads :rows (if scan? [] rows)
                        :region (element (if scan? [] (subvec outs k)))
                        ;; Each work-item may reduce its own elements when no step
                        ;; depends on its place. Otherwise the group reduces round by round.
                        :strided? (and (not scan?) (every? #{:step :masked :optional :present} (map :kind steps)) (lawful? :commutative)))
                 (assoc common :kind :combine :identities identities :finals (subvec results 0 k))]
          scan? (conj (assoc common :kind :rows :reads reads :rows rows
                             :region (element []) :step f)))))))

(defn- nest
  "The launch of a whole group, whose units are those of the last node at the top of its tree. `:points` has what one of them
  computes: for each leaf the lengths of its other loops, and `:locals` the values that are one number in each round."
  [[_ {facts :values} :as program] group]
  (let [{:keys [equations tree values] :as group} (nest/rooms program group)
        folded (into {} (map (fn [[_ id _ [_ {:keys [over]}]]] [id over])) equations)
        around (fn around [[tag x _ & more]]
                 (case tag :for (map (partial cons x) (mapcat around more)) (:block :copy) (mapcat around more) :fold [(folded x)] [[]]))
        [top head] (peek tree) [_ axis length] (when (= :block top) head)
        ;; A unit is a round of the outermost loop or one of its blocks.
        [axis units] (case top
                       :block [axis [:parts (some (fn [[i n]] (when (= axis i) n)) (mapcat identity (around (peek tree)))) length]]
                       ;; A copy is made once, for all that is in it.
                       :copy nil
                       (ffirst (around (peek tree))))]
    {:kind :nest :equations (mapv second equations) :extent (or units 1) :source group
     :points (mapv (fn [axes] (into (if (and (= :block top) (some #(= axis (first %)) axes)) [length] []) (comp (remove #(= axis (first %))) (map second)) axes)) (mapcat around tree))
     :locals (into #{} (for [[_ _ ys] equations, y ys :when (and (empty? (:shape (values y))) (seq (:shape (facts y))))] y))}))

(defn- launches [values permitted [_ id results [kind _ reads f] :as eq]]
  (let [extent (ir/line eq)]
    (cond
      (= :none extent) [{:kind :sequential :equation id :extent 1 :order :left :reads reads :region f
                         :identities [] :dtypes [] :finals [] :rows results}]
      (= 'map kind) [{:kind :map :equation id :extent extent :reads (mapv ir/at-i reads) :region f :rows results}]
      :else (let [planned (parallel-fold values permitted eq)]
              (if (keyword? planned) [(sequential eq planned)] planned)))))

(defn- contiguous?
  "Last folded coordinate advances at least one input by a unit stride.
  All other input addresses must be invariant or unit stride as well."
  [axis reads]
  (let [strides (set (for [[_ at] (filter vector? reads)] (nest/access-stride axis at)))]
    (and (strides :unit) (not (strides :other)))))

(defn shared-bytes
  "One cell per state component per lane in a cooperative fold."
  [width carries]
  (*' width (transduce (map (fn [c] (* (:width c) (ir/element-bytes (:dtype c))))) + carries)))

(defn- grouped
  "Use the same state algebra and cut independently on each mapped point."
  [values permitted {:keys [group-width shared-local-memory]} [_ _ _ [kind {:keys [over]} reads] :as eq]]
  (when (and (= 'reduce kind) (permitted :reassociate) (seq over)
             (not (ir/checks-index? eq)) (contiguous? (first (peek over)) reads))
    (let [plan (parallel-fold values permitted eq)]
      (when (and (vector? plan)
                 (or (not (and group-width shared-local-memory))
                     (<= (shared-bytes group-width (:carries (first plan))) shared-local-memory)))
        plan))))

(defn units
  "How many units a launch of this `:extent` has: a dimension, [:parts dimension t] for blocks, or [:grid d …] for a mapped domain, or [:strips width d …] with its last axis padded to a group.
  [:segments axes over] yields the numbers of points and steps separately."
  [size extent]
  (if (vector? extent)
    (case (first extent)
      :segments (let [[_ axes over] extent
                      segments (reduce *' (map size axes))
                      n (if (zero? segments) 0 (reduce *' (map size over)))]
                  (when (>= segments ir/most-elements)
                    (throw (ex-info "Reduction domain too large" {:reason :size :segments segments :n n})))
                  {:segments segments :n n})
      :grid (reduce *' (map size (rest extent)))
      :strips (let [[_ width & dims] extent
                    n (size (last dims))
                    padded (*' width (quot (+' n (dec width)) width))]
                (reduce *' padded (map size (butlast dims))))
      :parts (let [[_ n t] extent] (quot (+ (size n) (dec t)) t)))
    (size extent)))

(defn- grid-launch
  "One work-item per point of a complete mapped domain. Retain the
  checked leaf, including the entire ordered fold inside that point."
  [{:keys [source] :as launch}]
  (if-not source
    launch
    (let [{:keys [equations tree]} source
          [[_ id _ [kind {:keys [axes over]}]] & others] equations
          leaf [(if (= 'map kind) :point :fold) id]
          expected (reduce (fn [body axis] [:for axis :up body]) leaf (reverse axes))]
      (when (or others (not (#{'map 'scan 'reduce} kind))
                (not= tree [expected]))
        (throw (ex-info "No independent mapped prefix" {:declined :nest :equations (:equations launch)})))
      (assoc launch :kind :grid :extent (into [:grid] (map second axes))
             :grid {:axes axes :leaf leaf} :points [(mapv second over)]))))

(defn schedule
  "The device schedule of a valid program, or a decline as data. `permitted` is a
  set of `permissions`. The options:
    :target  facts of the machine (`raster.compiler.target`), nil for none,
    :grid?   require independent mapped points, allowing grouped folds when apart,
    :tiles   reserve these grids for ordered tiling,
    :choice  what the loops of some equations are instead of the default (`nest/plan`),
    :loops   a function of the program and its groups (`nest/plan`), which gives the groups to use. `nest/verify!` refuses them
             if they compute something else.
  Returns {:program :permissions :target :groups :launches :values :decisions}, the program and its groups as they are computed.
  Launches read and write names of `:values`: the values of the program and
  the temporaries, each {:dtype :elements}. `:elements` is a vector of dimensions
  or [:blocks extent] (`blocks`). A launch `:nest` is a group of whole equations with its loops, its `:source`
  (`raster.compiler.passes.nest`), and other equations have launches of their own. `:decisions` has the kinds
  of the launches of each equation, and the reason of a sequential fold:
  `:order` when it lacks the permission, `:carry-dependence` when its steps
  do not compose. `:fused` is the number of sums that took a product, and `:program` has them so."
  ([program permitted] (schedule program permitted nil))
  ([program permitted {:keys [target choice loops grid? tiles]}]
   (check-permissions permitted)
   (let [[tag {:keys [values] :as facts} body outputs :as program] (ir/validate! program)]
     (try
       (let [segments? (and grid? (not loops) (empty? (:destinations facts)))
             own (into {} (for [[_ id :as eq] body
                                :let [plan (if (ir/line eq)
                                             (launches values permitted eq)
                                             (when (and segments? (contains? (:apart choice) id)
                                                        (not (contains? tiles id)))
                                               (grouped values permitted target eq)))]
                                :when plan] [id plan]))
             ;; A fold in groups keeps its steps: its states are combined by the sum that a fused step would hide.
             contracted (into {} (for [[_ id :as eq] (when (and (permitted :contract) (:fused? target)) body)
                                       :when (not-any? (comp #{:blocks} :kind) (own id))
                                       :let [[eq n] (fused/contract values eq)] :when (pos? n)]
                                   [id [eq n]]))
             program (if (seq contracted) (ir/validate! (list tag facts (mapv (fn [[_ id :as eq]] (first (contracted id [eq]))) body) outputs)) program)
             ;; Why a fold is in order follows from the source.
             own (into own (for [[id [eq]] contracted :when (ir/line eq) :let [[{:keys [reason]}] (own id)]]
                             [id (mapv #(cond-> % reason (assoc :reason reason)) (launches values permitted eq))]))
             groups (nest/plan program target choice)
             given (if loops (nest/verify! program (vec (loops program groups))) groups)
             ;; A guarded reduction has two possible paths in one module.
             ;; They share an extent. Binding the shape selects one path.
             plans (fn [group [_ id]]
                     (let [[{:keys [domain extent]} :as plan] (own id)]
                       (if domain
                         (let [ordered (grid-launch (nest program group))]
                           ;; A private final (for example a presence flag) is
                           ;; live within the fold but has no array to store.
                           (conj (mapv #(assoc % :locals (:locals ordered)) plan)
                                 (assoc ordered :extent extent)))
                         plan)))
             each (into [] (mapcat (fn [{:keys [equations] :as group}]
                                     (if (and (every? (comp own second) equations) (some #{group} groups))
                                       (map (partial plans group) equations)
                                       [[(cond-> (nest program group) grid? grid-launch)]])))
                        given)
             shapes (into {} (comp cat (filter :source) (mapcat (fn [{{:keys [equations values]} :source}] (for [[_ _ ys] equations, y ys] [y (:shape (values y))])))) each)
             temporaries (for [{:keys [slots starts extent dtypes]} (apply concat each) [_ _ j :as x] (concat slots starts)]
                           [x {:dtype (dtypes j) :elements [:blocks extent]}])]
         {:program program :permissions permitted :target target :groups given
          :launches (into [] cat each)
          :values (into (into {} (map (fn [[id {:keys [dtype shape]}]] [id {:dtype dtype :elements (shapes id shape)}])) values)
                        temporaries)
          :decisions (vec (for [[l :as ls] each, id (or (:equations l) [(:equation l)]) :let [[_ n] (contracted id)]]
                            (cond-> {:equation id :launches (mapv :kind ls)} (:reason l) (assoc :reason (:reason l)) n (assoc :fused n))))})
       (catch clojure.lang.ExceptionInfo e
         (if (:declined (ex-data e)) (ex-data e) (throw e)))))))

(defn- shared-ports
  "The group stays in one row. It may copy a read once per folded position
  when that read cannot depend on the column. No destinations may alias it."
  [{{:keys [axes]} :grid {:keys [equations values]} :source}]
  (let [[_ id _ [op {:keys [over]} reads]] (first equations)
        column (first (peek axes))
        folded (ffirst over)
        ;; Port identity is significant. Two equal Clojure reads may
        ;; specify opposite signs of zero at a boundary.
        ports (vec (for [[port r] (map-indexed vector reads) :when (vector? r)
                         :let [names (set (mapcat ir/index-names (second r)))]
                         :when (and (names folded) (not (names column)))]
                     port))]
    (when (and (#{'reduce 'scan} op) column (= 1 (count over)) (seq ports))
      {:ports ports :bytes-per-step (transduce (map #(ir/element-bytes (ir/read-dtype values (reads %)))) + ports)})))

(defn tile-options
  "For each eligible untiled grid, the shared bytes per step of a tile."
  [{:keys [program launches]}]
  (when-not (seq (:destinations (second program)))
    (into {} (for [{:keys [grid equations] :as l} launches
                   :when (and grid (nil? (:tile grid)) (= :grid (first (:extent l))))
                   :let [option (shared-ports l)] :when option]
               [(first equations) (:bytes-per-step option)]))))

(defn- share-reads [depth launch]
  (let [{:keys [ports bytes-per-step]} (shared-ports launch)]
    (when-not (and (pos-int? depth) (< depth ir/most-elements) ports)
      (throw (ex-info "No shareable fold read" {:declined :tile :equation (first (:equations launch)) :depth depth})))
    (assoc-in launch [:grid :tile] {:depth depth :ports ports :bytes (*' depth bytes-per-step)})))

(defn device
  "Separate the residual equations after fusion. One-dimensional cooperative
  folds retain their partition. Optional tiles map residual equation ids to
  a number of ordered steps whose invariant reads the group copies together."
  ([program permissions target map-width] (device program permissions target map-width {}))
  ([program permissions target map-width tiles]
   (let [[_ {:keys [destinations]} body] (ir/validate! program)
         choice {:apart (set (map second body))
                 :folds (into {} (for [[_ id _ [kind]] body :when (= 'reduce kind)] [id :points]))}
         planned (schedule program permissions {:target target :choice choice :grid? true :tiles (when (map? tiles) tiles)})
         grids (into #{} (keep #(when (:grid %) (first (:equations %)))) (:launches planned))]
     (cond
       (:declined planned) planned
       (not (pos-int? map-width)) {:declined :width :width map-width}
       (not (and (map? tiles) (every? grids (keys tiles)))) {:declined :tile :tiles tiles}
       (and (seq tiles) (seq destinations)) {:declined :tile :rule :destination}
       :else
       (try
         (let [launches (mapv (fn [{[id] :equations :as l}]
                                (if (contains? tiles id) (share-reads (tiles id) l) l))
                              (:launches planned))]
           (assoc planned :map-width map-width :launches launches :tiles tiles))
         (catch clojure.lang.ExceptionInfo e
           (if (:declined (ex-data e)) (ex-data e) (throw e))))))))

(def default-cut
  "The cut (`blocks`) of a program whose caller names none, on every target."
  {:width 256 :limit 256 :rounds 16})

(defn check-cut
  "The cut, if its numbers are ones of `blocks`."
  [{:keys [width limit rounds] :or {rounds 1} :as cut}]
  (when-not (every? pos-int? [width limit rounds])
    (throw (ex-info "A cut has positive integers as :width, :limit and :rounds" {:reason :cut :cut cut})))
  cut)

(defn blocks
  "How a domain of n elements is cut for groups of `width` work-items, at most
  `limit` groups, each of at least `rounds` rounds as long as there are
  elements (default 1). A group takes `:block` elements in `:chunk` rounds of one
  element per work-item, so a round reads neighbouring elements."
  [n {:keys [width limit rounds] :or {rounds 1}}]
  (let [up (fn [a b] (cond-> (quot a b) (pos? (rem a b)) inc))
        chunk (max rounds (up n (* width limit)))
        block (* width chunk)]
    {:chunk chunk :block block :blocks (up n block)}))

(defn partition-for
  "Bind a launch to a shape. A short fold uses the original ordered grid.
  A longer one uses blocks if the temporary columns are addressable.
  The choice depends only on the reduction cut, never on independent width.
  Return nil for the inactive path, including its temporary storage."
  [kind units cut]
  (if-not (map? units)
    {:n units :segments 1}
    (let [{:keys [n segments]} units
          grouped? (and (< (:width cut) n ir/most-elements)
                        (< (*' segments (:blocks (blocks n cut))) ir/most-elements))]
      (if (= kind :grid)
        (when-not grouped? {:n segments :segments 1})
        (when grouped? units)))))

;; What the launches compute, as the emitted kernels do it.

(defn- evaluate [algebra f dtype args] (ir/region f (vec (repeat (count args) dtype)) args algebra))

(defn per-carry
  "Apply `f` to each carry and its part of each state."
  [carries f & states]
  (loop [[{:keys [width] :as c} & more] carries, states states, out []]
    (if c
      (recur more (map #(drop width %) states) (into out (apply f c (map #(take width %) states))))
      out)))

(defn apply-carries
  "Apply a composed state to the incoming tuple simultaneously. An optional
  accumulator consults the incoming presence flag, including on a scan prefix."
  [carries evaluate xs state]
  (per-carry (mapv #(assoc %1 :x %2) carries xs)
             (fn [{:keys [x presence] :as c} a]
               (evaluate c (into (cond-> [x] presence (conj (nth xs presence))) a)))
             state))

(defn- run
  "The values with the results of one launch. `cut` is the `:width` and `:limit`."
  [values algebra cut size env
   {:keys [kind extent order reads region step rows finals identities dtypes slots starts carries strided? fetch]}]
  (let [n (size extent)
        {:keys [block] groups :blocks} (blocks n cut)
        types (mapv (partial ir/read-dtype values) reads)
        at (fn [p] (let [i (if (= :right order) (- n 1 p) p)]
                     (if fetch (fetch i)
                         (mapv (fn [r] (cond (ir/element? r) (nth (env (first r)) i) (ir/rank-zero? r) (env (first r)) :else i)) reads))))
        compose (fn [a b] (per-carry carries (fn [c a b] (evaluate algebra (:compose c) (:dtype c) (into (vec a) b))) a b))
        applied (partial apply-carries carries (fn [c args] (evaluate algebra (:apply c) (:dtype c) args)))
        put (fn [env names columns] (into env (map vector names columns)))
        ordered #(if (= :right order) (vec (rseq (vec %))) (vec %))
        columns (fn [names rows] (map (fn [j] (ordered (map #(nth % j) rows))) (range (count names))))
        initial (mapv #(if (symbol? %) (env %) %) identities)
        k (count slots)
        element #(ir/region region types (at %) algebra)
        ;; The elements of group g by round.
        rounds (fn [g] (partition-all (:width cut) (range (* g block) (min n (* (inc g) block)))))
        tree (fn [xs]
               (loop [xs (vec xs) d 1]
                 (if (< d (count xs))
                   (recur (reduce (fn [xs t] (assoc xs t (compose (xs t) (xs (+ t d))))) xs (range 0 (- (count xs) d) (* 2 d)))
                          (* 2 d))
                   (first xs))))
        prefixes (fn [xs]
                   (loop [xs (vec xs) d 1]
                     (if (< d (count xs))
                       (recur (vec (map-indexed (fn [t x] (if (< t d) x (compose (xs (- t d)) x))) xs)) (* 2 d))
                       xs)))]
    (case kind
      :map (put env rows (columns rows (mapv element (range n))))
      :sequential
      (let [k (count finals)
            types (into (vec dtypes) types)
            [final out] (reduce (fn [[carry out] p]
                                  (let [y (ir/region region types (into carry (at p)) algebra)]
                                    [(subvec y 0 k) (conj out (subvec y k))]))
                                [initial []] (range n))
            env (put env finals final)]
        (if (seq (:shape (values (first rows))))
          (put env rows (columns rows out))
          (put env rows (first out))))
      :blocks
      (let [results (mapv (fn [g]
                            (let [outs (map #(map element %) (rounds g))
                                  states (map (fn [round] (map #(subvec % 0 k) round)) outs)]
                              {:state (if strided?
                                        (tree (for [t (range (count (first states)))] (reduce compose (keep #(nth % t nil) states))))
                                        (reduce compose (map tree states)))
                               :rows (map #(subvec % k) (apply concat outs))}))
                          (range groups))]
        (-> env
            (put slots (map (fn [s] (mapv #(nth (:state %) s) results)) (range k)))
            (put rows (columns rows (mapcat :rows results)))))
      :combine
      (let [xs (reductions applied initial (map (fn [g] (mapv #(nth (env %) g) slots)) (range groups)))]
        (-> env (put finals (last xs))
            (put starts (map (fn [j] (mapv #(nth % j) (butlast xs))) (range (count starts))))))
      :rows
      (let [types (into (vec dtypes) types)
            group (fn [g]
                    (second
                     (reduce (fn [[start out] round]
                               (let [states (prefixes (map #(subvec (element %) 0 k) round))
                                     carry #(if (zero? %) start (applied start (states (dec %))))]
                                 [(carry (count round))
                                  (into out (map-indexed (fn [t p] (subvec (ir/region step types (into (carry t) (at p)) algebra)
                                                                           (count dtypes))) round))]))
                             [(mapv #(nth (env %) g) starts) []] (rounds g))))]
        (put env rows (columns rows (mapcat group (range groups))))))))

(defn- run-segments
  "The same block tree within each point. Keep the interpreter's partial
  columns indexed by point until the matching combine reads them."
  [values algebra cut env [_ _ _ [_ {:keys [axes over]}] :as eq]
   {:keys [kind slots finals] :as launch}]
  (let [points (ir/points axes)
        steps (when (and (seq points) (= kind :blocks)) (vec (ir/points over)))
        fetch (when steps (ir/operands-at values env eq))
        n (if (seq points) (reduce *' (map second over)) 0)
        results (mapv (fn [j point]
                        (let [env (if fetch env (reduce #(assoc %1 %2 (nth (env %2) j)) env slots))]
                          (run values algebra cut identity env
                               (assoc launch :extent n :fetch (when fetch #(fetch (into point (steps %))))))))
                      (range) points)]
    (reduce (fn [env x]
              (let [xs (mapv #(get % x) results)]
                (assoc env x (if (= kind :blocks) xs (ir/tensor (:shape (values x)) xs)))))
            env (if (= kind :blocks) slots finals))))

(defn interpret
  "Run the schedule on interpreter arguments (`ir/interpret`): the same launches,
  blocks and order of composition as the kernels. `cut` has the group `:width`
  and the `:limit` of groups."
  [{:keys [program launches]} args cut algebra]
  (let [[_ {:keys [inputs values]} _ outputs] program
        sizes (ir/bind-arguments program args)
        size #(get sizes % %)
        algebra (or algebra {:apply (fn [op args dtype] (scalar-op/apply-op op dtype args))})
        [_ {bound :values} equations] (if (seq sizes) (ir/bind-sizes program sizes) program)
        source (into {} (map (juxt second identity)) equations)
        env (reduce (fn [env {:keys [kind equations] :as launch}]
                      (cond
                        (not (partition-for kind (units size (:extent launch)) cut)) env
                        (:domain launch) (run-segments bound algebra cut env (source (:equation launch)) launch)
                        (#{:nest :grid} kind) (reduce (fn [env id] (ir/execute algebra bound env (source id))) env equations)
                        :else (run values algebra cut size env launch)))
                    (zipmap inputs args) launches)]
    (mapv env outputs)))
