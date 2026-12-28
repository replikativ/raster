(ns raster.compiler.core.typed-forms
  "Raster's array forms, folds and `ftm` in a typed program. They stay, and
  bind names of known types. The carrier of a form's elements is recorded
  under `::element`, nil for one that has none."
  (:require [raster.compiler.core.literal-rule :as rule :refer [carrier? held-carrier element-of]]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.typed-carries :as carries]
            [raster.compiler.core.typed-expansion :as expansion]
            [raster.compiler.core.typed-nodes :as nodes :refer [check kind kind-type note! refused? type-of typed]]
            [raster.compiler.core.types :as types]
            [raster.compiler.ir.form :as form]))

(defn- index
  "The type of an index."
  [opts]
  (nodes/tag-type 'long opts))

(defn- outer
  "The node with the parts around its scopes checked."
  [node opts]
  (update node :outer (partial mapv #(check % opts))))

(defn- named-type
  "The type of what a lexical name of the source is bound to."
  [name {:keys [env]} opts]
  (or (nodes/lookup (expansion/local name env) opts) (nodes/unknown-type :symbol)))

(defn- cast-tag
  "What `macroexpand/cast-tag` says of the cast at `node`."
  [{:keys [form env]}]
  (mex/cast-tag form *ns* (:locals env)))

(defn- checked-scope
  "The scope i of `node` where its names have `types`. `check-body` checks a
  body, given with its place and the options."
  [node i types check-body opts]
  (let [{:keys [params bodies] :as scope} (expansion/scope node i opts)
        opts (nodes/with-names opts (map :name params) types)
        bodies (into [] (map-indexed #(check-body %1 %2 opts)) bodies)]
    (typed (assoc scope :params (mapv typed params types) :bodies bodies)
           (if (seq bodies) (type-of (peek bodies)) (nodes/tag-type 'void opts)))))

(defn- check-body [_ body opts] (check body opts))

(defn- element-types
  "The types of the names of `arrays` where each stands for one element. A
  computing form reads a narrow element as a `long`."
  [arrays compute? node opts]
  (mapv (fn [s]
          (let [t (named-type s node opts)
                {:keys [tag open] :as k} (nodes/kind-of t opts)
                element (or (when (and tag compute?) (types/array-tag->compute-cast tag)) (element-of k))]
            (if open t (kind-type (rule/tag-kind element) opts))))
        arrays))

(defn- array-type
  "The type of the array that is made for elements of kind k."
  [{:keys [open] :as k} opts]
  (let [c (held-carrier k)]
    (cond open (nodes/waiting open)
          c (kind-type {:tag (types/primitive->array-tag c)} opts)
          :else (nodes/unknown-type :map-body))))

;; ================================================================
;; Maps
;; ================================================================

(defn- allocated
  "`node`, a map that allocates its result, whose elements have the carrier of
  the body in its one scope. `array-type` gives the type of the result from their kind."
  [{[{[body] :bodies}] :scopes :as node} array-type opts]
  (let [k (kind body opts)
        made (fn [body k opts]
               (assoc (typed (assoc-in node [:scopes 0 :bodies 0] body)
                             (if (refused? body) nodes/refused (array-type k opts)))
                      ::element (held-carrier k)))]
    (cond-> (made body k opts)
      (:lit k) (assoc ::nodes/with-element (fn [c opts] (made (nodes/at body c opts) {:tag c} opts))))))

(defn- stored
  "`node` as the value that `form` writes to elements of an array of kind
  `array`. A store does not convert: a literal value takes the element type
  and a typed one has to have it. With a `cast` in the form its result is
  what is stored."
  [form array cast node opts]
  (let [element (element-of array)
        k (kind node opts)
        c (or cast (:tag k))]
    (cond (and (nil? cast) (:lit k) (carrier? element)) (nodes/at node element opts)
          (and (nil? cast) (:lit k) (:unknown array)) (do (note! opts :beside-unknown form (first form) [array k]) node)
          (and (carrier? element) (carrier? c) (not= element c)) (nodes/conflict node form [array {:tag c}] opts)
          :else node)))

(defmulti ^:private check-form
  "The checked node of a kept form."
  (fn [node _opts] (:kept node)))

(defmethod check-form 'raster.core/broadcast [node opts]
  (let [[arrays] (:binders node)
        types (element-types arrays true node opts)]
    (allocated (assoc (outer node opts) :scopes [(checked-scope node 0 types check-body opts)]) array-type opts)))

(defmethod check-form 'raster.par/map [{:keys [form] :as node} opts]
  (let [{[_ like] :outer :as node} (outer node opts)
        node (allocated (assoc node :scopes [(checked-scope node 0 [(index opts)] check-body opts)]) array-type opts)
        array (when like (kind like opts))]
    (cond (nil? like) node
          (element-of array) (nodes/declared node form (:tag array) opts)
          (:open array) (typed node (nodes/waiting (:open array)))
          :else (do (when (::nodes/with-element node)
                      (note! opts :beside-unknown form (first form) [array (kind node opts)]))
                    (typed (assoc (dissoc node ::nodes/with-element) ::element nil) (nodes/unknown-type :like))))))

(defmethod check-form 'raster.tensor/tabulate [node opts]
  (let [{extents :outer :as node} (outer node opts)
        rank (count extents)
        tensor-type (fn [k opts]
                      (let [c (held-carrier k)]
                        (if (or (= 1 rank) (nil? c)) (array-type k opts) (nodes/tag-type (types/annotation->tag (list 'Tensor c rank) nil) opts))))]
    (allocated (assoc node :scopes [(checked-scope node 0 (repeat rank (index opts)) check-body opts)]) tensor-type opts)))

(defn- check-indexed
  "A `raster.par` form whose bodies see one index. Its value is its first
  array where `form-info` says so."
  [{:keys [kept form] :as node} opts]
  (let [{arrays :outer :as node} (outer node opts)
        cast (case kept
               raster.par/stencil! (cast-tag (nth arrays 4))
               (raster.par/map! raster.par/map2! raster.par/pmap) (cast-tag (peek arrays))
               nil)
        body (fn [i body opts]
               (cond->> (check body opts)
                 (not ('#{raster.par/map-void! raster.par/pmap} kept))
                 (#(stored form (kind (nth arrays i) opts) cast % opts))))
        scopes (mapv (fn [i]
                       (let [n (count (:params (expansion/scope node i opts)))]
                         (checked-scope node i (repeat n (index opts)) body opts)))
                     (range (count (:scopes node))))
        written (mapcat :bodies scopes)
        first-array (when (seq arrays) (type-of (first arrays)))
        allocates? (= 'raster.par/pmap kept)
        c (cond (symbol? cast) cast
                allocates? 'double
                first-array (element-of (nodes/kind-of first-array opts)))]
    (cond-> (typed (assoc node :scopes scopes)
                   (cond (some refused? written) nodes/refused
                         allocates? (kind-type {:tag (types/array-elem->tag c)} opts)
                         (= 0 (:return-type-arg (form/form-info (cons kept (rest form))))) first-array
                         :else (nodes/unknown-type :array-form)))
      (= 1 (count written)) (assoc ::element (when-not (= 'raster.par/map-void! kept) (held-carrier {:tag c}))))))

(doseq [op '[map! pmap map2! map-void! stencil! butterfly! scatter! gather rng-fill! active-ids! reduce-by-key]]
  (defmethod check-form (symbol "raster.par" (name op)) [node opts] (check-indexed node opts)))

(defmethod check-form 'raster.core/stencil! [{:keys [form] :as node} opts]
  (let [output (first (second form))
        t (named-type output node opts)
        array (nodes/kind-of t opts)
        body (fn [_ body opts] (stored form array nil (check body opts) opts))
        scope (checked-scope node 0 [(index opts)] body opts)]
    (typed (assoc (outer node opts) :scopes [scope]
                  ::element (held-carrier {:tag (element-of array)}))
           (if (refused? scope) nodes/refused t))))

(defmethod check-form 'raster.par/atomic-add! [{:keys [form] :as node} opts]
  (let [{[target _ value] :outer :as node} (outer node opts)
        array (kind target opts)]
    ;; The form casts a typed value to the element type itself.
    (typed (cond-> node (:lit (kind value opts)) (assoc-in [:outer 2] (stored form array nil value opts)))
           (nodes/call-type (kind-type (rule/tag-kind (element-of array)) opts) [target] opts))))

(defmethod check-form 'raster.par/collect! [{:keys [form] :as node} opts]
  (let [{[counter & pairs] :outer :as node} (outer node opts)
        written (mapcat (fn [[array value]] [array (stored form (kind array opts) nil value opts)]) (partition 2 pairs))]
    (typed (assoc node :outer (into [counter] written)) (nodes/unknown-type :array-form))))

;; ================================================================
;; Folds
;; ================================================================

(defn- check-fold
  "The node of a form that folds its one body. The first name of the scope is
  the carry, `types` are those of the others, and the outer part at `at` is
  the initial value. The node has the type of the carry."
  [node at types opts]
  (let [{:keys [params bodies] :as scope} (expansion/scope node 0 opts)
        node (outer node opts)
        {:keys [seed body refused?] t :type}
        (carries/settle-fold node (get-in node [:outer at]) (map :name params) types (first bodies) opts)]
    (typed (-> node
               (assoc-in [:outer at] seed)
               (assoc :scopes [(typed (assoc scope :params (mapv typed params (cons t types)) :bodies [body]) t)]))
           (if refused? nodes/refused t))))

(defn- check-array-fold [{[[_ & arrays]] :binders :as node} compute? opts]
  (check-fold node 0 (element-types arrays compute? node opts) opts))

(defmethod check-form 'raster.core/reduce! [node opts] (check-array-fold node true opts))

(defmethod check-form 'raster.core/scan [node opts]
  (let [node (check-array-fold node false opts)
        k (kind node opts)]
    (assoc (cond-> node (not (refused? node)) (typed (array-type k opts))) ::element (held-carrier k))))

(defmethod check-form 'raster.par/reduce [node opts] (check-fold node 0 [(index opts)] opts))

(defmethod check-form 'raster.tensor/fold [node opts]
  (check-fold node 0 (repeat (dec (count (:outer node))) (index opts)) opts))

(defn- check-scan [{:keys [form] :as node} opts]
  (let [{[target :as parts] :outer :as node} (check-fold node 1 [(index opts)] opts)
        array (kind target opts)
        cast (cast-tag (peek parts))
        c (case cast nil (:tag (kind node opts)) :function (element-of array) cast)
        slot (stored form array cast (typed node (nodes/held (type-of node) opts)) opts)]
    (assoc (typed node (if (refused? slot) nodes/refused (type-of target))) ::element (held-carrier {:tag c}))))

(doseq [op '[scan scan-exclusive]]
  (defmethod check-form (symbol "raster.par" (name op)) [node opts] (check-scan node opts)))

(defn- accumulator-type
  "The type an accumulator's declared `dtype` names. `:element` is that of the
  elements of an array of type `output`."
  [dtype output opts]
  (let [{:keys [open] :as k} (when (= :element dtype) (nodes/kind-of output opts))
        c (if k (element-of k) (symbol (name dtype)))]
    (cond (carrier? c) (kind-type {:tag c} opts) open output :else (nodes/unknown-type :dtype))))

(defn- region-body
  "Checks the region of a fold, whose results are the next accumulators of
  `types`."
  [types]
  (fn [_ body opts]
    (let [{{:keys [ret]} :body :as region} (check body opts)
          items (mapv #(nodes/as-part %1 %2 opts) (:items ret) types)]
      (assoc-in region [:body :ret] (assoc ret :items items)))))

(defmethod check-form 'raster.par/product-reduce! [{:keys [form] :as node} opts]
  (let [[_ outputs components] form
        types (mapv (fn [[_ _ dtype] output] (accumulator-type dtype (some-> output (named-type node opts)) opts)) components outputs)
        n (count types)
        indices (repeat (- (count (first (:binders node))) n) (index opts))
        node (outer node opts)
        [seeds bounds] (split-at n (:outer node))]
    (typed (assoc node
                  :outer (into (mapv #(nodes/as-part %1 %2 opts) seeds types) bounds)
                  :scopes [(checked-scope node 0 (concat indices types) (region-body types) opts)
                           (checked-scope node 1 (concat indices (mapcat #(repeat 2 %) types)) (region-body types) opts)])
           (nodes/tag-type 'void opts))))

(defmethod check-form 'raster.par/segmented-fold-map! [{:keys [form] :as node} opts]
  (let [[_ [output] segments _ _ folds] form
        types (mapv (fn [[_ _ dtype]] (accumulator-type dtype (named-type output node opts) opts)) folds)
        n (count types)
        node (outer node opts)
        [seeds bounds] (split-at n (:outer node))
        names (into (vec (repeat (inc (count segments)) (index opts))) types)
        step (fn [i] (fn [_ body opts] (nodes/as-part (check body opts) (nth types i) opts)))
        scope (fn [i]
                ;; Each fold has a scope for its extent and one, with its accumulator, for its step.
                (let [fold (quot i 2) step? (odd? i)
                      seen (+ (count segments) 1 fold (if step? 1 0))]
                  (checked-scope node i (take seen names) (if step? (step fold) check-body) opts)))]
    (typed (assoc node
                  :outer (into (mapv #(nodes/as-part %1 %2 opts) seeds types) bounds)
                  :scopes (mapv scope (range (inc (* 2 n)))))
           (nodes/tag-type 'void opts))))

(defn- summand
  "`node` as the value that a contraction adds to an accumulator of type t, or
  stores. A literal value takes that type. A typed one is converted by the form,
  to a wider carrier or to a `declared?` one."
  [node t declared? form opts]
  (let [c (:tag (nodes/kind-of t opts))
        {:keys [lit tag] :as k} (kind node opts)]
    (cond (and lit (carrier? c)) (nodes/at node c opts)
          (and (not declared?) (carrier? c) (carrier? tag) (< (rule/rank c) (rule/rank tag)))
          (nodes/conflict node form [{:tag c} k] opts)
          :else node)))

(defn- with-neutral
  "The contraction `node` with the zero its accumulator of type t starts from,
  where its form leaves out one that is no `double`."
  [node t opts]
  (let [{:keys [tag]} (nodes/kind-of t opts)
        zero (cond (= 'float tag) (list 'clojure.core/float 0.0) (carrier? tag) (when (not= 'double tag) 0))]
    (cond-> node
      zero (update :rebuild (fn [rebuild]
                              (fn [bodies outer]
                                (let [form (rebuild bodies outer)]
                                  (with-meta (concat form [:init zero]) (meta form)))))))))

(defmethod check-form 'raster.par/contract [{:keys [form] :as node} opts]
  (let [[_ _ free contracted _ & {:keys [stages acc-dtype epilogue] :as options}] form
        {[target & bounds] :outer :as node} (outer node opts)
        output (type-of target)
        axes (repeat (index opts))
        ;; The accumulator of each stage, from the outer one inwards.
        declared? (boolean (or (seq stages) acc-dtype))
        types (mapv #(accumulator-type % output opts) (if (seq stages) (map :dtype stages) [(or acc-dtype :element)]))
        element (accumulator-type :element output opts)
        at (fn [t declared?] (fn [_ body opts] (summand (check body opts) t declared? form opts)))
        body (checked-scope node 0 (take (+ (count free) (count contracted)) axes) (at (peek types) declared?) opts)
        lifts (map (fn [i] (checked-scope node (inc i)
                                          (concat (take (+ (count free) (inc i)) axes) [(nth types (inc i)) (index opts)])
                                          (at (nth types i) true) opts))
                   (range (dec (count types))))
        transform (when epilogue
                    (checked-scope node (count types) (concat (take (count free) axes) [(first types) (index opts)])
                                   (at element (:dtype epilogue)) opts))
        scopes (cond-> (into [body] lifts) transform (conj transform))
        node (assoc node :scopes scopes)
        node (cond (contains? options :init) (update-in node [:outer (count bounds)] nodes/as-part (first types) opts)
                   (seq stages) node
                   :else (with-neutral node (first types) opts))]
    (typed node (if (some refused? (mapcat :bodies scopes)) nodes/refused output))))

;; ================================================================
;; Other forms
;; ================================================================

(defmethod check-form 'dotimes [node opts]
  (typed (assoc (outer node opts) :scopes [(checked-scope node 0 [(index opts)] check-body opts)])
         (nodes/tag-type 'void opts)))

(defmethod check-form 'raster.core/muladd [node opts]
  (let [{:keys [bodies] :as scope} (checked-scope node 0 [] check-body opts)]
    (cond-> (typed (assoc node :scopes [scope]) (nodes/computed (type-of scope) opts))
      (seq bodies) (assoc ::nodes/tail [[:scopes 0 :bodies (dec (count bodies))]]))))

(defmethod check-form 'ftm [{:keys [form] :as node} opts]
  (let [[_ [_ & after]] (split-with (complement vector?) form)
        parameters (first (filter vector? form))
        {:keys [params annotations]} (types/parse-typed-params parameters)
        annotation (if (= :- (first after)) (second after) (types/meta-type-annotation parameters))
        ret (when annotation (types/annotation->tag annotation nil))
        tags (types/extract-tags params annotations)
        types (mapv #(kind-type (rule/declared-kind %1 %2) opts) annotations tags)
        {:keys [local methods] :as function} (expansion/analyzed (first (:scopes node)) opts)
        local (some-> local (expansion/analyzed opts) (typed (nodes/unknown-type :function)))
        {:keys [body] :as method} (carries/check-method
                                   (first methods) types
                                   (cond-> opts local (nodes/with-names [(:name local)] [(type-of local)])))
        body (nodes/declared body form ret opts)
        k (kind body opts)
        t (if (and (nil? ret) (:open k))
            (nodes/waiting (:open k))
            (kind-type {:tag (:iface-name (types/ensure-fn-interface! tags))
                        :arities [{:tags tags :ret (or ret (held-carrier k) (:tag k))}]}
                       opts))]
    (typed (assoc node :scopes [(typed (cond-> (assoc function :methods [(typed (assoc method :body body) (type-of body))])
                                         local (assoc :local local))
                                       t)])
           t)))

(def ^:private folds
  "The forms with a carry."
  '#{raster.core/reduce! raster.core/scan raster.par/reduce raster.par/scan raster.par/scan-exclusive raster.tensor/fold})

(defn check-kept
  "The checked node of a form that stays."
  [{:keys [kept] :as node} opts]
  (if (folds kept)
    (carries/remembered node opts #(check-form node %))
    (check-form node opts)))
