(ns raster.compiler.core.checked
  "The import of a typed program into the regions of `resolved`, the selection
  of its methods, and the guard of that selection. What the checker decided
  stands on the nodes (`typed-nodes`, `typed-calls`): nothing is checked,
  selected or converted a second time. A method outside the fragment throws
  its reason under `:declined`."
  (:require [raster.core :as core]
            [raster.types.promote :as promote]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.resolved :as ir]
            [raster.compiler.core.typed-calls :as calls]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.core.typed-program :as typed]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.world :as world])
  (:import [java.lang.invoke MethodHandles]
           [java.lang.reflect Method Modifier]))

(defn- require!
  "Decline for `reason` unless `ok`, at a node of the tree or nil."
  ([ok reason node] (require! ok reason node nil))
  ([ok reason {:keys [form env]} data]
   (when-not ok
     (throw (ex-info "Outside the checked fragment"
                     (cond-> (assoc data :declined reason)
                       env (assoc :form form :origin (select-keys env [:line :column]))))))))

;; ================================================================
;; The typed program of a method
;; ================================================================

(defn current-lookups? [v]
  (let [m (meta v) lookups (::core/deftm-lookups m)]
    (and (map? lookups)
         (every? (fn [[sym target]] (identical? target (ns-resolve (:ns m) sym))) lookups))))

(defn lookups-in-place?
  "Whether each Var that the method in Var v names is still the one of its
  qualified name. An alias or a referral that changed since does not matter:
  the names of a definition were resolved when it was made."
  [v]
  (every? (fn [target]
            (or (not (var? target))
                (let [{scope :ns n :name} (meta target)]
                  (and (identical? scope (find-ns (ns-name scope)))
                       (identical? target (.findInternedVar ^clojure.lang.Namespace scope n))))))
          (vals (::core/deftm-lookups (meta v)))))

(defn checked
  "The typed program of the method in Var v (`typed-program/check-program`),
  in which nothing failed and every literal value has its carrier."
  [v]
  (let [{::core/keys [deftm deftm-params deftm-annotations deftm-tags return-tag deftm-source-body] :as m} (meta v)]
    (require! (and deftm (seq deftm-source-body) (some some? deftm-annotations)) :source nil)
    (require! (current-lookups? v) :stale-lookup nil)
    (core/source-metadata v)
    (let [{[{:keys [failure cause] :as failed}] :failures [undecided] :undecided :as program}
          (typed/check-program {:params deftm-params :annotations deftm-annotations :tags deftm-tags
                                :ret return-tag :body deftm-source-body :ns (ns-name (:ns m))})]
      (require! (nil? failed) :checker-failure nil {:reason (:reason (ex-data cause) failure) :form (:form failed)})
      (require! (nil? undecided) :undecided-literal nil undecided)
      program)))

;; ================================================================
;; Sites
;; ================================================================

(def ^:private boundary-classes
  (merge types/primitive-info types/primitive-array-info))

(defn- conversion-site
  "The call that converts slot `arg` between two carriers. Only an exact method
  of `convert` does: the one for any Number would narrow silently."
  [from to arg node]
  (let [token (some-> (types/primitive-info to) promote/type-tag)
        classes [(class token) (types/primitive-info from)]
        entry (first (filter #(= classes (:check-classes %)) (get @(::core/dispatch-table (meta #'promote/convert)) 2)))]
    (require! (and token entry) :conversion node {:from from :to to})
    {:var #'promote/convert :conversion [from to] :token token :entry entry :arguments [arg]}))

(defn generic-site
  "The call of a generic at the method its node names, of the values `ids`. A
  template stands for its specialization, which is made if there is none yet."
  [{f :fn ::calls/keys [call]} ids]
  (let [{:keys [definition tags]} call]
    {:var (:var f) :entry (if (:tags definition) definition (inf/exact-or-specialized-method (:var f) tags)) :arguments ids}))

(defn- host-site
  "The call of a static member whose parameters and result have exactly the
  carriers of the operands and the value."
  [{::calls/keys [call] :as node} ids tag]
  (let [{:keys [definition tags]} call
        carriers (conj tags tag)
        static? (and (instance? Method definition) (Modifier/isStatic (.getModifiers ^Method definition)))
        signature (when static? (conj (vec (.getParameterTypes ^Method definition)) (.getReturnType ^Method definition)))]
    (require! (and static? (every? boundary-classes carriers) (= signature (mapv types/tag->java-class carriers)))
              :static-signature node {:method (str definition) :operands tags})
    {:method definition :arguments ids}))

;; ================================================================
;; The import
;; ================================================================

(defn import-open-body
  "The region of the checked expression `body` under the binding nodes `params`.
  `outer` maps the names of other bindings that it may use: to the node of the
  constant that one is bound to, or to anything else for a value, which becomes
  a parameter at its first use. `loop-id` is the target of a `recur` in the
  body, and `ret` the tag of the declared result, to which every return is
  converted. Returns

    :region    of `resolved`
    :tags      the tag of each slot
    :sites     what each call site calls
    :captures  the names of the outer values, in the order of their parameters"
  [{:keys [kind-of]} params body {:keys [outer loop-id ret]}]
  (let [tags (volatile! []), sites (volatile! {}), captured (volatile! {})]
    (letfn [(tag-of [node]
              (let [{:keys [tag unknown] :as kind} (kind-of node)]
                (or (rule/held-carrier kind) tag
                    (require! false :unknown-value node {:reason (or unknown :no-value)}))))
            (slot! [tag]
              (vswap! tags conj tag)
              (dec (count @tags)))
            (site! [out tag site {:keys [env]}]
              (let [id (slot! tag) key (keyword (str "site-" id))]
                (vswap! sites assoc key (assoc site :result id :origin (select-keys env [:line :column])))
                (vswap! out conj [id [:call key (:arguments site)]])
                id))
            (constant! [out {:keys [val] :as node}]
              (require! (ir/constant? val) :literal node)
              (let [id (slot! (tag-of node))]
                (vswap! out conj [id [:const val]])
                id))
            (convert! [out id to node]
              (let [from (@tags id)]
                (if (= from to) id (site! out to (conversion-site from to id node) node))))
            (local [env out {:keys [name] :as node}]
              (let [bound (or (env name) (@captured name) (get outer name))]
                (cond (integer? bound) bound
                      (= :const (:op bound)) (constant! out bound)
                      :else (let [_ (require! bound :unbound node)
                                  id (slot! (tag-of node))]
                              (vswap! captured assoc name id)
                              id))))
            (values [env out nodes] (mapv #(expr env out % nil) nodes))
            ;; A name for a constant stands for its node, a use of it for the number.
            (bindings [env out nodes]
              (reduce (fn [env {:keys [name init]}]
                        (assoc env name (if (= :const (:op init)) init (expr env out init nil))))
                      env nodes))
            (call [env out {f :fn :keys [args] ::calls/keys [call expansion] ::nodes/keys [cast] :as node}]
              (require! (:definition call) :unknown-value node {:reason (:dynamic call)})
              (let [ids (values env out args)
                    id (cond expansion (expr (zipmap (:params expansion) ids) out (:body expansion) nil)
                             (::core/dispatch-table (meta (:var f))) (site! out (tag-of node) (generic-site node ids) node)
                             (= :host-call (:op node)) (site! out (tag-of node) (host-site node ids (tag-of node)) node)
                             :else (require! false :callee node))]
                (cond-> id cast (as-> id (convert! out id cast node)))))
            ;; The slot of a value, or the exit of a node in tail position,
            ;; where `target` holds the loop that `recur` reaches and the tag to
            ;; return.
            (expr [env out {:keys [op kept] :as node} target]
              (if (and (nil? target) (#{:if :loop} op))
                ;; A value has one continuation, which no `recur` crosses.
                (let [tag (tag-of node)
                      _ (require! (boundary-classes tag) :join-carrier node {:tag tag})
                      body (block env node {:ret tag})
                      id (slot! tag)]
                  (vswap! out conj [id [:block body]])
                  id)
                (case op
                  :local (local env out node)
                  :const (constant! out node)
                  ::nodes/convert (convert! out (expr env out (:expr node) nil) (:carrier node) node)
                  :do (do (values env out (:statements node)) (expr env out (:ret node) target))
                  :let (expr (bindings env out (:bindings node)) out (:body node) target)
                  (:invoke :host-call) (call env out node)
                  :if (let [test (expr env out (:test node) nil)]
                        (require! (= 'boolean (@tags test)) :condition-carrier (:test node))
                        [:if test (block env (:then node) target) (block env (:else node) target)])
                  :loop (let [{carries :bindings :keys [body loop-id]} node
                              ;; A later initial value sees the earlier ones, the body fresh slots.
                              seeds (bindings env out carries)
                              seeds (mapv #(local seeds out %) carries)
                              slots (mapv (comp slot! tag-of) carries)
                              names (map :name carries)]
                          [:loop slots seeds
                           (block (into env (map vector names slots)) body (assoc target :loop-id loop-id))])
                  :recur (do (require! (and (:loop-id target) (= (:loop-id target) (:loop-id node))) :recur-target node)
                             [:recur (values env out (:exprs node))])
                  (require! false :unsupported node {:op (or kept op)}))))
            (block [env node {:keys [ret] :as target}]
              (let [out (volatile! [])
                    result (expr env out node target)
                    exit (if (vector? result) result [:return (cond-> result ret (as-> id (convert! out id ret node)))])]
                {:bindings @out :exit exit}))]
      (let [slots (mapv (comp slot! tag-of) params)
            body (block (zipmap (map :name params) slots) body {:loop-id loop-id :ret ret})
            captures (sort-by val @captured)
            region {:params (into slots (map val) captures) :body body}]
        (ir/validate! region)
        {:region region :tags @tags :sites @sites :captures (mapv key captures)}))))

(defn import-method
  "The region of the method in Var v, with the classes of its `:parameters` and
  of its `:result`."
  [v]
  (let [{::core/keys [deftm-tags deftm-annotations return-tag]} (meta v)
        {:keys [ast] :as program} (checked v)
        {:keys [params body loop-id]} (first (:methods ast))
        classes (mapv boundary-classes deftm-tags)]
    (require! (and (<= (count params) 20) (every? some? deftm-annotations) (every? some? classes) (boundary-classes return-tag))
              :signature nil {:tags deftm-tags :return-tag return-tag})
    (assoc (import-open-body program params body {:loop-id loop-id :ret return-tag})
           :parameters classes :result (boundary-classes return-tag))))

;; ================================================================
;; Selection and guard
;; ================================================================

(defn- select-site
  "A generic site with what its guard needs: the live dispatch table, the owner
  of the generic and the carriers its method takes."
  [tags {:keys [var entry conversion arguments] :as site}]
  (let [table (dispatch/live-table var)
        {args :tags :keys [typed-impl]} entry
        op {:op (symbol var) :operands (mapv tags arguments)}]
    (require! table :dispatcher nil op)
    (require! (and typed-impl (or conversion (= args (:operands op)))) :selection nil op)
    (require! (or conversion (and (<= 1 (count args) 3) (every? rule/carrier? args) (not-any? #{'int} args))) :carriers nil op)
    (assoc site :table table :args args :implementation (symbol (dispatch/backing-var var entry))
           :subtypes @dispatch/subtype-registry)))

(defn- host-link [^Method m]
  (let [handle (.unreflect (MethodHandles/publicLookup) m)]
    (fn [& xs] (.invokeWithArguments handle ^objects (object-array xs)))))

(defn specialize [{:keys [tags] :as program}]
  (update program :sites update-vals
          (fn [{:keys [method] :as site}]
            (if method (assoc site :target (host-link method)) (select-site tags site)))))

(defn selection-check [{:keys [var args entry table subtypes guard]}]
  ;; Check runtime selection once for the first real argument tuple.
  ;; Exact boxed scalar classes make membership independent of value.
  (let [classes (:check-classes entry)
        target (or (:typed-target-fn entry) (:target-fn entry))
        linked (volatile! nil)]
    (fn [values]
      (require! (and (identical? table (dispatch/live-table var))
                     (identical? subtypes @dispatch/subtype-registry)
                     (not dispatch/*trace-dispatch*)) :stale nil)
      (require! (= classes (mapv class values)) :argument-class nil)
      ;; A lazy upgrade replaces the implementation field, even for
      ;; another site in the same namespace. Check the actual dispatch
      ;; target on a table change. Never retry already executed calls.
      (let [live (get @table (count args))]
        (when-not (and @linked (identical? @linked live))
          (let [selected (dispatch/matching-entry live values)]
            ;; The implementation may have been compiled since.
            (require! (and (= args (:tags selected))
                           (or (not guard) (identical? (:target-fn entry) (:target-fn selected)))
                           (identical? target (or (:typed-target-fn selected) (:target-fn selected))))
                      :runtime-selection nil)
            (vreset! linked live))))
      (when guard (require! (me/source-entry-current? guard) :stale-callee nil)))))

(defn call-check
  "A check that a call of any arguments still selects the method of a generic site."
  [{:keys [var entry]}]
  (let [table (dispatch/live-table var)]
    (fn []
      (require! (and table (identical? table (dispatch/live-table var))
                     (identical? (:target-fn entry) (:target-fn (dispatch/method-at var (:tags entry)))))
                :stale nil))))

(defn lineage
  "The definition that the method in Var v was made from."
  [v]
  (::core/typed-source-entry (meta v)))
