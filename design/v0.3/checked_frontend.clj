(ns checked-frontend
  "B2 experiment, outside the published classpath. Only consume checker-produced
  trees from trusted methods. No parsing of source heads or second expansion."
  (:require [raster.core :as core]
            [raster.types.promote :as promote]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.resolved :as ir]
            [raster.compiler.core.types :as types]))

(defn- host-evidence [node]
  (let [type-name #(when (class? %) (.getTypeName ^Class %))]
    {:class (type-name (:class node)) :method (:method node)
     :operands (mapv (comp type-name :o-tag) (:args node))
     :parameters (mapv (comp type-name :tag) (:args node))
     :return (type-name (:o-tag node))}))

(defn- require! [ok reason node]
  (when-not ok
    (throw (ex-info "Outside checked frontend fragment"
                    (cond-> {:declined reason :op (:op node)
                             :origin (select-keys (:env node) [:line :column])}
                      (= :static-call (:op node)) (assoc :host (host-evidence node)))))))

(defn current-lookups? [v]
  (let [m (meta v) lookups (::core/deftm-lookups m)]
    (and (map? lookups)
         (every? (fn [[sym target]] (identical? target (ns-resolve (:ns m) sym))) lookups))))

(defn checked [v]
  (let [m (meta v)]
    (require! (and (::core/deftm m) (seq (::core/deftm-source-body m))
                   (some some? (::core/deftm-annotations m))) :source nil)
    (require! (current-lookups? v) :stale-lookup nil)
    (let [r (inf/check-method-form (:name m) (::core/deftm-params m)
                                   (::core/deftm-annotations m) (::core/deftm-source-body m)
                                   (:ns m))]
      (require! (and (:checked-ast r) (nil? (:ex r)) (empty? (:type-errors r))
                     (some? (get-in r [:ret :t]))
                     (not= "TCError" (some-> r :ret :t class .getSimpleName))) :checker nil)
      (:checked-ast r))))

(def ^:private boundary-classes
  (merge types/primitive-info types/primitive-array-info))

(def ^:private jvm-classes
  (set (map types/tag->java-class (keys boundary-classes))))

(defn- static-target [n]
  ;; The JVM analyzer writes the selected parameter classes onto the
  ;; immediate arguments. They describe the call ABI, not inferred types.
  (let [c (:class n) params (mapv :tag (:args n)) ret (:o-tag n)]
    (require! (and (:validated? n) (class? c) (symbol? (:method n))
                   (every? class? params) (class? ret)) :descriptor n)
    ;; Look up the validated descriptor, never rank overloads again.
    ;; Require the operand's original carrier as well as the parameter
    ;; class. A checked cast in the tree is a separate executable call.
    (require! (and (= params (mapv :o-tag (:args n)))
                   (every? jvm-classes (conj params ret)))
              :static-signature n)
    (let [^java.lang.reflect.Method m
          (try (.getMethod ^Class c (name (:method n)) (into-array Class params))
               (catch NoSuchMethodException _ nil))]
      (require! (and m (= c (.getDeclaringClass m)) (= ret (.getReturnType m))
                     (java.lang.reflect.Modifier/isStatic (.getModifiers m))
                     (not (.isVarArgs m)) (not (.isBridge m)))
                :static-signature n)
      m)))

(defn import-open-body
  "Import checked lexical binders and a body. Only supplied outer bindings
  may be captured. Append a parameter at its first lexical use."
  [params body loop-id outer]
  (let [tags (volatile! [])
        captures (volatile! [])
        slots (volatile! {})
        sites (volatile! {})]
    (letfn [(id! [node]
              (let [i (count @tags)]
                (vswap! tags conj (inf/checked-node-tag node))
                i))
            (bind [env b id]
              (require! (and (= :binding (:op b)) (instance? clojure.lang.Atom (:atom b))
                             (not (contains? env (:atom b)))) :binder b)
              (assoc env (:atom b) id))
            (local [env n]
              (let [key (:atom n)]
                (or (get env key) (get @slots key)
                    (when-let [b (outer key)]
                      (require! (and (= :binding (:op b)) (identical? key (:atom b))
                                     (instance? clojure.lang.Atom key)) :binder n)
                      (let [slot (id! b)]
                        (vswap! slots assoc key slot)
                        (vswap! captures conj key)
                        slot))
                    (require! false :unbound n))))
            (expr [env out n target-id]
              ;; A value has one continuation, shared by all of its exits.
              ;; No recur may cross it, including a zero-argument recur.
              (if (and (nil? target-id) (#{:if :loop} (:op n)))
                (let [body (block env n ::join)
                      id (id! n)]
                  (vswap! out conj [id [:block body]])
                  id)
                (import-node env out n target-id)))
            (import-node [env out n target-id]
              (case (:op n)
                :local (local env n)
                :const (let [v (:val n) id (id! n)]
                         (require! (and (contains? n :val) (ir/scalar-literal? v)) :literal n)
                         (vswap! out conj [id [:const v]])
                         id)
                :do (do (doseq [s (:statements n)] (expr env out s nil))
                        (expr env out (:ret n) target-id))
                :let (let [scope (reduce (fn [e b] (bind e b (expr e out (:init b) nil)))
                                         env (:bindings n))]
                       (expr scope out (:body n) target-id))
                :if [:if (expr env out (:test n) nil)
                     (block env (:then n) target-id) (block env (:else n) target-id)]
                :loop
                (do (require! (and (:loop-id n) (not= target-id (:loop-id n))) :loop-target n)
                    ;; Initializers see earlier initial values. Only the body
                    ;; sees the fresh carry slots, which change on backedges.
                    (let [bs (:bindings n)
                          init-env (reduce (fn [e b] (bind e b (expr e out (:init b) nil))) env bs)
                          slots (mapv id! bs)
                          scope (reduce (fn [e [b i]] (bind e b i)) env (map vector bs slots))]
                      [:loop slots (mapv #(get init-env (:atom %)) bs)
                       (block scope (:body n) (:loop-id n))]))
                :recur
                (do (require! (and (symbol? target-id) (= target-id (:loop-id n))) :recur-target n)
                    [:recur (mapv #(expr env out % nil) (:exprs n))])
                (:invoke :static-call)
                (let [f (:fn n) v (:var f)
                      target (if (= :static-call (:op n))
                               {:method (static-target n)}
                               (do (require! (and (= :var (:op f)) (var? v) (not (:dynamic (meta v))))
                                             :callee f)
                                   {:var v}))]
                  (let [ids (mapv #(expr env out % nil) (:args n))
                        id (id! n) site (keyword (str "site-" id))]
                    (vswap! sites assoc site (assoc target :arguments ids :result id
                                              :origin (select-keys (:env n) [:line :column])))
                    (vswap! out conj [id [:call site ids]])
                    id))
                (require! false :unsupported n)))
            (block [env node target]
              (let [out (volatile! []) result (expr env out node target)]
                {:bindings @out :exit (if (vector? result) result [:return result])}))]
      (let [env (reduce (fn [e p] (bind e p (id! p))) {} params)
            result (block env body loop-id)
            region {:params (into (mapv #(get env (:atom %)) params) (map @slots) @captures)
                    :body result}]
        (require! (= (set (keys @sites)) (ir/validate! region)) :sites body)
        {:region region :tags @tags :sites @sites :captures @captures}))))

(defn import-body [params body loop-id]
  (dissoc (import-open-body params body loop-id {}) :captures))

(defn import-region [ast]
  (require! (and (= :fn (:op ast)) (= 1 (count (:methods ast)))
                 (not (:variadic? ast))) :method ast)
  (let [{:keys [params body loop-id]} (first (:methods ast))]
    (import-body params body loop-id)))

(defn- conversion-site [from to arg result]
  ;; Admit an exact declared conversion only. In particular, do not
  ;; silently narrow through the generic Number fallback.
  (let [token (some-> (types/primitive-info to) promote/type-tag)
        classes [(class token) (types/primitive-info from)]
        table (::core/dispatch-table (meta #'promote/convert))
        entry (first (filter #(= classes (:check-classes %)) (get @table 2)))]
    (require! (and token entry) :return-carrier nil)
    {:var #'promote/convert :conversion [from to] :token token
     :arguments [arg] :result result :dispatch-tags (:tags entry)}))

(defn verify-abi [{:keys [tags region sites] :as program} m]
  (let [params (::core/deftm-tags m) ret (::core/return-tag m)
        carriers (volatile! tags)
        calls (volatile! sites)]
    (require! (and (= params (mapv tags (:params region))) (<= (count params) 20)
                   (every? some? (::core/deftm-annotations m))
                   (every? boundary-classes (conj (vec params) ret))) :signature nil)
    (letfn [(adapt [expected join {:keys [bindings exit] :as block}]
              (doseq [[id [op v]] bindings]
                (case op
                  :const (require! (and (some? v) (= (class v) (types/primitive-info (tags id))))
                                   :constant-carrier nil)
                  :block (do (require! (boundary-classes (tags id)) :join-carrier nil)
                             (adapt nil (tags id) v))
                  :call nil))
              (let [[op id yes no] exit]
                (case op
                  :return
                  (cond
                    join (do (require! (= join (tags id)) :join-carrier nil) block)
                    (= ret (tags id)) block
                    :else
                    (let [_ (require! (and (types/primitive-info ret) (types/primitive-info (tags id)))
                                      :return-carrier nil)
                          result (count @carriers)
                          site (keyword (str "convert-" result))]
                      (vswap! calls assoc site (conversion-site (tags id) ret id result))
                      (vswap! carriers conj ret)
                      {:bindings (conj bindings [result [:call site [id]]])
                       :exit [:return result]}))
                  :if (do (require! (= 'boolean (tags id)) :condition-carrier nil)
                          (assoc block :exit [:if id (adapt expected join yes) (adapt expected join no)]))
                  :loop (let [[_ slots inits body] exit
                              types (mapv tags slots)]
                          (require! (and (every? boundary-classes types)
                                         (= types (mapv tags inits))) :loop-carrier nil)
                          (assoc block :exit [:loop slots inits (adapt types join body)]))
                  :recur (do (require! (= expected (mapv tags id)) :recur-carrier nil)
                             block)
                  (require! false :exit nil))))]
      (let [adapted (update region :body (partial adapt params nil))]
        (require! (= (set (keys @calls)) (ir/validate! adapted)) :sites nil)
        (assoc program :region adapted :tags @carriers :sites @calls
               :parameters (mapv boundary-classes params)
               :result (boundary-classes ret))))))

(defn- select-site [tags {:keys [var arguments result] :as site}]
  (let [m (meta var) table (::core/dispatch-table m) owner (::core/dispatch-owner m)
        args (or (:dispatch-tags site) (mapv tags arguments))]
    (require! (and table (identical? var (:var owner)) (identical? table (:table owner))
                   (identical? @var (:root owner))) :dispatcher site)
    (require! (and (<= 1 (count args) 3) (or (:conversion site) (every? '#{float double long} args)))
              :carriers site)
    (let [sig (binding [*ns* (:ns m)] (inf/registered-call-signature (symbol var) args))
          methods (get @table (count args))
          entry (first (filter #(= args (:tags %)) methods))]
      (require! (and entry (= args (:tags sig)) (some? (:typed-impl sig))
                     (identical? (:typed-impl sig) (:typed-impl entry))
                     (some? (tags result)) (= (tags result) (:return-tag sig))
                     (not (:promotion-casts sig))) :selection site)
      (assoc site :entry entry :implementation (:mangled-sym sig) :table table :args args
             :owner (me/var-snapshot var) :subtypes @dispatch/subtype-registry))))

(defn- host-carriers [tags sites]
  ;; An expanded call can introduce untagged JVM temporaries. Its validated
  ;; primitive return descriptor is evidence for JVM edges only. Never copy
  ;; a consumer's parameter class into a slot or change the logical tags.
  (reduce (fn [classes {:keys [^java.lang.reflect.Method method result]}]
            (if (and method (nil? (tags result)) (.isPrimitive (.getReturnType method)))
              (assoc classes result (.getReturnType method))
              classes))
          (mapv types/tag->java-class tags) (vals sites)))

(defn- host-link [classes {:keys [arguments result] :as site}]
  (let [^java.lang.reflect.Method m (:method site)
        signature (conj (vec (.getParameterTypes m)) (.getReturnType m))]
    (require! (= signature (mapv classes (conj arguments result)))
              :host-carrier nil)
    (let [handle (.unreflect (java.lang.invoke.MethodHandles/publicLookup) m)]
      (fn [& xs] (.invokeWithArguments handle ^objects (object-array xs))))))

(defn specialize [{:keys [tags sites] :as program}]
  (let [classes (host-carriers tags sites)]
    (assoc program :sites
           (update-vals sites (fn [s] (if (:method s)
                                        (assoc s :target (host-link classes s))
                                        (select-site tags s)))))))

(defn selection-check [{:keys [args entry table owner subtypes guard]}]
  ;; Check runtime selection once for the first real argument tuple.
  ;; Exact boxed scalar classes make membership independent of value.
  (let [classes (:check-classes entry)
        target (or (:typed-target-fn entry) (:target-fn entry))
        linked (volatile! nil)]
    (fn [values]
      (require! (and (me/var-snapshot-current? owner)
                     (identical? subtypes @dispatch/subtype-registry)
                     (not dispatch/*trace-dispatch*)) :stale nil)
      (require! (= classes (mapv class values)) :argument-class nil)
      ;; A lazy upgrade replaces the implementation field, even for
      ;; another site in the same namespace. Check the actual dispatch
      ;; target on a table change. Never retry already executed calls.
      (let [live (get @table (count args))]
        (when-not (and @linked (identical? @linked live))
          (let [selected (dispatch/matching-entry live values)]
            (require! (and (= args (:tags selected))
                           (or (not guard)
                               (and (identical? (:target-fn entry) (:target-fn selected))
                                    (identical? (:typed-impl entry) (:typed-impl selected))))
                           (identical? target (or (:typed-target-fn selected) (:target-fn selected))))
                      :runtime-selection nil)
            (vreset! linked live))))
      (when guard (require! (me/source-entry-current? guard) :stale-callee nil)))))

(defn- link [{:keys [guard entry] :as site}]
  (let [check (selection-check site)
        target (or (:typed-target-fn entry) (:target-fn entry))]
    (fn [& values]
      (check values)
      (when-not guard (apply target values)))))

(defn- bind-token [{:keys [token conversion]} f]
  (if-not conversion f
    (fn [v]
      (require! (identical? token (promote/type-tag (types/primitive-info (second conversion))))
                :stale-conversion nil)
      (f token v))))

(defn site-target [s]
  (bind-token s (or (:target s) (link s))))

(defn emit-jvm [{:keys [region sites]}]
  ;; Only generated locals, validated constants and control reach eval.
  ;; Capture functions as values so neither user names nor source forms are emitted.
  (let [ids (vec (ir/validate! region))
        locals (mapv (fn [_] (gensym "arg")) (:params region))
        targets (zipmap ids (repeatedly #(gensym "callee")))
        body (#'ir/emit* region targets locals)
        factory (binding [*ns* (the-ns 'checked-frontend)]
                  (eval (list 'fn [(mapv targets ids)] (list 'fn locals body))))]
    (factory (mapv (comp site-target sites) ids))))

(defn lineage [v]
  (let [m (meta v)]
    (or (::core/typed-source-entry m) (::core/clojure-source-entry m))))

(defn- rewrite-block
  "Total traversal of validated V1 slots and sites. The replacement operation
  is already scoped and is never revisited during the same pass."
  [body slot call]
  (letfn [(block [{:keys [bindings exit]}]
            {:bindings (mapv (fn [[id [op arg ids :as rhs]]]
                               [(slot id) (case op
                                            :const rhs
                                            :block [:block (block arg)]
                                            :call (call arg (mapv slot ids)))])
                             bindings)
             :exit (let [[kind arg a b] exit]
                     (case kind
                       :return [:return (slot arg)]
                       :recur [:recur (mapv slot arg)]
                       :if [:if (slot arg) (block a) (block b)]
                       :loop [:loop (mapv slot arg) (mapv slot a) (block b)]))})]
    (block body)))

(defn- inline-selected
  "B2 experiment. Inline one named definition at matching sites, one level.
  Keep dispatch and source guards at the original point after argument evaluation."
  [program v]
  (let [owner (lineage v)
        _ (require! (and (me/source-entry-current? owner) (not (dispatch/no-inline? v)))
                    :inline-source nil)
        callee (specialize (verify-abi (import-region (checked v)) (meta v)))
        tags (volatile! (:tags program))
        sites (volatile! (:sites program))
        splice
        (fn [id args]
          (let [{:keys [entry result conversion] :as call} (get (:sites program) id)]
            (if-not (and entry (not conversion)
                         (= (symbol v) (:implementation call))
                         (identical? (:source-root owner) (:target-fn entry)))
              [:call id args]
              (let [base (count @tags)
                    slot #(+ base %)
                    site #(keyword (str "inline-" base) (name %))
                    guard-slot (+ base (count (:tags callee)))
                    {:keys [params body]} (:region callee)]
                (require! (and (= (:tags owner) (:args call))
                               (= (:return-tag owner) ((:tags program) result))
                               (not (dispatch/no-inline? (:var call)))) :inline-signature nil)
                (vswap! tags into (conj (:tags callee) nil))
                (vswap! sites assoc id (assoc call :guard owner :result guard-slot))
                (doseq [[k s] (:sites callee)]
                  (vswap! sites assoc (site k) (-> s (update :arguments #(mapv slot %))
                                                   (update :result slot))))
                ;; The local loop binds parameters simultaneously, including
                ;; repeated arguments, and owns any method-level recur.
                [:block {:bindings [[guard-slot [:call id args]]]
                         :exit [:loop (mapv slot params) args
                                (rewrite-block body slot (fn [k xs] [:call (site k) xs]))]}]))))
        region (update (:region program) :body rewrite-block identity splice)]
    (require! (> (count @tags) (count (:tags program))) :inline-miss nil)
    (require! (= (set (keys @sites)) (ir/validate! region)) :sites nil)
    (assoc program :region region :tags @tags :sites @sites)))

(defn- prepare* [v transform]
  (try
    (let [owner (lineage v)
          _ (require! (me/source-entry-current? owner) :source nil)
          program (verify-abi (import-region (checked v)) (meta v))
          selected (specialize program)
          lowered (transform selected)
          compiled (emit-jvm lowered)
          targets (update-vals (:sites selected) #(bind-token % (or (:target %) (:var %))))
          wrap (fn [f]
                 (fn [& xs]
                   (require! (me/source-entry-current? owner) :stale-source nil)
                   (require! (= (:parameters program) (mapv class xs)) :argument-class nil)
                   (let [value (apply f xs)]
                     (require! (= (:result program) (class value)) :result-class nil)
                     value)))]
      {:program program :lowered lowered :owner owner
       :reference (wrap (fn [& xs] (ir/interpret (:region program) targets xs)))
       :jvm (wrap compiled)})
    (catch clojure.lang.ExceptionInfo e
      (if (:declined (ex-data e)) (ex-data e) (throw e)))))

(defn prepare [v] (prepare* v identity))

(defn prepare-inline [v callee]
  (prepare* v #(inline-selected % callee)))
