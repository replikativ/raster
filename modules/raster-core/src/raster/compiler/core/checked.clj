(ns raster.compiler.core.checked
  "B2 checked importer, specializer and guard. Only consume checker-produced
  trees from trusted methods. No parsing of source heads or second expansion.
  The differential JVM consumer stays outside the jar."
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

(defn- literal-node?
  "A number constant of the source: a literal without precision of its own."
  [n]
  (and (= :const (:op n)) (contains? n :val) (number? (:val n)) (ir/scalar-literal? (:val n))))

(defn import-open-body
  "Import checked lexical binders and a body. Only supplied outer bindings
  may be captured. Append a parameter at its first lexical use. Number
  constants are recorded in :literals, by slot, with their origin: :source,
  or :capture for a `let`-bound constant of an outer binding. A `let`-bound
  constant is a literal: each use is a fresh constant slot."
  [params body loop-id outer]
  (let [tags (volatile! [])
        captures (volatile! [])
        slots (volatile! {})
        sites (volatile! {})
        literals (volatile! {})]
    (letfn [(id! [node]
              (let [i (count @tags)]
                (vswap! tags conj (inf/checked-node-tag node))
                i))
            (binder! [env b]
              (require! (and (= :binding (:op b)) (instance? clojure.lang.Atom (:atom b))
                             (not (contains? env (:atom b)))) :binder b))
            (bind [env b id]
              (binder! env b)
              (assoc env (:atom b) id))
            (constant! [out n origin]
              (let [v (:val n) id (id! n)]
                (require! (and (contains? n :val) (ir/scalar-literal? v)) :literal n)
                (when (number? v) (vswap! literals assoc id origin))
                (vswap! out conj [id [:const v]])
                id))
            (local [env out n]
              (let [key (:atom n) bound (get env key)]
                (cond
                  (map? bound) (constant! out (:literal bound) :source)
                  bound bound
                  :else
                  (or (get @slots key)
                      (when-let [b (outer key)]
                        (require! (and (= :binding (:op b)) (identical? key (:atom b))
                                       (instance? clojure.lang.Atom key)) :binder n)
                        (if (and (= :let (:local b)) (literal-node? (:init b)))
                          (constant! out (:init b) :capture)
                          (let [slot (id! b)]
                            (vswap! slots assoc key slot)
                            (vswap! captures conj key)
                            slot)))
                      (require! false :unbound n)))))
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
                :local (local env out n)
                :const (constant! out n :source)
                :do (do (doseq [s (:statements n)] (expr env out s nil))
                        (expr env out (:ret n) target-id))
                :let (let [scope (reduce (fn [e b]
                                           (if (literal-node? (:init b))
                                             (do (binder! e b) (assoc e (:atom b) {:literal (:init b)}))
                                             (bind e b (expr e out (:init b) nil))))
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
        {:region region :tags @tags :sites @sites :captures @captures :literals @literals}))))

(defn import-body [params body loop-id]
  (dissoc (import-open-body params body loop-id {}) :captures))

(defn import-region [ast]
  (require! (and (= :fn (:op ast)) (= 1 (count (:methods ast)))
                 (not (:variadic? ast))) :method ast)
  (let [{:keys [params body loop-id]} (first (:methods ast))]
    (import-body params body loop-id)))

;; Literal adaptation. A number literal has no precision of its own. It
;; takes the carrier of the value it meets: the other operands of its call,
;; the other branch of its `if`, the recurrence of the carry it seeds, the
;; parameter or declared result it is passed to. A literal that meets only
;; literals stays one; a literal that meets nothing is `double` (decimal) or
;; `long` (integer). A decimal literal never takes an integer carrier.

;; The carriers and their order are raster.types.promote's lattice: a
;; carrier is a primitive number tag whose class promotes with Double,
;; carriers join by promotion, and a carrier is floating when Float
;; promotes into it.

(defn- carrier? [c]
  (when-let [cls (types/primitive-info c)]
    (= Double (promote/promote-type cls Double))))

(def ^:private carriers (filterv carrier? (keys types/primitive-info)))

(def ^:private class-tags
  "The carrier of a host method's primitive parameter class."
  (into {} (map (juxt types/tag->java-class identity)) carriers))

(def ^:private boxed-tags (into {} (map (juxt types/primitive-info identity)) carriers))

(defn- floating? [c]
  (let [cls (types/primitive-info c)] (= cls (promote/promote-type cls Float))))

(defn- lit? [k] (map? k))

(defn- default-carrier [k] (if (= :decimal (:lit k)) 'double 'long))

(defn- fit
  "The carrier a literal of kind k takes when it meets carrier c."
  [k c]
  (if (and (= :decimal (:lit k)) (carrier? c) (not (floating? c))) 'double c))

(defn- join-carriers
  "One carrier, or the carrier a set of carriers promotes to."
  [cs]
  (let [cs (distinct cs)]
    (cond (= 1 (count cs)) (first cs)
          (and (seq cs) (every? carrier? cs))
          (boxed-tags (reduce promote/promote-type (map types/primitive-info cs))))))

(defn literal-value
  "The literal v at carrier c, rounded to nearest (`l2f`, `l2d`, `d2f`).
  A finite literal that becomes infinite, or a nonzero literal that becomes
  zero, is refused with {:declined :literal-range :literal v :carrier c}."
  [v c]
  (let [x (case c
            double (double v)
            float (unchecked-float v)
            long (when (instance? Long v) v)
            int (when (and (instance? Long v) (<= Integer/MIN_VALUE v Integer/MAX_VALUE)) (int v))
            nil)
        d (double v)]
    (when-not (and (some? x)
                   (or (not (Double/isFinite d))
                       (and (Double/isFinite (double x)) (= (zero? d) (zero? (double x))))))
      (throw (ex-info "Outside checked frontend fragment"
                      {:declined :literal-range :literal v :carrier c})))
    x))

(defn- call-return
  "The declared result of the registered method selected for exactly these
  argument carriers, or nil."
  [var args]
  (when (and (var? var) (every? some? args))
    (let [sig (binding [*ns* (:ns (meta var))]
                (inf/registered-call-signature (symbol var) args))]
      (when (= args (:tags sig)) (:return-tag sig)))))

(defn- parameter-carriers
  "The literal operands take the parameters they are passed to, when all
  methods whose other parameters are the operands' carriers agree on them."
  [var ks]
  (let [methods (some-> (meta var) ::core/dispatch-table deref (get (count ks)))
        candidates (distinct
                    (for [{:keys [tags]} methods
                          :when (every? true? (map (fn [t k] (if (lit? k)
                                                               (boolean (and (carrier? t) (= t (fit k t))))
                                                               (= t k)))
                                                   tags ks))]
                      tags))]
    (when (= 1 (count candidates)) (vec (first candidates)))))

(defn- operand-carriers
  "Carriers of a call's operands when some are literals."
  [var ks]
  (let [c (join-carriers (filter carrier? (remove lit? ks)))
        at (fn [f] (mapv #(if (lit? %) (f %) %) ks))]
    (or (when c (let [args (at #(fit % c))] (when (call-return var args) args)))
        (parameter-carriers var ks)
        (at default-carrier))))

(defn carry-carrier
  "The carrier of a carry seeded by a literal of kind k (`literal-seed`)
  whose recurrence meets the carriers cs: their join, fitted to the
  literal. nil when they do not join."
  [k cs]
  (some->> (seq (filter carrier? cs)) join-carriers (fit k)))

(defn- literal-term?
  "A call of literals of kinds ks is itself a literal term when, for each
  carrier they all fit, the registered method there returns that carrier:
  `(n/sqrt 2.0)`, `(n/neg-inf-val 0.0)`. A conversion is not one
  (`(n/to-float 0.0)` is float at double), nor a call no method takes at
  some carrier. The term then fits each consumer carrier (`settle`)."
  [var ks]
  (let [cs (filter (fn [c] (every? #(= c (fit % c)) ks)) carriers)]
    (boolean (and (seq cs) (every? #(= % (call-return var (vec (repeat (count ks) %)))) cs)))))

(defn- literal-pass
  "One forward pass. `fixed` holds the carriers already decided for literal
  slots and literal-seeded carries. Returns each slot's kind (a carrier, or
  {:lit :decimal|:integer}), the carriers each literal value meets
  (:demands), the parts of literal terms and joins, and every
  literal-seeded carry, decided or not, with its seed's kind and its
  recurrences."
  [{:keys [region tags sites literals]} {:keys [result carry carriers]} fixed]
  (let [kinds (volatile! {}) demands (volatile! {}) parts (volatile! {})
        carries (volatile! {})]
    (letfn [(kind [id] (get @kinds id))
            (demand! [id c] (when (carrier? c) (vswap! demands update id (fnil conj #{}) c)))
            (meet! [id c] (let [k (kind id)] (when (lit? k) (demand! id (fit k c)))))
            (literal-kind [ids]
              {:lit (if (some #(= :decimal (:lit (kind %))) ids) :decimal :integer)})
            (unchanged? [ids] (= (map kind ids) (map tags ids)))
            (join! [id ids]
              (let [ks (map kind ids)]
                (cond
                  (unchanged? ids) (tags id)
                  (every? lit? ks) (do (vswap! parts assoc id {:join ids}) (literal-kind ids))
                  :else (let [c (or (join-carriers (remove lit? ks)) (tags id))]
                          (doseq [i ids] (meet! i c))
                          c))))
            (call! [id site-key args]
              (let [{:keys [var method]} (sites site-key)
                    ks (mapv kind args)]
                (cond
                  method (do (doseq [[i p] (map vector args (.getParameterTypes ^java.lang.reflect.Method method))]
                               (when-let [c (class-tags p)] (meet! i c)))
                             (tags id))
                  (and (seq ks) (every? lit? ks) (literal-term? var ks))
                  (do (vswap! parts assoc id {:call var :args args})
                      (literal-kind args))
                  (some lit? ks)
                  (let [cs (operand-carriers var ks)]
                    (doseq [[i k c] (map vector args ks cs)] (when (lit? k) (demand! i c)))
                    (or (call-return var cs) (tags id)))
                  (unchanged? args) (tags id)
                  :else (or (call-return var ks) (tags id)))))
            (carry! [s k]
              (vswap! carries assoc s {:kind k :recurs []})
              (or (fixed s) k))
            (recur! [s i]
              (when (contains? @carries s)
                (vswap! carries update-in [s :recurs] conj i))
              (when-not (lit? (kind s)) (meet! i (kind s))))
            (block [{:keys [bindings exit]} ret target]
              (doseq [[id [op arg ids]] bindings]
                ;; Compute the kind before recording it: a block records its own.
                (let [k (case op
                          :const (if (contains? literals id)
                                   (or (fixed id) {:lit (if (integer? arg) :integer :decimal)})
                                   (tags id))
                          :block (let [out (volatile! [])]
                                   (block arg out nil)
                                   (join! id @out))
                          :call (call! id arg ids))]
                  (vswap! kinds assoc id k)))
              (let [[op a yes no] exit]
                (case op
                  :return (vswap! ret conj a)
                  :if (do (block yes ret target) (block no ret target))
                  :loop (let [[_ slots inits body] exit]
                          (doseq [[s i] (map vector slots inits)
                                  :let [k (kind i)]]
                            (let [k (cond (lit? k) (carry! s k)
                                          (unchanged? [i]) (tags s)
                                          :else k)]
                              (vswap! kinds assoc s k))
                            (when (fixed s) (meet! i (fixed s))))
                          (block body ret slots))
                  :recur (doseq [[s i] (map vector target a)] (recur! s i)))))]
      (doseq [p (:params region)]
        (vswap! kinds assoc p (or (get carriers p) (tags p))))
      (when-let [v (:literal carry)]
        (let [k (carry! (:slot carry) {:lit (if (integer? v) :integer :decimal)})]
          (vswap! kinds assoc (:slot carry) k)))
      (let [ret (volatile! [])]
        (block (:body region) ret (:params region))
        (doseq [i @ret]
          (cond carry (recur! (:slot carry) i)
                result (meet! i result))))
      {:kinds @kinds :demands @demands :parts @parts :carries @carries})))

(defn- settle
  "Decide every remaining literal from the carriers it meets, parents
  first: a literal term or a literal join passes its consumer's carrier to
  its parts (a term returns each carrier its literals fit, `literal-term?`),
  and a literal nothing constrains defaults."
  [{:keys [kinds demands parts]} fixed]
  (let [demands (volatile! demands) out (volatile! fixed) terms (volatile! #{})]
    (doseq [id (sort > (keys kinds))
            :let [k (kinds id)]
            :when (lit? k)]
      (let [c (some->> (seq (@demands id)) join-carriers (fit k))]
        (if-let [{:keys [call args join]} (parts id)]
          (do (when call (vswap! terms into args))
              (when c
                (doseq [i (or args join)]
                  (vswap! demands update i (fnil conj #{}) (fit (kinds i) c)))))
          (vswap! out assoc id (or c (default-carrier k))))))
    [@out @terms]))

(defn- map-constants [f {:keys [bindings exit]}]
  {:bindings (mapv (fn [[id [op arg ids :as rhs]]]
                     [id (case op
                           :const [:const (f id arg)]
                           :block [:block (map-constants f arg)]
                           rhs)])
                   bindings)
   :exit (let [[kind arg a b] exit]
           (case kind
             :if [:if arg (map-constants f a) (map-constants f b)]
             :loop [:loop arg a (map-constants f b)]
             exit))})

(defn- carry-fixpoint
  "The carriers of the literal-seeded carries: the least fixpoint. Every
  carry starts undecided and rises to the join (`carry-carrier`) of its
  carrier so far, the demands of its uses while undecided and its
  non-literal recurrences, all carries at once in each pass, until none
  changes; then the carries still undecided default, together, and the
  carries rise again. A carry is never read before another, so the result
  does not depend on their order. Returns [fixed pass], the last pass
  under fixed."
  [program opts]
  (let [carrier-count (count (:tags program))]
    (loop [fixed {} passes 0]
      ;; Each pass raises a carry by one carrier or decides one: finite.
      (require! (<= passes (* 5 (inc carrier-count))) :literal-carry nil)
      (let [{:keys [kinds demands carries] :as pass} (literal-pass program opts fixed)
            risen (into {} (keep (fn [[s {:keys [kind recurs]}]]
                                   (when-let [c (carry-carrier
                                                 kind (concat (some-> (fixed s) list) (demands s)
                                                              (remove lit? (map kinds recurs))))]
                                     [s c])))
                        carries)
            undecided (remove risen (keys carries))]
        (cond (not= risen (select-keys fixed (keys carries)))
              (recur (merge fixed risen) (inc passes))
              (seq undecided)
              (recur (into fixed (map (fn [s] [s (default-carrier (:kind (carries s)))])) undecided)
                     (inc passes))
              :else [fixed pass])))))

(defn adapt-literals
  "Give each literal of an imported program its carrier (see above) and
  re-type the slots that depend on it. A carry seeded by a literal takes
  the least carrier that its updates and uses fit (`carry-fixpoint`).
  Options: :result, the declared result carrier (the
  consumer of a returned literal); :carry {:slot :literal}, a parameter
  that is a fold carry whose recurrence is the region's result, seeded by
  the number :literal (nil for a value); :carriers {slot carrier}, the
  actual carriers of parameter slots. Converts the constants and returns
  the program with :tags and :region updated and :literals as
  {slot {:value :carrier :origin :term}} (:term when the literal was an
  operand of a literal-only call)."
  [{:keys [region tags literals] :as program} opts]
  (let [[fixed pass] (carry-fixpoint program opts)
        [fixed terms] (settle pass fixed)
        {:keys [kinds]} (literal-pass program opts fixed)
        _ (require! (not-any? lit? (vals kinds)) :literal nil)
        values (volatile! {})
        region (update region :body
                       (partial map-constants
                                (fn [id v]
                                  (if (contains? literals id)
                                    (do (vswap! values assoc id v)
                                        (literal-value v (kinds id)))
                                    v))))]
    (assoc program :region region
           :tags (reduce-kv assoc tags kinds)
           :literals (into {} (map (fn [[id v]]
                                     [id {:value v :carrier (kinds id) :origin (literals id)
                                          :term (contains? terms id)}]))
                           @values))))

(defn literal-seed
  "The kind of a checked seed expression that is a literal by the rule, or
  nil: a number constant, a `let`-bound one, or a literal term
  (`literal-term?`), such as `(n/neg-inf-val 0.0)` but not
  `(n/to-float 0.0)`. This is the
  importer's own decision, read before any carrier is fixed: the
  expression is imported (`outer` as for import-open-body) and its value's
  kind taken from one literal pass. The checker types a carry seeded so
  by its recurrence (`tc-extensions`, check-array); `adapt-literals` then
  decides the same carrier (`carry-carrier`)."
  [node outer]
  (when-let [{:keys [region] :as program}
             ;; An expression the importer refuses is not a literal.
             (try (import-open-body [] node nil outer)
                  (catch clojure.lang.ExceptionInfo _ nil))]
    (let [[op id] (get-in region [:body :exit])
          k (when (= :return op) (get (:kinds (literal-pass program {} {})) id))]
      (when (lit? k) k))))

(defn update-carrier
  "The carrier the rule gives the update `step` of a fold over the checked
  parameter bindings `params` (the carry first), the i-th at the carrier
  (nth cs i) or its checked type when that is nil; nil when the importer
  refuses the update. With the carry at a carrier c, the carry closes at c
  when (carry-carrier kind [c (update-carrier …)]) is c: the fixpoint
  `adapt-literals` decides."
  [params step outer cs]
  (try (let [program (import-open-body params step nil outer)
             slots (get-in program [:region :params])
             {:keys [region tags]} (adapt-literals program {:carriers (into {} (filter val) (zipmap slots cs))})
             [op id] (get-in region [:body :exit])]
         (when (= :return op) (tags id)))
       (catch clojure.lang.ExceptionInfo _ nil)))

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

(defn verify-abi [program m]
  (let [params (::core/deftm-tags m) ret (::core/return-tag m)
        _ (require! (and (= params (mapv (:tags program) (:params (:region program))))
                         (<= (count params) 20)
                         (every? some? (::core/deftm-annotations m))
                         (every? boundary-classes (conj (vec params) ret))) :signature nil)
        ;; A returned literal adopts the declared carrier.
        {:keys [tags region sites] :as program} (adapt-literals program {:result ret})
        carriers (volatile! tags)
        calls (volatile! sites)]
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

(defn lineage [v]
  (let [m (meta v)]
    (or (::core/typed-source-entry m) (::core/clojure-source-entry m))))
