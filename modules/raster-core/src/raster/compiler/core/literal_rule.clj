(ns raster.compiler.core.literal-rule
  "The rule of design/v0.3/numerical-model.md, \"Literals\", as functions of
  kinds and signatures. It knows no program, no source and no checker.

  A kind is what is known of a value:

    {:tag t}                          a value of dispatch tag t
    {:lit :decimal|:integer :const v} a literal value, held as a double or a
                                      long. `:const` only on a number and on
                                      a name bound to one
    {:unknown reason}                 a value without a static type
    {:none true}                      no value: `recur`, `throw`

  A value whose kind depends on carries that may still get another one has
  their names under `:open`, a set. It is a literal value so far, or
  `:unsettled`.

  A function's kind holds the `:arities` it declares, {:tags :ret}. A
  signature is {:tags :ret :definition}: the tags of its parameters, the kind
  of its result and the method it belongs to."
  (:require [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.source-arithmetic :as arithmetic]
            [raster.compiler.core.types :as types])
  (:import [clojure.lang Compiler Reflector]
           [java.lang.reflect Executable Modifier]))

;; ================================================================
;; Carriers
;; ================================================================

(def carriers
  "The number carriers, each promoting to every later one."
  (mapv (comp symbol name) arithmetic/carriers))

(def rank
  "The place of a carrier in `carriers`."
  (zipmap carriers (range)))

(def converter
  "The generic that converts a value to a carrier."
  (into {} (for [c carriers] [c (symbol "raster.numeric" (str "to-" c))])))

(defn carrier? [tag] (contains? rank tag))
(defn floating? [tag] (contains? '#{float double} tag))
(defn- integral? [tag] (and (carrier? tag) (not (floating? tag))))

(defn default-carrier
  "The carrier a literal value of kind k is held and computed at."
  [k]
  (if (= :decimal (:lit k)) 'double 'long))

(defn held-carrier
  "The carrier of a value of kind k, nil when it is no number."
  [k]
  (if (:lit k) (default-carrier k) (when (carrier? (:tag k)) (:tag k))))

(defn join-carriers
  "The one tag of `tags`, or the carrier their carriers promote to."
  [tags]
  (let [tags (distinct tags)]
    (cond (= 1 (count tags)) (first tags)
          (and (seq tags) (every? carrier? tags)) (apply max-key rank tags))))

(defn fit
  "The carrier at which a literal value of kind k and typed ones of carrier c
  meet: that of a floating one, else the wider of c and the literal's own. So a
  decimal beside an integer makes both `double`, and an integer beside an `int`
  makes both `long`."
  [k c]
  (if (floating? c) c (join-carriers [c (default-carrier k)])))

(defn holds?
  "Whether carrier c is one for a literal value of kind k, where c is declared.
  A decimal takes no integer one."
  [c k]
  (or (floating? c) (not= :decimal (:lit k))))

(defn- with-names [kind names] (cond-> kind (seq names) (assoc :open names)))

(defn open-names
  "The names of the carries that values of `kinds` wait for."
  [kinds]
  (into #{} (mapcat :open) kinds))

(defn unsettled
  "The kind of a value that has none before the carries `names` have."
  [names]
  (with-names {:unknown :unsettled} names))

(defn joint
  "The kind of literal values taken together: decimal when one of them is,
  open when one of them is."
  [kinds]
  (with-names {:lit (if (some #(= :decimal (:lit %)) kinds) :decimal :integer)} (open-names kinds)))

(defn element-of
  "The tag of the elements of an array of this kind."
  [kind]
  (types/primitive-array-element-types (:tag kind)))

(defn operand-carrier
  "The carrier the typed operands of a call promote to. An array counts with
  its elements, and an integer beside an array is an index."
  [kinds]
  (let [scalars (filter carrier? (map :tag kinds))
        elements (filter carrier? (keep element-of kinds))]
    (join-carriers (if (seq elements) (concat elements (filter floating? scalars)) scalars))))

(defn waits?
  "Whether the carrier at which literal values of `kinds` meet typed ones of
  carrier c, nil for none, depends on open ones. An open decimal and an
  integer meet at `double` when it stays literal, at `float` when it becomes
  one."
  [kinds c]
  (let [{:keys [open] :as k} (joint kinds)] (and open (or (nil? c) (not= c (fit k c))))))

(defn widen-ints
  "Distinct `kinds`, or that of a `long` where they are those of an `int` and a
  `long`."
  [kinds]
  (if (and (next kinds) (every? (comp integral? :tag) kinds)) [{:tag 'long}] kinds))

(defn join-kinds
  "The kind of the parts of an `if`: literal while all of them are, else the
  carrier the typed ones promote to."
  [kinds]
  (let [parts (map #(dissoc % :const) (remove :none kinds))
        literals (filter :lit parts)
        others (distinct (remove :lit parts))
        c (join-carriers (map :tag others))]
    (cond (empty? parts) {:none true}
          (some :unknown others) (first (filter :unknown others))
          (empty? others) (joint literals)
          (and (= 1 (count others)) (empty? literals)) (first others)
          (carrier? c) {:tag (fit (joint literals) c)}
          :else {:unknown :parts})))

;; ================================================================
;; Carries
;; ================================================================
;; A carry is {:name :seen}, where `:seen` are the kinds of number its parts
;; have had. One that is no number has the checker's type of its values under
;; `:type`, or `:none` or the reason under `:unknown`. `:closed` and `:outside`
;; end its waiting, see `next-round`.

(def ^:private number-kind? (some-fn :lit :tag))
(defn- untyped? "Whether a value has no type, and why is known."
  [{:keys [unknown]}]
  (and unknown (not= :unsettled unknown)))

(defn- seen-kind
  "The kind of a number with parts of the kinds `seen`. While the carry is not
  `closed`, a decimal beside integers only is one that may still become a
  `float`. A closed literal one meets typed parts at its default carrier."
  [seen closed]
  (let [literals (filter :lit seen)
        k (when (seq literals) (joint literals))
        c (join-carriers (keep :tag seen))]
    (cond (nil? c) k
          (nil? k) {:tag c}
          closed {:tag (join-carriers [c (default-carrier k)])}
          (= c (fit k c)) {:tag c}
          :else k)))

(defn carry-kind
  "The kind of a carry, or {:type t} where it is no number. One that may still
  change is open by its own name, and at the end by those of the loops around
  that it waits for."
  [{:keys [name seen type none unknown closed outside]}]
  (let [kind (cond unknown {:unknown unknown}
                   (seq seen) (seen-kind seen closed)
                   type {:type type}
                   none {:none true}
                   :else (unsettled nil))]
    (cond-> kind (and (not closed) (not type) (or (:lit kind) (= (unsettled nil) kind))) (with-names (or outside #{name})))))

(defn- widened
  "A carry after a round that has given its parts the kinds `parts`. Parts that
  do not fit each other say nothing here (`misfit`). `union` gives the kind of
  values of several types."
  [{:keys [seen type unknown] :as carry} parts union]
  (let [numbers (map #(select-keys % [:lit :tag]) (filter number-kind? parts))
        types (cond->> (keep :type parts) type (cons type))]
    (cond unknown carry
          (and (not type) (or (seq seen) (seq numbers))) (update carry :seen into numbers)
          (seq types) (merge carry (if (apply = types) {:type (first types)} (union types)))
          (and (seq parts) (every? :none parts)) (assoc carry :none true)
          :else carry)))

(defn- misfit
  "A carry that has a part without a type, or parts of which some are numbers
  and others are not. It has no type then."
  [{:keys [unknown] :as carry} parts]
  (let [all (cons (carry-kind carry) parts)]
    (cond unknown carry
          (some untyped? parts) (assoc carry :unknown (:unknown (first (filter untyped? parts))))
          (and (some number-kind? all) (some :type all)) (assoc carry :unknown :parts)
          :else carry)))

(defn- reached
  "The names each open carry waits for, also by way of others, itself included."
  [carries parts]
  (let [next (into {} (keep (fn [[{:keys [name] :as carry} ps]] (when (:open (carry-kind carry)) [name (open-names ps)])))
                   (map vector carries parts))]
    (into {} (for [name (keys next)]
               [name (loop [seen #{}, [n & more] [name]]
                       (cond (nil? n) seen
                             (seen n) (recur seen more)
                             :else (recur (conj seen n) (into more (next n)))))]))))

(defn first-round
  "The carries with these names, of which nothing is known."
  [names]
  {:carries (mapv #(hash-map :name % :seen #{}) names)})

(defn next-round
  "A round of settling: from the `:carries` that a loop was checked with and
  the kinds of the parts it then has, those of the next check. `:settled?` says
  that they are the same.

  Every carry moves at once, and only to a wider kind. When none moves, those
  open ones are closed that wait for no other but those that wait for them.
  When none is left to close, a part that has no type or does not fit the
  others counts (`misfit`). What is open then waits for carries of loops
  around, and has their names in the last check. So the rounds end."
  [{:keys [carries last?] :as state} parts union]
  (let [kinds #(mapv carry-kind %)
        moved (mapv #(widened %1 %2 union) carries parts)
        reached (reached moved parts)
        final? (fn [name] (every? #(contains? (reached %) name) (reached name)))
        close (into #{} (filter final?) (keys reached))
        misfits (mapv misfit moved parts)]
    (cond last? (assoc state :settled? true)
          (not= (kinds moved) (kinds carries)) {:carries moved}
          (seq close) {:carries (mapv #(cond-> % (close (:name %)) (assoc :closed true)) moved)}
          (not= misfits moved) {:carries misfits}
          (seq reached) {:last? true
                         :carries (mapv #(cond-> % (reached (:name %)) (assoc :outside (into #{} (remove reached) (reached (:name %))))) moved)}
          :else (assoc state :settled? true))))

(defn carry-note
  "Why a settled carry of this kind is undecided, nil where that is no matter
  of the literal rule, or noted already."
  [{:keys [unknown]} parts]
  (cond (nil? unknown) nil
        (some #{{:unknown :refused}} parts) nil
        (and (not= :unsettled unknown) (some :lit parts)) :beside-unknown))

;; ================================================================
;; Kinds of tags, classes, values and hints
;; ================================================================

(def ^:private primitive-tag
  (into {} (map (fn [[tag c]] [c tag])) types/tag->java-class))

(def ^:private boxed-tag
  (into {} (map (fn [[tag c]] [c tag])) types/primitive-info))

(defn- open? [tag] (contains? '#{Object java.lang.Object java.lang.Number} tag))

(defn tag-class
  "The class a dispatch tag names, nil for `Object` and for no class."
  ^Class [tag]
  (or (types/tag->java-class tag)
      (try (let [c (types/tag->check-class tag false)] (when-not (= Object c) c))
           (catch Exception _ nil))))

(defn- fields-of
  "The declared fields of a value type, {name tag}."
  [tag]
  (get @inf/field-type-registry tag))

(defn tag-kind [tag]
  (let [tag (get types/boxed->primitive-tag tag tag)]
    (if (or (nil? tag) (= 'Number tag) (open? tag) (not (or (tag-class tag) (fields-of tag))))
      {:unknown :undeclared}
      {:tag tag})))

(defn declared-kind
  "The kind of a parameter from its annotation and dispatch tag."
  [annotation tag]
  (if-let [{:keys [param-tags ret-tag]} (types/annotation->fn-info annotation)]
    {:tag tag :arities [{:tags param-tags :ret ret-tag}]}
    (tag-kind tag)))

(defn class-tag
  "The dispatch tag of a class. A value type has its simple name."
  [^Class c]
  (let [simple (symbol (.getSimpleName c))]
    (cond (primitive-tag c) (primitive-tag c)
          (and (fields-of simple) (= c (tag-class simple))) simple
          :else (symbol (.getName c)))))

(defn class-kind
  "The kind of a value declared to be of class c. A boxed one may be nil."
  [^Class c]
  (if (or (boxed-tag c) (= Object c) (= Number c)) {:unknown :undeclared} {:tag (class-tag c)}))

(defn instance-kind
  "The kind of a value that is an instance of class c."
  [^Class c]
  (if-let [tag (boxed-tag c)] {:tag tag} (class-kind c)))

(defn value-kind [v] (if (nil? v) {:tag 'void} (instance-kind (class v))))

(defn collection-kind
  "The kind of the value of a vector, map or set in the source, else nil."
  [form]
  (cond (vector? form) {:tag 'clojure.lang.IPersistentVector}
        (map? form) {:tag 'clojure.lang.IPersistentMap}
        (set? form) {:tag 'clojure.lang.IPersistentSet}))

(defn hint-kind
  "The kind a `:tag` hint written in namespace `ns` declares."
  [ns tag]
  (let [c (if (class? tag) tag (mex/resolve-head ns tag))]
    (cond (class? c) (class-kind c)
          (symbol? tag) (tag-kind tag)
          :else {:unknown :undeclared})))

(defn class-field
  "The kind of the public field of class c with this name, nil for none."
  [^Class c field]
  (try (class-kind (.getType (.getField c (munge field)))) (catch NoSuchFieldException _ nil)))

(defn field-kind
  "The kind of field `field` of a value of kind `receiver`."
  [receiver field]
  (or (some-> (get (fields-of (:tag receiver)) field) tag-kind)
      (some-> (:tag receiver) tag-class (class-field field))
      {:unknown :field}))

(defn key-kind
  "The kind of the value under keyword k in a value of kind `receiver`: that
  of the field its type declares under exactly this key."
  [receiver k]
  (let [c (some-> (:tag receiver) tag-class)]
    (if (and (nil? (namespace k))
             (or (get (fields-of (:tag receiver)) (name k))
                 (and c (.isAssignableFrom clojure.lang.IRecord c))))
      (field-kind receiver (name k))
      {:unknown :key})))

(defn defaulted-kind
  "The kind of a field of kind `field` read with a default, as that of an `if`
  between both: the value of a class that declares the field may be nil. The
  field itself stays as it is, so a decimal does not fit one of integers."
  [{:keys [tag] :as field} default]
  (cond (:unknown field) field
        (:lit default) (cond (not (carrier? tag)) {:unknown :branches}
                             (holds? tag default) field
                             :else {:unknown :decimal-at-integer})
        (or (:unknown default) (= field default)) (if (:unknown default) default field)
        :else {:unknown :branches}))

;; ================================================================
;; Signatures
;; ================================================================

(defn hinted-arity
  "The arity a parameter vector with hints declares. Only a primitive hint is
  a typed parameter. `ret` is the hint that counts where the vector has none."
  [ns params ret]
  (let [fixed (take-while #(not= '& %) params)]
    {:tags (mapv #(let [t (:tag (meta %))] (if ('#{double long} t) t 'Object)) fixed)
     :least (when-not (= (count fixed) (count params)) (count fixed))
     :ret (:tag (hint-kind ns (or (:tag (meta params)) ret)))}))

(defn arity-signature
  "The signature of the one of `arities` that takes n operands, those of a
  rest parameter with a tag each. nil when there is none."
  [arities n definition]
  (when-let [{:keys [tags least ret]}
             (or (first (filter #(and (nil? (:least %)) (= n (count (:tags %)))) arities))
                 (first (filter #(and (:least %) (<= (:least %) n)) arities)))]
    {:tags (if least (vec (repeat n 'Object)) tags) :ret (tag-kind ret) :definition definition}))

(defn- executable-signatures [ms n ret]
  (for [^java.lang.reflect.Executable m ms :when (= n (.getParameterCount m))]
    {:tags (mapv #(or (boxed-tag %) (class-tag %)) (.getParameterTypes m)) :ret (ret m) :definition m}))

(defn method-signatures
  "The signatures of the methods of class c with this name and n parameters. A
  bridge is one of them only where it is all there is for its parameters, as for
  a public method of a class that is not public."
  [^Class c method static? n]
  (let [named (filter (fn [^java.lang.reflect.Method m]
                        (and (= method (.getName m)) (= static? (Modifier/isStatic (.getModifiers m)))))
                      (.getMethods c))
        parameters (fn [^java.lang.reflect.Method m] (vec (.getParameterTypes m)))
        written (into #{} (comp (remove #(.isBridge ^java.lang.reflect.Method %)) (map parameters)) named)]
    (vec (executable-signatures (remove (fn [^java.lang.reflect.Method m] (and (.isBridge m) (written (parameters m)))) named)
                                n (fn [^java.lang.reflect.Method m] (class-kind (.getReturnType m)))))))

(defn constructor-signatures [^Class c n]
  (executable-signatures (.getConstructors c) n (constantly {:tag (class-tag c)})))

(defn- template-tags
  "The parameter tags of a parametric template at operands of `kinds`. A
  variable that only literal values reach takes their fit at c."
  [{:keys [type-var-list annotations] :as template} kinds c]
  (let [tvs (set type-var-list)]
    (when-let [bound (dispatch/type-bindings annotations kinds tvs)]
      (let [open? (fn [[a k]] (and (tvs a) (:lit k) (not (contains? bound a))))
            met (group-by first (filter open? (map vector annotations kinds)))
            fits (for [[v pairs] met :let [k (joint (map second pairs))]]
                   [v (fit k (or c (default-carrier k)))])]
        (:tags (dispatch/template-signature template (into bound fits)))))))

(defn- method-tags [v n]
  (map :tags (get @(:raster.core/dispatch-table (meta v)) n)))

(defn takes-operands?
  "Whether the generic in v has a method or a template for n operands."
  [v n]
  (boolean (or (seq (method-tags v n)) (seq (dispatch/parametric-templates (symbol v) n)))))

(defn- generic-signatures [v kinds c]
  (let [n (count kinds)]
    (for [tags (concat (method-tags v n)
                       (keep #(template-tags % kinds c) (dispatch/parametric-templates (symbol v) n)))]
      {:tags tags})))

(defn selected-method
  "What dispatch answers for a call of the generic in v at operands of
  `kinds`, nil where it has no method or a tag is not known."
  [v kinds]
  (let [tags (mapv :tag kinds)]
    (when (every? some? tags)
      (dispatch/selected-method (symbol v) kinds (inf/registered-call-selection (symbol v) tags)))))

;; ================================================================
;; The carriers of a call's literal operands
;; ================================================================

(defn- accepts?
  "Whether a parameter of tag p takes an operand of tag `tag`. A generic
  widens an `int` to `long`. A `host` member takes what Clojure's compiler
  passes to it, and `:only` converts any carrier, as for a method without
  overloads. `Number` takes no carrier here: a method for numbers in general is
  not a method at the operands' carriers."
  [host p tag]
  (cond (or (nil? p) (open? p) (= p tag)) true
        (= :overloaded host) (Reflector/paramArgTypeMatch (or (tag-class p) Object) (or (tag-class tag) Object))
        (and (carrier? p) (carrier? tag)) (or (= :only host) (= '[int long] [tag p]))
        (carrier? tag) false
        :else (dispatch/accepts-tag? p tag)))

(defn- takes? [match {:keys [tags]} operands]
  (every? true? (map #(or (nil? %2) (match %1 %2)) tags operands)))

(defn- choose
  "The carrier of each literal operand (nil for the others) in one of
  `signatures`: its fit at c where a method has it, else the parameter all
  matching methods agree on, else its default carrier. Methods whose
  parameters are the typed operands' tags hide the others. Beside an unknown
  operand all methods must agree.
  `open` is the carrier for an `Object` parameter: `:meet` or `:hold`."
  [signatures kinds c {:keys [open host]}]
  (let [operands (map :tag kinds)
        matching (filter #(takes? (partial accepts? host) % operands) signatures)
        exact (filter #(takes? = % operands) matching)
        held (default-carrier (joint kinds))
        wish (fn [k] (fit k (or c held)))
        cell (fn [p k]
               (cond (not (:lit k)) :other
                     (carrier? p) (when (holds? p k) p)
                     (or (open? p) (= 'Number p)) (if (= :hold open) (default-carrier k) (wish k))))
        rows (distinct (filter #(every? some? %)
                               (map #(mapv cell (:tags %) kinds) (or (seq exact) matching))))
        row (when (seq rows)
              (apply mapv (fn [k & column]
                            (cond (some #{(wish k)} column) (wish k)
                                  (apply = column) (first column)
                                  (some #{(default-carrier k)} column) (default-carrier k)))
                     kinds rows))]
    (when (and (some #{row} rows) (or (= 1 (count rows)) (not-any? :unknown kinds)))
      (mapv #(when (carrier? %) %) row))))

(defn- operand-tags
  "The carriers operands of `kinds` are converted to in a call with one of
  the signatures that `signatures-at` gives at kinds and their carrier, nil
  where that is not decided. A literal value and typed ones that meet at a
  wider carrier (`fit`) all take it, unless a method takes them as they are."
  [signatures-at kinds options]
  (let [c (operand-carrier kinds)
        pick (fn [kinds c] (choose (signatures-at kinds c) kinds c options))
        tags (pick kinds c)
        met (when c (fit (joint kinds) c))
        widen? (and (not= c met)
                    (not= tags (mapv #(when (:lit %) (fit % c)) kinds))
                    (not-any? :unknown kinds) (not-any? element-of kinds))
        wide (map #(if (carrier? (:tag %)) {:tag met} %) kinds)]
    (or (when widen?
          (some->> (pick wide met) (mapv #(or %2 (:tag %1)) wide)))
        tags)))

(defn- decide
  "The decision about a call: the `:tags` its operands are converted to, the
  `:kind` of its value and the selected `:definition`, or the `:reason` why
  it is open. `answer` gives the kind and definition for operands of given
  kinds, nil where the call has no method for them."
  [signatures-at kinds options answer]
  (let [c (operand-carrier kinds)
        literal? (some :lit kinds)
        tags (when literal? (operand-tags signatures-at kinds options))
        found (when (or tags (not literal?))
                (answer (mapv #(if %1 {:tag %1} %2) (or tags (repeat nil)) kinds)))
        decimal-at-integer? (fn [k p] (and (= :decimal (:lit k)) (or (integral? c) (integral? p))))]
    (cond found (assoc found :tags tags)
          (some :unknown kinds) {:reason :beside-unknown}
          (some #(some true? (map decimal-at-integer? kinds (:tags %))) (signatures-at kinds c))
          {:reason :decimal-at-integer}
          :else {:reason :no-method})))

(defn literal-call?
  "Whether a call of literal values of `kinds` is one itself: its generic
  returns the operands' carrier at every carrier they all fit. `return`
  gives the result tag at a vector of tags."
  [return kinds]
  (let [cs (filter (fn [c] (every? #(holds? c %) kinds)) carriers)]
    (boolean (and (seq kinds) (every? :lit kinds) (seq cs)
                  (every? #(= % (return (vec (repeat (count kinds) %)))) cs)))))

(defn- may-take?
  "Whether a method with parameters of `tags` may take values of `kinds` when
  the call runs: a value of a class may be one of a class below it."
  [tags kinds]
  (let [below? (fn [^Class i ^Class c] (and (.isInterface i) (not (Modifier/isFinal (.getModifiers c)))))]
    (every? (fn [[p {:keys [tag]}]]
              (let [a (tag-class p), b (tag-class tag)]
                (or (nil? a) (nil? b) (accepts? nil p tag) (.isAssignableFrom b a) (below? a b) (below? b a))))
            (map vector tags kinds))))

(defn generic-decision
  "The decision about a call of the generic in v (`decide`), for which
  `select` answers as `selected-method` does. A call of literal values that is
  one has a literal `:kind`. Three outcomes stay apart: a method that
  declares no result has a `:definition` and no `:kind` that is known, operands
  of which a method may take the value or not have neither, and operands that
  no method takes are a `:reason`. All numbers or arrays need a method at their
  carriers, or one for numbers in general that declares its result."
  [v kinds select]
  (let [number? #(or (carrier? (:tag %)) (element-of %))]
    (if (literal-call? #(:return-tag (select (mapv tag-kind %))) kinds)
      (let [k (joint kinds)]
        {:kind k :definition (:definition (select (map (constantly {:tag (default-carrier k)}) kinds)))})
      (decide #(generic-signatures v %1 %2) kinds {:open :meet}
              (fn [kinds]
                (let [{:keys [tags return-tag definition] :as method} (select kinds)
                      kind (tag-kind return-tag)]
                  (when-not (if method
                              (and (:unknown kind) (some (comp carrier? :tag) kinds) (every? number? kinds) (some #{'Number} tags))
                              (and (every? :tag kinds)
                                   (not-any? #(may-take? (:tags %) kinds) (generic-signatures v kinds (operand-carrier kinds)))))
                    {:kind kind :definition definition})))))))

(defn- widens?
  "Whether a primitive of each class of a is one of b, or widens to it."
  [a b]
  (let [width {Byte/TYPE 0 Short/TYPE 1 Integer/TYPE 2 Long/TYPE 3 Float/TYPE 4 Double/TYPE 5}]
    (every? true? (map #(or (= %1 %2) (< (width %1 6) (width %2 0))) a b))))

(defn- selected-signature
  "The one of several `signatures` of a member that Clojure's compiler takes for
  operands of `classes`: that of these classes, the only one that takes them, or
  the most specific one. Where it refuses the call because several numbers take
  an operand, as `int` and `long` a `short`, it is the first that all of them
  widen to. nil where the member is selected when the call runs."
  [signatures classes]
  (let [parameters #(.getParameterTypes ^Executable (:definition %))
        fits? (fn [s] (every? true? (map #(Reflector/paramArgTypeMatch %1 %2) (parameters s) classes)))
        best (fn [better? signatures]
               (filter (fn [s] (every? #(or (= s %) (better? (parameters s) (parameters %))) signatures)) signatures))
        fitting (filter fits? signatures)]
    (some (fn [[signature & others]] (when-not others signature))
          [(filter #(= classes (vec (parameters %))) signatures)
           fitting
           (best #(Compiler/subsumes %1 %2) fitting)
           (best widens? (filter #(widens? classes (parameters %)) fitting))])))

(defn signature-decision
  "The decision about a call with one of `signatures` (`decide`), those of a
  host method, a constructor or a typed function. Among several an operand
  without a type counts as an `Object`, unless it may still get one. Then
  methods that disagree leave the value unknown."
  [signatures kinds]
  (let [overloaded? (next signatures)
        host (if overloaded? :overloaded :only)
        settled? #(not (or (:open %) (= :unsettled (:unknown %))))]
    (decide (constantly signatures) (mapv #(if (and overloaded? (:unknown %) (settled? %)) {:tag 'Object} %) kinds)
            {:open :hold :host host}
            (fn [kinds]
              (let [class-of (fn [{:keys [tag]}] (when-not (= 'void tag) (or (tag-class tag) Object)))
                    known? (every? :tag kinds)
                    selected (cond (not overloaded?) (first signatures)
                                   known? (selected-signature signatures (mapv class-of kinds)))
                    possible (cond selected [selected]
                                   known? signatures
                                   :else (filter #(takes? (partial accepts? host) % (map :tag kinds)) signatures))
                    [ret & others] (distinct (map :ret possible))]
                (cond-> {:kind (if (and ret (empty? others)) ret {:unknown :host-method})}
                  selected (assoc :definition (:definition selected))))))))

(defn arithmetic-decision
  "The decision about a call of the host arithmetic `method`: literal
  operands meet the typed ones as in a generic call, and the result is the
  bytecode compiler's. Beside an unknown operand it has a reason, and the
  kind of its value where any operand gives the same."
  [method kinds]
  (let [c (or (operand-carrier kinds) (when (every? :lit kinds) (default-carrier (joint kinds))))
        ;; A method for one carrier takes them where they meet.
        widen? (and c (= :operand (:result (arithmetic/host-methods method))) (some :lit kinds))
        tags (mapv #(cond (:lit %) (if c (fit % c) (default-carrier %))
                          (and widen? (carrier? (:tag %))) (fit (joint kinds) (:tag %))
                          :else (:tag %))
                   kinds)
        result (arithmetic/host-result method (map #(some-> % name keyword) tags))
        kind (case result nil {:unknown :operand} :bool {:tag 'boolean} {:tag (symbol (name result))})]
    (if (and (some :lit kinds) (some :unknown kinds))
      {:reason :beside-unknown :kind kind}
      {:tags (mapv #(when (carrier? %) %) tags) :kind kind})))
