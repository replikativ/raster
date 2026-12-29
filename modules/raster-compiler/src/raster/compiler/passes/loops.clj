(ns raster.compiler.passes.loops
  "Lower a validated ordered program (V2) to sequential loops in the
  `:sequential` dialect of the JVM route. Which loops there are, in which order, and which equations share them is said by
  `raster.compiler.passes.nest`. Indices are `int`, and bounds are read
  once. Accumulators are primitive loop locals of their carrier where the fold is the loop inside, and each
  array result is a fresh primitive array of its elements, or the input
  array it is placed in. A value of several axes is a flat array, the last axis fastest. One that is used in one round of a loop only is a number or
  an array for a round.

  A region operation becomes the typed call of the method it denotes at
  its carrier (`scalar-op/method`), a `convert` the call of its declared
  conversion (`scalar-op/conversion-method`), and `select` an `if`. Its arms
  are computed before it, except a call of a mathematical function that only one
  of them needs (`homes`). Size
  parameters are read from the input lengths before any loop, and every
  recorded equality is checked there. A decline is data."
  (:require [clojure.string :as str]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.affine :as affine]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.places :as places]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.nest :as nest]))

(defn- decline! [ok data]
  (when-not ok (throw (ex-info "Outside sequential lowering" data))))

(def ^:private scalar-tags {:double 'double :float 'float :long 'long})
(def ^:private array-tags {:double 'doubles :float 'floats :long 'longs})
(def ^:private allocators {:double 'clojure.core/double-array :float 'clojure.core/float-array :long 'clojure.core/long-array})

(defn- tag-of [{:keys [dtype shape]}]
  ((if (empty? shape) scalar-tags array-tags) dtype))

(defn- stamp
  "Carrier metadata for a generated local, as the walker stamps it: the
  compiler tag always, the host :tag for an array."
  [sym tag]
  (cond-> (vary-meta sym assoc :raster.type/tag tag)
    (#{'doubles 'floats 'longs} tag) (vary-meta assoc :tag tag)))

(defn- prefix
  "Begins the generated name for the program's `id`, which may be any symbol,
  as the JVM and the rest of the route accept it."
  [id]
  (str (str/replace (name id) #"[^A-Za-z0-9_]" "_") "_"))

(defn- cast-to [dtype x] (list (symbol "clojure.core" (name dtype)) x))

(defn- literal [dtype x]
  (case dtype :double (double x) :float (cast-to :float (double x)) :long (long x)))

(defn- call [{:keys [implementation-op typed-iface operation return-tag]} args]
  (util/make-invk (vary-meta implementation-op assoc :tag typed-iface) args
                  {:raster.op/original operation :raster.type/tag return-tag}))

(defn- homes
  "Where each local of a region is computed: the path of arms, each [select
  :yes] or [select :no], that holds all its uses, [] outside of any. An arm is
  followed only for a call of a mathematical function; a cheaper operation is
  computed ahead, so that the choice stays one of two numbers. Every operation
  is total, so where it is computed is no question of its meaning."
  [[_ _ [_ locals results]]]
  (let [shared (fn [a b] (mapv first (take-while (fn [[x y]] (= x y)) (map vector a b))))
        use! (fn [uses term path]
               (reduce (fn [uses x] (if (symbol? x) (update uses x #(if % (shared % path) path)) uses))
                       uses (tree-seq seq? seq term)))
        uses (reduce (fn [uses [_ name _ expr]]
                       (let [path (uses name [])]
                         (if (and (seq? expr) (= 'select (first expr)))
                           (let [[_ flag yes no] expr]
                             (-> uses (use! flag path) (use! yes (conj path [name :yes])) (use! no (conj path [name :no]))))
                           (use! uses expr path))))
                     (reduce #(use! %1 %2 []) {} results) (rseq locals))
        costly? (fn [[_ _ _ expr]] (some #(and (qualified-symbol? %) (scalar-op/library-call? %)) (tree-seq seq? seq expr)))
        followed (into #{[]} (comp (filter costly?) (mapcat #(reductions conj [] (uses (second %) [])))) locals)]
    (into {} (map (fn [[_ name]] [name (last (take-while followed (reductions conj [] (uses name []))))])) locals)))

(defn- region
  "Append the bindings of a checked region to `out` (a volatile vector of
  let* pairs). `args` are the forms bound to its parameters, `dtypes` the
  carriers of its parameters and `out-dtypes` of its results. Returns the
  result forms, each an atom."
  [out [_ params [_ locals results] :as lambda] dtypes args out-dtypes]
  (let [types (into (zipmap params dtypes) (map (fn [[_ name d]] [name d])) locals)
        at (group-by (comp (homes lambda) second) locals)]
    (letfn [(bind! [out base tag form]
              (if (or (symbol? form) (number? form))
                form
                (let [s (stamp (gensym base) tag)] (vswap! out conj s form) s)))
            (flag [out env a d]
              ;; The form of the test, true for the arm `yes`.
              (if-let [[compare x y] (when (and (seq? a) (scalar-op/comparison (first a))) a)]
                (let [c (ir/term-dtype types x)
                      m (scalar-op/comparison-method compare c)]
                  (decline! m {:declined :method :op compare :dtype c})
                  [(call m [(term out env x c) (term out env y c)]) true])
                [(list 'clojure.core/zero?
                       (cond (symbol? a) (env a)
                             (ir/literal? a) (literal (ir/literal-dtype a) a)
                             :else (bind! out "flag" (scalar-tags d) (term out env a d))))
                 false]))
            (choice [out env [_ a yes no] d arm]
              (let [[test positive?] (flag out env a d)
                    y (arm out env :yes yes)
                    n (arm out env :no no)]
                (if positive? (list 'if test y n) (list 'if test n y))))
            (term [out env x d]
              (cond (symbol? x) (env x)
                    (ir/literal? x) (literal d x)
                    :else
                    (let [[op a & more] x]
                      (case op
                        select (choice out env x d (fn [out env side x]
                                                     (bind! out (if (= :yes side) "yes" "no") (scalar-tags d) (term out env x d))))
                        convert (let [m (scalar-op/conversion-method a)]
                                  (decline! m {:declined :method :op 'convert :dtype (:from a) :conversion a})
                                  (call m [(term out env (first more) (:from a))]))
                        (let [m (scalar-op/method op d)]
                          (decline! m {:declined :method :op op :dtype d})
                          (call m (mapv #(term out env % d) (cons a more))))))))
            (block [out env path]
              (reduce (fn [env [_ name d expr]]
                        (assoc env name (bind! out (prefix name) (scalar-tags d) (value out env path name d expr))))
                      env (at path)))
            (value [out env path name d expr]
              (if (some #(at (conj path [name %])) [:yes :no])
                (choice out env expr d
                        (fn [_ env side x]
                          (let [inner (volatile! [])
                                env (block inner env (conj path [name side]))
                                x (term inner env x d)]
                            (if (seq @inner) (list 'let* @inner x) x))))
                (term out env expr d)))]
      (let [env (block out (zipmap params args) [])]
        (mapv (fn [x d] (bind! out "r" (scalar-tags d) (term out env x d))) results out-dtypes)))))

(defn- extent-form [sizes extent] (if (symbol? extent) (sizes extent) extent))

(defn- refusal [message & data]
  (list 'throw (list 'clojure.core/ex-info message (apply list 'clojure.core/hash-map data))))

(defn- elements-form
  "The number of elements of a value of several axes, `ir/most-elements` for as many or more."
  [sizes shape]
  (reduce (fn [p d] (let [s (stamp (gensym "elements") 'long)]
                      (list 'let* [s (list 'clojure.core/unchecked-multiply p d)] (list 'if (list 'clojure.core/< s ir/most-elements) s ir/most-elements))))
          (map #(if (integer? %) (long %) (sizes %)) shape)))

(def ^:private wide-op '{+ clojure.core/unchecked-add - clojure.core/unchecked-subtract * clojure.core/unchecked-multiply})
(def ^:private int-op '{clojure.core/unchecked-add clojure.core/unchecked-add-int clojure.core/unchecked-subtract clojure.core/unchecked-subtract-int
                        clojure.core/unchecked-multiply clojure.core/unchecked-multiply-int})

(defn- as-int
  "The form of 64 bits as one of 32, which is the same number if that is a place in an array."
  [form]
  (let [[op & args] (when (seq? form) form)]
    (cond (int-op op) (list* (int-op op) (map as-int args))
          (= 'clojure.core/long op) (first args)
          :else (list 'clojure.core/unchecked-int form))))

;; A scope is what is being written in some loops: the volatile vectors of bindings of each, outermost first, in `:bodies`, and their axes. `known`, a
;; volatile map, has the names that can be used in a loop further outside, with the number of loops around them, and what has a name.

(defn- inner [scope axis] (-> scope (update :bodies conj (volatile! [])) (update :axes conj axis)))
(defn- body [scope] (peek (:bodies scope)))
(defn- depth [scope] (count (:axes scope)))

(defn- bind! [scope base tag form] (let [s (stamp (gensym base) tag)] (vswap! (body scope) conj s form) s))
(defn- do! [scope form] (vswap! (body scope) conj (gensym "_do") form) nil)

(defn- level
  "The number of loops that a form needs around it."
  [{:keys [known] :as scope} form]
  (transduce (comp (filter #(and (simple-symbol? %) (not= 'if %))) (map #(get @known % (depth scope)))) max 0 (tree-seq seq? seq form)))

(defn- lift!
  "The name of a form in the outermost loop where it can be computed, which has at least `least` loops around. A processor does not have to do it
  in each round, and the compiler of the JVM cannot see that a load gives the same number after a store. The same form has one name in a loop."
  [{:keys [known bodies] :as scope} base tag form least]
  (let [k (max least (level scope form)) body (bodies k) [s there] (if (symbol? form) [form body] (get @known form))]
    (if (identical? body there) s
        (let [s (stamp (gensym base) tag)]
          (vswap! body conj s form)
          (vswap! known assoc s k form [s body])
          s))))

(defn- index-backend
  "The operations of `places/place` in forms of 64 bits, whose bindings and checks go to the scope.
  `number` gives the form of an axis or a size, and `extent` that of a dimension."
  [{:keys [values where]} axes env number extent scope]
  {:axes axes :values values :where where
   :atom number :extent extent
   :op (fn [op a b] (let [form (list (wide-op op) a b)] (if (< (level scope form) (depth scope)) (lift! scope "e" 'long form 0) form)))
   :bind (fn [form] (lift! scope "e" 'long form 0))
   ;; An index of a table is checked in the round that uses it, and no other.
   :load (fn [x offset] (bind! scope "t" (scalar-tags (:dtype (values x))) (if (some? offset) (list 'clojure.core/aget (env x) (as-int offset)) (env x))))
   :within (fn [a b] [(list 'clojure.core/<= 0 a) (list 'clojure.core/< a b)])
   :small (fn [a] [(list 'clojure.core/< (- ir/most-elements) a) (list 'clojure.core/< a ir/most-elements)])
   :check (fn [conditions x]
            (do! scope (reduce (fn [then c] (list 'if c then (refusal "An index is out of range" :reason :index :value (list 'quote x))))
                               nil (reverse conditions))))})

(defn- group
  "Append the bindings of a group of equations (`raster.compiler.passes.nest`) to `out`: its loops, as the tree says. Returns `env` with the results that others read."
  [program {:keys [sizes destinations where] :as facts} out env group]
  (let [{:keys [equations tree values places]} (nest/rooms program group)
        facts (assoc facts :values values)
        dtype-of (comp :dtype values)
        array? #(seq (:shape (values %)))
        known (volatile! (into {} (comp (mapcat #(tree-seq seq? seq %)) (filter simple-symbol?) (map (fn [x] [x 0]))) (concat (vals env) (vals sizes))))
        out {:bodies [out] :axes [] :known known}
        axes (into {} (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs))) equations)
        ;; A placed row is its input array: the loop stores into it.
        arrays (into {} (for [[_ _ ys] equations, y ys :when (array? y) :let [{:keys [dtype shape] :as value} (values y)]]
                          [y (or (env (destinations y))
                                 (bind! out (prefix y) (tag-of value)
                                        (list (allocators dtype) (list 'clojure.core/int (if (next shape) (elements-form sizes shape) (extent-form sizes (first shape)))))))]))
        env (into env arrays)
        _ (vswap! known into (map (fn [x] [x 0])) (vals arrays))
        ;; The extents and the sizes in index expressions are read once.
        bounds (into {} (for [d (distinct (vals axes))]
                          [d (if (symbol? d) (lift! out "n" 'int (list 'clojure.core/int (sizes d)) 0) (list 'clojure.core/int d))]))
        indices (into {} (for [i (keys axes)] [i (stamp (gensym "i") 'int)]))
        ;; A dimension is a size, also where an axis has its name.
        extent (fn [x] (if (integer? x) (long x) (if-let [n (bounds x)] (cast-to :long n) (sizes x))))
        number (fn [x] (if-let [i (indices x)] (cast-to :long i) (extent x)))
        ;; A loop over the axis i in the scope. `step` gives the last form of its body from the scope in it and a function that goes on.
        over-axis (fn [scope [x n :as axis] down? carried exit step]
                    (let [i (indices x) n (bounds n) scope (inner scope axis)
                          _ (vswap! known assoc i (depth scope))
                          end (step scope (fn [xs] (apply list 'recur (list (if down? 'clojure.core/unchecked-dec-int 'clojure.core/unchecked-inc-int) i) xs)))]
                      (list 'loop* (into [i (if down? (list 'clojure.core/unchecked-dec-int n) (list 'clojure.core/int 0))] carried)
                            (list 'if (if down? (list 'clojure.core/>= i 0) (list 'clojure.core/< i n))
                                  (list 'let* @(body scope) end)
                                  exit))))
        ;; What each equation computes at a point, by the kind of the leaf.
        written
        (fn [[_ id results [_ {:keys [over identities order dtypes] :as attrs} reads lambda] :as eq]]
          (let [k (count dtypes)
                param-dtypes (ir/parameter-dtypes values eq)
                out-dtypes (mapv dtype-of results)
                ;; Carries beyond the first leave a loop through one small
                ;; primitive array per carrier.
                slots (vec (rest (reductions (fn [seen d] (update seen d (fnil inc -1))) {} (rest dtypes))))
                spill (when (some #{[:fold id]} (tree-seq vector? seq tree))
                        (into {} (for [d (distinct (rest dtypes))]
                                   [d (bind! out (str "fin_" (name d)) (array-tags d) (list (allocators d) (count (filter #{d} (rest dtypes)))))])))
                spilled (fn [j] (let [d (dtypes j)] [(spill d) (get-in slots [(dec j) d])]))
                backend (fn [scope env] (index-backend facts (ir/axes-of attrs) env number extent scope))
                ;; An element at the place of a loop needs no arithmetic.
                offset (fn [scope env x at]
                         (if (and (= 1 (count at)) (indices (first at)))
                           (indices (first at))
                           (as-int (:offset (places/place (backend scope env) x at false)))))
                ;; How many loops a read needs around it: those that prove that its place exists. The values of this group are there in their round only.
                needs (fn [{:keys [axes] :as scope} x at]
                        (if (or (arrays x) (seq (mapcat ir/tables at))) (depth scope)
                            (first (filter (fn [k] (and (<= (level scope (map #(indices % %) (flatten at))) k)
                                                        (every? true? (map (fn [e d] (affine/within? where (subvec axes 0 k) e d)) at (:shape (values x))))))
                                           (concat (range (depth scope)) [(depth scope)])))))
                operand (fn [scope env r d]
                          (let [x (when (vector? r) (first r))]
                            (cond (ir/rank-zero? r) (env x)
                                  (not x) (bind! scope "x" (scalar-tags d) (places/index (backend scope env) r))
                                  (= 2 (count r)) (lift! scope "x" (scalar-tags d) (list 'clojure.core/aget (env x) (offset scope env x (second r))) (or (needs scope x (second r)) (depth scope)))
                                  :else (let [{:keys [offset inside]} (places/place (backend scope env) x (second r) true)]
                                          (bind! scope "x" (scalar-tags d)
                                                 (reduce (fn [form c] (list 'if c form (literal d (nth r 2))))
                                                         (list 'clojure.core/aget (env x) (as-int offset))
                                                         (reverse (apply concat inside))))))))
                point (fn [scope env carries]
                        (let [args (into carries (mapv (partial operand scope env) reads (subvec param-dtypes k)))] (region (body scope) lambda param-dtypes args out-dtypes)))
                load (fn [scope env y] (bind! scope "c" (scalar-tags (dtype-of y)) (list 'clojure.core/aget (env y) (offset scope env y (places y)))))
                ;; The environment with the results: a number has a name, and an element is stored.
                store (fn [scope env ys xs]
                        (reduce (fn [env [y x]]
                                  (if (array? y)
                                    (do (do! scope (list 'clojure.core/aset (env y) (offset scope env y (places y)) (cast-to (dtype-of y) x))) env)
                                    (assoc env y x)))
                                env (map vector ys xs)))
                start (fn [env] (mapv (fn [d x] (cast-to d (if (symbol? x) (env x) (literal d x)))) dtypes identities))
                ends (fn [scope form]
                       (into [(bind! scope "c" (scalar-tags (first dtypes)) form)]
                             (for [j (range 1 k)] (bind! scope "c" (scalar-tags (dtypes j)) (apply list 'clojure.core/aget (spilled j))))))
                ;; The first carry after the loops over `axes` from the forms `initial`. The others are in `spill`.
                fold (fn fold [scope env [axis & more] initial]
                       (let [carries (mapv #(stamp (gensym "c") (scalar-tags %)) dtypes)
                             exit (apply list 'do (concat (for [j (range 1 k) :let [[array at] (spilled j)]] (list 'clojure.core/aset array at (carries j)))
                                                          [(first carries)]))]
                         (over-axis scope axis (= :right order) (interleave carries initial) exit
                                    (fn [scope go-on]
                                      (go-on (if more
                                               (ends scope (fold scope env more carries))
                                               (let [outs (point scope env carries)]
                                                 (store scope env (drop k results) (drop k outs))
                                                 (map cast-to dtypes outs))))))))]
            {:point (fn [scope env] (store scope env results (point scope env [])))
             :fold (fn [scope env] (store scope env (take k results) (ends scope (fold scope env over (start env)))))
             :start (fn [scope env] (store scope env results (start env)))
             :step (fn [scope env] (store scope env results (point scope env (mapv (partial load scope env) results))))
             :add (fn [scope env]
                    (let [[y] results d (dtype-of y) add (scalar-op/method scalar-op/accumulation d)
                          _ (decline! add {:declined :method :op scalar-op/accumulation :dtype d})
                          [x] (point scope env [])
                          at (bind! scope "at" 'int (offset scope env y (places y)))]
                      (do! scope (list 'clojure.core/aset (env y) at (call add [(list 'clojure.core/aget (env y) at) x])))
                      env))}))
        leaves (into {} (map (juxt second written)) equations)
        emit (fn emit [scope env [tag x order & more]]
               (if (= :for tag)
                 (do (do! scope (over-axis scope x (= :down order) [] (first (vals arrays)) (fn [scope go-on] (reduce (partial emit scope) env more) (go-on []))))
                     env)
                 ((get-in leaves [x tag]) scope env)))]
    (reduce (partial emit out) env tree)))

(defn- size-check [size expected actual inputs]
  (list 'if (list 'clojure.core/== expected actual) nil
        (refusal "Array length differs from the program size"
                 :reason :size :size (list 'quote size)
                 :lengths (list 'clojure.core/vector expected actual)
                 :inputs (list 'quote inputs))))

(defn- bind-sizes
  "Each size parameter is the length of the first input with that one axis, read
  where it is used, as the route's own loops read it, or a number that the caller gives (`given`). Every other input of
  that size, and each concrete extent, is checked before any loop, and so is that every value
  of several axes has as many elements as a Java array may, and the relations `where` of the sizes."
  [out values where inputs given env]
  (let [check! (fn [form] (vswap! out conj (gensym "_size") form))
        length (fn [id] (list 'clojure.core/long (list 'clojure.core/alength (env id))))
        given (into {} (map (fn [[size x]]
                              (check! (list 'if (list 'clojure.core/<= 0 x) (list 'if (list 'clojure.core/< x ir/most-elements) nil (refusal "Not a size" :reason :size :size (list 'quote size) :given x))
                                            (refusal "Not a size" :reason :size :size (list 'quote size) :given x)))
                              [size x]))
                    given)
        {:keys [sizes]}
        (reduce (fn [{:keys [sizes first-input] :as acc} id]
                  (let [[d & more] (:shape (values id))]
                    (cond
                      (or (nil? d) more) acc
                      (and (symbol? d) (not (sizes d)))
                      (-> acc (assoc-in [:sizes d] (length id)) (assoc-in [:first-input d] id))
                      :else
                      (do (check! (size-check d (get sizes d d) (length id) (filterv some? [(get first-input d) id])))
                          acc))))
                {:sizes given :first-input {}} inputs)
        number (fn number [e] (cond (integer? e) (long e)
                                    (symbol? e) (sizes e)
                                    :else (reduce (partial list ('{+ clojure.core/unchecked-add - clojure.core/unchecked-subtract * clojure.core/unchecked-multiply} (first e)))
                                                  (map number (rest e)))))
        wide (filter #(next (:shape (values %))) (keys values))]
    (doseq [[op a b :as relation] where]
      (check! (list 'if (list ('{<= clojure.core/<= = clojure.core/==} op) (number a) (number b)) nil
                    (refusal "The sizes are not as the program needs them" :reason :size :size (list 'quote relation)))))
    (doseq [shape (distinct (map #(:shape (values %)) wide))]
      (check! (list 'if (list 'clojure.core/< (elements-form sizes shape) ir/most-elements) nil
                    (refusal "More elements than an array may have" :reason :size :size (list 'quote shape)))))
    (doseq [id inputs :when (next (:shape (values id)))]
      (check! (size-check (:shape (values id)) (elements-form sizes (:shape (values id))) (length id) [id])))
    {:sizes sizes}))

(defn- alias-guards
  "Before any loop, throw {:reason :alias} when a destination is the same
  object as another array input. The rule names inputs only, never who
  reads them or when, so a rewrite of the body cannot change which calls
  are accepted (numerical-model.md, section 3). Arrays of different
  dtypes are never the same object."
  [out values destinations inputs env]
  (doseq [d inputs
          :when (some #{d} (vals destinations))
          x inputs
          :when (and (not= x d) (seq (:shape (values x)))
                     (= (:dtype (values x)) (:dtype (values d))))]
    (vswap! out conj (gensym "_alias")
            (list 'if (list 'clojure.core/identical? (env x) (env d))
                  (list 'throw
                        (list 'clojure.core/ex-info "A destination is the same array as another input"
                              (list 'clojure.core/hash-map :reason :alias
                                    :destination (list 'quote d) :input (list 'quote x))))
                  nil))))

(defn lower
  "Lower a valid ordered program to a :sequential form for the JVM route.
  Returns {:form :parameters :param-env :return-tag :dtype}, or {:declined
  …}: `:method` for an
  operation without its exact method, `:checked-write` for a program that writes an input and
  reads through a table, whose check may come after the write. The form takes the program inputs as
  parameters in order, and then the sizes that no array of one axis has (`ir/given-sizes`). One output is returned as itself (a primitive
  scalar or array), several as a persistent vector. A row placed in an
  input (`:destinations`) is stored into that array, which is returned
  when the row is an output; see `alias-guards` for the entry check.
  Each iteration reads its elements before any store of that lane."
  [program]
  (let [[_ {:keys [inputs values destinations where]} body outputs] (ir/validate! program)
        destinations (or destinations {})]
    (try
      (decline! (or (empty? destinations) (not-any? ir/checks-index? body)) {:declined :checked-write})
      (let [inputs (mapv #(with-meta % nil) inputs)
            arguments (zipmap inputs (mapv (comp gensym prefix) inputs))
            given (mapv (fn [size] [size (stamp (gensym (prefix size)) 'long)]) (ir/given-sizes program))
            out (volatile! [])
            {:keys [sizes]} (bind-sizes out values where inputs given arguments)
            _ (alias-guards out values destinations inputs arguments)
            env (reduce (partial group program {:where where :sizes sizes :destinations destinations} out)
                        arguments (nest/plan program))
            result (if (= 1 (count outputs))
                     (env (first outputs))
                     (apply list 'clojure.core/vector (map env outputs)))]
        {:form (list 'let* @out result)
         :parameters (into (mapv arguments inputs) (map second) given)
         :param-env (into (into {} (map (fn [[_ x]] [x 'long])) given) (map (fn [id] [(arguments id) (tag-of (values id))])) inputs)
         :return-tag (if (= 1 (count outputs)) (tag-of (values (first outputs))) 'Object)
         :dtype (or (ir/single-carrier program) :double)})
      (catch clojure.lang.ExceptionInfo e
        (if (contains? (ex-data e) :declined) (ex-data e) (throw e))))))
