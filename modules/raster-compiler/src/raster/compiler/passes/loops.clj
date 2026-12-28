(ns raster.compiler.passes.loops
  "Lower a validated ordered program (V2) to sequential loops in the
  `:sequential` dialect of the JVM route. No fusion and no storage plan:
  each equation is its own nest of loops over `int` indices whose bounds are read
  once, in the order of its axes. Accumulators are primitive loop locals of their carrier, and each
  array result is a fresh primitive array of its elements, or the input
  array it is placed in. A value of several axes is a flat array, the last axis fastest.

  A region operation becomes the typed call of the method it denotes at
  its carrier (`scalar-op/method`), a `convert` the call of its declared
  conversion (`scalar-op/conversion-method`), and `select` an `if`. Its arms
  are computed before it, except a call of a mathematical function that only one
  of them needs (`homes`). Size
  parameters are read from the input lengths before any loop, and every
  recorded equality is checked there. A decline is data."
  (:require [clojure.string :as str]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.places :as places]
            [raster.compiler.ir.scalar-op :as scalar-op]))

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

(defn- index-backend
  "The operations of `places/place` in forms of 64 bits, whose bindings and checks go to the volatile `out`.
  `number` gives the form of an axis or a size, and `extent` that of a dimension."
  [{:keys [values where]} axes env number extent out]
  (let [bind (fn [prefix tag form] (let [s (stamp (gensym prefix) tag)] (vswap! out conj s form) s))]
    {:axes axes :values values :where where
     :atom number :extent extent
     :op (fn [op a b] (list ('{+ clojure.core/unchecked-add - clojure.core/unchecked-subtract * clojure.core/unchecked-multiply} op) a b))
     :bind (partial bind "e" 'long)
     :load (fn [x offset] (bind "t" (scalar-tags (:dtype (values x)))
                                (if (some? offset) (list 'clojure.core/aget (env x) (list 'clojure.core/unchecked-int offset)) (env x))))
     :within (fn [a b] [(list 'clojure.core/<= 0 a) (list 'clojure.core/< a b)])
     :small (fn [a] [(list 'clojure.core/< (- ir/most-elements) a) (list 'clojure.core/< a ir/most-elements)])
     :check (fn [conditions x]
              (vswap! out conj (gensym "_index")
                      (reduce (fn [then c] (list 'if c then (refusal "An index is out of range" :reason :index :value (list 'quote x))))
                              nil (reverse conditions))))}))

(defn- equation
  "Append the bindings of one equation to `out` and return `env` with its
  results bound."
  [{:keys [values sizes destinations] :as facts} out env [_ _ results [kind {:keys [axes over identities order to] :as attrs} reads lambda] :as eq]]
  (let [dtypes (vec (:dtypes attrs))
        k (count dtypes)
        all (ir/axes-of attrs)
        param-dtypes (ir/parameter-dtypes values eq)
        out-dtypes (mapv (comp :dtype values) results)
        shapes (mapv (comp :shape values) results)
        array? (fn [j] (seq (shapes j)))
        bind! (fn [id form]
                (let [s (stamp (gensym (prefix id)) (tag-of (values id)))]
                  (vswap! out conj s form) s))
        ;; A placed row is its input array: the loop stores into it.
        arrays (mapv (fn [j id]
                       (when (array? j)
                         (or (env (destinations id))
                             (bind! id (list (allocators (:dtype (values id)))
                                             (list 'clojure.core/int (if (next (shapes j)) (elements-form sizes (shapes j))
                                                                         (extent-form sizes (first (shapes j))))))))))
                     (range) results)
        ;; The extents and the sizes in index expressions are read once.
        bounds (into {} (for [d (distinct (map second all))]
                          [d (if (symbol? d)
                               (let [s (stamp (gensym "n") 'int)] (vswap! out conj s (list 'clojure.core/int (sizes d))) s)
                               (list 'clojure.core/int d))]))
        indices (into {} (for [[i] all] [i (stamp (gensym "i") 'int)]))
        ;; A dimension is a size, also where an axis has its name.
        extent (fn [x] (if (integer? x) (long x) (if-let [n (bounds x)] (cast-to :long n) (sizes x))))
        number (fn [x] (if-let [i (indices x)] (cast-to :long i) (extent x)))
        ;; Carries beyond the first leave a loop through one small
        ;; primitive array per carrier.
        spill (into {} (for [d (distinct (rest dtypes))
                             :let [s (stamp (gensym (str "fin_" (name d))) (array-tags d))]]
                         (do (vswap! out conj s (list (allocators d) (count (filter #{d} (rest dtypes)))))
                             [d s])))
        slots (vec (rest (reductions (fn [seen d] (update seen d (fnil inc -1))) {} (rest dtypes))))
        spilled (fn [j] (let [d (dtypes j)] [(spill d) (get-in slots [(dec j) d])]))
        ;; An element at the place of the innermost loop needs no arithmetic.
        offset (fn [body x at]
                 (if (and (= 1 (count at)) (indices (first at)))
                   (indices (first at))
                   (list 'clojure.core/unchecked-int (:offset (places/place (index-backend facts all env number extent body) x at false)))))
        operand (fn [body r d]
                  (let [backend (index-backend facts all env number extent body)
                        x (when (vector? r) (first r))
                        bind (fn [form] (let [s (stamp (gensym "x") (scalar-tags d))] (vswap! body conj s form) s))]
                    (cond (ir/rank-zero? r) (env x)
                          (not x) (bind (places/index backend r))
                          (= 2 (count r)) (bind (list 'clojure.core/aget (env x) (offset body x (second r))))
                          :else (let [{:keys [offset inside]} (places/place backend x (second r) true)]
                                  (bind (reduce (fn [form c] (list 'if c form (literal d (nth r 2))))
                                                (list 'clojure.core/aget (env x) (list 'clojure.core/unchecked-int offset))
                                                (reverse (apply concat inside))))))))
        ;; What a point computes, after the bindings that go to `body`.
        point (fn [body carries]
                (region body lambda param-dtypes (into carries (mapv (partial operand body) reads (subvec param-dtypes k))) out-dtypes))
        store (fn [body j at x] (list 'clojure.core/aset (arrays j) (offset body (results j) at) (cast-to (out-dtypes j) x)))
        ;; A loop over the axis i. `step` gives its body from a function that goes on.
        over-axis (fn [[i n] right? carried exit step]
                    (let [i (indices i) n (bounds n)]
                      (list 'loop* (into [i (if right? (list 'clojure.core/unchecked-dec-int n) (list 'clojure.core/int 0))] carried)
                            (list 'if (if right? (list 'clojure.core/>= i 0) (list 'clojure.core/< i n))
                                  (step (fn [xs] (apply list 'recur (list (if right? 'clojure.core/unchecked-dec-int 'clojure.core/unchecked-inc-int) i) xs)))
                                  exit))))
        ;; The nest of `axes` around the statements that `inside` gives for a volatile of bindings.
        nest (fn nest [[axis & more] inside]
               (over-axis axis false [] (some identity arrays)
                          (fn [go-on]
                            (if more
                              (list 'let* [(gensym "_loop") (nest more inside)] (go-on []))
                              (let [body (volatile! []) statements (inside body)]
                                (list 'let* @body (apply list 'do (concat statements [(go-on [])]))))))))
        around (fn [axes inside]
                 (if (seq axes)
                   (vswap! out conj (gensym "_loop") (nest axes inside))
                   (doseq [statement (inside out)] (vswap! out conj (gensym "_store") statement))))
        right? (= :right order)
        ;; The first carry after the loops over `axes` from the forms `initial`. The others are in `spill`.
        fold (fn fold [[axis & more] initial]
               (let [carries (mapv #(stamp (gensym "c") (scalar-tags %)) dtypes)
                     exit (apply list 'do (concat (for [j (range 1 k) :let [[array at] (spilled j)]] (list 'clojure.core/aset array at (carries j)))
                                                  [(first carries)]))]
                 (over-axis axis right? (interleave carries initial) exit
                            (fn [go-on]
                              (let [body (volatile! [])]
                                (if more
                                  (let [ends (mapv #(stamp (gensym "c") (scalar-tags %)) dtypes)]
                                    (vswap! body conj (first ends) (fold more carries))
                                    (doseq [j (range 1 k)] (vswap! body conj (ends j) (apply list 'clojure.core/aget (spilled j))))
                                    (list 'let* @body (go-on ends)))
                                  (let [outs (point body carries)
                                        stores (mapv #(store body % (mapv first all) (outs %)) (range k (count results)))]
                                    (list 'let* @body (apply list 'do (concat stores [(go-on (map cast-to dtypes (subvec outs 0 k)))]))))))))))
        initial (mapv (fn [d x] (cast-to d (if (symbol? x) (env x) (literal d x)))) dtypes identities)
        results-in (fn [env ids xs] (into env (map vector ids xs)))]
    (cond
      (and (= 'map kind) (empty? all)) (results-in env results (point out []))
      (= 'map kind)
      (do (around all (fn [body] (let [outs (point body [])] (mapv #(store body % (mapv first all) (outs %)) (range (count results))))))
          (results-in env results arrays))
      (= 'scatter-add kind)
      (let [d (first out-dtypes) add (scalar-op/method scalar-op/accumulation d)]
        (decline! add {:declined :method :op scalar-op/accumulation :dtype d})
        (around all (fn [body]
                      (let [[x] (point body [])
                            place (offset body (first results) to)
                            at (stamp (gensym "at") 'int)]
                        (vswap! body conj at place)
                        [(list 'clojure.core/aset (first arrays) at (call add [(list 'clojure.core/aget (first arrays) at) x]))])))
        (results-in env results arrays))
      (empty? axes)
      (let [first-end (bind! (first results) (fold over initial))
            ends (into [first-end] (for [j (range 1 k)] (bind! (results j) (apply list 'clojure.core/aget (spilled j)))))]
        (results-in env results (into ends (subvec arrays k))))
      :else
      (do (around axes (fn [body]
                         (let [ends (mapv #(stamp (gensym "c") (scalar-tags %)) dtypes)]
                           (vswap! body conj (first ends) (fold over initial))
                           (doseq [j (range 1 k)] (vswap! body conj (ends j) (apply list 'clojure.core/aget (spilled j))))
                           (mapv #(store body % (mapv first axes) (ends %)) (range k)))))
          (results-in env results arrays)))))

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
            env (reduce (partial equation {:values values :where where :sizes sizes :destinations destinations} out)
                        arguments body)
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
