(ns raster.compiler.passes.loops
  "Lower a validated ordered program (V2) to sequential loops in the
  `:sequential` dialect of the JVM route. No fusion and no storage plan:
  each equation is its own loop over an `int` index whose bound is read
  once, accumulators are primitive loop locals of their carrier, and each
  array result is a fresh primitive array of its extent, or the input
  array it is placed in.

  A region operation becomes the typed call of the method it denotes at
  its carrier (`scalar-op/method`), a `convert` the call of its declared
  conversion (`scalar-op/conversion-method`), and `select` an `if`. Its arms
  are computed before it, except a call of a mathematical function that only one
  of them needs (`places`). Size
  parameters are read from the input lengths before any loop, and every
  recorded equality is checked there. A decline is data."
  (:require [clojure.string :as str]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.ordered :as ir]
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

(defn- places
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
        at (group-by (comp (places lambda) second) locals)]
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

(defn- equation
  "Append the bindings of one equation to `out` and return `env` with its
  results bound."
  [{:keys [values sizes destinations]} out env [_ _ results [kind attrs reads lambda] :as eq]]
  (decline! (ir/line eq) {:declined :lowering :kind kind})
  (let [{:keys [identities dtypes order]} attrs
        extent (ir/line eq)
        dtypes (vec dtypes)
        k (count dtypes)
        param-dtypes (ir/parameter-dtypes values eq)
        out-dtypes (mapv (comp :dtype values) results)
        bind! (fn [id form]
                (let [s (stamp (gensym (prefix id)) (tag-of (values id)))]
                  (vswap! out conj s form) s))]
    (if (= :none extent)
      (into env (map vector results
                     (region out lambda param-dtypes (mapv (comp env first) reads) out-dtypes)))
      (let [rows (subvec results k)
            ;; A placed row is its input array: the loop stores into it.
            row-syms (mapv #(if-let [d (destinations %)]
                              (env d)
                              (bind! % (list (allocators (:dtype (values %)))
                                             (list 'clojure.core/int (extent-form sizes extent)))))
                           rows)
            n (gensym "n") i (stamp (gensym "i") 'int)
            carries (mapv #(stamp (gensym "c") (scalar-tags %)) dtypes)
            ;; Carries beyond the first leave the loop through one small
            ;; primitive array per carrier.
            spill (into {} (for [d (distinct (rest dtypes))
                                 :let [s (stamp (gensym (str "fin_" (name d))) (array-tags d))]]
                             (do (vswap! out conj s (list (allocators d) (count (filter #{d} (rest dtypes)))))
                                 [d s])))
            slots (vec (rest (reductions (fn [seen d] (update seen d (fnil inc -1))) {} (rest dtypes))))
            body (volatile! [])
            operands (mapv (fn [r d]
                             (if (ir/rank-zero? r)
                               (env (first r))
                               (let [s (stamp (gensym "x") (scalar-tags d))]
                                 (vswap! body conj s (if (vector? r) (list 'clojure.core/aget (env (first r)) i) (cast-to :long i)))
                                 s)))
                           reads (subvec param-dtypes k))
            outs (region body lambda param-dtypes (into carries operands) out-dtypes)
            right? (= :right order)
            step (list (if right? 'clojure.core/unchecked-dec-int 'clojure.core/unchecked-inc-int) i)
            stores (map (fn [row x d] (list 'clojure.core/aset row i (cast-to d x)))
                        row-syms (subvec outs k) (subvec out-dtypes k))
            exit (if (zero? k)
                   (first row-syms)
                   (apply list 'do
                          (concat (for [j (range 1 k) :let [d (dtypes j)]]
                                    (list 'clojure.core/aset (spill d) (get-in slots [(dec j) d]) (carries j)))
                                  [(first carries)])))
            loop-form
            (list 'let* [n (list 'clojure.core/int (extent-form sizes extent))]
                  (list 'loop*
                        (into [i (if right? (list 'clojure.core/unchecked-dec-int n) (list 'clojure.core/int 0))]
                              (mapcat (fn [c d x] [c (cast-to d (if (symbol? x) (env x) (literal d x)))])
                                      carries dtypes identities))
                        (list 'if (if right? (list 'clojure.core/>= i 0) (list 'clojure.core/< i n))
                              (list 'let* @body
                                    (apply list 'do (concat stores
                                                            [(apply list 'recur step (map cast-to dtypes (subvec outs 0 k)))])))
                              exit)))]
        (if (zero? k)
          (do (vswap! out conj (gensym "_loop") loop-form)
              (into env (map vector rows row-syms)))
          (let [first-end (bind! (first results) loop-form)
                ends (into [first-end]
                           (for [j (range 1 k) :let [d (dtypes j)]]
                             (bind! (results j) (list 'clojure.core/aget (spill d) (get-in slots [(dec j) d])))))]
            (into env (map vector results (into ends row-syms)))))))))

(defn- size-check [size expected actual inputs]
  (list 'if (list 'clojure.core/== expected actual) nil
        (list 'throw
              (list 'clojure.core/ex-info "Array length differs from the program size"
                    (list 'clojure.core/hash-map :reason :size :size (list 'quote size)
                          :lengths (list 'clojure.core/vector expected actual)
                          :inputs (list 'quote inputs))))))

(defn- bind-sizes
  "Each size parameter is the length of the first input that has it, read
  where it is used, as the route's own loops read it. Every other input of
  that size, and each concrete extent, is checked before any loop."
  [out values inputs env]
  (reduce (fn [{:keys [sizes first-input] :as acc} id]
            (let [[d] (:shape (values id))
                  length (list 'clojure.core/long (list 'clojure.core/alength (env id)))]
              (cond
                (nil? d) acc
                (and (symbol? d) (not (sizes d)))
                (-> acc (assoc-in [:sizes d] length) (assoc-in [:first-input d] id))
                :else
                (do (vswap! out conj (gensym "_size")
                            (size-check d (get sizes d d) length (filterv some? [(get first-input d) id])))
                    acc))))
          {:sizes {} :first-input {}} inputs))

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
  …}: `:rank` for a value of several axes, `:free-size` for a size no input fixes, `:lowering` for an equation
  this pass does not lower (over several axes or through a table), `:method` for an
  operation without its exact method. The form takes the program inputs as
  parameters in order. One output is returned as itself (a primitive
  scalar or array), several as a persistent vector. A row placed in an
  input (`:destinations`) is stored into that array, which is returned
  when the row is an output; see `alias-guards` for the entry check.
  Each iteration reads its elements before any store of that lane."
  [program]
  (let [[_ {:keys [inputs values destinations]} body outputs] (ir/validate! program)
        destinations (or destinations {})]
    (try
      (decline! (every? #(> 2 (count (:shape %))) (vals values)) {:declined :rank})
      (decline! (empty? (ir/free-sizes program))
                {:declined :free-size :sizes (ir/free-sizes program)})
      (let [inputs (mapv #(with-meta % nil) inputs)
            parameters (mapv (comp gensym prefix) inputs)
            arguments (zipmap inputs parameters)
            out (volatile! [])
            {:keys [sizes]} (bind-sizes out values inputs arguments)
            _ (alias-guards out values destinations inputs arguments)
            env (reduce (partial equation {:values values :sizes sizes :destinations destinations} out)
                        arguments body)
            result (if (= 1 (count outputs))
                     (env (first outputs))
                     (apply list 'clojure.core/vector (map env outputs)))]
        {:form (list 'let* @out result)
         :parameters parameters
         :param-env (into {} (map (fn [id] [(arguments id) (tag-of (values id))])) inputs)
         :return-tag (if (= 1 (count outputs)) (tag-of (values (first outputs))) 'Object)
         :dtype (or (ir/single-carrier program) :double)})
      (catch clojure.lang.ExceptionInfo e
        (if (contains? (ex-data e) :declined) (ex-data e) (throw e))))))
