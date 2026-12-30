(ns raster.compiler.ir.index-algebra
  "Mixed-radix index forms and the injectivity facts a store contract needs.

   A map index `idx` over `[0, N)` is decomposed into digits by a `quot`/`rem` chain and
   re-assembled into a store index by an affine form over those digits. `index-form` recovers
   that structure from region locals; `injective?` proves the form maps distinct work items to
   distinct addresses, and `disjoint-offsets?` proves several stores of one region never
   collide. Every proof is a sufficient condition over symbolic extents: it either succeeds or
   declines, it never guesses.

   Extents are compared as monomials: an integer constant times a multiset of non-negative
   symbolic factors. `(quot e 2)` becomes an opaque factor that remembers `2·factor ≤ e`, which
   is exactly the fact a half-dimension layout needs.

   See .internal/design/index_algebra.md for the derivation."
  (:require [clojure.set :as set]
            [clojure.string :as str]
            [clojure.walk]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.compiler.ir.scalar-range :as scalar-range]
            [raster.compiler.passes.scalar.effects :as effects]))

(def ^:private quotients
  '#{quot clojure.core/quot rem clojure.core/rem mod clojure.core/mod})

;; ---------------------------------------------------------------------------------------------
;; What the algebra may take as an integer of the ring

(defn- carrier [expression]
  (or (effects/integer-tag expression {})
      (when (instance? clojure.lang.IObj expression) (types/sym-type-tag expression))))

(defn- ring-operation
  "`[operator operands]` of an operation that the ring has, else nil."
  [expression]
  (let [operation (when (seq? expression) (descriptor/semantic-op expression))
        [argument :as arguments] (when operation (descriptor/call-args expression))]
    (cond (empty? arguments) nil
          (descriptor/increment-op? operation) [:+ [argument 1]]
          (descriptor/decrement-op? operation) [:- [argument 1]]
          (descriptor/addition-op? operation) [:+ arguments]
          (descriptor/multiplication-op? operation) [:* arguments]
          (descriptor/subtraction-op? operation) [:- (if (next arguments) arguments [0 argument])])))

(defn- narrow?
  "Whether an operation computes in `int`. The typed program says so on the
  operation. One without a type is made by the compiler, or is Clojure's, and
  gives a `long` also over `int` operands."
  [expression]
  (or (= 'int (carrier expression))
      (str/ends-with? (name (descriptor/semantic-op expression)) "-int")))

(declare interval)

(defn- ring-interval
  "The interval of the numbers that the ring gives for an operation."
  [[operator operands]]
  (reduce #(scalar-range/arithmetic operator [%1 %2]) (map interval operands)))

(defn- interval
  "The interval of an integer expression. A name has every value of its type."
  [expression]
  (let [operation (when (seq? expression) (descriptor/semantic-op expression))
        ring (ring-operation expression)
        all (scalar-range/for-dtype (if (= 'int (carrier expression)) :int :long))
        range (cond (integer? expression) {:lower expression :upper expression}
                    (descriptor/cast-op? operation) (interval (first (descriptor/call-args expression)))
                    ring (ring-interval ring))]
    (if (and range (<= (:lower all) (:lower range)) (<= (:upper range) (:upper all))) range all)))

(defn exact?
  "Whether an operation gives the number that the ring gives. An operation or a
  cast that wraps has to be proved too small for that. A checked one gives the
  number or fails; here only one that always fails is refused, and what is lost
  is the error of an index beyond the type. A conversion of a floating point
  number is another number."
  [expression]
  (let [operation (descriptor/semantic-op expression)
        ring (ring-operation expression)
        within? (fn [range type] (boolean (scalar-range/contained-in-dtype? range type)))
        meets? (fn [range type] (let [all (scalar-range/for-dtype type)]
                                  (and (<= (:lower range) (:upper all)) (<= (:lower all) (:upper range)))))]
    (cond (descriptor/cast-op? operation)
          (let [argument (first (descriptor/call-args expression))
                target (get '{byte :byte int :int long :long} (descriptor/cast-result-tag operation))]
            (cond (contains? '#{float double} (carrier argument)) false
                  (nil? target) true
                  (= :reject (descriptor/cast-integral-narrowing operation)) (meets? (interval argument) target)
                  :else (within? (interval argument) target)))
          ring (if (narrow? expression) (within? (ring-interval ring) :int) (meets? (ring-interval ring) :long))
          :else true)))

(defn- total?
  "Whether the legacy algebra admits this initializer on successful indices.
  A checked operation can still throw. See erasable-range for dead bindings."
  [expression]
  (let [operation (when (seq? expression) (descriptor/semantic-op expression))
        [_ divisor :as arguments] (when operation (descriptor/call-args expression))]
    (cond (not (seq? expression)) (or (integer? expression) (and (symbol? expression) (nil? (namespace expression))))
          (not-every? total? arguments) false
          (contains? quotients operation) (and (integer? divisor) (< 0 divisor))
          (descriptor/cast-op? operation) (and (contains? '#{int long} (descriptor/cast-result-tag operation))
                                               (exact? expression))
          :else (and (some? (ring-operation expression)) (exact? expression)))))

(defn- erasable-range
  "A range only if the dead initializer succeeds over the whole input
  interval. Called after total? restricts the terms to index arithmetic.
  Keep this stronger proof separate from exact? on live indices."
  [x]
  (let [fits (fn [r type] (when (scalar-range/contained-in-dtype? r type) r))]
    (cond
      (integer? x) (scalar-range/literal x :long)
      (symbol? x) (interval x)
      (:raster.effect/object-operand (meta x)) nil
      :else
      (let [op (descriptor/semantic-op x)]
        (cond
          (descriptor/cast-op? op)
          (fits (erasable-range (first (descriptor/call-args x))) (keyword (descriptor/cast-result-tag op)))

          (contains? quotients op)
          (when (every? erasable-range (descriptor/call-args x))
            ;; total? requires a positive literal divisor.
            (scalar-range/for-dtype :long))

          :else
          (let [[operator [a b :as operands]] (ring-operation x)
                type (if (narrow? x) :int :long)
                ;; Two reads of one integer local give the same number.
                ;; Do not cancel expressions which may themselves throw.
                cancel? (and (= :- operator) (symbol? a) (= a b))
                start (if cancel? (scalar-range/literal 0 type) (erasable-range a))]
            (reduce (fn [r operand]
                      ;; Check every prefix. A later zero can hide overflow.
                      (or (fits (scalar-range/arithmetic operator [r (erasable-range operand)]) type)
                          (reduced nil)))
                    start (drop (if cancel? 2 1) operands))))))))

(defn- bound-names [expression]
  (mapcat (fn [form] (when (and (seq? form) (form/let-head? (first form))) (take-nth 2 (second form))))
          (tree-seq coll? seq expression)))

(defn without-names
  "Index arithmetic with the expressions of the names that it binds in their
  place. Each name must be bound once and read nowhere outside. Require
  `total?` for live terms and also `erasable-range` for dead terms. The
  result may hold operations that are not `exact?`."
  [expression]
  (if (and (seq? expression) (form/let-head? (first expression)) (= 3 (count expression)))
    (let [[_ bindings result] expression
          names (bound-names expression)]
      (when (and (= (count names) (count (set names))) (not-any? (util/free-syms expression) names))
        (when-let [meanings (reduce (fn [meanings [symbol init]]
                                      (let [init (util/subst-syms meanings init)]
                                        (if (total? init) (assoc meanings symbol init) (reduced nil))))
                                    {} (partition 2 bindings))]
          ;; Walk backwards so that a reference from another dead initializer
          ;; does not count as a use. Check the substituted arithmetic.
          (when (reduce (fn [used [x init]]
                          (cond (contains? used x) (into used (util/free-syms init))
                                (erasable-range (meanings x)) used
                                :else (reduced nil)))
                        (set (util/free-syms result)) (reverse (partition 2 bindings)))
            (recur (util/subst-syms meanings result))))))
    expression))

(defn canonical-arithmetic
  "Project walked numeric dispatch into the exact integer-ring vocabulary used by this algebra.

   Typed walking deliberately preserves `.invk` calls for executable dispatch.  Index proofs must
   instead compare the retained semantic operator.  Only addition, subtraction, multiplication,
   integral casts, and quotient/remainder are projected; every other operation remains opaque and
   therefore cannot accidentally strengthen an ownership proof. So does an operation that is not
   `exact?`: it becomes an `opaque` form, which equals only the same operation."
  [expression]
  (let [expression (or (without-names expression) expression)]
    (if (seq? expression)
      (let [operation (descriptor/semantic-op expression)
            arguments (mapv canonical-arithmetic (descriptor/call-args expression))
            canonical (cond
                        (descriptor/addition-op? operation) 'clojure.core/+
                        (descriptor/subtraction-op? operation) 'clojure.core/-
                        (descriptor/multiplication-op? operation) 'clojure.core/*
                        :else nil)
            algebra-wrapper? (or (descriptor/cast-op? operation) (contains? quotients operation))]
        (cond
          (not (exact? expression)) (list `opaque expression)
          canonical (with-meta (list* canonical arguments) (meta expression))
          algebra-wrapper? (with-meta (list* (first expression) arguments) (meta expression))
          :else expression))
      expression)))

;; ---------------------------------------------------------------------------------------------
;; Monomials over symbolic extents

(defn- strip-cast
  [expression]
  (if (and (seq? expression) (= 2 (count expression))
           (contains? '#{long int clojure.core/long clojure.core/int} (first expression))
           (exact? expression))
    (recur (second expression))
    expression))

(defn- record-name [value]
  (some-> value class .getSimpleName))

(defn monomial
  "Normalize an extent expression to `{:const n :factors [sym …]}` (factors sorted, repeated
   for powers), or nil when the expression is not a product of non-negative factors.

   A canonical `(if (< d 1) 0 product)` guard may wrap such a product when `d` is one of its
   factors. This is the exact empty-nonpositive-domain spelling produced while flattening Clojure
   `dotimes` nests: an executing work item proves that every guarded dimension is positive."
  [expression]
  (let [expression (strip-cast expression)
        record (record-name expression)]
    (cond
      (and (map? expression)
           (= #{:const :factors} (set (keys expression)))
           (integer? (:const expression)) (<= 0 (:const expression))
           (vector? (:factors expression)) (every? symbol? (:factors expression)))
      {:const (long (:const expression)) :factors (vec (sort (:factors expression)))}

      (= "RuntimeValue" record) (monomial (:value expression))
      (= "IndexCast" record) (monomial (:argument expression))
      (= "Product" record)
      (reduce (fn [product operand]
                (when-let [m (monomial operand)]
                  (when product
                    {:const (* (:const product) (:const m))
                     :factors (vec (sort (concat (:factors product) (:factors m))))})))
              {:const 1 :factors []}
              (:factors expression))

      (integer? expression) (when (<= 0 expression) {:const (long expression) :factors []})
      (symbol? expression) {:const 1 :factors [expression]}
      (and (seq? expression) (contains? '#{* clojure.core/*} (first expression)) (exact? expression))
      (reduce (fn [product operand]
                (when-let [m (monomial operand)]
                  (when product
                    {:const (* (:const product) (:const m))
                     :factors (vec (sort (concat (:factors product) (:factors m))))})))
              {:const 1 :factors []}
              (rest expression))

      (and (seq? expression) (= 4 (count expression))
           (contains? '#{if clojure.core/if} (first expression))
           (= 0 (nth expression 2)))
      (let [[_ test _ nonempty] expression
            [comparison guarded lower-bound] (when (seq? test) test)
            result (monomial nonempty)
            guarded (monomial guarded)]
        (when (and (= 3 (count test))
                   (contains? '#{< clojure.core/<} comparison)
                   (= 1 lower-bound)
                   result guarded
                   ;; The zero arm is justified only by a factor of the nonempty domain. An
                   ;; unrelated condition could discard arbitrary iterations and is not an
                   ;; extent identity.
                   (every? (fn [[factor n]]
                             (>= (get (frequencies (:factors result)) factor 0) n))
                           (frequencies (:factors guarded))))
          result))
      :else nil)))

(defn- multiset
  [factors]
  (frequencies factors))

(defn product
  [& monomials]
  (reduce (fn [acc m]
            (when (and acc m)
              {:const (* (:const acc) (:const m))
               :factors (vec (sort (concat (:factors acc) (:factors m))))}))
          {:const 1 :factors []}
          monomials))

(defn add
  "The sum of two monomials when it is again a monomial (equal factor multisets), else nil."
  [a b]
  (when (and a b (= (:factors a) (:factors b)))
    {:const (+ (:const a) (:const b)) :factors (:factors a)}))

(defn- dominates-directly?
  [a b]
  (and a b
       (>= (:const a) (:const b))
       (every? (fn [[factor n]] (>= (get (multiset (:factors a)) factor 0) n))
               (multiset (:factors b)))))

(defn- scale
  [m n]
  (update m :const * n))

(defn- replace-factor
  [m factor replacement]
  (let [factors (:factors m)
        position (.indexOf ^java.util.List factors factor)]
    (when (<= 0 position)
      {:const (* (:const m) (:const replacement))
       :factors (vec (sort (concat (subvec factors 0 position)
                                   (subvec factors (inc position))
                                   (:factors replacement))))})))

(defn dominates?
  "Whether monomial `a` is at least monomial `b` for every non-negative assignment of the
   factors: `a`'s factors contain `b`'s as a multiset and its constant is at least `b`'s.

   `facts` are `{:factor f :times m :le e}` bounds (`m·f ≤ e`, from `(quot e m)`): when `b`
   mentions such an `f`, `a ≥ b` follows from `m·a ≥ b[f := e]`. Sufficient, not complete."
  ([a b] (dominates? a b []))
  ([a b facts]
   (boolean
    (and a b
         (or (dominates-directly? a b)
             (some (fn [{:keys [factor times le]}]
                     (when (some #{factor} (:factors b))
                       (dominates? (product a times)
                                   (replace-factor b factor le)
                                   (remove #(= factor (:factor %)) facts))))
                   facts))))))

;; ---------------------------------------------------------------------------------------------
;; Digits

(defn- quot-form?
  [expression]
  (and (seq? expression) (= 3 (count expression))
       (contains? '#{quot clojure.core/quot} (first expression))))

(defn- rem-form?
  [expression]
  (and (seq? expression) (= 3 (count expression))
       (contains? '#{rem clojure.core/rem mod clojure.core/mod} (first expression))))

(defn- quotient
  "The exact monomial quotient `a / b`, or nil when `b` does not divide `a` syntactically."
  [a b]
  (when (and a b (pos? (:const b)) (zero? (mod (:const a) (:const b))))
    (let [remaining (reduce (fn [factors f]
                              (let [position (.indexOf ^java.util.List factors f)]
                                (if (and factors (<= 0 position))
                                  (vec (concat (subvec factors 0 position)
                                               (subvec factors (inc position))))
                                  (reduced nil))))
                            (:factors a) (:factors b))]
      (when remaining
        {:const (quot (:const a) (:const b)) :factors remaining}))))

(defn digits
  "Recover the mixed-radix digits of `index` (extent `extent`) from ordered region locals.

   A quantity `x` of extent `E` is decomposed only by a matched pair `(quot x d)` / `(rem x d)`
   with the same divisor `d` dividing `E` exactly: the remainder digit has radix `d`, the
   quotient digit radix `E/d`, and `x` stops being a leaf only then (a lone `quot` or `rem` is a
   lossy projection, so `x` stays a leaf and a store using only the projection is incomplete).
   A scalar `(quot e c)` local becomes an opaque factor with the fact `c·factor ≤ e`. Locals
   that are products, sums or names of another value are substituted into later expressions; any
   other local stays an unresolved symbol that `index-form` refuses."
  [index extent locals]
  (let [extent (canonical-arithmetic extent)
        locals (mapv #(update % :init canonical-arithmetic) locals)
        initial {:quantities {index {:extent nil :raw extent}}
                 :digits {index {:radix nil :order 0}}
                 :leaves #{index}
                 :parents {}
                 :pending {}
                 :locals #{}
                 :substitutions {}
                 :quot-expressions {}
                 :quot-facts []
                 :order 1}
        ;; a radix or divisor is an extent: it may not mention the index, a digit, or a region
        ;; local the algebra did not resolve (`y = (- 8 i)` varies with the item). A
        ;; `(quot e c)` inside it is the scalar local that computed it, when one exists.
        resolve (fn [{:keys [substitutions quot-expressions digits] unresolved :locals} form]
                  (let [m (monomial (->> (strip-cast form)
                                         (clojure.walk/postwalk-replace substitutions)
                                         (clojure.walk/postwalk strip-cast)
                                         (clojure.walk/postwalk-replace quot-expressions)))
                        factors (set (:factors m))]
                    (when (and m
                               (empty? (set/intersection factors (set (keys digits))))
                               (empty? (set/intersection factors
                                                         (set (remove (set (keys substitutions))
                                                                      unresolved)))))
                      m)))
        ;; the map extent may mention a quot the locals define later; resolve it on demand
        quantity-extent (fn [state quantity]
                          (or (get-in state [:quantities quantity :extent])
                              (when-let [raw (get-in state [:quantities quantity :raw])]
                                (resolve state raw))))]
    (reduce
     (fn [{:keys [quantities] :as state} {:keys [id init]}]
       (let [init (strip-cast init)
             source (when (seq? init) (strip-cast (second init)))
             state (update state :locals conj id)
             ;; a quot/rem digit of a known quantity: registered once its divisor divides the
             ;; quantity's extent exactly; the source leaves the leaf set only when both digits
             ;; of the same divisor exist
             decompose
             (fn [kind]
               (let [divisor (resolve state (nth init 2))
                     source-extent (quantity-extent state source)
                     radix (when (and divisor source-extent)
                             (case kind
                               :rem divisor
                               :quot (quotient source-extent divisor)))]
                 (if (and radix (pos? (:const radix)))
                   (let [state (-> state
                                   (assoc-in [:digits id] {:radix radix :order (:order state)})
                                   (assoc-in [:quantities id] {:extent radix})
                                   (assoc-in [:parents id] source)
                                   (assoc-in [:pending source divisor kind] id)
                                   (update :order inc))
                         pair (get-in state [:pending source divisor])]
                     (if (and (:quot pair) (:rem pair))
                       (update state :leaves #(-> % (disj source) (conj (:quot pair) (:rem pair))))
                       state))
                   state)))]
         (cond
           (and (rem-form? init) (contains? quantities source))
           (decompose :rem)

           (and (quot-form? init) (contains? quantities source))
           (decompose :quot)

           ;; a scalar quotient of an extent (`hdim2 = (quot head-dim 2)`): an opaque factor
           ;; with its bound, usable in later radices and coefficients
           (quot-form? init)
           (if-let [[divisor bound] (let [d (resolve state (nth init 2))
                                          b (resolve state (second init))]
                                      (when (and d b (pos? (:const d))) [d b]))]
             (-> state
                 (assoc-in [:substitutions id] id)
                 (assoc-in [:quot-expressions (clojure.walk/postwalk strip-cast init)] id)
                 (update :quot-facts conj {:factor id :times divisor :le bound}))
             state)

           ;; an affine or product local (`per-row = heads*hdim2`, `base = t*width + h`) or
           ;; another name of a value (`width = (int n)`): substitute it into later expressions
           (or (symbol? init) (integer? init)
               (and (seq? init)
                    (contains? '#{* + clojure.core/* clojure.core/+} (first init))))
           (assoc-in state [:substitutions id]
                     (clojure.walk/postwalk-replace (:substitutions state) init))

           :else state)))
     initial
     locals)))

(declare complete-digits)

(defn digit-radix
  "Return the normalized radix of one recovered mixed-radix digit, or nil.

   This is a range witness for nested counted loops: if a loop upper bound is a map digit, the
   digit's radix is a conservative invariant loop extent even when the loop is triangular
   (`0..digit`). The caller must still establish zero-based unit-step iteration."
  [index extent locals digit]
  (get-in (complete-digits (digits index extent locals) index) [:digits digit :radix]))

(defn- complete-digits
  "Resolve the map index's own radix (its extent) once every scalar local is known, under the
   same guard as any radix: no digit and no unresolved local among its factors."
  [{:keys [digits substitutions quot-expressions] unresolved :locals :as state} index]
  (let [extent (or (get-in digits [index :radix])
                   (let [raw (get-in state [:quantities index :raw])
                         m (monomial (->> (strip-cast raw)
                                          (clojure.walk/postwalk-replace substitutions)
                                          (clojure.walk/postwalk strip-cast)
                                          (clojure.walk/postwalk-replace quot-expressions)))
                         factors (set (:factors m))]
                     (when (and m
                                (empty? (set/intersection factors (set (keys digits))))
                                (empty? (set/intersection
                                         factors (set (remove (set (keys substitutions))
                                                              unresolved)))))
                       m)))]
    (assoc-in state [:digits index :radix] extent)))

;; ---------------------------------------------------------------------------------------------
;; Affine forms over digits

(defn- monomial-form
  [{:keys [const factors]}]
  (apply list 'clojure.core/* const factors))

(defn- affine
  "Affine normal form `{:terms {sym monomial-coefficient} :const n}` of an index expression over
   the given digit symbols, or nil when it is not affine in them. A product of one affine
   factor by invariant monomials distributes: `(i·a + h)·b = i·(a·b) + h·b`."
  [expression digit-set]
  (let [expression (strip-cast expression)]
    (cond
      (integer? expression) {:terms {} :const (long expression)}
      (symbol? expression) (if (contains? digit-set expression)
                             {:terms {expression {:const 1 :factors []}} :const 0}
                             ;; a free symbolic scalar is a symbolic constant offset
                             {:terms {} :const 0 :symbolic [expression]})
      (and (seq? expression) (contains? '#{* + clojure.core/* clojure.core/+} (first expression))
           (not (exact? expression)))
      nil
      (and (seq? expression) (contains? '#{+ clojure.core/+} (first expression)))
      (reduce (fn [sum operand]
                (when-let [a (affine operand digit-set)]
                  (when sum
                    (let [terms (merge-with add (:terms sum) (:terms a))]
                      (when (every? some? (vals terms))
                        {:terms terms
                         :const (+ (:const sum) (:const a))
                         :symbolic (vec (concat (:symbolic sum) (:symbolic a)))})))))
              {:terms {} :const 0 :symbolic []}
              (rest expression))
      (and (seq? expression) (contains? '#{* clojure.core/*} (first expression)))
      (let [operands (rest expression)
            digit-operands (filter #(contains? digit-set (strip-cast %)) operands)
            others (remove #(contains? digit-set (strip-cast %)) operands)]
        (cond
          (and (= 1 (count digit-operands)) (every? monomial others))
          {:terms {(strip-cast (first digit-operands)) (apply product (map monomial others))}
           :const 0 :symbolic []}
          ;; a product without any digit is a symbolic offset
          (and (empty? digit-operands) (monomial expression))
          {:terms {} :const 0 :symbolic [expression]}
          ;; one non-monomial factor (a sum, or a nested product carrying digits) times
          ;; invariant monomials: distribute the scale over its terms and offsets
          :else
          (let [invariant? (fn [operand]
                             (and (monomial operand)
                                  (not (contains? digit-set (strip-cast operand)))))
                [inner :as affine-operands] (remove invariant? operands)
                scale (map monomial (filter invariant? operands))]
            (when (and (= 1 (count affine-operands)) (seq scale))
              (when-let [inner (affine inner digit-set)]
                (let [m (apply product scale)]
                  {:terms (into {} (map (fn [[digit coefficient]]
                                          [digit (product coefficient m)]))
                                (:terms inner))
                   :const 0
                   :symbolic (vec (concat (map (fn [symbolic]
                                                 (list 'clojure.core/* symbolic (monomial-form m)))
                                               (:symbolic inner))
                                          (when-not (zero? (:const inner))
                                            [(list 'clojure.core/* (:const inner)
                                                   (monomial-form m))])))}))))))
      :else nil)))

(defn- affine-offset-terms
  "Canonical polynomial of invariant monomials in an affine form's offset.

   `base + half` is not itself a monomial, but it is still an exact invariant translation.  Keep
   its two terms so proofs comparing several address families can cancel their common `base`
   without pretending that either symbol has a numerical value."
  [{:keys [const symbolic]}]
  (let [terms (concat (when-not (zero? const) [{:const const :factors []}])
                      (map monomial symbolic))]
    (when (every? some? terms)
      (->> terms
           (group-by :factors)
           (map (fn [[factors like-terms]]
                  {:const (reduce + (map :const like-terms)) :factors factors}))
           (remove #(zero? (:const %)))
           (sort-by (juxt :factors :const))
           vec))))

(defn index-form
  "The affine form of `expression` over the digits of `index`, with each term's radix, or nil.

   `loop-indices` is a map of loop index symbol → extent for counted loops inside the region;
   they are digits too, with their extent as radix."
  [expression index extent locals loop-indices]
  (let [{:keys [digits leaves parents substitutions quot-facts quot-expressions]
         unresolved :locals :as state}
        (complete-digits (digits index extent locals) index)
        ;; a loop extent is a radix: an extent monomial over resolved, digit-free factors
        invariant-extent (fn [form]
                           (let [m (monomial (->> (strip-cast (canonical-arithmetic form))
                                                  (clojure.walk/postwalk-replace substitutions)
                                                  (clojure.walk/postwalk strip-cast)
                                                  (clojure.walk/postwalk-replace quot-expressions)))
                                 factors (set (:factors m))]
                             (when (and m (pos? (:const m))
                                        (empty? (set/intersection factors (set (keys digits))))
                                        (empty? (set/intersection
                                                 factors
                                                 (set (remove (set (keys substitutions))
                                                              unresolved)))))
                               m)))
        loop-digits (reduce-kv (fn [acc loop-index loop-extent]
                                 (when acc
                                   (if-let [radix (invariant-extent loop-extent)]
                                     (assoc acc loop-index {:radix radix :order (count acc)})
                                     ;; a triangular or data-dependent loop extent is not a
                                     ;; radix; the loop index cannot be a digit, so the form is
                                     ;; undecidable rather than the index an invariant offset
                                     (reduced nil))))
                               {} loop-indices)
        digits (merge digits loop-digits)
        leaves (into leaves (keys loop-digits))
        digit-set (set (keys digits))
        expression (clojure.walk/postwalk-replace substitutions (strip-cast (canonical-arithmetic expression)))
        ;; every local the index references must have become a digit or been substituted:
        ;; an unresolved local (a subtraction, a load, a cast of a float) is not invariant
        resolved (set/union digit-set (set (keys substitutions)))
        unresolved-locals (set/intersection (set (remove resolved unresolved))
                                            (set (filter symbol? (tree-seq coll? seq expression))))
        form (when (and loop-digits (empty? unresolved-locals)) (affine expression digit-set))
        ;; Retain an exact polynomial offset. A single monomial is projected through `:offset`
        ;; for older consumers; relational proofs use every term.
        offset-terms (when form (affine-offset-terms form))
        ;; Preserve the historical monomial projection for consumers which need one scale.  The
        ;; exact polynomial remains available for relational ownership proofs.
        offset (when offset-terms
                 (if (empty? offset-terms)
                   {:const 0 :factors []}
                   (when (= 1 (count offset-terms)) (first offset-terms))))
        ancestors (fn ancestors [digit]
                    (when-let [parent (get parents digit)]
                      (cons parent (ancestors parent))))
        term-set (set (keys (:terms form)))]
    (when (and form offset-terms (seq term-set)
               ;; a quantity used whole may not appear beside a digit derived from it
               (not-any? (fn [digit] (some term-set (ancestors digit))) term-set)
               (every? #(some? (get-in digits [% :radix])) term-set)
               ;; coefficients and the offset are constant across the digits
               (every? (fn [[_ coefficient]]
                         (empty? (set/intersection (set (:factors coefficient)) digit-set)))
                       (:terms form))
               (every? #(empty? (set/intersection (set (:factors %)) digit-set))
                       offset-terms))
      {:terms (into {} (map (fn [[digit coefficient]]
                              [digit {:coefficient coefficient
                                      :radix (get-in digits [digit :radix])}]))
                    (:terms form))
       :offset offset
       :offset-terms offset-terms
       :leaves leaves
       :parents parents
       :quot-facts quot-facts})))

;; ---------------------------------------------------------------------------------------------
;; Proofs

(defn complete?
  "Every leaf digit of the map index is covered by a term: itself, or an ancestor used whole.
   A dropped digit means two work items collide."
  [{:keys [terms leaves parents]}]
  (let [term-set (set (keys terms))
        covered? (fn covered? [digit]
                   (or (contains? term-set digit)
                       (when-let [parent (get parents digit)] (covered? parent))))]
    (every? covered? leaves)))

(defn restrict-fixed-leaves
  "Restrict an index form to a domain fixing dropped leaf digits to integer constants.

   The caller must prove the store guard implies these equalities. Only dropped terminal
   digits may be restricted: a digit contributing to an address (directly or through an
   ancestor) requires substitution and offset reasoning, which this rule deliberately refuses.
   Keep the domain witness so multi-store callers cannot combine proofs from different domains."
  [form fixed]
  (when form
    (let [{:keys [terms leaves parents]} form
          covered? (fn covered? [digit]
                     (or (contains? terms digit)
                         (when-let [parent (get parents digit)] (covered? parent))))]
      (when (and (not (contains? form :fixed-leaves))
                 (map? fixed)
                 (every? integer? (vals fixed))
                 (every? #(and (contains? leaves %) (not (covered? %))) (keys fixed)))
        (assoc form :leaves (set/difference leaves (set (keys fixed)))
                    :fixed-leaves fixed)))))

(defn- supported-factor?
  "A symbolic factor of a coefficient is admissible only when some lower digit's radix vouches
   for it: it is a factor of that radix, or a quot fact bounds such a factor by it. Then a zero
   value of the factor empties the lower digit and no item stores at all, so `a·f ≥ a` may be
   used; an arbitrary captured scalar (`stride`) could be zero and collapse every item."
  [factor lower-radices quot-facts]
  (or (some #(some #{factor} (:factors %)) lower-radices)
      (some (fn [{:keys [factor* le]}]
              (and (some #(some #{factor*} (:factors %)) lower-radices)
                   (some #{factor} (:factors le))))
            (map #(set/rename-keys % {:factor :factor*}) quot-facts))))

(defn injective?
  "Sufficient condition that the index form maps distinct digit tuples to distinct addresses:
   with terms ordered by coefficient dominance, every coefficient dominates the product of the
   radices of all lower terms (the row-major carry condition), every coefficient's symbolic
   factors are vouched for by a lower radix, and the form is complete."
  [{:keys [terms quot-facts] :as form}]
  (boolean
   (and form
        (complete? form)
        (let [entries (vec (vals terms))
              ;; sort by dominance: insertion sort with the fact-aware comparison
              ordered (reduce (fn [sorted entry]
                                (let [position (count (take-while
                                                       #(dominates? (:coefficient %)
                                                                    (:coefficient entry)
                                                                    quot-facts)
                                                       sorted))]
                                  (vec (concat (subvec sorted 0 position) [entry]
                                               (subvec sorted position)))))
                              [] entries)]
          (and
           (every? (fn [[a b]] (dominates? (:coefficient a) (:coefficient b) quot-facts))
                   (partition 2 1 ordered))
           ;; Nested row-major carry: each coefficient covers the whole span of the next
           ;; level, `c_k ≥ c_{k+1}·r_{k+1}`, and the innermost stride is at least one. By
           ;; induction `c_k ≥ Σ_{j>k} c_j (r_j − 1) + 1`, so distinct digit tuples never meet.
           (every? (fn [k]
                     (let [{:keys [coefficient]} (nth ordered k)
                           lower (subvec ordered (inc k))
                           required (if-let [next-term (first lower)]
                                      (product (:coefficient next-term) (:radix next-term))
                                      {:const 1 :factors []})]
                       (and (pos? (:const coefficient))
                            (every? #(supported-factor? % (map :radix lower) quot-facts)
                                    (:factors coefficient))
                            (dominates? coefficient required quot-facts))))
                   (range (count ordered))))))))

(defn zero-based-dense-span
  "Return the exact monomial span of the digits represented by `form`, or nil.

   Starting at coefficient one, every next digit must have exactly the carry stride produced by
   all lower represented digits. Unlike `dense?`, this deliberately permits omitted source-domain
   digits: a broadcast may repeat a dense input interval while still proving that every read lies
   in `[0, span)`. A non-zero translation, padding, ambiguous equal stride, or non-row-major
   coefficient declines. The result is proof data, not a storage allocation claim."
  [{:keys [terms offset-terms] :as form}]
  (when (and form (empty? offset-terms))
    (loop [remaining (vec (vals terms))
           expected {:const 1 :factors []}]
      (if (empty? remaining)
        expected
        (let [matches (keep-indexed
                       (fn [position {:keys [coefficient]}]
                         (when (= expected coefficient) position))
                       remaining)]
          (when (= 1 (count matches))
            (let [position (first matches)
                  {:keys [radix]} (nth remaining position)]
              (recur (vec (concat (subvec remaining 0 position)
                                  (subvec remaining (inc position))))
                     (product expected radix)))))))))

(defn dense?
  "Sufficient condition that an index form enumerates exactly `[0, product(radices))`.

   This is deliberately stronger than injectivity. Every source-domain leaf must contribute, and
   `zero-based-dense-span` must prove exact row-major carry. Padding and dropped digits therefore
   remain incomplete even though the latter may still have a useful bounded read span."
  [form]
  (boolean (and form (complete? form) (zero-based-dense-span form))))

(declare offset-multiple)

(defn dense-translated-forms?
  "Whether identical affine domains, translated by consecutive inner slabs, tile from zero.

   This is the complete-write counterpart of `disjoint-translated-forms?`: offsets must be
   exactly `0, stride, ..., (n-1)·stride`, and treating the store ordinal as one more digit must
   produce a dense mixed-radix form.  Common non-zero base translations and gapped slabs are not
   complete allocation coverage."
  [forms]
  (let [forms (vec forms)]
    (boolean
     (if (= 1 (count forms))
       (dense? (first forms))
       (when (seq forms)
         (let [base (first forms)
               same-domain? #(= (select-keys base [:terms :leaves :parents :quot-facts
                                                    :fixed-leaves])
                                (select-keys % [:terms :leaves :parents :quot-facts
                                                 :fixed-leaves]))
               offsets (mapv (fn [{:keys [offset-terms]}]
                               (cond
                                 (empty? offset-terms) {:const 0 :factors []}
                                 (= 1 (count offset-terms)) (first offset-terms)
                                 :else nil))
                             forms)
               zero {:const 0 :factors []}
               nonzero (remove #(= zero %) offsets)]
           (and (every? same-domain? forms)
                (every? some? offsets)
                (some #(= zero %) offsets)
                (seq nonzero)
                (let [stride (reduce (fn [a b]
                                       (if (dominates? a b (:quot-facts base)) b a))
                                     nonzero)
                      multiples (mapv #(if (= zero %) 0 (offset-multiple % stride)) offsets)
                      count* (count forms)]
                  (and (= (set (range count*)) (set multiples))
                       (dense? (-> base
                                   (assoc :offset zero :offset-terms [])
                                   (assoc-in [:terms 'rstr_store_ordinal]
                                             {:coefficient stride
                                              :radix {:const count* :factors []}})
                                   (update :leaves conj 'rstr_store_ordinal))))))))))))

(defn- offset-multiple
  "The integer `q` with `offset = q·stride` for monomials, or nil."
  [offset stride]
  (when (and offset stride
             (= (:factors offset) (:factors stride))
             (pos? (:const stride))
             (zero? (mod (:const offset) (:const stride))))
    (quot (:const offset) (:const stride))))

(defn disjoint-offsets?
  "Sufficient condition that stores sharing one index form and differing only by constant
   offsets never collide within one work item or across items.

   Offsets are extent expressions (`0`, `hdim2`, `(* 2 hdim2)`). They must be multiples
   `q·d` of one stride monomial `d` with `0 ≤ q < m`; the store ordinal then becomes one more
   digit of radix `m` and coefficient `d`, and the row-major carry condition decides. For RoPE
   (`+ i` and `+ i + hdim2` under `h·head-dim`) the fact `2·hdim2 ≤ head-dim` closes it."
  [{:keys [terms quot-facts] :as form} offsets]
  (let [monomials (mapv #(if (map? %) % (monomial %)) offsets)]
    (boolean
     (and form
          (every? some? monomials)
          (or (<= (count (distinct monomials)) 1)
              (let [zero {:const 0 :factors []}
                    nonzero (remove #(= zero %) (distinct monomials))
                    ;; the smallest non-zero offset is the candidate stride
                    stride (reduce (fn [a b] (if (dominates? a b quot-facts) b a)) nonzero)
                    multiples (mapv #(if (= zero %) 0 (offset-multiple % stride)) (distinct monomials))]
                (and (every? some? multiples)
                     (= (count multiples) (count (distinct multiples)))
                     (let [radix {:const (inc (long (apply max multiples))) :factors []}
                           ordinal (symbol "rstr_store_ordinal")]
                       (injective?
                        (-> form
                            (assoc-in [:terms ordinal] {:coefficient stride :radix radix})
                            (update :leaves conj ordinal)))))))))))

(defn disjoint-translated-forms?
  "Whether address forms with identical digit terms are mutually disjoint across work items.

   A common invariant translation is irrelevant to injectivity.  This cancels it exactly from
   each form's polynomial offset, then delegates the remaining single-monomial offsets to
   `disjoint-offsets?`.  Mixed residual polynomials conservatively decline."
  [forms]
  (let [forms (vec forms)
        polynomials (mapv (fn [form]
                            (into {} (map (juxt :factors :const)) (:offset-terms form)))
                          forms)
        factors (set (mapcat keys polynomials))
        common (into {} (map (fn [factor]
                              [factor (apply min (map #(get % factor 0) polynomials))]))
                     factors)
        residuals
        (mapv (fn [polynomial]
                (let [terms (->> factors
                                 (keep (fn [factor]
                                         (let [coefficient (- (get polynomial factor 0)
                                                              (get common factor 0))]
                                           (when-not (zero? coefficient)
                                             {:const coefficient :factors factor}))))
                                 vec)]
                  (cond
                    (empty? terms) {:const 0 :factors []}
                    (= 1 (count terms)) (first terms)
                    :else nil)))
              polynomials)]
    (boolean
     (and (seq forms)
          (every? :offset-terms forms)
          (every? some? residuals)
          (apply = (map #(select-keys % [:terms :leaves :parents :fixed-leaves :quot-facts])
                        forms))
          (every? injective? forms)
          (disjoint-offsets? (first forms) residuals)))))
