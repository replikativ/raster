(ns raster.compiler.core.tc-extensions
  "TypedClojure extensions for Raster type checking.

  1. Value type propagation: (* 32 64) → (t/Val 2048) for shape inference.
  2. Clojure core arithmetic and array access.
  Raster generics use their registered signatures, including left folds.

  Must be loaded before type-checking code that relies on shape inference.
  Safe to load multiple times (defmethod is idempotent for same dispatch val)."
  (:require [clojure.core.typed :as t]
            [typed.clj.checker.check :as chk]
            [typed.clj.checker.subtype :as sub]
            [typed.cljc.analyzer :as ana2]
            [typed.cljc.checker.type-rep :as r]
            [typed.cljc.checker.type-ctors :as c]
            [typed.cljc.checker.utils :as u]
            [typed.cljc.checker.check-below :as below]
            [typed.cljc.checker.check :as cljc-chk]
            [typed.cljc.checker.check.invoke :as invoke]
            [typed.cljc.checker.check.unanalyzed :refer [defuspecial]]
            [typed.clj.checker.check.unanalyzed :as unan]
            [clojure.core.typed.util-vars :as uvs]
            [raster.compiler.core.checked :as checked]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.types :as types]))

;; ================================================================
;; Annotations for unannotated vars used in deftm bodies
;; ================================================================

;; Constants
(t/ann raster.numeric/pi Double)
(t/ann raster.numeric/e Double)
(t/ann raster.numeric/pos-inf Double)
(t/ann raster.numeric/neg-inf Double)
(t/ann raster.numeric/nan-val Double)

;; Clojure core missing annotations
(t/ann ^:no-check clojure.core/object-array [(t/U Long (t/Seqable t/Any)) :-> (Array Object)])
(t/ann ^:no-check clojure.core/long-array [(t/U Long (t/Seqable Long)) :-> (Array long)])
(t/ann ^:no-check clojure.core/float-array [(t/U Long (t/Seqable t/Num)) :-> (Array float)])
;; NOTE: the precise unchecked-* overloads (Long/Double arms so BARE
;; `(dotimes [b 4] b)` checks) that raster used to register here via a late-forced
;; `ensure-core-ann-overrides!` delay now ship natively in Typed Clojure ≥1.4.0
;; (upstream #265 "Add unchecked-* overloads", verbatim the same arms). The
;; workaround is therefore removed; the base env carries them from init.

(t/ann ^:no-check clojure.core/conj! (t/All [x] [(t/Transient x) x :-> (t/Transient x)]))
(t/ann ^:no-check clojure.core/transient (t/All [x] [(t/Coll x) :-> (t/Transient x)]))
(t/ann ^:no-check clojure.core/persistent! (t/All [x] [(t/Transient x) :-> (t/Coll x)]))

;; Raster symbolic computation
(t/ann ^:no-check raster.sym.core/unwrap [t/Any :-> t/Any])
;; ->Sym is a record constructor, checked separately
(t/ann raster.sym.core/->Sym [t/Any t/Any t/Any :-> t/Any])

;; Raster AD
(t/ann ^:no-check raster.ad.reverse/value+grad [[t/Any :-> t/Any] :-> [t/Any :-> t/Any]])
(t/ann raster.ad.jet/->Jet [t/Any :-> t/Any])
(t/ann ^:no-check raster.ad.jet/primal [t/Any :-> t/Any])
(t/ann ^:no-check raster.ad.jet/taylor-derivative [t/Any Long :-> t/Any])

;; Raster numeric internals
(t/ann ^:no-check raster.numeric/redispatch [t/Any t/Any :* :-> t/Any])

;; Raster LAPACK/BLAS helpers (int-seg takes 1 arg: value; byte-seg takes 2: alloc + capacity)
(t/ann ^:no-check raster.linalg.lapack/int-seg [Long :-> t/Any])
(t/ann ^:no-check raster.linalg.lapack/byte-seg [Long Long :-> t/Any])

;; ODE solver constants (SDIRK4 Butcher tableau coefficients)
(t/ann ^:no-check raster.ode.core/sdirk4-a31 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a32 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a41 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a42 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a43 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a51 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a52 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a53 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-a54 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b1 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b2 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b3 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b4 Double)
(t/ann ^:no-check raster.ode.core/sdirk4-b5 Double)

;; Scientific computing constants
(t/ann ^:no-check raster.sci.distributions/LOG_2PI Double)
(t/ann ^:no-check raster.sci.distributions/SQRT_2 Double)
(t/ann ^:no-check raster.sci.distributions/INV_SQRT_2 Double)
(t/ann ^:no-check raster.sci.distributions/LOG_2 Double)
(t/ann ^:no-check raster.sci.distributions/INV_SQRT_PI Double)
(t/ann raster.sci.distributions/lgamma [Double :-> Double])
(t/ann raster.sci.distributions/regularized-beta-cf [Double Double Double :-> Double])
(t/ann ^:no-check raster.sci.special/INV_SQRT_PI Double)
(t/ann ^:no-check raster.sci.special/SQ2OPI Double)
(t/ann raster.sci.special/lgamma [Double :-> Double])
(t/ann raster.sci.special/digamma [Double :-> Double])
(t/ann raster.sci.special/trigamma [Double :-> Double])
(t/ann raster.sci.special/betainc [Double Double Double :-> Double])

;; Type promotion
(t/ann ^:no-check raster.types.promote/promote [t/Any t/Any :-> t/Any])

;; Symbolic computation
(t/ann ^:no-check raster.sym.fn-algebra/D t/Any)
(t/ann ^:no-check raster.sym.fn-algebra/partial-d [t/Any Long :-> t/Any])

;; Geometric algebra helpers
(t/ann ^:no-check raster.ga.core/blade-index [t/Any t/Any :-> Long])
(t/ann ^:no-check raster.ga.core/pseudoscalar [t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-product [t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-filtered [t/Any t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-involution [t/Any :-> t/Any])
(t/ann ^:no-check raster.ga.core/get-compiled-grade-select [t/Any :-> t/Any])

;; AD internals
(t/ann ^:no-check raster.ad.jet/jet-const [t/Any :-> t/Any])
(t/ann ^:no-check raster.ad.forward/zero-partials [t/Any :-> t/Any])

;; Par constants
(t/ann ^:no-check raster.par/SM-MIX2 Long)

;; BLAS/Panama FFI internals
(t/ann ^:no-check raster.linalg.blas/CBLAS_ROW_MAJOR Integer)
(t/ann ^:no-check raster.linalg.blas/CBLAS_NO_TRANS Integer)
(t/ann ^:no-check raster.linalg.blas/CBLAS_TRANS Integer)
(t/ann ^:no-check raster.linalg.blas/dgemm-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/sgemm-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/dgemv-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/sgemv-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/daxpy-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/saxpy-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/dger-mh t/Any)
(t/ann ^:no-check raster.linalg.blas/sger-mh t/Any)

;; DL optimizer (used in deftm bodies)
(t/ann raster.dl.optim/sgd-step! [(Array double) (Array double) Double :-> t/Any])

(defn- check-expr-from-opts
  "Extract the check-expr function from TC opts map."
  [opts]
  (get opts (keyword "typed.cljc.checker.check" "check-expr")))

(defn- checked-invoke
  "Finish the callee like TypedClojure normal-invoke. Receive checked
   arguments so nested calls are never traversed a second time here."
  [expr cargs opts]
  (assoc expr :fn ((check-expr-from-opts opts) (:fn expr) nil opts) :args cargs))

(defn- make-value-propagating-handler
  "Create an invoke-special handler that propagates Value types through
  a numeric operation. When all args are (t/Val <number>), computes the
  result and returns (t/Val result). Otherwise returns nil to fall through
  to normal type checking."
  [op-fn]
  (fn [{:keys [args] :as expr} expected opts]
    (let [check-expr (check-expr-from-opts opts)]
      (when (and check-expr (seq args))
        (let [cargs (mapv #(check-expr % nil opts) args)
              types (mapv (comp r/ret-t u/expr-type) cargs)]
          (when (every? r/Value? types)
            (let [vals (map :val types)]
              (when (every? number? vals)
                (let [result (apply op-fn vals)]
                  (-> expr
                      (checked-invoke cargs opts)
                      (assoc u/expr-type (below/maybe-check-below
                                          (r/ret (r/Value-maker result))
                                          expected
                                          opts))))))))))))

;; Register Value-propagating handlers for core arithmetic ops.
;; Each returns nil when args aren't all Value types, falling through
;; to TC's normal annotation-based checking.

;; Value-folding only. +,-,* are NOT here — they go through the single-check
;; promoting handler (promoted-ops below), because the value-only handler must
;; fall through to TC's normal re-check when args aren't constants, which
;; doubles work at every nesting level (O(2^depth) — a depth-8 clojure.core
;; Horner polynomial took ~32s). quot/rem/mod/max/min are rarely deeply nested.
(def ^:private arithmetic-ops
  {'clojure.core/quot quot
   'clojure.core/rem  rem
   'clojure.core/mod  mod
   'clojure.core/max  max
   'clojure.core/min  min})

(doseq [[sym op-fn] arithmetic-ops
        :let [handler (make-value-propagating-handler op-fn)]]
  (defmethod chk/-invoke-special sym
    [expr expected opts]
    (handler expr expected opts)))

;; Unary ops: inc, dec
(defmethod chk/-invoke-special 'clojure.core/inc
  [{:keys [args] :as expr} expected opts]
  (let [check-expr (check-expr-from-opts opts)]
    (when (and check-expr (= 1 (count args)))
      (let [cargs (mapv #(check-expr % nil opts) args)
            t (r/ret-t (u/expr-type (first cargs)))]
        (when (and (r/Value? t) (number? (:val t)))
          (-> expr
              (checked-invoke cargs opts)
              (assoc u/expr-type (below/maybe-check-below
                                  (r/ret (r/Value-maker (inc (:val t))))
                                  expected
                                  opts))))))))

(defmethod chk/-invoke-special 'clojure.core/dec
  [{:keys [args] :as expr} expected opts]
  (let [check-expr (check-expr-from-opts opts)]
    (when (and check-expr (= 1 (count args)))
      (let [cargs (mapv #(check-expr % nil opts) args)
            t (r/ret-t (u/expr-type (first cargs)))]
        (when (and (r/Value? t) (number? (:val t)))
          (-> expr
              (checked-invoke cargs opts)
              (assoc u/expr-type (below/maybe-check-below
                                  (r/ret (r/Value-maker (dec (:val t))))
                                  expected
                                  opts))))))))

;; ================================================================
;; Clojure numeric types for core arithmetic and array indexing.

(def ^:private numeric-type-classes
  "Map of TC type class symbols to their numeric category and rank.
  Includes both boxed (java.lang.Long) and primitive (long) forms,
  plus BigInt/BigInteger treated as rank 3 (Long)."
  {'byte                  {:category :integer :rank 0}
   'java.lang.Byte        {:category :integer :rank 0}
   'short                 {:category :integer :rank 1}
   'java.lang.Short       {:category :integer :rank 1}
   'int                   {:category :integer :rank 2}
   'java.lang.Integer     {:category :integer :rank 2}
   'long                  {:category :integer :rank 3}
   'java.lang.Long        {:category :integer :rank 3}
   'clojure.lang.BigInt   {:category :integer :rank 3}
   'java.math.BigInteger  {:category :integer :rank 3}
   'float                 {:category :float   :rank 4}
   'java.lang.Float       {:category :float   :rank 4}
   'double                {:category :float   :rank 5}
   'java.lang.Double      {:category :float   :rank 5}
   ;; Number is the abstract base — conservatively treat as double
   'java.lang.Number      {:category :float   :rank 5}})

(defn- resolve-tc-type
  "Resolve TC Name types (type aliases like AnyInteger) to their definitions."
  [t opts]
  (if (instance? (resolve 'typed.cljc.checker.type_rep.Name) t)
    (try (c/resolve-Name t opts)
         (catch Exception _ t))
    t))

(defn- tc-type->numeric-info
  "Extract numeric category and rank from a TC type.
  Returns {:category :integer/:float, :rank int} or nil for non-numeric.
  Handles Value, RClass, Name (aliases), and Union types (like AnyInteger)."
  [t opts]
  (let [t (resolve-tc-type t opts)]
    (cond
      ;; Value types: (t/Val 42) → check class of the value
      (r/Value? t)
      (let [cls (class (:val t))]
        (get numeric-type-classes (symbol (.getName ^Class cls))))

      ;; RClass types: direct class reference (Long, Integer, Double, etc.)
      (instance? (resolve 'typed.cljc.checker.type_rep.RClass) t)
      (get numeric-type-classes (:the-class t))

      ;; Union types: AnyInteger = (U Integer Long BigInt ...).
      ;; If all members are numeric, use the max rank.
      (r/Union? t)
      (let [member-infos (keep #(tc-type->numeric-info % opts) (:types t))]
        (when (seq member-infos)
          (apply max-key :rank member-infos)))

      ;; Subtype check as fallback: if t <: Number, treat as generic Number
      :else
      (try
        (let [long-t (c/RClass-of 'java.lang.Long opts)
              number-t (c/RClass-of 'java.lang.Number opts)]
          (cond
            (sub/subtype? t long-t opts)
            {:category :integer :rank 3}

            (sub/subtype? t number-t opts)
            {:category :float :rank 5}  ;; conservative: any Number → Double

            :else nil))
        (catch Exception _ nil)))))

(defn- promote-numeric-types
  "Given checked arg types, compute the promoted return type using
  Julia-style numeric widening. Returns a TC type or nil."
  [types opts]
  (let [infos (mapv #(tc-type->numeric-info % opts) types)]
    (when (every? some? infos)
      (let [max-rank (apply max (map :rank infos))
            result-class (case (int max-rank)
                           0 'java.lang.Long    ;; all Byte → promote to Long
                           1 'java.lang.Long    ;; any Short → promote to Long
                           2 'java.lang.Long    ;; any Integer → promote to Long
                           3 'java.lang.Long    ;; all Long
                           4 'java.lang.Float   ;; any Float (no Double)
                           5 'java.lang.Double  ;; any Double
                           nil)]
        (when result-class
          (c/RClass-of result-class opts))))))

(defn- make-promoting-handler
  "Create an invoke-special handler that applies numeric promotion.
  Checks each argument EXACTLY ONCE, then either constant-folds (when every
  arg is a Value type) or promotes (Julia-style numeric widening). Returns the
  fully checked expr, never nil-falling-through to TC's normal re-checking.

  Checking args once is load-bearing for performance: the arguments of a
  nested arithmetic expression can be core arithmetic calls, so any
  re-check of the args re-invokes this handler on the whole subtree. The old
  shape (probe via value-handler — which checks all args — then re-check all
  args to promote) doubled the work at every nesting level, compounding to
  ~O(4^depth): a depth-10 nested expression took ~131s to type-check. Checking
  once makes it O(depth) (~18ms at depth 30)."
  [op-fn]
  (fn [{:keys [args] :as expr} expected opts]
    (let [check-expr (check-expr-from-opts opts)]
      (when (and check-expr (seq args))
        (let [cargs (mapv #(check-expr % nil opts) args)
              types (mapv (comp r/ret-t u/expr-type) cargs)
              vals  (when (every? r/Value? types) (mapv :val types))
              ret   (cond
                      (and vals (every? number? vals))
                      (r/ret (r/Value-maker (apply op-fn vals)))
                      :else
                      (when-let [promoted (promote-numeric-types types opts)]
                        (r/ret promoted)))]
          (when ret
            (-> expr
                (checked-invoke cargs opts)
                (assoc u/expr-type (below/maybe-check-below ret expected opts)))))))))

;; Register promoting handlers for arithmetic ops. These override TC's normal
;; overload resolution with promotion-aware, single-check type inference,
;; matching the runtime behavior. clojure.core/{+,-,*} are included (scalar
;; numeric code — e.g. raster.sci.special — uses clojure.core arithmetic on
;; Doubles) so that deeply-nested expressions check in O(depth), not O(2^depth).
;; clojure.core// is intentionally excluded: it can yield a Ratio (e.g. (/ 1 2)),
;; which numeric promotion would mis-type — it falls through to TC's builtin.
(def ^:private promoted-ops
  {'clojure.core/*    *
   'clojure.core/+    +
   'clojure.core/-    -})

(doseq [[sym op-fn] promoted-ops
        :let [handler (make-promoting-handler op-fn)]]
  (defmethod chk/-invoke-special sym
    [expr expected opts]
    (handler expr expected opts)))

;; ================================================================
;; Number literals as arguments of Raster generics
;;
;; A number literal has no precision of its own (raster.compiler.core.checked
;; adapts it to the carrier it meets). The checker types it by its JVM class,
;; so `(addt 0.1 x)` with x a Float matches no arm of a generic whose methods
;; are [Double Double] and [Float Float]. When no arm accepts the arguments as
;; typed, other than one that takes the literal as a Number, a literal argument is checked against the parameter: a decimal
;; literal fits Float and Double, an integer literal any numeric primitive.
;; The arm whose literal parameters are the other operands' carrier wins, or
;; the only arm that fits. Calls that check today are typed exactly as before.
;; ================================================================

(def ^:private literal-parameters
  {:decimal '#{java.lang.Float java.lang.Double}
   :integer '#{java.lang.Integer java.lang.Long java.lang.Float java.lang.Double}})

(defn- literal-class [arg]
  (let [f (:form arg)]
    (cond (instance? Double f) :decimal
          (instance? Long f) :integer)))

(defn- raster-generic? [{:keys [form env]} opts]
  (when (symbol? form)
    (let [v (try (ana2/resolve-sym form env opts) (catch Exception _ nil))]
      (and (var? v) (contains? (meta v) :raster.core/dispatch-table)))))

(defn- arm-accepts? [f types opts]
  (let [dom (:dom f) n (count types)]
    (case (:kind f)
      :fixed (and (= n (count dom)) (every? #(sub/subtype? (first %) (second %) opts) (map vector types dom)))
      :rest (and (>= n (count dom))
                 (every? #(sub/subtype? (first %) (second %) opts)
                         (map vector types (concat dom (repeat (:rest f))))))
      ;; Other arm kinds are left to the normal application.
      true)))

(defn- rclass-name [t opts]
  (let [t (resolve-tc-type t opts)]
    (when (instance? (resolve 'typed.cljc.checker.type_rep.RClass) t) (:the-class t))))

(defn- literal-arm
  "The arm a call with literal arguments takes when none accepts it as typed."
  [arms classes types opts]
  (let [fits? (fn [f] (and (= :fixed (:kind f)) (= (count types) (count (:dom f)))
                           (every? (fn [[c t p]]
                                     (if c
                                       (contains? (literal-parameters c) (rclass-name p opts))
                                       (sub/subtype? t p opts)))
                                   (map vector classes types (:dom f)))))
        candidates (filter fits? arms)
        carrier (some-> (promote-numeric-types (keep (fn [[c t]] (when-not c t)) (map vector classes types)) opts)
                        (rclass-name opts))
        target (fn [c] (if (and (= :decimal c) (= 'java.lang.Long carrier)) 'java.lang.Double carrier))]
    (or (when carrier
          (first (filter (fn [f] (every? (fn [[c p]] (or (nil? c) (= (target c) (rclass-name p opts))))
                                         (map vector classes (:dom f))))
                         candidates)))
        (when (= 1 (count candidates)) (first candidates)))))

(defn- typed-literals?
  "Whether the arm gives each literal argument a primitive carrier. A Number
  or Any parameter would take it by its JVM class."
  [{:keys [kind dom]} classes opts]
  (or (not= :fixed kind)
      (every? (fn [[c p]] (or (nil? c) (contains? (:integer literal-parameters) (rclass-name p opts))))
              (map vector classes dom))))

(defn- expected-arguments
  "As the normal application: keep function arguments in checking mode."
  [ftype n opts]
  (when-let [fns (when (r/FnIntersection? ftype) (:types ftype))]
    (when-let [f (when (= 1 (count fns)) (first fns))]
      (when (and (= :fixed (:kind f)) (= (count (:dom f)) n))
        (mapv (comp #(when (r/FnIntersection? %) (r/ret %))
                    #(c/fully-resolve-type % opts))
              (:dom f))))))

(defmethod chk/-invoke-special :default
  [{fexpr :fn :keys [args] :as expr} expected opts]
  (let [classes (mapv literal-class args)
        check-expr (check-expr-from-opts opts)]
    (when (and check-expr (some some? classes) (raster-generic? fexpr opts))
      (let [cfexpr (check-expr fexpr nil opts)
            ftype (c/fully-resolve-type (r/ret-t (u/expr-type cfexpr)) opts)
            cargs (mapv #(check-expr %1 %2 opts) args
                        (or (expected-arguments ftype (count args) opts) (repeat nil)))
            types (mapv (comp r/ret-t u/expr-type) cargs)
            arms (when (r/FnIntersection? ftype) (:types ftype))
            arm (when (and (seq arms) (not-any? #(and (arm-accepts? % types opts)
                                                      (typed-literals? % classes opts)) arms))
                  (literal-arm arms classes types opts))]
        (if arm
          (assoc expr :fn cfexpr :args cargs
                 u/expr-type (below/maybe-check-below (r/ret (:t (:rng arm))) expected opts))
          (invoke/normal-invoke expr fexpr args expected {:cfexpr cfexpr :cargs cargs} opts))))))

;; ================================================================
;; Array access with integer-widening for index arguments
;;
;; raster.arrays/aget and aset are annotated with Long index params,
;; but dotimes loop variables are AnyInteger (U Integer Long BigInt...).
;; These handlers accept any integer type for the index and infer the
;; element type from the array argument.
;; ================================================================

(defn- array-type->element-type
  "Extract the element TC type from an array type.
  Handles PrimitiveArray (Array3) types — returns the :output-type."
  [t]
  (when (instance? (resolve 'typed.cljc.checker.type_rep.PrimitiveArray) t)
    (:output-type t)))

(defmethod chk/-invoke-special 'raster.arrays/aget
  [{:keys [args] :as expr} expected opts]
  (let [check-expr (check-expr-from-opts opts)]
    (when (and check-expr (= 2 (count args)))
      (let [cargs (mapv #(check-expr % nil opts) args)
            [arr-type idx-type] (mapv (comp r/ret-t u/expr-type) cargs)
            elem-type (array-type->element-type arr-type)
            idx-info (tc-type->numeric-info idx-type opts)]
        ;; Accept if index is any integer type and array is a known array type
        (when (and elem-type idx-info (= :integer (:category idx-info)))
          (-> expr
              (checked-invoke cargs opts)
              (assoc u/expr-type (below/maybe-check-below
                                  (r/ret elem-type)
                                  expected
                                  opts))))))))

(defmethod chk/-invoke-special 'raster.arrays/aset
  [{:keys [args] :as expr} expected opts]
  (let [check-expr (check-expr-from-opts opts)]
    (when (and check-expr (= 3 (count args)))
      (let [cargs (mapv #(check-expr % nil opts) args)
            [arr-type idx-type _val-type] (mapv (comp r/ret-t u/expr-type) cargs)
            elem-type (array-type->element-type arr-type)
            idx-info (tc-type->numeric-info idx-type opts)]
        ;; Accept if index is any integer type and array is a known array type
        (when (and elem-type idx-info (= :integer (:category idx-info)))
          (-> expr
              (checked-invoke cargs opts)
              (assoc u/expr-type (below/maybe-check-below
                                  (r/ret elem-type)
                                  expected
                                  opts))))))))

;; ================================================================
;; Void-returning static methods: java.util.Arrays/fill returns void,
;; which causes TC's Type->Class assertion to fail. Handle it explicitly.
(defmethod chk/-host-call-special [:static-call 'java.util.Arrays/fill]
  [{:keys [args] :as expr} expected opts]
  (let [check-expr (check-expr-from-opts opts)]
    (when (and check-expr (= 2 (count args)))
      (let [cargs (mapv #(check-expr % nil opts) args)]
        (-> expr
            (assoc :args cargs
                   u/expr-type (below/maybe-check-below
                                (r/ret (r/Bottom))
                                expected
                                opts)))))))

(defmethod chk/-host-call-special [:static-call 'java.lang.System/arraycopy]
  [{:keys [args] :as expr} expected opts]
  (let [check-expr (check-expr-from-opts opts)]
    (when (and check-expr (= 5 (count args)))
      (let [cargs (mapv #(check-expr % nil opts) args)]
        (-> expr
            (assoc :args cargs
                   u/expr-type (below/maybe-check-below
                                (r/ret (r/Bottom))
                                expected
                                opts)))))))

;; ================================================================
;; Par combinator type rules (defuspecial)
;;
;; broadcast, reduce!, scan are compiler directives processed by the
;; walker before macroexpansion. Their stub macros throw, which causes
;; TC to produce TCErrors. These defuspecial handlers rewrite the forms
;; into TC-checkable equivalents so TC can verify types through them.
;; ================================================================

(defn- array-expansion
  "The element bindings and transition are shared by all three operators."
  [kind [acc init] bindings body]
  (let [xs (first bindings)
        i (gensym "idx")
        out (gensym "out")
        n (gensym "length")
        step (gensym "step")
        store? (not= kind :reduce)]
    `(let [~n (raster.arrays/alength ~xs)
           ~@(when store? [out `(raster.arrays/alloc-like ~xs ~n)])]
       (loop [~i 0 ~@(when acc [acc init])]
         (if (< ~i ~n)
           (let [~@(mapcat (fn [x] [x `(raster.arrays/aget ~x ~i)]) bindings)
                 ~step ~body]
             ~@(when store? [`(raster.arrays/aset ~out ~i ~step)])
             (recur (inc ~i) ~@(when acc [step])))
           ~(if store? out acc))))))

(declare array-region)

;; A number literal has no precision of its own: a fold seeded by one takes
;; the carrier of its update (raster.compiler.core.checked, adapt-literals).
;; TypedClojure types a loop carry by its initial value, so
;; `(reduce! [m 0.0] [xs] (n/max m xs))` over floats would carry a Double
;; into a method that has no [Double Float] arm. A carry whose seed is a
;; literal (checked/literal-seed) is checked at the element carrier of the
;; first array instead, fitted to the literal (a decimal literal never takes
;; an integer carrier). The importer reads the update at that carrier
;; (checked/update-carrier); when it gives the carry a wider carrier, the
;; carry is checked once more at that one. The carry keeps an assumed
;; carrier only where the check closes and the importer's recurrence stays
;; there, so `adapt-literals` decides the same carrier. Otherwise the fold
;; is checked as written. The seed is checked on its own; the importer
;; converts it to the carry's carrier.

(defn- trial
  "Check under a fresh error log. The checked node, and whether it checked
  without errors; nil for a checker exception."
  [check opts]
  (let [errors (atom [])]
    (when-let [node (try (check (assoc opts ::uvs/type-errors errors))
                         (catch clojure.lang.ExceptionInfo _ nil))]
      [node (empty? @errors)])))

(defn- type-tag [t] (inf/checked-node-tag {u/expr-type (r/ret t)}))

(defn- assuming
  "opts under which the carry binding `acc` (this symbol object) has the
  type t, its initial value checked on its own."
  [opts acc t]
  (let [check (::cljc-chk/check-expr opts)]
    (assoc opts ::cljc-chk/check-expr
           (fn [e expected o]
             (if (and (= :binding (:op e)) (identical? acc (:form e)))
               (assoc (check e nil o) u/expr-type (r/ret t))
               (check e expected o))))))

(defn- outer-bindings
  "The bindings of the free locals of a checked node, as the importer reads
  an outer binding (checked/import-open-body). A `let`-bound number is
  analyzed: the analyzer keeps that initial value unanalyzed."
  [node opts]
  (let [check-expr (::cljc-chk/check-expr opts)
        locals (fn locals [n]
                 (if (= :local (:op n))
                   [n]
                   (mapcat #(let [v (get n %)] (if (vector? v) (mapcat locals v) (locals v)))
                           (:children n))))]
    (into {} (map (fn [n]
                    [(:atom n)
                     (let [init (:init n)]
                       (cond-> (assoc n :op :binding)
                         (and (= :let (:local n)) (= :unanalyzed (:op init)) (number? (:form init)))
                         (assoc :init (first (trial #(check-expr init nil %) opts)))))]))
          (locals node))))

(defn- literal-carry
  "The checked fold with its carry typed by its recurrence, when its seed is
  a literal and an assumption closes (see above); else nil. The region
  annotation records the carrier as :recurrence."
  [kind check [acc init] arrays {:keys [env]} opts]
  (let [check-expr (::cljc-chk/check-expr opts)
        alone #(first (trial (fn [o] (check-expr (ana2/unanalyzed % env o) nil o)) opts))
        seed (alone init)
        k (when seed (checked/literal-seed seed (outer-bindings seed opts)))
        element (when k (some-> (alone (first arrays)) u/expr-type r/ret-t array-type->element-type type-tag))
        region {:kind kind :arity (count arrays)}
        at (fn [c]
             (let [acc (vary-meta acc assoc ::carry c)
                   t (c/RClass-of (symbol (.getName ^Class (types/primitive-info c))) opts)]
               (when-let [[node closed?] (trial #(check [acc init] (assuming % acc t)) opts)]
                 (let [node (assoc node ::array-region (assoc region :recurrence c))
                       {:keys [carry elements body]} (array-region node)
                       update (or (when body
                                    (checked/update-carrier (into [carry] elements) body
                                                            (outer-bindings body opts) [c]))
                                  (some-> body u/expr-type r/ret-t type-tag))]
                   [node closed? (checked/carry-carrier k [c update])]))))]
    (when-let [c0 (when element (checked/carry-carrier k [element]))]
      (loop [c c0 more 1]
        (when-let [[node closed? next] (at c)]
          (cond (and closed? (= next c)) node
                (and next (not= next c) (pos? more)) (recur next (dec more))))))))

(defn- check-array [kind expr expected opts]
  (let [[_ & args] (:form expr)
        [carry arrays body] (if (= kind :map) (cons nil args) args)
        check-expr (::cljc-chk/check-expr opts)
        check (fn [carry opts]
                (-> (array-expansion kind carry arrays body)
                    (ana2/unanalyzed (:env expr) opts)
                    (ana2/inherit-top-level expr) (check-expr expected opts)))
        ;; Only the exact, unsliced form has this interpretation. The checker
        ;; owns the expansion. Consumers get lexical binders, never source names.
        exact? (and (= (count args) (if carry 3 2)) (vector? arrays) (seq arrays)
                    (every? simple-symbol? arrays) (= (count arrays) (count (distinct arrays)))
                    (or (= kind :map) (and (vector? carry) (= 2 (count carry))
                                           (simple-symbol? (first carry)))))
        checked (or (when (and exact? carry)
                      (literal-carry kind check carry arrays expr opts))
                    (check carry opts))]
    (if (and exact? (not (::array-region checked)))
      (assoc checked ::array-region {:kind kind :arity (count arrays)})
      checked)))

(defn array-region
  "Read lexical children from the final checked AST. Analyzer passes can
  replace binding identities after check-array returns. Never retain a
  separate copy of those children in the producer annotation. A carry
  typed by its recurrence (a literal seed) has its carrier as :recurrence."
  [node]
  (when-let [{:keys [kind arity recurrence]} (::array-region node)]
    (let [loop-node (get-in node [:body :ret])
          step (get-in loop-node [:body :ret :then])
          bs (:bindings step)]
      (when (and (= :let (:op node)) (= :loop (:op loop-node)) (= :let (:op step))
                 (= (if (= kind :map) 1 2) (count (:bindings loop-node)))
                 (= (inc arity) (count bs)))
        (cond-> {:kind kind :elements (pop bs) :body (:init (peek bs))
                 :carry (second (:bindings loop-node))}
          recurrence (assoc :recurrence recurrence))))))

(defuspecial defuspecial__broadcast
  "Type rule for raster.core/broadcast"
  [expr expected opts]
  (check-array :map expr expected opts))

(unan/install-defuspecial
 'raster.core/broadcast
 'raster.compiler.core.tc-extensions/defuspecial__broadcast)

(defuspecial defuspecial__reduce!
  "Type rule for raster.core/reduce!"
  [expr expected opts]
  (check-array :reduce expr expected opts))

(unan/install-defuspecial
 'raster.core/reduce!
 'raster.compiler.core.tc-extensions/defuspecial__reduce!)

(defuspecial defuspecial__scan
  "Type rule for raster.core/scan"
  [expr expected opts]
  (check-array :scan expr expected opts))

(unan/install-defuspecial
 'raster.core/scan
 'raster.compiler.core.tc-extensions/defuspecial__scan)

;; ================================================================
;; Par combinator IR forms (raster.par/pmap, map!, reduce)
;;
;; These IR forms appear in post-walker code (fixpoint stage).
;; TC needs to type-check through them for binding-tag inference.
;; Each is rewritten to a TC-checkable sequential equivalent.
;; ================================================================

(defn- cast->alloc-fn
  "Map a cast symbol to the corresponding array allocation function."
  [cast-sym]
  (case cast-sym
    float  'clojure.core/float-array
    double 'clojure.core/double-array
    long   'clojure.core/long-array
    int    'clojure.core/int-array
    'clojure.core/double-array))

(defn- pmap-tc-expansion
  "Rewrite (raster.par/pmap idx bound cast body) into TC-checkable form.
  Semantics: allocate array, fill with body result, return array."
  [idx-sym bound-expr cast-fn body-expr]
  (let [out-sym   '__tc_pmap_out
        n-sym     '__tc_pmap_n
        alloc-fn  (cast->alloc-fn cast-fn)
        store-expr (if cast-fn `(~cast-fn ~body-expr) `(double ~body-expr))]
    `(let [~n-sym (int ~bound-expr)
           ~out-sym (~alloc-fn ~n-sym)]
       (dotimes [~idx-sym ~n-sym]
         (clojure.core/aset ~out-sym ~idx-sym ~store-expr))
       ~out-sym)))

(defuspecial defuspecial__pmap
  "Type rule for raster.par/pmap (pure parallel map IR form)"
  [{[_ idx-sym bound-expr cast-fn body-expr] :form :keys [env] :as expr} expected opts]
  (let [check-expr (::cljc-chk/check-expr opts)
        rewritten  (pmap-tc-expansion idx-sym bound-expr cast-fn body-expr)]
    (-> rewritten
        (ana2/unanalyzed env opts)
        (ana2/inherit-top-level expr)
        (check-expr expected opts))))

(unan/install-defuspecial
 'raster.par/pmap
 'raster.compiler.core.tc-extensions/defuspecial__pmap)

(defn- reduce-tc-expansion
  "Rewrite (raster.par/reduce acc init idx bound body) into TC-checkable loop."
  [acc-sym init-expr idx-sym bound-expr body-expr]
  (let [n-sym '__tc_reduce_n]
    `(let [~n-sym (int ~bound-expr)]
       (loop [~idx-sym (int 0) ~acc-sym ~init-expr]
         (if (clojure.core/< ~idx-sym ~n-sym)
           (recur (clojure.core/unchecked-inc-int ~idx-sym) ~body-expr)
           ~acc-sym)))))

(defuspecial defuspecial__reduce
  "Type rule for raster.par/reduce (parallel reduction)"
  [{[_ acc-sym init-expr idx-sym bound-expr body-expr] :form :keys [env] :as expr} expected opts]
  (let [check-expr (::cljc-chk/check-expr opts)
        rewritten  (reduce-tc-expansion acc-sym init-expr idx-sym bound-expr body-expr)]
    (-> rewritten
        (ana2/unanalyzed env opts)
        (ana2/inherit-top-level expr)
        (check-expr expected opts))))

(unan/install-defuspecial
 'raster.par/reduce
 'raster.compiler.core.tc-extensions/defuspecial__reduce)

(defn- map!-tc-expansion
  "Rewrite (raster.par/map! out idx bound cast body) into TC-checkable form.
  Also handles offset variant: (raster.par/map! out idx bound :offset base cast body)"
  [out-sym idx-sym bound-expr offset-base cast-fn body-expr]
  (let [n-sym      '__tc_map_n
        store-expr (if cast-fn `(~cast-fn ~body-expr) body-expr)]
    (if offset-base
      (let [base-sym '__tc_map_base]
        `(let [~n-sym (int ~bound-expr)
               ~base-sym (int ~offset-base)]
           (dotimes [~idx-sym ~n-sym]
             (clojure.core/aset ~out-sym
                                (clojure.core/unchecked-add-int ~base-sym ~idx-sym)
                                ~store-expr))
           ~out-sym))
      `(let [~n-sym (int ~bound-expr)]
         (dotimes [~idx-sym ~n-sym]
           (clojure.core/aset ~out-sym ~idx-sym ~store-expr))
         ~out-sym))))

(defuspecial defuspecial__map!
  "Type rule for raster.par/map! (imperative parallel map)"
  [{:keys [form env] :as expr} expected opts]
  (let [check-expr (::cljc-chk/check-expr opts)
        args (rest form)
        ;; Parse standard vs offset variant
        [out-sym idx-sym bound-expr offset-base cast-fn body-expr]
        (if (= :offset (nth args 3 nil))
          ;; Offset: (map! out idx bound :offset base cast body)
          [(nth args 0) (nth args 1) (nth args 2) (nth args 4) (nth args 5) (nth args 6)]
          ;; Standard: (map! out idx bound cast body)
          [(nth args 0) (nth args 1) (nth args 2) nil (nth args 3) (nth args 4)])
        rewritten (map!-tc-expansion out-sym idx-sym bound-expr offset-base cast-fn body-expr)]
    (-> rewritten
        (ana2/unanalyzed env opts)
        (ana2/inherit-top-level expr)
        (check-expr expected opts))))

(unan/install-defuspecial
 'raster.par/map!
 'raster.compiler.core.tc-extensions/defuspecial__map!)
