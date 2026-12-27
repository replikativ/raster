(ns raster.numeric
  "Polymorphic arithmetic for raster typed dispatch.

  Provides +, -, *, / as deftm generic functions that dispatch
  on argument types. Extend with deftm for custom numeric types.

  They extend Clojure's operators, so a namespace can replace those by
  these: where clojure.core returns a value for Long, Double, BigInt and
  BigDecimal operands, at any arity, they return the same one, and where it
  throws on nil they throw. Float and Integer stay narrow. A result type
  never depends on the values, so three results differ: / of two integers
  is a Double, and min and max of mixed operands have the promoted type.

  Usage:
    (ns my.solver
      (:refer-clojure :exclude [+ - * / zero? min max abs])
      (:require [raster.numeric :refer [+ - * / zero]]))"
  (:refer-clojure :exclude [+ - * / zero? min max abs sqrt pow
                            mod rem quot
                            bit-and bit-or bit-xor bit-not
                            bit-shift-left bit-shift-right
                            unsigned-bit-shift-right
                            < <= > >= ==
                            even? odd? pos? neg?
                            infinite?
                            aget aset alength aclone])
  (:require [raster.core :refer [deftm]]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.inference :as inference]
            [raster.compiler.core.dispatch :as dispatch :refer [set-variadic!]]
            [raster.arrays :refer [aget aset alength aclone]]
            [raster.types.promote :as promote]))

;; Helper: call through dispatch without walker devirtualization.
;; The walker only devirtualizes direct (deftm-fn arg ...) calls.
;; Wrapping in a plain defn prevents the walker from resolving
;; the recursive (op px py) to a wrong specific method.
(defn- redispatch [op x y] (op x y))

;; Clojure's own operator on boxed Numbers, for the types this namespace has
;; no method for. Called through a plain defn, so the compiler keeps the
;; generic call and does not choose a primitive one.
(defn- host ([op x] (op x)) ([op x y] (op x y)))

(defn- promoted
  "Apply op to the operands at their promoted type, or Clojure's operator
  when no rule or no further method applies."
  [op host-op x y]
  (let [[px py] (promote/promote x y)]
    (if (or (nil? px) (and (identical? (class px) (class x)) (identical? (class py) (class y))))
      (host-op x y)
      (op px py))))

(defn- extremum
  "Clojure's min or max of the operands, which compares them exactly, at the
  type both promote to. Without a rule that is the type of their sum, except
  for ratios, which stay as they are."
  [op host-op x y]
  (promoted op
            (fn [x y]
              (let [z (host-op x y)]
                (cond
                  (or (identical? (class x) (class y)) (ratio? x) (ratio? y)) z
                  (or (float? x) (float? y)) (double z)
                  (or (decimal? x) (decimal? y)) (bigdec z)
                  (and (integer? x) (integer? y)) (bigint z)
                  :else z)))
            x y))

;; ================================================================
;; Keep primitive semantics attached to the exact methods that establish
;; them. A later overload, even with identical tags, is a different method.
(defn- binary-method [v tag]
  (let [entry (first (filter #(= [tag tag] (:tags %))
                             (get @(:raster.core/dispatch-table (meta v)) 2)))]
    (select-keys entry [:target-fn :typed-target-fn])))

;; Polymorphic addition
;; ================================================================

(deftm + "Add two numbers. Dispatches on argument types with promotion fallback."
  [x :- Long, y :- Long] :- Long (clojure.core/+ x y))
(deftm + [x :- Double, y :- Double] :- Double (clojure.core/+ x y))
(deftm + [x :- Float, y :- Float] :- Float (float (clojure.core/+ x y)))
(def ^:private float-sum (binary-method #'+ 'float))
(def ^:private double-sum (binary-method #'+ 'double))
(deftm + [x :- Integer, y :- Integer] :- Integer (unchecked-add-int x y))
(deftm + [x :- Number, y :- Number] :- Number (promoted + clojure.core/+ x y))

;; ================================================================
;; Polymorphic subtraction
;; ================================================================

(deftm - "Negate or subtract. Unary negation and binary subtraction with type dispatch."
  [x :- Long] :- Long (clojure.core/- x))
(deftm - [x :- Double] :- Double (clojure.core/- x))
(deftm - [x :- Float] :- Float (float (clojure.core/- x)))
(deftm - [x :- Long, y :- Long] :- Long (clojure.core/- x y))
(deftm - [x :- Double, y :- Double] :- Double (clojure.core/- x y))
(deftm - [x :- Float, y :- Float] :- Float (float (clojure.core/- x y)))
(deftm - [x :- Integer] :- Integer (unchecked-negate-int x))
(deftm - [x :- Integer, y :- Integer] :- Integer (unchecked-subtract-int x y))
(deftm - [x :- Number, y :- Number] :- Number (promoted - clojure.core/- x y))

;; ================================================================
;; Polymorphic multiplication
;; ================================================================

(deftm * "Multiply two numbers. Dispatches on argument types with promotion fallback."
  [x :- Long, y :- Long] :- Long (clojure.core/* x y))
(deftm * [x :- Double, y :- Double] :- Double (clojure.core/* x y))
(deftm * [x :- Float, y :- Float] :- Float (float (clojure.core/* x y)))
(def ^:private float-product (binary-method #'* 'float))
(def ^:private double-product (binary-method #'* 'double))

(defn ^:no-doc floating-operation [dtype v entry]
  (let [op (cond (identical? v #'+) :add (identical? v #'*) :multiply)
        expected (case dtype
                   :double (case op :add double-sum :multiply double-product nil)
                   :float (case op :add float-sum :multiply float-product nil))]
    (when (and (:target-fn expected)
               (identical? (:target-fn expected) (:target-fn entry))
               (identical? (:typed-target-fn expected) (:typed-target-fn entry)))
      op)))

(defn ^:no-doc double-operation [v entry]
  (floating-operation :double v entry))

(deftm * [x :- Integer, y :- Integer] :- Integer (unchecked-multiply-int x y))
;; Signed byte products widen before accumulation. Keep their result width
;; independent of whether a Number fallback or JVM widening would win.
(deftm * [x :- Byte, y :- Byte] :- Long (clojure.core/* (long x) (long y)))
(deftm * [x :- Number, y :- Number] :- Number (promoted * clojure.core/* x y))

;; ================================================================
;; Polymorphic division
;; ================================================================

(deftm / "Divide two numbers. Integer pairs use floating division. Use quot for a truncated integer result."
  [x :- Long, y :- Long] :- Double (clojure.core// (double x) (double y)))
(deftm / [x :- Double, y :- Double] :- Double (clojure.core// x y))
(deftm / [x :- Float, y :- Float] :- Float (float (clojure.core// x y)))
(deftm / [x :- Integer, y :- Integer] :- Double (clojure.core// (double x) (double y)))

(defn- integer-quotient
  "x / y of two integers as a Double. Beyond the range of Double it is the
  exact quotient that is converted."
  [x y]
  (let [dx (double x) dy (double y)]
    (if (or (clojure.core/zero? dy) (and (Double/isFinite dx) (Double/isFinite dy)))
      (clojure.core// dx dy)
      (double (clojure.core// x y)))))

(defn- quotient
  "x / y for operands without a method of their own."
  ([x] (if (integer? x) (integer-quotient 1 x) (clojure.core// x)))
  ([x y] (if (and (integer? x) (integer? y))
           (integer-quotient x y)
           (promoted / clojure.core// x y))))

(deftm / [x :- Number, y :- Number] :- Number (quotient x y))

;; ================================================================
;; Promotion-only fallbacks for non-Number types (defvalue types)
;; These are less specific than Number+Number, catching custom types
;; that don't extend java.lang.Number but have promote rules.
;; ================================================================

(deftm + [x :- Object, y :- Object]
  (if-let [[px py] (promote/promote x y)]
    (if (and (identical? (class px) (class x))
             (identical? (class py) (class y)))
      (throw (ex-info (str "No method for + with same-type " (class x))
                      {:types [(class x) (class y)]}))
      (redispatch + px py))
    (throw (ex-info (str "No promotion rule for + with types "
                         (.getSimpleName (class x)) " and "
                         (.getSimpleName (class y)))
                    {:types [(class x) (class y)]}))))

(deftm - [x :- Object, y :- Object]
  (if-let [[px py] (promote/promote x y)]
    (if (and (identical? (class px) (class x))
             (identical? (class py) (class y)))
      (throw (ex-info (str "No method for - with same-type " (class x))
                      {:types [(class x) (class y)]}))
      (redispatch - px py))
    (throw (ex-info (str "No promotion rule for - with types "
                         (.getSimpleName (class x)) " and "
                         (.getSimpleName (class y)))
                    {:types [(class x) (class y)]}))))

(deftm * [x :- Object, y :- Object]
  (if-let [[px py] (promote/promote x y)]
    (if (and (identical? (class px) (class x))
             (identical? (class py) (class y)))
      (throw (ex-info (str "No method for * with same-type " (class x))
                      {:types [(class x) (class y)]}))
      (redispatch * px py))
    (throw (ex-info (str "No promotion rule for * with types "
                         (.getSimpleName (class x)) " and "
                         (.getSimpleName (class y)))
                    {:types [(class x) (class y)]}))))

(deftm / [x :- Object, y :- Object]
  (if-let [[px py] (promote/promote x y)]
    (if (and (identical? (class px) (class x))
             (identical? (class py) (class y)))
      (throw (ex-info (str "No method for / with same-type " (class x))
                      {:types [(class x) (class y)]}))
      (redispatch / px py))
    (throw (ex-info (str "No promotion rule for / with types "
                         (.getSimpleName (class x)) " and "
                         (.getSimpleName (class y)))
                    {:types [(class x) (class y)]}))))

;; Publish ordinary library methods for primitive mixed arithmetic. Choose
;; the common domain once from the built-in rules. Both call paths then
;; see the same conversions and invoke the same homogeneous method. Each
;; method records that it is a promotion of that method
;; (dispatch/record-promotion!). A `narrow` operand is one of a storage type,
;; as read from a byte array. It has a method beside each carrier that it
;; promotes to; the pairs without a rule keep the Number method.
(defmacro ^:private def-mixed-arithmetic [domains narrow & ops]
  (let [tags (into {} (map (fn [[tag cls]] [cls tag]) types/primitive-info))
        annotation (fn [tag] (symbol (.getSimpleName ^Class (types/primitive-info tag))))]
    (cons 'do
          (for [a (concat domains narrow) b (concat domains narrow)
                :when (and (not= a b) (some (set domains) [a b]))
                :let [cast (tags (promote/promote-type (types/primitive-info a)
                                                       (types/primitive-info b)))]
                :when (or cast (not-any? (set narrow) [a b]))
                :let [arg (fn [tag x] (if (= tag cast) x (list cast x)))]
                op ops
                :let [sig (when cast (inference/registered-call-signature op [cast cast]))
                      result (:return-tag sig)]]
            (do
              (when-not (and (= [cast cast] (:tags sig)) (types/primitive-info result))
                (throw (ex-info "Missing primitive arithmetic signature"
                                {:operation op :arguments [a b] :domain cast})))
              (list 'do
                    (list 'deftm op ['x :- (annotation a) 'y :- (annotation b)] :- (annotation result)
                          (list op (arg a 'x) (arg b 'y)))
                    (list `dispatch/record-promotion! (list 'var op)
                          (list 'quote [a b]) (list 'quote [cast cast]))))))))

(def-mixed-arithmetic [int long float double] [byte short] + - * /)

;; The calls with no and with one argument.
(deftm + [] :- Long 0)
(deftm * [] :- Long 1)
(deftm + [x :- Long] :- Long x)
(deftm + [x :- Double] :- Double x)
(deftm + [x :- Float] :- Float x)
(deftm + [x :- Integer] :- Integer x)
(deftm + [x :- Number] :- Number (host clojure.core/+ x))
(deftm - [x :- Number] :- Number (host clojure.core/- x))
(deftm * [x :- Long] :- Long x)
(deftm * [x :- Double] :- Double x)
(deftm * [x :- Float] :- Float x)
(deftm * [x :- Integer] :- Integer x)
(deftm * [x :- Number] :- Number (host clojure.core/* x))
(deftm / [x :- Long] :- Double (clojure.core// 1.0 (double x)))
(deftm / [x :- Double] :- Double (clojure.core// 1.0 x))
(deftm / [x :- Float] :- Float (float (clojure.core// 1.0 x)))
(deftm / [x :- Integer] :- Double (clojure.core// 1.0 (double x)))
(deftm / [x :- Number] :- Number (quotient x))

(set-variadic! #'+ :fold)
(set-variadic! #'* :fold)
(set-variadic! #'- :fold)
(set-variadic! #'/ :fold)

;; ================================================================
;; Number tower: abs, sign, clamp, min, max, zero?
;; ================================================================

(deftm abs "Return the absolute value."
  [x :- Long] :- Long (Math/abs x))
(deftm abs [x :- Double] :- Double (Math/abs x))
(deftm abs [x :- Float] :- Float (Math/abs (float x)))
(deftm abs [x :- Integer] :- Integer (Math/abs (int x)))
(deftm abs [x :- Number] :- Number (host clojure.core/abs x))

(deftm sign "Return the sign of x: -1, 0, or 1."
  [x :- Long] :- Long (Long/signum x))
(deftm sign [x :- Double] :- Double (Math/signum x))

(deftm clamp "Clamp x to the interval [lo, hi]."
  [x :- Long, lo :- Long, hi :- Long] :- Long
  (Math/clamp x lo hi))
(deftm clamp [x :- Double, lo :- Double, hi :- Double] :- Double
  (Math/clamp x lo hi))

(deftm min "Return the smaller of two values."
  [x :- Long, y :- Long] :- Long (Math/min x y))
(deftm min [x :- Double, y :- Double] :- Double (Math/min x y))
(deftm min [x :- Float, y :- Float] :- Float (Math/min (float x) (float y)))
(deftm min [x :- Integer, y :- Integer] :- Integer (Math/min (int x) (int y)))
(deftm min [x :- Number, y :- Number] :- Number (extremum min clojure.core/min x y))
(deftm min [x :- Long] :- Long x)
(deftm min [x :- Double] :- Double x)
(deftm min [x :- Float] :- Float x)
(deftm min [x :- Integer] :- Integer x)
(deftm min [x :- Number] :- Number x)

(deftm max "Return the larger of two values."
  [x :- Long, y :- Long] :- Long (Math/max x y))
(deftm max [x :- Double, y :- Double] :- Double (Math/max x y))
(deftm max [x :- Float, y :- Float] :- Float (Math/max (float x) (float y)))
(deftm max [x :- Integer, y :- Integer] :- Integer (Math/max (int x) (int y)))
(deftm max [x :- Number, y :- Number] :- Number (extremum max clojure.core/max x y))
(deftm max [x :- Long] :- Long x)
(deftm max [x :- Double] :- Double x)
(deftm max [x :- Float] :- Float x)
(deftm max [x :- Integer] :- Integer x)
(deftm max [x :- Number] :- Number x)

(set-variadic! #'min :fold)
(set-variadic! #'max :fold)

(deftm sqrt "Return the square root of x."
  [x :- Double] :- Double (Math/sqrt x))
(deftm sqrt [x :- Float] :- Float (float (Math/sqrt (double x))))

(deftm pow "Raise x to the power n."
  [x :- Double, n :- Double] :- Double (Math/pow x n))
(deftm pow [x :- Double, n :- Long] :- Double (Math/pow x (double n)))
(deftm pow [x :- Float, n :- Float] :- Float (float (Math/pow (double x) (double n))))
(deftm pow [x :- Float, n :- Long] :- Float (float (Math/pow (double x) (double n))))

(deftm fast-pow
  "Fast approximate x^n for x > 0, via 2^(n·log2 x) with degree-5 minimax-fit
  polynomials over the IEEE mantissa/exponent split. Max relative error
  ~2.4e-5 over x∈[1e-3,100], n∈[0.5,1.1].

  For perf-sensitive code where ~1e-5 accuracy is acceptable (e.g. SGD layout
  gradients, where the result is clipped anyway). Requires x > 0 — NOT a
  full-precision drop-in for pow. Avoids Math/pow's slow libm range reduction:
  ~15 FP ops + 2 bit casts, all inline-able."
  [x :- Double, n :- Double] :- Double
  (let [bits (Double/doubleToRawLongBits x)
        ;; log2(x) = unbiased-exponent + log2(mantissa), mantissa in [1,2)
        xexp (double (- (bit-and (unsigned-bit-shift-right bits 52) 0x7ff) 1023))
        mant (Double/longBitsToDouble
              (bit-or (bit-and bits 0xfffffffffffff) 0x3ff0000000000000))
        ;; Horner: log2(mant) ≈ ((((c5 m + c4) m + c3) m + c2) m + c1) m + c0
        lm   (+ (* (+ (* (+ (* (+ (* (+ (* 0.04342890785229833 mant)
                                        -0.4048671746887665) mant)
                                  1.5939013644311786) mant)
                            -3.4924942814448627) mant)
                      5.046876046257392) mant)
                -2.7868129542772677)
        pw   (* n (+ xexp lm))
        ;; 2^pw = 2^floor(pw) · 2^frac(pw)
        fi   (Math/floor pw)
        fr   (- pw fi)
        q    (+ (* (+ (* (+ (* (+ (* (+ (* 0.001894379423521989 fr)
                                        0.008940582529443615) fr)
                                  0.05587655686843709) fr)
                            0.24013169187238942) fr)
                      0.6931567766987405) fr)
                0.9999997696337165)
        scale (Double/longBitsToDouble
               (bit-shift-left (+ (long fi) 1023) 52))]
    (* q scale)))

;; Extract the real-valued part of any numeric type.
;; For plain numbers, identity. For Dual types, extracts .v.
;; Used by ODE step-size control (error norms should NOT be differentiated).
(deftm real-value "Extract the real-valued part. Identity for plain numbers; extracts .v for Dual types."
  [x :- Double] :- Double x)
(deftm real-value [x :- Long] :- Double (double x))
(deftm real-value [x :- Float] :- Double (double x))
(deftm real-value [x :- Number] :- Double (.doubleValue ^Number x))

;; Extract first derivative with respect to a seeded scalar direction.
;; For plain numbers this is always zero (constant w.r.t. the seed).
;; AD backends (Dual, Jet, ...) extend this operation with deftm methods.
(deftm derivative-value "Extract the derivative component. Returns 0.0 for plain numbers; AD types override."
  [x :- Double] :- Double 0.0)
(deftm derivative-value [x :- Long] :- Double 0.0)
(deftm derivative-value [x :- Float] :- Double 0.0)
(deftm derivative-value [x :- Number] :- Double 0.0)

(deftm zero? "Return true if x is zero."
  [x :- Long] (clojure.core/== x 0))
(deftm zero? [x :- Double] (clojure.core/== x 0.0))
(deftm zero? [x :- Float] (clojure.core/== x (float 0.0)))
(deftm zero? [x :- Integer] (clojure.core/== x 0))
(deftm zero? [x :- Number] :- Boolean (host clojure.core/zero? x))

;; ================================================================
;; Generic constructors
;; ================================================================

(deftm zero "Return the zero value for x's type. Also works on arrays (returns zero-filled copy)."
  [x :- Long] :- Long 0)
(deftm zero [x :- Double] :- Double 0.0)
(deftm zero [x :- Float] :- Float (float 0.0))
(deftm zero [x :- Integer] :- Integer (int 0))
(deftm zero [x :- (Array double)] :- (Array double) (double-array (alength x)))
(deftm zero [x :- (Array long)] :- (Array long) (long-array (alength x)))
(deftm zero [x :- (Array float)] :- (Array float) (float-array (alength x)))

(deftm one "Return the multiplicative identity for x's type."
  [x :- Long] :- Long 1)
(deftm one [x :- Double] :- Double 1.0)
(deftm one [x :- Float] :- Float (float 1.0))
(deftm one [x :- Integer] :- Integer (int 1))

;; Julia-style oftype: convert val to match ref's type.
;; Use in (All [T] ...) bodies to get type-correct constants:
;;   (oftype x 1.0) → (float 1.0) when x is Float or (Array float)
(deftm oftype "Convert val to match ref's type. Julia-style oftype for parametric code."
  [ref :- Double, val :- Double] :- Double val)
(deftm oftype [ref :- Float, val :- Double] :- Float (float val))
(deftm oftype [ref :- Float, val :- Float] :- Float val)
(deftm oftype [ref :- Double, val :- Float] :- Double (double val))
(deftm oftype [ref :- Long, val :- Long] :- Long val)
(deftm oftype [ref :- Integer, val :- Long] :- Integer (int val))
(deftm oftype [ref :- Float, val :- Long] :- Float (float val))
(deftm oftype [ref :- Double, val :- Long] :- Double (double val))
;; Array variants: extract element type from array reference
(deftm oftype [ref :- (Array double), val :- Double] :- Double val)
(deftm oftype [ref :- (Array float), val :- Double] :- Float (float val))
(deftm oftype [ref :- (Array float), val :- Float] :- Float val)
(deftm oftype [ref :- (Array double), val :- Float] :- Double (double val))
(deftm oftype [ref :- (Array long), val :- Long] :- Long val)
(deftm oftype [ref :- (Array int), val :- Long] :- Integer (int val))
(deftm oftype [ref :- (Array double), val :- Long] :- Double (double val))
(deftm oftype [ref :- (Array float), val :- Long] :- Float (float val))

(deftm similar "Allocate a new uninitialized array of the same type and length as a."
  [a :- (Array double)] :- (Array double) (double-array (alength a)))
(deftm similar [a :- (Array long)] :- (Array long) (long-array (alength a)))
(deftm similar [a :- (Array float)] :- (Array float) (float-array (alength a)))
(deftm similar [a :- (Array int)] :- (Array int) (int-array (alength a)))
(deftm similar [a :- objects] :- objects (make-array Object (alength a)))

(deftm zero [x :- (Array int)] :- (Array int) (int-array (alength x)))

;; Type-dispatched infinity values (for generic amax/amin accumulators)
(deftm neg-inf-val "Return negative infinity for x's type. Used as initial accumulator for max reductions."
  [x :- Double] :- Double Double/NEGATIVE_INFINITY)
(deftm neg-inf-val [x :- Float] :- Float Float/NEGATIVE_INFINITY)
(deftm pos-inf-val "Return positive infinity for x's type. Used as initial accumulator for min reductions."
  [x :- Double] :- Double Double/POSITIVE_INFINITY)
(deftm pos-inf-val [x :- Float] :- Float Float/POSITIVE_INFINITY)

;; ================================================================
;; Array element-wise arithmetic — parametric over element type.
;; Allocating ops overload +, -, *, / on array types.
;; ================================================================

;; --- array + array ---
(deftm + [a :- (Array double), b :- (Array double)] :- (Array double)
  (let [n (Math/min (long (alength a)) (long (alength b)))
        out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/+ (aget a i) (aget b i))))
    out))
(deftm + [a :- (Array float), b :- (Array float)] :- (Array float)
  (let [n (Math/min (long (alength a)) (long (alength b)))
        out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/+ (aget a i) (aget b i))))
    out))

;; --- scalar * array ---
(deftm * [c :- Double, a :- (Array double)] :- (Array double)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/* c (aget a i)))) out))
(deftm * [a :- (Array double), c :- Double] :- (Array double)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/* (aget a i) c))) out))
(deftm * [c :- Float, a :- (Array float)] :- (Array float)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/* c (aget a i)))) out))
(deftm * [a :- (Array float), c :- Float] :- (Array float)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/* (aget a i) c))) out))

;; --- array negation / subtraction ---
(deftm - [a :- (Array double)] :- (Array double)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/- (aget a i)))) out))
(deftm - [a :- (Array float)] :- (Array float)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/- (aget a i)))) out))
(deftm - [a :- (Array double), b :- (Array double)] :- (Array double)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/- (aget a i) (aget b i)))) out))
(deftm - [a :- (Array float), b :- (Array float)] :- (Array float)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core/- (aget a i) (aget b i)))) out))

;; --- array / scalar ---
(deftm / [a :- (Array double), c :- Double] :- (Array double)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core// (aget a i) c))) out))
(deftm / [a :- (Array float), c :- Float] :- (Array float)
  (let [n (alength a) out (similar a)]
    (dotimes [i n] (aset out i (clojure.core// (aget a i) c))) out))

;; ================================================================
;; In-place array operations — parametric
;; ================================================================

(deftm add! "Element-wise a + b, storing result in out. Returns out."
  (All [T] [out :- (Array T), a :- (Array T), b :- (Array T)]
       :- (Array T)
       (let [n (alength out)]
         (dotimes [i n] (aset out i (clojure.core/+ (aget a i) (aget b i))))
         out)))

(deftm sub! "Element-wise a - b, storing result in out. Returns out."
  (All [T] [out :- (Array T), a :- (Array T), b :- (Array T)]
       :- (Array T)
       (let [n (alength out)]
         (dotimes [i n] (aset out i (clojure.core/- (aget a i) (aget b i))))
         out)))

(deftm scale! "Scale array a by scalar c, storing result in out. Returns out."
  (All [T] [out :- (Array T), c :- T, a :- (Array T)]
       :- (Array T)
       (let [n (alength out)]
         (dotimes [i n] (aset out i (clojure.core/* c (aget a i))))
         out)))

(deftm axpy! "Compute a + c*b element-wise, storing result in out. Returns out."
  (All [T] [out :- (Array T), a :- (Array T), c :- T, b :- (Array T)]
       :- (Array T)
       (let [n (alength out)]
         (dotimes [i n] (aset out i (clojure.core/+ (aget a i) (clojure.core/* c (aget b i)))))
         out)))

;; ================================================================
;; Integer division and modulo
;; ================================================================

(deftm mod "Return x mod y (floored modulus, always non-negative for positive y)."
  [x :- Long, y :- Long] :- Long (clojure.core/mod x y))
(deftm mod [x :- Integer, y :- Integer] :- Integer (int (clojure.core/mod x y)))
(deftm mod [x :- Double, y :- Double] :- Double (clojure.core/mod x y))
(deftm mod [x :- Float, y :- Float] :- Float (float (clojure.core/mod x y)))
(deftm mod [x :- Number, y :- Number] :- Number (promoted mod clojure.core/mod x y))

(deftm rem "Return the remainder of x / y (truncated division)."
  [x :- Long, y :- Long] :- Long (clojure.core/rem x y))
(deftm rem [x :- Integer, y :- Integer] :- Integer (int (clojure.core/rem x y)))
(deftm rem [x :- Double, y :- Double] :- Double (clojure.core/rem x y))
(deftm rem [x :- Float, y :- Float] :- Float (clojure.core/rem x y))
(deftm rem [x :- Number, y :- Number] :- Number (promoted rem clojure.core/rem x y))

(deftm quot "Return the integer quotient of x / y (truncated toward zero)."
  [x :- Long, y :- Long] :- Long (Math/divideExact x y))
(deftm quot [x :- Integer, y :- Integer] :- Integer (Math/divideExact x y))
(deftm quot [x :- Double, y :- Double] :- Double (clojure.core/quot x y))
(deftm quot [x :- Float, y :- Float] :- Float (clojure.core/quot x y))
(deftm quot [x :- Number, y :- Number] :- Number (promoted quot clojure.core/quot x y))

;; ================================================================
;; Bitwise operations
;; ================================================================

(deftm bit-and "Bitwise AND of x and y."
  [x :- Long, y :- Long] :- Long (clojure.core/bit-and x y))
(deftm bit-or "Bitwise OR of x and y."
  [x :- Long, y :- Long] :- Long (clojure.core/bit-or x y))
(deftm bit-xor "Bitwise XOR of x and y."
  [x :- Long, y :- Long] :- Long (clojure.core/bit-xor x y))
(deftm bit-not "Bitwise complement of x."
  [x :- Long] :- Long (clojure.core/bit-not x))
(deftm bit-shift-left "Shift x left by n bits."
  [x :- Long, n :- Long] :- Long (clojure.core/bit-shift-left x n))
(deftm bit-shift-right "Arithmetic shift x right by n bits (sign-extending)."
  [x :- Long, n :- Long] :- Long (clojure.core/bit-shift-right x n))
(deftm unsigned-bit-shift-right "Logical shift x right by n bits (zero-filling)."
  [x :- Long, n :- Long] :- Long
  (clojure.core/unsigned-bit-shift-right x n))

;; Integer variants
(deftm bit-and [x :- Integer, y :- Integer] :- Integer
  (int (clojure.core/bit-and (int x) (int y))))
(deftm bit-or  [x :- Integer, y :- Integer] :- Integer
  (int (clojure.core/bit-or (int x) (int y))))
(deftm bit-xor [x :- Integer, y :- Integer] :- Integer
  (int (clojure.core/bit-xor (int x) (int y))))
(deftm bit-not [x :- Integer] :- Integer
  (int (clojure.core/bit-not (int x))))

(set-variadic! #'bit-and :fold)
(set-variadic! #'bit-or :fold)
(set-variadic! #'bit-xor :fold)

;; ================================================================
;; Comparison operators
;; ================================================================

(deftm < "Return true if x is strictly less than y."
  [x :- Long, y :- Long] :- Boolean (clojure.core/< x y))
(deftm < [x :- Double, y :- Double] :- Boolean (clojure.core/< x y))
(deftm < [x :- Float, y :- Float] :- Boolean (clojure.core/< x y))
(deftm < [x :- Integer, y :- Integer] :- Boolean (clojure.core/< x y))

(deftm <= "Return true if x is less than or equal to y."
  [x :- Long, y :- Long] :- Boolean (clojure.core/<= x y))
(deftm <= [x :- Double, y :- Double] :- Boolean (clojure.core/<= x y))
(deftm <= [x :- Float, y :- Float] :- Boolean (clojure.core/<= x y))
(deftm <= [x :- Integer, y :- Integer] :- Boolean (clojure.core/<= x y))

(deftm > "Return true if x is strictly greater than y."
  [x :- Long, y :- Long] :- Boolean (clojure.core/> x y))
(deftm > [x :- Double, y :- Double] :- Boolean (clojure.core/> x y))
(deftm > [x :- Float, y :- Float] :- Boolean (clojure.core/> x y))
(deftm > [x :- Integer, y :- Integer] :- Boolean (clojure.core/> x y))

(deftm >= "Return true if x is greater than or equal to y."
  [x :- Long, y :- Long] :- Boolean (clojure.core/>= x y))
(deftm >= [x :- Double, y :- Double] :- Boolean (clojure.core/>= x y))
(deftm >= [x :- Float, y :- Float] :- Boolean (clojure.core/>= x y))
(deftm >= [x :- Integer, y :- Integer] :- Boolean (clojure.core/>= x y))

(deftm == "Return true if x and y are numerically equal."
  [x :- Long, y :- Long] :- Boolean (clojure.core/== x y))
(deftm == [x :- Double, y :- Double] :- Boolean (clojure.core/== x y))
(deftm == [x :- Float, y :- Float] :- Boolean (clojure.core/== x y))
(deftm == [x :- Integer, y :- Integer] :- Boolean (clojure.core/== x y))

;; Comparisons of mixed operands follow Clojure's rule, not promotion: a
;; Long and a Float compare as doubles, a Long and a BigInt exactly.
(deftm < [x :- Number, y :- Number] :- Boolean (host clojure.core/< x y))
(deftm < [x :- Number] :- Boolean true)
(set-variadic! #'< :chain)
(deftm <= [x :- Number, y :- Number] :- Boolean (host clojure.core/<= x y))
(deftm <= [x :- Number] :- Boolean true)
(set-variadic! #'<= :chain)
(deftm > [x :- Number, y :- Number] :- Boolean (host clojure.core/> x y))
(deftm > [x :- Number] :- Boolean true)
(set-variadic! #'> :chain)
(deftm >= [x :- Number, y :- Number] :- Boolean (host clojure.core/>= x y))
(deftm >= [x :- Number] :- Boolean true)
(set-variadic! #'>= :chain)
(deftm == [x :- Number, y :- Number] :- Boolean (host clojure.core/== x y))
(deftm == [x :- Number] :- Boolean true)
(set-variadic! #'== :chain)

;; ================================================================
;; Numeric predicates
;; ================================================================

(deftm even? "Return true if x is even."
  [x :- Long] :- Boolean (clojure.core/even? x))
(deftm even? [x :- Integer] :- Boolean (clojure.core/even? (int x)))
(deftm even? [x :- Number] :- Boolean (host clojure.core/even? x))
(deftm odd? "Return true if x is odd."
  [x :- Long] :- Boolean (clojure.core/odd? x))
(deftm odd?  [x :- Integer] :- Boolean (clojure.core/odd? (int x)))
(deftm odd? [x :- Number] :- Boolean (host clojure.core/odd? x))
(deftm pos? "Return true if x is positive."
  [x :- Long] :- Boolean (clojure.core/pos? x))
(deftm pos?  [x :- Double] :- Boolean (clojure.core/pos? x))
(deftm pos?  [x :- Float] :- Boolean (clojure.core/pos? (float x)))
(deftm pos?  [x :- Integer] :- Boolean (clojure.core/pos? (int x)))
(deftm pos? [x :- Number] :- Boolean (host clojure.core/pos? x))
(deftm neg? "Return true if x is negative."
  [x :- Long] :- Boolean (clojure.core/neg? x))
(deftm neg?  [x :- Double] :- Boolean (clojure.core/neg? x))
(deftm neg?  [x :- Float] :- Boolean (clojure.core/neg? (float x)))
(deftm neg?  [x :- Integer] :- Boolean (clojure.core/neg? (int x)))
(deftm neg? [x :- Number] :- Boolean (host clojure.core/neg? x))

;; ================================================================
;; Integer exponentiation
;; ================================================================

(deftm pow [x :- Long, n :- Long] :- Long
  (loop [base (long x) exp (long n) acc (long 1)]
    (cond
      (clojure.core/== exp 0) acc
      (clojure.core/odd? exp) (recur (clojure.core/* base base)
                                     (clojure.core/quot (clojure.core/dec exp) 2)
                                     (clojure.core/* acc base))
      :else (recur (clojure.core/* base base)
                   (clojure.core/quot exp 2)
                   acc))))

;; ================================================================
;; Floating-point constants
;; ================================================================

(def ^{:const true :tag 'double} neg-inf Double/NEGATIVE_INFINITY)
(def ^{:const true :tag 'double} pos-inf Double/POSITIVE_INFINITY)
(def ^{:const true :tag 'double} nan-val Double/NaN)
(def ^{:const true :tag 'double} pi Math/PI)
(def ^{:const true :tag 'double} e Math/E)

;; ================================================================
;; Floating-point predicates
;; ================================================================

(deftm nan? "Return true if x is NaN."
  [x :- Double] :- Boolean (Double/isNaN x))
(deftm nan? [x :- Float] :- Boolean (Float/isNaN x))

(deftm infinite? "Return true if x is positive or negative infinity."
  [x :- Double] :- Boolean (Double/isInfinite x))
(deftm infinite? [x :- Float] :- Boolean (Float/isInfinite x))

(deftm finite? "Return true if x is neither NaN nor infinite."
  [x :- Double] :- Boolean (Double/isFinite x))
(deftm finite? [x :- Float] :- Boolean (Float/isFinite x))

;; ================================================================
;; Type cast wrappers (GPU-compilable)
;; ================================================================

(deftm to-double "Convert x to Double."
  [x :- Double] :- Double x)
(deftm to-double [x :- Long] :- Double (double x))
(deftm to-double [x :- Float] :- Double (double x))
(deftm to-double [x :- Integer] :- Double (double x))

(deftm to-long "Convert x to Long (truncates floating-point values)."
  [x :- Long] :- Long x)
(deftm to-long [x :- Double] :- Long (long x))
(deftm to-long [x :- Integer] :- Long (long x))

(deftm to-float "Convert x to Float. A Double rounds to nearest; beyond the Float range it
  becomes an infinity (the JVM's d2f)."
  [x :- Float] :- Float x)
(deftm to-float [x :- Double] :- Float (unchecked-float x))
(deftm to-float [x :- Long] :- Float (float x))

(deftm to-int "Convert x to Integer (truncates from Long/Double)."
  [x :- Integer] :- Integer x)
(deftm to-int [x :- Long] :- Integer (int x))
(deftm to-int [x :- Double] :- Integer (int x))

;; ================================================================
;; Vector arithmetic (PersistentVector)
;; Enables generic ODE solvers with vector state, e.g. Dual number
;; sensitivity analysis through standard solve(RK4, ...).
;; ================================================================

;; nil matches a reference parameter, but it is no empty vector.
(defn- present [v] (java.util.Objects/requireNonNull v))

(deftm + [a :- clojure.lang.PersistentVector, b :- clojure.lang.PersistentVector]
  (mapv + (present a) (present b)))
(deftm - [a :- clojure.lang.PersistentVector]
  (mapv - (present a)))
(deftm - [a :- clojure.lang.PersistentVector, b :- clojure.lang.PersistentVector]
  (mapv - (present a) (present b)))
(deftm * [a :- Double, b :- clojure.lang.PersistentVector]
  (mapv #(* a %) (present b)))
(deftm * [a :- clojure.lang.PersistentVector, b :- Double]
  (mapv #(* % b) (present a)))
