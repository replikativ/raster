(ns raster.compiler.backend.intrinsics
  "Single source of truth for how primitive numeric operators + intrinsics lower
   to each code-generation backend (wasm, C/OpenCL, GLSL, WGSL).

   Per the compiler design rule \"Centralize operator classification\": code-gen
   backends must not each carry their own hardcoded `#{…}` / `case` of operator
   symbols. They are thin dispatchers over this one table — looking up the
   canonical op and reading the lowering for the current element type. Adding a
   new primitive op = one row here, and the row states exactly which backends
   support it (a nil/absent facet = unsupported on that backend, surfaced as a
   clear error rather than a silent miscompile).

   Canonical key: a keyword naming the operation (:+ :< :sqrt :mod …). Callers
   normalize whatever they hold — a `raster.numeric/+` symbol, a bare `+`, a
   `Math/sqrt`, a comparison name, or a mangled devirtualized impl prefix
   (`_plus__m_double_double`) — to the canonical key via `canonical`.

   Lowering facets per row:
     :arity   1 or 2
     :kind    :infix (binary operator)  | :cmp (binary, bool result)
              :fn    (function call)    | :special (custom per-backend sequence)
     :wasm    {vt → encoder-opcode-keyword}  (vt ∈ #{:f64 :f32 :i32}); absent = unsupported
     :c       C/OpenCL form — infix string, or {:fn name} (GLSL fn override via :glsl)
     :wgsl    WGSL form — infix string or {:fn name}
     :primitive-fp-total  nonthrowing only after actual primitive FP operand completion;
                          never a purity, unboxing or generic source-call certificate
     :algebra  laws of the operation in exact arithmetic ({:associative :commutative}); never a
               permission to reassociate floating-point arithmetic. :exact says that the
               operation gives one of its operands, so its laws hold for every number"
  (:require [clojure.string :as str]
            [raster.compiler.core.op-descriptor :as operation]
            [raster.compiler.support.mangled :as mangled]))

;; ---------------------------------------------------------------------------
;; The table — canonical op key → lowering facets
;; ---------------------------------------------------------------------------

(defn- vt3 [f64 f32 i32] (cond-> {} f64 (assoc :f64 f64) f32 (assoc :f32 f32) i32 (assoc :i32 i32)))
(defn- math1 [f64 f32 cfn] {:arity 1 :kind :fn :wasm (vt3 f64 f32 nil) :c {:fn cfn} :wgsl {:fn cfn}})

(defn- target-math
  "C-family elementary math calls carry target-library accuracy independently
   of their retained operand/result precision. WASM's polynomial is a separate facet."
  ([arity cfn] (target-math arity cfn nil))
  ([arity cfn wgsl]
   (cond-> {:arity arity :kind :fn :wasm :poly :c {:fn cfn}
            :kernel-body-math-realization :target-library}
     wgsl (assoc :wgsl {:fn wgsl}))))

(defn- extremum-return-source
  [op floating?]
  (str (when floating?
         (str " if (isnan(a)) return a; if (isnan(b)) return b;\n"
              " if (a == 0 && b == 0) return signbit(a) ? "
              (if (= :min op) "a : b" "b : a") ";\n"))
       " return a " (if (= :min op) "<=" ">=") " b ? a : b;\n"))

(defn- native-extremum
  "Native C overloads preserve source NaNs and signed-zero ties. Function
   arguments are evaluated once; _Generic's controlling expression is unevaluated."
  [op]
  (let [name (str "rstr_native_" (name op))]
    {:fn name
     :source
     (str
      (apply str
             (for [[suffix type] [["f32" "float"] ["f64" "double"]
                                 ["i32" "int"] ["long" "long"] ["i64" "long long"]]]
               (str "static inline " type " " name "_" suffix "(" type " a, " type " b) {\n"
                    (extremum-return-source op (#{"f32" "f64"} suffix)) "}\n")))
      "#define " name "(a,b) _Generic(((a)+(b)), "
      "float: " name "_f32, double: " name "_f64, "
      "int: " name "_i32, long: " name "_long, long long: " name "_i64)((a),(b))\n")}))

(defn- native-absolute
  "C abs has undefined signed-minimum behavior, while JVM Math.abs returns the
   minimum unchanged. Floating overloads must not narrow Double or widen Float."
  []
  {:fn "rstr_native_abs"
   :source
   (str "#include <limits.h>\n"
        (apply str
               (for [[suffix type minimum] [["i32" "int" "INT_MIN"]
                                            ["long" "long" "LONG_MIN"]
                                            ["i64" "long long" "LLONG_MIN"]]]
                 (str "static inline " type " rstr_native_abs_" suffix "(" type " value) {\n"
                      " return value == " minimum " ? value : (value < 0 ? -value : value);\n}\n")))
        ;; Unary + applies only integral promotion. Float remains Float; the controlling
        ;; expression is unevaluated, and the actual function argument is evaluated once.
        "#if defined(__FLT16_MANT_DIG__)\n"
        "static inline _Float16 rstr_native_abs_f16(_Float16 value) {\n"
        " return (_Float16)fabsf((float)value);\n}\n"
        "#define RSTR_NATIVE_ABS_HALF _Float16: rstr_native_abs_f16,\n"
        "#else\n#define RSTR_NATIVE_ABS_HALF\n#endif\n"
        "#define rstr_native_abs(a) _Generic((+(a)), RSTR_NATIVE_ABS_HALF "
        "float: fabsf, double: fabs, int: rstr_native_abs_i32, "
        "long: rstr_native_abs_long, long long: rstr_native_abs_i64)((a))\n")})

;; ---------------------------------------------------------------------------
;; CROSS-BACKEND SEMANTICS DECISION TABLE (A2)
;; Where backends could diverge on the same op, the CHOICE is recorded here —
;; an emitter deviating from this table is a bug, not a preference.
;;
;; :round  Typed source lowering expands Java's floating->integer overloads into
;;         floor/fraction/select and saturating conversion. Ties go toward +infinity;
;;         NaN becomes zero. Naive floor(x+0.5) is NOT exact at adjacent half-ties.
;;         LEGACY DEBT: raw C :round still names native round (ties away from zero),
;;         and wasm's polynomial still adds 0.5 before floor. Neither is the typed
;;         source expansion; do not claim their numerical semantics are equivalent.
;; :mod    floored (Julia/Clojure mod). C/WGSL lower via the :floored-mod
;;         strategy; wasm computes a-floor(a/b)*b; JVM uses clojure.core/mod.
;; :rem    truncated (C %, JVM rem, wasm i32.rem_s) — all agree natively.
;; :i64    wasm v1 treats long/int scalars as i32 (loads reject 'longs arrays);
;;         JVM keeps true :long; C widens integer arith to long. A kernel whose
;;         values exceed i32 range is NOT portable to wasm — the emitter's
;;         reject-guards are the enforcement.
;; :div    integer division truncates toward zero on all backends (C, JVM,
;;         wasm i32.div_s agree).
;; ---------------------------------------------------------------------------

(def table
  {;; binary arithmetic
   :+ {:arity 2 :kind :infix :primitive-fp-total true :algebra {:associative true :commutative true} :wasm (vt3 :f64.add :f32.add :i32.add) :c "+" :wgsl "+"}
   :- {:arity 2 :kind :infix :primitive-fp-total true :wasm (vt3 :f64.sub :f32.sub :i32.sub) :c "-" :wgsl "-"}
   :* {:arity 2 :kind :infix :primitive-fp-total true :algebra {:associative true :commutative true} :wasm (vt3 :f64.mul :f32.mul :i32.mul) :c "*" :wgsl "*"}
   :div {:arity 2 :kind :infix :primitive-fp-total true :wasm (vt3 :f64.div :f32.div :i32.div_s) :c "/" :wgsl "/"}
   ;; comparisons (bool result)
   :lt {:arity 2 :kind :cmp :primitive-fp-total true :wasm (vt3 :f64.lt :f32.lt :i32.lt_s) :c "<" :wgsl "<"}
   :gt {:arity 2 :kind :cmp :primitive-fp-total true :wasm (vt3 :f64.gt :f32.gt :i32.gt_s) :c ">" :wgsl ">"}
   :le {:arity 2 :kind :cmp :primitive-fp-total true :wasm (vt3 :f64.le :f32.le :i32.le_s) :c "<=" :wgsl "<="}
   :ge {:arity 2 :kind :cmp :primitive-fp-total true :wasm (vt3 :f64.ge :f32.ge :i32.ge_s) :c ">=" :wgsl ">="}
   :eq {:arity 2 :kind :cmp :wasm (vt3 :f64.eq :f32.eq :i32.eq) :c "==" :wgsl "=="}
   :ne {:arity 2 :kind :cmp :wasm (vt3 :f64.ne :f32.ne :i32.ne) :c "!=" :wgsl "!="}
   ;; integer bitwise + shifts (i32/i64); used by hashing / noise / bit twiddling
   :bit-and {:arity 2 :kind :infix :wasm {:i32 :i32.and :i64 :i64.and} :c "&" :wgsl "&"}
   :bit-or  {:arity 2 :kind :infix :wasm {:i32 :i32.or :i64 :i64.or} :c "|" :wgsl "|"}
   :bit-xor {:arity 2 :kind :infix :wasm {:i32 :i32.xor :i64 :i64.xor} :c "^" :wgsl "^"}
   ;; Canonical word shifts mask counts by the retained operand width. Byte promotion is a
   ;; source-lowering decision, not an implicit eight-bit shift/result convention.
   :shl     {:arity 2 :kind :infix :scalar-dtypes #{:int :long} :wasm {:i32 :i32.shl :i64 :i64.shl} :c "<<" :wgsl "<<"}
   :shr     {:arity 2 :kind :infix :scalar-dtypes #{:int :long} :wasm {:i32 :i32.shr_s :i64 :i64.shr_s} :c ">>" :wgsl ">>"}
   :ushr    {:arity 2 :kind :infix :scalar-dtypes #{:int :long} :wasm {:i32 :i32.shr_u :i64 :i64.shr_u} :c ">>" :wgsl ">>"}
   ;; integer remainder / modulo / quotient
   :rem  {:arity 2 :kind :special :wasm {:i32 :i32.rem_s} :c "%" :wgsl "%"}
   :mod  {:arity 2 :kind :special :c :floored-mod :wgsl :floored-mod}
   :quot {:arity 2 :kind :infix :wasm {:i32 :i32.div_s} :c "/" :wgsl "/"}
   ;; math — unary
   :sqrt  (assoc (math1 :f64.sqrt :f32.sqrt "sqrt") :primitive-fp-total true)
   :abs   {:arity 1 :kind :fn :wasm (vt3 :f64.abs :f32.abs nil) :c {:fn "fabs" :glsl "abs"} :wgsl {:fn "abs"}
           :native-c (native-absolute)}
   :floor (assoc (math1 :f64.floor :f32.floor "floor") :primitive-fp-total true)
   :ceil  {:arity 1 :kind :fn :wasm :poly :c {:fn "ceil"} :wgsl {:fn "ceil"}}   ; -floor(-x)
   :trunc {:arity 1 :kind :fn :wasm (vt3 :f64.trunc :f32.trunc nil) :c {:fn "trunc"} :wgsl {:fn "trunc"}}
   :round {:arity 1 :kind :fn :c {:fn "round"} :wgsl {:fn "round"} :wasm :poly
           ;; Source overloads are not homogeneous FP intrinsics. Typed lowering expands
           ;; these into ordinary SSA before target emission; raw legacy :round is separate.
           :typed-expansion :java-round :source-signatures {:float :int :double :long}}
   :neg   {:arity 1 :kind :fn :wasm (vt3 :f64.neg :f32.neg nil) :c {:prefix "-"} :wgsl {:prefix "-"}}
   ;; math — binary
   :min {:arity 2 :kind :fn :algebra {:associative true :commutative true :exact true} :wasm (vt3 :f64.min :f32.min nil) :c {:fn "fmin" :glsl "min"} :wgsl {:fn "min"}
         :native-c (native-extremum :min)}
   :max {:arity 2 :kind :fn :algebra {:associative true :commutative true :exact true} :wasm (vt3 :f64.max :f32.max nil) :c {:fn "fmax" :glsl "max"} :wgsl {:fn "max"}
         :native-c (native-extremum :max)}
   ;; transcendentals — wasm has no opcode; all lower to an inline polynomial
   ;; (:wasm :poly, see backend.wasm.transcendental): sin/cos/tan + exp via
   ;; squaring, log via sqrt-reduction, pow=exp(y·log x), fma=a·b+c. No bit ops.
   ;; Audited primitive JVM FP operations return values (including NaN/Inf)
   ;; rather than throwing after operand completion. This is not a promise
   ;; about source unboxing/callees or target-library numerical accuracy.
   ;; Opt in these rows, not all present/future target-math operations.
   :sin (assoc (target-math 1 "sin" "sin") :primitive-fp-total true)
   :cos (assoc (target-math 1 "cos" "cos") :primitive-fp-total true)
   :tan (assoc (target-math 1 "tan" "tan") :primitive-fp-total true)
   :exp (assoc (target-math 1 "exp" "exp") :primitive-fp-total true)
   :log (assoc (target-math 1 "log" "log") :primitive-fp-total true)
   :pow (assoc (target-math 2 "pow" "pow") :primitive-fp-total true)
   ;; x*y + z: what a product and the sum that takes it are with one rounding.
   :fma {:arity 3 :kind :fn :rounds-once [:* :+] :wasm :poly :c {:fn "fma"} :wgsl {:fn "fma"}}
   ;; widening int8 multiply-accumulate: int8×int8 → int32 lane accumulate. The
   ;; ONE canonical quant primitive; scalar :c is a plain int-widening mul-add,
   ;; the vector lowering is a fixed intrinsic SEQUENCE per ISA (AVX2
   ;; maddubs→madd→add, wasm i32x4.dot_i16x8_s, GPU dp4a) — see simd-widen below.
   :wi8-dot {:arity 2 :kind :widening-mac :wasm {:i32 :i32x4.dot-i16x8-s}}
   ;; dp4a(a, b, acc) = acc + Σₖ aₖ·bₖ over the 4 SIGNED bytes packed
   ;; little-endian in each i32 — the scalar int8-MAC primitive (semantic op
   ;; raster.par/dp4a, JVM reference impl in raster.par). ONE canonical entry;
   ;; every backend spelling lives HERE as data:
   ;;   :c    — portable helper name; :c-helper-src is valid OpenCL C, CUDA C++, HIP C++,
   ;;           and ordinary C. Physical instruction selection remains a target-lowering concern.
   ;;   :cuda/:hip (Phase B) — __dp4a / __builtin_amdgcn_sdot4 go HERE, not in
   ;;           an emitter table
   ;;   :wasm — :scalar-lanes (shift/mask lane extraction; emitter-local emit fn)
   ;; The VECTOR schedules (AVX2 maddubs, wasm i32x4.dot) are :wi8-dot above.
   :dp4a {:arity 3 :kind :dp4a
          :c {:fn "rstr_dp4a"}
          :implementations
          {:opencl-packed-dot
           {:dialects #{:opencl-intel :opencl-portable}
            :compilation {:language-standard "CL3.0"
                          :extensions #{"cl_khr_integer_dot_product"}}
            :source (str "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
                         "#if !defined(__opencl_c_integer_dot_product_input_4x8bit_packed)\n"
                         "#error packed_integer_dot_unavailable\n#endif\n"
                         "inline int rstr_dp4a(int a, int b, int acc) {\n"
                         "    return as_int(as_uint(acc) + as_uint(dot_4x8packed_ss_int(as_uint(a), as_uint(b))));\n"
                         "}\n")}}
          :target-helper-src
          {:cuda (str "__device__ __forceinline__ int rstr_dp4a(int a, int b, int acc) {\n"
                      "    return __dp4a(a, b, acc);\n"
                      "}\n")
           :hip (str "__device__ __forceinline__ int rstr_dp4a(int a, int b, int acc) {\n"
                     "    return __ockl_sdot4(a, b, acc, false);\n"
                     "}\n")}
          :c-helper-src (str "inline int rstr_dp4a(int a, int b, int acc) {\n"
                             "    unsigned int ua = (unsigned int)a;\n"
                             "    unsigned int ub = (unsigned int)b;\n"
                             "    int a0 = (int)(ua & 255u); a0 = a0 < 128 ? a0 : a0 - 256;\n"
                             "    int a1 = (int)((ua >> 8) & 255u); a1 = a1 < 128 ? a1 : a1 - 256;\n"
                             "    int a2 = (int)((ua >> 16) & 255u); a2 = a2 < 128 ? a2 : a2 - 256;\n"
                             "    int a3 = (int)((ua >> 24) & 255u); a3 = a3 < 128 ? a3 : a3 - 256;\n"
                             "    int b0 = (int)(ub & 255u); b0 = b0 < 128 ? b0 : b0 - 256;\n"
                             "    int b1 = (int)((ub >> 8) & 255u); b1 = b1 < 128 ? b1 : b1 - 256;\n"
                             "    int b2 = (int)((ub >> 16) & 255u); b2 = b2 < 128 ? b2 : b2 - 256;\n"
                             "    int b3 = (int)((ub >> 24) & 255u); b3 = b3 < 128 ? b3 : b3 - 256;\n"
                             "    unsigned int sum = (unsigned int)acc + (unsigned int)(a0*b0 + a1*b1 + a2*b2 + a3*b3);\n"
                             "    return sum <= 2147483647u ? (int)sum : -1 - (int)(~sum);\n"
                             "}\n")
          :wasm :scalar-lanes}
   ;; broader elementary set — all wasm via composition/polynomial (see
   ;; backend.wasm.transcendental); GPU facet set only where it's a builtin (else
   ;; omitted → GPU keeps its generated-helper fallback, no regression).
   :asin  (target-math 1 "asin" "asin")
   :acos  (target-math 1 "acos" "acos")
   :atan  (target-math 1 "atan" "atan")
   :atan2 (target-math 2 "atan2" "atan2")
   :sinh  (target-math 1 "sinh" "sinh")
   :cosh  (target-math 1 "cosh" "cosh")
   :tanh  (target-math 1 "tanh" "tanh")
   :asinh (target-math 1 "asinh" "asinh")
   :acosh (target-math 1 "acosh" "acosh")
   :atanh (target-math 1 "atanh" "atanh")
   :cbrt  (target-math 1 "cbrt")
   :log2  (target-math 1 "log2" "log2")
   :log10 (target-math 1 "log10")
   :exp2  (target-math 1 "exp2" "exp2")
   :exp10 {:arity 1 :kind :fn :wasm :poly}
   :expm1 (target-math 1 "expm1")
   :log1p (target-math 1 "log1p")
   :hypot (target-math 2 "hypot")
   :deg2rad {:arity 1 :kind :fn :wasm :poly :wgsl {:fn "radians"}}
   :rad2deg {:arity 1 :kind :fn :wasm :poly :wgsl {:fn "degrees"}}
   :clamp {:arity 3 :kind :fn :wasm :poly :wgsl {:fn "clamp"}}
   ;; Source signum preserves signed zero and returns NaN unchanged. Target `sign` builtins do not
   ;; state that contract uniformly, so strict scalar lowering expands it to compares/selects.
   :signum {:arity 1 :kind :fn :wasm :poly :wgsl {:fn "sign"}
            :typed-expansion :source-signum}
   :copysign {:arity 2 :kind :fn :wasm :poly :c {:fn "copysign"}}
   :flipsign {:arity 2 :kind :fn :wasm :poly}})

;; ---------------------------------------------------------------------------
;; Normalization: any op form → canonical key
;; ---------------------------------------------------------------------------

;; local-name → canonical key (covers raster.numeric/Math/clojure.core syms and
;; bare names; arithmetic + comparison spellings both routed here).
(def ^:private name->key
  {"+" :+ "unchecked-add" :+ "unchecked-add-int" :+
   "-" :- "unchecked-subtract" :- "unchecked-subtract-int" :-
   "*" :* "unchecked-multiply" :* "unchecked-multiply-int" :*
   "/" :div
   "<" :lt ">" :gt "<=" :le ">=" :ge "==" :eq "=" :eq "not=" :ne "!=" :ne
   "rem" :rem "unchecked-remainder-int" :rem "mod" :mod "quot" :quot
   "bit-and" :bit-and "bit-or" :bit-or "bit-xor" :bit-xor
   "bit-shift-left" :shl "bit-shift-right" :shr "unsigned-bit-shift-right" :ushr
   "sqrt" :sqrt "abs" :abs "floor" :floor "ceil" :ceil "round" :round "trunc" :trunc
   "min" :min "max" :max "sin" :sin "cos" :cos "tan" :tan "exp" :exp "log" :log
   "pow" :pow "fma" :fma
   "asin" :asin "acos" :acos "atan" :atan "atan2" :atan2
   "sinh" :sinh "cosh" :cosh "tanh" :tanh "asinh" :asinh "acosh" :acosh "atanh" :atanh
   "cbrt" :cbrt "log2" :log2 "log10" :log10 "exp2" :exp2 "exp10" :exp10
   "expm1" :expm1 "log1p" :log1p "hypot" :hypot "deg2rad" :deg2rad "rad2deg" :rad2deg
   "clamp" :clamp "signum" :signum "copysign" :copysign "copySign" :copysign
   "flipsign" :flipsign "wi8-dot" :wi8-dot "dp4a" :dp4a})

;; mangled devirtualized prefix → canonical key (e.g. _plus__m_double_double)
(def ^:private mangled-prefix->key
  {"_plus_" :+ "_minus_" :- "_star_" :* "_div_" :div
   "_lt_" :lt "_gt_" :gt "_lteq_" :le "_gteq_" :ge "_eq_" :eq})

(def ^:private wrapping-arithmetic-names
  #{"unchecked-add" "unchecked-add-int" "unchecked-subtract" "unchecked-subtract-int"
    "unchecked-multiply" "unchecked-multiply-int"})

;; Source identities are semantic assertions, not proofs about arbitrary helper bodies.
;; Declare them once in the existing operation registry; consumers never guess by namespace.
(doseq [[ns-name names]
        {"clojure.core" '[+ - * / < > <= >= == = not= rem mod quot
                          unchecked-add unchecked-add-int unchecked-subtract unchecked-subtract-int
                          unchecked-multiply unchecked-multiply-int unchecked-remainder-int
                          bit-and bit-or bit-xor bit-shift-left bit-shift-right unsigned-bit-shift-right
                          abs min max]
         "raster.numeric" '[+ - * / < > <= >= == rem mod quot abs min max sqrt pow clamp
                            bit-and bit-or bit-xor bit-shift-left bit-shift-right unsigned-bit-shift-right]
         "raster.math" '[sqrt floor ceil round trunc sin cos tan exp log pow fma
                         asin acos atan atan2 sinh cosh tanh asinh acosh atanh cbrt log2 log10
                         exp2 exp10 expm1 log1p hypot deg2rad rad2deg clamp signum copysign flipsign]
         "Math" '[sqrt abs floor ceil round min max sin cos tan exp log pow fma asin acos atan
                  atan2 sinh cosh tanh cbrt log10 expm1 log1p hypot clamp signum copySign]
         "java.lang.Math" '[sqrt abs floor ceil round min max sin cos tan exp log pow fma asin acos atan
                            atan2 sinh cosh tanh cbrt log10 expm1 log1p hypot clamp signum copySign]
         "raster.par" '[dp4a]
         "par" '[dp4a]}
        source-name names
        :let [spelling (name source-name) key (name->key spelling)]
        :when key]
  (operation/register-op-descriptor!
   (symbol ns-name spelling)
   {:intrinsic (cond-> {:key key}
                 (and (= ns-name "clojure.core") (wrapping-arithmetic-names spelling))
                 (assoc :source-overflow :wrap))}))

;; A carrier conversion is a source operation with a target carrier, not a region
;; operation: it has no :intrinsic key, so `canonical` does not name it and scalar
;; consumers keep treating it as an ordinary helper.
(doseq [[op to] '{raster.numeric/to-double :double raster.numeric/to-float :float}]
  (operation/register-op-descriptor! op {:conversion to}))

;; What a call means in other operations, by its number of operands. A region has
;; no unary minus and no test of one operand. These too are semantic assertions.
(doseq [[op spelling] '{raster.numeric/- {1 (raster.numeric/* -1 x)}
                        raster.numeric/zero? {1 (raster.numeric/== x 0)}
                        raster.numeric/pos? {1 (raster.numeric/> x 0)}
                        raster.numeric/neg? {1 (raster.numeric/< x 0)}}]
  (operation/register-op-descriptor! op {:spelling spelling}))

(defn spelling
  "What a call of `op` with n operands means in other operations, a term over
  the name x of its operand and whole numbers for literals of its carrier, or nil."
  [op n]
  (when (qualified-symbol? op) (get-in (operation/get-op-descriptor op) [:spelling n])))

(defn conversion
  "The target dtype of a declared carrier conversion, for its qualified source symbol."
  [op]
  (when (qualified-symbol? op) (:conversion (operation/get-op-descriptor op))))

(defn- source-contract [op]
  (when (symbol? op)
    (if (namespace op)
      (let [exact (operation/get-op-descriptor op)]
        (if (contains? exact :intrinsic)
          (:intrinsic exact)
          (when-let [base (mangled/impl->op op)]
            (:intrinsic (operation/get-op-descriptor base)))))
      (let [base (if (str/index-of (name op) "_m_")
                   (mangled/unqualified-base-name op) (name op))
            key (or (name->key base) (mangled-prefix->key base))]
        (when key
          (cond-> {:key key}
            (wrapping-arithmetic-names base) (assoc :source-overflow :wrap)))))))

(defn canonical
  "Normalize an op form to its canonical key, or nil if not a known intrinsic.
   Accepts a symbol (qualified/bare/Math), a string name, or a keyword."
  [op]
  (cond
    (keyword? op) (when (contains? table op) op)
    (string? op)  (name->key op)
    (symbol? op)  (let [key (:key (source-contract op))]
                    (when (contains? table key) key))
    :else nil))

(defn descriptor [op] (get table (canonical op)))

(defn operation?
  "Whether the registry describes the qualified symbol as an operation on
  numbers or on the size of an array: a row of the table, one spelled in such
  rows, or `alength`."
  [op]
  (boolean (or (descriptor op) (:spelling (operation/get-op-descriptor op)) (operation/alength-op? op))))

(defn primitive-fp-total?
  "Whether this intrinsic is nonthrowing on already completed JVM primitive FP
   operands. `carriers` are actual primitive Classes, not logical dtype tags.
   The source owner must independently prove operand/callee correspondence and
   completion; this query licenses neither unboxing nor moving the source call.
   NaN, infinities, overflow and division by zero remain IEEE values. Integral
   arithmetic, Object/boxed inputs and absent contracts conservatively abstain."
  [op carriers]
  (let [intrinsic (descriptor op)]
    (boolean
     (and (true? (:primitive-fp-total intrinsic))
          (vector? carriers) (= (:arity intrinsic) (count carriers))
          (every? #{Float/TYPE Double/TYPE} carriers)))))

;; These source operations carry a semantic promise that is not part of canonical operator
;; identity: JVM-width integral arithmetic wraps modulo 2^N.  Keep the distinction here, beside
;; canonicalization, so scalar frontends retain it in typed IR and target emitters never recover
;; it from a function name.
(defn source-overflow-policy
  "Return the explicit overflow contract carried by source operation `op`, if any.

  This describes source semantics only. Callers still provide and verify the authoritative
  operand/result dtype before attaching the policy to typed IR."
  [op]
  (:source-overflow (source-contract op)))

;; Semantic scalar domains are centralized beside canonical operator identity.  Backend facets say
;; how an operation is spelled; they do not by themselves prove that (for example) sqrt accepts an
;; integer or bit-and accepts a float.
(def ^:private integral-ops
  #{:bit-and :bit-or :bit-xor :shl :shr :ushr :rem :mod :quot :wi8-dot :dp4a})

(def ^:private floating-ops
  ;; Integral negation is 0-x with an explicit overflow contract, never a bare C prefix.
  #{:neg :sqrt :floor :ceil :trunc :round :sin :cos :tan :exp :log :pow :fma
    :asin :acos :atan :atan2 :sinh :cosh :tanh :asinh :acosh :atanh :cbrt
    :log2 :log10 :exp2 :exp10 :expm1 :log1p :hypot :deg2rad :rad2deg
    :copysign :flipsign})

(defn accepts-scalar-dtype?
  "Whether canonical scalar operation `op` is semantically defined for compiler dtype `dtype`.
  This is independent of whether a particular backend has a lowering facet."
  [op dtype]
  (let [op (canonical op)
        integral? (contains? #{:byte :int :long} dtype)
        floating? (contains? #{:half :float :double} dtype)
        numeric? (or integral? floating?)]
    (and op
         (cond
           (:scalar-dtypes (descriptor op)) (contains? (:scalar-dtypes (descriptor op)) dtype)
           (contains? integral-ops op) integral?
           (contains? floating-ops op) floating?
           :else numeric?))))

;; ---------------------------------------------------------------------------
;; wasm accessor — canonical key + element vt → encoder opcode keyword
;; ---------------------------------------------------------------------------
(defn wasm-op
  "Encoder opcode keyword for op at element valtype vt, or nil if the op has no
   wasm lowering for that vt (caller surfaces a clear error)."
  [op vt]
  (let [w (get-in table [(canonical op) :wasm])]
    (when (map? w) (get w vt))))

(defn wasm-poly?
  "True when op lowers to an inline polynomial on wasm (transcendentals with no
   native opcode — see backend.wasm.transcendental)."
  [op]
  (= :poly (get-in table [(canonical op) :wasm])))

(defn kind [op] (:kind (descriptor op)))
(defn arity [op] (:arity (descriptor op)))

(defn native-c-helper-sources
  "Native-only implementations referenced by the emitted source. Other C-family
   targets keep their own facet; this does not certify their min/max semantics."
  [body]
  (str/join "\n"
            (for [[_ {:keys [native-c]}] table
                  :when (and native-c (str/includes? body (str (:fn native-c) "(")))]
              (:source native-c))))

(defn c-floating-extremum-name
  "Name a source-semantic floating extremum at its verified operand dtype."
  [op dtype]
  (when-not (and (#{:min :max} op) (#{:float :double} dtype))
    (throw (ex-info "unsupported source floating extremum"
                    {:reason :unsupported-floating-extremum :op op :dtype dtype})))
  (str "rstr_source_" (name op) "_" ({:float "f32" :double "f64"} dtype)))

(defn c-floating-extremum-helper-sources
  "Demand-driven shared C-family floating extrema. The dialect owner adds device
   qualifiers; source arithmetic and numerical policy are not target choices."
  [body]
  (apply str
         (for [op [:min :max] dtype [:float :double]
               :let [fn-name (c-floating-extremum-name op dtype)]
               :when (str/includes? body (str fn-name "("))]
           (str "inline " (name dtype) " " fn-name "(" (name dtype) " a, " (name dtype) " b) {\n"
                (extremum-return-source op true) "}\n"))))

;; ---------------------------------------------------------------------------
;; C / OpenCL / GLSL accessor — for the GPU c-emit backend.
;; Resolves a *mangled* devirtualized impl name (prefix before _m_) and returns
;; the c-emit consumption shape {:kind :infix|:fn|:floored-mod :op str}, or nil
;; (→ caller falls back to a generated helper call). glsl? picks GLSL fn names.
;; ---------------------------------------------------------------------------
(defn- desc->c-shape
  "Descriptor map → the c-emit consumption shape {:kind :infix/:fn/:floored-mod :op}."
  [d glsl?]
  (when d
    (let [c (:c d)]
      (cond
        (= :floored-mod c) {:kind :floored-mod}
        (string? c)        {:kind :infix :op c}
        (and (map? c) (:fn c)) {:kind :fn :op (if (and glsl? (:glsl c)) (:glsl c) (:fn c))}
        ;; A unary prefix uses the same parenthesized shape as a function: -(operand).
        ;; Keep spelling in the descriptor, shared by the source and KernelBody emitters.
        (and (map? c) (:prefix c)) {:kind :fn :op (:prefix c)}
        :else nil))))

(defn op->c-lowering
  "C lowering for a SEMANTIC op (symbol/keyword, e.g. raster.numeric/* or :*) — the
  clean metadata-driven path, read from a form's :raster.op/original. nil if not an
  intrinsic."
  [op glsl?]
  (desc->c-shape (descriptor op) glsl?))

(defn c-lowering
  "C lowering from a MANGLED devirtualized impl name — the fallback when no
  :raster.op/original metadata is present. Prefer op->c-lowering."
  [implementation glsl?]
  (let [identity (if (string? implementation) (symbol implementation) implementation)]
    (when (and (symbol? identity) (str/index-of (name identity) "_m_"))
      (desc->c-shape (descriptor identity) glsl?))))

;; ---------------------------------------------------------------------------
;; Vector (SIMD) facet — the lane-parallel analog of the :c facet, for the
;; explicit CPU-C SIMD emitter (emit-c-vexpr). Two parts, mirroring the JVM
;; segop_simd split (per-type scaffolding vs per-op VectorOperators):
;;   simd-isa    per-ELEMENT-TYPE scaffolding (vector ctype, lane count, and the
;;               broadcast/load/store/zero intrinsics) keyed by ISA → elem.
;;   simd-ops    per-OP lanewise intrinsic spelling keyed by ISA → op → elem.
;;   simd-widen  the widening int8-MAC intrinsic SEQUENCE (int8×int8→int32),
;;               keyed by ISA — the :wi8-dot canonical op's vector lowering.
;; ISA is the target-aware knob (:avx2 8×f32 / :avx512 16×f32 / :neon 4×f32),
;; selected from core.hardware's HardwareDescriptor — never hardcoded at a call
;; site. An absent facet = op/type not vectorizable on that ISA, so the caller
;; keeps the scalar loop (a clear gap, never a silent miscompile).
;;
;; NOTE: op_descriptor's simd-*-ops (the JVM :jvm-vector spelling) are NOT folded
;; in here yet — that convergence retires the duplicate JVM/GPU/wasm recognizers
;; and is the LAST cleanup step (#27 step 5'); keeping this purely additive now.
;; ---------------------------------------------------------------------------

(def simd-isa
  {:avx2
   {:f64 {:vtype "__m256d" :lanes 4 :set1 "_mm256_set1_pd" :loadu "_mm256_loadu_pd"
          :storeu "_mm256_storeu_pd" :setzero "_mm256_setzero_pd"
          :from-f32-load "_mm_loadu_ps" :from-f32 "_mm256_cvtps_pd"
          :to-f32-store "_mm_storeu_ps" :to-f32 "_mm256_cvtpd_ps"}
    :f32 {:vtype "__m256"  :lanes 8 :set1 "_mm256_set1_ps" :loadu "_mm256_loadu_ps"
          :storeu "_mm256_storeu_ps" :setzero "_mm256_setzero_ps"
          ;; widening conversion i32×8 → f32×8 (the int8-MAC/quant fold boundary)
          :from-i32 "_mm256_cvtepi32_ps"}
    ;; int32 lanes — the accumulator type for the widening int8-MAC
    :i32 {:vtype "__m256i" :lanes 8 :set1 "_mm256_set1_epi32" :loadu "_mm256_loadu_si256"
          :storeu "_mm256_storeu_si256" :setzero "_mm256_setzero_si256"}}})

(def ^:private simd-ops
  {:avx2
   {:+   {:f64 "_mm256_add_pd" :f32 "_mm256_add_ps" :i32 "_mm256_add_epi32"}
    :-   {:f64 "_mm256_sub_pd" :f32 "_mm256_sub_ps" :i32 "_mm256_sub_epi32"}
    :*   {:f64 "_mm256_mul_pd" :f32 "_mm256_mul_ps"}
    :div {:f64 "_mm256_div_pd" :f32 "_mm256_div_ps"}
    :min {:f64 "rstr_avx2_min_f64" :f32 "rstr_avx2_min_f32"}
    :max {:f64 "rstr_avx2_max_f64" :f32 "rstr_avx2_max_f32"}
    :sqrt {:f64 "_mm256_sqrt_pd" :f32 "_mm256_sqrt_ps"}
    :abs {:f64 "rstr_avx2_abs_f64" :f32 "rstr_avx2_abs_f32"}
    ;; a·b+c fused; only where the ISA has a true FMA (AVX2 implies FMA3)
    :fma {:f64 "_mm256_fmadd_pd" :f32 "_mm256_fmadd_ps"}}})

(defn simd-helper-sources
  "AVX2 source extrema and sign-bit absolute value helpers."
  [isa]
  (when (= :avx2 isa)
    (str "#ifndef RASTER_AVX2_SOURCE_EXTREMA\n#define RASTER_AVX2_SOURCE_EXTREMA\n"
         (apply str
           (for [op [:min :max]
                 [elem type suffix] [[:f32 "__m256" "ps"] [:f64 "__m256d" "pd"]]
                 :let [fn-name (get-in simd-ops [isa op elem])
                       intrinsic #(str "_mm256_" % "_" suffix)]]
             (str "static inline " type " " fn-name "(" type " a, " type " b) {\n"
                  " " type " z = " (intrinsic "setzero") "();\n"
                  " " type " both_zero = " (intrinsic "and") "("
                  (intrinsic "cmp") "(a,z,_CMP_EQ_OQ),"
                  (intrinsic "cmp") "(b,z,_CMP_EQ_OQ));\n"
                  " " type " v = " (intrinsic "blendv") "("
                  (intrinsic (name op)) "(a,b),"
                  (intrinsic (if (= :min op) "or" "and")) "(a,b),both_zero);\n"
                  " return " (intrinsic "blendv") "(v,a,"
                  (intrinsic "cmp") "(a,a,_CMP_UNORD_Q));\n}\n")))
         "static inline __m256 rstr_avx2_abs_f32(__m256 a) {\n"
         " return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a);\n}\n"
         "static inline __m256d rstr_avx2_abs_f64(__m256d a) {\n"
         " return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a);\n}\n"
         "#endif\n")))

(def ^:private simd-widen
  "Widening int8-MAC (:wi8-dot) vector lowering per ISA. On AVX2 it is the
   maddubs→madd→add sequence: uint8×int8 pairwise → int16, adjacent int16 → int32,
   accumulate into the int32 lane accumulator (:acc)."
  {:avx2 {:mul "_mm256_maddubs_epi16" :widen "_mm256_madd_epi16" :acc "_mm256_add_epi32"
          :ones "_mm256_set1_epi16"}})

(defn simd-type-info
  "Per-element-type SIMD scaffolding for an ISA — the vector ctype, lane count,
   and set1/loadu/storeu/setzero intrinsic names — or nil if unsupported."
  [isa elem]
  (get-in simd-isa [isa elem]))

(defn simd-lanes
  "SIMD lane count for element type elem on isa (8 for f32/AVX2, 4 for f64), or nil."
  [isa elem]
  (:lanes (simd-type-info isa elem)))

(defn simd-op
  "Lanewise vector intrinsic name for op at element type elem on isa, or nil if the
   op has no vector lowering there (caller keeps the scalar loop). op is any form
   accepted by `canonical` (symbol/string/keyword)."
  [isa op elem]
  (get-in simd-ops [isa (canonical op) elem]))

(defn simd-widen-seq
  "The widening int8-MAC intrinsic sequence for isa (:mul/:widen/:acc/:ones), or nil."
  [isa]
  (get simd-widen isa))
