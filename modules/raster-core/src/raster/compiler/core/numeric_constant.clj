(ns raster.compiler.core.numeric-constant
  "Checked evidence for numeric literals and primitive literal casts, not general evaluation.
   Cast recognition belongs to op-descriptor. Unknown/effectful forms and failing conversions
   yield no evidence; callers must retain or decline them, never erase the conversion."
  (:require [raster.compiler.core.op-descriptor :as descriptor]))

(defn- conversion
  "[operation carrier operand] of a cast or a declared conversion such as
  `raster.numeric/to-float`, also of its devirtualized call."
  [expression]
  (let [operation (descriptor/semantic-op expression)
        arguments (descriptor/call-args expression)
        carrier (or (descriptor/cast-result-tag operation)
                    ('{:float float :double double} (:conversion (descriptor/get-op-descriptor operation))))]
    (when (and carrier (= 1 (count arguments)))
      [operation carrier (first arguments)])))

(defn value
  "Return {:value number} for a supported constant, nil otherwise. Integral casts use
   Clojure's checked source semantics. Floating casts use Raster's canonical IEEE conversion
   policy (including infinity on finite overflow), matching scalar-conversion and target IR.
   No arbitrary function resolution, eval, or inference registry is involved."
  [expression]
  (cond
    (or (integer? expression) (float? expression)) {:value expression}
    (symbol? expression)
    (let [qualifier (namespace expression)
          ;; The analyzer qualifies Java classes. Normalize that spelling only; the closed
          ;; literal cases below still reject arbitrary classes/fields without resolving them.
          expression (if (and qualifier (.startsWith ^String qualifier "java.lang."))
                       (symbol (subs qualifier 10) (name expression))
                       expression)]
      (case expression
        Byte/MIN_VALUE {:value Byte/MIN_VALUE}
        Byte/MAX_VALUE {:value Byte/MAX_VALUE}
        Integer/MIN_VALUE {:value Integer/MIN_VALUE}
        Integer/MAX_VALUE {:value Integer/MAX_VALUE}
        Long/MIN_VALUE {:value Long/MIN_VALUE}
        Long/MAX_VALUE {:value Long/MAX_VALUE}
        Float/POSITIVE_INFINITY {:value Float/POSITIVE_INFINITY}
        Float/NEGATIVE_INFINITY {:value Float/NEGATIVE_INFINITY}
        Double/POSITIVE_INFINITY {:value Double/POSITIVE_INFINITY}
        Double/NEGATIVE_INFINITY {:value Double/NEGATIVE_INFINITY}
        nil))
    (seq? expression)
    (when-let [[operation tag operand] (conversion expression)]
      (when-let [operand (value operand)]
        (let [operand-value (:value operand)]
          ;; `value` is deliberately a proof boundary. Never allow malformed/redefined evidence
          ;; to turn constant discovery into a host ClassCastException during diagnostic builds.
          (when (number? operand-value)
            (try
              {:value (case tag
                        byte (byte operand-value)
                        int (if (= :wrap (descriptor/cast-integral-narrowing operation))
                              (unchecked-int operand-value)
                              (int operand-value))
                        long (long operand-value)
                        ;; Clojure's `float` function is a checked host conversion and rejects
                        ;; Double infinities/overflow. Raster's typed scalar conversion is IEEE
                        ;; nearest-even, as are the GPU/JVM primitive instructions we emit.
                        float (.floatValue ^Number operand-value)
                        double (.doubleValue ^Number operand-value))}
              (catch IllegalArgumentException _ nil)
              (catch ArithmeticException _ nil))))))
    :else nil))

(defn literal-or-original
  "Fold only a checked constant; retain every unsupported expression verbatim."
  [expression]
  (if-let [constant (value expression)] (:value constant) expression))

(defn equivalent?
  "Compare proven numeric values without rounding an integer to a float for comparison.
   NaN is never an identity. Signed-zero policy remains the algebra/schedule's responsibility."
  [left right]
  (let [l (value left) r (value right)]
    (when (and l r)
      (let [a (:value l) b (:value r)
            nonfinite? #(and (float? %) (not (Double/isFinite (double %))))
            exact-decimal #(if (float? %) (java.math.BigDecimal. (double %)) (bigdec %))]
        (if (or (nonfinite? a) (nonfinite? b))
          (and (nonfinite? a) (nonfinite? b) (== a b))
          (zero? (.compareTo ^java.math.BigDecimal (exact-decimal a) (exact-decimal b))))))))

(defn zero-value? [expression]
  (boolean (equivalent? expression 0)))
