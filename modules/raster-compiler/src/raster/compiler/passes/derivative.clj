(ns raster.compiler.passes.derivative
  "Derivative rules of region operations, keyed by source operation.
  A rule builds region code through a context
  {:bind (fn [op & args] -> local) :literal (fn [x] -> literal of the program dtype)}.

  :jvp (fn [ctx args tangents result]) returns the tangent operand. The
  tangent of an argument that depends on no input, such as a literal, is nil.
  At least one is not. A rule leaves the term of an absent tangent out: a zero
  in its place would give NaN beside an infinite factor.
  :vjp (fn [ctx args result dz]) returns one entry per argument: the
  cotangent contribution operand, or nil when the result does not depend
  on that argument. Returning dz itself passes it through unchanged. An
  entry may be a delay: the reverse pass forces it when it accumulates that
  argument, so a rule's code interleaves with the accumulation in argument order.

  An operation that gives one of its two operands has a choice instead. Its
  derivative is that of `(select flag x y)` with the flag that `first?` gives: the
  operand that the value comes from has the derivative and the other has none."
  ;; The rules below name these Vars, and the transforms emit + and * to
  ;; accumulate. The validator only admits operations of loaded namespaces.
  (:require [raster.math]
            [raster.numeric]))

(defonce ^:private registry (atom {}))

(defn register! [op {:keys [jvp vjp] :as rule}]
  (when-not (and (qualified-symbol? op) (fn? jvp) (fn? vjp))
    (throw (ex-info "A derivative rule needs :jvp and :vjp" {:op op})))
  (swap! registry assoc op rule)
  op)

(defn rule [op] (get @registry op))

;; When the first operand is the value: also at a tie, as by the rules of
;; `raster.ad`, and when it is NaN.
(def ^:private choices
  '{raster.numeric/max raster.numeric/>=
    raster.numeric/min raster.numeric/<=})

(defn choice?
  "Whether an operation gives one of its operands."
  [op]
  (contains? choices op))

(defn nan-or
  "A flag: `x` is NaN, or else `flag`, a comparison that is false for NaN."
  [{:keys [bind literal]} x flag]
  (cond (symbol? x) (bind 'select flag (literal 1) (bind 'select (list 'raster.numeric/== x x) (literal 0) (literal 1)))
        (Double/isNaN x) (literal 1)
        :else flag))

(defn first?
  "The flag that says whether the value of the choice `op` is its operand x."
  [context op [x y]]
  (nan-or context x (list (choices op) x y)))

(defn rule!
  "The rule of op, or a decline naming the operation."
  [op]
  (or (rule op)
      (throw (ex-info "No derivative rule" {:declined :derivative :op op}))))

(register! 'raster.numeric/+
           {:jvp (fn [{:keys [bind]} _ [dx dy] _] (if (and dx dy) (bind 'raster.numeric/+ dx dy) (or dx dy)))
            :vjp (fn [_ _ _ dz] [dz dz])})

(register! 'raster.numeric/*
           {:jvp (fn [{:keys [bind]} [x y] [dx dy] _]
                   (let [left (when dx (bind 'raster.numeric/* dx y))
                         right (when dy (bind 'raster.numeric/* x dy))]
                     (if (and left right) (bind 'raster.numeric/+ left right) (or left right))))
            :vjp (fn [{:keys [bind]} [x y] _ dz]
                   [(delay (bind 'raster.numeric/* dz y)) (delay (bind 'raster.numeric/* dz x))])})

;; Negation is multiplication by -1: exact and it keeps the sign of zero.
(register! 'raster.numeric/-
           {:jvp (fn [{:keys [bind literal]} _ [dx dy] _]
                   (cond (nil? dy) dx
                         dx (bind 'raster.numeric/- dx dy)
                         :else (bind 'raster.numeric/* (literal -1) dy)))
            :vjp (fn [{:keys [bind literal]} _ _ dz] [dz (bind 'raster.numeric/* (literal -1) dz)])})

;; d(x/y) = (dx - r*dy)/y with the primal result r.
(register! 'raster.numeric//
           {:jvp (fn [{:keys [bind literal]} [_ y] [dx dy] r]
                   (let [rdy (when dy (bind 'raster.numeric/* r dy))]
                     (bind 'raster.numeric// (cond (nil? dy) dx
                                                   dx (bind 'raster.numeric/- dx rdy)
                                                   :else (bind 'raster.numeric/* (literal -1) rdy))
                           y)))
            :vjp (fn [{:keys [bind literal]} [_ y] r dz]
                   [(bind 'raster.numeric// dz y)
                    (bind 'raster.numeric// (bind 'raster.numeric/* (literal -1) (bind 'raster.numeric/* dz r)) y)])})

(register! 'raster.math/exp
           {:jvp (fn [{:keys [bind]} _ [dx] r] (bind 'raster.numeric/* dx r))
            :vjp (fn [{:keys [bind]} _ r dz] [(bind 'raster.numeric/* dz r)])})

(register! 'raster.math/log
           {:jvp (fn [{:keys [bind]} [x] [dx] _] (bind 'raster.numeric// dx x))
            :vjp (fn [{:keys [bind]} [x] _ dz] [(bind 'raster.numeric// dz x)])})

;; Both frontends expose the same scalar square root. Use the rounded
;; primal as the coefficient, as in the inherited reverse template.
(let [apply-seed (fn [{:keys [bind literal]} r seed]
                   (bind 'raster.numeric// seed (bind 'raster.numeric/* (literal 2) r)))
      rule {:jvp (fn [ctx _ [dx] r] (apply-seed ctx r dx))
            :vjp (fn [ctx _ r dz] [(apply-seed ctx r dz)])}]
  (doseq [op '[raster.numeric/sqrt raster.math/sqrt]]
    (register! op rule)))

;; Use the same rounded primal for both directions.
(let [apply-seed (fn [{:keys [bind literal]} r seed]
                   (bind 'raster.numeric/* seed
                         (bind 'raster.numeric/- (literal 1) (bind 'raster.numeric/* r r))))]
  (register! 'raster.math/tanh
             {:jvp (fn [ctx _ [dx] r] (apply-seed ctx r dx))
              :vjp (fn [ctx _ r dz] [(apply-seed ctx r dz)])}))
