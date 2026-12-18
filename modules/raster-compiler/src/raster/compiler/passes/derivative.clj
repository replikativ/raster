(ns raster.compiler.passes.derivative
  "Derivative rules of region operations, keyed by source operation.
  A rule builds region code through a context
  {:bind (fn [op & args] -> local) :literal (fn [x] -> literal of the program dtype)}.

  :jvp (fn [ctx args tangents result]) returns the tangent operand.
  :vjp (fn [ctx args result dz]) returns one entry per argument: the
  cotangent contribution operand, or nil when the result does not depend
  on that argument. Returning dz itself passes it through unchanged. An
  entry may be a delay: the reverse pass forces it when it accumulates that
  argument, so a rule's code interleaves with the accumulation in argument order."
  ;; The rules below name these Vars, and the transforms emit + and * to
  ;; accumulate. The validator only admits operations of loaded namespaces.
  (:require [raster.numeric]))

(defonce ^:private registry (atom {}))

(defn register! [op {:keys [jvp vjp] :as rule}]
  (when-not (and (qualified-symbol? op) (fn? jvp) (fn? vjp))
    (throw (ex-info "A derivative rule needs :jvp and :vjp" {:op op})))
  (swap! registry assoc op rule)
  op)

(defn rule [op] (get @registry op))

(defn rule!
  "The rule of op, or a decline naming the operation."
  [op]
  (or (rule op)
      (throw (ex-info "No derivative rule" {:declined :derivative :op op}))))

(register! 'raster.numeric/+
           {:jvp (fn [{:keys [bind]} _ [dx dy] _] (bind 'raster.numeric/+ dx dy))
            :vjp (fn [_ _ _ dz] [dz dz])})

(register! 'raster.numeric/*
           {:jvp (fn [{:keys [bind]} [x y] [dx dy] _]
                   (bind 'raster.numeric/+ (bind 'raster.numeric/* dx y) (bind 'raster.numeric/* x dy)))
            :vjp (fn [{:keys [bind]} [x y] _ dz]
                   [(delay (bind 'raster.numeric/* dz y)) (delay (bind 'raster.numeric/* dz x))])})

;; Negation is multiplication by -1: exact and it keeps the sign of zero.
(register! 'raster.numeric/-
           {:jvp (fn [{:keys [bind]} _ [dx dy] _] (bind 'raster.numeric/- dx dy))
            :vjp (fn [{:keys [bind literal]} _ _ dz] [dz (bind 'raster.numeric/* (literal -1) dz)])})

;; d(x/y) = (dx - r*dy)/y with the primal result r.
(register! 'raster.numeric//
           {:jvp (fn [{:keys [bind]} [_ y] [dx dy] r]
                   (bind 'raster.numeric// (bind 'raster.numeric/- dx (bind 'raster.numeric/* r dy)) y))
            :vjp (fn [{:keys [bind literal]} [_ y] r dz]
                   [(bind 'raster.numeric// dz y)
                    (bind 'raster.numeric// (bind 'raster.numeric/* (literal -1) (bind 'raster.numeric/* dz r)) y)])})
