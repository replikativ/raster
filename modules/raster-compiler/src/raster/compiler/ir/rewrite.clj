(ns raster.compiler.ir.rewrite
  "What passes use that write equations anew: a region written operation by operation, and reads moved to the places
  that other axes give."
  (:require [clojure.walk :as walk]
            [raster.compiler.ir.affine :as affine]
            [raster.compiler.ir.ordered :as ir]))

(defn slice
  "Keep only bindings reaching the requested results, in evaluation order."
  [locals results]
  (reduce (fn [[needed kept] [_ id _ [_ & args] :as binding]]
            (if (needed id)
              [(into needed (tree-seq seq? seq args)) (conj kept binding)]
              [needed kept]))
          [(set results) ()] (rseq locals)))

(defn read-tables "The tables that a read needs for its place." [r] (mapcat ir/tables (if (vector? r) (second r) [r])))

(defn exact "A form that equals another one if they are the same to the bit: 0.0 and -0.0 are equal numbers." [form]
  (walk/postwalk #(if (float? %) [(class %) (str %)] %) form))

(defn builder
  "Functions that write a region: :read! and :bind, which give names, and :finish, which gives the reads and the lambda for the carries and results."
  []
  (let [reads (volatile! []) locals (volatile! []) found (volatile! {})
        named (fn [to prefix k make]
                (let [k (exact k)]
                  (or (@found k)
                      (let [id (symbol (str prefix (count @to)))] (vswap! to conj (make id)) (vswap! found assoc k id) id))))]
    {:read! (fn [r] (if (integer? r) (long r) (named reads "a" [:read r] (fn [id] [r id]))))
     :bind (fn [dtype op & args] (let [expr (apply list op args)] (named locals "v" [dtype expr] (fn [id] (list 'let-value id dtype expr)))))
     :finish (fn [carries terms]
               ;; What gives the terms may still write.
               (let [terms (vec terms) [needed kept] (slice @locals terms)
                     ;; A table is checked, whoever needs what it gives.
                     used (filterv (fn [[r id]] (or (needed id) (seq (read-tables r)))) @reads)]
                 [(mapv first used) (list 'lambda (into (vec carries) (map second) used) (list 'region (vec kept) terms))]))}))

(defn moved
  "The read at the place that `point` gives, {axis expression}."
  [point r]
  (let [move (fn [e] (let [e (ir/map-index identity #(get point % %) e)] (if-let [form (affine/linear e)] (affine/expression form) e)))]
    (if (vector? r) (assoc r 1 (mapv move (second r))) (move r))))

(defn inside?
  "Whether the place of a read is proved to exist at every point of the axes. What a table gives is not known."
  [values where axes [x at]]
  (every? true? (map (fn [e d] (and (empty? (ir/tables e)) (affine/within? where axes e d))) at (:shape (values x)))))

(defn reachable
  "The read as one that can be done at every point of these axes, not only at those of the equation: with a number outside where the place may not exist. nil if
  it needs a table, as nothing is known of what that has at another point."
  [values where axes r]
  (cond (seq (read-tables r)) nil
        (or (not (vector? r)) (= 3 (count r)) (inside? values where axes r)) r
        :else (conj r (ir/literal (:dtype (values (first r))) 0))))
