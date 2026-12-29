(ns raster.compiler.ir.places
  "Index maps of an ordered program for a backend: the place of an element in a flat array, the last axis
  fastest, and what has to be checked first. A backend gives the few operations and gets
  the same checks as every other one."
  (:require [raster.compiler.ir.affine :as affine]
            [raster.compiler.ir.ordered :as ir]))

(defn magnitude
  "A bound of an index expression, or a decline if the expression or a part of it may leave the numbers of 64 bits."
  [e]
  (let [bound (cond (integer? e) (abs (bigint e))
                    ;; Extents, positions and what a table gives.
                    (or (symbol? e) (= 'at (first e))) ir/most-elements
                    :else (reduce (if (= '* (first e)) *' +') (map magnitude (rest e))))]
    (when (< (bit-shift-left 1 62) bound)
      (throw (ex-info "An index expression that may leave the numbers of 64 bits" {:declined :index :expression e})))
    bound))

(declare index)

(defn place
  "Where the element `at` of the value x lies: {:offset :inside}, the last the conditions
  under which it exists if `outside?`. Without that they are checked. `backend` has
    :axes    of the equation,
    :values  of the program,
    :where   of it, the relations of its sizes,
    :atom    of an axis, a size or an integer in an index expression, the expression of its number,
    :extent  of a dimension, the same: an axis may have the name of a size,
    :op      of + - or * and two expressions, the expression,
    :bind    of an expression, a name for it,
    :load    of a value and an offset, a name for the element there,
    :within  of two expressions, the condition 0 <= a < b,
    :sure    if there, the set of index expressions that are known to be within their dimension,
    :small   of an expression, the condition that its magnitude is that of a place,
    :check   of a condition and the value that is wrong if it does not hold, no result."
  [{:keys [axes values where extent op bind within check sure] :as backend} x at outside?]
  (reduce (fn [{:keys [offset inside]} [e d]]
            (let [known? (or (contains? sure e) (and (empty? (ir/tables e)) (affine/within? where axes e d)))
                  c (cond-> (index backend e) (not known?) bind)
                  exists (when-not known? (within c (extent d)))]
              (when (and exists (not outside?)) (check exists (or (first (ir/tables e)) x)))
              {:offset (if offset (op '+ (op '* offset (extent d)) c) c)
               :inside (cond-> inside (and exists outside?) (conj exists))}))
          {:offset nil :inside []} (map vector at (:shape (values x)))))

(defn index
  "The number of an index expression."
  [{:keys [atom op load small check] :as backend} e]
  (magnitude e)
  (letfn [(of [e]
            (cond (not (seq? e)) (atom e)
                  (= 'at (first e)) (let [[_ table at] e v (load table (:offset (place backend table at false)))]
                                      (check (small v) table) v)
                  :else (let [[o & xs] e] (reduce (partial op o) (map of xs)))))]
    (of e)))
