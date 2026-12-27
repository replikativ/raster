(ns raster.compiler.core.typed-macros
  "Typed source expansion and its extension registry. No checker dependency."
  (:require [raster.compiler.core.types :as types]
            [raster.compiler.core.util :as util]
            [raster.compiler.core.world :as world]))

(defn type-env-tag
  "Look up the dispatch tag for a symbol in the type-env."
  [type-env sym]
  (get-in type-env [sym :tag]))

;; ================================================================
;; muladd transform
;; ================================================================

(defn- fused
  "`form` with each sum of a product as one `Math/fma`. In checked source an
  operation has the carrier of the sum; one over integers stays as it is."
  [form]
  (if-not (seq? form)
    form
    (let [[head & args] form
          [a b :as args] (map fused args)
          tag (:raster.type/tag (meta form))
          operation (fn [& parts] (cond-> (apply list parts) tag (vary-meta assoc :raster.type/tag tag)))
          fma (fn [x y z] (cond-> (operation 'Math/fma x y z)
                            tag (vary-meta assoc :raster.host/parameters [tag tag tag])))
          product (fn [x] (when (and (seq? x) (= '* (first x)) (= 3 (count x))) (rest x)))
          add (fn [a b] (if-let [[x y] (product b)] (fma x y a) (operation '+ a b)))
          out (cond (not (contains? '#{nil float double} tag)) (apply list head args)
                    (and (= '+ head) (= 2 (count args)) (product a) (not (product b))) (add b a)
                    (and (= '+ head) (< 1 (count args))) (reduce add args)
                    (and (= '- head) (= 2 (count args)) (product b))
                    (let [[x y] (product b)] (fma (operation '- x) y a))
                    :else (apply list head args))]
      (with-meta out (merge (meta form) (meta out))))))

;; ================================================================
;; broadcast/reduce/scan/stencil expansion
;; ================================================================

(defn- parse-keyword-opts [forms]
  (loop [opts {} remaining (seq forms)]
    (if (and remaining (keyword? (first remaining)) (next remaining))
      (recur (assoc opts (first remaining) (second remaining))
             (nnext remaining))
      [opts (vec remaining)])))

(defn- element-reads
  "`body` with each name of `arrays` as its element at `index`. A computing
  form reads a narrow element as a `long`."
  [arrays index body type-env compute?]
  (util/subst-syms
   (into {} (map (fn [array]
                   (let [read (list 'aget array index)
                         tag (type-env-tag type-env array)
                         compute (when compute? (types/array-tag->compute-cast tag))]
                     [array (if (and compute (not= compute (types/array-tag->cast tag))) (list compute read) read)])))
         arrays)
   body))

(defn map-element
  "The carrier of the elements that a map makes, which the checker writes on its
  form."
  [form]
  (let [element (:raster.type/element (meta form))]
    (or (when (types/array-elem->tag element) element)
        (throw (ex-info (str "The elements of this map have no known number type. Convert the result of its body, with "
                             "`raster.numeric/oftype` or a cast: " (binding [*print-level* 5 *print-length* 8] (pr-str form)))
                        {:reason :raster/unknown-element :form form})))))

(defn- new-array
  "The call that makes the array of `size` elements for a map."
  [form size]
  (list (symbol "clojure.core" (str (map-element form) "-array")) size))

(def length-check-mark
  "The key that marks the check of `with-equal-lengths` in its metadata."
  :raster.check/lengths)

(defn- with-equal-lengths
  "`form` behind an error for `arrays` of unequal length. One with a :length says
  itself how much it reads."
  [arrays {:keys [length]} form]
  (let [[one & others :as arrays] (distinct arrays)
        same (map #(list 'clojure.core/== (list 'alength one) (list 'alength %)) others)]
    (if (or length (empty? others))
      form
      (list 'let* [(gensym "equal__")
                   (with-meta
                     (list 'if (reduce #(list 'if %2 %1 false) (reverse same))
                           (list 'alength one)
                           (list 'throw (list 'clojure.core/ex-info (str "The arrays " (vec arrays) " have different lengths")
                                              {:reason :size :arrays (str (vec arrays)) :lengths (mapv #(list 'alength %) arrays)})))
                     {length-check-mark true})]
            form))))

(defn- expand-broadcast
  "`broadcast` as a `par/map`. With an :offset only that part of the result is
  written."
  [form [first-array :as arrays] body type-env {:keys [offset length]}]
  (let [i (gensym "i__")
        size (or length (list 'alength first-array))]
    (if offset
      (let [out (gensym "out__") off (gensym "off__") n (gensym "n__")
            index (list 'unchecked-add-int off i)]
        (list 'let* [out (new-array form (list 'alength first-array)) off (list 'int offset) n (list 'int size)]
              (list 'dotimes [i n] (list 'aset out index (element-reads arrays index body type-env true)))
              out))
      (with-meta (list 'raster.par/map [i size] (element-reads arrays i body type-env true)) (meta form)))))

(defn- expand-reduce
  "`reduce!` as a `par/reduce`, or as a loop where it has an :offset."
  [[carry init] [first-array :as arrays] body type-env {:keys [offset length]}]
  (let [i (gensym "i__")
        size (or length (list 'alength first-array))]
    (if offset
      (let [off (gensym "off__") n (gensym "n__")]
        (list 'let* [off (list 'int offset) n (list 'int size)]
              (list 'loop [i 0 carry init]
                    (list 'if (list '< i n)
                          (list 'recur (list 'inc i)
                                (element-reads arrays (list 'unchecked-add-int off i) body type-env true))
                          carry))))
      (list 'raster.par/reduce carry init i size (element-reads arrays i body type-env true)))))

(defn- expand-scan
  "`scan` as a `par/scan` into a new array."
  [form [carry init] [first-array :as arrays] body type-env {:keys [length]}]
  (let [out (gensym "scan_out__") i (gensym "i__")]
    (list 'let* [out (new-array form (list 'alength first-array))]
          (list 'raster.par/scan out carry init i (or length (list 'alength first-array))
                (map-element form)
                (element-reads arrays i body type-env false)))))

(defn expand-stencil
  "Expand stencil! into a par/stencil! form. ALL listed symbols are arrays.
  First listed symbol is the output array."
  [syms body type-env {:keys [radius boundary] :or {radius 1 boundary :dirichlet}}]
  (let [out-sym (first syms)
        out-tag (or (type-env-tag type-env out-sym) 'doubles)
        cast-fn (types/array-tag->cast out-tag)
        in-arrays (vec (rest syms))
        i-sym 'i]
    (list 'raster.par/stencil! out-sym in-arrays radius boundary cast-fn
          i-sym (list 'alength out-sym) body)))

;; ================================================================
;; Typed macro registry
;; ================================================================

(defonce typed-macros (atom {}))

(defn register-typed-macro!
  "Register a typed macro that will be expanded inside deftm bodies.
  expand-fn receives (form, type-env) where type-env is
  {sym → {:tag dispatch-tag, :fn-info map?, :element dispatch-tag?}}.
  Use (type-env-tag type-env sym) to look up dispatch tags."
  [sym expand-fn]
  (swap! typed-macros assoc sym expand-fn)
  (world/advance!)
  sym)

(defn typed-macro? [sym]
  (contains? @typed-macros sym))

(defn get-typed-macro [sym]
  (get @typed-macros sym))

;; Register built-in typed macros
(register-typed-macro! 'broadcast
                       (fn [form type-env]
                         (let [[_ arrays & more] form
                               [opts [body]] (parse-keyword-opts more)]
                           (with-equal-lengths arrays opts (expand-broadcast form arrays body type-env opts)))))

(register-typed-macro! 'reduce!
                       (fn [form type-env]
                         (let [[_ carry arrays & more] form
                               [opts [body]] (parse-keyword-opts more)]
                           (with-equal-lengths arrays opts (expand-reduce carry arrays body type-env opts)))))

(register-typed-macro! 'scan
                       (fn [form type-env]
                         (let [[_ carry arrays & more] form
                               [opts [body]] (parse-keyword-opts more)]
                           (with-equal-lengths arrays opts (expand-scan form carry arrays body type-env opts)))))

(register-typed-macro! 'stencil!
                       (fn [form type-env]
                         (let [[_ syms & rest-args] form
                               [opts [body]] (parse-keyword-opts rest-args)]
                           (expand-stencil syms body type-env opts))))

(register-typed-macro! 'muladd
                       (fn [form _type-env]
                         (let [body (rest form)
                               transformed (map fused body)]
                           (if (= 1 (count transformed))
                             (first transformed)
                             (list* 'do transformed)))))

;; Each built-in is also a stub Var in raster.core, the Var the checker types. The
;; walker resolves a qualified head to its Var's symbol, so the directives are found
;; under that name too. A namespace with its own `scan` (raster.par) writes raster.core/scan.
(doseq [directive '[broadcast reduce! scan stencil! muladd]]
  (register-typed-macro! (symbol "raster.core" (name directive)) (get-typed-macro directive)))
