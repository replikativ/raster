(ns raster.tensor
  "Arrays with a shape, and loops that name their axes.

    (deftm matmul (All [T] [a :- (Tensor T 2), b :- (Tensor T 2)] :- (Tensor T 2)
      (tabulate [i (dim a 0) j (dim b 1)]
        (sum [l (dim a 1)] (* (aget a i l) (aget b l j))))))

  A tensor is a Java array of numbers with its dimensions, the last axis fastest. `(tensor xs [n m])`
  makes one without a copy and `elements` gives the array back, so what is written to the array is seen in the
  tensor. The number of axes, 1 to 16, is part of the type. One with a single axis is the array itself.
  `raster.arrays/aget` takes an index for each axis, each within its dimension, and `aget-or` also what to give outside."
  (:refer-clojure :exclude [aget alength])
  (:require [raster.arrays :refer [aget alength]]
            [raster.core :refer [deftm]]
            [raster.numeric :as n]
            [raster.par]
            [raster.compiler.core.tensor-class :as tensor-class]
            [raster.compiler.core.typed-macros :as typed-macros])
  (:import [raster.compiler.core.tensor_class Tensor]))

;; ================================================================
;; Values
;; ================================================================

(defn size
  "The number of elements for `dimensions`. They are natural numbers, and an array has to be able to have so many."
  ^long [dimensions]
  (let [n (when (every? nat-int? dimensions) (reduce *' 1 dimensions))]
    (when-not (and n (<= n Integer/MAX_VALUE))
      (throw (ex-info (str "Not the dimensions of an array: " (vec dimensions)) {:reason :size :dimensions (vec dimensions)})))
    (long n)))

(defn extent
  "The number n as that of the places of an axis."
  ^long [n]
  (size [n]))

(defn check-size
  "Refuses an array of `length` elements for `dimensions` that have another number of them."
  [^long length dimensions]
  (when-not (= length (size dimensions))
    (throw (ex-info (str "An array of " length " elements has not the dimensions " (vec dimensions))
                    {:reason :size :length length :dimensions (vec dimensions)}))))

(defn check-index
  "The error of the index `i` that is not within the dimension n."
  [^long i ^long n]
  (throw (IndexOutOfBoundsException. (str "Index " i " is not within the dimension " n))))

(defmacro ^:private made
  "A new tensor. The element type is known when this is expanded."
  [element data & dimensions]
  (list* 'new (:tag (tensor-class/tensor-class element (count dimensions))) data dimensions))

(defmacro ^:private flat
  "The place of the `indices` of a tensor in its array."
  [dimensions indices]
  (let [checked (fn [i n] `(if (and (<= 0 ~i) (< ~i ~n)) ~i (check-index ~i ~n)))]
    (reduce (fn [place [i n]] `(unchecked-add (unchecked-multiply ~place ~n) (long ~(checked i n))))
            `(long ~(checked (first indices) (first dimensions)))
            (map vector (rest indices) (rest dimensions)))))

(defmacro ^:private methods-for
  "The methods on tensors with so many axes."
  [rank]
  (let [named (fn [prefix] (mapv #(symbol (str prefix %)) (range rank)))
        longs (fn [names] (mapcat (fn [n] [n :- 'Long]) names))
        dims (named "n") indices (named "i") type (list 'Tensor 'T rank)
        fields (mapv (fn [n] (list (symbol (str ".-" n)) 'a)) dims)]
    `(do
       (deftm ~'of "The array xs as a tensor of the dimensions that follow."
         (~'All [~'T] [~'xs :- (~'Array ~'T) ~@(longs dims)] :- ~type
                (do (check-size (alength ~'xs) ~dims)
                    (made ~'T ~'xs ~@dims))))
       (deftm ~'elements "The array of a tensor."
         (~'All [~'T] [~'a :- ~type] :- (~'Array ~'T) (~'.-data ~'a)))
       (deftm ~'dim "The dimension of the axis with this number."
         (~'All [~'T] [~'a :- ~type ~'axis :- ~'Long] :- ~'Long
                ~(reduce (fn [otherwise [k field]] (list 'if (list `== 'axis k) field otherwise))
                         `(check-index ~'axis ~rank) (reverse (map-indexed vector fields)))))
       (deftm ~'shape "The dimensions of a tensor as a vector."
         (~'All [~'T] [~'a :- ~type] ~fields))
       (deftm raster.arrays/aget
         (~'All [~'T] [~'a :- ~type ~@(longs indices)] :- ~'T
                (clojure.core/aget (~'.-data ~'a) (int (flat ~fields ~indices)))))
       (deftm ~'aget-or "The element at these indices, or the number after them where there is none."
         (~'All [~'T] [~'a :- ~type ~@(longs indices) ~'otherwise :- ~'T] :- ~'T
                (if (and ~@(mapcat (fn [i n] [`(<= 0 ~i) `(< ~i ~n)]) indices (map-indexed (fn [k _] `(dim ~'a ~k)) fields)))
                  (aget ~'a ~@indices)
                  ~'otherwise))))))

(deftm of (All [T] [xs :- (Array T), n0 :- Long] :- (Array T)
            (do (check-size (alength xs) [n0]) xs)))
(deftm elements (All [T] [a :- (Array T)] :- (Array T) a))
(deftm dim (All [T] [a :- (Array T), axis :- Long] :- Long
             (if (== axis 0) (alength a) (check-index axis 1))))
(deftm shape (All [T] [a :- (Array T)] [(alength a)]))
(deftm aget-or (All [T] [a :- (Array T), i :- Long, otherwise :- T] :- T
                 (if (and (<= 0 i) (< i (alength a))) (aget a i) otherwise)))
(methods-for 2)
(methods-for 3)
(methods-for 4)
(methods-for 5)
(methods-for 6)

(defn tensor-of
  "The array xs as a tensor whose `dimensions` are a value."
  [xs dimensions]
  (apply of xs dimensions))

(defmacro tensor
  "The array xs as a tensor. The dimensions are written as a vector, `(tensor xs [n m])`,
  so that the number of axes is known. For others there is `tensor-of`."
  [xs dimensions]
  (when-not (and (vector? dimensions) (seq dimensions))
    (throw (ex-info "The dimensions of a tensor are written as a vector. `tensor-of` takes a value." {:reason :dimensions :form &form})))
  `(of ~xs ~@dimensions))

(defmethod print-method Tensor [^Tensor a ^java.io.Writer w]
  (let [xs (.elements a)]
    (.write w (str "#tensor[" (.getSimpleName (.getComponentType (class xs))) " " (.dimensions a) " "
                   (pr-str (concat (take 8 xs) (when (< 8 (count xs)) ['...]))) "]"))))

;; ================================================================
;; Loops over named axes
;; ================================================================

(defn- axes-of
  "Pairs of the name of an axis and its extent."
  [axes form]
  (when-not (and (vector? axes) (seq axes) (even? (count axes)) (every? simple-symbol? (take-nth 2 axes)) (apply distinct? (take-nth 2 axes)))
    (throw (ex-info (str "Axes are a vector of names, each with its extent: " (pr-str axes)) {:reason :axes :form form})))
  (mapv vec (partition 2 axes)))

(defn- over-one
  "The loops over `axes` as one loop: the bindings of its extents and size, that size and
  what gives `body` with the names of the axes at the number k."
  [axes k]
  (let [extents (mapv (fn [[i]] (gensym (str i "_extent__"))) axes) total (gensym "size__")]
    {:extents extents
     :size (if (next axes) total (first extents))
     :bindings (cond-> (vec (interleave extents (map (fn [[_ n]] (list 'long n)) axes)))
                 true (conj total (list `size extents)))
     :at (fn [body]
           (if-not (next axes)
             body
             (let [after (fn [j] (reduce #(list 'clojure.core/unchecked-multiply %1 %2) (subvec extents j)))]
               (list 'let* (vec (mapcat (fn [j [i]]
                                          (let [whole (if (= (inc j) (count axes)) k (list 'clojure.core/quot k (after (inc j))))]
                                            [i (if (zero? j) whole (list 'clojure.core/rem whole (extents j)))]))
                                        (range) axes))
                     body))))}))

(defn- expand-tabulate [[_ axes body :as form] _]
  (let [axes (axes-of axes form)
        k (if (next axes) (gensym "k__") (ffirst axes))
        {:keys [bindings extents size at]} (over-one axes k)]
    (list 'let* bindings
          (list* `of (with-meta (list 'raster.par/map [k size] (at body)) (meta form)) extents))))

(defn- expand-fold [[_ [carry init] axes body :as form] _]
  (let [axes (axes-of axes form)
        extents (mapv (fn [[i]] (gensym (str i "_extent__"))) axes)
        ;; One loop for each axis: there may be more places than an array has elements.
        folds (reduce (fn [body [k [i] n]] (with-meta (list 'raster.par/reduce carry (if (zero? k) init carry) i n body) (meta form)))
                      body (reverse (map vector (range) axes extents)))]
    (list 'let* (vec (interleave extents (map (fn [[_ n]] (list `extent n)) axes))) folds)))

(defmacro tabulate
  "The tensor of what `body` gives for each place of the axes, `[i n j m …]`, each a name with its extent. The last one is
  the fastest. Its elements have the type of the body. Within `deftm` alone."
  [axes body]
  (throw (ex-info "`tabulate` is a form of a `deftm` body" {:reason :outside-deftm :form &form})))

(defmacro fold
  "The last value of `carry`, which is `init` at first and then what `body` gives for each place of the
  axes, the last one fastest. Within `deftm` alone."
  [[carry init] axes body]
  (throw (ex-info "`fold` is a form of a `deftm` body" {:reason :outside-deftm :form &form})))

(defmacro sum
  "The sum of `body` over the axes, from 0.0 and in their order."
  [axes body]
  (let [total (gensym "total__")] `(fold [~total 0.0] ~axes (n/+ ~total ~body))))

(typed-macros/register-typed-macro! `tabulate expand-tabulate)
(typed-macros/register-typed-macro! `fold expand-fold)
