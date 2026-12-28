(ns raster.compiler.core.tensor-class
  "The classes of tensors. A tensor is a primitive array with its dimensions, the
  last axis fastest. It has a class for each element type and number of axes, so that both
  select methods and the fields have primitive types. A tensor of one axis is the Java array itself."
  (:require [clojure.string :as str]))

(definterface Tensor
  (elements [] "The array.")
  (dimensions [] "The dimensions as a vector."))

(def ^:private arrays '{double doubles float floats long longs int ints byte bytes})

(defonce ^:private made (atom {}))

(defn- define [element rank]
  (let [name (symbol (str (str/capitalize (name element)) rank))
        dims (mapv #(symbol (str "n" %)) (range rank))]
    (binding [*ns* (create-ns 'raster.tensors)]
      (eval `(deftype ~name [~(with-meta 'data {:tag (arrays element)}) ~@(map #(with-meta % {:tag 'long}) dims)]
               Tensor
               (~'elements [~'_] ~'data)
               (~'dimensions [~'_] ~dims))))))

(defn tensor-class
  "{:class :tag :element :rank :array :fields} of the tensors of an element type and 2 or more
  axes, the :tag being the name of the class and :fields the tags of its fields by their names, or nil for other elements. Made at the first use."
  [element rank]
  (when (and (arrays element) (int? rank) (<= 2 rank 16))
    (or (get @made [element rank])
        (locking made
          (or (get @made [element rank])
              (let [^Class c (define element rank)
                    entry {:class c :tag (symbol (.getName c)) :element element :rank rank :array (arrays element)
                           :fields (into {"data" (arrays element)} (map (fn [k] [(str "n" k) 'long])) (range rank))}]
                (swap! made assoc [element rank] entry (:tag entry) entry c entry)
                entry))))))

(defn described
  "What `tensor-class` gives, for a tag or a class, or nil."
  [tag-or-class]
  (get @made tag-or-class))

(defn without-elements
  "A tensor of the class with this tag that has no elements, or nil if there is no such class."
  [tag]
  (when-let [{:keys [^Class class array rank]} (described tag)]
    (let [data (case array doubles (double-array 0) floats (float-array 0) longs (long-array 0) ints (int-array 0) bytes (byte-array 0))]
      (.newInstance ^java.lang.reflect.Constructor (first (.getConstructors class)) (object-array (cons data (repeat rank 0)))))))

(defn annotation
  "[element rank] of the annotation `(Tensor element rank)`, or nil."
  [form]
  (when (and (sequential? form) (= 'Tensor (first form)))
    (let [[_ element rank & more] form]
      (when-not (and (symbol? element) (nil? more) (int? rank) (<= 1 rank 16))
        (throw (ex-info (str "Not a tensor type: " (pr-str form) ". It is (Tensor element axes), with 1 to 16 axes.") {:reason :annotation :form form})))
      [element rank])))
