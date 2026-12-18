(ns raster.compiler.storage
  "Single sequential execution, one address space and size unit.
  Borrowed inputs and direct outputs live outside scratch."
  (:import [java.util TreeSet]))

(defn- ensure!
  ([ok] (ensure! ok :storage))
  ([ok reason] (when-not ok (throw (ex-info "Invalid scratch assignment" {:declined reason})))))

(defn- expire! [^TreeSet active ^TreeSet free buffers i]
  (when-not (.isEmpty active)
    (let [[end slot] (.first active)]
      (when (< end i)
        (.pollFirst active)
        (.add free [(get-in buffers [slot 1]) slot])
        (recur active free buffers i)))))

(defn allocate
  "Sweep inclusive intervals in definition order. Break best-fit ties by
  slot ID. Each assignment enters and leaves the active index at most once."
  [intervals reuse?]
  ;; Mutable indexes are private to this call. Plans remain persistent.
  (ensure! (not-any? #(symbol? (get % 2)) intervals) :symbolic-extent)
  (let [active (TreeSet.) free (TreeSet.)]
    (loop [todo (seq intervals) previous -1 slots {} buffers []]
      (if todo
        (let [[i end size] (first todo)]
          (ensure! (and (nat-int? i) (< previous i) (nat-int? end) (<= i end) (pos-int? size)))
          (expire! active free buffers i)
          (let [choice (when reuse? (.ceiling free [size 0]))
                [capacity slot] (or choice [size (count buffers)])]
            (when choice (.remove free choice))
            (when reuse? (.add active [end slot]))
            (recur (next todo) i (assoc slots i slot) (assoc buffers slot [end capacity]))))
        {:slots slots :buffers buffers}))))

(defn verify!
  "Independently replay physical reads from a checked region and placement.
  Never trust claimed lifetimes. A destination is reserved BEFORE reading
  operands, ruling out destructive updates even at a last use."
  [operands roots sizes material {:keys [slots buffers]}]
  (ensure! (not-any? #(symbol? (get sizes %)) material) :symbolic-extent)
  (ensure! (and (map? slots) (vector? buffers)
                (= (set material) (set (keys slots)))
                (= material (vec (sort (distinct material))))
                (every? #(and (nat-int? %) (< % (count buffers))) (vals slots))))
  (letfn [(read! [owners ids]
            (loop [todo ids seen #{}]
              (when (seq todo)
                (let [i (peek todo) slot (slots i)]
                  (when slot (ensure! (= i (owners slot))))
                  (recur (if (or slot (seen i)) (pop todo)
                             (into (pop todo) (operands i)))
                         (conj seen i))))))]
    (let [owners (reduce (fn [owners i]
                           (let [slot (slots i) capacity (get-in buffers [slot 1])
                                 next-owners (assoc owners slot i)]
                             (ensure! (and (pos-int? capacity) (<= (sizes i) capacity)))
                             (read! next-owners (operands i))
                             next-owners))
                         {} material)]
      (read! owners roots)
      true)))
