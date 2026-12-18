(ns raster.compiler.dataflow
  "Pure, acyclic regions. IDs are dense in execution order. Operand
  positions and result multiplicity are significant. No implicit effects.")

(defn occurrences [operands live]
  (reduce-kv
   (fn [users id args]
     (if (live id)
       (reduce-kv (fn [u k arg] (update u arg conj [id k])) users args)
       users))
   (vec (repeat (count operands) [])) operands))

(defn index [operands roots]
  (when-not (and (vector? operands) (vector? roots)
                 (every? #(and (nat-int? %) (< % (count operands))) roots))
    (throw (ex-info "Invalid graph boundary" {:roots roots})))
  (let [live (reduce (fn [live i]
                       (let [args (operands i)]
                         (when-not (and (vector? args) (every? #(and (nat-int? %) (< % i)) args))
                           (throw (ex-info "Expected earlier operands" {:id i :args args})))
                         (if (live i) (into live args) live)))
                     (set roots) (reverse (range (count operands))))]
    {:live live :users (occurrences operands live)}))

(defn intervals
  "Inclusive [definition last-read size]. Materialized values execute at
  their definition. Inline expressions read their operands at consumer time.
  Results are copied out after the last definition."
  [operands roots sizes material]
  (when (some #(symbol? (sizes %)) material)
    (throw (ex-info "Intervals need concrete sizes" {:declined :symbolic-extent})))
  (let [stored (set material)
        ends (reduce (fn [ends i]
                       (if-let [end (ends i)]
                         (let [at (if (stored i) i end)]
                           (reduce #(update %1 %2 (fnil max 0) at) ends (operands i)))
                         ends))
                     (zipmap roots (repeat (count operands))) (reverse (range (count operands))))]
    (mapv #(vector % (ends %) (sizes %)) material)))

(defn iteration-owners
  "Given ordered live uses, assign a producer to a loop only if every
  occurrence reaches that same loop through index-preserving users.
  The caller classifies pointwise producers and terminal loop consumers.
  Visible results, fanout across loops and unknown index maps stop motion."
  [users roots pointwise? loop?]
  (let [visible (set roots)]
    (reduce
     (fn [owners i]
       (if (and (pointwise? i) (not (visible i)) (seq (users i)))
         (let [targets (map (fn [[consumer _]]
                              (if (loop? consumer) consumer (owners consumer)))
                            (users i))
               owner (first targets)]
           (if (and owner (every? #(= owner %) (rest targets)))
             (assoc owners i owner)
             owners))
         owners))
     {} (reverse (range (count users))))))
