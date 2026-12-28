(ns tensor-probe
  "The equations of tensors.md on paper, made to run: a small interpreter, and the
  programs of its section 8 in `tensor-examples`. It checks that the form can say what they need and
  what the result is. Nothing here is fast, and no pass uses it.

  A program is {:inputs {name [carrier dimension…]} :body :outputs}. A tensor is {:shape :data}, the last axis fastest,
  and one without axes is a number. An equation is

    (= id [results] (kind attrs [reads] (lambda [params] (region [locals] [terms]))))

  with the regions of `raster.compiler.ir.ordered`. The parameters are the
  accumulators, if there are any, and then the reads.

  An index expression is an axis, a size, an integer, (+ e…), (- e…), (* e…), (mod e n),
  (min e…), (max e…) or (at table [e…]). An axis is [i to] or [i from to], where both may
  depend on the axes before it. A read is

    [a [e…]]        an element, which has to exist
    [a [e…] 0.0]    a number instead of an element that does not exist
    [a [e…] :skip]  the point is left out. Only where points are folded
    e               the position itself, a :long"
  (:refer-clojure :exclude [read])
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn- refuse! [ok reason at] (when-not ok (throw (ex-info "Not a tensor program" {:reason reason :at at}))))

;; Values

(defn tensor [shape data]
  (refuse! (= (reduce * shape) (count data)) :shape [shape (count data)])
  (if (empty? shape) (first data) {:shape (vec shape) :data (vec data)}))

(defn- place-of
  "The position in :data, or nil outside of the tensor."
  [shape at]
  (refuse! (= (count shape) (count at)) :rank [shape at])
  (when (every? true? (map #(< -1 %2 %1) shape at)) (reduce (fn [p [d i]] (+ (* p d) i)) 0 (map vector shape at))))

(defn element [x at]
  (if (number? x)
    (do (refuse! (empty? at) :rank at) x)
    (let [p (place-of (:shape x) at)] (refuse! p :outside [(:shape x) at]) ((:data x) p))))

(defn position
  "The value of an index expression."
  [env e]
  (cond (integer? e) (long e)
        (symbol? e) (let [x (env e)] (refuse! (integer? x) :position e) x)
        :else (let [[op a & more] e]
                (case op
                  at (element (env a) (mapv #(position env %) (first more)))
                  + (reduce + (map #(position env %) (rest e)))
                  - (reduce - (map #(position env %) (rest e)))
                  * (reduce * (map #(position env %) (rest e)))
                  min (reduce min (map #(position env %) (rest e)))
                  max (reduce max (map #(position env %) (rest e)))
                  mod (mod (position env a) (position env (first more)))))))

(defn points
  "The scope of each point of the axes, in order, the last axis fastest."
  [env axes]
  (if-let [[[i & bounds] & more] (seq axes)]
    (let [[from to] (if (next bounds) bounds [0 (first bounds)])]
      (mapcat #(points (assoc env i %) more) (range (position env from) (position env to))))
    [env]))

(defn- extents
  "The shape of a result over the axes: declared when an extent depends on another axis."
  [env {:keys [axes shape]}]
  (mapv #(position env %) (or shape (map (fn [[_ a b]] (refuse! (or (nil? b) (= 0 a)) :shape axes) (or b a)) axes))))

;; Regions

(defn- carrier [x] (condp instance? x Float :float Double :double Long :long))

(def ^:private whole
  "Arithmetic of :int32, which wraps, as that of Java's int does."
  {'raster.numeric/+ unchecked-add-int 'raster.numeric/* unchecked-multiply-int 'raster.numeric/- unchecked-subtract-int})

(def algebra
  {:apply (fn [op args dtype]
            (if (= :int32 dtype) (long (apply (whole op) (map int args))) (scalar-op/apply-op op dtype args)))
   ;; Beside float and double: int8 to int32, a whole number or a position to a number.
   :convert (fn [{:keys [to]} x] (case to :int32 (long (int x)) :float (float x) :double (double x)))})

(defn- fetch
  "The operand of a read, or ::skip."
  [env r]
  (if-not (vector? r)
    (position env r)
    (let [[a at outside] r x (env a)]
      (refuse! (some? x) :unbound a)
      (let [at (mapv #(position env %) at)]
        (cond (number? x) (element x at)
              (place-of (:shape x) at) (element x at)
              (= :skip outside) ::skip
              :else (do (refuse! (some? outside) :outside [a (:shape x) at]) outside))))))

(defn- evaluate
  "The results of a region for carries and reads, or nil when a read is left out."
  [env types dtypes carries reads lambda]
  (let [xs (mapv #(fetch env %) reads)]
    (when (not-any? #{::skip} xs)
      (ir/region lambda (into (or dtypes (mapv carrier carries)) (map #(if (vector? %) (types (first %)) :long)) reads)
                 (into (vec carries) xs) algebra))))

(defn- seed [env x] (if (vector? x) (fetch env x) (if (symbol? x) (env x) x)))

;; Equations

(declare run)

(defn- table
  "One tensor for each result: `value` gives those of a point of the axes."
  [env attrs k value]
  (let [shape (extents env attrs) names (map first (:axes attrs))
        blank (vec (repeat (reduce * shape) (:else attrs)))
        rows (reduce (fn [rows p]
                       (let [at (place-of shape (mapv p names))]
                         (refuse! at :shape [shape (mapv p names)])
                         (mapv #(assoc %1 at %2) rows (value p))))
                     (vec (repeat k blank)) (points env (:axes attrs)))]
    (refuse! (every? #(not-any? nil? %) rows) :else attrs)
    (mapv #(tensor shape %) rows)))

(defn- stacked
  "One tensor of the values of a loop, whose axis comes after those of the members."
  [members xs]
  (if (number? (first xs))
    (tensor [(count xs)] xs)
    (let [[each inner] (split-at members (:shape (first xs))) n (reduce * inner)]
      (tensor (concat each [(count xs)] inner)
              (for [m (range (reduce * each)) x xs i (range n)] ((:data x) (+ (* m n) i)))))))

(defn- in-order [order xs] (if (= :right order) (reverse xs) xs))

(defn- execute [[env types] [_ id results [kind attrs reads lambda :as operation]]]
  (let [k (count results) {:keys [axes over identities order]} attrs
        carriers (when identities (some-> (:dtypes attrs) (subvec 0 (count identities))))
        outs (case kind
               map (table env attrs k
                          (fn [p] (let [row (evaluate p types [] [] reads lambda)] (refuse! row :skip id) row)))

               reduce (table env attrs k
                             (fn [p]
                               (reduce (fn [carry q] (or (evaluate q types carriers carry reads lambda) carry))
                                       (mapv #(seed p %) identities) (in-order order (points p over)))))

               ;; The accumulators at the end, and a row for each point of the one axis that is ordered.
               scan (let [n (count identities) [axis] over
                          runs (into {} (for [p (points env axes)]
                                          [(mapv p (map first axes))
                                           (reduce (fn [[carry rows] q]
                                                     (let [row (evaluate q types carriers carry reads lambda)]
                                                       (refuse! row :skip id)
                                                       [(subvec row 0 n) (assoc rows (q (first axis)) (subvec row n))]))
                                                   [(mapv #(seed p %) identities) {}] (in-order order (points p over)))]))
                          run-of (fn [p] (runs (mapv p (map first axes))))]
                      (refuse! (= 1 (count over)) :over id)
                      (into (table env attrs n (comp first run-of))
                            (when (< n k)
                              (table env {:axes (conj axes axis)} (- k n) (fn [p] ((second (run-of p)) (p (first axis))))))))

               ;; Every point writes the place :to of a tensor that begins as :into, or as zeros of :shape.
               scatter (let [{:keys [to into by shape zero]} attrs
                             start (if into (env into) (let [s (mapv #(position env %) shape)] (tensor s (repeat (reduce * s) zero))))
                             start (if (number? start) {:shape [] :data [start]} start)
                             step (fn [[data seen] p]
                                    (if-let [[x] (evaluate p types [] [] reads lambda)]
                                      (let [at (place-of (:shape start) (mapv #(position p %) to))]
                                        (refuse! at :outside [id (mapv #(position p %) to)])
                                        (refuse! (or (= :add by) (not (seen at))) :twice id)
                                        [(update data at #(if (= :add by) ((:apply algebra) scalar-op/accumulation [% x] (carrier x)) x)) (conj seen at)])
                                      [data seen]))]
                         [(tensor (:shape start) (first (reduce step [(:data start) #{}] (points env axes))))])

               ;; The number of elements that a bisection of x[… 0 to n) finds below a number.
               search (let [{:keys [in]} attrs [l n] in [sorted wanted] reads]
                        (table env attrs 1
                               (fn [p]
                                 (let [x (fetch p wanted)]
                                   (loop [lo 0 hi (position p n)]
                                     (if (= lo hi) [lo]
                                         (let [mid (quot (+ lo hi) 2)]
                                           (if (< (fetch (assoc p l mid) sorted) x) (recur (inc mid) hi) (recur lo mid)))))))))

               ;; Host control. Every carry has the :axes first, if there are any. A member whose
               ;; carry :while is zero keeps its carries, and the loop ends when no member goes on.
               loop (let [{:keys [index extent carries stack]} attrs go (:while attrs)
                          names (mapv first carries) nexts (mapv peek carries) body reads
                          members (count axes)
                          keep-done (fn [flag old new]
                                      (cond (number? flag) (if (zero? flag) old new)
                                            :else (tensor (:shape new)
                                                          (let [inner (reduce * (drop members (:shape new)))]
                                                            (map-indexed (fn [i x] (if (zero? ((:data flag) (quot i inner))) ((:data old) i) x)) (:data new))))))
                          going? (fn [env] (or (nil? go) (let [f (env go)] (if (number? f) (not (zero? f)) (some (complement zero?) (:data f))))))
                          types (into types (map (fn [[c from]] [c (types from)])) carries)]
                      (loop [t 0 env (into env (map (fn [[c from]] [c (env from)])) carries) rows []]
                        (if (and (< t (position env extent)) (going? env))
                          (let [[inside] (run [(assoc env index t) types] body)
                                news (mapv #(if go (keep-done (env go) (env %1) (inside %2)) (inside %2)) names nexts)]
                            (recur (inc t) (into env (map vector names news)) (conj rows (mapv inside stack))))
                          (into (mapv env names)
                                (for [j (range (count stack)) :let [xs (mapv #(% j) rows)]]
                                  (do (refuse! (and (not go) (pos? t)) :stack id)
                                      (stacked members xs))))))))]
    (refuse! (= k (count outs)) :results id)
    [(into env (map vector results outs))
     (into types (map vector results (or (:dtypes attrs) (mapv #(if (number? %) (carrier %) (some-> (first (:data %)) carrier)) outs))))]))

(defn run [scope body] (reduce execute scope body))

(defn interpret
  "The outputs for {input tensor} and {size integer}."
  [{:keys [inputs body outputs]} args sizes]
  (doseq [[x [_ & shape]] inputs :let [x (args x)]]
    (refuse! (= (mapv #(position sizes %) shape) (if (number? x) [] (:shape x))) :shape [shape (:shape x)]))
  (let [[env] (run [(into sizes args) (update-vals inputs first)] body)] (mapv env outputs)))

;; One more axis for a whole program

(defn add-axis
  "The program for many members at once: each input in `batched`, and all that depends on it, has the axis
  [i n] first. The rest is computed once."
  [{:keys [inputs body outputs] :as program} [i n :as axis] batched]
  (let [shapes (volatile! (update-vals inputs (comp vec rest)))]
    (letfn [(expression [has e]
              (if (seq? e)
                (if (= 'at (first e))
                  (let [[_ a at] e at (mapv #(expression has %) at)] (list 'at a (if (has a) (into [i] at) at)))
                  (apply list (first e) (map #(expression has %) (rest e))))
                e))
            (bound [has axis] (into [(first axis)] (map #(expression has %)) (rest axis)))
            (operand [has r]
              (if (vector? r)
                (let [[a at & outside] r at (mapv #(expression has %) at)] (into [a (if (has a) (into [i] at) at)] outside))
                (expression has r)))
            (seed-of [has x] (cond (vector? x) (operand has x) (and (symbol? x) (has x)) [x [i]] :else x))
            (names [x] (set (filter symbol? (tree-seq coll? seq x))))
            ;; A member's own copy of a value that all share.
            (spread [x]
              (let [own (symbol (str x "_each")) shape (@shapes x) js (mapv #(symbol (str "j" %)) (range (count shape)))]
                (refuse! shape :shared x)
                [own (list '= (symbol (str own "_eq")) [own]
                           (list 'map {:axes (into [axis] (map vector js shape))}
                                 [[x js]] '(lambda [u] (region [] [u]))))]))
            (equation [has [q id results [kind attrs reads lambda]]]
              (if (= 'loop kind)
                (let [spreads (for [[c from] (:carries attrs) :when (not (has from))]
                                [from (spread from)])
                      own (into {} (map (fn [[from [x]]] [from x])) spreads)
                      has (into has (concat (map first (:carries attrs)) (vals own)))
                      [has body] (equations has reads)]
                  [(into has results)
                   (conj (mapv (comp second second) spreads)
                         (list q id results (list kind (-> attrs (update :axes #(into [axis] %))
                                                           (update :carries (partial mapv (fn [[c from next]] [c (own from from) next]))))
                                                  body)))])
                (if-not (some has (names [attrs reads]))
                  (do (when (#{'map 'reduce} kind)
                        (vswap! shapes into (map (fn [x] [x (vec (or (:shape attrs) (map peek (:axes attrs))))])) results))
                      [has [(list q id results (list kind attrs reads lambda))]])
                  (let [with (fn [m k f] (if (contains? m k) (update m k f) m))]
                    (refuse! (or (not (:into attrs)) (has (:into attrs))) :shared id)
                    [(into has results)
                     [(list q id results
                            (list kind (-> attrs
                                           (update :axes #(into [axis] (map (partial bound has)) %))
                                           (with :over (partial mapv (partial bound has)))
                                           (with :shape #(into [n] %))
                                           (with :to #(into [i] (map (partial expression has)) %))
                                           (with :identities (partial mapv (partial seed-of has))))
                                  (mapv (partial operand has) reads) lambda))]]))))
            (equations [has body]
              (reduce (fn [[has done] eq] (let [[has eqs] (equation has eq)] [has (into done eqs)])) [has []] body))]
      (assoc program
             :inputs (reduce (fn [m x] (update m x (fn [[dtype & shape]] (into [dtype n] shape)))) inputs batched)
             :body (second (equations (set batched) body))))))
