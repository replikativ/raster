(ns raster.compiler.passes.differential-test
  "Random ordered programs, one answer. A small evaluator written here
  gives the values. The interpreter, before and after each pass, and the
  compiled program, as it is and simplified and fused, agree with it bit for
  bit, return the declared destinations and otherwise fresh arrays, write
  nothing else, and accept and refuse the same calls: distinct arrays, every pair of inputs shared, and every
  input longer or shorter than the others of its size."
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.simplify :as simplify]))

(def ^:private program @#'ft/program)
(def ^:private over @#'ft/over)
(def ^:private fold @#'ft/fold)

;; Programs over the inputs x y [n], z [m], start [] and idx [n] (long).

(defn- pick [^java.util.Random r xs] (nth (vec xs) (.nextInt r (count xs))))
(defn- shuffle-by [r xs] (let [l (java.util.ArrayList. ^java.util.Collection xs)] (java.util.Collections/shuffle l r) (vec l)))
(defn- chance [^java.util.Random r p] (< (.nextDouble r) p))
(defn- some-of [r p] (if (chance r p) 2 1))

(defn- term [r names depth]
  (cond (chance r 0.08) (pick r [0.1 0.5 -1.25 2.0])
        (or (zero? depth) (chance r 0.2)) (pick r names)
        (chance r 0.1) (apply list 'select (repeatedly 3 #(term r names (dec depth))))
        (chance r 0.1) (let [[a b yes no] (repeatedly 4 #(term r names (dec depth)))]
                         (list 'select (list (pick r '[< >= ==]) a b) yes no))
        :else (apply list (pick r '[+ * - - /]) (repeatedly 2 #(term r names (dec depth))))))

(defn- equation
  "One equation over the vectors and scalars defined so far."
  [r i {:keys [vectors scalars]}]
  (let [kind (pick r '[map map map scan scan reduce])
        extent (if (chance r 0.15) 'm 'n)
        arrays (vec (repeatedly (some-of r 0.5) #(pick r (vectors extent))))
        captures (if (chance r 0.3) [(pick r scalars)] [])
        named (fn [prefix n] (mapv #(symbol (str prefix %)) (range n)))
        accs (if (= 'map kind) [] (named "acc" (some-of r 0.25)))
        params (-> accs (into (named "p" (count arrays))) (into (named "c" (count captures))))
        attrs (if (= 'map kind)
                (over extent)
                (assoc (fold (if (= 'scan kind) (pick r [:left :right]) :left) accs
                             (mapv (fn [_] (if (chance r 0.3) (pick r scalars) (pick r [0.0 0.5]))) accs))
                       :extent extent))
        rows (if (= 'reduce kind) [] (named (str "v" i "_") (some-of r 0.3)))
        results (into (named (str "s" i "_") (count accs)) rows)]
    {:equation [(symbol (str "e" i)) results kind attrs arrays captures params
                ;; Now and then a carry gives itself on.
                (mapv (fn [i] (if (and (< i (count accs)) (chance r 0.25)) (accs i) (term r params 2)))
                      (range (count results)))]
     :extent extent :rows rows :totals (vec (drop-last (count rows) results))}))

(defn- at-float [p]
  (walk/postwalk #(cond (= :double %) :float (double? %) (float %) :else %) p))

(defn- legal?
  "Whether the result `row` may be placed in `input`: an array row of a map
  or scan and an input of its type, which is no output and which no later
  equation reads. Neither has another placement."
  [[_ {:keys [inputs values destinations]} body outputs] row input]
  (let [[[_ _ _ [kind]] & later] (drop-while (fn [[_ _ results]] (not-any? #{row} results)) body)
        reads (fn [[_ _ _ [_ attrs arrays captures]]] (concat arrays captures (:identities attrs)))]
    (boolean (and ('#{map scan} kind)
                  (= 1 (count (:shape (values row))))
                  (some #{input} inputs)
                  (= (values row) (values input))
                  (not-any? #{input} (concat outputs (mapcat reads later)))
                  (every? (fn [[r i]] (= (= r row) (= i input))) destinations)))))

(defn- placements [[_ {:keys [inputs values]}]]
  (for [row (sort (keys values)) input inputs] [row input]))

(defn- generate
  "The program of `seed` without a placement, and after each of up to two."
  [seed]
  (let [r (java.util.Random. seed)
        [body known]
        (reduce (fn [[body known] i]
                  (let [{:keys [equation extent rows totals]} (equation r i known)]
                    [(conj body equation)
                     (-> known (update-in [:vectors extent] into rows) (update :scalars into totals))]))
                [[] '{:vectors {n [x y] m [z]} :scalars [start]}]
                (range (+ 2 (.nextInt r 5))))
        defined (vec (mapcat second body))
        p (program body (vec (take (inc (.nextInt r 3)) (shuffle-by r defined))))]
    (loop [ps [(if (odd? seed) (at-float p) p)] left (if (chance r 0.9) (some-of r 0.4) 0)]
      (let [placed (:destinations (second (peek ps)))
            legal (filterv (fn [[row input]] (and (not (get placed row)) (legal? (peek ps) row input)))
                           (placements (peek ps)))]
        (if (or (zero? left) (empty? legal))
          ps
          (recur (conj ps (apply ir/place (peek ps) (pick r legal))) (dec left)))))))

(def ^:private seeds 150)

(deftest the-validator-places-what-is-legal
  (doseq [seed (range 15) p (generate seed) [row input] (placements p)]
    (is (= (legal? p row input)
           (try (some? (ir/place p row input))
                (catch clojure.lang.ExceptionInfo e (if (:declined (ex-data e)) false (throw e)))))
        (pr-str seed row input (:destinations (second p))))))

;; The evaluator. One IEEE operation on doubles rounded once is the float
;; operation, for + - * and /.

(def ^:private host
  {'raster.numeric/+ (fn ^double [^double a ^double b] (+ a b))
   'raster.numeric/- (fn ^double [^double a ^double b] (- a b))
   'raster.numeric/* (fn ^double [^double a ^double b] (* a b))
   'raster.numeric// (fn ^double [^double a ^double b] (/ a b))
   ;; A comparison gives a flag. Every one with NaN is false.
   'raster.numeric/< (fn [^double a ^double b] (if (< a b) 1.0 0.0))
   'raster.numeric/>= (fn [^double a ^double b] (if (>= a b) 1.0 0.0))
   'raster.numeric/== (fn [^double a ^double b] (if (== a b) 1.0 0.0))})

(defn- evaluate [carrier env x]
  (if-not (seq? x)
    (get env x x)
    (let [[op & args] x [a b c :as args] (mapv #(evaluate carrier env %) args)]
      (if (= 'select op)
        (if (== 0.0 a) c b)
        (carrier (apply (host op) (map double args)))))))

(defn- evaluated
  "Every value of a program without locals, by name."
  [[_ {:keys [inputs values]} body] args]
  (let [carrier (if (= :float (:dtype (values 'start))) unchecked-float double)
        extents (into {} (map (fn [id x] [(first (:shape (values id))) (when (vector? x) (count x))]) inputs args))]
    (reduce
     (fn [env [_ _ results [_ {:keys [extent order identities]} arrays captures [_ params [_ _ terms]]]]]
       (let [k (count identities)
             lanes (cond-> (range (extents extent)) (= :right order) reverse)
             [carry rows]
             (reduce (fn [[carry rows] lane]
                       (let [local (zipmap params (concat carry (map #(nth (env %) lane) arrays) (map env captures)))
                             out (mapv #(evaluate carrier local %) terms)]
                         [(subvec out 0 k) (conj rows (subvec out k))]))
                     [(mapv #(get env % %) identities) []] lanes)
             rows (cond-> rows (= :right order) rseq)]
         (into env (zipmap results (concat carry (map (fn [j] (mapv #(nth % j) rows)) (range (- (count results) k))))))))
     (zipmap inputs args) body)))

;; What a caller sees.

(def ^:private carriers
  {Double :double Float :float (class (double-array 0)) :doubles (class (float-array 0)) :floats
   (class (long-array 0)) :longs})

(defn- seen [x]
  [(carriers (class x)) (if (number? x) (lt/number-bits x) (mapv lt/number-bits x))])

(defn- call
  "The outcome of `f` on `natives`: the results, one or a vector of them,
  which argument each array is, or the refusal; and every argument after it."
  [f natives]
  (-> (try (let [y (apply f natives)
                 arrays (remove number? (if (vector? y) y [y]))
                 objects (java.util.IdentityHashMap.)]
             (doseq [a arrays] (.put objects a true))
             {:results (if (vector? y) (mapv seen y) (seen y))
              :arguments (mapv (fn [y] (first (keep-indexed #(when (identical? y %2) %1) natives))) arrays)
              :distinct (= (count arrays) (.size objects))})
           (catch clojure.lang.ExceptionInfo e {:refused (ex-data e)})
           (catch Exception e {:threw (class e)}))
      (assoc :after (mapv seen natives))))

(deftest what-a-caller-sees
  (let [xs (double-array 1) ys (float-array 1)]
    (is (= {:results [[:doubles [[:d 0]]] [:float [:f 0]] [:doubles [[:d 0]]]] :arguments [0 0] :distinct false
            :after [[:doubles [[:d 0]]] [:floats [[:f 0]]]]}
           (call (fn [x _] [x (float 0) x]) [xs ys])))
    (is (= {:results [:floats []] :arguments [nil] :distinct true :after [[:doubles [[:d 0]]]]}
           (call (fn [_] (float-array 0)) [xs])))
    (is (= {:refused {:reason :size} :after []} (call #(throw (ex-info "" {:reason :size})) [])))))

(defn- described
  "What `seen` gives for the evaluator's value `x` of the name `id`."
  [[_ {:keys [values]}] id x]
  (let [{:keys [dtype shape]} (values id)]
    (if (empty? shape)
      [dtype (lt/number-bits x)]
      [({:double :doubles :float :floats :long :longs} dtype) (mapv lt/number-bits x)])))

(defn- accepted
  "The outcome of `call` from the evaluator."
  [[_ {:keys [inputs values destinations]} _ outputs :as p] args]
  (let [env (evaluated p args)
        results (mapv #(described p % (env %)) outputs)
        placed (into {} (map (comp vec reverse)) destinations)]
    {:results (if (next outputs) results (first results))
     :arguments (vec (for [id outputs :when (seq (:shape (values id)))]
                       (some->> (get destinations id) (.indexOf ^java.util.List inputs))))
     :distinct true
     :after (mapv #(described p %1 (if-let [row (placed %1)] (env row) %2)) inputs args)}))

(defn- refused [[_ {:keys [inputs]} :as p] args data]
  {:refused data :after (mapv (partial described p) inputs args)})

(defn- size-refusal
  "The data of the refusal when only `id` has another length than the
  inputs of its size, or nil when it is the only one."
  [[_ {:keys [inputs values]}] id length others]
  (let [shape (:shape (values id))
        [a b :as same] (filterv #(= shape (:shape (values %))) inputs)]
    (when b
      (merge {:reason :size :size (first shape)}
             (if (= a id)
               {:lengths [length others] :inputs [a b]}
               {:lengths [others length] :inputs [a id]})))))

(defn- check-program
  "Compare every route on every call. Returns the refusals seen."
  [label [_ {:keys [inputs values destinations]} _ outputs :as p]]
  (let [fused (fusion/fuse p)
        simple (simplify/simplify p)
        both (fusion/fuse simple)
        warnings (java.io.StringWriter.)
        routes (binding [*err* warnings]
                 {:unfused (#'jvm/compile-fused p) :fused (#'jvm/compile-fused both)})
        refusals (volatile! {:size 0 :alias 0})
        destination? (set (vals destinations))
        arrays (filterv #(seq (:shape (values %))) inputs)
        at (zipmap inputs (range))
        compare! (fn [case natives want]
                   (when-let [reason (:reason (:refused want))] (vswap! refusals update reason inc))
                   (doseq [[route f] routes]
                     (is (= want (call f (natives))) (pr-str label route case))))]
    ;; Every method that the route splits off takes numbers as primitives.
    (is (= "" (str warnings)) (pr-str label))
    (doseq [k [0 1 5] :let [args (lt/arguments p k false)]]
      (doseq [adversarial? [false true]
              :let [args (lt/arguments p k adversarial?) env (evaluated p args) want (lt/bits (map env outputs))]]
        (doseq [[pass q] {:interpreted p :fused fused :simplified simple :simplified-and-fused both}]
          (is (= want (lt/bits (ir/interpret q args))) (pr-str label pass k adversarial?)))
        (compare! [k adversarial?] #(lt/native p args) (accepted p args)))
      ;; One array for two inputs, read or not.
      (doseq [[i a] (map-indexed vector arrays) b (subvec arrays (inc i))
              :when (= (:dtype (values a)) (:dtype (values b)))
              :let [args (assoc args (at b) (args (at a)))]]
        (compare! [:shared a b k]
                  #(let [natives (lt/native p args)] (assoc natives (at b) (natives (at a))))
                  (cond (destination? a) (refused p args {:reason :alias :destination a :input b})
                        (destination? b) (refused p args {:reason :alias :destination b :input a})
                        :else (accepted p args))))
      ;; One input longer or shorter.
      (doseq [id arrays length [(inc k) (dec k)] :when (nat-int? length)
              :let [args (assoc args (at id) (nth (lt/arguments p length false) (at id)))
                    data (size-refusal p id length k)]]
        (compare! [:length id length k] #(lt/native p args)
                  (if data (refused p args data) (accepted p args)))))
    @refusals))

(deftest one-program-one-answer
  (let [found (volatile! {:placed 0 :placed-twice 0 :composed 0 :write-stays 0 :size 0 :alias 0 :over-z 0 :simplified 0})
        found! (fn [k] (vswap! found update k inc))]
    (dotimes [seed seeds]
      (let [[_ {:keys [destinations]} body :as p] (peek (generate seed))
            {:keys [program decisions]} (fusion/inspect p)]
        (when (seq destinations) (found! :placed))
        (when (next destinations) (found! :placed-twice))
        (when (< (count (nth program 2)) (count body)) (found! :composed))
        (when (not= (map #(first (nth % 3)) body) (map #(first (nth % 3)) (nth (simplify/simplify p) 2)))
          (found! :simplified))
        (when (some #{:destination} (map :reason decisions)) (found! :write-stays))
        (when (some #{'z} (mapcat ir/operands body)) (found! :over-z))
        (vswap! found (partial merge-with +) (check-program seed p))))
    (println "differential programs:" (pr-str @found))
    ;; The generator reaches what it is for.
    (is (every? (fn [[k least]] (<= least (@found k)))
                {:placed 90 :placed-twice 15 :composed 75 :write-stays 5 :over-z 30 :size 1000 :alias 100})
        (pr-str @found))))

(def ^:private witnesses
  "Programs that show one kind of error each."
  (let [difference (program [['e0 '[a] 'map (over 'n) '[x y] [] '[u v] '[(- u v)]]] '[a])]
    {:operand-order difference
     :composed-operand-order
     (program [['e0 '[a] 'map (over 'n) '[x y] [] '[u v] '[(- u v)]]
               ['e1 '[b] 'map (over 'n) '[a] [] '[w] '[w]]] '[b])
     :placed-in-a-read-input (ir/place difference 'a 'x)
     :two-destinations
     (-> (program [['e0 '[a b] 'map (over 'n) '[x x y] [] '[u v w] '[(+ u v) (* u w)]]] '[a b])
         (ir/place 'a 'x) (ir/place 'b 'y))
     :right-scan
     (program [['e0 '[s a] 'scan (fold :right '[r] [0.5]) '[x] [] '[r u] '[(- u r) r]]] '[a s])
     ;; y is read by the fold between the producer of t and its writer.
     :write-after-a-read
     (ir/place (program [['e0 '[t] 'map (over 'n) '[x] [] '[u] '[(* u u)]]
                         ['e1 '[s] 'reduce (fold :left '[r] [0.0]) '[y] [] '[r v] '[(- v r)]]
                         ['e2 '[w] 'map (over 'n) '[t] [] '[v] '[(+ v v)]]] '[w s])
               'w 'y)}))

(deftest fixed-witnesses
  (doseq [[label p] witnesses] (check-program label p)))
