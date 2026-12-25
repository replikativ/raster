(ns raster.compiler.passes.differential-test
  "Random ordered programs, one answer. The interpreter, the unfused and
  the fused compiled program agree bit for bit, write exactly the declared
  destinations, and accept and refuse the same calls: distinct arrays,
  every pair of inputs shared, and a wrong length."
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]))

(def ^:private program @#'ft/program)

(defn- pick [^java.util.Random r xs] (nth (vec xs) (.nextInt r (count xs))))
(defn- shuffle-by [r xs] (let [l (java.util.ArrayList. ^java.util.Collection xs)] (java.util.Collections/shuffle l r) (vec l)))
(defn- chance [^java.util.Random r p] (< (.nextDouble r) p))

(defn- expression [r names depth]
  (if (or (zero? depth) (chance r 0.2))
    (if (chance r 0.15) (pick r [0.5 -1.25 2.0]) (pick r names))
    (list (pick r '[+ * -]) (expression r names (dec depth)) (expression r names (dec depth)))))

(defn- equation
  "One equation over the vectors and scalars defined so far."
  [r i {:keys [vectors scalars]}]
  (let [kind (pick r '[map map map scan scan reduce])
        arrays (vec (take (inc (.nextInt ^java.util.Random r 2)) (shuffle-by r vectors)))
        captures (if (and (seq scalars) (chance r 0.3)) [(pick r scalars)] [])
        acc (when (not= 'map kind) ['acc])
        elements (mapv #(symbol (str "p" %)) (range (count arrays)))
        params (into (vec acc) (into elements (map #(symbol (str "c" %)) (range (count captures)))))
        attrs (cond-> {:index 'i :extent 'n}
                acc (assoc :accumulators acc :dtypes [:double]
                           :order (if (= 'scan kind) (pick r [:left :right]) :left)
                           :identities [(if (and (seq scalars) (chance r 0.3)) (pick r scalars) (pick r [0.0 0.5]))]))
        row (symbol (str "v" i)) total (symbol (str "s" i))
        results (case kind map [row] reduce [total] scan [total row])
        outs (mapv (fn [_] (expression r params 2)) results)]
    [(symbol (str "e" i)) results kind attrs arrays captures params outs]))

(defn- random-program [seed]
  (let [r (java.util.Random. seed)
        [body {:keys [scalars vectors]}]
        (reduce (fn [[body known] i]
                  (let [[_ results kind :as eq] (equation r i known)]
                    [(conj body eq)
                     (case kind
                       map (update known :vectors conj (first results))
                       reduce (update known :scalars conj (first results))
                       scan (-> known (update :scalars conj (first results))
                                (update :vectors conj (second results))))]))
                [[] '{:vectors [x y] :scalars [start]}]
                (range (+ 2 (.nextInt r 5))))
        defined (vec (remove '#{x y start} (concat scalars vectors)))
        outputs (vec (take (inc (.nextInt r 3)) (shuffle-by r defined)))
        p (program body outputs)]
    ;; Place up to two rows. The validator refuses what it must.
    (reduce (fn [p _]
              (try (ir/place p (pick r (remove (get-in (vec p) [1 :destinations] {}) vectors)) (pick r '[x y]))
                   (catch clojure.lang.ExceptionInfo e
                     (if (= :destination (:declined (ex-data e))) p (throw e)))))
            p (range (.nextInt r 4)))))

(defn- outcome
  "What a call shows its caller: the results or the refusal, and then the
  contents of every array it was given."
  [f call]
  (let [result (try (let [y (apply f call)] (if (vector? y) (lt/bits y) (lt/bits [y])))
                    (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))]
    [result (lt/bits call)]))

(defn- expected
  "The same from the interpreter on values, which shares nothing."
  [[tag facts body outputs] natives]
  (let [{:keys [inputs destinations]} facts
        rows (vec (keys destinations))
        args (mapv #(if (number? %) % (vec %)) natives)
        ;; Destinations are read back as extra outputs.
        extra (vec (remove (set outputs) rows))
        values (zipmap (into outputs extra) (ir/interpret (list tag facts body (into outputs extra)) args))
        after (reduce (fn [args [row input]] (assoc args (.indexOf ^java.util.List inputs input) (values row)))
                      args destinations)]
    [(lt/bits (map values outputs)) (lt/bits after)]))

(deftest one-program-one-answer
  (let [seen (volatile! {:placed 0 :composed 0 :refused 0})]
    (dotimes [seed 150]
      (let [[_ {:keys [inputs destinations]} body :as p] (random-program seed)
            fused (fusion/fuse p)
            f (#'jvm/compile-fused p) g (#'jvm/compile-fused fused)
            exclusive? (fn [a b] (some #{a b} (vals destinations)))]
        (when (seq destinations) (vswap! seen update :placed inc))
        (when (< (count (nth fused 2)) (count body)) (vswap! seen update :composed inc))
        (doseq [k [0 1 5] adversarial? [false true]
                :let [args (lt/arguments p k adversarial?)
                      fresh #(lt/native p args)
                      position #(.indexOf ^java.util.List inputs %)]]
          (is (= (lt/bits (ir/interpret p args)) (lt/bits (ir/interpret fused args))) (pr-str seed k))
          (let [want (expected p (fresh))]
            (is (= want (outcome f (fresh))) (pr-str seed :unfused k adversarial?))
            (is (= want (outcome g (fresh))) (pr-str seed :fused k adversarial?)))
          ;; x and y are one array.
          (let [share #(let [c (fresh)] (assoc c (position 'y) (c (position 'x))))
                want (if (exclusive? 'x 'y)
                       (do (vswap! seen update :refused inc) [:alias (lt/bits (share))])
                       (expected p (share)))]
            (is (= want (outcome f (share))) (pr-str seed :unfused-shared k))
            (is (= want (outcome g (share))) (pr-str seed :fused-shared k)))
          ;; y is one element longer than x.
          (let [long-y #(assoc (fresh) (position 'y) (double-array (inc k)))
                want [:size (lt/bits (long-y))]]
            (is (= want (outcome f (long-y)) (outcome g (long-y))) (pr-str seed :size k))))))
    ;; The generator reaches what it is for.
    (is (every? #(< 30 %) (vals @seen)) (pr-str @seen))))
