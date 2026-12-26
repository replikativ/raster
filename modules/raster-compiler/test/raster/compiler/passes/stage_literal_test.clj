(ns raster.compiler.passes.stage-literal-test
  "The literal rule on the staged route (C1): a number literal takes the
  carrier of the value it meets. Staged and compiled methods against the
  lazy JIT, bit for bit, and the declines where the lazy JIT computes
  something else than the rule (research: .internal/c1/literal_rule_research.md)."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast reduce! scan]]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.compiler.core.checked :as c]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.tc-extensions :as tc]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.stage :as s]
            [raster.compiler.passes.stage-workloads :as w]))

;; Research section A, generic (-g) and concrete float (-f).
(r/deftm seed-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a xs))))
(r/deftm seed-f [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a xs)))
(r/deftm mulc-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* 0.1 xs))))
(r/deftm mulc-f [xs :- (Array float)] :- (Array float) (broadcast [xs] (n/* 0.1 xs)))
(r/deftm mulc-fold-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/* 0.1 xs)))))
(r/deftm mulc-fold-f [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/* 0.1 xs))))
(r/deftm addc-fold-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/+ xs 1.0)))))
(r/deftm addc-fold-f [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/+ xs 1.0))))
(r/deftm imul-map-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* 2 xs))))
(r/deftm imul-map-f [xs :- (Array float)] :- (Array float) (broadcast [xs] (n/* 2 xs)))
(r/deftm let-map-g (All [T] [xs :- (Array T)] :- (Array T) (let [h 0.1] (broadcast [xs] (n/* h xs)))))
(r/deftm let-fold-g (All [T] [xs :- (Array T)] :- Double (let [z 0.0] (reduce! [a z] [xs] (n/+ a xs)))))
(r/deftm halved-g (All [T] [xs :- (Array T)] :- T (n/* 0.5 (reduce! [a 0.0] [xs] (n/+ a xs)))))
(r/deftm scan-g (All [T] [xs :- (Array T)] :- (Array T) (scan [a 0.0] [xs] (n/+ a xs))))
(r/deftm alpha-t (All [T] [alpha :- T, xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* alpha xs))))
(r/deftm near-range-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* -1.0e38 xs))))
;; A literal seed whose update has no mixed-carrier method (nn/softmax's max
;; fold): the checker types the carry by its recurrence.
(r/deftm max-fold-g (All [T] [xs :- (Array T)] :- T (reduce! [m 0.0] [xs] (n/max m xs))))
(r/deftm max-scan-g (All [T] [xs :- (Array T)] :- (Array T) (scan [m 0.0] [xs] (n/max m xs))))
;; Two steps, as nn/cross-entropy's floor.
(r/deftm floor-fold-g (All [T] [xs :- (Array T)] :- T (reduce! [a 0.0] [xs] (n/+ a (n/max 1e-15 xs)))))

;; An integer literal operand outside the typed macros: the walker keeps
;; it long and selects the call with a long operand.
(r/deftm int-scale-g (All [T] [xs :- (Array T)] :- T (n/* 2 (reduce! [a 0.0] [xs] (n/+ a xs)))))
(r/deftm int-max-g (All [T] [xs :- (Array T)] :- T (n/max 3 (reduce! [a 0.0] [xs] (n/+ a xs)))))
(r/deftm int-pow-g (All [T] [xs :- (Array T)] :- T (n/pow (reduce! [a 0.0] [xs] (n/+ a xs)) 2)))

;; Outside the staged fragment for reasons other than literals.
(r/deftm relu-map-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (if (n/> xs 0.0) xs 0.0))))
(r/deftm const-map-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] 1.0)))
(r/deftm max-from-g (All [T] [a :- Double, xs :- (Array T)] :- Double (reduce! [m a] [xs] (n/max m xs))))
(r/deftm alpha-fold-g (All [T] [alpha :- Double, xs :- (Array T)] :- Double
                       (reduce! [a 0.0] [xs] (n/+ a (n/* alpha xs)))))

;; Where the lazy JIT computes something else than the rule.
(r/deftm let-map-f [xs :- (Array float)] :- (Array float) (let [h 0.1] (broadcast [xs] (n/* h xs))))
(r/deftm scan-f [xs :- (Array float)] :- (Array float) (scan [a 0.0] [xs] (n/+ a xs)))
(r/deftm widened-fold [xs :- (Array float)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/to-double xs))))
(r/deftm widened-fold-g (All [T] [xs :- (Array T)] :- Double (reduce! [a 0.0] [xs] (n/+ a (n/to-double xs)))))
(r/deftm alpha-d-fold [alpha :- Double, xs :- (Array float)] :- Double
  (reduce! [a 0.0] [xs] (n/+ a (n/* alpha xs))))
(r/deftm mixed-lit [xs :- (Array float), ys :- (Array double)] :- Double
  (reduce! [a 0.0] [ys] (n/+ a (n/* 0.1 ys))))
(r/deftm mixed-let [xs :- (Array float), ys :- (Array double)] :- Double
  (let [h 0.1] (reduce! [a 0.0] [ys] (n/+ a (n/* h ys)))))
(r/deftm long-half [xs :- (Array long)] (broadcast [xs] (n/* 0.5 xs)))
(r/deftm scaled-sum (All [T] [xs :- (Array T)] :- Double
                      (n/* 0.1 (n/to-double (reduce! [a 0.0] [xs] (n/+ a xs))))))
(r/deftm overflow-g (All [T] [xs :- (Array T)] :- (Array T) (broadcast [xs] (n/* 1e40 xs))))
(r/deftm both-carriers [xs :- (Array float), ys :- (Array double)] :- Double
  (let [h 0.1]
    (n/+ (n/to-double (reduce! [a 0.0] [xs] (n/+ a (n/* h xs))))
         (reduce! [b 0.0] [ys] (n/+ b (n/* h ys))))))

(defn- finite [dtype k] (cond->> (w/values k 0) (= :float dtype) (mapv float)))
(def ^:private specials
  {:double [##NaN -0.0 0.0 ##Inf ##-Inf 4.9e-324 1e300 -1.7e308 0.37 -2.5 3e38 -1e-310 1.25]
   :float (mapv unchecked-float [##NaN -0.0 0.0 ##Inf ##-Inf 1.4e-45 3e38 -3.4e38 0.37 -2.5 2e19 -1e-40 1.25])})
(defn- special [dtype k] (let [pool (specials dtype)] (mapv #(pool (mod (* 5 %) (count pool))) (range k))))

(defn- equals-lazy-jit
  "Stage and compile v at dtype; on the research inputs (17 values), lengths
  0 and 1 and the special values, the compiled program returns the lazy
  JIT's bits."
  [v dtype & {:keys [scalar]}]
  (let [{f :fn :keys [program declined] :as compiled} (jvm/compile-staged v :dtype dtype)
        carrier (or dtype :float)]
    (is (nil? declined) (str v " " dtype " " (pr-str (dissoc compiled :fn))))
    (when f
      (doseq [values [finite special] k [0 1 17]
              :let [args (cond-> [(values carrier k)] scalar (->> (cons (first (values carrier 3))) vec))
                    xs (lt/native program args)]]
        (is (= (lt/bits [(apply v xs)]) (lt/bits [(apply f xs)])) (str v " " dtype " " k " " args))))))

(def ^:private generic
  [#'seed-g #'mulc-g #'mulc-fold-g #'addc-fold-g #'imul-map-g #'let-map-g #'let-fold-g
   #'halved-g #'scan-g #'near-range-g #'max-fold-g #'max-scan-g #'floor-fold-g])

(deftest literals-take-the-element-carrier
  ;; Cases 1-4 and 8 of the research, generic at float and concrete float,
  ;; and alpha :- T.
  (doseq [v generic] (equals-lazy-jit v :float))
  (doseq [v [#'seed-f #'mulc-f #'mulc-fold-f #'addc-fold-f #'imul-map-f]] (equals-lazy-jit v nil))
  (equals-lazy-jit #'alpha-t :float :scalar true)
  ;; A float program: the fold, its seed and the literal operand are float.
  (let [{:keys [program]} (s/stage #'mulc-fold-g {:dtype :float})
        [_ facts [[_ _ _ [_ attrs]]]] program]
    (is (= [:float] (:dtypes attrs)))
    (is (instance? Float (first (:identities attrs))))
    ;; The declared Double result is the one double value.
    (is (= {:float 2 :double 1} (frequencies (map :dtype (vals (:values facts))))))))

(deftest double-programs-are-unchanged
  (doseq [v generic] (equals-lazy-jit v :double))
  (equals-lazy-jit #'alpha-t :double :scalar true))

(deftest par-folds-at-float
  (doseq [v [#'par/sum #'par/norm]] (equals-lazy-jit v :float)))

(deftest rounded-to-nearest
  ;; 0.1 at float is d2f(0.1); -1.0e38 is in range; 1e40 is refused.
  (let [{:keys [program]} (s/stage #'mulc-g {:dtype :float})
        literals (filter #(instance? Float %) (tree-seq coll? seq (nth program 2)))]
    (is (= [(Float/floatToRawIntBits (unchecked-float 0.1))] (mapv #(Float/floatToRawIntBits %) literals))))
  (is (= {:declined :literal-range :literal 1e40 :carrier 'float} (s/stage #'overflow-g {:dtype :float})))
  (is (nil? (:declined (s/stage #'overflow-g {:dtype :double})))))

(defn- lazy-jit [v & args] (let [y (apply v args)] (if (number? y) y (vec y))))
(def ^:private xf (mapv float (w/values 17 0)))
(def ^:private xd (w/values 17 0))

(deftest literal-route-declines
  ;; (i) A concrete method with only array parameters is walked once, without
  ;; an element dtype: a literal outside the broadcast body stays double.
  (is (= (lt/bits [(lazy-jit let-map-f (float-array xf))])
         (lt/bits [(mapv #(unchecked-float (* 0.1 (double %))) xf)])))
  (is (not= (lt/bits [(lazy-jit let-map-f (float-array xf))])
            (lt/bits [(mapv #(unchecked-float (* (float 0.1) %)) xf)])))
  (is (= {:declined :literal-route :case :definition-walk :literal 0.1 :carrier 'float :walker 'double}
         (s/stage #'let-map-f)))
  ;; ... and so does a scan seed, which the typed macros do not cast.
  (is (= (lt/bits [(mapv unchecked-float (rest (reductions #(+ %1 (double %2)) 0.0 xf)))])
         (lt/bits [(lazy-jit scan-f (float-array xf))])))
  (is (not= (lt/bits [(rest (reductions #(unchecked-float (+ %1 %2)) (float 0.0) xf))])
            (lt/bits [(lazy-jit scan-f (float-array xf))])))
  (is (= {:declined :literal-route :case :definition-walk :literal 0.0 :carrier 'float :walker 'double}
         (s/stage #'scan-f)))
  ;; (ii) A literal seed whose update is wider than the elements: the rule
  ;; folds in double, the lazy JIT stamps the seed float.
  (is (not= (reduce #(+ %1 (double %2)) 0.0 xf) (lazy-jit widened-fold (float-array xf))))
  (is (= {:declined :literal-route :case :seed :literal 0.0 :carrier 'double :walker 'float}
         (s/stage #'widened-fold)))
  (is (not= (reduce #(+ %1 (* 0.1 (double %2))) 0.0 xf) (lazy-jit alpha-d-fold 0.1 (float-array xf))))
  ;; A Double scalar times a float element is a mixed operation, refused
  ;; before the seed is compared.
  (is (= {:declined :operation :op 'raster.numeric/* :tags '[double float] :return-tag 'double}
         (s/stage #'alpha-d-fold)))
  ;; (iii) Arrays of two carriers: the walker narrows a literal used with the
  ;; double array to float (method-wide). The rule's fold is in double.
  (doseq [v [#'mixed-lit #'mixed-let]]
    (is (= 3.162000073939562 (lazy-jit @v (float-array xf) (double-array xd))) (str v))
    (is (= {:declined :literal-route :case :mixed-arrays :literal 0.1 :carrier 'double :walker 'float}
           (s/stage v)) (str v)))
  (is (= 3.162 (reduce #(+ %1 (* 0.1 %2)) 0.0 xd)))
  ;; (iv) A decimal literal over an integer array: the walker casts it to
  ;; long (zeros); the checked route does not reach staging.
  (is (= [0 0 0] (lazy-jit long-half (long-array [1 2 3]))))
  (is (= :checker (:declined (s/stage #'long-half))))
  ;; A decimal literal that meets a double value in a float method: the
  ;; walker narrows the call argument, the rule keeps it double.
  (is (= {:declined :literal-route :case :operand :literal 0.1 :carrier 'double :walker 'float}
         (s/stage #'scaled-sum {:dtype :float})))
  (is (nil? (:declined (s/stage #'scaled-sum {:dtype :double})))))

(deftest let-bound-literal-adapts-per-use
  ;; The rule multiplies h by a float element in float and by a double
  ;; element in double. The walker narrows h method-wide: case (iii).
  (let [lazy (lazy-jit both-carriers (float-array xf) (double-array xd))
        rule (+ (double (reduce #(unchecked-float (+ %1 (unchecked-float (* (float 0.1) %2)))) (float 0.0) xf))
                (reduce #(+ %1 (* 0.1 %2)) 0.0 xd))
        staged (with-redefs-fn {#'s/literal-route! (fn [& _])}
                 #(s/stage #'both-carriers))]
    (is (= {:declined :literal-route :case :mixed-arrays :literal 0.1 :carrier 'double :walker 'float}
           (s/stage #'both-carriers)))
    (is (= [rule] (ir/interpret (:program staged) [xf xd])))
    (is (not= lazy rule))
    (is (= #{:float :double}
           (set (keep #(when (and (seq? %) (= 'let-value (first %))) (nth % 2))
                      (tree-seq coll? seq (nth (:program staged) 2))))))))

(deftest outside-the-fragment-for-other-reasons
  ;; Comparisons are not admitted as region operations yet.
  (is (= {:declined :operation :op 'raster.numeric/> :tags '[float float] :return-tag 'boolean}
         (s/stage #'relu-map-g {:dtype :float})))
  ;; A literal-only map body meets nothing: double, against float rows.
  (is (= {:declined :carrier-change :kind :map :dtype :double :allocated :float}
         (s/stage #'const-map-g {:dtype :float})))
  ;; A Double scalar times a float element is a mixed operation, refused
  ;; before the seed is compared (the checker's carry is double, below).
  (is (= {:declined :operation :op 'raster.numeric/* :tags '[double float] :return-tag 'double}
         (s/stage #'alpha-fold-g {:dtype :float}))))

(defn- checker-carries
  "[kind seed carrier recurrence] of each fold and scan of v at dtype: the
  checker's type of the carry, and the carrier when it was typed by its
  recurrence (a literal seed), else nil."
  [v dtype]
  (let [out (volatile! [])]
    (letfn [(walk [n]
              (when (and (map? n) (:op n))
                (when-let [{:keys [kind carry recurrence]} (tc/array-region n)]
                  (when carry
                    (vswap! out conj [kind (:form (:init carry)) (inf/checked-node-tag carry) recurrence])))
                (doseq [k (:children n) :let [x (get n k)]]
                  (if (vector? x) (run! walk x) (walk x)))))]
      (walk (c/checked (r/resolve-deftm-var v {:dtype dtype :on-miss :self}))))
    @out))

(defn- adapted-carries
  "[seed checker-carrier adapted-carrier] of each literal-seeded carry that
  staging adapts."
  [v dtype]
  (let [seen (volatile! []) adapt c/adapt-literals]
    (with-redefs [c/adapt-literals
                  (fn [program opts]
                    (let [adapted (adapt program opts)]
                      (when-let [{:keys [slot literal]} (:carry opts)]
                        (when (some? literal)
                          (vswap! seen conj [literal ((:tags program) slot) ((:tags adapted) slot)])))
                      adapted))]
      (s/stage v {:dtype dtype}))
    @seen))

(deftest literal-seeded-carry-takes-its-recurrence
  ;; At the element carrier when the update closes there.
  (doseq [[v kind] [[#'max-fold-g :reduce] [#'max-scan-g :scan] [#'floor-fold-g :reduce]]
          d '[float double]]
    (is (= [[kind 0.0 d d]] (checker-carries v (keyword d))) (str v " " d)))
  (is (= '[[:reduce z float float]] (checker-carries #'let-fold-g :float)))
  ;; At the wider carrier the update gives it, checked once more.
  (doseq [v [#'alpha-fold-g #'widened-fold-g] d [:float :double]]
    (is (= '[[:reduce 0.0 double double]] (checker-carries v d)) (str v " " d)))
  ;; The importer never changes the carrier of a carry typed so.
  (doseq [v [#'max-fold-g #'max-scan-g #'floor-fold-g #'alpha-fold-g #'widened-fold-g
             #'seed-g #'let-fold-g #'halved-g #'scan-g #'mulc-fold-g #'addc-fold-g]
          d [:float :double]
          :let [typed (checker-carries v d) adapted (adapted-carries v d)]]
    (is (= (count typed) (count adapted)) (str v " " d))
    (doseq [[[_ _ checker recurrence] [_ before after]] (map vector typed adapted)
            :when recurrence]
      (is (= recurrence checker before after) (str v " " d))))
  ;; Not typed so: the checker types the literal operand of (n/* 0.1 xs) by
  ;; the [Double Float] method, which the importer narrows to float. The
  ;; carry keeps its seed's type and the importer decides float.
  (doseq [v [#'mulc-fold-g #'addc-fold-g]]
    (is (= '[[:reduce 0.0 double nil]] (checker-carries v :float)) (str v))
    (is (= '[[0.0 double float]] (adapted-carries v :float)) (str v)))
  ;; A seed that is not a literal keeps its own type: a Double parameter
  ;; and a float array have no max method.
  (is (= :checker (:declined (s/stage #'max-from-g {:dtype :float}))))
  (is (= '[[:reduce a double nil]] (checker-carries #'max-from-g :double)))
  ;; A literal seed whose update is double: the rule folds in double, the
  ;; lazy JIT stamps the seed float.
  (is (= {:declined :literal-route :case :seed :literal 0.0 :carrier 'double :walker 'float}
         (s/stage #'widened-fold-g {:dtype :float})))
  (is (nil? (:declined (s/stage #'widened-fold-g {:dtype :double})))))

(deftest integer-operands
  ;; (n/* 2 fold): the walker's [long T] method is a registered promotion of
  ;; [T T] (raster.numeric's mixed arithmetic), so the lazy JIT converts the
  ;; literal as the rule does.
  (doseq [d [:float :double]] (equals-lazy-jit #'int-scale-g d))
  ;; n/max has no [long T] method. The lazy JIT promotes at run time, by its
  ;; Number method; the walker's call is not the one the rule selects.
  (is (= (lt/bits [(float (max 3.0 (reduce #(unchecked-float (+ (double %1) (double %2))) (float 0.0) xf)))])
         (lt/bits [(int-max-g (float-array xf))])))
  (is (= (lt/bits [(max 3.0 (double (reduce + 0.0 xd)))]) (lt/bits [(int-max-g (double-array xd))])))
  (doseq [c '[float double]]
    (is (= {:declined :literal-route :case :integer-operand :literal 3 :carrier c
            :op 'raster.numeric/max :walker ['long c]}
           (s/stage #'int-max-g {:dtype (keyword c)}))
        (str c)))
  ;; The lazy JIT runs pow [float long], which rounds once to float. Like
  ;; [double long] below it is no registered promotion.
  (is (= (float (Math/pow (double (reduce #(unchecked-float (+ (double %1) (double %2))) (float 0.0) xf)) 2.0))
         (int-pow-g (float-array xf))))
  (is (= {:declined :literal-route :case :integer-operand :literal 2 :carrier 'float
          :op 'raster.numeric/pow :walker '[float long]}
         (s/stage #'int-pow-g {:dtype :float})))
  ;; At double the lazy JIT runs pow [double long], (Math/pow x (double n)).
  ;; It is not registered as a promotion of pow [double double], so the
  ;; program declines although the two would agree.
  (is (= (Math/pow (reduce + xd) 2.0) (int-pow-g (double-array xd))))
  (is (= {:declined :literal-route :case :integer-operand :literal 2 :carrier 'double
          :op 'raster.numeric/pow :walker '[double long]}
         (s/stage #'int-pow-g {:dtype :double}))))
