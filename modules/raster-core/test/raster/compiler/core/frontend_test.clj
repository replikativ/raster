(ns raster.compiler.core.frontend-test
  "The way of a method through the typed program, the walker and the bytecode
  compiler."
  (:refer-clojure :exclude [aget alength aset])
  (:require [clojure.string :as str]
            [clojure.test :refer [are deftest is testing]]
            [raster.arrays :refer [aget alength aset]]
            [raster.compiler.core.frontend :as frontend]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.literals-generator-test :as generator]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.core :as raster :refer [deftm ftm defvalue]]
            [raster.numeric :as n]
            [raster.par :as par]))

(def ^:private here (the-ns 'raster.compiler.core.frontend-test))

(defn- marked [forms] (filter #(and (symbol? %) (:raster.type/binding (meta %))) (tree-seq coll? seq forms)))

(defn- binder-tags
  "What the checker tells of each binding of a source and what the walker makes
  of it, as [name kind tag]. A mark of its own follows a binding through the
  walk, which can rename and move it."
  [{:keys [params annotations body ns]}]
  (binding [*ns* ns]
    (let [{:keys [bindings] :as analyzed} (frontend/analyze-source body params annotations {})
          follow (fn follow [form]
                   (if (symbol? form)
                     (vary-meta form assoc ::binding (:raster.type/binding (meta form)))
                     (raster.compiler.core.macroexpand/walk-preserving-meta follow identity form)))
          walked (frontend/walk-analyzed (update analyzed :body (partial mapv follow))
                                         (inf/build-param-type-env params (mapv raster.compiler.core.types/annotation->tag annotations params)
                                                                   annotations))
          tags (into {} (keep #(when-let [id (and (symbol? %) (::binding (meta %)))] [id (:raster.type/tag (meta %))]))
                     (mapcat #(when (and (seq? %) ('#{let* loop*} (first %))) (take-nth 2 (second %)))
                             (tree-seq coll? seq walked)))]
      (is (empty? (marked walked)))
      (for [name (marked (:body analyzed)) :let [id (:raster.type/binding (meta name))] :when (contains? tags id)]
        [name (get bindings id) (get tags id)]))))

(deftest the-walker-takes-every-type-from-the-checker
  (let [results (for [seed (range 30000 30150)
                      :let [t (#'generator/random-tree seed)] :when (:kind (generator/the-rule t))
                      result (binder-tags (assoc generator/signature :body [(generator/source t)]
                                                 :ns (the-ns 'raster.compiler.core.literals-generator-test)))]
                  result)
        told (filter (comp (some-fn :tag :lit) second) results)]
    (is (empty? (take 3 (remove (fn [[_ {:keys [lit tag]} walked]] (= (or ({:decimal 'double :integer 'long} lit) tag) walked)) told))))
    (is (< 100 (count told)) (pr-str (count results)))))

;; Passes after the walk compare the two.
(deftest a-value-has-the-type-of-its-name
  (let [[[_ [n length m sum] & _]]
        (frontend/walk-source '[(let [n (clojure.core/alength xs) m (inc n)] m)] '[xs] '[(Array double)] {:source-ns here})]
    (is (= '[long long long long] (map (comp :raster.type/tag meta) [n length m sum])))))

(deftest names-that-shadow-keep-their-own-types
  (are [params annotations form told]
       (= told (map (fn [[name _ tag]] [name tag])
                    (binder-tags {:params params :annotations annotations :body [form] :ns here})))
    '[x] '[Double] '(let [y x] (let [y nil] x)) '[[y double] [y nil]]
    '[x b] '[Double Boolean] '(let [y (if b x nil)] y) '[[y nil]]
    '[x] '[Float] '(let [y (n/+ x 1.0)] (let [y (alength (double-array 2))] (n/+ y 1))) '[[y float] [y long]]
    '[x o] '[Double nil] '(let [w (.someUnknownMethod o) z (n/* x 2.0)] z) '[[w nil] [z double]]))

(deftm shadowed-by-parameter [x :- (Array float), m :- Long]
  (let [f (fn [x] (inc x)) r (reify clojure.lang.IFn (invoke [this x] (dec x)))] [(f m) (r m)]))

(deftest a-parameter-hides-a-name-around-it
  (is (= [6 4] (shadowed-by-parameter (float-array 1) 5))))

(defn- reported [thunk]
  (let [out (java.io.StringWriter.)] (binding [*err* out] (thunk)) (str out)))

(deftest what-is-undecided-is-written-and-reported-with-boxed-dispatch
  (let [walk #(frontend/walk-source '[(n/+ (o) 0.1)] '[o x] '[nil Float] {:source-ns here})]
    (is (= 0.1 (last (first (walk)))))
    (is (= "" (reported walk)))
    (is (str/includes? (reported #(binding [raster/*warn-on-boxed-dispatch* true] (walk)))
                       "Undecided literal in `raster.numeric/+` — beside-unknown"))))

(deftest a-failure-inside-the-checker-names-the-form
  (let [cause (Exception. "inside")
        form '(n/+ x 1.0)
        fail (fn [_] {:failures [{:failure :exception :form form :cause cause}]})]
    (with-redefs [typed-program/check-program fail]
      (doseq [run [#(frontend/analyze-source [form] '[x] '[Double] {:source-ns here})
                   #(raster/jit-walk-with-tc [form] '[x] '[double] '[Double] here 'double)
                   #(macroexpand-1 '(raster.core/ftm [x :- Double] (n/+ x 1.0)))
                   #(macroexpand-1 '(raster.core/defn* f [x] (n/+ x 1.0)))]]
        (let [failure (try (run) nil (catch Throwable e (last (filter ex-data (take-while some? (iterate ex-cause e))))))]
          (is (= {:reason :raster/bug :form form} (ex-data failure)))
          (is (identical? cause (ex-cause failure)))
          (is (str/includes? (ex-message failure) (pr-str form))))))))

(deftest an-annotation-that-does-not-take-the-operands-tells-nothing
  ;; The annotation of `swap!` takes no plain `clojure.lang.Atom`.
  (doseq [[form expected] '[[(swap! state conj 1) [1]] [(let [s (atom {})] (swap! s assoc :a 1)) {:a 1}] [(reset! state 2) 2]]]
    (let [{:keys [result undecided]} (frontend/analyze-source [form] '[state] '[clojure.lang.Atom] {:source-ns here})]
      (is (= [{:unknown :undeclared} []] [result undecided]) (pr-str form)))
    (is (= expected ((binding [*ns* here] (eval (list `deftm (gensym "stateful") '[state :- clojure.lang.Atom] form))) (atom []))))))

(deftest a-source-is-checked-once
  (let [checks (atom 0) check typed-program/check-program]
    (with-redefs [typed-program/check-program (fn [method] (swap! checks inc) (check method))]
      (eval `(deftm ~'checked-once [~'x :- ~'Double ~'m :- ~'Long] :- ~'Double
               (reduce (ftm [~'a :- ~'Double ~'b :- ~'Double] :- ~'Double (n/+ ~'a ~'b)) ~'x [~'x 1.0])))
      (is (= 0 @checks))
      (is (= 5.0 ((resolve 'checked-once) 2.0 1)))
      (is (= 1 @checks)))))

;; ================================================================
;; Keyword reads
;; ================================================================

(defvalue Reading [value :- Double, count :- Long])
(deftm reading [x :- Double] :- Reading (if (n/< x 0.0) nil (->Reading x 3)))
(deftm read-parameter [r :- Reading, x :- Double] (:value r))
(deftm read-result [x :- Double] (:value (reading x)))
(deftm read-into-vector [x :- Double] [(:count (reading x))])
(deftm read-with-default [r :- Reading, x :- Double] (let [v (:value r 2.0)] (n/* v x)))
(deftm read-guarded [r :- Reading, x :- Double] (if (nil? r) x (:value r)))

(deftest a-number-field-of-nil-is-an-error
  (is (= [1.5 1.5 [3] 6.0 1.5]
         [(read-parameter (->Reading 1.5 3) 0.0) (read-result 1.5) (read-into-vector 1.5)
          (read-with-default (->Reading 1.5 3) 4.0) (read-guarded (->Reading 1.5 3) 0.0)]))
  (is (thrown? NullPointerException (read-parameter nil 0.0)))
  (is (thrown? NullPointerException (read-result -1.0)))
  (is (thrown? NullPointerException (read-into-vector -1.0)))
  (is (= [8.0 7.0] [(read-with-default nil 4.0) (read-guarded nil 7.0)])))

;; ================================================================
;; Local functions
;; ================================================================

(deftm mutual [x :- Float, m :- Long]
  (letfn [(even [n] (if (n/== n 0) (n/* 0.1 x) (odd (dec n))))
          (odd [n] (if (n/== n 0) x (even (dec n))))]
    [(even m) (odd m)]))
(deftm self-recursive [m :- Long, x :- Double]
  ((fn factorial [n] (if (n/< n 2) 1 (n/* n (factorial (dec n))))) m))
(deftm chosen [i :- Long, x :- Float]
  (case i 0 (n/* 0.1 x) (1 2) x 0.5))

(deftest local-functions-and-case-run
  (is (= [(float (* (float 0.1) (float 3))) (float 3)] (mutual (float 3) 4)))
  (is (= [(float 3) (float (* (float 0.1) (float 3)))] (mutual (float 3) 3)))
  (is (= 120 (self-recursive 5 0.0)))
  (is (= [(float (* (float 0.1) (float 3))) (float 3) (float 3) (float 0.5)]
         (map #(chosen % (float 3)) (range 4)))))

(def ^:private tenth (ftm [x :- Float] :- Float (n/* 0.1 x)))
(def ^:private total (ftm [x :- Double, y :- Double] :- Double (n/+ x y)))
(def ^:private scaled-read (ftm [xs :- (Array float), i :- Long] (n/* 0.1 (aget xs i))))
(defn- scaling [k] (ftm [x :- Float] (n/* 0.1 (n/* k x))))
(deftm folded [x :- Float, m :- Long]
  (reduce (ftm [a :- Float, b :- Float] :- Float (n/* 0.1 (n/+ a b))) [x x]))
;; The function is part of a method, so the bytecode compiler makes it.
(deftm first-tenth [k :- Float] (ftm [xs :- (Array float)] :- Float (n/* k (n/* 0.1 (aget xs 0)))))
(deftm mapped [xs :- (Array float)] :- (Array float)
  (par/map [i (alength xs)] (n/* 0.1 (aget xs i))))

(deftest a-plain-call-of-an-ftm-runs-its-typed-body
  (let [tenth-of #(float (* (float 0.1) (float %)))]
    (are [expected actual] (let [v actual] (and (= expected v) (= (class expected) (class v))))
      (tenth-of 3) (tenth (float 3))
      (tenth-of 3) (tenth 3)
      6.0 (reduce total [1 2 3])
      (tenth-of 4) (scaled-read (float-array [3 4]) 1)
      (tenth-of 2) (folded (float 1) 1)
      (tenth-of 3) ((first-tenth (float 1)) (float-array [3]))
      ;; An unknown k leaves both literals and calls to the values.
      0.6000000000000001 ((scaling (float 2)) (float 3)))
    (is (= (map tenth-of [1 2 3]) (seq (mapped (float-array [1 2 3])))))
    (testing "other arguments go to the source, which dispatches on them"
      (is (= 5/2 (total 1/2 2)))
      (is (= 0.30000000000000004 (scaled-read (object-array [3.0]) 0))))))

(deftm count-up [i :- Integer] :- Long (loop [j i k 0] (if (< k 2) (recur (inc j) (inc k)) j)))
(deftm sum-of [xs :- (Array int)] :- Long
  (loop [i 0 sum 0] (if (< i (alength xs)) (recur (inc i) (n/+ sum (aget xs i))) sum)))
(deftm host-sum-of [xs :- (Array int)] :- Long
  (loop [i 0 sum 0] (if (< i (clojure.core/alength xs)) (recur (inc i) (+ sum (aget xs i))) sum)))
(deftm largest [xs :- (Array int)] :- Long
  (loop [i 0 best 0] (if (< i (alength xs)) (recur (inc i) (if (n/> (aget xs i) best) (aget xs i) best)) best)))
(deftm cells [a :- String b :- String] :- Long (* (count a) (count b)))
(deftm doubled [xs :- (Array int)] (aset xs 0 2) xs)

(deftest an-integer-literal-makes-an-int-no-narrower-than-clojure-does
  (let [top Integer/MAX_VALUE, xs (int-array [top top top]), text (apply str (repeat 65536 "a"))]
    (is (= 2147483649 (count-up (int top))))
    (is (= 6442450941 (sum-of xs) (host-sum-of xs)))
    (is (= 2147483647 (largest xs)))
    (is (= 4294967296 (cells text text)))
    (is (= [2 top top] (vec (doubled xs))))))
