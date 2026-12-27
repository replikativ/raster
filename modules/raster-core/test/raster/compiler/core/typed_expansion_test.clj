(ns raster.compiler.core.typed-expansion-test
  "The expansion of a typed program, read from its source: macros, lexical
  names and the forms that stay."
  (:require [clojure.string :as str]
            [clojure.test :refer [are deftest is testing]]
            [clojure.walk :as walk]
            [raster.core :as r :refer [broadcast ftm reduce!]]
            [raster.par :as par]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.typed-source :as typed-source]))

(def ^:private here (ns-name *ns*))

(defn- expand
  ([form] (expand form #{}))
  ([form locals]
   (first (typed-source/source (typed-program/check-expression (zipmap locals (repeat nil)) form here)))))

(def ^:private calls (atom []))
(defmacro noted [x] (swap! calls conj x) x)
(defmacro scope [] (vec (sort (map name (keys &env)))))
(defmacro hinted [s] (some-> &env (get s) .tag str))
(defmacro refuses [& _] (throw (IllegalArgumentException. "refused")))
(defmacro self [& _] &form)

(deftest the-closed-core
  (are [form out] (= out (expand form))
    '(let [a 1] a) '(let* [a 1] a)
    '(when a b) '(if a (do b))
    '(-> a (f 1) (.g 2)) '(.g (f a 1) 2)
    '(dotimes [i (-> n f)] (when i a)) '(dotimes [i (f n)] (if i (do a)))
    '(par/reduce a (-> 0 f) i n (-> a (g i))) '(par/reduce a (f 0) i n (g a i))
    '(ftm [a :- Double] :- Double (-> a f)) '(ftm [a :- Double] :- Double (f a))
    '(broadcast [xs] :length (-> n f) (-> xs f)) '(broadcast [xs] :length (f n) (f xs))
    '(reduce! [a (-> 0 f)] [xs] (-> a (g xs))) '(reduce! [a (f 0)] [xs] (g a xs))
    '(new Foo (-> a f)) '(new Foo (f a))
    '(. a (m (-> b f))) '(. a (m (f b)))))

(deftest macros-see-the-lexical-names
  (is (= ["a" "x"] (expand '(scope) '#{a x})))
  (are [form names] (= names (filterv string? (tree-seq coll? seq (expand form '#{x}))))
    '(let [a (scope) b 1] 2) ["x"]
    '(let [a 1 b (scope)] 2) ["a" "x"]
    '(let [a 1] (scope)) ["a" "x"]
    '(loop [a 1] (scope)) ["a" "x"]
    '((fn g [a & more] (scope))) ["a" "g" "more" "x"]
    '(letfn [(g [a] (scope))] 1) ["a" "g" "x"]
    '(try 1 (catch Exception e (scope)) (finally (scope))) ["e" "x" "x"]
    '(dotimes [i 3] (scope)) ["i" "x"]
    '(par/reduce a 0 i 3 (scope)) ["a" "i" "x"]
    '(ftm [a :- Double] (scope)) ["a" "x"]
    '(par/contract out [[i 2]] [[k 2] [l 4]] (f (scope))
                   :stages [{:axis k :extent 2 :dtype :float :lift (* inner (scope))} {:axis l :extent 4 :dtype :int}]
                   :epilogue {:acc v :expr (g v (scope))})
    ["i" "k" "l" "x" "_" "i" "inner" "k" "x" "_" "i" "v" "x"]
    '(reify Runnable (run [this] (scope))) ["this" "x"])
  (is (= "double" (last (expand (list 'let [(with-meta 'a {:tag 'double}) 1] '(hinted a))))))
  (is (nil? (expand '(hinted a))) "no names at all"))

(deftest a-local-hides-a-macro
  (are [form out] (= out (expand form))
    '(let [when f] (when a b)) '(let* [when f] (when a b))
    '(fn [->] (-> 1 g)) '(fn* ([->] (-> 1 g)))
    '((fn broadcast [xs] (broadcast [xs] (-> 1 g)))) '((fn* broadcast ([xs] (broadcast [xs] (g 1))))))
  (is (= '(when a b) (expand '(when a b) '#{when}))))

(deftest each-call-expands-once
  (reset! calls [])
  (expand '(let [a (noted 1)]
             (case a (1 2 3) (noted 2) (noted 3))
             (loop [i (noted 4)] (when (< i 3) (recur (noted 5))))
             {(noted 6) (noted 7)}
             #{(noted 8) (noted 9)}
             #{[(noted 10)]}))
  (is (= (range 1 11) (sort @calls))))

(deftest quoted-data-is-data
  (are [form] (= form (expand form))
    ''(let [a 1] (when a b))
    '(var when)
    '(f '{(when a) b})))

(deftest refused-and-malformed-forms-stay
  (are [form] (= form (expand form))
    '(refuses (noted 1))
    '(self 1)
    '(let [a] (when a b))
    '(let* [a 1 b] (when a b))
    '(fn* a (when a b))
    '(par/reduce a 0 i)
    '(reduce! [a 0 b 1] [xs] (when a b))
    '(par/contract out [[i m]] [[k n]] (when a b) :stages [{:axis j :extent n :dtype :float}])
    '(try (when a b) (finally c) (catch E e d))
    '(try (when a b) (finally c) (finally d))
    '(try (when a b) (catch E))
    '(try (when a b) (catch E e c) d)
    '(. (when a b) -field c)
    '(. (when a b) (method) c)
    '(. a 1)))

;; ---- every form that stays -----------------------------------------

(def ^:private kept
  "A form of every kind that stays, with every count of arguments it takes."
  '[(dotimes [i n] a)
    (ftm [a :- Double] :- Double a)
    (broadcast [xs] a) (broadcast [xs] :length n a)
    (reduce! [a b] [xs] c) (r/scan [a b] [xs] c) (r/stencil! [out] n c) (r/muladd a b)
    (par/map [i n] a) (par/map [i n] :like xs a)
    (par/map! out i n nil a) (par/pmap i n nil a) (par/map2! out xs i n nil a b) (par/map-void! i n a)
    (par/reduce a b i n c) (par/scan out a b i n nil c) (par/scan-exclusive out a b i n nil c)
    (par/stencil! out [xs] r b nil i n a) (par/butterfly! re im i n wr wi b)
    (par/scatter! out src index n) (par/scatter! out src index n m) (par/gather out src index n) (par/gather out src index n m)
    (par/rng-fill! seeds n b) (par/active-ids! ids count n b) (par/collect! count out a) (par/collect! count out a ids b)
    (par/reduce-by-key out ks vs n +) (par/atomic-add! out i a)
    (par/product-reduce! [out] [[a b :element]] [[j m]] i n [] [c] [[l r]] [] [l] {})
    (par/product-reduce! [nil out] [[a b :double] [c d :long]] [] i n [] [e i] [[l r] [p q]] [] [l q] {})
    (par/segmented-fold-map! [out] [[j m]] i n [[a b :element m c]] [d])
    (par/contract out [[i m] [j l]] [[k n]] a) (par/contract out [] [[k n]] a :combine + :init b)
    (par/contract out [[i m]] [[k n] [l 4]] a
                  :stages [{:axis k :extent n :dtype :float :init 0.0 :lift (* inner (aget b _))} {:axis l :extent 4 :dtype :int}]
                  :epilogue {:acc v :expr (g v (aget b _) i) :operands [{:sym b :map {:groups [[[i m]]]}}]})])

(deftest a-form-keeps-all-its-arguments
  (testing "every macro of an array form that stays is here"
    (is (= (into #{} (keep (fn [[s v]] (when (:macro (meta v)) s))) (ns-interns 'raster.par))
           (set (for [[head] kept :when (= "par" (namespace head))] (symbol (name head)))))))
  (doseq [[head & arguments :as form] kept]
    (is (= form (expand form)))
    (doseq [i (range (count arguments))
            :let [[before [argument & after]] (split-at i arguments)]
            changed [(list* head (concat before after)) (list* head (concat before [argument argument] after))]]
      (is (= changed (expand changed))))))

(deftest a-contraction-reads-its-arrays-decoded
  (are [written read] (= read (walk/postwalk #(if (symbol? %) (symbol (str/replace (str %) #"_α_\d+" "1")) %) (expand written '#{a out s})))
    '(par/contract out [[i 2]] [[k 3]] (let [s (aget a k)] (f s i)) :decode {a (-> x (- s))})
    '(par/contract out [[i 2]] [[k 3]] (let* [s1 (clojure.core/- (clojure.core/aget a k) s)] (f s1 i)))
    '(par/contract out [[i 2]] [[when 3]] (g (when a b) (s (aget a when))) :decode {a (when x s)})
    '(par/contract out [[i 2]] [[when 3]] (g (when a b) (s (when (clojure.core/aget a when) s))))
    '(par/contract out [[i 2]] [[k 3]] (aget a k) :init :decode)
    '(par/contract out [[i 2]] [[k 3]] (aget a k) :init :decode)
    ;; A name of the body or of an axis is not the array, nor a Var.
    '(par/contract out [[i 2]] [[count 3]] ((fn* ([a] (aget a count))) (aget a 0)) :decode {a (g x)} :init 1)
    '(par/contract out [[i 2]] [[count 3]] ((fn* ([a1] (clojure.core/aget a1 count))) (g (clojure.core/aget a 0))) :init 1)))

(deftest a-form-its-macro-refuses-is-not-expanded
  (are [form] (= form (expand form))
    '(par/collect! count out a (-> b f))
    '(par/collect! count (-> b f))
    '(par/collect! count)
    '(par/map! out i n nil (-> a f) b)
    '(par/gather out src (-> a f))))

(deftest metadata-stays
  (let [form (with-meta (list 'when 'a (with-meta '(-> b f) {:line 7 :raster.type/tag 'float}))
               {:line 3 :raster.type/element 'double})
        [_ _ [_ inner] :as out] (expand form)]
    (is (= {:line 3 :raster.type/element 'double} (meta out)))
    (is (= {:line 7 :raster.type/tag 'float} (meta inner))))
  (is (= {:line 5} (meta (expand (with-meta '(par/reduce a 0 i n a) {:line 5}))))))

(deftest collections-evaluate-in-their-order
  (let [m (apply array-map (mapcat (fn [i] [(list '-> i 'f) i]) (range 20)))]
    (is (= (map (fn [i] [(list 'f i) i]) (range 20)) (seq (expand m)))))
  (testing "keys that become the same expression are both evaluated"
    (let [[op bindings m] (expand '{(-> 1 f) a (f 1) b})]
      (is (= 'let* op))
      (is (= '[(f 1) a (f 1) b] (take-nth 2 (rest bindings))))
      (is (= (partition 2 (take-nth 2 bindings)) (map seq m)))))
  (testing "a set holds the expanded parts"
    (is (= '#{a 1 b} (expand '#{a 1 (-> b)})))
    (is (= {:line 3} (meta (expand (with-meta '#{a (-> b)} {:line 3})))))
    (let [[op bindings s] (expand '#{(-> 1 f) (f 1)})]
      (is (= 'let* op))
      (is (= '[(f 1) (f 1)] (take-nth 2 (rest bindings))))
      (is (= (set (take-nth 2 bindings)) s)))))
