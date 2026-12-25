(ns raster.compiler.open-defects-test
  "Known defects of package C1a as executable claims
  (design/v0.3/package_C1a_consolidation.md). Each pins what the code does
  today and what the specification requires. A fix fails its claim here:
  move the required result into the owner's test and delete the claim."
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast reduce!]]
            [raster.math]
            [raster.numeric :as n]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as fixture]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.reverse :as rev]))

(defmacro defect
  "Finding `n`: `expr` gives `today`, the specification requires `required`."
  [n {:keys [today required]} expr]
  `(let [today# ~today seen# ~expr]
     (is (not= today# ~required) "a claim pins a difference")
     (is (= today# seen#) (str "Finding " ~n " changed. If it is fixed, move the claim to its owner."))))

(defn- outcome [f]
  (try (let [y (f)] (if (and (some? y) (.isArray (class y))) (vec y) y))
       (catch clojure.lang.ExceptionInfo e (or (:reason (ex-data e)) (:declined (ex-data e)) :ex-info))
       (catch Throwable e (symbol (.getSimpleName (class e))))))

(defn- maps
  "Identity-shaped maps in a chain over input `in` of extent `n`; each
  expression reads the element a."
  [in n outputs & expressions]
  (let [rows (mapv #(symbol (str "y" %)) (range (count expressions)))
        ids (mapv #(symbol (str "m" %)) (range (count expressions)))
        t (fixture/tensor [n])]
    (list 'soac-program
          {:inputs [in] :effects #{} :sizes (if (symbol? n) [n] [])
           :values (into {in t} (map #(vector % t)) rows)
           :equations (zipmap ids (repeat {:effects #{} :aliases {}}))}
          (mapv (fn [id row from e]
                  (list '= id [row] (list 'map {:index 'k :extent n} [from] []
                                          (list 'lambda '[a] (list 'region [] [e])))))
                ids rows (cons in rows) expressions)
          outputs)))

(def ^:private twice '(raster.numeric/+ a a))

(r/deftm versioned (All [T] [xs :- (Array T)] :- T (n/+ 3.0 (reduce! [a 0.0] [xs] (n/+ a xs)))))

(deftest redefinition
  (let [f (:fn (jvm/compile-staged #'versioned :dtype :double)) xs (double-array [1 2])]
    (is (= 6.0 (f xs) (versioned xs)))
    (binding [*ns* (the-ns 'raster.compiler.open-defects-test)]
      (eval '(r/deftm versioned (All [T] [xs :- (Array T)] :- T (n/+ 9.0 (reduce! [a 0.0] [xs] (n/+ a xs)))))))
    (is (= 12.0 (versioned xs)))
    ;; The contract is open: 12.0, or a refusal. Never the old answer.
    (defect 4 {:today 6.0 :required 12.0} (f xs))))

(deftest a-dropped-equation-hides-its-failure
  ;; round returns a long, which no double row holds.
  (let [p (maps 'x 1 '[x] '(raster.math/round a) 'a)]
    (defect 5 {:today [3.3] :required :result-carrier}
      (outcome #((jvm/compile-program p) (double-array [3.3]))))))

(deftest generated-names
  (let [works? (fn [pass n] (outcome #(do (pass (maps 'x n '[y1] twice twice)) :ok)))]
    (doseq [pass [fusion/fuse f/jvp rev/vjp]] (is (= :ok (works? pass 'n))))
    (doseq [[pass n] [[fusion/fuse 'i] [fusion/fuse 's0] [f/jvp 's0] [rev/vjp 'i] [rev/vjp 'd0]]]
      (defect 6 {:today :size :required :ok} (works? pass n)))
    (doseq [input ['a.b '&]]
      (defect 6 {:today 'CompilerException :required :ok}
        (outcome #(do (jvm/compile-program (maps input 'n '[y0] twice)) :ok))))))

(deftest a-constant-extent-beyond-the-jvm
  (let [n 2147483648
        p (list 'soac-program
                {:inputs [] :effects #{} :sizes [] :values {'y (fixture/tensor [n])}
                 :equations {'m {:effects #{} :aliases {}}}}
                [(list '= 'm '[y] (list 'map {:index 'k :extent n} [] [] '(lambda [] (region [] [1.0]))))]
                '[y])]
    (defect 7 {:today :compiles :required :declines}
      (let [f (jvm/compile-program p)] (if (fn? f) :compiles :declines)))))

(deftest a-literal-has-no-tangent
  (let [p (maps 'x 1 '[y0] '(raster.numeric/* a 2.0)) args [[##Inf] [1.0]]
        derivative #(let [d (first (last (ir/interpret % args)))] (if (Double/isNaN d) :nan d))]
    (is (= 2.0 (derivative (rev/vjp p))))
    (defect 8 {:today :nan :required 2.0} (derivative (f/jvp p)))))

(r/deftm halves [xs :- (Array long)] (broadcast [xs] (n/* 0.5 xs)))
(r/deftm sums (All [T] [xs :- (Array T) ys :- (Array T)] :- (Array T) (broadcast [xs ys] (n/+ xs ys))))

(deftest inherited-routes
  (defect 9 {:today [0 0] :required [0.5 1.5]} (outcome #(halves (long-array [1 3]))))
  (defect 9 {:today [11.0 22.0] :required :size}
    (outcome #(sums (double-array [1 2]) (double-array [10 20 30]))))
  ;; The second accumulator is dropped where it should be refused.
  (defect 9 {:today :defined :required :refused}
    (outcome #(binding [*ns* (the-ns 'raster.compiler.open-defects-test)]
                (eval '(r/deftm two-carries [xs :- (Array double)] :- Double
                         (reduce! [a 0.0 b 0.0] [xs] (n/+ a xs))))
                :defined))))
