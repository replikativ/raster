(ns raster.compiler.ir.ordered-test
  (:require [clojure.test :refer [deftest is]]
            [raster.numeric]
            [raster.compiler.ir.ordered :as ir]))

(defn tensor [shape]
  {:kind :tensor :dtype :double :shape shape :effects #{} :representation {:kind :plain}})

(defn example [n]
  (list 'soac-program
        {:inputs '[t0] :effects #{}
         :values {'t0 (tensor [n]) 'y (tensor [n]) 'total (tensor []) 'prior (tensor [])}
         :equations (zipmap '[a b] (repeat {:effects #{} :aliases {}}))}
        [(list '= 'a '[y]
               (list 'map {:index 's0 :extent n} '[t0] []
                     '(lambda [x] (region [(let-value sq :double (raster.numeric/* x x))]
                                          [(raster.numeric/+ sq x)]))))
         (list '= 'b '[total prior]
               (list 'reduce {:index 'i :extent n :order :left
                              :identities [0.0 -0.0] :dtypes [:double :double]
                              :accumulators '[a b]} '[y] []
                     '(lambda [a b x] (region [] [(raster.numeric/+ a x) a]))))]
        '[y total prior]))

(defn maps
  "Maps in a chain over input `in` of extent `n`; each expression reads
  the element a."
  [in n outputs & expressions]
  (let [rows (mapv #(symbol (str "y" %)) (range (count expressions)))
        ids (mapv #(symbol (str "m" %)) (range (count expressions)))
        t (tensor [n])]
    (list 'soac-program
          {:inputs [in] :effects #{} :sizes (if (symbol? n) [n] [])
           :values (into {in t} (map #(vector % t)) rows)
           :equations (zipmap ids (repeat {:effects #{} :aliases {}}))}
          (mapv (fn [id row from e]
                  (list '= id [row] (list 'map {:index 'k :extent n} [from] []
                                          (list 'lambda '[a] (list 'region [] [e])))))
                ids rows (cons in rows) expressions)
          outputs)))

(defn- reason [p]
  (try (ir/validate! p) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(deftest left-fold
  (is (= [[2.0 6.0 12.0] 20.0 8.0] (ir/interpret (example 3) [[1.0 2.0 3.0]])))
  (let [[ys a b] (ir/interpret (example 0) [[]])]
    (is (empty? ys))
    (is (zero? (Double/doubleToRawLongBits a)))
    (is (= Long/MIN_VALUE (Double/doubleToRawLongBits b))))
  (doseq [args [[] [[1.0]] [[1 2]] [[1.0 2.0] []]]]
    (is (thrown? Exception (ir/interpret (example 2) args)))))

(deftest adversarial-boundaries
  (let [[tag facts [eq fold :as body] outs] (example 2)
        with-facts #(list tag % body outs)
        replace-op (fn [i f]
                     (let [[op id ids operation] (body i)]
                       (list tag facts (assoc body i (list op id ids (apply list (f (vec operation))))) outs)))
        region #(replace-op 0 (fn [op] (assoc op 4 %)))]
    (doseq [[expected p]
            [[:facts (with-facts (assoc facts :effects #{:io}))]
             [:facts (with-facts (assoc-in facts [:values 'y :ownership] :borrowed))]
             [:facts (with-facts (assoc-in facts [:values 't0 :placement] :device))]
             [:carrier (with-facts (assoc-in facts [:values 'y :dtype] :float))]
             [:effect (with-facts (assoc-in facts [:equations 'a :aliases] {'y 't0}))]
             [:shape (with-facts (assoc-in facts [:values 'y :shape] [3]))]
             [:operand (list tag facts [fold eq] outs)]
             [:outputs (list tag facts body '[missing])]
             [:fold (replace-op 1 #(assoc-in % [1 :order] :tree))]
             [:fold (replace-op 1 #(assoc-in % [1 :accumulators] '[b a]))]
             [:domain (replace-op 1 #(assoc-in % [1 :algebra] [{}]))]
             [:capture (replace-op 0 #(assoc % 3 '[t0]))]
             [:grammar (region '(lambda [x] (region [] [((raster.numeric/+ x x) x)])))]
             [:operation (region '(lambda [x] (region [] [(clojure.core/+ x x)])))]
             [:operation (region '(lambda [x] (region [] [(clojure.core/str x x)])))]
             [:operation (region '(lambda [x] (region [] [(raster.numeric/no-such-op x x)])))]
             [:operation (region '(lambda [x] (region [] [(raster.numeric/< x x)])))]
             [:operation (region '(lambda [x] (region [] [(java.lang.Math/sqrt x)])))]
             [:operation-dtype (region '(lambda [x] (region [] [(raster.numeric/bit-and x x)])))]
             [:arity (region '(lambda [x] (region [] [(raster.numeric/- x)])))]
             [:arity (region '(lambda [x] (region [] [(raster.numeric/sqrt x x)])))]
             [:arity (region '(lambda [x] (region [] [(select x x)])))]
             [:unbound (region '(lambda [x] (region [] [y])))]
             [:unbound (region '(lambda [x] (region [(let-value z :double z)] [z])))]
             [:shadow (region '(lambda [x] (region [(let-value x :double x)] [x])))]
             [:arity (region '(lambda [x] (region [] [x x])))]]]
      (is (= expected (reason p)) (pr-str p)))))

(deftest precision-boundaries
  (let [facts {:inputs '[x] :effects #{}
               :values (zipmap '[x y] (repeat (assoc (tensor [1]) :dtype :float)))
               :equations {'a {:effects #{} :aliases {}}}}
        program (fn [tag v]
                  (list 'soac-program facts
                        [(list '= 'a '[y]
                               (list 'map {:index 'i :extent 1} '[x] []
                                     (list 'lambda '[x]
                                           (list 'region
                                                 [(list 'let-value 'z tag (list 'raster.numeric/+ 'x v))]
                                                 '[(raster.numeric/+ z x)]))))]
                        '[y]))
        p (program :float (float 1))]
    (is (= :carrier (reason (program :double (float 1)))))
    (is (= :carrier (reason (program :float 1.0))))
    (is (thrown? Exception (ir/interpret p [[1.0]])))
    (let [out (ffirst (ir/interpret p [[Float/MAX_VALUE]]))]
      (is (instance? Float out))
      (is (= Float/POSITIVE_INFINITY out)))))

(defn quotients
  "q = (x - y) / y elementwise, then r = fold a <- a / q - q from 1."
  [dtype n]
  (let [v (assoc (tensor [n]) :dtype dtype) s (assoc (tensor []) :dtype dtype)]
    (list 'soac-program
          {:inputs '[x y] :effects #{} :values {'x v 'y v 'q v 'r s}
           :equations (zipmap '[a b] (repeat {:effects #{} :aliases {}}))}
          [(list '= 'a '[q]
                 (list 'map {:index 'i :extent n} '[x y] []
                       (list 'lambda '[x y]
                             (list 'region [(list 'let-value 'd dtype '(raster.numeric/- x y))]
                                   '[(raster.numeric// d y)]))))
           (list '= 'b '[r]
                 (list 'reduce {:index 'i :extent n :order :left :identities [(ir/literal dtype 1)]
                                :dtypes [dtype] :accumulators '[a]} '[q] []
                       '(lambda [a q] (region [] [(raster.numeric/- (raster.numeric// a q) q)]))))]
          '[q r])))

(deftest subtraction-and-division
  ;; Oracle: clojure.core in double, rounded once to float. Double rounding
  ;; is innocuous for one IEEE +, -, * or / on float operands.
  (doseq [dtype [:double :float]
          :let [cast (partial ir/literal dtype)
                op (fn [f a b] (cast (f (double a) (double b))))
                x (mapv cast [0.75 -1.5 2.0 0.3 0.0])
                y (mapv cast [1.25 1e-3 -0.5 3.0 -4.0])
                q (mapv #(op / (op - %1 %2) %2) x y)
                r (reduce #(op - (op / %1 %2) %2) (cast 1) q)
                [q' r'] (ir/interpret (quotients dtype 5) [x y])]]
    (is (= (map #(Double/doubleToRawLongBits %) q) (map #(Double/doubleToRawLongBits %) q')) (pr-str dtype q'))
    (is (= r r'))
    (is (every? #(instance? (if (= dtype :float) Float Double) %) (conj q' r')))))

(defn roots
  "An admitted operation that has no derivative rule."
  [n]
  (list 'soac-program
        {:inputs '[x] :effects #{} :values {'x (tensor [n]) 'y (tensor [n])}
         :equations {'a {:effects #{} :aliases {}}}}
        [(list '= 'a '[y] (list 'map {:index 'i :extent n} '[x] []
                                '(lambda [x] (region [] [(raster.numeric/sqrt x)]))))]
        '[y]))

(deftest admitted-without-derivative-rule
  (let [p (roots 3)]
    (is (= [[0.0 2.0 (Math/sqrt 2.0)]] (ir/interpret p [[0.0 4.0 2.0]])))
    (is (NaN? (ffirst (ir/interpret p [[-1.0 1.0 1.0]]))))))
