(ns raster.compiler.ir.ordered-test
  (:require [clojure.test :refer [deftest is]]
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
             [:precision (with-facts (assoc-in facts [:values 'y :dtype] :float))]
             [:effect (with-facts (assoc-in facts [:equations 'a :aliases] {'y 't0}))]
             [:shape (with-facts (assoc-in facts [:values 'y :shape] [3]))]
             [:operand (list tag facts [fold eq] outs)]
             [:outputs (list tag facts body '[missing])]
             [:fold (replace-op 1 #(assoc-in % [1 :order] :tree))]
             [:fold (replace-op 1 #(assoc-in % [1 :accumulators] '[b a]))]
             [:domain (replace-op 1 #(assoc-in % [1 :algebra] [{}]))]
             [:capture (replace-op 0 #(assoc % 3 '[t0]))]
             [:grammar (region '(lambda [x] (region [] [(clojure.core/+ x x)])))]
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
    (is (= :local-type (reason (program :double (float 1)))))
    (is (= :literal (reason (program :float 1.0))))
    (is (thrown? Exception (ir/interpret p [[1.0]])))
    (let [out (ffirst (ir/interpret p [[Float/MAX_VALUE]]))]
      (is (instance? Float out))
      (is (= Float/POSITIVE_INFINITY out)))))
