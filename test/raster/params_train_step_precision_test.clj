(ns raster.params-train-step-precision-test
  (:require [clojure.test :refer [deftest is]]
            [raster.params :as params]
            [raster.numeric :as n]))

(params/defmodel mixed-precision-loss
  [w :- (Params (HMap :mandatory {:single (Param (Array float))
                                 :double (Param (Array double))
                                 :frozen (Frozen (Array float))}))]
  :- Double
  (let [x (double (aget (:single w) 0))
        y (aget (:double w) 0)]
    (n/+ (n/* x x) (n/* y y))))

(deftest generated-optimizer-casts-scalars-to-each-parameter-leaf
  (doseq [optimizer [:sgd :adam]]
    (let [weights {:single (float-array [2.0]) :double (double-array [3.0])
                   :frozen (float-array [7.0])}
          step (params/compile-train-step #'mixed-precision-loss {:optimizer optimizer})
          state ((:init-state step) weights)
          loss (case optimizer
                 :sgd ((:train-fn step) weights 100.0 0.125)
                 :adam ((:train-fn step) weights (:m state) (:v state)
                        100.0 0.125 0.9 0.999 1.0e-8 (long 1)))]
      (is (= 13.0 loss))
      (is (= [7.0] (vec (:frozen weights))))
      (is (= (class (float-array 0)) (class (:single weights))))
      (is (= (class (double-array 0)) (class (:double weights))))
      (case optimizer
        :sgd (do (is (= [1.5] (vec (:single weights))))
                 (is (= [2.25] (vec (:double weights)))))
        :adam (do (is (< (Math/abs (- 1.875 (double (aget ^floats (:single weights) 0)))) 1.0e-6))
                  (is (< (Math/abs (- 2.875 (aget ^doubles (:double weights) 0))) 1.0e-8))
                  (doseq [[role single-value double-value] [[:m 0.4 0.6] [:v 0.016 0.036]]]
                    (let [single (get-in state [role :single])
                          double-values (get-in state [role :double])]
                      (is (= (class (float-array 0)) (class single)))
                      (is (= (class (double-array 0)) (class double-values)))
                      (is (< (Math/abs (- single-value (double (aget ^floats single 0)))) 1.0e-6))
                      (is (< (Math/abs (- double-value (aget ^doubles double-values 0))) 1.0e-12)))))))))

(params/defmodel qualified-loss
  [w :- (Params (HMap :mandatory {:k/w (Param (Array double))
                                  :q/w (Param (Array double))}))]
  :- Double
  (n/- (aget (:k/w w) 0) (aget (:q/w w) 0)))

(deftest qualified-fields-through-training
  (let [w {:k/w (double-array [5.0]) :q/w (double-array [2.0])}
        step (params/compile-train-step #'qualified-loss {:optimizer :sgd})]
    (is (= 3.0 (qualified-loss w)))
    (is (= 3.0 ((params/compile-aot #'qualified-loss) w)))
    (let [[loss grad] ((params/value+grad #'qualified-loss) w)]
      (is (= 3.0 loss))
      (is (= [1.0] (vec (:k/w grad))))
      (is (= [-1.0] (vec (:q/w grad)))))
    (is (= 3.0 ((:train-fn step) w 100.0 0.125)))
    (is (= [4.875] (vec (:k/w w))))
    (is (= [2.125] (vec (:q/w w))))))

(deftest packed-factory-is-owned-by-its-defining-namespace
  (let [names (repeatedly 2 #(gensym "packed_test_"))
        owners (mapv create-ns names)
        leaves '[{:sym value :type (Array double)}]
        make-factory (fn [owner] (:factory (params/gen-container-class! 'Box leaves owner)))]
    (try
      (doseq [owner owners] (binding [*ns* owner] (refer 'clojure.core)))
      (let [[a b] (mapv make-factory owners)
            x (double-array [1.0])]
        (is (identical? a (make-factory (first owners))))
        (is (not= (class (a x)) (class (b x))))
        (is (thrown? clojure.lang.ExceptionInfo
                     (params/gen-container-class! 'Box '[{:sym value :type (Array float)}] (first owners))))
        (with-redefs-fn {(ns-resolve (first owners) '->Box) identity}
          #(is (thrown? clojure.lang.ExceptionInfo (make-factory (first owners))))))
      (finally (doseq [n names] (remove-ns n))))))

(deftest invalid-packed-inputs-decline-before-construction
  (let [spec '(HMap {:x (Param (Array double)) :y (Param (Array double))})
        a (double-array [1.0]) b (double-array [2.0])
        factory {:factory (fn [& _] (throw (AssertionError. "unexpected packing")))}]
    (doseq [w [{:x a :y a} {:x a} {:x a :y b :extra nil}]]
      (is (thrown? clojure.lang.ExceptionInfo (params/build-container factory spec w))))))
