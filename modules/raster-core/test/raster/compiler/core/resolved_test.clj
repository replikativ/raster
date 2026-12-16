(ns raster.compiler.core.resolved-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.resolved :as r]))

(def swap-until
  {:params [0 1 2]
   :body {:bindings [[3 [:call :more [0]]]]
          :exit [:if 3
                 {:bindings [[4 [:call :prev [0]]]] :exit [:recur [4 2 1]]}
                 {:bindings [] :exit [:return 1]}]}})

(deftest simultaneous-carries-and-tail-control
  (let [compiled (eval (list 'fn '[n a b]
                             (r/emit-body swap-until {:more 'clojure.core/pos? :prev 'clojure.core/dec}
                                          '[n a b])))]
    (doseq [n [0 1 2 10001]]
      (let [args [n false nil] expected (if (even? n) false nil)]
        (is (= expected (r/interpret swap-until {:more pos? :prev dec} args)))
        (is (= expected (apply compiled args)))))))

(deftest invalid-unselected-arms-decline-before-effects
  (let [calls (atom 0)
        targets {:more (fn [_] (swap! calls inc) true) :prev dec}]
    (doseq [invalid [(assoc swap-until :params [0 1 1])
                     (assoc-in swap-until [:body :exit 3 :exit] [:return 4])
                     (assoc-in swap-until [:body :exit 2 :exit] [:recur [0]])
                     (assoc-in swap-until [:body :bindings 0 0] 1)
                     (assoc-in swap-until [:body :bindings 0 1 2] [3])
                     (assoc-in swap-until [:body :exit 2 :bindings 0 1 1] :missing)
                     (assoc-in swap-until [:body :exit 3 :exit] [:unknown])]]
      (is (thrown? clojure.lang.ExceptionInfo (r/interpret invalid targets [0 nil false]))))
    (is (zero? @calls))))

(def ^:dynamic *callback* identity)

(deftest ordered-calls-retain-unused-results-and-dynamic-bindings
  (let [region {:params [0]
                :body {:bindings [[1 [:call :callback [0]]] [2 [:call :callback [1]]]]
                       :exit [:return 0]}}
        emitted (eval (list 'fn '[x] (r/emit-body region
                                      {:callback 'raster.compiler.core.resolved-test/*callback*}
                                      '[x])))]
    (doseq [f [#(r/interpret region {:callback #'*callback*} [1]) #(emitted 1)]]
      (let [trace (atom [])]
        (binding [*callback* (fn [x] (swap! trace conj x)
                               (if (= x 2) (throw (ArithmeticException.)) (inc x)))]
          (is (thrown? ArithmeticException (f)))
          (is (= [1 2] @trace)))
        (is (= 1 (f)))))))

(deftest scalar-literal-boundary
  (let [program (fn [x] {:params [] :body {:bindings [[0 [:const x]]] :exit [:return 0]}})]
    (doseq [x [nil false true 0 Long/MAX_VALUE 1.25 -0.0]]
      (let [p (program x)
            compiled (eval (list 'fn [] (r/emit-body p {} [])))]
        (is (java.util.Objects/equals x (r/interpret p {} [])))
        (is (java.util.Objects/equals x (compiled)))))
    (doseq [x ['(throw (Exception.)) 'x [1] :k (Object.)]]
      (is (thrown? clojure.lang.ExceptionInfo (r/emit-body (program x) {} []))))))

(deftest scoped-loop-initialization-and-captures
  (let [region {:params [0]
                :body {:bindings [[1 [:call :init [0]]]]
                       :exit [:loop [2] [1]
                              {:bindings [[3 [:call :more [2]]]]
                               :exit [:if 3
                                      {:bindings [[4 [:call :prev [2]]]] :exit [:recur [4]]}
                                      {:bindings [] :exit [:return 0]}]}]}}
        targets {:init #'*callback* :more pos? :prev dec}
        emitted (eval (list 'fn '[n]
                            (r/emit-body region {:init 'raster.compiler.core.resolved-test/*callback*
                                                 :more 'clojure.core/pos? :prev 'clojure.core/dec}
                                         '[n])))
        calls (atom 0)]
    (binding [*callback* (fn [n] (swap! calls inc) n)]
      (doseq [invalid [(assoc-in region [:body :exit 1] [0])
                       (assoc-in region [:body :exit 2] [2])
                       (assoc-in region [:body :exit 2] [])
                       (assoc-in region [:body :exit 3 :exit 2 :exit] [:recur []])]]
        (is (thrown? clojure.lang.ExceptionInfo (r/interpret invalid targets [8]))))
      (is (zero? @calls))
      (is (= 8 (r/interpret region targets [8]) (emitted 8)))
      (is (= 2 @calls)))))

(deftest value-block-is-strict-and-lexically-scoped
  (let [region {:params [0 1]
                :body {:bindings [[2 [:call :trace [1]]]
                                  [3 [:block {:bindings []
                                              :exit [:if 0
                                                     {:bindings [[4 [:call :trace [2]]]]
                                                      :exit [:return 4]}
                                                     {:bindings [] :exit [:return 1]}]}]]
                                  [5 [:call :trace [3]]]]
                       :exit [:return 5]}}
        targets {:trace #'*callback*}
        compiled (eval (list 'fn '[flag x]
                             (r/emit-body region {:trace 'raster.compiler.core.resolved-test/*callback*}
                                          '[flag x])))
        calls (atom [])]
    (binding [*callback* (fn [x] (swap! calls conj x) (inc x))]
      ;; No slot leaks out of the selected arm. A binding cannot jump back
      ;; to the enclosing method, even if the operand count matches.
      (doseq [invalid [(assoc-in region [:body :exit] [:return 4])
                       (assoc-in region [:body :bindings 1 1 1 :exit 3 :exit] [:recur [0 1]])
                       (assoc-in region [:body :bindings 1 1 1 :exit 3 :exit] [:return 3])]]
        (is (thrown? clojure.lang.ExceptionInfo (r/interpret invalid targets [true 0]))))
      (is (empty? @calls))
      (doseq [run [compiled #(r/interpret region targets [%1 %2])]]
        (doseq [[flag expected trace] [[true 3 [0 1 2]] [false 1 [0 0]]]]
          (reset! calls [])
          (is (= expected (run flag 0)))
          (is (= trace @calls)))))))
