(ns raster.compiler.core.request-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.core.request :as request]
            [raster.compiler.core.util :as util]))

(defn- counting [result]
  (let [calls (atom 0)]
    {:calls calls :compute (fn [] (swap! calls inc) result)}))

(deftest an-answer-holds-for-one-request
  (let [{:keys [calls compute]} (counting nil)
        ask #(request/remember [::question 1] compute)]
    (ask) (ask)
    (is (= 2 @calls) "nothing is remembered outside of a request")
    (request/start #(do (ask) (ask) (request/within ask)))
    (is (= 3 @calls) "nil is an answer, and an inner scope joins the request")
    (request/start #(do (ask) (request/start ask)))
    (is (= 5 @calls) "a new request asks again")))

(deftest an-answer-about-a-value-is-about-that-very-value
  (let [{:keys [calls compute]} (counting :valid)
        value {:a 1} equal {:a 1}]
    (request/start
     #(do (request/remember-of value ::valid compute)
          (request/remember-of value ::valid compute)
          (is (= 1 @calls))
          (request/remember-of equal ::valid compute)
          (request/remember-of value [::valid :other-options] compute)))
    (is (= 3 @calls))))

(deftest an-exception-is-no-answer
  (let [calls (atom 0)
        ask #(request/remember ::fails (fn [] (swap! calls inc) (throw (ex-info "no" {}))))]
    (request/start #(dotimes [_ 2] (is (thrown? Exception (ask)))))
    (is (= 2 @calls))))

(deftest names-read-after-each-initializer
  (let [inits '[a (clojure.core/inc b) (let* [t c] (.invk t d))] body '[(do e)]]
    (is (= '[#{b c d e} #{c d e} #{e}] (util/free-syms-after inits body)))
    (is (= (util/free-syms-after inits body)
           (for [k (range 3)] (util/free-syms (list* 'do (concat (drop (inc k) inits) body))))))))
