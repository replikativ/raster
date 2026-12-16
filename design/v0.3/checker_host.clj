(ns checker-host
  "Isolate host operand evidence without Raster. Run only in a fresh process."
  (:require [clojure.core.typed :as t]
            [typed.clj.checker.check :as checker]
            [typed.cljc.checker.check :as common]))

(def opts {:checked-ast true :check-config {:check-form-eval :never}})
(t/check-form-info 1 opts)
(defn describe [node]
  [(:op node) (some-> node :typed.cljc.checker.utils/expr-type :t class .getSimpleName)
   (str (:tag node))])

;; Trace only the check the upstream inline handler already performs.
;; Forward every request and return value unchanged.
(let [original checker/maybe-check-inlineable]
  (with-redefs [checker/maybe-check-inlineable
                (fn [ast expected options]
                  (let [record (volatile! nil)
                        check (::common/check-expr options)
                        observe (fn [node expected options]
                                  (let [out (check node expected options)]
                                    (when (= :invoke (:op out))
                                      (vreset! record (mapv describe (:args out))))
                                    out))
                        out (original ast expected (assoc options ::common/check-expr observe))]
                    (when out
                      (prn :inline (:form ast) :checked @record :emitted (mapv describe (:args out))))
                    out))]
    (doseq [form '[(clojure.core/< x x) (Math/sin x) (.compareTo x x)]]
      (let [r (t/check-form-info (list 'clojure.core.typed/fn '[x :- Double] form) opts)
            expr (get-in r [:checked-ast :methods 0 :body :ret])]
        (prn :form form :errors (count (:type-errors r)) :exception (some-> r :ex ex-message)
             :result (describe expr) :args (mapv describe (:args expr)))))))
(shutdown-agents)
