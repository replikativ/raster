(ns inline-probe
  (:require [clojure.core.typed :as t]))

(def evidence :typed.clj.checker.check/checked-invoke)
(defn run [enabled body]
  (let [result (t/check-form-info (list 'clojure.core.typed/fn '[x :- Double] body)
                                  {:checked-ast true
                                   :check-config (cond-> {:check-form-eval :never}
                                                   enabled (assoc :typed.clj.checker.check/retain-checked-invoke true))})]
    (assert (and (empty? (:type-errors result)) (nil? (:ex result))))
    (get-in result [:checked-ast :methods 0 :body :ret])))

(doseq [enabled [false true] body '[(let [x x] x) (let [x (inc x)] x)
                                    (let [x x] (< x x)) (let [x (inc x)] (< (inc x) x))]]
  (let [tree (run enabled body)
        b (first (:bindings tree))
        ret (get-in tree [:body :ret])
        use (if (= :local (:op ret)) ret (last (:args (or (evidence ret) ret))))]
    (prn enabled body (:name b) (:name use) (identical? (:atom b) (:atom use)) (let [token #(or (:typed.clj.checker.check/checked-binding %) (:atom %))] (identical? (token b) (token use))))))

(def allocation-bean (java.lang.management.ManagementFactory/getThreadMXBean))
(defn allocated [] (.getCurrentThreadAllocatedBytes ^com.sun.management.ThreadMXBean allocation-bean))
(defn batch [enabled]
  (let [before (allocated) start (System/nanoTime)]
    (dotimes [_ 20]
      (let [r (run enabled '(< (inc (inc x)) (dec x)))]
        (assert (= enabled (boolean (evidence r))))))
    [(/ (- (System/nanoTime) start) 20e6) (quot (- (allocated) before) 20)]))
(dotimes [_ 3] (batch true) (batch false))
(dotimes [_ 4] (doseq [flag [false true true false]] (prn :batch flag (batch flag))))
(shutdown-agents)
