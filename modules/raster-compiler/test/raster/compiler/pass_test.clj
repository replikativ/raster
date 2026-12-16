(ns raster.compiler.pass-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.pass :as pass]))

(defn- step [id reads provides]
  {:pass id :from :region :to :region :reads reads :options [] :provides provides
   :run (fn [_ _] (zipmap provides (repeat false)))})

(def chain
  [(step :check [:graph] [:widths])
   (step :infer [:widths] [:sizes])
   (step :device [:target] [:limits])
   (assoc (step :rewrite [:graph :sizes] [:graph :proof]) :replaces [:graph])])

(defn- prepare [steps] (pass/pipeline :region [:graph :target] steps))

(deftest invalidation
  (let [p (prepare chain)
        source {:graph false :target nil :sizes 5 :debug true}]
    (is (= [:sizes :widths] (:invalidates (last (pass/describe p)))))
    (is (= {:graph false :proof false :target nil :limits false}
           (pass/run p source {} nil)))
    (is (thrown? Exception (prepare (conj chain (step :bad [:sizes] [:plan])))))
    (is (= [:proof] (-> (prepare (conj chain (assoc (step :next [:graph] [:graph])
                                                    :replaces [:graph])))
                        pass/describe last :invalidates)))))

(deftest contracts
  (doseq [bad [(step :overwrite [] [:graph])
               (assoc (step :bad [] [:graph]) :replaces [:graph])
               (step :check [] [])
               (assoc (step :bad [] []) :from :machine)
               (step :bad [] [:new :new])]]
    (is (thrown? Exception (prepare (conj chain bad)))))
  (let [events (atom [])
        p (prepare [(assoc (step :visible [:target] [:fact])
                           :options [:limit]
                           :run (fn [state opts] {:fact [state opts]}))
                    (assoc (step :bad [] []) :run (fn [_ _] {:extra nil}))])]
    (is (thrown? Exception (pass/run p {:graph 1} {} nil)))
    (is (= {:pass :bad :from :region :contract :results}
           (try (pass/run p {:graph 1 :target 2} {:limit 3 :hidden 4} #(swap! events conj %))
                (catch Exception e (ex-data e)))))
    (is (= [{:fact [{:target 2} {:limit 3}]}] (mapv :facts @events)))))
