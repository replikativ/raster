(ns raster.compiler.core.live-test
  "Laws of worlds and live entries. What a compiled artifact records as its
  basis is tested by its producer."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.core.live :as live]
            [raster.compiler.core.world :as world]))

(def ^:private subject 1)
(def ^:private other 1)

(defn- reading
  "An entry whose code holds the value of `subject`, with the count of its preparations."
  [prepared]
  (live/start (fn [_]
                (swap! prepared inc)
                (let [seen (world/read-value! #'subject)]
                  {:fn (fn [& xs] (into [seen] xs)) :seen seen}))))

(deftest revisions
  (let [before (world/revision)]
    (is (identical? before (world/revision)))
    (world/observe! #'other)
    (world/put-derived! #'other 1)
    (is (= before (world/revision)) "what follows from counted definitions is no change")
    (add-watch #'other ::once (fn [_ v _ _] (remove-watch v ::once) (alter-var-root v (constantly 2))))
    (world/put-derived! #'other 1)
    (is (= (inc before) (world/revision)) "but one that a watch makes meanwhile is")
    (alter-var-root #'other (constantly 1))
    (is (= (+ 3 before) (world/advance!) (world/revision)))))

(deftest an-entry-follows-its-basis
  (let [prepared (atom 0)
        {:keys [entry now]} (reading prepared)]
    (is (= [[1] [1 :a] [1 2 3 4 5 6 7 8 9 10]] [(entry) (entry :a) (entry 2 3 4 5 6 7 8 9 10)]))
    (testing "an unrelated change keeps the code"
      (let [code (:fn (now))]
        (world/advance!)
        (is (= [1] (entry)))
        (is (identical? code (:fn (now))))
        (is (= 1 @prepared))))
    (testing "a changed root is noticed without a registration, and so is its return"
      (with-redefs [subject 2]
        (is (= [2] (entry)))
        (is (= 2 (:seen (now)))))
      (is (= [1] (entry)))
      (is (= 3 @prepared)))))

(deftest questions
  (testing "the value that was used is the answer"
    (let [[value basis] (world/recording #(world/read-value! #'subject))]
      (is (= 1 value))
      (is (world/holds? basis))
      (with-redefs [subject 2] (is (not (world/holds? basis))))
      (is (world/holds? basis))))
  (testing "two answers to one question hold in no world"
    (let [[_ basis] (world/recording #(do (world/read-value! #'subject)
                                          (with-redefs [subject 2] (world/read-value! #'subject))))]
      (is (not (world/holds? basis)))
      (with-redefs [subject 2] (is (not (world/holds? basis))))))
  (testing "a question that fails now has another answer"
    (let [fail? (atom false)
          [_ basis] (world/recording #(world/ask #'subject :may-fail (fn [] (when @fail? (throw (ex-info "" {}))))))]
      (is (world/holds? basis))
      (reset! fail? true)
      (is (not (world/holds? basis)))))
  (testing "a recording is included where its result is used, not where it is made"
    (let [[[_ inner] outer] (world/recording (fn [] (world/recording #(world/read-value! #'subject))))]
      (is (= [1 0] (map count [inner outer])))
      (is (= inner (second (world/recording #(world/include! inner))))))))

(deftest nothing-is-made-from-two-worlds
  ;; Both Vars change together between the two reads.
  (let [change! (atom #(do (alter-var-root #'subject (constantly 2)) (alter-var-root #'other (constantly 2))))
        made (try (world/settle nil (fn []
                                      (let [a (world/read-value! #'subject)]
                                        (when-let [f (first (reset-vals! change! nil))] (f))
                                        [a (world/read-value! #'other)])))
                  (finally (alter-var-root #'subject (constantly 1)) (alter-var-root #'other (constantly 1))))]
    (is (= [2 2] (:result made)))
    (is (not (world/current? made)))))

(deftest a-failure-during-a-change-is-tried-again
  (let [change! (atom #(world/advance!))]
    (is (= :made (:result (world/settle nil (fn []
                                              (if-let [f (first (reset-vals! change! nil))]
                                                (do (f) (throw (ex-info "half defined" {})))
                                                :made))))))
    (testing "but the failure is told when it stays"
      (is (thrown-with-msg? Exception #"broken" (world/settle nil #(throw (ex-info "broken" {})))))
      (is (thrown-with-msg? Exception #"broken" (world/settle nil #(do (world/advance!) (throw (ex-info "broken" {})))))))
    (testing "and definitions that never settle are an error"
      (is (thrown-with-msg? Exception #"keep changing"
                            (world/settle nil #(do (world/advance!) (world/unsettle!))))))))

(deftest a-running-call-keeps-its-code
  (let [{:keys [entry]} (live/start (fn [_]
                                      (let [seen (world/read-value! #'subject)]
                                        {:fn (fn [f] [seen (f) seen])})))]
    (with-redefs [subject 1]
      (is (= [1 [2 :inner 2] 1]
             (entry #(do (alter-var-root #'subject (constantly 2)) (entry (constantly :inner)))))))))

(deftest a-failed-preparation-is-repeated
  (let [fail? (atom false)
        {:keys [entry]} (live/start (fn [_]
                                      (when @fail? (throw (ex-info "broken" {:reason :broken})))
                                      (world/unsettle!)
                                      {:fn (constantly :ok)}))]
    (reset! fail? true)
    (world/advance!)
    (dotimes [_ 2] (is (thrown-with-msg? clojure.lang.ExceptionInfo #"broken" (entry))))
    (reset! fail? false)
    (is (= :ok (entry)))))
