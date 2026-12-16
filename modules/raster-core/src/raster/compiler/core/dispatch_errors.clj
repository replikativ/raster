(ns raster.compiler.core.dispatch-errors
  "Render failed method selection using the caller’s subtype snapshot."
  (:require [clojure.string :as str]))

(defn format-type-name
  "Format a class name for display."
  [^Class cls]
  (if (nil? cls) "nil"
      (let [n (.getName cls)]
        (case n
          "java.lang.Long" "Long"
          "java.lang.Double" "Double"
          "java.lang.Float" "Float"
          "java.lang.Integer" "Integer"
          "java.lang.String" "String"
          "java.lang.Boolean" "Boolean"
          "java.lang.Object" "Object"
          "[D" "(Array double)"
          "[F" "(Array float)"
          "[J" "(Array long)"
          "[I" "(Array int)"
          "[Z" "(Array boolean)"
          "[Ljava.lang.Object;" "(Array Object)"
          (let [simple (.getSimpleName cls)]
            (if (str/blank? simple) n simple))))))

(defn- method-matches-count
  [entry arg-types subtypes]
  (let [checks (:check-classes entry)
        n (min (count arg-types) (count checks))]
    (loop [i 0, matches 0]
      (if (>= i n)
        matches
        (let [expected (nth checks i)
              actual (nth arg-types i)]
          (recur (inc i)
                 (if (and actual expected
                          (or (.isAssignableFrom ^Class expected actual)
                              (some (fn [e]
                                      (let [^Class rc (key e)]
                                        (and (.isAssignableFrom rc actual)
                                             (some #(.isAssignableFrom ^Class expected ^Class %) (val e)))))
                                    subtypes)))
                   (inc matches)
                   matches)))))))

(defn throw-no-method [fn-name args dispatch-table subtypes]
  (let [arg-types (mapv class args)
        arity (count args)
        all-methods (when dispatch-table
                      (for [[a ms] @dispatch-table, m ms] [a m]))
        same-arity (when dispatch-table (get @dispatch-table arity))
        closest (when same-arity
                  (->> same-arity
                       (map (fn [m] {:entry m
                                     :matches (method-matches-count m arg-types subtypes)
                                     :tags (:tags m)}))
                       (sort-by :matches >)
                       (take 3)))
        sb (StringBuilder.)
        _ (.append sb (str "No matching method for `" fn-name
                           "` with argument types ["
                           (str/join ", " (map format-type-name arg-types))
                           "].\n"))
        _ (when (seq all-methods)
            (.append sb "\nAvailable methods:\n")
            (doseq [[a m] (sort-by first all-methods)]
              (.append sb (str "  (" fn-name " "
                               (str/join " " (map name (:tags m)))
                               ")  [arity=" a ", specificity=" (:specificity m) "]\n"))))
        _ (when (and (seq closest) (pos? (:matches (first closest))))
            (.append sb "\nClosest match:\n")
            (let [{:keys [entry matches]} (first closest)
                  checks (:check-classes entry)]
              (.append sb (str "  (" fn-name " "
                               (str/join " " (map name (:tags entry))) ")\n"))
              (dotimes [i arity]
                (let [expected (nth checks i)
                      actual (nth arg-types i)
                      ok? (and actual expected
                               (.isAssignableFrom ^Class expected actual))]
                  (.append sb (str "    Arg " (inc i) ": "
                                   (format-type-name actual)
                                   (if ok? " OK"
                                       (str " -> needs " (format-type-name expected)))
                                   "\n"))))))]
    (throw (ex-info (str sb)
                    {:name fn-name :types arg-types :args args
                     :available-methods (when same-arity (mapv :tags same-arity))}))))
