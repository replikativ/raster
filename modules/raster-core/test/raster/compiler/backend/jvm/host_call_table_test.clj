(ns raster.compiler.backend.jvm.host-call-table-test
  "A table of calls of host members with an operand of every carrier, compiled
  by Clojure and as a `deftm`: the same value, class and class of exception."
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is]]
            [raster.core :refer [deftm]]))

(def ^:private here *ns*)
(def ^:private chars-abc (char-array "abc"))

(def ^:private operands
  "The type of x, how Clojure's compiler is told of it, and values."
  [['Long '(long x) [97 4294967296 -1 300 70000]]
   ['Integer '(int x) (map int [97 -1 300])]
   ['Short '(short x) (map short [97 300])]
   ['Byte '(byte x) (map byte [97 -1])]
   ['Character '(char x) [\a]]
   ['Boolean '(boolean x) [true false]]
   ['Float '(float x) (map float [1.5 97.0])]
   ['Double '(double x) [1.5 97.0 1e300 ##NaN]]
   ['String '^String x ["abc" nil]]
   ['(Array char) '^chars x [chars-abc nil]]
   ['Object 'x [nil 97 1.5 \a true "abc" chars-abc]]])

(def ^:private calls
  '[;; receivers
    (.toString x) (.getClass x) (.equals x x) (.charValue x) (.byteValue x) (.compareTo x x) (.length x)
    (let [y x] (.getClass y))
    ;; static methods, one and several of a name
    (Byte/toString x) (Integer/toString x) (Boolean/toString x) (Character/toString x)
    (Integer/valueOf x) (Double/valueOf x) (Character/valueOf x) (String/valueOf x) (String/valueOf nil)
    (Math/abs x) (Math/max x x) (Math/sqrt x) (Math/round x) (Byte/toUnsignedInt x) (Math/floorMod x 7)
    ;; instance methods
    (.charAt "abc" x) (.substring "abc" x) (.indexOf "abc" x) (.concat "a" x) (.replace "aba" x \b) (.nth [1 2] x)
    (.toString (.append (StringBuilder. "q") x)) (.toString (.insert (StringBuilder. "q") 0 x))
    (.get (java.util.ArrayList. [1 2]) x) (.remove (java.util.ArrayList. [1 2]) x) (.add (java.util.ArrayList.) x)
    (.computeIfAbsent (java.util.HashMap.) x (fn [k] k))
    ;; constructors
    (.toString (StringBuilder. x)) (Integer. x) (Double. x) (Byte. x) (Character. x) (BigDecimal. x)
    (.get (java.util.concurrent.atomic.AtomicInteger. x)) (.get (java.util.concurrent.atomic.AtomicReference. x))
    ;; functions of Clojure that box their operand
    (str x) (str x nil "a") (vector x) (number? x) (string? x) (nil? x) (get {97 1 \a 2} x)])

(defn- outcome [f & args]
  (try (let [v (apply f args)] [(class v) (if (some-> v class .isArray) v (str/replace (str v) #"0x\p{XDigit}+" ""))])
       (catch Throwable e [:throws (class e)])))

(defn- compiled [form]
  (binding [*ns* here, *err* (java.io.StringWriter.), *out* (java.io.StringWriter.)] (eval form)))

(defn- plain
  "The call as a function of Clojure, nil where its compiler refuses it."
  [seen call]
  (try (compiled (if (symbol? seen) (list `fn [seen] call) (list `fn '[x] (list `let ['x seen] call))))
       (catch Exception _ nil)))

(deftest a-host-call-is-that-of-clojures-compiler
  (doseq [[type seen values] operands
          :let [expected (keep #(when-let [f (plain seen %)] [% f]) calls)
                method (compiled (list `deftm (gensym "table") ['k :- 'Long 'x :- type]
                                       (list* `case 'k (mapcat (fn [i [call]] [i call]) (range) expected))))]
          [k [call f]] (map-indexed vector expected)
          value values]
    (is (= (outcome f value) (binding [*err* (java.io.StringWriter.)] (outcome method k value)))
        (pr-str type call value))))

(deftest a-number-that-several-parameters-take-is-given-to-the-narrowest
  (doseq [[type x call result] [['Short (short 3) '(Math/abs x) (int 3)] ['Byte (byte 3) '(String/valueOf x) "3"]]]
    (is (nil? (plain (second (first (filter #(= type (first %)) operands))) call)))
    (is (= [(class result) (str result)]
           (outcome (compiled (list `deftm (gensym "narrow") ['x :- type] call)) x)))))
