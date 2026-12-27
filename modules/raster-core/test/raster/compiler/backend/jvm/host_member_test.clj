(ns raster.compiler.backend.jvm.host-member-test
  "Host members, narrow results and `try` in compiled methods, against what
  Clojure's compiler makes of the same source."
  (:refer-clojure :exclude [aget aset alength])
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [raster.arrays :refer [aget aset alength]]
            [raster.compiler.core.method-entry :as me]
            [raster.core :as raster :refer [deftm defvalue]]
            [raster.numeric :as n]))

(defvalue Held [data :- (Array double), size :- Long])

(defn- opaque [x] x)
(defn- fail [] (throw (IllegalStateException. "failed")))

(defn- outcome [f & args]
  (try (let [v (apply f args)] [(class v) v])
       (catch Throwable e [:throws (class e)])))

(defn- reported [f]
  (let [err (java.io.StringWriter.)]
    (binding [*err* err, raster/*warn-on-boxed-dispatch* true] (f))
    (str err)))

(def ^:private here *ns*)

(defn- defined [params body]
  (binding [*ns* here] (eval (list `deftm (gensym "defined") params body))))

(defn- agree
  "A `deftm` with this body gives what the `fn` with it does."
  [params body & args]
  (let [plain (binding [*ns* here] (eval (list `fn (vec (take-nth 3 params)) body)))]
    (is (= (apply outcome plain args) (apply outcome (defined params body) args)) (pr-str body))))

(deftest a-member-is-that-of-the-class-the-checker-knows
  (agree '[s :- String] '(.length s) "four")
  (agree '[s :- String] '(.length (.concat s "x")) "four")
  (agree '[s :- String] '(.length (.append (StringBuilder. s) (.length s))) "four")
  (agree '[x :- Double] '(str (.append (StringBuilder.) x)) 1.5)
  (agree '[s :- String, i :- Long] '(.indexOf s "u" i) "four" 1)
  (agree '[x :- Double] '(.getSimpleName (class x)) 1.5)
  (agree '[x :- Object] '(.toString ^CharSequence x) "a")
  (testing "without a reflective call"
    (is (= "" (reported #((defined '[s :- String] '(.length (.append (StringBuilder. s) (.length s)))) "four"))))))

(deftest a-member-without-a-known-class-is-selected-when-it-runs
  (agree '[x :- Object] '(.length x) "four")
  (agree '[x :- Object] '(.indexOf x "u") "four")
  (agree '[x :- Object] '(.length (opaque x)) "four")
  (agree '[x :- Object] '(.size (opaque x)) [1 2])
  (agree '[x :- Object] '(.missing x) "four")
  (agree '[x :- Object] '(.length x) nil)
  (agree '[x :- Object] '(instance? (Class/forName "[D") x) (double-array 1))
  (agree '[x :- Object, c :- Object] '(instance? c x) "four" Long)
  (agree '[x :- Object] '(String/valueOf x) 1.5)
  (agree '[x :- Object] '(Math/abs x) -3)
  (agree '[x :- Object] '(str (StringBuilder. x)) "four")
  (is (= 2 ((defined '[x :- Object] '(. x -size)) (->Held (double-array 1) 2))))
  (is (str/includes? (reported #((defined '[x :- Object] '(.length x)) "four"))
                     "Boxed dispatch call to `length`")))

(deftm held-data [h :- Held] (. h data))
(deftm held-element [h :- Held, i :- Long] :- Double (aget (. h data) i))

(deftest a-field-has-the-type-of-its-declaration
  (let [data (double-array [1.0 2.0])]
    (is (identical? data (held-data (->Held data 2))))
    (is (= 2.0 (held-element (->Held data 2) 1)))))

(deftest a-narrow-value-keeps-its-class
  (agree '[s :- String] '(.charAt s 0) "a")
  (agree '[s :- String] '(= \a (.charAt s 0)) "a")
  (agree '[s :- String] '(let [c (.charAt s 0)] (= \a c)) "a")
  (agree '[s :- String] '(int (.charAt s 0)) "a")
  (agree '[s :- String] '(let [c (.charAt s 0)] (int c)) "a")
  (agree '[x :- Long] '(.byteValue x) 300)
  (agree '[x :- Long] '(let [b (.byteValue x)] b) 300)
  (agree '[x :- Long] '(let [b (.shortValue x)] [b b]) 70000)
  (agree '[x :- Long] '(Short/parseShort (str x)) 12)
  (agree '[x :- Long] '(vector (byte x) (short x) (char x) \b) 97)
  (agree '[x :- Long] '(byte x) 300)
  (agree '[x :- Object] '(char x) \a)
  (agree '[x :- Object] '(byte x) 1.5))

(deftm to-byte [x :- Long] :- Byte (byte x))
(deftm to-short [x :- Long] :- Short (short x))
(deftm to-char [x :- Long] :- Character (char x))
(deftm byte-as-is [x :- Byte] :- Byte x)
(deftm first-byte [xs :- (Array byte)] :- Byte (aget xs 0))

(deftest a-declared-narrow-result-has-its-class
  (is (= [Byte 7] (outcome to-byte 7)))
  (is (= [Short 7] (outcome to-short 7)))
  (is (= [Character \a] (outcome to-char 97)))
  (is (= [Byte 7] (outcome byte-as-is (byte 7))))
  (is (= [Byte 7] (outcome first-byte (byte-array [7])))))

(deftest the-value-of-a-try-has-its-carrier
  (agree '[x :- Double] '(try x (catch Exception _ 0.0)) 1.5)
  (agree '[x :- Double] '(try (fail) (catch Exception _ x)) 1.5)
  (agree '[x :- Double] '(let [v (try (n/* 2.0 x) (finally nil))] (n/+ v x)) 1.5)
  (agree '[x :- Double] '(n/+ x (try (n/* 2.0 x) (catch Exception _ x))) 1.5)
  (agree '[x :- Double] '(n/+ x (try (do (fail) x) (catch IllegalStateException _ (n/* 2.0 x)))) 1.5)
  (agree '[x :- Double] '(vector x (try x (finally (opaque x))) x) 1.5)
  (agree '[x :- Double] '(try (fail) (finally (opaque x))) 1.5)
  (agree '[x :- Double] '(try (.missing x) (catch Exception e (.getMessage e))) 1.5)
  (agree '[x :- Long] '(loop [i 0 s 0] (if (n/< i x) (recur (n/+ i 1) (n/+ s (try i (catch Exception _ 0)))) s)) 5))

(deftest finally-runs-once-on-every-way-out
  (doseq [[body handler] '[[1 2] [(fail) 2] [(fail) (fail)]]]
    (let [log (atom [])
          f (defined '[log :- Object]
                     (list 'try body (list 'catch 'IllegalStateException '_ handler) '(finally (swap! log conj :done))))]
      (outcome f log)
      (is (= [:done] @log)))))

(deftest an-array-takes-a-size-or-its-elements
  (doseq [make '[double-array float-array long-array int-array byte-array short-array object-array]
          [body arg] [[(list 'vec (list make 'n)) 3] [(list 'vec (list make 'n)) [1 2]] [(list 'vec (list make '(map inc n))) [1 2]]
                      [(list 'vec (list make '[1 2])) 0] [(list 'vec (list make '(long n))) 3]]]
    (agree '[n :- Object] body arg))
  (doseq [make '[double-array float-array long-array int-array byte-array short-array]]
    (agree '[n :- Long] (list 'vec (list make 'n 7)) 3)
    (agree '[n :- Long, x :- Object] (list 'vec (list make 'n 'x)) 3 [1 2]))
  (agree '[x :- Double] '(vec (double-array [x (n/* 2.0 x)])) 1.5))
