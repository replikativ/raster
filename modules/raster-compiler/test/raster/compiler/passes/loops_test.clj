(ns raster.compiler.passes.loops-test
  "Sequential JVM lowering of ordered programs against the interpreter, with
  one compilation per program and adversarial floating inputs."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is]]
            [raster.compiler.ir.carriers-test :as c]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.ordered-test :as o]
            [raster.compiler.ir.sizes-test :as sz]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.reverse :as r]
            [raster.compiler.passes.reverse-test :as rt]))

(def ^:private special
  [0.37 -1.25 -0.0 2.5 ##NaN 1e300 ##-Inf 0.0 -3.75 4.9e-324 ##Inf 0.125 -7.0])

(def ^:private finite (mapv #(- (* 0.37 %) 1.1) (range 13)))

(def ^:private lane-pool
  "A pool, shuffled again for every lane."
  (memoize
   (fn [adversarial? lane]
     (let [pool (java.util.ArrayList. ^java.util.Collection (if adversarial? special finite))]
       (java.util.Collections/shuffle pool (java.util.Random. (* 7919 (inc lane))))
       (vec pool)))))

(defn- element
  "Element `lane` of input number `input`. The inputs of a lane take
  different members of its pool."
  [dtype adversarial? input lane]
  (let [pool (lane-pool adversarial? lane) x (pool (mod input (count pool)))]
    (if (= :float dtype) (unchecked-float x) x)))

(defn arguments
  "Interpreter arguments (vectors) for a program at extent k, which is also each free size. No two
  inputs have related contents."
  [[_ {:keys [inputs values]} :as p] k adversarial?]
  (into (vec (map-indexed
              (fn [input id]
                (let [{:keys [dtype shape]} (values id)]
                  (cond (empty? shape) (element dtype adversarial? input 0)
                        (= :long dtype) (vec (repeat k 0))
                        :else (let [m (if (symbol? (first shape)) k (first shape))]
                                (mapv #(element dtype adversarial? input %) (range m))))))
              inputs))
        (repeat (count (ir/free-sizes p)) k)))

(defn native
  "The arguments as the compiled function takes them."
  [[_ {:keys [inputs values]} :as p] args]
  (let [free (ir/free-sizes p) sizes (when (seq (ir/given-sizes p)) (ir/infer-sizes p (take (count inputs) args) (zipmap free (drop (count inputs) args))))]
    (into (mapv (fn [id x]
                  (if (number? x)
                    x
                    (let [xs (ir/data x)] (case (:dtype (values id)) :double (double-array xs) :float (float-array xs) :long (long-array xs)))))
                inputs args)
          (map sizes) (ir/given-sizes p))))

(defn number-bits
  "Carrier and bits of a number. A NaN is any NaN of its carrier: the JVM
  leaves the sign and payload of a computed one open."
  [x]
  (cond (instance? Float x) [:f (Float/floatToIntBits x)]
        (instance? Double x) [:d (Double/doubleToLongBits x)]
        :else [:l (long x)]))

(defn bits
  "The bits of each result: of a number, or of the elements of an array."
  [xs]
  (mapv #(if (number? %) (number-bits %) (mapv number-bits %)) xs))

(defn- outputs [program y] (if (= 1 (count (nth program 3))) [y] y))

(defn- equal-to-interpreter? [program compiled k adversarial?]
  (let [args (arguments program k adversarial?)]
    (= (bits (ir/interpret program args))
       (bits (outputs program (apply compiled (native program args)))))))

(defn- symbolic [make] (sz/abstract (make 13)))

(def ^:private programs
  (merge sz/fixtures {:fold c/fold :roots o/roots}))

(deftest lowered-equals-interpreted
  ;; Every fixture of the IR tests and its jvp and vjp; one compilation each.
  (let [compiled (volatile! 0)]
    (doseq [[label make] programs
            [pass transform] [[:primal identity] [:jvp f/jvp] [:vjp r/vjp]]
            ;; sqrt has no derivative rule; AD declines it before lowering.
            :when (not (and (= label :roots) (not= pass :primal)))
            :let [program (transform (symbolic make))
                  result (jvm/compile-program program)]]
      (vswap! compiled inc)
      (is (fn? result) (pr-str label pass result))
      (doseq [k [0 1 2 7] adversarial? [false true]]
        (is (equal-to-interpreter? program result k adversarial?) (pr-str label pass k adversarial?))))
    (is (<= 30 @compiled))))

(deftest fused-equals-unfused
  ;; Interpreted and compiled, bitwise, against the unfused program and its
  ;; unfused lowering (`loops/lower` through the route's tail); one
  ;; compilation of each, extents 0 1 2 7, finite and special values.
  (doseq [[label make] (merge programs (update-vals ft/cases (comp constantly first)))
          [pass transform] [[:primal identity] [:jvp f/jvp] [:vjp r/vjp]]
          :when (not (and (= label :roots) (not= pass :primal)))
          :let [p (make 13)
                program (transform (if (ir/concrete? p) (sz/abstract p) p))
                fused (fusion/fuse program)
                reference (#'jvm/compile-fused program)
                compiled (jvm/compile-program program)]]
    (is (= (map? reference) (map? compiled)) (pr-str label pass compiled))
    (doseq [k [0 1 2 7] adversarial? [false true]
            :let [args (arguments program k adversarial?)
                  expected (bits (ir/interpret program args))]]
      (is (= expected (bits (ir/interpret fused args))) (pr-str label pass k adversarial?))
      (when (fn? compiled)
        (is (= expected (bits (outputs program (apply reference (native program args))))
               (bits (outputs program (apply compiled (native program args)))))
            (pr-str label pass k adversarial?))))))

(deftest any-simple-name-of-an-input
  (doseq [input '[a.b & a-b n ->x if]]
    (is (= [4.0] (vec ((jvm/compile-program (o/maps input 's '[y0] '(raster.numeric/+ a a))) (double-array [2.0]))))
        (str input))))

(defn- counted
  "`y` is `start` after `n` steps that keep it."
  [n]
  (list 'soac-program
        {:inputs '[start] :effects #{} :sizes [] :values (zipmap '[start y] (repeat (o/tensor [])))
         :equations {'m {:effects #{} :aliases {}}}}
        [(list '= 'm '[y]
               (list 'reduce {:axes [] :over [['k n]] :order :left :identities '[start] :dtypes [:double]}
                     [] '(lambda [a] (region [] [a]))))]
        '[y]))

(defn- beside-dead-maps
  "`counted` for one step, and two maps over `n` that fusion removes."
  [n]
  (let [[tag facts body outputs] (counted 1)
        constant (fn [id row from]
                   (list '= id [row] (list 'map {:axes [['k n]]} (mapv #(vector % '[k]) from)
                                           (list 'lambda from '(region [] [1.0])))))]
    (list tag (-> facts
                  (update :values into (zipmap '[u v] (repeat (o/tensor [n]))))
                  (update :equations into (zipmap '[d0 d1] (repeat {:effects #{} :aliases {}}))))
          (into [(constant 'd0 'u []) (constant 'd1 'v '[u])] body)
          outputs)))

(deftest a-constant-extent-is-an-index-of-the-jvm
  (doseq [program [counted beside-dead-maps]]
    (is (fn? (jvm/compile-program (program 2147483647))))
    (is (= {:declined :extent :extent 2147483648} (jvm/compile-program (program 2147483648)))
        "also where fusion would remove the equation")))

(deftest refusals
  (let [compiled (jvm/compile-program (symbolic #(o/quotients :double %)))]
    (is (= {:reason :size :size 'n :lengths [2 3] :inputs '[x y]}
           (try (compiled (double-array 2) (double-array 3)) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e))))))
  (let [compiled (jvm/compile-program (o/quotients :double 2))]
    (is (= {:reason :size :size 2 :lengths [2 3] :inputs '[x]}
           (try (compiled (double-array 3) (double-array 2)) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e))))))
  (is (= {:reason :index :value 'group}
         (try ((jvm/compile-program (#'rt/indexed-program 3)) (double-array 4) (long-array [0 4 1])) nil
              (catch clojure.lang.ExceptionInfo e (ex-data e)))))
  (let [free (list 'soac-program
                   {:inputs '[c] :effects #{} :sizes '[m]
                    :values {'c (o/tensor []) 'y (o/tensor '[m])} :equations {'e {:effects #{} :aliases {}}}}
                   '[(= e [y] (map {:axes [[i m]]} [[c []]] (lambda [c] (region [] [c]))))]
                   '[y])]
    ;; The caller gives a size that no array has.
    (is (= [2.0 2.0 2.0] (vec ((jvm/compile-program free) 2.0 3)))))
  (is (thrown? clojure.lang.ExceptionInfo (jvm/compile-program '(soac-program {} [] [])))))

(defn- loaded-in-fresh-jvm [lib]
  (let [java (str (System/getProperty "java.home") "/bin/java")
        process (.start (ProcessBuilder.
                         [java "-Xmx512m" "-cp" (System/getProperty "java.class.path") "clojure.main" "-e"
                          (str "(require '" lib ") (prn (map str (loaded-libs))) (shutdown-agents)")]))
        out (slurp (.getInputStream process))]
    (.waitFor process)
    (read-string (last (str/split-lines out)))))

(defn- core-source? [lib]
  (some-> (io/resource (str (-> lib (str/replace "." "/") (str/replace "-" "_")) ".clj"))
          str (str/includes? "raster-core")))

(deftest layering
  ;; R2: the pass loads IR and raster-core compiler support only. Allowed
  ;; Raster namespaces: raster.compiler.ir.*, raster.compiler.passes.loops and nest,
  ;; raster.compiler.support.*, raster.compiler.core.* from raster-core, and
  ;; raster.compiler.backend.intrinsics (read by ir.scalar-op; owed since 1.1).
  (let [libs (loaded-in-fresh-jvm 'raster.compiler.passes.loops)
        raster (filter #(str/starts-with? % "raster") libs)
        allowed? (fn [lib]
                   (or (str/starts-with? lib "raster.compiler.ir.")
                       (str/starts-with? lib "raster.compiler.support.")
                       (contains? #{"raster.compiler.passes.loops" "raster.compiler.passes.nest"} lib)
                       (= lib "raster.compiler.backend.intrinsics")
                       (and (str/starts-with? lib "raster.compiler.core.") (core-source? lib))))]
    (is (some #{"raster.compiler.passes.loops"} raster))
    (is (empty? (remove allowed? raster)) (pr-str (remove allowed? raster)))))

(def ^:private slice-1
  '[raster.compiler.ir.ordered raster.compiler.ir.scalar-op raster.compiler.passes.stage
    raster.compiler.passes.loops raster.compiler.passes.forward raster.compiler.passes.reverse
    raster.compiler.passes.derivative raster.compiler.passes.fusion
    raster.compiler.passes.checkpoint])

(def ^:private exceptions
  "Requires against R2's direction, as [from to], each with its reason."
  '{[raster.compiler.ir.scalar-op raster.compiler.backend.intrinsics]
    "the operation table sits in raster-core's backend until it is an op-descriptor facet (owed since 1.1)"
    [raster.compiler.passes.stage raster.core]
    "resolve-deftm-var, the one resolver of a deftm Var to its method and specialization"
    [raster.compiler.passes.derivative raster.numeric]
    "the rules name raster.numeric operations, which the validator admits only once loaded"
    [raster.compiler.passes.derivative raster.math]
    "as raster.numeric, for exp and log"
    [raster.compiler.passes.fusion raster.compiler.pass]
    "the closed pipeline runner of the module root, a leaf over clojure.set"})

(defn- layer
  "R2 layers. A namespace outside raster.* is a library, outside R2."
  [lib]
  (let [lib (str lib) starts? #(str/starts-with? lib %)]
    (cond (starts? "raster.compiler.ir.") :ir
          (starts? "raster.compiler.passes.") :passes
          (or (starts? "raster.compiler.support.")
              (and (starts? "raster.compiler.core.") (core-source? lib))) :core
          (starts? "raster.") :other
          :else :library)))

(def ^:private may-require {:ir #{:ir :core :library} :passes #{:ir :passes :core :library}})

(defn- lib-names [spec]
  (cond (symbol? spec) [spec]
        (or (empty? (rest spec)) (keyword? (second spec))) [(first spec)]
        :else (map #(symbol (str (first spec) "." (if (sequential? %) (first %) %))) (rest spec))))

(defn- requires
  "The static requires of a namespace's ns form, and the namespace of each
  quoted symbol its source passes to requiring-resolve or resolve."
  [lib]
  (let [text (slurp (io/resource (str (-> (str lib) (str/replace "." "/") (str/replace "-" "_")) ".clj")))
        [_ _ & clauses] (read-string text)]
    (concat (for [clause clauses :when (and (seq? clause) (#{:require :use} (first clause)))
                  spec (rest clause) :when (not (keyword? spec))
                  lib (lib-names spec)]
              lib)
            (map (comp symbol second) (re-seq #"\((?:requiring-)?resolve\s+'([^\s/()]+)/" text)))))

(deftest layers
  ;; R2 over every namespace slice 1 added or changed: ir requires ir and
  ;; raster-core's compiler core and support; passes also passes.
  (let [edges (for [from slice-1 to (requires from)] [from to])
        allowed? (fn [[from to :as edge]]
                   (or (contains? exceptions edge) ((may-require (layer from)) (layer to))))]
    (is (= (set slice-1) (set (map first edges))))
    (is (empty? (remove allowed? edges)) (pr-str (remove allowed? edges)))
    (is (= (set (keys exceptions)) (set (filter exceptions edges))) "an unused exception")))
