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
            [raster.compiler.passes.reverse :as r]
            [raster.compiler.passes.reverse-test :as rt]))

(def ^:private pool
  [0.37 -1.25 -0.0 2.5 ##NaN 1e300 ##-Inf 0.0 -3.75 4.9e-324 ##Inf 0.125 -7.0])

(defn- element [dtype adversarial? j]
  (let [x (if adversarial? (pool (mod (+ 3 (* 5 j)) (count pool))) (- (* 0.37 (inc j)) 1.1))]
    (if (= :float dtype) (unchecked-float x) x)))

(defn arguments
  "Interpreter arguments (vectors) for a program at extent k."
  [[_ {:keys [inputs values]}] k adversarial?]
  (mapv (fn [id]
          (let [{:keys [dtype shape]} (values id)]
            (cond (empty? shape) (element dtype adversarial? 1)
                  (= :long dtype) (vec (repeat k 0))
                  :else (let [m (if (symbol? (first shape)) k (first shape))]
                          (mapv #(element dtype adversarial? %) (range m))))))
        inputs))

(defn native
  "The arguments as the compiled function takes them."
  [[_ {:keys [inputs values]}] args]
  (mapv (fn [id x]
          (if (vector? x)
            (case (:dtype (values id)) :double (double-array x) :float (float-array x) :long (long-array x))
            x))
        inputs args))

(defn bits [xs]
  (mapv #(if (instance? Float %) [:f (Float/floatToRawIntBits %)] [:d (Double/doubleToRawLongBits %)])
        (flatten (map #(if (or (vector? %) (.isArray (class %))) (vec %) %) xs))))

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
      (cond
        (some #(and (seq? %) (ir/indexed-op? (first %))) (tree-seq coll? seq (nth program 2)))
        (is (= :lowering (:declined result)) (pr-str label pass))
        (seq (ir/free-sizes program))
        (is (= {:declined :free-size :sizes (ir/free-sizes program)} result) (pr-str label pass))
        :else
        (do (vswap! compiled inc)
            (is (fn? result) (pr-str label pass result))
            (doseq [k [0 1 2 7] adversarial? [false true]]
              (is (equal-to-interpreter? program result k adversarial?) (pr-str label pass k adversarial?))))))
    (is (<= 30 @compiled))))

(deftest refusals
  (let [compiled (jvm/compile-program (symbolic #(o/quotients :double %)))]
    (is (= {:reason :size :size 'n :lengths [2 3] :inputs '[x y]}
           (try (compiled (double-array 2) (double-array 3)) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e))))))
  (let [compiled (jvm/compile-program (o/quotients :double 2))]
    (is (= {:reason :size :size 2 :lengths [2 3] :inputs '[x]}
           (try (compiled (double-array 3) (double-array 2)) nil
                (catch clojure.lang.ExceptionInfo e (ex-data e))))))
  (is (= {:declined :lowering :kind 'gather} (jvm/compile-program (#'rt/indexed-program 3))))
  (let [free (list 'soac-program
                   {:inputs '[c] :effects #{} :sizes '[m]
                    :values {'c (o/tensor []) 'y (o/tensor '[m])} :equations {'e {:effects #{} :aliases {}}}}
                   '[(= e [y] (map {:index i :extent m} [] [c] (lambda [c] (region [] [c]))))]
                   '[y])]
    (is (= {:declined :free-size :sizes '[m]} (jvm/compile-program free))))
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
  ;; Raster namespaces: raster.compiler.ir.*, raster.compiler.passes.loops,
  ;; raster.compiler.support.*, raster.compiler.core.* from raster-core, and
  ;; raster.compiler.backend.intrinsics (read by ir.scalar-op; owed since 1.1).
  (let [libs (loaded-in-fresh-jvm 'raster.compiler.passes.loops)
        raster (filter #(str/starts-with? % "raster") libs)
        allowed? (fn [lib]
                   (or (str/starts-with? lib "raster.compiler.ir.")
                       (str/starts-with? lib "raster.compiler.support.")
                       (= lib "raster.compiler.passes.loops")
                       (= lib "raster.compiler.backend.intrinsics")
                       (and (str/starts-with? lib "raster.compiler.core.") (core-source? lib))))]
    (is (some #{"raster.compiler.passes.loops"} raster))
    (is (empty? (remove allowed? raster)) (pr-str (remove allowed? raster)))))
