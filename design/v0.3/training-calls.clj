(ns training-calls
  "Isolated experiment. Run in a fresh process, never in a shared REPL.
   Both counterfactuals override compiler decisions for one fixture only."
  (:require [clojure.test :as test]
            [raster.compiler.pipeline-quality-test :as fixture]
            [raster.compiler.pipeline :as pipeline]
            [raster.compiler.backend.jvm.bytecode :as bc]
            [raster.compiler.passes.scalar.normal-return :as normal]
            [raster.tooling.inspect :as inspect])
  (:import [java.lang.management ManagementFactory]
           [com.sun.management ThreadMXBean]))

(defn compile-step []
  (pipeline/compile-aot #'fixture/test-train-step :simd? false))

(defn helper-trial []
  (let [original normal/result-fact]
    (with-redefs [normal/result-fact
                  (fn [expr env]
                    (if (and (seq? expr) (= 2 (count expr))
                             (#{'clojure.core/long 'clojure.core/double} (first expr)))
                      {:presence :present}
                      (original expr env)))]
      (compile-step))))

(defn store-trial []
  ;; Intentionally overbroad. Tests an upper bound on removing boxing,
  ;; including nested arguments. See jvm-float.md for the counterexample.
  (let [store @#'bc/emit-aset-intrinsic emit @#'bc/emit-form]
    (with-redefs-fn
      {#'bc/emit-aset-intrinsic
       (fn [code [_ _ value :as args] locals ctx]
         (store code args locals (assoc ctx ::store value)))
       #'bc/emit-form
       (fn [code expr locals ctx]
         (emit code expr locals
               (cond-> (dissoc ctx ::store)
                 (and (identical? (::store ctx) expr) (seq? expr) (= '. (first expr)))
                 (dissoc :preserve-source-call-results? :object-call-result?))))}
      compile-step)))

(defn checked [label build]
  (let [step (build)
        diag (inspect/compiled-diagnostics #'fixture/test-train-step)
        text (with-out-str (inspect/disassemble (:statics-bytes diag) {:method "compute"}))]
    (binding [test/*report-counters* (ref test/*initial-report-counters*)]
      (#'fixture/check-sgd-updates! step)
      (when-not (and (pos? (:pass @test/*report-counters*))
                     (test/successful? @test/*report-counters*))
        (throw (ex-info "Invalid step" {:variant label}))))
    (prn label :boxes (count (re-seq #"\.valueOf\(" text))
         :double-unboxes (count (re-seq #"Number\.doubleValue" text)))
    step))

(defn measure [step width reps]
  (let [w1 (double-array (* 16 width) 0.001) b1 (double-array width 0.01)
        w2 (double-array (* width width) 0.0001) b2 (double-array width 0.01)
        x (double-array 16 0.01) y (doto (double-array width) (aset 0 1.0))
        ^ThreadMXBean bean (ManagementFactory/getThreadMXBean)
        tid (.threadId (Thread/currentThread))
        run #(step w1 b1 w2 b2 x y 0.0)]
    (dotimes [_ (quot reps 2)] (run))
    (let [bytes (.getThreadAllocatedBytes bean tid) start (System/nanoTime)]
      (dotimes [_ reps] (run))
      {:ns (quot (- (System/nanoTime) start) reps)
       :bytes (quot (- (.getThreadAllocatedBytes bean tid) bytes) reps)
       :loss (run)})))

(try
  (let [steps {:base (checked :base compile-step)
               :helper (checked :helper helper-trial)
               :store (checked :store store-trial)}]
    (doseq [[width reps] [[4 50000] [160 1000]]]
      (let [results (for [label [:base :helper :store :store :helper :base]]
                      (let [result (measure (steps label) width reps)]
                        (prn width label result)
                        (:loss result)))]
        (when-not (apply = results)
          (throw (ex-info "Loss mismatch" {:width width}))))))
  (finally (shutdown-agents)))
