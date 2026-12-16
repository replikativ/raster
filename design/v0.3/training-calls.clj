(ns training-calls
  "Isolated experiment. Run in a fresh process, never in a shared REPL.
   The control disables immediate consumer evidence for this fixture."
  (:require [clojure.test :as test]
            [raster.compiler.pipeline-quality-test :as fixture]
            [raster.compiler.pipeline :as pipeline]
            [raster.compiler.backend.jvm.bytecode :as bc]
            [raster.tooling.inspect :as inspect])
  (:import [java.lang.management ManagementFactory]
           [com.sun.management ThreadMXBean]))

(defn compile-step []
  (pipeline/compile-aot #'fixture/test-train-step :simd? false))

(defn control []
  (let [emit @#'bc/emit-input]
    (with-redefs-fn {#'bc/emit-input (fn [code expr locals ctx _]
                                     (emit code expr locals ctx nil))}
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

(defn compare-steps []
  (let [steps {:base (checked :base control)
               :consumer (checked :consumer compile-step)}]
    (doseq [[width reps] [[4 50000] [160 1000]]]
      (let [results (for [label [:base :consumer :consumer :base]]
                      (let [result (measure (steps label) width reps)]
                        (prn width label result)
                        (:loss result)))]
        (when-not (apply = results)
          (throw (ex-info "Loss mismatch" {:width width})))))))

(defn profile-step [file]
  (let [step (checked :step compile-step)]
    (prn :warm (measure step 160 2000))
    (with-open [recording (jdk.jfr.Recording.)]
      (-> (.enable recording "jdk.ObjectAllocationSample")
          (.withStackTrace) (.with "throttle" "2000/s"))
      (.start recording)
      (prn :hot (measure step 160 12000))
      (.stop recording)
      (.dump recording (.toPath (java.io.File. file))))))

(try
  (if-let [file (System/getProperty "raster.probe.jfr")]
    (profile-step file)
    (compare-steps))
  (finally (shutdown-agents)))
