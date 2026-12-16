(ns training-calls
  "Isolated experiment. Run in a fresh process, never in a shared REPL.
   The control disables immediate consumer evidence for this fixture."
  (:require [clojure.test :as test]
            [raster.compiler.pipeline-quality-test :as fixture]
            [raster.compiler.pipeline :as pipeline]
            [raster.compiler.backend.jvm.hoisted :as h]
            [raster.compiler.backend.jvm.bytecode :as bc]
            [raster.tooling.inspect :as inspect])
  (:import [java.lang.management ManagementFactory]
           [java.lang.reflect Method InvocationTargetException]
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

;; Experimental substitution in an isolated JVM. The static path includes
;; reflection and an argument array. No compiler dispatch policy changes.
(defn compile-pair [source]
  (let [compile! h/compile-hoisted-class!
        found (atom [])
        capture (fn [& args]
                  (let [out (apply compile! args)]
                    (doseq [^Method m (.getDeclaredMethods ^Class (:statics-class out))
                            :when (= (.getName m) (munge (name (:name (meta source)))))]
                      (swap! found conj m))
                    out))
        step (with-redefs [h/compile-hoisted-class! capture]
               (compile-step))]
    (assert (= 1 (count @found)) (pr-str @found))
    [step (first @found)]))

(defn measure-kernel [f rows cols]
  (let [dy (double-array rows 0.5) w (double-array (* rows cols) 0.125)
        dx (double-array cols) reps (max 200 (quot 4000000 (* rows cols)))
        ^ThreadMXBean bean (ManagementFactory/getThreadMXBean) tid (.threadId (Thread/currentThread))]
    (dotimes [_ (quot reps 2)] (f dy w dx))
    (let [before (.getThreadAllocatedBytes bean tid) t (System/nanoTime)]
      (dotimes [_ reps] (f dy w dx))
      (prn [rows cols] :ns (quot (- (System/nanoTime) t) reps)
           :bytes (quot (- (.getThreadAllocatedBytes bean tid) before) reps) :result (aget dx 0)))))

(defn outcome [f [ys ws xs alias]]
  (let [dy (double-array ys) w (double-array ws)
        dx (case alias :dy dy :w w (double-array xs))
        bits #(mapv (fn [v] (Double/doubleToRawLongBits v)) %)
        result (try (identical? dx (f dy w dx))
                    (catch Exception e (class e)))]
    [result (bits dx) (bits w) (bits dy)]))

(def cases
  [[[2 3] [1 2 3 4 5 6] [0 0 0]]
   [[] [] [-1 -2]] [[1 2] [] []]
   [[1 2] [1 2 3] [42 43]]
   [[1 2] [1 2 3 4] nil :dy]
   [[2] [3 4] nil :w]
   [[-0.0 1] [1 -0.0 2 3] [0 0]]
   [[1.0 1.0 1.0] [1.0e16 1.0 -1.0e16] [0]]])

(defn compare-sibling []
  (let [source (ns-resolve 'raster.nn 'dense-backward-dx-into!_m_doubles_doubles_doubles)
        [step ^Method m] (compile-pair source)
        live @source
        direct (fn [dy w dx]
                 (try (.invoke m nil (object-array [dy w dx]))
                      (catch InvocationTargetException e (throw (.getCause e)))))]
    (doseq [c cases]
      (let [a (outcome live c) b (outcome direct c)]
        (assert (= a b) (pr-str [c a b]))))
    (with-redefs-fn {(ns-resolve 'raster.numeric '<) (constantly false)}
      #(assert (= (outcome live (first cases)) (outcome direct (first cases)))))
    (doseq [[r c] [[16 16] [160 160] [10 128]]
            [label f] [[:live live] [:static direct] [:static direct] [:live live]]]
      (print label "") (measure-kernel f r c))
    (doseq [[label f] [[:live live] [:static direct] [:live live]]]
      (let [calls (atom 0)
            observed (fn [dy w dx] (swap! calls inc) (f dy w dx))]
        (with-redefs-fn {source observed}
          #(binding [test/*report-counters* (ref test/*initial-report-counters*)]
             (#'fixture/check-sgd-updates! step)
             (assert (test/successful? @test/*report-counters*))
             (prn label :checks (:pass @test/*report-counters*) :calls @calls)))
        (assert (pos? @calls))))
    (doseq [width [4 160]]
      (let [results (mapv (fn [[label f]]
                            (let [result (with-redefs-fn {source f}
                                           #(measure step width (if (= 4 width) 10000 2000)))]
                              (prn :step width label result)
                              (:loss result)))
                          [[:live live] [:static direct] [:static direct] [:live live]])]
        (assert (apply = results))))))

(try
  (cond
    (= ["--guarded-sibling"] (vec *command-line-args*)) (load-file "design/v0.3/guarded-sibling.clj")
    (= ["--dense-sibling"] (vec *command-line-args*)) (compare-sibling)
    (System/getProperty "raster.probe.jfr") (profile-step (System/getProperty "raster.probe.jfr"))
    :else (compare-steps))
  (finally (shutdown-agents)))
