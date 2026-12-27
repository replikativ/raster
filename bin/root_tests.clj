;; list <known>: the namespaces under test/ without those the known failures skip.
;; quick <known> <seconds>: those of `list` that are not in the list of slow ones.
;; plan <list> <seconds> <n> <prefix>: divides a list into <prefix>1 … <prefix>n of
;; about equal duration, always in the same way.
;; seconds <out>: the slow namespaces of a run, as `quick` and `plan` read them.
;; run <list> <out>: tests the namespaces of a list one after the other and
;; appends {:start ns} and the result of each to <out>. A failure that a test
;; provokes and counts in counters of its own is none.
;; compare <known> <out>: what differs from the known failures.
(require '[clojure.edn :as edn] '[clojure.java.io :as io] '[clojure.string :as str]
         '[clojure.pprint :as pprint] '[clojure.test :as test])

(def failures "The failing assertions of each test Var: [count first-message]." (atom {}))
(def current (atom nil))
(def started "When the current test Var began." (atom 0))
(def slow "The milliseconds of each test Var that took a second or more." (atom {}))
(def counters "The counters of the namespace under test." (atom nil))

(defn short-text [x] (let [s (str x)] (subs s 0 (min 260 (count s)))))

(defn note! [message]
  (when (identical? @counters test/*report-counters*)
    (swap! failures update (name (or @current 'fixture))
           (fn [[n text]] [(inc (or n 0)) (or text (short-text message))]))))

(defn elapsed-ms [since] (quot (- (System/nanoTime) since) 1000000))

(defn cpu-ms
  "Processor time of this JVM. Unlike the clock it does not count other work of the machine."
  []
  (quot (.getProcessCpuTime ^com.sun.management.OperatingSystemMXBean
                            (java.lang.management.ManagementFactory/getOperatingSystemMXBean))
        1000000))

(defmethod test/report :begin-test-var [m]
  (reset! current (:name (meta (:var m))))
  (reset! started (System/nanoTime)))
(defmethod test/report :end-test-var [m]
  (let [ms (elapsed-ms @started)]
    (when (<= 1000 ms) (swap! slow assoc (name (:name (meta (:var m)))) ms))))
(defmethod test/report :fail [m]
  (test/inc-report-counter :fail) (note! (pr-str (:expected m))))
(defmethod test/report :error [{:keys [actual]}]
  (test/inc-report-counter :error)
  (note! (if (instance? Throwable actual)
           (str (.getSimpleName (class actual)) " " (ex-message actual) " " (some-> actual ex-cause ex-message))
           actual)))

(defn test-namespace [n]
  (reset! failures {})
  (reset! slow {})
  (reset! current nil)
  (try
    (let [since (cpu-ms)
          _ (require n)
          load-ms (- (cpu-ms) since)
          selected? #(let [m (meta %)] (and (:test m) (not (:perf m)) (not (:statistical m))))]
      (binding [test/*report-counters* (ref test/*initial-report-counters*)]
        (reset! counters test/*report-counters*)
        (test/test-vars (filter selected? (vals (ns-interns n))))
        (assoc (select-keys @test/*report-counters* [:test :pass :fail :error])
               :load-ms load-ms :slow @slow :failures @failures)))
    (catch Throwable e
      {:failures {"load" [1 (short-text (str (ex-message e) " " (some-> e ex-cause ex-message)))]}})))

(defn run [in out]
  (doseq [n (map symbol (str/split-lines (slurp in)))]
    (spit out (str (pr-str {:start n}) "\n") :append true)
    (let [since (System/nanoTime)
          cpu (cpu-ms)
          result (test-namespace n)]
      (spit out (str (pr-str (assoc result :ns n :cpu-ms (- (cpu-ms) cpu)
                                    :seconds (quot (elapsed-ms since) 1000))) "\n")
            :append true))))

(defn root-namespaces [known]
  (let [skipped (set (mapcat :skip (edn/read-string (slurp known))))]
    (->> (file-seq (io/file "test"))
         (map #(.getPath %))
         (filter #(str/ends-with? % "_test.clj"))
         (map #(-> % (subs 5 (- (count %) 4)) (str/replace "/" ".") (str/replace "_" "-") symbol))
         (remove skipped)
         sort)))

;; A namespace is slow from five processor seconds of its own, without what it loads.
(defn slow-seconds [out]
  (with-open [r (io/reader out)]
    (into (sorted-map)
          (for [{n :ns :keys [cpu-ms load-ms]} (map edn/read-string (line-seq r))
                :let [own (when n (quot (- cpu-ms (or load-ms 0)) 1000))]
                :when (and n (<= 5 own))]
            [n own]))))

(defn plan [in seconds n prefix]
  (let [seconds (edn/read-string (slurp seconds))
        cost #(get seconds % 1)
        parts (reduce (fn [parts nspace]
                        (let [i (apply min-key #(first (parts %)) (range (count parts)))]
                          (update parts i (fn [[total ns]] [(+ total (cost nspace)) (conj ns nspace)]))))
                      (vec (repeat n [0 []]))
                      (sort-by (juxt (comp - cost) str) (map symbol (str/split-lines (slurp in)))))]
    (dotimes [i n]
      (spit (str prefix (inc i)) (str/join (map #(str % "\n") (sort (second (parts i)))))))))

(defn compare-known [known out]
  (let [known (into {} (for [{:keys [tests]} (edn/read-string (slurp known)) [n vars] tests, v vars]
                         [[n v] true]))
        lines (with-open [r (io/reader out)] (mapv edn/read-string (line-seq r)))
        done (filter :ns lines)
        crashed (remove (set (map :ns done)) (keep :start lines))
        failed (into {} (concat (for [{n :ns f :failures} done [v why] f] [[n v] why])
                                (for [n crashed] [[n "crash"] [1 "the JVM ended"]])))
        started (set (keep :start lines))
        new (remove (comp known key) failed)
        gone (filter #(and (started (first %)) (not (failed %))) (keys known))]
    (println (count started) "namespaces," (reduce + (keep :pass done)) "assertions pass,"
             (count failed) "tests fail")
    (doseq [[[n v] [times why]] (sort-by (comp str key) new)] (println "NEW " n v (str times "x") why))
    (doseq [[n v] (sort-by str gone)] (println "PASSES, delete it from the list unless this host is the reason:" n v))
    (if (seq new) 1 0)))

(let [[command a b c d] *command-line-args*
      code (case command
             "list" (do (run! println (root-namespaces a)) 0)
             "quick" (do (run! println (remove (edn/read-string (slurp b)) (root-namespaces a))) 0)
             "plan" (do (plan a b (parse-long c) d) 0)
             "seconds" (do (println ";; Processor seconds of the slow root test namespaces, from bin/check-roots.")
                           (pprint/pprint (slow-seconds a)) 0)
             "run" (do (run a b) 0)
             "compare" (compare-known a b))]
  (shutdown-agents)
  (System/exit code))
