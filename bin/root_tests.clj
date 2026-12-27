;; list <known>: the namespaces under test/ without those the known failures skip.
;; run <list> <out>: tests the namespaces of a list one after the other and
;; appends {:start ns} and the result of each to <out>. A failure that a test
;; provokes and counts in counters of its own is none.
;; compare <known> <out>: what differs from the known failures.
(require '[clojure.edn :as edn] '[clojure.java.io :as io] '[clojure.string :as str]
         '[clojure.test :as test])

(def failures "The failing assertions of each test Var: [count first-message]." (atom {}))
(def current (atom nil))
(def counters "The counters of the namespace under test." (atom nil))

(defn short-text [x] (let [s (str x)] (subs s 0 (min 260 (count s)))))

(defn note! [message]
  (when (identical? @counters test/*report-counters*)
    (swap! failures update (name (or @current 'fixture))
           (fn [[n text]] [(inc (or n 0)) (or text (short-text message))]))))

(defmethod test/report :begin-test-var [m] (reset! current (:name (meta (:var m)))))
(defmethod test/report :fail [m]
  (test/inc-report-counter :fail) (note! (pr-str (:expected m))))
(defmethod test/report :error [{:keys [actual]}]
  (test/inc-report-counter :error)
  (note! (if (instance? Throwable actual)
           (str (.getSimpleName (class actual)) " " (ex-message actual) " " (some-> actual ex-cause ex-message))
           actual)))

(defn test-namespace [n]
  (reset! failures {})
  (reset! current nil)
  (try
    (require n)
    (let [selected? #(let [m (meta %)] (and (:test m) (not (:perf m)) (not (:statistical m))))]
      (binding [test/*report-counters* (ref test/*initial-report-counters*)]
        (reset! counters test/*report-counters*)
        (test/test-vars (filter selected? (vals (ns-interns n))))
        (assoc (select-keys @test/*report-counters* [:test :pass :fail :error])
               :failures @failures)))
    (catch Throwable e
      {:failures {"load" [1 (short-text (str (ex-message e) " " (some-> e ex-cause ex-message)))]}})))

(defn run [in out]
  (doseq [n (map symbol (str/split-lines (slurp in)))]
    (spit out (str (pr-str {:start n}) "\n") :append true)
    (let [started (System/nanoTime)
          result (test-namespace n)]
      (spit out (str (pr-str (assoc result :ns n :seconds (quot (- (System/nanoTime) started) 1000000000))) "\n")
            :append true))))

(defn root-namespaces [known]
  (let [skipped (set (mapcat :skip (edn/read-string (slurp known))))]
    (->> (file-seq (io/file "test"))
         (map #(.getPath %))
         (filter #(str/ends-with? % "_test.clj"))
         (map #(-> % (subs 5 (- (count %) 4)) (str/replace "/" ".") (str/replace "_" "-") symbol))
         (remove skipped)
         sort)))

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

(let [[command a b] *command-line-args*
      code (case command
             "list" (do (run! println (root-namespaces a)) 0)
             "run" (do (run a b) 0)
             "compare" (compare-known a b))]
  (shutdown-agents)
  (System/exit code))
