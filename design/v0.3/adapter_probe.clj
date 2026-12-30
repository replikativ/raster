;; Run on CUDA with test and modules/raster-compiler/test on the classpath.
;; Each invocation takes four Adam steps. Compare repeated fixed inputs
;; with a training trajectory carrying every updated array between calls.
(require '[raster.gpu.adapter-fixture :as adapter]
         '[raster.gpu.cuda-provider :as cuda]
         '[raster.gpu.device :as device])

(defn- release [xs] (run! device/release! (remove number? xs)))
(defn- check! [expected actual]
  (assert (= (count expected) (count actual) 7))
  (doseq [[a b] (map vector expected actual)]
    (assert (java.util.Arrays/equals ^floats a ^floats b))
    (assert (every? #(Float/isFinite (float %)) b))))

(defn- run-trial [gpu f host feedback? counts]
  (let [inputs (mapv #(if (number? %) % (device/put gpu %)) host)
        fixed (subvec inputs 0 4)
        initial (subvec inputs 4)
        {:keys [result peak start]} (device/measure-memory gpu #(apply f inputs))
        extra (- (:in-use peak) (:in-use start))]
    (assert (= extra (:extra-bytes (meta f))))
    (release result)
    (loop [i 0 state initial times []]
      (when (= i 4) (vreset! counts {}))
      (let [t (System/nanoTime)
            out (apply f (into fixed state))
            last? (= i 24)
            _ (when feedback? (release state))
            times (cond-> times (>= i 4) (conj (/ (- (System/nanoTime) t) 1e6)))]
        (when-not (or feedback? last?) (release out))
        (if last?
          (let [stats @counts answer (mapv device/fetch out)]
            (release out)
            (release (if feedback? fixed inputs))
            (assert (zero? (get-in (device/measure-memory gpu (constantly nil)) [:end :in-use])))
            {:times times :answer answer :extra extra :peak (:in-use peak) :events stats})
          (recur (inc i) (if feedback? out initial) times))))))

(defn- probe [gpu shape counts]
  (let [programs (apply adapter/programs shape)
        host (apply adapter/inputs shape)
        modes [:ordered :joined :graph :auto]
        compile-mode (fn [mode]
                       (let [f (device/load-scope gpu programs (adapter/training 4)
                                                  {:permissions #{:target-functions} :submission-mode mode})]
                         (when-not (fn? f) (throw (ex-info "Submission unavailable" f)))
                         f))
        runs (zipmap modes (map compile-mode modes))]
    (doseq [feedback? [false true]]
      (let [order (mapcat #(take 4 (drop % (cycle modes))) (range 4))
            trials (reduce (fn [results mode]
                             (let [r (run-trial gpu (runs mode) host feedback? counts)
                                   ref (or (:reference results) (:answer r))]
                               (check! ref (:answer r))
                               (-> results (assoc :reference ref)
                                   (update mode conj (dissoc r :answer)))))
                           {} order)]
        (doseq [mode modes
                :let [rs (trials mode)
                      ts (vec (sort (mapcat :times rs)))]]
          (prn shape feedback? mode :median-ms (/ (+ (ts 41) (ts 42)) 2)
               :p10 (ts 8) :p90 (ts 75)
               :extra (:extra (first rs)) :peak (:peak (first rs))
               :events (apply merge-with + (map :events rs))))))))

(let [p (cuda/open) counts (volatile! {})
      tracked (reduce (fn [m k] (assoc m k (fn [& args]
                                             (vswap! counts update k (fnil inc 0))
                                             (apply (p k) args))))
                      p [:record :replay :launch-joined :download])]
  (with-open [gpu (device/open tracked {:width 128 :limit 64})]
    (doseq [shape [[16 128 4] [64 512 8] [128 1024 16]]]
      (probe gpu shape counts))))
