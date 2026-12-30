(ns raster.gpu.device-tuning-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.ir.axes-test :as axes]
            [raster.compiler.ir.ordered :as ir]
            [raster.gpu.cuda-provider :as cuda]
            [raster.gpu.cuda-nvrtc :as nvrtc]
            [raster.gpu.device :as device]
            [raster.gpu.device-tuning :as tuning]
            [raster.gpu.measurement :as measurement]
            [raster.gpu.tuning-cache :as cache]
            [raster.numeric])
  (:import [java.nio.file Files]
           [java.nio.file.attribute FileAttribute]))

(def ^:private doubled
  (axes/program '[n] '[x] '{x [n] y [n]}
                '[[e [y] (map {:axes [[i n]]} [[x [i]]] (lambda [v] (region [] [(raster.numeric/+ v v)])))]] '[y]))

(defn- reason [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(defn- simulated [test]
  (let [gpu :test-device
        live (atom #{})
        hold (fn [x] (swap! live conj x) x)
        profile {:dialect :cuda-c :facts {:driver-api-version 1 :name "fixture" :warp-size 32} :limits {:max-workgroup-size 64}}
        source #(str "kernel" (:map-width % 64))
        load! (fn [_ _ options]
                (with-meta #(hold (aclone ^double/1 %)) {:source (source options) :kernels [{:kind :map}]}))]
    (with-redefs [device/profile (constantly profile)
                  device/cut (constantly {:width 64})
                  device/toolchain (constantly {:nvrtc-version [13 1] :compiler-options ["--fmad=false"]})
                  device/lower (fn [_ _ options] {:module {:source (source options)}})
                  device/load load!
                  device/put (fn [_ x] (hold (aclone ^double/1 x)))
                  device/release! #(swap! live disj %)
                  device/fetch identity]
      (test gpu)
      (is (empty? @live)))))

(deftest search-checks-before-timing
  (simulated
   (fn [gpu]
     (is (= :destination (reason #(tuning/search gpu (ir/place doubled 'y 'x) [(double-array 1)] {}))))
     (is (= :options (reason #(tuning/search gpu doubled [(double-array 1)] {:gain -0.1}))))
     (testing "a mismatch or a download failure releases the trial outputs and the shared inputs"
       (let [counter (atom 0)]
         (with-redefs [device/fetch (fn [_] (double-array [(if (= 1 (swap! counter inc)) 0.0 -0.0)]))]
           (is (= :numbers (reason #(tuning/search gpu doubled [(double-array 1)] {}))))))
       (with-redefs [device/fetch (fn [_] (throw (ex-info "no data" {:reason :download})))]
         (is (= :download (reason #(tuning/search gpu doubled [(double-array 1)] {})))))))))

(deftest remeasure-and-store
  (simulated
   (fn [gpu]
     (let [args [(double-array 4)]
           answers (atom [0.5 1.1])
           root (.toFile (Files/createTempDirectory "raster-device-tuning" (make-array FileAttribute 0)))]
       (binding [cache/*cache-root* root]
         (try
           (with-redefs [measurement/measure-interleaved!
                         (fn [_ & {:keys [rounds]}]
                           (let [ratio (first @answers)]
                             (swap! answers next)
                             {:measurements {:w64 {:samples-ns (repeat rounds 1.0)} :w32 {:samples-ns (repeat rounds ratio)}}}))]
             (let [result (tuning/search gpu doubled args {})]
               (is (= 0.5 (:ratio (second (:trials result)))))
               (is (= 1.1 (:ratio (second (:confirmation result)))))
               (is (= {:map-width 64} (:choice result)))
               (is (nil? (tuning/kept gpu doubled args {})))
               (tuning/keep! result)
               (is (= (:choice result) (tuning/kept gpu doubled args {})))
               (is (nil? (tuning/kept gpu doubled [(double-array 5)] {})))
               (is (nil? (tuning/kept gpu doubled args {:map-width 32})))
               (doseq [changed [nil {:nvrtc-version [13 2] :compiler-options ["--fmad=false"]}
                                {:nvrtc-version [13 1] :compiler-options ["--fmad=true"]}]]
                 (with-redefs [device/toolchain (constantly changed)]
                   (is (nil? (tuning/kept gpu doubled args {})))))
               (with-redefs [device/profile (constantly {:facts {:driver-api-version 2 :name "fixture"}})]
                 (is (nil? (tuning/kept gpu doubled args {}))))
               (with-redefs [device/profile (constantly {:facts {}})]
                 (is (nil? (tuning/kept gpu doubled args {}))))))
           (finally (doseq [f (reverse (file-seq root))] (.delete f)))))))))

(deftest grid-limits-depend-on-width-and-size
  (let [id (atom 0)
        launches (atom [])
        provider {:target :cuda-c
                  :facts {:max-workgroup-size 64 :warp-size 32 :max-grid-dimensions [2 1 1]}
                  :compile (fn [_ _] {}) :unload (fn [_])
                  :allocate (fn [_] (swap! id inc)) :free (fn [_])
                  :upload (fn [_ _]) :download (fn [_ _])
                  :launch (fn [_ xs] (swap! launches into (map (comp :width first) xs)))
                  :wait (fn []) :close (fn [])}
        args [(double-array 65)]]
    (with-open [gpu (device/open provider {:width 64 :limit 1})]
      (let [{:keys [trials declined-widths choice]} (tuning/search gpu doubled args {:map-width nil :rounds 1})]
        (is (= {:map-width 64} choice))
        (is (= [64] (mapv :map-width trials)))
        (is (= {:declined :grid :groups 3 :limit 2} (select-keys (declined-widths 32) [:declined :groups :limit])))
        (is (= #{64} (set @launches))))
      (is (= :grid (reason #(tuning/search gpu doubled args {:map-width 32})))))))

(deftest other-errors-propagate
  (simulated
   (fn [gpu]
     (let [f device/load]
       (with-redefs [device/load (fn [g p opts]
                                   (if (= 32 (:map-width opts))
                                     (fn [_] (throw (ex-info "launch failed" {:reason :launch})))
                                     (vary-meta (f g p opts) assoc :kernels [{:kind :grid}])))]
         (is (= :launch (reason #(tuning/search gpu doubled [(double-array 2)] {})))))))))

(deftest on-cuda
  (when-let [provider (try (cuda/open) (catch clojure.lang.ExceptionInfo e (println "no CUDA:" (ex-message e)) nil))]
    (with-open [gpu (device/open provider {:width 128 :limit 4})]
      (let [xs (double-array (range 3073))
            {:keys [trials choice]} (tuning/search gpu doubled [xs] {:rounds 2})]
        (is (= (nvrtc/version) (:nvrtc-version (device/toolchain gpu))))
        (is (some #{"--fmad=false"} (:compiler-options (device/toolchain gpu))))
        (is (= 128 (:map-width (first trials))))
        (is (< 1 (count trials)))
        (is (every? #(pos? (:ratio %)) trials))
        (let [input (device/put gpu xs)
              output ((device/load gpu doubled choice) input)]
          (is (= (mapv #(+ % %) xs) (vec (device/fetch output))))
          (device/release! input)
          (device/release! output))))))
