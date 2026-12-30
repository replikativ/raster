(ns raster.compiler.target-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.target :as target]))

(def ^:private driver
  {:name "device" :driver-api-version 12030 :compute-capability [8 6] :warp-size 32
   :max-workgroup-size 256 :max-block-dimensions [160 256 64] :max-grid-dimensions [65535 1 1]
   :shared-local-memory 0 :free-memory-bytes 100 :context :opaque :peak-flops-dp 1e9})

(def ^:private catalogue
  {:warp-size 16 :max-workgroup-size 1024 :shared-local-memory 49152 :sm-count 8
   :memory-bandwidth-gb-s 100.0 :peak-flops-sp 5e9 :peak-flops-dp 2e9})

(def ^:private profile
  (target/device-profile :cuda-c driver catalogue
                         {:memory-bandwidth-gb-s 80.0 :launch-ns 5 :name "other" :max-workgroup-size 2048 :warp-size 64}))

(deftest separate-limits-and-estimates
  (is (= :cuda-c (:dialect profile)))
  (is (= (select-keys driver [:max-workgroup-size :max-block-dimensions :max-grid-dimensions :shared-local-memory])
         (:limits profile)))
  (is (= {:name "device" :driver-api-version 12030 :compute-capability [8 6] :warp-size 32
          :multiprocessor-count 8 :memory-bandwidth-gb-s 80.0 :peak-flops-sp 5e9 :peak-flops-dp 1e9 :launch-ns 5}
         (:facts profile)))
  (is (= (set (keys (merge (:limits profile) (:facts profile)))) (set (keys (:origins profile)))))
  (is (= [:driver :driver :driver :catalogue :measured :catalogue :driver :measured]
         (map (:origins profile) [:name :max-workgroup-size :warp-size :multiprocessor-count
                                  :memory-bandwidth-gb-s :peak-flops-sp :peak-flops-dp :launch-ns])))
  (doseq [bad [0 -1 ##Inf ##-Inf ##NaN nil "unknown"]]
    (let [p (target/device-profile :cuda-c {} catalogue {:memory-bandwidth-gb-s bad})]
      (is (= 100.0 (get-in p [:facts :memory-bandwidth-gb-s])))
      (is (= :catalogue (get-in p [:origins :memory-bandwidth-gb-s]))))))

(deftest bounded-widths
  (is (= [64 32 128] (target/candidate-widths profile 64)))
  (is (= [32 64 128] (target/candidate-widths profile 256)))
  (is (= [7 32 64 128] (target/candidate-widths profile 7)))
  (let [p (target/device-profile :other nil catalogue nil)]
    (is (empty? (:limits p)))
    (is (= [96] (target/candidate-widths p 96))))
  (is (= [64] (target/candidate-widths (target/device-profile :other {:max-workgroup-size 128} nil nil) 64))))

(deftest estimates-only-use-required-rates
  (is (nil? (target/estimate-ns {} {:flops-sp 1})))
  (is (= 30.0 (target/estimate-ns profile {:bytes 1600 :flops-sp 20 :flops-dp 6 :launches 2})))
  (is (= 15.0 (target/estimate-ns profile {:bytes 80 :flops-sp 20 :flops-dp 6 :launches 1})))
  (let [p (target/device-profile :other {} {} {:peak-flops-sp 1e9})]
    (is (= 0.0 (target/estimate-ns p {})))
    (is (= 7.0 (target/estimate-ns p {:flops-sp 7})))
    (doseq [work [{:flops-dp 1} {:bytes 1} {:launches 1} {:flops-sp -1} {:flops-sp ##NaN} {:bytes nil}]]
      (is (nil? (target/estimate-ns p work))))))
