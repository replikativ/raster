(ns raster.phase-a
  "Use check for numerical probes under load. Only record emits timings."
  (:require [clojure.java.io :as io]
            [clojure.java.shell :as sh]
            [raster.phase-a-timing :as timing]
            [raster.core :refer [ftm]]
            [raster.dp5-fixture :as dp]
            [raster.compiler.pipeline :as pipe]
            [raster.numeric :as n]
            [raster.ad.forward :as ad]
            [raster.ode.core :as ode]
            [raster.mnist-data :as data]
            [raster.mnist-bench :as mn]
            [raster.params :as params]
            [raster.dl.optim :as optim]))

(defn- ensure! [p details]
  (when-not p (throw (ex-info "Phase A check failed" details))))

(defn- near! [ref x tol]
  (ensure! (and (Double/isFinite (double x))
                (<= (abs (- x ref)) (* tol (max 1e-12 (abs ref)))))
           {:expected ref :actual x :tolerance tol}))

(defn- trajectory [solver rhs tf]
  (solver rhs dp/u0 0.0 tf 0.01 1e-8 1e-6))

(defn- short-run [solver rhs]
  (let [count! (volatile! 0)
        counted (ftm [du :- (Array double) u :- (Array double) t :- Double]
                  (vswap! count! inc)
                  (rhs du u t))
        u (trajectory solver counted 1.0)]
    (ensure! (and (pos? @count!) (zero? (rem @count! 7))) {:rhs-calls @count!})
    {:attempts (quot @count! 7) :u (vec u)}))

(defn- lorenz [record?]
  (let [reference (short-run dp/clj-solve-dp5 dp/clj-lorenz!)
        aot (delay (pipe/compile-aot #'dp/solve-dp5-aot :simd? false))]
    (mapv (fn [[label solver rhs]]
            (let [solver (force solver)
                  run (short-run solver rhs)
                  f #(trajectory solver rhs 100.0)]
              (ensure! (= 3 (count (:u run))) run)
              (ensure! (= (:attempts run) (:attempts reference)) run)
              (doseq [[x y] (map vector (:u reference) (:u run))] (near! x y 1e-9))
              (ensure! (every? #(Double/isFinite %) (f)) {:tier label})
              (merge {:tier label} run (when record? (timing/measure f 3000 301)))))
          [[:clojure dp/clj-solve-dp5 dp/clj-lorenz!]
           [:lazy dp/solve-dp5-deftm dp/lorenz-ftm]
           [:aot aot dp/lorenz-ftm]])))

(defn- lotka [record?]
  (let [p [1.5 1.0 3.0 1.0]
        solve (fn [[a b c d]]
                (let [rhs (fn [[x y] _]
                            [(n/- (n/* a x) (n/* b (n/* x y)))
                             (n/- (n/* d (n/* x y)) (n/* c y))])]
                  (last (:us (ode/solve (ode/->RK4)
                                       (ode/generic-ode-problem rhs [1.0 1.0] 0.0 1.0)
                                       0.01)))))
        seeds (mapv #(ad/make-dual (p %) (assoc [0.0 0.0 0.0 0.0] % 1.0)) (range 4))
        f #(solve seeds)
        jac (mapv #(vec (:partials %)) (f))
        h 1e-5]
    (ensure! (= [4 4] (mapv count jac)) {:jac jac})
    (doseq [i (range 4)
            :let [hi (solve (update p i + h)) lo (solve (update p i - h))]
            j (range 2)]
      (near! (/ (- (nth hi j) (nth lo j)) (* 2 h)) (get-in jac [j i]) 1e-6))
    (merge {:jacobian jac} (when record? (timing/measure f 100 51)))))

(defn- training [record? model]
  (let [dir (data/data-dir)
        x (first (data/parse-idx-images (str dir "/train-images-idx3-ubyte.gz") :double 1))
        y (first (data/parse-idx-labels (str dir "/train-labels-idx1-ubyte.gz") :double 1))
        init #(let [rng (java.util.Random. 42)]
                (if (= model :mlp) (data/init-mlp 128 rng :double) (data/init-lenet rng :double)))
        m (if (= model :mlp) #'mn/mlp-loss-f64 #'mn/lenet-loss-f64)
        w (init) ref (init)
        loss (m ref x y)
        [_ grad] ((params/value+grad m) ref x y)
        train (:train-fn (params/compile-train-step m {:optimizer :sgd}))
        step #(train w x y 1.0 0.01)]
    (near! loss (step) 1e-8)
    (doseq [[k a] ref]
      (let [g (get grad k) size (alength a)]
        (optim/clip-grad-norm! g size 1.0)
        (optim/sgd-step! a g size 0.01)
        (dotimes [i size]
          (ensure! (< (abs (- (aget a i) (aget (get w k) i))) 1e-9) {:leaf k :index i}))))
    (merge {:loss loss} (when record? (timing/measure step 500 201)))))

(defn -main [mode & tasks]
  (ensure! (#{"check" "record"} mode) {:mode mode})
  (let [record? (= mode "record")
        load (when record? (timing/idle!))
        rows (mapv (fn [task]
                     (println "Checking" task) (flush)
                     (let [result (case task
                                    "lorenz" (lorenz record?)
                                    "lotka" (lotka record?)
                                    ("mlp" "lenet") (training record? (keyword task)))]
                       (when-not record? (prn result))
                       [task result]))
                   (or (seq tasks) ["lorenz" "lotka" "mlp" "lenet"]))]
    (when record?
      (let [rev (sh/sh "git" "rev-parse" "HEAD")]
        (ensure! (zero? (:exit rev)) rev)
        (prn {:commit (.trim (:out rev))
              :beichte (str (io/resource "beichte/core.clj"))
              :blas (System/getProperty "raster.openblas.path")
              :vm (System/getProperty "java.vm.name") :jdk (System/getProperty "java.runtime.version")
              :device (second (re-find #"model name\s+: (.+)" (slurp "/proc/cpuinfo")))
              :start-load load :end-load (timing/idle!) :rows rows}))))
  (shutdown-agents))
