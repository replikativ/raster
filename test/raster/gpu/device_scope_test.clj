(ns raster.gpu.device-scope-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.reverse :as reverse]
            [raster.compiler.passes.reverse-test :as recurrence]
            [raster.compiler.passes.scope :as scope]
            [raster.compiler.passes.scope-test :as fixture]
            [raster.gpu.cuda-provider :as cuda]
            [raster.gpu.device :as d]))

(def cut {:width 8 :limit 4})
(def opts {:permissions #{}})
(defn- error [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))
(defn- in-use [gpu] (get-in (d/measure-memory gpu (constantly nil)) [:end :in-use]))

(defn- chain [n]
  {:inputs '[a] :outputs [n 'a n]
   :calls (mapv (fn [i] [[(inc i)] :double [(if (zero? i) 'a i)]]) (range n))})

(defn- instrumented []
  (let [events (atom []) fail (atom nil) n (atom 0)
        event (fn [k & args]
                (swap! events conj (into [k] args))
                (when (and @fail (@fail k))
                  (throw (ex-info "Injected" {:step k}))))
        provider {:target :cuda-c
                  :compile (fn [_ _] (event :compile) :module)
                  :unload #(event :unload %)
                  :allocate (fn [bytes] (event :allocate bytes) (* 4096 (swap! n inc)))
                  :free #(event :free %)
                  :upload (fn [p _] (event :upload p))
                  :download (fn [p _] (event :download p))
                  :launch (fn [_ batch] (event :launch batch))
                  :wait #(event :wait) :close #(event :close)}]
    {:provider provider :events events :fail fail}))

(deftest preflight-and-reuse
  (let [{:keys [provider events]} (instrumented)]
    (with-open [gpu (d/open provider cut)]
      (let [p {:double (fixture/twice 64)}
            load #(d/load-scope gpu (assoc p :unused (:double p)) (chain 8) (assoc opts :max-extra-bytes %))
            ;; workspace, two alternating destinations and one exported array
            needed (+ 256 (* 3 512))]
        (is (= {:declined :live-budget :required needed} (load (dec needed))))
        (is (empty? @events))
        (let [run (load needed)
              a (d/put gpu (double-array 64))
              short (d/put gpu (double-array 63))]
          (is (= needed (:extra-bytes (meta run))))
          (is (= 1 (count (filter #{[:compile]} @events))))
          (reset! events [])
          (is (= :size (:reason (error #(run short)))))
          (is (= :arity (:reason (error #(run a a)))))
          (is (= :argument (:reason (error #(run 1.0)))))
          (is (empty? @events))
          (doseq [k (range 2)]
            (reset! events [])
            (let [{:keys [result peak start]} (d/measure-memory gpu #(run a))
                  launches (keep (fn [[op batch]] (when (= op :launch) (second (first batch)))) @events)
                  ;; Input and output pointers precede the extent.
                  addresses (mapv #(mapv second (take 2 %)) launches)]
              (is (= needed (- (:in-use peak) (:in-use start))))
              (is (= (if (zero? k) 4 0) (count (filter #(= :allocate (first %)) @events))))
              (is (= 8 (count launches)))
              (is (= (mapv last (butlast addresses)) (mapv first (rest addresses))))
              (is (= 2 (count (distinct (map last (butlast addresses))))))
              (is (not-any? #(#{:download :upload} (first %)) @events))
              (doseq [x result] (is (d/release! x)))))
          (is (d/release! short))
          (is (d/release! a))
          (is (= :released (:reason (error #(run a)))))
          (is (zero? (in-use gpu))))))))

(deftest scoped-failures
  (doseq [step [:launch :wait]]
    (let [{:keys [provider fail]} (instrumented)
          count-step (atom 0)]
      (with-open [gpu (d/open provider cut)]
        (let [run (d/load-scope gpu {:double (fixture/twice 64)} (chain 8) opts)
              x (d/put gpu (double-array 64))]
          (reset! fail #(and (= step %) (= 3 (swap! count-step inc))))
          (is (some? (:op (error #(run x)))))
          (reset! fail nil)
          (is (d/release! x))
          ;; The third batch may still use its input, workspace and result.
          ;; Earlier successful calls hold no leases and later calls never ran.
          (is (= (+ 256 512 512) (in-use gpu)))
          (let [a (d/put gpu (double-array 64)) ys (run a)]
            (run! d/release! (conj ys a))
            (is (= (+ 256 512 512) (in-use gpu))))))))
  (let [{:keys [provider events fail]} (instrumented)
        compile-count (atom 0)]
    (with-open [gpu (d/open provider cut)]
      (let [p (fixture/twice 64)
            tree '{:inputs [x] :calls [[[a] :a [x]] [[b] :b [a]]] :outputs [b]}]
        (reset! fail #(and (= :compile %) (= 2 (swap! compile-count inc))))
        (is (= :compile (:step (error #(d/load-scope gpu {:a p :b p} tree opts)))))
        (is (= [:compile :compile :unload] (mapv first @events)))))))

(defn- release-all [xs]
  (doseq [a xs :when (not (number? a))] (is (d/release! a))))

(defn- fetch [xs]
  (mapv #(if (number? %) % (vec (d/fetch %))) xs))

(defn- resident-ad! [gpu p args seeds]
  (let [joint (reverse/vjp p)
        other (mapv #(if (number? %) (- %) (mapv - %)) seeds)
        pull #(ir/interpret joint (into args %))
        expected (into (pull seeds) (drop (count (last p)) (pull other)))]
    (doseq [{:keys [programs scope]} (scope/pullbacks p {} 2 true)]
      (let [run (d/load-scope gpu programs scope opts)
            back (d/load gpu (:backward programs) opts)
            upload #(if (number? %) % (d/put gpu (double-array %)))
            inputs (mapv upload (concat args seeds other))
            {:keys [result peak start]} (d/measure-memory gpu #(apply run inputs))
            values (take (count expected) result)
            captures (drop (count expected) result)]
        (is (= (:extra-bytes (meta run)) (- (:in-use peak) (:in-use start))))
        (release-all inputs)
        (is (= expected (fetch values)))
        (release-all values)
        ;; The environment is still callable after releasing all originals.
        (let [seed (mapv upload seeds)
              grads (apply back (concat captures seed))]
          (is (= (drop (count (last p)) (pull seeds)) (fetch grads)))
          (release-all (concat grads captures seed)))
        (is (zero? (in-use gpu)))))))

(defn- resident-adjoint! [gpu]
  (doseq [{:keys [programs tree args expected]} (fixture/adjoint-examples)]
    (let [xs (mapv #(d/put gpu (double-array %)) args)
          solve (fn [n]
                  (let [run (d/load-scope gpu programs (tree n) opts)
                        {:keys [result peak start]} (d/measure-memory gpu #(apply run xs))
                        extra (- (:in-use peak) (:in-use start))
                        [grad] (fetch result)]
                    (is (= (:extra-bytes (meta run)) extra))
                    (is (= 2 (count grad)))
                    ;; Eight steps only approximate the diagonal solve.
                    (is (every? #(< (abs %) (if (= n 64) 1e-14 0.02)) (map - grad expected)))
                    (release-all result)
                    (is (= (:in-use start) (in-use gpu)))
                    extra))]
      (is (= (solve 8) (solve 64)))
      (release-all xs)
      (is (zero? (in-use gpu))))))

(deftest resident-cuda
  (when-let [provider (try (cuda/open) (catch clojure.lang.ExceptionInfo e
                                        (println "CUDA unavailable" (ex-message e)) nil))]
    (with-open [gpu (d/open provider cut)]
      (resident-adjoint! gpu)
      (doseq [n [0 1 64]]
        (let [run (d/load-scope gpu {:double (fixture/twice n)} (chain 8) opts)
              xs (vec (range n))
              input (d/put gpu (double-array xs))
              [a b c] (run input)]
          (release-all [input a])
          (is (= [(mapv double xs) (mapv #(* 256.0 %) xs)] (fetch [b c])))
          (release-all [b c])
          (is (zero? (in-use gpu)))))
      (let [p (recurrence/recurrence 4 :left)
            args [[0.5 -0.25 0.75 1.0] 0.5 [0.0 0.0 0.0 0.0]]
            seeds [1.0 -0.5 [0.5 1.0 1.5 2.0] 2.0]
            derivative (reverse/vjp p)]
        (resident-ad! gpu p args seeds)
        (resident-ad! gpu derivative (into args seeds) (ir/interpret derivative (into args seeds)))))))

(deftest cleanup-continues-after-unload-failure
  (let [{:keys [provider]} (instrumented)
        n (atom 0) unloaded (atom [])
        provider (assoc provider
                        :compile (fn [_ _] (let [k (swap! n inc)]
                                             (if (= k 3) (throw (ex-info "compile" {})) k)))
                        :unload (fn [m] (swap! unloaded conj m)
                                  (when (= m 1) (throw (ex-info "unload" {})))))
        p (fixture/twice 2)
        tree '{:inputs [x] :calls [[[a] :a [x]] [[b] :b [a]] [[c] :c [b]]] :outputs [c]}]
    (with-open [gpu (d/open provider cut)]
      (let [e (try (d/load-scope gpu {:a p :b p :c p} tree opts) nil
                   (catch clojure.lang.ExceptionInfo e e))]
        (is (= "compile" (ex-message e)))
        (is (= ["unload"] (mapv ex-message (.getSuppressed ^Throwable e))))))
    (is (= [1 2] @unloaded))))

(deftest partial-allocation-and-scalar-download
  (let [{:keys [provider events fail]} (instrumented)]
    (with-open [gpu (d/open provider cut)]
      (let [x (d/put gpu (double-array 64))
            run (d/load-scope gpu {:double (fixture/twice 64)} (chain 8) opts)
            attempts (atom 0)]
        (reset! fail #(and (= :allocate %) (>= (swap! attempts inc) 3)))
        (is (= :allocate (:step (error #(run x)))))
        (is (not-any? #(= :launch (first %)) @events))
        (is (= 512 (in-use gpu)))
        (is (d/release! x))
        (is (zero? (in-use gpu))))))
  (let [{:keys [provider fail]} (instrumented)]
    (with-open [gpu (d/open provider cut)]
      (let [p (recurrence/recurrence 4 :left)
            run (d/load-scope gpu {:f p}
                              '{:inputs [x s] :calls [[[a b c d] :f [x s x]]
                                                     [[e f g h] :f [c b x]]] :outputs [g]} opts)
            x (d/put gpu (double-array 4))
            downloads (atom 0)]
        ;; A scalar copy in the second call fails after publishing its
        ;; fresh arrays. Only the workspace read may still be in flight.
        (reset! fail #(and (= :download %) (= 3 (swap! downloads inc))))
        (is (some? (:op (error #(run x 0.25)))))
        (is (d/release! x))
        (is (= 256 (in-use gpu)))))))
