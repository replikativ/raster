(ns joint-cases
  (:require [clojure.test :refer [is deftest testing run-tests]]
            [joint :as j] [joint-examples :as ex] [joint-plan :as jp]
            [joint-runner :as runner] [joint-resident :as resident]
            [raster.compiler.core.checked-jvm :as frontend] [raster.core :as r] [raster.numeric :as num]))

(defn decline [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))

(defn bits [xs] (mapv #(mapv (fn [v] (mapv (fn [x] (Double/doubleToLongBits x)) v)) %) xs))

(defn devices [p args steps expected]
  (let [b (runner/batch p args steps)]
    (doseq [call [(runner/native-call b) #(runner/gpu! b)]]
      (java.util.Arrays/fill ^doubles (:out b) Double/NaN)
      (call)
      (is (= (bits expected) (bits (runner/unpack b)))))))

(r/deftm square-offset [x :- Double y :- Double] :- Double
  (let [z (num/+ x y)] (num/* z z)))

(deftest checked-source
  (let [source (r/resolve-deftm-var #'square-offset)
        prepared (frontend/prepare source)
        g (j/lift-map prepared 4)
        bundle (j/derive g [0 1] :pull)
        p (:joint bundle)
        args [[-0.0 1.0 2.0 -0.5] [-0.0 -1.0 3.0 1.0] [1.0 0.0 -2.0 3.0]]
        value (mapv square-offset (args 0) (args 1))
        grad (mapv #(* 2.0 (+ %1 %2) %3) (args 0) (args 1) (args 2))]
    (is (= [value grad grad] (j/run p args)))
    (is (= [2] (:residuals bundle)))
    (is (= :stale-source (with-redefs-fn {source identity}
                           #(decline (fn [] (j/lift-map prepared 4))))))
    (is (= :stale (with-redefs [num/* identity] (decline #(j/lift-map prepared 4)))))
    (devices (jp/plan p) [args] 1 [(j/run p args)])
    ;; Differentiate the derivative graph. Its ordinary equations retain both
    ;; the two occurrences of z and the seed, without special AD dispatch.
    (let [hessian (j/derive (assoc p :outs [(second (:outs p))]) [0] :push)
          result (j/run (:joint hessian) (conj args [1.0 1.0 1.0 1.0]))]
      (is (= [grad [2.0 0.0 -4.0 6.0]] result)))))

(defn dot [x y] (reduce + (map * (mapcat identity x) (mapcat identity y))))

(deftest array-laws
  (let [rng (java.util.Random. 9301)
        sample (fn [sizes] (mapv (fn [w] (vec (repeatedly w #(- (.nextDouble rng) 0.5)))) sizes))]
    (doseq [g [(ex/irregular) (ex/least-squares 7 3)
               (j/program [5] (fn [e [a]]
                                (let [s (e :scan [a] :suffix)] [s a s])))]
            :let [in (mapv (:widths g) (:inputs g)) out (mapv (:widths g) (:outs g))
                  push (j/derive g (:inputs g) :push)
                  pull (j/derive g (:inputs g) :pull)
                  [p b] (j/split pull)
                  examples (vec (repeatedly 67 #(vector (sample in) (sample in) (sample out))))]]
      (doseq [[args tangent seeds] examples]
        (let [value (j/run g args)
              dy (subvec (j/run (:joint push) (into args tangent)) (count out))
              grad (subvec (j/run (:joint pull) (into args seeds)) (count out))
              f (fn [h] (dot seeds (j/run g (mapv (fn [x v] (mapv #(+ %1 (* h %2)) x v))
                                                  args tangent))))
              fd (/ (- (f 1e-5) (f -1e-5)) 2e-5)]
          (is (= value (subvec (j/run p args) 0 (count out))))
          (is (= grad (j/run b (into (subvec (j/run p args) (count out)) seeds))))
          (is (< (abs (- (dot dy seeds) (dot tangent grad))) 1e-12))
          (is (< (abs (- (dot dy seeds) fd)) 1e-8))))
      (doseq [[bundle i] [[push 1] [pull 2]]
              :let [args (mapv #(into (first %) (% i)) examples)
                    expected (mapv #(j/run (:joint bundle) %) args)]
              options [{:fuse? false :reuse? false} {} {:factored? true}]]
        (devices (jp/plan (:joint bundle) options) args 1 expected)))))

(def x [[1.0 0.0 0.0 1.0 1.0 1.0] [0.0 0.0] [-1.0 -2.0 -3.0]])

(deftest gaussian-score
  (let [bundle (j/derive (ex/least-squares 3 2) [1] :pull)
        {:keys [borrowed saved]} (jp/delayed bundle)
        args (conj x [-0.5])
        expected [[14.0] [4.0 5.0]]]
    (is (= 1 (count borrowed) (count saved)))
    (is (= expected (j/run (:joint bundle) args)))
    (devices (jp/plan (:joint bundle)) [args] 1 [expected])
    (let [lanes [x (assoc x 1 [1.0 2.0])]
          result (resident/evaluate! bundle lanes [(double-array [-0.5 -0.5]) (double-array [1.0 1.0])])]
      (is (= [[[[4.0 5.0]] [[0.0 0.0]]] [[[-8.0 -10.0]] [[0.0 0.0]]]] (:gradients result)))
      (is (= [[[14.0] [-1.0 -2.0 -3.0]] [[0.0] [0.0 0.0 0.0]]] (:forward result))))))

(deftest training
  (doseq [[m k] [[3 2] [31 7] [608 4]]
          :let [{:keys [graph] :as spec} (ex/optimizer m k)
                args (if (= m 3) x
                         [(mapv #(Math/sin (double %)) (range (* m k)))
                          (vec (repeat k 0.125)) (mapv #(Math/cos (double %)) (range m))])
                args (conj args [1.0] [(if (= m 3) -0.1 (/ -0.05 m))])
                p (jp/plan graph spec)
                full (jp/plan graph (assoc spec :fuse? false :reuse? false))
                fused (jp/plan graph (assoc spec :reuse? false))
                ref (fn [steps]
                      (loop [i 1 args args]
                        (let [[_ w :as y] (j/run graph args)]
                          (if (= i steps) y (recur (inc i) (assoc args 1 w))))))]]
    (prn {:shape [m k] :scratch (mapv :scratch [full fused p]) :state (:state p)})
    (is (< (:scratch p) (:scratch fused) (:scratch full)))
    (doseq [steps [1 (if (= m 3) 60 5)]]
      (let [expected (ref steps)]
        (devices p [args] steps [expected])
        (devices (jp/plan graph (assoc spec :factored? true)) [args] steps [expected])
        (when (= steps 60)
          (is (< (ffirst expected) 2e-12))
          (is (every? #(< (abs %) 1e-6) (map - (second expected) [1.0 2.0]))))))))

(deftest boundaries
  (let [g (ex/irregular)
        p (jp/plan g)
        first-id (ffirst (:intervals p))]
    (is (= :indices (decline #(j/check (assoc-in g [:nodes 2 2 :indices 0] 4)))))
    (is (= :scope (decline #(j/check (assoc-in g [:nodes 2 1 0] 2)))))
    (is (= :feedback (decline #(jp/plan g {:feedback {0 (first (:outs g))}}))))
    (is (= :stale-plan (decline #(jp/source (assoc-in p [:slots first-id] 99) :c))))
    (is (= :storage (decline #(jp/verify-storage! (assoc-in p [:slots first-id] 99)))))
    (is (= :batch (decline #(runner/batch p [] 1))))
    (is (= :batch (decline #(runner/batch p [[[]]] 0))))
    (is (= :arguments (decline #(runner/batch p [[[]]] 1))))))


(deftest simultaneous-feedback
  ;; The output includes the incoming x. Feedback must happen after observing
  ;; the last iteration, and both new values must read the old pair.
  (let [g (j/program [1 1 1] (fn [e [x y z]] [x (e :add [y z] nil) (e :add [x z] nil)]))
        p (jp/plan g {:feedback {0 3 1 4}})]
    (devices p [[[1.0] [2.0] [0.0]]] 2 [[[2.0] [1.0] [2.0]]])))

(deftest partial-period-and-repeated-outputs
  (doseq [length [7 12 13]
          :let [g (j/program [length]
                             (fn [e [a]]
                               (let [s (e :scatter [a] (j/projection 2 3 length))]
                                 [a s s])))
                args [(vec (take length (cycle [1.0e20 1.0 -1.0e20 3.0])))]
                p (jp/plan g {:factored? true})]]
    (devices p [args] 1 [(j/run g args)]))
  (let [g (j/program [2] (fn [e [x]]
                           (let [a (e :multiply [x x] nil)]
                             [x a a (e :multiply [a a] nil)])))
        bundle (j/derive g [0] :pull)
        args [[2.0 -1.0]]
        seeds [[1.0 2.0] [3.0 4.0] [5.0 6.0] [7.0 8.0]]
        grads (resident/evaluate! bundle [args] [(double-array (mapcat identity seeds))])]
    (is (empty? (:saved (jp/delayed bundle))))
    (is (= (last (j/run (:joint bundle) (into args seeds))) (get-in grads [:gradients 0 0 0])))))
