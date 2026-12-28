(ns raster.compiler.passes.schedule-test
  "Device schedules against the ordered interpreter. Without permission the
  results have the same bits. With it, the composition is checked in a field,
  where every order gives one result."
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.differential-test :as dt]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]))

(def ^:private program @#'ft/program)
(def ^:private fold @#'ft/fold)

(def ^:private cuts [{:width 4 :limit 3} {:width 1 :limit 2} {:width 8 :limit 1}])

(defn with-max
  "The program with `max` for `+`, whose folds need no permission."
  [p]
  (walk/postwalk #(if (= 'raster.numeric/+ %) 'raster.numeric/max %) p))

(defn- composing
  "The program with steps that compose in most of its folds: the term of a
  carry c is c and terms e that read no carry in one of a few shapes."
  [^java.util.Random r p]
  (let [pick (fn [xs] (nth xs (.nextInt r (count xs))))]
    (update (vec p) 2
            (partial mapv
                     (fn [[_ id results [kind attrs arrays captures [_ params [_ locals outs]]] :as eq]]
                       (if (or (not ('#{scan reduce} kind)) (< (.nextDouble r) 0.1))
                         eq
                         (let [k (count (:accumulators attrs)) others (subvec params k)
                               free (fn [] (walk/postwalk #(if (some #{%} (take k params)) (pick others) %) (pick outs)))
                               shape (fn [c]
                                       (let [step (fn [] (if (.nextBoolean r) (list 'raster.numeric/+ c (free)) (list 'raster.numeric/* (free) c)))
                                             arms [(fn [] c) free step]]
                                         (if (< (.nextDouble r) 0.4) (step)
                                             (list 'select (free) ((pick arms)) ((pick arms))))))
                               outs (into (mapv shape (take k params))
                                          (map (fn [_] (if (.nextBoolean r) (free) (list 'raster.numeric/- (pick (vec (take k params))) (free)))))
                                          (drop k outs))]
                           (list '= id results (list kind attrs arrays captures
                                                     (list 'lambda params (list 'region locals outs)))))))))))

(defn random-programs [seed]
  (let [r (java.util.Random. seed)
        p (peek (@#'dt/generate seed))
        p (apply list (composing r p))]
    (for [p [p (with-max p)]] (fusion/fuse (simplify/simplify p)))))

(def ^:private prime 65521)

(defn- in-field
  "x with each number replaced by one of the field. Zero and one stay, as flags need."
  [x]
  (walk/postwalk #(if (ir/real-literal? %)
                    (ir/literal (ir/literal-dtype %) (cond (zero? %) 0 (== 1 %) 1 :else (mod (hash (double %)) prime)))
                    %)
                 x))

(def ^:private field
  "Arithmetic modulo a prime, on numbers that both carriers hold exactly."
  (let [number (fn [x dtype] (ir/literal dtype (mod (long x) prime)))]
    {:convert (fn [{:keys [to]} x] (ir/literal to x))
     :apply (fn [op [a b] dtype]
              (case op
                raster.numeric/+ (number (+ (double a) (double b)) dtype)
                raster.numeric/- (number (- (double a) (double b)) dtype)
                raster.numeric/* (number (* (double a) (double b)) dtype)
                ;; Any function of two numbers will do here.
                raster.numeric// (number (+ (* 3.0 a) (* 5.0 b)) dtype)
                raster.numeric/max (max a b)))}))

(defn- same-in-field? [p permission k cut]
  (let [p (in-field p) args (in-field (lt/arguments p k false))]
    (= (ir/interpret p args field) (schedule/interpret (schedule/schedule p permission) args cut field))))

(deftest one-result-however-it-is-cut
  (let [kinds (volatile! {})]
    (dotimes [seed 80]
      (doseq [p (random-programs seed) permission [nil :reassociate]
              :let [{:keys [decisions] :as s} (schedule/schedule p permission)]]
        (vswap! kinds (partial merge-with +)
                (frequencies (for [{:keys [launches reason]} decisions] [permission (or reason (last launches))])))
        (doseq [k [0 1 3 23] cut cuts]
          (if permission
            (is (same-in-field? p permission k cut) (pr-str seed k cut))
            (doseq [adversarial? [false true] :let [args (lt/arguments p k adversarial?)]]
              (is (= (lt/bits (ir/interpret p args)) (lt/bits (schedule/interpret s args cut nil)))
                  (pr-str seed k cut adversarial?)))))))
    (println "schedules:" @kinds)
    (is (every? #(<= 10 (@kinds % 0)) [[nil :combine] [nil :rows] [nil :order] [nil :carry-dependence]
                                       [:reassociate :combine] [:reassociate :rows]]))))

(defn- decision
  "The decision for a fold of x over the carry c, whose next value is `term`."
  ([term] (decision term nil))
  ([term permission]
   (let [p (program [['e '[s] 'reduce (fold :left '[c] [0.5]) '[x y] [] '[c u v] [term]]] '[s])
         s (schedule/schedule p permission)]
     (doseq [k [0 1 2 9 30] cut cuts] (is (same-in-field? p permission k cut) (pr-str term k cut)))
     (let [[{:keys [launches reason]}] (:decisions s)] (or reason launches)))))

(def ^:private greatest '(raster.numeric/max c u))

(deftest steps-that-compose
  (doseq [term [greatest '(raster.numeric/max u c) (list 'raster.numeric/max greatest 'v)
                '(select (< u v) c u) '(select (< u v) u c) '(select u c 0.5)
                (list 'select 'u greatest 'c) (list 'select '(>= u v) 'c greatest)
                (list 'select 'u greatest 'v) (list 'select 'u 'v greatest)
                (list 'select 'u greatest '(raster.numeric/max v c))]]
    (is (= [:blocks :combine] (decision term)) (pr-str term)))
  (doseq [term '[(+ c u) (+ (* u v) c) (+ (+ c u) v) (* c u) (select u (+ c v) c) (select u (* c v) v)]]
    (is (= :order (decision term)) (pr-str term))
    (is (= [:blocks :combine] (decision term :reassociate)) (pr-str term)))
  (doseq [term ['(- c u) '(* (+ c u) v) '(+ c c) '(select c c u) '(select (< c u) c u)
                (list 'select 'u greatest '(+ c v))]]
    (is (= :carry-dependence (decision term) (decision term :reassociate)) (pr-str term))))
