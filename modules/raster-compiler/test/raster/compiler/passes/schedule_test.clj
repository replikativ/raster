(ns raster.compiler.passes.schedule-test
  "Device schedules against the ordered interpreter. Without permission the
  results have the same bits. With it, the composition is checked in a field,
  where every order gives one result."
  (:require [clojure.test :refer [deftest is]]
            [clojure.walk :as walk]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.differential-test :as dt]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]))

(def ^:private program @#'ft/program)
(def ^:private over @#'ft/over)
(def ^:private fold @#'ft/fold)

(def permission-sets
  "Folds as they are written, and in groups."
  [schedule/default-permissions (conj schedule/default-permissions :reassociate)])

(def ^:private cuts [{:width 4 :limit 3} {:width 1 :limit 2} {:width 8 :limit 1}])

(defn with-max
  "The program with `max` for `+`, whose folds need no permissions."
  [p]
  (walk/postwalk #(if (= 'raster.numeric/+ %) 'raster.numeric/max %) p))

(defn- composing
  "The program with steps that compose in most of its folds: the term of a
  carry c is c and terms e that read no carry in one of a few shapes."
  [^java.util.Random r p]
  (let [pick (fn [xs] (nth xs (.nextInt r (count xs))))]
    (update (vec p) 2
            (partial mapv
                     (fn [[_ id results [kind attrs reads [_ params [_ locals outs]]] :as eq]]
                       (if (or (not ('#{scan reduce} kind)) (< (.nextDouble r) 0.1))
                         eq
                         (let [k (count (:identities attrs)) others (subvec params k)
                               free (fn [] (walk/postwalk #(if (some #{%} (take k params)) (pick others) %) (pick outs)))
                               shape (fn [c]
                                       (let [step (fn [] (if (.nextBoolean r) (list 'raster.numeric/+ c (free)) (list 'raster.numeric/* (free) c)))
                                             arms [(fn [] c) free step]]
                                         (if (< (.nextDouble r) 0.4) (step)
                                             (list 'select (free) ((pick arms)) ((pick arms))))))
                               outs (into (mapv shape (take k params))
                                          (map (fn [_] (if (.nextBoolean r) (free) (list 'raster.numeric/- (pick (vec (take k params))) (free)))))
                                          (drop k outs))]
                           (list '= id results (list kind attrs reads
                                                     (list 'lambda params (list 'region locals outs)))))))))))

(defn random-programs [seed]
  (let [r (java.util.Random. seed)
        p (peek (@#'dt/generate seed))
        p (apply list (composing r p))]
    (for [p [p (with-max p)]] (fusion/fuse (simplify/simplify p)))))

(defn returning
  "The program with every row that is placed in an input among its outputs."
  [[tag {:keys [destinations] :as facts} body outputs]]
  (list tag facts body (vec (distinct (concat outputs (keys destinations))))))

(defn map-program
  "The program that gives, for an array x, one array for each term over u."
  [terms dtype]
  (let [ys (mapv #(symbol (str "y" %)) (range (count terms)))]
    (list 'soac-program
          {:inputs '[x] :sizes '[n] :effects #{} :equations '{e {:effects #{} :aliases {}}}
           :values (zipmap (conj ys 'x) (repeat {:kind :tensor :dtype dtype :shape '[n] :effects #{} :representation {:kind :plain}}))}
          [(list '= 'e ys (list 'map '{:axes [[i n]]} '[[x [i]]] (list 'lambda '[u] (list 'region [] terms))))]
          ys)))

(defn library-algebra
  "An algebra whose mathematical functions are those of a target. `load` gives
  the function of a program there."
  [load]
  (let [function (memoize
                  (fn [op dtype n]
                    (let [xs (mapv #(symbol (str "x" %)) (range n))
                          value {:kind :tensor :dtype dtype :shape [] :effects #{} :representation {:kind :plain}}]
                      (load (list 'soac-program {:inputs xs :effects #{} :values (zipmap (conj xs 'y) (repeat value))
                                                 :equations '{e {:effects #{} :aliases {}}}}
                                  [(list '= 'e '[y] (list 'map {:axes []} (mapv #(vector % []) xs)
                                                          (list 'lambda xs (list 'region [] [(apply list op xs)]))))]
                                  '[y])))))
        known (atom {})
        value (fn [op dtype args]
                ;; Zeros of either sign are equal, and are two arguments.
                (let [k [op dtype (mapv lt/number-bits args)]]
                  (or (get @known k)
                      (get (swap! known assoc k (apply (function op dtype (count args)) args)) k))))]
    {:apply (fn [op args dtype]
              (if (scalar-op/library-call? op) (value op dtype args) (scalar-op/apply-op op dtype args)))}))

(defn- kind-of-number [x]
  (let [x (double x)]
    (cond (Double/isNaN x) :nan (zero? x) [:zero (Double/compare x 0.0)] :else [(Double/isInfinite x) (pos? x)])))

(def ^:private special-numbers
  [##NaN ##Inf ##-Inf 0.0 -0.0 1.0 -1.0 0.5 -0.5 2.0 -2.0 3.0 1e-45 -1e-300 1e-20 -1e-5 0.999999 1.0000001 10.0 -10.0
   720.0 -760.0 1e5 -1e5 1e10 -1e10 1e200 -1e200 1.7e308])

(defn special-values
  "Where a mathematical function of a target gives a NaN, an infinity, a zero or a
  sign that the source does not, or more than 4 ulp of another number: [op x… source target].
  `algebra` is a `library-algebra`."
  [algebra]
  (for [op (sort (map #(symbol "raster.math" (name %)) (keys (ns-publics 'raster.math))))
        :when (scalar-op/library-call? op)
        dtype [:float :double]
        :let [xs (map (partial ir/literal dtype) special-numbers)]
        args (if (= 1 (:arity (scalar-op/operation op))) (map vector xs) (for [x xs y xs] [x y]))
        :let [want (scalar-op/apply-op op dtype args) got ((:apply algebra) op args dtype)]
        :when (or (not= (kind-of-number want) (kind-of-number got))
                  (and (Double/isFinite want)
                       (< (* 4 (if (= :float dtype) (double (Math/ulp (float want))) (Math/ulp (double want))))
                          (abs (- (double want) (double got))))))]
    [op args want got]))

(def special-programs
  "Programs that the random ones do not reach, by what is special in them."
  (let [one (fn [& outs] (program [['e (mapv #(symbol (str "a" %)) (range (count outs))) 'map (over 'n) '[x y] '[start] '[u v w] (vec outs)]]
                                  (mapv #(symbol (str "a" %)) (range (count outs)))))]
    {:operations (one '(raster.math/sqrt u) '(raster.numeric/min u v) '(raster.numeric/max u v) '(raster.numeric/abs u)
                      '(raster.math/copysign u v) '(raster.math/floor u) '(raster.math/sin u) '(raster.math/pow u v))
     ;; Every next carry is computed from the old ones.
     :exchange (program [['e '[s t] 'reduce (fold :left '[1.0 start]) '[x] [] '[a b u] '[b a]]] '[s t])
     :exchange-scan (program [['e '[s t w] 'scan (fold :right '[1.0 start]) '[x] [] '[a b u] '[(+ b u) a (- a b)]]] '[s t w])
     :literals (one ##Inf ##-Inf ##NaN -0.0 '(- u ##Inf) '(* u 4.9e-324))
     ;; The names of the pass and of the program are two sets.
     :names (program [['e '[s] 'reduce (fold :left [0.0]) '[x] [] '[c e0] '[(raster.numeric/max c (+ (* e0 e0) e0))]]] '[s])
     :inputs-only (program [] '[x start start y])
     :placed (ir/place (program [['e '[a] 'map (over 'n) '[x] [] '[u] '[(+ u u)]]
                                 ['f '[b s] 'scan (fold :left [0.0]) '[a y] [] '[c u v] '[(raster.numeric/max c u) (- c v)]]]
                                '[b a a]) 'a 'x)}))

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

(defn- same-in-field? [p permissions k cut]
  (let [p (in-field p) args (in-field (lt/arguments p k false))]
    (= (ir/interpret p args field) (schedule/interpret (schedule/schedule p permissions) args cut field))))

(deftest what-the-interpreter-admits
  (let [p (list 'soac-program {:inputs '[x] :effects #{} :equations '{e {:effects #{} :aliases {}}}
                               :values (zipmap '[x y] (repeat {:kind :tensor :dtype :double :shape [2] :effects #{} :representation {:kind :plain}}))}
                '[(= e [y] (map {:axes [[i 2]]} [[x [i]]] (lambda [u] (region [] [u]))))] '[y])]
    (doseq [[x reason] [[[1.0 2.0] nil] [[1.0 2.0 3.0] :arguments] [[1 2] :arguments] [1.0 :arguments]]
            f [#(ir/interpret p [x]) #(schedule/interpret (schedule/schedule p #{}) [x] {:width 2 :limit 2} nil)]]
      (is (= reason (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e))))) (pr-str x)))))

(deftest one-result-however-it-is-cut
  (let [kinds (volatile! {})]
    (dotimes [seed 80]
      (doseq [p (random-programs seed) permissions permission-sets
              :let [{:keys [decisions] :as s} (schedule/schedule p permissions)]]
        (vswap! kinds (partial merge-with +)
                (frequencies (for [{:keys [launches reason]} decisions] [(permissions :reassociate) (or reason (last launches))])))
        (doseq [k [0 1 3 23] cut cuts]
          (if (permissions :reassociate)
            (is (same-in-field? p permissions k cut) (pr-str seed k cut))
            (doseq [adversarial? [false true] :let [args (lt/arguments p k adversarial?)]]
              (is (= (lt/bits (ir/interpret p args)) (lt/bits (schedule/interpret s args cut nil)))
                  (pr-str seed k cut adversarial?)))))))
    (println "schedules:" @kinds)
    (is (every? #(<= 10 (@kinds % 0)) [[nil :combine] [nil :rows] [nil :order] [nil :carry-dependence]
                                       [:reassociate :combine] [:reassociate :rows]]))))

(defn- decision
  "The decision for a fold of x over the carry c, whose next value is `term`."
  ([term] (decision term #{}))
  ([term permitted]
   (let [p (program [['e '[s] 'reduce (fold :left [0.5]) '[x y] [] '[c u v] [term]]] '[s])
         s (schedule/schedule p permitted)]
     (doseq [k [0 1 2 9 30] cut cuts] (is (same-in-field? p permitted k cut) (pr-str term k cut)))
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
    (is (= [:blocks :combine] (decision term #{:reassociate})) (pr-str term)))
  (doseq [term ['(- c u) '(* (+ c u) v) '(+ c c) '(select c c u) '(select (< c u) c u)
                (list 'select 'u greatest '(+ c v))]]
    (is (= :carry-dependence (decision term) (decision term #{:reassociate})) (pr-str term))))

(deftest optional-seed
  (let [plan (fn [seed term flag permissions]
               (schedule/schedule
                (program [['e '[s p] 'reduce (fold :left [99.0 seed]) '[x] [] '[c seen u] [term flag]]] '[s p])
                permissions))
        plus '(select seen (+ c u) u)
        grouped #(plan %1 %2 %3 #{:reassociate})
        run (fn [s xs cut] (schedule/interpret s [xs xs [] 0.0 (vec (repeat (count xs) 0))] cut nil))]
    (is (= :order (-> (plan 0.0 plus 1.0 #{}) :decisions first :reason)))
    (doseq [cut cuts
            :let [s (grouped 0.0 plus 1.0)]]
      (is (= [:blocks :combine] (mapv :kind (:launches s))))
      (is (= [99.0 0.0] (run s [] cut)))
      (is (= Double/NEGATIVE_INFINITY (/ 1.0 (first (run s [-0.0] cut)))))
      (is (= [45.0 1.0] (run s (mapv double (range 10)) cut)))
      (is (= [144.0 1.0] (run (grouped 1.0 plus 1.0) (mapv double (range 10)) cut))))
    (doseq [[term flag] [[plus 'u] [plus 0.0] ['(select seen (+ c -0.0) 0.0) 1.0]]]
      (is (= :carry-dependence (-> (grouped 0.0 term flag) :decisions first :reason))))))
