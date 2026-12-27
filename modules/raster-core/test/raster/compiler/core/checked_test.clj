(ns raster.compiler.core.checked-test
  "The import of a typed program: what it takes from the nodes, and its
  declines."
  (:require [clojure.core.typed :as t]
            [clojure.test :refer [deftest is]]
            [raster.core :as r]
            [raster.compiler.core.checked :as c]
            [raster.compiler.core.typed-calls :as calls]
            [raster.numeric :as n]))

(r/deftm shadow [x :- Double] :- Double
  (let [x (n/* x x)] (let [x (n/+ x 1.25)] x)))
(r/deftm scaled [x :- Float k :- Long] :- Double (n/* k (n/* 0.1 x)))
(r/deftm size-of [xs :- (Array float)] :- Long (alength xs))
(r/deftm root [x :- Float] :- Double (Math/sqrt x))
(r/deftm rotate [x :- Long y :- Long limit :- Long] :- Long
  (loop [i 0 a x b y]
    (if (< i limit) (recur (inc i) b a) a)))
(def scale (atom 2.0))
(r/deftm times-anything [x :- Double] :- Double (n/* x @scale))
(r/deftm beside-anything [x :- Double] :- Double (n/* 0.5 @scale))
(r/deftm narrowed [x :- Long] :- Integer (Integer/reverse x))
(r/deftm thrower [x :- Double] :- Double (if (n/> x 0.0) x (throw (ex-info "negative" {}))))
(defn half [x] (/ x 2.0))
(r/deftm helped [x :- Double] :- Double (half x))

(defn misnamed [x] x)
(t/ann misnamed [NoSuchType :-> Double])
(r/deftm failing [x :- Double] :- Double (misnamed x))

(defn- backing [v] (r/resolve-deftm-var v))
(defn- declined [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (dissoc (ex-data e) :origin))))
(defn- bindings [program] (get-in program [:region :body :bindings]))

(deftest a-region-reads-the-nodes
  (is (= [[1 [:call :site-1 [0 0]]] [2 [:const 1.25]] [3 [:call :site-3 [1 2]]]]
         (bindings (c/import-method (backing #'shadow)))))
  ;; Constants stand at their carrier. Conversions and the declared result are sites.
  (let [{:keys [tags sites] :as program} (c/import-method (backing #'scaled))]
    (is (= '[float long float float float double] tags))
    (is (= [(float 0.1)] (keep (fn [[_ [op v]]] (when (= :const op) v)) (bindings program))))
    (is (= '[[float double]] (keep :conversion (vals sites)))))
  ;; A size is counted in an int and passed as a long.
  (let [{:keys [tags sites]} (c/import-method (backing #'size-of))]
    (is (= '[floats int long] tags))
    (is (= '[[int long]] (keep :conversion (vals sites))))))

(deftest a-site-calls-the-method-its-node-names
  (let [v (backing #'shadow)
        {:keys [ast] :as program} (c/checked v)
        {:keys [params body]} (first (:methods ast))
        path (conj (if (= :do (:op body)) [:ret] []) :bindings 0 :init ::calls/call :definition)
        entry (get-in body path)
        site #(first (vals (:sites (c/specialize (c/import-open-body program params % {})))))]
    (is (identical? entry (:entry (site body))))
    (is (= '[double double] (:args (site body))))
    (is (= {:declined :selection :op `n/* :operands '[double double]}
           (declined #(site (assoc-in body path {:tags '[float float]})))))))

(deftest declines-name-the-form-and-the-reason
  (let [declined #(declined (fn [] (c/import-method (backing %))))]
    (is (= {:declined :unknown-value :reason :undeclared :form '(n/* x @scale)} (declined #'times-anything)))
    (is (= {:declined :undecided-literal :reason :beside-unknown :form '(n/* 0.5 @scale)}
           (select-keys (declined #'beside-anything) [:declined :reason :form])))
    (is (= {:declined :static-signature :operands '[long] :method "public static int java.lang.Integer.reverse(int)"}
           (dissoc (declined #'narrowed) :form)))
    (is (= {:declined :unsupported :op :throw :form '(throw (ex-info "negative" {}))} (declined #'thrower)))
    (is (= {:declined :callee :form '(half x)} (declined #'helped)))
    (is (= {:declined :checker-failure :form '(misnamed x)} (dissoc (declined #'failing) :reason)))
    (is (re-find #"NoSuchType" (:reason (declined #'failing))))))

(deftest a-recur-reaches-its-own-loop
  (let [{:keys [ast] :as program} (c/checked (backing #'rotate))
        {:keys [params body loop-id]} (first (:methods ast))
        path (into (if (= :do (:op body)) [:ret] []) [:body])
        path (if (= :do (:op (get-in body path))) (conj path :ret) path)]
    (is (= 3 (count (get-in (c/import-open-body program params body {}) [:region :body :exit 1]))))
    (is (= :recur-target
           (:declined (declined #(c/import-open-body program params (assoc-in body (conj path :then :loop-id) loop-id) {})))))))

(deftest a-body-may-use-outer-bindings
  (let [{:keys [ast] :as program} (c/checked (backing #'shadow))
        {[{:keys [name] :as x}] :params :keys [body]} (first (:methods ast))
        import #(c/import-open-body program [] body {:outer %})]
    (is (= [name] (:captures (import {name {:id 'a0}}))))
    ;; Each use of a constant is one of the region.
    (is (= [[] [[0 [:const 2.0]] [1 [:const 2.0]] [2 [:call :site-2 [0 1]]]]]
           ((juxt :captures (comp #(subvec % 0 3) bindings)) (import {name (assoc x :op :const :val 2.0)}))))
    (is (= {:declined :unbound :form 'x} (declined #(import {}))))))
