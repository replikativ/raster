(ns raster.compiler.backend.jvm.root-callsite-test
  "A compiled typed call reads its global receiver through an invokedynamic
   site whose target is the implementation Var's root as a constant. Root
   changes relink the site and reach callers that C2 has already compiled."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :as r]
            [raster.numeric]
            [raster.compiler.backend.jvm.bytecode :as bc]
            [raster.runtime.callsites :as callsites])
  (:import [java.lang.classfile ClassFile Instruction]
           [java.lang.classfile.instruction InvokeDynamicInstruction InvokeInstruction]
           [java.lang.invoke MethodHandle MethodType MutableCallSite]
           [java.lang.ref WeakReference]))

;; Enough calls for C2 to compile the caller before a root changes.
(def ^:private hot 300000)

(defn- with-scope
  "Evaluate `forms` in a fresh namespace and call `check` with it."
  [forms check]
  (let [scope (create-ns (gensym "raster.root-callsite."))]
    (try
      (binding [*ns* scope]
        (refer 'clojure.core)
        (doseq [form forms] (eval form)))
      (check scope)
      (finally (remove-ns (ns-name scope))))))

(defn- impl [scope name]
  (let [source (r/resolve-deftm-var (ns-resolve scope name))]
    (ns-resolve scope (symbol (str (:name (meta source)) "-impl")))))

(defn- site-roots
  "The constant each live receiver site of `v` currently returns."
  [v]
  (let [registry @#'callsites/root-registry]
    (->> (locking registry (vec (.get ^java.util.WeakHashMap registry v)))
         (keep #(.get ^WeakReference %))
         (mapv #(.invokeWithArguments ^MethodHandle (.getTarget ^MutableCallSite %)
                                      ^java.util.List [])))))

(defn- linked-to-root? [v]
  (let [roots (site-roots v)]
    (and (seq roots) (every? #(identical? (.getRawRoot ^clojure.lang.Var v) %) roots))))

(defn- cause-classes [^Throwable t]
  (set (map class (take-while some? (iterate #(.getCause ^Throwable %) t)))))

(defn- failure [f]
  (try (f) nil (catch Throwable t (cause-classes t))))

(def ^:private leaf-and-caller
  '[(raster.core/deftm leaf [x :- Double y :- Double] :- Double (raster.numeric/* x y))
    (raster.core/deftm total [x :- Double y :- Double] :- Double (raster.numeric/+ x y))
    (raster.core/deftm caller [x :- Double] :- Double (total (leaf x 2.0) 0.0))])

(deftest receiver-read-is-a-root-callsite-before-the-operands
  (with-scope
    leaf-and-caller
    (fn [scope]
      (let [v (ns-resolve scope 'caller)
            m (meta (r/resolve-deftm-var v))
            c (bc/compile-deftm-method! "raster.compiled.RootCallsiteProbe" "probe"
                                        (::r/deftm-params m) (::r/deftm-tags m) (::r/return-tag m)
                                        (r/ensure-walked-body! v) (:ns m))
            instructions (vec (for [method (.methods (.parse (ClassFile/of) ^bytes (:bytes c)))
                                    :when (= "probe" (.stringValue (.methodName method)))
                                    ins (.elementList (.get (.code method)))
                                    :when (instance? Instruction ins)] ins))
            roots (keep-indexed (fn [i ins]
                                  (when (and (instance? InvokeDynamicInstruction ins)
                                             (= "root" (.stringValue (.name ^InvokeDynamicInstruction ins))))
                                    [i (mapv str (.bootstrapArgs ^InvokeDynamicInstruction ins))]))
                                instructions)
            invoked (keep-indexed (fn [i ins]
                                    (when (instance? InvokeInstruction ins)
                                      [i (.stringValue (.name ^InvokeInstruction ins))]))
                                  instructions)]
        (is (= [[(str (ns-name scope)) "total_m_double_double-impl"]
                [(str (ns-name scope)) "leaf_m_double_double-impl"]]
               (mapv second roots)))
        (is (not-any? #(= "getRawRoot" (second %)) invoked))
        ;; Both receivers are selected before the inner call runs.
        (is (every? #(< % (ffirst (filter (comp #{"invoke" "invk"} second) invoked)))
                    (map first roots)))
        (is (= 10.0 (.invoke ^java.lang.reflect.Method (:method c) nil (object-array [5.0]))))))))

(deftest same-signature-deftm-and-lazy-upgrade-reach-a-hot-caller
  ;; Research probe R1: the redefinition installs a new stub, the next call
  ;; upgrades it to bytecode, and both root changes relink the caller's site.
  (with-scope
    leaf-and-caller
    (fn [scope]
      (let [caller (ns-resolve scope 'caller)
            leaf (impl scope 'leaf)]
        (is (= 10.0 (caller 5.0)))
        (dotimes [_ hot] (caller 5.0))
        (is (= 10.0 (caller 5.0)))
        (is (linked-to-root? leaf))
        (binding [*ns* scope]
          (eval '(raster.core/deftm leaf [x :- Double y :- Double] :- Double (raster.numeric/+ x y))))
        (testing "the new stub is linked before any call"
          (is (::r/jit-spec (meta leaf)))
          (is (linked-to-root? leaf)))
        (is (= 7.0 (caller 5.0)))
        (testing "the first call upgraded the stub and relinked the site"
          (is (nil? (::r/jit-spec (meta leaf))))
          (is (linked-to-root? leaf)))
        (dotimes [_ hot] (caller 5.0))
        (is (= 7.0 (caller 5.0)))))))

(deftest root-replacement-reaches-a-hot-caller
  ;; Research probe R3, as a reversible root change. An operation of the
  ;; registry has no such site, see `operation-test`.
  (with-scope
    '[(raster.core/deftm total [x :- Double y :- Double] :- Double (raster.numeric/+ x y))
      (raster.core/deftm dot [xs :- (Array double) ys :- (Array double)] :- Double
        (loop [i 0 acc 0.0]
          (if (< i (alength xs))
            (recur (inc i) (total acc (raster.numeric/* (aget xs i) (aget ys i))))
            acc)))]
    (fn [scope]
      (let [dot (ns-resolve scope 'dot)
            plus (impl scope 'total)
            original (r/ensure-bytecode-implementation! plus)
            minus (reify raster.fn.IFn__double_double
                    (invk [_ a b] (clojure.core/- a b)))
            xs (double-array [1 2 3]) ys (double-array [4 5 6])]
        (is (= 32.0 (dot xs ys)))
        (dotimes [_ hot] (dot xs ys))
        (try
          (alter-var-root plus (constantly minus))
          (is (linked-to-root? plus))
          (is (= -32.0 (dot xs ys)))
          (dotimes [_ hot] (dot xs ys))
          (is (= -32.0 (dot xs ys)))
          (finally (alter-var-root plus (constantly original))))
        (is (= 32.0 (dot xs ys)))))))

(deftest unbound-roots-fail-at-the-receiver-cast
  ;; Unbinding does not notify watches. A site linked while the Var is unbound
  ;; fails at the cast as a getRawRoot read would. A site linked earlier keeps
  ;; its root until callsites/invalidate! relinks it.
  (with-scope
    leaf-and-caller
    (fn [scope]
      (let [caller (ns-resolve scope 'caller)
            leaf (impl scope 'leaf)]
        (r/ensure-bytecode-implementation! leaf)
        (r/ensure-bytecode-implementation! (impl scope 'caller))
        (let [root @leaf]
          (.unbindRoot ^clojure.lang.Var leaf)
          (testing "linked while unbound"
            (is (contains? (failure #(caller 5.0)) ClassCastException))
            (alter-var-root leaf (constantly root))
            (is (= 10.0 (caller 5.0))))
          (testing "unbound after linking"
            (dotimes [_ hot] (caller 5.0))
            (.unbindRoot ^clojure.lang.Var leaf)
            (is (= 10.0 (caller 5.0)) "the unnotified site still holds the old root")
            (callsites/invalidate! leaf nil)
            (is (contains? (failure #(caller 5.0)) ClassCastException))
            (alter-var-root leaf (constantly root))
            (is (= 10.0 (caller 5.0)))))))))

(deftest a-more-specific-method-is-seen-by-a-compiled-caller
  ;; Research probe R2. The compiled caller names one implementation Var. The
  ;; new method makes that choice another one, so the caller is compiled again.
  (with-scope
    '[(raster.core/deftm g [x :- Number] :- Double 1.0)
      (raster.core/deftm gc [x :- Double] :- Double (raster.numeric/+ (g x) 0.0))]
    (fn [scope]
      (let [g (ns-resolve scope 'g) gc (ns-resolve scope 'gc)]
        (is (= 1.0 (gc 5.0)))
        (binding [*ns* scope]
          (eval '(raster.core/deftm g [x :- Double] :- Double 2.0)))
        (is (= 2.0 (g 5.0) (gc 5.0)))))))

(deftest root-sites-share-one-watch-and-are-held-weakly
  (let [scope (create-ns (gensym "raster.root-callsite."))
        v (intern scope 'target :a)
        registry @#'callsites/root-registry
        link #(callsites/root-bootstrap nil "root" (MethodType/methodType Object)
                                        (str (ns-name scope)) "target")
        value #(.invokeWithArguments (.dynamicInvoker ^MutableCallSite %) ^java.util.List [])]
    (try
      (let [first-site (link) second-site (link)]
        (is (= [:a :a] (map value [first-site second-site])))
        (alter-var-root v (constantly :b))
        (is (= [:b :b] (map value [first-site second-site])))
        (is (= [::callsites/root-change] (keys (.getWatches ^clojure.lang.Var v))))
        (let [references (locking registry (vec (get registry v)))]
          (is (= [first-site second-site] (map #(.get ^WeakReference %) references)))
          ;; The registry holds only these references. Clearing them stands
          ;; in for collecting the sites, without forcing a GC.
          (run! #(.clear ^WeakReference %) references))
        (callsites/invalidate! v nil)
        (is (locking registry (nil? (get registry v))))
        (is (= [::callsites/root-change] (keys (.getWatches ^clojure.lang.Var v)))
            "the shared watch stays after the last site"))
      (finally (remove-ns (ns-name scope))))))

(deftest concurrent-callers-see-the-old-or-the-new-root
  (with-scope
    '[(raster.core/deftm times [x :- Double y :- Double] :- Double (raster.numeric/* x y))
      (raster.core/deftm plus [x :- Double y :- Double] :- Double (raster.numeric/+ x y))
      (raster.core/deftm caller [x :- Double] :- Double (raster.numeric/+ (times x 2.0) 0.0))]
    (fn [scope]
      (let [caller (ns-resolve scope 'caller)
            times (impl scope 'times) plus (impl scope 'plus)
            _ (run! r/ensure-bytecode-implementation! [times plus (impl scope 'caller)])
            [product sum] [@times @plus]
            running (atom true)
            workers (doall (for [_ (range 2)]
                             (future (loop [seen #{}]
                                       (if @running (recur (conj seen (caller 5.0))) seen)))))]
        (try
          (dotimes [i 2000] (alter-var-root times (constantly (if (even? i) sum product))))
          (finally (reset! running false)))
        (is (every? #{10.0 7.0} (apply concat (map deref workers))))
        (is (= 10.0 (caller 5.0)))))))
