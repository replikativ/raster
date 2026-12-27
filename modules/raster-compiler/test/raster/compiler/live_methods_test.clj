(ns raster.compiler.live-methods-test
  "Compiled methods and compile-aot follow the definitions they were made from
  (numerical-model.md, \"Live and linked code\")."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.core.dispatch :as dispatch]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.world :as world]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.specialization :as spec]
            [raster.core :as core]
            [raster.numeric]))

(defn- with-definitions
  "Evaluate `forms` in a namespace of their own, then call `f` with a function
  that evaluates one more form there."
  [forms f]
  (let [home (create-ns (gensym "raster.compiler.live-methods-fixture"))
        run #(binding [*ns* home] (eval %))]
    (try (run '(do (clojure.core/refer 'clojure.core)
                   (clojure.core/require '[raster.core :refer [deftm unregister!]] '[raster.numeric :as n])))
         (run! run forms)
         (f run)
         (finally (remove-ns (ns-name home))))))

(def ^:private general '(deftm part [x :- Number] :- Double 1.0))
(def ^:private specific '(deftm part [x :- Double] :- Double (n/* x 10.0)))
(def ^:private whole '(deftm whole [x :- Double] :- Double (n/+ (part x) 0.5)))

(defn- implementation [run method]
  (run (list 'var-get (list 'var (symbol (str method "-impl"))))))

(deftest a-new-method-reaches-a-compiled-caller
  (with-definitions [general whole]
    (fn [run]
      (let [whole (run '(var whole)) compiled (jvm/compile-aot whole)]
        (is (= 1.5 (whole 2.0) (compiled 2.0)))
        (run specific)
        (is (= 20.5 (whole 2.0) (compiled 2.0)))
        (testing "and its removal too"
          (run '(unregister! (var part)))
          (run general)
          (is (= 1.5 (whole 2.0) (compiled 2.0))))))))

(deftest only-callers-with-another-choice-are-compiled-again
  (with-definitions [general whole '(deftm other [x :- Long] :- Double (part x))]
    (fn [run]
      (is (= [1.5 1.0] (run '[(whole 2.0) (other 2)])))
      (let [before (implementation run "other_m_long") callers (implementation run "whole_m_double")]
        (run specific)
        (is (= [20.5 1.0] (run '[(whole 2.0) (other 2)])))
        (is (identical? before (implementation run "other_m_long")))
        (is (not (identical? callers (implementation run "whole_m_double"))))))))

(deftest another-result-type-reaches-the-caller
  (with-definitions ['(deftm part [x :- Double] :- Double x) '(deftm whole [x :- Double] (n// (part x) 2))]
    (fn [run]
      (is (= 3.5 (run '(whole 7.0))))
      (run '(deftm part [x :- Double] :- Long 9))
      (is (= 4.5 (run '(whole 7.0)))))))

(deftest a-replaced-body-reaches-the-caller
  (with-definitions [specific whole]
    (fn [run]
      (let [whole (run '(var whole)) compiled (jvm/compile-aot whole)]
        (is (= 20.5 (whole 2.0) (compiled 2.0)))
        (run '(deftm part [x :- Double] :- Double (n/* x 100.0)))
        (is (= 200.5 (whole 2.0) (compiled 2.0)) "inlined by compile-aot")
        (run '(deftm whole [x :- Double] :- Double (part x)))
        (is (= 200.0 (whole 2.0) (compiled 2.0)))))))

(deftest a-more-specific-template
  (with-definitions ['(deftm part (All [T] [x :- T] :- Double 1.0)) whole]
    (fn [run]
      (let [whole (run '(var whole)) compiled (jvm/compile-aot whole)]
        (is (= 1.5 (whole 2.0) (compiled 2.0)))
        (run '(deftm part (All [T] [x :- T] :- Double 3.0)))
        (is (= 3.5 (whole 2.0) (compiled 2.0)))
        (run specific)
        (is (= 20.5 (whole 2.0) (compiled 2.0)))))))

(deftest a-value-in-the-code-follows-its-var
  (with-definitions ['(def factor 2.0) '(def ^:const fixed 2.0) '(def ^:dynamic *bound* 2.0)
                     '(deftm whole [x :- Double] :- Double (n/* x factor))
                     '(deftm constant [x :- Double] :- Double (n/* x fixed))
                     '(deftm dynamic [x :- Double] :- Double (n/* x *bound*))]
    (fn [run]
      (let [whole (run '(var whole)) compiled (jvm/compile-aot whole)
            dynamic (run '(var dynamic)) compiled-dynamic (jvm/compile-aot dynamic)]
        (is (= 6.0 (whole 3.0) (compiled 3.0) (run '(constant 3.0))))
        (run '(def factor 4.0))
        (is (= 12.0 (whole 3.0) (compiled 3.0)))
        (run '(def factor 5))
        (is (= 15.0 (whole 3.0) (compiled 3.0)) "of another class")
        (run '(def ^:const fixed 4.0))
        (is (= 12.0 (run '(constant 3.0))) "unlike Clojure, which keeps the 2.0")
        (is (= [6.0 6.0] [(dynamic 3.0) (compiled-dynamic 3.0)]))
        (with-bindings {(run '(var *bound*)) 3.0}
          (is (= [9.0 9.0] [(dynamic 3.0) (compiled-dynamic 3.0)])))))))

(deftest a-definition-as-dynamic-is-another-one
  (with-definitions ['(def k 2.0) '(deftm amount [x :- Double] :- Double k)]
    (fn [run]
      (is (= 2.0 (run '(amount 0.0))))
      (run '(def ^:dynamic k (var-get (var k))))
      (is (= [2.0 7.0] (run '[(amount 0.0) (binding [k 7.0] (amount 0.0))]))))))

(deftest a-method-made-from-a-template
  (with-definitions ['(def k 2.0) '(deftm amount (All [T] [x :- T] :- Double k))
                     '(deftm caller [x :- Float] :- Double (amount x))]
    (fn [run]
      (let [call '[(amount (float 0.0)) (caller (float 0.0))]]
        (is (= [2.0 2.0] (run call)))
        (run '(def k 4.0))
        (is (= [4.0 4.0] (run call)))))))

(deftest a-method-is-removed
  (with-definitions ['(deftm total (All [T] [x :- T] :- T x)) '(deftm total [x :- Double] :- Double (n/+ 5.0 x))
                     '(deftm caller [x :- Double] :- Double (total x))]
    (fn [run]
      (let [compiled (jvm/compile-aot (run '(var total)) :dtype :double)]
        (is (= 7.0 (compiled 2.0) (run '(caller 2.0))))
        (run '(raster.core/remove-method! (var total) '[double]))
        (is (= 2.0 (compiled 2.0) (run '(caller 2.0)) (run '(total 2.0))))))))

(deftest a-method-for-all-operands-of-a-fold
  (with-definitions ['(deftm combine [x :- Double y :- Double] :- Double (n/+ x y))]
    (fn [run]
      (dispatch/set-variadic! (run '(var combine)) :fold)
      (run '(deftm f [x :- Double] :- Double (combine x x x)))
      (let [compiled (jvm/compile-aot (run '(var f)))]
        (is (= 6.0 (run '(f 2.0)) (compiled 2.0)))
        (run '(deftm combine [x :- Double y :- Double z :- Double] :- Double 99.0))
        (is (= 99.0 (run '(combine 2.0 2.0 2.0)) (run '(f 2.0)) (compiled 2.0)))))))

(deftest another-function-in-the-place-of-a-generic
  (with-definitions ['(deftm part [x :- Double] :- Double 1.0) '(deftm whole [x :- Double] :- Double (part x))]
    (fn [run]
      (let [compiled (jvm/compile-aot (run '(var whole)))
            call #(vector (run '(part 0.0)) (run '(whole 0.0)) (compiled 0.0))]
        (is (= [1.0 1.0 1.0] (call)))
        (is (= [42.0 42.0 42.0] (with-redefs-fn {(run '(var part)) (constantly 42.0)} call)))
        (is (= [1.0 1.0 1.0] (call)))))))

(deftest a-method-defined-in-another-namespace
  (with-definitions ['(deftm p [x :- Double] :- Double 1.0) '(deftm f [x :- Double] :- Double (p x))]
    (fn [run]
      (let [compiled (jvm/compile-aot (run '(var p)))
            p (symbol (run '(var p)))]
        (is (= 1.0 (run '(f 0.0)) (compiled 0.0)))
        (with-definitions [(list 'deftm p '[x :- Double] :- 'Double 2.0)]
          (fn [_]
            (is (= 2.0 (run '(p 0.0)) (run '(f 0.0)) (compiled 0.0)
                   ((jvm/compile-aot (run '(var p))) 0.0)))))))))

(deftest a-clojure-function-with-its-source
  (with-definitions ['(def k 1.0) '(raster.core/defn* helper [^double x] k)
                     '(deftm wrap [x :- Double] :- Double (helper x))]
    (fn [run]
      (let [compiled (jvm/compile-aot (run '(var helper)))
            inlined (jvm/compile-aot (run '(var wrap)))
            call #(vector (compiled 0.0) (inlined 0.0) (run '(wrap 0.0)))]
        (is (= [1.0 1.0 1.0] (call)))
        (run '(raster.core/defn* helper [^double x] (n/+ k 4.0)))
        (is (= [5.0 5.0 5.0] (call)))
        (run '(def k 2.0))
        (is (= [6.0 6.0 6.0] (call)))))))

(deftest a-declared-subtype-is-another-choice
  (with-definitions ['(raster.core/defabstract Parent) '(raster.core/defabstract Child :extends Parent)
                     '(deftype Box [])]
    (fn [run]
      (run '(raster.compiler.core.dispatch/register-subtype! Box Parent))
      (run '(deftm which [x :- Parent] :- Long 1))
      (run '(deftm which [x :- Child] :- Long 2))
      (run '(deftm f [x :- Box] :- Long (which x)))
      (is (= [1 1] (run '[(which (Box.)) (f (Box.))])))
      (run '(raster.compiler.core.dispatch/register-subtype! Box Child))
      (is (= [2 2] (run '[(which (Box.)) (f (Box.))]))))))

(deftest a-name-that-means-another-definition
  (with-definitions ['(def k 7.0)]
    (fn [other]
      (with-definitions ['(def k 2.0) (list 'alias ''src (list 'quote (symbol (namespace (symbol (other '(var k)))))))
                         '(deftm cold [x :- Double] :- Double src/k) '(deftm warm [x :- Double] :- Double (n/+ src/k k))]
        (fn [run]
          (is (= 9.0 (run '(warm 0.0))))
          (run '(do (ns-unalias *ns* 'src) (alias 'src (ns-name *ns*))))
          (is (= 9.0 (run '(warm 0.0))) "what is compiled keeps its definitions")
          (is (thrown-with-msg? Exception #"`src/k` in `cold.* means another Var" (run '(cold 0.0))))
          (run '(def k 3.0))
          (is (thrown-with-msg? Exception #"`src/k` in `warm.* means another Var" (run '(warm 0.0))))
          (run '(deftm warm [x :- Double] :- Double src/k))
          (is (= 3.0 (run '(warm 0.0)))))))))

(deftest a-declared-hint-is-another-choice
  (with-definitions ['(defn source ^double [x] 2.0)
                     '(deftm pick [x :- Double] :- Long 1) '(deftm pick [x :- Long] :- Long 2)
                     '(deftm f [x :- Double] :- Long (pick (source x)))]
    (fn [run]
      (is (= 1 (run '(f 0.0))))
      (run '(defn source ^long [x] 2))
      (is (= 2 (run '(f 0.0)))))))

(deftest a-change-while-an-implementation-is-put-in-place
  (with-definitions ['(def k 2.0) '(deftm read-k [x :- Double] :- Double k) '(deftm trigger [x :- Double] :- Double x)]
    (fn [run]
      (is (= 2.0 (run '(read-k 0.0))))
      (add-watch (run '(var trigger_m_double-impl)) ::reload (fn [_ v _ _] (remove-watch v ::reload) (run '(def k 4.0))))
      (run '(trigger 0.0))
      (is (= 4.0 (run '(read-k 0.0)))))))

(deftest a-second-overload-leaves-the-compiled-function-usable
  (with-definitions ['(deftm f [x :- Double] :- Double (n/+ x 1.0))]
    (fn [run]
      (let [compiled (jvm/compile-aot (run '(var f)))]
        (is (= 3.0 (compiled 2.0)))
        (run '(deftm f [x :- Long] :- Long x))
        (is (= [3.0 2] [(compiled 2.0) (compiled 2)]) "it is the generic by now")
        (is (thrown-with-msg? Exception #"Ambiguous" (jvm/compile-aot (run '(var f)))))))))

(deftest a-function-object-made-before
  (with-definitions ['(def k 2.0) '(deftm f [x :- Double] :- Double k)
                     '(deftm call [g :- (Fn [Double] Double)] :- Double (g 0.0))]
    (fn [run]
      (let [saved (run '(do (f 0.0) f)) call #(vector (saved 0.0) ((run 'call) saved))]
        (run '(deftm f [x :- Long] :- Double 0.0))
        (is (= [2.0 2.0] (call)))
        (run '(def k 4.0))
        (is (= [4.0 4.0] (call)))
        (run '(deftm f [x :- Double] :- Double 6.0))
        (is (= [6.0 6.0] (call)))))))

;; ================================================================
;; Changes from another thread, at the worst moment
;; ================================================================

(defn- interrupted
  "`(f)`, while another thread runs `change!` where `v`, a function of the
  compiler, is called for the first time: before it runs, or after it. The
  change may have to wait for `f`, but not longer."
  [v moment change! f]
  (let [original @v
        here (Thread/currentThread)
        change! (delay (let [changing (future (change!))] (deref changing 300 nil) changing))
        result (with-redefs-fn {v (fn [& args]
                                    (let [mine? (identical? here (Thread/currentThread))]
                                      (when (and mine? (= :before moment)) @change!)
                                      (let [result (apply original args)]
                                        (when (and mine? (= :after moment)) @change!)
                                        result)))}
                 f)]
    (is (realized? change!) "the place is reached")
    (is (not= ::blocked (deref @change! 20000 ::blocked)) "no thread waits for the other")
    result))

(deftest a-change-during-the-first-call
  (doseq [[v moment] [[#'core/jit-walk-with-tc :before] [#'core/jit-walk-with-tc :after]
                      [#'world/read-by! :before] [#'world/read-by! :after]
                      [#'core/install-made! :before] [#'core/install-made! :after]]]
    (with-definitions ['(def k 2.0) '(deftm part [x :- Number] :- Double 1.0)
                       '(deftm whole [x :- Double] :- Double (n/+ k (part x)))]
      (fn [run]
        (testing [v moment]
          (is (contains? #{3.0 5.0 13.0}
                         (interrupted v moment #(do (run '(def k 4.0)) (run '(deftm part [x :- Double] :- Double 9.0)))
                                      #(run '(whole 0.0))))
              "a value of one of the three worlds")
          (is (= 13.0 (run '(whole 0.0)))))))))

(deftest a-change-while-a-function-is-compiled
  (doseq [[v moment] [[#'core/source-metadata :before] [#'core/source-metadata :after]
                      [#'jvm/compile-form :before] [#'jvm/compile-form :after]]]
    (with-definitions ['(deftm f [x :- Double] :- Double 1.0)]
      (fn [run]
        (testing [v moment]
          (let [compiled (interrupted v moment #(run '(deftm f [x :- Double] :- Double 2.0))
                                      #(jvm/compile-aot (run '(var f))))]
            (is (= 2.0 (compiled 0.0)))))))))

(deftest a-change-while-an-overload-is-published
  (with-definitions ['(def k 2.0) '(deftm f [x :- Double] :- Double k)
                     '(deftm call [g :- (Fn [Double] Double)] :- Double (g 0.0))]
    (fn [run]
      (is (= 2.0 (run '(f 0.0))))
      (interrupted #'dispatch/publish-dispatch! :before #(run '(def k 4.0))
                   #(run '(deftm f [x :- Long] :- Double 0.0)))
      (is (= [4.0 4.0] (run '[(f 0.0) (call f)]))))))

(deftest compiled-code-put-in-place-is-no-change-of-the-world
  (with-definitions ['(deftm f [x :- Double] :- Double (n/+ x 1.0))]
    (fn [run]
      (world/observe! (run '(var f_m_double-impl)))
      (let [before (world/revision)]
        (is (= 2.0 (run '(f 1.0))))
        (is (= before (world/revision)))
        (world/advance!)
        (is (= 2.0 (run '(f 1.0))))
        (is (= (inc before) (world/revision)))))))

(deftest a-definition-replaced-while-it-is-compiled
  (doseq [[v moment] [[#'core/do-bytecode-upgrade! :before] [#'core/jit-walk-with-tc :before]
                      [#'world/read-by! :before] [#'core/install-made! :before] [#'core/install-made! :after]]]
    (with-definitions ['(deftm f [x :- Double] :- Double 1.0)]
      (fn [run]
        (testing [v moment]
          (is (contains? #{1.0 2.0} (interrupted v moment #(run '(deftm f [x :- Double] :- Double 2.0)) #(run '(f 0.0)))))
          (is (= 2.0 (run '(f 0.0)))))))))

(deftest a-template-replaced-while-a-method-is-made-from-it
  (doseq [moment [:before :after]]
    (with-definitions ['(deftm p (All [T] [x :- T] :- Double 1.0))]
      (fn [run]
        (is (contains? #{1.0 2.0}
                       (interrupted #'core/register-parametric-specialization! moment
                                    #(run '(deftm p (All [T] [x :- T] :- Double 2.0))) #(run '(p (float 0))))))
        (is (= 2.0 (run '(p (float 0)))))))
    (with-definitions ['(deftm p (All [T] [x :- T] :- Double 1.0))]
      (fn [run]
        (interrupted #'core/register-parametric-specialization! moment
                     #(run '(deftm p [x :- Float] :- Double 3.0)) #(run '(p (float 0))))
        (is (= 3.0 (run '(p (float 0)))) "a declared method is not replaced by the template")))))

(deftest a-signature-replaced-while-a-function-is-compiled
  ;; Both definitions return their second argument.
  (with-definitions ['(deftm f [x :- Double y :- Double] :- Double y)]
    (fn [run]
      (let [compiled (interrupted #'spec/get-walked-body :before
                                  #(run '(deftm f [y :- Double x :- Double] :- Double x))
                                  #(jvm/compile-aot (run '(var f))))]
        (is (= 2.0 (compiled 1.0 2.0)))))))

(deftest a-change-made-by-a-watch-on-the-implementation
  (with-definitions ['(def k 2.0) '(deftm f [x :- Double] :- Double k)
                     '(deftm call [g :- (Fn [Double] Double)] :- Double (g 0.0))]
    (fn [run]
      (add-watch (run '(var f_m_double-impl)) ::once
                 (fn [_ v _ _] (remove-watch v ::once) (alter-var-root (run '(var k)) (constantly 4.0))))
      (is (= 2.0 (run '(f 0.0))) "the call began before")
      (is (= [4.0 4.0] (run '[(f 0.0) (call f)]))))))

(deftest a-watch-that-replaces-a-generic
  (with-definitions ['(deftm p (All [T] [x :- T] :- Double 1.0)) '(deftm q [x :- Double] :- Double (p x))]
    (fn [run]
      (is (= 1.0 (run '(q 0.0))))
      (add-watch (run '(var p)) ::once
                 (fn [_ v _ _] (remove-watch v ::once) (alter-var-root v (constantly (constantly 42.0)))))
      (run '(p (float 0)))
      (is (= [42.0 42.0] (run '[(p 0.0) (q 0.0)]))))))

;; ================================================================
;; Definitions and compilers that meet half way
;; ================================================================

(deftest a-call-between-the-stub-and-its-registration
  (with-definitions ['(def k 2.0) '(deftm f [x :- Double] :- Double 1.0)
                     '(deftm call [g :- (Fn [Double] Double)] :- Double (g 0.0))]
    (fn [run]
      (is (= [1.0 1.0] (run '[(f 0.0) (call f)])))
      (interrupted #'core/register-lazy-method! :before
                   #(do (run '(f 0.0)) (run '(def k 4.0)))
                   #(run '(deftm f [x :- Double] :- Double k)))
      (is (= [4.0 4.0] (run '[(f 0.0) (call f)]))))))

(deftest a-definition-is-never-without-a-plan
  (with-definitions ['(deftm f [x :- Double] :- Double 1.0)]
    (fn [run]
      (doseq [warm? [false true]]
        (when warm? (run '(f 0.0)))
        (is (= 1.0 (interrupted #'core/lazy-implementation! :before (fn []) #(do (run '(deftm f [x :- Double] :- Double 1.0))
                                                                                (run '(f 0.0)))))))
      (let [plan (:raster.core/lazy (meta (run '(var f_m_double-impl))))]
        (run '(clojure.core/when-not (clojure.core/bound? (var f_m_double-impl)) (def f_m_double-impl)))
        (is (identical? plan (:raster.core/lazy (meta (run '(var f_m_double-impl))))))))))

(deftest a-replaced-source-is-not-compiled-under-other-names
  (with-definitions ['(def k 9.0)]
    (fn [other]
      (with-definitions ['(def k 1.0) '(alias 'src (ns-name *ns*)) '(deftm h [x :- Double] :- Double src/k)]
        (fn [run]
          (run '(ns-unalias *ns* 'src))
          (run (list 'alias ''src (list 'quote (symbol (namespace (symbol (other '(var k))))))))
          (is (contains? #{:moved-names 2.0}
                         (try (interrupted #'core/ensure-walked-body! :before
                                           #(run '(deftm h [x :- Double] :- Double 2.0)) #(run '(h 0.0)))
                              (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))
          (is (= 2.0 (run '(h 0.0)))))))))

(deftest one-question-of-two-namespaces
  (let [box '(deftype Box [])
        subtype #(list 'raster.compiler.core.dispatch/register-subtype! 'Box %)]
    (with-definitions ['(raster.core/defabstract Parent) '(raster.core/defabstract Child :extends Parent) box]
      (fn [a]
        (a '(deftm which [x :- Parent] :- Long 1))
        (a '(deftm which [x :- Child] :- Long 2))
        (with-definitions [box]
          (fn [b]
            (doseq [abstract '[Parent Child]] (b (list 'import (symbol (.getName ^Class (a abstract))))))
            (doseq [run [a b]] (run (subtype 'Parent)))
            (let [which (symbol (a '(var which)))
                  scopes [(a '*ns*) (b '*ns*)]
                  made (world/settle nil (fn [] (mapv #(binding [*ns* %] (:tags (inf/registered-call-selection which '[Box])))
                                                      scopes)))]
              (is (= '[[Parent] [Parent]] (:result made)))
              (b (subtype 'Child))
              (is (nil? (world/renewed made))))))))))

(deftest that-there-is-no-method-table-is-an-answer
  (with-definitions ['(defn plain [x] x)]
    (fn [run]
      (let [made (world/settle nil #(boolean (dispatch/live-table (run '(var plain)))))]
        (is (false? (:result made)))
        (run '(deftm plain [x :- Double] :- Double 1.0))
        (is (nil? (world/renewed made)))))))

(deftest an-answer-from-before-a-template-was-used
  (with-definitions ['(deftm p (All [T] [x :- T] :- Double 1.0))]
    (fn [run]
      (let [v (run '(var p)) go (atom false)
            make (fn [] (let [found (boolean (inf/exact-method v '[float]))]
                          (world/ask v :prepare #(do (when @go (core/ensure-dtype-specialization! v :float)) true))
                          found))
            made (world/settle nil make)]
        (is (false? (:result made)))
        (reset! go true)
        (world/advance!)
        (is (nil? (world/renewed made)))
        (is (true? (:result (world/settle made make))))))))

(deftest a-template-used-while-its-generic-is-replaced
  (with-definitions ['(deftm p (All [T] [x :- T] :- Double 1.0)) '(def saved p)]
    (fn [run]
      (let [v (run '(var p))]
        (with-redefs-fn {v (constantly 42.0)}
          #(is (= [1.0 42.0] (run '[(saved (float 0)) (p 0.0)]))))
        (is (some? (dispatch/live-table v)))
        (is (= [1.0 1.0] (run '[(p 0.0) (p (float 0))])))))))

(deftest a-watch-that-puts-the-new-function-elsewhere
  (with-definitions ['(deftm p (All [T] [x :- T] :- Double 1.0)) '(deftm g [x :- Double] :- Double 7.0)
                     '(deftm q [x :- Double] :- Double (g x))]
    (fn [run]
      (is (= 7.0 (run '(q 0.0))))
      (add-watch (run '(var p)) ::once
                 (fn [_ v _ dispatcher]
                   (remove-watch v ::once)
                   (alter-var-root (run '(var g)) (constantly dispatcher))))
      (run '(p (float 0)))
      (is (= [1.0 1.0] (run '[(g 0.0) (q 0.0)]))))))

;; ================================================================
;; What a call reaches after a change
;; ================================================================

(deftest a-compiled-function-whose-var-holds-another
  (with-definitions ['(deftm f [x :- Double] :- Double 1.0)
                     '(raster.core/defn* h [^double x] 1.0)]
    (fn [run]
      (doseq [name '[f h]
              :let [v (run (list 'var name)) compiled (jvm/compile-aot v)]]
        (is (= 1.0 (compiled 0.0)))
        (with-redefs-fn {v (constantly 42.0)} #(is (= 42.0 (compiled 0.0)) name))
        (is (= 1.0 (compiled 0.0)))
        (run (list 'defn name '[x] 7.0))
        (is (= 7.0 (compiled 0.0)))))))

(deftest a-compiled-function-whose-method-is-gone
  (with-definitions ['(deftm f [x :- Double] :- Double x)]
    (fn [run]
      (let [compiled (jvm/compile-aot (run '(var f)) :dtype :double)]
        (is (= 2.0 (compiled 2.0)))
        (run '(unregister! (var f)))
        (is (thrown-with-msg? Exception #"(?i)no .*method" (compiled 2.0)))
        (run '(deftm f [x :- Long] :- Long 7))
        (is (= 7 (compiled 2)))))))

(deftest a-function-object-whose-method-was-removed
  (with-definitions ['(deftm f [x :- Double] :- Double 1.0)
                     '(deftm call [g :- (Fn [Double] Double)] :- Double (g 0.0))]
    (fn [run]
      (let [saved (run '(do (f 0.0) f)) call #(vector (saved 0.0) ((run 'call) saved))]
        (is (= [1.0 1.0] (call)))
        (run '(raster.core/remove-method! (var f) '[double]))
        (is (thrown-with-msg? Exception #"(?i)no .*method" ((run 'call) saved)))
        (run '(deftm f [x :- Double] :- Double 2.0))
        (is (= [2.0 2.0] (call)))))))

(deftest a-var-that-becomes-dynamic
  (with-definitions ['(def k "old") '(deftm value [x :- Double] :- Object k)]
    (fn [run]
      (is (= "old" (run '(value 0.0))))
      (run '(def ^:dynamic k "old"))
      (is (= "new" (run '(binding [k "new"] (value 0.0))))))))

(deftest two-expansions-of-one-definition
  (with-definitions []
    (fn [run]
      (let [old (run '(macroexpand-1 '(raster.core/defn* h [^double x] 1.0)))]
        (run '(macroexpand-1 '(raster.core/defn* h [^double x] 2.0)))
        (run old)
        (is (= [1.0 1.0] [(run '(h 0.0)) ((jvm/compile-aot (run '(var h))) 0.0)]))))))

(deftest a-parameter-hides-a-definition
  (with-definitions ['(def x 1.0) '(deftm f [x :- Double] :- Double x)]
    (fn [run]
      (run '(ns-unmap *ns* 'x))
      (is (= 2.0 (run '(f 2.0)))))))

(deftest generics-that-would-share-an-implementation
  (with-definitions ['(create-ns 'raster.compiler.live-methods-a) '(create-ns 'raster.compiler.live-methods-b)
                     '(deftm raster.compiler.live-methods-a/p [x :- Double] :- Double 1.0)]
    (fn [run]
      (is (thrown-with-msg? Exception #"already defines the method"
                            (run '(deftm raster.compiler.live-methods-b/p [x :- Double] :- Double 2.0))))
      (is (= 1.0 (run '(raster.compiler.live-methods-a/p 0.0)))))))

(deftest a-specialization-follows-a-constant
  (with-definitions ['(def k 2.0) '(deftm f [x :- Double] :- Double k)]
    (fn [run]
      (let [value #((run (core/specialize-fn! (run '(var f)) '{:element-type Double :tags [double]})) 0.0)]
        (is (= 2.0 (value)))
        (run '(def k 4.0))
        (is (= 4.0 (value)))))))
