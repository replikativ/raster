(ns raster.compiler.ir.destinations-test
  "Rows placed in caller arrays (`:destinations`): a declared write. The
  validator's rules, the interpreter as the value reference, fusion, the
  JVM lowering and its alias guard, and the passes that decline."
  (:require [clojure.test :refer [deftest is]]
            [raster.par :as par]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.jvm :as jvm]
            [raster.compiler.passes.checkpoint :as checkpoint]
            [raster.compiler.passes.forward :as f]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.fusion-test :as ft]
            [raster.compiler.passes.loops-staged-test :as lst]
            [raster.compiler.passes.loops-test :as lt]
            [raster.compiler.passes.reverse :as r]
            [raster.compiler.passes.stage :as stage]
            [raster.compiler.passes.workgroup :as workgroup]))

;; Programs over inputs x y [n], z [m], start [], idx [n] (long), from the
;; fusion tests' builder: [id results kind attrs arrays captures params outs].
(def ^:private program @#'ft/program)
(def ^:private over @#'ft/over)
(def ^:private fold @#'ft/fold)

(defn- refusal [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))

(def ^:private kinds
  (program [['e0 '[s0 r] 'scan (fold :left '[a] [0.0]) '[x] [] '[a x] '[(+ a x) (* a x)]]
            ['e1 '[s1] 'reduce (fold :left '[a] [0.0]) '[x] [] '[a x] '[(+ a x)]]
            ['e2 '[g] 'scalar (over 1) '[start] [] '[v] '[(* v v)]]
            ['e3 '[p] 'gather {:groups 'n} '[x idx] [] nil nil]
            ['e4 '[q] 'scatter-add {:groups 'n} '[x idx] [] nil nil]
            ['e6 '[v] 'map (over 'n) '[y] [] '[y] '[(+ y y)]]
            ['e5 '[u] 'map (over 'n) '[x] [] '[x] '[(* x x)]]]
           '[s0 r s1 g p q u v x]))

(deftest validator-rules
  (let [placed (ir/place kinds 'u 'y)
        rule #(select-keys (refusal %) [:declined :rule])]
    ;; Accepted: a map row, a scan row; the write is the equation's effect
    ;; and the program's. Rule (b): an input takes at most one result.
    (is (= '{u y} (:destinations (second placed))))
    (is (= #{'[:write y]} (:effects (second placed)) (get-in (second placed) '[:equations e5 :effects])))
    (is (= '{r z} (:destinations (second (ir/place (ir/bind-sizes kinds '{n 3 m 3}) 'r 'z)))))
    (doseq [result '[s0 s1 g p q y]]
      (is (= {:declined :destination :rule :kind} (rule #(ir/place kinds result 'y))) (str result)))
    (is (= {:declined :destination :rule :input} (rule #(ir/place kinds 'u 'p))))
    (doseq [input '[z start idx]]
      (is (= {:declined :destination :rule :type} (rule #(ir/place kinds 'u input))) (str input)))
    (is (= {:declined :destination :rule :output} (rule #(ir/place kinds 'r 'x))))
    (is (= {:declined :destination :rule :later-read :at '[r y]} (refusal #(ir/place kinds 'r 'y)))
        "e6 reads y after the scan writes it")
    (is (= {:declined :destination :rule :shared}
           (rule #(ir/validate! (list 'soac-program (assoc-in (second placed) [:destinations 'r] 'y)
                                      (nth kinds 2) (last kinds))))))
    (is (= {:declined :destination :rule :form}
           (rule #(ir/validate! (list 'soac-program (assoc (second kinds) :destinations {})
                                      (nth kinds 2) (last kinds))))))
    ;; The effects agree with the destinations exactly.
    (let [[tag facts body outs] placed]
      (is (= :facts (:declined (refusal #(ir/validate! (list tag (assoc facts :effects #{}) body outs))))))
      (is (= :effect (:declined (refusal #(ir/validate! (list tag (assoc-in facts '[:equations e5 :effects] #{})
                                                               body outs)))))))
    ;; Interpretation is unchanged: the placed row is a value.
    (let [args (lt/arguments kinds 3 true)]
      (is (= (lt/bits (ir/interpret kinds args)) (lt/bits (ir/interpret placed args)))))))

;; Placed rows against the interpreter. The reference is the same program
;; with each placed row also an output; interpretation mutates nothing.

(defn- staged-axpy [dtype]
  (let [{:keys [program guard!]} (stage/stage #'par/axpy {:dtype dtype})]
    (guard!)
    (ir/place program 'row0 'a2)))

(def ^:private placed
  {:axpy-double #(staged-axpy :double)
   :axpy-float #(staged-axpy :float)
   :chain #(ir/place (program [['e0 '[t] 'map (over 'n) '[x y] [] '[x y] '[(+ x y)]]
                               ['e1 '[u] 'map (over 'n) '[t x] [] '[t x] '[(* t x)]]
                               ['e2 '[w] 'map (over 'n) '[u y] [] '[u y] '[(- u y)]]] '[w])
                     'w 'y)
   ;; s folds the old contents of y, fused or not.
   :old-contents #(ir/place (program [['e0 '[t] 'map (over 'n) '[x] [] '[x] '[(* x x)]]
                                      ['e1 '[s] 'reduce (fold :left '[a] [0.0]) '[y] [] '[a y] '[(+ a y)]]
                                      ['e2 '[w] 'map (over 'n) '[t y] [] '[t y] '[(+ t y)]]] '[w s])
                            'w 'y)
   ;; w is read as the new value and is not an output.
   :new-value #(ir/place (program [['e0 '[w] 'map (over 'n) '[x y] [] '[x y] '[(* x y)]]
                                   ['e1 '[s] 'reduce (fold :left '[a] [0.5]) '[w] [] '[a w] '[(+ a w)]]
                                   ['e2 '[v] 'map (over 'n) '[w x] [] '[w x] '[(+ w x)]]] '[s v])
                         'w 'y)})

(defn- check-call
  "Run `compiled` on fresh arrays for `args`; compare with `expected`."
  [[tag facts body outputs :as program] compiled args expected label]
  (let [destinations (:destinations facts)
        index (zipmap (:inputs facts) (range))
        natives (lt/native program args)
        before (mapv #(lt/bits [%]) natives)
        result (apply compiled natives)
        outs (if (= 1 (count outputs)) [result] result)
        value (zipmap (into outputs (remove (set outputs) (keys destinations))) expected)]
    (is (= (lt/bits (take (count outputs) expected)) (lt/bits outs)) label)
    (doseq [[j out] (map-indexed vector outputs) :when (destinations out)]
      (is (identical? (outs j) (natives (index (destinations out)))) label))
    (doseq [[row input] destinations]
      (is (= (lt/bits [(value row)]) (lt/bits [(natives (index input))])) label))
    (doseq [[input j] index :when (not-any? #{input} (vals destinations))]
      (is (= (before j) (lt/bits [(natives j)])) label))))

(defn- reference [[tag facts body outputs] args]
  (ir/interpret (list tag facts body (into outputs (remove (set outputs) (keys (:destinations facts))))) args))

(deftest placed-equals-functional
  ;; Fused and unfused, one compilation each, extents 0 1 2 7, finite and
  ;; special values.
  (doseq [[label make] placed
          :let [p (make)
                compiled {:fused (jvm/compile-program p) :unfused (#'jvm/compile-fused p)}]
          [route f] compiled
          k [0 1 2 7] adversarial? [false true]
          :let [args (lt/arguments p k adversarial?)]]
    (is (fn? f) (pr-str label route f))
    (is (= (lt/bits (ir/interpret p args)) (lt/bits (ir/interpret (fusion/fuse p) args))) (pr-str label k))
    (check-call p f args (reference p args) (pr-str label route k adversarial?))))

(deftest fusion-keeps-the-write
  (let [decide #(mapv :reason (:decisions (fusion/inspect ((placed %)))))
        [_ facts body] (fusion/fuse ((placed :new-value)))]
    (is (= [:no-producer :no-producer :destination] (decide :old-contents)))
    (is (= [:no-producer :compose :compose] (decide :chain) (decide :new-value)))
    ;; The scan keeps the placed row visible and carries the write.
    (is (= '[scan] (mapv #(first (nth % 3)) body)))
    (is (some #{'w} (nth (first body) 2)))
    (is (= {'e0 {:effects #{'[:write y]} :aliases {}}} (:equations facts)))))

;; One rule for every program, fused or not: a destination is no other
;; input's array. Who reads the other input, and when, does not matter.
(def ^:private shared
  {:read-by-the-writer #(staged-axpy :double)
   :read-by-the-writer-float #(staged-axpy :float)
   :read-before (placed :old-contents)
   :read-after #(ir/place (program [['e0 '[w] 'map (over 'n) '[x y] [] '[x y] '[(* x y)]]
                                    ['e1 '[s] 'reduce (fold :left '[a] [0.0]) '[x] [] '[a x] '[(+ a x)]]] '[w s])
                          'w 'y)
   ;; Codex, 2026-12-21: fusion moved the read of y into the writing loop,
   ;; and the fused program accepted the call.
   :read-moved-to-the-writer
   #(ir/place (program [['e0 '[t] 'map (over 'n) '[x] [] '[x] '[(* x x)]]
                        ['e1 '[w] 'map (over 'n) '[x] [] '[x] '[(+ x x)]]
                        ['e2 '[u] 'map (over 'n) '[t y] [] '[t y] '[(+ t y)]]] '[w u])
              'w 'x)
   ;; The reverse: fusion moved the writer above the read of y, and the
   ;; fused program refused a call the unfused one accepted.
   :read-moved-after-the-writer
   #(ir/place (program [['e0 '[t] 'map (over 'n) '[x] [] '[x] '[(* x x)]]
                        ['e1 '[s] 'reduce (fold :left '[a] [0.0]) '[y] [] '[a y] '[(+ a y)]]
                        ['e2 '[w] 'map (over 'n) '[t] [] '[t] '[(+ t t)]]] '[s w])
              'w 'x)
   :never-read #(ir/place (program [['e0 '[w] 'map (over 'n) '[x] [] '[x] '[(* x x)]]] '[w]) 'w 'x)})

(deftest a-destination-is-no-other-input
  (doseq [[label make] shared
          :let [p (make)
                [_ {:keys [inputs values destinations]}] p
                d (first (vals destinations))
                position (.indexOf ^java.util.List inputs d)]
          [route f] {:fused (jvm/compile-program p) :unfused (#'jvm/compile-fused p)}
          [j x] (map-indexed vector inputs)
          :when (and (not= x d) (= (values x) (values d)))]
    (let [natives (lt/native p (lt/arguments p 3 false))
          call (assoc natives j (natives position))
          before (lt/bits call)]
      (is (= {:reason :alias :destination d :input x} (refusal #(apply f call))) (pr-str label route x))
      (is (= before (lt/bits call)) (pr-str label route x "nothing is written"))
      ;; Equal contents in distinct arrays are accepted.
      (is (nil? (refusal #(apply f (update call j aclone)))) (pr-str label route x)))))

(deftest placed-axpy-allocates-no-array
  ;; Measured 96 bytes per call at 4,096 doubles: the argument seq, no array.
  (let [f (jvm/compile-program (staged-axpy :double))
        xs (double-array 4096 0.25) ys (double-array 4096 -0.5)
        bytes (lst/allocated-per-call f [0.3 xs ys])]
    (println "allocated bytes per call: placed axpy" bytes)
    (is (< bytes 128))))

(deftest passes-without-destinations-decline
  (let [p (staged-axpy :double)
        bound (ir/bind-sizes p '{n1 4})]
    (is (= {:declined :destination} (refusal #(f/jvp p))))
    (is (= {:declined :destination} (refusal #(r/vjp p))))
    (is (= {:declined :destination} (refusal #(r/linearize p))))
    (is (= {:kind :declined :reason :destination} (checkpoint/plan bound 1024)))
    (is (= {:declined :destination} (refusal #(checkpoint/regions bound))))
    (is (= {:declined :destination} (refusal #(workgroup/plan bound :reassociate 4))))))
