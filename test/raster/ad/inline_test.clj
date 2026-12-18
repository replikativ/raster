(ns raster.ad.inline-test
  "The AD client of the scalar inliner: nested application hoisting, value+grad
   expansion through the prepared gradient program, and the call/callee arity
   contract.

  The inliner substitutes callee params for call args POSITIONALLY — `(nth args i)`
  over the param index. Nothing checked that the two had the same length, so a stale
  call site — a deftm that grew a parameter while one of its callers was not
  updated — died as a bare `IndexOutOfBoundsException: null` out of PersistentVector,
  thrown from deep inside the AD-prep inliner, naming neither the
  callee nor the arities. It read like a compiler bug; it was a wrong-arity CALL.

  (The same stale call against a PARAMETRIC (All [T]) callee fails differently and
  even more obscurely: no overload resolves, the call is never inlined, stays
  symbolic, and reverse-AD reports `No AD template for <callee>` — a message that
  points at the AD registry rather than at the call. Both shapes were hit in the same
  finetune commit, where the gemma block gained a `bs` batch param and two reference
  losses were not updated.)

  A deftm has no variadic or multi-arity form, so a wrong-arity call can never
  dispatch: it is always a bug, and the inliner must say so AT THE CALL — naming the
  callee and both arities."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :refer [deftm]]
            [raster.par]
            [raster.numeric]
            [raster.arrays]
            [raster.ad.inline :as ad-inline]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.pipeline :as pipeline]
            [raster.ad.reverse :as rev]))

(deftest no-op-ad-hoisting-preserves-exact-source-occurrences
  (let [leaf (with-meta '(helper x) {:source-marker :leaf})
        tuple (with-meta [leaf 'x] {:source-marker :tuple})
        source (with-meta (list 'outer leaf tuple) {:source-marker :root})
        scoped '(let* [x ((raster.ad.reverse/value+grad (var f)) y)] x)
        result (#'ad-inline/hoist-nested-vg ['answer source 'scoped scoped] [source tuple])]
    (is (false? (:changed? result)))
    (is (identical? source (second (:bindings result))))
    (is (identical? scoped (nth (:bindings result) 3)))
    (is (identical? source (first (:body result))))
    (is (identical? tuple (second (:body result))))
    (is (identical? leaf (second (first (:body result)))))
    (is (identical? (meta source) (meta (first (:body result)))))))

(deftest real-ad-hoisting-replaces-only-the-changed-source-path
  (let [application '((raster.ad.reverse/value+grad (var f)) x)
        leaf '(untouched x)
        source (with-meta (list 'outer leaf application) {:source-marker :root})
        result (#'ad-inline/hoist-nested-vg ['answer source] [])
        [lifted call answer transformed] (:bindings result)]
    (is (true? (:changed? result)))
    (is (symbol? lifted))
    (is (identical? application call))
    (is (= 'answer answer))
    (is (not (identical? source transformed)))
    (is (identical? leaf (second transformed)))
    (is (= lifted (nth transformed 2)))
    (is (identical? (meta source) (meta transformed))))
  (let [application '((raster.ad.reverse/value+grad (var f)) x)
        result (#'ad-inline/hoist-nested-vg ['answer application] [])]
    (is (false? (:changed? result)))
    (is (identical? application (second (:bindings result))))))

(deftest ad-hoisting-never-evaluates-quoted-data
  (let [application '((raster.ad.reverse/value+grad (var f)) x)]
    (doseq [head '[quote clojure.core/quote]
            data [application [application]]]
      (let [quoted (with-meta (list head data) {:source-marker :data})
            source (list 'outer quoted [quoted])
            result (#'ad-inline/hoist-nested-vg ['answer source 'data quoted] [quoted])]
        (is (false? (:changed? result)))
        (is (identical? source (second (:bindings result))))
        (is (identical? quoted (nth (:bindings result) 3)))
        (is (identical? quoted (first (:body result))))))
    (let [quoted (list 'quote application)
          result (#'ad-inline/hoist-nested-vg ['answer (list 'outer quoted application)] [])]
      (is (true? (:changed? result)))
      (is (= 4 (count (:bindings result))))
      (is (identical? quoted (second (nth (:bindings result) 3)))))))

(deftest value-gradient-projection-indices-use-checked-constant-evidence
  (let [elements {'vg ['primal 'gradient]}]
    (doseq [index [1 '(long 1) '(clojure.core/long 1) '(clojure.core/int (long 1))]]
      (is (= 'gradient (#'ad-inline/known-vg-element elements 'vg index))))
    (doseq [index [-1 2 'n '(long n) '(int 4294967296) '(float 1)]]
      (is (nil? (#'ad-inline/known-vg-element elements 'vg index))))))

(deftm option-loss [x :- Double y :- Double] :- Double
  (+ (* x x) (* x y)))

(deftm option-one-loss [x :- Double] :- Double (* x x))

(deftm argument-effect-loss [x :- Double unused :- Double] :- Double
  (* x x))

(deftest ad-arguments-evaluate-once-in-source-order-even-when-unused
  (doseq [mode [:value+grad :grad]]
    (let [expanded (ad-inline/inline-value+grad-call
                    {:var-sym 'raster.ad.inline-test/argument-effect-loss
                     :args '[(draw :first) (draw :unused)] :mode mode})
          f (eval (list 'fn '[draw]
                        (list 'let* (vec (mapcat identity (:bindings expanded)))
                              (:elements expanded))))
          trace (atom [])
          draw (fn [id] (swap! trace conj id) (if (= id :first) 3.0 7.0))]
      (is (= (if (= mode :value+grad)
               ((rev/value+grad #'argument-effect-loss) 3.0 7.0)
               ((rev/grad #'argument-effect-loss) 3.0 7.0))
             (f draw)))
      (is (= [:first :unused] @trace))
      (reset! trace [])
      (let [failure (ex-info "argument failed" {:argument :unused})]
        (is (identical? failure
                        (try (f (fn [id]
                                  (swap! trace conj id)
                                  (if (= id :unused) (throw failure) 3.0)))
                             nil (catch Throwable error error))))
        (is (= [:first :unused] @trace)))
      (reset! trace [])
      (let [failure (ex-info "first argument failed" {:argument :first})]
        (is (identical? failure
                        (try (f (fn [id] (swap! trace conj id) (throw failure)))
                             nil (catch Throwable error error))))
        (is (= [:first] @trace)))))
  (is (thrown-with-msg?
       clojure.lang.ExceptionInfo #"Arity mismatch"
       (ad-inline/inline-value+grad-call
        {:var-sym 'raster.ad.inline-test/argument-effect-loss
         :args '[x] :mode :value+grad})))
  (let [expanded (ad-inline/inline-value+grad-call
                  {:var-sym 'raster.ad.inline-test/option-one-loss
                   :args '[(clojure.core/float (draw))] :mode :value+grad})
        [argument expression] (first (:bindings expanded))]
    (is (= '(clojure.core/float (draw)) expression))
    (is (= 'float (:raster.type/tag (meta argument)))
        "the Double formal must not widen the lifted Float producer")))

(deftm option-overloaded-loss [x :- Float n :- Long] :- Float
  (raster.numeric/* x x))

(deftm option-overloaded-loss [x :- Double n :- Long] :- Double
  (raster.numeric/* x x))

(deftest optionless-ad-retains-concrete-overload-types-and-gradient-slots
  (doseq [[tag argument] [['float (float 2.0)] ['double 2.0]]]
    (let [callee 'raster.ad.inline-test/option-overloaded-loss
          resolved (#'ad-inline/resolve-deftm-for-ad callee [tag 'long])
          result (ad-inline/inline-value+grad-call
                  {:var-sym callee :args '[x n] :mode :value+grad}
                  :param-env {'x tag 'n 'long})
          f (eval (list 'fn '[x n]
                        (list 'let* (vec (mapcat identity (:bindings result)))
                              (:elements result))))
          actual (f argument (long 3))]
      (is (= ((rev/value+grad (:var resolved)) argument (long 3)) actual))
      (is (= [4.0 4.0 nil] actual))
      ;; The primal aliases a typed retained expression; its result reference need not
      ;; duplicate binder evidence. Gradient binders already carry the tangent tag.
      (is (= tag (:raster.type/tag
                  (meta (get (into {} (:bindings result)) (:loss-sym result))))))
      (is (= tag (:raster.type/tag (meta (first (:grad-syms result))))))
      (is (nil? (second (:grad-syms result)))))))

(deftm option-one-grad [x :- Double] :- Double
  ((raster.ad.reverse/grad
     (var raster.ad.inline-test/option-one-loss) :wrt [0]) x))

(deftm option-one-grad-bound [x :- Double] :- Double
  (let [gradient (raster.ad.reverse/grad
                  (var raster.ad.inline-test/option-one-loss) :wrt [0])]
    (gradient x)))

(deftest static-ad-options-use-the-public-gradient-body
  (doseq [source
          ['(let* [vg ((raster.ad.reverse/value+grad
                         (var raster.ad.inline-test/option-loss)
                         :wrt [0]) x y)] vg)
           '(let* [gradient (raster.ad.reverse/value+grad
                             (var raster.ad.inline-test/option-loss)
                             :mode :reverse :wrt [0])
                   vg (gradient x y)] vg)]]
    (let [expanded (inline/inline-deftm-calls source)
          f (eval (list 'fn '[x y] expanded))]
      (is (= [10.0 7.0 nil] (f 2.0 3.0)))
      (is (= ((rev/value+grad #'option-loss :wrt [0]) 2.0 3.0) (f 2.0 3.0)))))
  (let [source '(let* [gradient ((raster.ad.reverse/grad
                                  (var raster.ad.inline-test/option-loss)
                                  :wrt [0]) x y)] gradient)
        expanded (inline/inline-deftm-calls source)
        f (eval (list 'fn '[x y] expanded))]
    (is (= [7.0 nil] (f 2.0 3.0))))
  (doseq [source ['(let* [g ((raster.ad.reverse/grad
                             (var raster.ad.inline-test/option-one-loss)
                             :wrt [0]) x)] g)
                  '(let* [gradient (raster.ad.reverse/grad
                                    (var raster.ad.inline-test/option-one-loss)
                                    :wrt [0])
                          g (gradient x)] g)]]
    (let [expanded (inline/inline-deftm-calls source)
          f (eval (list 'fn '[x] expanded))]
      (is (= ((rev/grad #'option-one-loss :wrt [0]) 2.0) (f 2.0)))
      (is (= 4.0 (f 2.0)))))
  (let [source '(let* [vg ((raster.ad.reverse/value+grad
                            (var raster.ad.inline-test/option-loss)
                            :wrt []) x y)] vg)
        expanded (inline/inline-deftm-calls source)
        f (eval (list 'fn '[x y] expanded))]
    (is (= [10.0 nil nil] (f 2.0 3.0))))
  (doseq [wrt [[-1] [2] [0 0]]]
    (is (thrown? clojure.lang.ExceptionInfo
                 (ad-inline/inline-value+grad-call
                    {:var-sym 'raster.ad.inline-test/option-loss
                     :args '[x y] :mode :value+grad :options [:wrt wrt]}))))
  (is (thrown-with-msg? clojure.lang.ExceptionInfo #"literal :wrt"
                        (#'ad-inline/value+grad-call?
                         '((raster.ad.reverse/value+grad (var example/loss) :wrt runtime-ports)
                           x y)))))

(deftest compiled-single-parameter-grad-preserves-the-public-scalar-result
  (doseq [source [#'option-one-grad #'option-one-grad-bound]]
    (let [f (pipeline/compile-aot source)]
      (is (= 4.0 (f 2.0)))
      (is (= -6.0 (f -3.0))))))

;; Monomorphic callee taking THREE args (mirrors the concrete-float finetune.train/gblock,
;; which takes 38 and was called with 37).
(deftm arity-callee
  [a :- (Array double) n :- Long s :- Double] :- Double
  (raster.par/reduce acc 0.0 i n
                     (raster.numeric/+ acc (raster.numeric/* (raster.arrays/aget a i) s))))

;; The STALE caller: arity-callee takes (a n s); this passes only (a n).
;; deftm walking is lazy, so the bad call is only reached when value+grad forces the
;; AD-prep inline — exactly where the finetune chain died.
(deftm arity-caller-stale
  [a :- (Array double) n :- Long] :- Double
  (raster.ad.inline-test/arity-callee a n))

;; The correct caller — the guard must not over-fire.
(deftm arity-caller-good
  [a :- (Array double) n :- Long s :- Double] :- Double
  (raster.ad.inline-test/arity-callee a n s))

(deftest wrong-arity-deftm-call-fails-loud-in-ad-inline
  (testing "value+grad over a stale (wrong-arity) deftm call names the callee and both arities"
    (let [t (try (let [vg (rev/value+grad #'arity-caller-stale)]
                   ;; if grad-body construction is deferred, force it with a call
                   (vg (double-array [1.0 2.0]) 2)
                   nil)
                 (catch Throwable e e))]
      (is (some? t) "a wrong-arity deftm call must throw, not silently mis-inline")
      (is (not (instance? IndexOutOfBoundsException t))
          "must not surface as a bare IndexOutOfBoundsException from PersistentVector")
      (is (instance? clojure.lang.ExceptionInfo t)
          (str "must be a NAMED ex-info, got: " (some-> t class str)))
      (when (instance? clojure.lang.ExceptionInfo t)
        (let [d (ex-data t)]
          (is (= 'raster.ad.inline-test/arity-callee (:callee d))
              "names the callee")
          (is (= 3 (:expected-arity d)) "reports the callee's declared arity")
          (is (= 2 (:actual-arity d)) "reports the call's actual arity")
          (is (re-find #"Arity mismatch" (ex-message t))
              (str "message must say what is wrong, got: " (ex-message t))))))))

(deftest correct-arity-call-still-inlines-and-differentiates
  (testing "the guard must not over-fire: a well-formed call differentiates through the inline"
    (let [a (double-array [1.0 2.0])
          [v da] ((rev/value+grad #'arity-caller-good) a 2 3.0)]
      ;; L = s * sum(a) = 3 * (1+2) = 9 ; dL/da_i = s = 3
      (is (= 9.0 (double v)))
      (is (= [3.0 3.0] (vec da))))))
