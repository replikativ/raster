(ns raster.compiler.ir.scalar-dialects-test
  (:require [clojure.test :refer [deftest is testing]]
            [pattern.nanopass.dialect :as nanopass]
            [raster.compiler.ir.scalar-dialects :as dialects]))

(deftest valid-walked-test
  (testing "walked forms are recognized"
    (is (dialects/valid-walked?
         '(let* [a (* x y)
                 b (+ a 1.0)]
                b)))
    (is (dialects/valid-walked? '(let* [] x)))
    (is (dialects/valid-walked?
         '(let* [i (double x)] i))))
  (testing "terminals are valid walked expressions"
    ;; Numbers, symbols, strings are valid terminals in the Walked dialect
    (is (dialects/valid-walked? 42))
    (is (dialects/valid-walked? 'x))))

(deftest walked-binding-validation-short-circuits-the-formal-grammar
  (testing "the already-authoritative structural fallback does not traverse a large program"
    (with-redefs [nanopass/valid? (fn [& _]
                                    (throw (ex-info "formal grammar was invoked" {})))]
      (is (dialects/valid-walked?
           '(let* [a (* x y)
                   b (+ a 1.0)]
              b)))))
  (testing "non-binding expressions retain formal dialect validation"
    (let [calls (atom [])]
      (with-redefs [nanopass/valid? (fn [dialect value]
                                      (swap! calls conj [dialect value])
                                      true)]
        (is (dialects/valid-walked? 42))
        (is (= [[dialects/Walked 42]] @calls))))))

(deftest valid-flattened-test
  (testing "valid flattened forms"
    (is (dialects/valid-flattened?
         '(let* [a (* x y)] a)))
    (is (dialects/valid-flattened?
         '(let* [a (* x y)
                 b (+ a 1.0)]
                [b a]))))
  (testing "non-flattened rejected"
    (is (not (dialects/valid-flattened? '(+ x y))))
    (is (not (dialects/valid-flattened? '[x y])))))

(deftest valid-rewalked-test
  (testing "rewalked forms reject raw scalar calls in walkable bindings"
    (is (not (dialects/valid-rewalked?
              '(let* [a (raster.numeric/+ x y)] a))))
    (let [result (dialects/validate-rewalked
                  '(let* [a (raster.numeric/+ x y)] a))]
      (is (= :pe-rewalked (:fail result)))
      (is (= '(raster.numeric/+ x y) (get-in result [:details :offending])))))
  (testing "rewalked forms allow effect bindings to stay direct"
    (is (dialects/valid-rewalked?
         '(let* [a (.invk _plus__m_double_double-impl x y)
                 _effect (println a)]
                a)))))

(deftest valid-ad-transformed-test
  (testing "let*-wrapped AD output"
    (is (dialects/valid-ad-transformed?
         '(let* [r (* x y)]
                [r (fn* [dy] [dy dy])]))))
  (testing "raw 2-vector AD output is no longer canonical at this stage"
    (is (not (dialects/valid-ad-transformed?
              '[x (fn* [dy] [dy])])))
    (is (= :ad-transformed
           (:fail (dialects/validate-ad-transformed '[x (fn* [dy] [dy])])))))
  (testing "non-AD forms rejected"
    (is (not (dialects/valid-ad-transformed? '(+ x y))))
    (is (not (dialects/valid-ad-transformed? '[x y z])))))

(deftest validate-walked-test
  (testing "valid-walked? accepts walked forms"
    (is (dialects/valid-walked?
         '(let* [a (* x y)] a))))
  (testing "valid-walked? accepts terminals"
    (is (dialects/valid-walked? 42)))
  (testing "validate-walked returns map for structurally invalid"
    (let [result (dialects/validate-walked {:not "an expr"})]
      (is (map? result))
      (is (= :walked (:fail result)))))
  (testing "valid-let*? rejects non-let forms"
    (is (not (dialects/valid-let*? 42)))
    (is (not (dialects/valid-let*? '(+ x y))))
    (is (dialects/valid-let*? '(let* [a 1] a)))))
