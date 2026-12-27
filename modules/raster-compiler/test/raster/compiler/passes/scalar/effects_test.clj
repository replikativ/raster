(ns raster.compiler.passes.scalar.effects-test
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.passes.scalar.effects :as effects]
            [raster.compiler.core.op-descriptor :as descriptor]))

(deftest storage-contracts-deny-cse-without-body-analysis
  (doseq [contract [{:buffer-write {:mode :overwrite :buf-arg-idx 0}}
                    {:buffer-write {:mode :accumulate :buf-arg-idx 0}}
                    {:effects {:mutating? true}}
                    {:buffer {:allocates? true}}]
          expression ['(fixture/write! buffer value)
                      '(fixture/write!_m_doubles_double buffer value)
                      (with-meta '(.invk fixture/write-impl buffer value)
                        {:raster.op/original 'fixture/write!})]]
    (let [resolved (atom [])]
      (with-redefs [descriptor/resolve-op-descriptor
                    (fn [op] (swap! resolved conj op) [contract op])
                    effects/removable-expr?
                    (fn [_] (throw (ex-info "unnecessary body analysis" {})))]
        (is (false? (effects/cse-safe-expr? expression)))
        (is (= [(descriptor/semantic-op expression)] @resolved))))))

(deftest storage-contracts-never-grant-cse-permission
  (doseq [contract [nil {} {:effects {:pure? true}}
                    {:effects {:mutating? false} :buffer {:allocates? false}}]
          removable? [false true]]
    (let [analyzed (atom []) expression '(fixture/operation buffer)]
      (with-redefs [descriptor/resolve-op-descriptor (fn [_] [contract 'fixture/operation])
                    effects/removable-expr? (fn [expr] (swap! analyzed conj expr) removable?)]
        (is (= removable? (effects/cse-safe-expr? expression)))
        (is (= [expression] @analyzed))))))

(deftest lexical-and-unidentified-calls-do-not-borrow-storage-contracts
  (doseq [expression [(with-meta '(fixture/write! buffer value)
                       {:raster.op/lexical-callee true})
                     (with-meta '(.invk fixture/write-impl buffer value)
                       {:raster.op/lexical-callee true
                        :raster.op/original 'fixture/write!})
                     '(.invk fixture/write-impl buffer value)]]
    (let [analyzed (atom [])]
      (with-redefs [descriptor/resolve-op-descriptor
                    (fn [_] (throw (ex-info "no global semantic identity" {})))
                    effects/removable-expr? (fn [expr] (swap! analyzed conj expr) false)]
        (is (false? (effects/cse-safe-expr? expression)))
        (is (= [expression] @analyzed))))))

(deftest declared-storage-resolution-preserves-qualified-identity
  (let [resolve-contract descriptor/resolve-op-descriptor
        operation 'raster.nn/dense-backward-dW-into!
        contract {:buffer-write {:mode :accumulate :buf-arg-idx 2}}]
    ;; Exercise the real resolver, including its mangled-name path, without
    ;; requiring the training library or mutating its process-wide registry.
    (with-redefs [descriptor/get-op-descriptor (fn [op] (when (= op operation) contract))]
      (doseq [expression ['(raster.nn/dense-backward-dW-into! dy x out)
                          '(raster.nn/dense-backward-dW-into!_m_doubles_doubles_doubles dy x out)
                          (with-meta '(.invk generated/dw-impl dy x out)
                            {:raster.op/original operation})]]
        (with-redefs [effects/removable-expr?
                      (fn [_] (throw (ex-info "declared writer was analyzed" {})))]
          (is (false? (effects/cse-safe-expr? expression)))))
      (is (nil? (resolve-contract 'foreign/dense-backward-dW-into!_m_doubles_doubles_doubles)))
      (let [analyzed (atom 0)]
        (with-redefs [effects/removable-expr? (fn [_] (swap! analyzed inc) false)]
          (is (false? (effects/cse-safe-expr?
                       '(foreign/dense-backward-dW-into!_m_doubles_doubles_doubles dy x out))))
          (is (= 1 @analyzed)))))))

(deftest beichte-analyzes-the-semantic-operation-behind-invk
  (let [pure-call
        (with-meta
          '(.invk raster.numeric/_star__m_long_long-impl rows width)
          {:raster.op/original 'raster.numeric/*
           :raster.type/tag 'long :tag 'long})
        unknown-call '(.invk user/unknown-impl rows width)]
    (is (= {:effect :pure :flags #{}} (effects/descriptor pure-call)))
    (is (effects/removable-expr? pure-call))
    (is (not (effects/removable-expr? unknown-call))
        "an invk without certified semantic metadata remains conservative")))

(deftest allocation-purity-does-not-imply-commonable-identity
  (let [allocation
        (with-meta
          '(.invk raster.arrays/zeros-like_m_floats_long-impl exemplar n)
          {:raster.op/original 'raster.arrays/zeros-like
           :raster.type/tag 'floats :tag 'floats})]
    (is (effects/removable-expr? allocation)
        "an unused local allocation may be eliminated")
    (is (not (effects/cse-safe-expr? allocation))
        "two live allocations may not share mutable identity")))

(deftest total-conversion-evidence-does-not-invent-an-exception
  (let [int-value (with-meta 'x {:raster.type/tag 'int})
        long-value (with-meta 'x {:raster.type/tag 'long})]
    (doseq [expression [(list 'clojure.core/long int-value)
                        (list 'clojure.core/int int-value)
                        '(clojure.core/int 2147483647)]]
      (is (effects/removable-expr? expression)))
    (doseq [expression [(list 'clojure.core/int long-value)
                        '(clojure.core/int 2147483648)
                        '(clojure.core/long x)]]
      (is (contains? (:flags (effects/descriptor expression)) :checked-source-cast)))))

(deftest checked-source-casts-carry-exceptional-control
  (doseq [expression ['(clojure.core/int x)
                      '(clojure.core/byte x)
                      '(clojure.core/long x)
                      '(clojure.core/* (clojure.core/int x) 0)]]
    (is (= :pure (:effect (effects/descriptor expression)))
        "a possible throw is distinct from an external mutation or IO effect")
    (is (contains? (:flags (effects/descriptor expression)) :checked-source-cast))
    (is (not (effects/removable-expr? expression))))
  (is (not (contains? (:flags (effects/descriptor '(clojure.core/unchecked-int x)))
                      :checked-source-cast))
      "the op descriptor's explicit wrapping cast has no checked exception obligation"))

(deftest the-names-inside-a-literal-map-are-values-of-the-program
  (is (= {:effect :pure :flags #{}}
         (select-keys (effects/descriptor '(clojure.core/ex-info "size" {:lengths [a b]})) [:effect :flags]))))

(deftest a-written-throw-is-kept
  (let [expression '(if c a (throw (clojure.core/ex-info "size" {:lengths [a b]})))]
    (is (= {:effect :pure :flags #{:throws}} (select-keys (effects/descriptor expression) [:effect :flags])))
    (is (not (effects/removable-expr? expression)))))

(deftest generated-reference-conversions-retain-their-evaluation-obligation
  (let [cast '(clojure.core/double x)
        retained (with-meta cast {:raster.effect/source-reference-cast true})
        selected (with-meta '(.invk generated/cast-impl x)
                   {:raster.op/original 'clojure.core/double
                    :raster.effect/source-reference-cast true})]
    (doseq [expression [retained selected]]
      (is (contains? (:flags (effects/descriptor expression)) :source-reference-cast))
      (is (not (effects/removable-expr? expression)))
      (is (not (effects/cse-safe-expr? expression))))
    (is (not (contains? (:flags (effects/descriptor cast)) :source-reference-cast))
        "missing scoped type information alone does not declare a reference cast")))

(deftest cached-descriptors-distinguish-metadata
  ;; Descriptors are memoized. The source operation of a devirtualized call
  ;; lives in metadata, which equality ignores, so the cache must not hand one
  ;; form's descriptor to an equal form with different metadata.
  (let [form '(.invk raster.numeric/_star__m_long_long-impl rows width)
        certified (with-meta form {:raster.op/original 'raster.numeric/*
                                   :raster.type/tag 'long :tag 'long})]
    (is (= form certified))
    (is (not (effects/removable-expr? form)))
    (is (effects/removable-expr? certified))
    (is (not (effects/removable-expr? form)) "a cached certified result is not reused")))

(deftest unchecked-arithmetic-has-no-effect
  (doseq [expression '[(clojure.core/unchecked-float x) (clojure.core/unchecked-int x) (clojure.core/unchecked-add x y)
                       (clojure.core/unchecked-multiply-int x y) (clojure.core/unchecked-inc x)]]
    (is (= :pure (effects/analyze-effect expression))))
  (is (not= :pure (effects/analyze-effect '(clojure.core/unchecked-divide-int x y))) "it may divide by zero")
  (testing "the conversion of an object can fail and can give another number each time"
    (doseq [operation '[clojure.core/unchecked-int clojure.core/unchecked-inc clojure.core/unchecked-dec]
            :let [call (list operation 'x)]]
      (is (effects/removable-expr? call))
      (is (not (effects/removable-expr? (vary-meta call assoc :raster.effect/object-operand true)))))
    (let [call '(clojure.lang.RT/uncheckedIntCast x)]
      (is (effects/removable-expr? (vary-meta call assoc :raster.host/parameters '[double])))
      (is (not (effects/removable-expr? (vary-meta call assoc :raster.host/parameters '[java.lang.Object])))))))

(deftest an-integer-is-known-by-its-type-and-not-by-its-operands
  (let [tags '{i int j int n long x double number Object}
        tag #(effects/integer-tag % tags)]
    (is (= '[int long int long long]
           (mapv tag ['i 'n '(clojure.core/int n) '(clojure.core/+ i n) '(clojure.core/alength a)])))
    (is (nil? (tag '(clojure.core/* i j))) "an `int` or a `long`")
    (is (nil? (tag '(clojure.core/inc i))))
    (is (= 'long (tag (with-meta '(clojure.core/inc i) {:raster.type/tag 'long}))))
    (is (effects/stable-integer? '(clojure.core/* (clojure.core/long i) n) tags))
    (is (effects/stable-integer? '(clojure.core/long x) tags))
    (doseq [size '[(clojure.core/long number) (clojure.core/long unknown) (clojure.core/long user/n) (clojure.core/long (f n))]]
      (is (not (effects/stable-integer? size tags)) "it may be another number the next time"))))
