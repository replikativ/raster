(ns raster.compiler.frontend-failure-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.typed-program :as typed-program]
            [raster.compiler.core.walker :as walker]
            [raster.compiler.specialization :as spec]
            [raster.core :as core]
            [raster.numeric]))

(defn- caught [f]
  (try (f) nil (catch Throwable error error)))

(defn- source [raw?]
  (with-meta (fn [])
    (cond-> {:raster.core/deftm-params '[x] :raster.core/deftm-tags '[double]
             :raster.core/deftm-walked-body [:stale]}
      raw? (assoc :raster.core/deftm-source-body '[x]))))

(deftest available-source-never-falls-back-after-a-walker-failure
  (doseq [marker [(ex-info "fatal" {:reason :raster/fatal})
                  (ex-info "bug" {:reason :raster/bug})
                  (NullPointerException. "walker implementation")
                  (ex-info "missing type" {:reason :missing-type})
                  (AssertionError. "walker invariant")]]
    (with-redefs [spec/resolve-deftm-var (fn [f & _] f)
                  walker/walk-body (fn [& _] (throw marker))]
      (is (identical? marker (caught #(spec/get-walked-body (source true))))))))

(deftest source-less-legacy-body-remains-a-separate-admission
  (with-redefs [spec/resolve-deftm-var (fn [f & _] f)
                walker/walk-body (fn [& _] (throw (AssertionError. "source-less body must not walk")))]
    (is (= [:stale] (spec/get-walked-body (source false))))))

(deftest compilation-walks-the-checked-source-with-its-types
  (let [walks (atom [])]
    (with-redefs [walker/walk-body (fn [form opts] (swap! walks conj [form opts]) form)]
      (let [body '[(let [y (raster.numeric/* 0.5 x)] y)]
            [form] (spec/walk-body-with-tc body '[x] '[float] '[Float] *ns* 'float)
            [name init] (second form)
            [[walked {:keys [bindings]}]] @walks]
        (is (= 1 (count @walks)))
        (is (= 'let* (first form)))
        (is (= (float 0.5) (second init)) "the literal has the carrier of x")
        (is (identical? form walked))
        (is (= 'float (:tag (get bindings (:raster.type/binding (meta name))))))))))

(deftest a-failure-of-the-checker-escapes-every-compiler-entry
  (doseq [marker [(ex-info "fatal" {:reason :raster/fatal})
                  (ex-info "bug" {:reason :raster/bug})
                  (AssertionError. "checker invariant")]]
    (with-redefs [spec/resolve-deftm-var (fn [f & _] f)
                  typed-program/check-program (fn [_] (throw marker))
                  walker/walk-body (fn [& _] (throw (Exception. "walked without a check")))]
      (is (identical? marker (caught #(spec/get-walked-body (source true)))))
      (is (identical? marker (caught #(core/jit-walk-with-tc '[x] '[x] '[double] '[Double] *ns* nil)))))))
