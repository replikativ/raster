(ns raster.compiler.passes.scalar.soa-lower-test
  "Value-type SoA scalar replacement: structural checks of the shared lowering.
   End-to-end WASM execution lives in the root soa-lower-wasm-test."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.core :refer [deftm defvalue]]
            [raster.numeric]
            [raster.arrays]
            [raster.compiler.core.inference :as inference]
            [raster.compiler.passes.scalar.soa-lower :as sl]))

(defvalue Cplx [re :- Double, im :- Double])

(defvalue ArrayBundle [positions :- (Array float), labels :- (Array int)])

(deftest value-factories-retain-their-result-tag
  (is (= 'Cplx (:raster.core/return-tag (meta #'->Cplx))))
  (is (= 'Cplx
         (inference/infer-arg-tag
          '(raster.compiler.passes.scalar.soa-lower-test/->Cplx a b)
          {'a 'double 'b 'double}))))

(deftest local-constructor-projection-is-escape-aware
  (let [projected '(let* [a 1.0 b 2.0 p (->Cplx a b)]
                     (clojure.core/+ (.re p) (.im p)))
        escaping '(let* [a 1.0 b 2.0 p (->Cplx a b)] p)
        pure-casts '(let* [p (->Cplx (clojure.core/double a)
                                      (clojure.core/double b))]
                      (clojure.core/+ (.re p) (.im p)))
        shadowed '(let* [a 1.0 p (->Cplx a a)]
                    (let* [p 3.0] (clojure.core/+ p 1.0)))
        quoted '(let* [a 1.0 p (->Cplx a a)]
                  (clojure.core/list (.re p) (quote p)))
        nested-fn '(let* [a 1.0 p (->Cplx a a)]
                     (fn* [p] (clojure.core/+ p 1.0)))]
    (let [source-ns (the-ns 'raster.compiler.passes.scalar.soa-lower-test)
          project #(sl/lower-local-constructors % {:source-ns source-ns})]
      (binding [*ns* source-ns]
        (is (= (eval projected) (eval (project projected))))
        (is (= (eval shadowed) (eval (project shadowed))))
        (is (= (eval quoted) (eval (project quoted))))
        (is (= 3.0 (eval (list 'let* '[a 1.0 b 2.0] (project pure-casts))))))
      (is (= escaping (project escaping)))
      (is (= nested-fn (project nested-fn))))))

(deftest soa-lower-eliminates-value-type-ops
  (testing "expand-params turns one SoA param into per-field array params"
    (let [specs [{:sym 'as :tag 'CplxSoA} {:sym 'n :tag 'long}]
          env (sl/soa-param-env specs)
          expanded (sl/expand-params specs env)]
      (is (= '[as_re as_im n] (mapv :sym expanded)))
      (is (= '[doubles doubles long] (mapv :tag expanded)))
      (is (= {'as_re {:binding 'as :field :re}
              'as_im {:binding 'as :field :im}}
             (sl/buffer-projections env))))))

(deftest array-bundle-lowering-uses-the-same-physical-product-boundary
  (let [specs [{:sym 'state :tag 'ArrayBundle} {:sym 'n :tag 'long}]
        env (sl/soa-param-env specs)
        lowered (sl/soa-lower
                 '(let* [p (.positions state) l (.labels state)]
                    (clojure.core/aset p 0 (float (clojure.core/aget l 0))))
                 specs)]
    (is (= '[state_positions state_labels n] (mapv :sym (:params lowered))))
    (is (= '[floats ints long] (mapv :tag (:params lowered))))
    (is (= {'state_positions {:binding 'state :field :positions}
            'state_labels {:binding 'state :field :labels}}
           (sl/buffer-projections env)))
    (is (= '(let* [p state_positions l state_labels]
              (clojure.core/aset p 0 (float (clojure.core/aget l 0))))
           (:body lowered)))))

