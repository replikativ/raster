(ns raster.compiler.passes.parallel.contract-lower-test
  "W1 step 2a: par/contract FORM → segmented SegRed (IR structure, device-free)."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.passes.parallel.contract-lower :as cl]
            [raster.compiler.ir.contraction-facts :as facts]
            [raster.compiler.ir.reduction :as reduction]
            [raster.compiler.ir.segop :as segop]))

(deftest semantic-projection-preserves-the-canonical-product-reduction
  (let [facts (facts/from-components
               {:out 'C :free-axes '[[i mn]] :contract-axes '[[s splits]] :dtype :float
                :body '(aget partials (+ (* s mn) i))})
        operation (cl/contraction-facts->segred facts :id :combine)]
    (is (nil? (:form facts)))
    (is (= :combine (:id operation)))
    (is (= :float (:dtype operation)))
    (is (identical? (:reduction facts) (:reduction operation)))
    (is (= #{'partials} (:inputs operation)))
    (is (= #{'C} (:outputs operation)))
    (is (= #{'mn 'splits} (:scalars operation)))
    (is (= [{:name 'i :bound 'mn} {:name 's :bound 'splits}]
           (get-in operation [:space :dims])))))

(deftest compiler-owned-flat-identities-preserve-scope
  (let [f (facts/from-components
           {:out 'C :free-axes '[[i mn]] :contract-axes '[[s splits]] :dtype :float
            :body '(let [local 1.0] (+ local (aget partials (+ (* s mn) i))))})
        project #(cl/contraction-facts->segred f :id :combine :flat-idx %)]
    (is (= (project 'stage_tid) (project 'stage_tid)))
    (is (= 'stage_tid (get-in (project 'stage_tid) [:space :flat-idx])))
    (is (not= (get-in (cl/contraction-facts->segred f) [:space :flat-idx])
              (get-in (cl/contraction-facts->segred f) [:space :flat-idx])))
    (doseq [invalid ['i 'mn 's 'splits 'C 'partials 'local
                     (first (reduction/accumulators (:reduction f)))
                     42 false 'qualified/tid]]
      (is (= :seg-space-local-identity
             (try (project invalid) nil
                  (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))))))

(deftest contract-form-to-segred-nn
  (testing "matmul :nn form → segmented SegRed with free segments + reduced contract axis"
    (let [form '(raster.par/contract C [[i m] [j n]] [[l k]]
                                     (* (aget A (+ (* i k) l)) (aget B (+ (* l n) j))))
          sr (cl/contract-form->segred form :id 5)]
      (is (instance? raster.compiler.ir.segop.SegRed sr))
      (testing "space: free axes are OUTER segment dims, contract axis is INNERMOST reduced"
        (is (= 3 (count (segop/seg-space-dims (:space sr)))))
        (is (= [{:name 'i :bound 'm} {:name 'j :bound 'n}]
               (segop/seg-space-segment-dims (:space sr))))
        (is (= {:name 'l :bound 'k} (segop/seg-space-reduced-dim (:space sr))))
        (is (= '(* m n) (segop/seg-space-num-segments-expr (:space sr)))))
      (testing "reduce-op: init 0.0, combine +, product in the element slot; map-lambda nil"
        (is (= 0.0 (:init (segop/scalar-reduce-op sr))))
        (is (= 'clojure.core/+ (first (:lambda (segop/scalar-reduce-op sr)))))
        ;; combine is (+ acc <product>) — the product is the last operand
        (is (= '(* (aget A (+ (* i k) l)) (aget B (+ (* l n) j)))
               (last (:lambda (segop/scalar-reduce-op sr)))))
        (is (nil? (:lambda sr))))
      (testing "inputs {A B}, output {C}, scalars = the dim bounds (not index vars/arrays)"
        (is (= '#{A B} (:inputs sr)))
        (is (= '#{C} (:outputs sr)))
        (is (= '#{m n k} (:scalars sr)))
        (is (not (contains? (:scalars sr) 'i)))
        (is (not (contains? (:scalars sr) 'C))))
      (is (= :segmented (:phase sr)))
      (is (= 5 (:id sr))))))

(deftest contract-form-single-free-axis
  (testing "matvec: 1 free axis → 1 segment dim + reduced dim, no phantom segments"
    (let [form '(raster.par/contract y [[i m]] [[l k]]
                                     (* (aget A (+ (* i k) l)) (aget x l)))
          sr (cl/contract-form->segred form)]
      (is (= 2 (count (segop/seg-space-dims (:space sr)))))
      (is (= [{:name 'i :bound 'm}] (segop/seg-space-segment-dims (:space sr))))
      (is (= {:name 'l :bound 'k} (segop/seg-space-reduced-dim (:space sr))))
      (is (= 'm (segop/seg-space-num-segments-expr (:space sr))))
      (is (= '#{A x} (:inputs sr)))
      (is (= '#{y} (:outputs sr))))))

(deftest contract-form-custom-init-combine
  (testing "the exact typed identity and combine flow into the certified max-plus reduction"
    (let [form '(raster.par/contract C [[i m] [j n]] [[l k]]
                                     (+ (aget A (+ (* i k) l)) (aget B (+ (* l n) j)))
                                     :init Double/NEGATIVE_INFINITY :combine max)
          sr (cl/contract-form->segred form)]
      (is (= 'Double/NEGATIVE_INFINITY (:init (segop/scalar-reduce-op sr))))
      (is (= 'max (first (:lambda (segop/scalar-reduce-op sr))))))))

(deftest contract-form-three-free-axes
  (testing "batched matmul: 3 free axes → 3 segment dims, num-segments = product"
    (let [form '(raster.par/contract C [[b btch] [i m] [j n]] [[l k]]
                                     (* (aget A x) (aget B y)))
          sr (cl/contract-form->segred form)]
      (is (= 4 (count (segop/seg-space-dims (:space sr)))))
      (is (= 3 (count (segop/seg-space-segment-dims (:space sr)))))
      (is (= {:name 'l :bound 'k} (segop/seg-space-reduced-dim (:space sr))))
      (is (= '(* (* btch m) n) (segop/seg-space-num-segments-expr (:space sr))))
      (is (= '#{btch m n k x y} (:scalars sr))
          "free body coordinates are semantic scalar operands, not implicit globals"))))

(deftest contraction-body-uniform-scalars-survive-schedule-projection
  (let [form '(raster.par/contract C [[i m] [j n]] [[l k]]
                                   (* (double scale)
                                      (* (aget A (+ (* i k) l))
                                         (aget B (+ (* l n) j)))))
        operation (cl/contract-form->segred form :dtype :float)]
    (is (= '#{m n k scale} (:scalars operation)))))
