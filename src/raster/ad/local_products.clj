(ns raster.ad.local-products
  "Projection of an approved optional cotangent sum onto checked addition, as the
   accumulation projection of the scalar local-products pass.

   An approved scalar sum projects to addition only with independent present,
   homogeneous producer carriers and the existing checked scalar lowerer, whose
   result facts this namespace contributes to the pass. An approved array sum
   projects with normal-return array carriers."
  (:require [raster.ad.accumulation :as accumulation]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.passes.parallel.scalar-expression-body :as scalar-body]
            [raster.compiler.passes.scalar.local-products :as local-products]
            [raster.compiler.passes.scalar.normal-return :as normal-return]))

(defn- checked-result-fact
  "Normal-return fact of a checked primitive result: never nil, of the checked type."
  [scope init]
  (or (when-let [proof (and (seq? init)
                            (descriptor/scalar-op? (descriptor/semantic-op init))
                            (scalar-body/checked-primitive-result
                             init (into {} (keep (fn [argument]
                                                   (when-let [type (:producer-scalar-type (get scope argument))]
                                                     [argument type])))
                                        (descriptor/call-args init))))]
        {:present? true :scalar-type (:type proof)})
      (when-let [proof (scalar-body/checked-selected-primitive-result init)]
        {:present? true :scalar-type (:type proof)})))

(defn- project-scalar-accumulation [env expression]
  (when (accumulation/approved-call? expression)
    (let [arguments (:arguments (descriptor/call-description expression))
          facts (mapv (fn [argument]
                        (let [known (local-products/binding-fact env (gensym "sum_operand__") argument)
                              dt (:producer-scalar-type known)]
                          (when (and dt (= dt (:scalar-type known))
                                     (or (:present? known)
                                         (and (contains? known :literal) (some? (:literal known)))))
                            {:present? true :dtype dt}))) arguments)]
      (accumulation/project-checked-addition
       expression facts
       (fn [addition dt]
         ;; Validate the selected operation using independently established
         ;; producer widths. Proxies are proof inputs, not emitted temporaries:
         ;; original operands and their evaluation order remain unchanged.
         (let [ports [(gensym "sum_left__") (gensym "sum_right__")]
               probe (with-meta (apply list (first addition) ports) (meta addition))
               proof (scalar-body/checked-primitive-result probe (zipmap ports (repeat dt)))]
           (= dt (:type proof))))))))

(defn- project-array-accumulation [env expression]
  (when (accumulation/approved-call? expression)
    (let [facts (mapv #(normal-return/result-fact % env)
                      (:arguments (descriptor/call-description expression)))]
      (accumulation/project-checked-array-addition
       expression facts
       (fn [addition tag]
         (= {:presence :present :array-tag tag}
            (normal-return/result-fact addition env)))))))

(local-products/register-accumulation-projection!
 {:facts checked-result-fact
  :project (fn [env expression]
             (or (project-scalar-accumulation env expression)
                 (project-array-accumulation env expression)))})
