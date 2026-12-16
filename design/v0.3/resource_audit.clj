(ns resource-audit
  "Run in a fresh JVM. Registers only the two probe operations. Evaluate
   trusted fixtures before and after the inherited let-level reuse pass."
  (:require [raster.compiler.core.op-descriptor :as op]
            [raster.compiler.passes.scalar.buffer-fuse :as fusion]))

(defn fresh [] (long-array [7]))
(defn advance! [^longs x ^longs out]
  (aset out 0 (inc (aget x 0)))
  out)
(defn advance [x] (advance! x (long-array 1)))
(def captured (atom nil))
(defn stash [x] (reset! captured x))

(op/register-buffer-semantics! 'resource-audit/fresh {:allocates? true})
(op/register-buffer-semantics! 'resource-audit/advance
  {:allocates? true :in-place-arg 0
   :alloc-form (fn [_ _] '(long-array 1))
   :rewrite-fn (fn [[x] out] (list 'resource-audit/advance! x out))})

(def cases
  '{:dead (let* [x (resource-audit/fresh) y (resource-audit/advance x)] [nil y])
    :vector (let* [x (resource-audit/fresh) y (resource-audit/advance x)] [x y])
    :map (let* [x (resource-audit/fresh) y (resource-audit/advance x)] {:old x :new y})
    :branch (let* [x (resource-audit/fresh) a (if flag x nil)
                   y (resource-audit/advance x)] [a y])
    :capture (let* [x (resource-audit/fresh) f (fn* [] x)
                    y (resource-audit/advance x)] [(f) y])
    :unknown (let* [x (resource-audit/fresh) _ (resource-audit/stash x)
                    y (resource-audit/advance x)] [@resource-audit/captured y])})

(defn observe [form]
  (let [run (eval (list 'fn '[flag] form))]
    (mapv (fn [flag]
            (reset! captured nil)
            (let [v (run flag)
                  [a b] (if (map? v) [(:old v) (:new v)] v)]
              [(some-> a vec) (vec b) (identical? a b)]))
          [true false])))

(let [mismatches
      (doall (for [[k source] cases
                   :let [{:keys [form stats]} (fusion/fuse-let source)
                         expected (observe source) actual (observe form)
                         _ (prn k :reuse (:fused stats) :source expected :lowered actual)]
                   :when (not= expected actual)] k))]
  (prn :mismatches mismatches)
  (shutdown-agents)
  (when (and (seq mismatches) (= ["--strict"] (vec *command-line-args*)))
    (System/exit 1)))
