(ns math-probe
  "Check Raster's Math extension against the actual JDK overloads."
  (:require [raster.core]
            [raster.compiler.core.inference :as inf]))
(doseq [[method t] '[[Math/round Double] [Math/abs Long] [Math/sin Double]
                      [Math/abs Double] [Math/sqrt Long] [Math/exp Double]]
        hint [false true]]
  (let [arg (if hint (with-meta 'x {:tag (case t Long 'long Double 'double)}) 'x)
        r (inf/check-method-form 'probe '[x] [t] [(list method arg)] *ns*)
        n (get-in r [:checked-ast :methods 0 :body :ret])
        c (case t Long Long/TYPE Double Double/TYPE)
        m (.getMethod Math (name method) (into-array Class [(if (= method 'Math/sqrt) Double/TYPE c)]))]
    (prn method t hint (:op n) (inf/checked-node-tag n) (:validated? n)
         :actual (.getReturnType m) :errors (count (:type-errors r)) (some-> r :type-errors first ex-message) (some-> r :ex ex-message))))
(shutdown-agents)
