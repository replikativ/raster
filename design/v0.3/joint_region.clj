(ns joint-region
  "Shared C and OpenCL emission of ordered scalar transitions."
  (:require [checked-ad :as ad] [raster.compiler.ir.ordered :as ordered]))

(defn literal [x]
  (ad/admit! (Double/isFinite x) :constant)
  (if (instance? Float x) (str (Float/toHexString x) "f") (Double/toHexString x)))

(defn choose [flag yes no] (str "((" flag ")!=0?(" yes "):(" no "))"))

(defn step!
  "Emit one simultaneous transition. Store each emission before the carry commit."
  [ctype lambda names operands store!]
  (let [ids (range (count names))
        serial (volatile! -1)
        bind (fn [expr]
               (let [v (str "tmp" (vswap! serial inc))]
                 (println (str ctype " " v "=" expr ";"))
                 v))
        ;; C emission knows two operations. Decline the rest.
        binary (fn [op [x y] _]
                 (bind (str x (case op
                                raster.numeric/+ "+" raster.numeric/* "*"
                                (throw (ex-info "No C lowering" {:declined :operation :op op})))
                            y)))]
    ;; The C lowering emits one carrier; callers refuse a mixed program.
    (let [next-values (ordered/region lambda (repeat (count operands) (keyword ctype)) operands
                                      {:apply binary :convert (fn [& _] (ad/admit! false :mixed-carrier))
                                       :select (fn [flag yes no _] (bind (choose flag yes no))) :constant literal})
          k (count ids)]
      (doseq [[row value] (map-indexed vector (drop k next-values))]
        (store! row value))
      ;; Snapshot even a bare carry reference before updating any carry.
      (doseq [i ids] (println (str ctype " next" i "=" (next-values i) ";")))
      (doseq [i ids] (println (str (names i) "=next" i ";"))))))
