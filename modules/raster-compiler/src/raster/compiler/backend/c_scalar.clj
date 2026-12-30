(ns raster.compiler.backend.c-scalar
  "Shared C-family scalar expressions, with math functions and literals supplied by the dialect."
  (:require [clojure.string :as str]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(defn literal
  "The C text of a number."
  [{:keys [bits]} x]
  (let [dtype (ir/literal-dtype x)]
    (cond (= :long dtype) (if (= Long/MIN_VALUE x)
                            ;; C has no such literal: its digits are too great before the sign.
                            "(-9223372036854775807LL - 1LL)"
                            (str "(" x "LL)"))
          (not (Double/isFinite x)) (bits dtype x)
          (= :float dtype) (str "(" (Float/toHexString x) "f)")
          :else (str "(" (Double/toHexString x) ")"))))

(defn- operation
  "The C expression of an operation on C atoms."
  [{:keys [function]} op dtype args]
  (let [{:keys [key]} (scalar-op/operation op)
        {:keys [kind] c :op} (when-not (#{:min :max} key) (intrinsics/op->c-lowering op false))
        call #(str % "(" (str/join ", " args) ")")]
    (cond (#{:min :max} key) (call (intrinsics/c-floating-extremum-name key dtype))
          (= :infix kind) (str (first args) " " c " " (second args))
          (and (= :fn kind) (re-matches #"\w+" c)) (call (function op c dtype))
          (= :fn kind) (call c)
          :else (throw (ex-info "Operation without a C form" {:declined :method :op op :dtype dtype})))))

(defn writer
  "Collects lines. `:fresh` names a new local, `:bind` defines one."
  []
  (let [lines (volatile! []) n (volatile! -1)
        line (fn [& xs] (vswap! lines conj (apply str xs)) nil)
        fresh (fn [] (str "v" (vswap! n inc)))]
    {:lines lines :line line :fresh fresh
     :bind (fn [dtype x] (let [v (fresh)] (line "const " (name dtype) " " v " = " x ";") v))}))

(defn emit-region
  "Write the locals of a region over C atoms; return those of its results."
  [dialect {:keys [bind]} f dtypes args]
  (ir/region f dtypes args
             {:constant (partial literal dialect)
              :apply (fn [op args dtype] (bind dtype (operation dialect op dtype args)))
              :convert (fn [{:keys [to]} x] (bind to (str "(" (name to) ")" x)))
              :compare (fn [op [a b] _]
                         {:test (str a " " (:op (intrinsics/op->c-lowering op false)) " " b)})
              :select (fn [flag yes no dtype] (bind dtype (str (or (:test flag) (str flag " != 0")) " ? " yes " : " no)))}))
