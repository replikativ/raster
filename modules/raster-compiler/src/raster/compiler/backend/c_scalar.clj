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

(defn element
  "An lvalue for a plain buffer or a decoded load for a read-only port.
  Offsets are linear element indices, including after transposition."
  [{:keys [float-from-bits]} {:keys [storage kind c-name]} offset]
  (cond
    (= :scalar kind) c-name
    (nil? storage) (str c-name "[" (or offset 0) "]")
    (not (and (= :input kind) float-from-bits))
    (throw (ex-info "No encoded read on this target" {:declined :input-storage :storage storage}))
    :else
    (let [i (str "(" (or offset 0) ")")
          octet #(str "((unsigned int)" c-name "[" % "])")
          bits (fn [base n shift]
                 (float-from-bits
                  (str/join " | " (for [j (range n)]
                                    (str "(" (octet (str base " + " j)) " << " (+ shift (* 8 j)) ")")))))]
      (case (:kind storage)
        :bf16 (bits (str i " * 2L") 2 16)
        :scaled-int8
        (let [n (:block storage)
              start (str "(" i " / " n "L) * " (+ n 4) "L")
              code (octet (str start " + 4 + " i " % " n "L"))]
          (str "(" (bits start 4 0) " * (float)((int)(" code " ^ 128u) - 128))"))))))
