(ns descriptor-probe
  "Compare the checked JVM call with Clojure's independently emitted bytecode.
  Diagnostic only. The fixtures are closed, trusted expressions."
  (:require [raster.core]
            [raster.compiler.core.inference :as inf]
            [raster.compiler.core.types :as types]
            [clojure.java.io :as io])
  (:import [clojure.asm ClassReader ClassVisitor MethodVisitor Opcodes Type]
           [java.nio.file Files]))

(defn emitted [params body]
  (let [dir (.toFile (Files/createTempDirectory "raster-abi" (make-array java.nio.file.attribute.FileAttribute 0)))
        calls (atom [])
        visitor (proxy [ClassVisitor] [Opcodes/ASM5]
                  (visitMethod [access method-name descriptor signature exceptions]
                    (when (not= method-name "<clinit>")
                      (proxy [MethodVisitor] [Opcodes/ASM5]
                        (visitMethodInsn [opcode owner method desc iface]
                          (when (and (= opcode Opcodes/INVOKESTATIC)
                                     (= owner "java/lang/Math"))
                            (swap! calls conj [method desc])))))))]
    (try
      (binding [*compile-path* (.getPath dir) *compile-files* true]
        (eval (list 'fn params body)))
      (doseq [file (file-seq dir) :when (.endsWith (.getName file) ".class")]
        (.accept (ClassReader. (Files/readAllBytes (.toPath file))) visitor 0))
      @calls
      (finally (doseq [f (reverse (file-seq dir))] (io/delete-file f))))))

(defn descriptor [n]
  (when (and (= :static-call (:op n)) (:validated? n) (= Math (:class n)))
    [(name (:method n))
     (Type/getMethodDescriptor (Type/getType ^Class (:o-tag n))
                               (into-array Type (map #(Type/getType ^Class (:tag %)) (:args n))))]))

(doseq [[ann body] '[[Double (Math/round x)] [Long (Math/abs x)]
                      [Double (Math/abs x)] [Double (Math/sin x)]
                      [Long (Math/abs (inc x))] [Long (Math/abs (Math/abs x))]
                      [Long (Math/sqrt x)] [Long (Math/sqrt (double x))]
                      [Long (Math/max x 7)] [Double (Math/max x 7.0)]]]
  (let [params (types/build-prim-hinted-params '[x] [ann])
        actual (emitted params body)
        r (inf/check-method-form 'probe '[x] [ann] [body] *ns*)
        n (get-in r [:checked-ast :methods 0 :body :ret])
        checked (descriptor n)
        accepted (and (nil? (:ex r)) (empty? (:type-errors r)) checked)]
    (prn ann body :emitted actual :checked checked :errors (count (:type-errors r)))
    (assert (seq actual))
    (assert (= checked (last actual)))
    (assert (= (boolean accepted) (not= body '(Math/sqrt x))))))
(shutdown-agents)
