(ns raster.compiler.backend.jvm.invocation
  "Lower resolved Raster interfaces. The receiver is an operand, evaluated
   and checked before the arguments. Its identity survives nested calls."
  (:require [raster.compiler.backend.jvm.carrier :as carrier])
  (:import [java.lang.classfile CodeBuilder]
           [java.lang.constant ClassDesc MethodTypeDesc MethodHandleDesc DirectMethodHandleDesc$Kind]
           [java.lang.reflect Method]))

(defn- desc [^Class cls] (ClassDesc/ofDescriptor (.descriptorString cls)))

(defn plan [^Class iface arity mode ret-tag preserve?]
  (let [matches (filter #(and (= "invk" (.getName ^Method %))
                              (= arity (.getParameterCount ^Method %))) (.getMethods iface))
        ^Method method (first matches)]
    (when-not (and (.isInterface iface) method (not (next matches)))
      (throw (ex-info "Expected one typed invocation method" {:interface iface :arity arity})))
    (let [params (vec (.getParameterTypes method))
          result (.getReturnType method)
          global? (= :global-typed-interface mode)
          ;; Legacy primitive slots require MethodHandle.asType semantics.
          ;; A consumer of an Object result instead owns its Number conversion.
          adapted (when (and global? (not preserve?) (= result Object))
                    (case ret-tag
                      (double Double) Double/TYPE
                      (long Long) Long/TYPE
                      (int Integer) Integer/TYPE
                      (float Float) Float/TYPE
                      (boolean Boolean) Boolean/TYPE
                      (void Void) Void/TYPE
                      nil))]
      {:method method :mode mode :interface (desc iface) :parameters params
       :descriptor (MethodTypeDesc/of (desc result) (into-array ClassDesc (map desc params)))
       :adapted adapted :return-carrier (or adapted result)
       :stack (carrier/class-type->stack (or adapted result))})))

(defn emit!
  "The typed and erased branches each own evaluation of their operands.
   Exactly one branch executes. Reject a bad global receiver before operands,
   but let a null receiver trap at the actual invocation."
  [^CodeBuilder code {:keys [mode interface descriptor parameters adapted stack]}
   receiver! argument! boxed-call! unbox!]
  (let [guard? (= mode :guarded-local-typed-interface)
        fast (when guard? (.newLabel code))
        done (when guard? (.newLabel code))]
    (when adapted
      ;; An unbound handle keeps the JVM's return adapter without binding
      ;; or relinking any live Var. The first parameter is the saved receiver.
      (.ldc code (MethodHandleDesc/ofMethod DirectMethodHandleDesc$Kind/INTERFACE_VIRTUAL
                                            interface "invk" descriptor)))
    (receiver!)
    (when guard?
      (.dup code)
      (.instanceOf code interface)
      (.ifne code fast)
      (boxed-call!)
      (case stack :ref nil :void (.pop code) (unbox! stack))
      (.goto_ code done)
      (.labelBinding code fast))
    (when-not (= mode :local-typed-interface) (.checkcast code interface))
    (doseq [[i param] (map-indexed vector parameters)] (argument! i param))
    (if adapted
      (.invokevirtual code (desc java.lang.invoke.MethodHandle) "invoke"
                      (MethodTypeDesc/of (desc adapted)
                                         (into-array ClassDesc (cons interface (map desc parameters)))))
      (.invokeinterface code interface "invk" descriptor))
    (when guard? (.labelBinding code done))
    stack))
