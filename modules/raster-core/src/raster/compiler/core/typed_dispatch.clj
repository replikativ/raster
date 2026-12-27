(ns raster.compiler.core.typed-dispatch
  "Generates typed dispatch classes that implement IFn + all IFn__ interfaces.

  Instead of a plain Clojure fn closure, the dispatch var holds an instance
  of a dynamically generated class that implements:
    - clojure.lang.IFn (for Clojure interop, dispatch with boxing), as an AFunction
    - Every IFn__ interface from the dispatch table (typed fast path)

  This eliminates the instanceof-fails-to-slow-path problem. When a dispatch
  var is passed as a (Fn [...]) parameter, the instanceof check on the IFn__
  interface SUCCEEDS, routing to the typed .invk path. C2 profiles the
  monomorphic receiver → 1-cycle class-word guard → inlines the .invk body."
  (:require [clojure.string :as str]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.method-entry :as me])
  (:import [java.lang.classfile ClassFile ClassBuilder CodeBuilder]
           [java.lang.constant ClassDesc MethodTypeDesc]))

(def ^:private obj-cd (ClassDesc/of "java.lang" "Object"))
(def ^:private V-cd   (ClassDesc/ofDescriptor "V"))
;; AFunction, as for a Clojure fn: it is also a Comparator, for (sort < xs).
(def ^:private afn-cd (ClassDesc/of "clojure.lang" "AFunction"))
(def ^:private ifn-cd (ClassDesc/of "clojure.lang" "IFn"))
(def ^:private iseq-cd (ClassDesc/of "clojure.lang" "ISeq"))
(def ^:private iobj-cd (ClassDesc/of "clojure.lang" "IObj"))
(def ^:private imeta-cd (ClassDesc/of "clojure.lang" "IPersistentMap"))
(def ^:private receiver-cd (ClassDesc/of "java.util.concurrent.atomic" "AtomicReference"))
(def ^:private obj-array-cd (ClassDesc/ofDescriptor "[Ljava/lang/Object;"))

(defn- method-type [ret & params]
  (MethodTypeDesc/of ret (into-array ClassDesc params)))

(defmacro ^:private with-code
  "Define a public method whose body is emitted on `code`."
  [cb method-name descriptor code & body]
  `(.withMethodBody ~(with-meta cb {:tag `ClassBuilder}) ~method-name ~descriptor (int 0x0001)
                    (reify java.util.function.Consumer
                      (accept [~'_ code#]
                        (let [~(with-meta code {:tag `CodeBuilder}) code#]
                          ~@body)))))

(def ^:private class-counter (atom 0))

(defn- iface-tag->cd [iface-tag]
  (let [s (str iface-tag)
        dot (.lastIndexOf s (int \.))]
    (if (pos? dot)
      (ClassDesc/of (subs s 0 dot) (subs s (inc dot)))
      (ClassDesc/of "" s))))

(defn- bridge-parameters
  "Parameter descriptors of the invk method an IFn__ interface declares."
  [iface-tag]
  (let [^Class iface (or (get-in @types/fn-interface-by-name [iface-tag :iface-class])
                         (Class/forName (str iface-tag)))
        ^java.lang.reflect.Method invk (first (filter #(= "invk" (.getName ^java.lang.reflect.Method %))
                                                      (.getMethods iface)))]
    (mapv #(ClassDesc/ofDescriptor (.descriptorString ^Class %)) (.getParameterTypes invk))))

(defn- emit-load-params [^CodeBuilder code p-cds]
  (loop [slot 1, i 0]
    (when (< i (count p-cds))
      (let [pd (.descriptorString ^ClassDesc (nth p-cds i))]
        (cond
          (= pd "D") (do (.dload code slot) (recur (+ slot 2) (inc i)))
          (= pd "J") (do (.lload code slot) (recur (+ slot 2) (inc i)))
          (= pd "F") (do (.fload code slot) (recur (+ slot 1) (inc i)))
          (#{"I" "Z" "B" "S" "C"} pd) (do (.iload code slot) (recur (+ slot 1) (inc i)))
          :else (do (.aload code slot) (recur (+ slot 1) (inc i))))))))

(def ^:private boxes
  {"D" "Double", "J" "Long", "F" "Float", "I" "Integer", "Z" "Boolean", "B" "Byte", "S" "Short", "C" "Character"})

(defn- emit-boxed-arguments
  "Push the parameters as an Object array."
  [^CodeBuilder code p-cds]
  (.loadConstant code (Integer/valueOf (count p-cds)))
  (.anewarray code obj-cd)
  (reduce (fn [slot [i ^ClassDesc pd]]
            (let [d (.descriptorString pd)]
              (.dup code)
              (.loadConstant code (Integer/valueOf (int i)))
              (case d
                "D" (.dload code slot) "J" (.lload code slot) "F" (.fload code slot)
                ("I" "Z" "B" "S" "C") (.iload code slot)
                (.aload code slot))
              (when-let [box (boxes d)]
                (let [box-cd (ClassDesc/of "java.lang" box)]
                  (.invokestatic code box-cd "valueOf" (method-type box-cd pd))))
              (.aastore code)
              (+ slot (if (#{"D" "J"} d) 2 1))))
          1 (map-indexed vector p-cds)))

(defn make-typed-dispatch
  "Generate a typed dispatch instance implementing IFn + all IFn__ interfaces.
  Each .invk method calls what the receiver of its method holds now
  (`dispatch/make-method-entry`), or the generic when it holds nothing. A copy with metadata has the same receivers.
  IFn.invoke delegates to the stored dispatch-fn."
  [fn-name table-atom dispatch-fn]
  (let [table @table-atom
        ;; One entry per interface: overloads whose parameters are passed
        ;; alike share it, and the first one wins.
        iface-infos (vals (reduce (fn [acc {:keys [typed-iface] :as entry}]
                                    (if (or (nil? typed-iface) (contains? acc typed-iface))
                                      acc
                                      (assoc acc typed-iface entry)))
                                  (array-map)
                                  (mapcat val table)))]
    (if (empty? iface-infos)
      ;; No typed interfaces — return plain dispatch fn
      dispatch-fn
      ;; Generate typed dispatch class
      (let [n (swap! class-counter inc)
            cname (str "raster.dispatch.D_"
                       (str/replace (str fn-name) #"[^a-zA-Z0-9_]" "_")
                       "_" n)
            dot (.lastIndexOf cname (int \.))
            dispatch-cd (ClassDesc/of (subs cname 0 dot) (subs cname (inc dot)))
            iface-cds (mapv #(iface-tag->cd (:typed-iface %)) iface-infos)
            field-names (mapv #(str "impl_" %) (range (count iface-infos)))
            constructor-mt (method-type V-cd ifn-cd)
            bytes
            (.build (ClassFile/of) dispatch-cd
                    (reify java.util.function.Consumer
                      (accept [_ cb]
                        (let [^ClassBuilder cb cb]
                          (.withFlags cb (int 0x0011)) ;; PUBLIC FINAL
                          (.withSuperclass cb afn-cd)
                          (.withInterfaceSymbols cb (into-array ClassDesc iface-cds))
                          (doseq [fname field-names]
                            (.withField cb fname receiver-cd (int 0x0001)))
                          (.withField cb "dispatchFn" ifn-cd (int 0x0001))
                          (.withField cb "metadata" imeta-cd (int 0x0001))
                          (with-code cb "<init>" constructor-mt code
                            (.aload code 0)
                            (.invokespecial code afn-cd "<init>" (method-type V-cd))
                            (.aload code 0)
                            (.aload code 1)
                            (.putfield code dispatch-cd "dispatchFn" ifn-cd)
                            (.return_ code))
                          (with-code cb "meta" (method-type imeta-cd) code
                            (.aload code 0)
                            (.getfield code dispatch-cd "metadata" imeta-cd)
                            (.areturn code))
                          (with-code cb "withMeta" (method-type iobj-cd imeta-cd) code
                            (.new_ code dispatch-cd)
                            (.dup code)
                            (.aload code 0)
                            (.getfield code dispatch-cd "dispatchFn" ifn-cd)
                            (.invokespecial code dispatch-cd "<init>" constructor-mt)
                            (.astore code 2)
                            (.aload code 2)
                            (.aload code 1)
                            (.putfield code dispatch-cd "metadata" imeta-cd)
                            (doseq [fname field-names]
                              (.aload code 2)
                              (.aload code 0)
                              (.getfield code dispatch-cd fname receiver-cd)
                              (.putfield code dispatch-cd fname receiver-cd))
                            (.aload code 2)
                            (.areturn code))
                          (doseq [[{:keys [typed-iface]} icd fname] (map vector iface-infos iface-cds field-names)]
                            (let [p-cds (bridge-parameters typed-iface)
                                  invk-mt (apply method-type obj-cd p-cds)]
                              (with-code cb "invk" invk-mt code
                                (.aload code 0)
                                (.getfield code dispatch-cd fname receiver-cd)
                                (.invokevirtual code receiver-cd "get" (method-type obj-cd))
                                (.dup code)
                                (let [removed (.newLabel code)]
                                  (.ifnull code removed)
                                  (.checkcast code icd)
                                  (emit-load-params code p-cds)
                                  (.invokeinterface code icd "invk" invk-mt)
                                  (.areturn code)
                                  ;; The method is gone. The generic knows what to do.
                                  (.labelBinding code removed)
                                  (.pop code)
                                  (.aload code 0)
                                  (.getfield code dispatch-cd "dispatchFn" ifn-cd)
                                  (emit-boxed-arguments code p-cds)
                                  (.invokestatic code (ClassDesc/of "clojure.lang.ArraySeq") "create"
                                                 (method-type (ClassDesc/of "clojure.lang.ArraySeq") obj-array-cd))
                                  (.invokeinterface code ifn-cd "applyTo" (method-type obj-cd iseq-cd))
                                  (.areturn code)))))
                          ;; Every IFn.invoke delegates to dispatchFn, which
                          ;; handles all arities: 0 to 20 arguments, and 20
                          ;; with an array of the others.
                          (doseq [params (concat (map #(repeat % obj-cd) (range 0 21))
                                                 [(concat (repeat 20 obj-cd) [obj-array-cd])])]
                            (let [mt (apply method-type obj-cd params)]
                              (with-code cb "invoke" mt code
                                (.aload code 0)
                                (.getfield code dispatch-cd "dispatchFn" ifn-cd)
                                (dotimes [i (count params)] (.aload code (inc i)))
                                (.invokeinterface code ifn-cd "invoke" mt)
                                (.areturn code))))
                          (let [mt (method-type obj-cd iseq-cd)]
                            (with-code cb "applyTo" mt code
                              (.aload code 0)
                              (.getfield code dispatch-cd "dispatchFn" ifn-cd)
                              (.aload code 1)
                              (.invokeinterface code ifn-cd "applyTo" mt)
                              (.areturn code)))))))
            cl (or me/*compilation-classloader*
                   (clojure.lang.DynamicClassLoader.
                    (.getContextClassLoader (Thread/currentThread))))
            dispatch-class (.defineClass ^clojure.lang.DynamicClassLoader cl cname bytes nil)
            ctor (.getDeclaredConstructor dispatch-class (into-array Class [clojure.lang.IFn]))
            instance (.newInstance ctor (into-array Object [dispatch-fn]))]
        (doseq [[{:keys [receiver]} fname] (map vector iface-infos field-names)]
          (when receiver
            (let [f (.getDeclaredField dispatch-class fname)]
              (.setAccessible f true)
              (.set f instance receiver))))
        instance))))
