(ns raster.runtime.callsites
  "MutableCallSite registry for invokedynamic dispatch.

  Compiled typed calls read the root of their global implementation Var
  through an invokedynamic site whose target is the current root as a
  constant (`root-bootstrap`). The receiver is still read before the operands
  and invoked through its interface. The JIT treats the target as a
  compile-time constant: no volatile root load and no receiver class check
  remain on the hot path. `bootstrap` links older callers to compute_prim.

  On REPL redefinition, registered callsites are invalidated via
  setTarget() + syncAll(), triggering C2 deoptimization and recompilation
  with the new target. A shared root watch covers normal notifying Var root
  mutations, including restoration after with-redefs. Explicit invalidation
  remains necessary for unbindRoot, non-notifying/throwing mutation paths, or
  removed watches. Already executing invocations are not cancelled; this is
  not a concurrent world-age guarantee.

  Start a fresh process after upgrading: the defonce registry's type changed."
  (:import [java.lang.classfile ClassFile ClassBuilder CodeBuilder]
           [java.lang.constant ClassDesc ConstantDescs DirectMethodHandleDesc$Kind
                               MethodHandleDesc MethodTypeDesc]
           [java.lang.invoke ConstantCallSite MutableCallSite MethodHandle MethodHandles
            MethodHandles$Lookup MethodType]
           [java.lang.ref WeakReference]
           [java.util WeakHashMap]
           [java.util.function Consumer]
           [clojure.lang DynamicClassLoader Var RT]))

;; Weak keys must not be reachable through their values. In particular, neither
;; the Var nor a MethodType (which can retain generated classes) is stored in an
;; entry. The shared watch below also captures no watched Var.
;; Lock order is always Var -> registry. Registry critical sections only prune
;; and update references, never build handles, call watches, or publish targets.
(defonce ^:private registry (WeakHashMap.))
;; Receiver sites of `root-bootstrap`, keyed and pruned like `registry`. They
;; share its watch, lock order and invalidation, but relink to a constant root.
(defonce ^:private root-registry (WeakHashMap.))

(declare invalidate!)

(defn- root-changed! [_key reference _old-root new-root]
  (invalidate! reference new-root))

(defn- register-reference! [^WeakHashMap registry ^Var impl-var ^MutableCallSite site]
  (locking registry
    (.put registry impl-var
          (conj (into [] (filter #(.get ^WeakReference %)) (.get registry impl-var))
                (WeakReference. site)))))

(defn- live-sites! [^WeakHashMap registry ^Var impl-var]
  (locking registry
    (let [[references sites]
          (reduce (fn [[references sites] ^WeakReference reference]
                    (if-let [site (.get reference)]
                      ;; One read both prunes the reference and holds this site
                      ;; strongly while publishing outside the registry lock.
                      [(conj references reference) (conj sites site)]
                      [references sites]))
                  [[] []] (.get registry impl-var))]
      (if (seq references)
        (.put registry impl-var references)
        (.remove registry impl-var))
      sites)))

(defn create-target-handle
  "Create a MethodHandle targeting the impl's compute_prim (zero-boxing) or invk method.
  When the callsite has a primitive return type, tries compute_prim first — this method
  returns the primitive directly without boxing through Object. Falls back to invk
  with asType adaptation for pre-JIT deftype stubs that lack compute_prim."
  [impl ^MethodType mt]
  (let [cls (class impl)
        lookup (MethodHandles/lookup)]
    ;; Try compute_prim first — same params as invk but primitive return (no boxing)
    (if-let [prim-handle
             (try (.bindTo (.findVirtual lookup cls "compute_prim" mt) impl)
                  (catch NoSuchMethodException _ nil))]
      prim-handle
      ;; Fallback: use invk (Object return) with asType adaptation
      (let [invk-mt (MethodType/methodType Object (.parameterArray mt))
            invk-handle (.findVirtual lookup cls "invk" invk-mt)
            bound (.bindTo invk-handle impl)]
        (.asType bound mt)))))

(defn- relink-failure-handle [^MethodType mt cause]
  (let [failure (ex-info "typed invokedynamic callsite could not link its current root"
                         {:reason :typed-callsite-relink} cause)
        throwing (MethodHandles/throwException (.returnType mt) clojure.lang.ExceptionInfo)
        bound (.bindTo ^MethodHandle throwing failure)]
    (MethodHandles/dropArguments bound (int 0) (.parameterArray mt))))

(defn- relink-site! [^MutableCallSite site impl]
  (let [mt (.type site)]
    (try
      (.setTarget site ^MethodHandle (create-target-handle impl mt))
      (catch Exception cause
        (.setTarget site ^MethodHandle (relink-failure-handle mt cause)))
      (catch LinkageError cause
        (.setTarget site ^MethodHandle (relink-failure-handle mt cause))))))

(defn register-callsite!
  "Register and link a site to the CURRENT raw root, not its initial target.
   Normal notifying root mutations serialize on the same Var monitor. Failed
   links install an exact-type throwing target and remain registered for repair."
  [^Var impl-var ^MutableCallSite site ^MethodType mt]
  (when-not (and (instance? Var impl-var) (instance? MutableCallSite site)
                 (instance? MethodType mt) (= mt (.type site)))
    (throw (ex-info "typed callsite registration requires its exact MethodType"
                    {:reason :typed-callsite-registration})))
  (locking impl-var
    ;; Installing the shared watch is outside the registry lock. It retains no
    ;; reference to impl-var beyond Var's own watch table.
    (add-watch impl-var ::root-change root-changed!)
    (register-reference! registry impl-var site)
    (relink-site! site (.getRawRoot impl-var))
    (MutableCallSite/syncAll (into-array MutableCallSite [site])))
  site)

(defn bootstrap
  "Bootstrap method for invokedynamic call sites.
  Called by the JVM the first time each invokedynamic instruction is executed.

  name:     invokeNumber includes a floating Number conversion
  type:     instruction descriptor, including any fused conversion
  ns-name:  namespace of the -impl var (passed as extra bootstrap arg)
  var-name: name of the -impl var (passed as extra bootstrap arg)

  JVM member names cannot contain dots or slashes, so ns-name and var-name
  are passed as separate ConstantDesc bootstrap arguments."
  [^MethodHandles$Lookup _lookup ^String name ^MethodType type
   ^String ns-name ^String var-name]
  (let [impl-var (RT/var ns-name var-name)
        convert? (= name "invokeNumber")
        mt (if convert? (.changeReturnType type Object) type)
        site (MutableCallSite. mt)]
    ;; Do not let an invalid initial root become a sticky BootstrapMethodError.
    ;; Registration reads and links the root atomically with watch installation.
    (register-callsite! impl-var site mt)
    (if-not convert?
      site
      ;; Keep the original Object site live through its dynamic invoker.
      ;; Only the conversion is constant. Relinks keep the Object ABI,
      ;; including implementations with a different or absent compute_prim.
      (let [carrier (.returnType type)
            unbox (.findVirtual (MethodHandles/lookup) Number
                                (if (= carrier Double/TYPE) "doubleValue" "floatValue")
                                (MethodType/methodType carrier))]
        (ConstantCallSite.
         (MethodHandles/filterReturnValue
          (.dynamicInvoker site)
          (.asType unbox (MethodType/methodType carrier ^Class Object))))))))

(defn- relink-root! [^MutableCallSite site root]
  ;; Any root, including nil and Var$Unbound, is a valid constant. The caller's
  ;; checkcast and invocation fail exactly as on a direct getRawRoot read.
  (.setTarget site (MethodHandles/constant Object root)))

(defn invalidate!
  "Relink every live registered site from the Var's current raw root.
   The notification argument is advisory only: a delayed notification cannot
   reinstall an older root. Failed sites are synchronized and retained so a
   later valid root can repair them. Core's explicit lazy-JIT invalidation stays.

   Runs under the Var monitor, which root mutation also holds while it
   notifies. Every target is set before the one syncAll; a concurrent caller
   reads one target and so invokes either the old or the new root."
  [^Var impl-var _new-impl]
  (locking impl-var
    (let [sites (live-sites! registry impl-var)
          roots (live-sites! root-registry impl-var)
          impl (.getRawRoot impl-var)]
      (doseq [site sites] (relink-site! site impl))
      (doseq [site roots] (relink-root! site impl))
      (when (or (seq sites) (seq roots))
        (MutableCallSite/syncAll (into-array MutableCallSite (concat sites roots)))))))

(def ^:private root-type (MethodType/methodType Object))

(defn root-bootstrap
  "Bootstrap method for a compiled typed call's receiver read,
  `invokedynamic \"root\" ()Object`. Links a MutableCallSite whose target is
  the current raw root of the implementation Var as a constant, under the Var
  monitor and the shared root watch, so a later root change relinks it.

  The site holds the root, not the Var: the caller's class keeps its current
  implementation alive, never the Var or another caller. The registry holds
  the site weakly. The watch stays on the Var after its last site is gone."
  [^MethodHandles$Lookup _lookup ^String _name ^MethodType type
   ^String ns-name ^String var-name]
  (when-not (= root-type type)
    (throw (ex-info "root callsite requires the type ()Object"
                    {:reason :root-callsite-type :type (str type)})))
  (let [impl-var (RT/var ns-name var-name)
        site (MutableCallSite. root-type)]
    (locking impl-var
      (add-watch impl-var ::root-change root-changed!)
      (register-reference! root-registry impl-var site)
      (relink-root! site (.getRawRoot impl-var))
      (MutableCallSite/syncAll (into-array MutableCallSite [site])))
    site))

;; A static entry for the constant pool. Compiled classes are defined in
;; DynamicClassLoaders, which find this class through Clojure's shared class
;; cache. The cache holds classes softly, so the Class is held here.
(def ^:private root-bootstrap-class-desc (ClassDesc/of "raster.runtime.RootBootstrap"))

(def ^:private bootstrap-method-type
  (MethodTypeDesc/of ConstantDescs/CD_CallSite
                     (into-array ClassDesc [ConstantDescs/CD_MethodHandles_Lookup ConstantDescs/CD_String
                                            ConstantDescs/CD_MethodType ConstantDescs/CD_String
                                            ConstantDescs/CD_String])))

(defn- emit-root-bsm!
  "bsm(lookup, name, type, ns, var) = root-bootstrap.invoke(lookup, name, type, ns, var)"
  [^CodeBuilder code]
  (let [object ConstantDescs/CD_Object
        string ConstantDescs/CD_String
        ifn (ClassDesc/of "clojure.lang.IFn")
        var (ClassDesc/of "clojure.lang.Var")]
    (.ldc code "raster.runtime.callsites")
    (.ldc code "root-bootstrap")
    (.invokestatic code (ClassDesc/of "clojure.lang.RT") "var"
                   (MethodTypeDesc/of var (into-array ClassDesc [string string])))
    (.invokevirtual code var "getRawRoot" (MethodTypeDesc/of object (make-array ClassDesc 0)))
    (.checkcast code ifn)
    (dotimes [i 5] (.aload code (int i)))
    (.invokeinterface code ifn "invoke" (MethodTypeDesc/of object (into-array ClassDesc (repeat 5 object))))
    (.checkcast code ConstantDescs/CD_CallSite)
    (.areturn code)))

(defonce ^:private root-bootstrap-class
  (delay
    (let [bytes (.build (ClassFile/of) ^ClassDesc root-bootstrap-class-desc
                        (reify Consumer
                          (accept [_ cb]
                            (.withSuperclass ^ClassBuilder cb ConstantDescs/CD_Object)
                            (.withMethodBody ^ClassBuilder cb "bsm" ^MethodTypeDesc bootstrap-method-type
                                             (int 0x0009) ; public static
                                             (reify Consumer
                                               (accept [_ code] (emit-root-bsm! code)))))))]
      (.defineClass (DynamicClassLoader. (.getClassLoader Var))
                    "raster.runtime.RootBootstrap" bytes nil))))

(defn root-bootstrap-handle
  "The bootstrap method handle for receiver reads, with its class loaded."
  ^MethodHandleDesc []
  @root-bootstrap-class
  (MethodHandleDesc/ofMethod DirectMethodHandleDesc$Kind/STATIC root-bootstrap-class-desc
                             "bsm" bootstrap-method-type))
