(ns raster.compiler.backend.jvm.loader
  "The class loader that defines compiled AOT bytecode. It must see the exact
   classes the compiled form references: the target's records, value classes
   and typed interfaces."
  (:require [raster.compiler.core.types :as types]))

(defn compilation-parent
  "Use the classloader that defined the target function's defrecord types.
   Creating a child DCL causes class identity issues: defrecord classes
   loaded through a child resolve to DIFFERENT Class objects than those
   in the dispatch table, because Clojure DCL branches can't see each
   other's defineClass'd classes. Using the same DCL avoids this.
   The cost is compiled classes can't be GC'd separately — acceptable
   since users compile a handful of functions, not thousands."
  [f-var]
  (let [tcl (.getContextClassLoader (Thread/currentThread))]
    (if (instance? clojure.lang.DynamicClassLoader tcl)
      tcl
      ;; Find a DCL from the f-var's namespace
      (let [root (try (.getRawRoot ^clojure.lang.Var f-var)
                      (catch Exception _ nil))
            var-cl (when root (.getClassLoader (class root)))]
        (if (instance? clojure.lang.DynamicClassLoader var-cl)
          var-cl
          tcl)))))

(defn retained-compilation-loader
  "Preserve retained class identities when defining AOT bytecode.
   A same-named class from a sibling REPL loader is not ABI-compatible."
  [preferred source-ns form tags]
  (let [tags (concat tags
                     (mapcat (fn [node]
                               (keep #(get (meta node) %) [:tag :raster.type/tag]))
                             (tree-seq coll? seq form)))
        classes (binding [*ns* (or source-ns *ns*)]
                  (->> tags
                       (keep #(when % (if (class? %) % (types/tag->check-class %))))
                       (mapcat #(take-while some?
                                            (iterate (fn [^Class c]
                                                       (when (.isArray c) (.getComponentType c))) %)))
                       (remove #(or (= Object %) (.isPrimitive ^Class %)))
                       distinct vec))
        conflicts (filter #(> (count (val %)) 1) (group-by #(.getName ^Class %) classes))
        candidates (distinct (cons preferred (map #(.getClassLoader ^Class %) classes)))
        visible? (fn [loader ^Class cls]
                   (try (identical? cls (Class/forName (.getName cls) false loader))
                        (catch ClassNotFoundException _ false)))]
    (when (seq conflicts)
      (throw (ex-info "AOT references incompatible classes with the same binary name"
                      {:reason :aot-class-identity-conflict
                       :classes (mapv key conflicts)})))
    (or (some #(when (and (instance? clojure.lang.DynamicClassLoader %)
                         (every? (partial visible? %) classes)) %) candidates)
        ;; Separate REPL branches may each own a legitimate required class.
        ;; An ordinary child still resolves duplicate names incorrectly. Route
        ;; these exact, already resolved ABI classes locally; delegate all other
        ;; classes normally. This is not a new global type registry.
        (let [by-name (into {} (map (fn [^Class c] [(.getName c) c]) classes))
              loader (proxy [clojure.lang.DynamicClassLoader] [preferred]
                       (loadClass
                         ([name] (or (get by-name name) (proxy-super loadClass name)))
                         ([name resolve?]
                          (or (get by-name name) (proxy-super loadClass name resolve?)))))]
          (when-not (every? (partial visible? loader) classes)
            (throw (ex-info "AOT loader does not preserve retained class identities"
                            {:reason :aot-class-loader-visibility
                             :classes (mapv #(.getName ^Class %) classes)})))
          loader))))
