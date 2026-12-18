(ns raster.compiler.passes.scalar.validate-types
  "Type-completeness validator for the compiled IR.

  Helper methods extracted by closure/hoist-and-compile shouldn't have
  Object-typed parameters (those become megamorphic IFn dispatch sites
  at runtime, killing inlining + SIMD).

  Currently surfaces violations as warnings (default) or hard errors when
  raster.strict.types=true is set. Used by the pipeline to convert
  silent regressions into compile-time signals.")

(defn ^:private object-typed?
  "True if the symbol's metadata says its type is Object (i.e. erased)."
  [sym]
  (= 'Object (or (:tag (meta sym))
                 (:raster.type/tag (meta sym)))))

(defn helper-object-params
  "Return [{:helper :params}] for every non-compute helper in fn-specs
  that has Object-typed parameters."
  [fn-specs]
  (vec (keep (fn [{:keys [name params]}]
               (let [obj (filterv object-typed? params)]
                 (when (and (not= name 'compute) (seq obj))
                   {:helper name :params (mapv str obj)})))
             fn-specs)))

(defn report-violations!
  "Emit a warning (or throw, if raster.strict.types=true) describing each
  Object-typed helper param. Pure side-effect; returns nil."
  [pass-key violations]
  (when (seq violations)
    (let [strict? (= "true" (System/getProperty "raster.strict.types"))
          msg (with-out-str
                (println (format "[%s] type-completeness violations:" pass-key))
                (doseq [{:keys [helper params]} violations]
                  (println (format "  helper '%s': %d Object-typed param(s) %s"
                                   helper (count params) params))))]
      (if strict?
        (throw (ex-info (str "STRICT TYPE CHECK failed: " msg)
                        {:pass pass-key :violations violations}))
        (binding [*out* *err*] (print msg))))))
