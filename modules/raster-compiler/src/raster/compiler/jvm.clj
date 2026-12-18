(ns raster.compiler.jvm
  "compile-aot for the JVM.

   One route, no hardware consulted:
     walked → lower → region-copy → inline fixpoint → DCE → late cleanup →
     materialize → sequential par → scalar operations → hoist → bytecode

   Each step names its input and output dialect (`raster.compiler.pass`) and its
   output is checked against `raster.compiler.ir.scalar-dialects` and the
   structural invariants of `raster.compiler.ir.invariants`. The route has no
   AD: it consults no AD client and no accumulation projection, whatever is
   loaded, so an AD application form stays an ordinary call. Parallel forms
   run as sequential loops, as in the lazy JIT. Buffer fusion, SOAC fusion, SIMD
   and device backends are not on this route."
  (:require [clojure.pprint :as pp]
            [raster.compiler.backend.jvm.loader :as loader]
            [raster.compiler.core.closure :as closure]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.ir.invariants :as invariants]
            [raster.compiler.ir.par :as par]
            [raster.compiler.ir.scalar-dialects :as dialects]
            [raster.compiler.pass :as pass]
            [raster.compiler.passes.parallel.materialize :as materialize]
            [raster.compiler.passes.region-copy :as region-copy]
            [raster.compiler.passes.scalar.dce :as dce]
            [raster.compiler.passes.scalar.fixpoint :as fixpoint]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.inline.operation :as operation]
            [raster.compiler.passes.scalar.local-products :as local-products]
            [raster.compiler.specialization :as spec]))

(defn- check-dialect! [dialect form step]
  (let [[valid? validate] (get dialects/checkers dialect)]
    (when-not (valid? form)
      (throw (ex-info (str "Step " step " produced an invalid " dialect " form")
                      {:reason :invalid-dialect :step step :dialect dialect
                       :validation-error (validate form)})))
    (invariants/check-structural! dialect form step)
    form))

(defn- step
  "One rewrite of the program form. `run` takes the form and the declared options."
  [id from to options run]
  {:pass id :from from :to to :reads [:form] :options options
   :provides [:form] :replaces [:form]
   :run (fn [{:keys [form]} opts] {:form (check-dialect! to (run form opts) id)})})

(def ^:private steps
  [(step :lower :walked :lowered [:inline? :param-env] fixpoint/lower)
   (step :region-copy :lowered :region-copied [:param-env]
         (fn [form {:keys [param-env]}]
           (:form (region-copy/expand-region-copies form :param-env param-env))))
   (step :fixpoint :region-copied :fixpointed
         [:param-env :source-ns :active-params :dtype :param-annotations]
         (fn [form opts] (:form (fixpoint/fixpoint form opts))))
   (step :dce :fixpointed :dce-cleaned []
         (fn [form _] (:form (dce/eliminate-dead-bindings form))))
   (step :late-cleanup :dce-cleaned :late-cleaned [:param-env]
         (fn [form {:keys [param-env]}]
           (let [{cleaned :form} (fixpoint/late-cleanup form param-env)]
             (fixpoint/warn-surviving-dispatch! (fixpoint/surviving-dispatch cleaned))
             cleaned)))
   (step :materialize :late-cleaned :host-materialized []
         (fn [form _] (:form (materialize/materialize-pass form nil))))
   ;; Expanded parallel macros introduce fresh let/loop/dotimes forms; close them.
   (step :sequential :host-materialized :sequential [:source-ns]
         (fn [form {:keys [source-ns]}]
           (binding [*ns* (or source-ns *ns*)]
             (mex/macroexpand-core (par/expand-par-forms form)))))
   (step :scalar-operations :sequential :primitive-operations []
         (fn [form _] (:form (operation/expand-scalar-operations form))))])

(def route
  "The JVM route as a checked pass pipeline over the fact :form."
  (pass/pipeline :walked [:form] steps))

(def ^:private option-keys #{:dtype :inline? :reuse-buffers?})

(defn- facts
  "Frontend facts of the selected specialization and the step options."
  [f-var {:keys [dtype inline?] :or {inline? true}}]
  (let [{:keys [resolved-var parameters param-env effective-dtype source-ns return-tag]}
        (spec/deftm-frontend-facts f-var dtype)
        walked (spec/get-walked-body f-var dtype)]
    {:form (if (= 1 (count walked)) (first walked) (list* 'do walked))
     :parameters parameters
     :return-tag return-tag
     :options (cond-> {:inline? inline? :active-params parameters :dtype effective-dtype
                       :source-ns source-ns
                       :param-annotations (spec/param-annotations resolved-var)}
                param-env (assoc :param-env param-env))}))

(defn- check-options! [options]
  (when-let [unknown (seq (remove option-keys (keys options)))]
    (throw (ex-info (str "Unknown JVM compile-aot option(s) " (vec unknown)
                         "; this route takes " (vec (sort option-keys)))
                    {:reason :unknown-option :options (vec unknown)}))))

(defn- prepare [f-var options observe]
  (check-options! options)
  (let [{:keys [form options] :as facts} (facts f-var options)]
    (assoc facts :form (binding [inline/*ad-client* nil
                                 local-products/*accumulation-projection* nil]
                         (:form (pass/run route {:form form} options observe))))))

(defn compile-aot
  "Compile a deftm var for the JVM. Returns the compiled function.

   Options:
     :dtype          numeric dtype (:double or :float), selects the overload
     :inline?        inline deftm calls before the fixpoint (default true)
     :reuse-buffers? keep intermediate and result buffers across calls. The
                     function then serves one caller at a time with the shapes
                     of its first call, and a returned array is overwritten by
                     the next call. Off by default."
  [f-var & {:keys [reuse-buffers?] :as options}]
  (me/call-with-definition-inputs
   (fn []
     (let [parent (loader/compilation-parent f-var)]
       (binding [me/*compilation-classloader* parent]
         (let [{:keys [form parameters return-tag] step-options :options} (prepare f-var options nil)
               {:keys [param-env source-ns dtype]} step-options
               class-loader (loader/retained-compilation-loader
                             parent source-ns form (conj (vec (vals param-env)) return-tag))
               result (binding [me/*compilation-classloader* class-loader]
                        (closure/hoist-and-compile
                         form parameters parameters
                         (cond-> {:dtype dtype :reuse-buffers? reuse-buffers?}
                           param-env (assoc :param-env param-env)
                           return-tag (assoc :return-tag return-tag)
                           source-ns (assoc :source-ns source-ns))))]
           (alter-meta! f-var assoc :raster.compiler/compiled-diagnostics (dissoc result :fn))
           (:fn result)))))))

(defn route-form
  "The form the route hands to hoisting, without compiling it."
  [f-var & {:as options}]
  (:form (prepare f-var options nil)))

(defn explain
  "Print the form after each step of the route. Returns the final form."
  [f-var & {:as options}]
  (:form (prepare f-var options
                  (fn [{:keys [pass from to facts]}]
                    (println (str "── " (name pass) " (" from " → " to ")"))
                    (pp/pprint (:form facts))))))
