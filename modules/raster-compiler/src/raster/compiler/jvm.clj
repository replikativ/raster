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
   and device backends are not on this route.

   An ordered program (V2) enters the same route late: `raster.compiler.passes.simplify`
   removes what is known or unread, `raster.compiler.passes.fusion` composes it, `raster.compiler.passes.loops` lowers it to `:sequential` loops, and
   only the tail of the route (scalar operations, hoist, bytecode) runs on them
   (`compile-program`). The lowering without both is `loops/lower` itself."
  (:require [clojure.pprint :as pp]
            [raster.compiler.backend.jvm.loader :as loader]
            [raster.compiler.core.closure :as closure]
            [raster.compiler.core.live :as live]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.method-entry :as me]
            [raster.compiler.core.tensor-class :as tensor-class]
            [raster.compiler.core.world :as world]
            [raster.compiler.ir.invariants :as invariants]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.par :as par]
            [raster.compiler.ir.scalar-dialects :as dialects]
            [raster.compiler.pass :as pass]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.loops :as loops]
            [raster.compiler.passes.nest :as nest]
            [raster.compiler.passes.parallel.materialize :as materialize]
            [raster.compiler.passes.region-copy :as region-copy]
            [raster.compiler.passes.scalar.dce :as dce]
            [raster.compiler.passes.scalar.fixpoint :as fixpoint]
            [raster.compiler.passes.scalar.inline :as inline]
            [raster.compiler.passes.scalar.inline.operation :as operation]
            [raster.compiler.passes.scalar.local-products :as local-products]
            [raster.compiler.passes.simplify :as simplify]
            [raster.compiler.specialization :as spec])
  (:import (raster.compiler.core.tensor_class Tensor)))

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

(def ^:private tail
  "Steps from the :sequential dialect on. An ordered program enters here."
  [(step :scalar-operations :sequential :primitive-operations []
         (fn [form _] (:form (operation/expand-scalar-operations form))))])

(def ^:private steps
  [(step :lower :walked :lowered [:inline? :param-env] (fn [form opts] (fixpoint/lower form opts)))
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
             (mex/macroexpand-core (par/expand-par-forms form)))))])

(def route
  "The JVM route as a checked pass pipeline over the fact :form."
  (pass/pipeline :walked [:form] (into steps tail)))

(def ^:private sequential-route (pass/pipeline :sequential [:form] tail))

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

(defn- compile-form
  "Hoist and compile a :primitive-operations form in the loader of `owner`."
  [owner form parameters {:keys [param-env source-ns return-tag] :as options}]
  (let [parent (loader/compilation-parent owner)]
    (binding [me/*compilation-classloader* parent]
      (let [class-loader (loader/retained-compilation-loader
                          parent source-ns form (conj (vec (vals param-env)) return-tag))]
        (binding [me/*compilation-classloader* class-loader]
          (closure/hoist-and-compile form parameters parameters
                                     (into {} (filter (comp some? val)) options)))))))

(defn- compile-method
  "Compile the method for the current world."
  [f-var {:keys [reuse-buffers?] :as options}]
  (me/call-with-definition-inputs
   (fn []
     (let [parent (loader/compilation-parent f-var)]
       (binding [me/*compilation-classloader* parent]
         (let [{:keys [form parameters return-tag] step-options :options} (prepare f-var options nil)
               {:keys [param-env source-ns dtype]} step-options
               result (compile-form f-var form parameters
                                    {:dtype dtype :reuse-buffers? reuse-buffers? :param-env param-env
                                     :return-tag return-tag :source-ns source-ns})]
           (alter-meta! f-var assoc :raster.compiler/compiled-diagnostics (dissoc result :fn))
           (me/ask-definitions @me/*emission-inputs*)
           {:fn (:fn result)}))))))

(defn compile-aot
  "Compile a deftm var for the JVM. Returns the compiled function. It is live
  (`raster.compiler.core.live`): when the method, a definition inlined in it or
  the choice of a method in it changes, the next call compiles again. If the
  method is gone by then, or no longer the one that `f-var` and the options
  select, the call is one of `f-var` itself.

   Options:
     :dtype          numeric dtype (:double or :float), selects the overload
     :inline?        inline deftm calls before the fixpoint (default true)
     :reuse-buffers? keep intermediate and result buffers across calls. The
                     function then serves one caller at a time with the shapes
                     of its first call, and a returned array is overwritten by
                     the next call. Off by default."
  [f-var & {:as options}]
  (let [method (volatile! nil)]
    (:entry (live/start
             (fn [last]
               (let [now (spec/selected-method f-var (:dtype options))]
                 (if (and last (not= now @method))
                   ;; The method that was compiled is gone or no longer the
                   ;; only one: the call goes to the Var, as any call.
                   (do (world/unsettle!) {:fn f-var})
                   (do (vreset! method now)
                       (compile-method f-var options)))))))))

(defn program-form
  "The :primitive-operations form of an ordered program and its signature,
  or the decline of `loops/lower`. The lowered form is checked as
  :sequential before it enters the tail of the route."
  [program]
  (let [{:keys [form declined] :as lowered} (loops/lower program)]
    (if declined
      lowered
      (do (check-dialect! :sequential form :loops)
          (assoc lowered :form (:form (pass/run sequential-route {:form form} {} nil)))))))

(defn- compile-fused
  "The function of a fused program, or the decline of `loops/lower`. The
  definitions that its lowering read are questions of the basis."
  [program]
  (me/call-with-definition-inputs
   (fn []
     (let [{:keys [form parameters param-env return-tag dtype declined] :as lowered}
           (program-form program)]
       (if declined
         lowered
         (let [{f :fn} (compile-form nil form parameters
                                     {:dtype dtype :param-env param-env :return-tag return-tag
                                      ;; A program has numbers and arrays only.
                                      :primitive-locals? true
                                      :source-ns (the-ns 'raster.compiler.jvm)})]
           (me/ask-definitions @me/*emission-inputs*)
           f))))))

(defn compile-program
  "Compile a valid ordered program (V2) to a JVM function of its inputs, in
  order: primitive arrays for tensors, the last axis fastest, and primitive scalars for
  rank zero. The sizes of `ir/given-sizes` follow as numbers.
  The program is simplified (`raster.compiler.passes.simplify`) and fused
  (`raster.compiler.passes.fusion`) first. Sizes are
  read from the array lengths on each call; a length that breaks a
  recorded equality throws ex-info {:reason :size :size :lengths :inputs}.
  One output is returned as itself (primitive scalar or array); several
  outputs are returned as a persistent vector, boxing scalars at that
  boundary only. Returns the function, or the decline map of
  `raster.compiler.passes.loops/lower`, or `:extent` for a constant extent that
  no JVM array has. The program names its operations, so this compiles the
  methods they have now."
  [program]
  (or (ir/declined-extent (ir/validate! program))
      (compile-fused (fusion/fuse (simplify/simplify program)))))

(defn- declining
  "The result of `(run)`, or the data of a decline."
  [run]
  (try (run)
       (catch clojure.lang.ExceptionInfo e
         (if (contains? (ex-data e) :declined) (ex-data e) (throw e)))))

(defn- sizes-of
  "The sizes of a staged method by name, for the arguments of a call, or nil if they are not as the program assumes
  (`:call` of `raster.compiler.passes.stage/stage`)."
  [{:keys [parameters derived assumed equal]} args]
  (let [given (fn [sizes [size n]] (if (and (<= 0 n) (< n ir/most-elements)) (assoc sizes size (long n)) (reduced nil)))
        found (mapcat (fn [{:keys [kind sizes]} x]
                        (map vector sizes (case kind :number [] :size [x] :array [(java.lang.reflect.Array/getLength x)] :tensor (.dimensions ^Tensor x))))
                      parameters args)
        sizes (when (= (count parameters) (count args)) (reduce given {} found))
        sizes (reduce (fn [sizes [size e]] (if sizes (given sizes [size (ir/size-number sizes e)]) (reduced nil))) sizes derived)]
    (when (and sizes (nil? (ir/broken-relation (concat assumed (map (partial into ['=]) equal)) sizes))) sizes)))

(defn- as-method
  "The function `f` of the fused `program` of a staged method as that method, which takes and gives tensors.
  A program assumes relations of the sizes, and that none is negative. Where they are not, the call is one of the
  `method`, which says what is right there."
  [f method program {:keys [parameters arguments assumed result] :as call}]
  (let [given (ir/given-sizes program)
        {:keys [tag shape]} result
        {^Class c :class} (tensor-class/described tag)
        constructor (when c (first (.getConstructors c)))]
    (if (and (empty? given) (empty? assumed) (nil? c) (not-any? (comp #{:tensor :size} :kind) parameters))
      f
      (fn [& args]
        (if-let [sizes (sizes-of call args)]
          (let [args (vec args)
                data (map (fn [i] (let [x (args i)] (if (= :tensor (:kind (parameters i))) (.elements ^Tensor x) x))) arguments)
                out (apply f (concat data (map sizes given)))]
            (if c
              (.newInstance ^java.lang.reflect.Constructor constructor (object-array (cons out (map #(sizes % %) shape))))
              out))
          (apply method args))))))

(defn- prepare-staged
  "Stage and compile the method for the current world. A decline comes with the
  method itself as its :fn: an array method runs without its compiled form too."
  [f-var dtype]
  (let [stage (requiring-resolve 'raster.compiler.passes.stage/stage)
        method-var (requiring-resolve 'raster.compiler.passes.stage/method-var)
        method (declining #(method-var f-var dtype))
        compile! (fn []
                   (let [{:keys [program guard! call declined] :as staged} (stage method)]
                     (if-let [refused (if declined staged (ir/declined-extent program))]
                       refused
                       (let [{fused :program :as fusion} (fusion/inspect (simplify/simplify program))
                             compiled (compile-fused fused)]
                         (if (:declined compiled)
                           compiled
                           (do (world/ask method :guard #(guard!))
                               {:fn (as-method compiled method fused call) :assumed (:assumed call) :program fused :fusion (select-keys fusion [:inlined :decisions :removed])
                                :loops (mapv #(select-keys % [:tree :private]) (nest/plan fused))}))))))
        {:keys [declined] :as compiled} (if (:declined method) method (declining compile!))]
    (if-not declined
      compiled
      ;; A decline does not say all that it depends on.
      (do (world/unsettle!)
          (assoc compiled :fn (if (var? method) method f-var))))))

(defn compile-staged
  "Stage the deftm Var `f-var` (`raster.compiler.passes.stage/stage`), simplify,
  fuse and compile the program. Returns {:fn :program :assumed :fusion :loops :now}: the function, the
  fused program, the :inlined, :decisions and :removed of `fusion/inspect` and the trees of `nest/plan`; or the
  decline of staging or lowering as data.

  :fn is live (`raster.compiler.core.live`): after a change of a definition or a
  method that the program was made from, the next call stages and compiles
  again. If the new definition is outside the staged fragment, the call runs
  the method as any caller does. So does a call whose sizes are not as the program assumes. `:assumed` in the result has the
  relations that have to hold, as [<= n0_1 n1_0], by the names of the sizes in the program: `n1_0` is the axis 0 of the argument 1. `(:now result)` returns the map in use, with
  :declined in that case.

  The stager runs the TypedClojure checker, an optional dependency resolved on
  first use, so that requiring this namespace does not load the checker."
  [f-var & {:keys [dtype]}]
  (let [{:keys [entry now]} (live/start (fn [_] (prepare-staged f-var dtype)))
        shown #(dissoc (now) :fn)
        {:keys [declined] :as result} (shown)]
    (if declined result (assoc result :fn entry :now shown))))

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
