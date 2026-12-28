(ns command-device
  "Checked full-buffer realization shared by the resident device experiments."
  (:require [command-plan :as plan]
            [raster.runtime.owner :as memory]
            [raster.compiler.ir.kernel-abi :as abi]
            [raster.compiler.ir.kernel-artifact :as artifact]
            [raster.compiler.ir.kernel-call :as call]
            [raster.compiler.ir.kernel-launch :as launch]))

(defn- admit! [ok reason]
  (when-not ok (throw (ex-info "Invalid device realization" {:declined reason}))))

(defn spec [id dtype n]
  ;; BF16 is opaque storage in the inherited ABI. Never label it IEEE half.
  {:id id :dtype dtype :elements (if (= dtype :byte) (* 2 n) n)})

(defn entry [] (str "cmd_" (clojure.lang.RT/nextID)))

(defn input-name [i]
  (case i 0 "a" 1 "b" (str "input" i)))

(defn stage [target entry inputs output threads blocks source]
  (let [slot (fn [{:keys [id dtype]} kind c-name]
               (abi/slot (symbol (name id)) kind dtype :c-name c-name
                         :alignment (if (= :byte dtype) 16 4)
                         :aliasing (when (= kind :input) :no-write-alias)))
        slots (conj (mapv #(slot %1 :input %2) inputs (map input-name (range (count inputs)))) (slot output :output "y"))]
    {:inputs inputs :output output
     :kernel (artifact/make
              {:kernel-name entry :target target :source source
               :abi slots :arguments (mapv :name slots)
               :launch (launch/spec {:workgroup-size [threads 1 1] :group-count [blocks 1 1]})})}))

(defn with-all [xs acquire release f]
  (letfn [(step [todo held]
            (if-let [xs (seq todo)]
              (let [v (acquire (first xs))]
                (try (step (rest xs) (conj held v)) (finally (release v))))
              (f held)))]
    (step xs [])))

(defn layout [schedule implementations]
  (let [{:keys [values commands]} (:program schedule)
        slots (into {} (for [[id {:keys [dtype elements]}] values]
                         [id (spec id (if (= dtype :bf16) :byte dtype) elements)]))
        stages (mapv (fn [{:keys [op reads write]}]
                       (let [{:keys [inputs output] :as stage} (implementations op)]
                         (admit! (and (= (mapv slots reads) inputs) (= (slots write) output)) :binding)
                         stage))
                     commands)]
    [slots stages]))

(defn with-replays [rt stages buffers bindings options f]
  ;; A kernel call currently receives whole buffers. Reject a legal subrange
  ;; placement here until the provider can lower offsets into actual arguments.
  (doseq [{:keys [plan spans roots] :as placement} bindings]
    (let [views (update-vals spans (fn [[root [start]]] [root start]))]
      (admit! (= placement (plan/bind (:program plan) plan roots views)) :placement)
      (admit! (= (count stages) (count (:writes plan))) :commands)
      (doseq [[id [root span]] spans]
        (admit! (= [0 (:byte-size (buffers root))] span) :whole-buffer))))
  (let [arena ((:make-kernel-arena! rt))
        bind (fn [[{:keys [spans]} {:keys [reads write]} {:keys [kernel]}]]
               (call/make kernel (mapv #(buffers (first (spans %))) (conj reads write))))]
    (try
      (doseq [{:keys [kernel]} stages]
        ((:register-kernel! rt) (:kernel-name kernel) kernel arena))
      (with-all (for [placement bindings
                      [cmd stage] (map vector (get-in placement [:plan :program :commands]) stages)]
                  [placement cmd stage])
        (comp (:bind-kernel-call rt) bind) (:destroy-prepared! rt)
        (fn [calls]
          (with-all (partition (count stages) calls)
            #((:record-graph! rt) (vec %) options) (:destroy-graph! rt) f)))
      (finally ((:close-kernel-arena! rt) arena)))))

(defn span [buffers id] [id [0 (:byte-size (buffers id))]])

(defn invoke! [rt owner reads writes submit await placement]
  (try
    (or (memory/invoke! owner reads writes (constantly nil) (fn [_] (submit)) await placement)
        (throw (ex-info "Conflicting or stale use" {:writes writes})))
    (catch clojure.lang.ExceptionInfo e
      (when-let [op (:op (ex-data e))]
        (try ((:synchronize-async! rt)) (memory/signal! owner op :failed)
             (catch Throwable cause (.addSuppressed e cause))))
      (throw e))))

(defn upload! [rt owner buffers id data]
  (first (invoke! rt owner [] [(span buffers id)]
                  #((:array->buffer! rt) (buffers id) data) (constantly :success) nil)))

(defn release! [owner token]
  (admit! (memory/release! owner token) :release))
