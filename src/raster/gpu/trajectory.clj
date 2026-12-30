(ns raster.gpu.trajectory
  "Synchronous reverse differentiation through a repeated immutable step."
  (:refer-clojure :exclude [load])
  (:require [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.checkpoint :as checkpoint]
            [raster.compiler.passes.reverse :as reverse]
            [raster.gpu.device :as d]))

(set! *warn-on-reflection* true)

(defn- check-input [id {:keys [shape dtype]} x]
  (if (seq shape)
    (if (= dtype (d/host-dtype x))
      (java.lang.reflect.Array/getLength x)
      (throw (ex-info "Wrong array carrier" {:reason :argument :input id :dtype dtype})))
    (when-not (if (= :long dtype) (int? x) (number? x))
      (throw (ex-info "Expected scalar" {:reason :argument :input id :dtype dtype})))))

(defn- prepare [{:keys [values inputs]} step back guarded args dims steps limits]
  (when-not (= (count inputs) (count args))
    (throw (ex-info "Wrong number of step arguments" {:reason :arity :inputs inputs})))
  (let [lengths (into [] (keep identity) (map #(check-input %1 (values %1) %2) inputs args))
        n (first lengths)
        forward (d/execution-plan step lengths dims)
        backward (d/execution-plan back (cond-> (conj lengths n) (first guarded) (conj n)) dims)
        capacity (d/pool-capacities forward)
        ;; A single array result either receives a fresh root after the
        ;; workspace or returns an input lease. Aliases need no replay.
        extra (if (next (:fresh forward)) (capacity (first inputs)) 0)
        costs {:state-bytes extra :mask-bytes (if (first guarded) extra 0)
               :forward-bytes (reduce + (vals capacity))
               :reverse-bytes (reduce + (vals (d/pool-capacities backward)))}
        plan (checkpoint/trajectory steps costs limits)]
    [(assoc plan :costs costs)
     ;; Snapshot mutable Number arguments before any forward call.
     (mapv (fn [id x] (if (number? x) (ir/literal (:dtype (values id)) x) x)) inputs args)]))

(defn- ports [guarded outputs]
  (loop [flags (seq guarded) i 1 acc []]
    (if-not flags acc
      (let [end (+ i (if (first flags) 2 1))]
        (recur (next flags) end (conj acc (subvec outputs i end)))))))

(defn- accumulate!
  "Reverse-order addition in each parameter's carrier. A missing term is
  skipped, including when it would change the sign of a zero."
  [[total seen :as acc] [x flag :as part]]
  (cond
    (instance? double/1 total)
    (do (dotimes [i (alength ^doubles total)]
          (when (or (nil? flag) (not (zero? (aget ^doubles flag i))))
            (let [v (aget ^doubles x i)]
              (if (and seen (zero? (aget ^doubles seen i)))
                (do (aset ^doubles total i v) (aset ^doubles seen i 1.0))
                (aset ^doubles total i (+ (aget ^doubles total i) v))))))
        acc)
    (instance? float/1 total)
    (do (dotimes [i (alength ^floats total)]
          (when (or (nil? flag) (not (zero? (aget ^floats flag i))))
            (let [v (aget ^floats x i)]
              (if (and seen (zero? (aget ^floats seen i)))
                (do (aset ^floats total i v) (aset ^floats seen i (float 1)))
                (aset ^floats total i (unchecked-float (+ (aget ^floats total i) v)))))))
        acc)
    (and flag (zero? flag)) acc
    (and seen (zero? seen)) part
    :else (assoc acc 0 (if (instance? Float total) (unchecked-float (+ total x)) (+ total x)))))

(defn- seed-mask [state]
  (if (instance? double/1 state)
    (doto (double-array (alength ^doubles state)) (java.util.Arrays/fill 1.0))
    (doto (float-array (alength ^floats state)) (java.util.Arrays/fill (float 1)))))

(defn- advance-block [step release start length]
  (loop [x start i 0]
    (if (= i length) x
      (let [y (step x)]
        (when (pos? i) (release x))
        (recur y (inc i))))))

(defn- replay-block [step start length]
  (loop [states [start]]
    (if (= length (count states)) states
      (recur (conj states (step (peek states)))))))

(defn- execute [gpu step back guarded args dims schedule seed-fn]
  ;; Handles have independent leases, even for results aliasing inputs.
  ;; Own every returned lease before any further transfer or user code.
  (let [live (volatile! #{})
        own (fn [x] (when-not (number? x) (vswap! live conj x)) x)
        release (fn [x] (when-not (number? x) (d/release! x) (vswap! live disj x)))
        upload #(if (number? %) % (own (d/put gpu %)))
        fetch #(if (number? %) % (d/fetch %))]
    (try
      (let [[initial & fixed] (mapv upload args)
            advance #(own (apply step % (concat fixed dims)))
            pull (fn [[dy total] x]
                   (let [outputs (mapv own (apply back x (concat fixed dy dims)))
                         [dx & parts] (ports guarded outputs)
                         gs (mapv #(mapv fetch %) parts)]
                     (run! release (concat [x (first outputs)] dy (mapcat identity parts)))
                     [dx (if total (mapv accumulate! total gs) gs)]))
            [last-state starts]
            (reduce (fn [[x starts] n]
                      [(advance-block advance release x n) (conj starts [x n])])
                    [initial []] (checkpoint/block-lengths schedule))
            terminal (fetch last-state)
            _ (release last-state)
            seed (seed-fn (if (instance? double/1 terminal) (aclone ^doubles terminal) (aclone ^floats terminal)))
            _ (when-not (and (= (d/host-dtype seed) (d/host-dtype terminal))
                             (= (java.lang.reflect.Array/getLength seed)
                                (java.lang.reflect.Array/getLength terminal)))
                (throw (ex-info "Terminal cotangent must match state" {:reason :seed})))
            [dx gradients]
            (reduce (fn [acc [x n]]
                      (reduce pull acc (rseq (replay-block advance x n))))
                    [(cond-> [(upload seed)] (first guarded) (conj (upload (seed-mask seed)))) nil] (rseq starts))]
        {:plan schedule :terminal terminal :gradients (into [(fetch (first dx))] (map first) gradients)})
      (finally (run! d/release! @live)))))

(defn load
  "Compile an ordered step and its VJP, or return a pass decline. The first
  input and only output must have the same floating array type and shape.
  Other inputs are fixed. Options are those of device/load.

  Call (run args dimensions steps limits seed-fn) with host primitive arrays
  and scalars, ir/given-sizes order, positive steps, and optional keys
  :max-live-bytes and :max-replays in limits. Returns a budget decline before
  upload, or a plan, host terminal and gradients in floating input order.
  seed-fn takes a private copy of the terminal and returns its cotangent.
  The live limit covers this run's pool capacities, excluding callback work."
  [gpu program options]
  (let [facts (second (ir/validate! program))
        {:keys [guarded declined] vjp :program :as derivative}
        (try (reverse/step-vjp program)
             (catch clojure.lang.ExceptionInfo e
               (if (:declined (ex-data e)) (ex-data e) (throw e))))
        step (when-not declined (d/load gpu program options))
        back (when (fn? step) (d/load gpu vjp options))]
    (cond
      declined derivative
      (not (fn? step)) step
      (not (fn? back)) back
      :else
      (fn [args dimensions steps limits seed-fn]
        (let [dims (vec dimensions)
              [schedule args] (prepare facts step back guarded (vec args) dims steps limits)]
          (if (= :declined (:kind schedule)) schedule
            (execute gpu step back guarded args dims schedule seed-fn)))))))
