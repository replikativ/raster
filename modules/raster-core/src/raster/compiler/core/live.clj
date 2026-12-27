(ns raster.compiler.core.live
  "Live entries: compiled code that follows the definitions it was made from.

  An entry is a function. Its code was prepared in one world
  (`raster.compiler.core.world`) and is called without further checks while
  that world lasts. In a later world the entry first asks whether the basis of
  the code still holds, and prepares it again if not. The arguments are
  evaluated once, before any of this.

  A call uses the code it entered with until it returns. A definition that
  changes meanwhile is seen by the next call."
  (:require [raster.compiler.core.world :as world])
  (:import (clojure.lang Atom)
           (java.util.concurrent.atomic AtomicReference)))

(deftype ^:private Prepared [revision made function])

(defn- prepared [{:keys [revision result] :as made}]
  (Prepared. revision made (:fn result)))

(defn- newer [^Prepared a ^Prepared b]
  (if (< (long (.-revision a)) (long (.-revision b))) b a))

(defmacro ^:private latest
  "The `field` of the Prepared in `state` if it is of the current world, else of
  `(renew)`. The check of every call: two volatile reads, without a call."
  [field state clock renew]
  `(let [^Prepared last# (.get ~state)
         ^Prepared now# (if (identical? (.-revision last#) (.deref ~clock)) last# (~renew))]
     (~field now#)))

(defn start
  "Start an entry. `(prepare last)` returns a map with the function to call
  under :fn, and anything else worth keeping. It asks the world for what it
  reads. `last` is the map it returned before, nil the first time. What it
  throws, the call throws, and the next call prepares again. Returns
  {:entry f :now g}, where `(g)` is the map that a call would use."
  [prepare]
  (let [^Atom clock world/clock
        state (AtomicReference. (prepared (world/settle nil #(prepare nil))))
        renew (fn []
                (let [made (.-made ^Prepared (.get state))
                      fresh (prepared (world/settle made #(prepare (:result made))))]
                  ;; Another thread may have come further meanwhile.
                  (.accumulateAndGet state fresh (reify java.util.function.BinaryOperator
                                                   (apply [_ a b] (newer a b))))
                  fresh))]
    {:now #(:result (latest .-made state clock renew))
     :entry (fn live
              ([] ((latest .-function state clock renew)))
              ([a] ((latest .-function state clock renew) a))
              ([a b] ((latest .-function state clock renew) a b))
              ([a b c] ((latest .-function state clock renew) a b c))
              ([a b c d] ((latest .-function state clock renew) a b c d))
              ([a b c d e] ((latest .-function state clock renew) a b c d e))
              ([a b c d e f] ((latest .-function state clock renew) a b c d e f))
              ([a b c d e f g] ((latest .-function state clock renew) a b c d e f g))
              ([a b c d e f g h] ((latest .-function state clock renew) a b c d e f g h))
              ([a b c d e f g h & more]
               (apply (latest .-function state clock renew) a b c d e f g h more)))}))
