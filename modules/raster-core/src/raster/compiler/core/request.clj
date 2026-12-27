(ns raster.compiler.core.request
  "What one compiler request remembers.

  Passes and validators ask the same question about the same immutable value
  many times. Within one request the definitions do not change, so an answer
  holds until the request ends. Nothing is kept between requests: a
  redefinition or a reload needs no invalidation. Outside of a request every
  question is computed.")

(def ^:dynamic ^:private *answers*
  "{:equal {question answer}, :identical {value {question answer}}}, or nil."
  nil)

(defn start
  "The result of `(f)` in a new request."
  [f]
  (binding [*answers* {:equal (java.util.Collections/synchronizedMap (java.util.HashMap.))
                       :identical (java.util.Collections/synchronizedMap (java.util.IdentityHashMap.))}]
    (f)))

(defn within
  "The result of `(f)` in the current request, or in a new one."
  [f]
  (if *answers* (f) (start f)))

(defn- answer [^java.util.Map answers question compute]
  (let [found (.getOrDefault answers question ::none)]
    (if (identical? ::none found)
      (let [result (compute)] (.put answers question result) result)
      found)))

(defn remember
  "The result of `(compute)`, remembered for equal questions. An exception is not."
  [question compute]
  (if *answers* (answer (:equal *answers*) question compute) (compute)))

(defn remember-of
  "As `remember`, for this very `value`: it is compared by identity, because
  hashing a whole program costs more than most answers. `question` names what is
  asked and everything else the answer depends on."
  [value question compute]
  (if *answers*
    (answer (answer (:identical *answers*) value
                    #(java.util.Collections/synchronizedMap (java.util.HashMap.)))
            question compute)
    (compute)))
