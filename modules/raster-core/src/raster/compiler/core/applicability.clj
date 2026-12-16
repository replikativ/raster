(ns raster.compiler.core.applicability
  "Logical subtype membership and method ordering shared by dynamic dispatch
  and specialization. JVM parameter carriers are a separate decision."
  (:require [raster.compiler.core.types :as types]))

(defonce subtype-registry (atom {}))

(defn assignable-from? [^Class parent ^Class child]
  (or (.isAssignableFrom parent child)
      (some (fn [[^Class registered parents]]
              (and (.isAssignableFrom registered child)
                   (some #(.isAssignableFrom parent ^Class %) parents)))
            @subtype-registry)))

(defn narrower? [a b]
  (let [ca (:check-classes a) cb (:check-classes b)]
    (and (not= ca cb)
         (every? true? (map assignable-from? cb ca)))))

(defn- widens-to? [a b]
  (or (= a b) (contains? (get types/numeric-widening a) b)))

(defn- insert-method [ordered entry]
  ;; Widening is a partial order. A pairwise sort comparator with ties
  ;; for incomparable tuples would violate the comparator contract.
  (let [src (:check-classes entry)]
    (if (some types/numeric-widening src)
      (if-some [i (first (keep-indexed
                          (fn [i m]
                            (let [dst (:check-classes m)]
                              (when (and (not= src dst) (every? true? (map widens-to? src dst))) i)))
                          ordered))]
        (into (conj (subvec ordered 0 i) entry) (subvec ordered i))
        (conj ordered entry))
      (conj ordered entry))))

(defn index-methods [entries]
  (let [methods (reduce insert-method [] entries)]
    ;; Preserve the fast loop for tables without logical interfaces.
    (if (some #(some types/abstract-dispatch? (:check-classes %)) methods)
      (vary-meta methods assoc ::logical true)
      methods)))

(defn logical? [methods] (::logical (meta methods)))

(defn select
  "Given applicable methods in existing priority order, prefer subtype
  matches to widening. Keep legacy priority among incomparable maxima."
  [matches classes]
  (let [direct (filterv (fn [m]
                          (every? true? (map #(or (nil? %2) (assignable-from? %1 %2))
                                             (:check-classes m) classes)))
                        matches)
        pool (if (seq direct) direct matches)]
    (first (remove (fn [m] (some #(narrower? % m) pool)) pool))))
