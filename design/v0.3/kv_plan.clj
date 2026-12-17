(ns kv-plan
  "A fixed route through immutable KV chunks. Each layer appends a packed
  [token, K/V, channel] block and computes causal attention for the new rows."
  (:require [command-plan :as plan]))

(defn checked [ok reason]
  (when-not ok (throw (ex-info "Invalid KV operation" {:declined reason}))))

(defn page [layer block] (keyword (str "kv" layer "_" block)))
(defn result [layer] (keyword (str "attention" layer)))

(defn schedule [layers width lengths]
  (checked (and (pos-int? layers) (pos-int? width) (vector? lengths) (seq lengths)
                (every? pos-int? lengths)
                (<= (*' 3 layers width (reduce +' lengths)) Integer/MAX_VALUE)) :shape)
  (let [last-block (dec (count lengths))
        n (peek lengths)
        fp (fn [size] {:elements size :dtype :float})
        values (into {:qkv (fp (* layers n 3 width))}
                     (concat (for [l (range layers) [b size] (map-indexed vector lengths)]
                               [(page l b) (fp (* size 2 width))])
                             (for [l (range layers)] [(result l) (fp (* n width))])))
        commands (vec (mapcat (fn [l]
                                (let [p (page l last-block) y (result l)]
                                  [{:op p :reads [:qkv] :write p}
                                   {:op y :reads (into [:qkv] (map #(page l %) (range (count lengths))))
                                    :write y}]))
                              (range layers)))]
    (plan/schedule
     {:values values
      :inputs (into [:qkv] (for [l (range layers) b (range last-block)] (page l b)))
      :commands commands :exports (mapv :write commands)})))

(defn suffix [cached prompt]
  (checked (and (vector? prompt) (seq prompt) (vector? cached)
                (< (count cached) (count prompt))
                (= cached (subvec prompt 0 (count cached)))) :prefix)
  (subvec prompt (count cached) (dec (count prompt))))
