(ns raster.compiler.core.resolved
  "Internal ordered regions. Slots are lexical IDs. A call site denotes an
  already resolved operation, supplied separately by the host. The first
  fragment has strict calls, branches and simultaneous loop carries.
  A [:block body] binding evaluates a scoped expression once. Its return
  supplies the binding, and recur cannot cross that value boundary.
  [:loop slots initial-ids body] binds fresh slots from the surrounding
  scope. A recur targets the nearest enclosing loop or the region entry.")

(defn- check [ok reason form]
  (when-not ok
    (throw (ex-info "Invalid resolved region" {:reason reason :form form}))))

(defn- slot? [x] (and (integer? x) (not (neg? x))))

(defn scalar-literal?
  "The self-evaluating scalar subset shared with the source frontend."
  [x]
  (or (nil? x) (boolean? x) (instance? Long x) (instance? Double x)))

(defn- constant?
  "A literal of the source, or one materialized at a float or int carrier."
  [x]
  (or (scalar-literal? x) (instance? Float x) (instance? Integer x)))

(defn validate!
  "Check every branch before executing any operation. No user predicates
  or callbacks are consulted. Return the sites required by this region."
  [{:keys [params body] :as region}]
  (check (and (= #{:params :body} (set (keys region)))
              (vector? params) (every? slot? params)
              (= (count params) (count (set params)))) :params region)
  (let [sites (volatile! #{})]
    (letfn [(operands [scope ids]
              (check (and (vector? ids) (every? #(contains? scope %) ids)) :operand ids))
            (block [scope arity {:keys [bindings exit] :as b}]
              (check (and (map? b) (= #{:bindings :exit} (set (keys b)))
                          (vector? bindings) (vector? exit)) :block b)
              (let [scope
                    (reduce
                     (fn [s pair]
                       (check (and (vector? pair) (= 2 (count pair))) :binding pair)
                       (let [[id op] pair]
                         (check (and (slot? id) (not (contains? s id))) :definition pair)
                         (check (vector? op) :operation op)
                         (case (first op)
                           :const (check (and (= 2 (count op)) (constant? (second op)))
                                         :literal op)
                           :block (do (check (= 2 (count op)) :operation op)
                                      (block s nil (second op)))
                           :call (do (check (and (= 3 (count op)) (keyword? (second op)))
                                            :operation op)
                                     (operands s (nth op 2))
                                     (vswap! sites conj (second op)))
                           (check false :operation op))
                         (conj s id)))
                     scope bindings)
                    [kind arg yes no] exit]
                (case kind
                  :return (do (check (= 2 (count exit)) :exit exit)
                              (operands scope [arg]))
                  :if (do (check (= 4 (count exit)) :exit exit)
                          (operands scope [arg])
                          (block scope arity yes)
                          (block scope arity no))
                  :loop (let [[_ slots inits body] exit]
                          (check (and (= 4 (count exit)) (vector? slots)
                                      (every? slot? slots) (= (count slots) (count (set slots)))
                                      (not-any? scope slots)) :loop-params exit)
                          (operands scope inits)
                          (check (= (count slots) (count inits)) :loop-init exit)
                          (block (into scope slots) (count slots) body))
                  :recur (do (operands scope arg)
                             (check (and (= 2 (count exit)) (= arity (count arg)))
                                    :carry exit))
                  (check false :exit exit))))]
      (block (set params) (count params) body)
      @sites)))

(defn- check-sites [region targets acceptable?]
  (doseq [site (validate! region)]
    (check (acceptable? (get targets site)) :missing-site site)))

(defn interpret
  "Reference execution. A supplied Var retains late dispatch on every call.
  Tail transitions reuse the host stack. Exceptions propagate in program order."
  [{:keys [params body] :as region} targets arguments]
  (check-sites region targets ifn?)
  (check (= (count params) (count arguments)) :arity arguments)
  (letfn [(run [scope params args body]
            (loop [outer scope slots params header body
                   env (into scope (zipmap params args)) {:keys [bindings exit]} body]
              (let [env (reduce (fn [e [id [op arg ids]]]
                                  (assoc e id (case op
                                                :const arg
                                                :block (run e [] [] arg)
                                                :call (apply (get targets arg) (mapv e ids)))))
                                env bindings)
                    [kind arg yes no] exit]
                (case kind
                  :return (env arg)
                  :if (recur outer slots header env (if (env arg) yes no))
                  :loop (let [[_ ids inits body] exit]
                          (recur env ids body (into env (zipmap ids (mapv env inits))) body))
                  :recur (recur outer slots header (into outer (zipmap slots (mapv env arg))) header)))))]
    (run {} params arguments body)))

(defn- emit* [{:keys [params body]} targets locals]
  (check (and (= (count params) (count locals)) (every? simple-symbol? locals)
              (= (count locals) (count (set locals)))) :locals locals)
  (let [recursive? (volatile! false)
        reserved (set locals)
        fresh #(loop [s (gensym "value__")]
                 (if (reserved s) (recur (gensym "value__")) s))]
    (letfn [(emit [scope recursive? {:keys [bindings exit]}]
              (let [[env forms]
                    (reduce (fn [[env forms] [id [op arg ids]]]
                              (let [local (fresh)
                                    rhs (case op
                                          :const arg
                                          :block (emit env nil arg)
                                          :call (apply list (get targets arg) (mapv env ids)))]
                                [(assoc env id local) (conj forms local rhs)]))
                            [scope []] bindings)
                    [kind arg yes no] exit
                    tail (case kind
                           :return (env arg)
                           :if (list 'if (env arg) (emit env recursive? yes) (emit env recursive? no))
                           :loop (let [[_ slots inits body] exit
                                       names (mapv (fn [_] (fresh)) slots)]
                                   (list 'loop (vec (mapcat vector names (mapv env inits)))
                                         (emit (into env (zipmap slots names)) nil body)))
                           :recur (do (when recursive? (vreset! recursive? true))
                                      (apply list 'recur (mapv env arg))))]
                (if (seq forms) (list 'let forms tail) tail)))]
      ;; Bind the loop only for recursive regions. Keep the ordinary straight
      ;; line path visible to Raster's typed walker.
      (let [scope (zipmap params locals)
            expr (emit scope recursive? body)]
        (if @recursive?
          (list 'loop (vec (mapcat #(vector % %) locals)) expr)
          expr)))))

(defn emit-body
  "Lower to the existing CPU frontend. The compiler supplies trusted call
  symbols and argument locals. The caller owns method and environment guards.
  Returns data only. No expansion, method selection or eval occurs here."
  [region targets locals]
  (check-sites region targets qualified-symbol?)
  (emit* region targets locals))
