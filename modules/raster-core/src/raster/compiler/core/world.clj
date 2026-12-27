(ns raster.compiler.core.world
  "The world: every definition that compiled code can depend on, numbered.

  Clojure's Vars and Raster's method tables are mutable, so there is one
  current world and a revision that counts its changes. What a compiler reads
  of it is a question (`ask`), and the questions with their answers are the
  basis of what it makes. While the revision is the same, so is every answer.
  In a later world the questions are asked again, and only what got another
  answer is made again (`settle`). The words are Klara's: in Klara a world is
  an immutable value, which would replace this namespace.

  A change is made first and counted afterwards. Who takes the revision before
  it reads can therefore not keep an old definition under a new revision.

  A change is counted in a watch, under the monitor of the Var that changed.
  So nothing here waits for a compile and no question is asked there: a change
  only sends the compiled methods that may have read it back to their stubs
  (`raster.core/restore-stub!`), and their next call asks.")

(defonce ^{:doc "Holds the revision. Only `advance!` changes it; others read it with `revision`,
  and a live entry directly, on each of its calls."}
  clock
  (atom 0))

(defonce ^{:private true :doc "How often something was registered."} registered (atom 0))

(defonce ^{:doc "Held by whoever changes the methods of a generic, and by whoever walks or
  compiles one: a compile takes no plan that is being replaced, and no replaced
  plan is published. One lock for all, since one compile runs into others. It is
  taken before the monitor of a Var, never while one is held, and before it is
  taken for a compile, what the compiler consists of is loaded."}
  definitions
  (Object.))

(def ^:private ^:dynamic *derived*
  "[v root] while `put-derived!` puts `root` in the Var `v`, or nil."
  nil)

(defonce ^{:private true :doc "How often a method was made from a template: no change of the world, but an
  answer given before may be another one now."} derivations (atom 0))

(defn revision
  "The number of the current world. The same object until the world changes,
  so that a compiled call compares it with `identical?`."
  []
  @clock)

(defn registrations
  "How often something was registered: a method, an operation, a rule of the
  checker. For who compares the roots of the Vars that it uses itself."
  []
  @registered)

;; ================================================================
;; Readers and changes
;; ================================================================

(defonce ^:private ^{:doc "Var -> weak set of the implementation Vars of the methods that asked about it."}
  readers
  (java.util.WeakHashMap.))

(defn read-by!
  "Remember that the method compiled into `implementation` has this basis."
  [implementation basis]
  (locking readers
    (doseq [v (cons ::any (distinct (map first (keys basis))))]
      (.add ^java.util.Set
       (or (.get ^java.util.Map readers v)
           (let [fresh (java.util.Collections/newSetFromMap (java.util.WeakHashMap.))]
             (.put ^java.util.Map readers v fresh)
             fresh))
       implementation))))

(def ^:private restore-stub!
  ;; raster.core owns the compiled methods, and requires this namespace.
  (delay (requiring-resolve 'raster.core/restore-stub!)))

(defn- count-change!
  "Count a change of `v` and put the stubs of its readers back, of all of them
  also when a watch on one throws. They register again when they are renewed."
  [v]
  (swap! clock inc)
  (when-let [failure (reduce (fn [failure implementation]
                               (try (@restore-stub! implementation) failure
                                    (catch Throwable e (or failure e))))
                             nil
                             (locking readers (some-> ^java.util.Set (.remove ^java.util.Map readers (or v ::any)) vec)))]
    (throw failure)))

(defn advance!
  "Count a registration: a change of the definition or the method table in the
  Var `v`, or without `v` of a declaration that any code may have read. Call it
  after the change. Returns the revision."
  ([] (advance! nil))
  ([v]
   (swap! registered inc)
   (count-change! v)
   (revision)))

(defn- root-changed! [_ v _ root]
  (let [[derived-var derived-root] *derived*]
    (when-not (and (identical? v derived-var) (identical? root derived-root)) (count-change! v))))

(defn put-derived!
  "Make `root` the root of `v` where it follows from definitions counted
  before: compiled code, or a generic with one more method made from its
  template. This is no change of the world."
  [^clojure.lang.Var v root]
  (binding [*derived* [v root]] (alter-var-root v (constantly root))))

(defn derived!
  "Say that a method was made from a template that was counted before."
  []
  (swap! derivations inc))

(defn observe!
  "Count from now on every change of the root of `v`, also one that is no
  registration, such as `def`, `alter-var-root` or `with-redefs`. Unbinding a
  root and `alter-meta!` notify nobody and are not counted. Returns `v`."
  [v]
  (when-not (or (not (var? v)) (contains? (.getWatches ^clojure.lang.Var v) ::root))
    (add-watch v ::root root-changed!))
  v)

;; ================================================================
;; Questions and answers
;; ================================================================

(def ^:dynamic ^:private *asked*
  "An atom of {[Var question] {:answer :again}} while a basis is recorded, or nil."
  nil)

(defn recording
  "The result of `(f)` and its basis, what it asked about the world meanwhile.
  It is no part of an enclosing recording, see `include!`."
  [f]
  (let [asked (atom {})
        result (binding [*asked* asked] (f))]
    [result @asked]))

;; An answer that is this very object: a definition made again from the same
;; text is another one.
(deftype ^:private This [object]
  Object
  (equals [_ other] (and (instance? This other) (identical? object (.-object ^This other))))
  (hashCode [_] (System/identityHashCode object)))

(defn very
  "An answer that equals only an answer with the same object."
  [object]
  (This. object))

(defn include!
  "Record that what is being made uses something with this basis. A question
  with two answers has none that a later world could repeat."
  [basis]
  (when *asked*
    (swap! *asked* (partial merge-with (fn [a b] (if (= (:answer a) (:answer b)) a (assoc a :answer (Object.)))))
           basis))
  nil)

(defn ask
  "What `(read)` gives, a question about the definition in the Var `v`. Its
  answer is `(answer value)`, which `=` compares; without `answer` it is the
  value. It is asked again in the same namespace."
  ([v question read] (ask v question read identity))
  ([v question read answer]
   (if-not *asked*
     (read)
     (let [_ (observe! v)
           value (read)
           scope *ns*]
       (include! {[v question scope] {:answer (answer value)
                                      :again #(binding [*ns* scope *asked* nil] (answer (read)))}})
       value))))

(defn read-value!
  "The value of `v` for code that holds it. A `def` that makes the Var dynamic
  changes what a read of it means, with the same value too. Code that is kept
  by its revision alone, without a basis, relies on the change being counted."
  [^clojure.lang.Var v]
  (observe! v)
  (ask v :value #(.getRawRoot v) #(vector (very %) (.isDynamic v))))

(defn unsettle!
  "Record that what is being made holds for this world only: what it depends
  on is not all asked."
  []
  (include! {[::any ::always] {:answer true :again (constantly false)}}))

(defn holds?
  "Whether every question of `basis` has the answer it had. One that fails now
  has another."
  [basis]
  (every? (fn [{:keys [answer again]}] (try (= answer (again)) (catch Exception _ false))) (vals basis)))

;; ================================================================
;; What is made in one world
;; ================================================================

(def ^:private attempts 8)

(defn current?
  "Whether something settled was settled in the current world."
  [made]
  (identical? (:revision made) (revision)))

(defn renewed
  "`made` for the current world if its basis holds in it, else nil. To ask may
  make a method from a template and so change what was asked before: the
  answers count only if nothing was made or changed between them."
  [made]
  (loop [n 0]
    (let [now (revision) derived @derivations]
      (cond (identical? now (:revision made)) made
            (= n attempts) nil
            (not (holds? (:basis made))) nil
            (and (identical? now (revision)) (= derived @derivations)) (assoc made :revision now)
            :else (recur (inc n))))))

(defn settle
  "What `(make)` gives in one world, as {:result :basis :revision}: `made`,
  what an earlier world gave or nil, if its basis holds, and else what `make`
  gives now. That world is current at some time during this call. Nothing is
  returned that read two worlds. `make` runs again when a definition it read
  changed meanwhile, at most 8 times in all, and what it throws then is thrown."
  [made make]
  (loop [made made, failure nil, n 0]
    (or (when made (renewed made))
        (if (= n attempts)
          (throw (or failure (ex-info "Definitions keep changing while they are compiled"
                                      {:reason :unstable-definitions})))
          (let [now (revision)
                derived @derivations
                [made failure] (try (let [[result basis] (recording make)]
                                      ;; Without a revision the answers are asked again.
                                      [{:result result :basis basis
                                        :revision (when (= derived @derivations) now)} nil])
                                    (catch Throwable e
                                      ;; A failure in the middle of a change is no answer.
                                      (when (identical? now (revision)) (throw e))
                                      [nil e]))]
            (recur made failure (inc n)))))))
