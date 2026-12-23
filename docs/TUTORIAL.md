# Programming Transformer Weights in Minsky: A Hands-On Tutorial

Welcome to **Minsky** (`.msk`).

Most machine-learning frameworks treat a Transformer's weights as an opaque sea of floating-point numbers found by gradient descent. Minsky flips that relationship upside down: **a Minsky program is a typed, homoiconic Lisp program that compiles directly into standard HuggingFace `Qwen3ForCausalLM` (`BF16` `.safetensors`) weights**—with **zero gradient descent, zero Python, and zero runtime interpreter**.

When you run a model compiled by `minskyc`, there is no sidecar VM executing your code. Standard matrix multiplications, `RMSNorm`, `RoPE` + `QK-RMSNorm` `Softmax` Self-Attention, and `SwiGLU` MLPs *are* your program.

This tutorial takes you step by step from the core geometric mental model to building standalone weight-synthesized Transformers, inspecting their internal residual trajectories with X-Ray, and surgically grafting typed symbolic circuits into a pretrained `Qwen/Qwen3-4B` model—either by orthogonal width extension or strictly in-place ($\Delta\text{Params} = 0$) via Generalized Schur-Complement Evacuation (`G-Schur`).

---

## 1. The Mental Model: Types as Geometry, Layers as Clock Cycles

To write fluent Minsky code, keep three physical correspondences in mind:

```mermaid
flowchart LR
    H0["Residual Bus h_L in R^d"] --> LN1["input_layernorm"]
    LN1 --> ATTN["(:attn ...) — Parallel GQA Heads (RoPE + QK + OV)"]
    H0 --> ADD1(("+"))
    ATTN --> ADD1
    ADD1 --> HPA["Post-Attn Bus h_pa"]
    HPA --> LN2["post_attention_layernorm"]
    LN2 --> MLP["(:mlp ...) — Parallel SwiGLU Gates, Tables, Rotations, Splines"]
    HPA --> ADD2(("+"))
    MLP --> ADD2
    ADD2 --> H1["Next Layer Bus h_{L+1}"]
```

1. **The Residual Stream Is a Typed Register Bus ($\mathbb{R}^{d_{\text{model}}}$)**:
   - Instead of RAM addresses, variables (**slots** in `defschema`) occupy **mutually orthogonal subspaces** of the residual vector $h_t \in \mathbb{R}^{d_{\text{model}}}$ at each token position $t$.
   - Because orthogonal subspaces have zero inner product ($U_A^\top U_B = 0$), slot `A` and slot `B` coexist in the same residual vector without interfering.
2. **Types (`Charts`) Define Subspace Geometry**:
   - In Minsky, a data type is not just a tag—it defines the **geometric manifold** of vectors inside a slot's subspace: vertices of a regular simplex (`defsimplex`), correlated clusters on a metric polytope (`defpolytope`), points on planar $SO(2)^m$ circles (`defcycle`), a continuous 1D interval (`defscalar`), a Johnson-Lindenstrauss sphere (`defenum`), or an arbitrary runtime unit vector (`defsymbol`).
3. **`opt` (`Maybe`) Slots Use a Pointed Dual-Cone**:
   - A required slot `(req s Chart)` uses $k = \dim(\text{Chart})$ columns and always holds a value.
   - An optional slot `(opt s Chart)` uses $1 + k$ columns: `Nothing` is the **zero vector** $0 \in \mathbb{R}^{1+k}$, while `Just v` places $\frac{1}{\sqrt{2}}$ on a dedicated presence axis $c_0$ and $\frac{1}{\sqrt{2}} v$ on the $k$ intrinsic axes. That extra presence axis lets linear readers distinguish `Nothing` ($c_0 = 0$) from every `Just` pole ($c_0 = 1$) cleanly after `RMSNorm`.
4. **Each Layer Executes Two Parallel Hardware Phases**:
   - **Phase A `(:attn ...)`**: moves information *across token positions* ($t_k \le t_q$). If no key matches, the query automatically parks on the `t = 0` attention sink where the value projection is zero, producing `Nothing` ($0$).
   - **Phase B `(:mlp ...)`**: transforms slots *within each token position* in parallel using SwiGLU neurons.

---

## 2. Your First Standalone Transformer: A Symbolic Variable Store & XOR Evaluator

Let's build a complete 2-layer `Qwen3ForCausalLM` model from scratch that evaluates expressions over mutable variable bindings:

- `"x=1 y=0 ; x^y"` $\to$ `"1"`
- `"x=1 y=1 ; x^y"` $\to$ `"0"`
- `"x=1 y=0 x=0 ; x^y"` $\to$ `"0"` *(later binding `x=0` shadows earlier `x=1`!)*
- `"x=1 y=0 ; x^x"` $\to$ `"0"`

Save the following 65-line program as `hello_xor.msk`:

```lisp
;; hello_xor.msk — 2-Layer Symbolic Variable Store & XOR Circuit
(defmodule HelloXor
  (:target qwen3-dense
    :vocab-size 32
    :d-model 128
    :num-layers 2
    :num-heads 4
    :num-kv-heads 2
    :head-dim 64
    :intermediate-size 256))

;; 1. Geometric Charts
(defsimplex TokRole (Filler Bind EvalXor))
(defsimplex Bit2    (B0 B1))
(defsymbol  VarSym  (:dim 8))

;; 2. Orthogonal Residual Frame Schema
(defschema
  (req role     TokRole :gain 1.2)
  (opt bindVar  VarSym  :gain 1.2)
  (opt bindVal  Bit2    :gain 1.2)
  (opt lhsVar   VarSym  :gain 1.2)
  (opt rhsVar   VarSym  :gain 1.2)
  (opt lhsBit   Bit2    :gain 1.4)
  (opt rhsBit   Bit2    :gain 1.4)
  (opt outBit   Bit2    :gain 2.0 :when (pole= role EvalXor)))

;; 3. Vocabulary & Unembedding
(defvocab
  (:bos "<bos>" :default ((role Filler)))
  (("0" "1" ";") ((role Filler)))
  ("x=0" ((role Bind) (bindVar (@sym "x")) (bindVal B0)))
  ("x=1" ((role Bind) (bindVar (@sym "x")) (bindVal B1)))
  ("y=0" ((role Bind) (bindVar (@sym "y")) (bindVal B0)))
  ("y=1" ((role Bind) (bindVar (@sym "y")) (bindVal B1)))
  ("x^y" ((role EvalXor) (lhsVar (@sym "x")) (rhsVar (@sym "y"))))
  ("x^x" ((role EvalXor) (lhsVar (@sym "x")) (rhsVar (@sym "x")))))

(defunembed
  (:slot outBit :scale 24.0 ((B0 "0") (B1 "1"))))

;; 4. Associative Truth Table (Envelope-Verified Dual-Cone SwiGLU Table)
(deftable XorTable (:key (Bit2 Bit2) :val Bit2)
  ((B0 B0) B0)
  ((B0 B1) B1)
  ((B1 B0) B1)
  ((B1 B1) B0))

;; Layer 0: Parallel 2-Head Bilinear QK Unification (`sym=`) with Nearest-Write Shadowing
(layer 0
  (:attn
    (init-when (pole= role EvalXor) lhsBit
      (attend :match   (and (pole= role Bind) (sym= lhsVar bindVar))
              :where   (nearest :slope 2.5)
              :extract (slot bindVal)
              :sharp   16.0))
    (init-when (pole= role EvalXor) rhsBit
      (attend :match   (and (pole= role Bind) (sym= rhsVar bindVar))
              :where   (nearest :slope 2.5)
              :extract (slot bindVal)
              :sharp   16.0)))
  (:mlp
    (clear lhsVar rhsVar)))

;; Layer 1: Multi-Key SwiGLU Lookup into Dependent Fiber `outBit`
(layer 1
  (:attn)
  (:mlp
    (init-when (and (pole= role EvalXor) (just? lhsBit) (just? rhsBit))
      outBit
      (lookup XorTable (lhsBit rhsBit)))
    (clear lhsBit rhsBit)))
```

### Walking Through the Code

1. **`(defsymbol VarSym (:dim 8))` & Reynolds Parametricity**:
   - Notice that `XorTable` knows nothing about variable names `"x"` or `"y"`.
   - `VarSym` is a **polymorphic symbol chart** ($\forall a$). Tokens initialize it with deterministic spherical hashes `(@sym "x")` and `(@sym "y")`.
   - Minsky's typechecker enforces **Reynolds Parametricity**: you are *forbidden* from pattern-matching on a `defsymbol` inside an MLP lookup table or unembedding (`ReynoldsParametricityError`). You can only compare two symbols via bilinear QK inner product `(sym= lhsVar bindVar)` inside `(:attn ...)` or copy them linearly. As a result, the compiled attention circuit generalizes to *any* symbol vector on $S^7$ without enumerating variable names in MLP weights.
2. **`(:where (nearest :slope 2.5))`**:
   - When `"x=1 y=0 x=0 ; x^y"` contains two bindings for `"x"`, both match `(sym= lhsVar bindVar)`.
   - `:where (nearest :slope 2.5)` synthesizes a monotone recency kernel over non-wrapping RoPE planes so the closer token `x=0` wins softmax competition over the earlier `x=1`.
3. **Liveness Reclamation with `(clear ...)`**:
   - Once Layer 0 `(:attn ...)` has read `lhsVar` and `rhsVar`, Layer 0 `(:mlp ...)` executes `(clear lhsVar rhsVar)`, zeroing their projections so downstream slots can reuse their residual dimensions.
4. **Dependent Fiber `(:when (pole= role EvalXor))`**:
   - Declaring `(opt outBit Bit2 :gain 2.0 :when (pole= role EvalXor))` tells the compiler that `outBit` only exists on `EvalXor` tokens. Every read or write of `outBit` is statically checked to carry `(pole= role EvalXor)` in its guard.

### Compiling, Running, and X-Raying `hello_xor.msk`

Create a small test suite `hello_xor_suite.json`:

```json
{
  "name": "HelloXorTutorialSuite",
  "cases": [
    { "tokens": ["x=1", "y=0", ";", "x^y"], "expected": "1" },
    { "tokens": ["x=1", "y=1", ";", "x^y"], "expected": "0" },
    { "tokens": ["x=1", "y=0", "x=0", ";", "x^y"], "expected": "0" },
    { "tokens": ["x=1", "y=0", ";", "x^x"], "expected": "0" }
  ]
}
```

Now typecheck, compile to `BF16` `.safetensors`, and inspect the physical residual stream with `--xray`:

```bash
# 1. Static geometric typecheck & table minimax-margin verification
minskyc check hello_xor.msk

# 2. Synthesize BF16 Qwen3ForCausalLM checkpoint + physical symbol atlas
minskyc build hello_xor.msk --out /tmp/hello_xor_ckpt --test-suite hello_xor_suite.json

# 3. Reload BF16 weights from disk and trace every slot layer-by-layer
minskyc verify --ckpt /tmp/hello_xor_ckpt --suite hello_xor_suite.json --xray
```

`--xray` decodes the actual `BF16` hidden states at every layer against the exported `symbols.safetensors` dual basis (`c0` is the optional presence coordinate, followed by the winning pole and cosine score):

```text
  [X-Ray Trace] tokens = <bos> x=1 y=0 ; x^y
  --- After Layer 0 ---
    bindVal         -> t1(x=1):c0=1.00,B1:1.00 | t2(y=0):c0=1.00,B0:1.00
    bindVar         -> t1(x=1):c0=1.00,sym_norm=1.00 | t2(y=0):c0=1.00,sym_norm=1.00
    lhsBit          -> t4(x^y):c0=1.00,B1:1.00
    rhsBit          -> t4(x^y):c0=1.00,B0:1.00
    role            -> t1(x=1):c0=1.00,Bind:1.00 | t2(y=0):c0=1.00,Bind:1.00 | t3(;):c0=1.00,Filler:1.00 | t4(x^y):c0=1.00,EvalXor:1.00
  --- After Layer 1 ---
    bindVal         -> t1(x=1):c0=1.00,B1:1.00 | t2(y=0):c0=1.00,B0:1.00
    bindVar         -> t1(x=1):c0=1.00,sym_norm=1.00 | t2(y=0):c0=1.00,sym_norm=1.00
    lhsVar          -> t4(x^y):c0=1.69,sym_norm=1.69
    outBit          -> t4(x^y):c0=1.01,B1:1.01
    role            -> t1(x=1):c0=1.00,Bind:1.00 | t2(y=0):c0=1.00,Bind:1.00 | t3(;):c0=1.00,Filler:1.00 | t4(x^y):c0=1.00,EvalXor:1.00
```

At Layer 0, `t4(x^y)` fetches `lhsBit = B1` from `t1(x=1)` and `rhsBit = B0` from `t2(y=0)` while `(clear lhsVar rhsVar)` zeroes `lhsVar` and `rhsVar`. At Layer 1, `XorTable` maps `(B1, B0) -> B1` into `outBit` (notice how `lhsVar` also lights up at Layer 1 in the raw physical atlas dump because the liveness allocator physically reused `lhsVar`'s reclaimed columns for `outBit`!).

---

## 3. Tour of the 6 Geometric Chart Families

Choosing the right chart lets you replace brute-force lookup tables with compact, exact geometric operators. You can see all of these working together in [`examples/geometric_primitives.msk`](../examples/geometric_primitives.msk).

### 3.1 `defsimplex` — Unordered Categorical Types
Embeds $K$ poles as vertices of a regular $(K - 1)$-simplex in $\mathbb{R}^{K - 1}$ with uniform pairwise cosine $-\frac{1}{K - 1}$:
```lisp
(defsimplex Digit10 (D0 D1 D2 D3 D4 D5 D6 D7 D8 D9))
(defsimplex Year100 (range-poles "Y" 0 99 :pad 2)) ; generates Y00 .. Y99
```
Best for small-to-medium discrete enums and multi-key `deftable` inputs.

### 3.2 `defpolytope` — Hierarchical Metric Clusters
Embeds poles on $S^{D - 1}$ with prescribed within-cluster cosine correlations, statically verified for positive semi-definiteness (`NonPSDPolytopeError`) and full metric rank (`PolytopeRankCollapseError`):
```lisp
(defpolytope RoleTag (:dim 7)
  (OtherTok PrepMarker MainSubject DistractorEntity
   EventVerb YearKeyword CenturyDigitTok TensCursorTok)
  (:cluster 0.45 (MainSubject DistractorEntity))
  (:cluster 0.70 (CenturyDigitTok TensCursorTok)))
```

### 3.3 `defcycle` — Cyclic Groups $\mathbb{Z}_N$ on $SO(2)^m$ Planes
Embeds cyclic data (weekdays, modular counters, clock phases) on $m$ orthogonal 2D planes. Repeating a period (such as `(:periods (7 7))`) automatically assigns fundamental ($k = 1$) and 2nd-harmonic ($k = 2$) frequencies to widen pole margins while preserving exact $2m$-neuron planar matrix rotation:
```lisp
(defcycle Weekday7 (:periods (7 7)) (Mon Tue Wed Thu Fri Sat Sun))

;; Inside (:mlp ...): compiles to an exact 2x2 harmonic rotation matrix (zero lookup table!)
(init-when (just? fetchedDay) outDay (rotate fetchedDay 3))  ; Wed + 3 -> Sat
(init-when (just? fetchedDay) outDay (rotate fetchedDay -2)) ; Tue - 2 -> Sun
```

### 3.4 `defscalar` — Continuous 1D Numbers (`slide` & `spline`)
Normalizes a real interval `[:lo, :hi]` linearly onto $[-1, +1]$ and supports affine transforms `(slide ...)` as well as compile-time error-verified piecewise-linear SwiGLU splines:
```lisp
(defscalar MeterVal (:lo -4.0 :hi 8.0))

;; Layer 0 (:mlp ...): affine map y = 2.0 * x + 1.0
(init-when (pole= mode QueryScalar) meterSlid
  (slide meterIn :scale 2.0 :shift 1.0))

;; Layer 1 (:mlp ...): piecewise-linear clamp(u, 0.0, 4.0) solved to <= 0.04 error in BF16!
(init-when (and (pole= mode QueryScalar) (just? meterSlid)) outMeter
  (spline meterSlid ((-4.0 0.0) (0.0 0.0) (4.0 4.0) (8.0 4.0)) :max-error 0.04))
```
Under the hood, `spline` synthesizes a **Zero-On Guard Annihilator** ($\Psi_{\text{zero-on}}(x) \equiv 0$ when the guard holds, $\le -m_{\text{veto}}$ when inactive), ensuring zero knot-position shift on active tokens and zero hinge leakage on inactive tokens.

### 3.5 `defenum` vs `defsymbol` — Static JL Dictionaries vs Runtime Variables
- Use **`defenum`** when all possible poles are known at compile time and you want compact spherical Johnson-Lindenstrauss codes usable in `deftable` keys/values:
  ```lisp
  (defenum PersonId (:max-entries 32 :min-margin 0.40)
    (AlanTuring AlbertEinstein MarieCurie RichardFeynman))
  ```
- Use **`defsymbol`** when values represent open-ended runtime identifiers unified dynamically in attention via `(sym= qSlot kSlot)`:
  ```lisp
  (defsymbol VarSym (:dim 10))
  ```

### 3.6 Pinning a Slot to an External `.safetensors` Subspace (`:in-span`)
If you already discovered a physical subspace in an external model or interpretability atlas, bind a Minsky slot directly to that orthonormal basis tensor:
```bash
minskyc init-atlas --d-model 128 --specs L0.weekday_span:5 --out data/pinned_weekday_atlas.safetensors
```
```lisp
(defatlas ExtAtlas "data/pinned_weekday_atlas.safetensors")

(defschema
  (opt fetchedDay Weekday7 :gain 1.4 :in-span (:atlas ExtAtlas "L0.weekday_span")))
```
`minskyc check` verifies tensor shape, $U^\top U = I$ orthonormality, and principal-angle disjointness against all other pinned slots at compile time.

---

## 4. Essential Rules of Hardware Execution & Typestate

Minsky's static verifier catches physical circuit bugs at compile time—before a single weight tensor is allocated. Here are the four rules you will encounter most often:

### Rule 1: `(:attn)` $\to$ `(:mlp)` Is Sequential, Sibling `:mlp` Statements Are Parallel
Inside a single `(layer k ...)`:
- Slots initialized in `(:attn ...)` **can** be read immediately in `(:mlp ...)` of the **same** layer `k`.
- All statements inside `(:mlp ...)` read the **same** post-attention `RMSNorm` vector in parallel. Writing a slot and reading it in the *same* `(:mlp ...)` is a physical race hazard and is rejected (`ParallelSublayerHazardError` / `UninitializedSlotReadError`):

```lisp
;; WRONG: `step1` and `step2` execute in the same parallel SwiGLU bank!
(:mlp
  (init step1 (copy rawIn))
  (init step2 (map-poles step1 ((A B) (B A))))) ; ERROR: ParallelSublayerHazardError!

;; RIGHT: move the dependent read to `(layer (+ k 1) ...)`
```

### Rule 2: Parallel SwiGLU Branches *Sum* — `match` Arms Must Be Mutually Disjoint
Unlike sequential `if / else if / else` in CPU languages, every arm of a `(match ...)` compiles into parallel SwiGLU neurons whose outputs add into the residual stream. If two arms writing the same slot could fire simultaneously, their vectors would superpose (`NonDisjointMatchArmsError`). Always make fallback guards explicitly disjoint with `(nothing? ...)`:

```lisp
;; Disjoint priority mux: prefer `infixArgSrc`, fall back to `delimArgSrc`
(match
  ((just? infixArgSrc)                              (init argSrc (copy infixArgSrc)))
  ((and (nothing? infixArgSrc) (just? delimArgSrc)) (init argSrc (copy delimArgSrc))))
```

### Rule 3: `init` vs `replace` vs `accum` + Sharding Large Tables
- `(init slot expr)` / `(init-when guard slot expr)`: writes to a currently uninitialized (or previously `clear`ed) `opt` slot.
- `(replace slot expr)` / `(replace-when guard slot expr)`: erases the old projection of a live slot under `guard` and writes the new value in a single SwiGLU sub-layer.
- `(lookup-shard (shardIdx numShards) Table key)`: splits a large associative table across consecutive layers using `init-when` on shard `0` and `accum-when` on shards `1 .. numShards-1` (see Layers 3–4 of [`examples/bio_year_standalone.msk`](../examples/bio_year_standalone.msk)).

### Rule 4: Reusable Multi-Phase Components (`defcircuit` & `defmacro`)
- Use `(defcircuit name (params...) (:attn ...) (:mlp ...))` + `(expand-circuit name args...)` to package an attention-plus-MLP pattern such as trigram entity assembly:
  ```lisp
  (defcircuit assemble-trigram-entity (curr prev2 prev1 out-ent lex-tbl)
    (:attn
      (init prev1 (attend :match any-token :where (at-offset 1) :extract (slot curr) :sharp 16.0))
      (init prev2 (attend :match any-token :where (at-offset 2) :extract (slot curr) :sharp 16.0)))
    (:mlp
      (init out-ent (lookup-opt lex-tbl (prev2 prev1 curr)))))
  ```
- Use quasiquoted Lisp macros `(defmacro name (args...) `(... ,arg ...))` to build higher-level relational DSLs—just like the standard FFI library [`std/ffi.msk`](../std/ffi.msk).

---

## 5. Surgical Grafting into a Pretrained LLM (`defgraft` on `Qwen/Qwen3-4B`)

Beyond compiling standalone models from scratch, Minsky can link deterministic multi-layer symbolic circuits **directly into a pretrained LLM** (such as `Qwen/Qwen3-4B`) while preserving the host model's fluent natural-language and multi-genre capabilities. See [`examples/general_ffi_qwen3.msk`](../examples/general_ffi_qwen3.msk) for a complete production example.

A `(defgraft ...)` module bridges host representations and guest circuits in three phases:

```lisp
(include "../std/ffi.msk")

(defgraft GeneralFFIQwen3
  (:host "Qwen/Qwen3-4B"
   :host-layers (18 20 31 32 33 34 35)
   :mode (:extend-width 184))) ; or (:schur-inplace :auto) for zero added parameters!

(defprobes "data/general_ffi_probes.json")
```

### Phase I: Early Lexical Enrichment & Local Chart Digitization (`at-host-layer`)
1. **`(enrich-lex ...)`** (early lexical depth, $\le 35\%$ of host layers): injects contrastive trait directions or donor entity deltas into novel lexical spans so the host's own downstream layers reason compositionally about new entities (e.g., mapping `"Virelia"` to `"Estonia"`'s geographic manifold so the host natively answers `"Tallinn"` and `"Estonian"`!).
2. **`(read-local-chart ...)`**: calibrates a regularized ridge probe (using closed-form Generalized Cross-Validation when `:lambda` is omitted) from `(defprobes "...")` and compiles a thresholded CMOS SwiGLU digitizer that snaps noisy host activations onto clean pointed-cone guest poles:
   ```lisp
   (at-host-layer 16
     (read-local-chart svcLex    Service4        "ffi_svc_lex")
     (read-local-chart arrowDir  ArrowDir2       "ffi_arrow_dir")
     (read-local-chart personLex FictionalPerson "ffi_person_lex"))

   (at-host-layer 30
     (read-local-chart domainKind QueryDomain2 "ffi_domain_kind"
       :lock-poles ((DomBio ffiPerson) (DomPort argSrc)) :emits-clock t)
     (read-local-chart ffiCursor  CursorStep   "ffi_cursor"
       :lock-any (ffiPerson argSrc) :require-clock t))
   ```

> **Causal-Prefix Determinism Tip**: In any causal Transformer, two calibration sentences in `probes.json` that share an identical BPE token prefix `ids[0..=t]` produce *identical* hidden states at position `t`. Always run `minskyc check-probes your_graft.msk --host Qwen/Qwen3-4B` first—it statically catches prefix label conflicts (`CausalPrefixLabelConflictError`) in `< 0.1s`!

### Phase II: Relational Dereference (`@std/ffi.msk` Topologies)
Once local lexical/syntactic charts are digitized onto the guest bus, `@std/ffi.msk` macros route arguments across arbitrary word orders (Python keyword args, inverted JSON keys, prose `From X to Y` vs `To Y from X`, arrows `A -> B` vs `B <- A`, and cross-sentence `"He"/"She"` pronoun coreference):

```lisp
(layer 0 ; Host Layer 18
  (:attn
    (bind-after-delimiter delimRole svcLex boundRole)
    (bind-infix-frame-attn arrowDir svcLex localArrow prevSvc)
    (deref-unify-trait pronGender personGender personLex pronPerson))
  (:mlp
    (bind-infix-frame-mlp ArrowLR ArrowRL localArrow prevSvc svcLex frameSrc frameDst)))
```

### Phase III: Multi-Layer Symbolic ALU & Full-Vocab Answer-Fiber Export
Late guest layers (`L31..L35`) execute exact multi-step symbolic computation—such as a 3-digit decimal ripple-carry adder computing `birth_year + lifespan = death_year` across `Century3`, `Digit10`, and `CarryBit` tables—and export the result directly into the host's unembedding fiber:

```lisp
(layer 6 ; Host Layer 35
  (:attn)
  (:mlp
    (match
      ((and (pole= domainKind DomBio) (pole= ffiCursor CurOnes))
       (init outDigit (copy finalOnes)))
      ((and (pole= domainKind DomPort) (just? argSrc) (just? argDst))
       (init outDigit (lookup AsymmetricPortPolicy (argSrc argDst ffiCursor))))))
  (:export-host (:to-answer-fiber (:tokens ("0" "1" "2" "3" "4" "5" "6" "7" "8" "9")) :scale 44.0) outDigit))
```

### Choosing a Grafting Memory Mode (`--mode`)

`minskyc graft` supports three memory modes for the exact same `.msk` program without changing a single line of circuit logic:

| Mode Flag / Header | Parameter Delta | Tensor Shapes | How It Works & When to Use |
| :--- | :---: | :---: | :--- |
| `--mode extend`<br>`(:extend-width N \| :auto)` | $+\Delta\text{Params}$ | Widened `d_model`, uniform padded `heads` & `inter` | **Default**. Allocates strictly orthogonal new residual coordinates ($0.00000\%$ host overlap, near-zero out-of-scope KL divergence). Best when minor width growth is acceptable. |
| `--mode schur`<br>`(:schur-inplace N \| :auto)` | **$\Delta\text{Params} = 0$** | **100% Unmodified** (`2560 / 9728 / 32 / 8`, `tie_word_embeddings=true`) | **Zero-Parameter-Growth G-Schur Evacuation**. Actively vacates and compensates def-use-scoped residual dark fibers, lowest-curvature SwiGLU MLP channels (Wick prior + rank-1 OBS + Woodbury refit), and packed multi-Q-head GQA KV-groups in-place. Best when strict architecture/shape compatibility is required. |
| `--mode overlay`<br>`(:overlay-scope :null-dim N)` | $+\text{lm\_head}$ (if untied) | Fixed `d_model`, appended `heads` & `inter` | **Experimental Ablation**. Passively embeds guest slots into the minimum-energy dark fiber without G-Schur channel/reader evacuation; guarded by Layer X-Ray leak checks. |

```bash
# 1. Link with default exact orthogonal width extension
minskyc graft examples/general_ffi_qwen3.msk \
  --host Qwen/Qwen3-4B \
  --mode extend \
  --save-ckpt /tmp/qwen3_graft_extend \
  --eval-suite examples/tests/general_ffi_4suites.json

# 2. Link strictly in-place (\Delta Params == 0, exact Qwen3-4B shapes) via 3-Space G-Schur
minskyc graft examples/general_ffi_qwen3.msk \
  --host Qwen/Qwen3-4B \
  --mode schur \
  --save-ckpt /tmp/qwen3_graft_schur \
  --eval-suite examples/tests/general_ffi_4suites.json

# 3. Trace live slot activations token-by-token on any custom prompt
minskyc graft examples/general_ffi_qwen3.msk \
  --host Qwen/Qwen3-4B \
  --mode schur \
  --xray-prompt "Mirela Vost worked in Vienna. She died in the year 202"
```

---

## 6. Where to Go Next

- **Complete Language & CLI Reference**: [`docs/LANGUAGE_SPEC.md`](./LANGUAGE_SPEC.md)
- **Quick Syntax & Compiler Error Cheatsheet**: [`.agents/skills/minsky-programming/references/primitives-cheatsheet.md`](../.agents/skills/minsky-programming/references/primitives-cheatsheet.md)
- **Runnable Example Programs**:
  - [`examples/geometric_primitives.msk`](../examples/geometric_primitives.msk) — `defcycle` rotations, `defscalar` slides & splines, `defsymbol` unification, and `:in-span` `.safetensors` pinning.
  - [`examples/bio_year_standalone.msk`](../examples/bio_year_standalone.msk) — 6-layer standalone pure-attention + sharded table lookup pipeline with `defpolytope`, `defcircuit`, and dependent `:when` fibers.
  - [`examples/general_ffi_qwen3.msk`](../examples/general_ffi_qwen3.msk) — multi-domain surgical grafting into `Qwen/Qwen3-4B` (`enrich-lex`, `read-local-chart`, `@std/ffi.msk` relational macros, and 3-digit ripple-carry arithmetic).
