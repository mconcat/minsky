# Minsky (`v0.4`) Language & Physical Weight-Space Specification

**Minsky** (`.msk`) is a typed homoiconic geometric Lisp that compiles symbolic relational and arithmetic programs directly into **standard `Qwen3ForCausalLM` (`BF16` `.safetensors`) Transformer weights** without gradient descent, Python dependencies, or a runtime interpreter.

---

## 1. Execution Model & Physical Residual Geometry

A compiled Minsky program executes **solely** through standard Transformer matrix multiplications, `RMSNorm`, `QK-RMSNorm` + `RoPE` `Softmax` Self-Attention, and `SwiGLU` MLPs:

1. **Orthogonal Residual Subspace Allocation**:
   - The residual stream $\mathcal{H} = \mathbb{R}^{d_{\text{model}}}$ (or $\mathbb{R}^{d_{\text{host}} + d_{\text{guest}}}$ in `ExtendWidth` host-grafting mode) is partitioned into mutually orthogonal column slices, plus dedicated constant-carrier / ballast wires in standalone synthesis.
   - Live intervals of `opt` slots are liveness-analyzed (`(init ...)` through last read or `(clear ...)`), and mutually exclusive dependent fibers (`:when (pole= parent Pole)`) are packed as tagged unions sharing physical columns.
2. **Pointed Dual-Cone Encoding for Optional (`Maybe`) Slots**:
   - A required slot `(req s Chart)` occupies $k = \dim(\text{Chart})$ orthonormal columns $U_s \in \mathbb{R}^{D \times k}$, encoding pole $p$ as $g_s U_s v_p$ ($\|v_p\|_2 = 1$).
   - An optional slot `(opt s Chart)` occupies $1 + k$ orthonormal columns $[u_{s,0}, U_s]$:
     - `Nothing`: $0 \in \mathbb{R}^D$.
     - `Just p`: $g_s \left(\frac{1}{\sqrt{2}} u_{s,0} + \frac{1}{\sqrt{2}} U_s v_p\right)$ (unit norm $\| \cdot \|_2 = g_s$, presence coordinate $c_0 = +1$ under normalized dual reader $\sqrt{2} r_{s,0}$).
3. **Sub-Layer Execution Semantics**:
   - Each layer $L$ executes:
     1. Parallel Multi-Head/GQA Self-Attention `(:attn ...)` reading pre-attention `input_layernorm(h)` and adding $\Delta h_{\text{attn}}$ to $h$.
     2. Parallel SwiGLU MLP `(:mlp ...)` reading `post_attention_layernorm(h + \Delta h_{\text{attn}})` and adding $\Delta h_{\text{mlp}}$.
   - Consequently, slots written in `(:attn ...)` of layer $L$ **are** readable in `(:mlp ...)` of layer $L$, whereas sibling statements inside the same `(:mlp ...)` execute in parallel and **cannot** read slots newly written in that same `(:mlp ...)`.

---

## 2. Module Headers (`defmodule` vs `defgraft`)

### 2.1 Standalone Synthesis (`defmodule`)
Compiles a complete `Qwen3ForCausalLM` model from scratch:
```lisp
(defmodule ModuleName
  (:target qwen3-dense
    :vocab-size 64
    :d-model 256
    :num-layers 6
    :num-heads 8
    :num-kv-heads 2
    :head-dim 64
    :intermediate-size 512
    :rope-theta 10000.0   ; optional, default 10000.0
    :max-context 2048))   ; optional, default 2048
```
Standalone modules require `(defvocab ...)` and `(defunembed ...)`.

### 2.2 Surgical Pretrained Host Grafting (`defgraft`)
Links guest subspaces, declarative host-to-guest FFI digitizers, attention heads, and SwiGLU circuits directly into a pretrained `Qwen3` checkpoint:
```lisp
(defgraft GraftName
  (:host "Qwen/Qwen3-4B"
   :host-layers (18 20 31 32 33 34 35)
   :mode (:extend-width 184) ; default (:extend-width :auto)
   :max-context 2048))
```
- **`:mode (:extend-width N | :auto)` *(Default, Zero-Overlap)***: orthogonally extends `hidden_size` from $D \to D + d_{\text{ext}}$ with exact `RMSNorm` gain compensation $\sqrt{D / (D + d_{\text{ext}})}$, guaranteeing zero host null-space overlap (`0.00000%` host energy) and near-machine-epsilon KL divergence on out-of-scope text.
- **`:mode (:schur-inplace N | :auto)` *(Zero-Parameter-Growth, $\Delta\text{Params} = 0$)***: preserves **100% of the host model's original tensor shapes, `config.json` dimensions, and `tie_word_embeddings` layout** via three-space Generalized Schur-Complement Evacuation (`src/gschur.rs`):
  1. *Def-Use-Scoped Residual Subspace Evacuation*: projects host writers orthogonal to future-read guest subspaces $U_F$ and evacuates active written guest subspaces $V_W = \operatorname{orth}(\operatorname{diag}(\gamma) U_W)$ from host readers with full-vocabulary-regularized forward G-Schur compensation (plus automatic Epilogue Clocked Bus-Clear on terminal `:export-host` layers).
  2. *SwiGLU MLP Channel Evacuation*: blends empirical post-SwiGLU second moments with the exact Wick isotropic bilinear weight prior $K^{\text{Wick}}$, selects redundant channels via full-matrix inverse curvature + sequential rank-1 Optimal Brain Surgeon updates, and absorbs vacated contributions + upstream drift into surviving `down_proj` columns before writing compiled SwiGLU neurons in-place.
  3. *Packed Multi-Q-Head GQA Group Evacuation*: vacates the lowest-cost tied KV-groups via Block-OBS on `o_proj` and packs up to `min(gqa_ratio, 3)` parallel `(attend ...)` sub-circuits into a single KV-group using strictly disjoint RoPE/NoPE planes, asymmetric $M^{1/4}/M^{-1/4}$ QK norm balancing, and disjoint value slices.
- **`:mode (:overlay-scope :null-dim N)` *(Experimental Ablation)***: keeps `hidden_size = D` without G-Schur channel/subspace evacuation, solving passively for the $N$-dimensional minimum-interference dark fiber of the host Gram matrix, guarded by compile-time Layer X-Ray background-perturbation verification.

---

## 3. The 6 Geometric Chart Constructors

1. **`(defsimplex Name (P0 P1 ... P_{K-1}))`** ($K \ge 2$):
   - Regular $(K-1)$-simplex in $\mathbb{R}^{K-1}$ with exact pairwise cosine $-\frac{1}{K-1}$.
2. **`(defpolytope Name (:dim D) (P0 P1 ...) (:cluster rho (Pa Pb ...)) ...)`**:
   - Metric polytope with target within-cluster correlation `rho` $\in (-1, 1)$. Verified at compile time via eigendecomposition for positive semi-definiteness (`NonPSDPolytopeError`) and full intrinsic rank without pole aliasing (`PolytopeRankCollapseError`).
3. **`(defcycle Name (:periods (T1 T2 ...)) (P0 P1 ... P_{K-1}))`**:
   - Direct-product planar cyclic group embedding in $SO(2)^m \subset \mathbb{R}^{2m}$. Repeated periods (e.g. `(:periods (7 7))`) automatically assign distinct harmonic multipliers ($h = 1, 2, \dots$) to sharpen rival separation while supporting exact $2m$-neuron planar matrix rotation `(rotate slot step)`. Rejects aliasing periods where distinct poles collide (`CyclePeriodAliasingError`).
4. **`(defscalar Name (:lo min_val :hi max_val))`**:
   - Continuous 1D coordinate chart normalized linearly onto $[-1, +1]$. Supports `(const-scalar Name v)`, `(slide slot :scale s :shift b)`, and `(spline slot ((x0 y0) (x1 y1) ...) :max-error eps)`.
5. **`(defenum Name (:max-entries M :min-margin mu) (P0 P1 ...))`**:
   - Deterministic SHA-256 Johnson-Lindenstrauss spherical dictionary whose intrinsic dimension is solved automatically from `:max-entries` and `:min-margin`, with compile-time worst-case rival coherence verification.
6. **`(defsymbol Name (:dim D))`**:
   - Polymorphic runtime variable chart ($\forall a$). Enforces **Reynolds Parametricity**: `defsymbol` values can only be unified via bilinear QK inner products `(sym= qSlot kSlot)` or transported linearly (`copy`, `:extract (slot ...)`), and are statically rejected in `deftable` keys/values, `:mlp` guards, and `defunembed`.

---

## 4. Schema, Pinning, & Dependent Refinement Fibers

```lisp
(defatlas MyAtlas "data/atlas.safetensors")

(defschema
  (req mode      ModeChart :gain 1.2)
  (opt pinnedDay Weekday7  :gain 1.4 :in-span (:atlas MyAtlas "L0.weekday_span"))
  (opt bioYear   Digit10   :gain 1.0 :when (pole= mode BioMode))
  (opt portDigit Digit10   :gain 1.0 :when (pole= mode PortMode)))
```
- **External Physical Subspace Pinning (`:in-span`)**: binds a slot directly to an orthonormal `[d_model, width]` basis tensor inside an external `.safetensors` atlas (validated for shape and $U^\top U = I$ orthonormality at compile time). Create blank orthonormal atlases with `minskyc init-atlas`.
- **Dependent Fibers (`:when (pole= parent Pole)`)**: `bioYear` and `portDigit` above have disjoint parent poles (`BioMode` vs `PortMode`), so the subspace allocator overlays them onto the **same** physical residual columns without interference, while `typecheck.rs` enforces that every read/write carries `(pole= mode ...)` and rejects mutating `mode` while a child fiber is live.

---

## 5. Attention, RoPE Kernels, & MLP Primitives

### 5.1 `(attend ...)` & RoPE Kernel Solver
```lisp
(attend
  :match   <guard-with-optional-sym=-or-chart=>
  :where   <rope-kernel>
  :extract (slot srcSlot) ; or (const-pole Chart Pole)
  :sharp   14.0)
```
Supported `:where` RoPE kernels:
- `global`: position-invariant causal broadcast using frozen ultra-low-frequency NoPE planes ($\omega_m \cdot \text{max\_context} \ll 1$) + 2-plane gain-weighted anti-symmetric RoPE ballast cancelling first-order rotational drift to $< 10^{-6}$ logits across `max-context`.
- `(nearest :slope s)`: monotone recency preference over non-wrapping planes.
- `(at-offset delta)`: exact relative token offset $\Delta = t_q - t_k$ via median-gain-weighted Fourier ridge synthesis.
- `(window min_d max_d)`: causal lookback window $\Delta \in [\text{min\_d}, \text{max\_d}]$ via raised-sine arch variational synthesis.
- `(nearest-excl-self :max-d M)`: strictly excludes self ($\Delta = 0$) while preferring recent keys in $[1, M]$.

Unmatched queries automatically park on the `t = 0` attention sink (`<bos>` in standalone mode; native `L06+` massive-activation sink or calibrated `<bos>`/`pos==0` indicator in `defgraft` mode) where `V(t=0) = 0`, writing exact `Nothing` (`0`).

### 5.2 `:mlp` Value Expressions & Statements
- **Writes**: `(init dst expr)`, `(init-when guard dst expr)`, `(replace dst expr)`, `(replace-when guard dst expr)`
- **Erasure**: `(clear slot1 slot2 ...)`
- **Branching**: `(match (guard1 stmt1 ...) (guard2 stmt2 ...))`
- **Expressions**:
  - `(const-pole Chart Pole)` / `(const-scalar Chart float)`
  - `(copy srcSlot)` (supports discrete charts, continuous `defscalar`, and polymorphic `defsymbol`)
  - `(regenerate srcSlot)` (winner-take-all amplitude restoration)
  - `(map-poles srcSlot ((P_in P_out) ...))`
  - `(lookup TableName keySlotOrTuple)` / `(lookup-shard (T1 T2 ...) keySlotOrTuple)`
  - `(rotate cycleSlot signedIntStep)`
  - `(slide scalarSlot :scale s :shift b)`
  - `(spline scalarSlot ((x0 y0) (x1 y1) ...) :max-error eps)`: contract-solved SwiGLU hinge synthesis equipped with the **Zero-On Guard Annihilator** ($\Psi_{\text{zero-on}}(x) \equiv 0$ when active, $\le -m_{\text{veto}}$ when inactive), guaranteeing zero knot shift when active and single-layer hinge suppression when inactive.

---

## 6. Macros, Circuits, & Standard FFI Library (`@std/ffi.msk`)

- `(defmacro name (arg1 arg2 ...) `(... ,arg1 ...))`: quasiquote/unquote hygienic AST macro expansion.
- `(defcircuit name (param1 ...) (:attn ...) (:mlp ...))`: reusable multi-sub-layer circuit template invoked inside `(layer idx ...)` or `(at-layer hostLayer ...)` (formal parameters are checked against shadowing reserved Minsky keywords).
- `(include "../std/ffi.msk")`: embedded inside `minskyc` so `@std/ffi.msk` resolves portably from any working directory. Provides the 5 algebraic relational dereference topologies:
  - `deref-core-role`, `bind-after-delimiter` + `deref-bound-role`, `bind-infix-frame-attn` + `bind-infix-frame-mlp` + `deref-infix-frame`, `deref-unify-trait`, and `deref-lex`.

---

## 7. Declarative Host-Guest Probe Manifest (`defprobes`)

`probes.json` schema:
```json
{
  "records": [
    {
      "text": "Unlike Isaac Newton, Zorvan Kael was born in the year 193",
      "is_background": false,
      "neg_weight": 1.0,
      "enrich_donors": [
        { "probe": "gender_trait", "span": "Zorvan Kael", "occurrence": 0, "tag": "Male" }
      ],
      "span_labels": [
        { "probe": "ffi_person_lex", "span": "Zorvan Kael", "pole": "ZorvanKael", "weight": 22.0 },
        { "probe": "ffi_subj_role",  "span": "Isaac Newton", "pole": "RoleOther", "weight": 28.0 },
        { "probe": "ffi_subj_role",  "span": "Zorvan Kael", "pole": "RoleMainSubj", "weight": 26.0 }
      ],
      "tail_labels": [
        { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomBio"], "weight": 18.0 },
        { "probe": "ffi_cursor", "tail_len": 4, "poles": ["CurThous", "CurHund", "CurTens", "CurOnes"], "weight": 18.0 }
      ]
    }
  ]
}
```
- **Word-Boundary & `occurrence` Resolution**: `span` matches prefer token/word boundaries; pass `"occurrence": k` (0-indexed) when a substring appears multiple times in `text`.
- **Masking (`"pole": null` or `"neg_weight": 0.0`)**: setting `"neg_weight": 0.0` uses a record exclusively for its positive labels/donors without treating unlabeled tokens as `OUT`.
- **Causal-Prefix Determinism**: validated statically by `minskyc check-probes --host <HOST>` (`CausalPrefixLabelConflictError`).

---

## 8. Exported Artifacts & CLI Subcommands

Every compiled checkpoint directory contains:
- Standard HuggingFace `Qwen3ForCausalLM` weights (`config.json` with all host metadata preserved, uniform per-layer shapes, `BF16` `model.safetensors` or auto-sharded `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json`, plus tokenizer files on `graft`).
- Machine-readable Physical Subspace Atlas: `symbols.safetensors` (orthonormal basis matrices `[d_model, width]` + intrinsic codebooks `[K, dim]`) and `symbols.json` (`minsky-physical-atlas-v2` chart & slot metadata).

| Command | Purpose |
| :--- | :--- |
| `minskyc expand <file.msk>` | Print macro-expanded S-expressions |
| `minskyc check <file.msk>` | Run geometric typechecker, table margin solver, & typestate verifier |
| `minskyc check-probes <file.msk> --host <HOST>` | Verify `defprobes` spans, poles, & BPE causal-prefix determinism |
| `minskyc init-atlas --d-model D --specs name:w,... -o out.safetensors` | Generate orthonormal `.safetensors` subspace atlas for `:in-span` |
| `minskyc build <file.msk> -o <DIR> [--test-suite <JSON>]` | Compile standalone `defmodule` into BF16 `Qwen3ForCausalLM` |
| `minskyc verify --ckpt <DIR> --suite <JSON> [--xray]` | Verify standalone BF16 checkpoint & optional slot X-Ray trace |
| `minskyc graft <file.msk> --host <HOST> [--mode program\|extend\|schur\|overlay\|both\|all] [--device auto] [--save-ckpt <DIR>] [--eval-suite <JSON>]` | Surgically graft `defgraft` into pretrained `Qwen3` |
| `minskyc eval-graft --ckpt <DIR> --suite <JSON> [--baseline-host <HOST>] [--min-accuracy <PCT>]` | Independently reload and benchmark a saved grafted HF checkpoint |
| `minskyc inspect-sinks --host <HOST>` | Inspect host `t = 0` massive activations, RoPE plane gains, & attention sinks |
