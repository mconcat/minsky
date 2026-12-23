---
name: minsky-programming
description: >-
  Author, typecheck, debug, compile, and surgically graft Minsky (.msk) geometric
  weight-space programs into Transformer (.safetensors) checkpoints using minskyc.
  Use whenever writing or modifying .msk files, designing residual subspace schemas
  or geometric charts, building standalone Qwen3 weight-synthesized circuits, or
  authoring declarative FFI probe manifests (defprobes) for pretrained host grafting.
---

# Minsky (`.msk`) Weight-Space Programming Skill

Minsky compiles typed symbolic programs **directly into `Qwen3ForCausalLM` (`BF16` `.safetensors`) weights** with zero gradient descent and zero runtime interpreter. Every form you write lowers into physical orthogonal residual subspaces, RoPE/NoPE attention heads, and SwiGLU MLP neurons.

For exact syntax signatures and error-code fixes, load [references/primitives-cheatsheet.md](./references/primitives-cheatsheet.md). For full mathematical semantics, see [../../docs/LANGUAGE_SPEC.md](../../docs/LANGUAGE_SPEC.md).

---

## 1. Choose the Right Compilation Target

| Target Header | Use When | Vocabulary & Output | Memory Mode |
| :--- | :--- | :--- | :--- |
| `(defmodule Name (:target qwen3-dense ...))` | Synthesizing a self-contained Transformer from scratch | Requires `(defvocab ...)` and `(defunembed ...)` | Exact orthogonal `d_model` allocation |
| `(defgraft Name (:host "Qwen/Qwen3-4B" :host-layers (...)))` | Surgically linking a typed circuit into a pretrained LLM | Uses host BPE tokenizer, `(defprobes "...")`, `(at-host-layer ...)`, and `(:export-host (:to-answer-fiber ...))` | Default `(:extend-width :auto)` (`KL ~ 0`); `(:schur-inplace :auto)` (`\Delta Params == 0` G-Schur evacuation); experimental `(:overlay-scope :null-dim N)` |

---

## 2. Core Hardware & Type Rules (Never Violate These)

1. **Sub-Layer Parallelism Hazard Rule**:
   - Each layer executes **one parallel `(:attn ...)` sub-layer**, followed by **one parallel `(:mlp ...)` sub-layer**.
   - A slot initialized in `(:attn ...)` of layer `L` **can** be read in `(:mlp ...)` of the **same** layer `L`.
   - All statements inside a single `(:mlp ...)` see the **same** pre-MLP input snapshot: a slot written in `(:mlp ...)` **cannot** be read by another statement in that same `(:mlp ...)` (`UninitializedSlotReadError` / `SlotTypestateError`). Advance to the next layer instead.
2. **Explicit Schema & Slot Typestate**:
   - Every slot (except FFI slots auto-declared by `read-local-chart`) **must** be declared in `(defschema ...)`.
   - `(req s Chart)` occupies `dim(Chart)` columns and is always active.
   - `(opt s Chart)` occupies `1 + dim(Chart)` columns (presence ray `c0 = 1/sqrt(2)` + intrinsic cone `v/sqrt(2)`) and starts `Nothing` (`0` vector) unless initialized in `(defvocab ...)`.
   - Lifecycle:
     - `init` / `init-when`: first write to an uninitialized `opt` slot.
     - `replace` / `replace-when`: erases existing slot projection under the guard and writes the new value in a single SwiGLU sub-layer.
     - `(clear slotA slotB ...)`: erases live `opt` slots to `0`, reclaiming their physical orthogonal columns for downstream slots. Never read a cleared slot (`UninitializedSlotReadError`) or unembed it (`SlotTypestateError`).
3. **Selecting Among the 6 Geometric Chart Families**:
   - `defsimplex`: unordered categorical poles ($K$ poles in $\mathbb{R}^{K-1}$, uniform cosine $-\frac{1}{K-1}$). Default choice for discrete enums (`K <= 32`) and multi-key `deftable` inputs.
   - `defpolytope`: structured similarity hierarchy via `(:cluster rho (P1 P2 ...))`. Must yield a PSD Gram matrix without rank collapse (`NonPSDPolytopeError`, `PolytopeRankCollapseError`).
   - `defcycle`: cyclic group $\mathbb{Z}_N$ on $SO(2)^m$ planes (`(:periods (7 7))` uses fundamental + 2nd harmonic to sharpen pole separation). Supports exact planar rotation `(rotate slot +k)`.
   - `defscalar`: 1D continuous value `(:lo a :hi b)`. Supports `(const-scalar Chart v)`, `(slide src :scale s :shift b)`, and `(spline src ((x0 y0) ...) :max-error eps)`. **Cannot** be used as a `deftable` key.
   - `defenum`: high-cardinality Johnson-Lindenstrauss spherical codebook `(:max-entries M :min-margin mu)`.
   - `defsymbol`: runtime polymorphic variable (`\forall a`, Reynolds parametricity enforced). Legal **only** in `(sym= qSlot kSlot)` inside `:attn`, `(copy src)`, and `:extract (slot src)`. **Forbidden** in `deftable`, `defunembed`, and `:mlp` guards.
4. **Dependent Refinement Fibers (`:when`)**:
   - `(opt child ChartB :when (pole= parent PoleA))` shares physical columns across mutually exclusive branches of `parent` (tagged union).
   - Every read or write of `child` **must** be guarded by `(pole= parent PoleA)` (`DependentFiberReadError`), and `parent` cannot be `replace`d or `clear`ed while `child` is live (`DependentFiberInvalidationError`).
5. **Disjointness**:
   - All rows in a `deftable` must have mutually disjoint key patterns (`OverlappingTableRowsError`).
   - Sibling arms of `(match ...)` writing to the same destination slot must have mutually exclusive guards (`NonDisjointMatchArmsError`; use `(nothing? slotA)` to make fallback arms explicitly disjoint!).

---

## 3. Authoring `(defprobes "...")` for Pretrained Host Grafting

When writing a `probes.json` manifest for `(defgraft ...)`:

1. **Causal-Prefix Label Determinism (`CausalPrefixLabelConflictError`)**:
   - In a causal Transformer, identical BPE token prefixes `ids[0..=t]` produce **bit-for-bit identical hidden states** at every layer.
   - If Record A labels `span` at prefix `ids[0..=t]` with `probe = PoleX`, Record B sharing that same prefix `ids[0..=t]` **must not** leave position `t` unlabeled with `neg_weight > 0` (which labels it `OUT = 0`). Either label it consistently in Record B, or set `"neg_weight": 0.0` on donor/contrast-only records.
2. **Decouple Lexical vs Syntactic/Contextual Probes**:
   - If a probe targets a pure syntactic role (e.g., `MainSubject` vs `Other`), include both target and distractor entities in **both** grammatical roles so ridge calibration cannot memorize lexical identity.
   - If a probe targets lexical pronoun features after multi-entity clauses, include balanced cross-trait antecedent examples (with `"neg_weight": 0.0` if donor-only) using common words/names disjoint from your evaluation entities.
3. **Omit `:lambda` Unless Needed**:
   - `(read-local-chart slot Chart "probe_id")` automatically selects scale-invariant regularization via closed-form Generalized Cross-Validation (`solve_ridge_gcv`).
4. **Background Non-Interference**:
   - Include 8–15 diverse multi-genre background records (`"is_background": true, "neg_weight": 20.0`) so Layer X-Ray verifies `bg_active_token_frac == 0.0` and out-of-scope `KL ~ 0`.

---

## 4. Mandatory Agent Workflow & Verification Commands

Always run these fast deterministic checks in order before launching full GPU linking or reporting completion:

```bash
# Step 1: Inspect macro expansion (verifies defmacro / defcircuit / @std/ffi.msk hygiene)
minskyc expand path/to/program.msk

# Step 2: Static geometric typecheck, minimax table margin verification, & typestate check (< 0.1s)
minskyc check path/to/program.msk

# Step 3 (defgraft only): Validate BPE spans & Causal-Prefix Label Determinism offline (< 0.1s)
minskyc check-probes path/to/program.msk --host Qwen/Qwen3-4B

# Step 4a (Standalone defmodule): Synthesize BF16 weights & run X-Ray verification
minskyc build path/to/program.msk --out /tmp/out_ckpt --test-suite path/to/suite.json
minskyc verify --ckpt /tmp/out_ckpt --suite path/to/suite.json --xray

# Step 4b (Pretrained defgraft): Surgically link, inspect slot X-Ray, and evaluate
minskyc graft path/to/program.msk \
  --host Qwen/Qwen3-4B \
  --device auto \
  --xray-prompt "Sample diagnostic prompt here" \
  --eval-suite path/to/eval_suite.json \
  --save-ckpt /tmp/grafted_ckpt
```

When debugging a wrong prediction, **never guess or blindly tweak constants**: pass `--xray` (`verify`) or `--xray-prompt "..."` (`graft`) to inspect the exact per-layer, per-token `[c0, BestPole:score]` trajectory and locate the exact layer where a slot failed to latch or route.
