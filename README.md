# Minsky (`minskyc` v0.4)

**Minsky** (`.msk`) is a 100% Pure-Rust, homoiconic geometric Lisp compiler and weight-space linker that compiles high-level typed symbolic programs **directly into standard HuggingFace `Qwen3ForCausalLM` (`BF16` `.safetensors`) Transformer weights**—with **zero gradient descent, zero Python, and zero runtime interpreter**.

Minsky supports two compilation targets from a single unified **Shared Physical Circuit IR** (`src/circuit_ir.rs`):
1. **Standalone Weight Synthesis (`(defmodule ...)` -> `minskyc build`)**: compiles a self-contained `.msk` program, vocabulary, and unembedding specification from scratch into a standalone `Qwen3ForCausalLM` checkpoint + machine-readable physical subspace atlas (`symbols.safetensors` + `symbols.json`).
2. **Surgical Pretrained Host Grafting (`(defgraft ...)` -> `minskyc graft`)**: links typed relational circuits, multi-layer arithmetic/lookup pipelines, and declarative host-guest FFI probes directly into a pretrained `Qwen3` model (e.g., `Qwen/Qwen3-4B`), outputting canonical uniform-shape HuggingFace/vLLM `.safetensors` shards.

---

## Key Architectural Principles

- **6 Geometric Chart Families (`src/codebook.rs`)**:
  - `defsimplex`: Regular $(K - 1)$-simplex in $\mathbb{R}^{K - 1}$ ($\langle u_p, u_q \rangle = -\frac{1}{K - 1}$).
  - `defpolytope`: PSD-verified metric polytope with hierarchical `:cluster` correlations (`NonPSDPolytopeError` & `PolytopeRankCollapseError` checked at compile time).
  - `defcycle`: Multi-harmonic $SO(2)^m$ cyclic group embedding supporting exact $2m$-neuron planar matrix rotations `(rotate slot step)`.
  - `defscalar`: Continuous 1D coordinate chart supporting gated affine `(slide ...)` and contract-solved piecewise-linear SwiGLU `(spline ... :max-error eps)` with **Zero-On Guard Annihilation** ($\Psi_{\text{zero-on}}(x) \equiv 0$ when active, zero knot shift).
  - `defenum`: Low-coherence spherical Johnson-Lindenstrauss (`JL`) dictionary for high-cardinality discrete sets.
  - `defsymbol`: Runtime polymorphic variable chart ($\forall a$, Reynolds parametricity enforced: legal in bilinear QK `(sym= q k)` unification and linear residual transport, statically rejected in MLP lookup tables and static unembeddings).
- **Execution-Order Typestate, Parallel Hazard, & Dependent-Fiber Soundness (`src/typecheck.rs`)**:
  - Verifies slot initialization, use-after-`clear`, intra-sub-layer parallel SwiGLU write-then-read hazards, disjoint `deftable` / `match` arms, and dependent tagged-union refinement fibers (`:when (pole= parentSlot Pole)`).
- **BF16-in-the-Loop Synthesis & Canonical Uniform HF Export (`src/qwen3.rs`, `src/graft.rs`)**:
  - Quantizes modified weights `f32 -> bf16 -> f32` after every surgically linked sub-layer so downstream dual-basis calibration, Layer X-Ray invariant checks, and evaluations reflect exact saved `BF16` precision.
  - Pads untouched host layers with zero-output heads/neurons (`o_proj = 0, down_proj = 0`) and preserves all host `config.json` fields (`bos_token_id`, `eos_token_id`, `max_position_embeddings`, etc.) so every layer in the exported `.safetensors` checkpoint has uniform shapes matching `config.json`.
  - Supports **three** principled `defgraft` memory modes:
    1. **Exact Orthogonal Width Extension** (`(:extend-width N | :auto)` / `--mode extend`, **Default, Zero-Overlap**): extends `hidden_size` orthogonally (`0.00000%` host subspace overlap, `median_kl ~ 0.00015`).
    2. **Generalized Schur-Complement In-Place Evacuation** (`(:schur-inplace N | :auto)` / `--mode schur`, **Zero-Parameter-Growth $\Delta\text{Params} = 0$**): actively vacates & compensates def-use-scoped residual dark-fiber subspaces, SwiGLU MLP channels (Wick isotropic bilinear prior + rank-1 Optimal Brain Surgeon + Woodbury forward-cascade refit), and packed multi-Q-head GQA KV-groups in-place without changing a single tensor shape or `config.json` dimension (`src/gschur.rs`).
    3. **Passive Dark-Fiber Overlay** (`(:overlay-scope :null-dim N)` / `--mode overlay`, **Experimental Ablation**): uncompensated constant-width null-space baseline guarded by compile-time X-Ray background-leak contracts.

---

## Documentation & AI Coding Agent Skill

- **[Step-by-Step Language Tutorial (`docs/TUTORIAL.md`)](docs/TUTORIAL.md)**: Hands-on guide from the geometric mental model and a first 2-layer symbolic Transformer (`HelloXor`) through all 6 chart families, X-Ray debugging, and zero-parameter-growth G-Schur grafting on `Qwen/Qwen3-4B`.
- **[Language & Weight-Space Specification (`docs/LANGUAGE_SPEC.md`)](docs/LANGUAGE_SPEC.md)**: Complete reference for the 6 chart constructors, pointed dual-cone optional encoding, dependent `:when` fibers, RoPE kernels, SwiGLU primitives, `@std/ffi.msk` topologies, `defprobes` schema, and CLI subcommands.
- **[AI Agent Skill (`.agents/skills/minsky-programming/SKILL.md`)](.agents/skills/minsky-programming/SKILL.md)** & **[Cheatsheet](.agents/skills/minsky-programming/references/primitives-cheatsheet.md)**:
  - Automatically discovered by agentic IDEs and CLIs (Claude Code, Codex, Cursor, Gemini CLI) when opened inside this repository, or copy `.agents/skills/minsky-programming/` into your global agent skills directory.
  - Teaches agents sub-layer parallelism rules, geometric chart selection, causal-prefix probe determinism (`CausalPrefixLabelConflictError`), and X-Ray debugging workflows.
- **[Contributor & Agent Rules (`AGENTS.md`)](AGENTS.md)**: Repository guidelines (100% Pure Rust, zero Python, contract-driven math).

### Supported Target Architecture Family (`v0.4`)
`minskyc` currently compiles to the **Biasless Pre-RMSNorm + RoPE + GQA + QK-RMSNorm + SwiGLU** architecture family (`Qwen3ForCausalLM`: standalone synthesis of any custom depth/width, and surgical host grafting across `Qwen/Qwen3-*` dense checkpoints).

---

## Building `minskyc` (100% Pure Rust)

### Prerequisites
- Rust `1.80+` (`cargo`)
- OpenBLAS + LAPACK (`libopenblas-dev` on Linux, Homebrew `openblas` or `Accelerate.framework` on macOS; override via `OPENBLAS_DIR=/path/to/openblas` if installed in a custom prefix)
- *(Optional)* NVIDIA CUDA Toolkit (`nvcc` + `libcublas`) for `--features cuda` GPU BF16 linking & evaluation acceleration

```bash
# Portable CPU build (OpenBLAS / Accelerate)
cargo build --release

# With Pure-Rust CUDA/cuBLAS BF16 GPU accelerator
cargo build --release --features cuda

# Run full compiler soundness, negative-UI, & standalone BF16 checkpoint test suite
cargo test --release
```

---

## Quick Start

### 1. Typecheck & Compile Standalone `.msk` Programs
```bash
# Compile & verify the 6-layer pure-attention Biographical Year circuit (14/14 exact on BF16 reload)
./target/release/minskyc build examples/bio_year_standalone.msk \
  --out /tmp/bio_year_ckpt \
  --test-suite examples/tests/bio_year_standalone.json

# Initialize an external physical `.safetensors` subspace atlas and compile GeometricPrimitivesLab (12/12 exact)
./target/release/minskyc init-atlas \
  --d-model 128 \
  --specs L0.weekday_span:5 \
  --out examples/data/pinned_weekday_atlas.safetensors

./target/release/minskyc build examples/geometric_primitives.msk \
  --out /tmp/geom_lab_ckpt \
  --test-suite examples/tests/geometric_primitives.json

# Inspect layer-by-layer geometric slot activations from `symbols.safetensors`
./target/release/minskyc verify \
  --ckpt /tmp/geom_lab_ckpt \
  --suite examples/tests/geometric_primitives.json \
  --xray
```

### 2. Surgically Graft into `Qwen/Qwen3-4B`
`--host` accepts either a local model directory or a HuggingFace repo ID (`Qwen/Qwen3-4B`) resolved automatically from `$HF_HOME` or `~/.cache/huggingface/hub`.

```bash
# Validate probe manifest spans & BPE alignment offline
./target/release/minskyc check-probes examples/general_ffi_qwen3.msk --host Qwen/Qwen3-4B

# Link GeneralFFIQwen3 into Qwen3-4B (ExtendWidth default, or `--mode schur` for strict zero-parameter-growth G-Schur evacuation!)
./target/release/minskyc graft examples/general_ffi_qwen3.msk \
  --host Qwen/Qwen3-4B \
  --mode program \
  --device auto \
  --eval-suite examples/tests/general_ffi_4suites.json \
  --save-ckpt /tmp/qwen3_4b_grafted \
  --report /tmp/graft_report.json

# Or link strictly in-place (`\Delta Params == 0`, unmodified `d_model=2560, inter=9728, heads=32/8`) via G-Schur evacuation:
./target/release/minskyc graft examples/general_ffi_qwen3.msk \
  --host Qwen/Qwen3-4B \
  --mode schur \
  --device auto \
  --eval-suite examples/tests/general_ffi_4suites.json \
  --save-ckpt /tmp/qwen3_4b_schur_inplace \
  --report /tmp/graft_schur_report.json

# Independently reload and benchmark a saved grafted HF checkpoint directory
./target/release/minskyc eval-graft \
  --ckpt /tmp/qwen3_4b_grafted \
  --suite examples/tests/general_ffi_4suites.json \
  --baseline-host Qwen/Qwen3-4B \
  --device auto
```

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
