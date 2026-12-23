# Agent Guidelines for `minsky`

## 1. Writing or Debugging Minsky (`.msk`) Programs
If your task involves authoring, understanding, debugging, compiling, or surgically grafting `.msk` programs or `defprobes` JSON manifests:
- Activate or read **[.agents/skills/minsky-programming/SKILL.md](./.agents/skills/minsky-programming/SKILL.md)** first (and its quick reference **[.agents/skills/minsky-programming/references/primitives-cheatsheet.md](./.agents/skills/minsky-programming/references/primitives-cheatsheet.md)**).
- Consult **[docs/LANGUAGE_SPEC.md](./docs/LANGUAGE_SPEC.md)** for full chart geometry, dependent fiber rules, and CLI subcommands.
- Always run `minskyc check` (and `minskyc check-probes --host <HOST>` for `defgraft`) before running full weight synthesis or GPU linking, and use `--xray` / `--xray-prompt` rather than guessing when diagnosing slot trajectories.

## 2. Contributing to the `minskyc` Compiler (`src/`)
- **100% Pure Rust, Zero Python**: Do not add Python scripts, PyTorch dependencies, or runtime wrappers anywhere in the repository or CI.
- **Zero Warnings & Zero Dead Code**: Keep `cargo clippy --all-targets -- -D warnings` and `cargo test --release` 100% clean. Never add `#![allow(dead_code)]`; every AST field must lower to real physical weights or static verification contracts.
- **Contract-Driven, Scale-Invariant Math**: Derive gate thresholds, spline $\beta$, ridge regularization (GCV / trace-normalized), and RoPE kernels from physical error contracts (`:max-error`, Cauchy-Schwarz QK-RMSNorm budgets, BF16 7-bit mantissa ULP floors). Never hardcode task-specific or dimension-specific magic constants.
