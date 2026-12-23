//! `minsky` — Domain-Agnostic Pure-Rust Lisp Compiler, Fuzzy/Dependent Geometric Typechecker,
//! Shared Physical Circuit IR, BF16-in-the-Loop Weight Synthesizer, and Surgical `Qwen3` Linker.

pub mod ast;
pub mod bpe;
pub mod chart_calibrator;
pub mod circuit_ir;
pub mod codebook;
pub mod cuda_backend;
pub mod eval;
pub mod gate_solver;
pub mod graft;
pub mod gschur;
pub mod hf_hub;
pub mod linalg;
pub mod macro_expand;
pub mod probes;
pub mod qwen3;
pub mod rope_solver;
pub mod safetensors_io;
pub mod sexpr;
pub mod synth;
pub mod typecheck;
pub mod xray;

use anyhow::Result;
use std::path::Path;

/// Parse, macro-expand, and typecheck a `.msk` source file from disk.
pub fn compile_check_file(input: &Path) -> Result<ast::CheckedProgram> {
    let mut env = macro_expand::MacroEnv::new();
    let forms = env.load_and_expand_file(input)?;
    let canon = input.canonicalize()?;
    let base_dir = canon.parent().unwrap_or_else(|| Path::new("."));
    typecheck::check_program(&forms, base_dir)
}

/// Parse, macro-expand, and typecheck an in-memory `.msk` string relative to `base_dir`.
pub fn compile_check_str(
    virtual_name: &str,
    src: &str,
    base_dir: &Path,
) -> Result<ast::CheckedProgram> {
    let mut env = macro_expand::MacroEnv::new();
    let forms = env.expand_str(virtual_name, src, base_dir)?;
    typecheck::check_program(&forms, base_dir)
}
