//! `minskyc` — Domain-Agnostic Pure-Rust Compiler, Fuzzy/Dependent Geometric Typechecker,
//! Shared Physical Circuit IR, BF16-in-the-Loop Weight Synthesizer, and Surgical `Qwen3` Linker.

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use minsky::{
    ast, bpe, codebook, compile_check_file, cuda_backend, eval, graft, hf_hub, linalg,
    macro_expand, probes, safetensors_io, sexpr, synth, xray,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "minskyc",
    version = "0.4.0",
    about = "Minsky (.msk) — Pure-Rust Geometric Lisp Compiler & Transformer Weight-Space Engine (Zero Python)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Macro-expand a `.msk` program (including embedded `@std/ffi.msk` macros) and pretty-print lowered S-expressions.
    Expand {
        input: PathBuf,
    },
    /// Parse, macro-expand, and run the Fuzzy/Dependent Geometric Typechecker, Typestate Verifier, & Offline Probe Checker.
    Check {
        input: PathBuf,
    },
    /// Validate a `(defgraft ...)` program's `(defprobes "...")` manifest (including BPE token-span alignment against `--host`).
    CheckProbes {
        input: PathBuf,
        #[arg(long, default_value = hf_hub::DEFAULT_HOST_SPEC)]
        host: PathBuf,
    },
    /// Compile a standalone `(defmodule ...)` `.msk` program directly into BF16 `Qwen3ForCausalLM` `.safetensors` + `symbols.safetensors`.
    Build {
        input: PathBuf,
        #[arg(short, long)]
        out: PathBuf,
        /// Optional standalone test suite JSON (`examples/tests/*.json`) to evaluate after reloading `.safetensors` from disk (exits non-zero on failure).
        #[arg(long)]
        test_suite: Option<PathBuf>,
    },
    /// Surgically graft a `(defgraft ...)` `.msk` program into a pretrained `Qwen3` host model.
    Graft {
        input: PathBuf,
        /// Local model directory OR HuggingFace model ID (e.g. `Qwen/Qwen3-4B`, resolved from `$HF_HOME` / `~/.cache/huggingface/hub`).
        #[arg(long, default_value = hf_hub::DEFAULT_HOST_SPEC)]
        host: PathBuf,
        /// Memory mode: `program` (uses `.msk` `:mode`), `extend` (`:extend-width`), `schur` (`:schur-inplace`, zero added params), `overlay` (`:overlay-scope`), `both` (`extend`+`schur`), or `all`.
        #[arg(long, default_value = "program")]
        mode: String,
        /// Compute backend: `auto` (uses CUDA if built with `--features cuda` and a GPU is present, else CPU), `cpu`, or `cuda`.
        #[arg(long, default_value = "auto")]
        device: String,
        /// Override strict X-Ray background non-interference failure threshold in `overlay` mode.
        #[arg(long, default_value_t = false)]
        allow_overlay_drift: bool,
        /// Optional output directory to save uniform HF `.safetensors` checkpoint(s) + tokenizer + `symbols.safetensors`.
        #[arg(long)]
        save_ckpt: Option<PathBuf>,
        /// Optional external benchmark suite JSON (`examples/tests/*.json`) to evaluate on the BF16-quantized grafted model.
        #[arg(long)]
        eval_suite: Option<PathBuf>,
        /// Optional JSON path to write the full linking + X-ray + evaluation report.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Optional repeatable prompt string(s) for layer-by-layer guest slot X-Ray tracing after linking.
        #[arg(long)]
        xray_prompt: Vec<String>,
    },
    /// Verify a compiled standalone checkpoint (`vocab.json` + `model.safetensors`) against a JSON test suite (exits non-zero on failure).
    Verify {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        suite: PathBuf,
        #[arg(long, default_value_t = false)]
        xray: bool,
    },
    /// Reload and evaluate a saved grafted HuggingFace checkpoint directory against a 4-Suite benchmark JSON.
    EvalGraft {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        suite: PathBuf,
        /// Optional baseline host model directory or HF repo ID for computing out-of-scope KL divergence.
        #[arg(long)]
        baseline_host: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        device: String,
        /// Optional minimum combined exact/contains accuracy threshold (`0..=100`); exits non-zero if below.
        #[arg(long, default_value_t = 0.0)]
        min_accuracy: f64,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Initialize a deterministic orthonormal physical subspace `.safetensors` atlas (`name:width,...`) for `:in-span` pinning.
    InitAtlas {
        #[arg(long)]
        d_model: usize,
        /// Comma-separated `tensor_name:width` specs (e.g. `L0.weekday_span:5`)
        #[arg(long)]
        specs: String,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// Mechanistically inspect native attention sinks, `t = 0` massive activations, and OV suppression in a host `Qwen3` model.
    InspectSinks {
        #[arg(long, default_value = hf_hub::DEFAULT_HOST_SPEC)]
        host: PathBuf,
        #[arg(long)]
        report: Option<PathBuf>,
    },
}

fn print_check_report(prog: &ast::CheckedProgram) {
    println!("========================================================================");
    println!(" Minsky v0.4 Geometric Typechecker & Typestate Verifier: PASS");
    println!("========================================================================");
    println!("  Module:              {}", prog.name);
    match &prog.mode {
        ast::ModuleMode::Standalone(st) => {
            println!(
                "  Target:              Standalone Qwen3ForCausalLM (d_model={}, layers={}, heads={}/{}, hd={}, max_ctx={})",
                st.d_model, st.num_layers, st.num_heads, st.num_kv_heads, st.head_dim, st.max_context
            );
        }
        ast::ModuleMode::Graft(gt) => {
            println!(
                "  Target:              Surgical Graft -> {} (host layers {:?}, mode={:?}, max_ctx={})",
                gt.host_model, gt.host_layers, gt.mode, gt.max_context
            );
        }
    }
    let n_pinned = prog.slices.iter().filter(|s| s.is_pinned_external).count();
    println!(
        "  Subspace Allocation: {}/{} orthogonal cols used ({} charts, {} slots [{} :in-span pinned])",
        prog.peak_cols_used,
        prog.total_budget_cols,
        prog.charts.len(),
        prog.slots.len(),
        n_pinned
    );
    if !prog.tables.is_empty() {
        println!("  Verified Associative Tables (Envelope-Verified Dual-Cone Minimax Margins):");
        for td in &prog.tables {
            let taus_str: Vec<String> = td
                .verified_tau_k
                .iter()
                .map(|t| format!("{:.3}", t))
                .collect();
            println!(
                "    - {:<24} ({:>3} rows, {}-key -> {:<14}) tau=[{}]  minimax-margin = {:+.3}",
                td.name,
                td.rows.len(),
                td.key_cols.len(),
                td.val_chart,
                taus_str.join(", "),
                td.verified_partial_margin
            );
        }
    }
}

fn ensure_suite_passed(res: &serde_json::Value) -> Result<()> {
    let passed = res["passed"].as_u64().unwrap_or(0);
    let total = res["total"].as_u64().unwrap_or(0);
    if passed < total {
        bail!(
            "VerificationFailure: test suite '{}' passed {}/{} cases",
            res["suite"].as_str().unwrap_or("<unnamed>"),
            passed,
            total
        );
    }
    Ok(())
}

fn run_cli() -> Result<()> {
    linalg::ensure_runtime_thread_pool();
    let cli = Cli::parse();

    match cli.command {
        Commands::Expand { input } => {
            let mut env = macro_expand::MacroEnv::new();
            let forms = env.load_and_expand_file(&input)?;
            for f in forms {
                println!("{}\n", f.pretty(0));
            }
        }
        Commands::Check { input } => {
            let prog = compile_check_file(&input)?;
            print_check_report(&prog);
        }
        Commands::CheckProbes { input, host } => {
            let prog = compile_check_file(&input)?;
            let pp = prog.probes_path.as_ref().ok_or_else(|| {
                anyhow::anyhow!("module '{}' has no `(defprobes \"...\")` declaration", prog.name)
            })?;
            let tok_opt = match hf_hub::resolve_model_dir(&host) {
                Ok(dir) => Some(bpe::Qwen3Tokenizer::from_dir(&dir)?),
                Err(_) if host == std::path::Path::new(hf_hub::DEFAULT_HOST_SPEC) => {
                    eprintln!(
                        "[minskyc] Note: host '{}' not found in local HF cache; running offline structural/pole/span check only.",
                        host.display()
                    );
                    None
                }
                Err(e) => return Err(e),
            };
            let summary = probes::validate_probes_manifest(&prog, pp, tok_opt.as_ref())?;
            println!(
                "[minskyc] Probe manifest {:?} VALID ({} records, {} background, BPE-checked={})",
                pp,
                summary.total_records,
                summary.background_records,
                tok_opt.is_some()
            );
            let mut keys: Vec<&String> = summary.probe_pos_counts.keys().collect();
            keys.sort();
            for k in keys {
                println!("  - {:<22}: {} positive labeled spans/positions", k, summary.probe_pos_counts[k]);
            }
            for w in &summary.warnings {
                eprintln!("  [warning] {}", w);
            }
        }
        Commands::Build {
            input,
            out,
            test_suite,
        } => {
            let prog = compile_check_file(&input)?;
            print_check_report(&prog);
            let sum = synth::synthesize_standalone(&prog, &out)?;
            println!(
                "\n[minskyc] Synthesized standalone BF16 Qwen3 checkpoint + symbols.safetensors -> {:?} ({} active SwiGLU neurons)",
                out, sum.total_active_neurons
            );
            if let Some(sp) = test_suite {
                let res = eval::verify_standalone_checkpoint(&out, &sp, false)?;
                println!("{}", serde_json::to_string_pretty(&res)?);
                ensure_suite_passed(&res)?;
            }
        }
        Commands::Graft {
            input,
            host,
            mode,
            device,
            allow_overlay_drift,
            save_ckpt,
            eval_suite,
            report,
            xray_prompt,
        } => {
            let dev_pref = cuda_backend::ComputeDevice::parse(&device)?;
            let prog = compile_check_file(&input)?;
            print_check_report(&prog);
            let host_dir = hf_hub::resolve_model_dir(&host)?;
            let res = graft::run_graft_pipeline(
                &prog,
                &host_dir,
                &mode,
                dev_pref,
                allow_overlay_drift,
                save_ckpt.as_deref(),
                eval_suite.as_deref(),
                &xray_prompt,
            )?;
            let pretty = serde_json::to_string_pretty(&res)?;
            println!("{}", pretty);
            if let Some(rp) = report {
                if let Some(parent) = rp.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&rp, &pretty)?;
                println!("[minskyc] Saved graft verification report -> {:?}", rp);
            }
        }
        Commands::Verify { ckpt, suite, xray } => {
            let res = eval::verify_standalone_checkpoint(&ckpt, &suite, xray)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            ensure_suite_passed(&res)?;
        }
        Commands::EvalGraft {
            ckpt,
            suite,
            baseline_host,
            device,
            min_accuracy,
            report,
        } => {
            let dev_pref = cuda_backend::ComputeDevice::parse(&device)?;
            let resolved_base = match baseline_host {
                Some(ref h) => Some(hf_hub::resolve_model_dir(h)?),
                None => None,
            };
            let res = eval::evaluate_saved_graft_checkpoint(
                &ckpt,
                &suite,
                resolved_base.as_deref(),
                dev_pref,
            )?;
            let pretty = serde_json::to_string_pretty(&res)?;
            println!("{}", pretty);
            if let Some(rp) = report {
                if let Some(p) = rp.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&rp, &pretty)?;
                println!("[minskyc] Saved evaluation report -> {:?}", rp);
            }
            if min_accuracy > 0.0 {
                let mut tot_p = 0u64;
                let mut tot_n = 0u64;
                if let Some(obj) = res["exact_suites"].as_object() {
                    for v in obj.values() {
                        tot_p += v["passed"].as_u64().unwrap_or(0);
                        tot_n += v["total"].as_u64().unwrap_or(0);
                    }
                }
                if let Some(obj) = res["contains_suites"].as_object() {
                    for v in obj.values() {
                        tot_p += v["passed"].as_u64().unwrap_or(0);
                        tot_n += v["total"].as_u64().unwrap_or(0);
                    }
                }
                let pct = if tot_n > 0 {
                    100.0 * (tot_p as f64) / (tot_n as f64)
                } else {
                    100.0
                };
                if pct < min_accuracy {
                    bail!(
                        "VerificationFailure: combined accuracy {:.2}% ({}/{}) < --min-accuracy {:.2}%",
                        pct,
                        tot_p,
                        tot_n,
                        min_accuracy
                    );
                }
            }
        }
        Commands::InitAtlas {
            d_model,
            specs,
            out,
        } => {
            let mut parsed: Vec<(String, usize)> = Vec::new();
            let mut tot_w = 0usize;
            for part in specs.split(',') {
                let kv: Vec<&str> = part.trim().split(':').collect();
                if kv.len() != 2 {
                    bail!("invalid --specs entry '{}'; expected name:width", part);
                }
                let w: usize = kv[1].parse()?;
                tot_w += w;
                parsed.push((kv[0].to_string(), w));
            }
            if tot_w > d_model {
                bail!("total atlas width {} > d_model {}", tot_w, d_model);
            }
            let mut rng = codebook::Sha256Rng::new("minsky::init_atlas");
            let mut mat = vec![0.0f32; d_model * tot_w];
            for v in &mut mat {
                *v = rng.next_normal() as f32;
            }
            let q = linalg::qr_orthonormalize(&mat, d_model, tot_w)?;
            let mut items = Vec::new();
            let mut col_off = 0usize;
            for (t_nm, w) in parsed {
                let mut sub = vec![0.0f32; d_model * w];
                for r in 0..d_model {
                    for c in 0..w {
                        sub[r * w + c] = q[r * tot_w + col_off + c];
                    }
                }
                items.push((t_nm, vec![d_model, w], sub));
                col_off += w;
            }
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            safetensors_io::write_safetensors_bf16(&out, &items)?;
            println!(
                "[minskyc] Wrote physical .safetensors atlas ({} tensors) -> {:?}",
                items.len(),
                out
            );
        }
        Commands::InspectSinks { host, report } => {
            let host_dir = hf_hub::resolve_model_dir(&host)?;
            let res = xray::inspect_host_attention_sinks(&host_dir)?;
            if let Some(rp) = report {
                if let Some(p) = rp.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&rp, serde_json::to_string_pretty(&res)?)?;
                println!("[minskyc] Saved sink inspection report -> {:?}", rp);
            }
        }
    }
    Ok(())
}

fn main() {
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    if let Err(err) = run_cli() {
        let msg = format!("{:#}", err);
        let rendered = sexpr::format_diagnostic_with_snippet(
            &msg,
            Some(macro_expand::EMBEDDED_STD_FFI_MSK),
        );
        eprintln!("{}", rendered);
        std::process::exit(1);
    }
}
