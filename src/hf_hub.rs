//! Portable HuggingFace Model Directory & Local Cache Resolver (`src/hf_hub.rs`).
//!
//! Resolves either a local filesystem directory or a HuggingFace repo ID (`<org>/<repo>`,
//! e.g. `"Qwen/Qwen3-4B"`) from `$HF_HUB_CACHE`, `$HF_HOME/hub`, or `$HOME/.cache/huggingface/hub`,
//! with zero hardcoded user paths in the compiler binary.

use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

pub const DEFAULT_HOST_SPEC: &str = "Qwen/Qwen3-4B";

fn candidate_hf_hub_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(c) = std::env::var("HF_HUB_CACHE") {
        roots.push(PathBuf::from(c));
    }
    if let Ok(h) = std::env::var("HF_HOME") {
        roots.push(Path::new(&h).join("hub"));
    }
    if let Ok(home) = std::env::var("HOME") {
        roots.push(Path::new(&home).join(".cache/huggingface/hub"));
    }
    roots
}

/// Resolve a `--host` path or HuggingFace `<org>/<repo>` identifier to a concrete snapshot directory.
pub fn resolve_model_dir(spec: &Path) -> Result<PathBuf> {
    if spec.exists() {
        return Ok(spec.to_path_buf());
    }
    let raw = spec.to_string_lossy();
    let mut searched = Vec::new();

    if let Some((org, repo)) = raw.split_once('/') {
        if !org.is_empty() && !repo.is_empty() && !repo.contains('/') {
            let folder_name = format!("models--{}--{}", org, repo);
            for root in candidate_hf_hub_roots() {
                let repo_dir = root.join(&folder_name);
                searched.push(repo_dir.clone());
                if !repo_dir.exists() {
                    continue;
                }
                let ref_main = repo_dir.join("refs/main");
                if let Ok(rev) = std::fs::read_to_string(&ref_main) {
                    let snap = repo_dir.join("snapshots").join(rev.trim());
                    if snap.join("config.json").exists() {
                        return Ok(snap);
                    }
                }
                let snaps_dir = repo_dir.join("snapshots");
                if let Ok(rd) = std::fs::read_dir(&snaps_dir) {
                    let mut entries: Vec<PathBuf> = rd
                        .filter_map(|e| e.ok().map(|x| x.path()))
                        .filter(|p| p.join("config.json").exists())
                        .collect();
                    entries.sort();
                    if let Some(last) = entries.pop() {
                        return Ok(last);
                    }
                }
            }
        }
    }

    bail!(
        "Could not locate host model {:?}.\n  \
         Pass a local directory containing `config.json` + `.safetensors`, or download `{}` into your local HuggingFace cache.\n  \
         Searched HF cache paths: {:?}",
        spec,
        raw,
        searched
    )
}

/// Copy standard HuggingFace tokenizer & generation metadata files from `host_dir` into `out_dir`
/// so grafted checkpoints load directly in `AutoTokenizer.from_pretrained` / `vLLM` / `SGLang`.
pub fn copy_host_tokenizer_files(host_dir: &Path, out_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    const FILES: &[&str] = &[
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
    ];
    for name in FILES {
        let src = host_dir.join(name);
        if src.is_file() {
            let dst = out_dir.join(name);
            if src != dst {
                std::fs::copy(&src, &dst)?;
            }
        }
    }
    Ok(())
}
