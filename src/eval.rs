//! Domain-Agnostic Pure-Rust Benchmark & Verification Harness (`src/eval.rs`).
//!
//! Evaluates external declarative JSON test manifests (`examples/tests/*.json`) against
//! compiled standalone checkpoints (`vocab.json` + `model.safetensors`) or grafted BPE
//! checkpoints (`Qwen3Tokenizer` + `Qwen3Model`), using `CudaQwen3Engine` when available.

use crate::bpe::Qwen3Tokenizer;
use crate::cuda_backend::CudaQwen3Engine;
use crate::linalg::{default_blas_workers, set_blas_threads};
use crate::qwen3::{argmax_f32, Qwen3Model};
use crate::synth::StandaloneVocabFile;
use anyhow::{anyhow, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandaloneTestSuiteFile {
    pub name: String,
    pub cases: Vec<StandaloneTokenCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandaloneTokenCase {
    pub tokens: Vec<String>,
    pub expected: String,
}

pub fn verify_standalone_checkpoint(
    ckpt_dir: &Path,
    suite_path: &Path,
    run_xray: bool,
) -> Result<Value> {
    let model = Qwen3Model::load_from_dir(ckpt_dir)?;
    let vf: StandaloneVocabFile = serde_json::from_slice(
        &std::fs::read(ckpt_dir.join("vocab.json")).context("reading checkpoint vocab.json")?,
    )?;
    let suite: StandaloneTestSuiteFile = serde_json::from_slice(
        &std::fs::read(suite_path)
            .with_context(|| format!("reading standalone test suite {:?}", suite_path))?,
    )?;

    let mut hits = 0usize;
    let mut xray_printed = false;
    let mut first_case_trace: Option<(Vec<u32>, Vec<String>)> = None;
    let mut details = Vec::with_capacity(suite.cases.len());
    for c in &suite.cases {
        let mut ids = vec![vf.bos_id as u32];
        for t in &c.tokens {
            let tid = *vf.token_to_id.get(t).ok_or_else(|| {
                anyhow!("test token '{}' not found in checkpoint vocab.json", t)
            })?;
            ids.push(tid as u32);
        }
        if first_case_trace.is_none() {
            first_case_trace = Some((ids.clone(), c.tokens.clone()));
        }
        let logits = model.forward_last_logits(&ids, None);
        let pred_id = argmax_f32(&logits);
        let pred_s = vf
            .id_to_token
            .get(pred_id)
            .cloned()
            .unwrap_or_else(|| format!("#{}", pred_id));
        let ok = pred_s == c.expected;
        if ok {
            hits += 1;
        } else if run_xray && !xray_printed {
            xray_printed = true;
            xray_standalone_trace(&model, ckpt_dir, &ids, &c.tokens)?;
        }
        details.push(json!({
            "prompt": c.tokens.join(" "),
            "gold": c.expected,
            "pred": pred_s,
            "exact": ok,
        }));
    }

    // Always emit X-Ray trace on `--xray` even when 100% of cases pass!
    if run_xray && !xray_printed {
        if let Some((ids, toks)) = first_case_trace {
            xray_standalone_trace(&model, ckpt_dir, &ids, &toks)?;
        }
    }

    Ok(json!({
        "suite": suite.name,
        "passed": hits,
        "total": suite.cases.len(),
        "accuracy_pct": 100.0 * (hits as f64) / (suite.cases.len().max(1) as f64),
        "details": details,
    }))
}

fn xray_standalone_trace(
    model: &Qwen3Model,
    ckpt_dir: &Path,
    ids: &[u32],
    toks: &[String],
) -> Result<()> {
    let sym_j: Value = serde_json::from_slice(&std::fs::read(ckpt_dir.join("symbols.json"))?)?;
    let sym_st = crate::safetensors_io::SafetensorsStore::open_dir_or_file(
        &ckpt_dir.join("symbols.safetensors"),
    )?;
    let d = model.config.hidden_size;
    let seq_len = ids.len();
    let mut h = model.embed_sequence(ids);
    eprintln!("  [X-Ray Trace] tokens = <bos> {}", toks.join(" "));
    for l in 0..model.config.num_hidden_layers {
        let pa = model.forward_layer_attn(l, &h, seq_len, None);
        h = model.forward_layer_mlp(l, &pa, seq_len);
        eprintln!("  --- After Layer {} ---", l);
        if let Some(smap) = sym_j["slots"].as_object() {
            for (sn, sv) in smap {
                let gain = sv["gain"].as_f64().unwrap_or(1.0) as f32;
                let is_opt = sv["is_optional"].as_bool().unwrap_or(false);
                let u_key = sv["u_write_tensor"].as_str().unwrap_or("");
                let (_, u_mat) = sym_st.load_f32(u_key)?;
                let w = sv["width"].as_u64().unwrap_or(0) as usize;
                if w == 0 {
                    continue;
                }
                let cb_key = format!("slot.{}.V_codebook", sn);
                let poles: Vec<String> = sv["poles"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let cb_opt = sym_st.load_f32(&cb_key).ok();

                let mut summaries = Vec::new();
                for t in 1..seq_len {
                    let row = &h[t * d..(t + 1) * d];
                    let mut coords = vec![0.0f32; w];
                    for c_i in 0..w {
                        let mut dot = 0.0f32;
                        for r in 0..d {
                            dot += row[r] * u_mat[r * w + c_i];
                        }
                        coords[c_i] = dot / gain;
                    }
                    let (pres, intr) = if is_opt {
                        (coords[0] * std::f32::consts::SQRT_2, &coords[1..])
                    } else {
                        (1.0f32, &coords[..])
                    };
                    let mult = if is_opt {
                        std::f32::consts::SQRT_2
                    } else {
                        1.0
                    };
                    let intr_norm: f32 =
                        intr.iter().map(|v| v * v).sum::<f32>().sqrt() * mult;
                    if (pres.abs() < 0.12 || !is_opt) && intr_norm < 0.12 {
                        continue;
                    }
                    let best_pole = if let Some((_, ref cb_v)) = cb_opt {
                        let dim = intr.len();
                        let mut best = ("?", f32::NEG_INFINITY);
                        for (pi, pn) in poles.iter().enumerate() {
                            let mut s = 0.0f32;
                            for c_i in 0..dim {
                                s += (intr[c_i] * mult) * cb_v[pi * dim + c_i];
                            }
                            if s > best.1 {
                                best = (pn.as_str(), s);
                            }
                        }
                        format!("{}:{:.2}", best.0, best.1)
                    } else if intr.len() == 1 {
                        format!("scalar={:+.3}", intr[0] * mult)
                    } else {
                        format!("sym_norm={:.2}", intr_norm)
                    };
                    summaries.push(format!(
                        "t{}({}):c0={:.2},{}",
                        t,
                        toks[t - 1],
                        pres,
                        best_pole
                    ));
                }
                if !summaries.is_empty() {
                    eprintln!("    {:<15} -> {}", sn, summaries.join(" | "));
                }
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraftEvalSuiteFile {
    pub name: String,
    #[serde(default)]
    pub exact_suites: Vec<ExactGenSuiteSpec>,
    #[serde(default)]
    pub contains_suites: Vec<ContainsGenSuiteSpec>,
    #[serde(default)]
    pub kl_genres: Vec<KlGenreSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExactGenSuiteSpec {
    pub id: String,
    pub max_new_tokens: usize,
    pub cases: Vec<ExactGenCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExactGenCase {
    pub group: String,
    pub prompt: String,
    pub expected: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContainsGenSuiteSpec {
    pub id: String,
    pub max_new_tokens: usize,
    pub cases: Vec<ContainsGenCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContainsGenCase {
    pub label: String,
    pub prompt: String,
    pub accept_any: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KlGenreSpec {
    pub genre: String,
    pub passages: Vec<String>,
}

pub struct PrecomputedKlBaseline {
    pub genres: Vec<(String, Vec<(Vec<u32>, Vec<f32>)>)>,
}

pub fn load_graft_eval_suite(path: &Path) -> Result<GraftEvalSuiteFile> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading graft eval suite {:?}", path))?;
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn precompute_kl_baseline(
    base_model: &Qwen3Model,
    tok: &Qwen3Tokenizer,
    suite: &GraftEvalSuiteFile,
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<PrecomputedKlBaseline> {
    let flat_in: Vec<(usize, Vec<u32>)> = suite
        .kl_genres
        .iter()
        .enumerate()
        .flat_map(|(gi, gs)| gs.passages.iter().map(move |p| (gi, tok.encode(p))))
        .collect();

    let flat_out: Vec<(usize, Vec<u32>, Vec<f32>)> = if let Some(ref mut gpu) = gpu_opt {
        let mut out = Vec::with_capacity(flat_in.len());
        for (gi, ids) in flat_in {
            let lp = gpu.forward_all_log_probs(base_model, &ids)?;
            out.push((gi, ids, lp));
        }
        out
    } else {
        set_blas_threads(1);
        let res = flat_in
            .into_par_iter()
            .map(|(gi, ids)| {
                let lp = base_model.forward_all_log_probs(&ids);
                (gi, ids, lp)
            })
            .collect();
        set_blas_threads(default_blas_workers());
        res
    };

    let mut genres = Vec::with_capacity(suite.kl_genres.len());
    for (gi, gs) in suite.kl_genres.iter().enumerate() {
        let items: Vec<(Vec<u32>, Vec<f32>)> = flat_out
            .iter()
            .filter(|(idx, _, _)| *idx == gi)
            .map(|(_, ids, lp)| (ids.clone(), lp.clone()))
            .collect();
        genres.push((gs.genre.clone(), items));
    }
    Ok(PrecomputedKlBaseline { genres })
}

pub fn evaluate_graft_suite(
    model: &Qwen3Model,
    tok: &Qwen3Tokenizer,
    suite: &GraftEvalSuiteFile,
    kl_base: &PrecomputedKlBaseline,
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<Value> {
    let mut exact_reports = serde_json::Map::new();
    for es in &suite.exact_suites {
        let encoded: Vec<Vec<u32>> = es.cases.iter().map(|c| tok.encode(&c.prompt)).collect();
        let gen_ids = if let Some(ref mut gpu) = gpu_opt {
            gpu.generate_greedy_batch(model, &encoded, es.max_new_tokens)?
        } else {
            model.generate_greedy_batch(&encoded, es.max_new_tokens)
        };
        let preds: Vec<String> = gen_ids.iter().map(|ids| tok.decode(ids)).collect();

        let mut total_hits = 0usize;
        let mut by_group: HashMap<String, (usize, usize)> = HashMap::new();
        let mut sample_failures = Vec::new();
        for (c, pred) in es.cases.iter().zip(preds.iter()) {
            let ok = pred == &c.expected;
            if ok {
                total_hits += 1;
            } else if sample_failures.len() < 12 {
                sample_failures.push(json!({
                    "group": c.group,
                    "gold": c.expected,
                    "pred": pred,
                    "prompt": c.prompt,
                }));
            }
            let e = by_group.entry(c.group.clone()).or_insert((0, 0));
            if ok {
                e.0 += 1;
            }
            e.1 += 1;
        }
        let mut g_keys: Vec<String> = by_group.keys().cloned().collect();
        g_keys.sort();
        let mut g_map = serde_json::Map::new();
        for gk in g_keys {
            let (h, tot) = by_group[&gk];
            g_map.insert(
                gk,
                Value::String(format!(
                    "{}/{} ({:.1}%)",
                    h,
                    tot,
                    100.0 * (h as f64) / (tot.max(1) as f64)
                )),
            );
        }
        exact_reports.insert(
            es.id.clone(),
            json!({
                "overall": format!(
                    "{}/{} ({:.1}%)",
                    total_hits,
                    es.cases.len(),
                    100.0 * (total_hits as f64) / (es.cases.len().max(1) as f64)
                ),
                "passed": total_hits,
                "total": es.cases.len(),
                "by_group": Value::Object(g_map),
                "sample_failures": sample_failures,
            }),
        );
    }

    let mut contains_reports = serde_json::Map::new();
    for cs in &suite.contains_suites {
        let encoded: Vec<Vec<u32>> = cs.cases.iter().map(|c| tok.encode(&c.prompt)).collect();
        let gen_ids = if let Some(ref mut gpu) = gpu_opt {
            gpu.generate_greedy_batch(model, &encoded, cs.max_new_tokens)?
        } else {
            model.generate_greedy_batch(&encoded, cs.max_new_tokens)
        };
        let mut hits = 0usize;
        let mut details = Vec::with_capacity(cs.cases.len());
        for (c, g_ids) in cs.cases.iter().zip(gen_ids.iter()) {
            let gen_s = tok.decode(g_ids).trim().to_string();
            let low = gen_s.to_lowercase();
            let ok = c
                .accept_any
                .iter()
                .any(|ap| low.starts_with(&ap.to_lowercase()) || low.contains(&ap.to_lowercase()));
            if ok {
                hits += 1;
            }
            details.push(json!({
                "label": c.label,
                "expected_any": c.accept_any,
                "generated": gen_s,
                "ok": ok,
            }));
        }
        contains_reports.insert(
            cs.id.clone(),
            json!({
                "overall": format!(
                    "{}/{} ({:.1}%)",
                    hits,
                    cs.cases.len(),
                    100.0 * (hits as f64) / (cs.cases.len().max(1) as f64)
                ),
                "passed": hits,
                "total": cs.cases.len(),
                "details": details,
            }),
        );
    }

    let flat_kl: Vec<(String, f64)> = if let Some(ref mut gpu) = gpu_opt {
        let mut res = Vec::new();
        for (genre, items) in &kl_base.genres {
            for (ids, clean_lp) in items {
                let graft_lp = gpu.forward_all_log_probs(model, ids)?;
                let kv = model.mean_kl_from_log_probs(clean_lp, &graft_lp, ids.len());
                res.push((genre.clone(), kv));
            }
        }
        res
    } else {
        set_blas_threads(1);
        let res = kl_base
            .genres
            .par_iter()
            .flat_map(|(genre, items)| {
                let g_cl = genre.clone();
                items
                    .par_iter()
                    .map(move |(ids, clean_lp)| {
                        let graft_lp = model.forward_all_log_probs(ids);
                        let kv = model.mean_kl_from_log_probs(clean_lp, &graft_lp, ids.len());
                        (g_cl.clone(), kv)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        set_blas_threads(default_blas_workers());
        res
    };

    let mut kl_by_genre = serde_json::Map::new();
    let mut all_kls = Vec::new();
    for (genre, _) in &kl_base.genres {
        let gk: Vec<f64> = flat_kl
            .iter()
            .filter(|(g, _)| g == genre)
            .map(|(_, kv)| {
                all_kls.push(*kv);
                (*kv * 1e6).round() / 1e6
            })
            .collect();
        let mean_g = if gk.is_empty() {
            0.0
        } else {
            gk.iter().sum::<f64>() / (gk.len() as f64)
        };
        kl_by_genre.insert(
            genre.clone(),
            json!({
                "passages": gk,
                "mean_kl": (mean_g * 1e6).round() / 1e6,
            }),
        );
    }
    all_kls.sort_by(f64::total_cmp);
    let med_kl = if all_kls.is_empty() {
        0.0
    } else {
        all_kls[all_kls.len() / 2]
    };
    let mean_kl = if all_kls.is_empty() {
        0.0
    } else {
        all_kls.iter().sum::<f64>() / (all_kls.len() as f64)
    };

    Ok(json!({
        "suite": suite.name,
        "exact_suites": Value::Object(exact_reports),
        "contains_suites": Value::Object(contains_reports),
        "kl_divergence": {
            "median_kl": (med_kl * 1e6).round() / 1e6,
            "mean_kl": (mean_kl * 1e6).round() / 1e6,
            "by_genre": Value::Object(kl_by_genre),
        }
    }))
}

/// Reload a saved HuggingFace grafted checkpoint (`vocab.json` + `merges.txt` + `model*.safetensors`)
/// from disk and evaluate a benchmark suite (`exact_suites`, `contains_suites`, and optional `kl_divergence`
/// against `baseline_host_dir` if provided).
pub fn evaluate_saved_graft_checkpoint(
    ckpt_dir: &Path,
    suite_path: &Path,
    baseline_host_dir: Option<&Path>,
    device_pref: crate::cuda_backend::ComputeDevice,
) -> Result<Value> {
    let suite = load_graft_eval_suite(suite_path)?;
    let tok = Qwen3Tokenizer::from_dir(ckpt_dir)?;

    let kl_base = if let Some(host_dir) = baseline_host_dir {
        let base_model = Qwen3Model::load_from_dir(host_dir)?;
        let mut base_gpu = CudaQwen3Engine::try_init_for_model(&base_model, device_pref)?;
        precompute_kl_baseline(&base_model, &tok, &suite, base_gpu.as_mut())?
    } else {
        PrecomputedKlBaseline { genres: Vec::new() }
    };

    let model = Qwen3Model::load_from_dir(ckpt_dir)?;
    let mut gpu = CudaQwen3Engine::try_init_for_model(&model, device_pref)?;
    evaluate_graft_suite(&model, &tok, &suite, &kl_base, gpu.as_mut())
}
