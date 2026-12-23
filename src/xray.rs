//! Compile-Time Layer X-Ray Invariant Verifier & Host Sink Mechanistic Inspector (`src/xray.rs`).
//!
//! Verifies immediately after linking each layer `hl` (across ALL tokens `0..tl`, including `t = 0`!) that:
//!   1. Background multigenre sequences experience near-zero guest perturbation (`bg_max_rel_delta`),
//!   2. `OverlayScope` enforces strict background non-interference (`bail!` on leak unless `--allow-overlay-drift`).

use anyhow::{bail, Result};
use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub struct LayerXrayReport {
    pub layer: usize,
    pub appended_neurons: usize,
    pub appended_heads: usize,
    pub vacated_neurons: usize,
    pub vacated_kv_groups: usize,
    pub mlp_gschur_snr_db: Option<f64>,
    pub attn_gschur_snr_db: Option<f64>,
    pub bg_active_token_frac: f64,
    pub bg_max_rel_delta: f64,
}

impl LayerXrayReport {
    pub fn to_json(&self) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("layer".to_string(), json!(self.layer));
        obj.insert("appended_neurons".to_string(), json!(self.appended_neurons));
        obj.insert("appended_heads".to_string(), json!(self.appended_heads));
        if self.vacated_neurons > 0 || self.vacated_kv_groups > 0 {
            obj.insert("vacated_neurons".to_string(), json!(self.vacated_neurons));
            obj.insert(
                "vacated_kv_groups".to_string(),
                json!(self.vacated_kv_groups),
            );
        }
        if let Some(snr) = self.mlp_gschur_snr_db {
            obj.insert(
                "mlp_gschur_snr_db".to_string(),
                json!((snr * 100.0).round() / 100.0),
            );
        }
        if let Some(snr) = self.attn_gschur_snr_db {
            obj.insert(
                "attn_gschur_snr_db".to_string(),
                json!((snr * 100.0).round() / 100.0),
            );
        }
        obj.insert(
            "bg_active_token_frac".to_string(),
            json!((self.bg_active_token_frac * 1e6).round() / 1e6),
        );
        obj.insert(
            "bg_max_rel_delta".to_string(),
            json!((self.bg_max_rel_delta * 1e6).round() / 1e6),
        );
        Value::Object(obj)
    }
}

/// Measure relative guest residual perturbation `||h_after - h_clean||_2 / ||h_clean||_2`
/// across ALL token positions `0..tl` (including `t = 0`!) of background calibration records.
#[allow(clippy::too_many_arguments)]
pub fn measure_background_perturbation(
    layer: usize,
    appended_neurons: usize,
    appended_heads: usize,
    vacated_neurons: usize,
    vacated_kv_groups: usize,
    mlp_gschur_snr_db: Option<f64>,
    attn_gschur_snr_db: Option<f64>,
    clean_out_seqs: &[Vec<f32>],
    graft_out_seqs: &[Vec<f32>],
    bg_indices: &[usize],
    d_orig: usize,
    d_cur: usize,
) -> LayerXrayReport {
    let mut tot_toks = 0usize;
    let mut active_toks = 0usize;
    let mut max_rel = 0.0f64;

    for &ri in bg_indices {
        let c_seq = &clean_out_seqs[ri];
        let g_seq = &graft_out_seqs[ri];
        let tl = g_seq.len() / d_cur;
        for t in 0..tl {
            let c_row = &c_seq[t * d_cur..t * d_cur + d_orig];
            let g_row = &g_seq[t * d_cur..t * d_cur + d_orig];
            let mut diff2 = 0.0f64;
            let mut base2 = 0.0f64;
            for j in 0..d_orig {
                let dv = (g_row[j] - c_row[j]) as f64;
                let bv = c_row[j] as f64;
                diff2 += dv * dv;
                base2 += bv * bv;
            }
            let rel = (diff2 / base2.max(1e-9)).sqrt();
            if rel > max_rel {
                max_rel = rel;
            }
            if rel > 2e-3 {
                active_toks += 1;
            }
            tot_toks += 1;
        }
    }

    let frac = if tot_toks > 0 {
        (active_toks as f64) / (tot_toks as f64)
    } else {
        0.0
    };

    LayerXrayReport {
        layer,
        appended_neurons,
        appended_heads,
        vacated_neurons,
        vacated_kv_groups,
        mlp_gschur_snr_db,
        attn_gschur_snr_db,
        bg_active_token_frac: frac,
        bg_max_rel_delta: max_rel,
    }
}

/// Enforce X-Ray background non-interference contract (`bg_active_token_frac <= 0.025` and `bg_max_rel_delta <= 0.035`).
pub fn verify_xray_background_contract(
    mode_label: &str,
    reports: &[LayerXrayReport],
    allow_overlay_drift: bool,
) -> Result<()> {
    for xr in reports {
        let failed = xr.bg_active_token_frac > 0.025 || xr.bg_max_rel_delta > 0.035;
        if failed && !allow_overlay_drift {
            bail!(
                "XrayBackgroundInterferenceError [{}] at host layer L{:02}: bg_active_token_frac={:.4} (limit 0.0250), bg_max_rel_delta={:.5} (limit 0.0350). Use `--mode extend` / `(:extend-width N)` for zero out-of-scope interference, or pass `--allow-overlay-drift` to override.",
                mode_label,
                xr.layer,
                xr.bg_active_token_frac,
                xr.bg_max_rel_delta
            );
        }
    }
    Ok(())
}

/// Pure-Rust mechanistic inspection of how a pretrained `Qwen3Model` natively implements
/// attention sinks, `t = 0` massive activations, value/output suppression, and `t = 0` lexical preservation.
pub fn inspect_host_attention_sinks(host_dir: &std::path::Path) -> Result<Value> {
    use crate::bpe::Qwen3Tokenizer;
    use crate::linalg::linear_f32;
    use crate::qwen3::{apply_rope_in_place, rms_norm_in_place_heads, rms_norm_rows, Qwen3Model};

    let tok = Qwen3Tokenizer::from_dir(host_dir)?;
    let model = Qwen3Model::load_from_dir(host_dir)?;
    let d = model.config.hidden_size;
    let eps = model.config.rms_norm_eps as f32;
    let nl = model.layers.len();

    let prompts = [
        "From auth to ledger, route the packet to port ",
        "To ledger from auth, route the packet to port ",
        "To auth from ledger, route the packet to port ",
        "route(source=\"auth\", target=\"ledger\") -> port ",
        "{\"target\": \"ledger\", \"source\": \"auth\"} -> port ",
        "Zorvan was born in 1938 and lived 47 years. Zorvan died in the year ",
        "In 1789, the French Revolution transformed European political institutions and law.",
        "def compute_checksum(payload: bytes) -> int:\n    acc = 0\n    return acc",
        "The eigenvalues of a symmetric real matrix are always real numbers.",
    ];

    let encoded: Vec<Vec<u32>> = prompts.iter().map(|p| tok.encode(p)).collect();
    let decoded_toks: Vec<Vec<String>> = encoded
        .iter()
        .map(|ids| ids.iter().map(|&id| tok.decode(&[id])).collect())
        .collect();

    println!("=== Tokenization of t=0..3 across 9 diagnostic prompts ===");
    for (pi, toks) in decoded_toks.iter().enumerate() {
        let preview: Vec<String> = toks
            .iter()
            .take(6)
            .enumerate()
            .map(|(i, s)| format!("t{}={:?}", i, s))
            .collect();
        println!("  P{}: {}", pi, preview.join("  "));
    }

    let is_punct = |s: &str| -> bool {
        let st = s.trim();
        st.is_empty()
            || matches!(
                st,
                "," | "." | ":" | ";" | "\"" | "'" | "(" | ")" | "{" | "}" | "->" | "<-" | "=\"" | "\":"
            )
    };

    let mut cur_h: Vec<Vec<f32>> = encoded.iter().map(|ids| model.embed_sequence(ids)).collect();
    let mut layer_summaries = Vec::new();

    println!(
        "\n{:>3} | {:>7} {:>7} {:>6} | {:>6} {:>6} {:>6} | {:>5} {:>5} {:>5} {:>5} | {:>6} {:>6} {:>6}",
        "Lyr", "RMS(t0)", "RMS(t+)", "Ratio", "cos_h0", "cos_ln0", "lex0/t+",
        "p0>.5", "p0>.8", "slf>.5", "pnc>.4", "dLogit", "V0/V+", "OV0/OV+"
    );
    println!("{}", "-".repeat(114));

    for l in 0..nl {
        let lyr = &model.layers[l];
        let hd = lyr.head_dim;
        let half = hd / 2;
        let nh = lyr.num_heads;
        let nkv = lyr.num_kv_heads;
        let gqa = nh / nkv;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut rms_t0_sum = 0.0f64;
        let mut rms_tp_sum = 0.0f64;
        let mut tp_cnt = 0usize;
        let mut h0_vecs: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        let mut xln_seqs: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        let mut ln0_vecs: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());

        for h in &cur_h {
            let sl = h.len() / d;
            let mut x_ln = vec![0.0f32; sl * d];
            rms_norm_rows(h, sl, d, &lyr.input_layernorm, eps, &mut x_ln);

            let mut ss0 = 0.0f64;
            for j in 0..d {
                ss0 += (h[j] as f64) * (h[j] as f64);
            }
            rms_t0_sum += (ss0 / (d as f64)).sqrt();
            h0_vecs.push(h[0..d].to_vec());
            ln0_vecs.push(x_ln[0..d].to_vec());

            for t in 1..sl {
                let mut sst = 0.0f64;
                for j in 0..d {
                    let v = h[t * d + j] as f64;
                    sst += v * v;
                }
                rms_tp_sum += (sst / (d as f64)).sqrt();
                tp_cnt += 1;
            }
            xln_seqs.push(x_ln);
        }

        let mean_cos = |vecs: &[Vec<f32>]| -> f64 {
            let mut s = 0.0f64;
            let mut c = 0usize;
            for a in 0..vecs.len() {
                for b in (a + 1)..vecs.len() {
                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb = 0.0f64;
                    for j in 0..d {
                        let va = vecs[a][j] as f64;
                        let vb = vecs[b][j] as f64;
                        dot += va * vb;
                        na += va * va;
                        nb += vb * vb;
                    }
                    s += dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                    c += 1;
                }
            }
            s / (c as f64)
        };

        let cos_h0 = mean_cos(&h0_vecs);
        let cos_ln0 = mean_cos(&ln0_vecs);

        let l2_dist = |a: &[f32], b: &[f32]| -> f64 {
            let mut s = 0.0f64;
            for j in 0..d {
                let dv = (a[j] - b[j]) as f64;
                s += dv * dv;
            }
            s.sqrt()
        };
        let lex_diff_t0 = l2_dist(&xln_seqs[0][0..d], &xln_seqs[1][0..d]);
        let p0_to_idx = decoded_toks[0]
            .iter()
            .position(|s| s.trim().eq_ignore_ascii_case("to"))
            .unwrap_or(2);
        let p1_from_idx = decoded_toks[1]
            .iter()
            .position(|s| s.trim().eq_ignore_ascii_case("from"))
            .unwrap_or(2);
        let lex_diff_tp = l2_dist(
            &xln_seqs[0][p0_to_idx * d..(p0_to_idx + 1) * d],
            &xln_seqs[1][p1_from_idx * d..(p1_from_idx + 1) * d],
        );
        let lex_ratio = lex_diff_t0 / lex_diff_tp.max(1e-9);

        let mut head_p0_mass = vec![0.0f64; nh];
        let mut head_self_mass = vec![0.0f64; nh];
        let mut head_punct_mass = vec![0.0f64; nh];
        let mut head_dlogit_p0 = vec![0.0f64; nh];
        let mut head_lowfreq_frac = vec![0.0f64; nh];
        let mut head_v0_ratio = vec![0.0f64; nh];
        let mut head_ov0_ratio = vec![0.0f64; nh];
        let mut total_q_eval = 0usize;

        for (pi, x_ln) in xln_seqs.iter().enumerate() {
            let sl = x_ln.len() / d;
            let mut q_buf = vec![0.0f32; sl * qd];
            let mut k_buf = vec![0.0f32; sl * kvd];
            let mut v_buf = vec![0.0f32; sl * kvd];
            linear_f32(x_ln, sl, d, &lyr.q_proj, qd, &mut q_buf);
            linear_f32(x_ln, sl, d, &lyr.k_proj, kvd, &mut k_buf);
            linear_f32(x_ln, sl, d, &lyr.v_proj, kvd, &mut v_buf);

            rms_norm_in_place_heads(&mut q_buf, sl * nh, hd, &lyr.q_norm, eps);
            rms_norm_in_place_heads(&mut k_buf, sl * nkv, hd, &lyr.k_norm, eps);
            apply_rope_in_place(&mut q_buf, sl, nh, hd, 0, &model.inv_freq);
            apply_rope_in_place(&mut k_buf, sl, nkv, hd, 0, &model.inv_freq);

            for qh in 0..nh {
                let kh = qh / gqa;
                let mut v_head = vec![0.0f32; sl * hd];
                for t in 0..sl {
                    v_head[t * hd..(t + 1) * hd]
                        .copy_from_slice(&v_buf[t * kvd + kh * hd..t * kvd + (kh + 1) * hd]);
                }
                let mut wo_h = vec![0.0f32; d * hd];
                for r in 0..d {
                    wo_h[r * hd..(r + 1) * hd]
                        .copy_from_slice(&lyr.o_proj[r * qd + qh * hd..r * qd + (qh + 1) * hd]);
                }
                let mut ov_head = vec![0.0f32; sl * d];
                linear_f32(&v_head, sl, hd, &wo_h, d, &mut ov_head);

                let norm_slice = |xs: &[f32]| -> f64 {
                    xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
                };
                let v0 = norm_slice(&v_head[0..hd]);
                let ov0 = norm_slice(&ov_head[0..d]);
                let mut vp_s = 0.0f64;
                let mut ovp_s = 0.0f64;
                for t in 1..sl {
                    vp_s += norm_slice(&v_head[t * hd..(t + 1) * hd]);
                    ovp_s += norm_slice(&ov_head[t * d..(t + 1) * d]);
                }
                let denom_t = (sl - 1).max(1) as f64;
                head_v0_ratio[qh] += v0 / (vp_s / denom_t).max(1e-9);
                head_ov0_ratio[qh] += ov0 / (ovp_s / denom_t).max(1e-9);
            }

            for tq in 4..sl {
                total_q_eval += 1;
                for qh in 0..nh {
                    let kh = qh / gqa;
                    let qv = &q_buf[tq * qd + qh * hd..tq * qd + (qh + 1) * hd];
                    let mut scores = vec![0.0f32; tq + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for tk in 0..=tq {
                        let kv = &k_buf[tk * kvd + kh * hd..tk * kvd + (kh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qv[j] * kv[j];
                        }
                        let s = dot * scale;
                        scores[tk] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mean_other_s: f64 = scores[1..=tq]
                        .iter()
                        .map(|&x| x as f64)
                        .sum::<f64>()
                        / (tq as f64);
                    head_dlogit_p0[qh] += (scores[0] as f64) - mean_other_s;

                    let k0 = &k_buf[kh * hd..(kh + 1) * hd];
                    let km = &k_buf[(tq / 2) * kvd + kh * hd..(tq / 2) * kvd + (kh + 1) * hd];
                    let mut low_dl = 0.0f64;
                    let mut tot_dl = 0.0f64;
                    for m in 0..half {
                        let contrib = ((qv[m] * (k0[m] - km[m])
                            + qv[m + half] * (k0[m + half] - km[m + half]))
                            * scale) as f64;
                        tot_dl += contrib;
                        if m >= (half * 5) / 8 {
                            low_dl += contrib;
                        }
                    }
                    if tot_dl.abs() > 1e-3 {
                        head_lowfreq_frac[qh] += (low_dl / tot_dl).clamp(-2.0, 2.0);
                    }

                    let mut sum_e = 0.0f64;
                    let mut probs = vec![0.0f64; tq + 1];
                    for tk in 0..=tq {
                        let e = ((scores[tk] - max_s) as f64).exp();
                        probs[tk] = e;
                        sum_e += e;
                    }
                    for tk in 0..=tq {
                        probs[tk] /= sum_e;
                    }
                    head_p0_mass[qh] += probs[0];
                    head_self_mass[qh] += probs[tq];
                    let mut pm = 0.0f64;
                    for tk in 1..tq {
                        if is_punct(&decoded_toks[pi][tk]) {
                            pm += probs[tk];
                        }
                    }
                    head_punct_mass[qh] += pm;
                }
            }
        }

        let np = prompts.len() as f64;
        let nq = total_q_eval.max(1) as f64;
        for qh in 0..nh {
            head_p0_mass[qh] /= nq;
            head_self_mass[qh] /= nq;
            head_punct_mass[qh] /= nq;
            head_dlogit_p0[qh] /= nq;
            head_lowfreq_frac[qh] /= nq;
            head_v0_ratio[qh] /= np;
            head_ov0_ratio[qh] /= np;
        }

        let cnt_p0_50 = head_p0_mass.iter().filter(|&&x| x > 0.50).count();
        let cnt_p0_80 = head_p0_mass.iter().filter(|&&x| x > 0.80).count();
        let cnt_self_50 = head_self_mass.iter().filter(|&&x| x > 0.50).count();
        let cnt_punct_40 = head_punct_mass.iter().filter(|&&x| x > 0.40).count();

        let sink_heads: Vec<usize> = (0..nh).filter(|&h| head_p0_mass[h] > 0.50).collect();
        let (mean_dl, mean_vr, mean_ovr, mean_lf) = if !sink_heads.is_empty() {
            let k = sink_heads.len() as f64;
            (
                sink_heads.iter().map(|&h| head_dlogit_p0[h]).sum::<f64>() / k,
                sink_heads.iter().map(|&h| head_v0_ratio[h]).sum::<f64>() / k,
                sink_heads.iter().map(|&h| head_ov0_ratio[h]).sum::<f64>() / k,
                sink_heads.iter().map(|&h| head_lowfreq_frac[h]).sum::<f64>() / k,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let rms0 = rms_t0_sum / np;
        let rmsp = rms_tp_sum / (tp_cnt.max(1) as f64);

        println!(
            "L{:02} | {:>7.2} {:>7.2} {:>5.2}x | {:>6.3} {:>6.3} {:>6.3} | {:>2}/{:<2} {:>2}/{:<2} {:>2}/{:<2} {:>2}/{:<2} | {:>+6.2} {:>5.2}x {:>5.2}x",
            l,
            rms0,
            rmsp,
            rms0 / rmsp.max(1e-9),
            cos_h0,
            cos_ln0,
            lex_ratio,
            cnt_p0_50,
            nh,
            cnt_p0_80,
            nh,
            cnt_self_50,
            nh,
            cnt_punct_40,
            nh,
            mean_dl,
            mean_vr,
            mean_ovr
        );

        let next_h: Vec<Vec<f32>> = cur_h
            .iter()
            .map(|h| {
                let sl = h.len() / d;
                let pa = model.forward_layer_attn(l, h, sl, None);
                model.forward_layer_mlp(l, &pa, sl)
            })
            .collect();

        if matches!(l, 0 | 1 | 2 | 5 | 6 | 7 | 16 | 20 | 30) {
            let t1_role_diff = l2_dist(&xln_seqs[0][d..2 * d], &xln_seqs[2][d..2 * d]);
            let t3_role_diff = l2_dist(&xln_seqs[0][3 * d..4 * d], &xln_seqs[2][3 * d..4 * d]);

            let mut mean_abs_t0 = vec![0.0f64; d];
            let mut mean_abs_tp = vec![0.0f64; d];
            for x_ln in &xln_seqs {
                let sl = x_ln.len() / d;
                for j in 0..d {
                    mean_abs_t0[j] += (x_ln[j] as f64).abs() / np;
                }
                for t in 1..sl {
                    for j in 0..d {
                        mean_abs_tp[j] += (x_ln[t * d + j] as f64).abs() / (tp_cnt as f64);
                    }
                }
            }
            let mut dims: Vec<usize> = (0..d).collect();
            dims.sort_by(|&a, &b| mean_abs_t0[b].total_cmp(&mean_abs_t0[a]));
            let top5: Vec<String> = dims
                .iter()
                .take(5)
                .map(|&j| format!("d{}:{:.1}/{:.2}", j, mean_abs_t0[j], mean_abs_tp[j]))
                .collect();
            println!(
                "    -> [L{:02} detail] t1_auth_role_diff={:.2} (vs t3_ledger_diff={:.2})  lowFreq_frac={:.2}  top_t0=[{}]",
                l,
                t1_role_diff,
                t3_role_diff,
                mean_lf,
                top5.join(", ")
            );

            if l == 6 {
                let pa0 = model.forward_layer_attn(6, &cur_h[0], encoded[0].len(), None);
                let inter = lyr.intermediate_size;
                let sl0 = encoded[0].len();
                let mut pa_ln = vec![0.0f32; sl0 * d];
                rms_norm_rows(&pa0, sl0, d, &lyr.post_attention_layernorm, eps, &mut pa_ln);
                let mut g_b = vec![0.0f32; sl0 * inter];
                let mut u_b = vec![0.0f32; sl0 * inter];
                linear_f32(&pa_ln, sl0, d, &lyr.gate_proj, inter, &mut g_b);
                linear_f32(&pa_ln, sl0, d, &lyr.up_proj, inter, &mut u_b);
                let mut acts0: Vec<(usize, f32, f32)> = (0..inter)
                    .map(|ni| {
                        let g0 = g_b[ni];
                        let a0 = (g0 / (1.0 + (-g0).exp())) * u_b[ni];
                        let mut mean_ap = 0.0f32;
                        for t in 1..sl0 {
                            let gt = g_b[t * inter + ni];
                            mean_ap += ((gt / (1.0 + (-gt).exp())) * u_b[t * inter + ni]).abs();
                        }
                        mean_ap /= (sl0 - 1).max(1) as f32;
                        (ni, a0, mean_ap)
                    })
                    .collect();
                acts0.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
                let top_neurons: Vec<String> = acts0
                    .iter()
                    .take(5)
                    .map(|&(ni, a0, ap)| format!("n{}:t0={:+.1}/t+={:.2}", ni, a0, ap))
                    .collect();
                println!(
                    "    -> [L06.mlp SINK GENERATOR NEURONS] {}",
                    top_neurons.join(", ")
                );
            }
        }

        layer_summaries.push(json!({
            "layer": l,
            "rms_t0": rms0,
            "rms_tp": rmsp,
            "rms_ratio": rms0 / rmsp.max(1e-9),
            "cos_h0": cos_h0,
            "cos_ln0": cos_ln0,
            "lex_t0_vs_tp_ratio": lex_ratio,
            "heads_p0_gt_50": cnt_p0_50,
            "heads_p0_gt_80": cnt_p0_80,
            "heads_self_gt_50": cnt_self_50,
            "heads_punct_gt_40": cnt_punct_40,
            "sink_mean_dlogit": mean_dl,
            "sink_v0_norm_ratio": mean_vr,
            "sink_ov0_norm_ratio": mean_ovr,
            "sink_lowfreq_plane_frac": mean_lf,
        }));

        cur_h = next_h;
    }

    Ok(json!({
        "model": host_dir.display().to_string(),
        "layers": layer_summaries,
    }))
}
