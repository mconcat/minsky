//! Host Residual Geometry, Closed-Form GCV Ridge Calibration, & 3-Class Balanced Chart Calibrator (`src/chart_calibrator.rs`).
//!
//! Cleanly separates empirical host-manifold chart calibration from the deterministic
//! weight-space linker (`src/graft.rs`):
//!   1. **Native Two-Fiber Host `RMSNorm` Geometry (`HostLayerGeometry`)**:
//!      Detects `Qwen3`'s native `t = 0` massive-activation attention-sink ray (`L06.mlp -> L07..L35`,
//!      where `RMS(h[0]) / RMS(h[t+]) >> 8` and `cos(x_ln[0]) > 0.98`) AND falls back to a calibrated
//!      linear `pos == 0` / `<bos>` indicator `w_pos0` on pre-sink / `<bos>` layers whenever linearly separable.
//!   2. **Zero-`eta_c` 3-Class Balanced Chart Discriminant (`fit_balanced_multi_probe`) with Optional Automatic GCV**:
//!      Balances `POS(c) : RIV(c) : OUT` covariance weights directly without mixing presence into rival poles,
//!      selecting `:lambda` via closed-form Generalized Cross-Validation (`solve_ridge_gcv`) when omitted.
//!   3. **Contract-Solved SwiGLU Gate Synthesis (`solve_contract_probe_gate`)**:
//!      Derives `(delta, alpha)` directly from declared error tolerance `max_error` and IEEE-754 BF16 precision.

use crate::bpe::Qwen3Tokenizer;
use crate::gate_solver::{solve_plateau_from_error_contract, SignalEnvelope};
use crate::linalg::{sgemm_rm, solve_ridge, solve_ridge_gcv};
use crate::probes::TokenizedProbeRecord;
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct HostLayerGeometry {
    /// True when `t == 0` carries a high-RMS (`rho_t0 > 8`, `cos > 0.98`) massive-activation sink.
    pub has_massive_t0_sink: bool,
    /// True when `w_sink` cleanly separates `t == 0` (`~ +1.0`) from `t >= 1` (`~ 0.0`), either via
    /// massive activation OR via pre-sink / `<bos>` positional indicator `w_pos0`.
    pub has_usable_t0_sink: bool,
    pub rms_t0: f32,
    pub rms_tp: f32,
    pub rho_t0: f32,
    pub u_sink_mean: Vec<f32>,
    pub mu_tp: Vec<f32>,
    pub w_c1: Vec<f32>,
    pub w_sink: Vec<f32>,
    pub w_all_tok: Vec<f32>,
}

impl HostLayerGeometry {
    #[allow(clippy::too_many_arguments)]
    pub fn analyze<F>(
        h_seqs: &[Vec<f32>],
        x_seqs: &[Vec<f32>],
        x_cat: &[f32],
        total_toks: usize,
        probes: &[TokenizedProbeRecord],
        d_cur: usize,
        gamma: &[f32],
        strip_fn: &F,
    ) -> Result<Self>
    where
        F: Fn(&mut [f32], usize, &[f32]) -> Result<()>,
    {
        let inv_d = 1.0 / (d_cur as f32);
        let mut t0_rmses: Vec<f32> = Vec::new();
        let mut tp_rmses: Vec<f32> = Vec::new();
        let mut u0_sum = vec![0.0f64; d_cur];
        let mut u0_w = 0.0f64;
        let mut utp_sum = vec![0.0f64; d_cur];
        let mut utp_w = 0.0f64;

        for (ri, h) in h_seqs.iter().enumerate() {
            let tl = probes[ri].ids.len();
            if tl == 0 {
                continue;
            }
            let x = &x_seqs[ri];
            let wt = if probes[ri].spec.is_background {
                4.0f64
            } else if probes[ri].spec.neg_weight > 0.0 {
                1.0f64
            } else {
                0.25f64
            };

            let ss0: f32 = h[0..d_cur].iter().map(|&v| v * v).sum();
            t0_rmses.push((ss0 * inv_d).sqrt());
            for j in 0..d_cur {
                u0_sum[j] += wt * (x[j] as f64);
            }
            u0_w += wt;

            for t in 1..tl {
                let hr = &h[t * d_cur..(t + 1) * d_cur];
                let xr = &x[t * d_cur..(t + 1) * d_cur];
                if probes[ri].spec.neg_weight > 0.0 {
                    let sst: f32 = hr.iter().map(|&v| v * v).sum();
                    tp_rmses.push((sst * inv_d).sqrt());
                }
                for j in 0..d_cur {
                    utp_sum[j] += wt * (xr[j] as f64);
                }
                utp_w += wt;
            }
        }

        t0_rmses.sort_by(f32::total_cmp);
        tp_rmses.sort_by(f32::total_cmp);
        let rms_t0 = if !t0_rmses.is_empty() {
            t0_rmses[t0_rmses.len() / 2].max(1e-4)
        } else {
            1.0
        };
        let rms_tp = if !tp_rmses.is_empty() {
            tp_rmses[tp_rmses.len() / 2].max(1e-4)
        } else {
            1.0
        };
        let rho_t0 = rms_t0 / rms_tp;

        // Note: `x_seqs` is ALREADY primal-projected (`B^T x_host == 0`), so linear averages
        // `u_sink_mean` and `mu_tp` already lie in `ker(B^T)`. Do NOT apply the dual cotangent
        // projector `strip_fn` (`I - Q_gn Q_gn^T`) to primal activation vectors!
        let u_sink_mean: Vec<f32> = u0_sum
            .into_iter()
            .map(|v| (v / u0_w.max(1e-9)) as f32)
            .collect();

        let mu_tp: Vec<f32> = if utp_w > 0.0 {
            utp_sum.into_iter().map(|v| (v / utp_w) as f32).collect()
        } else {
            u_sink_mean.clone()
        };

        let u0_norm = u_sink_mean
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let mut cos_sum = 0.0f64;
        let mut cos_cnt = 0usize;
        for (ri, x) in x_seqs.iter().enumerate() {
            if probes[ri].ids.is_empty() {
                continue;
            }
            let mut dot = 0.0f64;
            let mut nx = 0.0f64;
            for j in 0..d_cur {
                let xj = x[j] as f64;
                dot += xj * (u_sink_mean[j] as f64);
                nx += xj * xj;
            }
            cos_sum += dot / (nx.sqrt().max(1e-12) * u0_norm);
            cos_cnt += 1;
        }
        let mean_cos_t0 = if cos_cnt > 0 {
            cos_sum / (cos_cnt as f64)
        } else {
            0.0
        };
        let has_massive_t0_sink = rho_t0 > 8.0 && mean_cos_t0 > 0.98;

        let mut sw_c1 = vec![1.0f32; total_toks];
        let mut off = 0usize;
        for r in probes {
            let wt = r.spec.neg_weight.max(0.5);
            for t in 0..r.ids.len() {
                sw_c1[off + t] = wt;
            }
            if !r.ids.is_empty() {
                sw_c1[off] = if has_massive_t0_sink { 0.0 } else { wt };
            }
            off += r.ids.len();
        }
        // Dimension- and scale-invariant trace-proportional ridge (`lam = alpha * sum_i w_i ||x_i||^2 / d_cur`):
        // uses fast O(d^3 / 3) Cholesky `dposv_` (`~0.04s` vs `~12s` `dsyev_`) with zero magic constants!
        let mut tr_c1 = 0.0f64;
        for i in 0..total_toks {
            let wi = sw_c1[i] as f64;
            if wi > 0.0 {
                let row = &x_cat[i * d_cur..(i + 1) * d_cur];
                let r2: f32 = row.iter().map(|&v| v * v).sum();
                tr_c1 += wi * (r2 as f64);
            }
        }
        let lam_c1 = (0.08 * tr_c1 / (d_cur.max(1) as f64)).max(1e-3);
        let ones = vec![1.0f32; total_toks];
        let mut w_c1 = solve_ridge(x_cat, total_toks, d_cur, &ones, 1, Some(&sw_c1), lam_c1)?;
        strip_fn(&mut w_c1, 1, gamma)?;

        // Fit `t == 0` indicator `w_p0` (`+1` on `t = 0`, `0` on `t >= 1`):
        //   - Always usable when `has_massive_t0_sink == true`;
        //   - Also usable on pre-sink / `<bos>` layers whenever `p0_min > tp_max + 0.35`!
        let mut y_p0 = vec![0.0f32; total_toks];
        let mut sw_p0 = vec![1.0f32; total_toks];
        let mut off_p = 0usize;
        for r in probes {
            let wt = if r.spec.is_background {
                4.0
            } else {
                r.spec.neg_weight.max(0.5)
            };
            for t in 0..r.ids.len() {
                sw_p0[off_p + t] = wt;
            }
            if !r.ids.is_empty() {
                y_p0[off_p] = 1.0;
                let tp_bal = (r.ids.len().saturating_sub(1)).max(8) as f32;
                sw_p0[off_p] = tp_bal * wt;
            }
            off_p += r.ids.len();
        }
        let mut tr_p0 = 0.0f64;
        for i in 0..total_toks {
            let wi = sw_p0[i] as f64;
            if wi > 0.0 {
                let row = &x_cat[i * d_cur..(i + 1) * d_cur];
                let r2: f32 = row.iter().map(|&v| v * v).sum();
                tr_p0 += wi * (r2 as f64);
            }
        }
        let lam_p0 = (0.03 * tr_p0 / (d_cur.max(1) as f64)).max(1e-3);
        let mut w_sink_cand =
            solve_ridge(x_cat, total_toks, d_cur, &y_p0, 1, Some(&sw_p0), lam_p0)?;
        strip_fn(&mut w_sink_cand, 1, gamma)?;

        if has_massive_t0_sink {
            let c1_tp: f32 = w_c1
                .iter()
                .zip(mu_tp.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                .max(0.5);
            let sink_tp: f32 = w_sink_cand
                .iter()
                .zip(mu_tp.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let corr_tp = sink_tp / c1_tp;
            for j in 0..d_cur {
                w_sink_cand[j] -= corr_tp * w_c1[j];
            }
            let sink_self: f64 = w_sink_cand
                .iter()
                .zip(u_sink_mean.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let inv_sink = (1.0 / sink_self.max(1e-4)) as f32;
            for v in &mut w_sink_cand {
                *v *= inv_sink;
            }

            let c1_leak: f32 = w_c1
                .iter()
                .zip(u_sink_mean.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            for j in 0..d_cur {
                w_c1[j] -= c1_leak * w_sink_cand[j];
            }

            let w_all_tok: Vec<f32> = (0..d_cur).map(|j| w_c1[j] + w_sink_cand[j]).collect();
            Ok(Self {
                has_massive_t0_sink: true,
                has_usable_t0_sink: true,
                rms_t0,
                rms_tp,
                rho_t0,
                u_sink_mean,
                mu_tp,
                w_c1,
                w_sink: w_sink_cand,
                w_all_tok,
            })
        } else {
            // Check if `w_sink_cand` cleanly separates `t == 0` from `t >= 1` on pre-sink / `<bos>` layers!
            let (mut s0, mut c0, mut stp, mut ctp) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let mut p0_min = f32::INFINITY;
            let mut tp_max = f32::NEG_INFINITY;
            let mut r_off = 0usize;
            for rec in probes {
                for t in 0..rec.ids.len() {
                    let row = &x_cat[(r_off + t) * d_cur..(r_off + t + 1) * d_cur];
                    let v: f32 = (0..d_cur).map(|j| row[j] * w_sink_cand[j]).sum();
                    if t == 0 {
                        s0 += v as f64;
                        c0 += 1.0;
                        p0_min = p0_min.min(v);
                    } else {
                        stp += v as f64;
                        ctp += 1.0;
                        tp_max = tp_max.max(v);
                    }
                }
                r_off += rec.ids.len();
            }

            if c0 > 0.0 && ctp > 0.0 && p0_min > tp_max + 0.30 {
                let mu0 = (s0 / c0) as f32;
                let mutp = (stp / ctp) as f32;
                let c1_tp = w_c1
                    .iter()
                    .zip(mu_tp.iter())
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>()
                    .max(0.25);
                let c1_0: f32 = w_c1
                    .iter()
                    .zip(u_sink_mean.iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                let alpha_s = mutp / c1_tp;
                let den_s = mu0 - alpha_s * c1_0;
                if den_s.abs() > 0.15 {
                    for j in 0..d_cur {
                        w_sink_cand[j] = (w_sink_cand[j] - alpha_s * w_c1[j]) / den_s;
                    }
                    let diff_0 = c1_tp - c1_0;
                    let w_all_tok: Vec<f32> = (0..d_cur)
                        .map(|j| (w_c1[j] + diff_0 * w_sink_cand[j]) / c1_tp)
                        .collect();
                    return Ok(Self {
                        has_massive_t0_sink: false,
                        has_usable_t0_sink: true,
                        rms_t0,
                        rms_tp,
                        rho_t0,
                        u_sink_mean,
                        mu_tp,
                        w_c1,
                        w_sink: w_sink_cand,
                        w_all_tok,
                    });
                }
            }
            let w_all_tok = w_c1.clone();
            Ok(Self {
                has_massive_t0_sink: false,
                has_usable_t0_sink: false,
                rms_t0,
                rms_tp,
                rho_t0,
                u_sink_mean,
                mu_tp,
                w_c1,
                w_sink: vec![0.0f32; d_cur],
                w_all_tok,
            })
        }
    }

    pub fn project_wv_orthogonal_to_sink(&self, wv_row: &mut [f32]) {
        if self.has_massive_t0_sink {
            let leak: f32 = wv_row
                .iter()
                .zip(self.u_sink_mean.iter())
                .map(|(&a, &b)| a * b)
                .sum();
            if leak.abs() > 1e-6 {
                for j in 0..wv_row.len() {
                    wv_row[j] -= leak * self.w_sink[j];
                }
            }
        }
    }
}

pub struct CalibratedChart {
    pub w_tp: Vec<f32>,
    pub y_cat: Vec<f32>,
    pub sw_tp: Vec<f32>,
    pub is_zero_sum: bool,
    pub has_pos_at_t0: bool,
    pub w_t0_opt: Option<Vec<f32>>,
    pub chosen_lambda: f64,
}

pub struct SynthesizedProbeGate {
    pub z_main: Vec<f32>,
    pub z_cancel: Option<Vec<f32>>,
    pub alpha: f32,
    pub delta: f32,
    pub t0_branch: Option<(Vec<f32>, f32, f32)>,
}

pub fn build_pos0_mask(probes: &[TokenizedProbeRecord], tot_toks: usize) -> Vec<bool> {
    let mut mask = vec![false; tot_toks];
    let mut off = 0usize;
    for r in probes {
        if !r.ids.is_empty() {
            mask[off] = true;
        }
        off += r.ids.len();
    }
    mask
}

pub fn build_neg_weights(
    probes: &[TokenizedProbeRecord],
    tot_toks: usize,
    exclude_pos0: bool,
) -> Vec<f32> {
    let mut sw = vec![0.0f32; tot_toks];
    let mut off = 0;
    for r in probes {
        let wt = r.spec.neg_weight.max(0.0);
        if wt > 0.0 {
            for t in 0..r.ids.len() {
                sw[off + t] = wt;
            }
            if !r.ids.is_empty() && exclude_pos0 {
                sw[off] = 0.0;
            }
        }
        off += r.ids.len();
    }
    sw
}

#[allow(clippy::too_many_arguments)]
pub fn fit_balanced_multi_probe_gcv<F>(
    x_cat: &[f32],
    n_rows: usize,
    d: usize,
    y_cat: &[f32],
    k_cols: usize,
    sw: &[f32],
    pos0_mask: &[bool],
    geom: &HostLayerGeometry,
    gamma: &[f32],
    lam_opt: Option<f64>,
    zero_sum_contrast: bool,
    strip_fn: &F,
) -> Result<(Vec<f32>, f64)>
where
    F: Fn(&mut [f32], usize, &[f32]) -> Result<()>,
{
    let skip_p0 = geom.has_massive_t0_sink;
    let mut pole_w_sums = vec![0.0f64; k_cols];
    let mut out_w_sum = 0.0f64;
    let mut any_pos = vec![false; n_rows];

    for i in 0..n_rows {
        if (skip_p0 && pos0_mask[i]) || sw[i] <= 0.0 {
            continue;
        }
        let mut p_hit = None;
        for c in 0..k_cols {
            if y_cat[i * k_cols + c] > 0.5 {
                p_hit = Some(c);
                break;
            }
        }
        if let Some(c) = p_hit {
            any_pos[i] = true;
            pole_w_sums[c] += sw[i] as f64;
        } else {
            out_w_sum += sw[i] as f64;
        }
    }

    let active_poles: Vec<f64> = pole_w_sums.iter().copied().filter(|&w| w > 0.0).collect();
    let w_pole_ref = if !active_poles.is_empty() {
        active_poles.iter().sum::<f64>() / (active_poles.len() as f64)
    } else {
        100.0
    };
    let has_out = !zero_sum_contrast && out_w_sum > 0.0;
    let ref_lam = lam_opt.unwrap_or(60.0);

    let target_out_total = if has_out {
        ((k_cols as f64) * 3.0 * w_pole_ref).max(2.0 * ref_lam)
    } else if out_w_sum > 0.0 {
        let tot_in = (k_cols as f64) * w_pole_ref;
        (ref_lam * tot_in) / (ref_lam + tot_in).max(1e-9)
    } else {
        0.0
    };
    let out_scale = if out_w_sum > 0.0 {
        (target_out_total / out_w_sum) as f32
    } else {
        0.0
    };

    let mut sw_bal = vec![0.0f32; n_rows];
    let mut y_fit = vec![0.0f32; n_rows * k_cols];
    let rival_target = if zero_sum_contrast && k_cols >= 2 {
        -1.0 / (k_cols as f32)
    } else if k_cols >= 2 {
        -0.12f32
    } else {
        0.0f32
    };
    let pos_target = if zero_sum_contrast && k_cols >= 2 {
        1.0 - 1.0 / (k_cols as f32)
    } else {
        1.0f32
    };

    for i in 0..n_rows {
        if (skip_p0 && pos0_mask[i]) || sw[i] <= 0.0 {
            continue;
        }
        if any_pos[i] {
            let mut c_hit = 0usize;
            for c in 0..k_cols {
                if y_cat[i * k_cols + c] > 0.5 {
                    c_hit = c;
                    y_fit[i * k_cols + c] = pos_target;
                } else {
                    y_fit[i * k_cols + c] = rival_target;
                }
            }
            let p_scale = if pole_w_sums[c_hit] > 0.0 {
                (w_pole_ref / pole_w_sums[c_hit]) as f32
            } else {
                1.0
            };
            sw_bal[i] = sw[i] * p_scale;
        } else {
            sw_bal[i] = sw[i] * out_scale;
        }
    }

    let (mut w, chosen_lam) = if let Some(lam) = lam_opt {
        (
            solve_ridge(x_cat, n_rows, d, &y_fit, k_cols, Some(&sw_bal), lam)?,
            lam,
        )
    } else {
        solve_ridge_gcv(x_cat, n_rows, d, &y_fit, k_cols, Some(&sw_bal))?
    };
    strip_fn(&mut w, k_cols, gamma)?;

    if geom.has_massive_t0_sink {
        for c in 0..k_cols {
            let mut leak = 0.0f32;
            for r in 0..d {
                leak += w[r * k_cols + c] * geom.u_sink_mean[r];
            }
            for r in 0..d {
                w[r * k_cols + c] -= leak * geom.w_sink[r];
            }
        }
    }

    let mut preds = vec![0.0f32; n_rows * k_cols];
    sgemm_rm(false, false, n_rows, k_cols, d, 1.0, x_cat, &w, 0.0, &mut preds);

    for c in 0..k_cols {
        let (mut sp, mut cp, mut sn, mut cn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n_rows {
            if sw_bal[i] <= 0.0 {
                continue;
            }
            let wt = sw_bal[i] as f64;
            let pv = preds[i * k_cols + c] as f64;
            if y_cat[i * k_cols + c] > 0.5 {
                sp += wt * pv;
                cp += wt;
            } else if (!has_out && any_pos[i]) || (has_out && !any_pos[i]) {
                sn += wt * pv;
                cn += wt;
            }
        }
        if cp > 0.0 {
            let mu_p = (sp / cp) as f32;
            let mu_n = if cn > 0.0 { (sn / cn) as f32 } else { 0.0 };
            let denom = (mu_p - mu_n).max(1e-4);
            for r in 0..d {
                w[r * k_cols + c] = (w[r * k_cols + c] - mu_n * geom.w_c1[r]) / denom;
            }
        }
    }

    Ok((w, chosen_lam))
}

#[allow(clippy::too_many_arguments)]
pub fn fit_balanced_multi_probe<F>(
    x_cat: &[f32],
    n_rows: usize,
    d: usize,
    y_cat: &[f32],
    k_cols: usize,
    sw: &[f32],
    pos0_mask: &[bool],
    geom: &HostLayerGeometry,
    gamma: &[f32],
    lam: f64,
    zero_sum_contrast: bool,
    strip_fn: &F,
) -> Result<Vec<f32>>
where
    F: Fn(&mut [f32], usize, &[f32]) -> Result<()>,
{
    Ok(fit_balanced_multi_probe_gcv(
        x_cat,
        n_rows,
        d,
        y_cat,
        k_cols,
        sw,
        pos0_mask,
        geom,
        gamma,
        Some(lam),
        zero_sum_contrast,
        strip_fn,
    )?
    .0)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_declarative_local_chart_probe<F>(
    probe_id: &str,
    poles: &[String],
    probes: &[TokenizedProbeRecord],
    x_seqs: &[Vec<f32>],
    x_cat: &[f32],
    tot_toks: usize,
    d_cur: usize,
    pos0_mask: &[bool],
    geom: &HostLayerGeometry,
    gamma: &[f32],
    lam_opt: Option<f64>,
    strip_fn: &F,
) -> Result<CalibratedChart>
where
    F: Fn(&mut [f32], usize, &[f32]) -> Result<()>,
{
    let k = poles.len();
    let pole_idx: HashMap<&str, usize> = poles
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_str(), i))
        .collect();

    let mut y_cat = vec![0.0f32; tot_toks * k];
    let mut sw = build_neg_weights(probes, tot_toks, geom.has_massive_t0_sink);
    let mut explicit_sw = vec![0.0f32; tot_toks];
    let mut pos_tok_groups: Vec<(usize, usize, u32)> = Vec::new();
    let mut n_pos = 0usize;
    let mut all_pos_records_zero_neg = true;

    let mut off = 0usize;
    for rec in probes {
        let tl = rec.ids.len();
        let mut rec_has_probe = false;
        for sl in &rec.spec.span_labels {
            if sl.probe == probe_id {
                rec_has_probe = true;
                let ph = Qwen3Tokenizer::find_sub_last_tok_occ(
                    &rec.spans,
                    &rec.spec.text,
                    &sl.span,
                    sl.occurrence,
                )
                .map_err(|e| anyhow!("probe '{}': {}", probe_id, e))?;
                if !(geom.has_massive_t0_sink && ph == 0) {
                    sw[off + ph] = sl.weight;
                    explicit_sw[off + ph] = sl.weight;
                }
                if let Some(p_nm) = &sl.pole {
                    let &ci = pole_idx.get(p_nm.as_str()).ok_or_else(|| {
                        anyhow!("probe '{}' references unknown pole '{}'", probe_id, p_nm)
                    })?;
                    y_cat[(off + ph) * k + ci] = 1.0;
                    if !(geom.has_massive_t0_sink && ph == 0) {
                        pos_tok_groups.push((off + ph, ci, rec.ids[ph]));
                    }
                    n_pos += 1;
                }
            }
        }
        for tw in &rec.spec.tail_labels {
            if tw.probe == probe_id && tl >= tw.tail_len {
                rec_has_probe = true;
                for ti in 0..tw.tail_len {
                    let pos = off + tl - tw.tail_len + ti;
                    let rel_p = tl - tw.tail_len + ti;
                    let p_nm = if tw.poles.len() == 1 {
                        &tw.poles[0]
                    } else {
                        &tw.poles[ti]
                    };
                    if let Some(&ci) = pole_idx.get(p_nm.as_str()) {
                        y_cat[pos * k + ci] = 1.0;
                        if !(geom.has_massive_t0_sink && pos == off) {
                            sw[pos] = tw.weight;
                            explicit_sw[pos] = tw.weight;
                            pos_tok_groups.push((pos, ci, rec.ids[rel_p]));
                        }
                        n_pos += 1;
                    }
                }
            }
        }
        if rec_has_probe && rec.spec.neg_weight > 0.0 {
            all_pos_records_zero_neg = false;
        }
        off += tl;
    }

    if n_pos == 0 {
        bail!(
            "declarative probe '{}' had 0 positive labeled examples in defprobes manifest!",
            probe_id
        );
    }

    let mut group_sums: HashMap<(usize, u32), f64> = HashMap::new();
    let mut pole_group_counts = vec![0usize; k];
    for &(row_i, ci, tid) in &pos_tok_groups {
        let entry = group_sums.entry((ci, tid)).or_insert_with(|| {
            pole_group_counts[ci] += 1;
            0.0
        });
        *entry += sw[row_i].max(explicit_sw[row_i]) as f64;
    }
    for &(row_i, ci, tid) in &pos_tok_groups {
        let n_grp = pole_group_counts[ci].max(1) as f64;
        let g_sum = group_sums.get(&(ci, tid)).copied().unwrap_or(1.0).max(1e-6);
        let target_grp_w = 96.0 / n_grp;
        let sc_g = (target_grp_w / g_sum) as f32;
        sw[row_i] *= sc_g;
        explicit_sw[row_i] *= sc_g;
    }

    if !all_pos_records_zero_neg {
        let mut r_off = 0usize;
        for rec in probes {
            let tl = rec.ids.len();
            if rec.spec.neg_weight > 0.0 && tl > 1 {
                let st = if geom.has_massive_t0_sink { 1usize } else { 0usize };
                let mut pos_in_rec: Vec<(usize, f32)> = Vec::new();
                let mut neg_in_rec: Vec<usize> = Vec::new();
                for t in st..tl {
                    let gi = r_off + t;
                    let is_p = (0..k).any(|c| y_cat[gi * k + c] > 0.5);
                    if is_p {
                        pos_in_rec.push((t, sw[gi]));
                    } else if sw[gi] > 0.0 {
                        neg_in_rec.push(t);
                    }
                }
                if !pos_in_rec.is_empty() && !neg_in_rec.is_empty() {
                    for &(pt, pw) in &pos_in_rec {
                        if pt > st && !(0..k).any(|c| y_cat[(r_off + pt - 1) * k + c] > 0.5) {
                            sw[r_off + pt - 1] += 0.45 * pw;
                        }
                        let each_neg = (0.45 * pw) / (neg_in_rec.len() as f32);
                        for &nt in &neg_in_rec {
                            sw[r_off + nt] += each_neg;
                        }
                    }
                }
            }
            r_off += tl;
        }
    }

    let has_pos_at_t0 =
        (0..tot_toks).any(|i| pos0_mask[i] && (0..k).any(|c| y_cat[i * k + c] > 0.5));
    let is_zero_sum = all_pos_records_zero_neg && k >= 2;
    let sw_tp = if is_zero_sum { explicit_sw } else { sw };

    let (w_tp, chosen_lambda) = fit_balanced_multi_probe_gcv(
        x_cat,
        tot_toks,
        d_cur,
        &y_cat,
        k,
        &sw_tp,
        pos0_mask,
        geom,
        gamma,
        lam_opt,
        is_zero_sum,
        strip_fn,
    )?;

    let w_t0_opt = if has_pos_at_t0 && geom.has_massive_t0_sink {
        let n_rec = probes.len();
        let u0_n2: f64 = geom
            .u_sink_mean
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .max(1e-12);
        let u0_hat: Vec<f32> = geom
            .u_sink_mean
            .iter()
            .map(|&v| ((v as f64) / u0_n2.sqrt()) as f32)
            .collect();

        let mut x0_desunk = vec![0.0f32; n_rec * d_cur];
        let mut y0_cat = vec![0.0f32; n_rec * k];
        let mut sw0 = vec![0.0f32; n_rec];
        let mut off_r = 0usize;
        for (ri, rec) in probes.iter().enumerate() {
            if rec.ids.is_empty() {
                continue;
            }
            let x0 = &x_seqs[ri][0..d_cur];
            let dot_u0: f32 = x0.iter().zip(u0_hat.iter()).map(|(&a, &b)| a * b).sum();
            let dst = &mut x0_desunk[ri * d_cur..(ri + 1) * d_cur];
            for j in 0..d_cur {
                dst[j] = geom.rho_t0 * (x0[j] - dot_u0 * u0_hat[j]);
            }

            let mut p_hit = None;
            for c in 0..k {
                if y_cat[off_r * k + c] > 0.5 {
                    p_hit = Some(c);
                }
            }
            if let Some(c) = p_hit {
                y0_cat[ri * k + c] = 1.0;
                sw0[ri] = 24.0;
            } else {
                sw0[ri] = if rec.spec.is_background {
                    4.0
                } else {
                    rec.spec.neg_weight.max(0.5)
                };
            }
            off_r += rec.ids.len();
        }

        let mut p0_sums = vec![0.0f64; k];
        let mut out0_sum = 0.0f64;
        for ri in 0..n_rec {
            let mut hit = None;
            for c in 0..k {
                if y0_cat[ri * k + c] > 0.5 {
                    hit = Some(c);
                }
            }
            if let Some(c) = hit {
                p0_sums[c] += sw0[ri] as f64;
            } else {
                out0_sum += sw0[ri] as f64;
            }
        }
        let w_ref0 = 96.0f64;
        let out0_sc = if out0_sum > 0.0 {
            (((k as f64) * w_ref0) / out0_sum) as f32
        } else {
            1.0
        };
        let mut sw0_bal = vec![0.0f32; n_rec];
        let mut y0_fit = vec![0.0f32; n_rec * k];
        for ri in 0..n_rec {
            let mut hit = None;
            for c in 0..k {
                if y0_cat[ri * k + c] > 0.5 {
                    hit = Some(c);
                }
            }
            if let Some(c_hit) = hit {
                for c in 0..k {
                    y0_fit[ri * k + c] = if c == c_hit { 1.0 } else { -0.15 };
                }
                let p_sc = if p0_sums[c_hit] > 0.0 {
                    (w_ref0 / p0_sums[c_hit]) as f32
                } else {
                    1.0
                };
                sw0_bal[ri] = sw0[ri] * p_sc;
            } else {
                sw0_bal[ri] = sw0[ri] * out0_sc;
            }
        }

        let mut w_t0 = solve_ridge(
            &x0_desunk,
            n_rec,
            d_cur,
            &y0_fit,
            k,
            Some(&sw0_bal),
            chosen_lambda,
        )?;
        strip_fn(&mut w_t0, k, gamma)?;
        for c in 0..k {
            let mut leak = 0.0f32;
            for r in 0..d_cur {
                leak += w_t0[r * k + c] * geom.u_sink_mean[r];
            }
            for r in 0..d_cur {
                w_t0[r * k + c] -= leak * geom.w_sink[r];
            }
        }
        Some(w_t0)
    } else {
        None
    };

    Ok(CalibratedChart {
        w_tp,
        y_cat,
        sw_tp,
        is_zero_sum,
        has_pos_at_t0,
        w_t0_opt,
        chosen_lambda,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn solve_contract_probe_gate(
    w_col: &[f32],
    x_seqs: &[Vec<f32>],
    x_cat: &[f32],
    n_rows: usize,
    d: usize,
    y_cat: &[f32],
    k_cols: usize,
    col_idx: usize,
    sw_tp: &[f32],
    pos0_mask: &[bool],
    probes: &[TokenizedProbeRecord],
    geom: &HostLayerGeometry,
    lock_wire: Option<(&[f32], SignalEnvelope)>,
    bg_x_rows: Option<(&[f32], usize)>,
    enforce_bg_floor: bool,
    is_zero_sum: bool,
    w_t0_col_opt: Option<&[f32]>,
    max_error: f32,
) -> SynthesizedProbeGate {
    let skip_p0 = geom.has_massive_t0_sink;
    let mut pos_vals: Vec<f32> = Vec::new();
    let mut neg_vals: Vec<f32> = Vec::new();

    for i in 0..n_rows {
        if (skip_p0 && pos0_mask[i]) || sw_tp[i] <= 0.0 {
            continue;
        }
        let is_p = y_cat[i * k_cols + col_idx] > 0.5;
        let row = &x_cat[i * d..(i + 1) * d];
        let mut s = 0.0f32;
        for j in 0..d {
            s += row[j] * w_col[j];
        }
        if is_p {
            pos_vals.push(s);
        } else {
            neg_vals.push(s);
        }
    }

    pos_vals.sort_by(f32::total_cmp);
    neg_vals.sort_by(f32::total_cmp);

    let is_massive_t0_row = |row: &[f32]| -> bool {
        geom.has_massive_t0_sink
            && row
                .iter()
                .zip(geom.w_sink.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                > 0.50
    };

    let bg_max_probe: f32 = bg_x_rows
        .map(|(bg_x, n_bg)| {
            let mut mx = f32::NEG_INFINITY;
            for i in 0..n_bg {
                let row = &bg_x[i * d..(i + 1) * d];
                if is_massive_t0_row(row) {
                    continue;
                }
                let mut s = 0.0f32;
                for j in 0..d {
                    s += row[j] * w_col[j];
                }
                if s > mx {
                    mx = s;
                }
            }
            if mx.is_finite() { mx } else { 0.20 }
        })
        .unwrap_or(0.20);

    let p_min = pos_vals.first().copied().unwrap_or(0.80);
    let p_02 = if !pos_vals.is_empty() {
        pos_vals[((pos_vals.len() - 1) * 2) / 100]
    } else {
        0.75
    };
    let p_max = if !pos_vals.is_empty() {
        pos_vals[((pos_vals.len() - 1) * 98) / 100].max(1.0)
    } else {
        1.15
    };
    let n_max = neg_vals.last().copied().unwrap_or(0.15);
    let n_998 = if !neg_vals.is_empty() {
        neg_vals[((neg_vals.len() - 1) * 998) / 1000]
    } else {
        0.15
    };

    let n_pos_sqrt = (pos_vals.len().max(1) as f32).sqrt();
    let n_neg_sqrt = (neg_vals.len().max(1) as f32).sqrt();
    let alpha_pos = (n_pos_sqrt / (n_pos_sqrt + n_neg_sqrt)).clamp(0.28, 0.50);

    let (theta_base, joint_margin) = if is_zero_sum && k_cols == 2 {
        let emp_m = (0.5 * (p_02 - n_998)).max(0.10);
        (0.50f32, emp_m)
    } else {
        let use_bg = enforce_bg_floor && lock_wire.is_none();
        let bad_strict = if use_bg {
            n_max.max(bg_max_probe)
        } else {
            n_max
        };
        let bad_q = if use_bg {
            n_998.max(bg_max_probe)
        } else {
            n_998
        };
        if p_min > bad_strict + 0.08 {
            let th = bad_strict + alpha_pos * (p_min - bad_strict);
            let m = ((p_min - th).min(th - bad_strict)).max(0.05);
            (th, m)
        } else if p_02 > bad_q + 0.06 {
            let th = bad_q + alpha_pos * (p_02 - bad_q);
            let m = ((p_02 - th).min(th - bad_q)).max(0.05);
            (th, m)
        } else {
            let th = 0.5 * (p_02 + bad_q);
            (th, 0.09f32)
        }
    };

    let (delta, alpha) = solve_plateau_from_error_contract(joint_margin, max_error);

    let (z_main, z_cancel) = if let Some((r_lock, l_env)) = lock_wire {
        let l_min = l_env.a_min.max(0.50);
        let l_mid = 0.5 * (l_env.a_min + l_env.a_max);
        let l_tilt = if is_zero_sum { 0.0f32 } else { 0.05f32 };
        let beta_0 = ((p_max - theta_base) + 2.5 * delta) / l_min;
        let theta_lock = if !is_zero_sum {
            if let Some((bg_x, n_bg)) = bg_x_rows {
                let mut mx_eff = f32::NEG_INFINITY;
                for i in 0..n_bg {
                    let row = &bg_x[i * d..(i + 1) * d];
                    if is_massive_t0_row(row) {
                        continue;
                    }
                    let mut pv = 0.0f32;
                    let mut lv = 0.0f32;
                    for j in 0..d {
                        pv += row[j] * w_col[j];
                        lv += row[j] * r_lock[j];
                    }
                    let eff = pv
                        + (l_tilt * lv - l_tilt * l_mid)
                            .max(-(beta_0 - l_tilt) * lv - l_tilt * l_mid);
                    if eff > mx_eff {
                        mx_eff = eff;
                    }
                }
                let req_bg = if mx_eff.is_finite() {
                    mx_eff + 1.8 * delta
                } else {
                    theta_base
                };
                let safe_cap = (p_02 - 1.5 * delta).max(theta_base);
                theta_base.max(req_bg.min(safe_cap))
            } else {
                theta_base
            }
        } else {
            theta_base + 0.85 * delta
        };
        let beta = ((p_max - theta_lock) + 2.5 * delta) / l_min;
        let mut zm = vec![0.0f32; d];
        let mut zc = vec![0.0f32; d];
        let t0_veto = if skip_p0 { 1.50f32 } else { 0.0f32 };
        for j in 0..d {
            let base_j = w_col[j] - (theta_lock + l_tilt * l_mid) * geom.w_all_tok[j]
                + l_tilt * r_lock[j]
                - t0_veto * geom.w_sink[j];
            zm[j] = base_j;
            zc[j] = base_j - beta * r_lock[j];
        }
        (zm, Some(zc))
    } else {
        let theta_eff = if enforce_bg_floor {
            let bg_ratio_max: f32 = bg_x_rows
                .map(|(bg_x, n_bg)| {
                    let mut mx = f32::NEG_INFINITY;
                    for i in 0..n_bg {
                        let row = &bg_x[i * d..(i + 1) * d];
                        if is_massive_t0_row(row) {
                            continue;
                        }
                        let mut num = 0.0f32;
                        let mut den = 0.0f32;
                        for j in 0..d {
                            num += row[j] * w_col[j];
                            den += row[j] * geom.w_all_tok[j];
                        }
                        let r = num / den.max(0.50);
                        if r > mx {
                            mx = r;
                        }
                    }
                    if mx.is_finite() { mx } else { bg_max_probe }
                })
                .unwrap_or(bg_max_probe);
            theta_base.max(bg_ratio_max + 2.2 * delta)
        } else {
            theta_base
        };
        let t0_veto = if skip_p0 { 1.50f32 } else { 0.0f32 };
        let mut zm = vec![0.0f32; d];
        for j in 0..d {
            zm[j] = w_col[j] - theta_eff * geom.w_all_tok[j] - t0_veto * geom.w_sink[j];
        }
        (zm, None)
    };

    let t0_branch = if let Some(w_t0_col) = w_t0_col_opt {
        let mut max_tp_ratio = 0.0f32;
        for i in 0..n_rows {
            if pos0_mask[i] {
                continue;
            }
            let row = &x_cat[i * d..(i + 1) * d];
            let mut s_num = 0.0f32;
            let mut s_c1 = 0.0f32;
            for j in 0..d {
                s_num += row[j] * (geom.rho_t0 * w_t0_col[j]);
                s_c1 += row[j] * geom.w_c1[j];
            }
            let ratio = s_num / s_c1.max(0.40);
            if ratio > max_tp_ratio {
                max_tp_ratio = ratio;
            }
        }
        let b_veto_tp = max_tp_ratio.max(0.0) + 4.0;
        let z_raw_t0: Vec<f32> = (0..d)
            .map(|j| geom.rho_t0 * w_t0_col[j] - b_veto_tp * geom.w_c1[j])
            .collect();

        let mut p0_pos = Vec::new();
        let mut p0_neg = Vec::new();
        let mut off_r = 0usize;
        for (ri, rec) in probes.iter().enumerate() {
            if rec.ids.is_empty() {
                continue;
            }
            let x0 = &x_seqs[ri][0..d];
            let mut s0 = 0.0f32;
            let mut ws0 = 0.0f32;
            for j in 0..d {
                s0 += x0[j] * z_raw_t0[j];
                ws0 += x0[j] * geom.w_sink[j];
            }
            let norm_s0 = s0 / ws0.max(0.50);
            if y_cat[off_r * k_cols + col_idx] > 0.5 {
                p0_pos.push(norm_s0);
            } else {
                p0_neg.push(norm_s0);
            }
            off_r += rec.ids.len();
        }
        p0_pos.sort_by(f32::total_cmp);
        p0_neg.sort_by(f32::total_cmp);

        if let Some(&p0_lo) = p0_pos.first() {
            let n0_hi = p0_neg.last().copied().unwrap_or(0.0);
            if p0_lo > n0_hi + 0.08 {
                let th0 = n0_hi + 0.45 * (p0_lo - n0_hi);
                let m0 = (0.5 * (p0_lo - n0_hi)).max(0.08);
                let (dlt0, alp0) = solve_plateau_from_error_contract(m0, max_error);
                let mut z_t0: Vec<f32> = (0..d)
                    .map(|j| z_raw_t0[j] - th0 * geom.w_sink[j])
                    .collect();

                let mut worst_tp_after = f32::NEG_INFINITY;
                for i in 0..n_rows {
                    if pos0_mask[i] {
                        continue;
                    }
                    let row = &x_cat[i * d..(i + 1) * d];
                    let mut z_val = 0.0f32;
                    let mut c1_val = 0.0f32;
                    for j in 0..d {
                        z_val += row[j] * z_t0[j];
                        c1_val += row[j] * geom.w_c1[j];
                    }
                    let needed = (z_val + 3.0 * dlt0) / c1_val.max(0.40);
                    if needed > worst_tp_after {
                        worst_tp_after = needed;
                    }
                }
                if worst_tp_after > 0.0 {
                    let extra_b = worst_tp_after + 0.5;
                    for j in 0..d {
                        z_t0[j] -= extra_b * geom.w_c1[j];
                    }
                }
                Some((z_t0, alp0, dlt0))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    SynthesizedProbeGate {
        z_main,
        z_cancel,
        alpha,
        delta,
        t0_branch,
    }
}

pub fn solve_pinned_probe_gate(
    w_col: &[f32],
    th_p: f32,
    d: usize,
    geom: &HostLayerGeometry,
    lock_wire: Option<(&[f32], SignalEnvelope)>,
    bg_x_rows: Option<(&[f32], usize)>,
    max_error: f32,
) -> SynthesizedProbeGate {
    let (delta, alpha) = solve_plateau_from_error_contract(0.18, max_error);
    let is_massive_t0_row = |row: &[f32]| -> bool {
        geom.has_massive_t0_sink
            && row
                .iter()
                .zip(geom.w_sink.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                > 0.50
    };

    let bg_max_probe: f32 = bg_x_rows
        .map(|(bg_x, n_bg)| {
            let mut mx = f32::NEG_INFINITY;
            for i in 0..n_bg {
                let row = &bg_x[i * d..(i + 1) * d];
                if is_massive_t0_row(row) {
                    continue;
                }
                let mut s = 0.0f32;
                for j in 0..d {
                    s += row[j] * w_col[j];
                }
                if s > mx {
                    mx = s;
                }
            }
            if mx.is_finite() { mx } else { 0.20 }
        })
        .unwrap_or(0.20);

    if let Some((r_lock, l_env)) = lock_wire {
        let l_min = l_env.a_min.max(0.50);
        let beta = (0.90 + 2.5 * delta) / l_min;
        let mut zm = vec![0.0f32; d];
        let mut zc = vec![0.0f32; d];
        for j in 0..d {
            let base_j = w_col[j] - th_p * geom.w_all_tok[j];
            zm[j] = base_j;
            zc[j] = base_j - beta * r_lock[j];
        }
        SynthesizedProbeGate {
            z_main: zm,
            z_cancel: Some(zc),
            alpha,
            delta,
            t0_branch: None,
        }
    } else {
        let th_eff = th_p.max(bg_max_probe + 2.2 * delta);
        let zm: Vec<f32> = (0..d)
            .map(|j| w_col[j] - th_eff * geom.w_all_tok[j])
            .collect();
        SynthesizedProbeGate {
            z_main: zm,
            z_cancel: None,
            alpha,
            delta,
            t0_branch: None,
        }
    }
}
