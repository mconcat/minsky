//! Target-Aware Fourier RoPE Kernel Solver (`src/rope_solver.rs`).
//!
//! Eliminates all hardcoded RoPE plane indices by inspecting the target model's actual
//! `inv_freq [hd/2]` (`rope_theta = 1e4` vs `1e6`) and `q_norm / k_norm [hd]` weights,
//! selecting ultra-low-frequency frozen NoPE planes strictly by minimum rotational phase drift
//! over `max_ctx` (`>= 2048` tokens), and synthesizing non-wrapping monotone or least-squares
//! Fourier positional kernels over `[0..L_horizon]`.

use crate::ast::RopeKernel;
use crate::linalg::solve_ridge;
use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy)]
pub struct CompiledRopePlane {
    pub plane: usize,
    pub q_cos: f32,
    pub q_sin: f32,
    pub k_cos: f32,
    pub k_sin: f32,
}

#[derive(Debug, Clone)]
pub struct SolvedRopeKernel {
    pub planes: Vec<CompiledRopePlane>,
    /// Normalized DC shift `-mid / amp_norm` to emit on a frozen NoPE plane `(w_q, w_real_tok)`
    /// so that total positional score is `>= +1.0 * pos_logit` in-band and `<= -1.0 * pos_logit` out-of-band.
    pub nope_dc_ratio: f32,
}

/// Select the top `count` ultra-low-frequency ("frozen NoPE") dimensions in `[0..hd]`
/// excluding `reserved_planes` (and their `+ half` partners), ranked by **minimum rotational phase drift**
/// `inv_freq[m] * max_ctx` first among well-conditioned dimensions (`gain >= 0.25 && min_nw >= 0.35`).
pub fn select_frozen_nope_dims(
    inv_freq: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    reserved_planes: &[usize],
    max_ctx: f32,
    count: usize,
) -> Vec<usize> {
    let half = inv_freq.len();
    let eff_ctx = max_ctx.max(2048.0);
    // Tuple: `(is_frozen_2k, well_cond, drift, -gain, d_idx)` — sorted ascending by `drift`!
    let mut cands: Vec<(bool, bool, f32, f32, usize)> = Vec::new();
    for m in 0..half {
        if reserved_planes.contains(&m) {
            continue;
        }
        let drift = inv_freq[m] * eff_ctx;
        let is_frozen = drift <= 0.25;
        for &d_idx in &[m, m + half] {
            let min_nw = q_norm[d_idx].abs().min(k_norm[d_idx].abs());
            let gain = (q_norm[d_idx] * k_norm[d_idx]).abs();
            if gain >= 0.25 && min_nw >= 0.35 {
                let well_cond = min_nw >= 0.75;
                cands.push((is_frozen, well_cond, drift, -gain, d_idx));
            }
        }
    }
    cands.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.total_cmp(&b.3))
    });
    cands.into_iter().take(count).map(|x| x.4).collect()
}

/// Synthesize pre-`q_norm`/`k_norm` RoPE plane coefficients for `kernel` over causal horizon `max_horizon`.
pub fn solve_rope_kernel(
    kernel: &RopeKernel,
    inv_freq: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    reserved_planes: &[usize],
    max_horizon: usize,
    total_amp: f32,
) -> Result<SolvedRopeKernel> {
    let half = inv_freq.len();

    let usable_planes: Vec<usize> = (0..half)
        .filter(|m| {
            !reserved_planes.contains(m)
                && (q_norm[*m].abs() * k_norm[*m].abs())
                    .max(q_norm[*m + half].abs() * k_norm[*m].abs())
                    .max(q_norm[*m].abs() * k_norm[*m + half].abs())
                    .max(q_norm[*m + half].abs() * k_norm[*m + half].abs())
                    > 1e-4
        })
        .collect();

    if usable_planes.is_empty() {
        bail!("RopeSolverError: zero usable RoPE planes with non-zero q_norm * k_norm");
    }

    match kernel {
        RopeKernel::Global => Ok(SolvedRopeKernel {
            planes: Vec::new(),
            nope_dc_ratio: 1.0,
        }),

        RopeKernel::Nearest { slope } => {
            let eff_slope = slope.max(0.10);
            let base_h = (max_horizon.max(16)) as f32;
            let horizon = base_h / (0.35 + 0.65 * eff_slope);
            let max_omega = std::f32::consts::PI / horizon;
            let min_omega = 0.12 / horizon;

            let plane_gain = |m: usize| -> f32 {
                (q_norm[m].abs() * k_norm[m].abs())
                    .max(q_norm[m + half].abs() * k_norm[m + half].abs())
            };
            let mut cands: Vec<(f32, usize)> = usable_planes
                .iter()
                .copied()
                .filter(|&m| inv_freq[m] <= max_omega && inv_freq[m] >= min_omega)
                .map(|m| {
                    let score = plane_gain(m) * (inv_freq[m] / max_omega).sqrt();
                    (score, m)
                })
                .collect();
            if cands.is_empty() {
                cands = usable_planes
                    .iter()
                    .copied()
                    .filter(|&m| inv_freq[m] <= max_omega)
                    .map(|m| (plane_gain(m), m))
                    .collect();
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mono_planes: Vec<usize> = cands.into_iter().take(4).map(|x| x.1).collect();
            if mono_planes.is_empty() {
                bail!(
                    "RopeSolverError: no non-wrapping monotone planes for horizon {:.1}",
                    horizon
                );
            }

            let n_p = mono_planes.len() as f32;
            let per_plane_amp = total_amp / n_p.sqrt();

            let mut out = Vec::with_capacity(mono_planes.len());
            for &m in &mono_planes {
                let g0 = (q_norm[m] * k_norm[m]).abs();
                let g1 = (q_norm[m + half] * k_norm[m + half]).abs();
                if g0 >= g1 {
                    let mag = per_plane_amp / g0.max(1e-4).sqrt();
                    let q_s = if q_norm[m] >= 0.0 { 1.0 } else { -1.0 };
                    let k_s = if k_norm[m] >= 0.0 { 1.0 } else { -1.0 };
                    out.push(CompiledRopePlane {
                        plane: m,
                        q_cos: q_s * mag,
                        q_sin: 0.0,
                        k_cos: k_s * mag,
                        k_sin: 0.0,
                    });
                } else {
                    let mag = per_plane_amp / g1.max(1e-4).sqrt();
                    let q_s = if q_norm[m + half] >= 0.0 { 1.0 } else { -1.0 };
                    let k_s = if k_norm[m + half] >= 0.0 { 1.0 } else { -1.0 };
                    out.push(CompiledRopePlane {
                        plane: m,
                        q_cos: 0.0,
                        q_sin: q_s * mag,
                        k_cos: 0.0,
                        k_sin: k_s * mag,
                    });
                }
            }
            Ok(SolvedRopeKernel {
                planes: out,
                nope_dc_ratio: 0.0,
            })
        }

        RopeKernel::AtOffset(delta) => {
            let h = (*delta + 10).max(max_horizon).max(16);
            let mut y = vec![-0.45f32; h + 1];
            let mut sw = vec![1.5f32; h + 1];
            y[0] = -0.85;
            sw[0] = 6.0;
            y[*delta] = 1.05;
            sw[*delta] = 10.0;
            if *delta > 0 {
                sw[*delta - 1] = 5.5;
            }
            if *delta < h {
                sw[*delta + 1] = 5.5;
            }
            fit_fourier_planes(&usable_planes, inv_freq, q_norm, k_norm, &y, &sw, total_amp)
        }

        RopeKernel::Window { min_d, max_d } => {
            let h = (*max_d + 10).max(max_horizon).max(18);
            let mut y = vec![-0.45f32; h + 1];
            let mut sw = vec![1.5f32; h + 1];
            y[0] = -0.85;
            sw[0] = 8.0;
            if *min_d > 1 {
                sw[*min_d - 1] = 5.0;
            }
            if *max_d < h {
                sw[*max_d + 1] = 5.0;
            }
            let lo_f = (*min_d as f32) - 0.65;
            let hi_f = ((*max_d).min(h) as f32) + 0.65;
            let span_f = (hi_f - lo_f).max(1.0);
            for d_i in (*min_d)..=(*max_d).min(h) {
                // Smooth raised-sine arch inside `[min_d, max_d]` eliminates Gibbs square-wave ringing!
                let u = ((d_i as f32) - lo_f) / span_f;
                y[d_i] = 0.65 + 0.55 * (std::f32::consts::PI * u).sin();
                sw[d_i] = if d_i == *min_d || d_i == *max_d { 6.5 } else { 4.0 };
            }
            fit_fourier_planes(&usable_planes, inv_freq, q_norm, k_norm, &y, &sw, total_amp)
        }

        RopeKernel::NearestExclSelf { max_d } => {
            let h = (*max_d + 10).max(max_horizon).max(18);
            let mut y = vec![-0.45f32; h + 1];
            let mut sw = vec![1.5f32; h + 1];
            y[0] = -0.95;
            sw[0] = 10.0;
            if *max_d < h {
                sw[*max_d + 1] = 5.5;
            }
            let lo_f = 0.35f32;
            let hi_f = ((*max_d).min(h) as f32) + 0.65;
            let span_f = (hi_f - lo_f).max(1.0);
            let span_d = ((*max_d).saturating_sub(1).max(1)) as f32;
            for d_i in 1..=(*max_d).min(h) {
                let u = ((d_i as f32) - lo_f) / span_f;
                let arch = (std::f32::consts::PI * u).sin();
                y[d_i] = 0.68 + 0.45 * arch - 0.18 * ((d_i - 1) as f32) / span_d;
                sw[d_i] = if d_i == 1 || d_i == *max_d { 6.5 } else { 4.5 };
            }
            fit_fourier_planes(&usable_planes, inv_freq, q_norm, k_norm, &y, &sw, total_amp)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_fourier_planes(
    usable_planes: &[usize],
    inv_freq: &[f32],
    q_norm: &[f32],
    k_norm: &[f32],
    y: &[f32],
    sw: &[f32],
    total_amp: f32,
) -> Result<SolvedRopeKernel> {
    let half = inv_freq.len();
    let n_rows = y.len();
    let h_f = (n_rows - 1) as f32;

    let all_active: Vec<usize> = usable_planes
        .iter()
        .copied()
        .filter(|&m| {
            let pg = (q_norm[m].abs() * k_norm[m].abs())
                .max(q_norm[m + half].abs() * k_norm[m + half].abs());
            inv_freq[m] * h_f >= 0.16 && pg > 1e-4
        })
        .take(28)
        .collect();
    let planes: Vec<usize> = if all_active.len() >= 2 {
        all_active
    } else {
        usable_planes.iter().copied().take(8).collect()
    };

    let p_cnt = planes.len();
    let n_feat = 2 * p_cnt + 1;
    let mut use_k_sin = vec![false; p_cnt];
    let mut raw_g_cos = vec![0.0f32; p_cnt];
    let mut raw_g_sin = vec![0.0f32; p_cnt];
    let mut plane_peaks = Vec::with_capacity(p_cnt);
    for (pi, &m) in planes.iter().enumerate() {
        let k_s = k_norm[m + half].abs() > k_norm[m].abs();
        use_k_sin[pi] = k_s;
        let kn_eff = if k_s {
            k_norm[m + half].abs()
        } else {
            k_norm[m].abs()
        };
        let (gc, gs) = if !k_s {
            (q_norm[m].abs() * kn_eff, q_norm[m + half].abs() * kn_eff)
        } else {
            (q_norm[m + half].abs() * kn_eff, q_norm[m].abs() * kn_eff)
        };
        raw_g_cos[pi] = gc;
        raw_g_sin[pi] = gs;
        plane_peaks.push(gc.max(gs));
    }
    plane_peaks.sort_by(f32::total_cmp);
    let med_g = plane_peaks[plane_peaks.len() / 2].max(1e-4);

    const LAM_GRID: [f64; 13] = [
        64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.2, 0.08, 0.03, 0.01, 0.002,
    ];
    let mut best_strong: Option<(f64, Vec<f32>, f32, f32)> = None;
    let mut best_valid: Option<(f64, Vec<f32>, f32, f32)> = None;
    let mut best_sep_seen = (f32::NEG_INFINITY, 0.0f32, 0.0f32);

    // Search over dead-plane floor relative to MEDIAN plane gain `med_g` (immune to outlier planes!)
    for &min_g_frac in &[0.35f32, 0.15f32, 0.0f32] {
        let min_g = (min_g_frac * med_g).max(1e-4);
        let mut scale_cos = vec![0.0f32; p_cnt];
        let mut scale_sin = vec![0.0f32; p_cnt];
        for pi in 0..p_cnt {
            if raw_g_cos[pi] >= min_g {
                scale_cos[pi] = (raw_g_cos[pi] / med_g).sqrt();
            }
            if raw_g_sin[pi] >= min_g {
                scale_sin[pi] = (raw_g_sin[pi] / med_g).sqrt();
            }
        }
        let mut x_mat = vec![0.0f32; n_rows * n_feat];
        for (r, _) in y.iter().enumerate() {
            let df = r as f32;
            for (pi, &m) in planes.iter().enumerate() {
                let ang = inv_freq[m] * df;
                x_mat[r * n_feat + 2 * pi] = scale_cos[pi] * ang.cos();
                x_mat[r * n_feat + 2 * pi + 1] = scale_sin[pi] * ang.sin();
            }
            x_mat[r * n_feat + 2 * p_cnt] = 1.0;
        }

        for &lam in &LAM_GRID {
            let raw_coeffs = solve_ridge(&x_mat, n_rows, n_feat, y, 1, Some(sw), lam)?;
            for &prune_frac in &[0.0f32, 0.07f32, 0.14f32] {
                let mut cand_coeffs = vec![0.0f32; 2 * p_cnt];
                let mut max_h = 0.0f32;
                for pi in 0..p_cnt {
                    let c = raw_coeffs[2 * pi] * scale_cos[pi];
                    let s = raw_coeffs[2 * pi + 1] * scale_sin[pi];
                    cand_coeffs[2 * pi] = c;
                    cand_coeffs[2 * pi + 1] = s;
                    max_h = max_h.max(c.hypot(s));
                }
                if prune_frac > 0.0 {
                    let th = prune_frac * max_h;
                    for pi in 0..p_cnt {
                        if cand_coeffs[2 * pi].hypot(cand_coeffs[2 * pi + 1]) < th {
                            cand_coeffs[2 * pi] = 0.0;
                            cand_coeffs[2 * pi + 1] = 0.0;
                        }
                    }
                }

                let mut in_min = f32::INFINITY;
                let mut in_max = f32::NEG_INFINITY;
                let mut out_max = f32::NEG_INFINITY;
                for r in 0..n_rows {
                    let df = r as f32;
                    let mut pred = 0.0f32;
                    for (pi, &m) in planes.iter().enumerate() {
                        let ang = inv_freq[m] * df;
                        pred +=
                            cand_coeffs[2 * pi] * ang.cos() + cand_coeffs[2 * pi + 1] * ang.sin();
                    }
                    if y[r] > 0.2 {
                        if pred < in_min {
                            in_min = pred;
                        }
                        if pred > in_max {
                            in_max = pred;
                        }
                    } else if pred > out_max {
                        out_max = pred;
                    }
                }
                let sep = in_min - out_max;
                if sep > best_sep_seen.0 {
                    best_sep_seen = (sep, in_min, out_max);
                }
                if sep <= 0.08 {
                    continue;
                }

                let mid = 0.5 * (in_min + out_max);
                let amp_norm = sep.max(0.62 * (in_max - out_max)).max(0.18);
                let mut sum_tr_over_kn = 0.0f64;
                for (pi, &m) in planes.iter().enumerate() {
                    let has_c = scale_cos[pi] > 0.0;
                    let has_s = scale_sin[pi] > 0.0;
                    let a_m = if has_c { cand_coeffs[2 * pi] } else { 0.0 };
                    let b_m = if has_s { cand_coeffs[2 * pi + 1] } else { 0.0 };
                    if a_m.hypot(b_m) < 1e-3 {
                        continue;
                    }
                    let (ta, tb, kn_abs) = if !use_k_sin[pi] {
                        (
                            if has_c { a_m / q_norm[m] } else { 0.0 },
                            if has_s { b_m / q_norm[m + half] } else { 0.0 },
                            k_norm[m].abs().max(1e-4),
                        )
                    } else {
                        (
                            if has_c { a_m / q_norm[m + half] } else { 0.0 },
                            if has_s { b_m / q_norm[m] } else { 0.0 },
                            k_norm[m + half].abs().max(1e-4),
                        )
                    };
                    sum_tr_over_kn += (ta.hypot(tb) / kn_abs) as f64;
                }
                let norm_energy = sum_tr_over_kn / (amp_norm as f64);

                if sep >= 0.11
                    && best_strong
                        .as_ref()
                        .map_or(true, |(best_e, _, _, _)| norm_energy < *best_e)
                {
                    best_strong = Some((norm_energy, cand_coeffs.clone(), mid, amp_norm));
                }
                if best_valid
                    .as_ref()
                    .map_or(true, |(best_e, _, _, _)| norm_energy < *best_e)
                {
                    best_valid = Some((norm_energy, cand_coeffs, mid, amp_norm));
                }
            }
        }
    }

    let (_, coeffs, mid, amp_norm) = match best_strong.or(best_valid) {
        Some(chosen) => chosen,
        None => {
            bail!(
                "RopeSolverMarginError: synthesized Fourier RoPE kernel failed separation (in_min={:.3} <= out_max={:.3} + 0.08)",
                best_sep_seen.1,
                best_sep_seen.2
            );
        }
    };

    let base_prod = total_amp / amp_norm.sqrt();

    let mut out = Vec::with_capacity(p_cnt);
    for (pi, &m) in planes.iter().enumerate() {
        let has_c = raw_g_cos[pi] > 1e-4;
        let has_s = raw_g_sin[pi] > 1e-4;
        let a_m = if has_c { coeffs[2 * pi] } else { 0.0 };
        let b_m = if has_s { coeffs[2 * pi + 1] } else { 0.0 };
        if a_m.hypot(b_m) < 1e-3 {
            continue;
        }
        if !use_k_sin[pi] {
            let ta = if has_c { a_m / q_norm[m] } else { 0.0 };
            let tb = if has_s { b_m / q_norm[m + half] } else { 0.0 };
            let tr = ta.hypot(tb).max(1e-6);
            let kn_abs = k_norm[m].abs().max(1e-4);
            let k_sgn = if k_norm[m] >= 0.0 { 1.0 } else { -1.0 };
            let q_sc = base_prod / (tr * kn_abs).sqrt();
            let k_sc = base_prod * k_sgn * (tr / kn_abs).sqrt();
            out.push(CompiledRopePlane {
                plane: m,
                q_cos: q_sc * ta,
                q_sin: -q_sc * tb,
                k_cos: k_sc,
                k_sin: 0.0,
            });
        } else {
            let ta = if has_c { a_m / q_norm[m + half] } else { 0.0 };
            let tb = if has_s { b_m / q_norm[m] } else { 0.0 };
            let tr = ta.hypot(tb).max(1e-6);
            let kn_abs = k_norm[m + half].abs().max(1e-4);
            let k_sgn = if k_norm[m + half] >= 0.0 { 1.0 } else { -1.0 };
            let q_sc = base_prod / (tr * kn_abs).sqrt();
            let k_sc = base_prod * k_sgn * (tr / kn_abs).sqrt();
            out.push(CompiledRopePlane {
                plane: m,
                q_cos: q_sc * tb,
                q_sin: q_sc * ta,
                k_cos: 0.0,
                k_sin: k_sc,
            });
        }
    }
    Ok(SolvedRopeKernel {
        planes: out,
        nope_dc_ratio: -mid / amp_norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::build_inv_freq;

    #[test]
    fn test_all_rope_kernels_theta_1e4_and_1e6() {
        let kernels = vec![
            RopeKernel::AtOffset(1),
            RopeKernel::AtOffset(2),
            RopeKernel::Window { min_d: 1, max_d: 3 },
            RopeKernel::Window { min_d: 2, max_d: 7 },
            RopeKernel::Window { min_d: 1, max_d: 6 },
            RopeKernel::NearestExclSelf { max_d: 8 },
            RopeKernel::Nearest { slope: 0.35 },
            RopeKernel::Nearest { slope: 1.0 },
        ];
        for &(hd, theta, horizon) in &[
            (64usize, 10_000.0f64, 24usize),
            (128usize, 1_000_000.0f64, 28usize),
        ] {
            let inv_freq = build_inv_freq(hd, theta);
            let half = hd / 2;
            let ones = vec![1.0f32; hd];
            let reserved = vec![half - 1, half - 2, half - 3, half - 4];

            // Verify `select_frozen_nope_dims` picks strictly lowest `inv_freq` planes!
            let nope = select_frozen_nope_dims(&inv_freq, &ones, &ones, &reserved, 2048.0, 4);
            assert_eq!(nope.len(), 4);
            for &d_idx in &nope {
                assert!(
                    (d_idx % half) >= half - 8,
                    "expected lowest-frequency planes near half={}, got d_idx={}",
                    half,
                    d_idx
                );
            }

            for k in &kernels {
                let res =
                    solve_rope_kernel(k, &inv_freq, &ones, &ones, &reserved, horizon, 10.0)
                        .unwrap_or_else(|e| {
                            panic!("failed {:?} on hd={} theta={}: {}", k, hd, theta, e)
                        });
                assert!(!res.planes.is_empty());
            }
        }

        // Portable check against cached `Qwen/Qwen3-4B` if available in local HF cache
        if let Ok(snap) =
            crate::hf_hub::resolve_model_dir(std::path::Path::new("Qwen/Qwen3-4B"))
        {
            let st = crate::safetensors_io::SafetensorsStore::open_dir_or_file(&snap).unwrap();
            let inv_freq = build_inv_freq(128, 1_000_000.0);
            let reserved = vec![63, 62, 61, 60];
            for hl in 0..36usize {
                let (_, qn) = st
                    .load_f32(&format!("model.layers.{}.self_attn.q_norm.weight", hl))
                    .unwrap();
                let (_, kn) = st
                    .load_f32(&format!("model.layers.{}.self_attn.k_norm.weight", hl))
                    .unwrap();
                for k in &kernels {
                    let total_amp = (6.2f32 * (128.0f32).sqrt()).sqrt();
                    let res = solve_rope_kernel(k, &inv_freq, &qn, &kn, &reserved, 24, total_amp)
                        .unwrap_or_else(|e| panic!("Qwen3-4B L{} failed {:?}: {}", hl, k, e));
                    assert!(!res.planes.is_empty());
                    if matches!(
                        k,
                        RopeKernel::Window { min_d: 1, max_d: 6 }
                            | RopeKernel::NearestExclSelf { max_d: 8 }
                            | RopeKernel::Nearest { .. }
                    ) {
                        let eq_p: f64 = res
                            .planes
                            .iter()
                            .map(|p| {
                                ((p.q_cos as f64).powi(2) + (p.q_sin as f64).powi(2)) / 128.0
                            })
                            .sum();
                        // Cauchy-Schwarz physical bound scales with the short-wavelength planes `m = 0..9`
                        // (`wavelength <= 35` tokens) that carry local window resolution!
                        let mut pg_vec: Vec<f32> = (0..9)
                            .map(|m| {
                                (qn[m].abs() * kn[m].abs())
                                    .max(qn[m + 64].abs() * kn[m + 64].abs())
                            })
                            .collect();
                        pg_vec.sort_by(f32::total_cmp);
                        let short_med_gain = pg_vec[4].max(0.10);
                        let cs_scaled_eq = eq_p * (short_med_gain as f64) / 2.5;
                        assert!(
                            cs_scaled_eq <= 1.65,
                            "Qwen3-4B L{} {:?} exceeded Cauchy-Schwarz-normalized head energy: eq_p={:.3} (short_med_gain={:.3}, cs_scaled={:.3})",
                            hl,
                            k,
                            eq_p,
                            short_med_gain,
                            cs_scaled_eq
                        );
                        if hl == 18 || hl == 20 {
                            assert!(
                                eq_p <= 1.15,
                                "Qwen3-4B graft attn L{} {:?} exceeded head energy budget: eq_p={:.3} > 1.15",
                                hl,
                                k,
                                eq_p
                            );
                        }
                    }
                }
            }
        }
    }
}
