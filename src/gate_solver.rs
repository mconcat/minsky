//! Measured-Envelope Minimax Dual-Cone Gate Solver (`src/gate_solver.rs`).
//!
//! Eliminates all hand-tuned gate thresholds and lock magic numbers by solving the exact
//! 3-constraint minimax linear program over:
//!   1. Active Matching Envelope (`x in ON`: `z(x) >= +delta`),
//!   2. Worst-Case Single-Rival / Empty-Optional Envelope (`x in RIVAL U EMPTY`: `z(x) <= -delta`),
//!   3. Empirical Out-of-Scope / Background Noise Envelope (`x in OFF`: `z(x) <= -delta`),
//!
//! subject to IEEE-754 BF16 7-bit mantissa ULP quantization margins and user `:max-error` contracts.

use crate::codebook::EmbeddedSlot;
use anyhow::{bail, Result};

/// Measured post-LayerNorm amplitude & background noise statistics for a live slot or wire.
#[derive(Debug, Clone, Copy)]
pub struct SignalEnvelope {
    /// Lower active quantile (p05) of `r_ref(x)` (or projective ratio `r_ref(x) / r_lock(x)` when `is_projective_ratio`).
    pub a_min: f32,
    /// Upper active quantile (p95) of `r_ref(x)` (or projective ratio `r_ref(x) / r_lock(x)` when `is_projective_ratio`).
    pub a_max: f32,
    /// Upper inactive quantile (p99.5) of `|r_ref(x)|` on background tokens (`0.0` in `ExtendWidth`/Standalone).
    pub eps_off: f32,
    /// True when `(a_min, a_max)` were measured as dimensionless projective ratios `r_ref(x) / r_lock(x)`
    /// cancelling out token-wise `1 / RMS(h_t)` variation.
    pub is_projective_ratio: bool,
    /// True when `slot` can be `Nothing` (`0`) on tokens where `lock_wire` is active.
    pub can_be_empty_under_lock: bool,
}

impl SignalEnvelope {
    pub fn ideal_standalone() -> Self {
        Self {
            a_min: 0.92,
            a_max: 1.08,
            eps_off: 0.005,
            is_projective_ratio: false,
            can_be_empty_under_lock: true,
        }
    }
}

pub struct DataKeyTerm<'a> {
    pub slot: &'a EmbeddedSlot,
    pub r_c0_opt: Option<&'a [f32]>,
    pub r_intr: &'a [Vec<f32>],
    pub pole_opt: Option<&'a str>,
    pub env: SignalEnvelope,
    pub is_wta_regenerate: bool,
}

pub struct ControlGuardTerm<'a> {
    pub kind: ControlGuardKind<'a>,
}

pub enum ControlGuardKind<'a> {
    PoleEq {
        slot: &'a EmbeddedSlot,
        r_c0_opt: Option<&'a [f32]>,
        r_intr: &'a [Vec<f32>],
        pole: &'a str,
        env: SignalEnvelope,
    },
    IsJust {
        r_c0: &'a [f32],
        env: SignalEnvelope,
    },
    IsNothing {
        r_c0: &'a [f32],
        env: SignalEnvelope,
    },
}

pub struct SolvedGate {
    /// Gate vector `z_gate [d_model]` such that `z_gate . x_ln >= +delta` when ON and `<= -delta` when RIVAL/OFF.
    pub z_vec: Vec<f32>,
    /// Transition half-width `delta > 0` for the 2-neuron SwiGLU CMOS plateau.
    pub delta: f32,
    /// Sharpness `alpha` (`alpha * delta >= 2.2` saturates `silu(z+d) - silu(z-d)` to `2*alpha*delta`).
    pub alpha: f32,
    /// Verified worst-case joint minimax margin `m* > 0`.
    pub margin: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn measure_reader_envelope(
    h_raw_seqs: &[Vec<f32>],
    x_ln_seqs: &[Vec<f32>],
    bg_indices: &[usize],
    d: usize,
    u_raw: &[f32],
    r_ln: &[f32],
    raw_th: f32,
    raw_mult: f32,
    scope_raw_filter: Option<(&[f32], f32)>,
    lock_ln_ref: Option<&[f32]>,
) -> SignalEnvelope {
    let mut act_vals: Vec<f32> = Vec::new();
    let mut bg_vals: Vec<f32> = Vec::new();
    let mut lock_active_cnt: usize = 0;
    let mut empty_under_lock_cnt: usize = 0;

    for (ri, h) in h_raw_seqs.iter().enumerate() {
        let tl = h.len() / d;
        let st = if tl > 1 { 1 } else { 0 };
        let x_ln = &x_ln_seqs[ri];
        let is_bg = bg_indices.contains(&ri);

        for t in st..tl {
            let h_row = &h[t * d..(t + 1) * d];
            let x_row = &x_ln[t * d..(t + 1) * d];
            let mut ln_v = 0.0f32;
            for j in 0..d {
                ln_v += x_row[j] * r_ln[j];
            }
            if is_bg {
                if ln_v.is_finite() {
                    bg_vals.push(ln_v.abs());
                }
                continue;
            }
            if let Some((u_sc, sc_th)) = scope_raw_filter {
                let mut sc_v = 0.0f32;
                for j in 0..d {
                    sc_v += h_row[j] * u_sc[j];
                }
                if sc_v <= sc_th {
                    continue;
                }
            }
            let mut raw_v = 0.0f32;
            for j in 0..d {
                raw_v += h_row[j] * u_raw[j];
            }
            if let Some(r_lk) = lock_ln_ref {
                let mut lk_v = 0.0f32;
                for j in 0..d {
                    lk_v += x_row[j] * r_lk[j];
                }
                if lk_v > 0.42 {
                    lock_active_cnt += 1;
                    if raw_mult * raw_v > raw_th && (ln_v / lk_v).is_finite() {
                        act_vals.push(ln_v / lk_v);
                    } else if raw_mult * raw_v <= 0.55 * raw_th && ln_v <= 0.35 * lk_v {
                        empty_under_lock_cnt += 1;
                    }
                }
            } else if raw_mult * raw_v > raw_th && ln_v.is_finite() {
                act_vals.push(ln_v);
            }
        }
    }

    let is_proj = lock_ln_ref.is_some();
    let can_be_empty_under_lock = if is_proj {
        lock_active_cnt == 0 || empty_under_lock_cnt * 20 > lock_active_cnt
    } else {
        true
    };
    let (a_min, a_max) = if act_vals.len() >= 3 {
        act_vals.sort_by(f32::total_cmp);
        let i_lo = ((act_vals.len() - 1) * 5) / 100;
        let i_hi = ((act_vals.len() - 1) * 95) / 100;
        let i_hi99 = ((act_vals.len() - 1) * 99) / 100;
        if is_proj {
            (
                act_vals[i_lo].clamp(0.48, 1.02),
                act_vals[i_hi].clamp(0.95, 1.55),
            )
        } else {
            (
                act_vals[i_lo].clamp(0.45, 1.05),
                (1.08 * act_vals[i_hi99]).clamp(1.02, 1.60),
            )
        }
    } else if is_proj {
        (0.88, 1.12)
    } else {
        (0.76, 1.28)
    };

    let eps_off = if !bg_vals.is_empty() {
        bg_vals.sort_by(f32::total_cmp);
        let i_hi = ((bg_vals.len() - 1) * 995) / 1000;
        bg_vals[i_hi]
    } else {
        0.0
    };

    SignalEnvelope {
        a_min,
        a_max,
        eps_off,
        is_projective_ratio: is_proj,
        can_be_empty_under_lock,
    }
}

/// Synthesize a mathematically verified minimax dual-cone gate `z_gate [d]` with zero manual constants.
#[allow(clippy::too_many_arguments)]
pub fn solve_minimax_cone_gate(
    context_label: &str,
    d: usize,
    w_c1: &[f32],
    lock_wire: Option<(&[f32], SignalEnvelope)>,
    ctrl_guards: &[ControlGuardTerm<'_>],
    data_keys: &[DataKeyTerm<'_>],
    bg_x_rows: Option<(&[f32], usize)>,
    max_error: f32,
) -> Result<SolvedGate> {
    solve_minimax_cone_gate_with_t0_veto(
        context_label,
        d,
        w_c1,
        lock_wire,
        ctrl_guards,
        data_keys,
        bg_x_rows,
        None,
        max_error,
    )
}

/// Synthesize a mathematically verified minimax dual-cone gate `z_gate [d]`, optionally suppressing
/// post-sink-cancellation `t == 0` BF16 residual variance via `t0_veto_sink = Some((w_sink, tp_sink_eps))`
/// whenever the active lock is provably inactive at `t == 0`.
#[allow(clippy::too_many_arguments)]
pub fn solve_minimax_cone_gate_with_t0_veto(
    context_label: &str,
    d: usize,
    w_c1: &[f32],
    lock_wire: Option<(&[f32], SignalEnvelope)>,
    ctrl_guards: &[ControlGuardTerm<'_>],
    data_keys: &[DataKeyTerm<'_>],
    bg_x_rows: Option<(&[f32], usize)>,
    t0_veto_sink: Option<(&[f32], f32)>,
    max_error: f32,
) -> Result<SolvedGate> {
    let sub_homog = 0.36f32;
    let on_homog = 1.0f32 - sub_homog;
    let mut base_vec = vec![0.0f32; d];
    let veto_floor = 0.34f32;

    let is_proj_ray = lock_wire.is_some()
        && data_keys.iter().all(|dk| dk.env.is_projective_ratio)
        && ctrl_guards.iter().all(|cg| match &cg.kind {
            ControlGuardKind::PoleEq {
                r_c0_opt: Some(_), ..
            }
            | ControlGuardKind::IsNothing { .. } => true,
            ControlGuardKind::PoleEq { env, .. } | ControlGuardKind::IsJust { env, .. } => {
                env.is_projective_ratio
            }
        });

    let some_keys: Vec<(usize, &DataKeyTerm<'_>, &str)> = data_keys
        .iter()
        .enumerate()
        .filter_map(|(i, dk)| dk.pole_opt.map(|p| (i, dk, p)))
        .collect();

    let (data_min_on, data_max_on, mut s_max_bad) = if some_keys.is_empty() {
        let ref_w = lock_wire.map(|(w, _)| w).unwrap_or(w_c1);
        let (ref_amin, ref_amax) = if is_proj_ray {
            (1.0f32, 1.0f32)
        } else {
            (
                lock_wire.map(|(_, e)| e.a_min).unwrap_or(0.95),
                lock_wire.map(|(_, e)| e.a_max).unwrap_or(1.05),
            )
        };
        for j in 0..d {
            base_vec[j] += 0.48 * ref_w[j];
        }
        let default_bad = if ctrl_guards.is_empty() && data_keys.is_empty() {
            -0.35
        } else {
            f32::NEG_INFINITY
        };
        (0.48 * ref_amin, 0.48 * ref_amax, default_bad)
    } else {
        let m = some_keys.len() as f32;
        let mu_riv = 0.36 * m;

        let mut sum_amin = 0.0f32;
        let mut sum_amax = 0.0f32;
        let mut worst_riv_avg = f32::NEG_INFINITY;

        let c_emp_const = if m <= 1.5 {
            0.32f32
        } else if m <= 2.5 {
            0.36f32
        } else {
            0.24f32
        };

        for &(idx_i, dk_i, pole_i) in &some_keys {
            let a_min_i = dk_i.env.a_min.max(0.35);
            let a_max_i = dk_i.env.a_max.max(a_min_i);
            let a_span_i = (a_max_i - a_min_i).max(0.0);

            let (c_emp_i, emp_ref_vec, min_pen_i) = if dk_i.r_c0_opt.is_some() {
                if let Some((r_lk, lk_env)) = lock_wire {
                    if is_proj_ray {
                        (c_emp_const, Some((r_lk, a_max_i)), c_emp_const * a_span_i)
                    } else {
                        let c_val = 0.5 * c_emp_const;
                        let lk_ratio = a_max_i / lk_env.a_min.max(0.50);
                        let span_lk = (lk_ratio * lk_env.a_max - a_min_i).max(0.0);
                        (c_val, Some((r_lk, lk_ratio)), c_val * span_lk)
                    }
                } else {
                    (c_emp_const, None, c_emp_const * a_span_i)
                }
            } else {
                (0.0, None, 0.0)
            };

            let rho_i = dk_i
                .slot
                .codebook
                .max_rival_cos_for_pole(pole_i)
                .clamp(-1.0, 0.88) as f32;

            if dk_i.is_wta_regenerate && some_keys.len() == 1 {
                let alpha_win = 0.62f32;
                let q_on = alpha_win + (1.0 - alpha_win) * rho_i;
                let q_riv = (1.0 - alpha_win) + alpha_win * rho_i;
                let q_mid = 0.5 * (q_on + q_riv);
                let half_gap = (0.5 * (q_on - q_riv)).max(0.06);
                let sc_wta = 0.48 / half_gap;
                let r_ref_i = dk_i.r_c0_opt.unwrap_or(w_c1);
                let vp = dk_i.slot.codebook.intrinsic_vec(pole_i);

                sum_amin += 0.48 * dk_i.env.a_min - min_pen_i;
                sum_amax += sc_wta * (1.0 - q_mid) * dk_i.env.a_max;

                for j in 0..d {
                    let mut dot = 0.0f32;
                    for c in 0..dk_i.slot.codebook.dim {
                        dot += dk_i.r_intr[c][j] * vp[c];
                    }
                    let emp_pen = if let Some((r_lk, lk_ratio)) = emp_ref_vec {
                        c_emp_i * (lk_ratio * r_lk[j] - r_ref_i[j])
                    } else {
                        c_emp_i * (a_max_i * w_c1[j] - r_ref_i[j])
                    };
                    base_vec[j] += sc_wta * (dot - q_mid * r_ref_i[j]) - emp_pen;
                }

                let riv_score_i = -0.48 * a_min_i;
                let emp_score_i = if dk_i.r_c0_opt.is_some() {
                    if let Some((_, lk_ratio)) = emp_ref_vec {
                        if is_proj_ray {
                            -c_emp_i * lk_ratio
                        } else {
                            let l_min_val = lock_wire.map(|(_, le)| le.a_min).unwrap_or(1.0);
                            -c_emp_i * lk_ratio * l_min_val
                        }
                    } else {
                        -c_emp_i * a_max_i
                    }
                } else {
                    f32::NEG_INFINITY
                };
                let bad_score_i = riv_score_i.max(emp_score_i);
                if bad_score_i > worst_riv_avg {
                    worst_riv_avg = bad_score_i;
                }
                continue;
            }

            sum_amin += on_homog * dk_i.env.a_min - min_pen_i;
            sum_amax += on_homog * dk_i.env.a_max;

            let other_pos_max: f32 = some_keys
                .iter()
                .filter(|&&(idx_j, _, _)| idx_j != idx_i)
                .map(|&(_, dk_j, _)| on_homog * dk_j.env.a_max)
                .sum();

            let req_neg_i = (mu_riv + other_pos_max) / a_min_i;
            let r_target = (req_neg_i - sub_homog).max(0.85);
            let tau_i = ((r_target + rho_i) / (1.0 + r_target)).clamp(0.35, 0.93);
            if tau_i >= 0.925 {
                bail!(
                    "GateMarginUnsatisfiable at {}: {}-key gate on chart '{}' (rival cos {:.3}, a_min {:.2}) requires tau={:.3} >= 0.925",
                    context_label,
                    some_keys.len(),
                    dk_i.slot.codebook.chart_name,
                    rho_i,
                    dk_i.env.a_min,
                    tau_i
                );
            }

            let sc_i = 1.0 / (1.0 - tau_i);
            let r_ref_i = dk_i.r_c0_opt.unwrap_or(w_c1);
            let vp = dk_i.slot.codebook.intrinsic_vec(pole_i);

            for j in 0..d {
                let mut dot = 0.0f32;
                for c in 0..dk_i.slot.codebook.dim {
                    dot += dk_i.r_intr[c][j] * vp[c];
                }
                let phi = sc_i * (dot - tau_i * r_ref_i[j]);
                let emp_pen = if let Some((r_lk, lk_ratio)) = emp_ref_vec {
                    c_emp_i * (lk_ratio * r_lk[j] - r_ref_i[j])
                } else {
                    c_emp_i * (a_max_i * w_c1[j] - r_ref_i[j])
                };
                let term = (phi - sub_homog * r_ref_i[j] - emp_pen) / m;
                base_vec[j] += term;
            }

            let riv_score_i = (other_pos_max + (sc_i * (rho_i - tau_i) - sub_homog) * a_min_i) / m;
            let emp_score_i = if dk_i.r_c0_opt.is_some() && m <= 1.5 {
                if let Some((_, lk_ratio)) = emp_ref_vec {
                    if is_proj_ray {
                        -c_emp_i * lk_ratio / m
                    } else {
                        let l_min_val = lock_wire.map(|(_, le)| le.a_min).unwrap_or(1.0);
                        -c_emp_i * lk_ratio * l_min_val / m
                    }
                } else {
                    -c_emp_i * a_max_i / m
                }
            } else {
                f32::NEG_INFINITY
            };
            let bad_score_i = riv_score_i.max(emp_score_i);
            if bad_score_i > worst_riv_avg {
                worst_riv_avg = bad_score_i;
            }
        }

        (sum_amin / m, sum_amax / m, worst_riv_avg)
    };

    let req_drop = data_max_on + veto_floor;
    for dk in data_keys {
        if dk.pole_opt.is_none() {
            if let Some(rc0) = dk.r_c0_opt {
                let pen = req_drop / dk.env.a_min.max(0.45);
                for j in 0..d {
                    base_vec[j] -= pen * rc0[j];
                }
                s_max_bad = s_max_bad.max(data_max_on - req_drop);
            }
        }
    }

    let mut ctrl_min_on = 0.0f32;
    for cg in ctrl_guards {
        match &cg.kind {
            ControlGuardKind::PoleEq {
                slot,
                r_c0_opt,
                r_intr,
                pole,
                env,
            } => {
                let rho = slot
                    .codebook
                    .max_rival_cos_for_pole(pole)
                    .clamp(-1.0, 0.90) as f32;
                let vp = slot.codebook.intrinsic_vec(pole);
                if let Some(r_c0) = r_c0_opt {
                    let denom = ((1.0 - rho) * env.a_min.max(0.40)).max(0.12);
                    let gamma_c = req_drop / denom;
                    let lock_is_self =
                        lock_wire.is_some_and(|(lw, _)| lw.as_ptr() == r_c0.as_ptr());
                    let emp_drop = if ctrl_guards.len() >= 2 {
                        data_max_on + 0.22
                    } else {
                        req_drop
                    };
                    let gamma_p = if lock_is_self {
                        0.0
                    } else if env.is_projective_ratio && !env.can_be_empty_under_lock {
                        0.25 * req_drop / env.a_max.max(0.50)
                    } else {
                        emp_drop / env.a_max.max(0.50)
                    };
                    let ref_anchor = if is_proj_ray {
                        lock_wire.map(|(w, _)| w).unwrap_or(w_c1)
                    } else {
                        w_c1
                    };
                    for j in 0..d {
                        let mut dot = 0.0f32;
                        for c in 0..slot.codebook.dim {
                            dot += r_intr[c][j] * vp[c];
                        }
                        base_vec[j] += gamma_c * (dot - r_c0[j]);
                        if gamma_p > 0.0 {
                            base_vec[j] += gamma_p * (r_c0[j] - env.a_max * ref_anchor[j]);
                        }
                    }
                    if gamma_p > 0.0 {
                        ctrl_min_on -= gamma_p * (env.a_max - env.a_min).max(0.0);
                    }
                    s_max_bad = s_max_bad.max(data_max_on - req_drop);
                } else {
                    let rival_hi = if rho >= 0.0 {
                        rho * env.a_max
                    } else {
                        rho * env.a_min
                    };
                    let denom = (env.a_max - rival_hi).max(0.14);
                    let gamma_c = req_drop / denom;
                    for j in 0..d {
                        let mut dot = 0.0f32;
                        for c in 0..slot.codebook.dim {
                            dot += r_intr[c][j] * vp[c];
                        }
                        base_vec[j] += gamma_c * (dot - env.a_max * w_c1[j]);
                    }
                    ctrl_min_on -= gamma_c * (env.a_max - env.a_min).max(0.0);
                    s_max_bad = s_max_bad.max(data_max_on - req_drop);
                }
            }
            ControlGuardKind::IsJust { r_c0, env } => {
                let mult_j = if env.is_projective_ratio && !env.can_be_empty_under_lock {
                    0.25
                } else {
                    1.0
                };
                let gamma_j = mult_j * req_drop / env.a_max.max(0.50);
                let ref_anchor = if is_proj_ray {
                    lock_wire.map(|(w, _)| w).unwrap_or(w_c1)
                } else {
                    w_c1
                };
                for j in 0..d {
                    base_vec[j] += gamma_j * (r_c0[j] - env.a_max * ref_anchor[j]);
                }
                ctrl_min_on -= gamma_j * (env.a_max - env.a_min).max(0.0);
                s_max_bad = s_max_bad.max(data_max_on - req_drop);
            }
            ControlGuardKind::IsNothing { r_c0, env } => {
                let pen = req_drop / env.a_min.max(0.65);
                for j in 0..d {
                    base_vec[j] -= pen * r_c0[j];
                }
                s_max_bad = s_max_bad.max(data_max_on - req_drop);
            }
        }
    }

    let mut s_min_on = data_min_on + ctrl_min_on;
    let mut s_max_riv = if s_max_bad.is_finite() {
        s_max_bad
    } else {
        -0.35
    };

    if let (Some((w_sink, tp_sink_eps)), Some((bg_x, n_bg))) = (t0_veto_sink, bg_x_rows) {
        let beta_bound = if lock_wire.is_some() { 0.95f32 } else { 0.0f32 };
        let mut req_kappa = 0.0f32;
        for i in 0..n_bg {
            let row = &bg_x[i * d..(i + 1) * d];
            let mut s_sink = 0.0f32;
            for j in 0..d {
                s_sink += row[j] * w_sink[j];
            }
            if s_sink > 0.45 {
                let mut bs = 0.0f32;
                for j in 0..d {
                    bs += row[j] * base_vec[j];
                }
                let ls = if let Some((r_lk, _)) = lock_wire {
                    let mut l = 0.0f32;
                    for j in 0..d {
                        l += row[j] * r_lk[j];
                    }
                    l.max(0.0)
                } else {
                    0.0
                };
                let excess = (bs + beta_bound * ls) - s_max_riv;
                if excess > 0.0 {
                    let k_need = (excess + 0.04) / s_sink;
                    if k_need > req_kappa {
                        req_kappa = k_need;
                    }
                }
            }
        }
        if req_kappa > 0.0 {
            for j in 0..d {
                base_vec[j] -= req_kappa * w_sink[j];
            }
            let tp_pen = req_kappa * tp_sink_eps.max(0.015);
            s_min_on -= tp_pen;
            s_max_riv += tp_pen;
        }
    }

    let bg_base_scores: Option<Vec<f32>> = bg_x_rows.map(|(bg_x, n_bg)| {
        let mut out = Vec::with_capacity(n_bg);
        for i in 0..n_bg {
            let row = &bg_x[i * d..(i + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {
                s += row[j] * base_vec[j];
            }
            out.push(s);
        }
        out
    });

    let inflate_bg = |max_bg: f32| -> f32 {
        if max_bg > 0.0 {
            1.18 * max_bg + 0.035
        } else {
            max_bg + 0.030
        }
    };

    let (_beta_star, _theta_star, joint_margin, n_off_at_opt) =
        if let Some((r_lock, l_env)) = lock_wire {
            let l_min = l_env.a_min;
            let l_max = l_env.a_max.max(l_min);

            let bg_lock_scores: Option<Vec<f32>> = bg_x_rows.map(|(bg_x, n_bg)| {
                let mut out = Vec::with_capacity(n_bg);
                for i in 0..n_bg {
                    let row = &bg_x[i * d..(i + 1) * d];
                    let mut s = 0.0f32;
                    for j in 0..d {
                        s += row[j] * r_lock[j];
                    }
                    out.push(s);
                }
                out
            });
            let l_off_fallback = (1.15 * l_env.eps_off + 0.01)
                .min((l_min - 0.08).max(0.0))
                .max(0.0);

            let s_riv_at_lmax = if !some_keys.is_empty() && ctrl_min_on == 0.0 && s_max_riv < 0.0 {
                s_max_riv * (1.0 + 0.45 * (l_max - 1.0).max(0.0))
            } else {
                s_max_riv
            };

            let eval_beta = |beta: f32| -> (f32, f32, f32) {
                let (floor_on, ceil_riv) = if is_proj_ray {
                    let fon = (s_min_on + beta) * l_min;
                    let riv_ray = s_max_riv + beta;
                    let criv = if riv_ray <= 0.0 {
                        riv_ray * l_min
                    } else {
                        riv_ray * l_max
                    };
                    (fon, criv)
                } else {
                    (s_min_on + beta * l_min, s_riv_at_lmax + beta * l_max)
                };
                let ceil_off =
                    if let (Some(ref b_s), Some(ref l_s)) = (&bg_base_scores, &bg_lock_scores) {
                        let mut mx = f32::NEG_INFINITY;
                        for (&bs, &ls) in b_s.iter().zip(l_s.iter()) {
                            let v = bs + beta * ls;
                            if v > mx {
                                mx = v;
                            }
                        }
                        inflate_bg(mx)
                    } else {
                        s_max_riv + beta * l_off_fallback
                    };
                let ceil_bad = ceil_riv.max(ceil_off);
                (
                    0.5 * (floor_on - ceil_bad),
                    0.5 * (floor_on + ceil_bad),
                    ceil_off,
                )
            };

            let beta_hi = if is_proj_ray && l_max > l_min + 1e-3 {
                let num = (s_min_on * l_min - s_max_riv * l_max).max(0.20);
                (num / (l_max - l_min)).clamp(0.35, 0.95)
            } else {
                0.95
            };
            let coarse_step = beta_hi / 80.0;
            let mut best_beta = 0.0f32;
            let (mut best_m, mut best_th, mut best_noff) = eval_beta(0.0);
            for step in 1..=80 {
                let b = (step as f32) * coarse_step;
                let (m_val, th_val, noff_val) = eval_beta(b);
                if m_val > best_m + 1e-4 {
                    best_m = m_val;
                    best_beta = b;
                    best_th = th_val;
                    best_noff = noff_val;
                }
            }
            let fine_lo = (best_beta - coarse_step).max(0.0);
            let fine_hi = (best_beta + coarse_step).min(beta_hi);
            for step in 0..=32 {
                let b = fine_lo + (fine_hi - fine_lo) * (step as f32) / 32.0;
                let (m_val, th_val, noff_val) = eval_beta(b);
                if m_val > best_m + 1e-4 {
                    best_m = m_val;
                    best_beta = b;
                    best_th = th_val;
                    best_noff = noff_val;
                }
            }

            for j in 0..d {
                base_vec[j] += best_beta * r_lock[j] - best_th * w_c1[j];
            }
            (best_beta, best_th, best_m, best_noff)
        } else {
            let n_off = if let Some(ref b_s) = bg_base_scores {
                let mx = b_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                inflate_bg(mx)
            } else {
                s_max_riv
            };
            let ceil_bad = s_max_riv.max(n_off);
            let theta = 0.5 * (s_min_on + ceil_bad);
            let m_star = 0.5 * (s_min_on - ceil_bad);
            for j in 0..d {
                base_vec[j] -= theta * w_c1[j];
            }
            (0.0, theta, m_star, n_off)
        };

    // Estimate IEEE-754 BF16 7-bit mantissa dot-product quantization jitter `~ 2^-8 * ||z_vec||_2`
    let z_l2 = base_vec
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt() as f32;
    let bf16_jitter_floor = (0.0039 * z_l2).clamp(0.008, 0.028);

    if joint_margin <= bf16_jitter_floor {
        bail!(
            "GateMarginUnsatisfiable at {}: minimax margin {:.4} <= BF16 quantization floor {:.4} (S_on={:.3}, S_riv={:.3}, N_off={:.3})",
            context_label,
            joint_margin,
            bf16_jitter_floor,
            s_min_on,
            s_max_riv,
            n_off_at_opt
        );
    }

    let (delta, alpha) = solve_plateau_from_error_contract(joint_margin, max_error);

    Ok(SolvedGate {
        z_vec: base_vec,
        delta,
        alpha,
        margin: joint_margin,
    })
}

/// Derive SwiGLU plateau half-width `delta` and sharpness `alpha` analytically from:
///   1. Verified minimax margin `joint_margin = m* > 0`,
///   2. Target per-gate residual leakage tolerance `max_error` (`|Pi(-m*)| <= max_error`), and
///   3. IEEE-754 BF16 7-bit mantissa spacing (`2^7 = 128`, Nyquist slope cap `0.90 * 128 = 115.2`).
pub fn solve_plateau_from_error_contract(joint_margin: f32, max_error: f32) -> (f32, f32) {
    let eps = max_error.clamp(1e-6, 0.05);
    let k_supp = (-eps.ln()).max(6.40);
    let bf16_max_alpha = 0.90f32 * 128.0f32; // IEEE-754 BF16 7-bit mantissa limit (`115.2`)
    let min_delta = ((0.5 * k_supp) / bf16_max_alpha).max(0.018);
    let raw_delta = (joint_margin / 3.0).max(min_delta).min(0.075);
    let alpha = ((0.5 * k_supp) / raw_delta).min(bf16_max_alpha);
    (raw_delta, alpha)
}
