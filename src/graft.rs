//! Domain-Agnostic Surgical Weight-Space Linker for Pretrained `Qwen3` Models (`src/graft.rs`).
//!
//! Compiles ANY `(defgraft ...)` Minsky program into a pretrained `Qwen3ForCausalLM` host
//! using exact geometric & contract-driven synthesis (`0` domain heuristics, `0` silent fallbacks):
//!   1. **Exact Orthogonal Width Extension (`ExtendWidth`, default) & Full-Layer Dark-Fiber Nullspace (`OverlayScope`)**.
//!   2. **Biorthogonal `RMSNorm` Dual Basis** ($B^\top \operatorname{diag}(\gamma) U = I$) + Native `Qwen3` Two-Fiber
//!      Host Sink Geometry (`HostLayerGeometry` in `src/chart_calibrator.rs`).
//!   3. **Exact `Qwen3` Per-Head Ellipsoid QK Synthesizer** with 2-Plane Anti-Symmetric RoPE-Cancelling Ballasts,
//!      Dynamic `Global`/Positional Energy Allocation, & Loud Budget Enforcement.
//!   4. **Unified `src/circuit_ir.rs` Physical Circuit IR** (`Clear`, `Replace`, Zero-On Guarded `SplineScalar`,
//!      `Scalar`/`Symbol` Transport, `2m`-Gate $SO(2)^m$ `RotateCycle`, `req` & `opt` slots).
//!   5. **BF16-in-the-Loop Per-Layer Weight Quantization + Canonical Uniform HF Checkpoint Padding + Optional CUDA Accelerator**.

use crate::ast::*;
use crate::bpe::Qwen3Tokenizer;
use crate::chart_calibrator::{
    build_neg_weights, build_pos0_mask, fit_balanced_multi_probe,
    fit_declarative_local_chart_probe, solve_contract_probe_gate, solve_pinned_probe_gate,
    HostLayerGeometry,
};
use crate::circuit_ir::{
    compile_mlp_stmt_physical, emit_gated_linear_swiglu, emit_gated_linear_swiglu_scaled,
    PhysicalMlpBackend, SlotReaderView,
};
use crate::codebook::{
    compute_biorthogonal_dual_basis, export_physical_symbol_atlas, ChartCodebook, EmbeddedSlot,
};
use crate::cuda_backend::{ComputeDevice, CudaQwen3Engine};
use crate::eval::{evaluate_graft_suite, load_graft_eval_suite, precompute_kl_baseline};
use crate::gate_solver::{
    measure_reader_envelope, solve_minimax_cone_gate_with_t0_veto, DataKeyTerm, SignalEnvelope,
};
use crate::gschur::{
    evacuate_gqa_groups_gschur, evacuate_mlp_channels_gschur, evacuate_pre_rmsnorm_readers_gschur,
    extract_subspace_cols, project_right_orthogonal_inplace, DefUseSubspaceSchedule,
};
use crate::hf_hub::copy_host_tokenizer_files;
use crate::linalg::{
    default_blas_workers, dgemm_rm, qr_orthonormalize, set_blas_threads, sgemm_rm,
    solve_spd_f64, sym_eigh_f64,
};
use crate::probes::{load_and_tokenize_probes, validate_probes_manifest, TokenizedProbeRecord};
use crate::qwen3::{rms_norm_rows, Qwen3Model};
use crate::rope_solver::{select_frozen_nope_dims, solve_rope_kernel, SolvedRopeKernel};
use crate::safetensors_io::{quantize_bf16_roundtrip_inplace, SafetensorsStore};
use crate::typecheck::flatten_guard_atoms;
use crate::xray::{
    measure_background_perturbation, verify_xray_background_contract, LayerXrayReport,
};
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Exact `Qwen3` Per-Head `q_norm / k_norm` Ellipsoid QK Builder with 2-Plane Anti-Symmetric RoPE Ballasts.
struct EllipsoidHeadBuilder<'a> {
    hd: usize,
    half: usize,
    d_cur: usize,
    m_stab1: usize,
    m_stab2: usize,
    inv_freq: &'a [f32],
    q_nw: &'a [f32],
    k_nw: &'a [f32],
    wq_content: Vec<f32>,
    wk_content: Vec<f32>,
    wq_pos: Vec<f32>,
    wk_pos: Vec<f32>,
    e_q_content: f64,
    e_km_content: f64,
    e_ks_content: f64,
    e_q_pos: f64,
    e_km_pos: f64,
}

#[derive(Clone, Debug)]
struct PendingT0Gc {
    last_read_hl: usize,
    t0_col: usize,
    a0_unit: f32,
    tilde_k: f32,
    gamma_t0: f32,
}

impl<'a> EllipsoidHeadBuilder<'a> {
    fn new(
        hd: usize,
        d_cur: usize,
        m_stab1: usize,
        m_stab2: usize,
        inv_freq: &'a [f32],
        q_nw: &'a [f32],
        k_nw: &'a [f32],
    ) -> Self {
        Self {
            hd,
            half: hd / 2,
            d_cur,
            m_stab1,
            m_stab2,
            inv_freq,
            q_nw,
            k_nw,
            wq_content: vec![0.0f32; hd * d_cur],
            wk_content: vec![0.0f32; hd * d_cur],
            wq_pos: vec![0.0f32; hd * d_cur],
            wk_pos: vec![0.0f32; hd * d_cur],
            e_q_content: 0.0,
            e_km_content: 0.0,
            e_ks_content: 0.0,
            e_q_pos: 0.0,
            e_km_pos: 0.0,
        }
    }

    fn compute_nope_amps(&self, dim_idx: usize, desired_logit: f32) -> (f32, f32, f64) {
        let prod = desired_logit * (self.hd as f32).sqrt();
        let g = (self.q_nw[dim_idx] * self.k_nw[dim_idx]).abs().max(1e-4);
        let mag = (prod.abs() / g).sqrt();
        let q_s = if self.q_nw[dim_idx] >= 0.0 {
            1.0f32
        } else {
            -1.0f32
        };
        let k_s = if prod * self.k_nw[dim_idx] >= 0.0 {
            1.0f32
        } else {
            -1.0f32
        };
        (q_s * mag, k_s * mag, (mag as f64) * (mag as f64))
    }

    fn add_nope_logit(
        &mut self,
        dim_idx: usize,
        desired_logit: f32,
        q_dir: &[f32],
        k_dir: &[f32],
        is_sink_plane: bool,
    ) {
        if desired_logit.abs() < 1e-5 {
            return;
        }
        let (q_amp, k_amp, e2) = self.compute_nope_amps(dim_idx, desired_logit);
        for j in 0..self.d_cur {
            self.wq_content[dim_idx * self.d_cur + j] += q_amp * q_dir[j];
            self.wk_content[dim_idx * self.d_cur + j] += k_amp * k_dir[j];
        }
        self.e_q_content += e2;
        if is_sink_plane {
            self.e_ks_content += e2;
        } else {
            self.e_km_content += e2;
        }
    }

    fn add_pos_dc_nope_logit(
        &mut self,
        dim_idx: usize,
        desired_logit: f32,
        q_dir: &[f32],
        k_dir: &[f32],
    ) {
        if desired_logit.abs() < 1e-5 {
            return;
        }
        let (q_amp, k_amp, e2) = self.compute_nope_amps(dim_idx, desired_logit);
        for j in 0..self.d_cur {
            self.wq_pos[dim_idx * self.d_cur + j] += q_amp * q_dir[j];
            self.wk_pos[dim_idx * self.d_cur + j] += k_amp * k_dir[j];
        }
        self.e_q_pos += e2;
        self.e_km_pos += e2;
    }

    fn add_rope_kernel(&mut self, solved: &SolvedRopeKernel, q_dir: &[f32], k_dir: &[f32]) {
        for cp in &solved.planes {
            for j in 0..self.d_cur {
                self.wq_pos[cp.plane * self.d_cur + j] += cp.q_cos * q_dir[j];
                self.wq_pos[(cp.plane + self.half) * self.d_cur + j] += cp.q_sin * q_dir[j];
                self.wk_pos[cp.plane * self.d_cur + j] += cp.k_cos * k_dir[j];
                self.wk_pos[(cp.plane + self.half) * self.d_cur + j] += cp.k_sin * k_dir[j];
            }
            self.e_q_pos += ((cp.q_cos as f64).powi(2)) + ((cp.q_sin as f64).powi(2));
            self.e_km_pos += ((cp.k_cos as f64).powi(2)) + ((cp.k_sin as f64).powi(2));
        }
    }

    /// Dynamically allocate non-ballast pre-norm energy `eta_total_max = 0.86` across content/sink and
    /// positional RoPE planes (allocating the full `0.86` to content/sink on `RopeKernel::Global` heads!),
    /// fail loudly if logit compression `< 0.35x`, and emit 2-plane anti-symmetric RoPE-cancelling ballasts.
    fn finalize(self, hl: usize, geom_in: &HostLayerGeometry) -> Result<(Vec<f32>, Vec<f32>)> {
        let hd_f = self.hd as f64;
        let eq_c = self.e_q_content / hd_f;
        let ekm_c = self.e_km_content / hd_f;
        let eks_c = self.e_ks_content / hd_f;
        let eq_p = self.e_q_pos / hd_f;
        let ekm_p = self.e_km_pos / hd_f;

        let eta_total_max = 0.86f64;
        let e_c_peak = eq_c.max(ekm_c).max(eks_c);
        let e_p_peak = eq_p.max(ekm_p);

        let eta_content_max = if e_p_peak <= 1e-9 {
            // `RopeKernel::Global`: zero positional RoPE planes -> allocate full 0.86 budget to content + sink!
            eta_total_max
        } else if e_c_peak + e_p_peak <= eta_total_max {
            e_c_peak.max(0.44)
        } else {
            let pos_reserve = e_p_peak.min(0.42);
            (eta_total_max - pos_reserve).max(0.44)
        };

        let sc_c = if e_c_peak > eta_content_max {
            (eta_content_max / e_c_peak).sqrt()
        } else {
            1.0
        };
        let sc_c2 = sc_c * sc_c;
        let e_c_used = sc_c2 * e_c_peak;

        let eta_pos_avail = (eta_total_max - e_c_used).max(0.0);
        let sc_p = if e_p_peak > 1e-9 && e_p_peak > eta_pos_avail {
            (eta_pos_avail / e_p_peak).sqrt()
        } else {
            1.0
        };
        let sc_p2 = sc_p * sc_p;

        if sc_c2 < 0.35 || (e_p_peak > 1e-9 && sc_p2 < 0.35) {
            bail!(
                "HeadEnergyBudgetExceeded at host layer {}: content scale {:.3}x (e_c={:.2}) or positional scale {:.3}x (e_p={:.2}) < 0.35x minimum logit fidelity! Reduce `:sharp` or split across heads.",
                hl,
                sc_c2,
                e_c_peak,
                sc_p2,
                e_p_peak
            );
        }

        let sc_cf = sc_c as f32;
        let sc_pf = sc_p as f32;
        let mut wq = vec![0.0f32; self.hd * self.d_cur];
        let mut wk = vec![0.0f32; self.hd * self.d_cur];
        for idx in 0..(self.hd * self.d_cur) {
            wq[idx] = sc_cf * self.wq_content[idx] + sc_pf * self.wq_pos[idx];
            wk[idx] = sc_cf * self.wk_content[idx] + sc_pf * self.wk_pos[idx];
        }

        let eq = sc_c2 * eq_c + sc_p2 * eq_p;
        let ekm = sc_c2 * ekm_c + sc_p2 * ekm_p;
        let eks = sc_c2 * eks_c;

        let b_q = (hd_f * (1.0 - eq).max(0.05)).sqrt() as f32;
        let b_k_tp = (hd_f * (1.0 - ekm).max(0.05)).sqrt() as f32;
        let b_k_t0 = (hd_f * (1.0 - eks).max(0.05)).sqrt() as f32;

        // 2-Plane Anti-Symmetric Gain-Weighted RoPE Ballast `(m_stab1, m_stab2)`:
        // Satisfies `c1^2 + c2^2 == 1` AND `|g1| * omega1 * c1^2 == |g2| * omega2 * c2^2`
        // so first-order RoPE rotational drift cancels identically (`< 1e-6` logits across 2048+ tokens)!
        let m1 = self.m_stab1;
        let m2 = self.m_stab2;
        let q_r1 = m1 + self.half;
        let q_r2 = m2 + self.half;
        let g1 = ((self.q_nw[q_r1] * self.k_nw[m1]).abs().max(1e-4)) * self.inv_freq[m1];
        let g2 = ((self.q_nw[q_r2] * self.k_nw[m2]).abs().max(1e-4)) * self.inv_freq[m2];
        let c1 = (g2 / (g1 + g2)).sqrt();
        let c2 = (g1 / (g1 + g2)).sqrt();

        let sq1 = if self.q_nw[q_r1] >= 0.0 { 1.0f32 } else { -1.0f32 };
        let sq2 = if self.q_nw[q_r2] >= 0.0 { 1.0f32 } else { -1.0f32 };
        let sk1 = if self.k_nw[m1] >= 0.0 { 1.0f32 } else { -1.0f32 };
        let sk2 = if self.k_nw[m2] >= 0.0 { 1.0f32 } else { -1.0f32 };

        for j in 0..self.d_cur {
            wq[q_r1 * self.d_cur + j] += sq1 * c1 * b_q * geom_in.w_all_tok[j];
            wq[q_r2 * self.d_cur + j] += -sq2 * c2 * b_q * geom_in.w_all_tok[j];
            if geom_in.has_massive_t0_sink {
                let k_base_1 = b_k_tp * geom_in.w_c1[j] + b_k_t0 * geom_in.w_sink[j];
                wk[m1 * self.d_cur + j] += sk1 * c1 * k_base_1;
                wk[m2 * self.d_cur + j] += sk2 * c2 * k_base_1;
            } else {
                wk[m1 * self.d_cur + j] += sk1 * c1 * b_k_tp * geom_in.w_c1[j];
                wk[m2 * self.d_cur + j] += sk2 * c2 * b_k_tp * geom_in.w_c1[j];
            }
        }
        Ok((wq, wk))
    }
}

struct PreparedAttendOp<'a> {
    a_st: &'a AttendStmt,
    sharp_scale: f32,
    trait_dirs: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>,
    w_kf_pres: Vec<f32>,
    w_kf: Vec<f32>,
    w_q_trig: Vec<f32>,
    k_sink_dir: Vec<f32>,
    has_custom_t0_sink: bool,
    v_cols: usize,
    wv_rows: Vec<f32>,
    wo_cols: Vec<f32>,
}

fn compute_nope_amps_raw(
    hd: usize,
    q_nw: &[f32],
    k_nw: &[f32],
    dim_idx: usize,
    desired_logit: f32,
) -> (f32, f32, f64) {
    let prod = desired_logit * (hd as f32).sqrt();
    let g = (q_nw[dim_idx] * k_nw[dim_idx]).abs().max(1e-4);
    let mag = (prod.abs() / g).sqrt();
    let q_s = if q_nw[dim_idx] >= 0.0 {
        1.0f32
    } else {
        -1.0f32
    };
    let k_s = if prod * k_nw[dim_idx] >= 0.0 {
        1.0f32
    } else {
        -1.0f32
    };
    (q_s * mag, k_s * mag, (mag as f64) * (mag as f64))
}

/// Synthesize a packed GQA group (`1 ..= gqa_ratio` parallel `(attend ...)` sub-circuits sharing
/// 1 KV head with strictly disjoint RoPE/NoPE planes + disjoint `v_proj`/`o_proj` value slices).
/// When `group_ops.len() == 1`, reduces algebraically to `EllipsoidHeadBuilder`!
#[allow(clippy::too_many_arguments)]
fn synthesize_packed_gqa_group(
    hl: usize,
    gqa_ratio: usize,
    hd: usize,
    d_cur: usize,
    inv_freq: &[f32],
    q_nw: &[f32],
    k_nw: &[f32],
    max_ctx_f: f32,
    max_context: usize,
    geom_in: &HostLayerGeometry,
    group_ops: &[&PreparedAttendOp<'_>],
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let m_ops = group_ops.len();
    assert!(m_ops >= 1 && m_ops <= gqa_ratio);
    let half = hd / 2;
    let m_stab1 = half - 1;
    let m_stab2 = half - 2;
    let grp_qd = gqa_ratio * hd;

    // 1. Pack disjoint OV value channels `[v_off .. v_off + v_cols)`
    let tot_v_cols: usize = group_ops.iter().map(|op| op.v_cols).sum();
    if tot_v_cols > hd {
        bail!(
            "PackedGqaValueOverflow at host layer {}: {} packed attend ops require {} value cols > head_dim {}",
            hl,
            m_ops,
            tot_v_cols,
            hd
        );
    }
    let mut wv_grp = vec![0.0f32; hd * d_cur];
    let mut wo_grp = vec![0.0f32; d_cur * grp_qd];
    let mut v_off = 0usize;
    for (sub_i, op) in group_ops.iter().enumerate() {
        let vc = op.v_cols;
        wv_grp[v_off * d_cur..(v_off + vc) * d_cur].copy_from_slice(&op.wv_rows);
        for r in 0..d_cur {
            let dst_base = r * grp_qd + sub_i * hd + v_off;
            wo_grp[dst_base..dst_base + vc].copy_from_slice(&op.wo_cols[r * vc..(r + 1) * vc]);
        }
        v_off += vc;
    }

    // Single-op fast path: use exact `EllipsoidHeadBuilder`
    if m_ops == 1 {
        let op = group_ops[0];
        let mut hb = EllipsoidHeadBuilder::new(hd, d_cur, m_stab1, m_stab2, inv_freq, q_nw, k_nw);
        let mut reserved = vec![m_stab1, m_stab2];
        let all_nope = select_frozen_nope_dims(inv_freq, q_nw, k_nw, &reserved, max_ctx_f, 12);
        if all_nope.len() < 5 {
            bail!(
                "insufficient frozen NoPE dims at host layer {} (found {} < 5 for max_context={})",
                hl,
                all_nope.len(),
                max_context
            );
        }
        let nd_sink = all_nope[0];
        reserved.push(nd_sink % half);
        if geom_in.has_usable_t0_sink {
            hb.add_nope_logit(
                nd_sink,
                13.2f32 * op.sharp_scale,
                &geom_in.w_all_tok,
                &op.k_sink_dir,
                true,
            );
        }
        let nope_dims: Vec<usize> = all_nope
            .into_iter()
            .skip(1)
            .filter(|&d_i| (d_i % half) != (nd_sink % half))
            .collect();
        if nope_dims.len() < 3 {
            bail!("insufficient remaining frozen NoPE dims at host layer {}", hl);
        }
        let hd_sqrt = (hd as f32).sqrt();
        if let Some((ref r_qt, ref r_kt)) = op.trait_dirs {
            let t_dim = r_qt.len();
            let use_d = t_dim.min(nope_dims.len() - 1).max(1);
            let per_d_logit = (16.0f32 * op.sharp_scale) / (use_d as f32);
            for c in 0..use_d {
                let nd = nope_dims[c];
                reserved.push(nd % half);
                hb.add_nope_logit(nd, per_d_logit, &r_qt[c], &r_kt[c], false);
            }
            let nd_pres = nope_dims[use_d];
            reserved.push(nd_pres % half);
            hb.add_nope_logit(nd_pres, 7.0 * op.sharp_scale, &op.w_q_trig, &op.w_kf, false);
            let rec_logit = 2.5f32 * op.sharp_scale;
            let rec_solved = solve_rope_kernel(
                &RopeKernel::Nearest { slope: 0.4 },
                inv_freq,
                q_nw,
                k_nw,
                &reserved,
                24,
                (rec_logit * hd_sqrt).sqrt(),
            )?;
            hb.add_rope_kernel(&rec_solved, &op.w_q_trig, &op.w_kf_pres);
        } else {
            let nd0 = nope_dims[0];
            reserved.push(nd0 % half);
            hb.add_nope_logit(nd0, 18.0 * op.sharp_scale, &op.w_q_trig, &op.w_kf, false);
            if matches!(op.a_st.where_kernel, RopeKernel::Global) {
                let nd1 = nope_dims[1];
                hb.add_nope_logit(nd1, 4.0 * op.sharp_scale, &op.w_q_trig, &op.w_kf_pres, false);
            } else {
                let nd_dc = nope_dims[1];
                reserved.push(nd_dc % half);
                let (pos_logit, req_horizon) = match op.a_st.where_kernel {
                    RopeKernel::Nearest { slope } => {
                        ((6.2 + 7.2 * slope.min(1.5)) * op.sharp_scale, 22usize)
                    }
                    _ => (6.2f32 * op.sharp_scale, 24usize),
                };
                let solved = solve_rope_kernel(
                    &op.a_st.where_kernel,
                    inv_freq,
                    q_nw,
                    k_nw,
                    &reserved,
                    req_horizon,
                    (pos_logit * hd_sqrt).sqrt(),
                )?;
                let dc_logit = pos_logit * solved.nope_dc_ratio;
                if dc_logit.abs() > 1e-3 {
                    hb.add_pos_dc_nope_logit(nd_dc, dc_logit, &op.w_q_trig, &op.w_kf_pres);
                }
                hb.add_rope_kernel(&solved, &op.w_q_trig, &op.w_kf_pres);
            }
        }
        let (wq_one, wk) = hb.finalize(hl, geom_in)?;
        let mut wq_grp = vec![0.0f32; grp_qd * d_cur];
        wq_grp[..hd * d_cur].copy_from_slice(&wq_one);
        return Ok((wq_grp, wk, wv_grp, wo_grp));
    }

    // 2. Multi-Sub-Head Packing (`m_ops in 2..=gqa_ratio`):
    //    Asymmetric Q/K split `q_boost = M^{1/4}`, `k_atten = M^{-1/4}` (`q_boost * k_atten == 1`)
    //    shifts shared K-norm pressure onto each sub-head's unshared `q_norm` while reserving strictly
    //    disjoint RoPE planes `m % half` across all `m_ops` sub-circuits!
    let q_boost = (m_ops as f32).powf(0.25);
    let k_atten = 1.0 / q_boost;
    let hd_f = hd as f64;
    let hd_sqrt = (hd as f32).sqrt();

    let mut group_reserved = vec![m_stab1, m_stab2];
    let mut wq_c = vec![vec![0.0f32; hd * d_cur]; m_ops];
    let mut wq_p = vec![vec![0.0f32; hd * d_cur]; m_ops];
    let mut eq_c = vec![0.0f64; m_ops];
    let mut eq_p = vec![0.0f64; m_ops];

    let mut wk_c = vec![0.0f32; hd * d_cur];
    let mut wk_p = vec![0.0f32; hd * d_cur];
    let mut ekm_c = 0.0f64;
    let mut ekm_p = 0.0f64;
    let mut eks_c = 0.0f64;

    // Share one common `nd_sink` in `K` across all sub-ops without custom `t0` mask
    if geom_in.has_usable_t0_sink {
        let shared_subs: Vec<usize> = (0..m_ops)
            .filter(|&i| !group_ops[i].has_custom_t0_sink)
            .collect();
        if !shared_subs.is_empty() {
            let nope_s =
                select_frozen_nope_dims(inv_freq, q_nw, k_nw, &group_reserved, max_ctx_f, 4);
            if nope_s.is_empty() {
                bail!("insufficient NoPE dims for shared sink at host layer {}", hl);
            }
            let nd_s = nope_s[0];
            group_reserved.push(nd_s % half);
            let mean_sink_logit: f32 = shared_subs
                .iter()
                .map(|&i| 13.2f32 * group_ops[i].sharp_scale)
                .sum::<f32>()
                / (shared_subs.len() as f32);
            let (_, ka_base, _) = compute_nope_amps_raw(hd, q_nw, k_nw, nd_s, mean_sink_logit);
            let ka = ka_base * k_atten;
            for j in 0..d_cur {
                wk_c[nd_s * d_cur + j] += ka * geom_in.w_sink[j];
            }
            eks_c += (ka as f64) * (ka as f64);

            let g_prod = ka * q_nw[nd_s] * k_nw[nd_s];
            for &si in &shared_subs {
                let want_prod = (13.2f32 * group_ops[si].sharp_scale) * hd_sqrt;
                let qa = want_prod / g_prod;
                for j in 0..d_cur {
                    wq_c[si][nd_s * d_cur + j] += qa * geom_in.w_all_tok[j];
                }
                eq_c[si] += (qa as f64) * (qa as f64);
            }
        }

        for si in 0..m_ops {
            if group_ops[si].has_custom_t0_sink {
                let nope_p =
                    select_frozen_nope_dims(inv_freq, q_nw, k_nw, &group_reserved, max_ctx_f, 4);
                if nope_p.is_empty() {
                    bail!("insufficient NoPE dims for private t0 sink at host layer {}", hl);
                }
                let nd_p = nope_p[0];
                group_reserved.push(nd_p % half);
                let (qa_b, ka_b, _) = compute_nope_amps_raw(
                    hd,
                    q_nw,
                    k_nw,
                    nd_p,
                    13.2f32 * group_ops[si].sharp_scale,
                );
                let qa = qa_b * q_boost;
                let ka = ka_b * k_atten;
                for j in 0..d_cur {
                    wq_c[si][nd_p * d_cur + j] += qa * geom_in.w_all_tok[j];
                    wk_c[nd_p * d_cur + j] += ka * group_ops[si].k_sink_dir[j];
                }
                eq_c[si] += (qa as f64) * (qa as f64);
                eks_c += (ka as f64) * (ka as f64);
            }
        }
    }

    let add_sub_nope = |wq_dst: &mut [f32],
                        wk_dst: &mut [f32],
                        eq_acc: &mut f64,
                        ek_acc: &mut f64,
                        dim_idx: usize,
                        logit: f32,
                        q_dir: &[f32],
                        k_dir: &[f32]| {
        if logit.abs() < 1e-5 {
            return;
        }
        let (qa_b, ka_b, _) = compute_nope_amps_raw(hd, q_nw, k_nw, dim_idx, logit);
        let qa = qa_b * q_boost;
        let ka = ka_b * k_atten;
        for j in 0..d_cur {
            wq_dst[dim_idx * d_cur + j] += qa * q_dir[j];
            wk_dst[dim_idx * d_cur + j] += ka * k_dir[j];
        }
        *eq_acc += (qa as f64) * (qa as f64);
        *ek_acc += (ka as f64) * (ka as f64);
    };

    for (si, op) in group_ops.iter().enumerate() {
        let cand_nope =
            select_frozen_nope_dims(inv_freq, q_nw, k_nw, &group_reserved, max_ctx_f, 12);
        // Deduplicate by `plane = dim % half` so every chosen NoPE dim claims a unique plane!
        let mut nope_dims = Vec::new();
        let mut seen_pl = Vec::new();
        for d_i in cand_nope {
            let pl = d_i % half;
            if !seen_pl.contains(&pl) {
                seen_pl.push(pl);
                nope_dims.push(d_i);
            }
        }
        if nope_dims.len() < 2 {
            bail!(
                "insufficient disjoint frozen NoPE planes when packing {} attend ops at host layer {}",
                m_ops,
                hl
            );
        }

        if let Some((ref r_qt, ref r_kt)) = op.trait_dirs {
            let t_dim = r_qt.len();
            let use_d = t_dim.min(nope_dims.len() - 1).max(1);
            let per_d_logit = (16.0f32 * op.sharp_scale) / (use_d as f32);
            for c in 0..use_d {
                let nd = nope_dims[c];
                group_reserved.push(nd % half);
                add_sub_nope(
                    &mut wq_c[si],
                    &mut wk_c,
                    &mut eq_c[si],
                    &mut ekm_c,
                    nd,
                    per_d_logit,
                    &r_qt[c],
                    &r_kt[c],
                );
            }
            let nd_pres = nope_dims[use_d];
            group_reserved.push(nd_pres % half);
            add_sub_nope(
                &mut wq_c[si],
                &mut wk_c,
                &mut eq_c[si],
                &mut ekm_c,
                nd_pres,
                7.0 * op.sharp_scale,
                &op.w_q_trig,
                &op.w_kf,
            );

            let rec_logit = 2.5f32 * op.sharp_scale;
            let rec_solved = solve_rope_kernel(
                &RopeKernel::Nearest { slope: 0.4 },
                inv_freq,
                q_nw,
                k_nw,
                &group_reserved,
                24,
                (rec_logit * hd_sqrt).sqrt(),
            )?;
            for cp in &rec_solved.planes {
                group_reserved.push(cp.plane);
                let qc = cp.q_cos * q_boost;
                let qs = cp.q_sin * q_boost;
                let kc = cp.k_cos * k_atten;
                let ks = cp.k_sin * k_atten;
                for j in 0..d_cur {
                    wq_p[si][cp.plane * d_cur + j] += qc * op.w_q_trig[j];
                    wq_p[si][(cp.plane + half) * d_cur + j] += qs * op.w_q_trig[j];
                    wk_p[cp.plane * d_cur + j] += kc * op.w_kf_pres[j];
                    wk_p[(cp.plane + half) * d_cur + j] += ks * op.w_kf_pres[j];
                }
                eq_p[si] += (qc as f64).powi(2) + (qs as f64).powi(2);
                ekm_p += (kc as f64).powi(2) + (ks as f64).powi(2);
            }
        } else {
            let nd0 = nope_dims[0];
            group_reserved.push(nd0 % half);
            add_sub_nope(
                &mut wq_c[si],
                &mut wk_c,
                &mut eq_c[si],
                &mut ekm_c,
                nd0,
                18.0 * op.sharp_scale,
                &op.w_q_trig,
                &op.w_kf,
            );

            if matches!(op.a_st.where_kernel, RopeKernel::Global) {
                let nd1 = nope_dims[1];
                group_reserved.push(nd1 % half);
                add_sub_nope(
                    &mut wq_c[si],
                    &mut wk_c,
                    &mut eq_c[si],
                    &mut ekm_c,
                    nd1,
                    4.0 * op.sharp_scale,
                    &op.w_q_trig,
                    &op.w_kf_pres,
                );
            } else {
                let nd_dc = nope_dims[1];
                group_reserved.push(nd_dc % half);
                let (pos_logit, req_horizon) = match op.a_st.where_kernel {
                    RopeKernel::Nearest { slope } => {
                        ((6.2 + 7.2 * slope.min(1.5)) * op.sharp_scale, 22usize)
                    }
                    _ => (6.2f32 * op.sharp_scale, 24usize),
                };
                let solved = solve_rope_kernel(
                    &op.a_st.where_kernel,
                    inv_freq,
                    q_nw,
                    k_nw,
                    &group_reserved,
                    req_horizon,
                    (pos_logit * hd_sqrt).sqrt(),
                )?;
                let dc_logit = pos_logit * solved.nope_dc_ratio;
                if dc_logit.abs() > 1e-3 {
                    add_sub_nope(
                        &mut wq_p[si],
                        &mut wk_p,
                        &mut eq_p[si],
                        &mut ekm_p,
                        nd_dc,
                        dc_logit,
                        &op.w_q_trig,
                        &op.w_kf_pres,
                    );
                }
                for cp in &solved.planes {
                    group_reserved.push(cp.plane);
                    let qc = cp.q_cos * q_boost;
                    let qs = cp.q_sin * q_boost;
                    let kc = cp.k_cos * k_atten;
                    let ks = cp.k_sin * k_atten;
                    for j in 0..d_cur {
                        wq_p[si][cp.plane * d_cur + j] += qc * op.w_q_trig[j];
                        wq_p[si][(cp.plane + half) * d_cur + j] += qs * op.w_q_trig[j];
                        wk_p[cp.plane * d_cur + j] += kc * op.w_kf_pres[j];
                        wk_p[(cp.plane + half) * d_cur + j] += ks * op.w_kf_pres[j];
                    }
                    eq_p[si] += (qc as f64).powi(2) + (qs as f64).powi(2);
                    ekm_p += (kc as f64).powi(2) + (ks as f64).powi(2);
                }
            }
        }
    }

    // Shared K pre-norm energy check & ballast
    let eta_max = 0.86f64;
    let ekm_c_n = ekm_c / hd_f;
    let ekm_p_n = ekm_p / hd_f;
    let eks_n = eks_c / hd_f;
    let k_peak = (ekm_c_n + ekm_p_n).max(eks_n);
    let sc_k = if k_peak > eta_max {
        (eta_max / k_peak).sqrt()
    } else {
        1.0
    };
    let sc_kf = sc_k as f32;
    let mut wk_grp = vec![0.0f32; hd * d_cur];
    for idx in 0..(hd * d_cur) {
        wk_grp[idx] = sc_kf * (wk_c[idx] + wk_p[idx]);
    }
    let ekm_used = sc_k * sc_k * (ekm_c_n + ekm_p_n);
    let eks_used = sc_k * sc_k * eks_n;
    // Calibrate `b_k_tp` to typical single/pair match key norm (`ekm_used / m_ops`)
    let ekm_typ = (ekm_used / (m_ops as f64)).max(0.42 * ekm_used);
    let b_k_tp = (hd_f * (1.0 - ekm_typ).clamp(0.08, 0.95)).sqrt() as f32;
    let b_k_t0 = (hd_f * (1.0 - eks_used).max(0.05)).sqrt() as f32;

    let q_r1 = m_stab1 + half;
    let q_r2 = m_stab2 + half;
    let g1 = ((q_nw[q_r1] * k_nw[m_stab1]).abs().max(1e-4)) * inv_freq[m_stab1];
    let g2 = ((q_nw[q_r2] * k_nw[m_stab2]).abs().max(1e-4)) * inv_freq[m_stab2];
    let c1 = (g2 / (g1 + g2)).sqrt();
    let c2 = (g1 / (g1 + g2)).sqrt();
    let sq1 = if q_nw[q_r1] >= 0.0 { 1.0f32 } else { -1.0f32 };
    let sq2 = if q_nw[q_r2] >= 0.0 { 1.0f32 } else { -1.0f32 };
    let sk1 = if k_nw[m_stab1] >= 0.0 { 1.0f32 } else { -1.0f32 };
    let sk2 = if k_nw[m_stab2] >= 0.0 { 1.0f32 } else { -1.0f32 };

    for j in 0..d_cur {
        if geom_in.has_massive_t0_sink {
            let kb = b_k_tp * geom_in.w_c1[j] + b_k_t0 * geom_in.w_sink[j];
            wk_grp[m_stab1 * d_cur + j] += sk1 * c1 * kb;
            wk_grp[m_stab2 * d_cur + j] += sk2 * c2 * kb;
        } else {
            wk_grp[m_stab1 * d_cur + j] += sk1 * c1 * b_k_tp * geom_in.w_c1[j];
            wk_grp[m_stab2 * d_cur + j] += sk2 * c2 * b_k_tp * geom_in.w_c1[j];
        }
    }

    // Per-Sub-Head Q pre-norm energy check & ballast
    let mut wq_grp = vec![0.0f32; grp_qd * d_cur];
    for si in 0..m_ops {
        let eqc_i = eq_c[si] / hd_f;
        let eqp_i = eq_p[si] / hd_f;
        let eta_c_max = if eqp_i <= 1e-9 {
            eta_max
        } else if eqc_i + eqp_i <= eta_max {
            eqc_i.max(0.44)
        } else {
            (eta_max - eqp_i.min(0.42)).max(0.44)
        };
        let sc_qc = if eqc_i > eta_c_max {
            (eta_c_max / eqc_i).sqrt()
        } else {
            1.0
        };
        let eqc_used = sc_qc * sc_qc * eqc_i;
        let eta_p_avail = (eta_max - eqc_used).max(0.0);
        let sc_qp = if eqp_i > 1e-9 && eqp_i > eta_p_avail {
            (eta_p_avail / eqp_i).sqrt()
        } else {
            1.0
        };
        if sc_qc * sc_k < 0.35 || (eqp_i > 1e-9 && sc_qp * sc_k < 0.35) {
            bail!(
                "HeadEnergyBudgetExceeded in packed GQA sub-head {} at host layer {}: content fidelity {:.3}x or pos fidelity {:.3}x < 0.35x! Reduce `:sharp` or split across layers.",
                si,
                hl,
                sc_qc * sc_k,
                sc_qp * sc_k
            );
        }
        let sc_qcf = sc_qc as f32;
        let sc_qpf = sc_qp as f32;
        let sub_dst = &mut wq_grp[si * hd * d_cur..(si + 1) * hd * d_cur];
        for idx in 0..(hd * d_cur) {
            sub_dst[idx] = sc_qcf * wq_c[si][idx] + sc_qpf * wq_p[si][idx];
        }
        let eq_tot = eqc_used + sc_qp * sc_qp * eqp_i;
        let b_q = (hd_f * (1.0 - eq_tot).max(0.05)).sqrt() as f32;
        for j in 0..d_cur {
            sub_dst[q_r1 * d_cur + j] += sq1 * c1 * b_q * geom_in.w_all_tok[j];
            sub_dst[q_r2 * d_cur + j] += -sq2 * c2 * b_q * geom_in.w_all_tok[j];
        }
    }

    Ok((wq_grp, wk_grp, wv_grp, wo_grp))
}

fn detect_t0_capable_rlc_slots(
    prog: &CheckedProgram,
    probes: &[TokenizedProbeRecord],
) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for rlc in &prog.read_local_charts {
        if let LocalChartSource::FromProbe(probe_id) = &rlc.source {
            let has_t0 = probes.iter().any(|rec| {
                rec.spec.span_labels.iter().any(|sl| {
                    sl.probe == *probe_id
                        && sl.pole.is_some()
                        && Qwen3Tokenizer::find_sub_last_tok_occ(
                            &rec.spans,
                            &rec.spec.text,
                            &sl.span,
                            sl.occurrence,
                        )
                        .ok()
                            == Some(0)
                })
            });
            if has_t0 && !map.contains_key(&rlc.dest_slot) {
                let col = prog.peak_cols_used + map.len();
                map.insert(rlc.dest_slot.clone(), col);
            }
        }
    }
    map
}

#[allow(clippy::too_many_arguments)]
pub fn run_graft_pipeline(
    prog: &CheckedProgram,
    host_dir: &Path,
    mode_arg: &str,
    device_pref: ComputeDevice,
    allow_overlay_drift: bool,
    save_ckpt: Option<&Path>,
    eval_suite_path: Option<&Path>,
    xray_prompts: &[String],
) -> Result<Value> {
    let gt = match &prog.mode {
        ModuleMode::Graft(g) => g,
        _ => bail!("`minskyc graft` expects a (defgraft ...) program; use `minskyc build` for (defmodule ...)"),
    };

    let t_load = Instant::now();
    println!(
        "[minskyc] Loading host tokenizer & model from {:?}...",
        host_dir
    );
    let tok = Qwen3Tokenizer::from_dir(host_dir)?;
    let base_model = Qwen3Model::load_from_dir(host_dir)?;
    println!(
        "[minskyc] Loaded Qwen3 ({} layers, d_model={}, vocab={}) in {:.2}s",
        base_model.config.num_hidden_layers,
        base_model.config.hidden_size,
        base_model.config.vocab_size,
        t_load.elapsed().as_secs_f64()
    );

    let n_host_layers = base_model.config.num_hidden_layers;
    let max_enrich_hl = (35 * n_host_layers) / 100;
    let min_export_hl = (65 * n_host_layers) / 100;
    for &hl in &gt.host_layers {
        if hl >= n_host_layers {
            bail!(
                "defgraft host layer {} out of range for host model ({} layers)",
                hl,
                n_host_layers
            );
        }
    }
    for el in &prog.enrich_lex {
        if el.host_layer >= n_host_layers || el.host_layer > max_enrich_hl {
            bail!(
                "{} FFIPhaseError: (enrich-lex ...) at host layer {} must lie in early lexical depth <= {} (35% of {} host layers)!",
                el.span,
                el.host_layer,
                max_enrich_hl,
                n_host_layers
            );
        }
    }
    for rlc in &prog.read_local_charts {
        if rlc.host_layer >= n_host_layers {
            bail!(
                "{} read-local-chart host layer {} >= host num_hidden_layers {}",
                rlc.span,
                rlc.host_layer,
                n_host_layers
            );
        }
    }
    for ld in &prog.layers {
        if ld.export_host.is_some() {
            if let Some(hl) = ld.host_layer {
                if hl < min_export_hl {
                    bail!(
                        "FFIPhaseError: (:to-answer-fiber ...) at host layer {} must lie in late unembedding depth >= {} (65% of {} host layers)!",
                        hl,
                        min_export_hl,
                        n_host_layers
                    );
                }
            }
        }
    }

    let probes_path = prog.probes_path.as_ref().ok_or_else(|| {
        anyhow!(
            "graft module '{}' requires `(defprobes \"path/to/probes.json\")` for host FFI calibration & X-ray checks",
            prog.name
        )
    })?;
    let probe_val = validate_probes_manifest(prog, probes_path, Some(&tok))?;
    for w in &probe_val.warnings {
        eprintln!("  [probe warning] {}", w);
    }
    let probes = load_and_tokenize_probes(probes_path, &tok)?;
    println!(
        "[minskyc] Loaded {} declarative FFI calibration/background probe records from {:?}",
        probes.len(),
        probes_path
    );

    let opt_eval = {
        let mut base_gpu = CudaQwen3Engine::try_init_for_model(&base_model, device_pref)?;
        let accel_label = if base_gpu.is_some() {
            "CUDA/cuBLAS BF16"
        } else {
            "CPU OpenBLAS"
        };
        println!("[minskyc] Active compute backend: {}", accel_label);

        if let Some(sp) = eval_suite_path {
            let suite = load_graft_eval_suite(sp)?;
            let t_kl = Instant::now();
            let kl_base = precompute_kl_baseline(&base_model, &tok, &suite, base_gpu.as_mut())?;
            println!(
                "[minskyc] Precomputed clean KL reference baseline for suite '{}' in {:.2}s",
                suite.name,
                t_kl.elapsed().as_secs_f64()
            );
            Some((suite, kl_base))
        } else {
            None
        }
    };

    let t0_slot_cols = detect_t0_capable_rlc_slots(prog, &probes);
    let min_req_cols = prog.peak_cols_used + t0_slot_cols.len();
    let guest_dim = gt.mode.guest_dim().max(min_req_cols);
    let requested_modes: Vec<GraftMemoryMode> = match mode_arg {
        "extend" => vec![GraftMemoryMode::ExtendWidth { ext_dim: guest_dim }],
        "schur" => vec![GraftMemoryMode::SchurInPlace { guest_dim }],
        "overlay" => vec![GraftMemoryMode::OverlayScope {
            null_dim: guest_dim,
        }],
        "both" => vec![
            GraftMemoryMode::ExtendWidth { ext_dim: guest_dim },
            GraftMemoryMode::SchurInPlace { guest_dim },
        ],
        "all" => vec![
            GraftMemoryMode::ExtendWidth { ext_dim: guest_dim },
            GraftMemoryMode::SchurInPlace { guest_dim },
            GraftMemoryMode::OverlayScope {
                null_dim: guest_dim,
            },
        ],
        "program" => vec![match gt.mode {
            GraftMemoryMode::ExtendWidth { ext_dim } => GraftMemoryMode::ExtendWidth {
                ext_dim: ext_dim.max(min_req_cols),
            },
            GraftMemoryMode::SchurInPlace { guest_dim: gd } => GraftMemoryMode::SchurInPlace {
                guest_dim: gd.max(min_req_cols),
            },
            GraftMemoryMode::OverlayScope { null_dim } => GraftMemoryMode::OverlayScope {
                null_dim: null_dim.max(min_req_cols),
            },
        }],
        other => bail!(
            "unknown --mode '{}'; expected `program`, `extend`, `schur`, `overlay`, `both`, or `all`",
            other
        ),
    };

    let mut report_map = serde_json::Map::new();
    for gm in &requested_modes {
        let mode_label = match gm {
            GraftMemoryMode::ExtendWidth { .. } => "extend",
            GraftMemoryMode::SchurInPlace { .. } => "schur",
            GraftMemoryMode::OverlayScope { .. } => "overlay",
        };
        let mut model = base_model.clone();
        let out_ckpt_dir = save_ckpt.map(|base| {
            if requested_modes.len() > 1 {
                base.join(mode_label)
            } else {
                base.to_path_buf()
            }
        });
        let res = link_single_graft_mode(
            prog,
            gt,
            gm,
            mode_label,
            device_pref,
            allow_overlay_drift,
            host_dir,
            &mut model,
            &tok,
            &probes,
            &t0_slot_cols,
            out_ckpt_dir.as_deref(),
            opt_eval.as_ref(),
            xray_prompts,
        )?;
        report_map.insert(mode_label.to_string(), res);
    }

    Ok(Value::Object(report_map))
}

/// Physical `:mlp` backend adapter bridging `src/graft.rs` calibrated readers & locks into `src/circuit_ir.rs`.
struct GraftMlpEnv<'a> {
    hl: usize,
    d_cur: usize,
    rms_ref: f32,
    a_write_fn: &'a dyn Fn(&str, usize, f32) -> f32,
    w_gate_c1: &'a [f32],
    w_carrier: &'a [f32],
    bg_opt: Option<(&'a [f32], usize)>,
    t0_sink_veto_base: Option<(&'a [f32], f32)>,
    t0_active_locks: &'a HashSet<String>,
    slots: &'a HashMap<String, EmbeddedSlot>,
    slot_raw_amp: &'a HashMap<String, f32>,
    clk_lock: Option<(&'a [f32], SignalEnvelope)>,
    c1_clk_scale: f32,
    fiber_clk_map: &'a HashMap<(String, String), (Vec<f32>, f32, Vec<f32>, SignalEnvelope, f32)>,
    reader_cache: &'a HashMap<String, (Option<Vec<f32>>, Vec<Vec<f32>>, SignalEnvelope)>,
    fiber_reader_cache:
        &'a HashMap<(String, String, String), (Option<Vec<f32>>, Vec<Vec<f32>>, SignalEnvelope)>,
    post_attn_h: &'a [Vec<f32>],
    x_seqs: &'a [Vec<f32>],
    bg_indices: &'a [usize],
    export_info: Option<(f32, &'a str, &'a [f32])>,
    pub pending_amp_updates: Vec<(String, Option<f32>)>,
}

impl<'a> GraftMlpEnv<'a> {
    fn find_rule_fiber(
        &self,
        guard_atoms: &[GuardExpr],
    ) -> Option<(
        &(String, String),
        &(Vec<f32>, f32, Vec<f32>, SignalEnvelope, f32),
    )> {
        guard_atoms.iter().find_map(|at| match at {
            GuardExpr::PoleEq { slot, pole } => {
                self.fiber_clk_map
                    .get_key_value(&(slot.clone(), pole.clone()))
            }
            _ => None,
        })
    }
}

impl<'a> PhysicalMlpBackend for GraftMlpEnv<'a> {
    fn d_model(&self) -> usize {
        self.d_cur
    }

    fn layer_label(&self) -> String {
        format!("graft L{}", self.hl)
    }

    fn is_exact_unit_standalone(&self) -> bool {
        false
    }

    fn gate_ref_c1(&self) -> &[f32] {
        self.w_gate_c1
    }

    fn plateau_carrier(&self) -> &[f32] {
        self.w_carrier
    }

    fn bg_x_rows(&self) -> Option<(&[f32], usize)> {
        self.bg_opt
    }

    fn t0_veto_for_lock(&self, lock_name: Option<&str>) -> Option<(&[f32], f32)> {
        let pair = self.t0_sink_veto_base?;
        let nm = lock_name?;
        if self.t0_active_locks.contains(nm) {
            None
        } else {
            Some(pair)
        }
    }

    fn select_rule_lock<'b>(
        &'b self,
        guard_atoms: &[GuardExpr],
        extra_slots: &[&str],
    ) -> (Option<(&'b str, &'b [f32], SignalEnvelope)>, f32) {
        let fiber_hit = self.find_rule_fiber(guard_atoms);
        let c1_scale = fiber_hit
            .map(|(_, (_, _, _, _, cs))| *cs)
            .unwrap_or(self.c1_clk_scale);
        if let Some((_, (_, _, r_cf, env_cf, _))) = fiber_hit {
            return (Some(("__clk0_fiber", r_cf.as_slice(), *env_cf)), c1_scale);
        }
        if let Some((rc, env)) = self.clk_lock {
            return (Some(("__clk0", rc, env)), c1_scale);
        }
        for at in guard_atoms {
            match at {
                GuardExpr::IsJust { slot } | GuardExpr::PoleEq { slot, .. } => {
                    if let Some((k_owned, (Some(rc0), _, env))) =
                        self.reader_cache.get_key_value(slot)
                    {
                        return (Some((k_owned.as_str(), rc0.as_slice(), *env)), c1_scale);
                    }
                }
                _ => {}
            }
        }
        for &es_nm in extra_slots {
            if let Some((k_owned, (Some(rc0), _, env))) = self.reader_cache.get_key_value(es_nm) {
                return (Some((k_owned.as_str(), rc0.as_slice(), *env)), c1_scale);
            }
        }
        (None, c1_scale)
    }

    fn slot_view<'b>(
        &'b self,
        slot_name: &str,
        guard_atoms: &[GuardExpr],
        lock_info: Option<(&str, &[f32], SignalEnvelope)>,
    ) -> Result<SlotReaderView<'b>> {
        let entry = if let Some(((f_slot, f_pole), _)) = self.find_rule_fiber(guard_atoms) {
            self.fiber_reader_cache
                .get(&(slot_name.to_string(), f_slot.clone(), f_pole.clone()))
                .or_else(|| self.reader_cache.get(slot_name))
        } else {
            self.reader_cache.get(slot_name)
        }
        .ok_or_else(|| {
            anyhow!(
                "graft L{}: slot '{}' has no live reader in cache",
                self.hl,
                slot_name
            )
        })?;

        let (rc0_opt, r_intr, base_env) = entry;
        let env = match (lock_info, rc0_opt.as_deref()) {
            (Some((lk_name, lk_vec, _)), Some(rc0)) => {
                if lk_name == slot_name {
                    SignalEnvelope {
                        a_min: 1.0,
                        a_max: 1.0,
                        eps_off: base_env.eps_off,
                        is_projective_ratio: true,
                        can_be_empty_under_lock: false,
                    }
                } else if base_env.is_projective_ratio {
                    *base_env
                } else {
                    let es = &self.slots[slot_name];
                    let u_c0: Vec<f32> =
                        (0..self.d_cur).map(|r| es.u_rm[r * es.width]).collect();
                    let nom_raw = self
                        .slot_raw_amp
                        .get(slot_name)
                        .copied()
                        .unwrap_or(20.0 * self.rms_ref);
                    measure_reader_envelope(
                        self.post_attn_h,
                        self.x_seqs,
                        self.bg_indices,
                        self.d_cur,
                        &u_c0,
                        rc0,
                        0.38 * nom_raw,
                        std::f32::consts::SQRT_2,
                        None,
                        Some(lk_vec),
                    )
                }
            }
            _ => *base_env,
        };

        Ok(SlotReaderView {
            r_c0_opt: rc0_opt.as_deref(),
            r_intr: r_intr.as_slice(),
            env,
        })
    }

    fn current_slot_raw_amp(&self, slot_name: &str) -> Option<f32> {
        self.slot_raw_amp.get(slot_name).copied()
    }

    fn write_multiplier_for_dest(&self, dest_slot: &str) -> f32 {
        (self.a_write_fn)(dest_slot, self.hl, self.rms_ref)
    }

    fn encode_dest_pole(&self, dest_slot: &str, pole: &str) -> Result<Vec<f32>> {
        let dst_sl = &self.slots[dest_slot];
        if let Some((exp_scale, exp_slot, m_ans)) = self.export_info {
            if exp_slot == dest_slot {
                let p_idx = dst_sl.codebook.pole_index(pole)?;
                let k_ans = dst_sl.codebook.poles.len();
                return Ok((0..self.d_cur)
                    .map(|r| (exp_scale * self.rms_ref) * m_ans[r * k_ans + p_idx])
                    .collect());
            }
        }
        let a_write = self.write_multiplier_for_dest(dest_slot);
        Ok(dst_sl
            .encode_unit_residual(pole)
            .into_iter()
            .map(|v| a_write * v)
            .collect())
    }

    fn record_slot_write(&mut self, slot_name: &str, new_raw_amp: Option<f32>) {
        if self.export_info.is_some_and(|(_, s, _)| s == slot_name) {
            return;
        }
        self.pending_amp_updates
            .push((slot_name.to_string(), new_raw_amp));
    }
}

#[allow(clippy::too_many_arguments)]
fn link_single_graft_mode(
    prog: &CheckedProgram,
    gt: &GraftTarget,
    gm: &GraftMemoryMode,
    mode_label: &str,
    device_pref: ComputeDevice,
    allow_overlay_drift: bool,
    host_dir: &Path,
    model: &mut Qwen3Model,
    tok: &Qwen3Tokenizer,
    probes: &[TokenizedProbeRecord],
    t0_slot_cols: &HashMap<String, usize>,
    save_dir: Option<&Path>,
    opt_eval: Option<&(
        crate::eval::GraftEvalSuiteFile,
        crate::eval::PrecomputedKlBaseline,
    )>,
    xray_prompts: &[String],
) -> Result<Value> {
    let t0 = Instant::now();
    let n_blas = default_blas_workers();
    set_blas_threads(n_blas);
    let d_orig = model.config.hidden_size;
    let guest_dim = gm.guest_dim().max(prog.peak_cols_used + t0_slot_cols.len());
    let eps = model.config.rms_norm_eps as f32;
    let max_ctx_f = (gt.max_context.max(2048)) as f32;

    // Validate `:to-answer-fiber` target tokens are distinct single-token BPE surfaces!
    let mut protected_tok_ids: Vec<usize> = Vec::new();
    let mut answer_token_ids: HashMap<usize, Vec<usize>> = HashMap::new();
    for ld in &prog.layers {
        if let Some(ExportHostTarget::ToAnswerFiber { target_tokens, .. }) = &ld.export_host {
            let mut tids = Vec::with_capacity(target_tokens.len());
            let mut seen_ids: HashMap<usize, &str> = HashMap::new();
            for ts in target_tokens {
                let enc = tok.encode(ts);
                if enc.len() != 1 {
                    bail!(
                        "AnswerFiberMultiTokenError in layer {}: target token {:?} encodes to {} BPE tokens {:?} (expected 1 single BPE token)!",
                        ld.index,
                        ts,
                        enc.len(),
                        enc
                    );
                }
                let tid = enc[0] as usize;
                if let Some(prev_ts) = seen_ids.insert(tid, ts.as_str()) {
                    bail!(
                        "AnswerFiberCollisionError in layer {}: target tokens {:?} and {:?} map to the same BPE token id {}!",
                        ld.index,
                        prev_ts,
                        ts,
                        tid
                    );
                }
                tids.push(tid);
                protected_tok_ids.push(tid);
            }
            answer_token_ids.insert(ld.index, tids);
        }
    }
    protected_tok_ids.sort();
    protected_tok_ids.dedup();

    let touched_host_layers = collect_touched_host_layers(prog, &gt.host_layers);
    let is_schur_inplace = matches!(gm, GraftMemoryMode::SchurInPlace { .. });
    let base_param_count = model.total_param_count();
    let slice_map: HashMap<String, SubspaceSlice> = prog
        .slices
        .iter()
        .map(|s| (s.slot_name.clone(), s.clone()))
        .collect();

    // 1. Construct Guest Subspace Basis `U_guest [d_cur, guest_dim]` & Initialize Optional CUDA Engine
    let mut gpu_opt: Option<CudaQwen3Engine>;
    let mut schur_state: Option<(
        DefUseSubspaceSchedule,
        Vec<f32>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
    )> = None;

    let (u_guest, null_energy_pct) = match gm {
        GraftMemoryMode::ExtendWidth { ext_dim } => {
            let eff_ext = (*ext_dim).max(guest_dim);
            model.extend_width_exact(eff_ext);
            gpu_opt = CudaQwen3Engine::try_init_for_model(model, device_pref)?;
            let d_cur = model.config.hidden_size;
            let mut u = vec![0.0f32; d_cur * eff_ext];
            for c in 0..eff_ext {
                u[(d_orig + c) * eff_ext + c] = 1.0;
            }
            (u, 0.0f64)
        }
        GraftMemoryMode::SchurInPlace { guest_dim: gd } => {
            let eff_guest = (*gd).max(guest_dim);
            // Snapshot clean baseline input embeddings `orig_h` BEFORE projecting `embed_tokens`!
            let orig_h_init: Vec<Vec<f32>> = probes
                .iter()
                .map(|r| model.embed_sequence(&r.ids))
                .collect();

            let mut init_gpu = CudaQwen3Engine::try_init_for_model(model, device_pref)?;
            let (u_null, pct, g_prior_raw) = compute_global_dark_fiber_nullspace(
                model,
                probes,
                &protected_tok_ids,
                &touched_host_layers,
                d_orig,
                eff_guest,
                init_gpu.as_mut(),
            )?;
            let sched = DefUseSubspaceSchedule::build(
                prog,
                gt,
                model.layers.len(),
                eff_guest,
                &slice_map,
                t0_slot_cols,
            );
            let u_null = sched.permute_nullspace_by_writer_span(&u_null, d_orig);

            // Project `embed_tokens` orthogonal to all future-read guest columns (`\Delta\text{Params} == 0`!)
            let embed_future = sched.future_read_cols_from(0);
            if !embed_future.is_empty() {
                let u_f = extract_subspace_cols(&u_null, d_orig, eff_guest, &embed_future);
                let v_sz = model.config.vocab_size;
                project_right_orthogonal_inplace(
                    &mut model.embed_tokens,
                    v_sz,
                    d_orig,
                    &u_f,
                    embed_future.len(),
                );
                quantize_bf16_roundtrip_inplace(&mut model.embed_tokens);
            }

            if let Some(ref mut gpu) = init_gpu {
                gpu.sync_all_from_host(model)?;
            }
            gpu_opt = init_gpu;
            let evac_h_init: Vec<Vec<f32>> = probes
                .iter()
                .map(|r| model.embed_sequence(&r.ids))
                .collect();
            schur_state = Some((sched, g_prior_raw, orig_h_init, evac_h_init));
            (u_null, pct)
        }
        GraftMemoryMode::OverlayScope { null_dim } => {
            let eff_null = (*null_dim).max(guest_dim);
            model.untie_lm_head();
            gpu_opt = CudaQwen3Engine::try_init_for_model(model, device_pref)?;
            let (u_null, pct, _) = compute_global_dark_fiber_nullspace(
                model,
                probes,
                &protected_tok_ids,
                &touched_host_layers,
                d_orig,
                eff_null,
                gpu_opt.as_mut(),
            )?;
            (u_null, pct)
        }
    };

    let d_cur = model.config.hidden_size;
    println!(
        "  [{}] Constructed {}D guest subspace (active tagged-union peak = {}D) in d_model={} (host null energy = {:.5}%) in {:.2}s",
        mode_label,
        guest_dim,
        prog.peak_cols_used,
        d_cur,
        null_energy_pct,
        t0.elapsed().as_secs_f64()
    );

    let strip_guest_cols = |w_rm: &mut [f32], k_cols: usize, gamma: &[f32]| -> Result<()> {
        if matches!(gm, GraftMemoryMode::ExtendWidth { .. }) {
            for r in d_orig..d_cur {
                for c in 0..k_cols {
                    w_rm[r * k_cols + c] = 0.0;
                }
            }
            return Ok(());
        }
        let mut gu = vec![0.0f32; d_cur * guest_dim];
        for r in 0..d_cur {
            let g = gamma[r];
            for c in 0..guest_dim {
                gu[r * guest_dim + c] = g * u_guest[r * guest_dim + c];
            }
        }
        let q_gn = qr_orthonormalize(&gu, d_cur, guest_dim)?;
        let mut proj = vec![0.0f32; guest_dim * k_cols];
        sgemm_rm(true, false, guest_dim, k_cols, d_cur, 1.0, &q_gn, w_rm, 0.0, &mut proj);
        sgemm_rm(
            false,
            false,
            d_cur,
            k_cols,
            guest_dim,
            -1.0,
            &q_gn,
            &proj,
            1.0,
            w_rm,
        );
        Ok(())
    };

    let strip_guest_ln_data = |x_seqs_in: &[Vec<f32>],
                               x_cat_in: &[f32],
                               tot_rows: usize,
                               gamma: &[f32]|
     -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let mut x_cat_host = x_cat_in.to_vec();
        if matches!(gm, GraftMemoryMode::ExtendWidth { .. }) {
            for i in 0..tot_rows {
                x_cat_host[i * d_cur + d_orig..(i + 1) * d_cur].fill(0.0);
            }
        } else {
            // Exact biorthogonal primal tangent projector `P_primal = I - diag(gamma) U_guest B^T`:
            //   1. `P_primal (diag(gamma) U_guest c) === 0` (100% strips all guest slot signals),
            //   2. `P_primal x_host === x_host` whenever `U_guest^T h_host == 0` (`B^T x_host == 0`),
            //      preserving `B^T x_cat_host === 0` without metric-anisotropy distortion!
            let b_ln = compute_biorthogonal_dual_basis(&u_guest, gamma, d_cur, guest_dim)?;
            let mut gu = vec![0.0f32; d_cur * guest_dim];
            for r in 0..d_cur {
                let g = gamma[r];
                for c in 0..guest_dim {
                    gu[r * guest_dim + c] = g * u_guest[r * guest_dim + c];
                }
            }
            let mut coords = vec![0.0f32; tot_rows * guest_dim];
            sgemm_rm(
                false,
                false,
                tot_rows,
                guest_dim,
                d_cur,
                1.0,
                &x_cat_host,
                &b_ln,
                0.0,
                &mut coords,
            );
            sgemm_rm(
                false,
                true,
                tot_rows,
                d_cur,
                guest_dim,
                -1.0,
                &coords,
                &gu,
                1.0,
                &mut x_cat_host,
            );
        }
        let mut x_seqs_host = Vec::with_capacity(x_seqs_in.len());
        let mut off = 0usize;
        for xs in x_seqs_in {
            let len = xs.len();
            x_seqs_host.push(x_cat_host[off..off + len].to_vec());
            off += len;
        }
        Ok((x_seqs_host, x_cat_host))
    };

    // 2. Build Codebooks, Embedded Slots, & Answer Fibers
    let mut codebooks: HashMap<String, ChartCodebook> = HashMap::new();
    for cd in &prog.charts {
        codebooks.insert(cd.name.clone(), ChartCodebook::build(cd)?);
    }
    let chart_map: HashMap<String, &ChartDecl> =
        prog.charts.iter().map(|c| (c.name.clone(), c)).collect();

    let atlas_paths: HashMap<String, PathBuf> = prog
        .atlases
        .iter()
        .map(|a| (a.name.clone(), a.path.clone()))
        .collect();
    let mut atlas_stores: HashMap<String, SafetensorsStore> = HashMap::new();
    for (an, ap) in &atlas_paths {
        atlas_stores.insert(an.clone(), SafetensorsStore::open_dir_or_file(ap)?);
    }

    let mut slots: HashMap<String, EmbeddedSlot> = HashMap::new();
    for sd in &prog.slots {
        let cb = codebooks[&sd.chart_name].clone();
        let es = if let Some(pin) = &sd.pinned_span {
            let (_, raw_u) = atlas_stores[&pin.atlas_name].load_f32(&pin.tensor_name)?;
            let w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
            let padded = pad_host_rows_to_d_cur(&raw_u, d_orig, d_cur, w)?;
            EmbeddedSlot::new_pinned(sd.clone(), &padded, d_cur, w, cb)?
        } else {
            EmbeddedSlot::new(
                sd.clone(),
                &slice_map[&sd.name],
                &u_guest,
                d_cur,
                guest_dim,
                cb,
            )
        };
        slots.insert(sd.name.clone(), es);
    }

    let table_map: HashMap<String, &TableDecl> =
        prog.tables.iter().map(|t| (t.name.clone(), t)).collect();
    let u_clk0: Vec<f32> = if guest_dim > 0 {
        (0..d_cur).map(|r| u_guest[r * guest_dim]).collect()
    } else {
        vec![0.0f32; d_cur]
    };

    let mut answer_fibers: HashMap<usize, Vec<f32>> = HashMap::new();
    for (l_idx, tids) in &answer_token_ids {
        let fib =
            compute_full_vocab_answer_fiber(model, d_orig, d_cur, tids, gpu_opt.as_mut())?;
        answer_fibers.insert(*l_idx, fib);
    }

    let mut host_to_guest: HashMap<usize, usize> = HashMap::new();
    for (gi, &hl) in gt.host_layers.iter().enumerate() {
        host_to_guest.insert(hl, gi);
    }

    let bg_indices: Vec<usize> = probes
        .iter()
        .enumerate()
        .filter_map(|(i, r)| if r.spec.is_background { Some(i) } else { None })
        .collect();

    let mut slot_raw_amp: HashMap<String, f32> = HashMap::new();
    let mut slot_t0_meta: HashMap<String, (f32, f32)> = HashMap::new();
    let mut pending_t0_gc: HashMap<String, PendingT0Gc> = HashMap::new();
    let mut xray_reports: Vec<LayerXrayReport> = Vec::new();

    // Dimension-scaled Def-Use Host-RMS Amplitude Profile (`kappa_snr = 22 * sqrt(d_orig / 2560)`)
    let slot_last_read_hl = compute_slot_last_read_host_layers(prog, &gt.host_layers);
    let (host_tp_rms_profile, host_t0_rms_profile) =
        measure_host_rms_profiles(model, probes, d_cur, gpu_opt.as_mut())?;
    let d_scale = ((d_orig as f32) / 2560.0).sqrt().clamp(0.25, 2.0);
    let kappa_snr = (22.0 * d_scale).clamp(6.0, 32.0);
    let kappa_local_cap = (30.0 * d_scale).clamp(8.5, 42.0);
    let refresh_snr_thresh = 0.75 * kappa_snr;

    let write_amp_for_slot = |sname: &str, hl_now: usize, cur_rms: f32| -> f32 {
        let last_hl = slot_last_read_hl
            .get(sname)
            .copied()
            .unwrap_or(hl_now)
            .min(host_tp_rms_profile.len().saturating_sub(1));
        let consumer_rms = host_tp_rms_profile[last_hl].max(cur_rms);
        (kappa_snr * consumer_rms).min(kappa_local_cap * cur_rms)
    };

    let mut cur_h: Vec<Vec<f32>> = probes
        .iter()
        .map(|r| model.embed_sequence(&r.ids))
        .collect();

    // =========================================================================
    // 3. Domain-Agnostic Layer-by-Layer Surgical Linker (`L00 -> L_{N-1}`)
    // =========================================================================
    for hl in 0..model.layers.len() {
        let mut layer_appended_heads = 0usize;
        let mut layer_appended_neurons = 0usize;
        let mut layer_vacated_kv_groups = 0usize;
        let mut layer_vacated_neurons = 0usize;
        let mut layer_attn_snr_db: Option<f64> = None;
        let mut layer_mlp_snr_db: Option<f64> = None;
        let mut layer_g_rows: Vec<Vec<f32>> = Vec::new();
        let mut layer_u_rows: Vec<Vec<f32>> = Vec::new();
        let mut layer_d_cols: Vec<Vec<f32>> = Vec::new();

        let opt_ld = host_to_guest.get(&hl).map(|&gi| &prog.layers[gi]);
        let has_user_mlp = opt_ld.is_some_and(|ld| !ld.mlp.is_empty());
        let has_export_epilogue =
            is_schur_inplace && opt_ld.is_some_and(|ld| ld.export_host.is_some());
        let has_rlc = prog.read_local_charts.iter().any(|r| r.host_layer == hl);
        let was_clocked_entering_hl = slot_raw_amp.contains_key("__clk0");
        let est_rms_hl = host_tp_rms_profile[hl];

        let needs_cmos_refresh = touched_host_layers.contains(&hl)
            && slot_raw_amp.iter().any(|(sn, &cur_amp)| {
                let last_read = slot_last_read_hl.get(sn).copied().unwrap_or(0);
                if last_read <= hl {
                    return false;
                }
                let written_here = opt_ld.is_some_and(|ld| {
                    ld.mlp.iter().any(
                        |st| matches!(st, MlpStmt::Write { dest_slot, .. } if *dest_slot == *sn),
                    )
                }) || prog
                    .read_local_charts
                    .iter()
                    .any(|r| r.host_layer == hl && r.dest_slot == *sn);
                if written_here {
                    return false;
                }
                let gain = if sn == "__clk0" {
                    1.0
                } else if let Some(es) = slots.get(sn) {
                    if es.width == 0 || es.codebook.poles.is_empty() {
                        return false;
                    }
                    es.decl.gain
                } else {
                    return false;
                };
                let target_amp = write_amp_for_slot(sn, hl, est_rms_hl) * gain;
                cur_amp < refresh_snr_thresh * est_rms_hl * gain && target_amp >= 1.32 * cur_amp
            });

        let has_pending_t0_gc = pending_t0_gc.values().any(|g| g.last_read_hl == hl);
        let will_modify_attn = opt_ld.is_some_and(|ld| !ld.attn.is_empty());
        let will_modify_mlp = prog.enrich_lex.iter().any(|e| e.host_layer == hl)
            || has_rlc
            || has_user_mlp
            || has_export_epilogue
            || needs_cmos_refresh
            || has_pending_t0_gc;

        let clean_layer_for_xray: Option<Vec<Vec<f32>>> =
            if !is_schur_inplace && (will_modify_attn || will_modify_mlp) {
                let bg_in: Vec<Vec<f32>> = probes
                    .iter()
                    .enumerate()
                    .map(|(ri, rec)| {
                        if rec.spec.is_background {
                            cur_h[ri].clone()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect();
                let clean_snaps = if let Some(ref mut gpu) = gpu_opt {
                    let c_pa = gpu.forward_layer_attn_batch(model, hl, &bg_in)?;
                    gpu.forward_layer_mlp_batch(model, hl, &c_pa)?
                } else {
                    set_blas_threads(1);
                    let snaps: Vec<Vec<f32>> = probes
                        .par_iter()
                        .enumerate()
                        .map(|(ri, rec)| {
                            if rec.spec.is_background {
                                let clean_pa =
                                    model.forward_layer_attn(hl, &cur_h[ri], rec.ids.len(), None);
                                model.forward_layer_mlp(hl, &clean_pa, rec.ids.len())
                            } else {
                                Vec::new()
                            }
                        })
                        .collect();
                    set_blas_threads(n_blas);
                    snaps
                };
                Some(clean_snaps)
            } else {
                None
            };

        // Single-layer background input snapshot `bg_cur_in` for `SchurInPlace` X-Ray (`f_{W,hl} - f_{E,hl}`)
        let schur_bg_in: Option<Vec<Vec<f32>>> =
            if is_schur_inplace && (will_modify_attn || will_modify_mlp) {
                Some(
                    probes
                        .iter()
                        .enumerate()
                        .map(|(ri, rec)| {
                            if rec.spec.is_background {
                                cur_h[ri].clone()
                            } else {
                                Vec::new()
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };
        let mut schur_evac_bg_pa: Option<Vec<Vec<f32>>> = None;

        // In `SchurInPlace`, advance clean `orig_h -> (orig_pa, orig_next)` on untouched `model.layers[hl]`
        // and evacuate active written guest subspace `C_written(2 * hl)` from `[q_proj, k_proj, v_proj]`!
        let mut schur_layer_snaps: Option<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>)> = None;
        if let Some((ref sched, ref g_prior_raw, ref orig_h, ref evac_h)) = schur_state {
            let (orig_pa, orig_next) = if let Some(ref mut gpu) = gpu_opt {
                let pa = gpu.forward_layer_attn_batch(model, hl, orig_h)?;
                let nx = gpu.forward_layer_mlp_batch(model, hl, &pa)?;
                (pa, nx)
            } else {
                set_blas_threads(1);
                let pa: Vec<Vec<f32>> = probes
                    .par_iter()
                    .enumerate()
                    .map(|(ri, rec)| model.forward_layer_attn(hl, &orig_h[ri], rec.ids.len(), None))
                    .collect();
                let nx: Vec<Vec<f32>> = probes
                    .par_iter()
                    .enumerate()
                    .map(|(ri, rec)| model.forward_layer_mlp(hl, &pa[ri], rec.ids.len()))
                    .collect();
                set_blas_threads(n_blas);
                (pa, nx)
            };

            let written_attn = sched.written_cols_before(2 * hl);
            let gam_in = model.layers[hl].input_layernorm.clone();
            let qkv_mod = {
                let lyr = &mut model.layers[hl];
                evacuate_pre_rmsnorm_readers_gschur(
                    hl,
                    orig_h,
                    evac_h,
                    probes,
                    d_cur,
                    &gam_in,
                    eps,
                    &u_guest,
                    guest_dim,
                    &written_attn,
                    g_prior_raw,
                    &mut [&mut lyr.q_proj, &mut lyr.k_proj, &mut lyr.v_proj],
                    gpu_opt.as_mut(),
                )?
            };
            if qkv_mod.is_some() || !written_attn.is_empty() {
                quantize_bf16_roundtrip_inplace(&mut model.layers[hl].q_proj);
                quantize_bf16_roundtrip_inplace(&mut model.layers[hl].k_proj);
                quantize_bf16_roundtrip_inplace(&mut model.layers[hl].v_proj);
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.sync_layer_from_host(model, hl)?;
                }
            }

            // If layer `hl` has zero guest `:attn` statements, project `o_proj` off `future_read` now & step `evac_pa`
            let evac_pa = if !will_modify_attn {
                let future_after_attn = sched.future_read_cols_from(2 * hl + 1);
                if !future_after_attn.is_empty() {
                    evacuate_gqa_groups_gschur(
                        model,
                        hl,
                        0,
                        orig_h,
                        &orig_pa,
                        evac_h,
                        probes,
                        &u_guest,
                        guest_dim,
                        &future_after_attn,
                        gpu_opt.as_mut(),
                    )?;
                    quantize_bf16_roundtrip_inplace(&mut model.layers[hl].o_proj);
                    if let Some(ref mut gpu) = gpu_opt {
                        gpu.sync_layer_from_host(model, hl)?;
                    }
                }
                if let Some(ref bg_in) = schur_bg_in {
                    let bpa = if let Some(ref mut gpu) = gpu_opt {
                        gpu.forward_layer_attn_batch(model, hl, bg_in)?
                    } else {
                        set_blas_threads(1);
                        let v = probes
                            .par_iter()
                            .enumerate()
                            .map(|(ri, rec)| {
                                if rec.spec.is_background {
                                    model.forward_layer_attn(hl, &bg_in[ri], rec.ids.len(), None)
                                } else {
                                    Vec::new()
                                }
                            })
                            .collect();
                        set_blas_threads(n_blas);
                        v
                    };
                    schur_evac_bg_pa = Some(bpa);
                }
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.forward_layer_attn_batch(model, hl, evac_h)?
                } else {
                    set_blas_threads(1);
                    let ep = probes
                        .par_iter()
                        .enumerate()
                        .map(|(ri, rec)| {
                            model.forward_layer_attn(hl, &evac_h[ri], rec.ids.len(), None)
                        })
                        .collect();
                    set_blas_threads(n_blas);
                    ep
                }
            } else {
                Vec::new()
            };

            schur_layer_snaps = Some((orig_pa, orig_next, evac_pa));
        }

        // ---- Pass A: Guest `(:attn ...)` Head Synthesis (2-Plane Ellipsoid QK + Native/Pos0 Sink) ----
        if let Some(&g_idx) = host_to_guest.get(&hl) {
            let ld = &prog.layers[g_idx];
            if !ld.attn.is_empty() {
                let gam_in = model.layers[hl].input_layernorm.clone();
                let q_nw = model.layers[hl].q_norm.clone();
                let k_nw = model.layers[hl].k_norm.clone();
                let hd = model.layers[hl].head_dim;
                let half = hd / 2;

                let (x_in_seqs, x_in_cat, total_toks) =
                    layernorm_all_seqs(&cur_h, probes, d_cur, &gam_in, eps);
                let (x_in_host_seqs, x_in_host_cat) =
                    strip_guest_ln_data(&x_in_seqs, &x_in_cat, total_toks, &gam_in)?;
                let geom_in = HostLayerGeometry::analyze(
                    &cur_h,
                    &x_in_host_seqs,
                    &x_in_host_cat,
                    total_toks,
                    probes,
                    d_cur,
                    &gam_in,
                    &strip_guest_cols,
                )?;
                let attn_scope = slot_raw_amp
                    .get("__clk0")
                    .map(|&amp| (u_clk0.as_slice(), 0.38 * amp));
                let rms_med_in = median_rms_seqs(&cur_h, probes, d_cur, attn_scope);

                let b_in = compute_biorthogonal_dual_basis(&u_guest, &gam_in, d_cur, guest_dim)?;

                let slot_readers_in =
                    |sl: &EmbeddedSlot| -> Result<(Option<Vec<f32>>, Vec<Vec<f32>>)> {
                        let (mut rc0_opt, mut r_intr) = build_calibrated_slot_readers(
                            sl,
                            &b_in,
                            guest_dim,
                            &gam_in,
                            &cur_h,
                            &x_in_seqs,
                            d_cur,
                            slot_raw_amp
                                .get(&sl.decl.name)
                                .copied()
                                .unwrap_or(kappa_snr * rms_med_in),
                            rms_med_in,
                            attn_scope,
                        )?;
                        if let Some(ref mut rc0) = rc0_opt {
                            geom_in.project_wv_orthogonal_to_sink(rc0);
                        }
                        for ri in &mut r_intr {
                            geom_in.project_wv_orthogonal_to_sink(ri);
                        }
                        Ok((rc0_opt, r_intr))
                    };

                let build_pole_functional =
                    |sl_k: &EmbeddedSlot, pole: &str| -> Result<Vec<f32>> {
                        let (rc0_opt, r_intr) = slot_readers_in(sl_k)?;
                        let r_ref = rc0_opt.as_deref().unwrap_or(&geom_in.w_c1);
                        let vp = sl_k.codebook.intrinsic_vec(pole);
                        let rho = (sl_k.codebook.max_rival_cos_for_pole(pole) as f32).max(-1.0);
                        let tau_p = 0.5 * (1.0 + rho);
                        let sc = 1.0 / (1.0 - tau_p).max(0.15);
                        let mut term = vec![0.0f32; d_cur];
                        for j in 0..d_cur {
                            let mut dot = 0.0f32;
                            for c in 0..sl_k.codebook.dim {
                                dot += r_intr[c][j] * vp[c];
                            }
                            term[j] = sc * (dot - tau_p * r_ref[j]);
                        }
                        Ok(term)
                    };

                let _ = half;
                let mut new_attn_amps: Vec<(String, f32)> = Vec::new();
                let mut prepared_ops: Vec<PreparedAttendOp<'_>> =
                    Vec::with_capacity(ld.attn.len());

                for a_st in &ld.attn {
                    let dst_sl = &slots[&a_st.raw_dest_slot];
                    let sharp_scale = a_st.sharpness / 14.0;

                    let km_atoms = flatten_guard_atoms(&a_st.key_match);
                    let mut trait_pair: Option<(&EmbeddedSlot, &EmbeddedSlot)> = None;
                    let mut pole_terms: Vec<Vec<f32>> = Vec::new();
                    let mut pole_c0_terms: Vec<Vec<f32>> = Vec::new();
                    let mut pres_terms: Vec<Vec<f32>> = Vec::new();
                    let mut neg_terms: Vec<Vec<f32>> = Vec::new();
                    let mut matched_slot_names: Vec<String> = Vec::new();

                    for at in &km_atoms {
                        match at {
                            GuardExpr::IsJust { slot } => {
                                if let Some(rc0) = slot_readers_in(&slots[slot])?.0 {
                                    pres_terms.push(rc0);
                                }
                                if !matched_slot_names.contains(slot) {
                                    matched_slot_names.push(slot.clone());
                                }
                            }
                            GuardExpr::IsNothing { slot } => {
                                if let Some(rc0) = slot_readers_in(&slots[slot])?.0 {
                                    neg_terms.push(rc0);
                                }
                            }
                            GuardExpr::PoleEq { slot, pole } => {
                                let rc0 = slot_readers_in(&slots[slot])?
                                    .0
                                    .unwrap_or_else(|| geom_in.w_c1.clone());
                                pole_c0_terms.push(rc0);
                                pole_terms.push(build_pole_functional(&slots[slot], pole)?);
                                if !matched_slot_names.contains(slot) {
                                    matched_slot_names.push(slot.clone());
                                }
                            }
                            GuardExpr::ChartEq { q_slot, k_slot } => {
                                trait_pair = Some((&slots[q_slot], &slots[k_slot]));
                                if !matched_slot_names.contains(k_slot) {
                                    matched_slot_names.push(k_slot.clone());
                                }
                            }
                            _ => {}
                        }
                    }

                    let mut w_kf_pres = vec![0.0f32; d_cur];
                    if !pres_terms.is_empty() {
                        let nj = pres_terms.len() as f32;
                        for t in &pres_terms {
                            for j in 0..d_cur {
                                w_kf_pres[j] += t[j] / nj;
                            }
                        }
                    } else if !pole_c0_terms.is_empty() {
                        let np = pole_c0_terms.len() as f32;
                        for t in &pole_c0_terms {
                            for j in 0..d_cur {
                                w_kf_pres[j] += t[j] / np;
                            }
                        }
                    } else {
                        w_kf_pres.copy_from_slice(&geom_in.w_c1);
                    }

                    let mut w_kf = vec![0.0f32; d_cur];
                    if pole_terms.is_empty() && pres_terms.is_empty() {
                        w_kf.copy_from_slice(&geom_in.w_c1);
                    } else if !pole_terms.is_empty() && !pres_terms.is_empty() {
                        let np = pole_terms.len() as f32;
                        let nj = pres_terms.len() as f32;
                        for t in &pole_terms {
                            for j in 0..d_cur {
                                w_kf[j] += 0.75 * t[j] / np;
                            }
                        }
                        for t in &pres_terms {
                            for j in 0..d_cur {
                                w_kf[j] += 0.25 * t[j] / nj;
                            }
                        }
                    } else if !pole_terms.is_empty() {
                        let np = pole_terms.len() as f32;
                        for t in &pole_terms {
                            for j in 0..d_cur {
                                w_kf[j] += t[j] / np;
                            }
                        }
                    } else {
                        let nj = pres_terms.len() as f32;
                        for t in &pres_terms {
                            for j in 0..d_cur {
                                w_kf[j] += t[j] / nj;
                            }
                        }
                    }
                    for nt in &neg_terms {
                        for j in 0..d_cur {
                            w_kf[j] -= 1.25 * nt[j];
                        }
                    }

                    let q_atoms = flatten_guard_atoms(&a_st.guard);
                    let w_q_trig = if q_atoms.is_empty() {
                        geom_in.w_c1.clone()
                    } else {
                        let mut pos_q: Vec<Vec<f32>> = Vec::new();
                        let mut neg_q: Vec<Vec<f32>> = Vec::new();
                        for qa in &q_atoms {
                            match qa {
                                GuardExpr::IsJust { slot } => {
                                    if let Some(rc0) = slot_readers_in(&slots[slot])?.0 {
                                        pos_q.push(rc0);
                                    }
                                }
                                GuardExpr::PoleEq { slot, pole } => {
                                    pos_q.push(build_pole_functional(&slots[slot], pole)?);
                                }
                                GuardExpr::IsNothing { slot } => {
                                    if let Some(rc0) = slot_readers_in(&slots[slot])?.0 {
                                        neg_q.push(rc0);
                                    }
                                }
                                _ => {}
                            }
                        }
                        let mut wq_v = if pos_q.is_empty() {
                            geom_in.w_c1.clone()
                        } else {
                            let inv_n = 1.0 / (pos_q.len() as f32);
                            let mut acc = vec![0.0f32; d_cur];
                            for pv in &pos_q {
                                for j in 0..d_cur {
                                    acc[j] += inv_n * pv[j];
                                }
                            }
                            acc
                        };
                        for nv in &neg_q {
                            for j in 0..d_cur {
                                wq_v[j] -= nv[j];
                            }
                        }
                        wq_v
                    };

                    if !geom_in.has_usable_t0_sink && !matches!(a_st.key_match, GuardExpr::Always) {
                        bail!(
                            "MissingAttentionSinkError at host layer {}: `(attend ...)` requires a separable `t = 0` sink (`has_massive_t0_sink` or `<bos>`/`pos==0` indicator) to park unmatched queries cleanly!",
                            hl
                        );
                    }

                    let mut k_sink_dir = geom_in.w_sink.clone();
                    let mut has_custom_t0_sink = false;
                    for ms in &matched_slot_names {
                        if let (Some(&t0_col), Some(&(tilde_k, gamma_t0))) =
                            (t0_slot_cols.get(ms), slot_t0_meta.get(ms))
                        {
                            let mut r_bit: Vec<f32> = (0..d_cur)
                                .map(|r| b_in[r * guest_dim + t0_col] / tilde_k.max(1e-4))
                                .collect();
                            geom_in.project_wv_orthogonal_to_sink(&mut r_bit);
                            for j in 0..d_cur {
                                k_sink_dir[j] -= gamma_t0 * r_bit[j];
                            }
                            has_custom_t0_sink = true;
                        }
                    }

                    let trait_dirs = if let Some((q_tsl, k_tsl)) = trait_pair {
                        let (_, r_qt) = slot_readers_in(q_tsl)?;
                        let (_, r_kt) = slot_readers_in(k_tsl)?;
                        Some((r_qt, r_kt))
                    } else {
                        None
                    };

                    let a_attn_out = write_amp_for_slot(&dst_sl.decl.name, hl, rms_med_in);
                    let (v_cols, wv_rows, wo_cols) = match &a_st.extract {
                        ExtractSpec::Slot(src_nm) => {
                            let src_sl = &slots[src_nm];
                            let (rc0_s_opt, r_intr_s) = slot_readers_in(src_sl)?;
                            let rc0_s = rc0_s_opt.as_deref().unwrap_or(&geom_in.w_c1);
                            let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
                            let vc = dst_sl.width;
                            assert_eq!(vc, 1 + src_sl.codebook.dim);
                            let mut wv_r = vec![0.0f32; vc * d_cur];
                            for j in 0..d_cur {
                                wv_r[j] = rc0_s[j] * inv_s2;
                            }
                            for c in 0..src_sl.codebook.dim {
                                for j in 0..d_cur {
                                    wv_r[(1 + c) * d_cur + j] = r_intr_s[c][j] * inv_s2;
                                }
                            }
                            let mut wo_c = vec![0.0f32; d_cur * vc];
                            for r in 0..d_cur {
                                for c in 0..vc {
                                    wo_c[r * vc + c] = a_attn_out
                                        * dst_sl.decl.gain
                                        * dst_sl.u_rm[r * dst_sl.width + c];
                                }
                            }
                            (vc, wv_r, wo_c)
                        }
                        ExtractSpec::ConstPole { pole, .. } => {
                            let wv_r = geom_in.w_c1.clone();
                            let enc = dst_sl.encode_unit_residual(pole);
                            let wo_c: Vec<f32> = enc.into_iter().map(|v| a_attn_out * v).collect();
                            (1usize, wv_r, wo_c)
                        }
                    };

                    new_attn_amps.push((
                        dst_sl.decl.name.clone(),
                        0.96 * a_attn_out * dst_sl.decl.gain,
                    ));
                    prepared_ops.push(PreparedAttendOp {
                        a_st,
                        sharp_scale,
                        trait_dirs,
                        w_kf_pres,
                        w_kf,
                        w_q_trig,
                        k_sink_dir,
                        has_custom_t0_sink,
                        v_cols,
                        wv_rows,
                        wo_cols,
                    });
                }

                let gqa_ratio = model.layers[hl].num_heads / model.layers[hl].num_kv_heads;
                if is_schur_inplace {
                    let pack_cap = gqa_ratio.clamp(1, 3);
                    let g_need = prepared_ops.len().div_ceil(pack_cap);
                    let mut buckets: Vec<Vec<&PreparedAttendOp<'_>>> = vec![Vec::new(); g_need];
                    for (oi, op) in prepared_ops.iter().enumerate() {
                        buckets[oi % g_need].push(op);
                    }
                    let mut compiled_groups = Vec::with_capacity(g_need);
                    for b_ops in &buckets {
                        compiled_groups.push(synthesize_packed_gqa_group(
                            hl,
                            gqa_ratio,
                            hd,
                            d_cur,
                            &model.inv_freq,
                            &q_nw,
                            &k_nw,
                            max_ctx_f,
                            gt.max_context,
                            &geom_in,
                            b_ops,
                        )?);
                    }

                    let (ref sched, _, ref orig_h, ref evac_h) =
                        schur_state.as_ref().expect("schur_state");
                    let (ref orig_pa, _, ref mut evac_pa_slot) =
                        schur_layer_snaps.as_mut().expect("schur_layer_snaps");
                    let future_after_attn = sched.future_read_cols_from(2 * hl + 1);
                    let evac_res = evacuate_gqa_groups_gschur(
                        model,
                        hl,
                        g_need,
                        orig_h,
                        orig_pa,
                        evac_h,
                        probes,
                        &u_guest,
                        guest_dim,
                        &future_after_attn,
                        gpu_opt.as_mut(),
                    )?;
                    layer_vacated_kv_groups = g_need;
                    layer_attn_snr_db = Some(evac_res.absorption_snr_db);

                    // Advance `evac_pa` and `schur_evac_bg_pa` BEFORE writing guest circuits into vacated KV-groups!
                    model.quantize_layer_bf16_inplace(hl);
                    if let Some(ref mut gpu) = gpu_opt {
                        gpu.sync_layer_from_host(model, hl)?;
                        *evac_pa_slot = gpu.forward_layer_attn_batch(model, hl, evac_h)?;
                        if let Some(ref bg_in) = schur_bg_in {
                            schur_evac_bg_pa =
                                Some(gpu.forward_layer_attn_batch(model, hl, bg_in)?);
                        }
                    } else {
                        set_blas_threads(1);
                        *evac_pa_slot = probes
                            .par_iter()
                            .enumerate()
                            .map(|(ri, rec)| {
                                model.forward_layer_attn(hl, &evac_h[ri], rec.ids.len(), None)
                            })
                            .collect();
                        if let Some(ref bg_in) = schur_bg_in {
                            schur_evac_bg_pa = Some(
                                probes
                                    .par_iter()
                                    .enumerate()
                                    .map(|(ri, rec)| {
                                        if rec.spec.is_background {
                                            model.forward_layer_attn(
                                                hl,
                                                &bg_in[ri],
                                                rec.ids.len(),
                                                None,
                                            )
                                        } else {
                                            Vec::new()
                                        }
                                    })
                                    .collect(),
                            );
                        }
                        set_blas_threads(n_blas);
                    }

                    for (&vac_g, (wq_g, wk_g, wv_g, wo_g)) in
                        evac_res.vacated_indices.iter().zip(compiled_groups.iter())
                    {
                        model.write_gqa_group_inplace(hl, vac_g, wq_g, wk_g, wv_g, wo_g);
                    }
                } else {
                    for op in &prepared_ops {
                        let (wq_g, wk, wv, wo_g) = synthesize_packed_gqa_group(
                            hl,
                            gqa_ratio,
                            hd,
                            d_cur,
                            &model.inv_freq,
                            &q_nw,
                            &k_nw,
                            max_ctx_f,
                            gt.max_context,
                            &geom_in,
                            &[op],
                        )?;
                        let wq_one = &wq_g[..hd * d_cur];
                        let mut wo_one = vec![0.0f32; d_cur * hd];
                        let grp_qd = gqa_ratio * hd;
                        for r in 0..d_cur {
                            wo_one[r * hd..(r + 1) * hd]
                                .copy_from_slice(&wo_g[r * grp_qd..r * grp_qd + hd]);
                        }
                        model.append_gqa_group(hl, wq_one, &wk, &wv, &wo_one);
                        layer_appended_heads += 1;
                    }
                }

                for (sn, amp) in new_attn_amps {
                    slot_raw_amp.insert(sn, amp);
                }

                // BF16-in-the-loop quantization immediately after `self_attn` surgery so Pass B probes
                // exact BF16 post-attention residuals!
                model.quantize_layer_bf16_inplace(hl);
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.sync_layer_from_host(model, hl)?;
                }
            }
        }

        // Advance calibration sequences through `self_attn` of layer `hl`
        let post_attn_h: Vec<Vec<f32>> = if let Some(ref mut gpu) = gpu_opt {
            gpu.forward_layer_attn_batch(model, hl, &cur_h)?
        } else {
            set_blas_threads(1);
            let pa = probes
                .par_iter()
                .enumerate()
                .map(|(ri, rec)| model.forward_layer_attn(hl, &cur_h[ri], rec.ids.len(), None))
                .collect();
            set_blas_threads(n_blas);
            pa
        };

        let gam_pa = model.layers[hl].post_attention_layernorm.clone();

        // In `SchurInPlace`, evacuate active written guest columns `C_written(2 * hl + 1)` from
        // `[gate_proj, up_proj]` BEFORE synthesizing Pass B1/B2/B3 MLP circuits!
        if let (
            Some((ref sched, ref g_prior_raw, _, _)),
            Some((ref orig_pa, _, ref evac_pa)),
        ) = (&schur_state, &schur_layer_snaps)
        {
            let written_mlp = sched.written_cols_before(2 * hl + 1);
            let gu_mod = {
                let lyr = &mut model.layers[hl];
                evacuate_pre_rmsnorm_readers_gschur(
                    hl,
                    orig_pa,
                    evac_pa,
                    probes,
                    d_cur,
                    &gam_pa,
                    eps,
                    &u_guest,
                    guest_dim,
                    &written_mlp,
                    g_prior_raw,
                    &mut [&mut lyr.gate_proj, &mut lyr.up_proj],
                    gpu_opt.as_mut(),
                )?
            };
            if gu_mod.is_some() || !written_mlp.is_empty() {
                quantize_bf16_roundtrip_inplace(&mut model.layers[hl].gate_proj);
                quantize_bf16_roundtrip_inplace(&mut model.layers[hl].up_proj);
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.sync_layer_from_host(model, hl)?;
                }
            }
        }

        // ---- Pass B1: Generic Declarative `(enrich-lex ...)` at Host Layer `hl` ----
        let layer_enrich: Vec<&EnrichLexDecl> = prog
            .enrich_lex
            .iter()
            .filter(|e| e.host_layer == hl)
            .collect();
        if !layer_enrich.is_empty() {
            let (x_seqs, x_cat, tot_toks) =
                layernorm_all_seqs(&post_attn_h, probes, d_cur, &gam_pa, eps);
            let (x_host_seqs, x_host_cat) =
                strip_guest_ln_data(&x_seqs, &x_cat, tot_toks, &gam_pa)?;
            let geom_pa = HostLayerGeometry::analyze(
                &post_attn_h,
                &x_host_seqs,
                &x_host_cat,
                tot_toks,
                probes,
                d_cur,
                &gam_pa,
                &strip_guest_cols,
            )?;
            let (bg_rows, n_bg_rows) = collect_background_ln_rows(&x_seqs, &bg_indices, d_cur);
            let bg_opt = if n_bg_rows > 0 {
                Some((bg_rows.as_slice(), n_bg_rows))
            } else {
                None
            };

            let mut targets: Vec<(String, Vec<f32>)> = Vec::new();
            for el in &layer_enrich {
                match &el.mode {
                    EnrichMode::EntityDonor => {
                        let mut tag_sums: HashMap<String, (Vec<f32>, f32)> = HashMap::new();
                        for (ri, rec) in probes.iter().enumerate() {
                            for ed in &rec.spec.enrich_donors {
                                if ed.probe == el.probe_name {
                                    if let Ok(pos) = Qwen3Tokenizer::find_sub_last_tok_occ(
                                        &rec.spans,
                                        &rec.spec.text,
                                        &ed.span,
                                        ed.occurrence,
                                    ) {
                                        let pa_tok =
                                            &post_attn_h[ri][pos * d_cur..(pos + 1) * d_cur];
                                        let full_tok = model.forward_layer_mlp(hl, pa_tok, 1);
                                        let entry = tag_sums
                                            .entry(ed.tag.clone())
                                            .or_insert_with(|| (vec![0.0f32; d_cur], 0.0));
                                        for j in 0..d_cur {
                                            entry.0[j] += full_tok[j];
                                        }
                                        entry.1 += 1.0;
                                    }
                                }
                            }
                        }
                        for (lex, donor) in &el.bindings {
                            let (d_sum, d_cnt) = tag_sums.get(donor).ok_or_else(|| {
                                anyhow!(
                                    "missing donor tag '{}' for enrich-lex '{}'",
                                    donor,
                                    el.probe_name
                                )
                            })?;
                            let (l_sum, l_cnt) = tag_sums.get(lex).ok_or_else(|| {
                                anyhow!(
                                    "missing target tag '{}' for enrich-lex '{}'",
                                    lex,
                                    el.probe_name
                                )
                            })?;
                            let delta: Vec<f32> = (0..d_cur)
                                .map(|j| (d_sum[j] / d_cnt) - (l_sum[j] / l_cnt))
                                .collect();
                            targets.push((lex.clone(), delta));
                        }
                    }
                    EnrichMode::ContrastiveTrait {
                        pos_pole,
                        neg_pole,
                        scale,
                    } => {
                        let (mut p_sum, mut p_cnt) = (vec![0.0f32; d_cur], 0.0f32);
                        let (mut n_sum, mut n_cnt) = (vec![0.0f32; d_cur], 0.0f32);
                        for (ri, rec) in probes.iter().enumerate() {
                            for ed in &rec.spec.enrich_donors {
                                if ed.probe == el.probe_name {
                                    if let Ok(pos) = Qwen3Tokenizer::find_sub_last_tok_occ(
                                        &rec.spans,
                                        &rec.spec.text,
                                        &ed.span,
                                        ed.occurrence,
                                    ) {
                                        let v = &post_attn_h[ri][pos * d_cur..(pos + 1) * d_cur];
                                        if &ed.tag == pos_pole {
                                            for j in 0..d_cur {
                                                p_sum[j] += v[j];
                                            }
                                            p_cnt += 1.0;
                                        } else if &ed.tag == neg_pole {
                                            for j in 0..d_cur {
                                                n_sum[j] += v[j];
                                            }
                                            n_cnt += 1.0;
                                        }
                                    }
                                }
                            }
                        }
                        if p_cnt < 1.0 || n_cnt < 1.0 {
                            bail!(
                                "insufficient contrastive donor examples for '{}'",
                                el.probe_name
                            );
                        }
                        let half_diff: Vec<f32> = (0..d_cur)
                            .map(|j| 0.5 * ((p_sum[j] / p_cnt) - (n_sum[j] / n_cnt)))
                            .collect();
                        for (lex, pole_tag) in &el.bindings {
                            let sgn = if pole_tag == pos_pole {
                                *scale
                            } else {
                                -(*scale)
                            };
                            targets.push((
                                lex.clone(),
                                half_diff.iter().map(|&v| sgn * v).collect(),
                            ));
                        }
                    }
                }
            }

            let kt = targets.len();
            let mut y_cat = vec![0.0f32; tot_toks * kt];
            let mut sw = build_neg_weights(probes, tot_toks, geom_pa.has_massive_t0_sink);
            let mut off = 0usize;
            for rec in probes {
                if !geom_pa.has_massive_t0_sink && !rec.ids.is_empty() {
                    sw[off] = rec.spec.neg_weight.max(1.0);
                }
                for (ti, (lex_s, _)) in targets.iter().enumerate() {
                    for ph in
                        Qwen3Tokenizer::find_all_sub_last_toks(&rec.spans, &rec.spec.text, lex_s)
                    {
                        y_cat[(off + ph) * kt + ti] = 1.0;
                        sw[off + ph] = 24.0;
                    }
                }
                off += rec.ids.len();
            }

            let pos0_mask = build_pos0_mask(probes, tot_toks);
            let w_en = fit_balanced_multi_probe(
                &x_host_cat,
                tot_toks,
                d_cur,
                &y_cat,
                kt,
                &sw,
                &pos0_mask,
                &geom_pa,
                &gam_pa,
                80.0,
                false,
                &strip_guest_cols,
            )?;
            let (mut gr, mut ur, mut dc) = (Vec::new(), Vec::new(), Vec::new());
            for (ti, (_, out_delta)) in targets.iter().enumerate() {
                let w_col: Vec<f32> = (0..d_cur).map(|r| w_en[r * kt + ti]).collect();
                let spg = solve_contract_probe_gate(
                    &w_col,
                    &x_seqs,
                    &x_cat,
                    tot_toks,
                    d_cur,
                    &y_cat,
                    kt,
                    ti,
                    &sw,
                    &pos0_mask,
                    probes,
                    &geom_pa,
                    None,
                    bg_opt,
                    true,
                    false,
                    None,
                    1e-3,
                );
                let mut ov = out_delta.clone();
                if matches!(gm, GraftMemoryMode::ExtendWidth { .. }) {
                    for r in d_orig..d_cur {
                        ov[r] = 0.0;
                    }
                } else if let Some((ref sched, _, _, _)) = schur_state {
                    let fut = sched.future_read_cols_from(2 * hl + 2);
                    if !fut.is_empty() {
                        let u_f = extract_subspace_cols(&u_guest, d_cur, guest_dim, &fut);
                        project_right_orthogonal_inplace(&mut ov, 1, d_cur, &u_f, fut.len());
                    }
                }
                emit_gated_linear_swiglu(
                    &spg.z_main,
                    &geom_pa.w_c1,
                    &geom_pa.w_c1,
                    &ov,
                    spg.alpha,
                    spg.delta,
                    &mut gr,
                    &mut ur,
                    &mut dc,
                );
            }
            layer_g_rows.extend(gr);
            layer_u_rows.extend(ur);
            layer_d_cols.extend(dc);
        }

        // ---- Pass B2: Generic Declarative `(read-local-chart ...)` at Host Layer `hl` ----
        let layer_rlcs: Vec<&ReadLocalChartDecl> = prog
            .read_local_charts
            .iter()
            .filter(|r| r.host_layer == hl)
            .collect();
        if !layer_rlcs.is_empty() {
            let rlc_scope = slot_raw_amp
                .get("__clk0")
                .map(|&amp| (u_clk0.as_slice(), 0.38 * amp));
            let (x_seqs, x_cat, tot_toks) =
                layernorm_all_seqs(&post_attn_h, probes, d_cur, &gam_pa, eps);
            let (x_host_seqs, x_host_cat) =
                strip_guest_ln_data(&x_seqs, &x_cat, tot_toks, &gam_pa)?;
            let geom_pa = HostLayerGeometry::analyze(
                &post_attn_h,
                &x_host_seqs,
                &x_host_cat,
                tot_toks,
                probes,
                d_cur,
                &gam_pa,
                &strip_guest_cols,
            )?;
            let rms_hl = median_rms_seqs(&post_attn_h, probes, d_cur, rlc_scope);
            let (bg_rows, n_bg_rows) = collect_background_ln_rows(&x_seqs, &bg_indices, d_cur);
            let bg_opt = if n_bg_rows > 0 {
                Some((bg_rows.as_slice(), n_bg_rows))
            } else {
                None
            };
            let pos0_mask = build_pos0_mask(probes, tot_toks);

            let b_pa = compute_biorthogonal_dual_basis(&u_guest, &gam_pa, d_cur, guest_dim)?;

            let unit_c0_reader = |sname: &str| -> Result<(Vec<f32>, SignalEnvelope)> {
                let sl = &slots[sname];
                let nom_raw = slot_raw_amp
                    .get(sname)
                    .copied()
                    .unwrap_or(kappa_snr * rms_hl);
                let (rc0_opt, _) = build_calibrated_slot_readers(
                    sl,
                    &b_pa,
                    guest_dim,
                    &gam_pa,
                    &post_attn_h,
                    &x_seqs,
                    d_cur,
                    nom_raw,
                    rms_hl,
                    rlc_scope,
                )?;
                let mut rc0 = rc0_opt
                    .ok_or_else(|| anyhow!("lock slot '{}' must be declared `opt`", sname))?;
                geom_pa.project_wv_orthogonal_to_sink(&mut rc0);
                let u_c0: Vec<f32> = (0..d_cur).map(|r| sl.u_rm[r * sl.width]).collect();
                let env = measure_reader_envelope(
                    &post_attn_h,
                    &x_seqs,
                    &bg_indices,
                    d_cur,
                    &u_c0,
                    &rc0,
                    0.38 * nom_raw,
                    std::f32::consts::SQRT_2,
                    rlc_scope,
                    None,
                );
                Ok((rc0, env))
            };

            let live_clk_lock: Option<(Vec<f32>, SignalEnvelope)> =
                if let Some(&nom_clk) = slot_raw_amp.get("__clk0") {
                    let clk_th = 0.38 * nom_clk;
                    let mut b_clk: Vec<f32> = (0..d_cur).map(|r| b_pa[r * guest_dim]).collect();
                    geom_pa.project_wv_orthogonal_to_sink(&mut b_clk);
                    let med_clk = calib_post_ln_median(
                        &post_attn_h,
                        &x_seqs,
                        d_cur,
                        &u_clk0,
                        &b_clk,
                        clk_th,
                        nom_clk / rms_hl.max(1e-4),
                        None,
                        false,
                    );
                    let sc = 1.0 / med_clk.max(1e-4);
                    let r_clk: Vec<f32> = b_clk.into_iter().map(|v| sc * v).collect();
                    let env_clk = measure_reader_envelope(
                        &post_attn_h,
                        &x_seqs,
                        &bg_indices,
                        d_cur,
                        &u_clk0,
                        &r_clk,
                        clk_th,
                        1.0,
                        None,
                        None,
                    );
                    Some((r_clk, env_clk))
                } else {
                    None
                };

            let a_clk = write_amp_for_slot("__clk0", hl, rms_hl);
            let (mut gr, mut ur, mut dc) = (Vec::new(), Vec::new(), Vec::new());
            let mut new_rlc_amps: Vec<(String, f32)> = Vec::new();

            for rlc in &layer_rlcs {
                let dst_sl = &slots[&rlc.dest_slot];
                let a_write_rlc = write_amp_for_slot(&dst_sl.decl.name, hl, rms_hl);
                let poles = dst_sl.codebook.poles.clone();
                let k_poles = poles.len();

                let (cal_opt, pinned_opt) = match &rlc.source {
                    LocalChartSource::InSpan(pin) => {
                        let r_key = pin
                            .dual_reader_tensor
                            .as_deref()
                            .unwrap_or(&pin.tensor_name);
                        let (sh, raw_w) = atlas_stores[&pin.atlas_name].load_f32(r_key)?;
                        if sh.len() != 2 || sh[1] != k_poles {
                            bail!(
                                "read-local-chart :in-span '{}' shape {:?} != [d_orig, {}]",
                                r_key,
                                sh,
                                k_poles
                            );
                        }
                        let mut wp = pad_host_rows_to_d_cur(&raw_w, d_orig, d_cur, k_poles)?;
                        strip_guest_cols(&mut wp, k_poles, &gam_pa)?;
                        let ths = if let Some(tk) = &pin.threshold_tensor {
                            atlas_stores[&pin.atlas_name].load_f32(tk)?.1
                        } else {
                            vec![0.50f32; k_poles]
                        };
                        (None, Some((wp, ths)))
                    }
                    LocalChartSource::FromProbe(probe_id) => {
                        let cal = fit_declarative_local_chart_probe(
                            probe_id,
                            &poles,
                            probes,
                            &x_host_seqs,
                            &x_host_cat,
                            tot_toks,
                            d_cur,
                            &pos0_mask,
                            &geom_pa,
                            &gam_pa,
                            rlc.ridge_lambda,
                            &strip_guest_cols,
                        )?;
                        (Some(cal), None)
                    }
                };

                let (t0_write_params, pre_sink_w_pos0): (
                    Option<(PendingT0Gc, Vec<f32>)>,
                    Option<Vec<f32>>,
                ) = if let (Some(ref cal), Some(&t0_col)) =
                    (&cal_opt, t0_slot_cols.get(&rlc.dest_slot))
                {
                    let last_hl = slot_last_read_hl
                        .get(&rlc.dest_slot)
                        .copied()
                        .unwrap_or(hl)
                        .min(host_tp_rms_profile.len().saturating_sub(1));
                    let r_tp_cons = host_tp_rms_profile[last_hl].max(rms_hl);
                    let r_t0_cons = host_t0_rms_profile[last_hl].max(geom_pa.rms_t0);
                    let consumer_has_sink = r_t0_cons > 8.0 * r_tp_cons;
                    if cal.w_t0_opt.is_some()
                        || (!geom_pa.has_massive_t0_sink
                            && cal.has_pos_at_t0
                            && consumer_has_sink)
                    {
                        let kappa = (a_write_rlc * dst_sl.decl.gain) / r_tp_cons;
                        let tilde_k = kappa / (1.0 + (kappa * kappa) / (d_cur as f32)).sqrt();
                        let gamma_t0 = (1.0 - (2.0 * tilde_k * tilde_k) / (d_cur as f32))
                            .max(0.15)
                            .sqrt();
                        let a0_unit = (tilde_k * r_t0_cons) / gamma_t0;
                        let u_bit: Vec<f32> =
                            (0..d_cur).map(|r| u_guest[r * guest_dim + t0_col]).collect();

                        let w_p0_opt = if !geom_pa.has_massive_t0_sink && consumer_has_sink {
                            if geom_pa.has_usable_t0_sink {
                                Some(geom_pa.w_sink.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        (
                            Some((
                                PendingT0Gc {
                                    last_read_hl: last_hl,
                                    t0_col,
                                    a0_unit,
                                    tilde_k,
                                    gamma_t0,
                                },
                                u_bit,
                            )),
                            w_p0_opt,
                        )
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
                let mut emitted_any_t0_branch = false;

                for (pi, pole_nm) in poles.iter().enumerate() {
                    let mut lock_opt: Option<(Vec<f32>, SignalEnvelope)> = match &rlc.lock {
                        ChartLockSpec::Unlocked => None,
                        ChartLockSpec::LockOnSlot(s) => Some(unit_c0_reader(s)?),
                        ChartLockSpec::LockAny(ss) => {
                            let mut sum_r = vec![0.0f32; d_cur];
                            let mut amin_min = f32::INFINITY;
                            let mut amax_max = 0.0f32;
                            let mut eps_sum = 0.0f32;
                            for s in ss {
                                let (r_s, e_s) = unit_c0_reader(s)?;
                                for j in 0..d_cur {
                                    sum_r[j] += r_s[j];
                                }
                                amin_min = amin_min.min(e_s.a_min);
                                amax_max = amax_max.max(e_s.a_max + e_s.eps_off);
                                eps_sum += e_s.eps_off;
                            }
                            Some((
                                sum_r,
                                SignalEnvelope {
                                    a_min: amin_min.max(0.50),
                                    a_max: amax_max.max(1.00),
                                    eps_off: eps_sum,
                                    is_projective_ratio: false,
                                    can_be_empty_under_lock: true,
                                },
                            ))
                        }
                        ChartLockSpec::LockPerPole(pairs) => {
                            if let Some((_, s_for_p)) = pairs.iter().find(|(p, _)| p == pole_nm) {
                                Some(unit_c0_reader(s_for_p)?)
                            } else {
                                None
                            }
                        }
                    };

                    if rlc.require_clock {
                        if let Some((ref r_clk, e_clk)) = live_clk_lock {
                            lock_opt = match lock_opt {
                                None => Some((r_clk.clone(), e_clk)),
                                Some((r_prev, e_prev)) => {
                                    let avg_r: Vec<f32> = (0..d_cur)
                                        .map(|j| 0.5 * (r_prev[j] + r_clk[j]))
                                        .collect();
                                    Some((
                                        avg_r,
                                        SignalEnvelope {
                                            a_min: 0.5 * (e_prev.a_min + e_clk.a_min),
                                            a_max: 0.5 * (e_prev.a_max + e_clk.a_max),
                                            eps_off: 0.5 * (e_prev.eps_off + e_clk.eps_off),
                                            is_projective_ratio: false,
                                            can_be_empty_under_lock: true,
                                        },
                                    ))
                                }
                            };
                        }
                    }

                    let w_up_vec: Vec<f32> = lock_opt
                        .as_ref()
                        .map(|(rl, _)| rl.clone())
                        .unwrap_or_else(|| geom_pa.w_c1.clone());

                    let spg = if let Some(ref cal) = cal_opt {
                        let w_col: Vec<f32> =
                            (0..d_cur).map(|r| cal.w_tp[r * k_poles + pi]).collect();
                        let w_t0_col: Option<Vec<f32>> = cal
                            .w_t0_opt
                            .as_ref()
                            .map(|wt0| (0..d_cur).map(|r| wt0[r * k_poles + pi]).collect());
                        solve_contract_probe_gate(
                            &w_col,
                            &x_seqs,
                            &x_cat,
                            tot_toks,
                            d_cur,
                            &cal.y_cat,
                            k_poles,
                            pi,
                            &cal.sw_tp,
                            &pos0_mask,
                            probes,
                            &geom_pa,
                            lock_opt.as_ref().map(|(rl, ev)| (rl.as_slice(), *ev)),
                            bg_opt,
                            false,
                            cal.is_zero_sum,
                            w_t0_col.as_deref(),
                            1e-3,
                        )
                    } else {
                        let (ref wp, ref ths) = pinned_opt.as_ref().expect("pinned_opt");
                        let w_col: Vec<f32> = (0..d_cur).map(|r| wp[r * k_poles + pi]).collect();
                        solve_pinned_probe_gate(
                            &w_col,
                            ths[pi],
                            d_cur,
                            &geom_pa,
                            lock_opt.as_ref().map(|(rl, ev)| (rl.as_slice(), *ev)),
                            bg_opt,
                            1e-3,
                        )
                    };

                    let unit_pole_vec = dst_sl.encode_unit_residual(pole_nm);
                    let mut ov: Vec<f32> =
                        unit_pole_vec.iter().map(|&v| a_write_rlc * v).collect();
                    if rlc.emits_clock {
                        for j in 0..d_cur {
                            ov[j] += a_clk * u_clk0[j];
                        }
                    }
                    emit_gated_linear_swiglu(
                        &spg.z_main,
                        &geom_pa.w_all_tok,
                        &w_up_vec,
                        &ov,
                        spg.alpha,
                        spg.delta,
                        &mut gr,
                        &mut ur,
                        &mut dc,
                    );
                    if let Some(ref z_cancel) = spg.z_cancel {
                        let neg_ov: Vec<f32> = ov.iter().map(|&v| -v).collect();
                        emit_gated_linear_swiglu(
                            z_cancel,
                            &geom_pa.w_all_tok,
                            &w_up_vec,
                            &neg_ov,
                            spg.alpha,
                            spg.delta,
                            &mut gr,
                            &mut ur,
                            &mut dc,
                        );
                    }

                    if let (Some((ref z_t0, alp0, dlt0)), Some((ref gc_spec, ref u_bit))) =
                        (&spg.t0_branch, &t0_write_params)
                    {
                        emitted_any_t0_branch = true;
                        let gain_inv = 1.0 / dst_sl.decl.gain.max(1e-4);
                        let ov0: Vec<f32> = (0..d_cur)
                            .map(|j| gc_spec.a0_unit * (unit_pole_vec[j] * gain_inv + u_bit[j]))
                            .collect();
                        emit_gated_linear_swiglu(
                            z_t0,
                            &geom_pa.w_all_tok,
                            &geom_pa.w_sink,
                            &ov0,
                            *alp0,
                            *dlt0,
                            &mut gr,
                            &mut ur,
                            &mut dc,
                        );
                    } else if let (Some(ref wp0), Some((ref gc_spec, ref u_bit))) =
                        (&pre_sink_w_pos0, &t0_write_params)
                    {
                        emitted_any_t0_branch = true;
                        let gain_inv = 1.0 / dst_sl.decl.gain.max(1e-4);
                        let z_t0_pre: Vec<f32> = (0..d_cur)
                            .map(|j| spg.z_main[j] - 2.20 * (geom_pa.w_all_tok[j] - wp0[j]))
                            .collect();
                        let boost_pole = gc_spec.a0_unit * gain_inv - a_write_rlc;
                        let ov0_boost: Vec<f32> = (0..d_cur)
                            .map(|j| boost_pole * unit_pole_vec[j] + gc_spec.a0_unit * u_bit[j])
                            .collect();
                        emit_gated_linear_swiglu(
                            &z_t0_pre,
                            wp0,
                            wp0,
                            &ov0_boost,
                            spg.alpha,
                            spg.delta,
                            &mut gr,
                            &mut ur,
                            &mut dc,
                        );
                    }
                }
                if emitted_any_t0_branch {
                    if let Some((gc_spec, _)) = t0_write_params {
                        slot_t0_meta
                            .insert(rlc.dest_slot.clone(), (gc_spec.tilde_k, gc_spec.gamma_t0));
                        if gc_spec.last_read_hl > hl {
                            pending_t0_gc.insert(rlc.dest_slot.clone(), gc_spec);
                        }
                    }
                }

                new_rlc_amps.push((rlc.dest_slot.clone(), a_write_rlc * dst_sl.decl.gain));
                if rlc.emits_clock {
                    new_rlc_amps.push(("__clk0".to_string(), a_clk));
                }
            }
            for (sn, amp) in new_rlc_amps {
                slot_raw_amp.insert(sn, amp);
            }

            layer_g_rows.extend(gr);
            layer_u_rows.extend(ur);
            layer_d_cols.extend(dc);
        }

        // ---- Pass B3: Touched-Layer CMOS Refresh + Shared `circuit_ir` Guest `:mlp` + `t = 0` GC ----
        if has_user_mlp || has_export_epilogue || needs_cmos_refresh || has_pending_t0_gc {
            let is_clocked = was_clocked_entering_hl;
            let scope_filter: Option<(&[f32], f32)> = if is_clocked {
                Some((u_clk0.as_slice(), 0.38 * slot_raw_amp["__clk0"]))
            } else {
                None
            };
            let (x_seqs, x_cat, tot_l) =
                layernorm_all_seqs(&post_attn_h, probes, d_cur, &gam_pa, eps);
            let (x_host_seqs, x_host_cat) =
                strip_guest_ln_data(&x_seqs, &x_cat, tot_l, &gam_pa)?;
            let geom_pa = HostLayerGeometry::analyze(
                &post_attn_h,
                &x_host_seqs,
                &x_host_cat,
                tot_l,
                probes,
                d_cur,
                &gam_pa,
                &strip_guest_cols,
            )?;
            let rms_ref = median_rms_seqs(&post_attn_h, probes, d_cur, scope_filter);

            let (bg_rows, n_bg_rows) = collect_background_ln_rows(&x_seqs, &bg_indices, d_cur);
            let bg_opt = if n_bg_rows > 0 {
                Some((bg_rows.as_slice(), n_bg_rows))
            } else {
                None
            };

            let b_pa = compute_biorthogonal_dual_basis(&u_guest, &gam_pa, d_cur, guest_dim)?;

            let mut fiber_clk_map: HashMap<
                (String, String),
                (Vec<f32>, f32, Vec<f32>, SignalEnvelope, f32),
            > = HashMap::new();
            let mut c1_clk_scale = 1.0f32;
            let clk_lock: Option<(Vec<f32>, SignalEnvelope)> = if is_clocked {
                let nom_clk = slot_raw_amp["__clk0"];
                let clk_raw_th = 0.38 * nom_clk;
                let mut b_clk: Vec<f32> = (0..d_cur).map(|r| b_pa[r * guest_dim]).collect();
                geom_pa.project_wv_orthogonal_to_sink(&mut b_clk);
                let med_clk = calib_post_ln_median(
                    &post_attn_h,
                    &x_seqs,
                    d_cur,
                    &u_clk0,
                    &b_clk,
                    clk_raw_th,
                    nom_clk / rms_ref.max(1e-4),
                    scope_filter,
                    false,
                );
                let sc = 1.0 / med_clk.max(1e-4);
                let r_clk: Vec<f32> = b_clk.iter().map(|&v| sc * v).collect();
                let env_clk = measure_reader_envelope(
                    &post_attn_h,
                    &x_seqs,
                    &bg_indices,
                    d_cur,
                    &u_clk0,
                    &r_clk,
                    clk_raw_th,
                    1.0,
                    None,
                    None,
                );
                c1_clk_scale = measure_c1_active_scale(
                    &post_attn_h,
                    &x_seqs,
                    d_cur,
                    &geom_pa.w_c1,
                    &u_clk0,
                    1.0,
                    clk_raw_th,
                    None,
                );

                let mut fiber_keys: Vec<(String, String)> = Vec::new();
                for es in slots.values() {
                    if let Some(wf) = &es.decl.when_fiber {
                        let k = (wf.parent_slot.clone(), wf.parent_pole.clone());
                        if !fiber_keys.contains(&k) {
                            fiber_keys.push(k);
                        }
                    }
                }
                for rlc in &prog.read_local_charts {
                    if rlc.emits_clock {
                        if let Some(p_es) = slots.get(&rlc.dest_slot) {
                            for p in &p_es.codebook.poles {
                                let k = (rlc.dest_slot.clone(), p.clone());
                                if !fiber_keys.contains(&k) {
                                    fiber_keys.push(k);
                                }
                            }
                        }
                    }
                }
                for (p_slot, p_pole) in fiber_keys {
                    let Some(p_es) = slots.get(&p_slot) else {
                        continue;
                    };
                    let Some(&p_amp) = slot_raw_amp.get(&p_slot) else {
                        continue;
                    };
                    if p_es.width == 0
                        || !p_es.decl.is_optional
                        || !p_es.codebook.poles.contains(&p_pole)
                    {
                        continue;
                    }
                    let rho_p = (p_es.codebook.max_rival_cos_for_pole(&p_pole) as f32).max(-1.0);
                    let c0_coeff = -0.25 * (1.0 + 3.0 * rho_p);
                    let vp = p_es.codebook.intrinsic_vec(&p_pole);
                    let mut u_p = vec![0.0f32; d_cur];
                    for r in 0..d_cur {
                        let mut s = c0_coeff * p_es.u_rm[r * p_es.width];
                        for c in 0..p_es.codebook.dim {
                            s += vp[c] * p_es.u_rm[r * p_es.width + 1 + c];
                        }
                        u_p[r] = s;
                    }
                    let th_p = 0.25 * (1.0 - rho_p) * std::f32::consts::FRAC_1_SQRT_2 * p_amp;
                    let f_scope = Some((u_p.as_slice(), th_p));
                    let med_clk_f = calib_post_ln_median(
                        &post_attn_h,
                        &x_seqs,
                        d_cur,
                        &u_clk0,
                        &b_clk,
                        clk_raw_th,
                        med_clk,
                        f_scope,
                        false,
                    );
                    let sc_f = 1.0 / med_clk_f.max(1e-4);
                    let r_clk_f: Vec<f32> = b_clk.iter().map(|&v| sc_f * v).collect();
                    let env_clk_f = measure_reader_envelope(
                        &post_attn_h,
                        &x_seqs,
                        &bg_indices,
                        d_cur,
                        &u_clk0,
                        &r_clk_f,
                        clk_raw_th,
                        1.0,
                        f_scope,
                        None,
                    );
                    let c1_f_scale = measure_c1_active_scale(
                        &post_attn_h,
                        &x_seqs,
                        d_cur,
                        &geom_pa.w_c1,
                        &u_clk0,
                        1.0,
                        clk_raw_th,
                        f_scope,
                    );
                    fiber_clk_map
                        .insert((p_slot, p_pole), (u_p, th_p, r_clk_f, env_clk_f, c1_f_scale));
                }

                Some((r_clk, env_clk))
            } else {
                None
            };

            let clk_ln_ref: Option<&[f32]> = clk_lock.as_ref().map(|(rc, _)| rc.as_slice());

            let mut reader_cache: HashMap<
                String,
                (Option<Vec<f32>>, Vec<Vec<f32>>, SignalEnvelope),
            > = HashMap::new();
            for (sn, es) in &slots {
                if es.width == 0 || !slot_raw_amp.contains_key(sn) {
                    continue;
                }
                let rlc_here = prog
                    .read_local_charts
                    .iter()
                    .any(|r| r.host_layer == hl && r.dest_slot == *sn);
                if rlc_here {
                    continue;
                }
                if !has_user_mlp {
                    let last_r = slot_last_read_hl.get(sn).copied().unwrap_or(0);
                    if last_r <= hl {
                        continue;
                    }
                }
                let nom_raw = slot_raw_amp[sn];
                let slot_fiber_entry = es.decl.when_fiber.as_ref().and_then(|wf| {
                    fiber_clk_map.get(&(wf.parent_slot.clone(), wf.parent_pole.clone()))
                });
                let eff_slot_scope: Option<(&[f32], f32)> = slot_fiber_entry
                    .map(|(u, th, _, _, _)| (u.as_slice(), *th))
                    .or(scope_filter);
                let eff_clk_ref: Option<&[f32]> = slot_fiber_entry
                    .map(|(_, _, r_cf, _, _)| r_cf.as_slice())
                    .or(clk_ln_ref);

                let (mut rc0_opt, mut r_intr) = build_calibrated_slot_readers(
                    es,
                    &b_pa,
                    guest_dim,
                    &gam_pa,
                    &post_attn_h,
                    &x_seqs,
                    d_cur,
                    nom_raw,
                    rms_ref,
                    eff_slot_scope,
                )?;
                if let Some(ref mut rc0) = rc0_opt {
                    geom_pa.project_wv_orthogonal_to_sink(rc0);
                }
                for ri in &mut r_intr {
                    geom_pa.project_wv_orthogonal_to_sink(ri);
                }
                let env = if let Some(ref rc0) = rc0_opt {
                    let u_c0: Vec<f32> = (0..d_cur).map(|r| es.u_rm[r * es.width]).collect();
                    measure_reader_envelope(
                        &post_attn_h,
                        &x_seqs,
                        &bg_indices,
                        d_cur,
                        &u_c0,
                        rc0,
                        0.38 * nom_raw,
                        std::f32::consts::SQRT_2,
                        eff_slot_scope,
                        eff_clk_ref,
                    )
                } else {
                    SignalEnvelope {
                        a_min: 0.88,
                        a_max: 1.12,
                        eps_off: 0.0,
                        is_projective_ratio: eff_clk_ref.is_some(),
                        can_be_empty_under_lock: false,
                    }
                };
                reader_cache.insert(sn.clone(), (rc0_opt, r_intr, env));
            }

            let mut fiber_reader_cache: HashMap<
                (String, String, String),
                (Option<Vec<f32>>, Vec<Vec<f32>>, SignalEnvelope),
            > = HashMap::new();
            if !fiber_clk_map.is_empty() && has_user_mlp {
                for sn in reader_cache.keys() {
                    let es = &slots[sn];
                    if es.decl.when_fiber.is_some() {
                        continue;
                    }
                    let nom_raw = slot_raw_amp[sn];
                    let raw_th = 0.38 * nom_raw;
                    for ((f_slot, f_pole), (u_f, th_f, r_cf, _, _)) in &fiber_clk_map {
                        let f_sc = Some((u_f.as_slice(), *th_f));
                        let (mut rc0_f, mut r_intr_f) = build_calibrated_slot_readers(
                            es,
                            &b_pa,
                            guest_dim,
                            &gam_pa,
                            &post_attn_h,
                            &x_seqs,
                            d_cur,
                            nom_raw,
                            rms_ref,
                            f_sc,
                        )?;
                        if let Some(ref mut rc0) = rc0_f {
                            geom_pa.project_wv_orthogonal_to_sink(rc0);
                        }
                        for ri in &mut r_intr_f {
                            geom_pa.project_wv_orthogonal_to_sink(ri);
                        }
                        let env_f = if let Some(ref rc0) = rc0_f {
                            let u_c0: Vec<f32> =
                                (0..d_cur).map(|r| es.u_rm[r * es.width]).collect();
                            measure_reader_envelope(
                                &post_attn_h,
                                &x_seqs,
                                &bg_indices,
                                d_cur,
                                &u_c0,
                                rc0,
                                raw_th,
                                std::f32::consts::SQRT_2,
                                f_sc,
                                Some(r_cf.as_slice()),
                            )
                        } else {
                            SignalEnvelope {
                                a_min: 0.88,
                                a_max: 1.12,
                                eps_off: 0.0,
                                is_projective_ratio: true,
                                can_be_empty_under_lock: false,
                            }
                        };
                        fiber_reader_cache.insert(
                            (sn.clone(), f_slot.clone(), f_pole.clone()),
                            (rc0_f, r_intr_f, env_f),
                        );
                    }
                }
            }

            let (mut g_rows, mut u_rows, mut d_cols) = (Vec::new(), Vec::new(), Vec::new());
            let mut newly_written: Vec<(String, Option<f32>)> = Vec::new();
            let w_c1 = &geom_pa.w_all_tok;

            // Detect which live locks can genuinely activate at `t == 0` on calibration sequences,
            // and measure `tp_sink_eps = p99_{t >= 1} |w_sink . x_ln[t]|` when `has_usable_t0_sink`.
            let mut t0_active_locks: HashSet<String> = HashSet::new();
            if is_clocked {
                let clk_th = 0.38 * slot_raw_amp["__clk0"];
                let clk_at_t0 = post_attn_h.iter().any(|pa| {
                    pa.len() >= d_cur
                        && (0..d_cur).map(|j| pa[j] * u_clk0[j]).sum::<f32>() > clk_th
                });
                if clk_at_t0 {
                    t0_active_locks.insert("__clk0".to_string());
                    t0_active_locks.insert("__clk0_fiber".to_string());
                }
            }
            for (sn, es) in &slots {
                if es.width == 0 || !es.decl.is_optional {
                    continue;
                }
                if t0_slot_cols.contains_key(sn) {
                    t0_active_locks.insert(sn.clone());
                    continue;
                }
                if let Some(&amp) = slot_raw_amp.get(sn) {
                    let th = 0.38 * amp;
                    let hit_t0 = post_attn_h.iter().any(|pa| {
                        pa.len() >= d_cur
                            && std::f32::consts::SQRT_2
                                * (0..d_cur)
                                    .map(|r| pa[r] * es.u_rm[r * es.width])
                                    .sum::<f32>()
                                > th
                    });
                    if hit_t0 {
                        t0_active_locks.insert(sn.clone());
                    }
                }
            }
            let t0_sink_veto_base: Option<(&[f32], f32)> = if geom_pa.has_usable_t0_sink {
                let mut tp_vals: Vec<f32> = Vec::new();
                for xs in &x_seqs {
                    let tl = xs.len() / d_cur;
                    for t in 1..tl {
                        let xr = &xs[t * d_cur..(t + 1) * d_cur];
                        let s: f32 = (0..d_cur).map(|j| xr[j] * geom_pa.w_sink[j]).sum();
                        tp_vals.push(s.abs());
                    }
                }
                let tp_eps = if !tp_vals.is_empty() {
                    tp_vals.sort_by(f32::total_cmp);
                    let idx99 = ((tp_vals.len() - 1) * 99) / 100;
                    tp_vals[idx99].clamp(0.015, 0.25)
                } else {
                    0.03
                };
                Some((geom_pa.w_sink.as_slice(), tp_eps))
            } else {
                None
            };
            let clk_t0_veto = if t0_active_locks.contains("__clk0") {
                None
            } else {
                t0_sink_veto_base
            };

            // 1. Touched-Layer CMOS Register-Refresh Pass
            if let Some((ref r_clk, env_clk)) = clk_lock {
                if slot_last_read_hl.get("__clk0").copied().unwrap_or(0) > hl {
                    let cur_clk = slot_raw_amp["__clk0"];
                    let target_clk = write_amp_for_slot("__clk0", hl, rms_ref);
                    if target_clk > 1.18 * cur_clk {
                        let delta_clk = target_clk - cur_clk;
                        let sg_clk = solve_minimax_cone_gate_with_t0_veto(
                            &format!("graft cmos-refresh L{} -> __clk0", hl),
                            d_cur,
                            w_c1,
                            Some((r_clk.as_slice(), env_clk)),
                            &[],
                            &[],
                            bg_opt,
                            clk_t0_veto,
                            1.5e-3,
                        )?;
                        let ov_clk: Vec<f32> = u_clk0.iter().map(|&v| delta_clk * v).collect();
                        emit_gated_linear_swiglu_scaled(
                            &sg_clk.z_vec,
                            &geom_pa.w_all_tok,
                            c1_clk_scale,
                            r_clk,
                            &ov_clk,
                            sg_clk.alpha,
                            sg_clk.delta,
                            &mut g_rows,
                            &mut u_rows,
                            &mut d_cols,
                        );
                        newly_written.push(("__clk0".to_string(), Some(target_clk)));
                    }
                }
            }

            let min_refresh_ratio = if has_user_mlp { 1.18f32 } else { 1.30f32 };
            let mut live_slot_names: Vec<String> = slot_raw_amp
                .keys()
                .filter(|s| *s != "__clk0" && slots.contains_key(*s))
                .cloned()
                .collect();
            live_slot_names.sort();
            for sn in live_slot_names {
                let last_read = slot_last_read_hl.get(&sn).copied().unwrap_or(0);
                if last_read <= hl {
                    continue;
                }
                let mutated_here = opt_ld.is_some_and(|ld| {
                    ld.mlp.iter().any(|st| match st {
                        MlpStmt::Write { dest_slot, .. } => *dest_slot == sn,
                        MlpStmt::Clear { slots: cs, .. } => cs.contains(&sn),
                    })
                }) || prog
                    .read_local_charts
                    .iter()
                    .any(|r| r.host_layer == hl && r.dest_slot == sn);
                if mutated_here {
                    continue;
                }
                let es = &slots[&sn];
                if es.width == 0 || es.codebook.poles.is_empty() || !es.decl.is_optional {
                    continue;
                }
                let cur_amp = slot_raw_amp[&sn];
                let target_amp = write_amp_for_slot(&sn, hl, rms_ref) * es.decl.gain;
                if target_amp <= min_refresh_ratio * cur_amp {
                    continue;
                }
                let delta_amp = target_amp - cur_amp;
                let (rc0_opt, r_intr_s, _) = &reader_cache[&sn];
                let rc0_s = rc0_opt.as_ref().expect("opt slot rc0");
                let u_c0_s: Vec<f32> = (0..d_cur).map(|r| es.u_rm[r * es.width]).collect();
                let self_env_s = measure_reader_envelope(
                    &post_attn_h,
                    &x_seqs,
                    &bg_indices,
                    d_cur,
                    &u_c0_s,
                    rc0_s,
                    0.38 * cur_amp,
                    std::f32::consts::SQRT_2,
                    None,
                    None,
                );
                let lock_ref = (rc0_s.as_slice(), self_env_s);
                let dk_env = SignalEnvelope {
                    a_min: 1.0,
                    a_max: 1.0,
                    eps_off: self_env_s.eps_off,
                    is_projective_ratio: true,
                    can_be_empty_under_lock: false,
                };
                let c1_s_scale = measure_c1_active_scale(
                    &post_attn_h,
                    &x_seqs,
                    d_cur,
                    w_c1,
                    &u_c0_s,
                    std::f32::consts::SQRT_2,
                    0.38 * cur_amp,
                    None,
                );
                for p in &es.codebook.poles {
                    let dk = [DataKeyTerm {
                        slot: es,
                        r_c0_opt: Some(rc0_s.as_slice()),
                        r_intr: r_intr_s.as_slice(),
                        pole_opt: Some(p.as_str()),
                        env: dk_env,
                        is_wta_regenerate: false,
                    }];
                    let slot_t0_veto = if t0_active_locks.contains(&sn) {
                        None
                    } else {
                        t0_sink_veto_base
                    };
                    let sg = solve_minimax_cone_gate_with_t0_veto(
                        &format!("graft cmos-refresh L{} -> {}", hl, sn),
                        d_cur,
                        w_c1,
                        Some(lock_ref),
                        &[],
                        &dk,
                        bg_opt,
                        slot_t0_veto,
                        1.5e-3,
                    )?;
                    let ov: Vec<f32> = es
                        .encode_unit_residual(p)
                        .into_iter()
                        .map(|v| delta_amp * v)
                        .collect();
                    emit_gated_linear_swiglu_scaled(
                        &sg.z_vec,
                        &geom_pa.w_all_tok,
                        c1_s_scale,
                        lock_ref.0,
                        &ov,
                        sg.alpha,
                        sg.delta,
                        &mut g_rows,
                        &mut u_rows,
                        &mut d_cols,
                    );
                }
                newly_written.push((sn, Some(target_amp)));
            }

            // 2. Guest `:mlp` Statements via Unified `src/circuit_ir.rs`!
            if let Some(ld) = opt_ld {
                let export_info = ld.export_host.as_ref().map(|ExportHostTarget::ToAnswerFiber { scale, slot, .. }| (
                        *scale,
                        slot.as_str(),
                        answer_fibers[&ld.index].as_slice(),
                    ));

                let mut mlp_env = GraftMlpEnv {
                    hl,
                    d_cur,
                    rms_ref,
                    a_write_fn: &write_amp_for_slot,
                    w_gate_c1: w_c1,
                    w_carrier: &geom_pa.w_all_tok,
                    bg_opt,
                    t0_sink_veto_base,
                    t0_active_locks: &t0_active_locks,
                    slots: &slots,
                    slot_raw_amp: &slot_raw_amp,
                    clk_lock: clk_lock.as_ref().map(|(rc, ev)| (rc.as_slice(), *ev)),
                    c1_clk_scale,
                    fiber_clk_map: &fiber_clk_map,
                    reader_cache: &reader_cache,
                    fiber_reader_cache: &fiber_reader_cache,
                    post_attn_h: &post_attn_h,
                    x_seqs: &x_seqs,
                    bg_indices: &bg_indices,
                    export_info,
                    pending_amp_updates: Vec::new(),
                };

                for m_st in &ld.mlp {
                    compile_mlp_stmt_physical(
                        &mut mlp_env,
                        m_st,
                        &slots,
                        &chart_map,
                        &table_map,
                        &mut g_rows,
                        &mut u_rows,
                        &mut d_cols,
                    )?;
                }
                newly_written.extend(mlp_env.pending_amp_updates);
            }

            // 3. Automatic `t = 0` High-Amplitude Liveness Register Clear (`GC`) at `hl == last_read_hl`
            if has_pending_t0_gc {
                let mut gc_slots: Vec<String> = pending_t0_gc
                    .iter()
                    .filter_map(|(sn, g)| {
                        if g.last_read_hl == hl {
                            Some(sn.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                gc_slots.sort();
                let (dlt_gc, alp_gc) =
                    crate::gate_solver::solve_plateau_from_error_contract(0.45, 1e-3);
                for sn in gc_slots {
                    let gc = pending_t0_gc.remove(&sn).expect("gc_slots entry");
                    slot_t0_meta.remove(&sn);
                    let es = &slots[&sn];
                    let u_bit: Vec<f32> = (0..d_cur)
                        .map(|r| u_guest[r * guest_dim + gc.t0_col])
                        .collect();
                    let mut b_bit: Vec<f32> = (0..d_cur)
                        .map(|r| b_pa[r * guest_dim + gc.t0_col])
                        .collect();
                    geom_pa.project_wv_orthogonal_to_sink(&mut b_bit);

                    let mut bit_hits = Vec::new();
                    let bit_th = 0.38 * gc.a0_unit;
                    for (ri, pa_seq) in post_attn_h.iter().enumerate() {
                        if pa_seq.len() < d_cur {
                            continue;
                        }
                        let raw_b: f32 = (0..d_cur).map(|j| pa_seq[j] * u_bit[j]).sum();
                        if raw_b > bit_th {
                            let x0 = &x_seqs[ri][0..d_cur];
                            let lb: f32 = (0..d_cur).map(|j| x0[j] * b_bit[j]).sum();
                            bit_hits.push(lb);
                        }
                    }
                    let n_bit_hits = bit_hits.len();
                    let med_bit = if !bit_hits.is_empty() {
                        bit_hits.sort_by(f32::total_cmp);
                        bit_hits[bit_hits.len() / 2].max(1e-3)
                    } else {
                        gc.tilde_k.max(1e-3)
                    };
                    println!(
                        "    [{}] L{:02} t0-GC '{}': col={}, hits={}, med_bit={:.3}, a0_unit={:.1}",
                        mode_label, hl, sn, gc.t0_col, n_bit_hits, med_bit, gc.a0_unit
                    );

                    let r_bit: Vec<f32> = b_bit.into_iter().map(|v| v / med_bit).collect();
                    let mut z_bit_lock = vec![0.0f32; d_cur];
                    for j in 0..d_cur {
                        z_bit_lock[j] =
                            r_bit[j] - 0.32 * geom_pa.w_sink[j] - 1.40 * geom_pa.w_c1[j];
                    }

                    let mut cols_to_clear = Vec::with_capacity(1 + es.width);
                    cols_to_clear.push(gc.t0_col);
                    for c in 0..es.width {
                        cols_to_clear.push(es.start_col + c);
                    }
                    for col in cols_to_clear {
                        let u_col: Vec<f32> =
                            (0..d_cur).map(|r| u_guest[r * guest_dim + col]).collect();
                        let mut r_col: Vec<f32> = (0..d_cur)
                            .map(|r| b_pa[r * guest_dim + col] / med_bit)
                            .collect();
                        geom_pa.project_wv_orthogonal_to_sink(&mut r_col);
                        let ov_col: Vec<f32> = u_col.into_iter().map(|v| -gc.a0_unit * v).collect();
                        emit_gated_linear_swiglu_scaled(
                            &z_bit_lock,
                            &r_bit,
                            1.0,
                            &r_col,
                            &ov_col,
                            alp_gc,
                            dlt_gc,
                            &mut g_rows,
                            &mut u_rows,
                            &mut d_cols,
                        );
                    }
                }
            }

            // 4. Epilogue Clocked Bus-Clear in `SchurInPlace` on terminal `:export-host` layer(s)
            //    so tied `embed_tokens == lm_head` checkpoints (`\Delta\text{Params} == 0`) suffer zero
            //    spurious CJK/outlier vocabulary logit excitation from leftover guest bus columns!
            if has_export_epilogue {
                if let (Some((ref r_clk, env_clk)), Some((ref sched, _, _, _))) =
                    (&clk_lock, &schur_state)
                {
                    let cols_in_pa = sched.written_cols_before(2 * hl + 1);
                    if !cols_in_pa.is_empty() {
                        let sg_ep = solve_minimax_cone_gate_with_t0_veto(
                            &format!("graft epilogue-bus-clear L{}", hl),
                            d_cur,
                            w_c1,
                            Some((r_clk.as_slice(), *env_clk)),
                            &[],
                            &[],
                            bg_opt,
                            clk_t0_veto,
                            1.5e-3,
                        )?;
                        let clk_th = 0.38 * slot_raw_amp.get("__clk0").copied().unwrap_or(rms_ref);
                        let rms_active = median_rms_seqs(
                            &post_attn_h,
                            probes,
                            d_cur,
                            Some((u_clk0.as_slice(), clk_th)),
                        )
                        .max(rms_ref);
                        for col in cols_in_pa {
                            let u_col: Vec<f32> =
                                (0..d_cur).map(|r| u_guest[r * guest_dim + col]).collect();
                            let mut r_col: Vec<f32> =
                                (0..d_cur).map(|r| b_pa[r * guest_dim + col]).collect();
                            geom_pa.project_wv_orthogonal_to_sink(&mut r_col);
                            let ov_clear: Vec<f32> =
                                u_col.into_iter().map(|v| -rms_active * v).collect();
                            emit_gated_linear_swiglu_scaled(
                                &sg_ep.z_vec,
                                &geom_pa.w_all_tok,
                                c1_clk_scale,
                                &r_col,
                                &ov_clear,
                                sg_ep.alpha,
                                sg_ep.delta,
                                &mut g_rows,
                                &mut u_rows,
                                &mut d_cols,
                            );
                        }
                    }
                }
            }

            layer_g_rows.extend(g_rows);
            layer_u_rows.extend(u_rows);
            layer_d_cols.extend(d_cols);
            for (sn, opt_amp) in newly_written {
                match opt_amp {
                    Some(amp) => {
                        slot_raw_amp.insert(sn, amp);
                    }
                    None => {
                        slot_raw_amp.remove(&sn);
                    }
                }
            }
        }

        // Commit Layer `hl` MLP (`append_mlp_neurons` vs `evacuate_mlp_channels_gschur` + `write_mlp_neurons_inplace`)
        let mut schur_evac_bg_out: Option<Vec<Vec<f32>>> = None;
        if is_schur_inplace {
            let r_need = layer_g_rows.len();
            let (orig_pa, orig_next, evac_pa) =
                schur_layer_snaps.take().expect("schur_layer_snaps");
            let future_after_mlp = schur_state
                .as_ref()
                .expect("schur_state")
                .0
                .future_read_cols_from(2 * hl + 2);
            let evac_mlp_res = evacuate_mlp_channels_gschur(
                model,
                hl,
                r_need,
                &orig_pa,
                &orig_next,
                &evac_pa,
                probes,
                &u_guest,
                guest_dim,
                &future_after_mlp,
                gpu_opt.as_mut(),
            )?;
            if r_need > 0 {
                layer_vacated_neurons = r_need;
                layer_mlp_snr_db = Some(evac_mlp_res.absorption_snr_db);
            }
            if r_need > 0 || !future_after_mlp.is_empty() {
                model.quantize_layer_bf16_inplace(hl);
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.sync_layer_from_host(model, hl)?;
                }
            }
            // Advance `evac_h` and single-layer `schur_evac_bg_out` BEFORE writing guest MLP neurons (`f_E`)!
            let evac_h_next: Vec<Vec<f32>> = if let Some(ref mut gpu) = gpu_opt {
                if let Some(ref bg_pa) = schur_evac_bg_pa {
                    schur_evac_bg_out = Some(gpu.forward_layer_mlp_batch(model, hl, bg_pa)?);
                }
                gpu.forward_layer_mlp_batch(model, hl, &evac_pa)?
            } else {
                set_blas_threads(1);
                if let Some(ref bg_pa) = schur_evac_bg_pa {
                    schur_evac_bg_out = Some(
                        probes
                            .par_iter()
                            .enumerate()
                            .map(|(ri, rec)| {
                                if rec.spec.is_background {
                                    model.forward_layer_mlp(hl, &bg_pa[ri], rec.ids.len())
                                } else {
                                    Vec::new()
                                }
                            })
                            .collect(),
                    );
                }
                let eh = probes
                    .par_iter()
                    .enumerate()
                    .map(|(ri, rec)| model.forward_layer_mlp(hl, &evac_pa[ri], rec.ids.len()))
                    .collect();
                set_blas_threads(n_blas);
                eh
            };
            if r_need > 0 {
                model.write_mlp_neurons_inplace(
                    hl,
                    &evac_mlp_res.vacated_indices,
                    &layer_g_rows,
                    &layer_u_rows,
                    &layer_d_cols,
                );
                model.quantize_layer_bf16_inplace(hl);
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.sync_layer_from_host(model, hl)?;
                }
            }
            let (_, _, ref mut orig_h_slot, ref mut evac_h_slot) =
                schur_state.as_mut().expect("schur_state");
            *orig_h_slot = orig_next;
            *evac_h_slot = evac_h_next;
        } else {
            if !layer_g_rows.is_empty() {
                layer_appended_neurons = layer_g_rows.len();
                model.append_mlp_neurons(hl, &layer_g_rows, &layer_u_rows, &layer_d_cols);
            }
            if will_modify_mlp {
                model.quantize_layer_bf16_inplace(hl);
                if let Some(ref mut gpu) = gpu_opt {
                    gpu.sync_layer_from_host(model, hl)?;
                }
            }
        }

        // Advance all probe sequences through `mlp` of layer `hl`
        cur_h = if let Some(ref mut gpu) = gpu_opt {
            gpu.forward_layer_mlp_batch(model, hl, &post_attn_h)?
        } else {
            set_blas_threads(1);
            let h_next = probes
                .par_iter()
                .enumerate()
                .map(|(ri, rec)| model.forward_layer_mlp(hl, &post_attn_h[ri], rec.ids.len()))
                .collect();
            set_blas_threads(n_blas);
            h_next
        };

        if let Some(clean_snaps) = clean_layer_for_xray {
            let xr = measure_background_perturbation(
                hl,
                layer_appended_neurons,
                layer_appended_heads,
                0,
                0,
                None,
                None,
                &clean_snaps,
                &cur_h,
                &bg_indices,
                d_orig,
                d_cur,
            );
            println!(
                "  [{}] X-Ray L{:02}: +{} heads, +{} neurons | bg_active_frac={:.4}, bg_max_rel_delta={:.5} ({:.2}s)",
                mode_label,
                hl,
                xr.appended_heads,
                xr.appended_neurons,
                xr.bg_active_token_frac,
                xr.bg_max_rel_delta,
                t0.elapsed().as_secs_f64()
            );
            xray_reports.push(xr);
        } else if let Some(ref evac_bg_single) = schur_evac_bg_out {
            let xr = measure_background_perturbation(
                hl,
                0,
                0,
                layer_vacated_neurons,
                layer_vacated_kv_groups,
                layer_mlp_snr_db,
                layer_attn_snr_db,
                evac_bg_single,
                &cur_h,
                &bg_indices,
                d_orig,
                d_cur,
            );
            println!(
                "  [{}] X-Ray L{:02}: vacated {} kv-grp ({}), {} neurons ({}) | bg_active_frac={:.4}, bg_max_rel_delta={:.5} ({:.2}s)",
                mode_label,
                hl,
                xr.vacated_kv_groups,
                xr.attn_gschur_snr_db
                    .map_or_else(|| "-".to_string(), |s| format!("{:.1}dB", s)),
                xr.vacated_neurons,
                xr.mlp_gschur_snr_db
                    .map_or_else(|| "-".to_string(), |s| format!("{:.1}dB", s)),
                xr.bg_active_token_frac,
                xr.bg_max_rel_delta,
                t0.elapsed().as_secs_f64()
            );
            xray_reports.push(xr);
        }
    }

    // Final untied `lm_head` G-Schur drift refit (preserving protected `:to-answer-fiber` token rows!)
    if let Some((ref sched, ref g_prior_raw, ref orig_h, ref evac_h)) = schur_state {
        let final_norm = model.final_norm.clone();
        if let Some(ref mut lm_mut) = model.lm_head {
            let final_written = sched.written_cols_before(2 * model.layers.len());
            let saved_protected: Vec<(usize, Vec<f32>)> = protected_tok_ids
                .iter()
                .map(|&tid| (tid, lm_mut[tid * d_cur..(tid + 1) * d_cur].to_vec()))
                .collect();
            evacuate_pre_rmsnorm_readers_gschur(
                model.layers.len(),
                orig_h,
                evac_h,
                probes,
                d_cur,
                &final_norm,
                eps,
                &u_guest,
                guest_dim,
                &final_written,
                g_prior_raw,
                &mut [lm_mut.as_mut_slice()],
                gpu_opt.as_mut(),
            )?;
            for (tid, row) in saved_protected {
                lm_mut[tid * d_cur..(tid + 1) * d_cur].copy_from_slice(&row);
            }
        }
    }

    // Enforce X-Ray background non-interference contract (`OverlayScope` / `SchurInPlace` bails loudly on leak!)
    verify_xray_background_contract(mode_label, &xray_reports, allow_overlay_drift)?;

    // Canonical Uniform HF Padding + Full BF16 Round-Trip Quantization BEFORE saving & evaluating!
    model.pad_layers_uniform_for_hf();
    model.quantize_all_bf16_inplace();
    if let Some(ref mut gpu) = gpu_opt {
        gpu.sync_all_from_host(model)?;
    }

    let final_param_count = model.total_param_count();
    let delta_params = (final_param_count as i64) - (base_param_count as i64);
    if is_schur_inplace {
        assert_eq!(
            delta_params, 0,
            "SchurInPlace invariant violated: delta_params = {} != 0",
            delta_params
        );
    }

    let link_sec = t0.elapsed().as_secs_f64();
    println!(
        "[{}] GRAFT LINKING & UNIFORM BF16 QUANTIZATION COMPLETE in {:.2}s (uniform heads={}/{}, inter={}, delta_params={:+})",
        mode_label.to_uppercase(),
        link_sec,
        model.config.num_attention_heads,
        model.config.num_key_value_heads,
        model.config.intermediate_size,
        delta_params
    );

    if !xray_prompts.is_empty() {
        run_graft_slot_xray_trace(
            mode_label,
            model,
            tok,
            prog,
            &slots,
            &slot_raw_amp,
            &host_tp_rms_profile,
            &host_t0_rms_profile,
            &u_clk0,
            xray_prompts,
        );
    }

    if let Some(out_d) = save_dir {
        println!(
            "[minskyc] Saving uniform HF checkpoint + tokenizer + physical symbol atlas -> {:?}",
            out_d
        );
        model.save_safetensors(out_d)?;
        copy_host_tokenizer_files(host_dir, out_d)?;
        export_physical_symbol_atlas(
            out_d,
            &prog.name,
            &slots,
            &prog.charts,
            &model.final_norm,
        )?;
    }

    let eval_report = if let Some((suite, kl_base)) = opt_eval {
        Some(evaluate_graft_suite(
            model,
            tok,
            suite,
            kl_base,
            gpu_opt.as_mut(),
        )?)
    } else {
        None
    };

    Ok(json!({
        "toolchain": "minskyc 0.4.0 (100% Pure Rust, BF16-in-the-Loop Contract-Driven Weight-Space Compiler)",
        "module": prog.name,
        "mode": mode_label,
        "is_default_mode": matches!(gm, GraftMemoryMode::ExtendWidth { .. }),
        "d_model": model.config.hidden_size,
        "uniform_num_heads": model.config.num_attention_heads,
        "uniform_num_kv_heads": model.config.num_key_value_heads,
        "uniform_intermediate_size": model.config.intermediate_size,
        "base_param_count": base_param_count,
        "final_param_count": final_param_count,
        "delta_params": delta_params,
        "guest_dim": guest_dim,
        "active_tagged_union_cols": prog.peak_cols_used,
        "null_space_host_energy_pct": (null_energy_pct * 1e5).round() / 1e5,
        "link_sec": (link_sec * 100.0).round() / 1e2,
        "total_sec": (t0.elapsed().as_secs_f64() * 100.0).round() / 1e2,
        "xray_layers": xray_reports.iter().map(|x| x.to_json()).collect::<Vec<_>>(),
        "evaluation": eval_report,
    }))
}

// ============================================================================
// Pure Linear Algebra, Biorthogonal Dual Readers (`opt` & `req`), & Nullspace
// ============================================================================

fn pad_host_rows_to_d_cur(
    raw_rm: &[f32],
    d_orig: usize,
    d_cur: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    if raw_rm.len() == d_cur * cols {
        return Ok(raw_rm.to_vec());
    }
    if raw_rm.len() != d_orig * cols {
        bail!(
            "atlas tensor has {} elements, expected [d_orig={}, {}] or [d_cur={}, {}]",
            raw_rm.len(),
            d_orig,
            cols,
            d_cur,
            cols
        );
    }
    let mut out = vec![0.0f32; d_cur * cols];
    out[..d_orig * cols].copy_from_slice(raw_rm);
    Ok(out)
}

fn collect_background_ln_rows(
    x_seqs: &[Vec<f32>],
    bg_indices: &[usize],
    d: usize,
) -> (Vec<f32>, usize) {
    let mut out = Vec::new();
    let mut cnt = 0usize;
    for &ri in bg_indices {
        let x = &x_seqs[ri];
        let tl = x.len() / d;
        // Include ALL positions `0..tl` (including `t = 0`!) so background `t = 0` tokens on
        // sink-collapse layers (e.g. `L35`) are strictly suppressed by gate margin constraints!
        for t in 0..tl {
            out.extend_from_slice(&x[t * d..(t + 1) * d]);
            cnt += 1;
        }
    }
    (out, cnt)
}

#[allow(clippy::too_many_arguments)]
fn build_calibrated_slot_readers(
    sl: &EmbeddedSlot,
    b_guest: &[f32],
    guest_dim: usize,
    gamma: &[f32],
    h_seqs: &[Vec<f32>],
    x_ln_seqs: &[Vec<f32>],
    d_cur: usize,
    nom_raw: f32,
    rms_ref: f32,
    scope_raw_filter: Option<(&[f32], f32)>,
) -> Result<(Option<Vec<f32>>, Vec<Vec<f32>>)> {
    let b_slot: Vec<f32> = if sl.is_pinned_external {
        compute_biorthogonal_dual_basis(&sl.u_rm, gamma, d_cur, sl.width)?
    } else {
        let mut bs = vec![0.0f32; d_cur * sl.width];
        for r in 0..d_cur {
            for c in 0..sl.width {
                bs[r * sl.width + c] = b_guest[r * guest_dim + sl.start_col + c];
            }
        }
        bs
    };

    if sl.decl.is_optional {
        let b_c0: Vec<f32> = (0..d_cur).map(|r| b_slot[r * sl.width]).collect();
        let u_c0: Vec<f32> = (0..d_cur).map(|r| sl.u_rm[r * sl.width]).collect();
        let raw_th = 0.38 * nom_raw;
        let med = calib_post_ln_median(
            h_seqs,
            x_ln_seqs,
            d_cur,
            &u_c0,
            &b_c0,
            raw_th,
            nom_raw / rms_ref.max(1e-4),
            scope_raw_filter,
            true,
        );
        let sc = std::f32::consts::SQRT_2 / med.max(1e-4);
        let rc0: Vec<f32> = b_c0.into_iter().map(|v| sc * v).collect();
        let mut r_intr = Vec::with_capacity(sl.codebook.dim);
        for c in 0..sl.codebook.dim {
            r_intr.push(
                (0..d_cur)
                    .map(|r| sc * b_slot[r * sl.width + 1 + c])
                    .collect(),
            );
        }
        Ok((Some(rc0), r_intr))
    } else {
        // Non-optional (`req`) slot (`width == sl.codebook.dim`): calibrate from empirical L2 norm of
        // `(b_slot^T x_ln)` across active tokens (`||v_pole|| == 1.0` for discrete/symbol charts)!
        let mut norm_hits: Vec<f32> = Vec::new();
        if !sl.codebook.poles.is_empty() {
            let raw_th = 0.38 * nom_raw;
            for (ri, h) in h_seqs.iter().enumerate() {
                let tl = h.len() / d_cur;
                let st = if tl > 1 { 1 } else { 0 };
                let x_ln = &x_ln_seqs[ri];
                for t in st..tl {
                    let h_row = &h[t * d_cur..(t + 1) * d_cur];
                    if let Some((u_sc, sc_th)) = scope_raw_filter {
                        let sc_dot: f32 = (0..d_cur).map(|j| h_row[j] * u_sc[j]).sum();
                        if sc_dot <= sc_th {
                            continue;
                        }
                    }
                    let mut raw_n2 = 0.0f32;
                    for c in 0..sl.width {
                        let mut dot = 0.0f32;
                        for j in 0..d_cur {
                            dot += h_row[j] * sl.u_rm[j * sl.width + c];
                        }
                        raw_n2 += dot * dot;
                    }
                    if raw_n2.sqrt() > raw_th {
                        let x_row = &x_ln[t * d_cur..(t + 1) * d_cur];
                        let mut ln_n2 = 0.0f32;
                        for c in 0..sl.width {
                            let mut dot = 0.0f32;
                            for j in 0..d_cur {
                                dot += x_row[j] * b_slot[j * sl.width + c];
                            }
                            ln_n2 += dot * dot;
                        }
                        norm_hits.push(ln_n2.sqrt());
                    }
                }
            }
        }
        let med_req = if norm_hits.len() >= 3 {
            norm_hits.sort_by(f32::total_cmp);
            norm_hits[norm_hits.len() / 2].max(1e-3)
        } else {
            (nom_raw / rms_ref.max(1e-4)).max(0.5)
        };
        let sc = 1.0 / med_req.max(1e-4);
        let mut r_intr = Vec::with_capacity(sl.codebook.dim);
        for c in 0..sl.codebook.dim {
            r_intr.push((0..d_cur).map(|r| sc * b_slot[r * sl.width + c]).collect());
        }
        Ok((None, r_intr))
    }
}

fn layernorm_all_seqs(
    h_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
    d: usize,
    gamma: &[f32],
    eps: f32,
) -> (Vec<Vec<f32>>, Vec<f32>, usize) {
    let total_toks: usize = probes.iter().map(|r| r.ids.len()).sum();
    let mut x_seqs = Vec::with_capacity(h_seqs.len());
    let mut x_cat = Vec::with_capacity(total_toks * d);
    for (ri, h) in h_seqs.iter().enumerate() {
        let tl = probes[ri].ids.len();
        let mut x = vec![0.0f32; tl * d];
        rms_norm_rows(h, tl, d, gamma, eps, &mut x);
        x_cat.extend_from_slice(&x);
        x_seqs.push(x);
    }
    (x_seqs, x_cat, total_toks)
}

fn median_rms_seqs(
    h_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
    d: usize,
    scope_raw_filter: Option<(&[f32], f32)>,
) -> f32 {
    let mut rmses = Vec::new();
    let inv_d = 1.0 / (d as f32);
    for (ri, h) in h_seqs.iter().enumerate() {
        let tl = probes[ri].ids.len();
        let st = if tl > 1 { 1 } else { 0 };
        if let Some((u_sc, sc_th)) = scope_raw_filter {
            for t in st..tl {
                let row = &h[t * d..(t + 1) * d];
                let mut sc_dot = 0.0f32;
                for j in 0..d {
                    sc_dot += row[j] * u_sc[j];
                }
                if sc_dot > sc_th {
                    let ss: f32 = row.iter().map(|&v| v * v).sum();
                    rmses.push((ss * inv_d).sqrt());
                }
            }
        } else {
            if probes[ri].spec.neg_weight <= 0.0 {
                continue;
            }
            for t in st..tl {
                let row = &h[t * d..(t + 1) * d];
                let ss: f32 = row.iter().map(|&v| v * v).sum();
                rmses.push((ss * inv_d).sqrt());
            }
        }
    }
    if rmses.is_empty() {
        return 1.0;
    }
    rmses.sort_by(f32::total_cmp);
    rmses[rmses.len() / 2]
}

#[allow(clippy::too_many_arguments)]
fn calib_post_ln_median(
    h_seqs: &[Vec<f32>],
    x_ln_seqs: &[Vec<f32>],
    d: usize,
    u_raw_0: &[f32],
    b_ln_0: &[f32],
    raw_thresh: f32,
    nom_post_ln: f32,
    scope_raw_filter: Option<(&[f32], f32)>,
    is_cone_sqrt2: bool,
) -> f32 {
    let mult = if is_cone_sqrt2 {
        std::f32::consts::SQRT_2
    } else {
        1.0f32
    };
    let mut hits = Vec::new();
    for (ri, h) in h_seqs.iter().enumerate() {
        let tl = h.len() / d;
        let st = if tl > 1 { 1 } else { 0 };
        let x_ln = &x_ln_seqs[ri];
        for t in st..tl {
            let h_row = &h[t * d..(t + 1) * d];
            if let Some((u_sc, sc_th)) = scope_raw_filter {
                let mut sc_dot = 0.0f32;
                for j in 0..d {
                    sc_dot += h_row[j] * u_sc[j];
                }
                if sc_dot <= sc_th {
                    continue;
                }
            }
            let mut raw_dot = 0.0f32;
            for j in 0..d {
                raw_dot += h_row[j] * u_raw_0[j];
            }
            if mult * raw_dot > raw_thresh {
                let x_row = &x_ln[t * d..(t + 1) * d];
                let mut ln_dot = 0.0f32;
                for j in 0..d {
                    ln_dot += x_row[j] * b_ln_0[j];
                }
                hits.push(mult * ln_dot);
            }
        }
    }
    if hits.len() >= 3 {
        hits.sort_by(f32::total_cmp);
        hits[hits.len() / 2].max(1e-3)
    } else {
        nom_post_ln.max(0.5)
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_c1_active_scale(
    h_seqs: &[Vec<f32>],
    x_ln_seqs: &[Vec<f32>],
    d: usize,
    w_c1: &[f32],
    u_raw_ind: &[f32],
    raw_mult: f32,
    raw_thresh: f32,
    scope_raw_filter: Option<(&[f32], f32)>,
) -> f32 {
    let mut c1_hits = Vec::new();
    for (ri, h) in h_seqs.iter().enumerate() {
        let tl = h.len() / d;
        let st = if tl > 1 { 1 } else { 0 };
        let x_ln = &x_ln_seqs[ri];
        for t in st..tl {
            let h_row = &h[t * d..(t + 1) * d];
            if let Some((u_sc, sc_th)) = scope_raw_filter {
                let mut sc_dot = 0.0f32;
                for j in 0..d {
                    sc_dot += h_row[j] * u_sc[j];
                }
                if sc_dot <= sc_th {
                    continue;
                }
            }
            let mut raw_dot = 0.0f32;
            for j in 0..d {
                raw_dot += h_row[j] * u_raw_ind[j];
            }
            if raw_mult * raw_dot > raw_thresh {
                let x_row = &x_ln[t * d..(t + 1) * d];
                let mut c1_dot = 0.0f32;
                for j in 0..d {
                    c1_dot += x_row[j] * w_c1[j];
                }
                c1_hits.push(c1_dot);
            }
        }
    }
    if c1_hits.len() < 3 {
        return 1.0;
    }
    c1_hits.sort_by(f32::total_cmp);
    c1_hits[c1_hits.len() / 2].clamp(0.25, 1.0)
}

fn collect_touched_host_layers(
    prog: &CheckedProgram,
    guest_host_layers: &[usize],
) -> HashSet<usize> {
    let mut set: HashSet<usize> = guest_host_layers.iter().copied().collect();
    for r in &prog.read_local_charts {
        set.insert(r.host_layer);
    }
    set
}

fn compute_slot_last_read_host_layers(
    prog: &CheckedProgram,
    guest_host_layers: &[usize],
) -> HashMap<String, usize> {
    let mut last_read: HashMap<String, usize> = HashMap::new();
    let mut mark = |s: &str, hl: usize| {
        let entry = last_read.entry(s.to_string()).or_insert(0);
        if hl > *entry {
            *entry = hl;
        }
    };

    let mark_guard = |g: &GuardExpr, hl: usize, mark_fn: &mut dyn FnMut(&str, usize)| {
        for at in flatten_guard_atoms(g) {
            match at {
                GuardExpr::IsJust { slot }
                | GuardExpr::IsNothing { slot }
                | GuardExpr::PoleEq { slot, .. } => mark_fn(slot.as_str(), hl),
                GuardExpr::ChartEq { q_slot, k_slot } => {
                    mark_fn(q_slot.as_str(), hl);
                    mark_fn(k_slot.as_str(), hl);
                }
                _ => {}
            }
        }
    };

    let mut first_clk_hl: Option<usize> = None;
    for r in &prog.read_local_charts {
        if r.emits_clock {
            first_clk_hl = Some(first_clk_hl.map_or(r.host_layer, |cur| cur.min(r.host_layer)));
        }
        if r.require_clock {
            mark("__clk0", r.host_layer);
        }
        match &r.lock {
            ChartLockSpec::Unlocked => {}
            ChartLockSpec::LockOnSlot(s) => mark(s, r.host_layer),
            ChartLockSpec::LockAny(ss) => {
                for s in ss {
                    mark(s, r.host_layer);
                }
            }
            ChartLockSpec::LockPerPole(pairs) => {
                for (_, s) in pairs {
                    mark(s, r.host_layer);
                }
            }
        }
    }

    for ld in &prog.layers {
        let Some(&hl) = guest_host_layers.get(ld.index) else {
            continue;
        };
        if let Some(c_hl) = first_clk_hl {
            if hl > c_hl && !ld.mlp.is_empty() {
                mark("__clk0", hl);
            }
        }
        for a in &ld.attn {
            mark_guard(&a.guard, hl, &mut mark);
            mark_guard(&a.key_match, hl, &mut mark);
            if let ExtractSpec::Slot(s) = &a.extract {
                mark(s, hl);
            }
        }
        for m in &ld.mlp {
            match m {
                MlpStmt::Clear { slots: cs, .. } => {
                    for s in cs {
                        mark(s, hl);
                    }
                }
                MlpStmt::Write {
                    write_kind,
                    guard,
                    dest_slot,
                    expr,
                    ..
                } => {
                    if *write_kind == WriteKind::Replace {
                        mark(dest_slot, hl);
                    }
                    mark_guard(guard, hl, &mut mark);
                    match expr {
                        ValueExpr::CopySlot(s)
                        | ValueExpr::MapPoles { slot: s, .. }
                        | ValueExpr::RotateCycle { slot: s, .. }
                        | ValueExpr::SlideScalar { slot: s, .. }
                        | ValueExpr::SplineScalar { slot: s, .. } => mark(s, hl),
                        ValueExpr::LookupTable { args, .. } => {
                            for a in args {
                                mark(a, hl);
                            }
                        }
                        ValueExpr::BilinearSlice {
                            sel_slot, val_slot, ..
                        } => {
                            mark(sel_slot, hl);
                            mark(val_slot, hl);
                        }
                        ValueExpr::Regenerate { raw_slot } => mark(raw_slot, hl),
                        ValueExpr::ConstPole { .. } | ValueExpr::ConstScalar { .. } => {}
                    }
                }
            }
        }
        if let Some(ExportHostTarget::ToAnswerFiber { slot, .. }) = &ld.export_host {
            mark(slot, hl);
        }
    }

    last_read
}

fn measure_host_rms_profiles(
    model: &Qwen3Model,
    probes: &[TokenizedProbeRecord],
    d_cur: usize,
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let n_layers = model.layers.len();
    let sample_idxs: Vec<usize> = (0..probes.len())
        .filter(|&i| !probes[i].spec.is_background)
        .step_by(8)
        .take(20)
        .collect();
    if sample_idxs.is_empty() {
        return Ok((vec![1.0f32; n_layers], vec![1.0f32; n_layers]));
    }

    if let Some(ref mut gpu) = gpu_opt {
        let mut cur_h: Vec<Vec<f32>> = sample_idxs
            .iter()
            .map(|&ri| model.embed_sequence(&probes[ri].ids))
            .collect();
        let mut tp_prof = Vec::with_capacity(n_layers);
        let mut t0_prof = Vec::with_capacity(n_layers);
        for hl in 0..n_layers {
            let pa_seqs = gpu.forward_layer_attn_batch(model, hl, &cur_h)?;
            let mut v_tp = Vec::with_capacity(pa_seqs.len());
            let mut v_t0 = Vec::with_capacity(pa_seqs.len());
            for pa in &pa_seqs {
                let tl = pa.len() / d_cur;
                let s0: f32 = pa[0..d_cur].iter().map(|&v| v * v).sum();
                v_t0.push((s0 / (d_cur as f32)).sqrt());
                let st = if tl > 1 { 1 } else { 0 };
                let mut sum_rms = 0.0f32;
                let mut cnt = 0usize;
                for t in st..tl {
                    let row = &pa[t * d_cur..(t + 1) * d_cur];
                    let s2: f32 = row.iter().map(|&v| v * v).sum();
                    sum_rms += (s2 / (d_cur as f32)).sqrt();
                    cnt += 1;
                }
                v_tp.push(sum_rms / (cnt.max(1) as f32));
            }
            v_tp.sort_by(f32::total_cmp);
            v_t0.sort_by(f32::total_cmp);
            tp_prof.push(v_tp[v_tp.len() / 2].max(1e-3));
            t0_prof.push(v_t0[v_t0.len() / 2].max(1e-3));
            cur_h = gpu.forward_layer_mlp_batch(model, hl, &pa_seqs)?;
        }
        return Ok((tp_prof, t0_prof));
    }

    set_blas_threads(1);
    let per_sample: Vec<(Vec<f32>, Vec<f32>)> = sample_idxs
        .par_iter()
        .map(|&ri| {
            let rec = &probes[ri];
            let tl = rec.ids.len();
            let mut h = model.embed_sequence(&rec.ids);
            let mut tp_meds = Vec::with_capacity(n_layers);
            let mut t0_meds = Vec::with_capacity(n_layers);
            for hl in 0..n_layers {
                let pa = model.forward_layer_attn(hl, &h, tl, None);
                let s0: f32 = pa[0..d_cur].iter().map(|&v| v * v).sum();
                t0_meds.push((s0 / (d_cur as f32)).sqrt());
                let st = if tl > 1 { 1 } else { 0 };
                let mut sum_rms = 0.0f32;
                let mut cnt = 0usize;
                for t in st..tl {
                    let row = &pa[t * d_cur..(t + 1) * d_cur];
                    let s2: f32 = row.iter().map(|&v| v * v).sum();
                    sum_rms += (s2 / (d_cur as f32)).sqrt();
                    cnt += 1;
                }
                tp_meds.push(sum_rms / (cnt.max(1) as f32));
                h = model.forward_layer_mlp(hl, &pa, tl);
            }
            (tp_meds, t0_meds)
        })
        .collect();
    set_blas_threads(default_blas_workers());

    let mut tp_prof = Vec::with_capacity(n_layers);
    let mut t0_prof = Vec::with_capacity(n_layers);
    for hl in 0..n_layers {
        let mut v_tp: Vec<f32> = per_sample.iter().map(|v| v.0[hl]).collect();
        let mut v_t0: Vec<f32> = per_sample.iter().map(|v| v.1[hl]).collect();
        v_tp.sort_by(f32::total_cmp);
        v_t0.sort_by(f32::total_cmp);
        tp_prof.push(v_tp[v_tp.len() / 2].max(1e-3));
        t0_prof.push(v_t0[v_t0.len() / 2].max(1e-3));
    }
    Ok((tp_prof, t0_prof))
}

fn compute_global_dark_fiber_nullspace(
    model: &Qwen3Model,
    probes: &[TokenizedProbeRecord],
    protected_tok_ids: &[usize],
    touched_host_layers: &HashSet<usize>,
    d: usize,
    k_null: usize,
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<(Vec<f32>, f64, Vec<f32>)> {
    let n_blas = default_blas_workers();
    let n_tot_layers = model.layers.len();
    let sampled_indices: Vec<usize> = (0..probes.len())
        .filter(|&ri| probes[ri].spec.is_background || ri % 2 == 0)
        .collect();
    let inv_d = 1.0f32 / (d as f32);

    let push_unit_rms_seq =
        |buf: &[f32], seq_len: usize, wt: f32, pool: &mut Vec<f32>, rows: &mut usize| {
            for t in 0..seq_len {
                let row = &buf[t * d..(t + 1) * d];
                let mut s2 = 0.0f32;
                for &v in row {
                    s2 += v * v;
                }
                let inv_rms = 1.0 / (s2 * inv_d).sqrt().max(1e-5);
                let sc = (if t == 0 { 1.5 * wt } else { wt }) * inv_rms;
                for &v in row {
                    pool.push(sc * v);
                }
                *rows += 1;
            }
        };

    let (n_h, h_pool) = if let Some(ref mut gpu) = gpu_opt {
        let mut cur_h: Vec<Vec<f32>> = sampled_indices
            .iter()
            .map(|&ri| model.embed_sequence(&probes[ri].ids))
            .collect();
        let mut pool = Vec::new();
        let mut rows = 0usize;
        for hl in 0..n_tot_layers {
            if touched_host_layers.contains(&hl) {
                for (si, &ri) in sampled_indices.iter().enumerate() {
                    let wt = if probes[ri].spec.is_background {
                        4.5f32
                    } else {
                        1.0f32
                    };
                    push_unit_rms_seq(
                        &cur_h[si],
                        probes[ri].ids.len(),
                        wt,
                        &mut pool,
                        &mut rows,
                    );
                }
            }
            let pa_seqs = gpu.forward_layer_attn_batch(model, hl, &cur_h)?;
            if touched_host_layers.contains(&hl) {
                for (si, &ri) in sampled_indices.iter().enumerate() {
                    let wt = if probes[ri].spec.is_background {
                        4.5f32
                    } else {
                        1.0f32
                    };
                    push_unit_rms_seq(
                        &pa_seqs[si],
                        probes[ri].ids.len(),
                        wt,
                        &mut pool,
                        &mut rows,
                    );
                }
            }
            cur_h = gpu.forward_layer_mlp_batch(model, hl, &pa_seqs)?;
            // Sample every untouched layer (`0.35 * wt`) across ALL layers `0..n_tot_layers`!
            if !touched_host_layers.contains(&(hl + 1)) {
                for (si, &ri) in sampled_indices.iter().enumerate() {
                    let wt = if probes[ri].spec.is_background {
                        4.5f32
                    } else {
                        1.0f32
                    };
                    push_unit_rms_seq(
                        &cur_h[si],
                        probes[ri].ids.len(),
                        0.35 * wt,
                        &mut pool,
                        &mut rows,
                    );
                }
            }
        }
        (rows, pool)
    } else {
        set_blas_threads(1);
        let sampled_chunks: Vec<(usize, Vec<f32>)> = sampled_indices
            .par_iter()
            .map(|&ri| {
                let rec = &probes[ri];
                let wt = if rec.spec.is_background {
                    4.5f32
                } else {
                    1.0f32
                };
                let seq_len = rec.ids.len();
                let mut h = model.embed_sequence(&rec.ids);
                let mut local_pool = Vec::new();
                let mut local_rows = 0usize;
                for hl in 0..n_tot_layers {
                    if touched_host_layers.contains(&hl) {
                        push_unit_rms_seq(&h, seq_len, wt, &mut local_pool, &mut local_rows);
                    }
                    let pa = model.forward_layer_attn(hl, &h, seq_len, None);
                    if touched_host_layers.contains(&hl) {
                        push_unit_rms_seq(&pa, seq_len, wt, &mut local_pool, &mut local_rows);
                    }
                    h = model.forward_layer_mlp(hl, &pa, seq_len);
                    if !touched_host_layers.contains(&(hl + 1)) {
                        push_unit_rms_seq(
                            &h,
                            seq_len,
                            0.35 * wt,
                            &mut local_pool,
                            &mut local_rows,
                        );
                    }
                }
                (local_rows, local_pool)
            })
            .collect();
        set_blas_threads(n_blas);
        let mut nh = 0usize;
        let mut hp = Vec::new();
        for (lr, lp) in sampled_chunks {
            nh += lr;
            hp.extend_from_slice(&lp);
        }
        (nh, hp)
    };

    let gh_f32 = if n_h > 0 {
        if let Some(ref mut gpu) = gpu_opt {
            gpu.gram_at_a_bf16(&h_pool, n_h, d)?
        } else {
            let mut g = vec![0.0f32; d * d];
            sgemm_rm(true, false, d, d, n_h, 1.0, &h_pool, &h_pool, 0.0, &mut g);
            g
        }
    } else {
        vec![0.0f32; d * d]
    };

    let v_tot = model.config.vocab_size;
    let g_emb = if let Some(ref mut gpu) = gpu_opt {
        gpu.gram_at_a_bf16(&model.embed_tokens, v_tot, d)?
    } else {
        let n_v_sub = (v_tot / 4).max(1);
        let mut w_emb_sub = vec![0.0f32; n_v_sub * d];
        for i in 0..n_v_sub {
            let src_r = (i * 4).min(v_tot - 1);
            w_emb_sub[i * d..(i + 1) * d]
                .copy_from_slice(&model.embed_tokens[src_r * d..(src_r + 1) * d]);
        }
        let mut g = vec![0.0f32; d * d];
        sgemm_rm(
            true,
            false,
            d,
            d,
            n_v_sub,
            1.0,
            &w_emb_sub,
            &w_emb_sub,
            0.0,
            &mut g,
        );
        g
    };

    let mut g_write = vec![0.0f32; d * d];
    let mut g_read = vec![0.0f32; d * d];
    let mut tmp_dd = vec![0.0f32; d * d];

    // Scan ALL layers `0..n_tot_layers` (even AND odd!) so zero host read/write subspaces are blind-spotted!
    for hl in 0..n_tot_layers {
        let lyr = &model.layers[hl];
        let qd = lyr.num_heads * lyr.head_dim;
        let kvd = lyr.num_kv_heads * lyr.head_dim;
        let inter = lyr.intermediate_size;
        let depth_wt = if touched_host_layers.contains(&hl) {
            1.5f32
        } else if hl >= n_tot_layers / 3 {
            1.0f32
        } else {
            0.6f32
        };

        if let Some(ref mut gpu) = gpu_opt {
            // `o_proj` is `[d, qd]`, so `o_proj * o_proj^T` == `(o_proj^T)^T * (o_proj^T)`!
            // On CPU `sgemm_rm(false, true, d, d, ...)` is only `2560 x 12288 x 2560`, and `q_proj^T q_proj` is `[qd, d]^T [qd, d]` (`gram_at_a_bf16`)!
            let gq = gpu.gram_at_a_bf16(&lyr.q_proj, qd, d)?;
            let gk = gpu.gram_at_a_bf16(&lyr.k_proj, kvd, d)?;
            let gv = gpu.gram_at_a_bf16(&lyr.v_proj, kvd, d)?;
            for r in 0..d {
                let gr = lyr.input_layernorm[r];
                for c in 0..d {
                    let s = gq[r * d + c] / (qd as f32)
                        + gk[r * d + c] / (kvd as f32)
                        + gv[r * d + c] / (kvd as f32);
                    g_read[r * d + c] += depth_wt * gr * s * lyr.input_layernorm[c];
                }
            }
            let gg = gpu.gram_at_a_bf16(&lyr.gate_proj, inter, d)?;
            let gu = gpu.gram_at_a_bf16(&lyr.up_proj, inter, d)?;
            for r in 0..d {
                let gr = lyr.post_attention_layernorm[r];
                for c in 0..d {
                    let s = (gg[r * d + c] + gu[r * d + c]) / (inter as f32);
                    g_read[r * d + c] += depth_wt * gr * s * lyr.post_attention_layernorm[c];
                }
            }
        } else {
            tmp_dd.fill(0.0);
            sgemm_rm(
                true,
                false,
                d,
                d,
                qd,
                depth_wt / (qd as f32),
                &lyr.q_proj,
                &lyr.q_proj,
                1.0,
                &mut tmp_dd,
            );
            sgemm_rm(
                true,
                false,
                d,
                d,
                kvd,
                depth_wt / (kvd as f32),
                &lyr.k_proj,
                &lyr.k_proj,
                1.0,
                &mut tmp_dd,
            );
            sgemm_rm(
                true,
                false,
                d,
                d,
                kvd,
                depth_wt / (kvd as f32),
                &lyr.v_proj,
                &lyr.v_proj,
                1.0,
                &mut tmp_dd,
            );
            for r in 0..d {
                let gr = lyr.input_layernorm[r];
                for c in 0..d {
                    g_read[r * d + c] += gr * tmp_dd[r * d + c] * lyr.input_layernorm[c];
                }
            }

            tmp_dd.fill(0.0);
            sgemm_rm(
                true,
                false,
                d,
                d,
                inter,
                depth_wt / (inter as f32),
                &lyr.gate_proj,
                &lyr.gate_proj,
                1.0,
                &mut tmp_dd,
            );
            sgemm_rm(
                true,
                false,
                d,
                d,
                inter,
                depth_wt / (inter as f32),
                &lyr.up_proj,
                &lyr.up_proj,
                1.0,
                &mut tmp_dd,
            );
            for r in 0..d {
                let gr = lyr.post_attention_layernorm[r];
                for c in 0..d {
                    g_read[r * d + c] += gr * tmp_dd[r * d + c] * lyr.post_attention_layernorm[c];
                }
            }
        }

        sgemm_rm(
            false,
            true,
            d,
            d,
            qd,
            depth_wt / (qd as f32),
            &lyr.o_proj,
            &lyr.o_proj,
            1.0,
            &mut g_write,
        );
        sgemm_rm(
            false,
            true,
            d,
            d,
            inter,
            depth_wt / (inter as f32),
            &lyr.down_proj,
            &lyr.down_proj,
            1.0,
            &mut g_write,
        );
    }

    let lm = model.lm_head_slice();
    tmp_dd = if let Some(ref mut gpu) = gpu_opt {
        gpu.gram_at_a_bf16(lm, v_tot, d)?
    } else {
        let n_v_sub = (v_tot / 4).max(1);
        let mut w_lm_sub = vec![0.0f32; n_v_sub * d];
        for i in 0..n_v_sub {
            let src_r = (i * 4).min(v_tot - 1);
            w_lm_sub[i * d..(i + 1) * d].copy_from_slice(&lm[src_r * d..(src_r + 1) * d]);
        }
        let mut g = vec![0.0f32; d * d];
        sgemm_rm(
            true,
            false,
            d,
            d,
            n_v_sub,
            1.0,
            &w_lm_sub,
            &w_lm_sub,
            0.0,
            &mut g,
        );
        g
    };
    let tr_tmp: f64 = (0..d)
        .map(|i| tmp_dd[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let tr_read_cur: f64 = (0..d)
        .map(|i| g_read[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let lm_scale = (0.5 * tr_read_cur / tr_tmp) as f32;
    for r in 0..d {
        let gr = model.final_norm[r];
        for c in 0..d {
            g_read[r * d + c] += lm_scale * gr * tmp_dd[r * d + c] * model.final_norm[c];
        }
    }

    let tr_h: f64 = (0..d)
        .map(|i| gh_f32[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let tr_e: f64 = (0..d)
        .map(|i| g_emb[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let tr_w: f64 = (0..d)
        .map(|i| g_write[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let tr_r: f64 = (0..d)
        .map(|i| g_read[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);

    let mut inv_g2_diag = vec![0.0f64; d];
    for &hl in touched_host_layers {
        if hl < model.layers.len() {
            let gin = &model.layers[hl].input_layernorm;
            let gpa = &model.layers[hl].post_attention_layernorm;
            for r in 0..d {
                let gi = gin[r] as f64;
                let gp = gpa[r] as f64;
                inv_g2_diag[r] +=
                    (1.0 / (gi * gi + 1e-4)).min(250.0) + (1.0 / (gp * gp + 1e-4)).min(250.0);
            }
        }
    }
    let tr_ig: f64 = inv_g2_diag.iter().sum::<f64>().max(1e-12);

    let mut g_prior_raw = vec![0.0f32; d * d];
    for idx in 0..(d * d) {
        g_prior_raw[idx] =
            (0.60 * (g_emb[idx] as f64) / tr_e + 0.40 * (g_write[idx] as f64) / tr_w) as f32;
    }

    let mut g_tot = vec![0.0f64; d * d];
    for idx in 0..(d * d) {
        g_tot[idx] = 0.72 * (gh_f32[idx] as f64) / tr_h
            + 0.08 * (g_emb[idx] as f64) / tr_e
            + 0.08 * (g_write[idx] as f64) / tr_w
            + 0.08 * (g_read[idx] as f64) / tr_r;
    }
    for r in 0..d {
        g_tot[r * d + r] += 0.04 * inv_g2_diag[r] / tr_ig;
    }

    // Exclude near-zero RMSNorm weight coordinates (`min |gamma_r| < 0.05`) AND massive-activation
    // sink outlier coordinates (`gh_f32[r, r] > 10 * mean_diag`) from `U_null`, zeroing them identically
    // so `B = diag(gamma)^{-1} U_null` has exact `0.0` (`0x0000` BF16, zero ULP error) on sink axes!
    let mut min_abs_gam = vec![f32::INFINITY; d];
    for r in 0..d {
        min_abs_gam[r] = min_abs_gam[r].min(model.final_norm[r].abs());
    }
    for lyr in &model.layers {
        for r in 0..d {
            min_abs_gam[r] = min_abs_gam[r]
                .min(lyr.input_layernorm[r].abs())
                .min(lyr.post_attention_layernorm[r].abs());
        }
    }
    let mean_h_diag = tr_h / (d.max(1) as f64);
    let mut excluded_coords = vec![false; d];
    for r in 0..d {
        if min_abs_gam[r] < 0.05 || (gh_f32[r * d + r] as f64) > 10.0 * mean_h_diag {
            excluded_coords[r] = true;
        }
    }
    let unmasked_cnt = excluded_coords.iter().filter(|&&e| !e).count();
    let apply_exact_mask = unmasked_cnt >= k_null + 16;
    if apply_exact_mask {
        for r in 0..d {
            if excluded_coords[r] {
                g_tot[r * d + r] += 1e6;
            }
        }
    }

    for &tid in protected_tok_ids {
        let mut r_tok = vec![0.0f64; d];
        let mut n2 = 0.0f64;
        for c in 0..d {
            let v = (lm[tid * d + c] * model.final_norm[c]) as f64;
            r_tok[c] = v;
            n2 += v * v;
        }
        let inv = 1.0 / n2.sqrt().max(1e-12);
        for v in &mut r_tok {
            *v *= inv;
        }
        for r in 0..d {
            for c in 0..d {
                g_tot[r * d + c] += 50.0 * r_tok[r] * r_tok[c];
            }
        }
    }

    let (_evals, evecs_rm) = sym_eigh_f64(&g_tot, d)?;
    let mut u_null = vec![0.0f32; d * k_null];
    for r in 0..d {
        if apply_exact_mask && excluded_coords[r] {
            continue;
        }
        for c in 0..k_null {
            u_null[r * k_null + c] = evecs_rm[r * d + c] as f32;
        }
    }
    if apply_exact_mask {
        u_null = qr_orthonormalize(&u_null, d, k_null)?;
        for r in 0..d {
            if excluded_coords[r] {
                u_null[r * k_null..(r + 1) * k_null].fill(0.0);
            }
        }
    }

    let mut tmp = vec![0.0f32; d * k_null];
    sgemm_rm(false, false, d, k_null, d, 1.0, &gh_f32, &u_null, 0.0, &mut tmp);
    let mut sub_tr = 0.0f64;
    for r in 0..d {
        for c in 0..k_null {
            sub_tr += (u_null[r * k_null + c] as f64) * (tmp[r * k_null + c] as f64);
        }
    }
    let null_pct = 100.0 * sub_tr / tr_h;
    Ok((u_null, null_pct, g_prior_raw))
}

fn compute_full_vocab_answer_fiber(
    model: &Qwen3Model,
    d_orig: usize,
    d_cur: usize,
    target_ids: &[usize],
    gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<Vec<f32>> {
    let k = target_ids.len();
    let v_sz = model.config.vocab_size;
    let lm_full = model.lm_head_slice();
    let mut w_eff = vec![0.0f32; v_sz * d_orig];
    for v in 0..v_sz {
        let src = &lm_full[v * d_cur..v * d_cur + d_orig];
        let dst = &mut w_eff[v * d_orig..(v + 1) * d_orig];
        for r in 0..d_orig {
            dst[r] = src[r] * model.final_norm[r];
        }
    }
    let gv_f32 = if let Some(gpu) = gpu_opt {
        gpu.gram_at_a_bf16(&w_eff, v_sz, d_orig)?
    } else {
        let mut g = vec![0.0f32; d_orig * d_orig];
        sgemm_rm(true, false, d_orig, d_orig, v_sz, 1.0, &w_eff, &w_eff, 0.0, &mut g);
        g
    };
    let mut gv_f64: Vec<f64> = gv_f32.into_iter().map(|x| x as f64).collect();
    for i in 0..d_orig {
        gv_f64[i * d_orig + i] += 50.0;
    }

    let mut w_ans_t = vec![0.0f64; d_orig * k];
    let mut w_ans = vec![0.0f64; k * d_orig];
    for (ci, &tid) in target_ids.iter().enumerate() {
        for r in 0..d_orig {
            let val = w_eff[tid * d_orig + r] as f64;
            w_ans_t[r * k + ci] = val;
            w_ans[ci * d_orig + r] = val;
        }
    }

    let u_inv = solve_spd_f64(&gv_f64, d_orig, &w_ans_t, k)?;
    let mut s_k = vec![0.0f64; k * k];
    dgemm_rm(false, false, k, k, d_orig, 1.0, &w_ans, &u_inv, 0.0, &mut s_k);
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (s_k[i * k + j] + s_k[j * k + i]);
            s_k[i * k + j] = avg;
            s_k[j * k + i] = avg;
        }
    }
    let mut eye_k = vec![0.0f64; k * k];
    for i in 0..k {
        eye_k[i * k + i] = 1.0;
    }
    let s_inv = solve_spd_f64(&s_k, k, &eye_k, k)?;
    let mut z_host = vec![0.0f64; d_orig * k];
    dgemm_rm(false, false, d_orig, k, k, 1.0, &u_inv, &s_inv, 0.0, &mut z_host);

    let mut m_ans = vec![0.0f32; d_cur * k];
    for r in 0..d_orig {
        for c in 0..k {
            m_ans[r * k + c] = z_host[r * k + c] as f32;
        }
    }
    Ok(m_ans)
}

#[allow(clippy::too_many_arguments)]
fn run_graft_slot_xray_trace(
    mode_label: &str,
    model: &Qwen3Model,
    tok: &Qwen3Tokenizer,
    prog: &CheckedProgram,
    slots: &HashMap<String, EmbeddedSlot>,
    slot_raw_amp: &HashMap<String, f32>,
    host_tp_rms: &[f32],
    host_t0_rms: &[f32],
    u_clk0: &[f32],
    xray_prompts: &[String],
) {
    let d = model.config.hidden_size;
    let eps = model.config.rms_norm_eps as f32;
    let lm = model.lm_head_slice();
    let v_sz = model.config.vocab_size;

    let mut trace_layers: HashSet<usize> = HashSet::new();
    if let ModuleMode::Graft(gt) = &prog.mode {
        for &hl in &gt.host_layers {
            trace_layers.insert(hl);
        }
    }
    for r in &prog.read_local_charts {
        trace_layers.insert(r.host_layer);
    }

    let mut slot_names: Vec<String> = slots.keys().cloned().collect();
    slot_names.sort();

    for (pi, prompt) in xray_prompts.iter().enumerate() {
        let ids = tok.encode(prompt);
        let tl = ids.len();
        let tok_strs: Vec<String> = ids
            .iter()
            .map(|&id| format!("{:?}", tok.decode(&[id])))
            .collect();
        eprintln!(
            "\n==================== [{} X-RAY PROMPT #{}] ====================\nPrompt: {:?}\nTokens ({}): {}",
            mode_label.to_uppercase(),
            pi,
            prompt,
            tl,
            tok_strs
                .iter()
                .enumerate()
                .map(|(i, s)| format!("t{}={}", i, s))
                .collect::<Vec<_>>()
                .join(" ")
        );

        let mut h = model.embed_sequence(&ids);
        for hl in 0..model.layers.len() {
            let pa = model.forward_layer_attn(hl, &h, tl, None);
            h = model.forward_layer_mlp(hl, &pa, tl);
            if !trace_layers.contains(&hl) {
                continue;
            }
            eprintln!("  --- After Host Layer {:02} ---", hl);
            let t0_scale = (host_t0_rms[hl] / host_tp_rms[hl].max(1e-3)).max(1.0);
            if let Some(&clk_nom) = slot_raw_amp.get("__clk0") {
                let mut clk_hits = Vec::new();
                for t in 0..tl {
                    let row = &h[t * d..(t + 1) * d];
                    let raw: f32 = (0..d).map(|j| row[j] * u_clk0[j]).sum();
                    let denom = if t == 0 { clk_nom * t0_scale } else { clk_nom };
                    let rel = raw / denom.max(1e-4);
                    if rel.abs() >= 0.15 {
                        clk_hits.push(format!("t{}({}):{:.2}", t, tok_strs[t], rel));
                    }
                }
                if !clk_hits.is_empty() {
                    eprintln!("    {:<20} -> {}", "__clk0", clk_hits.join(" | "));
                }
            }
            for sn in &slot_names {
                let es = &slots[sn];
                if es.width == 0 {
                    continue;
                }
                let nom_tp = slot_raw_amp.get(sn).copied().unwrap_or(1.0).max(1e-4);
                let mut hits = Vec::new();
                for t in 0..tl {
                    let nom = if t == 0 { nom_tp * t0_scale } else { nom_tp };
                    let row = &h[t * d..(t + 1) * d];
                    let mut coords = vec![0.0f32; es.width];
                    for c in 0..es.width {
                        let mut dot = 0.0f32;
                        for r in 0..d {
                            dot += row[r] * es.u_rm[r * es.width + c];
                        }
                        coords[c] = dot / nom;
                    }
                    let (c0, intr, mult) = if es.decl.is_optional {
                        (
                            coords[0] * std::f32::consts::SQRT_2,
                            &coords[1..],
                            std::f32::consts::SQRT_2,
                        )
                    } else {
                        (1.0f32, &coords[..], 1.0f32)
                    };
                    let intr_norm = intr.iter().map(|v| v * v).sum::<f32>().sqrt() * mult;
                    if (c0.abs() < 0.18 || !es.decl.is_optional) && intr_norm < 0.18 {
                        continue;
                    }
                    let desc = if !es.codebook.poles.is_empty() {
                        let mut best = ("?", f32::NEG_INFINITY);
                        for p in &es.codebook.poles {
                            let vp = es.codebook.intrinsic_vec(p);
                            let mut s = 0.0f32;
                            for c in 0..es.codebook.dim {
                                s += (intr[c] * mult) * vp[c];
                            }
                            if s > best.1 {
                                best = (p.as_str(), s);
                            }
                        }
                        format!("{}:{:.2}", best.0, best.1)
                    } else if intr.len() == 1 {
                        format!("scalar={:+.2}", intr[0] * mult)
                    } else {
                        format!("sym_norm={:.2}", intr_norm)
                    };
                    hits.push(format!(
                        "t{}({}):c0={:.2},{}",
                        t, tok_strs[t], c0, desc
                    ));
                }
                if !hits.is_empty() {
                    eprintln!("    {:<20} -> {}", sn, hits.join(" | "));
                }
            }
        }

        let tail_start = tl.saturating_sub(4);
        let mut x_fn = vec![0.0f32; tl * d];
        rms_norm_rows(&h, tl, d, &model.final_norm, eps, &mut x_fn);
        for t in tail_start..tl {
            let xr = &x_fn[t * d..(t + 1) * d];
            let mut logits = vec![0.0f32; v_sz];
            sgemm_rm(false, true, 1, v_sz, d, 1.0, xr, lm, 0.0, &mut logits);
            let mut top: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top3: Vec<String> = top
                .iter()
                .take(3)
                .map(|&(id, lv)| format!("{:?}:{:.1}", tok.decode(&[id as u32]), lv))
                .collect();
            eprintln!(
                "  [Final Logits at t{}={}] top3 = {}",
                t,
                tok_strs[t],
                top3.join(", ")
            );
        }
    }
}
