//! Generalized Schur-Complement Evacuation Engine (`src/gschur.rs`).
//!
//! Implements zero-parameter-growth (`\Delta\text{Params} == 0`) active capacity reclamation
//! across all three finite spaces of a Pre-RMSNorm + GQA + SwiGLU Transformer:
//!   1. **Def-Use-Scoped Residual Subspace Evacuation**:
//!      Projects host writers (`embed_tokens`, `o_proj`, `down_proj`) orthogonal to live future-read
//!      guest subspaces `U_F`, and evacuates active written guest subspaces `V_W = orth(diag(gamma) U_W)`
//!      from host readers (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`, untied `lm_head`)
//!      with forward-cascaded G-Schur compensation regularized by a full-vocabulary isotropic prior.
//!   2. **SwiGLU MLP Channel Evacuation (`evacuate_mlp_channels_gschur`)**:
//!      Combines empirical post-SwiGLU second moments with the exact Wick isotropic bilinear weight
//!      prior $K^{\text{Wick}}$, selects the lowest-cost channels via full-matrix inverse curvature +
//!      sequential rank-1 Optimal Brain Surgeon updates, and absorbs vacated contributions + upstream
//!      drift into surviving `down_proj` columns in closed form.
//!   3. **Tied GQA Attention Group Evacuation (`evacuate_gqa_groups_gschur`)**:
//!      Selects the lowest-cost KV-groups (`gqa_ratio * head_dim` tied `o_proj` columns per group) via
//!      Block Optimal Brain Surgeon (`tr(W_g^T W_g P_{gg}^{-1})`) and absorbs their output contribution
//!      into surviving GQA groups before writing packed multi-Q-head guest circuits in-place.

use crate::ast::*;
use crate::cuda_backend::CudaQwen3Engine;
use crate::linalg::{
    default_blas_workers, linear_f32, qr_orthonormalize, set_blas_threads, sgemm_rm, solve_spd_f64,
    spd_inv_f32,
};
use crate::probes::TokenizedProbeRecord;
use crate::qwen3::{apply_rope_in_place, rms_norm_in_place_heads, rms_norm_rows, Qwen3Model};
use crate::typecheck::flatten_guard_atoms;
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::HashMap;

/// Exact sub-layer def-use liveness schedule for guest subspace columns `0..guest_dim`.
///
/// Sub-layer timeline indices `s in 0 .. 2 * num_host_layers`:
///   - `embed_tokens` executes prior to `s = 0`,
///   - Host layer `hl` `self_attn` executes at `s = 2 * hl`,
///   - Host layer `hl` `mlp` executes at `s = 2 * hl + 1`,
///   - Final `lm_head` executes after `s = 2 * num_host_layers - 1`.
#[derive(Debug, Clone)]
pub struct DefUseSubspaceSchedule {
    pub guest_dim: usize,
    pub num_host_layers: usize,
    pub first_write_step: Vec<Option<usize>>,
    pub last_read_step: Vec<Option<usize>>,
    pub last_attn_read_step: Vec<Option<usize>>,
    pub export_host_layers: Vec<usize>,
}

impl DefUseSubspaceSchedule {
    pub fn build(
        prog: &CheckedProgram,
        gt: &GraftTarget,
        num_host_layers: usize,
        guest_dim: usize,
        slice_map: &HashMap<String, SubspaceSlice>,
        t0_slot_cols: &HashMap<String, usize>,
    ) -> Self {
        let mut first_write: Vec<Option<usize>> = vec![None; guest_dim];
        let mut last_read: Vec<Option<usize>> = vec![None; guest_dim];
        let mut last_attn_read: Vec<Option<usize>> = vec![None; guest_dim];
        let mut export_hls: Vec<usize> = Vec::new();

        let mark_write_col = |col: usize, step: usize, fw: &mut Vec<Option<usize>>| {
            if col < guest_dim {
                fw[col] = Some(fw[col].map_or(step, |prev| prev.min(step)));
            }
        };
        let mark_read_col = |col: usize, step: usize, lr: &mut Vec<Option<usize>>| {
            if col < guest_dim {
                lr[col] = Some(lr[col].map_or(step, |prev| prev.max(step)));
            }
        };

        let slot_cols = |sn: &str| -> Option<(usize, usize)> {
            let sl = slice_map.get(sn)?;
            if sl.is_pinned_external || sl.width == 0 {
                None
            } else {
                Some((sl.start_col, sl.width))
            }
        };

        let slot_when_parent: HashMap<&str, &str> = prog
            .slots
            .iter()
            .filter_map(|sd| {
                sd.when_fiber
                    .as_ref()
                    .map(|wf| (sd.name.as_str(), wf.parent_slot.as_str()))
            })
            .collect();

        let mark_write_slot = |sn: &str, step: usize, fw: &mut Vec<Option<usize>>| {
            if let Some((st, w)) = slot_cols(sn) {
                for col in st..(st + w).min(guest_dim) {
                    fw[col] = Some(fw[col].map_or(step, |prev| prev.min(step)));
                }
            }
        };

        let mark_read_slot = |sn: &str, step: usize, lr: &mut Vec<Option<usize>>| {
            if let Some((st, w)) = slot_cols(sn) {
                for col in st..(st + w).min(guest_dim) {
                    lr[col] = Some(lr[col].map_or(step, |prev| prev.max(step)));
                }
            }
            if let Some(&p_sn) = slot_when_parent.get(sn) {
                if let Some((pst, pw)) = slot_cols(p_sn) {
                    for col in pst..(pst + pw).min(guest_dim) {
                        lr[col] = Some(lr[col].map_or(step, |prev| prev.max(step)));
                    }
                }
            }
        };

        let mut first_clk_step: Option<usize> = None;
        let mut max_touched_step: usize = 0;

        for rlc in &prog.read_local_charts {
            let step = 2 * rlc.host_layer + 1;
            max_touched_step = max_touched_step.max(step);
            mark_write_slot(&rlc.dest_slot, step, &mut first_write);
            if let Some(&t0_c) = t0_slot_cols.get(&rlc.dest_slot) {
                mark_write_col(t0_c, step, &mut first_write);
            }
            if rlc.emits_clock {
                first_clk_step = Some(first_clk_step.map_or(step, |p| p.min(step)));
            }
            match &rlc.lock {
                ChartLockSpec::Unlocked => {}
                ChartLockSpec::LockOnSlot(s) => mark_read_slot(s, step, &mut last_read),
                ChartLockSpec::LockAny(ss) => {
                    for s in ss {
                        mark_read_slot(s, step, &mut last_read);
                    }
                }
                ChartLockSpec::LockPerPole(pairs) => {
                    for (_, s) in pairs {
                        mark_read_slot(s, step, &mut last_read);
                    }
                }
            }
        }

        for ld in &prog.layers {
            let Some(&hl) = gt.host_layers.get(ld.index) else {
                continue;
            };
            let s_attn = 2 * hl;
            let s_mlp = 2 * hl + 1;
            if !ld.attn.is_empty() {
                max_touched_step = max_touched_step.max(s_attn);
            }
            if !ld.mlp.is_empty() || ld.export_host.is_some() {
                max_touched_step = max_touched_step.max(s_mlp);
            }
            if ld.export_host.is_some() && !export_hls.contains(&hl) {
                export_hls.push(hl);
            }

            for a_st in &ld.attn {
                mark_write_slot(&a_st.raw_dest_slot, s_attn, &mut first_write);
                mark_write_slot(&a_st.final_dest_slot, s_attn, &mut first_write);
                for at in flatten_guard_atoms(&a_st.guard) {
                    match at {
                        GuardExpr::IsJust { slot }
                        | GuardExpr::IsNothing { slot }
                        | GuardExpr::PoleEq { slot, .. } => {
                            mark_read_slot(&slot, s_attn, &mut last_read);
                            mark_read_slot(&slot, s_attn, &mut last_attn_read);
                        }
                        GuardExpr::ChartEq { q_slot, k_slot } => {
                            mark_read_slot(&q_slot, s_attn, &mut last_read);
                            mark_read_slot(&k_slot, s_attn, &mut last_read);
                            mark_read_slot(&q_slot, s_attn, &mut last_attn_read);
                            mark_read_slot(&k_slot, s_attn, &mut last_attn_read);
                        }
                        _ => {}
                    }
                }
                for at in flatten_guard_atoms(&a_st.key_match) {
                    match at {
                        GuardExpr::IsJust { slot }
                        | GuardExpr::IsNothing { slot }
                        | GuardExpr::PoleEq { slot, .. } => {
                            mark_read_slot(&slot, s_attn, &mut last_read);
                            mark_read_slot(&slot, s_attn, &mut last_attn_read);
                            if let Some(&t0_c) = t0_slot_cols.get(&slot) {
                                mark_read_col(t0_c, s_attn, &mut last_read);
                                mark_read_col(t0_c, s_attn, &mut last_attn_read);
                            }
                        }
                        GuardExpr::ChartEq { q_slot, k_slot } => {
                            mark_read_slot(&q_slot, s_attn, &mut last_read);
                            mark_read_slot(&k_slot, s_attn, &mut last_read);
                            mark_read_slot(&q_slot, s_attn, &mut last_attn_read);
                            mark_read_slot(&k_slot, s_attn, &mut last_attn_read);
                            if let Some(&t0_c) = t0_slot_cols.get(&k_slot) {
                                mark_read_col(t0_c, s_attn, &mut last_read);
                                mark_read_col(t0_c, s_attn, &mut last_attn_read);
                            }
                        }
                        _ => {}
                    }
                }
                if let ExtractSpec::Slot(ref src) = a_st.extract {
                    mark_read_slot(src, s_attn, &mut last_read);
                    mark_read_slot(src, s_attn, &mut last_attn_read);
                }
            }

            for m_st in &ld.mlp {
                match m_st {
                    MlpStmt::Clear { slots, .. } => {
                        for s in slots {
                            mark_read_slot(s, s_mlp, &mut last_read);
                            mark_write_slot(s, s_mlp, &mut first_write);
                        }
                    }
                    MlpStmt::Write {
                        write_kind,
                        guard,
                        dest_slot,
                        expr,
                        ..
                    } => {
                        let is_exported = ld.export_host.as_ref().is_some_and(
                            |ExportHostTarget::ToAnswerFiber { slot, .. }| slot == dest_slot,
                        );
                        if !is_exported {
                            mark_write_slot(dest_slot, s_mlp, &mut first_write);
                        }
                        if *write_kind == WriteKind::Replace {
                            mark_read_slot(dest_slot, s_mlp, &mut last_read);
                        }
                        if let Some(&p_sn) = slot_when_parent.get(dest_slot.as_str()) {
                            mark_read_slot(p_sn, s_mlp, &mut last_read);
                        }
                        for at in flatten_guard_atoms(guard) {
                            match at {
                                GuardExpr::IsJust { slot }
                                | GuardExpr::IsNothing { slot }
                                | GuardExpr::PoleEq { slot, .. } => {
                                    mark_read_slot(&slot, s_mlp, &mut last_read);
                                }
                                GuardExpr::ChartEq { q_slot, k_slot } => {
                                    mark_read_slot(&q_slot, s_mlp, &mut last_read);
                                    mark_read_slot(&k_slot, s_mlp, &mut last_read);
                                }
                                _ => {}
                            }
                        }
                        match expr {
                            ValueExpr::CopySlot(s)
                            | ValueExpr::MapPoles { slot: s, .. }
                            | ValueExpr::RotateCycle { slot: s, .. }
                            | ValueExpr::SlideScalar { slot: s, .. }
                            | ValueExpr::SplineScalar { slot: s, .. } => {
                                mark_read_slot(s, s_mlp, &mut last_read);
                            }
                            ValueExpr::LookupTable { args, .. } => {
                                for a in args {
                                    mark_read_slot(a, s_mlp, &mut last_read);
                                }
                            }
                            ValueExpr::BilinearSlice {
                                sel_slot, val_slot, ..
                            } => {
                                mark_read_slot(sel_slot, s_mlp, &mut last_read);
                                mark_read_slot(val_slot, s_mlp, &mut last_read);
                            }
                            ValueExpr::Regenerate { raw_slot } => {
                                mark_read_slot(raw_slot, s_mlp, &mut last_read);
                            }
                            ValueExpr::ConstPole { .. } | ValueExpr::ConstScalar { .. } => {}
                        }
                    }
                }
            }
            if let Some(ExportHostTarget::ToAnswerFiber { slot, .. }) = &ld.export_host {
                mark_read_slot(slot, s_mlp, &mut last_read);
            }
        }

        // `t0-GC` runs at `2 * last_read_hl + 1` for every `t0`-capable `read-local-chart` slot!
        for (sn, &t0_c) in t0_slot_cols {
            let mut max_s = first_write.get(t0_c).and_then(|x| *x).unwrap_or(0);
            if let Some((st, w)) = slot_cols(sn) {
                for col in st..(st + w).min(guest_dim) {
                    if let Some(lr) = last_read[col] {
                        max_s = max_s.max(lr);
                    }
                }
            }
            let gc_hl = max_s / 2;
            let gc_step = 2 * gc_hl + 1;
            mark_read_col(t0_c, gc_step, &mut last_read);
            if let Some((st, w)) = slot_cols(sn) {
                for col in st..(st + w).min(guest_dim) {
                    mark_read_col(col, gc_step, &mut last_read);
                }
            }
        }

        // Clock column `0` (`__clk0`) and any `emits_clock` parent slot used by `fiber_clk_map`.
        if let Some(clk_fw) = first_clk_step {
            if guest_dim > 0 {
                mark_write_col(0, clk_fw, &mut first_write);
                mark_read_col(0, max_touched_step, &mut last_read);
            }
            for rlc in &prog.read_local_charts {
                if rlc.emits_clock {
                    mark_read_slot(&rlc.dest_slot, max_touched_step, &mut last_read);
                }
            }
        }

        Self {
            guest_dim,
            num_host_layers,
            first_write_step: first_write,
            last_read_step: last_read,
            last_attn_read_step: last_attn_read,
            export_host_layers: export_hls,
        }
    }

    /// Columns written strictly before `step` (active in host READER evacuation at `step`).
    pub fn written_cols_before(&self, step: usize) -> Vec<usize> {
        (0..self.guest_dim)
            .filter(|&c| self.first_write_step[c].is_some_and(|fw| fw < step))
            .collect()
    }

    /// True if host WRITER outputting prior to `min_future_step` must project orthogonal to column `col`:
    ///   1. Column `col` is read by a future Attention QK/OV circuit (`last_attn_read_step >= min_future_step`), OR
    ///   2. Column `col` is currently LIVE (`first_write_step < min_future_step <= last_read_step`).
    #[inline]
    pub fn is_col_evacuated_for_writer(&self, col: usize, min_future_step: usize) -> bool {
        let needed_for_attn = self
            .last_attn_read_step
            .get(col)
            .and_then(|x| *x)
            .is_some_and(|la| la >= min_future_step);
        let live_across_step = self
            .first_write_step
            .get(col)
            .and_then(|x| *x)
            .is_some_and(|fw| fw < min_future_step)
            && self
                .last_read_step
                .get(col)
                .and_then(|x| *x)
                .is_some_and(|lr| lr >= min_future_step);
        needed_for_attn || live_across_step
    }

    /// Active guest columns to project out of host WRITERS (`embed_tokens`, `o_proj`, `down_proj`)
    /// whose output feeds steps `>= min_future_step`.
    pub fn future_read_cols_from(&self, min_future_step: usize) -> Vec<usize> {
        (0..self.guest_dim)
            .filter(|&c| self.is_col_evacuated_for_writer(c, min_future_step))
            .collect()
    }

    /// Reorder orthonormal basis columns `u_null [d, guest_dim]` (originally sorted ascending by host
    /// eigenvalue `lambda_0 <= lambda_1 <= ...`) so that guest columns evacuated across the widest
    /// range of host writer layers receive the smallest-eigenvalue (darkest) host eigenvectors!
    pub fn permute_nullspace_by_writer_span(&self, u_null: &[f32], d: usize) -> Vec<f32> {
        assert_eq!(u_null.len(), d * self.guest_dim);
        let max_s = 2 * self.num_host_layers;
        let mut col_priority: Vec<(usize, usize)> = (0..self.guest_dim)
            .map(|c| {
                let writer_steps = (0..=max_s)
                    .filter(|&s| self.is_col_evacuated_for_writer(c, s))
                    .count();
                let reader_steps = self
                    .first_write_step[c]
                    .map_or(0, |fw| max_s.saturating_sub(fw));
                (4 * writer_steps + reader_steps, c)
            })
            .collect();
        // Sort descending by total def-use evacuation pressure, breaking ties deterministically by `c`
        col_priority.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut u_perm = vec![0.0f32; d * self.guest_dim];
        for (eig_rank, &(_, dst_col)) in col_priority.iter().enumerate() {
            for r in 0..d {
                u_perm[r * self.guest_dim + dst_col] = u_null[r * self.guest_dim + eig_rank];
            }
        }
        u_perm
    }
}

/// Extract column subset `cols` from `u_guest [d, guest_dim]` into a contiguous `[d, cols.len()]` matrix.
pub fn extract_subspace_cols(
    u_guest: &[f32],
    d: usize,
    guest_dim: usize,
    cols: &[usize],
) -> Vec<f32> {
    let k = cols.len();
    if k == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; d * k];
    for r in 0..d {
        let src_row = &u_guest[r * guest_dim..(r + 1) * guest_dim];
        let dst_row = &mut out[r * k..(r + 1) * k];
        for (ci, &col) in cols.iter().enumerate() {
            dst_row[ci] = src_row[col];
        }
    }
    out
}

/// Project row-major matrix `w_rows_d [rows, d]` so each row is orthogonal to orthonormal `u_sub [d, k]`:
/// `W <- W (I_d - U_sub U_sub^T)` (used for `embed_tokens [V, d]` and reader matrices `[q, d]`).
pub fn project_right_orthogonal_inplace(
    w_rows_d: &mut [f32],
    rows: usize,
    d: usize,
    u_sub: &[f32],
    k: usize,
) {
    if rows == 0 || d == 0 || k == 0 {
        return;
    }
    assert_eq!(w_rows_d.len(), rows * d);
    assert_eq!(u_sub.len(), d * k);
    let mut proj = vec![0.0f32; rows * k];
    sgemm_rm(false, false, rows, k, d, 1.0, w_rows_d, u_sub, 0.0, &mut proj);
    sgemm_rm(false, true, rows, d, k, -1.0, &proj, u_sub, 1.0, w_rows_d);
}

/// Project row-major writer matrix `w_d_cols [d, cols]` so its output column space is orthogonal to
/// orthonormal `u_sub [d, k]`: `W <- (I_d - U_sub U_sub^T) W` (used for `o_proj [d, qd]` & `down_proj [d, inter]`).
pub fn project_left_orthogonal_inplace(
    w_d_cols: &mut [f32],
    d: usize,
    cols: usize,
    u_sub: &[f32],
    k: usize,
) {
    if d == 0 || cols == 0 || k == 0 {
        return;
    }
    assert_eq!(w_d_cols.len(), d * cols);
    assert_eq!(u_sub.len(), d * k);
    let mut proj = vec![0.0f32; k * cols];
    sgemm_rm(true, false, k, cols, d, 1.0, u_sub, w_d_cols, 0.0, &mut proj);
    sgemm_rm(false, false, d, cols, k, -1.0, u_sub, &proj, 1.0, w_d_cols);
}

/// Construct normalized calibration token weights `omega [N]` (`sum == 1.0`) prioritizing general
/// `is_background` multigenre tokens (`70%` mass) over task template tokens (`30%` mass), while
/// bounding `t = 0` sink tokens to `10%` mass and Winsorizing extreme activation norms.
pub fn build_gschur_token_weights(
    probes: &[TokenizedProbeRecord],
    ref_out_rm: &[f32],
    out_dim: usize,
) -> Vec<f64> {
    let total_toks: usize = probes.iter().map(|r| r.ids.len()).sum();
    if total_toks == 0 {
        return Vec::new();
    }

    let mut row_n2 = vec![0.0f64; total_toks];
    let mut tp_n2_samples = Vec::with_capacity(total_toks);
    let mut cursor = 0usize;
    for rec in probes {
        let tl = rec.ids.len();
        for t in 0..tl {
            let idx = cursor + t;
            if out_dim > 0 && ref_out_rm.len() >= total_toks * out_dim {
                let sl = &ref_out_rm[idx * out_dim..(idx + 1) * out_dim];
                let mut s2 = 0.0f64;
                for &v in sl {
                    s2 += (v as f64) * (v as f64);
                }
                row_n2[idx] = s2;
                if t > 0 {
                    tp_n2_samples.push(s2);
                }
            } else {
                row_n2[idx] = 1.0;
            }
        }
        cursor += tl;
    }
    tp_n2_samples.sort_by(f64::total_cmp);
    let med_n2 = if tp_n2_samples.is_empty() {
        1.0
    } else {
        tp_n2_samples[tp_n2_samples.len() / 2].max(1e-9)
    };

    let mut bg_tp = Vec::new();
    let mut bg_t0 = Vec::new();
    let mut task_tp = Vec::new();
    let mut task_t0 = Vec::new();
    cursor = 0;
    for rec in probes {
        let tl = rec.ids.len();
        let is_bg = rec.spec.is_background;
        let keep_task = rec.spec.neg_weight > 0.0 || is_bg;
        for t in 0..tl {
            let idx = cursor + t;
            if is_bg {
                if t == 0 && tl > 1 {
                    bg_t0.push(idx);
                } else {
                    bg_tp.push(idx);
                }
            } else if keep_task {
                if t == 0 && tl > 1 {
                    task_t0.push(idx);
                } else {
                    task_tp.push(idx);
                }
            }
        }
        cursor += tl;
    }

    let mut omega = vec![0.0f64; total_toks];
    let has_bg = !(bg_tp.is_empty() && bg_t0.is_empty());
    let has_task = !(task_tp.is_empty() && task_t0.is_empty());
    let (m_bg, m_task) = match (has_bg, has_task) {
        (true, true) => (0.70, 0.30),
        (true, false) => (1.00, 0.00),
        (false, true) => (0.00, 1.00),
        (false, false) => {
            let u = 1.0 / (total_toks as f64);
            return vec![u; total_toks];
        }
    };

    let assign_group = |tp: &[usize], t0: &[usize], group_mass: f64, dst: &mut [f64]| {
        if group_mass <= 0.0 {
            return;
        }
        let (m_tp, m_t0) = match (!tp.is_empty(), !t0.is_empty()) {
            (true, true) => (0.90 * group_mass, 0.10 * group_mass),
            (true, false) => (group_mass, 0.0),
            (false, true) => (0.0, group_mass),
            (false, false) => (0.0, 0.0),
        };
        if !tp.is_empty() {
            let mut sum_w = 0.0f64;
            for &idx in tp {
                let w = 1.0 / (1.0 + row_n2[idx] / (16.0 * med_n2));
                dst[idx] = w;
                sum_w += w;
            }
            let sc = m_tp / sum_w.max(1e-18);
            for &idx in tp {
                dst[idx] *= sc;
            }
        }
        if !t0.is_empty() {
            let mut sum_w = 0.0f64;
            for &idx in t0 {
                let w = 1.0 / (1.0 + row_n2[idx] / (64.0 * med_n2));
                dst[idx] = w;
                sum_w += w;
            }
            let sc = m_t0 / sum_w.max(1e-18);
            for &idx in t0 {
                dst[idx] *= sc;
            }
        }
    };

    assign_group(&bg_tp, &bg_t0, m_bg, &mut omega);
    assign_group(&task_tp, &task_t0, m_task, &mut omega);

    let tot: f64 = omega.iter().sum();
    if tot > 0.0 {
        for w in &mut omega {
            *w /= tot;
        }
    }
    omega
}

/// Flatten and RMSNorm sequences `h_seqs` into `[total_toks, d]`.
fn flatten_rmsnorm_seqs(
    h_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
    d: usize,
    gamma: &[f32],
    eps: f32,
) -> (Vec<f32>, usize) {
    let total_toks: usize = probes.iter().map(|r| r.ids.len()).sum();
    let mut out = vec![0.0f32; total_toks * d];
    let mut off = 0usize;
    for (ri, h) in h_seqs.iter().enumerate() {
        let tl = probes[ri].ids.len();
        rms_norm_rows(h, tl, d, gamma, eps, &mut out[off * d..(off + tl) * d]);
        off += tl;
    }
    (out, total_toks)
}

/// Evacuate active written guest columns `written_cols` (`U_W`) from a group of pre-RMSNorm host
/// reader weight matrices (`[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]` or `[lm_head]`) so:
///   1. `W'_m diag(gamma) U_W == 0` identically (100% zero guest-bus -> host-reader crosstalk), and
///   2. Retained subspace `V_W^\perp` absorbs both the vacated `U_W` feature contribution and any
///      upstream evacuation drift `orig_h -> evac_h` via prior-regularized forward G-Schur compensation.
#[allow(clippy::too_many_arguments)]
pub fn evacuate_pre_rmsnorm_readers_gschur(
    hl: usize,
    orig_h_seqs: &[Vec<f32>],
    evac_h_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
    d: usize,
    gamma: &[f32],
    eps: f32,
    u_guest: &[f32],
    guest_dim: usize,
    written_cols: &[usize],
    g_prior_raw: &[f32],
    target_weights: &mut [&mut [f32]],
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<Option<f64>> {
    if target_weights.is_empty() {
        return Ok(None);
    }

    let (x_orig, n_toks) = flatten_rmsnorm_seqs(orig_h_seqs, probes, d, gamma, eps);
    if n_toks == 0 {
        return Ok(None);
    }

    let k_w = written_cols.len();
    let v_w_opt: Option<Vec<f32>> = if k_w > 0 {
        let u_w = extract_subspace_cols(u_guest, d, guest_dim, written_cols);
        let mut gamma_uw = vec![0.0f32; d * k_w];
        for r in 0..d {
            let g = gamma[r];
            for c in 0..k_w {
                gamma_uw[r * k_w + c] = g * u_w[r * k_w + c];
            }
        }
        Some(qr_orthonormalize(&gamma_uw, d, k_w)?)
    } else {
        None
    };

    let (mut x_perp, _) = flatten_rmsnorm_seqs(evac_h_seqs, probes, d, gamma, eps);
    if let Some(ref v_w) = v_w_opt {
        project_right_orthogonal_inplace(&mut x_perp, n_toks, d, v_w, k_w);
    }

    let omega = build_gschur_token_weights(probes, &x_orig, d);

    // Exact `[d, d]` weight-independent operator factorization:
    //   `T_m = (X_orig - X_perp) W_orig_m^T`
    //   `H Z = (1 - beta) X_perp^T Omega (X_orig - X_perp)`  (`Z` is `[d, d]`, NOT `[d, 19456]`!)
    //   `W'_m = W_orig_m (I_d + Z^T) (I_d - V_W V_W^T)`
    let mut diff_x = vec![0.0f32; n_toks * d];
    let mut x_omega = vec![0.0f32; n_toks * d];
    let mut x_sqrt_w = vec![0.0f32; n_toks * d];
    let mut tot_x2 = 0.0f64;
    let mut pre_dx2 = 0.0f64;

    for i in 0..n_toks {
        let wi = omega[i];
        let wif = wi as f32;
        let swi = wi.max(0.0).sqrt() as f32;
        let xo = &x_orig[i * d..(i + 1) * d];
        let xp = &x_perp[i * d..(i + 1) * d];
        let dx = &mut diff_x[i * d..(i + 1) * d];
        let dst_o = &mut x_omega[i * d..(i + 1) * d];
        let dst_s = &mut x_sqrt_w[i * d..(i + 1) * d];
        let mut sx = 0.0f64;
        let mut sdx = 0.0f64;
        for j in 0..d {
            let vo = xo[j];
            let vp = xp[j];
            let df = vo - vp;
            dx[j] = df;
            dst_o[j] = wif * vp;
            dst_s[j] = swi * vp;
            sx += (vo as f64) * (vo as f64);
            sdx += (df as f64) * (df as f64);
        }
        tot_x2 += wi * sx;
        pre_dx2 += wi * sdx;
    }

    let rel_err_pre = (pre_dx2 / tot_x2.max(1e-18)).sqrt();
    if k_w == 0 && hl > 0 && rel_err_pre < 1.5e-4 {
        return Ok(None);
    }
    if pre_dx2 <= 1e-18 {
        if let Some(ref v_w) = v_w_opt {
            for w_mut in target_weights.iter_mut() {
                let qm = w_mut.len() / d;
                project_right_orthogonal_inplace(w_mut, qm, d, v_w, k_w);
            }
        }
        return Ok(Some(99.0));
    }

    let c_cal = if let Some(ref mut gpu) = gpu_opt {
        gpu.gram_at_a_bf16(&x_sqrt_w, n_toks, d)?
    } else {
        let mut g = vec![0.0f32; d * d];
        sgemm_rm(true, false, d, d, n_toks, 1.0, &x_sqrt_w, &x_sqrt_w, 0.0, &mut g);
        g
    };
    let mut m_diff = vec![0.0f32; d * d];
    sgemm_rm(true, false, d, d, n_toks, 1.0, &x_omega, &diff_x, 0.0, &mut m_diff);

    // Transform full-vocab/weight prior `g_prior_raw` into post-RMSNorm metric & project off `V_W`
    let mut g_prior_ln = vec![0.0f32; d * d];
    for r in 0..d {
        let gr = gamma[r];
        for c in 0..d {
            g_prior_ln[r * d + c] = gr * g_prior_raw[r * d + c] * gamma[c];
        }
    }
    if let Some(ref v_w) = v_w_opt {
        project_left_orthogonal_inplace(&mut g_prior_ln, d, d, v_w, k_w);
        project_right_orthogonal_inplace(&mut g_prior_ln, d, d, v_w, k_w);
    }

    let tr_cal: f64 = (0..d).map(|i| c_cal[i * d + i] as f64).sum::<f64>().max(1e-12);
    let tr_pri: f64 = (0..d)
        .map(|i| g_prior_ln[i * d + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let beta = 0.28f64;
    let eta = 0.04f64;
    let pri_scale = beta * (tr_cal / tr_pri);
    let cal_scale = 1.0 - beta;
    let floor_diag = 1e-4 * (tr_cal / (d as f64));

    let mut h_mat = vec![0.0f64; d * d];
    let mut rhs_z = vec![0.0f64; d * d];
    for idx in 0..(d * d) {
        h_mat[idx] = cal_scale * (c_cal[idx] as f64) + pri_scale * (g_prior_ln[idx] as f64);
        rhs_z[idx] = cal_scale * (m_diff[idx] as f64);
    }
    for i in 0..d {
        let di = h_mat[i * d + i].max(0.0);
        h_mat[i * d + i] = di * (1.0 + eta) + floor_diag;
    }

    let z_f64 = solve_spd_f64(&h_mat, d, &rhs_z, d)?;

    let mut a_transfer = vec![0.0f32; d * d];
    for r in 0..d {
        for c in 0..d {
            let eye = if r == c { 1.0f32 } else { 0.0f32 };
            a_transfer[r * d + c] = eye + (z_f64[c * d + r] as f32);
        }
    }
    if let Some(ref v_w) = v_w_opt {
        project_right_orthogonal_inplace(&mut a_transfer, d, d, v_w, k_w);
    }

    for w_mut in target_weights.iter_mut() {
        let qm = w_mut.len() / d;
        let mut w_new = vec![0.0f32; qm * d];
        sgemm_rm(false, false, qm, d, d, 1.0, w_mut, &a_transfer, 0.0, &mut w_new);
        if let Some(ref v_w) = v_w_opt {
            project_right_orthogonal_inplace(&mut w_new, qm, d, v_w, k_w);
        }
        w_mut.copy_from_slice(&w_new);
    }

    // Post-transfer feature-space SNR `||X_orig||_Omega^2 / ||X_orig - X_perp A_transfer^T||_Omega^2`
    let mut x_rec = vec![0.0f32; n_toks * d];
    sgemm_rm(false, true, n_toks, d, d, 1.0, &x_perp, &a_transfer, 0.0, &mut x_rec);
    let mut post_dx2 = 0.0f64;
    for i in 0..n_toks {
        let wi = omega[i];
        let xo = &x_orig[i * d..(i + 1) * d];
        let xr = &x_rec[i * d..(i + 1) * d];
        let mut s = 0.0f64;
        for j in 0..d {
            let df = (xo[j] as f64) - (xr[j] as f64);
            s += df * df;
        }
        post_dx2 += wi * s;
    }
    let snr_db = 10.0 * (tot_x2.max(1e-18) / post_dx2.max(1e-18)).log10();
    Ok(Some(snr_db))
}

/// Result of G-Schur channel or KV-group evacuation at a host layer.
#[derive(Debug, Clone)]
pub struct EvacuationResult {
    pub vacated_indices: Vec<usize>,
    pub absorption_snr_db: f64,
}

/// Evacuate `r_need` redundant SwiGLU MLP channels in `model.layers[hl]` via Generalized Schur-Complement
/// Absorption (`G-Schur`: empirical post-SwiGLU second moment, exact Wick isotropic bilinear weight prior,
/// sequential rank-1 Optimal Brain Surgeon, and forward-cascaded Woodbury refit), leaving `r_need` zeroed
/// slots ready for in-place circuit writing (`\Delta\text{Params} == 0`).
#[allow(clippy::too_many_arguments)]
pub fn evacuate_mlp_channels_gschur(
    model: &mut Qwen3Model,
    hl: usize,
    r_need: usize,
    orig_pa_seqs: &[Vec<f32>],
    orig_mlp_out_seqs: &[Vec<f32>],
    evac_pa_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
    u_guest: &[f32],
    guest_dim: usize,
    future_read_cols: &[usize],
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<EvacuationResult> {
    let d = model.config.hidden_size;
    let eps = model.config.rms_norm_eps as f32;
    let inter = model.layers[hl].intermediate_size;
    if r_need == 0 {
        if !future_read_cols.is_empty() {
            let u_f = extract_subspace_cols(u_guest, d, guest_dim, future_read_cols);
            project_left_orthogonal_inplace(
                &mut model.layers[hl].down_proj,
                d,
                inter,
                &u_f,
                future_read_cols.len(),
            );
        }
        return Ok(EvacuationResult {
            vacated_indices: Vec::new(),
            absorption_snr_db: 99.0,
        });
    }
    if r_need * 2 > inter {
        bail!(
            "InPlaceMlpCapacityExceeded at host layer L{:02}: circuit requires {} SwiGLU neurons (> 50% of host intermediate_size {}). Split across layers or use `--mode extend`.",
            hl,
            r_need,
            inter
        );
    }

    let n_toks: usize = probes.iter().map(|r| r.ids.len()).sum();
    // 1. Assemble clean target MLP residual delta `Y_orig [n_toks, d] = orig_mlp_out - orig_pa`,
    //    projected orthogonal to `future_read_cols` (`U_F`) so surviving writers never pollute `U_F`.
    let mut y_orig = vec![0.0f32; n_toks * d];
    let mut off = 0usize;
    for (ri, rec) in probes.iter().enumerate() {
        let tl = rec.ids.len();
        let pa = &orig_pa_seqs[ri];
        let mo = &orig_mlp_out_seqs[ri];
        for idx in 0..(tl * d) {
            y_orig[off * d + idx] = mo[idx] - pa[idx];
        }
        off += tl;
    }
    let u_f_opt = if !future_read_cols.is_empty() {
        let u_f = extract_subspace_cols(u_guest, d, guest_dim, future_read_cols);
        project_right_orthogonal_inplace(&mut y_orig, n_toks, d, &u_f, future_read_cols.len());
        Some(u_f)
    } else {
        None
    };

    let omega = build_gschur_token_weights(probes, &y_orig, d);

    // 2. Compute post-SwiGLU activations `A_evac [n_toks, inter]` on `evac_pa_seqs`
    let gam_pa = model.layers[hl].post_attention_layernorm.clone();
    let (x_evac, _) = flatten_rmsnorm_seqs(evac_pa_seqs, probes, d, &gam_pa, eps);
    let mut a_evac = vec![0.0f32; n_toks * inter];
    {
        let lyr = &model.layers[hl];
        let mut up_buf = vec![0.0f32; n_toks * inter];
        linear_f32(&x_evac, n_toks, d, &lyr.gate_proj, inter, &mut a_evac);
        linear_f32(&x_evac, n_toks, d, &lyr.up_proj, inter, &mut up_buf);
        a_evac
            .par_chunks_mut(inter)
            .zip(up_buf.par_chunks(inter))
            .for_each(|(g_row, u_row)| {
                for j in 0..inter {
                    let g = g_row[j];
                    let silu = g / (1.0 + (-g).exp());
                    g_row[j] = silu * u_row[j];
                }
            });
    }

    // Weighted activations `A_sqrt_w = Omega^{1/2} A_evac` -> `C_cal [inter, inter]`
    let mut a_sqrt_w = vec![0.0f32; n_toks * inter];
    for i in 0..n_toks {
        let sw = omega[i].max(0.0).sqrt() as f32;
        let src = &a_evac[i * inter..(i + 1) * inter];
        let dst = &mut a_sqrt_w[i * inter..(i + 1) * inter];
        for j in 0..inter {
            dst[j] = sw * src[j];
        }
    }

    let c_cal = if let Some(ref mut gpu) = gpu_opt {
        gpu.gram_at_a_bf16(&a_sqrt_w, n_toks, inter)?
    } else {
        let mut g = vec![0.0f32; inter * inter];
        sgemm_rm(true, false, inter, inter, n_toks, 1.0, &a_sqrt_w, &a_sqrt_w, 0.0, &mut g);
        g
    };
    drop(a_sqrt_w);

    // 3. Exact Wick Isotropic Bilinear SwiGLU Weight Prior `K_wick [inter, inter]` (100% PSD):
    //    `K_wick[p, q] = (w_g[p].w_g[q])(w_u[p].w_u[q]) + (w_g[p].w_u[q])(w_u[p].w_g[q]) + (w_g[p].w_u[p])(w_g[q].w_u[q])`
    let k_wick = {
        let lyr = &model.layers[hl];
        let mut g_gg = vec![0.0f32; inter * inter];
        let mut g_uu = vec![0.0f32; inter * inter];
        let mut g_gu = vec![0.0f32; inter * inter];
        sgemm_rm(false, true, inter, inter, d, 1.0, &lyr.gate_proj, &lyr.gate_proj, 0.0, &mut g_gg);
        sgemm_rm(false, true, inter, inter, d, 1.0, &lyr.up_proj, &lyr.up_proj, 0.0, &mut g_uu);
        sgemm_rm(false, true, inter, inter, d, 1.0, &lyr.gate_proj, &lyr.up_proj, 0.0, &mut g_gu);
        let d_gu: Vec<f32> = (0..inter).map(|p| g_gu[p * inter + p]).collect();

        let mut kw = vec![0.0f32; inter * inter];
        kw.par_chunks_mut(inter)
            .enumerate()
            .for_each(|(p, kw_row)| {
                let gg_r = &g_gg[p * inter..(p + 1) * inter];
                let uu_r = &g_uu[p * inter..(p + 1) * inter];
                let gu_r = &g_gu[p * inter..(p + 1) * inter];
                let d_p = d_gu[p];
                for q in 0..inter {
                    let gu_qp = g_gu[q * inter + p];
                    kw_row[q] = gg_r[q] * uu_r[q] + gu_r[q] * gu_qp + d_p * d_gu[q];
                }
            });
        kw
    };

    let tr_cal: f64 = (0..inter)
        .map(|p| c_cal[p * inter + p] as f64)
        .sum::<f64>()
        .max(1e-12);
    let tr_wick: f64 = (0..inter)
        .map(|p| k_wick[p * inter + p] as f64)
        .sum::<f64>()
        .max(1e-12);
    let beta_prior = 0.22f64;
    let cal_wt = (1.0 - beta_prior) as f32;
    let wick_wt = (beta_prior * (tr_cal / tr_wick)) as f32;
    let eta = 0.04f32;
    let floor_diag = (1e-5 * (tr_cal / (inter as f64))) as f32;

    let mut p_inv = c_cal;
    p_inv
        .par_chunks_mut(inter)
        .zip(k_wick.par_chunks(inter))
        .enumerate()
        .for_each(|(p, (dst_r, kw_r))| {
            for q in 0..inter {
                dst_r[q] = cal_wt * dst_r[q] + wick_wt * kw_r[q];
            }
            let dp = dst_r[p].max(0.0);
            dst_r[p] = dp * (1.0 + eta) + floor_diag;
        });
    drop(k_wick);

    // 4. Full-layer SPD Cholesky inverse `P = H^{-1}` (`[inter, inter]`)
    spd_inv_f32(&mut p_inv, inter)?;

    // Project `down_proj` copy onto `U_F^\perp` for consistent output metric scoring
    let mut w_down_proj = model.layers[hl].down_proj.clone();
    if let Some(ref u_f) = u_f_opt {
        project_left_orthogonal_inplace(&mut w_down_proj, d, inter, u_f, future_read_cols.len());
    }

    // Score all `inter` channels by exact full-layer Schur marginal cost `delta_p = ||w_p||_2^2 / P_{pp}`
    let mut init_scores: Vec<(f64, usize)> = (0..inter)
        .map(|p| {
            let mut n2 = 0.0f64;
            for r in 0..d {
                let v = w_down_proj[r * inter + p] as f64;
                n2 += v * v;
            }
            let ppp = (p_inv[p * inter + p] as f64).max(1e-18);
            (n2 / ppp, p)
        })
        .collect();
    init_scores.sort_by(|a, b| a.0.total_cmp(&b.0));

    // 5. Sequential Rank-1 Optimal Brain Surgeon selection on the `m_cand` lowest-cost candidates
    //    (updates BOTH `W_cand` AND `P_cand` at every step so correlated twin neurons never double-drop!)
    let m_cand = inter.min((4 * r_need).clamp(512, 2304));
    let cand_indices: Vec<usize> = init_scores[..m_cand].iter().map(|x| x.1).collect();
    let mut p_sub = vec![0.0f64; m_cand * m_cand];
    for a in 0..m_cand {
        let pa = cand_indices[a];
        for b in 0..m_cand {
            p_sub[a * m_cand + b] = p_inv[pa * inter + cand_indices[b]] as f64;
        }
    }
    let mut w_sub = vec![0.0f64; m_cand * d];
    for a in 0..m_cand {
        let pa = cand_indices[a];
        for r in 0..d {
            w_sub[a * d + r] = w_down_proj[r * inter + pa] as f64;
        }
    }
    let mut chosen_mask = vec![false; m_cand];
    let mut vacated_indices = Vec::with_capacity(r_need);

    for _step in 0..r_need {
        let mut best_a = 0usize;
        let mut best_cost = f64::INFINITY;
        for a in 0..m_cand {
            if chosen_mask[a] {
                continue;
            }
            let paa = p_sub[a * m_cand + a];
            if paa <= 1e-18 {
                continue;
            }
            let w_row = &w_sub[a * d..(a + 1) * d];
            let mut n2 = 0.0f64;
            for &v in w_row {
                n2 += v * v;
            }
            let cost = n2 / paa;
            if cost < best_cost {
                best_cost = cost;
                best_a = a;
            }
        }
        chosen_mask[best_a] = true;
        vacated_indices.push(cand_indices[best_a]);

        if vacated_indices.len() < r_need {
            let inv_paa = 1.0 / p_sub[best_a * m_cand + best_a].max(1e-18);
            let p_row_best: Vec<f64> = p_sub[best_a * m_cand..(best_a + 1) * m_cand].to_vec();
            let w_best: Vec<f64> = w_sub[best_a * d..(best_a + 1) * d].to_vec();

            p_sub
                .par_chunks_mut(m_cand)
                .zip(w_sub.par_chunks_mut(d))
                .enumerate()
                .for_each(|(i, (p_row_i, w_row_i))| {
                    if !chosen_mask[i] {
                        let coeff = p_row_best[i] * inv_paa;
                        if coeff.abs() > 0.0 {
                            for j in 0..m_cand {
                                p_row_i[j] -= coeff * p_row_best[j];
                            }
                            for r in 0..d {
                                w_row_i[r] -= coeff * w_best[r];
                            }
                        }
                    }
                });
        }
    }
    vacated_indices.sort_unstable();

    // 6. Exact Joint Local + Forward-Cascaded Woodbury G-Schur Update onto All Surviving Channels `S`!
    //    `(U^*)^T = -P_{SR} P_{RR}^{-1} W_R^T + (P_{SS} B_drift - P_{SR} P_{RR}^{-1} (P_{RS} B_drift))`
    let mut is_vacated = vec![false; inter];
    for &idx in &vacated_indices {
        is_vacated[idx] = true;
    }
    let kept_indices: Vec<usize> = (0..inter).filter(|&i| !is_vacated[i]).collect();
    let n_keep = kept_indices.len();

    // Compute upstream drift `T_upstream [n_toks, d] = Y_orig - A_evac * W_down_proj^T`
    let mut y_evac_before = vec![0.0f32; n_toks * d];
    linear_f32(&a_evac, n_toks, inter, &w_down_proj, d, &mut y_evac_before);

    let mut tot_y2 = 0.0f64;
    let mut t_up_omega = vec![0.0f32; n_toks * d];
    for i in 0..n_toks {
        let wi = omega[i];
        let wif = wi as f32;
        let yo = &y_orig[i * d..(i + 1) * d];
        let ye = &y_evac_before[i * d..(i + 1) * d];
        let dst = &mut t_up_omega[i * d..(i + 1) * d];
        let mut sy = 0.0f64;
        for r in 0..d {
            let vo = yo[r];
            sy += (vo as f64) * (vo as f64);
            dst[r] = wif * (vo - ye[r]);
        }
        tot_y2 += wi * sy;
    }
    drop(y_evac_before);

    // `b_drift_full [inter, d] = cal_wt * (A_evac^T * T_up_omega)` -> slice `b_drift_s [n_keep, d]`
    let mut b_drift_full = vec![0.0f32; inter * d];
    sgemm_rm(
        true,
        false,
        inter,
        d,
        n_toks,
        cal_wt,
        &a_evac,
        &t_up_omega,
        0.0,
        &mut b_drift_full,
    );
    drop(t_up_omega);

    let mut b_drift_s = vec![0.0f32; n_keep * d];
    for (si, &kp) in kept_indices.iter().enumerate() {
        b_drift_s[si * d..(si + 1) * d].copy_from_slice(&b_drift_full[kp * d..(kp + 1) * d]);
    }
    drop(b_drift_full);

    // Extract `P_{RR} [r_need, r_need]` (f64), `P_{RS} [r_need, n_keep]` (f32), `P_{SS} [n_keep, n_keep]` (f32)
    let mut p_rr = vec![0.0f64; r_need * r_need];
    for a in 0..r_need {
        let ra = vacated_indices[a];
        for b in 0..r_need {
            p_rr[a * r_need + b] = p_inv[ra * inter + vacated_indices[b]] as f64;
        }
        p_rr[a * r_need + a] = p_rr[a * r_need + a].max(1e-12);
    }
    let mut p_rs = vec![0.0f32; r_need * n_keep];
    for a in 0..r_need {
        let ra = vacated_indices[a];
        let src = &p_inv[ra * inter..(ra + 1) * inter];
        let dst = &mut p_rs[a * n_keep..(a + 1) * n_keep];
        for (si, &kp) in kept_indices.iter().enumerate() {
            dst[si] = src[kp];
        }
    }

    // `rhs_rr [r_need, d] = W_R^T [r_need, d] + P_{RS} * B_drift_S [r_need, d]`
    let mut prs_b = vec![0.0f32; r_need * d];
    sgemm_rm(false, false, r_need, d, n_keep, 1.0, &p_rs, &b_drift_s, 0.0, &mut prs_b);
    let mut rhs_rr_f64 = vec![0.0f64; r_need * d];
    for a in 0..r_need {
        let ra = vacated_indices[a];
        for r in 0..d {
            rhs_rr_f64[a * d + r] =
                (w_down_proj[r * inter + ra] as f64) + (prs_b[a * d + r] as f64);
        }
    }
    let z_rr_f64 = solve_spd_f64(&p_rr, r_need, &rhs_rr_f64, d)?;
    let z_rr_f32: Vec<f32> = z_rr_f64.into_iter().map(|v| v as f32).collect();

    // `u_t [n_keep, d] = P_{SS} * B_drift_S - P_{RS}^T * Z_rr`
    let mut p_ss = vec![0.0f32; n_keep * n_keep];
    p_ss.par_chunks_mut(n_keep)
        .enumerate()
        .for_each(|(si, dst_row)| {
            let kp = kept_indices[si];
            let src_row = &p_inv[kp * inter..(kp + 1) * inter];
            for (sj, &kq) in kept_indices.iter().enumerate() {
                dst_row[sj] = src_row[kq];
            }
        });
    drop(p_inv);

    let mut u_t = vec![0.0f32; n_keep * d];
    sgemm_rm(false, false, n_keep, d, n_keep, 1.0, &p_ss, &b_drift_s, 0.0, &mut u_t);
    drop(p_ss);
    sgemm_rm(true, false, n_keep, d, r_need, -1.0, &p_rs, &z_rr_f32, 1.0, &mut u_t);
    drop(p_rs);

    // Update surviving `down_proj[:, S]`, zero vacated `down_proj[:, R]` & `gate_proj[R]` & `up_proj[R]`
    for (si, &kp) in kept_indices.iter().enumerate() {
        let u_row = &u_t[si * d..(si + 1) * d];
        for r in 0..d {
            w_down_proj[r * inter + kp] += u_row[r];
        }
    }
    for &rp in &vacated_indices {
        for r in 0..d {
            w_down_proj[r * inter + rp] = 0.0;
        }
        model.layers[hl].gate_proj[rp * d..(rp + 1) * d].fill(0.0);
        model.layers[hl].up_proj[rp * d..(rp + 1) * d].fill(0.0);
    }
    if let Some(ref u_f) = u_f_opt {
        project_left_orthogonal_inplace(&mut w_down_proj, d, inter, u_f, future_read_cols.len());
    }
    model.layers[hl].down_proj = w_down_proj;

    // Measure post-evacuation reconstruction SNR (dB) on `A_evac`
    let mut y_after = vec![0.0f32; n_toks * d];
    linear_f32(&a_evac, n_toks, inter, &model.layers[hl].down_proj, d, &mut y_after);
    let mut post_err2 = 0.0f64;
    for i in 0..n_toks {
        let wi = omega[i];
        let yo = &y_orig[i * d..(i + 1) * d];
        let ya = &y_after[i * d..(i + 1) * d];
        let mut se = 0.0f64;
        for r in 0..d {
            let diff = (yo[r] as f64) - (ya[r] as f64);
            se += diff * diff;
        }
        post_err2 += wi * se;
    }
    let snr_db = 10.0 * (tot_y2.max(1e-18) / post_err2.max(1e-18)).log10();

    Ok(EvacuationResult {
        vacated_indices,
        absorption_snr_db: snr_db,
    })
}

/// Compute pre-`o_proj` attention value concatenations `attn_concat [n_toks, nh * hd]` across `h_seqs`.
fn compute_layer_attn_concat_all(
    model: &Qwen3Model,
    hl: usize,
    h_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
) -> Vec<f32> {
    let d = model.config.hidden_size;
    let eps = model.config.rms_norm_eps as f32;
    let lyr = &model.layers[hl];
    let hd = lyr.head_dim;
    let nh = lyr.num_heads;
    let nkv = lyr.num_kv_heads;
    let gqa = nh / nkv;
    let qd = nh * hd;
    let kvd = nkv * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let n_blas = default_blas_workers();

    set_blas_threads(1);
    let per_seq: Vec<Vec<f32>> = probes
        .par_iter()
        .enumerate()
        .map(|(ri, rec)| {
            let seq_len = rec.ids.len();
            let h = &h_seqs[ri];
            let mut x_ln = vec![0.0f32; seq_len * d];
            rms_norm_rows(h, seq_len, d, &lyr.input_layernorm, eps, &mut x_ln);

            let mut q_buf = vec![0.0f32; seq_len * qd];
            let mut k_buf = vec![0.0f32; seq_len * kvd];
            let mut v_buf = vec![0.0f32; seq_len * kvd];
            linear_f32(&x_ln, seq_len, d, &lyr.q_proj, qd, &mut q_buf);
            linear_f32(&x_ln, seq_len, d, &lyr.k_proj, kvd, &mut k_buf);
            linear_f32(&x_ln, seq_len, d, &lyr.v_proj, kvd, &mut v_buf);

            rms_norm_in_place_heads(&mut q_buf, seq_len * nh, hd, &lyr.q_norm, eps);
            rms_norm_in_place_heads(&mut k_buf, seq_len * nkv, hd, &lyr.k_norm, eps);
            apply_rope_in_place(&mut q_buf, seq_len, nh, hd, 0, &model.inv_freq);
            apply_rope_in_place(&mut k_buf, seq_len, nkv, hd, 0, &model.inv_freq);

            let mut attn_concat = vec![0.0f32; seq_len * qd];
            let mut scores = vec![0.0f32; seq_len];
            for tq in 0..seq_len {
                for qh in 0..nh {
                    let kh = qh / gqa;
                    let q_vec = &q_buf[tq * qd + qh * hd..tq * qd + (qh + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for tk in 0..=tq {
                        let k_vec = &k_buf[tk * kvd + kh * hd..tk * kvd + (kh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += q_vec[j] * k_vec[j];
                        }
                        let s = dot * scale;
                        scores[tk] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for tk in 0..=tq {
                        let e = (scores[tk] - max_s).exp();
                        scores[tk] = e;
                        sum_e += e;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-20);
                    let out_h = &mut attn_concat[tq * qd + qh * hd..tq * qd + (qh + 1) * hd];
                    for tk in 0..=tq {
                        let w = scores[tk] * inv_sum;
                        if w > 0.0 {
                            let v_vec = &v_buf[tk * kvd + kh * hd..tk * kvd + (kh + 1) * hd];
                            for j in 0..hd {
                                out_h[j] += w * v_vec[j];
                            }
                        }
                    }
                }
            }
            attn_concat
        })
        .collect();
    set_blas_threads(n_blas);

    let total_toks: usize = probes.iter().map(|r| r.ids.len()).sum();
    let mut flat = Vec::with_capacity(total_toks * qd);
    for s in per_seq {
        flat.extend_from_slice(&s);
    }
    flat
}

/// Evacuate `g_need` lowest-cost GQA KV-groups in `model.layers[hl]` via Block Generalized Schur-Complement
/// Absorption (sequential Block-OBS + forward-cascaded Woodbury refit on `o_proj`), leaving
/// `g_need` zeroed KV-groups ready for packed multi-Q-head circuit writing (`\Delta\text{Params} == 0`).
#[allow(clippy::too_many_arguments)]
pub fn evacuate_gqa_groups_gschur(
    model: &mut Qwen3Model,
    hl: usize,
    g_need: usize,
    orig_in_seqs: &[Vec<f32>],
    orig_pa_seqs: &[Vec<f32>],
    evac_in_seqs: &[Vec<f32>],
    probes: &[TokenizedProbeRecord],
    u_guest: &[f32],
    guest_dim: usize,
    future_read_cols: &[usize],
    mut gpu_opt: Option<&mut CudaQwen3Engine>,
) -> Result<EvacuationResult> {
    let d = model.config.hidden_size;
    let hd = model.layers[hl].head_dim;
    let nh = model.layers[hl].num_heads;
    let nkv = model.layers[hl].num_kv_heads;
    let gqa = nh / nkv;
    let qd = nh * hd;
    let blk = gqa * hd;

    if g_need == 0 {
        if !future_read_cols.is_empty() {
            let u_f = extract_subspace_cols(u_guest, d, guest_dim, future_read_cols);
            project_left_orthogonal_inplace(
                &mut model.layers[hl].o_proj,
                d,
                qd,
                &u_f,
                future_read_cols.len(),
            );
        }
        return Ok(EvacuationResult {
            vacated_indices: Vec::new(),
            absorption_snr_db: 99.0,
        });
    }
    let max_evac_groups = (nkv / 2).max(1);
    if g_need > max_evac_groups {
        bail!(
            "InPlaceAttentionCapacityExceeded at host layer L{:02}: circuit requires {} GQA KV-groups (at gqa_ratio={}), exceeding max evacuable host KV-groups {} (of {} total). Split `:attn` across layers or use `--mode extend`.",
            hl,
            g_need,
            gqa,
            max_evac_groups,
            nkv
        );
    }

    let n_toks: usize = probes.iter().map(|r| r.ids.len()).sum();
    let mut y_orig = vec![0.0f32; n_toks * d];
    let mut off = 0usize;
    for (ri, rec) in probes.iter().enumerate() {
        let tl = rec.ids.len();
        let hi = &orig_in_seqs[ri];
        let pa = &orig_pa_seqs[ri];
        for idx in 0..(tl * d) {
            y_orig[off * d + idx] = pa[idx] - hi[idx];
        }
        off += tl;
    }
    let u_f_opt = if !future_read_cols.is_empty() {
        let u_f = extract_subspace_cols(u_guest, d, guest_dim, future_read_cols);
        project_right_orthogonal_inplace(&mut y_orig, n_toks, d, &u_f, future_read_cols.len());
        Some(u_f)
    } else {
        None
    };

    let omega = build_gschur_token_weights(probes, &y_orig, d);

    // Compute `attn_concat [n_toks, qd]` on `evac_in_seqs` (using current reader-evacuated Q/K/V)
    let a_evac = compute_layer_attn_concat_all(model, hl, evac_in_seqs, probes);
    let mut a_sqrt_w = vec![0.0f32; n_toks * qd];
    for i in 0..n_toks {
        let sw = omega[i].max(0.0).sqrt() as f32;
        let src = &a_evac[i * qd..(i + 1) * qd];
        let dst = &mut a_sqrt_w[i * qd..(i + 1) * qd];
        for j in 0..qd {
            dst[j] = sw * src[j];
        }
    }

    let c_cal = if let Some(ref mut gpu) = gpu_opt {
        gpu.gram_at_a_bf16(&a_sqrt_w, n_toks, qd)?
    } else {
        let mut g = vec![0.0f32; qd * qd];
        sgemm_rm(true, false, qd, qd, n_toks, 1.0, &a_sqrt_w, &a_sqrt_w, 0.0, &mut g);
        g
    };
    drop(a_sqrt_w);

    // Isotropic per-KV-head Value covariance prior `block_diag(W_{V, kh} W_{V, kh}^T)` (`[qd, qd]`, PSD)
    let mut k_iso = vec![0.0f32; qd * qd];
    for kh in 0..nkv {
        let wv_kh = &model.layers[hl].v_proj[kh * hd * d..(kh + 1) * hd * d];
        let mut g_vv = vec![0.0f32; hd * hd];
        sgemm_rm(false, true, hd, hd, d, 1.0, wv_kh, wv_kh, 0.0, &mut g_vv);
        for sub in 0..gqa {
            let qh = kh * gqa + sub;
            let base = qh * hd;
            for r in 0..hd {
                k_iso[(base + r) * qd + base..(base + r) * qd + base + hd]
                    .copy_from_slice(&g_vv[r * hd..(r + 1) * hd]);
            }
        }
    }

    let tr_cal: f64 = (0..qd)
        .map(|i| c_cal[i * qd + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let tr_iso: f64 = (0..qd)
        .map(|i| k_iso[i * qd + i] as f64)
        .sum::<f64>()
        .max(1e-12);
    let beta_prior = 0.22f64;
    let cal_wt = (1.0 - beta_prior) as f32;
    let iso_wt = (beta_prior * (tr_cal / tr_iso)) as f32;
    let eta = 0.04f32;
    let floor_diag = (1e-5 * (tr_cal / (qd as f64))) as f32;

    let mut p_inv = c_cal;
    for r in 0..qd {
        for c in 0..qd {
            p_inv[r * qd + c] = cal_wt * p_inv[r * qd + c] + iso_wt * k_iso[r * qd + c];
        }
        let dr = p_inv[r * qd + r].max(0.0);
        p_inv[r * qd + r] = dr * (1.0 + eta) + floor_diag;
    }
    drop(k_iso);

    spd_inv_f32(&mut p_inv, qd)?;

    let mut w_o_proj = model.layers[hl].o_proj.clone();
    if let Some(ref u_f) = u_f_opt {
        project_left_orthogonal_inplace(&mut w_o_proj, d, qd, u_f, future_read_cols.len());
    }

    // Sequential Block-OBS Schur updates across the `nkv` tied KV-groups!
    let mut p_work = p_inv.clone();
    let mut w_work = w_o_proj.clone();
    let mut group_vacated = vec![false; nkv];
    let mut vacated_groups = Vec::with_capacity(g_need);

    for step in 0..g_need {
        let mut best_g = 0usize;
        let mut best_cost = f64::INFINITY;
        for g in 0..nkv {
            if group_vacated[g] {
                continue;
            }
            let c0 = g * blk;
            let mut p_gg = vec![0.0f64; blk * blk];
            for r in 0..blk {
                for c in 0..blk {
                    p_gg[r * blk + c] = p_work[(c0 + r) * qd + (c0 + c)] as f64;
                }
                p_gg[r * blk + r] = p_gg[r * blk + r].max(1e-12);
            }
            let mut wg_t = vec![0.0f64; blk * d];
            for r in 0..d {
                for c in 0..blk {
                    wg_t[c * d + r] = w_work[r * qd + c0 + c] as f64;
                }
            }
            if let Ok(zg) = solve_spd_f64(&p_gg, blk, &wg_t, d) {
                let mut cost = 0.0f64;
                for idx in 0..(blk * d) {
                    cost += wg_t[idx] * zg[idx];
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_g = g;
                }
            }
        }
        group_vacated[best_g] = true;
        vacated_groups.push(best_g);

        if step + 1 < g_need {
            let c0 = best_g * blk;
            let mut p_gg = vec![0.0f64; blk * blk];
            for r in 0..blk {
                for c in 0..blk {
                    p_gg[r * blk + c] = p_work[(c0 + r) * qd + (c0 + c)] as f64;
                }
                p_gg[r * blk + r] = p_gg[r * blk + r].max(1e-12);
            }
            let mut p_g_all = vec![0.0f64; blk * qd];
            for r in 0..blk {
                for c in 0..qd {
                    p_g_all[r * qd + c] = p_work[(c0 + r) * qd + c] as f64;
                }
            }
            let q_row_f64 = solve_spd_f64(&p_gg, blk, &p_g_all, qd)?;
            let q_row: Vec<f32> = q_row_f64.into_iter().map(|v| v as f32).collect();

            // `W_work <- W_work - W_{:, best_g} * Q_row`
            let mut w_g = vec![0.0f32; d * blk];
            for r in 0..d {
                w_g[r * blk..(r + 1) * blk].copy_from_slice(&w_work[r * qd + c0..r * qd + c0 + blk]);
            }
            sgemm_rm(false, false, d, qd, blk, -1.0, &w_g, &q_row, 1.0, &mut w_work);

            // `P_work <- P_work - P_{:, best_g} * Q_row`
            let mut p_col_g = vec![0.0f32; qd * blk];
            for r in 0..qd {
                p_col_g[r * blk..(r + 1) * blk]
                    .copy_from_slice(&p_work[r * qd + c0..r * qd + c0 + blk]);
            }
            sgemm_rm(false, false, qd, qd, blk, -1.0, &p_col_g, &q_row, 1.0, &mut p_work);
        }
    }
    drop(p_work);
    drop(w_work);
    vacated_groups.sort_unstable();

    // Joint Local + Forward-Cascaded Woodbury G-Schur Update onto Surviving `o_proj` Columns `S`
    let mut vacated_cols = Vec::with_capacity(g_need * blk);
    let mut kept_cols = Vec::with_capacity((nkv - g_need) * blk);
    for g in 0..nkv {
        let range = (g * blk)..((g + 1) * blk);
        if group_vacated[g] {
            vacated_cols.extend(range);
        } else {
            kept_cols.extend(range);
        }
    }
    let r_cols = vacated_cols.len();
    let n_keep = kept_cols.len();

    let mut y_evac_before = vec![0.0f32; n_toks * d];
    linear_f32(&a_evac, n_toks, qd, &w_o_proj, d, &mut y_evac_before);

    let mut tot_y2 = 0.0f64;
    let mut t_up_omega = vec![0.0f32; n_toks * d];
    for i in 0..n_toks {
        let wi = omega[i];
        let wif = wi as f32;
        let yo = &y_orig[i * d..(i + 1) * d];
        let ye = &y_evac_before[i * d..(i + 1) * d];
        let dst = &mut t_up_omega[i * d..(i + 1) * d];
        let mut sy = 0.0f64;
        for r in 0..d {
            let vo = yo[r];
            sy += (vo as f64) * (vo as f64);
            dst[r] = wif * (vo - ye[r]);
        }
        tot_y2 += wi * sy;
    }
    drop(y_evac_before);

    let mut b_drift_full = vec![0.0f32; qd * d];
    sgemm_rm(
        true,
        false,
        qd,
        d,
        n_toks,
        cal_wt,
        &a_evac,
        &t_up_omega,
        0.0,
        &mut b_drift_full,
    );
    drop(t_up_omega);

    let mut b_drift_s = vec![0.0f32; n_keep * d];
    for (si, &kc) in kept_cols.iter().enumerate() {
        b_drift_s[si * d..(si + 1) * d].copy_from_slice(&b_drift_full[kc * d..(kc + 1) * d]);
    }
    drop(b_drift_full);

    let mut p_rr = vec![0.0f64; r_cols * r_cols];
    for a in 0..r_cols {
        let ra = vacated_cols[a];
        for b in 0..r_cols {
            p_rr[a * r_cols + b] = p_inv[ra * qd + vacated_cols[b]] as f64;
        }
        p_rr[a * r_cols + a] = p_rr[a * r_cols + a].max(1e-12);
    }
    let mut p_rs = vec![0.0f32; r_cols * n_keep];
    for a in 0..r_cols {
        let ra = vacated_cols[a];
        let src = &p_inv[ra * qd..(ra + 1) * qd];
        let dst = &mut p_rs[a * n_keep..(a + 1) * n_keep];
        for (si, &kc) in kept_cols.iter().enumerate() {
            dst[si] = src[kc];
        }
    }

    let mut prs_b = vec![0.0f32; r_cols * d];
    sgemm_rm(false, false, r_cols, d, n_keep, 1.0, &p_rs, &b_drift_s, 0.0, &mut prs_b);
    let mut rhs_rr_f64 = vec![0.0f64; r_cols * d];
    for a in 0..r_cols {
        let ra = vacated_cols[a];
        for r in 0..d {
            rhs_rr_f64[a * d + r] = (w_o_proj[r * qd + ra] as f64) + (prs_b[a * d + r] as f64);
        }
    }
    let z_rr_f64 = solve_spd_f64(&p_rr, r_cols, &rhs_rr_f64, d)?;
    let z_rr_f32: Vec<f32> = z_rr_f64.into_iter().map(|v| v as f32).collect();

    let mut p_ss = vec![0.0f32; n_keep * n_keep];
    for (si, &kc) in kept_cols.iter().enumerate() {
        let src = &p_inv[kc * qd..(kc + 1) * qd];
        let dst = &mut p_ss[si * n_keep..(si + 1) * n_keep];
        for (sj, &kd) in kept_cols.iter().enumerate() {
            dst[sj] = src[kd];
        }
    }
    drop(p_inv);

    let mut u_t = vec![0.0f32; n_keep * d];
    sgemm_rm(false, false, n_keep, d, n_keep, 1.0, &p_ss, &b_drift_s, 0.0, &mut u_t);
    drop(p_ss);
    sgemm_rm(true, false, n_keep, d, r_cols, -1.0, &p_rs, &z_rr_f32, 1.0, &mut u_t);
    drop(p_rs);

    for (si, &kc) in kept_cols.iter().enumerate() {
        let u_row = &u_t[si * d..(si + 1) * d];
        for r in 0..d {
            w_o_proj[r * qd + kc] += u_row[r];
        }
    }
    for &rc in &vacated_cols {
        for r in 0..d {
            w_o_proj[r * qd + rc] = 0.0;
        }
    }
    for &vg in &vacated_groups {
        model.layers[hl].q_proj[vg * blk * d..(vg + 1) * blk * d].fill(0.0);
        model.layers[hl].k_proj[vg * hd * d..(vg + 1) * hd * d].fill(0.0);
        model.layers[hl].v_proj[vg * hd * d..(vg + 1) * hd * d].fill(0.0);
    }
    if let Some(ref u_f) = u_f_opt {
        project_left_orthogonal_inplace(&mut w_o_proj, d, qd, u_f, future_read_cols.len());
    }
    model.layers[hl].o_proj = w_o_proj;

    let mut y_after = vec![0.0f32; n_toks * d];
    linear_f32(&a_evac, n_toks, qd, &model.layers[hl].o_proj, d, &mut y_after);
    let mut post_err2 = 0.0f64;
    for i in 0..n_toks {
        let wi = omega[i];
        let yo = &y_orig[i * d..(i + 1) * d];
        let ya = &y_after[i * d..(i + 1) * d];
        let mut se = 0.0f64;
        for r in 0..d {
            let diff = (yo[r] as f64) - (ya[r] as f64);
            se += diff * diff;
        }
        post_err2 += wi * se;
    }
    let snr_db = 10.0 * (tot_y2.max(1e-18) / post_err2.max(1e-18)).log10();

    Ok(EvacuationResult {
        vacated_indices: vacated_groups,
        absorption_snr_db: snr_db,
    })
}
