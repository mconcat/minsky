//! Shared Physical Circuit IR & Unified SwiGLU Lowering Engine (`src/circuit_ir.rs`).
//!
//! Unifies standalone (`src/synth.rs`) and surgical host-grafting (`src/graft.rs`) `:mlp` compilation
//! into ONE single verified lowering pipeline so every language primitive has identical semantics across
//! both backends:
//!   - `MlpStmt::Clear` (gated coordinate-ratio erasure in graft mode; linear orthogonal erasure in standalone),
//!   - `WriteKind::{Init, Replace, Accum}` (`Replace` erases prior destination projection under `guard` before writing),
//!   - `ConstPole` & `ConstScalar`,
//!   - `CopySlot` (both discrete chart WTA regeneration and continuous `Scalar` / polymorphic `Symbol` linear transport),
//!   - `RotateCycle` (exact $2m$-gate $SO(2)^m$ harmonic matrix rotation with multi-harmonic multipliers),
//!   - `SlideScalar` (1D affine transform respecting full outer `ctrl_guards` and `req`/`opt` slots),
//!   - `SplineScalar` (contract-solved sharpness $\beta(\varepsilon_{\max})$ + Zero-On Guard Annihilator $\Psi_{\text{zero-on}}$
//!     preventing unguarded knot leakage with zero active knot shift),
//!   - `MapPoles`, `LookupTable` (propagating `td.max_error` into `gate_solver`), `BilinearSlice`, and `Regenerate`.

use crate::ast::*;
use crate::codebook::{cycle_harmonic_multipliers, EmbeddedSlot};
use crate::gate_solver::{
    solve_minimax_cone_gate_with_t0_veto, ControlGuardKind, ControlGuardTerm, DataKeyTerm,
    SignalEnvelope, SolvedGate,
};
use anyhow::{bail, Result};
use std::collections::HashMap;

/// Calibrated post-`RMSNorm` linear readers for a single guest slot within the current rule scope.
pub struct SlotReaderView<'a> {
    /// Unit-normalized presence cone reader `r_c0 [d_model]` (`Some` for `opt` slots, `None` for `req` slots).
    pub r_c0_opt: Option<&'a [f32]>,
    /// Unit-normalized intrinsic coordinate readers `r_intr [intrinsic_dim][d_model]`.
    pub r_intr: &'a [Vec<f32>],
    /// Measured (or ideal standalone) post-LN signal envelope for this slot under the active lock.
    pub env: SignalEnvelope,
}

/// Backend-specific physical context for lowering a single layer's `:mlp` statements into SwiGLU rows.
pub trait PhysicalMlpBackend {
    fn d_model(&self) -> usize;
    fn layer_label(&self) -> String;
    /// True in standalone mode where `u_const1 . x_ln === 1.000000` and active `r_c0 . x_ln === 1.000000`.
    fn is_exact_unit_standalone(&self) -> bool;
    /// Reference token-indicator vector `w_c1` used inside `solve_minimax_cone_gate`.
    fn gate_ref_c1(&self) -> &[f32];
    /// Plateau carrier vector multiplying `+- delta` in `gp = alpha * (z + delta * carrier)`.
    fn plateau_carrier(&self) -> &[f32];
    /// Empirical background post-LN token rows `([n_bg, d], n_bg)` for minimax `N_off` bounding (`None` in standalone).
    fn bg_x_rows(&self) -> Option<(&[f32], usize)>;
    /// Optional `(w_sink, tp_sink_eps)` veto functional when `t == 0` is provably inactive under `lock_name`.
    fn t0_veto_for_lock(&self, _lock_name: Option<&str>) -> Option<(&[f32], f32)> {
        None
    }

    /// Resolve the lock wire `Option<(&str, &[f32], SignalEnvelope)>` and active `c1_scale` for a rule
    /// with flattened `guard_atoms` and `extra_slots`.
    fn select_rule_lock<'a>(
        &'a self,
        guard_atoms: &[GuardExpr],
        extra_slots: &[&str],
    ) -> (Option<(&'a str, &'a [f32], SignalEnvelope)>, f32);

    /// Return calibrated post-LN readers + envelope for `slot_name` under optional `lock_info`.
    fn slot_view<'a>(
        &'a self,
        slot_name: &str,
        guard_atoms: &[GuardExpr],
        lock_info: Option<(&str, &[f32], SignalEnvelope)>,
    ) -> Result<SlotReaderView<'a>>;

    /// Current raw residual amplitude of `slot_name` (`sl.decl.gain` in standalone, `slot_raw_amp[s]` in graft).
    fn current_slot_raw_amp(&self, slot_name: &str) -> Option<f32>;

    /// Target raw write multiplier `a_write` for `dest_slot` (`1.0` in standalone where `encode_*` includes `gain`).
    fn write_multiplier_for_dest(&self, dest_slot: &str) -> f32;

    /// Encode a discrete output `pole` for `dest_slot` (allowing `:to-answer-fiber` Schur export in graft mode).
    fn encode_dest_pole(&self, dest_slot: &str, pole: &str) -> Result<Vec<f32>>;

    /// Notify the backend after `dest_slot` is written (`Some(new_raw_amp)`) or cleared (`None`).
    fn record_slot_write(&mut self, slot_name: &str, new_raw_amp: Option<f32>);
}

/// Flatten nested `GuardExpr::All` into atomic predicates.
pub fn flatten_guard_atoms_ir(g: &GuardExpr) -> Vec<GuardExpr> {
    match g {
        GuardExpr::Always => Vec::new(),
        GuardExpr::All(xs) => xs.iter().flat_map(flatten_guard_atoms_ir).collect(),
        other => vec![other.clone()],
    }
}

/// Emit exact linear map `out_vec * (lin_reader . x)` via symmetric SwiGLU identity
/// `silu(A) * (u / A) - silu(-A) * (-u / A) === (A / A) * u === u`!
pub fn emit_linear_swiglu_pair(
    u_carrier: &[f32],
    lin_reader: &[f32],
    out_vec: &[f32],
    g_rows: &mut Vec<Vec<f32>>,
    u_rows: &mut Vec<Vec<f32>>,
    d_cols: &mut Vec<Vec<f32>>,
) {
    let d = u_carrier.len();
    let a_lin = 12.0f32;
    let gp: Vec<f32> = (0..d).map(|j| a_lin * u_carrier[j]).collect();
    let gm: Vec<f32> = (0..d).map(|j| -a_lin * u_carrier[j]).collect();
    let up_p: Vec<f32> = (0..d).map(|j| lin_reader[j] / a_lin).collect();
    let up_m: Vec<f32> = (0..d).map(|j| -lin_reader[j] / a_lin).collect();
    g_rows.push(gp);
    g_rows.push(gm);
    u_rows.push(up_p);
    u_rows.push(up_m);
    d_cols.push(out_vec.to_vec());
    d_cols.push(out_vec.to_vec());
}

/// Emit gated linear map `step(z_gate) * (lin_reader . x) * out_vec` via 2-neuron SwiGLU plateau difference.
#[allow(clippy::too_many_arguments)]
pub fn emit_gated_linear_swiglu(
    z_gate: &[f32],
    u_const1: &[f32],
    lin_reader: &[f32],
    out_vec: &[f32],
    alpha: f32,
    delta: f32,
    g_rows: &mut Vec<Vec<f32>>,
    u_rows: &mut Vec<Vec<f32>>,
    d_cols: &mut Vec<Vec<f32>>,
) {
    emit_gated_linear_swiglu_scaled(
        z_gate,
        u_const1,
        1.0,
        lin_reader,
        out_vec,
        alpha,
        delta,
        g_rows,
        u_rows,
        d_cols,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn emit_gated_linear_swiglu_scaled(
    z_gate: &[f32],
    u_const1: &[f32],
    c1_active_scale: f32,
    lin_reader: &[f32],
    out_vec: &[f32],
    alpha: f32,
    delta: f32,
    g_rows: &mut Vec<Vec<f32>>,
    u_rows: &mut Vec<Vec<f32>>,
    d_cols: &mut Vec<Vec<f32>>,
) {
    let d = z_gate.len();
    let den = 2.0 * alpha * delta * c1_active_scale.clamp(0.32, 1.0);
    let gp: Vec<f32> = (0..d)
        .map(|j| alpha * (z_gate[j] + delta * u_const1[j]))
        .collect();
    let gm: Vec<f32> = (0..d)
        .map(|j| alpha * (z_gate[j] - delta * u_const1[j]))
        .collect();
    let up_p: Vec<f32> = (0..d).map(|j| lin_reader[j] / den).collect();
    let up_m: Vec<f32> = (0..d).map(|j| -lin_reader[j] / den).collect();
    g_rows.push(gp);
    g_rows.push(gm);
    u_rows.push(up_p);
    u_rows.push(up_m);
    d_cols.push(out_vec.to_vec());
    d_cols.push(out_vec.to_vec());
}

#[allow(clippy::too_many_arguments)]
fn solve_rule_gate<B: PhysicalMlpBackend>(
    backend: &B,
    dest_label: &str,
    slots: &HashMap<String, EmbeddedSlot>,
    guard_atoms: &[GuardExpr],
    extra_keys: &[(&str, Option<&str>)],
    is_wta: bool,
    max_error: f32,
) -> Result<(SolvedGate, Option<Vec<f32>>, f32)> {
    let d = backend.d_model();
    let extra_names: Vec<&str> = extra_keys.iter().map(|(s, _)| *s).collect();
    let (lock_named, c1_scale) = backend.select_rule_lock(guard_atoms, &extra_names);
    let lock_pair = lock_named.map(|(_, w, e)| (w, e));
    let lock_vec_owned = lock_pair.map(|(w, _)| w.to_vec());

    // Collect `SlotReaderView`s for all referenced guard and data-key slots
    let mut guard_views: Vec<(&GuardExpr, Option<SlotReaderView<'_>>)> =
        Vec::with_capacity(guard_atoms.len());
    for at in guard_atoms {
        match at {
            GuardExpr::PoleEq { slot, .. } | GuardExpr::IsJust { slot } => {
                let vw = backend.slot_view(slot, guard_atoms, lock_named)?;
                guard_views.push((at, Some(vw)));
            }
            GuardExpr::IsNothing { slot } => {
                // `IsNothing` measures raw empty envelope without dividing by active lock ratio
                let vw = backend.slot_view(slot, guard_atoms, None)?;
                guard_views.push((at, Some(vw)));
            }
            _ => guard_views.push((at, None)),
        }
    }

    let mut key_views: Vec<(&str, Option<&str>, SlotReaderView<'_>)> =
        Vec::with_capacity(extra_keys.len());
    for &(sn, p_opt) in extra_keys {
        let vw = backend.slot_view(sn, guard_atoms, lock_named)?;
        key_views.push((sn, p_opt, vw));
    }

    let mut ctrl_terms: Vec<ControlGuardTerm<'_>> = Vec::new();
    for (at, vw_opt) in &guard_views {
        match at {
            GuardExpr::PoleEq { slot, pole } => {
                let vw = vw_opt.as_ref().expect("PoleEq view");
                ctrl_terms.push(ControlGuardTerm {
                    kind: ControlGuardKind::PoleEq {
                        slot: &slots[slot],
                        r_c0_opt: vw.r_c0_opt,
                        r_intr: vw.r_intr,
                        pole: pole.as_str(),
                        env: vw.env,
                    },
                });
            }
            GuardExpr::IsJust { slot } => {
                let covered = extra_keys
                    .iter()
                    .any(|(s, po)| *s == slot && po.is_some());
                if !covered {
                    let vw = vw_opt.as_ref().expect("IsJust view");
                    if let Some(rc0) = vw.r_c0_opt {
                        ctrl_terms.push(ControlGuardTerm {
                            kind: ControlGuardKind::IsJust {
                                r_c0: rc0,
                                env: vw.env,
                            },
                        });
                    }
                }
            }
            GuardExpr::IsNothing { .. } => {
                let vw = vw_opt.as_ref().expect("IsNothing view");
                if let Some(rc0) = vw.r_c0_opt {
                    ctrl_terms.push(ControlGuardTerm {
                        kind: ControlGuardKind::IsNothing {
                            r_c0: rc0,
                            env: vw.env,
                        },
                    });
                }
            }
            _ => {}
        }
    }

    let data_terms: Vec<DataKeyTerm<'_>> = key_views
        .iter()
        .map(|(sn, p_opt, vw)| DataKeyTerm {
            slot: &slots[*sn],
            r_c0_opt: vw.r_c0_opt,
            r_intr: vw.r_intr,
            pole_opt: *p_opt,
            env: vw.env,
            is_wta_regenerate: is_wta,
        })
        .collect();

    let ctx = format!("{} -> {}", backend.layer_label(), dest_label);
    let t0_veto = backend.t0_veto_for_lock(lock_named.map(|(nm, _, _)| nm));
    let sg = solve_minimax_cone_gate_with_t0_veto(
        &ctx,
        d,
        backend.gate_ref_c1(),
        lock_pair,
        &ctrl_terms,
        &data_terms,
        backend.bg_x_rows(),
        t0_veto,
        max_error,
    )?;
    Ok((sg, lock_vec_owned, c1_scale))
}

/// Erase all physical subspace columns of `target_slot` using calibrated coordinate readers
/// (unconditionally via linear SwiGLU pairs in standalone `Clear`, or self/guard-gated so background
/// tokens in `OverlayScope` suffer ZERO perturbation!).
#[allow(clippy::too_many_arguments)]
fn emit_slot_erasure<B: PhysicalMlpBackend>(
    backend: &B,
    target_slot: &str,
    slots: &HashMap<String, EmbeddedSlot>,
    guard_atoms: &[GuardExpr],
    unconditional_clear: bool,
    g_rows: &mut Vec<Vec<f32>>,
    u_rows: &mut Vec<Vec<f32>>,
    d_cols: &mut Vec<Vec<f32>>,
) -> Result<()> {
    let d = backend.d_model();
    let sl = &slots[target_slot];
    if sl.width == 0 {
        return Ok(());
    }
    let Some(cur_amp) = backend.current_slot_raw_amp(target_slot) else {
        return Ok(());
    };

    if unconditional_clear && backend.is_exact_unit_standalone() {
        let u_const1 = backend.plateau_carrier();
        for c in 0..sl.width {
            let u_col: Vec<f32> = (0..d).map(|r| sl.u_rm[r * sl.width + c]).collect();
            let neg_out: Vec<f32> = (0..d).map(|j| -u_col[j]).collect();
            emit_linear_swiglu_pair(u_const1, &u_col, &neg_out, g_rows, u_rows, d_cols);
        }
        return Ok(());
    }

    // Gated coordinate-ratio erasure (works identically for Standalone `Replace` AND Graft `Clear`/`Replace`!)
    let clear_guard_vec: Vec<GuardExpr>;
    let eff_atoms: &[GuardExpr] = if unconditional_clear && sl.decl.is_optional {
        clear_guard_vec = vec![GuardExpr::IsJust {
            slot: target_slot.to_string(),
        }];
        &clear_guard_vec
    } else {
        guard_atoms
    };

    let (sg, _lk, c1_scale) = solve_rule_gate(
        backend,
        &format!("erase({})", target_slot),
        slots,
        eff_atoms,
        &[],
        false,
        1.5e-3,
    )?;
    let (lock_named, _) = backend.select_rule_lock(eff_atoms, &[target_slot]);
    let vw = backend.slot_view(target_slot, eff_atoms, lock_named)?;
    let carrier = backend.plateau_carrier();

    if let Some(rc0) = vw.r_c0_opt {
        let col_amp = cur_amp * std::f32::consts::FRAC_1_SQRT_2;
        let neg_u0: Vec<f32> = (0..d)
            .map(|r| -col_amp * sl.u_rm[r * sl.width])
            .collect();
        emit_gated_linear_swiglu_scaled(
            &sg.z_vec,
            carrier,
            c1_scale,
            rc0,
            &neg_u0,
            sg.alpha,
            sg.delta,
            g_rows,
            u_rows,
            d_cols,
        );
        for (c, r_in) in vw.r_intr.iter().enumerate() {
            let neg_uc: Vec<f32> = (0..d)
                .map(|r| -col_amp * sl.u_rm[r * sl.width + 1 + c])
                .collect();
            emit_gated_linear_swiglu_scaled(
                &sg.z_vec,
                carrier,
                c1_scale,
                r_in,
                &neg_uc,
                sg.alpha,
                sg.delta,
                g_rows,
                u_rows,
                d_cols,
            );
        }
    } else {
        for (c, r_in) in vw.r_intr.iter().enumerate() {
            let neg_uc: Vec<f32> = (0..d)
                .map(|r| -cur_amp * sl.u_rm[r * sl.width + c])
                .collect();
            emit_gated_linear_swiglu_scaled(
                &sg.z_vec,
                carrier,
                c1_scale,
                r_in,
                &neg_uc,
                sg.alpha,
                sg.delta,
                g_rows,
                u_rows,
                d_cols,
            );
        }
    }
    Ok(())
}

/// Compile a single `MlpStmt` into SwiGLU `(gate_proj, up_proj, down_proj)` rows across ANY backend.
#[allow(clippy::too_many_arguments)]
pub fn compile_mlp_stmt_physical<B: PhysicalMlpBackend>(
    backend: &mut B,
    m_st: &MlpStmt,
    slots: &HashMap<String, EmbeddedSlot>,
    chart_map: &HashMap<String, &ChartDecl>,
    table_map: &HashMap<String, &TableDecl>,
    g_rows: &mut Vec<Vec<f32>>,
    u_rows: &mut Vec<Vec<f32>>,
    d_cols: &mut Vec<Vec<f32>>,
) -> Result<()> {
    let d = backend.d_model();

    match m_st {
        MlpStmt::Clear { slots: c_slots, .. } => {
            for cs in c_slots {
                emit_slot_erasure(backend, cs, slots, &[], true, g_rows, u_rows, d_cols)?;
                backend.record_slot_write(cs, None);
            }
        }
        MlpStmt::Write {
            write_kind,
            guard,
            dest_slot,
            expr,
            ..
        } => {
            let dst_sl = &slots[dest_slot];
            let guard_atoms = flatten_guard_atoms_ir(guard);

            // 1. If `WriteKind::Replace`, erase existing projection of `dest_slot` under `guard` first!
            if *write_kind == WriteKind::Replace {
                emit_slot_erasure(
                    backend,
                    dest_slot,
                    slots,
                    &guard_atoms,
                    false,
                    g_rows,
                    u_rows,
                    d_cols,
                )?;
            }

            let a_write = backend.write_multiplier_for_dest(dest_slot);
            let carrier = backend.plateau_carrier().to_vec();
            let w_c1_fallback = backend.gate_ref_c1().to_vec();

            let emit_discrete_rule = |backend_ref: &B,
                                      extra_keys: &[(&str, Option<&str>)],
                                      ov: Vec<f32>,
                                      is_wta: bool,
                                      max_err: f32,
                                      g_out: &mut Vec<Vec<f32>>,
                                      u_out: &mut Vec<Vec<f32>>,
                                      d_out: &mut Vec<Vec<f32>>|
             -> Result<()> {
                let (sg, lk_opt, c1_scale) = solve_rule_gate(
                    backend_ref,
                    dest_slot,
                    slots,
                    &guard_atoms,
                    extra_keys,
                    is_wta,
                    max_err,
                )?;
                let up_ref = lk_opt.as_deref().unwrap_or(&w_c1_fallback);
                emit_gated_linear_swiglu_scaled(
                    &sg.z_vec,
                    &carrier,
                    c1_scale,
                    up_ref,
                    &ov,
                    sg.alpha,
                    sg.delta,
                    g_out,
                    u_out,
                    d_out,
                );
                Ok(())
            };

            match expr {
                ValueExpr::ConstPole { pole, .. } => {
                    let ov = backend.encode_dest_pole(dest_slot, pole)?;
                    emit_discrete_rule(backend, &[], ov, false, 1.5e-3, g_rows, u_rows, d_cols)?;
                }
                ValueExpr::ConstScalar { val, .. } => {
                    let ov: Vec<f32> = dst_sl
                        .encode_scalar_residual(*val)
                        .into_iter()
                        .map(|v| a_write * v)
                        .collect();
                    emit_discrete_rule(backend, &[], ov, false, 1.5e-3, g_rows, u_rows, d_cols)?;
                }
                ValueExpr::CopySlot(src_nm) => {
                    let src_sl = &slots[src_nm];
                    if src_sl.codebook.poles.is_empty() {
                        // Continuous `Scalar` or polymorphic `Symbol` ($\forall a$) linear subspace transport!
                        let (sg, lk_opt, c1_scale) = solve_rule_gate(
                            backend,
                            dest_slot,
                            slots,
                            &guard_atoms,
                            &[],
                            false,
                            1.5e-3,
                        )?;
                        let (lock_named, _) =
                            backend.select_rule_lock(&guard_atoms, &[src_nm.as_str()]);
                        let vw_s = backend.slot_view(src_nm, &guard_atoms, lock_named)?;
                        let s2 = std::f32::consts::FRAC_1_SQRT_2;
                        if dst_sl.decl.is_optional {
                            let r_pres = vw_s
                                .r_c0_opt
                                .or(lk_opt.as_deref())
                                .unwrap_or(&w_c1_fallback);
                            let u0: Vec<f32> = (0..d)
                                .map(|r| {
                                    a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width]
                                })
                                .collect();
                            emit_gated_linear_swiglu_scaled(
                                &sg.z_vec, &carrier, c1_scale, r_pres, &u0, sg.alpha, sg.delta,
                                g_rows, u_rows, d_cols,
                            );
                            for (c, r_in) in vw_s.r_intr.iter().enumerate() {
                                let uc: Vec<f32> = (0..d)
                                    .map(|r| {
                                        a_write
                                            * dst_sl.decl.gain
                                            * s2
                                            * dst_sl.u_rm[r * dst_sl.width + 1 + c]
                                    })
                                    .collect();
                                emit_gated_linear_swiglu_scaled(
                                    &sg.z_vec, &carrier, c1_scale, r_in, &uc, sg.alpha, sg.delta,
                                    g_rows, u_rows, d_cols,
                                );
                            }
                        } else {
                            for (c, r_in) in vw_s.r_intr.iter().enumerate() {
                                let uc: Vec<f32> = (0..d)
                                    .map(|r| {
                                        a_write * dst_sl.decl.gain * dst_sl.u_rm[r * dst_sl.width + c]
                                    })
                                    .collect();
                                emit_gated_linear_swiglu_scaled(
                                    &sg.z_vec, &carrier, c1_scale, r_in, &uc, sg.alpha, sg.delta,
                                    g_rows, u_rows, d_cols,
                                );
                            }
                        }
                    } else {
                        for p in &src_sl.codebook.poles {
                            let ov = backend.encode_dest_pole(dest_slot, p)?;
                            emit_discrete_rule(
                                backend,
                                &[(src_nm.as_str(), Some(p.as_str()))],
                                ov,
                                false,
                                1.5e-3,
                                g_rows,
                                u_rows,
                                d_cols,
                            )?;
                        }
                    }
                }
                ValueExpr::RotateCycle { slot, step } => {
                    // Exact `SO(2)^m` group rotation on each harmonic plane `(2h, 2h+1)`
                    // (unless `dest_slot` is directly Schur-exported via `:to-answer-fiber`, where `dst_sl.width == 0`!)
                    let src_sl = &slots[slot];
                    if dst_sl.width == 0 {
                        let n_p = src_sl.codebook.poles.len() as i32;
                        for (idx_p, p) in src_sl.codebook.poles.iter().enumerate() {
                            let dst_idx = ((idx_p as i32 + *step).rem_euclid(n_p)) as usize;
                            let dp = &src_sl.codebook.poles[dst_idx];
                            let ov = backend.encode_dest_pole(dest_slot, dp)?;
                            emit_discrete_rule(
                                backend,
                                &[(slot.as_str(), Some(p.as_str()))],
                                ov,
                                false,
                                1.5e-3,
                                g_rows,
                                u_rows,
                                d_cols,
                            )?;
                        }
                    } else {
                        let periods = match &chart_map[&src_sl.decl.chart_name].geom {
                            ChartGeometry::Cycle { periods, .. } => periods,
                            _ => bail!("rotate on non-cycle chart"),
                        };
                        let mults = cycle_harmonic_multipliers(periods);
                        let (sg, lk_opt, c1_scale) = solve_rule_gate(
                            backend,
                            dest_slot,
                            slots,
                            &guard_atoms,
                            &[],
                            false,
                            1.5e-3,
                        )?;
                        let (lock_named, _) =
                            backend.select_rule_lock(&guard_atoms, &[slot.as_str()]);
                        let vw_s = backend.slot_view(slot, &guard_atoms, lock_named)?;
                        let s2 = std::f32::consts::FRAC_1_SQRT_2;
                        let col_off = if dst_sl.decl.is_optional {
                            let r_pres = vw_s
                                .r_c0_opt
                                .or(lk_opt.as_deref())
                                .unwrap_or(&w_c1_fallback);
                            let u0: Vec<f32> = (0..d)
                                .map(|r| {
                                    a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width]
                                })
                                .collect();
                            emit_gated_linear_swiglu_scaled(
                                &sg.z_vec, &carrier, c1_scale, r_pres, &u0, sg.alpha, sg.delta,
                                g_rows, u_rows, d_cols,
                            );
                            1usize
                        } else {
                            0usize
                        };
                        let g_mult = if dst_sl.decl.is_optional {
                            a_write * dst_sl.decl.gain * s2
                        } else {
                            a_write * dst_sl.decl.gain
                        };
                        for (h, (&t_per, &mult)) in periods.iter().zip(mults.iter()).enumerate() {
                            let theta = 2.0
                                * std::f64::consts::PI
                                * ((mult as i64 * (*step as i64)) as f64)
                                / (t_per as f64);
                            let cs = theta.cos() as f32;
                            let sn = theta.sin() as f32;
                            let r_cos: Vec<f32> = (0..d)
                                .map(|j| cs * vw_s.r_intr[2 * h][j] - sn * vw_s.r_intr[2 * h + 1][j])
                                .collect();
                            let r_sin: Vec<f32> = (0..d)
                                .map(|j| sn * vw_s.r_intr[2 * h][j] + cs * vw_s.r_intr[2 * h + 1][j])
                                .collect();
                            let u_cos: Vec<f32> = (0..d)
                                .map(|r| g_mult * dst_sl.u_rm[r * dst_sl.width + col_off + 2 * h])
                                .collect();
                            let u_sin: Vec<f32> = (0..d)
                                .map(|r| {
                                    g_mult * dst_sl.u_rm[r * dst_sl.width + col_off + 2 * h + 1]
                                })
                                .collect();
                            emit_gated_linear_swiglu_scaled(
                                &sg.z_vec, &carrier, c1_scale, &r_cos, &u_cos, sg.alpha, sg.delta,
                                g_rows, u_rows, d_cols,
                            );
                            emit_gated_linear_swiglu_scaled(
                                &sg.z_vec, &carrier, c1_scale, &r_sin, &u_sin, sg.alpha, sg.delta,
                                g_rows, u_rows, d_cols,
                            );
                        }
                    }
                }
                ValueExpr::SlideScalar { slot, scale, shift } => {
                    let (sg, lk_opt, c1_scale) = solve_rule_gate(
                        backend,
                        dest_slot,
                        slots,
                        &guard_atoms,
                        &[],
                        false,
                        1.5e-3,
                    )?;
                    let (lock_named, _) = backend.select_rule_lock(&guard_atoms, &[slot.as_str()]);
                    let vw_s = backend.slot_view(slot, &guard_atoms, lock_named)?;
                    let r_ref = vw_s
                        .r_c0_opt
                        .or(lk_opt.as_deref())
                        .unwrap_or(&w_c1_fallback);
                    let r_affine: Vec<f32> = (0..d)
                        .map(|j| (*scale) * vw_s.r_intr[0][j] + (*shift) * r_ref[j])
                        .collect();
                    let s2 = std::f32::consts::FRAC_1_SQRT_2;
                    if dst_sl.decl.is_optional {
                        let u0: Vec<f32> = (0..d)
                            .map(|r| {
                                a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width]
                            })
                            .collect();
                        let u1: Vec<f32> = (0..d)
                            .map(|r| {
                                a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width + 1]
                            })
                            .collect();
                        emit_gated_linear_swiglu_scaled(
                            &sg.z_vec, &carrier, c1_scale, r_ref, &u0, sg.alpha, sg.delta, g_rows,
                            u_rows, d_cols,
                        );
                        emit_gated_linear_swiglu_scaled(
                            &sg.z_vec, &carrier, c1_scale, &r_affine, &u1, sg.alpha, sg.delta,
                            g_rows, u_rows, d_cols,
                        );
                    } else {
                        let u0: Vec<f32> = (0..d)
                            .map(|r| a_write * dst_sl.decl.gain * dst_sl.u_rm[r])
                            .collect();
                        emit_gated_linear_swiglu_scaled(
                            &sg.z_vec, &carrier, c1_scale, &r_affine, &u0, sg.alpha, sg.delta,
                            g_rows, u_rows, d_cols,
                        );
                    }
                }
                ValueExpr::SplineScalar {
                    slot,
                    knots,
                    max_error,
                    solved_beta,
                } => {
                    let src_sl = &slots[slot];
                    let (lo, hi) = match &chart_map[&src_sl.decl.chart_name].geom {
                        ChartGeometry::Scalar { lo, hi } => (*lo as f32, *hi as f32),
                        _ => bail!("spline on non-scalar chart"),
                    };
                    let gate_err = (*max_error * 0.25).clamp(1e-4, 5e-3);
                    let (sg, lk_opt, c1_scale) = solve_rule_gate(
                        backend,
                        dest_slot,
                        slots,
                        &guard_atoms,
                        &[],
                        false,
                        gate_err,
                    )?;
                    let (lock_named, _) = backend.select_rule_lock(&guard_atoms, &[slot.as_str()]);
                    let vw_s = backend.slot_view(slot, &guard_atoms, lock_named)?;
                    let r_ref_src = vw_s
                        .r_c0_opt
                        .or(lk_opt.as_deref())
                        .unwrap_or(&w_c1_fallback);

                    let s2 = std::f32::consts::FRAC_1_SQRT_2;
                    let (u_val, opt_u0) = if dst_sl.decl.is_optional {
                        let u0: Vec<f32> = (0..d)
                            .map(|r| {
                                a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width]
                            })
                            .collect();
                        let u1: Vec<f32> = (0..d)
                            .map(|r| {
                                a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width + 1]
                            })
                            .collect();
                        (u1, Some(u0))
                    } else {
                        let u0: Vec<f32> = (0..d)
                            .map(|r| a_write * dst_sl.decl.gain * dst_sl.u_rm[r])
                            .collect();
                        (u0, None)
                    };
                    if let Some(u0) = opt_u0 {
                        emit_gated_linear_swiglu_scaled(
                            &sg.z_vec, &carrier, c1_scale, r_ref_src, &u0, sg.alpha, sg.delta,
                            g_rows, u_rows, d_cols,
                        );
                    }

                    let slopes: Vec<f32> = knots
                        .windows(2)
                        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
                        .collect();
                    let (x0, y0) = knots[0];
                    let s0 = slopes[0];
                    let r_base: Vec<f32> = (0..d)
                        .map(|j| s0 * vw_s.r_intr[0][j] + (y0 - s0 * x0) * r_ref_src[j])
                        .collect();
                    emit_gated_linear_swiglu_scaled(
                        &sg.z_vec, &carrier, c1_scale, &r_base, &u_val, sg.alpha, sg.delta, g_rows,
                        u_rows, d_cols,
                    );

                    // Build Zero-On Guard Annihilator `psi_zero_on [d]` (`=== 0.0` when `guard` holds,
                    // `<= -m_veto` when any discrete/empty guard predicate fails -> zero knot shift!).
                    let beta = *solved_beta;
                    let u_span = (hi - lo).abs().max(4.0);
                    let m_veto = beta * u_span + 14.0;
                    let mut psi_zero_on = vec![0.0f32; d];
                    let mut opt_guard_presence: Option<Vec<f32>> = None;

                    for at in &guard_atoms {
                        match at {
                            GuardExpr::PoleEq {
                                slot: g_sl_nm,
                                pole,
                            } => {
                                let g_sl = &slots[g_sl_nm];
                                let g_vw = backend.slot_view(g_sl_nm, &guard_atoms, lock_named)?;
                                let vp = g_sl.codebook.intrinsic_vec(pole);
                                let rho = g_sl
                                    .codebook
                                    .max_rival_cos_for_pole(pole)
                                    .clamp(-1.0, 0.90) as f32;
                                let gap = (1.0 - rho).max(0.08);
                                let sc_v = m_veto / gap;
                                if let Some(rc0_g) = g_vw.r_c0_opt {
                                    for j in 0..d {
                                        let mut dot = 0.0f32;
                                        for c in 0..g_sl.codebook.dim {
                                            dot += g_vw.r_intr[c][j] * vp[c];
                                        }
                                        psi_zero_on[j] += sc_v * (dot - rc0_g[j]);
                                    }
                                    if backend.is_exact_unit_standalone() {
                                        for j in 0..d {
                                            psi_zero_on[j] += m_veto * (rc0_g[j] - carrier[j]);
                                        }
                                    } else if g_sl_nm != slot && opt_guard_presence.is_none() {
                                        opt_guard_presence = Some(rc0_g.to_vec());
                                    }
                                } else if backend.is_exact_unit_standalone() {
                                    for j in 0..d {
                                        let mut dot = 0.0f32;
                                        for c in 0..g_sl.codebook.dim {
                                            dot += g_vw.r_intr[c][j] * vp[c];
                                        }
                                        psi_zero_on[j] += sc_v * (dot - carrier[j]);
                                    }
                                }
                            }
                            GuardExpr::IsJust { slot: g_sl_nm } => {
                                let g_vw = backend.slot_view(g_sl_nm, &guard_atoms, lock_named)?;
                                if let Some(rc0_g) = g_vw.r_c0_opt {
                                    if backend.is_exact_unit_standalone() {
                                        for j in 0..d {
                                            psi_zero_on[j] += m_veto * (rc0_g[j] - carrier[j]);
                                        }
                                    } else if g_sl_nm != slot && opt_guard_presence.is_none() {
                                        opt_guard_presence = Some(rc0_g.to_vec());
                                    }
                                }
                            }
                            GuardExpr::IsNothing { slot: g_sl_nm } => {
                                let g_vw = backend.slot_view(g_sl_nm, &guard_atoms, None)?;
                                if let Some(rc0_g) = g_vw.r_c0_opt {
                                    let sc_n = m_veto / g_vw.env.a_min.max(0.50);
                                    for j in 0..d {
                                        psi_zero_on[j] -= sc_n * rc0_g[j];
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Select `r_up_hinge`: equals `1.0` when active & guard holds, `0.0` on background & empty optional guard!
                    let r_up_hinge: &[f32] = opt_guard_presence
                        .as_deref()
                        .or(lk_opt.as_deref())
                        .unwrap_or(r_ref_src);

                    for j_k in 1..slopes.len() {
                        let ds = slopes[j_k] - slopes[j_k - 1];
                        if ds.abs() < 1e-7 {
                            continue;
                        }
                        let x_k = knots[j_k].0;
                        let g_hinge: Vec<f32> = (0..d)
                            .map(|j| {
                                beta * (vw_s.r_intr[0][j] - x_k * r_ref_src[j]) + psi_zero_on[j]
                            })
                            .collect();
                        let up_hinge: Vec<f32> =
                            (0..d).map(|j| (ds / beta) * r_up_hinge[j]).collect();
                        g_rows.push(g_hinge);
                        u_rows.push(up_hinge);
                        d_cols.push(u_val.clone());
                    }
                }
                ValueExpr::MapPoles { slot, pairs } => {
                    for (sp, dp) in pairs {
                        let ov = backend.encode_dest_pole(dest_slot, dp)?;
                        emit_discrete_rule(
                            backend,
                            &[(slot.as_str(), Some(sp.as_str()))],
                            ov,
                            false,
                            1.5e-3,
                            g_rows,
                            u_rows,
                            d_cols,
                        )?;
                    }
                }
                ValueExpr::LookupTable {
                    table, args, shard, ..
                } => {
                    let td = table_map[table];
                    // Propagate `td.max_error` into per-row SwiGLU plateau leakage bound!
                    let active_cnt = td.rows.iter().filter(|r| r.val.is_some()).count().max(1);
                    let row_max_err = ((td.max_error as f32) / (active_cnt as f32).sqrt())
                        .clamp(1e-4, 1.5e-2);
                    for (r_idx, r) in td.rows.iter().enumerate() {
                        if !shard.map_or(true, |(s_i, s_n)| r_idx % s_n == s_i) {
                            continue;
                        }
                        if let Some(vp) = &r.val {
                            let pairs: Vec<(&str, Option<&str>)> = args
                                .iter()
                                .zip(r.keys.iter())
                                .filter_map(|(a, kp)| match kp {
                                    TableKeyPat::Wildcard => None,
                                    TableKeyPat::Empty => Some((a.as_str(), None)),
                                    TableKeyPat::Pole(p) => Some((a.as_str(), Some(p.as_str()))),
                                })
                                .collect();
                            let ov = backend.encode_dest_pole(dest_slot, vp)?;
                            emit_discrete_rule(
                                backend,
                                &pairs,
                                ov,
                                false,
                                row_max_err,
                                g_rows,
                                u_rows,
                                d_cols,
                            )?;
                        }
                    }
                }
                ValueExpr::BilinearSlice {
                    sel_slot,
                    val_slot,
                    slices,
                } => {
                    for (sp, inner) in slices {
                        for (vp, op) in inner {
                            let ov = backend.encode_dest_pole(dest_slot, op)?;
                            emit_discrete_rule(
                                backend,
                                &[
                                    (sel_slot.as_str(), Some(sp.as_str())),
                                    (val_slot.as_str(), Some(vp.as_str())),
                                ],
                                ov,
                                false,
                                1.5e-3,
                                g_rows,
                                u_rows,
                                d_cols,
                            )?;
                        }
                    }
                }
                ValueExpr::Regenerate { raw_slot } => {
                    let raw_sl = &slots[raw_slot];
                    if raw_sl.codebook.poles.is_empty() {
                        // Continuous `Scalar` or polymorphic `Symbol` post-`attend` regeneration:
                        // gated linear transport locked on `raw_slot`'s own presence cone `r_c0`!
                        let mut regen_guard = guard_atoms.clone();
                        regen_guard.push(GuardExpr::IsJust {
                            slot: raw_slot.clone(),
                        });
                        let (sg, lk_opt, c1_scale) = solve_rule_gate(
                            backend,
                            dest_slot,
                            slots,
                            &regen_guard,
                            &[],
                            false,
                            1.5e-3,
                        )?;
                        let (lock_named, _) =
                            backend.select_rule_lock(&regen_guard, &[raw_slot.as_str()]);
                        let vw_r = backend.slot_view(raw_slot, &regen_guard, lock_named)?;
                        let s2 = std::f32::consts::FRAC_1_SQRT_2;
                        if dst_sl.decl.is_optional {
                            let r_pres = vw_r
                                .r_c0_opt
                                .or(lk_opt.as_deref())
                                .unwrap_or(&w_c1_fallback);
                            let u0: Vec<f32> = (0..d)
                                .map(|r| {
                                    a_write * dst_sl.decl.gain * s2 * dst_sl.u_rm[r * dst_sl.width]
                                })
                                .collect();
                            emit_gated_linear_swiglu_scaled(
                                &sg.z_vec, &carrier, c1_scale, r_pres, &u0, sg.alpha, sg.delta,
                                g_rows, u_rows, d_cols,
                            );
                            for (c, r_in) in vw_r.r_intr.iter().enumerate() {
                                let uc: Vec<f32> = (0..d)
                                    .map(|r| {
                                        a_write
                                            * dst_sl.decl.gain
                                            * s2
                                            * dst_sl.u_rm[r * dst_sl.width + 1 + c]
                                    })
                                    .collect();
                                emit_gated_linear_swiglu_scaled(
                                    &sg.z_vec, &carrier, c1_scale, r_in, &uc, sg.alpha, sg.delta,
                                    g_rows, u_rows, d_cols,
                                );
                            }
                        } else {
                            for (c, r_in) in vw_r.r_intr.iter().enumerate() {
                                let uc: Vec<f32> = (0..d)
                                    .map(|r| {
                                        a_write * dst_sl.decl.gain * dst_sl.u_rm[r * dst_sl.width + c]
                                    })
                                    .collect();
                                emit_gated_linear_swiglu_scaled(
                                    &sg.z_vec, &carrier, c1_scale, r_in, &uc, sg.alpha, sg.delta,
                                    g_rows, u_rows, d_cols,
                                );
                            }
                        }
                    } else {
                        for p in &raw_sl.codebook.poles {
                            let ov = backend.encode_dest_pole(dest_slot, p)?;
                            emit_discrete_rule(
                                backend,
                                &[(raw_slot.as_str(), Some(p.as_str()))],
                                ov,
                                true,
                                1.5e-3,
                                g_rows,
                                u_rows,
                                d_cols,
                            )?;
                        }
                    }
                }
            }

            if dst_sl.width > 0 {
                backend.record_slot_write(dest_slot, Some(a_write * dst_sl.decl.gain));
            }
        }
    }
    Ok(())
}
