//! Domain-Agnostic Standalone `.msk -> Qwen3ForCausalLM (.safetensors)` Weight Synthesizer (`src/synth.rs`).
//!
//! Compiles ANY `(defmodule ...)` Minsky program (with declarative `(defvocab ...)`, `(defunembed ...)`,
//! optional `:in-span` physical `.safetensors` subspace bindings, and all 6 geometric chart families)
//! directly into BF16-verified HuggingFace `Qwen3ForCausalLM` weights + `vocab.json` + `symbols.safetensors`,
//! routing 100% of `:mlp` lowering through the shared `src/circuit_ir.rs` Physical Circuit IR.

use crate::ast::*;
use crate::circuit_ir::{compile_mlp_stmt_physical, PhysicalMlpBackend, SlotReaderView};
use crate::codebook::{export_physical_symbol_atlas, ChartCodebook, EmbeddedSlot, Sha256Rng};
use crate::gate_solver::SignalEnvelope;
use crate::linalg::qr_orthonormalize;
use crate::qwen3::{build_inv_freq, Qwen3Config, Qwen3Layer, Qwen3Model};
use crate::rope_solver::{select_frozen_nope_dims, solve_rope_kernel};
use crate::safetensors_io::SafetensorsStore;
use crate::typecheck::flatten_guard_atoms;
use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandaloneVocabFile {
    pub bos_token: String,
    pub bos_id: usize,
    pub token_to_id: HashMap<String, usize>,
    pub id_to_token: Vec<String>,
}

pub struct StandaloneBuildSummary {
    pub module_name: String,
    pub d_model: usize,
    pub num_layers: usize,
    pub peak_cols: usize,
    pub total_active_neurons: usize,
}

struct StandaloneMlpEnv<'a> {
    layer_idx: usize,
    d: usize,
    u_const1: &'a [f32],
    slots: &'a HashMap<String, EmbeddedSlot>,
    readers: HashMap<String, (Option<Vec<f32>>, Vec<Vec<f32>>)>,
}

impl<'a> StandaloneMlpEnv<'a> {
    fn new(
        layer_idx: usize,
        d: usize,
        u_const1: &'a [f32],
        slots: &'a HashMap<String, EmbeddedSlot>,
    ) -> Self {
        let mut readers = HashMap::with_capacity(slots.len());
        for (sn, sl) in slots {
            readers.insert(sn.clone(), standalone_slot_readers(sl));
        }
        Self {
            layer_idx,
            d,
            u_const1,
            slots,
            readers,
        }
    }
}

impl<'a> PhysicalMlpBackend for StandaloneMlpEnv<'a> {
    fn d_model(&self) -> usize {
        self.d
    }

    fn layer_label(&self) -> String {
        format!("standalone L{}", self.layer_idx)
    }

    fn is_exact_unit_standalone(&self) -> bool {
        true
    }

    fn gate_ref_c1(&self) -> &[f32] {
        self.u_const1
    }

    fn plateau_carrier(&self) -> &[f32] {
        self.u_const1
    }

    fn bg_x_rows(&self) -> Option<(&[f32], usize)> {
        None
    }

    fn select_rule_lock<'b>(
        &'b self,
        _guard_atoms: &[GuardExpr],
        _extra_slots: &[&str],
    ) -> (Option<(&'b str, &'b [f32], SignalEnvelope)>, f32) {
        (None, 1.0)
    }

    fn slot_view<'b>(
        &'b self,
        slot_name: &str,
        _guard_atoms: &[GuardExpr],
        _lock_info: Option<(&str, &[f32], SignalEnvelope)>,
    ) -> Result<SlotReaderView<'b>> {
        let (c0_opt, r_intr) = self
            .readers
            .get(slot_name)
            .ok_or_else(|| anyhow!("missing standalone reader for '{}'", slot_name))?;
        Ok(SlotReaderView {
            r_c0_opt: c0_opt.as_deref(),
            r_intr: r_intr.as_slice(),
            env: SignalEnvelope::ideal_standalone(),
        })
    }

    fn current_slot_raw_amp(&self, slot_name: &str) -> Option<f32> {
        self.slots.get(slot_name).map(|s| s.decl.gain)
    }

    fn write_multiplier_for_dest(&self, _dest_slot: &str) -> f32 {
        1.0
    }

    fn encode_dest_pole(&self, dest_slot: &str, pole: &str) -> Result<Vec<f32>> {
        Ok(self.slots[dest_slot].encode_unit_residual(pole))
    }

    fn record_slot_write(&mut self, _slot_name: &str, _new_raw_amp: Option<f32>) {}
}

pub fn synthesize_standalone(
    prog: &CheckedProgram,
    out_dir: &Path,
) -> Result<StandaloneBuildSummary> {
    let st = match &prog.mode {
        ModuleMode::Standalone(s) => s,
        _ => bail!("`minskyc build` expects a standalone (defmodule ...) program; use `minskyc graft` for (defgraft ...)"),
    };
    let vocab_decl = prog.vocab.as_ref().ok_or_else(|| {
        anyhow!(
            "standalone module '{}' requires a `(defvocab ...)` declaration!",
            prog.name
        )
    })?;

    let d = st.d_model;
    let hd = st.head_dim;
    let nh = st.num_heads;
    let nkv = st.num_kv_heads;
    let gqa = nh / nkv;
    let inter = st.intermediate_size;
    let rope_theta = st.rope_theta;
    let max_ctx_f = (st.max_context.max(512)) as f32;

    let mut codebooks: HashMap<String, ChartCodebook> = HashMap::new();
    for cd in &prog.charts {
        codebooks.insert(cd.name.clone(), ChartCodebook::build(cd)?);
    }
    let chart_map: HashMap<String, &ChartDecl> =
        prog.charts.iter().map(|c| (c.name.clone(), c)).collect();
    let slice_map: HashMap<String, SubspaceSlice> = prog
        .slices
        .iter()
        .map(|s| (s.slot_name.clone(), s.clone()))
        .collect();

    let atlas_paths: HashMap<String, PathBuf> = prog
        .atlases
        .iter()
        .map(|a| (a.name.clone(), a.path.clone()))
        .collect();
    let mut atlas_stores: HashMap<String, SafetensorsStore> = HashMap::new();
    let mut pinned_raw: HashMap<String, Vec<f32>> = HashMap::new();
    let mut total_pinned_w = 0usize;
    for sd in &prog.slots {
        if let Some(pin) = &sd.pinned_span {
            if !atlas_stores.contains_key(&pin.atlas_name) {
                atlas_stores.insert(
                    pin.atlas_name.clone(),
                    SafetensorsStore::open_dir_or_file(&atlas_paths[&pin.atlas_name])?,
                );
            }
            let (_, data) = atlas_stores[&pin.atlas_name].load_f32(&pin.tensor_name)?;
            let w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
            let q = qr_orthonormalize(&data, d, w)?;
            total_pinned_w += w;
            pinned_raw.insert(sd.name.clone(), q);
        }
    }
    if total_pinned_w + prog.peak_cols_used > d {
        bail!(
            "SubspaceBudgetExceeded: {} pinned :in-span cols + {} floating cols > d_model {}",
            total_pinned_w,
            prog.peak_cols_used,
            d
        );
    }

    // 1. Construct Deterministic Stiefel Orthonormal Residual Basis `U_ambient [d, d]`
    //    strictly in the orthogonal complement of all pinned `:in-span` subspaces.
    let mut rng = Sha256Rng::new(&format!("minsky::standalone_basis::{}", prog.name));
    let mut u_ambient = vec![0.0f32; d * d];
    if pinned_raw.is_empty() {
        u_ambient[0] = 1.0;
        u_ambient[d + 1] = 1.0;
        let sub_d = d - 2;
        let mut sub_seed = vec![0.0f32; sub_d * sub_d];
        for v in &mut sub_seed {
            *v = rng.next_normal() as f32;
        }
        let sub_q = qr_orthonormalize(&sub_seed, sub_d, sub_d)?;
        for r in 0..sub_d {
            for c in 0..sub_d {
                u_ambient[(r + 2) * d + (c + 2)] = sub_q[r * sub_d + c];
            }
        }
    } else {
        let mut seed_mat = vec![0.0f32; d * d];
        let mut p_off = 0usize;
        for sd in &prog.slots {
            if let Some(q) = pinned_raw.get(&sd.name) {
                let w = q.len() / d;
                for r in 0..d {
                    for c in 0..w {
                        seed_mat[r * d + p_off + c] = q[r * w + c];
                    }
                }
                p_off += w;
            }
        }
        for r in 0..d {
            for c in p_off..d {
                seed_mat[r * d + c] = rng.next_normal() as f32;
            }
        }
        let full_q = qr_orthonormalize(&seed_mat, d, d)?;
        let float_cols = d - p_off;
        for r in 0..d {
            for c in 0..float_cols {
                u_ambient[r * d + c] = full_q[r * d + p_off + c];
            }
            for c in 0..p_off {
                u_ambient[r * d + float_cols + c] = full_q[r * d + c];
            }
        }
    }

    let col_vec = |col: usize| -> Vec<f32> { (0..d).map(|r| u_ambient[r * d + col]).collect() };
    let u_const1 = col_vec(0);
    let u_ballast = col_vec(1);

    let ballast_exp = (4.0 * (d as f32).sqrt()).log2().ceil() as i32;
    let ballast_amp = 2.0f32.powi(ballast_exp);
    let rms_target = ballast_amp / (d as f32).sqrt();

    let mut slots: HashMap<String, EmbeddedSlot> = HashMap::new();
    for sd in &prog.slots {
        let cb = codebooks[&sd.chart_name].clone();
        let sl = if let Some(q) = pinned_raw.get(&sd.name) {
            let w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
            EmbeddedSlot::new_pinned(sd.clone(), q, d, w, cb)?
        } else {
            EmbeddedSlot::new(sd.clone(), &slice_map[&sd.name], &u_ambient, d, d, cb)
        };
        slots.insert(sd.name.clone(), sl);
    }
    let table_map: HashMap<String, &TableDecl> =
        prog.tables.iter().map(|t| (t.name.clone(), t)).collect();

    // 2. Materialize Declarative `(defvocab ...)` into `embed_tokens [V, D]` & `StandaloneVocabFile`
    let v_sz = st.vocab_size;
    if 1 + vocab_decl.entries.len() > v_sz {
        bail!(
            "defvocab declares {} tokens (+ BOS) > :vocab-size {}",
            vocab_decl.entries.len(),
            v_sz
        );
    }
    let mut embed_tokens = vec![0.0f32; v_sz * d];
    let mut token_to_id: HashMap<String, usize> = HashMap::new();
    let mut id_to_token: Vec<String> = Vec::with_capacity(v_sz);

    token_to_id.insert(vocab_decl.bos_token.clone(), 0);
    id_to_token.push(vocab_decl.bos_token.clone());
    for j in 0..d {
        embed_tokens[j] = u_const1[j] - ballast_amp * u_ballast[j];
    }

    let encode_slot_inits = |inits: &[(String, VocabSlotInit)], row: &mut [f32]| {
        for j in 0..d {
            row[j] = u_const1[j] + ballast_amp * u_ballast[j];
        }
        for (slot_nm, v_init) in inits {
            if let Some(esl) = slots.get(slot_nm) {
                let enc = match v_init {
                    VocabSlotInit::Pole(p) => esl.encode_unit_residual(p),
                    VocabSlotInit::Scalar(val) => esl.encode_scalar_residual(*val),
                    VocabSlotInit::SymbolLit(lit) => esl.encode_symbol_residual(lit),
                };
                for j in 0..d {
                    row[j] += enc[j];
                }
            }
        }
    };

    for entry in &vocab_decl.entries {
        let tid = id_to_token.len();
        if token_to_id.insert(entry.surface.clone(), tid).is_some() {
            bail!("duplicate token '{}' in (defvocab ...)", entry.surface);
        }
        id_to_token.push(entry.surface.clone());
        encode_slot_inits(&entry.inits, &mut embed_tokens[tid * d..(tid + 1) * d]);
    }
    while id_to_token.len() < v_sz {
        let tid = id_to_token.len();
        let pad_s = format!("<unused_{}>", tid);
        id_to_token.push(pad_s);
        encode_slot_inits(
            &vocab_decl.default_inits,
            &mut embed_tokens[tid * d..(tid + 1) * d],
        );
    }

    let w_bos: Vec<f32> = (0..d)
        .map(|j| 0.5 * (u_const1[j] - u_ballast[j] / ballast_amp))
        .collect();
    let w_real_tok: Vec<f32> = (0..d).map(|j| u_const1[j] - w_bos[j]).collect();

    // 3. Compile Each Layer `0..num_layers` into Exact `Qwen3Layer` Weights
    let inv_freq = build_inv_freq(hd, rope_theta);
    let half = hd / 2;
    let m_stab1 = half - 1;
    let m_stab2 = half - 2;
    let m_sink = half - 3;
    let qk_rms_target = 64.0f32;
    let stab_amp = qk_rms_target * (hd as f32).sqrt();
    let w1 = inv_freq[m_stab1];
    let w2 = inv_freq[m_stab2];
    let stab_a1 = stab_amp * (w2 / (w1 + w2)).sqrt();
    let stab_a2 = stab_amp * (w1 / (w1 + w2)).sqrt();
    let unit_qn = vec![qk_rms_target; hd];
    let unit_kn = vec![qk_rms_target; hd];
    let unit_ones = vec![1.0f32; hd];

    let mut compiled_layers = Vec::with_capacity(st.num_layers);
    let mut total_active_neurons = 0usize;

    for ld in &prog.layers {
        let mut q_proj = vec![0.0f32; nh * hd * d];
        let mut k_proj = vec![0.0f32; nkv * hd * d];
        let mut v_proj = vec![0.0f32; nkv * hd * d];
        let mut o_proj = vec![0.0f32; d * nh * hd];

        for kh in 0..nkv {
            for j in 0..d {
                k_proj[(kh * hd + m_stab1) * d + j] = stab_a1 * u_const1[j];
                k_proj[(kh * hd + m_stab2) * d + j] = stab_a2 * u_const1[j];
            }
        }
        for qh in 0..nh {
            for j in 0..d {
                q_proj[(qh * hd + half + m_stab1) * d + j] = stab_a1 * u_const1[j];
                q_proj[(qh * hd + half + m_stab2) * d + j] = -stab_a2 * u_const1[j];
            }
        }

        if ld.attn.len() > nkv {
            bail!(
                "layer {} has {} parallel attend ops > num_kv_heads {}",
                ld.index,
                ld.attn.len(),
                nkv
            );
        }

        for (hi, a_st) in ld.attn.iter().enumerate() {
            let kh = hi;
            let qh = hi * gqa;

            let w_q_guard = build_standalone_guard_reader(&a_st.guard, &slots, &u_const1, d);
            let (w_k_raw, sym_pair_opt) =
                build_standalone_key_and_sym(&a_st.key_match, &slots, &u_const1, d);
            let bos_dot: f32 = (0..d).map(|j| w_k_raw[j] * embed_tokens[j]).sum();
            let w_k_match: Vec<f32> = (0..d).map(|j| w_k_raw[j] - bos_dot * w_bos[j]).collect();

            let hd_sqrt = (hd as f32).sqrt();
            let sharp_mult = (a_st.sharpness / 14.0).clamp(0.75, 1.50);
            let sink_score = 22.0f32 * sharp_mult;
            let sink_amp = (sink_score * hd_sqrt).sqrt();
            for j in 0..d {
                q_proj[(qh * hd + m_sink) * d + j] = sink_amp * w_q_guard[j];
                k_proj[(kh * hd + m_sink) * d + j] = sink_amp * w_bos[j];
            }

            let m_content = m_sink - 1;
            let m_dc_pos = m_content - 1;
            let mut reserved = vec![m_stab1, m_stab2, m_sink, m_content, m_dc_pos];

            if let Some((q_sym_sl, k_sym_sl)) = sym_pair_opt {
                let (_, r_q_intr) = standalone_slot_readers(q_sym_sl);
                let (_, r_k_intr) = standalone_slot_readers(k_sym_sl);
                let sym_d = r_q_intr.len();
                let nope_dims = select_frozen_nope_dims(
                    &inv_freq,
                    &unit_ones,
                    &unit_ones,
                    &reserved,
                    max_ctx_f,
                    sym_d,
                );
                if nope_dims.len() < sym_d {
                    bail!(
                        "insufficient NoPE dimensions ({} < {}) for sym= / chart=",
                        nope_dims.len(),
                        sym_d
                    );
                }
                let sym_amp = ((22.0f32 * sharp_mult) * hd_sqrt).sqrt();
                for (c, &nd) in nope_dims.iter().enumerate() {
                    reserved.push(nd % half);
                    for j in 0..d {
                        q_proj[(qh * hd + nd) * d + j] = sym_amp * r_q_intr[c][j];
                        k_proj[(kh * hd + nd) * d + j] = sym_amp * r_k_intr[c][j];
                    }
                }
                let pres_amp = ((12.0f32 * sharp_mult) * hd_sqrt).sqrt();
                for j in 0..d {
                    q_proj[(qh * hd + m_content) * d + j] = pres_amp * w_q_guard[j];
                    k_proj[(kh * hd + m_content) * d + j] = pres_amp * w_k_match[j];
                }
            } else {
                let content_amp = ((20.0f32 * sharp_mult) * hd_sqrt).sqrt();
                for j in 0..d {
                    q_proj[(qh * hd + m_content) * d + j] = content_amp * w_q_guard[j];
                    k_proj[(kh * hd + m_content) * d + j] = content_amp * w_k_match[j];
                }
            }

            if matches!(a_st.where_kernel, RopeKernel::Global) {
                let glob_amp = ((14.0f32 * sharp_mult) * hd_sqrt).sqrt();
                for j in 0..d {
                    q_proj[(qh * hd + m_dc_pos) * d + j] = glob_amp * w_q_guard[j];
                    k_proj[(kh * hd + m_dc_pos) * d + j] = glob_amp * w_real_tok[j];
                }
            } else {
                let pos_logit = 14.0f32 * sharp_mult;
                let pos_amp = (pos_logit * hd_sqrt).sqrt();
                let solved = solve_rope_kernel(
                    &a_st.where_kernel,
                    &inv_freq,
                    &unit_ones,
                    &unit_ones,
                    &reserved,
                    24,
                    pos_amp,
                )?;
                let dc_logit = pos_logit * solved.nope_dc_ratio;
                let dc_mag = (dc_logit.abs() * hd_sqrt).sqrt();
                let dc_sgn = if dc_logit >= 0.0 { 1.0f32 } else { -1.0f32 };
                for j in 0..d {
                    q_proj[(qh * hd + m_dc_pos) * d + j] = dc_mag * w_q_guard[j];
                    k_proj[(kh * hd + m_dc_pos) * d + j] = dc_sgn * dc_mag * w_real_tok[j];
                }
                for cp in solved.planes {
                    for j in 0..d {
                        q_proj[(qh * hd + cp.plane) * d + j] = cp.q_cos * w_q_guard[j];
                        q_proj[(qh * hd + half + cp.plane) * d + j] = cp.q_sin * w_q_guard[j];
                        k_proj[(kh * hd + cp.plane) * d + j] = cp.k_cos * w_real_tok[j];
                        k_proj[(kh * hd + half + cp.plane) * d + j] = cp.k_sin * w_real_tok[j];
                    }
                }
            }

            let dst_sl = &slots[&a_st.final_dest_slot];
            match &a_st.extract {
                ExtractSpec::Slot(src_nm) => {
                    let src_sl = &slots[src_nm];
                    let inv_src_g = 1.0 / src_sl.decl.gain;
                    if !src_sl.decl.is_optional && dst_sl.decl.is_optional {
                        let s2 = std::f32::consts::FRAC_1_SQRT_2;
                        for j in 0..d {
                            v_proj[(kh * hd) * d + j] = s2 * w_real_tok[j];
                        }
                        for c in 0..src_sl.width {
                            for j in 0..d {
                                v_proj[(kh * hd + 1 + c) * d + j] =
                                    s2 * inv_src_g * src_sl.u_rm[j * src_sl.width + c];
                            }
                        }
                    } else {
                        for c in 0..src_sl.width {
                            for j in 0..d {
                                v_proj[(kh * hd + c) * d + j] =
                                    inv_src_g * src_sl.u_rm[j * src_sl.width + c];
                            }
                        }
                    }
                    for r in 0..d {
                        for c in 0..dst_sl.width {
                            o_proj[r * (nh * hd) + qh * hd + c] =
                                dst_sl.decl.gain * dst_sl.u_rm[r * dst_sl.width + c];
                        }
                    }
                }
                ExtractSpec::ConstPole { pole, .. } => {
                    for j in 0..d {
                        v_proj[(kh * hd) * d + j] = w_real_tok[j];
                    }
                    let enc = dst_sl.encode_unit_residual(pole);
                    for r in 0..d {
                        o_proj[r * (nh * hd) + qh * hd] = enc[r];
                    }
                }
            }
        }

        // Compile `:mlp` statements via unified `src/circuit_ir.rs`!
        let mut g_rows: Vec<Vec<f32>> = Vec::new();
        let mut u_rows: Vec<Vec<f32>> = Vec::new();
        let mut d_cols: Vec<Vec<f32>> = Vec::new();
        let mut mlp_env = StandaloneMlpEnv::new(ld.index, d, &u_const1, &slots);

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

        if g_rows.len() > inter {
            bail!(
                "layer {} used {} SwiGLU neurons > intermediate_size {}",
                ld.index,
                g_rows.len(),
                inter
            );
        }
        total_active_neurons += g_rows.len();

        let mut gate_proj = vec![0.0f32; inter * d];
        let mut up_proj = vec![0.0f32; inter * d];
        let mut down_proj = vec![0.0f32; d * inter];
        for (ni, ((gr, ur), dc)) in g_rows
            .iter()
            .zip(u_rows.iter())
            .zip(d_cols.iter())
            .enumerate()
        {
            gate_proj[ni * d..(ni + 1) * d].copy_from_slice(gr);
            up_proj[ni * d..(ni + 1) * d].copy_from_slice(ur);
            for r in 0..d {
                down_proj[r * inter + ni] = dc[r];
            }
        }

        compiled_layers.push(Qwen3Layer {
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            intermediate_size: inter,
            input_layernorm: vec![rms_target; d],
            post_attention_layernorm: vec![rms_target; d],
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: unit_qn.clone(),
            k_norm: unit_kn.clone(),
            gate_proj,
            up_proj,
            down_proj,
        });
    }

    // 4. Compile Declarative `(defunembed ...)` into `lm_head [V, D]`
    let mut lm_head = vec![0.0f32; v_sz * d];
    for u_spec in &prog.unembeds {
        match u_spec {
            UnembedSpec::PoleTokens {
                slot,
                scale,
                pole_to_tok,
            } => {
                let out_sl = &slots[slot];
                let (_, r_intr) = standalone_slot_readers(out_sl);
                for (pole_nm, tok_s) in pole_to_tok {
                    let tid = *token_to_id.get(tok_s).ok_or_else(|| {
                        anyhow!(
                            "defunembed references token '{}' missing from defvocab!",
                            tok_s
                        )
                    })?;
                    let v_p = out_sl.codebook.intrinsic_vec(pole_nm);
                    for j in 0..d {
                        let mut s = 0.0f32;
                        for c in 0..out_sl.codebook.dim {
                            s += r_intr[c][j] * v_p[c];
                        }
                        lm_head[tid * d + j] += (*scale) * s;
                    }
                }
            }
            UnembedSpec::ScalarBuckets {
                slot,
                scale,
                anchors,
            } => {
                let out_sl = &slots[slot];
                let (c0_opt, r_intr) = standalone_slot_readers(out_sl);
                let r_ref = c0_opt.as_deref().unwrap_or(&u_const1);
                let r_x = &r_intr[0];
                let mut sorted_a: Vec<f32> = anchors.iter().map(|(a, _)| *a).collect();
                sorted_a.sort_by(f32::total_cmp);
                let max_gap = sorted_a
                    .windows(2)
                    .map(|w| (w[1] - w[0]).abs())
                    .fold(0.0f32, f32::max);
                // Exact Voronoi baseline lift: `max_k (a_k x - 0.5 a_k^2) = 0.5 x^2 - 0.5 min_k (x - a_k)^2 >= -0.125 * max_gap^2`
                // on `[a_min, a_max]`, so `lift_c = 0.125 * max_gap^2 + 0.5` guarantees the nearest anchor strictly beats
                // undeclared `0`-logit vocab tokens (`>= +0.5 * scale`) while remaining `0` when an `opt` slot is `Nothing`!
                let lift_c = 0.125 * max_gap * max_gap + 0.5;
                for &(a_val, ref tok_s) in anchors {
                    let tid = *token_to_id.get(tok_s).ok_or_else(|| {
                        anyhow!(
                            "defunembed references token '{}' missing from defvocab!",
                            tok_s
                        )
                    })?;
                    for j in 0..d {
                        lm_head[tid * d + j] +=
                            (*scale) * ((lift_c - 0.5 * a_val * a_val) * r_ref[j] + a_val * r_x[j]);
                    }
                }
            }
        }
    }

    let final_norm = vec![rms_target; d];
    let mut standalone_extra = serde_json::Map::new();
    standalone_extra.insert("attention_bias".to_string(), json!(false));
    standalone_extra.insert("attention_dropout".to_string(), json!(0.0));
    standalone_extra.insert("bos_token_id".to_string(), json!(0));
    standalone_extra.insert(
        "max_position_embeddings".to_string(),
        json!(st.max_context.max(4096)),
    );
    standalone_extra.insert("use_cache".to_string(), json!(true));
    standalone_extra.insert("use_sliding_window".to_string(), json!(false));

    let mut model = Qwen3Model {
        config: Qwen3Config {
            architectures: vec!["Qwen3ForCausalLM".to_string()],
            hidden_size: d,
            intermediate_size: inter,
            num_hidden_layers: st.num_layers,
            num_attention_heads: nh,
            num_key_value_heads: nkv,
            head_dim: hd,
            vocab_size: v_sz,
            rms_norm_eps: 1e-6,
            rope_theta,
            tie_word_embeddings: false,
            model_type: "qwen3".to_string(),
            hidden_act: "silu".to_string(),
            torch_dtype: "bfloat16".to_string(),
            extra: standalone_extra,
        },
        embed_tokens,
        lm_head: Some(lm_head),
        layers: compiled_layers,
        final_norm: final_norm.clone(),
        inv_freq,
    };

    // Quantize in-memory weights to exact IEEE-754 BF16 before saving
    model.quantize_all_bf16_inplace();
    model.save_safetensors(out_dir)?;

    let vf = StandaloneVocabFile {
        bos_token: vocab_decl.bos_token.clone(),
        bos_id: 0,
        token_to_id,
        id_to_token,
    };
    std::fs::write(
        out_dir.join("vocab.json"),
        serde_json::to_string_pretty(&vf)?,
    )?;
    export_physical_symbol_atlas(out_dir, &prog.name, &slots, &prog.charts, &final_norm)?;

    Ok(StandaloneBuildSummary {
        module_name: prog.name.clone(),
        d_model: d,
        num_layers: st.num_layers,
        peak_cols: prog.peak_cols_used,
        total_active_neurons,
    })
}

fn standalone_slot_readers(sl: &EmbeddedSlot) -> (Option<Vec<f32>>, Vec<Vec<f32>>) {
    let d = sl.d_model;
    let inv_g = 1.0 / sl.decl.gain;
    if sl.decl.is_optional {
        let s2 = std::f32::consts::SQRT_2 * inv_g;
        let r_c0: Vec<f32> = (0..d).map(|r| s2 * sl.u_rm[r * sl.width]).collect();
        let mut r_intr = Vec::with_capacity(sl.codebook.dim);
        for c in 0..sl.codebook.dim {
            r_intr.push(
                (0..d)
                    .map(|r| s2 * sl.u_rm[r * sl.width + 1 + c])
                    .collect(),
            );
        }
        (Some(r_c0), r_intr)
    } else {
        let mut r_intr = Vec::with_capacity(sl.codebook.dim);
        for c in 0..sl.codebook.dim {
            r_intr.push(
                (0..d)
                    .map(|r| inv_g * sl.u_rm[r * sl.width + c])
                    .collect(),
            );
        }
        (None, r_intr)
    }
}

fn pole_cone_functional(sl: &EmbeddedSlot, pole: &str, tau: f32, u_const1: &[f32]) -> Vec<f32> {
    let d = sl.d_model;
    let (r_c0_opt, r_intr) = standalone_slot_readers(sl);
    let r_ref = r_c0_opt.as_deref().unwrap_or(u_const1);
    let v_p = sl.codebook.intrinsic_vec(pole);
    let scale = 1.0 / (1.0 - tau);
    let mut out = vec![0.0f32; d];
    for j in 0..d {
        let mut dot = 0.0f32;
        for c in 0..sl.codebook.dim {
            dot += r_intr[c][j] * v_p[c];
        }
        out[j] = scale * (dot - tau * r_ref[j]);
    }
    out
}

fn build_standalone_guard_reader(
    g: &GuardExpr,
    slots: &HashMap<String, EmbeddedSlot>,
    u_const1: &[f32],
    d: usize,
) -> Vec<f32> {
    let (v, _) = build_standalone_key_and_sym(g, slots, u_const1, d);
    v
}

fn build_standalone_key_and_sym<'a>(
    g: &GuardExpr,
    slots: &'a HashMap<String, EmbeddedSlot>,
    u_const1: &[f32],
    d: usize,
) -> (Vec<f32>, Option<(&'a EmbeddedSlot, &'a EmbeddedSlot)>) {
    let atoms = flatten_guard_atoms(g);
    if atoms.is_empty() {
        return (u_const1.to_vec(), None);
    }
    let mut acc = vec![0.0f32; d];
    let mut pos_cnt = 0.0f32;
    let mut sym_pair = None;
    for at in &atoms {
        match at {
            GuardExpr::IsJust { slot } => {
                let (c0, _) = standalone_slot_readers(&slots[slot]);
                if let Some(r) = c0 {
                    for j in 0..d {
                        acc[j] += r[j];
                    }
                    pos_cnt += 1.0;
                }
            }
            GuardExpr::PoleEq { slot, pole } => {
                let sl = &slots[slot];
                let rho = sl.codebook.max_rival_cos_for_pole(pole).clamp(-1.0, 0.85) as f32;
                let tau = (0.55 + 0.45 * rho).clamp(0.32, 0.78);
                let phi = pole_cone_functional(sl, pole, tau, u_const1);
                for j in 0..d {
                    acc[j] += phi[j];
                }
                pos_cnt += 1.0;
            }
            GuardExpr::IsNothing { slot } => {
                let (c0, _) = standalone_slot_readers(&slots[slot]);
                if let Some(r) = c0 {
                    for j in 0..d {
                        acc[j] -= 1.25 * r[j];
                    }
                }
            }
            GuardExpr::ChartEq { q_slot, k_slot } => {
                sym_pair = Some((&slots[q_slot], &slots[k_slot]));
            }
            _ => {}
        }
    }
    if pos_cnt > 1.0 {
        for j in 0..d {
            acc[j] /= pos_cnt;
        }
    } else if pos_cnt == 0.0 {
        for j in 0..d {
            acc[j] += u_const1[j];
        }
    }
    (acc, sym_pair)
}
