//! Deterministic Stiefel Subspace & Geometric Chart Codebook Generator for `Minsky`.
//! Synthesizes intrinsic unit vectors for all 6 geometric chart families (`Simplex`, `Polytope`,
//! `Cycle`, `Scalar`, `EnumJL`, `SymbolForall`), pointed-cone slot embeddings, physical `:in-span`
//! `.safetensors` basis pinning, bidirectional `symbols.safetensors` export, and
//! exact biorthogonal `RMSNorm` dual bases $B_{\text{guest}}^\top \operatorname{diag}(\gamma) U_{\text{guest}} = I$.

use crate::ast::{ChartDecl, ChartGeometry, SlotDecl, SubspaceSlice};
use crate::linalg::{dgemm_rm, qr_orthonormalize, solve_spd_f64, sym_eigh_f64};
use crate::safetensors_io::write_safetensors_bf16;
use anyhow::{anyhow, bail, Result};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;

/// Deterministic counter-mode SHA-256 standard normal generator (zero platform/OS RNG drift).
pub struct Sha256Rng {
    seed_prefix: Vec<u8>,
    counter: u64,
    spare: Option<f64>,
}

impl Sha256Rng {
    pub fn new(tag: &str) -> Self {
        Self {
            seed_prefix: tag.as_bytes().to_vec(),
            counter: 0,
            spare: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut h = Sha256::new();
        h.update(&self.seed_prefix);
        h.update(self.counter.to_le_bytes());
        self.counter += 1;
        let dig = h.finalize();
        u64::from_le_bytes(dig[0..8].try_into().expect("8-byte SHA-256 prefix"))
    }

    pub fn next_f64_open01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Deterministic unit-sphere hash on $S^{\text{dim}-1}$ for runtime polymorphic `defsymbol` literals.
pub fn hash_symbol_unit_vec(sym_lit: &str, dim: usize) -> Vec<f32> {
    let mut rng = Sha256Rng::new(&format!("minsky::symbol_lit::{}", sym_lit));
    let mut v = Vec::with_capacity(dim);
    let mut n2 = 0.0f64;
    for _ in 0..dim {
        let x = rng.next_normal();
        n2 += x * x;
        v.push(x);
    }
    let inv = 1.0 / n2.sqrt().max(1e-12);
    v.into_iter().map(|x| (x * inv) as f32).collect()
}

/// Assign Fourier harmonic multipliers `[1, 2, ...]` to repeated periods in `:periods (...)`
/// so `(:periods (7 7))` spans orthogonal fundamental (`k=1`) + 2nd harmonic (`k=2`) $SO(2)$ planes
/// of $\mathbb{Z}_7$ instead of duplicating the `k=1` plane, while distinct periods `(:periods (3 4))`
/// each receive multiplier `1` ($\mathbb{Z}_3 \times \mathbb{Z}_4$).
pub fn cycle_harmonic_multipliers(periods: &[usize]) -> Vec<usize> {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    let mut mults = Vec::with_capacity(periods.len());
    for &t in periods {
        let m = counts.entry(t).or_insert(0);
        *m += 1;
        mults.push(*m);
    }
    mults
}

#[derive(Debug, Clone)]
pub struct ChartCodebook {
    pub chart_name: String,
    pub dim: usize,
    pub poles: Vec<String>,
    /// Row-major `[poles.len(), dim]` unit-norm intrinsic vectors.
    pub vectors_rm: Vec<f32>,
    pole_to_idx: HashMap<String, usize>,
}

impl ChartCodebook {
    pub fn build(cd: &ChartDecl) -> Result<Self> {
        let dim = cd.intrinsic_dim;
        let poles = cd.poles().to_vec();
        let mut pole_to_idx = HashMap::new();
        for (i, p) in poles.iter().enumerate() {
            pole_to_idx.insert(p.clone(), i);
        }

        let vectors_rm = match &cd.geom {
            ChartGeometry::Simplex { poles } => build_regular_simplex(poles.len())?,
            ChartGeometry::Polytope {
                dim,
                poles,
                clusters,
            } => build_metric_polytope(*dim, poles, clusters)?,
            ChartGeometry::Cycle { periods, poles } => build_harmonic_cycle(periods, poles.len()),
            ChartGeometry::Scalar { .. } => vec![1.0f32],
            ChartGeometry::EnumJL { poles, .. } => {
                build_spherical_jl(&cd.name, poles.len(), dim)?
            }
            ChartGeometry::SymbolForall { dim } => vec![0.0f32; *dim],
        };

        Ok(Self {
            chart_name: cd.name.clone(),
            dim,
            poles,
            vectors_rm,
            pole_to_idx,
        })
    }

    pub fn pole_index(&self, pole: &str) -> Result<usize> {
        self.pole_to_idx
            .get(pole)
            .copied()
            .ok_or_else(|| anyhow!("unknown pole '{}' in chart '{}'", pole, self.chart_name))
    }

    pub fn intrinsic_vec(&self, pole: &str) -> &[f32] {
        let idx = self.pole_to_idx[pole];
        &self.vectors_rm[idx * self.dim..(idx + 1) * self.dim]
    }

    /// Pointed-cone encoding `[1 + dim]` (`(1/sqrt(2), (1/sqrt(2)) * v_pole)`), unit L2 norm.
    pub fn cone_vec(&self, pole: &str) -> Vec<f32> {
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let mut out = Vec::with_capacity(1 + self.dim);
        out.push(s);
        for &x in self.intrinsic_vec(pole) {
            out.push(s * x);
        }
        out
    }

    /// Worst-case realized cosine similarity between `pole` and any distinct rival pole `q != pole`.
    pub fn max_rival_cos_for_pole(&self, pole: &str) -> f64 {
        let k = self.poles.len();
        if k <= 1 {
            return -1.0;
        }
        let Some(&idx) = self.pole_to_idx.get(pole) else {
            return self.realized_max_rival_cos();
        };
        let vi = &self.vectors_rm[idx * self.dim..(idx + 1) * self.dim];
        let mut best = f64::NEG_INFINITY;
        for j in 0..k {
            if j == idx {
                continue;
            }
            let vj = &self.vectors_rm[j * self.dim..(j + 1) * self.dim];
            let mut dot = 0.0f64;
            for c in 0..self.dim {
                dot += (vi[c] as f64) * (vj[c] as f64);
            }
            if dot > best {
                best = dot;
            }
        }
        best
    }

    /// Worst-case realized pairwise cosine similarity among all poles in this codebook.
    pub fn realized_max_rival_cos(&self) -> f64 {
        let k = self.poles.len();
        if k <= 1 {
            return -1.0;
        }
        let mut best = f64::NEG_INFINITY;
        for i in 0..k {
            let vi = &self.vectors_rm[i * self.dim..(i + 1) * self.dim];
            for j in (i + 1)..k {
                let vj = &self.vectors_rm[j * self.dim..(j + 1) * self.dim];
                let mut dot = 0.0f64;
                for c in 0..self.dim {
                    dot += (vi[c] as f64) * (vj[c] as f64);
                }
                if dot > best {
                    best = dot;
                }
            }
        }
        best
    }
}

/// Regular `(K - 1)`-simplex in `R^{K - 1}`: unit vectors with exact pairwise dot `-1 / (K - 1)`.
fn build_regular_simplex(k: usize) -> Result<Vec<f32>> {
    if k == 2 {
        return Ok(vec![1.0f32, -1.0f32]);
    }
    let dim = k - 1;
    let off = -1.0 / (dim as f64);
    let mut g = vec![off; k * k];
    for i in 0..k {
        g[i * k + i] = 1.0;
    }
    let (evals, evecs_rm) = sym_eigh_f64(&g, k)?;
    let mut out = vec![0.0f32; k * dim];
    for r in 0..k {
        let mut norm2 = 0.0f64;
        for c in 0..dim {
            let ev_idx = 1 + c;
            let val = evecs_rm[r * k + ev_idx] * evals[ev_idx].max(0.0).sqrt();
            out[r * dim + c] = val as f32;
            norm2 += val * val;
        }
        let inv = (1.0 / norm2.sqrt().max(1e-12)) as f32;
        for c in 0..dim {
            out[r * dim + c] *= inv;
        }
    }
    Ok(out)
}

/// Metric polytope via spectral Gram realization (`dsyev_` top `dim` eigenmodes + row normalization).
fn build_metric_polytope(
    dim: usize,
    poles: &[String],
    clusters: &[(f64, Vec<String>)],
) -> Result<Vec<f32>> {
    let k = poles.len();
    let base_off = -1.0 / ((k.max(2) - 1) as f64);
    let mut g = vec![base_off; k * k];
    for i in 0..k {
        g[i * k + i] = 1.0;
    }
    for (corr, members) in clusters {
        let idxs: Vec<usize> = members
            .iter()
            .filter_map(|m| poles.iter().position(|p| p == m))
            .collect();
        for a in 0..idxs.len() {
            for b in (a + 1)..idxs.len() {
                g[idxs[a] * k + idxs[b]] = *corr;
                g[idxs[b] * k + idxs[a]] = *corr;
            }
        }
    }
    let (evals, evecs_rm) = sym_eigh_f64(&g, k)?;
    let use_d = dim.min(k);
    let mut out = vec![0.0f32; k * dim];
    for r in 0..k {
        let mut norm2 = 0.0f64;
        for c in 0..use_d {
            let ev_idx = k - 1 - c;
            let val = evecs_rm[r * k + ev_idx] * evals[ev_idx].max(0.0).sqrt();
            out[r * dim + c] = val as f32;
            norm2 += val * val;
        }
        let inv = (1.0 / norm2.sqrt().max(1e-12)) as f32;
        for c in 0..dim {
            out[r * dim + c] *= inv;
        }
    }
    Ok(out)
}

fn build_harmonic_cycle(periods: &[usize], k: usize) -> Vec<f32> {
    let m = periods.len();
    let mults = cycle_harmonic_multipliers(periods);
    let dim = 2 * m;
    let scale = (1.0 / (m as f64).sqrt()) as f32;
    let mut out = vec![0.0f32; k * dim];
    for idx in 0..k {
        for (h, (&t, &mult)) in periods.iter().zip(mults.iter()).enumerate() {
            let ang = 2.0 * std::f64::consts::PI * ((mult * idx) as f64) / (t as f64);
            out[idx * dim + 2 * h] = (ang.cos() as f32) * scale;
            out[idx * dim + 2 * h + 1] = (ang.sin() as f32) * scale;
        }
    }
    out
}

/// Low-coherence spherical JL codebook: exact orthonormal QR when `k <= dim`,
/// or Grassmannian frame-potential relaxation toward the Welch bound when `k > dim`.
fn build_spherical_jl(name: &str, k: usize, dim: usize) -> Result<Vec<f32>> {
    let mut rng = Sha256Rng::new(&format!("minsky::enum_jl::{}", name));
    if k <= dim {
        let mut a_rm = vec![0.0f32; dim * k];
        for v in &mut a_rm {
            *v = rng.next_normal() as f32;
        }
        let q_rm = qr_orthonormalize(&a_rm, dim, k)?;
        let mut out = vec![0.0f32; k * dim];
        for r in 0..dim {
            for c in 0..k {
                out[c * dim + r] = q_rm[r * k + c];
            }
        }
        return Ok(out);
    }

    let mut pts = vec![0.0f64; k * dim];
    for i in 0..k {
        let mut n2 = 0.0;
        for d in 0..dim {
            let v = rng.next_normal();
            pts[i * dim + d] = v;
            n2 += v * v;
        }
        let inv = 1.0 / n2.sqrt();
        for d in 0..dim {
            pts[i * dim + d] *= inv;
        }
    }
    for _step in 0..400 {
        let mut grads = vec![0.0f64; k * dim];
        for i in 0..k {
            for j in (i + 1)..k {
                let mut dot = 0.0;
                for d in 0..dim {
                    dot += pts[i * dim + d] * pts[j * dim + d];
                }
                let force = 0.25 * dot.powi(3) + 0.65 * dot.powi(5);
                for d in 0..dim {
                    grads[i * dim + d] -= force * pts[j * dim + d];
                    grads[j * dim + d] -= force * pts[i * dim + d];
                }
            }
        }
        for i in 0..k {
            let mut n2 = 0.0;
            for d in 0..dim {
                pts[i * dim + d] += grads[i * dim + d];
                n2 += pts[i * dim + d] * pts[i * dim + d];
            }
            let inv = 1.0 / n2.sqrt().max(1e-12);
            for d in 0..dim {
                pts[i * dim + d] *= inv;
            }
        }
    }
    Ok(pts.into_iter().map(|v| v as f32).collect())
}

/// Embedded slot allocation inside ambient residual basis `U_ambient [d_model, d_guest]`
/// OR directly pinned to an external physical `:in-span` `.safetensors` basis `U_pinned [d_model, width]`.
#[derive(Debug, Clone)]
pub struct EmbeddedSlot {
    pub decl: SlotDecl,
    pub start_col: usize,
    pub width: usize,
    pub is_pinned_external: bool,
    /// Orthonormal write basis `U_slot [d_model, width]` (row-major).
    pub u_rm: Vec<f32>,
    pub d_model: usize,
    pub codebook: ChartCodebook,
}

impl EmbeddedSlot {
    pub fn new(
        decl: SlotDecl,
        slice: &SubspaceSlice,
        u_ambient_rm: &[f32],
        d_model: usize,
        d_guest: usize,
        codebook: ChartCodebook,
    ) -> Self {
        let w = slice.width;
        let mut u_rm = vec![0.0f32; d_model * w];
        if w > 0 {
            for r in 0..d_model {
                for c in 0..w {
                    u_rm[r * w + c] = u_ambient_rm[r * d_guest + slice.start_col + c];
                }
            }
        }
        Self {
            decl,
            start_col: slice.start_col,
            width: w,
            is_pinned_external: false,
            u_rm,
            d_model,
            codebook,
        }
    }

    pub fn new_pinned(
        decl: SlotDecl,
        pinned_u_rm: &[f32],
        d_model: usize,
        width: usize,
        codebook: ChartCodebook,
    ) -> Result<Self> {
        if pinned_u_rm.len() != d_model * width {
            bail!(
                "pinned :in-span tensor for slot '{}' has {} elements, expected [d_model={}, width={}]",
                decl.name,
                pinned_u_rm.len(),
                d_model,
                width
            );
        }
        let u_ortho = qr_orthonormalize(pinned_u_rm, d_model, width)?;
        Ok(Self {
            decl,
            start_col: 0,
            width,
            is_pinned_external: true,
            u_rm: u_ortho,
            d_model,
            codebook,
        })
    }

    pub fn encode_local_vec(&self, local: &[f32]) -> Vec<f32> {
        assert_eq!(local.len(), self.width);
        let mut out = vec![0.0f32; self.d_model];
        for r in 0..self.d_model {
            let mut s = 0.0f32;
            let row = &self.u_rm[r * self.width..(r + 1) * self.width];
            for c in 0..self.width {
                s += row[c] * local[c];
            }
            out[r] = s * self.decl.gain;
        }
        out
    }

    /// Encode discrete chart pole (`Simplex`, `Polytope`, `Cycle`, `EnumJL`) into ambient residual `[d_model]`.
    pub fn encode_unit_residual(&self, pole: &str) -> Vec<f32> {
        let local = if self.decl.is_optional {
            self.codebook.cone_vec(pole)
        } else {
            self.codebook.intrinsic_vec(pole).to_vec()
        };
        self.encode_local_vec(&local)
    }

    /// Encode continuous 1D `Scalar` value into ambient residual `[d_model]`.
    pub fn encode_scalar_residual(&self, val: f32) -> Vec<f32> {
        let local = if self.decl.is_optional {
            let s = std::f32::consts::FRAC_1_SQRT_2;
            vec![s, s * val]
        } else {
            vec![val]
        };
        self.encode_local_vec(&local)
    }

    /// Encode runtime polymorphic `Symbol` ($\forall a$) literal into ambient residual `[d_model]`.
    pub fn encode_symbol_residual(&self, sym_lit: &str) -> Vec<f32> {
        let unit = hash_symbol_unit_vec(sym_lit, self.codebook.dim);
        let local = if self.decl.is_optional {
            let s = std::f32::consts::FRAC_1_SQRT_2;
            let mut v = Vec::with_capacity(1 + self.codebook.dim);
            v.push(s);
            for x in unit {
                v.push(s * x);
            }
            v
        } else {
            unit
        };
        self.encode_local_vec(&local)
    }
}

/// Compute exact biorthogonal `RMSNorm` dual basis `B [d_model, k_cols]` (row-major) such that
/// `B^T diag(gamma) U == I_{k_cols}` to machine precision (`1e-7`).
pub fn compute_biorthogonal_dual_basis(
    u_guest_rm: &[f32],
    gamma: &[f32],
    d_model: usize,
    d_guest: usize,
) -> Result<Vec<f32>> {
    assert_eq!(u_guest_rm.len(), d_model * d_guest);
    assert_eq!(gamma.len(), d_model);
    if d_guest == 0 {
        return Ok(Vec::new());
    }

    let mut u_tilde = vec![0.0f64; d_model * d_guest];
    let mut gamma_u = vec![0.0f64; d_model * d_guest];
    for r in 0..d_model {
        let g = gamma[r] as f64;
        let inv_g = g / (g * g + 1e-8);
        for c in 0..d_guest {
            let u = u_guest_rm[r * d_guest + c] as f64;
            u_tilde[r * d_guest + c] = inv_g * u;
            gamma_u[r * d_guest + c] = g * u;
        }
    }

    let mut g_sym = vec![0.0f64; d_guest * d_guest];
    dgemm_rm(
        true,
        false,
        d_guest,
        d_guest,
        d_model,
        1.0,
        &u_tilde,
        &gamma_u,
        0.0,
        &mut g_sym,
    );
    for i in 0..d_guest {
        g_sym[i * d_guest + i] += 1e-9;
        for j in (i + 1)..d_guest {
            let avg = 0.5 * (g_sym[i * d_guest + j] + g_sym[j * d_guest + i]);
            g_sym[i * d_guest + j] = avg;
            g_sym[j * d_guest + i] = avg;
        }
    }

    let mut ut_t = vec![0.0f64; d_guest * d_model];
    for r in 0..d_model {
        for c in 0..d_guest {
            ut_t[c * d_model + r] = u_tilde[r * d_guest + c];
        }
    }
    let x_rm = solve_spd_f64(&g_sym, d_guest, &ut_t, d_model)?;
    let mut b_guest = vec![0.0f32; d_model * d_guest];
    for r in 0..d_model {
        for c in 0..d_guest {
            b_guest[r * d_guest + c] = x_rm[c * d_model + r] as f32;
        }
    }
    Ok(b_guest)
}

/// Export machine-readable physical subspace symbol atlas (`symbols.safetensors` + `symbols.json`)
/// alongside any compiled or grafted checkpoint so AutoInterp / X-ray / Decompilation tools
/// can read back the exact `[d_model, width]` physical basis `U_slot` and `ChartCodebook` of every slot!
pub fn export_physical_symbol_atlas(
    out_dir: &Path,
    module_name: &str,
    slots: &HashMap<String, EmbeddedSlot>,
    charts: &[ChartDecl],
    final_gamma: &[f32],
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let mut st_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut slot_names: Vec<&String> = slots.keys().collect();
    slot_names.sort();

    let mut meta_charts = serde_json::Map::new();
    for cd in charts {
        let geom_tag = match &cd.geom {
            ChartGeometry::Simplex { .. } => "simplex",
            ChartGeometry::Polytope { .. } => "polytope",
            ChartGeometry::Cycle { .. } => "cycle",
            ChartGeometry::Scalar { .. } => "scalar",
            ChartGeometry::EnumJL { .. } => "enum",
            ChartGeometry::SymbolForall { .. } => "symbol",
        };
        meta_charts.insert(
            cd.name.clone(),
            json!({
                "geometry": geom_tag,
                "intrinsic_dim": cd.intrinsic_dim,
                "worst_rival_cos": (cd.worst_rival_cos * 1e5).round() / 1e5,
                "poles": cd.poles(),
            }),
        );
    }

    let mut meta_slots = serde_json::Map::new();
    for sn in slot_names {
        let es = &slots[sn];
        if es.width == 0 {
            continue;
        }
        let u_key = format!("slot.{}.U_write", sn);
        let b_key = format!("slot.{}.B_dual", sn);
        let cb_key = format!("slot.{}.V_codebook", sn);
        let b_dual = compute_biorthogonal_dual_basis(&es.u_rm, final_gamma, es.d_model, es.width)?;

        st_tensors.push((u_key.clone(), vec![es.d_model, es.width], es.u_rm.clone()));
        st_tensors.push((b_key.clone(), vec![es.d_model, es.width], b_dual));
        if !es.codebook.vectors_rm.is_empty() && !es.codebook.poles.is_empty() {
            st_tensors.push((
                cb_key.clone(),
                vec![es.codebook.poles.len(), es.codebook.dim],
                es.codebook.vectors_rm.clone(),
            ));
        }

        let when_json = es.decl.when_fiber.as_ref().map(|wf| {
            json!({
                "parent_slot": wf.parent_slot,
                "parent_pole": wf.parent_pole,
            })
        });

        meta_slots.insert(
            sn.clone(),
            json!({
                "chart": es.decl.chart_name,
                "is_optional": es.decl.is_optional,
                "gain": es.decl.gain,
                "start_col": es.start_col,
                "width": es.width,
                "intrinsic_dim": es.codebook.dim,
                "is_pinned_external": es.is_pinned_external,
                "is_attn_raw_shadow": es.decl.is_attn_raw_shadow,
                "when_fiber": when_json,
                "poles": es.codebook.poles,
                "u_write_tensor": u_key,
                "b_dual_tensor": b_key,
            }),
        );
    }

    if !st_tensors.is_empty() {
        write_safetensors_bf16(&out_dir.join("symbols.safetensors"), &st_tensors)?;
    }
    let meta = json!({
        "format": "minsky-physical-atlas-v2",
        "module": module_name,
        "charts": meta_charts,
        "slots": meta_slots,
    });
    std::fs::write(
        out_dir.join("symbols.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    Ok(())
}
