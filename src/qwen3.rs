//! Pure-Rust `Qwen3ForCausalLM` Inference, BF16-in-the-Loop Weight Surgery,
//! Canonical Uniform HF Checkpoint Padding, and KV-Cache Decoding Engine.
//!
//! Zero Python, zero PyTorch: loads sharded HF `.safetensors` via `mmap`, executes OpenBLAS
//! `cblas_sgemm` (or optional Pure-Rust CUDA/cuBLAS BF16 via `cuda_backend`) + exact `Qwen3`
//! per-head `q_norm`/`k_norm` + `RoPE`, supports surgical SwiGLU neuron appending, GQA group
//! appending, exact orthogonal width extension (`ExtendWidth`), per-layer BF16 round-trip
//! quantization, and canonical uniform-shape HuggingFace/vLLM checkpoint saving.

use crate::linalg::{linear_f32, set_blas_threads};
use crate::safetensors_io::{
    quantize_bf16_roundtrip_inplace, write_hf_checkpoint_safetensors_bf16, SafetensorsStore,
};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3Config {
    #[serde(default = "default_arch")]
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_dtype")]
    pub torch_dtype: String,
    /// Preserves all additional HuggingFace/vLLM `config.json` fields (`bos_token_id`, `eos_token_id`,
    /// `max_position_embeddings`, `attention_bias`, `use_sliding_window`, `use_cache`, etc.).
    #[serde(default, flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_arch() -> Vec<String> {
    vec!["Qwen3ForCausalLM".to_string()]
}
fn default_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    1_000_000.0
}
fn default_model_type() -> String {
    "qwen3".to_string()
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_dtype() -> String {
    "bfloat16".to_string()
}

#[derive(Clone)]
pub struct Qwen3Layer {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub input_layernorm: Vec<f32>,          // [D]
    pub post_attention_layernorm: Vec<f32>, // [D]
    pub q_proj: Vec<f32>,                   // [num_heads * hd, D]
    pub k_proj: Vec<f32>,                   // [num_kv_heads * hd, D]
    pub v_proj: Vec<f32>,                   // [num_kv_heads * hd, D]
    pub o_proj: Vec<f32>,                   // [D, num_heads * hd]
    pub q_norm: Vec<f32>,                   // [hd]
    pub k_norm: Vec<f32>,                   // [hd]
    pub gate_proj: Vec<f32>,                // [I, D]
    pub up_proj: Vec<f32>,                  // [I, D]
    pub down_proj: Vec<f32>,                // [D, I]
}

#[derive(Clone)]
pub struct Qwen3Model {
    pub config: Qwen3Config,
    pub embed_tokens: Vec<f32>,    // [V, D]
    pub lm_head: Option<Vec<f32>>, // None => tied to `embed_tokens`
    pub layers: Vec<Qwen3Layer>,
    pub final_norm: Vec<f32>, // [D]
    pub inv_freq: Vec<f32>,   // [hd / 2]
}

pub struct KvCache {
    /// Per-layer cached post-`k_norm`+post-`RoPE` keys `[seq_cap, num_kv_heads * hd]` and values.
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub seq_len: usize,
}

impl KvCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); num_layers],
            v: vec![Vec::new(); num_layers],
            seq_len: 0,
        }
    }
}

pub fn build_inv_freq(head_dim: usize, rope_theta: f64) -> Vec<f32> {
    let half = head_dim / 2;
    (0..half)
        .map(|m| {
            let exp = (2 * m) as f64 / (head_dim as f64);
            (1.0 / rope_theta.powf(exp)) as f32
        })
        .collect()
}

pub fn rms_norm_rows(x: &[f32], rows: usize, d: usize, weight: &[f32], eps: f32, out: &mut [f32]) {
    let inv_d = 1.0 / (d as f32);
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let or = &mut out[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for j in 0..d {
            ss += xr[j] * xr[j];
        }
        let inv_rms = 1.0 / (ss * inv_d + eps).sqrt();
        for j in 0..d {
            or[j] = xr[j] * inv_rms * weight[j];
        }
    }
}

pub fn rms_norm_in_place_heads(
    buf: &mut [f32],
    total_heads: usize,
    hd: usize,
    weight: &[f32],
    eps: f32,
) {
    let inv_hd = 1.0 / (hd as f32);
    for h in 0..total_heads {
        let sl = &mut buf[h * hd..(h + 1) * hd];
        let mut ss = 0.0f32;
        for j in 0..hd {
            ss += sl[j] * sl[j];
        }
        let inv_rms = 1.0 / (ss * inv_hd + eps).sqrt();
        for j in 0..hd {
            sl[j] = sl[j] * inv_rms * weight[j];
        }
    }
}

pub fn apply_rope_in_place(
    buf: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    hd: usize,
    start_pos: usize,
    inv_freq: &[f32],
) {
    let half = hd / 2;
    assert_eq!(inv_freq.len(), half, "apply_rope_in_place inv_freq mismatch");
    let mut cos_v = vec![0.0f32; half];
    let mut sin_v = vec![0.0f32; half];
    for t in 0..seq_len {
        let pos = (start_pos + t) as f32;
        for m in 0..half {
            let ang = pos * inv_freq[m];
            cos_v[m] = ang.cos();
            sin_v[m] = ang.sin();
        }
        let tok_base = t * num_heads * hd;
        for h in 0..num_heads {
            let hs = &mut buf[tok_base + h * hd..tok_base + (h + 1) * hd];
            for m in 0..half {
                let x0 = hs[m];
                let x1 = hs[m + half];
                let c = cos_v[m];
                let s = sin_v[m];
                hs[m] = x0 * c - x1 * s;
                hs[m + half] = x1 * c + x0 * s;
            }
        }
    }
}

impl Qwen3Model {
    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let cfg_bytes = std::fs::read(dir.join("config.json")).context("reading config.json")?;
        let mut config: Qwen3Config = serde_json::from_slice(&cfg_bytes)?;
        if config.num_attention_heads == 0 || config.num_key_value_heads == 0 {
            bail!("invalid config.json: num_attention_heads and num_key_value_heads must be > 0");
        }
        if config.head_dim == 0 {
            config.head_dim = config.hidden_size / config.num_attention_heads;
        }
        if config.head_dim == 0 || config.head_dim % 2 != 0 {
            bail!(
                "invalid config.json: head_dim={} must be a positive even integer",
                config.head_dim
            );
        }

        let store = SafetensorsStore::open_dir_or_file(dir)?;

        let (_, embed_tokens) = store.load_f32("model.embed_tokens.weight")?;
        let lm_head =
            if !config.tie_word_embeddings && store.tensors.contains_key("lm_head.weight") {
                Some(store.load_f32("lm_head.weight")?.1)
            } else {
                None
            };
        let (_, final_norm) = store.load_f32("model.norm.weight")?;

        let layers: Vec<Qwen3Layer> = (0..config.num_hidden_layers)
            .map(|l| -> Result<Qwen3Layer> {
                let p = format!("model.layers.{}", l);
                let (_, input_layernorm) =
                    store.load_f32(&format!("{}.input_layernorm.weight", p))?;
                let (_, post_attention_layernorm) =
                    store.load_f32(&format!("{}.post_attention_layernorm.weight", p))?;
                let (q_sh, q_proj) =
                    store.load_f32(&format!("{}.self_attn.q_proj.weight", p))?;
                let (k_sh, k_proj) =
                    store.load_f32(&format!("{}.self_attn.k_proj.weight", p))?;
                let (_, v_proj) = store.load_f32(&format!("{}.self_attn.v_proj.weight", p))?;
                let (_, o_proj) = store.load_f32(&format!("{}.self_attn.o_proj.weight", p))?;
                let (_, q_norm) = store.load_f32(&format!("{}.self_attn.q_norm.weight", p))?;
                let (_, k_norm) = store.load_f32(&format!("{}.self_attn.k_norm.weight", p))?;
                let (g_sh, gate_proj) =
                    store.load_f32(&format!("{}.mlp.gate_proj.weight", p))?;
                let (_, up_proj) = store.load_f32(&format!("{}.mlp.up_proj.weight", p))?;
                let (_, down_proj) = store.load_f32(&format!("{}.mlp.down_proj.weight", p))?;

                let hd = config.head_dim;
                Ok(Qwen3Layer {
                    num_heads: q_sh[0] / hd,
                    num_kv_heads: k_sh[0] / hd,
                    head_dim: hd,
                    intermediate_size: g_sh[0],
                    input_layernorm,
                    post_attention_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    gate_proj,
                    up_proj,
                    down_proj,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let inv_freq = build_inv_freq(config.head_dim, config.rope_theta);
        Ok(Self {
            config,
            embed_tokens,
            lm_head,
            layers,
            final_norm,
            inv_freq,
        })
    }

    pub fn lm_head_slice(&self) -> &[f32] {
        self.lm_head.as_deref().unwrap_or(&self.embed_tokens)
    }

    pub fn untie_lm_head(&mut self) {
        if self.lm_head.is_none() {
            self.lm_head = Some(self.embed_tokens.clone());
            self.config.tie_word_embeddings = false;
        }
    }

    /// Round-trip all weights of layer `layer_idx` through IEEE-754 BF16 in-place (`f32 -> bf16 -> f32`)
    /// so downstream linking layers and in-memory evaluation execute on exact saved BF16 weights!
    pub fn quantize_layer_bf16_inplace(&mut self, layer_idx: usize) {
        let lyr = &mut self.layers[layer_idx];
        quantize_bf16_roundtrip_inplace(&mut lyr.input_layernorm);
        quantize_bf16_roundtrip_inplace(&mut lyr.post_attention_layernorm);
        quantize_bf16_roundtrip_inplace(&mut lyr.q_proj);
        quantize_bf16_roundtrip_inplace(&mut lyr.k_proj);
        quantize_bf16_roundtrip_inplace(&mut lyr.v_proj);
        quantize_bf16_roundtrip_inplace(&mut lyr.o_proj);
        quantize_bf16_roundtrip_inplace(&mut lyr.q_norm);
        quantize_bf16_roundtrip_inplace(&mut lyr.k_norm);
        quantize_bf16_roundtrip_inplace(&mut lyr.gate_proj);
        quantize_bf16_roundtrip_inplace(&mut lyr.up_proj);
        quantize_bf16_roundtrip_inplace(&mut lyr.down_proj);
    }

    /// Round-trip 100% of model tensors (`embed_tokens`, `lm_head`, `final_norm`, and all layers) through IEEE-754 BF16.
    pub fn quantize_all_bf16_inplace(&mut self) {
        quantize_bf16_roundtrip_inplace(&mut self.embed_tokens);
        if let Some(ref mut lm) = self.lm_head {
            quantize_bf16_roundtrip_inplace(lm);
        }
        quantize_bf16_roundtrip_inplace(&mut self.final_norm);
        for l in 0..self.layers.len() {
            self.quantize_layer_bf16_inplace(l);
        }
    }

    /// Pad all layers uniformly to `(max_num_heads, max_num_kv_heads, max_intermediate_size)` using
    /// exact zero-output heads (`o_proj = 0`) and zero-output SwiGLU neurons (`gate = up = down = 0`),
    /// updating `self.config` so standard HuggingFace `AutoModelForCausalLM`, `vLLM`, and `safetensors`
    /// loaders accept grafted checkpoints without ragged per-layer shape errors!
    pub fn pad_layers_uniform_for_hf(&mut self) {
        if self.layers.is_empty() {
            return;
        }
        let d = self.config.hidden_size;
        let max_nh = self
            .layers
            .iter()
            .map(|l| l.num_heads)
            .max()
            .unwrap_or(self.config.num_attention_heads);
        let max_nkv = self
            .layers
            .iter()
            .map(|l| l.num_kv_heads)
            .max()
            .unwrap_or(self.config.num_key_value_heads);
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.intermediate_size)
            .max()
            .unwrap_or(self.config.intermediate_size);

        for lyr in &mut self.layers {
            let hd = lyr.head_dim;
            if lyr.num_kv_heads < max_nkv || lyr.num_heads < max_nh {
                let old_qd = lyr.num_heads * hd;
                let new_qd = max_nh * hd;
                let new_kvd = max_nkv * hd;
                lyr.q_proj.resize(new_qd * d, 0.0);
                lyr.k_proj.resize(new_kvd * d, 0.0);
                lyr.v_proj.resize(new_kvd * d, 0.0);

                let mut new_o = vec![0.0f32; d * new_qd];
                for r in 0..d {
                    new_o[r * new_qd..r * new_qd + old_qd]
                        .copy_from_slice(&lyr.o_proj[r * old_qd..(r + 1) * old_qd]);
                }
                lyr.o_proj = new_o;
                lyr.num_heads = max_nh;
                lyr.num_kv_heads = max_nkv;
            }
            if lyr.intermediate_size < max_inter {
                let old_i = lyr.intermediate_size;
                lyr.gate_proj.resize(max_inter * d, 0.0);
                lyr.up_proj.resize(max_inter * d, 0.0);
                let mut new_down = vec![0.0f32; d * max_inter];
                for r in 0..d {
                    new_down[r * max_inter..r * max_inter + old_i]
                        .copy_from_slice(&lyr.down_proj[r * old_i..(r + 1) * old_i]);
                }
                lyr.down_proj = new_down;
                lyr.intermediate_size = max_inter;
            }
        }

        self.config.num_attention_heads = max_nh;
        self.config.num_key_value_heads = max_nkv;
        self.config.intermediate_size = max_inter;
    }

    /// Save standard HuggingFace `config.json` + streaming/auto-sharded `BF16` `.safetensors`
    /// (`model.safetensors` when `<= 3.8 GB`, or `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json`!).
    pub fn save_safetensors(&self, out_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(out_dir)?;
        let d = self.config.hidden_size;
        let v = self.config.vocab_size;

        let mut names: Vec<String> = Vec::with_capacity(3 + self.layers.len() * 11);
        names.push("model.embed_tokens.weight".to_string());
        if self.lm_head.is_some() {
            names.push("lm_head.weight".to_string());
        }
        names.push("model.norm.weight".to_string());
        for i in 0..self.layers.len() {
            let p = format!("model.layers.{}", i);
            names.push(format!("{}.input_layernorm.weight", p));
            names.push(format!("{}.post_attention_layernorm.weight", p));
            names.push(format!("{}.self_attn.q_proj.weight", p));
            names.push(format!("{}.self_attn.k_proj.weight", p));
            names.push(format!("{}.self_attn.v_proj.weight", p));
            names.push(format!("{}.self_attn.o_proj.weight", p));
            names.push(format!("{}.self_attn.q_norm.weight", p));
            names.push(format!("{}.self_attn.k_norm.weight", p));
            names.push(format!("{}.mlp.gate_proj.weight", p));
            names.push(format!("{}.mlp.up_proj.weight", p));
            names.push(format!("{}.mlp.down_proj.weight", p));
        }

        let mut items: Vec<(&str, Vec<usize>, &[f32])> = Vec::with_capacity(names.len());
        let mut cursor = 0usize;
        items.push((&names[cursor], vec![v, d], &self.embed_tokens));
        cursor += 1;
        if let Some(ref lm) = self.lm_head {
            items.push((&names[cursor], vec![v, d], lm));
            cursor += 1;
        }
        items.push((&names[cursor], vec![d], &self.final_norm));
        cursor += 1;

        for lyr in &self.layers {
            let hd = lyr.head_dim;
            let qd = lyr.num_heads * hd;
            let kvd = lyr.num_kv_heads * hd;
            let inter = lyr.intermediate_size;
            items.push((&names[cursor], vec![d], &lyr.input_layernorm));
            items.push((&names[cursor + 1], vec![d], &lyr.post_attention_layernorm));
            items.push((&names[cursor + 2], vec![qd, d], &lyr.q_proj));
            items.push((&names[cursor + 3], vec![kvd, d], &lyr.k_proj));
            items.push((&names[cursor + 4], vec![kvd, d], &lyr.v_proj));
            items.push((&names[cursor + 5], vec![d, qd], &lyr.o_proj));
            items.push((&names[cursor + 6], vec![hd], &lyr.q_norm));
            items.push((&names[cursor + 7], vec![hd], &lyr.k_norm));
            items.push((&names[cursor + 8], vec![inter, d], &lyr.gate_proj));
            items.push((&names[cursor + 9], vec![inter, d], &lyr.up_proj));
            items.push((&names[cursor + 10], vec![d, inter], &lyr.down_proj));
            cursor += 11;
        }

        write_hf_checkpoint_safetensors_bf16(out_dir, &items)?;
        std::fs::write(
            out_dir.join("config.json"),
            serde_json::to_vec_pretty(&self.config)?,
        )?;
        Ok(())
    }

    // =========================================================================
    // Weight-Surgery Primitives (Zero Host Interference)
    // =========================================================================

    pub fn append_mlp_neurons(
        &mut self,
        layer_idx: usize,
        g_rows: &[Vec<f32>],
        u_rows: &[Vec<f32>],
        d_cols: &[Vec<f32>],
    ) {
        let n_add = g_rows.len();
        if n_add == 0 {
            return;
        }
        assert_eq!(u_rows.len(), n_add);
        assert_eq!(d_cols.len(), n_add);
        let d = self.config.hidden_size;
        let lyr = &mut self.layers[layer_idx];
        let old_i = lyr.intermediate_size;
        let new_i = old_i + n_add;

        for r in g_rows {
            assert_eq!(r.len(), d);
            lyr.gate_proj.extend_from_slice(r);
        }
        for r in u_rows {
            assert_eq!(r.len(), d);
            lyr.up_proj.extend_from_slice(r);
        }
        let mut new_down = vec![0.0f32; d * new_i];
        for r in 0..d {
            new_down[r * new_i..r * new_i + old_i]
                .copy_from_slice(&lyr.down_proj[r * old_i..(r + 1) * old_i]);
            for j in 0..n_add {
                new_down[r * new_i + old_i + j] = d_cols[j][r];
            }
        }
        lyr.down_proj = new_down;
        lyr.intermediate_size = new_i;
    }

    pub fn append_gqa_group(
        &mut self,
        layer_idx: usize,
        wq_hd_d: &[f32],
        wk_hd_d: &[f32],
        wv_hd_d: &[f32],
        wo_d_hd: &[f32],
    ) {
        let d = self.config.hidden_size;
        let lyr = &mut self.layers[layer_idx];
        let hd = lyr.head_dim;
        let gqa_ratio = lyr.num_heads / lyr.num_kv_heads;
        assert_eq!(wq_hd_d.len(), hd * d);
        assert_eq!(wk_hd_d.len(), hd * d);
        assert_eq!(wv_hd_d.len(), hd * d);
        assert_eq!(wo_d_hd.len(), d * hd);

        lyr.k_proj.extend_from_slice(wk_hd_d);
        lyr.v_proj.extend_from_slice(wv_hd_d);

        lyr.q_proj.extend_from_slice(wq_hd_d);
        if gqa_ratio > 1 {
            lyr.q_proj
                .resize(lyr.q_proj.len() + (gqa_ratio - 1) * hd * d, 0.0);
        }

        let old_qd = lyr.num_heads * hd;
        let add_qd = gqa_ratio * hd;
        let new_qd = old_qd + add_qd;
        let mut new_o = vec![0.0f32; d * new_qd];
        for r in 0..d {
            new_o[r * new_qd..r * new_qd + old_qd]
                .copy_from_slice(&lyr.o_proj[r * old_qd..(r + 1) * old_qd]);
            new_o[r * new_qd + old_qd..r * new_qd + old_qd + hd]
                .copy_from_slice(&wo_d_hd[r * hd..(r + 1) * hd]);
        }
        lyr.o_proj = new_o;
        lyr.num_kv_heads += 1;
        lyr.num_heads += gqa_ratio;
    }

    /// Total scalar parameter count across `embed_tokens`, optional untied `lm_head`, `final_norm`, and all layers.
    pub fn total_param_count(&self) -> usize {
        let mut tot = self.embed_tokens.len()
            + self.lm_head.as_ref().map_or(0, |v| v.len())
            + self.final_norm.len();
        for lyr in &self.layers {
            tot += lyr.input_layernorm.len()
                + lyr.post_attention_layernorm.len()
                + lyr.q_proj.len()
                + lyr.k_proj.len()
                + lyr.v_proj.len()
                + lyr.o_proj.len()
                + lyr.q_norm.len()
                + lyr.k_norm.len()
                + lyr.gate_proj.len()
                + lyr.up_proj.len()
                + lyr.down_proj.len();
        }
        tot
    }

    /// Write `g_rows.len()` synthesized SwiGLU neurons directly in-place into G-Schur-vacated
    /// intermediate channel indices `vacated_slots` (`\Delta\text{Params} == 0`).
    pub fn write_mlp_neurons_inplace(
        &mut self,
        layer_idx: usize,
        vacated_slots: &[usize],
        g_rows: &[Vec<f32>],
        u_rows: &[Vec<f32>],
        d_cols: &[Vec<f32>],
    ) {
        let n_wr = g_rows.len();
        assert_eq!(vacated_slots.len(), n_wr);
        assert_eq!(u_rows.len(), n_wr);
        assert_eq!(d_cols.len(), n_wr);
        if n_wr == 0 {
            return;
        }
        let d = self.config.hidden_size;
        let lyr = &mut self.layers[layer_idx];
        let inter = lyr.intermediate_size;
        for (i, &slot) in vacated_slots.iter().enumerate() {
            assert!(slot < inter, "vacated MLP slot {} >= inter {}", slot, inter);
            assert_eq!(g_rows[i].len(), d);
            assert_eq!(u_rows[i].len(), d);
            assert_eq!(d_cols[i].len(), d);
            lyr.gate_proj[slot * d..(slot + 1) * d].copy_from_slice(&g_rows[i]);
            lyr.up_proj[slot * d..(slot + 1) * d].copy_from_slice(&u_rows[i]);
            for r in 0..d {
                lyr.down_proj[r * inter + slot] = d_cols[i][r];
            }
        }
    }

    /// Write a packed GQA group (`gqa_ratio` Query sub-heads + 1 shared KV head) directly in-place
    /// into G-Schur-vacated KV-group `kv_group_idx` (`\Delta\text{Params} == 0`).
    pub fn write_gqa_group_inplace(
        &mut self,
        layer_idx: usize,
        kv_group_idx: usize,
        wq_group_rm: &[f32],
        wk_hd_d: &[f32],
        wv_hd_d: &[f32],
        wo_group_rm: &[f32],
    ) {
        let d = self.config.hidden_size;
        let lyr = &mut self.layers[layer_idx];
        let hd = lyr.head_dim;
        let gqa_ratio = lyr.num_heads / lyr.num_kv_heads;
        let grp_qd = gqa_ratio * hd;
        let tot_qd = lyr.num_heads * hd;
        assert!(
            kv_group_idx < lyr.num_kv_heads,
            "vacated kv_group_idx {} >= num_kv_heads {}",
            kv_group_idx,
            lyr.num_kv_heads
        );
        assert_eq!(wq_group_rm.len(), grp_qd * d);
        assert_eq!(wk_hd_d.len(), hd * d);
        assert_eq!(wv_hd_d.len(), hd * d);
        assert_eq!(wo_group_rm.len(), d * grp_qd);

        let kv_off = kv_group_idx * hd * d;
        lyr.k_proj[kv_off..kv_off + hd * d].copy_from_slice(wk_hd_d);
        lyr.v_proj[kv_off..kv_off + hd * d].copy_from_slice(wv_hd_d);

        let q_col_off = kv_group_idx * grp_qd;
        lyr.q_proj[q_col_off * d..(q_col_off + grp_qd) * d].copy_from_slice(wq_group_rm);
        for r in 0..d {
            lyr.o_proj[r * tot_qd + q_col_off..r * tot_qd + q_col_off + grp_qd]
                .copy_from_slice(&wo_group_rm[r * grp_qd..(r + 1) * grp_qd]);
        }
    }

    /// Orthogonally extend `hidden_size: D -> D + d_ext` with exact RMSNorm scale `sqrt(D / (D + d_ext))` (`KL == 0.0`).
    pub fn extend_width_exact(&mut self, d_ext: usize) {
        self.untie_lm_head();
        let d_old = self.config.hidden_size;
        let d_new = d_old + d_ext;
        let scale_ln = ((d_old as f64) / (d_new as f64)).sqrt() as f32;

        fn pad_cols(mat: &[f32], rows: usize, c_old: usize, c_ext: usize) -> Vec<f32> {
            let c_new = c_old + c_ext;
            let mut out = vec![0.0f32; rows * c_new];
            out.par_chunks_mut(c_new)
                .enumerate()
                .for_each(|(r, dst_row)| {
                    dst_row[..c_old].copy_from_slice(&mat[r * c_old..(r + 1) * c_old]);
                });
            out
        }

        fn pad_rows(mat: &[f32], r_old: usize, r_ext: usize, cols: usize) -> Vec<f32> {
            let mut out = vec![0.0f32; (r_old + r_ext) * cols];
            out[..r_old * cols].copy_from_slice(mat);
            out
        }

        fn pad_ln_vec(w: &[f32], d_ext: usize, scale: f32) -> Vec<f32> {
            let mut out: Vec<f32> = w.iter().map(|&v| v * scale).collect();
            out.resize(w.len() + d_ext, scale);
            out
        }

        let v = self.config.vocab_size;
        self.embed_tokens = pad_cols(&self.embed_tokens, v, d_old, d_ext);
        if let Some(lm) = &self.lm_head {
            self.lm_head = Some(pad_cols(lm, v, d_old, d_ext));
        }
        self.final_norm = pad_ln_vec(&self.final_norm, d_ext, scale_ln);
        quantize_bf16_roundtrip_inplace(&mut self.final_norm);

        for lyr in &mut self.layers {
            let qd = lyr.num_heads * lyr.head_dim;
            let kvd = lyr.num_kv_heads * lyr.head_dim;
            let inter = lyr.intermediate_size;
            lyr.input_layernorm = pad_ln_vec(&lyr.input_layernorm, d_ext, scale_ln);
            lyr.post_attention_layernorm =
                pad_ln_vec(&lyr.post_attention_layernorm, d_ext, scale_ln);
            quantize_bf16_roundtrip_inplace(&mut lyr.input_layernorm);
            quantize_bf16_roundtrip_inplace(&mut lyr.post_attention_layernorm);
            lyr.q_proj = pad_cols(&lyr.q_proj, qd, d_old, d_ext);
            lyr.k_proj = pad_cols(&lyr.k_proj, kvd, d_old, d_ext);
            lyr.v_proj = pad_cols(&lyr.v_proj, kvd, d_old, d_ext);
            lyr.gate_proj = pad_cols(&lyr.gate_proj, inter, d_old, d_ext);
            lyr.up_proj = pad_cols(&lyr.up_proj, inter, d_old, d_ext);
            lyr.o_proj = pad_rows(&lyr.o_proj, d_old, d_ext, qd);
            lyr.down_proj = pad_rows(&lyr.down_proj, d_old, d_ext, inter);
        }

        self.config.hidden_size = d_new;
    }

    // =========================================================================
    // Forward Sub-Layer Primitives (CPU OpenBLAS Reference Engine)
    // =========================================================================

    pub fn embed_sequence(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.config.hidden_size;
        let v = self.config.vocab_size;
        let mut h = vec![0.0f32; ids.len() * d];
        for (t, &tid) in ids.iter().enumerate() {
            let tid_u = tid as usize;
            assert!(
                tid_u < v,
                "token id {} out of vocabulary bounds [0..{})",
                tid_u,
                v
            );
            let row = tid_u * d;
            h[t * d..(t + 1) * d].copy_from_slice(&self.embed_tokens[row..row + d]);
        }
        h
    }

    pub fn forward_layer_attn(
        &self,
        layer_idx: usize,
        h: &[f32],
        seq_len: usize,
        cache: Option<&mut KvCache>,
    ) -> Vec<f32> {
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps as f32;
        let lyr = &self.layers[layer_idx];
        let hd = lyr.head_dim;
        let nh = lyr.num_heads;
        let nkv = lyr.num_kv_heads;
        let gqa = nh / nkv;
        let qd = nh * hd;
        let kvd = nkv * hd;
        let start_pos = cache.as_ref().map_or(0, |c| c.seq_len);

        let mut x_ln = vec![0.0f32; seq_len * d];
        rms_norm_rows(h, seq_len, d, &lyr.input_layernorm, eps, &mut x_ln);

        let mut q_buf = vec![0.0f32; seq_len * qd];
        let mut k_new = vec![0.0f32; seq_len * kvd];
        let mut v_new = vec![0.0f32; seq_len * kvd];
        linear_f32(&x_ln, seq_len, d, &lyr.q_proj, qd, &mut q_buf);
        linear_f32(&x_ln, seq_len, d, &lyr.k_proj, kvd, &mut k_new);
        linear_f32(&x_ln, seq_len, d, &lyr.v_proj, kvd, &mut v_new);

        rms_norm_in_place_heads(&mut q_buf, seq_len * nh, hd, &lyr.q_norm, eps);
        rms_norm_in_place_heads(&mut k_new, seq_len * nkv, hd, &lyr.k_norm, eps);

        apply_rope_in_place(&mut q_buf, seq_len, nh, hd, start_pos, &self.inv_freq);
        apply_rope_in_place(&mut k_new, seq_len, nkv, hd, start_pos, &self.inv_freq);

        let (k_full, v_full, total_k_len): (&[f32], &[f32], usize) =
            if let Some(c) = cache {
                c.k[layer_idx].extend_from_slice(&k_new);
                c.v[layer_idx].extend_from_slice(&v_new);
                let tk = start_pos + seq_len;
                (&c.k[layer_idx], &c.v[layer_idx], tk)
            } else {
                (&k_new, &v_new, seq_len)
            };

        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn_concat = vec![0.0f32; seq_len * qd];
        let mut scores = vec![0.0f32; total_k_len];

        for tq in 0..seq_len {
            let max_tk = start_pos + tq;
            for qh in 0..nh {
                let kh = qh / gqa;
                let q_vec = &q_buf[tq * qd + qh * hd..tq * qd + (qh + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for tk in 0..=max_tk {
                    let k_vec = &k_full[tk * kvd + kh * hd..tk * kvd + (kh + 1) * hd];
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
                for tk in 0..=max_tk {
                    let e = (scores[tk] - max_s).exp();
                    scores[tk] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e.max(1e-20);
                let out_h = &mut attn_concat[tq * qd + qh * hd..tq * qd + (qh + 1) * hd];
                out_h.fill(0.0);
                for tk in 0..=max_tk {
                    let w = scores[tk] * inv_sum;
                    if w > 0.0 {
                        let v_vec = &v_full[tk * kvd + kh * hd..tk * kvd + (kh + 1) * hd];
                        for j in 0..hd {
                            out_h[j] += w * v_vec[j];
                        }
                    }
                }
            }
        }

        let mut o_out = vec![0.0f32; seq_len * d];
        linear_f32(&attn_concat, seq_len, qd, &lyr.o_proj, d, &mut o_out);
        for i in 0..(seq_len * d) {
            o_out[i] += h[i];
        }
        o_out
    }

    pub fn forward_layer_mlp(&self, layer_idx: usize, pa: &[f32], rows: usize) -> Vec<f32> {
        let d = self.config.hidden_size;
        let eps = self.config.rms_norm_eps as f32;
        let lyr = &self.layers[layer_idx];
        let inter = lyr.intermediate_size;

        let mut x_ln = vec![0.0f32; rows * d];
        rms_norm_rows(pa, rows, d, &lyr.post_attention_layernorm, eps, &mut x_ln);

        let mut gate = vec![0.0f32; rows * inter];
        let mut up = vec![0.0f32; rows * inter];
        linear_f32(&x_ln, rows, d, &lyr.gate_proj, inter, &mut gate);
        linear_f32(&x_ln, rows, d, &lyr.up_proj, inter, &mut up);

        for i in 0..(rows * inter) {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            gate[i] = silu * up[i];
        }

        let mut down = vec![0.0f32; rows * d];
        linear_f32(&gate, rows, inter, &lyr.down_proj, d, &mut down);
        for i in 0..(rows * d) {
            down[i] += pa[i];
        }
        down
    }

    pub fn forward_last_logits(&self, ids: &[u32], mut cache: Option<&mut KvCache>) -> Vec<f32> {
        let seq_len = ids.len();
        let d = self.config.hidden_size;
        let v = self.config.vocab_size;
        let eps = self.config.rms_norm_eps as f32;
        let mut h = self.embed_sequence(ids);
        for l in 0..self.layers.len() {
            let pa = self.forward_layer_attn(l, &h, seq_len, cache.as_deref_mut());
            h = self.forward_layer_mlp(l, &pa, seq_len);
        }
        if let Some(c) = cache {
            c.seq_len += seq_len;
        }
        let last_h = &h[(seq_len - 1) * d..seq_len * d];
        let mut last_ln = vec![0.0f32; d];
        rms_norm_rows(last_h, 1, d, &self.final_norm, eps, &mut last_ln);
        let mut logits = vec![0.0f32; v];
        linear_f32(&last_ln, 1, d, self.lm_head_slice(), v, &mut logits);
        logits
    }

    pub fn forward_all_log_probs(&self, ids: &[u32]) -> Vec<f32> {
        let seq_len = ids.len();
        let d = self.config.hidden_size;
        let v = self.config.vocab_size;
        let eps = self.config.rms_norm_eps as f32;
        let mut h = self.embed_sequence(ids);
        for l in 0..self.layers.len() {
            let pa = self.forward_layer_attn(l, &h, seq_len, None);
            h = self.forward_layer_mlp(l, &pa, seq_len);
        }
        let mut h_ln = vec![0.0f32; seq_len * d];
        rms_norm_rows(&h, seq_len, d, &self.final_norm, eps, &mut h_ln);
        let mut logits = vec![0.0f32; seq_len * v];
        linear_f32(&h_ln, seq_len, d, self.lm_head_slice(), v, &mut logits);

        logits.chunks_mut(v).for_each(|row| {
            let mut max_l = f32::NEG_INFINITY;
            for &x in row.iter() {
                if x > max_l {
                    max_l = x;
                }
            }
            let mut sum_e = 0.0f64;
            for &x in row.iter() {
                sum_e += ((x - max_l) as f64).exp();
            }
            let log_z = (max_l as f64 + sum_e.ln()) as f32;
            for x in row.iter_mut() {
                *x -= log_z;
            }
        });
        logits
    }

    pub fn mean_kl_from_log_probs(
        &self,
        clean_lp: &[f32],
        graft_lp: &[f32],
        seq_len: usize,
    ) -> f64 {
        let v = self.config.vocab_size;
        assert_eq!(clean_lp.len(), seq_len * v);
        assert_eq!(graft_lp.len(), seq_len * v);
        let mut tot_kl = 0.0f64;
        for t in 0..seq_len {
            let c = &clean_lp[t * v..(t + 1) * v];
            let g = &graft_lp[t * v..(t + 1) * v];
            let mut s = 0.0f64;
            for j in 0..v {
                let lc = c[j] as f64;
                if lc > -30.0 {
                    s += lc.exp() * (lc - (g[j] as f64));
                }
            }
            tot_kl += s.max(0.0);
        }
        tot_kl / (seq_len as f64)
    }

    pub fn generate_greedy_batch(&self, batch_ids: &[Vec<u32>], n_tokens: usize) -> Vec<Vec<u32>> {
        set_blas_threads(1);
        batch_ids
            .par_iter()
            .map(|prompt_ids| {
                let mut cache = KvCache::new(self.layers.len());
                let mut gen = Vec::with_capacity(n_tokens);
                let mut logits = self.forward_last_logits(prompt_ids, Some(&mut cache));
                let mut next_id = argmax_f32(&logits) as u32;
                gen.push(next_id);
                for _ in 1..n_tokens {
                    logits = self.forward_last_logits(&[next_id], Some(&mut cache));
                    next_id = argmax_f32(&logits) as u32;
                    gen.push(next_id);
                }
                gen
            })
            .collect()
    }
}

pub fn argmax_f32(xs: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}
