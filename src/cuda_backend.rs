//! Optional Pure-Rust CUDA/cuBLAS BF16 Inference & Linking Accelerator (`src/cuda_backend.rs`).
//!
//! Enabled via `cargo build --release --features cuda` (zero Python, zero external crates:
//! talks directly to `src/cuda_infer.cu` + `libcublas` / `libcudart`).
//! Accelerates:
//!   1. Batched variable-length `forward_layer_attn_batch` & `forward_layer_mlp_batch` during 36-layer linking,
//!   2. Live per-layer surgical weight re-sync (`sync_layer_from_host`),
//!   3. `[151936, D]^T * [151936, D]` full-vocabulary Gram matrices (`gram_at_a_bf16`),
//!   4. Batched greedy evaluation & full-sequence `forward_all_log_probs` KL verification.

#[cfg(feature = "cuda")]
use crate::qwen3::argmax_f32;
use crate::qwen3::Qwen3Model;
use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    Auto,
    Cpu,
    Cuda,
}

impl ComputeDevice {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "gpu" => Ok(Self::Cuda),
            other => bail!(
                "unknown --device '{}'; expected `auto`, `cpu`, or `cuda`",
                other
            ),
        }
    }
}

#[cfg(not(feature = "cuda"))]
pub struct CudaQwen3Engine;

#[cfg(not(feature = "cuda"))]
impl CudaQwen3Engine {
    pub fn try_init_for_model(
        _model: &Qwen3Model,
        pref: ComputeDevice,
    ) -> Result<Option<Self>> {
        match pref {
            ComputeDevice::Auto | ComputeDevice::Cpu => Ok(None),
            ComputeDevice::Cuda => bail!(
                "`--device cuda` requested, but `minskyc` was built without `--features cuda`; rebuild with `cargo build --release --features cuda`"
            ),
        }
    }

    pub fn sync_layer_from_host(&mut self, _model: &Qwen3Model, _layer_idx: usize) -> Result<()> {
        Ok(())
    }

    pub fn sync_all_from_host(&mut self, _model: &Qwen3Model) -> Result<()> {
        Ok(())
    }

    pub fn forward_layer_attn_batch(
        &mut self,
        _model: &Qwen3Model,
        _layer_idx: usize,
        _h_seqs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        unreachable!("CUDA disabled")
    }

    pub fn forward_layer_mlp_batch(
        &mut self,
        _model: &Qwen3Model,
        _layer_idx: usize,
        _pa_seqs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        unreachable!("CUDA disabled")
    }

    pub fn forward_all_log_probs(
        &mut self,
        _model: &Qwen3Model,
        _ids: &[u32],
    ) -> Result<Vec<f32>> {
        unreachable!("CUDA disabled")
    }

    pub fn generate_greedy_batch(
        &mut self,
        _model: &Qwen3Model,
        _batch_ids: &[Vec<u32>],
        _n_tokens: usize,
    ) -> Result<Vec<Vec<u32>>> {
        unreachable!("CUDA disabled")
    }

    pub fn gram_at_a_bf16(&mut self, _a_rm: &[f32], _rows: usize, _cols: usize) -> Result<Vec<f32>> {
        unreachable!("CUDA disabled")
    }
}

#[cfg(feature = "cuda")]
mod gpu_impl {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;

    #[repr(C)]
    struct MinskyCudaCtx {
        _priv: [u8; 0],
    }

    extern "C" {
        fn minsky_cuda_device_count(out_count: *mut i32) -> i32;
        fn minsky_cuda_init(device_id: i32, out_ctx: *mut *mut MinskyCudaCtx) -> i32;
        fn minsky_cuda_destroy(ctx: *mut MinskyCudaCtx);
        fn minsky_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn minsky_cuda_free(ptr: *mut c_void) -> i32;
        fn minsky_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn minsky_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn minsky_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        fn minsky_cuda_f32_to_bf16(d_src: *const f32, d_dst: *mut c_void, n: usize) -> i32;
        fn minsky_cublas_linear_bf16(
            ctx: *mut MinskyCudaCtx,
            m: i32,
            n: i32,
            k: i32,
            d_x_bf16: *const c_void,
            d_w_bf16: *const c_void,
            beta: f32,
            d_y_f32: *mut f32,
        ) -> i32;
        fn minsky_cublas_gram_bf16(
            ctx: *mut MinskyCudaCtx,
            m: i32,
            n: i32,
            alpha: f32,
            d_a_bf16: *const c_void,
            beta: f32,
            d_g_f32: *mut f32,
        ) -> i32;
        fn minsky_cuda_rms_norm(
            d_x: *const f32,
            d_gamma: *const f32,
            d_out_f32: *mut f32,
            d_out_bf16: *mut c_void,
            rows: i32,
            d: i32,
            eps: f32,
        ) -> i32;
        fn minsky_cuda_head_rms_norm(
            d_buf: *mut f32,
            d_gamma: *const f32,
            total_heads: i32,
            hd: i32,
            eps: f32,
        ) -> i32;
        fn minsky_cuda_rope_varlen(
            d_buf: *mut f32,
            d_positions: *const i32,
            d_inv_freq: *const f32,
            total_toks: i32,
            num_heads: i32,
            hd: i32,
        ) -> i32;
        fn minsky_cuda_causal_gqa_varlen_bf16(
            d_q: *const f32,
            d_k: *const f32,
            d_v: *const f32,
            d_seq_starts: *const i32,
            d_out_bf16: *mut c_void,
            total_toks: i32,
            nh: i32,
            nkv: i32,
            hd: i32,
        ) -> i32;
        fn minsky_cuda_swiglu_bf16(
            d_gate: *const f32,
            d_up: *const f32,
            d_out_bf16: *mut c_void,
            n: usize,
        ) -> i32;
        fn minsky_cuda_log_softmax_rows(d_logits: *mut f32, rows: i32, vocab_size: i32) -> i32;
    }

    fn chk(code: i32, op: &str) -> Result<()> {
        if code != 0 {
            bail!("CUDA/cuBLAS error {} in {}", code, op);
        }
        Ok(())
    }

    struct DevBuf {
        ptr: *mut c_void,
        bytes: usize,
    }

    unsafe impl Send for DevBuf {}
    unsafe impl Sync for DevBuf {}

    impl DevBuf {
        fn empty() -> Self {
            Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            }
        }

        fn alloc(bytes: usize) -> Result<Self> {
            let mut p = ptr::null_mut();
            chk(unsafe { minsky_cuda_malloc(&mut p, bytes) }, "cudaMalloc")?;
            Ok(Self { ptr: p, bytes })
        }

        fn ensure_bytes(&mut self, need: usize) -> Result<()> {
            if need <= self.bytes {
                return Ok(());
            }
            if !self.ptr.is_null() {
                let _ = unsafe { minsky_cuda_free(self.ptr) };
                self.ptr = ptr::null_mut();
                self.bytes = 0;
            }
            let cap = need.next_power_of_two().max(4096);
            let mut p = ptr::null_mut();
            chk(unsafe { minsky_cuda_malloc(&mut p, cap) }, "cudaMalloc(grow)")?;
            self.ptr = p;
            self.bytes = cap;
            Ok(())
        }

        fn upload_f32(slice: &[f32]) -> Result<Self> {
            let bytes = std::mem::size_of_val(slice);
            let b = Self::alloc(bytes)?;
            if bytes > 0 {
                chk(
                    unsafe {
                        minsky_cuda_memcpy_h2d(b.ptr, slice.as_ptr() as *const c_void, bytes)
                    },
                    "memcpy_h2d(f32)",
                )?;
            }
            Ok(b)
        }

        fn upload_bf16_from_f32(slice: &[f32], scratch_f32: &mut DevBuf) -> Result<Self> {
            let n = slice.len();
            let f32_bytes = n * 4;
            scratch_f32.ensure_bytes(f32_bytes)?;
            if f32_bytes > 0 {
                chk(
                    unsafe {
                        minsky_cuda_memcpy_h2d(
                            scratch_f32.ptr,
                            slice.as_ptr() as *const c_void,
                            f32_bytes,
                        )
                    },
                    "memcpy_h2d(weight_f32)",
                )?;
            }
            let out = Self::alloc(n * 2)?;
            chk(
                unsafe {
                    minsky_cuda_f32_to_bf16(scratch_f32.ptr as *const f32, out.ptr, n)
                },
                "f32_to_bf16(weight)",
            )?;
            Ok(out)
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = minsky_cuda_free(self.ptr);
                }
                self.ptr = ptr::null_mut();
                self.bytes = 0;
            }
        }
    }

    struct GpuLayerWeights {
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_size: usize,
        in_ln: DevBuf,
        pa_ln: DevBuf,
        q_norm: DevBuf,
        k_norm: DevBuf,
        q_proj_bf16: DevBuf,
        k_proj_bf16: DevBuf,
        v_proj_bf16: DevBuf,
        o_proj_bf16: DevBuf,
        gate_proj_bf16: DevBuf,
        up_proj_bf16: DevBuf,
        down_proj_bf16: DevBuf,
    }

    pub struct CudaQwen3Engine {
        ctx: *mut MinskyCudaCtx,
        d_model: usize,
        vocab_size: usize,
        eps: f32,
        inv_freq: DevBuf,
        final_norm: DevBuf,
        lm_head_bf16: DevBuf,
        layers: Vec<GpuLayerWeights>,
        // Reusable dynamic workspace buffers (zero per-layer `cudaMalloc` churn!)
        ws_h: DevBuf,
        ws_out: DevBuf,
        ws_x_bf16: DevBuf,
        ws_q: DevBuf,
        ws_k: DevBuf,
        ws_v: DevBuf,
        ws_attn_bf16: DevBuf,
        ws_gate: DevBuf,
        ws_up: DevBuf,
        ws_act_bf16: DevBuf,
        ws_i32_a: DevBuf,
        ws_i32_b: DevBuf,
        ws_upload_f32: DevBuf,
    }

    unsafe impl Send for CudaQwen3Engine {}

    impl Drop for CudaQwen3Engine {
        fn drop(&mut self) {
            if !self.ctx.is_null() {
                unsafe {
                    minsky_cuda_destroy(self.ctx);
                }
                self.ctx = ptr::null_mut();
            }
        }
    }

    impl CudaQwen3Engine {
        pub fn try_init_for_model(
            model: &Qwen3Model,
            pref: ComputeDevice,
        ) -> Result<Option<Self>> {
            if pref == ComputeDevice::Cpu {
                return Ok(None);
            }
            let mut cnt: i32 = 0;
            let _ = unsafe { minsky_cuda_device_count(&mut cnt) };
            if cnt <= 0 {
                if pref == ComputeDevice::Cuda {
                    bail!("`--device cuda` requested, but no CUDA GPU devices were detected");
                }
                return Ok(None);
            }

            let mut ctx = ptr::null_mut();
            if let Err(e) = chk(unsafe { minsky_cuda_init(0, &mut ctx) }, "minsky_cuda_init") {
                if pref == ComputeDevice::Cuda {
                    return Err(e);
                }
                return Ok(None);
            }

            let mut ws_upload = DevBuf::empty();
            let inv_freq = DevBuf::upload_f32(&model.inv_freq)?;
            let final_norm = DevBuf::upload_f32(&model.final_norm)?;
            let lm_head_bf16 =
                DevBuf::upload_bf16_from_f32(model.lm_head_slice(), &mut ws_upload)?;

            let mut layers = Vec::with_capacity(model.layers.len());
            for l in 0..model.layers.len() {
                layers.push(Self::upload_one_layer(model, l, &mut ws_upload)?);
            }

            Ok(Some(Self {
                ctx,
                d_model: model.config.hidden_size,
                vocab_size: model.config.vocab_size,
                eps: model.config.rms_norm_eps as f32,
                inv_freq,
                final_norm,
                lm_head_bf16,
                layers,
                ws_h: DevBuf::empty(),
                ws_out: DevBuf::empty(),
                ws_x_bf16: DevBuf::empty(),
                ws_q: DevBuf::empty(),
                ws_k: DevBuf::empty(),
                ws_v: DevBuf::empty(),
                ws_attn_bf16: DevBuf::empty(),
                ws_gate: DevBuf::empty(),
                ws_up: DevBuf::empty(),
                ws_act_bf16: DevBuf::empty(),
                ws_i32_a: DevBuf::empty(),
                ws_i32_b: DevBuf::empty(),
                ws_upload_f32: ws_upload,
            }))
        }

        fn upload_one_layer(
            model: &Qwen3Model,
            layer_idx: usize,
            ws_upload: &mut DevBuf,
        ) -> Result<GpuLayerWeights> {
            let lyr = &model.layers[layer_idx];
            Ok(GpuLayerWeights {
                num_heads: lyr.num_heads,
                num_kv_heads: lyr.num_kv_heads,
                head_dim: lyr.head_dim,
                intermediate_size: lyr.intermediate_size,
                in_ln: DevBuf::upload_f32(&lyr.input_layernorm)?,
                pa_ln: DevBuf::upload_f32(&lyr.post_attention_layernorm)?,
                q_norm: DevBuf::upload_f32(&lyr.q_norm)?,
                k_norm: DevBuf::upload_f32(&lyr.k_norm)?,
                q_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.q_proj, ws_upload)?,
                k_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.k_proj, ws_upload)?,
                v_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.v_proj, ws_upload)?,
                o_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.o_proj, ws_upload)?,
                gate_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.gate_proj, ws_upload)?,
                up_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.up_proj, ws_upload)?,
                down_proj_bf16: DevBuf::upload_bf16_from_f32(&lyr.down_proj, ws_upload)?,
            })
        }

        pub fn sync_layer_from_host(&mut self, model: &Qwen3Model, layer_idx: usize) -> Result<()> {
            let gw = Self::upload_one_layer(model, layer_idx, &mut self.ws_upload_f32)?;
            self.layers[layer_idx] = gw;
            Ok(())
        }

        pub fn sync_all_from_host(&mut self, model: &Qwen3Model) -> Result<()> {
            self.d_model = model.config.hidden_size;
            self.vocab_size = model.config.vocab_size;
            self.eps = model.config.rms_norm_eps as f32;
            self.inv_freq = DevBuf::upload_f32(&model.inv_freq)?;
            self.final_norm = DevBuf::upload_f32(&model.final_norm)?;
            self.lm_head_bf16 =
                DevBuf::upload_bf16_from_f32(model.lm_head_slice(), &mut self.ws_upload_f32)?;
            self.layers.clear();
            for l in 0..model.layers.len() {
                self.layers
                    .push(Self::upload_one_layer(model, l, &mut self.ws_upload_f32)?);
            }
            Ok(())
        }

        unsafe fn run_attn_device(
            &mut self,
            layer_idx: usize,
            tot_toks: usize,
            d_in_h: *const f32,
            d_out_h: *mut f32,
        ) -> Result<()> {
            let d = self.d_model;
            let eps = self.eps;
            let nh = self.layers[layer_idx].num_heads;
            let nkv = self.layers[layer_idx].num_kv_heads;
            let hd = self.layers[layer_idx].head_dim;
            let qd = nh * hd;
            let kvd = nkv * hd;

            self.ws_x_bf16.ensure_bytes(tot_toks * d * 2)?;
            self.ws_q.ensure_bytes(tot_toks * qd * 4)?;
            self.ws_k.ensure_bytes(tot_toks * kvd * 4)?;
            self.ws_v.ensure_bytes(tot_toks * kvd * 4)?;
            self.ws_attn_bf16.ensure_bytes(tot_toks * qd * 2)?;

            let lyr = &self.layers[layer_idx];
            chk(
                minsky_cuda_rms_norm(
                    d_in_h,
                    lyr.in_ln.ptr as *const f32,
                    ptr::null_mut(),
                    self.ws_x_bf16.ptr,
                    tot_toks as i32,
                    d as i32,
                    eps,
                ),
                "rms_norm(in)",
            )?;

            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    qd as i32,
                    d as i32,
                    self.ws_x_bf16.ptr,
                    lyr.q_proj_bf16.ptr,
                    0.0,
                    self.ws_q.ptr as *mut f32,
                ),
                "q_proj",
            )?;
            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    kvd as i32,
                    d as i32,
                    self.ws_x_bf16.ptr,
                    lyr.k_proj_bf16.ptr,
                    0.0,
                    self.ws_k.ptr as *mut f32,
                ),
                "k_proj",
            )?;
            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    kvd as i32,
                    d as i32,
                    self.ws_x_bf16.ptr,
                    lyr.v_proj_bf16.ptr,
                    0.0,
                    self.ws_v.ptr as *mut f32,
                ),
                "v_proj",
            )?;

            chk(
                minsky_cuda_head_rms_norm(
                    self.ws_q.ptr as *mut f32,
                    lyr.q_norm.ptr as *const f32,
                    (tot_toks * nh) as i32,
                    hd as i32,
                    eps,
                ),
                "q_norm",
            )?;
            chk(
                minsky_cuda_head_rms_norm(
                    self.ws_k.ptr as *mut f32,
                    lyr.k_norm.ptr as *const f32,
                    (tot_toks * nkv) as i32,
                    hd as i32,
                    eps,
                ),
                "k_norm",
            )?;

            chk(
                minsky_cuda_rope_varlen(
                    self.ws_q.ptr as *mut f32,
                    self.ws_i32_a.ptr as *const i32,
                    self.inv_freq.ptr as *const f32,
                    tot_toks as i32,
                    nh as i32,
                    hd as i32,
                ),
                "rope(q)",
            )?;
            chk(
                minsky_cuda_rope_varlen(
                    self.ws_k.ptr as *mut f32,
                    self.ws_i32_a.ptr as *const i32,
                    self.inv_freq.ptr as *const f32,
                    tot_toks as i32,
                    nkv as i32,
                    hd as i32,
                ),
                "rope(k)",
            )?;

            chk(
                minsky_cuda_causal_gqa_varlen_bf16(
                    self.ws_q.ptr as *const f32,
                    self.ws_k.ptr as *const f32,
                    self.ws_v.ptr as *const f32,
                    self.ws_i32_b.ptr as *const i32,
                    self.ws_attn_bf16.ptr,
                    tot_toks as i32,
                    nh as i32,
                    nkv as i32,
                    hd as i32,
                ),
                "causal_gqa",
            )?;

            if !std::ptr::eq(d_out_h, d_in_h) {
                chk(
                    minsky_cuda_memcpy_d2d(
                        d_out_h as *mut c_void,
                        d_in_h as *const c_void,
                        tot_toks * d * 4,
                    ),
                    "d2d(residual_attn)",
                )?;
            }
            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    d as i32,
                    qd as i32,
                    self.ws_attn_bf16.ptr,
                    self.layers[layer_idx].o_proj_bf16.ptr,
                    1.0,
                    d_out_h,
                ),
                "o_proj",
            )?;
            Ok(())
        }

        unsafe fn run_mlp_device(
            &mut self,
            layer_idx: usize,
            tot_toks: usize,
            d_in_pa: *const f32,
            d_out_h: *mut f32,
        ) -> Result<()> {
            let d = self.d_model;
            let eps = self.eps;
            let inter = self.layers[layer_idx].intermediate_size;

            self.ws_x_bf16.ensure_bytes(tot_toks * d * 2)?;
            self.ws_gate.ensure_bytes(tot_toks * inter * 4)?;
            self.ws_up.ensure_bytes(tot_toks * inter * 4)?;
            self.ws_act_bf16.ensure_bytes(tot_toks * inter * 2)?;

            let lyr = &self.layers[layer_idx];
            chk(
                minsky_cuda_rms_norm(
                    d_in_pa,
                    lyr.pa_ln.ptr as *const f32,
                    ptr::null_mut(),
                    self.ws_x_bf16.ptr,
                    tot_toks as i32,
                    d as i32,
                    eps,
                ),
                "rms_norm(pa)",
            )?;

            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    inter as i32,
                    d as i32,
                    self.ws_x_bf16.ptr,
                    lyr.gate_proj_bf16.ptr,
                    0.0,
                    self.ws_gate.ptr as *mut f32,
                ),
                "gate_proj",
            )?;
            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    inter as i32,
                    d as i32,
                    self.ws_x_bf16.ptr,
                    lyr.up_proj_bf16.ptr,
                    0.0,
                    self.ws_up.ptr as *mut f32,
                ),
                "up_proj",
            )?;

            chk(
                minsky_cuda_swiglu_bf16(
                    self.ws_gate.ptr as *const f32,
                    self.ws_up.ptr as *const f32,
                    self.ws_act_bf16.ptr,
                    tot_toks * inter,
                ),
                "swiglu",
            )?;

            if !std::ptr::eq(d_out_h, d_in_pa) {
                chk(
                    minsky_cuda_memcpy_d2d(
                        d_out_h as *mut c_void,
                        d_in_pa as *const c_void,
                        tot_toks * d * 4,
                    ),
                    "d2d(residual_mlp)",
                )?;
            }
            chk(
                minsky_cublas_linear_bf16(
                    self.ctx,
                    tot_toks as i32,
                    d as i32,
                    inter as i32,
                    self.ws_act_bf16.ptr,
                    self.layers[layer_idx].down_proj_bf16.ptr,
                    1.0,
                    d_out_h,
                ),
                "down_proj",
            )?;
            Ok(())
        }

        fn upload_varlen_batch(&mut self, seqs: &[Vec<f32>]) -> Result<usize> {
            let d = self.d_model;
            let tot_toks: usize = seqs.iter().map(|s| s.len() / d).sum();
            if tot_toks == 0 {
                return Ok(0);
            }
            let mut flat = Vec::with_capacity(tot_toks * d);
            let mut positions = Vec::with_capacity(tot_toks);
            let mut seq_starts = Vec::with_capacity(tot_toks);
            let mut cur_start = 0i32;
            for seq in seqs {
                if seq.is_empty() {
                    continue;
                }
                let tl = seq.len() / d;
                flat.extend_from_slice(seq);
                for pos in 0..tl {
                    positions.push(pos as i32);
                    seq_starts.push(cur_start);
                }
                cur_start += tl as i32;
            }
            self.ws_h.ensure_bytes(flat.len() * 4)?;
            self.ws_out.ensure_bytes(flat.len() * 4)?;
            self.ws_i32_a.ensure_bytes(tot_toks * 4)?;
            self.ws_i32_b.ensure_bytes(tot_toks * 4)?;
            unsafe {
                chk(
                    minsky_cuda_memcpy_h2d(
                        self.ws_h.ptr,
                        flat.as_ptr() as *const c_void,
                        flat.len() * 4,
                    ),
                    "h2d(batch_h)",
                )?;
                chk(
                    minsky_cuda_memcpy_h2d(
                        self.ws_i32_a.ptr,
                        positions.as_ptr() as *const c_void,
                        tot_toks * 4,
                    ),
                    "h2d(positions)",
                )?;
                chk(
                    minsky_cuda_memcpy_h2d(
                        self.ws_i32_b.ptr,
                        seq_starts.as_ptr() as *const c_void,
                        tot_toks * 4,
                    ),
                    "h2d(seq_starts)",
                )?;
            }
            Ok(tot_toks)
        }

        fn download_varlen_batch(
            &self,
            d_src: *const c_void,
            seqs_template: &[Vec<f32>],
            tot_toks: usize,
        ) -> Result<Vec<Vec<f32>>> {
            let d = self.d_model;
            let mut flat = vec![0.0f32; tot_toks * d];
            if tot_toks > 0 {
                chk(
                    unsafe {
                        minsky_cuda_memcpy_d2h(flat.as_mut_ptr() as *mut c_void, d_src, tot_toks * d * 4)
                    },
                    "d2h(batch_out)",
                )?;
            }
            let mut out = Vec::with_capacity(seqs_template.len());
            let mut off = 0usize;
            for s in seqs_template {
                let len = s.len();
                out.push(flat[off..off + len].to_vec());
                off += len;
            }
            Ok(out)
        }

        pub fn forward_layer_attn_batch(
            &mut self,
            _model: &Qwen3Model,
            layer_idx: usize,
            h_seqs: &[Vec<f32>],
        ) -> Result<Vec<Vec<f32>>> {
            let tot = self.upload_varlen_batch(h_seqs)?;
            if tot == 0 {
                return Ok(vec![Vec::new(); h_seqs.len()]);
            }
            let d_in = self.ws_h.ptr as *const f32;
            let d_out = self.ws_out.ptr as *mut f32;
            unsafe {
                self.run_attn_device(layer_idx, tot, d_in, d_out)?;
            }
            self.download_varlen_batch(self.ws_out.ptr, h_seqs, tot)
        }

        pub fn forward_layer_mlp_batch(
            &mut self,
            _model: &Qwen3Model,
            layer_idx: usize,
            pa_seqs: &[Vec<f32>],
        ) -> Result<Vec<Vec<f32>>> {
            let d = self.d_model;
            let tot_toks: usize = pa_seqs.iter().map(|s| s.len() / d).sum();
            if tot_toks == 0 {
                return Ok(vec![Vec::new(); pa_seqs.len()]);
            }
            let mut flat = Vec::with_capacity(tot_toks * d);
            for s in pa_seqs {
                flat.extend_from_slice(s);
            }
            self.ws_h.ensure_bytes(flat.len() * 4)?;
            self.ws_out.ensure_bytes(flat.len() * 4)?;
            unsafe {
                chk(
                    minsky_cuda_memcpy_h2d(
                        self.ws_h.ptr,
                        flat.as_ptr() as *const c_void,
                        flat.len() * 4,
                    ),
                    "h2d(mlp_batch)",
                )?;
                let d_in = self.ws_h.ptr as *const f32;
                let d_out = self.ws_out.ptr as *mut f32;
                self.run_mlp_device(layer_idx, tot_toks, d_in, d_out)?;
            }
            self.download_varlen_batch(self.ws_out.ptr, pa_seqs, tot_toks)
        }

        pub fn forward_all_log_probs(
            &mut self,
            model: &Qwen3Model,
            ids: &[u32],
        ) -> Result<Vec<f32>> {
            let seq_len = ids.len();
            if seq_len == 0 {
                return Ok(Vec::new());
            }
            let h0 = model.embed_sequence(ids);
            let _ = self.upload_varlen_batch(&[h0])?;
            let n_layers = self.layers.len();
            unsafe {
                for l in 0..n_layers {
                    let h_ptr = self.ws_h.ptr as *mut f32;
                    let pa_ptr = self.ws_out.ptr as *mut f32;
                    self.run_attn_device(l, seq_len, h_ptr, pa_ptr)?;
                    self.run_mlp_device(l, seq_len, pa_ptr, h_ptr)?;
                }
                let d = self.d_model;
                let v = self.vocab_size;
                self.ws_x_bf16.ensure_bytes(seq_len * d * 2)?;
                self.ws_out.ensure_bytes(seq_len * v * 4)?;
                chk(
                    minsky_cuda_rms_norm(
                        self.ws_h.ptr as *const f32,
                        self.final_norm.ptr as *const f32,
                        ptr::null_mut(),
                        self.ws_x_bf16.ptr,
                        seq_len as i32,
                        d as i32,
                        self.eps,
                    ),
                    "final_norm",
                )?;
                chk(
                    minsky_cublas_linear_bf16(
                        self.ctx,
                        seq_len as i32,
                        v as i32,
                        d as i32,
                        self.ws_x_bf16.ptr,
                        self.lm_head_bf16.ptr,
                        0.0,
                        self.ws_out.ptr as *mut f32,
                    ),
                    "lm_head(log_probs)",
                )?;
                chk(
                    minsky_cuda_log_softmax_rows(
                        self.ws_out.ptr as *mut f32,
                        seq_len as i32,
                        v as i32,
                    ),
                    "log_softmax",
                )?;
            }
            let mut out = vec![0.0f32; seq_len * self.vocab_size];
            chk(
                unsafe {
                    minsky_cuda_memcpy_d2h(
                        out.as_mut_ptr() as *mut c_void,
                        self.ws_out.ptr,
                        out.len() * 4,
                    )
                },
                "d2h(log_probs)",
            )?;
            Ok(out)
        }

        /// Batched greedy generation across `batch_ids` (`B` prompts in parallel per step!).
        pub fn generate_greedy_batch(
            &mut self,
            model: &Qwen3Model,
            batch_ids: &[Vec<u32>],
            n_tokens: usize,
        ) -> Result<Vec<Vec<u32>>> {
            if batch_ids.is_empty() || n_tokens == 0 {
                return Ok(vec![Vec::new(); batch_ids.len()]);
            }
            let mut cur_seqs: Vec<Vec<u32>> = batch_ids.to_vec();
            let mut gen_out: Vec<Vec<u32>> = vec![Vec::with_capacity(n_tokens); batch_ids.len()];
            let d = self.d_model;
            let v = self.vocab_size;

            for _step in 0..n_tokens {
                let emb_seqs: Vec<Vec<f32>> =
                    cur_seqs.iter().map(|ids| model.embed_sequence(ids)).collect();
                let tot_toks = self.upload_varlen_batch(&emb_seqs)?;
                let n_layers = self.layers.len();
                unsafe {
                    for l in 0..n_layers {
                        let h_ptr = self.ws_h.ptr as *mut f32;
                        let pa_ptr = self.ws_out.ptr as *mut f32;
                        self.run_attn_device(l, tot_toks, h_ptr, pa_ptr)?;
                        self.run_mlp_device(l, tot_toks, pa_ptr, h_ptr)?;
                    }
                }
                // Gather last token hidden state of each sequence (`B` rows of `[d]`) on device or host
                let batch_h = self.download_varlen_batch(self.ws_h.ptr, &emb_seqs, tot_toks)?;
                let b_sz = cur_seqs.len();
                let mut last_rows = Vec::with_capacity(b_sz * d);
                for sh in &batch_h {
                    last_rows.extend_from_slice(&sh[sh.len() - d..]);
                }
                self.ws_h.ensure_bytes(b_sz * d * 4)?;
                self.ws_x_bf16.ensure_bytes(b_sz * d * 2)?;
                self.ws_out.ensure_bytes(b_sz * v * 4)?;
                unsafe {
                    chk(
                        minsky_cuda_memcpy_h2d(
                            self.ws_h.ptr,
                            last_rows.as_ptr() as *const c_void,
                            b_sz * d * 4,
                        ),
                        "h2d(last_rows)",
                    )?;
                    chk(
                        minsky_cuda_rms_norm(
                            self.ws_h.ptr as *const f32,
                            self.final_norm.ptr as *const f32,
                            ptr::null_mut(),
                            self.ws_x_bf16.ptr,
                            b_sz as i32,
                            d as i32,
                            self.eps,
                        ),
                        "final_norm(gen)",
                    )?;
                    chk(
                        minsky_cublas_linear_bf16(
                            self.ctx,
                            b_sz as i32,
                            v as i32,
                            d as i32,
                            self.ws_x_bf16.ptr,
                            self.lm_head_bf16.ptr,
                            0.0,
                            self.ws_out.ptr as *mut f32,
                        ),
                        "lm_head(gen)",
                    )?;
                }
                let mut logits_batch = vec![0.0f32; b_sz * v];
                chk(
                    unsafe {
                        minsky_cuda_memcpy_d2h(
                            logits_batch.as_mut_ptr() as *mut c_void,
                            self.ws_out.ptr,
                            b_sz * v * 4,
                        )
                    },
                    "d2h(logits_gen)",
                )?;
                for bi in 0..b_sz {
                    let next_id = argmax_f32(&logits_batch[bi * v..(bi + 1) * v]) as u32;
                    cur_seqs[bi].push(next_id);
                    gen_out[bi].push(next_id);
                }
            }
            Ok(gen_out)
        }

        /// Compute symmetric Gram matrix `A^T A [cols, cols]` on GPU (`BF16` inputs, `FP32` accumulation).
        pub fn gram_at_a_bf16(&mut self, a_rm: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
            assert_eq!(a_rm.len(), rows * cols);
            let a_bf16 = DevBuf::upload_bf16_from_f32(a_rm, &mut self.ws_upload_f32)?;
            let out_dev = DevBuf::alloc(cols * cols * 4)?;
            chk(
                unsafe {
                    minsky_cublas_gram_bf16(
                        self.ctx,
                        rows as i32,
                        cols as i32,
                        1.0,
                        a_bf16.ptr,
                        0.0,
                        out_dev.ptr as *mut f32,
                    )
                },
                "cublas_gram_bf16",
            )?;
            let mut g = vec![0.0f32; cols * cols];
            chk(
                unsafe {
                    minsky_cuda_memcpy_d2h(
                        g.as_mut_ptr() as *mut c_void,
                        out_dev.ptr,
                        cols * cols * 4,
                    )
                },
                "d2h(gram)",
            )?;
            Ok(g)
        }
    }
}

#[cfg(feature = "cuda")]
pub use gpu_impl::CudaQwen3Engine;
