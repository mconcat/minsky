// Pure-Rust FFI CUDA C++17 + cuBLAS BF16 Inference & Gram Accelerator for `Minsky v0.4`.
// Zero Python, zero PyTorch, zero `--use_fast_math` (exact IEEE-754 FP32 accumulation + `__float2bfloat16_rn`).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

extern "C" {

struct MinskyCudaCtx {
    cublasHandle_t cublas;
};

int minsky_cuda_device_count(int* out_count) {
    cudaError_t err = cudaGetDeviceCount(out_count);
    if (err != cudaSuccess) {
        *out_count = 0;
        return 0;
    }
    return 0;
}

int minsky_cuda_init(int device_id, MinskyCudaCtx** out_ctx) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return static_cast<int>(err);
    MinskyCudaCtx* ctx = new MinskyCudaCtx();
    cublasStatus_t st = cublasCreate(&ctx->cublas);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return 1000 + static_cast<int>(st);
    }
    *out_ctx = ctx;
    return 0;
}

void minsky_cuda_destroy(MinskyCudaCtx* ctx) {
    if (ctx) {
        cublasDestroy(ctx->cublas);
        delete ctx;
    }
}

int minsky_cuda_malloc(void** ptr, size_t bytes) {
    if (bytes == 0) {
        *ptr = nullptr;
        return 0;
    }
    return static_cast<int>(cudaMalloc(ptr, bytes));
}

int minsky_cuda_free(void* ptr) {
    if (!ptr) return 0;
    return static_cast<int>(cudaFree(ptr));
}

int minsky_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

int minsky_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

int minsky_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(src[idx]);
    }
}

int minsky_cuda_f32_to_bf16(const float* d_src, void* d_dst, size_t n) {
    if (n == 0) return 0;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    k_f32_to_bf16<<<blocks, threads>>>(d_src, reinterpret_cast<__nv_bfloat16*>(d_dst), n);
    return static_cast<int>(cudaGetLastError());
}

// Row-major `Y_f32 [m, n] = X_bf16 [m, k] * W_bf16 [n, k]^T + beta * Y_f32 [m, n]`
int minsky_cublas_linear_bf16(
    MinskyCudaCtx* ctx,
    int m,
    int n,
    int k,
    const void* d_x_bf16,
    const void* d_w_bf16,
    float beta,
    float* d_y_f32
) {
    if (m == 0 || n == 0 || k == 0) return 0;
    float alpha = 1.0f;
    cublasStatus_t st = cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        d_w_bf16,
        CUDA_R_16BF,
        k,
        d_x_bf16,
        CUDA_R_16BF,
        k,
        &beta,
        d_y_f32,
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (1000 + static_cast<int>(st));
}

// Row-major symmetric Gram `G_f32 [n, n] = alpha * A_bf16 [m, n]^T * A_bf16 [m, n] + beta * G_f32 [n, n]`
int minsky_cublas_gram_bf16(
    MinskyCudaCtx* ctx,
    int m,
    int n,
    float alpha,
    const void* d_a_bf16,
    float beta,
    float* d_g_f32
) {
    if (m == 0 || n == 0) return 0;
    cublasStatus_t st = cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        n,
        n,
        m,
        &alpha,
        d_a_bf16,
        CUDA_R_16BF,
        n,
        d_a_bf16,
        CUDA_R_16BF,
        n,
        &beta,
        d_g_f32,
        CUDA_R_32F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (1000 + static_cast<int>(st));
}

// Row-wise RMSNorm `out[r, j] = x[r, j] * rsqrt(mean(x[r]^2) + eps) * gamma[j]` (1 block of 256 threads per row)
__global__ void k_rms_norm_rows(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows,
    int d,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + static_cast<size_t>(r) * d;
    float local_ss = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float v = xr[j];
        local_ss += v * v;
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = local_ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(d) + eps);
    float* orow = out_f32 ? (out_f32 + static_cast<size_t>(r) * d) : nullptr;
    __nv_bfloat16* brow = out_bf16 ? (out_bf16 + static_cast<size_t>(r) * d) : nullptr;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float val = xr[j] * inv_rms * gamma[j];
        if (orow) orow[j] = val;
        if (brow) brow[j] = __float2bfloat16_rn(val);
    }
}

int minsky_cuda_rms_norm(
    const float* d_x,
    const float* d_gamma,
    float* d_out_f32,
    void* d_out_bf16,
    int rows,
    int d,
    float eps
) {
    if (rows <= 0) return 0;
    k_rms_norm_rows<<<rows, 256>>>(
        d_x,
        d_gamma,
        d_out_f32,
        reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
        rows,
        d,
        eps
    );
    return static_cast<int>(cudaGetLastError());
}

// Per-head in-place RMSNorm `buf [total_heads, hd]` (1 block of 64 threads per head)
__global__ void k_head_rms_norm_inplace(
    float* __restrict__ buf,
    const float* __restrict__ gamma,
    int total_heads,
    int hd,
    float eps
) {
    int h = blockIdx.x;
    if (h >= total_heads) return;
    float* sl = buf + static_cast<size_t>(h) * hd;
    float local_ss = 0.0f;
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        float v = sl[j];
        local_ss += v * v;
    }
    __shared__ float s_sum[64];
    s_sum[threadIdx.x] = local_ss;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(hd) + eps);
    for (int j = threadIdx.x; j < hd; j += blockDim.x) {
        sl[j] = sl[j] * inv_rms * gamma[j];
    }
}

int minsky_cuda_head_rms_norm(float* d_buf, const float* d_gamma, int total_heads, int hd, float eps) {
    if (total_heads <= 0) return 0;
    k_head_rms_norm_inplace<<<total_heads, 64>>>(d_buf, d_gamma, total_heads, hd, eps);
    return static_cast<int>(cudaGetLastError());
}

// Batched variable-length RoPE in-place using per-token sequence positions `d_positions [total_toks]`!
__global__ void k_rope_varlen_inplace(
    float* __restrict__ buf,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freq,
    int total_toks,
    int num_heads,
    int hd
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = hd / 2;
    int tot = total_toks * num_heads * half;
    if (idx >= tot) return;

    int m = idx % half;
    int rem = idx / half;
    int h = rem % num_heads;
    int t = rem / num_heads;

    float pos = static_cast<float>(positions[t]);
    float ang = pos * inv_freq[m];
    float c = cosf(ang);
    float s = sinf(ang);

    size_t base = (static_cast<size_t>(t) * num_heads + h) * hd;
    float x0 = buf[base + m];
    float x1 = buf[base + half + m];
    buf[base + m] = x0 * c - x1 * s;
    buf[base + half + m] = x1 * c + x0 * s;
}

int minsky_cuda_rope_varlen(
    float* d_buf,
    const int32_t* d_positions,
    const float* d_inv_freq,
    int total_toks,
    int num_heads,
    int hd
) {
    int tot = total_toks * num_heads * (hd / 2);
    if (tot <= 0) return 0;
    int threads = 256;
    int blocks = (tot + threads - 1) / threads;
    k_rope_varlen_inplace<<<blocks, threads>>>(d_buf, d_positions, d_inv_freq, total_toks, num_heads, hd);
    return static_cast<int>(cudaGetLastError());
}

// Batched variable-length causal GQA Softmax Attention -> BF16 output `[total_toks, nh * hd]`!
// Grid: `(total_toks, nh)`, Block: `64` threads.
// `d_seq_starts [total_toks]` gives the start token offset of token `t`'s sequence, so `tk in [seq_start ..= t]`!
__global__ void k_causal_gqa_varlen_bf16(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int32_t* __restrict__ seq_starts,
    __nv_bfloat16* __restrict__ out_bf16,
    int total_toks,
    int nh,
    int nkv,
    int hd
) {
    int tq = blockIdx.x;
    int qh = blockIdx.y;
    if (tq >= total_toks || qh >= nh) return;

    int gqa = nh / nkv;
    int kh = qh / gqa;
    int qd = nh * hd;
    int kvd = nkv * hd;
    int s_start = seq_starts[tq];
    float scale = rsqrtf(static_cast<float>(hd));

    const float* q_vec = q + static_cast<size_t>(tq) * qd + qh * hd;

    // Pass 1: find max causal logit across `tk in [s_start ..= tq]`
    float local_max = -1e30f;
    for (int tk = s_start + threadIdx.x; tk <= tq; tk += blockDim.x) {
        const float* k_vec = k + static_cast<size_t>(tk) * kvd + kh * hd;
        float dot = 0.0f;
        for (int j = 0; j < hd; ++j) {
            dot += q_vec[j] * k_vec[j];
        }
        float sc = dot * scale;
        if (sc > local_max) local_max = sc;
    }
    __shared__ float s_red[64];
    s_red[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_red[threadIdx.x + s] > s_red[threadIdx.x]) {
            s_red[threadIdx.x] = s_red[threadIdx.x + s];
        }
        __syncthreads();
    }
    float max_s = s_red[0];

    // Pass 2: accumulate `sum_exp` and weighted value `acc[0..4]` (supports `hd <= 256` with 64 threads -> <= 4 elems/thread!)
    // Each thread computes `sum_exp` over its subset of `tk`? Better: parallelize over `tk` for `sum_exp`,
    // OR for `L <= 512` compute `w_tk` in shared memory! Let's support arbitrary sequence length with ZERO shared-mem cap
    // by having all threads step `tk` together or parallelizing `j` across `threadIdx.x`!
    // Wait: `hd` is typically `64` or `128` (`<= 256`), and `blockDim.x == 64`!
    // If each thread owns `j = threadIdx.x, threadIdx.x + 64, ...` (`<= 4` registers!), and we use a 64-entry tile over `tk`:
    __shared__ float s_weights[64];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float total_sum_e = 0.0f;

    for (int tile_base = s_start; tile_base <= tq; tile_base += 64) {
        int tk = tile_base + threadIdx.x;
        float w_e = 0.0f;
        if (tk <= tq) {
            const float* k_vec = k + static_cast<size_t>(tk) * kvd + kh * hd;
            float dot = 0.0f;
            for (int j = 0; j < hd; ++j) {
                dot += q_vec[j] * k_vec[j];
            }
            w_e = expf(dot * scale - max_s);
        }
        s_weights[threadIdx.x] = w_e;
        s_red[threadIdx.x] = w_e;
        __syncthreads();

        for (int s = 32; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                s_red[threadIdx.x] += s_red[threadIdx.x + s];
            }
            __syncthreads();
        }
        total_sum_e += s_red[0];

        int tile_end = (tile_base + 64 <= tq + 1) ? 64 : (tq - tile_base + 1);
        for (int ti = 0; ti < tile_end; ++ti) {
            float wt = s_weights[ti];
            const float* v_vec = v + static_cast<size_t>(tile_base + ti) * kvd + kh * hd;
            for (int c = 0; c < 4; ++c) {
                int j = threadIdx.x + c * 64;
                if (j < hd) {
                    acc[c] += wt * v_vec[j];
                }
            }
        }
        __syncthreads();
    }

    float inv_sum = 1.0f / fmaxf(total_sum_e, 1e-20f);
    __nv_bfloat16* out_h = out_bf16 + static_cast<size_t>(tq) * qd + qh * hd;
    for (int c = 0; c < 4; ++c) {
        int j = threadIdx.x + c * 64;
        if (j < hd) {
            out_h[j] = __float2bfloat16_rn(acc[c] * inv_sum);
        }
    }
}

int minsky_cuda_causal_gqa_varlen_bf16(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const int32_t* d_seq_starts,
    void* d_out_bf16,
    int total_toks,
    int nh,
    int nkv,
    int hd
) {
    if (total_toks <= 0 || nh <= 0) return 0;
    dim3 grid(total_toks, nh);
    k_causal_gqa_varlen_bf16<<<grid, 64>>>(
        d_q,
        d_k,
        d_v,
        d_seq_starts,
        reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
        total_toks,
        nh,
        nkv,
        hd
    );
    return static_cast<int>(cudaGetLastError());
}

// SwiGLU activation `out_bf16[i] = bf16(silu(gate[i]) * up[i])`
__global__ void k_swiglu_bf16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out_bf16,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out_bf16[i] = __float2bfloat16_rn(silu * up[i]);
    }
}

int minsky_cuda_swiglu_bf16(const float* d_gate, const float* d_up, void* d_out_bf16, size_t n) {
    if (n == 0) return 0;
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    k_swiglu_bf16<<<blocks, threads>>>(
        d_gate,
        d_up,
        reinterpret_cast<__nv_bfloat16*>(d_out_bf16),
        n
    );
    return static_cast<int>(cudaGetLastError());
}

// Row-wise log-softmax in-place on `logits [rows, vocab_size]` (1 block of 256 threads per row)
__global__ void k_log_softmax_rows(float* __restrict__ logits, int rows, int vocab_size) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* row = logits + static_cast<size_t>(r) * vocab_size;
    float local_max = -1e30f;
    for (int j = threadIdx.x; j < vocab_size; j += blockDim.x) {
        float v = row[j];
        if (v > local_max) local_max = v;
    }
    __shared__ float s_max[256];
    s_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_max[threadIdx.x + s] > s_max[threadIdx.x]) {
            s_max[threadIdx.x] = s_max[threadIdx.x + s];
        }
        __syncthreads();
    }
    float mx = s_max[0];

    double local_sum = 0.0;
    for (int j = threadIdx.x; j < vocab_size; j += blockDim.x) {
        local_sum += exp(static_cast<double>(row[j] - mx));
    }
    __shared__ double s_sum[256];
    s_sum[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float log_z = static_cast<float>(static_cast<double>(mx) + log(s_sum[0]));
    for (int j = threadIdx.x; j < vocab_size; j += blockDim.x) {
        row[j] -= log_z;
    }
}

int minsky_cuda_log_softmax_rows(float* d_logits, int rows, int vocab_size) {
    if (rows <= 0) return 0;
    k_log_softmax_rows<<<rows, 256>>>(d_logits, rows, vocab_size);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
