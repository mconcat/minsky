//! Portable CBLAS + LAPACK FFI Bindings & Closed-Form GCV Ridge Solver (`src/linalg.rs`).
//!
//! Hardened with release-mode slice bounds assertions, `i32::try_from` integer-overflow checks,
//! verified LAPACK workspace queries, macOS Accelerate compatibility, and closed-form
//! Generalized Cross-Validation (`solve_ridge_gcv`) for zero-magic-lambda chart calibration.

use anyhow::{bail, Context, Result};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Once;

static RUNTIME_POOL_INIT: Once = Once::new();

thread_local! {
    static THREAD_DESIRED_BLAS_THREADS: Cell<i32> = const { Cell::new(1) };
    static THREAD_APPLIED_BLAS_THREADS: Cell<i32> = const { Cell::new(0) };
}

#[cfg(all(unix, not(target_os = "macos")))]
extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
}

#[cfg(all(unix, not(target_os = "macos")))]
fn apply_current_thread_blas_limit(n: i32) {
    static FN_INIT: Once = Once::new();
    static mut OPENBLAS_LOCAL_FN: Option<unsafe extern "C" fn(i32) -> i32> = None;
    static mut OMP_SET_FN: Option<unsafe extern "C" fn(i32)> = None;

    unsafe {
        FN_INIT.call_once(|| {
            // `RTLD_DEFAULT` is `0` (`NULL`) on Linux/glibc & musl, `-2isize` on BSDs; Linux uses `0`.
            let rtld_default: *mut c_void = std::ptr::null_mut();
            let p_local = dlsym(rtld_default, c"openblas_set_num_threads_local".as_ptr());
            if !p_local.is_null() {
                OPENBLAS_LOCAL_FN = Some(std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(i32) -> i32,
                >(p_local));
            }
            let p_omp = dlsym(rtld_default, c"omp_set_num_threads".as_ptr());
            if !p_omp.is_null() {
                OMP_SET_FN = Some(
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i32)>(p_omp),
                );
            }
        });

        if let Some(f_omp) = OMP_SET_FN {
            f_omp(n);
        }
        if let Some(f_loc) = OPENBLAS_LOCAL_FN {
            let _ = f_loc(n);
        } else {
            // Fallback for older pthread OpenBLAS without `openblas_set_num_threads_local`:
            // keep global OpenBLAS strictly single-threaded (`1`) so Rayon workers never collide!
            openblas_set_num_threads(1);
        }
    }
}

#[cfg(not(all(unix, not(target_os = "macos"))))]
fn apply_current_thread_blas_limit(_n: i32) {}

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

extern "C" {
    #[cfg(not(target_os = "macos"))]
    fn openblas_set_num_threads(num_threads: i32);

    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );

    fn cblas_dgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );

    fn dposv_(
        uplo: *const u8,
        n: *const i32,
        nrhs: *const i32,
        a: *mut f64,
        lda: *const i32,
        b: *mut f64,
        ldb: *const i32,
        info: *mut i32,
    );

    fn dpotrf_(uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);

    fn dpotri_(uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);

    fn spotrf_(uplo: *const u8, n: *const i32, a: *mut f32, lda: *const i32, info: *mut i32);

    fn spotri_(uplo: *const u8, n: *const i32, a: *mut f32, lda: *const i32, info: *mut i32);

    fn dsyev_(
        jobz: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        w: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    fn dgeqrf_(
        m: *const i32,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );

    fn dorgqr_(
        m: *const i32,
        n: *const i32,
        k: *const i32,
        a: *mut f64,
        lda: *const i32,
        tau: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
    );
}

/// Dynamic worker thread count for Rayon & BLAS sections.
/// Capped at `16` so concurrent Rayon workers + OpenBLAS internal buffers (`<= 32`) stay strictly
/// below standard precompiled system OpenBLAS `NUM_THREADS = 56` limits even on 128/256-core servers!
pub fn default_blas_workers() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get().min(16) as i32)
        .unwrap_or(8)
}

/// Ensure Rayon's global thread pool and per-thread OpenBLAS/OpenMP (`libgomp`) thread limits
/// are bounded safely before any `.par_iter()` or CBLAS/LAPACK call!
#[inline]
pub fn ensure_runtime_thread_pool() {
    RUNTIME_POOL_INIT.call_once(|| {
        #[cfg(not(target_os = "macos"))]
        unsafe {
            // Permanently set OpenBLAS global default to `1` so no background/Rayon/test thread
            // ever inherits `nproc` (> 56) threads!
            openblas_set_num_threads(1);
        }
        apply_current_thread_blas_limit(1);
        THREAD_APPLIED_BLAS_THREADS.with(|c| c.set(1));

        let nw = default_blas_workers().max(1) as usize;
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(nw)
            .start_handler(|_| {
                apply_current_thread_blas_limit(1);
                THREAD_DESIRED_BLAS_THREADS.with(|c| c.set(1));
                THREAD_APPLIED_BLAS_THREADS.with(|c| c.set(1));
            })
            .build_global();
    });
}

/// Synchronize ONLY the current OS thread's thread-local OpenBLAS / OpenMP (`libgomp`) limit:
/// - Inside any Rayon worker (`rayon::current_thread_index().is_some()`): strictly `1` (zero nested OpenMP).
/// - Outside Rayon: this thread's own `THREAD_DESIRED_BLAS_THREADS` (`1..=16`), never racing sibling threads!
#[inline]
fn sync_thread_blas_limit() {
    ensure_runtime_thread_pool();
    let target = if rayon::current_thread_index().is_some() {
        1
    } else {
        THREAD_DESIRED_BLAS_THREADS.with(|c| c.get().clamp(1, 16))
    };
    THREAD_APPLIED_BLAS_THREADS.with(|c| {
        if c.get() != target {
            apply_current_thread_blas_limit(target);
            c.set(target);
        }
    });
}

pub fn set_blas_threads(n: i32) {
    let clamped = n.clamp(1, 16);
    THREAD_DESIRED_BLAS_THREADS.with(|c| c.set(clamped));
    sync_thread_blas_limit();
}

#[inline]
fn to_blas_i32(v: usize, label: &str) -> i32 {
    i32::try_from(v).unwrap_or_else(|_| panic!("BLAS/LAPACK dimension '{}'={} overflows i32", label, v))
}

/// Row-major `C [m, n] = A [m, k] * B^T [n, k]` (`x [m, k] @ W^T [n, k]`).
pub fn linear_f32(x: &[f32], m: usize, k: usize, w_out_in: &[f32], n: usize, out: &mut [f32]) {
    assert!(
        x.len() >= m.checked_mul(k).expect("m*k overflow"),
        "linear_f32 x slice too short: {} < {}*{}",
        x.len(),
        m,
        k
    );
    assert!(
        w_out_in.len() >= n.checked_mul(k).expect("n*k overflow"),
        "linear_f32 w slice too short: {} < {}*{}",
        w_out_in.len(),
        n,
        k
    );
    assert!(
        out.len() >= m.checked_mul(n).expect("m*n overflow"),
        "linear_f32 out slice too short: {} < {}*{}",
        out.len(),
        m,
        n
    );
    if m == 0 || n == 0 || k == 0 {
        out[..m * n].fill(0.0);
        return;
    }
    sync_thread_blas_limit();
    let m_i = to_blas_i32(m, "m");
    let n_i = to_blas_i32(n, "n");
    let k_i = to_blas_i32(k, "k");
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            m_i,
            n_i,
            k_i,
            1.0,
            x.as_ptr(),
            k_i,
            w_out_in.as_ptr(),
            k_i,
            0.0,
            out.as_mut_ptr(),
            n_i,
        );
    }
}

/// Row-major `C [m, n] = alpha * op(A) * op(B) + beta * C` with full release-mode bounds checks.
pub fn sgemm_rm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    assert!(
        a.len() >= m.checked_mul(k).expect("a m*k overflow"),
        "sgemm_rm A slice too short: {} < {}*{}",
        a.len(),
        m,
        k
    );
    assert!(
        b.len() >= k.checked_mul(n).expect("b k*n overflow"),
        "sgemm_rm B slice too short: {} < {}*{}",
        b.len(),
        k,
        n
    );
    assert!(
        c.len() >= m.checked_mul(n).expect("c m*n overflow"),
        "sgemm_rm C slice too short: {} < {}*{}",
        c.len(),
        m,
        n
    );
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    sync_thread_blas_limit();
    let lda = if trans_a { m } else { k };
    let ldb = if trans_b { k } else { n };
    let m_i = to_blas_i32(m, "m");
    let n_i = to_blas_i32(n, "n");
    let k_i = to_blas_i32(k, "k");
    let lda_i = to_blas_i32(lda, "lda");
    let ldb_i = to_blas_i32(ldb, "ldb");
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS },
            if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS },
            m_i,
            n_i,
            k_i,
            alpha,
            a.as_ptr(),
            lda_i,
            b.as_ptr(),
            ldb_i,
            beta,
            c.as_mut_ptr(),
            n_i,
        );
    }
}

pub fn dgemm_rm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    assert!(
        a.len() >= m.checked_mul(k).expect("a m*k overflow"),
        "dgemm_rm A slice too short"
    );
    assert!(
        b.len() >= k.checked_mul(n).expect("b k*n overflow"),
        "dgemm_rm B slice too short"
    );
    assert!(
        c.len() >= m.checked_mul(n).expect("c m*n overflow"),
        "dgemm_rm C slice too short"
    );
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    sync_thread_blas_limit();
    let lda = if trans_a { m } else { k };
    let ldb = if trans_b { k } else { n };
    let m_i = to_blas_i32(m, "m");
    let n_i = to_blas_i32(n, "n");
    let k_i = to_blas_i32(k, "k");
    let lda_i = to_blas_i32(lda, "lda");
    let ldb_i = to_blas_i32(ldb, "ldb");
    unsafe {
        cblas_dgemm(
            CBLAS_ROW_MAJOR,
            if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS },
            if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS },
            m_i,
            n_i,
            k_i,
            alpha,
            a.as_ptr(),
            lda_i,
            b.as_ptr(),
            ldb_i,
            beta,
            c.as_mut_ptr(),
            n_i,
        );
    }
}

/// Solve SPD linear system `A [d, d] * X [d, nrhs] = B [d, nrhs]` (row-major).
pub fn solve_spd_f64(a_sym_rm: &[f64], d: usize, b_rm: &[f64], nrhs: usize) -> Result<Vec<f64>> {
    if a_sym_rm.len() != d.checked_mul(d).context("d*d overflow")? {
        bail!("solve_spd_f64 A length mismatch");
    }
    if b_rm.len() != d.checked_mul(nrhs).context("d*nrhs overflow")? {
        bail!("solve_spd_f64 B length mismatch");
    }
    if d == 0 || nrhs == 0 {
        return Ok(Vec::new());
    }
    sync_thread_blas_limit();
    let mut a_cm = a_sym_rm.to_vec();
    let mut b_cm = vec![0.0f64; d * nrhs];
    for r in 0..d {
        for c in 0..nrhs {
            b_cm[c * d + r] = b_rm[r * nrhs + c];
        }
    }
    let uplo = b'U';
    let n_i = i32::try_from(d).context("d overflows i32")?;
    let nrhs_i = i32::try_from(nrhs).context("nrhs overflows i32")?;
    let mut info: i32 = 0;
    unsafe {
        dposv_(
            &uplo,
            &n_i,
            &nrhs_i,
            a_cm.as_mut_ptr(),
            &n_i,
            b_cm.as_mut_ptr(),
            &n_i,
            &mut info,
        );
    }
    if info != 0 {
        bail!("LAPACK dposv_ failed with info = {}", info);
    }
    let mut x_rm = vec![0.0f64; d * nrhs];
    for r in 0..d {
        for c in 0..nrhs {
            x_rm[r * nrhs + c] = b_cm[c * d + r];
        }
    }
    Ok(x_rm)
}

/// Weighted Ridge regression: `(X^T diag(w) X + lam * I) W = X^T diag(w) Y` in `f64`.
pub fn solve_ridge(
    x_rm: &[f32],
    n: usize,
    d: usize,
    y_rm: &[f32],
    k: usize,
    sample_weights: Option<&[f32]>,
    lam: f64,
) -> Result<Vec<f32>> {
    if x_rm.len() != n.checked_mul(d).context("n*d overflow")? {
        bail!("solve_ridge X length mismatch");
    }
    if y_rm.len() != n.checked_mul(k).context("n*k overflow")? {
        bail!("solve_ridge Y length mismatch");
    }
    if let Some(w) = sample_weights {
        if w.len() < n {
            bail!("solve_ridge sample_weights length {} < n {}", w.len(), n);
        }
    }
    let mut xw = vec![0.0f64; n * d];
    let mut yw = vec![0.0f64; n * k];
    for i in 0..n {
        let sw = sample_weights.map_or(1.0f64, |w| (w[i] as f64).max(0.0).sqrt());
        let x_row = &x_rm[i * d..(i + 1) * d];
        let xw_row = &mut xw[i * d..(i + 1) * d];
        for j in 0..d {
            xw_row[j] = (x_row[j] as f64) * sw;
        }
        let y_row = &y_rm[i * k..(i + 1) * k];
        let yw_row = &mut yw[i * k..(i + 1) * k];
        for c in 0..k {
            yw_row[c] = (y_row[c] as f64) * sw;
        }
    }
    let mut xtx = vec![0.0f64; d * d];
    dgemm_rm(true, false, d, d, n, 1.0, &xw, &xw, 0.0, &mut xtx);
    let eff_lam = lam.max(1e-6);
    for j in 0..d {
        xtx[j * d + j] += eff_lam;
    }
    let mut xty = vec![0.0f64; d * k];
    dgemm_rm(true, false, d, k, n, 1.0, &xw, &yw, 0.0, &mut xty);
    let w64 = solve_spd_f64(&xtx, d, &xty, k)?;
    Ok(w64.into_iter().map(|v| v as f32).collect())
}

/// Closed-Form Generalized Cross-Validation (GCV) Ridge Regression:
/// Automatically selects optimal regularization $\lambda^* \in [10^{-2} \bar{\sigma}, 10^{2} \bar{\sigma}]$
/// minimizing $\operatorname{GCV}(\lambda) = \frac{\|Y_w - X_w W_\lambda\|_F^2}{(1 - \operatorname{df}(\lambda) / N_{\text{eff}})^2}$
/// via a single eigendecomposition of the Gram matrix (dual $N_{\text{act}} \times N_{\text{act}}$ when $N_{\text{act}} < d$,
/// primal $d \times d$ otherwise), eliminating manual `:lambda` tuning!
pub fn solve_ridge_gcv(
    x_rm: &[f32],
    n: usize,
    d: usize,
    y_rm: &[f32],
    k: usize,
    sample_weights: Option<&[f32]>,
) -> Result<(Vec<f32>, f64)> {
    if x_rm.len() != n.checked_mul(d).context("n*d overflow")? {
        bail!("solve_ridge_gcv X length mismatch");
    }
    if y_rm.len() != n.checked_mul(k).context("n*k overflow")? {
        bail!("solve_ridge_gcv Y length mismatch");
    }
    if let Some(w) = sample_weights {
        if w.len() < n {
            bail!("solve_ridge_gcv sample_weights length {} < n {}", w.len(), n);
        }
    }

    // Filter strictly positive-weight rows (`sw > 1e-8`)
    let mut act_x = Vec::new();
    let mut act_y = Vec::new();
    let mut n_act = 0usize;
    for i in 0..n {
        let wi = sample_weights.map_or(1.0f64, |w| (w[i] as f64).max(0.0));
        if wi <= 1e-10 {
            continue;
        }
        let sw = wi.sqrt();
        for &xv in &x_rm[i * d..(i + 1) * d] {
            act_x.push((xv as f64) * sw);
        }
        for &yv in &y_rm[i * k..(i + 1) * k] {
            act_y.push((yv as f64) * sw);
        }
        n_act += 1;
    }
    if n_act == 0 {
        return Ok((vec![0.0f32; d * k], 1.0));
    }

    let y_norm2: f64 = act_y.iter().map(|&v| v * v).sum();
    let n_eff = (n_act as f64).max(2.0);

    // Dual kernel spectral GCV when `n_act <= d`, primal spectral GCV when `n_act > d`
    if n_act <= d {
        let mut k_gram = vec![0.0f64; n_act * n_act];
        dgemm_rm(false, true, n_act, n_act, d, 1.0, &act_x, &act_x, 0.0, &mut k_gram);
        let (evals, evecs_rm) = sym_eigh_f64(&k_gram, n_act)?;
        // `U^T Y` where columns of `evecs_rm [n_act, n_act]` are eigenvectors `u_m`!
        let mut ut_y = vec![0.0f64; n_act * k];
        dgemm_rm(true, false, n_act, k, n_act, 1.0, &evecs_rm, &act_y, 0.0, &mut ut_y);

        let mean_ev = (evals.iter().map(|&e| e.max(0.0)).sum::<f64>() / (n_act as f64)).max(1e-8);
        let mut best_lam = mean_ev;
        let mut best_gcv = f64::INFINITY;
        for step in -20..=20 {
            let mult = 10.0f64.powf((step as f64) * 0.15);
            let lam = (mean_ev * mult).max(1e-10);
            let mut rss = 0.0f64;
            let mut sum_res_ratio = 0.0f64;
            for m in 0..n_act {
                let s = evals[m].max(0.0);
                let ratio_res = lam / (s + lam);
                let mut u_norm2 = 0.0f64;
                for c in 0..k {
                    let v = ut_y[m * k + c];
                    u_norm2 += v * v;
                }
                rss += ratio_res * ratio_res * u_norm2;
                sum_res_ratio += ratio_res;
            }
            let one_minus_df = sum_res_ratio / (n_act as f64);
            let denom = one_minus_df * one_minus_df;
            if denom > 1e-24 {
                let gcv = rss / denom;
                if gcv < best_gcv {
                    best_gcv = gcv;
                    best_lam = lam;
                }
            }
        }

        // `W = X_w^T U diag(1 / (s + lam*)) U^T Y_w`
        let mut scaled_uty = vec![0.0f64; n_act * k];
        for m in 0..n_act {
            let inv = 1.0 / (evals[m].max(0.0) + best_lam);
            for c in 0..k {
                scaled_uty[m * k + c] = inv * ut_y[m * k + c];
            }
        }
        let mut alpha = vec![0.0f64; n_act * k];
        dgemm_rm(false, false, n_act, k, n_act, 1.0, &evecs_rm, &scaled_uty, 0.0, &mut alpha);
        let mut w64 = vec![0.0f64; d * k];
        dgemm_rm(true, false, d, k, n_act, 1.0, &act_x, &alpha, 0.0, &mut w64);
        Ok((w64.into_iter().map(|v| v as f32).collect(), best_lam))
    } else {
        let mut xtx = vec![0.0f64; d * d];
        dgemm_rm(true, false, d, d, n_act, 1.0, &act_x, &act_x, 0.0, &mut xtx);
        let mut xty = vec![0.0f64; d * k];
        dgemm_rm(true, false, d, k, n_act, 1.0, &act_x, &act_y, 0.0, &mut xty);
        let (evals, evecs_rm) = sym_eigh_f64(&xtx, d)?;
        let mut vt_xty = vec![0.0f64; d * k];
        dgemm_rm(true, false, d, k, d, 1.0, &evecs_rm, &xty, 0.0, &mut vt_xty);

        let pos_evals: Vec<f64> = evals.iter().copied().filter(|&e| e > 1e-6).collect();
        let mean_ev = if !pos_evals.is_empty() {
            pos_evals.iter().sum::<f64>() / (pos_evals.len() as f64)
        } else {
            1.0
        };

        // Total squared Y in orthogonal complement of Col(X): `y_perp2 = ||Y||^2 - sum_{s_m > 1e-8} ||v_m^T X^T Y||^2 / s_m`
        let mut y_proj2 = 0.0f64;
        let mut mode_q2 = vec![0.0f64; d];
        for m in 0..d {
            let mut q2 = 0.0f64;
            for c in 0..k {
                let v = vt_xty[m * k + c];
                q2 += v * v;
            }
            mode_q2[m] = q2;
            if evals[m] > 1e-7 {
                y_proj2 += q2 / evals[m];
            }
        }
        let y_perp2 = (y_norm2 - y_proj2).max(0.0);

        let mut best_lam = mean_ev.max(1e-8);
        let mut best_gcv = f64::INFINITY;
        for step in -20..=20 {
            let mult = 10.0f64.powf((step as f64) * 0.15);
            let lam = (mean_ev.max(1e-8) * mult).max(1e-10);
            let mut rss = y_perp2;
            let mut df = 0.0f64;
            for m in 0..d {
                let s = evals[m].max(0.0);
                if s > 1e-7 {
                    let shrink = lam / (s + lam);
                    rss += (shrink * shrink) * (mode_q2[m] / s);
                    df += s / (s + lam);
                }
            }
            let one_minus_df = 1.0 - (df / n_eff);
            let denom = one_minus_df * one_minus_df;
            if denom > 1e-24 {
                let gcv = rss / denom;
                if gcv < best_gcv {
                    best_gcv = gcv;
                    best_lam = lam;
                }
            }
        }

        let mut scaled = vec![0.0f64; d * k];
        for m in 0..d {
            let inv = 1.0 / (evals[m].max(0.0) + best_lam);
            for c in 0..k {
                scaled[m * k + c] = inv * vt_xty[m * k + c];
            }
        }
        let mut w64 = vec![0.0f64; d * k];
        dgemm_rm(false, false, d, k, d, 1.0, &evecs_rm, &scaled, 0.0, &mut w64);
        Ok((w64.into_iter().map(|v| v as f32).collect(), best_lam))
    }
}

/// Orthonormalize columns of `A [m, n]` (`m >= n`, row-major) via LAPACK `dgeqrf_` + `dorgqr_`.
pub fn qr_orthonormalize(a_rm: &[f32], m: usize, n: usize) -> Result<Vec<f32>> {
    if m < n || a_rm.len() != m.checked_mul(n).context("m*n overflow")? {
        bail!("qr_orthonormalize invalid dimensions m={}, n={}, len={}", m, n, a_rm.len());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    sync_thread_blas_limit();
    let mut a_cm = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            a_cm[c * m + r] = a_rm[r * n + c] as f64;
        }
    }
    let m_i = i32::try_from(m).context("m overflows i32")?;
    let n_i = i32::try_from(n).context("n overflows i32")?;
    let mut tau = vec![0.0f64; n];
    let mut info: i32 = 0;
    let mut work_q = [0.0f64; 1];
    let minus1: i32 = -1;

    unsafe {
        dgeqrf_(
            &m_i,
            &n_i,
            a_cm.as_mut_ptr(),
            &m_i,
            tau.as_mut_ptr(),
            work_q.as_mut_ptr(),
            &minus1,
            &mut info,
        );
    }
    if info != 0 || !work_q[0].is_finite() || work_q[0] < 1.0 {
        bail!("dgeqrf_ workspace query failed: info={}", info);
    }
    let lwork1 = (work_q[0] as usize).max(n * 32);
    let lwork1_i = i32::try_from(lwork1).context("lwork1 overflows i32")?;
    let mut work1 = vec![0.0f64; lwork1];
    unsafe {
        dgeqrf_(
            &m_i,
            &n_i,
            a_cm.as_mut_ptr(),
            &m_i,
            tau.as_mut_ptr(),
            work1.as_mut_ptr(),
            &lwork1_i,
            &mut info,
        );
    }
    if info != 0 {
        bail!("dgeqrf_ failed: info={}", info);
    }

    let mut r_signs = vec![1.0f64; n];
    for c in 0..n {
        if a_cm[c * m + c] < 0.0 {
            r_signs[c] = -1.0;
        }
    }

    unsafe {
        dorgqr_(
            &m_i,
            &n_i,
            &n_i,
            a_cm.as_mut_ptr(),
            &m_i,
            tau.as_mut_ptr(),
            work_q.as_mut_ptr(),
            &minus1,
            &mut info,
        );
    }
    if info != 0 || !work_q[0].is_finite() || work_q[0] < 1.0 {
        bail!("dorgqr_ workspace query failed: info={}", info);
    }
    let lwork2 = (work_q[0] as usize).max(n * 32);
    let lwork2_i = i32::try_from(lwork2).context("lwork2 overflows i32")?;
    let mut work2 = vec![0.0f64; lwork2];
    unsafe {
        dorgqr_(
            &m_i,
            &n_i,
            &n_i,
            a_cm.as_mut_ptr(),
            &m_i,
            tau.as_mut_ptr(),
            work2.as_mut_ptr(),
            &lwork2_i,
            &mut info,
        );
    }
    if info != 0 {
        bail!("dorgqr_ failed: info={}", info);
    }

    let mut q_rm = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            q_rm[r * n + c] = (a_cm[c * m + r] * r_signs[c]) as f32;
        }
    }
    Ok(q_rm)
}

/// Symmetric eigendecomposition of `G [d, d]` (ascending eigenvalues `w [d]`, eigenvectors as columns of `V [d, d]` row-major).
pub fn sym_eigh_f64(g_sym_rm: &[f64], d: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if g_sym_rm.len() != d.checked_mul(d).context("d*d overflow")? {
        bail!("sym_eigh_f64 matrix length mismatch");
    }
    if d == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    sync_thread_blas_limit();
    let mut a_cm = g_sym_rm.to_vec();
    let mut w = vec![0.0f64; d];
    let jobz = b'V';
    let uplo = b'U';
    let n_i = i32::try_from(d).context("d overflows i32")?;
    let minus1: i32 = -1;
    let mut work_q = [0.0f64; 1];
    let mut info: i32 = 0;

    unsafe {
        dsyev_(
            &jobz,
            &uplo,
            &n_i,
            a_cm.as_mut_ptr(),
            &n_i,
            w.as_mut_ptr(),
            work_q.as_mut_ptr(),
            &minus1,
            &mut info,
        );
    }
    if info != 0 || !work_q[0].is_finite() || work_q[0] < 1.0 {
        bail!("LAPACK dsyev_ workspace query failed: info={}", info);
    }
    let lwork = (work_q[0] as usize).max(3 * d);
    let lwork_i = i32::try_from(lwork).context("dsyev_ lwork overflows i32")?;
    let mut work = vec![0.0f64; lwork];
    unsafe {
        dsyev_(
            &jobz,
            &uplo,
            &n_i,
            a_cm.as_mut_ptr(),
            &n_i,
            w.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork_i,
            &mut info,
        );
    }
    if info != 0 {
        bail!("LAPACK dsyev_ failed: info={}", info);
    }
    let mut v_rm = vec![0.0f64; d * d];
    for r in 0..d {
        for c in 0..d {
            v_rm[r * d + c] = a_cm[c * d + r];
        }
    }
    Ok((w, v_rm))
}

/// In-place Symmetric Positive-Definite (SPD) matrix inverse `A <- A^{-1}` (`f32`, `[n, n]` row-major)
/// via LAPACK Cholesky (`spotrf_` + `spotri_`), filling both upper and lower triangles symmetrically.
pub fn spd_inv_f32(a_sym_rm: &mut [f32], n: usize) -> Result<()> {
    if a_sym_rm.len() != n.checked_mul(n).context("n*n overflow")? {
        bail!("spd_inv_f32 length mismatch: {} != {}*{}", a_sym_rm.len(), n, n);
    }
    if n == 0 {
        return Ok(());
    }
    // Enforce exact input symmetry before LAPACK reads one triangle.
    for r in 0..n {
        for c in 0..r {
            let avg = 0.5 * (a_sym_rm[r * n + c] + a_sym_rm[c * n + r]);
            a_sym_rm[r * n + c] = avg;
            a_sym_rm[c * n + r] = avg;
        }
    }
    sync_thread_blas_limit();
    // Fortran `'U'` (column-major upper triangle `i_col >= i_row`) maps to C row-major `r >= c`!
    let uplo = b'U';
    let n_i = i32::try_from(n).context("n overflows i32")?;
    let mut info: i32 = 0;
    unsafe {
        spotrf_(&uplo, &n_i, a_sym_rm.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        bail!("LAPACK spotrf_ failed with info = {}", info);
    }
    unsafe {
        spotri_(&uplo, &n_i, a_sym_rm.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        bail!("LAPACK spotri_ failed with info = {}", info);
    }
    // Mirror row-major lower triangle (`r > c`) into row-major upper triangle (`c > r`).
    for r in 0..n {
        for c in 0..r {
            a_sym_rm[c * n + r] = a_sym_rm[r * n + c];
        }
    }
    Ok(())
}

/// In-place Symmetric Positive-Definite (SPD) matrix inverse `A <- A^{-1}` (`f64`, `[n, n]` row-major)
/// via LAPACK Cholesky (`dpotrf_` + `dpotri_`), filling both upper and lower triangles symmetrically.
pub fn spd_inv_f64(a_sym_rm: &mut [f64], n: usize) -> Result<()> {
    if a_sym_rm.len() != n.checked_mul(n).context("n*n overflow")? {
        bail!("spd_inv_f64 length mismatch: {} != {}*{}", a_sym_rm.len(), n, n);
    }
    if n == 0 {
        return Ok(());
    }
    for r in 0..n {
        for c in 0..r {
            let avg = 0.5 * (a_sym_rm[r * n + c] + a_sym_rm[c * n + r]);
            a_sym_rm[r * n + c] = avg;
            a_sym_rm[c * n + r] = avg;
        }
    }
    sync_thread_blas_limit();
    let uplo = b'U';
    let n_i = i32::try_from(n).context("n overflows i32")?;
    let mut info: i32 = 0;
    unsafe {
        dpotrf_(&uplo, &n_i, a_sym_rm.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        bail!("LAPACK dpotrf_ failed with info = {}", info);
    }
    unsafe {
        dpotri_(&uplo, &n_i, a_sym_rm.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        bail!("LAPACK dpotri_ failed with info = {}", info);
    }
    for r in 0..n {
        for c in 0..r {
            a_sym_rm[c * n + r] = a_sym_rm[r * n + c];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spd_inv_f32_and_f64_exact_triangles() {
        let n = 7usize;
        let mut h64 = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let v = ((i * 3 + j * 5 + 1) as f64).sin() * ((i + 2 * j + 3) as f64).cos();
                h64[i * n + j] = v;
            }
        }
        let mut spd64 = vec![0.0f64; n * n];
        dgemm_rm(true, false, n, n, n, 1.0, &h64, &h64, 0.0, &mut spd64);
        for i in 0..n {
            spd64[i * n + i] += 0.35;
        }
        let orig64 = spd64.clone();
        spd_inv_f64(&mut spd64, n).expect("spd_inv_f64");
        let mut prod64 = vec![0.0f64; n * n];
        dgemm_rm(false, false, n, n, n, 1.0, &orig64, &spd64, 0.0, &mut prod64);
        for r in 0..n {
            for c in 0..n {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (prod64[r * n + c] - target).abs() < 1e-11,
                    "spd_inv_f64 mismatch at ({}, {}): {} vs {}",
                    r,
                    c,
                    prod64[r * n + c],
                    target
                );
            }
        }

        let orig32: Vec<f32> = orig64.iter().map(|&x| x as f32).collect();
        let mut inv32 = orig32.clone();
        spd_inv_f32(&mut inv32, n).expect("spd_inv_f32");
        let mut prod32 = vec![0.0f32; n * n];
        sgemm_rm(false, false, n, n, n, 1.0, &orig32, &inv32, 0.0, &mut prod32);
        for r in 0..n {
            for c in 0..n {
                let target = if r == c { 1.0f32 } else { 0.0f32 };
                assert!(
                    (prod32[r * n + c] - target).abs() < 1e-4,
                    "spd_inv_f32 mismatch at ({}, {}): {} vs {}",
                    r,
                    c,
                    prod32[r * n + c],
                    target
                );
            }
        }
    }
}
