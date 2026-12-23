use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn configure_blas_lapack() {
    println!("cargo:rerun-if-env-changed=OPENBLAS_DIR");
    println!("cargo:rerun-if-env-changed=BLAS_LIB_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        return;
    }

    // 1. Explicit user environment override (`OPENBLAS_DIR` or `BLAS_LIB_DIR`)
    for var in ["OPENBLAS_DIR", "BLAS_LIB_DIR"] {
        if let Ok(dir) = env::var(var) {
            let p = PathBuf::from(&dir);
            let lib_p = if p.join("lib").exists() {
                p.join("lib")
            } else {
                p
            };
            println!("cargo:rustc-link-search=native={}", lib_p.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_p.display());
            println!("cargo:rustc-link-lib=dylib=openblas");
            return;
        }
    }

    // 2. Standard `pkg-config --libs openblas`
    if let Ok(out) = Command::new("pkg-config")
        .args(["--libs-only-L", "openblas"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            for tok in s.split_whitespace() {
                if let Some(dir) = tok.strip_prefix("-L") {
                    println!("cargo:rustc-link-search=native={}", dir);
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir);
                }
            }
            println!("cargo:rustc-link-lib=dylib=openblas");
            return;
        }
    }

    // 3. Probe standard system & Homebrew library directories dynamically on the build host
    let mut candidates = vec![
        PathBuf::from("/usr/lib/x86_64-linux-gnu"),
        PathBuf::from("/usr/lib/aarch64-linux-gnu"),
        PathBuf::from("/usr/lib64"),
        PathBuf::from("/usr/local/lib"),
        PathBuf::from("/home/linuxbrew/.linuxbrew/lib"),
    ];
    if let Ok(home) = env::var("HOME") {
        candidates.push(Path::new(&home).join(".linuxbrew/lib"));
    }

    for cand in candidates {
        if cand.join("libopenblas.so").exists() || cand.join("libopenblas.so.0").exists() {
            println!("cargo:rustc-link-search=native={}", cand.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cand.display());
            break;
        }
    }
    println!("cargo:rustc-link-lib=dylib=openblas");
}

fn configure_cuda_if_enabled() {
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    println!("cargo:rerun-if-changed=src/cuda_infer.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=MINSKY_CUDA_ARCH");

    let cuda_home = env::var("CUDA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/usr/local/cuda"));
    let nvcc = if cuda_home.join("bin/nvcc").exists() {
        cuda_home.join("bin/nvcc")
    } else {
        PathBuf::from("nvcc")
    };

    // Detect host GPU compute capability or honor `MINSKY_CUDA_ARCH`
    let arch_flag = if let Ok(arch) = env::var("MINSKY_CUDA_ARCH") {
        format!("-arch={}", arch)
    } else if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        let s = String::from_utf8_lossy(&out.stdout);
        let first = s.lines().next().unwrap_or("").trim().replace('.', "");
        if !first.is_empty() && first.chars().all(|c| c.is_ascii_digit()) {
            format!("-arch=sm_{}", first)
        } else {
            "-arch=sm_89".to_string()
        }
    } else {
        "-arch=sm_89".to_string()
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("cuda_infer.o");
    let lib_path = out_dir.join("libminsky_cuda.a");

    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "-std=c++17",
            &arch_flag,
            "-Xcompiler",
            "-fPIC,-Wall",
            "-c",
            "src/cuda_infer.cu",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke nvcc for --features cuda");
    if !status.success() {
        panic!("nvcc compilation of src/cuda_infer.cu failed");
    }

    let ar_status = Command::new("ar")
        .args(["crus"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("Failed to invoke ar");
    if !ar_status.success() {
        panic!("ar failed creating libminsky_cuda.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    let lib64 = cuda_home.join("lib64");
    if lib64.exists() {
        println!("cargo:rustc-link-search=native={}", lib64.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib64.display());
    }
    let targets_lib = cuda_home.join("targets/x86_64-linux/lib");
    if targets_lib.exists() {
        println!("cargo:rustc-link-search=native={}", targets_lib.display());
    }
    println!("cargo:rustc-link-lib=static=minsky_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

fn main() {
    configure_blas_lapack();
    configure_cuda_if_enabled();
}
