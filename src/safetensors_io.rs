//! Safe, Alignment-Agnostic `.safetensors` Reader, BF16 Roundtrip Quantizer, and Sharded Writer.
//!
//! Hardened against malformed headers, integer overflows, unaligned payloads, big-endian byte order,
//! and sharded `model.safetensors.index.json` path traversal. Supports `BF16`, `F16`, and `F32` on load,
//! and automatically shards outputs `> 4 GiB` into standard HuggingFace `model-00001-of-0000N.safetensors`
//! + `model.safetensors.index.json`.

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};

const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024; // 64 MiB safety cap against allocation DoS
const MAX_SHARD_BYTES: usize = 3_800_000_000; // ~3.8 GB per shard for standard HF/vLLM compatibility

#[cfg(unix)]
struct RawBacking {
    ptr: *const u8,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for RawBacking {}
#[cfg(unix)]
unsafe impl Sync for RawBacking {}

#[cfg(unix)]
impl RawBacking {
    fn open(path: &Path) -> Result<Self> {
        use std::os::unix::io::AsRawFd;
        let f = File::open(path).with_context(|| format!("opening {:?}", path))?;
        let len_u64 = f.metadata()?.len();
        let len = usize::try_from(len_u64).context("safetensors file exceeds usize")?;
        if len < 8 {
            bail!("safetensors file too small (< 8 bytes): {:?}", path);
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!("mmap failed on {:?}", path);
        }
        Ok(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for RawBacking {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

#[cfg(not(unix))]
struct RawBacking {
    buf: Vec<u8>,
}

#[cfg(not(unix))]
impl RawBacking {
    fn open(path: &Path) -> Result<Self> {
        let buf = std::fs::read(path).with_context(|| format!("reading {:?}", path))?;
        if buf.len() < 8 {
            bail!("safetensors file too small (< 8 bytes): {:?}", path);
        }
        Ok(Self { buf })
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct SafetensorsStore {
    shards: Vec<RawBacking>,
    pub tensors: HashMap<String, TensorMeta>,
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

fn validate_safe_relative_shard(base_dir: &Path, rel: &str) -> Result<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute() {
        bail!("unsafe absolute shard path '{}' in model.safetensors.index.json", rel);
    }
    for comp in p.components() {
        if matches!(comp, Component::ParentDir | Component::RootDir | Component::Prefix(_)) {
            bail!("unsafe path traversal '{}' in model.safetensors.index.json", rel);
        }
    }
    Ok(base_dir.join(p))
}

fn checked_numel(name: &str, shape: &[usize]) -> Result<usize> {
    let mut prod = 1usize;
    for &d in shape {
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| anyhow!("tensor shape overflow on '{}'", name))?;
    }
    Ok(prod)
}

fn elem_byte_width(dtype: &str) -> Result<usize> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        other => bail!("unsupported safetensors dtype '{}'", other),
    }
}

impl SafetensorsStore {
    pub fn open_dir_or_file(path: &Path) -> Result<Self> {
        let shard_paths: Vec<PathBuf> = if path.is_file() {
            vec![path.to_path_buf()]
        } else {
            let idx_p = path.join("model.safetensors.index.json");
            if idx_p.exists() {
                let idx: IndexJson = serde_json::from_slice(
                    &std::fs::read(&idx_p).with_context(|| format!("reading {:?}", idx_p))?,
                )?;
                let mut uniq: Vec<String> = idx.weight_map.into_values().collect();
                uniq.sort();
                uniq.dedup();
                let mut out = Vec::with_capacity(uniq.len());
                for s in uniq {
                    out.push(validate_safe_relative_shard(path, &s)?);
                }
                out
            } else {
                vec![path.join("model.safetensors")]
            }
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();

        for (s_idx, sp) in shard_paths.iter().enumerate() {
            let mm = RawBacking::open(sp)?;
            let bytes = mm.as_slice();
            let hdr_len = usize::try_from(u64::from_le_bytes(bytes[0..8].try_into()?))
                .context("safetensors header length exceeds usize")?;
            if hdr_len > MAX_HEADER_BYTES {
                bail!(
                    "safetensors header length {} exceeds safety cap {} in {:?}",
                    hdr_len,
                    MAX_HEADER_BYTES,
                    sp
                );
            }
            let hdr_end = 8usize
                .checked_add(hdr_len)
                .ok_or_else(|| anyhow!("header offset overflow in {:?}", sp))?;
            if hdr_end > bytes.len() {
                bail!(
                    "corrupt safetensors header in {:?}: hdr_end {} > file len {}",
                    sp,
                    hdr_end,
                    bytes.len()
                );
            }

            let hdr_val: HashMap<String, Value> = serde_json::from_slice(&bytes[8..hdr_end])?;
            for (k, v) in hdr_val {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = v["dtype"]
                    .as_str()
                    .ok_or_else(|| anyhow!("missing dtype on tensor '{}'", k))?
                    .to_string();
                let ew = elem_byte_width(&dtype)
                    .with_context(|| format!("on tensor '{}' in {:?}", k, sp))?;
                let shape_arr = v["shape"]
                    .as_array()
                    .ok_or_else(|| anyhow!("missing shape on tensor '{}'", k))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for x in shape_arr {
                    let dim_u64 = x
                        .as_u64()
                        .ok_or_else(|| anyhow!("invalid shape dimension on tensor '{}'", k))?;
                    shape.push(usize::try_from(dim_u64)?);
                }
                let numel = checked_numel(&k, &shape)?;
                let expected_bytes = numel
                    .checked_mul(ew)
                    .ok_or_else(|| anyhow!("byte size overflow on tensor '{}'", k))?;

                let offs = v["data_offsets"]
                    .as_array()
                    .ok_or_else(|| anyhow!("missing data_offsets on tensor '{}'", k))?;
                if offs.len() != 2 {
                    bail!("invalid data_offsets arity on tensor '{}'", k);
                }
                let rel0 = usize::try_from(
                    offs[0]
                        .as_u64()
                        .ok_or_else(|| anyhow!("invalid data_offsets[0] on '{}'", k))?,
                )?;
                let rel1 = usize::try_from(
                    offs[1]
                        .as_u64()
                        .ok_or_else(|| anyhow!("invalid data_offsets[1] on '{}'", k))?,
                )?;
                let o0 = hdr_end
                    .checked_add(rel0)
                    .ok_or_else(|| anyhow!("data_start overflow on '{}'", k))?;
                let o1 = hdr_end
                    .checked_add(rel1)
                    .ok_or_else(|| anyhow!("data_end overflow on '{}'", k))?;
                if o0 > o1 || o1 > bytes.len() || (o1 - o0) != expected_bytes {
                    bail!(
                        "invalid tensor slice [{}..{}] (len {}, expected {}) for '{}' in {:?}",
                        o0,
                        o1,
                        o1.saturating_sub(o0),
                        expected_bytes,
                        k,
                        sp
                    );
                }
                tensors.insert(
                    k,
                    TensorMeta {
                        shard_idx: s_idx,
                        dtype,
                        shape,
                        data_start: o0,
                        data_end: o1,
                    },
                );
            }
            shards.push(mm);
        }

        Ok(Self { shards, tensors })
    }

    pub fn load_bf16(&self, name: &str) -> Result<(Vec<usize>, Vec<bf16>)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor not found: {}", name))?;
        let raw = &self.shards[meta.shard_idx].as_slice()[meta.data_start..meta.data_end];
        let numel = checked_numel(name, &meta.shape)?;
        let out: Vec<bf16> = match meta.dtype.as_str() {
            "BF16" => {
                let mut buf = vec![bf16::ZERO; numel];
                #[cfg(target_endian = "little")]
                if numel > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            raw.as_ptr(),
                            buf.as_mut_ptr() as *mut u8,
                            numel * 2,
                        );
                    }
                }
                #[cfg(not(target_endian = "little"))]
                for (i, c) in raw.chunks_exact(2).enumerate() {
                    buf[i] = bf16::from_bits(u16::from_le_bytes([c[0], c[1]]));
                }
                buf
            }
            "F16" => raw
                .par_chunks_exact(2)
                .map(|c| bf16::from_f32(f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()))
                .collect(),
            "F32" => raw
                .par_chunks_exact(4)
                .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
            other => bail!("unsupported dtype '{}' on '{}'", other, name),
        };
        Ok((meta.shape.clone(), out))
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor not found: {}", name))?;
        let raw = &self.shards[meta.shard_idx].as_slice()[meta.data_start..meta.data_end];
        let numel = checked_numel(name, &meta.shape)?;
        let data = match meta.dtype.as_str() {
            "BF16" => {
                if numel >= 65536 {
                    raw.par_chunks_exact(2)
                        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect()
                } else {
                    raw.chunks_exact(2)
                        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect()
                }
            }
            "F16" => {
                if numel >= 65536 {
                    raw.par_chunks_exact(2)
                        .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect()
                } else {
                    raw.chunks_exact(2)
                        .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .collect()
                }
            }
            "F32" => {
                if numel >= 65536 {
                    raw.par_chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                } else {
                    raw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                }
            }
            other => bail!("unsupported safetensors dtype '{}' on '{}'", other, name),
        };
        Ok((meta.shape.clone(), data))
    }

    pub fn load_row_f32(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor not found: {}", name))?;
        if meta.shape.is_empty() {
            bail!("scalar tensor '{}' has no rows", name);
        }
        let rows = meta.shape[0];
        if row >= rows {
            bail!("row index {} out of bounds for '{}' (rows={})", row, name, rows);
        }
        let cols: usize = meta.shape[1..].iter().product();
        let ew = elem_byte_width(&meta.dtype)?;
        let row_bytes = cols * ew;
        let start = row * row_bytes;
        let raw = &self.shards[meta.shard_idx].as_slice()[meta.data_start..meta.data_end];
        let slice = &raw[start..start + row_bytes];
        match meta.dtype.as_str() {
            "BF16" => Ok(slice
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()),
            "F16" => Ok(slice
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect()),
            "F32" => Ok(slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            other => bail!("unsupported dtype '{}'", other),
        }
    }
}

/// Round an `f32` weight buffer in-place to exact IEEE-754 `bf16` and back to `f32`.
/// Used during Quantization-in-the-Loop linking so in-memory `f32` inference matches saved `.safetensors` bit-for-bit!
pub fn quantize_bf16_roundtrip_inplace(buf: &mut [f32]) {
    if buf.len() >= 65536 {
        crate::linalg::ensure_runtime_thread_pool();
        buf.par_iter_mut()
            .for_each(|v| *v = bf16::from_f32(*v).to_f32());
    } else {
        for v in buf.iter_mut() {
            *v = bf16::from_f32(*v).to_f32();
        }
    }
}

/// Stream-write a single BF16 `.safetensors` file directly from borrowed `&[f32]` slices
/// without allocating a second multi-GB copy of all weights in RAM!
pub fn write_safetensors_bf16_refs(
    path: &Path,
    items: &[(&str, Vec<usize>, &[f32])],
) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    let mut offset: usize = 0;
    for (name, shape, vals) in items {
        let numel = checked_numel(name, shape)?;
        if vals.len() != numel {
            bail!(
                "write_safetensors_bf16_refs length mismatch on '{}': {} != {}",
                name,
                vals.len(),
                numel
            );
        }
        let byte_len = numel
            .checked_mul(2)
            .ok_or_else(|| anyhow!("byte offset overflow on '{}'", name))?;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| anyhow!("shard byte offset overflow on '{}'", name))?;
        header_map.insert(
            (*name).to_string(),
            json!({
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, File::create(path)?);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_bytes)?;

    // Convert & stream in bounded 4M-element (8 MiB) chunks -> < 16 MB peak temporary RAM!
    let mut chunk_bytes = Vec::<u8>::with_capacity(8 * 1024 * 1024);
    for (_, _, vals) in items {
        for ch in vals.chunks(4 * 1024 * 1024) {
            chunk_bytes.clear();
            chunk_bytes.reserve(ch.len() * 2);
            for &v in ch {
                chunk_bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            w.write_all(&chunk_bytes)?;
        }
    }
    w.flush()?;
    Ok(())
}

pub fn write_safetensors_bf16(path: &Path, items: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let refs: Vec<(&str, Vec<usize>, &[f32])> = items
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.clone(), v.as_slice()))
        .collect();
    write_safetensors_bf16_refs(path, &refs)
}

/// Save a model tensor list into `out_dir`:
/// - Single `model.safetensors` if total BF16 size `<= MAX_SHARD_BYTES` (~3.8 GB),
/// - Standard HuggingFace sharded `model-00001-of-0000N.safetensors` + `model.safetensors.index.json` if larger!
pub fn write_hf_checkpoint_safetensors_bf16(
    out_dir: &Path,
    items: &[(&str, Vec<usize>, &[f32])],
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let total_bytes: usize = items.iter().map(|(_, _, v)| v.len() * 2).sum();

    // Remove stale single/sharded files in `out_dir` so reloads never mix old & new layouts
    let single_p = out_dir.join("model.safetensors");
    let index_p = out_dir.join("model.safetensors.index.json");

    if total_bytes <= MAX_SHARD_BYTES {
        if index_p.exists() {
            let _ = std::fs::remove_file(&index_p);
        }
        return write_safetensors_bf16_refs(&single_p, items);
    }

    if single_p.exists() {
        let _ = std::fs::remove_file(&single_p);
    }

    // Partition tensors into shards of `<= MAX_SHARD_BYTES`
    let mut shards: Vec<Vec<(&str, Vec<usize>, &[f32])>> = Vec::new();
    let mut cur_shard: Vec<(&str, Vec<usize>, &[f32])> = Vec::new();
    let mut cur_bytes = 0usize;

    for item in items {
        let b = item.2.len() * 2;
        if !cur_shard.is_empty() && cur_bytes + b > MAX_SHARD_BYTES {
            shards.push(cur_shard);
            cur_shard = Vec::new();
            cur_bytes = 0;
        }
        cur_shard.push((item.0, item.1.clone(), item.2));
        cur_bytes += b;
    }
    if !cur_shard.is_empty() {
        shards.push(cur_shard);
    }

    let n_shards = shards.len();
    let mut weight_map = serde_json::Map::new();
    for (si, sh_items) in shards.iter().enumerate() {
        let fname = format!("model-{:05}-of-{:05}.safetensors", si + 1, n_shards);
        write_safetensors_bf16_refs(&out_dir.join(&fname), sh_items)?;
        for (tname, _, _) in sh_items {
            weight_map.insert((*tname).to_string(), Value::String(fname.clone()));
        }
    }

    let idx_json = json!({
        "metadata": {
            "total_size": total_bytes,
        },
        "weight_map": Value::Object(weight_map),
    });
    std::fs::write(&index_p, serde_json::to_vec_pretty(&idx_json)?)?;
    Ok(())
}
