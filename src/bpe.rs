//! Pure-Rust NFC + GPT-4/Qwen3 ByteLevel BPE Tokenizer (`vocab.json` + `merges.txt` + `tokenizer.json`)
//! with exact special-token (`added_tokens`) splitting and word/token-boundary-aware span resolution.

use anyhow::{anyhow, bail, Context, Result};
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

const QWEN3_SPLIT_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).expect("valid GPT-2 byte-to-unicode codepoint");
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

#[derive(Deserialize)]
struct AddedTok {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct TokJsonHeader {
    #[serde(default)]
    added_tokens: Vec<AddedTok>,
}

pub struct Qwen3Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_tok: HashMap<u32, String>,
    added_token_ids: HashSet<u32>,
    /// Added/special tokens sorted longest-first for greedy exact matching prior to regex splitting.
    added_tokens_sorted: Vec<(String, u32)>,
    ranks: HashMap<(String, String), usize>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    regex: Regex,
}

impl Qwen3Tokenizer {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let vocab_bytes =
            std::fs::read(model_dir.join("vocab.json")).context("reading vocab.json")?;
        let mut vocab: HashMap<String, u32> = serde_json::from_slice(&vocab_bytes)?;
        let mut added_token_ids: HashSet<u32> = HashSet::new();
        let mut added_tokens_sorted: Vec<(String, u32)> = Vec::new();

        let tok_json_p = model_dir.join("tokenizer.json");
        if tok_json_p.exists() {
            if let Ok(hdr) =
                serde_json::from_slice::<TokJsonHeader>(&std::fs::read(&tok_json_p)?)
            {
                for at in hdr.added_tokens {
                    if !at.content.is_empty() {
                        added_token_ids.insert(at.id);
                        vocab.insert(at.content.clone(), at.id);
                        added_tokens_sorted.push((at.content, at.id));
                    }
                }
            }
        }
        added_tokens_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut id_to_tok = HashMap::with_capacity(vocab.len());
        for (k, &v) in &vocab {
            id_to_tok.insert(v, k.clone());
        }

        let merges_txt =
            std::fs::read_to_string(model_dir.join("merges.txt")).context("reading merges.txt")?;
        let mut ranks = HashMap::new();
        for (idx, line) in merges_txt.lines().enumerate() {
            if line.starts_with("#version") || line.trim().is_empty() {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                ranks.insert((a.to_string(), b.to_string()), idx);
            }
        }

        let (b2u, u2b) = build_byte_unicode_tables();
        let regex = Regex::new(QWEN3_SPLIT_REGEX)?;
        Ok(Self {
            vocab,
            id_to_tok,
            added_token_ids,
            added_tokens_sorted,
            ranks,
            b2u,
            u2b,
            regex,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn bpe_piece(&self, piece_bytes: &[u8], base_byte_off: usize) -> Vec<(u32, (usize, usize))> {
        if piece_bytes.is_empty() {
            return Vec::new();
        }
        let mut parts: Vec<(String, usize, usize)> = piece_bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                (
                    self.b2u[b as usize].to_string(),
                    base_byte_off + i,
                    base_byte_off + i + 1,
                )
            })
            .collect();

        while parts.len() > 1 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..(parts.len() - 1) {
                let key = (parts[i].0.clone(), parts[i + 1].0.clone());
                if let Some(&r) = self.ranks.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let mut merged = Vec::with_capacity(parts.len());
            let first = parts[best_idx].0.clone();
            let second = parts[best_idx + 1].0.clone();
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i].0 == first && parts[i + 1].0 == second {
                    let s = format!("{}{}", parts[i].0, parts[i + 1].0);
                    merged.push((s, parts[i].1, parts[i + 1].2));
                    i += 2;
                } else {
                    merged.push(parts[i].clone());
                    i += 1;
                }
            }
            parts = merged;
        }

        parts
            .into_iter()
            .filter_map(|(tok_s, lo, hi)| self.vocab.get(&tok_s).map(|&id| (id, (lo, hi))))
            .collect()
    }

    fn encode_plain_segment(
        &self,
        segment: &str,
        base_off: usize,
        ids: &mut Vec<u32>,
        spans: &mut Vec<(usize, usize)>,
    ) {
        let mut start = 0;
        while start < segment.len() {
            match self.regex.find_from_pos(segment, start) {
                Ok(Some(m)) => {
                    let piece = &segment.as_bytes()[m.start()..m.end()];
                    for (tid, (lo, hi)) in self.bpe_piece(piece, base_off + m.start()) {
                        ids.push(tid);
                        spans.push((lo, hi));
                    }
                    start = if m.end() > m.start() {
                        m.end()
                    } else {
                        m.start() + 1
                    };
                }
                _ => break,
            }
        }
    }

    /// Encode text into `(token_ids, byte_offset_spans)` under NFC normalization,
    /// matching `added_tokens` (e.g. `<|im_start|>`, `<|endoftext|>`) atomically before regex BPE.
    pub fn encode_with_spans(&self, text: &str) -> (Vec<u32>, Vec<(usize, usize)>) {
        let norm: String = text.nfc().collect();
        let mut ids = Vec::new();
        let mut spans = Vec::new();

        if self.added_tokens_sorted.is_empty() {
            self.encode_plain_segment(&norm, 0, &mut ids, &mut spans);
            return (ids, spans);
        }

        let mut cursor = 0usize;
        while cursor < norm.len() {
            let rem = &norm[cursor..];
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (pat, tid) in &self.added_tokens_sorted {
                if let Some(rel_pos) = rem.find(pat.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            rel_pos < best_pos || (rel_pos == best_pos && pat.len() > best_len)
                        }
                    };
                    if replace {
                        earliest = Some((rel_pos, pat.len(), *tid));
                        if rel_pos == 0 {
                            break; // Longest-first guarantees optimal match at `rel_pos == 0`
                        }
                    }
                }
            }

            if let Some((rel_pos, pat_len, tid)) = earliest {
                if rel_pos > 0 {
                    self.encode_plain_segment(
                        &rem[..rel_pos],
                        cursor,
                        &mut ids,
                        &mut spans,
                    );
                }
                let sp_lo = cursor + rel_pos;
                let sp_hi = sp_lo + pat_len;
                ids.push(tid);
                spans.push((sp_lo, sp_hi));
                cursor = sp_hi;
            } else {
                self.encode_plain_segment(rem, cursor, &mut ids, &mut spans);
                break;
            }
        }

        (ids, spans)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_spans(text).0
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok_s) = self.id_to_tok.get(&id) {
                if self.added_token_ids.contains(&id) {
                    bytes.extend_from_slice(tok_s.as_bytes());
                } else {
                    for ch in tok_s.chars() {
                        if let Some(&b) = self.u2b.get(&ch) {
                            bytes.push(b);
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Find all non-overlapping byte-range occurrences `(lo, hi)` of `sub` in `text` (under NFC),
    /// preferring word-boundary-aligned occurrences whenever `sub` begins/ends with an alphanumeric character
    /// (preventing `"he"` from matching inside `"the"`!).
    pub fn find_sub_byte_ranges(text: &str, sub: &str) -> Vec<(usize, usize)> {
        if sub.is_empty() {
            return Vec::new();
        }
        let norm_text: String = text.nfc().collect();
        let norm_sub: String = sub.nfc().collect();
        if norm_sub.is_empty() {
            return Vec::new();
        }

        let sub_first_alnum = norm_sub
            .chars()
            .next()
            .is_some_and(|c| c.is_alphanumeric());
        let sub_last_alnum = norm_sub
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric());

        let mut boundary_hits = Vec::new();
        let mut all_hits = Vec::new();
        let mut search_from = 0usize;
        while search_from <= norm_text.len() {
            let Some(rel) = norm_text[search_from..].find(&norm_sub) else {
                break;
            };
            let c_lo = search_from + rel;
            let c_hi = c_lo + norm_sub.len();
            all_hits.push((c_lo, c_hi));

            let left_ok = if sub_first_alnum && c_lo > 0 {
                !norm_text[..c_lo]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric())
            } else {
                true
            };
            let right_ok = if sub_last_alnum && c_hi < norm_text.len() {
                !norm_text[c_hi..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric())
            } else {
                true
            };
            if left_ok && right_ok {
                boundary_hits.push((c_lo, c_hi));
            }
            search_from = c_hi.max(c_lo + 1);
        }

        if !boundary_hits.is_empty() {
            boundary_hits
        } else {
            all_hits
        }
    }

    /// Return the last overlapping BPE token index for every match of `sub` in `text`.
    pub fn find_all_sub_last_toks(
        spans: &[(usize, usize)],
        text: &str,
        sub: &str,
    ) -> Vec<usize> {
        let ranges = Self::find_sub_byte_ranges(text, sub);
        let mut out = Vec::with_capacity(ranges.len());
        for (c_lo, c_hi) in ranges {
            if let Some(last_tok) = spans
                .iter()
                .enumerate()
                .filter(|(_, &(lo, hi))| hi > lo && lo.max(c_lo) < hi.min(c_hi))
                .map(|(i, _)| i)
                .next_back()
            {
                if out.last().copied() != Some(last_tok) {
                    out.push(last_tok);
                }
            }
        }
        out
    }

    /// Locate the last BPE token overlapping `sub` (selecting `occurrence` when specified).
    pub fn find_sub_last_tok_occ(
        spans: &[(usize, usize)],
        text: &str,
        sub: &str,
        occurrence: Option<usize>,
    ) -> Result<usize> {
        let hits = Self::find_all_sub_last_toks(spans, text, sub);
        if hits.is_empty() {
            bail!("span {:?} not found in {:?}", sub, text);
        }
        if let Some(occ) = occurrence {
            hits.get(occ).copied().ok_or_else(|| {
                anyhow!(
                    "span {:?} occurrence {} out of range (found {} matches in {:?})",
                    sub,
                    occ,
                    hits.len(),
                    text
                )
            })
        } else {
            Ok(hits[0])
        }
    }

    /// Locate the last token index overlapping the first boundary-aligned occurrence of `sub`.
    pub fn find_sub_last_tok(spans: &[(usize, usize)], text: &str, sub: &str) -> Option<usize> {
        Self::find_sub_last_tok_occ(spans, text, sub, None).ok()
    }
}
