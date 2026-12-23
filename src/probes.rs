//! Declarative Host-Guest FFI Calibration & Probe Manifest Schema (`src/probes.rs`).
//!
//! Keeps all domain-specific calibration texts, span tags, donor pairs, and cursor annotations
//! strictly OUTSIDE the Rust compiler in external JSON manifests referenced via `(defprobes "...")`,
//! and provides static offline & tokenized validation for `minskyc check` / `minskyc check-probes`.

use crate::ast::{ChartDecl, CheckedProgram, EnrichMode, LocalChartSource};
use crate::bpe::Qwen3Tokenizer;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeManifestFile {
    pub records: Vec<ProbeRecordSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeRecordSpec {
    pub text: String,
    /// True if this record represents general background text (used for `w_c1`, `OverlayScope` null-space weighting, and `N_off` X-ray checks).
    #[serde(default)]
    pub is_background: bool,
    /// Sample weight multiplier when fitting `w_c1` and negative probe rows (default `1.0`, e.g. `20.0` on background).
    #[serde(default = "default_one")]
    pub neg_weight: f32,
    /// Donor / contrastive-trait spans for `(enrich-lex "probe_name" ...)`.
    #[serde(default)]
    pub enrich_donors: Vec<EnrichDonorSpan>,
    /// Token-span positive/hard-negative annotations for `(read-local-chart ... "probe_name")`.
    #[serde(default)]
    pub span_labels: Vec<SpanProbeLabel>,
    /// Suffix cursor-window annotations for cursor-level `(read-local-chart ... "probe_name")` (e.g. last 4 digit positions).
    #[serde(default)]
    pub tail_labels: Vec<TailWindowLabel>,
}

fn default_one() -> f32 {
    1.0
}
fn default_pos_weight() -> f32 {
    24.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrichDonorSpan {
    /// Matches `EnrichLexDecl.probe_name`.
    pub probe: String,
    /// Substring in `record.text` whose last overlapping BPE token carries the donor representation.
    pub span: String,
    /// Donor key string matching `EnrichLexDecl` donor or contrast pole name.
    pub tag: String,
    /// Optional 0-based match index when `span` appears multiple times in `record.text`.
    #[serde(default)]
    pub occurrence: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanProbeLabel {
    /// Matches `LocalChartSource::FromProbe(probe)`.
    pub probe: String,
    /// Substring in `record.text` whose last overlapping BPE token is annotated.
    pub span: String,
    /// `Some(pole_name)` for a positive pole example, or `None` for a weighted hard-negative token (e.g. distractor entity!).
    #[serde(default)]
    pub pole: Option<String>,
    #[serde(default = "default_pos_weight")]
    pub weight: f32,
    /// Optional 0-based match index when `span` appears multiple times in `record.text`.
    #[serde(default)]
    pub occurrence: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TailWindowLabel {
    /// Matches `LocalChartSource::FromProbe(probe)`.
    pub probe: String,
    /// Number of trailing tokens `K` (`seq_len - K .. seq_len`) covered by this window.
    pub tail_len: usize,
    /// Either a constant pole across all `tail_len` positions, or one pole per offset `0..tail_len`.
    pub poles: Vec<String>,
    #[serde(default = "default_pos_weight")]
    pub weight: f32,
}

#[derive(Debug, Clone)]
pub struct TokenizedProbeRecord {
    pub spec: ProbeRecordSpec,
    pub ids: Vec<u32>,
    pub spans: Vec<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub struct ProbeValidationSummary {
    pub total_records: usize,
    pub background_records: usize,
    pub probe_pos_counts: HashMap<String, usize>,
    pub warnings: Vec<String>,
}

pub fn load_probe_manifest(path: &Path) -> Result<ProbeManifestFile> {
    let raw = std::fs::read(path).with_context(|| format!("reading probe manifest {:?}", path))?;
    let mf: ProbeManifestFile =
        serde_json::from_slice(&raw).with_context(|| format!("parsing {:?}", path))?;
    if mf.records.is_empty() {
        bail!("probe manifest {:?} contains 0 records", path);
    }
    Ok(mf)
}

pub fn load_and_tokenize_probes(
    path: &Path,
    tok: &Qwen3Tokenizer,
) -> Result<Vec<TokenizedProbeRecord>> {
    let mf = load_probe_manifest(path)?;
    let mut out = Vec::with_capacity(mf.records.len());
    for (ri, spec) in mf.records.into_iter().enumerate() {
        let (ids, spans) = tok.encode_with_spans(&spec.text);
        if ids.is_empty() {
            bail!("probe manifest {:?} record #{} encoded to 0 BPE tokens", path, ri);
        }
        out.push(TokenizedProbeRecord { spec, ids, spans });
    }
    Ok(out)
}

/// Statically validate `(defprobes "...")` against all `(read-local-chart ...)` and `(enrich-lex ...)`
/// declarations in `prog`. When `tok_opt` is `Some(tok)`, also checks exact BPE token-span alignment.
pub fn validate_probes_manifest(
    prog: &CheckedProgram,
    probes_path: &Path,
    tok_opt: Option<&Qwen3Tokenizer>,
) -> Result<ProbeValidationSummary> {
    let mf = load_probe_manifest(probes_path)?;
    let chart_map: HashMap<&str, &ChartDecl> =
        prog.charts.iter().map(|c| (c.name.as_str(), c)).collect();

    // Map `probe_id -> &ChartDecl` for all `FromProbe` `read-local-chart` declarations
    let mut rlc_probes: HashMap<String, &ChartDecl> = HashMap::new();
    for rlc in &prog.read_local_charts {
        if let LocalChartSource::FromProbe(pid) = &rlc.source {
            let cd = chart_map
                .get(rlc.chart_name.as_str())
                .copied()
                .ok_or_else(|| anyhow!("unknown chart '{}' in read-local-chart", rlc.chart_name))?;
            if let Some(prev_cd) = rlc_probes.insert(pid.clone(), cd) {
                if prev_cd.name != cd.name {
                    bail!(
                        "{} ProbeSchemaConflict: probe '{}' used with conflicting charts '{}' vs '{}'",
                        rlc.span,
                        pid,
                        prev_cd.name,
                        cd.name
                    );
                }
            }
        }
    }

    let mut probe_pos_counts: HashMap<String, usize> = HashMap::new();
    let mut enrich_tags_seen: HashMap<String, HashSet<String>> = HashMap::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut bg_cnt = 0usize;

    for (ri, rec) in mf.records.iter().enumerate() {
        if rec.text.trim().is_empty() {
            bail!("probe manifest {:?} record #{} has empty text", probes_path, ri);
        }
        if rec.is_background {
            bg_cnt += 1;
        }
        let tok_pair = tok_opt.map(|t| t.encode_with_spans(&rec.text));

        for ed in &rec.enrich_donors {
            let hits = Qwen3Tokenizer::find_sub_byte_ranges(&rec.text, &ed.span);
            if hits.is_empty() {
                bail!(
                    "ProbeSpanNotFound in {:?} record #{}: enrich_donor '{}' span {:?} not found in {:?}",
                    probes_path,
                    ri,
                    ed.probe,
                    ed.span,
                    rec.text
                );
            }
            if let Some(occ) = ed.occurrence {
                if occ >= hits.len() {
                    bail!(
                        "ProbeSpanOccurrenceOutOfBounds in {:?} record #{}: span {:?} occurrence {} >= {} matches",
                        probes_path,
                        ri,
                        ed.span,
                        occ,
                        hits.len()
                    );
                }
            } else if hits.len() > 1 {
                warnings.push(format!(
                    "record #{}: enrich_donor '{}' span {:?} matches {} times without `occurrence` (defaulting to 0)",
                    ri,
                    ed.probe,
                    ed.span,
                    hits.len()
                ));
            }
            if let Some((_, ref spans)) = tok_pair {
                Qwen3Tokenizer::find_sub_last_tok_occ(spans, &rec.text, &ed.span, ed.occurrence)?;
            }
            enrich_tags_seen
                .entry(ed.probe.clone())
                .or_default()
                .insert(ed.tag.clone());
        }

        for sl in &rec.span_labels {
            let hits = Qwen3Tokenizer::find_sub_byte_ranges(&rec.text, &sl.span);
            if hits.is_empty() {
                bail!(
                    "ProbeSpanNotFound in {:?} record #{}: probe '{}' span {:?} not found in {:?}",
                    probes_path,
                    ri,
                    sl.probe,
                    sl.span,
                    rec.text
                );
            }
            if let Some(occ) = sl.occurrence {
                if occ >= hits.len() {
                    bail!(
                        "ProbeSpanOccurrenceOutOfBounds in {:?} record #{}: probe '{}' span {:?} occurrence {} >= {} matches",
                        probes_path,
                        ri,
                        sl.probe,
                        sl.span,
                        occ,
                        hits.len()
                    );
                }
            } else if hits.len() > 1 {
                warnings.push(format!(
                    "record #{}: probe '{}' span {:?} matches {} times without `occurrence` (defaulting to 0)",
                    ri,
                    sl.probe,
                    sl.span,
                    hits.len()
                ));
            }
            if let Some((_, ref spans)) = tok_pair {
                Qwen3Tokenizer::find_sub_last_tok_occ(spans, &rec.text, &sl.span, sl.occurrence)?;
            }
            if let Some(&cd) = rlc_probes.get(&sl.probe) {
                if let Some(ref p_nm) = sl.pole {
                    if !cd.poles().contains(p_nm) {
                        bail!(
                            "ProbeUnknownPole in {:?} record #{}: probe '{}' references pole '{}' not in chart '{}'",
                            probes_path,
                            ri,
                            sl.probe,
                            p_nm,
                            cd.name
                        );
                    }
                    *probe_pos_counts.entry(sl.probe.clone()).or_insert(0) += 1;
                }
            }
        }

        for tw in &rec.tail_labels {
            if tw.tail_len == 0 {
                bail!(
                    "ProbeInvalidTailWindow in {:?} record #{}: probe '{}' has tail_len == 0",
                    probes_path,
                    ri,
                    tw.probe
                );
            }
            if tw.poles.len() != 1 && tw.poles.len() != tw.tail_len {
                bail!(
                    "ProbeInvalidTailWindow in {:?} record #{}: probe '{}' tail_len={} requires 1 or {} poles, found {}",
                    probes_path,
                    ri,
                    tw.probe,
                    tw.tail_len,
                    tw.tail_len,
                    tw.poles.len()
                );
            }
            if let Some((ref ids, _)) = tok_pair {
                if ids.len() < tw.tail_len {
                    bail!(
                        "ProbeTailTooShort in {:?} record #{}: text {:?} has {} BPE tokens < tail_len {}",
                        probes_path,
                        ri,
                        rec.text,
                        ids.len(),
                        tw.tail_len
                    );
                }
            }
            if let Some(&cd) = rlc_probes.get(&tw.probe) {
                for p_nm in &tw.poles {
                    if !cd.poles().contains(p_nm) {
                        bail!(
                            "ProbeUnknownPole in {:?} record #{}: tail_label '{}' references pole '{}' not in chart '{}'",
                            probes_path,
                            ri,
                            tw.probe,
                            p_nm,
                            cd.name
                        );
                    }
                }
                *probe_pos_counts.entry(tw.probe.clone()).or_insert(0) += tw.tail_len;
            }
        }
    }

    // Verify every `read-local-chart` probe has >= 1 positive training example
    for rlc in &prog.read_local_charts {
        if let LocalChartSource::FromProbe(pid) = &rlc.source {
            let cnt = probe_pos_counts.get(pid).copied().unwrap_or(0);
            if cnt == 0 {
                bail!(
                    "{} MissingProbeExamples: read-local-chart '{}' references probe '{}' with 0 positive labels in {:?}",
                    rlc.span,
                    rlc.dest_slot,
                    pid,
                    probes_path
                );
            }
        }
    }

    // Verify every `enrich-lex` declaration has all donor tags and target lexical items covered
    for el in &prog.enrich_lex {
        let seen = enrich_tags_seen.get(&el.probe_name);
        match &el.mode {
            EnrichMode::EntityDonor => {
                for (lex, donor) in &el.bindings {
                    if !seen.is_some_and(|s| s.contains(donor)) {
                        bail!(
                            "{} MissingEnrichDonorTag: enrich-lex '{}' missing donor tag '{}' in {:?}",
                            el.span,
                            el.probe_name,
                            donor,
                            probes_path
                        );
                    }
                    if !seen.is_some_and(|s| s.contains(lex)) {
                        bail!(
                            "{} MissingEnrichDonorTag: enrich-lex '{}' missing target tag '{}' in {:?}",
                            el.span,
                            el.probe_name,
                            lex,
                            probes_path
                        );
                    }
                }
            }
            EnrichMode::ContrastiveTrait {
                pos_pole, neg_pole, ..
            } => {
                for req_tag in [pos_pole, neg_pole] {
                    if !seen.is_some_and(|s| s.contains(req_tag)) {
                        bail!(
                            "{} MissingContrastiveTag: enrich-lex '{}' missing contrast tag '{}' in {:?}",
                            el.span,
                            el.probe_name,
                            req_tag,
                            probes_path
                        );
                    }
                }
            }
        }
        for (lex, _) in &el.bindings {
            let any_hit = mf
                .records
                .iter()
                .any(|r| !Qwen3Tokenizer::find_sub_byte_ranges(&r.text, lex).is_empty());
            if !any_hit {
                bail!(
                    "{} MissingEnrichTargetText: enrich-lex '{}' target {:?} never appears in {:?}",
                    el.span,
                    el.probe_name,
                    lex,
                    probes_path
                );
            }
        }
    }

    // Causal-Prefix Label Determinism Contract (when BPE tokenizer `tok_opt` is provided):
    // Under causal masking, identical BPE prefixes `ids[0..=t]` produce bit-for-bit identical
    // residual hidden states `h[t]` at every layer — assigning conflicting labels (`Some(PoleA)` vs
    // `OUT` or `Some(PoleB)`) to identical causal prefixes is physically impossible!
    if let Some(tok) = tok_opt {
        let tokenized: Vec<(Vec<u32>, Vec<(usize, usize)>)> = mf
            .records
            .iter()
            .map(|r| tok.encode_with_spans(&r.text))
            .collect();

        for pid in rlc_probes.keys() {
            // Map `prefix_ids -> (record_idx, Option<String>)` where `Some(pole)` is positive and `None` is active `OUT`
            let mut prefix_labels: HashMap<Vec<u32>, (usize, Option<String>)> = HashMap::new();

            for (ri, rec) in mf.records.iter().enumerate() {
                let (ref ids, ref spans) = tokenized[ri];
                // Determine per-position label for `pid` in record `ri`:
                // `Some(Some(pole))` = positive pole, `Some(None)` = active `OUT`, `None` = masked/ignored (`weight == 0`)
                let mut pos_state: Vec<Option<Option<String>>> = if rec.neg_weight > 0.0 {
                    vec![Some(None); ids.len()]
                } else {
                    vec![None; ids.len()]
                };

                for sl in &rec.span_labels {
                    if &sl.probe == pid {
                        let pos = Qwen3Tokenizer::find_sub_last_tok_occ(
                            spans,
                            &rec.text,
                            &sl.span,
                            sl.occurrence,
                        )?;
                        pos_state[pos] = sl.pole.as_ref().map(|p| Some(p.clone()));
                    }
                }
                for tw in &rec.tail_labels {
                    if &tw.probe == pid {
                        let start = ids.len() - tw.tail_len;
                        for k in 0..tw.tail_len {
                            let pole_nm = if tw.poles.len() == 1 {
                                &tw.poles[0]
                            } else {
                                &tw.poles[k]
                            };
                            pos_state[start + k] = Some(Some(pole_nm.clone()));
                        }
                    }
                }

                for (t, st_opt) in pos_state.into_iter().enumerate() {
                    let Some(lbl) = st_opt else {
                        continue;
                    };
                    let prefix = ids[0..=t].to_vec();
                    if let Some((prev_ri, prev_lbl)) = prefix_labels.get(&prefix) {
                        if prev_lbl != &lbl {
                            fn fmt_l(o: &Option<String>) -> &str {
                                o.as_deref().unwrap_or("OUT (unlabeled with neg_weight > 0)")
                            }
                            bail!(
                                "CausalPrefixLabelConflictError on probe '{}' at BPE prefix {:?}: record #{} ({:?}) assigns '{}' while record #{} ({:?}) assigns '{}'!",
                                pid,
                                tok.decode(&prefix),
                                prev_ri,
                                mf.records[*prev_ri].text,
                                fmt_l(prev_lbl),
                                ri,
                                rec.text,
                                fmt_l(&lbl)
                            );
                        }
                    } else {
                        prefix_labels.insert(prefix, (ri, lbl));
                    }
                }
            }
        }
    }

    Ok(ProbeValidationSummary {
        total_records: mf.records.len(),
        background_records: bg_cnt,
        probe_pos_counts,
        warnings,
    })
}
