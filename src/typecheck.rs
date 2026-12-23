//! Fuzzy / Dependent Geometric Typechecker, Slot Typestate & Hazard Verifier,
//! Tagged-Union Subspace Register Allocator, Physical `:in-span` Superposition Checker,
//! Offline Probe Manifest Validator, and Static Margin / Spline Contract Verifier.
//!
//! Enforces at compile time (with zero `.unwrap()` panics on malformed inputs):
//!   1. Metric Polytope Gram Matrix Positive Semi-Definiteness (`dsyev_` $\lambda_{\min} \ge -10^{-4}$)
//!      + Realized Codebook Coherence Verification (`realized_cos <= 0.92`) across `Polytope`, `Cycle`, & `EnumJL`.
//!   2. Reynolds Parametricity on `defsymbol` ($\forall a$: forbidden in static tables, local chart probes, & unembeds)
//!      + Continuous `defscalar` Range & Operator Type Safety.
//!   3. Execution-Order Slot Typestate, Parallel Sub-Layer Read-After-Write Hazard Rejection,
//!      Disjoint `deftable` / `match` Arm Verification, & Dependent Fiber (`:when (pole= P Pole)`) Soundness.
//!   4. Physical `:in-span` External `.safetensors` Shape & Principal-Angle Superposition Verification.
//!   5. Contract-Solved Piecewise-Linear SwiGLU `spline` Sharpness $\beta(\varepsilon_{\max})$ & Uniform Error Verification.
//!   6. FFI Phase Invariants, Offline `(defprobes ...)` Schema/Span Validation, & Post-`attend` CMOS Regeneration.

use crate::ast::*;
use crate::codebook::ChartCodebook;
use crate::linalg::{qr_orthonormalize, sgemm_rm, sym_eigh_f64};
use crate::probes::validate_probes_manifest;
use crate::safetensors_io::SafetensorsStore;
use crate::sexpr::{SExpr, Span};
use anyhow::{anyhow, bail, Result};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct ExternalTableRowJson {
    key: Vec<Option<String>>,
    val: Option<String>,
}

#[derive(Deserialize)]
struct ExternalBilinearSliceJson {
    sel: String,
    map: Vec<(String, String)>,
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let mut dp: Vec<usize> = (0..=bc.len()).collect();
    for (i, &ca) in ac.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let tmp = dp[j + 1];
            dp[j + 1] = if ca == cb {
                prev
            } else {
                1 + prev.min(tmp).min(dp[j])
            };
            prev = tmp;
        }
    }
    dp[bc.len()]
}

fn did_you_mean<'a, I>(target: &str, candidates: I) -> String
where
    I: IntoIterator<Item = &'a str>,
{
    let max_d = (target.len() / 2).clamp(1, 3);
    let mut best: Option<(&str, usize)> = None;
    for c in candidates {
        let d = edit_distance(target, c);
        if d <= max_d && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((c, d));
        }
    }
    if let Some((hit, _)) = best {
        format!(" (did you mean '{}'?)", hit)
    } else {
        String::new()
    }
}

fn parse_checked_kvs<'a>(
    kvs: &'a [SExpr],
    allowed: &[&str],
    ctx_name: &str,
    ctx_sp: &Span,
) -> Result<HashMap<&'a str, &'a SExpr>> {
    if kvs.len() % 2 != 0 {
        let sp = kvs.last().map(|x| &x.span).unwrap_or(ctx_sp);
        bail!(
            "{} odd number of keyword/value elements in {}",
            sp,
            ctx_name
        );
    }
    let mut map: HashMap<&'a str, &'a SExpr> = HashMap::new();
    let mut i = 0;
    while i + 1 < kvs.len() {
        let kw = kvs[i].as_kw().ok_or_else(|| {
            anyhow!(
                "{} expected :keyword in {}, found '{}'",
                kvs[i].span,
                ctx_name,
                kvs[i].pretty(0)
            )
        })?;
        if !allowed.contains(&kw) {
            let hint = did_you_mean(kw, allowed.iter().copied());
            bail!(
                "{} unknown option ':{}' in {}{}",
                kvs[i].span,
                kw,
                ctx_name,
                hint
            );
        }
        if map.insert(kw, &kvs[i + 1]).is_some() {
            bail!("{} duplicate option ':{}' in {}", kvs[i].span, kw, ctx_name);
        }
        i += 2;
    }
    Ok(map)
}

#[derive(Clone, Copy)]
enum RawLayerTag {
    Sequential(usize),
    AtHostLayer(usize),
}

pub fn check_program(forms: &[SExpr], source_dir: &Path) -> Result<CheckedProgram> {
    let mut mod_name: Option<String> = None;
    let mut mod_mode: Option<ModuleMode> = None;
    let mut mod_span: Option<Span> = None;
    let mut atlases: Vec<AtlasDecl> = Vec::new();
    let mut atlas_map: HashMap<String, PathBuf> = HashMap::new();
    let mut probes_path: Option<(PathBuf, Span)> = None;

    let mut raw_charts: Vec<(&str, &[SExpr], &Span)> = Vec::new();
    let mut raw_schemas: Vec<&[SExpr]> = Vec::new();
    let mut raw_tables: Vec<(&str, &[SExpr], &Span)> = Vec::new();
    let mut raw_at_host: Vec<(&[SExpr], &Span)> = Vec::new();
    let mut raw_vocab: Option<(&[SExpr], &Span)> = None;
    let mut raw_unembeds: Vec<(&[SExpr], &Span)> = Vec::new();
    let mut raw_layers: Vec<(RawLayerTag, Vec<SExpr>, Span)> = Vec::new();

    // =========================================================================
    // Two-Pass Declaration Collection (Order-Independent Top-Level Forms)
    // =========================================================================
    for form in forms {
        let xs = form
            .as_list()
            .ok_or_else(|| anyhow!("{} top-level form must be a list", form.span))?;
        if xs.is_empty() {
            continue;
        }
        let head = xs[0]
            .as_sym()
            .ok_or_else(|| anyhow!("{} form head must be symbol", xs[0].span))?;

        match head {
            "defmodule" => {
                if mod_mode.is_some() {
                    bail!("{} duplicate module/graft header", form.span);
                }
                let (nm, st) = parse_defmodule(xs, &form.span)?;
                mod_name = Some(nm);
                mod_mode = Some(ModuleMode::Standalone(st));
                mod_span = Some(form.span.clone());
            }
            "defgraft" => {
                if mod_mode.is_some() {
                    bail!("{} duplicate module/graft header", form.span);
                }
                let (nm, gt) = parse_defgraft(xs, &form.span)?;
                mod_name = Some(nm);
                mod_mode = Some(ModuleMode::Graft(gt));
                mod_span = Some(form.span.clone());
            }
            "defatlas" => {
                if xs.len() != 3 {
                    bail!("{} (defatlas AtlasId \"path.safetensors\")", form.span);
                }
                let aid = xs[1]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} atlas id must be symbol", xs[1].span))?
                    .to_string();
                let rel = xs[2]
                    .as_str()
                    .ok_or_else(|| anyhow!("{} atlas path must be string", xs[2].span))?;
                let p = source_dir.join(rel);
                if atlas_map.insert(aid.clone(), p.clone()).is_some() {
                    bail!("{} duplicate atlas '{}'", form.span, aid);
                }
                atlases.push(AtlasDecl {
                    name: aid,
                    path: p,
                    span: form.span.clone(),
                });
            }
            "defprobes" => {
                if xs.len() != 2 {
                    bail!("{} (defprobes \"path/to/probes.json\")", form.span);
                }
                if probes_path.is_some() {
                    bail!("{} duplicate (defprobes ...)", form.span);
                }
                let rel = xs[1]
                    .as_str()
                    .ok_or_else(|| anyhow!("{} defprobes expects file path string", xs[1].span))?;
                probes_path = Some((source_dir.join(rel), form.span.clone()));
            }
            "defsimplex" | "defpolytope" | "defcycle" | "defscalar" | "defenum" | "defsymbol" => {
                raw_charts.push((head, xs, &form.span));
            }
            "defschema" => {
                raw_schemas.push(&xs[1..]);
            }
            "deftable" | "deftable-file" => {
                raw_tables.push((head, xs, &form.span));
            }
            "at-host-layer" => {
                raw_at_host.push((xs, &form.span));
            }
            "defvocab" => {
                if raw_vocab.is_some() {
                    bail!("{} duplicate (defvocab ...)", form.span);
                }
                raw_vocab = Some((xs, &form.span));
            }
            "defunembed" => {
                raw_unembeds.push((&xs[1..], &form.span));
            }
            "layer" => {
                if xs.len() < 2 {
                    bail!("{} (layer idx ...)", form.span);
                }
                let raw_i = xs[1]
                    .as_int()
                    .ok_or_else(|| anyhow!("{} layer index must be non-negative int", xs[1].span))?;
                if raw_i < 0 {
                    bail!("{} layer index cannot be negative ({})", xs[1].span, raw_i);
                }
                raw_layers.push((
                    RawLayerTag::Sequential(raw_i as usize),
                    xs[2..].to_vec(),
                    form.span.clone(),
                ));
            }
            "at-layer" => {
                if xs.len() < 2 {
                    bail!("{} (at-layer hostLayer ...)", form.span);
                }
                let raw_hl = xs[1]
                    .as_int()
                    .ok_or_else(|| anyhow!("{} host layer index must be non-negative int", xs[1].span))?;
                if raw_hl < 0 {
                    bail!("{} host layer index cannot be negative ({})", xs[1].span, raw_hl);
                }
                raw_layers.push((
                    RawLayerTag::AtHostLayer(raw_hl as usize),
                    xs[2..].to_vec(),
                    form.span.clone(),
                ));
            }
            other => {
                let top_forms = [
                    "defmodule",
                    "defgraft",
                    "defatlas",
                    "defprobes",
                    "defsimplex",
                    "defpolytope",
                    "defcycle",
                    "defscalar",
                    "defenum",
                    "defsymbol",
                    "defschema",
                    "defvocab",
                    "defunembed",
                    "deftable",
                    "deftable-file",
                    "at-host-layer",
                    "at-layer",
                    "layer",
                    "defmacro",
                    "defcircuit",
                    "include",
                ];
                let hint = did_you_mean(other, top_forms);
                bail!("{} unknown top-level Minsky form '{}'{}", form.span, other, hint);
            }
        }
    }

    let mut mode = mod_mode
        .ok_or_else(|| anyhow!("missing (defmodule ...) or (defgraft ...) header"))?;
    let name = mod_name.expect("mod_name set with mod_mode");
    let hdr_span = mod_span.expect("mod_span set with mod_mode");
    let is_graft = matches!(mode, ModuleMode::Graft(_));

    // Cross-mode form validation
    if is_graft {
        if let Some((_, sp)) = raw_vocab {
            bail!(
                "{} ModeMismatchError: (defvocab ...) is only valid in standalone (defmodule ...), not (defgraft ...)",
                sp
            );
        }
        if let Some((_, sp)) = raw_unembeds.first() {
            bail!(
                "{} ModeMismatchError: (defunembed ...) is only valid in standalone (defmodule ...); use (:export-host (:to-answer-fiber ...)) in (defgraft ...)",
                sp
            );
        }
        if probes_path.is_none() {
            bail!(
                "{} MissingProbesError: graft module '{}' requires `(defprobes \"path/to/probes.json\")`",
                hdr_span,
                name
            );
        }
    } else {
        if let Some((_, sp)) = &probes_path {
            bail!(
                "{} ModeMismatchError: (defprobes ...) is only valid in (defgraft ...), not standalone (defmodule ...)",
                sp
            );
        }
        if let Some((_, sp)) = raw_at_host.first() {
            bail!(
                "{} ModeMismatchError: (at-host-layer ...) is only valid in (defgraft ...), not standalone (defmodule ...)",
                sp
            );
        }
    }

    // Pass 1a: Charts
    let mut charts: Vec<ChartDecl> = Vec::new();
    let mut chart_map: HashMap<String, ChartDecl> = HashMap::new();
    for (head, xs, sp) in raw_charts {
        let cd = parse_and_verify_chart(head, xs, sp)?;
        if chart_map.contains_key(&cd.name) {
            bail!("{} duplicate chart '{}'", sp, cd.name);
        }
        chart_map.insert(cd.name.clone(), cd.clone());
        charts.push(cd);
    }

    // Pass 1b: Schema slots + `at-host-layer` (`enrich-lex` & `read-local-chart` FFI slots)
    let mut slots: Vec<SlotDecl> = Vec::new();
    let mut slot_map: HashMap<String, SlotDecl> = HashMap::new();
    for s_forms in raw_schemas {
        for s_form in s_forms {
            let sd = parse_slot_decl(s_form, &chart_map, &atlas_map)?;
            if slot_map.contains_key(&sd.name) {
                bail!("{} duplicate slot '{}'", sd.span, sd.name);
            }
            slot_map.insert(sd.name.clone(), sd.clone());
            slots.push(sd);
        }
    }

    let mut enrich_lex: Vec<EnrichLexDecl> = Vec::new();
    let mut read_local_charts: Vec<ReadLocalChartDecl> = Vec::new();
    for (xs, sp) in raw_at_host {
        parse_at_host_layer(
            xs,
            &chart_map,
            &atlas_map,
            &mut slots,
            &mut slot_map,
            &mut enrich_lex,
            &mut read_local_charts,
            sp,
        )?;
    }

    // Validate dependent fiber declarations
    for sd in &slots {
        if let Some(wf) = &sd.when_fiber {
            if wf.parent_slot == sd.name {
                bail!(
                    "{} dependent fiber on '{}' cannot depend on itself",
                    sd.span,
                    sd.name
                );
            }
            let p_sl = slot_map.get(&wf.parent_slot).ok_or_else(|| {
                let hint = did_you_mean(&wf.parent_slot, slot_map.keys().map(|s| s.as_str()));
                anyhow!(
                    "{} dependent fiber on '{}' references unknown parent slot '{}'{}",
                    sd.span,
                    sd.name,
                    wf.parent_slot,
                    hint
                )
            })?;
            let p_ch = &chart_map[&p_sl.chart_name];
            if !p_ch.poles().contains(&wf.parent_pole) {
                let hint = did_you_mean(&wf.parent_pole, p_ch.poles().iter().map(|s| s.as_str()));
                bail!(
                    "{} dependent fiber on '{}' references invalid pole '{}' of '{}'{}",
                    sd.span,
                    sd.name,
                    wf.parent_pole,
                    p_ch.name,
                    hint
                );
            }
        }
    }

    // Pass 1c: Associative Tables
    let mut tables: Vec<TableDecl> = Vec::new();
    let mut table_map: HashMap<String, usize> = HashMap::new();
    for (head, xs, sp) in raw_tables {
        let td = parse_and_verify_table(head, xs, &chart_map, source_dir, sp)?;
        if table_map.contains_key(&td.name) {
            bail!("{} duplicate table '{}'", sp, td.name);
        }
        table_map.insert(td.name.clone(), tables.len());
        tables.push(td);
    }

    // Pass 2a: `defvocab` & `defunembed` (Standalone)
    if !is_graft {
        if raw_vocab.is_none() {
            bail!(
                "{} MissingVocabError: standalone module '{}' requires `(defvocab ...)`",
                hdr_span,
                name
            );
        }
        if raw_unembeds.is_empty() {
            bail!(
                "{} MissingUnembedError: standalone module '{}' requires `(defunembed ...)`",
                hdr_span,
                name
            );
        }
    }
    let vocab = if let Some((xs, sp)) = raw_vocab {
        Some(parse_defvocab(xs, &chart_map, &slot_map, sp)?)
    } else {
        None
    };

    let mut unembeds: Vec<UnembedSpec> = Vec::new();
    for (u_forms, sp) in raw_unembeds {
        if u_forms.is_empty() {
            bail!("{} (defunembed ...) requires >= 1 unembed clause", sp);
        }
        for u_form in u_forms {
            unembeds.push(parse_unembed_spec(u_form, &chart_map, &slot_map)?);
        }
    }

    // Pass 2b: Normalize `(layer idx ...)` and `(at-layer hostLayer ...)`
    let mut seq_layers: Vec<(usize, Vec<SExpr>, Span)> = Vec::with_capacity(raw_layers.len());
    match &mut mode {
        ModuleMode::Standalone(st) => {
            for (tag, body, sp) in raw_layers {
                match tag {
                    RawLayerTag::Sequential(idx) => seq_layers.push((idx, body, sp)),
                    RawLayerTag::AtHostLayer(_) => bail!(
                        "{} ModeMismatchError: (at-layer ...) is only valid in (defgraft ...); use (layer idx ...) in (defmodule ...)",
                        sp
                    ),
                }
            }
            seq_layers.sort_by_key(|x| x.0);
            if seq_layers.len() != st.num_layers {
                bail!(
                    "{} module '{}' declared {} layers, expected :num-layers {}",
                    hdr_span,
                    name,
                    seq_layers.len(),
                    st.num_layers
                );
            }
        }
        ModuleMode::Graft(gt) => {
            let any_at_layer = raw_layers
                .iter()
                .any(|(t, _, _)| matches!(t, RawLayerTag::AtHostLayer(_)));
            let any_seq_layer = raw_layers
                .iter()
                .any(|(t, _, _)| matches!(t, RawLayerTag::Sequential(_)));
            if any_at_layer && any_seq_layer {
                bail!(
                    "{} cannot mix `(layer idx ...)` and `(at-layer hostLayer ...)` in the same defgraft module",
                    hdr_span
                );
            }
            if any_at_layer {
                let mut by_hl: Vec<(usize, Vec<SExpr>, Span)> = raw_layers
                    .into_iter()
                    .map(|(t, b, sp)| match t {
                        RawLayerTag::AtHostLayer(hl) => (hl, b, sp),
                        RawLayerTag::Sequential(_) => unreachable!(),
                    })
                    .collect();
                by_hl.sort_by_key(|x| x.0);
                for win in by_hl.windows(2) {
                    if win[0].0 == win[1].0 {
                        bail!("{} duplicate (at-layer {} ...)", win[1].2, win[1].0);
                    }
                }
                if gt.host_layers.is_empty() {
                    gt.host_layers = by_hl.iter().map(|x| x.0).collect();
                } else {
                    let declared_hls: Vec<usize> = by_hl.iter().map(|x| x.0).collect();
                    if declared_hls != gt.host_layers {
                        bail!(
                            "{} (at-layer ...) layers {:?} do not match :host-layers {:?}",
                            hdr_span,
                            declared_hls,
                            gt.host_layers
                        );
                    }
                }
                for (gi, (_, b, sp)) in by_hl.into_iter().enumerate() {
                    seq_layers.push((gi, b, sp));
                }
            } else {
                if gt.host_layers.is_empty() {
                    bail!(
                        "{} defgraft '{}' requires :host-layers (...) when using `(layer idx ...)`",
                        hdr_span,
                        name
                    );
                }
                for (tag, b, sp) in raw_layers {
                    if let RawLayerTag::Sequential(idx) = tag {
                        seq_layers.push((idx, b, sp));
                    }
                }
                seq_layers.sort_by_key(|x| x.0);
                if seq_layers.len() != gt.host_layers.len() {
                    bail!(
                        "{} graft module '{}' declared {} guest layers, expected {} (:host-layers {:?})",
                        hdr_span,
                        name,
                        seq_layers.len(),
                        gt.host_layers.len(),
                        gt.host_layers
                    );
                }
            }
        }
    }

    let head_dim_limit: Option<usize> = match &mode {
        ModuleMode::Standalone(st) => Some(st.head_dim),
        ModuleMode::Graft(_) => None,
    };

    let mut layers = Vec::with_capacity(seq_layers.len());
    for (expected_i, (idx, body, l_sp)) in seq_layers.into_iter().enumerate() {
        if idx != expected_i {
            bail!(
                "{} non-contiguous layer index {}, expected {}",
                l_sp,
                idx,
                expected_i
            );
        }
        let host_layer = match &mode {
            ModuleMode::Standalone(_) => None,
            ModuleMode::Graft(gt) => Some(gt.host_layers[idx]),
        };
        let ld = parse_and_check_layer(
            idx,
            host_layer,
            &body,
            is_graft,
            head_dim_limit,
            source_dir,
            &chart_map,
            &slot_map,
            &tables,
            &table_map,
            &l_sp,
        )?;
        layers.push(ld);
    }

    // Validate `:lock-on` / `:lock-any` / `:lock-poles` slot references
    for rlc in &read_local_charts {
        match &rlc.lock {
            ChartLockSpec::Unlocked => {}
            ChartLockSpec::LockOnSlot(s) => {
                if !slot_map.contains_key(s) {
                    let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                    bail!("{} :lock-on references unknown slot '{}'{}", rlc.span, s, hint);
                }
            }
            ChartLockSpec::LockAny(ss) => {
                for s in ss {
                    if !slot_map.contains_key(s) {
                        let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                        bail!("{} :lock-any references unknown slot '{}'{}", rlc.span, s, hint);
                    }
                }
            }
            ChartLockSpec::LockPerPole(pairs) => {
                let poles = chart_map[&rlc.chart_name].poles();
                for (p, s) in pairs {
                    if !poles.contains(p) {
                        let hint = did_you_mean(p, poles.iter().map(|k| k.as_str()));
                        bail!(
                            "{} :lock-poles unknown pole '{}' for '{}'{}",
                            rlc.span,
                            p,
                            rlc.chart_name,
                            hint
                        );
                    }
                    if !slot_map.contains_key(s) {
                        let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                        bail!(
                            "{} :lock-poles references unknown slot '{}'{}",
                            rlc.span,
                            s,
                            hint
                        );
                    }
                }
            }
        }
    }

    // =========================================================================
    // Static Execution-Order Typestate, Parallel Hazard, & Dependent-Fiber Pass
    // =========================================================================
    verify_execution_order_typestate_and_fibers(
        &mode,
        &chart_map,
        &slot_map,
        vocab.as_ref(),
        &unembeds,
        &read_local_charts,
        &layers,
    )?;

    // Static Topological FFI Phase & Clock-Scope Verification (`defgraft`)
    if let ModuleMode::Graft(ref gt) = mode {
        let first_attn_hl = layers
            .iter()
            .filter(|ld| !ld.attn.is_empty())
            .filter_map(|ld| ld.host_layer)
            .min();
        let last_attn_hl = layers
            .iter()
            .filter(|ld| !ld.attn.is_empty())
            .filter_map(|ld| ld.host_layer)
            .max();
        let last_enrich_hl = enrich_lex.iter().map(|e| e.host_layer).max();

        for el in &enrich_lex {
            if let Some(a_hl) = first_attn_hl {
                if el.host_layer >= a_hl {
                    bail!(
                        "{} FFIPhaseError: (enrich-lex ...) at host layer {} must precede relational (:attn ...) layer {}!",
                        el.span,
                        el.host_layer,
                        a_hl
                    );
                }
            }
        }
        for ld in &layers {
            if matches!(
                gt.mode,
                GraftMemoryMode::OverlayScope { .. } | GraftMemoryMode::SchurInPlace { .. }
            ) {
                for a_st in &ld.attn {
                    if matches!(a_st.key_match, GuardExpr::Always) {
                        bail!(
                            "{} OverlayScopeHazardError: unguarded `:match any-token` attention head in fixed-width mode attends to out-of-scope background tokens; guard `:match` on a guest slot or use (:extend-width N)!",
                            a_st.span
                        );
                    }
                }
            }
            if ld.export_host.is_some() {
                if let Some(hl) = ld.host_layer {
                    if let Some(e_hl) = last_enrich_hl {
                        if hl <= e_hl {
                            bail!(
                                "FFIPhaseError: (:to-answer-fiber ...) at host layer {} must follow (enrich-lex ...) layer {}!",
                                hl,
                                e_hl
                            );
                        }
                    }
                    if let Some(a_hl) = last_attn_hl {
                        if hl < a_hl {
                            bail!(
                                "FFIPhaseError: (:to-answer-fiber ...) at host layer {} cannot precede (:attn ...) layer {}!",
                                hl,
                                a_hl
                            );
                        }
                    }
                }
            }
        }
        let earliest_clock_hl = read_local_charts
            .iter()
            .filter(|r| r.emits_clock)
            .map(|r| r.host_layer)
            .min();
        for rlc in &read_local_charts {
            if rlc.require_clock {
                match earliest_clock_hl {
                    Some(c_hl) if c_hl <= rlc.host_layer => {}
                    _ => bail!(
                        "{} ClockScopeError: (read-local-chart {} ... :require-clock t) at host layer {} has no preceding/sibling `:emits-clock t`!",
                        rlc.span,
                        rlc.dest_slot,
                        rlc.host_layer
                    ),
                }
            }
        }
    }

    // Verify physical `:in-span` external `.safetensors` shapes & Principal-Angle Superposition
    check_pinned_subspace_superposition(&mode, &slots, &chart_map, &atlas_map)?;

    // =========================================================================
    // Compiler Pass A: Post-`attend` CMOS Digital Regeneration (Graft Mode)
    // =========================================================================
    if is_graft {
        let mut locked_by_rlc: HashSet<String> = HashSet::new();
        for rlc in &read_local_charts {
            match &rlc.lock {
                ChartLockSpec::Unlocked => {}
                ChartLockSpec::LockOnSlot(s) => {
                    locked_by_rlc.insert(s.clone());
                }
                ChartLockSpec::LockAny(ss) => {
                    for s in ss {
                        locked_by_rlc.insert(s.clone());
                    }
                }
                ChartLockSpec::LockPerPole(pairs) => {
                    for (_, s) in pairs {
                        locked_by_rlc.insert(s.clone());
                    }
                }
            }
        }

        let mut read_in_later_layer: HashSet<(usize, String)> = HashSet::new();
        for l_idx in 0..layers.len() {
            for a_st in &layers[l_idx].attn {
                let dst = &a_st.final_dest_slot;
                if locked_by_rlc.contains(dst) {
                    read_in_later_layer.insert((l_idx, dst.clone()));
                    continue;
                }
                for future_l in (l_idx + 1)..layers.len() {
                    if layer_reads_slot(&layers[future_l], dst) {
                        read_in_later_layer.insert((l_idx, dst.clone()));
                        break;
                    }
                }
            }
        }

        for l_idx in 0..layers.len() {
            let mut regens = Vec::new();
            let mut redirects: Vec<(String, String)> = Vec::new();
            for a_st in &mut layers[l_idx].attn {
                if read_in_later_layer.contains(&(l_idx, a_st.final_dest_slot.clone())) {
                    let orig_sl = slot_map[&a_st.final_dest_slot].clone();
                    let raw_name = format!("{}__raw_L{}", a_st.final_dest_slot, l_idx);
                    if !slot_map.contains_key(&raw_name) {
                        let raw_sd = SlotDecl {
                            name: raw_name.clone(),
                            chart_name: orig_sl.chart_name.clone(),
                            is_optional: true,
                            gain: orig_sl.gain,
                            when_fiber: orig_sl.when_fiber.clone(),
                            pinned_span: None,
                            is_attn_raw_shadow: true,
                            span: a_st.span.clone(),
                        };
                        slot_map.insert(raw_name.clone(), raw_sd.clone());
                        slots.push(raw_sd);
                    }
                    redirects.push((a_st.final_dest_slot.clone(), raw_name.clone()));
                    a_st.raw_dest_slot = raw_name.clone();
                    regens.push(MlpStmt::Write {
                        write_kind: WriteKind::Init,
                        guard: a_st.guard.clone(),
                        dest_slot: a_st.final_dest_slot.clone(),
                        expr: ValueExpr::Regenerate { raw_slot: raw_name },
                        span: a_st.span.clone(),
                    });
                }
            }
            // Redirect any same-layer `:mlp` reads of `final_dest_slot` to `raw_name`
            // because `Regenerate` executes in parallel with user `:mlp` statements on `post_attn`!
            for (old_s, raw_s) in &redirects {
                for m_st in &mut layers[l_idx].mlp {
                    redirect_mlp_slot_read(m_st, old_s, raw_s);
                }
            }
            if !regens.is_empty() {
                regens.append(&mut layers[l_idx].mlp);
                layers[l_idx].mlp = regens;
            }
        }
    }

    // =========================================================================
    // Compiler Pass B: Envelope-Aware Dual-Cone Margin & Neuron-Budget Verifier
    // =========================================================================
    let start_guest_col: usize = if is_graft && read_local_charts.iter().any(|r| r.emits_clock) {
        1 // Column 0 reserved for `__clk0` when `:emits-clock t` is used
    } else {
        0
    };

    let (env_amin, env_amax): (f64, f64) = if is_graft {
        (0.90, 1.10) // Calibrated projective ratio envelope `[0.90, 1.10]`
    } else {
        (0.98, 1.02) // Standalone `ballast_amp >= 4 * sqrt(d)` stabilized `RMSNorm` envelope
    };

    for td in &mut tables {
        let active_rows = td.rows.iter().filter(|r| r.val.is_some()).count();
        if let Some(max_neurons) = td.neurons {
            let needed_neurons = active_rows * 2;
            if needed_neurons > max_neurons {
                bail!(
                    "{} TableNeuronBudgetExceeded on '{}': {} active rows require {} SwiGLU neurons > :neurons {} contract!",
                    td.span,
                    td.name,
                    active_rows,
                    needed_neurons,
                    max_neurons
                );
            }
        }

        let m_f = (td.key_cols.len().max(1)) as f64;
        let on_homog = 0.64_f64;
        let sub_homog = 0.36_f64;
        let mu_riv = 0.36_f64 * m_f;
        let c_emp = if m_f <= 1.5 {
            0.32_f64
        } else if m_f <= 2.5 {
            0.36_f64
        } else {
            0.24_f64
        };

        let mut taus = Vec::with_capacity(td.key_cols.len());
        let mut sum_min_on = 0.0_f64;
        let mut worst_riv_avg = f64::NEG_INFINITY;

        for kc in &td.key_cols {
            let ch = &chart_map[&kc.chart_name];
            let rho = ch.worst_rival_cos;
            let emp_span = if kc.is_maybe {
                c_emp * (env_amax - env_amin)
            } else {
                0.0
            };
            sum_min_on += on_homog * env_amin - emp_span;

            let other_pos_max = on_homog * env_amax * (m_f - 1.0);
            let req_neg = (mu_riv + other_pos_max) / env_amin;
            let r_target = (req_neg - sub_homog).max(0.85);
            let tau = ((r_target + rho) / (1.0 + r_target)).clamp(0.35, 0.93);
            if tau >= 0.925 {
                bail!(
                    "{} PerceptronMarginError on table '{}': {}-ary gate with chart '{}' (worst rival cos = {:.3}) requires cone threshold tau = {:.3} >= 0.925.",
                    td.span,
                    td.name,
                    td.key_cols.len(),
                    ch.name,
                    rho,
                    tau
                );
            }
            let sc = 1.0 / (1.0 - tau);
            let riv_avg = (other_pos_max + (sc * (rho - tau) - sub_homog) * env_amin) / m_f;
            let emp_avg = if kc.is_maybe && m_f <= 1.5 {
                -c_emp * env_amax / m_f
            } else {
                f64::NEG_INFINITY
            };
            worst_riv_avg = worst_riv_avg.max(riv_avg).max(emp_avg);
            taus.push(tau);
        }

        let s_min_on = sum_min_on / m_f;
        let m_star = 0.5 * (s_min_on - worst_riv_avg);
        if m_star < td.min_margin {
            bail!(
                "{} TableMarginContractViolation on '{}': envelope-verified dual-cone minimax margin {:.3} < :min-margin {:.3}!",
                td.span,
                td.name,
                m_star,
                td.min_margin
            );
        }
        td.verified_tau_k = taus;
        td.verified_partial_margin = m_star;
    }

    // =========================================================================
    // Compiler Pass C: Liveness & Tagged-Union Dependent-Fiber Subspace Allocator
    // =========================================================================
    let (slices, peak_cols_used, total_budget_cols) = match &mut mode {
        ModuleMode::Standalone(st) => {
            let (sl, pk) =
                allocate_standalone_liveness_slices(&slots, &chart_map, &layers, st.d_model)?;
            (sl, pk, st.d_model)
        }
        ModuleMode::Graft(gt) => {
            let raw_budget = gt.mode.guest_dim();
            let alloc_cap = if raw_budget == 0 { usize::MAX / 2 } else { raw_budget };
            let (sl, pk) = allocate_graft_tagged_union_slices(
                &slots,
                &chart_map,
                &layers,
                start_guest_col,
                alloc_cap,
            )?;
            let eff_budget = if raw_budget == 0 {
                match &mut gt.mode {
                    GraftMemoryMode::ExtendWidth { ext_dim } => *ext_dim = pk,
                    GraftMemoryMode::SchurInPlace { guest_dim } => *guest_dim = pk,
                    GraftMemoryMode::OverlayScope { null_dim } => *null_dim = pk,
                }
                pk
            } else {
                raw_budget
            };
            (sl, pk, eff_budget)
        }
    };

    let prog = CheckedProgram {
        name,
        mode,
        atlases,
        probes_path: probes_path.map(|(p, _)| p),
        vocab,
        unembeds,
        charts,
        slots,
        tables,
        enrich_lex,
        read_local_charts,
        layers,
        slices,
        peak_cols_used,
        total_budget_cols,
    };

    // Offline `(defprobes "...")` schema, pole, donor-tag, and substring validation!
    if let Some(ref pp) = prog.probes_path {
        validate_probes_manifest(&prog, pp, None)?;
    }

    Ok(prog)
}

// ============================================================================
// Execution-Order Slot Typestate, Hazard, & Dependent-Fiber Verifier
// ============================================================================

fn verify_execution_order_typestate_and_fibers(
    mode: &ModuleMode,
    _chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
    vocab: Option<&VocabDecl>,
    unembeds: &[UnembedSpec],
    read_local_charts: &[ReadLocalChartDecl],
    layers: &[LayerDecl],
) -> Result<()> {
    let mut live: HashSet<String> = HashSet::new();

    match mode {
        ModuleMode::Standalone(_) => {
            for sd in slot_map.values() {
                if !sd.is_optional {
                    live.insert(sd.name.clone());
                }
            }
            if let Some(vd) = vocab {
                for (sn, _) in &vd.default_inits {
                    live.insert(sn.clone());
                }
                for ent in &vd.entries {
                    for (sn, _) in &ent.inits {
                        live.insert(sn.clone());
                    }
                }
                // Check that all `req` slots have an initializer in `:default` or every vocab entry
                let def_set: HashSet<&str> =
                    vd.default_inits.iter().map(|(s, _)| s.as_str()).collect();
                for sd in slot_map.values() {
                    if !sd.is_optional && !def_set.contains(sd.name.as_str()) {
                        for ent in &vd.entries {
                            if !ent.inits.iter().any(|(s, _)| s == &sd.name) {
                                bail!(
                                    "{} UninitializedRequiredSlotError: required slot '{}' is missing from `(defvocab (:default ...))` and token {:?}",
                                    vd.span,
                                    sd.name,
                                    ent.surface
                                );
                            }
                        }
                    }
                }
            }
        }
        ModuleMode::Graft(gt) => {
            // Collect `read-local-chart` layers strictly preceding the first guest layer
            let first_guest_hl = gt.host_layers.first().copied().unwrap_or(usize::MAX);
            let mut early_rlcs: Vec<&ReadLocalChartDecl> = read_local_charts
                .iter()
                .filter(|r| r.host_layer < first_guest_hl)
                .collect();
            early_rlcs.sort_by_key(|r| r.host_layer);
            let mut cur_hl = 0usize;
            let mut pending_at_hl: Vec<String> = Vec::new();
            for rlc in early_rlcs {
                if rlc.host_layer > cur_hl {
                    for s in pending_at_hl.drain(..) {
                        live.insert(s);
                    }
                    cur_hl = rlc.host_layer;
                }
                verify_rlc_locks_live(rlc, &live)?;
                pending_at_hl.push(rlc.dest_slot.clone());
            }
            for s in pending_at_hl {
                live.insert(s);
            }
        }
    }

    let check_dep_slot_read =
        |sname: &str, active_guard: &GuardExpr, sp: &Span, ctx: &str| -> Result<()> {
            if let Some(wf) = &slot_map[sname].when_fiber {
                if !guard_implies_pole(active_guard, &wf.parent_slot, &wf.parent_pole) {
                    bail!(
                        "{} DependentFiberReadError: reading dependent slot '{}' in {} requires guard (pole= {} {})!",
                        sp,
                        sname,
                        ctx,
                        wf.parent_slot,
                        wf.parent_pole
                    );
                }
            }
            Ok(())
        };

    for (li, ld) in layers.iter().enumerate() {
        // In Graft mode, fire any `read-local-chart` declarations at `(prev_guest_hl < rlc.hl < ld.hl)` before `ld.attn`!
        if let (ModuleMode::Graft(gt), Some(hl_now)) = (mode, ld.host_layer) {
            let prev_hl = if li == 0 {
                0
            } else {
                gt.host_layers[li - 1] + 1
            };
            let mut between_rlcs: Vec<&ReadLocalChartDecl> = read_local_charts
                .iter()
                .filter(|r| r.host_layer >= prev_hl && r.host_layer < hl_now)
                .collect();
            between_rlcs.sort_by_key(|r| r.host_layer);
            let mut cur_r_hl = prev_hl;
            let mut pending: Vec<String> = Vec::new();
            for rlc in between_rlcs {
                if rlc.host_layer > cur_r_hl {
                    for s in pending.drain(..) {
                        live.insert(s);
                    }
                    cur_r_hl = rlc.host_layer;
                }
                verify_rlc_locks_live(rlc, &live)?;
                pending.push(rlc.dest_slot.clone());
            }
            for s in pending {
                live.insert(s);
            }
        }

        // 1. Sub-layer `:attn` (parallel over `live_before_attn = live`)
        let live_before_attn = live.clone();
        let mut attn_written: HashSet<String> = HashSet::new();
        for a_st in &ld.attn {
            for r_sl in collect_guard_slots(&a_st.guard) {
                if !live_before_attn.contains(&r_sl) {
                    bail!(
                        "{} UninitializedSlotReadError: `:attn` query guard reads slot '{}' before it is initialized (or after `clear`)!",
                        a_st.span,
                        r_sl
                    );
                }
                check_dep_slot_read(&r_sl, &a_st.guard, &a_st.span, ":attn query guard")?;
            }
            for r_sl in collect_guard_slots_key_side(&a_st.key_match) {
                if !live_before_attn.contains(&r_sl) {
                    bail!(
                        "{} UninitializedSlotReadError: `:attn :match` reads slot '{}' before it is initialized (or after `clear`)!",
                        a_st.span,
                        r_sl
                    );
                }
            }
            for (q_sl, k_sl) in collect_chart_eq_pairs(&a_st.key_match) {
                if !live_before_attn.contains(&q_sl) {
                    bail!(
                        "{} UninitializedSlotReadError: `(sym=/chart= {} {})` query slot '{}' is not initialized!",
                        a_st.span,
                        q_sl,
                        k_sl,
                        q_sl
                    );
                }
                check_dep_slot_read(&q_sl, &a_st.guard, &a_st.span, ":attn sym=/chart= query")?;
                check_dep_slot_read(&k_sl, &a_st.key_match, &a_st.span, ":attn :match")?;
            }
            for r_sl in collect_guard_non_chart_eq_slots(&a_st.key_match) {
                check_dep_slot_read(&r_sl, &a_st.key_match, &a_st.span, ":attn :match")?;
            }
            if let ExtractSpec::Slot(ref ex_s) = a_st.extract {
                if !live_before_attn.contains(ex_s) {
                    bail!(
                        "{} UninitializedSlotReadError: `:extract (slot {})` reads uninitialized/cleared slot '{}'!",
                        a_st.span,
                        ex_s,
                        ex_s
                    );
                }
                check_dep_slot_read(ex_s, &a_st.key_match, &a_st.span, ":attn :extract")?;
            }

            let dst = &a_st.final_dest_slot;
            if live_before_attn.contains(dst) {
                bail!(
                    "{} SlotTypestateError: `(init {} (attend ...))` writes already-live slot '{}' without prior `clear`!",
                    a_st.span,
                    dst,
                    dst
                );
            }
            if !attn_written.insert(dst.clone()) {
                bail!(
                    "{} ParallelSublayerHazardError: multiple `:attn` heads in layer {} write to the same slot '{}'!",
                    a_st.span,
                    ld.index,
                    dst
                );
            }
            if let Some(wf) = &slot_map[dst].when_fiber {
                if !guard_implies_pole(&a_st.guard, &wf.parent_slot, &wf.parent_pole) {
                    bail!(
                        "{} DependentFiberError: `:attn` writing dependent slot '{}' requires query guard `(pole= {} {})`!",
                        a_st.span,
                        dst,
                        wf.parent_slot,
                        wf.parent_pole
                    );
                }
            }
        }
        for s in attn_written {
            live.insert(s);
        }

        // In Graft mode, Pass B2 (`read-local-chart` at `hl == ld.host_layer`) runs after `ld.attn` and before `ld.mlp`!
        if let Some(hl_now) = ld.host_layer {
            let same_hl_rlcs: Vec<&ReadLocalChartDecl> = read_local_charts
                .iter()
                .filter(|r| r.host_layer == hl_now)
                .collect();
            for rlc in &same_hl_rlcs {
                verify_rlc_locks_live(rlc, &live)?;
            }
            for rlc in same_hl_rlcs {
                live.insert(rlc.dest_slot.clone());
            }
        }

        // 2. Sub-layer `:mlp` (parallel over `live_before_mlp = live`)
        let live_before_mlp = live.clone();
        let mut mlp_init_guards: HashMap<String, Vec<(GuardExpr, Span)>> = HashMap::new();
        let mut mlp_replace_guards: HashMap<String, Vec<(GuardExpr, Span)>> = HashMap::new();
        let mut mlp_written_all: HashMap<String, Span> = HashMap::new();
        let mut mlp_reads_all: Vec<(String, Span)> = Vec::new();
        let mut mlp_cleared: HashMap<String, Span> = HashMap::new();

        for m_st in &ld.mlp {
            match m_st {
                MlpStmt::Clear { slots: c_slots, span } => {
                    for cs in c_slots {
                        if !live_before_mlp.contains(cs) {
                            bail!(
                                "{} SlotTypestateError: `(clear {})` on slot '{}' that is not currently live!",
                                span,
                                cs,
                                cs
                            );
                        }
                        mlp_cleared.insert(cs.clone(), span.clone());
                    }
                }
                MlpStmt::Write {
                    write_kind,
                    guard,
                    dest_slot,
                    expr,
                    span,
                } => {
                    for r_sl in collect_guard_slots(guard) {
                        if !live_before_mlp.contains(&r_sl) {
                            bail!(
                                "{} UninitializedSlotReadError: `:mlp` guard reads slot '{}' before it is initialized (or in the same `:mlp` sub-layer where it is written)!",
                                span,
                                r_sl
                            );
                        }
                        check_dep_slot_read(&r_sl, guard, span, ":mlp guard")?;
                        mlp_reads_all.push((r_sl, span.clone()));
                    }
                    for r_sl in collect_expr_slots(expr) {
                        if !live_before_mlp.contains(&r_sl) {
                            let same_mlp_hint = if mlp_written_all.contains_key(&r_sl) {
                                " (all SwiGLU neurons in one `:mlp` block read post-attention `x_ln` in parallel; move consumer to the next layer)"
                            } else {
                                ""
                            };
                            bail!(
                                "{} UninitializedSlotReadError: `:mlp` expression reads slot '{}' before it is initialized{}!",
                                span,
                                r_sl,
                                same_mlp_hint
                            );
                        }
                        check_dep_slot_read(&r_sl, guard, span, ":mlp expression")?;
                        mlp_reads_all.push((r_sl, span.clone()));
                    }

                    match write_kind {
                        WriteKind::Init => {
                            if live_before_mlp.contains(dest_slot) {
                                bail!(
                                    "{} SlotTypestateError: `(init {} ...)` on already-live slot '{}' (use `replace`, `accum`, or `clear` first)!",
                                    span,
                                    dest_slot,
                                    dest_slot
                                );
                            }
                            let prev = mlp_init_guards.entry(dest_slot.clone()).or_default();
                            for (pg, _) in prev.iter() {
                                if guards_trivially_overlap(pg, guard) {
                                    bail!(
                                        "{} NonDisjointMatchArmsError: multiple overlapping `:mlp` `init` rules in layer {} write to '{}' simultaneously!",
                                        span,
                                        ld.index,
                                        dest_slot
                                    );
                                }
                            }
                            prev.push((guard.clone(), span.clone()));
                        }
                        WriteKind::Replace => {
                            if !live_before_mlp.contains(dest_slot) {
                                bail!(
                                    "{} SlotTypestateError: `(replace {} ...)` on uninitialized/cleared slot '{}' (use `init`)!",
                                    span,
                                    dest_slot,
                                    dest_slot
                                );
                            }
                            let prev = mlp_replace_guards.entry(dest_slot.clone()).or_default();
                            for (pg, _) in prev.iter() {
                                if guards_trivially_overlap(pg, guard) {
                                    bail!(
                                        "{} NonDisjointMatchArmsError: multiple overlapping `:mlp` `replace` rules in layer {} write to '{}' simultaneously!",
                                        span,
                                        ld.index,
                                        dest_slot
                                    );
                                }
                            }
                            prev.push((guard.clone(), span.clone()));
                        }
                        WriteKind::Accum => {
                            if !live_before_mlp.contains(dest_slot)
                                && !mlp_init_guards.contains_key(dest_slot)
                            {
                                bail!(
                                    "{} SlotTypestateError: `(accum {} ...)` on uninitialized slot '{}'!",
                                    span,
                                    dest_slot,
                                    dest_slot
                                );
                            }
                        }
                    }

                    mlp_written_all.insert(dest_slot.clone(), span.clone());
                }
            }
        }

        // Check intra-MLP write+read and write+clear hazards, plus dependent-fiber parent mutation
        for (r_sl, r_sp) in &mlp_reads_all {
            if mlp_init_guards.contains_key(r_sl) || mlp_replace_guards.contains_key(r_sl) {
                bail!(
                    "{} ParallelSublayerHazardError: slot '{}' is both written and read in layer {} `:mlp` (SwiGLU neurons execute in parallel on post-attention `x_ln`; move the read to layer {})!",
                    r_sp,
                    r_sl,
                    ld.index,
                    ld.index + 1
                );
            }
        }
        for (c_sl, c_sp) in &mlp_cleared {
            if mlp_written_all.contains_key(c_sl) {
                bail!(
                    "{} ParallelSublayerHazardError: slot '{}' is both written and `(clear ...)`ed in layer {} `:mlp`!",
                    c_sp,
                    c_sl,
                    ld.index
                );
            }
        }

        // Check dependent-fiber parent invalidation: cannot `replace`, `accum`, or `clear` a `parent_slot`
        // while any child fiber `:when (pole= parent_slot _)` is live and NOT cleared in this `:mlp`!
        for sd in slot_map.values() {
            if let Some(ref wf) = sd.when_fiber {
                let child_remains_live =
                    (live_before_mlp.contains(&sd.name) && !mlp_cleared.contains_key(&sd.name))
                        || mlp_written_all.contains_key(&sd.name);
                if child_remains_live {
                    if let Some(c_sp) = mlp_cleared.get(&wf.parent_slot) {
                        bail!(
                            "{} DependentFiberInvalidationError: cannot `(clear {})` while dependent fiber slot '{}' (`:when (pole= {} {})`) remains live!",
                            c_sp,
                            wf.parent_slot,
                            sd.name,
                            wf.parent_slot,
                            wf.parent_pole
                        );
                    }
                    if live_before_mlp.contains(&wf.parent_slot)
                        && mlp_written_all.contains_key(&wf.parent_slot)
                    {
                        let w_sp = &mlp_written_all[&wf.parent_slot];
                        bail!(
                            "{} DependentFiberInvalidationError: cannot mutate parent slot '{}' while dependent fiber slot '{}' (`:when (pole= {} {})`) is live!",
                            w_sp,
                            wf.parent_slot,
                            sd.name,
                            wf.parent_slot,
                            wf.parent_pole
                        );
                    }
                }
            }
        }

        for (w_sl, _) in mlp_written_all {
            live.insert(w_sl);
        }
        for (c_sl, _) in mlp_cleared {
            live.remove(&c_sl);
        }

        if let Some(ExportHostTarget::ToAnswerFiber { ref slot, .. }) = ld.export_host {
            if !live.contains(slot) {
                bail!(
                    "SlotTypestateError in layer {}: `:to-answer-fiber` exports slot '{}' which is not live at end of layer!",
                    ld.index,
                    slot
                );
            }
        }
    }

    // Check `defunembed` slots are live after final layer
    for u in unembeds {
        let s = match u {
            UnembedSpec::PoleTokens { slot, .. } | UnembedSpec::ScalarBuckets { slot, .. } => slot,
        };
        if !live.contains(s) {
            bail!(
                "SlotTypestateError: `(defunembed (:slot {} ...))` reads slot '{}' which is never initialized (or was cleared before final layer)!",
                s,
                s
            );
        }
    }

    Ok(())
}

fn verify_rlc_locks_live(rlc: &ReadLocalChartDecl, live: &HashSet<String>) -> Result<()> {
    let check = |s: &str| -> Result<()> {
        if !live.contains(s) {
            bail!(
                "{} UninitializedLockSlotError: `(read-local-chart {} ...)` at host layer {} locks on slot '{}' before '{}' is initialized!",
                rlc.span,
                rlc.dest_slot,
                rlc.host_layer,
                s,
                s
            );
        }
        Ok(())
    };
    match &rlc.lock {
        ChartLockSpec::Unlocked => Ok(()),
        ChartLockSpec::LockOnSlot(s) => check(s),
        ChartLockSpec::LockAny(ss) => {
            for s in ss {
                check(s)?;
            }
            Ok(())
        }
        ChartLockSpec::LockPerPole(pairs) => {
            for (_, s) in pairs {
                check(s)?;
            }
            Ok(())
        }
    }
}

fn guard_implies_pole(g: &GuardExpr, target_slot: &str, target_pole: &str) -> bool {
    flatten_guard_atoms(g).iter().any(|at| {
        matches!(
            at,
            GuardExpr::PoleEq { slot, pole } if slot == target_slot && pole == target_pole
        )
    })
}

/// Returns `true` if `g1` and `g2` have no syntactic contradiction AND one's atomic predicates
/// are a subset of the other's (meaning every token firing the more specific arm ALSO fires the other!).
fn guards_trivially_overlap(g1: &GuardExpr, g2: &GuardExpr) -> bool {
    let a1 = flatten_guard_atoms(g1);
    let a2 = flatten_guard_atoms(g2);

    // Check explicit single-slot contradiction first (`PoleEq(s, p1 != p2)` or `IsNothing(s)` vs `IsJust(s)/PoleEq(s, _)`)
    for x in &a1 {
        for y in &a2 {
            match (x, y) {
                (
                    GuardExpr::PoleEq {
                        slot: s1,
                        pole: p1,
                    },
                    GuardExpr::PoleEq {
                        slot: s2,
                        pole: p2,
                    },
                ) if s1 == s2 && p1 != p2 => return false,
                (GuardExpr::IsNothing { slot: s1 }, GuardExpr::IsJust { slot: s2 })
                | (GuardExpr::IsJust { slot: s1 }, GuardExpr::IsNothing { slot: s2 })
                | (GuardExpr::IsNothing { slot: s1 }, GuardExpr::PoleEq { slot: s2, .. })
                | (GuardExpr::PoleEq { slot: s1, .. }, GuardExpr::IsNothing { slot: s2 })
                    if s1 == s2 =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }

    let atom_eq = |x: &GuardExpr, y: &GuardExpr| -> bool {
        match (x, y) {
            (
                GuardExpr::PoleEq {
                    slot: s1,
                    pole: p1,
                },
                GuardExpr::PoleEq {
                    slot: s2,
                    pole: p2,
                },
            ) => s1 == s2 && p1 == p2,
            (GuardExpr::IsJust { slot: s1 }, GuardExpr::IsJust { slot: s2 }) => s1 == s2,
            (GuardExpr::IsNothing { slot: s1 }, GuardExpr::IsNothing { slot: s2 }) => s1 == s2,
            _ => false,
        }
    };

    let a1_sub_a2 = a1.iter().all(|x| a2.iter().any(|y| atom_eq(x, y)));
    let a2_sub_a1 = a2.iter().all(|y| a1.iter().any(|x| atom_eq(x, y)));
    a1_sub_a2 || a2_sub_a1
}

fn collect_guard_slots(g: &GuardExpr) -> Vec<String> {
    let mut out = Vec::new();
    for at in flatten_guard_atoms(g) {
        match at {
            GuardExpr::PoleEq { slot, .. }
            | GuardExpr::IsJust { slot }
            | GuardExpr::IsNothing { slot } => out.push(slot),
            GuardExpr::ChartEq { q_slot, k_slot } => {
                out.push(q_slot);
                out.push(k_slot);
            }
            _ => {}
        }
    }
    out
}

fn collect_guard_slots_key_side(g: &GuardExpr) -> Vec<String> {
    let mut out = Vec::new();
    for at in flatten_guard_atoms(g) {
        match at {
            GuardExpr::PoleEq { slot, .. }
            | GuardExpr::IsJust { slot }
            | GuardExpr::IsNothing { slot } => out.push(slot),
            GuardExpr::ChartEq { k_slot, .. } => out.push(k_slot),
            _ => {}
        }
    }
    out
}

fn collect_guard_non_chart_eq_slots(g: &GuardExpr) -> Vec<String> {
    let mut out = Vec::new();
    for at in flatten_guard_atoms(g) {
        match at {
            GuardExpr::PoleEq { slot, .. }
            | GuardExpr::IsJust { slot }
            | GuardExpr::IsNothing { slot } => out.push(slot),
            _ => {}
        }
    }
    out
}

fn collect_chart_eq_pairs(g: &GuardExpr) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for at in flatten_guard_atoms(g) {
        if let GuardExpr::ChartEq { q_slot, k_slot } = at {
            out.push((q_slot, k_slot));
        }
    }
    out
}

fn collect_expr_slots(expr: &ValueExpr) -> Vec<String> {
    match expr {
        ValueExpr::ConstPole { .. } | ValueExpr::ConstScalar { .. } => Vec::new(),
        ValueExpr::CopySlot(s)
        | ValueExpr::MapPoles { slot: s, .. }
        | ValueExpr::RotateCycle { slot: s, .. }
        | ValueExpr::SlideScalar { slot: s, .. }
        | ValueExpr::SplineScalar { slot: s, .. }
        | ValueExpr::Regenerate { raw_slot: s } => vec![s.clone()],
        ValueExpr::LookupTable { args, .. } => args.clone(),
        ValueExpr::BilinearSlice {
            sel_slot, val_slot, ..
        } => vec![sel_slot.clone(), val_slot.clone()],
    }
}

fn redirect_guard_slot(g: &mut GuardExpr, old_s: &str, new_s: &str) {
    match g {
        GuardExpr::Always => {}
        GuardExpr::PoleEq { slot, .. }
        | GuardExpr::IsJust { slot }
        | GuardExpr::IsNothing { slot } => {
            if slot == old_s {
                *slot = new_s.to_string();
            }
        }
        GuardExpr::ChartEq { q_slot, k_slot } => {
            if q_slot == old_s {
                *q_slot = new_s.to_string();
            }
            if k_slot == old_s {
                *k_slot = new_s.to_string();
            }
        }
        GuardExpr::All(xs) => {
            for x in xs {
                redirect_guard_slot(x, old_s, new_s);
            }
        }
    }
}

fn redirect_mlp_slot_read(m_st: &mut MlpStmt, old_s: &str, new_s: &str) {
    if let MlpStmt::Write { guard, expr, .. } = m_st {
        redirect_guard_slot(guard, old_s, new_s);
        match expr {
            ValueExpr::CopySlot(s)
            | ValueExpr::MapPoles { slot: s, .. }
            | ValueExpr::RotateCycle { slot: s, .. }
            | ValueExpr::SlideScalar { slot: s, .. }
            | ValueExpr::SplineScalar { slot: s, .. } => {
                if s == old_s {
                    *s = new_s.to_string();
                }
            }
            ValueExpr::LookupTable { args, .. } => {
                for a in args {
                    if a == old_s {
                        *a = new_s.to_string();
                    }
                }
            }
            ValueExpr::BilinearSlice {
                sel_slot, val_slot, ..
            } => {
                if sel_slot == old_s {
                    *sel_slot = new_s.to_string();
                }
                if val_slot == old_s {
                    *val_slot = new_s.to_string();
                }
            }
            ValueExpr::Regenerate { .. }
            | ValueExpr::ConstPole { .. }
            | ValueExpr::ConstScalar { .. } => {}
        }
    }
}

// ============================================================================
// Physical `:in-span` Superposition & Subspace Register Allocators
// ============================================================================

fn check_pinned_subspace_superposition(
    mode: &ModuleMode,
    slots: &[SlotDecl],
    chart_map: &HashMap<String, ChartDecl>,
    atlas_map: &HashMap<String, PathBuf>,
) -> Result<()> {
    let expected_d_opt = match mode {
        ModuleMode::Standalone(st) => Some(st.d_model),
        ModuleMode::Graft(_) => None,
    };

    let mut stores: HashMap<String, SafetensorsStore> = HashMap::new();
    let mut loaded_bases: Vec<(&SlotDecl, usize, usize, Vec<f32>)> = Vec::new();

    for sd in slots {
        let Some(pin) = &sd.pinned_span else {
            continue;
        };
        let p = atlas_map.get(&pin.atlas_name).ok_or_else(|| {
            anyhow!(
                "{} slot '{}' references undeclared atlas '{}'",
                sd.span,
                sd.name,
                pin.atlas_name
            )
        })?;
        if !p.exists() {
            bail!(
                "{} physical atlas file {:?} for '{}' does not exist",
                sd.span,
                p,
                pin.atlas_name
            );
        }
        if !stores.contains_key(&pin.atlas_name) {
            stores.insert(pin.atlas_name.clone(), SafetensorsStore::open_dir_or_file(p)?);
        }
        let store = &stores[&pin.atlas_name];
        let (shape, data) = store.load_f32(&pin.tensor_name)?;
        let expected_w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
        if shape.len() != 2 || shape[1] != expected_w {
            bail!(
                "{} :in-span tensor '{}' has shape {:?}, expected [d_model, {}] for slot '{}' ({})",
                sd.span,
                pin.tensor_name,
                shape,
                expected_w,
                sd.name,
                sd.chart_name
            );
        }
        if let Some(exp_d) = expected_d_opt {
            if shape[0] != exp_d {
                bail!(
                    "{} :in-span tensor '{}' has d_model={}, expected {}",
                    sd.span,
                    pin.tensor_name,
                    shape[0],
                    exp_d
                );
            }
        }
        let q = qr_orthonormalize(&data, shape[0], expected_w)?;
        loaded_bases.push((sd, shape[0], expected_w, q));
    }

    for i in 0..loaded_bases.len() {
        for j in (i + 1)..loaded_bases.len() {
            let (sd_a, d_a, w_a, q_a) = &loaded_bases[i];
            let (sd_b, d_b, w_b, q_b) = &loaded_bases[j];
            if d_a != d_b {
                continue;
            }
            if let (Some(wa), Some(wb)) = (&sd_a.when_fiber, &sd_b.when_fiber) {
                if wa.parent_slot == wb.parent_slot && wa.parent_pole != wb.parent_pole {
                    continue;
                }
            }
            let mut cross = vec![0.0f32; (*w_a) * (*w_b)];
            sgemm_rm(true, false, *w_a, *w_b, *d_a, 1.0, q_a, q_b, 0.0, &mut cross);
            let mut gram = vec![0.0f64; (*w_b) * (*w_b)];
            for r in 0..*w_b {
                for c in 0..*w_b {
                    let mut s = 0.0f64;
                    for k in 0..*w_a {
                        s += (cross[k * (*w_b) + r] as f64) * (cross[k * (*w_b) + c] as f64);
                    }
                    gram[r * (*w_b) + c] = s;
                }
            }
            let (evals, _) = sym_eigh_f64(&gram, *w_b)?;
            let cos_max = evals.last().copied().unwrap_or(0.0).max(0.0).sqrt();
            if cos_max > 0.25 {
                bail!(
                    "{} SubspaceSuperpositionError: pinned :in-span slots '{}' and '{}' overlap with principal cosine {:.3} > 0.25!",
                    sd_b.span,
                    sd_a.name,
                    sd_b.name,
                    cos_max
                );
            }
        }
    }
    Ok(())
}

fn allocate_graft_tagged_union_slices(
    slots: &[SlotDecl],
    chart_map: &HashMap<String, ChartDecl>,
    layers: &[LayerDecl],
    start_col: usize,
    total_budget_cols: usize,
) -> Result<(Vec<SubspaceSlice>, usize)> {
    let exported_only = find_export_only_slots(layers);
    let mut col_cursor = start_col;
    let mut assigned: HashMap<String, SubspaceSlice> = HashMap::new();

    let mut union_groups: HashMap<String, HashMap<String, Vec<&SlotDecl>>> = HashMap::new();
    let mut parent_order: Vec<String> = Vec::new();

    for sd in slots {
        if sd.pinned_span.is_some() {
            let w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
            assigned.insert(
                sd.name.clone(),
                SubspaceSlice {
                    slot_name: sd.name.clone(),
                    start_col: 0,
                    width: w,
                    is_pinned_external: true,
                },
            );
            continue;
        }
        if exported_only.contains(&sd.name) {
            assigned.insert(
                sd.name.clone(),
                SubspaceSlice {
                    slot_name: sd.name.clone(),
                    start_col: 0,
                    width: 0,
                    is_pinned_external: false,
                },
            );
            continue;
        }
        if let Some(wf) = &sd.when_fiber {
            if !union_groups.contains_key(&wf.parent_slot) {
                parent_order.push(wf.parent_slot.clone());
            }
            union_groups
                .entry(wf.parent_slot.clone())
                .or_default()
                .entry(wf.parent_pole.clone())
                .or_default()
                .push(sd);
        } else {
            let w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
            if col_cursor + w > total_budget_cols {
                bail!(
                    "{} SubspaceBudgetExceeded: slot '{}' needs {} cols at col {}, exceeding guest subspace budget {}!",
                    sd.span,
                    sd.name,
                    w,
                    col_cursor,
                    total_budget_cols
                );
            }
            assigned.insert(
                sd.name.clone(),
                SubspaceSlice {
                    slot_name: sd.name.clone(),
                    start_col: col_cursor,
                    width: w,
                    is_pinned_external: false,
                },
            );
            col_cursor += w;
        }
    }

    for p_slot in parent_order {
        let arms = &union_groups[&p_slot];
        let base_col = col_cursor;
        let mut max_arm_width = 0usize;
        let mut arm_keys: Vec<&String> = arms.keys().collect();
        arm_keys.sort();
        for ak in arm_keys {
            let mut arm_off = 0usize;
            for sd in &arms[ak] {
                let w = chart_map[&sd.chart_name].cone_width(sd.is_optional);
                if base_col + arm_off + w > total_budget_cols {
                    bail!(
                        "{} SubspaceBudgetExceeded in tagged-union '{}={}' allocating '{}' (col {} > {})",
                        sd.span,
                        p_slot,
                        ak,
                        sd.name,
                        base_col + arm_off + w,
                        total_budget_cols
                    );
                }
                assigned.insert(
                    sd.name.clone(),
                    SubspaceSlice {
                        slot_name: sd.name.clone(),
                        start_col: base_col + arm_off,
                        width: w,
                        is_pinned_external: false,
                    },
                );
                arm_off += w;
            }
            if arm_off > max_arm_width {
                max_arm_width = arm_off;
            }
        }
        col_cursor += max_arm_width;
    }

    let ordered = slots.iter().map(|s| assigned[&s.name].clone()).collect();
    Ok((ordered, col_cursor))
}

fn find_export_only_slots(layers: &[LayerDecl]) -> HashSet<String> {
    let mut exported = HashSet::new();
    for ld in layers {
        if let Some(ExportHostTarget::ToAnswerFiber { slot, .. }) = &ld.export_host {
            exported.insert(slot.clone());
        }
    }
    for ld in layers {
        for s in exported.clone() {
            if layer_reads_slot(ld, &s) {
                exported.remove(&s);
            }
        }
    }
    exported
}

fn allocate_standalone_liveness_slices(
    slots: &[SlotDecl],
    chart_map: &HashMap<String, ChartDecl>,
    layers: &[LayerDecl],
    budget: usize,
) -> Result<(Vec<SubspaceSlice>, usize)> {
    let mut free_blocks: Vec<(usize, usize)> = vec![(2, budget.saturating_sub(2))];
    let mut active_slices: HashMap<String, (usize, usize)> = HashMap::new();
    let mut assigned: HashMap<String, SubspaceSlice> = HashMap::new();
    let mut peak: usize = 2;

    for sl in slots {
        if sl.pinned_span.is_some() {
            let w = chart_map[&sl.chart_name].cone_width(sl.is_optional);
            assigned.insert(
                sl.name.clone(),
                SubspaceSlice {
                    slot_name: sl.name.clone(),
                    start_col: 0,
                    width: w,
                    is_pinned_external: true,
                },
            );
        }
    }

    fn alloc_one_slot(
        sl: &SlotDecl,
        chart_map: &HashMap<String, ChartDecl>,
        budget: usize,
        free_blocks: &mut Vec<(usize, usize)>,
        active_slices: &mut HashMap<String, (usize, usize)>,
        assigned: &mut HashMap<String, SubspaceSlice>,
        peak: &mut usize,
    ) -> Result<()> {
        if assigned.contains_key(&sl.name) {
            return Ok(());
        }
        let w = chart_map[&sl.chart_name].cone_width(sl.is_optional);
        let pos = free_blocks
            .iter()
            .position(|&(_st, len)| len >= w)
            .ok_or_else(|| {
                anyhow!(
                    "{} SubspaceBudgetExceeded allocating '{}' (width {}) in d_model = {}",
                    sl.span,
                    sl.name,
                    w,
                    budget
                )
            })?;
        let (st, len) = free_blocks[pos];
        if len == w {
            free_blocks.remove(pos);
        } else {
            free_blocks[pos] = (st + w, len - w);
        }
        *peak = (*peak).max(st + w);
        active_slices.insert(sl.name.clone(), (st, w));
        assigned.insert(
            sl.name.clone(),
            SubspaceSlice {
                slot_name: sl.name.clone(),
                start_col: st,
                width: w,
                is_pinned_external: false,
            },
        );
        Ok(())
    }

    let mut written_by_layers: HashSet<String> = HashSet::new();
    for ld in layers {
        for a in &ld.attn {
            written_by_layers.insert(a.final_dest_slot.clone());
        }
        for m in &ld.mlp {
            if let MlpStmt::Write { dest_slot, .. } = m {
                written_by_layers.insert(dest_slot.clone());
            }
        }
    }

    for sl in slots {
        if !sl.is_optional || !written_by_layers.contains(&sl.name) {
            alloc_one_slot(
                sl,
                chart_map,
                budget,
                &mut free_blocks,
                &mut active_slices,
                &mut assigned,
                &mut peak,
            )?;
        }
    }

    let slot_lookup: HashMap<String, SlotDecl> =
        slots.iter().map(|s| (s.name.clone(), s.clone())).collect();

    for ld in layers {
        for a in &ld.attn {
            alloc_one_slot(
                &slot_lookup[&a.final_dest_slot],
                chart_map,
                budget,
                &mut free_blocks,
                &mut active_slices,
                &mut assigned,
                &mut peak,
            )?;
        }
        for m in &ld.mlp {
            match m {
                MlpStmt::Write { dest_slot, .. } => {
                    alloc_one_slot(
                        &slot_lookup[dest_slot],
                        chart_map,
                        budget,
                        &mut free_blocks,
                        &mut active_slices,
                        &mut assigned,
                        &mut peak,
                    )?;
                }
                MlpStmt::Clear { slots: c_slots, .. } => {
                    for cs in c_slots {
                        if let Some((st, w)) = active_slices.remove(cs) {
                            free_blocks.push((st, w));
                            free_blocks.sort_by_key(|x| x.0);
                            let mut merged: Vec<(usize, usize)> = Vec::new();
                            for (b_st, b_w) in free_blocks.drain(..) {
                                if let Some(last) = merged.last_mut() {
                                    if last.0 + last.1 == b_st {
                                        last.1 += b_w;
                                        continue;
                                    }
                                }
                                merged.push((b_st, b_w));
                            }
                            free_blocks = merged;
                        }
                    }
                }
            }
        }
    }

    for sl in slots {
        if !assigned.contains_key(&sl.name) {
            alloc_one_slot(
                sl,
                chart_map,
                budget,
                &mut free_blocks,
                &mut active_slices,
                &mut assigned,
                &mut peak,
            )?;
        }
    }

    let out = slots.iter().map(|s| assigned[&s.name].clone()).collect();
    Ok((out, peak))
}

fn layer_reads_slot(ld: &LayerDecl, target: &str) -> bool {
    for a in &ld.attn {
        if guard_reads_slot(&a.guard, target) || guard_reads_slot(&a.key_match, target) {
            return true;
        }
        if let ExtractSpec::Slot(s) = &a.extract {
            if s == target {
                return true;
            }
        }
    }
    for m in &ld.mlp {
        if let MlpStmt::Write { guard, expr, .. } = m {
            if guard_reads_slot(guard, target) {
                return true;
            }
            if collect_expr_slots(expr).iter().any(|x| x == target) {
                return true;
            }
        }
    }
    false
}

fn guard_reads_slot(g: &GuardExpr, target: &str) -> bool {
    match g {
        GuardExpr::Always => false,
        GuardExpr::PoleEq { slot, .. }
        | GuardExpr::IsJust { slot }
        | GuardExpr::IsNothing { slot } => slot == target,
        GuardExpr::ChartEq { q_slot, k_slot } => q_slot == target || k_slot == target,
        GuardExpr::All(xs) => xs.iter().any(|x| guard_reads_slot(x, target)),
    }
}

pub fn flatten_guard_atoms(g: &GuardExpr) -> Vec<GuardExpr> {
    match g {
        GuardExpr::Always => Vec::new(),
        GuardExpr::All(xs) => xs.iter().flat_map(flatten_guard_atoms).collect(),
        other => vec![other.clone()],
    }
}

// ============================================================================
// Checked Parsers & Geometric Contract Verifiers (Zero `.unwrap()`!)
// ============================================================================

fn parse_pos_usize(expr: &SExpr, label: &str) -> Result<usize> {
    let v = expr
        .as_int()
        .ok_or_else(|| anyhow!("{} {} must be integer", expr.span, label))?;
    if v <= 0 {
        bail!("{} {} must be > 0 (got {})", expr.span, label, v);
    }
    Ok(v as usize)
}

fn parse_nonneg_usize(expr: &SExpr, label: &str) -> Result<usize> {
    let v = expr
        .as_int()
        .ok_or_else(|| anyhow!("{} {} must be integer", expr.span, label))?;
    if v < 0 {
        bail!("{} {} must be >= 0 (got {})", expr.span, label, v);
    }
    Ok(v as usize)
}

fn parse_defmodule(xs: &[SExpr], sp: &Span) -> Result<(String, StandaloneTarget)> {
    if xs.len() != 3 {
        bail!("{} (defmodule Name (:target qwen3-dense ...))", sp);
    }
    let name = xs[1]
        .as_sym()
        .ok_or_else(|| anyhow!("{} module name must be symbol", xs[1].span))?
        .to_string();
    let cfg = xs[2]
        .as_list()
        .ok_or_else(|| anyhow!("{} target spec must be list", xs[2].span))?;
    let kvs = parse_checked_kvs(
        cfg,
        &[
            "target",
            "vocab-size",
            "d-model",
            "num-layers",
            "num-heads",
            "num-kv-heads",
            "head-dim",
            "intermediate-size",
            "rope-theta",
            "max-context",
        ],
        "defmodule",
        &xs[2].span,
    )?;

    if let Some(t_ex) = kvs.get("target") {
        let t_sym = t_ex
            .as_sym()
            .ok_or_else(|| anyhow!("{} :target must be symbol (e.g. `qwen3-dense`)", t_ex.span))?;
        if t_sym != "qwen3-dense" {
            bail!(
                "{} unsupported standalone :target '{}' (supported: `qwen3-dense`)",
                t_ex.span,
                t_sym
            );
        }
    }

    let req_usize = |k: &str| -> Result<usize> {
        let ex = kvs
            .get(k)
            .copied()
            .ok_or_else(|| anyhow!("{} defmodule missing :{}", sp, k))?;
        parse_pos_usize(ex, &format!(":{}", k))
    };

    let vocab_size = req_usize("vocab-size")?;
    let d_model = req_usize("d-model")?;
    let num_layers = req_usize("num-layers")?;
    let num_heads = req_usize("num-heads")?;
    let num_kv_heads = req_usize("num-kv-heads")?;
    let head_dim = req_usize("head-dim")?;
    let intermediate_size = req_usize("intermediate-size")?;

    if d_model < 8 {
        bail!("{} :d-model must be >= 8 (got {})", sp, d_model);
    }
    if head_dim < 16 || head_dim % 2 != 0 {
        bail!(
            "{} :head-dim must be an even integer >= 16 (got {})",
            sp,
            head_dim
        );
    }
    if num_heads < num_kv_heads || num_heads % num_kv_heads != 0 {
        bail!(
            "{} :num-heads ({}) must be a positive multiple of :num-kv-heads ({})",
            sp,
            num_heads,
            num_kv_heads
        );
    }
    let rope_theta = if let Some(rt_ex) = kvs.get("rope-theta") {
        let rt = rt_ex
            .as_float()
            .ok_or_else(|| anyhow!("{} :rope-theta must be positive number", rt_ex.span))?;
        if !rt.is_finite() || rt <= 10.0 {
            bail!("{} :rope-theta must be finite and > 10.0", rt_ex.span);
        }
        rt
    } else {
        1_000_000.0
    };
    let max_context = if let Some(mc_ex) = kvs.get("max-context") {
        parse_pos_usize(mc_ex, ":max-context")?
    } else {
        2048
    };

    Ok((
        name,
        StandaloneTarget {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            rope_theta,
            max_context,
        },
    ))
}

fn parse_defgraft(xs: &[SExpr], sp: &Span) -> Result<(String, GraftTarget)> {
    if xs.len() != 3 {
        bail!(
            "{} (defgraft Name (:host ... :host-layers (...) [:mode (:extend-width N)]))",
            sp
        );
    }
    let name = xs[1]
        .as_sym()
        .ok_or_else(|| anyhow!("{} graft module name must be symbol", xs[1].span))?
        .to_string();
    let cfg = xs[2]
        .as_list()
        .ok_or_else(|| anyhow!("{} graft config must be list", xs[2].span))?;
    let kvs = parse_checked_kvs(
        cfg,
        &["host", "host-layers", "mode", "max-context"],
        "defgraft",
        &xs[2].span,
    )?;

    let host_model = if let Some(h_ex) = kvs.get("host") {
        h_ex.as_str()
            .ok_or_else(|| anyhow!("{} :host must be string", h_ex.span))?
            .to_string()
    } else {
        "Qwen/Qwen3-4B".to_string()
    };

    let mut host_layers = Vec::new();
    if let Some(hl_ex) = kvs.get("host-layers") {
        let hl_list = hl_ex
            .as_list()
            .ok_or_else(|| anyhow!("{} :host-layers expects list of ints", hl_ex.span))?;
        if hl_list.is_empty() {
            bail!("{} :host-layers cannot be empty", hl_ex.span);
        }
        for h in hl_list {
            host_layers.push(parse_nonneg_usize(h, "host layer index")?);
        }
        for win in host_layers.windows(2) {
            if win[0] >= win[1] {
                bail!(
                    "{} :host-layers must be strictly increasing ({} >= {})",
                    hl_ex.span,
                    win[0],
                    win[1]
                );
            }
        }
    }

    let max_context = if let Some(mc_ex) = kvs.get("max-context") {
        parse_pos_usize(mc_ex, ":max-context")?
    } else {
        2048
    };

    let mode = if let Some(m_expr) = kvs.get("mode") {
        let m_xs = m_expr.as_list().ok_or_else(|| {
            anyhow!(
                "{} :mode must be (:extend-width N) or (:overlay-scope [:null-dim N])",
                m_expr.span
            )
        })?;
        match m_xs.first().and_then(|x| x.as_kw()) {
            Some("extend-width") => {
                let ext_dim = if m_xs.len() == 1 {
                    0usize
                } else if m_xs.len() == 2 {
                    if m_xs[1].as_kw() == Some("auto") || m_xs[1].as_sym() == Some("auto") {
                        0usize
                    } else {
                        parse_nonneg_usize(&m_xs[1], ":extend-width")?
                    }
                } else {
                    bail!(
                        "{} expected (:extend-width N) or (:extend-width :auto)",
                        m_expr.span
                    );
                };
                GraftMemoryMode::ExtendWidth { ext_dim }
            }
            Some("schur-inplace") => {
                let guest_dim = if m_xs.len() == 1 {
                    0
                } else if m_xs.len() == 2 {
                    if m_xs[1].as_kw() == Some("auto") {
                        0
                    } else {
                        parse_nonneg_usize(&m_xs[1], ":schur-inplace")?
                    }
                } else {
                    bail!(
                        "{} expected (:schur-inplace N) or (:schur-inplace :auto)",
                        m_expr.span
                    );
                };
                GraftMemoryMode::SchurInPlace { guest_dim }
            }
            Some("overlay-scope") => {
                let tail = if m_xs.get(1).and_then(|x| x.as_str()).is_some() {
                    &m_xs[2..]
                } else {
                    &m_xs[1..]
                };
                let null_dim = if tail.len() == 1 && tail[0].as_int().is_some() {
                    parse_pos_usize(&tail[0], ":overlay-scope null_dim")?
                } else {
                    let okvs = parse_checked_kvs(
                        tail,
                        &["null-dim"],
                        ":overlay-scope",
                        &m_expr.span,
                    )?;
                    if let Some(nd_ex) = okvs.get("null-dim") {
                        parse_pos_usize(nd_ex, ":null-dim")?
                    } else {
                        192
                    }
                };
                GraftMemoryMode::OverlayScope { null_dim }
            }
            other => bail!(
                "{} unknown graft memory mode {:?} (expected `:extend-width`, `:schur-inplace`, or `:overlay-scope`)",
                m_expr.span,
                other
            ),
        }
    } else {
        // Principled v0.4 default: Exact Orthogonal Width Extension auto-sized to peak guest columns!
        GraftMemoryMode::ExtendWidth { ext_dim: 0 }
    };

    Ok((
        name,
        GraftTarget {
            host_model,
            host_layers,
            mode,
            max_context,
        },
    ))
}

fn parse_pole_list(expr: &SExpr) -> Result<Vec<String>> {
    let xs = expr
        .as_list()
        .ok_or_else(|| anyhow!("{} expected pole list (...)", expr.span))?;
    let mut poles = Vec::with_capacity(xs.len());
    let mut seen = HashSet::new();
    for x in xs {
        let p = x
            .as_sym()
            .ok_or_else(|| anyhow!("{} pole name must be symbol", x.span))?
            .to_string();
        if p == "_" || p == "Nothing" || p == "Just" {
            bail!(
                "{} '{}' is a reserved pattern keyword and cannot be a pole name",
                x.span,
                p
            );
        }
        if !seen.insert(p.clone()) {
            bail!("{} duplicate pole '{}'", x.span, p);
        }
        poles.push(p);
    }
    Ok(poles)
}

fn parse_and_verify_chart(head: &str, xs: &[SExpr], sp: &Span) -> Result<ChartDecl> {
    let name = xs
        .get(1)
        .and_then(|x| x.as_sym())
        .ok_or_else(|| anyhow!("{} chart name must be symbol", sp))?
        .to_string();

    match head {
        "defsimplex" => {
            if xs.len() != 3 {
                bail!("{} (defsimplex Name (Pole1 Pole2 ...))", sp);
            }
            let poles = parse_pole_list(&xs[2])?;
            if poles.len() < 2 {
                bail!("{} defsimplex '{}' requires >= 2 poles", sp, name);
            }
            let k = poles.len();
            let worst_cos = -1.0 / ((k - 1) as f64);
            Ok(ChartDecl {
                name,
                geom: ChartGeometry::Simplex { poles },
                intrinsic_dim: k - 1,
                worst_rival_cos: worst_cos,
                span: sp.clone(),
            })
        }
        "defpolytope" => {
            if xs.len() < 4 {
                bail!(
                    "{} (defpolytope Name (:dim d) (Poles...) (:cluster corr (A B))...)",
                    sp
                );
            }
            let opts = xs[2]
                .as_list()
                .ok_or_else(|| anyhow!("{} expected (:dim d)", xs[2].span))?;
            let kvs = parse_checked_kvs(opts, &["dim"], "defpolytope", &xs[2].span)?;
            let dim_ex = kvs
                .get("dim")
                .copied()
                .ok_or_else(|| anyhow!("{} defpolytope requires (:dim d)", sp))?;
            let dim = parse_pos_usize(dim_ex, ":dim")?;
            let poles = parse_pole_list(&xs[3])?;
            if poles.len() < 2 {
                bail!("{} defpolytope '{}' requires >= 2 poles", sp, name);
            }
            let k = poles.len();
            let base_off = -1.0 / ((k - 1) as f64);
            let mut g = vec![base_off; k * k];
            for i in 0..k {
                g[i * k + i] = 1.0;
            }
            let mut clusters = Vec::new();
            for c_expr in &xs[4..] {
                let c_xs = c_expr
                    .as_list()
                    .ok_or_else(|| anyhow!("{} cluster spec must be list", c_expr.span))?;
                if c_xs.first().and_then(|x| x.as_kw()) != Some("cluster") || c_xs.len() != 3 {
                    bail!(
                        "{} expected (:cluster corr (PoleA PoleB ...))",
                        c_expr.span
                    );
                }
                let corr = c_xs[1].as_float().ok_or_else(|| {
                    anyhow!("{} cluster correlation must be float", c_xs[1].span)
                })?;
                if !corr.is_finite() || !(-0.99..=0.92).contains(&corr) {
                    bail!(
                        "{} cluster correlation {} out of [-0.99, 0.92]",
                        c_xs[1].span,
                        corr
                    );
                }
                let members = parse_pole_list(&c_xs[2])?;
                if members.len() < 2 {
                    bail!("{} :cluster requires >= 2 poles", c_xs[2].span);
                }
                let mut idxs = Vec::with_capacity(members.len());
                for m in &members {
                    let idx = poles.iter().position(|p| p == m).ok_or_else(|| {
                        let hint = did_you_mean(m, poles.iter().map(|p| p.as_str()));
                        anyhow!("{} unknown pole '{}' in cluster{}", c_xs[2].span, m, hint)
                    })?;
                    idxs.push(idx);
                }
                for a in 0..idxs.len() {
                    for b in (a + 1)..idxs.len() {
                        g[idxs[a] * k + idxs[b]] = corr;
                        g[idxs[b] * k + idxs[a]] = corr;
                    }
                }
                clusters.push((corr, members));
            }
            let (evals, _) = sym_eigh_f64(&g, k)?;
            let min_ev = evals.iter().copied().fold(f64::INFINITY, f64::min);
            if min_ev < -1e-4 {
                bail!(
                    "{} NonPSDPolytopeError on '{}': target Gram matrix has negative eigenvalue {:.5} < 0",
                    sp,
                    name,
                    min_ev
                );
            }
            let mut cd = ChartDecl {
                name: name.clone(),
                geom: ChartGeometry::Polytope {
                    dim,
                    poles,
                    clusters,
                },
                intrinsic_dim: dim,
                worst_rival_cos: base_off,
                span: sp.clone(),
            };
            let realized_cb = ChartCodebook::build(&cd)?;
            let realized_cos = realized_cb.realized_max_rival_cos();
            if realized_cos > 0.92 {
                bail!(
                    "{} PolytopeRankCollapseError on '{}': projecting {} poles into :dim {} collapsed two distinct poles to cosine {:.4} > 0.92! Increase :dim.",
                    sp,
                    name,
                    k,
                    dim,
                    realized_cos
                );
            }
            cd.worst_rival_cos = realized_cos;
            Ok(cd)
        }
        "defcycle" => {
            if xs.len() != 4 {
                bail!("{} (defcycle Name (:periods (T1 ...)) (Poles...))", sp);
            }
            let opts = xs[2]
                .as_list()
                .ok_or_else(|| anyhow!("{} expected (:periods (...))", xs[2].span))?;
            let kvs = parse_checked_kvs(opts, &["periods"], "defcycle", &xs[2].span)?;
            let p_list = kvs
                .get("periods")
                .and_then(|x| x.as_list())
                .ok_or_else(|| anyhow!("{} defcycle requires :periods (...)", sp))?;
            if p_list.is_empty() {
                bail!("{} defcycle :periods (...) cannot be empty", sp);
            }
            let mut periods = Vec::with_capacity(p_list.len());
            for pe in p_list {
                let pv = parse_pos_usize(pe, "cycle period")?;
                if pv < 2 {
                    bail!("{} period must be >= 2", pe.span);
                }
                periods.push(pv);
            }
            let poles = parse_pole_list(&xs[3])?;
            if poles.len() < 2 {
                bail!("{} defcycle '{}' requires >= 2 poles", sp, name);
            }
            let mut cd = ChartDecl {
                name: name.clone(),
                geom: ChartGeometry::Cycle {
                    periods: periods.clone(),
                    poles: poles.clone(),
                },
                intrinsic_dim: 2 * periods.len(),
                worst_rival_cos: 0.0,
                span: sp.clone(),
            };
            let realized_cb = ChartCodebook::build(&cd)?;
            let realized_cos = realized_cb.realized_max_rival_cos();
            if realized_cos > 0.92 {
                bail!(
                    "{} CyclePeriodAliasingError on '{}': {} poles under :periods {:?} alias to cosine {:.4} > 0.92!",
                    sp,
                    name,
                    poles.len(),
                    periods,
                    realized_cos
                );
            }
            cd.worst_rival_cos = realized_cos;
            Ok(cd)
        }
        "defscalar" => {
            if xs.len() != 3 {
                bail!("{} (defscalar Name (:lo a :hi b))", sp);
            }
            let opts = xs[2]
                .as_list()
                .ok_or_else(|| anyhow!("{} (defscalar Name (:lo a :hi b))", sp))?;
            let kvs = parse_checked_kvs(opts, &["lo", "hi"], "defscalar", &xs[2].span)?;
            let lo = match kvs.get("lo") {
                Some(ex) => ex
                    .as_float()
                    .ok_or_else(|| anyhow!("{} :lo must be number", ex.span))?,
                None => 0.0,
            };
            let hi = match kvs.get("hi") {
                Some(ex) => ex
                    .as_float()
                    .ok_or_else(|| anyhow!("{} :hi must be number", ex.span))?,
                None => 1.0,
            };
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                bail!(
                    "{} ScalarBoundsError on '{}': requires finite :lo < :hi (got [{}, {}])",
                    sp,
                    name,
                    lo,
                    hi
                );
            }
            Ok(ChartDecl {
                name,
                geom: ChartGeometry::Scalar { lo, hi },
                intrinsic_dim: 1,
                worst_rival_cos: 0.0,
                span: sp.clone(),
            })
        }
        "defenum" => {
            if xs.len() != 4 {
                bail!(
                    "{} (defenum Name (:max-entries N :min-margin mu) (Poles...))",
                    sp
                );
            }
            let opts = xs[2]
                .as_list()
                .ok_or_else(|| anyhow!("{} expected (:max-entries ...)", xs[2].span))?;
            let kvs = parse_checked_kvs(
                opts,
                &["max-entries", "min-margin"],
                "defenum",
                &xs[2].span,
            )?;
            let max_entries = match kvs.get("max-entries") {
                Some(ex) => parse_pos_usize(ex, ":max-entries")?,
                None => 64,
            };
            let min_margin = match kvs.get("min-margin") {
                Some(ex) => ex
                    .as_float()
                    .ok_or_else(|| anyhow!("{} :min-margin must be float", ex.span))?,
                None => 0.35,
            };
            if !min_margin.is_finite() || !(0.05..=0.90).contains(&min_margin) {
                bail!(
                    "{} defenum '{}' :min-margin {} must lie in [0.05, 0.90]",
                    sp,
                    name,
                    min_margin
                );
            }
            let poles = parse_pole_list(&xs[3])?;
            if poles.len() < 2 {
                bail!("{} defenum '{}' requires >= 2 poles", sp, name);
            }
            if poles.len() > max_entries {
                bail!(
                    "{} defenum '{}' has {} symbols > :max-entries {}",
                    sp,
                    name,
                    poles.len(),
                    max_entries
                );
            }
            let max_coh = (1.0 - 1.4 * min_margin).clamp(0.15, 0.55);
            let jl_dim = if poles.len() <= 32 {
                poles.len().max(8)
            } else {
                (((4.0 * (max_entries as f64).ln()) / (max_coh * max_coh)).ceil() as usize)
                    .clamp(16, 64)
            };
            let mut cd = ChartDecl {
                name: name.clone(),
                geom: ChartGeometry::EnumJL {
                    max_entries,
                    min_margin,
                    poles,
                },
                intrinsic_dim: jl_dim,
                worst_rival_cos: 0.0,
                span: sp.clone(),
            };
            let realized_cb = ChartCodebook::build(&cd)?;
            let realized_cos = realized_cb.realized_max_rival_cos();
            if realized_cos > 0.92 {
                bail!(
                    "{} EnumCoherenceCollapseError on '{}': realized max rival cosine {:.4} > 0.92",
                    sp,
                    name,
                    realized_cos
                );
            }
            cd.worst_rival_cos = realized_cos;
            Ok(cd)
        }
        "defsymbol" => {
            if xs.len() != 3 {
                bail!("{} (defsymbol Name (:dim d))", sp);
            }
            let opts = xs[2]
                .as_list()
                .ok_or_else(|| anyhow!("{} (defsymbol Name (:dim d))", sp))?;
            let kvs = parse_checked_kvs(opts, &["dim"], "defsymbol", &xs[2].span)?;
            let dim = match kvs.get("dim") {
                Some(ex) => parse_pos_usize(ex, ":dim")?,
                None => 16,
            };
            if !(2..=64).contains(&dim) {
                bail!("{} defsymbol :dim must lie in 2..=64 (got {})", sp, dim);
            }
            Ok(ChartDecl {
                name,
                geom: ChartGeometry::SymbolForall { dim },
                intrinsic_dim: dim,
                worst_rival_cos: 0.35,
                span: sp.clone(),
            })
        }
        _ => unreachable!(),
    }
}

fn parse_physical_span_ref(
    expr: &SExpr,
    atlas_map: &HashMap<String, PathBuf>,
) -> Result<PhysicalSpanRef> {
    let xs = expr.as_list().ok_or_else(|| {
        anyhow!(
            "{} :in-span expects (:atlas AtlasId \"tensor_key\" ...)",
            expr.span
        )
    })?;
    let body = if xs.first().and_then(|x| x.as_kw()) == Some("in-span") {
        &xs[1..]
    } else {
        xs
    };
    if body.len() < 3 || body[0].as_kw() != Some("atlas") {
        bail!(
            "{} :in-span expects (:atlas AtlasId \"tensor_key\" [:reader \"...\" :threshold \"...\"])",
            expr.span
        );
    }
    let atlas_name = body[1]
        .as_sym()
        .ok_or_else(|| anyhow!("{} :atlas expects AtlasId symbol", body[1].span))?
        .to_string();
    if !atlas_map.contains_key(&atlas_name) {
        let hint = did_you_mean(&atlas_name, atlas_map.keys().map(|s| s.as_str()));
        bail!(
            "{} :in-span references undeclared atlas '{}'{} (declare `(defatlas {} \"...\")`)",
            body[1].span,
            atlas_name,
            hint,
            atlas_name
        );
    }

    let (tensor_name, kw_tail) = if let Some(pos_t) = body[2].as_str() {
        (pos_t.to_string(), &body[3..])
    } else {
        let kvs = parse_checked_kvs(
            &body[2..],
            &["tensor", "reader", "threshold"],
            ":in-span",
            &expr.span,
        )?;
        let t = kvs
            .get("tensor")
            .and_then(|x| x.as_str())
            .ok_or_else(|| anyhow!("{} :in-span missing tensor key string", expr.span))?
            .to_string();
        let dual_reader_tensor = match kvs.get("reader") {
            Some(ex) => Some(
                ex.as_str()
                    .ok_or_else(|| anyhow!("{} :reader must be string", ex.span))?
                    .to_string(),
            ),
            None => None,
        };
        let threshold_tensor = match kvs.get("threshold") {
            Some(ex) => Some(
                ex.as_str()
                    .ok_or_else(|| anyhow!("{} :threshold must be string", ex.span))?
                    .to_string(),
            ),
            None => None,
        };
        return Ok(PhysicalSpanRef {
            atlas_name,
            tensor_name: t,
            dual_reader_tensor,
            threshold_tensor,
        });
    };

    let kvs = parse_checked_kvs(kw_tail, &["reader", "threshold"], ":in-span", &expr.span)?;
    let dual_reader_tensor = match kvs.get("reader") {
        Some(ex) => Some(
            ex.as_str()
                .ok_or_else(|| anyhow!("{} :reader must be string", ex.span))?
                .to_string(),
        ),
        None => None,
    };
    let threshold_tensor = match kvs.get("threshold") {
        Some(ex) => Some(
            ex.as_str()
                .ok_or_else(|| anyhow!("{} :threshold must be string", ex.span))?
                .to_string(),
        ),
        None => None,
    };

    Ok(PhysicalSpanRef {
        atlas_name,
        tensor_name,
        dual_reader_tensor,
        threshold_tensor,
    })
}

fn parse_slot_decl(
    form: &SExpr,
    chart_map: &HashMap<String, ChartDecl>,
    atlas_map: &HashMap<String, PathBuf>,
) -> Result<SlotDecl> {
    let xs = form
        .as_list()
        .ok_or_else(|| anyhow!("{} schema slot must be (req|opt name Chart ...)", form.span))?;
    if xs.len() < 3 {
        bail!("{} expected (req|opt slotName ChartName ...)", form.span);
    }
    let is_optional = match xs[0].as_sym() {
        Some("req") => false,
        Some("opt") => true,
        other => bail!("{} expected 'req' or 'opt', got {:?}", xs[0].span, other),
    };
    let name = xs[1]
        .as_sym()
        .ok_or_else(|| anyhow!("{} slot name must be symbol", xs[1].span))?
        .to_string();
    let chart_name = xs[2]
        .as_sym()
        .ok_or_else(|| anyhow!("{} chart name must be symbol", xs[2].span))?
        .to_string();
    if !chart_map.contains_key(&chart_name) {
        let hint = did_you_mean(&chart_name, chart_map.keys().map(|s| s.as_str()));
        bail!(
            "{} unknown chart '{}' on slot '{}'{}",
            xs[2].span,
            chart_name,
            name,
            hint
        );
    }

    let kvs = parse_checked_kvs(
        &xs[3..],
        &["gain", "when", "in-span"],
        "defschema slot",
        &form.span,
    )?;
    let gain = if let Some(g_ex) = kvs.get("gain") {
        let gv = g_ex
            .as_float()
            .ok_or_else(|| anyhow!("{} :gain must be positive number", g_ex.span))?
            as f32;
        if !gv.is_finite() || gv <= 0.0 {
            bail!("{} :gain must be finite and > 0.0", g_ex.span);
        }
        gv
    } else {
        1.0
    };
    let when_fiber = if let Some(w_expr) = kvs.get("when") {
        if !is_optional {
            bail!(
                "{} dependent fiber slot '{}' with `:when` must be declared `opt`, not `req`",
                w_expr.span,
                name
            );
        }
        let w_xs = w_expr
            .as_list()
            .ok_or_else(|| anyhow!("{} :when expects (pole= parentSlot Pole)", w_expr.span))?;
        if w_xs.len() != 3 || w_xs[0].as_sym() != Some("pole=") {
            bail!("{} :when expects (pole= parentSlot Pole)", w_expr.span);
        }
        let ps = w_xs[1]
            .as_sym()
            .ok_or_else(|| anyhow!("{} parentSlot must be symbol", w_xs[1].span))?
            .to_string();
        let pp = w_xs[2]
            .as_sym()
            .ok_or_else(|| anyhow!("{} parentPole must be symbol", w_xs[2].span))?
            .to_string();
        Some(DependentFiberCond {
            parent_slot: ps,
            parent_pole: pp,
        })
    } else {
        None
    };
    let pinned_span = if let Some(in_sp) = kvs.get("in-span") {
        Some(parse_physical_span_ref(in_sp, atlas_map)?)
    } else {
        None
    };

    Ok(SlotDecl {
        name,
        chart_name,
        is_optional,
        gain,
        when_fiber,
        pinned_span,
        is_attn_raw_shadow: false,
        span: form.span.clone(),
    })
}

fn parse_vocab_slot_inits(
    expr: &SExpr,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
) -> Result<Vec<(String, VocabSlotInit)>> {
    let pairs = expr
        .as_list()
        .ok_or_else(|| anyhow!("{} expected ((slot initVal) ...)", expr.span))?;
    let mut out = Vec::with_capacity(pairs.len());
    let mut seen = HashSet::new();
    for p in pairs {
        let xs = p
            .as_list()
            .ok_or_else(|| anyhow!("{} expected (slot initVal)", p.span))?;
        if xs.len() != 2 {
            bail!("{} expected (slot initVal)", p.span);
        }
        let s_nm = xs[0]
            .as_sym()
            .ok_or_else(|| anyhow!("{} slot must be symbol", xs[0].span))?
            .to_string();
        if !seen.insert(s_nm.clone()) {
            bail!("{} duplicate slot '{}' in vocab init list", xs[0].span, s_nm);
        }
        let sd = slot_map.get(&s_nm).ok_or_else(|| {
            let hint = did_you_mean(&s_nm, slot_map.keys().map(|s| s.as_str()));
            anyhow!("{} unknown slot '{}' in defvocab{}", xs[0].span, s_nm, hint)
        })?;
        let ch = &chart_map[&sd.chart_name];
        let val_init = if let Some(pole_s) = xs[1].as_sym() {
            if !ch.poles().contains(&pole_s.to_string()) {
                let hint = did_you_mean(pole_s, ch.poles().iter().map(|s| s.as_str()));
                bail!(
                    "{} invalid pole '{}' for chart '{}' on slot '{}'{}",
                    xs[1].span,
                    pole_s,
                    ch.name,
                    s_nm,
                    hint
                );
            }
            VocabSlotInit::Pole(pole_s.to_string())
        } else if let Some(fv) = xs[1].as_float() {
            let (lo, hi) = match ch.geom {
                ChartGeometry::Scalar { lo, hi } => (lo, hi),
                _ => bail!(
                    "{} numeric scalar init on non-scalar chart '{}'",
                    xs[1].span,
                    ch.name
                ),
            };
            if !fv.is_finite() || fv < lo || fv > hi {
                bail!(
                    "{} scalar init {} out of declared [{}, {}] bounds of '{}'",
                    xs[1].span,
                    fv,
                    lo,
                    hi,
                    ch.name
                );
            }
            VocabSlotInit::Scalar(fv as f32)
        } else if let Some(l) = xs[1].as_list() {
            if l.len() == 2 && l[0].as_sym() == Some("@sym") {
                if !matches!(ch.geom, ChartGeometry::SymbolForall { .. }) {
                    bail!(
                        "{} (@sym ...) init requires defsymbol chart, found '{}'",
                        xs[1].span,
                        ch.name
                    );
                }
                let lit = l[1]
                    .as_str()
                    .ok_or_else(|| anyhow!("{} (@sym \"name\") expects string", l[1].span))?;
                VocabSlotInit::SymbolLit(lit.to_string())
            } else {
                bail!("{} invalid vocab slot init", xs[1].span);
            }
        } else {
            bail!("{} invalid vocab slot init", xs[1].span);
        };
        out.push((s_nm, val_init));
    }
    Ok(out)
}

fn parse_defvocab(
    xs: &[SExpr],
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
    sp: &Span,
) -> Result<VocabDecl> {
    if xs.len() < 3 {
        bail!(
            "{} (defvocab (:bos \"<bos>\" :default (...)) ((\"tok\"...) ((slot Val)...))...)",
            sp
        );
    }
    let hdr = xs[1]
        .as_list()
        .ok_or_else(|| anyhow!("{} defvocab header must be list", xs[1].span))?;
    let kvs = parse_checked_kvs(hdr, &["bos", "default"], "defvocab", &xs[1].span)?;
    let bos_token = match kvs.get("bos") {
        Some(ex) => ex
            .as_str()
            .ok_or_else(|| anyhow!("{} :bos must be string", ex.span))?
            .to_string(),
        None => "<bos>".to_string(),
    };
    let default_inits = if let Some(d_ex) = kvs.get("default") {
        parse_vocab_slot_inits(d_ex, chart_map, slot_map)?
    } else {
        Vec::new()
    };

    let mut entries = Vec::new();
    let mut seen_surfaces: HashSet<String> = HashSet::new();
    seen_surfaces.insert(bos_token.clone());

    for item in &xs[2..] {
        let l = item.as_list().ok_or_else(|| {
            anyhow!(
                "{} defvocab entry must be ((toks...) ((slot Val)...))",
                item.span
            )
        })?;
        if l.len() != 2 {
            bail!("{} defvocab entry must have 2 elements", item.span);
        }
        let surfs: Vec<(String, Span)> = if let Some(s) = l[0].as_str() {
            vec![(s.to_string(), l[0].span.clone())]
        } else {
            let sl = l[0].as_list().ok_or_else(|| {
                anyhow!(
                    "{} expected token string or list of token strings",
                    l[0].span
                )
            })?;
            sl.iter()
                .map(|x| {
                    x.as_str()
                        .ok_or_else(|| anyhow!("{} token surface must be string", x.span))
                        .map(|s| (s.to_string(), x.span.clone()))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let overrides = parse_vocab_slot_inits(&l[1], chart_map, slot_map)?;
        for (surf, s_sp) in surfs {
            if !seen_surfaces.insert(surf.clone()) {
                bail!("{} duplicate token '{}' in defvocab", s_sp, surf);
            }
            let mut merged = default_inits.clone();
            for (os, ov) in &overrides {
                if let Some(pos) = merged.iter().position(|(ms, _)| ms == os) {
                    merged[pos] = (os.clone(), ov.clone());
                } else {
                    merged.push((os.clone(), ov.clone()));
                }
            }
            entries.push(VocabEntryDecl {
                surface: surf,
                inits: merged,
            });
        }
    }

    Ok(VocabDecl {
        bos_token,
        default_inits,
        entries,
        span: sp.clone(),
    })
}

fn parse_unembed_spec(
    form: &SExpr,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
) -> Result<UnembedSpec> {
    let xs = form
        .as_list()
        .ok_or_else(|| anyhow!("{} defunembed clause must be list", form.span))?;
    if xs.len() < 3 {
        bail!(
            "{} defunembed clause expects (:slot slotName [:scale S] ((Pole \"tok\")...))",
            form.span
        );
    }
    let kvs = parse_checked_kvs(
        &xs[..xs.len() - 1],
        &["slot", "scale"],
        "defunembed",
        &form.span,
    )?;
    let slot_ex = kvs
        .get("slot")
        .copied()
        .ok_or_else(|| anyhow!("{} defunembed clause requires `:slot slotName`", form.span))?;
    let slot = slot_ex
        .as_sym()
        .ok_or_else(|| anyhow!("{} :slot expects symbol", slot_ex.span))?
        .to_string();
    let sd = slot_map.get(&slot).ok_or_else(|| {
        let hint = did_you_mean(&slot, slot_map.keys().map(|s| s.as_str()));
        anyhow!("{} unknown slot '{}' in defunembed{}", slot_ex.span, slot, hint)
    })?;
    let ch = &chart_map[&sd.chart_name];
    if matches!(ch.geom, ChartGeometry::SymbolForall { .. }) {
        bail!(
            "{} ReynoldsParametricityError: runtime polymorphic defsymbol '{}' cannot be unembedded to static vocabulary tokens!",
            form.span,
            ch.name
        );
    }
    let scale = match kvs.get("scale") {
        Some(ex) => {
            let v = ex
                .as_float()
                .ok_or_else(|| anyhow!("{} :scale must be number", ex.span))?
                as f32;
            if !v.is_finite() || v <= 0.0 {
                bail!("{} :scale must be > 0.0", ex.span);
            }
            v
        }
        None => 24.0,
    };
    let map_list = xs[xs.len() - 1]
        .as_list()
        .ok_or_else(|| anyhow!("{} defunembed expects mapping list at end", form.span))?;
    if map_list.is_empty() {
        bail!("{} defunembed mapping list cannot be empty", form.span);
    }

    if let ChartGeometry::Scalar { lo, hi } = ch.geom {
        let mut anchors = Vec::with_capacity(map_list.len());
        for m in map_list {
            let ml = m
                .as_list()
                .ok_or_else(|| anyhow!("{} expected (anchorFloat \"tok\")", m.span))?;
            if ml.len() != 2 {
                bail!("{} expected (anchorFloat \"tok\")", m.span);
            }
            let av = ml[0]
                .as_float()
                .ok_or_else(|| anyhow!("{} anchor must be number", ml[0].span))?;
            if !av.is_finite() || av < lo || av > hi {
                bail!(
                    "{} scalar unembed anchor {} outside chart '{}' bounds [{}, {}]",
                    ml[0].span,
                    av,
                    ch.name,
                    lo,
                    hi
                );
            }
            let ts = ml[1]
                .as_str()
                .ok_or_else(|| anyhow!("{} token must be string", ml[1].span))?
                .to_string();
            anchors.push((av as f32, ts));
        }
        Ok(UnembedSpec::ScalarBuckets {
            slot,
            scale,
            anchors,
        })
    } else {
        let mut pole_to_tok = Vec::with_capacity(map_list.len());
        for m in map_list {
            let ml = m
                .as_list()
                .ok_or_else(|| anyhow!("{} expected (Pole \"tok\")", m.span))?;
            if ml.len() != 2 {
                bail!("{} expected (Pole \"tok\")", m.span);
            }
            let pl = ml[0]
                .as_sym()
                .ok_or_else(|| anyhow!("{} pole must be symbol", ml[0].span))?
                .to_string();
            if !ch.poles().contains(&pl) {
                let hint = did_you_mean(&pl, ch.poles().iter().map(|s| s.as_str()));
                bail!(
                    "{} pole '{}' not in chart '{}'{}",
                    ml[0].span,
                    pl,
                    ch.name,
                    hint
                );
            }
            let ts = ml[1]
                .as_str()
                .ok_or_else(|| anyhow!("{} token must be string", ml[1].span))?
                .to_string();
            pole_to_tok.push((pl, ts));
        }
        Ok(UnembedSpec::PoleTokens {
            slot,
            scale,
            pole_to_tok,
        })
    }
}

fn validate_discrete_table_chart(ch: &ChartDecl, role: &str, sp: &Span) -> Result<()> {
    match ch.geom {
        ChartGeometry::SymbolForall { .. } => bail!(
            "{} ReynoldsParametricityError: runtime polymorphic defsymbol '{}' cannot be used as a static deftable {}!",
            sp,
            ch.name,
            role
        ),
        ChartGeometry::Scalar { .. } => bail!(
            "{} TypeMismatch: continuous defscalar '{}' cannot be used as a discrete deftable {} (use `slide` or `spline`)!",
            sp,
            ch.name,
            role
        ),
        _ => Ok(()),
    }
}

fn parse_key_col_spec(expr: &SExpr, chart_map: &HashMap<String, ChartDecl>) -> Result<KeyColSpec> {
    if let Some(ch_nm) = expr.as_sym() {
        let ch = chart_map.get(ch_nm).ok_or_else(|| {
            let hint = did_you_mean(ch_nm, chart_map.keys().map(|s| s.as_str()));
            anyhow!("{} unknown key chart '{}'{}", expr.span, ch_nm, hint)
        })?;
        validate_discrete_table_chart(ch, "key", &expr.span)?;
        return Ok(KeyColSpec {
            chart_name: ch_nm.to_string(),
            is_maybe: false,
        });
    }
    if let Some(xs) = expr.as_list() {
        if xs.len() == 2 && xs[0].as_sym() == Some("Maybe") {
            let ch_nm = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} Maybe expects chart name", xs[1].span))?;
            let ch = chart_map.get(ch_nm).ok_or_else(|| {
                let hint = did_you_mean(ch_nm, chart_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown key chart '{}'{}", xs[1].span, ch_nm, hint)
            })?;
            validate_discrete_table_chart(ch, "key", &xs[1].span)?;
            return Ok(KeyColSpec {
                chart_name: ch_nm.to_string(),
                is_maybe: true,
            });
        }
    }
    bail!("{} invalid key type specification", expr.span)
}

fn table_keys_overlap(a: &[TableKeyPat], b: &[TableKeyPat]) -> bool {
    a.iter().zip(b.iter()).all(|(ka, kb)| {
        matches!(ka, TableKeyPat::Wildcard)
            || matches!(kb, TableKeyPat::Wildcard)
            || ka == kb
    })
}

fn parse_and_verify_table(
    head: &str,
    xs: &[SExpr],
    chart_map: &HashMap<String, ChartDecl>,
    source_dir: &Path,
    sp: &Span,
) -> Result<TableDecl> {
    if xs.len() < 4 {
        bail!("{} ({} Name (:key ... :val ...) rows...)", sp, head);
    }
    let name = xs[1]
        .as_sym()
        .ok_or_else(|| anyhow!("{} table name must be symbol", xs[1].span))?
        .to_string();
    let hdr = xs[2]
        .as_list()
        .ok_or_else(|| anyhow!("{} table header must be list", xs[2].span))?;
    let kvs = parse_checked_kvs(
        hdr,
        &[
            "key",
            "val",
            "max-entries",
            "min-margin",
            "max-error",
            "neurons",
        ],
        "deftable",
        &xs[2].span,
    )?;

    let key_spec_expr = kvs
        .get("key")
        .copied()
        .ok_or_else(|| anyhow!("{} table '{}' missing :key", sp, name))?;
    let key_cols: Vec<KeyColSpec> = if key_spec_expr.as_sym().is_some()
        || key_spec_expr
            .as_list()
            .is_some_and(|l| l.len() == 2 && l[0].as_sym() == Some("Maybe"))
    {
        vec![parse_key_col_spec(key_spec_expr, chart_map)?]
    } else {
        let ks = key_spec_expr
            .as_list()
            .ok_or_else(|| anyhow!("{} invalid :key list", key_spec_expr.span))?;
        if ks.is_empty() {
            bail!("{} :key list cannot be empty", key_spec_expr.span);
        }
        ks.iter()
            .map(|k| parse_key_col_spec(k, chart_map))
            .collect::<Result<Vec<_>>>()?
    };

    let val_expr = kvs
        .get("val")
        .copied()
        .ok_or_else(|| anyhow!("{} table '{}' missing :val", sp, name))?;
    let (val_chart, val_is_maybe) = if let Some(s) = val_expr.as_sym() {
        (s.to_string(), false)
    } else if let Some(l) = val_expr.as_list() {
        if l.len() == 2 && l[0].as_sym() == Some("Maybe") {
            (
                l[1].as_sym()
                    .ok_or_else(|| anyhow!("{} invalid Maybe val chart", l[1].span))?
                    .to_string(),
                true,
            )
        } else {
            bail!("{} invalid :val type", val_expr.span);
        }
    } else {
        bail!("{} invalid :val type", val_expr.span);
    };
    let val_cd = chart_map.get(&val_chart).ok_or_else(|| {
        let hint = did_you_mean(&val_chart, chart_map.keys().map(|s| s.as_str()));
        anyhow!("{} unknown :val chart '{}'{}", val_expr.span, val_chart, hint)
    })?;
    validate_discrete_table_chart(val_cd, "value", &val_expr.span)?;

    let max_entries = match kvs.get("max-entries") {
        Some(ex) => parse_pos_usize(ex, ":max-entries")?,
        None => 512,
    };
    let min_margin = match kvs.get("min-margin") {
        Some(ex) => ex
            .as_float()
            .ok_or_else(|| anyhow!("{} :min-margin must be float", ex.span))?,
        None => 0.25,
    };
    let max_error = match kvs.get("max-error") {
        Some(ex) => ex
            .as_float()
            .ok_or_else(|| anyhow!("{} :max-error must be float", ex.span))?,
        None => 0.15,
    };
    if !max_error.is_finite() || max_error <= 0.0 {
        bail!("{} :max-error must be finite and > 0.0", sp);
    }
    let neurons = match kvs.get("neurons") {
        Some(ex) => Some(parse_pos_usize(ex, ":neurons")?),
        None => None,
    };

    let mut rows = Vec::new();
    if head == "deftable-file" {
        if xs.len() != 4 {
            bail!(
                "{} (deftable-file Name (:key ... :val ...) \"path.json\")",
                sp
            );
        }
        let rel = xs[3].as_str().ok_or_else(|| {
            anyhow!(
                "{} deftable-file expects JSON file path string",
                xs[3].span
            )
        })?;
        let p = source_dir.join(rel);
        let raw_json: Vec<ExternalTableRowJson> = serde_json::from_slice(
            &std::fs::read(&p)
                .map_err(|e| anyhow!("{} reading table file {:?}: {}", xs[3].span, p, e))?,
        )
        .map_err(|e| anyhow!("{} parsing table file {:?}: {}", xs[3].span, p, e))?;
        for rj in raw_json {
            if rj.key.len() != key_cols.len() {
                bail!(
                    "{} row key length {} != expected {} in {:?}",
                    sp,
                    rj.key.len(),
                    key_cols.len(),
                    p
                );
            }
            let keys = rj
                .key
                .into_iter()
                .map(|ko| match ko.as_deref() {
                    None | Some("Nothing") => TableKeyPat::Empty,
                    Some("_") => TableKeyPat::Wildcard,
                    Some(s) => TableKeyPat::Pole(s.to_string()),
                })
                .collect();
            rows.push(TableRow { keys, val: rj.val });
        }
    } else {
        for r_expr in &xs[3..] {
            parse_inline_table_row(r_expr, &key_cols, &mut rows)?;
        }
    }

    if rows.len() > max_entries {
        bail!(
            "{} table '{}' has {} rows > :max-entries {} contract!",
            sp,
            name,
            rows.len(),
            max_entries
        );
    }

    let v_poles = val_cd.poles();
    for r in &rows {
        for (ci, k_pat) in r.keys.iter().enumerate() {
            match k_pat {
                TableKeyPat::Wildcard => {}
                TableKeyPat::Empty => {
                    if !key_cols[ci].is_maybe {
                        bail!(
                            "{} Nothing key in non-Maybe column {} of '{}'",
                            sp,
                            ci,
                            name
                        );
                    }
                }
                TableKeyPat::Pole(kp) => {
                    let k_ch = &chart_map[&key_cols[ci].chart_name];
                    if !k_ch.poles().contains(kp) {
                        let hint = did_you_mean(kp, k_ch.poles().iter().map(|s| s.as_str()));
                        bail!(
                            "{} invalid key pole '{}' for chart '{}' in table '{}'{}",
                            sp,
                            kp,
                            k_ch.name,
                            name,
                            hint
                        );
                    }
                }
            }
        }
        match &r.val {
            Some(vp) => {
                if !v_poles.contains(vp) {
                    let hint = did_you_mean(vp, v_poles.iter().map(|s| s.as_str()));
                    bail!(
                        "{} invalid value pole '{}' for chart '{}' in table '{}'{}",
                        sp,
                        vp,
                        val_chart,
                        name,
                        hint
                    );
                }
            }
            None => {
                if !val_is_maybe {
                    bail!(
                        "{} table '{}' row produces `Nothing`, which requires `:val (Maybe {})`",
                        sp,
                        name,
                        val_chart
                    );
                }
            }
        }
    }

    // Disjointness verification across active rows (`val.is_some()`):
    // Parallel SwiGLU gates sum over all matching rows, so overlapping patterns cause 2x amplitude / vector collision!
    let active_rows: Vec<(usize, &TableRow)> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.val.is_some())
        .collect();
    for a in 0..active_rows.len() {
        for b in (a + 1)..active_rows.len() {
            if table_keys_overlap(&active_rows[a].1.keys, &active_rows[b].1.keys) {
                bail!(
                    "{} OverlappingTableRowsError in '{}': row #{} ({:?}) and row #{} ({:?}) overlap and would co-fire in parallel SwiGLU gates!",
                    sp,
                    name,
                    active_rows[a].0,
                    active_rows[a].1.keys,
                    active_rows[b].0,
                    active_rows[b].1.keys
                );
            }
        }
    }

    Ok(TableDecl {
        name,
        key_cols,
        val_chart,
        val_is_maybe,
        max_entries,
        min_margin,
        max_error,
        neurons,
        rows,
        verified_tau_k: Vec::new(),
        verified_partial_margin: 0.0,
        span: sp.clone(),
    })
}

fn parse_key_pat_atom(expr: &SExpr) -> Result<TableKeyPat> {
    if let Some(s) = expr.as_sym() {
        if s == "_" {
            return Ok(TableKeyPat::Wildcard);
        }
        if s == "Nothing" {
            return Ok(TableKeyPat::Empty);
        }
        return Ok(TableKeyPat::Pole(s.to_string()));
    }
    if let Some(l) = expr.as_list() {
        if l.len() == 2 && l[0].as_sym() == Some("Just") {
            let p = l[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} Just expects pole symbol", l[1].span))?;
            return Ok(TableKeyPat::Pole(p.to_string()));
        }
    }
    bail!("{} expected pole, `_`, Nothing, or (Just Pole)", expr.span)
}

fn parse_maybe_atom(expr: &SExpr) -> Result<Option<String>> {
    if let Some(s) = expr.as_sym() {
        if s == "Nothing" {
            return Ok(None);
        }
        return Ok(Some(s.to_string()));
    }
    if let Some(l) = expr.as_list() {
        if l.len() == 2 && l[0].as_sym() == Some("Just") {
            let p = l[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} Just expects pole symbol", l[1].span))?;
            return Ok(Some(p.to_string()));
        }
    }
    bail!("{} expected pole, Nothing, or (Just Pole)", expr.span)
}

fn parse_inline_table_row(
    r_expr: &SExpr,
    key_cols: &[KeyColSpec],
    out_rows: &mut Vec<TableRow>,
) -> Result<()> {
    let xs = r_expr
        .as_list()
        .ok_or_else(|| anyhow!("{} table row must be list", r_expr.span))?;
    if xs.len() != 2 {
        bail!(
            "{} table row must be ((k1 k2 ...) val) or (k val)",
            r_expr.span
        );
    }
    let keys = if key_cols.len() == 1
        && (xs[0].as_sym().is_some() || xs[0].head_sym() == Some("Just"))
    {
        vec![parse_key_pat_atom(&xs[0])?]
    } else {
        let kl = xs[0]
            .as_list()
            .ok_or_else(|| anyhow!("{} expected key tuple", xs[0].span))?;
        if kl.len() != key_cols.len() {
            bail!(
                "{} row has {} keys, expected {}",
                xs[0].span,
                kl.len(),
                key_cols.len()
            );
        }
        kl.iter()
            .map(parse_key_pat_atom)
            .collect::<Result<Vec<_>>>()?
    };
    let val = parse_maybe_atom(&xs[1])?;
    out_rows.push(TableRow { keys, val });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parse_at_host_layer(
    xs: &[SExpr],
    chart_map: &HashMap<String, ChartDecl>,
    atlas_map: &HashMap<String, PathBuf>,
    slots: &mut Vec<SlotDecl>,
    slot_map: &mut HashMap<String, SlotDecl>,
    enrich_lex: &mut Vec<EnrichLexDecl>,
    read_local_charts: &mut Vec<ReadLocalChartDecl>,
    sp: &Span,
) -> Result<()> {
    if xs.len() < 3 {
        bail!("{} (at-host-layer L decls...)", sp);
    }
    let hl = parse_nonneg_usize(&xs[1], "host layer")?;

    for item in &xs[2..] {
        let l = item.as_list().ok_or_else(|| {
            anyhow!(
                "{} declaration inside at-host-layer must be list",
                item.span
            )
        })?;
        match l.first().and_then(|x| x.as_sym()) {
            Some("enrich-lex") => {
                if l.len() < 3 {
                    bail!(
                        "{} (enrich-lex \"probe_id\" ((\"lex\" \"donor\")...) ...)",
                        item.span
                    );
                }
                let probe_name = l[1]
                    .as_str()
                    .ok_or_else(|| anyhow!("{} enrich-lex expects probe name string", l[1].span))?
                    .to_string();
                let pairs_expr = l[2]
                    .as_list()
                    .ok_or_else(|| anyhow!("{} enrich-lex expects ((lex donor)...)", l[2].span))?;
                if pairs_expr.is_empty() {
                    bail!("{} enrich-lex bindings list cannot be empty", l[2].span);
                }
                let mut bindings = Vec::with_capacity(pairs_expr.len());
                for pe in pairs_expr {
                    let pl = pe
                        .as_list()
                        .ok_or_else(|| anyhow!("{} expected (\"lex\" \"donor\")", pe.span))?;
                    if pl.len() != 2 {
                        bail!("{} expected (\"lex\" \"donor\")", pe.span);
                    }
                    bindings.push((
                        pl[0]
                            .as_str()
                            .ok_or_else(|| anyhow!("{} expected string", pl[0].span))?
                            .to_string(),
                        pl[1]
                            .as_str()
                            .ok_or_else(|| anyhow!("{} expected string", pl[1].span))?
                            .to_string(),
                    ));
                }
                let kvs = parse_checked_kvs(
                    &l[3..],
                    &["contrast-poles", "scale"],
                    "enrich-lex",
                    &item.span,
                )?;
                let mode = if let Some(cp_ex) = kvs.get("contrast-poles") {
                    let cp_l = cp_ex.as_list().ok_or_else(|| {
                        anyhow!("{} :contrast-poles expects (\"Pos\" \"Neg\")", cp_ex.span)
                    })?;
                    if cp_l.len() != 2 {
                        bail!("{} :contrast-poles expects 2 strings", cp_ex.span);
                    }
                    let pos_pole = cp_l[0]
                        .as_str()
                        .ok_or_else(|| anyhow!("{} expected string", cp_l[0].span))?
                        .to_string();
                    let neg_pole = cp_l[1]
                        .as_str()
                        .ok_or_else(|| anyhow!("{} expected string", cp_l[1].span))?
                        .to_string();
                    let scale = match kvs.get("scale") {
                        Some(ex) => {
                            let s = ex
                                .as_float()
                                .ok_or_else(|| anyhow!("{} :scale must be number", ex.span))?
                                as f32;
                            if !s.is_finite() || s <= 0.0 {
                                bail!("{} :scale must be > 0.0", ex.span);
                            }
                            s
                        }
                        None => 2.35,
                    };
                    for (_, tag) in &bindings {
                        if tag != &pos_pole && tag != &neg_pole {
                            bail!(
                                "{} enrich-lex binding tag '{}' must match one of :contrast-poles ({:?}, {:?})",
                                cp_ex.span,
                                tag,
                                pos_pole,
                                neg_pole
                            );
                        }
                    }
                    EnrichMode::ContrastiveTrait {
                        pos_pole,
                        neg_pole,
                        scale,
                    }
                } else {
                    if kvs.contains_key("scale") {
                        bail!(
                            "{} :scale in enrich-lex is only valid with :contrast-poles",
                            item.span
                        );
                    }
                    EnrichMode::EntityDonor
                };

                enrich_lex.push(EnrichLexDecl {
                    host_layer: hl,
                    probe_name,
                    mode,
                    bindings,
                    span: item.span.clone(),
                });
            }
            Some("read-local-chart") => {
                if l.len() < 4 {
                    bail!(
                        "{} (read-local-chart slot Chart \"probe_id\"|(:in-span ...) ...)",
                        item.span
                    );
                }
                let dest_slot = l[1]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} slot must be symbol", l[1].span))?
                    .to_string();
                let chart_name = l[2]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} chart must be symbol", l[2].span))?
                    .to_string();
                let cd = chart_map.get(&chart_name).ok_or_else(|| {
                    let hint = did_you_mean(&chart_name, chart_map.keys().map(|s| s.as_str()));
                    anyhow!("{} unknown chart '{}'{}", l[2].span, chart_name, hint)
                })?;
                if matches!(
                    cd.geom,
                    ChartGeometry::Scalar { .. } | ChartGeometry::SymbolForall { .. }
                ) {
                    bail!(
                        "{} TypeMismatch: `read-local-chart` digitizes discrete pole charts; '{}' is continuous/polymorphic",
                        l[2].span,
                        chart_name
                    );
                }

                let source = if let Some(tag) = l[3].as_str() {
                    LocalChartSource::FromProbe(tag.to_string())
                } else if let Some(sub_l) = l[3].as_list() {
                    if sub_l.first().and_then(|x| x.as_kw()) == Some("in-span")
                        || sub_l.first().and_then(|x| x.as_kw()) == Some("atlas")
                    {
                        LocalChartSource::InSpan(parse_physical_span_ref(&l[3], atlas_map)?)
                    } else if sub_l.first().and_then(|x| x.as_kw()) == Some("probe") {
                        if sub_l.len() != 2 {
                            bail!("{} expected (:probe \"id\")", l[3].span);
                        }
                        let pid = sub_l[1]
                            .as_str()
                            .ok_or_else(|| anyhow!("{} (:probe \"id\")", sub_l[1].span))?;
                        LocalChartSource::FromProbe(pid.to_string())
                    } else {
                        bail!("{} expected probe string or (:in-span ...)", l[3].span);
                    }
                } else {
                    bail!("{} expected probe string or (:in-span ...)", l[3].span);
                };

                let kvs = parse_checked_kvs(
                    &l[4..],
                    &[
                        "lock-on",
                        "lock-any",
                        "lock-poles",
                        "emits-clock",
                        "require-clock",
                        "lambda",
                    ],
                    "read-local-chart",
                    &item.span,
                )?;

                let emits_clock = match kvs.get("emits-clock") {
                    Some(ex) => ex
                        .as_bool()
                        .ok_or_else(|| anyhow!("{} :emits-clock expects t or nil", ex.span))?,
                    None => false,
                };
                let require_clock = match kvs.get("require-clock") {
                    Some(ex) => ex
                        .as_bool()
                        .ok_or_else(|| anyhow!("{} :require-clock expects t or nil", ex.span))?,
                    None => false,
                };
                let ridge_lambda = match kvs.get("lambda") {
                    Some(ex) => {
                        if ex.as_kw() == Some("auto") || ex.as_sym() == Some("auto") {
                            None
                        } else {
                            let lam = ex.as_float().ok_or_else(|| {
                                anyhow!("{} :lambda expects positive number or `:auto`", ex.span)
                            })?;
                            if !lam.is_finite() || lam <= 0.0 {
                                bail!("{} :lambda must be > 0.0 or `:auto`", ex.span);
                            }
                            Some(lam)
                        }
                    }
                    None => None, // Closed-form Generalized Cross-Validation (`GCV`) default!
                };

                let n_locks = (kvs.contains_key("lock-on") as usize)
                    + (kvs.contains_key("lock-any") as usize)
                    + (kvs.contains_key("lock-poles") as usize);
                if n_locks > 1 {
                    bail!(
                        "{} specify at most one of :lock-on, :lock-any, :lock-poles",
                        item.span
                    );
                }

                let lock = if let Some(lo) = kvs.get("lock-on") {
                    ChartLockSpec::LockOnSlot(
                        lo.as_sym()
                            .ok_or_else(|| anyhow!("{} :lock-on expects slot symbol", lo.span))?
                            .to_string(),
                    )
                } else if let Some(la) = kvs.get("lock-any") {
                    let sls = la
                        .as_list()
                        .ok_or_else(|| {
                            anyhow!("{} :lock-any expects (slot1 slot2 ...)", la.span)
                        })?
                        .iter()
                        .map(|x| {
                            x.as_sym()
                                .ok_or_else(|| anyhow!("{} slot must be symbol", x.span))
                                .map(|s| s.to_string())
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if sls.is_empty() {
                        bail!("{} :lock-any list cannot be empty", la.span);
                    }
                    ChartLockSpec::LockAny(sls)
                } else if let Some(lp) = kvs.get("lock-poles") {
                    let pairs = lp
                        .as_list()
                        .ok_or_else(|| {
                            anyhow!("{} :lock-poles expects ((Pole slot) ...)", lp.span)
                        })?
                        .iter()
                        .map(|x| {
                            let pl = x
                                .as_list()
                                .ok_or_else(|| anyhow!("{} expected (Pole slot)", x.span))?;
                            if pl.len() != 2 {
                                bail!("{} expected (Pole slot)", x.span);
                            }
                            let p_s = pl[0]
                                .as_sym()
                                .ok_or_else(|| anyhow!("{} pole must be symbol", pl[0].span))?
                                .to_string();
                            let sl_s = pl[1]
                                .as_sym()
                                .ok_or_else(|| anyhow!("{} slot must be symbol", pl[1].span))?
                                .to_string();
                            Ok((p_s, sl_s))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if pairs.is_empty() {
                        bail!("{} :lock-poles list cannot be empty", lp.span);
                    }
                    ChartLockSpec::LockPerPole(pairs)
                } else {
                    ChartLockSpec::Unlocked
                };

                if let Some(existing) = slot_map.get(&dest_slot) {
                    if existing.chart_name != chart_name {
                        bail!(
                            "{} TypeMismatch on read-local-chart '{}': declared in defschema as '{}', found '{}'",
                            item.span,
                            dest_slot,
                            existing.chart_name,
                            chart_name
                        );
                    }
                    if !existing.is_optional {
                        bail!(
                            "{} read-local-chart destination slot '{}' must be `opt`",
                            item.span,
                            dest_slot
                        );
                    }
                } else {
                    let sd = SlotDecl {
                        name: dest_slot.clone(),
                        chart_name: chart_name.clone(),
                        is_optional: true,
                        gain: 1.0,
                        when_fiber: None,
                        pinned_span: None,
                        is_attn_raw_shadow: false,
                        span: item.span.clone(),
                    };
                    slot_map.insert(dest_slot.clone(), sd.clone());
                    slots.push(sd);
                }

                if read_local_charts.iter().any(|r| r.dest_slot == dest_slot) {
                    bail!(
                        "{} duplicate read-local-chart writing to slot '{}'",
                        item.span,
                        dest_slot
                    );
                }

                read_local_charts.push(ReadLocalChartDecl {
                    host_layer: hl,
                    dest_slot,
                    chart_name,
                    source,
                    lock,
                    ridge_lambda,
                    emits_clock,
                    require_clock,
                    span: item.span.clone(),
                });
            }
            Some("export-host") => {
                bail!(
                    "{} UnsupportedFormError: `(export-host ...)` inside `(at-host-layer ...)` has been removed (`enrich-lex` directly injects entity/trait deltas); place `(:export-host (:to-answer-fiber ...))` on the final guest layer instead",
                    item.span
                );
            }
            other => bail!(
                "{} unexpected form {:?} inside at-host-layer (expected `enrich-lex` or `read-local-chart`)",
                item.span,
                other
            ),
        }
    }
    Ok(())
}

fn require_declared_slot<'a>(
    slot_name: &str,
    expected_chart: &str,
    slot_map: &'a HashMap<String, SlotDecl>,
    sp: &Span,
) -> Result<&'a SlotDecl> {
    let sd = slot_map.get(slot_name).ok_or_else(|| {
        let hint = did_you_mean(slot_name, slot_map.keys().map(|s| s.as_str()));
        anyhow!(
            "{} undeclared slot '{}'{} (declare it explicitly in `(defschema ...)` or `(read-local-chart ...)`)",
            sp,
            slot_name,
            hint
        )
    })?;
    if sd.chart_name != expected_chart {
        bail!(
            "{} TypeMismatch on slot '{}': declared chart '{}', expression produces '{}'",
            sp,
            slot_name,
            sd.chart_name,
            expected_chart
        );
    }
    Ok(sd)
}

fn parse_guard(
    expr: &SExpr,
    allow_chart_eq: bool,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
) -> Result<GuardExpr> {
    if let Some(s) = expr.as_sym() {
        if s == "any-token" || s == "always" || s == "t" {
            return Ok(GuardExpr::Always);
        }
    }
    let xs = expr
        .as_list()
        .ok_or_else(|| anyhow!("{} invalid guard predicate", expr.span))?;
    if xs.is_empty() {
        bail!("{} empty guard predicate ()", expr.span);
    }
    match xs[0].as_sym() {
        Some("pole=") => {
            if xs.len() != 3 {
                bail!("{} (pole= slot Pole)", expr.span);
            }
            let sl = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} slot must be symbol", xs[1].span))?;
            let pole = xs[2]
                .as_sym()
                .ok_or_else(|| anyhow!("{} pole must be symbol", xs[2].span))?;
            let sd = slot_map.get(sl).ok_or_else(|| {
                let hint = did_you_mean(sl, slot_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown slot '{}' in pole={}", xs[1].span, sl, hint)
            })?;
            let ch = &chart_map[&sd.chart_name];
            if !ch.poles().contains(&pole.to_string()) {
                let hint = did_you_mean(pole, ch.poles().iter().map(|s| s.as_str()));
                bail!(
                    "{} pole '{}' does not belong to chart '{}' of slot '{}'{}",
                    xs[2].span,
                    pole,
                    ch.name,
                    sl,
                    hint
                );
            }
            Ok(GuardExpr::PoleEq {
                slot: sl.to_string(),
                pole: pole.to_string(),
            })
        }
        Some("just?") => {
            if xs.len() != 2 {
                bail!("{} (just? slot)", expr.span);
            }
            let sl = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} (just? slot)", xs[1].span))?;
            let sd = slot_map.get(sl).ok_or_else(|| {
                let hint = did_you_mean(sl, slot_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown slot '{}' in just?{}", xs[1].span, sl, hint)
            })?;
            if !sd.is_optional {
                bail!(
                    "{} TypeMismatch: `(just? {})` applied to `req` slot '{}' (`req` slots are always present; declare `opt` for optional slots)",
                    expr.span,
                    sl,
                    sl
                );
            }
            Ok(GuardExpr::IsJust {
                slot: sl.to_string(),
            })
        }
        Some("nothing?") => {
            if xs.len() != 2 {
                bail!("{} (nothing? slot)", expr.span);
            }
            let sl = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} (nothing? slot)", xs[1].span))?;
            let sd = slot_map.get(sl).ok_or_else(|| {
                let hint = did_you_mean(sl, slot_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown slot '{}' in nothing?{}", xs[1].span, sl, hint)
            })?;
            if !sd.is_optional {
                bail!(
                    "{} TypeMismatch: `(nothing? {})` applied to `req` slot '{}' (`req` slots can never be Nothing)",
                    expr.span,
                    sl,
                    sl
                );
            }
            Ok(GuardExpr::IsNothing {
                slot: sl.to_string(),
            })
        }
        Some(op @ ("chart=" | "sym=")) => {
            if !allow_chart_eq {
                bail!(
                    "{} GuardContextError: bilinear `({} q k)` inner-product unification is only valid in `(attend :match ...)`, not in token-local `:mlp` / query guards!",
                    expr.span,
                    op
                );
            }
            if xs.len() != 3 {
                bail!("{} ({} querySlot keySlot)", expr.span, op);
            }
            let qs = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} querySlot must be symbol", xs[1].span))?;
            let ks = xs[2]
                .as_sym()
                .ok_or_else(|| anyhow!("{} keySlot must be symbol", xs[2].span))?;
            let qd = slot_map.get(qs).ok_or_else(|| {
                let hint = did_you_mean(qs, slot_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[1].span, qs, hint)
            })?;
            let kd = slot_map.get(ks).ok_or_else(|| {
                let hint = did_you_mean(ks, slot_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[2].span, ks, hint)
            })?;
            if qd.chart_name != kd.chart_name {
                bail!(
                    "{} ChartMismatch in ({} {} {}): '{}' vs '{}'",
                    expr.span,
                    op,
                    qs,
                    ks,
                    qd.chart_name,
                    kd.chart_name
                );
            }
            let ch = &chart_map[&qd.chart_name];
            if matches!(ch.geom, ChartGeometry::Scalar { .. }) {
                bail!(
                    "{} TypeMismatch: `({} {} {})` cannot unify 1D unbound `defscalar` chart '{}' via unit-norm QK inner product!",
                    expr.span,
                    op,
                    qs,
                    ks,
                    ch.name
                );
            }
            Ok(GuardExpr::ChartEq {
                q_slot: qs.to_string(),
                k_slot: ks.to_string(),
            })
        }
        Some("and") => {
            if xs.len() < 2 {
                bail!("{} (and pred1 ...)", expr.span);
            }
            let mut sub = Vec::with_capacity(xs.len() - 1);
            for a in &xs[1..] {
                sub.push(parse_guard(a, allow_chart_eq, chart_map, slot_map)?);
            }
            Ok(GuardExpr::All(sub))
        }
        other => bail!("{} unknown guard predicate {:?}", expr.span, other),
    }
}

fn parse_rope_kernel(expr: &SExpr) -> Result<RopeKernel> {
    if let Some(s) = expr.as_sym() {
        if s == "global" {
            return Ok(RopeKernel::Global);
        }
        if s == "nearest" {
            return Ok(RopeKernel::Nearest { slope: 1.0 });
        }
    }
    let xs = expr
        .as_list()
        .ok_or_else(|| anyhow!("{} invalid :where RoPE kernel", expr.span))?;
    if xs.is_empty() {
        bail!("{} empty :where RoPE kernel", expr.span);
    }
    match xs[0].as_sym() {
        Some("at-offset") => {
            if xs.len() != 2 {
                bail!("{} (at-offset d)", expr.span);
            }
            let d = parse_nonneg_usize(&xs[1], "at-offset delta")?;
            if d > 256 {
                bail!("{} at-offset delta {} > 256", xs[1].span, d);
            }
            Ok(RopeKernel::AtOffset(d))
        }
        Some("window") => {
            if xs.len() != 3 {
                bail!("{} (window min_d max_d)", expr.span);
            }
            let min_d = parse_nonneg_usize(&xs[1], "window min_d")?;
            let max_d = parse_pos_usize(&xs[2], "window max_d")?;
            if min_d == 0 || min_d > max_d || max_d > 256 {
                bail!(
                    "{} (window min_d max_d) requires 1 <= min_d <= max_d <= 256 (got {}..={})",
                    expr.span,
                    min_d,
                    max_d
                );
            }
            Ok(RopeKernel::Window { min_d, max_d })
        }
        Some("nearest") => {
            let slope = if xs.len() == 2 {
                xs[1]
                    .as_float()
                    .ok_or_else(|| anyhow!("{} slope must be float", xs[1].span))?
                    as f32
            } else {
                let kvs = parse_checked_kvs(&xs[1..], &["slope"], "nearest", &expr.span)?;
                match kvs.get("slope") {
                    Some(ex) => ex
                        .as_float()
                        .ok_or_else(|| anyhow!("{} :slope must be float", ex.span))?
                        as f32,
                    None => 1.0,
                }
            };
            if !slope.is_finite() || slope <= 0.0 {
                bail!("{} nearest :slope must be > 0.0", expr.span);
            }
            Ok(RopeKernel::Nearest { slope })
        }
        Some("nearest-excl-self") => {
            let max_d = if xs.len() == 2 {
                parse_pos_usize(&xs[1], "max-d")?
            } else {
                let kvs =
                    parse_checked_kvs(&xs[1..], &["max-d"], "nearest-excl-self", &expr.span)?;
                match kvs.get("max-d") {
                    Some(ex) => parse_pos_usize(ex, ":max-d")?,
                    None => 8,
                }
            };
            if max_d > 256 {
                bail!("{} nearest-excl-self :max-d {} > 256", expr.span, max_d);
            }
            Ok(RopeKernel::NearestExclSelf { max_d })
        }
        other => bail!("{} unknown RoPE kernel {:?}", expr.span, other),
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_and_check_layer(
    idx: usize,
    host_layer: Option<usize>,
    sections: &[SExpr],
    is_graft: bool,
    head_dim_limit: Option<usize>,
    source_dir: &Path,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
    tables: &[TableDecl],
    table_map: &HashMap<String, usize>,
    l_sp: &Span,
) -> Result<LayerDecl> {
    let mut attn = Vec::new();
    let mut mlp = Vec::new();
    let mut export_host = None;

    for sec in sections {
        let s_xs = sec.as_list().ok_or_else(|| {
            anyhow!(
                "{} layer section must be (:attn ...), (:mlp ...), or (:export-host ...)",
                sec.span
            )
        })?;
        if s_xs.is_empty() {
            continue;
        }
        match s_xs[0].as_kw() {
            Some("attn") => {
                for st in &s_xs[1..] {
                    attn.push(parse_attend_stmt(
                        st,
                        head_dim_limit,
                        chart_map,
                        slot_map,
                    )?);
                }
            }
            Some("mlp") => {
                for st in &s_xs[1..] {
                    parse_mlp_form(
                        st,
                        GuardExpr::Always,
                        source_dir,
                        chart_map,
                        slot_map,
                        tables,
                        table_map,
                        &mut mlp,
                    )?;
                }
            }
            Some("export-host") => {
                if !is_graft {
                    bail!(
                        "{} ModeMismatchError: `(:export-host ...)` is only valid in `(defgraft ...)`; use `(defunembed ...)` in `(defmodule ...)`",
                        sec.span
                    );
                }
                if export_host.is_some() {
                    bail!("{} duplicate (:export-host ...) in layer {}", sec.span, idx);
                }
                if s_xs.len() != 3 {
                    bail!(
                        "{} expected (:export-host (:to-answer-fiber (:tokens (...)) [:scale S]) slotName)",
                        sec.span
                    );
                }
                let spec = s_xs[1]
                    .as_list()
                    .ok_or_else(|| anyhow!("{} expected (:to-answer-fiber ...)", s_xs[1].span))?;
                if spec.first().and_then(|x| x.as_kw()) != Some("to-answer-fiber") {
                    bail!("{} expected (:to-answer-fiber ...)", s_xs[1].span);
                }

                // Support both `(:to-answer-fiber (:tokens (...)) :scale 44.0)` and flat `(:to-answer-fiber :tokens (...) :scale 44.0)`
                let (toks_ex, kw_slice) = if let Some(first_sub) =
                    spec.get(1).and_then(|x| x.as_list())
                {
                    if first_sub.len() == 2 && first_sub[0].as_kw() == Some("tokens") {
                        (&first_sub[1], &spec[2..])
                    } else {
                        bail!(
                            "{} expected (:tokens (\"t0\" \"t1\" ...))",
                            spec[1].span
                        );
                    }
                } else {
                    let kvs = parse_checked_kvs(
                        &spec[1..],
                        &["tokens", "scale"],
                        ":to-answer-fiber",
                        &s_xs[1].span,
                    )?;
                    let te = kvs.get("tokens").copied().ok_or_else(|| {
                        anyhow!(
                            "{} :to-answer-fiber requires `:tokens (\"t0\" \"t1\" ...)`",
                            s_xs[1].span
                        )
                    })?;
                    let scale = match kvs.get("scale") {
                        Some(ex) => {
                            let s = ex
                                .as_float()
                                .ok_or_else(|| anyhow!("{} :scale must be number", ex.span))?
                                as f32;
                            if !s.is_finite() || s <= 0.0 {
                                bail!("{} :scale must be > 0.0", ex.span);
                            }
                            s
                        }
                        None => 44.0,
                    };
                    let target_tokens = parse_answer_fiber_tokens(te)?;
                    let slot = s_xs[2]
                        .as_sym()
                        .ok_or_else(|| anyhow!("{} missing exported slot symbol", s_xs[2].span))?
                        .to_string();
                    validate_answer_fiber_slot(&slot, &target_tokens, chart_map, slot_map, &sec.span)?;
                    export_host = Some(ExportHostTarget::ToAnswerFiber {
                        target_tokens,
                        scale,
                        slot,
                    });
                    continue;
                };

                let kvs =
                    parse_checked_kvs(kw_slice, &["scale"], ":to-answer-fiber", &s_xs[1].span)?;
                let scale = match kvs.get("scale") {
                    Some(ex) => {
                        let s = ex
                            .as_float()
                            .ok_or_else(|| anyhow!("{} :scale must be number", ex.span))?
                            as f32;
                        if !s.is_finite() || s <= 0.0 {
                            bail!("{} :scale must be > 0.0", ex.span);
                        }
                        s
                    }
                    None => 44.0,
                };
                let target_tokens = parse_answer_fiber_tokens(toks_ex)?;
                let slot = s_xs[2]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} missing exported slot symbol", s_xs[2].span))?
                    .to_string();
                validate_answer_fiber_slot(&slot, &target_tokens, chart_map, slot_map, &sec.span)?;
                export_host = Some(ExportHostTarget::ToAnswerFiber {
                    target_tokens,
                    scale,
                    slot,
                });
            }
            other => bail!("{} unknown layer section :{:?}", sec.span, other),
        }
    }
    let _ = l_sp;

    Ok(LayerDecl {
        index: idx,
        host_layer,
        attn,
        mlp,
        export_host,
    })
}

fn parse_answer_fiber_tokens(toks_ex: &SExpr) -> Result<Vec<String>> {
    let tl = toks_ex
        .as_list()
        .ok_or_else(|| anyhow!("{} :tokens expects (\"t0\" \"t1\" ...)", toks_ex.span))?;
    if tl.len() < 2 {
        bail!("{} :tokens requires >= 2 distinct tokens", toks_ex.span);
    }
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(tl.len());
    for x in tl {
        let s = x
            .as_str()
            .ok_or_else(|| anyhow!("{} token surface must be string", x.span))?;
        if s.is_empty() {
            bail!("{} token surface cannot be empty", x.span);
        }
        if !seen.insert(s.to_string()) {
            bail!("{} duplicate token {:?} in :to-answer-fiber", x.span, s);
        }
        out.push(s.to_string());
    }
    Ok(out)
}

fn validate_answer_fiber_slot(
    slot: &str,
    target_tokens: &[String],
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
    sp: &Span,
) -> Result<()> {
    let sd = slot_map.get(slot).ok_or_else(|| {
        let hint = did_you_mean(slot, slot_map.keys().map(|s| s.as_str()));
        anyhow!("{} exported slot '{}' is undeclared{}", sp, slot, hint)
    })?;
    let ch_poles = chart_map[&sd.chart_name].poles().len();
    if ch_poles == 0 {
        bail!(
            "{} :to-answer-fiber requires a discrete pole chart on slot '{}', found '{}'",
            sp,
            slot,
            sd.chart_name
        );
    }
    if ch_poles != target_tokens.len() {
        bail!(
            "{} AnswerFiberArityMismatch: slot '{}' chart '{}' has {} poles, but :to-answer-fiber has {} target tokens!",
            sp,
            slot,
            sd.chart_name,
            ch_poles,
            target_tokens.len()
        );
    }
    Ok(())
}

fn parse_attend_stmt(
    st: &SExpr,
    head_dim_limit: Option<usize>,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
) -> Result<AttendStmt> {
    let xs = st
        .as_list()
        .ok_or_else(|| anyhow!("{} attend statement must be list", st.span))?;
    let (guard, dst_sym, dst_sp, att_expr) = match xs.first().and_then(|x| x.as_sym()) {
        Some("init") => {
            if xs.len() != 3 {
                bail!("{} (init dst (attend ...))", st.span);
            }
            let d_s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} dest slot must be symbol", xs[1].span))?;
            (GuardExpr::Always, d_s, &xs[1].span, &xs[2])
        }
        Some("init-when") => {
            if xs.len() != 4 {
                bail!("{} (init-when guard dst (attend ...))", st.span);
            }
            let g = parse_guard(&xs[1], false, chart_map, slot_map)?;
            let d_s = xs[2]
                .as_sym()
                .ok_or_else(|| anyhow!("{} dest slot must be symbol", xs[2].span))?;
            (g, d_s, &xs[2].span, &xs[3])
        }
        other => bail!(
            "{} expected `init` or `init-when` in :attn, got {:?}",
            st.span,
            other
        ),
    };

    let att_xs = att_expr
        .as_list()
        .ok_or_else(|| anyhow!("{} expected (attend ...)", att_expr.span))?;
    if att_xs.first().and_then(|x| x.as_sym()) != Some("attend") {
        bail!("{} expected (attend ...)", att_expr.span);
    }
    let kvs = parse_checked_kvs(
        &att_xs[1..],
        &["match", "where", "extract", "sharp"],
        "attend",
        &att_expr.span,
    )?;
    let km_expr = kvs
        .get("match")
        .copied()
        .ok_or_else(|| anyhow!("{} (attend ...) missing :match", att_expr.span))?;
    let key_match = parse_guard(km_expr, true, chart_map, slot_map)?;
    let wh_expr = kvs
        .get("where")
        .copied()
        .ok_or_else(|| anyhow!("{} (attend ...) missing :where", att_expr.span))?;
    let where_kernel = parse_rope_kernel(wh_expr)?;
    let ex_raw = kvs
        .get("extract")
        .copied()
        .ok_or_else(|| anyhow!("{} (attend ...) missing :extract", att_expr.span))?;
    let ex_expr = ex_raw
        .as_list()
        .ok_or_else(|| anyhow!("{} :extract expects (slot s) or (const-pole C P)", ex_raw.span))?;

    let (extract, out_chart) = match ex_expr.first().and_then(|x| x.as_sym()) {
        Some("slot") => {
            if ex_expr.len() != 2 {
                bail!("{} expected (:extract (slot s))", ex_raw.span);
            }
            let s = ex_expr[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} slot must be symbol", ex_expr[1].span))?;
            let sd = slot_map.get(s).ok_or_else(|| {
                let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                anyhow!(
                    "{} unknown extracted slot '{}'{}",
                    ex_expr[1].span,
                    s,
                    hint
                )
            })?;
            (ExtractSpec::Slot(s.to_string()), sd.chart_name.clone())
        }
        Some("const-pole") => {
            if ex_expr.len() != 3 {
                bail!("{} expected (const-pole Chart Pole)", ex_raw.span);
            }
            let ch = ex_expr[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} chart must be symbol", ex_expr[1].span))?
                .to_string();
            let pl = ex_expr[2]
                .as_sym()
                .ok_or_else(|| anyhow!("{} pole must be symbol", ex_expr[2].span))?
                .to_string();
            if !chart_map.get(&ch).is_some_and(|c| c.poles().contains(&pl)) {
                bail!("{} invalid (const-pole {} {})", ex_raw.span, ch, pl);
            }
            (
                ExtractSpec::ConstPole {
                    chart: ch.clone(),
                    pole: pl,
                },
                ch,
            )
        }
        other => bail!("{} unknown :extract {:?}", ex_raw.span, other),
    };

    let sharpness = match kvs.get("sharp") {
        Some(ex) => {
            let v = ex
                .as_float()
                .ok_or_else(|| anyhow!("{} :sharp must be number", ex.span))?
                as f32;
            if !v.is_finite() || v <= 0.0 {
                bail!("{} :sharp must be > 0.0", ex.span);
            }
            v
        }
        None => 14.0,
    };

    let dst_sd = require_declared_slot(dst_sym, &out_chart, slot_map, dst_sp)?;
    if !dst_sd.is_optional {
        bail!(
            "{} TypeMismatch: `attend` destination slot '{}' must be declared `opt` (attention may park on the `<bos>`/`t=0` sink when 0 keys match)",
            dst_sp,
            dst_sym
        );
    }

    let hd_max = head_dim_limit.unwrap_or(128);
    let dst_w = chart_map[&dst_sd.chart_name].cone_width(dst_sd.is_optional);
    if dst_w > hd_max {
        bail!(
            "{} HeadDimCapacityExceeded: `attend` destination slot '{}' requires {} OV dimensions > head_dim {}",
            st.span,
            dst_sym,
            dst_w,
            hd_max
        );
    }

    Ok(AttendStmt {
        guard,
        raw_dest_slot: dst_sym.to_string(),
        final_dest_slot: dst_sym.to_string(),
        key_match,
        where_kernel,
        extract,
        sharpness,
        span: st.span.clone(),
    })
}

#[allow(clippy::too_many_arguments)]
fn parse_mlp_form(
    st: &SExpr,
    outer_guard: GuardExpr,
    source_dir: &Path,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
    tables: &[TableDecl],
    table_map: &HashMap<String, usize>,
    out_stmts: &mut Vec<MlpStmt>,
) -> Result<()> {
    let xs = st
        .as_list()
        .ok_or_else(|| anyhow!("{} mlp statement must be list", st.span))?;
    if xs.is_empty() {
        return Ok(());
    }
    match xs[0].as_sym() {
        Some("match") => {
            if xs.len() < 2 {
                bail!("{} (match (guard body...) ...)", st.span);
            }
            for arm in &xs[1..] {
                let arm_xs = arm
                    .as_list()
                    .ok_or_else(|| anyhow!("{} match arm must be (guard stmt...)", arm.span))?;
                if arm_xs.len() < 2 {
                    bail!("{} match arm requires guard + body", arm.span);
                }
                let arm_g = parse_guard(&arm_xs[0], false, chart_map, slot_map)?;
                let combined_g = combine_guards(&outer_guard, &arm_g);
                for body_st in &arm_xs[1..] {
                    parse_mlp_form(
                        body_st,
                        combined_g.clone(),
                        source_dir,
                        chart_map,
                        slot_map,
                        tables,
                        table_map,
                        out_stmts,
                    )?;
                }
            }
        }
        Some("clear") => {
            if !matches!(outer_guard, GuardExpr::Always) {
                bail!(
                    "{} `(clear ...)` must appear at top level of `:mlp`, not inside a conditional `match` arm",
                    st.span
                );
            }
            if xs.len() < 2 {
                bail!("{} (clear slot1 ...)", st.span);
            }
            let mut c_slots = Vec::with_capacity(xs.len() - 1);
            for s in &xs[1..] {
                let nm = s
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} clear expects slot symbol", s.span))?;
                if !slot_map.contains_key(nm) {
                    let hint = did_you_mean(nm, slot_map.keys().map(|k| k.as_str()));
                    bail!("{} unknown slot '{}' in clear{}", s.span, nm, hint);
                }
                c_slots.push(nm.to_string());
            }
            out_stmts.push(MlpStmt::Clear {
                slots: c_slots,
                span: st.span.clone(),
            });
        }
        Some(
            w_op @ ("init" | "replace" | "accum" | "init-when" | "replace-when" | "accum-when"),
        ) => {
            let write_kind = if w_op.starts_with("init") {
                WriteKind::Init
            } else if w_op.starts_with("replace") {
                WriteKind::Replace
            } else {
                WriteKind::Accum
            };
            let (guard, dst_sym, dst_sp, val_s) = if w_op.ends_with("-when") {
                if xs.len() != 4 {
                    bail!("{} ({} guard dst expr)", st.span, w_op);
                }
                let g = parse_guard(&xs[1], false, chart_map, slot_map)?;
                (
                    combine_guards(&outer_guard, &g),
                    xs[2]
                        .as_sym()
                        .ok_or_else(|| anyhow!("{} dest slot must be symbol", xs[2].span))?,
                    &xs[2].span,
                    &xs[3],
                )
            } else {
                if xs.len() != 3 {
                    bail!("{} ({} dst expr)", st.span, w_op);
                }
                (
                    outer_guard,
                    xs[1]
                        .as_sym()
                        .ok_or_else(|| anyhow!("{} dest slot must be symbol", xs[1].span))?,
                    &xs[1].span,
                    &xs[2],
                )
            };

            let (expr, out_chart, produces_maybe) =
                parse_value_expr(val_s, source_dir, chart_map, slot_map, tables, table_map)?;
            let dst_sd = require_declared_slot(dst_sym, &out_chart, slot_map, dst_sp)?;

            if produces_maybe && !dst_sd.is_optional {
                bail!(
                    "{} TypeMismatch: partial/Maybe table lookup cannot initialize `req` slot '{}' (declare `'{}'` as `opt`)",
                    st.span,
                    dst_sym,
                    dst_sym
                );
            }
            if write_kind == WriteKind::Init
                && !dst_sd.is_optional
                && !matches!(guard, GuardExpr::Always)
            {
                bail!(
                    "{} TypeMismatch: conditional `init` cannot write `req` slot '{}' (`req` slots must be present on all tokens)",
                    st.span,
                    dst_sym
                );
            }

            if let Some(wf) = &dst_sd.when_fiber {
                if !guard_implies_pole(&guard, &wf.parent_slot, &wf.parent_pole) {
                    bail!(
                        "{} DependentFiberError: writing dependent slot '{}' requires guard `(pole= {} {})` in scope!",
                        st.span,
                        dst_sym,
                        wf.parent_slot,
                        wf.parent_pole
                    );
                }
            }

            out_stmts.push(MlpStmt::Write {
                write_kind,
                guard,
                dest_slot: dst_sym.to_string(),
                expr,
                span: st.span.clone(),
            });
        }
        other => bail!("{} unknown MLP statement {:?}", st.span, other),
    }
    Ok(())
}

fn combine_guards(a: &GuardExpr, b: &GuardExpr) -> GuardExpr {
    match (a, b) {
        (GuardExpr::Always, x) => x.clone(),
        (x, GuardExpr::Always) => x.clone(),
        (x, y) => {
            let mut v = flatten_guard_atoms(x);
            v.extend(flatten_guard_atoms(y));
            GuardExpr::All(v)
        }
    }
}

fn parse_value_expr(
    expr: &SExpr,
    source_dir: &Path,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
    tables: &[TableDecl],
    table_map: &HashMap<String, usize>,
) -> Result<(ValueExpr, String, bool)> {
    let xs = expr
        .as_list()
        .ok_or_else(|| anyhow!("{} value expression must be list", expr.span))?;
    if xs.is_empty() {
        bail!("{} empty value expression ()", expr.span);
    }
    match xs[0].as_sym() {
        Some("const-pole") => {
            if xs.len() != 3 {
                bail!("{} (const-pole Chart Pole)", expr.span);
            }
            let ch = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} chart must be symbol", xs[1].span))?
                .to_string();
            let pl = xs[2]
                .as_sym()
                .ok_or_else(|| anyhow!("{} pole must be symbol", xs[2].span))?
                .to_string();
            let cd = chart_map.get(&ch).ok_or_else(|| {
                let hint = did_you_mean(&ch, chart_map.keys().map(|s| s.as_str()));
                anyhow!("{} unknown chart '{}'{}", xs[1].span, ch, hint)
            })?;
            if !cd.poles().contains(&pl) {
                let hint = did_you_mean(&pl, cd.poles().iter().map(|s| s.as_str()));
                bail!(
                    "{} invalid pole '{}' for chart '{}'{}",
                    xs[2].span,
                    pl,
                    ch,
                    hint
                );
            }
            Ok((
                ValueExpr::ConstPole {
                    chart: ch.clone(),
                    pole: pl,
                },
                ch,
                false,
            ))
        }
        Some("const-scalar") => {
            if xs.len() != 3 {
                bail!("{} (const-scalar ScalarChart floatVal)", expr.span);
            }
            let ch = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} chart must be symbol", xs[1].span))?
                .to_string();
            let (lo, hi) = match chart_map.get(&ch).map(|c| &c.geom) {
                Some(ChartGeometry::Scalar { lo, hi }) => (*lo, *hi),
                _ => bail!("{} '{}' is not a defscalar chart", xs[1].span, ch),
            };
            let val = xs[2]
                .as_float()
                .ok_or_else(|| anyhow!("{} scalar literal must be number", xs[2].span))?;
            if !val.is_finite() || val < lo || val > hi {
                bail!(
                    "{} scalar literal {} outside declared [{}, {}] bounds of '{}'",
                    xs[2].span,
                    val,
                    lo,
                    hi,
                    ch
                );
            }
            Ok((
                ValueExpr::ConstScalar {
                    chart: ch.clone(),
                    val: val as f32,
                },
                ch,
                false,
            ))
        }
        Some("copy") => {
            if xs.len() != 2 {
                bail!("{} (copy slot)", expr.span);
            }
            let s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} (copy slot)", xs[1].span))?;
            let sd = slot_map.get(s).ok_or_else(|| {
                let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[1].span, s, hint)
            })?;
            Ok((ValueExpr::CopySlot(s.to_string()), sd.chart_name.clone(), false))
        }
        Some("rotate") => {
            if xs.len() != 3 {
                bail!("{} (rotate cycleSlot stepInt)", expr.span);
            }
            let s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} rotate expects slot symbol", xs[1].span))?;
            let sd = slot_map.get(s).ok_or_else(|| {
                let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[1].span, s, hint)
            })?;
            let ch = &chart_map[&sd.chart_name];
            if !matches!(ch.geom, ChartGeometry::Cycle { .. }) {
                bail!(
                    "{} TypeMismatch: (rotate {} ...) requires a defcycle chart, found '{}'",
                    expr.span,
                    s,
                    ch.name
                );
            }
            let step_i64 = xs[2]
                .as_int()
                .ok_or_else(|| anyhow!("{} rotate step must be integer", xs[2].span))?;
            let step = i32::try_from(step_i64)
                .map_err(|_| anyhow!("{} rotate step {} overflows i32", xs[2].span, step_i64))?;
            Ok((
                ValueExpr::RotateCycle {
                    slot: s.to_string(),
                    step,
                },
                ch.name.clone(),
                false,
            ))
        }
        Some("slide") => {
            if xs.len() < 2 {
                bail!("{} (slide scalarSlot :scale a :shift b)", expr.span);
            }
            let s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} slide expects slot symbol", xs[1].span))?;
            let sd = slot_map.get(s).ok_or_else(|| {
                let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[1].span, s, hint)
            })?;
            let ch = &chart_map[&sd.chart_name];
            if !matches!(ch.geom, ChartGeometry::Scalar { .. }) {
                bail!(
                    "{} TypeMismatch: (slide {} ...) requires a defscalar chart, found '{}'",
                    expr.span,
                    s,
                    ch.name
                );
            }
            let kvs = parse_checked_kvs(&xs[2..], &["scale", "shift"], "slide", &expr.span)?;
            let scale = match kvs.get("scale") {
                Some(ex) => ex
                    .as_float()
                    .ok_or_else(|| anyhow!("{} :scale must be float", ex.span))?
                    as f32,
                None => 1.0,
            };
            let shift = match kvs.get("shift") {
                Some(ex) => ex
                    .as_float()
                    .ok_or_else(|| anyhow!("{} :shift must be float", ex.span))?
                    as f32,
                None => 0.0,
            };
            if !scale.is_finite() || !shift.is_finite() {
                bail!("{} slide :scale and :shift must be finite", expr.span);
            }
            Ok((
                ValueExpr::SlideScalar {
                    slot: s.to_string(),
                    scale,
                    shift,
                },
                ch.name.clone(),
                false,
            ))
        }
        Some("spline") => {
            if xs.len() < 3 {
                bail!(
                    "{} (spline scalarSlot ((x0 y0) (x1 y1) ...) [:max-error eps])",
                    expr.span
                );
            }
            let s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} spline expects slot symbol", xs[1].span))?;
            let sd = slot_map.get(s).ok_or_else(|| {
                let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[1].span, s, hint)
            })?;
            let ch = &chart_map[&sd.chart_name];
            let (lo, hi) = match ch.geom {
                ChartGeometry::Scalar { lo, hi } => (lo as f32, hi as f32),
                _ => bail!(
                    "{} TypeMismatch: (spline {} ...) requires a defscalar chart, found '{}'",
                    expr.span,
                    s,
                    ch.name
                ),
            };
            let kl = xs[2].as_list().ok_or_else(|| {
                anyhow!(
                    "{} spline knots must be ((x0 y0) (x1 y1) ...)",
                    xs[2].span
                )
            })?;
            if kl.len() < 2 {
                bail!("{} spline requires >= 2 knots", xs[2].span);
            }
            let mut knots = Vec::with_capacity(kl.len());
            for k_ex in kl {
                let pair = k_ex
                    .as_list()
                    .ok_or_else(|| anyhow!("{} knot must be (x y)", k_ex.span))?;
                if pair.len() != 2 {
                    bail!("{} knot must be (x y)", k_ex.span);
                }
                let kx = pair[0]
                    .as_float()
                    .ok_or_else(|| anyhow!("{} knot x must be number", pair[0].span))?
                    as f32;
                let ky = pair[1]
                    .as_float()
                    .ok_or_else(|| anyhow!("{} knot y must be number", pair[1].span))?
                    as f32;
                if !kx.is_finite() || !ky.is_finite() {
                    bail!("{} knot coordinates must be finite", k_ex.span);
                }
                if kx < lo - 1e-5 || kx > hi + 1e-5 {
                    bail!(
                        "{} spline knot x={} lies outside chart '{}' bounds [{}, {}]",
                        pair[0].span,
                        kx,
                        ch.name,
                        lo,
                        hi
                    );
                }
                knots.push((kx, ky));
            }
            for win in knots.windows(2) {
                if win[0].0 >= win[1].0 {
                    bail!(
                        "{} spline knots must have strictly increasing x coordinates",
                        xs[2].span
                    );
                }
            }
            let kvs = parse_checked_kvs(&xs[3..], &["max-error"], "spline", &expr.span)?;
            let max_error = match kvs.get("max-error") {
                Some(ex) => {
                    let e = ex
                        .as_float()
                        .ok_or_else(|| anyhow!("{} :max-error must be number", ex.span))?
                        as f32;
                    if !e.is_finite() || e <= 0.0 {
                        bail!("{} :max-error must be > 0.0", ex.span);
                    }
                    e
                }
                None => 0.05,
            };

            // Solve sharpness `beta` directly from `:max-error` (capped at IEEE-754 BF16 Nyquist slope 115.2)
            // and verify exact uniform SwiGLU error across `[lo, hi]`!
            let solved_beta = solve_swiglu_spline_beta(&knots, max_error);
            let realized_err = verify_swiglu_spline_error(&knots, lo, hi, solved_beta);
            if realized_err > max_error {
                bail!(
                    "{} SplineContractViolation on '{}': realized BF16-capped SwiGLU uniform error {:.4} (at beta={:.1}) exceeds :max-error {:.4} on [{}, {}]!",
                    expr.span,
                    s,
                    realized_err,
                    solved_beta,
                    max_error,
                    lo,
                    hi
                );
            }

            Ok((
                ValueExpr::SplineScalar {
                    slot: s.to_string(),
                    knots,
                    max_error,
                    solved_beta,
                },
                ch.name.clone(),
                false,
            ))
        }
        Some("map-poles") => {
            if xs.len() < 3 {
                bail!(
                    "{} (map-poles srcSlot [:to OutChart] ((SrcPole DstPole)...))",
                    expr.span
                );
            }
            let s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} srcSlot must be symbol", xs[1].span))?;
            let sd = slot_map.get(s).ok_or_else(|| {
                let hint = did_you_mean(s, slot_map.keys().map(|k| k.as_str()));
                anyhow!("{} unknown slot '{}'{}", xs[1].span, s, hint)
            })?;
            let pairs_expr = xs[xs.len() - 1]
                .as_list()
                .ok_or_else(|| anyhow!("{} map-poles expects pair list ((Src Dst)...)", expr.span))?;
            if pairs_expr.is_empty() {
                bail!("{} map-poles pair list cannot be empty", expr.span);
            }
            let kvs = parse_checked_kvs(
                &xs[2..xs.len() - 1],
                &["to"],
                "map-poles",
                &expr.span,
            )?;

            let mut pairs = Vec::with_capacity(pairs_expr.len());
            let mut seen_src = HashSet::new();
            for pe in pairs_expr {
                let pl = pe
                    .as_list()
                    .ok_or_else(|| anyhow!("{} expected (SrcPole DstPole)", pe.span))?;
                if pl.len() != 2 {
                    bail!("{} expected (SrcPole DstPole)", pe.span);
                }
                let sp_s = pl[0]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} SrcPole must be symbol", pl[0].span))?
                    .to_string();
                let dp_s = pl[1]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} DstPole must be symbol", pl[1].span))?
                    .to_string();
                if !seen_src.insert(sp_s.clone()) {
                    bail!(
                        "{} duplicate source pole '{}' in map-poles",
                        pl[0].span,
                        sp_s
                    );
                }
                pairs.push((sp_s, dp_s));
            }
            let out_ch = if let Some(c_ex) = kvs.get("to") {
                let cn = c_ex
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} :to expects chart symbol", c_ex.span))?;
                if !chart_map.contains_key(cn) {
                    let hint = did_you_mean(cn, chart_map.keys().map(|k| k.as_str()));
                    bail!("{} unknown :to chart '{}'{}", c_ex.span, cn, hint);
                }
                cn.to_string()
            } else {
                let first_dst = &pairs[0].1;
                let matching_charts: Vec<&str> = chart_map
                    .values()
                    .filter(|c| c.poles().contains(first_dst))
                    .map(|c| c.name.as_str())
                    .collect();
                if matching_charts.is_empty() {
                    bail!(
                        "{} cannot infer destination chart for unknown pole '{}'",
                        expr.span,
                        first_dst
                    );
                }
                if matching_charts.len() > 1 {
                    bail!(
                        "{} ambiguous destination pole '{}' belongs to multiple charts {:?}; specify `:to ChartName`",
                        expr.span,
                        first_dst,
                        matching_charts
                    );
                }
                matching_charts[0].to_string()
            };
            let src_poles = chart_map[&sd.chart_name].poles();
            let dst_poles = chart_map[&out_ch].poles();
            for (sp, dp) in &pairs {
                if !src_poles.contains(sp) {
                    let hint = did_you_mean(sp, src_poles.iter().map(|k| k.as_str()));
                    bail!(
                        "{} source pole '{}' not in '{}'{}",
                        expr.span,
                        sp,
                        sd.chart_name,
                        hint
                    );
                }
                if !dst_poles.contains(dp) {
                    let hint = did_you_mean(dp, dst_poles.iter().map(|k| k.as_str()));
                    bail!(
                        "{} dest pole '{}' not in '{}'{}",
                        expr.span,
                        dp,
                        out_ch,
                        hint
                    );
                }
            }
            Ok((
                ValueExpr::MapPoles {
                    slot: s.to_string(),
                    pairs,
                },
                out_ch,
                false,
            ))
        }
        Some(lk @ ("lookup" | "lookup-opt" | "lookup-shard")) => {
            let (shard, tbl_idx_arg, args_expr) = if lk == "lookup-shard" {
                if xs.len() != 4 {
                    bail!("{} (lookup-shard (idx total) Table args)", expr.span);
                }
                let sh = xs[1]
                    .as_list()
                    .ok_or_else(|| anyhow!("{} shard spec must be (idx total)", xs[1].span))?;
                if sh.len() != 2 {
                    bail!("{} shard spec must be (idx total)", xs[1].span);
                }
                let s_i = parse_nonneg_usize(&sh[0], "shard idx")?;
                let s_n = parse_pos_usize(&sh[1], "shard count")?;
                if s_i >= s_n {
                    bail!(
                        "{} shard index {} must be < shard count {}",
                        xs[1].span,
                        s_i,
                        s_n
                    );
                }
                (Some((s_i, s_n)), &xs[2], &xs[3])
            } else {
                if xs.len() != 3 {
                    bail!("{} ({} Table args)", expr.span, lk);
                }
                (None, &xs[1], &xs[2])
            };
            let t_nm = tbl_idx_arg
                .as_sym()
                .ok_or_else(|| anyhow!("{} table name must be symbol", tbl_idx_arg.span))?;
            let &t_idx = table_map.get(t_nm).ok_or_else(|| {
                let hint = did_you_mean(t_nm, table_map.keys().map(|k| k.as_str()));
                anyhow!("{} unknown table '{}'{}", tbl_idx_arg.span, t_nm, hint)
            })?;
            let td = &tables[t_idx];
            let args: Vec<String> = if let Some(s) = args_expr.as_sym() {
                vec![s.to_string()]
            } else {
                args_expr
                    .as_list()
                    .ok_or_else(|| {
                        anyhow!("{} lookup args must be symbol or list", args_expr.span)
                    })?
                    .iter()
                    .map(|x| {
                        x.as_sym()
                            .ok_or_else(|| anyhow!("{} arg must be slot symbol", x.span))
                            .map(|s| s.to_string())
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            if args.len() != td.key_cols.len() {
                bail!(
                    "{} table '{}' expects {} key args, got {}",
                    expr.span,
                    t_nm,
                    td.key_cols.len(),
                    args.len()
                );
            }
            for (ai, an) in args.iter().enumerate() {
                let sd = slot_map.get(an).ok_or_else(|| {
                    let hint = did_you_mean(an, slot_map.keys().map(|k| k.as_str()));
                    anyhow!("{} unknown lookup arg slot '{}'{}", expr.span, an, hint)
                })?;
                if sd.chart_name != td.key_cols[ai].chart_name {
                    bail!(
                        "{} TypeMismatch in lookup '{}': arg {} ('{}') has chart '{}', expected '{}'",
                        expr.span,
                        t_nm,
                        ai,
                        an,
                        sd.chart_name,
                        td.key_cols[ai].chart_name
                    );
                }
            }
            Ok((
                ValueExpr::LookupTable {
                    table: t_nm.to_string(),
                    args,
                    shard,
                },
                td.val_chart.clone(),
                td.val_is_maybe || lk == "lookup-opt",
            ))
        }
        Some(bs_op @ ("bilinear-slice" | "bilinear-slice-file")) => {
            if xs.len() != 4 {
                bail!("{} ({} selSlot valSlot specOrPath)", expr.span, bs_op);
            }
            let sel_s = xs[1]
                .as_sym()
                .ok_or_else(|| anyhow!("{} selSlot must be symbol", xs[1].span))?
                .to_string();
            let val_s = xs[2]
                .as_sym()
                .ok_or_else(|| anyhow!("{} valSlot must be symbol", xs[2].span))?
                .to_string();
            let slices_spec = &xs[3];
            let (slices, out_ch) = parse_bilinear_slices(
                bs_op == "bilinear-slice-file",
                &sel_s,
                &val_s,
                slices_spec,
                source_dir,
                chart_map,
                slot_map,
            )?;
            Ok((
                ValueExpr::BilinearSlice {
                    sel_slot: sel_s,
                    val_slot: val_s,
                    slices,
                },
                out_ch,
                false,
            ))
        }
        other => bail!("{} unknown value expression {:?}", expr.span, other),
    }
}

/// Solve optimal SwiGLU hinge sharpness `beta` directly from declared `:max-error`,
/// bounded above by IEEE-754 BF16's 7-bit mantissa Nyquist slope ceiling (`115.2 = 0.90 * 128`).
pub fn solve_swiglu_spline_beta(knots: &[(f32, f32)], max_error: f32) -> f32 {
    let slopes: Vec<f32> = knots
        .windows(2)
        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
        .collect();
    let mut sum_abs_ds = 0.0f32;
    for j in 1..slopes.len() {
        sum_abs_ds += (slopes[j] - slopes[j - 1]).abs();
    }
    if sum_abs_ds <= 1e-6 {
        return 24.0;
    }
    let req_beta = (0.30 * sum_abs_ds) / max_error.max(1e-6);
    req_beta.clamp(16.0, 115.2)
}

/// Evaluate exact SwiGLU hinge spline approximation error `max_{x in [lo, hi]} |f_exact(x) - f_swiglu(x)|`.
pub fn verify_swiglu_spline_error(knots: &[(f32, f32)], lo: f32, hi: f32, sharpness: f32) -> f32 {
    let silu = |z: f32| -> f32 { z / (1.0 + (-z).exp()) };
    let slopes: Vec<f32> = knots
        .windows(2)
        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
        .collect();
    let (x0, y0) = knots[0];
    let s0 = slopes[0];

    let eval_exact = |x: f32| -> f32 {
        let mut y = y0 + s0 * (x - x0);
        for j in 1..slopes.len() {
            let ds = slopes[j] - slopes[j - 1];
            y += ds * (x - knots[j].0).max(0.0);
        }
        y
    };
    let eval_swiglu = |x: f32| -> f32 {
        let mut y = y0 + s0 * (x - x0);
        for j in 1..slopes.len() {
            let ds = slopes[j] - slopes[j - 1];
            let u = x - knots[j].0;
            y += ds * (silu(sharpness * u) / sharpness);
        }
        y
    };

    let mut worst = 0.0f32;
    let n_grid = 400usize;
    for i in 0..=n_grid {
        let t = (i as f32) / (n_grid as f32);
        let x = lo + t * (hi - lo);
        let err = (eval_exact(x) - eval_swiglu(x)).abs();
        if err > worst {
            worst = err;
        }
    }
    worst
}

fn parse_bilinear_slices(
    is_file: bool,
    sel_s: &str,
    val_s: &str,
    spec: &SExpr,
    source_dir: &Path,
    chart_map: &HashMap<String, ChartDecl>,
    slot_map: &HashMap<String, SlotDecl>,
) -> Result<(Vec<(String, Vec<(String, String)>)>, String)> {
    let sel_sd = slot_map.get(sel_s).ok_or_else(|| {
        let hint = did_you_mean(sel_s, slot_map.keys().map(|k| k.as_str()));
        anyhow!("{} unknown selector slot '{}'{}", spec.span, sel_s, hint)
    })?;
    let val_sd = slot_map.get(val_s).ok_or_else(|| {
        let hint = did_you_mean(val_s, slot_map.keys().map(|k| k.as_str()));
        anyhow!("{} unknown value slot '{}'{}", spec.span, val_s, hint)
    })?;
    let sel_poles = chart_map[&sel_sd.chart_name].poles();
    let val_poles = chart_map[&val_sd.chart_name].poles();
    if sel_poles.is_empty() || val_poles.is_empty() {
        bail!(
            "{} TypeMismatch: bilinear-slice requires discrete pole charts, got ('{}', '{}')",
            spec.span,
            sel_sd.chart_name,
            val_sd.chart_name
        );
    }

    let raw_slices: Vec<(String, Vec<(String, String)>)> = if is_file {
        let rel = spec.as_str().ok_or_else(|| {
            anyhow!(
                "{} bilinear-slice-file expects JSON file path string",
                spec.span
            )
        })?;
        let p = source_dir.join(rel);
        let parsed: Vec<ExternalBilinearSliceJson> = serde_json::from_slice(
            &std::fs::read(&p).map_err(|e| {
                anyhow!("{} reading bilinear-slice file {:?}: {}", spec.span, p, e)
            })?,
        )
        .map_err(|e| anyhow!("{} parsing bilinear-slice file {:?}: {}", spec.span, p, e))?;
        parsed.into_iter().map(|e| (e.sel, e.map)).collect()
    } else {
        let outer = spec
            .as_list()
            .ok_or_else(|| anyhow!("{} invalid bilinear-slice spec", spec.span))?;
        let mut s_vec = Vec::with_capacity(outer.len());
        for item in outer {
            let l = item.as_list().ok_or_else(|| {
                anyhow!(
                    "{} expected (SelPole ((ValPole OutPole)...))",
                    item.span
                )
            })?;
            if l.len() != 2 {
                bail!(
                    "{} expected (SelPole ((ValPole OutPole)...))",
                    item.span
                );
            }
            let sp = l[0]
                .as_sym()
                .ok_or_else(|| anyhow!("{} selector pole must be symbol", l[0].span))?
                .to_string();
            let pairs_l = l[1]
                .as_list()
                .ok_or_else(|| anyhow!("{} expected ((ValPole OutPole)...)", l[1].span))?;
            let mut inner = Vec::with_capacity(pairs_l.len());
            for p in pairs_l {
                let pl = p
                    .as_list()
                    .ok_or_else(|| anyhow!("{} expected (ValPole OutPole)", p.span))?;
                if pl.len() != 2 {
                    bail!("{} expected (ValPole OutPole)", p.span);
                }
                let vp = pl[0]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} ValPole must be symbol", pl[0].span))?
                    .to_string();
                let op = pl[1]
                    .as_sym()
                    .ok_or_else(|| anyhow!("{} OutPole must be symbol", pl[1].span))?
                    .to_string();
                inner.push((vp, op));
            }
            s_vec.push((sp, inner));
        }
        s_vec
    };

    let mut out_ch_nm = String::new();
    let mut seen_sel = HashSet::new();
    for (sp, inner) in &raw_slices {
        if !sel_poles.contains(sp) {
            bail!(
                "{} invalid selector pole '{}' for chart '{}'",
                spec.span,
                sp,
                sel_sd.chart_name
            );
        }
        if !seen_sel.insert(sp.clone()) {
            bail!("{} duplicate selector pole '{}' in bilinear-slice", spec.span, sp);
        }
        let mut seen_val = HashSet::new();
        for (vp, op) in inner {
            if !val_poles.contains(vp) {
                bail!(
                    "{} invalid value pole '{}' for chart '{}'",
                    spec.span,
                    vp,
                    val_sd.chart_name
                );
            }
            if !seen_val.insert(vp.clone()) {
                bail!(
                    "{} duplicate value pole '{}' under selector '{}' in bilinear-slice",
                    spec.span,
                    vp,
                    sp
                );
            }
            if out_ch_nm.is_empty() {
                out_ch_nm = chart_map
                    .values()
                    .find(|c| c.poles().contains(op))
                    .ok_or_else(|| anyhow!("{} unknown output pole '{}'", spec.span, op))?
                    .name
                    .clone();
            } else if !chart_map[&out_ch_nm].poles().contains(op) {
                bail!(
                    "{} output pole '{}' does not belong to inferred chart '{}'",
                    spec.span,
                    op,
                    out_ch_nm
                );
            }
        }
    }
    if out_ch_nm.is_empty() {
        bail!("{} bilinear-slice cannot be empty", spec.span);
    }
    Ok((raw_slices, out_ch_nm))
}
