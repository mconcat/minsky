//! Homoiconic Lisp Macro Expander & Module Includer for `Minsky` (`.msk`).
//! Supports `(include "path.msk")` (with embedded `@std/ffi.msk` fallback for portable installs),
//! `(defmacro name (params...) body)` (including `&rest`), quasiquote / unquote / unquote-splicing,
//! keyword-protected `(defcircuit ...)` / `(expand-circuit ...)`, macro call-site backtraces,
//! and algebraic pole generators (`range-poles`).

use crate::sexpr::{parse_str, SExpr, SExprKind, Span};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Embedded standard relational FFI macro library (`std/ffi.msk`), compiled directly into `minskyc`
/// so standalone binaries installed via `cargo install` work from any working directory.
pub const EMBEDDED_STD_FFI_MSK: &str = include_str!("../std/ffi.msk");

const RESERVED_CIRCUIT_HEADS: &[&str] = &[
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
    "init",
    "init-when",
    "replace",
    "replace-when",
    "accum",
    "accum-when",
    "clear",
    "match",
    "attend",
    "and",
    "pole=",
    "just?",
    "nothing?",
    "chart=",
    "sym=",
    "slot",
    "const-pole",
    "const-scalar",
    "copy",
    "rotate",
    "slide",
    "spline",
    "map-poles",
    "lookup",
    "lookup-opt",
    "lookup-shard",
    "bilinear-slice",
    "bilinear-slice-file",
    "global",
    "nearest",
    "at-offset",
    "window",
    "nearest-excl-self",
];

#[derive(Debug, Clone)]
struct MacroDef {
    params: Vec<String>,
    rest_param: Option<String>,
    body: Vec<SExpr>,
}

#[derive(Debug, Clone)]
struct CircuitDef {
    params: Vec<String>,
    sections: Vec<SExpr>,
}

pub struct MacroEnv {
    macros: HashMap<String, MacroDef>,
    circuits: HashMap<String, CircuitDef>,
    included: Vec<PathBuf>,
    included_virtual: HashSet<String>,
}

impl Default for MacroEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroEnv {
    pub fn new() -> Self {
        Self {
            macros: HashMap::new(),
            circuits: HashMap::new(),
            included: Vec::new(),
            included_virtual: HashSet::new(),
        }
    }

    pub fn load_and_expand_file(&mut self, path: &Path) -> Result<Vec<SExpr>> {
        let canon = path
            .canonicalize()
            .with_context(|| format!("resolving Minsky source {:?}", path))?;
        if self.included.contains(&canon) {
            return Ok(Vec::new());
        }
        self.included.push(canon.clone());
        let src = std::fs::read_to_string(&canon)
            .with_context(|| format!("reading {:?}", canon))?;
        let raw_forms = parse_str(canon.display().to_string(), &src)?;
        let base_dir = canon.parent().unwrap_or_else(|| Path::new("."));
        self.expand_toplevel_forms(raw_forms, base_dir)
    }

    pub fn expand_str(&mut self, virtual_name: &str, src: &str, base_dir: &Path) -> Result<Vec<SExpr>> {
        let raw_forms = parse_str(virtual_name.to_string(), src)?;
        self.expand_toplevel_forms(raw_forms, base_dir)
    }

    fn is_std_ffi_include(rel: &str) -> bool {
        rel == "@std/ffi.msk"
            || rel == "std/ffi.msk"
            || rel == "../std/ffi.msk"
            || rel.ends_with("/std/ffi.msk")
    }

    fn expand_toplevel_forms(&mut self, forms: Vec<SExpr>, base_dir: &Path) -> Result<Vec<SExpr>> {
        let mut out = Vec::new();
        for form in forms {
            match form.head_sym() {
                Some("include") => {
                    let xs = form
                        .as_list()
                        .ok_or_else(|| anyhow!("{} expected (include \"path.msk\")", form.span))?;
                    if xs.len() != 2 {
                        bail!("{} (include \"path.msk\") expects 1 path string", form.span);
                    }
                    let rel = xs[1]
                        .as_str()
                        .ok_or_else(|| anyhow!("{} include path must be string", xs[1].span))?;
                    let inc_path = base_dir.join(rel);
                    if rel != "@std/ffi.msk" && inc_path.exists() {
                        let mut sub = self.load_and_expand_file(&inc_path)?;
                        out.append(&mut sub);
                    } else if Self::is_std_ffi_include(rel) {
                        if self.included_virtual.insert("@std/ffi.msk".to_string()) {
                            let raw_std = parse_str("@std/ffi.msk", EMBEDDED_STD_FFI_MSK)?;
                            let mut sub = self.expand_toplevel_forms(raw_std, base_dir)?;
                            out.append(&mut sub);
                        }
                    } else {
                        let mut sub = self.load_and_expand_file(&inc_path)?;
                        out.append(&mut sub);
                    }
                }
                Some("defmacro") => {
                    self.register_macro(&form)?;
                }
                Some("defcircuit") => {
                    self.register_circuit(&form)?;
                }
                _ => {
                    let exp = self.expand_expr(form, 0)?;
                    if exp.head_sym() == Some("progn") {
                        if let Some(xs) = exp.as_list() {
                            for sub in &xs[1..] {
                                out.push(self.expand_expr(sub.clone(), 0)?);
                            }
                        }
                    } else {
                        out.push(exp);
                    }
                }
            }
        }
        Ok(out)
    }

    fn register_macro(&mut self, form: &SExpr) -> Result<()> {
        let xs = form
            .as_list()
            .ok_or_else(|| anyhow!("{} expected (defmacro ...)", form.span))?;
        if xs.len() < 4 {
            bail!(
                "{} (defmacro name (params...) body...) requires >= 4 elements",
                form.span
            );
        }
        let name = xs[1]
            .as_sym()
            .ok_or_else(|| anyhow!("{} macro name must be a symbol", xs[1].span))?
            .to_string();
        let raw_params = xs[2]
            .as_list()
            .ok_or_else(|| anyhow!("{} macro parameter list must be (...)", xs[2].span))?;
        let mut params = Vec::new();
        let mut rest_param = None;
        let mut i = 0;
        while i < raw_params.len() {
            let p = raw_params[i]
                .as_sym()
                .ok_or_else(|| anyhow!("{} macro param must be symbol", raw_params[i].span))?;
            if p == "&rest" {
                if i + 1 != raw_params.len() - 1 {
                    bail!(
                        "{} &rest must be followed by exactly 1 parameter name at end of param list",
                        raw_params[i].span
                    );
                }
                let rp = raw_params[i + 1].as_sym().ok_or_else(|| {
                    anyhow!("{} &rest param must be symbol", raw_params[i + 1].span)
                })?;
                rest_param = Some(rp.to_string());
                break;
            }
            params.push(p.to_string());
            i += 1;
        }
        self.macros.insert(
            name,
            MacroDef {
                params,
                rest_param,
                body: xs[3..].to_vec(),
            },
        );
        Ok(())
    }

    fn register_circuit(&mut self, form: &SExpr) -> Result<()> {
        let xs = form
            .as_list()
            .ok_or_else(|| anyhow!("{} expected (defcircuit ...)", form.span))?;
        if xs.len() < 4 {
            bail!(
                "{} (defcircuit name (params...) (:attn ...) (:mlp ...))",
                form.span
            );
        }
        let name = xs[1]
            .as_sym()
            .ok_or_else(|| anyhow!("{} circuit name must be symbol", xs[1].span))?
            .to_string();
        let raw_params = xs[2]
            .as_list()
            .ok_or_else(|| anyhow!("{} circuit params must be list", xs[2].span))?;
        let mut params = Vec::new();
        let mut seen = HashSet::new();
        for rp in raw_params {
            let p_str = rp
                .as_sym()
                .ok_or_else(|| anyhow!("{} circuit param must be symbol", rp.span))?;
            if RESERVED_CIRCUIT_HEADS.contains(&p_str) {
                bail!(
                    "{} circuit parameter '{}' cannot shadow reserved Minsky keyword '{}'",
                    rp.span,
                    p_str,
                    p_str
                );
            }
            if !seen.insert(p_str.to_string()) {
                bail!("{} duplicate circuit parameter '{}'", rp.span, p_str);
            }
            params.push(p_str.to_string());
        }
        self.circuits.insert(
            name,
            CircuitDef {
                params,
                sections: xs[3..].to_vec(),
            },
        );
        Ok(())
    }

    fn expand_quasiquote(
        &self,
        expr: &SExpr,
        bindings: &HashMap<String, Vec<SExpr>>,
        macro_name: &str,
        call_span: &Span,
    ) -> Result<SExpr> {
        match &expr.kind {
            SExprKind::List(xs) if !xs.is_empty() => {
                if xs[0].as_sym() == Some("unquote") {
                    if xs.len() != 2 {
                        bail!("{} unquote expects 1 argument", expr.span);
                    }
                    return self.eval_macro_val(&xs[1], bindings, macro_name, call_span);
                }
                let mut out_items = Vec::with_capacity(xs.len());
                for item in xs {
                    if let Some(sub) = item.as_list() {
                        if !sub.is_empty() && sub[0].as_sym() == Some("unquote-splicing") {
                            if sub.len() != 2 {
                                bail!("{} unquote-splicing expects 1 argument", item.span);
                            }
                            let spliced =
                                self.eval_macro_list(&sub[1], bindings, macro_name, call_span)?;
                            out_items.extend(spliced);
                            continue;
                        }
                    }
                    out_items.push(self.expand_quasiquote(
                        item,
                        bindings,
                        macro_name,
                        call_span,
                    )?);
                }
                Ok(SExpr::list(
                    out_items,
                    expr.span.with_expansion(macro_name, call_span.clone()),
                ))
            }
            _ => {
                let mut c = expr.clone();
                c.span = c.span.with_expansion(macro_name, call_span.clone());
                Ok(c)
            }
        }
    }

    fn eval_macro_val(
        &self,
        expr: &SExpr,
        bindings: &HashMap<String, Vec<SExpr>>,
        macro_name: &str,
        call_span: &Span,
    ) -> Result<SExpr> {
        match &expr.kind {
            SExprKind::Sym(s) => {
                if let Some(vals) = bindings.get(s) {
                    if vals.len() == 1 {
                        return Ok(vals[0].clone());
                    }
                    return Ok(SExpr::list(
                        vals.clone(),
                        expr.span.with_expansion(macro_name, call_span.clone()),
                    ));
                }
                let mut c = expr.clone();
                c.span = c.span.with_expansion(macro_name, call_span.clone());
                Ok(c)
            }
            SExprKind::List(xs) if !xs.is_empty() && xs[0].as_sym() == Some("quasiquote") => {
                if xs.len() != 2 {
                    bail!("{} quasiquote expects 1 argument", expr.span);
                }
                self.expand_quasiquote(&xs[1], bindings, macro_name, call_span)
            }
            SExprKind::List(xs) if !xs.is_empty() && xs[0].as_sym() == Some("quote") => {
                if xs.len() != 2 {
                    bail!("{} quote expects 1 argument", expr.span);
                }
                let mut c = xs[1].clone();
                c.span = c.span.with_expansion(macro_name, call_span.clone());
                Ok(c)
            }
            _ => {
                let mut c = expr.clone();
                c.span = c.span.with_expansion(macro_name, call_span.clone());
                Ok(c)
            }
        }
    }

    fn eval_macro_list(
        &self,
        expr: &SExpr,
        bindings: &HashMap<String, Vec<SExpr>>,
        macro_name: &str,
        call_span: &Span,
    ) -> Result<Vec<SExpr>> {
        if let Some(s) = expr.as_sym() {
            if let Some(vals) = bindings.get(s) {
                return Ok(vals.clone());
            }
        }
        let v = self.eval_macro_val(expr, bindings, macro_name, call_span)?;
        if let Some(xs) = v.as_list() {
            Ok(xs.to_vec())
        } else {
            Ok(vec![v])
        }
    }

    pub fn expand_expr(&self, expr: SExpr, depth: usize) -> Result<SExpr> {
        if depth > 64 {
            bail!(
                "{} macro expansion exceeded max recursion depth 64",
                expr.span
            );
        }
        let xs = match &expr.kind {
            SExprKind::List(l) if !l.is_empty() => l,
            _ => return Ok(expr),
        };

        // 1. Built-in pole generator `(range-poles "Y" 0 99 :pad 2)`
        if xs[0].as_sym() == Some("range-poles") {
            return expand_range_poles(xs, &expr.span);
        }

        // 2. `(layer idx (expand-circuit cname args...))` and `(at-layer host_l (expand-circuit ...))`
        if matches!(xs[0].as_sym(), Some("layer" | "at-layer")) && xs.len() >= 3 {
            let mut new_layer_items = vec![xs[0].clone(), xs[1].clone()];
            for sec in &xs[2..] {
                if sec.head_sym() == Some("expand-circuit") {
                    let c_xs = sec
                        .as_list()
                        .ok_or_else(|| anyhow!("{} expected (expand-circuit ...)", sec.span))?;
                    if c_xs.len() < 2 {
                        bail!("{} (expand-circuit circuitName args...)", sec.span);
                    }
                    let cname = c_xs[1]
                        .as_sym()
                        .ok_or_else(|| anyhow!("{} circuit name must be symbol", c_xs[1].span))?;
                    let cdef = self
                        .circuits
                        .get(cname)
                        .ok_or_else(|| anyhow!("{} unknown circuit '{}'", sec.span, cname))?
                        .clone();
                    let args = &c_xs[2..];
                    if args.len() != cdef.params.len() {
                        bail!(
                            "{} circuit '{}' expects {} args, got {}",
                            sec.span,
                            cname,
                            cdef.params.len(),
                            args.len()
                        );
                    }
                    let mut subst = HashMap::new();
                    for (p, a) in cdef.params.iter().zip(args.iter()) {
                        subst.insert(p.clone(), a.clone());
                    }
                    for c_sec in &cdef.sections {
                        let replaced = substitute_symbols(c_sec, &subst, cname, &sec.span, false);
                        new_layer_items.push(self.expand_expr(replaced, depth + 1)?);
                    }
                } else {
                    new_layer_items.push(self.expand_expr(sec.clone(), depth + 1)?);
                }
            }
            return Ok(SExpr::list(new_layer_items, expr.span));
        }

        // 3. Userland `(defmacro ...)` call
        if let Some(head) = xs[0].as_sym() {
            if let Some(mdef) = self.macros.get(head).cloned() {
                let args = &xs[1..];
                if mdef.rest_param.is_none() && args.len() != mdef.params.len() {
                    bail!(
                        "{} macro '{}' expects {} arguments, got {}",
                        expr.span,
                        head,
                        mdef.params.len(),
                        args.len()
                    );
                }
                if mdef.rest_param.is_some() && args.len() < mdef.params.len() {
                    bail!(
                        "{} macro '{}' expects at least {} arguments, got {}",
                        expr.span,
                        head,
                        mdef.params.len(),
                        args.len()
                    );
                }
                let mut bindings: HashMap<String, Vec<SExpr>> = HashMap::new();
                for (i, p) in mdef.params.iter().enumerate() {
                    bindings.insert(p.clone(), vec![args[i].clone()]);
                }
                if let Some(rp) = &mdef.rest_param {
                    bindings.insert(rp.clone(), args[mdef.params.len()..].to_vec());
                }

                let expanded = if mdef.body.len() == 1 {
                    self.eval_macro_val(&mdef.body[0], &bindings, head, &expr.span)?
                } else {
                    let mut seq = vec![SExpr::sym("progn", expr.span.clone())];
                    for b in &mdef.body {
                        seq.push(self.eval_macro_val(b, &bindings, head, &expr.span)?);
                    }
                    SExpr::list(seq, expr.span.clone())
                };
                return self.expand_expr(expanded, depth + 1);
            }
        }

        // 4. Recurse into list elements, flattening any nested `(progn ...)` inside `(:attn ...)`, `(:mlp ...)`, `(match ...)`
        let mut out_items = Vec::with_capacity(xs.len());
        for item in xs {
            let exp_item = self.expand_expr(item.clone(), depth + 1)?;
            if exp_item.head_sym() == Some("progn") {
                if let Some(sub) = exp_item.as_list() {
                    for s in &sub[1..] {
                        out_items.push(s.clone());
                    }
                }
            } else {
                out_items.push(exp_item);
            }
        }
        Ok(SExpr::list(out_items, expr.span))
    }
}

fn substitute_symbols(
    expr: &SExpr,
    subst: &HashMap<String, SExpr>,
    circuit_name: &str,
    call_span: &Span,
    is_list_head: bool,
) -> SExpr {
    match &expr.kind {
        SExprKind::Sym(s) => {
            if !(is_list_head && RESERVED_CIRCUIT_HEADS.contains(&s.as_str())) {
                if let Some(rep) = subst.get(s) {
                    return rep.clone();
                }
            }
            let mut c = expr.clone();
            c.span = c.span.with_expansion(circuit_name, call_span.clone());
            c
        }
        SExprKind::List(xs) => SExpr::list(
            xs.iter()
                .enumerate()
                .map(|(i, x)| substitute_symbols(x, subst, circuit_name, call_span, i == 0))
                .collect(),
            expr.span.with_expansion(circuit_name, call_span.clone()),
        ),
        _ => {
            let mut c = expr.clone();
            c.span = c.span.with_expansion(circuit_name, call_span.clone());
            c
        }
    }
}

fn expand_range_poles(xs: &[SExpr], sp: &Span) -> Result<SExpr> {
    if xs.len() < 4 {
        bail!("{} (range-poles prefix lo hi [:pad N])", sp);
    }
    let prefix = xs[1]
        .as_str()
        .ok_or_else(|| anyhow!("{} range-poles prefix must be string", xs[1].span))?;
    let lo = xs[2]
        .as_int()
        .ok_or_else(|| anyhow!("{} range-poles lo must be int", xs[2].span))?;
    let hi = xs[3]
        .as_int()
        .ok_or_else(|| anyhow!("{} range-poles hi must be int", xs[3].span))?;
    if hi < lo || (hi - lo) > 4096 {
        bail!(
            "{} range-poles requires lo <= hi and (hi - lo) <= 4096 (got {}..={})",
            sp,
            lo,
            hi
        );
    }
    let mut pad: usize = 0;
    let mut i = 4;
    while i + 1 < xs.len() {
        match xs[i].as_kw() {
            Some("pad") => {
                let p = xs[i + 1]
                    .as_int()
                    .ok_or_else(|| anyhow!("{} :pad must be non-negative int", xs[i + 1].span))?;
                if !(0..=16).contains(&p) {
                    bail!("{} :pad must lie in 0..=16", xs[i + 1].span);
                }
                pad = p as usize;
            }
            other => bail!("{} unknown range-poles option :{:?}", xs[i].span, other),
        }
        i += 2;
    }
    if i != xs.len() {
        bail!("{} trailing argument in range-poles", xs[i].span);
    }
    let mut poles = Vec::with_capacity((hi - lo + 1) as usize);
    for v in lo..=hi {
        let name = if pad > 0 {
            format!("{}{:0width$}", prefix, v, width = pad)
        } else {
            format!("{}{}", prefix, v)
        };
        poles.push(SExpr::sym(name, sp.clone()));
    }
    Ok(SExpr::list(poles, sp.clone()))
}
