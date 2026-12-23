//! S-expression lexer, parser, diagnostic source-snippet renderer, and pretty-printer for `Minsky` (`.msk`).
//! Supports line comments `;`, strings `"..."`, integers, floats, `:keywords`, symbols,
//! lists `(...)` / `[...]`, and reader macros `'`, `` ` ``, `,`, `,@`.

use anyhow::{bail, Result};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub file: String,
    pub line: usize,
    pub col: usize,
    /// Optional `(macro_or_circuit_name, call_site_span)` chain for macro expansion diagnostics.
    pub expanded_from: Option<Box<(String, Span)>>,
}

impl Span {
    pub fn new(file: impl Into<String>, line: usize, col: usize) -> Self {
        Self {
            file: file.into(),
            line,
            col,
            expanded_from: None,
        }
    }

    pub fn with_expansion(&self, macro_name: impl Into<String>, call_site: Span) -> Self {
        let mut out = self.clone();
        if out.expanded_from.is_none() {
            out.expanded_from = Some(Box::new((macro_name.into(), call_site)));
        }
        out
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.file, self.line, self.col)?;
        if let Some(ref box_pair) = self.expanded_from {
            write!(f, " (in expansion of '{}' at {})", box_pair.0, box_pair.1)?;
        }
        Ok(())
    }
}

/// Decorate any error message starting with `file:line:col` with a 2-line source snippet and caret `^`.
pub fn format_diagnostic_with_snippet(err_msg: &str, embedded_std_ffi: Option<&str>) -> String {
    let first_line = err_msg.lines().next().unwrap_or(err_msg);
    let Some((loc_part, _rest)) = first_line.split_once(' ') else {
        return err_msg.to_string();
    };
    let mut rsplit = loc_part.rsplitn(3, ':');
    let Some(col_s) = rsplit.next() else {
        return err_msg.to_string();
    };
    let Some(line_s) = rsplit.next() else {
        return err_msg.to_string();
    };
    let Some(file_s) = rsplit.next() else {
        return err_msg.to_string();
    };
    let (Ok(line_no), Ok(col_no)) = (line_s.parse::<usize>(), col_s.parse::<usize>()) else {
        return err_msg.to_string();
    };
    if line_no == 0 {
        return err_msg.to_string();
    }

    let content_opt: Option<String> = if file_s == "@std/ffi.msk" {
        embedded_std_ffi.map(|s| s.to_string())
    } else {
        std::fs::read_to_string(file_s).ok()
    };
    let Some(content) = content_opt else {
        return err_msg.to_string();
    };
    let Some(src_line) = content.lines().nth(line_no - 1) else {
        return err_msg.to_string();
    };
    let caret_pad = " ".repeat(col_no.saturating_sub(1));
    let gutter_w = line_no.to_string().len();
    let pad_g = " ".repeat(gutter_w);
    format!(
        "error: {}\n {} |\n {:>width$} | {}\n {} | {}^",
        err_msg,
        pad_g,
        line_no,
        src_line,
        pad_g,
        caret_pad,
        width = gutter_w
    )
}

#[derive(Debug, Clone)]
pub enum SExprKind {
    Int(i64),
    Float(f64),
    Str(String),
    Keyword(String), // stored without leading ':'
    Sym(String),
    List(Vec<SExpr>),
}

#[derive(Debug, Clone)]
pub struct SExpr {
    pub kind: SExprKind,
    pub span: Span,
}

impl SExpr {
    pub fn sym(name: impl Into<String>, span: Span) -> Self {
        Self {
            kind: SExprKind::Sym(name.into()),
            span,
        }
    }

    pub fn list(items: Vec<SExpr>, span: Span) -> Self {
        Self {
            kind: SExprKind::List(items),
            span,
        }
    }

    pub fn as_sym(&self) -> Option<&str> {
        match &self.kind {
            SExprKind::Sym(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_kw(&self) -> Option<&str> {
        match &self.kind {
            SExprKind::Keyword(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match &self.kind {
            SExprKind::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match &self.kind {
            SExprKind::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match &self.kind {
            SExprKind::Float(v) => Some(*v),
            SExprKind::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match &self.kind {
            SExprKind::Sym(s) if s == "t" || s == "true" => Some(true),
            SExprKind::Sym(s) if s == "nil" || s == "false" => Some(false),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[SExpr]> {
        match &self.kind {
            SExprKind::List(xs) => Some(xs.as_slice()),
            _ => None,
        }
    }

    pub fn head_sym(&self) -> Option<&str> {
        self.as_list()?.first()?.as_sym()
    }

    pub fn pretty(&self, indent: usize) -> String {
        match &self.kind {
            SExprKind::Int(v) => v.to_string(),
            SExprKind::Float(v) => {
                let s = format!("{}", v);
                if s.contains('.') || s.contains('e') {
                    s
                } else {
                    format!("{}.0", s)
                }
            }
            SExprKind::Str(s) => format!("{:?}", s),
            SExprKind::Keyword(k) => format!(":{}", k),
            SExprKind::Sym(s) => s.clone(),
            SExprKind::List(xs) => {
                if xs.is_empty() {
                    return "()".to_string();
                }
                let flat_parts: Vec<String> = xs.iter().map(|x| x.pretty(0)).collect();
                let flat_len: usize = flat_parts.iter().map(|s| s.len() + 1).sum();
                let has_nested = xs
                    .iter()
                    .any(|x| matches!(x.kind, SExprKind::List(ref l) if l.len() > 3));
                if flat_len <= 78 && !has_nested {
                    return format!("({})", flat_parts.join(" "));
                }
                let pad = " ".repeat(indent + 2);
                let mut out = format!("({}", xs[0].pretty(indent + 2));
                for item in &xs[1..] {
                    out.push('\n');
                    out.push_str(&pad);
                    out.push_str(&item.pretty(indent + 2));
                }
                out.push(')');
                out
            }
        }
    }
}

struct Parser<'a> {
    file: String,
    chars: Vec<char>,
    pos: usize,
    line: usize,
    col: usize,
    _phantom: std::marker::PhantomData<&'a ()>,
}

impl<'a> Parser<'a> {
    fn new(file: impl Into<String>, src: &'a str) -> Self {
        Self {
            file: file.into(),
            chars: src.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
            _phantom: std::marker::PhantomData,
        }
    }

    fn span(&self) -> Span {
        Span::new(self.file.clone(), self.line, self.col)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.chars.get(self.pos).copied()?;
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_ws_and_comments(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.bump();
            } else if ch == ';' {
                while let Some(c) = self.bump() {
                    if c == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn is_delim(ch: char) -> bool {
        ch.is_whitespace() || matches!(ch, '(' | ')' | '[' | ']' | '"' | ';' | '\'' | '`' | ',')
    }

    fn parse_string(&mut self, sp: Span) -> Result<SExpr> {
        self.bump(); // consume opening '"'
        let mut s = String::new();
        while let Some(ch) = self.bump() {
            if ch == '"' {
                return Ok(SExpr {
                    kind: SExprKind::Str(s),
                    span: sp,
                });
            } else if ch == '\\' {
                match self.bump() {
                    Some('n') => s.push('\n'),
                    Some('r') => s.push('\r'),
                    Some('t') => s.push('\t'),
                    Some('"') => s.push('"'),
                    Some('\\') => s.push('\\'),
                    Some(other) => {
                        s.push('\\');
                        s.push(other);
                    }
                    None => bail!("{} unterminated escape in string", sp),
                }
            } else {
                s.push(ch);
            }
        }
        bail!("{} unterminated string literal", sp)
    }

    fn parse_list(&mut self, sp: Span, close: char) -> Result<SExpr> {
        self.bump(); // consume '(' or '['
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            match self.peek() {
                None => bail!("{} unclosed list, expected '{}'", sp, close),
                Some(c) if c == close => {
                    self.bump();
                    return Ok(SExpr::list(items, sp));
                }
                Some(bad @ (')' | ']')) => {
                    let bad_sp = self.span();
                    self.bump();
                    bail!(
                        "{} mismatched closing delimiter '{}', expected '{}'",
                        bad_sp,
                        bad,
                        close
                    );
                }
                _ => items.push(self.parse_expr()?),
            }
        }
    }

    fn parse_expr(&mut self) -> Result<SExpr> {
        self.skip_ws_and_comments();
        let sp = self.span();
        let ch = match self.peek() {
            Some(c) => c,
            None => bail!("{} unexpected EOF", sp),
        };

        match ch {
            '(' => self.parse_list(sp, ')'),
            '[' => self.parse_list(sp, ']'),
            ')' | ']' => bail!("{} unexpected closing delimiter '{}'", sp, ch),
            '"' => self.parse_string(sp),
            '\'' => {
                self.bump();
                let inner = self.parse_expr()?;
                Ok(SExpr::list(vec![SExpr::sym("quote", sp.clone()), inner], sp))
            }
            '`' => {
                self.bump();
                let inner = self.parse_expr()?;
                Ok(SExpr::list(
                    vec![SExpr::sym("quasiquote", sp.clone()), inner],
                    sp,
                ))
            }
            ',' => {
                self.bump();
                if self.peek() == Some('@') {
                    self.bump();
                    let inner = self.parse_expr()?;
                    Ok(SExpr::list(
                        vec![SExpr::sym("unquote-splicing", sp.clone()), inner],
                        sp,
                    ))
                } else {
                    let inner = self.parse_expr()?;
                    Ok(SExpr::list(
                        vec![SExpr::sym("unquote", sp.clone()), inner],
                        sp,
                    ))
                }
            }
            _ => {
                let mut tok = String::new();
                while let Some(c) = self.peek() {
                    if Self::is_delim(c) {
                        break;
                    }
                    tok.push(c);
                    self.bump();
                }
                if let Some(kw) = tok.strip_prefix(':') {
                    if kw.is_empty() {
                        bail!("{} empty keyword ':'", sp);
                    }
                    return Ok(SExpr {
                        kind: SExprKind::Keyword(kw.to_string()),
                        span: sp,
                    });
                }
                if let Ok(iv) = tok.parse::<i64>() {
                    return Ok(SExpr {
                        kind: SExprKind::Int(iv),
                        span: sp,
                    });
                }
                if (tok.contains('.') || tok.contains('e') || tok.contains('E'))
                    && tok.chars().any(|c| c.is_ascii_digit())
                {
                    if let Ok(fv) = tok.parse::<f64>() {
                        return Ok(SExpr {
                            kind: SExprKind::Float(fv),
                            span: sp,
                        });
                    }
                }
                Ok(SExpr {
                    kind: SExprKind::Sym(tok),
                    span: sp,
                })
            }
        }
    }
}

pub fn parse_str(file: impl Into<String>, src: &str) -> Result<Vec<SExpr>> {
    let mut p = Parser::new(file, src);
    let mut forms = Vec::new();
    loop {
        p.skip_ws_and_comments();
        if p.peek().is_none() {
            break;
        }
        forms.push(p.parse_expr()?);
    }
    Ok(forms)
}
