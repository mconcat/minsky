//! Typed Geometric AST & Intermediate Representation (MIR) for `Minsky` (`.msk`).
//! Zero dead fields: every AST node and contract parameter is statically verified and lowered to physical weights.

use crate::sexpr::Span;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub enum ChartGeometry {
    Simplex {
        poles: Vec<String>,
    },
    Polytope {
        dim: usize,
        poles: Vec<String>,
        clusters: Vec<(f64, Vec<String>)>,
    },
    Cycle {
        periods: Vec<usize>,
        poles: Vec<String>,
    },
    Scalar {
        lo: f64,
        hi: f64,
    },
    EnumJL {
        max_entries: usize,
        min_margin: f64,
        poles: Vec<String>,
    },
    SymbolForall {
        dim: usize,
    },
}

#[derive(Debug, Clone)]
pub struct ChartDecl {
    pub name: String,
    pub geom: ChartGeometry,
    pub intrinsic_dim: usize,
    /// Realized worst-case cosine similarity `max_{p != q} <u_p, u_q>` between distinct poles.
    pub worst_rival_cos: f64,
    pub span: Span,
}

impl ChartDecl {
    pub fn poles(&self) -> &[String] {
        match &self.geom {
            ChartGeometry::Simplex { poles }
            | ChartGeometry::Polytope { poles, .. }
            | ChartGeometry::Cycle { poles, .. }
            | ChartGeometry::EnumJL { poles, .. } => poles.as_slice(),
            ChartGeometry::Scalar { .. } | ChartGeometry::SymbolForall { .. } => &[],
        }
    }

    pub fn cone_width(&self, is_optional: bool) -> usize {
        if is_optional {
            1 + self.intrinsic_dim
        } else {
            self.intrinsic_dim
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependentFiberCond {
    pub parent_slot: String,
    pub parent_pole: String,
}

/// Physical residual subspace pinning (`:in-span (:atlas AtlasId "tensor_key")`).
/// Bridges forward weight-space compilation with reverse AutoInterp / SAE chart discovery.
#[derive(Debug, Clone)]
pub struct PhysicalSpanRef {
    pub atlas_name: String,
    pub tensor_name: String,
    pub dual_reader_tensor: Option<String>,
    pub threshold_tensor: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AtlasDecl {
    pub name: String,
    pub path: PathBuf,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct SlotDecl {
    pub name: String,
    pub chart_name: String,
    pub is_optional: bool,
    pub gain: f32,
    pub when_fiber: Option<DependentFiberCond>,
    /// Optional physical subspace basis pinned directly from an external `.safetensors` atlas.
    pub pinned_span: Option<PhysicalSpanRef>,
    /// True if this slot is an automatically synthesized shadow buffer for post-`attend` CMOS regeneration.
    pub is_attn_raw_shadow: bool,
    pub span: Span,
}

/// Declarative initial value assigned to a slot by `(defvocab ...)` in standalone modules.
#[derive(Debug, Clone)]
pub enum VocabSlotInit {
    Pole(String),
    Scalar(f32),
    SymbolLit(String),
}

#[derive(Debug, Clone)]
pub struct VocabEntryDecl {
    pub surface: String,
    pub inits: Vec<(String, VocabSlotInit)>,
}

#[derive(Debug, Clone)]
pub struct VocabDecl {
    pub bos_token: String,
    pub default_inits: Vec<(String, VocabSlotInit)>,
    pub entries: Vec<VocabEntryDecl>,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum UnembedSpec {
    /// Map discrete chart poles (`Simplex`, `Polytope`, `Cycle`, `EnumJL`) to vocabulary token strings.
    PoleTokens {
        slot: String,
        scale: f32,
        pole_to_tok: Vec<(String, String)>,
    },
    /// Project a 1D `Scalar` slot onto two or more anchor tokens via exact quadratic-equivalent linear scoring.
    ScalarBuckets {
        slot: String,
        scale: f32,
        anchors: Vec<(f32, String)>,
    },
}

#[derive(Debug, Clone)]
pub struct KeyColSpec {
    pub chart_name: String,
    pub is_maybe: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TableKeyPat {
    /// Wildcard `_`: unconstrained key column (omitted from gate conjunction -> 1 single 2-neuron gate).
    Wildcard,
    /// `Nothing` on a `(Maybe Chart)` column.
    Empty,
    /// Concrete pole `Pole` or `(Just Pole)`.
    Pole(String),
}

#[derive(Debug, Clone)]
pub struct TableRow {
    pub keys: Vec<TableKeyPat>,
    /// `Some(pole)` or `None` (for `(Maybe Chart)` `Nothing`).
    pub val: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TableDecl {
    pub name: String,
    pub key_cols: Vec<KeyColSpec>,
    pub val_chart: String,
    pub val_is_maybe: bool,
    pub max_entries: usize,
    pub min_margin: f64,
    pub max_error: f64,
    pub neurons: Option<usize>,
    pub rows: Vec<TableRow>,
    /// Static cone threshold `tau_k` computed & verified by the Perceptron Conjunction Margin Pass.
    pub verified_tau_k: Vec<f64>,
    pub verified_partial_margin: f64,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum GuardExpr {
    Always,
    PoleEq { slot: String, pole: String },
    IsJust { slot: String },
    IsNothing { slot: String },
    /// Bilinear chart/symbol inner-product equality (`(chart= q k)` or `(sym= q k)` in `:attn :match`).
    ChartEq { q_slot: String, k_slot: String },
    All(Vec<GuardExpr>),
}

#[derive(Debug, Clone)]
pub enum RopeKernel {
    Global,
    AtOffset(usize),
    Window { min_d: usize, max_d: usize },
    Nearest { slope: f32 },
    NearestExclSelf { max_d: usize },
}

#[derive(Debug, Clone)]
pub enum ExtractSpec {
    Slot(String),
    ConstPole { chart: String, pole: String },
}

#[derive(Debug, Clone)]
pub struct AttendStmt {
    pub guard: GuardExpr,
    /// In `defgraft` mode, if `final_dest_slot` lives beyond the current layer,
    /// `raw_dest_slot` is `<slot>__raw_L<idx>` and the compiler auto-emits a 1-slot CMOS Digital Regenerator in `:mlp`.
    pub raw_dest_slot: String,
    pub final_dest_slot: String,
    pub key_match: GuardExpr,
    pub where_kernel: RopeKernel,
    pub extract: ExtractSpec,
    pub sharpness: f32,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteKind {
    Init,
    Replace,
    Accum,
}

#[derive(Debug, Clone)]
pub enum ValueExpr {
    ConstPole {
        chart: String,
        pole: String,
    },
    ConstScalar {
        chart: String,
        val: f32,
    },
    CopySlot(String),
    MapPoles {
        slot: String,
        pairs: Vec<(String, String)>,
    },
    LookupTable {
        table: String,
        args: Vec<String>,
        shard: Option<(usize, usize)>,
    },
    BilinearSlice {
        sel_slot: String,
        val_slot: String,
        /// For each selector pole `sel_p`, maps `(val_pole -> out_pole)`.
        slices: Vec<(String, Vec<(String, String)>)>,
    },
    /// Harmonic `SO(2)^m` group rotation `(rotate cycleSlot deltaSteps)` on `defcycle` charts.
    RotateCycle {
        slot: String,
        step: i32,
    },
    /// 1D affine scalar transform `(slide scalarSlot :scale a :shift b)` on `defscalar` charts.
    SlideScalar {
        slot: String,
        scale: f32,
        shift: f32,
    },
    /// 1D piecewise-linear SwiGLU spline `(spline scalarSlot ((x0 y0) (x1 y1) ...) :max-error eps)` on `defscalar` charts.
    SplineScalar {
        slot: String,
        knots: Vec<(f32, f32)>,
        max_error: f32,
        solved_beta: f32,
    },
    /// Compiler-generated 1-slot CMOS Digital Regenerator (`__raw -> final_dest_slot`).
    Regenerate {
        raw_slot: String,
    },
}

#[derive(Debug, Clone)]
pub enum MlpStmt {
    Write {
        write_kind: WriteKind,
        guard: GuardExpr,
        dest_slot: String,
        expr: ValueExpr,
        span: Span,
    },
    Clear {
        slots: Vec<String>,
        span: Span,
    },
}

#[derive(Debug, Clone)]
pub enum ExportHostTarget {
    ToAnswerFiber {
        /// Explicit single-token target vocabulary surfaces (e.g. `["0", "1", ..., "9"]` or `["Yes", "No"]`).
        target_tokens: Vec<String>,
        scale: f32,
        slot: String,
    },
}

#[derive(Debug, Clone)]
pub struct LayerDecl {
    pub index: usize,
    pub host_layer: Option<usize>,
    pub attn: Vec<AttendStmt>,
    pub mlp: Vec<MlpStmt>,
    pub export_host: Option<ExportHostTarget>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraftMemoryMode {
    /// Exact orthogonal residual width extension `D -> D + ext_dim` (`0` = auto-size to peak guest columns; `KL == 0.0` outside scope).
    ExtendWidth {
        ext_dim: usize,
    },
    /// Zero-parameter-growth (`\Delta\text{Params} == 0`) Generalized Schur-Complement Evacuation:
    /// actively vacates & compensates def-use-scoped residual dark-fiber subspaces, SwiGLU MLP channels,
    /// and packed GQA KV-groups in-place without changing any tensor shapes or `config.json` dimensions.
    SchurInPlace {
        guest_dim: usize,
    },
    /// Constant-width uncompensated passive dark-fiber null-space embedding inside existing `D` (experimental baseline).
    OverlayScope {
        null_dim: usize,
    },
}

impl GraftMemoryMode {
    pub fn guest_dim(&self) -> usize {
        match self {
            GraftMemoryMode::ExtendWidth { ext_dim } => *ext_dim,
            GraftMemoryMode::SchurInPlace { guest_dim } => *guest_dim,
            GraftMemoryMode::OverlayScope { null_dim } => *null_dim,
        }
    }
}

#[derive(Debug, Clone)]
pub enum EnrichMode {
    /// Donor entity post-MLP vector replacement `y_full(donor) - y_full(target)` (e.g., country record cloning).
    EntityDonor,
    /// Contrastive trait vector `+- scale * 0.5 * (mean(pos_pole) - mean(neg_pole))` (e.g., gender/category trait).
    ContrastiveTrait {
        pos_pole: String,
        neg_pole: String,
        scale: f32,
    },
}

#[derive(Debug, Clone)]
pub struct EnrichLexDecl {
    pub host_layer: usize,
    pub probe_name: String,
    pub mode: EnrichMode,
    pub bindings: Vec<(String, String)>,
    pub span: Span,
}

/// Double-Zero CMOS presence lock specification for `(read-local-chart ...)`.
#[derive(Debug, Clone)]
pub enum ChartLockSpec {
    /// Unconditional token-level FFI digitizer (`up_proj = w_c1`).
    Unlocked,
    /// Locked on a single guest slot's presence cone `r_c0(slot)`.
    LockOnSlot(String),
    /// Locked on the disjunction (`sum`) of mutually-exclusive guest slots `r_c0(s1) + r_c0(s2) + ...`.
    LockAny(Vec<String>),
    /// Per-pole guest presence lock: each pole `p` locks onto `r_c0(slot_p)`.
    LockPerPole(Vec<(String, String)>),
}

#[derive(Debug, Clone)]
pub enum LocalChartSource {
    /// Fit linear probe & threshold from named probe entry in `(defprobes "...")` (`None` ridge_lambda => automatic GCV).
    FromProbe(String),
    /// Import pre-extracted physical reader weights directly from `(defatlas ...)`.
    InSpan(PhysicalSpanRef),
}

#[derive(Debug, Clone)]
pub struct ReadLocalChartDecl {
    pub host_layer: usize,
    pub dest_slot: String,
    pub chart_name: String,
    pub source: LocalChartSource,
    pub lock: ChartLockSpec,
    /// Explicit L2 ridge penalty `:lambda`, or `None` for closed-form Generalized Cross-Validation (`:lambda :auto`).
    pub ridge_lambda: Option<f64>,
    pub emits_clock: bool,
    pub require_clock: bool,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub struct StandaloneTarget {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rope_theta: f64,
    pub max_context: usize,
}

#[derive(Debug, Clone)]
pub struct GraftTarget {
    pub host_model: String,
    pub host_layers: Vec<usize>,
    pub mode: GraftMemoryMode,
    pub max_context: usize,
}

#[derive(Debug, Clone)]
pub enum ModuleMode {
    Standalone(StandaloneTarget),
    Graft(GraftTarget),
}

#[derive(Debug, Clone)]
pub struct SubspaceSlice {
    pub slot_name: String,
    pub start_col: usize,
    pub width: usize,
    /// True when pinned to an external physical `:in-span` `.safetensors` basis (uses `0` synthetic cols).
    pub is_pinned_external: bool,
}

#[derive(Debug, Clone)]
pub struct CheckedProgram {
    pub name: String,
    pub mode: ModuleMode,
    pub atlases: Vec<AtlasDecl>,
    pub probes_path: Option<PathBuf>,
    pub vocab: Option<VocabDecl>,
    pub unembeds: Vec<UnembedSpec>,
    pub charts: Vec<ChartDecl>,
    pub slots: Vec<SlotDecl>,
    pub tables: Vec<TableDecl>,
    pub enrich_lex: Vec<EnrichLexDecl>,
    pub read_local_charts: Vec<ReadLocalChartDecl>,
    pub layers: Vec<LayerDecl>,
    pub slices: Vec<SubspaceSlice>,
    pub peak_cols_used: usize,
    pub total_budget_cols: usize,
}
