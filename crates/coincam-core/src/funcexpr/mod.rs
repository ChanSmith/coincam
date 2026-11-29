//! Function-based heightmaps: Simple-mode expression language (parser, checker,
//! batched evaluator), grid contract shared by CPU/GPU paths, and Simple -> WGSL/GLSL
//! emitters plus the matching shader prelude library.

pub mod emit;
pub mod eval;
pub mod lexer;
pub mod noise;
pub mod parametric;
pub mod parser;
pub mod prelude;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use parser::{BinOp, Expr, ExprKind, Parser, Stmt, UnOp};
use serde::Serialize;

pub use eval::Program;
pub use parametric::{
    convert_parametric_point, eval_parametric_curves, ParametricError, ParametricEvalResult,
    PARAMETRIC_VAR_NAMES,
};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FuncError {
    /// 1-based line; 0 = not tied to a code position.
    pub line: u32,
    /// 1-based column.
    pub col: u32,
    #[serde(rename = "message")]
    pub msg: String,
}

impl FuncError {
    pub fn new(line: u32, col: u32, msg: impl Into<String>) -> Self {
        Self { line, col, msg: msg.into() }
    }
    pub fn general(msg: impl Into<String>) -> Self {
        Self { line: 0, col: 0, msg: msg.into() }
    }
}

impl std::fmt::Display for FuncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.line > 0 {
            write!(f, "{}:{}: {}", self.line, self.col, self.msg)
        } else {
            write!(f, "{}", self.msg)
        }
    }
}

pub fn format_errors(errs: &[FuncError]) -> String {
    errs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join("; ")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuncMode {
    Simple,
    Wgsl,
    Glsl,
}

impl FuncMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "simple" | "expr" | "expression" => Ok(FuncMode::Simple),
            "wgsl" => Ok(FuncMode::Wgsl),
            "glsl" => Ok(FuncMode::Glsl),
            other => Err(format!("unknown function mode '{other}' (expected simple|wgsl|glsl)")),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            FuncMode::Simple => "simple",
            FuncMode::Wgsl => "wgsl",
            FuncMode::Glsl => "glsl",
        }
    }
}

// ---------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------

/// Coordinate variables, in `Coords` struct order.
pub const COORD_NAMES: [&str; 12] = [
    "x", "y", "r", "theta", "x_mm", "y_mm", "r_mm", "R_mm", "tile_ix", "tile_iy", "z", "z_mm",
];

pub const CONST_NAMES: [(&str, f64); 3] = [
    ("pi", std::f64::consts::PI),
    ("tau", std::f64::consts::TAU),
    ("e", std::f64::consts::E),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Builtin {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sinh,
    Cosh,
    Tanh,
    Sqrt,
    Abs,
    Sign,
    Floor,
    Ceil,
    Round,
    Fract,
    Mod,
    Min,
    Max,
    Clamp,
    Mix,
    Step,
    Smoothstep,
    Exp,
    Exp2,
    Log,
    Log2,
    Pow,
    Hypot,
    Radians,
    Degrees,
    Noise2,
    Simplex,
    Fbm,
    Voronoi,
}

pub struct BuiltinInfo {
    pub name: &'static str,
    pub b: Builtin,
    pub min_args: usize,
    pub max_args: usize,
    pub sig: &'static str,
    pub doc: &'static str,
}

macro_rules! bi {
    ($n:expr, $b:ident, $lo:expr, $hi:expr, $sig:expr, $doc:expr) => {
        BuiltinInfo { name: $n, b: Builtin::$b, min_args: $lo, max_args: $hi, sig: $sig, doc: $doc }
    };
}

pub const BUILTINS: &[BuiltinInfo] = &[
    bi!("sin", Sin, 1, 1, "sin(a)", "sine (radians)"),
    bi!("cos", Cos, 1, 1, "cos(a)", "cosine (radians)"),
    bi!("tan", Tan, 1, 1, "tan(a)", "tangent"),
    bi!("asin", Asin, 1, 1, "asin(v)", "arc sine"),
    bi!("acos", Acos, 1, 1, "acos(v)", "arc cosine"),
    bi!("atan", Atan, 1, 2, "atan(v) / atan(y, x)", "arc tangent; 2 args = atan2"),
    bi!("atan2", Atan2, 2, 2, "atan2(y, x)", "angle of (x, y) in [-pi, pi]"),
    bi!("sinh", Sinh, 1, 1, "sinh(v)", "hyperbolic sine"),
    bi!("cosh", Cosh, 1, 1, "cosh(v)", "hyperbolic cosine"),
    bi!("tanh", Tanh, 1, 1, "tanh(v)", "hyperbolic tangent"),
    bi!("sqrt", Sqrt, 1, 1, "sqrt(v)", "square root"),
    bi!("abs", Abs, 1, 1, "abs(v)", "absolute value"),
    bi!("sign", Sign, 1, 1, "sign(v)", "-1, 0 or 1"),
    bi!("floor", Floor, 1, 1, "floor(v)", "round down"),
    bi!("ceil", Ceil, 1, 1, "ceil(v)", "round up"),
    bi!("round", Round, 1, 1, "round(v)", "round to nearest (halves up: floor(v+0.5))"),
    bi!("fract", Fract, 1, 1, "fract(v)", "v - floor(v)"),
    bi!("mod", Mod, 2, 2, "mod(a, b)", "floor-mod: a - b*floor(a/b)"),
    bi!("min", Min, 2, 16, "min(a, b, ...)", "minimum"),
    bi!("max", Max, 2, 16, "max(a, b, ...)", "maximum"),
    bi!("clamp", Clamp, 3, 3, "clamp(v, lo, hi)", "clamp v to [lo, hi]"),
    bi!("mix", Mix, 3, 3, "mix(a, b, t)", "linear interpolation a + (b-a)*t"),
    bi!("step", Step, 2, 2, "step(edge, v)", "0 if v < edge else 1"),
    bi!("smoothstep", Smoothstep, 3, 3, "smoothstep(e0, e1, v)", "Hermite step between e0 and e1"),
    bi!("exp", Exp, 1, 1, "exp(v)", "e^v"),
    bi!("exp2", Exp2, 1, 1, "exp2(v)", "2^v"),
    bi!("log", Log, 1, 1, "log(v)", "natural logarithm"),
    bi!("log2", Log2, 1, 1, "log2(v)", "base-2 logarithm"),
    bi!("pow", Pow, 2, 2, "pow(a, b)", "a^b (negative a allowed for integer b)"),
    bi!("hypot", Hypot, 2, 2, "hypot(a, b)", "sqrt(a*a + b*b)"),
    bi!("radians", Radians, 1, 1, "radians(deg)", "degrees to radians"),
    bi!("degrees", Degrees, 1, 1, "degrees(rad)", "radians to degrees"),
    bi!("noise2", Noise2, 2, 2, "noise2(x, y)", "2D gradient (Perlin) noise, about [-1, 1]"),
    bi!("simplex", Simplex, 2, 2, "simplex(x, y)", "2D simplex noise, about [-1, 1]"),
    bi!("fbm", Fbm, 2, 3, "fbm(x, y, oct=5)", "fractal Brownian motion of noise2 (1..16 octaves), about [-1, 1]"),
    bi!("voronoi", Voronoi, 2, 2, "voronoi(x, y)", "distance to nearest Voronoi feature point (cell size 1), [0, ~1]"),
];

pub fn builtin_by_name(name: &str) -> Option<&'static BuiltinInfo> {
    BUILTINS.iter().find(|b| b.name == name)
}

#[derive(Clone, Debug, Serialize)]
pub struct PreludeName {
    pub name: String,
    pub kind: &'static str,
    pub sig: String,
    pub doc: String,
}

const COORD_DOCS: [&str; 12] = [
    "normalized design x in [-1, 1] (after scale/offset/rotate/aspect; tiled if tiling is on)",
    "normalized design y in [-1, 1]",
    "normalized radius sqrt(x^2 + y^2); 1 = edge of the relief area",
    "angle atan2(y, x) in [-pi, pi], 0 = +X, CCW",
    "coin-face X in mm",
    "coin-face Y in mm",
    "coin-face radius in mm",
    "relief radius in mm (constant)",
    "tile column index (0 without tiling)",
    "tile row index (0 without tiling)",
    "base relief height normalized in [0, 1] (0 when no base relief is provided)",
    "base relief height in mm (z * relief_depth_mm; 0 when no base relief is provided)",
];

/// Autocomplete names for a mode.
pub fn prelude_names(mode: FuncMode) -> Vec<PreludeName> {
    let mut out = Vec::new();
    for (i, n) in COORD_NAMES.iter().enumerate() {
        let name = match mode {
            FuncMode::Simple => n.to_string(),
            _ => format!("c.{n}"),
        };
        out.push(PreludeName { name, kind: "var", sig: n.to_string(), doc: COORD_DOCS[i].to_string() });
    }
    for (n, v) in CONST_NAMES {
        let name = match mode {
            FuncMode::Simple => n.to_string(),
            _ => n.to_uppercase(),
        };
        out.push(PreludeName { name: name.clone(), kind: "const", sig: name, doc: format!("{v}") });
    }
    for b in BUILTINS {
        if mode != FuncMode::Simple && b.name == "atan2" && mode == FuncMode::Glsl {
            // provided by the prelude as well
        }
        out.push(PreludeName {
            name: b.name.to_string(),
            kind: "func",
            sig: b.sig.to_string(),
            doc: b.doc.to_string(),
        });
    }
    if mode != FuncMode::Simple {
        for (n, sig, doc) in [
            ("fc_pow", "fc_pow(a, b)", "pow that allows negative a with integer b (Simple-mode semantics)"),
            ("fc_mod", "fc_mod(a, b)", "floor-mod a - b*floor(a/b)"),
            ("fc_round", "fc_round(v)", "floor(v + 0.5)"),
        ] {
            out.push(PreludeName { name: n.into(), kind: "func", sig: sig.into(), doc: doc.into() });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Checking / compilation
// ---------------------------------------------------------------------------

pub fn is_ident(s: &str) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Validate parameter names (shared by all modes).
pub fn check_param_names(names: &[String]) -> Vec<FuncError> {
    let mut errs = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for n in names {
        if !is_ident(n) {
            errs.push(FuncError::general(format!(
                "parameter name '{n}' is not a valid identifier (letters, digits, _; must not start with a digit)"
            )));
            continue;
        }
        if n.starts_with("fc_") || n.starts_with("__") {
            errs.push(FuncError::general(format!("parameter name '{n}' uses a reserved prefix")));
        }
        if COORD_NAMES.contains(&n.as_str()) {
            errs.push(FuncError::general(format!(
                "parameter name '{n}' collides with the built-in coordinate variable"
            )));
        }
        if prelude::is_reserved_word(n) {
            errs.push(FuncError::general(format!(
                "parameter name '{n}' is a reserved word in WGSL/GLSL"
            )));
        }
        if !seen.insert(n.clone()) {
            errs.push(FuncError::general(format!("duplicate parameter name '{n}'")));
        }
    }
    errs
}

/// Parsed + resolved Simple program (AST form, used by emitters and the compiler).
#[derive(Clone, Debug)]
pub struct SimpleAst {
    pub stmts: Vec<Stmt>,
    pub param_names: Vec<String>,
}

pub fn parse_simple(code: &str) -> Result<Vec<Stmt>, FuncError> {
    let toks = lexer::lex(code, false)?;
    let mut p = Parser::new(&toks);
    p.parse_program()
}

/// Semantic check: names, arities, statement structure. Returns all errors found.
pub fn check_simple(code: &str, param_names: &[String]) -> Result<SimpleAst, Vec<FuncError>> {
    let mut errs = check_param_names(param_names);
    let stmts = match parse_simple(code) {
        Ok(s) => s,
        Err(e) => {
            errs.push(e);
            return Err(errs);
        }
    };
    if stmts.is_empty() {
        errs.push(FuncError::new(1, 1, "empty expression: write an expression such as  0.5 + 0.5*cos(10*r)"));
        return Err(errs);
    }
    let mut defined: Vec<String> = Vec::new();
    let n = stmts.len();
    for (k, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Assign { name, expr, line, col } => {
                check_expr(expr, param_names, &defined, &mut errs);
                if param_names.contains(name) {
                    errs.push(FuncError::new(*line, *col, format!("cannot assign to parameter '{name}'")));
                } else if CONST_NAMES.iter().any(|(c, _)| c == name) && !defined.contains(name) {
                    // allow shadowing constants, fine
                    defined.push(name.clone());
                } else if builtin_by_name(name).is_some() {
                    errs.push(FuncError::new(*line, *col, format!("'{name}' is a built-in function name; pick another variable name")));
                } else if !defined.contains(name) {
                    defined.push(name.clone());
                }
                if k == n - 1 {
                    errs.push(FuncError::new(
                        *line,
                        *col,
                        format!("the last line must be the result expression (e.g. just `{name}`), not an assignment"),
                    ));
                }
            }
            Stmt::Expr(e) => {
                check_expr(e, param_names, &defined, &mut errs);
                if k != n - 1 {
                    errs.push(FuncError::new(
                        e.line,
                        e.col,
                        "only the last line may be a bare expression; use `name = expr` for intermediate values",
                    ));
                }
            }
        }
    }
    if errs.is_empty() {
        Ok(SimpleAst { stmts, param_names: param_names.to_vec() })
    } else {
        errs.sort_by_key(|e| (e.line, e.col));
        Err(errs)
    }
}

fn suggest(name: &str, cands: &[&str]) -> String {
    let mut best: Option<(&str, usize)> = None;
    for c in cands {
        let d = edit_distance(name, c);
        if d <= 2 && best.map(|b| d < b.1).unwrap_or(true) {
            best = Some((c, d));
        }
    }
    best.map(|(c, _)| format!(" (did you mean '{c}'?)")).unwrap_or_default()
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

fn check_expr(e: &Expr, params: &[String], defined: &[String], errs: &mut Vec<FuncError>) {
    match &e.kind {
        ExprKind::Num(_) => {}
        ExprKind::Var(name) => {
            let ok = defined.contains(name)
                || COORD_NAMES.contains(&name.as_str())
                || params.contains(name)
                || CONST_NAMES.iter().any(|(c, _)| c == name);
            if !ok {
                let mut cands: Vec<&str> = COORD_NAMES.to_vec();
                cands.extend(params.iter().map(|s| s.as_str()));
                cands.extend(defined.iter().map(|s| s.as_str()));
                cands.extend(CONST_NAMES.iter().map(|c| c.0));
                let hint = if builtin_by_name(name).is_some() {
                    format!(" ('{name}' is a function; call it like {name}(...))")
                } else {
                    suggest(name, &cands)
                };
                errs.push(FuncError::new(e.line, e.col, format!("unknown variable '{name}'{hint}")));
            }
        }
        ExprKind::Unary(_, a) => check_expr(a, params, defined, errs),
        ExprKind::Bin(_, a, b) => {
            check_expr(a, params, defined, errs);
            check_expr(b, params, defined, errs);
        }
        ExprKind::Ternary(c, a, b) => {
            check_expr(c, params, defined, errs);
            check_expr(a, params, defined, errs);
            check_expr(b, params, defined, errs);
        }
        ExprKind::Call(name, args) => {
            for a in args {
                check_expr(a, params, defined, errs);
            }
            match builtin_by_name(name) {
                None => {
                    let cands: Vec<&str> = BUILTINS.iter().map(|b| b.name).collect();
                    errs.push(FuncError::new(
                        e.line,
                        e.col,
                        format!("unknown function '{name}'{}", suggest(name, &cands)),
                    ));
                }
                Some(b) => {
                    if args.len() < b.min_args || args.len() > b.max_args {
                        let want = if b.min_args == b.max_args {
                            format!("{}", b.min_args)
                        } else if b.max_args >= 16 {
                            format!("at least {}", b.min_args)
                        } else {
                            format!("{} to {}", b.min_args, b.max_args)
                        };
                        errs.push(FuncError::new(
                            e.line,
                            e.col,
                            format!("{name}() takes {want} argument(s), got {}  — usage: {}", args.len(), b.sig),
                        ));
                    }
                }
            }
        }
    }
}

/// Parse + check + compile Simple code into an executable program.
pub fn compile_simple(code: &str, param_names: &[String]) -> Result<Program, Vec<FuncError>> {
    let ast = check_simple(code, param_names)?;
    Ok(eval::compile(&ast))
}

// ---------------------------------------------------------------------------
// Grid contract
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct GridSpec {
    pub nx: usize,
    pub ny: usize,
    pub x0: f64,
    pub y0: f64,
    pub dx: f64,
    pub dy: f64,
    /// `x = a0*X + a1*Y + a2`, `y = a3*X + a4*Y + a5` (coin mm -> normalized design).
    pub affine: [f64; 6],
    pub r_mm: f64,
    pub tile_input: bool,
    pub tile_mirror: bool,
    pub supersample: u32,
}

impl GridSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self.nx == 0 || self.ny == 0 {
            return Err("grid must be non-empty (nx, ny > 0)".into());
        }
        if self.nx.saturating_mul(self.ny) > 16384 * 16384 {
            return Err(format!("grid {}x{} is too large", self.nx, self.ny));
        }
        if ![1, 2, 3, 4, 8].contains(&self.supersample) {
            return Err(format!("supersample must be 1, 2 or 4 (got {})", self.supersample));
        }
        if !(self.x0.is_finite() && self.y0.is_finite() && self.dx.is_finite() && self.dy.is_finite())
        {
            return Err("grid origin/spacing must be finite".into());
        }
        if self.affine.iter().any(|v| !v.is_finite()) {
            return Err("affine must be finite".into());
        }
        Ok(())
    }

    #[inline]
    pub fn sub_offset(&self, m: u32) -> f64 {
        let s = self.supersample.max(1) as f64;
        (m as f64 + 0.5) / s - 0.5
    }
}

#[inline]
pub fn tile_coord(u: f64, mirror: bool) -> (f64, f64) {
    let k = ((u + 1.0) * 0.5).floor();
    let mut l = u - 2.0 * k;
    if mirror && k.rem_euclid(2.0) != 0.0 {
        l = -l;
    }
    (l, k)
}

/// Coordinates for fractional grid position (fi, fj) (cell units).
#[inline]
pub fn coords_at(spec: &GridSpec, fi: f64, fj: f64) -> [f64; 12] {
    let xm = spec.x0 + fi * spec.dx;
    let ym = spec.y0 + fj * spec.dy;
    let a = &spec.affine;
    let mut x = a[0] * xm + a[1] * ym + a[2];
    let mut y = a[3] * xm + a[4] * ym + a[5];
    let (mut tix, mut tiy) = (0.0, 0.0);
    if spec.tile_input {
        let (lx, kx) = tile_coord(x, spec.tile_mirror);
        let (ly, ky) = tile_coord(y, spec.tile_mirror);
        x = lx;
        y = ly;
        tix = kx;
        tiy = ky;
    }
    let r = (x * x + y * y).sqrt();
    let theta = y.atan2(x);
    let rmm = (xm * xm + ym * ym).sqrt();
    [x, y, r, theta, xm, ym, rmm, spec.r_mm, tix, tiy, 0.0, 0.0]
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct GridStats {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub nan_count: u64,
    pub count: u64,
    pub min_all: Option<f64>,
    pub max_all: Option<f64>,
    pub nan_count_all: u64,
}

/// Stats over the relief area (untiled normalized r <= 1 at cell centers) and overall.
pub fn grid_stats(spec: &GridSpec, data: &[f32]) -> GridStats {
    let mut st = GridStats::default();
    let a = &spec.affine;
    let (mut mn, mut mx) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut mna, mut mxa) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 0..spec.ny {
        let ym = spec.y0 + j as f64 * spec.dy;
        let row = &data[j * spec.nx..(j + 1) * spec.nx];
        for (i, &v) in row.iter().enumerate() {
            let xm = spec.x0 + i as f64 * spec.dx;
            let x = a[0] * xm + a[1] * ym + a[2];
            let y = a[3] * xm + a[4] * ym + a[5];
            let inside = x * x + y * y <= 1.0 + 1e-9;
            let v = v as f64;
            if v.is_finite() {
                mna = mna.min(v);
                mxa = mxa.max(v);
                if inside {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            } else {
                st.nan_count_all += 1;
                if inside {
                    st.nan_count += 1;
                }
            }
            if inside {
                st.count += 1;
            }
        }
    }
    if mn <= mx {
        st.min = Some(mn);
        st.max = Some(mx);
    }
    if mna <= mxa {
        st.min_all = Some(mna);
        st.max_all = Some(mxa);
    }
    st
}

#[derive(Clone, Debug, PartialEq)]
pub enum EvalError {
    Compile(Vec<FuncError>),
    Invalid(String),
    Cancelled,
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::Compile(e) => write!(f, "func compile error at {}", format_errors(e)),
            EvalError::Invalid(s) => write!(f, "{s}"),
            EvalError::Cancelled => write!(f, "cancelled"),
        }
    }
}

/// Global cancellation generation: `cancel_all()` bumps it; evaluations started
/// before the bump stop at their next checkpoint.
static CANCEL_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn cancel_generation() -> u64 {
    CANCEL_GEN.load(Ordering::SeqCst)
}
pub fn cancel_all() {
    CANCEL_GEN.fetch_add(1, Ordering::SeqCst);
}
pub fn is_cancelled_since(gen: u64) -> bool {
    CANCEL_GEN.load(Ordering::Relaxed) != gen
}

/// Cancellation token checked between rows/chunks.
pub struct CancelToken<'a> {
    pub flag: Option<&'a AtomicBool>,
    pub gen: u64,
}

impl<'a> CancelToken<'a> {
    pub fn new(flag: Option<&'a AtomicBool>) -> Self {
        Self { flag, gen: cancel_generation() }
    }
    pub fn cancelled(&self) -> bool {
        self.flag.map(|f| f.load(Ordering::Relaxed)).unwrap_or(false) || is_cancelled_since(self.gen)
    }
}

/// Evaluate a compiled Simple program over a grid (CPU; rayon-parallel when enabled).
pub fn eval_grid_cpu(
    prog: &Program,
    param_values: &[f64],
    spec: &GridSpec,
    cancel: &CancelToken<'_>,
    base_z: Option<&[f32]>,
    relief_depth_mm: f32,
) -> Result<Vec<f32>, EvalError> {
    spec.validate().map_err(EvalError::Invalid)?;
    if param_values.len() != prog.n_params {
        return Err(EvalError::Invalid(format!(
            "expected {} parameter value(s), got {}",
            prog.n_params,
            param_values.len()
        )));
    }
    eval::eval_grid(prog, param_values, spec, cancel, base_z, relief_depth_mm)
}

/// Convenience: compile + evaluate Simple code.
pub fn eval_simple_grid(
    code: &str,
    param_names: &[String],
    param_values: &[f64],
    spec: &GridSpec,
    cancel: &CancelToken<'_>,
    base_z: Option<&[f32]>,
    relief_depth_mm: f32,
) -> Result<Vec<f32>, EvalError> {
    let prog = compile_simple(code, param_names).map_err(EvalError::Compile)?;
    eval_grid_cpu(&prog, param_values, spec, cancel, base_z, relief_depth_mm)
}

/// Evaluate Simple code at a single point (fi, fj in grid cells, no supersampling).
pub fn eval_point(prog: &Program, param_values: &[f64], spec: &GridSpec, fi: f64, fj: f64) -> f64 {
    let c = coords_at(spec, fi, fj);
    prog.eval_scalar(&c, param_values)
}

/// Deterministic 64-bit FNV-1a hash (hex) of mode + code + params, used as raster key.
pub fn raster_key(mode: &str, code: &str, param_names: &[String], param_values: &[f64]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    feed(mode.as_bytes());
    feed(code.as_bytes());
    let mut pairs: Vec<(&String, f64)> = param_names.iter().zip(param_values.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    for (n, v) in pairs {
        feed(n.as_bytes());
        feed(&v.to_le_bytes());
    }
    format!("{h:016x}")
}

/// Map of param name -> value convenience.
pub fn params_map(names: &[String], values: &[f64]) -> HashMap<String, f64> {
    names.iter().cloned().zip(values.iter().copied()).collect()
}

// helpers for other modules
pub(crate) fn unop_symbol(op: UnOp) -> &'static str {
    match op {
        UnOp::Neg => "-",
        UnOp::Not => "!",
    }
}

pub(crate) fn _binop(op: BinOp) -> &'static str {
    op.symbol()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::SideReliefSetup;

    #[test]
    fn test_prelude_names_include_z_and_z_mm() {
        for mode in [FuncMode::Simple, FuncMode::Wgsl, FuncMode::Glsl] {
            let names: Vec<String> = prelude_names(mode).into_iter().map(|p| p.name).collect();
            let expected_z = if mode == FuncMode::Simple { "z" } else { "c.z" };
            let expected_z_mm = if mode == FuncMode::Simple { "z_mm" } else { "c.z_mm" };
            assert!(
                names.iter().any(|n| n == expected_z),
                "missing {expected_z} in {mode:?} prelude_names"
            );
            assert!(
                names.iter().any(|n| n == expected_z_mm),
                "missing {expected_z_mm} in {mode:?} prelude_names"
            );
        }
    }

    #[test]
    fn test_simple_cpu_z_and_z_mm() {
        let spec = GridSpec {
            nx: 8,
            ny: 6,
            x0: -1.0,
            y0: -1.0,
            dx: 0.25,
            dy: 0.25,
            affine: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            r_mm: 16.0,
            tile_input: false,
            tile_mirror: false,
            supersample: 2,
        };
        let total = spec.nx * spec.ny;
        let base_z: Vec<f32> = (0..total).map(|i| i as f32 / (total - 1) as f32).collect();
        let depth_mm = 1.25_f32;
        let token = CancelToken::new(None);

        // With base_z present: z == base_z[idx], z_mm == z * depth_mm
        let out_with = eval_simple_grid(
            "z * 2.0 + z_mm",
            &[],
            &[],
            &spec,
            &token,
            Some(&base_z),
            depth_mm,
        )
        .unwrap();
        for (i, &v) in out_with.iter().enumerate() {
            let expected = base_z[i] * 2.0 + base_z[i] * depth_mm;
            assert!(
                (v - expected).abs() < 1e-5,
                "idx {i}: got {v}, expected {expected}"
            );
        }

        // Without base_z: z and z_mm are 0.0
        let out_without =
            eval_simple_grid("z + z_mm + 0.5", &[], &[], &spec, &token, None, depth_mm).unwrap();
        for (i, &v) in out_without.iter().enumerate() {
            assert!((v - 0.5).abs() < 1e-6, "idx {i}: got {v}, expected 0.5");
        }
    }

    #[test]
    fn test_side_relief_setup_overlay_serde_defaults_and_compat() {
        // Deserializing legacy JSON without new fields uses defaults
        let legacy: SideReliefSetup = serde_json::from_str(r#"{"func_overlay_field_only": true}"#).unwrap();
        assert_eq!(legacy.func_overlay_source_type, "function");
        assert_eq!(legacy.func_overlay_image_filename, None);
        assert!(!legacy.func_overlay_image_invert);
        assert_eq!(legacy.func_overlay_mask_mode, "all");
        assert!(legacy.func_overlay_field_only);
        assert_eq!(legacy.effective_overlay_mask_mode(), "field_only");

        // Explicit model_only overrides legacy field_only
        let model_only: SideReliefSetup = serde_json::from_str(
            r#"{"func_overlay_field_only": true, "func_overlay_mask_mode": "model_only"}"#,
        )
        .unwrap();
        assert_eq!(model_only.effective_overlay_mask_mode(), "model_only");
    }
}
