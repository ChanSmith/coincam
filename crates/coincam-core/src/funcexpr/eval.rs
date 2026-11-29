//! Batched stack-machine evaluator for Simple programs.

use super::noise;
use super::parser::{BinOp, Expr, ExprKind, Stmt, UnOp};
use super::{builtin_by_name, coords_at, Builtin, CancelToken, EvalError, GridSpec, SimpleAst, CONST_NAMES, COORD_NAMES};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum F1 {
    Neg,
    Not,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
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
    Exp,
    Exp2,
    Log,
    Log2,
    Radians,
    Degrees,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum F2 {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Atan2,
    Min,
    Max,
    Step,
    Hypot,
    Noise2,
    Simplex,
    Voronoi,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum F3 {
    Select,
    Clamp,
    Mix,
    Smoothstep,
    Fbm,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Const(f64),
    Load(u16),
    Store(u16),
    U(F1),
    B(F2),
    T(F3),
}

#[derive(Clone, Debug)]
pub struct Program {
    pub ops: Vec<Op>,
    pub n_slots: usize,
    pub n_params: usize,
    pub max_stack: usize,
}

pub const PARAM_BASE: usize = 12;

struct Compiler<'a> {
    ops: Vec<Op>,
    coord_names: &'a [&'a str],
    params: &'a [String],
    locals: Vec<String>,
    depth: usize,
    max_depth: usize,
}

impl<'a> Compiler<'a> {
    fn push(&mut self, op: Op) {
        match op {
            Op::Const(_) | Op::Load(_) => self.depth += 1,
            Op::Store(_) => self.depth -= 1,
            Op::U(_) => {}
            Op::B(_) => self.depth -= 1,
            Op::T(_) => self.depth -= 2,
        }
        self.max_depth = self.max_depth.max(self.depth);
        self.ops.push(op);
    }

    fn slot_of(&self, name: &str) -> Option<usize> {
        if let Some(i) = self.locals.iter().position(|l| l == name) {
            return Some(PARAM_BASE + self.params.len() + i);
        }
        if let Some(i) = self.coord_names.iter().position(|c| *c == name) {
            return Some(i);
        }
        if let Some(i) = self.params.iter().position(|p| p == name) {
            return Some(PARAM_BASE + i);
        }
        None
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Num(v) => self.push(Op::Const(*v)),
            ExprKind::Var(n) => {
                if let Some(s) = self.slot_of(n) {
                    self.push(Op::Load(s as u16));
                } else if let Some((_, v)) = CONST_NAMES.iter().find(|(c, _)| c == n) {
                    self.push(Op::Const(*v));
                } else {
                    self.push(Op::Const(f64::NAN));
                }
            }
            ExprKind::Unary(op, a) => {
                self.expr(a);
                self.push(Op::U(match op {
                    UnOp::Neg => F1::Neg,
                    UnOp::Not => F1::Not,
                }));
            }
            ExprKind::Bin(op, a, b) => {
                self.expr(a);
                self.expr(b);
                self.push(Op::B(match op {
                    BinOp::Add => F2::Add,
                    BinOp::Sub => F2::Sub,
                    BinOp::Mul => F2::Mul,
                    BinOp::Div => F2::Div,
                    BinOp::Mod => F2::Mod,
                    BinOp::Pow => F2::Pow,
                    BinOp::Lt => F2::Lt,
                    BinOp::Le => F2::Le,
                    BinOp::Gt => F2::Gt,
                    BinOp::Ge => F2::Ge,
                    BinOp::Eq => F2::Eq,
                    BinOp::Ne => F2::Ne,
                    BinOp::And => F2::And,
                    BinOp::Or => F2::Or,
                }));
            }
            ExprKind::Ternary(c, a, b) => {
                self.expr(c);
                self.expr(a);
                self.expr(b);
                self.push(Op::T(F3::Select));
            }
            ExprKind::Call(name, args) => {
                let b = builtin_by_name(name).map(|b| b.b);
                let Some(b) = b else {
                    self.push(Op::Const(f64::NAN));
                    return;
                };
                let un = |f: F1| Some(f);
                let f1 = match b {
                    Builtin::Sin => un(F1::Sin),
                    Builtin::Cos => un(F1::Cos),
                    Builtin::Tan => un(F1::Tan),
                    Builtin::Asin => un(F1::Asin),
                    Builtin::Acos => un(F1::Acos),
                    Builtin::Atan if args.len() == 1 => un(F1::Atan),
                    Builtin::Sinh => un(F1::Sinh),
                    Builtin::Cosh => un(F1::Cosh),
                    Builtin::Tanh => un(F1::Tanh),
                    Builtin::Sqrt => un(F1::Sqrt),
                    Builtin::Abs => un(F1::Abs),
                    Builtin::Sign => un(F1::Sign),
                    Builtin::Floor => un(F1::Floor),
                    Builtin::Ceil => un(F1::Ceil),
                    Builtin::Round => un(F1::Round),
                    Builtin::Fract => un(F1::Fract),
                    Builtin::Exp => un(F1::Exp),
                    Builtin::Exp2 => un(F1::Exp2),
                    Builtin::Log => un(F1::Log),
                    Builtin::Log2 => un(F1::Log2),
                    Builtin::Radians => un(F1::Radians),
                    Builtin::Degrees => un(F1::Degrees),
                    _ => None,
                };
                if let Some(f) = f1 {
                    self.expr(&args[0]);
                    self.push(Op::U(f));
                    return;
                }
                let f2 = match b {
                    Builtin::Atan | Builtin::Atan2 => Some(F2::Atan2),
                    Builtin::Mod => Some(F2::Mod),
                    Builtin::Pow => Some(F2::Pow),
                    Builtin::Step => Some(F2::Step),
                    Builtin::Hypot => Some(F2::Hypot),
                    Builtin::Noise2 => Some(F2::Noise2),
                    Builtin::Simplex => Some(F2::Simplex),
                    Builtin::Voronoi => Some(F2::Voronoi),
                    _ => None,
                };
                if let Some(f) = f2 {
                    self.expr(&args[0]);
                    self.expr(&args[1]);
                    self.push(Op::B(f));
                    return;
                }
                match b {
                    Builtin::Min | Builtin::Max => {
                        let f = if b == Builtin::Min { F2::Min } else { F2::Max };
                        self.expr(&args[0]);
                        for a in &args[1..] {
                            self.expr(a);
                            self.push(Op::B(f));
                        }
                    }
                    Builtin::Fbm => {
                        self.expr(&args[0]);
                        self.expr(&args[1]);
                        if args.len() > 2 {
                            self.expr(&args[2]);
                        } else {
                            self.push(Op::Const(5.0));
                        }
                        self.push(Op::T(F3::Fbm));
                    }
                    Builtin::Clamp | Builtin::Mix | Builtin::Smoothstep => {
                        for a in args {
                            self.expr(a);
                        }
                        self.push(Op::T(match b {
                            Builtin::Clamp => F3::Clamp,
                            Builtin::Mix => F3::Mix,
                            _ => F3::Smoothstep,
                        }));
                    }
                    _ => self.push(Op::Const(f64::NAN)),
                }
            }
        }
    }
}

pub fn compile(ast: &SimpleAst) -> Program {
    compile_with_coords(ast, &COORD_NAMES)
}

pub fn compile_with_coords(ast: &SimpleAst, coord_names: &[&str]) -> Program {
    debug_assert!(coord_names.len() <= PARAM_BASE);
    let mut c = Compiler {
        ops: Vec::new(),
        coord_names,
        params: &ast.param_names,
        locals: Vec::new(),
        depth: 0,
        max_depth: 0,
    };
    for st in &ast.stmts {
        match st {
            Stmt::Assign { name, expr, .. } => {
                c.expr(expr);
                let slot = match c.slot_of(name) {
                    Some(s) if s < PARAM_BASE || s >= PARAM_BASE + ast.param_names.len() => s,
                    _ => {
                        c.locals.push(name.clone());
                        PARAM_BASE + ast.param_names.len() + c.locals.len() - 1
                    }
                };
                c.push(Op::Store(slot as u16));
            }
            Stmt::Expr(e) => c.expr(e),
        }
    }
    let n_slots = PARAM_BASE + ast.param_names.len() + c.locals.len();
    Program { ops: c.ops, n_slots, n_params: ast.param_names.len(), max_stack: c.max_depth.max(1) }
}

// ---------------------------------------------------------------------------
// Scalar semantics (shared by batch + scalar paths)
// ---------------------------------------------------------------------------

#[inline]
fn b2f(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[inline]
pub fn fmod_floor(a: f64, b: f64) -> f64 {
    a - b * (a / b).floor()
}

#[inline]
pub fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        v * 0.0
    }
}

#[inline]
pub fn powf(a: f64, b: f64) -> f64 {
    a.powf(b)
}

#[inline]
fn f1(f: F1, v: f64) -> f64 {
    match f {
        F1::Neg => -v,
        F1::Not => b2f(v == 0.0),
        F1::Sin => v.sin(),
        F1::Cos => v.cos(),
        F1::Tan => v.tan(),
        F1::Asin => v.asin(),
        F1::Acos => v.acos(),
        F1::Atan => v.atan(),
        F1::Sinh => v.sinh(),
        F1::Cosh => v.cosh(),
        F1::Tanh => v.tanh(),
        F1::Sqrt => v.sqrt(),
        F1::Abs => v.abs(),
        F1::Sign => sign(v),
        F1::Floor => v.floor(),
        F1::Ceil => v.ceil(),
        F1::Round => (v + 0.5).floor(),
        F1::Fract => v - v.floor(),
        F1::Exp => v.exp(),
        F1::Exp2 => v.exp2(),
        F1::Log => v.ln(),
        F1::Log2 => v.log2(),
        F1::Radians => v * (std::f64::consts::PI / 180.0),
        F1::Degrees => v * (180.0 / std::f64::consts::PI),
    }
}

#[inline]
fn f2(f: F2, a: f64, b: f64) -> f64 {
    match f {
        F2::Add => a + b,
        F2::Sub => a - b,
        F2::Mul => a * b,
        F2::Div => a / b,
        F2::Mod => fmod_floor(a, b),
        F2::Pow => powf(a, b),
        F2::Lt => b2f(a < b),
        F2::Le => b2f(a <= b),
        F2::Gt => b2f(a > b),
        F2::Ge => b2f(a >= b),
        F2::Eq => b2f(a == b),
        F2::Ne => b2f(a != b),
        F2::And => b2f(a != 0.0 && b != 0.0),
        F2::Or => b2f(a != 0.0 || b != 0.0),
        F2::Atan2 => a.atan2(b),
        F2::Min => {
            if b < a {
                b
            } else {
                a
            }
        }
        F2::Max => {
            if b > a {
                b
            } else {
                a
            }
        }
        F2::Step => b2f(b >= a),
        F2::Hypot => (a * a + b * b).sqrt(),
        F2::Noise2 => noise::noise2(a, b),
        F2::Simplex => noise::simplex(a, b),
        F2::Voronoi => noise::voronoi(a, b),
    }
}

#[inline]
fn f3(f: F3, a: f64, b: f64, c: f64) -> f64 {
    match f {
        F3::Select => {
            if a != 0.0 {
                b
            } else {
                c
            }
        }
        F3::Clamp => {
            let v = if a < b { b } else { a };
            if v > c {
                c
            } else {
                v
            }
        }
        F3::Mix => a + (b - a) * c,
        F3::Smoothstep => {
            let t = ((c - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        F3::Fbm => noise::fbm(a, b, c),
    }
}

impl Program {
    /// Evaluate at a single point. `coords` = up to `PARAM_BASE` coordinate values.
    pub fn eval_scalar(&self, coords: &[f64], params: &[f64]) -> f64 {
        let mut slots = vec![0.0f64; self.n_slots];
        let n = coords.len().min(PARAM_BASE);
        slots[..n].copy_from_slice(&coords[..n]);
        slots[PARAM_BASE..PARAM_BASE + self.n_params].copy_from_slice(&params[..self.n_params]);
        let mut st: Vec<f64> = Vec::with_capacity(self.max_stack + 1);
        for op in &self.ops {
            match *op {
                Op::Const(v) => st.push(v),
                Op::Load(s) => st.push(slots[s as usize]),
                Op::Store(s) => slots[s as usize] = st.pop().unwrap_or(f64::NAN),
                Op::U(f) => {
                    let v = st.pop().unwrap();
                    st.push(f1(f, v));
                }
                Op::B(f) => {
                    let b = st.pop().unwrap();
                    let a = st.pop().unwrap();
                    st.push(f2(f, a, b));
                }
                Op::T(f) => {
                    let c = st.pop().unwrap();
                    let b = st.pop().unwrap();
                    let a = st.pop().unwrap();
                    st.push(f3(f, a, b, c));
                }
            }
        }
        st.pop().unwrap_or(f64::NAN)
    }
}

pub const LANES: usize = 256;

/// Per-thread scratch for batched evaluation.
pub struct Workspace {
    slots: Vec<Vec<f64>>,
    stack: Vec<Vec<f64>>,
}

impl Workspace {
    pub fn new(prog: &Program, params: &[f64]) -> Self {
        let mut slots = vec![vec![0.0f64; LANES]; prog.n_slots];
        for (i, p) in params.iter().enumerate().take(prog.n_params) {
            slots[PARAM_BASE + i].fill(*p);
        }
        Self { slots, stack: vec![vec![0.0f64; LANES]; prog.max_stack + 1] }
    }

    pub fn coord_slot(&mut self, k: usize) -> &mut [f64] {
        &mut self.slots[k]
    }

    /// Run on `n` lanes (coordinate slots must be filled). Result in returned slice.
    pub fn run(&mut self, prog: &Program, n: usize) -> &[f64] {
        let mut sp = 0usize;
        let stack = &mut self.stack;
        let slots = &mut self.slots;
        for op in &prog.ops {
            match *op {
                Op::Const(v) => {
                    stack[sp][..n].fill(v);
                    sp += 1;
                }
                Op::Load(s) => {
                    stack[sp][..n].copy_from_slice(&slots[s as usize][..n]);
                    sp += 1;
                }
                Op::Store(s) => {
                    sp -= 1;
                    slots[s as usize][..n].copy_from_slice(&stack[sp][..n]);
                }
                Op::U(f) => {
                    let a = &mut stack[sp - 1][..n];
                    macro_rules! map {
                        ($e:expr) => {
                            for v in a.iter_mut() {
                                *v = $e(*v);
                            }
                        };
                    }
                    match f {
                        F1::Neg => map!(|v: f64| -v),
                        F1::Sin => map!(f64::sin),
                        F1::Cos => map!(f64::cos),
                        F1::Sqrt => map!(f64::sqrt),
                        F1::Abs => map!(f64::abs),
                        F1::Floor => map!(f64::floor),
                        F1::Fract => map!(|v: f64| v - v.floor()),
                        _ => map!(|v| f1(f, v)),
                    }
                }
                Op::B(f) => {
                    sp -= 1;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let a = &mut lo[sp - 1][..n];
                    let b = &hi[0][..n];
                    macro_rules! zip {
                        ($e:expr) => {
                            for (x, y) in a.iter_mut().zip(b.iter()) {
                                *x = $e(*x, *y);
                            }
                        };
                    }
                    match f {
                        F2::Add => zip!(|x: f64, y: f64| x + y),
                        F2::Sub => zip!(|x: f64, y: f64| x - y),
                        F2::Mul => zip!(|x: f64, y: f64| x * y),
                        F2::Div => zip!(|x: f64, y: f64| x / y),
                        _ => zip!(|x, y| f2(f, x, y)),
                    }
                }
                Op::T(f) => {
                    sp -= 2;
                    let (lo, hi) = stack.split_at_mut(sp);
                    let a = &mut lo[sp - 1][..n];
                    let b = &hi[0][..n];
                    let c = &hi[1][..n];
                    for k in 0..n {
                        a[k] = f3(f, a[k], b[k], c[k]);
                    }
                }
            }
        }
        &self.stack[0][..n]
    }
}

fn eval_row(
    prog: &Program,
    spec: &GridSpec,
    ws: &mut Workspace,
    j: usize,
    row: &mut [f32],
    base_z_row: Option<&[f32]>,
    relief_depth_mm: f64,
) {
    let s = spec.supersample.max(1);
    let inv = 1.0 / (s * s) as f64;
    let mut acc = [0.0f64; LANES];
    let mut c0 = 0usize;
    while c0 < spec.nx {
        let n = (spec.nx - c0).min(LANES);
        acc[..n].fill(0.0);
        for sy in 0..s {
            let fj = j as f64 + spec.sub_offset(sy);
            for sx in 0..s {
                let off = spec.sub_offset(sx);
                for k in 0..n {
                    let mut c = coords_at(spec, (c0 + k) as f64 + off, fj);
                    if let Some(bz) = base_z_row {
                        let zv = bz[c0 + k] as f64;
                        c[10] = zv;
                        c[11] = zv * relief_depth_mm;
                    }
                    for (q, v) in c.iter().enumerate() {
                        ws.slots[q][k] = *v;
                    }
                }
                let r = ws.run(prog, n);
                for k in 0..n {
                    acc[k] += r[k];
                }
            }
        }
        for k in 0..n {
            row[c0 + k] = (acc[k] * inv) as f32;
        }
        c0 += n;
    }
}

pub fn eval_grid(
    prog: &Program,
    params: &[f64],
    spec: &GridSpec,
    cancel: &CancelToken<'_>,
    base_z: Option<&[f32]>,
    relief_depth_mm: f32,
) -> Result<Vec<f32>, EvalError> {
    let total = spec.nx * spec.ny;
    if let Some(bz) = base_z {
        if bz.len() != total {
            return Err(EvalError::Invalid(format!(
                "base_z length ({}) must match nx*ny ({})",
                bz.len(),
                total
            )));
        }
    }
    let depth_f64 = relief_depth_mm as f64;
    let mut out = vec![0.0f32; total];
    let stop = std::sync::atomic::AtomicBool::new(false);

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(spec.nx).enumerate().for_each_init(
            || Workspace::new(prog, params),
            |ws, (j, row)| {
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                if cancel.cancelled() {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                let bz_row = base_z.map(|bz| &bz[j * spec.nx..(j + 1) * spec.nx]);
                eval_row(prog, spec, ws, j, row, bz_row, depth_f64);
            },
        );
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut ws = Workspace::new(prog, params);
        for (j, row) in out.chunks_mut(spec.nx).enumerate() {
            if j % 16 == 0 && cancel.cancelled() {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
                break;
            }
            let bz_row = base_z.map(|bz| &bz[j * spec.nx..(j + 1) * spec.nx]);
            eval_row(prog, spec, &mut ws, j, row, bz_row, depth_f64);
        }
    }
    if stop.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(EvalError::Cancelled);
    }
    Ok(out)
}
