//! AST emitters: Simple -> WGSL / GLSL, Simple pretty-printer, and the
//! Advanced (single `return <expr>;`) -> Simple converter.

use std::collections::{HashMap, HashSet};

use super::lexer::{lex, Tok, Token};
use super::parser::{BinOp, Expr, ExprKind, Parser, Stmt, UnOp};
use super::prelude::needs_rename;
use super::{builtin_by_name, check_simple, unop_symbol, Builtin, FuncError, FuncMode, CONST_NAMES, COORD_NAMES};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    F,
    B,
}

const P_ATOM: u8 = 10;
const P_UNARY: u8 = 7;

pub fn fmt_shader_num(v: f64) -> String {
    if v.is_nan() {
        return "(0.0 / 0.0)".into();
    }
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v:?}")
    }
}

fn fmt_simple_num(v: f64) -> String {
    let s = format!("{v}");
    if s.len() > 18 {
        format!("{v:e}")
    } else {
        s
    }
}

struct ShaderEmitter<'a> {
    target: FuncMode,
    params: &'a [String],
    names: HashMap<String, String>,
    locals: HashSet<String>,
}

impl<'a> ShaderEmitter<'a> {
    fn local_name(&mut self, n: &str) -> String {
        if let Some(m) = self.names.get(n) {
            return m.clone();
        }
        let mut m = n.to_string();
        while needs_rename(&m) {
            m.push('_');
        }
        self.names.insert(n.to_string(), m.clone());
        m
    }

    fn to_f(&self, s: String, ty: Ty, prec: u8) -> (String, u8) {
        match ty {
            Ty::F => (s, prec),
            Ty::B => match self.target {
                FuncMode::Glsl => (format!("float({s})"), P_ATOM),
                _ => (format!("f32({s})"), P_ATOM),
            },
        }
    }

    fn to_b(&self, s: String, ty: Ty, prec: u8) -> (String, u8) {
        match ty {
            Ty::B => (s, prec),
            Ty::F => {
                let inner = if prec < P_ATOM && prec <= 4 { format!("({s})") } else { s };
                (format!("({inner} != 0.0)"), P_ATOM)
            }
        }
    }

    fn fexpr(&mut self, e: &Expr) -> (String, u8) {
        let (s, t, p) = self.emit(e);
        self.to_f(s, t, p)
    }

    fn call(&self, name: &str, args: Vec<String>) -> (String, Ty, u8) {
        (format!("{name}({})", args.join(", ")), Ty::F, P_ATOM)
    }

    fn emit(&mut self, e: &Expr) -> (String, Ty, u8) {
        match &e.kind {
            ExprKind::Num(v) => (fmt_shader_num(*v), Ty::F, P_ATOM),
            ExprKind::Var(n) => {
                if self.locals.contains(n) || COORD_NAMES.contains(&n.as_str()) {
                    (self.local_name(n), Ty::F, P_ATOM)
                } else if self.params.contains(n) {
                    (format!("P.{n}"), Ty::F, P_ATOM)
                } else if CONST_NAMES.iter().any(|(c, _)| c == n) {
                    (n.to_uppercase(), Ty::F, P_ATOM)
                } else {
                    (n.clone(), Ty::F, P_ATOM)
                }
            }
            ExprKind::Unary(op, a) => {
                let (s, t, p) = self.emit(a);
                match op {
                    UnOp::Neg => {
                        let (s, p) = self.to_f(s, t, p);
                        let inner = if p < P_ATOM { format!("({s})") } else { s };
                        (format!("-{inner}"), Ty::F, P_UNARY)
                    }
                    UnOp::Not => {
                        let (s, p) = self.to_b(s, t, p);
                        let inner = if p < P_ATOM { format!("({s})") } else { s };
                        (format!("!{inner}"), Ty::B, P_UNARY)
                    }
                }
            }
            ExprKind::Bin(op, a, b) => {
                let op = *op;
                if op == BinOp::Pow || op == BinOp::Mod {
                    let (sa, _) = self.fexpr(a);
                    let (sb, _) = self.fexpr(b);
                    let name = match (op, self.target) {
                        (BinOp::Pow, _) => "fc_pow",
                        (_, FuncMode::Glsl) => "mod",
                        _ => "fc_mod",
                    };
                    return self.call(name, vec![sa, sb]);
                }
                let p = op.prec();
                if op.is_logic() {
                    let (sa, ta, pa) = self.emit(a);
                    let (sa, pa) = self.to_b(sa, ta, pa);
                    let (sb, tb, pb) = self.emit(b);
                    let (sb, pb) = self.to_b(sb, tb, pb);
                    let sa = if pa <= 4 && pa < P_UNARY { format!("({sa})") } else { sa };
                    let sb = if pb <= 4 && pb < P_UNARY { format!("({sb})") } else { sb };
                    return (format!("{sa} {} {sb}", op.symbol()), Ty::B, p);
                }
                let (sa, pa) = self.fexpr(a);
                let (sb, pb) = self.fexpr(b);
                if op.is_compare() {
                    let sa = if pa <= 5 { format!("({sa})") } else { sa };
                    let sb = if pb <= 5 { format!("({sb})") } else { sb };
                    return (format!("{sa} {} {sb}", op.symbol()), Ty::B, p);
                }
                let sa = if pa < p { format!("({sa})") } else { sa };
                let sb = if pb <= p { format!("({sb})") } else { sb };
                (format!("{sa} {} {sb}", op.symbol()), Ty::F, p)
            }
            ExprKind::Ternary(c, a, b) => {
                let (sc, tc, pc) = self.emit(c);
                let (sc, _) = self.to_b(sc, tc, pc);
                let (sa, _) = self.fexpr(a);
                let (sb, _) = self.fexpr(b);
                match self.target {
                    FuncMode::Glsl => (format!("({sc} ? {sa} : {sb})"), Ty::F, P_ATOM),
                    _ => (format!("select({sb}, {sa}, {sc})"), Ty::F, P_ATOM),
                }
            }
            ExprKind::Call(name, args) => {
                let Some(bi) = builtin_by_name(name) else {
                    let a: Vec<String> = args.iter().map(|x| self.fexpr(x).0).collect();
                    return self.call(name, a);
                };
                let mut a: Vec<String> = args.iter().map(|x| self.fexpr(x).0).collect();
                match bi.b {
                    Builtin::Atan if a.len() == 2 => self.call("atan2", a),
                    Builtin::Atan2 => self.call("atan2", a),
                    Builtin::Round => self.call("fc_round", a),
                    Builtin::Pow => self.call("fc_pow", a),
                    Builtin::Mod => {
                        let n = if self.target == FuncMode::Glsl { "mod" } else { "fc_mod" };
                        self.call(n, a)
                    }
                    Builtin::Fbm => {
                        if a.len() == 2 {
                            a.push("5.0".into());
                        }
                        self.call("fbm", a)
                    }
                    Builtin::Min | Builtin::Max => {
                        let mut acc = a[0].clone();
                        for x in &a[1..] {
                            acc = format!("{}({acc}, {x})", bi.name);
                        }
                        (acc, Ty::F, P_ATOM)
                    }
                    _ => self.call(bi.name, a),
                }
            }
        }
    }
}

fn collect_vars(e: &Expr, out: &mut HashSet<String>) {
    match &e.kind {
        ExprKind::Num(_) => {}
        ExprKind::Var(n) => {
            out.insert(n.clone());
        }
        ExprKind::Unary(_, a) => collect_vars(a, out),
        ExprKind::Bin(_, a, b) => {
            collect_vars(a, out);
            collect_vars(b, out);
        }
        ExprKind::Ternary(c, a, b) => {
            collect_vars(c, out);
            collect_vars(a, out);
            collect_vars(b, out);
        }
        ExprKind::Call(_, args) => {
            for a in args {
                collect_vars(a, out);
            }
        }
    }
}

/// Convert Simple code into a WGSL or GLSL `height` function.
pub fn simple_to_shader(code: &str, param_names: &[String], target: FuncMode) -> Result<String, Vec<FuncError>> {
    let ast = check_simple(code, param_names)?;
    let mut used: HashSet<String> = HashSet::new();
    let mut assign_count: HashMap<String, usize> = HashMap::new();
    for st in &ast.stmts {
        match st {
            Stmt::Assign { name, expr, .. } => {
                collect_vars(expr, &mut used);
                *assign_count.entry(name.clone()).or_default() += 1;
            }
            Stmt::Expr(e) => collect_vars(e, &mut used),
        }
    }
    let mut em = ShaderEmitter { target, params: param_names, names: HashMap::new(), locals: HashSet::new() };
    let glsl = target == FuncMode::Glsl;
    let mut body: Vec<String> = Vec::new();
    // coordinate locals
    for cn in COORD_NAMES {
        let cn = cn.to_string();
        if used.contains(&cn) || assign_count.contains_key(&cn) {
            let ln = em.local_name(&cn);
            let mutable = assign_count.contains_key(&cn);
            body.push(if glsl {
                format!("float {ln} = c.{cn};")
            } else if mutable {
                format!("var {ln}: f32 = c.{cn};")
            } else {
                format!("let {ln} = c.{cn};")
            });
        }
    }
    let mut declared: HashSet<String> = COORD_NAMES.iter().map(|s| s.to_string()).collect();
    let n = ast.stmts.len();
    for (k, st) in ast.stmts.iter().enumerate() {
        match st {
            Stmt::Assign { name, expr, .. } => {
                let (s, _) = em.fexpr(expr);
                em.locals.insert(name.clone());
                let ln = em.local_name(name);
                if declared.contains(name) {
                    body.push(format!("{ln} = {s};"));
                } else {
                    declared.insert(name.clone());
                    let multi = assign_count.get(name).copied().unwrap_or(0) > 1;
                    body.push(if glsl {
                        format!("float {ln} = {s};")
                    } else if multi {
                        format!("var {ln}: f32 = {s};")
                    } else {
                        format!("let {ln} = {s};")
                    });
                }
            }
            Stmt::Expr(e) => {
                if k == n - 1 {
                    let (s, _) = em.fexpr(e);
                    body.push(format!("return {s};"));
                }
            }
        }
    }
    let sig = if glsl { "float height(Coords c) {" } else { "fn height(c: Coords) -> f32 {" };
    let mut out = String::new();
    out.push_str(sig);
    out.push('\n');
    for l in body {
        out.push_str("    ");
        out.push_str(&l);
        out.push('\n');
    }
    out.push_str("}\n");
    Ok(out)
}

// ---------------------------------------------------------------------------
// Simple pretty-printer
// ---------------------------------------------------------------------------

fn simple_prec(e: &Expr) -> u8 {
    match &e.kind {
        ExprKind::Num(v) if *v < 0.0 => P_UNARY,
        ExprKind::Num(_) | ExprKind::Var(_) | ExprKind::Call(..) => P_ATOM,
        ExprKind::Unary(..) => P_UNARY,
        ExprKind::Bin(op, ..) => op.prec(),
        ExprKind::Ternary(..) => 0,
    }
}

pub fn print_simple_expr(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Num(v) => fmt_simple_num(*v),
        ExprKind::Var(n) => n.clone(),
        ExprKind::Unary(op, a) => {
            let s = print_simple_expr(a);
            let pa = simple_prec(a);
            let s = if pa < P_UNARY || matches!(a.kind, ExprKind::Unary(..)) { format!("({s})") } else { s };
            format!("{}{s}", unop_symbol(*op))
        }
        ExprKind::Bin(op, a, b) => {
            let p = op.prec();
            let (sa, sb) = (print_simple_expr(a), print_simple_expr(b));
            let (pa, pb) = (simple_prec(a), simple_prec(b));
            if *op == BinOp::Pow {
                let sa = if pa <= p { format!("({sa})") } else { sa };
                let sb = if pb < P_UNARY { format!("({sb})") } else { sb };
                return format!("{sa}^{sb}");
            }
            let sa = if pa < p { format!("({sa})") } else { sa };
            let sb = if pb <= p { format!("({sb})") } else { sb };
            format!("{sa} {} {sb}", op.symbol())
        }
        ExprKind::Ternary(c, a, b) => {
            let sc = print_simple_expr(c);
            let sc = if simple_prec(c) == 0 { format!("({sc})") } else { sc };
            format!("{sc} ? {} : {}", print_simple_expr(a), print_simple_expr(b))
        }
        ExprKind::Call(n, args) => {
            let a: Vec<String> = args.iter().map(print_simple_expr).collect();
            format!("{n}({})", a.join(", "))
        }
    }
}

// ---------------------------------------------------------------------------
// Advanced -> Simple
// ---------------------------------------------------------------------------

fn sig_tokens(toks: &[Token]) -> Vec<&Token> {
    toks.iter().filter(|t| !matches!(t.tok, Tok::Newline)).collect()
}

fn is_sym(t: &Token, s: &str) -> bool {
    matches!(&t.tok, Tok::Sym(x) if *x == s)
}

fn is_ident(t: &Token, s: &str) -> bool {
    matches!(&t.tok, Tok::Ident(x) if x == s)
}

/// Convert an Advanced (WGSL/GLSL) function to Simple if `height` is exactly
/// `return <expr>;`. Returns (code, warnings) or an explanatory error.
pub fn shader_to_simple(code: &str, param_names: &[String], from: FuncMode) -> Result<(String, Vec<String>), String> {
    let toks_all = lex(code, true).map_err(|e| format!("could not read the code: {e}"))?;
    let toks: Vec<Token> = sig_tokens(&toks_all).into_iter().cloned().collect();
    // user-defined function names at brace depth 0
    let mut user_fns: Vec<String> = Vec::new();
    let mut depth = 0i32;
    let mut height_at: Option<usize> = None;
    for k in 0..toks.len() {
        if is_sym(&toks[k], "{") {
            depth += 1;
        } else if is_sym(&toks[k], "}") {
            depth -= 1;
        }
        if depth != 0 || k + 2 >= toks.len() {
            continue;
        }
        if let (Tok::Ident(a), Tok::Ident(b)) = (&toks[k].tok, &toks[k + 1].tok) {
            if is_sym(&toks[k + 2], "(") && a != "return" {
                let is_fn = match from {
                    FuncMode::Wgsl => a == "fn",
                    _ => true,
                };
                if is_fn {
                    if b == "height" {
                        height_at = Some(k + 1);
                    } else {
                        user_fns.push(b.clone());
                    }
                }
            }
        }
    }
    let lang = if from == FuncMode::Glsl { "GLSL" } else { "WGSL" };
    let Some(h) = height_at else {
        return Err(format!(
            "no `{}` function found; Advanced -> Simple needs the entry point",
            if from == FuncMode::Glsl { "float height(Coords c)" } else { "fn height(c: Coords) -> f32" }
        ));
    };
    // parameter list
    let mut k = h + 2;
    let mut param_toks: Vec<&Token> = Vec::new();
    while k < toks.len() && !is_sym(&toks[k], ")") {
        param_toks.push(&toks[k]);
        k += 1;
    }
    let coords_name: String = {
        let idents: Vec<&String> = param_toks
            .iter()
            .filter_map(|t| if let Tok::Ident(s) = &t.tok { Some(s) } else { None })
            .filter(|s| !matches!(s.as_str(), "Coords" | "in" | "const"))
            .collect();
        match idents.first() {
            Some(s) => (*s).clone(),
            None => "c".into(),
        }
    };
    while k < toks.len() && !is_sym(&toks[k], "{") {
        k += 1;
    }
    if k >= toks.len() {
        return Err("could not find the body of height()".into());
    }
    let body_start = k + 1;
    let mut d = 1;
    let mut j = body_start;
    while j < toks.len() {
        if is_sym(&toks[j], "{") {
            d += 1;
        } else if is_sym(&toks[j], "}") {
            d -= 1;
            if d == 0 {
                break;
            }
        }
        j += 1;
    }
    if j >= toks.len() {
        return Err("unbalanced braces in height()".into());
    }
    let body = &toks[body_start..j];
    let n_semis = body.iter().filter(|t| is_sym(t, ";")).count();
    let has_block = body.iter().any(|t| is_sym(t, "{"));
    let starts_return = body.first().map(|t| is_ident(t, "return")).unwrap_or(false);
    let ends_semi = body.last().map(|t| is_sym(t, ";")).unwrap_or(false);
    if !(starts_return && ends_semi && n_semis == 1 && !has_block) {
        let what = if has_block {
            "control flow (if/for/loops or nested blocks)".to_string()
        } else if n_semis > 1 {
            format!("{n_semis} statements (local variables / assignments)")
        } else {
            "something other than a single return statement".to_string()
        };
        return Err(format!(
            "Simple mode can only represent a single expression, but the body of height() contains {what}. \
             Inline the locals into one `return <expr>;` or keep this code in {lang}."
        ));
    }
    let expr_toks: Vec<Token> = {
        let mut v: Vec<Token> = body[1..body.len() - 1].to_vec();
        let last = body.last().unwrap();
        v.push(Token { tok: Tok::Eof, line: last.line, col: last.col });
        v
    };
    for t in &expr_toks {
        if let Tok::Sym(s) = &t.tok {
            if matches!(*s, "^" | "&" | "|" | "<<" | ">>" | "~" | "[" | "]") {
                return Err(format!(
                    "line {}: operator '{s}' is a bitwise/array operator in {lang} and has no Simple equivalent",
                    t.line
                ));
            }
        }
    }
    let params = param_names.to_vec();
    let cn = coords_name.clone();
    let member = move |base: &str, field: &str, line: u32, col: u32| -> Result<Expr, FuncError> {
        if base == cn {
            if COORD_NAMES.contains(&field) {
                return Ok(Expr::new(ExprKind::Var(field.to_string()), line, col));
            }
            return Err(FuncError::new(line, col, format!("Coords has no field '{field}'")));
        }
        if base == "P" {
            if params.iter().any(|p| p == field) {
                return Ok(Expr::new(ExprKind::Var(field.to_string()), line, col));
            }
            return Err(FuncError::new(line, col, format!("unknown parameter P.{field}")));
        }
        Err(FuncError::new(line, col, format!("member access '{base}.{field}' has no Simple equivalent")))
    };
    let mut parser = Parser::with_member(&expr_toks, &member);
    let expr = parser.parse_expr().map_err(|e| format!("line {}: {}", e.line, e.msg))?;
    if !parser.at_eof() {
        return Err("could not parse the return expression as a single Simple expression".into());
    }
    let mut warnings = Vec::new();
    let expr = rewrite_from_shader(expr, &user_fns, from, &mut warnings)?;
    let text = print_simple_expr(&expr);
    if let Err(errs) = check_simple(&text, param_names) {
        return Err(format!("converted expression is not valid Simple code: {}", super::format_errors(&errs)));
    }
    warnings.sort();
    warnings.dedup();
    Ok((format!("{text}\n"), warnings))
}

fn rewrite_from_shader(e: Expr, user_fns: &[String], from: FuncMode, warn: &mut Vec<String>) -> Result<Expr, String> {
    let (line, col) = (e.line, e.col);
    let kind = match e.kind {
        ExprKind::Var(n) => match n.as_str() {
            "PI" => ExprKind::Var("pi".into()),
            "TAU" => ExprKind::Var("tau".into()),
            "E" => ExprKind::Var("e".into()),
            "true" => ExprKind::Num(1.0),
            "false" => ExprKind::Num(0.0),
            _ => ExprKind::Var(n),
        },
        ExprKind::Num(v) => ExprKind::Num(v),
        ExprKind::Unary(op, a) => ExprKind::Unary(op, Box::new(rewrite_from_shader(*a, user_fns, from, warn)?)),
        ExprKind::Bin(op, a, b) => ExprKind::Bin(
            op,
            Box::new(rewrite_from_shader(*a, user_fns, from, warn)?),
            Box::new(rewrite_from_shader(*b, user_fns, from, warn)?),
        ),
        ExprKind::Ternary(c, a, b) => ExprKind::Ternary(
            Box::new(rewrite_from_shader(*c, user_fns, from, warn)?),
            Box::new(rewrite_from_shader(*a, user_fns, from, warn)?),
            Box::new(rewrite_from_shader(*b, user_fns, from, warn)?),
        ),
        ExprKind::Call(name, args) => {
            if user_fns.contains(&name) {
                return Err(format!(
                    "line {line}: the expression calls helper function `{name}()`, which Simple mode cannot represent"
                ));
            }
            let mut args: Vec<Expr> = args
                .into_iter()
                .map(|a| rewrite_from_shader(a, user_fns, from, warn))
                .collect::<Result<_, _>>()?;
            match name.as_str() {
                "select" if args.len() == 3 => {
                    let c = args.pop().unwrap();
                    let t = args.pop().unwrap();
                    let f = args.pop().unwrap();
                    ExprKind::Ternary(Box::new(c), Box::new(t), Box::new(f))
                }
                "f32" | "float" | "f16" if args.len() == 1 => return Ok(args.pop().unwrap()),
                "fc_pow" => ExprKind::Call("pow".into(), args),
                "pow" => {
                    warn.push("pow(): Simple mode allows negative bases with integer exponents, shader pow() does not".into());
                    ExprKind::Call("pow".into(), args)
                }
                "fc_mod" => ExprKind::Call("mod".into(), args),
                "fc_round" => ExprKind::Call("round".into(), args),
                "round" => {
                    warn.push("round(): Simple rounds halves up (floor(v+0.5)); the shader builtin may round half to even".into());
                    ExprKind::Call("round".into(), args)
                }
                "inverseSqrt" | "inversesqrt" if args.len() == 1 => ExprKind::Bin(
                    BinOp::Div,
                    Box::new(Expr::new(ExprKind::Num(1.0), line, col)),
                    Box::new(Expr::new(ExprKind::Call("sqrt".into(), args), line, col)),
                ),
                "i32" | "int" | "u32" | "uint" | "vec2" | "vec3" | "vec4" | "vec2f" | "vec3f" | "vec4f" => {
                    return Err(format!(
                        "line {line}: `{name}(...)` (integer/vector types) has no Simple equivalent"
                    ))
                }
                _ => ExprKind::Call(name, args),
            }
        }
    };
    Ok(Expr::new(kind, line, col))
}
