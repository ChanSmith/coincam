//! 1D parametric curve evaluator built on the `funcexpr` expression engine.
//!
//! Evaluates three expressions `(a, b, z)` over `t in [t_min, t_max]` for curve
//! family `k = 0 .. N-1`, with variables `t, k, N, R_mm` plus user parameters,
//! adaptively subdividing until chord error <= `chord_tol_mm` (up to `max_points`).

use serde::Serialize;

use super::eval::{self, Program};
use super::parser::{Expr, ExprKind, Stmt};
use super::{builtin_by_name, is_ident, parse_simple, SimpleAst, BUILTINS, CONST_NAMES};

pub const PARAMETRIC_VAR_NAMES: [&str; 4] = ["t", "k", "N", "R_mm"];

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParametricError {
    /// Which field failed: `"a"`, `"b"`, `"z"`, or `"params"`.
    pub field: String,
    /// 1-based line; 0 = not tied to a code position.
    pub line: u32,
    /// 1-based column.
    pub col: u32,
    #[serde(rename = "message")]
    pub msg: String,
}

impl ParametricError {
    pub fn new(field: &str, line: u32, col: u32, msg: impl Into<String>) -> Self {
        Self {
            field: field.to_string(),
            line,
            col,
            msg: msg.into(),
        }
    }
}

impl std::fmt::Display for ParametricError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.line > 0 {
            write!(f, "[{}] {}:{}: {}", self.field, self.line, self.col, self.msg)
        } else {
            write!(f, "[{}] {}", self.field, self.msg)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParametricEvalResult {
    pub curves: Vec<Vec<[f64; 3]>>,
    pub point_count: usize,
    pub truncated: bool,
}

/// Convert a single parametric sample `(a, b, z)` into `[x_mm, y_mm, z_val]`.
#[inline]
pub fn convert_parametric_point(
    a: f64,
    b: f64,
    z: f64,
    coord_mode: &str,
    units: &str,
    r_mm: f64,
) -> [f64; 3] {
    let is_mm = units.eq_ignore_ascii_case("mm");
    if coord_mode.eq_ignore_ascii_case("cartesian") {
        let scale = if is_mm { 1.0 } else { r_mm };
        [a * scale, b * scale, z]
    } else {
        // Polar: a = r, b = theta (radians)
        let r = if is_mm { a } else { a * r_mm };
        let (st, ct) = b.sin_cos();
        [r * ct, r * st, z]
    }
}

fn check_parametric_param_names(names: &[String]) -> Vec<ParametricError> {
    let mut errs = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for n in names {
        if !is_ident(n) {
            errs.push(ParametricError::new(
                "params",
                0,
                0,
                format!("parameter name '{n}' is not a valid identifier"),
            ));
            continue;
        }
        if PARAMETRIC_VAR_NAMES.contains(&n.as_str()) {
            errs.push(ParametricError::new(
                "params",
                0,
                0,
                format!("parameter name '{n}' collides with built-in parametric variable"),
            ));
        }
        if builtin_by_name(n).is_some() {
            errs.push(ParametricError::new(
                "params",
                0,
                0,
                format!("parameter name '{n}' collides with built-in function"),
            ));
        }
        if !seen.insert(n.clone()) {
            errs.push(ParametricError::new(
                "params",
                0,
                0,
                format!("duplicate parameter name '{n}'"),
            ));
        }
    }
    errs
}

fn check_parametric_expr_node(
    field: &str,
    e: &Expr,
    params: &[String],
    defined: &[String],
    errs: &mut Vec<ParametricError>,
) {
    match &e.kind {
        ExprKind::Num(_) => {}
        ExprKind::Var(name) => {
            let ok = defined.contains(name)
                || PARAMETRIC_VAR_NAMES.contains(&name.as_str())
                || params.contains(name)
                || CONST_NAMES.iter().any(|(c, _)| c == name);
            if !ok {
                let hint = if builtin_by_name(name).is_some() {
                    format!(" ('{name}' is a function; call it like {name}(...))")
                } else {
                    String::new()
                };
                errs.push(ParametricError::new(
                    field,
                    e.line,
                    e.col,
                    format!("unknown variable '{name}'{hint}"),
                ));
            }
        }
        ExprKind::Unary(_, a) => check_parametric_expr_node(field, a, params, defined, errs),
        ExprKind::Bin(_, a, b) => {
            check_parametric_expr_node(field, a, params, defined, errs);
            check_parametric_expr_node(field, b, params, defined, errs);
        }
        ExprKind::Ternary(c, a, b) => {
            check_parametric_expr_node(field, c, params, defined, errs);
            check_parametric_expr_node(field, a, params, defined, errs);
            check_parametric_expr_node(field, b, params, defined, errs);
        }
        ExprKind::Call(name, args) => {
            for a in args {
                check_parametric_expr_node(field, a, params, defined, errs);
            }
            match builtin_by_name(name) {
                None => {
                    let _ = BUILTINS;
                    errs.push(ParametricError::new(
                        field,
                        e.line,
                        e.col,
                        format!("unknown function '{name}'"),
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
                        errs.push(ParametricError::new(
                            field,
                            e.line,
                            e.col,
                            format!(
                                "{name}() takes {want} argument(s), got {}  — usage: {}",
                                args.len(),
                                b.sig
                            ),
                        ));
                    }
                }
            }
        }
    }
}

fn compile_parametric_field(
    field: &str,
    code: &str,
    param_names: &[String],
) -> Result<Program, Vec<ParametricError>> {
    let stmts = match parse_simple(code) {
        Ok(s) => s,
        Err(e) => {
            return Err(vec![ParametricError::new(field, e.line, e.col, e.msg)]);
        }
    };
    if stmts.is_empty() {
        return Err(vec![ParametricError::new(
            field,
            1,
            1,
            "empty expression",
        )]);
    }
    let mut errs = Vec::new();
    let mut defined: Vec<String> = Vec::new();
    let n = stmts.len();
    for (idx, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Assign {
                name,
                expr,
                line,
                col,
            } => {
                check_parametric_expr_node(field, expr, param_names, &defined, &mut errs);
                if param_names.contains(name) {
                    errs.push(ParametricError::new(
                        field,
                        *line,
                        *col,
                        format!("cannot assign to parameter '{name}'"),
                    ));
                } else if builtin_by_name(name).is_some() {
                    errs.push(ParametricError::new(
                        field,
                        *line,
                        *col,
                        format!("'{name}' is a built-in function name"),
                    ));
                } else if !defined.contains(name) {
                    defined.push(name.clone());
                }
                if idx == n - 1 {
                    errs.push(ParametricError::new(
                        field,
                        *line,
                        *col,
                        format!("the last line must be the result expression (e.g. `{name}`), not an assignment"),
                    ));
                }
            }
            Stmt::Expr(e) => {
                check_parametric_expr_node(field, e, param_names, &defined, &mut errs);
                if idx != n - 1 {
                    errs.push(ParametricError::new(
                        field,
                        e.line,
                        e.col,
                        "only the last line may be a bare expression; use `name = expr` for intermediate values",
                    ));
                }
            }
        }
    }
    if !errs.is_empty() {
        errs.sort_by_key(|e| (e.line, e.col));
        return Err(errs);
    }
    let ast = SimpleAst {
        stmts,
        param_names: param_names.to_vec(),
    };
    Ok(eval::compile_with_coords(&ast, &PARAMETRIC_VAR_NAMES))
}

#[inline]
fn point_to_segment_dist_xy(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-18 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let s = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let qx = a[0] + s * dx;
    let qy = a[1] + s * dy;
    (p[0] - qx).hypot(p[1] - qy)
}

/// Compile and adaptively evaluate 1D parametric curves `(a, b, z)` over `t in [t_min, t_max]`
/// for `k = 0 .. curve_count - 1`.
#[allow(clippy::too_many_arguments)]
pub fn eval_parametric_curves(
    expr_a: &str,
    expr_b: &str,
    expr_z: &str,
    param_names: &[String],
    param_values: &[f64],
    t_min: f64,
    t_max: f64,
    curve_count: u32,
    coord_mode: &str,
    units: &str,
    r_mm: f64,
    chord_tol_mm: f64,
    max_points: usize,
) -> Result<ParametricEvalResult, Vec<ParametricError>> {
    let mut all_errs = check_parametric_param_names(param_names);
    if param_names.len() != param_values.len() {
        all_errs.push(ParametricError::new(
            "params",
            0,
            0,
            format!(
                "param_names length ({}) does not match param_values length ({})",
                param_names.len(),
                param_values.len()
            ),
        ));
    }

    let prog_a = match compile_parametric_field("a", expr_a, param_names) {
        Ok(p) => Some(p),
        Err(e) => {
            all_errs.extend(e);
            None
        }
    };
    let prog_b = match compile_parametric_field("b", expr_b, param_names) {
        Ok(p) => Some(p),
        Err(e) => {
            all_errs.extend(e);
            None
        }
    };
    let prog_z = match compile_parametric_field("z", expr_z, param_names) {
        Ok(p) => Some(p),
        Err(e) => {
            all_errs.extend(e);
            None
        }
    };

    if !all_errs.is_empty() {
        return Err(all_errs);
    }

    let prog_a = prog_a.unwrap();
    let prog_b = prog_b.unwrap();
    let prog_z = prog_z.unwrap();

    if !t_min.is_finite() || !t_max.is_finite() {
        return Err(vec![ParametricError::new(
            "params",
            0,
            0,
            "t_min and t_max must be finite",
        )]);
    }

    let n_curves = curve_count.max(1) as usize;
    let r_eff = if r_mm.is_finite() && r_mm > 1e-6 {
        r_mm
    } else {
        19.5
    };
    let tol = if chord_tol_mm.is_finite() {
        chord_tol_mm.clamp(1e-4, 10.0)
    } else {
        0.02
    };
    let z_tol = tol.max(0.01);
    let max_pts_total = max_points.clamp(2, 500_000);
    let per_curve_cap = (max_pts_total / n_curves).max(2);

    let eval_at = |t: f64, k_f: f64, n_f: f64| -> [f64; 3] {
        let mut coords = [0.0_f64; 10];
        coords[0] = t;
        coords[1] = k_f;
        coords[2] = n_f;
        coords[3] = r_eff;
        let a = prog_a.eval_scalar(&coords, param_values);
        let b = prog_b.eval_scalar(&coords, param_values);
        let z = prog_z.eval_scalar(&coords, param_values);
        convert_parametric_point(a, b, z, coord_mode, units, r_eff)
    };

    const MAX_DEPTH: u8 = 14;
    let mut curves: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_curves);
    let mut total_points = 0usize;
    let mut truncated = false;
    let n_f = n_curves as f64;

    for k in 0..n_curves {
        let remaining = max_pts_total.saturating_sub(total_points);
        if remaining < 2 {
            truncated = true;
            break;
        }
        let budget = remaining.min(per_curve_cap.max(remaining / (n_curves - k).max(1)));
        let k_f = k as f64;

        if (t_max - t_min).abs() < 1e-12 {
            let p = eval_at(t_min, k_f, n_f);
            curves.push(vec![p]);
            total_points += 1;
            continue;
        }

        // Initial uniform sampling to avoid aliasing high-frequency periodic curves
        let n_init = 128usize.min(budget.saturating_sub(1)).max(2);
        let mut init_ts = Vec::with_capacity(n_init + 1);
        let mut init_pts = Vec::with_capacity(n_init + 1);
        for i in 0..=n_init {
            let u = (i as f64) / (n_init as f64);
            let t = t_min + u * (t_max - t_min);
            init_ts.push(t);
            init_pts.push(eval_at(t, k_f, n_f));
        }

        let mut pts: Vec<[f64; 3]> = Vec::with_capacity(n_init + 1);
        pts.push(init_pts[0]);

        // Iterative DFS stack over intervals (t0, p0, t1, p1, depth)
        let mut stack: Vec<(f64, [f64; 3], f64, [f64; 3], u8)> = Vec::with_capacity(64);

        for seg_idx in 0..n_init {
            stack.clear();
            stack.push((
                init_ts[seg_idx],
                init_pts[seg_idx],
                init_ts[seg_idx + 1],
                init_pts[seg_idx + 1],
                0,
            ));

            while let Some((t0, p0, t1, p1, depth)) = stack.pop() {
                let remaining_segs = n_init - 1 - seg_idx;
                let max_pts_now = budget.saturating_sub(remaining_segs);
                let finite_ends = p0[0].is_finite()
                    && p0[1].is_finite()
                    && p0[2].is_finite()
                    && p1[0].is_finite()
                    && p1[1].is_finite()
                    && p1[2].is_finite();

                if depth >= MAX_DEPTH || pts.len() + stack.len() + 1 >= max_pts_now {
                    if pts.len() + stack.len() + 1 >= max_pts_now && depth < MAX_DEPTH {
                        truncated = true;
                    }
                    pts.push(p1);
                    continue;
                }

                let tm = 0.5 * (t0 + t1);
                let pm = eval_at(tm, k_f, n_f);
                let finite_mid = pm[0].is_finite() && pm[1].is_finite() && pm[2].is_finite();

                let need_split = if !finite_ends || !finite_mid {
                    // Subdivide a few levels near discontinuities/NaNs, then stop
                    depth < 4 && (finite_ends || finite_mid)
                } else {
                    let xy_err = point_to_segment_dist_xy(pm, p0, p1);
                    let dz_err = (pm[2] - 0.5 * (p0[2] + p1[2])).abs();
                    let seg_len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                    // Also check midpoint deviation if endpoints are close relative to arc
                    let mid_xy = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
                    let mid_dev = (pm[0] - mid_xy[0]).hypot(pm[1] - mid_xy[1]);
                    xy_err > tol || dz_err > z_tol || (seg_len < tol && mid_dev > tol)
                };

                if need_split {
                    // Push right half first so left half is processed first (preserves monotonic t)
                    stack.push((tm, pm, t1, p1, depth + 1));
                    stack.push((t0, p0, tm, pm, depth + 1));
                } else {
                    pts.push(p1);
                }
            }
        }

        total_points += pts.len();
        curves.push(pts);
    }

    Ok(ParametricEvalResult {
        curves,
        point_count: total_points,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adaptive_subdivision_polar_and_cartesian() {
        // Polar circle r = 0.5, theta = tau * t, R_mm = 20.0 => radius 10 mm
        let coarse = eval_parametric_curves(
            "0.5",
            "tau * t",
            "1.0",
            &[],
            &[],
            0.0,
            1.0,
            1,
            "polar",
            "normalized",
            20.0,
            0.2,
            10_000,
        )
        .unwrap();
        let fine = eval_parametric_curves(
            "0.5",
            "tau * t",
            "1.0",
            &[],
            &[],
            0.0,
            1.0,
            1,
            "polar",
            "normalized",
            20.0,
            0.0005,
            10_000,
        )
        .unwrap();

        assert_eq!(coarse.curves.len(), 1);
        assert_eq!(fine.curves.len(), 1);
        assert!(
            fine.point_count > coarse.point_count,
            "finer chord tolerance should produce more points: {} vs {}",
            fine.point_count,
            coarse.point_count
        );
        for p in &fine.curves[0] {
            let r = p[0].hypot(p[1]);
            assert!((r - 10.0).abs() < 1e-6, "expected r=10mm, got {r}");
        }

        // Cartesian mm mode with curve family k=0..2
        let fam = eval_parametric_curves(
            "t * 10",
            "(k - 1) * 5",
            "0.5",
            &[],
            &[],
            0.0,
            1.0,
            3,
            "cartesian",
            "mm",
            20.0,
            0.02,
            10_000,
        )
        .unwrap();
        assert_eq!(fam.curves.len(), 3);
        assert!((fam.curves[0][0][1] - (-5.0)).abs() < 1e-9);
        assert!((fam.curves[1][0][1] - 0.0).abs() < 1e-9);
        assert!((fam.curves[2][0][1] - 5.0).abs() < 1e-9);
        let last = fam.curves[1].last().unwrap();
        assert!((last[0] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn test_parametric_structured_errors() {
        let errs = eval_parametric_curves(
            "0.5 + unknown_a",
            "tau * t",
            "bad_fn(t)",
            &[],
            &[],
            0.0,
            1.0,
            1,
            "polar",
            "normalized",
            20.0,
            0.02,
            1000,
        )
        .unwrap_err();
        assert!(errs.iter().any(|e| e.field == "a"));
        assert!(errs.iter().any(|e| e.field == "z"));
        assert!(!errs.iter().any(|e| e.field == "b"));
    }
}
