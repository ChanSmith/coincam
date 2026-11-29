"""
Parametric toolpath curve evaluation and CAM toolpath generation (`StrategyType.PARAMETRIC_CURVE`).

Supports:
- Simple Expression mode: `a(t, k)`, `b(t, k)`, `z(t, k)` in Polar (`r, theta, z`) or Cartesian (`x, y, z`)
  coordinates, using `_coincam_rs.parametric_eval_curves` when available or a safe vectorized NumPy fallback.
- Advanced Script mode: pre-evaluated polylines from the sandboxed JS worker (`op.parametric_script_curves`).
- Blank (`-face_depth`) vs Draped-on-Relief (`target_z` bilinear sample) Z references.
- Normalized depth (`0..1` -> `0..eff_max_depth`) or Raw mm (`Z <= 0`) with gap splitting & retracts.
- Boundary & operation Area Mask clipping with exact crossing interpolation.
- Stock-aware progressive Z stepdown passes, closed-loop continuous ramping, linear ramp entries,
  radial engagement overload detection + proportional feed throttling, and stock simulation stamping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .function_relief import (
    CONSTANTS,
    FunctionCodeError,
    SimpleProgram,
    _FUNC_ARITY,
    _Parser,
    _eval_node,
    _tokenize,
)
from .geometry import CoinGrid
from .kernels import bilinear_sample, stamp_toolpath_into_stock
from .models import BlankSetup, FunctionParam, OperationParams, SideReliefSetup, ToolDefinition, ToolType

try:  # pragma: no cover - depends on compiled Rust extension
    import _coincam_rs as _rs
except ImportError:  # pragma: no cover
    _rs = None


PARAMETRIC_VARS = {"t", "k", "N", "R_mm"}
_GAP_EPS = 1e-6


@dataclass
class ParametricEvalResult:
    curves: List[np.ndarray]  # Each (M, 3) float64: [x_mm, y_mm, z_val]
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    point_count: int = 0
    truncated: bool = False
    backend: str = "python"


def compute_machinable_radius_mm(
    grid: CoinGrid,
    side_setup: Optional[SideReliefSetup] = None,
) -> float:
    """Machinable coin radius `R_mm` protecting the outer clamp margin and raised coin rim."""
    r_cut = float(grid.cut_radius)
    if side_setup is not None and bool(side_setup.add_coin_rim) and float(side_setup.rim_width) > 1e-4:
        return max(0.5, r_cut - float(side_setup.rim_width))
    return max(0.5, r_cut)


def _parse_parametric_expr(code: str, param_names: Sequence[str]) -> SimpleProgram:
    toks = _tokenize(code or "")
    stmts, result = _Parser(toks).program()
    known = set(PARAMETRIC_VARS) | set(CONSTANTS) | set(param_names)
    locals_: List[str] = []
    used_params: List[str] = []
    pset = set(param_names)

    def check(node: Any, scope: set) -> None:
        kind = node[0]
        if kind == "var":
            name = node[1]
            if name not in scope:
                tok = node[2]
                raise FunctionCodeError(f"Unknown variable '{name}'", tok.line, tok.col)
            if name in pset and name not in locals_ and name not in used_params:
                used_params.append(name)
        elif kind == "call":
            name, args, tok = node[1], node[2], node[3]
            if name not in _FUNC_ARITY:
                raise FunctionCodeError(f"Unknown function '{name}'", tok.line, tok.col)
            lo, hi = _FUNC_ARITY[name]
            if not (lo <= len(args) <= hi):
                want = str(lo) if lo == hi else f"{lo}–{hi}"
                raise FunctionCodeError(
                    f"'{name}' expects {want} argument(s), got {len(args)}", tok.line, tok.col
                )
            for a in args:
                check(a, scope)
        elif kind == "bin":
            check(node[2], scope)
            check(node[3], scope)
        elif kind == "un":
            check(node[2], scope)
        elif kind == "tern":
            check(node[1], scope)
            check(node[2], scope)
            check(node[3], scope)

    scope = set(known)
    for st in stmts:
        check(st[2], scope)
        scope.add(st[1])
        if st[1] not in locals_:
            locals_.append(st[1])
    check(result, scope)
    return SimpleProgram(code=code, statements=stmts, result=result, locals=locals_, used_params=used_params)


def _eval_program_vec(prog: SimpleProgram, env: Dict[str, Any], n: int) -> np.ndarray:
    local_env = dict(env)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for st in prog.statements:
            local_env[st[1]] = _eval_node(st[2], local_env)
        out = _eval_node(prog.result, local_env)
    arr = np.asarray(out, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    if arr.shape != (n,):
        return np.broadcast_to(arr, (n,)).astype(np.float64, copy=True)
    return arr


def _convert_abz_to_xyz(
    a: np.ndarray,
    b: np.ndarray,
    z: np.ndarray,
    coord_mode: str,
    units: str,
    r_mm: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = float(r_mm) if units == "normalized" else 1.0
    if coord_mode == "polar":
        r = a * scale
        x = r * np.cos(b)
        y = r * np.sin(b)
    else:
        x = a * scale
        y = b * scale
    return x, y, z


def _try_rust_eval_curves(
    expr_a: str,
    expr_b: str,
    expr_z: str,
    param_names: List[str],
    param_values: List[float],
    t_min: float,
    t_max: float,
    curve_count: int,
    coord_mode: str,
    units: str,
    r_mm: float,
    chord_tol_mm: float,
    max_points: int,
) -> Optional[ParametricEvalResult]:
    fn = getattr(_rs, "parametric_eval_curves", None) if _rs is not None else None
    if fn is None:
        return None
    try:
        raw = fn(
            expr_a,
            expr_b,
            expr_z,
            param_names,
            param_values,
            float(t_min),
            float(t_max),
            int(curve_count),
            str(coord_mode),
            str(units),
            float(r_mm),
            float(chord_tol_mm),
            int(max_points),
        )
    except TypeError:
        return None
    except Exception as exc:
        return ParametricEvalResult(
            curves=[],
            errors=[{"field": "a", "line": 1, "col": 1, "message": str(exc)}],
            backend="rust",
        )

    if isinstance(raw, dict):
        errs = list(raw.get("errors") or [])
        warns = list(raw.get("warnings") or [])
        raw_curves = raw.get("curves") or []
        curves: List[np.ndarray] = []
        total_pts = 0
        for c in raw_curves:
            arr = np.asarray(c, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 3:
                curves.append(arr[:, :3])
                total_pts += int(arr.shape[0])
        return ParametricEvalResult(
            curves=curves,
            errors=errs,
            warnings=warns,
            point_count=int(raw.get("point_count", total_pts)),
            truncated=bool(raw.get("truncated", False)),
            backend="rust",
        )
    if isinstance(raw, (list, tuple)):
        curves = []
        total_pts = 0
        for c in raw:
            arr = np.asarray(c, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 3:
                curves.append(arr[:, :3])
                total_pts += int(arr.shape[0])
        return ParametricEvalResult(
            curves=curves,
            point_count=total_pts,
            truncated=total_pts >= max_points,
            backend="rust",
        )
    return None


def evaluate_parametric_curves(
    op: OperationParams,
    r_mm: float,
    *,
    prefer_rust: bool = True,
) -> ParametricEvalResult:
    """
    Evaluate parametric curve families into list of `(M, 3)` float64 arrays `[x_mm, y_mm, z_val]`.
    Handles both `"simple"` (expression) and `"script"` (`op.parametric_script_curves`) modes.
    """
    max_pts = max(100, int(op.parametric_max_points))
    coord_mode = str(op.parametric_coord_mode)
    units = str(op.parametric_units)
    r_val = max(0.5, float(r_mm))

    if op.parametric_mode == "script":
        raw_curves = op.parametric_script_curves or []
        if not raw_curves:
            return ParametricEvalResult(
                curves=[],
                warnings=["No script curves provided yet. Run the JS script to generate curves."],
                point_count=0,
                truncated=False,
                backend="script",
            )
        out_curves: List[np.ndarray] = []
        total_pts = 0
        truncated = False
        for c in raw_curves:
            if not c or len(c) < 2:
                continue
            rem = max_pts - total_pts
            if rem < 2:
                truncated = True
                break
            rows = c[:rem]
            if len(rows) < len(c):
                truncated = True
            pts_list: List[Tuple[float, float, float]] = []
            for p in rows:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    continue
                a_v = float(p[0])
                b_v = float(p[1])
                z_v = float(p[2]) if len(p) >= 3 else (1.0 if op.parametric_z_mode == "depth_norm" else -float(op.max_stepdown))
                pts_list.append((a_v, b_v, z_v))
            if len(pts_list) < 2:
                continue
            arr = np.asarray(pts_list, dtype=np.float64)
            x, y, z = _convert_abz_to_xyz(arr[:, 0], arr[:, 1], arr[:, 2], coord_mode, units, r_val)
            out_curves.append(np.column_stack((x, y, z)))
            total_pts += len(pts_list)
        warns: List[str] = []
        if truncated:
            warns.append(f"Script curve points capped at {max_pts:,}.")
        return ParametricEvalResult(
            curves=out_curves,
            warnings=warns,
            point_count=total_pts,
            truncated=truncated,
            backend="script",
        )

    # Simple expression mode
    params: List[FunctionParam] = list(op.parametric_params or [])
    param_names = [p.name for p in params]
    param_values = [float(p.value) for p in params]
    t_min = float(op.parametric_t_min)
    t_max = float(op.parametric_t_max)
    if not (math.isfinite(t_min) and math.isfinite(t_max)) or t_max <= t_min:
        return ParametricEvalResult(
            curves=[],
            errors=[{"field": "a", "line": 1, "col": 1, "message": "t_max must be strictly greater than t_min."}],
            backend="python",
        )
    curve_count = max(1, int(op.parametric_curve_count))
    chord_tol = max(0.002, float(op.parametric_chord_tol_mm))

    if prefer_rust:
        rs_res = _try_rust_eval_curves(
            op.parametric_expr_a,
            op.parametric_expr_b,
            op.parametric_expr_z,
            param_names,
            param_values,
            t_min,
            t_max,
            curve_count,
            coord_mode,
            units,
            r_val,
            chord_tol,
            max_pts,
        )
        if rs_res is not None:
            return rs_res

    # Pure-Python / NumPy fallback
    errors: List[Dict[str, Any]] = []
    progs: Dict[str, Optional[SimpleProgram]] = {"a": None, "b": None, "z": None}
    for fld, expr in (
        ("a", op.parametric_expr_a),
        ("b", op.parametric_expr_b),
        ("z", op.parametric_expr_z),
    ):
        try:
            progs[fld] = _parse_parametric_expr(expr, param_names)
        except FunctionCodeError as exc:
            errors.append({"field": fld, "line": exc.line, "col": exc.col, "message": exc.message})
    if errors:
        return ParametricEvalResult(curves=[], errors=errors, backend="python")

    prog_a = progs["a"]
    prog_b = progs["b"]
    prog_z = progs["z"]
    assert prog_a is not None and prog_b is not None and prog_z is not None

    base_env: Dict[str, Any] = {**CONSTANTS, "N": float(curve_count), "R_mm": r_val}
    for name, val in zip(param_names, param_values):
        base_env[name] = val

    def _eval_t(t_arr: np.ndarray, k_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        env = {**base_env, "t": t_arr, "k": float(k_idx)}
        n = int(t_arr.shape[0])
        a_v = _eval_program_vec(prog_a, env, n)
        b_v = _eval_program_vec(prog_b, env, n)
        z_v = _eval_program_vec(prog_z, env, n)
        return _convert_abz_to_xyz(a_v, b_v, z_v, coord_mode, units, r_val)

    # Adaptive subdivision per curve
    z_err_scale = (
        float(op.parametric_max_depth_mm) if op.parametric_max_depth_mm is not None else float(op.max_stepdown)
        if op.parametric_z_mode == "depth_norm"
        else 1.0
    )
    out_curves = []
    total_pts = 0
    truncated = False
    per_curve_init = max(17, min(129, max(17, max_pts // max(curve_count * 4, 1))))

    for k_idx in range(curve_count):
        rem_budget = max_pts - total_pts
        if rem_budget < 2:
            truncated = True
            break
        n_init = min(per_curve_init, rem_budget)
        if n_init < 2:
            truncated = True
            break
        t = np.linspace(t_min, t_max, n_init, dtype=np.float64)
        x, y, z = _eval_t(t, k_idx)

        for _ in range(10):
            rem_add = max_pts - (total_pts + int(t.shape[0]))
            if rem_add <= 0:
                truncated = True
                break
            t_mid = 0.5 * (t[:-1] + t[1:])
            xm, ym, zm = _eval_t(t_mid, k_idx)

            x_lin = 0.5 * (x[:-1] + x[1:])
            y_lin = 0.5 * (y[:-1] + y[1:])
            z_lin = 0.5 * (z[:-1] + z[1:])

            xy_err = np.hypot(xm - x_lin, ym - y_lin)
            z_err = np.abs(zm - z_lin) * z_err_scale
            fin_ok = (
                np.isfinite(x[:-1]) & np.isfinite(y[:-1]) & np.isfinite(z[:-1])
                & np.isfinite(x[1:]) & np.isfinite(y[1:]) & np.isfinite(z[1:])
                & np.isfinite(xm) & np.isfinite(ym) & np.isfinite(zm)
            )
            need_split = fin_ok & ((xy_err > chord_tol) | (z_err > chord_tol))
            split_idx = np.nonzero(need_split)[0]
            if split_idx.size == 0:
                break
            if split_idx.size > rem_add:
                # Prioritize intervals with largest error
                err_score = np.maximum(xy_err[split_idx], z_err[split_idx])
                top_order = np.argsort(err_score)[-rem_add:]
                split_idx = np.sort(split_idx[top_order])
                truncated = True

            # Merge split midpoints into sorted arrays
            n_old = int(t.shape[0])
            n_add = int(split_idx.size)
            n_new = n_old + n_add
            # Positions of old elements after inserting midpoints after each split_idx
            offsets = np.zeros(n_old, dtype=np.int64)
            offsets[split_idx + 1] = 1
            old_pos = np.arange(n_old, dtype=np.int64) + np.cumsum(offsets)
            mid_pos = old_pos[split_idx] + 1

            t_new = np.empty(n_new, dtype=np.float64)
            x_new = np.empty(n_new, dtype=np.float64)
            y_new = np.empty(n_new, dtype=np.float64)
            z_new = np.empty(n_new, dtype=np.float64)
            t_new[old_pos] = t
            x_new[old_pos] = x
            y_new[old_pos] = y
            z_new[old_pos] = z
            t_new[mid_pos] = t_mid[split_idx]
            x_new[mid_pos] = xm[split_idx]
            y_new[mid_pos] = ym[split_idx]
            z_new[mid_pos] = zm[split_idx]
            t, x, y, z = t_new, x_new, y_new, z_new

        out_curves.append(np.column_stack((x, y, z)))
        total_pts += int(t.shape[0])

    warnings: List[str] = []
    if truncated:
        warnings.append(f"Point budget reached ({max_pts:,} points); increase max points or chord tolerance.")
    return ParametricEvalResult(
        curves=out_curves,
        warnings=warnings,
        point_count=total_pts,
        truncated=truncated,
        backend="python",
    )


def _sample_grid_bilinear(grid_z: np.ndarray, x: float, y: float, x0: float, y0: float, dx: float) -> float:
    return float(bilinear_sample(grid_z, x, y, x0, y0, dx))


def _map_z_and_split_gaps(
    curves: List[np.ndarray],
    op: OperationParams,
    grid: CoinGrid,
    target_z: np.ndarray,
    face_depth: float,
) -> List[np.ndarray]:
    """
    Map raw curve `z_val` to physical CNC Z (mm) relative to `blank` (`-face_depth`) or
    `relief` (`target_z` bilinear sample), splitting at non-cutting gaps with crossing interpolation.
    """
    z_mode = str(op.parametric_z_mode)
    z_ref_mode = str(op.parametric_z_ref)
    eff_max_depth = (
        float(op.parametric_max_depth_mm)
        if op.parametric_max_depth_mm is not None
        else float(op.max_stepdown)
    )
    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)

    def _z_ref_at(px: float, py: float) -> float:
        if z_ref_mode == "relief":
            return _sample_grid_bilinear(target_z, px, py, x0, y0, dx)
        return -float(face_depth)

    def _is_cutting(zv: float) -> bool:
        if not math.isfinite(zv):
            return False
        if z_mode == "depth_norm":
            return zv > _GAP_EPS
        return zv <= _GAP_EPS

    def _phys_z(px: float, py: float, zv: float) -> float:
        zr = _z_ref_at(px, py)
        if z_mode == "depth_norm":
            d = max(0.0, min(1.0, zv)) * eff_max_depth
            return zr - d
        return zr + zv

    out_polylines: List[np.ndarray] = []
    for arr in curves:
        if arr.shape[0] < 2:
            continue
        cur: List[Tuple[float, float, float]] = []

        def _flush() -> None:
            if len(cur) >= 2:
                out_polylines.append(np.asarray(cur, dtype=np.float64))
            cur.clear()

        def _append(px: float, py: float, pz: float) -> None:
            if cur:
                lx, ly, lz = cur[-1]
                if (px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2 < 1e-12:
                    return
            cur.append((px, py, pz))

        for i in range(arr.shape[0] - 1):
            x0_p, y0_p, z0_v = float(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2])
            x1_p, y1_p, z1_v = float(arr[i + 1, 0]), float(arr[i + 1, 1]), float(arr[i + 1, 2])
            if not (
                math.isfinite(x0_p) and math.isfinite(y0_p) and math.isfinite(z0_v)
                and math.isfinite(x1_p) and math.isfinite(y1_p) and math.isfinite(z1_v)
            ):
                _flush()
                continue
            in0 = _is_cutting(z0_v)
            in1 = _is_cutting(z1_v)
            if in0 and in1:
                if not cur:
                    _append(x0_p, y0_p, _phys_z(x0_p, y0_p, z0_v))
                _append(x1_p, y1_p, _phys_z(x1_p, y1_p, z1_v))
            elif in0 and not in1:
                if not cur:
                    _append(x0_p, y0_p, _phys_z(x0_p, y0_p, z0_v))
                denom = z1_v - z0_v
                frac = max(0.0, min(1.0, (0.0 - z0_v) / denom)) if abs(denom) > 1e-12 else 0.0
                cx = x0_p + frac * (x1_p - x0_p)
                cy = y0_p + frac * (y1_p - y0_p)
                _append(cx, cy, _phys_z(cx, cy, 0.0))
                _flush()
            elif not in0 and in1:
                denom = z1_v - z0_v
                frac = max(0.0, min(1.0, (0.0 - z0_v) / denom)) if abs(denom) > 1e-12 else 1.0
                cx = x0_p + frac * (x1_p - x0_p)
                cy = y0_p + frac * (y1_p - y0_p)
                _append(cx, cy, _phys_z(cx, cy, 0.0))
                _append(x1_p, y1_p, _phys_z(x1_p, y1_p, z1_v))
            else:
                _flush()
        _flush()
    return out_polylines


def _point_in_op_area_mask(px: float, py: float, op: OperationParams) -> bool:
    if not bool(getattr(op, "area_mask_enabled", False)):
        return True
    mode = getattr(op, "area_mask_mode", "polar")
    if mode == "cartesian":
        x_min = getattr(op, "area_mask_x_min", None)
        x_max = getattr(op, "area_mask_x_max", None)
        y_min = getattr(op, "area_mask_y_min", None)
        y_max = getattr(op, "area_mask_y_max", None)
        return (
            (x_min is None or px >= float(x_min) - 1e-6)
            and (x_max is None or px <= float(x_max) + 1e-6)
            and (y_min is None or py >= float(y_min) - 1e-6)
            and (y_max is None or py <= float(y_max) + 1e-6)
        )
    r_min = getattr(op, "area_mask_r_min", None)
    r_max = getattr(op, "area_mask_r_max", None)
    a_min_deg = getattr(op, "area_mask_angle_min_deg", None)
    a_max_deg = getattr(op, "area_mask_angle_max_deg", None)
    r = math.hypot(px, py)
    if r_min is not None and r < float(r_min) - 1e-6:
        return False
    if r_max is not None and r > float(r_max) + 1e-6:
        return False
    if a_min_deg is not None or a_max_deg is not None:
        theta_deg = math.degrees(math.atan2(py, px)) % 360.0
        if a_min_deg is not None and a_max_deg is not None:
            a_min = float(a_min_deg) % 360.0
            a_max = float(a_max_deg) % 360.0
            if abs((a_max - a_min) % 360.0) < 1e-6 and float(a_max_deg) != float(a_min_deg):
                pass
            elif a_min <= a_max:
                if not (a_min - 1e-5 <= theta_deg <= a_max + 1e-5):
                    return False
            else:
                if not (theta_deg >= a_min - 1e-5 or theta_deg <= a_max + 1e-5):
                    return False
        elif a_min_deg is not None:
            if theta_deg < (float(a_min_deg) % 360.0) - 1e-5:
                return False
        else:
            if theta_deg > (float(a_max_deg) % 360.0) + 1e-5:
                return False
    return True


def _clip_polylines_boundary_and_mask(
    polylines: List[np.ndarray],
    op: OperationParams,
    r_clip_mm: float,
) -> List[np.ndarray]:
    """
    Clip polylines to radius `r_clip_mm` (and active operation Area Mask when `clip_boundary` is True),
    using bisection for exact boundary crossing interpolation.
    """
    use_mask = bool(op.parametric_clip_boundary) and bool(getattr(op, "area_mask_enabled", False))
    r_lim = float(r_clip_mm) + 1e-6

    def _inside(px: float, py: float) -> bool:
        if (px * px + py * py) > r_lim * r_lim:
            return False
        if use_mask and not _point_in_op_area_mask(px, py, op):
            return False
        return True

    def _bisect(
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p0_in: bool,
    ) -> Tuple[float, float, float]:
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            mx = p0[0] + mid * (p1[0] - p0[0])
            my = p0[1] + mid * (p1[1] - p0[1])
            if _inside(mx, my) == p0_in:
                lo = mid
            else:
                hi = mid
        t = lo if p0_in else hi
        return (
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
            p0[2] + t * (p1[2] - p0[2]),
        )

    out: List[np.ndarray] = []
    for pts in polylines:
        if pts.shape[0] < 2:
            continue
        cur: List[Tuple[float, float, float]] = []

        def _append(pt: Tuple[float, float, float]) -> None:
            if cur:
                lx, ly, lz = cur[-1]
                if (pt[0] - lx) ** 2 + (pt[1] - ly) ** 2 + (pt[2] - lz) ** 2 < 1e-12:
                    return
            cur.append(pt)

        def _flush() -> None:
            if len(cur) >= 2:
                out.append(np.asarray(cur, dtype=np.float64))
            cur.clear()

        for k in range(pts.shape[0] - 1):
            p0 = (float(pts[k, 0]), float(pts[k, 1]), float(pts[k, 2]))
            p1 = (float(pts[k + 1, 0]), float(pts[k + 1, 1]), float(pts[k + 1, 2]))
            seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            n_sub = max(1, int(math.ceil(seg_len / 0.15))) if seg_len > 0.15 else 1
            prev_pt = p0
            prev_in = _inside(p0[0], p0[1])
            for s in range(1, n_sub + 1):
                frac = s / n_sub
                cur_pt = (
                    p0[0] + frac * (p1[0] - p0[0]),
                    p0[1] + frac * (p1[1] - p0[1]),
                    p0[2] + frac * (p1[2] - p0[2]),
                )
                cur_in = _inside(cur_pt[0], cur_pt[1])
                if prev_in and cur_in:
                    if not cur:
                        _append(prev_pt)
                    if s == n_sub:
                        _append(cur_pt)
                elif prev_in and not cur_in:
                    if not cur:
                        _append(prev_pt)
                    _append(_bisect(prev_pt, cur_pt, True))
                    _flush()
                elif not prev_in and cur_in:
                    _append(_bisect(prev_pt, cur_pt, False))
                    _append(cur_pt)
                prev_pt = cur_pt
                prev_in = cur_in
        _flush()
    return out


def preview_parametric_curves(
    op: OperationParams,
    grid: CoinGrid,
    target_z: np.ndarray,
    face_depth: float = 0.0,
    side_setup: Optional[SideReliefSetup] = None,
) -> Dict[str, Any]:
    """
    Lightweight 3D preview pipeline for `POST /api/parametric/preview`:
    evaluates curves, applies Z-ref draping & gap splitting, and clips to boundary/area mask.
    """
    r_mm = compute_machinable_radius_mm(grid, side_setup)
    eval_res = evaluate_parametric_curves(op, r_mm)
    if eval_res.errors:
        return {
            "ok": False,
            "polylines": [],
            "point_count": 0,
            "curve_count": 0,
            "truncated": False,
            "backend": eval_res.backend,
            "r_mm": round(r_mm, 4),
            "errors": eval_res.errors,
            "warnings": eval_res.warnings,
        }

    mapped = _map_z_and_split_gaps(eval_res.curves, op, grid, target_z, face_depth)
    r_clip = r_mm if bool(op.parametric_clip_boundary) else float(grid.blank_radius)
    clipped = _clip_polylines_boundary_and_mask(mapped, op, r_clip)

    polylines: List[List[List[float]]] = []
    total_pts = 0
    for arr in clipped:
        polylines.append(
            [[round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)] for p in arr]
        )
        total_pts += int(arr.shape[0])

    return {
        "ok": True,
        "polylines": polylines,
        "point_count": total_pts,
        "curve_count": len(polylines),
        "truncated": eval_res.truncated,
        "backend": eval_res.backend,
        "r_mm": round(r_mm, 4),
        "errors": [],
        "warnings": eval_res.warnings,
    }


def _effective_tool_radius_at_depth(tool: ToolDefinition, doc: float) -> float:
    r_max = 0.5 * float(tool.diameter)
    d = max(0.0, float(doc))
    if tool.tool_type == ToolType.FLAT:
        return r_max
    if tool.tool_type == ToolType.BALL:
        if d >= r_max:
            return r_max
        return math.sqrt(max(0.0, 2.0 * r_max * d - d * d))
    half_ang = math.radians(max(1.0, min(85.0, 0.5 * float(tool.included_angle_deg))))
    r_tip = 0.5 * float(tool.tip_diameter)
    if tool.tool_type == ToolType.V_ENGRAVE:
        return min(r_max, r_tip + d * math.tan(half_ang))
    # TAPERED_BALL
    if d <= r_tip:
        return math.sqrt(max(0.0, 2.0 * r_tip * d - d * d))
    return min(r_max, r_tip + (d - r_tip) * math.tan(half_ang))


def _measure_radial_engagement_mm(
    stock_z: np.ndarray,
    x0_g: float,
    y0_g: float,
    dx_g: float,
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    tool: ToolDefinition,
) -> float:
    """Estimate lateral material engagement width (mm) across tool width perpendicular to segment."""
    vx = p1[0] - p0[0]
    vy = p1[1] - p0[1]
    seg_len = math.hypot(vx, vy)
    if seg_len < 1e-6:
        return 0.0
    nx = -vy / seg_len
    ny = vx / seg_len
    xm = 0.5 * (p0[0] + p1[0])
    ym = 0.5 * (p0[1] + p1[1])
    zm = 0.5 * (p0[2] + p1[2])

    stock_center = _sample_grid_bilinear(stock_z, xm, ym, x0_g, y0_g, dx_g)
    doc = max(0.0, stock_center - zm)
    r_eff = _effective_tool_radius_at_depth(tool, doc)
    if r_eff <= 1e-5:
        return 0.0

    n_samples = 9
    engaged = 0
    for s in range(n_samples):
        u = -1.0 + 2.0 * (s / (n_samples - 1))
        px = xm + u * r_eff * nx
        py = ym + u * r_eff * ny
        sz = _sample_grid_bilinear(stock_z, px, py, x0_g, y0_g, dx_g)
        if sz > zm + 1e-3:
            engaged += 1
    return (engaged / float(n_samples)) * (2.0 * r_eff)


def _polyline_cumlen(pts: np.ndarray) -> np.ndarray:
    dxy = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    out = np.empty(pts.shape[0], dtype=np.float64)
    out[0] = 0.0
    out[1:] = np.cumsum(dxy)
    return out


def generate_parametric_curve_toolpath(
    op: OperationParams,
    tool: ToolDefinition,
    target_z: np.ndarray,
    current_stock_z: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    face_depth: float = 0.0,
    side_setup: Optional[SideReliefSetup] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generate SoA moves (`move_xyz`, `move_kind`, `move_role`, `move_feed`) and updated `stock_after`
    plus metadata stats (`overload_segments`, `max_engaged_mm`, `overload_pct`, `pre_relief_passes`)
    for a `StrategyType.PARAMETRIC_CURVE` operation.
    """
    from .toolpath import (
        CHAIN_ROLE_FINISH,
        CHAIN_ROLE_OVERLOAD,
        CHAIN_ROLE_PRE_RELIEF,
        MOVE_KIND_CUT,
        MOVE_KIND_PLUNGE,
        MOVE_KIND_RAPID,
    )

    x0_g, y0_g, dx_g = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    r_mm = compute_machinable_radius_mm(grid, side_setup)
    eval_res = evaluate_parametric_curves(op, r_mm)
    stock_work = current_stock_z.copy()

    if eval_res.errors or not eval_res.curves:
        empty_xyz = np.zeros((0, 3), dtype=np.float32)
        empty_u8 = np.zeros((0,), dtype=np.uint8)
        empty_f32 = np.zeros((0,), dtype=np.float32)
        return (
            empty_xyz,
            empty_u8,
            empty_u8,
            empty_f32,
            stock_work,
            {"overload_segments": 0, "max_engaged_mm": 0.0, "overload_pct": 0.0, "pre_relief_passes": 0},
        )

    mapped = _map_z_and_split_gaps(eval_res.curves, op, grid, target_z, face_depth)
    r_clip = r_mm if bool(op.parametric_clip_boundary) else float(grid.blank_radius)
    clipped = _clip_polylines_boundary_and_mask(mapped, op, r_clip)

    if not clipped:
        empty_xyz = np.zeros((0, 3), dtype=np.float32)
        empty_u8 = np.zeros((0,), dtype=np.uint8)
        empty_f32 = np.zeros((0,), dtype=np.float32)
        return (
            empty_xyz,
            empty_u8,
            empty_u8,
            empty_f32,
            stock_work,
            {"overload_segments": 0, "max_engaged_mm": 0.0, "overload_pct": 0.0, "pre_relief_passes": 0},
        )

    safe_z = float(blank.safe_z)
    max_stepdown = max(0.005, float(op.max_stepdown))
    stepover = max(0.002, float(op.stepover))
    feed_xy = float(op.feed_xy)
    feed_z = float(op.feed_z)
    throttle_mode = str(op.parametric_radial_check_mode) == "throttle"
    closed_tol = max(0.05, 2.0 * float(op.parametric_chord_tol_mm))

    # Planning stock: starts from current stock when rest_machining else fresh Z=0
    planning_stock = stock_work.copy() if bool(op.rest_machining) else np.zeros_like(stock_work)

    xyz_list: List[Tuple[float, float, float]] = []
    kind_list: List[int] = []
    role_list: List[int] = []
    feed_list: List[float] = []

    overload_segments = 0
    total_cut_segments = 0
    max_engaged_mm = 0.0
    max_extra_passes = 0

    def _emit(kind: int, x: float, y: float, z: float, role: int, feed: float) -> None:
        if xyz_list:
            lx, ly, lz = xyz_list[-1]
            if (x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2 < 1e-12:
                return
        xyz_list.append((x, y, z))
        kind_list.append(kind)
        role_list.append(role)
        feed_list.append(feed)

    def _emit_cut_seg(
        x: float,
        y: float,
        z: float,
        base_role: int,
        seg_stock_ref: np.ndarray,
    ) -> Tuple[float, float, float, float, float, float]:
        nonlocal overload_segments, total_cut_segments, max_engaged_mm
        p0 = xyz_list[-1]
        p1 = (x, y, z)
        engaged = _measure_radial_engagement_mm(seg_stock_ref, x0_g, y0_g, dx_g, p0, p1, tool)
        if engaged > max_engaged_mm:
            max_engaged_mm = engaged
        total_cut_segments += 1
        if engaged > stepover * 1.05:
            overload_segments += 1
            seg_role = CHAIN_ROLE_OVERLOAD
            if throttle_mode:
                scale = max(0.25, min(1.0, stepover / max(engaged, 1e-6)))
                seg_feed = feed_xy * scale
            else:
                seg_feed = feed_xy
        else:
            seg_role = base_role
            seg_feed = feed_xy
        _emit(MOVE_KIND_CUT, x, y, z, seg_role, seg_feed)
        return (p0[0], p0[1], p0[2], p1[0], p1[1], p1[2])

    for poly in clipped:
        n_pts = int(poly.shape[0])
        if n_pts < 2:
            continue

        # Sample current planning stock along the polyline
        stock_pts = np.array(
            [_sample_grid_bilinear(planning_stock, float(p[0]), float(p[1]), x0_g, y0_g, dx_g) for p in poly],
            dtype=np.float64,
        )
        target_pts_z = poly[:, 2]
        req_cut = stock_pts - target_pts_z
        max_cut = float(np.max(req_cut))
        if max_cut <= 1e-5:
            continue

        n_passes = max(1, int(math.ceil(max_cut / max_stepdown - 1e-6)))
        if n_passes > 1:
            max_extra_passes = max(max_extra_passes, n_passes - 1)

        cumlen = _polyline_cumlen(poly)
        total_len = float(cumlen[-1])
        is_closed = (
            n_pts >= 3
            and math.hypot(float(poly[0, 0] - poly[-1, 0]), float(poly[0, 1] - poly[-1, 1])) <= closed_tol
        )
        ramp_len = min(2.0, 0.25 * total_len) if total_len > 0.05 else 0.0

        # Build pass Z profiles: pass p (1..n_passes) never exceeds p * max_stepdown below stock_pts
        pass_zs: List[np.ndarray] = [
            np.maximum(target_pts_z, stock_pts - float(p) * max_stepdown)
            for p in range(1, n_passes + 1)
        ]

        if is_closed:
            # Enter once at start of closed loop, then stay down and smoothly ramp between passes!
            x_s, y_s = float(poly[0, 0]), float(poly[0, 1])
            z_entry_start = min(safe_z, float(stock_pts[0]) + 0.05)
            z_approach = min(safe_z, max(z_entry_start + 0.35, float(pass_zs[0][0]) + 0.35))

            if xyz_list:
                _emit(MOVE_KIND_RAPID, xyz_list[-1][0], xyz_list[-1][1], safe_z, CHAIN_ROLE_FINISH, 0.0)
            _emit(MOVE_KIND_RAPID, x_s, y_s, safe_z, CHAIN_ROLE_FINISH, 0.0)
            _emit(MOVE_KIND_RAPID, x_s, y_s, z_approach, CHAIN_ROLE_FINISH, 0.0)
            _emit(MOVE_KIND_PLUNGE, x_s, y_s, z_entry_start, CHAIN_ROLE_FINISH, feed_z)

            prev_z_profile = np.full(n_pts, z_entry_start, dtype=np.float64)
            for p_idx, z_prof in enumerate(pass_zs):
                base_role = CHAIN_ROLE_PRE_RELIEF if p_idx < n_passes - 1 else CHAIN_ROLE_FINISH
                pass_segs: List[Tuple[float, float, float, float, float, float]] = []
                ramp_end_idx = 0

                for i in range(1, n_pts):
                    xi, yi = float(poly[i, 0]), float(poly[i, 1])
                    if ramp_len > 1e-6 and float(cumlen[i]) < ramp_len:
                        frac = float(cumlen[i]) / ramp_len
                        zi = float(prev_z_profile[i]) + frac * (float(z_prof[i]) - float(prev_z_profile[i]))
                        ramp_end_idx = i
                    else:
                        zi = float(z_prof[i])
                    pass_segs.append(_emit_cut_seg(xi, yi, zi, base_role, planning_stock))

                # On the final pass, complete the short ramp overlap at full final depth so no ramp wedge remains
                if p_idx == n_passes - 1 and ramp_end_idx > 0:
                    for i in range(1, min(ramp_end_idx + 2, n_pts)):
                        xi, yi, zi = float(poly[i, 0]), float(poly[i, 1]), float(z_prof[i])
                        pass_segs.append(_emit_cut_seg(xi, yi, zi, CHAIN_ROLE_FINISH, planning_stock))

                if pass_segs:
                    seg_arr = np.asarray(pass_segs, dtype=np.float32)
                    stamp_toolpath_into_stock(planning_stock, seg_arr, x0_g, y0_g, dx_g, tool=tool)
                    stamp_toolpath_into_stock(stock_work, seg_arr, x0_g, y0_g, dx_g, tool=tool)
                prev_z_profile = z_prof
        else:
            # Open curve: retract between passes, linear ramp entry on each plunge
            for p_idx, z_prof in enumerate(pass_zs):
                base_role = CHAIN_ROLE_PRE_RELIEF if p_idx < n_passes - 1 else CHAIN_ROLE_FINISH
                x_s, y_s = float(poly[0, 0]), float(poly[0, 1])
                z_start_surf = (
                    float(stock_pts[0])
                    if p_idx == 0
                    else float(pass_zs[p_idx - 1][0])
                )
                z_target_0 = float(z_prof[0])
                z_approach = min(safe_z, max(z_start_surf + 0.35, z_target_0 + 0.35))

                if xyz_list:
                    _emit(MOVE_KIND_RAPID, xyz_list[-1][0], xyz_list[-1][1], safe_z, base_role, 0.0)
                _emit(MOVE_KIND_RAPID, x_s, y_s, safe_z, base_role, 0.0)
                _emit(MOVE_KIND_RAPID, x_s, y_s, z_approach, base_role, 0.0)

                pass_segs = []
                need_ramp = ramp_len > 0.05 and (z_start_surf - z_target_0) > 0.02
                if need_ramp:
                    # Linear ramp entry along curve start then clean back to p0 so exact curve is cut to full depth
                    _emit(MOVE_KIND_PLUNGE, x_s, y_s, z_start_surf, base_role, feed_z)
                    ramp_idx = 1
                    for i in range(1, n_pts):
                        ramp_idx = i
                        frac = min(1.0, float(cumlen[i]) / ramp_len)
                        zi = z_start_surf + frac * (float(z_prof[i]) - z_start_surf)
                        pass_segs.append(_emit_cut_seg(float(poly[i, 0]), float(poly[i, 1]), zi, base_role, planning_stock))
                        if float(cumlen[i]) >= ramp_len:
                            break
                    # Return along ramped segment at full pass depth to level the entry
                    for i in range(ramp_idx - 1, -1, -1):
                        pass_segs.append(
                            _emit_cut_seg(
                                float(poly[i, 0]), float(poly[i, 1]), float(z_prof[i]), base_role, planning_stock
                            )
                        )
                else:
                    _emit(MOVE_KIND_PLUNGE, x_s, y_s, z_target_0, base_role, feed_z)

                # Cut full curve forward at pass depth
                for i in range(1, n_pts):
                    pass_segs.append(
                        _emit_cut_seg(
                            float(poly[i, 0]), float(poly[i, 1]), float(z_prof[i]), base_role, planning_stock
                        )
                    )

                if pass_segs:
                    seg_arr = np.asarray(pass_segs, dtype=np.float32)
                    stamp_toolpath_into_stock(planning_stock, seg_arr, x0_g, y0_g, dx_g, tool=tool)
                    stamp_toolpath_into_stock(stock_work, seg_arr, x0_g, y0_g, dx_g, tool=tool)

    # Final retract to safe_z
    if xyz_list:
        _emit(MOVE_KIND_RAPID, xyz_list[-1][0], xyz_list[-1][1], safe_z, CHAIN_ROLE_FINISH, 0.0)

    move_xyz = np.asarray(xyz_list, dtype=np.float32) if xyz_list else np.zeros((0, 3), dtype=np.float32)
    move_kind = np.asarray(kind_list, dtype=np.uint8) if kind_list else np.zeros((0,), dtype=np.uint8)
    move_role = np.asarray(role_list, dtype=np.uint8) if role_list else np.zeros((0,), dtype=np.uint8)
    move_feed = np.asarray(feed_list, dtype=np.float32) if feed_list else np.zeros((0,), dtype=np.float32)

    overload_pct = 100.0 * overload_segments / max(total_cut_segments, 1)
    meta = {
        "overload_segments": int(overload_segments),
        "max_engaged_mm": round(float(max_engaged_mm), 4),
        "overload_pct": round(float(overload_pct), 2),
        "pre_relief_passes": int(max_extra_passes),
    }
    return move_xyz, move_kind, move_role, move_feed, stock_work, meta
