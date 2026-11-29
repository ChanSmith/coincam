from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numba
import numpy as np

from .kernels import (
    ToolKernel,
    build_tool_kernel,
    compute_surface_contact_z,
    compute_tool_achievable_surface,
    get_backend_info,
    stamp_toolpath_into_stock,
)
from .models import ToolDefinition
from .rotary_geometry import RotaryGrid
from .rotary_models import (
    RotaryOperationParams,
    RotaryStockSetup,
    RotaryStrategyType,
)


ROLE_RAPID = 0
ROLE_PLUNGE = 1
ROLE_CUT = 2
ROLE_PRE_RELIEF = 3

_ROLE_TO_KIND = ("rapid", "plunge", "cut", "pre_relief")


@dataclass
class RotaryMove:
    x: float
    z: float        # Radial distance from rotary X-centerline (mm)
    a: float        # A-axis angle (degrees; may be continuous > 360)
    role: int = ROLE_CUT  # 0=rapid, 1=plunge, 2=cut, 3=pre_relief

    @property
    def kind(self) -> str:
        return _ROLE_TO_KIND[self.role] if 0 <= self.role < len(_ROLE_TO_KIND) else "cut"


@dataclass
class RotaryOperationStats:
    operation_id: str
    operation_name: str
    tool_name: str
    strategy: str
    move_count: int
    cut_distance_mm: float
    rapid_distance_mm: float
    plunge_distance_mm: float
    estimated_time_sec: float
    pre_relief_passes: int
    volume_removed_mm3: float
    backend: str


@dataclass
class RotaryOperationResult:
    op_id: str
    moves: List[RotaryMove]
    stats: RotaryOperationStats
    stock_after: np.ndarray          # float32 (n_theta, n_x)
    rest_delta: np.ndarray           # float32 (n_theta, n_x)
    z_cl: np.ndarray                 # float32 (n_theta, n_x)
    achievable_surface: np.ndarray   # float32 (n_theta, n_x)


def _check_cancel(cancel_event: Any) -> None:
    if cancel_event is not None and callable(getattr(cancel_event, "is_set", None)):
        if cancel_event.is_set():
            raise InterruptedError("Rotary toolpath generation cancelled.")


def _emit_progress(progress_cb: Optional[Callable[[float, str], None]], pct: float, msg: str) -> None:
    if progress_cb is not None:
        try:
            progress_cb(float(pct), msg)
        except Exception:
            pass


def _periodic_pad_rows(arr: np.ndarray, pad: int) -> np.ndarray:
    """Periodically pad `(n_theta, n_x)` along axis 0 (`theta`) by `pad` rows top & bottom."""
    p = max(1, int(pad))
    return np.ascontiguousarray(
        np.pad(arr.astype(np.float32, copy=False), ((p, p), (0, 0)), mode="wrap"),
        dtype=np.float32,
    )


def compute_rotary_contact_z(
    target_radii: np.ndarray,
    kernel: ToolKernel,
    ds: float,
) -> np.ndarray:
    """
    Periodic-wrapped cutter-location surface `z_cl` on `(n_theta, n_x)` using
    CoinCAM's Rust/GPU `compute_surface_contact_z` kernel.
    """
    n_theta = int(target_radii.shape[0])
    pad = int(math.ceil(kernel.effective_radius / max(ds, 1e-4))) + 2
    padded = _periodic_pad_rows(target_radii, pad)
    z_pad = compute_surface_contact_z(padded, kernel.di, kernel.dj, kernel.dz)
    return np.ascontiguousarray(z_pad[pad : pad + n_theta, :], dtype=np.float32)


def compute_rotary_achievable_surface(
    z_cl: np.ndarray,
    phys_kernel: ToolKernel,
    ds: float,
) -> np.ndarray:
    """
    Periodic-wrapped achievable surface erosion on `(n_theta, n_x)` using
    CoinCAM's Rust/GPU `compute_tool_achievable_surface` kernel.
    """
    n_theta = int(z_cl.shape[0])
    pad = int(math.ceil(phys_kernel.effective_radius / max(ds, 1e-4))) + 2
    padded = _periodic_pad_rows(z_cl, pad)
    s_pad = compute_tool_achievable_surface(padded, phys_kernel)
    return np.ascontiguousarray(s_pad[pad : pad + n_theta, :], dtype=np.float32)


@numba.njit(cache=True)
def _sample_periodic_bilinear_1d(
    field: np.ndarray,
    xs: np.ndarray,
    a_degs: np.ndarray,
    x_min: float,
    dx: float,
) -> np.ndarray:
    """Vectorized periodic-theta, clamped-X bilinear interpolation on `(n_theta, n_x)`."""
    n_theta, n_x = field.shape
    n = xs.shape[0]
    out = np.empty(n, dtype=np.float32)
    inv_dx = 1.0 / max(dx, 1e-6)
    deg_to_idx = float(n_theta) / 360.0

    for k in range(n):
        fx = (float(xs[k]) - x_min) * inv_dx
        j0 = int(math.floor(fx))
        du = fx - j0
        if j0 < 0:
            j0 = 0
            du = 0.0
        elif j0 >= n_x - 1:
            j0 = n_x - 2
            du = 1.0
        j1 = j0 + 1

        a_mod = float(a_degs[k]) % 360.0
        if a_mod < 0.0:
            a_mod += 360.0
        ft = a_mod * deg_to_idx
        i0 = int(math.floor(ft)) % n_theta
        dv = ft - math.floor(ft)
        i1 = (i0 + 1) % n_theta

        v00 = float(field[i0, j0])
        v01 = float(field[i0, j1])
        v10 = float(field[i1, j0])
        v11 = float(field[i1, j1])

        r0 = v00 * (1.0 - du) + v01 * du
        r1 = v10 * (1.0 - du) + v11 * du
        out[k] = np.float32(r0 * (1.0 - dv) + r1 * dv)
    return out


def _sample_periodic_scalar(field: np.ndarray, x: float, a_deg: float, x_min: float, dx: float) -> float:
    n_theta, n_x = field.shape
    fx = (x - x_min) / max(dx, 1e-6)
    j0 = int(math.floor(fx))
    du = fx - j0
    if j0 < 0:
        j0 = 0
        du = 0.0
    elif j0 >= n_x - 1:
        j0 = n_x - 2
        du = 1.0
    j1 = j0 + 1

    a_mod = a_deg % 360.0
    ft = a_mod * (float(n_theta) / 360.0)
    i0 = int(math.floor(ft)) % n_theta
    dv = ft - math.floor(ft)
    i1 = (i0 + 1) % n_theta

    r0 = float(field[i0, j0]) * (1.0 - du) + float(field[i0, j1]) * du
    r1 = float(field[i1, j0]) * (1.0 - du) + float(field[i1, j1]) * du
    return r0 * (1.0 - dv) + r1 * dv


def _extract_periodic_stamp_segments(
    moves: List[RotaryMove],
    circumference: float,
    pad_s: float,
    r_eff: float,
) -> np.ndarray:
    """
    Convert cutting moves `(x, z, a)` into `(M, 6)` segments `[x0, s0, z0, x1, s1, z1]`
    in unwrapped `(x, s)` coordinates, duplicating seam-adjacent segments by `±circumference`
    so periodic-padded `stamp_toolpath_into_stock` is 100% seamless across `0°/360°`.
    """
    if len(moves) < 2:
        return np.zeros((0, 6), dtype=np.float32)

    s_lo_bound = -pad_s - r_eff
    s_hi_bound = circumference + pad_s + r_eff
    deg_to_s = circumference / 360.0

    segs: List[Tuple[float, float, float, float, float, float]] = []
    for k in range(1, len(moves)):
        m0 = moves[k - 1]
        m1 = moves[k]
        if m1.role == ROLE_RAPID:
            continue

        x0, z0, a0 = m0.x, m0.z, m0.a
        x1, z1, a1 = m1.x, m1.z, m1.a
        da = a1 - a0

        # Subdivide rare multi-turn single segments so each stays within <= 180 deg
        n_sub = max(1, int(math.ceil(abs(da) / 180.0)))
        for sub in range(n_sub):
            t0 = sub / n_sub
            t1 = (sub + 1) / n_sub
            sx0 = x0 + (x1 - x0) * t0
            sz0 = z0 + (z1 - z0) * t0
            sa0 = a0 + da * t0
            sx1 = x0 + (x1 - x0) * t1
            sz1 = z0 + (z1 - z0) * t1
            sa1 = a0 + da * t1

            a0_mod = sa0 % 360.0
            s0 = a0_mod * deg_to_s
            s1 = s0 + (sa1 - sa0) * deg_to_s

            s_min = min(s0, s1)
            s_max = max(s0, s1)

            # Primary copy in [0, C)
            segs.append((sx0, s0, sz0, sx1, s1, sz1))
            # Periodic image shifted +C (covers top seam wrap into bottom pad)
            if s_min + circumference <= s_hi_bound:
                segs.append((sx0, s0 + circumference, sz0, sx1, s1 + circumference, sz1))
            # Periodic image shifted -C (covers bottom seam wrap into top pad)
            if s_max - circumference >= s_lo_bound:
                segs.append((sx0, s0 - circumference, sz0, sx1, s1 - circumference, sz1))

    if not segs:
        return np.zeros((0, 6), dtype=np.float32)
    return np.asarray(segs, dtype=np.float32)


def stamp_rotary_moves_into_stock(
    virtual_stock: np.ndarray,
    moves: List[RotaryMove],
    grid: RotaryGrid,
    tool: ToolDefinition,
    radial_allowance: float = 0.0,
) -> np.ndarray:
    """
    Update `virtual_stock` (in-place & returned) by stamping 4-axis cutting moves
    through CoinCAM's Rust/GPU `stamp_toolpath_into_stock` with periodic `theta` wrapping.
    """
    if len(moves) < 2:
        return virtual_stock

    n_theta = int(virtual_stock.shape[0])
    r_eff = 0.5 * float(tool.diameter) + float(radial_allowance)
    pad = int(math.ceil(r_eff / max(grid.ds, 1e-4))) + 2
    pad_s = float(pad) * float(grid.ds)

    segs = _extract_periodic_stamp_segments(moves, grid.circumference, pad_s, r_eff)
    if segs.shape[0] == 0:
        return virtual_stock

    padded = _periodic_pad_rows(virtual_stock, pad)
    x0 = float(grid.x_min)
    y0 = -pad_s
    # Use grid.ds (which matches grid.dx within ~0.2%) so row indices map cleanly to `s`
    dx_eff = float(grid.ds)

    stamp_toolpath_into_stock(
        padded,
        segs,
        x0,
        y0,
        dx_eff,
        tool=tool,
        radial_allowance=radial_allowance,
    )

    core = padded[pad : pad + n_theta, :].copy()
    if pad <= n_theta:
        np.minimum(core[n_theta - pad : n_theta, :], padded[0:pad, :], out=core[n_theta - pad : n_theta, :])
        np.minimum(core[0:pad, :], padded[pad + n_theta : n_theta + 2 * pad, :], out=core[0:pad, :])
    else:
        for r_idx in range(padded.shape[0]):
            t_row = (r_idx - pad) % n_theta
            np.minimum(core[t_row, :], padded[r_idx, :], out=core[t_row, :])

    virtual_stock[:] = core
    return virtual_stock


def _append_span_moves(
    moves: List[RotaryMove],
    xs: np.ndarray,
    as_: np.ndarray,
    zs: np.ndarray,
    role: int,
    retract_z: float,
    skim_z: float,
    cur_state: List[Optional[float]],  # [cur_x, cur_z, cur_a]
) -> None:
    """Append a contiguous cutting span with safe rapid approach and plunge."""
    n = int(xs.shape[0])
    if n == 0:
        return

    sx, sz, sa = float(xs[0]), float(zs[0]), float(as_[0])
    cur_x, cur_z, cur_a = cur_state

    if cur_x is None:
        moves.append(RotaryMove(x=sx, z=retract_z, a=sa, role=ROLE_RAPID))
        moves.append(RotaryMove(x=sx, z=skim_z, a=sa, role=ROLE_RAPID))
        moves.append(RotaryMove(x=sx, z=sz, a=sa, role=ROLE_PLUNGE))
    else:
        need_retract = (
            abs(sx - cur_x) > 1e-4
            or abs(sa - (cur_a or 0.0)) > 1e-4
        )
        if need_retract:
            link_z = min(retract_z, max(skim_z, (cur_z or retract_z)))
            if cur_z is None or cur_z < link_z - 1e-4:
                moves.append(RotaryMove(x=cur_x, z=link_z, a=cur_a or sa, role=ROLE_RAPID))
            moves.append(RotaryMove(x=sx, z=link_z, a=sa, role=ROLE_RAPID))
            moves.append(RotaryMove(x=sx, z=sz, a=sa, role=ROLE_PLUNGE))
        elif cur_z is not None and sz < cur_z - 1e-4:
            moves.append(RotaryMove(x=sx, z=sz, a=sa, role=ROLE_PLUNGE))

    # Emit cutting moves with lightweight collinear pruning to keep point counts crisp
    last_x, last_z, last_a = sx, sz, sa
    for k in range(1, n):
        px, pz, pa = float(xs[k]), float(zs[k]), float(as_[k])
        if k < n - 1:
            nx, nz, na = float(xs[k + 1]), float(zs[k + 1]), float(as_[k + 1])
            # Keep point if Z deviates > 0.004mm from linear interpolation or angle step > 10 deg
            dx_tot = nx - last_x
            da_tot = na - last_a
            seg_len = math.hypot(dx_tot, da_tot)
            if seg_len > 1e-6 and abs(da_tot) < 10.0 and abs(dx_tot) < 4.0:
                t = math.hypot(px - last_x, pa - last_a) / seg_len
                z_interp = last_z + t * (nz - last_z)
                if abs(pz - z_interp) < 0.004:
                    continue
        moves.append(RotaryMove(x=px, z=pz, a=pa, role=role))
        last_x, last_z, last_a = px, pz, pa

    cur_state[0] = last_x
    cur_state[1] = last_z
    cur_state[2] = last_a


def _find_true_spans(mask: np.ndarray, pad_pts: int = 1) -> List[Tuple[int, int]]:
    """Return list of inclusive-exclusive `(start, end)` spans where `mask` is True."""
    n = int(mask.shape[0])
    if n == 0 or not np.any(mask):
        return []
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    spans: List[Tuple[int, int]] = []
    for s, e in zip(starts, ends):
        s_p = max(0, int(s) - pad_pts)
        e_p = min(n, int(e) + pad_pts)
        if spans and s_p <= spans[-1][1] + 2:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e_p))
        else:
            spans.append((s_p, e_p))
    return spans


def _generate_rotary_roughing(
    op: RotaryOperationParams,
    grid: RotaryGrid,
    z_cl: np.ndarray,
    virtual_stock: np.ndarray,
    stock_setup: RotaryStockSetup,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Any,
) -> Tuple[List[RotaryMove], int]:
    """
    Multi-depth radial roughing: steps down by `op.stepdown` from `stock_radius` to `z_cl`,
    skipping empty air where `virtual_stock <= z_level + 0.01`.
    """
    moves: List[RotaryMove] = []
    stock_r = grid.stock_radius
    retract_z = stock_r + float(stock_setup.safe_z)
    skim_c = float(stock_setup.skim_clearance)

    x_lo, x_hi = grid.machinable_x_min, grid.machinable_x_max
    mach_cols = (grid.x_coords >= x_lo - 1e-5) & (grid.x_coords <= x_hi + 1e-5)
    min_z = float(np.min(z_cl[:, mach_cols])) if np.any(mach_cols) else stock_r
    max_stock = float(np.max(virtual_stock[:, mach_cols])) if np.any(mach_cols) else stock_r

    if max_stock <= min_z + 0.01:
        return moves, 0

    stepdown = max(0.02, float(op.stepdown))
    n_levels = max(1, int(math.ceil((max_stock - min_z) / stepdown)))
    levels = [max(min_z, max_stock - (k + 1) * stepdown) for k in range(n_levels)]
    if levels[-1] > min_z + 1e-4:
        levels.append(min_z)

    stepover = max(0.05, float(op.stepover))
    n_x_rings = max(2, int(math.ceil((x_hi - x_lo) / stepover)) + 1)
    ring_xs = np.linspace(x_lo, x_hi, n_x_rings, dtype=np.float32)

    # Angular sampling around 360° (~1.5° to 3° per sample)
    n_a = max(72, min(360, int(round(grid.circumference / max(grid.ds * 2.0, 0.35)))))
    a_dir = -1.0 if op.cut_direction == "reverse" else 1.0
    a_base = np.linspace(0.0, 360.0 * a_dir, n_a + 1, dtype=np.float32)

    cur_state: List[Optional[float]] = [None, None, None]
    work_stock = virtual_stock.copy()

    for lvl_idx, z_level in enumerate(levels):
        _check_cancel(cancel_event)
        _emit_progress(
            progress_cb,
            15.0 + 65.0 * (lvl_idx / max(1, len(levels))),
            f"Roughing radial level {lvl_idx + 1}/{len(levels)} (R={z_level:.2f}mm)",
        )
        lvl_skim = min(retract_z, max(z_level + stepdown, stock_r) + skim_c)

        for r_idx, rx in enumerate(ring_xs):
            xs_arr = np.full(a_base.shape, float(rx), dtype=np.float32)
            a_shift = float(r_idx * 360.0 * a_dir) if r_idx > 0 else 0.0
            as_arr = a_base + np.float32(a_shift)

            z_req = _sample_periodic_bilinear_1d(z_cl, xs_arr, as_arr, grid.x_min, grid.dx)
            s_cur = _sample_periodic_bilinear_1d(work_stock, xs_arr, as_arr, grid.x_min, grid.dx)

            z_cut = np.maximum(np.float32(z_level), z_req)
            # Skip empty air where remaining virtual stock is already <= z_level + 0.01
            active = (s_cur > (z_level + 0.01)) & (s_cur > (z_cut + 0.005))
            if not np.any(active):
                continue

            if np.all(active):
                _append_span_moves(moves, xs_arr, as_arr, z_cut, ROLE_CUT, retract_z, lvl_skim, cur_state)
            else:
                for sp_s, sp_e in _find_true_spans(active, pad_pts=1):
                    _append_span_moves(
                        moves,
                        xs_arr[sp_s:sp_e],
                        as_arr[sp_s:sp_e],
                        z_cut[sp_s:sp_e],
                        ROLE_CUT,
                        retract_z,
                        lvl_skim,
                        cur_state,
                    )

        # Monotonically lower working stock estimate for air-cut skipping on deeper levels
        np.minimum(work_stock, np.maximum(np.float32(z_level), z_cl), out=work_stock)

    if cur_state[0] is not None and (cur_state[1] or 0.0) < retract_z - 1e-4:
        moves.append(RotaryMove(x=cur_state[0], z=retract_z, a=cur_state[2] or 0.0, role=ROLE_RAPID))

    return moves, 0


def _generate_smart_pre_relief_spiral(
    op: RotaryOperationParams,
    grid: RotaryGrid,
    z_cl: np.ndarray,
    virtual_stock: np.ndarray,
    stock_setup: RotaryStockSetup,
    cur_state: List[Optional[float]],
    moves: List[RotaryMove],
) -> int:
    """
    Insert localized step-down pre-relief passes (`role = ROLE_PRE_RELIEF`) ONLY where
    `virtual_stock - z_cl > op.stepdown`. Returns the number of pre-relief depth levels emitted.
    """
    x_lo, x_hi = grid.machinable_x_min, grid.machinable_x_max
    mach_cols = (grid.x_coords >= x_lo - 1e-5) & (grid.x_coords <= x_hi + 1e-5)
    if not np.any(mach_cols):
        return 0

    excess = virtual_stock - z_cl
    max_excess = float(np.max(excess[:, mach_cols]))
    stepdown = max(0.02, float(op.stepdown))
    if max_excess <= stepdown + 0.01:
        return 0

    n_pre = min(24, max(1, int(math.ceil(max_excess / stepdown)) - 1))
    retract_z = grid.stock_radius + float(stock_setup.safe_z)
    skim_z = min(retract_z, grid.stock_radius + float(stock_setup.skim_clearance))

    # Sample along spiral/rings at 1.5x finishing stepover for fast localized pre-relief
    so_pre = max(0.10, float(op.stepover) * 1.5)
    n_rings = max(2, int(math.ceil((x_hi - x_lo) / so_pre)) + 1)
    ring_xs = np.linspace(x_lo, x_hi, n_rings, dtype=np.float32)
    n_a = max(72, min(240, int(round(grid.circumference / max(grid.ds * 2.0, 0.35)))))
    a_dir = -1.0 if op.cut_direction == "reverse" else 1.0
    a_base = np.linspace(0.0, 360.0 * a_dir, n_a + 1, dtype=np.float32)

    passes_emitted = 0
    for lvl in range(n_pre, 0, -1):
        threshold = float(lvl) * stepdown
        lvl_had_cut = False
        for rx in ring_xs:
            xs_arr = np.full(a_base.shape, float(rx), dtype=np.float32)
            z_req = _sample_periodic_bilinear_1d(z_cl, xs_arr, a_base, grid.x_min, grid.dx)
            s_cur = _sample_periodic_bilinear_1d(virtual_stock, xs_arr, a_base, grid.x_min, grid.dx)
            z_pre = z_req + np.float32(threshold)
            active = s_cur > (z_pre + 0.01)
            if not np.any(active):
                continue
            lvl_had_cut = True
            for sp_s, sp_e in _find_true_spans(active, pad_pts=1):
                _append_span_moves(
                    moves,
                    xs_arr[sp_s:sp_e],
                    a_base[sp_s:sp_e],
                    z_pre[sp_s:sp_e],
                    ROLE_PRE_RELIEF,
                    retract_z,
                    skim_z,
                    cur_state,
                )
        if lvl_had_cut:
            passes_emitted += 1

    return passes_emitted


def _generate_rotary_spiral(
    op: RotaryOperationParams,
    grid: RotaryGrid,
    z_cl: np.ndarray,
    virtual_stock: np.ndarray,
    stock_setup: RotaryStockSetup,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Any,
) -> Tuple[List[RotaryMove], int]:
    """
    Continuous helical A-axis finishing path: `A` advances smoothly while `X` advances
    by `op.stepover` per 360° revolution, with optional Smart Pre-Relief.
    """
    moves: List[RotaryMove] = []
    cur_state: List[Optional[float]] = [None, None, None]
    pre_passes = 0

    if op.smart_pre_relief:
        _emit_progress(progress_cb, 20.0, "Checking smart pre-relief passes")
        pre_passes = _generate_smart_pre_relief_spiral(
            op, grid, z_cl, virtual_stock, stock_setup, cur_state, moves
        )

    _check_cancel(cancel_event)
    _emit_progress(progress_cb, 45.0, "Generating continuous 4-axis spiral")

    x_lo, x_hi = grid.machinable_x_min, grid.machinable_x_max
    stepover = max(0.02, float(op.stepover))
    n_turns = max(1.0, (x_hi - x_lo) / stepover)
    pts_per_turn = max(72, min(360, int(round(grid.circumference / max(grid.ds * 1.5, 0.25)))))
    total_pts = max(pts_per_turn + 1, int(math.ceil(n_turns * pts_per_turn)) + 1)

    a_dir = -1.0 if op.cut_direction == "reverse" else 1.0
    t = np.linspace(0.0, 1.0, total_pts, dtype=np.float64)
    xs_arr = (x_lo + t * (x_hi - x_lo)).astype(np.float32)
    as_arr = (t * n_turns * 360.0 * a_dir).astype(np.float32)
    zs_arr = _sample_periodic_bilinear_1d(z_cl, xs_arr, as_arr, grid.x_min, grid.dx)

    retract_z = grid.stock_radius + float(stock_setup.safe_z)
    skim_z = min(retract_z, grid.stock_radius + float(stock_setup.skim_clearance))

    _append_span_moves(moves, xs_arr, as_arr, zs_arr, ROLE_CUT, retract_z, skim_z, cur_state)

    if cur_state[0] is not None and (cur_state[1] or 0.0) < retract_z - 1e-4:
        moves.append(RotaryMove(x=cur_state[0], z=retract_z, a=cur_state[2] or 0.0, role=ROLE_RAPID))

    return moves, pre_passes


def _generate_rotary_axial(
    op: RotaryOperationParams,
    grid: RotaryGrid,
    z_cl: np.ndarray,
    virtual_stock: np.ndarray,
    stock_setup: RotaryStockSetup,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Any,
) -> Tuple[List[RotaryMove], int]:
    """
    Lengthwise X passes stepping around A by `op.stepover` arc-length,
    bidirectional zig-zag for speed, with optional Smart Pre-Relief.
    """
    moves: List[RotaryMove] = []
    cur_state: List[Optional[float]] = [None, None, None]
    pre_passes = 0

    if op.smart_pre_relief:
        _emit_progress(progress_cb, 20.0, "Checking smart pre-relief passes")
        pre_passes = _generate_smart_pre_relief_spiral(
            op, grid, z_cl, virtual_stock, stock_setup, cur_state, moves
        )

    _check_cancel(cancel_event)
    _emit_progress(progress_cb, 45.0, "Generating bidirectional axial passes")

    x_lo, x_hi = grid.machinable_x_min, grid.machinable_x_max
    stepover = max(0.02, float(op.stepover))
    n_angles = max(12, int(math.ceil(grid.circumference / stepover)))
    a_dir = -1.0 if op.cut_direction == "reverse" else 1.0
    angles = np.linspace(0.0, 360.0 * a_dir, n_angles, endpoint=False, dtype=np.float32)

    n_x_pts = max(16, int(math.ceil((x_hi - x_lo) / max(grid.dx * 1.5, 0.2))) + 1)
    xs_fwd = np.linspace(x_lo, x_hi, n_x_pts, dtype=np.float32)
    xs_rev = xs_fwd[::-1].copy()

    retract_z = grid.stock_radius + float(stock_setup.safe_z)
    skim_z = min(retract_z, grid.stock_radius + float(stock_setup.skim_clearance))

    for idx, ang in enumerate(angles):
        if idx % 32 == 0:
            _check_cancel(cancel_event)
        xs_line = xs_fwd if (idx % 2 == 0) else xs_rev
        as_line = np.full(xs_line.shape, float(ang), dtype=np.float32)
        zs_line = _sample_periodic_bilinear_1d(z_cl, xs_line, as_line, grid.x_min, grid.dx)

        if idx == 0 or cur_state[0] is None:
            _append_span_moves(moves, xs_line, as_line, zs_line, ROLE_CUT, retract_z, skim_z, cur_state)
        else:
            # Step smoothly around A at the end of the axial pass without full retract
            moves.append(RotaryMove(x=float(xs_line[0]), z=float(zs_line[0]), a=float(ang), role=ROLE_CUT))
            cur_state[0] = float(xs_line[0])
            cur_state[1] = float(zs_line[0])
            cur_state[2] = float(ang)
            _append_span_moves(moves, xs_line, as_line, zs_line, ROLE_CUT, retract_z, skim_z, cur_state)

    if cur_state[0] is not None and (cur_state[1] or 0.0) < retract_z - 1e-4:
        moves.append(RotaryMove(x=cur_state[0], z=retract_z, a=cur_state[2] or 0.0, role=ROLE_RAPID))

    return moves, pre_passes


def _generate_rotary_rest_detail(
    op: RotaryOperationParams,
    grid: RotaryGrid,
    z_cl: np.ndarray,
    virtual_stock: np.ndarray,
    stock_setup: RotaryStockSetup,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Any,
) -> Tuple[List[RotaryMove], int]:
    """
    Rest-only detail machining: computes `virtual_stock - z_cl > op.rest_threshold`
    and machines ONLY rest regions (with Smart Pre-Relief if needed), skipping finished surfaces.
    """
    moves: List[RotaryMove] = []
    x_lo, x_hi = grid.machinable_x_min, grid.machinable_x_max
    mach_cols = (grid.x_coords >= x_lo - 1e-5) & (grid.x_coords <= x_hi + 1e-5)
    if not np.any(mach_cols):
        return moves, 0

    rest_thresh = max(0.002, float(op.rest_threshold))
    excess = virtual_stock - z_cl
    max_excess = float(np.max(excess[:, mach_cols]))
    if max_excess <= rest_thresh:
        return moves, 0

    stepover = max(0.02, float(op.stepover))
    stepdown = max(0.02, float(op.stepdown))
    n_angles = max(24, int(math.ceil(grid.circumference / stepover)))
    a_dir = -1.0 if op.cut_direction == "reverse" else 1.0
    angles = np.linspace(0.0, 360.0 * a_dir, n_angles, endpoint=False, dtype=np.float32)

    n_x_pts = max(24, int(math.ceil((x_hi - x_lo) / max(grid.dx, 0.12))) + 1)
    xs_fwd = np.linspace(x_lo, x_hi, n_x_pts, dtype=np.float32)
    xs_rev = xs_fwd[::-1].copy()

    retract_z = grid.stock_radius + float(stock_setup.safe_z)
    skim_z = min(retract_z, grid.stock_radius + float(stock_setup.skim_clearance))
    cur_state: List[Optional[float]] = [None, None, None]

    # Pre-compute depth offsets: optional smart pre-relief levels down to final rest cut (offset=0)
    pre_passes = 0
    depth_offsets: List[Tuple[float, int]] = []
    if op.smart_pre_relief and max_excess > stepdown + 0.01:
        n_pre = min(16, max(1, int(math.ceil(max_excess / stepdown)) - 1))
        for lvl in range(n_pre, 0, -1):
            depth_offsets.append((float(lvl) * stepdown, ROLE_PRE_RELIEF))
    depth_offsets.append((0.0, ROLE_CUT))

    for d_idx, (z_off, role_code) in enumerate(depth_offsets):
        _check_cancel(cancel_event)
        _emit_progress(
            progress_cb,
            20.0 + 60.0 * (d_idx / max(1, len(depth_offsets))),
            f"Rest detail pass {d_idx + 1}/{len(depth_offsets)}",
        )
        pass_had_cut = False
        for idx, ang in enumerate(angles):
            if idx % 48 == 0:
                _check_cancel(cancel_event)
            xs_line = xs_fwd if (idx % 2 == 0) else xs_rev
            as_line = np.full(xs_line.shape, float(ang), dtype=np.float32)

            z_req = _sample_periodic_bilinear_1d(z_cl, xs_line, as_line, grid.x_min, grid.dx)
            s_cur = _sample_periodic_bilinear_1d(virtual_stock, xs_line, as_line, grid.x_min, grid.dx)
            z_target = z_req + np.float32(z_off)

            if role_code == ROLE_PRE_RELIEF:
                active = s_cur > (z_target + 0.01)
            else:
                active = (s_cur - z_req) > rest_thresh

            if not np.any(active):
                continue

            pass_had_cut = True
            for sp_s, sp_e in _find_true_spans(active, pad_pts=1):
                _append_span_moves(
                    moves,
                    xs_line[sp_s:sp_e],
                    as_line[sp_s:sp_e],
                    z_target[sp_s:sp_e],
                    role_code,
                    retract_z,
                    skim_z,
                    cur_state,
                )
        if pass_had_cut and role_code == ROLE_PRE_RELIEF:
            pre_passes += 1

    if cur_state[0] is not None and (cur_state[1] or 0.0) < retract_z - 1e-4:
        moves.append(RotaryMove(x=cur_state[0], z=retract_z, a=cur_state[2] or 0.0, role=ROLE_RAPID))

    return moves, pre_passes


def _compute_move_stats(
    moves: List[RotaryMove],
    op: RotaryOperationParams,
    tool: ToolDefinition,
    pre_relief_passes: int,
    volume_removed_mm3: float,
    backend_label: str,
) -> RotaryOperationStats:
    cut_dist = 0.0
    rapid_dist = 0.0
    plunge_dist = 0.0
    est_sec = 0.0

    feed_xy = max(10.0, float(op.feed_xy))
    feed_z = max(10.0, float(op.feed_z))
    rapid_rate = 2500.0

    for k in range(1, len(moves)):
        m0 = moves[k - 1]
        m1 = moves[k]
        dx = m1.x - m0.x
        dz = m1.z - m0.z
        da_rad = math.radians(m1.a - m0.a)
        r_mid = max(1.0, 0.5 * (m0.z + m1.z))
        arc = r_mid * da_rad
        dist = math.sqrt(dx * dx + arc * arc + dz * dz)

        if m1.role == ROLE_RAPID:
            rapid_dist += dist
            est_sec += (dist / rapid_rate) * 60.0 * 1.15
        elif m1.role == ROLE_PLUNGE:
            plunge_dist += dist
            est_sec += (dist / feed_z) * 60.0 * 1.15
        else:
            cut_dist += dist
            est_sec += (dist / feed_xy) * 60.0 * 1.15

    return RotaryOperationStats(
        operation_id=op.id,
        operation_name=op.name,
        tool_name=tool.name,
        strategy=op.strategy.value,
        move_count=len(moves),
        cut_distance_mm=round(cut_dist, 2),
        rapid_distance_mm=round(rapid_dist, 2),
        plunge_distance_mm=round(plunge_dist, 2),
        estimated_time_sec=round(est_sec, 1),
        pre_relief_passes=int(pre_relief_passes),
        volume_removed_mm3=round(max(0.0, volume_removed_mm3), 2),
        backend=backend_label,
    )


def plan_rotary_operation(
    op: RotaryOperationParams,
    tool: ToolDefinition,
    grid: RotaryGrid,
    virtual_stock: np.ndarray,
    stock_setup: RotaryStockSetup,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Any = None,
) -> RotaryOperationResult:
    """
    Plan a single 4th-axis rotary CAM operation using CoinCAM's Rust/GPU morphological
    and stock-stamping kernels with periodic `theta` wrapping for seamless 0°/360° cuts.
    Updates and returns `stock_after` (a new array; does not silently corrupt caller's input
    if caller keeps snapshots — caller should pass `res.stock_after` to the next op).
    """
    _check_cancel(cancel_event)
    _emit_progress(progress_cb, 5.0, f"Building tool kernel for {tool.name}")

    stock_r = grid.stock_radius
    min_core = min(float(stock_setup.min_core_radius), max(0.5, stock_r - 0.5))
    max_depth = max(1.0, stock_r - min_core + 1.0)

    cl_kernel = build_tool_kernel(
        tool,
        grid.dx,
        radial_allowance=float(op.stock_to_leave),
        max_active_depth=max_depth,
        continuous_safety_pad=True,
    )
    phys_kernel = build_tool_kernel(
        tool,
        grid.dx,
        radial_allowance=0.0,
        max_active_depth=max_depth,
        continuous_safety_pad=False,
    )

    _emit_progress(progress_cb, 12.0, "Computing periodic cutter-location surface (Rust/GPU)")
    z_cl_raw = compute_rotary_contact_z(grid.radii, cl_kernel, grid.ds)
    z_cl = np.clip(
        z_cl_raw + np.float32(op.stock_to_leave),
        np.float32(min_core),
        np.float32(stock_r),
    ).astype(np.float32, copy=False)
    achievable = compute_rotary_achievable_surface(z_cl, phys_kernel, grid.ds)

    stock_before = np.ascontiguousarray(virtual_stock, dtype=np.float32)

    if op.strategy == RotaryStrategyType.ROTARY_ROUGHING:
        moves, pre_passes = _generate_rotary_roughing(
            op, grid, z_cl, stock_before, stock_setup, progress_cb, cancel_event
        )
    elif op.strategy == RotaryStrategyType.ROTARY_SPIRAL:
        moves, pre_passes = _generate_rotary_spiral(
            op, grid, z_cl, stock_before, stock_setup, progress_cb, cancel_event
        )
    elif op.strategy == RotaryStrategyType.ROTARY_AXIAL:
        moves, pre_passes = _generate_rotary_axial(
            op, grid, z_cl, stock_before, stock_setup, progress_cb, cancel_event
        )
    elif op.strategy == RotaryStrategyType.ROTARY_REST_DETAIL:
        moves, pre_passes = _generate_rotary_rest_detail(
            op, grid, z_cl, stock_before, stock_setup, progress_cb, cancel_event
        )
    else:
        raise ValueError(f"Unsupported rotary strategy: {op.strategy}")

    _check_cancel(cancel_event)
    _emit_progress(progress_cb, 85.0, "Stamping rotary toolpath into virtual stock (Rust/GPU)")

    stock_after = stock_before.copy()
    if moves:
        stamp_rotary_moves_into_stock(stock_after, moves, grid, tool, radial_allowance=0.0)
        np.clip(stock_after, np.float32(min_core), np.float32(stock_r), out=stock_after)

    # Cylindrical shell volume removed: sum(0.5 * (r_before^2 - r_after^2) * dtheta_rad * dx)
    dtheta_rad = 2.0 * math.pi / float(max(1, grid.n_theta))
    r_before_sq = stock_before.astype(np.float64) ** 2
    r_after_sq = stock_after.astype(np.float64) ** 2
    vol_mm3 = float(np.sum(np.maximum(0.0, r_before_sq - r_after_sq)) * 0.5 * dtheta_rad * grid.dx)

    rest_delta = np.maximum(np.float32(0.0), stock_after - grid.radii).astype(np.float32, copy=False)

    binfo = get_backend_info()
    if binfo.get("rust") and binfo.get("gpu_available"):
        backend_label = f"Rust/GPU ({binfo.get('gpu_backend') or 'wgpu'})"
    elif binfo.get("rust"):
        backend_label = "Rust CPU"
    else:
        backend_label = "Numba CPU"

    stats = _compute_move_stats(moves, op, tool, pre_passes, vol_mm3, backend_label)
    _emit_progress(progress_cb, 100.0, f"Completed {op.name}")

    return RotaryOperationResult(
        op_id=op.id,
        moves=moves,
        stats=stats,
        stock_after=stock_after,
        rest_delta=rest_delta,
        z_cl=z_cl,
        achievable_surface=achievable,
    )


def pack_rotary_moves_soa(moves: List[RotaryMove]) -> Dict[str, Any]:
    """
    Pack a list of `RotaryMove`s into compact base64 Structure-of-Arrays (SoA) buffers:
      - `x_b64`, `z_b64`, `a_b64`: little-endian float32
      - `role_b64`: uint8 (0=rapid, 1=plunge, 2=cut, 3=pre_relief)
    """
    n = len(moves)
    if n == 0:
        return {
            "count": 0,
            "x_b64": "",
            "z_b64": "",
            "a_b64": "",
            "role_b64": "",
        }

    xs = np.fromiter((m.x for m in moves), dtype="<f4", count=n)
    zs = np.fromiter((m.z for m in moves), dtype="<f4", count=n)
    as_ = np.fromiter((m.a for m in moves), dtype="<f4", count=n)
    roles = np.fromiter((m.role for m in moves), dtype=np.uint8, count=n)

    return {
        "count": int(n),
        "x_b64": base64.b64encode(xs.tobytes()).decode("ascii"),
        "z_b64": base64.b64encode(zs.tobytes()).decode("ascii"),
        "a_b64": base64.b64encode(as_.tobytes()).decode("ascii"),
        "role_b64": base64.b64encode(roles.tobytes()).decode("ascii"),
    }
