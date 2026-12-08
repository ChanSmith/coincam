from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Literal, Optional, Tuple

import numba
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

from .geometry import CoinGrid
from .kernels import (
    ToolKernel,
    _van_herk_box_max_2d,
    bilinear_sample,
    build_tool_kernel,
    compute_surface_contact_z,
    compute_tool_achievable_surface,
    eval_mesh_drop_cutter_points,
    evaluate_tool_profile_r,
    evaluate_tool_profile_scalar,
    extract_tool_profile_params,
    max_stock_removal_for_segments,
    max_z_along_link,
    prune_and_stamp_chains_batch,
    stamp_toolpath_into_stock,
)
from .models import (
    BlankSetup,
    DefaultRadialDirection,
    OperationParams,
    RadialDirection,
    SideReliefSetup,
    StrategyType,
    ToolDefinition,
    ToolType,
    resolve_cut_direction,
    resolve_radial_direction,
)


MoveKind = Literal["rapid", "plunge", "cut", "skim"]
ChainRole = Literal["face", "rough_layer", "pre_relief", "finish", "rest_detail", "chamfer", "overload"]
_logger = logging.getLogger("coincam.toolpath")

MOVE_KIND_RAPID = 0
MOVE_KIND_PLUNGE = 1
MOVE_KIND_CUT = 2
MOVE_KIND_SKIM = 3
_MOVE_KIND_TO_CODE: Dict[str, int] = {"rapid": 0, "plunge": 1, "cut": 2, "skim": 3}
_CODE_TO_MOVE_KIND: Tuple[MoveKind, ...] = ("rapid", "plunge", "cut", "skim")

CHAIN_ROLE_FACE = 0
CHAIN_ROLE_ROUGH_LAYER = 1
CHAIN_ROLE_PRE_RELIEF = 2
CHAIN_ROLE_FINISH = 3
CHAIN_ROLE_REST_DETAIL = 4
CHAIN_ROLE_CHAMFER = 5
CHAIN_ROLE_OVERLOAD = 6
_CHAIN_ROLE_TO_CODE: Dict[str, int] = {
    "face": 0,
    "rough_layer": 1,
    "pre_relief": 2,
    "finish": 3,
    "rest_detail": 4,
    "chamfer": 5,
    "overload": 6,
}
_CODE_TO_CHAIN_ROLE: Tuple[ChainRole, ...] = (
    "face",
    "rough_layer",
    "pre_relief",
    "finish",
    "rest_detail",
    "chamfer",
    "overload",
)


@dataclass
class CutChain:
    role: ChainRole
    points: np.ndarray  # (N, 3) float32 [x, y, z]
    reversible: bool = True
    decimate: bool = True
    priority: int = 0
    pass_group: int = 0
    exempt_stock_prune: bool = False
    feed_override: Optional[float] = None


@dataclass
class AnalyticalRimSpec:
    r_inner: float
    z_rim_cl: float
    r_cut: float
    has_outer_clamp: bool
    z_clamp_cl: float
    tool: ToolDefinition
    radial_allowance: float


@dataclass
class ToolpathMove:
    kind: MoveKind
    x: float
    y: float
    z: float
    role: ChainRole = "finish"
    feed: Optional[float] = None


@dataclass
class OperationStats:
    operation_id: str
    operation_name: str
    tool_name: str
    strategy: str
    cut_distance_mm: float
    rapid_distance_mm: float
    plunge_distance_mm: float
    estimated_time_sec: float
    pre_relief_passes: int
    pre_relief_cut_mm: float
    main_cut_mm: float
    air_cut_saved_pct: float
    volume_removed_mm3: float
    remaining_uncut_area_pct: float
    overload_segments: int = 0
    max_engaged_mm: float = 0.0
    overload_pct: float = 0.0


def _materialize_moves_from_soa(
    move_xyz: np.ndarray,
    move_kind: np.ndarray,
    move_role: np.ndarray,
    move_feed: Optional[np.ndarray] = None,
) -> List[ToolpathMove]:
    n = int(move_xyz.shape[0])
    if n == 0:
        return []
    kinds = _CODE_TO_MOVE_KIND
    roles = _CODE_TO_CHAIN_ROLE
    xs = move_xyz[:, 0].tolist()
    ys = move_xyz[:, 1].tolist()
    zs = move_xyz[:, 2].tolist()
    kc = move_kind.tolist()
    rc = move_role.tolist()
    if move_feed is not None and move_feed.shape[0] == n:
        fs = move_feed.tolist()
        return [
            ToolpathMove(
                kinds[kc[i]],
                xs[i],
                ys[i],
                zs[i],
                roles[rc[i]],
                float(fs[i]) if fs[i] > 0.0 else None,
            )
            for i in range(n)
        ]
    return [
        ToolpathMove(kinds[kc[i]], xs[i], ys[i], zs[i], roles[rc[i]])
        for i in range(n)
    ]


@numba.njit(cache=True)
def _extract_cut_plunge_segments_numba(xyz: np.ndarray, kind: np.ndarray) -> np.ndarray:
    n = xyz.shape[0]
    cnt = 0
    for k in range(1, n):
        kd = kind[k]
        if kd == 2 or kd == 1:
            cnt += 1
    out = np.empty((cnt, 6), dtype=np.float32)
    idx = 0
    for k in range(1, n):
        kd = kind[k]
        if kd == 2 or kd == 1:
            out[idx, 0] = xyz[k - 1, 0]
            out[idx, 1] = xyz[k - 1, 1]
            out[idx, 2] = xyz[k - 1, 2]
            out[idx, 3] = xyz[k, 0]
            out[idx, 4] = xyz[k, 1]
            out[idx, 5] = xyz[k, 2]
            idx += 1
    return out


def extract_cut_plunge_segments_soa(move_xyz: np.ndarray, move_kind: np.ndarray) -> np.ndarray:
    if move_xyz.shape[0] < 2:
        return np.zeros((0, 6), dtype=np.float32)
    xyz_c = move_xyz if (move_xyz.dtype == np.float32 and move_xyz.flags.c_contiguous) else np.ascontiguousarray(move_xyz, dtype=np.float32)
    kind_c = move_kind if (move_kind.dtype == np.uint8 and move_kind.flags.c_contiguous) else np.ascontiguousarray(move_kind, dtype=np.uint8)
    return _extract_cut_plunge_segments_numba(xyz_c, kind_c)


@numba.njit(cache=True)
def _compute_move_stats_numba(
    xyz: np.ndarray,
    kind: np.ndarray,
    role: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    n = xyz.shape[0]
    cut_dist = 0.0
    pre_cut_dist = 0.0
    main_cut_dist = 0.0
    plunge_dist = 0.0
    rapid_dist = 0.0
    for k in range(1, n):
        dx = float(xyz[k, 0]) - float(xyz[k - 1, 0])
        dy = float(xyz[k, 1]) - float(xyz[k - 1, 1])
        dz = float(xyz[k, 2]) - float(xyz[k - 1, 2])
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        kd = kind[k]
        if kd == 2:  # cut
            cut_dist += d
            if role[k] == 2:  # pre_relief
                pre_cut_dist += d
            else:
                main_cut_dist += d
        elif kd == 1:  # plunge
            plunge_dist += d
        else:
            rapid_dist += d
    return cut_dist, pre_cut_dist, main_cut_dist, plunge_dist, rapid_dist


@numba.njit(cache=True)
def _pack_moves_soa_numba(
    xyz: np.ndarray,
    kind: np.ndarray,
    role: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = xyz.shape[0]
    n_cut = 0
    n_pre = 0
    n_rapid = 0
    for k in range(1, n):
        if kind[k] == 2:
            if role[k] == 2:
                n_pre += 1
            else:
                n_cut += 1
        else:
            n_rapid += 1

    cut_arr = np.empty((n_cut, 6), dtype=np.float32)
    pre_arr = np.empty((n_pre, 6), dtype=np.float32)
    rapid_arr = np.empty((n_rapid, 6), dtype=np.float32)

    ic = 0
    ip = 0
    ir = 0
    for k in range(1, n):
        x0 = xyz[k - 1, 0]
        y0 = xyz[k - 1, 1]
        z0 = xyz[k - 1, 2]
        x1 = xyz[k, 0]
        y1 = xyz[k, 1]
        z1 = xyz[k, 2]
        if kind[k] == 2:
            if role[k] == 2:
                pre_arr[ip, 0] = x0
                pre_arr[ip, 1] = y0
                pre_arr[ip, 2] = z0
                pre_arr[ip, 3] = x1
                pre_arr[ip, 4] = y1
                pre_arr[ip, 5] = z1
                ip += 1
            else:
                cut_arr[ic, 0] = x0
                cut_arr[ic, 1] = y0
                cut_arr[ic, 2] = z0
                cut_arr[ic, 3] = x1
                cut_arr[ic, 4] = y1
                cut_arr[ic, 5] = z1
                ic += 1
        else:
            rapid_arr[ir, 0] = x0
            rapid_arr[ir, 1] = y0
            rapid_arr[ir, 2] = z0
            rapid_arr[ir, 3] = x1
            rapid_arr[ir, 4] = y1
            rapid_arr[ir, 5] = z1
            ir += 1
    return cut_arr, pre_arr, rapid_arr


@numba.njit(cache=True)
def _pack_moves_soa_with_overload_numba(
    xyz: np.ndarray,
    kind: np.ndarray,
    role: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = xyz.shape[0]
    n_cut = 0
    n_pre = 0
    n_rapid = 0
    n_ov = 0
    for k in range(1, n):
        if kind[k] == 2:
            if role[k] == 2:
                n_pre += 1
            elif role[k] == 6:
                n_ov += 1
            else:
                n_cut += 1
        else:
            n_rapid += 1

    cut_arr = np.empty((n_cut, 6), dtype=np.float32)
    pre_arr = np.empty((n_pre, 6), dtype=np.float32)
    rapid_arr = np.empty((n_rapid, 6), dtype=np.float32)
    ov_arr = np.empty((n_ov, 6), dtype=np.float32)

    ic = 0
    ip = 0
    ir = 0
    io = 0
    for k in range(1, n):
        x0 = xyz[k - 1, 0]
        y0 = xyz[k - 1, 1]
        z0 = xyz[k - 1, 2]
        x1 = xyz[k, 0]
        y1 = xyz[k, 1]
        z1 = xyz[k, 2]
        if kind[k] == 2:
            if role[k] == 2:
                pre_arr[ip, 0] = x0
                pre_arr[ip, 1] = y0
                pre_arr[ip, 2] = z0
                pre_arr[ip, 3] = x1
                pre_arr[ip, 4] = y1
                pre_arr[ip, 5] = z1
                ip += 1
            elif role[k] == 6:
                ov_arr[io, 0] = x0
                ov_arr[io, 1] = y0
                ov_arr[io, 2] = z0
                ov_arr[io, 3] = x1
                ov_arr[io, 4] = y1
                ov_arr[io, 5] = z1
                io += 1
            else:
                cut_arr[ic, 0] = x0
                cut_arr[ic, 1] = y0
                cut_arr[ic, 2] = z0
                cut_arr[ic, 3] = x1
                cut_arr[ic, 4] = y1
                cut_arr[ic, 5] = z1
                ic += 1
        else:
            rapid_arr[ir, 0] = x0
            rapid_arr[ir, 1] = y0
            rapid_arr[ir, 2] = z0
            rapid_arr[ir, 3] = x1
            rapid_arr[ir, 4] = y1
            rapid_arr[ir, 5] = z1
            ir += 1
    return cut_arr, pre_arr, rapid_arr, ov_arr


def pack_moves_soa_for_client(
    move_xyz: np.ndarray,
    move_kind: np.ndarray,
    move_role: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if move_xyz.shape[0] < 2:
        empty = np.zeros((0, 6), dtype=np.float32)
        return empty, empty, empty
    xyz_c = move_xyz if (move_xyz.dtype == np.float32 and move_xyz.flags.c_contiguous) else np.ascontiguousarray(move_xyz, dtype=np.float32)
    kind_c = move_kind if (move_kind.dtype == np.uint8 and move_kind.flags.c_contiguous) else np.ascontiguousarray(move_kind, dtype=np.uint8)
    role_c = move_role if (move_role.dtype == np.uint8 and move_role.flags.c_contiguous) else np.ascontiguousarray(move_role, dtype=np.uint8)
    return _pack_moves_soa_numba(xyz_c, kind_c, role_c)


def pack_moves_soa_with_overload(
    move_xyz: np.ndarray,
    move_kind: np.ndarray,
    move_role: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if move_xyz.shape[0] < 2:
        empty = np.zeros((0, 6), dtype=np.float32)
        return empty, empty, empty, empty
    xyz_c = move_xyz if (move_xyz.dtype == np.float32 and move_xyz.flags.c_contiguous) else np.ascontiguousarray(move_xyz, dtype=np.float32)
    kind_c = move_kind if (move_kind.dtype == np.uint8 and move_kind.flags.c_contiguous) else np.ascontiguousarray(move_kind, dtype=np.uint8)
    role_c = move_role if (move_role.dtype == np.uint8 and move_role.flags.c_contiguous) else np.ascontiguousarray(move_role, dtype=np.uint8)
    return _pack_moves_soa_with_overload_numba(xyz_c, kind_c, role_c)


@dataclass
class OperationResult:
    op_id: str
    moves: List[ToolpathMove]
    chains: List[CutChain]
    stats: OperationStats
    stock_after: np.ndarray        # (H, W) float32 stock heightmap after this operation
    rest_thickness: np.ndarray     # (H, W) float32 max(0, stock_after - target_z)
    move_xyz: Optional[np.ndarray] = None   # Optional (N, 3) float32 SoA coordinates
    move_kind: Optional[np.ndarray] = None  # Optional (N,) uint8 SoA move kind codes
    move_role: Optional[np.ndarray] = None  # Optional (N,) uint8 SoA chain role codes
    move_feed: Optional[np.ndarray] = None  # Optional (N,) float32 SoA per-move feed override (<=0 = default)
    opt_plan: Optional[Any] = None          # Optional OptimizablePlan for background TSP path optimization

    def __post_init__(self) -> None:
        if self.__dict__.get("moves") is not None and self.move_xyz is not None:
            object.__setattr__(self, "move_xyz", None)
            object.__setattr__(self, "move_kind", None)
            object.__setattr__(self, "move_role", None)
            object.__setattr__(self, "move_feed", None)

    def __getattribute__(self, name: str) -> Any:
        if name == "moves":
            val = object.__getattribute__(self, "moves")
            if val is None:
                m_xyz = object.__getattribute__(self, "move_xyz")
                m_kind = object.__getattribute__(self, "move_kind")
                m_role = object.__getattribute__(self, "move_role")
                m_feed = object.__getattribute__(self, "move_feed")
                if m_xyz is not None and m_kind is not None and m_role is not None:
                    val = _materialize_moves_from_soa(m_xyz, m_kind, m_role, m_feed)
                else:
                    val = []
                object.__setattr__(self, "moves", val)
            return val
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "moves" and value is not None and "move_xyz" in self.__dict__:
            object.__setattr__(self, "move_xyz", None)
            object.__setattr__(self, "move_kind", None)
            object.__setattr__(self, "move_role", None)
            object.__setattr__(self, "move_feed", None)
        object.__setattr__(self, name, value)


@numba.njit(cache=True)
def _sample_grid_bilinear_vec_numba(
    grid_z: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
) -> np.ndarray:
    n = xs.shape[0]
    out = np.empty(n, dtype=np.float32)
    for k in range(n):
        out[k] = np.float32(bilinear_sample(grid_z, float(xs[k]), float(ys[k]), x0, y0, dx))
    return out


def _sample_grid_bilinear_vec(
    grid_z: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
) -> np.ndarray:
    xs_f = xs if (isinstance(xs, np.ndarray) and xs.dtype == np.float32 and xs.flags.c_contiguous) else np.ascontiguousarray(xs, dtype=np.float32)
    ys_f = ys if (isinstance(ys, np.ndarray) and ys.dtype == np.float32 and ys.flags.c_contiguous) else np.ascontiguousarray(ys, dtype=np.float32)
    gz = grid_z if (grid_z.dtype == np.float32 and grid_z.flags.c_contiguous) else np.ascontiguousarray(grid_z, dtype=np.float32)
    return _sample_grid_bilinear_vec_numba(gz, xs_f, ys_f, float(x0), float(y0), float(dx))


def _extract_true_runs(
    mask: np.ndarray,
    min_pts: int = 2,
    close_gap_pts: int = 0,
) -> List[Tuple[int, int]]:
    """
    Return inclusive `(start_idx, end_idx)` index pairs for contiguous `True` runs
    in a 1D boolean array, strictly enforcing `(end_idx - start_idx + 1) >= min_pts`.
    When `close_gap_pts > 0`, bridges tiny `<= close_gap_pts` quantization gaps between
    qualifying multi-sample runs.
    """
    if mask.size == 0 or not np.any(mask):
        return []
    req_pts = max(1, int(min_pts))
    padded = np.empty(mask.size + 2, dtype=np.bool_)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = mask
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1) - 1
    if starts.size == 0:
        return []

    raw_runs: List[Tuple[int, int]] = []
    for s, e in zip(starts, ends):
        si, ei = int(s), int(e)
        if close_gap_pts > 0:
            # Keep runs >= 2 before gap-closing so 1-sample flicker between valid segments merges cleanly,
            # while isolated 1-pixel noise specks are ignored.
            if (ei - si + 1) >= min(2, req_pts):
                raw_runs.append((si, ei))
        else:
            if (ei - si + 1) >= req_pts:
                raw_runs.append((si, ei))

    if close_gap_pts <= 0 or not raw_runs:
        return raw_runs

    merged: List[Tuple[int, int]] = [raw_runs[0]]
    for s, e in raw_runs[1:]:
        ps, pe = merged[-1]
        if (s - pe - 1) <= int(close_gap_pts):
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    return [(s, e) for s, e in merged if (e - s + 1) >= req_pts]


@numba.njit(inline="always", cache=True)
def _eval_analytical_rim_cl_scalar_numba(
    rv: float,
    r_inner: float,
    z_rim_cl: float,
    r_cut: float,
    has_outer_clamp: bool,
    z_clamp_cl: float,
    t_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    a_xy: float,
) -> float:
    best = -1e9
    r_shank_inf = r_shank + a_xy - 1e-6
    if has_outer_clamp:
        d_min = (r_inner - rv) if (r_inner > rv) else 0.0
    else:
        d_in = (r_inner - rv) if (r_inner > rv) else 0.0
        d_out = (rv - r_cut) if (rv > r_cut) else 0.0
        d_min = d_in if (d_in > d_out) else d_out
    if d_min < r_shank_inf:
        d_core = (d_min - a_xy) if (d_min > a_xy) else 0.0
        tz = evaluate_tool_profile_scalar(d_core, t_code, r_shank, r_tip, half_ang_rad, 0.0)
        best = z_rim_cl - tz
    if has_outer_clamp:
        d_c = (r_cut - rv) if (r_cut > rv) else 0.0
        if d_c < r_shank_inf:
            dc_core = (d_c - a_xy) if (d_c > a_xy) else 0.0
            tz_c = evaluate_tool_profile_scalar(dc_core, t_code, r_shank, r_tip, half_ang_rad, 0.0)
            zc = z_clamp_cl - tz_c
            if zc > best:
                best = zc
    return best


@numba.njit(cache=True)
def _eval_analytical_rim_cl_flat_numba(
    r_flat: np.ndarray,
    r_inner: float,
    z_rim_cl: float,
    r_cut: float,
    has_outer_clamp: bool,
    z_clamp_cl: float,
    t_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    a_xy: float,
) -> np.ndarray:
    n = r_flat.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        out[i] = np.float32(
            _eval_analytical_rim_cl_scalar_numba(
                float(r_flat[i]),
                r_inner,
                z_rim_cl,
                r_cut,
                has_outer_clamp,
                z_clamp_cl,
                t_code,
                r_shank,
                r_tip,
                half_ang_rad,
                a_xy,
            )
        )
    return out


def evaluate_analytical_rim_cl(r: np.ndarray, spec: AnalyticalRimSpec) -> np.ndarray:
    """
    Exact continuous cutter-location height Z_CL(r) protecting the sharp circular
    coin rim corner at (r_inner, z_rim_cl) and optional outer clamp wall (r_cut, z_clamp_cl),
    with zero square-pixel corner artifacts or grid interpolation slopes.
    """
    r_f = np.asarray(r, dtype=np.float32)
    orig_shape = r_f.shape
    r_flat = np.ascontiguousarray(r_f.ravel(), dtype=np.float32)
    t_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(spec.tool, spec.radial_allowance)
    out_flat = _eval_analytical_rim_cl_flat_numba(
        r_flat,
        float(spec.r_inner),
        float(spec.z_rim_cl),
        float(spec.r_cut),
        bool(spec.has_outer_clamp),
        float(spec.z_clamp_cl),
        t_code,
        r_shank,
        r_tip,
        half_ang_rad,
        a_xy,
    )
    return out_flat.reshape(orig_shape)


def _make_strided_grid(grid: CoinGrid, s: int) -> CoinGrid:
    if s <= 1:
        return grid
    return CoinGrid(
        diameter=float(grid.diameter),
        thickness=float(grid.thickness),
        rim_margin=float(grid.rim_margin),
        dx=float(grid.dx) * s,
        xs=np.ascontiguousarray(grid.xs[::s]),
        ys=np.ascontiguousarray(grid.ys[::s]),
        radius_map=np.ascontiguousarray(grid.radius_map[::s, ::s]),
        blank_mask=np.ascontiguousarray(grid.blank_mask[::s, ::s]),
        cut_mask=np.ascontiguousarray(grid.cut_mask[::s, ::s]),
    )


@numba.njit(parallel=True, cache=True)
def _clean_isolated_steep_flecks_numba(
    raw_mask: np.ndarray,
    steep_band: np.ndarray,
) -> np.ndarray:
    """Remove isolated 1-pixel staircase flecks inside `steep_band` while keeping >=2-neighbor clusters."""
    ny, nx = raw_mask.shape
    out = raw_mask.copy()
    for i in numba.prange(1, ny - 1):
        for j in range(1, nx - 1):
            if raw_mask[i, j] and steep_band[i, j]:
                cnt = (
                    int(raw_mask[i - 1, j - 1])
                    + int(raw_mask[i - 1, j])
                    + int(raw_mask[i - 1, j + 1])
                    + int(raw_mask[i, j - 1])
                    + int(raw_mask[i, j + 1])
                    + int(raw_mask[i + 1, j - 1])
                    + int(raw_mask[i + 1, j])
                    + int(raw_mask[i + 1, j + 1])
                )
                if cnt < 2:
                    out[i, j] = False
    return out


def _compute_rim_contact_radius(
    r_inner: float,
    h_step: float,
    tool: ToolDefinition,
    radial_allowance: float,
) -> float:
    """
    Compute exact continuous tool-center radius where the tool cuts at depth `h_step`
    below the rim top while remaining tangent to (and never gouging) `r = r_inner - radial_allowance`.
    """
    r_shank = 0.5 * float(tool.diameter)
    a_xy = float(radial_allowance)
    h = max(0.0, float(h_step))

    if tool.tool_type == ToolType.FLAT:
        u_contact = r_shank
    elif tool.tool_type == ToolType.BALL:
        rad = max(r_shank, 1e-5)
        if h >= rad:
            u_contact = rad
        else:
            u_contact = math.sqrt(max(0.0, 2.0 * rad * h - h * h))
    elif tool.tool_type == ToolType.V_ENGRAVE:
        r_tip = min(0.5 * float(tool.tip_diameter), r_shank)
        half_ang = math.radians(max(0.5, 0.5 * float(tool.included_angle_deg)))
        slope = 1.0 / math.tan(half_ang)
        u_contact = min(r_shank, r_tip + h / slope)
    elif tool.tool_type == ToolType.TAPERED_BALL:
        r_ball = min(max(0.5 * float(tool.tip_diameter), 0.01), r_shank)
        half_ang = math.radians(max(0.5, 0.5 * float(tool.included_angle_deg)))
        r_trans = r_ball * math.cos(half_ang)
        z_trans = r_ball * (1.0 - math.sin(half_ang))
        slope = 1.0 / math.tan(half_ang)
        if h <= z_trans:
            u_contact = math.sqrt(max(0.0, 2.0 * r_ball * h - h * h))
        else:
            u_contact = min(r_shank, r_trans + (h - z_trans) / slope)
    else:
        u_contact = r_shank

    return max(0.0, float(r_inner) - a_xy - u_contact - 2e-4)


@numba.njit(parallel=True, cache=True)
def _build_smooth_interior_numba(
    target_z: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    radius_map: np.ndarray,
    cut_mask: np.ndarray,
    r_thresh: float,
    r_src: float,
    x0: float,
    y0: float,
    dx: float,
) -> np.ndarray:
    ny, nx = target_z.shape
    out = np.empty((ny, nx), dtype=np.float32)
    for i in numba.prange(ny):
        y = float(ys[i])
        for j in range(nx):
            r = float(radius_map[i, j])
            if r >= r_thresh or (not cut_mask[i, j]):
                r_eff = r if r > 1e-6 else 1e-6
                sc = r_src / r_eff
                out[i, j] = np.float32(bilinear_sample(target_z, float(xs[j]) * sc, y * sc, x0, y0, dx))
            else:
                out[i, j] = target_z[i, j]
    return out


def _build_smooth_interior_target_z(
    target_z: np.ndarray,
    grid: CoinGrid,
    r_inner: float,
) -> np.ndarray:
    """
    Build an interior target heightfield without pixel-stair-stepped rim or outer
    blank walls by extending the interior surface just inside `r_inner` smoothly outward
    along radial rays across `r >= r_inner`.
    """
    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    if r_inner <= 2.0 * dx:
        return target_z.copy()

    return _build_smooth_interior_numba(
        target_z,
        grid.xs,
        grid.ys,
        grid.radius_map,
        grid.cut_mask,
        float(r_inner - 0.25 * dx),
        max(0.0, float(r_inner - 1.5 * dx)),
        x0,
        y0,
        dx,
    )


# ---------------------------------------------------------------------------
# Smooth Sub-Pixel Marching-Squares Iso-Contour & Cliff-Fillet Pencil Tracing
# ---------------------------------------------------------------------------

@numba.njit(parallel=True, cache=True)
def _smooth_scalar_field_binomial_numba(field: np.ndarray) -> np.ndarray:
    """1-pass separable [0.25, 0.50, 0.25] smoothing for staircase-free XY level-set extraction."""
    ny, nx = field.shape
    tmp = np.empty((ny, nx), dtype=np.float32)
    out = np.empty((ny, nx), dtype=np.float32)

    for i in numba.prange(ny):
        if nx == 1:
            tmp[i, 0] = field[i, 0]
        else:
            tmp[i, 0] = np.float32(0.75 * field[i, 0] + 0.25 * field[i, 1])
            for j in range(1, nx - 1):
                tmp[i, j] = np.float32(0.25 * field[i, j - 1] + 0.50 * field[i, j] + 0.25 * field[i, j + 1])
            tmp[i, nx - 1] = np.float32(0.25 * field[i, nx - 2] + 0.75 * field[i, nx - 1])

    for i in numba.prange(ny):
        if ny == 1:
            for j in range(nx):
                out[i, j] = tmp[i, j]
        elif i == 0:
            for j in range(nx):
                out[0, j] = np.float32(0.75 * tmp[0, j] + 0.25 * tmp[1, j])
        elif i == ny - 1:
            for j in range(nx):
                out[ny - 1, j] = np.float32(0.25 * tmp[ny - 2, j] + 0.75 * tmp[ny - 1, j])
        else:
            for j in range(nx):
                out[i, j] = np.float32(0.25 * tmp[i - 1, j] + 0.50 * tmp[i, j] + 0.25 * tmp[i + 1, j])
    return out


@numba.njit(cache=True)
def _grad_magnitude_numba(field: np.ndarray, dx: float) -> np.ndarray:
    ny, nx = field.shape
    out = np.zeros((ny, nx), dtype=np.float32)
    inv_2dx = 0.5 / max(dx, 1e-6)
    for i in range(1, ny - 1):
        for j in range(1, nx - 1):
            gx = (float(field[i, j + 1]) - float(field[i, j - 1])) * inv_2dx
            gy = (float(field[i + 1, j]) - float(field[i - 1, j])) * inv_2dx
            out[i, j] = np.float32(math.hypot(gx, gy))
    return out


@numba.njit(cache=True)
def _marching_squares_directed_numba(
    field: np.ndarray,
    cell_mask: np.ndarray,
    use_mask: bool,
    level: float,
    x0: float,
    y0: float,
    dx: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract directed sub-pixel marching-squares segments oriented so `field > level`
    lies strictly on the LEFT of each directed segment `u_eid -> v_eid`.
    Returns `(u_eids, v_eids, coords_nx4)` where `coords_nx4[k] = [x0, y0, x1, y1]`.
    """
    ny, nx = field.shape
    h_base = 0
    v_base = ny * nx

    cap = max(256, (ny + nx) * 4)
    u_arr = np.empty(cap, dtype=np.int32)
    v_arr = np.empty(cap, dtype=np.int32)
    c_arr = np.empty((cap, 4), dtype=np.float32)
    cnt = 0

    for i in range(ny - 1):
        for j in range(nx - 1):
            if use_mask:
                if not (
                    cell_mask[i, j]
                    or cell_mask[i, j + 1]
                    or cell_mask[i + 1, j + 1]
                    or cell_mask[i + 1, j]
                ):
                    continue

            v00 = float(field[i, j]) - level
            v10 = float(field[i, j + 1]) - level
            v11 = float(field[i + 1, j + 1]) - level
            v01 = float(field[i + 1, j]) - level

            b0 = 1 if v00 > 0.0 else 0
            b1 = 2 if v10 > 0.0 else 0
            b2 = 4 if v11 > 0.0 else 0
            b3 = 8 if v01 > 0.0 else 0
            code = b0 | b1 | b2 | b3
            if code == 0 or code == 15:
                continue

            # Edge 0 (Bottom): (i, j) - (i, j+1)
            # Edge 1 (Right):  (i, j+1) - (i+1, j+1)
            # Edge 2 (Top):    (i+1, j) - (i+1, j+1)
            # Edge 3 (Left):   (i, j) - (i+1, j)
            eid_b = h_base + i * nx + j
            eid_r = v_base + i * nx + (j + 1)
            eid_t = h_base + (i + 1) * nx + j
            eid_l = v_base + i * nx + j

            xb = yb = xr = yr = xt = yt = xl = yl = 0.0
            if (b0 > 0) != (b1 > 0):
                denom = v00 - v10
                t = v00 / denom if abs(denom) > 1e-12 else 0.5
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                xb = x0 + (j + t) * dx
                yb = y0 + i * dx
            if (b1 > 0) != (b2 > 0):
                denom = v10 - v11
                t = v10 / denom if abs(denom) > 1e-12 else 0.5
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                xr = x0 + (j + 1) * dx
                yr = y0 + (i + t) * dx
            if (b3 > 0) != (b2 > 0):
                denom = v01 - v11
                t = v01 / denom if abs(denom) > 1e-12 else 0.5
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                xt = x0 + (j + t) * dx
                yt = y0 + (i + 1) * dx
            if (b0 > 0) != (b3 > 0):
                denom = v00 - v01
                t = v00 / denom if abs(denom) > 1e-12 else 0.5
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                xl = x0 + j * dx
                yl = y0 + (i + t) * dx

            if cnt + 2 >= cap:
                new_cap = cap * 2
                nu = np.empty(new_cap, dtype=np.int32)
                nv = np.empty(new_cap, dtype=np.int32)
                nc = np.empty((new_cap, 4), dtype=np.float32)
                nu[:cnt] = u_arr[:cnt]
                nv[:cnt] = v_arr[:cnt]
                nc[:cnt] = c_arr[:cnt]
                u_arr = nu
                v_arr = nv
                c_arr = nc
                cap = new_cap

            if code == 1:
                u_arr[cnt], v_arr[cnt] = eid_b, eid_l
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xb, yb, xl, yl
                cnt += 1
            elif code == 2:
                u_arr[cnt], v_arr[cnt] = eid_r, eid_b
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xr, yr, xb, yb
                cnt += 1
            elif code == 3:
                u_arr[cnt], v_arr[cnt] = eid_r, eid_l
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xr, yr, xl, yl
                cnt += 1
            elif code == 4:
                u_arr[cnt], v_arr[cnt] = eid_t, eid_r
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xt, yt, xr, yr
                cnt += 1
            elif code == 5:
                vc = 0.25 * (v00 + v10 + v11 + v01)
                if vc > 0.0:
                    u_arr[cnt], v_arr[cnt] = eid_b, eid_r
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xb, yb, xr, yr
                    cnt += 1
                    u_arr[cnt], v_arr[cnt] = eid_t, eid_l
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xt, yt, xl, yl
                    cnt += 1
                else:
                    u_arr[cnt], v_arr[cnt] = eid_b, eid_l
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xb, yb, xl, yl
                    cnt += 1
                    u_arr[cnt], v_arr[cnt] = eid_t, eid_r
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xt, yt, xr, yr
                    cnt += 1
            elif code == 6:
                u_arr[cnt], v_arr[cnt] = eid_t, eid_b
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xt, yt, xb, yb
                cnt += 1
            elif code == 7:
                u_arr[cnt], v_arr[cnt] = eid_t, eid_l
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xt, yt, xl, yl
                cnt += 1
            elif code == 8:
                u_arr[cnt], v_arr[cnt] = eid_l, eid_t
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xl, yl, xt, yt
                cnt += 1
            elif code == 9:
                u_arr[cnt], v_arr[cnt] = eid_b, eid_t
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xb, yb, xt, yt
                cnt += 1
            elif code == 10:
                vc = 0.25 * (v00 + v10 + v11 + v01)
                if vc > 0.0:
                    u_arr[cnt], v_arr[cnt] = eid_r, eid_t
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xr, yr, xt, yt
                    cnt += 1
                    u_arr[cnt], v_arr[cnt] = eid_l, eid_b
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xl, yl, xb, yb
                    cnt += 1
                else:
                    u_arr[cnt], v_arr[cnt] = eid_r, eid_b
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xr, yr, xb, yb
                    cnt += 1
                    u_arr[cnt], v_arr[cnt] = eid_l, eid_t
                    c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xl, yl, xt, yt
                    cnt += 1
            elif code == 11:
                u_arr[cnt], v_arr[cnt] = eid_r, eid_t
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xr, yr, xt, yt
                cnt += 1
            elif code == 12:
                u_arr[cnt], v_arr[cnt] = eid_l, eid_r
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xl, yl, xr, yr
                cnt += 1
            elif code == 13:
                u_arr[cnt], v_arr[cnt] = eid_b, eid_r
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xb, yb, xr, yr
                cnt += 1
            elif code == 14:
                u_arr[cnt], v_arr[cnt] = eid_l, eid_b
                c_arr[cnt, 0], c_arr[cnt, 1], c_arr[cnt, 2], c_arr[cnt, 3] = xl, yl, xb, yb
                cnt += 1

    return u_arr[:cnt], v_arr[:cnt], c_arr[:cnt]


@numba.njit(cache=True)
def _bsearch_eid(sorted_keys: np.ndarray, target: np.int64) -> int:
    lo = 0
    hi = sorted_keys.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        kv = sorted_keys[mid]
        if kv == target:
            return mid
        elif kv < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@numba.njit(cache=True)
def _stitch_directed_segments_numba(
    u_eids: np.ndarray,
    v_eids: np.ndarray,
    coords: np.ndarray,
    order_u: np.ndarray,
    sorted_u: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = u_eids.shape[0]
    has_incoming = np.zeros(n, dtype=np.uint8)
    next_seg = np.full(n, -1, dtype=np.int32)

    for idx in range(n):
        pos = _bsearch_eid(sorted_u, v_eids[idx])
        if pos >= 0:
            tgt = int(order_u[pos])
            next_seg[idx] = tgt
            has_incoming[tgt] = 1

    used = np.zeros(n, dtype=np.uint8)
    flat_xy = np.empty((2 * n + 8, 2), dtype=np.float32)
    offsets = np.empty(n + 2, dtype=np.int32)
    closed_flags = np.empty(n + 1, dtype=np.bool_)
    offsets[0] = 0
    poly_cnt = 0
    pt_cnt = 0

    for pass_closed in range(2):
        for start_idx in range(n):
            if used[start_idx] != 0:
                continue
            if pass_closed == 0 and has_incoming[start_idx] != 0:
                continue

            u0 = u_eids[start_idx]
            start_pt = pt_cnt
            flat_xy[pt_cnt, 0] = coords[start_idx, 0]
            flat_xy[pt_cnt, 1] = coords[start_idx, 1]
            pt_cnt += 1

            cur = start_idx
            is_closed = False
            while True:
                used[cur] = 1
                if pt_cnt >= flat_xy.shape[0]:
                    bigger = np.empty((flat_xy.shape[0] * 2, 2), dtype=np.float32)
                    bigger[:pt_cnt] = flat_xy[:pt_cnt]
                    flat_xy = bigger
                flat_xy[pt_cnt, 0] = coords[cur, 2]
                flat_xy[pt_cnt, 1] = coords[cur, 3]
                pt_cnt += 1

                if v_eids[cur] == u0:
                    is_closed = True
                    break
                nxt = int(next_seg[cur])
                if nxt < 0 or used[nxt] != 0:
                    is_closed = False
                    break
                cur = nxt

            if (pt_cnt - start_pt) >= 3:
                closed_flags[poly_cnt] = is_closed
                poly_cnt += 1
                offsets[poly_cnt] = pt_cnt
            else:
                pt_cnt = start_pt

    return flat_xy[:pt_cnt], offsets[: poly_cnt + 1], closed_flags[:poly_cnt], poly_cnt


def _stitch_directed_segments(
    u_eids: np.ndarray,
    v_eids: np.ndarray,
    coords: np.ndarray,
) -> List[Tuple[np.ndarray, bool]]:
    """
    Fast compiled manifold polyline stitcher for directed marching-squares segments.
    Returns list of `(xy_array, is_closed)`.
    """
    n = int(u_eids.shape[0])
    if n == 0:
        return []
    order_u = np.argsort(u_eids, kind="quicksort").astype(np.int32)
    sorted_u = u_eids[order_u]
    flat_xy, offsets, closed_flags, poly_cnt = _stitch_directed_segments_numba(
        u_eids, v_eids, coords, order_u, sorted_u
    )
    return [
        (flat_xy[offsets[k] : offsets[k + 1]], bool(closed_flags[k]))
        for k in range(poly_cnt)
    ]


@numba.njit(cache=True)
def _resample_and_taubin_smooth_numba(
    xy: np.ndarray,
    is_closed: bool,
    ds_target: float,
    n_iters: int,
    outward_shift: float,
    r_max_clip: float,
) -> Tuple[np.ndarray, bool]:
    n_in = xy.shape[0]
    if n_in < 3:
        return np.empty((0, 2), dtype=np.float32), False

    cum_s = np.empty(n_in, dtype=np.float64)
    cum_s[0] = 0.0
    total_len = 0.0
    for i in range(n_in - 1):
        dx = float(xy[i + 1, 0]) - float(xy[i, 0])
        dy = float(xy[i + 1, 1]) - float(xy[i, 1])
        total_len += math.hypot(dx, dy)
        cum_s[i + 1] = total_len

    min_tot = 2.0 * ds_target if (2.0 * ds_target) > 0.12 else 0.12
    if total_len < min_tot:
        return np.empty((0, 2), dtype=np.float32), False

    ds_safe = ds_target if ds_target > 1e-4 else 1e-4
    if is_closed:
        n_pts = int(round(total_len / ds_safe))
        if n_pts < 8:
            n_pts = 8
        step_s = total_len / n_pts
    else:
        n_pts = int(round(total_len / ds_safe)) + 1
        if n_pts < 3:
            n_pts = 3
        step_s = total_len / (n_pts - 1)

    px = np.empty(n_pts, dtype=np.float64)
    py = np.empty(n_pts, dtype=np.float64)
    seg_i = 0
    for k in range(n_pts):
        sk = k * step_s
        if sk > total_len:
            sk = total_len
        while seg_i < (n_in - 2) and cum_s[seg_i + 1] < sk:
            seg_i += 1
        s0 = cum_s[seg_i]
        s1 = cum_s[seg_i + 1]
        denom = s1 - s0
        t = ((sk - s0) / denom) if denom > 1e-12 else 0.0
        px[k] = float(xy[seg_i, 0]) + t * (float(xy[seg_i + 1, 0]) - float(xy[seg_i, 0]))
        py[k] = float(xy[seg_i, 1]) + t * (float(xy[seg_i + 1, 1]) - float(xy[seg_i, 1]))

    buf_x = np.empty(n_pts, dtype=np.float64)
    buf_y = np.empty(n_pts, dtype=np.float64)
    weights = (0.50, -0.53)

    if is_closed:
        for _ in range(n_iters):
            for w in weights:
                for k in range(n_pts):
                    km = (k - 1) if k > 0 else (n_pts - 1)
                    kp = (k + 1) if k < (n_pts - 1) else 0
                    buf_x[k] = px[k] + w * (0.5 * (px[km] + px[kp]) - px[k])
                    buf_y[k] = py[k] + w * (0.5 * (py[km] + py[kp]) - py[k])
                for k in range(n_pts):
                    px[k] = buf_x[k]
                    py[k] = buf_y[k]

        if abs(outward_shift) > 1e-6:
            for k in range(n_pts):
                km = (k - 1) if k > 0 else (n_pts - 1)
                kp = (k + 1) if k < (n_pts - 1) else 0
                tx = px[kp] - px[km]
                ty = py[kp] - py[km]
                tn = math.hypot(tx, ty)
                if tn < 1e-9:
                    tn = 1e-9
                buf_x[k] = px[k] + outward_shift * (ty / tn)
                buf_y[k] = py[k] - outward_shift * (tx / tn)
            for k in range(n_pts):
                px[k] = buf_x[k]
                py[k] = buf_y[k]

        out = np.empty((n_pts + 1, 2), dtype=np.float32)
        for k in range(n_pts):
            xk = px[k]
            yk = py[k]
            if r_max_clip > 0.0:
                rk = math.hypot(xk, yk)
                if rk > r_max_clip:
                    sc = r_max_clip / rk
                    xk *= sc
                    yk *= sc
            out[k, 0] = np.float32(xk)
            out[k, 1] = np.float32(yk)
        out[n_pts, 0] = out[0, 0]
        out[n_pts, 1] = out[0, 1]
        return out, True
    else:
        if n_pts >= 4:
            for _ in range(n_iters):
                for w in weights:
                    buf_x[0] = px[0]
                    buf_y[0] = py[0]
                    buf_x[n_pts - 1] = px[n_pts - 1]
                    buf_y[n_pts - 1] = py[n_pts - 1]
                    for k in range(1, n_pts - 1):
                        buf_x[k] = px[k] + w * (0.5 * (px[k - 1] + px[k + 1]) - px[k])
                        buf_y[k] = py[k] + w * (0.5 * (py[k - 1] + py[k + 1]) - py[k])
                    for k in range(1, n_pts - 1):
                        px[k] = buf_x[k]
                        py[k] = buf_y[k]

        if abs(outward_shift) > 1e-6:
            for k in range(n_pts):
                if k == 0:
                    tx = px[1] - px[0]
                    ty = py[1] - py[0]
                elif k == n_pts - 1:
                    tx = px[n_pts - 1] - px[n_pts - 2]
                    ty = py[n_pts - 1] - py[n_pts - 2]
                else:
                    tx = px[k + 1] - px[k - 1]
                    ty = py[k + 1] - py[k - 1]
                tn = math.hypot(tx, ty)
                if tn < 1e-9:
                    tn = 1e-9
                buf_x[k] = px[k] + outward_shift * (ty / tn)
                buf_y[k] = py[k] - outward_shift * (tx / tn)
            for k in range(n_pts):
                px[k] = buf_x[k]
                py[k] = buf_y[k]

        out = np.empty((n_pts, 2), dtype=np.float32)
        for k in range(n_pts):
            xk = px[k]
            yk = py[k]
            if r_max_clip > 0.0:
                rk = math.hypot(xk, yk)
                if rk > r_max_clip:
                    sc = r_max_clip / rk
                    xk *= sc
                    yk *= sc
            out[k, 0] = np.float32(xk)
            out[k, 1] = np.float32(yk)
        return out, True


def _resample_and_taubin_smooth_xy(
    xy: np.ndarray,
    is_closed: bool,
    ds_target: float,
    n_iters: int = 8,
    outward_shift: float = 0.0,
    r_max_clip: float = 0.0,
) -> Optional[np.ndarray]:
    """
    Uniformly resample a 2D contour at `ds_target`, apply zero-shrinkage Taubin (`lambda=0.50, mu=-0.53`)
    smoothing so curved cliffs become true smooth arcs without radius shrinkage, and optionally shift
    by `outward_shift` along the right-hand (`field < level` downhill) normal.
    """
    out, ok = _resample_and_taubin_smooth_numba(
        np.ascontiguousarray(xy, dtype=np.float32),
        bool(is_closed),
        float(ds_target),
        int(n_iters),
        float(outward_shift),
        float(r_max_clip),
    )
    return out if ok else None


@numba.njit(cache=True)
def _enforce_polyline_gouge_safe_z_numba(
    pts: np.ndarray,
    z_cl: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
) -> None:
    """
    Guarantee zero gouging at every vertex AND along every chord interior by clamping
    endpoints up to the maximum required chord clearance `z_req` (never catapulting
    already-safe upper cliff vertices above `max(z_cl)`).
    """
    n = pts.shape[0]
    for k in range(n):
        zc = bilinear_sample(z_cl, float(pts[k, 0]), float(pts[k, 1]), x0, y0, dx) + 5e-5
        if pts[k, 2] < zc:
            pts[k, 2] = np.float32(zc)

    dx_step = dx if dx > 1e-4 else 1e-4
    for k in range(n - 1):
        ax, ay = float(pts[k, 0]), float(pts[k, 1])
        bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
        dx_s = bx - ax
        dy_s = by - ay
        seg_len_sq = dx_s * dx_s + dy_s * dy_s
        if seg_len_sq < 1e-10:
            continue
        seg_len = math.sqrt(seg_len_sq)
        n_q = int(math.ceil(seg_len / dx_step))
        if n_q < 3:
            n_q = 3
        elif n_q > 512:
            n_q = 512
        inv_d = 1.0 / (n_q + 1)
        za = float(pts[k, 2])
        zb = float(pts[k + 1, 2])
        violated = False
        z_req = -1e30
        for m in range(1, n_q + 1):
            q = m * inv_d
            mx = ax + q * dx_s
            my = ay + q * dy_s
            zm = bilinear_sample(z_cl, mx, my, x0, y0, dx) + 5e-5
            if zm > z_req:
                z_req = zm
            if (1.0 - q) * za + q * zb < zm:
                violated = True
        if violated:
            if pts[k, 2] < z_req:
                pts[k, 2] = np.float32(z_req)
            if pts[k + 1, 2] < z_req:
                pts[k + 1, 2] = np.float32(z_req)


@numba.njit(cache=True)
def _enforce_analytical_rim_gouge_safe_numba(
    pts: np.ndarray,
    dx: float,
    r_inner: float,
    z_rim_cl: float,
    r_cut: float,
    has_outer_clamp: bool,
    z_clamp_cl: float,
    t_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    a_xy: float,
) -> None:
    """
    Enforce exact continuous analytical radial rim clearance at every vertex and along
    every segment chord, completely free of Cartesian `z_cl_rim_grid` pixel-corner spikes.
    """
    n = pts.shape[0]
    if n == 0:
        return
    r_inf_start = r_inner - (r_shank + a_xy)
    r_inf_sq = r_inf_start * r_inf_start if r_inf_start > 0.0 else 0.0
    any_near_rim = False
    for k in range(n):
        xk = float(pts[k, 0])
        yk = float(pts[k, 1])
        rk_sq = xk * xk + yk * yk
        if rk_sq > r_inf_sq:
            any_near_rim = True
            rk = math.sqrt(rk_sq)
            zr = (
                _eval_analytical_rim_cl_scalar_numba(
                    rk,
                    r_inner,
                    z_rim_cl,
                    r_cut,
                    has_outer_clamp,
                    z_clamp_cl,
                    t_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    a_xy,
                )
                + 5e-5
            )
            if pts[k, 2] < zr:
                pts[k, 2] = np.float32(zr)

    if not any_near_rim and n > 2:
        return

    dx_step = dx if dx < 0.01 else 0.01
    if dx_step < 1e-4:
        dx_step = 1e-4
    for k in range(n - 1):
        ax, ay = float(pts[k, 0]), float(pts[k, 1])
        bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
        ra_sq = ax * ax + ay * ay
        rb_sq = bx * bx + by * by
        max_r_sq = ra_sq if ra_sq >= rb_sq else rb_sq
        if max_r_sq <= r_inf_sq:
            continue
        dx_s = bx - ax
        dy_s = by - ay
        seg_len_sq = dx_s * dx_s + dy_s * dy_s
        if seg_len_sq < 1e-10:
            continue
        seg_len = math.sqrt(seg_len_sq)
        n_q = int(math.ceil(seg_len / dx_step))
        if n_q < 3:
            n_q = 3
        elif n_q > 512:
            n_q = 512
        inv_d = 1.0 / (n_q + 1)
        za = float(pts[k, 2])
        zb = float(pts[k + 1, 2])
        violated = False
        z_req = -1e30
        for m in range(1, n_q + 1):
            q = m * inv_d
            mr = math.hypot(ax + q * dx_s, ay + q * dy_s)
            if mr > r_inf_start:
                zm_raw = _eval_analytical_rim_cl_scalar_numba(
                    mr,
                    r_inner,
                    z_rim_cl,
                    r_cut,
                    has_outer_clamp,
                    z_clamp_cl,
                    t_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    a_xy,
                )
                zm_lift = zm_raw + 5e-5
                if zm_lift > z_req:
                    z_req = zm_lift
                if (1.0 - q) * za + q * zb < zm_raw + 2e-5:
                    violated = True
        if violated:
            if pts[k, 2] < z_req:
                pts[k, 2] = np.float32(z_req)
            if pts[k + 1, 2] < z_req:
                pts[k + 1, 2] = np.float32(z_req)


def _enforce_polyline_gouge_safe_with_rim(
    pts: np.ndarray,
    z_cl_interior: Optional[np.ndarray],
    z_cl_full: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    rim_spec: Optional[AnalyticalRimSpec] = None,
    rim_top_needs_cut: bool = False,
) -> None:
    """
    Gouge-guard a 3D polyline without Cartesian `z_cl_rim_grid` sawtooth bleed:
    - When `rim_spec is not None and not rim_top_needs_cut`, enforces interior relief clearance
      against smooth `z_cl_interior` and exact analytical radial rim clearance along vertices & chords.
    - Otherwise falls back to `z_cl_full` (plus analytical rim clearance when `rim_spec is not None`).
    """
    if pts.shape[0] == 0:
        return
    if rim_spec is not None and not rim_top_needs_cut and z_cl_interior is not None:
        z_int_c = (
            z_cl_interior
            if (z_cl_interior.dtype == np.float32 and z_cl_interior.flags.c_contiguous)
            else np.ascontiguousarray(z_cl_interior, dtype=np.float32)
        )
        _enforce_polyline_gouge_safe_z_numba(pts, z_int_c, float(x0), float(y0), float(dx))
    else:
        z_full_c = (
            z_cl_full
            if (z_cl_full.dtype == np.float32 and z_cl_full.flags.c_contiguous)
            else np.ascontiguousarray(z_cl_full, dtype=np.float32)
        )
        _enforce_polyline_gouge_safe_z_numba(pts, z_full_c, float(x0), float(y0), float(dx))

    if rim_spec is not None:
        t_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(
            rim_spec.tool, rim_spec.radial_allowance
        )
        _enforce_analytical_rim_gouge_safe_numba(
            pts,
            float(dx),
            float(rim_spec.r_inner),
            float(rim_spec.z_rim_cl),
            float(rim_spec.r_cut),
            bool(rim_spec.has_outer_clamp),
            float(rim_spec.z_clamp_cl),
            t_code,
            r_shank,
            r_tip,
            half_ang_rad,
            a_xy,
        )


def _smooth_periodic_ring_contact(
    ring_vals: np.ndarray,
    max_half_deg: float = 12.0,
    smooth_half_deg: float = 12.0,
    flat_snap_tol: float = 0.025,
) -> np.ndarray:
    """
    De-ripple discrete Cartesian tool-kernel moiré along a periodic 360° circular ring:
    1. Periodic morphological dilation (`±max_half_deg`) bridges discrete pixel-circle lattice gaps
       so the ring never underestimates circular stock contact height or overloads DOC.
    2. Two-pass periodic box smoothing (`±smooth_half_deg`) yields a C¹-smooth angular profile
       that lifts smoothly over any local relief near the rim while snapping axisymmetric
       rim fillets (`span <= flat_snap_tol`) to an exact constant Z around 360°.
    """
    m = int(ring_vals.shape[0])
    if m < 8:
        return ring_vals.astype(np.float32, copy=True)

    w_max = max(2, min(m // 4, int(round(m * (max_half_deg / 360.0)))))
    pad_m = np.concatenate((ring_vals[-w_max:], ring_vals, ring_vals[:w_max]))
    env = np.lib.stride_tricks.sliding_window_view(pad_m, 2 * w_max + 1).max(axis=1).astype(np.float32)

    w_sm = max(2, min(m // 4, int(round(m * (smooth_half_deg / 360.0)))))
    win_len = 2 * w_sm + 1
    cur = env
    for _ in range(2):
        pad_s = np.concatenate((cur[-w_sm:], cur, cur[:w_sm]))
        cs = np.empty(pad_s.shape[0] + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(pad_s, dtype=np.float64, out=cs[1:])
        cur = ((cs[win_len:] - cs[:-win_len]) / float(win_len)).astype(np.float32)

    if float(cur.max() - cur.min()) <= float(flat_snap_tol):
        return np.full(m, np.float32(np.percentile(cur, 95)), dtype=np.float32)
    return cur


@numba.njit(cache=True)
def _nudge_xy_off_fine_cliff_numba(
    sm_xy: np.ndarray,
    z_cl_guard: np.ndarray,
    x0: float,
    y0: float,
    dx_full: float,
    dx_sub: float,
    has_z_floor: bool,
    z_floor_val: float,
    avoid_steep_cliffs: bool,
    r_max_clip: float,
) -> None:
    """
    Fine-grid downhill projection so contours extracted on coarse `dx_sub` subgrids never weave
    across `dx_full` (`0.005 mm`) vertical flat-endmill cliffs:
    - When `has_z_floor`: nudges vertices downhill until `z_cl_guard <= z_floor_val + 0.012`
      with `1.25 * dx_full` tooth clearance.
    - When `avoid_steep_cliffs` (toe-fillet `d_iso` passes): nudges vertices off `> 63 deg`
      fine-grid cliff faces/teeth onto the adjacent local toe floor.
    """
    n = sm_xy.shape[0]
    if n == 0:
        return
    r_probe = max(1.35 * dx_sub, 3.0 * dx_full)
    r_tight = 1.35 * dx_full
    step_len = 0.55 * dx_full
    max_shift = max(1.85 * dx_sub, 4.0 * dx_full)
    max_iters = max(4, int(math.ceil(max_shift / max(step_len, 1e-5))))
    diag = 0.7071067811865476
    dirs_x = (1.0, -1.0, 0.0, 0.0, diag, -diag, diag, -diag)
    dirs_y = (0.0, 0.0, 1.0, -1.0, diag, diag, -diag, -diag)

    for k in range(n):
        x = float(sm_xy[k, 0])
        y = float(sm_xy[k, 1])
        ox, oy = x, y
        for _ in range(max_iters):
            zc = bilinear_sample(z_cl_guard, x, y, x0, y0, dx_full)
            z_max_tight = zc
            best_tx = 0.0
            best_ty = 0.0
            z_min_tight = zc
            for d in range(8):
                zt = bilinear_sample(
                    z_cl_guard, x + r_tight * dirs_x[d], y + r_tight * dirs_y[d], x0, y0, dx_full
                )
                if zt > z_max_tight:
                    z_max_tight = zt
                if zt < z_min_tight:
                    z_min_tight = zt
                    best_tx = dirs_x[d]
                    best_ty = dirs_y[d]

            need_push = False
            if has_z_floor:
                if z_max_tight > (z_floor_val + 0.012):
                    need_push = True
            if avoid_steep_cliffs and not need_push:
                if (z_max_tight - zc) > (2.0 * r_tight):
                    need_push = True
                else:
                    z_min_p = zc
                    for d in range(8):
                        zp = bilinear_sample(
                            z_cl_guard, x + r_probe * dirs_x[d], y + r_probe * dirs_y[d], x0, y0, dx_full
                        )
                        if zp < z_min_p:
                            z_min_p = zp
                    if (zc - z_min_p) > (2.0 * r_probe):
                        need_push = True

            if not need_push:
                break

            # Estimate downhill direction over probe stencil (fallback to tight stencil)
            gx = (
                bilinear_sample(z_cl_guard, x + r_probe, y, x0, y0, dx_full)
                - bilinear_sample(z_cl_guard, x - r_probe, y, x0, y0, dx_full)
            )
            gy = (
                bilinear_sample(z_cl_guard, x, y + r_probe, x0, y0, dx_full)
                - bilinear_sample(z_cl_guard, x, y - r_probe, x0, y0, dx_full)
            )
            gn = math.hypot(gx, gy)
            if gn > 1e-6:
                ux = -gx / gn
                uy = -gy / gn
            elif z_min_tight < zc - 1e-6:
                ux = best_tx
                uy = best_ty
            else:
                # Search 8 probe directions for steepest drop
                z_best = zc
                ux, uy = 0.0, 0.0
                for d in range(8):
                    zp = bilinear_sample(
                        z_cl_guard, x + r_probe * dirs_x[d], y + r_probe * dirs_y[d], x0, y0, dx_full
                    )
                    if zp < z_best:
                        z_best = zp
                        ux = dirs_x[d]
                        uy = dirs_y[d]
                if z_best >= zc - 1e-6:
                    break

            nx_pt = x + step_len * ux
            ny_pt = y + step_len * uy
            if math.hypot(nx_pt - ox, ny_pt - oy) > max_shift:
                break
            if r_max_clip > 0.0:
                rk = math.hypot(nx_pt, ny_pt)
                if rk > r_max_clip:
                    sc = r_max_clip / rk
                    nx_pt *= sc
                    ny_pt *= sc
            x, y = nx_pt, ny_pt

        sm_xy[k, 0] = np.float32(x)
        sm_xy[k, 1] = np.float32(y)


def _upsample_subgrid_bilinear(sub: np.ndarray, ny_f: int, nx_f: int, stride: int) -> np.ndarray:
    """Fast separable bilinear upsampling from `field[::stride, ::stride]` back to `(ny_f, nx_f)`."""
    if stride <= 1:
        return sub
    ny_s, nx_s = sub.shape
    u = np.arange(nx_f, dtype=np.float32) / np.float32(stride)
    v = np.arange(ny_f, dtype=np.float32) / np.float32(stride)
    j0 = np.clip(np.floor(u).astype(np.int32), 0, nx_s - 1)
    i0 = np.clip(np.floor(v).astype(np.int32), 0, ny_s - 1)
    j1 = np.clip(j0 + 1, 0, nx_s - 1)
    i1 = np.clip(i0 + 1, 0, ny_s - 1)
    du = np.clip(u - j0, 0.0, 1.0)
    dv = np.clip(v - i0, 0.0, 1.0)
    row_interp = (1.0 - du)[None, :] * sub[:, j0] + du[None, :] * sub[:, j1]
    out = (1.0 - dv)[:, None] * row_interp[i0, :] + dv[:, None] * row_interp[i1, :]
    return out.astype(np.float32)


def _extract_smooth_isocontours(
    field: np.ndarray,
    level: float,
    z_surface: np.ndarray,
    z_cl_guard: np.ndarray,
    grid: CoinGrid,
    role: ChainRole,
    r_max: float,
    stepover: float,
    rim_spec: Optional[AnalyticalRimSpec] = None,
    active_region_mask: Optional[np.ndarray] = None,
    z_floor: Optional[float] = None,
    z_ceiling: Optional[float] = None,
    outward_shift: float = 0.0,
    smooth_field_before_ms: bool = True,
    symmetric_cliff_band: bool = False,
    stride: int = 1,
    pass_group: int = 0,
    priority: int = 1,
    taubin_iters: int = 8,
    project_off_cliffs: bool = False,
    avoid_steep_cliffs: bool = False,
    reverse_dir: bool = False,
    z_cl_interior_guard: Optional[np.ndarray] = None,
    rim_top_needs_cut: bool = False,
) -> List[CutChain]:
    """
    Extract sub-pixel marching-squares iso-contours where `field == level` inside `r <= r_max`,
    smooth XY with zero-shrinkage Taubin filtering, clip to `active_region_mask` when given,
    and assign 100% gouge-safe centerline Z (`>= z_cl_guard` and `>= z_floor`).
    """
    if r_max <= 0.20:
        return []

    s = max(1, int(stride))
    x0_full, y0_full, dx_full = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)

    f_sub = np.ascontiguousarray(field[::s, ::s], dtype=np.float32)
    ms_level = float(level)
    if symmetric_cliff_band:
        f_sub = np.clip(f_sub - np.float32(level), np.float32(-0.04), np.float32(0.04))
        ms_level = 0.0
    if smooth_field_before_ms:
        f_sub = _smooth_scalar_field_binomial_numba(f_sub)

    r_sub = grid.radius_map[::s, ::s]
    cell_mask = np.ascontiguousarray(r_sub <= float(r_max + 0.75 * s * dx_full), dtype=np.bool_)
    if active_region_mask is not None:
        act_sub = active_region_mask[::s, ::s]
        cell_mask = np.ascontiguousarray(cell_mask & act_sub, dtype=np.bool_)
        if not np.any(cell_mask):
            return []

    dx_sub = dx_full * s
    u_eids, v_eids, coords = _marching_squares_directed_numba(
        f_sub, cell_mask, True, ms_level, x0_full, y0_full, dx_sub
    )
    if u_eids.shape[0] == 0:
        return []

    stitched = _stitch_directed_segments(u_eids, v_eids, coords)
    if not stitched:
        return []

    ds_target = min(max(dx_full * 1.5, 0.045), 0.085)
    min_chain_len = max(1.6 * float(stepover), 2.5 * ds_target, 0.14)
    min_open_len = max(min_chain_len, 4.0 * float(stepover), 0.42)
    ny_f, nx_f = grid.shape
    need_cliff_nudge = (project_off_cliffs and z_floor is not None) or avoid_steep_cliffs
    z_guard_c = (
        z_cl_guard
        if (z_cl_guard.dtype == np.float32 and z_cl_guard.flags.c_contiguous)
        else np.ascontiguousarray(z_cl_guard, dtype=np.float32)
    )
    z_nudge_c = (
        (
            z_cl_interior_guard
            if (z_cl_interior_guard.dtype == np.float32 and z_cl_interior_guard.flags.c_contiguous)
            else np.ascontiguousarray(z_cl_interior_guard, dtype=np.float32)
        )
        if (rim_spec is not None and not rim_top_needs_cut and z_cl_interior_guard is not None)
        else z_guard_c
    )

    def _emit_ceiling_filtered_subchains(cand_pts: np.ndarray, req_len: float, rev_flag: bool) -> None:
        if z_ceiling is None and not avoid_steep_cliffs:
            seg_l = float(np.hypot(np.diff(cand_pts[:, 0]), np.diff(cand_pts[:, 1])).sum())
            if seg_l >= req_len:
                out_pts = cand_pts[::-1].copy() if reverse_dir else cand_pts
                chains.append(
                    CutChain(
                        role=role,
                        points=out_pts,
                        reversible=False,
                        decimate=True,
                        priority=priority,
                        pass_group=pass_group,
                        exempt_stock_prune=(not rev_flag and out_pts.shape[0] >= 500),
                    )
                )
            return

        keep_v = np.ones(cand_pts.shape[0], dtype=np.bool_)
        if z_ceiling is not None:
            keep_v &= cand_pts[:, 2] <= np.float32(z_ceiling)
        if avoid_steep_cliffs and cand_pts.shape[0] >= 2:
            dxy_s = np.hypot(np.diff(cand_pts[:, 0]), np.diff(cand_pts[:, 1]))
            dz_s = np.abs(np.diff(cand_pts[:, 2]))
            steep_jump = dz_s > np.maximum(np.float32(0.06), np.float32(2.2) * dxy_s)
            if np.any(steep_jump):
                # Mask the higher endpoint of any residual vertical cliff jump
                bad_idx = np.flatnonzero(steep_jump)
                for bi in bad_idx:
                    if cand_pts[bi, 2] >= cand_pts[bi + 1, 2]:
                        keep_v[bi] = False
                    else:
                        keep_v[bi + 1] = False

        if np.all(keep_v):
            seg_l = float(np.hypot(np.diff(cand_pts[:, 0]), np.diff(cand_pts[:, 1])).sum())
            if seg_l >= req_len:
                out_pts = cand_pts[::-1].copy() if reverse_dir else cand_pts
                chains.append(
                    CutChain(
                        role=role,
                        points=out_pts,
                        reversible=False,
                        decimate=True,
                        priority=priority,
                        pass_group=pass_group,
                        exempt_stock_prune=(not rev_flag and out_pts.shape[0] >= 500),
                    )
                )
            return

        for gs, ge in _extract_true_runs(keep_v, min_pts=3, close_gap_pts=0):
            sp = cand_pts[gs : ge + 1]
            sp = sp[::-1].copy() if reverse_dir else sp.copy()
            seg_l = float(np.hypot(np.diff(sp[:, 0]), np.diff(sp[:, 1])).sum())
            if seg_l >= min_open_len:
                chains.append(
                    CutChain(
                        role=role,
                        points=sp,
                        reversible=False,
                        decimate=True,
                        priority=priority,
                        pass_group=pass_group,
                        exempt_stock_prune=False,
                    )
                )

    chains: List[CutChain] = []
    for raw_xy, is_closed in stitched:
        sm_xy = _resample_and_taubin_smooth_xy(
            raw_xy,
            is_closed=is_closed,
            ds_target=ds_target,
            n_iters=taubin_iters,
            outward_shift=outward_shift,
            r_max_clip=r_max,
        )
        if sm_xy is None or sm_xy.shape[0] < 2:
            continue

        if need_cliff_nudge:
            _nudge_xy_off_fine_cliff_numba(
                sm_xy,
                z_nudge_c,
                x0_full,
                y0_full,
                dx_full,
                dx_sub,
                z_floor is not None and project_off_cliffs,
                float(z_floor) if z_floor is not None else 0.0,
                bool(avoid_steep_cliffs),
                float(r_max),
            )
            if is_closed and sm_xy.shape[0] >= 3:
                sm_xy[-1, 0] = sm_xy[0, 0]
                sm_xy[-1, 1] = sm_xy[0, 1]

        xs = sm_xy[:, 0]
        ys = sm_xy[:, 1]
        zs = _sample_grid_bilinear_vec(z_surface, xs, ys, x0_full, y0_full, dx_full)
        if z_floor is not None:
            zs = np.maximum(zs, np.float32(z_floor))
        if rim_spec is not None:
            zs = np.maximum(zs, evaluate_analytical_rim_cl(np.hypot(xs, ys), rim_spec)).astype(np.float32)

        pts_full = np.column_stack((xs, ys, zs)).astype(np.float32)
        _enforce_polyline_gouge_safe_with_rim(
            pts_full,
            z_cl_interior_guard,
            z_guard_c,
            x0_full,
            y0_full,
            dx_full,
            rim_spec=rim_spec,
            rim_top_needs_cut=rim_top_needs_cut,
        )

        if active_region_mask is not None:
            jj = np.clip(np.round((xs - x0_full) / dx_full).astype(np.int32), 0, nx_f - 1)
            ii = np.clip(np.round((ys - y0_full) / dx_full).astype(np.int32), 0, ny_f - 1)
            act = active_region_mask[ii, jj] & (pts_full[:, 2] < -1e-4)
            if z_ceiling is not None:
                act = act & (pts_full[:, 2] <= np.float32(z_ceiling))
            if not np.any(act):
                continue
            if is_closed and np.all(act[:-1]):
                _emit_ceiling_filtered_subchains(pts_full, min_chain_len, False)
                continue

            if is_closed:
                act_ring = act[:-1]
                false_idxs = np.flatnonzero(~act_ring)
                shift = int(false_idxs[0]) if false_idxs.size > 0 else 0
                act_seq = np.roll(act_ring, -shift)
                pts_seq = np.roll(pts_full[:-1], -shift, axis=0)
            else:
                act_seq = act
                pts_seq = pts_full

            for s_idx, e_idx in _extract_true_runs(act_seq, min_pts=3, close_gap_pts=2):
                sub_pts = pts_seq[s_idx : e_idx + 1].copy()
                _emit_ceiling_filtered_subchains(sub_pts, min_open_len, True)
        else:
            if not np.any(pts_full[:, 2] < -1e-4):
                continue
            req_l = min_chain_len if is_closed else min_open_len
            _emit_ceiling_filtered_subchains(pts_full, req_l, not is_closed)

    if reverse_dir and len(chains) > 1:
        chains.reverse()

    return chains


def _generate_steep_cliff_and_fillet_contours(
    z_surface: np.ndarray,
    z_cl_guard: np.ndarray,
    grid: CoinGrid,
    role: ChainRole,
    stepover: float,
    max_stepdown: float,
    r_max: float,
    rim_spec: Optional[AnalyticalRimSpec],
    raw_rest_mask: Optional[np.ndarray] = None,
    grad_threshold: float = 0.80,
    n_toe_rings: Optional[int] = None,
    pass_group: int = 0,
    cliff_detect_surface: Optional[np.ndarray] = None,
    max_z_levels: Optional[int] = None,
    smart_multi_depth: bool = True,
    tool: Optional[ToolDefinition] = None,
    reverse_dir: bool = False,
    z_cl_interior_guard: Optional[np.ndarray] = None,
    rim_top_needs_cut: bool = False,
) -> Tuple[List[CutChain], np.ndarray]:
    """
    Trace smooth continuous waterline Z-contours along steep interior cliff walls (`|grad z| >= grad_threshold`)
    PLUS Euclidean distance-offset pencil contours along cliff-toe fillets (where `z_cl` flattens onto
    the pocket floor right beside the cliff wall).
    Returns `(contour_chains, steep_zone_mask)` on full `grid.shape`.
    """
    empty_mask = np.zeros(grid.shape, dtype=np.bool_)
    if r_max <= 0.30:
        return [], empty_mask

    dx_full = float(grid.dx)
    stride = max(1, int(round(0.025 / max(dx_full, 1e-4))))
    dx_sub = dx_full * stride
    ny_f, nx_f = grid.shape

    det_surf = cliff_detect_surface if cliff_detect_surface is not None else z_surface
    z_sub = np.ascontiguousarray(det_surf[::stride, ::stride], dtype=np.float32)
    z_sub_sm = _smooth_scalar_field_binomial_numba(z_sub)
    grad_sub = _grad_magnitude_numba(z_sub_sm, dx_sub)
    r_sub = grid.radius_map[::stride, ::stride]
    interior_sub = (r_sub <= float(r_max)) & (z_sub < -1e-4)

    steep_sub = interior_sub & (grad_sub >= float(grad_threshold))
    if raw_rest_mask is not None:
        rest_sub = raw_rest_mask[::stride, ::stride]
        # Dilate rest_sub slightly so steep walls right adjacent to a toe fillet are captured
        rest_near_sub = (_van_herk_box_max_2d(rest_sub.astype(np.float32), max(2, int(round(2.5 * stepover / dx_sub)))) > 0.5)
        steep_sub = steep_sub & rest_near_sub

    if not np.any(steep_sub):
        return [], empty_mask

    # Signed Euclidean distance (in mm) outward from steep cliff walls onto surrounding floors.
    # Subtract 0.5 px before scaling so the zero-level interface has unit gradient (no 2*dx step jump),
    # and smooth twice to eliminate binary-mask cardinal/diagonal anisotropy on curved walls.
    edt_out = np.maximum(0.0, distance_transform_edt(~steep_sub) - 0.5)
    edt_in = np.maximum(0.0, distance_transform_edt(steep_sub) - 0.5)
    signed_dist_sub = ((edt_out - edt_in) * dx_sub).astype(np.float32)
    signed_dist_sub = _smooth_scalar_field_binomial_numba(
        _smooth_scalar_field_binomial_numba(signed_dist_sub)
    )

    if stride == 1:
        dist_full = signed_dist_sub
    else:
        dist_full = _upsample_subgrid_bilinear(signed_dist_sub, ny_f, nx_f, stride)

    steep_wall_band_full = (
        (dist_full >= -max(2.5 * dx_sub, 1.0 * float(stepover)))
        & (dist_full <= max(2.0 * dx_full, 1.50 * float(stepover)))
        & (grid.radius_map <= float(r_max))
    )

    rest_dil_full: Optional[np.ndarray] = None
    if raw_rest_mask is not None:
        if stride == 1:
            rest_dil_full = (
                _van_herk_box_max_2d(raw_rest_mask.astype(np.float32), max(2, int(round(1.5 * stepover / dx_full)))) > 0.5
            )
        else:
            rest_sub_f = raw_rest_mask[::stride, ::stride].astype(np.float32)
            rest_dil_sub = _van_herk_box_max_2d(rest_sub_f, max(2, int(round(1.5 * stepover / dx_sub)))) > 0.5
            rest_dil_full = _upsample_subgrid_bilinear(rest_dil_sub.astype(np.float32), ny_f, nx_f, stride) >= 0.45

    z_surf_sub = np.ascontiguousarray(z_surface[::stride, ::stride], dtype=np.float32)

    # Exclude uphill crest plateaus so `d_iso > 0` pencil rings form strictly on downhill wall toes.
    steep_plus1 = _van_herk_box_max_2d(steep_sub.astype(np.float32), 1) > 0.5
    crest_box_r = max(4, int(math.ceil(max(1.2, min(10.0 * float(stepover), 3.5)) / dx_sub)))
    crest_seed = np.where(steep_plus1, z_surf_sub, np.float32(-1e9))
    z_local_crest_sub = _van_herk_box_max_2d(crest_seed, crest_box_r)
    toe_seed = np.where(steep_plus1, -z_surf_sub, np.float32(-1e9))
    z_local_toe_sub = -_van_herk_box_max_2d(toe_seed, crest_box_r)
    cliff_span_sub = np.maximum(np.float32(0.0), z_local_crest_sub - z_local_toe_sub)
    crest_margin_sub = np.minimum(np.float32(0.03), np.maximum(np.float32(0.012), 0.35 * cliff_span_sub))
    downhill_sub = z_surf_sub < (z_local_crest_sub - crest_margin_sub)
    downhill_full = (
        downhill_sub
        if stride == 1
        else (_upsample_subgrid_bilinear(downhill_sub.astype(np.float32), ny_f, nx_f, stride) >= 0.45)
    )

    contour_chains: List[CutChain] = []
    cur_grp = int(pass_group) + 1

    # 1. Smooth Z-level waterline contours top-down along sloped/steep walls (`steep_sub`).
    #    When `smart_multi_depth` is False, intermediate Z-levels run ONLY on genuinely sloped
    #    faces (`grad_sub < 2.2`) rather than stacking multi-depth passes on vertical cliffs,
    #    while crisp bottom toe contours always run along all walls.
    steep_z_vals = z_surf_sub[steep_sub]
    z_hi = float(steep_z_vals.max())
    z_lo = float(steep_z_vals.min())
    if (z_hi - z_lo) > max(0.015, 0.25 * float(stepover)) and (max_z_levels is None or max_z_levels > 0):
        dz_contour = max(0.024, min(0.95 * float(stepover), 0.75 * float(max_stepdown), 0.09))
        cap_z = int(max_z_levels) if max_z_levels is not None else 24
        n_z = max(1, min(cap_z, int(math.ceil((z_hi - z_lo) / dz_contour)) + 1))
        base_z_levels = list(np.linspace(z_hi - 0.12 * dz_contour, z_lo + 0.010, n_z))
        if max_z_levels is None:
            for z_toe_eps in (z_lo + 0.005, z_lo + 0.0015):
                if z_toe_eps < (z_hi - 0.004) and all(abs(z_toe_eps - zv) > 0.0022 for zv in base_z_levels):
                    base_z_levels.append(z_toe_eps)
        base_z_levels = sorted(base_z_levels, reverse=True)

        wall_act_mask = (
            (np.abs(dist_full) <= max(3.5 * dx_full, 2.5 * dx_sub, 1.6 * float(stepover)))
            & grid.cut_mask
        )
        if rest_dil_full is not None:
            wall_act_mask = wall_act_mask & rest_dil_full

        sloped_act_full: Optional[np.ndarray] = None
        if not smart_multi_depth:
            cliff_core_sub = interior_sub & (grad_sub >= 2.2)
            cliff_fringe_sub = _van_herk_box_max_2d(cliff_core_sub.astype(np.float32), 2) > 0.5
            sloped_sub = steep_sub & (~cliff_fringe_sub)
            if np.any(sloped_sub):
                sloped_dil_sub = _van_herk_box_max_2d(sloped_sub.astype(np.float32), 2) > 0.5
                sloped_act_full = (
                    sloped_dil_sub
                    if stride == 1
                    else (_upsample_subgrid_bilinear(sloped_dil_sub.astype(np.float32), ny_f, nx_f, stride) >= 0.45)
                )

        waterline_outward = max(0.75 * dx_sub, 1.5 * dx_full)
        z_ceil_tol = max(0.035, 1.25 * dz_contour)

        for z_iso in base_z_levels:
            is_toe_level = float(z_iso) <= (z_lo + 0.008)
            is_exact_toe = abs(float(z_iso) - (z_lo + 0.0015)) < 1e-4
            if not smart_multi_depth and not is_toe_level:
                if sloped_act_full is None:
                    continue
                lvl_act_mask = wall_act_mask & sloped_act_full
            else:
                lvl_act_mask = wall_act_mask

            z_ch = _extract_smooth_isocontours(
                field=z_surface,
                level=float(z_iso),
                z_surface=z_surface,
                z_cl_guard=z_cl_guard,
                grid=grid,
                role=role,
                r_max=r_max,
                stepover=stepover,
                rim_spec=rim_spec,
                active_region_mask=lvl_act_mask,
                z_floor=float(z_iso),
                z_ceiling=float(z_iso) + z_ceil_tol,
                outward_shift=waterline_outward,
                smooth_field_before_ms=False,
                symmetric_cliff_band=False,
                stride=stride,
                pass_group=cur_grp,
                priority=1,
                taubin_iters=4 if is_exact_toe else 8,
                project_off_cliffs=True,
                reverse_dir=reverse_dir,
                z_cl_interior_guard=z_cl_interior_guard,
                rim_top_needs_cut=rim_top_needs_cut,
            )
            if z_ch:
                if len(z_ch) > 2:
                    z_ch = _order_chains_nearest_neighbor(z_ch)
                contour_chains.extend(z_ch)
                cur_grp += 1

    # 2. Smooth signed-distance pencil contours strictly on the downhill cliff-toe floor
    #    stepping outward across any uncut ball-mill fillet (never negative inside cliff faces!).
    is_flat_tool = tool is not None and tool.tool_type == ToolType.FLAT
    c_min = 0.55 * dx_sub if is_flat_tool else 0.35 * dx_sub
    corner_dists = [c_min, c_min + 0.65 * dx_sub]

    if n_toe_rings is not None:
        d_step = max(0.75 * float(stepover), 1.0 * dx_full)
        max_rings = int(n_toe_rings)
        toe_act_mask: Optional[np.ndarray] = grid.cut_mask & (grid.radius_map <= float(r_max)) & downhill_full
        if rest_dil_full is not None:
            toe_act_mask = toe_act_mask & rest_dil_full
        raw_ring_dists = corner_dists + [(k + 1) * d_step for k in range(max_rings)]
    else:
        # Adaptive width for REST_DETAIL: cover from exact cliff-toe corner across the full uncut ball fillet!
        d_step = max(0.55 * float(stepover), 0.75 * dx_full)
        max_fillet_reach = max(0.65, 10.0 * float(stepover))
        if raw_rest_mask is not None:
            rest_in_reach = (
                raw_rest_mask
                & downhill_full
                & (dist_full >= 0.0)
                & (dist_full <= max_fillet_reach)
                & (grid.radius_map <= float(r_max))
            )
            max_d_needed = float(dist_full[rest_in_reach].max()) if np.any(rest_in_reach) else (1.2 * float(stepover))
            toe_act_mask = grid.cut_mask & (grid.radius_map <= float(r_max)) & downhill_full & rest_dil_full
        else:
            max_d_needed = 1.6 * float(stepover)
            toe_act_mask = grid.cut_mask & (grid.radius_map <= float(r_max)) & downhill_full

        n_rings_adapt = max(2, min(22, int(math.ceil((max_d_needed + 0.85 * d_step) / d_step))))
        raw_ring_dists = corner_dists + [0.5 * d_step] + [(k + 1) * d_step for k in range(n_rings_adapt)]

    ring_dists: List[float] = []
    min_ring_sep = max(0.35 * dx_sub, 1.0 * dx_full)
    for d_cand in sorted(raw_ring_dists):
        if not ring_dists or (d_cand - ring_dists[-1]) >= min_ring_sep:
            ring_dists.append(float(d_cand))

    for d_iso in ring_dists:
        toe_ch = _extract_smooth_isocontours(
            field=dist_full,
            level=float(d_iso),
            z_surface=z_surface,
            z_cl_guard=z_cl_guard,
            grid=grid,
            role=role,
            r_max=r_max,
            stepover=stepover,
            rim_spec=rim_spec,
            active_region_mask=toe_act_mask,
            z_floor=None,
            outward_shift=0.0,
            smooth_field_before_ms=True,
            stride=stride,
            pass_group=cur_grp,
            priority=1,
            avoid_steep_cliffs=True,
            reverse_dir=reverse_dir,
            z_cl_interior_guard=z_cl_interior_guard,
            rim_top_needs_cut=rim_top_needs_cut,
        )
        if toe_ch:
            if len(toe_ch) > 2:
                toe_ch = _order_chains_nearest_neighbor(toe_ch)
            contour_chains.extend(toe_ch)
            cur_grp += 1

    return contour_chains, steep_wall_band_full


def _generate_circular_rim_chains(
    r_ring: float,
    z_interior_surface: np.ndarray,
    grid: CoinGrid,
    role: ChainRole,
    rim_spec: Optional[AnalyticalRimSpec] = None,
    activity_diff_grid: Optional[np.ndarray] = None,
    min_diff_threshold: float = 0.0,
    start_angle_rad: float = 0.0,
    require_below_rim: bool = True,
    pass_group: int = 0,
    r_outer_probe_max: Optional[float] = None,
    reverse_dir: bool = False,
    ring_contact_grid: Optional[np.ndarray] = None,
    stepdown_drop: float = 0.0,
) -> List[CutChain]:
    """
    Emit smooth, high-segment-count exact circular arc/ring chains at constant radius `r_ring`
    so the tool sweeps a true geometric circle with zero raster turnaround ridges or grid stair-steps.
    """
    if r_ring < 0.25:
        return []

    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    chord_target = max(0.06, min(dx * 1.5, 0.14))
    n_seg = max(360, min(720, int(math.ceil((2.0 * math.pi * r_ring) / chord_target))))

    dir_sign = np.float32(-1.0 if reverse_dir else 1.0)
    base_thetas = np.float32(start_angle_rad) + dir_sign * np.linspace(
        0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float32
    )
    cos_t = np.cos(base_thetas).astype(np.float32)
    sin_t = np.sin(base_thetas).astype(np.float32)
    xs = (np.float32(r_ring) * cos_t).astype(np.float32)
    ys = (np.float32(r_ring) * sin_t).astype(np.float32)
    zs_base = _sample_grid_bilinear_vec(z_interior_surface, xs, ys, x0, y0, dx)

    r_lo = max(0.1, r_ring - 1.0 * dx) if rim_spec is not None else max(0.1, r_ring - 0.5 * dx)
    if r_outer_probe_max is not None:
        r_hi = min(r_ring + 0.65 * dx, float(r_outer_probe_max))
    else:
        r_hi = r_ring if rim_spec is not None else (r_ring + 0.5 * dx)
    r_mid = 0.5 * (r_lo + r_hi)

    c_sm_closed: Optional[np.ndarray] = None
    if ring_contact_grid is not None:
        r_c_hi = min(r_ring, float(r_outer_probe_max)) if r_outer_probe_max is not None else r_hi
        r_c_lo = min(r_c_hi, max(0.1, r_ring - 1.0 * dx))
        r_c_mid = 0.5 * (r_c_lo + r_c_hi)
        c_raw = _sample_grid_bilinear_vec(
            ring_contact_grid,
            np.float32(r_c_hi) * cos_t[:-1],
            np.float32(r_c_hi) * sin_t[:-1],
            x0,
            y0,
            dx,
        )
        for r_pr in (r_c_lo, r_c_mid):
            if abs(r_pr - r_c_hi) > 1e-5:
                c_pr = _sample_grid_bilinear_vec(
                    ring_contact_grid,
                    np.float32(r_pr) * cos_t[:-1],
                    np.float32(r_pr) * sin_t[:-1],
                    x0,
                    y0,
                    dx,
                )
                c_raw = np.maximum(c_raw, c_pr)
        c_sm = _smooth_periodic_ring_contact(c_raw)
        c_sm_closed = np.empty(n_seg + 1, dtype=np.float32)
        c_sm_closed[:-1] = c_sm
        c_sm_closed[-1] = c_sm[0]
        zs = np.maximum(zs_base, c_sm_closed - np.float32(stepdown_drop)).astype(np.float32)
    else:
        zs = zs_base

    if rim_spec is not None:
        zs_rim = evaluate_analytical_rim_cl(np.full_like(xs, np.float32(r_ring)), rim_spec)
        zs = np.maximum(zs, zs_rim).astype(np.float32)
        zs_base_cl = np.maximum(zs_base, zs_rim).astype(np.float32)
    else:
        zs_base_cl = zs_base

    active = zs < -1e-4
    if require_below_rim and rim_spec is not None:
        active = active & (zs < np.float32(rim_spec.z_rim_cl - 1e-4))

    if (activity_diff_grid is not None or c_sm_closed is not None) and min_diff_threshold > 0.0:
        if c_sm_closed is not None:
            diffs = (c_sm_closed - zs_base_cl).astype(np.float32)
        else:
            assert activity_diff_grid is not None
            # Sample max activity across a narrow radial bracket inside `r_outer_probe_max` so neither
            # discrete Cartesian pixel quantization right at `r_rim_contact` nor inward overshoot past a
            # narrow (< 0.06 mm) V-bit rim fillet drops a continuous circular pass!
            diffs = _sample_grid_bilinear_vec(activity_diff_grid, xs, ys, x0, y0, dx)
            for r_pr in (r_lo, r_mid, r_hi):
                if abs(r_pr - r_ring) > 1e-5:
                    d_pr = _sample_grid_bilinear_vec(
                        activity_diff_grid,
                        np.float32(r_pr) * cos_t,
                        np.float32(r_pr) * sin_t,
                        x0,
                        y0,
                        dx,
                    )
                    diffs = np.maximum(diffs, d_pr)
        has_work = diffs > float(min_diff_threshold)
        if not np.any(active & has_work):
            return []
        dec_flag = role == "pre_relief"
        full_ring_frac = 0.25 if role in ("finish", "rest_detail", "pre_relief") else 0.78
        if np.all(active) and float(has_work[:-1].mean()) >= full_ring_frac:
            pts = np.column_stack((xs, ys, zs)).astype(np.float32)
            if role not in ("face", "pre_relief"):
                _enforce_polyline_gouge_safe_with_rim(
                    pts,
                    z_interior_surface if rim_spec is not None else None,
                    z_interior_surface,
                    x0,
                    y0,
                    dx,
                    rim_spec=rim_spec,
                    rim_top_needs_cut=False,
                )
            return [
                CutChain(
                    role=role,
                    points=pts,
                    reversible=False,
                    decimate=dec_flag,
                    priority=2,
                    pass_group=pass_group,
                )
            ]
        active = active & has_work
    else:
        dec_flag = role == "pre_relief"

    if not np.any(active):
        return []

    if np.all(active):
        pts = np.column_stack((xs, ys, zs)).astype(np.float32)
        if role not in ("face", "pre_relief"):
            _enforce_polyline_gouge_safe_with_rim(
                pts,
                z_interior_surface if rim_spec is not None else None,
                z_interior_surface,
                x0,
                y0,
                dx,
                rim_spec=rim_spec,
                rim_top_needs_cut=False,
            )
        return [
            CutChain(
                role=role,
                points=pts,
                reversible=False,
                decimate=dec_flag,
                priority=2,
                pass_group=pass_group,
            )
        ]

    # Periodic arc extraction across n_seg points without splitting an arc across start_angle_rad
    act_ring = active[:-1]
    false_idxs = np.flatnonzero(~act_ring)
    shift = int(false_idxs[0]) if false_idxs.size > 0 else 0
    act_rot = np.roll(act_ring, -shift)
    xs_rot = np.roll(xs[:-1], -shift)
    ys_rot = np.roll(ys[:-1], -shift)
    zs_rot = np.roll(zs[:-1], -shift)

    min_arc_len = max(0.80, 6.0 * chord_target)
    min_arc_pts = max(8, int(math.ceil(min_arc_len / max(chord_target, 1e-5))) + 1)
    chains: List[CutChain] = []
    for s_idx, e_idx in _extract_true_runs(act_rot, min_pts=min_arc_pts, close_gap_pts=6):
        if e_idx <= s_idx:
            continue
        pts = np.column_stack(
            (xs_rot[s_idx : e_idx + 1], ys_rot[s_idx : e_idx + 1], zs_rot[s_idx : e_idx + 1])
        ).astype(np.float32)
        if role not in ("face", "pre_relief"):
            _enforce_polyline_gouge_safe_with_rim(
                pts,
                z_interior_surface if rim_spec is not None else None,
                z_interior_surface,
                x0,
                y0,
                dx,
                rim_spec=rim_spec,
                rim_top_needs_cut=False,
            )
        chains.append(
            CutChain(
                role=role,
                points=pts,
                reversible=True,
                decimate=dec_flag,
                priority=2,
                pass_group=pass_group,
            )
        )
    return chains


def _generate_scanline_chains(
    z_cut_surface: np.ndarray,
    active_mask_grid: np.ndarray,
    grid: CoinGrid,
    stepover: float,
    angle_deg: float,
    role: ChainRole,
    r_limit: float,
    zig_zag: bool = True,
    rim_spec: Optional[AnalyticalRimSpec] = None,
    z_cl_guard: Optional[np.ndarray] = None,
    pass_group: int = 0,
    min_run_length: Optional[float] = None,
    reverse_dir: bool = False,
    z_cl_interior_guard: Optional[np.ndarray] = None,
    rim_top_needs_cut: bool = False,
) -> List[CutChain]:
    """
    Slice circular disk of radius `r_limit` with parallel lines rotated by `angle_deg`,
    extracting 3D cutting polylines where `active_mask_grid` is True.
    """
    if r_limit <= 0.15:
        return []
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    sample_ds = min(max(float(grid.dx), 0.02), 0.10)
    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)

    default_min_len = max(
        2.2 * sample_ds,
        min(1.0 * float(stepover), 0.15),
        0.12 if role == "rest_detail" else 0.0,
    )
    min_run_len = max(default_min_len, float(min_run_length)) if min_run_length is not None else default_min_len
    min_pts = max(2, int(math.ceil(min_run_len / max(sample_ds, 1e-5))) + 1)

    n_lines = max(1, int(math.floor((2.0 * r_limit) / stepover)) + 1)
    v_coords = np.linspace(-r_limit + 0.25 * stepover, r_limit - 0.25 * stepover, n_lines)
    if reverse_dir:
        v_coords = v_coords[::-1]

    chains: List[CutChain] = []
    flip = bool(reverse_dir)
    ny, nx = len(grid.ys), len(grid.xs)
    guard_grid = z_cl_guard if z_cl_guard is not None else z_cut_surface

    for v in v_coords:
        if abs(v) >= r_limit - 1e-4:
            continue
        half_u = math.sqrt(max(0.0, r_limit * r_limit - v * v))
        if (2.0 * half_u) < min_run_len:
            continue
        n_u = max(2, int(math.ceil((2.0 * half_u) / sample_ds)) + 1)
        u_vals = np.linspace(-half_u, half_u, n_u, dtype=np.float32)
        if (zig_zag and flip) or (not zig_zag and reverse_dir):
            u_vals = u_vals[::-1]
        flip = not flip

        xs = u_vals * ca - v * sa
        ys = u_vals * sa + v * ca

        jj = np.clip(np.round((xs - x0) / dx).astype(np.int32), 0, nx - 1)
        ii = np.clip(np.round((ys - y0) / dx).astype(np.int32), 0, ny - 1)
        active = active_mask_grid[ii, jj]
        if not np.any(active):
            continue

        runs = _extract_true_runs(active, min_pts=min_pts, close_gap_pts=1)
        if not runs:
            continue

        zs = _sample_grid_bilinear_vec(z_cut_surface, xs, ys, x0, y0, dx)
        if rim_spec is not None:
            zs = np.maximum(zs, evaluate_analytical_rim_cl(np.hypot(xs, ys), rim_spec)).astype(np.float32)

        for s_idx, e_idx in runs:
            if e_idx <= s_idx:
                continue
            run_len = float(abs(float(u_vals[e_idx]) - float(u_vals[s_idx])))
            if run_len < min_run_len - 1e-5:
                continue
            pts = np.column_stack((xs[s_idx : e_idx + 1], ys[s_idx : e_idx + 1], zs[s_idx : e_idx + 1])).astype(np.float32)
            _enforce_polyline_gouge_safe_with_rim(
                pts,
                z_cl_interior_guard,
                guard_grid,
                x0,
                y0,
                dx,
                rim_spec=rim_spec,
                rim_top_needs_cut=rim_top_needs_cut,
            )
            chains.append(
                CutChain(
                    role=role,
                    points=pts,
                    reversible=True,
                    decimate=True,
                    priority=0,
                    pass_group=pass_group,
                )
            )

    return chains


@numba.njit(cache=True)
def _nn_order_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    reversible: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    n = starts.shape[0]
    order = np.empty(n, dtype=np.int32)
    flips = np.zeros(n, dtype=np.bool_)
    used = np.zeros(n, dtype=np.uint8)

    order[0] = 0
    used[0] = 1
    cx = float(ends[0, 0])
    cy = float(ends[0, 1])

    for step in range(1, n):
        best_d = 1e30
        best_idx = 0
        best_flip = False
        for i in range(n):
            if used[i] != 0:
                continue
            dx0 = float(starts[i, 0]) - cx
            dy0 = float(starts[i, 1]) - cy
            d0 = dx0 * dx0 + dy0 * dy0
            if d0 < best_d:
                best_d = d0
                best_idx = i
                best_flip = False
            if reversible[i]:
                dx1 = float(ends[i, 0]) - cx
                dy1 = float(ends[i, 1]) - cy
                d1 = dx1 * dx1 + dy1 * dy1
                if d1 < best_d:
                    best_d = d1
                    best_idx = i
                    best_flip = True
        used[best_idx] = 1
        order[step] = best_idx
        flips[step] = best_flip
        if best_flip:
            cx = float(starts[best_idx, 0])
            cy = float(starts[best_idx, 1])
        else:
            cx = float(ends[best_idx, 0])
            cy = float(ends[best_idx, 1])

    return order, flips


@numba.njit(cache=True)
def _two_opt_chains_numba(
    starts: np.ndarray,
    ends: np.ndarray,
    reversible: np.ndarray,
    order: np.ndarray,
    flips: np.ndarray,
    max_iters: int,
    max_window: int,
) -> None:
    """
    Fast inline 2-opt (plus single-chain flip & 1-opt relocation for non-reversible chains)
    operating in-place on `(order, flips)` produced by `_nn_order_numba`.
    Strictly respects `reversible` flags and runs well under 100 ms per Z-level.
    """
    n = order.shape[0]
    if n <= 2:
        return

    sx = np.empty(n, dtype=np.float64)
    sy = np.empty(n, dtype=np.float64)
    ex = np.empty(n, dtype=np.float64)
    ey = np.empty(n, dtype=np.float64)
    rev = np.empty(n, dtype=np.bool_)
    nr_pref = np.empty(n + 1, dtype=np.int32)

    for k in range(n):
        idx = order[k]
        rev[k] = reversible[idx]
        if flips[k]:
            sx[k] = float(ends[idx, 0])
            sy[k] = float(ends[idx, 1])
            ex[k] = float(starts[idx, 0])
            ey[k] = float(starts[idx, 1])
        else:
            sx[k] = float(starts[idx, 0])
            sy[k] = float(starts[idx, 1])
            ex[k] = float(ends[idx, 0])
            ey[k] = float(ends[idx, 1])

    eps = 1e-6
    for _ in range(max_iters):
        improved = False

        # 1. Single-chain orientation flips
        for k in range(n):
            if not rev[k]:
                continue
            old_c = 0.0
            new_c = 0.0
            if k > 0:
                dx0 = sx[k] - ex[k - 1]
                dy0 = sy[k] - ey[k - 1]
                old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                dx1 = ex[k] - ex[k - 1]
                dy1 = ey[k] - ey[k - 1]
                new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
            if k < n - 1:
                dx0 = sx[k + 1] - ex[k]
                dy0 = sy[k + 1] - ey[k]
                old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                dx1 = sx[k + 1] - sx[k]
                dy1 = sy[k + 1] - sy[k]
                new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
            if new_c + eps < old_c:
                flips[k] = not flips[k]
                tx = sx[k]
                ty = sy[k]
                sx[k] = ex[k]
                sy[k] = ey[k]
                ex[k] = tx
                ey[k] = ty
                improved = True

        # Prefix count of non-reversible chains
        nr_pref[0] = 0
        for k in range(n):
            nr_pref[k + 1] = nr_pref[k] + (0 if rev[k] else 1)

        # 2. 2-opt segment reversals (reversible sub-sequences)
        for i in range(n - 1):
            j_end = i + max_window
            if j_end >= n:
                j_end = n - 1
            for j in range(i + 1, j_end + 1):
                if i == 0 and j == n - 1:
                    continue
                if nr_pref[j + 1] - nr_pref[i] != 0:
                    break  # Any larger j also includes this non-reversible chain
                old_c = 0.0
                new_c = 0.0
                if i > 0:
                    dx0 = sx[i] - ex[i - 1]
                    dy0 = sy[i] - ey[i - 1]
                    old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    dx1 = ex[j] - ex[i - 1]
                    dy1 = ey[j] - ey[i - 1]
                    new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
                if j < n - 1:
                    dx0 = sx[j + 1] - ex[j]
                    dy0 = sy[j + 1] - ey[j]
                    old_c += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    dx1 = sx[j + 1] - sx[i]
                    dy1 = sy[j + 1] - sy[i]
                    new_c += math.sqrt(dx1 * dx1 + dy1 * dy1)
                if new_c + eps < old_c:
                    a = i
                    b = j
                    while a < b:
                        to = order[a]
                        order[a] = order[b]
                        order[b] = to
                        fa = not flips[a]
                        fb = not flips[b]
                        flips[a] = fb
                        flips[b] = fa
                        sxa = sx[a]
                        sya = sy[a]
                        exa = ex[a]
                        eya = ey[a]
                        sxb = sx[b]
                        syb = sy[b]
                        exb = ex[b]
                        eyb = ey[b]
                        sx[a] = exb
                        sy[a] = eyb
                        ex[a] = sxb
                        ey[a] = syb
                        sx[b] = exa
                        sy[b] = eya
                        ex[b] = sxa
                        ey[b] = sya
                        a += 1
                        b -= 1
                    if a == b:
                        flips[a] = not flips[a]
                        tx = sx[a]
                        ty = sy[a]
                        sx[a] = ex[a]
                        sy[a] = ey[a]
                        ex[a] = tx
                        ey[a] = ty
                    improved = True

        # 3. 1-opt relocation pass when non-reversible chains are present
        if nr_pref[n] > 0:
            for i in range(n):
                rem_old = 0.0
                if i > 0:
                    dx0 = sx[i] - ex[i - 1]
                    dy0 = sy[i] - ey[i - 1]
                    rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)
                if i < n - 1:
                    dx0 = sx[i + 1] - ex[i]
                    dy0 = sy[i + 1] - ey[i]
                    rem_old += math.sqrt(dx0 * dx0 + dy0 * dy0)
                rem_new = 0.0
                if i > 0 and i < n - 1:
                    dx0 = sx[i + 1] - ex[i - 1]
                    dy0 = sy[i + 1] - ey[i - 1]
                    rem_new = math.sqrt(dx0 * dx0 + dy0 * dy0)
                rem_delta = rem_new - rem_old

                j_lo = i - max_window
                if j_lo < -1:
                    j_lo = -1
                j_hi = i + max_window
                if j_hi >= n:
                    j_hi = n - 1

                best_j = -2
                best_delta = -eps
                for j in range(j_lo, j_hi + 1):
                    if j == i or j == i - 1:
                        continue
                    ins_old = 0.0
                    if j >= 0 and j < n - 1:
                        dx0 = sx[j + 1] - ex[j]
                        dy0 = sy[j + 1] - ey[j]
                        ins_old = math.sqrt(dx0 * dx0 + dy0 * dy0)
                    ins_new = 0.0
                    if j >= 0:
                        dx0 = sx[i] - ex[j]
                        dy0 = sy[i] - ey[j]
                        ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    if j < n - 1:
                        dx0 = sx[j + 1] - ex[i]
                        dy0 = sy[j + 1] - ey[i]
                        ins_new += math.sqrt(dx0 * dx0 + dy0 * dy0)
                    delta = rem_delta + ins_new - ins_old
                    if delta < best_delta:
                        best_delta = delta
                        best_j = j

                if best_j != -2:
                    oi = order[i]
                    fi = flips[i]
                    ri = rev[i]
                    sxi = sx[i]
                    syi = sy[i]
                    exi = ex[i]
                    eyi = ey[i]
                    if best_j < i - 1:
                        pos = best_j + 1
                        for k in range(i, pos, -1):
                            order[k] = order[k - 1]
                            flips[k] = flips[k - 1]
                            rev[k] = rev[k - 1]
                            sx[k] = sx[k - 1]
                            sy[k] = sy[k - 1]
                            ex[k] = ex[k - 1]
                            ey[k] = ey[k - 1]
                    else:
                        pos = best_j
                        for k in range(i, pos):
                            order[k] = order[k + 1]
                            flips[k] = flips[k + 1]
                            rev[k] = rev[k + 1]
                            sx[k] = sx[k + 1]
                            sy[k] = sy[k + 1]
                            ex[k] = ex[k + 1]
                            ey[k] = ey[k + 1]
                    order[pos] = oi
                    flips[pos] = fi
                    rev[pos] = ri
                    sx[pos] = sxi
                    sy[pos] = syi
                    ex[pos] = exi
                    ey[pos] = eyi
                    improved = True

        if not improved:
            break


def _order_chains_nearest_neighbor(chains: List[CutChain]) -> List[CutChain]:
    """
    Greedy 2D nearest-neighbor chain ordering followed by a fast Numba 2-opt pass
    (respecting `reversible` flags and capped for < 100 ms per Z-level)
    to minimize non-cutting rapid hops across islands/lettering on a coin.
    """
    n = len(chains)
    if n <= 2:
        return chains

    starts = np.empty((n, 2), dtype=np.float32)
    ends = np.empty((n, 2), dtype=np.float32)
    reversible = np.empty(n, dtype=np.bool_)
    for i, c in enumerate(chains):
        starts[i, 0] = c.points[0, 0]
        starts[i, 1] = c.points[0, 1]
        ends[i, 0] = c.points[-1, 0]
        ends[i, 1] = c.points[-1, 1]
        reversible[i] = c.reversible

    order, flips = _nn_order_numba(starts, ends, reversible)
    if n >= 3:
        max_iters = 20 if n <= 400 else (8 if n <= 1200 else 4)
        max_window = n if n <= 400 else 256
        _two_opt_chains_numba(starts, ends, reversible, order, flips, max_iters, max_window)
    ordered: List[CutChain] = []
    for k in range(n):
        ch = chains[int(order[k])]
        if flips[k]:
            ch = CutChain(
                role=ch.role,
                points=ch.points[::-1].copy(),
                reversible=ch.reversible,
                decimate=ch.decimate,
                priority=ch.priority,
                pass_group=ch.pass_group,
                exempt_stock_prune=ch.exempt_stock_prune,
                feed_override=ch.feed_override,
            )
        ordered.append(ch)
    return ordered


def _chains_to_segments_array(chains: List[CutChain]) -> np.ndarray:
    segs = []
    for ch in chains:
        pts = ch.points
        if pts.shape[0] >= 2:
            s = np.hstack((pts[:-1], pts[1:]))
            segs.append(s)
    if not segs:
        return np.zeros((0, 6), dtype=np.float32)
    return np.vstack(segs).astype(np.float32)


def _prune_redundant_chains_against_stock(
    chains: List[CutChain],
    initial_stock: np.ndarray,
    grid: CoinGrid,
    tool: ToolDefinition,
    op: OperationParams,
    r_rim_contact: float = 0.0,
) -> List[CutChain]:
    """
    Intra-operation stock-aware redundant chain & micro-plunge filter:
    Simulates progressive material removal pass-by-pass (`pass_group`), stamping high-priority
    analytical rim circles (`priority=2`) and smooth cliff/fillet contours (`priority=1`) FIRST,
    then discarding any candidate chain whose actual remaining material removal against `sim_stock`
    is below `max(0.008, 0.6 * op.rest_threshold)`.
    """
    if not chains or op.strategy == StrategyType.CHAMFER_RIM:
        return chains

    # Fast-path: when every chain is exempt from stock pruning (e.g. Op 4's full-coin spiral
    # with 3.43M points, or priority>=2 rim/draft rings), skip building `sim_stock` and
    # skip `prune_and_stamp_chains_batch` completely while preserving exact pass_group order.
    if all((c.priority >= 2) or (c.priority == 1 and c.exempt_stock_prune) for c in chains):
        kept_fast: List[CutChain] = []
        idx_f = 0
        n_f = len(chains)
        while idx_f < n_f:
            grp_f = chains[idx_f].pass_group
            end_f = idx_f + 1
            while end_f < n_f and chains[end_f].pass_group == grp_f:
                end_f += 1
            grp_slice = chains[idx_f:end_f]
            idx_f = end_f
            kept_fast.extend(c for c in grp_slice if c.priority >= 2)
            kept_fast.extend(c for c in grp_slice if c.priority == 1 and c.points.shape[0] >= 2)
        return kept_fast

    x0, y0, dx_orig = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    s_sim = max(1, int(round(0.035 / max(dx_orig, 1e-4)))) if dx_orig < 0.022 else 1
    sim_stock = np.ascontiguousarray(initial_stock[::s_sim, ::s_sim], dtype=np.float32).copy()
    dx = dx_orig * s_sim

    def _to_sim_segs(pts_arr: np.ndarray) -> np.ndarray:
        p = _decimate_polyline_collinear(pts_arr, 0.0015, 0.0015) if pts_arr.shape[0] > 16 else pts_arr
        return np.hstack((p[:-1], p[1:])).astype(np.float32)

    eff_tool_d = (
        max(float(tool.tip_diameter), 0.25)
        if tool.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL)
        else float(tool.diameter)
    )
    short_len_limit = max(3.0 * float(op.stepover), 0.65 * eff_tool_d)
    min_remove_short = (
        0.004
        if op.strategy == StrategyType.FACE_TOP
        else max(0.008, 0.60 * float(op.rest_threshold))
    )
    min_remove_contour = max(0.004, 0.35 * float(op.rest_threshold))
    check_all_scanlines = op.strategy == StrategyType.REST_DETAIL or bool(op.skip_finished_areas)

    # Group consecutive chains by pass_group so multi-depth stepdown order is strictly preserved
    groups: List[Tuple[List[CutChain], List[CutChain], List[CutChain]]] = []
    idx = 0
    n_total = len(chains)
    while idx < n_total:
        grp = chains[idx].pass_group
        end_idx = idx + 1
        while end_idx < n_total and chains[end_idx].pass_group == grp:
            end_idx += 1
        grp_chains = chains[idx:end_idx]
        idx = end_idx
        groups.append(
            (
                [c for c in grp_chains if c.priority >= 2],
                [c for c in grp_chains if c.priority == 1],
                [c for c in grp_chains if c.priority <= 0],
            )
        )

    # Suffix flag: whether any later pass_group contains a non-exempt prunable chain.
    # When False, trailing exempt/unconditional chains never need to be stamped into `sim_stock`.
    n_groups = len(groups)
    has_prunable_after_group = [False] * n_groups
    any_later = False
    for g_idx in range(n_groups - 1, -1, -1):
        has_prunable_after_group[g_idx] = any_later
        _, g_mid1, g_low0 = groups[g_idx]
        if any((not c.exempt_stock_prune) and c.points.shape[0] >= 2 for c in g_mid1) or any(
            c.points.shape[0] >= 2 for c in g_low0
        ):
            any_later = True

    kept_all: List[CutChain] = []

    for g_idx, (high_2, mid_1, low_0) in enumerate(groups):
        later_needs_stock = has_prunable_after_group[g_idx]

        # Pre-classify low_0 (purely geometric, does not depend on sim_stock) so we know
        # whether any low_0 chain in this pass_group actually needs stock-pruning evaluation.
        long_interior: List[CutChain] = []
        short_or_rim: List[CutChain] = []
        valid_l0: List[CutChain] = []
        l0_thresh: List[float] = []
        if not check_all_scanlines:
            for ch in low_0:
                pts = ch.points
                if pts.shape[0] < 2:
                    continue
                xy_len = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
                if xy_len < 1e-4:
                    continue
                near_rim = False
                if r_rim_contact > 0.25:
                    max_r = float(np.hypot(pts[:, 0], pts[:, 1]).max())
                    near_rim = max_r >= (r_rim_contact - 1.5 * float(op.stepover))
                if (xy_len < short_len_limit) or near_rim:
                    short_or_rim.append(ch)
                else:
                    long_interior.append(ch)
            low0_needs_stock = bool(short_or_rim)
        else:
            tiny_len_cutoff = max(0.25, 3.0 * float(op.stepover))
            tiny_remove_req = max(min_remove_short, float(op.rest_threshold))
            for ch in low_0:
                if ch.points.shape[0] < 2:
                    continue
                xy_l = float(np.hypot(np.diff(ch.points[:, 0]), np.diff(ch.points[:, 1])).sum())
                if xy_l < 1e-4:
                    continue
                valid_l0.append(ch)
                l0_thresh.append(tiny_remove_req if xy_l < tiny_len_cutoff else min_remove_short)
            low0_needs_stock = bool(valid_l0)

        valid_m1 = [ch for ch in mid_1 if ch.points.shape[0] >= 2]
        last_non_exempt_m1 = max(
            (i_m for i_m, ch in enumerate(valid_m1) if not ch.exempt_stock_prune),
            default=-1,
        )
        mid1_needs_stock = last_non_exempt_m1 >= 0

        kept_high2: List[CutChain] = []
        if high_2:
            if mid1_needs_stock or low0_needs_stock or later_needs_stock:
                segs_h2 = (
                    np.vstack([_to_sim_segs(c.points) for c in high_2 if c.points.shape[0] >= 2])
                    if any(c.points.shape[0] >= 2 for c in high_2)
                    else np.zeros((0, 6), dtype=np.float32)
                )
                if segs_h2.shape[0] > 0:
                    stamp_toolpath_into_stock(sim_stock, segs_h2, x0, y0, dx, tool=tool)
            kept_high2.extend(high_2)

        kept_mid1: List[CutChain] = []
        if valid_m1:
            if not low0_needs_stock and not later_needs_stock:
                if last_non_exempt_m1 < 0:
                    # All mid_1 chains are exempt and no prunable chains follow: keep directly!
                    kept_mid1 = valid_m1
                else:
                    eval_m1 = valid_m1[: last_non_exempt_m1 + 1]
                    tail_exempt_m1 = valid_m1[last_non_exempt_m1 + 1 :]
                    m1_segs = [_to_sim_segs(ch.points) for ch in eval_m1]
                    m1_thresh = [0.0 if ch.exempt_stock_prune else min_remove_contour for ch in eval_m1]
                    keep_m1 = prune_and_stamp_chains_batch(sim_stock, m1_segs, m1_thresh, x0, y0, dx, tool=tool)
                    kept_mid1 = [ch for ch, kp in zip(eval_m1, keep_m1) if kp]
                    kept_mid1.extend(tail_exempt_m1)
            else:
                m1_segs = [_to_sim_segs(ch.points) for ch in valid_m1]
                m1_thresh = [0.0 if ch.exempt_stock_prune else min_remove_contour for ch in valid_m1]
                keep_m1 = prune_and_stamp_chains_batch(sim_stock, m1_segs, m1_thresh, x0, y0, dx, tool=tool)
                kept_mid1 = [ch for ch, kp in zip(valid_m1, keep_m1) if kp]

        kept_low0: List[CutChain] = []
        if not check_all_scanlines:
            if long_interior:
                if short_or_rim or later_needs_stock:
                    segs_long = np.vstack([_to_sim_segs(c.points) for c in long_interior])
                    if segs_long.shape[0] > 0:
                        stamp_toolpath_into_stock(sim_stock, segs_long, x0, y0, dx, tool=tool)
                kept_low0.extend(long_interior)

            if short_or_rim:
                sr_segs = [_to_sim_segs(c.points) for c in short_or_rim]
                sr_thresh = [min_remove_short] * len(short_or_rim)
                keep_sr = prune_and_stamp_chains_batch(sim_stock, sr_segs, sr_thresh, x0, y0, dx, tool=tool)
                kept_low0.extend([ch for ch, kp in zip(short_or_rim, keep_sr) if kp])
        else:
            if valid_l0:
                l0_segs = [_to_sim_segs(ch.points) for ch in valid_l0]
                keep_l0 = prune_and_stamp_chains_batch(sim_stock, l0_segs, l0_thresh, x0, y0, dx, tool=tool)
                kept_low0 = [ch for ch, kp in zip(valid_l0, keep_l0) if kp]

        if len(kept_low0) > 2 and check_all_scanlines:
            kept_low0 = _order_chains_nearest_neighbor(kept_low0)

        kept_all.extend(kept_high2)
        kept_all.extend(kept_mid1)
        kept_all.extend(kept_low0)

    return kept_all


def _generate_smart_prerelief_passes(
    z_cl: np.ndarray,
    contact_initial: np.ndarray,
    planning_stock: np.ndarray,
    phys_kernel: ToolKernel,
    tool: ToolDefinition,
    grid: CoinGrid,
    op: OperationParams,
    tool_diameter: float,
    r_limit: float,
    z_cl_interior: Optional[np.ndarray] = None,
    rim_spec: Optional[AnalyticalRimSpec] = None,
    r_rim_contact: Optional[float] = None,
    reverse_dir: bool = False,
    outside_in: bool = False,
    skip_finished: bool = False,
    rim_top_needs_cut: bool = False,
    adaptive_tiles: bool = False,
) -> Tuple[List[CutChain], int]:
    """
    Stock-Aware Progressive Multi-Depth Pre-Relief:
    Uses exact initial 3D tool-stock contact surface `contact_initial` against `z_cl`.
    Emits analytical circular rim passes and smooth cliff contours FIRST at each progressive
    depth before interior scanlines so pre-relief never pokes redundant chord plunges into walls.
    """
    x0_full, y0_full, dx_full = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    s_pre = max(1, int(round(0.03 / max(dx_full, 1e-4)))) if dx_full < 0.022 else 1
    if s_pre > 1:
        grid_w = _make_strided_grid(grid, s_pre)
        z_cl_w = np.ascontiguousarray(z_cl[::s_pre, ::s_pre], dtype=np.float32)
        contact_w = np.ascontiguousarray(contact_initial[::s_pre, ::s_pre], dtype=np.float32)
        z_int_w = (
            np.ascontiguousarray(z_cl_interior[::s_pre, ::s_pre], dtype=np.float32)
            if z_cl_interior is not None
            else None
        )
        pre_stock = np.ascontiguousarray(planning_stock[::s_pre, ::s_pre], dtype=np.float32).copy()
        pre_phys_kernel = build_tool_kernel(
            tool=tool, dx=float(grid_w.dx), radial_allowance=0.0, max_active_depth=2.5
        )
    else:
        grid_w = grid
        z_cl_w = z_cl
        contact_w = contact_initial
        z_int_w = z_cl_interior
        pre_stock = planning_stock.copy()
        pre_phys_kernel = phys_kernel

    dx_pre_init = float(grid_w.dx)
    if rim_spec is not None and r_rim_contact is not None and not rim_top_needs_cut:
        r_wall_cut = max(2.5 * dx_pre_init, float(rim_spec.r_inner) - float(op.stock_to_leave_xy))
        pre_stock = _build_smooth_interior_target_z(pre_stock, grid_w, r_wall_cut)
        r_contact_cut = max(2.5 * dx_pre_init, float(r_rim_contact) - 0.75 * dx_pre_init)
        contact_w = _build_smooth_interior_target_z(contact_w, grid_w, r_contact_cut)

    overload = (contact_w - z_cl_w).astype(np.float32)
    valid_mask = grid_w.cut_mask & (z_cl_w < -1e-4)
    if rim_spec is not None and r_rim_contact is not None and not rim_top_needs_cut:
        valid_mask = valid_mask & (grid_w.radius_map <= (float(r_rim_contact) + 0.5 * dx_pre_init))
    if not np.any(valid_mask):
        return [], 0

    tol = max(0.015, 0.10 * float(op.max_stepdown))
    max_ov = float(overload[valid_mask].max())
    if max_ov <= float(op.max_stepdown) + tol:
        return [], 0

    n_total_steps = int(math.ceil((max_ov - tol) / float(op.max_stepdown)))
    n_pre_passes = max(0, min(n_total_steps - 1, 30))

    all_pre_chains: List[CutChain] = []
    passes_emitted = 0
    base_r_scan = min(r_limit, r_rim_contact) if r_rim_contact is not None else r_limit
    base_z_for_step = z_int_w if (z_int_w is not None and rim_spec is not None) else z_cl_w
    x0, y0, dx_pre = float(grid_w.xs[0]), float(grid_w.ys[0]), float(grid_w.dx)
    stride_ms = max(1, int(round(0.025 / max(dx_pre, 1e-4))))
    pre_stepover = max(float(op.stepover), min(0.45 * float(tool_diameter), 1.8 * float(op.stepover)))

    use_adaptive_collar = False
    if (
        skip_finished
        and rim_spec is not None
        and r_rim_contact is not None
        and r_rim_contact > 0.25
        and not rim_top_needs_cut
    ):
        r_probe_in = max(0.30, r_rim_contact - 1.35)
        if r_probe_in < r_rim_contact - 0.15:
            th_p = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False, dtype=np.float32)
            ov_in = _sample_grid_bilinear_vec(
                overload,
                np.float32(r_probe_in) * np.cos(th_p),
                np.float32(r_probe_in) * np.sin(th_p),
                x0,
                y0,
                dx_pre,
            )
            use_adaptive_collar = float((ov_in > (float(op.max_stepdown) + tol)).mean()) < 0.80

    if use_adaptive_collar:
        ring_step_pre = min(0.80 * pre_stepover, max(0.04, 0.38 * float(tool_diameter)))
        max_collar_pre = min(24, max(4, int(math.ceil(1.30 / max(ring_step_pre, 0.02))) + 1))
    else:
        ring_step_pre = 0.85 * pre_stepover
        max_collar_pre = 2

    rem_tol = max(0.022, 0.25 * float(op.max_stepdown))

    for p in range(1, n_pre_passes + 1):
        pass_grp = -100 + p
        threshold_p = p * float(op.max_stepdown) + tol
        overloaded_mask = valid_mask & (overload > threshold_p)
        if not np.any(overloaded_mask):
            if p == 1:
                overloaded_mask = valid_mask & (overload > (float(op.max_stepdown) + tol))
            if not np.any(overloaded_mask):
                break

        z_step_surface = np.maximum(
            base_z_for_step,
            contact_w - np.float32(p * float(op.max_stepdown)),
        ).astype(np.float32)

        pass_chains: List[CutChain] = []
        r_scan_p = base_r_scan

        # 1. Adaptive concentric circular rim collar FIRST
        all_full_rings = True
        if rim_spec is not None and r_rim_contact is not None and r_rim_contact > 0.25:
            r_innermost_pre: Optional[float] = None
            r_clear_stop: Optional[float] = None
            had_active_pre = False
            if outside_in:
                cur_ang_pre = 0.0
                for k_pre in range(max_collar_pre):
                    r_kp = r_rim_contact - k_pre * ring_step_pre
                    if r_kp <= 0.25:
                        break
                    ring_pre = _generate_circular_rim_chains(
                        r_ring=r_kp,
                        z_interior_surface=base_z_for_step,
                        grid=grid_w,
                        role="pre_relief",
                        rim_spec=rim_spec,
                        min_diff_threshold=threshold_p,
                        start_angle_rad=cur_ang_pre,
                        pass_group=pass_grp,
                        r_outer_probe_max=r_rim_contact,
                        reverse_dir=reverse_dir,
                        ring_contact_grid=contact_w,
                        stepdown_drop=float(p * float(op.max_stepdown)),
                    )
                    if not ring_pre:
                        if use_adaptive_collar:
                            if had_active_pre:
                                r_clear_stop = r_kp
                                break
                            if k_pre >= 2:
                                break
                        continue
                    had_active_pre = True
                    pass_chains.extend(ring_pre)
                    cur_ang_pre = math.atan2(
                        float(ring_pre[-1].points[-1, 1]),
                        float(ring_pre[-1].points[-1, 0]),
                    )
                    segs_r = _chains_to_segments_array(ring_pre)
                    if segs_r.shape[0] > 0:
                        stamp_toolpath_into_stock(pre_stock, segs_r, x0, y0, dx_pre, tool=tool)
                    if len(ring_pre) == 1 and not ring_pre[0].reversible:
                        r_innermost_pre = r_kp if r_innermost_pre is None else min(r_innermost_pre, r_kp)
                    else:
                        all_full_rings = False
            else:
                discovered_radii: List[float] = []
                for k_pre in range(max_collar_pre):
                    r_kp = r_rim_contact - k_pre * ring_step_pre
                    if r_kp <= 0.25:
                        break
                    probe_pre = _generate_circular_rim_chains(
                        r_ring=r_kp,
                        z_interior_surface=base_z_for_step,
                        grid=grid_w,
                        role="pre_relief",
                        rim_spec=rim_spec,
                        min_diff_threshold=threshold_p,
                        start_angle_rad=0.0,
                        pass_group=pass_grp,
                        r_outer_probe_max=r_rim_contact,
                        reverse_dir=reverse_dir,
                        ring_contact_grid=contact_w,
                        stepdown_drop=float(p * float(op.max_stepdown)),
                    )
                    if not probe_pre:
                        if use_adaptive_collar:
                            if had_active_pre:
                                r_clear_stop = r_kp
                                break
                            if k_pre >= 2:
                                break
                        continue
                    had_active_pre = True
                    discovered_radii.append(r_kp)
                cur_ang_pre = 0.0
                for r_kp in reversed(discovered_radii):
                    ring_pre = _generate_circular_rim_chains(
                        r_ring=r_kp,
                        z_interior_surface=base_z_for_step,
                        grid=grid_w,
                        role="pre_relief",
                        rim_spec=rim_spec,
                        min_diff_threshold=threshold_p,
                        start_angle_rad=cur_ang_pre,
                        pass_group=pass_grp,
                        r_outer_probe_max=r_rim_contact,
                        reverse_dir=reverse_dir,
                        ring_contact_grid=contact_w,
                        stepdown_drop=float(p * float(op.max_stepdown)),
                    )
                    if not ring_pre:
                        continue
                    pass_chains.extend(ring_pre)
                    cur_ang_pre = math.atan2(
                        float(ring_pre[-1].points[-1, 1]),
                        float(ring_pre[-1].points[-1, 0]),
                    )
                    segs_r = _chains_to_segments_array(ring_pre)
                    if segs_r.shape[0] > 0:
                        stamp_toolpath_into_stock(pre_stock, segs_r, x0, y0, dx_pre, tool=tool)
                    if len(ring_pre) == 1 and not ring_pre[0].reversible:
                        r_innermost_pre = r_kp if r_innermost_pre is None else min(r_innermost_pre, r_kp)
                    else:
                        all_full_rings = False

            if r_innermost_pre is not None:
                r_scan_p = max(0.2, r_innermost_pre - 0.55 * pre_stepover)
                if use_adaptive_collar and all_full_rings and r_clear_stop is not None:
                    r_scan_p = min(r_scan_p, max(0.2, r_clear_stop))

        # Fast-exit when full circular rim collar cleared the entire overloaded annulus and no interior
        # pixels inside `r_scan_p` are overloaded; recompute `contact_p` before `wall_pre` only when partial
        # rim arcs were emitted so `compute_surface_contact_z` runs at most once per pass!
        contact_p: Optional[np.ndarray] = None
        if pass_chains:
            if all_full_rings and not np.any(overloaded_mask & (grid_w.radius_map <= r_scan_p)):
                all_pre_chains.extend(pass_chains)
                passes_emitted += 1
                continue
            contact_p = compute_surface_contact_z(
                pre_stock,
                pre_phys_kernel.di,
                pre_phys_kernel.dj,
                pre_phys_kernel.dz,
                adaptive_tiles=adaptive_tiles,
            )
            if not np.any(overloaded_mask & ((contact_p - z_step_surface) > rem_tol)):
                all_pre_chains.extend(pass_chains)
                passes_emitted += 1
                continue

        overload_for_wall = (
            np.minimum(
                overload,
                (contact_p - z_step_surface) + np.float32(p * float(op.max_stepdown)),
            ).astype(np.float32)
            if contact_p is not None
            else overload
        )

        # 2. Single smooth boundary contour along remaining overloaded pocket/crevice perimeters
        wall_pre = _extract_smooth_isocontours(
            field=overload_for_wall,
            level=float(threshold_p),
            z_surface=z_step_surface,
            z_cl_guard=z_cl_w,
            grid=grid_w,
            role="pre_relief",
            r_max=max(0.2, r_scan_p - 0.10 * pre_stepover),
            stepover=pre_stepover,
            rim_spec=rim_spec,
            active_region_mask=None,
            z_floor=None,
            outward_shift=-0.20 * min(pre_stepover, 0.5 * float(tool_diameter)),
            smooth_field_before_ms=True,
            symmetric_cliff_band=False,
            stride=stride_ms,
            pass_group=pass_grp,
            priority=1,
            reverse_dir=reverse_dir,
            z_cl_interior_guard=z_int_w,
            rim_top_needs_cut=rim_top_needs_cut,
        )
        if wall_pre:
            pass_chains.extend(wall_pre)
            segs_w = _chains_to_segments_array(wall_pre)
            if segs_w.shape[0] > 0:
                stamp_toolpath_into_stock(pre_stock, segs_w, x0, y0, dx_pre, tool=tool)
                contact_p = compute_surface_contact_z(
                    pre_stock,
                    pre_phys_kernel.di,
                    pre_phys_kernel.dj,
                    pre_phys_kernel.dz,
                    adaptive_tiles=adaptive_tiles,
                )

        # 3. Clear remaining overloaded interior pockets after collar/cliff contours
        if pass_chains:
            if contact_p is None:
                contact_p = compute_surface_contact_z(
                    pre_stock,
                    pre_phys_kernel.di,
                    pre_phys_kernel.dj,
                    pre_phys_kernel.dz,
                    adaptive_tiles=adaptive_tiles,
                )
            rem_overloaded = overloaded_mask & ((contact_p - z_step_surface) > rem_tol)
            if not np.any(rem_overloaded):
                all_pre_chains.extend(pass_chains)
                passes_emitted += 1
                continue
            if rem_overloaded.size > 400_000:
                active_mask = (_van_herk_box_max_2d(rem_overloaded.astype(np.float32), 1) > 0.5) & grid_w.cut_mask
            else:
                active_mask = binary_dilation(rem_overloaded, iterations=1) & grid_w.cut_mask
        else:
            if overloaded_mask.size > 400_000:
                active_mask = (_van_herk_box_max_2d(overloaded_mask.astype(np.float32), 1) > 0.5) & grid_w.cut_mask
            else:
                active_mask = binary_dilation(overloaded_mask, iterations=1) & grid_w.cut_mask

        ang = (float(op.raster_angle_deg) + 45.0 * ((p - 1) % 2)) % 180.0
        scan_pre = _generate_scanline_chains(
            z_cut_surface=z_step_surface,
            active_mask_grid=active_mask,
            grid=grid_w,
            stepover=pre_stepover,
            angle_deg=ang,
            role="pre_relief",
            r_limit=r_scan_p,
            zig_zag=True,
            rim_spec=rim_spec,
            z_cl_guard=z_cl_w,
            pass_group=pass_grp,
            min_run_length=max(0.45, 1.5 * pre_stepover),
            reverse_dir=reverse_dir,
            z_cl_interior_guard=z_int_w,
            rim_top_needs_cut=rim_top_needs_cut,
        )
        if scan_pre:
            scan_pre = _order_chains_nearest_neighbor(scan_pre)
            segs_s = _chains_to_segments_array(scan_pre)
            if segs_s.shape[0] > 0:
                stamp_toolpath_into_stock(pre_stock, segs_s, x0, y0, dx_pre, tool=tool)
            pass_chains.extend(scan_pre)

        if not pass_chains:
            continue

        all_pre_chains.extend(pass_chains)
        passes_emitted += 1

    if all_pre_chains:
        z_cl_guard_full = (
            z_cl
            if (z_cl.dtype == np.float32 and z_cl.flags.c_contiguous)
            else np.ascontiguousarray(z_cl, dtype=np.float32)
        )
        for ch in all_pre_chains:
            _enforce_polyline_gouge_safe_with_rim(
                ch.points,
                z_cl_interior,
                z_cl_guard_full,
                x0_full,
                y0_full,
                dx_full,
                rim_spec=rim_spec,
                rim_top_needs_cut=rim_top_needs_cut,
            )

    return all_pre_chains, passes_emitted


@numba.njit(cache=True)
def _build_spiral_thetas_numba(theta_max: float, b: float, stepover: float, sample_ds: float) -> np.ndarray:
    est_n = int(math.ceil((0.5 * b * theta_max * theta_max + r_floor_est(stepover) * theta_max) / max(sample_ds, 1e-5))) + 64
    buf = np.empty(max(est_n, 64), dtype=np.float32)
    buf[0] = np.float32(0.0)
    count = 1
    th = 0.0
    min_r = 0.25 * stepover
    while th < theta_max:
        r_curr = b * th
        if r_curr < min_r:
            r_curr = min_r
        d_th = sample_ds / r_curr
        if d_th > 0.25:
            d_th = 0.25
        th = th + d_th
        if th > theta_max:
            th = theta_max
        if count >= buf.shape[0]:
            new_buf = np.empty(buf.shape[0] * 2, dtype=np.float32)
            new_buf[:count] = buf[:count]
            buf = new_buf
        buf[count] = np.float32(th)
        count += 1
    return buf[:count]


@numba.njit(cache=True)
def r_floor_est(stepover: float) -> float:
    return 0.25 * stepover


def _build_flat_ring_chain(
    r_ring: float,
    z_val: float,
    grid: CoinGrid,
    reverse_dir: bool,
    pass_group: int,
    overlap_deg: float = 15.0,
    start_angle_rad: float = 0.0,
) -> Optional[CutChain]:
    """Build a pristine flat constant-Z circular ring chain at radius `r_ring`."""
    if r_ring < 0.02:
        return None
    chord_target = max(0.06, min(float(grid.dx) * 1.5, 0.14))
    n_seg = max(72, min(720, int(math.ceil((2.0 * math.pi * r_ring) / chord_target))))
    total_ang = 2.0 * math.pi + math.radians(max(0.0, float(overlap_deg)))
    n_pts = max(n_seg, int(round(n_seg * (total_ang / (2.0 * math.pi)))))
    dir_sign = -1.0 if reverse_dir else 1.0
    thetas = float(start_angle_rad) + dir_sign * np.linspace(0.0, total_ang, n_pts + 1, dtype=np.float64)
    xs = (float(r_ring) * np.cos(thetas)).astype(np.float32)
    ys = (float(r_ring) * np.sin(thetas)).astype(np.float32)
    zs = np.full(xs.shape, np.float32(z_val), dtype=np.float32)
    pts = np.column_stack((xs, ys, zs)).astype(np.float32)
    return CutChain(
        role="face",
        points=pts,
        reversible=False,
        decimate=False,
        priority=2,
        pass_group=pass_group,
        exempt_stock_prune=True,
    )


def _build_flat_spiral_chain(
    r_start: float,
    r_end: float,
    stepover: float,
    z_val: float,
    grid: CoinGrid,
    outside_in: bool,
    reverse_dir: bool,
    pass_group: int,
    include_outer_ring: bool = True,
    start_angle_rad: float = 0.0,
) -> Optional[CutChain]:
    """Build a continuous flat constant-Z Archimedean spiral across `[r_start, r_end]`."""
    r_s = max(0.0, float(r_start))
    r_e = max(r_s, float(r_end))
    if r_e <= 0.02:
        return None
    if (r_e - r_s) <= 1e-4:
        return _build_flat_ring_chain(
            r_ring=r_e,
            z_val=z_val,
            grid=grid,
            reverse_dir=reverse_dir,
            pass_group=pass_group,
            overlap_deg=15.0,
            start_angle_rad=start_angle_rad,
        )

    b = max(float(stepover), 1e-4) / (2.0 * math.pi)
    theta_start = r_s / b
    theta_end = r_e / b
    sample_ds = min(max(float(grid.dx), 0.03), 0.12)
    min_r = max(0.05, 0.25 * float(stepover))

    r_list: List[float] = [r_s]
    th_list: List[float] = [theta_start]
    th = theta_start
    while th < theta_end:
        r_curr = max(b * th, min_r)
        d_th = min(sample_ds / r_curr, 0.15)
        th = min(th + d_th, theta_end)
        r_list.append(b * th)
        th_list.append(th)

    if include_outer_ring and r_e > 0.02:
        chord_target = max(0.06, min(float(grid.dx) * 1.5, 0.14))
        n_close = max(48, min(720, int(math.ceil((2.0 * math.pi * r_e) / chord_target))))
        for k in range(1, n_close + 1):
            th_c = theta_end + (2.0 * math.pi) * (k / n_close)
            r_list.append(r_e)
            th_list.append(th_c)

    r_arr = np.asarray(r_list, dtype=np.float64)
    th_arr = np.asarray(th_list, dtype=np.float64)
    if outside_in:
        r_arr = r_arr[::-1]
        th_arr = th_arr[::-1]

    ang_sign = -1.0 if reverse_dir else 1.0
    ang = float(start_angle_rad) + ang_sign * th_arr
    xs = (r_arr * np.cos(ang)).astype(np.float32)
    ys = (r_arr * np.sin(ang)).astype(np.float32)
    zs = np.full(xs.shape, np.float32(z_val), dtype=np.float32)
    pts = np.column_stack((xs, ys, zs)).astype(np.float32)
    return CutChain(
        role="face",
        points=pts,
        reversible=False,
        decimate=True,
        priority=1,
        pass_group=pass_group,
        exempt_stock_prune=True,
    )


def _generate_spiral_chains(
    z_cl: np.ndarray,
    active_mask_grid: Optional[np.ndarray],
    grid: CoinGrid,
    stepover: float,
    outside_in: bool,
    r_limit: float,
    role: ChainRole = "finish",
    rim_spec: Optional[AnalyticalRimSpec] = None,
    z_cl_guard: Optional[np.ndarray] = None,
    pass_group: int = 0,
    reverse_dir: bool = False,
    z_cl_interior_guard: Optional[np.ndarray] = None,
    rim_top_needs_cut: bool = False,
) -> List[CutChain]:
    """Generate continuous Archimedean spiral `r = b * theta` across circular coin face."""
    if r_limit <= 0.15:
        return []
    b = float(stepover) / (2.0 * math.pi)
    theta_max = r_limit / max(b, 1e-6)
    sample_ds = min(max(float(grid.dx), 0.02), 0.10)

    th_arr = _build_spiral_thetas_numba(float(theta_max), float(b), float(stepover), float(sample_ds))
    if outside_in:
        th_arr = th_arr[::-1].copy()

    rr = b * th_arr
    ang_sign = np.float32(-1.0 if reverse_dir else 1.0)
    ang_arr = ang_sign * th_arr
    xs = rr * np.cos(ang_arr)
    ys = rr * np.sin(ang_arr)
    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    zs = _sample_grid_bilinear_vec(z_cl, xs, ys, x0, y0, dx)
    if rim_spec is not None:
        zs = np.maximum(zs, evaluate_analytical_rim_cl(rr, rim_spec)).astype(np.float32)

    guard_grid = z_cl_guard if z_cl_guard is not None else z_cl

    if active_mask_grid is None:
        pts = np.column_stack((xs, ys, zs)).astype(np.float32)
        _enforce_polyline_gouge_safe_with_rim(
            pts,
            z_cl_interior_guard,
            guard_grid,
            x0,
            y0,
            dx,
            rim_spec=rim_spec,
            rim_top_needs_cut=rim_top_needs_cut,
        )
        return [
            CutChain(
                role=role,
                points=pts,
                reversible=False,
                decimate=True,
                priority=1,
                pass_group=pass_group,
                exempt_stock_prune=(pts.shape[0] >= 500),
            )
        ]

    min_run_len = max(1.8 * sample_ds, min(0.45 * float(stepover), 0.14))
    min_pts = max(2, int(math.ceil(min_run_len / max(sample_ds, 1e-5))) + 1)

    jj = np.clip(np.round((xs - x0) / dx).astype(np.int32), 0, len(grid.xs) - 1)
    ii = np.clip(np.round((ys - y0) / dx).astype(np.int32), 0, len(grid.ys) - 1)
    active = active_mask_grid[ii, jj]
    chains: List[CutChain] = []
    for s_idx, e_idx in _extract_true_runs(active, min_pts=min_pts, close_gap_pts=1):
        pts = np.column_stack((xs[s_idx : e_idx + 1], ys[s_idx : e_idx + 1], zs[s_idx : e_idx + 1])).astype(np.float32)
        if pts.shape[0] >= 2:
            _enforce_polyline_gouge_safe_with_rim(
                pts,
                z_cl_interior_guard,
                guard_grid,
                x0,
                y0,
                dx,
                rim_spec=rim_spec,
                rim_top_needs_cut=rim_top_needs_cut,
            )
            chains.append(
                CutChain(
                    role=role,
                    points=pts,
                    reversible=False,
                    decimate=True,
                    priority=0,
                    pass_group=pass_group,
                )
            )
    return chains


def _point_in_polar_area_mask(
    x: float,
    y: float,
    r_min: Optional[float],
    r_max: Optional[float],
    a_min_deg: Optional[float],
    a_max_deg: Optional[float],
) -> bool:
    """Return True if (x, y) lies inside the optional polar radius/angle mask."""
    r = math.hypot(x, y)
    if r_min is not None and r < float(r_min) - 1e-6:
        return False
    if r_max is not None and r > float(r_max) + 1e-6:
        return False
    if a_min_deg is not None or a_max_deg is not None:
        theta_deg = math.degrees(math.atan2(y, x)) % 360.0
        if a_min_deg is not None and a_max_deg is not None:
            a_min = float(a_min_deg) % 360.0
            a_max = float(a_max_deg) % 360.0
            if abs((a_max - a_min) % 360.0) < 1e-6 and float(a_max_deg) != float(a_min_deg):
                pass  # Full circle (e.g. 0..360 or -180..180)
            elif a_min <= a_max:
                if not (a_min - 1e-5 <= theta_deg <= a_max + 1e-5):
                    return False
            else:
                # Wrap-around sector (e.g. 315..45)
                if not (theta_deg >= a_min - 1e-5 or theta_deg <= a_max + 1e-5):
                    return False
        elif a_min_deg is not None:
            a_min = float(a_min_deg) % 360.0
            if theta_deg < a_min - 1e-5:
                return False
        else:
            a_max = float(a_max_deg) % 360.0
            if theta_deg > a_max + 1e-5:
                return False
    return True


def _point_in_cartesian_area_mask(
    x: float,
    y: float,
    x_min: Optional[float],
    x_max: Optional[float],
    y_min: Optional[float],
    y_max: Optional[float],
) -> bool:
    """Return True if (x, y) lies inside the optional Cartesian X/Y mask."""
    return (
        (x_min is None or x >= float(x_min) - 1e-6)
        and (x_max is None or x <= float(x_max) + 1e-6)
        and (y_min is None or y >= float(y_min) - 1e-6)
        and (y_max is None or y <= float(y_max) + 1e-6)
    )


def _clip_chains_to_polar_area_mask(
    chains: List[CutChain],
    op: OperationParams,
) -> List[CutChain]:
    """Clip CutChains at segment level to the operation's polar or Cartesian area mask."""
    if not getattr(op, "area_mask_enabled", False):
        return chains
    mode = getattr(op, "area_mask_mode", "polar")
    if mode == "cartesian":
        x_min = getattr(op, "area_mask_x_min", None)
        x_max = getattr(op, "area_mask_x_max", None)
        y_min = getattr(op, "area_mask_y_min", None)
        y_max = getattr(op, "area_mask_y_max", None)
        if x_min is None and x_max is None and y_min is None and y_max is None:
            return chains

        def _inside(px: float, py: float) -> bool:
            return _point_in_cartesian_area_mask(px, py, x_min, x_max, y_min, y_max)
    else:
        r_min = getattr(op, "area_mask_r_min", None)
        r_max = getattr(op, "area_mask_r_max", None)
        a_min_deg = getattr(op, "area_mask_angle_min_deg", None)
        a_max_deg = getattr(op, "area_mask_angle_max_deg", None)
        if r_min is None and r_max is None and a_min_deg is None and a_max_deg is None:
            return chains

        def _inside(px: float, py: float) -> bool:
            return _point_in_polar_area_mask(px, py, r_min, r_max, a_min_deg, a_max_deg)

    def _bisect_crossing(
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p0_inside: bool,
    ) -> Tuple[float, float, float]:
        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            mx = p0[0] + mid * (p1[0] - p0[0])
            my = p0[1] + mid * (p1[1] - p0[1])
            if _inside(mx, my) == p0_inside:
                lo = mid
            else:
                hi = mid
        t = lo if p0_inside else hi
        return (
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
            p0[2] + t * (p1[2] - p0[2]),
        )

    out_chains: List[CutChain] = []
    for ch in chains:
        pts = ch.points
        if pts.shape[0] < 2:
            continue
        was_closed = bool(
            math.hypot(float(pts[0, 0] - pts[-1, 0]), float(pts[0, 1] - pts[-1, 1])) < 1e-4
        )
        ch_out: List[CutChain] = []
        current_pts: List[Tuple[float, float, float]] = []

        def _append_pt(pt: Tuple[float, float, float]) -> None:
            if current_pts:
                lx, ly, lz = current_pts[-1]
                if (pt[0] - lx) ** 2 + (pt[1] - ly) ** 2 + (pt[2] - lz) ** 2 < 1e-12:
                    return
            current_pts.append(pt)

        def _flush_chain() -> None:
            if len(current_pts) >= 2:
                ch_out.append(
                    CutChain(
                        role=ch.role,
                        points=np.asarray(current_pts, dtype=np.float32),
                        reversible=ch.reversible,
                        decimate=ch.decimate,
                        priority=ch.priority,
                        pass_group=ch.pass_group,
                        exempt_stock_prune=ch.exempt_stock_prune,
                        feed_override=ch.feed_override,
                    )
                )
            current_pts.clear()

        for k in range(pts.shape[0] - 1):
            x0_s, y0_s, z0_s = float(pts[k, 0]), float(pts[k, 1]), float(pts[k, 2])
            x1_s, y1_s, z1_s = float(pts[k + 1, 0]), float(pts[k + 1, 1]), float(pts[k + 1, 2])
            dx_s = x1_s - x0_s
            dy_s = y1_s - y0_s
            dz_s = z1_s - z0_s
            seg_len = math.hypot(dx_s, dy_s)
            n_sub = max(1, int(math.ceil(seg_len / 0.05))) if seg_len > 1e-9 else 1

            prev_pt = (x0_s, y0_s, z0_s)
            prev_in = _inside(x0_s, y0_s)
            for i in range(1, n_sub + 1):
                t = i / n_sub
                cur_pt = (x0_s + t * dx_s, y0_s + t * dy_s, z0_s + t * dz_s)
                cur_in = _inside(cur_pt[0], cur_pt[1])
                if prev_in and cur_in:
                    if not current_pts:
                        _append_pt(prev_pt)
                    if i == n_sub:
                        _append_pt(cur_pt)
                elif prev_in and not cur_in:
                    if not current_pts:
                        _append_pt(prev_pt)
                    _append_pt(_bisect_crossing(prev_pt, cur_pt, True))
                    _flush_chain()
                elif not prev_in and cur_in:
                    _append_pt(_bisect_crossing(prev_pt, cur_pt, False))
                    if i == n_sub:
                        _append_pt(cur_pt)
                prev_pt = cur_pt
                prev_in = cur_in

        _flush_chain()
        if was_closed and len(ch_out) >= 2:
            p_start = ch_out[0].points[0]
            p_end = ch_out[-1].points[-1]
            if math.hypot(float(p_start[0] - p_end[0]), float(p_start[1] - p_end[1])) < 1e-4:
                merged_pts = np.vstack([ch_out[-1].points, ch_out[0].points[1:]])
                ch_out[0] = CutChain(
                    role=ch_out[0].role,
                    points=merged_pts,
                    reversible=ch_out[0].reversible,
                    decimate=ch_out[0].decimate,
                    priority=ch_out[0].priority,
                    pass_group=ch_out[0].pass_group,
                    exempt_stock_prune=ch_out[0].exempt_stock_prune,
                    feed_override=ch_out[0].feed_override,
                )
                ch_out.pop()
        out_chains.extend(ch_out)

    return out_chains


def _link_chains_into_moves_soa(
    chains: List[CutChain],
    contact_z_before_op: np.ndarray,
    z_cl: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    op: OperationParams,
    z_cl_interior: Optional[np.ndarray] = None,
    rim_spec: Optional[AnalyticalRimSpec] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Smart Stock-Aware Gouge-Free Linker (SoA NumPy output):
    Returns `(move_xyz: (N, 3) float32, move_kind: (N,) uint8, move_role: (N,) uint8, move_feed: Optional[(N,) float32])`
    without allocating millions of Python `ToolpathMove` objects.
    """
    if not chains:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            None,
        )

    safe_z = float(blank.safe_z)
    skim_clear = float(blank.skim_clearance)
    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    max_staydown_xy = max(2.2 * float(op.stepover), 0.35)
    max_skim_xy = 0.45 * float(blank.diameter)

    rim_link_params: Optional[Tuple[int, float, float, float, float]] = None
    if rim_spec is not None and z_cl_interior is not None:
        rim_link_params = extract_tool_profile_params(rim_spec.tool, rim_spec.radial_allowance)

    def _peak_cl_along_link(ax: float, ay: float, bx: float, by: float) -> float:
        if rim_spec is not None and z_cl_interior is not None and rim_link_params is not None:
            r_max_seg = max(math.hypot(ax, ay), math.hypot(bx, by))
            if r_max_seg <= float(rim_spec.r_inner):
                t_code, r_shank, r_tip, half_ang_rad, a_xy = rim_link_params
                z_int_peak = float(max_z_along_link(z_cl_interior, ax, ay, bx, by, x0, y0, dx))
                z_rim_peak = float(
                    _eval_analytical_rim_cl_scalar_numba(
                        r_max_seg,
                        float(rim_spec.r_inner),
                        float(rim_spec.z_rim_cl),
                        float(rim_spec.r_cut),
                        bool(rim_spec.has_outer_clamp),
                        float(rim_spec.z_clamp_cl),
                        t_code,
                        r_shank,
                        r_tip,
                        half_ang_rad,
                        a_xy,
                    )
                )
                return max(z_int_peak, z_rim_peak)
        return float(max_z_along_link(z_cl, ax, ay, bx, by, x0, y0, dx))

    xyz_chunks: List[np.ndarray] = []
    kind_chunks: List[np.ndarray] = []
    role_chunks: List[np.ndarray] = []
    feed_chunks: List[np.ndarray] = []
    has_feed_override = False

    t_xyz: List[Tuple[float, float, float]] = []
    t_kind: List[int] = []
    t_role: List[int] = []
    t_feed: List[float] = []

    def _flush_transitions() -> None:
        if t_xyz:
            xyz_chunks.append(np.array(t_xyz, dtype=np.float32))
            kind_chunks.append(np.array(t_kind, dtype=np.uint8))
            role_chunks.append(np.array(t_role, dtype=np.uint8))
            feed_chunks.append(np.array(t_feed, dtype=np.float32))
            t_xyz.clear()
            t_kind.clear()
            t_role.clear()
            t_feed.clear()

    def _push_t(kind_code: int, x: float, y: float, z: float, role_code: int, feed_val: float = 0.0) -> None:
        t_xyz.append((x, y, z))
        t_kind.append(kind_code)
        t_role.append(role_code)
        t_feed.append(feed_val)

    prev_end: Optional[np.ndarray] = None
    prev_role: Optional[ChainRole] = None

    for ch in chains:
        pts = ch.points
        if pts.shape[0] == 0:
            continue
        sx, sy, sz = float(pts[0, 0]), float(pts[0, 1]), float(pts[0, 2])
        r_code = _CHAIN_ROLE_TO_CODE[ch.role]
        ch_feed = float(ch.feed_override) if (ch.feed_override is not None and float(ch.feed_override) > 0.0) else 0.0
        if ch_feed > 0.0:
            has_feed_override = True

        if prev_end is None:
            _push_t(MOVE_KIND_RAPID, sx, sy, safe_z, r_code)
            entry_contact = bilinear_sample(contact_z_before_op, sx, sy, x0, y0, dx)
            rapid_approach_z = min(safe_z, max(sz + 0.15, entry_contact + 0.15))
            if rapid_approach_z < safe_z - 0.1:
                _push_t(MOVE_KIND_RAPID, sx, sy, rapid_approach_z, r_code)
            _push_t(MOVE_KIND_PLUNGE, sx, sy, sz, r_code)
        else:
            px, py, pz = float(prev_end[0]), float(prev_end[1]), float(prev_end[2])
            dist_xy = math.hypot(sx - px, sy - py)

            can_stay_down = False
            use_low_bridge = False
            z_bridge = 0.0
            step_plunge_in_place = False

            if ch.role == prev_role:
                if ch.role == "chamfer":
                    if dist_xy <= 1e-3 and sz <= pz + 1e-5:
                        step_plunge_in_place = True
                elif ch.role == "face" and abs(pz - sz) < 1e-4 and dist_xy <= max(5.0 * float(op.stepover), 2.5):
                    peak_face_cl = _peak_cl_along_link(px, py, sx, sy)
                    if min(pz, sz) >= peak_face_cl - 1e-4:
                        can_stay_down = True
                elif dist_xy <= max_staydown_xy:
                    peak_target = _peak_cl_along_link(px, py, sx, sy)
                    peak_contact = max_z_along_link(contact_z_before_op, px, py, sx, sy, x0, y0, dx)
                    link_min_z = min(pz, sz)
                    if (peak_contact - link_min_z) <= (op.max_stepdown * 1.35 + 0.05):
                        if link_min_z >= peak_target - 1e-4:
                            can_stay_down = True
                        elif link_min_z >= peak_target - 0.025:
                            use_low_bridge = True
                            z_bridge = min(safe_z, max(pz, sz, peak_target + 1e-4))

            if step_plunge_in_place:
                if abs(sz - pz) > 1e-5:
                    _push_t(MOVE_KIND_PLUNGE, sx, sy, sz, r_code)
            elif can_stay_down:
                if dist_xy > 1e-4 or abs(sz - pz) > 1e-4:
                    _push_t(MOVE_KIND_CUT, sx, sy, sz, r_code, ch_feed)
            elif use_low_bridge:
                if z_bridge > pz + 1e-5:
                    _push_t(MOVE_KIND_CUT, px, py, z_bridge, r_code, ch_feed)
                if dist_xy > 1e-4:
                    _push_t(MOVE_KIND_CUT, sx, sy, z_bridge, r_code, ch_feed)
                if abs(z_bridge - sz) > 1e-5:
                    _push_t(MOVE_KIND_PLUNGE, sx, sy, sz, r_code)
            else:
                if dist_xy <= max_skim_xy:
                    peak_stock_contact = max_z_along_link(contact_z_before_op, px, py, sx, sy, x0, y0, dx)
                    peak_cl = _peak_cl_along_link(px, py, sx, sy)
                    peak_obs = max(peak_stock_contact, peak_cl)
                    z_transit = min(safe_z, max(pz + 0.25, sz + 0.35, peak_obs + skim_clear))
                    k_code = MOVE_KIND_SKIM if z_transit < safe_z - 0.05 else MOVE_KIND_RAPID
                else:
                    z_transit = safe_z
                    k_code = MOVE_KIND_RAPID

                _push_t(k_code, px, py, z_transit, r_code)
                _push_t(k_code, sx, sy, z_transit, r_code)

                entry_contact = bilinear_sample(contact_z_before_op, sx, sy, x0, y0, dx)
                rapid_approach_z = min(z_transit, max(sz + 0.15, entry_contact + 0.15))
                if rapid_approach_z < z_transit - 0.10:
                    _push_t(MOVE_KIND_RAPID, sx, sy, rapid_approach_z, r_code)
                _push_t(MOVE_KIND_PLUNGE, sx, sy, sz, r_code)

        if ch.decimate:
            tol = 0.0006 if ch.priority >= 1 else 0.001
            decimated = _decimate_polyline_collinear(pts, tol_z=tol, tol_xy=tol)
        else:
            decimated = pts

        n_body = decimated.shape[0] - 1
        if n_body > 0:
            _flush_transitions()
            body = decimated[1:]
            if body.dtype != np.float32:
                body = body.astype(np.float32)
            xyz_chunks.append(body)
            kind_chunks.append(np.full(n_body, MOVE_KIND_CUT, dtype=np.uint8))
            role_chunks.append(np.full(n_body, r_code, dtype=np.uint8))
            feed_chunks.append(np.full(n_body, ch_feed, dtype=np.float32))

        prev_end = pts[-1]
        prev_role = ch.role

    if prev_end is not None:
        _push_t(MOVE_KIND_RAPID, float(prev_end[0]), float(prev_end[1]), safe_z, _CHAIN_ROLE_TO_CODE[chains[-1].role])
    _flush_transitions()

    if not xyz_chunks:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.uint8),
            None,
        )

    move_xyz = np.ascontiguousarray(np.vstack(xyz_chunks), dtype=np.float32)
    move_kind = np.ascontiguousarray(np.concatenate(kind_chunks), dtype=np.uint8)
    move_role = np.ascontiguousarray(np.concatenate(role_chunks), dtype=np.uint8)
    move_feed = (
        np.ascontiguousarray(np.concatenate(feed_chunks), dtype=np.float32)
        if has_feed_override
        else None
    )
    return move_xyz, move_kind, move_role, move_feed


def _link_chains_into_moves(
    chains: List[CutChain],
    contact_z_before_op: np.ndarray,
    z_cl: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    op: OperationParams,
    z_cl_interior: Optional[np.ndarray] = None,
    rim_spec: Optional[AnalyticalRimSpec] = None,
) -> List[ToolpathMove]:
    """
    Smart Stock-Aware Gouge-Free Linker:
    - Uses direct stay-down cutting links ONLY when `link_min_z >= peak_target - 1e-4` (zero gouging),
      or a low surface-hugging bridge at `max(pz, sz, peak_target + 1e-4)` over tiny `< 0.025 mm` ridges.
    - Uses low-altitude 'skim' rapids (`skim_clearance` above actual remaining stock peak along link)
      for local hops instead of full safe_z retracts.
    - Rapids down to `actual_stock_contact + 0.35mm` before feeding at plunge rate.
    """
    move_xyz, move_kind, move_role, move_feed = _link_chains_into_moves_soa(
        chains=chains,
        contact_z_before_op=contact_z_before_op,
        z_cl=z_cl,
        grid=grid,
        blank=blank,
        op=op,
        z_cl_interior=z_cl_interior,
        rim_spec=rim_spec,
    )
    return _materialize_moves_from_soa(move_xyz, move_kind, move_role, move_feed)


@numba.njit(cache=True)
def _decimate_polyline_numba(pts: np.ndarray, tol_z: float, tol_xy: float) -> np.ndarray:
    n = pts.shape[0]
    if n <= 3:
        return pts
    keep = np.empty(n, dtype=np.int32)
    keep[0] = 0
    k_cnt = 1
    anchor = 0
    for i in range(2, n):
        ax, ay, az = float(pts[anchor, 0]), float(pts[anchor, 1]), float(pts[anchor, 2])
        bx, by, bz = float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])
        dx = bx - ax
        dy = by - ay
        dz = bz - az
        seg_len2 = dx * dx + dy * dy
        ok = True
        for test_idx in range(anchor + 1, i):
            px, py, pz = float(pts[test_idx, 0]), float(pts[test_idx, 1]), float(pts[test_idx, 2])
            if seg_len2 < 1e-10:
                err_xy = math.hypot(px - ax, py - ay)
                z_line = az
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / seg_len2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                err_xy = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
                z_line = az + t * dz
            # Never allow chord to undercut an intermediate point by more than 0.05 um (upward-safe!)
            if err_xy > tol_xy or (z_line - pz) > tol_z or (pz - z_line) > 5e-5:
                ok = False
                break
        if (not ok) or ((i - anchor) >= 48):
            keep[k_cnt] = i - 1
            k_cnt += 1
            anchor = i - 1
    keep[k_cnt] = n - 1
    k_cnt += 1
    return pts[keep[:k_cnt]]


def _decimate_polyline_collinear(pts: np.ndarray, tol_z: float = 0.001, tol_xy: float = 0.001) -> np.ndarray:
    """Fast upward-safe streaming point simplifier removing redundant collinear points within 1 µm tolerance."""
    if pts.shape[0] <= 3:
        return pts
    return _decimate_polyline_numba(np.ascontiguousarray(pts, dtype=np.float32), float(tol_z), float(tol_xy))


def _compute_drafted_rim_inner_radius(
    r_inner: float,
    z_rim_cl: float,
    r_cut: float,
    target_z: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    op: OperationParams,
    tool: ToolDefinition,
    fallback_z_floor: float,
) -> Tuple[float, float, float, float, bool]:
    """
    Compute effective drafted rim top radius `r_inner_eff` and tool-edge contact radius
    `r_tool_edge` when `op.chamfer_rim_to_edge` is enabled for a V-engrave or tapered-ball tool.
    Returns `(r_inner_eff, r_tool_edge, target_z_floor_near_rim, h_draft, was_capped)`.
    """
    half_ang = math.radians(max(0.5, 0.5 * float(tool.included_angle_deg)))
    r_tip = min(0.5 * float(tool.tip_diameter), 0.5 * float(tool.diameter))
    near_rim_05 = (
        grid.cut_mask
        & (grid.radius_map < float(r_inner))
        & (grid.radius_map >= max(0.0, float(r_inner) - 0.5))
    )
    if np.any(near_rim_05):
        target_z_floor_near_rim = float(target_z[near_rim_05].min()) + float(op.stock_to_leave_z)
    else:
        target_z_floor_near_rim = float(fallback_z_floor)
    h_draft = max(0.0, float(z_rim_cl) - target_z_floor_near_rim)
    r_draft_top = float(r_inner) + h_draft * math.tan(half_ang)
    r_cap = min(float(r_cut) - 0.05, float(blank.diameter) * 0.5 - 0.05)
    was_capped = r_draft_top > r_cap
    r_inner_eff = max(float(r_inner), min(r_draft_top, r_cap))
    r_tool_edge = max(0.25, float(r_inner) - float(op.stock_to_leave_xy) - r_tip - 2e-4)
    return r_inner_eff, r_tool_edge, target_z_floor_near_rim, h_draft, was_capped


def _generate_rim_edge_draft_chains(
    r_tool_edge: float,
    z_start: float,
    z_end: float,
    max_stepdown: float,
    z_cl_guard: np.ndarray,
    grid: CoinGrid,
    reverse_dir: bool,
) -> List[CutChain]:
    """
    Emit progressive multi-stepdown circular draft rings at `r_tool_edge` from `z_start`
    down to `z_end`, clamped at every angle by `z_cl_guard` so relief touching the rim
    is never gouged.
    """
    if r_tool_edge <= 0.25 or (z_start - z_end) <= 1e-4:
        return []

    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    stepdown = max(0.005, float(max_stepdown))
    n_steps = max(1, int(math.ceil((z_start - z_end) / stepdown)))
    n_seg = 720
    overlap_rad = math.radians(5.0)
    sweep = (-1.0 if reverse_dir else 1.0) * (2.0 * math.pi + overlap_rad)
    cur_angle = 0.0
    prev_end: Optional[Tuple[np.float32, np.float32]] = None
    out: List[CutChain] = []

    for m in range(1, n_steps + 1):
        z_k = z_start - (z_start - z_end) * (m / n_steps)
        thetas = np.linspace(cur_angle, cur_angle + sweep, n_seg + 1, dtype=np.float64)
        xs_c = (r_tool_edge * np.cos(thetas)).astype(np.float32)
        ys_c = (r_tool_edge * np.sin(thetas)).astype(np.float32)
        if prev_end is not None:
            xs_c[0] = prev_end[0]
            ys_c[0] = prev_end[1]
        z_floor_guard = _sample_grid_bilinear_vec(z_cl_guard, xs_c, ys_c, x0, y0, dx)
        zs_c = np.maximum(np.float32(z_k), z_floor_guard).astype(np.float32)
        if np.any(zs_c < np.float32(z_start - 1e-4)):
            pts = np.column_stack((xs_c, ys_c, zs_c)).astype(np.float32)
            out.append(
                CutChain(
                    role="chamfer",
                    points=pts,
                    reversible=False,
                    decimate=False,
                    priority=2,
                    pass_group=m,
                )
            )
            prev_end = (pts[-1, 0], pts[-1, 1])
            cur_angle = float(thetas[-1]) % (2.0 * math.pi)
    return out


def _tool_reachability_sig(tool: ToolDefinition) -> Tuple[str, float, float, float, float]:
    return (
        tool.tool_type.value,
        round(float(tool.diameter), 6),
        round(float(tool.tip_diameter), 6),
        round(float(tool.included_angle_deg), 6),
        round(float(tool.flute_length), 6),
    )


def _compute_later_op_unreachability(
    later_ops: List[Tuple[OperationParams, ToolDefinition]],
    target_z: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    max_depth: float,
    r_limit: float,
    orig_r_inner: Optional[float],
    r_cut: float,
    has_outer_clamp: bool,
    interior_target: Optional[np.ndarray],
    z_rim_plateau: Optional[float],
    rim_top_needs_cut: bool,
    reachability_cache: Optional[Dict[Tuple, Any]] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Compute boolean mask of `grid.cut_mask` cells that NO later finishing op can reach
    within 0.005 mm, along with `later_min_stepover_mm` and `later_r_rim_contact_max`.
    """
    unreachable_mask = grid.cut_mask.copy()
    later_min_stepover_mm = float("inf")
    later_r_rim_contact_max = 0.0
    evaluated_any = False
    dx_key = round(float(grid.dx), 7)
    use_adaptive = getattr(blank, "finish_surface_mode", "uniform") == "adaptive_tiles"

    for op_L, tool_L in later_ops:
        if not op_L.enabled:
            continue
        evaluated_any = True
        later_min_stepover_mm = min(later_min_stepover_mm, float(op_L.stepover))

        tool_sig_L = _tool_reachability_sig(tool_L)
        xy_key_L = round(float(op_L.stock_to_leave_xy), 6)
        z_key_L = round(float(op_L.stock_to_leave_z), 6)
        unreach_key = (
            "unreach",
            op_L.id,
            dx_key,
            tool_sig_L,
            xy_key_L,
            z_key_L,
            bool(op_L.chamfer_rim_to_edge),
            bool(rim_top_needs_cut),
        )
        if reachability_cache is not None and unreach_key in reachability_cache:
            unreach_L, r_rim_L = reachability_cache[unreach_key]
            later_r_rim_contact_max = max(later_r_rim_contact_max, float(r_rim_L))
            unreachable_mask &= unreach_L
            continue

        cl_kernel_L = build_tool_kernel(
            tool=tool_L,
            dx=grid.dx,
            radial_allowance=float(op_L.stock_to_leave_xy),
            max_active_depth=max_depth,
            continuous_safety_pad=True,
        )
        phys_kernel_L = build_tool_kernel(
            tool=tool_L,
            dx=grid.dx,
            radial_allowance=0.0,
            max_active_depth=max_depth,
        )
        target_L = (target_z + np.float32(op_L.stock_to_leave_z)).astype(np.float32)
        r_rim_L = 0.0

        if orig_r_inner is not None and interior_target is not None and z_rim_plateau is not None:
            z_rim_cl_L = float(z_rim_plateau) + float(op_L.stock_to_leave_z)
            z_cl_int_key = ("z_cl_int", dx_key, tool_sig_L, xy_key_L, z_key_L)
            if reachability_cache is not None and z_cl_int_key in reachability_cache:
                z_cl_int_L = reachability_cache[z_cl_int_key]
            else:
                interior_shifted_L = (interior_target + np.float32(op_L.stock_to_leave_z)).astype(np.float32)
                z_cl_int_L = compute_surface_contact_z(
                    interior_shifted_L,
                    cl_kernel_L.di,
                    cl_kernel_L.dj,
                    cl_kernel_L.dz,
                    adaptive_tiles=use_adaptive,
                )
                if reachability_cache is not None:
                    reachability_cache[z_cl_int_key] = z_cl_int_L
            near_rim_L = (
                grid.cut_mask
                & (grid.radius_map < max(grid.dx, orig_r_inner - 0.25 * grid.dx))
                & (grid.radius_map >= max(0.0, orig_r_inner - 2.5))
            )
            z_base_L = (
                float(z_cl_int_L[near_rim_L].min())
                if np.any(near_rim_L)
                else float(z_cl_int_L[grid.cut_mask].min())
            )
            rim_draft_L = (
                bool(op_L.chamfer_rim_to_edge)
                and op_L.strategy in (StrategyType.SPIRAL_FINISH, StrategyType.RASTER_FINISH, StrategyType.REST_DETAIL)
                and tool_L.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL)
                and not rim_top_needs_cut
            )
            if rim_draft_L:
                r_inner_L, _, _, h_rim_L, _ = _compute_drafted_rim_inner_radius(
                    r_inner=orig_r_inner,
                    z_rim_cl=z_rim_cl_L,
                    r_cut=r_cut,
                    target_z=target_z,
                    grid=grid,
                    blank=blank,
                    op=op_L,
                    tool=tool_L,
                    fallback_z_floor=z_base_L,
                )
            else:
                r_inner_L = orig_r_inner
                h_rim_L = max(0.0, z_rim_cl_L - z_base_L)

            rim_spec_L = AnalyticalRimSpec(
                r_inner=r_inner_L,
                z_rim_cl=z_rim_cl_L,
                r_cut=r_cut,
                has_outer_clamp=has_outer_clamp,
                z_clamp_cl=float(op_L.stock_to_leave_z),
                tool=tool_L,
                radial_allowance=float(op_L.stock_to_leave_xy),
            )
            z_cl_rim_L = evaluate_analytical_rim_cl(grid.radius_map, rim_spec_L)
            z_cl_L = np.maximum(z_cl_int_L, z_cl_rim_L).astype(np.float32)
            r_rim_L = min(
                r_limit,
                _compute_rim_contact_radius(r_inner_L, h_rim_L, tool_L, op_L.stock_to_leave_xy),
            )
            later_r_rim_contact_max = max(later_r_rim_contact_max, r_rim_L)
        else:
            z_cl_norim_key = ("z_cl_norim", dx_key, tool_sig_L, xy_key_L, z_key_L)
            if reachability_cache is not None and z_cl_norim_key in reachability_cache:
                z_cl_L = reachability_cache[z_cl_norim_key]
            else:
                target_shifted_L = target_L
                if blank.rim_margin <= 1e-5:
                    target_shifted_L = np.where(
                        grid.blank_mask, target_shifted_L, -float(blank.thickness)
                    ).astype(np.float32)
                else:
                    target_shifted_L = np.where(grid.cut_mask, target_shifted_L, 0.0).astype(np.float32)
                z_cl_L = compute_surface_contact_z(
                    target_shifted_L,
                    cl_kernel_L.di,
                    cl_kernel_L.dj,
                    cl_kernel_L.dz,
                    adaptive_tiles=use_adaptive,
                )
                if reachability_cache is not None:
                    reachability_cache[z_cl_norim_key] = z_cl_L

        surface_L = compute_tool_achievable_surface(
            z_cl_L, phys_kernel_L, adaptive_tiles=use_adaptive
        )
        unreach_L = grid.cut_mask & ((surface_L - target_L) > np.float32(0.005))
        if reachability_cache is not None:
            reachability_cache[unreach_key] = (unreach_L, r_rim_L)
        unreachable_mask &= unreach_L

    if not evaluated_any:
        return np.zeros(grid.shape, dtype=np.bool_), 0.0, 0.0
    return unreachable_mask, later_min_stepover_mm, later_r_rim_contact_max


def plan_operation(
    op: OperationParams,
    tool: ToolDefinition,
    target_z: np.ndarray,
    current_stock_z: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    face_depth: float = 0.0,
    side_setup: Optional[SideReliefSetup] = None,
    later_ops: Optional[List[Tuple[OperationParams, ToolDefinition]]] = None,
    reachability_cache: Optional[Dict[Tuple, Any]] = None,
    mesh_tris_coin: Optional[np.ndarray] = None,
    norm_relief: Optional[np.ndarray] = None,
    aniso_image_norm: Optional[np.ndarray] = None,
    aniso_image_b_norm: Optional[np.ndarray] = None,
    overlay_images: Optional[Dict[str, np.ndarray]] = None,
) -> OperationResult:
    """
    Generate gouge-free, stock-aware toolpaths for a single operation and simulate
    exact sub-pixel continuous material removal onto a copy of `current_stock_z`.
    """
    use_adaptive = getattr(blank, "finish_surface_mode", "uniform") == "adaptive_tiles"
    eff_face_depth = (
        float(side_setup.face_depth)
        if (side_setup is not None and abs(face_depth) <= 1e-9 and side_setup.face_depth > 0.0)
        else float(face_depth)
    )

    if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE:
        return _generate_anisotropic_engrave(
            op=op,
            tool=tool,
            target_z=target_z,
            current_stock_z=current_stock_z,
            grid=grid,
            blank=blank,
            face_depth=eff_face_depth,
            side_setup=side_setup,
            norm_relief=norm_relief,
            aniso_image_norm=aniso_image_norm,
            aniso_image_b_norm=aniso_image_b_norm,
            overlay_images=overlay_images,
        )

    if op.strategy == StrategyType.PARAMETRIC_CURVE:
        from .parametric import generate_parametric_curve_toolpath

        move_xyz, move_kind, move_role, move_feed, stock_work, meta = generate_parametric_curve_toolpath(
            op=op,
            tool=tool,
            target_z=target_z,
            current_stock_z=current_stock_z,
            grid=grid,
            blank=blank,
            face_depth=eff_face_depth,
            side_setup=side_setup,
        )
        rapid_feed = 2500.0
        if move_xyz.shape[0] >= 2:
            cut_dist, pre_cut_dist, main_cut_dist, plunge_dist, rapid_dist = _compute_move_stats_numba(
                move_xyz, move_kind, move_role
            )
            # Compute exact time accounting for throttled cut feeds
            dxyz = np.diff(move_xyz.astype(np.float64), axis=0)
            seg_d = np.sqrt(np.sum(dxyz * dxyz, axis=1))
            k_seg = move_kind[1:]
            f_seg = move_feed[1:].astype(np.float64)
            cut_mask_s = k_seg == MOVE_KIND_CUT
            plunge_mask_s = k_seg == MOVE_KIND_PLUNGE
            rapid_mask_s = ~(cut_mask_s | plunge_mask_s)
            eff_cut_f = np.where(f_seg > 1.0, f_seg, max(float(op.feed_xy), 1.0))
            est_minutes = (
                float(np.sum(seg_d[cut_mask_s] / eff_cut_f[cut_mask_s]))
                + float(np.sum(seg_d[plunge_mask_s])) / max(float(op.feed_z), 1.0)
                + float(np.sum(seg_d[rapid_mask_s])) / rapid_feed
            )
        else:
            cut_dist = pre_cut_dist = main_cut_dist = plunge_dist = rapid_dist = 0.0
            est_minutes = 0.0

        est_sec = est_minutes * 60.0 * 1.15
        vol_removed = float(np.maximum(0.0, current_stock_z - stock_work)[grid.blank_mask].sum()) * (grid.dx ** 2)
        rest_thick = np.maximum(0.0, stock_work - target_z).astype(np.float32)
        rest_thick[~grid.cut_mask] = 0.0
        cut_cells = int(grid.cut_mask.sum())
        uncut_cells = int((rest_thick[grid.cut_mask] > 0.02).sum())
        uncut_pct = 100.0 * uncut_cells / max(cut_cells, 1)

        stats = OperationStats(
            operation_id=op.id,
            operation_name=op.name,
            tool_name=tool.name,
            strategy=op.strategy.value,
            cut_distance_mm=round(cut_dist, 1),
            rapid_distance_mm=round(rapid_dist, 1),
            plunge_distance_mm=round(plunge_dist, 1),
            estimated_time_sec=round(est_sec, 1),
            pre_relief_passes=int(meta["pre_relief_passes"]),
            pre_relief_cut_mm=round(pre_cut_dist, 1),
            main_cut_mm=round(main_cut_dist, 1),
            air_cut_saved_pct=0.0,
            volume_removed_mm3=round(vol_removed, 2),
            remaining_uncut_area_pct=round(uncut_pct, 1),
            overload_segments=int(meta["overload_segments"]),
            max_engaged_mm=float(meta["max_engaged_mm"]),
            overload_pct=float(meta["overload_pct"]),
        )
        return OperationResult(
            op_id=op.id,
            moves=None,
            chains=[],
            stats=stats,
            stock_after=stock_work,
            rest_thickness=rest_thick,
            move_xyz=move_xyz,
            move_kind=move_kind,
            move_role=move_role,
            move_feed=move_feed,
        )

    stock_work = current_stock_z.copy()
    planning_stock = stock_work.copy() if op.rest_machining else np.zeros_like(stock_work)
    if blank.rim_margin <= 1e-5 or (op.strategy == StrategyType.CHAMFER_RIM and op.chamfer_outer):
        planning_stock = np.where(grid.blank_mask, planning_stock, -float(blank.thickness)).astype(np.float32)

    initial_planning_stock = planning_stock.copy()

    chamfer_extra_depth = 0.0
    if op.strategy == StrategyType.CHAMFER_RIM:
        half_a_est = (
            math.radians(max(5.0, min(80.0, 0.5 * float(tool.included_angle_deg))))
            if tool.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL)
            else math.radians(45.0)
        )
        chamfer_extra_depth = (float(op.chamfer_width) + float(op.chamfer_tip_offset)) / max(
            math.tan(half_a_est), 0.08
        )

    max_depth = float(
        max(
            abs(min(float(target_z.min()), -eff_face_depth, -0.25)),
            eff_face_depth + chamfer_extra_depth,
        )
        + op.stock_to_leave_z
        + 0.12
    )
    cl_kernel = build_tool_kernel(
        tool=tool,
        dx=grid.dx,
        radial_allowance=op.stock_to_leave_xy,
        max_active_depth=max_depth,
        continuous_safety_pad=True,
    )
    phys_kernel = build_tool_kernel(
        tool=tool,
        dx=grid.dx,
        radial_allowance=0.0,
        max_active_depth=max_depth,
    )

    x0, y0, dx = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    r_limit = max(0.5, grid.cut_radius - 0.1 * dx)
    reverse_dir: bool = resolve_cut_direction(op, blank) == "reverse"
    outside_in: bool = resolve_radial_direction(op, blank) == "outside_in"

    chains: List[CutChain] = []
    pre_relief_passes = 0
    naive_cut_length_estimate = 0.0
    r_rim_contact = 0.0
    rim_spec: Optional[AnalyticalRimSpec] = None
    z_cl_interior: Optional[np.ndarray] = None
    rim_top_needs_cut: bool = False

    if op.strategy == StrategyType.FACE_TOP:
        z_face_target = -eff_face_depth + float(op.stock_to_leave_z)
        r_tool = 0.5 * float(tool.diameter)
        r_cut = grid.cut_radius
        has_rim = (
            side_setup is not None
            and bool(side_setup.add_coin_rim)
            and float(side_setup.rim_width) > 1e-4
        )
        r_rim_inner = max(0.0, r_cut - float(side_setup.rim_width)) if (has_rim and side_setup is not None) else r_cut
        w_rim = (r_cut - r_rim_inner) if has_rim else 0.0
        r_rim_mid = 0.5 * (r_rim_inner + r_cut) if has_rim else r_cut

        if blank.rim_margin <= 1e-5:
            overhang = min(0.6, 0.35 * r_tool)
            r_face_limit = grid.blank_radius + overhang
            r_face_ring = max(
                0.3,
                min(r_face_limit, max(r_cut - 0.15 * float(tool.diameter), r_cut - r_tool + 0.05)),
            )
            z_cl = np.where(
                grid.radius_map <= (r_face_limit + float(tool.diameter)),
                np.float32(z_face_target),
                np.float32(-blank.thickness),
            ).astype(np.float32)
        else:
            r_face_limit = max(0.3, r_cut - r_tool - float(op.stock_to_leave_xy) - 2e-4)
            r_face_ring = r_face_limit
            clamp_spec = AnalyticalRimSpec(
                r_inner=r_cut,
                z_rim_cl=float(op.stock_to_leave_z),
                r_cut=r_cut,
                has_outer_clamp=True,
                z_clamp_cl=float(op.stock_to_leave_z),
                tool=tool,
                radial_allowance=float(op.stock_to_leave_xy),
            )
            z_cl = np.maximum(
                np.float32(z_face_target),
                evaluate_analytical_rim_cl(grid.radius_map, clamp_spec),
            ).astype(np.float32)

        face_rim_mode = str(getattr(op, "face_rim_mode", "single_ring") or "single_ring")
        can_single_ring = (
            has_rim
            and (float(tool.diameter) >= w_rim + 0.05)
            and (r_rim_mid <= r_face_limit + 1e-4)
            and ((r_rim_mid - r_tool) <= r_rim_inner - 0.02)
            and ((r_rim_mid + r_tool) >= r_cut - 1e-4)
        )

        r_rim_contact = r_rim_mid if (face_rim_mode == "single_ring" and can_single_ring) else r_face_ring
        contact_initial = compute_surface_contact_z(
            planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
        )

        if z_face_target < -1e-4:
            total_depth = -float(z_face_target)
            sd = max(float(op.max_stepdown), 0.005)
            if (
                op.face_final_stepdown is not None
                and 0.0 < float(op.face_final_stepdown) < (total_depth - 1e-6)
            ):
                rough_depth = total_depth - float(op.face_final_stepdown)
                n_rough = max(1, int(math.ceil(rough_depth / sd - 1e-9)))
                levels = [-(k + 1) * (rough_depth / n_rough) for k in range(n_rough)] + [float(z_face_target)]
            else:
                levels = list(np.arange(-sd, z_face_target - 1e-5, -sd))
                if not levels or abs(levels[-1] - z_face_target) > 0.005:
                    levels.append(z_face_target)

            face_mask = grid.radius_map <= (r_face_limit + 0.5 * dx)
            for lvl_idx, z_lvl in enumerate(levels):
                contact_now = compute_surface_contact_z(
                    planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
                )
                z_eff = max(float(z_lvl), z_face_target)
                z_flat_lvl = np.full(grid.shape, np.float32(z_eff), dtype=np.float32)
                need_cut = face_mask & ((contact_now - z_flat_lvl) > 0.005)
                if not np.any(need_cut):
                    continue

                is_final_level = lvl_idx == (len(levels) - 1)
                raw_level_step = (
                    float(op.face_final_stepover)
                    if (is_final_level and op.face_final_stepover is not None and float(op.face_final_stepover) > 0.0)
                    else float(op.stepover)
                )
                level_step = max(
                    0.002,
                    min(raw_level_step, max(0.05, 0.95 * float(tool.diameter))),
                )
                level_feed = (
                    float(op.face_final_feed_xy)
                    if (is_final_level and op.face_final_feed_xy is not None and float(op.face_final_feed_xy) > 0.0)
                    else None
                )

                base_pg = lvl_idx * 4
                lvl_chains: List[CutChain] = []

                if face_rim_mode == "single_ring" and can_single_ring:
                    # Case A: Interior spiral strictly inside r_rim_inner + single pristine 360° rim ring at r_rim_mid
                    r_spiral_outer = max(0.0, r_rim_inner - r_tool)
                    pg_int = (base_pg + 1) if outside_in else base_pg
                    pg_rim = base_pg if outside_in else (base_pg + 1)

                    int_chain: Optional[CutChain] = None
                    if r_spiral_outer > 0.05:
                        int_chain = _build_flat_spiral_chain(
                            r_start=0.0,
                            r_end=r_spiral_outer,
                            stepover=level_step,
                            z_val=z_eff,
                            grid=grid,
                            outside_in=outside_in,
                            reverse_dir=reverse_dir,
                            pass_group=pg_int,
                            include_outer_ring=True,
                        )
                    elif (r_rim_mid - r_tool) > -0.02:
                        r_center = min(r_face_limit, max(0.05, min(0.12, r_rim_inner * 0.25)))
                        int_chain = _build_flat_ring_chain(
                            r_ring=r_center,
                            z_val=z_eff,
                            grid=grid,
                            reverse_dir=reverse_dir,
                            pass_group=pg_int,
                            overlap_deg=15.0,
                        )

                    rim_chain = _build_flat_ring_chain(
                        r_ring=r_rim_mid,
                        z_val=z_eff,
                        grid=grid,
                        reverse_dir=reverse_dir,
                        pass_group=pg_rim,
                        overlap_deg=15.0,
                    )
                    if outside_in:
                        if rim_chain is not None:
                            lvl_chains.append(rim_chain)
                        if int_chain is not None:
                            lvl_chains.append(int_chain)
                    else:
                        if int_chain is not None:
                            lvl_chains.append(int_chain)
                        if rim_chain is not None:
                            lvl_chains.append(rim_chain)

                elif (face_rim_mode == "fine_stepover" or (face_rim_mode == "single_ring" and not can_single_ring)) and has_rim:
                    # Case B: Interior spiral at level_step + finer circular spiral across rim zone + closing ring
                    raw_rim_step = (
                        float(op.face_rim_stepover)
                        if op.face_rim_stepover is not None
                        else max(0.05, round(0.35 * raw_level_step, 3))
                    )
                    eff_rim_step = max(0.002, min(level_step, raw_rim_step))
                    r_inner_zone = min(r_face_ring, max(0.0, r_rim_inner - r_tool))
                    pg_int = (base_pg + 1) if outside_in else base_pg
                    pg_rim = base_pg if outside_in else (base_pg + 1)

                    int_chain = None
                    if r_inner_zone > 0.05:
                        int_chain = _build_flat_spiral_chain(
                            r_start=0.0,
                            r_end=r_inner_zone,
                            stepover=level_step,
                            z_val=z_eff,
                            grid=grid,
                            outside_in=outside_in,
                            reverse_dir=reverse_dir,
                            pass_group=pg_int,
                            include_outer_ring=True,
                        )

                    r_fine_start = r_inner_zone if r_inner_zone > 0.05 else 0.0
                    if (r_face_ring - r_fine_start) > 1e-3:
                        rim_chain = _build_flat_spiral_chain(
                            r_start=r_fine_start,
                            r_end=r_face_ring,
                            stepover=eff_rim_step,
                            z_val=z_eff,
                            grid=grid,
                            outside_in=outside_in,
                            reverse_dir=reverse_dir,
                            pass_group=pg_rim,
                            include_outer_ring=True,
                        )
                    else:
                        rim_chain = _build_flat_ring_chain(
                            r_ring=r_face_ring,
                            z_val=z_eff,
                            grid=grid,
                            reverse_dir=reverse_dir,
                            pass_group=pg_rim,
                            overlap_deg=15.0,
                        )

                    if outside_in:
                        if rim_chain is not None:
                            lvl_chains.append(rim_chain)
                        if int_chain is not None:
                            lvl_chains.append(int_chain)
                    else:
                        if int_chain is not None:
                            lvl_chains.append(int_chain)
                        if rim_chain is not None:
                            lvl_chains.append(rim_chain)

                else:
                    # Case C: Standard continuous Archimedean spiral across [0, r_face_ring] + outer closing ring
                    sp_chain = _build_flat_spiral_chain(
                        r_start=0.0,
                        r_end=r_face_ring,
                        stepover=level_step,
                        z_val=z_eff,
                        grid=grid,
                        outside_in=outside_in,
                        reverse_dir=reverse_dir,
                        pass_group=base_pg,
                        include_outer_ring=True,
                    )
                    if sp_chain is not None:
                        lvl_chains.append(sp_chain)

                if lvl_chains:
                    if level_feed is not None:
                        for c in lvl_chains:
                            c.feed_override = level_feed
                    segs_lvl = _chains_to_segments_array(lvl_chains)
                    if segs_lvl.shape[0] > 0:
                        stamp_toolpath_into_stock(planning_stock, segs_lvl, x0, y0, dx, tool=tool)
                    chains.extend(lvl_chains)

    elif op.strategy == StrategyType.CHAMFER_RIM:
        r_blank = grid.blank_radius
        r_cut = grid.cut_radius
        has_rim = (
            side_setup is not None
            and bool(side_setup.add_coin_rim)
            and float(side_setup.rim_width) > 0.0
        )

        z_rim_top_nom = -eff_face_depth
        if side_setup is not None:
            z_relief_top = -(eff_face_depth + float(side_setup.top_offset))
            z_bottom_nom = z_relief_top - float(side_setup.relief_depth)
            if abs(float(side_setup.rim_height_ratio) - 1.0) <= 1e-6:
                z_rim_plateau_nom = z_rim_top_nom
            else:
                z_rim_plateau_nom = z_bottom_nom + float(side_setup.rim_height_ratio) * (
                    z_rim_top_nom - z_bottom_nom
                )
        else:
            z_rim_plateau_nom = z_rim_top_nom

        z_rim_plateau = z_rim_plateau_nom + float(op.stock_to_leave_z)
        r_inner = max(0.0, r_cut - float(side_setup.rim_width)) if (has_rim and side_setup is not None) else 0.0

        r_shank = 0.5 * float(tool.diameter)
        if tool.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL):
            r_tip = min(0.5 * float(tool.tip_diameter), r_shank)
            half_ang = math.radians(max(5.0, min(80.0, 0.5 * float(tool.included_angle_deg))))
        else:
            r_tip = 0.0
            half_ang = math.radians(45.0)

        tan_a = math.tan(half_ang)
        w_full = max(0.01, float(op.chamfer_width))
        max_r_flute = max(r_tip + 0.02, r_shank - 0.01)
        w_full = min(w_full, max(0.01, max_r_flute - r_tip))
        delta = max(
            0.0,
            min(float(op.chamfer_tip_offset), max(0.0, r_shank - r_tip - w_full - 0.01)),
        )

        h_full = w_full / tan_a
        n_steps = max(1, int(math.ceil(h_full / max(float(op.max_stepdown), 0.005))))

        z_outer_top = (
            float(op.stock_to_leave_z)
            if blank.rim_margin > 1e-5
            else (z_rim_plateau if has_rim else (-eff_face_depth + float(op.stock_to_leave_z)))
        )

        z_cl = np.where(
            grid.blank_mask,
            np.float32(z_rim_plateau if has_rim else z_outer_top),
            np.float32(-blank.thickness),
        ).astype(np.float32)
        if blank.rim_margin > 1e-5:
            z_cl[grid.blank_mask & (~grid.cut_mask)] = np.float32(z_outer_top)

        contact_initial = compute_surface_contact_z(
            planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
        )

        n_seg_chamfer = 720
        overlap_rad = math.radians(5.0)
        chamfer_sweep = (-1.0 if reverse_dir else 1.0) * (2.0 * math.pi + overlap_rad)
        cur_angle = 0.0

        z_cl_interior: Optional[np.ndarray] = None
        if op.chamfer_inner and has_rim:
            interior_target = _build_smooth_interior_target_z(target_z, grid, r_inner)
            interior_shifted = (interior_target + np.float32(op.stock_to_leave_z)).astype(np.float32)
            z_cl_interior = compute_surface_contact_z(
                interior_shifted, cl_kernel.di, cl_kernel.dj, cl_kernel.dz, adaptive_tiles=use_adaptive
            )
            inner_disk = grid.radius_map < (r_inner - 0.5 * dx)
            z_cl = np.where(inner_disk, z_cl_interior, z_cl).astype(np.float32)

        bevel_order = ("outer", "inner") if outside_in else ("inner", "outer")
        for bevel_idx, bevel_kind in enumerate(bevel_order):
            grp_base = 0 if bevel_idx == 0 else 100
            if bevel_kind == "inner":
                if op.chamfer_inner and has_rim and z_cl_interior is not None:
                    r_tool_in = r_inner - float(op.stock_to_leave_xy) - r_tip - delta
                    if r_tool_in > 0.25:
                        prev_ring_end: Optional[Tuple[np.float32, np.float32]] = None
                        for m in range(1, n_steps + 1):
                            w_step = w_full * (m / n_steps)
                            thetas = np.linspace(
                                cur_angle,
                                cur_angle + chamfer_sweep,
                                n_seg_chamfer + 1,
                                dtype=np.float64,
                            )
                            xs_c = (r_tool_in * np.cos(thetas)).astype(np.float32)
                            ys_c = (r_tool_in * np.sin(thetas)).astype(np.float32)
                            if prev_ring_end is not None:
                                xs_c[0] = prev_ring_end[0]
                                ys_c[0] = prev_ring_end[1]
                            z_nom = z_rim_plateau - (w_step + delta) / tan_a
                            z_floor_guard = _sample_grid_bilinear_vec(z_cl_interior, xs_c, ys_c, x0, y0, dx)
                            zs_c = np.maximum(np.float32(z_nom), z_floor_guard).astype(np.float32)
                            if np.any(zs_c < (z_rim_plateau - 1e-4)):
                                pts_in = np.column_stack((xs_c, ys_c, zs_c)).astype(np.float32)
                                chains.append(
                                    CutChain(
                                        role="chamfer",
                                        points=pts_in,
                                        reversible=False,
                                        decimate=False,
                                        priority=2,
                                        pass_group=grp_base + m,
                                    )
                                )
                                prev_ring_end = (pts_in[-1, 0], pts_in[-1, 1])
                                cur_angle = float(thetas[-1]) % (2.0 * math.pi)
            else:
                if op.chamfer_outer:
                    r_outer = r_blank
                    max_grid_r = float(min(abs(float(grid.xs[0])), abs(float(grid.xs[-1])))) - 2.0 * dx
                    r_tool_out = min(max_grid_r, r_outer + float(op.stock_to_leave_xy) + r_tip + delta)
                    if r_tool_out > 0.25:
                        prev_out_end: Optional[Tuple[np.float32, np.float32]] = None
                        for m in range(1, n_steps + 1):
                            w_step = w_full * (m / n_steps)
                            thetas = np.linspace(
                                cur_angle,
                                cur_angle + chamfer_sweep,
                                n_seg_chamfer + 1,
                                dtype=np.float64,
                            )
                            xs_c = (r_tool_out * np.cos(thetas)).astype(np.float32)
                            ys_c = (r_tool_out * np.sin(thetas)).astype(np.float32)
                            if prev_out_end is not None:
                                xs_c[0] = prev_out_end[0]
                                ys_c[0] = prev_out_end[1]
                            z_nom_out = z_outer_top - (w_step + delta) / tan_a
                            zs_out = np.full_like(xs_c, np.float32(z_nom_out), dtype=np.float32)
                            if z_nom_out < (z_outer_top - 1e-4):
                                pts_out = np.column_stack((xs_c, ys_c, zs_out)).astype(np.float32)
                                chains.append(
                                    CutChain(
                                        role="chamfer",
                                        points=pts_out,
                                        reversible=False,
                                        decimate=False,
                                        priority=2,
                                        pass_group=grp_base + m,
                                    )
                                )
                                prev_out_end = (pts_out[-1, 0], pts_out[-1, 1])
                                cur_angle = float(thetas[-1]) % (2.0 * math.pi)

    elif op.strategy == StrategyType.RIM_ENGRAVE:
        # Rim Engrave: drop-cutter concentric circular passes strictly on the rim annulus
        # (r_inner <= r <= r_outer), skipping untouched flat rim areas and using multi-depth stepdowns.
        target_shifted = (target_z + np.float32(op.stock_to_leave_z)).astype(np.float32)
        if blank.rim_margin <= 1e-5:
            target_shifted = np.where(grid.blank_mask, target_shifted, -float(blank.thickness)).astype(np.float32)
        else:
            target_shifted = np.where(grid.cut_mask, target_shifted, 0.0).astype(np.float32)

        z_cl = compute_surface_contact_z(
            target_shifted, cl_kernel.di, cl_kernel.dj, cl_kernel.dz, adaptive_tiles=use_adaptive
        )
        z_cl_interior = z_cl
        contact_initial = compute_surface_contact_z(
            planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
        )

        r_outer = min(float(r_limit), float(grid.cut_radius))
        has_rim = (
            side_setup is not None
            and bool(side_setup.add_coin_rim)
            and float(side_setup.rim_width) > 1e-4
        )
        r_inner = max(0.0, float(grid.cut_radius) - float(side_setup.rim_width)) if (has_rim and side_setup is not None) else r_outer

        if has_rim and (r_outer - r_inner) > 1e-4 and r_outer > 0.1:
            rim_mask = grid.cut_mask & (grid.radius_map >= r_inner) & (grid.radius_map <= r_outer)
            skip_finished = bool(op.skip_finished_areas)
            rest_thresh = max(1e-4, float(op.rest_threshold)) if skip_finished else -1e9
            excess_full = (contact_initial - z_cl).astype(np.float32)
            max_excess = float(excess_full[rim_mask].max()) if np.any(rim_mask) else 0.0

            if (not skip_finished) or (max_excess > rest_thresh):
                stepdown = max(float(op.max_stepdown), 0.005)
                if op.smart_multi_depth and max_excess > stepdown * 1.05:
                    n_levels = min(64, max(1, int(math.ceil(max_excess / stepdown))))
                else:
                    n_levels = 1

                eff_step = max(float(op.stepover), 0.01)
                n_rings = max(1, int(math.ceil((r_outer - r_inner) / eff_step)) + 1)
                if n_rings == 1:
                    r_vals = [0.5 * (r_inner + r_outer)]
                else:
                    r_vals = list(np.linspace(r_inner, r_outer, n_rings, dtype=np.float64))
                    if outside_in:
                        r_vals.reverse()

                ds = min(0.08, max(0.02, 0.5 * dx))
                for lvl in range(n_levels):
                    is_last = lvl == (n_levels - 1)
                    z_prev_lvl = (contact_initial - np.float32(lvl * stepdown)).astype(np.float32)
                    if is_last:
                        z_lvl_grid = z_cl
                    else:
                        z_lvl_grid = np.maximum(
                            z_cl, contact_initial - np.float32((lvl + 1) * stepdown)
                        ).astype(np.float32)
                    rest_lvl_grid = (z_prev_lvl - z_lvl_grid).astype(np.float32)

                    lvl_chains: List[CutChain] = []
                    for r_ring in r_vals:
                        if r_ring <= 0.05:
                            continue
                        n_seg = max(72, int(math.ceil(2.0 * math.pi * r_ring / ds)))
                        thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
                        if reverse_dir:
                            thetas = -thetas
                        xs_r = (r_ring * np.cos(thetas)).astype(np.float32)
                        ys_r = (r_ring * np.sin(thetas)).astype(np.float32)
                        zs_r = _sample_grid_bilinear_vec(z_lvl_grid, xs_r, ys_r, x0, y0, dx)
                        rd_r = _sample_grid_bilinear_vec(rest_lvl_grid, xs_r, ys_r, x0, y0, dx)

                        if (not skip_finished) or bool(np.all(rd_r > rest_thresh)):
                            ov_n = min(3, n_seg)
                            idxs = np.concatenate((np.arange(n_seg), np.arange(ov_n)))
                            pts = np.column_stack((xs_r[idxs], ys_r[idxs], zs_r[idxs])).astype(np.float32)
                            lvl_chains.append(
                                CutChain(
                                    role="rest_detail",
                                    points=pts,
                                    reversible=False,
                                    pass_group=lvl,
                                )
                            )
                        else:
                            active = rd_r > rest_thresh
                            if not np.any(active):
                                continue
                            # Dilate active mask by 1 sample with circular wrap for clean entry/exit
                            dilated = active | np.roll(active, 1) | np.roll(active, -1)
                            runs = _extract_true_runs(dilated, min_pts=2, close_gap_pts=2)
                            if not runs:
                                continue
                            # Merge wrap-around run if ring starts and ends active
                            if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == (n_seg - 1):
                                s_last, e_last = runs.pop()
                                s_first, e_first = runs.pop(0)
                                idxs = np.concatenate((np.arange(s_last, e_last + 1), np.arange(s_first, e_first + 1)))
                                pts = np.column_stack((xs_r[idxs], ys_r[idxs], zs_r[idxs])).astype(np.float32)
                                lvl_chains.append(
                                    CutChain(
                                        role="rest_detail",
                                        points=pts,
                                        reversible=True,
                                        pass_group=lvl,
                                    )
                                )
                            for s_idx, e_idx in runs:
                                pts = np.column_stack(
                                    (xs_r[s_idx : e_idx + 1], ys_r[s_idx : e_idx + 1], zs_r[s_idx : e_idx + 1])
                                ).astype(np.float32)
                                lvl_chains.append(
                                    CutChain(
                                        role="rest_detail",
                                        points=pts,
                                        reversible=True,
                                        pass_group=lvl,
                                    )
                                )

                    if lvl_chains:
                        lvl_chains = _order_chains_nearest_neighbor(lvl_chains)
                        chains.extend(lvl_chains)

    else:
        has_rim = (
            side_setup is not None
            and bool(side_setup.add_coin_rim)
            and float(side_setup.rim_width) > 0.0
        )
        rim_spec: Optional[AnalyticalRimSpec] = None

        if has_rim and side_setup is not None:
            r_cut = grid.cut_radius
            r_inner = max(0.0, r_cut - float(side_setup.rim_width))
            z_rim_top_nom = -float(side_setup.face_depth)
            z_relief_top = -(float(side_setup.face_depth) + float(side_setup.top_offset))
            z_bottom_nom = z_relief_top - float(side_setup.relief_depth)
            if abs(float(side_setup.rim_height_ratio) - 1.0) <= 1e-6:
                z_rim_plateau = z_rim_top_nom
            else:
                z_rim_plateau = z_bottom_nom + float(side_setup.rim_height_ratio) * (z_rim_top_nom - z_bottom_nom)

            z_rim_cl = z_rim_plateau + float(op.stock_to_leave_z)
            rim_spec = AnalyticalRimSpec(
                r_inner=r_inner,
                z_rim_cl=z_rim_cl,
                r_cut=r_cut,
                has_outer_clamp=(blank.rim_margin > 1e-5),
                z_clamp_cl=float(op.stock_to_leave_z),
                tool=tool,
                radial_allowance=float(op.stock_to_leave_xy),
            )
            dx_key = round(float(grid.dx), 7)
            int_key = ("interior_target", dx_key, round(float(r_inner), 6))
            if reachability_cache is not None and int_key in reachability_cache:
                interior_target = reachability_cache[int_key]
            else:
                interior_target = _build_smooth_interior_target_z(target_z, grid, r_inner)
                if reachability_cache is not None:
                    reachability_cache[int_key] = interior_target
            z_cl_int_key = (
                "z_cl_int",
                dx_key,
                _tool_reachability_sig(tool),
                round(float(op.stock_to_leave_xy), 6),
                round(float(op.stock_to_leave_z), 6),
            )
            if reachability_cache is not None and z_cl_int_key in reachability_cache:
                z_cl_interior = reachability_cache[z_cl_int_key]
            else:
                interior_shifted = (interior_target + np.float32(op.stock_to_leave_z)).astype(np.float32)
                z_cl_interior = compute_surface_contact_z(
                    interior_shifted, cl_kernel.di, cl_kernel.dj, cl_kernel.dz, adaptive_tiles=use_adaptive
                )
                if reachability_cache is not None:
                    reachability_cache[z_cl_int_key] = z_cl_interior
            z_cl_rim_grid = evaluate_analytical_rim_cl(grid.radius_map, rim_spec)
            z_cl = np.maximum(z_cl_interior, z_cl_rim_grid).astype(np.float32)
        else:
            z_cl_norim_key = (
                "z_cl_norim",
                round(float(grid.dx), 7),
                _tool_reachability_sig(tool),
                round(float(op.stock_to_leave_xy), 6),
                round(float(op.stock_to_leave_z), 6),
            )
            if reachability_cache is not None and z_cl_norim_key in reachability_cache:
                z_cl = reachability_cache[z_cl_norim_key]
            else:
                target_shifted = (target_z + np.float32(op.stock_to_leave_z)).astype(np.float32)
                if blank.rim_margin <= 1e-5:
                    target_shifted = np.where(grid.blank_mask, target_shifted, -float(blank.thickness)).astype(np.float32)
                else:
                    target_shifted = np.where(grid.cut_mask, target_shifted, 0.0).astype(np.float32)
                z_cl = compute_surface_contact_z(
                    target_shifted, cl_kernel.di, cl_kernel.dj, cl_kernel.dz, adaptive_tiles=use_adaptive
                )
                if reachability_cache is not None:
                    reachability_cache[z_cl_norim_key] = z_cl
            z_cl_interior = z_cl

        contact_initial = compute_surface_contact_z(
            planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
        )

        rim_top_needs_cut = False
        if rim_spec is not None:
            rim_w = max(0.0, rim_spec.r_cut - rim_spec.r_inner)
            in_pad = min(max(1.5 * dx, 0.05), 0.35 * rim_w)
            out_pad = min(max(2.5 * dx, 0.10), 0.40 * rim_w)
            rim_plateau = (
                grid.cut_mask
                & (grid.radius_map >= (rim_spec.r_inner + in_pad))
                & (grid.radius_map <= (rim_spec.r_cut - out_pad))
            )
            if not np.any(rim_plateau):
                rim_plateau = grid.cut_mask & (grid.radius_map >= (rim_spec.r_inner + 0.5 * dx))
            if np.any(rim_plateau):
                rim_excess = planning_stock[rim_plateau] - np.maximum(
                    np.float32(rim_spec.z_rim_cl), z_cl[rim_plateau]
                )
                rim_top_needs_cut = bool(
                    float(np.percentile(rim_excess, 90)) > max(0.012, float(op.rest_threshold))
                )
            near_rim = (
                grid.cut_mask
                & (grid.radius_map < max(dx, rim_spec.r_inner - 0.25 * dx))
                & (grid.radius_map >= max(0.0, rim_spec.r_inner - 2.5))
            )
            z_rim_base = (
                float(z_cl_interior[near_rim].min())
                if np.any(near_rim)
                else float(z_cl_interior[grid.cut_mask].min())
            )
            h_full_rim = max(0.0, rim_spec.z_rim_cl - z_rim_base)
            r_rim_contact = min(
                r_limit,
                _compute_rim_contact_radius(rim_spec.r_inner, h_full_rim, tool, op.stock_to_leave_xy),
            )

        contact_for_linker = contact_initial
        draft_chains: List[CutChain] = []
        draft_rim_active = (
            bool(op.chamfer_rim_to_edge)
            and op.strategy in (StrategyType.SPIRAL_FINISH, StrategyType.RASTER_FINISH, StrategyType.REST_DETAIL)
            and tool.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL)
            and rim_spec is not None
            and not rim_top_needs_cut
        )
        orig_r_inner: Optional[float] = float(rim_spec.r_inner) if rim_spec is not None else None
        if draft_rim_active and rim_spec is not None:
            r_inner_eff, r_tool_edge, target_z_floor_near_rim, h_draft, was_capped = _compute_drafted_rim_inner_radius(
                r_inner=rim_spec.r_inner,
                z_rim_cl=rim_spec.z_rim_cl,
                r_cut=rim_spec.r_cut,
                target_z=target_z,
                grid=grid,
                blank=blank,
                op=op,
                tool=tool,
                fallback_z_floor=z_rim_base,
            )
            if was_capped:
                _logger.warning(
                    "Operation '%s': chamfer_rim_to_edge draft radius clamped to %.3f mm to protect outer rim edge.",
                    op.name,
                    r_inner_eff,
                )
            rim_spec = replace(rim_spec, r_inner=r_inner_eff)
            z_cl_rim_grid = evaluate_analytical_rim_cl(grid.radius_map, rim_spec)
            z_cl = np.maximum(z_cl_interior, z_cl_rim_grid).astype(np.float32)
            r_rim_contact = min(
                r_limit,
                _compute_rim_contact_radius(rim_spec.r_inner, h_draft, tool, op.stock_to_leave_xy),
            )
            draft_chains = _generate_rim_edge_draft_chains(
                r_tool_edge=r_tool_edge,
                z_start=float(rim_spec.z_rim_cl),
                z_end=float(target_z_floor_near_rim),
                max_stepdown=float(op.max_stepdown),
                z_cl_guard=z_cl,
                grid=grid,
                reverse_dir=reverse_dir,
            )

        unreachable_mask: Optional[np.ndarray] = None
        eff_unreachable_step = float(op.stepover)
        tighten_unreachable = False
        rim_annulus_unreachable = False
        later_r_rim_contact_max = 0.0

        if (
            later_ops
            and op.finish_unreachable_regions
            and op.strategy in (
                StrategyType.REST_DETAIL,
                StrategyType.SPIRAL_FINISH,
                StrategyType.RASTER_FINISH,
                StrategyType.WATERLINE_ROUGH,
            )
        ):
            unreachable_mask, later_min_stepover_mm, later_r_rim_contact_max = _compute_later_op_unreachability(
                later_ops=later_ops,
                target_z=target_z,
                grid=grid,
                blank=blank,
                max_depth=max_depth,
                r_limit=r_limit,
                orig_r_inner=orig_r_inner,
                r_cut=rim_spec.r_cut if rim_spec is not None else grid.cut_radius,
                has_outer_clamp=rim_spec.has_outer_clamp if rim_spec is not None else (blank.rim_margin > 1e-5),
                interior_target=interior_target if rim_spec is not None else None,
                z_rim_plateau=z_rim_plateau if rim_spec is not None else None,
                rim_top_needs_cut=rim_top_needs_cut,
                reachability_cache=reachability_cache,
            )
            if np.any(unreachable_mask):
                eff_unreachable_step = min(float(op.stepover), float(later_min_stepover_mm))
                tighten_unreachable = eff_unreachable_step < (float(op.stepover) * 0.85)
                has_stock_leave = (
                    abs(float(op.stock_to_leave_xy)) > 1e-6
                    or abs(float(op.stock_to_leave_z)) > 1e-6
                )
                if has_stock_leave:
                    cl_kernel_fin = build_tool_kernel(
                        tool=tool,
                        dx=grid.dx,
                        radial_allowance=0.0,
                        max_active_depth=max_depth,
                        continuous_safety_pad=True,
                    )
                    if rim_spec is not None:
                        interior_fin = interior_target.astype(np.float32)
                        z_cl_fin_int = compute_surface_contact_z(
                            interior_fin, cl_kernel_fin.di, cl_kernel_fin.dj, cl_kernel_fin.dz, adaptive_tiles=use_adaptive
                        )
                        z_cl_interior = np.where(
                            unreachable_mask,
                            np.minimum(z_cl_interior, z_cl_fin_int),
                            z_cl_interior,
                        ).astype(np.float32)
                        z_rim_base_fin = (
                            float(z_cl_interior[near_rim].min())
                            if np.any(near_rim)
                            else float(z_cl_interior[grid.cut_mask].min())
                        )
                        h_full_rim_fin = max(0.0, float(z_rim_plateau) - z_rim_base_fin)
                        r_rim_contact_fin = min(
                            r_limit,
                            _compute_rim_contact_radius(rim_spec.r_inner, h_full_rim_fin, tool, 0.0),
                        )
                        if not rim_top_needs_cut and later_r_rim_contact_max < (r_rim_contact_fin - 1e-4):
                            rim_annulus_unreachable = True
                            rim_spec = AnalyticalRimSpec(
                                r_inner=rim_spec.r_inner,
                                z_rim_cl=float(z_rim_plateau),
                                r_cut=rim_spec.r_cut,
                                has_outer_clamp=rim_spec.has_outer_clamp,
                                z_clamp_cl=0.0,
                                tool=tool,
                                radial_allowance=0.0,
                            )
                            z_cl_rim_grid = evaluate_analytical_rim_cl(grid.radius_map, rim_spec)
                            r_rim_contact = r_rim_contact_fin
                        z_cl = np.maximum(z_cl_interior, z_cl_rim_grid).astype(np.float32)
                    else:
                        target_fin = target_z.astype(np.float32)
                        if blank.rim_margin <= 1e-5:
                            target_fin = np.where(
                                grid.blank_mask, target_fin, -float(blank.thickness)
                            ).astype(np.float32)
                        else:
                            target_fin = np.where(grid.cut_mask, target_fin, 0.0).astype(np.float32)
                        z_cl_fin = compute_surface_contact_z(
                            target_fin, cl_kernel_fin.di, cl_kernel_fin.dj, cl_kernel_fin.dz, adaptive_tiles=use_adaptive
                        )
                        z_cl = np.where(
                            unreachable_mask, np.minimum(z_cl, z_cl_fin), z_cl
                        ).astype(np.float32)
                        z_cl_interior = z_cl
                elif (
                    rim_spec is not None
                    and not rim_top_needs_cut
                    and later_r_rim_contact_max < (r_rim_contact - 1e-4)
                ):
                    rim_annulus_unreachable = True

        total_depth_span = abs(float(z_cl[grid.cut_mask].min()))
        naive_num_depths = max(1, int(math.ceil(total_depth_span / max(op.max_stepdown, 1e-4))))
        coin_cut_area = math.pi * (r_limit ** 2)
        naive_cut_length_estimate = naive_num_depths * (coin_cut_area / max(op.stepover, 1e-3))

        if op.strategy == StrategyType.WATERLINE_ROUGH:
            z_min = float(z_cl[grid.cut_mask].min())
            if z_min < -1e-4:
                levels = list(np.arange(-float(op.max_stepdown), z_min - 1e-5, -float(op.max_stepdown)))
                if not levels or abs(levels[-1] - z_min) > 0.015:
                    levels.append(z_min)

                slice_thresh = max(0.01, float(op.rest_threshold))
                stride_ms = max(1, int(round(0.025 / max(dx, 1e-4))))

                for lvl_idx, z_lvl in enumerate(levels):
                    contact_now = compute_surface_contact_z(
                        planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
                    )
                    z_slice = np.maximum(np.float32(z_lvl), z_cl).astype(np.float32)
                    slice_diff = (contact_now - z_slice).astype(np.float32)
                    need_cut = (
                        grid.cut_mask
                        & (z_cl <= (z_lvl + 0.35 * op.max_stepdown))
                        & (slice_diff > slice_thresh)
                    )
                    if not np.any(need_cut):
                        continue

                    ang = (float(op.raster_angle_deg) + 90.0 * (lvl_idx % 2)) % 180.0
                    below_rim_slice = rim_spec is not None and float(z_lvl) < (rim_spec.z_rim_cl - 1e-4)

                    lvl_chains: List[CutChain] = []
                    z_surf_lvl = (
                        np.maximum(np.float32(z_lvl), z_cl_interior).astype(np.float32)
                        if rim_spec is not None
                        else z_slice
                    )
                    r_scan_lvl = r_limit
                    r_contour_max = r_limit - 0.15 * float(op.stepover)

                    # 1. Analytical circular rim pass FIRST (before scanlines!)
                    if below_rim_slice and rim_spec is not None:
                        h_slice = max(0.0, rim_spec.z_rim_cl - float(z_lvl))
                        r_slice_contact = min(
                            r_limit,
                            _compute_rim_contact_radius(rim_spec.r_inner, h_slice, tool, op.stock_to_leave_xy),
                        )
                        r_contour_max = max(0.2, r_slice_contact - 0.35 * float(op.stepover))
                        rim_chains = _generate_circular_rim_chains(
                            r_ring=r_slice_contact,
                            z_interior_surface=z_surf_lvl,
                            grid=grid,
                            role="rough_layer",
                            rim_spec=rim_spec,
                            activity_diff_grid=slice_diff,
                            min_diff_threshold=slice_thresh,
                            start_angle_rad=0.0,
                            pass_group=lvl_idx,
                            r_outer_probe_max=r_slice_contact,
                            reverse_dir=reverse_dir,
                        )
                        if rim_chains:
                            lvl_chains.extend(rim_chains)
                            segs_r = _chains_to_segments_array(rim_chains)
                            if segs_r.shape[0] > 0:
                                stamp_toolpath_into_stock(planning_stock, segs_r, x0, y0, dx, tool=tool)
                            if len(rim_chains) == 1 and not rim_chains[0].reversible:
                                r_scan_lvl = max(0.2, r_slice_contact - 0.55 * float(op.stepover))
                            else:
                                r_scan_lvl = r_slice_contact
                        else:
                            r_scan_lvl = r_slice_contact

                    # 2. Smooth marching-squares iso-contours along interior cliff walls at z_lvl
                    contour_act = binary_dilation(need_cut, iterations=2) & grid.cut_mask
                    wall_src = z_cl_interior if rim_spec is not None else z_cl
                    wall_chains = _extract_smooth_isocontours(
                        field=wall_src,
                        level=float(z_lvl) + 0.008,
                        z_surface=z_surf_lvl,
                        z_cl_guard=z_cl,
                        grid=grid,
                        role="rough_layer",
                        r_max=r_contour_max,
                        stepover=float(op.stepover),
                        rim_spec=rim_spec,
                        active_region_mask=contour_act,
                        z_floor=float(z_lvl),
                        outward_shift=1.40 * stride_ms * dx,
                        smooth_field_before_ms=True,
                        symmetric_cliff_band=True,
                        stride=stride_ms,
                        pass_group=lvl_idx,
                        priority=1,
                        reverse_dir=reverse_dir,
                        z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                        rim_top_needs_cut=(not below_rim_slice),
                    )
                    if wall_chains:
                        if len(wall_chains) > 2:
                            wall_chains = _order_chains_nearest_neighbor(wall_chains)
                        lvl_chains.extend(wall_chains)
                        segs_w = _chains_to_segments_array(wall_chains)
                        if segs_w.shape[0] > 0:
                            stamp_toolpath_into_stock(planning_stock, segs_w, x0, y0, dx, tool=tool)

                    # 3. Recompute remaining uncut pocket interior & clear with parallel scanlines
                    if lvl_chains:
                        contact_now = compute_surface_contact_z(
                            planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
                        )
                        slice_diff = (contact_now - z_slice).astype(np.float32)
                        need_cut = (
                            grid.cut_mask
                            & (z_cl <= (z_lvl + 0.35 * op.max_stepdown))
                            & (slice_diff > slice_thresh)
                        )

                    if np.any(need_cut) and r_scan_lvl > 0.2:
                        scan_chains = _generate_scanline_chains(
                            z_cut_surface=z_surf_lvl,
                            active_mask_grid=need_cut,
                            grid=grid,
                            stepover=float(op.stepover),
                            angle_deg=ang,
                            role="rough_layer",
                            r_limit=r_scan_lvl,
                            zig_zag=True,
                            rim_spec=rim_spec,
                            z_cl_guard=z_cl,
                            pass_group=lvl_idx,
                            reverse_dir=reverse_dir,
                            z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                            rim_top_needs_cut=(not below_rim_slice),
                        )
                        if scan_chains:
                            scan_chains = _order_chains_nearest_neighbor(scan_chains)
                            segs_s = _chains_to_segments_array(scan_chains)
                            if segs_s.shape[0] > 0:
                                stamp_toolpath_into_stock(planning_stock, segs_s, x0, y0, dx, tool=tool)
                            lvl_chains.extend(scan_chains)

                    chains.extend(lvl_chains)

        else:
            # Finishing or Rest-Detail strategies
            skip_finished = op.skip_finished_areas or (op.strategy == StrategyType.REST_DETAIL)
            contact_planning = contact_initial
            if draft_chains:
                chains.extend(draft_chains)
                segs_draft = _chains_to_segments_array(draft_chains)
                if segs_draft.shape[0] > 0:
                    stamp_toolpath_into_stock(planning_stock, segs_draft, x0, y0, dx, tool=tool)
                    contact_planning = compute_surface_contact_z(
                        planning_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
                    )
            pre_chains: List[CutChain] = []
            if op.smart_multi_depth:
                eff_d = (
                    max(float(tool.tip_diameter), 0.25)
                    if tool.tool_type in (ToolType.V_ENGRAVE, ToolType.TAPERED_BALL)
                    else float(tool.diameter)
                )
                pre_chains, pre_relief_passes = _generate_smart_prerelief_passes(
                    z_cl=z_cl,
                    contact_initial=contact_planning,
                    planning_stock=planning_stock,
                    phys_kernel=phys_kernel,
                    tool=tool,
                    grid=grid,
                    op=op,
                    tool_diameter=eff_d,
                    r_limit=r_limit,
                    z_cl_interior=z_cl_interior if rim_spec is not None else None,
                    rim_spec=rim_spec,
                    r_rim_contact=(
                        r_rim_contact if (rim_spec is not None and not rim_top_needs_cut) else None
                    ),
                    reverse_dir=reverse_dir,
                    outside_in=(
                        outside_in
                        if op.strategy == StrategyType.SPIRAL_FINISH
                        else (op.radial_direction != "inside_out")
                    ),
                    skip_finished=skip_finished,
                    rim_top_needs_cut=rim_top_needs_cut,
                    adaptive_tiles=use_adaptive,
                )
                chains.extend(pre_chains)

            rest_diff = (contact_planning - z_cl).astype(np.float32)

            main_role: ChainRole = "rest_detail" if op.strategy == StrategyType.REST_DETAIL else "finish"
            z_main_surf = z_cl_interior if rim_spec is not None else z_cl
            main_grp = 10

            if op.strategy == StrategyType.SPIRAL_FINISH:
                full_continuous = not skip_finished
                spiral_stock = planning_stock.copy() if skip_finished else None
                ring_chains: List[CutChain] = []

                ring_grp = main_grp if outside_in else (main_grp + 1)
                spiral_grp = (main_grp + 1) if outside_in else main_grp
                tight_collar_used = False

                if rim_spec is not None and r_rim_contact > 0.25:
                    if rim_annulus_unreachable and tighten_unreachable and not rim_top_needs_cut:
                        tight_collar_used = True
                        r_collar_in = max(0.25, later_r_rim_contact_max)
                        n_unreach_rings = max(
                            1,
                            int(math.ceil((r_rim_contact - r_collar_in) / max(eff_unreachable_step, 0.01))) + 1,
                        )
                        cur_ang = 0.0
                        r_innermost_collar = r_rim_contact
                        for k_u in range(n_unreach_rings):
                            r_k = r_rim_contact - k_u * eff_unreachable_step
                            if r_k < (r_collar_in - 0.5 * eff_unreachable_step) or r_k <= 0.25:
                                break
                            rc = _generate_circular_rim_chains(
                                r_ring=r_k,
                                z_interior_surface=z_main_surf,
                                grid=grid,
                                role=main_role,
                                rim_spec=rim_spec,
                                activity_diff_grid=rest_diff if skip_finished else None,
                                min_diff_threshold=float(op.rest_threshold) if skip_finished else 0.0,
                                start_angle_rad=cur_ang,
                                pass_group=ring_grp,
                                r_outer_probe_max=r_rim_contact,
                                reverse_dir=reverse_dir,
                            )
                            if rc:
                                ring_chains.extend(rc)
                                cur_ang = math.atan2(
                                    float(rc[-1].points[-1, 1]), float(rc[-1].points[-1, 0])
                                )
                                if len(rc) == 1 and not rc[0].reversible:
                                    r_innermost_collar = r_k
                    else:
                        # Emit circular rim collar FIRST so neither outside-in nor center-out spiral
                        # pokes redundant fragments into the rim wall.
                        ring_chains = _generate_circular_rim_chains(
                            r_ring=r_rim_contact,
                            z_interior_surface=z_main_surf,
                            grid=grid,
                            role=main_role,
                            rim_spec=rim_spec,
                            activity_diff_grid=rest_diff if skip_finished else None,
                            min_diff_threshold=float(op.rest_threshold) if skip_finished else 0.0,
                            start_angle_rad=0.0,
                            pass_group=main_grp,
                            r_outer_probe_max=r_rim_contact,
                            reverse_dir=reverse_dir,
                        )
                    if skip_finished and spiral_stock is not None and ring_chains:
                        segs_ring = _chains_to_segments_array(ring_chains)
                        if segs_ring.shape[0] > 0:
                            stamp_toolpath_into_stock(spiral_stock, segs_ring, x0, y0, dx, tool=tool)

                if rim_spec is not None and not rim_top_needs_cut:
                    if tight_collar_used:
                        r_spiral = max(0.2, r_innermost_collar - 0.55 * eff_unreachable_step)
                    elif len(ring_chains) == 1 and not ring_chains[0].reversible:
                        r_spiral = max(0.2, r_rim_contact - 0.55 * float(op.stepover))
                    else:
                        r_spiral = r_rim_contact
                else:
                    r_spiral = r_limit
                    if full_continuous and op.rest_machining:
                        need_any = grid.cut_mask & (rest_diff > 0.012)
                        if np.any(need_any):
                            r_spiral = min(r_limit, float(grid.radius_map[need_any].max()) + 2.0 * float(op.stepover))

                unreach_cliff_chains: List[CutChain] = []
                if unreachable_mask is not None and tighten_unreachable and np.any(unreachable_mask):
                    r_unreach_max = (
                        min(r_spiral, later_r_rim_contact_max - 2.0 * dx)
                        if (rim_spec is not None and not rim_top_needs_cut and later_r_rim_contact_max > 0.0)
                        else r_spiral
                    )
                    interior_unreach = (
                        unreachable_mask & (z_cl < -1e-4) & (grid.radius_map < r_unreach_max)
                    )
                    if np.any(interior_unreach):
                        unreach_cliff_chains, _ = _generate_steep_cliff_and_fillet_contours(
                            z_surface=z_main_surf,
                            z_cl_guard=z_cl,
                            grid=grid,
                            role=main_role,
                            stepover=eff_unreachable_step,
                            max_stepdown=float(op.max_stepdown),
                            r_max=r_unreach_max,
                            rim_spec=rim_spec,
                            raw_rest_mask=interior_unreach,
                            grad_threshold=0.65,
                            n_toe_rings=None,
                            pass_group=main_grp + 50,
                            smart_multi_depth=bool(op.smart_multi_depth),
                            tool=tool,
                            reverse_dir=reverse_dir,
                            z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                            rim_top_needs_cut=rim_top_needs_cut,
                        )
                        if skip_finished and spiral_stock is not None and unreach_cliff_chains:
                            segs_uc = _chains_to_segments_array(unreach_cliff_chains)
                            if segs_uc.shape[0] > 0:
                                stamp_toolpath_into_stock(spiral_stock, segs_uc, x0, y0, dx, tool=tool)

                if skip_finished:
                    if ring_chains or unreach_cliff_chains:
                        contact_sp = compute_surface_contact_z(
                            spiral_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
                        )
                        rest_diff_sp = (contact_sp - z_cl).astype(np.float32)
                    else:
                        rest_diff_sp = rest_diff
                    raw_rest = grid.cut_mask & (z_cl < -1e-4) & (rest_diff_sp > float(op.rest_threshold))
                    dilate_iters = max(1, int(round((1.0 * op.stepover) / grid.dx)))
                    if raw_rest.size > 400_000:
                        box_r = min(dilate_iters, 10)
                        active_mask: Optional[np.ndarray] = (
                            _van_herk_box_max_2d(raw_rest.astype(np.float32), box_r) > 0.5
                        ) & grid.cut_mask
                    else:
                        active_mask = binary_dilation(raw_rest, iterations=min(dilate_iters, 6)) & grid.cut_mask
                else:
                    active_mask = grid.cut_mask & (z_cl < -1e-4)

                spiral_chains = _generate_spiral_chains(
                    z_cl=z_main_surf,
                    active_mask_grid=None if full_continuous else active_mask,
                    grid=grid,
                    stepover=float(op.stepover),
                    outside_in=outside_in,
                    r_limit=r_spiral,
                    role=main_role,
                    rim_spec=rim_spec,
                    z_cl_guard=z_cl,
                    pass_group=spiral_grp,
                    reverse_dir=reverse_dir,
                    z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                    rim_top_needs_cut=rim_top_needs_cut,
                )
                if skip_finished and len(spiral_chains) > 2:
                    spiral_chains = _order_chains_nearest_neighbor(spiral_chains)

                # Phase-align outer circular rim collar to meet spiral start (outside_in)
                # or spiral end (inside_out) smoothly without cross-coin rapids
                if not tight_collar_used and ring_chains and rim_spec is not None and r_rim_contact > 0.25:
                    if outside_in:
                        if spiral_chains:
                            sp0 = spiral_chains[0].points[0]
                            anchor_theta = math.atan2(float(sp0[1]), float(sp0[0]))
                        else:
                            anchor_theta = 0.0
                    else:
                        if spiral_chains:
                            sp_end = spiral_chains[-1].points[-1]
                            anchor_theta = math.atan2(float(sp_end[1]), float(sp_end[0]))
                        else:
                            anchor_theta = 0.0
                    ring_chains = _generate_circular_rim_chains(
                        r_ring=r_rim_contact,
                        z_interior_surface=z_main_surf,
                        grid=grid,
                        role=main_role,
                        rim_spec=rim_spec,
                        activity_diff_grid=rest_diff if skip_finished else None,
                        min_diff_threshold=float(op.rest_threshold) if skip_finished else 0.0,
                        start_angle_rad=anchor_theta,
                        pass_group=ring_grp,
                        r_outer_probe_max=r_rim_contact,
                        reverse_dir=reverse_dir,
                    )

                if outside_in:
                    chains.extend(ring_chains)
                    chains.extend(unreach_cliff_chains)
                    chains.extend(spiral_chains)
                else:
                    chains.extend(spiral_chains)
                    chains.extend(unreach_cliff_chains)
                    chains.extend(ring_chains)

            else:
                # RASTER_FINISH or REST_DETAIL
                collar_chains: List[CutChain] = []
                r_scan_main = r_limit
                r_cliff_max = r_limit - 0.15 * float(op.stepover)

                # 1. Emit analytical circular rim collar FIRST (adaptive width in REST_DETAIL / skip_finished
                #    so the entire uncut rim fillet from prior rougher/ball tools is cleared by true circles!)
                if rim_spec is not None and r_rim_contact > 0.25:
                    if not rim_top_needs_cut:
                        ring_step = float(op.stepover) * (0.85 if skip_finished else 1.0)
                        use_tight_rim = rim_annulus_unreachable and tighten_unreachable
                        if skip_finished:
                            max_collar = min(64 if use_tight_rim else 36, max(4, int(math.ceil(1.30 / max(eff_unreachable_step if use_tight_rim else ring_step, 0.015))) + 2))
                        elif use_tight_rim:
                            max_collar = min(64, max(2, int(math.ceil((r_rim_contact - max(0.25, later_r_rim_contact_max)) / max(eff_unreachable_step, 0.01))) + 2))
                        else:
                            max_collar = 2

                        r_innermost_full: Optional[float] = None
                        cur_ang = 0.0
                        had_active_ring = False
                        th_chk = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False, dtype=np.float32)
                        cos_chk = np.cos(th_chk).astype(np.float32)
                        sin_chk = np.sin(th_chk).astype(np.float32)
                        r_k = r_rim_contact
                        for k_ring in range(max_collar):
                            if r_k <= 0.25:
                                break
                            in_unreach_rim = use_tight_rim and (r_k > (later_r_rim_contact_max - 0.5 * eff_unreachable_step))
                            step_k = eff_unreachable_step if in_unreach_rim else ring_step
                            if (not skip_finished) and use_tight_rim and (not in_unreach_rim) and k_ring >= 1:
                                # Emit one overlap transition ring just inside later_r_rim_contact_max, then stop
                                pass

                            emit_overlap_and_stop = False
                            if skip_finished and k_ring >= 1:
                                r_p_lo = max(0.1, r_k - 0.55 * dx)
                                r_p_hi = min(r_rim_contact, r_k + 0.55 * dx)
                                d_max_k = 0.0
                                for r_p in (r_p_lo, r_k, r_p_hi):
                                    d_chk = _sample_grid_bilinear_vec(
                                        rest_diff,
                                        np.float32(r_p) * cos_chk,
                                        np.float32(r_p) * sin_chk,
                                        x0,
                                        y0,
                                        dx,
                                    )
                                    d_max_k = max(d_max_k, float(d_chk.max()))
                                if d_max_k <= float(op.rest_threshold):
                                    if had_active_ring:
                                        emit_overlap_and_stop = True
                                    elif k_ring >= 2:
                                        break

                            rc = _generate_circular_rim_chains(
                                r_ring=r_k,
                                z_interior_surface=z_main_surf,
                                grid=grid,
                                role=main_role,
                                rim_spec=rim_spec,
                                activity_diff_grid=(
                                    None if (not skip_finished or emit_overlap_and_stop) else rest_diff
                                ),
                                min_diff_threshold=(
                                    0.0 if (not skip_finished or emit_overlap_and_stop) else float(op.rest_threshold)
                                ),
                                start_angle_rad=cur_ang,
                                pass_group=main_grp,
                                r_outer_probe_max=r_rim_contact,
                                reverse_dir=reverse_dir,
                            )
                            if not rc and skip_finished and had_active_ring and not emit_overlap_and_stop:
                                emit_overlap_and_stop = True
                                rc = _generate_circular_rim_chains(
                                    r_ring=r_k,
                                    z_interior_surface=z_main_surf,
                                    grid=grid,
                                    role=main_role,
                                    rim_spec=rim_spec,
                                    activity_diff_grid=None,
                                    min_diff_threshold=0.0,
                                    start_angle_rad=cur_ang,
                                    pass_group=main_grp,
                                    r_outer_probe_max=r_rim_contact,
                                    reverse_dir=reverse_dir,
                                )
                            if not rc:
                                if emit_overlap_and_stop or (skip_finished and k_ring >= 2):
                                    break
                                r_k -= step_k
                                continue

                            if not emit_overlap_and_stop:
                                had_active_ring = True
                            collar_chains.extend(rc)
                            cur_ang = math.atan2(float(rc[-1].points[-1, 1]), float(rc[-1].points[-1, 0]))
                            if len(rc) == 1 and not rc[0].reversible:
                                r_innermost_full = r_k
                            if emit_overlap_and_stop:
                                break
                            if (not skip_finished) and use_tight_rim and (not in_unreach_rim):
                                break
                            r_k -= step_k

                        if r_innermost_full is not None:
                            last_step = (
                                eff_unreachable_step
                                if (use_tight_rim and r_innermost_full >= (later_r_rim_contact_max - eff_unreachable_step))
                                else float(op.stepover)
                            )
                            r_scan_main = max(0.2, r_innermost_full - 0.55 * last_step)
                            r_cliff_max = max(0.2, r_innermost_full - 0.30 * last_step)
                        else:
                            r_scan_main = r_rim_contact
                            r_cliff_max = max(0.2, r_rim_contact - 0.25 * float(op.stepover))
                    else:
                        rc = _generate_circular_rim_chains(
                            r_ring=r_rim_contact,
                            z_interior_surface=z_main_surf,
                            grid=grid,
                            role=main_role,
                            rim_spec=rim_spec,
                            activity_diff_grid=rest_diff if skip_finished else None,
                            min_diff_threshold=float(op.rest_threshold) if skip_finished else 0.0,
                            start_angle_rad=0.0,
                            pass_group=main_grp,
                            r_outer_probe_max=r_rim_contact,
                            reverse_dir=reverse_dir,
                        )
                        collar_chains.extend(rc)
                        r_cliff_max = max(0.2, r_rim_contact - 0.30 * float(op.stepover))

                # 2. Trace smooth continuous contours along steep interior cliffs & cliff-toe fillets
                raw_rest_init = (
                    (grid.cut_mask & (z_cl < -1e-4) & (rest_diff > float(op.rest_threshold)))
                    if skip_finished
                    else None
                )
                cliff_chains, steep_band_mask = _generate_steep_cliff_and_fillet_contours(
                    z_surface=z_main_surf,
                    z_cl_guard=z_cl,
                    grid=grid,
                    role=main_role,
                    stepover=float(op.stepover),
                    max_stepdown=float(op.max_stepdown),
                    r_max=r_cliff_max,
                    rim_spec=rim_spec,
                    raw_rest_mask=raw_rest_init,
                    grad_threshold=0.70 if op.strategy == StrategyType.REST_DETAIL else 0.85,
                    n_toe_rings=None if op.strategy == StrategyType.REST_DETAIL else 2,
                    pass_group=main_grp,
                    smart_multi_depth=bool(op.smart_multi_depth),
                    tool=tool,
                    reverse_dir=reverse_dir,
                    z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                    rim_top_needs_cut=rim_top_needs_cut,
                )

                unreach_cliff_chains: List[CutChain] = []
                if unreachable_mask is not None and tighten_unreachable and np.any(unreachable_mask):
                    r_unreach_max = (
                        min(r_cliff_max, later_r_rim_contact_max - 2.0 * dx)
                        if (rim_spec is not None and not rim_top_needs_cut and later_r_rim_contact_max > 0.0)
                        else r_cliff_max
                    )
                    interior_unreach = (
                        unreachable_mask & (z_cl < -1e-4) & (grid.radius_map < r_unreach_max)
                    )
                    if np.any(interior_unreach):
                        unreach_cliff_chains, _ = _generate_steep_cliff_and_fillet_contours(
                            z_surface=z_main_surf,
                            z_cl_guard=z_cl,
                            grid=grid,
                            role=main_role,
                            stepover=eff_unreachable_step,
                            max_stepdown=float(op.max_stepdown),
                            r_max=r_unreach_max,
                            rim_spec=rim_spec,
                            raw_rest_mask=interior_unreach,
                            grad_threshold=0.65,
                            n_toe_rings=None,
                            pass_group=main_grp + 50,
                            smart_multi_depth=bool(op.smart_multi_depth),
                            tool=tool,
                            reverse_dir=reverse_dir,
                            z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                            rim_top_needs_cut=rim_top_needs_cut,
                        )

                # Stamp pre-relief, circular rim collar, and cliff/fillet contours onto stage_stock when skip_finished
                prior_smooth_chains = pre_chains + collar_chains + cliff_chains + unreach_cliff_chains
                chains.extend(collar_chains)
                chains.extend(cliff_chains)
                chains.extend(unreach_cliff_chains)

                # 3. Recompute active_mask for interior parallel scanlines:
                #    - When skip_finished/REST_DETAIL: scan ONLY remaining uncut pockets not cleared by smooth contours.
                #    - When full RASTER_FINISH: sweep unbroken interior scanlines inside r_scan_main while smooth
                #      collar + cliff/toe contours eliminate rim & cliff-wall cusps without chopping scanlines!
                if skip_finished:
                    s_stg = max(1, int(round(0.03 / max(dx, 1e-4)))) if dx < 0.022 else 1
                    if prior_smooth_chains:
                        segs_smooth = _chains_to_segments_array(prior_smooth_chains)
                        if s_stg == 1:
                            stage_stock = planning_stock.copy()
                            if segs_smooth.shape[0] > 0:
                                stamp_toolpath_into_stock(stage_stock, segs_smooth, x0, y0, dx, tool=tool)
                            contact_after_smooth = compute_surface_contact_z(
                                stage_stock, phys_kernel.di, phys_kernel.dj, phys_kernel.dz, adaptive_tiles=use_adaptive
                            )
                            rem_after_smooth = (contact_after_smooth - z_cl).astype(np.float32)
                            raw_rest_rem = grid.cut_mask & (z_cl < -1e-4) & (rem_after_smooth > float(op.rest_threshold))
                            if cliff_chains and np.any(raw_rest_rem):
                                raw_rest_rem = _clean_isolated_steep_flecks_numba(raw_rest_rem, steep_band_mask)
                        else:
                            dx_stg = dx * s_stg
                            stage_stock_sub = np.ascontiguousarray(
                                planning_stock[::s_stg, ::s_stg], dtype=np.float32
                            ).copy()
                            if segs_smooth.shape[0] > 0:
                                stamp_toolpath_into_stock(stage_stock_sub, segs_smooth, x0, y0, dx_stg, tool=tool)
                            stg_kernel = build_tool_kernel(
                                tool=tool, dx=dx_stg, radial_allowance=0.0, max_active_depth=2.5
                            )
                            contact_sub = compute_surface_contact_z(
                                stage_stock_sub, stg_kernel.di, stg_kernel.dj, stg_kernel.dz, adaptive_tiles=use_adaptive
                            )
                            z_cl_sub = z_cl[::s_stg, ::s_stg]
                            cut_sub = grid.cut_mask[::s_stg, ::s_stg]
                            raw_sub = (
                                cut_sub
                                & (z_cl_sub < -1e-4)
                                & ((contact_sub - z_cl_sub) > float(op.rest_threshold))
                            )
                            if cliff_chains and np.any(raw_sub):
                                raw_sub = _clean_isolated_steep_flecks_numba(
                                    np.ascontiguousarray(raw_sub),
                                    np.ascontiguousarray(steep_band_mask[::s_stg, ::s_stg]),
                                )
                            ny_f, nx_f = grid.shape
                            ii_s = np.minimum(np.arange(ny_f) // s_stg, raw_sub.shape[0] - 1)
                            jj_s = np.minimum(np.arange(nx_f) // s_stg, raw_sub.shape[1] - 1)
                            raw_rest_rem = raw_sub[np.ix_(ii_s, jj_s)] & grid.cut_mask
                    else:
                        raw_rest_rem = grid.cut_mask & (z_cl < -1e-4) & (rest_diff > float(op.rest_threshold))
                        if cliff_chains and np.any(raw_rest_rem):
                            raw_rest_rem = _clean_isolated_steep_flecks_numba(raw_rest_rem, steep_band_mask)
                    if np.any(raw_rest_rem):
                        dilate_iters = max(1, int(round((0.85 * op.stepover) / grid.dx)))
                        if raw_rest_rem.size > 400_000:
                            box_r = min(dilate_iters, 8)
                            active_mask = (
                                _van_herk_box_max_2d(raw_rest_rem.astype(np.float32), box_r) > 0.5
                            ) & grid.cut_mask
                        else:
                            active_mask = binary_dilation(raw_rest_rem, iterations=min(dilate_iters, 5)) & grid.cut_mask
                    else:
                        active_mask = None
                else:
                    active_mask = grid.cut_mask & (z_cl < -1e-4)

                if active_mask is not None and np.any(active_mask) and r_scan_main > 0.2:
                    main_chains = _generate_scanline_chains(
                        z_cut_surface=z_main_surf,
                        active_mask_grid=active_mask,
                        grid=grid,
                        stepover=float(op.stepover),
                        angle_deg=float(op.raster_angle_deg),
                        role=main_role,
                        r_limit=r_scan_main,
                        zig_zag=True,
                        rim_spec=rim_spec,
                        z_cl_guard=z_cl,
                        pass_group=main_grp + 200,
                        reverse_dir=reverse_dir,
                        z_cl_interior_guard=z_cl_interior if rim_spec is not None else None,
                        rim_top_needs_cut=rim_top_needs_cut,
                    )
                    if skip_finished and len(main_chains) > 2:
                        main_chains = _order_chains_nearest_neighbor(main_chains)
                    chains.extend(main_chains)

    # Stock-aware intra-operation redundant-cut & micro-plunge pruning
    chains = _prune_redundant_chains_against_stock(
        chains=chains,
        initial_stock=initial_planning_stock,
        grid=grid,
        tool=tool,
        op=op,
        r_rim_contact=r_rim_contact,
    )

    # Polar area mask clipping (if enabled)
    chains = _clip_chains_to_polar_area_mask(chains, op)

    # Option #3 (bvh_mesh): Exact continuous BVH drop-cutter Z evaluation for finishing chains
    if (
        getattr(blank, "finish_surface_mode", "uniform") == "bvh_mesh"
        and mesh_tris_coin is not None
        and op.strategy in (StrategyType.SPIRAL_FINISH, StrategyType.RASTER_FINISH)
        and chains
    ):
        finish_chain_indices = [
            idx for idx, ch in enumerate(chains) if ch.role == "finish" and ch.points.shape[0] > 0
        ]
        if finish_chain_indices:
            xy_blocks = [
                np.ascontiguousarray(chains[idx].points[:, :2], dtype=np.float32)
                for idx in finish_chain_indices
            ]
            pts_xy = np.ascontiguousarray(np.vstack(xy_blocks), dtype=np.float32)
            if side_setup is not None:
                z_bottom_floor = -(
                    float(side_setup.face_depth)
                    + float(side_setup.top_offset)
                    + float(side_setup.relief_depth)
                )
            elif np.any(grid.cut_mask):
                z_bottom_floor = float(target_z[grid.cut_mask].min())
            else:
                z_bottom_floor = float(target_z.min())

            z_bvh = eval_mesh_drop_cutter_points(
                mesh_tris_coin,
                pts_xy,
                tool,
                radial_allowance=float(op.stock_to_leave_xy),
                z_floor=z_bottom_floor,
            )
            if z_bvh is not None and z_bvh.shape[0] == pts_xy.shape[0]:
                z_bvh = (
                    np.maximum(z_bvh, np.float32(z_bottom_floor)) + np.float32(op.stock_to_leave_z)
                ).astype(np.float32)
                if rim_spec is not None:
                    z_rim_req = evaluate_analytical_rim_cl(
                        np.hypot(pts_xy[:, 0], pts_xy[:, 1]), rim_spec
                    )
                    z_bvh = np.maximum(z_bvh, z_rim_req + np.float32(5e-5)).astype(np.float32)
                elif rim_spec is None and blank.rim_margin > 1e-5:
                    clamp_spec_bvh = AnalyticalRimSpec(
                        r_inner=grid.cut_radius,
                        z_rim_cl=float(op.stock_to_leave_z),
                        r_cut=grid.cut_radius,
                        has_outer_clamp=True,
                        z_clamp_cl=float(op.stock_to_leave_z),
                        tool=tool,
                        radial_allowance=float(op.stock_to_leave_xy),
                    )
                    z_clamp_req = evaluate_analytical_rim_cl(
                        np.hypot(pts_xy[:, 0], pts_xy[:, 1]), clamp_spec_bvh
                    )
                    z_bvh = np.maximum(z_bvh, z_clamp_req + np.float32(5e-5)).astype(np.float32)
                z_floor_total = np.float32(z_bottom_floor + float(op.stock_to_leave_z))
                z_bvh = np.maximum(z_bvh, z_floor_total).astype(np.float32)

                cursor = 0
                eff_rim_spec_bvh = rim_spec
                if eff_rim_spec_bvh is None and blank.rim_margin > 1e-5:
                    eff_rim_spec_bvh = AnalyticalRimSpec(
                        r_inner=grid.cut_radius,
                        z_rim_cl=float(op.stock_to_leave_z),
                        r_cut=grid.cut_radius,
                        has_outer_clamp=True,
                        z_clamp_cl=float(op.stock_to_leave_z),
                        tool=tool,
                        radial_allowance=float(op.stock_to_leave_xy),
                    )
                rim_guard_params = (
                    extract_tool_profile_params(eff_rim_spec_bvh.tool, eff_rim_spec_bvh.radial_allowance)
                    if eff_rim_spec_bvh is not None
                    else None
                )
                updated_pts_list: List[np.ndarray] = []
                for idx in finish_chain_indices:
                    n_p = int(chains[idx].points.shape[0])
                    new_pts = chains[idx].points.copy()
                    new_pts[:, 2] = z_bvh[cursor : cursor + n_p]
                    updated_pts_list.append(new_pts)
                    cursor += n_p

                # Chordal BVH gouge-safety pass: sub-sample segments with steep Z change or long XY span
                # in a single batched BVH query and lift endpoints if any linear chord sags below the mesh.
                chord_step = max(0.35 * float(dx), 0.004)
                max_seg_flat = 1.05 * float(dx)
                qs3 = np.array([0.25, 0.50, 0.75], dtype=np.float32)

                fast3_xy_blocks: List[np.ndarray] = []
                fast3_meta: List[Tuple[int, np.ndarray, int]] = []  # (list_pos, seg_ks, start_idx)
                fast3_cursor = 0

                long_xy_blocks: List[np.ndarray] = []
                long_meta: List[Tuple[int, int, int, int]] = []  # (list_pos, seg_k, start_idx, n_q)
                long_cursor = 0

                for list_pos, new_pts in enumerate(updated_pts_list):
                    if new_pts.shape[0] < 2:
                        continue
                    dxy = new_pts[1:, :2] - new_pts[:-1, :2]
                    seg_lens = np.hypot(dxy[:, 0], dxy[:, 1])
                    dz_abs = np.abs(new_pts[1:, 2] - new_pts[:-1, 2])

                    # Fast vectorized 3-point sub-sampling for standard-length steep segments
                    fast_ks = np.nonzero(
                        (dz_abs > np.float32(5e-4))
                        & (seg_lens > np.float32(1e-7))
                        & (seg_lens <= np.float32(max_seg_flat))
                    )[0]
                    if fast_ks.size > 0:
                        p0 = new_pts[fast_ks, :2]
                        dp = dxy[fast_ks]
                        pts3 = (p0[:, None, :] + qs3[None, :, None] * dp[:, None, :]).reshape(-1, 2)
                        fast3_xy_blocks.append(pts3)
                        fast3_meta.append((list_pos, fast_ks, fast3_cursor))
                        fast3_cursor += int(pts3.shape[0])

                    # Variable-density sub-sampling for any long segments (> max_seg_flat)
                    long_ks = np.nonzero(seg_lens > np.float32(max_seg_flat))[0]
                    for seg_k_np in long_ks:
                        seg_k = int(seg_k_np)
                        s_len = float(seg_lens[seg_k])
                        n_q = max(3, min(64, int(math.ceil(s_len / chord_step))))
                        qs = (np.arange(1, n_q + 1, dtype=np.float32) / np.float32(n_q + 1))[:, None]
                        long_xy_blocks.append(new_pts[seg_k, :2] + qs * dxy[seg_k])
                        long_meta.append((list_pos, seg_k, long_cursor, n_q))
                        long_cursor += n_q

                all_sub_blocks = fast3_xy_blocks + long_xy_blocks
                if all_sub_blocks:
                    sub_xy_all = np.ascontiguousarray(np.vstack(all_sub_blocks), dtype=np.float32)
                    z_sub = eval_mesh_drop_cutter_points(
                        mesh_tris_coin,
                        sub_xy_all,
                        tool,
                        radial_allowance=float(op.stock_to_leave_xy),
                        z_floor=z_bottom_floor,
                    )
                    if z_sub is not None and z_sub.shape[0] == sub_xy_all.shape[0]:
                        z_sub = np.maximum(
                            np.maximum(z_sub, np.float32(z_bottom_floor)) + np.float32(op.stock_to_leave_z),
                            z_floor_total,
                        ).astype(np.float32)
                        for list_pos, fast_ks, s0 in fast3_meta:
                            new_pts = updated_pts_list[list_pos]
                            n_seg = int(fast_ks.size)
                            zms = z_sub[s0 : s0 + 3 * n_seg].reshape(n_seg, 3)
                            za = new_pts[fast_ks, 2][:, None]
                            zb = new_pts[fast_ks + 1, 2][:, None]
                            z_chords = (np.float32(1.0) - qs3[None, :]) * za + qs3[None, :] * zb
                            viol = np.any(z_chords < (zms + np.float32(2e-5)), axis=1)
                            if np.any(viol):
                                v_idx = np.nonzero(viol)[0]
                                v_ks = fast_ks[v_idx]
                                z_reqs = zms[v_idx].max(axis=1) + np.float32(5e-5)
                                np.maximum.at(new_pts[:, 2], v_ks, z_reqs)
                                np.maximum.at(new_pts[:, 2], v_ks + 1, z_reqs)
                        for list_pos, seg_k, s0, n_q in long_meta:
                            new_pts = updated_pts_list[list_pos]
                            za = float(new_pts[seg_k, 2])
                            zb = float(new_pts[seg_k + 1, 2])
                            zms = z_sub[fast3_cursor + s0 : fast3_cursor + s0 + n_q]
                            qs_1d = np.arange(1, n_q + 1, dtype=np.float32) / np.float32(n_q + 1)
                            z_chords = (np.float32(1.0) - qs_1d) * np.float32(za) + qs_1d * np.float32(zb)
                            if np.any(z_chords < (zms + np.float32(2e-5))):
                                z_req = np.float32(float(zms.max()) + 5e-5)
                                if new_pts[seg_k, 2] < z_req:
                                    new_pts[seg_k, 2] = z_req
                                if new_pts[seg_k + 1, 2] < z_req:
                                    new_pts[seg_k + 1, 2] = z_req

                for list_pos, idx in enumerate(finish_chain_indices):
                    new_pts = updated_pts_list[list_pos]
                    if eff_rim_spec_bvh is not None and rim_guard_params is not None:
                        t_code_r, r_shank_r, r_tip_r, half_ang_r, a_xy_r = rim_guard_params
                        _enforce_analytical_rim_gouge_safe_numba(
                            new_pts,
                            float(dx),
                            float(eff_rim_spec_bvh.r_inner),
                            float(eff_rim_spec_bvh.z_rim_cl),
                            float(eff_rim_spec_bvh.r_cut),
                            bool(eff_rim_spec_bvh.has_outer_clamp),
                            float(eff_rim_spec_bvh.z_clamp_cl),
                            t_code_r,
                            r_shank_r,
                            r_tip_r,
                            half_ang_r,
                            a_xy_r,
                        )
                    chains[idx] = replace(chains[idx], points=new_pts)

    # Link kept chains using initial stock contact for safe skim & rapid plunge heights
    move_xyz, move_kind, move_role, move_feed = _link_chains_into_moves_soa(
        chains=chains,
        contact_z_before_op=contact_initial,
        z_cl=z_cl,
        grid=grid,
        blank=blank,
        op=op,
        z_cl_interior=z_cl_interior if (rim_spec is not None and not rim_top_needs_cut) else None,
        rim_spec=rim_spec if (rim_spec is not None and not rim_top_needs_cut) else None,
    )

    # Simulate exact continuous physical material removal on `stock_work` across all kept cutting & plunge moves!
    seg_arr = extract_cut_plunge_segments_soa(move_xyz, move_kind)
    if seg_arr.shape[0] > 0:
        stamp_toolpath_into_stock(stock_work, seg_arr, x0, y0, dx, tool=tool)
        if op.strategy == StrategyType.CHAMFER_RIM:
            stock_work[~grid.blank_mask] = current_stock_z[~grid.blank_mask]

    # Compute rich statistics
    rapid_feed = 2500.0
    if move_xyz.shape[0] >= 2:
        cut_dist, pre_cut_dist, main_cut_dist, plunge_dist, rapid_dist = _compute_move_stats_numba(
            move_xyz, move_kind, move_role
        )
    else:
        cut_dist = 0.0
        pre_cut_dist = 0.0
        main_cut_dist = 0.0
        plunge_dist = 0.0
        rapid_dist = 0.0

    if move_feed is not None and move_xyz.shape[0] >= 2:
        dxyz = np.diff(move_xyz.astype(np.float64), axis=0)
        seg_d = np.sqrt(np.sum(dxyz * dxyz, axis=1))
        k_seg = move_kind[1:]
        f_seg = move_feed[1:].astype(np.float64)
        cut_mask_s = k_seg == MOVE_KIND_CUT
        eff_cut_f = np.where(f_seg > 1.0, f_seg, max(float(op.feed_xy), 1.0))
        cut_time_min = float(np.sum(seg_d[cut_mask_s] / eff_cut_f[cut_mask_s]))
    else:
        cut_time_min = cut_dist / max(op.feed_xy, 1.0)

    est_minutes = (
        cut_time_min
        + (plunge_dist / max(op.feed_z, 1.0))
        + (rapid_dist / rapid_feed)
    )
    est_sec = est_minutes * 60.0 * 1.15

    vol_removed = float(np.maximum(0.0, current_stock_z - stock_work)[grid.blank_mask].sum()) * (grid.dx ** 2)
    rest_thick = np.maximum(0.0, stock_work - target_z).astype(np.float32)
    rest_thick[~grid.cut_mask] = 0.0

    cut_cells = int(grid.cut_mask.sum())
    uncut_cells = int((rest_thick[grid.cut_mask] > 0.02).sum())
    uncut_pct = 100.0 * uncut_cells / max(cut_cells, 1)

    if naive_cut_length_estimate > 1.0 and cut_dist < naive_cut_length_estimate:
        saved_pct = 100.0 * (1.0 - cut_dist / naive_cut_length_estimate)
    else:
        saved_pct = 0.0

    stats = OperationStats(
        operation_id=op.id,
        operation_name=op.name,
        tool_name=tool.name,
        strategy=op.strategy.value,
        cut_distance_mm=round(cut_dist, 1),
        rapid_distance_mm=round(rapid_dist, 1),
        plunge_distance_mm=round(plunge_dist, 1),
        estimated_time_sec=round(est_sec, 1),
        pre_relief_passes=pre_relief_passes,
        pre_relief_cut_mm=round(pre_cut_dist, 1),
        main_cut_mm=round(main_cut_dist, 1),
        air_cut_saved_pct=round(max(0.0, saved_pct), 1),
        volume_removed_mm3=round(vol_removed, 2),
        remaining_uncut_area_pct=round(uncut_pct, 1),
    )

    opt_plan: Optional[Any] = None
    if chains and op.strategy in (
        StrategyType.WATERLINE_ROUGH,
        StrategyType.SPIRAL_FINISH,
        StrategyType.RASTER_FINISH,
        StrategyType.REST_DETAIL,
    ):
        from coincam.path_optimizer import build_optimizable_plan

        opt_plan = build_optimizable_plan(
            chains=chains,
            contact_z_before_op=contact_initial,
            z_cl=z_cl,
            grid=grid,
            blank=blank,
            op=op,
            z_cl_interior=z_cl_interior if (rim_spec is not None and not rim_top_needs_cut) else None,
            rim_spec=rim_spec if (rim_spec is not None and not rim_top_needs_cut) else None,
            tool_diameter=float(getattr(tool, "diameter", 0.0)),
            naive_cut_length_estimate=naive_cut_length_estimate,
            pre_relief_passes=pre_relief_passes,
            rapid_feed=rapid_feed,
            min_group_chains=4,
        )

    return OperationResult(
        op_id=op.id,
        moves=None,
        chains=chains,
        stats=stats,
        stock_after=stock_work,
        rest_thickness=rest_thick,
        move_xyz=move_xyz,
        move_kind=move_kind,
        move_role=move_role,
        move_feed=move_feed,
        opt_plan=opt_plan,
    )


# ---------------------------------------------------------------------------
# Anisotropic Appearance Fabrication (StrategyType.ANISOTROPIC_ENGRAVE)
# ---------------------------------------------------------------------------

def _get_coincam_rs():
    try:
        import _coincam_rs  # type: ignore
        return _coincam_rs
    except Exception:
        return None


def _relight_scalar_field_py(
    scalar: np.ndarray,
    dx_mm: float,
    relief_depth_mm: float,
    side_setup: SideReliefSetup,
) -> np.ndarray:
    """Blinn-Phong relighting of a [0, 1] scalar/height field for 3D-to-anisotropic shading."""
    z_mm = np.asarray(scalar, dtype=np.float32) * np.float32(max(float(relief_depth_mm), 0.05))
    dz_dy, dz_dx = np.gradient(z_mm, float(max(dx_mm, 1e-5)))

    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(z_mm, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + np.float32(1e-12))
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    az = math.radians(float(side_setup.aniso_relight_azimuth_deg))
    el = math.radians(float(side_setup.aniso_relight_elevation_deg))
    lx = math.cos(el) * math.cos(az)
    ly = math.cos(el) * math.sin(az)
    lz = math.sin(el)

    # View V = (0, 0, 1), Half-vector H = normalize(L + V)
    hx, hy, hz = lx, ly, lz + 1.0
    h_len = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-12
    hx /= h_len
    hy /= h_len
    hz /= h_len

    ndotl = np.clip(nx * np.float32(lx) + ny * np.float32(ly) + nz * np.float32(lz), 0.0, 1.0)
    ndoth = np.clip(nx * np.float32(hx) + ny * np.float32(hy) + nz * np.float32(hz), 0.0, 1.0)

    amb = np.float32(side_setup.aniso_relight_ambient)
    diff = np.float32(side_setup.aniso_relight_diffuse)
    spec = np.float32(side_setup.aniso_relight_specular)
    shin = float(side_setup.aniso_relight_shininess)
    contrast = np.float32(side_setup.aniso_relight_contrast)

    lum = amb + diff * ndotl + spec * np.power(ndoth, shin, dtype=np.float32)
    lum = (lum - np.float32(0.5)) * contrast + np.float32(0.5)
    return np.clip(lum, 0.0, 1.0).astype(np.float32)


def _preset_orientation_field_py(
    grid: CoinGrid,
    preset: str,
    freq: float,
) -> np.ndarray:
    """Compute procedural anisotropic orientation field theta in [0, pi) on grid."""
    xx = grid.xx.astype(np.float32)
    yy = grid.yy.astype(np.float32)
    rr = grid.radius_map.astype(np.float32)
    r_cut = float(max(grid.cut_radius, 1.0))
    phi = np.arctan2(yy, xx)
    pi_f = np.float32(math.pi)
    f = float(max(freq, 0.5))

    if preset == "concentric":
        theta = phi + np.float32(0.5 * math.pi)
    elif preset == "swirl":
        theta = phi + np.float32(f) * (rr / np.float32(r_cut))
    elif preset == "wave":
        theta = np.float32(0.5 * math.pi) * np.sin(np.float32(f * math.pi / r_cut) * xx)
    elif preset == "checker":
        cell = max(2.0 * r_cut / f, 0.25)
        ix = np.floor((xx + np.float32(r_cut)) / np.float32(cell)).astype(np.int32)
        iy = np.floor((yy + np.float32(r_cut)) / np.float32(cell)).astype(np.int32)
        theta = np.where(((ix + iy) & 1) == 0, np.float32(0.0), np.float32(0.5 * math.pi))
    elif preset == "guilloche":
        rn = rr / np.float32(r_cut)
        theta = (
            phi
            + np.float32(0.5 * math.pi)
            + np.float32(0.6) * np.sin(np.float32(f) * phi) * np.cos(np.float32(0.5 * math.pi * f) * rn)
        )
    else:
        # "sunburst" default: radial grooves with subtle frequency modulation
        theta = phi + np.float32(0.15) * np.sin(np.float32(f) * phi)

    return np.mod(theta, pi_f).astype(np.float32)


def _compute_orientation_field_py(
    scalar: np.ndarray,
    dx_mm: float,
    mapping_mode: str,
    light_az_deg: float,
    angle_min_deg: float,
    angle_max_deg: float,
    contour_perp: bool,
) -> np.ndarray:
    """Map [0, 1] scalar field to groove orientation angle theta in [0, pi)."""
    v = np.clip(np.asarray(scalar, dtype=np.float32), 0.0, 1.0)
    pi_f = np.float32(math.pi)

    if mapping_mode == "direct_angle":
        a0 = math.radians(float(angle_min_deg))
        a1 = math.radians(float(angle_max_deg))
        theta = np.float32(a0) + v * np.float32(a1 - a0)
        return np.mod(theta, pi_f).astype(np.float32)

    if mapping_mode == "contour_flow":
        gy, gx = np.gradient(v, float(max(dx_mm, 1e-5)))
        if contour_perp:
            theta = np.arctan2(gy, gx)
        else:
            theta = np.arctan2(gx, -gy)
        return np.mod(theta, pi_f).astype(np.float32)

    # Default "brightness" (Inria-style Kajiya-Kay shading match):
    # v=1 -> groove tangent perpendicular to light azimuth (brightest)
    # v=0 -> groove tangent parallel to light azimuth (darkest)
    az_rad = np.float32(math.radians(float(light_az_deg)))
    theta = az_rad + np.float32(0.5 * math.pi) - np.arccos(np.sqrt(v))
    return np.mod(theta, pi_f).astype(np.float32)


def compute_anisotropic_region_mask(
    norm_relief: np.ndarray,
    grid: CoinGrid,
    side_setup: SideReliefSetup,
    op: Optional[OperationParams] = None,
) -> np.ndarray:
    """
    Build uint8 (0/1) mask for anisotropic engraving & preview:
    respects raised coin rim, hybrid region mask (`all`, `field_only`, `model_only`, `rim_only`),
    `aniso_clearance_mm` erosion away from relief/rim boundaries, and optional op area mask.
    """
    region_mode = op.aniso_region_mask if op is not None else "all"
    thresh = float(op.aniso_field_threshold) if op is not None else 0.08
    clearance_mm = float(op.aniso_clearance_mm) if op is not None else 0.25

    if region_mode == "rim_only":
        if side_setup.add_coin_rim and float(side_setup.rim_width) > 0.0:
            r_outer = float(grid.cut_radius)
            r_inner = max(0.0, r_outer - float(side_setup.rim_width))
            eff_clear = max(0.0, clearance_mm)
            r_lo = r_inner + eff_clear
            r_hi = r_outer - eff_clear
            if r_lo < r_hi:
                mask = grid.cut_mask & (grid.radius_map >= r_lo) & (grid.radius_map <= r_hi)
            else:
                mask = np.zeros(grid.shape, dtype=bool)
        else:
            mask = np.zeros(grid.shape, dtype=bool)
    else:
        mask = grid.cut_mask.copy()
        if side_setup.add_coin_rim and float(side_setup.rim_width) > 0.0:
            r_inner = max(0.0, float(grid.cut_radius) - float(side_setup.rim_width))
            mask &= grid.radius_map < r_inner

        rs = _get_coincam_rs()
        used_rust_mask = False
        if rs is not None and hasattr(rs, "build_anisotropic_region_mask_rs"):
            try:
                mask_rs = rs.build_anisotropic_region_mask_rs(
                    np.ascontiguousarray(mask.astype(np.uint8)),
                    np.ascontiguousarray(norm_relief, dtype=np.float32),
                    float(grid.dx),
                    str(region_mode),
                    float(thresh),
                    float(clearance_mm),
                )
                mask = np.asarray(mask_rs, dtype=np.uint8) > 0
                used_rust_mask = True
            except Exception as exc:
                _logger.debug("build_anisotropic_region_mask_rs fallback: %s", exc)

        if not used_rust_mask:
            if region_mode == "field_only":
                raw_region = mask & (norm_relief <= thresh)
                if clearance_mm > 1e-5 and np.any(raw_region):
                    dist_mm = distance_transform_edt(raw_region) * float(grid.dx)
                    mask = dist_mm >= clearance_mm
                else:
                    mask = raw_region
            elif region_mode == "model_only":
                raw_region = mask & (norm_relief > thresh)
                if clearance_mm > 1e-5 and np.any(raw_region):
                    dist_mm = distance_transform_edt(raw_region) * float(grid.dx)
                    mask = dist_mm >= clearance_mm
                else:
                    mask = raw_region
            else:
                if clearance_mm > 1e-5 and side_setup.add_coin_rim and float(side_setup.rim_width) > 0.0:
                    r_inner = max(0.0, float(grid.cut_radius) - float(side_setup.rim_width) - clearance_mm)
                    mask &= grid.radius_map <= r_inner

        if used_rust_mask and region_mode == "all" and clearance_mm > 1e-5 and side_setup.add_coin_rim and float(side_setup.rim_width) > 0.0:
            r_inner_clear = max(0.0, float(grid.cut_radius) - float(side_setup.rim_width) - clearance_mm)
            mask &= grid.radius_map <= r_inner_clear

    if op is not None and getattr(op, "area_mask_enabled", False):
        mode = getattr(op, "area_mask_mode", "polar")
        if mode == "cartesian":
            xx = grid.xx
            yy = grid.yy
            if op.area_mask_x_min is not None:
                mask &= xx >= float(op.area_mask_x_min)
            if op.area_mask_x_max is not None:
                mask &= xx <= float(op.area_mask_x_max)
            if op.area_mask_y_min is not None:
                mask &= yy >= float(op.area_mask_y_min)
            if op.area_mask_y_max is not None:
                mask &= yy <= float(op.area_mask_y_max)
        else:
            rr = grid.radius_map
            if op.area_mask_r_min is not None:
                mask &= rr >= float(op.area_mask_r_min)
            if op.area_mask_r_max is not None:
                mask &= rr <= float(op.area_mask_r_max)
            if op.area_mask_angle_min_deg is not None or op.area_mask_angle_max_deg is not None:
                a_min = float(op.area_mask_angle_min_deg or 0.0) % 360.0
                a_max = float(op.area_mask_angle_max_deg if op.area_mask_angle_max_deg is not None else 360.0) % 360.0
                ang = np.degrees(np.arctan2(grid.yy, grid.xx)) % 360.0
                if a_min <= a_max:
                    mask &= (ang >= a_min) & (ang <= a_max)
                else:
                    mask &= (ang >= a_min) | (ang <= a_max)

    return mask.astype(np.uint8)


def sample_aniso_image_b_for_side(
    raw_img_b: np.ndarray,
    grid: CoinGrid,
    side_setup: SideReliefSetup,
) -> np.ndarray:
    """Transform and sample Image B onto `grid` using `side_setup.aniso_image_b_*` parameters."""
    from .geometry import sample_image_relief_transformed

    img_arr = np.asarray(raw_img_b, dtype=np.float32)
    if bool(side_setup.aniso_image_b_invert):
        img_arr = np.clip(np.float32(1.0) - img_arr, np.float32(0.0), np.float32(1.0))
    proxy_b = SideReliefSetup(
        source_type="heightmap",
        scale_pct=float(side_setup.aniso_image_b_scale_pct),
        aspect_ratio_x=1.0,
        offset_x=float(side_setup.aniso_image_b_offset_x),
        offset_y=float(side_setup.aniso_image_b_offset_y),
        rotate_deg=float(side_setup.aniso_image_b_rotate_deg),
        tile_input=False,
        tile_mirror=False,
        z_floor_pct=0.0,
        invert_z=False,
        add_coin_rim=bool(side_setup.add_coin_rim),
        rim_width=float(side_setup.rim_width),
    )
    return sample_image_relief_transformed(img_arr, grid, setup=proxy_b)


def _compute_two_image_flip_field_py(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask_u8: np.ndarray,
    grid: CoinGrid,
    side_setup: SideReliefSetup,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy fallback matching Rust `compute_two_image_flip_field` 1:1."""
    ny, nx = img_a.shape
    a = np.clip(np.nan_to_num(np.asarray(img_a, dtype=np.float64), nan=0.0), 0.0, 1.0)
    b = np.clip(np.nan_to_num(np.asarray(img_b, dtype=np.float64), nan=0.0), 0.0, 1.0)
    active = np.asarray(mask_u8, dtype=np.uint8) > 0

    az_a = math.radians(float(side_setup.aniso_flip_angle_a_deg))
    az_b = math.radians(float(side_setup.aniso_flip_angle_b_deg))
    theta_a = (az_a + 0.5 * math.pi) % math.pi
    theta_b = (az_b + 0.5 * math.pi) % math.pi
    fallback_theta = float(az_a % math.pi)

    delta_ba = theta_a - theta_b
    while delta_ba >= 0.5 * math.pi:
        delta_ba -= math.pi
    while delta_ba < -0.5 * math.pi:
        delta_ba += math.pi

    max_ab = np.maximum(a, b)
    combined_lum = np.where(active, max_ab, 0.0).astype(np.float32)

    skip_dark = bool(side_setup.aniso_flip_skip_dark)
    dark_thresh = float(side_setup.aniso_flip_dark_thresh)
    keep = active & (~(max_ab < dark_thresh) if skip_dark else True)
    out_mask = np.where(keep, np.uint8(1), np.uint8(0)).astype(np.uint8)

    if str(side_setup.aniso_flip_mode or "smooth_blend") != "adaptive_interleaved":
        w_a = np.where((a + b) < 1e-4, 0.5, np.arctan2(a, b) / (0.5 * math.pi))
        theta_vals = np.mod(theta_b + w_a * delta_ba, math.pi)
    else:
        dx = max(float(grid.dx), 1e-6)
        eff_cell = max(float(side_setup.aniso_flip_cell_mm), 1e-4)
        cx = 0.5 * max(nx - 1, 0)
        cy = 0.5 * max(ny - 1, 0)
        ix = np.arange(nx, dtype=np.float64)[None, :]
        iy = np.arange(ny, dtype=np.float64)[:, None]
        cx_i = np.floor(((ix - cx) * dx) / eff_cell).astype(np.int64)
        cy_i = np.floor(((iy - cy) * dx) / eff_cell).astype(np.int64)
        checker_a = ((cx_i + cy_i) & 1) == 0

        th_a_pix = np.mod(az_a + np.arcsin(np.sqrt(a)), math.pi)
        th_b_pix = np.mod(az_b + np.arcsin(np.sqrt(b)), math.pi)
        pick_a = (a - b > 0.15) | ((~(b - a > 0.15)) & checker_a)
        theta_vals = np.where(pick_a, th_a_pix, th_b_pix)

    theta = np.where(keep, theta_vals, fallback_theta).astype(np.float32)
    return theta, out_mask, combined_lum


def compute_anisotropic_field(
    norm_relief: np.ndarray,
    grid: CoinGrid,
    side_setup: SideReliefSetup,
    op: Optional[OperationParams] = None,
    aniso_image_norm: Optional[np.ndarray] = None,
    aniso_image_b_norm: Optional[np.ndarray] = None,
    aniso_overlay_scalar: Optional[np.ndarray] = None,
    aniso_overlay_mask: Optional[np.ndarray] = None,
    use_overlay_mask_directly: bool = False,
    island_random_override: Optional[Tuple[bool, str, float, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute `(theta_f32, mask_u8, luminance_f32)` on `grid`:
    - `theta_f32`: groove orientation angle in `[0, pi)` radians (float32, shape HxW)
    - `mask_u8`: active engraving mask (`0` or `1`, uint8, shape HxW)
    - `luminance_f32`: effective [0, 1] scalar/luminance field driving orientation (float32, shape HxW)
    Uses `_coincam_rs.compute_anisotropic_field_rs` (or `compute_two_image_flip_field_rs`) when available,
    with an exact NumPy fallback.
    """
    source = op.aniso_source if op is not None else "side_input"
    if aniso_overlay_mask is not None and source == "side_input":
        ov_mask_u8 = np.where(np.asarray(aniso_overlay_mask, dtype=np.uint8) > 0, np.uint8(1), np.uint8(0)).astype(
            np.uint8
        )
        if use_overlay_mask_directly or op is None:
            mask_u8 = ov_mask_u8
        else:
            region_mask_u8 = compute_anisotropic_region_mask(norm_relief, grid, side_setup, op=op)
            mask_u8 = np.where((region_mask_u8 > 0) & (ov_mask_u8 > 0), np.uint8(1), np.uint8(0)).astype(np.uint8)
    else:
        mask_u8 = compute_anisotropic_region_mask(norm_relief, grid, side_setup, op=op)
    mapping_mode = (
        op.aniso_mapping_mode
        if (op is not None and op.aniso_mapping_mode)
        else side_setup.aniso_mapping_mode
    )
    light_az_deg = (
        float(op.aniso_light_azimuth_deg)
        if (op is not None and op.aniso_light_azimuth_deg is not None)
        else float(side_setup.aniso_light_azimuth_deg)
    )
    preset = op.aniso_preset if op is not None else "sunburst"
    preset_freq = float(op.aniso_preset_freq) if op is not None else 6.0

    if source == "image" and aniso_image_norm is not None:
        raw_scalar = np.ascontiguousarray(aniso_image_norm, dtype=np.float32)
        apply_relight = False
    elif source == "side_input" and aniso_overlay_scalar is not None:
        raw_scalar = np.ascontiguousarray(aniso_overlay_scalar, dtype=np.float32)
        apply_relight = False
    else:
        raw_scalar = np.ascontiguousarray(norm_relief, dtype=np.float32)
        apply_relight = (source == "side_input") and bool(side_setup.aniso_relight_enabled)

    if op is not None and bool(op.aniso_skip_dark_bg) and source != "preset":
        dark_thresh = np.float32(float(op.aniso_dark_threshold))
        mask_u8 = np.where(
            (mask_u8 > 0) & np.isfinite(raw_scalar) & (raw_scalar > dark_thresh),
            np.uint8(1),
            np.uint8(0),
        ).astype(np.uint8)

    rs = _get_coincam_rs()

    if mapping_mode == "two_image_flip" and source != "preset":
        img_a = (
            _relight_scalar_field_py(raw_scalar, float(grid.dx), float(side_setup.relief_depth), side_setup)
            if apply_relight
            else np.clip(raw_scalar, 0.0, 1.0).astype(np.float32)
        )
        img_a = np.ascontiguousarray(img_a, dtype=np.float32)
        if aniso_image_b_norm is not None:
            img_b = np.ascontiguousarray(np.clip(aniso_image_b_norm, 0.0, 1.0), dtype=np.float32)
        else:
            img_b = np.zeros_like(img_a, dtype=np.float32)

        if rs is not None and hasattr(rs, "compute_two_image_flip_field_rs"):
            try:
                flip_cfg_json = json.dumps(
                    {
                        "flip_mode": str(side_setup.aniso_flip_mode or "smooth_blend"),
                        "cell_mm": float(side_setup.aniso_flip_cell_mm),
                        "angle_a_deg": float(side_setup.aniso_flip_angle_a_deg),
                        "angle_b_deg": float(side_setup.aniso_flip_angle_b_deg),
                        "dark_thresh": float(side_setup.aniso_flip_dark_thresh),
                        "skip_dark": bool(side_setup.aniso_flip_skip_dark),
                    }
                )
                theta_rs, out_mask_rs, lum_rs = rs.compute_two_image_flip_field_rs(
                    img_a,
                    img_b,
                    np.ascontiguousarray(mask_u8, dtype=np.uint8),
                    float(grid.dx),
                    flip_cfg_json,
                )
                return (
                    np.asarray(theta_rs, dtype=np.float32),
                    np.asarray(out_mask_rs, dtype=np.uint8),
                    np.asarray(lum_rs, dtype=np.float32),
                )
            except Exception as exc:
                _logger.debug("compute_two_image_flip_field_rs fallback: %s", exc)

        return _compute_two_image_flip_field_py(img_a, img_b, mask_u8, grid, side_setup)
    if island_random_override is not None:
        eff_island_enabled = bool(island_random_override[0])
        eff_island_mode = str(island_random_override[1] or "offset")
        eff_island_threshold = float(island_random_override[2])
        eff_island_seed = int(island_random_override[3])
    else:
        eff_island_enabled = bool(side_setup.aniso_island_random_enabled)
        eff_island_mode = str(side_setup.aniso_island_mode or "offset")
        eff_island_threshold = float(side_setup.aniso_island_threshold)
        eff_island_seed = int(side_setup.aniso_island_seed)

    if rs is not None and hasattr(rs, "compute_anisotropic_field_rs"):
        try:
            cfg_json = json.dumps(
                {
                    "source": str(source),
                    "preset": str(preset),
                    "preset_freq": float(preset_freq),
                    "mapping_mode": str(mapping_mode),
                    "light_azimuth_deg": float(light_az_deg),
                    "angle_min_deg": float(side_setup.aniso_angle_min_deg),
                    "angle_max_deg": float(side_setup.aniso_angle_max_deg),
                    "contour_perpendicular": bool(side_setup.aniso_contour_perpendicular),
                    "relight_enabled": bool(apply_relight),
                    "relight_azimuth_deg": float(side_setup.aniso_relight_azimuth_deg),
                    "relight_elevation_deg": float(side_setup.aniso_relight_elevation_deg),
                    "relight_ambient": float(side_setup.aniso_relight_ambient),
                    "relight_diffuse": float(side_setup.aniso_relight_diffuse),
                    "relight_specular": float(side_setup.aniso_relight_specular),
                    "relight_shininess": float(side_setup.aniso_relight_shininess),
                    "relight_contrast": float(side_setup.aniso_relight_contrast),
                    "radius_mm": float(grid.cut_radius),
                    "island_random_enabled": eff_island_enabled,
                    "island_mode": eff_island_mode,
                    "island_threshold": eff_island_threshold,
                    "island_seed": eff_island_seed,
                }
            )
            theta_rs, lum_rs = rs.compute_anisotropic_field_rs(
                raw_scalar,
                np.ascontiguousarray(mask_u8, dtype=np.uint8),
                float(grid.dx),
                float(side_setup.relief_depth),
                cfg_json,
            )
            return (
                np.asarray(theta_rs, dtype=np.float32),
                mask_u8,
                np.asarray(lum_rs, dtype=np.float32),
            )
        except Exception as exc:
            _logger.debug("compute_anisotropic_field_rs fallback: %s", exc)

    # Pure-NumPy fallback
    if source == "preset":
        theta = _preset_orientation_field_py(grid, preset, preset_freq)
        az_rad = np.float32(math.radians(light_az_deg))
        lum = np.clip(np.sin(theta - az_rad) ** 2, 0.0, 1.0).astype(np.float32)
        return theta, mask_u8, lum

    lum = (
        _relight_scalar_field_py(raw_scalar, float(grid.dx), float(side_setup.relief_depth), side_setup)
        if apply_relight
        else np.clip(raw_scalar, 0.0, 1.0).astype(np.float32)
    )
    theta = _compute_orientation_field_py(
        lum,
        float(grid.dx),
        mapping_mode,
        light_az_deg,
        float(side_setup.aniso_angle_min_deg),
        float(side_setup.aniso_angle_max_deg),
        bool(side_setup.aniso_contour_perpendicular),
    )
    if eff_island_enabled:
        theta = _apply_island_random_orientation_py(
            theta,
            lum,
            mask_u8,
            float(grid.dx),
            eff_island_threshold,
            eff_island_seed,
            eff_island_mode,
        )
    return theta, mask_u8, lum


def compute_anisotropic_overlay_layers_field(
    norm_relief: np.ndarray,
    grid: CoinGrid,
    side_setup: SideReliefSetup,
    ov_layers: List[Tuple[Any, np.ndarray, np.ndarray]],
    op: Optional[OperationParams] = None,
    aniso_image_b_norm: Optional[np.ndarray] = None,
    use_overlay_mask_directly: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate each `blend == 'anisotropic'` overlay layer with its own per-island
    random orientation settings and composite `(theta, mask_u8, lum)` bottom-to-top.
    """
    theta = np.zeros(grid.shape, dtype=np.float32)
    mask_u8 = np.zeros(grid.shape, dtype=np.uint8)
    lum = np.zeros(grid.shape, dtype=np.float32)
    has_any = False
    for layer, ov_scalar, ov_mask in ov_layers:
        island_ov = (
            bool(getattr(layer, "aniso_island_random_enabled", False)),
            str(getattr(layer, "aniso_island_mode", "offset") or "offset"),
            float(getattr(layer, "aniso_island_threshold", 0.12)),
            int(getattr(layer, "aniso_island_seed", 42)),
        )
        l_theta, l_mask, l_lum = compute_anisotropic_field(
            norm_relief,
            grid,
            side_setup,
            op=op,
            aniso_image_b_norm=aniso_image_b_norm,
            aniso_overlay_scalar=ov_scalar,
            aniso_overlay_mask=ov_mask,
            use_overlay_mask_directly=use_overlay_mask_directly,
            island_random_override=island_ov,
        )
        l_active = np.asarray(l_mask, dtype=np.uint8) > 0
        l_mask_01 = np.where(l_active, np.uint8(1), np.uint8(0)).astype(np.uint8)
        if not has_any:
            theta = np.asarray(l_theta, dtype=np.float32).copy()
            mask_u8 = l_mask_01
            lum = np.asarray(l_lum, dtype=np.float32).copy()
            has_any = True
        else:
            theta = np.where(l_active, np.asarray(l_theta, dtype=np.float32), theta)
            lum = np.where(l_active, np.asarray(l_lum, dtype=np.float32), lum)
            mask_u8 = np.maximum(mask_u8, l_mask_01)
    return theta, mask_u8, lum


_U64_MASK = 0xFFFFFFFFFFFFFFFF


def _splitmix64_py(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _round_half_away_from_zero(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def _hash_island_angle_py(seed: int, qx: int, qy: int) -> float:
    h = _splitmix64_py(int(seed) & 0xFFFFFFFF)
    h = _splitmix64_py(h ^ (((int(qx) & 0xFFFFFFFF) * 0x9E3779B185EBCA87) & _U64_MASK))
    h = _splitmix64_py(h ^ (((int(qy) & 0xFFFFFFFF) * 0xC2B2AE3D27D4EB4F) & _U64_MASK))
    u = (h >> 11) * (1.0 / float(1 << 53))
    return float((u * math.pi) % math.pi)


def _apply_island_random_orientation_py(
    theta: np.ndarray,
    scalar: np.ndarray,
    mask_u8: np.ndarray,
    res_mm: float,
    threshold: float,
    seed: int,
    mode: str = "offset",
) -> np.ndarray:
    """Pure-Python/NumPy fallback matching Rust `apply_island_random_orientation`."""
    out = np.asarray(theta, dtype=np.float32).copy()
    h, w = out.shape
    if h == 0 or w == 0:
        return out
    dx = max(float(res_mm), 1e-6)
    half_w = 0.5 * float(max(w - 1, 0))
    half_h = 0.5 * float(max(h - 1, 0))
    is_flat = str(mode) == "flat"
    fg = (np.asarray(mask_u8, dtype=np.uint8) != 0) & np.isfinite(scalar) & (scalar > float(threshold))
    if not np.any(fg):
        return out

    from scipy.ndimage import label as _nd_label

    labels, n_comp = _nd_label(fg, structure=np.ones((3, 3), dtype=np.int8))
    if n_comp <= 0:
        return out

    for cid in range(1, int(n_comp) + 1):
        ys, xs = np.nonzero(labels == cid)
        if ys.size == 0:
            continue
        mean_col = float(xs.mean())
        mean_row = float(ys.mean())
        cx_mm = (mean_col - half_w) * dx
        cy_mm = (half_h - mean_row) * dx
        qx = _round_half_away_from_zero(cx_mm * 2.0)
        qy = _round_half_away_from_zero(cy_mm * 2.0)
        delta_theta = _hash_island_angle_py(seed, qx, qy)
        if is_flat:
            out[ys, xs] = np.float32(delta_theta)
        else:
            out[ys, xs] = np.mod(out[ys, xs].astype(np.float64) + delta_theta, math.pi).astype(np.float32)
    return out


def _generate_anisotropic_paths_py(
    theta: np.ndarray,
    mask_u8: np.ndarray,
    grid: CoinGrid,
    stepover_mm: float,
) -> List[np.ndarray]:
    """
    Pure-Python evenly-spaced bidirectional streamline fallback when
    `_coincam_rs.generate_anisotropic_paths_rs` is not yet built.
    """
    ny, nx = theta.shape
    x0 = float(grid.xs[0])
    y0 = float(grid.ys[0])
    dx = float(grid.dx)
    step = max(float(stepover_mm), 0.04)
    ds = max(0.5 * step, dx)
    occ_cell = max(step * 0.78, 0.03)

    x_min, x_max = float(grid.xs[0]), float(grid.xs[-1])
    y_min, y_max = float(grid.ys[0]), float(grid.ys[-1])
    occ_w = max(2, int(math.ceil((x_max - x_min) / occ_cell)) + 1)
    occ_h = max(2, int(math.ceil((y_max - y_min) / occ_cell)) + 1)
    occ = np.zeros((occ_h, occ_w), dtype=np.uint8)

    def in_mask(x: float, y: float) -> bool:
        j = int(round((x - x0) / dx))
        i = int(round((y - y0) / dx))
        if i < 0 or i >= ny or j < 0 or j >= nx:
            return False
        return bool(mask_u8[i, j] > 0)

    def sample_theta(x: float, y: float) -> float:
        j = min(max(int(round((x - x0) / dx)), 0), nx - 1)
        i = min(max(int(round((y - y0) / dx)), 0), ny - 1)
        return float(theta[i, j])

    def is_occupied(x: float, y: float) -> bool:
        oj = int((x - x_min) / occ_cell)
        oi = int((y - y_min) / occ_cell)
        if oi < 0 or oi >= occ_h or oj < 0 or oj >= occ_w:
            return True
        return bool(occ[oi, oj] != 0)

    def mark_occ(pts: List[Tuple[float, float]]) -> None:
        for px, py in pts:
            oj = int((px - x_min) / occ_cell)
            oi = int((py - y_min) / occ_cell)
            if 0 <= oi < occ_h and 0 <= oj < occ_w:
                occ[oi, oj] = 1

    polylines: List[np.ndarray] = []
    max_steps = max(32, int(round((2.0 * grid.blank_radius) / ds)) + 16)

    # Seed on a regular grid spaced by `step`
    seed_xs = np.arange(x_min + 0.5 * step, x_max, step, dtype=np.float64)
    seed_ys = np.arange(y_min + 0.5 * step, y_max, step, dtype=np.float64)

    for sy in seed_ys:
        for sx in seed_xs:
            if not in_mask(sx, sy) or is_occupied(sx, sy):
                continue

            th0 = sample_theta(sx, sy)
            dx0, dy0 = math.cos(th0), math.sin(th0)

            def trace(sign: float) -> List[Tuple[float, float]]:
                pts_dir: List[Tuple[float, float]] = []
                cx, cy = sx, sy
                vx, vy = sign * dx0, sign * dy0
                for _ in range(max_steps):
                    nx_p = cx + vx * ds
                    ny_p = cy + vy * ds
                    if not in_mask(nx_p, ny_p) or is_occupied(nx_p, ny_p):
                        break
                    th = sample_theta(nx_p, ny_p)
                    tx, ty = math.cos(th), math.sin(th)
                    if tx * vx + ty * vy < 0.0:
                        tx, ty = -tx, -ty
                    pts_dir.append((nx_p, ny_p))
                    cx, cy = nx_p, ny_p
                    vx, vy = tx, ty
                return pts_dir

            fwd = trace(1.0)
            bwd = trace(-1.0)
            bwd.reverse()
            full = bwd + [(sx, sy)] + fwd
            if len(full) >= 2:
                mark_occ(full)
                polylines.append(np.asarray(full, dtype=np.float32))

    return polylines


def _generate_anisotropic_engrave(
    op: OperationParams,
    tool: ToolDefinition,
    target_z: np.ndarray,
    current_stock_z: np.ndarray,
    grid: CoinGrid,
    blank: BlankSetup,
    face_depth: float = 0.0,
    side_setup: Optional[SideReliefSetup] = None,
    norm_relief: Optional[np.ndarray] = None,
    aniso_image_norm: Optional[np.ndarray] = None,
    aniso_image_b_norm: Optional[np.ndarray] = None,
    overlay_images: Optional[Dict[str, np.ndarray]] = None,
) -> OperationResult:
    """
    Generate directional micro-groove toolpaths for `StrategyType.ANISOTROPIC_ENGRAVE`.
    Supports both flat anisotropic coins (`surface_mode == "anisotropic"`) and
    hybrid 3D relief + anisotropic coins (`surface_mode == "relief"`).
    """
    setup = side_setup if side_setup is not None else SideReliefSetup()

    if norm_relief is None:
        # Derive a fallback [0, 1] scalar from target_z if caller did not pass raw norm_relief
        z_in = target_z[grid.cut_mask]
        if z_in.size > 0:
            z_lo, z_hi = float(z_in.min()), float(z_in.max())
            span = max(z_hi - z_lo, 1e-5)
            norm_arr = np.clip((target_z - np.float32(z_lo)) / np.float32(span), 0.0, 1.0).astype(np.float32)
        else:
            norm_arr = np.zeros(grid.shape, dtype=np.float32)
    else:
        norm_arr = np.asarray(norm_relief, dtype=np.float32)

    is_rim_only = str(op.aniso_region_mask) == "rim_only"
    aniso_ov_layers: List[Tuple[Any, np.ndarray, np.ndarray]] = []
    if str(op.aniso_source) == "side_input" and setup.has_active_anisotropic_overlays():
        from . import function_relief as fn_relief

        aniso_ov_layers = fn_relief.evaluate_anisotropic_overlay_layers(
            norm_arr,
            grid,
            setup,
            region_filter=str(op.aniso_region_mask),
            overlay_images=overlay_images,
            clearance_mm=float(op.aniso_clearance_mm),
        )

    if (
        not aniso_ov_layers
        and is_rim_only
        and str(op.aniso_source) == "side_input"
        and setup.add_coin_rim
        and float(setup.rim_width) > 0.0
    ):
        r_outer_rim = float(grid.cut_radius)
        r_inner_rim = max(0.0, r_outer_rim - float(setup.rim_width))
        rim_ann = grid.cut_mask & (grid.radius_map >= r_inner_rim) & (grid.radius_map <= r_outer_rim)
        if np.any(rim_ann):
            rz = target_z[rim_ann]
            rz_lo, rz_hi = float(rz.min()), float(rz.max())
            if rz_hi - rz_lo > 1e-4:
                norm_arr = norm_arr.copy()
                norm_arr[rim_ann] = np.clip(
                    (target_z[rim_ann] - np.float32(rz_lo)) / np.float32(rz_hi - rz_lo),
                    0.0,
                    1.0,
                ).astype(np.float32)

    if aniso_ov_layers:
        theta, mask_u8, lum = compute_anisotropic_overlay_layers_field(
            norm_arr,
            grid,
            setup,
            aniso_ov_layers,
            op=op,
            aniso_image_b_norm=aniso_image_b_norm,
            use_overlay_mask_directly=False,
        )
    else:
        theta, mask_u8, lum = compute_anisotropic_field(
            norm_arr,
            grid,
            setup,
            op=op,
            aniso_image_norm=aniso_image_norm,
            aniso_image_b_norm=aniso_image_b_norm,
        )

    polylines: List[np.ndarray] = []
    rs = _get_coincam_rs()
    used_rust_paths = False
    if rs is not None and hasattr(rs, "generate_anisotropic_paths_rs"):
        try:
            raw_paths = rs.generate_anisotropic_paths_rs(
                np.ascontiguousarray(theta, dtype=np.float32),
                np.ascontiguousarray(lum, dtype=np.float32),
                np.ascontiguousarray(mask_u8, dtype=np.uint8),
                float(grid.dx),
                str(op.aniso_algorithm),
                float(op.stepover),
                float(op.aniso_stitch_tol_mm),
            )
            for p in raw_paths:
                arr = np.asarray(p, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
                    polylines.append(arr[:, :2])
            used_rust_paths = True
        except Exception as exc:
            _logger.debug("generate_anisotropic_paths_rs fallback: %s", exc)

    if not used_rust_paths:
        polylines = _generate_anisotropic_paths_py(theta, mask_u8, grid, float(op.stepover))

    # Nearest-neighbor ordering of polylines (with optional endpoint reversal) only for Python fallback;
    # Rust paths are already ordered and background deep TSP optimization runs via `opt_plan`.
    if not used_rust_paths and len(polylines) > 1:
        ordered: List[np.ndarray] = []
        cur_x, cur_y = 0.0, 0.0
        starts = np.array([p[0] for p in polylines], dtype=np.float64)
        ends = np.array([p[-1] for p in polylines], dtype=np.float64)
        used = np.zeros(len(polylines), dtype=bool)
        for _ in range(len(polylines)):
            avail = np.flatnonzero(~used)
            ds = (starts[avail, 0] - cur_x) ** 2 + (starts[avail, 1] - cur_y) ** 2
            de = (ends[avail, 0] - cur_x) ** 2 + (ends[avail, 1] - cur_y) ** 2
            min_s_idx = int(np.argmin(ds))
            min_e_idx = int(np.argmin(de))
            if ds[min_s_idx] <= de[min_e_idx]:
                pick = int(avail[min_s_idx])
                poly = polylines[pick]
            else:
                pick = int(avail[min_e_idx])
                poly = polylines[pick][::-1].copy()
            used[pick] = True
            ordered.append(poly)
            cur_x = float(poly[-1, 0])
            cur_y = float(poly[-1, 1])
        polylines = ordered

    # Drape Z over flat or 3D relief surface and subtract engrave depth + optional depth modulation
    is_flat_side = getattr(setup, "surface_mode", "relief") == "anisotropic"
    rim_has_z_var = False
    if is_rim_only and np.any(mask_u8 > 0):
        rim_zs = target_z[mask_u8 > 0]
        if rim_zs.size > 0 and float(rim_zs.max() - rim_zs.min()) > 1e-4:
            rim_has_z_var = True
    if is_rim_only:
        drape_3d = bool(op.aniso_drape_on_relief) and rim_has_z_var
        if not is_flat_side and bool(op.aniso_drape_on_relief) and np.any(mask_u8 > 0):
            flat_z = float(np.median(target_z[mask_u8 > 0]))
        else:
            flat_z = -float(face_depth)
    elif is_flat_side:
        drape_3d = False
        # Flat anisotropic coins: if a proud coin rim is enabled with top_offset > 0,
        # the inner flat field is recessed to -(face_depth + top_offset) below the
        # proud rim at -face_depth. Otherwise the blank is flush at -face_depth.
        has_proud_rim = bool(
            setup.add_coin_rim
            and float(setup.rim_width) > 0.0
            and float(setup.top_offset) > 0.0
        )
        flat_z = -(float(face_depth) + (float(setup.top_offset) if has_proud_rim else 0.0))
    else:
        drape_3d = bool(op.aniso_drape_on_relief)
        if not drape_3d:
            mask_b = mask_u8 > 0
            if np.any(mask_b):
                flat_z = float(np.median(target_z[mask_b]))
            else:
                flat_z = -(float(face_depth) + float(setup.top_offset) + float(setup.relief_depth))
        else:
            flat_z = -(float(face_depth) + float(setup.top_offset))

    engrave_depth = float(op.aniso_engrave_depth_mm)
    depth_mod = float(op.aniso_depth_mod_mm)
    safe_z = float(blank.safe_z)
    surface_top_z = float(np.max(target_z[grid.cut_mask])) if np.any(grid.cut_mask) else 0.0
    surface_top_z = max(surface_top_z, -float(face_depth))
    skim_z = min(safe_z, max(surface_top_z + float(blank.skim_clearance), float(blank.skim_clearance)))

    feed_xy = float(op.feed_xy)
    feed_z = float(op.feed_z)

    def _sample_grid_bilinear(arr2d: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        fx = (px - np.float32(grid.xs[0])) / np.float32(grid.dx)
        fy = (py - np.float32(grid.ys[0])) / np.float32(grid.dx)
        ny_g, nx_g = arr2d.shape
        j0 = np.clip(np.floor(fx).astype(np.int32), 0, nx_g - 1)
        i0 = np.clip(np.floor(fy).astype(np.int32), 0, ny_g - 1)
        j1 = np.clip(j0 + 1, 0, nx_g - 1)
        i1 = np.clip(i0 + 1, 0, ny_g - 1)
        du = np.clip(fx - j0, 0.0, 1.0).astype(np.float32)
        dv = np.clip(fy - i0, 0.0, 1.0).astype(np.float32)
        v00 = arr2d[i0, j0]
        v01 = arr2d[i0, j1]
        v10 = arr2d[i1, j0]
        v11 = arr2d[i1, j1]
        return (1.0 - dv) * ((1.0 - du) * v00 + du * v01) + dv * ((1.0 - du) * v10 + du * v11)

    from .path_optimizer import (
        OptimizableChain,
        OptimizableGroup,
        OptimizablePlan,
        _link_anisotropic_chains_into_moves_soa,
    )

    aniso_chains: List[CutChain] = []
    for poly in polylines:
        px = np.asarray(poly[:, 0], dtype=np.float32)
        py = np.asarray(poly[:, 1], dtype=np.float32)
        if px.shape[0] < 2:
            continue
        if drape_3d:
            z_base = _sample_grid_bilinear(target_z, px, py)
        else:
            z_base = np.full(px.shape, np.float32(flat_z), dtype=np.float32)

        if depth_mod > 1e-6:
            s_val = _sample_grid_bilinear(lum, px, py)
            pz = z_base - np.float32(engrave_depth) - np.float32(depth_mod) * s_val
        else:
            pz = z_base - np.float32(engrave_depth)

        pts_3d = np.column_stack((px, py, pz)).astype(np.float32, copy=False)
        aniso_chains.append(
            CutChain(
                role="finish",
                points=pts_3d,
                reversible=True,
                decimate=False,
                priority=0,
                pass_group=0,
                exempt_stock_prune=True,
            )
        )

    move_xyz, move_kind, move_role, move_feed = _link_anisotropic_chains_into_moves_soa(
        chains=aniso_chains,
        safe_z=safe_z,
        skim_z=skim_z,
        feed_xy=feed_xy,
        feed_z=feed_z,
    )
    n_moves = int(move_xyz.shape[0])

    rapid_feed = 2500.0
    if n_moves >= 2:
        cut_dist, pre_cut_dist, main_cut_dist, plunge_dist, rapid_dist = _compute_move_stats_numba(
            move_xyz, move_kind, move_role
        )
        est_minutes = (
            cut_dist / max(feed_xy, 1.0)
            + plunge_dist / max(feed_z, 1.0)
            + rapid_dist / rapid_feed
        )
    else:
        cut_dist = pre_cut_dist = main_cut_dist = plunge_dist = rapid_dist = 0.0
        est_minutes = 0.0

    est_sec = est_minutes * 60.0 * 1.15
    # Preserve stock without disrupting rest-roughing or downstream chamfer passes
    stock_work = current_stock_z.copy()
    rest_thick = np.maximum(0.0, stock_work - target_z).astype(np.float32)
    rest_thick[~grid.cut_mask] = 0.0
    cut_cells = int(grid.cut_mask.sum())
    uncut_cells = int((rest_thick[grid.cut_mask] > 0.02).sum())
    uncut_pct = 100.0 * uncut_cells / max(cut_cells, 1)

    opt_plan: Optional[OptimizablePlan] = None
    if len(aniso_chains) >= 2:
        opt_chains = [OptimizableChain.from_cut_chain(ch) for ch in aniso_chains]
        z_vals_min = min(float(ch.points[:, 2].min()) for ch in aniso_chains)
        z_vals_max = max(float(ch.points[:, 2].max()) for ch in aniso_chains)
        opt_plan = OptimizablePlan(
            groups=[
                OptimizableGroup(
                    pass_group=0,
                    priority=0,
                    role="finish",
                    chains=opt_chains,
                    z_min=z_vals_min,
                    z_max=z_vals_max,
                    allow_reorder=True,
                )
            ],
            safe_z=safe_z,
            skim_clearance=float(blank.skim_clearance),
            feed_xy=feed_xy,
            feed_z=feed_z,
            rapid_feed=rapid_feed,
            op=op,
            blank=blank,
            tool_diameter=float(tool.diameter),
            mode="anisotropic",
            skim_z=skim_z,
        )

    stats = OperationStats(
        operation_id=op.id,
        operation_name=op.name,
        tool_name=tool.name,
        strategy=op.strategy.value,
        cut_distance_mm=round(cut_dist, 1),
        rapid_distance_mm=round(rapid_dist, 1),
        plunge_distance_mm=round(plunge_dist, 1),
        estimated_time_sec=round(est_sec, 1),
        pre_relief_passes=0,
        pre_relief_cut_mm=round(pre_cut_dist, 1),
        main_cut_mm=round(main_cut_dist, 1),
        air_cut_saved_pct=0.0,
        volume_removed_mm3=0.0,
        remaining_uncut_area_pct=round(uncut_pct, 1),
    )
    return OperationResult(
        op_id=op.id,
        moves=None,
        chains=aniso_chains,
        stats=stats,
        stock_after=stock_work,
        rest_thickness=rest_thick,
        move_xyz=move_xyz,
        move_kind=move_kind,
        move_role=move_role,
        move_feed=move_feed,
        opt_plan=opt_plan,
    )
