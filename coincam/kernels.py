from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numba
import numpy as np

from .models import ToolDefinition, ToolType

try:
    import _coincam_rs
except ImportError:
    _coincam_rs = None


def _get_compute_backend() -> str:
    """Return requested compute backend: 'auto', 'gpu', 'rust_cpu', or 'numba'."""
    raw = os.environ.get("COINCAM_BACKEND", "auto").strip().lower()
    if raw in ("auto", "gpu", "rust_cpu", "numba"):
        return raw
    return "auto"


def get_backend_info() -> dict:
    """Return active Rust/GPU backend capabilities and configured dispatch mode."""
    mode = _get_compute_backend()
    if _coincam_rs is None:
        return {
            "mode": mode,
            "rust": False,
            "gpu_available": False,
            "gpu_name": "",
            "gpu_backend": "",
        }
    info = dict(_coincam_rs.backend_info())
    info["mode"] = mode
    return info


TOOL_CODE_FLAT = 0
TOOL_CODE_BALL = 1
TOOL_CODE_V_ENGRAVE = 2
TOOL_CODE_TAPERED_BALL = 3


@dataclass
class ToolKernel:
    di: np.ndarray  # (K,) int32 row offsets
    dj: np.ndarray  # (K,) int32 col offsets
    dz: np.ndarray  # (K,) float32 height of cutting profile above tool tip (>= 0)
    effective_radius: float
    tool_type_code: int = TOOL_CODE_FLAT
    r_shank: float = 0.0
    r_tip: float = 0.0
    half_ang_rad: float = 0.2617993877991494
    radial_allowance: float = 0.0
    max_active_depth: float = 5.0


def extract_tool_profile_params(
    tool: ToolDefinition,
    radial_allowance: float = 0.0,
) -> Tuple[int, float, float, float, float]:
    """Extract primitive scalar parameters `(code, r_shank, r_tip, half_ang_rad, radial_allowance)` for Numba."""
    r_shank = 0.5 * float(tool.diameter)
    half_ang_rad = math.radians(max(0.5, 0.5 * float(tool.included_angle_deg)))
    a_xy = float(radial_allowance)

    if tool.tool_type == ToolType.FLAT:
        return TOOL_CODE_FLAT, r_shank, 0.0, half_ang_rad, a_xy
    if tool.tool_type == ToolType.BALL:
        return TOOL_CODE_BALL, r_shank, 0.0, half_ang_rad, a_xy
    if tool.tool_type == ToolType.V_ENGRAVE:
        r_tip = min(0.5 * float(tool.tip_diameter), r_shank)
        return TOOL_CODE_V_ENGRAVE, r_shank, r_tip, half_ang_rad, a_xy
    if tool.tool_type == ToolType.TAPERED_BALL:
        r_ball = min(max(0.5 * float(tool.tip_diameter), 0.01), r_shank)
        return TOOL_CODE_TAPERED_BALL, r_shank, r_ball, half_ang_rad, a_xy
    return TOOL_CODE_FLAT, r_shank, 0.0, half_ang_rad, a_xy


@numba.njit(inline="always", cache=True)
def evaluate_tool_profile_scalar(
    r: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float = 0.0,
) -> float:
    """
    Exact continuous cutting edge height T(r) >= 0 above tool tip (0, 0, 0)
    at continuous radial distance `r` (mm). Outside `r_shank + radial_allowance`, returns +1e9.
    """
    r_lim = r_shank + radial_allowance
    if r > r_lim + 1e-6:
        return 1e9

    rc = r - radial_allowance
    if rc <= 0.0:
        rc = 0.0
    elif rc > r_shank:
        rc = r_shank

    if tool_type_code == TOOL_CODE_FLAT:
        return 0.0

    if tool_type_code == TOOL_CODE_BALL:
        rad = r_shank if r_shank > 1e-5 else 1e-5
        rem = rad * rad - rc * rc
        return rad - math.sqrt(rem if rem > 0.0 else 0.0)

    if tool_type_code == TOOL_CODE_V_ENGRAVE:
        if rc <= r_tip:
            return 0.0
        return (rc - r_tip) / math.tan(half_ang_rad)

    if tool_type_code == TOOL_CODE_TAPERED_BALL:
        r_ball = r_tip
        r_trans = r_ball * math.cos(half_ang_rad)
        if rc <= r_trans:
            rem = r_ball * r_ball - rc * rc
            return r_ball - math.sqrt(rem if rem > 0.0 else 0.0)
        z_trans = r_ball * (1.0 - math.sin(half_ang_rad))
        return z_trans + (rc - r_trans) / math.tan(half_ang_rad)

    return 0.0


@numba.njit(inline="always", cache=True)
def _active_cut_radius_scalar(
    h_max: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> float:
    """
    Exact inverse of `evaluate_tool_profile_scalar`: returns maximum radial distance `r_cut`
    where `T(r) <= h_max`, bounded by `r_shank + radial_allowance`. Returns `-1.0` if `h_max <= 0`.
    """
    if h_max <= 0.0:
        return -1.0

    if tool_type_code == TOOL_CODE_FLAT:
        r_core = r_shank
    elif tool_type_code == TOOL_CODE_BALL:
        rad = r_shank if r_shank > 1e-5 else 1e-5
        if h_max >= rad:
            r_core = rad
        else:
            val = 2.0 * rad * h_max - h_max * h_max
            r_core = math.sqrt(val if val > 0.0 else 0.0)
    elif tool_type_code == TOOL_CODE_V_ENGRAVE:
        r_core = r_tip + h_max * math.tan(half_ang_rad)
        if r_core > r_shank:
            r_core = r_shank
    elif tool_type_code == TOOL_CODE_TAPERED_BALL:
        r_ball = r_tip
        r_trans = r_ball * math.cos(half_ang_rad)
        z_trans = r_ball * (1.0 - math.sin(half_ang_rad))
        if h_max <= z_trans:
            val = 2.0 * r_ball * h_max - h_max * h_max
            r_core = math.sqrt(val if val > 0.0 else 0.0)
        else:
            r_core = r_trans + (h_max - z_trans) * math.tan(half_ang_rad)
            if r_core > r_shank:
                r_core = r_shank
    else:
        r_core = r_shank

    r_lim = r_shank + radial_allowance
    r_out = r_core + radial_allowance
    if r_out > r_lim:
        r_out = r_lim
    return r_out + 1e-5


def evaluate_tool_profile_r(
    r: np.ndarray,
    tool: ToolDefinition,
) -> np.ndarray:
    """
    Evaluate tool cutting edge height T(r) >= 0 above tool tip (0,0,0)
    for radial distances `r` (mm). Outside tool shank radius, returns +inf.
    """
    r_shank = 0.5 * float(tool.diameter)
    out = np.full_like(r, np.inf, dtype=np.float32)
    inside = r <= (r_shank + 1e-6)
    rc = np.clip(r[inside], 0.0, r_shank)

    if tool.tool_type == ToolType.FLAT:
        tz = np.zeros_like(rc, dtype=np.float32)

    elif tool.tool_type == ToolType.BALL:
        rad = max(r_shank, 1e-5)
        tz = rad - np.sqrt(np.maximum(0.0, rad * rad - rc * rc))

    elif tool.tool_type == ToolType.V_ENGRAVE:
        r_tip = min(0.5 * float(tool.tip_diameter), r_shank)
        half_ang = math.radians(max(0.5, 0.5 * float(tool.included_angle_deg)))
        slope = 1.0 / math.tan(half_ang)
        tz = np.where(rc <= r_tip, 0.0, (rc - r_tip) * slope)

    elif tool.tool_type == ToolType.TAPERED_BALL:
        r_ball = min(max(0.5 * float(tool.tip_diameter), 0.01), r_shank)
        half_ang = math.radians(max(0.5, 0.5 * float(tool.included_angle_deg)))
        # Tangency circle-to-cone transition
        r_trans = r_ball * math.cos(half_ang)
        z_trans = r_ball * (1.0 - math.sin(half_ang))
        slope = 1.0 / math.tan(half_ang)
        tz_ball = r_ball - np.sqrt(np.maximum(0.0, r_ball * r_ball - np.minimum(rc, r_ball) ** 2))
        tz_cone = z_trans + (rc - r_trans) * slope
        tz = np.where(rc <= r_trans, tz_ball, tz_cone)

    else:
        tz = np.zeros_like(rc, dtype=np.float32)

    out[inside] = tz.astype(np.float32)
    return out


def build_tool_kernel(
    tool: ToolDefinition,
    dx: float,
    radial_allowance: float = 0.0,
    max_active_depth: float = 5.0,
    continuous_safety_pad: bool = False,
) -> ToolKernel:
    """
    Build discrete circular/conical tool kernel offsets (di, dj, dz) on grid spacing `dx`,
    while also storing exact continuous tool parameters on `ToolKernel`.
    When `continuous_safety_pad=True` (used for cutter-location `z_cl` envelopes), inflates
    the radial envelope by `sqrt(2) * dx` so bilinear interpolation of `z_cl` at arbitrary
    continuous sub-pixel tool coordinates `(px, py)` is mathematically guaranteed never to
    gouge `target_z` under continuous 3D segment stamping.
    """
    t_code, r_shank_core, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(tool, radial_allowance)
    grid_pad = (math.sqrt(2.0) * float(dx)) if continuous_safety_pad else 0.0
    r_eff_allowance = a_xy + grid_pad
    r_shank = r_shank_core + r_eff_allowance
    half_cells = int(math.ceil(r_shank / dx))
    offsets = np.arange(-half_cells, half_cells + 1, dtype=np.int32)
    jj, ii = np.meshgrid(offsets, offsets)
    rr = np.hypot(ii.astype(np.float32) * dx, jj.astype(np.float32) * dx)

    inside_disk = rr <= (r_shank + 1e-5)
    r_core = np.clip(rr - np.float32(r_eff_allowance), 0.0, np.float32(r_shank_core))
    dz_grid = evaluate_tool_profile_r(r_core, tool)

    # Keep cells within active Z engagement envelope (always keep center cell (0,0))
    z_cap = float(max_active_depth) + 0.10
    keep = inside_disk & np.isfinite(dz_grid) & ((dz_grid <= z_cap) | ((ii == 0) & (jj == 0)))

    di = ii[keep].astype(np.int32)
    dj = jj[keep].astype(np.int32)
    dz = dz_grid[keep].astype(np.float32)
    rr_keep = rr[keep]
    eff_r = float(rr_keep.max()) if di.size > 0 else float(dx)

    if di.size > 1:
        is_center = (di == 0) & (dj == 0)
        order = np.lexsort((-rr_keep, ~is_center, dz))
        di = di[order]
        dj = dj[order]
        dz = dz[order]

    return ToolKernel(
        di=di,
        dj=dj,
        dz=dz,
        effective_radius=eff_r,
        tool_type_code=t_code,
        r_shank=r_shank_core,
        r_tip=r_tip,
        half_ang_rad=half_ang_rad,
        radial_allowance=a_xy,
        max_active_depth=float(max_active_depth),
    )


@numba.njit(parallel=True, cache=True)
def _van_herk_box_max_2d(heightfield: np.ndarray, radius: int) -> np.ndarray:
    """
    Exact 2D sliding-window box maximum over [-radius, +radius]^2 in O(1) ops/pixel
    (Van Herk / Gil-Werman algorithm), independent of kernel radius.
    """
    ny, nx = heightfield.shape
    if radius <= 0:
        return heightfield.copy()

    w = 2 * radius + 1
    horiz = np.empty((ny, nx), dtype=np.float32)

    # Pass 1: horizontal 1D sliding max across each row
    for i in numba.prange(ny):
        if w >= nx:
            row_max = heightfield[i, 0]
            for j in range(1, nx):
                if heightfield[i, j] > row_max:
                    row_max = heightfield[i, j]
            for j in range(nx):
                horiz[i, j] = row_max
        else:
            pref = np.empty(nx, dtype=np.float32)
            suff = np.empty(nx, dtype=np.float32)
            for b0 in range(0, nx, w):
                b1 = min(nx, b0 + w)
                cur = heightfield[i, b0]
                pref[b0] = cur
                for j in range(b0 + 1, b1):
                    v = heightfield[i, j]
                    if v > cur:
                        cur = v
                    pref[j] = cur
                cur2 = heightfield[i, b1 - 1]
                suff[b1 - 1] = cur2
                for j in range(b1 - 2, b0 - 1, -1):
                    v = heightfield[i, j]
                    if v > cur2:
                        cur2 = v
                    suff[j] = cur2

            for j in range(nx):
                left = j - radius
                if left < 0:
                    left = 0
                right = j + radius
                if right >= nx:
                    right = nx - 1
                if (left // w) == (right // w):
                    horiz[i, j] = pref[right] if left == 0 else suff[left]
                else:
                    a = suff[left]
                    b = pref[right]
                    horiz[i, j] = a if a >= b else b

    # Pass 2: vertical 1D sliding max across each column
    out = np.empty((ny, nx), dtype=np.float32)
    for j in numba.prange(nx):
        if w >= ny:
            col_max = horiz[0, j]
            for i in range(1, ny):
                if horiz[i, j] > col_max:
                    col_max = horiz[i, j]
            for i in range(ny):
                out[i, j] = col_max
        else:
            pref = np.empty(ny, dtype=np.float32)
            suff = np.empty(ny, dtype=np.float32)
            for b0 in range(0, ny, w):
                b1 = min(ny, b0 + w)
                cur = horiz[b0, j]
                pref[b0] = cur
                for i in range(b0 + 1, b1):
                    v = horiz[i, j]
                    if v > cur:
                        cur = v
                    pref[i] = cur
                cur2 = horiz[b1 - 1, j]
                suff[b1 - 1] = cur2
                for i in range(b1 - 2, b0 - 1, -1):
                    v = horiz[i, j]
                    if v > cur2:
                        cur2 = v
                    suff[i] = cur2

            for i in range(ny):
                top = i - radius
                if top < 0:
                    top = 0
                bot = i + radius
                if bot >= ny:
                    bot = ny - 1
                if (top // w) == (bot // w):
                    out[i, j] = pref[bot] if top == 0 else suff[top]
                else:
                    a = suff[top]
                    b = pref[bot]
                    out[i, j] = a if a >= b else b

    return out


@numba.njit(parallel=True, cache=True)
def _build_padded_and_w8_max(
    heightfield: np.ndarray,
    pad_top: int,
    pad_bot: int,
    pad_left: int,
    pad_right: int,
) -> Tuple[np.ndarray, np.ndarray]:
    ny, nx = heightfield.shape
    py = ny + pad_top + pad_bot
    px = nx + pad_left + pad_right
    h_pad = np.empty((py, px), dtype=np.float32)

    for r in numba.prange(py):
        src_i = r - pad_top
        if src_i < 0:
            src_i = 0
        elif src_i >= ny:
            src_i = ny - 1
        for c in range(px):
            src_j = c - pad_left
            if src_j < 0:
                src_j = 0
            elif src_j >= nx:
                src_j = nx - 1
            h_pad[r, c] = heightfield[src_i, src_j]

    wx = px - 7
    wy = py - 7
    row8 = np.empty((py, wx), dtype=np.float32)

    for r in numba.prange(py):
        m2 = np.empty(px - 1, dtype=np.float32)
        for c in range(px - 1):
            a = h_pad[r, c]
            b = h_pad[r, c + 1]
            m2[c] = a if a >= b else b
        m4 = np.empty(px - 3, dtype=np.float32)
        for c in range(px - 3):
            a = m2[c]
            b = m2[c + 2]
            m4[c] = a if a >= b else b
        for c in range(wx):
            a = m4[c]
            b = m4[c + 4]
            row8[r, c] = a if a >= b else b

    w8 = np.empty((wy, wx), dtype=np.float32)
    for r in numba.prange(wy):
        for c in range(wx):
            a0 = row8[r, c]
            a1 = row8[r + 1, c]
            a2 = row8[r + 2, c]
            a3 = row8[r + 3, c]
            a4 = row8[r + 4, c]
            a5 = row8[r + 5, c]
            a6 = row8[r + 6, c]
            a7 = row8[r + 7, c]
            m01 = a0 if a0 >= a1 else a1
            m23 = a2 if a2 >= a3 else a3
            m45 = a4 if a4 >= a5 else a5
            m67 = a6 if a6 >= a7 else a7
            m03 = m01 if m01 >= m23 else m23
            m47 = m45 if m45 >= m67 else m67
            w8[r, c] = m03 if m03 >= m47 else m47

    return h_pad, w8


@numba.njit(cache=True)
def _pack_kernel_blocks_8x8(
    di: np.ndarray,
    dj: np.ndarray,
    dz: np.ndarray,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_k = di.shape[0]
    min_di = int(di.min())
    min_dj = int(dj.min())
    max_di = int(di.max())
    max_dj = int(dj.max())

    nb_i = ((max_di - min_di) >> 3) + 1
    nb_j = ((max_dj - min_dj) >> 3) + 1
    n_grid = nb_i * nb_j

    counts = np.zeros(n_grid, dtype=np.int32)
    tile_ids = np.empty(n_k, dtype=np.int32)
    for k in range(n_k):
        bi = (int(di[k]) - min_di) >> 3
        bj = (int(dj[k]) - min_dj) >> 3
        tid = bi * nb_j + bj
        tile_ids[k] = tid
        counts[tid] += 1

    n_blocks = 0
    tile_to_block = np.full(n_grid, -1, dtype=np.int32)
    for tid in range(n_grid):
        if counts[tid] > 0:
            tile_to_block[tid] = n_blocks
            n_blocks += 1

    raw_di0 = np.empty(n_blocks, dtype=np.int32)
    raw_dj0 = np.empty(n_blocks, dtype=np.int32)
    raw_cnt = np.empty(n_blocks, dtype=np.int32)
    b_idx = 0
    for bi in range(nb_i):
        for bj in range(nb_j):
            tid = bi * nb_j + bj
            if counts[tid] > 0:
                raw_di0[b_idx] = min_di + (bi << 3)
                raw_dj0[b_idx] = min_dj + (bj << 3)
                raw_cnt[b_idx] = counts[tid]
                b_idx += 1

    raw_starts = np.empty(n_blocks, dtype=np.int32)
    acc = 0
    for b in range(n_blocks):
        raw_starts[b] = acc
        acc += raw_cnt[b]

    write_pos = raw_starts.copy()
    tmp_di = np.empty(n_k, dtype=np.int32)
    tmp_dj = np.empty(n_k, dtype=np.int32)
    tmp_dz = np.empty(n_k, dtype=np.float32)
    for k in range(n_k):
        b = tile_to_block[tile_ids[k]]
        p = write_pos[b]
        tmp_di[p] = di[k]
        tmp_dj[p] = dj[k]
        tmp_dz[p] = dz[k]
        write_pos[b] = p + 1

    raw_dz_min = np.empty(n_blocks, dtype=np.float32)
    raw_has_center = np.zeros(n_blocks, dtype=np.int32)
    raw_full_flat = np.zeros(n_blocks, dtype=np.uint8)

    for b in range(n_blocks):
        s = raw_starts[b]
        e = s + raw_cnt[b]
        for p in range(s + 1, e):
            vi = tmp_di[p]
            vj = tmp_dj[p]
            vz = tmp_dz[p]
            vc = 1 if (vi == 0 and vj == 0) else 0
            q = p - 1
            while q >= s:
                qc = 1 if (tmp_di[q] == 0 and tmp_dj[q] == 0) else 0
                if tmp_dz[q] > vz or (tmp_dz[q] == vz and qc < vc):
                    tmp_di[q + 1] = tmp_di[q]
                    tmp_dj[q + 1] = tmp_dj[q]
                    tmp_dz[q + 1] = tmp_dz[q]
                    q -= 1
                else:
                    break
            tmp_di[q + 1] = vi
            tmp_dj[q + 1] = vj
            tmp_dz[q + 1] = vz

        raw_dz_min[b] = tmp_dz[s]
        if tmp_di[s] == 0 and tmp_dj[s] == 0:
            raw_has_center[b] = 1

        if raw_cnt[b] == 64 and tmp_dz[e - 1] == tmp_dz[s]:
            seen = np.zeros(64, dtype=np.uint8)
            unique_cnt = 0
            di0_b = raw_di0[b]
            dj0_b = raw_dj0[b]
            for p in range(s, e):
                loc = ((tmp_di[p] - di0_b) << 3) + (tmp_dj[p] - dj0_b)
                if 0 <= loc < 64 and seen[loc] == 0:
                    seen[loc] = 1
                    unique_cnt += 1
            if unique_cnt == 64:
                raw_full_flat[b] = 1

    b_order = np.arange(n_blocks, dtype=np.int32)
    for p in range(1, n_blocks):
        idx = b_order[p]
        kz = raw_dz_min[idx]
        kc = raw_has_center[idx]
        q = p - 1
        while q >= 0:
            q_idx = b_order[q]
            if raw_dz_min[q_idx] > kz or (raw_dz_min[q_idx] == kz and raw_has_center[q_idx] < kc):
                b_order[q + 1] = q_idx
                q -= 1
            else:
                break
        b_order[q + 1] = idx

    b_di0 = np.empty(n_blocks, dtype=np.int32)
    b_dj0 = np.empty(n_blocks, dtype=np.int32)
    b_start = np.empty(n_blocks, dtype=np.int32)
    b_end = np.empty(n_blocks, dtype=np.int32)
    b_dz_min = np.empty(n_blocks, dtype=np.float32)
    b_full_flat = np.empty(n_blocks, dtype=np.uint8)

    out_di = np.empty(n_k, dtype=np.int32)
    out_dj = np.empty(n_k, dtype=np.int32)
    out_dz = np.empty(n_k, dtype=np.float32)

    cur = 0
    for out_b in range(n_blocks):
        sb = b_order[out_b]
        cnt = raw_cnt[sb]
        rs = raw_starts[sb]
        b_di0[out_b] = raw_di0[sb]
        b_dj0[out_b] = raw_dj0[sb]
        b_start[out_b] = cur
        b_end[out_b] = cur + cnt
        b_dz_min[out_b] = raw_dz_min[sb]
        b_full_flat[out_b] = raw_full_flat[sb]
        for t in range(cnt):
            out_di[cur + t] = tmp_di[rs + t]
            out_dj[cur + t] = tmp_dj[rs + t]
            out_dz[cur + t] = tmp_dz[rs + t]
        cur += cnt

    return out_di, out_dj, out_dz, b_di0, b_dj0, b_start, b_end, b_dz_min, b_full_flat


@numba.njit(parallel=True, cache=True)
def _compute_contact_tiled_numba(
    h_pad: np.ndarray,
    w8: np.ndarray,
    box_max: np.ndarray,
    pad_top: int,
    pad_left: int,
    ny: int,
    nx: int,
    di: np.ndarray,
    dj: np.ndarray,
    dz: np.ndarray,
    b_di0: np.ndarray,
    b_dj0: np.ndarray,
    b_start: np.ndarray,
    b_end: np.ndarray,
    b_dz_min: np.ndarray,
    b_full_flat: np.ndarray,
) -> np.ndarray:
    n_blocks = b_di0.shape[0]
    out = np.empty((ny, nx), dtype=np.float32)

    for i in numba.prange(ny):
        ip = i + pad_top
        for j in range(nx):
            upper_h = box_max[i, j]
            if upper_h <= -1e8:
                out[i, j] = np.float32(-1e9)
                continue
            jp = j + pad_left
            best = np.float32(-1e9)

            for b in range(n_blocks):
                dz0 = b_dz_min[b]
                if upper_h - dz0 <= best:
                    break
                bh = w8[ip + b_di0[b], jp + b_dj0[b]]
                if bh - dz0 <= best:
                    continue
                if b_full_flat[b] != 0:
                    cand = bh - dz0
                    if cand > best:
                        best = cand
                    continue

                s = b_start[b]
                e = b_end[b]
                for k in range(s, e):
                    if bh - dz[k] <= best:
                        break
                    val = h_pad[ip + di[k], jp + dj[k]] - dz[k]
                    if val > best:
                        best = val

            out[i, j] = best
    return out


@numba.njit(parallel=True, cache=True)
def _compute_contact_unsorted_numba(
    heightfield: np.ndarray,
    di: np.ndarray,
    dj: np.ndarray,
    dz: np.ndarray,
) -> np.ndarray:
    ny, nx = heightfield.shape
    n_k = di.shape[0]
    out = np.empty((ny, nx), dtype=np.float32)

    for i in numba.prange(ny):
        for j in range(nx):
            best = np.float32(-1e9)
            for k in range(n_k):
                ii = i + di[k]
                jj = j + dj[k]
                if ii < 0:
                    ii = 0
                elif ii >= ny:
                    ii = ny - 1
                if jj < 0:
                    jj = 0
                elif jj >= nx:
                    jj = nx - 1
                val = heightfield[ii, jj] - dz[k]
                if val > best:
                    best = val
            out[i, j] = best
    return out


def compute_surface_contact_z(
    heightfield: np.ndarray,
    di: np.ndarray,
    dj: np.ndarray,
    dz: np.ndarray,
    adaptive_tiles: bool = False,
) -> np.ndarray:
    """
    Grayscale morphological dilation of `heightfield` by tool kernel `(di, dj, dz)`:
      out[i, j] = max_k ( heightfield[clamp(i + di[k]), clamp(j + dj[k])] - dz[k] )
    """
    n_k = int(di.shape[0])
    if n_k == 0:
        return np.full_like(heightfield, np.float32(-1e9))
    if heightfield.size == 0:
        return np.ascontiguousarray(heightfield, dtype=np.float32).copy()

    backend = _get_compute_backend()
    if _coincam_rs is not None and backend != "numba":
        h_c = np.ascontiguousarray(heightfield, dtype=np.float32)
        di_c = np.ascontiguousarray(di, dtype=np.int32)
        dj_c = np.ascontiguousarray(dj, dtype=np.int32)
        dz_c = np.ascontiguousarray(dz, dtype=np.float32)
        if adaptive_tiles and hasattr(_coincam_rs, "compute_surface_contact_z_adaptive"):
            out, _active_tiles, _total_tiles = _coincam_rs.compute_surface_contact_z_adaptive(
                h_c, di_c, dj_c, dz_c, is_erosion=False, tile_side=128
            )
            return out
        if backend == "gpu":
            use_gpu = True
        elif backend == "rust_cpu":
            use_gpu = False
        else:
            use_gpu = h_c.size >= 500_000 and n_k >= 64
        return _coincam_rs.compute_surface_contact_z(h_c, di_c, dj_c, dz_c, use_gpu)

    if n_k < 36:
        return _compute_contact_unsorted_numba(heightfield, di, dj, dz)

    ny, nx = heightfield.shape
    (
        t_di,
        t_dj,
        t_dz,
        b_di0,
        b_dj0,
        b_start,
        b_end,
        b_dz_min,
        b_full_flat,
    ) = _pack_kernel_blocks_8x8(di, dj, dz)

    pad_top = max(0, -int(b_di0.min()))
    pad_bot = max(7, int(b_di0.max()) + 7)
    pad_left = max(0, -int(b_dj0.min()))
    pad_right = max(7, int(b_dj0.max()) + 7)

    h_pad, w8 = _build_padded_and_w8_max(heightfield, pad_top, pad_bot, pad_left, pad_right)
    max_r = max(int(np.abs(di).max()), int(np.abs(dj).max()))
    box_max = _van_herk_box_max_2d(heightfield, max_r)
    return _compute_contact_tiled_numba(
        h_pad,
        w8,
        box_max,
        pad_top,
        pad_left,
        ny,
        nx,
        t_di,
        t_dj,
        t_dz,
        b_di0,
        b_dj0,
        b_start,
        b_end,
        b_dz_min,
        b_full_flat,
    )


def compute_tool_achievable_surface(
    z_cl: np.ndarray,
    phys_kernel: ToolKernel,
    adaptive_tiles: bool = False,
) -> np.ndarray:
    """
    Grayscale morphological erosion of cutter-location surface `z_cl` by `phys_kernel`:
      surface[i, j] = min_k ( z_cl[clamp(i - di[k]), clamp(j - dj[k])] + dz[k] )
    Exact dual of `compute_surface_contact_z`: returns the lowest physical surface
    the tool leaves behind when its tip follows `z_cl`.
    """
    z_cl_f32 = np.ascontiguousarray(z_cl, dtype=np.float32)
    n_k = int(phys_kernel.di.shape[0])
    if n_k == 0 or z_cl_f32.size == 0:
        return z_cl_f32.copy()

    backend = _get_compute_backend()
    if _coincam_rs is not None and backend != "numba":
        di_c = np.ascontiguousarray(phys_kernel.di, dtype=np.int32)
        dj_c = np.ascontiguousarray(phys_kernel.dj, dtype=np.int32)
        dz_c = np.ascontiguousarray(phys_kernel.dz, dtype=np.float32)
        if adaptive_tiles and hasattr(_coincam_rs, "compute_surface_contact_z_adaptive"):
            out, _active_tiles, _total_tiles = _coincam_rs.compute_surface_contact_z_adaptive(
                z_cl_f32, di_c, dj_c, dz_c, is_erosion=True, tile_side=128
            )
            return out
        if backend == "gpu":
            use_gpu = True
        elif backend == "rust_cpu":
            use_gpu = False
        else:
            use_gpu = z_cl_f32.size >= 500_000 and n_k >= 64
        return _coincam_rs.compute_tool_achievable_surface(z_cl_f32, di_c, dj_c, dz_c, use_gpu)

    neg_surface = compute_surface_contact_z(
        -z_cl_f32,
        -phys_kernel.di,
        -phys_kernel.dj,
        phys_kernel.dz,
        adaptive_tiles=adaptive_tiles,
    )
    return -neg_surface


def eval_mesh_drop_cutter_points(
    tris: np.ndarray,
    pts_xy: np.ndarray,
    tool: ToolDefinition,
    radial_allowance: float = 0.0,
    z_floor: float = -2.0,
) -> Optional[np.ndarray]:
    """
    Evaluate exact continuous drop-cutter heights `z_cl(x, y)` directly against a 3D triangle mesh
    `(T, 3, 3)` using the Rust 2D BVH drop-cutter kernel (`_coincam_rs.eval_mesh_drop_cutter_points`).
    Returns a 1D `float32` array of length `N`, or `None` if `_coincam_rs` is unavailable.
    """
    if _coincam_rs is None or not hasattr(_coincam_rs, "eval_mesh_drop_cutter_points"):
        return None
    tris_c = np.ascontiguousarray(tris, dtype=np.float32)
    pts_c = np.ascontiguousarray(pts_xy, dtype=np.float32)
    if pts_c.ndim != 2 or pts_c.shape[1] != 2:
        raise ValueError(f"pts_xy must have shape (N, 2), got {pts_c.shape}")
    if pts_c.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    tool_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(
        tool, radial_allowance
    )
    return _coincam_rs.eval_mesh_drop_cutter_points(
        tris_c,
        pts_c,
        int(tool_code),
        float(r_shank),
        float(r_tip),
        float(half_ang_rad),
        float(a_xy),
        float(z_floor),
    )


@numba.njit(parallel=True, cache=True)
def _build_tile16_max_numba(stock_z: np.ndarray) -> Tuple[np.ndarray, float]:
    """Build 16x16 coarse maximum map of `stock_z` for tight local segment engagement radii."""
    ny, nx = stock_z.shape
    ty = (ny + 15) >> 4
    tx = (nx + 15) >> 4
    tile_max = np.empty((ty, tx), dtype=np.float32)
    row_maxes = np.empty(ty, dtype=np.float32)

    for ti in numba.prange(ty):
        i0 = ti << 4
        i1 = ny if (i0 + 16) > ny else (i0 + 16)
        r_best = np.float32(-1e30)
        for tj in range(tx):
            j0 = tj << 4
            j1 = nx if (j0 + 16) > nx else (j0 + 16)
            m = stock_z[i0, j0]
            for i in range(i0, i1):
                for j in range(j0, j1):
                    v = stock_z[i, j]
                    if v > m:
                        m = v
            tile_max[ti, tj] = m
            if m > r_best:
                r_best = m
        row_maxes[ti] = r_best

    g_max = float(row_maxes[0]) if ty > 0 else -1e30
    for ti in range(1, ty):
        if row_maxes[ti] > g_max:
            g_max = float(row_maxes[ti])
    return tile_max, g_max


@numba.njit(inline="always", cache=True)
def _eval_continuous_segment_cut_z(
    gx: float,
    gy: float,
    cur_z: float,
    xs: float,
    ys: float,
    zs: float,
    dx_s: float,
    dy_s: float,
    dz_s: float,
    len_sq: float,
    inv_len_sq: float,
    r_cut_sq: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> float:
    """
    Evaluate exact continuous swept tool height over `(gx, gy)` along 3D segment
    `p0=(xs, ys, zs) -> p1=(xs+dx_s, ys+dy_s, zs+dz_s)`. Returns `cur_z` if no lower cut occurs.
    """
    vx0 = gx - xs
    vy0 = gy - ys

    if len_sq <= 1e-12:
        pz = zs if dz_s >= 0.0 else (zs + dz_s)
        if cur_z <= pz:
            return cur_z
        r_sq = vx0 * vx0 + vy0 * vy0
        if r_sq > r_cut_sq:
            return cur_z
        prof = evaluate_tool_profile_scalar(
            math.sqrt(r_sq), tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
        )
        cand = pz + prof
        return cand if cand < cur_z else cur_z

    t_raw = (vx0 * dx_s + vy0 * dy_s) * inv_len_sq
    t_proj = 0.0 if t_raw < 0.0 else (1.0 if t_raw > 1.0 else t_raw)

    # Constant-Z segment fast path (circular rim passes, waterlines, facing, contours)
    if abs(dz_s) <= 1e-5:
        pz = zs + t_proj * dz_s
        if cur_z <= pz:
            return cur_z
        rx = vx0 - t_proj * dx_s
        ry = vy0 - t_proj * dy_s
        r_sq = rx * rx + ry * ry
        if r_sq > r_cut_sq:
            return cur_z
        if tool_type_code == TOOL_CODE_FLAT and radial_allowance <= 0.0:
            return pz if pz < cur_z else cur_z
        if tool_type_code == TOOL_CODE_BALL and radial_allowance <= 0.0:
            rad = r_shank if r_shank > 1e-5 else 1e-5
            rem = rad * rad - r_sq
            cand = pz + rad - math.sqrt(rem if rem > 0.0 else 0.0)
            return cand if cand < cur_z else cur_z
        prof = evaluate_tool_profile_scalar(
            math.sqrt(r_sq), tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
        )
        cand = pz + prof
        return cand if cand < cur_z else cur_z

    # Sloped 3D segment: exact perpendicular distance & active t-interval [t_lo, t_hi]
    cross = vx0 * dy_s - vy0 * dx_s
    d_perp_sq = cross * cross * inv_len_sq
    if d_perp_sq > r_cut_sq:
        return cur_z

    dt_max = math.sqrt((r_cut_sq - d_perp_sq) * inv_len_sq)
    t_lo = t_raw - dt_max
    if t_lo < 0.0:
        t_lo = 0.0
    t_hi = t_raw + dt_max
    if t_hi > 1.0:
        t_hi = 1.0
    if t_lo > t_hi:
        return cur_z

    best = cur_z

    # 1. Exact closest-XY projection point t_proj
    pz0 = zs + t_proj * dz_s
    if pz0 < best:
        rx0 = vx0 - t_proj * dx_s
        ry0 = vy0 - t_proj * dy_s
        r_sq0 = rx0 * rx0 + ry0 * ry0
        if r_sq0 <= r_cut_sq:
            c0 = pz0 + evaluate_tool_profile_scalar(
                math.sqrt(r_sq0), tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
            )
            if c0 < best:
                best = c0

    # 2. Deeper boundary of tool contact interval (exact minimizer for flat endmills & steep plunges)
    t_deep = t_hi if dz_s < 0.0 else t_lo
    if abs(t_deep - t_proj) > 1e-6:
        pzd = zs + t_deep * dz_s
        if pzd < best:
            rxd = vx0 - t_deep * dx_s
            ryd = vy0 - t_deep * dy_s
            r_sqd = rxd * rxd + ryd * ryd
            if r_sqd <= r_cut_sq:
                cd = pzd + evaluate_tool_profile_scalar(
                    math.sqrt(r_sqd), tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
                )
                if cd < best:
                    best = cd

    # 3. Swept-envelope tangency point for sloped 3D ball / conical / flat-tip moves
    if dz_s * dz_s > 0.0004 * len_sq:
        if tool_type_code == TOOL_CODE_BALL and radial_allowance <= 0.0:
            rad = r_shank if r_shank > 1e-5 else 1e-5
            rem_b = rad * rad - d_perp_sq
            if rem_b > 0.0:
                s_opt = -(dz_s / math.sqrt(len_sq + dz_s * dz_s)) * math.sqrt(rem_b)
                t_opt = t_raw + s_opt * math.sqrt(inv_len_sq)
                if t_opt < t_lo:
                    t_opt = t_lo
                elif t_opt > t_hi:
                    t_opt = t_hi
                pzo = zs + t_opt * dz_s
                if pzo < best:
                    rxo = vx0 - t_opt * dx_s
                    ryo = vy0 - t_opt * dy_s
                    co = pzo + evaluate_tool_profile_scalar(
                        math.sqrt(rxo * rxo + ryo * ryo),
                        tool_type_code,
                        r_shank,
                        r_tip,
                        half_ang_rad,
                        radial_allowance,
                    )
                    if co < best:
                        best = co
        else:
            # Check tip/ball edge & midpoint toward t_deep
            r_feat = (r_tip if r_tip > 0.0 else r_shank) + radial_allowance
            rem_f = r_feat * r_feat - d_perp_sq
            if rem_f > 0.0:
                dt_f = math.sqrt(rem_f * inv_len_sq)
                t_tip = (t_raw + dt_f) if dz_s < 0.0 else (t_raw - dt_f)
                if t_tip < t_lo:
                    t_tip = t_lo
                elif t_tip > t_hi:
                    t_tip = t_hi
                pzt = zs + t_tip * dz_s
                if pzt < best:
                    rxt = vx0 - t_tip * dx_s
                    ryt = vy0 - t_tip * dy_s
                    ct = pzt + evaluate_tool_profile_scalar(
                        math.sqrt(rxt * rxt + ryt * ryt),
                        tool_type_code,
                        r_shank,
                        r_tip,
                        half_ang_rad,
                        radial_allowance,
                    )
                    if ct < best:
                        best = ct

            t_mid = 0.5 * (t_proj + t_deep)
            pzm = zs + t_mid * dz_s
            if pzm < best:
                rxm = vx0 - t_mid * dx_s
                rym = vy0 - t_mid * dy_s
                cm = pzm + evaluate_tool_profile_scalar(
                    math.sqrt(rxm * rxm + rym * rym),
                    tool_type_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    radial_allowance,
                )
                if cm < best:
                    best = cm

    return best


@numba.njit(cache=True)
def _prepare_strip_binned_segments(
    segments: np.ndarray,
    tile_max: np.ndarray,
    global_max_stock: float,
    x0: float,
    y0: float,
    dx: float,
    ny: int,
    nx: int,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> Tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Filter segments against 16x16 local max stock, compute tight active cutting radius `r_cut`
    for each segment, and bin active segments into 32-row horizontal strips for lock-free parallelism.
    """
    n_in = segments.shape[0]
    inv_dx = 1.0 / dx
    ty, tx = tile_max.shape
    n_strips = (ny + 31) >> 5

    act_f = np.empty((n_in, 8), dtype=np.float64)  # xs, ys, zs, dx_s, dy_s, dz_s, len_sq, r_cut
    act_box = np.empty((n_in, 4), dtype=np.int32)  # i0, i1, j0, j1
    strip_counts = np.zeros(n_strips, dtype=np.int32)
    n_act = 0

    for s in range(n_in):
        xs = float(segments[s, 0])
        ys = float(segments[s, 1])
        zs = float(segments[s, 2])
        xe = float(segments[s, 3])
        ye = float(segments[s, 4])
        ze = float(segments[s, 5])

        z_min_s = zs if zs <= ze else ze
        if z_min_s >= global_max_stock:
            continue

        r_glob = _active_cut_radius_scalar(
            global_max_stock - z_min_s,
            tool_type_code,
            r_shank,
            r_tip,
            half_ang_rad,
            radial_allowance,
        )
        if r_glob < 0.0:
            continue

        min_x = xs if xs <= xe else xe
        max_x = xe if xe >= xs else xs
        min_y = ys if ys <= ye else ye
        max_y = ye if ye >= ys else ys

        gi0 = int(math.floor(((min_y - r_glob) - y0) * inv_dx))
        gi1 = int(math.ceil(((max_y + r_glob) - y0) * inv_dx))
        gj0 = int(math.floor(((min_x - r_glob) - x0) * inv_dx))
        gj1 = int(math.ceil(((max_x + r_glob) - x0) * inv_dx))
        if gi1 < 0 or gi0 >= ny or gj1 < 0 or gj0 >= nx:
            continue

        ti0 = 0 if gi0 < 0 else (gi0 >> 4)
        ti1 = (ty - 1) if (gi1 >> 4) >= ty else (gi1 >> 4)
        tj0 = 0 if gj0 < 0 else (gj0 >> 4)
        tj1 = (tx - 1) if (gj1 >> 4) >= tx else (gj1 >> 4)

        loc_max = -1e30
        for ti in range(ti0, ti1 + 1):
            for tj in range(tj0, tj1 + 1):
                v = float(tile_max[ti, tj])
                if v > loc_max:
                    loc_max = v

        if z_min_s >= loc_max:
            continue

        r_cut = _active_cut_radius_scalar(
            loc_max - z_min_s,
            tool_type_code,
            r_shank,
            r_tip,
            half_ang_rad,
            radial_allowance,
        )
        if r_cut < 0.0:
            continue

        i0 = int(math.ceil(((min_y - r_cut) - y0) * inv_dx - 1e-6))
        i1 = int(math.floor(((max_y + r_cut) - y0) * inv_dx + 1e-6))
        j0 = int(math.ceil(((min_x - r_cut) - x0) * inv_dx - 1e-6))
        j1 = int(math.floor(((max_x + r_cut) - x0) * inv_dx + 1e-6))

        if i0 < 0:
            i0 = 0
        if i1 >= ny:
            i1 = ny - 1
        if j0 < 0:
            j0 = 0
        if j1 >= nx:
            j1 = nx - 1
        if i0 > i1 or j0 > j1:
            continue

        dx_s = xe - xs
        dy_s = ye - ys
        dz_s = ze - zs
        len_sq = dx_s * dx_s + dy_s * dy_s

        act_f[n_act, 0] = xs
        act_f[n_act, 1] = ys
        act_f[n_act, 2] = zs
        act_f[n_act, 3] = dx_s
        act_f[n_act, 4] = dy_s
        act_f[n_act, 5] = dz_s
        act_f[n_act, 6] = len_sq
        act_f[n_act, 7] = r_cut

        act_box[n_act, 0] = i0
        act_box[n_act, 1] = i1
        act_box[n_act, 2] = j0
        act_box[n_act, 3] = j1

        st0 = i0 >> 5
        st1 = i1 >> 5
        for st in range(st0, st1 + 1):
            strip_counts[st] += 1

        n_act += 1

    strip_starts = np.empty(n_strips, dtype=np.int32)
    total_refs = 0
    for st in range(n_strips):
        strip_starts[st] = total_refs
        total_refs += strip_counts[st]

    strip_seg_ids = np.empty(total_refs, dtype=np.int32)
    write_cur = strip_starts.copy()
    for k in range(n_act):
        st0 = act_box[k, 0] >> 5
        st1 = act_box[k, 1] >> 5
        for st in range(st0, st1 + 1):
            pos = write_cur[st]
            strip_seg_ids[pos] = k
            write_cur[st] = pos + 1

    return (
        n_act,
        act_f[:n_act],
        act_box[:n_act],
        strip_starts,
        strip_counts,
        strip_seg_ids,
        tile_max,
        strip_starts,
        strip_counts,
    )


@numba.njit(parallel=True, cache=True)
def _stamp_binned_strips_numba(
    stock_z: np.ndarray,
    act_f: np.ndarray,
    act_box: np.ndarray,
    strip_starts: np.ndarray,
    strip_counts: np.ndarray,
    strip_seg_ids: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> None:
    ny, _ = stock_z.shape
    n_strips = strip_starts.shape[0]
    inv_dx = 1.0 / dx

    for st in numba.prange(n_strips):
        cnt = strip_counts[st]
        if cnt == 0:
            continue
        row_lo = st << 5
        row_hi = ny if (row_lo + 32) > ny else (row_lo + 32)
        base = strip_starts[st]

        for p in range(base, base + cnt):
            k = strip_seg_ids[p]
            xs = act_f[k, 0]
            ys = act_f[k, 1]
            zs = act_f[k, 2]
            dx_s = act_f[k, 3]
            dy_s = act_f[k, 4]
            dz_s = act_f[k, 5]
            len_sq = act_f[k, 6]
            r_cut = act_f[k, 7]
            r_cut_sq = r_cut * r_cut
            inv_len_sq = (1.0 / len_sq) if len_sq > 1e-12 else 0.0
            z_min_seg = zs if dz_s >= 0.0 else (zs + dz_s)

            ii0 = act_box[k, 0]
            if ii0 < row_lo:
                ii0 = row_lo
            ii1 = act_box[k, 1]
            if ii1 >= row_hi:
                ii1 = row_hi - 1
            jj0 = act_box[k, 2]
            jj1 = act_box[k, 3]

            abs_dy = abs(dy_s)
            for i in range(ii0, ii1 + 1):
                gy = y0 + i * dx
                vy0 = gy - ys

                # Exact row-level X interval clipping (eliminates O(L^2) diagonal bbox overhead)
                if abs_dy <= 1e-9:
                    if abs(vy0) > r_cut:
                        continue
                    t_r0 = 0.0
                    t_r1 = 1.0
                else:
                    ta = (vy0 - r_cut) / dy_s
                    tb = (vy0 + r_cut) / dy_s
                    if ta <= tb:
                        t_r0, t_r1 = ta, tb
                    else:
                        t_r0, t_r1 = tb, ta
                    if t_r0 < 0.0:
                        t_r0 = 0.0
                    if t_r1 > 1.0:
                        t_r1 = 1.0
                    if t_r0 > t_r1:
                        continue

                xa = xs + t_r0 * dx_s
                xb = xs + t_r1 * dx_s
                xmin_r = xa if xa <= xb else xb
                xmax_r = xb if xb >= xa else xa

                rj0 = int(math.ceil(((xmin_r - r_cut) - x0) * inv_dx - 1e-6))
                rj1 = int(math.floor(((xmax_r + r_cut) - x0) * inv_dx + 1e-6))
                if rj0 < jj0:
                    rj0 = jj0
                if rj1 > jj1:
                    rj1 = jj1

                for j in range(rj0, rj1 + 1):
                    cur_z = float(stock_z[i, j])
                    if cur_z <= z_min_seg:
                        continue
                    gx = x0 + j * dx
                    new_z = _eval_continuous_segment_cut_z(
                        gx,
                        gy,
                        cur_z,
                        xs,
                        ys,
                        zs,
                        dx_s,
                        dy_s,
                        dz_s,
                        len_sq,
                        inv_len_sq,
                        r_cut_sq,
                        tool_type_code,
                        r_shank,
                        r_tip,
                        half_ang_rad,
                        radial_allowance,
                    )
                    if new_z < cur_z:
                        stock_z[i, j] = np.float32(new_z)


@numba.njit(cache=True)
def _stamp_few_segments_serial_numba(
    stock_z: np.ndarray,
    segments: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> None:
    """Zero-overhead serial continuous stamper for small segment batches (e.g. intra-op chain checks)."""
    ny, nx = stock_z.shape
    inv_dx = 1.0 / dx
    r_max = r_shank + radial_allowance + 1e-5

    for s in range(segments.shape[0]):
        xs = float(segments[s, 0])
        ys = float(segments[s, 1])
        zs = float(segments[s, 2])
        xe = float(segments[s, 3])
        ye = float(segments[s, 4])
        ze = float(segments[s, 5])

        min_x = xs if xs <= xe else xe
        max_x = xe if xe >= xs else xs
        min_y = ys if ys <= ye else ye
        max_y = ye if ye >= ys else ys

        i0 = max(0, int(math.ceil(((min_y - r_max) - y0) * inv_dx - 1e-6)))
        i1 = min(ny - 1, int(math.floor(((max_y + r_max) - y0) * inv_dx + 1e-6)))
        j0 = max(0, int(math.ceil(((min_x - r_max) - x0) * inv_dx - 1e-6)))
        j1 = min(nx - 1, int(math.floor(((max_x + r_max) - x0) * inv_dx + 1e-6)))
        if i0 > i1 or j0 > j1:
            continue

        z_min_s = zs if zs <= ze else ze
        box_max = -1e30
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                v = float(stock_z[i, j])
                if v > box_max:
                    box_max = v
        if z_min_s >= box_max:
            continue

        r_cut = _active_cut_radius_scalar(
            box_max - z_min_s, tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
        )
        if r_cut < 0.0:
            continue
        r_cut_sq = r_cut * r_cut

        i0 = max(0, int(math.ceil(((min_y - r_cut) - y0) * inv_dx - 1e-6)))
        i1 = min(ny - 1, int(math.floor(((max_y + r_cut) - y0) * inv_dx + 1e-6)))
        j0 = max(0, int(math.ceil(((min_x - r_cut) - x0) * inv_dx - 1e-6)))
        j1 = min(nx - 1, int(math.floor(((max_x + r_cut) - x0) * inv_dx + 1e-6)))

        dx_s = xe - xs
        dy_s = ye - ys
        dz_s = ze - zs
        len_sq = dx_s * dx_s + dy_s * dy_s
        inv_len_sq = (1.0 / len_sq) if len_sq > 1e-12 else 0.0
        abs_dy = abs(dy_s)

        for i in range(i0, i1 + 1):
            gy = y0 + i * dx
            vy0 = gy - ys
            if abs_dy <= 1e-9:
                if abs(vy0) > r_cut:
                    continue
                t_r0, t_r1 = 0.0, 1.0
            else:
                ta = (vy0 - r_cut) / dy_s
                tb = (vy0 + r_cut) / dy_s
                t_r0 = max(0.0, min(ta, tb))
                t_r1 = min(1.0, max(ta, tb))
                if t_r0 > t_r1:
                    continue

            xa = xs + t_r0 * dx_s
            xb = xs + t_r1 * dx_s
            rj0 = max(j0, int(math.ceil(((min(xa, xb) - r_cut) - x0) * inv_dx - 1e-6)))
            rj1 = min(j1, int(math.floor(((max(xa, xb) + r_cut) - x0) * inv_dx + 1e-6)))

            for j in range(rj0, rj1 + 1):
                cur_z = float(stock_z[i, j])
                if cur_z <= z_min_s:
                    continue
                gx = x0 + j * dx
                new_z = _eval_continuous_segment_cut_z(
                    gx,
                    gy,
                    cur_z,
                    xs,
                    ys,
                    zs,
                    dx_s,
                    dy_s,
                    dz_s,
                    len_sq,
                    inv_len_sq,
                    r_cut_sq,
                    tool_type_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    radial_allowance,
                )
                if new_z < cur_z:
                    stock_z[i, j] = np.float32(new_z)


@numba.njit(cache=True)
def _max_stock_removal_numba(
    stock_z: np.ndarray,
    segments: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> float:
    """
    Return exact maximum axial material thickness `max(stock_z - cut_z)` that `segments`
    would remove from `stock_z`, without mutating `stock_z`.
    """
    ny, nx = stock_z.shape
    inv_dx = 1.0 / dx
    r_max = r_shank + radial_allowance + 1e-5
    max_rem = 0.0

    for s in range(segments.shape[0]):
        xs = float(segments[s, 0])
        ys = float(segments[s, 1])
        zs = float(segments[s, 2])
        xe = float(segments[s, 3])
        ye = float(segments[s, 4])
        ze = float(segments[s, 5])

        min_x = xs if xs <= xe else xe
        max_x = xe if xe >= xs else xs
        min_y = ys if ys <= ye else ye
        max_y = ye if ye >= ys else ys

        i0 = max(0, int(math.ceil(((min_y - r_max) - y0) * inv_dx - 1e-6)))
        i1 = min(ny - 1, int(math.floor(((max_y + r_max) - y0) * inv_dx + 1e-6)))
        j0 = max(0, int(math.ceil(((min_x - r_max) - x0) * inv_dx - 1e-6)))
        j1 = min(nx - 1, int(math.floor(((max_x + r_max) - x0) * inv_dx + 1e-6)))
        if i0 > i1 or j0 > j1:
            continue

        z_min_s = zs if zs <= ze else ze
        box_max = -1e30
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                v = float(stock_z[i, j])
                if v > box_max:
                    box_max = v
        if box_max - z_min_s <= max_rem:
            continue

        r_cut = _active_cut_radius_scalar(
            box_max - z_min_s, tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
        )
        if r_cut < 0.0:
            continue
        r_cut_sq = r_cut * r_cut

        i0 = max(0, int(math.ceil(((min_y - r_cut) - y0) * inv_dx - 1e-6)))
        i1 = min(ny - 1, int(math.floor(((max_y + r_cut) - y0) * inv_dx + 1e-6)))
        j0 = max(0, int(math.ceil(((min_x - r_cut) - x0) * inv_dx - 1e-6)))
        j1 = min(nx - 1, int(math.floor(((max_x + r_cut) - x0) * inv_dx + 1e-6)))

        dx_s = xe - xs
        dy_s = ye - ys
        dz_s = ze - zs
        len_sq = dx_s * dx_s + dy_s * dy_s
        inv_len_sq = (1.0 / len_sq) if len_sq > 1e-12 else 0.0
        abs_dy = abs(dy_s)

        for i in range(i0, i1 + 1):
            gy = y0 + i * dx
            vy0 = gy - ys
            if abs_dy <= 1e-9:
                if abs(vy0) > r_cut:
                    continue
                t_r0, t_r1 = 0.0, 1.0
            else:
                ta = (vy0 - r_cut) / dy_s
                tb = (vy0 + r_cut) / dy_s
                t_r0 = max(0.0, min(ta, tb))
                t_r1 = min(1.0, max(ta, tb))
                if t_r0 > t_r1:
                    continue

            xa = xs + t_r0 * dx_s
            xb = xs + t_r1 * dx_s
            rj0 = max(j0, int(math.ceil(((min(xa, xb) - r_cut) - x0) * inv_dx - 1e-6)))
            rj1 = min(j1, int(math.floor(((max(xa, xb) + r_cut) - x0) * inv_dx + 1e-6)))

            for j in range(rj0, rj1 + 1):
                cur_z = float(stock_z[i, j])
                if cur_z - z_min_s <= max_rem:
                    continue
                gx = x0 + j * dx
                new_z = _eval_continuous_segment_cut_z(
                    gx,
                    gy,
                    cur_z,
                    xs,
                    ys,
                    zs,
                    dx_s,
                    dy_s,
                    dz_s,
                    len_sq,
                    inv_len_sq,
                    r_cut_sq,
                    tool_type_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    radial_allowance,
                )
                rem = cur_z - new_z
                if rem > max_rem:
                    max_rem = rem

    return max_rem


def _normalize_segments_array(segments: Any) -> np.ndarray:
    """Normalize `(M, 6)` segment arrays or `(N, 3)` polylines into contiguous `(M, 6)` `float32`."""
    arr = np.asarray(segments, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 6), dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 6:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == 3:
        if arr.shape[0] < 2:
            return np.zeros((0, 6), dtype=np.float32)
        return np.ascontiguousarray(np.hstack((arr[:-1], arr[1:])), dtype=np.float32)
    raise ValueError(f"Expected segments of shape (M, 6) or polyline (N, 3), got {arr.shape}")


def stamp_toolpath_into_stock(
    stock_z: np.ndarray,
    segments: Any,
    x0: Any = None,
    y0: Optional[float] = None,
    dx: Optional[float] = None,
    tool: Optional[ToolDefinition] = None,
    *,
    grid: Any = None,
    kernel: Optional[ToolKernel] = None,
    radial_allowance: float = 0.0,
) -> np.ndarray:
    """
    Exact continuous sub-pixel 3D point-to-segment virtual stock material removal.
    Eliminates integer pixel-center snapping staircase artifacts on circular rims and steep walls.

    Supports both:
      - `stamp_toolpath_into_stock(stock_z, segments, x0, y0, dx, tool)`
      - `stamp_toolpath_into_stock(stock_z, segments, grid, tool)`
    Mutates `stock_z` in-place and returns `stock_z`.
    """
    seg_arr = _normalize_segments_array(segments)
    if seg_arr.shape[0] == 0 or stock_z.size == 0:
        return stock_z

    # Support `(stock_z, segments, grid, tool)` positional convenience
    if grid is None and x0 is not None and hasattr(x0, "xs") and hasattr(x0, "ys") and hasattr(x0, "dx"):
        grid = x0
        if tool is None and isinstance(y0, ToolDefinition):
            tool = y0
        elif kernel is None and isinstance(y0, ToolKernel):
            kernel = y0
        x0_f = float(grid.xs[0])
        y0_f = float(grid.ys[0])
        dx_f = float(grid.dx)
    elif grid is not None:
        if tool is None and isinstance(x0, ToolDefinition):
            tool = x0
        x0_f = float(grid.xs[0])
        y0_f = float(grid.ys[0])
        dx_f = float(grid.dx)
    else:
        if x0 is None or y0 is None or dx is None:
            raise ValueError("Provide either (x0, y0, dx) or grid=CoinGrid.")
        x0_f = float(x0)
        y0_f = float(y0)
        dx_f = float(dx)

    if tool is not None:
        t_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(tool, radial_allowance)
    elif kernel is not None and kernel.r_shank > 0.0:
        t_code = int(kernel.tool_type_code)
        r_shank = float(kernel.r_shank)
        r_tip = float(kernel.r_tip)
        half_ang_rad = float(kernel.half_ang_rad)
        a_xy = float(kernel.radial_allowance if radial_allowance == 0.0 else radial_allowance)
    else:
        raise ValueError("Provide `tool: ToolDefinition` or `kernel: ToolKernel` for continuous stamping.")

    needs_cast = stock_z.dtype != np.float32 or (not stock_z.flags.c_contiguous)
    work = np.ascontiguousarray(stock_z, dtype=np.float32) if needs_cast else stock_z

    backend = _get_compute_backend()
    if _coincam_rs is not None and backend != "numba":
        if backend == "gpu":
            use_gpu = True
        elif backend == "rust_cpu":
            use_gpu = False
        else:
            use_gpu = work.size >= 500_000 and seg_arr.shape[0] >= 256
        _coincam_rs.stamp_toolpath_into_stock(
            work,
            seg_arr,
            x0_f,
            y0_f,
            dx_f,
            int(t_code),
            float(r_shank),
            float(r_tip),
            float(half_ang_rad),
            use_gpu,
            float(a_xy),
        )
    else:
        est_seg_cells = seg_arr.shape[0] * ((2.0 * r_shank / max(dx_f, 1e-5) + 3.0) ** 2)
        if seg_arr.shape[0] <= 64 and est_seg_cells < 250_000:
            _stamp_few_segments_serial_numba(
                work, seg_arr, x0_f, y0_f, dx_f, t_code, r_shank, r_tip, half_ang_rad, a_xy
            )
        else:
            ny, nx = work.shape
            tile_max, g_max = _build_tile16_max_numba(work)
            (
                n_act,
                act_f,
                act_box,
                strip_starts,
                strip_counts,
                strip_seg_ids,
                _,
                _,
                _,
            ) = _prepare_strip_binned_segments(
                seg_arr, tile_max, g_max, x0_f, y0_f, dx_f, ny, nx, t_code, r_shank, r_tip, half_ang_rad, a_xy
            )
            if n_act > 0:
                _stamp_binned_strips_numba(
                    work,
                    act_f,
                    act_box,
                    strip_starts,
                    strip_counts,
                    strip_seg_ids,
                    x0_f,
                    y0_f,
                    dx_f,
                    t_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    a_xy,
                )

    if needs_cast:
        stock_z[:] = work
    return stock_z


def max_stock_removal_for_segments(
    stock_z: np.ndarray,
    segments: Any,
    x0: float,
    y0: float,
    dx: float,
    tool: ToolDefinition,
    radial_allowance: float = 0.0,
) -> float:
    """Return maximum material depth removed by `segments` against `stock_z` without modifying `stock_z`."""
    seg_arr = _normalize_segments_array(segments)
    if seg_arr.shape[0] == 0 or stock_z.size == 0:
        return 0.0
    t_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(tool, radial_allowance)
    work = stock_z if (stock_z.dtype == np.float32 and stock_z.flags.c_contiguous) else np.ascontiguousarray(stock_z, dtype=np.float32)
    return float(
        _max_stock_removal_numba(
            work, seg_arr, float(x0), float(y0), float(dx), t_code, r_shank, r_tip, half_ang_rad, a_xy
        )
    )


@numba.njit(cache=True)
def _prune_and_stamp_chains_batch_numba(
    stock_z: np.ndarray,
    all_segs: np.ndarray,
    chain_starts: np.ndarray,
    chain_ends: np.ndarray,
    min_remove: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    tool_type_code: int,
    r_shank: float,
    r_tip: float,
    half_ang_rad: float,
    radial_allowance: float,
) -> np.ndarray:
    m = chain_starts.shape[0]
    keep = np.zeros(m, dtype=np.bool_)
    for c in range(m):
        s = int(chain_starts[c])
        e = int(chain_ends[c])
        if e <= s:
            continue
        sub = all_segs[s:e]
        thresh = float(min_remove[c])
        if thresh <= 0.0:
            _stamp_few_segments_serial_numba(
                stock_z, sub, x0, y0, dx, tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
            )
            keep[c] = True
            continue
        rem = _max_stock_removal_numba(
            stock_z, sub, x0, y0, dx, tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
        )
        if rem >= thresh:
            _stamp_few_segments_serial_numba(
                stock_z, sub, x0, y0, dx, tool_type_code, r_shank, r_tip, half_ang_rad, radial_allowance
            )
            keep[c] = True
    return keep


def prune_and_stamp_chains_batch(
    stock_z: np.ndarray,
    seg_list: List[np.ndarray],
    min_remove_list: List[float],
    x0: float,
    y0: float,
    dx: float,
    tool: ToolDefinition,
    radial_allowance: float = 0.0,
) -> np.ndarray:
    """
    Evaluate and stamp a batch of candidate chains sequentially in a single compiled Numba call.
    Mutates `stock_z` in-place for kept chains and returns boolean `keep` mask of length `len(seg_list)`.
    """
    m = len(seg_list)
    if m == 0:
        return np.zeros(0, dtype=np.bool_)
    starts = np.empty(m, dtype=np.int32)
    ends = np.empty(m, dtype=np.int32)
    cur = 0
    non_empty = []
    for idx, s_arr in enumerate(seg_list):
        starts[idx] = cur
        k = int(s_arr.shape[0])
        cur += k
        ends[idx] = cur
        if k > 0:
            non_empty.append(s_arr)
    if cur == 0:
        return np.zeros(m, dtype=np.bool_)
    all_segs = np.ascontiguousarray(np.vstack(non_empty), dtype=np.float32)
    min_rem_arr = np.asarray(min_remove_list, dtype=np.float32)
    t_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(tool, radial_allowance)
    return _prune_and_stamp_chains_batch_numba(
        stock_z,
        all_segs,
        starts,
        ends,
        min_rem_arr,
        float(x0),
        float(y0),
        float(dx),
        t_code,
        r_shank,
        r_tip,
        half_ang_rad,
        a_xy,
    )


@numba.njit(cache=True)
def _infer_radial_lut_from_discrete_kernel(
    di: np.ndarray,
    dj: np.ndarray,
    dz: np.ndarray,
    dx: float,
    n_bins: int = 256,
) -> Tuple[np.ndarray, float]:
    """Fallback continuous radial profile LUT if legacy caller supplies only `(di, dj, dz)`."""
    r_max = 0.0
    for k in range(di.shape[0]):
        rk = math.hypot(float(di[k]) * dx, float(dj[k]) * dx)
        if rk > r_max:
            r_max = rk
    if r_max <= 1e-8:
        return np.zeros(2, dtype=np.float32), 1e-6

    lut = np.full(n_bins, np.float32(1e9), dtype=np.float32)
    inv_dr = (n_bins - 1) / r_max
    for k in range(di.shape[0]):
        rk = math.hypot(float(di[k]) * dx, float(dj[k]) * dx)
        b = int(round(rk * inv_dr))
        if 0 <= b < n_bins and dz[k] < lut[b]:
            lut[b] = dz[k]

    if lut[0] > 1e8:
        lut[0] = np.float32(0.0)
    for b in range(1, n_bins):
        if lut[b] > 1e8 or lut[b] < lut[b - 1]:
            lut[b] = lut[b - 1]
    return lut, r_max


@numba.njit(cache=True)
def _stamp_segments_lut_continuous(
    stock_z: np.ndarray,
    segments: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    lut: np.ndarray,
    r_max: float,
) -> None:
    ny, nx = stock_z.shape
    inv_dx = 1.0 / dx
    n_bins = lut.shape[0]
    inv_dr = (n_bins - 1) / max(r_max, 1e-6)
    r_max_sq = r_max * r_max

    for s in range(segments.shape[0]):
        xs, ys, zs = float(segments[s, 0]), float(segments[s, 1]), float(segments[s, 2])
        xe, ye, ze = float(segments[s, 3]), float(segments[s, 4]), float(segments[s, 5])
        i0 = max(0, int(math.ceil(((min(ys, ye) - r_max) - y0) * inv_dx - 1e-6)))
        i1 = min(ny - 1, int(math.floor(((max(ys, ye) + r_max) - y0) * inv_dx + 1e-6)))
        j0 = max(0, int(math.ceil(((min(xs, xe) - r_max) - x0) * inv_dx - 1e-6)))
        j1 = min(nx - 1, int(math.floor(((max(xs, xe) + r_max) - x0) * inv_dx + 1e-6)))
        dx_s, dy_s, dz_s = xe - xs, ye - ys, ze - zs
        len_sq = dx_s * dx_s + dy_s * dy_s
        inv_len_sq = (1.0 / len_sq) if len_sq > 1e-12 else 0.0

        for i in range(i0, i1 + 1):
            gy = y0 + i * dx
            vy0 = gy - ys
            for j in range(j0, j1 + 1):
                gx = x0 + j * dx
                vx0 = gx - xs
                if len_sq <= 1e-12:
                    t = 0.0 if dz_s >= 0.0 else 1.0
                else:
                    t = (vx0 * dx_s + vy0 * dy_s) * inv_len_sq
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                pz = zs + t * dz_s
                if stock_z[i, j] <= pz:
                    continue
                rx = vx0 - t * dx_s
                ry = vy0 - t * dy_s
                r_sq = rx * rx + ry * ry
                if r_sq <= r_max_sq:
                    fb = math.sqrt(r_sq) * inv_dr
                    b0 = int(math.floor(fb))
                    if b0 >= n_bins - 1:
                        prof = float(lut[n_bins - 1])
                    else:
                        frac = fb - b0
                        prof = float(lut[b0]) * (1.0 - frac) + float(lut[b0 + 1]) * frac
                    cut_h = np.float32(pz + prof)
                    if cut_h < stock_z[i, j]:
                        stock_z[i, j] = cut_h


def apply_tool_segments_to_stock(
    stock_z: np.ndarray,
    segments: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    di: Optional[np.ndarray] = None,
    dj: Optional[np.ndarray] = None,
    dz: Optional[np.ndarray] = None,
    *,
    tool: Optional[ToolDefinition] = None,
    kernel: Optional[ToolKernel] = None,
    radial_allowance: float = 0.0,
) -> None:
    """
    In-place continuous sub-pixel virtual stock material removal for an array of 3D cutting segments:
    `segments` has shape (M, 6): [x_start, y_start, z_start, x_end, y_end, z_end].
    """
    if segments.shape[0] == 0:
        return
    if tool is not None or kernel is not None:
        stamp_toolpath_into_stock(
            stock_z,
            segments,
            x0,
            y0,
            dx,
            tool=tool,
            kernel=kernel,
            radial_allowance=radial_allowance,
        )
        return
    if di is None or dj is None or dz is None or di.shape[0] == 0:
        return

    seg_arr = _normalize_segments_array(segments)
    lut, r_max = _infer_radial_lut_from_discrete_kernel(di, dj, dz, float(dx))
    _stamp_segments_lut_continuous(stock_z, seg_arr, float(x0), float(y0), float(dx), lut, r_max)


@numba.njit(cache=True)
def bilinear_sample(grid_z: np.ndarray, x: float, y: float, x0: float, y0: float, dx: float) -> float:
    ny, nx = grid_z.shape
    fx = (x - x0) / dx
    fy = (y - y0) / dx
    j0 = int(math.floor(fx))
    i0 = int(math.floor(fy))
    du = fx - j0
    dv = fy - i0

    if j0 < 0:
        j0 = 0
        du = 0.0
    elif j0 >= nx - 1:
        j0 = nx - 2
        du = 1.0

    if i0 < 0:
        i0 = 0
        dv = 0.0
    elif i0 >= ny - 1:
        i0 = ny - 2
        dv = 1.0

    z00 = grid_z[i0, j0]
    z10 = grid_z[i0, j0 + 1]
    z01 = grid_z[i0 + 1, j0]
    z11 = grid_z[i0 + 1, j0 + 1]
    return float((1.0 - dv) * ((1.0 - du) * z00 + du * z10) + dv * ((1.0 - du) * z01 + du * z11))


@numba.njit(cache=True)
def max_z_along_link(
    contact_z: np.ndarray,
    xs: float,
    ys: float,
    xe: float,
    ye: float,
    x0: float,
    y0: float,
    dx: float,
) -> float:
    """Find the highest stock-contact Z along the straight line from (xs, ys) to (xe, ye)."""
    dist = math.hypot(xe - xs, ye - ys)
    steps = max(2, int(math.ceil(dist / (0.5 * dx))))
    highest = -1e9
    for k in range(steps + 1):
        t = k / steps
        px = xs + t * (xe - xs)
        py = ys + t * (ye - ys)
        val = bilinear_sample(contact_z, px, py, x0, y0, dx)
        if val > highest:
            highest = val
    return highest
