from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numba
import numpy as np
from scipy.ndimage import gaussian_filter

from .geometry import decode_image_to_float_array, parse_mesh_bytes, summarize_mesh_bounds
from .rotary_models import RotaryProject, RotarySourceSetup, RotaryStockSetup

try:
    import _coincam_rs
except ImportError:
    _coincam_rs = None


MAX_ROTARY_X_CELLS = 2400
MAX_ROTARY_THETA_CELLS = 2400


@dataclass
class RotaryGrid:
    radii: np.ndarray           # float32 (n_theta, n_x) radial distance from X-centerline (mm)
    x_coords: np.ndarray        # float32 (n_x,) X coordinates along rotary axis (mm)
    theta_deg: np.ndarray       # float32 (n_theta,) angular coordinates in [0, 360) (deg)
    dx: float                   # axial X spacing (mm)
    ds: float                   # circumferential arc-length spacing at stock_radius (mm)
    stock_radius: float         # outer stock cylinder radius (mm)
    x_min: float                # stock start X (mm)
    x_max: float                # stock end X (mm)
    machinable_x_min: float     # machinable zone start X after chuck margin (mm)
    machinable_x_max: float     # machinable zone end X before tailstock margin (mm)

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.radii.shape[0]), int(self.radii.shape[1]))

    @property
    def n_theta(self) -> int:
        return int(self.radii.shape[0])

    @property
    def n_x(self) -> int:
        return int(self.radii.shape[1])

    @property
    def dtheta_deg(self) -> float:
        return 360.0 / float(max(1, self.n_theta))

    @property
    def circumference(self) -> float:
        return 2.0 * math.pi * float(self.stock_radius)


def periodic_gaussian_smooth(arr: np.ndarray, sigma: float) -> np.ndarray:
    """
    Smooth a `(n_theta, n_x)` cylindrical array with periodic wrap along axis 0 (`theta`)
    and clamped edges along axis 1 (`x`), using `_coincam_rs.gaussian_blur_2d` when available.
    """
    sig = float(sigma)
    if sig <= 1e-4 or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)

    n_theta = int(arr.shape[0])
    pad = min(n_theta, max(2, int(math.ceil(4.0 * sig))))
    padded = np.ascontiguousarray(
        np.pad(arr.astype(np.float32, copy=False), ((pad, pad), (0, 0)), mode="wrap"),
        dtype=np.float32,
    )

    if _coincam_rs is not None and hasattr(_coincam_rs, "gaussian_blur_2d"):
        blurred = _coincam_rs.gaussian_blur_2d(padded, sig)
    else:
        blurred = gaussian_filter(padded, sigma=sig, mode="nearest").astype(np.float32, copy=False)

    return np.ascontiguousarray(blurred[pad : pad + n_theta, :], dtype=np.float32)


def _compute_grid_axes(stock: RotaryStockSetup) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    stock_radius = 0.5 * float(stock.diameter)
    length = float(stock.length)
    res = max(0.02, float(stock.grid_resolution))

    n_x = max(16, min(MAX_ROTARY_X_CELLS, int(round(length / res)) + 1))
    x_coords = np.linspace(0.0, length, n_x, dtype=np.float32)
    dx = float(x_coords[1] - x_coords[0]) if n_x > 1 else res

    circumference = 2.0 * math.pi * stock_radius
    n_theta = max(36, min(MAX_ROTARY_THETA_CELLS, int(round(circumference / dx))))
    theta_deg = (np.arange(n_theta, dtype=np.float32) * np.float32(360.0 / n_theta)).astype(np.float32)
    ds = circumference / float(n_theta)

    mach_min = min(float(stock.chuck_margin_x), max(0.0, length - 2.0))
    mach_max = max(mach_min + 1.0, length - float(stock.tailstock_margin_x))
    mach_max = min(length, mach_max)

    return x_coords, theta_deg, dx, ds, mach_min, mach_max


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = max(edge1 - edge0, 1e-6)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _build_procedural_norm(
    preset: str,
    theta_rad: np.ndarray,  # (n_theta, 1)
    u_x: np.ndarray,        # (1, n_x) in [0, 1] over machinable zone
    wrap_repeats: int,
) -> np.ndarray:
    """
    Generate a normalized [0, 1] relief field on `(n_theta, n_x)` where:
      1.0 = outer stock surface (`stock_radius`),
      0.0 = deepest carved valley (`stock_radius - relief_depth`).
    """
    rep = max(1, int(wrap_repeats))

    if preset == "fluted_column":
        # Classical fluted column with raised end collars, torus rings, and 12*rep concave flutes
        n_flutes = 12 * rep
        # Crisp semicircular flutes with narrow flat fillets between flutes
        phase = (theta_rad * n_flutes) / (2.0 * math.pi)
        frac = phase - np.floor(phase)  # [0, 1) within each flute pitch
        # Flute occupies [0.12, 0.88] of pitch; raised fillet occupies edges
        flute_u = np.clip((frac - 0.12) / 0.76, 0.0, 1.0)
        flute_carve = np.maximum(0.0, np.sin(math.pi * flute_u)) ** 0.75  # 0 at fillet, 1 at flute center

        # Shaft envelope: flutes active in u in [0.16, 0.84], smoothly terminated
        shaft_mask = _smoothstep(0.14, 0.19, u_x) * (1.0 - _smoothstep(0.81, 0.86, u_x))
        # Decorative bead/torus moldings near base and capital
        bead_l = np.exp(-((u_x - 0.11) / 0.025) ** 2)
        bead_r = np.exp(-((u_x - 0.89) / 0.025) ** 2)
        cove_l = np.exp(-((u_x - 0.06) / 0.022) ** 2)
        cove_r = np.exp(-((u_x - 0.94) / 0.022) ** 2)

        norm = 0.94 - 0.86 * shaft_mask * flute_carve - 0.30 * (cove_l + cove_r) + 0.08 * (bead_l + bead_r)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    if preset == "helical_ring":
        # Braided multi-start helical rope/scroll band framed by smooth end rings
        n_starts = 6 * rep
        twist_turns = 2.0
        ang_main = n_starts * theta_rad + (2.0 * math.pi * twist_turns * rep) * u_x
        ang_counter = n_starts * theta_rad - (2.0 * math.pi * twist_turns * rep) * u_x

        primary = np.maximum(0.0, 0.5 + 0.5 * np.cos(ang_main))
        secondary = np.maximum(0.0, 0.5 + 0.5 * np.cos(ang_counter))
        braid = np.maximum(primary ** 0.85, 0.72 * (secondary ** 1.1))

        band_mask = _smoothstep(0.10, 0.15, u_x) * (1.0 - _smoothstep(0.85, 0.90, u_x))
        groove_l = np.exp(-((u_x - 0.09) / 0.016) ** 2)
        groove_r = np.exp(-((u_x - 0.91) / 0.016) ** 2)

        norm = 1.0 - band_mask * (1.0 - braid) * 0.92 - 0.55 * (groove_l + groove_r)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    if preset == "knurled_cylinder":
        # Precision diamond-knurled grip cylinder with raised smooth end collars
        n_pitch = 18 * rep
        u_scale = 2.2 * n_pitch / (2.0 * math.pi)
        p1 = (theta_rad * n_pitch / (2.0 * math.pi)) + u_x * (u_scale * 2.0 * math.pi * 0.18)
        p2 = (theta_rad * n_pitch / (2.0 * math.pi)) - u_x * (u_scale * 2.0 * math.pi * 0.18)

        # Triangle waves in [0, 1]
        t1 = 1.0 - 2.0 * np.abs((p1 - np.floor(p1)) - 0.5)
        t2 = 1.0 - 2.0 * np.abs((p2 - np.floor(p2)) - 0.5)
        # Crisp pyramidal diamonds with slightly flat tops
        diamond = np.clip(np.minimum(t1, t2) * 1.15, 0.0, 1.0)

        grip_mask = _smoothstep(0.11, 0.14, u_x) * (1.0 - _smoothstep(0.86, 0.89, u_x))
        undercut_l = np.exp(-((u_x - 0.105) / 0.014) ** 2)
        undercut_r = np.exp(-((u_x - 0.895) / 0.014) ** 2)

        norm = 1.0 - grip_mask * (1.0 - diamond) * 0.88 - 0.65 * (undercut_l + undercut_r)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    # Default / "chess_pawn": classical turned chess pawn with subtle faceted base & collar
    u = np.clip(u_x, 0.0, 1.0)
    # Build piecewise smooth profile along u in [0, 1] (0 = base, 1 = head)
    profile = np.full_like(u, 0.35, dtype=np.float32)

    # Base plinth [0.00..0.18]
    base = 0.96 - 0.18 * _smoothstep(0.08, 0.16, u)
    # Cove + torus ring [0.16..0.28]
    cove = 0.55 + 0.20 * np.exp(-((u - 0.22) / 0.032) ** 2)
    # Tapered stem [0.26..0.62]
    stem_t = np.clip((u - 0.26) / 0.36, 0.0, 1.0)
    stem = 0.56 * (1.0 - 0.55 * stem_t) + 0.06 * np.cos(math.pi * stem_t)
    # Neck collar [0.62..0.72]
    collar = 0.25 + 0.44 * np.exp(-((u - 0.66) / 0.032) ** 2)
    # Spherical head [0.72..0.96]
    head_u = (u - 0.84) / 0.125
    head_sq = np.maximum(0.0, 1.0 - head_u * head_u)
    head = 0.14 + 0.62 * np.sqrt(head_sq)

    w_base = 1.0 - _smoothstep(0.14, 0.18, u)
    w_cove = _smoothstep(0.14, 0.18, u) * (1.0 - _smoothstep(0.25, 0.29, u))
    w_stem = _smoothstep(0.25, 0.29, u) * (1.0 - _smoothstep(0.60, 0.63, u))
    w_collar = _smoothstep(0.60, 0.63, u) * (1.0 - _smoothstep(0.71, 0.74, u))
    w_head = _smoothstep(0.71, 0.74, u)

    w_sum = np.maximum(w_base + w_cove + w_stem + w_collar + w_head, 1e-6)
    profile = (w_base * base + w_cove * cove + w_stem * stem + w_collar * collar + w_head * head) / w_sum

    # Subtle 12-sided decorative facets on stem so rotary orientation is visually legible
    facets = 0.035 * np.cos(12 * rep * theta_rad) * w_stem
    norm = profile + facets
    return np.clip(norm, 0.0, 1.0).astype(np.float32)


def _sample_heightmap_cylindrical(
    img_norm: np.ndarray,
    theta_deg: np.ndarray,
    x_coords: np.ndarray,
    mach_min: float,
    mach_max: float,
    source: RotarySourceSetup,
) -> np.ndarray:
    """
    Wrap a 2D `[0, 1]` heightmap seamlessly around 360° onto `(n_theta, n_x)` with
    periodic bilinear interpolation along theta and clamped axial mapping along X.
    """
    ih, iw = int(img_norm.shape[0]), int(img_norm.shape[1])
    if ih < 2 or iw < 2:
        return np.ones((theta_deg.size, x_coords.size), dtype=np.float32)

    rep = max(1, int(source.wrap_repeats))
    ang_shifted = (theta_deg.astype(np.float64) - float(source.angle_offset_deg)) % 360.0
    v_frac = (ang_shifted / 360.0 * float(rep)) % 1.0  # [0, 1) periodic around circumference
    vv = v_frac * float(ih)
    v0 = np.floor(vv).astype(np.int32) % ih
    v1 = (v0 + 1) % ih
    dv = (vv - np.floor(vv)).astype(np.float32)[:, None]

    mach_span = max(1e-3, mach_max - mach_min)
    mach_center = 0.5 * (mach_min + mach_max)
    scale = max(0.05, float(source.scale_x_pct) / 100.0)
    eff_span = mach_span * scale
    u_frac = ((x_coords.astype(np.float64) - mach_center - float(source.offset_x)) / eff_span) + 0.5
    uu = u_frac * float(iw - 1)
    in_u = (u_frac >= 0.0) & (u_frac <= 1.0)

    u0 = np.clip(np.floor(uu).astype(np.int32), 0, iw - 1)
    u1 = np.clip(u0 + 1, 0, iw - 1)
    du = np.clip(uu - np.floor(uu), 0.0, 1.0).astype(np.float32)[None, :]

    s00 = img_norm[v0[:, None], u0[None, :]]
    s01 = img_norm[v0[:, None], u1[None, :]]
    s10 = img_norm[v1[:, None], u0[None, :]]
    s11 = img_norm[v1[:, None], u1[None, :]]

    row0 = s00 * (1.0 - du) + s01 * du
    row1 = s10 * (1.0 - du) + s11 * du
    sampled = (1.0 - dv) * row0 + dv * row1

    out = np.ones((theta_deg.size, x_coords.size), dtype=np.float32)
    out[:, in_u] = sampled[:, in_u]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@numba.njit(cache=True)
def _unwrap_mesh_cylindrical_numba(
    tris: np.ndarray,
    x_coords: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    dx: float,
    x0: float,
    dtheta_rad: float,
    empty_r: float,
) -> np.ndarray:
    """
    Exact 3D radial ray-triangle unwrapping of `(T, 3, 3)` triangles where axis 0 is X (rotary axis)
    and axes (1, 2) are the radial YZ plane. For each `(theta_i, x_j)`, casts a ray from
    `O = (x_j, 0, 0)` along `D = (0, cos(theta_i), sin(theta_i))` and records the maximum hit radius.
    """
    n_theta = cos_t.shape[0]
    n_x = x_coords.shape[0]
    rbuf = np.full((n_theta, n_x), np.float32(empty_r), dtype=np.float32)
    inv_dx = 1.0 / max(dx, 1e-6)
    inv_dt = 1.0 / max(dtheta_rad, 1e-6)
    two_pi = 2.0 * math.pi

    for t in range(tris.shape[0]):
        ax, ay, az = float(tris[t, 0, 0]), float(tris[t, 0, 1]), float(tris[t, 0, 2])
        bx, by, bz = float(tris[t, 1, 0]), float(tris[t, 1, 1]), float(tris[t, 1, 2])
        cx, cy, cz = float(tris[t, 2, 0]), float(tris[t, 2, 1]), float(tris[t, 2, 2])

        min_x = ax
        if bx < min_x:
            min_x = bx
        if cx < min_x:
            min_x = cx
        max_x = ax
        if bx > max_x:
            max_x = bx
        if cx > max_x:
            max_x = cx

        j_start = int(math.floor((min_x - x0) * inv_dx))
        j_end = int(math.ceil((max_x - x0) * inv_dx))
        if j_end < 0 or j_start >= n_x:
            continue
        if j_start < 0:
            j_start = 0
        if j_end >= n_x:
            j_end = n_x - 1

        # Edge vectors for Moller-Trumbore ray-triangle intersection
        e1x, e1y, e1z = bx - ax, by - ay, bz - az
        e2x, e2y, e2z = cx - ax, cy - ay, cz - az

        # Determine angular interval in [0, 2*pi)
        ra = math.hypot(ay, az)
        rb = math.hypot(by, bz)
        rc = math.hypot(cy, cz)

        full_circle = False
        if ra < 1e-4 or rb < 1e-4 or rc < 1e-4:
            full_circle = True
        else:
            ta = math.atan2(az, ay)
            if ta < 0.0:
                ta += two_pi
            tb = math.atan2(bz, by)
            if tb < 0.0:
                tb += two_pi
            tc = math.atan2(cz, cy)
            if tc < 0.0:
                tc += two_pi

            # Unwrap tb, tc relative to ta
            db = tb - ta
            if db > math.pi:
                db -= two_pi
            elif db < -math.pi:
                db += two_pi
            tb_u = ta + db

            dc = tc - ta
            if dc > math.pi:
                dc -= two_pi
            elif dc < -math.pi:
                dc += two_pi
            tc_u = ta + dc

            if abs(tb_u - tc_u) >= math.pi - 1e-4:
                full_circle = True
            else:
                min_t = ta
                if tb_u < min_t:
                    min_t = tb_u
                if tc_u < min_t:
                    min_t = tc_u
                max_t = ta
                if tb_u > max_t:
                    max_t = tb_u
                if tc_u > max_t:
                    max_t = tc_u

        if full_circle:
            i_lo = 0
            i_hi = n_theta - 1
        else:
            i_lo = int(math.floor(min_t * inv_dt)) - 1
            i_hi = int(math.ceil(max_t * inv_dt)) + 1
            if i_hi - i_lo >= n_theta:
                i_lo = 0
                i_hi = n_theta - 1

        for ii in range(i_lo, i_hi + 1):
            i = ii % n_theta
            if i < 0:
                i += n_theta
            dy = float(cos_t[i])
            dz = float(sin_t[i])

            # P = D x E2 where D = (0, dy, dz)
            px = dy * e2z - dz * e2y
            py = dz * e2x
            pz = -dy * e2x
            det = e1x * px + e1y * py + e1z * pz
            if abs(det) < 1e-10:
                continue
            inv_det = 1.0 / det

            # T = O - A = (xj - ax, -ay, -az)
            ty = -ay
            tz = -az
            # Q_x = ty * e1z - tz * e1y (independent of xj)
            qx_base = ty * e1z - tz * e1y

            for j in range(j_start, j_end + 1):
                tx = float(x_coords[j]) - ax
                u_b = (tx * px + ty * py + tz * pz) * inv_det
                if u_b < -1e-4 or u_b > 1.0001:
                    continue

                # Q = T x E1
                qy = tz * e1x - tx * e1z
                qz = tx * e1y - ty * e1x

                v_b = (dy * qy + dz * qz) * inv_det
                if v_b < -1e-4 or (u_b + v_b) > 1.0001:
                    continue

                dist_r = (e2x * qx_base + e2y * qy + e2z * qz) * inv_det
                if dist_r >= 0.0 and dist_r > rbuf[i, j]:
                    rbuf[i, j] = np.float32(dist_r)

    return rbuf


def _orient_mesh_for_rotary(tris: np.ndarray, mesh_axis: str) -> np.ndarray:
    """Permute `(T, 3, 3)` mesh axes so `mesh_axis` becomes column 0 (rotary X-axis)."""
    out = np.empty_like(tris, dtype=np.float32)
    x = tris[:, :, 0]
    y = tris[:, :, 1]
    z = tris[:, :, 2]
    if mesh_axis == "Y":
        out[:, :, 0], out[:, :, 1], out[:, :, 2] = y, z, x
    elif mesh_axis == "Z":
        out[:, :, 0], out[:, :, 1], out[:, :, 2] = z, x, y
    else:
        out[:, :, 0], out[:, :, 1], out[:, :, 2] = x, y, z
    return out


def build_rotary_target_grid(
    project: RotaryProject,
    raw_bytes: Optional[bytes] = None,
    filename: Optional[str] = None,
) -> RotaryGrid:
    """
    Build the `(n_theta, n_x)` cylindrical target radius grid for a `RotaryProject`.
    Supports:
      - `procedural`: fluted_column, helical_ring, knurled_cylinder, chess_pawn
      - `heightmap`: 2D image wrapped seamlessly around 360°
      - `mesh`: 3D STL/OBJ mesh unwrapped radially around `source.mesh_axis`
    All output radii are safely clamped to `[stock.min_core_radius, stock_radius]`.
    """
    stock = project.stock
    source = project.source

    stock_radius = 0.5 * float(stock.diameter)
    min_core = min(float(stock.min_core_radius), max(0.5, stock_radius - 0.5))
    max_carve_depth = max(0.05, min(float(source.relief_depth), stock_radius - min_core))

    x_coords, theta_deg, dx, ds, mach_min, mach_max = _compute_grid_axes(stock)
    n_theta = int(theta_deg.size)
    n_x = int(x_coords.size)

    mach_mask_x = (x_coords >= mach_min - 1e-5) & (x_coords <= mach_max + 1e-5)
    mach_span = max(1e-3, mach_max - mach_min)
    mach_center = 0.5 * (mach_min + mach_max)

    if source.source_type == "heightmap" and raw_bytes is not None and len(raw_bytes) > 0:
        img_norm = decode_image_to_float_array(raw_bytes)
        norm = _sample_heightmap_cylindrical(img_norm, theta_deg, x_coords, mach_min, mach_max, source)
        if source.invert:
            norm = 1.0 - norm
        radii = np.full((n_theta, n_x), np.float32(stock_radius), dtype=np.float32)
        radii[:, mach_mask_x] = (
            stock_radius - max_carve_depth * (1.0 - norm[:, mach_mask_x])
        ).astype(np.float32)

    elif source.source_type == "mesh" and raw_bytes is not None and len(raw_bytes) > 0:
        tris = parse_mesh_bytes(raw_bytes, filename or source.source_filename or "model.stl")
        source.mesh_info = summarize_mesh_bounds(tris)
        t = _orient_mesh_for_rotary(tris, source.mesh_axis)

        pts = t.reshape(-1, 3)
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        mid_x = 0.5 * float(mins[0] + maxs[0])
        mid_y = 0.5 * float(mins[1] + maxs[1])
        mid_z = 0.5 * float(mins[2] + maxs[2])

        t[:, :, 0] -= np.float32(mid_x)
        t[:, :, 1] -= np.float32(mid_y)
        t[:, :, 2] -= np.float32(mid_z)

        span_x = max(float(maxs[0] - mins[0]), 1e-5)
        rad_vals = np.hypot(t[:, :, 1], t[:, :, 2])
        max_mesh_r = max(float(rad_vals.max()), 1e-5)

        scale_x = (float(source.scale_x_pct) / 100.0) * (mach_span / span_x)
        scale_r = stock_radius / max_mesh_r
        t[:, :, 0] = t[:, :, 0] * np.float32(scale_x) + np.float32(mach_center + float(source.offset_x))
        t[:, :, 1] *= np.float32(scale_r)
        t[:, :, 2] *= np.float32(scale_r)

        if abs(source.angle_offset_deg) > 1e-4:
            ang = math.radians(float(source.angle_offset_deg))
            ca, sa = math.cos(ang), math.sin(ang)
            y_old = t[:, :, 1].copy()
            z_old = t[:, :, 2].copy()
            t[:, :, 1] = (y_old * ca - z_old * sa).astype(np.float32)
            t[:, :, 2] = (y_old * sa + z_old * ca).astype(np.float32)

        theta_rad_1d = np.deg2rad(theta_deg.astype(np.float64))
        cos_t = np.cos(theta_rad_1d).astype(np.float32)
        sin_t = np.sin(theta_rad_1d).astype(np.float32)
        dtheta_rad = 2.0 * math.pi / float(n_theta)

        raw_r = _unwrap_mesh_cylindrical_numba(
            np.ascontiguousarray(t, dtype=np.float32),
            x_coords,
            cos_t,
            sin_t,
            dx,
            float(x_coords[0]),
            dtheta_rad,
            -1.0,
        )

        floor_r = max(min_core, stock_radius - max_carve_depth)
        valid = raw_r >= 0.0
        radii = np.full((n_theta, n_x), np.float32(stock_radius), dtype=np.float32)
        if np.any(valid):
            r_mach = np.where(valid, raw_r, np.float32(floor_r)).astype(np.float32)
            if source.invert:
                r_mach = np.float32(stock_radius + floor_r) - r_mach
            radii[:, mach_mask_x] = r_mach[:, mach_mask_x]
        else:
            radii[:, mach_mask_x] = np.float32(floor_r)

    else:
        # Procedural cylindrical preset
        scale = max(0.05, float(source.scale_x_pct) / 100.0)
        eff_span = mach_span * scale
        u_x_1d = ((x_coords.astype(np.float32) - np.float32(mach_center + float(source.offset_x))) / np.float32(eff_span)) + np.float32(0.5)
        theta_rad_1d = np.deg2rad((theta_deg.astype(np.float32) - np.float32(source.angle_offset_deg)) % np.float32(360.0))

        norm = _build_procedural_norm(
            source.procedural_preset,
            theta_rad_1d[:, None],
            u_x_1d[None, :],
            source.wrap_repeats,
        )
        if source.invert:
            norm = 1.0 - norm

        radii = np.full((n_theta, n_x), np.float32(stock_radius), dtype=np.float32)
        in_design = mach_mask_x & (u_x_1d >= 0.0) & (u_x_1d <= 1.0)
        radii[:, in_design] = (
            stock_radius - max_carve_depth * (1.0 - norm[:, in_design])
        ).astype(np.float32)

    # Apply optional periodic Gaussian smoothing inside machinable zone
    if float(source.smoothing_sigma) > 1e-4:
        smoothed = periodic_gaussian_smooth(radii, float(source.smoothing_sigma))
        radii[:, mach_mask_x] = smoothed[:, mach_mask_x]

    # Enforce chuck/tailstock margins and minimum core radius safety clamp
    radii[:, ~mach_mask_x] = np.float32(stock_radius)
    np.clip(radii, np.float32(min_core), np.float32(stock_radius), out=radii)

    return RotaryGrid(
        radii=np.ascontiguousarray(radii, dtype=np.float32),
        x_coords=x_coords,
        theta_deg=theta_deg,
        dx=dx,
        ds=ds,
        stock_radius=stock_radius,
        x_min=float(x_coords[0]),
        x_max=float(x_coords[-1]),
        machinable_x_min=float(mach_min),
        machinable_x_max=float(mach_max),
    )


def pack_rotary_grid_preview(
    grid: RotaryGrid,
    radii_override: Optional[np.ndarray] = None,
    rest_delta: Optional[np.ndarray] = None,
    max_theta: int = 180,
    max_x: int = 240,
) -> Dict[str, Any]:
    """
    Downsample and pack a `RotaryGrid` (and optional `radii_override` / `rest_delta`)
    into base64 little-endian float32 arrays for fast 3D WebGL cylindrical preview.
    """
    src_r = radii_override if radii_override is not None else grid.radii
    nt, nx = int(src_r.shape[0]), int(src_r.shape[1])

    out_nt = min(nt, max(16, int(max_theta)))
    out_nx = min(nx, max(16, int(max_x)))

    # Periodic theta indices [0, nt) without duplicating seam; inclusive X indices [0, nx-1]
    t_idx = np.floor(np.linspace(0, nt, out_nt, endpoint=False)).astype(np.int32)
    t_idx = np.clip(t_idx, 0, nt - 1)
    x_idx = np.round(np.linspace(0, nx - 1, out_nx)).astype(np.int32)

    r_sub = np.ascontiguousarray(src_r[np.ix_(t_idx, x_idx)], dtype="<f4")
    radii_b64 = base64.b64encode(r_sub.tobytes()).decode("ascii")

    rest_b64: Optional[str] = None
    if rest_delta is not None and rest_delta.shape == src_r.shape:
        d_sub = np.ascontiguousarray(rest_delta[np.ix_(t_idx, x_idx)], dtype="<f4")
        rest_b64 = base64.b64encode(d_sub.tobytes()).decode("ascii")

    return {
        "n_theta": int(out_nt),
        "n_x": int(out_nx),
        "x_min": float(grid.x_min),
        "x_max": float(grid.x_max),
        "stock_radius": float(grid.stock_radius),
        "machinable_x_min": float(grid.machinable_x_min),
        "machinable_x_max": float(grid.machinable_x_max),
        "min_r": float(np.min(r_sub)) if r_sub.size > 0 else float(grid.stock_radius),
        "max_r": float(np.max(r_sub)) if r_sub.size > 0 else float(grid.stock_radius),
        "radii_b64": radii_b64,
        "rest_b64": rest_b64,
    }
