from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import numba
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .models import BlankSetup, SideReliefSetup


MAX_GRID_SIDE = 16001


def compute_effective_grid_resolution(
    diameter: float,
    requested_dx: float,
    max_grid_side: int = MAX_GRID_SIDE,
) -> float:
    r_blank = max(0.0, float(diameter) * 0.5)
    max_inner_half = max(16, (int(max_grid_side) - 1) // 2 - 2)
    min_safe_dx = (r_blank + 1.0) / float(max_inner_half)
    return float(max(float(requested_dx), min_safe_dx))


@dataclass
class CoinGrid:
    diameter: float
    thickness: float
    rim_margin: float
    dx: float
    xs: np.ndarray          # (W,) float32 X coordinates, centered at 0
    ys: np.ndarray          # (H,) float32 Y coordinates, centered at 0 (row 0 = -Y, row H-1 = +Y)
    radius_map: np.ndarray  # (H, W) float32 radial distance from (0,0)
    blank_mask: np.ndarray  # (H, W) bool: inside circular coin blank
    cut_mask: np.ndarray    # (H, W) bool: inside machinable radius (blank_radius - rim_margin)

    @property
    def shape(self) -> Tuple[int, int]:
        return (len(self.ys), len(self.xs))

    @property
    def xx(self) -> np.ndarray:
        return np.broadcast_to(self.xs[None, :], (len(self.ys), len(self.xs)))

    @property
    def yy(self) -> np.ndarray:
        return np.broadcast_to(self.ys[:, None], (len(self.ys), len(self.xs)))

    @property
    def blank_radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def cut_radius(self) -> float:
        return max(0.5, 0.5 * self.diameter - self.rim_margin)

    def xy_to_ij(self, x: float, y: float) -> Tuple[int, int]:
        j = int(round((x - float(self.xs[0])) / self.dx))
        i = int(round((y - float(self.ys[0])) / self.dx))
        return i, j


def create_coin_grid(blank: BlankSetup, max_grid_side: int = MAX_GRID_SIDE) -> CoinGrid:
    r_blank = 0.5 * float(blank.diameter)
    dx = compute_effective_grid_resolution(
        blank.diameter, blank.grid_resolution, max_grid_side=max_grid_side
    )
    max_half_cells = max(18, (int(max_grid_side) - 1) // 2)
    # Pad grid by ~1.0mm beyond blank radius so full-blank facing passes can cleanly overhang the edge
    half_cells = min(
        max_half_cells,
        int(math.ceil((r_blank + 1.0) / dx - 1e-9)) + 2,
    )
    coords = np.arange(-half_cells, half_cells + 1, dtype=np.float32) * np.float32(dx)
    rr = np.hypot(coords[:, None], coords[None, :]).astype(np.float32, copy=False)
    blank_mask = rr <= (r_blank + 1e-5)
    r_cut = max(0.5, r_blank - blank.rim_margin)
    cut_mask = rr <= (r_cut + 1e-5)
    return CoinGrid(
        diameter=blank.diameter,
        thickness=blank.thickness,
        rim_margin=blank.rim_margin,
        dx=dx,
        xs=coords,
        ys=coords,
        radius_map=rr,
        blank_mask=blank_mask,
        cut_mask=cut_mask,
    )


def parse_mesh_bytes(data: bytes, filename: str) -> np.ndarray:
    """Parse binary/ASCII STL or Wavefront OBJ into finite (N, 3, 3) float32 triangles."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "stl"
    if ext == "obj":
        tris = _parse_obj(data.decode("utf-8", errors="ignore"))
    else:
        tris = _parse_stl(data)

    # Filter out any degenerate / NaN / Inf triangles
    valid_mask = np.all(np.isfinite(tris), axis=(1, 2))
    tris = tris[valid_mask]
    if tris.shape[0] == 0:
        raise ValueError("Mesh contains no finite triangles.")
    return tris


def summarize_mesh_bounds(tris: np.ndarray) -> str:
    pts = tris.reshape(-1, 3)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    sx, sy, sz = float(maxs[0] - mins[0]), float(maxs[1] - mins[1]), float(maxs[2] - mins[2])
    return f"{sx:.1f}×{sy:.1f}×{sz:.1f}mm · {tris.shape[0]:,} tris"


def _parse_stl(data: bytes) -> np.ndarray:
    head_sample = data[:2048].lower()
    looks_ascii = head_sample.lstrip().startswith(b"solid") and (b"facet" in head_sample and b"vertex" in head_sample)

    if not looks_ascii and len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        max_possible = (len(data) - 84) // 50
        if 0 < tri_count <= max_possible:
            stl_dtype = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("vertices", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            recs = np.frombuffer(data, dtype=stl_dtype, offset=84, count=tri_count)
            return np.array(recs["vertices"], dtype=np.float32, copy=True)

    # ASCII STL parser
    text = data.decode("utf-8", errors="ignore")
    verts = []
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("vertex"):
            parts = s.split()
            if len(parts) >= 4:
                try:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                except ValueError:
                    continue
    if len(verts) < 3:
        raise ValueError("STL file contains no valid triangles.")
    n_tri = len(verts) // 3
    return np.array(verts[: n_tri * 3], dtype=np.float32).reshape(n_tri, 3, 3)


def _parse_obj(text: str) -> np.ndarray:
    vertices = []
    faces = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("v "):
            parts = s.split()
            if len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif s.startswith("f "):
            parts = s.split()[1:]
            idx = []
            for p in parts:
                v_str = p.split("/")[0]
                if not v_str:
                    continue
                vi = int(v_str)
                idx.append(len(vertices) + vi if vi < 0 else vi - 1)
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    if not vertices or not faces:
        raise ValueError("OBJ file contains no valid geometry.")
    v_arr = np.array(vertices, dtype=np.float32)
    f_arr = np.array(faces, dtype=np.int32)
    return v_arr[f_arr]


@numba.njit(cache=True)
def _rasterize_triangles_max_z(
    tris: np.ndarray,
    x0: float,
    y0: float,
    dx: float,
    nx: int,
    ny: int,
    empty_z: float,
) -> np.ndarray:
    """Fast barycentric Z-buffer rasterizer returning top (+Z) heightmap."""
    zbuf = np.full((ny, nx), empty_z, dtype=np.float32)
    inv_dx = 1.0 / dx

    for t in range(tris.shape[0]):
        ax, ay, az = tris[t, 0, 0], tris[t, 0, 1], tris[t, 0, 2]
        bx, by, bz = tris[t, 1, 0], tris[t, 1, 1], tris[t, 1, 2]
        cx, cy, cz = tris[t, 2, 0], tris[t, 2, 1], tris[t, 2, 2]

        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-12:
            continue
        inv_denom = 1.0 / denom

        min_x = min(ax, min(bx, cx))
        max_x = max(ax, max(bx, cx))
        min_y = min(ay, min(by, cy))
        max_y = max(ay, max(by, cy))

        j_start = max(0, int(math.floor((min_x - x0) * inv_dx)))
        j_end = min(nx - 1, int(math.ceil((max_x - x0) * inv_dx)))
        i_start = max(0, int(math.floor((min_y - y0) * inv_dx)))
        i_end = min(ny - 1, int(math.ceil((max_y - y0) * inv_dx)))

        for i in range(i_start, i_end + 1):
            py = y0 + i * dx
            for j in range(j_start, j_end + 1):
                px = x0 + j * dx
                w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * inv_denom
                if w1 < -1e-5:
                    continue
                w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * inv_denom
                if w2 < -1e-5:
                    continue
                w3 = 1.0 - w1 - w2
                if w3 < -1e-5:
                    continue
                pz = w1 * az + w2 * bz + w3 * cz
                if pz > zbuf[i, j]:
                    zbuf[i, j] = pz
    return zbuf


def _orient_mesh_up_axis(tris: np.ndarray, up_axis: str) -> np.ndarray:
    """Permute 3D mesh axes so the chosen `up_axis` becomes +Z cleanly without mirroring."""
    pts = tris.reshape(-1, 3)
    spans = pts.max(axis=0) - pts.min(axis=0)

    resolved = up_axis
    if resolved == "auto":
        # Detect if the STL is a flat relief lying in XZ (thin Y) or YZ (thin X) instead of XY (thin Z)
        sx, sy, sz = float(spans[0]), float(spans[1]), float(spans[2])
        min_s = min(sx, sy, sz)
        med_s = sorted([sx, sy, sz])[1]
        if min_s < 0.62 * max(med_s, 1e-6):
            if sy == min_s:
                resolved = "-Y"  # Standard upright Y-front sculpture / Blender XZ relief
            elif sx == min_s:
                resolved = "+X"
            else:
                resolved = "+Z"
        else:
            resolved = "+Z"

    t = np.empty_like(tris)
    x = tris[:, :, 0]
    y = tris[:, :, 1]
    z = tris[:, :, 2]

    if resolved == "+Z":
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = x, y, z
    elif resolved == "-Z":
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = -x, y, -z
    elif resolved == "-Y":
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = x, z, -y
    elif resolved == "+Y":
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = -x, z, y
    elif resolved == "+X":
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = y, z, x
    elif resolved == "-X":
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = -y, z, -x
    else:
        t[:, :, 0], t[:, :, 1], t[:, :, 2] = x, y, z
    return t


def _effective_inner_coin_diameter(grid: CoinGrid, setup: SideReliefSetup) -> float:
    rim_inset = float(setup.rim_width) if setup.add_coin_rim else 0.0
    return 2.0 * max(1.0, grid.cut_radius - rim_inset)


def mesh_to_normalized_relief(
    tris: np.ndarray,
    grid: CoinGrid,
    setup: Optional[SideReliefSetup] = None,
    extract_side: Literal["obverse", "reverse"] = "obverse",
    flip_axis: Literal["X", "Y"] = "Y",
    is_shared_two_sided_mesh: bool = False,
) -> np.ndarray:
    """
    Project a 3D triangle mesh onto `grid` as a normalized [0, 1] relief heightfield,
    applying full 3D orientation (`mesh_up_axis`, `mesh_tilt_x/y`), optional two-sided flip,
    and 2D placement (`scale_pct`, `aspect_ratio_x`, `rotate_deg`, `offset_x`, `offset_y`, `z_floor_pct`).
    """
    if setup is None:
        setup = SideReliefSetup()

    # 1. Orient chosen up-axis toward +Z
    t = _orient_mesh_up_axis(tris, setup.mesh_up_axis)

    # Center in 3D before tilting
    pts = t.reshape(-1, 3)
    mid3 = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    t -= mid3

    # 2. Optional 3D pitch/roll adjustments
    if abs(setup.mesh_tilt_x_deg) > 1e-4:
        ax = math.radians(float(setup.mesh_tilt_x_deg))
        cx, sx = math.cos(ax), math.sin(ax)
        y_old = t[:, :, 1].copy()
        z_old = t[:, :, 2].copy()
        t[:, :, 1] = y_old * cx - z_old * sx
        t[:, :, 2] = y_old * sx + z_old * cx

    if abs(setup.mesh_tilt_y_deg) > 1e-4:
        ay = math.radians(float(setup.mesh_tilt_y_deg))
        cy, sy = math.cos(ay), math.sin(ay)
        x_old = t[:, :, 0].copy()
        z_old = t[:, :, 2].copy()
        t[:, :, 0] = x_old * cy + z_old * sy
        t[:, :, 2] = -x_old * sy + z_old * cy

    # 3. Flip physical coin only when extracting the reverse side of a shared 2-sided coin STL
    if is_shared_two_sided_mesh and extract_side == "reverse":
        t[:, :, 2] = -t[:, :, 2]
        if flip_axis == "Y":
            t[:, :, 0] = -t[:, :, 0]
        else:
            t[:, :, 1] = -t[:, :, 1]

    # 4. Re-center XY bounding box and apply Scale -> Rotate -> Move
    pts2 = t.reshape(-1, 3)
    mins = pts2.min(axis=0)
    maxs = pts2.max(axis=0)
    center_xy = 0.5 * (mins[:2] + maxs[:2])
    t[:, :, 0] -= center_xy[0]
    t[:, :, 1] -= center_xy[1]

    span_xy = max(float(maxs[0] - mins[0]), float(maxs[1] - mins[1]), 1e-6)
    base_diam = _effective_inner_coin_diameter(grid, setup)
    scale_factor = (float(setup.scale_pct) / 100.0) * (base_diam / span_xy)

    t[:, :, 0] *= scale_factor * float(setup.aspect_ratio_x)
    t[:, :, 1] *= scale_factor

    if setup.tile_input:
        tile_w = float(maxs[0] - mins[0]) * scale_factor * float(setup.aspect_ratio_x)
        tile_h = float(maxs[1] - mins[1]) * scale_factor
        if tile_w <= 1e-4 or tile_h <= 1e-4:
            return np.zeros(grid.shape, dtype=np.float32)

        ny_g, nx_g = grid.shape
        max_tile_side = max(nx_g, ny_g, 64)
        eff_dx = min(float(grid.dx), 0.5 * min(tile_w, tile_h))
        eff_dx = max(eff_dx, max(tile_w, tile_h) / float(max_tile_side), 1e-6)
        tile_nx = max(2, int(math.floor(tile_w / eff_dx)) + 1)
        tile_ny = max(2, int(math.floor(tile_h / eff_dx)) + 1)
        x0 = -0.5 * (tile_nx - 1) * eff_dx
        y0 = -0.5 * (tile_ny - 1) * eff_dx

        z_min = float(t[:, :, 2].min())
        sentinel = z_min - 100.0
        raw_tile = _rasterize_triangles_max_z(
            t,
            x0,
            y0,
            eff_dx,
            tile_nx,
            tile_ny,
            sentinel,
        )
        valid = raw_tile > (sentinel + 10.0)
        if not np.any(valid):
            return np.zeros(grid.shape, dtype=np.float32)

        vmin = float(raw_tile[valid].min())
        vmax = float(raw_tile[valid].max())
        floor_pct = float(setup.z_floor_pct)
        if is_shared_two_sided_mesh and floor_pct < 1.0:
            floor_pct = 50.0
        z_floor_val = vmin + (floor_pct / 100.0) * (vmax - vmin)
        span_z = max(vmax - z_floor_val, 1e-6)
        norm_tile = np.clip((raw_tile - z_floor_val) / span_z, 0.0, 1.0).astype(np.float32)
        norm_tile[~valid] = 0.0
        return _sample_norm_tile_to_grid(norm_tile, tile_w, tile_h, grid, setup)

    if abs(setup.rotate_deg) > 1e-4:
        ang = math.radians(float(setup.rotate_deg))
        ca, sa = math.cos(ang), math.sin(ang)
        x_old = t[:, :, 0].copy()
        y_old = t[:, :, 1].copy()
        t[:, :, 0] = x_old * ca - y_old * sa
        t[:, :, 1] = x_old * sa + y_old * ca

    if abs(setup.offset_x) > 1e-5 or abs(setup.offset_y) > 1e-5:
        t[:, :, 0] += np.float32(setup.offset_x)
        t[:, :, 1] += np.float32(setup.offset_y)

    # 5. Rasterize top (+Z) surface onto coin grid
    z_min = float(t[:, :, 2].min())
    sentinel = z_min - 100.0
    ny, nx = grid.shape
    raw_z = _rasterize_triangles_max_z(
        t,
        float(grid.xs[0]),
        float(grid.ys[0]),
        float(grid.dx),
        nx,
        ny,
        sentinel,
    )
    valid = raw_z > (sentinel + 10.0)
    if not np.any(valid):
        return np.zeros(grid.shape, dtype=np.float32)

    vmin = float(raw_z[valid].min())
    vmax = float(raw_z[valid].max())

    # Apply Z floor clipping % (default 0% keeps full single-sided STL height; 50% clips at midplane)
    floor_pct = float(setup.z_floor_pct)
    if is_shared_two_sided_mesh and floor_pct < 1.0:
        floor_pct = 50.0
    z_floor_val = vmin + (floor_pct / 100.0) * (vmax - vmin)

    span_z = max(vmax - z_floor_val, 1e-6)
    norm = np.clip((raw_z - z_floor_val) / span_z, 0.0, 1.0).astype(np.float32)
    norm[~valid] = 0.0
    norm[~grid.cut_mask] = 0.0
    return norm


def decode_image_to_float_array(data: bytes) -> np.ndarray:
    """Decode an 8-bit or 16-bit grayscale/color image into a normalized [0, 1] 2D float32 array."""
    img = Image.open(io.BytesIO(data))
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.array(img, dtype=np.float32)
    elif img.mode == "RGBA":
        rgba = np.array(img, dtype=np.float32)
        alpha = rgba[:, :, 3] / 255.0
        lum = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
        arr = lum * alpha
    else:
        arr = np.array(img.convert("L"), dtype=np.float32)

    arr = np.flipud(arr)
    amin = float(arr.min())
    amax = float(arr.max())
    if amax > amin:
        arr = (arr - amin) / (amax - amin)
    else:
        arr = np.zeros_like(arr, dtype=np.float32)
    return arr.astype(np.float32)


def _sample_norm_tile_to_grid(
    tile: np.ndarray,
    span_w: float,
    span_h: float,
    grid: CoinGrid,
    setup: SideReliefSetup,
) -> np.ndarray:
    """
    Sample a normalized [0, 1] 2D tile of physical size `(span_w, span_h)` mm onto `grid`,
    applying `rotate_deg`, `offset_x`, `offset_y`, and optional periodic/mirrored tiling.
    """
    ih, iw = tile.shape
    if ih == 0 or iw == 0 or span_w <= 1e-5 or span_h <= 1e-5:
        return np.zeros(grid.shape, dtype=np.float32)

    xx, yy = np.meshgrid(grid.xs, grid.ys)
    # Inverse transform from coin (xx, yy) back into local tile coordinates
    dx = xx - np.float32(setup.offset_x)
    dy = yy - np.float32(setup.offset_y)
    if abs(setup.rotate_deg) > 1e-4:
        ang = math.radians(-float(setup.rotate_deg))
        ca, sa = np.float32(math.cos(ang)), np.float32(math.sin(ang))
        lx = dx * ca - dy * sa
        ly = dx * sa + dy * ca
    else:
        lx, ly = dx, dy

    u_norm = (lx / np.float32(max(span_w, 1e-5))) + np.float32(0.5)
    v_norm = (ly / np.float32(max(span_h, 1e-5))) + np.float32(0.5)

    if setup.tile_input:
        if setup.tile_mirror:
            iu = np.floor(u_norm).astype(np.int64)
            fu = u_norm - iu
            u_norm = np.where((iu & 1) != 0, 1.0 - fu, fu)
            iv = np.floor(v_norm).astype(np.int64)
            fv = v_norm - iv
            v_norm = np.where((iv & 1) != 0, 1.0 - fv, fv)
        else:
            u_norm = u_norm - np.floor(u_norm)
            v_norm = v_norm - np.floor(v_norm)

    uu = u_norm * (iw - 1)
    vv = v_norm * (ih - 1)

    u0 = np.floor(uu).astype(np.int32)
    v0 = np.floor(vv).astype(np.int32)
    u0_c = np.clip(u0, 0, iw - 1)
    v0_c = np.clip(v0, 0, ih - 1)
    u1_c = np.clip(u0 + 1, 0, iw - 1)
    v1_c = np.clip(v0 + 1, 0, ih - 1)

    du = np.clip(uu - u0, 0.0, 1.0)
    dv = np.clip(vv - v0, 0.0, 1.0)

    interp = (
        (1.0 - dv) * ((1.0 - du) * tile[v0_c, u0_c] + du * tile[v0_c, u1_c])
        + dv * ((1.0 - du) * tile[v1_c, u0_c] + du * tile[v1_c, u1_c])
    ).astype(np.float32)

    if setup.tile_input:
        interp[~grid.cut_mask] = 0.0
    else:
        outside = (uu < 0) | (uu > iw - 1) | (vv < 0) | (vv > ih - 1) | (~grid.cut_mask)
        interp[outside] = 0.0
    return np.clip(interp, 0.0, 1.0)


def sample_image_relief_transformed(
    img_norm: np.ndarray,
    grid: CoinGrid,
    setup: Optional[SideReliefSetup] = None,
) -> np.ndarray:
    """
    Sample a normalized [0, 1] image array onto `grid`, preserving image aspect ratio
    and applying `scale_pct`, `aspect_ratio_x`, `rotate_deg`, `offset_x`, `offset_y`,
    optional `tile_input` / `tile_mirror`, and `z_floor_pct` cutoff/rescaling.
    """
    if setup is None:
        setup = SideReliefSetup()

    ih, iw = img_norm.shape
    max_dim = max(iw, ih, 1)
    base_diam = _effective_inner_coin_diameter(grid, setup)
    scale = max((float(setup.scale_pct) / 100.0), 1e-4)
    span_w = base_diam * scale * (iw / max_dim) * float(setup.aspect_ratio_x)
    span_h = base_diam * scale * (ih / max_dim)
    out = _sample_norm_tile_to_grid(img_norm, span_w, span_h, grid, setup)
    floor_pct = float(setup.z_floor_pct)
    if floor_pct > 1e-6:
        f = min(max(floor_pct / 100.0, 0.0), 0.99)
        out = np.clip((out - np.float32(f)) / np.float32(max(1.0 - f, 1e-6)), 0.0, 1.0).astype(np.float32)
    return out


def image_bytes_to_normalized_relief(
    data: bytes,
    grid: CoinGrid,
    setup: Optional[SideReliefSetup] = None,
) -> np.ndarray:
    arr = decode_image_to_float_array(data)
    return sample_image_relief_transformed(arr, grid, setup=setup)


def function_relief_result(
    grid: CoinGrid,
    setup: SideReliefSetup,
    base_z: Optional[np.ndarray] = None,
    relief_depth_mm: float = 0.0,
):
    """
    Evaluate a function-based relief (`source_type == "function"`) directly at `grid` nodes
    (no intermediate image), returning a `FunctionReliefResult` with the [0, 1] relief and range info.
    Placement matches image heightmaps: the [-1, 1]² design cell spans `scale_pct` of the inner coin diameter.
    """
    from .function_relief import function_relief_on_grid

    base_diam = _effective_inner_coin_diameter(grid, setup)
    return function_relief_on_grid(
        grid.xs,
        grid.ys,
        grid.cut_mask,
        base_diam,
        setup,
        base_z=base_z,
        relief_depth_mm=float(relief_depth_mm),
    )


def function_to_normalized_relief(grid: CoinGrid, setup: SideReliefSetup) -> np.ndarray:
    return function_relief_result(grid, setup).norm


@numba.njit(parallel=True, cache=True)
def _generate_procedural_coin_numba(
    xs: np.ndarray,
    ys: np.ndarray,
    cut_mask: np.ndarray,
    r_cut: float,
    is_obverse: bool,
    flip_x: bool,
    offset_x: float,
    offset_y: float,
    do_rot: bool,
    ca: float,
    sa: float,
    inv_sc_x: float,
    inv_sc_y: float,
) -> np.ndarray:
    ny = ys.shape[0]
    nx = xs.shape[0]
    out = np.zeros((ny, nx), dtype=np.float32)
    inv_rcut = 1.0 / r_cut
    pi = math.pi
    third_pi = pi / 3.0
    sixth_pi = pi / 6.0
    half_pi = 0.5 * pi

    for i in numba.prange(ny):
        y_raw = float(ys[i]) - offset_y
        for j in range(nx):
            if not cut_mask[i, j]:
                continue
            x_raw = float(xs[j]) - offset_x
            if do_rot:
                rx = x_raw * ca - y_raw * sa
                ry = x_raw * sa + y_raw * ca
            else:
                rx = x_raw
                ry = y_raw

            xx = rx * inv_sc_x
            yy = ry * inv_sc_y
            if not is_obverse:
                if flip_x:
                    xx = -xx
                else:
                    yy = -yy

            rn = math.hypot(xx, yy) * inv_rcut
            if rn > 1.0:
                continue

            theta = math.atan2(yy, xx)
            if is_obverse:
                f_r = min(max(rn / 0.88, 0.0), 1.0)
                h = 0.08 * f_r * f_r

                star_mod = 0.34 + 0.14 * math.cos(8.0 * theta) + 0.04 * math.cos(16.0 * theta)
                if star_mod < 0.05:
                    star_mod = 0.05
                star_height = min(max(1.0 - rn / star_mod, 0.0), 1.0)
                v_star = 0.20 + 0.72 * (star_height ** 0.75)
                if v_star > h:
                    h = v_star

                b_arg = 1.0 - (rn / 0.21) ** 2
                boss = min(max(b_arg, 0.0), 1.0)
                v_boss = 0.32 + 0.64 * math.sqrt(boss)
                if v_boss > h:
                    h = v_boss

                g_arg = (rn - 0.155) / 0.012
                h -= 0.38 * math.exp(-(g_arg * g_arg))

                rb_arg = (rn - 0.68) / 0.055
                ring_band = math.exp(-(rb_arg * rb_arg))
                c24 = math.cos(24.0 * theta)
                letter_blocks = (c24 ** 0.4) if c24 > 0.0 else 0.0
                sc_arg = (rn - 0.68) / 0.014
                s48 = math.sin(48.0 * theta)
                serif_cut = 1.0 - 0.45 * math.exp(-(sc_arg * sc_arg)) * (s48 * s48)
                v_ring = 0.10 + 0.52 * ring_band * letter_blocks * serif_cut
                if v_ring > h:
                    h = v_ring

                db_arg = 1.0 - ((rn - 0.855) / 0.032) ** 2
                if db_arg > 0.0:
                    dent_band = 1.0 if db_arg > 1.0 else db_arg
                    c60 = math.cos(60.0 * theta)
                    denticles = math.sqrt(c60) if c60 > 0.0 else 0.0
                    v_dent = 0.12 + 0.48 * dent_band * denticles
                    if v_dent > h:
                        h = v_dent

                gm_arg = 1.0 - ((rn - 0.53) / 0.065) ** 2
                guilloche_mask = min(max(gm_arg, 0.0), 1.0)
                guilloche = 0.5 + 0.5 * math.sin(36.0 * theta + 18.0 * math.sin(6.0 * rn * pi))
                v_guil = 0.06 + 0.22 * guilloche_mask * guilloche
                if v_guil > h:
                    h = v_guil
            else:
                f_r = min(max(rn / 0.88, 0.0), 1.0)
                h = 0.07 * f_r * f_r

                rays = 0.5 + 0.5 * math.cos(32.0 * theta)
                ray_env = min(max(1.0 - abs(rn - 0.50) / 0.34, 0.0), 1.0)
                v_ray = 0.08 + 0.24 * rays * ray_env
                if v_ray > h:
                    h = v_ray

                th_mod = theta - third_pi * math.floor(theta / third_pi)
                hex_r = rn / (0.30 / math.cos(th_mod - sixth_pi))
                hex_plate = min(max((1.0 - hex_r) * 8.0, 0.0), 1.0)
                dome = min(max(1.0 - (rn / 0.30) ** 2, 0.0), 1.0) * 0.25
                crest = (0.58 + dome) * hex_plate
                cross_x = math.exp(-((xx / 0.22) ** 2)) if abs(yy) < 0.18 * r_cut else 0.0
                cross_y = math.exp(-((yy / 0.22) ** 2)) if abs(xx) < 0.18 * r_cut else 0.0
                c_max = cross_x if cross_x >= cross_y else cross_y
                crest -= 0.32 * c_max * hex_plate
                if crest > h:
                    h = crest

                wo_arg = (theta - half_pi) / 0.32
                wreath_open = 1.0 - math.exp(-(wo_arg * wo_arg))
                wb_arg = (rn - 0.72) / 0.05
                wreath_band = math.exp(-(wb_arg * wb_arg)) * wreath_open
                leaves = 0.55 + 0.45 * math.sin(28.0 * theta + 8.0 * wb_arg)
                v_wreath = 0.12 + 0.50 * wreath_band * leaves
                if v_wreath > h:
                    h = v_wreath

            if h < 0.0:
                h = 0.0
            elif h > 1.0:
                h = 1.0
            out[i, j] = np.float32(h)

    return out


def generate_procedural_coin_relief(
    grid: CoinGrid,
    side: Literal["obverse", "reverse"] = "obverse",
    flip_axis: Literal["X", "Y"] = "Y",
    setup: Optional[SideReliefSetup] = None,
) -> np.ndarray:
    """
    Generate a rich, realistic test coin normalized relief in [0, 1],
    supporting interactive move, scale, and rotation transforms.
    """
    offset_x = 0.0
    offset_y = 0.0
    do_rot = False
    ca = 1.0
    sa = 0.0
    inv_sc_x = 1.0
    inv_sc_y = 1.0

    if setup is not None:
        offset_x = float(setup.offset_x)
        offset_y = float(setup.offset_y)
        if abs(setup.rotate_deg) > 1e-4:
            do_rot = True
            ang = math.radians(-float(setup.rotate_deg))
            ca, sa = math.cos(ang), math.sin(ang)
        sc = max(float(setup.scale_pct) / 90.0, 0.05)
        inv_sc_x = 1.0 / (sc * float(setup.aspect_ratio_x))
        inv_sc_y = 1.0 / sc

    return _generate_procedural_coin_numba(
        grid.xs,
        grid.ys,
        grid.cut_mask,
        float(grid.cut_radius),
        side == "obverse",
        flip_axis == "Y",
        offset_x,
        offset_y,
        do_rot,
        ca,
        sa,
        inv_sc_x,
        inv_sc_y,
    )


def _apply_rim_only_overlays_z(
    z_surf: np.ndarray,
    grid: CoinGrid,
    setup: SideReliefSetup,
    overlay_images: Optional[Dict[str, np.ndarray]],
    z_rim_top: float,
) -> np.ndarray:
    """
    Composite any enabled `mask_mode == "rim_only"` overlay layers onto `z_surf`
    AFTER the raised coin rim has been constructed, strictly masked to the rim
    annulus (`r >= r_inner && r <= r_blank`). Supports both `subtract` (deboss)
    and `add` (emboss), as well as `max` and `multiply`.
    """
    if not (setup.add_coin_rim and float(setup.rim_width) > 0.0):
        return z_surf
    rim_layers = [
        l for l in setup.effective_overlay_layers()
        if l.mask_mode == "rim_only" and l.blend != "anisotropic"
    ]
    if not rim_layers:
        return z_surf

    from . import function_relief as fn_relief

    r_inner = max(0.0, float(grid.cut_radius) - float(setup.rim_width))
    rim_annulus = grid.cut_mask & (grid.radius_map >= r_inner) & (grid.radius_map <= float(grid.blank_radius))
    if not np.any(rim_annulus):
        return z_surf

    out = z_surf.astype(np.float32, copy=True)
    for layer in rim_layers:
        proxy = fn_relief.overlay_layer_proxy_setup(setup, layer)
        is_signed = False
        if layer.source_type in ("image", "text"):
            img = overlay_images.get(layer.id) if overlay_images is not None else None
            if img is None:
                continue
            img_arr = np.asarray(img, dtype=np.float32)
            if layer.image_invert:
                img_arr = np.clip(np.float32(1.0) - img_arr, np.float32(0.0), np.float32(1.0))
            ov = sample_image_relief_transformed(img_arr, grid, setup=proxy)
        else:
            res = fn_relief.function_relief_on_grid(
                grid.xs,
                grid.ys,
                grid.cut_mask,
                2.0 * float(grid.cut_radius),
                proxy,
                relief_depth_mm=float(setup.relief_depth),
            )
            if res.errors or res.needs_client_raster:
                continue
            ov = res.norm
            is_signed = res.range_info.mode == "signed"

        depth = np.float32(max(0.0, float(layer.depth_mm)))
        if depth <= 1e-7:
            continue
        blend = layer.blend
        if blend == "subtract":
            out = np.where(rim_annulus, out - ov * depth, out)
        elif blend == "add":
            delta = (np.float32(2.0) * ov - np.float32(1.0)) * depth if is_signed else ov * depth
            out = np.where(rim_annulus, out + delta, out)
        elif blend == "max":
            out = np.where(rim_annulus, np.maximum(out, np.float32(z_rim_top) + ov * depth), out)
        elif blend == "multiply":
            out = np.where(rim_annulus, out - (np.float32(1.0) - ov) * depth, out)

    return out.astype(np.float32, copy=False)


def build_target_surface_z(
    norm_relief: np.ndarray,
    grid: CoinGrid,
    setup: SideReliefSetup,
    overlay_images: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Convert a [0, 1] normalized relief into physical Z coordinates (mm)
    where Z = 0.0 is top of circular coin blank, and cutting depths are Z <= 0.0.
    When `setup.surface_mode == "anisotropic"`:
    - If `add_coin_rim` is True, `rim_width > 0`, and `top_offset > 0`:
      creates a proud rim (`r >= r_inner`) at `-face_depth` and recesses the
      inner flat field (`r < r_inner`) to `-(face_depth + top_offset)`.
    - Otherwise returns a flush flat surface at `-face_depth`.
    Callers retain `norm_relief` as the raw [0, 1] anisotropic scalar field.
    """
    z_rim_top = -float(setup.face_depth)
    z_relief_top = -(float(setup.face_depth) + float(setup.top_offset))

    if getattr(setup, "surface_mode", "relief") == "anisotropic":
        z_surf = np.full(grid.shape, np.float32(z_rim_top), dtype=np.float32)
        if setup.add_coin_rim and float(setup.rim_width) > 0.0 and float(setup.top_offset) > 0.0:
            r_inner = max(0.0, float(grid.cut_radius) - float(setup.rim_width))
            inner_mask = grid.cut_mask & (grid.radius_map < r_inner)
            z_surf = np.where(inner_mask, np.float32(z_relief_top), z_surf)
        z_surf = _apply_rim_only_overlays_z(z_surf, grid, setup, overlay_images, z_rim_top)
        z_surf = np.where(grid.cut_mask, z_surf, np.float32(0.0)).astype(np.float32)
        return z_surf

    rel = norm_relief.copy()
    if setup.invert_z and not setup.has_active_overlays():
        rel = 1.0 - rel

    if setup.smoothing_sigma > 0.05:
        rel = gaussian_filter(rel, sigma=float(setup.smoothing_sigma))

    z_bottom = z_relief_top - float(setup.relief_depth)
    z_surf = z_bottom + rel * (z_relief_top - z_bottom)

    r_cut = grid.cut_radius
    rim_top_eff = z_rim_top
    if setup.add_coin_rim and setup.rim_width > 0.0:
        r_inner = max(0.0, r_cut - float(setup.rim_width))
        if abs(float(setup.rim_height_ratio) - 1.0) <= 1e-6:
            rim_top_eff = z_rim_top
        else:
            rim_top_eff = z_bottom + float(setup.rim_height_ratio) * (z_rim_top - z_bottom)
        rim_mask = grid.cut_mask & (grid.radius_map >= r_inner)
        z_surf = np.where(rim_mask, np.maximum(z_surf, np.float32(rim_top_eff)), z_surf)

    z_surf = _apply_rim_only_overlays_z(z_surf, grid, setup, overlay_images, rim_top_eff)
    z_surf = np.where(grid.cut_mask, z_surf, 0.0).astype(np.float32)
    return z_surf
