from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .models import AutoLevelConfig, AutoLevelMode, BlankSetup, ProbePointMeasurement, SideReliefSetup
from .toolpath import ToolpathMove


PRB_REGEX = re.compile(
    r"\[?\s*PRB\s*:\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)(?:\s*:\s*(\d+))?\s*\]?",
    re.IGNORECASE,
)


@dataclass
class InscribedG32Result:
    gcode_command: str
    x0: float
    y0: float
    width_a: float
    length_b: float
    grid_points_x: int
    grid_points_y: int
    clearance_h: float
    safe_radius: float
    probe_points_xy: List[Tuple[float, float]]
    coverage_area_pct: float  # % of circular coin area inside the inscribed G32 square


def compute_inscribed_g32(blank_diameter: float, cfg: AutoLevelConfig) -> InscribedG32Result:
    """
    Compute the largest safe axis-aligned square inside a circular blank of `blank_diameter`
    (minus `cfg.edge_margin`) for Makera's native `G32` firmware auto-leveling command.
    Every corner is guaranteed to stay on the circular blank at radius `R_blank - edge_margin`.
    """
    r_blank = 0.5 * float(blank_diameter)
    r_safe = max(1.0, r_blank - float(cfg.edge_margin))
    # Corner of square (-s, -s) .. (+s, +s) has radius sqrt(2)*s = r_safe -> s = r_safe / sqrt(2)
    half_side = r_safe / math.sqrt(2.0)
    span = 2.0 * half_side
    n = max(2, int(cfg.g32_grid_points))
    h = float(cfg.probe_clearance_z)

    xs = np.linspace(-half_side, half_side, n)
    ys = np.linspace(-half_side, half_side, n)
    pts: List[Tuple[float, float]] = []
    for j_idx, yv in enumerate(ys):
        row_xs = xs if (j_idx % 2 == 0) else xs[::-1]
        for xv in row_xs:
            pts.append((round(float(xv), 4), round(float(yv), 4)))

    cmd = f"G32 R1 X{-half_side:.3f} Y{-half_side:.3f} A{span:.3f} B{span:.3f} H{h:.2f} I{n} J{n}"
    circle_area = math.pi * (r_blank ** 2)
    square_area = span * span
    cov_pct = round(100.0 * square_area / max(circle_area, 1e-6), 1)

    return InscribedG32Result(
        gcode_command=cmd,
        x0=round(-half_side, 4),
        y0=round(-half_side, 4),
        width_a=round(span, 4),
        length_b=round(span, 4),
        grid_points_x=n,
        grid_points_y=n,
        clearance_h=h,
        safe_radius=round(r_safe, 4),
        probe_points_xy=pts,
        coverage_area_pct=cov_pct,
    )


def compute_z_probe_xy(
    blank: BlankSetup,
    side_setup: Optional[SideReliefSetup],
    cfg: AutoLevelConfig,
) -> Tuple[float, float]:
    """
    Resolve the target XY coordinates (mm, relative to coin center X0 Y0) for standalone
    Z=0 height origin probing:
    - `"center"`: `(0.0, 0.0)`
    - `"rim"`: mid-radius of the coin rim along `+X` (`y = 0.0`), clamped inside `r_blank - 0.4`
    - `"custom"`: `(z_probe_x, z_probe_y)` clamped radially inside `r_blank - 0.3`
    """
    r_blank = 0.5 * float(blank.diameter)
    loc = cfg.z_probe_location

    if loc == "center":
        return (0.0, 0.0)

    if loc == "rim":
        r_cut = max(0.5, r_blank - float(blank.rim_margin))
        if side_setup is not None and side_setup.add_coin_rim and float(side_setup.rim_width) > 0.1:
            r_rim_mid = max(0.0, r_cut - 0.5 * min(float(side_setup.rim_width), r_cut))
        else:
            r_rim_mid = max(0.0, r_blank - max(float(cfg.edge_margin), 0.8))
        r_rim_mid = min(r_rim_mid, max(0.0, r_blank - 0.4))
        return (round(float(r_rim_mid), 4), 0.0)

    px = float(cfg.z_probe_x)
    py = float(cfg.z_probe_y)
    r_max = max(0.0, r_blank - 0.3)
    rad = math.hypot(px, py)
    if rad > r_max and rad > 1e-9:
        scale = r_max / rad
        px *= scale
        py *= scale
    return (round(px, 4), round(py, 4))


def build_z_probe_gcode_lines(
    blank: BlankSetup,
    side_setup: Optional[SideReliefSetup],
    cfg: AutoLevelConfig,
) -> Tuple[List[str], str]:
    """
    Build a two-stage Makera Z1 / Smoothieware `Z = 0` work-origin probing routine (`G38.2` + `G10 L20 P1 Z...`).
    When `cfg.mode == AutoLevelMode.INSCRIBED_G32`, the post-probe detach `M0` prompt is deferred until
    after `G32` completes so the user does not have to detach and re-attach the probe lead in between.
    """
    px, py = compute_z_probe_xy(blank, side_setup, cfg)
    loc_label = {"center": "Center", "rim": "Rim", "custom": "Custom"}.get(
        cfg.z_probe_location, str(cfg.z_probe_location)
    )
    offset = float(cfg.z_probe_offset)
    fast_f = float(cfg.z_probe_fast_feed)
    slow_f = float(cfg.z_probe_slow_feed)
    max_depth = float(cfg.probe_max_depth)
    retract_z = max(float(blank.safe_z), float(cfg.probe_clearance_z) + offset)

    summary = f"Z-Zero Probe @ X{px:.2f} Y{py:.2f} ({loc_label}, offset {offset:.2f}mm)"

    lines: List[str] = [
        f"; Z-Origin Probe: {loc_label} target X={px:.4f} Y={py:.4f}, puck/plate offset={offset:.4f}mm",
        "; Ensure spindle is OFF before Z=0 probing",
        "M5",
        "; Clear any active bed-leveling mesh before Z=0 origin touch",
        "M370",
        f"G0 X{px:.4f} Y{py:.4f}",
    ]
    if cfg.z_probe_pause_prompt:
        lines.append(f"; Attach Z-probe lead/puck at X{px:.2f} Y{py:.2f}, then press Resume")
        lines.append("M0")

    lines.extend(
        [
            "; Stage 1: fast Z-probe search touch",
            f"G38.2 Z{max_depth:.3f} F{fast_f:.1f}",
            "; Incremental mode for 1.0mm retract & slow precision touch",
            "G91",
            "G0 Z1.000",
            "; Stage 2: slow latch touch for Z repeatability",
            f"G38.2 Z-2.000 F{slow_f:.1f}",
            "; Restore absolute positioning",
            "G90",
            f"; Set G54 Z=0 accounting for {offset:.4f}mm probe thickness",
            f"G10 L20 P1 Z{offset:.4f}",
            f"G0 Z{retract_z:.3f}",
        ]
    )

    if cfg.z_probe_pause_prompt:
        if cfg.mode != AutoLevelMode.INSCRIBED_G32:
            lines.append("; Detach Z-probe clip/puck before spindle start!")
            lines.append("M0")
        else:
            lines.append("; Keep Z-probe attached for upcoming Inscribed-Square G32 grid probe")

    return lines, summary


def generate_circular_probe_xy(blank_diameter: float, cfg: AutoLevelConfig) -> List[Tuple[float, float]]:
    """
    Generate polar/concentric circular probe coordinates strictly inside `R_blank - edge_margin`.
    Point 0 is ALWAYS `(0.0, 0.0)` so that both Machine-Coordinate (`[PRB:...]`) and
    Work-Coordinate logs self-reference cleanly against coin center `(0, 0, Z=0)`.
    """
    r_blank = 0.5 * float(blank_diameter)
    r_safe = max(1.0, r_blank - float(cfg.edge_margin))
    rings = max(1, int(cfg.probe_rings))
    outer_n = max(4, int(cfg.outer_ring_points))

    pts: List[Tuple[float, float]] = [(0.0, 0.0)]
    for m in range(1, rings + 1):
        rm = r_safe * (m / rings)
        n_ring = max(6 if m > 1 else min(6, outer_n), int(round(outer_n * (m / rings))))
        angles = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)
        if m % 2 == 0:
            angles = angles[::-1]
        for th in angles:
            pts.append((round(float(rm * math.cos(th)), 4), round(float(rm * math.sin(th)), 4)))
    return pts


def generate_circular_probe_gcode(blank_diameter: float, cfg: AutoLevelConfig, side_label: str = "obverse") -> str:
    """
    Generate a standalone Makera Z1 / Smoothieware G-code routine that probes concentric
    circular points on a round coin blank using `G38.2`.
    """
    pts = generate_circular_probe_xy(blank_diameter, cfg)
    zc = float(cfg.probe_clearance_z)
    z_min = float(cfg.probe_max_depth)
    feed = float(cfg.probe_feed)

    lines = [
        f"; CoinCAM Circular Stock Auto-Leveling Probe Routine - {side_label.upper()}",
        f"; Blank Diameter: {blank_diameter:.2f}mm | Safe Probe Radius: {0.5 * blank_diameter - cfg.edge_margin:.2f}mm",
        f"; Total Circular Probe Points: {len(pts)} | Point #1 is Center X0 Y0",
        "; Instructions: Zero X0 Y0 at coin blank center and approximate Z0 at top surface.",
        "; Attach Z-Probe / 3D Probe, run this file, then copy console [PRB:...] log into CoinCAM.",
        "G90 G21",
        "M5",
        "M370",
        f"G0 Z{zc:.3f}",
        "",
    ]

    for idx, (px, py) in enumerate(pts):
        lines.append(f"; --- Probe Point {idx + 1}/{len(pts)}: X={px:.3f} Y={py:.3f} ---")
        lines.append(f"G0 X{px:.4f} Y{py:.4f}")
        lines.append(f"G38.2 Z{z_min:.3f} F{feed:.1f}")
        lines.append(f"G0 Z{zc:.3f}")

    lines.extend(
        [
            "",
            f"G0 Z{max(zc + 5.0, 10.0):.3f}",
            "G0 X0.0000 Y0.0000",
            "M02",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_probe_log_text(
    log_text: str,
    expected_xy: Optional[List[Tuple[float, float]]] = None,
) -> List[ProbePointMeasurement]:
    """
    Parse Makera / Smoothieware `[PRB:x,y,z:1]` console responses OR simple CSV `x, y, z` lines.
    Automatically normalizes Machine Coordinates (MPos) using Point #0 = (0, 0, z0) so
    `G54` offsets are cancelled out cleanly and center Z deviation is 0.000 mm!
    """
    prb_matches = list(PRB_REGEX.finditer(log_text))
    if prb_matches:
        raw_pts: List[Tuple[float, float, float]] = []
        for m in prb_matches:
            rx, ry, rz = float(m.group(1)), float(m.group(2)), float(m.group(3))
            status = m.group(4)
            if status is not None and int(status) == 0:
                continue
            raw_pts.append((rx, ry, rz))

        if not raw_pts:
            raise ValueError("Found [PRB:...] entries, but none reported a successful trigger (:1).")

        # Reference against Point 0 (probed at work X=0, Y=0) to remove MPos offset!
        mx0, my0, mz0 = raw_pts[0]
        measurements: List[ProbePointMeasurement] = []
        for idx, (mx, my, mz) in enumerate(raw_pts):
            wx = mx - mx0
            wy = my - my0
            dz = mz - mz0
            # If expected_xy matches within 0.5mm, snap XY to clean commanded XY
            if expected_xy and idx < len(expected_xy):
                ex, ey = expected_xy[idx]
                if math.hypot(wx - ex, wy - ey) < 0.75:
                    wx, wy = ex, ey
            measurements.append(ProbePointMeasurement(x=round(wx, 4), y=round(wy, 4), z=round(dz, 5)))
        return measurements

    # Fallback: parse CSV / whitespace `x, y, z` or single Z-per-line list (matched to expected_xy)
    parsed_xyz: List[Tuple[float, float, float]] = []
    single_zs: List[float] = []
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";") or line.startswith("(") or line.lower().startswith("x"):
            continue
        parts = [p.strip() for p in re.split(r"[,\s;]+", line) if p.strip()]
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            continue
        if len(nums) >= 3:
            parsed_xyz.append((nums[0], nums[1], nums[2]))
        elif len(nums) == 1:
            single_zs.append(nums[0])

    if parsed_xyz:
        z_ref = parsed_xyz[0][2]
        # Check if first point is at (0,0) or if we should subtract z_ref
        return [
            ProbePointMeasurement(x=round(px, 4), y=round(py, 4), z=round(pz - z_ref, 5))
            for (px, py, pz) in parsed_xyz
        ]

    if single_zs and expected_xy and len(single_zs) <= len(expected_xy):
        z0 = single_zs[0]
        return [
            ProbePointMeasurement(
                x=expected_xy[k][0],
                y=expected_xy[k][1],
                z=round(single_zs[k] - z0, 5),
            )
            for k in range(len(single_zs))
        ]

    raise ValueError(
        "Could not parse probe measurements. Paste console output containing `[PRB:x,y,z:1]` lines or `x, y, z` rows."
    )


class ThinPlateSplineSurface:
    """
    Smooth 2D Thin-Plate Spline (TPS) surface interpolator `dz(x, y)` fitted to scattered
    circular probe points:
      dz(x, y) = a0 + a1*x + a2*y + sum_i w_i * r_i^2 * ln(r_i)
    Exact on tilted planes (tilt in vise/fixture) and smoothly models dished/domed coin blanks!
    """

    def __init__(self, measurements: List[ProbePointMeasurement], smoothing: float = 1e-5):
        valid = [m for m in measurements if m.z is not None]
        if len(valid) < 3:
            self.mode = "flat"
            self.z_const = float(valid[0].z) if valid else 0.0
            self.pts = np.zeros((0, 2), dtype=np.float64)
            self.weights = np.zeros(0, dtype=np.float64)
            self.affine = np.array([self.z_const, 0.0, 0.0], dtype=np.float64)
            return

        pts = np.array([[m.x, m.y] for m in valid], dtype=np.float64)
        zs = np.array([float(m.z) for m in valid], dtype=np.float64)

        # Deduplicate coincident XY points by averaging Z
        unique_xy, inv = np.unique(np.round(pts, 4), axis=0, return_inverse=True)
        if unique_xy.shape[0] < pts.shape[0]:
            z_acc = np.zeros(unique_xy.shape[0], dtype=np.float64)
            counts = np.zeros(unique_xy.shape[0], dtype=np.float64)
            for idx_src, idx_u in enumerate(inv):
                z_acc[idx_u] += zs[idx_src]
                counts[idx_u] += 1.0
            pts = unique_xy
            zs = z_acc / np.maximum(counts, 1.0)

        n = pts.shape[0]
        if n == 3:
            # Exact plane fit z = a0 + a1*x + a2*y
            p_mat = np.column_stack((np.ones(n), pts))
            affine, *_ = np.linalg.lstsq(p_mat, zs, rcond=None)
            self.mode = "plane"
            self.pts = pts
            self.weights = np.zeros(n, dtype=np.float64)
            self.affine = affine
            return

        diff = pts[:, None, :] - pts[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            k_mat = np.where(r2 > 1e-20, 0.5 * r2 * np.log(np.maximum(r2, 1e-20)), 0.0)
        k_mat += np.eye(n) * smoothing

        p_mat = np.column_stack((np.ones(n), pts))
        lhs = np.zeros((n + 3, n + 3), dtype=np.float64)
        lhs[:n, :n] = k_mat
        lhs[:n, n:] = p_mat
        lhs[n:, :n] = p_mat.T

        rhs = np.zeros(n + 3, dtype=np.float64)
        rhs[:n] = zs

        try:
            sol = np.linalg.solve(lhs, rhs)
            self.mode = "tps"
            self.pts = pts
            self.weights = sol[:n]
            self.affine = sol[n:]
        except np.linalg.LinAlgError:
            affine, *_ = np.linalg.lstsq(p_mat, zs, rcond=None)
            self.mode = "plane"
            self.pts = pts
            self.weights = np.zeros(n, dtype=np.float64)
            self.affine = affine

    def evaluate_xy(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        orig_shape = xs.shape
        xf = xs.ravel().astype(np.float64)
        yf = ys.ravel().astype(np.float64)
        out = self.affine[0] + self.affine[1] * xf + self.affine[2] * yf

        if self.mode == "tps" and self.pts.shape[0] > 0:
            dx = xf[:, None] - self.pts[None, :, 0]
            dy = yf[:, None] - self.pts[None, :, 1]
            r2 = dx * dx + dy * dy
            phi = np.where(r2 > 1e-20, 0.5 * r2 * np.log(np.maximum(r2, 1e-20)), 0.0)
            out = out + phi @ self.weights

        return out.reshape(orig_shape).astype(np.float32)

    def evaluate_point(self, x: float, y: float) -> float:
        val = float(self.affine[0] + self.affine[1] * x + self.affine[2] * y)
        if self.mode == "tps" and self.pts.shape[0] > 0:
            dx = x - self.pts[:, 0]
            dy = y - self.pts[:, 1]
            r2 = dx * dx + dy * dy
            phi = np.where(r2 > 1e-20, 0.5 * r2 * np.log(np.maximum(r2, 1e-20)), 0.0)
            val += float(np.dot(phi, self.weights))
        return val


def warp_toolpath_moves(
    moves: List[ToolpathMove],
    surface: ThinPlateSplineSurface,
    max_segment_length: float = 0.4,
    safe_z_threshold: float = 3.5,
) -> List[ToolpathMove]:
    """
    Apply continuous 3D Z-leveling compensation `z' = z + surface(x, y)` to a list of
    `ToolpathMove`s, subdividing any cutting or low-skim segment longer than
    `max_segment_length` so the tool faithfully tracks curved/tilted circular blanks.
    """
    if not moves or surface.mode == "flat" and abs(surface.affine[0]) < 1e-6:
        return moves

    warped: List[ToolpathMove] = []
    max_len = max(0.05, float(max_segment_length))

    for idx, mv in enumerate(moves):
        if idx == 0:
            dz = surface.evaluate_point(mv.x, mv.y)
            z_new = mv.z + dz if mv.z < safe_z_threshold else max(mv.z, mv.z + dz)
            warped.append(ToolpathMove(mv.kind, mv.x, mv.y, z_new, mv.role, mv.feed))
            continue

        prev = moves[idx - 1]
        dist_xy = math.hypot(mv.x - prev.x, mv.y - prev.y)

        if mv.kind in ("cut", "skim") and dist_xy > max_len:
            n_sub = int(math.ceil(dist_xy / max_len))
            xs = np.linspace(prev.x, mv.x, n_sub + 1, dtype=np.float32)[1:]
            ys = np.linspace(prev.y, mv.y, n_sub + 1, dtype=np.float32)[1:]
            zs_nom = np.linspace(prev.z, mv.z, n_sub + 1, dtype=np.float32)[1:]
            dzs = surface.evaluate_xy(xs, ys)
            for sx, sy, sz, sdz in zip(xs, ys, zs_nom, dzs):
                warped.append(ToolpathMove(mv.kind, float(sx), float(sy), float(sz + sdz), mv.role, mv.feed))
        else:
            dz = surface.evaluate_point(mv.x, mv.y)
            if mv.z >= safe_z_threshold and mv.kind == "rapid":
                # Keep high clearance rapids safe above highest possible surface bump
                z_new = max(mv.z, mv.z + dz)
            else:
                z_new = mv.z + dz
            warped.append(ToolpathMove(mv.kind, mv.x, mv.y, z_new, mv.role, mv.feed))

    return warped
