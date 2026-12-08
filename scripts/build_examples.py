#!/usr/bin/env python3
"""
Reproducible generator for CoinCAM's 7 Built-In Showcase Examples in `static/examples/`.

Usage:
    .\\.venv\\Scripts\\python.exe scripts/build_examples.py

Reads source snowflake heightmaps from `snow examples/` (read-only), generates
lightweight 1024x1024 PNG assets in `static/examples/assets/`, writes all 7
`project.json` files and `static/examples/manifest.json`, and validates every
project and shader against CoinCAM's models and function evaluator.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coincam import function_relief as fn_relief
from coincam.models import (
    BlankSetup,
    CoinProject,
    FunctionParam,
    OperationParams,
    OverlayLayer,
    SideReliefSetup,
    StrategyType,
)
from coincam.server import build_default_operations, build_default_tools

SNOW_DIR = REPO_ROOT / "snow examples"
EXAMPLES_DIR = REPO_ROOT / "static" / "examples"
ASSETS_DIR = EXAMPLES_DIR / "assets"

ASSET_SIZE = 1024
COIN_DIAMETER_MM = 40.0


# ---------------------------------------------------------------------------
# Asset Generators (1024x1024 lightweight PNGs)
# ---------------------------------------------------------------------------


def build_snowflake_tile_asset(out_path: Path) -> None:
    """Resize 4096x4096 RGBA snowflake tile to crisp 1024x1024 8-bit grayscale PNG."""
    src = SNOW_DIR / "snowflake-texture-4096x4096-tile-seed-1337.png"
    if not src.exists():
        if out_path.exists():
            return
        raise FileNotFoundError(f"Missing source snowflake texture: {src}")
    with Image.open(src) as im:
        if im.mode == "RGBA":
            rgba = np.asarray(im, dtype=np.float32)
            alpha = rgba[:, :, 3] / 255.0
            lum = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
            gray = np.clip(lum * alpha, 0.0, 255.0).astype(np.uint8)
            gray_im = Image.fromarray(gray, mode="L")
        else:
            gray_im = im.convert("L")
        resized = gray_im.resize((ASSET_SIZE, ASSET_SIZE), Image.Resampling.LANCZOS)
        resized.save(out_path, format="PNG", optimize=True, compress_level=9)


def build_snowflake_single_asset(out_path: Path) -> None:
    """Copy/optimize 1024x1024 16-bit snowflake heightmap preserving smooth relief depth."""
    src = SNOW_DIR / "snowflake-flake-2-seed-1095314190-heightmap16.png"
    if not src.exists():
        if out_path.exists():
            return
        raise FileNotFoundError(f"Missing source snowflake heightmap: {src}")
    with Image.open(src) as im:
        if im.size != (ASSET_SIZE, ASSET_SIZE):
            arr = np.asarray(im, dtype=np.float32)
            amin, amax = float(arr.min()), float(arr.max())
            if amax > amin:
                arr = (arr - amin) / (amax - amin) * 65535.0
            im16 = Image.fromarray(np.clip(arr, 0, 65535).astype(np.uint16), mode="I;16")
            im16 = im16.resize((ASSET_SIZE, ASSET_SIZE), Image.Resampling.LANCZOS)
            im16.save(out_path, format="PNG", optimize=True, compress_level=9)
        else:
            im.save(out_path, format="PNG", optimize=True, compress_level=9)


def build_compass_star_asset(out_path: Path) -> None:
    """Generate a crisp 1024x1024 8-point nautical compass star (2x supersampled)."""
    ss = 2
    s = ASSET_SIZE * ss
    cx = cy = s * 0.5
    R = s * 0.46  # leaves a neat margin inside coin edge

    img = Image.new("L", (s, s), 0)
    draw = ImageDraw.Draw(img)

    # Outer graduated compass ring
    r_ring_out = R * 0.90
    r_ring_in = R * 0.84
    draw.ellipse(
        [cx - r_ring_out, cy - r_ring_out, cx + r_ring_out, cy + r_ring_out],
        fill=185,
    )
    draw.ellipse(
        [cx - r_ring_in, cy - r_ring_in, cx + r_ring_in, cy + r_ring_in],
        fill=0,
    )

    # Degree tick marks around the compass ring
    for deg in range(0, 360, 5):
        rad = math.radians(deg)
        is_major = (deg % 45 == 0)
        is_mid = (deg % 15 == 0)
        r0 = r_ring_in - (R * 0.055 if is_major else (R * 0.035 if is_mid else R * 0.018))
        r1 = r_ring_in + R * 0.005
        w = int(6 * ss) if is_major else (int(3 * ss) if is_mid else int(2 * ss))
        col = 230 if is_major else (190 if is_mid else 145)
        draw.line(
            [
                (cx + r0 * math.cos(rad), cy - r0 * math.sin(rad)),
                (cx + r1 * math.cos(rad), cy - r1 * math.sin(rad)),
            ],
            fill=col,
            width=w,
        )

    # Secondary ring connecting inner star shoulders
    r_mid_out = R * 0.46
    r_mid_in = R * 0.415
    draw.ellipse(
        [cx - r_mid_out, cy - r_mid_out, cx + r_mid_out, cy + r_mid_out],
        fill=165,
    )
    draw.ellipse(
        [cx - r_mid_in, cy - r_mid_in, cx + r_mid_in, cy + r_mid_in],
        fill=0,
    )

    def draw_faceted_ray(angle_deg: float, tip_r: float, shoulder_r: float, half_span_deg: float, bright: int, mid: int) -> None:
        a = math.radians(angle_deg)
        a_l = math.radians(angle_deg + half_span_deg)
        a_r = math.radians(angle_deg - half_span_deg)
        tip = (cx + tip_r * math.cos(a), cy - tip_r * math.sin(a))
        sh_l = (cx + shoulder_r * math.cos(a_l), cy - shoulder_r * math.sin(a_l))
        sh_r = (cx + shoulder_r * math.cos(a_r), cy - shoulder_r * math.sin(a_r))
        center = (cx, cy)
        draw.polygon([center, tip, sh_l], fill=bright)
        draw.polygon([center, tip, sh_r], fill=mid)

    # 4 minor intercardinal points (NE, NW, SW, SE) drawn behind cardinal points
    for deg in (45.0, 135.0, 225.0, 315.0):
        draw_faceted_ray(deg, tip_r=R * 0.68, shoulder_r=R * 0.16, half_span_deg=22.5, bright=215, mid=125)

    # 4 major cardinal points (N, W, S, E) with high contrast facets
    for deg in (90.0, 180.0, 270.0, 0.0):
        draw_faceted_ray(deg, tip_r=R * 0.96, shoulder_r=R * 0.20, half_span_deg=22.5, bright=255, mid=155)

    # Crisp central hub medallion
    r_hub_out = R * 0.14
    r_hub_in = R * 0.085
    draw.ellipse(
        [cx - r_hub_out, cy - r_hub_out, cx + r_hub_out, cy + r_hub_out],
        fill=240,
    )
    draw.ellipse(
        [cx - r_hub_in, cy - r_hub_in, cx + r_hub_in, cy + r_hub_in],
        fill=95,
    )
    r_dot = R * 0.04
    draw.ellipse(
        [cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot],
        fill=255,
    )

    out = img.resize((ASSET_SIZE, ASSET_SIZE), Image.Resampling.LANCZOS)
    out.save(out_path, format="PNG", optimize=True, compress_level=9)


def _find_serif_font(bold: bool = True) -> Optional[str]:
    candidates = (
        [
            "C:/Windows/Fonts/georgiab.ttf",
            "C:/Windows/Fonts/timesbd.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/times.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _draw_five_point_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_outer: float, r_inner: float, fill: int = 255) -> None:
    pts: List[Tuple[float, float]] = []
    for i in range(10):
        ang = math.radians(90.0 + i * 36.0)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(ang), cy - r * math.sin(ang)))
    draw.polygon(pts, fill=fill)


def build_arc_text_asset(
    out_path: Path,
    text: str,
    arc_radius_mm: float,
    arc_start_deg: float,
    text_size_mm: float,
    flip: bool = False,
    bold: bool = True,
    letter_spacing_factor: float = 0.12,
    coin_diameter_mm: float = COIN_DIAMETER_MM,
) -> None:
    """
    Pre-render a crisp 1024x1024 grayscale PNG of curved arc text mapped 1:1 to `coin_diameter_mm`.
    Row 0 = +Y (top of coin), matching `decode_image_to_float_array`'s `flipud`.
    """
    ss = 2
    canvas_size = ASSET_SIZE * ss
    px_per_mm = canvas_size / coin_diameter_mm
    cx = cy = canvas_size * 0.5
    radius_px = arc_radius_mm * px_per_mm
    font_px = max(12, int(round(text_size_mm * px_per_mm * 1.18)))

    font_path = _find_serif_font(bold=bold)
    font = ImageFont.truetype(font_path, font_px) if font_path else ImageFont.load_default()

    # Measure each glyph advance so arc spacing is balanced and legible
    dummy = Image.new("L", (4, 4), 0)
    ddraw = ImageDraw.Draw(dummy)
    glyph_advances: List[float] = []
    for ch in text:
        if ch == "★":
            adv = font_px * 0.85
        elif ch == " ":
            adv = font_px * 0.36
        else:
            bbox = ddraw.textbbox((0, 0), ch, font=font)
            adv = max(float(bbox[2] - bbox[0]), font_px * 0.28)
        glyph_advances.append(adv + font_px * letter_spacing_factor)

    total_arc_px = sum(glyph_advances) - (font_px * letter_spacing_factor if glyph_advances else 0.0)
    total_angle_rad = total_arc_px / max(radius_px, 1.0)

    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    center_rad = math.radians(arc_start_deg)
    # Top arc (flip=False): reads left-to-right clockwise (decreasing math angle from +90 deg)
    # Bottom arc (flip=True): reads left-to-right counter-clockwise (increasing math angle from 270 deg)
    direction = 1.0 if flip else -1.0
    cursor_angle = center_rad - direction * (total_angle_rad * 0.5)

    patch_size = int(font_px * 2.4)
    if patch_size % 2 == 1:
        patch_size += 1
    half_patch = patch_size // 2

    for ch, adv in zip(text, glyph_advances):
        char_angle = cursor_angle + direction * ((adv * 0.5) / max(radius_px, 1.0))
        cursor_angle += direction * (adv / max(radius_px, 1.0))
        if ch == " ":
            continue

        patch = Image.new("L", (patch_size, patch_size), 0)
        pdraw = ImageDraw.Draw(patch)
        if ch == "★":
            _draw_five_point_star(
                pdraw,
                half_patch,
                half_patch,
                r_outer=font_px * 0.38,
                r_inner=font_px * 0.16,
                fill=255,
            )
        else:
            bbox = pdraw.textbbox((0, 0), ch, font=font)
            gw = bbox[2] - bbox[0]
            gh = bbox[3] - bbox[1]
            tx = half_patch - gw * 0.5 - bbox[0]
            ty = half_patch - gh * 0.5 - bbox[1]
            pdraw.text((tx, ty), ch, fill=255, font=font)

        # Rotate character upright tangent to the circle
        # PIL rotate(deg) rotates CCW in screen coordinates (+deg = CCW)
        if flip:
            rot_deg = math.degrees(char_angle) + 90.0
        else:
            rot_deg = math.degrees(char_angle) - 90.0
        rotated = patch.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=False)

        px = cx + radius_px * math.cos(char_angle)
        py = cy - radius_px * math.sin(char_angle)
        x0 = int(round(px - half_patch))
        y0 = int(round(py - half_patch))

        # Composite with max so adjacent bounding boxes never clip each other
        x1 = x0 + patch_size
        y1 = y0 + patch_size
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(canvas_size, x1), min(canvas_size, y1)
        if cx1 > cx0 and cy1 > cy0:
            crop_rot = rotated.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
            crop_dst = canvas.crop((cx0, cy0, cx1, cy1))
            merged = Image.fromarray(np.maximum(np.asarray(crop_dst), np.asarray(crop_rot)), mode="L")
            canvas.paste(merged, (cx0, cy0))

    # Downsample to 1024x1024 and apply a subtle 0.6px bevel blur for smooth V-bit walls
    out = canvas.resize((ASSET_SIZE, ASSET_SIZE), Image.Resampling.LANCZOS)
    out = out.filter(ImageFilter.GaussianBlur(radius=0.6))
    # Re-normalize peak to 255 so full configured depth_mm is reached
    arr = np.asarray(out, dtype=np.float32)
    peak = float(arr.max())
    if peak > 1.0:
        arr = np.clip(arr * (255.0 / peak), 0.0, 255.0).astype(np.uint8)
        out = Image.fromarray(arr, mode="L")
    out.save(out_path, format="PNG", optimize=True, compress_level=9)


# ---------------------------------------------------------------------------
# Project Builders
# ---------------------------------------------------------------------------


def _base_blank() -> BlankSetup:
    return BlankSetup(
        diameter=COIN_DIAMETER_MM,
        thickness=3.0,
        rim_margin=0.0,
        grid_resolution=0.02,
        two_sided=False,
        flip_axis="Y",
        material_preset="brass",
        safe_z=5.0,
        skim_clearance=0.6,
    )


def _default_reverse() -> SideReliefSetup:
    return SideReliefSetup(
        enabled=False,
        source_type="procedural",
        relief_depth=0.8,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=True,
        rim_width=1.3,
    )


def _make_face_op(prefix: str = "obv") -> OperationParams:
    return OperationParams(
        id=f"{prefix}_op0_face",
        name="Face Blank Top",
        enabled=True,
        tool_id="t1_flat_3175",
        strategy=StrategyType.FACE_TOP,
        stepover=1.25,
        max_stepdown=0.10,
        stock_to_leave_z=0.0,
        stock_to_leave_xy=0.0,
        rest_machining=True,
        smart_multi_depth=False,
        skip_finished_areas=False,
        rest_threshold=0.01,
        rpm=12000,
        feed_xy=300.0,
        feed_z=100.0,
    )


def _make_relief_ops(prefix: str = "obv") -> List[OperationParams]:
    # Default 4 active relief ops (Face, Rough, Spiral Finish 2.0mm Ball, Rest Micro-Engrave 0.1mm 60deg)
    return [op for op in build_default_operations(prefix) if op.strategy != StrategyType.CHAMFER_RIM]


def _make_aniso_op(
    op_id: str,
    name: str,
    region_mask: str = "all",
    field_threshold: float = 0.08,
    clearance_mm: float = 0.0,
    source: str = "side_input",
    preset: str = "sunburst",
    engrave_depth_mm: float = 0.03,
    stepover: float = 0.06,
    skip_dark_bg: bool = False,
    dark_threshold: float = 0.12,
    stitch_tol_mm: float = 0.15,
    feed_xy: float = 450.0,
) -> OperationParams:
    return OperationParams(
        id=op_id,
        name=name,
        enabled=True,
        tool_id="diamond_drag_rigid",
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=stepover,
        max_stepdown=0.05,
        stock_to_leave_z=0.0,
        stock_to_leave_xy=0.0,
        rest_machining=False,
        smart_multi_depth=False,
        skip_finished_areas=False,
        rpm=0,
        feed_xy=feed_xy,
        feed_z=150.0,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=engrave_depth_mm,
        aniso_region_mask=region_mask,  # type: ignore[arg-type]
        aniso_field_threshold=field_threshold,
        aniso_skip_dark_bg=skip_dark_bg,
        aniso_dark_threshold=dark_threshold,
        aniso_clearance_mm=clearance_mm,
        aniso_source=source,  # type: ignore[arg-type]
        aniso_preset=preset,  # type: ignore[arg-type]
        aniso_stitch_tol_mm=stitch_tol_mm,
        aniso_drape_on_relief=True,
    )


def build_all_examples() -> List[Dict[str, Any]]:
    tools = build_default_tools()
    rev_ops = build_default_operations("rev")

    specs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Snowflake Anisotropic Shimmer
    # ------------------------------------------------------------------
    ex1_obv = SideReliefSetup(
        enabled=True,
        surface_mode="anisotropic",
        source_type="heightmap",
        source_filename="snowflake_tile.png",
        aniso_mapping_mode="direct_angle",
        aniso_angle_min_deg=0.0,
        aniso_angle_max_deg=180.0,
        relief_depth=0.8,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=True,
        rim_width=1.3,
        func_overlays=[
            OverlayLayer(
                id="ov_rim_wave",
                name="Anisotropic Rim Wave",
                enabled=True,
                source_type="function",
                mode="simple",
                code="0.5 + 0.5 * sin(12.0 * theta)",
                params=[],
                blend="anisotropic",
                mask_mode="rim_only",
                depth_mm=0.03,
            )
        ],
    )
    ex1_ops = [
        _make_face_op("obv"),
        OperationParams(
            id="obv_op1_pocket",
            name="Inner Field Pocket",
            enabled=True,
            tool_id="t1_flat_3175",
            strategy=StrategyType.WATERLINE_ROUGH,
            stepover=1.25,
            max_stepdown=0.10,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=False,
            rpm=12000,
            feed_xy=300.0,
            feed_z=100.0,
        ),
        _make_aniso_op(
            op_id="obv_op2_aniso_model",
            name="Anisotropic Engrave (Snowflake)",
            region_mask="model_only",
            field_threshold=0.15,
            clearance_mm=0.0,
            source="side_input",
            engrave_depth_mm=0.03,
        ),
        _make_aniso_op(
            op_id="obv_op3_aniso_rim",
            name="Anisotropic Engrave (Rim)",
            region_mask="rim_only",
            field_threshold=0.08,
            clearance_mm=0.10,
            source="side_input",
            engrave_depth_mm=0.03,
        ),
    ]
    ex1 = CoinProject(
        name="Snowflake Anisotropic Shimmer",
        project_id="example_snowflake_aniso",
        is_template=True,
        template_description="Tiled snowflake heightmap engraved as directional anisotropic micro-grooves with a shimmering sinusoidal wave on the proud rim.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex1_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=ex1_ops,
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_snowflake_aniso",
        "folder": "Examples/Anisotropic",
        "project": ex1,
        "assets": {
            "relief": {"obverse": "assets/snowflake_tile.png"},
            "overlay_images": {},
            "aniso_images": {},
        },
    })

    # ------------------------------------------------------------------
    # 2. Two-Image Flip (Snowflake <-> Compass)
    # ------------------------------------------------------------------
    ex2_obv = SideReliefSetup(
        enabled=True,
        surface_mode="anisotropic",
        source_type="heightmap",
        source_filename="snowflake_single.png",
        aniso_mapping_mode="two_image_flip",
        aniso_flip_mode="smooth_blend",
        aniso_flip_cell_mm=0.45,
        aniso_flip_angle_a_deg=0.0,
        aniso_flip_angle_b_deg=90.0,
        aniso_flip_skip_dark=True,
        aniso_flip_dark_thresh=0.10,
        aniso_image_b_filename="compass_star.png",
        relief_depth=0.8,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=False,
        rim_width=1.3,
    )
    ex2_ops = [
        _make_face_op("obv"),
        _make_aniso_op(
            op_id="obv_op1_aniso_flip",
            name="Anisotropic Engrave (Two-Image Flip)",
            region_mask="all",
            field_threshold=0.08,
            clearance_mm=0.0,
            source="side_input",
            engrave_depth_mm=0.03,
        ),
    ]
    ex2 = CoinProject(
        name="Two-Image Flip (Snowflake ↔ Compass)",
        project_id="example_two_image_flip",
        is_template=True,
        template_description="Dual-image directional anisotropic hologram on a flush blank: reveals a snowflake crystal at 0° light azimuth and an 8-point compass star at 90°.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex2_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=ex2_ops,
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_two_image_flip",
        "folder": "Examples/Anisotropic",
        "project": ex2,
        "assets": {
            "relief": {"obverse": "assets/snowflake_single.png"},
            "overlay_images": {},
            "aniso_images": {"obverse:image_b": "assets/compass_star.png"},
        },
    })

    # ------------------------------------------------------------------
    # 3. 3D Snowflake Relief + Sunburst Field
    # ------------------------------------------------------------------
    ex3_obv = SideReliefSetup(
        enabled=True,
        surface_mode="relief",
        source_type="heightmap",
        source_filename="snowflake_single.png",
        relief_depth=0.8,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=True,
        rim_width=1.3,
    )
    ex3_ops = [
        *_make_relief_ops("obv"),
        _make_aniso_op(
            op_id="obv_op4_aniso_sunburst",
            name="Anisotropic Engrave (Sunburst Field)",
            region_mask="field_only",
            field_threshold=0.08,
            clearance_mm=0.25,
            source="preset",
            preset="sunburst",
            engrave_depth_mm=0.03,
        ),
    ]
    ex3 = CoinProject(
        name="3D Snowflake Relief + Sunburst Field",
        project_id="example_hybrid_snowflake_sunburst",
        is_template=True,
        template_description="Hybrid 3D sculpted snowflake heightmap relief surrounded by a diamond-dragged anisotropic sunburst field inside a proud brass rim.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex3_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=ex3_ops,
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_hybrid_snowflake_sunburst",
        "folder": "Examples/Relief & Shaders",
        "project": ex3,
        "assets": {
            "relief": {"obverse": "assets/snowflake_single.png"},
            "overlay_images": {},
            "aniso_images": {},
        },
    })

    # ------------------------------------------------------------------
    # 4. WGSL Guilloché & Spiral Shader Relief
    # ------------------------------------------------------------------
    guilloche_wgsl = """fn height(c: Coords) -> f32 {
    let r = clamp(c.r, 0.0, 1.0);
    let a = c.theta;
    let dome_h = P.dome * (1.0 - r * r) * (1.0 - smoothstep(0.72, 1.0, r));
    let braid1 = 0.5 + 0.5 * cos(P.rings * TAU * r + P.petals * a + P.twist * r * TAU);
    let braid2 = 0.5 + 0.5 * cos(P.rings * TAU * r - P.petals * a - P.twist * r * TAU);
    let weave = max(braid1, braid2) * 0.65 + (braid1 * braid2) * 0.35;
    let lotus = 0.5 + 0.5 * cos(P.petals * a + sin(r * PI) * 1.4);
    let envelope = smoothstep(0.02, 0.14, r) * (1.0 - smoothstep(0.86, 1.0, r));
    let cabochon = (1.0 - smoothstep(0.0, 0.16, r)) * 0.85;
    return clamp(dome_h + envelope * (0.42 * weave + 0.18 * lotus) + cabochon * 0.35, 0.0, 1.0);
}
"""
    ex4_obv = SideReliefSetup(
        enabled=True,
        surface_mode="relief",
        source_type="function",
        func_mode="wgsl",
        func_code=guilloche_wgsl,
        func_params=[
            FunctionParam(name="petals", value=12.0, min=3.0, max=32.0, step=1.0),
            FunctionParam(name="rings", value=14.0, min=2.0, max=40.0, step=1.0),
            FunctionParam(name="twist", value=3.0, min=-10.0, max=10.0, step=0.25),
            FunctionParam(name="dome", value=0.45, min=0.0, max=1.0, step=0.05),
        ],
        func_range_mode="unit",
        relief_depth=0.8,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=True,
        rim_width=1.3,
        func_overlays=[
            OverlayLayer(
                id="ov_field_ripple",
                name="Fine FBM & Ripple Field",
                enabled=True,
                source_type="function",
                mode="simple",
                code="0.5 + 0.3 * fbm(x * freq, y * freq, 4) + 0.2 * sin(24.0 * tau * r)",
                params=[FunctionParam(name="freq", value=8.0, min=2.0, max=24.0, step=0.5)],
                blend="add",
                mask_mode="field_only",
                depth_mm=0.06,
                field_threshold=0.18,
                field_feather=0.06,
            )
        ],
    )
    ex4 = CoinProject(
        name="WGSL Guilloché & Spiral Shader Relief",
        project_id="example_shader_guilloche",
        is_template=True,
        template_description="Parametric WGSL rose-engine guilloché and radial lotus dome relief with tunable petals, rings, twist, dome height, and a fine rippled field overlay.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex4_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=_make_relief_ops("obv"),
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_shader_guilloche",
        "folder": "Examples/Relief & Shaders",
        "project": ex4,
        "assets": {
            "relief": {},
            "overlay_images": {},
            "aniso_images": {},
        },
    })

    # ------------------------------------------------------------------
    # 5. Rim Legend & Field Arc Text Coin
    # ------------------------------------------------------------------
    sunburst_simple = """dome = 0.55 * (1.0 - r * r) * smoothstep(1.0, 0.82, r)
rays = (0.5 + 0.5 * cos(rays_n * theta)) * smoothstep(0.18, 0.45, r) * smoothstep(0.98, 0.80, r)
medallion = smoothstep(0.32, 0.24, r) * (0.28 + 0.14 * cos(6.0 * tau * r))
clamp(dome + 0.22 * rays + medallion, 0.0, 1.0)"""

    ex5_obv = SideReliefSetup(
        enabled=True,
        surface_mode="relief",
        source_type="function",
        func_mode="simple",
        func_code=sunburst_simple,
        func_params=[FunctionParam(name="rays_n", value=24.0, min=6.0, max=48.0, step=2.0)],
        func_range_mode="unit",
        relief_depth=0.75,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=True,
        rim_width=2.2,
        func_overlays=[
            OverlayLayer(
                id="ov_rim_top",
                name="Rim Legend (Top)",
                enabled=True,
                source_type="text",
                image_filename="rim_text_top.png",
                blend="subtract",
                depth_mm=0.12,
                mask_mode="rim_only",
                text_content="COINCAM · 2026",
                text_font="Georgia",
                text_size_mm=1.6,
                text_layout="arc",
                text_arc_radius_mm=18.9,
                text_arc_start_deg=90.0,
                text_arc_flip=False,
                text_bold=True,
            ),
            OverlayLayer(
                id="ov_rim_bot",
                name="Rim Legend (Bottom)",
                enabled=True,
                source_type="text",
                image_filename="rim_text_bottom.png",
                blend="subtract",
                depth_mm=0.12,
                mask_mode="rim_only",
                text_content="FINE BRASS · 40MM",
                text_font="Georgia",
                text_size_mm=1.5,
                text_layout="arc",
                text_arc_radius_mm=18.9,
                text_arc_start_deg=270.0,
                text_arc_flip=True,
                text_bold=True,
            ),
            OverlayLayer(
                id="ov_field_arc",
                name="Field Arc Banner",
                enabled=True,
                source_type="text",
                image_filename="field_arc_text.png",
                blend="add",
                depth_mm=0.25,
                mask_mode="all",
                text_content="★ MINT EDITION ★",
                text_font="Georgia",
                text_size_mm=2.2,
                text_layout="arc",
                text_arc_radius_mm=12.5,
                text_arc_start_deg=90.0,
                text_arc_flip=False,
                text_bold=True,
            ),
        ],
    )
    ex5_ops = [
        *_make_relief_ops("obv"),
        OperationParams(
            id="obv_op4_rim_engrave",
            name="Rim Engrave",
            enabled=True,
            tool_id="t14_vbit_010_60deg",
            strategy=StrategyType.RIM_ENGRAVE,
            stepover=0.04,
            max_stepdown=0.05,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=False,
            rpm=12000,
            feed_xy=300.0,
            feed_z=60.0,
        ),
    ]
    ex5 = CoinProject(
        name="Rim Legend & Field Arc Text Coin",
        project_id="example_rim_field_text",
        is_template=True,
        template_description="Wide-rim classic mint coin with a domed radial sunburst shader, debossed rim legends, embossed field arc text, and a dedicated Rim Engrave pass.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex5_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=ex5_ops,
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_rim_field_text",
        "folder": "Examples/Rim & Text",
        "project": ex5,
        "assets": {
            "relief": {},
            "overlay_images": {
                "obverse:ov_rim_top": "assets/rim_text_top.png",
                "obverse:ov_rim_bot": "assets/rim_text_bottom.png",
                "obverse:ov_field_arc": "assets/field_arc_text.png",
            },
            "aniso_images": {},
        },
    })

    # ------------------------------------------------------------------
    # 6. Voronoi/Interference Shader + Anisotropic Rim
    # ------------------------------------------------------------------
    voronoi_wgsl = """fn height(c: Coords) -> f32 {
    let r = clamp(c.r, 0.0, 1.0);
    let a = c.theta;
    let s1 = 0.5 + 0.5 * cos(P.arms * a + P.swirl * TAU * r);
    let s2 = 0.5 + 0.5 * cos((P.arms + 8.0) * a - P.swirl * TAU * r);
    let rosette = s1 * s2;
    let ang = a + 0.55 * r;
    let vx = cos(ang) * r * P.cells;
    let vy = sin(ang) * r * P.cells;
    let v_cell = clamp(1.0 - voronoi(vx, vy) * 1.15, 0.0, 1.0);
    let fade = 1.0 - smoothstep(0.85, 1.0, r);
    let core = 0.30 * (1.0 - r * r);
    return clamp(fade * (core + 0.45 * rosette + 0.35 * v_cell * smoothstep(0.05, 0.25, r)), 0.0, 1.0);
}
"""
    ex6_obv = SideReliefSetup(
        enabled=True,
        surface_mode="relief",
        source_type="function",
        func_mode="wgsl",
        func_code=voronoi_wgsl,
        func_params=[
            FunctionParam(name="arms", value=13.0, min=3.0, max=34.0, step=1.0),
            FunctionParam(name="cells", value=5.5, min=2.0, max=14.0, step=0.5),
            FunctionParam(name="swirl", value=4.0, min=0.0, max=12.0, step=0.5),
        ],
        func_range_mode="unit",
        relief_depth=0.8,
        face_depth=0.175,
        top_offset=0.125,
        add_coin_rim=True,
        rim_width=1.3,
        func_overlays=[
            OverlayLayer(
                id="ov_aniso_rim",
                name="Anisotropic Shimmer Rim",
                enabled=True,
                source_type="function",
                mode="simple",
                code="0.5 + 0.5 * sin(8.0 * theta + 3.0 * r)",
                params=[],
                blend="anisotropic",
                mask_mode="rim_only",
                depth_mm=0.03,
            )
        ],
    )
    ex6_ops = [
        *_make_relief_ops("obv"),
        _make_aniso_op(
            op_id="obv_op4_aniso_rim",
            name="Anisotropic Engrave (Rim)",
            region_mask="rim_only",
            field_threshold=0.08,
            clearance_mm=0.10,
            source="side_input",
            engrave_depth_mm=0.03,
        ),
    ]
    ex6 = CoinProject(
        name="Voronoi/Interference Shader + Anisotropic Rim",
        project_id="example_shader_aniso_rim",
        is_template=True,
        template_description="Hypnotic WGSL Fibonacci rosette and Voronoi interference relief paired with a mirror-flat anisotropic shimmering rim.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex6_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=ex6_ops,
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_shader_aniso_rim",
        "folder": "Examples/Rim & Text",
        "project": ex6,
        "assets": {
            "relief": {},
            "overlay_images": {},
            "aniso_images": {},
        },
    })

    # ------------------------------------------------------------------
    # 7. Snowflake Sparkle Field (Center Flake + Per-Island Random Field)
    # ------------------------------------------------------------------
    ex7_obv = SideReliefSetup(
        enabled=True,
        surface_mode="anisotropic",
        source_type="heightmap",
        source_filename="snowflake_single.png",
        aniso_mapping_mode="direct_angle",
        aniso_light_azimuth_deg=90.0,
        aniso_angle_min_deg=0.0,
        aniso_angle_max_deg=90.0,
        scale_pct=100.0,
        offset_x=0.0,
        offset_y=0.0,
        rotate_deg=0.0,
        relief_depth=0.8,
        face_depth=0.12,
        top_offset=0.125,
        add_coin_rim=False,
        rim_width=1.3,
        func_overlays=[
            OverlayLayer(
                id="ov_1",
                name="Sparkle Snowflake Field",
                enabled=True,
                source_type="image",
                image_filename="snowflake_tile.png",
                blend="anisotropic",
                depth_mm=0.15,
                mask_mode="field_only",
                field_threshold=0.2,
                field_feather=0.0,
                scale_pct=100.0,
                tile_input=False,
                aniso_island_random_enabled=True,
                aniso_island_mode="offset",
                aniso_island_threshold=0.12,
                aniso_island_seed=999999,
            )
        ],
    )
    ex7_ops = [
        _make_face_op("obv"),
        _make_aniso_op(
            op_id="obv_op1_aniso_center",
            name="Anisotropic Engrave (Center Flake)",
            region_mask="model_only",
            field_threshold=0.08,
            clearance_mm=0.0,
            source="side_input",
            engrave_depth_mm=0.05,
            stepover=0.05,
            skip_dark_bg=False,
            dark_threshold=0.12,
            stitch_tol_mm=0.08,
            feed_xy=750.0,
        ),
        _make_aniso_op(
            op_id="obv_op2_aniso_field",
            name="Anisotropic Engrave (Sparkle Field)",
            region_mask="field_only",
            field_threshold=0.11,
            clearance_mm=0.0,
            source="side_input",
            engrave_depth_mm=0.05,
            stepover=0.05,
            skip_dark_bg=True,
            dark_threshold=0.12,
            stitch_tol_mm=0.08,
            feed_xy=450.0,
        ),
    ]
    ex7 = CoinProject(
        name="Snowflake Sparkle Field",
        project_id="example_snowflake_sparkle",
        is_template=True,
        template_description="Center anisotropic snowflake crystal surrounded by a field of background snowflakes with per-island randomized groove orientations so each flake catches the light independently.",
        sync_common_relief=False,
        sync_operations=False,
        blank=_base_blank(),
        obverse=ex7_obv,
        reverse=_default_reverse(),
        tools=tools,
        operations_obverse=ex7_ops,
        operations_reverse=rev_ops,
    )
    specs.append({
        "id": "example_snowflake_sparkle",
        "folder": "Examples/Anisotropic",
        "project": ex7,
        "assets": {
            "relief": {"obverse": "assets/snowflake_single.png"},
            "overlay_images": {"obverse:ov_1": "assets/snowflake_tile.png"},
            "aniso_images": {},
        },
    })

    return specs


# ---------------------------------------------------------------------------
# Validation & Main Entrypoint
# ---------------------------------------------------------------------------


def validate_shaders(proj: CoinProject) -> None:
    """Validate base function and all function overlays using CoinCAM's evaluator."""
    for side_name, setup in (("obverse", proj.obverse), ("reverse", proj.reverse)):
        if setup.source_type == "function":
            chk = fn_relief.check_code(setup.func_mode, setup.func_code, setup.func_params)
            if not chk.get("ok"):
                raise RuntimeError(
                    f"[{proj.project_id}:{side_name}] base shader failed check_code: {chk.get('errors')}"
                )
            # Also evaluate on a small probe grid when simple or GPU-available
            if setup.func_mode == "simple" or (fn_relief.gpu_available() and fn_relief.rust_has("func_eval_grid")):
                xs = np.linspace(-20.0, 20.0, 65)
                ys = np.linspace(-20.0, 20.0, 65)
                xx, yy = np.meshgrid(xs, ys)
                mask = (xx * xx + yy * yy) <= 400.0
                res = fn_relief.function_relief_on_grid(
                    xs, ys, mask, 40.0, setup, relief_depth_mm=setup.relief_depth
                )
                if res.errors:
                    raise RuntimeError(f"[{proj.project_id}:{side_name}] eval errors: {res.errors}")
                if not np.isfinite(res.norm).all():
                    raise RuntimeError(f"[{proj.project_id}:{side_name}] non-finite heightmap output")
        for layer in setup.effective_overlay_layers():
            if layer.source_type == "function":
                chk = fn_relief.check_code(layer.mode, layer.code, layer.params)
                if not chk.get("ok"):
                    raise RuntimeError(
                        f"[{proj.project_id}:{side_name}:{layer.id}] overlay shader failed check_code: {chk.get('errors')}"
                    )


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Generating showcase PNG assets in static/examples/assets/ ...")
    build_snowflake_tile_asset(ASSETS_DIR / "snowflake_tile.png")
    build_snowflake_single_asset(ASSETS_DIR / "snowflake_single.png")
    build_compass_star_asset(ASSETS_DIR / "compass_star.png")
    build_arc_text_asset(
        ASSETS_DIR / "rim_text_top.png",
        text="COINCAM · 2026",
        arc_radius_mm=18.9,
        arc_start_deg=90.0,
        text_size_mm=1.6,
        flip=False,
        bold=True,
    )
    build_arc_text_asset(
        ASSETS_DIR / "rim_text_bottom.png",
        text="FINE BRASS · 40MM",
        arc_radius_mm=18.9,
        arc_start_deg=270.0,
        text_size_mm=1.5,
        flip=True,
        bold=True,
    )
    build_arc_text_asset(
        ASSETS_DIR / "field_arc_text.png",
        text="★ MINT EDITION ★",
        arc_radius_mm=12.5,
        arc_start_deg=90.0,
        text_size_mm=2.2,
        flip=False,
        bold=True,
    )

    print("2) Building and validating 7 showcase projects ...")
    specs = build_all_examples()
    manifest_entries: List[Dict[str, Any]] = []

    for spec in specs:
        ex_id = spec["id"]
        folder = spec["folder"]
        proj: CoinProject = spec["project"]
        assets: Dict[str, Any] = spec["assets"]

        # Verify all referenced assets exist
        for group_name in ("relief", "overlay_images", "aniso_images"):
            for k, rel_path in (assets.get(group_name) or {}).items():
                asset_full = EXAMPLES_DIR / rel_path
                if not asset_full.exists():
                    raise FileNotFoundError(f"[{ex_id}] Missing asset {group_name}[{k}] -> {asset_full}")

        # Validate shaders
        validate_shaders(proj)

        # Serialize project.json (always include folder & is_example metadata)
        data = proj.model_dump(mode="json")
        data["folder"] = folder
        data["is_example"] = True
        data["is_template"] = True

        # Round-trip validate through CoinProject.model_validate
        CoinProject.model_validate(data)

        ex_dir = EXAMPLES_DIR / ex_id
        ex_dir.mkdir(parents=True, exist_ok=True)
        proj_path = ex_dir / "project.json"
        proj_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        manifest_entries.append({
            "id": ex_id,
            "name": proj.name,
            "folder": folder,
            "is_template": True,
            "is_example": True,
            "template_description": proj.template_description,
            "blank_diameter_mm": float(proj.blank.diameter),
            "source_types": {
                "obverse": proj.obverse.source_type,
                "reverse": proj.reverse.source_type,
            },
            "project_path": f"{ex_id}/project.json",
            "assets": assets,
        })

    manifest = {
        "version": 1,
        "examples": manifest_entries,
    }
    manifest_path = EXAMPLES_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Summary report
    total_asset_bytes = 0
    print("\nGenerated assets:")
    for p in sorted(ASSETS_DIR.glob("*.png")):
        sz = p.stat().st_size
        total_asset_bytes += sz
        print(f"  - static/examples/assets/{p.name}: {sz / 1024:.1f} KB")
    print(f"Total assets size: {total_asset_bytes / (1024 * 1024):.2f} MB ({total_asset_bytes:,} bytes)")

    print("\nGenerated examples:")
    for entry in manifest_entries:
        p = EXAMPLES_DIR / entry["project_path"]
        print(f"  - static/examples/{entry['project_path']} ({p.stat().st_size / 1024:.1f} KB) [{entry['folder']}]")
    print(f"  - static/examples/manifest.json ({manifest_path.stat().st_size / 1024:.1f} KB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
