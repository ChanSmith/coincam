from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .autolevel import (
    ThinPlateSplineSurface,
    build_z_probe_gcode_lines,
    compute_inscribed_g32,
    compute_z_probe_xy,
    generate_circular_probe_gcode,
    generate_circular_probe_xy,
    parse_probe_log_text,
)
from .gcode import (
    ParsedNcFile,
    ParsedNcOp,
    compute_z_calibration_steps,
    export_anisotropic_svg,
    export_side_gcode,
    generate_z_calibration_gcode,
    parse_coincam_nc_file,
)
from .geometry import (
    MAX_GRID_SIDE,
    CoinGrid,
    _effective_inner_coin_diameter,
    _orient_mesh_up_axis,
    _rasterize_triangles_max_z,
    build_target_surface_z,
    compute_effective_grid_resolution,
    create_coin_grid,
    decode_image_to_float_array,
    function_relief_result,
    generate_procedural_coin_relief,
    mesh_to_normalized_relief,
    parse_mesh_bytes,
    sample_image_relief_transformed,
    summarize_mesh_bounds,
)
from .kernels import stamp_toolpath_into_stock
from . import function_relief as fn_relief
from .machine import MakeraZ1Connection
from .models import (
    AutoLevelConfig,
    BlankSetup,
    CoinProject,
    DefaultRadialDirection,
    MaterialCutPreset,
    OperationParams,
    RadialDirection,
    SideReliefSetup,
    StrategyType,
    ToolCategory,
    ToolDefinition,
    ToolType,
    resolve_cut_direction,
    resolve_radial_direction,
)
from .toolpath import (
    OperationResult,
    OperationStats,
    ToolpathMove,
    compute_anisotropic_field,
    compute_anisotropic_overlay_layers_field,
    extract_cut_plunge_segments_soa,
    pack_moves_soa_for_client,
    pack_moves_soa_with_overload,
    plan_operation,
    sample_aniso_image_b_for_side,
)
from .parametric import preview_parametric_curves
from .project_store import ProjectStore
from .z1_client import (
    cancel_z1_job,
    compute_gcode_xy_bbox,
    compute_gcode_xyz_bbox,
    compute_probe_offsets,
    poll_z1_job_status,
    query_z1_status,
    resolve_z1_monitor_url,
    start_z1_job_async,
    submit_z1_job,
)


CACHE_DIR = Path(__file__).resolve().parent.parent / ".coincam_cache"
PROJECTS_DIR = Path(__file__).resolve().parent.parent / "projects"


def infer_tool_category(tool: ToolDefinition) -> ToolCategory:
    if tool.category is not None:
        return tool.category
    if tool.tool_type == ToolType.FLAT:
        return ToolCategory.END_MILL
    if tool.tool_type in (ToolType.BALL, ToolType.TAPERED_BALL):
        return ToolCategory.BALL_NOSE
    if tool.tool_type == ToolType.DIAMOND_DRAG:
        return ToolCategory.ENGRAVING
    if tool.tool_type == ToolType.V_ENGRAVE:
        if "chamfer" in (tool.name or "").lower() or float(tool.included_angle_deg) >= 80.0:
            return ToolCategory.CHAMFER
        return ToolCategory.ENGRAVING
    return ToolCategory.END_MILL


def _ensure_tool_categories(tools: List[ToolDefinition]) -> bool:
    changed = False
    for t in tools:
        if t.category is None:
            t.category = infer_tool_category(t)
            changed = True
    return changed


def _make_makera_metal_tool(
    *,
    tool_id: str,
    name: str,
    tool_number: int,
    tool_type: ToolType,
    category: ToolCategory,
    diameter: float,
    flute_length: float,
    flutes: int,
    stepover: float,
    al_preset: Tuple[int, float, float, float],
    brass_preset: Tuple[int, float, float, float],
    copper_preset: Tuple[int, float, float, float],
    tip_diameter: float = 0.0,
    included_angle_deg: float = 30.0,
    spring_loaded: bool = False,
    silver_preset: Optional[Tuple[int, float, float, float]] = None,
    gold_preset: Optional[Tuple[int, float, float, float]] = None,
) -> ToolDefinition:
    """Build a Makera Z1 metal-cutting tool with official Wiki material presets and Brass defaults."""
    al_rpm, al_fxy, al_fz, al_doc = al_preset
    br_rpm, br_fxy, br_fz, br_doc = brass_preset
    cu_rpm, cu_fxy, cu_fz, cu_doc = copper_preset
    ag_rpm, ag_fxy, ag_fz, ag_doc = silver_preset if silver_preset is not None else copper_preset
    au_rpm, au_fxy, au_fz, au_doc = gold_preset if gold_preset is not None else copper_preset

    presets: Dict[str, MaterialCutPreset] = {
        "aluminum": MaterialCutPreset(
            rpm=al_rpm, feed_xy=al_fxy, feed_z=al_fz, stepdown=al_doc, stepover=stepover
        ),
        "brass": MaterialCutPreset(
            rpm=br_rpm, feed_xy=br_fxy, feed_z=br_fz, stepdown=br_doc, stepover=stepover
        ),
        "copper": MaterialCutPreset(
            rpm=cu_rpm, feed_xy=cu_fxy, feed_z=cu_fz, stepdown=cu_doc, stepover=stepover
        ),
        # Fine/coin silver & gold machine softly like annealed copper/brass at Z1 spindle speeds
        "silver": MaterialCutPreset(
            rpm=ag_rpm, feed_xy=ag_fxy, feed_z=ag_fz, stepdown=ag_doc, stepover=stepover
        ),
        "gold": MaterialCutPreset(
            rpm=au_rpm, feed_xy=au_fxy, feed_z=au_fz, stepdown=au_doc, stepover=stepover
        ),
    }

    return ToolDefinition(
        id=tool_id,
        name=name,
        tool_number=tool_number,
        tool_type=tool_type,
        category=category,
        spring_loaded=spring_loaded,
        diameter=diameter,
        tip_diameter=tip_diameter,
        included_angle_deg=included_angle_deg,
        flute_length=flute_length,
        flutes=flutes,
        default_rpm=br_rpm,
        default_feed_xy=br_fxy,
        default_feed_z=br_fz,
        default_stepdown=br_doc,
        default_stepover=stepover,
        material_presets=presets,
    )


def build_default_tools() -> List[ToolDefinition]:
    """
    Official Makera Wiki 1/8" (3.175mm) shank metal-cutting bit library
    (https://wiki.makera.com/en/speeds-and-feeds) tuned for Makera Z1 (12,000 RPM).
    Preserves legacy IDs & slots T1-T6 for seamless backwards compatibility.
    """
    return [
        # --- T1-T6: Core Coin-Machining Slots (Legacy IDs preserved) ---
        _make_makera_metal_tool(
            tool_id="t1_flat_3175",
            name='3.175×12mm (1/8") Flat Endmill (Metal)',
            tool_number=1,
            tool_type=ToolType.FLAT,
            category=ToolCategory.END_MILL,
            diameter=3.175,
            flute_length=12.0,
            flutes=1,
            stepover=1.25,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t2_flat_150",
            name="1.5×6mm Flat Endmill (Metal)",
            tool_number=2,
            tool_type=ToolType.FLAT,
            category=ToolCategory.END_MILL,
            diameter=1.5,
            flute_length=6.0,
            flutes=1,
            stepover=0.60,
            al_preset=(12000, 500.0, 200.0, 0.10),
            brass_preset=(12000, 300.0, 100.0, 0.05),
            copper_preset=(12000, 300.0, 100.0, 0.05),
        ),
        _make_makera_metal_tool(
            tool_id="t3_ball_100",
            name="1.0×3mm Ball-Nose Endmill (Metal)",
            tool_number=3,
            tool_type=ToolType.BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=1.0,
            flute_length=3.0,
            flutes=2,
            stepover=0.12,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 500.0, 200.0, 0.10),
            copper_preset=(12000, 500.0, 200.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t4_ball_050",
            name="0.5×2mm Ball-Nose Endmill (Metal Fine)",
            tool_number=4,
            tool_type=ToolType.BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=0.5,
            flute_length=2.0,
            flutes=2,
            stepover=0.06,
            al_preset=(12000, 400.0, 150.0, 0.10),
            brass_preset=(12000, 350.0, 120.0, 0.06),
            copper_preset=(12000, 350.0, 120.0, 0.06),
        ),
        _make_makera_metal_tool(
            tool_id="t5_vbit_020_30deg",
            name="0.2mm×30° Engraving Bit (Metal)",
            tool_number=5,
            tool_type=ToolType.V_ENGRAVE,
            category=ToolCategory.ENGRAVING,
            diameter=3.175,
            tip_diameter=0.20,
            included_angle_deg=30.0,
            flute_length=8.0,
            flutes=1,
            stepover=0.07,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t6_taper_ball_025r",
            name="0.5mm (R0.25) 20° Tapered Ball (Metal)",
            tool_number=6,
            tool_type=ToolType.TAPERED_BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=3.175,
            tip_diameter=0.50,
            included_angle_deg=20.0,
            flute_length=12.0,
            flutes=2,
            stepover=0.06,
            al_preset=(12000, 500.0, 180.0, 0.15),
            brass_preset=(12000, 400.0, 150.0, 0.10),
            copper_preset=(12000, 400.0, 150.0, 0.10),
        ),
        # --- T7-T9: Additional Makera Single-Flute Metal Flat Endmills ---
        _make_makera_metal_tool(
            tool_id="t7_flat_250",
            name="2.5×12mm Flat Endmill (Metal)",
            tool_number=7,
            tool_type=ToolType.FLAT,
            category=ToolCategory.END_MILL,
            diameter=2.5,
            flute_length=12.0,
            flutes=1,
            stepover=1.00,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t8_flat_200",
            name="2.0×8mm Flat Endmill (Metal)",
            tool_number=8,
            tool_type=ToolType.FLAT,
            category=ToolCategory.END_MILL,
            diameter=2.0,
            flute_length=8.0,
            flutes=1,
            stepover=0.80,
            al_preset=(12000, 500.0, 200.0, 0.15),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t9_flat_100",
            name="1.0×3mm Flat Endmill (Metal)",
            tool_number=9,
            tool_type=ToolType.FLAT,
            category=ToolCategory.END_MILL,
            diameter=1.0,
            flute_length=3.0,
            flutes=1,
            stepover=0.40,
            al_preset=(12000, 500.0, 200.0, 0.10),
            brass_preset=(12000, 300.0, 100.0, 0.05),
            copper_preset=(12000, 300.0, 100.0, 0.05),
        ),
        # --- T10-T13: Additional Makera Metal Ball-Nose Endmills ---
        _make_makera_metal_tool(
            tool_id="t10_ball_3175",
            name='3.175×10mm (1/8") Ball-Nose Endmill (Metal)',
            tool_number=10,
            tool_type=ToolType.BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=3.175,
            flute_length=10.0,
            flutes=2,
            stepover=0.40,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 500.0, 200.0, 0.10),
            copper_preset=(12000, 500.0, 200.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t11_ball_250",
            name="2.5×7.5mm Ball-Nose Endmill (Metal)",
            tool_number=11,
            tool_type=ToolType.BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=2.5,
            flute_length=7.5,
            flutes=2,
            stepover=0.30,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 500.0, 200.0, 0.10),
            copper_preset=(12000, 500.0, 200.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t12_ball_200",
            name="2.0×6mm Ball-Nose Endmill (Metal)",
            tool_number=12,
            tool_type=ToolType.BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=2.0,
            flute_length=6.0,
            flutes=2,
            stepover=0.24,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 500.0, 200.0, 0.10),
            copper_preset=(12000, 500.0, 200.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t13_ball_150",
            name="1.5×4.5mm Ball-Nose Endmill (Metal)",
            tool_number=13,
            tool_type=ToolType.BALL,
            category=ToolCategory.BALL_NOSE,
            diameter=1.5,
            flute_length=4.5,
            flutes=2,
            stepover=0.18,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 500.0, 200.0, 0.10),
            copper_preset=(12000, 500.0, 200.0, 0.10),
        ),
        # --- T14-T18: Additional Makera Metal V-Engraving & Chamfer Bits ---
        _make_makera_metal_tool(
            tool_id="t14_vbit_010_60deg",
            name="0.1mm×60° Engraving Bit (Metal)",
            tool_number=14,
            tool_type=ToolType.V_ENGRAVE,
            category=ToolCategory.ENGRAVING,
            diameter=3.175,
            tip_diameter=0.10,
            included_angle_deg=60.0,
            flute_length=2.6,
            flutes=1,
            stepover=0.05,
            al_preset=(12000, 500.0, 200.0, 0.05),
            brass_preset=(9000, 250.0, 50.0, 0.0125),
            copper_preset=(12000, 300.0, 50.0, 0.025),
            silver_preset=(12000, 300.0, 100.0, 0.10),
            gold_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t15_vbit_030_30deg",
            name="0.3mm×30° Engraving Bit (Metal)",
            tool_number=15,
            tool_type=ToolType.V_ENGRAVE,
            category=ToolCategory.ENGRAVING,
            diameter=3.175,
            tip_diameter=0.30,
            included_angle_deg=30.0,
            flute_length=8.0,
            flutes=1,
            stepover=0.10,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t16_vbit_040_30deg",
            name="0.4mm×30° Engraving Bit (Metal)",
            tool_number=16,
            tool_type=ToolType.V_ENGRAVE,
            category=ToolCategory.ENGRAVING,
            diameter=3.175,
            tip_diameter=0.40,
            included_angle_deg=30.0,
            flute_length=8.0,
            flutes=1,
            stepover=0.14,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t17_vbit_050_30deg",
            name="0.5mm×30° Engraving Bit (Metal)",
            tool_number=17,
            tool_type=ToolType.V_ENGRAVE,
            category=ToolCategory.ENGRAVING,
            diameter=3.175,
            tip_diameter=0.50,
            included_angle_deg=30.0,
            flute_length=8.0,
            flutes=1,
            stepover=0.18,
            al_preset=(12000, 500.0, 200.0, 0.20),
            brass_preset=(12000, 300.0, 100.0, 0.10),
            copper_preset=(12000, 300.0, 100.0, 0.10),
        ),
        _make_makera_metal_tool(
            tool_id="t18_chamfer_010_90deg",
            name="0.1mm×90° Chamfering Bit (Metal)",
            tool_number=18,
            tool_type=ToolType.V_ENGRAVE,
            category=ToolCategory.CHAMFER,
            diameter=3.175,
            tip_diameter=0.10,
            included_angle_deg=90.0,
            flute_length=6.0,
            flutes=2,
            stepover=0.08,
            al_preset=(12000, 600.0, 200.0, 0.20),
            brass_preset=(12000, 500.0, 200.0, 0.10),
            copper_preset=(12000, 500.0, 200.0, 0.10),
        ),
        # --- T19-T20: Non-Spinning Diamond Drag Engraving Bits (Spindle OFF / M5) ---
        _make_makera_metal_tool(
            tool_id="diamond_drag_rigid",
            name="Diamond Drag (Rigid / Non-Spring)",
            tool_number=19,
            tool_type=ToolType.DIAMOND_DRAG,
            category=ToolCategory.ENGRAVING,
            spring_loaded=False,
            diameter=3.175,
            tip_diameter=0.05,
            included_angle_deg=90.0,
            flute_length=10.0,
            flutes=1,
            stepover=0.10,
            al_preset=(0, 600.0, 150.0, 0.03),
            brass_preset=(0, 600.0, 150.0, 0.03),
            copper_preset=(0, 600.0, 150.0, 0.03),
        ),
        _make_makera_metal_tool(
            tool_id="diamond_drag_spring",
            name="Diamond Drag (Spring-Loaded)",
            tool_number=20,
            tool_type=ToolType.DIAMOND_DRAG,
            category=ToolCategory.ENGRAVING,
            spring_loaded=True,
            diameter=3.175,
            tip_diameter=0.05,
            included_angle_deg=90.0,
            flute_length=10.0,
            flutes=1,
            stepover=0.10,
            al_preset=(0, 800.0, 200.0, 0.50),
            brass_preset=(0, 800.0, 200.0, 0.50),
            copper_preset=(0, 800.0, 200.0, 0.50),
        ),
    ]


default_tools = build_default_tools


def build_default_operations(prefix: str = "obv") -> List[OperationParams]:
    return [
        OperationParams(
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
        ),
        OperationParams(
            id=f"{prefix}_op1_rough",
            name="Bulk Roughing",
            enabled=True,
            tool_id="t1_flat_3175",
            strategy=StrategyType.WATERLINE_ROUGH,
            stepover=1.25,
            max_stepdown=0.10,
            stock_to_leave_z=0.05,
            stock_to_leave_xy=0.05,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=False,
            rest_threshold=0.025,
            rpm=12000,
            feed_xy=300.0,
            feed_z=100.0,
        ),
        OperationParams(
            id=f"{prefix}_op2_finish",
            name="Spiral Semi/Finish",
            enabled=True,
            tool_id="t12_ball_200",
            strategy=StrategyType.SPIRAL_FINISH,
            stepover=0.24,
            max_stepdown=0.1,
            stock_to_leave_z=0.0125,
            stock_to_leave_xy=0.0125,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=False,
            rest_threshold=0.02,
            rpm=12000,
            feed_xy=500.0,
            feed_z=200.0,
        ),
        OperationParams(
            id=f"{prefix}_op3_detail",
            name="Rest Micro-Engrave",
            enabled=True,
            tool_id="t14_vbit_010_60deg",
            strategy=StrategyType.REST_DETAIL,
            stepover=0.05,
            max_stepdown=0.0125,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=True,
            rest_threshold=0.025,
            rpm=9000,
            feed_xy=350.0,
            feed_z=50.0,
        ),
        OperationParams(
            id=f"{prefix}_op_chamfer_rim" if prefix else "op_chamfer_rim",
            name="Rim Chamfer",
            enabled=False,
            tool_id="t18_chamfer_010_90deg",
            strategy=StrategyType.CHAMFER_RIM,
            stepover=0.08,
            max_stepdown=0.1,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=False,
            skip_finished_areas=False,
            rest_threshold=0.02,
            chamfer_inner=True,
            chamfer_outer=False,
            chamfer_width=0.15,
            chamfer_tip_offset=0.08,
            rpm=12000,
            feed_xy=500.0,
            feed_z=200.0,
        ),
    ]


def _strip_side_op_prefix(op_id: str) -> str:
    return re.sub(r"^(?:obv_|rev_)+", "", (op_id or "").strip())


def clone_operations_for_side(
    source_ops: List[OperationParams],
    target_side: Literal["obverse", "reverse"],
    target_setup: Optional[SideReliefSetup] = None,
    sync_common_relief: bool = True,
) -> List[OperationParams]:
    prefix = "obv" if target_side == "obverse" else "rev"
    cloned: List[OperationParams] = []
    used_ids: set[str] = set()

    for idx, op in enumerate(source_ops):
        if op.strategy == StrategyType.RIM_ENGRAVE:
            continue
        if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE and op.aniso_region_mask == "rim_only":
            continue
        copied = op.model_copy(deep=True)
        base_id = _strip_side_op_prefix(copied.id) or f"op{idx}"
        cand_id = f"{prefix}_{base_id}"
        if cand_id in used_ids:
            suffix = 2
            while f"{cand_id}_{suffix}" in used_ids:
                suffix += 1
            cand_id = f"{cand_id}_{suffix}"
        used_ids.add(cand_id)
        copied.id = cand_id

        if (
            not sync_common_relief
            and target_setup is not None
            and copied.strategy == StrategyType.FACE_TOP
        ):
            copied.enabled = float(target_setup.face_depth) > 1e-4

        cloned.append(copied)

    return cloned


def build_default_project() -> CoinProject:
    return CoinProject(
        name="Makera Z1 Medallion 40mm",
        sync_common_relief=True,
        sync_operations=True,
        min_thickness_warn=0.2,
        blank=BlankSetup(
            diameter=40.0,
            thickness=3.0,
            rim_margin=0.0,
            grid_resolution=0.01,
            two_sided=True,
            flip_axis="Y",
            material_preset="brass",
        ),
        obverse=SideReliefSetup(
            enabled=True,
            source_type="procedural",
            relief_depth=0.9,
            face_depth=0.175,
            top_offset=0.125,
            scale_pct=100.0,
            add_coin_rim=True,
            rim_width=1.3,
            rim_height_ratio=1.0,
            smoothing_sigma=0.1,
        ),
        reverse=SideReliefSetup(
            enabled=True,
            source_type="procedural",
            relief_depth=0.9,
            face_depth=0.175,
            top_offset=0.125,
            scale_pct=100.0,
            add_coin_rim=True,
            rim_width=1.3,
            rim_height_ratio=1.0,
            smoothing_sigma=0.1,
        ),
        tools=build_default_tools(),
        operations_obverse=build_default_operations("obv"),
        operations_reverse=build_default_operations("rev"),
    )


@dataclass
class UploadedAsset:
    kind: Literal["mesh", "image"]
    filename: str
    shared_two_sided: bool
    raw_bytes: bytes
    parsed_tris: Optional[np.ndarray] = None
    decoded_img: Optional[np.ndarray] = None


@dataclass
class UploadedOverlayImage:
    filename: str
    raw_bytes: bytes
    decoded_img: np.ndarray
    sha256: str
    width: int
    height: int


@dataclass
class CachedOpStep:
    op_id: str
    step_sig: str
    result: OperationResult
    op_grid: CoinGrid
    stock_after: np.ndarray
    client_payload: Dict
    tool: Optional[ToolDefinition] = None
    strategy: Optional[StrategyType] = None
    fine_stock_after: Optional[np.ndarray] = None


@dataclass
class SideCamCache:
    env_sig: str
    fine_grid: Optional[CoinGrid] = None
    fine_norm: Optional[np.ndarray] = None
    fine_target_z: Optional[np.ndarray] = None
    rough_grid: Optional[CoinGrid] = None
    rough_target_z: Optional[np.ndarray] = None
    target_z_b64: str = ""
    target_grid_w: int = 0
    target_grid_h: int = 0
    steps: List[CachedOpStep] = field(default_factory=list)


# ---------------------------------------------------------------------------
# CACHE_ALLOWLIST (Item 3: edits that MUST NEVER invalidate a side's CAM cache)
# ---------------------------------------------------------------------------
# The following project / UI edits do NOT affect a side's relief geometry or
# toolpath coordinates and are intentionally excluded from `_compute_side_env_sig`
# and `_compute_op_calc_sig`:
#   1. Material presets & speeds/feeds for non-selected materials (`blank.material_preset`,
#      `tool.material_presets`, `tool.default_*`) — active ops carry explicit rpm/feed_xy/feed_z.
#   2. Unused tools in `proj.tools` and non-geometric fields of active tools
#      (`tool.name`, `tool.tool_number`, `tool.category`, `tool.flutes`).
#   3. Post-processor / export settings (`proj.post.*`) and Auto-Level / Z-probe
#      settings (`proj.autolevel.*`).
#   4. Project metadata & sync flags (`proj.name`, `proj.sync_common_relief`,
#      `proj.sync_operations`, `proj.min_thickness_warn`, `blank.two_sided`).
#   5. Operation display names (`op.name`) — updated in-place on cached hits.
#   6. Opposite side's relief setup (`obverse` vs `reverse`) and operations list.
#   7. `source_type`-irrelevant `SideReliefSetup` fields:
#      - `mesh_up_axis`, `mesh_tilt_x_deg`, `mesh_tilt_y_deg`, `shared_two_sided` when `source_type != "mesh"`
#      - `func_*` fields when `source_type != "function"`
#      - `func_range_min/max` when `func_range_mode != "custom"`, param slider `min/max/step`
#      - `rim_width`/`rim_height_ratio` when `add_coin_rim` is False; `tile_mirror` when `tile_input` is False
#      - Disabled overlay layers, legacy `func_overlay_*` fields when overlays are disabled, overlay `name`
#      - Display metadata (`side_setup.enabled`, `source_filename`, `mesh_info`)
CACHE_ALLOWLIST: Tuple[str, ...] = (
    "blank.material_preset",
    "blank.two_sided",
    "blank.default_cut_direction",
    "blank.default_radial_direction",
    "proj.name",
    "proj.project_id",
    "proj.folder",
    "proj.is_template",
    "proj.is_example",
    "proj.template_description",
    "proj.sync_common_relief",
    "proj.sync_operations",
    "proj.min_thickness_warn",
    "proj.post.*",
    "proj.autolevel.*",
    "tools.unused",
    "tools.material_presets",
    "tools.default_*",
    "tools.name",
    "tools.tool_number",
    "tools.category",
    "tools.flutes",
    "op.name",
    "opposite_side.*",
    "side_setup.source_type_irrelevant_fields",
    "side_setup.disabled_overlays",
    "side_setup.metadata",
)


def _canonical_side_setup_for_env_sig(side_setup: SideReliefSetup) -> Dict[str, Any]:
    """Extract only geometry-affecting fields of `SideReliefSetup` for `_compute_side_env_sig`."""
    d: Dict[str, Any] = {
        "surface_mode": side_setup.surface_mode,
        "source_type": side_setup.source_type,
        "relief_depth": float(side_setup.relief_depth),
        "face_depth": float(side_setup.face_depth),
        "top_offset": float(side_setup.top_offset),
        "scale_pct": float(side_setup.scale_pct),
        "aspect_ratio_x": float(side_setup.aspect_ratio_x),
        "offset_x": float(side_setup.offset_x),
        "offset_y": float(side_setup.offset_y),
        "rotate_deg": float(side_setup.rotate_deg),
        "z_floor_pct": float(side_setup.z_floor_pct),
        "invert_z": bool(side_setup.invert_z),
        "tile_input": bool(side_setup.tile_input),
        "add_coin_rim": bool(side_setup.add_coin_rim),
        "smoothing_sigma": float(side_setup.smoothing_sigma),
    }
    if side_setup.surface_mode == "anisotropic" or side_setup.has_active_anisotropic_overlays():
        d["aniso_mapping_mode"] = side_setup.aniso_mapping_mode
        d["aniso_light_azimuth_deg"] = float(side_setup.aniso_light_azimuth_deg)
        d["aniso_angle_min_deg"] = float(side_setup.aniso_angle_min_deg)
        d["aniso_angle_max_deg"] = float(side_setup.aniso_angle_max_deg)
        d["aniso_contour_perpendicular"] = bool(side_setup.aniso_contour_perpendicular)
        d["aniso_island_random_enabled"] = bool(side_setup.aniso_island_random_enabled)
        if side_setup.aniso_island_random_enabled:
            d["aniso_island_mode"] = side_setup.aniso_island_mode
            d["aniso_island_threshold"] = float(side_setup.aniso_island_threshold)
            d["aniso_island_seed"] = int(side_setup.aniso_island_seed)
        d["aniso_relight_enabled"] = bool(side_setup.aniso_relight_enabled)
        if side_setup.aniso_relight_enabled:
            d["aniso_relight_azimuth_deg"] = float(side_setup.aniso_relight_azimuth_deg)
            d["aniso_relight_elevation_deg"] = float(side_setup.aniso_relight_elevation_deg)
            d["aniso_relight_ambient"] = float(side_setup.aniso_relight_ambient)
            d["aniso_relight_diffuse"] = float(side_setup.aniso_relight_diffuse)
            d["aniso_relight_specular"] = float(side_setup.aniso_relight_specular)
            d["aniso_relight_shininess"] = float(side_setup.aniso_relight_shininess)
            d["aniso_relight_contrast"] = float(side_setup.aniso_relight_contrast)
        if side_setup.aniso_mapping_mode == "two_image_flip":
            d["aniso_flip_mode"] = side_setup.aniso_flip_mode
            d["aniso_flip_cell_mm"] = float(side_setup.aniso_flip_cell_mm)
            d["aniso_flip_angle_a_deg"] = float(side_setup.aniso_flip_angle_a_deg)
            d["aniso_flip_angle_b_deg"] = float(side_setup.aniso_flip_angle_b_deg)
            d["aniso_flip_dark_thresh"] = float(side_setup.aniso_flip_dark_thresh)
            d["aniso_flip_skip_dark"] = bool(side_setup.aniso_flip_skip_dark)
            d["aniso_image_b_filename"] = side_setup.aniso_image_b_filename
            d["aniso_image_b_scale_pct"] = float(side_setup.aniso_image_b_scale_pct)
            d["aniso_image_b_offset_x"] = float(side_setup.aniso_image_b_offset_x)
            d["aniso_image_b_offset_y"] = float(side_setup.aniso_image_b_offset_y)
            d["aniso_image_b_rotate_deg"] = float(side_setup.aniso_image_b_rotate_deg)
            d["aniso_image_b_invert"] = bool(side_setup.aniso_image_b_invert)
    if side_setup.tile_input:
        d["tile_mirror"] = bool(side_setup.tile_mirror)
    if side_setup.add_coin_rim:
        d["rim_width"] = float(side_setup.rim_width)
        d["rim_height_ratio"] = float(side_setup.rim_height_ratio)

    if side_setup.source_type == "mesh":
        d["shared_two_sided"] = bool(side_setup.shared_two_sided)
        d["mesh_up_axis"] = side_setup.mesh_up_axis
        d["mesh_tilt_x_deg"] = float(side_setup.mesh_tilt_x_deg)
        d["mesh_tilt_y_deg"] = float(side_setup.mesh_tilt_y_deg)
    elif side_setup.source_type == "function":
        d["func_mode"] = side_setup.func_mode
        d["func_code"] = side_setup.func_code
        d["func_params"] = [
            {"name": p.name, "value": float(p.value)} for p in (side_setup.func_params or [])
        ]
        d["func_range_mode"] = side_setup.func_range_mode
        if side_setup.func_range_mode == "custom":
            d["func_range_min"] = float(side_setup.func_range_min)
            d["func_range_max"] = float(side_setup.func_range_max)
        d["func_supersample"] = int(side_setup.func_supersample)

    active_layers = side_setup.effective_overlay_layers()
    if active_layers:
        ov_list: List[Dict[str, Any]] = []
        for layer in active_layers:
            ld: Dict[str, Any] = {
                "id": layer.id,
                "source_type": layer.source_type,
                "blend": layer.blend,
                "depth_mm": float(layer.depth_mm),
                "clamp_mode": layer.clamp_mode,
                "mask_mode": layer.mask_mode,
                "scale_pct": float(layer.scale_pct),
                "offset_x": float(layer.offset_x),
                "offset_y": float(layer.offset_y),
                "rotate_deg": float(layer.rotate_deg),
                "tile_input": bool(layer.tile_input),
            }
            if layer.tile_input:
                ld["tile_mirror"] = bool(layer.tile_mirror)
            if layer.mask_mode != "all":
                ld["field_threshold"] = float(layer.field_threshold)
                ld["field_feather"] = float(layer.field_feather)
            if layer.source_type == "image":
                ld["image_invert"] = bool(layer.image_invert)
            elif layer.source_type == "text":
                ld["image_invert"] = bool(layer.image_invert)
                ld["text_content"] = layer.text_content
                ld["text_font"] = layer.text_font
                ld["text_size_mm"] = float(layer.text_size_mm)
                ld["text_layout"] = layer.text_layout
                ld["text_arc_radius_mm"] = float(layer.text_arc_radius_mm)
                ld["text_arc_start_deg"] = float(layer.text_arc_start_deg)
                ld["text_arc_flip"] = bool(layer.text_arc_flip)
                ld["text_letter_spacing"] = float(layer.text_letter_spacing)
                ld["text_bold"] = bool(layer.text_bold)
                ld["text_italic"] = bool(layer.text_italic)
                ld["text_bevel_mm"] = float(layer.text_bevel_mm)
            else:
                ld["mode"] = layer.mode
                ld["code"] = layer.code
                ld["params"] = [
                    {"name": p.name, "value": float(p.value)} for p in (layer.params or [])
                ]
                ld["range_mode"] = layer.range_mode
                if layer.range_mode == "custom":
                    ld["range_min"] = float(layer.range_min)
                    ld["range_max"] = float(layer.range_max)
                ld["supersample"] = int(layer.supersample)
            if layer.blend == "anisotropic":
                ld["aniso_island_random_enabled"] = bool(layer.aniso_island_random_enabled)
                if layer.aniso_island_random_enabled:
                    ld["aniso_island_mode"] = layer.aniso_island_mode
                    ld["aniso_island_threshold"] = float(layer.aniso_island_threshold)
                    ld["aniso_island_seed"] = int(layer.aniso_island_seed)
            ov_list.append(ld)
        d["active_overlays"] = ov_list
    return d


def _compute_side_env_sig(
    proj: CoinProject,
    side: Literal["obverse", "reverse"],
    assets: Dict[str, UploadedAsset],
    overlay_images: Optional[Dict[str, UploadedOverlayImage]] = None,
) -> str:
    side_setup = proj.obverse if side == "obverse" else proj.reverse
    if side_setup.source_type == "procedural":
        asset_fp: object = "procedural"
    elif side_setup.source_type == "function":
        # Code/mode/params/range/supersample live in side_setup (hashed below); add evaluation backend
        # and, for the client-WebGPU fallback, whether the keyed raster is present.
        if fn_relief.uses_client_raster(side_setup):
            rkey = fn_relief.setup_raster_key(side_setup)
            asset_fp = ["function", "raster", rkey, fn_relief.get_raster(rkey) is not None]
        else:
            asset_fp = ["function", "direct", side_setup.func_mode != "simple" or fn_relief.rust_has("func_eval_grid")]
    else:
        asset = assets.get(side)
        if asset is None:
            asset_fp = "missing_asset"
        else:
            asset_fp = [
                asset.kind,
                asset.filename,
                bool(asset.shared_two_sided),
                len(asset.raw_bytes),
                id(asset),
            ]
    overlay_fp: object = None
    active_overlays = side_setup.effective_overlay_layers()
    if active_overlays:
        ov_map = overlay_images if overlay_images is not None else SESSION.overlay_images
        layer_fps = []
        for layer in active_overlays:
            if layer.source_type in ("image", "text"):
                ov_entry = ov_map.get(f"{side}:{layer.id}")
                if ov_entry is None and layer.source_type == "image":
                    ov_entry = ov_map.get(side)
                if ov_entry is not None:
                    layer_fps.append(
                        [layer.id, layer.source_type, ov_entry.filename, ov_entry.sha256, ov_entry.width, ov_entry.height]
                    )
                else:
                    layer_fps.append([layer.id, layer.source_type, "missing"])
            elif fn_relief.overlay_layer_uses_client_raster(layer):
                ov_key = fn_relief.overlay_layer_raster_key(side_setup, layer)
                layer_fps.append([layer.id, "raster", ov_key, fn_relief.get_raster(ov_key) is not None])
            else:
                layer_fps.append(
                    [
                        layer.id,
                        "direct",
                        layer.mode != "simple" or fn_relief.rust_has("func_eval_grid"),
                    ]
                )
        overlay_fp = layer_fps
    aniso_b_fp: object = None
    if side_setup.aniso_mapping_mode == "two_image_flip":
        b_entry = SESSION.aniso_images.get(f"{side}:image_b")
        if b_entry is not None:
            aniso_b_fp = [b_entry.filename, b_entry.sha256, b_entry.width, b_entry.height]
        else:
            aniso_b_fp = "missing"
    flip_axis_relevant = (
        side == "reverse" and side_setup.source_type in ("procedural", "mesh")
    )
    payload = {
        "side": side,
        "aniso_image_b": aniso_b_fp,
        "blank": {
            "diameter": float(proj.blank.diameter),
            "thickness": float(proj.blank.thickness),
            "rim_margin": float(proj.blank.rim_margin),
            "grid_resolution": float(proj.blank.grid_resolution),
            "effective_grid_resolution": compute_effective_grid_resolution(
                proj.blank.diameter, proj.blank.grid_resolution
            ),
            "flip_axis": proj.blank.flip_axis if flip_axis_relevant else "n/a",
            "safe_z": float(proj.blank.safe_z),
            "skim_clearance": float(proj.blank.skim_clearance),
            "finish_surface_mode": proj.blank.finish_surface_mode,
        },
        "side_setup": _canonical_side_setup_for_env_sig(side_setup),
        "asset_fp": asset_fp,
        "overlay_fp": overlay_fp,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_coin_space_mesh_tris(
    side: Literal["obverse", "reverse"],
    proj: CoinProject,
    side_setup: SideReliefSetup,
    ref_grid: CoinGrid,
) -> Optional[np.ndarray]:
    """
    Transform the side's loaded STL/OBJ triangle mesh into physical coin coordinates `(T, 3, 3) float32`
    matching `mesh_to_normalized_relief` + `build_target_surface_z` 1:1 for direct BVH drop-cutter finishing.
    Returns `None` unless `finish_surface_mode == "bvh_mesh"`, `smoothing_sigma <= 1e-6`, and a valid mesh asset is loaded.
    """
    if getattr(proj.blank, "finish_surface_mode", "uniform") != "bvh_mesh":
        return None
    if float(side_setup.smoothing_sigma) > 1e-6:
        return None
    if bool(side_setup.invert_z):
        return None
    if bool(side_setup.tile_input):
        return None
    if side_setup.has_active_overlays():
        return None
    if side_setup.source_type != "mesh":
        return None
    asset = SESSION.assets.get(side)
    if asset is None or asset.kind != "mesh" or asset.parsed_tris is None or asset.parsed_tris.shape[0] == 0:
        return None

    # 1. Orient chosen up-axis toward +Z
    t = _orient_mesh_up_axis(asset.parsed_tris, side_setup.mesh_up_axis).astype(np.float32, copy=True)

    # Center in 3D before tilting
    pts = t.reshape(-1, 3)
    mid3 = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    t -= mid3

    # 2. Optional 3D pitch/roll adjustments
    if abs(side_setup.mesh_tilt_x_deg) > 1e-4:
        ax = math.radians(float(side_setup.mesh_tilt_x_deg))
        cx, sx = math.cos(ax), math.sin(ax)
        y_old = t[:, :, 1].copy()
        z_old = t[:, :, 2].copy()
        t[:, :, 1] = y_old * cx - z_old * sx
        t[:, :, 2] = y_old * sx + z_old * cx

    if abs(side_setup.mesh_tilt_y_deg) > 1e-4:
        ay = math.radians(float(side_setup.mesh_tilt_y_deg))
        cy, sy = math.cos(ay), math.sin(ay)
        x_old = t[:, :, 0].copy()
        z_old = t[:, :, 2].copy()
        t[:, :, 0] = x_old * cy + z_old * sy
        t[:, :, 2] = -x_old * sy + z_old * cy

    # 3. Flip physical coin when extracting reverse side of a shared 2-sided coin mesh
    is_shared = bool(asset.shared_two_sided or side_setup.shared_two_sided)
    if is_shared and side == "reverse":
        t[:, :, 2] = -t[:, :, 2]
        if proj.blank.flip_axis == "Y":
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
    base_diam = _effective_inner_coin_diameter(ref_grid, side_setup)
    scale_factor = (float(side_setup.scale_pct) / 100.0) * (base_diam / span_xy)

    t[:, :, 0] *= np.float32(scale_factor * float(side_setup.aspect_ratio_x))
    t[:, :, 1] *= np.float32(scale_factor)

    if abs(side_setup.rotate_deg) > 1e-4:
        ang = math.radians(float(side_setup.rotate_deg))
        ca, sa = math.cos(ang), math.sin(ang)
        x_old = t[:, :, 0].copy()
        y_old = t[:, :, 1].copy()
        t[:, :, 0] = x_old * ca - y_old * sa
        t[:, :, 1] = x_old * sa + y_old * ca

    if abs(side_setup.offset_x) > 1e-5 or abs(side_setup.offset_y) > 1e-5:
        t[:, :, 0] += np.float32(side_setup.offset_x)
        t[:, :, 1] += np.float32(side_setup.offset_y)

    # 5. Compute top (+Z) surface vmin/vmax identically to `mesh_to_normalized_relief`
    #    so closed 3D meshes (whose back/bottom faces sit below the visible top surface)
    #    match `target_z` 1:1 in Z scale and floor clipping.
    z_min_raw = float(t[:, :, 2].min())
    sentinel = z_min_raw - 100.0
    ny, nx = ref_grid.shape
    raw_z = _rasterize_triangles_max_z(
        t,
        float(ref_grid.xs[0]),
        float(ref_grid.ys[0]),
        float(ref_grid.dx),
        nx,
        ny,
        sentinel,
    )
    valid = raw_z > (sentinel + 10.0)
    if not np.any(valid):
        return None
    vmin = float(raw_z[valid].min())
    vmax = float(raw_z[valid].max())

    floor_pct = float(side_setup.z_floor_pct)
    if is_shared and floor_pct < 1.0:
        floor_pct = 50.0
    z_floor_val = vmin + (floor_pct / 100.0) * (vmax - vmin)
    span_z = max(vmax - z_floor_val, 1e-6)
    # Do NOT clip vertices below 0.0 here: lifting sub-floor vertices tilts triangles that cross
    # `z_floor_val` upward; `eval_mesh_drop_cutter_points(..., z_floor=z_bottom_floor)` clips at the floor.
    norm_z = (t[:, :, 2] - z_floor_val) / span_z

    z_relief_top = -(float(side_setup.face_depth) + float(side_setup.top_offset))
    z_bottom = z_relief_top - float(side_setup.relief_depth)
    t[:, :, 2] = (z_bottom + norm_z * (z_relief_top - z_bottom)).astype(np.float32)

    return np.ascontiguousarray(t, dtype=np.float32)


def _compute_op_calc_sig(
    op: OperationParams,
    tool: ToolDefinition,
    blank: Optional[BlankSetup] = None,
) -> str:
    payload = {
        "op": {
            "id": op.id,
            "enabled": bool(op.enabled),
            "tool_id": op.tool_id,
            "strategy": op.strategy.value,
            "stepover": float(op.stepover),
            "max_stepdown": float(op.max_stepdown),
            "stock_to_leave_z": float(op.stock_to_leave_z),
            "stock_to_leave_xy": float(op.stock_to_leave_xy),
            "rest_machining": bool(op.rest_machining),
            "smart_multi_depth": bool(op.smart_multi_depth),
            "skip_finished_areas": bool(op.skip_finished_areas),
            "rest_threshold": float(op.rest_threshold),
            "raster_angle_deg": float(op.raster_angle_deg),
            "effective_radial_direction": (
                resolve_radial_direction(op, blank)
                if op.strategy in (StrategyType.FACE_TOP, StrategyType.SPIRAL_FINISH, StrategyType.CHAMFER_RIM, StrategyType.RIM_ENGRAVE)
                else "n/a"
            ),
            "effective_cut_direction": resolve_cut_direction(op, blank),
            "face_rim_mode": str(op.face_rim_mode),
            "face_rim_stepover": (
                float(op.face_rim_stepover) if op.face_rim_stepover is not None else None
            ),
            "face_final_stepover": (
                float(op.face_final_stepover) if op.face_final_stepover is not None else None
            ),
            "face_final_stepdown": (
                float(op.face_final_stepdown) if op.face_final_stepdown is not None else None
            ),
            "face_final_feed_xy": (
                float(op.face_final_feed_xy) if op.face_final_feed_xy is not None else None
            ),
            "rpm": int(op.rpm),
            "feed_xy": float(op.feed_xy),
            "feed_z": float(op.feed_z),
            "chamfer_inner": bool(op.chamfer_inner),
            "chamfer_outer": bool(op.chamfer_outer),
            "chamfer_width": float(op.chamfer_width),
            "chamfer_tip_offset": float(op.chamfer_tip_offset),
            "finish_unreachable_regions": bool(op.finish_unreachable_regions),
            "chamfer_rim_to_edge": bool(op.chamfer_rim_to_edge),
            "area_mask_enabled": bool(op.area_mask_enabled),
            "area_mask_mode": str(op.area_mask_mode),
            "area_mask_r_min": float(op.area_mask_r_min) if op.area_mask_r_min is not None else None,
            "area_mask_r_max": float(op.area_mask_r_max) if op.area_mask_r_max is not None else None,
            "area_mask_angle_min_deg": (
                float(op.area_mask_angle_min_deg) if op.area_mask_angle_min_deg is not None else None
            ),
            "area_mask_angle_max_deg": (
                float(op.area_mask_angle_max_deg) if op.area_mask_angle_max_deg is not None else None
            ),
            "area_mask_x_min": float(op.area_mask_x_min) if op.area_mask_x_min is not None else None,
            "area_mask_x_max": float(op.area_mask_x_max) if op.area_mask_x_max is not None else None,
            "area_mask_y_min": float(op.area_mask_y_min) if op.area_mask_y_min is not None else None,
            "area_mask_y_max": float(op.area_mask_y_max) if op.area_mask_y_max is not None else None,
            "parametric_mode": str(op.parametric_mode),
            "parametric_coord_mode": str(op.parametric_coord_mode),
            "parametric_units": str(op.parametric_units),
            "parametric_z_ref": str(op.parametric_z_ref),
            "parametric_z_mode": str(op.parametric_z_mode),
            "parametric_max_depth_mm": (
                float(op.parametric_max_depth_mm) if op.parametric_max_depth_mm is not None else None
            ),
            "parametric_expr_a": str(op.parametric_expr_a),
            "parametric_expr_b": str(op.parametric_expr_b),
            "parametric_expr_z": str(op.parametric_expr_z),
            "parametric_script": str(op.parametric_script),
            "parametric_script_curves_sig": (
                hashlib.sha256(
                    json.dumps(op.parametric_script_curves, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                if op.parametric_script_curves is not None
                else None
            ),
            "parametric_params": [
                {"name": p.name, "value": float(p.value)} for p in (op.parametric_params or [])
            ],
            "parametric_t_min": float(op.parametric_t_min),
            "parametric_t_max": float(op.parametric_t_max),
            "parametric_curve_count": int(op.parametric_curve_count),
            "parametric_chord_tol_mm": float(op.parametric_chord_tol_mm),
            "parametric_max_points": int(op.parametric_max_points),
            "parametric_clip_boundary": bool(op.parametric_clip_boundary),
            "parametric_radial_check_mode": str(op.parametric_radial_check_mode),
            "aniso_algorithm": str(op.aniso_algorithm),
            "aniso_engrave_depth_mm": float(op.aniso_engrave_depth_mm),
            "aniso_depth_mod_mm": float(op.aniso_depth_mod_mm),
            "aniso_region_mask": str(op.aniso_region_mask),
            "aniso_field_threshold": float(op.aniso_field_threshold),
            "aniso_skip_dark_bg": bool(op.aniso_skip_dark_bg),
            "aniso_dark_threshold": float(op.aniso_dark_threshold),
            "aniso_clearance_mm": float(op.aniso_clearance_mm),
            "aniso_source": str(op.aniso_source),
            "aniso_preset": str(op.aniso_preset),
            "aniso_preset_freq": float(op.aniso_preset_freq),
            "aniso_image_filename": op.aniso_image_filename,
            "aniso_mapping_mode": op.aniso_mapping_mode,
            "aniso_light_azimuth_deg": (
                float(op.aniso_light_azimuth_deg) if op.aniso_light_azimuth_deg is not None else None
            ),
            "aniso_stitch_tol_mm": float(op.aniso_stitch_tol_mm),
            "aniso_drape_on_relief": bool(op.aniso_drape_on_relief),
        },
        "tool": {
            "tool_type": tool.tool_type.value,
            "spring_loaded": bool(tool.spring_loaded),
            "diameter": float(tool.diameter),
            "tip_diameter": float(tool.tip_diameter),
            "included_angle_deg": float(tool.included_angle_deg),
            "flute_length": float(tool.flute_length),
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _slugify_project_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return slug or "coincam_project"


def _migrate_project_face_top(project: CoinProject) -> bool:
    migrated = False
    for prefix, ops_list, side_setup in (
        ("obv", project.operations_obverse, project.obverse),
        ("rev", project.operations_reverse, project.reverse),
    ):
        if not any(o.strategy == StrategyType.FACE_TOP for o in ops_list):
            face_op = build_default_operations(prefix)[0]
            face_op.enabled = side_setup.face_depth > 1e-4
            ops_list.insert(0, face_op)
            migrated = True
    return migrated


def _pick_default_chamfer_tool_id(tools: List[ToolDefinition]) -> str:
    by_id = {t.id: t for t in tools}
    if "t18_chamfer_010_90deg" in by_id:
        return "t18_chamfer_010_90deg"
    for t in tools:
        if infer_tool_category(t) == ToolCategory.CHAMFER:
            return t.id
    for t in tools:
        if t.tool_type == ToolType.V_ENGRAVE:
            return t.id
    return tools[0].id if tools else "t18_chamfer_010_90deg"


def _migrate_project_chamfer_rim(project: CoinProject) -> bool:
    migrated = False
    tool_id = _pick_default_chamfer_tool_id(project.tools)
    for prefix, ops_list in (
        ("obv", project.operations_obverse),
        ("rev", project.operations_reverse),
    ):
        if not any(o.strategy == StrategyType.CHAMFER_RIM for o in ops_list):
            chamfer_op = build_default_operations(prefix)[-1]
            chamfer_op.enabled = False
            chamfer_op.tool_id = tool_id
            existing_ids = {o.id for o in ops_list}
            if chamfer_op.id in existing_ids:
                idx = 1
                while f"{chamfer_op.id}_{idx}" in existing_ids:
                    idx += 1
                chamfer_op.id = f"{chamfer_op.id}_{idx}"
            ops_list.append(chamfer_op)
            migrated = True
    return migrated


def _ops_equal_ignoring_id(ops_a: List[OperationParams], ops_b: List[OperationParams]) -> bool:
    if len(ops_a) != len(ops_b):
        return False
    return [o.model_dump(exclude={"id"}) for o in ops_a] == [
        o.model_dump(exclude={"id"}) for o in ops_b
    ]


def _is_untouched_default_reverse_ops(project: CoinProject) -> bool:
    rev_ops = project.operations_reverse
    base_defaults = build_default_operations("rev")
    if _ops_equal_ignoring_id(rev_ops, base_defaults):
        return True

    chamfer_tool_id = _pick_default_chamfer_tool_id(project.tools)
    face_enabled_by_depth = float(project.reverse.face_depth) > 1e-4
    for face_flag in {False, face_enabled_by_depth}:
        for ch_tid in {"t18_chamfer_010_90deg", chamfer_tool_id}:
            cand = [op.model_copy(deep=True) for op in base_defaults]
            for op in cand:
                if op.strategy == StrategyType.FACE_TOP:
                    op.enabled = face_flag
                elif op.strategy == StrategyType.CHAMFER_RIM:
                    op.tool_id = ch_tid
            if _ops_equal_ignoring_id(rev_ops, cand):
                return True
    return False


def _migrate_project_sync_operations(
    project: CoinProject, raw_data: Optional[Dict] = None
) -> bool:
    """
    Upgrade legacy pre-`sync_operations` projects:
    - If `"sync_operations"` was absent in raw JSON:
      - When `operations_reverse` is untouched default OR already matches `operations_obverse`
        (ignoring side ID prefixes), set `sync_operations = True` and mirror `operations_obverse`
        onto `operations_reverse` with normalized `obv_*` / `rev_*` IDs.
      - Otherwise (both sides had distinct custom edits), preserve `sync_operations = False`
        so custom Reverse work is never silently overwritten.
    """
    if not isinstance(raw_data, dict) or "sync_operations" in raw_data:
        return False

    cloned_rev_from_obv = clone_operations_for_side(
        project.operations_obverse,
        "reverse",
        project.reverse,
        project.sync_common_relief,
    )
    rev_matches_obv = _ops_equal_ignoring_id(
        project.operations_reverse, project.operations_obverse
    ) or _ops_equal_ignoring_id(project.operations_reverse, cloned_rev_from_obv)

    if rev_matches_obv or _is_untouched_default_reverse_ops(project):
        project.sync_operations = True
        project.operations_obverse = clone_operations_for_side(
            project.operations_obverse, "obverse"
        )
        project.operations_reverse = clone_operations_for_side(
            project.operations_obverse,
            "reverse",
            project.reverse,
            project.sync_common_relief,
        )
    else:
        project.sync_operations = False

    return True


def _is_test_environment() -> bool:
    return (
        os.environ.get("TESTING", "").strip().lower() in ("1", "true", "yes")
        or os.environ.get("COINCAM_TESTING", "").strip().lower() in ("1", "true", "yes")
        or ("pytest" in sys.modules)
        or ("PYTEST_CURRENT_TEST" in os.environ)
    )


def _next_free_tool_number(used_numbers: set[int], preferred: int = 1) -> int:
    if 1 <= preferred <= 99 and preferred not in used_numbers:
        return preferred
    for cand in range(1, 100):
        if cand not in used_numbers:
            return cand
    return 99


def merge_tools_with_library(
    primary_tools: List[ToolDefinition],
    secondary_tools: List[ToolDefinition],
    enrich_missing_presets_from: Optional[Dict[str, ToolDefinition]] = None,
) -> List[ToolDefinition]:
    """
    Merge two tool lists without duplicate IDs:
    - Keeps every tool in `primary_tools` first (preserving exact geometry & presets; optionally
      populating `material_presets` if empty on legacy tools).
    - Appends any extra tools from `secondary_tools` not already present by `id`, reassigning
      `tool_number` only when needed to avoid slot collisions.
    """
    merged: List[ToolDefinition] = []
    seen_ids: set[str] = set()
    used_nums: set[int] = set()

    for t in primary_tools:
        if t.id in seen_ids:
            continue
        tc = t.model_copy(deep=True)
        if (
            enrich_missing_presets_from
            and not tc.material_presets
            and tc.id in enrich_missing_presets_from
            and enrich_missing_presets_from[tc.id].material_presets
        ):
            tc.material_presets = {
                k: v.model_copy(deep=True)
                for k, v in enrich_missing_presets_from[tc.id].material_presets.items()
            }
        tc.category = infer_tool_category(tc)
        seen_ids.add(tc.id)
        used_nums.add(tc.tool_number)
        merged.append(tc)

    for st in secondary_tools:
        if st.id in seen_ids:
            continue
        sc = st.model_copy(deep=True)
        sc.category = infer_tool_category(sc)
        if sc.tool_number in used_nums:
            sc.tool_number = _next_free_tool_number(used_nums, sc.tool_number)
        seen_ids.add(sc.id)
        used_nums.add(sc.tool_number)
        merged.append(sc)

    return merged


def _upgrade_legacy_project_tools(project_tools: List[ToolDefinition]) -> List[ToolDefinition]:
    """
    First-run migration when `tools_library.json` does not exist yet:
    - Upgrades legacy default tools that lacked `material_presets` to official Makera Z1 metal
      specs and `material_presets`.
    - Preserves any custom user-added tools (and any default tool already carrying `material_presets`).
    - Appends all newly added Makera Wiki metal bits.
    """
    defaults = build_default_tools()
    default_map = {d.id: d for d in defaults}

    upgraded_primary: List[ToolDefinition] = []
    for t in project_tools:
        if t.id in default_map and not t.material_presets:
            repl = default_map[t.id].model_copy(deep=True)
            upgraded_primary.append(repl)
        else:
            tc = t.model_copy(deep=True)
            tc.category = infer_tool_category(tc)
            upgraded_primary.append(tc)

    return merge_tools_with_library(upgraded_primary, defaults, enrich_missing_presets_from=default_map)


def _ensure_builtin_aniso_tools(tools: List[ToolDefinition]) -> bool:
    """Non-destructively append built-in diamond drag tools if missing from a loaded project/library."""
    existing_ids = {t.id for t in tools}
    missing_ids = [tid for tid in ("diamond_drag_rigid", "diamond_drag_spring") if tid not in existing_ids]
    if not missing_ids:
        return False
    default_map = {d.id: d for d in build_default_tools()}
    used_nums = {t.tool_number for t in tools}
    added = False
    for tid in missing_ids:
        tmpl = default_map.get(tid)
        if tmpl is None:
            continue
        tc = tmpl.model_copy(deep=True)
        if tc.tool_number in used_nums:
            tc.tool_number = _next_free_tool_number(used_nums, tc.tool_number)
        used_nums.add(tc.tool_number)
        tools.append(tc)
        added = True
    return added


class WorkspaceSession:
    @staticmethod
    def _is_test_environment() -> bool:
        return _is_test_environment()

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        persist: Optional[bool] = None,
    ) -> None:
        env_cache = os.environ.get("COINCAM_CACHE_DIR", "").strip()
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
            self.persist = True if persist is None else bool(persist)
        elif env_cache:
            self.cache_dir = Path(env_cache)
            self.persist = True if persist is None else bool(persist)
        else:
            self.cache_dir = CACHE_DIR
            self.persist = (not _is_test_environment()) if persist is None else bool(persist)

        self._lock = threading.RLock()
        self.project: CoinProject = build_default_project()
        self.active_project_id: Optional[str] = self.project.project_id
        _ensure_tool_categories(self.project.tools)
        self._global_tools: List[ToolDefinition] = [t.model_copy(deep=True) for t in self.project.tools]
        self.assets: Dict[str, UploadedAsset] = {}
        self.overlay_images: Dict[str, UploadedOverlayImage] = {}
        self.aniso_images: Dict[str, UploadedOverlayImage] = {}
        self._library_assets_dirty: bool = False
        self.cached_results: Dict[str, List[OperationResult]] = {}
        self.cam_cache: Dict[str, SideCamCache] = {}
        self._gen_cancel_events: Dict[str, threading.Event] = {}
        self._path_opt_pending: Dict[Tuple[str, str, str], threading.Event] = {}
        self._path_opt_results: Dict[str, Dict[str, Dict[str, Any]]] = {
            "obverse": {},
            "reverse": {},
        }
        self.machine = MakeraZ1Connection()
        self._load_persisted_session()

    def register_gen_cancel_event(self, side: str) -> threading.Event:
        ev = threading.Event()
        with self._lock:
            prev = self._gen_cancel_events.get(side)
            if prev is not None:
                prev.set()
            self._gen_cancel_events[side] = ev
        return ev

    def clear_gen_cancel_event(self, side: str, ev: threading.Event) -> None:
        with self._lock:
            if self._gen_cancel_events.get(side) is ev:
                self._gen_cancel_events.pop(side, None)

    def is_gen_owner(self, side: str, ev: Optional[threading.Event]) -> bool:
        """Return True if `ev` is still the latest registered generation token for `side`."""
        if ev is None:
            return True
        with self._lock:
            return self._gen_cancel_events.get(side) is ev

    def is_gen_active(self, side: str, ev: Optional[threading.Event]) -> bool:
        """Return True if `ev` is still the latest generation token for `side` and not cancelled."""
        if ev is None:
            return True
        with self._lock:
            return (not ev.is_set()) and (self._gen_cancel_events.get(side) is ev)

    def cancel_generation(self, side: Optional[str] = None) -> bool:
        with self._lock:
            if side is None:
                for ev in self._gen_cancel_events.values():
                    ev.set()
            else:
                ev = self._gen_cancel_events.get(side)
                if ev is not None:
                    ev.set()
        if fn_relief.rust_has("func_cancel"):
            try:
                fn_relief._rs.func_cancel()
            except Exception:
                pass
        return True

    def cancel_path_opt(
        self,
        side: Optional[Literal["obverse", "reverse", "both"]] = None,
        keep_keys: Optional[set[Tuple[str, str, str]]] = None,
    ) -> None:
        with self._lock:
            target_sides = ("obverse", "reverse") if (side is None or side == "both") else (side,)
            for key, ev in list(self._path_opt_pending.items()):
                if key[0] in target_sides and (keep_keys is None or key not in keep_keys):
                    ev.set()
                    self._path_opt_pending.pop(key, None)
            for s in target_sides:
                if keep_keys is None:
                    self._path_opt_results[s] = {}
                else:
                    cur = self._path_opt_results.get(s, {})
                    self._path_opt_results[s] = {
                        op_id: entry
                        for op_id, entry in cur.items()
                        if (s, op_id, entry.get("step_sig")) in keep_keys
                    }

    def schedule_path_optimization(
        self,
        side: Literal["obverse", "reverse"],
        op_id: str,
        step_sig: str,
        result: OperationResult,
        force: bool = False,
    ) -> bool:
        if getattr(result, "opt_plan", None) is None:
            return False
        if (
            not force
            and WorkspaceSession._is_test_environment()
            and os.environ.get("COINCAM_ENABLE_BG_PATH_OPT", "").strip().lower() not in ("1", "true", "yes")
        ):
            return False
        try:
            from .path_optimizer import optimize_operation_result_deep
        except Exception:
            return False

        key = (side, op_id, step_sig)
        with self._lock:
            if key in self._path_opt_pending:
                return False
            existing = self._path_opt_results.get(side, {}).get(op_id)
            if existing is not None and existing.get("step_sig") == step_sig:
                return False
            # Cancel any older pending optimization for this (side, op_id)
            for old_key, old_ev in list(self._path_opt_pending.items()):
                if old_key[0] == side and old_key[1] == op_id and old_key != key:
                    old_ev.set()
                    self._path_opt_pending.pop(old_key, None)
            cancel_ev = threading.Event()
            self._path_opt_pending[key] = cancel_ev

        def _worker() -> None:
            try:
                out = optimize_operation_result_deep(
                    result,
                    cancel_event=cancel_ev,
                    time_budget_s=2.5,
                )
                if out is None or cancel_ev.is_set():
                    return
                new_res = out.get("result")
                if new_res is None:
                    return
                saved_rapid = float(out.get("saved_rapid_mm", 0.0))
                saved_time = float(out.get("saved_time_sec", 0.0))
                packed_paths = _pack_moves_for_client(new_res)
                with self._lock:
                    if cancel_ev.is_set():
                        return
                    cache = self.cam_cache.get(side)
                    if cache is None:
                        return
                    matched_step: Optional[CachedOpStep] = None
                    for st in cache.steps:
                        if st.op_id == op_id and st.step_sig == step_sig:
                            matched_step = st
                            break
                    if matched_step is None:
                        return
                    # Preserve display names if renamed while optimizing
                    new_res.stats.operation_name = matched_step.result.stats.operation_name
                    new_res.stats.tool_name = matched_step.result.stats.tool_name
                    stats_dict = dict(new_res.stats.__dict__)
                    # Swap in-place WITHOUT altering step_sig or stock_after
                    matched_step.result = new_res
                    matched_step.client_payload["stats"] = stats_dict
                    matched_step.client_payload["paths"] = packed_paths
                    cached_list = self.cached_results.get(side)
                    if cached_list is not None:
                        for ci, cr in enumerate(cached_list):
                            if cr.op_id == op_id:
                                cached_list[ci] = new_res
                                break
                    self._path_opt_results.setdefault(side, {})[op_id] = {
                        "step_sig": step_sig,
                        "saved_rapid_mm": round(saved_rapid, 2),
                        "saved_time_sec": round(saved_time, 2),
                        "stats": stats_dict,
                        "paths": packed_paths,
                    }
            except Exception:
                pass
            finally:
                with self._lock:
                    if self._path_opt_pending.get(key) is cancel_ev:
                        self._path_opt_pending.pop(key, None)

        threading.Thread(
            target=_worker,
            name=f"coincam-path-opt-{side}-{op_id}",
            daemon=True,
        ).start()
        return True

    def invalidate_side_cache(
        self, side: Optional[Literal["obverse", "reverse", "both"]] = None
    ) -> None:
        self.cancel_path_opt(side)
        if side is None or side == "both":
            self.cached_results.clear()
            self.cam_cache.clear()
        else:
            self.cached_results.pop(side, None)
            self.cam_cache.pop(side, None)

    @property
    def _persist(self) -> bool:
        return self.persist

    @_persist.setter
    def _persist(self, value: bool) -> None:
        self.persist = bool(value)

    def _effective_cache_dir(self) -> Optional[Path]:
        env_cache = os.environ.get("COINCAM_CACHE_DIR", "").strip()
        if env_cache and self.cache_dir == CACHE_DIR:
            return Path(env_cache)
        if not self.persist:
            return None
        if self.cache_dir == CACHE_DIR and not env_cache and _is_test_environment():
            return None
        return self.cache_dir

    def _tool_library_path(self) -> Optional[Path]:
        target_dir = self._effective_cache_dir()
        if target_dir is None:
            return None
        return target_dir / "tools_library.json"

    def _load_tool_library(self) -> Optional[List[ToolDefinition]]:
        lib_path = self._tool_library_path()
        if lib_path is None or not lib_path.exists():
            return None
        try:
            raw = json.loads(lib_path.read_text(encoding="utf-8"))
            items = raw.get("tools") if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return None
            parsed = [ToolDefinition.model_validate(item) for item in items]
            had_missing_cat = _ensure_tool_categories(parsed)
            had_missing_aniso = _ensure_builtin_aniso_tools(parsed)
            if parsed:
                self._global_tools = [t.model_copy(deep=True) for t in parsed]
                if had_missing_cat or had_missing_aniso:
                    self._save_tool_library(parsed)
            return parsed
        except Exception:
            return None

    def _save_tool_library(self, tools: Optional[List[ToolDefinition]] = None) -> None:
        with self._lock:
            src = self.project.tools if tools is None else tools
            _ensure_tool_categories(src)
            self._global_tools = [t.model_copy(deep=True) for t in src]
            lib_path = self._tool_library_path()
            if lib_path is None:
                return
            try:
                lib_path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "version": 1,
                    "tools": [t.model_dump(mode="json") for t in src],
                }
                lib_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception:
                pass

    def get_library_tools(self) -> List[ToolDefinition]:
        disk_tools = self._load_tool_library()
        if disk_tools is not None and len(disk_tools) > 0:
            return disk_tools
        copied = [t.model_copy(deep=True) for t in self._global_tools]
        _ensure_tool_categories(copied)
        return copied

    def _save_persisted_session(
        self, sync_tools_library: bool = True, sync_assets: bool = True
    ) -> None:
        with self._lock:
            if sync_assets:
                self._library_assets_dirty = True
            _ensure_tool_categories(self.project.tools)
            if sync_tools_library:
                self._save_tool_library(self.project.tools)
            target_dir = self._effective_cache_dir()
            if target_dir is None:
                return
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "project.json").write_text(
                    self.project.model_dump_json(indent=2), encoding="utf-8"
                )
                meta_path = target_dir / "assets_meta.json"
                if sync_assets or (self.assets and not meta_path.exists()):
                    meta = {}
                    for side in ("obverse", "reverse"):
                        asset = self.assets.get(side)
                        bin_name = f"asset_{side}.bin"
                        bin_path = target_dir / bin_name
                        if asset is not None:
                            bin_path.write_bytes(asset.raw_bytes)
                            meta[side] = {
                                "kind": asset.kind,
                                "filename": asset.filename,
                                "shared_two_sided": asset.shared_two_sided,
                                "bin_name": bin_name,
                            }
                        elif bin_path.exists():
                            bin_path.unlink()
                    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                ov_meta_path = target_dir / "overlay_images_meta.json"
                if sync_assets or (self.overlay_images and not ov_meta_path.exists()):
                    ov_meta = {}
                    written_bins = set()
                    for ov_key, ov_entry in self.overlay_images.items():
                        safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", ov_key)
                        ov_bin_name = f"overlay_image_{safe_key}.bin"
                        ov_bin_path = target_dir / ov_bin_name
                        ov_bin_path.write_bytes(ov_entry.raw_bytes)
                        written_bins.add(ov_bin_name)
                        ov_meta[ov_key] = {
                            "filename": ov_entry.filename,
                            "bin_name": ov_bin_name,
                            "sha256": ov_entry.sha256,
                        }
                    for old_bin in target_dir.glob("overlay_image_*.bin"):
                        if old_bin.name not in written_bins:
                            old_bin.unlink()
                    if ov_meta or ov_meta_path.exists():
                        ov_meta_path.write_text(json.dumps(ov_meta, indent=2), encoding="utf-8")
                aniso_meta_path = target_dir / "aniso_images_meta.json"
                if sync_assets or (self.aniso_images and not aniso_meta_path.exists()):
                    aniso_meta = {}
                    written_aniso_bins = set()
                    for a_key, a_entry in self.aniso_images.items():
                        safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", a_key)
                        a_bin_name = f"aniso_image_{safe_key}.bin"
                        a_bin_path = target_dir / a_bin_name
                        a_bin_path.write_bytes(a_entry.raw_bytes)
                        written_aniso_bins.add(a_bin_name)
                        aniso_meta[a_key] = {
                            "filename": a_entry.filename,
                            "bin_name": a_bin_name,
                            "sha256": a_entry.sha256,
                        }
                    for old_bin in target_dir.glob("aniso_image_*.bin"):
                        if old_bin.name not in written_aniso_bins:
                            old_bin.unlink()
                    if aniso_meta or aniso_meta_path.exists():
                        aniso_meta_path.write_text(json.dumps(aniso_meta, indent=2), encoding="utf-8")
            except Exception:
                pass

    def _load_persisted_session(self) -> None:
        target_dir = self._effective_cache_dir()
        if target_dir is None:
            return
        try:
            migrated = False
            proj_path = target_dir / "project.json"
            has_proj_file = proj_path.exists()
            raw_proj_data: Optional[Dict] = None
            if has_proj_file:
                raw_proj_data = json.loads(proj_path.read_text(encoding="utf-8-sig"))
                self.project = CoinProject.model_validate(raw_proj_data)
                # Migrate persisted projects created before StrategyType.FACE_TOP existed
                if _migrate_project_face_top(self.project):
                    migrated = True
                    # Upgrade coarse legacy default grid_resolution (> 0.05mm) on pre-FACE_TOP projects
                    if self.project.blank.grid_resolution > 0.05:
                        self.project.blank.grid_resolution = 0.01

            lib_tools = self._load_tool_library()
            default_map = {d.id: d for d in build_default_tools()}
            if lib_tools is not None and len(lib_tools) > 0:
                if has_proj_file:
                    enrich_map = {**default_map, **{t.id: t for t in lib_tools}}
                    merged_tools = merge_tools_with_library(
                        self.project.tools, lib_tools, enrich_missing_presets_from=enrich_map
                    )
                    if merged_tools != self.project.tools:
                        self.project.tools = merged_tools
                        migrated = True
                    self._save_tool_library(self.project.tools)
                else:
                    op_ids = {
                        op.tool_id
                        for op in (*self.project.operations_obverse, *self.project.operations_reverse)
                    }
                    req_tools = [t for t in self.project.tools if t.id in op_ids]
                    self.project.tools = merge_tools_with_library(
                        lib_tools, req_tools, enrich_missing_presets_from=default_map
                    )
                    self._global_tools = [t.model_copy(deep=True) for t in self.project.tools]
            else:
                # First run before tools_library.json exists: upgrade legacy tools & add Makera Wiki library
                upgraded = _upgrade_legacy_project_tools(self.project.tools)
                if upgraded != self.project.tools:
                    self.project.tools = upgraded
                    migrated = True
                self._save_tool_library(self.project.tools)

            if _ensure_tool_categories(self.project.tools):
                migrated = True
            if _ensure_builtin_aniso_tools(self.project.tools):
                migrated = True
                self._save_tool_library(self.project.tools)
            if has_proj_file and _migrate_project_chamfer_rim(self.project):
                migrated = True
            if has_proj_file and _migrate_project_sync_operations(self.project, raw_proj_data):
                migrated = True

            meta_path = target_dir / "assets_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                for side, info in meta.items():
                    bin_file = target_dir / info["bin_name"]
                    if not bin_file.exists():
                        continue
                    raw = bin_file.read_bytes()
                    if info["kind"] == "mesh":
                        tris = parse_mesh_bytes(raw, info["filename"])
                        shared_flag = bool(info.get("shared_two_sided", False))
                        self.assets[side] = UploadedAsset(
                            kind="mesh",
                            filename=info["filename"],
                            shared_two_sided=shared_flag,
                            raw_bytes=raw,
                            parsed_tris=tris,
                        )
                        if side in ("obverse", "reverse") and shared_flag:
                            side_setup = self.project.obverse if side == "obverse" else self.project.reverse
                            if not side_setup.shared_two_sided:
                                side_setup.shared_two_sided = True
                                migrated = True
                    elif info["kind"] == "image":
                        img = decode_image_to_float_array(raw)
                        self.assets[side] = UploadedAsset(
                            kind="image",
                            filename=info["filename"],
                            shared_two_sided=False,
                            raw_bytes=raw,
                            decoded_img=img,
                        )
            ov_meta_path = target_dir / "overlay_images_meta.json"
            if ov_meta_path.exists():
                ov_meta = json.loads(ov_meta_path.read_text(encoding="utf-8"))
                for side, info in ov_meta.items():
                    ov_bin_file = target_dir / info["bin_name"]
                    if not ov_bin_file.exists():
                        continue
                    ov_raw = ov_bin_file.read_bytes()
                    ov_img = decode_image_to_float_array(ov_raw)
                    oh, ow = ov_img.shape
                    self.overlay_images[side] = UploadedOverlayImage(
                        filename=info.get("filename", "overlay.png"),
                        raw_bytes=ov_raw,
                        decoded_img=ov_img,
                        sha256=info.get("sha256") or hashlib.sha256(ov_raw).hexdigest(),
                        width=int(ow),
                        height=int(oh),
                    )
            aniso_meta_path = target_dir / "aniso_images_meta.json"
            if aniso_meta_path.exists():
                aniso_meta = json.loads(aniso_meta_path.read_text(encoding="utf-8"))
                for a_key, info in aniso_meta.items():
                    a_bin_file = target_dir / info["bin_name"]
                    if not a_bin_file.exists():
                        continue
                    a_raw = a_bin_file.read_bytes()
                    a_img = decode_image_to_float_array(a_raw)
                    ah, aw = a_img.shape
                    self.aniso_images[a_key] = UploadedOverlayImage(
                        filename=info.get("filename", "aniso.png"),
                        raw_bytes=a_raw,
                        decoded_img=a_img,
                        sha256=info.get("sha256") or hashlib.sha256(a_raw).hexdigest(),
                        width=int(aw),
                        height=int(ah),
                    )
            if migrated and has_proj_file:
                proj_path.write_text(self.project.model_dump_json(indent=2), encoding="utf-8")
            self.active_project_id = self.project.project_id
        except Exception:
            self.project = build_default_project()
            self.active_project_id = None
            self._global_tools = [t.model_copy(deep=True) for t in self.project.tools]
            self.assets = {}
            self.overlay_images = {}
            self.aniso_images = {}

    def get_asset_status(self) -> Dict[str, Dict]:
        status: Dict[str, Dict] = {}
        for side in ("obverse", "reverse"):
            setup = self.project.obverse if side == "obverse" else self.project.reverse
            asset = self.assets.get(side)
            if setup.source_type == "procedural":
                loaded = True
            elif setup.source_type == "function":
                loaded = not fn_relief.needs_client_raster(setup)
            elif setup.source_type == "mesh":
                loaded = bool(asset is not None and asset.kind == "mesh" and asset.parsed_tris is not None)
            elif setup.source_type == "heightmap":
                loaded = bool(asset is not None and asset.kind == "image" and asset.decoded_img is not None)
            else:
                loaded = side in self.assets
            ov_entry = self.overlay_images.get(side)
            prefix = f"{side}:"
            layer_imgs = {
                k[len(prefix):]: {
                    "loaded": True,
                    "filename": v.filename,
                    "width": v.width,
                    "height": v.height,
                }
                for k, v in self.overlay_images.items()
                if k.startswith(prefix)
            }
            status[side] = {
                "source_type": setup.source_type,
                "source_filename": setup.source_filename,
                "shared_two_sided": bool(setup.shared_two_sided),
                "loaded": loaded,
                "overlay_image_loaded": ov_entry is not None,
                "overlay_image_filename": ov_entry.filename if ov_entry is not None else setup.func_overlay_image_filename,
                "overlay_images": layer_imgs,
            }
        return status

    def _compute_base_norm_relief(
        self,
        side: Literal["obverse", "reverse"],
        grid: CoinGrid,
        proj: CoinProject,
    ) -> np.ndarray:
        setup = proj.obverse if side == "obverse" else proj.reverse
        if setup.source_type == "procedural":
            return generate_procedural_coin_relief(
                grid, side=side, flip_axis=proj.blank.flip_axis, setup=setup
            )
        if setup.source_type == "function":
            # Resolution-free: evaluated directly at this grid (preview / rough / CAM finish grid).
            return function_relief_result(grid, setup).norm
        asset = self.assets.get(side)
        if setup.source_type == "mesh":
            if asset is not None and asset.kind == "mesh" and asset.parsed_tris is not None:
                return mesh_to_normalized_relief(
                    asset.parsed_tris,
                    grid,
                    setup=setup,
                    extract_side=side,
                    flip_axis=proj.blank.flip_axis,
                    is_shared_two_sided_mesh=bool(asset.shared_two_sided or setup.shared_two_sided),
                )
            # Missing mesh asset (e.g. imported .json settings without embedded model):
            # keep setup intact so user can relocate the file without losing settings!
            return np.zeros(grid.shape, dtype=np.float32)
        if setup.source_type == "heightmap":
            if asset is not None and asset.kind == "image" and asset.decoded_img is not None:
                return sample_image_relief_transformed(asset.decoded_img, grid, setup=setup)
            return np.zeros(grid.shape, dtype=np.float32)
        return np.zeros(grid.shape, dtype=np.float32)

    def _side_overlay_images_map(self, side: Literal["obverse", "reverse"]) -> Dict[str, np.ndarray]:
        prefix = f"{side}:"
        return {
            k[len(prefix):]: v.decoded_img
            for k, v in self.overlay_images.items()
            if k.startswith(prefix)
        }

    def get_norm_relief(
        self,
        side: Literal["obverse", "reverse"],
        grid: CoinGrid,
        project: Optional[CoinProject] = None,
    ) -> np.ndarray:
        proj = project if project is not None else self.project
        setup = proj.obverse if side == "obverse" else proj.reverse
        norm = self._compute_base_norm_relief(side, grid, proj)

        if setup.has_active_overlays():
            # Apply base invert_z BEFORE compositing overlays so overlays are NOT inverted by base invert_z.
            # (build_target_surface_z skips invert_z when has_active_overlays() is True.)
            if setup.invert_z:
                norm = np.where(grid.cut_mask, np.float32(1.0) - norm, np.float32(0.0)).astype(np.float32)
            inner_diam = _effective_inner_coin_diameter(grid, setup)
            ov_entry = self.overlay_images.get(side)
            ov_img = ov_entry.decoded_img if ov_entry is not None else None
            ov_imgs = self._side_overlay_images_map(side)
            norm = fn_relief.apply_function_overlay(
                norm,
                grid,
                setup,
                proj.blank,
                inner_diam,
                overlay_image=ov_img,
                overlay_images=ov_imgs,
            )

        return norm


SESSION = WorkspaceSession()

_env_projects_dir = os.environ.get("COINCAM_PROJECTS_DIR", "").strip()
project_store = ProjectStore(Path(_env_projects_dir) if _env_projects_dir else PROJECTS_DIR)
if not _is_test_environment() or _env_projects_dir:
    try:
        _migrated_meta = project_store.migrate_cache_if_needed(SESSION.cache_dir)
        if _migrated_meta and not SESSION.active_project_id:
            SESSION.active_project_id = _migrated_meta["id"]
            SESSION.project.project_id = _migrated_meta["id"]
    except Exception:
        pass


def _encode_grid_f32(
    arr: np.ndarray,
    max_dim: int = 385,
    src_grid: Optional[CoinGrid] = None,
    bounds_grid: Optional[CoinGrid] = None,
) -> Tuple[str, int, int]:
    """Downsample 2D float32 array cleanly for fast WebGL transfer."""
    ny, nx = arr.shape
    if src_grid is not None and bounds_grid is not None:
        ny_b, nx_b = bounds_grid.shape
        w = min(nx_b, max_dim)
        h = min(ny_b, max_dim)
        dst_xs = np.linspace(float(bounds_grid.xs[0]), float(bounds_grid.xs[-1]), w, dtype=np.float32)
        dst_ys = np.linspace(float(bounds_grid.ys[0]), float(bounds_grid.ys[-1]), h, dtype=np.float32)
        if nx < w or ny < h:
            fx = (dst_xs - np.float32(src_grid.xs[0])) / np.float32(src_grid.dx)
            fy = (dst_ys - np.float32(src_grid.ys[0])) / np.float32(src_grid.dx)
            j0 = np.floor(fx).astype(np.int32)
            i0 = np.floor(fy).astype(np.int32)
            du = np.clip(fx - j0, 0.0, 1.0).astype(np.float32)
            dv = np.clip(fy - i0, 0.0, 1.0).astype(np.float32)
            j0c = np.clip(j0, 0, nx - 1)
            j1c = np.clip(j0 + 1, 0, nx - 1)
            i0c = np.clip(i0, 0, ny - 1)
            i1c = np.clip(i0 + 1, 0, ny - 1)
            row_i = (1.0 - du)[None, :] * arr[:, j0c] + du[None, :] * arr[:, j1c]
            sub = np.ascontiguousarray(
                (1.0 - dv)[:, None] * row_i[i0c, :] + dv[:, None] * row_i[i1c, :],
                dtype=np.float32,
            )
        else:
            jj = np.clip(np.round((dst_xs - float(src_grid.xs[0])) / float(src_grid.dx)).astype(np.int32), 0, nx - 1)
            ii = np.clip(np.round((dst_ys - float(src_grid.ys[0])) / float(src_grid.dx)).astype(np.int32), 0, ny - 1)
            sub = np.ascontiguousarray(arr[np.ix_(ii, jj)], dtype=np.float32)
    else:
        w = min(nx, max_dim)
        h = min(ny, max_dim)
        jj = np.round(np.linspace(0, nx - 1, w)).astype(np.int32)
        ii = np.round(np.linspace(0, ny - 1, h)).astype(np.int32)
        sub = np.ascontiguousarray(arr[np.ix_(ii, jj)], dtype=np.float32)
    b64 = base64.b64encode(sub.tobytes()).decode("ascii")
    return b64, sub.shape[1], sub.shape[0]


def _moves_to_cut_segments(moves: List[ToolpathMove]) -> np.ndarray:
    segs: List[Tuple[float, float, float, float, float, float]] = []
    for k in range(1, len(moves)):
        m0, m1 = moves[k - 1], moves[k]
        if m1.kind in ("cut", "plunge"):
            segs.append((m0.x, m0.y, m0.z, m1.x, m1.y, m1.z))
    if not segs:
        return np.zeros((0, 6), dtype=np.float32)
    return np.array(segs, dtype=np.float32)


def _reconstruct_stock_on_grid(
    cache_steps: List[CachedOpStep],
    up_to_idx: int,
    dst_grid: CoinGrid,
    run_ops: List[OperationParams],
    tool_map: Dict[str, ToolDefinition],
    is_canonical_fine: bool,
) -> np.ndarray:
    """
    Reconstruct exact sub-pixel continuous virtual stock directly on `dst_grid`
    from cached prior steps (stamping intermediate coarse roughing toolpaths directly
    onto `dst_grid` so zero 0.04 mm coarse-grid pixel staircases ever contaminate `fine_grid`).
    """
    start_m = 0
    stock: Optional[np.ndarray] = None
    for k in range(up_to_idx - 1, -1, -1):
        st = cache_steps[k]
        if st.op_grid.shape == dst_grid.shape and abs(st.op_grid.dx - dst_grid.dx) <= 1e-7:
            stock = st.stock_after.copy()
            start_m = k + 1
            break
        if is_canonical_fine and st.fine_stock_after is not None and st.fine_stock_after.shape == dst_grid.shape:
            stock = st.fine_stock_after.copy()
            start_m = k + 1
            break

    if stock is None:
        stock = np.zeros(dst_grid.shape, dtype=np.float32)
        start_m = 0

    for m in range(start_m, up_to_idx):
        st = cache_steps[m]
        st_tool = st.tool if st.tool is not None else tool_map[run_ops[m].tool_id]
        st_strat = st.strategy if st.strategy is not None else run_ops[m].strategy
        if st.result.move_xyz is not None and st.result.move_kind is not None:
            seg_arr = extract_cut_plunge_segments_soa(st.result.move_xyz, st.result.move_kind)
        else:
            seg_arr = _moves_to_cut_segments(st.result.moves)
        if seg_arr.shape[0] > 0:
            prev_blank_out = stock[~dst_grid.blank_mask].copy() if st_strat == StrategyType.CHAMFER_RIM else None
            stamp_toolpath_into_stock(stock, seg_arr, dst_grid, tool=st_tool)
            if prev_blank_out is not None:
                stock[~dst_grid.blank_mask] = prev_blank_out
        if is_canonical_fine:
            st.fine_stock_after = stock.copy()

    return stock


def _resample_grid_bilinear(src_z: np.ndarray, src_grid: CoinGrid, dst_grid: CoinGrid) -> np.ndarray:
    """Fast separable 2D bilinear resampling between concentric coin grids of different resolutions."""
    if src_z.shape == dst_grid.shape and abs(src_grid.dx - dst_grid.dx) < 1e-7:
        return src_z.copy()

    ny_s, nx_s = src_z.shape
    fx = (dst_grid.xs - np.float32(src_grid.xs[0])) / np.float32(src_grid.dx)
    fy = (dst_grid.ys - np.float32(src_grid.ys[0])) / np.float32(src_grid.dx)

    j0 = np.floor(fx).astype(np.int32)
    i0 = np.floor(fy).astype(np.int32)
    du = np.clip(fx - j0, 0.0, 1.0).astype(np.float32)
    dv = np.clip(fy - i0, 0.0, 1.0).astype(np.float32)

    j0c = np.clip(j0, 0, nx_s - 1)
    j1c = np.clip(j0 + 1, 0, nx_s - 1)
    i0c = np.clip(i0, 0, ny_s - 1)
    i1c = np.clip(i0 + 1, 0, ny_s - 1)

    # Separable pass 1 (X) then pass 2 (Y) — avoids large intermediate meshgrid allocations
    row_interp = (1.0 - du)[None, :] * src_z[:, j0c] + du[None, :] * src_z[:, j1c]
    out = (1.0 - dv)[:, None] * row_interp[i0c, :] + dv[:, None] * row_interp[i1c, :]
    return out.astype(np.float32)


def _pack_moves_for_client(op_res: OperationResult) -> Dict:
    if (
        op_res.move_xyz is not None
        and op_res.move_kind is not None
        and op_res.move_role is not None
    ):
        cut_arr, pre_arr, rapid_arr, ov_arr = pack_moves_soa_with_overload(
            op_res.move_xyz, op_res.move_kind, op_res.move_role
        )

        def arr_to_b64(arr: np.ndarray) -> str:
            if arr.shape[0] == 0:
                return ""
            return base64.b64encode(memoryview(arr)).decode("ascii")

        return {
            "cut_b64": arr_to_b64(cut_arr),
            "cut_seg_count": int(cut_arr.shape[0]),
            "prerelief_b64": arr_to_b64(pre_arr),
            "prerelief_seg_count": int(pre_arr.shape[0]),
            "rapid_b64": arr_to_b64(rapid_arr),
            "rapid_seg_count": int(rapid_arr.shape[0]),
            "overload_b64": arr_to_b64(ov_arr),
            "overload_seg_count": int(ov_arr.shape[0]),
        }

    cut_segs: List[float] = []
    pre_segs: List[float] = []
    rapid_segs: List[float] = []
    overload_segs: List[float] = []

    moves = op_res.moves
    for k in range(1, len(moves)):
        m0, m1 = moves[k - 1], moves[k]
        coords = (m0.x, m0.y, m0.z, m1.x, m1.y, m1.z)
        if m1.kind == "cut":
            if m1.role == "pre_relief":
                pre_segs.extend(coords)
            elif m1.role == "overload":
                overload_segs.extend(coords)
            else:
                cut_segs.extend(coords)
        else:
            rapid_segs.extend(coords)

    def to_b64(vals: List[float]) -> str:
        if not vals:
            return ""
        return base64.b64encode(np.array(vals, dtype=np.float32).tobytes()).decode("ascii")

    return {
        "cut_b64": to_b64(cut_segs),
        "cut_seg_count": len(cut_segs) // 6,
        "prerelief_b64": to_b64(pre_segs),
        "prerelief_seg_count": len(pre_segs) // 6,
        "rapid_b64": to_b64(rapid_segs),
        "rapid_seg_count": len(rapid_segs) // 6,
        "overload_b64": to_b64(overload_segs),
        "overload_seg_count": len(overload_segs) // 6,
    }


app = FastAPI(title="CoinCAM for Makera Z1", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_caching(request, call_next):
    response = await call_next(request)
    if request.url.path in ("/", "/rotary", "/rotary/") or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.get("/api/project")
def get_project() -> CoinProject:
    with SESSION._lock:
        _ensure_tool_categories(SESSION.project.tools)
        return SESSION.project


@app.post("/api/project")
def update_project(project: CoinProject) -> CoinProject:
    with SESSION._lock:
        if (
            SESSION.active_project_id is not None
            and project.project_id is not None
            and project.project_id != SESSION.active_project_id
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Stale project update rejected: payload project_id={project.project_id!r} "
                    f"does not match active_project_id={SESSION.active_project_id!r}."
                ),
            )
        _ensure_tool_categories(project.tools)
        if project.project_id is None and SESSION.active_project_id is not None:
            project.project_id = SESSION.active_project_id
        elif project.project_id is not None:
            SESSION.active_project_id = project.project_id
        SESSION.project = project
        SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
        _auto_sync_active_library_project_locked()
        return SESSION.project


class ToolsPayload(BaseModel):
    tools: List[ToolDefinition]


@app.get("/api/tools")
def get_tools() -> Dict:
    with SESSION._lock:
        _ensure_tool_categories(SESSION.project.tools)
        return {"tools": [t.model_dump() for t in SESSION.project.tools]}


@app.post("/api/tools")
def update_tools(payload: ToolsPayload) -> Dict:
    if not payload.tools:
        raise HTTPException(status_code=400, detail="Tool library must contain at least one tool.")
    next_tools = [t.model_copy(deep=True) for t in payload.tools]
    _ensure_tool_categories(next_tools)
    with SESSION._lock:
        SESSION.project.tools = next_tools
        SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
        return {
            "ok": True,
            "tools": [t.model_dump() for t in SESSION.project.tools],
            "project": SESSION.project.model_dump(),
        }


@app.post("/api/tools/reset-defaults")
def reset_default_tools(mode: Literal["merge", "replace"] = Query("merge")) -> Dict:
    defaults = build_default_tools()
    default_ids = {d.id for d in defaults}

    with SESSION._lock:
        if mode == "merge":
            custom_tools = [t for t in SESSION.project.tools if t.id not in default_ids]
            next_tools = merge_tools_with_library(defaults, custom_tools)
        else:
            referenced_ids = {
                op.tool_id
                for op in (*SESSION.project.operations_obverse, *SESSION.project.operations_reverse)
            }
            retained_custom = [
                t for t in SESSION.project.tools if (t.id not in default_ids) and (t.id in referenced_ids)
            ]
            next_tools = merge_tools_with_library(defaults, retained_custom)

        SESSION.project.tools = next_tools
        SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
        return {
            "ok": True,
            "tools": [t.model_dump() for t in SESSION.project.tools],
            "project": SESSION.project.model_dump(),
        }


@app.get("/api/asset-status")
def get_asset_status_endpoint() -> Dict[str, Dict]:
    return SESSION.get_asset_status()


class ExportProjectRequest(BaseModel):
    project: CoinProject
    include_models: bool = False


@app.post("/api/project/export")
def export_project(req: ExportProjectRequest) -> Response:
    with SESSION._lock:
        lib_tools = SESSION.get_library_tools()
        SESSION.project = req.project.model_copy(deep=True)
        SESSION.project.tools = merge_tools_with_library(req.project.tools, lib_tools)
        SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
        project_json = SESSION.project.model_dump_json(indent=2)

    slug = _slugify_project_name(req.project.name)

    if not req.include_models:
        return Response(
            content=project_json.encode("utf-8"),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{slug}.coincam.json"'},
        )

    buf = io.BytesIO()
    manifest: Dict[str, Dict] = {}
    written_files: Dict[str, bytes] = {}

    obv_setup = req.project.obverse
    rev_setup = req.project.reverse
    obv_asset = SESSION.assets.get("obverse")
    rev_asset = SESSION.assets.get("reverse")

    def _asset_matches_setup(asset: Optional[UploadedAsset], setup: SideReliefSetup) -> bool:
        if asset is None or setup.source_type == "procedural":
            return False
        if setup.source_type == "mesh":
            return asset.kind == "mesh"
        if setup.source_type == "heightmap":
            return asset.kind == "image"
        return False

    def _ext_for_asset(asset: UploadedAsset) -> str:
        raw_ext = asset.filename.lower().rsplit(".", 1)[-1] if "." in asset.filename else ""
        clean_ext = re.sub(r"[^a-z0-9]", "", raw_ext)
        if clean_ext:
            return clean_ext
        return "stl" if asset.kind == "mesh" else "png"

    obv_valid = _asset_matches_setup(obv_asset, obv_setup)
    rev_valid = _asset_matches_setup(rev_asset, rev_setup)

    shared_same_bytes = bool(
        obv_valid
        and rev_valid
        and obv_asset is not None
        and rev_asset is not None
        and (
            obv_asset.shared_two_sided
            or rev_asset.shared_two_sided
            or obv_setup.shared_two_sided
            or rev_setup.shared_two_sided
        )
        and obv_asset.raw_bytes == rev_asset.raw_bytes
    )

    if obv_valid and obv_asset is not None:
        front_arc = f"front_model.{_ext_for_asset(obv_asset)}"
        written_files[front_arc] = obv_asset.raw_bytes
        manifest["obverse"] = {
            "archive_filename": front_arc,
            "original_filename": obv_asset.filename,
            "kind": obv_asset.kind,
            "shared_two_sided": bool(obv_asset.shared_two_sided or obv_setup.shared_two_sided),
        }
        if shared_same_bytes and rev_asset is not None:
            manifest["reverse"] = {
                "archive_filename": front_arc,
                "original_filename": rev_asset.filename,
                "kind": rev_asset.kind,
                "shared_two_sided": bool(rev_asset.shared_two_sided or rev_setup.shared_two_sided),
            }

    if rev_valid and rev_asset is not None and "reverse" not in manifest:
        back_arc = f"back_model.{_ext_for_asset(rev_asset)}"
        written_files[back_arc] = rev_asset.raw_bytes
        manifest["reverse"] = {
            "archive_filename": back_arc,
            "original_filename": rev_asset.filename,
            "kind": rev_asset.kind,
            "shared_two_sided": bool(rev_asset.shared_two_sided or rev_setup.shared_two_sided),
        }

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", project_json)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        for arc_name, raw_bytes in written_files.items():
            zf.writestr(arc_name, raw_bytes)

    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slug}.coincam.zip"'},
    )


@app.post("/api/project/import")
async def import_project(file: UploadFile = File(...)) -> Dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded project file is empty.")
    fname = (file.filename or "").strip().lower()
    is_zip = fname.endswith(".zip") or zipfile.is_zipfile(io.BytesIO(raw))

    if is_zip:
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names = zf.namelist()
                if "project.json" not in names:
                    raise HTTPException(status_code=400, detail="Archive is missing project.json.")
                proj_data = json.loads(zf.read("project.json").decode("utf-8-sig"))
                if (
                    isinstance(proj_data, dict)
                    and "project" in proj_data
                    and isinstance(proj_data["project"], dict)
                    and "blank" not in proj_data
                ):
                    proj_data = proj_data["project"]
                proj = CoinProject.model_validate(proj_data)
                _migrate_project_face_top(proj)

                manifest: Dict = {}
                if "manifest.json" in names:
                    raw_manifest = json.loads(zf.read("manifest.json").decode("utf-8-sig"))
                    if isinstance(raw_manifest, dict):
                        manifest = raw_manifest

                parsed_cache: Dict[Tuple[str, str], UploadedAsset] = {}
                new_assets: Dict[str, UploadedAsset] = {}

                for side in ("obverse", "reverse"):
                    setup = proj.obverse if side == "obverse" else proj.reverse
                    if setup.source_type in ("procedural", "function"):
                        continue

                    entry = manifest.get(side)
                    arc_name: Optional[str] = None
                    orig_fname: Optional[str] = None
                    kind: Optional[str] = None
                    shared_flag = bool(setup.shared_two_sided)

                    if isinstance(entry, dict):
                        arc_name = entry.get("archive_filename") or entry.get("file")
                        orig_fname = entry.get("original_filename")
                        kind = entry.get("kind")
                        if "shared_two_sided" in entry:
                            shared_flag = bool(entry["shared_two_sided"])
                    elif isinstance(entry, str):
                        arc_name = entry

                    if not arc_name:
                        prefix = "front_model." if side == "obverse" else "back_model."
                        matches = [n for n in names if Path(n).name.lower().startswith(prefix)]
                        if not matches and side == "reverse" and shared_flag:
                            matches = [n for n in names if Path(n).name.lower().startswith("front_model.")]
                        if matches:
                            arc_name = matches[0]

                    if not arc_name or arc_name not in names:
                        continue

                    effective_orig = orig_fname or setup.source_filename or Path(arc_name).name
                    if kind not in ("mesh", "image"):
                        kind = "mesh" if setup.source_type == "mesh" else "image"

                    cache_key = (arc_name, kind)
                    if cache_key in parsed_cache:
                        cached = parsed_cache[cache_key]
                        new_assets[side] = UploadedAsset(
                            kind=cached.kind,
                            filename=effective_orig,
                            shared_two_sided=shared_flag if kind == "mesh" else False,
                            raw_bytes=cached.raw_bytes,
                            parsed_tris=cached.parsed_tris,
                            decoded_img=cached.decoded_img,
                        )
                    else:
                        model_bytes = zf.read(arc_name)
                        if kind == "mesh":
                            parse_hint = (
                                effective_orig
                                if effective_orig.lower().endswith((".stl", ".obj"))
                                else arc_name
                            )
                            tris = parse_mesh_bytes(model_bytes, parse_hint)
                            loaded_asset = UploadedAsset(
                                kind="mesh",
                                filename=effective_orig,
                                shared_two_sided=shared_flag,
                                raw_bytes=model_bytes,
                                parsed_tris=tris,
                            )
                        else:
                            img = decode_image_to_float_array(model_bytes)
                            loaded_asset = UploadedAsset(
                                kind="image",
                                filename=effective_orig,
                                shared_two_sided=False,
                                raw_bytes=model_bytes,
                                decoded_img=img,
                            )
                        parsed_cache[cache_key] = loaded_asset
                        new_assets[side] = loaded_asset

                    if not setup.source_filename:
                        setup.source_filename = effective_orig
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to import project archive: {exc}") from exc

        with SESSION._lock:
            lib_tools = SESSION.get_library_tools()
            default_map = {d.id: d for d in build_default_tools()}
            enrich_map = {**default_map, **{t.id: t for t in lib_tools}}
            proj.tools = merge_tools_with_library(proj.tools, lib_tools, enrich_missing_presets_from=enrich_map)
            _migrate_project_chamfer_rim(proj)
            _migrate_project_sync_operations(proj, proj_data)

            SESSION.project = proj
            SESSION.assets = new_assets
            SESSION.invalidate_side_cache("both")
            SESSION._save_persisted_session(sync_tools_library=True)
            return {
                "ok": True,
                "format": "zip",
                "project": SESSION.project.model_dump(),
                "asset_status": SESSION.get_asset_status(),
            }

    # JSON settings import
    try:
        data = json.loads(raw.decode("utf-8-sig"))
        if (
            isinstance(data, dict)
            and "project" in data
            and isinstance(data["project"], dict)
            and "blank" not in data
        ):
            data = data["project"]
        proj = CoinProject.model_validate(data)
        _migrate_project_face_top(proj)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse project JSON: {exc}") from exc

    with SESSION._lock:
        old_assets = dict(SESSION.assets)
        new_assets = {}
        for side in ("obverse", "reverse"):
            setup = proj.obverse if side == "obverse" else proj.reverse
            if setup.source_type in ("procedural", "function"):
                continue
            expected_kind: Literal["mesh", "image"] = "mesh" if setup.source_type == "mesh" else "image"
            opp_side = "reverse" if side == "obverse" else "obverse"
            matched: Optional[UploadedAsset] = None
            for cand in (old_assets.get(side), old_assets.get(opp_side)):
                if (
                    cand is not None
                    and cand.kind == expected_kind
                    and setup.source_filename
                    and cand.filename == setup.source_filename
                ):
                    matched = cand
                    break
            if matched is not None:
                new_assets[side] = UploadedAsset(
                    kind=matched.kind,
                    filename=matched.filename,
                    shared_two_sided=bool(setup.shared_two_sided) if matched.kind == "mesh" else False,
                    raw_bytes=matched.raw_bytes,
                    parsed_tris=matched.parsed_tris,
                    decoded_img=matched.decoded_img,
                )

        lib_tools = SESSION.get_library_tools()
        default_map = {d.id: d for d in build_default_tools()}
        enrich_map = {**default_map, **{t.id: t for t in lib_tools}}
        proj.tools = merge_tools_with_library(proj.tools, lib_tools, enrich_missing_presets_from=enrich_map)
        _migrate_project_chamfer_rim(proj)
        _migrate_project_sync_operations(proj, data)

        SESSION.project = proj
        SESSION.assets = new_assets
        SESSION.invalidate_side_cache("both")
        SESSION._save_persisted_session(sync_tools_library=True)
        return {
            "ok": True,
            "format": "json",
            "project": SESSION.project.model_dump(),
            "asset_status": SESSION.get_asset_status(),
        }


# ---------------------------------------------------------------------------
# Project Library & Templates Endpoints
# ---------------------------------------------------------------------------


DEFAULT_INITIAL_EXAMPLE_ID = "example_snowflake_sparkle"


def _hydrate_project_into_session(
    proj: CoinProject,
    assets_manifest: Dict[str, Any],
    session: Optional[WorkspaceSession] = None,
) -> None:
    """Load a project and its stored relief/overlay assets into active session and reset CAM caches."""
    target_session = SESSION if session is None else session
    _migrate_project_face_top(proj)
    new_assets: Dict[str, UploadedAsset] = {}
    for side, info in (assets_manifest.get("relief") or {}).items():
        if side not in ("obverse", "reverse") or not isinstance(info, dict):
            continue
        fpath_str = info.get("path")
        if not fpath_str:
            continue
        fpath = Path(fpath_str)
        if not fpath.exists() or not fpath.is_file():
            continue
        raw = fpath.read_bytes()
        kind = info.get("kind", "mesh")
        fname = info.get("filename") or fpath.name
        shared_flag = bool(info.get("shared_two_sided", False))
        if kind == "mesh":
            parse_hint = fname if fname.lower().endswith((".stl", ".obj")) else fpath.name
            tris = parse_mesh_bytes(raw, parse_hint)
            new_assets[side] = UploadedAsset(
                kind="mesh",
                filename=fname,
                shared_two_sided=shared_flag,
                raw_bytes=raw,
                parsed_tris=tris,
            )
        elif kind == "image":
            img = decode_image_to_float_array(raw)
            new_assets[side] = UploadedAsset(
                kind="image",
                filename=fname,
                shared_two_sided=False,
                raw_bytes=raw,
                decoded_img=img,
            )

    new_overlays: Dict[str, UploadedOverlayImage] = {}
    for ov_key, info in (assets_manifest.get("overlay_images") or {}).items():
        if not isinstance(info, dict):
            continue
        fpath_str = info.get("path")
        if not fpath_str:
            continue
        fpath = Path(fpath_str)
        if not fpath.exists() or not fpath.is_file():
            continue
        ov_raw = fpath.read_bytes()
        ov_img = decode_image_to_float_array(ov_raw)
        oh, ow = ov_img.shape
        new_overlays[str(ov_key)] = UploadedOverlayImage(
            filename=info.get("filename") or fpath.name,
            raw_bytes=ov_raw,
            decoded_img=ov_img,
            sha256=info.get("sha256") or hashlib.sha256(ov_raw).hexdigest(),
            width=int(ow),
            height=int(oh),
        )

    new_aniso: Dict[str, UploadedOverlayImage] = {}
    for a_key, info in (assets_manifest.get("aniso_images") or {}).items():
        if not isinstance(info, dict):
            continue
        fpath_str = info.get("path")
        if not fpath_str:
            continue
        fpath = Path(fpath_str)
        if not fpath.exists() or not fpath.is_file():
            continue
        a_raw = fpath.read_bytes()
        a_img = decode_image_to_float_array(a_raw)
        ah, aw = a_img.shape
        new_aniso[str(a_key)] = UploadedOverlayImage(
            filename=info.get("filename") or fpath.name,
            raw_bytes=a_raw,
            decoded_img=a_img,
            sha256=info.get("sha256") or hashlib.sha256(a_raw).hexdigest(),
            width=int(aw),
            height=int(ah),
        )

    with target_session._lock:
        lib_tools = target_session.get_library_tools()
        default_map = {d.id: d for d in build_default_tools()}
        enrich_map = {**default_map, **{t.id: t for t in lib_tools}}
        proj.tools = merge_tools_with_library(
            proj.tools, lib_tools, enrich_missing_presets_from=enrich_map
        )
        _ensure_tool_categories(proj.tools)
        _migrate_project_chamfer_rim(proj)

        target_session.project = proj
        target_session.active_project_id = proj.project_id
        target_session.assets = new_assets
        target_session.overlay_images = new_overlays
        target_session.aniso_images = new_aniso
        target_session.invalidate_side_cache("both")
        target_session._save_persisted_session(sync_tools_library=True, sync_assets=True)
        target_session._library_assets_dirty = False


def initialize_fresh_session_from_example(
    session: WorkspaceSession,
    store: ProjectStore,
    example_id: str = DEFAULT_INITIAL_EXAMPLE_ID,
) -> bool:
    """
    On fresh server startup (no persisted cache project.json AND no user projects in projects/),
    hydrate `session` with the default built-in showcase example.
    Existing users with cached sessions or saved projects are 100% unaffected.
    """
    if (session.cache_dir / "project.json").exists():
        return False
    try:
        if store.list_projects(include_examples=False):
            return False
        if not store.is_example_project(example_id):
            return False
        proj, assets_manifest = store.load_example_project(example_id)
        _hydrate_project_into_session(proj, assets_manifest, session=session)
        return True
    except Exception:
        return False


if not _is_test_environment() or _env_projects_dir:
    try:
        initialize_fresh_session_from_example(SESSION, project_store)
    except Exception:
        pass


def _collect_session_active_assets_locked() -> Dict[str, Any]:
    return {
        "relief": dict(SESSION.assets),
        "overlay_images": dict(SESSION.overlay_images),
        "aniso_images": dict(SESSION.aniso_images),
    }


def _auto_sync_active_library_project_locked(force_assets: bool = False) -> None:
    """Persist active non-template, non-example project edits (and dirty assets) back to `projects/<id>/`."""
    pid = SESSION.active_project_id
    if not pid or SESSION.project.is_template or SESSION.project.is_example:
        return
    if project_store.is_example_project(pid):
        return
    try:
        proj_dir = project_store._project_dir(pid)
    except ValueError:
        return
    if not (proj_dir / "project.json").exists():
        return
    meta_path = proj_dir / "meta.json"
    if meta_path.exists():
        try:
            disk_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            if isinstance(disk_meta, dict) and disk_meta.get("is_template"):
                return
        except Exception:
            pass
    need_assets = bool(force_assets or SESSION._library_assets_dirty)
    try:
        project_store.save_project(
            SESSION.project,
            project_id=pid,
            active_assets=_collect_session_active_assets_locked() if need_assets else None,
            is_template=False,
        )
        if need_assets:
            SESSION._library_assets_dirty = False
    except Exception:
        pass


class SaveProjectLibraryRequest(BaseModel):
    project: Optional[CoinProject] = None
    project_id: Optional[str] = None
    save_as: bool = False
    name: Optional[str] = None
    is_template: Optional[bool] = None
    template_description: Optional[str] = None
    folder: Optional[str] = None
    set_active: bool = True


class NewProjectLibraryRequest(BaseModel):
    name: str = "Untitled Coin"
    template_id: Optional[str] = None
    include_assets: bool = True
    folder: Optional[str] = None


class PatchProjectLibraryRequest(BaseModel):
    name: Optional[str] = None
    is_template: Optional[bool] = None
    template_description: Optional[str] = None
    folder: Optional[str] = None


class DuplicateProjectLibraryRequest(BaseModel):
    name: Optional[str] = None
    folder: Optional[str] = None


@app.get("/api/projects")
def list_library_projects() -> Dict[str, Any]:
    return {
        "projects": project_store.list_projects(),
        "folders": project_store.list_folders(),
        "active_project_id": SESSION.active_project_id,
    }


@app.post("/api/projects")
def save_library_project(req: SaveProjectLibraryRequest) -> Dict[str, Any]:
    with SESSION._lock:
        proj = (
            req.project.model_copy(deep=True)
            if req.project is not None
            else SESSION.project.model_copy(deep=True)
        )
        _ensure_tool_categories(proj.tools)
        if req.name is not None and req.name.strip():
            proj.name = req.name.strip()

        if req.save_as:
            target_id: Optional[str] = None
            proj.is_example = False
        else:
            target_id = req.project_id or proj.project_id or SESSION.active_project_id
            if (
                SESSION.active_project_id is not None
                and target_id is not None
                and target_id != SESSION.active_project_id
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Stale project save rejected: target project_id={target_id!r} "
                        f"does not match active_project_id={SESSION.active_project_id!r}."
                    ),
                )
            if target_id and project_store.is_example_project(target_id):
                raise HTTPException(
                    status_code=403,
                    detail=f"Built-in example {target_id!r} is read-only; use Save As to save a copy.",
                )

        active_assets = _collect_session_active_assets_locked()
        try:
            meta = project_store.save_project(
                proj,
                project_id=target_id,
                active_assets=active_assets,
                is_template=req.is_template,
                template_description=req.template_description,
                folder=req.folder,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.set_active:
            SESSION.project = proj
            SESSION.active_project_id = meta["id"]
            SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
            SESSION._library_assets_dirty = False

        return {
            "project": proj.model_dump(),
            "meta": meta,
            "active_project_id": SESSION.active_project_id,
        }


@app.post("/api/projects/new")
def new_library_project(req: NewProjectLibraryRequest) -> Dict[str, Any]:
    try:
        proj, assets_manifest, meta = project_store.create_from_template(
            template_id=req.template_id,
            name=req.name,
            include_assets=req.include_assets,
            default_project_factory=build_default_project,
            folder=req.folder,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _hydrate_project_into_session(proj, assets_manifest)
    return {
        "project": SESSION.project.model_dump(),
        "meta": meta,
        "asset_status": SESSION.get_asset_status(),
        "active_project_id": SESSION.active_project_id,
    }


@app.post("/api/projects/import")
async def import_library_project(
    file: UploadFile = File(...),
    open_after: bool = Form(True),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded project file is empty.")
    fname = (file.filename or "").strip().lower()
    is_zip = fname.endswith(".zip") or zipfile.is_zipfile(io.BytesIO(raw))

    relief_assets: Dict[str, Dict[str, Any]] = {}
    overlay_assets: Dict[str, Dict[str, Any]] = {}

    if is_zip:
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                names = zf.namelist()
                if "project.json" not in names:
                    raise HTTPException(status_code=400, detail="Archive is missing project.json.")
                proj_data = json.loads(zf.read("project.json").decode("utf-8-sig"))
                if (
                    isinstance(proj_data, dict)
                    and "project" in proj_data
                    and isinstance(proj_data["project"], dict)
                    and "blank" not in proj_data
                ):
                    proj_data = proj_data["project"]
                proj = CoinProject.model_validate(proj_data)
                _migrate_project_face_top(proj)

                manifest: Dict[str, Any] = {}
                if "manifest.json" in names:
                    raw_manifest = json.loads(zf.read("manifest.json").decode("utf-8-sig"))
                    if isinstance(raw_manifest, dict):
                        manifest = raw_manifest

                for side in ("obverse", "reverse"):
                    setup = proj.obverse if side == "obverse" else proj.reverse
                    if setup.source_type in ("procedural", "function"):
                        continue
                    entry = manifest.get(side)
                    arc_name: Optional[str] = None
                    orig_fname: Optional[str] = None
                    kind: Optional[str] = None
                    shared_flag = bool(setup.shared_two_sided)

                    if isinstance(entry, dict):
                        arc_name = entry.get("archive_filename") or entry.get("file")
                        orig_fname = entry.get("original_filename")
                        kind = entry.get("kind")
                        if "shared_two_sided" in entry:
                            shared_flag = bool(entry["shared_two_sided"])
                    elif isinstance(entry, str):
                        arc_name = entry

                    if not arc_name:
                        prefix = "front_model." if side == "obverse" else "back_model."
                        matches = [n for n in names if Path(n).name.lower().startswith(prefix)]
                        if not matches and side == "reverse" and shared_flag:
                            matches = [n for n in names if Path(n).name.lower().startswith("front_model.")]
                        if matches:
                            arc_name = matches[0]

                    if not arc_name or arc_name not in names:
                        continue

                    effective_orig = orig_fname or setup.source_filename or Path(arc_name).name
                    if kind not in ("mesh", "image"):
                        kind = "mesh" if setup.source_type == "mesh" else "image"

                    model_bytes = zf.read(arc_name)
                    relief_assets[side] = {
                        "kind": kind,
                        "filename": effective_orig,
                        "shared_two_sided": shared_flag if kind == "mesh" else False,
                        "raw_bytes": model_bytes,
                    }
                    if not setup.source_filename:
                        setup.source_filename = effective_orig
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to import project archive: {exc}") from exc
    else:
        try:
            proj_data = json.loads(raw.decode("utf-8-sig"))
            if (
                isinstance(proj_data, dict)
                and "project" in proj_data
                and isinstance(proj_data["project"], dict)
                and "blank" not in proj_data
            ):
                proj_data = proj_data["project"]
            proj = CoinProject.model_validate(proj_data)
            _migrate_project_face_top(proj)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse project JSON: {exc}") from exc

    with SESSION._lock:
        lib_tools = SESSION.get_library_tools()
        default_map = {d.id: d for d in build_default_tools()}
        enrich_map = {**default_map, **{t.id: t for t in lib_tools}}
        proj.tools = merge_tools_with_library(
            proj.tools, lib_tools, enrich_missing_presets_from=enrich_map
        )
        _migrate_project_chamfer_rim(proj)
        _migrate_project_sync_operations(proj, proj_data if isinstance(proj_data, dict) else None)

    meta = project_store.save_project(
        proj,
        project_id=None,
        active_assets={"relief": relief_assets, "overlay_images": overlay_assets},
    )
    loaded_proj, assets_manifest, loaded_meta = project_store.load_project(meta["id"])
    if open_after:
        _hydrate_project_into_session(loaded_proj, assets_manifest)
        resp_proj = SESSION.project.model_dump()
    else:
        resp_proj = loaded_proj.model_dump()

    return {
        "project": resp_proj,
        "meta": loaded_meta,
        "asset_status": SESSION.get_asset_status(),
        "active_project_id": SESSION.active_project_id,
    }


@app.get("/api/projects/export-library")
def export_projects_library() -> Response:
    zip_bytes = project_store.export_library_zip()
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="coincam_projects_backup.zip"'},
    )


@app.post("/api/projects/import-library")
async def import_projects_library(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded library archive is empty.")
    try:
        res = project_store.import_library_zip(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to import library archive: {exc}") from exc
    return {
        "imported_count": res["imported_count"],
        "projects": res["projects"],
    }


@app.post("/api/projects/{project_id}/open")
def open_library_project(project_id: str) -> Dict[str, Any]:
    try:
        if project_store.is_example_project(project_id):
            proj, assets_manifest = project_store.load_example_project(project_id)
            meta = project_store.get_example_meta(project_id) or {
                "id": project_id,
                "name": proj.name,
                "folder": proj.folder,
                "is_template": True,
                "is_example": True,
                "template_description": proj.template_description,
                "blank_diameter_mm": float(proj.blank.diameter),
                "source_types": {
                    "obverse": proj.obverse.source_type,
                    "reverse": proj.reverse.source_type,
                },
                "has_obverse_asset": "obverse" in (assets_manifest.get("relief") or {}),
                "has_reverse_asset": "reverse" in (assets_manifest.get("relief") or {}),
            }
        else:
            proj, assets_manifest, meta = project_store.load_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _hydrate_project_into_session(proj, assets_manifest)
    return {
        "project": SESSION.project.model_dump(),
        "meta": meta,
        "asset_status": SESSION.get_asset_status(),
        "active_project_id": SESSION.active_project_id,
    }


@app.patch("/api/projects/{project_id}")
def patch_library_project(project_id: str, req: PatchProjectLibraryRequest) -> Dict[str, Any]:
    try:
        proj, meta = project_store.update_meta(
            project_id,
            name=req.name,
            is_template=req.is_template,
            template_description=req.template_description,
            folder=req.folder,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with SESSION._lock:
        if SESSION.active_project_id == project_id:
            SESSION.project.name = proj.name
            SESSION.project.is_template = proj.is_template
            SESSION.project.template_description = proj.template_description
            SESSION.project.folder = proj.folder
            SESSION._save_persisted_session(sync_tools_library=False, sync_assets=False)

    return {
        "meta": meta,
        "project": proj.model_dump(),
    }


@app.post("/api/projects/{project_id}/duplicate")
def duplicate_library_project(
    project_id: str,
    req: Optional[DuplicateProjectLibraryRequest] = None,
) -> Dict[str, Any]:
    try:
        meta = project_store.duplicate_project(
            project_id,
            new_name=req.name if req is not None else None,
            folder=req.folder if req is not None else None,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"meta": meta}


@app.delete("/api/projects/{project_id}")
def delete_library_project(project_id: str) -> Dict[str, Any]:
    try:
        project_store.delete_project(project_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with SESSION._lock:
        if SESSION.active_project_id == project_id:
            SESSION.active_project_id = None
            SESSION.project.project_id = None
            SESSION._save_persisted_session(sync_tools_library=False, sync_assets=False)

    return {
        "deleted": project_id,
        "active_project_id": SESSION.active_project_id,
    }


class PreviewRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"


@app.post("/api/preview-relief")
def preview_relief(req: PreviewRequest) -> Dict:
    with SESSION._lock:
        _ensure_tool_categories(req.project.tools)
        is_stale_project = (
            SESSION.active_project_id is not None
            and req.project.project_id is not None
            and req.project.project_id != SESSION.active_project_id
        )
        if not is_stale_project:
            if req.project.project_id is None and SESSION.active_project_id is not None:
                req.project.project_id = SESSION.active_project_id
            SESSION.project = req.project
            SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
        asset_status = SESSION.get_asset_status()
    # Cap interactive preview grid spacing to >= 0.08mm so slider updates stay <50ms,
    # while /api/generate-toolpaths uses fine grid spacing (clamped only by MAX_GRID_SIDE).
    preview_res = max(float(req.project.blank.grid_resolution), 0.08)
    effective_cam_res = compute_effective_grid_resolution(
        req.project.blank.diameter, req.project.blank.grid_resolution
    )
    preview_blank = req.project.blank.model_copy(update={"grid_resolution": preview_res})
    grid = create_coin_grid(preview_blank)
    norm = SESSION.get_norm_relief(req.side, grid, project=req.project)
    side_setup = req.project.obverse if req.side == "obverse" else req.project.reverse
    target_z = build_target_surface_z(norm, grid, side_setup, overlay_images=SESSION._side_overlay_images_map(req.side))

    z_b64, w, h = _encode_grid_f32(target_z)
    # Also compute % of interior coin face covered by non-zero relief so UI can report model coverage!
    norm_sub = norm[grid.cut_mask]
    active_coverage_pct = round(100.0 * float((norm_sub > 0.02).mean()), 1) if norm_sub.size > 0 else 0.0

    return {
        "side": req.side,
        "grid_width": w,
        "grid_height": h,
        "x_min": float(grid.xs[0]),
        "x_max": float(grid.xs[-1]),
        "y_min": float(grid.ys[0]),
        "y_max": float(grid.ys[-1]),
        "blank_diameter": req.project.blank.diameter,
        "blank_thickness": req.project.blank.thickness,
        "cut_radius": grid.cut_radius,
        "cam_grid_resolution": float(req.project.blank.grid_resolution),
        "effective_cam_grid_resolution": round(effective_cam_res, 6),
        "preview_grid_resolution": round(preview_res, 4),
        "face_depth": float(side_setup.face_depth),
        "z_rim_top": round(-float(side_setup.face_depth), 4),
        "z_relief_top": round(-(float(side_setup.face_depth) + float(side_setup.top_offset)), 4),
        "z_bottom": round(-(float(side_setup.face_depth) + float(side_setup.top_offset) + float(side_setup.relief_depth)), 4),
        "target_z_b64": z_b64,
        "z_min": round(float(target_z[grid.cut_mask].min()), 4),
        "z_max": round(float(target_z[grid.cut_mask].max()), 4),
        "active_coverage_pct": active_coverage_pct,
        "asset_status": asset_status,
    }


@app.get("/api/preview/anisotropic-field/{side}")
def preview_anisotropic_field(
    side: Literal["obverse", "reverse"],
    op_id: Optional[str] = Query(None),
) -> Dict:
    """
    Compute fast preview of the anisotropic groove orientation field `theta` in `[0, pi)`,
    active mask, and effective luminance for the 3D viewport BRDF / Color-Wheel shader.
    Resolution is capped at <= 256x256 so interactive slider updates stay <150ms.
    """
    with SESSION._lock:
        proj = SESSION.project.model_copy(deep=True)
    side_setup = proj.obverse if side == "obverse" else proj.reverse
    ops = proj.operations_obverse if side == "obverse" else proj.operations_reverse

    requested_op: Optional[OperationParams] = None
    if op_id:
        requested_op = next((o for o in ops if o.id == op_id), None)

    # Cap grid to <= 256x256 for instant interactive preview
    min_dx_for_256 = (float(proj.blank.diameter) + 2.0) / 250.0
    preview_res = max(float(proj.blank.grid_resolution), min_dx_for_256, 0.08)
    preview_blank = proj.blank.model_copy(update={"grid_resolution": preview_res})
    grid = create_coin_grid(preview_blank, max_grid_side=257)
    norm = SESSION.get_norm_relief(side, grid, project=proj)

    with SESSION._lock:
        ov_entry = SESSION.overlay_images.get(side)
        ov_img = ov_entry.decoded_img if ov_entry is not None else None
        ov_imgs = SESSION._side_overlay_images_map(side)
        b_entry = SESSION.aniso_images.get(f"{side}:image_b")
        aniso_img_by_op = {
            o.id: SESSION.aniso_images.get(f"{side}:{o.id}")
            for o in ops
            if o.strategy == StrategyType.ANISOTROPIC_ENGRAVE and o.aniso_source == "image"
        }

    aniso_img_b_grid: Optional[np.ndarray] = None
    has_any_two_image_flip = (side_setup.aniso_mapping_mode == "two_image_flip") or any(
        o.enabled
        and o.strategy == StrategyType.ANISOTROPIC_ENGRAVE
        and o.aniso_mapping_mode == "two_image_flip"
        for o in ops
    )
    if has_any_two_image_flip and b_entry is not None:
        aniso_img_b_grid = sample_aniso_image_b_for_side(b_entry.decoded_img, grid, side_setup)

    has_aniso_overlays = side_setup.has_active_anisotropic_overlays()

    def _eval_op_field(op: OperationParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        op_norm = norm
        op_ov_layers = []
        if op.aniso_source == "side_input" and has_aniso_overlays:
            op_ov_layers = fn_relief.evaluate_anisotropic_overlay_layers(
                op_norm,
                grid,
                side_setup,
                region_filter=op.aniso_region_mask,
                overlay_image=ov_img,
                overlay_images=ov_imgs,
                clearance_mm=float(op.aniso_clearance_mm),
            )
            if op_ov_layers:
                return compute_anisotropic_overlay_layers_field(
                    op_norm,
                    grid,
                    side_setup,
                    op_ov_layers,
                    op=op,
                    aniso_image_b_norm=aniso_img_b_grid,
                    use_overlay_mask_directly=False,
                )

        if (
            not op_ov_layers
            and op.aniso_region_mask == "rim_only"
            and op.aniso_source == "side_input"
            and side_setup.add_coin_rim
            and float(side_setup.rim_width) > 0.0
            and any(
                l.mask_mode == "rim_only" and l.blend != "anisotropic"
                for l in side_setup.effective_overlay_layers()
            )
        ):
            from .geometry import _apply_rim_only_overlays_z

            z_rim = _apply_rim_only_overlays_z(
                np.zeros(grid.shape, dtype=np.float32), grid, side_setup, ov_imgs, 0.0
            )
            r_outer_rim = float(grid.cut_radius)
            r_inner_rim = max(0.0, r_outer_rim - float(side_setup.rim_width))
            rim_ann = grid.cut_mask & (grid.radius_map >= r_inner_rim) & (grid.radius_map <= r_outer_rim)
            if np.any(rim_ann):
                rz = z_rim[rim_ann]
                rz_lo, rz_hi = float(rz.min()), float(rz.max())
                if rz_hi - rz_lo > 1e-4:
                    op_norm = op_norm.copy()
                    op_norm[rim_ann] = np.clip(
                        (z_rim[rim_ann] - np.float32(rz_lo)) / np.float32(rz_hi - rz_lo),
                        0.0,
                        1.0,
                    ).astype(np.float32)

        op_img_grid: Optional[np.ndarray] = None
        if op.aniso_source == "image":
            a_entry = aniso_img_by_op.get(op.id)
            if a_entry is not None:
                op_img_grid = sample_image_relief_transformed(
                    a_entry.decoded_img, grid, setup=side_setup
                )

        return compute_anisotropic_field(
            op_norm,
            grid,
            side_setup,
            op=op,
            aniso_image_norm=op_img_grid,
            aniso_image_b_norm=aniso_img_b_grid,
        )

    if requested_op is not None:
        theta, mask_u8, lum = _eval_op_field(requested_op)
        meta_op: Optional[OperationParams] = requested_op
    else:
        enabled_aniso_ops = [
            o for o in ops if o.enabled and o.strategy == StrategyType.ANISOTROPIC_ENGRAVE
        ]
        non_rim_ops = [o for o in enabled_aniso_ops if o.aniso_region_mask != "rim_only"]
        rim_ops = [o for o in enabled_aniso_ops if o.aniso_region_mask == "rim_only"]

        theta = np.zeros(grid.shape, dtype=np.float32)
        mask_u8 = np.zeros(grid.shape, dtype=np.uint8)
        lum = np.zeros(grid.shape, dtype=np.float32)
        has_any_layer = False

        def _composite_layer(
            l_theta: np.ndarray, l_mask: np.ndarray, l_lum: np.ndarray
        ) -> None:
            nonlocal theta, mask_u8, lum, has_any_layer
            l_active = np.asarray(l_mask, dtype=np.uint8) > 0
            l_mask_01 = np.where(l_active, np.uint8(1), np.uint8(0)).astype(np.uint8)
            if not has_any_layer:
                theta = np.asarray(l_theta, dtype=np.float32).copy()
                mask_u8 = l_mask_01
                lum = np.asarray(l_lum, dtype=np.float32).copy()
                has_any_layer = True
            else:
                theta = np.where(l_active, np.asarray(l_theta, dtype=np.float32), theta)
                lum = np.where(l_active, np.asarray(l_lum, dtype=np.float32), lum)
                mask_u8 = np.maximum(mask_u8, l_mask_01)

        # 1. Base / inner-field anisotropic texture
        # On a Flat Anisotropic side (`surface_mode == "anisotropic"`), if enabled non-rim ops
        # only cover a subset (e.g. a `field_only` overlay op without a `model_only`/`all` op),
        # composite the base side field first so the main anisotropic model is never dropped.
        non_rim_covers_main = any(
            o.aniso_region_mask in ("all", "model_only") for o in non_rim_ops
        )
        if side_setup.surface_mode == "anisotropic" and not non_rim_covers_main:
            _composite_layer(
                *compute_anisotropic_field(
                    norm,
                    grid,
                    side_setup,
                    op=None,
                    aniso_image_b_norm=aniso_img_b_grid,
                )
            )
        if non_rim_ops:
            for op in non_rim_ops:
                _composite_layer(*_eval_op_field(op))

        # 2. Enabled blend=="anisotropic" overlay layers (rim_only, field_only, model_only, all)
        # Skip overlay layers already covered by an enabled side_input anisotropic_engrave op
        # so op-level filters (e.g. aniso_skip_dark_bg, aniso_clearance_mm, aniso_field_threshold)
        # are not overwritten back to mask=255 by the raw overlay composite.
        def _overlay_layer_covered_by_ops(layer_mask_mode: str) -> bool:
            for o in enabled_aniso_ops:
                if o.aniso_source != "side_input":
                    continue
                rm = str(o.aniso_region_mask)
                if rm == "rim_only":
                    if layer_mask_mode == "rim_only":
                        return True
                elif rm == "all":
                    if layer_mask_mode != "rim_only":
                        return True
                elif layer_mask_mode == rm:
                    return True
            return False

        if has_aniso_overlays:
            ov_layers = fn_relief.evaluate_anisotropic_overlay_layers(
                norm,
                grid,
                side_setup,
                region_filter=None,
                overlay_image=ov_img,
                overlay_images=ov_imgs,
                clearance_mm=0.0,
            )
            uncovered_ov_layers = [
                item for item in ov_layers if not _overlay_layer_covered_by_ops(str(item[0].mask_mode))
            ]
            if uncovered_ov_layers:
                _composite_layer(
                    *compute_anisotropic_overlay_layers_field(
                        norm,
                        grid,
                        side_setup,
                        uncovered_ov_layers,
                        op=None,
                        aniso_image_b_norm=aniso_img_b_grid,
                        use_overlay_mask_directly=True,
                    )
                )

        # 3. Enabled rim_only anisotropic_engrave ops
        for op in rim_ops:
            _composite_layer(*_eval_op_field(op))

        # 4. Fallback when side has no anisotropic mode, ops, or overlays
        if not has_any_layer:
            theta, mask_u8, lum = compute_anisotropic_field(
                norm,
                grid,
                side_setup,
                op=None,
                aniso_image_b_norm=aniso_img_b_grid,
            )

        if non_rim_ops:
            meta_op = non_rim_ops[0]
        elif rim_ops and side_setup.surface_mode != "anisotropic":
            meta_op = rim_ops[0]
        else:
            meta_op = None

    h, w = theta.shape
    theta_u8 = np.clip(np.rint(np.mod(theta, math.pi) / math.pi * 255.0), 0, 255).astype(np.uint8)
    mask_u8_255 = np.where(mask_u8 > 0, 255, 0).astype(np.uint8)
    lum_u8 = np.clip(np.rint(np.clip(lum, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    eff_light_az = (
        float(meta_op.aniso_light_azimuth_deg)
        if (meta_op is not None and meta_op.aniso_light_azimuth_deg is not None)
        else float(side_setup.aniso_light_azimuth_deg)
    )
    eff_mapping_mode = (
        meta_op.aniso_mapping_mode
        if (meta_op is not None and meta_op.aniso_mapping_mode)
        else side_setup.aniso_mapping_mode
    )

    return {
        "width": int(w),
        "height": int(h),
        "radius_mm": float(grid.blank_radius),
        "x_min": float(grid.xs[0]),
        "x_max": float(grid.xs[-1]),
        "y_min": float(grid.ys[0]),
        "y_max": float(grid.ys[-1]),
        "theta_b64": base64.b64encode(np.ascontiguousarray(theta_u8).tobytes()).decode("ascii"),
        "mask_b64": base64.b64encode(np.ascontiguousarray(mask_u8_255).tobytes()).decode("ascii"),
        "luminance_b64": base64.b64encode(np.ascontiguousarray(lum_u8).tobytes()).decode("ascii"),
        "surface_mode": side_setup.surface_mode,
        "light_azimuth_deg": eff_light_az,
        "mapping_mode": eff_mapping_mode,
        "op_id": meta_op.id if meta_op is not None else None,
    }


@app.post("/api/upload/aniso-image-b/{side}")
async def upload_aniso_image_b(
    side: Literal["obverse", "reverse"],
    file: UploadFile = File(...),
) -> Dict:
    """Upload Image B for Two-Image Directional ('Flip') Anisotropic Coin mode."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded Image B is empty.")
    fname = file.filename or "aniso_image_b.png"
    ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""
    if ext not in ("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image type. Upload .png, .jpg, .webp, .bmp, or .tif/.tiff.",
        )
    try:
        decoded_img = decode_image_to_float_array(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode Image B: {exc}") from exc

    ih, iw = decoded_img.shape
    sha = hashlib.sha256(raw).hexdigest()
    entry = UploadedOverlayImage(
        filename=fname,
        raw_bytes=raw,
        decoded_img=decoded_img,
        sha256=sha,
        width=int(iw),
        height=int(ih),
    )

    img8 = np.clip(np.flipud(decoded_img) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    pil_thumb = Image.fromarray(img8, mode="L")
    pil_thumb.thumbnail((160, 160))
    buf = io.BytesIO()
    pil_thumb.save(buf, format="PNG")
    thumb_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    store_key = f"{side}:image_b"
    with SESSION._lock:
        SESSION.aniso_images[store_key] = entry
        side_setup = SESSION.project.obverse if side == "obverse" else SESSION.project.reverse
        side_setup.aniso_image_b_filename = fname
        SESSION.invalidate_side_cache(side)
        SESSION._save_persisted_session(sync_tools_library=False, sync_assets=True)

    return {
        "ok": True,
        "side": side,
        "filename": fname,
        "width": int(iw),
        "height": int(ih),
        "thumbnail_png_b64": thumb_b64,
    }


@app.post("/api/upload/aniso-image/{side}/{op_id}")
async def upload_aniso_image(
    side: Literal["obverse", "reverse"],
    op_id: str,
    file: UploadFile = File(...),
) -> Dict:
    """Upload a separate image for hybrid anisotropic engraving (`aniso_source == 'image'`)."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded anisotropic image is empty.")
    fname = file.filename or "aniso_image.png"
    ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""
    if ext not in ("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported anisotropic image type. Upload .png, .jpg, .webp, .bmp, or .tif/.tiff.",
        )
    try:
        decoded_img = decode_image_to_float_array(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode anisotropic image: {exc}") from exc

    ih, iw = decoded_img.shape
    sha = hashlib.sha256(raw).hexdigest()
    entry = UploadedOverlayImage(
        filename=fname,
        raw_bytes=raw,
        decoded_img=decoded_img,
        sha256=sha,
        width=int(iw),
        height=int(ih),
    )

    img8 = np.clip(np.flipud(decoded_img) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    pil_thumb = Image.fromarray(img8, mode="L")
    pil_thumb.thumbnail((160, 160))
    buf = io.BytesIO()
    pil_thumb.save(buf, format="PNG")
    thumb_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    store_key = f"{side}:{op_id}"
    with SESSION._lock:
        SESSION.aniso_images[store_key] = entry
        ops = SESSION.project.operations_obverse if side == "obverse" else SESSION.project.operations_reverse
        for op in ops:
            if op.id == op_id:
                op.aniso_source = "image"
                op.aniso_image_filename = fname
                break
        SESSION.invalidate_side_cache(side)
        SESSION._save_persisted_session(sync_tools_library=False, sync_assets=True)

    return {
        "ok": True,
        "side": side,
        "op_id": op_id,
        "filename": fname,
        "width": int(iw),
        "height": int(ih),
        "thumbnail_png_b64": thumb_b64,
    }


@app.post("/api/upload-relief")
async def upload_relief(
    side: Literal["obverse", "reverse", "both"] = Query("obverse"),
    preserve_settings: bool = Query(False),
    file: UploadFile = File(...),
) -> Dict:
    raw = await file.read()
    fname = file.filename or "uploaded_model.stl"
    ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""

    if ext in ("stl", "obj"):
        try:
            tris = parse_mesh_bytes(raw, fname)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse 3D mesh: {exc}") from exc

        is_both = side == "both"
        bounds_str = summarize_mesh_bounds(tris)
        targets = ["obverse", "reverse"] if is_both else [side]
        with SESSION._lock:
            for s in targets:
                setup = SESSION.project.obverse if s == "obverse" else SESSION.project.reverse
                shared_flag = True if is_both else (bool(setup.shared_two_sided) if preserve_settings else False)
                SESSION.assets[s] = UploadedAsset(
                    kind="mesh",
                    filename=fname,
                    shared_two_sided=shared_flag,
                    raw_bytes=raw,
                    parsed_tris=tris,
                )
                setup.source_type = "mesh"
                setup.source_filename = fname
                setup.mesh_info = bounds_str
                setup.shared_two_sided = shared_flag
                if not preserve_settings:
                    # Reset transforms cleanly on fresh import so user sees centered model immediately
                    setup.offset_x = 0.0
                    setup.offset_y = 0.0
                    setup.scale_pct = 88.0
                    setup.aspect_ratio_x = 1.0
                    setup.rotate_deg = 0.0
                    setup.mesh_up_axis = "auto"
                    setup.mesh_tilt_x_deg = 0.0
                    setup.mesh_tilt_y_deg = 0.0
                    setup.z_floor_pct = 50.0 if is_both else 0.0
                    setup.tile_input = False
                    setup.tile_mirror = False
                SESSION.invalidate_side_cache(s)

            SESSION._save_persisted_session()
            return {
                "ok": True,
                "kind": "mesh",
                "filename": fname,
                "mesh_info": bounds_str,
                "triangles": int(tris.shape[0]),
                "sides": targets,
                "project": SESSION.project.model_dump(),
                "asset_status": SESSION.get_asset_status(),
            }

    elif ext in ("png", "tif", "tiff", "jpg", "jpeg", "bmp", "webp"):
        try:
            decoded_img = decode_image_to_float_array(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to load heightmap image: {exc}") from exc

        ih, iw = decoded_img.shape
        info_str = f"{iw}×{ih} px heightmap"
        asset = UploadedAsset(
            kind="image",
            filename=fname,
            shared_two_sided=False,
            raw_bytes=raw,
            decoded_img=decoded_img,
        )
        targets = ["obverse", "reverse"] if side == "both" else [side]
        with SESSION._lock:
            for s in targets:
                SESSION.assets[s] = asset
                setup = SESSION.project.obverse if s == "obverse" else SESSION.project.reverse
                setup.source_type = "heightmap"
                setup.source_filename = fname
                setup.mesh_info = info_str
                setup.shared_two_sided = False
                if not preserve_settings:
                    setup.offset_x = 0.0
                    setup.offset_y = 0.0
                    setup.scale_pct = 100.0
                    setup.aspect_ratio_x = 1.0
                    setup.rotate_deg = 0.0
                    setup.z_floor_pct = 0.0
                    setup.tile_input = False
                    setup.tile_mirror = False
                SESSION.invalidate_side_cache(s)

            SESSION._save_persisted_session()
            return {
                "ok": True,
                "kind": "heightmap",
                "filename": fname,
                "mesh_info": info_str,
                "sides": targets,
                "project": SESSION.project.model_dump(),
                "asset_status": SESSION.get_asset_status(),
            }

    raise HTTPException(
        status_code=400,
        detail="Unsupported file type. Upload .stl, .obj, .png, .tif/.tiff, or .jpg.",
    )


@app.post("/api/upload-overlay-image")
async def upload_overlay_image(
    side: Literal["obverse", "reverse"] = Query("obverse"),
    layer_id: Optional[str] = Query(None),
    file: UploadFile = File(...),
) -> Dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded overlay image is empty.")
    fname = file.filename or "overlay.png"
    ext = fname.lower().rsplit(".", 1)[-1] if "." in fname else ""
    if ext not in ("png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported overlay image type. Upload .png, .jpg, .webp, .bmp, or .tif/.tiff.",
        )
    try:
        decoded_img = decode_image_to_float_array(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode overlay image: {exc}") from exc

    ih, iw = decoded_img.shape
    sha = hashlib.sha256(raw).hexdigest()
    entry = UploadedOverlayImage(
        filename=fname,
        raw_bytes=raw,
        decoded_img=decoded_img,
        sha256=sha,
        width=int(iw),
        height=int(ih),
    )

    # Render compact upright grayscale thumbnail
    img8 = np.clip(np.flipud(decoded_img) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    pil_thumb = Image.fromarray(img8, mode="L")
    pil_thumb.thumbnail((160, 160))
    buf = io.BytesIO()
    pil_thumb.save(buf, format="PNG")
    thumb_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    store_key = f"{side}:{layer_id}" if layer_id else side
    with SESSION._lock:
        SESSION.overlay_images[store_key] = entry
        setup = SESSION.project.obverse if side == "obverse" else SESSION.project.reverse
        matched_layer = None
        if layer_id:
            for layer in setup.func_overlays:
                if layer.id == layer_id:
                    matched_layer = layer
                    break
        if matched_layer is not None:
            matched_layer.source_type = "image"
            matched_layer.image_filename = fname
        else:
            setup.func_overlay_source_type = "image"
            setup.func_overlay_image_filename = fname
        SESSION.invalidate_side_cache(side)
        SESSION._save_persisted_session(sync_tools_library=False, sync_assets=True)

    resp: Dict = {
        "ok": True,
        "side": side,
        "filename": fname,
        "width": int(iw),
        "height": int(ih),
        "thumbnail_png_b64": thumb_b64,
    }
    if layer_id is not None:
        resp["layer_id"] = layer_id
    return resp


_SYSTEM_FONTS_CACHE: Optional[List[str]] = None
_FONT_PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
_FONT_STYLE_SUFFIX_RE = re.compile(
    r"(?:\s+(?:Regular|Bold|Italic|Oblique|Light|Semilight|SemiLight|ExtraLight|Thin|Medium|Semibold|SemiBold|DemiBold|ExtraBold|Heavy))+$",
    re.IGNORECASE,
)


def _enumerate_system_fonts() -> List[str]:
    """Enumerate installed OS font family names (Windows Registry + Fonts dir, or fc-list on POSIX)."""
    global _SYSTEM_FONTS_CACHE
    if _SYSTEM_FONTS_CACHE is not None:
        return list(_SYSTEM_FONTS_CACHE)

    seen_lower: Dict[str, str] = {}

    def _add_family(raw_name: str) -> None:
        cleaned = _FONT_PAREN_RE.sub("", str(raw_name or "")).strip()
        if not cleaned:
            return
        for part in cleaned.split("&"):
            fam = part.strip()
            if not fam:
                continue
            base = _FONT_STYLE_SUFFIX_RE.sub("", fam).strip()
            name = base if base else fam
            if not name or name.startswith("@"):
                continue
            key = name.lower()
            if key not in seen_lower:
                seen_lower[key] = name

    if sys.platform == "win32":
        try:
            import winreg

            reg_path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"
            for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(hive, reg_path) as key:
                        idx = 0
                        while True:
                            try:
                                val_name, _val_data, _val_type = winreg.EnumValue(key, idx)
                                _add_family(val_name)
                                idx += 1
                            except OSError:
                                break
                except OSError:
                    continue
        except Exception:
            pass

        if not seen_lower:
            win_fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
            if win_fonts_dir.is_dir():
                for fp in win_fonts_dir.iterdir():
                    if fp.suffix.lower() in (".ttf", ".otf", ".ttc"):
                        _add_family(fp.stem.replace("_", " ").replace("-", " "))
    else:
        try:
            import subprocess

            proc = subprocess.run(
                ["fc-list", ":", "family"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                for line in proc.stdout.splitlines():
                    for fam in line.split(","):
                        _add_family(fam)
        except Exception:
            pass

        if not seen_lower:
            for d_str in ("/usr/share/fonts", "/Library/Fonts", str(Path.home() / "Library" / "Fonts")):
                d = Path(d_str)
                if d.is_dir():
                    for fp in d.rglob("*"):
                        if fp.suffix.lower() in (".ttf", ".otf", ".ttc"):
                            _add_family(fp.stem.replace("_", " ").replace("-", " "))

    fonts = sorted(seen_lower.values(), key=lambda s: s.lower())
    _SYSTEM_FONTS_CACHE = fonts
    return list(fonts)


@app.get("/api/system-fonts")
def list_system_fonts() -> Dict[str, List[str]]:
    """Return sorted, deduplicated list of installed OS font families."""
    return {"fonts": _enumerate_system_fonts()}


@app.post("/api/upload/overlay-text-raster/{side}/{layer_id}")
async def upload_overlay_text_raster(
    side: Literal["obverse", "reverse"],
    layer_id: str,
    file: UploadFile = File(...),
) -> Dict:
    """Accept a PNG raster uploaded from the browser Canvas text renderer for a Text Overlay layer."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded text overlay raster is empty.")
    fname = file.filename or f"text_overlay_{layer_id}.png"
    try:
        decoded_img = decode_image_to_float_array(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode text overlay raster: {exc}") from exc

    ih, iw = decoded_img.shape
    sha = hashlib.sha256(raw).hexdigest()
    entry = UploadedOverlayImage(
        filename=fname,
        raw_bytes=raw,
        decoded_img=decoded_img,
        sha256=sha,
        width=int(iw),
        height=int(ih),
    )

    store_key = f"{side}:{layer_id}"
    with SESSION._lock:
        SESSION.overlay_images[store_key] = entry
        setup = SESSION.project.obverse if side == "obverse" else SESSION.project.reverse
        for layer in setup.func_overlays:
            if layer.id == layer_id:
                layer.source_type = "text"
                layer.image_filename = fname
                break
        SESSION.invalidate_side_cache(side)
        SESSION._save_persisted_session(sync_tools_library=False, sync_assets=True)

    return {
        "ok": True,
        "side": side,
        "layer_id": layer_id,
        "filename": fname,
        "width": int(iw),
        "height": int(ih),
        "sha256": sha,
    }


@app.delete("/api/overlay-image")
def delete_overlay_image(
    side: Literal["obverse", "reverse"] = Query("obverse"),
    layer_id: Optional[str] = Query(None),
) -> Dict:
    with SESSION._lock:
        setup = SESSION.project.obverse if side == "obverse" else SESSION.project.reverse
        if layer_id:
            SESSION.overlay_images.pop(f"{side}:{layer_id}", None)
            if layer_id == "legacy":
                SESSION.overlay_images.pop(side, None)
            matched_layer = None
            for layer in setup.func_overlays:
                if layer.id == layer_id:
                    matched_layer = layer
                    break
            if matched_layer is not None:
                matched_layer.image_filename = None
            else:
                setup.func_overlay_image_filename = None
        else:
            SESSION.overlay_images.pop(side, None)
            setup.func_overlay_image_filename = None
        SESSION.invalidate_side_cache(side)
        SESSION._save_persisted_session(sync_tools_library=False, sync_assets=True)
    resp: Dict = {
        "ok": True,
        "side": side,
    }
    if layer_id is not None:
        resp["layer_id"] = layer_id
    return resp


@app.post("/api/reset-procedural")
def reset_procedural(side: Literal["obverse", "reverse", "both"] = Query("both")) -> Dict:
    targets = ["obverse", "reverse"] if side == "both" else [side]
    with SESSION._lock:
        for s in targets:
            SESSION.assets.pop(s, None)
            setup = SESSION.project.obverse if s == "obverse" else SESSION.project.reverse
            setup.source_type = "procedural"
            setup.source_filename = None
            setup.mesh_info = None
            setup.shared_two_sided = False
            setup.offset_x = 0.0
            setup.offset_y = 0.0
            setup.scale_pct = 100.0
            setup.aspect_ratio_x = 1.0
            setup.rotate_deg = 0.0
            setup.tile_input = False
            setup.tile_mirror = False
            SESSION.invalidate_side_cache(s)
        SESSION._save_persisted_session()
        return {
            "ok": True,
            "project": SESSION.project.model_dump(),
            "asset_status": SESSION.get_asset_status(),
        }


# ---------------------------------------------------------------------------
# Function-based heightmaps
# ---------------------------------------------------------------------------


class FunctionParamPayload(BaseModel):
    name: str
    value: float = 0.0
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01


class FunctionCheckRequest(BaseModel):
    mode: Literal["simple", "wgsl", "glsl"] = "simple"
    code: str = Field(default="", max_length=200_000)
    params: List[FunctionParamPayload] = Field(default_factory=list)


class FunctionConvertRequest(BaseModel):
    from_mode: Literal["simple", "wgsl", "glsl"]
    to_mode: Literal["simple", "wgsl", "glsl"]
    code: str = Field(default="", max_length=200_000)
    params: List[FunctionParamPayload] = Field(default_factory=list)


class FunctionPreviewRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"
    size: int = Field(default=160, ge=16, le=1024)
    target: Literal["source", "overlay"] = "source"
    layer_id: Optional[str] = None


def _f_or_none(v: float) -> Optional[float]:
    return float(v) if (v is not None and math.isfinite(float(v))) else None


@app.get("/api/function/capabilities")
def function_capabilities() -> Dict:
    return {
        "gpu": fn_relief.gpu_available(),
        "rust": fn_relief.rust_has("func_eval_grid"),
        "prelude_names": fn_relief.prelude_names("simple"),
        "prelude": {m: fn_relief.prelude_entries(m) for m in ("simple", "wgsl", "glsl")},
        "coords_fields": list(fn_relief.COORDS_FIELDS),
        "constants": list(fn_relief.CONSTANTS.keys()),
        "modes": ["simple", "wgsl", "glsl"],
        "raster_default": fn_relief.RASTER_DEFAULT_SIDE,
        "raster_min": fn_relief.RASTER_MIN_SIDE,
        "raster_max": fn_relief.RASTER_MAX_SIDE,
    }


@app.post("/api/function/check")
def function_check(req: FunctionCheckRequest) -> Dict:
    return fn_relief.check_code(req.mode, req.code, [p.model_dump() for p in req.params])


@app.post("/api/function/convert")
def function_convert(req: FunctionConvertRequest) -> Dict:
    return fn_relief.convert_code(req.from_mode, req.to_mode, req.code, [p.model_dump() for p in req.params])


@app.post("/api/function/preview")
def function_preview(req: FunctionPreviewRequest) -> Dict:
    setup = req.project.obverse if req.side == "obverse" else req.project.reverse
    if req.target == "overlay":
        selected_layer = None
        if req.layer_id:
            for layer in setup.func_overlays:
                if layer.id == req.layer_id:
                    selected_layer = layer
                    break
        elif setup.func_overlays:
            selected_layer = next(
                (l for l in setup.func_overlays if l.enabled and l.source_type == "function"),
                setup.func_overlays[0],
            )
        if selected_layer is not None:
            eval_setup = fn_relief.overlay_layer_proxy_setup(setup, selected_layer)
        else:
            eval_setup = fn_relief.overlay_proxy_setup(setup)
    else:
        eval_setup = setup
    rkey = fn_relief.setup_raster_key(eval_setup)
    check = fn_relief.check_code(eval_setup.func_mode, eval_setup.func_code, eval_setup.func_params)
    base: Dict = {
        "side": req.side,
        "target": req.target,
        "raster_key": rkey,
        "warnings": check.get("warnings", []),
        "errors": check.get("errors", []),
    }
    if req.layer_id is not None:
        base["layer_id"] = req.layer_id
    if not check.get("ok", False):
        return {
            **base,
            "ok": False,
            "needs_client_raster": False,
            "detected_range": None,
            "range_mode": None,
            "range_min": None,
            "range_max": None,
            "actual_min": None,
            "actual_max": None,
            "nan_count": 0,
            "thumbnail_png_b64": "",
            "width": 0,
            "height": 0,
        }
    thumb_res = max(float(req.project.blank.diameter) / float(req.size), 1e-3)
    thumb_blank = req.project.blank.model_copy(update={"grid_resolution": thumb_res})
    grid = create_coin_grid(thumb_blank, max_grid_side=int(req.size) + 16)
    base_z: Optional[np.ndarray] = None
    relief_depth_mm = 0.0
    if req.target == "overlay":
        base_z = SESSION._compute_base_norm_relief(req.side, grid, req.project)
        if setup.invert_z:
            base_z = np.where(grid.cut_mask, np.float32(1.0) - base_z, np.float32(0.0)).astype(np.float32)
        relief_depth_mm = float(setup.relief_depth)
    try:
        res = function_relief_result(grid, eval_setup, base_z=base_z, relief_depth_mm=relief_depth_mm)
    except Exception as exc:
        return {
            **base,
            "ok": False,
            "errors": [{"line": 1, "col": 1, "message": f"Evaluation failed: {exc}"}],
            "needs_client_raster": False,
            "detected_range": None,
            "range_mode": None,
            "range_min": None,
            "range_max": None,
            "actual_min": None,
            "actual_max": None,
            "nan_count": 0,
            "thumbnail_png_b64": "",
            "width": 0,
            "height": 0,
        }
    norm = res.norm
    if eval_setup.invert_z:
        norm = np.where(grid.cut_mask, 1.0 - norm, 0.0)
    img8 = np.clip(np.flipud(norm) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img8, mode="L").save(buf, format="PNG")
    ri = res.range_info
    warnings = list(base["warnings"])
    if res.nan_count > 0 or ri.nan_count > 0:
        warnings.append(f"{max(res.nan_count, ri.nan_count):,} NaN/Inf sample(s) mapped to the range minimum.")
    return {
        **base,
        "ok": not res.errors,
        "errors": res.errors or base["errors"],
        "warnings": warnings,
        "backend": res.backend,
        "needs_client_raster": res.needs_client_raster,
        "detected_range": ri.detected,
        "range_mode": ri.mode,
        "range_min": ri.lo,
        "range_max": ri.hi,
        "actual_min": _f_or_none(ri.actual_min),
        "actual_max": _f_or_none(ri.actual_max),
        "nan_count": int(max(res.nan_count, ri.nan_count)),
        "thumbnail_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "width": int(img8.shape[1]),
        "height": int(img8.shape[0]),
    }


@app.post("/api/function/upload-raster")
async def function_upload_raster(
    request: Request,
    key: str = Query(..., min_length=16, max_length=128),
    width: int = Query(..., ge=fn_relief.RASTER_MIN_SIDE, le=fn_relief.RASTER_MAX_SIDE),
    height: int = Query(..., ge=fn_relief.RASTER_MIN_SIDE, le=fn_relief.RASTER_MAX_SIDE),
) -> Dict:
    if not re.fullmatch(r"[0-9a-fA-F]+", key):
        raise HTTPException(status_code=400, detail="Raster key must be a hex digest.")
    raw = await request.body()
    expected = int(width) * int(height) * 4
    if len(raw) != expected:
        raise HTTPException(
            status_code=400,
            detail=f"Raster body must be {expected:,} bytes (width×height little-endian f32), got {len(raw):,}.",
        )
    arr = np.frombuffer(raw, dtype="<f4").reshape(int(height), int(width))
    fin = np.isfinite(arr)
    nan_count = int(arr.size - int(fin.sum()))
    vmin = float(arr[fin].min()) if nan_count < arr.size else float("nan")
    vmax = float(arr[fin].max()) if nan_count < arr.size else float("nan")
    fn_relief.store_raster(key.lower(), arr)
    return {
        "ok": True,
        "key": key.lower(),
        "width": int(width),
        "height": int(height),
        "actual_min": _f_or_none(vmin),
        "actual_max": _f_or_none(vmax),
        "nan_count": nan_count,
    }


class ParametricPreviewRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"
    op_id: Optional[str] = None
    operation: Optional[OperationParams] = None


@app.post("/api/parametric/preview")
def parametric_preview(req: ParametricPreviewRequest) -> Dict:
    proj = req.project
    side_setup = proj.obverse if req.side == "obverse" else proj.reverse
    ops = proj.operations_obverse if req.side == "obverse" else proj.operations_reverse

    op = req.operation
    if op is None and req.op_id:
        op = next((o for o in ops if o.id == req.op_id), None)
    if op is None:
        op = next((o for o in ops if o.strategy == StrategyType.PARAMETRIC_CURVE), None)
    if op is None:
        raise HTTPException(status_code=400, detail="No parametric operation provided or found.")

    preview_dx = max(0.18, float(proj.blank.diameter) / 200.0)
    preview_blank = proj.blank.model_copy(update={"grid_resolution": preview_dx})
    grid = create_coin_grid(preview_blank, max_grid_side=240)
    if op.parametric_z_ref == "relief":
        norm_rel = SESSION.get_norm_relief(req.side, grid, project=proj)
        target_z = build_target_surface_z(norm_rel, grid, side_setup, overlay_images=SESSION._side_overlay_images_map(req.side))
    else:
        target_z = np.full(grid.shape, -float(side_setup.face_depth), dtype=np.float32)

    return preview_parametric_curves(
        op=op,
        grid=grid,
        target_z=target_z,
        face_depth=float(side_setup.face_depth),
        side_setup=side_setup,
    )


class GenerateToolpathsRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"
    force_regenerate: bool = False
    up_to_op_id: Optional[str] = None
    force_target_op: bool = False


_LOOKAHEAD_STRATEGIES = (
    StrategyType.SPIRAL_FINISH,
    StrategyType.RASTER_FINISH,
    StrategyType.REST_DETAIL,
)
_LOOKAHEAD_SOURCE_STRATEGIES = (
    StrategyType.REST_DETAIL,
    StrategyType.SPIRAL_FINISH,
    StrategyType.RASTER_FINISH,
    StrategyType.WATERLINE_ROUGH,
)


def _compute_step_sigs_and_lookahead(
    env_sig: str,
    run_ops: List[OperationParams],
    tool_map: Dict[str, ToolDefinition],
    blank: BlankSetup,
) -> Tuple[List[str], List[List[Tuple[OperationParams, ToolDefinition]]]]:
    later_ops_by_idx: List[List[Tuple[OperationParams, ToolDefinition]]] = []
    step_sigs: List[str] = []
    prev_sig = env_sig
    for i, op in enumerate(run_ops):
        op_sig = _compute_op_calc_sig(op, tool_map[op.tool_id], blank)
        use_lookahead = bool(op.finish_unreachable_regions) and (op.strategy in _LOOKAHEAD_SOURCE_STRATEGIES)
        later_info = (
            [
                (l_op, tool_map[l_op.tool_id])
                for l_op in run_ops[i + 1 :]
                if l_op.enabled and l_op.strategy in _LOOKAHEAD_STRATEGIES and l_op.tool_id in tool_map
            ]
            if use_lookahead
            else []
        )
        later_ops_by_idx.append(later_info)
        if use_lookahead and later_info:
            later_payload = [
                {
                    "enabled": bool(l_op.enabled),
                    "strategy": l_op.strategy.value,
                    "stepover": float(l_op.stepover),
                    "stock_to_leave_xy": float(l_op.stock_to_leave_xy),
                    "stock_to_leave_z": float(l_op.stock_to_leave_z),
                    "chamfer_rim_to_edge": bool(l_op.chamfer_rim_to_edge),
                    "tool": {
                        "tool_type": l_tool.tool_type.value,
                        "diameter": float(l_tool.diameter),
                        "tip_diameter": float(l_tool.tip_diameter),
                        "included_angle_deg": float(l_tool.included_angle_deg),
                        "flute_length": float(l_tool.flute_length),
                    },
                }
                for l_op, l_tool in later_info
            ]
            later_sig = hashlib.sha256(
                json.dumps(later_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        else:
            later_sig = ""
        cur_sig = hashlib.sha256(f"{prev_sig}|{op_sig}|{later_sig}".encode("utf-8")).hexdigest()
        step_sigs.append(cur_sig)
        prev_sig = cur_sig
    return step_sigs, later_ops_by_idx


def _upsert_cached_step(steps: List[CachedOpStep], step: CachedOpStep) -> None:
    """Append `step` to `steps`, replacing any existing entry with the same `op_id`."""
    for idx, existing in enumerate(steps):
        if existing.op_id == step.op_id:
            steps[idx] = step
            return
    steps.append(step)


def _iter_generate_toolpaths_events(
    req: GenerateToolpathsRequest,
    cancel_event: Optional[threading.Event] = None,
) -> Iterator[Dict]:
    owned_cancel_event: Optional[threading.Event] = None
    if cancel_event is None:
        owned_cancel_event = SESSION.register_gen_cancel_event(req.side)
        eff_cancel_event = owned_cancel_event
    else:
        eff_cancel_event = cancel_event

    try:
        with SESSION._lock:
            _ensure_tool_categories(req.project.tools)
            is_stale_project = (
                SESSION.active_project_id is not None
                and req.project.project_id is not None
                and req.project.project_id != SESSION.active_project_id
            )
            if not is_stale_project:
                if req.project.project_id is None and SESSION.active_project_id is not None:
                    req.project.project_id = SESSION.active_project_id
                SESSION.project = req.project
                SESSION._save_persisted_session(sync_tools_library=True, sync_assets=False)
        proj = req.project
        side_setup = proj.obverse if req.side == "obverse" else proj.reverse
        ops = proj.operations_obverse if req.side == "obverse" else proj.operations_reverse
        tool_map: Dict[str, ToolDefinition] = {t.id: t for t in proj.tools}

        enabled_ops = [op for op in ops if op.enabled]
        if req.up_to_op_id is not None:
            target_idx = next(
                (idx for idx, op in enumerate(enabled_ops) if op.id == req.up_to_op_id),
                None,
            )
            if target_idx is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Enabled operation '{req.up_to_op_id}' not found on {req.side}.",
                )
            run_ops = enabled_ops[: target_idx + 1]
            tail_stale_ops = enabled_ops[target_idx + 1 :]
        else:
            run_ops = enabled_ops
            tail_stale_ops = []

        for op in run_ops:
            if op.tool_id not in tool_map:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown tool_id '{op.tool_id}' in operation '{op.name}'.",
                )

        if req.force_regenerate:
            with SESSION._lock:
                if SESSION.is_gen_active(req.side, eff_cancel_event):
                    SESSION.invalidate_side_cache(req.side)

        env_sig = _compute_side_env_sig(proj, req.side, SESSION.assets, SESSION.overlay_images)
        with SESSION._lock:
            cache = SESSION.cam_cache.get(req.side)
            if cache is None or cache.env_sig != env_sig:
                cache = SideCamCache(env_sig=env_sig)
                if SESSION.is_gen_active(req.side, eff_cancel_event):
                    SESSION.cam_cache[req.side] = cache
            existing_steps = list(cache.steps)

        step_sigs, later_ops_by_idx = _compute_step_sigs_and_lookahead(
            env_sig, run_ops, tool_map, proj.blank
        )

        if cache.fine_grid is None:
            cache.fine_grid = create_coin_grid(proj.blank)
        fine_grid = cache.fine_grid
        fine_dx = float(fine_grid.dx)
        requested_dx = float(proj.blank.grid_resolution)
        fine_blank = (
            proj.blank.model_copy(update={"grid_resolution": fine_dx})
            if abs(fine_dx - requested_dx) > 1e-12
            else proj.blank
        )
        rough_dx = max(fine_dx, 0.04)
        use_split_rough_grid = rough_dx > (fine_dx + 1e-6)
        rough_blank = (
            proj.blank.model_copy(update={"grid_resolution": rough_dx})
            if use_split_rough_grid
            else fine_blank
        )

        warnings: List[str] = []
        if fine_dx > requested_dx * 1.001:
            req_dx_label = f"{requested_dx:.5f}".rstrip("0").rstrip(".") or f"{requested_dx:g}"
            warnings.append(
                f"Finish CAM resolution {req_dx_label} mm capped at {fine_dx:.4f} mm "
                f"for Ø{proj.blank.diameter:g} mm blank ({MAX_GRID_SIDE:,}×{MAX_GRID_SIDE:,} max RAM grid)."
            )

        def get_fine_env() -> Tuple[CoinGrid, np.ndarray]:
            if cache.fine_grid is None:
                cache.fine_grid = create_coin_grid(proj.blank)
            if cache.fine_target_z is None or cache.fine_norm is None:
                fine_norm = SESSION.get_norm_relief(req.side, cache.fine_grid, project=proj)
                cache.fine_norm = fine_norm
                cache.fine_target_z = build_target_surface_z(
                    fine_norm, cache.fine_grid, side_setup, overlay_images=SESSION._side_overlay_images_map(req.side)
                )
            return cache.fine_grid, cache.fine_target_z

        def get_rough_env() -> Tuple[CoinGrid, np.ndarray]:
            if not use_split_rough_grid:
                return get_fine_env()
            if cache.rough_grid is None or cache.rough_target_z is None:
                cache.rough_grid = create_coin_grid(rough_blank)
                rough_norm = SESSION.get_norm_relief(req.side, cache.rough_grid, project=proj)
                cache.rough_target_z = build_target_surface_z(
                    rough_norm, cache.rough_grid, side_setup, overlay_images=SESSION._side_overlay_images_map(req.side)
                )
            return cache.rough_grid, cache.rough_target_z

        # Reference grid for viewport bounds (reused from SideCamCache across incremental runs)
        ref_grid, ref_target_z = get_fine_env()
        if not cache.target_z_b64 or cache.target_grid_w <= 0 or cache.target_grid_h <= 0:
            cache.target_z_b64, cache.target_grid_w, cache.target_grid_h = _encode_grid_f32(
                ref_target_z, src_grid=ref_grid, bounds_grid=ref_grid
            )

        reused_op_ids: List[str] = []
        computed_op_ids: List[str] = []

        prefix_len = 0
        if not req.force_regenerate:
            for i, op in enumerate(run_ops):
                if req.force_target_op and req.up_to_op_id is not None and op.id == req.up_to_op_id:
                    break
                if i >= len(existing_steps) or existing_steps[i].step_sig != step_sigs[i]:
                    break
                cached_step = existing_steps[i]
                tool = tool_map[op.tool_id]
                cached_step.result.stats.operation_name = op.name
                cached_step.result.stats.tool_name = tool.name
                cached_step.client_payload["stats"] = dict(cached_step.result.stats.__dict__)
                reused_op_ids.append(op.id)
                prefix_len += 1

        local_steps: List[CachedOpStep] = list(existing_steps[:prefix_len])
        with SESSION._lock:
            if not SESSION.is_gen_active(req.side, eff_cancel_event):
                yield {
                    "event": "cancelled",
                    "side": req.side,
                    "completed_op_ids": [s.op_id for s in local_steps],
                }
                return
            SESSION.cam_cache[req.side] = cache
            cache.steps = list(local_steps)
        SESSION.cancel_path_opt(
            req.side,
            keep_keys={(req.side, s.op_id, s.step_sig) for s in local_steps},
        )

        stale_op_ids = [o.id for o in tail_stale_ops]
        total_ops = len(run_ops)

        yield {
            "event": "init",
            "side": req.side,
            "total_ops": total_ops,
            "grid_width": cache.target_grid_w,
            "grid_height": cache.target_grid_h,
            "x_min": float(ref_grid.xs[0]),
            "x_max": float(ref_grid.xs[-1]),
            "y_min": float(ref_grid.ys[0]),
            "y_max": float(ref_grid.ys[-1]),
            "blank_diameter": proj.blank.diameter,
            "blank_thickness": proj.blank.thickness,
            "cut_radius": ref_grid.cut_radius,
            "requested_grid_resolution": requested_dx,
            "effective_grid_resolution": round(fine_dx, 6),
            "face_depth": float(side_setup.face_depth),
            "target_z_b64": cache.target_z_b64,
            "reused_op_ids": list(reused_op_ids),
            "stale_op_ids": stale_op_ids,
            "warnings": list(warnings),
        }

        for i in range(prefix_len):
            yield {
                "event": "op",
                "index": i,
                "total_ops": total_ops,
                "cached": True,
                "operation": local_steps[i].client_payload,
            }

        if prefix_len > 0:
            active_grid: Optional[CoinGrid] = local_steps[prefix_len - 1].op_grid
            active_stock: Optional[np.ndarray] = local_steps[prefix_len - 1].stock_after
        else:
            active_grid = None
            active_stock = None

        reachability_cache: Dict[Tuple, object] = {}
        mesh_tris_coin = _build_coin_space_mesh_tris(req.side, proj, side_setup, ref_grid)

        def _commit_if_user_cancelled() -> None:
            with SESSION._lock:
                # Only commit partial results on explicit user cancel; never clobber a newer request.
                if SESSION.is_gen_owner(req.side, eff_cancel_event):
                    SESSION.cam_cache[req.side] = cache
                    cache.steps = list(local_steps)
                    SESSION.cached_results[req.side] = [s.result for s in local_steps]

        for i in range(prefix_len, total_ops):
            if not SESSION.is_gen_active(req.side, eff_cancel_event):
                _commit_if_user_cancelled()
                yield {
                    "event": "cancelled",
                    "side": req.side,
                    "completed_op_ids": [s.op_id for s in local_steps],
                }
                return

            op = run_ops[i]
            tool = tool_map[op.tool_id]

            is_rough_stage = op.strategy in (StrategyType.FACE_TOP, StrategyType.WATERLINE_ROUGH)
            if is_rough_stage and use_split_rough_grid:
                op_grid, op_target_z = get_rough_env()
                op_blank = rough_blank
            else:
                op_grid, op_target_z = get_fine_env()
                op_blank = fine_blank

            if active_stock is None or active_grid is None:
                op_stock_in = np.zeros(op_grid.shape, dtype=np.float32)
            elif active_grid.dx != op_grid.dx or active_stock.shape != op_grid.shape:
                if active_grid.dx > op_grid.dx + 1e-7:
                    op_stock_in = _reconstruct_stock_on_grid(
                        cache_steps=local_steps,
                        up_to_idx=i,
                        dst_grid=op_grid,
                        run_ops=run_ops,
                        tool_map=tool_map,
                        is_canonical_fine=(op_grid is ref_grid),
                    )
                else:
                    op_stock_in = _resample_grid_bilinear(active_stock, active_grid, op_grid)
                outer_ring = active_grid.blank_mask & ~active_grid.cut_mask
                if proj.blank.rim_margin > 1e-5 and float(active_stock[outer_ring].min(initial=0.0)) >= -1e-4:
                    op_stock_in[~op_grid.cut_mask] = 0.0
            else:
                op_stock_in = active_stock.copy()

            aniso_img_grid: Optional[np.ndarray] = None
            aniso_img_b_grid: Optional[np.ndarray] = None
            if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE:
                if op.aniso_source == "image":
                    aniso_entry = SESSION.aniso_images.get(f"{req.side}:{op.id}")
                    if aniso_entry is not None:
                        aniso_img_grid = sample_image_relief_transformed(
                            aniso_entry.decoded_img, op_grid, setup=side_setup
                        )
                eff_map = op.aniso_mapping_mode or side_setup.aniso_mapping_mode
                if eff_map == "two_image_flip":
                    b_entry = SESSION.aniso_images.get(f"{req.side}:image_b")
                    if b_entry is not None:
                        aniso_img_b_grid = sample_aniso_image_b_for_side(
                            b_entry.decoded_img, op_grid, side_setup
                        )

            res = plan_operation(
                op=op,
                tool=tool,
                target_z=op_target_z,
                current_stock_z=op_stock_in,
                grid=op_grid,
                blank=op_blank,
                face_depth=side_setup.face_depth,
                side_setup=side_setup,
                later_ops=later_ops_by_idx[i] or None,
                reachability_cache=reachability_cache,
                mesh_tris_coin=mesh_tris_coin,
                norm_relief=cache.fine_norm if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE else None,
                aniso_image_norm=aniso_img_grid,
                aniso_image_b_norm=aniso_img_b_grid,
                overlay_images=SESSION._side_overlay_images_map(req.side) if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE else None,
            )

            # Re-check cancellation/superseding AFTER expensive plan_operation completes
            # so a cancelled/superseded request never appends to shared cache.steps.
            if not SESSION.is_gen_active(req.side, eff_cancel_event):
                _commit_if_user_cancelled()
                yield {
                    "event": "cancelled",
                    "side": req.side,
                    "completed_op_ids": [s.op_id for s in local_steps],
                }
                return

            active_grid = op_grid
            active_stock = res.stock_after

            stock_b64, gw, gh = _encode_grid_f32(res.stock_after, src_grid=op_grid, bounds_grid=ref_grid)
            rest_b64, _, _ = _encode_grid_f32(res.rest_thickness, src_grid=op_grid, bounds_grid=ref_grid)
            payload = {
                "op_id": op.id,
                "stats": dict(res.stats.__dict__),
                "paths": _pack_moves_for_client(res),
                "stock_after_b64": stock_b64,
                "rest_thickness_b64": rest_b64,
                "grid_width": gw,
                "grid_height": gh,
            }
            new_step = CachedOpStep(
                op_id=op.id,
                step_sig=step_sigs[i],
                result=res,
                op_grid=op_grid,
                stock_after=res.stock_after,
                client_payload=payload,
                tool=tool,
                strategy=op.strategy,
                fine_stock_after=res.stock_after if (op_grid is ref_grid) else None,
            )
            _upsert_cached_step(local_steps, new_step)
            with SESSION._lock:
                if not SESSION.is_gen_active(req.side, eff_cancel_event):
                    if SESSION.is_gen_owner(req.side, eff_cancel_event):
                        SESSION.cam_cache[req.side] = cache
                        cache.steps = list(local_steps[:-1])
                        SESSION.cached_results[req.side] = [s.result for s in cache.steps]
                    yield {
                        "event": "cancelled",
                        "side": req.side,
                        "completed_op_ids": [s.op_id for s in local_steps[:-1]],
                    }
                    return
                SESSION.cam_cache[req.side] = cache
                cache.steps = list(local_steps)
            SESSION.schedule_path_optimization(req.side, op.id, step_sigs[i], res)
            computed_op_ids.append(op.id)
            yield {
                "event": "op",
                "index": i,
                "total_ops": total_ops,
                "cached": False,
                "operation": payload,
            }

        results = [s.result for s in local_steps]
        with SESSION._lock:
            if not SESSION.is_gen_active(req.side, eff_cancel_event):
                _commit_if_user_cancelled()
                yield {
                    "event": "cancelled",
                    "side": req.side,
                    "completed_op_ids": [s.op_id for s in local_steps],
                }
                return
            SESSION.cam_cache[req.side] = cache
            cache.steps = list(local_steps)
            SESSION.cached_results[req.side] = results

        total_time_sec = sum(r.stats.estimated_time_sec for r in results)
        total_cut_mm = sum(r.stats.cut_distance_mm for r in results)

        yield {
            "event": "done",
            "side": req.side,
            "total_estimated_time_sec": round(total_time_sec, 1),
            "total_cut_distance_mm": round(total_cut_mm, 1),
            "reused_op_ids": reused_op_ids,
            "computed_op_ids": computed_op_ids,
            "stale_op_ids": stale_op_ids,
            "warnings": warnings,
        }
    finally:
        if owned_cancel_event is not None:
            SESSION.clear_gen_cancel_event(req.side, owned_cancel_event)


@app.post("/api/generate-toolpaths")
def generate_toolpaths(req: GenerateToolpathsRequest) -> Dict:
    init_evt: Optional[Dict] = None
    done_evt: Optional[Dict] = None
    cancelled_evt: Optional[Dict] = None
    client_ops: List[Dict] = []
    for evt in _iter_generate_toolpaths_events(req):
        kind = evt.get("event")
        if kind == "init":
            init_evt = evt
        elif kind == "op":
            client_ops.append(evt["operation"])
        elif kind == "done":
            done_evt = evt
        elif kind == "cancelled":
            cancelled_evt = evt
    if cancelled_evt is not None or init_evt is None or done_evt is None:
        raise HTTPException(
            status_code=409,
            detail="Toolpath generation was cancelled or superseded by a newer request.",
        )
    return {
        "side": init_evt["side"],
        "grid_width": init_evt["grid_width"],
        "grid_height": init_evt["grid_height"],
        "x_min": init_evt["x_min"],
        "x_max": init_evt["x_max"],
        "y_min": init_evt["y_min"],
        "y_max": init_evt["y_max"],
        "blank_diameter": init_evt["blank_diameter"],
        "blank_thickness": init_evt["blank_thickness"],
        "cut_radius": init_evt["cut_radius"],
        "requested_grid_resolution": init_evt["requested_grid_resolution"],
        "effective_grid_resolution": init_evt["effective_grid_resolution"],
        "face_depth": init_evt["face_depth"],
        "target_z_b64": init_evt["target_z_b64"],
        "total_estimated_time_sec": done_evt["total_estimated_time_sec"],
        "total_cut_distance_mm": done_evt["total_cut_distance_mm"],
        "operations": client_ops,
        "reused_op_ids": done_evt["reused_op_ids"],
        "computed_op_ids": done_evt["computed_op_ids"],
        "stale_op_ids": done_evt["stale_op_ids"],
        "warnings": done_evt["warnings"],
    }


class CancelGenerateRequest(BaseModel):
    side: Optional[Literal["obverse", "reverse"]] = None


@app.post("/api/generate-toolpaths/cancel")
def cancel_generate_toolpaths(req: Optional[CancelGenerateRequest] = None) -> Dict:
    side = req.side if req is not None else None
    SESSION.cancel_generation(side)
    return {"cancelled": True}


@app.get("/api/path-opt/status")
def get_path_opt_status(
    side: Literal["obverse", "reverse"] = Query("obverse"),
) -> Dict:
    with SESSION._lock:
        cache = SESSION.cam_cache.get(side)
        valid_sigs = {st.op_id: st.step_sig for st in cache.steps} if cache is not None else {}
        pending_op_ids = [
            op_id
            for (s, op_id, sig) in SESSION._path_opt_pending.keys()
            if s == side and valid_sigs.get(op_id) == sig
        ]
        raw_opt = SESSION._path_opt_results.get(side, {})
        optimized = {
            op_id: entry
            for op_id, entry in raw_opt.items()
            if valid_sigs.get(op_id) == entry.get("step_sig")
        }
        return {
            "side": side,
            "pending_op_ids": pending_op_ids,
            "optimized": optimized,
        }


@app.post("/api/generate-toolpaths-stream")
def generate_toolpaths_stream(req: GenerateToolpathsRequest) -> StreamingResponse:
    cancel_event = SESSION.register_gen_cancel_event(req.side)
    it = _iter_generate_toolpaths_events(req, cancel_event=cancel_event)
    try:
        first_evt = next(it)
    except Exception:
        SESSION.clear_gen_cancel_event(req.side, cancel_event)
        raise

    def _ndjson_stream() -> Iterator[bytes]:
        try:
            yield (json.dumps(first_evt) + "\n").encode("utf-8")
            for evt in it:
                yield (json.dumps(evt) + "\n").encode("utf-8")
        except HTTPException as exc:
            yield (json.dumps({"event": "error", "detail": exc.detail}) + "\n").encode("utf-8")
        except Exception as exc:
            yield (json.dumps({"event": "error", "detail": str(exc)}) + "\n").encode("utf-8")
        finally:
            it.close()
            SESSION.clear_gen_cancel_event(req.side, cancel_event)

    return StreamingResponse(
        _ndjson_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _reconstruct_tool_from_mkr(
    tool_num: int,
    mkr_meta: Optional[Dict[str, object]],
    fallback_name: str = "",
) -> ToolDefinition:
    t_num = max(1, min(99, int(tool_num) if tool_num > 0 else 1))
    if not mkr_meta:
        return ToolDefinition(
            id=f"imported_t{t_num}",
            name=fallback_name or f"Imported Tool T{t_num}",
            tool_number=t_num,
            tool_type=ToolType.FLAT,
            category=ToolCategory.END_MILL,
            diameter=1.0,
            tip_diameter=0.0,
            included_angle_deg=30.0,
            flute_length=6.0,
        )

    raw_type = str(mkr_meta.get("type", "Flat End") or "Flat End").strip().lower()
    raw_name = str(mkr_meta.get("name", "") or fallback_name or f"Imported Tool T{t_num}").strip()
    diam = float(mkr_meta.get("diameter", 3.175) or 3.175)
    tip_d = float(mkr_meta.get("tipdiameter", 0.0) or 0.0)
    corner_r = float(mkr_meta.get("cornerradius", 0.0) or 0.0)
    angle = float(mkr_meta.get("angle", 0.0) or 0.0)
    half_angle = float(mkr_meta.get("halfAngle", 0.0) or 0.0)
    flute_len = float(mkr_meta.get("flutelength", 10.0) or 10.0)

    diam = max(0.05, min(25.4, diam))
    flute_len = max(0.2, min(50.0, flute_len))

    if "ball" in raw_type:
        ttype = ToolType.BALL
        tcat = ToolCategory.BALL_NOSE
        eff_tip = 0.0
        eff_angle = 30.0
    elif "v-bit" in raw_type or "chamfer" in raw_type:
        ttype = ToolType.V_ENGRAVE
        tcat = ToolCategory.CHAMFER
        eff_tip = max(0.0, min(diam, tip_d))
        eff_angle = max(0.0, min(160.0, angle if angle > 0.0 else (2.0 * half_angle if half_angle > 0.0 else 90.0)))
    elif "engrav" in raw_type:
        eff_angle = max(0.0, min(160.0, (2.0 * half_angle) if half_angle > 0.0 else (angle if angle > 0.0 else 30.0)))
        eff_tip = max(0.0, min(diam, tip_d))
        if corner_r > 1e-4 or "taper" in raw_name.lower() or "ball" in raw_name.lower():
            ttype = ToolType.TAPERED_BALL
            tcat = ToolCategory.BALL_NOSE
            if eff_tip <= 1e-5 and corner_r > 1e-4:
                eff_tip = min(diam, 2.0 * corner_r)
        else:
            ttype = ToolType.V_ENGRAVE
            tcat = ToolCategory.ENGRAVING
    else:
        ttype = ToolType.FLAT
        tcat = ToolCategory.END_MILL
        eff_tip = 0.0
        eff_angle = 30.0

    return ToolDefinition(
        id=f"imported_t{t_num}",
        name=raw_name,
        tool_number=t_num,
        tool_type=ttype,
        category=tcat,
        diameter=diam,
        tip_diameter=eff_tip,
        included_angle_deg=eff_angle,
        flute_length=flute_len,
    )


def _match_parsed_nc_ops(
    parsed: ParsedNcFile,
    ops_cfg: List[OperationParams],
    tools: List[ToolDefinition],
) -> List[Tuple[ParsedNcOp, Optional[OperationParams], ToolDefinition]]:
    op_by_id: Dict[str, OperationParams] = {o.id: o for o in ops_cfg}
    tool_by_id: Dict[str, ToolDefinition] = {t.id: t for t in tools}
    tool_by_num: Dict[int, ToolDefinition] = {int(t.tool_number): t for t in tools}
    enabled_ops = [o for o in ops_cfg if o.enabled]
    used_op_ids: set[str] = set()
    matched_list: List[Tuple[ParsedNcOp, Optional[OperationParams], ToolDefinition]] = []

    def _norm_name(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

    for p_idx, p_op in enumerate(parsed.ops):
        matched_op: Optional[OperationParams] = None
        if p_op.op_id and p_op.op_id in op_by_id and p_op.op_id not in used_op_ids:
            matched_op = op_by_id[p_op.op_id]

        if matched_op is None:
            p_name_norm = _norm_name(p_op.name)
            p_strat = (p_op.strategy or "").strip().lower()
            # 1) Match by tool_number + name or strategy among unused ops
            for cand in (*enabled_ops, *ops_cfg):
                if cand.id in used_op_ids:
                    continue
                cand_tool = tool_by_id.get(cand.tool_id)
                t_match = cand_tool is not None and (p_op.tool_number <= 0 or int(cand_tool.tool_number) == p_op.tool_number)
                if not t_match:
                    continue
                if p_name_norm and _norm_name(cand.name) == p_name_norm:
                    matched_op = cand
                    break
                if p_strat and cand.strategy.value == p_strat:
                    matched_op = cand
                    break

        if matched_op is None and p_op.tool_number > 0:
            # 2) Match by tool_number in order among unused enabled ops, then all ops
            for cand in (*enabled_ops, *ops_cfg):
                if cand.id in used_op_ids:
                    continue
                cand_tool = tool_by_id.get(cand.tool_id)
                if cand_tool is not None and int(cand_tool.tool_number) == p_op.tool_number:
                    matched_op = cand
                    break

        if matched_op is None and p_idx < len(enabled_ops) and enabled_ops[p_idx].id not in used_op_ids:
            cand = enabled_ops[p_idx]
            cand_tool = tool_by_id.get(cand.tool_id)
            if p_op.tool_number <= 0 or (cand_tool is not None and int(cand_tool.tool_number) == p_op.tool_number):
                matched_op = cand

        if matched_op is not None:
            used_op_ids.add(matched_op.id)

        matched_tool: Optional[ToolDefinition] = None
        if matched_op is not None and matched_op.tool_id in tool_by_id:
            matched_tool = tool_by_id[matched_op.tool_id]
        elif p_op.tool_number in tool_by_num:
            matched_tool = tool_by_num[p_op.tool_number]
        else:
            matched_tool = _reconstruct_tool_from_mkr(
                p_op.tool_number,
                parsed.tools_by_number.get(p_op.tool_number),
                fallback_name=p_op.tool_name,
            )

        matched_list.append((p_op, matched_op, matched_tool))

    return matched_list


def _inspect_nc_prior_ops(
    parsed: ParsedNcFile,
    proj: CoinProject,
    side: Literal["obverse", "reverse"],
) -> Dict[str, Any]:
    """
    Analyze a parsed `.nc` file against the enabled operations on `side` and `SESSION.cam_cache[side]`.
    Returns matched entries, prior enabled ops before the earliest matched op, and which leading
    prior ops are already cached with matching `step_sig`.
    """
    ops_cfg = proj.operations_obverse if side == "obverse" else proj.operations_reverse
    enabled_ops = [o for o in ops_cfg if o.enabled]
    tool_map: Dict[str, ToolDefinition] = {t.id: t for t in proj.tools}
    valid_enabled = [o for o in enabled_ops if o.tool_id in tool_map]

    matched_entries = _match_parsed_nc_ops(parsed, ops_cfg, proj.tools)
    env_sig = _compute_side_env_sig(proj, side, SESSION.assets, SESSION.overlay_images)
    enabled_step_sigs, later_ops_by_idx = _compute_step_sigs_and_lookahead(
        env_sig, valid_enabled, tool_map, proj.blank
    )

    enabled_idx_by_id = {o.id: idx for idx, o in enumerate(valid_enabled)}
    matched_enabled_indices = [
        enabled_idx_by_id[m_op.id]
        for _, m_op, _ in matched_entries
        if m_op is not None and m_op.id in enabled_idx_by_id
    ]
    first_enabled_idx = min(matched_enabled_indices) if matched_enabled_indices else 0
    prior_ops = valid_enabled[:first_enabled_idx]

    cache = SESSION.cam_cache.get(side)
    cached_prior_len = 0
    if cache is not None and cache.env_sig == env_sig and prior_ops:
        for i in range(len(prior_ops)):
            if i < len(cache.steps) and cache.steps[i].step_sig == enabled_step_sigs[i]:
                cached_prior_len += 1
            else:
                break

    cached_prior_ops = prior_ops[:cached_prior_len]
    missing_prior_ops = prior_ops[cached_prior_len:]
    return {
        "ops_cfg": ops_cfg,
        "enabled_ops": enabled_ops,
        "tool_map": tool_map,
        "valid_enabled": valid_enabled,
        "matched_entries": matched_entries,
        "env_sig": env_sig,
        "enabled_step_sigs": enabled_step_sigs,
        "later_ops_by_idx": later_ops_by_idx,
        "first_enabled_idx": first_enabled_idx,
        "prior_ops": prior_ops,
        "cached_prior_len": cached_prior_len,
        "cached_prior_ops": cached_prior_ops,
        "missing_prior_ops": missing_prior_ops,
    }


@app.post("/api/import-nc/inspect")
async def import_nc_inspect(
    file: UploadFile = File(...),
    side: Literal["obverse", "reverse"] = Form("obverse"),
) -> Dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded .nc file is empty.")
    fname = file.filename or "imported.nc"
    nc_text = raw.decode("utf-8", errors="replace")
    parsed = parse_coincam_nc_file(nc_text)
    if not parsed.ops:
        raise HTTPException(status_code=400, detail="No toolpath operations found in uploaded .nc file.")

    with SESSION._lock:
        proj = SESSION.project.model_copy(deep=True)
        _ensure_tool_categories(proj.tools)
        info = _inspect_nc_prior_ops(parsed, proj, side)

    matched_ops = []
    for idx, (p_op, m_op, _) in enumerate(info["matched_entries"]):
        eff_id = m_op.id if m_op is not None else (p_op.op_id or f"imported_op_{idx + 1}")
        eff_name = m_op.name if m_op is not None else p_op.name
        if m_op is not None:
            eff_strat = m_op.strategy.value
        else:
            try:
                eff_strat = StrategyType(p_op.strategy).value if p_op.strategy else StrategyType.SPIRAL_FINISH.value
            except ValueError:
                eff_strat = StrategyType.SPIRAL_FINISH.value
        matched_ops.append(
            {
                "index": idx,
                "name": eff_name,
                "op_id": eff_id,
                "strategy": eff_strat,
            }
        )

    cached_prior = [{"id": o.id, "name": o.name} for o in info["cached_prior_ops"]]
    missing_prior = [
        {"id": o.id, "name": o.name, "strategy": o.strategy.value}
        for o in info["missing_prior_ops"]
    ]
    return {
        "ok": True,
        "side": side,
        "filename": fname,
        "matched_ops": matched_ops,
        "missing_prior_ops": missing_prior,
        "cached_prior_ops": cached_prior,
        "can_reuse_cached_prior": len(cached_prior) > 0,
        "warnings": list(parsed.warnings),
    }


def _iter_import_nc_events(
    parsed: ParsedNcFile,
    side: Literal["obverse", "reverse"],
    filename: str,
    cancel_event: Optional[threading.Event] = None,
    prior_mode: Literal["reuse_or_raw", "generate_missing", "raw_blank"] = "reuse_or_raw",
) -> Iterator[Dict]:
    with SESSION._lock:
        proj = SESSION.project.model_copy(deep=True)
        _ensure_tool_categories(proj.tools)

    side_setup = proj.obverse if side == "obverse" else proj.reverse
    info = _inspect_nc_prior_ops(parsed, proj, side)
    enabled_ops: List[OperationParams] = info["enabled_ops"]
    tool_map: Dict[str, ToolDefinition] = info["tool_map"]
    valid_enabled: List[OperationParams] = info["valid_enabled"]
    matched_entries = info["matched_entries"]
    env_sig: str = info["env_sig"]
    enabled_step_sigs: List[str] = info["enabled_step_sigs"]
    later_ops_by_idx = info["later_ops_by_idx"]
    prior_ops: List[OperationParams] = info["prior_ops"]
    cached_prior_len: int = info["cached_prior_len"]

    with SESSION._lock:
        cache = SESSION.cam_cache.get(side)
        if cache is None or cache.env_sig != env_sig:
            cache = SideCamCache(env_sig=env_sig)
            if SESSION.is_gen_active(side, cancel_event):
                SESSION.cam_cache[side] = cache
            cached_prior_len = 0
        existing_steps = list(cache.steps)

    if cache.fine_grid is None:
        cache.fine_grid = create_coin_grid(proj.blank)
    if cache.fine_target_z is None or cache.fine_norm is None:
        fine_norm = SESSION.get_norm_relief(side, cache.fine_grid, project=proj)
        cache.fine_norm = fine_norm
        cache.fine_target_z = build_target_surface_z(
            fine_norm, cache.fine_grid, side_setup, overlay_images=SESSION._side_overlay_images_map(side)
        )

    ref_grid = cache.fine_grid
    ref_target_z = cache.fine_target_z
    fine_dx = float(ref_grid.dx)
    requested_dx = float(proj.blank.grid_resolution)
    fine_blank = (
        proj.blank.model_copy(update={"grid_resolution": fine_dx})
        if abs(fine_dx - requested_dx) > 1e-12
        else proj.blank
    )
    rough_dx = max(fine_dx, 0.04)
    use_split_rough_grid = rough_dx > (fine_dx + 1e-6)
    rough_blank = (
        proj.blank.model_copy(update={"grid_resolution": rough_dx})
        if use_split_rough_grid
        else fine_blank
    )

    def get_fine_env() -> Tuple[CoinGrid, np.ndarray]:
        return ref_grid, ref_target_z

    def get_rough_env() -> Tuple[CoinGrid, np.ndarray]:
        if not use_split_rough_grid:
            return get_fine_env()
        if cache.rough_grid is None or cache.rough_target_z is None:
            cache.rough_grid = create_coin_grid(rough_blank)
            rough_norm = SESSION.get_norm_relief(side, cache.rough_grid, project=proj)
            cache.rough_target_z = build_target_surface_z(
                rough_norm, cache.rough_grid, side_setup, overlay_images=SESSION._side_overlay_images_map(side)
            )
        return cache.rough_grid, cache.rough_target_z

    if not cache.target_z_b64 or cache.target_grid_w <= 0 or cache.target_grid_h <= 0:
        cache.target_z_b64, cache.target_grid_w, cache.target_grid_h = _encode_grid_f32(
            ref_target_z, src_grid=ref_grid, bounds_grid=ref_grid
        )

    warnings: List[str] = []
    if fine_dx > requested_dx * 1.001:
        req_dx_label = f"{requested_dx:.5f}".rstrip("0").rstrip(".") or f"{requested_dx:g}"
        warnings.append(
            f"Finish CAM resolution {req_dx_label} mm capped at {fine_dx:.4f} mm "
            f"for Ø{proj.blank.diameter:g} mm blank ({MAX_GRID_SIDE:,}×{MAX_GRID_SIDE:,} max RAM grid)."
        )
    warnings.extend(parsed.warnings)

    # Decide prior op handling according to `prior_mode`
    if prior_mode == "raw_blank" or not prior_ops:
        reused_prior_steps: List[CachedOpStep] = []
        generate_prior_indices: List[int] = []
    elif prior_mode == "generate_missing":
        reused_prior_steps = list(existing_steps[:cached_prior_len])
        generate_prior_indices = list(range(cached_prior_len, len(prior_ops)))
    else:  # "reuse_or_raw"
        reused_prior_steps = list(existing_steps[:cached_prior_len])
        generate_prior_indices = []

    for i, step in enumerate(reused_prior_steps):
        op = prior_ops[i]
        tool = tool_map[op.tool_id]
        step.result.stats.operation_name = op.name
        step.result.stats.tool_name = tool.name
        step.client_payload["stats"] = dict(step.result.stats.__dict__)

    reused_op_ids = [s.op_id for s in reused_prior_steps]
    generated_prior_ids_planned = [prior_ops[idx].id for idx in generate_prior_indices]
    imported_ids_set = {
        (m_op.id if m_op is not None else (p_op.op_id or f"imported_op_{idx + 1}"))
        for idx, (p_op, m_op, _) in enumerate(matched_entries)
    }
    covered_ids = set(reused_op_ids) | set(generated_prior_ids_planned) | imported_ids_set
    stale_op_ids = [o.id for o in enabled_ops if o.id not in covered_ids]

    local_steps: List[CachedOpStep] = list(reused_prior_steps)
    with SESSION._lock:
        if not SESSION.is_gen_active(side, cancel_event):
            yield {
                "event": "cancelled",
                "side": side,
                "completed_op_ids": [s.op_id for s in local_steps],
            }
            return
        SESSION.cam_cache[side] = cache
        cache.steps = list(local_steps)
    SESSION.cancel_path_opt(
        side,
        keep_keys={(side, s.op_id, s.step_sig) for s in local_steps},
    )
    total_ops = len(reused_prior_steps) + len(generate_prior_indices) + len(matched_entries)

    yield {
        "event": "init",
        "side": side,
        "total_ops": total_ops,
        "grid_width": cache.target_grid_w,
        "grid_height": cache.target_grid_h,
        "x_min": float(ref_grid.xs[0]),
        "x_max": float(ref_grid.xs[-1]),
        "y_min": float(ref_grid.ys[0]),
        "y_max": float(ref_grid.ys[-1]),
        "blank_diameter": proj.blank.diameter,
        "blank_thickness": proj.blank.thickness,
        "cut_radius": ref_grid.cut_radius,
        "requested_grid_resolution": requested_dx,
        "effective_grid_resolution": round(fine_dx, 6),
        "face_depth": float(side_setup.face_depth),
        "target_z_b64": cache.target_z_b64,
        "reused_op_ids": list(reused_op_ids),
        "stale_op_ids": stale_op_ids,
        "warnings": list(warnings),
        "imported": True,
        "prior_mode": prior_mode,
        "filename": filename,
        "z_shift_mm": round(parsed.z_shift_mm, 5),
        "has_baked_tps_warp": bool(parsed.has_baked_tps_warp),
        "has_coincam_tags": bool(parsed.has_coincam_tags),
    }

    # 1) Emit reused cached prior ops
    for idx, step in enumerate(reused_prior_steps):
        yield {
            "event": "op",
            "index": idx,
            "total_ops": total_ops,
            "cached": True,
            "imported": False,
            "operation": step.client_payload,
        }

    def _commit_import_if_user_cancelled() -> None:
        with SESSION._lock:
            if SESSION.is_gen_owner(side, cancel_event):
                SESSION.cam_cache[side] = cache
                cache.steps = list(local_steps)
                SESSION.cached_results[side] = [s.result for s in local_steps]

    # 2) Generate any missing prior enabled ops when prior_mode == "generate_missing"
    generated_prior_op_ids: List[str] = []
    if generate_prior_indices:
        if local_steps:
            active_grid: Optional[CoinGrid] = local_steps[-1].op_grid
            active_stock: Optional[np.ndarray] = local_steps[-1].stock_after
        else:
            active_grid = None
            active_stock = None
        reachability_cache: Dict[Tuple, object] = {}
        mesh_tris_coin = _build_coin_space_mesh_tris(side, proj, side_setup, ref_grid)

        for k in generate_prior_indices:
            if not SESSION.is_gen_active(side, cancel_event):
                _commit_import_if_user_cancelled()
                yield {
                    "event": "cancelled",
                    "side": side,
                    "completed_op_ids": [s.op_id for s in local_steps],
                }
                return

            op = prior_ops[k]
            tool = tool_map[op.tool_id]
            is_rough_stage = op.strategy in (StrategyType.FACE_TOP, StrategyType.WATERLINE_ROUGH)
            if is_rough_stage and use_split_rough_grid:
                op_grid, op_target_z = get_rough_env()
                op_blank = rough_blank
            else:
                op_grid, op_target_z = get_fine_env()
                op_blank = fine_blank

            if active_stock is None or active_grid is None:
                op_stock_in = np.zeros(op_grid.shape, dtype=np.float32)
            elif active_grid.dx != op_grid.dx or active_stock.shape != op_grid.shape:
                if active_grid.dx > op_grid.dx + 1e-7:
                    op_stock_in = _reconstruct_stock_on_grid(
                        cache_steps=local_steps,
                        up_to_idx=len(local_steps),
                        dst_grid=op_grid,
                        run_ops=valid_enabled,
                        tool_map=tool_map,
                        is_canonical_fine=(op_grid is ref_grid),
                    )
                else:
                    op_stock_in = _resample_grid_bilinear(active_stock, active_grid, op_grid)
                outer_ring = active_grid.blank_mask & ~active_grid.cut_mask
                if proj.blank.rim_margin > 1e-5 and float(active_stock[outer_ring].min(initial=0.0)) >= -1e-4:
                    op_stock_in[~op_grid.cut_mask] = 0.0
            else:
                op_stock_in = active_stock.copy()

            aniso_img_grid: Optional[np.ndarray] = None
            aniso_img_b_grid: Optional[np.ndarray] = None
            if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE:
                if op.aniso_source == "image":
                    aniso_entry = SESSION.aniso_images.get(f"{side}:{op.id}")
                    if aniso_entry is not None:
                        aniso_img_grid = sample_image_relief_transformed(
                            aniso_entry.decoded_img, op_grid, setup=side_setup
                        )
                eff_map = op.aniso_mapping_mode or side_setup.aniso_mapping_mode
                if eff_map == "two_image_flip":
                    b_entry = SESSION.aniso_images.get(f"{side}:image_b")
                    if b_entry is not None:
                        aniso_img_b_grid = sample_aniso_image_b_for_side(
                            b_entry.decoded_img, op_grid, side_setup
                        )

            res = plan_operation(
                op=op,
                tool=tool,
                target_z=op_target_z,
                current_stock_z=op_stock_in,
                grid=op_grid,
                blank=op_blank,
                face_depth=side_setup.face_depth,
                side_setup=side_setup,
                later_ops=later_ops_by_idx[k] or None,
                reachability_cache=reachability_cache,
                mesh_tris_coin=mesh_tris_coin,
                norm_relief=cache.fine_norm if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE else None,
                aniso_image_norm=aniso_img_grid,
                aniso_image_b_norm=aniso_img_b_grid,
                overlay_images=SESSION._side_overlay_images_map(side) if op.strategy == StrategyType.ANISOTROPIC_ENGRAVE else None,
            )
            if not SESSION.is_gen_active(side, cancel_event):
                _commit_import_if_user_cancelled()
                yield {
                    "event": "cancelled",
                    "side": side,
                    "completed_op_ids": [s.op_id for s in local_steps],
                }
                return

            active_grid = op_grid
            active_stock = res.stock_after

            stock_b64, gw, gh = _encode_grid_f32(res.stock_after, src_grid=op_grid, bounds_grid=ref_grid)
            rest_b64, _, _ = _encode_grid_f32(res.rest_thickness, src_grid=op_grid, bounds_grid=ref_grid)
            payload = {
                "op_id": op.id,
                "stats": dict(res.stats.__dict__),
                "paths": _pack_moves_for_client(res),
                "stock_after_b64": stock_b64,
                "rest_thickness_b64": rest_b64,
                "grid_width": gw,
                "grid_height": gh,
            }
            new_prior_step = CachedOpStep(
                op_id=op.id,
                step_sig=enabled_step_sigs[k],
                result=res,
                op_grid=op_grid,
                stock_after=res.stock_after,
                client_payload=payload,
                tool=tool,
                strategy=op.strategy,
                fine_stock_after=res.stock_after if (op_grid is ref_grid) else None,
            )
            _upsert_cached_step(local_steps, new_prior_step)
            with SESSION._lock:
                if not SESSION.is_gen_active(side, cancel_event):
                    if SESSION.is_gen_owner(side, cancel_event):
                        SESSION.cam_cache[side] = cache
                        cache.steps = list(local_steps[:-1])
                        SESSION.cached_results[side] = [s.result for s in cache.steps]
                    yield {
                        "event": "cancelled",
                        "side": side,
                        "completed_op_ids": [s.op_id for s in local_steps[:-1]],
                    }
                    return
                SESSION.cam_cache[side] = cache
                cache.steps = list(local_steps)
            SESSION.schedule_path_optimization(side, op.id, enabled_step_sigs[k], res)
            generated_prior_op_ids.append(op.id)
            yield {
                "event": "op",
                "index": k,
                "total_ops": total_ops,
                "cached": False,
                "imported": False,
                "operation": payload,
            }

    # 3) Prepare fine-grid starting stock for imported .nc ops
    if local_steps:
        last_step = local_steps[-1]
        if last_step.fine_stock_after is not None and last_step.fine_stock_after.shape == ref_grid.shape:
            stock_work = last_step.fine_stock_after.copy()
        elif last_step.op_grid.shape == ref_grid.shape and abs(last_step.op_grid.dx - ref_grid.dx) <= 1e-7:
            stock_work = last_step.stock_after.copy()
        else:
            stock_work = _reconstruct_stock_on_grid(
                cache_steps=local_steps,
                up_to_idx=len(local_steps),
                dst_grid=ref_grid,
                run_ops=valid_enabled,
                tool_map=tool_map,
                is_canonical_fine=True,
            )
    else:
        stock_work = np.zeros(ref_grid.shape, dtype=np.float32)

    prior_count = len(local_steps)
    ordered_prefix_ok = prior_count == len(prior_ops)
    cut_cells = max(1, int(ref_grid.cut_mask.sum()))
    imported_op_ids: List[str] = []

    for i, (p_op, matched_op, matched_tool) in enumerate(matched_entries):
        if not SESSION.is_gen_active(side, cancel_event):
            _commit_import_if_user_cancelled()
            yield {
                "event": "cancelled",
                "side": side,
                "completed_op_ids": [s.op_id for s in local_steps],
            }
            return

        out_idx = prior_count + i
        eff_op_id = matched_op.id if matched_op is not None else (p_op.op_id or f"imported_op_{i + 1}")
        eff_op_name = matched_op.name if matched_op is not None else p_op.name
        if matched_op is not None:
            eff_strategy: StrategyType = matched_op.strategy
        else:
            try:
                eff_strategy = StrategyType(p_op.strategy) if p_op.strategy else StrategyType.SPIRAL_FINISH
            except ValueError:
                eff_strategy = StrategyType.SPIRAL_FINISH

        if (
            ordered_prefix_ok
            and matched_op is not None
            and out_idx < len(valid_enabled)
            and matched_op.id == valid_enabled[out_idx].id
        ):
            step_sig = enabled_step_sigs[out_idx]
        else:
            ordered_prefix_ok = False
            step_sig = hashlib.sha256(f"imported_nc|{env_sig}|{out_idx}|{eff_op_id}".encode("utf-8")).hexdigest()

        prev_stock = stock_work.copy()
        seg_arr = extract_cut_plunge_segments_soa(p_op.move_xyz, p_op.move_kind)
        if seg_arr.shape[0] > 0:
            prev_blank_out = (
                stock_work[~ref_grid.blank_mask].copy()
                if eff_strategy == StrategyType.CHAMFER_RIM
                else None
            )
            stamp_toolpath_into_stock(stock_work, seg_arr, ref_grid, tool=matched_tool)
            if prev_blank_out is not None:
                stock_work[~ref_grid.blank_mask] = prev_blank_out

        if not SESSION.is_gen_active(side, cancel_event):
            _commit_import_if_user_cancelled()
            yield {
                "event": "cancelled",
                "side": side,
                "completed_op_ids": [s.op_id for s in local_steps],
            }
            return

        stock_after_copy = stock_work.copy()
        vol_removed = float(np.maximum(0.0, prev_stock - stock_after_copy)[ref_grid.blank_mask].sum()) * (
            ref_grid.dx ** 2
        )
        rest_thick = np.maximum(0.0, stock_after_copy - ref_target_z).astype(np.float32)
        rest_thick[~ref_grid.cut_mask] = 0.0
        uncut_cells = int((rest_thick[ref_grid.cut_mask] > 0.02).sum())
        uncut_pct = 100.0 * uncut_cells / cut_cells

        stats = OperationStats(
            operation_id=eff_op_id,
            operation_name=eff_op_name,
            tool_name=matched_tool.name,
            strategy=eff_strategy.value,
            cut_distance_mm=p_op.stats.cut_distance_mm,
            rapid_distance_mm=p_op.stats.rapid_distance_mm,
            plunge_distance_mm=p_op.stats.plunge_distance_mm,
            estimated_time_sec=p_op.stats.estimated_time_sec,
            pre_relief_passes=p_op.stats.pre_relief_passes,
            pre_relief_cut_mm=p_op.stats.pre_relief_cut_mm,
            main_cut_mm=p_op.stats.main_cut_mm,
            air_cut_saved_pct=0.0,
            volume_removed_mm3=round(vol_removed, 2),
            remaining_uncut_area_pct=round(uncut_pct, 1),
        )
        res = OperationResult(
            op_id=eff_op_id,
            moves=None,
            chains=[],
            stats=stats,
            stock_after=stock_after_copy,
            rest_thickness=rest_thick,
            move_xyz=p_op.move_xyz,
            move_kind=p_op.move_kind,
            move_role=p_op.move_role,
        )

        stock_b64, gw, gh = _encode_grid_f32(stock_after_copy, src_grid=ref_grid, bounds_grid=ref_grid)
        rest_b64, _, _ = _encode_grid_f32(rest_thick, src_grid=ref_grid, bounds_grid=ref_grid)
        payload = {
            "op_id": eff_op_id,
            "stats": dict(stats.__dict__),
            "paths": _pack_moves_for_client(res),
            "stock_after_b64": stock_b64,
            "rest_thickness_b64": rest_b64,
            "grid_width": gw,
            "grid_height": gh,
        }
        new_imp_step = CachedOpStep(
            op_id=eff_op_id,
            step_sig=step_sig,
            result=res,
            op_grid=ref_grid,
            stock_after=stock_after_copy,
            client_payload=payload,
            tool=matched_tool,
            strategy=eff_strategy,
            fine_stock_after=stock_after_copy,
        )
        _upsert_cached_step(local_steps, new_imp_step)
        with SESSION._lock:
            if not SESSION.is_gen_active(side, cancel_event):
                if SESSION.is_gen_owner(side, cancel_event):
                    SESSION.cam_cache[side] = cache
                    cache.steps = list(local_steps[:-1])
                    SESSION.cached_results[side] = [s.result for s in cache.steps]
                yield {
                    "event": "cancelled",
                    "side": side,
                    "completed_op_ids": [s.op_id for s in local_steps[:-1]],
                }
                return
            SESSION.cam_cache[side] = cache
            cache.steps = list(local_steps)
        imported_op_ids.append(eff_op_id)
        yield {
            "event": "op",
            "index": out_idx,
            "total_ops": total_ops,
            "cached": False,
            "imported": True,
            "operation": payload,
        }

    results = [s.result for s in local_steps]
    with SESSION._lock:
        if not SESSION.is_gen_active(side, cancel_event):
            _commit_import_if_user_cancelled()
            yield {
                "event": "cancelled",
                "side": side,
                "completed_op_ids": [s.op_id for s in local_steps],
            }
            return
        SESSION.cam_cache[side] = cache
        cache.steps = list(local_steps)
        SESSION.cached_results[side] = results

    total_time_sec = sum(r.stats.estimated_time_sec for r in results)
    total_cut_mm = sum(r.stats.cut_distance_mm for r in results)

    yield {
        "event": "done",
        "side": side,
        "total_estimated_time_sec": round(total_time_sec, 1),
        "total_cut_distance_mm": round(total_cut_mm, 1),
        "reused_op_ids": list(reused_op_ids),
        "computed_op_ids": generated_prior_op_ids + imported_op_ids,
        "imported_op_ids": imported_op_ids,
        "stale_op_ids": stale_op_ids,
        "warnings": warnings,
        "imported": True,
        "prior_mode": prior_mode,
        "filename": filename,
    }


@app.post("/api/import-nc-stream")
async def import_nc_stream(
    file: UploadFile = File(...),
    side: Literal["obverse", "reverse"] = Form("obverse"),
    prior_mode: Literal["reuse_or_raw", "generate_missing", "raw_blank"] = Form("reuse_or_raw"),
) -> StreamingResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded .nc file is empty.")
    fname = file.filename or "imported.nc"
    nc_text = raw.decode("utf-8", errors="replace")
    parsed = parse_coincam_nc_file(nc_text)
    if not parsed.ops:
        raise HTTPException(status_code=400, detail="No toolpath operations found in uploaded .nc file.")

    cancel_event = SESSION.register_gen_cancel_event(side)
    it = _iter_import_nc_events(
        parsed,
        side=side,
        filename=fname,
        cancel_event=cancel_event,
        prior_mode=prior_mode,
    )
    try:
        first_evt = next(it)
    except Exception:
        SESSION.clear_gen_cancel_event(side, cancel_event)
        raise

    def _ndjson_stream() -> Iterator[bytes]:
        try:
            yield (json.dumps(first_evt) + "\n").encode("utf-8")
            for evt in it:
                yield (json.dumps(evt) + "\n").encode("utf-8")
        except HTTPException as exc:
            yield (json.dumps({"event": "error", "detail": exc.detail}) + "\n").encode("utf-8")
        except Exception as exc:
            yield (json.dumps({"event": "error", "detail": str(exc)}) + "\n").encode("utf-8")
        finally:
            it.close()
            SESSION.clear_gen_cancel_event(side, cancel_event)

    return StreamingResponse(
        _ndjson_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class AutoLevelPreviewRequest(BaseModel):
    blank: BlankSetup
    autolevel: AutoLevelConfig
    side: Literal["obverse", "reverse"] = "obverse"
    side_setup: Optional[SideReliefSetup] = None


@app.post("/api/autolevel/preview")
def autolevel_preview(req: AutoLevelPreviewRequest) -> Dict:
    SESSION.project.blank = req.blank
    SESSION.project.autolevel = req.autolevel
    diam = req.blank.diameter
    al = req.autolevel
    side_setup = req.side_setup or (
        SESSION.project.obverse if req.side == "obverse" else SESSION.project.reverse
    )

    px, py = compute_z_probe_xy(req.blank, side_setup, al)
    _, _z_summary = build_z_probe_gcode_lines(req.blank, side_setup, al)
    preview_str = (
        f"G0 X{px:.3f} Y{py:.3f} → G38.2 F{al.z_probe_fast_feed:.0f}/{al.z_probe_slow_feed:.0f} "
        f"→ G10 L20 P1 Z{al.z_probe_offset:.3f}"
    )

    g32 = compute_inscribed_g32(diam, al)
    circ_pts = generate_circular_probe_xy(diam, al)
    meas = al.measurements_obverse if req.side == "obverse" else al.measurements_reverse
    valid_meas = [m for m in meas if m.z is not None]

    warp_b64 = ""
    warp_w = 0
    warp_h = 0
    z_span = 0.0
    if len(valid_meas) >= 3:
        tps = ThinPlateSplineSurface(valid_meas)
        warp_blank = req.blank.model_copy(update={"grid_resolution": max(float(req.blank.grid_resolution), 0.20)})
        grid = create_coin_grid(warp_blank)
        xx, yy = np.meshgrid(grid.xs, grid.ys)
        wz = tps.evaluate_xy(xx, yy)
        wz[~grid.blank_mask] = 0.0
        warp_b64, warp_w, warp_h = _encode_grid_f32(wz, max_dim=161)
        zs = [float(m.z) for m in valid_meas]
        z_span = round(max(zs) - min(zs), 5)

    return {
        "mode": al.mode.value,
        "z_probe": {
            "enabled": bool(al.z_probe_enabled),
            "location": al.z_probe_location,
            "x": px,
            "y": py,
            "offset": round(float(al.z_probe_offset), 4),
            "command_preview": preview_str,
        },
        "inscribed_g32": {
            "command": g32.gcode_command,
            "x0": g32.x0,
            "y0": g32.y0,
            "width_a": g32.width_a,
            "length_b": g32.length_b,
            "safe_radius": g32.safe_radius,
            "coverage_area_pct": g32.coverage_area_pct,
            "points_xy": g32.probe_points_xy,
        },
        "circular_probe": {
            "safe_radius": round(0.5 * diam - al.edge_margin, 4),
            "points_xy": circ_pts,
            "measured_count": len(valid_meas),
            "measurements": [m.model_dump() for m in valid_meas],
            "z_span_mm": z_span,
            "warp_grid_b64": warp_b64,
            "warp_grid_w": warp_w,
            "warp_grid_h": warp_h,
        },
    }


@app.post("/api/autolevel/probe-gcode")
def get_circular_probe_gcode(req: AutoLevelPreviewRequest) -> Dict:
    gcode = generate_circular_probe_gcode(req.blank.diameter, req.autolevel, side_label=req.side)
    fname = f"probe_circular_{int(round(req.blank.diameter))}mm_{req.side}.nc"
    return {"filename": fname, "gcode": gcode}


class ParseProbeLogRequest(BaseModel):
    blank_diameter: float
    autolevel: AutoLevelConfig
    side: Literal["obverse", "reverse"] = "obverse"
    log_text: str


@app.post("/api/autolevel/parse-log")
def parse_probe_log_endpoint(req: ParseProbeLogRequest) -> Dict:
    expected = generate_circular_probe_xy(req.blank_diameter, req.autolevel)
    try:
        parsed = parse_probe_log_text(req.log_text, expected_xy=expected)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.side == "obverse":
        SESSION.project.autolevel.measurements_obverse = parsed
    else:
        SESSION.project.autolevel.measurements_reverse = parsed
    SESSION._save_persisted_session()

    zs = [float(m.z) for m in parsed if m.z is not None]
    span = round(max(zs) - min(zs), 5) if zs else 0.0
    return {
        "ok": True,
        "count": len(parsed),
        "z_span_mm": span,
        "measurements": [m.model_dump() for m in parsed],
    }


# --- Direct Makera Z1 Machine Endpoints ---

@app.get("/api/machine/ports")
def list_ports() -> Dict:
    return {"ports": SESSION.machine.list_serial_ports()}


@app.get("/api/machine/status")
def machine_status() -> Dict:
    st = SESSION.machine.status()
    prb = SESSION.machine.probe_state
    if prb.completed and prb.measurements:
        if prb.side == "obverse":
            SESSION.project.autolevel.measurements_obverse = list(prb.measurements)
        else:
            SESSION.project.autolevel.measurements_reverse = list(prb.measurements)
    return st


class MachineConnectRequest(BaseModel):
    connection_type: Literal["serial", "wifi", "simulator"]
    serial_port: str = "COM3"
    baudrate: int = 115200
    wifi_host: str = "192.168.1.100"
    wifi_port: int = 2222


@app.post("/api/machine/connect")
def machine_connect(req: MachineConnectRequest) -> Dict:
    try:
        if req.connection_type == "serial":
            SESSION.machine.connect_serial(req.serial_port, req.baudrate)
        elif req.connection_type == "wifi":
            SESSION.machine.connect_wifi(req.wifi_host, req.wifi_port)
        else:
            SESSION.machine.connect_simulator()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection failed: {exc}") from exc
    return SESSION.machine.status()


@app.post("/api/machine/disconnect")
def machine_disconnect() -> Dict:
    SESSION.machine.disconnect()
    return SESSION.machine.status()


class StartLiveProbeRequest(BaseModel):
    blank_diameter: float
    autolevel: AutoLevelConfig
    side: Literal["obverse", "reverse"] = "obverse"


@app.post("/api/machine/probe/start")
def machine_start_probe(req: StartLiveProbeRequest) -> Dict:
    SESSION.project.autolevel = req.autolevel
    try:
        SESSION.machine.start_live_circular_probe(req.blank_diameter, req.autolevel, side=req.side)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SESSION.machine.status()


@app.post("/api/machine/probe/abort")
def machine_abort_probe() -> Dict:
    SESSION.machine.abort_probe()
    return SESSION.machine.status()


class ExportGcodeRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"
    thumbnail_png_b64: Optional[str] = None
    selected_op_ids: Optional[List[str]] = None
    only_cached: bool = False
    zero_at_post_facing_rim: bool = False
    z_offset_mm: float = Field(default=0.0, ge=-10.0, le=10.0)
    include_coincam_tags: Optional[bool] = None
    skip_tool_change: bool = False


class ExportAnisotropicSvgRequest(BaseModel):
    op_id: Optional[str] = None
    include_outline: bool = True
    project: Optional[CoinProject] = None


def _ensure_results_for_side(project: CoinProject, side: Literal["obverse", "reverse"]) -> List[OperationResult]:
    generate_toolpaths(
        GenerateToolpathsRequest(
            project=project,
            side=side,
            force_regenerate=False,
            up_to_op_id=None,
            force_target_op=False,
        )
    )
    return SESSION.cached_results.get(side, [])


def _push_exported_gcode_to_monitor(
    files,
    monitor_base_url: Optional[str] = None,
    wait: bool = False,
) -> None:
    """Best-effort, non-blocking HTTP push of exported `.nc` files to standalone `z1-monitor` (`:8421`)."""
    if not files:
        return
    if monitor_base_url is None:
        if WorkspaceSession._is_test_environment() and "Z1_MONITOR_URL" not in os.environ:
            return
        raw_url = os.environ.get("Z1_MONITOR_URL", "http://127.0.0.1:8421").strip().rstrip("/")
    else:
        raw_url = str(monitor_base_url).strip().rstrip("/")

    if not raw_url or raw_url.lower() in ("0", "off", "none", "false"):
        return
    base_url = raw_url[: -len("/monitor")].rstrip("/") if raw_url.endswith("/monitor") else raw_url
    endpoint = f"{base_url}/api/monitor/load-nc"

    def _worker() -> None:
        for idx, f in enumerate(files):
            payload = json.dumps(
                {
                    "filename": f.filename,
                    "content": f.content,
                    "source": "coincam",
                    "select": idx == 0,
                }
            ).encode("utf-8")
            req_obj = urllib.request.Request(
                endpoint,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req_obj, timeout=1.0) as resp:
                    resp.read()
            except (OSError, ValueError):
                pass

    if wait:
        _worker()
    else:
        threading.Thread(target=_worker, name="coincam-z1-monitor-push", daemon=True).start()


@app.post("/api/export-gcode")
def export_gcode_endpoint(req: ExportGcodeRequest) -> Dict:
    if req.only_cached:
        side_ops = req.project.operations_obverse if req.side == "obverse" else req.project.operations_reverse
        explicit_ids = set(req.selected_op_ids) if req.selected_op_ids is not None else set()
        disabled_ids = {op.id for op in side_ops if not op.enabled and op.id not in explicit_ids}
        op_results = [r for r in SESSION.cached_results.get(req.side, []) if r.op_id not in disabled_ids]
        if not op_results:
            raise HTTPException(
                status_code=400,
                detail="No computed toolpaths in cache for this side. Generate toolpaths first.",
            )
    else:
        op_results = _ensure_results_for_side(req.project, req.side)
        if not op_results:
            raise HTTPException(status_code=400, detail="No enabled operations with toolpaths to export.")

    eff_tags = (
        bool(req.project.post.include_coincam_tags)
        if req.include_coincam_tags is None
        else bool(req.include_coincam_tags)
    )
    files = export_side_gcode(
        req.project,
        req.side,
        op_results,
        thumbnail_png_b64=req.thumbnail_png_b64,
        selected_op_ids=req.selected_op_ids,
        zero_at_post_facing_rim=req.zero_at_post_facing_rim,
        z_offset_mm=req.z_offset_mm,
        include_coincam_tags=eff_tags,
        skip_tool_change=bool(req.skip_tool_change),
    )
    if not files:
        raise HTTPException(status_code=400, detail="No selected operations with toolpaths to export.")
    _push_exported_gcode_to_monitor(files)
    has_thumb = bool(req.project.post.include_thumbnail)
    side_setup = req.project.obverse if req.side == "obverse" else req.project.reverse
    rim_z_shift = float(side_setup.face_depth) if (req.zero_at_post_facing_rim and float(side_setup.face_depth) > 0.0) else 0.0
    z_shift_mm = rim_z_shift + float(req.z_offset_mm)
    total_bytes = sum(len(f.content.encode("utf-8")) for f in files)
    total_delta = int(sum(f.tag_bytes_delta for f in files))
    bytes_with_tags = int(total_bytes if eff_tags else total_bytes + total_delta)
    bytes_without_tags = int(total_bytes - total_delta if eff_tags else total_bytes)
    return {
        "side": req.side,
        "file_count": len(files),
        "auto_level_summary": files[0].auto_level_summary if files else "",
        "zero_at_post_facing_rim": bool(req.zero_at_post_facing_rim),
        "z_offset_mm": float(req.z_offset_mm),
        "z_shift_mm": z_shift_mm,
        "skip_tool_change": bool(req.skip_tool_change),
        "include_coincam_tags": bool(eff_tags),
        "tag_bytes_delta": total_delta,
        "bytes_with_tags": bytes_with_tags,
        "bytes_without_tags": bytes_without_tags,
        "files": [
            {
                "filename": f.filename,
                "line_count": f.line_count,
                "preview": "\n".join(f.content.splitlines()[:80]),
                "content": f.content,
                "has_thumbnail": has_thumb,
                "tag_bytes_delta": int(f.tag_bytes_delta),
            }
            for f in files
        ],
    }


@app.post("/api/export-anisotropic-svg/{side}")
def export_anisotropic_svg_endpoint(
    side: Literal["obverse", "reverse"],
    req: Optional[ExportAnisotropicSvgRequest] = Body(default=None),
) -> Dict:
    op_id = req.op_id if req is not None else None
    include_outline = bool(req.include_outline) if req is not None else True
    with SESSION._lock:
        project = req.project if (req is not None and req.project is not None) else SESSION.project
        cached_results = list(SESSION.cached_results.get(side, []))
    if not cached_results:
        raise HTTPException(
            status_code=400,
            detail="Generate toolpaths first before exporting SVG.",
        )
    try:
        return export_anisotropic_svg(
            project=project,
            side=side,
            op_results=cached_results,
            op_id=op_id,
            include_outline=include_outline,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/download-gcode")
def download_gcode_bundle(req: ExportGcodeRequest) -> Response:
    if req.only_cached:
        side_ops = req.project.operations_obverse if req.side == "obverse" else req.project.operations_reverse
        explicit_ids = set(req.selected_op_ids) if req.selected_op_ids is not None else set()
        disabled_ids = {op.id for op in side_ops if not op.enabled and op.id not in explicit_ids}
        op_results = [r for r in SESSION.cached_results.get(req.side, []) if r.op_id not in disabled_ids]
        if not op_results:
            raise HTTPException(
                status_code=400,
                detail="No computed toolpaths in cache for this side. Generate toolpaths first.",
            )
    else:
        op_results = _ensure_results_for_side(req.project, req.side)

    eff_tags = (
        bool(req.project.post.include_coincam_tags)
        if req.include_coincam_tags is None
        else bool(req.include_coincam_tags)
    )
    files = export_side_gcode(
        req.project,
        req.side,
        op_results,
        thumbnail_png_b64=req.thumbnail_png_b64,
        selected_op_ids=req.selected_op_ids,
        zero_at_post_facing_rim=req.zero_at_post_facing_rim,
        z_offset_mm=req.z_offset_mm,
        include_coincam_tags=eff_tags,
        skip_tool_change=bool(req.skip_tool_change),
    )
    if not files:
        raise HTTPException(status_code=400, detail="No G-code generated.")
    _push_exported_gcode_to_monitor(files)

    if len(files) == 1:
        f = files[0]
        return Response(
            content=f.content.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{f.filename}"'},
        )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.writestr(f.filename, f.content)
    buf.seek(0)
    zip_name = f"{req.project.name.lower().replace(' ', '_')}_{req.side}_nc.zip"
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
    )


class SendZ1JobRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"
    only_cached: bool = True
    op_ids: Optional[List[str]] = None
    zero_at_post_facing_rim: bool = False
    z_offset_mm: float = Field(default=0.0, ge=-10.0, le=10.0)
    include_coincam_tags: Optional[bool] = None
    skip_tool_change: bool = False
    file_index: int = 0
    z1_monitor_url: Optional[str] = None
    auto_z_probe: bool = True
    auto_blow: bool = True
    start: bool = False
    probe_mode: Literal["origin", "rim", "custom"] = "origin"
    probe_x: Optional[float] = None
    probe_y: Optional[float] = None


@app.get("/api/z1/status")
def get_z1_status_endpoint(url: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    return query_z1_status(resolve_z1_monitor_url(url))


def _prepare_z1_job_submission(req: SendZ1JobRequest):
    if req.only_cached:
        side_ops = req.project.operations_obverse if req.side == "obverse" else req.project.operations_reverse
        explicit_ids = set(req.op_ids) if req.op_ids is not None else set()
        disabled_ids = {op.id for op in side_ops if not op.enabled and op.id not in explicit_ids}
        op_results = [r for r in SESSION.cached_results.get(req.side, []) if r.op_id not in disabled_ids]
        if not op_results:
            raise HTTPException(
                status_code=400,
                detail="No computed toolpaths in cache for this side. Generate toolpaths first.",
            )
    else:
        op_results = _ensure_results_for_side(req.project, req.side)
        if not op_results:
            raise HTTPException(status_code=400, detail="No enabled operations with toolpaths to export.")

    eff_tags = (
        bool(req.project.post.include_coincam_tags)
        if req.include_coincam_tags is None
        else bool(req.include_coincam_tags)
    )
    files = export_side_gcode(
        req.project,
        req.side,
        op_results,
        thumbnail_png_b64=None,
        selected_op_ids=req.op_ids,
        zero_at_post_facing_rim=req.zero_at_post_facing_rim,
        z_offset_mm=req.z_offset_mm,
        include_coincam_tags=eff_tags,
        suppress_probing=(not bool(req.auto_z_probe)),
        skip_tool_change=bool(req.skip_tool_change),
    )
    if not files:
        raise HTTPException(status_code=400, detail="No selected operations with toolpaths to export.")
    if req.file_index < 0 or req.file_index >= len(files):
        raise HTTPException(
            status_code=400,
            detail=f"file_index {req.file_index} out of range (exported {len(files)} file(s)).",
        )

    chosen_file = files[req.file_index]
    nc_bytes = chosen_file.content.encode("utf-8")

    if req.probe_mode == "origin":
        px, py = 0.0, 0.0
    elif req.probe_mode == "rim":
        outer_r = float(req.project.blank.diameter) / 2.0
        inner_r = max(0.5, outer_r - float(req.project.blank.rim_margin))
        px, py = round((inner_r + outer_r) / 2.0, 4), 0.0
    else:
        px = round(float(req.probe_x or 0.0), 4)
        py = round(float(req.probe_y or 0.0), 4)

    bbox = compute_gcode_xyz_bbox(chosen_file.content)
    xmin, ymin = bbox["xmin"], bbox["ymin"]
    z_probe_offset_x, z_probe_offset_y = compute_probe_offsets(xmin, ymin, px, py)
    base_url = resolve_z1_monitor_url(req.z1_monitor_url)
    return chosen_file, nc_bytes, px, py, xmin, ymin, z_probe_offset_x, z_probe_offset_y, base_url, bbox


@app.post("/api/z1/send-job")
def send_z1_job_endpoint(req: SendZ1JobRequest) -> Dict[str, Any]:
    (
        chosen_file,
        nc_bytes,
        px,
        py,
        xmin,
        ymin,
        z_probe_offset_x,
        z_probe_offset_y,
        base_url,
        bbox,
    ) = _prepare_z1_job_submission(req)

    result = submit_z1_job(
        base_url=base_url,
        filename=chosen_file.filename,
        nc_bytes=nc_bytes,
        auto_z_probe=bool(req.auto_z_probe),
        xmin=xmin,
        ymin=ymin,
        z_probe_offset_x=z_probe_offset_x,
        z_probe_offset_y=z_probe_offset_y,
        auto_blow=bool(req.auto_blow),
        start=bool(req.start),
        bbox=bbox,
    )

    return {
        "ok": bool(result["ok"]),
        "status_code": result.get("status_code"),
        "filename": chosen_file.filename,
        "bytes_sent": len(nc_bytes),
        "uploaded": bool(result["uploaded"]),
        "skipped_md5": bool(result["skipped_md5"]),
        "started": bool(result["started"]),
        "probe_mode": req.probe_mode,
        "probe_x": px,
        "probe_y": py,
        "xmin": xmin,
        "ymin": ymin,
        "bbox": bbox,
        "z_probe_offset_x": z_probe_offset_x,
        "z_probe_offset_y": z_probe_offset_y,
        "z1_response": result.get("z1_response"),
        "error": result.get("error"),
    }


@app.post("/api/z1/send-job-async")
def send_z1_job_async_endpoint(req: SendZ1JobRequest) -> Dict[str, Any]:
    (
        chosen_file,
        nc_bytes,
        px,
        py,
        xmin,
        ymin,
        z_probe_offset_x,
        z_probe_offset_y,
        base_url,
        bbox,
    ) = _prepare_z1_job_submission(req)

    result = start_z1_job_async(
        base_url=base_url,
        filename=chosen_file.filename,
        nc_bytes=nc_bytes,
        auto_z_probe=bool(req.auto_z_probe),
        xmin=xmin,
        ymin=ymin,
        z_probe_offset_x=z_probe_offset_x,
        z_probe_offset_y=z_probe_offset_y,
        auto_blow=bool(req.auto_blow),
        start=bool(req.start),
        bbox=bbox,
    )

    return {
        "ok": bool(result["ok"]),
        "status_code": result.get("status_code"),
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "stage": result.get("stage"),
        "filename": chosen_file.filename,
        "bytes_sent": int(result.get("bytes_sent") or 0),
        "bytes_total": int(result.get("bytes_total") or len(nc_bytes)),
        "blocks_done": int(result.get("blocks_done") or 0),
        "blocks_total": int(result.get("blocks_total") or 0),
        "pct": float(result.get("pct") or 0.0),
        "uploaded": bool(result.get("uploaded", False)),
        "skipped_md5": bool(result.get("skipped_md5", False)),
        "started": bool(result.get("started", False)),
        "cancelled": bool(result.get("cancelled", False)),
        "cancel_requested": bool(result.get("cancel_requested", False)),
        "cancelable": bool(result.get("cancelable", False)),
        "probe_mode": req.probe_mode,
        "probe_x": px,
        "probe_y": py,
        "xmin": xmin,
        "ymin": ymin,
        "bbox": bbox,
        "z_probe_offset_x": z_probe_offset_x,
        "z_probe_offset_y": z_probe_offset_y,
        "z1_monitor_url": base_url,
        "z1_response": result.get("z1_response"),
        "error": result.get("error"),
    }


@app.get("/api/z1/job-status/{job_id}")
def get_z1_job_status_endpoint(
    job_id: str,
    url: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return poll_z1_job_status(resolve_z1_monitor_url(url), job_id)


@app.post("/api/z1/job-cancel/{job_id}")
def cancel_z1_job_endpoint(
    job_id: str,
    url: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    return cancel_z1_job(resolve_z1_monitor_url(url), job_id)


class ZCalibrationRequest(BaseModel):
    project: CoinProject
    side: Literal["obverse", "reverse"] = "obverse"
    tool_id: Optional[str] = None
    patch_x_mm: float = Field(default=0.0, ge=-100.0, le=100.0)
    patch_y_mm: float = Field(default=0.0, ge=-100.0, le=100.0)
    patch_diameter_mm: float = Field(default=4.0, ge=1.0, le=15.0)
    ref_surface: Literal["flat_field", "rim"] = "flat_field"
    start_offset_mm: float = Field(default=0.05, ge=-1.0, le=2.0)
    end_offset_mm: float = Field(default=-0.05, ge=-1.0, le=2.0)
    step_mm: float = Field(default=0.01, ge=0.001, le=0.5)
    pause_mode: Literal["m0", "dwell"] = "m0"
    zero_at_post_facing_rim: bool = False
    skip_tool_change: bool = False


class ZCalibrationSendZ1Request(ZCalibrationRequest):
    z1_monitor_url: Optional[str] = None
    auto_z_probe: bool = False
    auto_blow: bool = True
    start: bool = False


@app.post("/api/z-calibration/generate")
def generate_z_calibration_endpoint(req: ZCalibrationRequest) -> Dict[str, Any]:
    try:
        plan = compute_z_calibration_steps(
            project=req.project,
            side=req.side,
            ref_surface=req.ref_surface,
            start_offset_mm=req.start_offset_mm,
            end_offset_mm=req.end_offset_mm,
            step_mm=req.step_mm,
            zero_at_post_facing_rim=req.zero_at_post_facing_rim,
        )
        gcode_file = generate_z_calibration_gcode(
            project=req.project,
            side=req.side,
            tool_id=req.tool_id,
            patch_x_mm=req.patch_x_mm,
            patch_y_mm=req.patch_y_mm,
            patch_diameter_mm=req.patch_diameter_mm,
            ref_surface=req.ref_surface,
            start_offset_mm=req.start_offset_mm,
            end_offset_mm=req.end_offset_mm,
            step_mm=req.step_mm,
            pause_mode=req.pause_mode,
            zero_at_post_facing_rim=req.zero_at_post_facing_rim,
            skip_tool_change=req.skip_tool_change,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "ok": True,
        "side": req.side,
        "filename": gcode_file.filename,
        "content": gcode_file.content,
        "line_count": gcode_file.line_count,
        "summary": gcode_file.auto_level_summary,
        "ref_surface": plan["ref_surface"],
        "ref_z_mm": plan["ref_z_mm"],
        "rim_z_shift_mm": plan["rim_z_shift_mm"],
        "step_count": len(plan["steps"]),
        "steps": plan["steps"],
    }


@app.post("/api/z-calibration/send-z1")
def send_z_calibration_to_z1_endpoint(req: ZCalibrationSendZ1Request) -> Dict[str, Any]:
    try:
        gcode_file = generate_z_calibration_gcode(
            project=req.project,
            side=req.side,
            tool_id=req.tool_id,
            patch_x_mm=req.patch_x_mm,
            patch_y_mm=req.patch_y_mm,
            patch_diameter_mm=req.patch_diameter_mm,
            ref_surface=req.ref_surface,
            start_offset_mm=req.start_offset_mm,
            end_offset_mm=req.end_offset_mm,
            step_mm=req.step_mm,
            pause_mode=req.pause_mode,
            zero_at_post_facing_rim=req.zero_at_post_facing_rim,
            skip_tool_change=req.skip_tool_change,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    nc_bytes = gcode_file.content.encode("utf-8")
    bbox = compute_gcode_xyz_bbox(gcode_file.content)
    xmin, ymin = bbox["xmin"], bbox["ymin"]
    z_probe_offset_x, z_probe_offset_y = compute_probe_offsets(xmin, ymin, req.patch_x_mm, req.patch_y_mm)
    base_url = resolve_z1_monitor_url(req.z1_monitor_url)

    result = submit_z1_job(
        base_url=base_url,
        filename=gcode_file.filename,
        nc_bytes=nc_bytes,
        auto_z_probe=bool(req.auto_z_probe),
        xmin=xmin,
        ymin=ymin,
        z_probe_offset_x=z_probe_offset_x,
        z_probe_offset_y=z_probe_offset_y,
        auto_blow=bool(req.auto_blow),
        start=bool(req.start),
        bbox=bbox,
    )
    return {
        "ok": bool(result["ok"]),
        "status_code": result.get("status_code"),
        "filename": gcode_file.filename,
        "bytes_sent": len(nc_bytes),
        "uploaded": bool(result["uploaded"]),
        "skipped_md5": bool(result["skipped_md5"]),
        "started": bool(result["started"]),
        "auto_z_probe": bool(req.auto_z_probe),
        "bbox": bbox,
        "z1_response": result.get("z1_response"),
        "error": result.get("error"),
    }


def _build_monitor_redirect_url(request: Request) -> str:
    env_url = os.environ.get("Z1_MONITOR_URL", "").strip().rstrip("/")
    if env_url and env_url.lower() not in ("0", "off", "none", "false"):
        target = env_url if env_url.endswith("/monitor") else f"{env_url}/monitor"
    else:
        scheme = request.url.scheme or "http"
        hostname = request.url.hostname or "127.0.0.1"
        target = f"{scheme}://{hostname}:8421/monitor"
    if request.url.query:
        sep = "&" if "?" in target else "?"
        target = f"{target}{sep}{request.url.query}"
    return target


@app.get("/monitor")
@app.get("/monitor/", include_in_schema=False)
def redirect_to_standalone_monitor(request: Request) -> RedirectResponse:
    return RedirectResponse(url=_build_monitor_redirect_url(request), status_code=307)


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


def get_shared_tools() -> List[ToolDefinition]:
    with SESSION._lock:
        _ensure_tool_categories(SESSION.project.tools)
        return [t.model_copy(deep=True) for t in SESSION.project.tools]


from .rotary_routes import configure_rotary_router

app.include_router(
    configure_rotary_router(
        get_tools=get_shared_tools,
        get_cache_dir=SESSION._effective_cache_dir,
    )
)

if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static_root")
