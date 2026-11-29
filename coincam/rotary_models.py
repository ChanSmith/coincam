from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from .models import ToolDefinition, ToolType


class RotaryStockSetup(BaseModel):
    diameter: float = Field(
        default=25.0,
        gt=4.0,
        le=120.0,
        description="Cylindrical stock outer diameter (mm)",
    )
    length: float = Field(
        default=60.0,
        gt=5.0,
        le=300.0,
        description="Total cylindrical stock length along X (mm)",
    )
    chuck_margin_x: float = Field(
        default=8.0,
        ge=0.0,
        le=100.0,
        description="Unmachined left-side chuck grip margin along X (mm)",
    )
    tailstock_margin_x: float = Field(
        default=4.0,
        ge=0.0,
        le=100.0,
        description="Unmachined right-side tailstock clearance margin along X (mm)",
    )
    rotary_axis: Literal["X"] = Field(
        default="X",
        description="Linear axis parallel to the 4th rotary A-axis (Makera Z1 mounts along X)",
    )
    z_origin: Literal["centerline", "surface"] = Field(
        default="centerline",
        description="Work Z=0 reference: 'centerline' (rotary center) or 'surface' (stock outer radius)",
    )
    material_preset: Literal["brass", "copper", "silver", "aluminum", "gold"] = "brass"
    grid_resolution: float = Field(
        default=0.12,
        ge=0.02,
        le=0.5,
        description="Target cylindrical surface & virtual stock grid spacing (mm)",
    )
    safe_z: float = Field(
        default=5.0,
        gt=0.5,
        le=50.0,
        description="Full retract clearance above stock outer radius (mm)",
    )
    skim_clearance: float = Field(
        default=1.0,
        gt=0.1,
        le=20.0,
        description="Local link skim clearance above remaining stock radius (mm)",
    )
    min_core_radius: float = Field(
        default=2.0,
        ge=0.5,
        le=50.0,
        description="Minimum structural core radius preserved along the rotary centerline (mm)",
    )


class RotarySourceSetup(BaseModel):
    source_type: Literal["procedural", "heightmap", "mesh"] = "procedural"
    procedural_preset: Literal[
        "fluted_column",
        "helical_ring",
        "knurled_cylinder",
        "chess_pawn",
    ] = "fluted_column"
    source_filename: Optional[str] = None
    mesh_info: Optional[str] = None
    relief_depth: float = Field(
        default=3.0,
        gt=0.05,
        le=50.0,
        description="Maximum radial carving depth below stock outer radius (mm)",
    )
    wrap_repeats: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Number of circumferential wrap repetitions around 360 degrees",
    )
    offset_x: float = Field(
        default=0.0,
        ge=-200.0,
        le=200.0,
        description="Axial X shift along the cylinder (mm)",
    )
    angle_offset_deg: float = Field(
        default=0.0,
        ge=-360.0,
        le=360.0,
        description="Angular A-axis phase offset around the cylinder (degrees)",
    )
    scale_x_pct: float = Field(
        default=100.0,
        gt=5.0,
        le=400.0,
        description="Axial X scale percentage of the machinable cylinder span",
    )
    invert: bool = False
    smoothing_sigma: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        description="Periodic Gaussian smoothing sigma in grid cells",
    )
    mesh_axis: Literal["X", "Y", "Z"] = Field(
        default="X",
        description="Source 3D mesh axis aligned with the rotary X/A centerline",
    )


class RotaryStrategyType(str, Enum):
    ROTARY_ROUGHING = "rotary_roughing"
    ROTARY_SPIRAL = "rotary_spiral"
    ROTARY_AXIAL = "rotary_axial"
    ROTARY_REST_DETAIL = "rotary_rest_detail"


class RotaryOperationParams(BaseModel):
    id: str
    name: str
    enabled: bool = True
    strategy: RotaryStrategyType
    tool_id: str
    stepover: float = Field(default=0.35, gt=0.005, le=20.0, description="Lateral stepover in mm")
    stepdown: float = Field(default=0.5, gt=0.005, le=20.0, description="Max radial depth of cut per pass in mm")
    stock_to_leave: float = Field(default=0.0, ge=0.0, le=10.0, description="Radial stock allowance in mm")
    rpm: int = Field(default=12000, ge=1000, le=30000)
    feed_xy: float = Field(default=300.0, gt=1.0, description="Effective surface cutting feedrate (mm/min)")
    feed_z: float = Field(default=100.0, gt=1.0, description="Radial plunge feedrate (mm/min)")
    cut_direction: Literal["normal", "reverse"] = "normal"
    smart_pre_relief: bool = Field(
        default=True,
        description="Automatically insert localized step-down pre-relief passes where remaining stock > stepdown",
    )
    rest_threshold: float = Field(
        default=0.04,
        ge=0.002,
        le=2.0,
        description="Minimum remaining stock thickness (mm) to machine in rotary_rest_detail",
    )


class RotaryPostConfig(BaseModel):
    tool_change_mode: Literal["m6_combined", "separate_files"] = "m6_combined"
    feed_mode: Literal["g94_scaled", "g93_inverse_time"] = "g94_scaled"
    spindle_warmup_sec: float = Field(default=2.0, ge=0.0, le=15.0)
    air_assist: bool = False
    return_g28: bool = True
    continuous_a: bool = Field(
        default=True,
        description="Allow continuous multi-turn A-axis angles (>360 deg) for spiral passes",
    )
    a_axis_direction: Literal[1, -1] = Field(
        default=1,
        description="Sign multiplier (+1 or -1) for A-axis rotation direction on the Z1 rotary module",
    )


class RotaryProject(BaseModel):
    name: str = "Makera Z1 Rotary Relief"
    stock: RotaryStockSetup = Field(default_factory=RotaryStockSetup)
    source: RotarySourceSetup = Field(default_factory=RotarySourceSetup)
    operations: List[RotaryOperationParams] = Field(default_factory=list)
    post: RotaryPostConfig = Field(default_factory=RotaryPostConfig)


def _pick_tool(
    tools: List[ToolDefinition],
    preferred_types: List[ToolType],
    *,
    prefer_largest: bool = False,
    target_diameter: Optional[float] = None,
) -> Optional[ToolDefinition]:
    if not tools:
        return None
    for ttype in preferred_types:
        matches = [t for t in tools if t.tool_type == ttype]
        if matches:
            if target_diameter is not None:
                return min(matches, key=lambda t: abs(float(t.diameter) - target_diameter))
            if prefer_largest:
                return max(matches, key=lambda t: float(t.diameter))
            return min(matches, key=lambda t: float(t.diameter))
    return tools[0]


def _tool_cut_params(tool: Optional[ToolDefinition], material: str) -> tuple[int, float, float, float, float]:
    if tool is None:
        return 12000, 300.0, 100.0, 0.4, 0.3
    preset = tool.material_presets.get(material)
    if preset is not None:
        return (
            int(preset.rpm),
            float(preset.feed_xy),
            float(preset.feed_z),
            float(preset.stepdown),
            float(preset.stepover),
        )
    return (
        int(tool.default_rpm),
        float(tool.default_feed_xy),
        float(tool.default_feed_z),
        float(tool.default_stepdown),
        float(tool.default_stepover),
    )


def build_default_rotary_project(tools: List[ToolDefinition]) -> RotaryProject:
    """
    Build a sensible 3-operation default 4th-axis rotary pipeline matched to the shared tool library:
      1. Rotary Roughing (flat endmill)
      2. Continuous Spiral Finish (ball nose / tapered ball)
      3. Rotary Rest Detail (V-bit / engraving bit)
    """
    stock = RotaryStockSetup()
    source = RotarySourceSetup()
    post = RotaryPostConfig()
    mat = stock.material_preset

    rough_tool = _pick_tool(
        tools,
        [ToolType.FLAT, ToolType.BALL, ToolType.TAPERED_BALL, ToolType.V_ENGRAVE],
        target_diameter=3.175,
    )
    finish_tool = _pick_tool(
        tools,
        [ToolType.BALL, ToolType.TAPERED_BALL, ToolType.FLAT, ToolType.V_ENGRAVE],
        target_diameter=2.0,
    )
    detail_tool = _pick_tool(
        tools,
        [ToolType.V_ENGRAVE, ToolType.TAPERED_BALL, ToolType.BALL, ToolType.FLAT],
        prefer_largest=False,
    )

    r_rpm, r_fxy, r_fz, r_sd, r_so = _tool_cut_params(rough_tool, mat)
    f_rpm, f_fxy, f_fz, f_sd, f_so = _tool_cut_params(finish_tool, mat)
    d_rpm, d_fxy, d_fz, d_sd, d_so = _tool_cut_params(detail_tool, mat)

    rough_d = float(rough_tool.diameter) if rough_tool else 3.175
    finish_d = float(finish_tool.diameter) if finish_tool else 2.0

    ops: List[RotaryOperationParams] = [
        RotaryOperationParams(
            id="rotary_rough_1",
            name="Rotary Roughing",
            enabled=True,
            strategy=RotaryStrategyType.ROTARY_ROUGHING,
            tool_id=rough_tool.id if rough_tool else "flat_3175",
            stepover=round(max(0.25, min(rough_d * 0.45, max(r_so, 0.8))), 3),
            stepdown=round(max(0.25, min(1.0, max(r_sd, 0.5))), 3),
            stock_to_leave=0.20,
            rpm=r_rpm,
            feed_xy=max(120.0, r_fxy),
            feed_z=max(60.0, r_fz),
            cut_direction="normal",
            smart_pre_relief=False,
            rest_threshold=0.05,
        ),
        RotaryOperationParams(
            id="rotary_spiral_2",
            name="Continuous Spiral Finish",
            enabled=True,
            strategy=RotaryStrategyType.ROTARY_SPIRAL,
            tool_id=finish_tool.id if finish_tool else "ball_2000",
            stepover=round(max(0.08, min(finish_d * 0.15, max(f_so, 0.25))), 3),
            stepdown=round(max(0.15, min(0.6, max(f_sd, 0.35))), 3),
            stock_to_leave=0.0,
            rpm=f_rpm,
            feed_xy=max(120.0, f_fxy),
            feed_z=max(60.0, f_fz),
            cut_direction="normal",
            smart_pre_relief=True,
            rest_threshold=0.04,
        ),
        RotaryOperationParams(
            id="rotary_rest_3",
            name="Rotary Rest Detail",
            enabled=True,
            strategy=RotaryStrategyType.ROTARY_REST_DETAIL,
            tool_id=detail_tool.id if detail_tool else "vbit_30deg",
            stepover=round(max(0.05, min(0.20, d_so if d_so > 0.02 else 0.10)), 3),
            stepdown=round(max(0.08, min(0.30, d_sd if d_sd > 0.02 else 0.15)), 3),
            stock_to_leave=0.0,
            rpm=d_rpm,
            feed_xy=max(100.0, d_fxy),
            feed_z=max(50.0, d_fz),
            cut_direction="normal",
            smart_pre_relief=True,
            rest_threshold=0.04,
        ),
    ]

    return RotaryProject(
        name="Makera Z1 Rotary Relief",
        stock=stock,
        source=source,
        operations=ops,
        post=post,
    )
