from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


DefaultRadialDirection = Literal["inside_out", "outside_in"]
RadialDirection = Literal["default", "inside_out", "outside_in"]
FinishSurfaceMode = Literal["uniform", "adaptive_tiles", "bvh_mesh"]

DEFAULT_FUNC_CODE = "0.5 + 0.5 * cos(rings * tau * r)"
DEFAULT_FUNC_PARAMS: List[Dict[str, Any]] = [
    {"name": "rings", "value": 8.0, "min": 1.0, "max": 40.0, "step": 1.0},
]
DEFAULT_FUNC_OVERLAY_CODE = "fbm(x * freq, y * freq, 4)"
DEFAULT_FUNC_OVERLAY_PARAMS: List[Dict[str, Any]] = [
    {"name": "freq", "value": 6.0, "min": 1.0, "max": 32.0, "step": 0.5},
]


class FunctionParam(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    value: float = 0.0
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01


class OverlayLayer(BaseModel):
    id: str = "ov_1"
    name: str = "Overlay 1"
    enabled: bool = True
    source_type: Literal["function", "image", "text"] = "function"
    image_filename: Optional[str] = None
    image_invert: bool = False
    mode: Literal["simple", "wgsl", "glsl"] = "simple"
    code: str = Field(default=DEFAULT_FUNC_OVERLAY_CODE, max_length=200_000)
    params: List[FunctionParam] = Field(
        default_factory=lambda: [FunctionParam(**p) for p in DEFAULT_FUNC_OVERLAY_PARAMS],
    )
    blend: Literal["add", "max", "subtract", "multiply", "anisotropic"] = "add"
    depth_mm: float = Field(default=0.15, ge=0.0, le=20.0)
    range_mode: Literal["auto", "unit", "signed", "fit", "custom"] = "auto"
    range_min: float = 0.0
    range_max: float = 1.0
    clamp_mode: Literal["clamp", "autofit"] = "clamp"
    mask_mode: Literal["all", "field_only", "model_only", "rim_only"] = "all"
    field_threshold: float = Field(default=0.08, ge=0.0, le=1.0)
    field_feather: float = Field(default=0.05, ge=0.0, le=0.5)
    scale_pct: float = Field(default=100.0, gt=5.0, le=400.0)
    offset_x: float = Field(default=0.0, ge=-150.0, le=150.0)
    offset_y: float = Field(default=0.0, ge=-150.0, le=150.0)
    rotate_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    tile_input: bool = False
    tile_mirror: bool = False
    supersample: Literal[1, 2, 4] = 1
    # Text Overlay metadata (source_type == "text")
    text_content: str = ""
    text_font: str = "Georgia"
    text_size_mm: float = Field(default=3.0, gt=0.2, le=50.0)
    text_layout: Literal["arc", "straight"] = "arc"
    text_arc_radius_mm: float = Field(default=15.0, ge=0.5, le=100.0)
    text_arc_start_deg: float = Field(default=90.0, ge=-360.0, le=360.0)
    text_arc_flip: bool = False
    text_letter_spacing: float = Field(default=0.0, ge=-20.0, le=50.0)
    text_bold: bool = False
    text_italic: bool = False
    text_bevel_mm: float = Field(default=0.15, ge=0.0, le=5.0)
    # Per-Island Random Orientation (active when blend == "anisotropic")
    aniso_island_random_enabled: bool = False
    aniso_island_mode: Literal["offset", "flat"] = "offset"
    aniso_island_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    aniso_island_seed: int = Field(default=42, ge=0, le=999999)



class ToolType(str, Enum):
    FLAT = "flat"
    BALL = "ball"
    V_ENGRAVE = "v_engrave"          # Flat-tip or sharp V-engraving bit (conical)
    TAPERED_BALL = "tapered_ball"    # Tapered ball-nose endmill
    DIAMOND_DRAG = "diamond_drag"    # Non-spinning diamond drag engraving bit


class ToolCategory(str, Enum):
    END_MILL = "end_mill"
    BALL_NOSE = "ball_nose"
    ENGRAVING = "engraving"
    CHAMFER = "chamfer"


class MaterialCutPreset(BaseModel):
    rpm: int = Field(default=12000, ge=0, le=30000)
    feed_xy: float = Field(default=300.0, gt=1.0)
    feed_z: float = Field(default=100.0, gt=1.0)
    stepdown: float = Field(default=0.1, gt=0.005)
    stepover: float = Field(default=0.4, gt=0.002)


class ToolDefinition(BaseModel):
    id: str
    name: str
    tool_number: int = Field(default=1, ge=1, le=99, description="Tool slot / T number for M6")
    tool_type: ToolType
    category: Optional[ToolCategory] = Field(
        default=None,
        description="Tool library sub-section: end_mill, ball_nose, engraving, chamfer",
    )
    spring_loaded: bool = Field(
        default=False,
        description="True for spring-loaded diamond drag bit; False for rigid/non-spring drag bit",
    )
    diameter: float = Field(gt=0.02, le=25.4, description="Cutting / shank outer diameter in mm")
    tip_diameter: float = Field(
        default=0.0,
        ge=0.0,
        description="Tip flat diameter (for v_engrave) or ball diameter (for tapered_ball) in mm",
    )
    included_angle_deg: float = Field(
        default=30.0,
        ge=0.0,
        le=160.0,
        description="Full included cone angle in degrees (for v_engrave or tapered_ball)",
    )
    flute_length: float = Field(default=10.0, gt=0.1, description="Max cutting flute depth in mm")
    flutes: int = Field(default=1, ge=1, le=8)
    default_rpm: int = Field(default=12000, ge=0, le=30000)
    default_feed_xy: float = Field(default=300.0, gt=1.0, description="mm/min")
    default_feed_z: float = Field(default=100.0, gt=1.0, description="Plunge feed mm/min")
    default_stepdown: float = Field(default=0.10, gt=0.005, description="Max safe axial depth of cut (mm)")
    default_stepover: float = Field(default=0.15, gt=0.002, description="Lateral stepover (mm)")
    material_presets: Dict[str, MaterialCutPreset] = Field(
        default_factory=dict,
        description="Per-material presets keyed by MaterialPreset value: aluminum, brass, copper, silver, gold",
    )


class BlankSetup(BaseModel):
    diameter: float = Field(default=40.0, gt=5.0, le=200.0, description="Circular coin blank diameter (mm)")
    thickness: float = Field(default=3.0, gt=0.5, le=50.0, description="Coin blank thickness (mm)")
    rim_margin: float = Field(
        default=0.0,
        ge=0.0,
        le=20.0,
        description="Unmachined outer radial clamp/edge margin inside blank radius (mm)",
    )
    grid_resolution: float = Field(
        default=0.01,
        ge=0.00005,
        le=0.25,
        description=(
            "Heightmap simulation & toolpath grid spacing (mm/pixel). "
            "Values finer than the RAM grid-side cap are automatically clamped to a safe "
            "effective spacing at toolpath generation time while preserving the configured value."
        ),
    )
    two_sided: bool = Field(default=True, description="Enable Obverse + Reverse coin workflow")
    flip_axis: Literal["X", "Y"] = Field(
        default="Y",
        description="Axis around which the coin blank is flipped between Obverse and Reverse",
    )
    material_preset: Literal["brass", "copper", "silver", "aluminum", "gold"] = "brass"
    safe_z: float = Field(default=5.0, gt=0.5, le=50.0, description="Full retract clearance above stock Z=0 (mm)")
    skim_clearance: float = Field(
        default=0.6,
        gt=0.1,
        le=10.0,
        description="Smart local retract height above actual remaining stock along short links (mm)",
    )
    default_cut_direction: Literal["normal", "reverse"] = Field(
        default="normal",
        description="Default XY cutting direction across operations: 'normal' (standard) or 'reverse'",
    )
    default_radial_direction: DefaultRadialDirection = Field(
        default="inside_out",
        description="Default radial cutting order for circular/spiral passes: 'inside_out' (center to edge) or 'outside_in' (edge to center)",
    )
    finish_surface_mode: FinishSurfaceMode = Field(
        default="uniform",
        description="Surface evaluation mode for finishing: uniform heightmap, adaptive sparse tiles, or direct STL mesh BVH drop-cutter",
    )


class SideReliefSetup(BaseModel):
    enabled: bool = True
    source_type: Literal["procedural", "heightmap", "mesh", "function"] = "procedural"
    source_filename: Optional[str] = None
    mesh_info: Optional[str] = None
    shared_two_sided: bool = Field(
        default=False,
        description="Whether this side shares a single 2-sided mesh file with the opposite side",
    )
    relief_depth: float = Field(default=0.9, gt=0.02, le=20.0, description="Total relief Z span (mm)")
    face_depth: float = Field(
        default=0.175,
        ge=0.0,
        le=10.0,
        description="Depth skimmed off raw blank top Z=0 by flat facing pass to establish flat rim/reference plane (mm)",
    )
    top_offset: float = Field(
        default=0.125,
        ge=0.0,
        le=10.0,
        description="Vertical distance from faced/rim top surface down to highest relief peak (mm)",
    )
    # 2D Placement & Scaling Transform (applies to Mesh & Heightmap inputs)
    scale_pct: float = Field(
        default=100.0,
        gt=5.0,
        le=400.0,
        description="Uniform XY scale as % of machinable coin diameter (100% = full cut diameter)",
    )
    aspect_ratio_x: float = Field(
        default=1.0,
        gt=0.1,
        le=10.0,
        description="Optional non-uniform X stretch multiplier (1.0 = preserve original proportions)",
    )
    offset_x: float = Field(default=0.0, ge=-150.0, le=150.0, description="Horizontal X shift on coin face (mm)")
    offset_y: float = Field(default=0.0, ge=-150.0, le=150.0, description="Vertical Y shift on coin face (mm)")
    rotate_deg: float = Field(default=0.0, ge=-360.0, le=360.0, description="In-plane rotation on coin face (deg)")
    # 3D Mesh Projection Controls
    mesh_up_axis: Literal["auto", "+Z", "-Z", "-Y", "+Y", "+X", "-X"] = Field(
        default="auto",
        description="Which axis of the 3D mesh points out of the coin relief (+Z)",
    )
    mesh_tilt_x_deg: float = Field(default=0.0, ge=-180.0, le=180.0, description="3D pitch adjustment before projection")
    mesh_tilt_y_deg: float = Field(default=0.0, ge=-180.0, le=180.0, description="3D roll adjustment before projection")
    z_floor_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=95.0,
        description="Clip bottom % of relief height (3D mesh, image heightmap, or function) into flat coin field (e.g. 50% for midplane of 3D statue/2-sided mesh)",
    )
    invert_z: bool = False
    tile_input: bool = Field(
        default=False,
        description="Tile/repeat the relief image or mesh across the full coin face when scaled smaller than the coin",
    )
    tile_mirror: bool = Field(
        default=False,
        description="Mirror alternating tiles for seamless continuity on non-seamless textures (active when tile_input=True)",
    )
    add_coin_rim: bool = Field(default=True, description="Add raised protective coin rim around perimeter")
    rim_width: float = Field(default=1.3, ge=0.0, le=10.0, description="Raised coin rim width (mm)")
    rim_height_ratio: float = Field(
        default=1.0,
        ge=0.0,
        le=1.2,
        description="Rim height relative to relief top (1.0 = flush with highest relief)",
    )
    smoothing_sigma: float = Field(default=0.1, ge=0.0, le=5.0, description="Gaussian smoothing in pixels")
    # Function-based heightmap source (source_type == "function")
    func_mode: Literal["simple", "wgsl", "glsl"] = Field(
        default="simple",
        description="Function language: Simple expression, WGSL `fn height(c: Coords) -> f32`, or GLSL `float height(Coords c)`",
    )
    func_code: str = Field(
        default=DEFAULT_FUNC_CODE,
        max_length=200_000,
        description="Function source code evaluated over normalized design coords (x, y, r, theta, ...)",
    )
    func_params: List[FunctionParam] = Field(
        default_factory=lambda: [FunctionParam(**p) for p in DEFAULT_FUNC_PARAMS],
        description="User parameters: bare variables in Simple mode, `P.name` uniforms in shaders",
    )
    func_range_mode: Literal["auto", "unit", "signed", "fit", "custom"] = Field(
        default="auto",
        description="Raw value → relief mapping: auto-detect, [0,1], [-1,1], fit to min/max, or custom",
    )
    func_range_min: float = Field(default=0.0, description="Custom range minimum (func_range_mode == 'custom')")
    func_range_max: float = Field(default=1.0, description="Custom range maximum (func_range_mode == 'custom')")
    func_supersample: Literal[1, 2, 4] = Field(default=1, description="Per-cell supersampling (1×, 2×2, 4×4)")
    # Function Overlay (composited over any base source_type)
    func_overlay_enabled: bool = Field(
        default=False,
        description="Composite a procedural function or texture image onto the base relief",
    )
    func_overlay_source_type: Literal["function", "image"] = Field(
        default="function",
        description="Overlay source: procedural function or uploaded grayscale texture image",
    )
    func_overlay_image_filename: Optional[str] = Field(
        default=None,
        description="Filename of uploaded overlay texture image",
    )
    func_overlay_image_invert: bool = Field(
        default=False,
        description="Invert uploaded overlay texture image brightness (1 - v)",
    )
    func_overlay_mode: Literal["simple", "wgsl", "glsl"] = Field(
        default="simple",
        description="Function overlay language: Simple expression, WGSL, or GLSL",
    )
    func_overlay_code: str = Field(
        default=DEFAULT_FUNC_OVERLAY_CODE,
        max_length=200_000,
        description="Function overlay source code evaluated in coin-centered normalized coords",
    )
    func_overlay_params: List[FunctionParam] = Field(
        default_factory=lambda: [FunctionParam(**p) for p in DEFAULT_FUNC_OVERLAY_PARAMS],
        description="User parameters for the function overlay",
    )
    func_overlay_blend: Literal["add", "max", "subtract", "multiply", "anisotropic"] = Field(
        default="add",
        description="Blend mode for compositing overlay onto base relief: add, max, subtract, multiply, or anisotropic (flat shimmer)",
    )
    func_overlay_depth_mm: float = Field(
        default=0.15,
        ge=0.0,
        le=20.0,
        description="Overlay depth / amplitude in mm (relative to relief_depth)",
    )
    func_overlay_range_mode: Literal["auto", "unit", "signed", "fit", "custom"] = Field(
        default="auto",
        description="Overlay raw value → [0,1] mapping: auto, unit, signed, fit, or custom",
    )
    func_overlay_range_min: float = Field(default=0.0, description="Custom overlay range minimum")
    func_overlay_range_max: float = Field(default=1.0, description="Custom overlay range maximum")
    func_overlay_clamp_mode: Literal["clamp", "autofit"] = Field(
        default="clamp",
        description="Final output fit after overlay blend: clamp to [0,1] or autofit over cut_mask",
    )
    func_overlay_mask_mode: Literal["all", "field_only", "model_only"] = Field(
        default="all",
        description="Overlay mask mode: everywhere ('all'), flat field only ('field_only'), or raised model only ('model_only')",
    )
    func_overlay_field_only: bool = Field(
        default=False,
        description="Legacy flag: restrict overlay to flat coin field (effective when func_overlay_mask_mode == 'all')",
    )
    func_overlay_field_threshold: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description="Base relief height below which flat-field overlay is at full strength",
    )
    func_overlay_field_feather: float = Field(
        default=0.05,
        ge=0.0,
        le=0.5,
        description="Smoothstep transition width above threshold for flat-field mask",
    )
    func_overlay_scale_pct: float = Field(
        default=100.0,
        gt=5.0,
        le=400.0,
        description="Independent coin-centered XY scale for overlay (% of inner coin diameter)",
    )
    func_overlay_offset_x: float = Field(
        default=0.0,
        ge=-150.0,
        le=150.0,
        description="Horizontal X shift for overlay on coin face (mm)",
    )
    func_overlay_offset_y: float = Field(
        default=0.0,
        ge=-150.0,
        le=150.0,
        description="Vertical Y shift for overlay on coin face (mm)",
    )
    func_overlay_rotate_deg: float = Field(
        default=0.0,
        ge=-360.0,
        le=360.0,
        description="In-plane rotation for overlay on coin face (deg)",
    )
    func_overlay_tile_input: bool = Field(
        default=False,
        description="Tile/repeat the overlay across the coin face when scaled < 100%",
    )
    func_overlay_tile_mirror: bool = Field(
        default=False,
        description="Mirror alternating overlay tiles for seamless continuity",
    )
    func_overlay_supersample: Literal[1, 2, 4] = Field(
        default=1,
        description="Per-cell supersampling for overlay (1×, 2×2, 4×4)",
    )
    func_overlays: List[OverlayLayer] = Field(
        default_factory=list,
        description="Ordered multi-layer overlay stack composited bottom-to-top over base relief",
    )
    # Anisotropic Appearance Fabrication fields
    surface_mode: Literal["relief", "anisotropic"] = "relief"
    aniso_mapping_mode: Literal["brightness", "direct_angle", "contour_flow", "two_image_flip"] = "direct_angle"
    aniso_light_azimuth_deg: float = Field(default=90.0, ge=0.0, le=360.0)
    aniso_angle_min_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    aniso_angle_max_deg: float = Field(default=180.0, ge=0.0, le=180.0)
    aniso_contour_perpendicular: bool = False
    aniso_relight_enabled: bool = False
    aniso_relight_azimuth_deg: float = Field(default=45.0, ge=0.0, le=360.0)
    aniso_relight_elevation_deg: float = Field(default=45.0, ge=5.0, le=90.0)
    aniso_relight_ambient: float = Field(default=0.15, ge=0.0, le=1.0)
    aniso_relight_diffuse: float = Field(default=0.70, ge=0.0, le=2.0)
    aniso_relight_specular: float = Field(default=0.35, ge=0.0, le=2.0)
    aniso_relight_shininess: float = Field(default=24.0, ge=1.0, le=128.0)
    aniso_relight_contrast: float = Field(default=1.0, ge=0.2, le=3.0)
    # Two-Image Directional ("Flip") Anisotropic fields
    aniso_flip_mode: Literal["adaptive_interleaved", "smooth_blend"] = "smooth_blend"
    aniso_flip_cell_mm: float = Field(default=0.50, ge=0.05, le=10.0)
    aniso_flip_angle_a_deg: float = Field(default=0.0, ge=0.0, le=360.0)
    aniso_flip_angle_b_deg: float = Field(default=90.0, ge=0.0, le=360.0)
    aniso_flip_dark_thresh: float = Field(default=0.08, ge=0.0, le=1.0)
    aniso_flip_skip_dark: bool = False
    aniso_image_b_filename: Optional[str] = None
    aniso_image_b_scale_pct: float = Field(default=100.0, gt=5.0, le=400.0)
    aniso_image_b_offset_x: float = Field(default=0.0, ge=-150.0, le=150.0)
    aniso_image_b_offset_y: float = Field(default=0.0, ge=-150.0, le=150.0)
    aniso_image_b_rotate_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    aniso_image_b_invert: bool = False
    # Per-Island Random Orientation fields
    aniso_island_random_enabled: bool = False
    aniso_island_mode: Literal["offset", "flat"] = "offset"
    aniso_island_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    aniso_island_seed: int = Field(default=42, ge=0, le=999999)

    def effective_overlay_layers(self) -> List[OverlayLayer]:
        """Return enabled overlay layers; synthesizes a legacy layer if func_overlays is empty and func_overlay_enabled is True."""
        if self.func_overlays:
            return [layer for layer in self.func_overlays if layer.enabled]
        if self.func_overlay_enabled:
            eff_mask: Literal["all", "field_only", "model_only"] = (
                "field_only"
                if (self.func_overlay_mask_mode == "all" and self.func_overlay_field_only)
                else self.func_overlay_mask_mode
            )
            return [
                OverlayLayer(
                    id="legacy",
                    name="Overlay 1",
                    enabled=True,
                    source_type=self.func_overlay_source_type,
                    image_filename=self.func_overlay_image_filename,
                    image_invert=bool(self.func_overlay_image_invert),
                    mode=self.func_overlay_mode,
                    code=self.func_overlay_code,
                    params=list(self.func_overlay_params),
                    blend=self.func_overlay_blend,
                    depth_mm=float(self.func_overlay_depth_mm),
                    range_mode=self.func_overlay_range_mode,
                    range_min=float(self.func_overlay_range_min),
                    range_max=float(self.func_overlay_range_max),
                    clamp_mode=self.func_overlay_clamp_mode,
                    mask_mode=eff_mask,
                    field_threshold=float(self.func_overlay_field_threshold),
                    field_feather=float(self.func_overlay_field_feather),
                    scale_pct=float(self.func_overlay_scale_pct),
                    offset_x=float(self.func_overlay_offset_x),
                    offset_y=float(self.func_overlay_offset_y),
                    rotate_deg=float(self.func_overlay_rotate_deg),
                    tile_input=bool(self.func_overlay_tile_input),
                    tile_mirror=bool(self.func_overlay_tile_mirror),
                    supersample=self.func_overlay_supersample,
                    aniso_island_random_enabled=bool(self.aniso_island_random_enabled),
                    aniso_island_mode=self.aniso_island_mode,
                    aniso_island_threshold=float(self.aniso_island_threshold),
                    aniso_island_seed=int(self.aniso_island_seed),
                )
            ]
        return []

    def has_active_overlays(self) -> bool:
        return len(self.effective_overlay_layers()) > 0

    def has_active_anisotropic_overlays(self) -> bool:
        return any(layer.blend == "anisotropic" for layer in self.effective_overlay_layers())


class StrategyType(str, Enum):
    FACE_TOP = "face_top"                  # Flat top-skimming facing pass across blank & rim
    WATERLINE_ROUGH = "waterline_rough"    # Z-level pocket clearing for roughing
    SPIRAL_FINISH = "spiral_finish"        # Continuous Archimedean spiral (center-out or outside-in)
    RASTER_FINISH = "raster_finish"        # Circular-clipped zig-zag raster
    REST_DETAIL = "rest_detail"            # Localized rest-only micro-engraving / crevice clearing
    CHAMFER_RIM = "chamfer_rim"            # Conical inner/outer rim edge chamfering pass
    RIM_ENGRAVE = "rim_engrave"            # Localized rim-annulus engraving pass (text / functions / patterns)
    PARAMETRIC_CURVE = "parametric_curve"  # Parametric f(t, k) / JS script toolpath curves
    ANISOTROPIC_ENGRAVE = "anisotropic_engrave"  # Directional micro-groove anisotropic shading pass


OperationStrategy = StrategyType


class OperationParams(BaseModel):
    id: str
    name: str
    enabled: bool = True
    tool_id: str
    strategy: StrategyType
    stepover: float = Field(default=0.08, gt=0.002, le=15.0, description="Stepover in mm")
    max_stepdown: float = Field(
        default=0.10,
        gt=0.005,
        le=15.0,
        description="Max allowed axial engagement into remaining stock (mm)",
    )
    stock_to_leave_z: float = Field(default=0.0, ge=0.0, le=5.0, description="Axial stock allowance (mm)")
    stock_to_leave_xy: float = Field(default=0.0, ge=0.0, le=5.0, description="Radial stock allowance (mm)")
    rest_machining: bool = Field(
        default=True,
        description="Use remaining virtual stock from prior operations to avoid air cutting & overload",
    )
    smart_multi_depth: bool = Field(
        default=True,
        description="Automatically generate localized step-down pre-relief passes ONLY where remaining stock > max_stepdown",
    )
    skip_finished_areas: bool = Field(
        default=False,
        description="Skip areas where prior tools already reached within rest_threshold of target surface",
    )
    rest_threshold: float = Field(
        default=0.02,
        ge=0.002,
        le=1.0,
        description="Minimum uncut stock thickness (mm) required to trigger cutting when skip_finished_areas=True",
    )
    raster_angle_deg: float = Field(default=0.0, ge=0.0, lt=180.0)
    spiral_outside_in: bool = Field(default=False)
    radial_direction: RadialDirection = Field(
        default="default",
        description="Radial cutting order: 'default' inherits blank.default_radial_direction, 'inside_out', or 'outside_in'",
    )
    cut_direction: Literal["default", "normal", "reverse"] = Field(
        default="default",
        description="XY cutting direction: 'default' inherits blank.default_cut_direction, 'normal', or 'reverse'",
    )

    @model_validator(mode="before")
    @classmethod
    def _sync_radial_direction_and_legacy_spiral_flag(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "radial_direction" not in data or data["radial_direction"] is None:
                if bool(data.get("spiral_outside_in", False)):
                    data = {**data, "radial_direction": "outside_in"}
                elif "radial_direction" in data:
                    data = {**data, "radial_direction": "default"}
            else:
                data = {**data, "spiral_outside_in": (data["radial_direction"] == "outside_in")}
        return data
    chamfer_inner: bool = Field(
        default=True,
        description="Chamfer the inner circular edge of the raised coin rim",
    )
    chamfer_outer: bool = Field(
        default=False,
        description="Chamfer the outer perimeter edge of the coin rim",
    )
    chamfer_width: float = Field(
        default=0.15,
        gt=0.01,
        le=2.0,
        description="Horizontal bevel width cut onto the rim top edge (mm)",
    )
    chamfer_tip_offset: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description="Extra radial shift past tool flat tip so cutting occurs cleanly on the angled flute (mm)",
    )
    finish_unreachable_regions: bool = Field(
        default=True,
        description="Automatically cut to zero stock-to-leave and tighten local stepover in regions (e.g. rim corners / steep wall shadows) that later enabled finishing passes cannot physically reach",
    )
    chamfer_rim_to_edge: bool = Field(
        default=False,
        description="For V-bit / tapered finishing ops: progressively step-down draft/chamfer the inner rim wall at the bit angle first so the finishing pass can reach all the way to the rim edge without gouging",
    )
    face_rim_mode: Literal["single_ring", "fine_stepover", "standard"] = Field(
        default="single_ring",
        description="Rim surface finish strategy for flat facing: single unbroken circular ring centered on the rim when bit diameter covers rim width, tighter circular stepover over the rim zone, or standard spiral.",
    )
    face_rim_stepover: Optional[float] = Field(
        default=None,
        gt=0.01,
        le=10.0,
        description="Optional finer radial stepover (mm) across the remaining rim zone during facing (defaults to ~35% of op.stepover when unset).",
    )
    face_final_stepover: Optional[float] = Field(
        default=None,
        gt=0.002,
        le=15.0,
        description="Optional finer stepover (mm) used only on the final Z pass of Face Top (None = same as stepover)",
    )
    face_final_stepdown: Optional[float] = Field(
        default=None,
        gt=0.002,
        le=10.0,
        description="Optional final Z pass depth (mm) for Face Top; remaining roughing depth is split evenly by max_stepdown (None = uniform stepdown)",
    )
    face_final_feed_xy: Optional[float] = Field(
        default=None,
        gt=1.0,
        le=5000.0,
        description="Optional XY feedrate (mm/min) used only on the final Z pass of Face Top (None = same as feed_xy)",
    )
    area_mask_enabled: bool = Field(
        default=False,
        description="Limit this operation's toolpaths to a polar radius/angle or Cartesian X/Y subset",
    )
    area_mask_mode: Literal["polar", "cartesian"] = Field(
        default="polar",
        description="Coordinate system for operation area mask: 'polar' (min/max radius & angle) or 'cartesian' (min/max X & Y)",
    )
    area_mask_r_min: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Minimum radius (mm) for area mask (cuts off center)",
    )
    area_mask_r_max: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Maximum radius (mm) for area mask (cuts off outer edge)",
    )
    area_mask_angle_min_deg: Optional[float] = Field(
        default=None,
        ge=-360.0,
        le=360.0,
        description="Start angle in degrees [0..360, 0=+X CCW] for area mask sector",
    )
    area_mask_angle_max_deg: Optional[float] = Field(
        default=None,
        ge=-360.0,
        le=360.0,
        description="End angle in degrees [0..360, 0=+X CCW] for area mask sector",
    )
    area_mask_x_min: Optional[float] = Field(
        default=None,
        ge=-100.0,
        le=100.0,
        description="Minimum X coordinate (mm) for Cartesian area mask",
    )
    area_mask_x_max: Optional[float] = Field(
        default=None,
        ge=-100.0,
        le=100.0,
        description="Maximum X coordinate (mm) for Cartesian area mask",
    )
    area_mask_y_min: Optional[float] = Field(
        default=None,
        ge=-100.0,
        le=100.0,
        description="Minimum Y coordinate (mm) for Cartesian area mask",
    )
    area_mask_y_max: Optional[float] = Field(
        default=None,
        ge=-100.0,
        le=100.0,
        description="Maximum Y coordinate (mm) for Cartesian area mask",
    )
    rpm: int = Field(default=12000, ge=0, le=30000)
    feed_xy: float = Field(default=300.0, gt=1.0)
    feed_z: float = Field(default=100.0, gt=1.0)
    # Parametric Curve (PARAMETRIC_CURVE) fields
    parametric_mode: Literal["simple", "script"] = "simple"
    parametric_coord_mode: Literal["polar", "cartesian"] = "polar"
    parametric_units: Literal["normalized", "mm"] = "normalized"
    parametric_z_ref: Literal["blank", "relief"] = "blank"
    parametric_z_mode: Literal["depth_norm", "raw_mm"] = "depth_norm"
    parametric_max_depth_mm: Optional[float] = Field(default=None, gt=0.0, le=20.0)
    parametric_expr_a: str = "0.2 + 0.72 * t + 0.06 * sin(petals * tau * t)"
    parametric_expr_b: str = "turns * tau * t + k * tau / max(N, 1)"
    parametric_expr_z: str = "0.35 + 0.65 * (0.5 + 0.5 * cos(petals * tau * t))"
    parametric_script: str = ""
    parametric_script_curves: Optional[List[List[List[float]]]] = None
    parametric_params: List[FunctionParam] = Field(
        default_factory=lambda: [
            FunctionParam(name="petals", value=12.0, min=1.0, max=64.0, step=1.0),
            FunctionParam(name="turns", value=6.0, min=1.0, max=40.0, step=1.0),
        ]
    )
    parametric_t_min: float = 0.0
    parametric_t_max: float = 1.0
    parametric_curve_count: int = Field(default=1, ge=1, le=2000)
    parametric_chord_tol_mm: float = Field(default=0.02, ge=0.002, le=1.0)
    parametric_max_points: int = Field(default=100000, ge=100, le=500000)
    parametric_clip_boundary: bool = True
    parametric_radial_check_mode: Literal["throttle", "warn"] = "throttle"
    # Anisotropic Engrave (ANISOTROPIC_ENGRAVE) fields
    aniso_algorithm: Literal["stripe_phasor", "streamlines"] = "stripe_phasor"
    aniso_engrave_depth_mm: float = Field(default=0.03, ge=0.005, le=3.0)
    aniso_depth_mod_mm: float = Field(default=0.0, ge=0.0, le=0.5)
    aniso_region_mask: Literal["all", "field_only", "model_only", "rim_only"] = "all"
    aniso_field_threshold: float = Field(default=0.08, ge=0.0, le=1.0)
    aniso_skip_dark_bg: bool = False
    aniso_dark_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    aniso_clearance_mm: float = Field(default=0.25, ge=0.0, le=5.0)
    aniso_source: Literal["side_input", "preset", "image"] = "side_input"
    aniso_preset: Literal["sunburst", "concentric", "swirl", "wave", "checker", "guilloche"] = "sunburst"
    aniso_preset_freq: float = Field(default=6.0, ge=0.5, le=40.0)
    aniso_image_filename: Optional[str] = None
    aniso_mapping_mode: Optional[Literal["brightness", "direct_angle", "contour_flow", "two_image_flip"]] = None
    aniso_light_azimuth_deg: Optional[float] = None
    aniso_stitch_tol_mm: float = Field(default=0.15, ge=0.0, le=2.0)
    aniso_drape_on_relief: bool = True


def resolve_cut_direction(
    op: OperationParams, blank: Optional[BlankSetup] = None
) -> Literal["normal", "reverse"]:
    if op.cut_direction == "default":
        return blank.default_cut_direction if blank is not None else "normal"
    return op.cut_direction


def resolve_radial_direction(
    op: OperationParams, blank: Optional[BlankSetup] = None
) -> DefaultRadialDirection:
    if op.radial_direction in ("inside_out", "outside_in"):
        return op.radial_direction
    if op.spiral_outside_in:
        return "outside_in"
    if blank is not None and blank.default_radial_direction in ("inside_out", "outside_in"):
        return blank.default_radial_direction
    return "inside_out"


class AutoLevelMode(str, Enum):
    NONE = "none"
    INSCRIBED_G32 = "inscribed_g32"
    OFFLINE_CIRCULAR = "offline_circular"
    LIVE_Z1_PROBE = "live_z1_probe"


class ProbePointMeasurement(BaseModel):
    x: float
    y: float
    z: Optional[float] = None


class AutoLevelConfig(BaseModel):
    mode: AutoLevelMode = AutoLevelMode.NONE
    edge_margin: float = Field(
        default=1.5,
        ge=0.2,
        le=15.0,
        description="Safety inset from outer coin blank edge for probing (mm)",
    )
    g32_grid_points: int = Field(default=5, ge=2, le=15, description="I x J grid points for inscribed G32")
    probe_rings: int = Field(default=2, ge=1, le=5, description="Number of concentric rings for circular probe")
    outer_ring_points: int = Field(default=12, ge=4, le=36, description="Points on outermost circular ring")
    probe_clearance_z: float = Field(default=3.0, gt=0.5, le=20.0)
    probe_max_depth: float = Field(default=-3.0, lt=-0.2, ge=-20.0)
    probe_feed: float = Field(default=60.0, gt=5.0, le=500.0)
    max_segment_length: float = Field(
        default=0.4,
        gt=0.05,
        le=5.0,
        description="Max XY segment length when subdividing G1 moves for Z-warp compensation (mm)",
    )
    z_probe_enabled: bool = Field(
        default=False,
        description="Include standalone Z=0 height probing in exported G-code preamble (independent of surface auto-leveling)",
    )
    z_probe_location: Literal["center", "rim", "custom"] = Field(
        default="center",
        description="XY target on coin blank for Z=0 height probe",
    )
    z_probe_x: float = Field(default=0.0, ge=-100.0, le=100.0, description="Custom Z-probe X coordinate in mm")
    z_probe_y: float = Field(default=0.0, ge=-100.0, le=100.0, description="Custom Z-probe Y coordinate in mm")
    z_probe_offset: float = Field(
        default=0.0,
        ge=0.0,
        le=50.0,
        description="Probe puck/plate thickness above coin surface in mm (0.0 = direct conductive touch on bare metal coin)",
    )
    z_probe_pause_prompt: bool = Field(
        default=True,
        description="Emit M0 pause prompts to attach and detach Z-probe before spindle start",
    )
    z_probe_fast_feed: float = Field(
        default=100.0,
        gt=5.0,
        le=500.0,
        description="Initial Z-probe search feedrate (mm/min)",
    )
    z_probe_slow_feed: float = Field(
        default=25.0,
        gt=2.0,
        le=200.0,
        description="Second-touch slow latch feedrate (mm/min) for high Z repeatability",
    )
    measurements_obverse: List[ProbePointMeasurement] = Field(default_factory=list)
    measurements_reverse: List[ProbePointMeasurement] = Field(default_factory=list)


class PostProcessorConfig(BaseModel):
    tool_change_mode: Literal["m6_combined", "separate_files"] = "m6_combined"
    use_air_assist: bool = False
    spindle_warmup_sec: float = Field(default=0.0, ge=0.0, le=15.0)
    return_g28_at_end: bool = True
    include_thumbnail: bool = Field(
        default=True,
        description="Include base64 800x600 PNG preview thumbnail at end of exported .nc files",
    )
    include_coincam_tags: bool = Field(
        default=True,
        description="Emit compact ;@COINCAM| operation & role transition tags in exported .nc files for lossless re-import into cached toolpaths",
    )


class CoinProject(BaseModel):
    name: str = "Liberty Medallion 40mm"
    project_id: Optional[str] = None
    folder: str = Field(
        default="",
        description="Optional slash-separated subfolder path, e.g. 'Examples/Anisotropic' or 'Holiday/2026'",
    )
    is_template: bool = False
    is_example: bool = Field(
        default=False,
        description="True for built-in read-only showcase examples shipped in static/examples/",
    )
    template_description: str = ""
    sync_common_relief: bool = Field(
        default=True,
        description="Sync Face Skim Depth, Rim Proud Offset, Add Raised Rim, and Raised Rim Width between Obverse and Reverse",
    )
    sync_operations: bool = Field(
        default=True,
        description="Sync machining operations pipeline between Obverse and Reverse",
    )
    min_thickness_warn: float = Field(
        default=0.20,
        ge=0.0,
        le=10.0,
        description="Caution threshold for minimum remaining two-sided coin thickness (mm)",
    )
    blank: BlankSetup = Field(default_factory=BlankSetup)
    obverse: SideReliefSetup = Field(default_factory=SideReliefSetup)
    reverse: SideReliefSetup = Field(default_factory=SideReliefSetup)
    tools: List[ToolDefinition] = Field(default_factory=list)
    operations_obverse: List[OperationParams] = Field(default_factory=list)
    operations_reverse: List[OperationParams] = Field(default_factory=list)
    autolevel: AutoLevelConfig = Field(default_factory=AutoLevelConfig)
    post: PostProcessorConfig = Field(default_factory=PostProcessorConfig)
