use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ToolType {
    Flat,
    Ball,
    VEngrave,
    TaperedBall,
    DiamondDrag,
}

impl ToolType {
    pub fn as_str(&self) -> &'static str {
        match self {
            ToolType::Flat => "flat",
            ToolType::Ball => "ball",
            ToolType::VEngrave => "v_engrave",
            ToolType::TaperedBall => "tapered_ball",
            ToolType::DiamondDrag => "diamond_drag",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
    EndMill,
    BallNose,
    Engraving,
    Chamfer,
}

impl ToolCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            ToolCategory::EndMill => "end_mill",
            ToolCategory::BallNose => "ball_nose",
            ToolCategory::Engraving => "engraving",
            ToolCategory::Chamfer => "chamfer",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum StrategyType {
    FaceTop,
    WaterlineRough,
    SpiralFinish,
    RasterFinish,
    RestDetail,
    ChamferRim,
    RimEngrave,
    ParametricCurve,
    AnisotropicEngrave,
}

impl StrategyType {
    pub fn as_str(&self) -> &'static str {
        match self {
            StrategyType::FaceTop => "face_top",
            StrategyType::WaterlineRough => "waterline_rough",
            StrategyType::SpiralFinish => "spiral_finish",
            StrategyType::RasterFinish => "raster_finish",
            StrategyType::RestDetail => "rest_detail",
            StrategyType::ChamferRim => "chamfer_rim",
            StrategyType::RimEngrave => "rim_engrave",
            StrategyType::ParametricCurve => "parametric_curve",
            StrategyType::AnisotropicEngrave => "anisotropic_engrave",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AutoLevelMode {
    None,
    InscribedG32,
    OfflineCircular,
    LiveZ1Probe,
}

impl Default for AutoLevelMode {
    fn default() -> Self {
        AutoLevelMode::None
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AreaMaskMode {
    Polar,
    Cartesian,
}

impl Default for AreaMaskMode {
    fn default() -> Self {
        AreaMaskMode::Polar
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FinishSurfaceMode {
    Uniform,
    AdaptiveTiles,
    BvhMesh,
}

impl Default for FinishSurfaceMode {
    fn default() -> Self {
        FinishSurfaceMode::Uniform
    }
}

impl FinishSurfaceMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishSurfaceMode::Uniform => "uniform",
            FinishSurfaceMode::AdaptiveTiles => "adaptive_tiles",
            FinishSurfaceMode::BvhMesh => "bvh_mesh",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum MoveKind {
    Rapid,
    Plunge,
    Cut,
    Skim,
}

impl MoveKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MoveKind::Rapid => "rapid",
            MoveKind::Plunge => "plunge",
            MoveKind::Cut => "cut",
            MoveKind::Skim => "skim",
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum ChainRole {
    Face,
    RoughLayer,
    PreRelief,
    Finish,
    RestDetail,
    Chamfer,
    Overload,
}

impl Default for ChainRole {
    fn default() -> Self {
        ChainRole::Finish
    }
}

// --- Serde default helpers ---

fn default_true() -> bool {
    true
}
fn default_1() -> i32 {
    1
}
fn default_12000() -> i32 {
    12000
}
fn default_300_f64() -> f64 {
    300.0
}
fn default_100_f64() -> f64 {
    100.0
}
fn default_0_10_f64() -> f64 {
    0.10
}
fn default_0_40_f64() -> f64 {
    0.40
}
fn default_0_15_f64() -> f64 {
    0.15
}
fn default_30_f64() -> f64 {
    30.0
}
fn default_10_f64() -> f64 {
    10.0
}
fn default_40_f64() -> f64 {
    40.0
}
fn default_3_f64() -> f64 {
    3.0
}
fn default_0_01_f64() -> f64 {
    0.01
}
fn default_5_f64() -> f64 {
    5.0
}
fn default_0_6_f64() -> f64 {
    0.6
}
fn default_0_9_f64() -> f64 {
    0.9
}
fn default_0_175_f64() -> f64 {
    0.175
}
fn default_0_125_f64() -> f64 {
    0.125
}
fn default_90_f64() -> f64 {
    90.0
}
fn default_1_f64() -> f64 {
    1.0
}
fn default_1_3_f64() -> f64 {
    1.3
}
fn default_0_35_f64() -> f64 {
    0.35
}
fn default_0_05_f64() -> f64 {
    0.05
}
fn default_0_08_f64() -> f64 {
    0.08
}
fn default_0_02_f64() -> f64 {
    0.02
}
fn default_1_5_f64() -> f64 {
    1.5
}
fn default_neg_3_f64() -> f64 {
    -3.0
}
fn default_60_f64() -> f64 {
    60.0
}
fn default_25_f64() -> f64 {
    25.0
}
fn default_0_20_f64() -> f64 {
    0.20
}
fn default_5_i32() -> i32 {
    5
}
fn default_2_i32() -> i32 {
    2
}
fn default_12_i32() -> i32 {
    12
}

fn default_flip_axis() -> String {
    "Y".to_string()
}
fn default_material_preset() -> String {
    "brass".to_string()
}
fn default_normal() -> String {
    "normal".to_string()
}
fn default_inside_out() -> String {
    "inside_out".to_string()
}
fn default_default_str() -> String {
    "default".to_string()
}
fn default_single_ring() -> String {
    "single_ring".to_string()
}
fn default_procedural() -> String {
    "procedural".to_string()
}
fn default_auto() -> String {
    "auto".to_string()
}
fn default_center() -> String {
    "center".to_string()
}
fn default_m6_combined() -> String {
    "m6_combined".to_string()
}
fn default_project_name() -> String {
    "Liberty Medallion 40mm".to_string()
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct MaterialCutPreset {
    #[serde(default = "default_12000")]
    pub rpm: i32,
    #[serde(default = "default_300_f64")]
    pub feed_xy: f64,
    #[serde(default = "default_100_f64")]
    pub feed_z: f64,
    #[serde(default = "default_0_10_f64")]
    pub stepdown: f64,
    #[serde(default = "default_0_40_f64")]
    pub stepover: f64,
}

impl Default for MaterialCutPreset {
    fn default() -> Self {
        Self {
            rpm: 12000,
            feed_xy: 300.0,
            feed_z: 100.0,
            stepdown: 0.1,
            stepover: 0.4,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ToolDefinition {
    pub id: String,
    pub name: String,
    #[serde(default = "default_1")]
    pub tool_number: i32,
    pub tool_type: ToolType,
    #[serde(default)]
    pub category: Option<ToolCategory>,
    pub diameter: f64,
    #[serde(default)]
    pub tip_diameter: f64,
    #[serde(default = "default_30_f64")]
    pub included_angle_deg: f64,
    #[serde(default = "default_10_f64")]
    pub flute_length: f64,
    #[serde(default = "default_1")]
    pub flutes: i32,
    #[serde(default = "default_12000")]
    pub default_rpm: i32,
    #[serde(default = "default_300_f64")]
    pub default_feed_xy: f64,
    #[serde(default = "default_100_f64")]
    pub default_feed_z: f64,
    #[serde(default = "default_0_10_f64")]
    pub default_stepdown: f64,
    #[serde(default = "default_0_15_f64")]
    pub default_stepover: f64,
    #[serde(default)]
    pub spring_loaded: bool,
    #[serde(default)]
    pub material_presets: HashMap<String, MaterialCutPreset>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct BlankSetup {
    #[serde(default = "default_40_f64")]
    pub diameter: f64,
    #[serde(default = "default_3_f64")]
    pub thickness: f64,
    #[serde(default)]
    pub rim_margin: f64,
    #[serde(default = "default_0_01_f64")]
    pub grid_resolution: f64,
    #[serde(default = "default_true")]
    pub two_sided: bool,
    #[serde(default = "default_flip_axis")]
    pub flip_axis: String,
    #[serde(default = "default_material_preset")]
    pub material_preset: String,
    #[serde(default = "default_5_f64")]
    pub safe_z: f64,
    #[serde(default = "default_0_6_f64")]
    pub skim_clearance: f64,
    #[serde(default = "default_normal")]
    pub default_cut_direction: String,
    #[serde(default = "default_inside_out")]
    pub default_radial_direction: String,
    #[serde(default)]
    pub finish_surface_mode: FinishSurfaceMode,
}

impl Default for BlankSetup {
    fn default() -> Self {
        Self {
            diameter: 40.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.01,
            two_sided: true,
            flip_axis: "Y".to_string(),
            material_preset: "brass".to_string(),
            safe_z: 5.0,
            skim_clearance: 0.6,
            default_cut_direction: "normal".to_string(),
            default_radial_direction: "inside_out".to_string(),
            finish_surface_mode: FinishSurfaceMode::Uniform,
        }
    }
}

fn default_simple() -> String {
    "simple".to_string()
}
fn default_func_code() -> String {
    "0.5 + 0.5 * cos(12 * r)".to_string()
}
fn default_func_overlay_code() -> String {
    "fbm(x * freq, y * freq, 4)".to_string()
}
fn default_func_overlay_params() -> Vec<FuncParamDef> {
    vec![FuncParamDef {
        name: "freq".to_string(),
        value: 6.0,
        min: 1.0,
        max: 32.0,
        step: 0.5,
    }]
}
fn default_add() -> String {
    "add".to_string()
}
fn default_clamp() -> String {
    "clamp".to_string()
}
fn default_function() -> String {
    "function".to_string()
}
fn default_all() -> String {
    "all".to_string()
}
fn default_1_u32() -> u32 {
    1
}
fn default_overlay_name() -> String {
    "Overlay 1".to_string()
}
fn default_text_font() -> String {
    "Georgia".to_string()
}
fn default_text_layout() -> String {
    "arc".to_string()
}
fn default_2_0_f64() -> f64 {
    2.0
}
fn default_18_0_f64() -> f64 {
    18.0
}
fn default_aniso_flip_mode() -> String {
    "smooth_blend".to_string()
}
fn default_0_50_f64() -> f64 {
    0.50
}
fn default_aniso_island_mode() -> String {
    "offset".to_string()
}
fn default_0_12_f64() -> f64 {
    0.12
}
fn default_42_u32() -> u32 {
    42
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct FuncParamDef {
    pub name: String,
    #[serde(default)]
    pub value: f64,
    #[serde(default)]
    pub min: f64,
    #[serde(default = "default_1_f64")]
    pub max: f64,
    #[serde(default = "default_0_01_f64")]
    pub step: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct OverlayLayer {
    #[serde(default)]
    pub id: String,
    #[serde(default = "default_overlay_name")]
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_function")]
    pub source_type: String,
    #[serde(default)]
    pub image_filename: Option<String>,
    #[serde(default)]
    pub image_invert: bool,
    #[serde(default = "default_simple")]
    pub mode: String,
    #[serde(default = "default_func_overlay_code")]
    pub code: String,
    #[serde(default = "default_func_overlay_params")]
    pub params: Vec<FuncParamDef>,
    #[serde(default = "default_add")]
    pub blend: String,
    #[serde(default = "default_0_15_f64")]
    pub depth_mm: f64,
    #[serde(default = "default_auto")]
    pub range_mode: String,
    #[serde(default)]
    pub range_min: f64,
    #[serde(default = "default_1_f64")]
    pub range_max: f64,
    #[serde(default = "default_clamp")]
    pub clamp_mode: String,
    #[serde(default = "default_all")]
    pub mask_mode: String,
    #[serde(default = "default_0_08_f64")]
    pub field_threshold: f64,
    #[serde(default = "default_0_05_f64")]
    pub field_feather: f64,
    #[serde(default = "default_100_f64")]
    pub scale_pct: f64,
    #[serde(default)]
    pub offset_x: f64,
    #[serde(default)]
    pub offset_y: f64,
    #[serde(default)]
    pub rotate_deg: f64,
    #[serde(default)]
    pub tile_input: bool,
    #[serde(default)]
    pub tile_mirror: bool,
    #[serde(default = "default_1_u32")]
    pub supersample: u32,
    // Text overlay fields (source_type == "text")
    #[serde(default)]
    pub text_content: String,
    #[serde(default = "default_text_font")]
    pub text_font: String,
    #[serde(default = "default_2_0_f64")]
    pub text_size_mm: f64,
    #[serde(default = "default_text_layout")]
    pub text_layout: String,
    #[serde(default = "default_18_0_f64")]
    pub text_arc_radius_mm: f64,
    #[serde(default = "default_90_f64")]
    pub text_arc_start_deg: f64,
    #[serde(default)]
    pub text_arc_flip: bool,
    #[serde(default)]
    pub text_letter_spacing: f64,
    #[serde(default)]
    pub text_bold: bool,
    #[serde(default)]
    pub text_italic: bool,
    #[serde(default)]
    pub text_bevel_mm: f64,
    // Per-Island Random Orientation (active when blend == "anisotropic")
    #[serde(default)]
    pub aniso_island_random_enabled: bool,
    #[serde(default = "default_aniso_island_mode")]
    pub aniso_island_mode: String,
    #[serde(default = "default_0_12_f64")]
    pub aniso_island_threshold: f64,
    #[serde(default = "default_42_u32")]
    pub aniso_island_seed: u32,
}

impl Default for OverlayLayer {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: default_overlay_name(),
            enabled: true,
            source_type: default_function(),
            image_filename: None,
            image_invert: false,
            mode: default_simple(),
            code: default_func_overlay_code(),
            params: default_func_overlay_params(),
            blend: default_add(),
            depth_mm: 0.15,
            range_mode: default_auto(),
            range_min: 0.0,
            range_max: 1.0,
            clamp_mode: default_clamp(),
            mask_mode: default_all(),
            field_threshold: 0.08,
            field_feather: 0.05,
            scale_pct: 100.0,
            offset_x: 0.0,
            offset_y: 0.0,
            rotate_deg: 0.0,
            tile_input: false,
            tile_mirror: false,
            supersample: 1,
            text_content: String::new(),
            text_font: default_text_font(),
            text_size_mm: 2.0,
            text_layout: default_text_layout(),
            text_arc_radius_mm: 18.0,
            text_arc_start_deg: 90.0,
            text_arc_flip: false,
            text_letter_spacing: 0.0,
            text_bold: false,
            text_italic: false,
            text_bevel_mm: 0.0,
            aniso_island_random_enabled: false,
            aniso_island_mode: default_aniso_island_mode(),
            aniso_island_threshold: 0.12,
            aniso_island_seed: 42,
        }
    }
}

fn default_relief() -> String {
    "relief".to_string()
}
fn default_direct_angle() -> String {
    "direct_angle".to_string()
}
fn default_180_f64() -> f64 {
    180.0
}
fn default_45_f64() -> f64 {
    45.0
}
fn default_0_70_f64() -> f64 {
    0.70
}
fn default_24_f64() -> f64 {
    24.0
}
fn default_stripe_phasor() -> String {
    "stripe_phasor".to_string()
}
fn default_0_03_f64() -> f64 {
    0.03
}
fn default_0_25_f64() -> f64 {
    0.25
}
fn default_side_input() -> String {
    "side_input".to_string()
}
fn default_sunburst() -> String {
    "sunburst".to_string()
}
fn default_6_f64() -> f64 {
    6.0
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SideReliefSetup {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_procedural")]
    pub source_type: String,
    #[serde(default)]
    pub source_filename: Option<String>,
    #[serde(default)]
    pub mesh_info: Option<String>,
    #[serde(default)]
    pub shared_two_sided: bool,
    #[serde(default = "default_0_9_f64")]
    pub relief_depth: f64,
    #[serde(default = "default_0_175_f64")]
    pub face_depth: f64,
    #[serde(default = "default_0_125_f64")]
    pub top_offset: f64,
    #[serde(default = "default_100_f64")]
    pub scale_pct: f64,
    #[serde(default = "default_1_f64")]
    pub aspect_ratio_x: f64,
    #[serde(default)]
    pub offset_x: f64,
    #[serde(default)]
    pub offset_y: f64,
    #[serde(default)]
    pub rotate_deg: f64,
    #[serde(default = "default_auto")]
    pub mesh_up_axis: String,
    #[serde(default)]
    pub mesh_tilt_x_deg: f64,
    #[serde(default)]
    pub mesh_tilt_y_deg: f64,
    #[serde(default)]
    pub z_floor_pct: f64,
    #[serde(default)]
    pub invert_z: bool,
    #[serde(default)]
    pub tile_input: bool,
    #[serde(default)]
    pub tile_mirror: bool,
    #[serde(default = "default_true")]
    pub add_coin_rim: bool,
    #[serde(default = "default_1_3_f64")]
    pub rim_width: f64,
    #[serde(default = "default_1_f64")]
    pub rim_height_ratio: f64,
    #[serde(default = "default_0_10_f64")]
    pub smoothing_sigma: f64,
    #[serde(default = "default_simple")]
    pub func_mode: String,
    #[serde(default = "default_func_code")]
    pub func_code: String,
    #[serde(default)]
    pub func_params: Vec<FuncParamDef>,
    #[serde(default = "default_auto")]
    pub func_range_mode: String,
    #[serde(default)]
    pub func_range_min: f64,
    #[serde(default = "default_1_f64")]
    pub func_range_max: f64,
    #[serde(default = "default_1_u32")]
    pub func_supersample: u32,
    #[serde(default)]
    pub func_overlay_enabled: bool,
    #[serde(default = "default_function")]
    pub func_overlay_source_type: String,
    #[serde(default)]
    pub func_overlay_image_filename: Option<String>,
    #[serde(default)]
    pub func_overlay_image_invert: bool,
    #[serde(default = "default_simple")]
    pub func_overlay_mode: String,
    #[serde(default = "default_func_overlay_code")]
    pub func_overlay_code: String,
    #[serde(default = "default_func_overlay_params")]
    pub func_overlay_params: Vec<FuncParamDef>,
    #[serde(default = "default_add")]
    pub func_overlay_blend: String,
    #[serde(default = "default_0_15_f64")]
    pub func_overlay_depth_mm: f64,
    #[serde(default = "default_auto")]
    pub func_overlay_range_mode: String,
    #[serde(default)]
    pub func_overlay_range_min: f64,
    #[serde(default = "default_1_f64")]
    pub func_overlay_range_max: f64,
    #[serde(default = "default_clamp")]
    pub func_overlay_clamp_mode: String,
    #[serde(default)]
    pub func_overlay_field_only: bool,
    #[serde(default = "default_all")]
    pub func_overlay_mask_mode: String,
    #[serde(default = "default_0_08_f64")]
    pub func_overlay_field_threshold: f64,
    #[serde(default = "default_0_05_f64")]
    pub func_overlay_field_feather: f64,
    #[serde(default = "default_100_f64")]
    pub func_overlay_scale_pct: f64,
    #[serde(default)]
    pub func_overlay_offset_x: f64,
    #[serde(default)]
    pub func_overlay_offset_y: f64,
    #[serde(default)]
    pub func_overlay_rotate_deg: f64,
    #[serde(default)]
    pub func_overlay_tile_input: bool,
    #[serde(default)]
    pub func_overlay_tile_mirror: bool,
    #[serde(default = "default_1_u32")]
    pub func_overlay_supersample: u32,
    #[serde(default)]
    pub func_overlays: Vec<OverlayLayer>,
    // Anisotropic Appearance Fabrication fields
    #[serde(default = "default_relief")]
    pub surface_mode: String,
    #[serde(default = "default_direct_angle")]
    pub aniso_mapping_mode: String,
    #[serde(default = "default_90_f64")]
    pub aniso_light_azimuth_deg: f64,
    #[serde(default)]
    pub aniso_angle_min_deg: f64,
    #[serde(default = "default_180_f64")]
    pub aniso_angle_max_deg: f64,
    #[serde(default)]
    pub aniso_contour_perpendicular: bool,
    #[serde(default)]
    pub aniso_relight_enabled: bool,
    #[serde(default = "default_45_f64")]
    pub aniso_relight_azimuth_deg: f64,
    #[serde(default = "default_45_f64")]
    pub aniso_relight_elevation_deg: f64,
    #[serde(default = "default_0_15_f64")]
    pub aniso_relight_ambient: f64,
    #[serde(default = "default_0_70_f64")]
    pub aniso_relight_diffuse: f64,
    #[serde(default = "default_0_35_f64")]
    pub aniso_relight_specular: f64,
    #[serde(default = "default_24_f64")]
    pub aniso_relight_shininess: f64,
    #[serde(default = "default_1_f64")]
    pub aniso_relight_contrast: f64,
    // Two-Image Directional ("Flip") Anisotropic fields
    #[serde(default = "default_aniso_flip_mode")]
    pub aniso_flip_mode: String,
    #[serde(default = "default_0_50_f64")]
    pub aniso_flip_cell_mm: f64,
    #[serde(default)]
    pub aniso_flip_angle_a_deg: f64,
    #[serde(default = "default_90_f64")]
    pub aniso_flip_angle_b_deg: f64,
    #[serde(default = "default_0_08_f64")]
    pub aniso_flip_dark_thresh: f64,
    #[serde(default)]
    pub aniso_flip_skip_dark: bool,
    #[serde(default)]
    pub aniso_image_b_filename: Option<String>,
    #[serde(default = "default_100_f64")]
    pub aniso_image_b_scale_pct: f64,
    #[serde(default)]
    pub aniso_image_b_offset_x: f64,
    #[serde(default)]
    pub aniso_image_b_offset_y: f64,
    #[serde(default)]
    pub aniso_image_b_rotate_deg: f64,
    #[serde(default)]
    pub aniso_image_b_invert: bool,
    // Per-Island Random Orientation fields
    #[serde(default)]
    pub aniso_island_random_enabled: bool,
    #[serde(default = "default_aniso_island_mode")]
    pub aniso_island_mode: String,
    #[serde(default = "default_0_12_f64")]
    pub aniso_island_threshold: f64,
    #[serde(default = "default_42_u32")]
    pub aniso_island_seed: u32,
}

impl SideReliefSetup {
    /// Effective overlay mask mode (`"all"`, `"field_only"`, `"model_only"`, `"rim_only"`),
    /// honoring legacy `func_overlay_field_only` when `func_overlay_mask_mode == "all"`.
    pub fn effective_overlay_mask_mode(&self) -> &str {
        match self.func_overlay_mask_mode.as_str() {
            "field_only" => "field_only",
            "model_only" => "model_only",
            "rim_only" => "rim_only",
            _ => {
                if self.func_overlay_field_only {
                    "field_only"
                } else {
                    "all"
                }
            }
        }
    }

    /// Return the ordered list of active overlay layers.
    /// If `func_overlays` is non-empty, returns only its enabled layers.
    /// Otherwise, if legacy `func_overlay_enabled` is true, synthesizes 1 legacy
    /// `OverlayLayer` with `id = "legacy"`.
    pub fn effective_overlay_layers(&self) -> Vec<OverlayLayer> {
        if !self.func_overlays.is_empty() {
            self.func_overlays
                .iter()
                .filter(|l| l.enabled)
                .cloned()
                .collect()
        } else if self.func_overlay_enabled {
            vec![OverlayLayer {
                id: "legacy".to_string(),
                name: default_overlay_name(),
                enabled: true,
                source_type: self.func_overlay_source_type.clone(),
                image_filename: self.func_overlay_image_filename.clone(),
                image_invert: self.func_overlay_image_invert,
                mode: self.func_overlay_mode.clone(),
                code: self.func_overlay_code.clone(),
                params: self.func_overlay_params.clone(),
                blend: self.func_overlay_blend.clone(),
                depth_mm: self.func_overlay_depth_mm,
                range_mode: self.func_overlay_range_mode.clone(),
                range_min: self.func_overlay_range_min,
                range_max: self.func_overlay_range_max,
                clamp_mode: self.func_overlay_clamp_mode.clone(),
                mask_mode: self.effective_overlay_mask_mode().to_string(),
                field_threshold: self.func_overlay_field_threshold,
                field_feather: self.func_overlay_field_feather,
                scale_pct: self.func_overlay_scale_pct,
                offset_x: self.func_overlay_offset_x,
                offset_y: self.func_overlay_offset_y,
                rotate_deg: self.func_overlay_rotate_deg,
                tile_input: self.func_overlay_tile_input,
                tile_mirror: self.func_overlay_tile_mirror,
                supersample: self.func_overlay_supersample,
                aniso_island_random_enabled: self.aniso_island_random_enabled,
                aniso_island_mode: self.aniso_island_mode.clone(),
                aniso_island_threshold: self.aniso_island_threshold,
                aniso_island_seed: self.aniso_island_seed,
                ..OverlayLayer::default()
            }]
        } else {
            Vec::new()
        }
    }

    /// Whether any overlay layer is currently active (multi-layer stack or legacy single overlay).
    pub fn has_active_overlays(&self) -> bool {
        if !self.func_overlays.is_empty() {
            self.func_overlays.iter().any(|l| l.enabled)
        } else {
            self.func_overlay_enabled
        }
    }

    /// Whether any enabled overlay layer uses `blend == "anisotropic"`.
    pub fn has_active_anisotropic_overlays(&self) -> bool {
        self.effective_overlay_layers()
            .iter()
            .any(|l| l.blend == "anisotropic")
    }
}

impl Default for SideReliefSetup {
    fn default() -> Self {
        Self {
            enabled: true,
            source_type: "procedural".to_string(),
            source_filename: None,
            mesh_info: None,
            shared_two_sided: false,
            relief_depth: 0.9,
            face_depth: 0.175,
            top_offset: 0.125,
            scale_pct: 100.0,
            aspect_ratio_x: 1.0,
            offset_x: 0.0,
            offset_y: 0.0,
            rotate_deg: 0.0,
            mesh_up_axis: "auto".to_string(),
            mesh_tilt_x_deg: 0.0,
            mesh_tilt_y_deg: 0.0,
            z_floor_pct: 0.0,
            invert_z: false,
            tile_input: false,
            tile_mirror: false,
            add_coin_rim: true,
            rim_width: 1.3,
            rim_height_ratio: 1.0,
            smoothing_sigma: 0.1,
            func_mode: default_simple(),
            func_code: default_func_code(),
            func_params: Vec::new(),
            func_range_mode: default_auto(),
            func_range_min: 0.0,
            func_range_max: 1.0,
            func_supersample: 1,
            func_overlay_enabled: false,
            func_overlay_source_type: default_function(),
            func_overlay_image_filename: None,
            func_overlay_image_invert: false,
            func_overlay_mode: default_simple(),
            func_overlay_code: default_func_overlay_code(),
            func_overlay_params: default_func_overlay_params(),
            func_overlay_blend: default_add(),
            func_overlay_depth_mm: 0.15,
            func_overlay_range_mode: default_auto(),
            func_overlay_range_min: 0.0,
            func_overlay_range_max: 1.0,
            func_overlay_clamp_mode: default_clamp(),
            func_overlay_field_only: false,
            func_overlay_mask_mode: default_all(),
            func_overlay_field_threshold: 0.08,
            func_overlay_field_feather: 0.05,
            func_overlay_scale_pct: 100.0,
            func_overlay_offset_x: 0.0,
            func_overlay_offset_y: 0.0,
            func_overlay_rotate_deg: 0.0,
            func_overlay_tile_input: false,
            func_overlay_tile_mirror: false,
            func_overlay_supersample: 1,
            func_overlays: Vec::new(),
            surface_mode: default_relief(),
            aniso_mapping_mode: default_direct_angle(),
            aniso_light_azimuth_deg: 90.0,
            aniso_angle_min_deg: 0.0,
            aniso_angle_max_deg: 180.0,
            aniso_contour_perpendicular: false,
            aniso_relight_enabled: false,
            aniso_relight_azimuth_deg: 45.0,
            aniso_relight_elevation_deg: 45.0,
            aniso_relight_ambient: 0.15,
            aniso_relight_diffuse: 0.70,
            aniso_relight_specular: 0.35,
            aniso_relight_shininess: 24.0,
            aniso_relight_contrast: 1.0,
            aniso_flip_mode: default_aniso_flip_mode(),
            aniso_flip_cell_mm: 0.50,
            aniso_flip_angle_a_deg: 0.0,
            aniso_flip_angle_b_deg: 90.0,
            aniso_flip_dark_thresh: 0.08,
            aniso_flip_skip_dark: false,
            aniso_image_b_filename: None,
            aniso_image_b_scale_pct: 100.0,
            aniso_image_b_offset_x: 0.0,
            aniso_image_b_offset_y: 0.0,
            aniso_image_b_rotate_deg: 0.0,
            aniso_image_b_invert: false,
            aniso_island_random_enabled: false,
            aniso_island_mode: default_aniso_island_mode(),
            aniso_island_threshold: 0.12,
            aniso_island_seed: 42,
        }
    }
}

fn default_polar() -> String {
    "polar".to_string()
}
fn default_normalized() -> String {
    "normalized".to_string()
}
fn default_blank() -> String {
    "blank".to_string()
}
fn default_depth_norm() -> String {
    "depth_norm".to_string()
}
fn default_throttle() -> String {
    "throttle".to_string()
}
fn default_parametric_expr_a() -> String {
    "0.2 + 0.72 * t + 0.06 * sin(petals * tau * t)".to_string()
}
fn default_parametric_expr_b() -> String {
    "turns * tau * t + k * tau / max(N, 1)".to_string()
}
fn default_parametric_expr_z() -> String {
    "0.35 + 0.65 * (0.5 + 0.5 * cos(petals * tau * t))".to_string()
}
fn default_parametric_params() -> Vec<FuncParamDef> {
    vec![
        FuncParamDef {
            name: "petals".to_string(),
            value: 12.0,
            min: 1.0,
            max: 64.0,
            step: 1.0,
        },
        FuncParamDef {
            name: "turns".to_string(),
            value: 6.0,
            min: 1.0,
            max: 32.0,
            step: 1.0,
        },
    ]
}
fn default_100000_usize() -> usize {
    100_000
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct OperationParams {
    pub id: String,
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub tool_id: String,
    pub strategy: StrategyType,
    #[serde(default = "default_0_08_f64")]
    pub stepover: f64,
    #[serde(default = "default_0_10_f64")]
    pub max_stepdown: f64,
    #[serde(default)]
    pub stock_to_leave_z: f64,
    #[serde(default)]
    pub stock_to_leave_xy: f64,
    #[serde(default = "default_true")]
    pub rest_machining: bool,
    #[serde(default = "default_true")]
    pub smart_multi_depth: bool,
    #[serde(default)]
    pub skip_finished_areas: bool,
    #[serde(default = "default_0_02_f64")]
    pub rest_threshold: f64,
    #[serde(default)]
    pub raster_angle_deg: f64,
    #[serde(default)]
    pub spiral_outside_in: bool,
    #[serde(default = "default_default_str")]
    pub radial_direction: String,
    #[serde(default = "default_default_str")]
    pub cut_direction: String,
    #[serde(default = "default_true")]
    pub chamfer_inner: bool,
    #[serde(default)]
    pub chamfer_outer: bool,
    #[serde(default = "default_0_15_f64")]
    pub chamfer_width: f64,
    #[serde(default = "default_0_08_f64")]
    pub chamfer_tip_offset: f64,
    #[serde(default = "default_true")]
    pub finish_unreachable_regions: bool,
    #[serde(default)]
    pub chamfer_rim_to_edge: bool,
    #[serde(default = "default_single_ring")]
    pub face_rim_mode: String,
    #[serde(default)]
    pub face_rim_stepover: Option<f64>,
    #[serde(default)]
    pub face_final_stepover: Option<f64>,
    #[serde(default)]
    pub face_final_stepdown: Option<f64>,
    #[serde(default)]
    pub face_final_feed_xy: Option<f64>,
    #[serde(default)]
    pub area_mask_enabled: bool,
    #[serde(default)]
    pub area_mask_mode: AreaMaskMode,
    #[serde(default)]
    pub area_mask_r_min: Option<f64>,
    #[serde(default)]
    pub area_mask_r_max: Option<f64>,
    #[serde(default)]
    pub area_mask_angle_min_deg: Option<f64>,
    #[serde(default)]
    pub area_mask_angle_max_deg: Option<f64>,
    #[serde(default)]
    pub area_mask_x_min: Option<f64>,
    #[serde(default)]
    pub area_mask_x_max: Option<f64>,
    #[serde(default)]
    pub area_mask_y_min: Option<f64>,
    #[serde(default)]
    pub area_mask_y_max: Option<f64>,
    #[serde(default = "default_12000")]
    pub rpm: i32,
    #[serde(default = "default_300_f64")]
    pub feed_xy: f64,
    #[serde(default = "default_100_f64")]
    pub feed_z: f64,
    #[serde(default = "default_simple")]
    pub parametric_mode: String,
    #[serde(default = "default_polar")]
    pub parametric_coord_mode: String,
    #[serde(default = "default_normalized")]
    pub parametric_units: String,
    #[serde(default = "default_blank")]
    pub parametric_z_ref: String,
    #[serde(default = "default_depth_norm")]
    pub parametric_z_mode: String,
    #[serde(default)]
    pub parametric_max_depth_mm: Option<f64>,
    #[serde(default = "default_parametric_expr_a")]
    pub parametric_expr_a: String,
    #[serde(default = "default_parametric_expr_b")]
    pub parametric_expr_b: String,
    #[serde(default = "default_parametric_expr_z")]
    pub parametric_expr_z: String,
    #[serde(default)]
    pub parametric_script: String,
    #[serde(default)]
    pub parametric_script_curves: Option<Vec<Vec<[f64; 3]>>>,
    #[serde(default = "default_parametric_params")]
    pub parametric_params: Vec<FuncParamDef>,
    #[serde(default)]
    pub parametric_t_min: f64,
    #[serde(default = "default_1_f64")]
    pub parametric_t_max: f64,
    #[serde(default = "default_1_u32")]
    pub parametric_curve_count: u32,
    #[serde(default = "default_0_02_f64")]
    pub parametric_chord_tol_mm: f64,
    #[serde(default = "default_100000_usize")]
    pub parametric_max_points: usize,
    #[serde(default = "default_true")]
    pub parametric_clip_boundary: bool,
    #[serde(default = "default_throttle")]
    pub parametric_radial_check_mode: String,
    // Anisotropic Appearance Fabrication operation parameters
    #[serde(default = "default_stripe_phasor")]
    pub aniso_algorithm: String,
    #[serde(default = "default_0_03_f64")]
    pub aniso_engrave_depth_mm: f64,
    #[serde(default)]
    pub aniso_depth_mod_mm: f64,
    #[serde(default = "default_all")]
    pub aniso_region_mask: String,
    #[serde(default = "default_0_08_f64")]
    pub aniso_field_threshold: f64,
    #[serde(default)]
    pub aniso_skip_dark_bg: bool,
    #[serde(default = "default_0_12_f64")]
    pub aniso_dark_threshold: f64,
    #[serde(default = "default_0_25_f64")]
    pub aniso_clearance_mm: f64,
    #[serde(default = "default_side_input")]
    pub aniso_source: String,
    #[serde(default = "default_sunburst")]
    pub aniso_preset: String,
    #[serde(default = "default_6_f64")]
    pub aniso_preset_freq: f64,
    #[serde(default)]
    pub aniso_image_filename: Option<String>,
    #[serde(default)]
    pub aniso_mapping_mode: Option<String>,
    #[serde(default)]
    pub aniso_light_azimuth_deg: Option<f64>,
    #[serde(default = "default_0_15_f64")]
    pub aniso_stitch_tol_mm: f64,
    #[serde(default = "default_true")]
    pub aniso_drape_on_relief: bool,
}

impl Default for OperationParams {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            enabled: true,
            tool_id: String::new(),
            strategy: StrategyType::SpiralFinish,
            stepover: 0.08,
            max_stepdown: 0.10,
            stock_to_leave_z: 0.0,
            stock_to_leave_xy: 0.0,
            rest_machining: true,
            smart_multi_depth: true,
            skip_finished_areas: false,
            rest_threshold: 0.02,
            raster_angle_deg: 0.0,
            spiral_outside_in: false,
            radial_direction: "default".to_string(),
            cut_direction: "default".to_string(),
            chamfer_inner: true,
            chamfer_outer: false,
            chamfer_width: 0.15,
            chamfer_tip_offset: 0.08,
            finish_unreachable_regions: true,
            chamfer_rim_to_edge: false,
            face_rim_mode: "single_ring".to_string(),
            face_rim_stepover: None,
            face_final_stepover: None,
            face_final_stepdown: None,
            face_final_feed_xy: None,
            area_mask_enabled: false,
            area_mask_mode: AreaMaskMode::Polar,
            area_mask_r_min: None,
            area_mask_r_max: None,
            area_mask_angle_min_deg: None,
            area_mask_angle_max_deg: None,
            area_mask_x_min: None,
            area_mask_x_max: None,
            area_mask_y_min: None,
            area_mask_y_max: None,
            rpm: 12000,
            feed_xy: 300.0,
            feed_z: 100.0,
            parametric_mode: default_simple(),
            parametric_coord_mode: default_polar(),
            parametric_units: default_normalized(),
            parametric_z_ref: default_blank(),
            parametric_z_mode: default_depth_norm(),
            parametric_max_depth_mm: None,
            parametric_expr_a: default_parametric_expr_a(),
            parametric_expr_b: default_parametric_expr_b(),
            parametric_expr_z: default_parametric_expr_z(),
            parametric_script: String::new(),
            parametric_script_curves: None,
            parametric_params: default_parametric_params(),
            parametric_t_min: 0.0,
            parametric_t_max: 1.0,
            parametric_curve_count: 1,
            parametric_chord_tol_mm: 0.02,
            parametric_max_points: 100_000,
            parametric_clip_boundary: true,
            parametric_radial_check_mode: default_throttle(),
            aniso_algorithm: default_stripe_phasor(),
            aniso_engrave_depth_mm: 0.03,
            aniso_depth_mod_mm: 0.0,
            aniso_region_mask: default_all(),
            aniso_field_threshold: 0.08,
            aniso_skip_dark_bg: false,
            aniso_dark_threshold: 0.12,
            aniso_clearance_mm: 0.25,
            aniso_source: default_side_input(),
            aniso_preset: default_sunburst(),
            aniso_preset_freq: 6.0,
            aniso_image_filename: None,
            aniso_mapping_mode: None,
            aniso_light_azimuth_deg: None,
            aniso_stitch_tol_mm: 0.15,
            aniso_drape_on_relief: true,
        }
    }
}

pub fn resolve_cut_direction(op: &OperationParams, blank: Option<&BlankSetup>) -> &'static str {
    if op.cut_direction == "default" {
        if let Some(b) = blank {
            if b.default_cut_direction == "reverse" {
                return "reverse";
            }
        }
        return "normal";
    }
    if op.cut_direction == "reverse" {
        "reverse"
    } else {
        "normal"
    }
}

pub fn resolve_radial_direction(op: &OperationParams, blank: Option<&BlankSetup>) -> &'static str {
    if op.radial_direction == "inside_out" {
        return "inside_out";
    }
    if op.radial_direction == "outside_in" {
        return "outside_in";
    }
    if op.spiral_outside_in {
        return "outside_in";
    }
    if let Some(b) = blank {
        if b.default_radial_direction == "outside_in" {
            return "outside_in";
        }
        if b.default_radial_direction == "inside_out" {
            return "inside_out";
        }
    }
    "inside_out"
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ProbePointMeasurement {
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub z: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AutoLevelConfig {
    #[serde(default)]
    pub mode: AutoLevelMode,
    #[serde(default = "default_1_5_f64")]
    pub edge_margin: f64,
    #[serde(default = "default_5_i32")]
    pub g32_grid_points: i32,
    #[serde(default = "default_2_i32")]
    pub probe_rings: i32,
    #[serde(default = "default_12_i32")]
    pub outer_ring_points: i32,
    #[serde(default = "default_3_f64")]
    pub probe_clearance_z: f64,
    #[serde(default = "default_neg_3_f64")]
    pub probe_max_depth: f64,
    #[serde(default = "default_60_f64")]
    pub probe_feed: f64,
    #[serde(default = "default_0_40_f64")]
    pub max_segment_length: f64,
    #[serde(default)]
    pub z_probe_enabled: bool,
    #[serde(default = "default_center")]
    pub z_probe_location: String,
    #[serde(default)]
    pub z_probe_x: f64,
    #[serde(default)]
    pub z_probe_y: f64,
    #[serde(default)]
    pub z_probe_offset: f64,
    #[serde(default = "default_true")]
    pub z_probe_pause_prompt: bool,
    #[serde(default = "default_100_f64")]
    pub z_probe_fast_feed: f64,
    #[serde(default = "default_25_f64")]
    pub z_probe_slow_feed: f64,
    #[serde(default)]
    pub measurements_obverse: Vec<ProbePointMeasurement>,
    #[serde(default)]
    pub measurements_reverse: Vec<ProbePointMeasurement>,
}

impl Default for AutoLevelConfig {
    fn default() -> Self {
        Self {
            mode: AutoLevelMode::None,
            edge_margin: 1.5,
            g32_grid_points: 5,
            probe_rings: 2,
            outer_ring_points: 12,
            probe_clearance_z: 3.0,
            probe_max_depth: -3.0,
            probe_feed: 60.0,
            max_segment_length: 0.4,
            z_probe_enabled: false,
            z_probe_location: "center".to_string(),
            z_probe_x: 0.0,
            z_probe_y: 0.0,
            z_probe_offset: 0.0,
            z_probe_pause_prompt: true,
            z_probe_fast_feed: 100.0,
            z_probe_slow_feed: 25.0,
            measurements_obverse: Vec::new(),
            measurements_reverse: Vec::new(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct PostProcessorConfig {
    #[serde(default = "default_m6_combined")]
    pub tool_change_mode: String,
    #[serde(default)]
    pub use_air_assist: bool,
    #[serde(default)]
    pub spindle_warmup_sec: f64,
    #[serde(default = "default_true")]
    pub return_g28_at_end: bool,
    #[serde(default = "default_true")]
    pub include_thumbnail: bool,
}

impl Default for PostProcessorConfig {
    fn default() -> Self {
        Self {
            tool_change_mode: "m6_combined".to_string(),
            use_air_assist: false,
            spindle_warmup_sec: 0.0,
            return_g28_at_end: true,
            include_thumbnail: true,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct CoinProject {
    #[serde(default = "default_project_name")]
    pub name: String,
    #[serde(default = "default_true")]
    pub sync_common_relief: bool,
    #[serde(default = "default_true")]
    pub sync_operations: bool,
    #[serde(default = "default_0_20_f64")]
    pub min_thickness_warn: f64,
    #[serde(default)]
    pub blank: BlankSetup,
    #[serde(default)]
    pub obverse: SideReliefSetup,
    #[serde(default)]
    pub reverse: SideReliefSetup,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(default)]
    pub operations_obverse: Vec<OperationParams>,
    #[serde(default)]
    pub operations_reverse: Vec<OperationParams>,
    #[serde(default)]
    pub autolevel: AutoLevelConfig,
    #[serde(default)]
    pub post: PostProcessorConfig,
}

impl Default for CoinProject {
    fn default() -> Self {
        Self {
            name: default_project_name(),
            sync_common_relief: true,
            sync_operations: true,
            min_thickness_warn: 0.20,
            blank: BlankSetup::default(),
            obverse: SideReliefSetup::default(),
            reverse: SideReliefSetup::default(),
            tools: Vec::new(),
            operations_obverse: Vec::new(),
            operations_reverse: Vec::new(),
            autolevel: AutoLevelConfig::default(),
            post: PostProcessorConfig::default(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ToolpathMove {
    pub kind: MoveKind,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    #[serde(default)]
    pub role: ChainRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feed_override: Option<f64>,
}

impl ToolpathMove {
    pub fn new(kind: MoveKind, x: f64, y: f64, z: f64, role: ChainRole) -> Self {
        Self {
            kind,
            x,
            y,
            z,
            role,
            feed_override: None,
        }
    }

    pub fn with_feed(
        kind: MoveKind,
        x: f64,
        y: f64,
        z: f64,
        role: ChainRole,
        feed_override: Option<f64>,
    ) -> Self {
        Self {
            kind,
            x,
            y,
            z,
            role,
            feed_override,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct OperationStats {
    pub operation_id: String,
    pub operation_name: String,
    pub tool_name: String,
    pub strategy: String,
    pub cut_distance_mm: f64,
    pub rapid_distance_mm: f64,
    pub plunge_distance_mm: f64,
    pub estimated_time_sec: f64,
    pub pre_relief_passes: i32,
    pub pre_relief_cut_mm: f64,
    pub main_cut_mm: f64,
    pub air_cut_saved_pct: f64,
    pub volume_removed_mm3: f64,
    pub remaining_uncut_area_pct: f64,
    #[serde(default)]
    pub overload_segment_count: usize,
    #[serde(default)]
    pub max_radial_engagement_mm: f64,
    #[serde(default)]
    pub warnings: Vec<String>,
}

impl Default for OperationStats {
    fn default() -> Self {
        Self {
            operation_id: String::new(),
            operation_name: String::new(),
            tool_name: String::new(),
            strategy: String::new(),
            cut_distance_mm: 0.0,
            rapid_distance_mm: 0.0,
            plunge_distance_mm: 0.0,
            estimated_time_sec: 0.0,
            pre_relief_passes: 0,
            pre_relief_cut_mm: 0.0,
            main_cut_mm: 0.0,
            air_cut_saved_pct: 0.0,
            volume_removed_mm3: 0.0,
            remaining_uncut_area_pct: 0.0,
            overload_segment_count: 0,
            max_radial_engagement_mm: 0.0,
            warnings: Vec::new(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct OperationResult {
    pub op_id: String,
    pub moves: Vec<ToolpathMove>,
    pub stats: OperationStats,
    #[serde(default)]
    pub stock_after: Vec<f32>,
    #[serde(default)]
    pub rest_thickness: Vec<f32>,
    #[serde(default)]
    pub grid_nx: usize,
    #[serde(default)]
    pub grid_ny: usize,
}

#[allow(clippy::too_many_arguments)]
fn make_makera_metal_tool(
    tool_id: &str,
    name: &str,
    tool_number: i32,
    tool_type: ToolType,
    category: ToolCategory,
    diameter: f64,
    flute_length: f64,
    flutes: i32,
    stepover: f64,
    al_preset: (i32, f64, f64, f64),
    brass_preset: (i32, f64, f64, f64),
    copper_preset: (i32, f64, f64, f64),
    tip_diameter: f64,
    included_angle_deg: f64,
) -> ToolDefinition {
    let (al_rpm, al_fxy, al_fz, al_doc) = al_preset;
    let (br_rpm, br_fxy, br_fz, br_doc) = brass_preset;
    let (cu_rpm, cu_fxy, cu_fz, cu_doc) = copper_preset;

    let mut presets = HashMap::new();
    presets.insert(
        "aluminum".to_string(),
        MaterialCutPreset {
            rpm: al_rpm,
            feed_xy: al_fxy,
            feed_z: al_fz,
            stepdown: al_doc,
            stepover,
        },
    );
    presets.insert(
        "brass".to_string(),
        MaterialCutPreset {
            rpm: br_rpm,
            feed_xy: br_fxy,
            feed_z: br_fz,
            stepdown: br_doc,
            stepover,
        },
    );
    let cu_cut = MaterialCutPreset {
        rpm: cu_rpm,
        feed_xy: cu_fxy,
        feed_z: cu_fz,
        stepdown: cu_doc,
        stepover,
    };
    presets.insert("copper".to_string(), cu_cut.clone());
    presets.insert("silver".to_string(), cu_cut.clone());
    presets.insert("gold".to_string(), cu_cut);

    ToolDefinition {
        id: tool_id.to_string(),
        name: name.to_string(),
        tool_number,
        tool_type,
        category: Some(category),
        diameter,
        tip_diameter,
        included_angle_deg,
        flute_length,
        flutes,
        default_rpm: br_rpm,
        default_feed_xy: br_fxy,
        default_feed_z: br_fz,
        default_stepdown: br_doc,
        default_stepover: stepover,
        spring_loaded: false,
        material_presets: presets,
    }
}

pub fn default_makera_tools() -> Vec<ToolDefinition> {
    vec![
        make_makera_metal_tool(
            "t1_flat_3175",
            "3.175×12mm (1/8\") Flat Endmill (Metal)",
            1,
            ToolType::Flat,
            ToolCategory::EndMill,
            3.175,
            12.0,
            1,
            1.25,
            (12000, 500.0, 200.0, 0.20),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t2_flat_150",
            "1.5×6mm Flat Endmill (Metal)",
            2,
            ToolType::Flat,
            ToolCategory::EndMill,
            1.5,
            6.0,
            1,
            0.60,
            (12000, 500.0, 200.0, 0.10),
            (12000, 300.0, 100.0, 0.05),
            (12000, 300.0, 100.0, 0.05),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t3_ball_100",
            "1.0×3mm Ball-Nose Endmill (Metal)",
            3,
            ToolType::Ball,
            ToolCategory::BallNose,
            1.0,
            3.0,
            2,
            0.12,
            (12000, 500.0, 200.0, 0.20),
            (12000, 500.0, 200.0, 0.10),
            (12000, 500.0, 200.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t4_ball_050",
            "0.5×2mm Ball-Nose Endmill (Metal Fine)",
            4,
            ToolType::Ball,
            ToolCategory::BallNose,
            0.5,
            2.0,
            2,
            0.06,
            (12000, 400.0, 150.0, 0.10),
            (12000, 350.0, 120.0, 0.06),
            (12000, 350.0, 120.0, 0.06),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t5_vbit_020_30deg",
            "0.2mm×30° Engraving Bit (Metal)",
            5,
            ToolType::VEngrave,
            ToolCategory::Engraving,
            3.175,
            8.0,
            1,
            0.07,
            (12000, 500.0, 200.0, 0.20),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.20,
            30.0,
        ),
        make_makera_metal_tool(
            "t6_taper_ball_025r",
            "0.5mm (R0.25) 20° Tapered Ball (Metal)",
            6,
            ToolType::TaperedBall,
            ToolCategory::BallNose,
            3.175,
            12.0,
            2,
            0.06,
            (12000, 500.0, 180.0, 0.15),
            (12000, 400.0, 150.0, 0.10),
            (12000, 400.0, 150.0, 0.10),
            0.50,
            20.0,
        ),
        make_makera_metal_tool(
            "t7_flat_250",
            "2.5×12mm Flat Endmill (Metal)",
            7,
            ToolType::Flat,
            ToolCategory::EndMill,
            2.5,
            12.0,
            1,
            1.00,
            (12000, 500.0, 200.0, 0.20),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t8_flat_200",
            "2.0×8mm Flat Endmill (Metal)",
            8,
            ToolType::Flat,
            ToolCategory::EndMill,
            2.0,
            8.0,
            1,
            0.80,
            (12000, 500.0, 200.0, 0.15),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t9_flat_100",
            "1.0×3mm Flat Endmill (Metal)",
            9,
            ToolType::Flat,
            ToolCategory::EndMill,
            1.0,
            3.0,
            1,
            0.40,
            (12000, 500.0, 200.0, 0.10),
            (12000, 300.0, 100.0, 0.05),
            (12000, 300.0, 100.0, 0.05),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t10_ball_3175",
            "3.175×10mm (1/8\") Ball-Nose Endmill (Metal)",
            10,
            ToolType::Ball,
            ToolCategory::BallNose,
            3.175,
            10.0,
            2,
            0.40,
            (12000, 500.0, 200.0, 0.20),
            (12000, 500.0, 200.0, 0.10),
            (12000, 500.0, 200.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t11_ball_250",
            "2.5×7.5mm Ball-Nose Endmill (Metal)",
            11,
            ToolType::Ball,
            ToolCategory::BallNose,
            2.5,
            7.5,
            2,
            0.30,
            (12000, 500.0, 200.0, 0.20),
            (12000, 500.0, 200.0, 0.10),
            (12000, 500.0, 200.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t12_ball_200",
            "2.0×6mm Ball-Nose Endmill (Metal)",
            12,
            ToolType::Ball,
            ToolCategory::BallNose,
            2.0,
            6.0,
            2,
            0.24,
            (12000, 500.0, 200.0, 0.20),
            (12000, 500.0, 200.0, 0.10),
            (12000, 500.0, 200.0, 0.10),
            0.0,
            30.0,
        ),
        make_makera_metal_tool(
            "t13_ball_150",
            "1.5×4.5mm Ball-Nose Endmill (Metal)",
            13,
            ToolType::Ball,
            ToolCategory::BallNose,
            1.5,
            4.5,
            2,
            0.18,
            (12000, 500.0, 200.0, 0.20),
            (12000, 500.0, 200.0, 0.10),
            (12000, 500.0, 200.0, 0.10),
            0.0,
            30.0,
        ),
        {
            let mut t14 = make_makera_metal_tool(
                "t14_vbit_010_60deg",
                "0.1mm×60° Engraving Bit (Metal)",
                14,
                ToolType::VEngrave,
                ToolCategory::Engraving,
                3.175,
                2.6,
                1,
                0.05,
                (12000, 500.0, 200.0, 0.05),
                (9000, 250.0, 50.0, 0.0125),
                (12000, 300.0, 50.0, 0.025),
                0.10,
                60.0,
            );
            let ag_au = MaterialCutPreset {
                rpm: 12000,
                feed_xy: 300.0,
                feed_z: 100.0,
                stepdown: 0.10,
                stepover: 0.05,
            };
            t14.material_presets.insert("silver".to_string(), ag_au.clone());
            t14.material_presets.insert("gold".to_string(), ag_au);
            t14
        },
        make_makera_metal_tool(
            "t15_vbit_030_30deg",
            "0.3mm×30° Engraving Bit (Metal)",
            15,
            ToolType::VEngrave,
            ToolCategory::Engraving,
            3.175,
            8.0,
            1,
            0.10,
            (12000, 500.0, 200.0, 0.20),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.30,
            30.0,
        ),
        make_makera_metal_tool(
            "t16_vbit_040_30deg",
            "0.4mm×30° Engraving Bit (Metal)",
            16,
            ToolType::VEngrave,
            ToolCategory::Engraving,
            3.175,
            8.0,
            1,
            0.14,
            (12000, 500.0, 200.0, 0.20),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.40,
            30.0,
        ),
        make_makera_metal_tool(
            "t17_vbit_050_30deg",
            "0.5mm×30° Engraving Bit (Metal)",
            17,
            ToolType::VEngrave,
            ToolCategory::Engraving,
            3.175,
            8.0,
            1,
            0.18,
            (12000, 500.0, 200.0, 0.20),
            (12000, 300.0, 100.0, 0.10),
            (12000, 300.0, 100.0, 0.10),
            0.50,
            30.0,
        ),
        make_makera_metal_tool(
            "t18_chamfer_010_90deg",
            "0.1mm×90° Chamfering Bit (Metal)",
            18,
            ToolType::VEngrave,
            ToolCategory::Chamfer,
            3.175,
            6.0,
            2,
            0.08,
            (12000, 600.0, 200.0, 0.20),
            (12000, 500.0, 100.0, 0.10),
            (12000, 500.0, 100.0, 0.10),
            0.10,
            90.0,
        ),
        make_makera_metal_tool(
            "diamond_drag_rigid",
            "Diamond Drag (Rigid / Non-Spring)",
            19,
            ToolType::DiamondDrag,
            ToolCategory::Engraving,
            3.175,
            10.0,
            1,
            0.10,
            (0, 600.0, 150.0, 0.03),
            (0, 600.0, 150.0, 0.03),
            (0, 600.0, 150.0, 0.03),
            0.05,
            90.0,
        ),
        {
            let mut t20 = make_makera_metal_tool(
                "diamond_drag_spring",
                "Diamond Drag (Spring-Loaded)",
                20,
                ToolType::DiamondDrag,
                ToolCategory::Engraving,
                3.175,
                10.0,
                1,
                0.10,
                (0, 800.0, 200.0, 0.50),
                (0, 800.0, 200.0, 0.50),
                (0, 800.0, 200.0, 0.50),
                0.05,
                90.0,
            );
            t20.spring_loaded = true;
            t20
        },
    ]
}

pub fn default_operations(prefix: &str) -> Vec<OperationParams> {
    let chamfer_id = if prefix.is_empty() {
        "op_chamfer_rim".to_string()
    } else {
        format!("{prefix}_op_chamfer_rim")
    };
    vec![
        OperationParams {
            id: format!("{prefix}_op0_face"),
            name: "Face Blank Top".to_string(),
            enabled: true,
            tool_id: "t1_flat_3175".to_string(),
            strategy: StrategyType::FaceTop,
            stepover: 1.25,
            max_stepdown: 0.10,
            stock_to_leave_z: 0.0,
            stock_to_leave_xy: 0.0,
            rest_machining: true,
            smart_multi_depth: false,
            skip_finished_areas: false,
            rest_threshold: 0.01,
            rpm: 12000,
            feed_xy: 300.0,
            feed_z: 100.0,
            ..OperationParams::default()
        },
        OperationParams {
            id: format!("{prefix}_op1_rough"),
            name: "Bulk Roughing".to_string(),
            enabled: true,
            tool_id: "t1_flat_3175".to_string(),
            strategy: StrategyType::WaterlineRough,
            stepover: 1.25,
            max_stepdown: 0.10,
            stock_to_leave_z: 0.05,
            stock_to_leave_xy: 0.05,
            rest_machining: true,
            smart_multi_depth: true,
            skip_finished_areas: false,
            rest_threshold: 0.025,
            rpm: 12000,
            feed_xy: 300.0,
            feed_z: 100.0,
            ..OperationParams::default()
        },
        OperationParams {
            id: format!("{prefix}_op2_finish"),
            name: "Spiral Semi/Finish".to_string(),
            enabled: true,
            tool_id: "t12_ball_200".to_string(),
            strategy: StrategyType::SpiralFinish,
            stepover: 0.24,
            max_stepdown: 0.1,
            stock_to_leave_z: 0.0125,
            stock_to_leave_xy: 0.0125,
            rest_machining: true,
            smart_multi_depth: true,
            skip_finished_areas: false,
            rest_threshold: 0.02,
            rpm: 12000,
            feed_xy: 500.0,
            feed_z: 200.0,
            ..OperationParams::default()
        },
        OperationParams {
            id: format!("{prefix}_op3_detail"),
            name: "Rest Micro-Engrave".to_string(),
            enabled: true,
            tool_id: "t14_vbit_010_60deg".to_string(),
            strategy: StrategyType::RestDetail,
            stepover: 0.05,
            max_stepdown: 0.0125,
            stock_to_leave_z: 0.0,
            stock_to_leave_xy: 0.0,
            rest_machining: true,
            smart_multi_depth: true,
            skip_finished_areas: true,
            rest_threshold: 0.025,
            rpm: 9000,
            feed_xy: 350.0,
            feed_z: 50.0,
            ..OperationParams::default()
        },
        OperationParams {
            id: chamfer_id,
            name: "Rim Chamfer".to_string(),
            enabled: false,
            tool_id: "t18_chamfer_010_90deg".to_string(),
            strategy: StrategyType::ChamferRim,
            stepover: 0.08,
            max_stepdown: 0.1,
            stock_to_leave_z: 0.0,
            stock_to_leave_xy: 0.0,
            rest_machining: true,
            smart_multi_depth: false,
            skip_finished_areas: false,
            rest_threshold: 0.02,
            chamfer_inner: true,
            chamfer_outer: false,
            chamfer_width: 0.15,
            chamfer_tip_offset: 0.08,
            rpm: 12000,
            feed_xy: 500.0,
            feed_z: 200.0,
            ..OperationParams::default()
        },
    ]
}

pub fn default_coin_project() -> CoinProject {
    CoinProject {
        name: "Makera Z1 Medallion 40mm".to_string(),
        sync_common_relief: true,
        sync_operations: true,
        min_thickness_warn: 0.2,
        blank: BlankSetup {
            diameter: 40.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.01,
            two_sided: true,
            flip_axis: "Y".to_string(),
            material_preset: "brass".to_string(),
            ..BlankSetup::default()
        },
        obverse: SideReliefSetup {
            enabled: true,
            source_type: "procedural".to_string(),
            relief_depth: 0.9,
            face_depth: 0.175,
            top_offset: 0.125,
            scale_pct: 100.0,
            add_coin_rim: true,
            rim_width: 1.3,
            rim_height_ratio: 1.0,
            smoothing_sigma: 0.1,
            ..SideReliefSetup::default()
        },
        reverse: SideReliefSetup {
            enabled: true,
            source_type: "procedural".to_string(),
            relief_depth: 0.9,
            face_depth: 0.175,
            top_offset: 0.125,
            scale_pct: 100.0,
            add_coin_rim: true,
            rim_width: 1.3,
            rim_height_ratio: 1.0,
            smoothing_sigma: 0.1,
            ..SideReliefSetup::default()
        },
        tools: default_makera_tools(),
        operations_obverse: default_operations("obv"),
        operations_reverse: default_operations("rev"),
        autolevel: AutoLevelConfig::default(),
        post: PostProcessorConfig::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_func_overlay_defaults_and_serde() {
        let def = SideReliefSetup::default();
        assert!(!def.func_overlay_enabled);
        assert_eq!(def.func_overlay_mode, "simple");
        assert_eq!(def.func_overlay_code, "fbm(x * freq, y * freq, 4)");
        assert_eq!(def.func_overlay_params.len(), 1);
        assert_eq!(def.func_overlay_params[0].name, "freq");
        assert!((def.func_overlay_params[0].value - 6.0).abs() < 1e-9);
        assert!((def.func_overlay_params[0].min - 1.0).abs() < 1e-9);
        assert!((def.func_overlay_params[0].max - 32.0).abs() < 1e-9);
        assert!((def.func_overlay_params[0].step - 0.5).abs() < 1e-9);
        assert_eq!(def.func_overlay_blend, "add");
        assert!((def.func_overlay_depth_mm - 0.15).abs() < 1e-9);
        assert_eq!(def.func_overlay_range_mode, "auto");
        assert!((def.func_overlay_range_min - 0.0).abs() < 1e-9);
        assert!((def.func_overlay_range_max - 1.0).abs() < 1e-9);
        assert_eq!(def.func_overlay_clamp_mode, "clamp");
        assert!(!def.func_overlay_field_only);
        assert!((def.func_overlay_field_threshold - 0.08).abs() < 1e-9);
        assert!((def.func_overlay_field_feather - 0.05).abs() < 1e-9);
        assert!((def.func_overlay_scale_pct - 100.0).abs() < 1e-9);
        assert!(!def.func_overlay_tile_input);
        assert!(!def.func_overlay_tile_mirror);
        assert_eq!(def.func_overlay_supersample, 1);

        // Deserializing empty JSON populates exact same serde defaults
        let from_empty: SideReliefSetup = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, def);

        // Round-trip with custom overlay values
        let mut custom = def.clone();
        custom.func_overlay_enabled = true;
        custom.func_overlay_blend = "multiply".to_string();
        custom.func_overlay_field_only = true;
        custom.func_overlay_depth_mm = 0.25;
        custom.func_overlay_clamp_mode = "autofit".to_string();
        let json = serde_json::to_string(&custom).unwrap();
        let roundtrip: SideReliefSetup = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, custom);
    }

    #[test]
    fn test_overlay_layer_defaults_multilayer_serde_and_legacy_migration() {
        // 1. OverlayLayer defaults & empty-JSON serde
        let def_layer = OverlayLayer::default();
        assert_eq!(def_layer.id, "");
        assert_eq!(def_layer.name, "Overlay 1");
        assert!(def_layer.enabled);
        assert_eq!(def_layer.source_type, "function");
        assert_eq!(def_layer.image_filename, None);
        assert!(!def_layer.image_invert);
        assert_eq!(def_layer.mode, "simple");
        assert_eq!(def_layer.code, "fbm(x * freq, y * freq, 4)");
        assert_eq!(def_layer.params.len(), 1);
        assert_eq!(def_layer.params[0].name, "freq");
        assert!((def_layer.params[0].value - 6.0).abs() < 1e-9);
        assert_eq!(def_layer.blend, "add");
        assert!((def_layer.depth_mm - 0.15).abs() < 1e-9);
        assert_eq!(def_layer.range_mode, "auto");
        assert!((def_layer.range_min - 0.0).abs() < 1e-9);
        assert!((def_layer.range_max - 1.0).abs() < 1e-9);
        assert_eq!(def_layer.clamp_mode, "clamp");
        assert_eq!(def_layer.mask_mode, "all");
        assert!((def_layer.field_threshold - 0.08).abs() < 1e-9);
        assert!((def_layer.field_feather - 0.05).abs() < 1e-9);
        assert!((def_layer.scale_pct - 100.0).abs() < 1e-9);
        assert!((def_layer.offset_x - 0.0).abs() < 1e-9);
        assert!((def_layer.offset_y - 0.0).abs() < 1e-9);
        assert!((def_layer.rotate_deg - 0.0).abs() < 1e-9);
        assert!(!def_layer.tile_input);
        assert!(!def_layer.tile_mirror);
        assert_eq!(def_layer.supersample, 1);

        let from_empty: OverlayLayer = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty, def_layer);

        // 2. Legacy func_overlay_enabled migration when func_overlays is empty
        let mut legacy = SideReliefSetup::default();
        assert!(!legacy.has_active_overlays());
        assert!(legacy.effective_overlay_layers().is_empty());

        legacy.func_overlay_enabled = true;
        legacy.func_overlay_source_type = "image".to_string();
        legacy.func_overlay_image_filename = Some("tex.png".to_string());
        legacy.func_overlay_image_invert = true;
        legacy.func_overlay_blend = "subtract".to_string();
        legacy.func_overlay_depth_mm = 0.22;
        legacy.func_overlay_field_only = true;
        legacy.func_overlay_offset_x = 2.5;
        legacy.func_overlay_offset_y = -1.25;
        legacy.func_overlay_rotate_deg = 45.0;
        assert!(legacy.has_active_overlays());
        let migrated = legacy.effective_overlay_layers();
        assert_eq!(migrated.len(), 1);
        assert_eq!(migrated[0].id, "legacy");
        assert!(migrated[0].enabled);
        assert_eq!(migrated[0].source_type, "image");
        assert_eq!(migrated[0].image_filename.as_deref(), Some("tex.png"));
        assert!(migrated[0].image_invert);
        assert_eq!(migrated[0].blend, "subtract");
        assert!((migrated[0].depth_mm - 0.22).abs() < 1e-9);
        assert_eq!(migrated[0].mask_mode, "field_only");
        assert!((migrated[0].offset_x - 2.5).abs() < 1e-9);
        assert!((migrated[0].offset_y + 1.25).abs() < 1e-9);
        assert!((migrated[0].rotate_deg - 45.0).abs() < 1e-9);

        // 3. Multi-layer stack overrides legacy & filters disabled layers
        let mut multi = legacy.clone();
        multi.func_overlays = vec![
            OverlayLayer {
                id: "bg".to_string(),
                name: "Field Texture".to_string(),
                enabled: true,
                mask_mode: "field_only".to_string(),
                depth_mm: 0.12,
                ..OverlayLayer::default()
            },
            OverlayLayer {
                id: "off".to_string(),
                name: "Disabled Layer".to_string(),
                enabled: false,
                ..OverlayLayer::default()
            },
            OverlayLayer {
                id: "fg".to_string(),
                name: "Model Grain".to_string(),
                enabled: true,
                mask_mode: "model_only".to_string(),
                blend: "multiply".to_string(),
                ..OverlayLayer::default()
            },
        ];
        assert!(multi.has_active_overlays());
        let active = multi.effective_overlay_layers();
        assert_eq!(active.len(), 2);
        assert_eq!(active[0].id, "bg");
        assert_eq!(active[0].mask_mode, "field_only");
        assert_eq!(active[1].id, "fg");
        assert_eq!(active[1].mask_mode, "model_only");

        // Multi-layer JSON round-trip
        let json = serde_json::to_string(&multi).unwrap();
        let rt: SideReliefSetup = serde_json::from_str(&json).unwrap();
        assert_eq!(rt, multi);

        // When func_overlays is non-empty but all layers are disabled, has_active_overlays is false
        // even if legacy func_overlay_enabled was true
        let mut all_off = multi.clone();
        for l in &mut all_off.func_overlays {
            l.enabled = false;
        }
        assert!(!all_off.has_active_overlays());
        assert!(all_off.effective_overlay_layers().is_empty());
    }
}
