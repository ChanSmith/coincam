use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use coincam_core::anisotropic::{
    build_region_mask as core_build_region_mask,
    compute_anisotropic_field as core_compute_anisotropic_field,
    compute_two_image_flip_field as core_compute_two_image_flip_field,
    generate_streamline_paths as core_generate_streamline_paths,
    generate_stripe_phasor_paths as core_generate_stripe_phasor_paths,
    relight_scalar_field as core_relight_scalar_field, AnisoFieldConfig,
};
use coincam_core::autolevel::{
    compute_inscribed_g32, compute_z_probe_xy, generate_circular_probe_gcode,
    generate_circular_probe_xy, parse_probe_log_text, ThinPlateSplineSurface,
};
use coincam_core::funcexpr::{self, CancelToken, FuncMode, GridSpec};
use coincam_core::gcode::{export_anisotropic_svg, export_side_gcode};
use coincam_core::geometry::{
    apply_rim_only_overlay_to_z, build_target_surface_z, compute_effective_grid_resolution,
    create_coin_grid, encode_grid_f32_b64, evaluate_anisotropic_overlay_layers,
    generate_procedural_coin_relief, mesh_to_normalized_relief, parse_mesh_bytes,
    sample_image_relief_transformed, summarize_mesh_bounds, AnisoOverlayLayerField, CoinGrid,
    Triangle3,
};
use coincam_core::kernels::{
    AsyncComputeAccelerator, BoxFuture, CpuAccelerator, ToolKernel, ToolProfileParams,
};
use coincam_core::models::{
    default_coin_project, default_makera_tools, AutoLevelConfig, BlankSetup, CoinProject,
    FinishSurfaceMode, OperationResult, OverlayLayer, ProbePointMeasurement, SideReliefSetup,
};
use coincam_core::toolpath::{
    generate_side_toolpaths_stream_async_with_extras, generate_side_toolpaths_stream_with_extras,
    SideToolpathExtras,
};
use coincam_gpu::func as gpu_func;
use coincam_gpu::GpuContext;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

/// Maximum heightfield grid side on WASM32 to keep single-threaded browser compute fast & responsive.
pub const WASM_MAX_GRID_SIDE: usize = 1001;
const DISPLAY_GRID_MAX_DIM: usize = 385;
const WEBGPU_MIN_CELLS: usize = 100_000;
const WEBGPU_MIN_KERNEL_LEN: usize = 16;
const WEBGPU_MIN_STAMP_SEGS: usize = 128;

struct CachedMeshAsset {
    filename: String,
    byte_len: usize,
    shared_two_sided: bool,
    tris: Vec<Triangle3>,
}

#[derive(Clone)]
struct CachedHeightmapAsset {
    filename: String,
    byte_len: usize,
    shared_two_sided: bool,
    width: usize,
    height: usize,
    data: Vec<f32>,
}

struct CachedFuncRaster {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

struct CachedOverlayImage {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

#[derive(Default)]
struct WasmSessionState {
    obverse_mesh: Option<CachedMeshAsset>,
    reverse_mesh: Option<CachedMeshAsset>,
    obverse_heightmap: Option<CachedHeightmapAsset>,
    reverse_heightmap: Option<CachedHeightmapAsset>,
    cached_results_obverse: Vec<OperationResult>,
    cached_results_reverse: Vec<OperationResult>,
    func_rasters: HashMap<String, CachedFuncRaster>,
    overlay_images: HashMap<String, CachedOverlayImage>,
    aniso_images: HashMap<String, CachedOverlayImage>,
    aniso_images_b: HashMap<String, CachedOverlayImage>,
}

thread_local! {
    static GPU_CTX: RefCell<Option<Rc<GpuContext>>> = const { RefCell::new(None) };
    static SESSION: RefCell<WasmSessionState> = RefCell::new(WasmSessionState::default());
}

/// Async WebGPU accelerator for browser-only WASM mode.
/// Dispatches heavy heightfield kernels to the initialized `GpuContext` and falls back
/// to `coincam_core` CPU (with WASM SIMD128) for tiny kernels or when WebGPU is absent.
struct WasmWebGpuAccelerator {
    gpu: Option<Rc<GpuContext>>,
}

impl WasmWebGpuAccelerator {
    fn from_thread_local() -> Self {
        let gpu = GPU_CTX.with(|cell| cell.borrow().clone());
        Self { gpu }
    }
}

impl AsyncComputeAccelerator for WasmWebGpuAccelerator {
    fn name(&self) -> &str {
        if self.gpu.is_some() {
            "webgpu"
        } else {
            "wasm-cpu"
        }
    }

    fn compute_surface_contact_z<'a>(
        &'a self,
        heightfield: &'a [f32],
        ny: usize,
        nx: usize,
        di: &'a [i32],
        dj: &'a [i32],
        dz: &'a [f32],
    ) -> BoxFuture<'a, Option<Vec<f32>>> {
        let gpu_opt = self.gpu.clone();
        Box::pin(async move {
            let gpu = gpu_opt?;
            if ny.saturating_mul(nx) < WEBGPU_MIN_CELLS || di.len() < WEBGPU_MIN_KERNEL_LEN {
                return None;
            }
            gpu.compute_surface_contact_z_async(heightfield, ny, nx, di, dj, dz)
                .await
                .ok()
        })
    }

    fn compute_tool_achievable_surface<'a>(
        &'a self,
        z_cl: &'a [f32],
        ny: usize,
        nx: usize,
        phys_kernel: &'a ToolKernel,
    ) -> BoxFuture<'a, Option<Vec<f32>>> {
        let gpu_opt = self.gpu.clone();
        Box::pin(async move {
            let gpu = gpu_opt?;
            if ny.saturating_mul(nx) < WEBGPU_MIN_CELLS
                || phys_kernel.di.len() < WEBGPU_MIN_KERNEL_LEN
            {
                return None;
            }
            gpu.compute_tool_achievable_surface_async(
                z_cl,
                ny,
                nx,
                &phys_kernel.di,
                &phys_kernel.dj,
                &phys_kernel.dz,
            )
            .await
            .ok()
        })
    }

    fn stamp_toolpath_into_stock<'a>(
        &'a self,
        stock_z: &'a mut [f32],
        ny: usize,
        nx: usize,
        segments: &'a [[f32; 6]],
        x0: f64,
        y0: f64,
        dx: f64,
        params: &'a ToolProfileParams,
    ) -> BoxFuture<'a, bool> {
        let gpu_opt = self.gpu.clone();
        let params_copy = *params;
        Box::pin(async move {
            let Some(gpu) = gpu_opt else {
                return false;
            };
            if ny.saturating_mul(nx) < WEBGPU_MIN_CELLS
                || segments.len() < WEBGPU_MIN_STAMP_SEGS
                || params_copy.radial_allowance.abs() > 1e-9
            {
                return false;
            }
            gpu.stamp_toolpath_into_stock_async(
                stock_z,
                ny,
                nx,
                segments,
                x0 as f32,
                y0 as f32,
                dx as f32,
                params_copy.tool_type_code,
                params_copy.r_shank as f32,
                params_copy.r_tip as f32,
                params_copy.half_ang_rad as f32,
            )
            .await
            .is_ok()
        })
    }
}

#[inline]
fn round_dp(val: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    let r = (val * f).round() / f;
    if r.abs() < 1e-12 {
        0.0
    } else {
        r
    }
}

fn default_obverse() -> String {
    "obverse".to_string()
}

fn js_err(msg: impl Into<String>) -> JsValue {
    JsValue::from_str(&msg.into())
}

#[derive(Serialize)]
struct GpuStatusResponse {
    gpu_available: bool,
    gpu_name: Option<String>,
    gpu_backend: Option<String>,
    device_type: Option<String>,
    compute_engine: &'static str,
    max_grid_side: usize,
}

#[derive(Serialize)]
struct SideAssetStatus {
    source_type: String,
    source_filename: Option<String>,
    shared_two_sided: bool,
    loaded: bool,
}

#[derive(Serialize)]
struct AssetStatusSummary {
    obverse: SideAssetStatus,
    reverse: SideAssetStatus,
}

fn build_asset_status(project: &CoinProject) -> AssetStatusSummary {
    SESSION.with(|cell| {
        let state = cell.borrow();
        let make_side = |setup: &SideReliefSetup,
                         mesh: &Option<CachedMeshAsset>,
                         hm: &Option<CachedHeightmapAsset>| {
            let loaded = if setup.source_type == "procedural" || setup.source_type == "function" {
                true
            } else if setup.source_type == "heightmap" {
                hm.is_some()
            } else {
                mesh.is_some() || hm.is_some()
            };
            SideAssetStatus {
                source_type: setup.source_type.clone(),
                source_filename: setup
                    .source_filename
                    .clone()
                    .or_else(|| mesh.as_ref().map(|m| m.filename.clone()))
                    .or_else(|| hm.as_ref().map(|h| h.filename.clone())),
                shared_two_sided: setup.shared_two_sided
                    || mesh.as_ref().map(|m| m.shared_two_sided).unwrap_or(false)
                    || hm.as_ref().map(|h| h.shared_two_sided).unwrap_or(false),
                loaded,
            }
        };
        AssetStatusSummary {
            obverse: make_side(&project.obverse, &state.obverse_mesh, &state.obverse_heightmap),
            reverse: make_side(&project.reverse, &state.reverse_mesh, &state.reverse_heightmap),
        }
    })
}

fn is_heightmap_ext(ext: &str) -> bool {
    matches!(ext, "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff")
}

/// Decode an 8-bit or 16-bit grayscale/color image into a normalized [0, 1] float32 buffer
/// with row 0 = bottom (-Y), matching Python `decode_image_to_float_array`.
fn decode_heightmap_bytes(bytes: &[u8]) -> Result<(usize, usize, Vec<f32>), String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("Failed to decode heightmap image: {e}"))?;
    let width = img.width() as usize;
    let height = img.height() as usize;
    if width == 0 || height == 0 {
        return Err("Heightmap image has zero dimensions".to_string());
    }

    let mut raw = vec![0.0_f32; width * height];
    match img {
        image::DynamicImage::ImageLuma16(buf) => {
            for y in 0..height {
                let dst_row = (height - 1 - y) * width;
                for x in 0..width {
                    raw[dst_row + x] = buf.get_pixel(x as u32, y as u32).0[0] as f32;
                }
            }
        }
        image::DynamicImage::ImageLumaA16(buf) => {
            for y in 0..height {
                let dst_row = (height - 1 - y) * width;
                for x in 0..width {
                    let p = buf.get_pixel(x as u32, y as u32).0;
                    let a = (p[1] as f32) / 65535.0;
                    raw[dst_row + x] = (p[0] as f32) * a;
                }
            }
        }
        image::DynamicImage::ImageRgba8(buf) => {
            for y in 0..height {
                let dst_row = (height - 1 - y) * width;
                for x in 0..width {
                    let p = buf.get_pixel(x as u32, y as u32).0;
                    let a = (p[3] as f32) / 255.0;
                    let lum = 0.299 * (p[0] as f32) + 0.587 * (p[1] as f32) + 0.114 * (p[2] as f32);
                    raw[dst_row + x] = lum * a;
                }
            }
        }
        image::DynamicImage::ImageRgba16(buf) => {
            for y in 0..height {
                let dst_row = (height - 1 - y) * width;
                for x in 0..width {
                    let p = buf.get_pixel(x as u32, y as u32).0;
                    let a = (p[3] as f32) / 65535.0;
                    let lum = 0.299 * (p[0] as f32) + 0.587 * (p[1] as f32) + 0.114 * (p[2] as f32);
                    raw[dst_row + x] = lum * a;
                }
            }
        }
        image::DynamicImage::ImageLumaA8(buf) => {
            for y in 0..height {
                let dst_row = (height - 1 - y) * width;
                for x in 0..width {
                    let p = buf.get_pixel(x as u32, y as u32).0;
                    let a = (p[1] as f32) / 255.0;
                    raw[dst_row + x] = (p[0] as f32) * a;
                }
            }
        }
        other => {
            let buf = other.to_luma8();
            for y in 0..height {
                let dst_row = (height - 1 - y) * width;
                for x in 0..width {
                    raw[dst_row + x] = buf.get_pixel(x as u32, y as u32).0[0] as f32;
                }
            }
        }
    }

    let mut amin = f32::INFINITY;
    let mut amax = f32::NEG_INFINITY;
    for &v in &raw {
        if v < amin {
            amin = v;
        }
        if v > amax {
            amax = v;
        }
    }
    if amax > amin {
        let inv = 1.0 / (amax - amin);
        for v in &mut raw {
            *v = ((*v - amin) * inv).clamp(0.0, 1.0);
        }
    } else {
        raw.fill(0.0);
    }

    Ok((width, height, raw))
}

fn parse_project_or_default(project_json: &str) -> Result<CoinProject, JsValue> {
    let trimmed = project_json.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return Ok(default_coin_project());
    }
    serde_json::from_str::<CoinProject>(trimmed)
        .map_err(|e| js_err(format!("Invalid project JSON: {e}")))
}

fn ensure_mesh_for_side(
    side: &str,
    asset_bytes: Option<&[u8]>,
    filename: Option<&str>,
    shared_two_sided: bool,
) -> Result<bool, JsValue> {
    let Some(bytes) = asset_bytes else {
        return Ok(false);
    };
    if bytes.is_empty() {
        return Ok(false);
    }
    let fname = filename.unwrap_or("model.stl");
    let ext = fname
        .rsplit('.')
        .next()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if is_heightmap_ext(&ext) {
        let already_cached = SESSION.with(|cell| {
            let state = cell.borrow();
            let slot = if side == "reverse" {
                &state.reverse_heightmap
            } else {
                &state.obverse_heightmap
            };
            slot.as_ref()
                .map(|h| h.filename == fname && h.byte_len == bytes.len())
                .unwrap_or(false)
        });
        if already_cached {
            return Ok(true);
        }
        let (width, height, data) = decode_heightmap_bytes(bytes)
            .map_err(|e| js_err(format!("Failed to decode heightmap '{fname}': {e}")))?;
        let cached = CachedHeightmapAsset {
            filename: fname.to_string(),
            byte_len: bytes.len(),
            shared_two_sided,
            width,
            height,
            data,
        };
        SESSION.with(|cell| {
            let mut state = cell.borrow_mut();
            if side == "reverse" {
                state.reverse_heightmap = Some(cached);
                state.reverse_mesh = None;
            } else {
                state.obverse_heightmap = Some(cached);
                state.obverse_mesh = None;
            }
        });
        return Ok(true);
    }

    if ext != "stl" && ext != "obj" {
        return Ok(false);
    }

    let already_cached = SESSION.with(|cell| {
        let state = cell.borrow();
        let slot = if side == "reverse" {
            &state.reverse_mesh
        } else {
            &state.obverse_mesh
        };
        slot.as_ref()
            .map(|m| m.filename == fname && m.byte_len == bytes.len())
            .unwrap_or(false)
    });
    if already_cached {
        return Ok(true);
    }

    let tris = parse_mesh_bytes(bytes, fname)
        .map_err(|e| js_err(format!("Failed to parse 3D mesh '{fname}': {e}")))?;
    let cached = CachedMeshAsset {
        filename: fname.to_string(),
        byte_len: bytes.len(),
        shared_two_sided,
        tris,
    };
    SESSION.with(|cell| {
        let mut state = cell.borrow_mut();
        if side == "reverse" {
            state.reverse_mesh = Some(cached);
            state.reverse_heightmap = None;
        } else {
            state.obverse_mesh = Some(cached);
            state.obverse_heightmap = None;
        }
    });
    Ok(true)
}

fn build_function_norm_relief(setup: &SideReliefSetup, side: &str, grid: &CoinGrid) -> Vec<f32> {
    let rim_inset = if setup.add_coin_rim {
        setup.rim_width
    } else {
        0.0
    };
    let inner_r = (grid.cut_radius() - rim_inset).max(1.0);
    let r_mm = inner_r * (setup.scale_pct / 100.0).max(1e-4);
    let ang = (-setup.rotate_deg).to_radians();
    let ca = ang.cos();
    let sa = ang.sin();
    let inv_rx = 1.0 / (r_mm * setup.aspect_ratio_x.max(1e-4));
    let inv_ry = 1.0 / r_mm;
    let ox = setup.offset_x;
    let oy = setup.offset_y;
    let affine = [
        ca * inv_rx,
        -sa * inv_rx,
        (-ca * ox + sa * oy) * inv_rx,
        sa * inv_ry,
        ca * inv_ry,
        (-sa * ox - ca * oy) * inv_ry,
    ];

    let spec = GridSpec {
        nx: grid.nx,
        ny: grid.ny,
        x0: grid.xs[0] as f64,
        y0: grid.ys[0] as f64,
        dx: grid.dx,
        dy: grid.dx,
        affine,
        r_mm,
        tile_input: setup.tile_input,
        tile_mirror: setup.tile_mirror,
        supersample: setup.func_supersample.max(1),
    };

    let param_names: Vec<String> = setup.func_params.iter().map(|p| p.name.clone()).collect();
    let param_values: Vec<f64> = setup.func_params.iter().map(|p| p.value).collect();
    let mode = FuncMode::parse(&setup.func_mode).unwrap_or(FuncMode::Simple);

    let raw: Vec<f32> = match mode {
        FuncMode::Simple => {
            let token = CancelToken::new(None);
            match funcexpr::eval_simple_grid(
                &setup.func_code,
                &param_names,
                &param_values,
                &spec,
                &token,
                None,
                0.0,
            ) {
                Ok(v) => v,
                Err(_) => return vec![0.0_f32; grid.ny * grid.nx],
            }
        }
        FuncMode::Wgsl | FuncMode::Glsl => {
            let key = funcexpr::raster_key(
                mode.as_str(),
                &setup.func_code,
                &param_names,
                &param_values,
            );
            let sampled = SESSION.with(|cell| {
                let state = cell.borrow();
                let raster = state
                    .func_rasters
                    .get(&key)
                    .or_else(|| state.func_rasters.get(side))?;
                Some(sample_func_raster(raster, &spec))
            });
            match sampled {
                Some(v) => v,
                None => return vec![0.0_f32; grid.ny * grid.nx],
            }
        }
    };

    let stats = funcexpr::grid_stats(&spec, &raw);
    let (rmin, rmax) = match setup.func_range_mode.as_str() {
        "unit" => (0.0, 1.0),
        "signed" => (-1.0, 1.0),
        "custom" => (setup.func_range_min, setup.func_range_max),
        "fit" => (stats.min.unwrap_or(0.0), stats.max.unwrap_or(1.0)),
        _ => {
            if let (Some(mn), Some(mx)) = (stats.min, stats.max) {
                if mn >= -1e-6 && mx <= 1.0 + 1e-6 {
                    (0.0, 1.0)
                } else if mn >= -1.0 - 1e-6 && mx <= 1.0 + 1e-6 {
                    (-1.0, 1.0)
                } else {
                    (mn, mx)
                }
            } else {
                (0.0, 1.0)
            }
        }
    };
    let span = rmax - rmin;
    let zf = (setup.z_floor_pct / 100.0).clamp(0.0, 0.99);
    let mut norm = vec![0.0_f32; raw.len()];
    for (dst, &v) in norm.iter_mut().zip(raw.iter()) {
        let mut t = if !v.is_finite() || span.abs() <= 1e-12 {
            0.0
        } else {
            ((v as f64 - rmin) / span).clamp(0.0, 1.0)
        };
        if zf > 0.0 {
            t = if t <= zf {
                0.0
            } else {
                ((t - zf) / (1.0 - zf)).clamp(0.0, 1.0)
            };
        }
        *dst = t as f32;
    }
    norm
}

fn sample_func_raster(raster: &CachedFuncRaster, spec: &GridSpec) -> Vec<f32> {
    let w = raster.width;
    let h = raster.height;
    let mut out = vec![f32::NAN; spec.nx * spec.ny];
    if w == 0 || h == 0 || raster.data.len() < w * h {
        return out;
    }
    let a = &spec.affine;
    let wf = w as f64;
    let hf = h as f64;
    for j in 0..spec.ny {
        let ym = spec.y0 + j as f64 * spec.dy;
        let row = &mut out[j * spec.nx..(j + 1) * spec.nx];
        for (i, dst) in row.iter_mut().enumerate() {
            let xm = spec.x0 + i as f64 * spec.dx;
            let mut x = a[0] * xm + a[1] * ym + a[2];
            let mut y = a[3] * xm + a[4] * ym + a[5];
            if spec.tile_input {
                x = funcexpr::tile_coord(x, spec.tile_mirror).0;
                y = funcexpr::tile_coord(y, spec.tile_mirror).0;
            } else if x < -1.0 || x > 1.0 || y < -1.0 || y > 1.0 {
                continue;
            }
            let u = ((x + 1.0) * 0.5 * wf - 0.5).clamp(0.0, wf - 1.0);
            let v = ((y + 1.0) * 0.5 * hf - 0.5).clamp(0.0, hf - 1.0);
            let x0 = u.floor() as usize;
            let y0 = v.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = (u - x0 as f64) as f32;
            let fy = (v - y0 as f64) as f32;
            let v00 = raster.data[y0 * w + x0];
            let v10 = raster.data[y0 * w + x1];
            let v01 = raster.data[y1 * w + x0];
            let v11 = raster.data[y1 * w + x1];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            *dst = top + (bot - top) * fy;
        }
    }
    out
}

fn sample_overlay_image(
    img: &CachedOverlayImage,
    grid: &CoinGrid,
    r_ov: f64,
    offset_x: f64,
    offset_y: f64,
    rotate_deg: f64,
    tile_input: bool,
    tile_mirror: bool,
    invert: bool,
) -> Vec<f32> {
    let w = img.width;
    let h = img.height;
    let mut out = vec![0.0_f32; grid.nx * grid.ny];
    if w == 0 || h == 0 || img.data.len() < w * h || r_ov <= 1e-5 {
        return out;
    }
    let wf = w as f64;
    let hf = h as f64;
    let diam = 2.0 * r_ov;
    let (span_w, span_h) = if wf >= hf {
        (diam, diam * (hf / wf))
    } else {
        (diam * (wf / hf), diam)
    };
    let inv_w = 1.0 / span_w.max(1e-6);
    let inv_h = 1.0 / span_h.max(1e-6);
    let max_u = (w - 1) as f64;
    let max_v = (h - 1) as f64;
    let ang = (-rotate_deg).to_radians();
    let ca = ang.cos();
    let sa = ang.sin();

    for j in 0..grid.ny {
        let ym = grid.ys[j] as f64;
        let dy = ym - offset_y;
        let row = &mut out[j * grid.nx..(j + 1) * grid.nx];
        for (i, dst) in row.iter_mut().enumerate() {
            let xm = grid.xs[i] as f64;
            let dx = xm - offset_x;
            let lx = dx * ca - dy * sa;
            let ly = dx * sa + dy * ca;
            let mut u_norm = lx * inv_w + 0.5;
            let mut v_norm = ly * inv_h + 0.5;
            if tile_input {
                if tile_mirror {
                    let iu = u_norm.floor() as i64;
                    let fu = u_norm - iu as f64;
                    u_norm = if (iu & 1) != 0 { 1.0 - fu } else { fu };
                    let iv = v_norm.floor() as i64;
                    let fv = v_norm - iv as f64;
                    v_norm = if (iv & 1) != 0 { 1.0 - fv } else { fv };
                } else {
                    u_norm -= u_norm.floor();
                    v_norm -= v_norm.floor();
                }
            } else if !(0.0..=1.0).contains(&u_norm) || !(0.0..=1.0).contains(&v_norm) {
                continue;
            }
            let uu = (u_norm * max_u).clamp(0.0, max_u);
            let vv = (v_norm * max_v).clamp(0.0, max_v);
            let x0 = uu.floor() as usize;
            let y0 = vv.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = (uu - x0 as f64) as f32;
            let fy = (vv - y0 as f64) as f32;
            let v00 = img.data[y0 * w + x0];
            let v10 = img.data[y0 * w + x1];
            let v01 = img.data[y1 * w + x0];
            let v11 = img.data[y1 * w + x1];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            let mut val = (top + (bot - top) * fy).clamp(0.0, 1.0);
            if invert {
                val = 1.0 - val;
            }
            *dst = val;
        }
    }
    out
}

fn eval_overlay_layer_values(
    layer: &OverlayLayer,
    setup: &SideReliefSetup,
    side: &str,
    grid: &CoinGrid,
    orig_base: &[f32],
    base_r: f64,
) -> Option<(Vec<f32>, bool)> {
    let r_ov = base_r * (layer.scale_pct / 100.0).max(1e-4);

    if layer.source_type == "image" || layer.source_type == "text" {
        let layer_key = if layer.id.is_empty() {
            side.to_string()
        } else {
            format!("{side}:{}", layer.id)
        };
        let sampled = SESSION.with(|cell| {
            let state = cell.borrow();
            let img = state
                .overlay_images
                .get(&layer_key)
                .or_else(|| state.overlay_images.get(side))?;
            Some(sample_overlay_image(
                img,
                grid,
                r_ov,
                layer.offset_x,
                layer.offset_y,
                layer.rotate_deg,
                layer.tile_input,
                layer.tile_mirror,
                layer.image_invert,
            ))
        });
        return sampled.map(|v| (v, false));
    }

    let inv_r = 1.0 / r_ov;
    let ang = (-layer.rotate_deg).to_radians();
    let ca = ang.cos();
    let sa = ang.sin();
    let ox = layer.offset_x;
    let oy = layer.offset_y;
    let affine = [
        ca * inv_r,
        -sa * inv_r,
        (-ca * ox + sa * oy) * inv_r,
        sa * inv_r,
        ca * inv_r,
        (-sa * ox - ca * oy) * inv_r,
    ];

    let spec = GridSpec {
        nx: grid.nx,
        ny: grid.ny,
        x0: grid.xs[0] as f64,
        y0: grid.ys[0] as f64,
        dx: grid.dx,
        dy: grid.dx,
        affine,
        r_mm: r_ov,
        tile_input: layer.tile_input,
        tile_mirror: layer.tile_mirror,
        supersample: layer.supersample.max(1),
    };

    let param_names: Vec<String> = layer.params.iter().map(|p| p.name.clone()).collect();
    let param_values: Vec<f64> = layer.params.iter().map(|p| p.value).collect();
    let mode = FuncMode::parse(&layer.mode).unwrap_or(FuncMode::Simple);

    let raw: Vec<f32> = match mode {
        FuncMode::Simple => {
            let token = CancelToken::new(None);
            funcexpr::eval_simple_grid(
                &layer.code,
                &param_names,
                &param_values,
                &spec,
                &token,
                Some(orig_base),
                setup.relief_depth as f32,
            )
            .ok()?
        }
        FuncMode::Wgsl | FuncMode::Glsl => {
            let key = funcexpr::raster_key(
                mode.as_str(),
                &layer.code,
                &param_names,
                &param_values,
            );
            let layer_fallback_key = format!("{side}_overlay_{}", layer.id);
            let fallback_key = format!("{side}_overlay");
            SESSION.with(|cell| {
                let state = cell.borrow();
                let raster = state
                    .func_rasters
                    .get(&key)
                    .or_else(|| state.func_rasters.get(&layer_fallback_key))
                    .or_else(|| state.func_rasters.get(&fallback_key))?;
                Some(sample_func_raster(raster, &spec))
            })?
        }
    };

    if raw.len() != orig_base.len() {
        return None;
    }

    let stats = funcexpr::grid_stats(&spec, &raw);
    let (rmin, rmax, signed) = match layer.range_mode.as_str() {
        "unit" => (0.0, 1.0, false),
        "signed" => (-1.0, 1.0, true),
        "custom" => (layer.range_min, layer.range_max, false),
        "fit" => (stats.min.unwrap_or(0.0), stats.max.unwrap_or(1.0), false),
        _ => {
            if let (Some(mn), Some(mx)) = (stats.min, stats.max) {
                if mn >= -1e-6 && mx <= 1.0 + 1e-6 {
                    (0.0, 1.0, false)
                } else if mn >= -1.0 - 1e-6 && mx <= 1.0 + 1e-6 {
                    (-1.0, 1.0, true)
                } else {
                    (mn, mx, false)
                }
            } else {
                (0.0, 1.0, false)
            }
        }
    };
    let span = rmax - rmin;
    let norm: Vec<f32> = raw
        .iter()
        .map(|&rv| {
            if !rv.is_finite() || span.abs() <= 1e-12 {
                0.0_f32
            } else {
                ((rv as f64 - rmin) / span).clamp(0.0, 1.0) as f32
            }
        })
        .collect();
    Some((norm, signed))
}

fn apply_function_overlay(
    base_norm: Vec<f32>,
    setup: &SideReliefSetup,
    side: &str,
    grid: &CoinGrid,
) -> Vec<f32> {
    let layers = setup.effective_overlay_layers();
    if layers.is_empty() {
        return base_norm;
    }

    let rim_inset = if setup.add_coin_rim {
        setup.rim_width
    } else {
        0.0
    };
    let inner_r = (grid.cut_radius() - rim_inset).max(1.0);
    let cut_r = grid.cut_radius().max(1.0);
    let invert_z = setup.invert_z;

    // Snapshot original base relief in post-invert orientation so masks (`field_only`/`model_only`)
    // and `base_z` see clean separation between background and model across all stacked layers.
    let orig_base: Vec<f32> = if invert_z {
        base_norm.iter().map(|&v| 1.0 - v).collect()
    } else {
        base_norm
    };
    let mut cur = orig_base.clone();

    for layer in &layers {
        // `rim_only` layers are composited AFTER the raised coin rim in build_target_surface_z_for_side;
        // `anisotropic` blend layers leave target_z flat and drive groove orientation instead.
        if layer.mask_mode == "rim_only" || layer.blend == "anisotropic" {
            continue;
        }
        let base_r = if layer.source_type == "text" {
            cut_r
        } else {
            inner_r
        };
        let Some((ov_vals, is_signed)) =
            eval_overlay_layer_values(layer, setup, side, grid, &orig_base, base_r)
        else {
            continue;
        };

        if ov_vals.len() != cur.len() {
            continue;
        }

        let w = (layer.depth_mm / setup.relief_depth.max(1e-6)) as f32;
        let mask_mode = layer.mask_mode.as_str();
        let thresh = layer.field_threshold as f32;
        let feather = layer.field_feather as f32;
        let blend = layer.blend.as_str();

        for idx in 0..cur.len() {
            if !grid.cut_mask[idx] {
                continue;
            }
            let base_ref = orig_base[idx];
            let ov = ov_vals[idx];
            let mask = match mask_mode {
                "field_only" => {
                    if feather <= 1e-6 {
                        if base_ref <= thresh {
                            1.0_f32
                        } else {
                            0.0_f32
                        }
                    } else {
                        let t = ((base_ref - thresh) / feather).clamp(0.0, 1.0);
                        let smooth = t * t * (3.0 - 2.0 * t);
                        1.0 - smooth
                    }
                }
                "model_only" => {
                    if feather <= 1e-6 {
                        if base_ref >= thresh {
                            1.0_f32
                        } else {
                            0.0_f32
                        }
                    } else {
                        let t = ((base_ref - thresh) / feather).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    }
                }
                _ => 1.0_f32,
            };

            let c = cur[idx];
            cur[idx] = match blend {
                "subtract" => c - mask * ov * w,
                "max" => c.max(mask * ov * w),
                "multiply" => {
                    let factor = 1.0 + mask * (ov - 1.0) * w.clamp(0.0, 1.0);
                    c * factor
                }
                _ => {
                    let delta = if is_signed {
                        (2.0 * ov - 1.0) * w
                    } else {
                        ov * w
                    };
                    c + mask * delta
                }
            };
        }

        if layer.clamp_mode == "autofit" {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for idx in 0..cur.len() {
                if grid.cut_mask[idx] {
                    let v = cur[idx];
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
            }
            let out_span = mx - mn;
            if mn.is_finite() && mx.is_finite() && out_span > 1e-6 {
                for idx in 0..cur.len() {
                    if grid.cut_mask[idx] {
                        cur[idx] = ((cur[idx] - mn) / out_span).clamp(0.0, 1.0);
                    }
                }
            } else {
                for idx in 0..cur.len() {
                    if grid.cut_mask[idx] {
                        cur[idx] = cur[idx].clamp(0.0, 1.0);
                    }
                }
            }
        } else {
            for idx in 0..cur.len() {
                if grid.cut_mask[idx] {
                    cur[idx] = cur[idx].clamp(0.0, 1.0);
                }
            }
        }
    }

    if invert_z {
        for v in &mut cur {
            *v = 1.0 - *v;
        }
    }

    cur
}

fn build_norm_relief_for_side(project: &CoinProject, side: &str, grid: &CoinGrid) -> Vec<f32> {
    let setup = if side == "reverse" {
        &project.reverse
    } else {
        &project.obverse
    };
    let base_norm = if setup.source_type == "function" {
        build_function_norm_relief(setup, side, grid)
    } else if setup.source_type == "heightmap" {
        let maybe_relief = SESSION.with(|cell| {
            let state = cell.borrow();
            let hm = if side == "reverse" {
                &state.reverse_heightmap
            } else {
                &state.obverse_heightmap
            };
            hm.as_ref()
                .map(|h| sample_image_relief_transformed(&h.data, h.height, h.width, grid, setup))
        });
        if let Some(norm) = maybe_relief {
            norm
        } else {
            generate_procedural_coin_relief(grid, side, &project.blank.flip_axis, Some(setup))
        }
    } else if setup.source_type == "mesh" {
        let maybe_relief = SESSION.with(|cell| {
            let state = cell.borrow();
            let mesh = if side == "reverse" {
                &state.reverse_mesh
            } else {
                &state.obverse_mesh
            };
            mesh.as_ref().map(|m| {
                mesh_to_normalized_relief(
                    &m.tris,
                    grid,
                    setup,
                    side,
                    &project.blank.flip_axis,
                    setup.shared_two_sided || m.shared_two_sided,
                )
            })
        });
        if let Some(norm) = maybe_relief {
            norm
        } else {
            generate_procedural_coin_relief(grid, side, &project.blank.flip_axis, Some(setup))
        }
    } else {
        generate_procedural_coin_relief(grid, side, &project.blank.flip_axis, Some(setup))
    };

    if setup.has_active_overlays() {
        apply_function_overlay(base_norm, setup, side, grid)
    } else {
        base_norm
    }
}

fn build_target_surface_z_for_side(
    norm_relief: &[f32],
    setup: &SideReliefSetup,
    side: &str,
    grid: &CoinGrid,
) -> Vec<f32> {
    let mut target_z = build_target_surface_z(norm_relief, grid, setup);
    if !setup.add_coin_rim || setup.rim_width <= 0.0 {
        return target_z;
    }
    let layers = setup.effective_overlay_layers();
    if layers.iter().any(|l| l.mask_mode == "rim_only" && l.blend != "anisotropic") {
        let cut_r = grid.cut_radius().max(1.0);
        for layer in &layers {
            if layer.mask_mode != "rim_only" || layer.blend == "anisotropic" {
                continue;
            }
            let Some((ov_vals, is_signed)) =
                eval_overlay_layer_values(layer, setup, side, grid, norm_relief, cut_r)
            else {
                continue;
            };
            apply_rim_only_overlay_to_z(
                &mut target_z,
                &ov_vals,
                grid,
                setup,
                &layer.blend,
                layer.depth_mm,
                is_signed,
            );
        }
    }
    target_z
}

fn evaluate_anisotropic_overlay_layers_for_side(
    base_norm: &[f32],
    setup: &SideReliefSetup,
    side: &str,
    grid: &CoinGrid,
    region_filter: Option<&str>,
    clearance_mm: f64,
) -> Vec<AnisoOverlayLayerField> {
    if !setup.has_active_anisotropic_overlays() {
        return Vec::new();
    }
    evaluate_anisotropic_overlay_layers(
        base_norm,
        grid,
        setup,
        region_filter,
        clearance_mm,
        |layer, base_r| {
            eval_overlay_layer_values(layer, setup, side, grid, base_norm, base_r)
                .map(|(vals, _is_signed)| vals)
        },
    )
}

fn build_aniso_overlay_layers_by_op_for_side(
    project: &CoinProject,
    side_key: &str,
    base_norm: &[f32],
    grid: &CoinGrid,
) -> Vec<(String, Vec<AnisoOverlayLayerField>)> {
    let side_setup = if side_key == "reverse" {
        &project.reverse
    } else {
        &project.obverse
    };
    if !side_setup.has_active_anisotropic_overlays() {
        return Vec::new();
    }
    let ops = if side_key == "reverse" {
        &project.operations_reverse
    } else {
        &project.operations_obverse
    };
    let mut out = Vec::new();
    for op in ops {
        if !op.enabled
            || op.strategy != coincam_core::models::StrategyType::AnisotropicEngrave
            || op.aniso_source != "side_input"
        {
            continue;
        }
        let layers = evaluate_anisotropic_overlay_layers_for_side(
            base_norm,
            side_setup,
            side_key,
            grid,
            Some(op.aniso_region_mask.as_str()),
            op.aniso_clearance_mm.max(0.0),
        );
        if !layers.is_empty() {
            out.push((op.id.clone(), layers));
        }
    }
    out
}

fn sample_aniso_image_b_for_side(
    side_key: &str,
    setup: &SideReliefSetup,
    grid: &CoinGrid,
) -> Option<Vec<f32>> {
    let rim_inset = if setup.add_coin_rim {
        setup.rim_width
    } else {
        0.0
    };
    let inner_r = (grid.cut_radius() - rim_inset).max(1.0);
    let r_b = inner_r * (setup.aniso_image_b_scale_pct / 100.0).max(1e-4);
    SESSION.with(|cell| {
        let st = cell.borrow();
        let img = st.aniso_images_b.get(side_key)?;
        Some(sample_overlay_image(
            img,
            grid,
            r_b,
            setup.aniso_image_b_offset_x,
            setup.aniso_image_b_offset_y,
            setup.aniso_image_b_rotate_deg,
            false,
            false,
            setup.aniso_image_b_invert,
        ))
    })
}

// ============================================================================
// WebGPU Initialization & Status
// ============================================================================

fn has_webgpu_global() -> bool {
    let global = js_sys::global();
    let Ok(nav) = js_sys::Reflect::get(&global, &JsValue::from_str("navigator")) else {
        return false;
    };
    if nav.is_null() || nav.is_undefined() {
        return false;
    }
    let Ok(gpu) = js_sys::Reflect::get(&nav, &JsValue::from_str("gpu")) else {
        return false;
    };
    !gpu.is_null() && !gpu.is_undefined()
}

/// Initialize WebGPU context asynchronously once and cache it in thread-local storage.
/// Never panics if WebGPU is unavailable; returns JSON status object.
#[wasm_bindgen]
pub async fn init_gpu() -> String {
    let existing = GPU_CTX.with(|cell| {
        cell.borrow().as_ref().map(|ctx| {
            let info = ctx.adapter_info();
            GpuStatusResponse {
                gpu_available: true,
                gpu_name: Some(info.name.clone()),
                gpu_backend: Some(info.backend.clone()),
                device_type: Some(info.device_type.clone()),
                compute_engine: "webgpu",
                max_grid_side: WASM_MAX_GRID_SIDE,
            }
        })
    });
    if let Some(status) = existing {
        return serde_json::to_string(&status).unwrap_or_else(|_| {
            "{\"gpu_available\":true,\"compute_engine\":\"webgpu\"}".to_string()
        });
    }

    if !has_webgpu_global() {
        let status = GpuStatusResponse {
            gpu_available: false,
            gpu_name: None,
            gpu_backend: None,
            device_type: None,
            compute_engine: "wasm-cpu",
            max_grid_side: WASM_MAX_GRID_SIDE,
        };
        return serde_json::to_string(&status).unwrap_or_else(|_| {
            "{\"gpu_available\":false,\"compute_engine\":\"wasm-cpu\"}".to_string()
        });
    }

    match GpuContext::new_async().await {
        Ok(ctx) => {
            let info = ctx.adapter_info().clone();
            GPU_CTX.with(|cell| {
                *cell.borrow_mut() = Some(Rc::new(ctx));
            });
            let status = GpuStatusResponse {
                gpu_available: true,
                gpu_name: Some(info.name),
                gpu_backend: Some(info.backend),
                device_type: Some(info.device_type),
                compute_engine: "webgpu",
                max_grid_side: WASM_MAX_GRID_SIDE,
            };
            serde_json::to_string(&status).unwrap_or_else(|_| {
                "{\"gpu_available\":true,\"compute_engine\":\"webgpu\"}".to_string()
            })
        }
        Err(_) => {
            let status = GpuStatusResponse {
                gpu_available: false,
                gpu_name: None,
                gpu_backend: None,
                device_type: None,
                compute_engine: "wasm-cpu",
                max_grid_side: WASM_MAX_GRID_SIDE,
            };
            serde_json::to_string(&status).unwrap_or_else(|_| {
                "{\"gpu_available\":false,\"compute_engine\":\"wasm-cpu\"}".to_string()
            })
        }
    }
}

/// Return current compute engine string ("webgpu" if initialized, else "wasm-cpu").
#[wasm_bindgen]
pub fn compute_engine() -> String {
    GPU_CTX.with(|cell| {
        if cell.borrow().is_some() {
            "webgpu".to_string()
        } else {
            "wasm-cpu".to_string()
        }
    })
}

/// Optional WebGPU Gaussian blur helper exposed for async WebGPU compute verification.
#[wasm_bindgen]
pub async fn gpu_gaussian_blur_f32(
    data: Vec<f32>,
    ny: usize,
    nx: usize,
    sigma: f32,
) -> Result<Vec<f32>, JsValue> {
    let ctx_opt = GPU_CTX.with(|cell| cell.borrow().clone());
    if let Some(ctx) = ctx_opt {
        ctx.gaussian_blur_2d_async(&data, ny, nx, sigma)
            .await
            .map_err(|e| js_err(format!("WebGPU gaussian blur failed: {e}")))
    } else {
        Ok(coincam_core::geometry::gaussian_filter_2d(
            &data,
            ny,
            nx,
            sigma as f64,
        ))
    }
}

// ============================================================================
// Defaults & Asset Hydration
// ============================================================================

#[wasm_bindgen]
pub fn default_project_json() -> String {
    serde_json::to_string(&default_coin_project()).unwrap_or_else(|_| "{}".to_string())
}

#[wasm_bindgen]
pub fn default_tools_json() -> String {
    serde_json::to_string(&default_makera_tools()).unwrap_or_else(|_| "[]".to_string())
}

#[wasm_bindgen]
pub fn set_relief_asset(
    side: &str,
    filename: &str,
    asset_bytes: Vec<u8>,
) -> Result<String, JsValue> {
    let loaded = ensure_mesh_for_side(side, Some(&asset_bytes), Some(filename), false)?;
    Ok(serde_json::json!({
        "ok": true,
        "side": side,
        "filename": filename,
        "loaded": loaded,
    })
    .to_string())
}

#[wasm_bindgen]
pub fn clear_relief_asset(side: &str) {
    SESSION.with(|cell| {
        let mut state = cell.borrow_mut();
        if side == "reverse" {
            state.reverse_mesh = None;
            state.reverse_heightmap = None;
            state.cached_results_reverse.clear();
        } else if side == "obverse" {
            state.obverse_mesh = None;
            state.obverse_heightmap = None;
            state.cached_results_obverse.clear();
        } else {
            state.obverse_mesh = None;
            state.reverse_mesh = None;
            state.obverse_heightmap = None;
            state.reverse_heightmap = None;
            state.cached_results_obverse.clear();
            state.cached_results_reverse.clear();
        }
    });
}

// ============================================================================
// Relief Preview, Upload & Procedural Reset
// ============================================================================

#[wasm_bindgen]
pub fn preview_relief_json(
    project_json: &str,
    side: &str,
    asset_bytes: Option<Vec<u8>>,
    filename: Option<String>,
) -> Result<String, JsValue> {
    let project = parse_project_or_default(project_json)?;
    let side_key = if side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };
    let side_setup = if side_key == "reverse" {
        &project.reverse
    } else {
        &project.obverse
    };

    if let Some(ref bytes) = asset_bytes {
        let fname = filename
            .as_deref()
            .or(side_setup.source_filename.as_deref())
            .unwrap_or("model.stl");
        let _ = ensure_mesh_for_side(side_key, Some(bytes), Some(fname), side_setup.shared_two_sided)?;
    }

    let preview_res = project.blank.grid_resolution.max(0.08);
    let effective_cam_res = compute_effective_grid_resolution(
        project.blank.diameter,
        project.blank.grid_resolution,
        WASM_MAX_GRID_SIDE,
    );
    let mut preview_blank = project.blank.clone();
    preview_blank.grid_resolution = preview_res;
    let grid = create_coin_grid(&preview_blank, WASM_MAX_GRID_SIDE);

    let norm = build_norm_relief_for_side(&project, side_key, &grid);
    let target_z = build_target_surface_z_for_side(&norm, side_setup, side_key, &grid);
    let (z_b64, w, h) = encode_grid_f32_b64(&target_z, grid.ny, grid.nx, DISPLAY_GRID_MAX_DIM);

    let mut cut_count = 0usize;
    let mut active_count = 0usize;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for idx in 0..norm.len() {
        if grid.cut_mask[idx] {
            cut_count += 1;
            if norm[idx] > 0.02 {
                active_count += 1;
            }
            let zv = target_z[idx];
            if zv < z_min {
                z_min = zv;
            }
            if zv > z_max {
                z_max = zv;
            }
        }
    }
    if cut_count == 0 {
        z_min = 0.0;
        z_max = 0.0;
    }
    let active_coverage_pct = if cut_count > 0 {
        round_dp(100.0 * (active_count as f64) / (cut_count as f64), 1)
    } else {
        0.0
    };

    let resp = serde_json::json!({
        "side": side_key,
        "grid_width": w,
        "grid_height": h,
        "x_min": grid.xs[0] as f64,
        "x_max": grid.xs[grid.nx - 1] as f64,
        "y_min": grid.ys[0] as f64,
        "y_max": grid.ys[grid.ny - 1] as f64,
        "blank_diameter": project.blank.diameter,
        "blank_thickness": project.blank.thickness,
        "cut_radius": grid.cut_radius(),
        "cam_grid_resolution": project.blank.grid_resolution,
        "effective_cam_grid_resolution": round_dp(effective_cam_res, 6),
        "preview_grid_resolution": round_dp(preview_res, 4),
        "face_depth": side_setup.face_depth,
        "z_rim_top": round_dp(-side_setup.face_depth, 4),
        "z_relief_top": round_dp(-(side_setup.face_depth + side_setup.top_offset), 4),
        "z_bottom": round_dp(-(side_setup.face_depth + side_setup.top_offset + side_setup.relief_depth), 4),
        "target_z_b64": z_b64,
        "z_min": round_dp(z_min as f64, 4),
        "z_max": round_dp(z_max as f64, 4),
        "active_coverage_pct": active_coverage_pct,
        "asset_status": build_asset_status(&project),
    });

    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

#[wasm_bindgen]
pub fn upload_relief_json(
    project_json: &str,
    side: &str,
    asset_bytes: Vec<u8>,
    filename: &str,
    preserve_settings: bool,
) -> Result<String, JsValue> {
    let mut project = parse_project_or_default(project_json)?;
    let ext = filename
        .rsplit('.')
        .next()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if is_heightmap_ext(&ext) {
        let (width, height, data) = decode_heightmap_bytes(&asset_bytes)
            .map_err(|e| js_err(format!("Failed to decode heightmap image: {e}")))?;
        let is_both = side == "both";
        let targets: Vec<&str> = if is_both {
            vec!["obverse", "reverse"]
        } else if side == "reverse" {
            vec!["reverse"]
        } else {
            vec!["obverse"]
        };

        for &s in &targets {
            let setup = if s == "reverse" {
                &mut project.reverse
            } else {
                &mut project.obverse
            };
            let shared_flag = if is_both {
                true
            } else if preserve_settings {
                setup.shared_two_sided
            } else {
                false
            };
            setup.source_type = "heightmap".to_string();
            setup.source_filename = Some(filename.to_string());
            setup.mesh_info = None;
            setup.shared_two_sided = shared_flag;
            if !preserve_settings {
                setup.offset_x = 0.0;
                setup.offset_y = 0.0;
                setup.scale_pct = 100.0;
                setup.aspect_ratio_x = 1.0;
                setup.rotate_deg = 0.0;
                setup.z_floor_pct = 0.0;
            }

            let cached = CachedHeightmapAsset {
                filename: filename.to_string(),
                byte_len: asset_bytes.len(),
                shared_two_sided: shared_flag,
                width,
                height,
                data: data.clone(),
            };
            SESSION.with(|cell| {
                let mut state = cell.borrow_mut();
                if s == "reverse" {
                    state.reverse_heightmap = Some(cached);
                    state.reverse_mesh = None;
                    state.cached_results_reverse.clear();
                } else {
                    state.obverse_heightmap = Some(cached);
                    state.obverse_mesh = None;
                    state.cached_results_obverse.clear();
                }
            });
        }

        let resp = serde_json::json!({
            "ok": true,
            "kind": "heightmap",
            "filename": filename,
            "width": width,
            "height": height,
            "sides": targets,
            "project": project,
            "asset_status": build_asset_status(&project),
        });
        return serde_json::to_string(&resp)
            .map_err(|e| js_err(format!("Serialization error: {e}")));
    }

    if ext != "stl" && ext != "obj" {
        return Err(js_err(
            "Unsupported file type in Web-Only WASM mode. Upload a .stl/.obj 3D mesh or a .png/.jpg/.webp/.bmp/.tif heightmap image.",
        ));
    }

    let tris = parse_mesh_bytes(&asset_bytes, filename)
        .map_err(|e| js_err(format!("Failed to parse 3D mesh: {e}")))?;
    let bounds_str = summarize_mesh_bounds(&tris);
    let tri_count = tris.len();
    let is_both = side == "both";
    let targets: Vec<&str> = if is_both {
        vec!["obverse", "reverse"]
    } else if side == "reverse" {
        vec!["reverse"]
    } else {
        vec!["obverse"]
    };

    for &s in &targets {
        let setup = if s == "reverse" {
            &mut project.reverse
        } else {
            &mut project.obverse
        };
        let shared_flag = if is_both {
            true
        } else if preserve_settings {
            setup.shared_two_sided
        } else {
            false
        };
        setup.source_type = "mesh".to_string();
        setup.source_filename = Some(filename.to_string());
        setup.mesh_info = Some(bounds_str.clone());
        setup.shared_two_sided = shared_flag;
        if !preserve_settings {
            setup.offset_x = 0.0;
            setup.offset_y = 0.0;
            setup.scale_pct = 88.0;
            setup.aspect_ratio_x = 1.0;
            setup.rotate_deg = 0.0;
            setup.mesh_up_axis = "auto".to_string();
            setup.mesh_tilt_x_deg = 0.0;
            setup.mesh_tilt_y_deg = 0.0;
            setup.z_floor_pct = if is_both { 50.0 } else { 0.0 };
        }

        let cached = CachedMeshAsset {
            filename: filename.to_string(),
            byte_len: asset_bytes.len(),
            shared_two_sided: shared_flag,
            tris: tris.clone(),
        };
        SESSION.with(|cell| {
            let mut state = cell.borrow_mut();
            if s == "reverse" {
                state.reverse_mesh = Some(cached);
                state.reverse_heightmap = None;
                state.cached_results_reverse.clear();
            } else {
                state.obverse_mesh = Some(cached);
                state.obverse_heightmap = None;
                state.cached_results_obverse.clear();
            }
        });
    }

    let resp = serde_json::json!({
        "ok": true,
        "kind": "mesh",
        "filename": filename,
        "mesh_info": bounds_str,
        "triangles": tri_count,
        "sides": targets,
        "project": project,
        "asset_status": build_asset_status(&project),
    });

    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

#[wasm_bindgen]
pub fn reset_procedural_json(project_json: &str, side: &str) -> Result<String, JsValue> {
    let mut project = parse_project_or_default(project_json)?;
    let targets: Vec<&str> = if side == "both" {
        vec!["obverse", "reverse"]
    } else if side == "reverse" {
        vec!["reverse"]
    } else {
        vec!["obverse"]
    };

    for &s in &targets {
        let setup = if s == "reverse" {
            &mut project.reverse
        } else {
            &mut project.obverse
        };
        setup.source_type = "procedural".to_string();
        setup.source_filename = None;
        setup.mesh_info = None;
        setup.shared_two_sided = false;
        setup.offset_x = 0.0;
        setup.offset_y = 0.0;
        setup.scale_pct = 100.0;
        setup.aspect_ratio_x = 1.0;
        setup.rotate_deg = 0.0;

        SESSION.with(|cell| {
            let mut state = cell.borrow_mut();
            if s == "reverse" {
                state.reverse_mesh = None;
                state.reverse_heightmap = None;
                state.cached_results_reverse.clear();
            } else {
                state.obverse_mesh = None;
                state.obverse_heightmap = None;
                state.cached_results_obverse.clear();
            }
        });
    }

    let resp = serde_json::json!({
        "ok": true,
        "project": project,
        "asset_status": build_asset_status(&project),
    });
    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

// ============================================================================
// Toolpath Generation (Streaming) & G-Code Export
// ============================================================================

#[derive(Deserialize)]
struct GenerateToolpathsRequest {
    project: CoinProject,
    #[serde(default = "default_obverse")]
    side: String,
    #[serde(default)]
    #[allow(dead_code)]
    force_regenerate: bool,
    #[serde(default)]
    up_to_op_id: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    force_target_op: bool,
}

#[wasm_bindgen]
pub async fn generate_toolpaths_stream(
    req_json: &str,
    obverse_bytes: Option<Vec<u8>>,
    obverse_name: Option<String>,
    reverse_bytes: Option<Vec<u8>>,
    reverse_name: Option<String>,
    on_event: js_sys::Function,
) -> Result<(), JsValue> {
    let req: GenerateToolpathsRequest = serde_json::from_str(req_json)
        .map_err(|e| js_err(format!("Invalid generate-toolpaths request JSON: {e}")))?;

    let side_key = if req.side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };

    if let Some(ref bytes) = obverse_bytes {
        let fname = obverse_name
            .as_deref()
            .or(req.project.obverse.source_filename.as_deref())
            .unwrap_or("obverse.stl");
        let _ = ensure_mesh_for_side(
            "obverse",
            Some(bytes),
            Some(fname),
            req.project.obverse.shared_two_sided,
        )?;
    }
    if let Some(ref bytes) = reverse_bytes {
        let fname = reverse_name
            .as_deref()
            .or(req.project.reverse.source_filename.as_deref())
            .unwrap_or("reverse.stl");
        let _ = ensure_mesh_for_side(
            "reverse",
            Some(bytes),
            Some(fname),
            req.project.reverse.shared_two_sided,
        )?;
    }

    // Honor up_to_op_id by disabling enabled operations after the target op
    let mut run_project = req.project.clone();
    // Web mode uses the fast, reliable Uniform heightmap core path
    run_project.blank.finish_surface_mode = FinishSurfaceMode::Uniform;
    if let Some(ref target_id) = req.up_to_op_id {
        let ops = if side_key == "reverse" {
            &mut run_project.operations_reverse
        } else {
            &mut run_project.operations_obverse
        };
        let mut found = false;
        for op in ops.iter_mut() {
            if !op.enabled {
                continue;
            }
            if found {
                op.enabled = false;
            } else if op.id == *target_id {
                found = true;
            }
        }
        if !found {
            return Err(js_err(format!(
                "Enabled operation '{target_id}' not found on {side_key}."
            )));
        }
    }

    let grid = create_coin_grid(&run_project.blank, WASM_MAX_GRID_SIDE);
    let side_setup = if side_key == "reverse" {
        &run_project.reverse
    } else {
        &run_project.obverse
    };
    let norm_relief = build_norm_relief_for_side(&run_project, side_key, &grid);
    let target_z = build_target_surface_z_for_side(&norm_relief, side_setup, side_key, &grid);
    let aniso_b_opt = sample_aniso_image_b_for_side(side_key, side_setup, &grid);
    let aniso_ov_layers_by_op =
        build_aniso_overlay_layers_by_op_for_side(&run_project, side_key, &norm_relief, &grid);
    let extras = SideToolpathExtras {
        target_z_override: Some(&target_z),
        aniso_image_b: aniso_b_opt.as_deref(),
        aniso_overlay_by_op: None,
        aniso_overlay_layers_by_op: if aniso_ov_layers_by_op.is_empty() {
            None
        } else {
            Some(aniso_ov_layers_by_op.as_slice())
        },
    };

    let accel = WasmWebGpuAccelerator::from_thread_local();
    let mut callback_err: Option<JsValue> = None;

    let results = generate_side_toolpaths_stream_async_with_extras(
        &run_project,
        side_key,
        &norm_relief,
        extras,
        Some(&accel),
        WASM_MAX_GRID_SIDE,
        |evt| {
            if callback_err.is_some() {
                return;
            }
            if let Ok(evt_json) = serde_json::to_string(&evt) {
                if let Err(err) = on_event.call1(&JsValue::NULL, &JsValue::from_str(&evt_json)) {
                    callback_err = Some(err);
                }
            }
        },
    )
    .await
    .map_err(js_err)?;

    if let Some(err) = callback_err {
        return Err(err);
    }

    SESSION.with(|cell| {
        let mut state = cell.borrow_mut();
        if side_key == "reverse" {
            state.cached_results_reverse = results;
        } else {
            state.cached_results_obverse = results;
        }
    });

    Ok(())
}

#[derive(Deserialize)]
struct ExportGcodeRequest {
    project: CoinProject,
    #[serde(default = "default_obverse")]
    side: String,
    #[serde(default)]
    thumbnail_png_b64: Option<String>,
    #[serde(default)]
    selected_op_ids: Option<Vec<String>>,
    #[serde(default)]
    only_cached: bool,
    #[serde(default)]
    zero_at_post_facing_rim: bool,
    #[serde(default)]
    z_offset_mm: f64,
    #[serde(default)]
    skip_tool_change: bool,
}

#[wasm_bindgen]
pub fn export_gcode_json(req_json: &str) -> Result<String, JsValue> {
    let req: ExportGcodeRequest = serde_json::from_str(req_json)
        .map_err(|e| js_err(format!("Invalid export-gcode request JSON: {e}")))?;

    let side_key = if req.side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };

    let mut op_results: Vec<OperationResult> = SESSION.with(|cell| {
        let state = cell.borrow();
        if side_key == "reverse" {
            state.cached_results_reverse.clone()
        } else {
            state.cached_results_obverse.clone()
        }
    });

    if op_results.is_empty() {
        if req.only_cached {
            return Err(js_err(
                "No computed toolpaths in cache for this side. Generate toolpaths first.",
            ));
        }
        // Compute on the fly if not cached yet (fast core Uniform heightmap path)
        let mut run_project = req.project.clone();
        run_project.blank.finish_surface_mode = FinishSurfaceMode::Uniform;
        let grid = create_coin_grid(&run_project.blank, WASM_MAX_GRID_SIDE);
        let side_setup = if side_key == "reverse" {
            &run_project.reverse
        } else {
            &run_project.obverse
        };
        let norm_relief = build_norm_relief_for_side(&run_project, side_key, &grid);
        let target_z = build_target_surface_z_for_side(&norm_relief, side_setup, side_key, &grid);
        let aniso_b_opt = sample_aniso_image_b_for_side(side_key, side_setup, &grid);
        let aniso_ov_layers_by_op =
            build_aniso_overlay_layers_by_op_for_side(&run_project, side_key, &norm_relief, &grid);
        let extras = SideToolpathExtras {
            target_z_override: Some(&target_z),
            aniso_image_b: aniso_b_opt.as_deref(),
            aniso_overlay_by_op: None,
            aniso_overlay_layers_by_op: if aniso_ov_layers_by_op.is_empty() {
                None
            } else {
                Some(aniso_ov_layers_by_op.as_slice())
            },
        };
        let accel = CpuAccelerator;
        op_results = generate_side_toolpaths_stream_with_extras(
            &run_project,
            side_key,
            &norm_relief,
            extras,
            Some(&accel),
            WASM_MAX_GRID_SIDE,
            |_| {},
        )
        .map_err(js_err)?;
        SESSION.with(|cell| {
            let mut state = cell.borrow_mut();
            if side_key == "reverse" {
                state.cached_results_reverse = op_results.clone();
            } else {
                state.cached_results_obverse = op_results.clone();
            }
        });
    }

    if op_results.is_empty() {
        return Err(js_err("No enabled operations with toolpaths to export."));
    }

    let files = export_side_gcode(
        &req.project,
        side_key,
        &op_results,
        req.thumbnail_png_b64.as_deref(),
        req.selected_op_ids.as_deref(),
        req.zero_at_post_facing_rim,
        req.z_offset_mm,
        req.skip_tool_change,
    );

    if files.is_empty() {
        return Err(js_err("No selected operations with toolpaths to export."));
    }

    let has_thumb = req.project.post.include_thumbnail;
    let side_setup = if side_key == "reverse" {
        &req.project.reverse
    } else {
        &req.project.obverse
    };
    let rim_z_shift = if req.zero_at_post_facing_rim && side_setup.face_depth > 0.0 {
        side_setup.face_depth
    } else {
        0.0
    };
    let z_shift_mm = rim_z_shift + req.z_offset_mm;
    let auto_level_summary = files
        .first()
        .map(|f| f.auto_level_summary.clone())
        .unwrap_or_default();

    let file_objs: Vec<serde_json::Value> = files
        .into_iter()
        .map(|f| {
            let preview: String = f.content.lines().take(80).collect::<Vec<_>>().join("\n");
            serde_json::json!({
                "filename": f.filename,
                "line_count": f.line_count,
                "preview": preview,
                "content": f.content,
                "has_thumbnail": has_thumb,
            })
        })
        .collect();

    let resp = serde_json::json!({
        "side": side_key,
        "file_count": file_objs.len(),
        "auto_level_summary": auto_level_summary,
        "zero_at_post_facing_rim": req.zero_at_post_facing_rim,
        "z_offset_mm": req.z_offset_mm,
        "z_shift_mm": z_shift_mm,
        "files": file_objs,
    });

    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

fn default_true_svg() -> bool {
    true
}

#[derive(Deserialize)]
struct ExportAnisotropicSvgRequest {
    project: CoinProject,
    #[serde(default = "default_obverse")]
    side: String,
    #[serde(default)]
    op_id: Option<String>,
    #[serde(default = "default_true_svg")]
    include_outline: bool,
}

#[wasm_bindgen]
pub fn export_anisotropic_svg_json(req_json: &str) -> Result<String, JsValue> {
    let req: ExportAnisotropicSvgRequest = serde_json::from_str(req_json)
        .map_err(|e| js_err(format!("Invalid export-anisotropic-svg request JSON: {e}")))?;

    let side_key = if req.side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };

    let op_results: Vec<OperationResult> = SESSION.with(|cell| {
        let state = cell.borrow();
        if side_key == "reverse" {
            state.cached_results_reverse.clone()
        } else {
            state.cached_results_obverse.clone()
        }
    });

    if op_results.is_empty() {
        return Err(js_err("Generate toolpaths first before exporting SVG."));
    }

    let exported = export_anisotropic_svg(
        &req.project,
        side_key,
        &op_results,
        req.op_id.as_deref(),
        req.include_outline,
    )
    .map_err(js_err)?;

    serde_json::to_string(&exported).map_err(|e| js_err(format!("Serialization error: {e}")))
}

// ============================================================================
// Auto-Leveling Endpoints
// ============================================================================

#[derive(Deserialize)]
struct AutoLevelPreviewRequest {
    blank: BlankSetup,
    autolevel: AutoLevelConfig,
    #[serde(default = "default_obverse")]
    side: String,
    #[serde(default)]
    side_setup: Option<SideReliefSetup>,
}

#[wasm_bindgen]
pub fn preview_autolevel_json(req_json: &str) -> Result<String, JsValue> {
    let req: AutoLevelPreviewRequest = serde_json::from_str(req_json)
        .map_err(|e| js_err(format!("Invalid autolevel preview request JSON: {e}")))?;

    let side_key = if req.side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };
    let diam = req.blank.diameter;
    let al = &req.autolevel;
    let (px, py) = compute_z_probe_xy(&req.blank, req.side_setup.as_ref(), al);
    let preview_str = format!(
        "G0 X{px:.3} Y{py:.3} → G38.2 F{:.0}/{:.0} → G10 L20 P1 Z{:.3}",
        al.z_probe_fast_feed, al.z_probe_slow_feed, al.z_probe_offset
    );

    let g32 = compute_inscribed_g32(diam, al);
    let circ_pts = generate_circular_probe_xy(diam, al);
    let meas = if side_key == "reverse" {
        &al.measurements_reverse
    } else {
        &al.measurements_obverse
    };
    let valid_meas: Vec<ProbePointMeasurement> =
        meas.iter().filter(|m| m.z.is_some()).cloned().collect();

    let mut warp_b64 = String::new();
    let mut warp_w = 0usize;
    let mut warp_h = 0usize;
    let mut z_span = 0.0_f64;

    if valid_meas.len() >= 3 {
        let tps = ThinPlateSplineSurface::new(&valid_meas, 1e-6);
        let mut warp_blank = req.blank.clone();
        warp_blank.grid_resolution = req.blank.grid_resolution.max(0.20);
        let grid = create_coin_grid(&warp_blank, WASM_MAX_GRID_SIDE);
        let mut wz = vec![0.0_f32; grid.ny * grid.nx];
        for i in 0..grid.ny {
            let y = grid.ys[i] as f64;
            let row_off = i * grid.nx;
            for j in 0..grid.nx {
                let idx = row_off + j;
                if grid.blank_mask[idx] {
                    wz[idx] = tps.evaluate_point(grid.xs[j] as f64, y) as f32;
                }
            }
        }
        let (b64, w, h) = encode_grid_f32_b64(&wz, grid.ny, grid.nx, 161);
        warp_b64 = b64;
        warp_w = w;
        warp_h = h;

        let mut zmin = f64::INFINITY;
        let mut zmax = f64::NEG_INFINITY;
        for m in &valid_meas {
            if let Some(zv) = m.z {
                if zv < zmin {
                    zmin = zv;
                }
                if zv > zmax {
                    zmax = zv;
                }
            }
        }
        if zmin.is_finite() && zmax.is_finite() {
            z_span = round_dp(zmax - zmin, 5);
        }
    }

    let resp = serde_json::json!({
        "mode": al.mode,
        "z_probe": {
            "enabled": al.z_probe_enabled,
            "location": al.z_probe_location,
            "x": px,
            "y": py,
            "offset": round_dp(al.z_probe_offset, 4),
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
            "safe_radius": round_dp(0.5 * diam - al.edge_margin, 4),
            "points_xy": circ_pts,
            "measured_count": valid_meas.len(),
            "measurements": valid_meas,
            "z_span_mm": z_span,
            "warp_grid_b64": warp_b64,
            "warp_grid_w": warp_w,
            "warp_grid_h": warp_h,
        },
    });

    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

#[wasm_bindgen]
pub fn probe_gcode_json(req_json: &str) -> Result<String, JsValue> {
    let req: AutoLevelPreviewRequest = serde_json::from_str(req_json)
        .map_err(|e| js_err(format!("Invalid probe-gcode request JSON: {e}")))?;
    let side_key = if req.side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };
    let gcode = generate_circular_probe_gcode(req.blank.diameter, &req.autolevel, side_key);
    let fname = format!(
        "probe_circular_{}mm_{}.nc",
        req.blank.diameter.round() as i64,
        side_key
    );
    let resp = serde_json::json!({
        "filename": fname,
        "gcode": gcode,
    });
    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

#[derive(Deserialize)]
struct ParseProbeLogRequest {
    blank_diameter: f64,
    autolevel: AutoLevelConfig,
    #[serde(default = "default_obverse")]
    #[allow(dead_code)]
    side: String,
    log_text: String,
}

#[wasm_bindgen]
pub fn parse_probe_log_json(req_json: &str) -> Result<String, JsValue> {
    let req: ParseProbeLogRequest = serde_json::from_str(req_json)
        .map_err(|e| js_err(format!("Invalid parse-probe-log request JSON: {e}")))?;
    let expected = generate_circular_probe_xy(req.blank_diameter, &req.autolevel);
    let parsed = parse_probe_log_text(&req.log_text, Some(&expected)).map_err(js_err)?;

    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    for m in &parsed {
        if let Some(zv) = m.z {
            if zv < zmin {
                zmin = zv;
            }
            if zv > zmax {
                zmax = zv;
            }
        }
    }
    let span = if zmin.is_finite() && zmax.is_finite() {
        round_dp(zmax - zmin, 5)
    } else {
        0.0
    };

    let resp = serde_json::json!({
        "ok": true,
        "count": parsed.len(),
        "z_span_mm": span,
        "measurements": parsed,
    });
    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

// ============================================================================
// Function-Based Heightmaps (WASM + WebGPU)
// ============================================================================

fn parse_param_names_json(param_names_json: &str) -> Result<Vec<String>, JsValue> {
    let trimmed = param_names_json.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_str::<Vec<String>>(trimmed)
        .map_err(|e| js_err(format!("invalid param_names JSON: {e}")))
}

fn json_to_js<T: Serialize>(val: &T) -> Result<JsValue, JsValue> {
    let s = serde_json::to_string(val).map_err(|e| js_err(format!("JSON serialize error: {e}")))?;
    js_sys::JSON::parse(&s)
}

#[wasm_bindgen]
pub fn func_gpu_available() -> bool {
    GPU_CTX.with(|cell| cell.borrow().is_some())
}

#[wasm_bindgen]
pub fn func_cancel() {
    funcexpr::cancel_all();
}

#[wasm_bindgen]
pub fn func_prelude_names(mode: &str) -> Result<JsValue, JsValue> {
    let m = FuncMode::parse(mode).map_err(js_err)?;
    let items = funcexpr::prelude_names(m);
    json_to_js(&items)
}

#[wasm_bindgen]
pub fn func_check(mode: &str, code: &str, param_names_json: &str) -> Result<JsValue, JsValue> {
    let m = FuncMode::parse(mode).map_err(js_err)?;
    let pnames = parse_param_names_json(param_names_json)?;
    match gpu_func::check(m, code, &pnames) {
        Ok(warnings) => json_to_js(&serde_json::json!({
            "ok": true,
            "errors": [],
            "warnings": warnings,
        })),
        Err(errs) => json_to_js(&serde_json::json!({
            "ok": false,
            "errors": errs,
            "warnings": [],
        })),
    }
}

#[wasm_bindgen]
pub fn func_convert(
    code: &str,
    from_mode: &str,
    to_mode: &str,
    param_names_json: &str,
) -> Result<JsValue, JsValue> {
    let fm = FuncMode::parse(from_mode).map_err(js_err)?;
    let tm = FuncMode::parse(to_mode).map_err(js_err)?;
    let pnames = parse_param_names_json(param_names_json)?;
    let r = gpu_func::convert(code, fm, tm, &pnames);
    json_to_js(&serde_json::json!({
        "ok": r.ok,
        "code": r.code,
        "warnings": r.warnings,
        "error": r.error,
    }))
}

#[wasm_bindgen]
pub fn func_raster_key(
    mode: &str,
    code: &str,
    param_names_json: &str,
    param_values: Vec<f32>,
) -> Result<String, JsValue> {
    let m = FuncMode::parse(mode).map_err(js_err)?;
    let pnames = parse_param_names_json(param_names_json)?;
    let pvals: Vec<f64> = param_values.into_iter().map(|v| v as f64).collect();
    Ok(funcexpr::raster_key(m.as_str(), code, &pnames, &pvals))
}

#[wasm_bindgen]
pub fn set_func_raster(key: &str, width: usize, height: usize, data: Vec<f32>) {
    SESSION.with(|cell| {
        cell.borrow_mut().func_rasters.insert(
            key.to_string(),
            CachedFuncRaster {
                width,
                height,
                data,
            },
        );
    });
}

#[wasm_bindgen]
pub fn clear_func_raster() {
    SESSION.with(|cell| {
        cell.borrow_mut().func_rasters.clear();
    });
}

#[wasm_bindgen]
pub fn set_overlay_image_for_layer(
    side: &str,
    layer_id: &str,
    width: usize,
    height: usize,
    data: js_sys::Float32Array,
) -> Result<(), JsValue> {
    if width == 0 || height == 0 {
        return Err(js_err("overlay image width and height must be > 0"));
    }
    let vec = data.to_vec();
    if vec.len() < width * height {
        return Err(js_err(format!(
            "overlay image data length ({}) < width*height ({})",
            vec.len(),
            width * height
        )));
    }
    let side_key = if side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };
    let key = if layer_id.is_empty() {
        side_key.to_string()
    } else {
        format!("{side_key}:{layer_id}")
    };
    let cached = CachedOverlayImage {
        width,
        height,
        data: vec,
    };
    SESSION.with(|cell| {
        cell.borrow_mut().overlay_images.insert(key, cached);
    });
    Ok(())
}

#[wasm_bindgen]
pub fn clear_overlay_image_for_layer(side: &str, layer_id: &str) {
    let side_key = if side == "reverse" {
        "reverse"
    } else {
        "obverse"
    };
    let key = if layer_id.is_empty() {
        side_key.to_string()
    } else {
        format!("{side_key}:{layer_id}")
    };
    SESSION.with(|cell| {
        cell.borrow_mut().overlay_images.remove(&key);
    });
}

#[wasm_bindgen]
pub fn set_overlay_image(
    side: &str,
    width: usize,
    height: usize,
    data: js_sys::Float32Array,
) -> Result<(), JsValue> {
    set_overlay_image_for_layer(side, "", width, height, data)
}

#[wasm_bindgen]
pub fn clear_overlay_image(side: &str) {
    SESSION.with(|cell| {
        let mut state = cell.borrow_mut();
        match side {
            "reverse" | "obverse" => {
                let prefix = format!("{side}:");
                state
                    .overlay_images
                    .retain(|k, _| k != side && !k.starts_with(&prefix));
            }
            _ => {
                state.overlay_images.clear();
            }
        }
    });
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub async fn func_eval_grid(
    mode: &str,
    code: &str,
    param_names_json: &str,
    param_values: Vec<f32>,
    nx: usize,
    ny: usize,
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    affine: Vec<f64>,
    r_mm: f64,
    tile_input: bool,
    tile_mirror: bool,
    supersample: u32,
    base_z: Option<js_sys::Float32Array>,
    relief_depth_mm: Option<f32>,
) -> Result<JsValue, JsValue> {
    let m = FuncMode::parse(mode).map_err(js_err)?;
    let pnames = parse_param_names_json(param_names_json)?;
    if affine.len() != 6 {
        return Err(js_err(format!(
            "affine must have 6 floats [a,b,c,d,e,f], got {}",
            affine.len()
        )));
    }
    let spec = GridSpec {
        nx,
        ny,
        x0,
        y0,
        dx,
        dy,
        affine: [
            affine[0], affine[1], affine[2], affine[3], affine[4], affine[5],
        ],
        r_mm,
        tile_input,
        tile_mirror,
        supersample,
    };
    spec.validate().map_err(js_err)?;
    let pvals: Vec<f64> = param_values.into_iter().map(|v| v as f64).collect();
    let base_z_vec: Option<Vec<f32>> = match base_z {
        Some(arr) => {
            let v = arr.to_vec();
            if v.len() != nx * ny {
                return Err(js_err(format!(
                    "base_z length ({}) must match nx*ny ({})",
                    v.len(),
                    nx * ny
                )));
            }
            Some(v)
        }
        None => None,
    };
    let base_z_slice = base_z_vec.as_deref();
    let depth_mm = relief_depth_mm.unwrap_or(0.0);

    let t0 = js_sys::Date::now();
    let (data, backend): (Vec<f32>, &'static str) = match m {
        FuncMode::Simple => {
            let token = CancelToken::new(None);
            let d = funcexpr::eval_simple_grid(
                code,
                &pnames,
                &pvals,
                &spec,
                &token,
                base_z_slice,
                depth_mm,
            )
            .map_err(|e| js_err(e.to_string()))?;
            (d, "cpu")
        }
        FuncMode::Wgsl | FuncMode::Glsl => {
            let gpu = GPU_CTX
                .with(|cell| cell.borrow().clone())
                .ok_or_else(|| {
                    js_err("WebGPU is not initialized or unavailable for WGSL/GLSL evaluation")
                })?;
            let (d, _info) = gpu
                .func_eval_grid_async(
                    m,
                    code,
                    &pnames,
                    &pvals,
                    &spec,
                    None,
                    base_z_slice,
                    depth_mm,
                )
                .await
                .map_err(|e| js_err(e.to_string()))?;
            (d, "gpu")
        }
    };
    let elapsed_ms = js_sys::Date::now() - t0;
    let st = funcexpr::grid_stats(&spec, &data);

    let obj = js_sys::Object::new();
    let f32_arr = js_sys::Float32Array::from(data.as_slice());
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("data"), &f32_arr);
    let set_opt = |k: &str, v: Option<f64>| {
        let jv = match v {
            Some(x) => JsValue::from_f64(x),
            None => JsValue::NULL,
        };
        let _ = js_sys::Reflect::set(&obj, &JsValue::from_str(k), &jv);
    };
    set_opt("min", st.min);
    set_opt("max", st.max);
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("nan_count"),
        &JsValue::from_f64(st.nan_count as f64),
    );
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("count"),
        &JsValue::from_f64(st.count as f64),
    );
    set_opt("min_all", st.min_all);
    set_opt("max_all", st.max_all);
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("nan_count_all"),
        &JsValue::from_f64(st.nan_count_all as f64),
    );
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("backend"),
        &JsValue::from_str(backend),
    );
    let _ = js_sys::Reflect::set(
        &obj,
        &JsValue::from_str("elapsed_ms"),
        &JsValue::from_f64(elapsed_ms),
    );
    Ok(obj.into())
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn parametric_eval_curves(
    expr_a: &str,
    expr_b: &str,
    expr_z: &str,
    param_names_json: &str,
    param_values: Vec<f64>,
    t_min: f64,
    t_max: f64,
    curve_count: u32,
    coord_mode: &str,
    units: &str,
    r_mm: f64,
    chord_tol_mm: f64,
    max_points: usize,
) -> Result<JsValue, JsValue> {
    let pnames = parse_param_names_json(param_names_json)?;
    match funcexpr::eval_parametric_curves(
        expr_a,
        expr_b,
        expr_z,
        &pnames,
        &param_values,
        t_min,
        t_max,
        curve_count,
        coord_mode,
        units,
        r_mm,
        chord_tol_mm,
        max_points,
    ) {
        Ok(res) => json_to_js(&serde_json::json!({
            "ok": true,
            "curves": res.curves,
            "point_count": res.point_count,
            "truncated": res.truncated,
            "errors": [],
        })),
        Err(errs) => json_to_js(&serde_json::json!({
            "ok": false,
            "curves": [],
            "point_count": 0,
            "truncated": false,
            "errors": errs,
        })),
    }
}

// ============================================================================
// Anisotropic Appearance Fabrication (WASM)
// ============================================================================

#[wasm_bindgen]
pub fn set_aniso_image(
    side: &str,
    op_id: &str,
    width: usize,
    height: usize,
    data: js_sys::Float32Array,
) -> Result<(), JsValue> {
    if width == 0 || height == 0 {
        return Err(js_err("aniso image width and height must be > 0"));
    }
    let vec = data.to_vec();
    if vec.len() < width * height {
        return Err(js_err("aniso image data length < width*height"));
    }
    let side_key = if side == "reverse" { "reverse" } else { "obverse" };
    let key = format!("{side_key}:{op_id}");
    SESSION.with(|cell| {
        cell.borrow_mut().aniso_images.insert(
            key,
            CachedOverlayImage {
                width,
                height,
                data: vec,
            },
        );
    });
    Ok(())
}

#[wasm_bindgen]
pub fn set_aniso_image_b(
    side: &str,
    width: usize,
    height: usize,
    data: js_sys::Float32Array,
) -> Result<(), JsValue> {
    if width == 0 || height == 0 {
        return Err(js_err("aniso image B width and height must be > 0"));
    }
    let vec = data.to_vec();
    if vec.len() < width * height {
        return Err(js_err("aniso image B data length < width*height"));
    }
    let side_key = if side == "reverse" { "reverse" } else { "obverse" };
    SESSION.with(|cell| {
        cell.borrow_mut().aniso_images_b.insert(
            side_key.to_string(),
            CachedOverlayImage {
                width,
                height,
                data: vec,
            },
        );
    });
    Ok(())
}

#[wasm_bindgen]
pub fn clear_aniso_image_b(side: &str) {
    SESSION.with(|cell| {
        let mut st = cell.borrow_mut();
        match side {
            "reverse" | "obverse" => {
                st.aniso_images_b.remove(side);
            }
            _ => {
                st.aniso_images_b.clear();
            }
        }
    });
}

#[wasm_bindgen]
pub fn compute_anisotropic_field_json(
    project_json: &str,
    side: &str,
    op_id: Option<String>,
    asset_bytes: Option<Vec<u8>>,
    filename: Option<String>,
) -> Result<String, JsValue> {
    use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
    use coincam_core::anisotropic::RelightParams;
    use coincam_core::models::StrategyType;

    let project = parse_project_or_default(project_json)?;
    let side_key = if side == "reverse" { "reverse" } else { "obverse" };
    let side_setup = if side_key == "reverse" {
        &project.reverse
    } else {
        &project.obverse
    };
    let ops = if side_key == "reverse" {
        &project.operations_reverse
    } else {
        &project.operations_obverse
    };

    if let Some(ref bytes) = asset_bytes {
        let _ = ensure_mesh_for_side(
            side_key,
            Some(bytes.as_slice()),
            filename.as_deref(),
            side_setup.shared_two_sided,
        );
    }

    let requested_op = op_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .and_then(|id| ops.iter().find(|o| o.id == id));

    let min_dx_for_256 = (project.blank.diameter + 2.0) / 250.0;
    let preview_res = project.blank.grid_resolution.max(min_dx_for_256).max(0.08);
    let mut preview_blank = project.blank.clone();
    preview_blank.grid_resolution = preview_res;
    let grid = create_coin_grid(&preview_blank, 257);
    let norm = build_norm_relief_for_side(&project, side_key, &grid);

    let w = grid.nx;
    let h = grid.ny;
    let n = w * h;
    let has_rim = side_setup.add_coin_rim && side_setup.rim_width > 0.0;
    let r_outer = grid.cut_radius();
    let r_inner_raw = (r_outer - side_setup.rim_width).max(0.0);
    let is_flat_aniso = side_setup.surface_mode == "anisotropic";
    let has_aniso_overlays = side_setup.has_active_anisotropic_overlays();
    let img_b_cached: Option<Vec<f32>> = {
        let needs_flip = side_setup.aniso_mapping_mode == "two_image_flip"
            || ops.iter().any(|o| {
                o.enabled
                    && o.strategy == StrategyType::AnisotropicEngrave
                    && o.aniso_mapping_mode.as_deref() == Some("two_image_flip")
            });
        if needs_flip {
            sample_aniso_image_b_for_side(side_key, side_setup, &grid)
        } else {
            None
        }
    };

    let eval_single_layer = |target_op: Option<&coincam_core::models::OperationParams>,
                             norm_ref: &[f32],
                             aniso_ov_layer: Option<&AnisoOverlayLayerField>,
                             use_ov_mask_directly: bool|
     -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        let is_rim_only = target_op.is_some_and(|o| o.aniso_region_mask == "rim_only");
        let clearance = target_op
            .map(|o| o.aniso_clearance_mm.max(0.0))
            .unwrap_or(0.0);
        let r_rim_lo = r_inner_raw + clearance;
        let r_rim_hi = r_outer - clearance;

        let r_inner = if has_rim {
            let rim_clear = target_op
                .filter(|o| o.aniso_region_mask == "all")
                .map(|o| o.aniso_clearance_mm.max(0.0))
                .unwrap_or(0.0);
            (r_outer - side_setup.rim_width - rim_clear).max(0.0)
        } else {
            r_outer
        };
        let cut_mask_u8: Vec<u8> = (0..n)
            .map(|idx| {
                if !grid.cut_mask[idx] {
                    return 0;
                }
                let r = grid.radius_map[idx] as f64;
                if is_rim_only {
                    if has_rim && r_rim_lo < r_rim_hi && r >= r_rim_lo && r <= r_rim_hi {
                        1
                    } else {
                        0
                    }
                } else if !has_rim || r < r_inner {
                    1
                } else {
                    0
                }
            })
            .collect();

        let source = target_op
            .map(|o| o.aniso_source.as_str())
            .unwrap_or("side_input");

        let mut region_mask_u8 = if let Some(ov_layer) = aniso_ov_layer {
            let ov_mask = &ov_layer.mask;
            if use_ov_mask_directly || target_op.is_none() {
                ov_mask.clone()
            } else if let Some(op) = target_op {
                let mut rm = core_build_region_mask(
                    &cut_mask_u8,
                    norm_ref,
                    w,
                    h,
                    grid.dx,
                    &op.aniso_region_mask,
                    op.aniso_field_threshold as f32,
                    op.aniso_clearance_mm as f32,
                );
                for i in 0..n {
                    if ov_mask[i] == 0 {
                        rm[i] = 0;
                    }
                }
                rm
            } else {
                ov_mask.clone()
            }
        } else if let Some(op) = target_op {
            core_build_region_mask(
                &cut_mask_u8,
                norm_ref,
                w,
                h,
                grid.dx,
                &op.aniso_region_mask,
                op.aniso_field_threshold as f32,
                op.aniso_clearance_mm as f32,
            )
        } else {
            cut_mask_u8
        };

        let eff_mapping_mode = target_op
            .and_then(|o| o.aniso_mapping_mode.as_deref())
            .unwrap_or(side_setup.aniso_mapping_mode.as_str());
        let eff_light_az = target_op
            .and_then(|o| o.aniso_light_azimuth_deg)
            .unwrap_or(side_setup.aniso_light_azimuth_deg);

        let has_aniso_ov = aniso_ov_layer.is_some();
        let scalar_input: Vec<f32> = if let Some(ov_layer) = aniso_ov_layer {
            ov_layer.scalar.clone()
        } else if source == "image" {
            if let Some(op) = target_op {
                let key = format!("{side_key}:{}", op.id);
                let r_cut = grid.cut_radius();
                let sampled = SESSION.with(|cell| {
                    let st = cell.borrow();
                    st.aniso_images.get(&key).map(|img| {
                        sample_overlay_image(img, &grid, r_cut, 0.0, 0.0, 0.0, false, false, false)
                    })
                });
                sampled.unwrap_or_else(|| norm_ref.to_vec())
            } else {
                norm_ref.to_vec()
            }
        } else {
            norm_ref.to_vec()
        };

        if let Some(op) = target_op {
            if op.aniso_skip_dark_bg && source != "preset" {
                let dark_thresh = op.aniso_dark_threshold as f32;
                for i in 0..n {
                    if region_mask_u8[i] != 0
                        && !(scalar_input[i].is_finite() && scalar_input[i] > dark_thresh)
                    {
                        region_mask_u8[i] = 0;
                    }
                }
            }
        }

        let cfg = AnisoFieldConfig {
            source: source.to_string(),
            preset: target_op
                .map(|o| o.aniso_preset.clone())
                .unwrap_or_else(|| "sunburst".to_string()),
            preset_freq: target_op.map(|o| o.aniso_preset_freq).unwrap_or(6.0),
            mapping_mode: eff_mapping_mode.to_string(),
            light_azimuth_deg: eff_light_az,
            angle_min_deg: side_setup.aniso_angle_min_deg,
            angle_max_deg: side_setup.aniso_angle_max_deg,
            contour_perpendicular: side_setup.aniso_contour_perpendicular,
            relight_enabled: !has_aniso_ov
                && side_setup.aniso_relight_enabled
                && source != "image"
                && (side_setup.source_type == "mesh" || !is_flat_aniso),
            relight: RelightParams {
                azimuth_deg: side_setup.aniso_relight_azimuth_deg,
                elevation_deg: side_setup.aniso_relight_elevation_deg,
                ambient: side_setup.aniso_relight_ambient,
                diffuse: side_setup.aniso_relight_diffuse,
                specular: side_setup.aniso_relight_specular,
                shininess: side_setup.aniso_relight_shininess,
                contrast: side_setup.aniso_relight_contrast,
            },
            radius_mm: Some(grid.cut_radius()),
            island_random_enabled: aniso_ov_layer
                .map(|l| l.island_random_enabled)
                .unwrap_or(side_setup.aniso_island_random_enabled),
            island_mode: aniso_ov_layer
                .map(|l| l.island_mode.clone())
                .unwrap_or_else(|| side_setup.aniso_island_mode.clone()),
            island_threshold: aniso_ov_layer
                .map(|l| l.island_threshold)
                .unwrap_or(side_setup.aniso_island_threshold as f32),
            island_seed: aniso_ov_layer
                .map(|l| l.island_seed)
                .unwrap_or(side_setup.aniso_island_seed),
            ..AnisoFieldConfig::default()
        };

        let relief_depth = if is_flat_aniso && side_setup.source_type != "mesh" {
            0.0
        } else {
            side_setup.relief_depth
        };

        if eff_mapping_mode == "two_image_flip" && source != "preset" {
            let img_a: Vec<f32> = if cfg.relight_enabled && relief_depth > 1e-6 {
                core_relight_scalar_field(&scalar_input, w, h, grid.dx, relief_depth, &cfg.relight)
            } else {
                scalar_input
                    .iter()
                    .take(n)
                    .map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
                    .collect()
            };
            let img_b: Vec<f32> = img_b_cached
                .clone()
                .unwrap_or_else(|| vec![0.0_f32; n]);
            core_compute_two_image_flip_field(
                &img_a,
                &img_b,
                w,
                h,
                grid.dx,
                &region_mask_u8,
                &side_setup.aniso_flip_mode,
                side_setup.aniso_flip_cell_mm,
                side_setup.aniso_flip_angle_a_deg,
                side_setup.aniso_flip_angle_b_deg,
                side_setup.aniso_flip_dark_thresh as f32,
                side_setup.aniso_flip_skip_dark,
            )
        } else {
            let (th, lm) = core_compute_anisotropic_field(
                &scalar_input,
                &region_mask_u8,
                w,
                h,
                grid.dx,
                relief_depth,
                &cfg,
            );
            (th, region_mask_u8, lm)
        }
    };

    let eval_ov_layers = |target_op: Option<&coincam_core::models::OperationParams>,
                          norm_ref: &[f32],
                          ov_layers: &[AnisoOverlayLayerField],
                          use_ov_mask_directly: bool|
     -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        let mut acc_theta = vec![0.0_f32; n];
        let mut acc_mask = vec![0_u8; n];
        let mut acc_lum = vec![0.0_f32; n];
        let mut has_any = false;
        for ov_layer in ov_layers {
            let (l_th, l_mk, l_lm) =
                eval_single_layer(target_op, norm_ref, Some(ov_layer), use_ov_mask_directly);
            if !has_any {
                acc_theta = l_th;
                acc_mask = l_mk.into_iter().map(|m| if m != 0 { 1 } else { 0 }).collect();
                acc_lum = l_lm;
                has_any = true;
            } else {
                for i in 0..n {
                    if l_mk[i] != 0 {
                        acc_theta[i] = l_th[i];
                        acc_lum[i] = l_lm[i];
                        acc_mask[i] = 1;
                    }
                }
            }
        }
        (acc_theta, acc_mask, acc_lum)
    };

    let eval_op_field = |op: &coincam_core::models::OperationParams| -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        let clearance = op.aniso_clearance_mm.max(0.0);
        let source = op.aniso_source.as_str();
        let is_rim_only = op.aniso_region_mask == "rim_only";
        let op_ov_layers = if source == "side_input" && has_aniso_overlays {
            evaluate_anisotropic_overlay_layers_for_side(
                &norm,
                side_setup,
                side_key,
                &grid,
                Some(op.aniso_region_mask.as_str()),
                clearance,
            )
        } else {
            Vec::new()
        };

        if !op_ov_layers.is_empty() {
            return eval_ov_layers(Some(op), &norm, &op_ov_layers, false);
        }

        if is_rim_only && source == "side_input" && has_rim {
            let layers = side_setup.effective_overlay_layers();
            if layers
                .iter()
                .any(|l| l.mask_mode == "rim_only" && l.blend != "anisotropic")
            {
                let mut op_norm = norm.clone();
                let mut z_rim = vec![0.0_f32; n];
                let cut_r = r_outer.max(1.0);
                for layer in &layers {
                    if layer.mask_mode != "rim_only" || layer.blend == "anisotropic" {
                        continue;
                    }
                    if let Some((ov_vals, is_signed)) =
                        eval_overlay_layer_values(layer, side_setup, side_key, &grid, &op_norm, cut_r)
                    {
                        apply_rim_only_overlay_to_z(
                            &mut z_rim,
                            &ov_vals,
                            &grid,
                            side_setup,
                            &layer.blend,
                            layer.depth_mm,
                            is_signed,
                        );
                    }
                }
                let mut rz_min = f32::INFINITY;
                let mut rz_max = f32::NEG_INFINITY;
                for i in 0..n {
                    if grid.cut_mask[i] {
                        let r = grid.radius_map[i] as f64;
                        if r >= r_inner_raw && r <= r_outer {
                            let zv = z_rim[i];
                            if zv < rz_min {
                                rz_min = zv;
                            }
                            if zv > rz_max {
                                rz_max = zv;
                            }
                        }
                    }
                }
                if rz_max.is_finite() && rz_min.is_finite() && (rz_max - rz_min) > 1e-4 {
                    let inv_span = 1.0 / (rz_max - rz_min);
                    for i in 0..n {
                        if grid.cut_mask[i] {
                            let r = grid.radius_map[i] as f64;
                            if r >= r_inner_raw && r <= r_outer {
                                op_norm[i] = ((z_rim[i] - rz_min) * inv_span).clamp(0.0, 1.0);
                            }
                        }
                    }
                }
                return eval_single_layer(Some(op), &op_norm, None, false);
            }
        }
        eval_single_layer(Some(op), &norm, None, false)
    };

    let (theta, eff_mask_u8, lum, meta_op): (
        Vec<f32>,
        Vec<u8>,
        Vec<f32>,
        Option<&coincam_core::models::OperationParams>,
    ) = if let Some(op) = requested_op {
        let (th, mk, lm) = eval_op_field(op);
        (th, mk, lm, Some(op))
    } else {
        let enabled_aniso_ops: Vec<&coincam_core::models::OperationParams> = ops
            .iter()
            .filter(|o| o.enabled && o.strategy == StrategyType::AnisotropicEngrave)
            .collect();
        let non_rim_ops: Vec<&coincam_core::models::OperationParams> = enabled_aniso_ops
            .iter()
            .copied()
            .filter(|o| o.aniso_region_mask != "rim_only")
            .collect();
        let rim_ops: Vec<&coincam_core::models::OperationParams> = enabled_aniso_ops
            .iter()
            .copied()
            .filter(|o| o.aniso_region_mask == "rim_only")
            .collect();

        let mut acc_theta = vec![0.0_f32; n];
        let mut acc_mask = vec![0_u8; n];
        let mut acc_lum = vec![0.0_f32; n];
        let mut has_any_layer = false;

        let mut composite_layer = |l_theta: Vec<f32>, l_mask: Vec<u8>, l_lum: Vec<f32>| {
            if !has_any_layer {
                acc_theta = l_theta;
                acc_mask = l_mask.into_iter().map(|m| if m != 0 { 1 } else { 0 }).collect();
                acc_lum = l_lum;
                has_any_layer = true;
            } else {
                for i in 0..n {
                    if l_mask[i] != 0 {
                        acc_theta[i] = l_theta[i];
                        acc_lum[i] = l_lum[i];
                        acc_mask[i] = 1;
                    }
                }
            }
        };

        // 1. Base / inner-field anisotropic texture
        // On a Flat Anisotropic side, if enabled non-rim ops only cover a subset
        // (e.g. a `field_only` overlay op without a `model_only`/`all` op), composite
        // the base side field first so the main anisotropic model is never dropped.
        let non_rim_covers_main = non_rim_ops
            .iter()
            .any(|o| o.aniso_region_mask == "all" || o.aniso_region_mask == "model_only");
        if is_flat_aniso && !non_rim_covers_main {
            let (th, mk, lm) = eval_single_layer(None, &norm, None, false);
            composite_layer(th, mk, lm);
        }
        if !non_rim_ops.is_empty() {
            for op in &non_rim_ops {
                let (th, mk, lm) = eval_op_field(op);
                composite_layer(th, mk, lm);
            }
        }

        // 2. Enabled blend=="anisotropic" overlay layers (rim_only, field_only, model_only, all)
        // Skip overlay layers already covered by an enabled side_input anisotropic_engrave op
        // so op-level filters (e.g. aniso_skip_dark_bg, aniso_clearance_mm, aniso_field_threshold)
        // are not overwritten back to mask=255 by the raw overlay composite.
        let overlay_layer_covered_by_ops = |layer_mask_mode: &str| -> bool {
            enabled_aniso_ops.iter().any(|o| {
                if o.aniso_source != "side_input" {
                    return false;
                }
                match o.aniso_region_mask.as_str() {
                    "rim_only" => layer_mask_mode == "rim_only",
                    "all" => layer_mask_mode != "rim_only",
                    rm => layer_mask_mode == rm,
                }
            })
        };

        if has_aniso_overlays {
            let ov_layers = evaluate_anisotropic_overlay_layers_for_side(
                &norm,
                side_setup,
                side_key,
                &grid,
                None,
                0.0,
            );
            let uncovered_ov_layers: Vec<AnisoOverlayLayerField> = ov_layers
                .into_iter()
                .filter(|l| !overlay_layer_covered_by_ops(l.mask_mode.as_str()))
                .collect();
            if !uncovered_ov_layers.is_empty() {
                let (th, mk, lm) = eval_ov_layers(None, &norm, &uncovered_ov_layers, true);
                composite_layer(th, mk, lm);
            }
        }

        // 3. Enabled rim_only anisotropic_engrave ops
        for op in &rim_ops {
            let (th, mk, lm) = eval_op_field(op);
            composite_layer(th, mk, lm);
        }

        // 4. Fallback when side has no anisotropic mode, ops, or overlays
        if !has_any_layer {
            let (th, mk, lm) = eval_single_layer(None, &norm, None, false);
            acc_theta = th;
            acc_mask = mk;
            acc_lum = lm;
        }

        let m_op = if !non_rim_ops.is_empty() {
            Some(non_rim_ops[0])
        } else if !rim_ops.is_empty() && !is_flat_aniso {
            Some(rim_ops[0])
        } else {
            None
        };
        (acc_theta, acc_mask, acc_lum, m_op)
    };

    let eff_mapping_mode = meta_op
        .and_then(|o| o.aniso_mapping_mode.as_deref())
        .unwrap_or(side_setup.aniso_mapping_mode.as_str());
    let eff_light_az = meta_op
        .and_then(|o| o.aniso_light_azimuth_deg)
        .unwrap_or(side_setup.aniso_light_azimuth_deg);

    let inv_pi = 1.0 / std::f64::consts::PI;
    let mut theta_u8 = vec![0_u8; n];
    let mut mask_u8_255 = vec![0_u8; n];
    let mut lum_u8 = vec![0_u8; n];
    for i in 0..n {
        let t = (theta[i] as f64).rem_euclid(std::f64::consts::PI);
        theta_u8[i] = (t * inv_pi * 255.0).round().clamp(0.0, 255.0) as u8;
        mask_u8_255[i] = if eff_mask_u8[i] != 0 { 255 } else { 0 };
        lum_u8[i] = (lum[i].clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    let resp = serde_json::json!({
        "width": w,
        "height": h,
        "radius_mm": grid.blank_radius(),
        "x_min": grid.xs[0] as f64,
        "x_max": grid.xs[w - 1] as f64,
        "y_min": grid.ys[0] as f64,
        "y_max": grid.ys[h - 1] as f64,
        "theta_b64": BASE64_STANDARD.encode(&theta_u8),
        "mask_b64": BASE64_STANDARD.encode(&mask_u8_255),
        "luminance_b64": BASE64_STANDARD.encode(&lum_u8),
        "surface_mode": side_setup.surface_mode,
        "light_azimuth_deg": eff_light_az,
        "mapping_mode": eff_mapping_mode,
        "op_id": meta_op.map(|o| o.id.as_str()),
    });

    serde_json::to_string(&resp).map_err(|e| js_err(format!("Serialization error: {e}")))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_anisotropic_field_wasm(
    scalar: &[f32],
    cut_mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    relief_depth_mm: f64,
    config_json: &str,
) -> Result<js_sys::Object, JsValue> {
    let n = w.saturating_mul(h);
    if n == 0 || scalar.len() < n {
        return Err(js_err(format!(
            "scalar length ({}) < w*h ({n})",
            scalar.len()
        )));
    }
    if cut_mask.len() < n {
        return Err(js_err(format!(
            "cut_mask length ({}) < w*h ({n})",
            cut_mask.len()
        )));
    }
    let cfg: AnisoFieldConfig = if config_json.trim().is_empty() {
        AnisoFieldConfig::default()
    } else {
        serde_json::from_str(config_json)
            .map_err(|e| js_err(format!("invalid anisotropic config_json: {e}")))?
    };

    let (theta, luminance) =
        core_compute_anisotropic_field(scalar, cut_mask, w, h, res_mm, relief_depth_mm, &cfg);

    let obj = js_sys::Object::new();
    let theta_arr = js_sys::Float32Array::from(theta.as_slice());
    let lum_arr = js_sys::Float32Array::from(luminance.as_slice());
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("theta"), &theta_arr);
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("luminance"), &lum_arr);
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("w"), &JsValue::from_f64(w as f64));
    let _ = js_sys::Reflect::set(&obj, &JsValue::from_str("h"), &JsValue::from_f64(h as f64));
    Ok(obj)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn build_anisotropic_region_mask_wasm(
    cut_mask: &[u8],
    base_relief_norm: &[f32],
    w: usize,
    h: usize,
    res_mm: f64,
    region_mask: &str,
    threshold: f32,
    clearance_mm: f32,
) -> Result<js_sys::Uint8Array, JsValue> {
    let n = w.saturating_mul(h);
    if n == 0 || cut_mask.len() < n || base_relief_norm.len() < n {
        return Err(js_err("input slices smaller than w*h"));
    }
    let mask = core_build_region_mask(
        cut_mask,
        base_relief_norm,
        w,
        h,
        res_mm,
        region_mask,
        threshold,
        clearance_mm,
    );
    Ok(js_sys::Uint8Array::from(mask.as_slice()))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn generate_anisotropic_paths_wasm(
    theta: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    algorithm: &str,
    stepover_mm: f64,
    stitch_tol_mm: f64,
) -> Result<JsValue, JsValue> {
    let n = w.saturating_mul(h);
    if n == 0 || theta.len() < n || mask.len() < n {
        return Err(js_err("input slices smaller than w*h"));
    }
    let polys = if algorithm == "streamlines" {
        core_generate_streamline_paths(theta, mask, w, h, res_mm, stepover_mm, stitch_tol_mm)
    } else {
        core_generate_stripe_phasor_paths(theta, mask, w, h, res_mm, stepover_mm, stitch_tol_mm)
    };
    json_to_js(&polys)
}
