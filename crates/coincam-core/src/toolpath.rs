use crate::anisotropic::{
    build_region_mask, compute_anisotropic_field, compute_two_image_flip_field,
    generate_streamline_paths, generate_stripe_phasor_paths, relight_scalar_field,
    AnisoFieldConfig, RelightParams,
};
use crate::geometry::{
    build_target_surface_z, compute_effective_grid_resolution, create_coin_grid, encode_grid_f32_b64,
    AnisoOverlayLayerField, CoinGrid,
};
use crate::kernels::{
    bilinear_sample, build_tool_kernel, compute_surface_contact_z_with_accel_async,
    compute_tool_achievable_surface_with_accel_async, evaluate_tool_profile_scalar,
    extract_tool_profile_params, max_z_along_link, stamp_toolpath_into_stock_with_accel_async,
    van_herk_box_max_2d, AsyncComputeAccelerator, ComputeAccelerator, SyncAcceleratorAdapter,
    ToolKernel, ToolProfileParams,
};
use crate::models::{
    resolve_cut_direction, resolve_radial_direction, AreaMaskMode, BlankSetup, ChainRole,
    CoinProject, MoveKind, OperationParams, OperationResult, OperationStats, SideReliefSetup,
    StrategyType, ToolDefinition, ToolType, ToolpathMove,
};
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const DISPLAY_GRID_MAX_DIM: usize = 385;

/// Polls a future that is guaranteed to complete synchronously (used to bridge
/// `SyncAcceleratorAdapter` back into the synchronous `plan_operation` API without
/// duplicating the CAM planner implementation).
fn poll_ready<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    unsafe fn noop_clone(ptr: *const ()) -> RawWaker {
        RawWaker::new(ptr, &VTABLE)
    }
    unsafe fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(noop_clone, noop, noop, noop);

    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("sync toolpath future unexpectedly returned Poll::Pending"),
    }
}

// ---------------------------------------------------------------------------
// Core Data Structures
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct CutChain {
    pub role: ChainRole,
    pub points: Vec<[f32; 3]>,
    pub reversible: bool,
    pub decimate: bool,
    pub priority: i32,
    pub pass_group: i32,
    pub exempt_stock_prune: bool,
    pub feed_override: Option<f64>,
}

impl CutChain {
    pub fn new(role: ChainRole, points: Vec<[f32; 3]>) -> Self {
        Self {
            role,
            points,
            reversible: true,
            decimate: true,
            priority: 0,
            pass_group: 0,
            exempt_stock_prune: false,
            feed_override: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnalyticalRimSpec {
    pub r_inner: f64,
    pub z_rim_cl: f64,
    pub r_cut: f64,
    pub has_outer_clamp: bool,
    pub z_clamp_cl: f64,
    pub tool: ToolDefinition,
    pub radial_allowance: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct PackedPaths {
    pub cut_b64: String,
    pub cut_seg_count: usize,
    pub chamfer_b64: String,
    pub chamfer_seg_count: usize,
    pub prerelief_b64: String,
    pub prerelief_seg_count: usize,
    pub rapid_b64: String,
    pub rapid_seg_count: usize,
    #[serde(default)]
    pub overload_b64: String,
    #[serde(default)]
    pub overload_seg_count: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct StreamOperationPayload {
    pub op_id: String,
    pub stats: OperationStats,
    pub paths: PackedPaths,
    pub stock_after_b64: String,
    pub rest_thickness_b64: String,
    pub grid_width: usize,
    pub grid_height: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ToolpathStreamEvent {
    Init {
        side: String,
        total_ops: usize,
        grid_width: usize,
        grid_height: usize,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        blank_diameter: f64,
        blank_thickness: f64,
        cut_radius: f64,
        requested_grid_resolution: f64,
        effective_grid_resolution: f64,
        face_depth: f64,
        target_z_b64: String,
        reused_op_ids: Vec<String>,
        stale_op_ids: Vec<String>,
        warnings: Vec<String>,
    },
    Op {
        index: usize,
        total_ops: usize,
        cached: bool,
        operation: StreamOperationPayload,
    },
    Done {
        side: String,
        total_estimated_time_sec: f64,
        total_cut_distance_mm: f64,
        reused_op_ids: Vec<String>,
        computed_op_ids: Vec<String>,
        stale_op_ids: Vec<String>,
        warnings: Vec<String>,
    },
}

#[derive(Default)]
pub struct ReachabilityCache {
    interior_targets: HashMap<(i64, i64), Vec<f32>>,
    z_cl_int: HashMap<(i64, ToolReachSig, i64, i64), Vec<f32>>,
    z_cl_norim: HashMap<(i64, ToolReachSig, i64, i64), Vec<f32>>,
    unreach: HashMap<(String, i64, ToolReachSig, i64, i64, bool, bool), (Vec<bool>, f64)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ToolReachSig {
    tool_type: ToolType,
    diam_um: i64,
    tip_um: i64,
    angle_mdeg: i64,
    flute_um: i64,
}

fn tool_reach_sig(tool: &ToolDefinition) -> ToolReachSig {
    ToolReachSig {
        tool_type: tool.tool_type,
        diam_um: (tool.diameter * 1e6).round() as i64,
        tip_um: (tool.tip_diameter * 1e6).round() as i64,
        angle_mdeg: (tool.included_angle_deg * 1e6).round() as i64,
        flute_um: (tool.flute_length * 1e6).round() as i64,
    }
}

#[inline]
fn key_f64(v: f64) -> i64 {
    (v * 1e6).round() as i64
}

#[inline]
fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

// ---------------------------------------------------------------------------
// 1. Core Primitives: Analytical Rim, Draft Radius, Area Mask, Gouge Guard, Linker
// ---------------------------------------------------------------------------

#[inline]
pub fn evaluate_analytical_rim_cl_scalar(
    rv: f64,
    spec: &AnalyticalRimSpec,
    params: &ToolProfileParams,
) -> f64 {
    let mut best = -1e9_f64;
    let a_xy = params.radial_allowance;
    let r_shank_inf = params.r_shank + a_xy - 1e-6;
    let core_params = ToolProfileParams {
        radial_allowance: 0.0,
        ..*params
    };

    let d_min = if spec.has_outer_clamp {
        (spec.r_inner - rv).max(0.0)
    } else {
        let d_in = (spec.r_inner - rv).max(0.0);
        let d_out = (rv - spec.r_cut).max(0.0);
        d_in.max(d_out)
    };
    if d_min < r_shank_inf {
        let d_core = (d_min - a_xy).max(0.0);
        let tz = evaluate_tool_profile_scalar(d_core, &core_params);
        best = spec.z_rim_cl - tz;
    }
    if spec.has_outer_clamp {
        let d_c = (spec.r_cut - rv).max(0.0);
        if d_c < r_shank_inf {
            let dc_core = (d_c - a_xy).max(0.0);
            let tz_c = evaluate_tool_profile_scalar(dc_core, &core_params);
            let zc = spec.z_clamp_cl - tz_c;
            if zc > best {
                best = zc;
            }
        }
    }
    best
}

pub fn evaluate_analytical_rim_cl(r: &[f32], spec: &AnalyticalRimSpec) -> Vec<f32> {
    let params = extract_tool_profile_params(&spec.tool, spec.radial_allowance);
    let mut out = vec![0.0_f32; r.len()];

    #[cfg(feature = "parallel")]
    {
        out.par_iter_mut().enumerate().for_each(|(i, slot)| {
            *slot = evaluate_analytical_rim_cl_scalar(r[i] as f64, spec, &params) as f32;
        });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = evaluate_analytical_rim_cl_scalar(r[i] as f64, spec, &params) as f32;
        }
    }

    out
}

pub fn compute_rim_contact_radius(
    r_inner: f64,
    h_step: f64,
    tool: &ToolDefinition,
    radial_allowance: f64,
) -> f64 {
    let r_shank = 0.5 * tool.diameter;
    let a_xy = radial_allowance;
    let h = h_step.max(0.0);

    let u_contact = match tool.tool_type {
        ToolType::Flat => r_shank,
        ToolType::Ball => {
            let rad = r_shank.max(1e-5);
            if h >= rad {
                rad
            } else {
                (2.0 * rad * h - h * h).max(0.0).sqrt()
            }
        }
        ToolType::VEngrave | ToolType::DiamondDrag => {
            let r_tip = (0.5 * tool.tip_diameter).min(r_shank);
            let half_ang = (0.5 * tool.included_angle_deg).max(0.5).to_radians();
            let slope = 1.0 / half_ang.tan();
            (r_tip + h / slope).min(r_shank)
        }
        ToolType::TaperedBall => {
            let r_ball = (0.5 * tool.tip_diameter).max(0.01).min(r_shank);
            let half_ang = (0.5 * tool.included_angle_deg).max(0.5).to_radians();
            let r_trans = r_ball * half_ang.cos();
            let z_trans = r_ball * (1.0 - half_ang.sin());
            let slope = 1.0 / half_ang.tan();
            if h <= z_trans {
                (2.0 * r_ball * h - h * h).max(0.0).sqrt()
            } else {
                (r_trans + (h - z_trans) / slope).min(r_shank)
            }
        }
    };

    (r_inner - a_xy - u_contact - 2e-4).max(0.0)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_drafted_rim_inner_radius(
    r_inner: f64,
    z_rim_cl: f64,
    r_cut: f64,
    target_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    op: &OperationParams,
    tool: &ToolDefinition,
    fallback_z_floor: f64,
) -> (f64, f64, f64, f64, bool) {
    let half_ang = (0.5 * tool.included_angle_deg).max(0.5).to_radians();
    let r_tip = (0.5 * tool.tip_diameter).min(0.5 * tool.diameter);
    let r_lo = (r_inner - 0.5).max(0.0) as f32;
    let r_hi = r_inner as f32;

    let mut min_z = f64::INFINITY;
    for idx in 0..target_z.len() {
        if grid.cut_mask[idx] {
            let r = grid.radius_map[idx];
            if r < r_hi && r >= r_lo {
                let z = target_z[idx] as f64;
                if z < min_z {
                    min_z = z;
                }
            }
        }
    }
    let target_z_floor_near_rim = if min_z.is_finite() {
        min_z + op.stock_to_leave_z
    } else {
        fallback_z_floor
    };
    let h_draft = (z_rim_cl - target_z_floor_near_rim).max(0.0);
    let r_draft_top = r_inner + h_draft * half_ang.tan();
    let r_cap = (r_cut - 0.05).min(0.5 * blank.diameter - 0.05);
    let was_capped = r_draft_top > r_cap;
    let r_inner_eff = r_inner.max(r_draft_top.min(r_cap));
    let r_tool_edge = (r_inner - op.stock_to_leave_xy - r_tip - 2e-4).max(0.25);
    (
        r_inner_eff,
        r_tool_edge,
        target_z_floor_near_rim,
        h_draft,
        was_capped,
    )
}

fn build_smooth_interior_target_z(target_z: &[f32], grid: &CoinGrid, r_inner: f64) -> Vec<f32> {
    let ny = grid.ny;
    let nx = grid.nx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    if r_inner <= 2.0 * dx {
        return target_z.to_vec();
    }

    let r_thresh = r_inner - 0.25 * dx;
    let r_src = (r_inner - 1.5 * dx).max(0.0);
    let mut out = vec![0.0_f32; ny * nx];

    let eval_row = |i: usize, dst_row: &mut [f32]| {
        let y = grid.ys[i] as f64;
        let row_off = i * nx;
        for (j, slot) in dst_row.iter_mut().enumerate() {
            let idx = row_off + j;
            let r = grid.radius_map[idx] as f64;
            if r >= r_thresh || !grid.cut_mask[idx] {
                let r_eff = r.max(1e-6);
                let sc = r_src / r_eff;
                let px = (grid.xs[j] as f64) * sc;
                let py = y * sc;
                *slot = bilinear_sample(target_z, ny, nx, px, py, x0, y0, dx) as f32;
            } else {
                *slot = target_z[idx];
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, row)| eval_row(i, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            eval_row(i, &mut out[i * nx..(i + 1) * nx]);
        }
    }

    out
}

pub fn point_in_polar_area_mask(
    x: f64,
    y: f64,
    r_min: Option<f64>,
    r_max: Option<f64>,
    a_min_deg: Option<f64>,
    a_max_deg: Option<f64>,
) -> bool {
    let r = x.hypot(y);
    if let Some(rm) = r_min {
        if r < rm - 1e-6 {
            return false;
        }
    }
    if let Some(rx) = r_max {
        if r > rx + 1e-6 {
            return false;
        }
    }
    if a_min_deg.is_some() || a_max_deg.is_some() {
        let theta_deg = y.atan2(x).to_degrees().rem_euclid(360.0);
        match (a_min_deg, a_max_deg) {
            (Some(amin_raw), Some(amax_raw)) => {
                let a_min = amin_raw.rem_euclid(360.0);
                let a_max = amax_raw.rem_euclid(360.0);
                if (a_max - a_min).rem_euclid(360.0).abs() < 1e-6
                    && (amax_raw - amin_raw).abs() > 1e-9
                {
                    // Full circle (e.g. 0..360 or -180..180)
                } else if a_min <= a_max {
                    if !(theta_deg >= a_min - 1e-5 && theta_deg <= a_max + 1e-5) {
                        return false;
                    }
                } else {
                    // Wrap-around sector (e.g. 315..45)
                    if !(theta_deg >= a_min - 1e-5 || theta_deg <= a_max + 1e-5) {
                        return false;
                    }
                }
            }
            (Some(amin_raw), None) => {
                let a_min = amin_raw.rem_euclid(360.0);
                if theta_deg < a_min - 1e-5 {
                    return false;
                }
            }
            (None, Some(amax_raw)) => {
                let a_max = amax_raw.rem_euclid(360.0);
                if theta_deg > a_max + 1e-5 {
                    return false;
                }
            }
            (None, None) => {}
        }
    }
    true
}

pub fn point_in_cartesian_area_mask(
    x: f64,
    y: f64,
    x_min: Option<f64>,
    x_max: Option<f64>,
    y_min: Option<f64>,
    y_max: Option<f64>,
) -> bool {
    x_min.map_or(true, |v| x >= v - 1e-6)
        && x_max.map_or(true, |v| x <= v + 1e-6)
        && y_min.map_or(true, |v| y >= v - 1e-6)
        && y_max.map_or(true, |v| y <= v + 1e-6)
}

pub fn clip_chains_to_polar_area_mask(
    chains: Vec<CutChain>,
    op: &OperationParams,
) -> Vec<CutChain> {
    if !op.area_mask_enabled {
        return chains;
    }
    match op.area_mask_mode {
        AreaMaskMode::Cartesian => {
            if op.area_mask_x_min.is_none()
                && op.area_mask_x_max.is_none()
                && op.area_mask_y_min.is_none()
                && op.area_mask_y_max.is_none()
            {
                return chains;
            }
        }
        AreaMaskMode::Polar => {
            if op.area_mask_r_min.is_none()
                && op.area_mask_r_max.is_none()
                && op.area_mask_angle_min_deg.is_none()
                && op.area_mask_angle_max_deg.is_none()
            {
                return chains;
            }
        }
    }

    let mode = op.area_mask_mode;
    let r_min = op.area_mask_r_min;
    let r_max = op.area_mask_r_max;
    let a_min_deg = op.area_mask_angle_min_deg;
    let a_max_deg = op.area_mask_angle_max_deg;
    let x_min = op.area_mask_x_min;
    let x_max = op.area_mask_x_max;
    let y_min = op.area_mask_y_min;
    let y_max = op.area_mask_y_max;

    let inside = |px: f64, py: f64| -> bool {
        match mode {
            AreaMaskMode::Cartesian => {
                point_in_cartesian_area_mask(px, py, x_min, x_max, y_min, y_max)
            }
            AreaMaskMode::Polar => {
                point_in_polar_area_mask(px, py, r_min, r_max, a_min_deg, a_max_deg)
            }
        }
    };

    let bisect_crossing = |p0: [f64; 3], p1: [f64; 3], p0_inside: bool| -> [f64; 3] {
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let mx = p0[0] + mid * (p1[0] - p0[0]);
            let my = p0[1] + mid * (p1[1] - p0[1]);
            if inside(mx, my) == p0_inside {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t = if p0_inside { lo } else { hi };
        [
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
            p0[2] + t * (p1[2] - p0[2]),
        ]
    };

    let mut out_chains = Vec::new();
    for ch in chains {
        let pts = &ch.points;
        if pts.len() < 2 {
            continue;
        }
        let was_closed =
            ((pts[0][0] - pts[pts.len() - 1][0]) as f64).hypot((pts[0][1] - pts[pts.len() - 1][1]) as f64)
                < 1e-4;
        let mut ch_out: Vec<CutChain> = Vec::new();
        let mut current_pts: Vec<[f32; 3]> = Vec::new();

        let append_pt = |buf: &mut Vec<[f32; 3]>, pt: [f64; 3]| {
            if let Some(last) = buf.last() {
                let d2 = (pt[0] - last[0] as f64).powi(2)
                    + (pt[1] - last[1] as f64).powi(2)
                    + (pt[2] - last[2] as f64).powi(2);
                if d2 < 1e-12 {
                    return;
                }
            }
            buf.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
        };

        let flush_chain = |buf: &mut Vec<[f32; 3]>, dst: &mut Vec<CutChain>, template: &CutChain| {
            if buf.len() >= 2 {
                dst.push(CutChain {
                    role: template.role,
                    points: std::mem::take(buf),
                    reversible: template.reversible,
                    decimate: template.decimate,
                    priority: template.priority,
                    pass_group: template.pass_group,
                    exempt_stock_prune: template.exempt_stock_prune,
                    feed_override: template.feed_override,
                });
            } else {
                buf.clear();
            }
        };

        for k in 0..(pts.len() - 1) {
            let p_start = [pts[k][0] as f64, pts[k][1] as f64, pts[k][2] as f64];
            let p_end = [
                pts[k + 1][0] as f64,
                pts[k + 1][1] as f64,
                pts[k + 1][2] as f64,
            ];
            let dx_s = p_end[0] - p_start[0];
            let dy_s = p_end[1] - p_start[1];
            let dz_s = p_end[2] - p_start[2];
            let seg_len = dx_s.hypot(dy_s);
            let n_sub = if seg_len > 1e-9 {
                ((seg_len / 0.05).ceil() as usize).max(1)
            } else {
                1
            };

            let mut prev_pt = p_start;
            let mut prev_in = inside(prev_pt[0], prev_pt[1]);
            for i in 1..=n_sub {
                let t = (i as f64) / (n_sub as f64);
                let cur_pt = [
                    p_start[0] + t * dx_s,
                    p_start[1] + t * dy_s,
                    p_start[2] + t * dz_s,
                ];
                let cur_in = inside(cur_pt[0], cur_pt[1]);
                if prev_in && cur_in {
                    if current_pts.is_empty() {
                        append_pt(&mut current_pts, prev_pt);
                    }
                    if i == n_sub {
                        append_pt(&mut current_pts, cur_pt);
                    }
                } else if prev_in && !cur_in {
                    if current_pts.is_empty() {
                        append_pt(&mut current_pts, prev_pt);
                    }
                    let cross = bisect_crossing(prev_pt, cur_pt, true);
                    append_pt(&mut current_pts, cross);
                    flush_chain(&mut current_pts, &mut ch_out, &ch);
                } else if !prev_in && cur_in {
                    let cross = bisect_crossing(prev_pt, cur_pt, false);
                    append_pt(&mut current_pts, cross);
                    if i == n_sub {
                        append_pt(&mut current_pts, cur_pt);
                    }
                }
                prev_pt = cur_pt;
                prev_in = cur_in;
            }
        }
        flush_chain(&mut current_pts, &mut ch_out, &ch);

        if was_closed && ch_out.len() >= 2 {
            let p_start = ch_out[0].points[0];
            let last_idx = ch_out.len() - 1;
            let p_end = *ch_out[last_idx].points.last().unwrap();
            if ((p_start[0] - p_end[0]) as f64).hypot((p_start[1] - p_end[1]) as f64) < 1e-4 {
                let tail = ch_out.pop().unwrap();
                let mut merged = tail.points;
                merged.extend_from_slice(&ch_out[0].points[1..]);
                ch_out[0].points = merged;
            }
        }
        out_chains.extend(ch_out);
    }

    out_chains
}

fn enforce_polyline_gouge_safe_z(
    pts: &mut [[f32; 3]],
    z_cl: &[f32],
    ny: usize,
    nx: usize,
    x0: f64,
    y0: f64,
    dx: f64,
) {
    let n = pts.len();
    for pt in pts.iter_mut() {
        let zc = bilinear_sample(z_cl, ny, nx, pt[0] as f64, pt[1] as f64, x0, y0, dx) + 5e-5;
        if (pt[2] as f64) < zc {
            pt[2] = zc as f32;
        }
    }

    let dx_step = dx.max(1e-4);
    for k in 0..n.saturating_sub(1) {
        let ax = pts[k][0] as f64;
        let ay = pts[k][1] as f64;
        let bx = pts[k + 1][0] as f64;
        let by = pts[k + 1][1] as f64;
        let dx_s = bx - ax;
        let dy_s = by - ay;
        let seg_len_sq = dx_s * dx_s + dy_s * dy_s;
        if seg_len_sq < 1e-10 {
            continue;
        }
        let seg_len = seg_len_sq.sqrt();
        let n_q = ((seg_len / dx_step).ceil() as usize).clamp(3, 512);
        let inv_d = 1.0 / ((n_q + 1) as f64);
        let za = pts[k][2] as f64;
        let zb = pts[k + 1][2] as f64;
        let mut violated = false;
        let mut z_req = -1e30_f64;
        for m in 1..=n_q {
            let q = (m as f64) * inv_d;
            let mx = ax + q * dx_s;
            let my = ay + q * dy_s;
            let zm = bilinear_sample(z_cl, ny, nx, mx, my, x0, y0, dx) + 5e-5;
            if zm > z_req {
                z_req = zm;
            }
            if (1.0 - q) * za + q * zb < zm {
                violated = true;
            }
        }
        if violated {
            if (pts[k][2] as f64) < z_req {
                pts[k][2] = z_req as f32;
            }
            if (pts[k + 1][2] as f64) < z_req {
                pts[k + 1][2] = z_req as f32;
            }
        }
    }
}

fn enforce_analytical_rim_gouge_safe(pts: &mut [[f32; 3]], dx: f64, spec: &AnalyticalRimSpec) {
    let n = pts.len();
    if n == 0 {
        return;
    }
    let params = extract_tool_profile_params(&spec.tool, spec.radial_allowance);
    let r_inf_start = spec.r_inner - (params.r_shank + params.radial_allowance);
    let r_inf_sq = if r_inf_start > 0.0 {
        r_inf_start * r_inf_start
    } else {
        0.0
    };

    let mut any_near_rim = false;
    for pt in pts.iter_mut() {
        let xk = pt[0] as f64;
        let yk = pt[1] as f64;
        let rk_sq = xk * xk + yk * yk;
        if rk_sq > r_inf_sq {
            any_near_rim = true;
            let zr = evaluate_analytical_rim_cl_scalar(rk_sq.sqrt(), spec, &params) + 5e-5;
            if (pt[2] as f64) < zr {
                pt[2] = zr as f32;
            }
        }
    }

    if !any_near_rim && n > 2 {
        return;
    }

    let dx_step = dx.min(0.01).max(1e-4);
    for k in 0..n.saturating_sub(1) {
        let ax = pts[k][0] as f64;
        let ay = pts[k][1] as f64;
        let bx = pts[k + 1][0] as f64;
        let by = pts[k + 1][1] as f64;
        let ra_sq = ax * ax + ay * ay;
        let rb_sq = bx * bx + by * by;
        if ra_sq.max(rb_sq) <= r_inf_sq {
            continue;
        }
        let dx_s = bx - ax;
        let dy_s = by - ay;
        let seg_len_sq = dx_s * dx_s + dy_s * dy_s;
        if seg_len_sq < 1e-10 {
            continue;
        }
        let seg_len = seg_len_sq.sqrt();
        let n_q = ((seg_len / dx_step).ceil() as usize).clamp(3, 512);
        let inv_d = 1.0 / ((n_q + 1) as f64);
        let za = pts[k][2] as f64;
        let zb = pts[k + 1][2] as f64;
        let mut violated = false;
        let mut z_req = -1e30_f64;
        for m in 1..=n_q {
            let q = (m as f64) * inv_d;
            let mr = (ax + q * dx_s).hypot(ay + q * dy_s);
            if mr > r_inf_start {
                let zm_raw = evaluate_analytical_rim_cl_scalar(mr, spec, &params);
                let zm_lift = zm_raw + 5e-5;
                if zm_lift > z_req {
                    z_req = zm_lift;
                }
                if (1.0 - q) * za + q * zb < zm_raw + 2e-5 {
                    violated = true;
                }
            }
        }
        if violated {
            if (pts[k][2] as f64) < z_req {
                pts[k][2] = z_req as f32;
            }
            if (pts[k + 1][2] as f64) < z_req {
                pts[k + 1][2] = z_req as f32;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn enforce_polyline_gouge_safe_with_rim(
    pts: &mut [[f32; 3]],
    z_cl_interior: Option<&[f32]>,
    z_cl_full: &[f32],
    ny: usize,
    nx: usize,
    x0: f64,
    y0: f64,
    dx: f64,
    rim_spec: Option<&AnalyticalRimSpec>,
    rim_top_needs_cut: bool,
) {
    if pts.is_empty() {
        return;
    }
    if rim_spec.is_some() && !rim_top_needs_cut {
        if let Some(z_int) = z_cl_interior {
            enforce_polyline_gouge_safe_z(pts, z_int, ny, nx, x0, y0, dx);
        } else {
            enforce_polyline_gouge_safe_z(pts, z_cl_full, ny, nx, x0, y0, dx);
        }
    } else {
        enforce_polyline_gouge_safe_z(pts, z_cl_full, ny, nx, x0, y0, dx);
    }

    if let Some(spec) = rim_spec {
        enforce_analytical_rim_gouge_safe(pts, dx, spec);
    }
}

pub fn decimate_polyline_collinear(
    pts: &[[f32; 3]],
    tol_z: f64,
    tol_xy: f64,
) -> Vec<[f32; 3]> {
    let n = pts.len();
    if n <= 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    out.push(pts[0]);
    let mut anchor = 0usize;
    for i in 2..n {
        let ax = pts[anchor][0] as f64;
        let ay = pts[anchor][1] as f64;
        let az = pts[anchor][2] as f64;
        let bx = pts[i][0] as f64;
        let by = pts[i][1] as f64;
        let bz = pts[i][2] as f64;
        let dx = bx - ax;
        let dy = by - ay;
        let dz = bz - az;
        let seg_len2 = dx * dx + dy * dy;
        let mut ok = true;
        for pt in &pts[(anchor + 1)..i] {
            let px = pt[0] as f64;
            let py = pt[1] as f64;
            let pz = pt[2] as f64;
            let (err_xy, z_line) = if seg_len2 < 1e-10 {
                ((px - ax).hypot(py - ay), az)
            } else {
                let t = (((px - ax) * dx + (py - ay) * dy) / seg_len2).clamp(0.0, 1.0);
                ((px - (ax + t * dx)).hypot(py - (ay + t * dy)), az + t * dz)
            };
            if err_xy > tol_xy || (z_line - pz) > tol_z || (pz - z_line) > 5e-5 {
                ok = false;
                break;
            }
        }
        if !ok || (i - anchor) >= 48 {
            out.push(pts[i - 1]);
            anchor = i - 1;
        }
    }
    out.push(pts[n - 1]);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn link_chains_into_moves(
    chains: &[CutChain],
    contact_z_before_op: &[f32],
    z_cl: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    op: &OperationParams,
    z_cl_interior: Option<&[f32]>,
    rim_spec: Option<&AnalyticalRimSpec>,
) -> Vec<ToolpathMove> {
    if chains.is_empty() {
        return Vec::new();
    }

    let ny = grid.ny;
    let nx = grid.nx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    let safe_z = blank.safe_z;
    let skim_clear = blank.skim_clearance;
    let max_staydown_xy = (2.2 * op.stepover).max(0.35);
    let max_skim_xy = 0.45 * blank.diameter;

    let rim_params = rim_spec.map(|s| extract_tool_profile_params(&s.tool, s.radial_allowance));

    let peak_cl_along_link = |ax: f64, ay: f64, bx: f64, by: f64| -> f64 {
        if let (Some(spec), Some(z_int), Some(rp)) = (rim_spec, z_cl_interior, rim_params.as_ref())
        {
            let r_max_seg = ax.hypot(ay).max(bx.hypot(by));
            if r_max_seg <= spec.r_inner {
                let z_int_peak = max_z_along_link(z_int, ny, nx, ax, ay, bx, by, x0, y0, dx);
                let z_rim_peak = evaluate_analytical_rim_cl_scalar(r_max_seg, spec, rp);
                return z_int_peak.max(z_rim_peak);
            }
        }
        max_z_along_link(z_cl, ny, nx, ax, ay, bx, by, x0, y0, dx)
    };

    let est_cap: usize = chains.iter().map(|c| c.points.len() + 6).sum();
    let mut moves = Vec::with_capacity(est_cap);
    let mut prev_end: Option<[f64; 3]> = None;
    let mut prev_role: Option<ChainRole> = None;

    for ch in chains {
        if ch.points.is_empty() {
            continue;
        }
        let sx = ch.points[0][0] as f64;
        let sy = ch.points[0][1] as f64;
        let sz = ch.points[0][2] as f64;
        let role = ch.role;

        if let Some([px, py, pz]) = prev_end {
            let dist_xy = (sx - px).hypot(sy - py);
            let mut can_stay_down = false;
            let mut use_low_bridge = false;
            let mut z_bridge = 0.0_f64;
            let mut step_plunge_in_place = false;

            if prev_role == Some(role) {
                if role == ChainRole::Chamfer {
                    if dist_xy <= 1e-3 && sz <= pz + 1e-5 {
                        step_plunge_in_place = true;
                    }
                } else if role == ChainRole::Face
                    && (pz - sz).abs() < 1e-4
                    && dist_xy <= (5.0 * op.stepover).max(2.5)
                {
                    let peak_face_cl = peak_cl_along_link(px, py, sx, sy);
                    if pz.min(sz) >= peak_face_cl - 1e-4 {
                        can_stay_down = true;
                    }
                } else if dist_xy <= max_staydown_xy {
                    let peak_target = peak_cl_along_link(px, py, sx, sy);
                    let peak_contact = max_z_along_link(
                        contact_z_before_op,
                        ny,
                        nx,
                        px,
                        py,
                        sx,
                        sy,
                        x0,
                        y0,
                        dx,
                    );
                    let link_min_z = pz.min(sz);
                    if (peak_contact - link_min_z) <= (op.max_stepdown * 1.35 + 0.05) {
                        if link_min_z >= peak_target - 1e-4 {
                            can_stay_down = true;
                        } else if link_min_z >= peak_target - 0.025 {
                            use_low_bridge = true;
                            z_bridge = safe_z.min(pz.max(sz).max(peak_target + 1e-4));
                        }
                    }
                }
            }

            if step_plunge_in_place {
                if (sz - pz).abs() > 1e-5 {
                    moves.push(ToolpathMove::new(MoveKind::Plunge, sx, sy, sz, role));
                }
            } else if can_stay_down {
                if dist_xy > 1e-4 || (sz - pz).abs() > 1e-4 {
                    moves.push(ToolpathMove::with_feed(MoveKind::Cut, sx, sy, sz, role, ch.feed_override));
                }
            } else if use_low_bridge {
                if z_bridge > pz + 1e-5 {
                    moves.push(ToolpathMove::with_feed(MoveKind::Cut, px, py, z_bridge, role, ch.feed_override));
                }
                if dist_xy > 1e-4 {
                    moves.push(ToolpathMove::with_feed(MoveKind::Cut, sx, sy, z_bridge, role, ch.feed_override));
                }
                if (z_bridge - sz).abs() > 1e-5 {
                    moves.push(ToolpathMove::new(MoveKind::Plunge, sx, sy, sz, role));
                }
            } else {
                let (z_transit, kind_transit) = if dist_xy <= max_skim_xy {
                    let peak_stock_contact = max_z_along_link(
                        contact_z_before_op,
                        ny,
                        nx,
                        px,
                        py,
                        sx,
                        sy,
                        x0,
                        y0,
                        dx,
                    );
                    let peak_cl = peak_cl_along_link(px, py, sx, sy);
                    let peak_obs = peak_stock_contact.max(peak_cl);
                    let zt = safe_z.min((pz + 0.25).max(sz + 0.35).max(peak_obs + skim_clear));
                    let kt = if zt < safe_z - 0.05 {
                        MoveKind::Skim
                    } else {
                        MoveKind::Rapid
                    };
                    (zt, kt)
                } else {
                    (safe_z, MoveKind::Rapid)
                };

                moves.push(ToolpathMove::new(kind_transit, px, py, z_transit, role));
                moves.push(ToolpathMove::new(kind_transit, sx, sy, z_transit, role));

                let entry_contact =
                    bilinear_sample(contact_z_before_op, ny, nx, sx, sy, x0, y0, dx);
                let rapid_approach_z = z_transit.min((sz + 0.15).max(entry_contact + 0.15));
                if rapid_approach_z < z_transit - 0.10 {
                    moves.push(ToolpathMove::new(
                        MoveKind::Rapid,
                        sx,
                        sy,
                        rapid_approach_z,
                        role,
                    ));
                }
                moves.push(ToolpathMove::new(MoveKind::Plunge, sx, sy, sz, role));
            }
        } else {
            moves.push(ToolpathMove::new(MoveKind::Rapid, sx, sy, safe_z, role));
            let entry_contact = bilinear_sample(contact_z_before_op, ny, nx, sx, sy, x0, y0, dx);
            let rapid_approach_z = safe_z.min((sz + 0.15).max(entry_contact + 0.15));
            if rapid_approach_z < safe_z - 0.10 {
                moves.push(ToolpathMove::new(
                    MoveKind::Rapid,
                    sx,
                    sy,
                    rapid_approach_z,
                    role,
                ));
            }
            moves.push(ToolpathMove::new(MoveKind::Plunge, sx, sy, sz, role));
        }

        let decimated_owned;
        let body_pts: &[[f32; 3]] = if ch.decimate {
            let tol = if ch.priority >= 1 { 0.0006 } else { 0.001 };
            decimated_owned = decimate_polyline_collinear(&ch.points, tol, tol);
            &decimated_owned
        } else {
            &ch.points
        };

        for pt in body_pts.iter().skip(1) {
            moves.push(ToolpathMove::with_feed(
                MoveKind::Cut,
                pt[0] as f64,
                pt[1] as f64,
                pt[2] as f64,
                role,
                ch.feed_override,
            ));
        }

        let last = ch.points[ch.points.len() - 1];
        prev_end = Some([last[0] as f64, last[1] as f64, last[2] as f64]);
        prev_role = Some(role);
    }

    if let (Some([px, py, _]), Some(last_role)) = (prev_end, prev_role) {
        moves.push(ToolpathMove::new(
            MoveKind::Rapid,
            px,
            py,
            safe_z,
            last_role,
        ));
    }

    moves
}

#[allow(clippy::too_many_arguments)]
pub async fn compute_later_op_unreachability_async(
    later_ops: &[(OperationParams, ToolDefinition)],
    target_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    max_depth: f64,
    r_limit: f64,
    orig_r_inner: Option<f64>,
    r_cut: f64,
    has_outer_clamp: bool,
    interior_target: Option<&[f32]>,
    z_rim_plateau: Option<f64>,
    rim_top_needs_cut: bool,
    mut reachability_cache: Option<&mut ReachabilityCache>,
    accel: Option<&dyn AsyncComputeAccelerator>,
) -> (Vec<bool>, f64, f64) {
    let n_cells = grid.ny * grid.nx;
    let mut unreachable_mask = grid.cut_mask.clone();
    let mut later_min_stepover_mm = f64::INFINITY;
    let mut later_r_rim_contact_max = 0.0_f64;
    let mut evaluated_any = false;
    let dx_key = (grid.dx * 1e7).round() as i64;

    for (op_l, tool_l) in later_ops {
        if !op_l.enabled {
            continue;
        }
        evaluated_any = true;
        later_min_stepover_mm = later_min_stepover_mm.min(op_l.stepover);

        let tool_sig_l = tool_reach_sig(tool_l);
        let xy_key_l = key_f64(op_l.stock_to_leave_xy);
        let z_key_l = key_f64(op_l.stock_to_leave_z);
        let unreach_key = (
            op_l.id.clone(),
            dx_key,
            tool_sig_l.clone(),
            xy_key_l,
            z_key_l,
            op_l.chamfer_rim_to_edge,
            rim_top_needs_cut,
        );

        if let Some(cache) = reachability_cache.as_deref() {
            if let Some((cached_unreach, r_rim_l)) = cache.unreach.get(&unreach_key) {
                later_r_rim_contact_max = later_r_rim_contact_max.max(*r_rim_l);
                for i in 0..n_cells {
                    unreachable_mask[i] &= cached_unreach[i];
                }
                continue;
            }
        }

        let cl_kernel_l = build_tool_kernel(
            tool_l,
            grid.dx,
            op_l.stock_to_leave_xy,
            max_depth,
            true,
        );
        let phys_kernel_l = build_tool_kernel(tool_l, grid.dx, 0.0, max_depth, false);
        let z_leave = op_l.stock_to_leave_z as f32;
        let target_l: Vec<f32> = target_z.iter().map(|&v| v + z_leave).collect();
        let mut r_rim_l = 0.0_f64;

        let z_cl_l: Vec<f32> =
            if let (Some(r_in), Some(int_tgt), Some(z_plat)) =
                (orig_r_inner, interior_target, z_rim_plateau)
            {
                let z_rim_cl_l = z_plat + op_l.stock_to_leave_z;
                let z_cl_int_key = (dx_key, tool_sig_l.clone(), xy_key_l, z_key_l);
                let z_cl_int_l: Vec<f32> =
                    if let Some(cached) = reachability_cache
                        .as_deref()
                        .and_then(|c| c.z_cl_int.get(&z_cl_int_key))
                    {
                        cached.clone()
                    } else {
                        let shifted: Vec<f32> = int_tgt.iter().map(|&v| v + z_leave).collect();
                        let computed = compute_surface_contact_z_with_accel_async(
                            &shifted,
                            grid.ny,
                            grid.nx,
                            &cl_kernel_l.di,
                            &cl_kernel_l.dj,
                            &cl_kernel_l.dz,
                            accel,
                        )
                        .await;
                        if let Some(cache) = reachability_cache.as_deref_mut() {
                            cache.z_cl_int.insert(z_cl_int_key, computed.clone());
                        }
                        computed
                    };

                let r_hi = (r_in - 0.25 * grid.dx).max(grid.dx) as f32;
                let r_lo = (r_in - 2.5).max(0.0) as f32;
                let mut z_base_near = f64::INFINITY;
                let mut z_base_all = f64::INFINITY;
                for idx in 0..n_cells {
                    if grid.cut_mask[idx] {
                        let z = z_cl_int_l[idx] as f64;
                        if z < z_base_all {
                            z_base_all = z;
                        }
                        let r = grid.radius_map[idx];
                        if r < r_hi && r >= r_lo && z < z_base_near {
                            z_base_near = z;
                        }
                    }
                }
                let z_base_l = if z_base_near.is_finite() {
                    z_base_near
                } else if z_base_all.is_finite() {
                    z_base_all
                } else {
                    0.0
                };

                let rim_draft_l = op_l.chamfer_rim_to_edge
                    && matches!(
                        op_l.strategy,
                        StrategyType::SpiralFinish
                            | StrategyType::RasterFinish
                            | StrategyType::RestDetail
                    )
                    && matches!(tool_l.tool_type, ToolType::VEngrave | ToolType::TaperedBall)
                    && !rim_top_needs_cut;

                let (r_inner_l, h_rim_l) = if rim_draft_l {
                    let (r_eff, _, _, h_d, _) = compute_drafted_rim_inner_radius(
                        r_in, z_rim_cl_l, r_cut, target_z, grid, blank, op_l, tool_l, z_base_l,
                    );
                    (r_eff, h_d)
                } else {
                    (r_in, (z_rim_cl_l - z_base_l).max(0.0))
                };

                let rim_spec_l = AnalyticalRimSpec {
                    r_inner: r_inner_l,
                    z_rim_cl: z_rim_cl_l,
                    r_cut,
                    has_outer_clamp,
                    z_clamp_cl: op_l.stock_to_leave_z,
                    tool: tool_l.clone(),
                    radial_allowance: op_l.stock_to_leave_xy,
                };
                let z_cl_rim_l = evaluate_analytical_rim_cl(&grid.radius_map, &rim_spec_l);
                r_rim_l = r_limit.min(compute_rim_contact_radius(
                    r_inner_l,
                    h_rim_l,
                    tool_l,
                    op_l.stock_to_leave_xy,
                ));
                later_r_rim_contact_max = later_r_rim_contact_max.max(r_rim_l);

                z_cl_int_l
                    .iter()
                    .zip(z_cl_rim_l.iter())
                    .map(|(&a, &b)| a.max(b))
                    .collect()
            } else {
                let z_cl_norim_key = (dx_key, tool_sig_l, xy_key_l, z_key_l);
                if let Some(cached) = reachability_cache
                    .as_deref()
                    .and_then(|c| c.z_cl_norim.get(&z_cl_norim_key))
                {
                    cached.clone()
                } else {
                    let mut shifted = target_l.clone();
                    if blank.rim_margin <= 1e-5 {
                        let neg_t = -(blank.thickness as f32);
                        for idx in 0..n_cells {
                            if !grid.blank_mask[idx] {
                                shifted[idx] = neg_t;
                            }
                        }
                    } else {
                        for idx in 0..n_cells {
                            if !grid.cut_mask[idx] {
                                shifted[idx] = 0.0;
                            }
                        }
                    }
                    let computed = compute_surface_contact_z_with_accel_async(
                        &shifted,
                        grid.ny,
                        grid.nx,
                        &cl_kernel_l.di,
                        &cl_kernel_l.dj,
                        &cl_kernel_l.dz,
                        accel,
                    )
                    .await;
                    if let Some(cache) = reachability_cache.as_deref_mut() {
                        cache.z_cl_norim.insert(z_cl_norim_key, computed.clone());
                    }
                    computed
                }
            };

        let surface_l = compute_tool_achievable_surface_with_accel_async(
            &z_cl_l,
            grid.ny,
            grid.nx,
            &phys_kernel_l,
            accel,
        )
        .await;
        let mut unreach_l = vec![false; n_cells];
        for i in 0..n_cells {
            if grid.cut_mask[i] && (surface_l[i] - target_l[i]) > 0.005 {
                unreach_l[i] = true;
            }
            unreachable_mask[i] &= unreach_l[i];
        }
        if let Some(cache) = reachability_cache.as_deref_mut() {
            cache.unreach.insert(unreach_key, (unreach_l, r_rim_l));
        }
    }

    if !evaluated_any {
        return (vec![false; n_cells], 0.0, 0.0);
    }
    (
        unreachable_mask,
        later_min_stepover_mm,
        later_r_rim_contact_max,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_later_op_unreachability(
    later_ops: &[(OperationParams, ToolDefinition)],
    target_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    max_depth: f64,
    r_limit: f64,
    orig_r_inner: Option<f64>,
    r_cut: f64,
    has_outer_clamp: bool,
    interior_target: Option<&[f32]>,
    z_rim_plateau: Option<f64>,
    rim_top_needs_cut: bool,
    reachability_cache: Option<&mut ReachabilityCache>,
    accel: Option<&dyn ComputeAccelerator>,
) -> (Vec<bool>, f64, f64) {
    let adapter = SyncAcceleratorAdapter(accel);
    poll_ready(compute_later_op_unreachability_async(
        later_ops,
        target_z,
        grid,
        blank,
        max_depth,
        r_limit,
        orig_r_inner,
        r_cut,
        has_outer_clamp,
        interior_target,
        z_rim_plateau,
        rim_top_needs_cut,
        reachability_cache,
        Some(&adapter),
    ))
}

// ---------------------------------------------------------------------------
// Internal Geometry & Chain Generators
// ---------------------------------------------------------------------------

fn extract_true_runs(mask: &[bool], min_pts: usize, close_gap_pts: usize) -> Vec<(usize, usize)> {
    let n = mask.len();
    if n == 0 {
        return Vec::new();
    }
    let req_pts = min_pts.max(1);
    let pre_min = if close_gap_pts > 0 {
        req_pts.min(2)
    } else {
        req_pts
    };

    let mut raw_runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if !mask[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i + 1 < n && mask[i + 1] {
            i += 1;
        }
        let end = i;
        if (end - start + 1) >= pre_min {
            raw_runs.push((start, end));
        }
        i += 1;
    }

    if close_gap_pts == 0 || raw_runs.is_empty() {
        return raw_runs;
    }

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_runs.len());
    merged.push(raw_runs[0]);
    for (s, e) in raw_runs.into_iter().skip(1) {
        let last = merged.last_mut().unwrap();
        if s > last.1 && (s - last.1 - 1) <= close_gap_pts {
            last.1 = e;
        } else {
            merged.push((s, e));
        }
    }
    merged
        .into_iter()
        .filter(|&(s, e)| (e - s + 1) >= req_pts)
        .collect()
}

fn chains_to_segments(chains: &[CutChain]) -> Vec<[f32; 6]> {
    let total: usize = chains
        .iter()
        .map(|c| c.points.len().saturating_sub(1))
        .sum();
    let mut segs = Vec::with_capacity(total);
    for ch in chains {
        for w in ch.points.windows(2) {
            segs.push([w[0][0], w[0][1], w[0][2], w[1][0], w[1][1], w[1][2]]);
        }
    }
    segs
}

fn moves_to_cut_plunge_segments(moves: &[ToolpathMove]) -> Vec<[f32; 6]> {
    if moves.len() < 2 {
        return Vec::new();
    }
    let mut segs = Vec::with_capacity(moves.len());
    for w in moves.windows(2) {
        if matches!(w[1].kind, MoveKind::Cut | MoveKind::Plunge) {
            segs.push([
                w[0].x as f32,
                w[0].y as f32,
                w[0].z as f32,
                w[1].x as f32,
                w[1].y as f32,
                w[1].z as f32,
            ]);
        }
    }
    segs
}

fn order_chains_nearest_neighbor(mut chains: Vec<CutChain>) -> Vec<CutChain> {
    let n = chains.len();
    if n <= 2 {
        return chains;
    }
    let mut used = vec![false; n];
    let mut ordered = Vec::with_capacity(n);

    // Start with first chain
    used[0] = true;
    let mut cur_end = *chains[0].points.last().unwrap();
    ordered.push(std::mem::replace(
        &mut chains[0],
        CutChain::new(ChainRole::Finish, Vec::new()),
    ));

    for _ in 1..n {
        let mut best_idx = None;
        let mut best_d2 = f64::INFINITY;
        let mut best_rev = false;
        for (i, ch) in chains.iter().enumerate() {
            if used[i] || ch.points.is_empty() {
                continue;
            }
            let p0 = ch.points[0];
            let d2_fwd = ((p0[0] - cur_end[0]) as f64).powi(2)
                + ((p0[1] - cur_end[1]) as f64).powi(2);
            if d2_fwd < best_d2 {
                best_d2 = d2_fwd;
                best_idx = Some(i);
                best_rev = false;
            }
            if ch.reversible {
                let p1 = *ch.points.last().unwrap();
                let d2_rev = ((p1[0] - cur_end[0]) as f64).powi(2)
                    + ((p1[1] - cur_end[1]) as f64).powi(2);
                if d2_rev < best_d2 {
                    best_d2 = d2_rev;
                    best_idx = Some(i);
                    best_rev = true;
                }
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        used[idx] = true;
        let mut ch = std::mem::replace(
            &mut chains[idx],
            CutChain::new(ChainRole::Finish, Vec::new()),
        );
        if best_rev {
            ch.points.reverse();
        }
        cur_end = *ch.points.last().unwrap();
        ordered.push(ch);
    }

    ordered
}

#[allow(clippy::too_many_arguments)]
fn generate_rim_edge_draft_chains(
    r_tool_edge: f64,
    z_start: f64,
    z_end: f64,
    max_stepdown: f64,
    z_cl_guard: &[f32],
    grid: &CoinGrid,
    reverse_dir: bool,
) -> Vec<CutChain> {
    if r_tool_edge <= 0.25 || (z_start - z_end) <= 1e-4 {
        return Vec::new();
    }
    let ny = grid.ny;
    let nx = grid.nx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;

    let stepdown = max_stepdown.max(0.005);
    let n_steps = (((z_start - z_end) / stepdown).ceil() as usize).max(1);
    let n_seg = 720usize;
    let overlap_rad = 5.0_f64.to_radians();
    let sweep = (if reverse_dir { -1.0 } else { 1.0 }) * (2.0 * PI + overlap_rad);
    let mut cur_angle = 0.0_f64;
    let mut prev_end: Option<[f32; 2]> = None;
    let mut out = Vec::with_capacity(n_steps);

    for m in 1..=n_steps {
        let z_k = z_start - (z_start - z_end) * ((m as f64) / (n_steps as f64));
        let mut pts = Vec::with_capacity(n_seg + 1);
        let mut any_cut = false;
        let mut last_theta = cur_angle;
        for s in 0..=n_seg {
            let th = cur_angle + sweep * ((s as f64) / (n_seg as f64));
            last_theta = th;
            let mut x = (r_tool_edge * th.cos()) as f32;
            let mut y = (r_tool_edge * th.sin()) as f32;
            if s == 0 {
                if let Some(pe) = prev_end {
                    x = pe[0];
                    y = pe[1];
                }
            }
            let z_guard = bilinear_sample(z_cl_guard, ny, nx, x as f64, y as f64, x0, y0, dx);
            let z = z_k.max(z_guard) as f32;
            if (z as f64) < z_start - 1e-4 {
                any_cut = true;
            }
            pts.push([x, y, z]);
        }
        if any_cut {
            let last = *pts.last().unwrap();
            prev_end = Some([last[0], last[1]]);
            cur_angle = last_theta.rem_euclid(2.0 * PI);
            out.push(CutChain {
                role: ChainRole::Chamfer,
                points: pts,
                reversible: false,
                decimate: false,
                priority: 2,
                pass_group: m as i32,
                exempt_stock_prune: true,
                feed_override: None,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn generate_circular_rim_chains(
    r_ring: f64,
    z_interior_surface: &[f32],
    grid: &CoinGrid,
    role: ChainRole,
    rim_spec: Option<&AnalyticalRimSpec>,
    activity_diff_grid: Option<&[f32]>,
    min_diff_threshold: f64,
    start_angle_rad: f64,
    require_below_rim: bool,
    pass_group: i32,
    r_outer_probe_max: Option<f64>,
    reverse_dir: bool,
) -> Vec<CutChain> {
    if r_ring < 0.25 {
        return Vec::new();
    }
    let ny = grid.ny;
    let nx = grid.nx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;

    let chord_target = (dx * 1.5).clamp(0.06, 0.14);
    let n_seg = (((2.0 * PI * r_ring) / chord_target).ceil() as usize).clamp(360, 720);
    let dir_sign = if reverse_dir { -1.0 } else { 1.0 };

    let rim_z_const = rim_spec.map(|spec| {
        let params = extract_tool_profile_params(&spec.tool, spec.radial_allowance);
        evaluate_analytical_rim_cl_scalar(r_ring, spec, &params) as f32
    });

    let mut xs = Vec::with_capacity(n_seg + 1);
    let mut ys = Vec::with_capacity(n_seg + 1);
    let mut cos_t = Vec::with_capacity(n_seg + 1);
    let mut sin_t = Vec::with_capacity(n_seg + 1);
    let mut zs = Vec::with_capacity(n_seg + 1);
    let mut active = Vec::with_capacity(n_seg + 1);

    for k in 0..=n_seg {
        let th = start_angle_rad + dir_sign * (2.0 * PI) * ((k as f64) / (n_seg as f64));
        let ct = th.cos();
        let st = th.sin();
        let x = r_ring * ct;
        let y = r_ring * st;
        let mut z = bilinear_sample(z_interior_surface, ny, nx, x, y, x0, y0, dx) as f32;
        if let Some(zr) = rim_z_const {
            if zr > z {
                z = zr;
            }
        }
        let mut act = z < -1e-4;
        if require_below_rim {
            if let Some(spec) = rim_spec {
                act = act && (z as f64) < (spec.z_rim_cl - 1e-4);
            }
        }
        cos_t.push(ct);
        sin_t.push(st);
        xs.push(x as f32);
        ys.push(y as f32);
        zs.push(z);
        active.push(act);
    }

    let dec_flag = role == ChainRole::PreRelief;
    if let Some(diff_grid) = activity_diff_grid {
        if min_diff_threshold > 0.0 {
            let r_lo = if rim_spec.is_some() {
                (r_ring - dx).max(0.1)
            } else {
                (r_ring - 0.5 * dx).max(0.1)
            };
            let r_hi = if let Some(rmax) = r_outer_probe_max {
                (r_ring + 0.65 * dx).min(rmax)
            } else if rim_spec.is_some() {
                r_ring
            } else {
                r_ring + 0.5 * dx
            };
            let r_mid = 0.5 * (r_lo + r_hi);
            let probes = [r_ring, r_lo, r_mid, r_hi];

            let mut has_work = vec![false; n_seg + 1];
            let mut any_work = false;
            let mut work_count = 0usize;
            for k in 0..=n_seg {
                let mut best_d = -1e9_f64;
                for &rp in &probes {
                    let d = bilinear_sample(
                        diff_grid,
                        ny,
                        nx,
                        rp * cos_t[k],
                        rp * sin_t[k],
                        x0,
                        y0,
                        dx,
                    );
                    if d > best_d {
                        best_d = d;
                    }
                }
                if best_d > min_diff_threshold {
                    has_work[k] = true;
                    if k < n_seg {
                        work_count += 1;
                    }
                    if active[k] {
                        any_work = true;
                    }
                }
            }
            if !any_work {
                return Vec::new();
            }
            let full_ring_frac = if matches!(
                role,
                ChainRole::Finish | ChainRole::RestDetail | ChainRole::PreRelief
            ) {
                0.25
            } else {
                0.78
            };
            let all_active = active.iter().all(|&a| a);
            if all_active && (work_count as f64) / (n_seg as f64) >= full_ring_frac {
                let mut pts: Vec<[f32; 3]> = (0..=n_seg).map(|k| [xs[k], ys[k], zs[k]]).collect();
                if !matches!(role, ChainRole::Face | ChainRole::PreRelief) {
                    enforce_polyline_gouge_safe_with_rim(
                        &mut pts,
                        if rim_spec.is_some() {
                            Some(z_interior_surface)
                        } else {
                            None
                        },
                        z_interior_surface,
                        ny,
                        nx,
                        x0,
                        y0,
                        dx,
                        rim_spec,
                        false,
                    );
                }
                return vec![CutChain {
                    role,
                    points: pts,
                    reversible: false,
                    decimate: dec_flag,
                    priority: 2,
                    pass_group,
                    exempt_stock_prune: false,
                    feed_override: None,
                }];
            }
            for k in 0..=n_seg {
                active[k] = active[k] && has_work[k];
            }
        }
    }

    if !active.iter().any(|&a| a) {
        return Vec::new();
    }
    if active.iter().all(|&a| a) {
        let mut pts: Vec<[f32; 3]> = (0..=n_seg).map(|k| [xs[k], ys[k], zs[k]]).collect();
        if !matches!(role, ChainRole::Face | ChainRole::PreRelief) {
            enforce_polyline_gouge_safe_with_rim(
                &mut pts,
                if rim_spec.is_some() {
                    Some(z_interior_surface)
                } else {
                    None
                },
                z_interior_surface,
                ny,
                nx,
                x0,
                y0,
                dx,
                rim_spec,
                false,
            );
        }
        return vec![CutChain {
            role,
            points: pts,
            reversible: false,
            decimate: dec_flag,
            priority: 2,
            pass_group,
            exempt_stock_prune: false,
            feed_override: None,
        }];
    }

    // Periodic arc extraction across n_seg points
    let shift = (0..n_seg).find(|&k| !active[k]).unwrap_or(0);
    let mut act_rot = Vec::with_capacity(n_seg);
    let mut xs_rot = Vec::with_capacity(n_seg);
    let mut ys_rot = Vec::with_capacity(n_seg);
    let mut zs_rot = Vec::with_capacity(n_seg);
    for k in 0..n_seg {
        let src = (k + shift) % n_seg;
        act_rot.push(active[src]);
        xs_rot.push(xs[src]);
        ys_rot.push(ys[src]);
        zs_rot.push(zs[src]);
    }

    let min_arc_len = (6.0 * chord_target).max(0.80);
    let min_arc_pts = (((min_arc_len / chord_target.max(1e-5)).ceil() as usize) + 1).max(8);
    let mut chains = Vec::new();
    for (s_idx, e_idx) in extract_true_runs(&act_rot, min_arc_pts, 6) {
        if e_idx <= s_idx {
            continue;
        }
        let mut pts: Vec<[f32; 3]> = (s_idx..=e_idx)
            .map(|k| [xs_rot[k], ys_rot[k], zs_rot[k]])
            .collect();
        if !matches!(role, ChainRole::Face | ChainRole::PreRelief) {
            enforce_polyline_gouge_safe_with_rim(
                &mut pts,
                if rim_spec.is_some() {
                    Some(z_interior_surface)
                } else {
                    None
                },
                z_interior_surface,
                ny,
                nx,
                x0,
                y0,
                dx,
                rim_spec,
                false,
            );
        }
        chains.push(CutChain {
            role,
            points: pts,
            reversible: true,
            decimate: dec_flag,
            priority: 2,
            pass_group,
            exempt_stock_prune: false,
            feed_override: None,
        });
    }
    chains
}

#[allow(clippy::too_many_arguments)]
fn generate_scanline_chains(
    z_cut_surface: &[f32],
    active_mask_grid: &[bool],
    grid: &CoinGrid,
    stepover: f64,
    angle_deg: f64,
    role: ChainRole,
    r_limit: f64,
    zig_zag: bool,
    rim_spec: Option<&AnalyticalRimSpec>,
    z_cl_guard: Option<&[f32]>,
    pass_group: i32,
    reverse_dir: bool,
    z_cl_interior_guard: Option<&[f32]>,
    rim_top_needs_cut: bool,
) -> Vec<CutChain> {
    if r_limit <= 0.15 {
        return Vec::new();
    }
    let ang = angle_deg.to_radians();
    let ca = ang.cos();
    let sa = ang.sin();
    let ny = grid.ny;
    let nx = grid.nx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    let sample_ds = dx.clamp(0.02, 0.10);

    let min_run_len = (2.2 * sample_ds)
        .max(stepover.min(0.15))
        .max(if role == ChainRole::RestDetail {
            0.12
        } else {
            0.0
        });
    let min_pts = (((min_run_len / sample_ds.max(1e-5)).ceil() as usize) + 1).max(2);

    let n_lines = (((2.0 * r_limit) / stepover.max(1e-4)).floor() as usize) + 1;
    let v_start = -r_limit + 0.25 * stepover;
    let v_end = r_limit - 0.25 * stepover;
    let mut v_coords: Vec<f64> = if n_lines <= 1 {
        vec![0.0]
    } else {
        (0..n_lines)
            .map(|k| v_start + (v_end - v_start) * ((k as f64) / ((n_lines - 1) as f64)))
            .collect()
    };
    if reverse_dir {
        v_coords.reverse();
    }

    let guard_grid = z_cl_guard.unwrap_or(z_cut_surface);
    let rim_params = rim_spec.map(|s| extract_tool_profile_params(&s.tool, s.radial_allowance));

    let mut chains = Vec::new();
    let mut flip = reverse_dir;

    for v in v_coords {
        if v.abs() >= r_limit - 1e-4 {
            continue;
        }
        let half_u = (r_limit * r_limit - v * v).max(0.0).sqrt();
        if 2.0 * half_u < min_run_len {
            continue;
        }
        let n_u = (((2.0 * half_u) / sample_ds).ceil() as usize + 1).max(2);
        let rev_u = (zig_zag && flip) || (!zig_zag && reverse_dir);
        flip = !flip;

        let mut u_vals = Vec::with_capacity(n_u);
        let mut xs = Vec::with_capacity(n_u);
        let mut ys = Vec::with_capacity(n_u);
        let mut active = Vec::with_capacity(n_u);
        let mut any_active = false;

        for k in 0..n_u {
            let frac = (k as f64) / ((n_u - 1) as f64);
            let u = if rev_u {
                half_u - 2.0 * half_u * frac
            } else {
                -half_u + 2.0 * half_u * frac
            };
            let x = u * ca - v * sa;
            let y = u * sa + v * ca;
            let jj = (((x - x0) / dx).round() as isize).clamp(0, (nx as isize) - 1) as usize;
            let ii = (((y - y0) / dx).round() as isize).clamp(0, (ny as isize) - 1) as usize;
            let act = active_mask_grid[ii * nx + jj];
            if act {
                any_active = true;
            }
            u_vals.push(u);
            xs.push(x);
            ys.push(y);
            active.push(act);
        }

        if !any_active {
            continue;
        }
        let runs = extract_true_runs(&active, min_pts, 1);
        if runs.is_empty() {
            continue;
        }

        for (s_idx, e_idx) in runs {
            if e_idx <= s_idx {
                continue;
            }
            if (u_vals[e_idx] - u_vals[s_idx]).abs() < min_run_len - 1e-5 {
                continue;
            }
            let mut pts = Vec::with_capacity(e_idx - s_idx + 1);
            for k in s_idx..=e_idx {
                let x = xs[k];
                let y = ys[k];
                let mut z = bilinear_sample(z_cut_surface, ny, nx, x, y, x0, y0, dx);
                if let (Some(spec), Some(rp)) = (rim_spec, rim_params.as_ref()) {
                    let zr = evaluate_analytical_rim_cl_scalar(x.hypot(y), spec, rp);
                    if zr > z {
                        z = zr;
                    }
                }
                pts.push([x as f32, y as f32, z as f32]);
            }
            enforce_polyline_gouge_safe_with_rim(
                &mut pts,
                z_cl_interior_guard,
                guard_grid,
                ny,
                nx,
                x0,
                y0,
                dx,
                rim_spec,
                rim_top_needs_cut,
            );
            chains.push(CutChain {
                role,
                points: pts,
                reversible: true,
                decimate: true,
                priority: 0,
                pass_group,
                exempt_stock_prune: false,
                feed_override: None,
            });
        }
    }

    chains
}

#[allow(clippy::too_many_arguments)]
fn build_flat_ring_chain(
    r_ring: f64,
    z_val: f64,
    grid: &CoinGrid,
    reverse_dir: bool,
    pass_group: i32,
    overlap_deg: f64,
    start_angle_rad: f64,
) -> Option<CutChain> {
    if r_ring < 0.02 {
        return None;
    }
    let chord_target = (grid.dx * 1.5).clamp(0.06, 0.14);
    let n_seg = (((2.0 * PI * r_ring) / chord_target).ceil() as usize).clamp(72, 720);
    let total_ang = 2.0 * PI + overlap_deg.max(0.0).to_radians();
    let n_pts = (((n_seg as f64) * (total_ang / (2.0 * PI))).round() as usize).max(n_seg);
    let dir_sign = if reverse_dir { -1.0 } else { 1.0 };
    let zf = z_val as f32;
    let mut pts = Vec::with_capacity(n_pts + 1);
    for k in 0..=n_pts {
        let th = start_angle_rad + dir_sign * total_ang * ((k as f64) / (n_pts as f64));
        pts.push([(r_ring * th.cos()) as f32, (r_ring * th.sin()) as f32, zf]);
    }
    Some(CutChain {
        role: ChainRole::Face,
        points: pts,
        reversible: false,
        decimate: false,
        priority: 2,
        pass_group,
        exempt_stock_prune: true,
        feed_override: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_flat_spiral_chain(
    r_start: f64,
    r_end: f64,
    stepover: f64,
    z_val: f64,
    grid: &CoinGrid,
    outside_in: bool,
    reverse_dir: bool,
    pass_group: i32,
    include_outer_ring: bool,
    start_angle_rad: f64,
) -> Option<CutChain> {
    let r_s = r_start.max(0.0);
    let r_e = r_end.max(r_s);
    if r_e <= 0.02 {
        return None;
    }
    if (r_e - r_s) <= 1e-4 {
        return build_flat_ring_chain(r_e, z_val, grid, reverse_dir, pass_group, 15.0, start_angle_rad);
    }

    let b = stepover.max(1e-4) / (2.0 * PI);
    let theta_start = r_s / b;
    let theta_end = r_e / b;
    let sample_ds = grid.dx.clamp(0.03, 0.12);
    let min_r = (0.25 * stepover).max(0.05);

    let mut r_list = Vec::new();
    let mut th_list = Vec::new();
    r_list.push(r_s);
    th_list.push(theta_start);
    let mut th = theta_start;
    while th < theta_end {
        let r_curr = (b * th).max(min_r);
        let d_th = (sample_ds / r_curr).min(0.15);
        th = (th + d_th).min(theta_end);
        r_list.push(b * th);
        th_list.push(th);
    }

    if include_outer_ring && r_e > 0.02 {
        let chord_target = (grid.dx * 1.5).clamp(0.06, 0.14);
        let n_close = (((2.0 * PI * r_e) / chord_target).ceil() as usize).clamp(48, 720);
        for k in 1..=n_close {
            let th_c = theta_end + (2.0 * PI) * ((k as f64) / (n_close as f64));
            r_list.push(r_e);
            th_list.push(th_c);
        }
    }

    if outside_in {
        r_list.reverse();
        th_list.reverse();
    }

    let ang_sign = if reverse_dir { -1.0 } else { 1.0 };
    let zf = z_val as f32;
    let mut pts = Vec::with_capacity(r_list.len());
    for i in 0..r_list.len() {
        let ang = start_angle_rad + ang_sign * th_list[i];
        let r = r_list[i];
        pts.push([(r * ang.cos()) as f32, (r * ang.sin()) as f32, zf]);
    }

    Some(CutChain {
        role: ChainRole::Face,
        points: pts,
        reversible: false,
        decimate: true,
        priority: 1,
        pass_group,
        exempt_stock_prune: true,
        feed_override: None,
    })
}

fn generate_spiral_chains(
    z_cl: &[f32],
    active_mask_grid: Option<&[bool]>,
    grid: &CoinGrid,
    stepover: f64,
    outside_in: bool,
    r_limit: f64,
    role: ChainRole,
    rim_spec: Option<&AnalyticalRimSpec>,
    z_cl_guard: Option<&[f32]>,
    pass_group: i32,
    reverse_dir: bool,
    z_cl_interior_guard: Option<&[f32]>,
    rim_top_needs_cut: bool,
) -> Vec<CutChain> {
    if r_limit <= 0.15 {
        return Vec::new();
    }
    let b = stepover.max(1e-4) / (2.0 * PI);
    let theta_max = r_limit / b.max(1e-6);
    let sample_ds = grid.dx.clamp(0.02, 0.10);
    let min_r = 0.25 * stepover;

    let mut thetas = Vec::new();
    thetas.push(0.0_f64);
    let mut th = 0.0_f64;
    while th < theta_max {
        let r_curr = (b * th).max(min_r);
        let d_th = (sample_ds / r_curr).min(0.25);
        th = (th + d_th).min(theta_max);
        thetas.push(th);
    }
    if outside_in {
        thetas.reverse();
    }

    let ny = grid.ny;
    let nx = grid.nx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    let ang_sign = if reverse_dir { -1.0 } else { 1.0 };
    let guard_grid = z_cl_guard.unwrap_or(z_cl);
    let rim_params = rim_spec.map(|s| extract_tool_profile_params(&s.tool, s.radial_allowance));

    let mut all_pts = Vec::with_capacity(thetas.len());
    for &t in &thetas {
        let r = b * t;
        let a = ang_sign * t;
        let x = r * a.cos();
        let y = r * a.sin();
        let mut z = bilinear_sample(z_cl, ny, nx, x, y, x0, y0, dx);
        if let (Some(spec), Some(rp)) = (rim_spec, rim_params.as_ref()) {
            let zr = evaluate_analytical_rim_cl_scalar(r, spec, rp);
            if zr > z {
                z = zr;
            }
        }
        all_pts.push([x as f32, y as f32, z as f32]);
    }

    if active_mask_grid.is_none() {
        enforce_polyline_gouge_safe_with_rim(
            &mut all_pts,
            z_cl_interior_guard,
            guard_grid,
            ny,
            nx,
            x0,
            y0,
            dx,
            rim_spec,
            rim_top_needs_cut,
        );
        let exempt = all_pts.len() >= 500;
        return vec![CutChain {
            role,
            points: all_pts,
            reversible: false,
            decimate: true,
            priority: 1,
            pass_group,
            exempt_stock_prune: exempt,
            feed_override: None,
        }];
    }

    let mask_grid = active_mask_grid.unwrap();
    let min_run_len = (1.8 * sample_ds).max((0.45 * stepover).min(0.14));
    let min_pts = (((min_run_len / sample_ds.max(1e-5)).ceil() as usize) + 1).max(2);

    let active: Vec<bool> = all_pts
        .iter()
        .map(|pt| {
            let jj = (((pt[0] as f64 - x0) / dx).round() as isize).clamp(0, (nx as isize) - 1)
                as usize;
            let ii = (((pt[1] as f64 - y0) / dx).round() as isize).clamp(0, (ny as isize) - 1)
                as usize;
            mask_grid[ii * nx + jj]
        })
        .collect();

    let mut chains = Vec::new();
    for (s_idx, e_idx) in extract_true_runs(&active, min_pts, 1) {
        if e_idx <= s_idx {
            continue;
        }
        let mut pts = all_pts[s_idx..=e_idx].to_vec();
        enforce_polyline_gouge_safe_with_rim(
            &mut pts,
            z_cl_interior_guard,
            guard_grid,
            ny,
            nx,
            x0,
            y0,
            dx,
            rim_spec,
            rim_top_needs_cut,
        );
        chains.push(CutChain {
            role,
            points: pts,
            reversible: false,
            decimate: true,
            priority: 0,
            pass_group,
            exempt_stock_prune: false,
            feed_override: None,
        });
    }
    chains
}

#[allow(clippy::too_many_arguments)]
async fn generate_smart_prerelief_passes_async(
    z_cl: &[f32],
    contact_initial: &[f32],
    planning_stock: &mut [f32],
    phys_kernel: &ToolKernel,
    tool: &ToolDefinition,
    grid: &CoinGrid,
    op: &OperationParams,
    r_limit: f64,
    z_cl_interior: Option<&[f32]>,
    rim_spec: Option<&AnalyticalRimSpec>,
    r_rim_contact: Option<f64>,
    reverse_dir: bool,
    rim_top_needs_cut: bool,
    accel: Option<&dyn AsyncComputeAccelerator>,
) -> (Vec<CutChain>, i32) {
    let n_cells = grid.ny * grid.nx;
    let max_doc = op.max_stepdown.max(0.01);
    let mut max_excess = 0.0_f64;
    for i in 0..n_cells {
        if grid.cut_mask[i] {
            let ex = (contact_initial[i] - z_cl[i]) as f64;
            if ex > max_excess {
                max_excess = ex;
            }
        }
    }
    if max_excess <= max_doc * 1.15 {
        return (Vec::new(), 0);
    }

    let n_passes = ((max_excess / max_doc).ceil() as usize).saturating_sub(1).clamp(1, 24);
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    let phys_params = extract_tool_profile_params(tool, 0.0);
    let pre_stepover = (op.stepover * 1.6).max(0.12).min(0.45 * tool.diameter.max(0.25));
    let mut all_pre = Vec::new();
    let mut pass_count = 0i32;

    for p in 0..n_passes {
        let contact_now = compute_surface_contact_z_with_accel_async(
            planning_stock,
            grid.ny,
            grid.nx,
            &phys_kernel.di,
            &phys_kernel.dj,
            &phys_kernel.dz,
            accel,
        )
        .await;
        let mut z_cut_pass = vec![0.0_f32; n_cells];
        let mut mask_pass = vec![false; n_cells];
        let mut any_excess = false;
        for i in 0..n_cells {
            let ex = (contact_now[i] - z_cl[i]) as f64;
            let z_p = ((contact_now[i] as f64) - max_doc).max(z_cl[i] as f64);
            z_cut_pass[i] = z_p as f32;
            if grid.cut_mask[i] && ex > max_doc * 1.15 {
                mask_pass[i] = true;
                any_excess = true;
            }
        }
        if !any_excess {
            break;
        }

        let r_scan = if let (Some(_), Some(r_rc)) = (rim_spec, r_rim_contact) {
            if !rim_top_needs_cut {
                r_rc
            } else {
                r_limit
            }
        } else {
            r_limit
        };
        let ang = (op.raster_angle_deg + 90.0 * ((p % 2) as f64)) % 180.0;
        let pass_chains = generate_scanline_chains(
            &z_cut_pass,
            &mask_pass,
            grid,
            pre_stepover,
            ang,
            ChainRole::PreRelief,
            r_scan,
            true,
            rim_spec,
            Some(z_cl),
            -(n_passes as i32) + (p as i32),
            reverse_dir,
            z_cl_interior,
            rim_top_needs_cut,
        );
        if pass_chains.is_empty() {
            break;
        }
        let segs = chains_to_segments(&pass_chains);
        if !segs.is_empty() {
            stamp_toolpath_into_stock_with_accel_async(
                planning_stock,
                grid.ny,
                grid.nx,
                &segs,
                x0,
                y0,
                dx,
                &phys_params,
                accel,
            )
            .await;
        }
        all_pre.extend(pass_chains);
        pass_count += 1;
    }

    (all_pre, pass_count)
}

fn dilate_bool_mask(mask: &[bool], ny: usize, nx: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return mask.to_vec();
    }
    let f_in: Vec<f32> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let f_out = van_herk_box_max_2d(&f_in, ny, nx, radius);
    f_out.into_iter().map(|v| v > 0.5).collect()
}

fn percentile_90(vals: &mut [f32]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = (((vals.len() - 1) as f64) * 0.90).round() as usize;
    vals[idx.min(vals.len() - 1)] as f64
}

// ---------------------------------------------------------------------------
// 2. All 6 CAM Strategies in `plan_operation`
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Parametric Curve Strategy
// ---------------------------------------------------------------------------

fn tool_effective_radius_at_depth(tool: &ToolDefinition, depth_h: f64) -> f64 {
    let r_shank = (0.5 * tool.diameter).max(0.01);
    let h = depth_h.max(0.0);
    match tool.tool_type {
        ToolType::Flat => r_shank,
        ToolType::Ball => {
            if h >= r_shank {
                r_shank
            } else {
                (2.0 * r_shank * h - h * h)
                    .max(0.0)
                    .sqrt()
                    .max(0.05 * r_shank)
            }
        }
        ToolType::VEngrave | ToolType::DiamondDrag => {
            let r_tip = (0.5 * tool.tip_diameter).min(r_shank);
            let half_ang = (0.5 * tool.included_angle_deg).max(0.5).to_radians();
            (r_tip + h * half_ang.tan()).min(r_shank).max(0.01)
        }
        ToolType::TaperedBall => {
            let r_ball = (0.5 * tool.tip_diameter).max(0.01).min(r_shank);
            let half_ang = (0.5 * tool.included_angle_deg).max(0.5).to_radians();
            let z_trans = r_ball * (1.0 - half_ang.sin());
            let r_trans = r_ball * half_ang.cos();
            if h <= z_trans {
                (2.0 * r_ball * h - h * h)
                    .max(0.0)
                    .sqrt()
                    .max(0.05 * r_ball)
            } else {
                (r_trans + (h - z_trans) * half_ang.tan()).min(r_shank)
            }
        }
    }
}

fn parametric_point_inside(x: f64, y: f64, r_bound: f64, op: &OperationParams) -> bool {
    if x.hypot(y) > r_bound + 1e-6 {
        return false;
    }
    if op.area_mask_enabled {
        match op.area_mask_mode {
            AreaMaskMode::Cartesian => {
                if !point_in_cartesian_area_mask(
                    x,
                    y,
                    op.area_mask_x_min,
                    op.area_mask_x_max,
                    op.area_mask_y_min,
                    op.area_mask_y_max,
                ) {
                    return false;
                }
            }
            AreaMaskMode::Polar => {
                if !point_in_polar_area_mask(
                    x,
                    y,
                    op.area_mask_r_min,
                    op.area_mask_r_max,
                    op.area_mask_angle_min_deg,
                    op.area_mask_angle_max_deg,
                ) {
                    return false;
                }
            }
        }
    }
    true
}

fn lerp_pt3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

fn clip_parametric_polyline(
    poly: &[[f64; 3]],
    r_bound: f64,
    op: &OperationParams,
) -> Vec<Vec<[f64; 3]>> {
    if poly.len() < 2 {
        return Vec::new();
    }
    let mut out: Vec<Vec<[f64; 3]>> = Vec::new();
    let mut cur: Vec<[f64; 3]> = Vec::new();

    let flush = |cur: &mut Vec<[f64; 3]>, out: &mut Vec<Vec<[f64; 3]>>| {
        if cur.len() >= 2 {
            out.push(std::mem::take(cur));
        } else {
            cur.clear();
        }
    };

    let process_seg = |p0: [f64; 3], p1: [f64; 3], cur: &mut Vec<[f64; 3]>, out: &mut Vec<Vec<[f64; 3]>>| {
        let in0 = parametric_point_inside(p0[0], p0[1], r_bound, op);
        let in1 = parametric_point_inside(p1[0], p1[1], r_bound, op);
        match (in0, in1) {
            (true, true) => {
                if cur.is_empty() {
                    cur.push(p0);
                }
                cur.push(p1);
            }
            (true, false) => {
                if cur.is_empty() {
                    cur.push(p0);
                }
                let mut lo = 0.0_f64;
                let mut hi = 1.0_f64;
                for _ in 0..12 {
                    let mid = 0.5 * (lo + hi);
                    let pm = lerp_pt3(p0, p1, mid);
                    if parametric_point_inside(pm[0], pm[1], r_bound, op) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let p_exit = lerp_pt3(p0, p1, lo);
                if (p_exit[0] - p0[0]).hypot(p_exit[1] - p0[1]) > 1e-6 {
                    cur.push(p_exit);
                }
                flush(cur, out);
            }
            (false, true) => {
                flush(cur, out);
                let mut lo = 0.0_f64;
                let mut hi = 1.0_f64;
                for _ in 0..12 {
                    let mid = 0.5 * (lo + hi);
                    let pm = lerp_pt3(p0, p1, mid);
                    if parametric_point_inside(pm[0], pm[1], r_bound, op) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let p_enter = lerp_pt3(p0, p1, hi);
                cur.push(p_enter);
                if (p1[0] - p_enter[0]).hypot(p1[1] - p_enter[1]) > 1e-6 {
                    cur.push(p1);
                }
            }
            (false, false) => {
                flush(cur, out);
            }
        }
    };

    for w in poly.windows(2) {
        let p0 = w[0];
        let p1 = w[1];
        let in0 = parametric_point_inside(p0[0], p0[1], r_bound, op);
        let in1 = parametric_point_inside(p1[0], p1[1], r_bound, op);
        if !in0 && !in1 {
            let pm = lerp_pt3(p0, p1, 0.5);
            if parametric_point_inside(pm[0], pm[1], r_bound, op) {
                process_seg(p0, pm, &mut cur, &mut out);
                process_seg(pm, p1, &mut cur, &mut out);
            } else {
                flush(&mut cur, &mut out);
            }
        } else {
            process_seg(p0, p1, &mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

#[allow(clippy::too_many_arguments)]
fn plan_parametric_curve_moves(
    op: &OperationParams,
    tool: &ToolDefinition,
    target_z: &[f32],
    initial_stock: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    eff_face_depth: f64,
    phys_params: &ToolProfileParams,
) -> (Vec<ToolpathMove>, usize, f64, Vec<String>) {
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    let r_mm = grid.cut_radius().max(0.5);
    let safe_z = blank.safe_z;
    let mut warnings: Vec<String> = Vec::new();

    // 1. Acquire raw curves in [x_mm, y_mm, z_val]
    let raw_curves: Vec<Vec<[f64; 3]>> = if op.parametric_mode.eq_ignore_ascii_case("script") {
        match &op.parametric_script_curves {
            Some(curves) if !curves.is_empty() => curves
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|&[a, b, z]| {
                            crate::funcexpr::convert_parametric_point(
                                a,
                                b,
                                z,
                                &op.parametric_coord_mode,
                                &op.parametric_units,
                                r_mm,
                            )
                        })
                        .collect()
                })
                .collect(),
            _ => {
                warnings.push("Parametric script mode has no evaluated curves.".to_string());
                return (Vec::new(), 0, 0.0, warnings);
            }
        }
    } else {
        let pnames: Vec<String> = op
            .parametric_params
            .iter()
            .map(|p| p.name.clone())
            .collect();
        let pvals: Vec<f64> = op.parametric_params.iter().map(|p| p.value).collect();
        match crate::funcexpr::eval_parametric_curves(
            &op.parametric_expr_a,
            &op.parametric_expr_b,
            &op.parametric_expr_z,
            &pnames,
            &pvals,
            op.parametric_t_min,
            op.parametric_t_max,
            op.parametric_curve_count.max(1),
            &op.parametric_coord_mode,
            &op.parametric_units,
            r_mm,
            op.parametric_chord_tol_mm,
            op.parametric_max_points,
        ) {
            Ok(res) => {
                if res.truncated {
                    warnings.push(format!(
                        "Parametric curve point cap ({}) reached; curve preview/toolpath truncated.",
                        op.parametric_max_points
                    ));
                }
                res.curves
            }
            Err(errs) => {
                for e in errs {
                    warnings.push(format!("Parametric expression error: {e}"));
                }
                return (Vec::new(), 0, 0.0, warnings);
            }
        }
    };

    // 2. Map Z and split at non-cutting gaps
    let is_relief_ref = op.parametric_z_ref.eq_ignore_ascii_case("relief");
    let is_raw_mm = op.parametric_z_mode.eq_ignore_ascii_case("raw_mm");
    let eff_max_depth = op
        .parametric_max_depth_mm
        .unwrap_or(op.max_stepdown)
        .max(1e-4);

    let mut cut_polylines: Vec<Vec<[f64; 3]>> = Vec::new();
    for curve in &raw_curves {
        let mut seg: Vec<[f64; 3]> = Vec::new();
        for &[x, y, z_val] in curve {
            if !(x.is_finite() && y.is_finite() && z_val.is_finite()) {
                if seg.len() >= 2 {
                    cut_polylines.push(std::mem::take(&mut seg));
                } else {
                    seg.clear();
                }
                continue;
            }
            let is_gap = if is_raw_mm {
                z_val > 1e-6
            } else {
                z_val <= 1e-6
            };
            if is_gap {
                if seg.len() >= 2 {
                    cut_polylines.push(std::mem::take(&mut seg));
                } else {
                    seg.clear();
                }
                continue;
            }
            let z_ref = if is_relief_ref {
                bilinear_sample(target_z, grid.ny, grid.nx, x, y, x0, y0, dx)
            } else {
                -eff_face_depth
            };
            let z_target = if is_raw_mm {
                z_ref + z_val
            } else {
                z_ref - z_val.clamp(0.0, 1.0) * eff_max_depth
            };
            seg.push([x, y, z_target]);
        }
        if seg.len() >= 2 {
            cut_polylines.push(seg);
        }
    }

    // 3. Clip/split against machinable radius (or outer blank radius) + active area mask
    let r_bound = if op.parametric_clip_boundary {
        grid.cut_radius()
    } else {
        grid.blank_radius()
    };
    let mut clipped_polylines: Vec<Vec<[f64; 3]>> = Vec::new();
    for poly in &cut_polylines {
        clipped_polylines.extend(clip_parametric_polyline(poly, r_bound, op));
    }

    if clipped_polylines.is_empty() {
        return (Vec::new(), 0, 0.0, warnings);
    }

    // 4. Progressive Z stepdown, closed-loop ramp-down, linear ramp entry, radial engagement check
    let mut sim_stock = initial_stock.to_vec();
    let mut moves: Vec<ToolpathMove> = Vec::new();
    let mut overload_segment_count: usize = 0;
    let mut max_radial_engagement_mm: f64 = 0.0;

    let max_sd = op.max_stepdown.max(0.005);
    let closed_tol = 0.05_f64.max(2.0 * op.parametric_chord_tol_mm.max(1e-4));
    let stepover_limit = op.stepover.max(1e-4) * 1.05;
    let throttle_mode = !op.parametric_radial_check_mode.eq_ignore_ascii_case("warn");
    let ramp_feed = op.feed_z.min(op.feed_xy).max(1.0);

    let eval_radial_engagement = |stock: &[f32], p0: [f64; 3], p1: [f64; 3]| -> f64 {
        let sdx = p1[0] - p0[0];
        let sdy = p1[1] - p0[1];
        let seg_len = sdx.hypot(sdy);
        if seg_len <= 1e-7 {
            return 0.0;
        }
        let nx_perp = -sdy / seg_len;
        let ny_perp = sdx / seg_len;
        let mx = 0.5 * (p0[0] + p1[0]);
        let my = 0.5 * (p0[1] + p1[1]);
        let mz = 0.5 * (p0[2] + p1[2]);
        let z_stk_mid = bilinear_sample(stock, grid.ny, grid.nx, mx, my, x0, y0, dx);
        let cut_h = (z_stk_mid - mz).max(0.0);
        if cut_h <= 1e-5 {
            return 0.0;
        }
        let r_eff = tool_effective_radius_at_depth(tool, cut_h);
        const K_SAMPLES: usize = 9;
        let mut engaged = 0usize;
        for s in 0..K_SAMPLES {
            let frac = -1.0 + 2.0 * (s as f64) / ((K_SAMPLES - 1) as f64);
            let sx = mx + nx_perp * (frac * r_eff);
            let sy = my + ny_perp * (frac * r_eff);
            let sz = bilinear_sample(stock, grid.ny, grid.nx, sx, sy, x0, y0, dx);
            if sz > mz + 1e-4 {
                engaged += 1;
            }
        }
        (engaged as f64 / K_SAMPLES as f64) * (2.0 * r_eff)
    };

    let push_checked_cut = |moves: &mut Vec<ToolpathMove>,
                            pass_segs: &mut Vec<[f32; 6]>,
                            stock: &[f32],
                            p0: [f64; 3],
                            p1: [f64; 3],
                            overload_cnt: &mut usize,
                            max_eng: &mut f64,
                            feed_cap: Option<f64>| {
        let eng = eval_radial_engagement(stock, p0, p1);
        if eng > *max_eng {
            *max_eng = eng;
        }
        let (role, mut feed_ov) = if eng > stepover_limit {
            *overload_cnt += 1;
            let ov = if throttle_mode {
                let scale = (op.stepover.max(1e-4) / eng).clamp(0.25, 1.0);
                Some(op.feed_xy * scale)
            } else {
                None
            };
            (ChainRole::Overload, ov)
        } else {
            (ChainRole::Finish, None)
        };
        if let Some(fc) = feed_cap {
            feed_ov = Some(feed_ov.map_or(fc, |f| f.min(fc)));
        }
        moves.push(ToolpathMove::with_feed(
            MoveKind::Cut,
            p1[0],
            p1[1],
            p1[2],
            role,
            feed_ov,
        ));
        pass_segs.push([
            p0[0] as f32,
            p0[1] as f32,
            p0[2] as f32,
            p1[0] as f32,
            p1[1] as f32,
            p1[2] as f32,
        ]);
    };

    for poly in &clipped_polylines {
        if poly.len() < 2 {
            continue;
        }
        let n_pts = poly.len();
        let is_closed = n_pts >= 3
            && (poly[0][0] - poly[n_pts - 1][0]).hypot(poly[0][1] - poly[n_pts - 1][1])
                <= closed_tol;

        let z_stock_pts: Vec<f64> = poly
            .iter()
            .map(|p| bilinear_sample(&sim_stock, grid.ny, grid.nx, p[0], p[1], x0, y0, dx))
            .collect();

        let mut max_cut = 0.0_f64;
        for (i, p) in poly.iter().enumerate() {
            let c = z_stock_pts[i] - p[2];
            if c > max_cut {
                max_cut = c;
            }
        }
        if max_cut <= 1e-5 {
            continue;
        }

        let n_passes = (max_cut / max_sd).ceil().max(1.0) as usize;
        let dz_pass = max_cut / (n_passes as f64);

        // Precompute cumulative XY arc lengths for linear ramp entry
        let mut cum_len = vec![0.0_f64; n_pts];
        for i in 1..n_pts {
            cum_len[i] = cum_len[i - 1]
                + (poly[i][0] - poly[i - 1][0]).hypot(poly[i][1] - poly[i - 1][1]);
        }
        let total_len = cum_len[n_pts - 1];
        let ramp_len = (2.0 * dz_pass).clamp(0.2, 2.0).min(total_len);

        let mut prev_pass_z: Vec<f64> = z_stock_pts.clone();

        for pass in 1..=n_passes {
            let pass_z: Vec<f64> = (0..n_pts)
                .map(|i| (z_stock_pts[i] - (pass as f64) * dz_pass).max(poly[i][2]))
                .collect();
            let mut pass_segs: Vec<[f32; 6]> = Vec::with_capacity(n_pts + 8);

            let stay_down = pass > 1 && is_closed;
            if !stay_down {
                // Retract / rapid to start XY
                if let Some(last) = moves.last() {
                    if last.z < safe_z - 1e-4 {
                        moves.push(ToolpathMove::new(
                            MoveKind::Rapid,
                            last.x,
                            last.y,
                            safe_z,
                            ChainRole::Finish,
                        ));
                    }
                }
                moves.push(ToolpathMove::new(
                    MoveKind::Rapid,
                    poly[0][0],
                    poly[0][1],
                    safe_z,
                    ChainRole::Finish,
                ));
                let z_start_surf = prev_pass_z[0];
                let z_approach = (z_start_surf + 0.5).min(safe_z);
                if z_approach < safe_z - 1e-4 {
                    moves.push(ToolpathMove::new(
                        MoveKind::Rapid,
                        poly[0][0],
                        poly[0][1],
                        z_approach,
                        ChainRole::Finish,
                    ));
                }

                if ramp_len >= 0.05 && !is_closed {
                    // Plunge to surface, linear ramp forward along curve to ramp_len, then return to start at pass_z
                    moves.push(ToolpathMove::new(
                        MoveKind::Plunge,
                        poly[0][0],
                        poly[0][1],
                        z_start_surf,
                        ChainRole::Finish,
                    ));
                    let mut ramp_pts: Vec<[f64; 3]> = vec![[poly[0][0], poly[0][1], z_start_surf]];
                    let mut prev_pt = ramp_pts[0];
                    for i in 1..n_pts {
                        let d_prev = cum_len[i - 1];
                        let d_cur = cum_len[i];
                        if d_cur <= ramp_len + 1e-9 {
                            let frac = (d_cur / ramp_len).clamp(0.0, 1.0);
                            let z_r = prev_pass_z[i] + frac * (pass_z[i] - prev_pass_z[i]);
                            let cur_pt = [poly[i][0], poly[i][1], z_r];
                            push_checked_cut(
                                &mut moves,
                                &mut pass_segs,
                                &sim_stock,
                                prev_pt,
                                cur_pt,
                                &mut overload_segment_count,
                                &mut max_radial_engagement_mm,
                                Some(ramp_feed),
                            );
                            ramp_pts.push([poly[i][0], poly[i][1], pass_z[i]]);
                            prev_pt = cur_pt;
                        } else {
                            let seg_l = (d_cur - d_prev).max(1e-9);
                            let alpha = ((ramp_len - d_prev) / seg_l).clamp(0.0, 1.0);
                            let rx = poly[i - 1][0] + alpha * (poly[i][0] - poly[i - 1][0]);
                            let ry = poly[i - 1][1] + alpha * (poly[i][1] - poly[i - 1][1]);
                            let rz = pass_z[i - 1] + alpha * (pass_z[i] - pass_z[i - 1]);
                            let cur_pt = [rx, ry, rz];
                            push_checked_cut(
                                &mut moves,
                                &mut pass_segs,
                                &sim_stock,
                                prev_pt,
                                cur_pt,
                                &mut overload_segment_count,
                                &mut max_radial_engagement_mm,
                                Some(ramp_feed),
                            );
                            ramp_pts.push(cur_pt);
                            prev_pt = cur_pt;
                            break;
                        }
                    }
                    // Return back to poly[0] at pass_z so the entry section reaches full depth
                    for idx in (0..ramp_pts.len().saturating_sub(1)).rev() {
                        let target_pt = if idx == 0 {
                            [poly[0][0], poly[0][1], pass_z[0]]
                        } else {
                            ramp_pts[idx]
                        };
                        push_checked_cut(
                            &mut moves,
                            &mut pass_segs,
                            &sim_stock,
                            prev_pt,
                            target_pt,
                            &mut overload_segment_count,
                            &mut max_radial_engagement_mm,
                            None,
                        );
                        prev_pt = target_pt;
                    }
                } else if ramp_len >= 0.05 && is_closed {
                    // Closed loop pass 1: plunge to surface, then ramp down along the first ramp_len of the loop
                    moves.push(ToolpathMove::new(
                        MoveKind::Plunge,
                        poly[0][0],
                        poly[0][1],
                        z_start_surf,
                        ChainRole::Finish,
                    ));
                } else {
                    moves.push(ToolpathMove::new(
                        MoveKind::Plunge,
                        poly[0][0],
                        poly[0][1],
                        pass_z[0],
                        ChainRole::Finish,
                    ));
                }
            }

            // Cut along the polyline
            let mut prev_pt = if let Some(last) = moves.last() {
                [last.x, last.y, last.z]
            } else {
                [poly[0][0], poly[0][1], pass_z[0]]
            };

            let ramp_in_loop = is_closed && ramp_len >= 0.05;
            for i in 1..n_pts {
                let z_i = if ramp_in_loop && cum_len[i] < ramp_len {
                    let frac = (cum_len[i] / ramp_len).clamp(0.0, 1.0);
                    prev_pass_z[i] + frac * (pass_z[i] - prev_pass_z[i])
                } else {
                    pass_z[i]
                };
                let cur_pt = [poly[i][0], poly[i][1], z_i];
                let fcap = if ramp_in_loop && cum_len[i] < ramp_len {
                    Some(ramp_feed)
                } else {
                    None
                };
                push_checked_cut(
                    &mut moves,
                    &mut pass_segs,
                    &sim_stock,
                    prev_pt,
                    cur_pt,
                    &mut overload_segment_count,
                    &mut max_radial_engagement_mm,
                    fcap,
                );
                prev_pt = cur_pt;
            }

            // For closed loops on the final pass, overlap the initial ramp_len at full pass_z
            if ramp_in_loop && pass == n_passes {
                for i in 1..n_pts {
                    let cur_pt = [poly[i][0], poly[i][1], pass_z[i]];
                    push_checked_cut(
                        &mut moves,
                        &mut pass_segs,
                        &sim_stock,
                        prev_pt,
                        cur_pt,
                        &mut overload_segment_count,
                        &mut max_radial_engagement_mm,
                        None,
                    );
                    prev_pt = cur_pt;
                    if cum_len[i] >= ramp_len {
                        break;
                    }
                }
            }

            // Update sim_stock after this pass so next pass & radial checks see cut stock
            if !pass_segs.is_empty() {
                crate::kernels::stamp_toolpath_into_stock(
                    &mut sim_stock,
                    grid.ny,
                    grid.nx,
                    &pass_segs,
                    x0,
                    y0,
                    dx,
                    phys_params,
                );
            }
            prev_pass_z = pass_z;
        }

        // Retract after polyline
        if let Some(last) = moves.last() {
            moves.push(ToolpathMove::new(
                MoveKind::Rapid,
                last.x,
                last.y,
                safe_z,
                ChainRole::Finish,
            ));
        }
    }

    if overload_segment_count > 0 {
        warnings.push(format!(
            "Radial engagement exceeded stepover ({:.3}mm) on {} segments (max {:.3}mm; mode: {})",
            op.stepover,
            overload_segment_count,
            max_radial_engagement_mm,
            op.parametric_radial_check_mode
        ));
    }

    (moves, overload_segment_count, max_radial_engagement_mm, warnings)
}

#[allow(clippy::too_many_arguments)]
fn plan_anisotropic_engrave_moves(
    op: &OperationParams,
    _tool: &ToolDefinition,
    target_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    eff_face_depth: f64,
    side_setup: Option<&SideReliefSetup>,
    norm_relief: Option<&[f32]>,
    aniso_image_b: Option<&[f32]>,
    aniso_overlay: Option<(&[f32], &[u8])>,
    aniso_overlay_layers: Option<&[AnisoOverlayLayerField]>,
) -> (Vec<ToolpathMove>, Vec<String>) {
    let w = grid.nx;
    let h = grid.ny;
    let n = w * h;
    let dx = grid.dx;
    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let mut warnings: Vec<String> = Vec::new();

    if n == 0 || target_z.len() < n {
        return (Vec::new(), warnings);
    }

    let is_flat_aniso_side = side_setup.is_some_and(|s| s.surface_mode == "anisotropic");
    let is_rim_only = op.aniso_region_mask == "rim_only";

    let relief_depth = side_setup.map(|s| s.relief_depth).unwrap_or(0.8).max(1e-6);
    let top_offset = side_setup.map(|s| s.top_offset).unwrap_or(0.0);
    let z_relief_top = -(eff_face_depth + top_offset);
    let z_bottom = z_relief_top - relief_depth;

    // Use provided normalized scalar relief [0, 1] when available (essential on flat anisotropic
    // sides where target_z is flat at -face_depth), else reconstruct from target_z.
    let mut base_norm: Vec<f32> = if let Some(nr) = norm_relief {
        if nr.len() == n {
            nr.to_vec()
        } else {
            let mut tmp = vec![0.0_f32; n];
            for i in 0..n {
                if grid.cut_mask[i] {
                    let v = ((target_z[i] as f64 - z_bottom) / relief_depth).clamp(0.0, 1.0);
                    tmp[i] = v as f32;
                }
            }
            tmp
        }
    } else {
        let mut tmp = vec![0.0_f32; n];
        for i in 0..n {
            if grid.cut_mask[i] {
                let v = ((target_z[i] as f64 - z_bottom) / relief_depth).clamp(0.0, 1.0);
                tmp[i] = v as f32;
            }
        }
        tmp
    };

    // Build cut_mask_u8 respecting raised coin rim (or targeting rim annulus for "rim_only") and optional area mask
    let has_rim = side_setup.is_some_and(|s| s.add_coin_rim && s.rim_width > 0.0);
    let rim_w = side_setup.map(|s| s.rim_width).unwrap_or(0.0);
    let r_outer = grid.cut_radius();
    let r_inner_raw = (r_outer - rim_w).max(0.0);
    let clearance = op.aniso_clearance_mm.max(0.0);
    let r_rim_lo = r_inner_raw + clearance;
    let r_rim_hi = r_outer - clearance;

    let valid_aniso_ov_layers: Option<&[AnisoOverlayLayerField]> = if op.aniso_source == "side_input"
    {
        aniso_overlay_layers
            .filter(|layers| !layers.is_empty() && layers.iter().all(|l| l.scalar.len() == n && l.mask.len() == n))
    } else {
        None
    };
    let valid_aniso_ov = if valid_aniso_ov_layers.is_none() && op.aniso_source == "side_input" {
        aniso_overlay.filter(|(s, m)| s.len() == n && m.len() == n)
    } else {
        None
    };

    if valid_aniso_ov_layers.is_none()
        && valid_aniso_ov.is_none()
        && is_rim_only
        && op.aniso_source == "side_input"
        && has_rim
    {
        let mut rz_min = f32::INFINITY;
        let mut rz_max = f32::NEG_INFINITY;
        for i in 0..n {
            if grid.cut_mask[i] {
                let r = grid.radius_map[i] as f64;
                if r >= r_inner_raw && r <= r_outer {
                    let zv = target_z[i];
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
                        base_norm[i] = ((target_z[i] - rz_min) * inv_span).clamp(0.0, 1.0);
                    }
                }
            }
        }
    }

    let r_inner = if has_rim {
        let rim_clear = if op.aniso_region_mask == "all" {
            clearance
        } else {
            0.0
        };
        (r_outer - rim_w - rim_clear).max(0.0)
    } else {
        r_outer
    };
    let mut cut_mask_u8 = vec![0_u8; n];
    for iy in 0..h {
        let y = grid.ys[iy] as f64;
        let row_off = iy * w;
        for ix in 0..w {
            let idx = row_off + ix;
            if !grid.cut_mask[idx] {
                continue;
            }
            let r = grid.radius_map[idx] as f64;
            if is_rim_only {
                if !has_rim || r_rim_lo >= r_rim_hi || r < r_rim_lo || r > r_rim_hi {
                    continue;
                }
            } else if has_rim && r >= r_inner {
                continue;
            }
            if op.area_mask_enabled {
                let x = grid.xs[ix] as f64;
                let inside = match op.area_mask_mode {
                    AreaMaskMode::Cartesian => point_in_cartesian_area_mask(
                        x,
                        y,
                        op.area_mask_x_min,
                        op.area_mask_x_max,
                        op.area_mask_y_min,
                        op.area_mask_y_max,
                    ),
                    AreaMaskMode::Polar => point_in_polar_area_mask(
                        x,
                        y,
                        op.area_mask_r_min,
                        op.area_mask_r_max,
                        op.area_mask_angle_min_deg,
                        op.area_mask_angle_max_deg,
                    ),
                };
                if !inside {
                    continue;
                }
            }
            cut_mask_u8[idx] = 1;
        }
    }

    // Build region mask (all / field_only / model_only with Euclidean clearance)
    let mut region_mask = build_region_mask(
        &cut_mask_u8,
        &base_norm,
        w,
        h,
        dx,
        &op.aniso_region_mask,
        op.aniso_field_threshold as f32,
        op.aniso_clearance_mm as f32,
    );
    if let Some((ov_scalar, ov_mask)) = valid_aniso_ov {
        base_norm = ov_scalar.to_vec();
        for i in 0..n {
            if ov_mask[i] == 0 {
                region_mask[i] = 0;
            }
        }
    }

    // Build AnisoFieldConfig from side_setup + per-op overrides
    let mapping_mode = op
        .aniso_mapping_mode
        .clone()
        .or_else(|| side_setup.map(|s| s.aniso_mapping_mode.clone()))
        .unwrap_or_else(|| "brightness".to_string());
    let light_az_deg = op
        .aniso_light_azimuth_deg
        .or_else(|| side_setup.map(|s| s.aniso_light_azimuth_deg))
        .unwrap_or(90.0);
    let cfg = AnisoFieldConfig {
        source: op.aniso_source.clone(),
        preset: op.aniso_preset.clone(),
        preset_freq: op.aniso_preset_freq,
        mapping_mode,
        light_azimuth_deg: light_az_deg,
        angle_min_deg: side_setup.map(|s| s.aniso_angle_min_deg).unwrap_or(0.0),
        angle_max_deg: side_setup.map(|s| s.aniso_angle_max_deg).unwrap_or(180.0),
        contour_perpendicular: side_setup
            .map(|s| s.aniso_contour_perpendicular)
            .unwrap_or(false),
        relight_enabled: valid_aniso_ov_layers.is_none()
            && valid_aniso_ov.is_none()
            && side_setup
                .map(|s| s.aniso_relight_enabled && s.source_type == "mesh")
                .unwrap_or(false),
        relight: RelightParams {
            azimuth_deg: side_setup
                .map(|s| s.aniso_relight_azimuth_deg)
                .unwrap_or(45.0),
            elevation_deg: side_setup
                .map(|s| s.aniso_relight_elevation_deg)
                .unwrap_or(45.0),
            ambient: side_setup.map(|s| s.aniso_relight_ambient).unwrap_or(0.15),
            diffuse: side_setup.map(|s| s.aniso_relight_diffuse).unwrap_or(0.70),
            specular: side_setup.map(|s| s.aniso_relight_specular).unwrap_or(0.35),
            shininess: side_setup
                .map(|s| s.aniso_relight_shininess)
                .unwrap_or(24.0),
            contrast: side_setup.map(|s| s.aniso_relight_contrast).unwrap_or(1.0),
        },
        radius_mm: Some(grid.cut_radius()),
        island_random_enabled: side_setup
            .map(|s| s.aniso_island_random_enabled)
            .unwrap_or(false),
        island_mode: side_setup
            .map(|s| s.aniso_island_mode.clone())
            .unwrap_or_else(|| "offset".to_string()),
        island_threshold: side_setup
            .map(|s| s.aniso_island_threshold as f32)
            .unwrap_or(0.12),
        island_seed: side_setup.map(|s| s.aniso_island_seed).unwrap_or(42),
        ..AnisoFieldConfig::default()
    };

    let eff_relief_depth = if is_flat_aniso_side { 0.0 } else { relief_depth };
    let eval_field = |scalar_in: &[f32],
                      mask_in: &[u8],
                      layer_cfg: &AnisoFieldConfig|
     -> (Vec<f32>, Vec<u8>, Vec<f32>) {
        if layer_cfg.mapping_mode == "two_image_flip" && layer_cfg.source != "preset" {
            let img_a: Vec<f32> = if layer_cfg.relight_enabled && eff_relief_depth > 1e-6 {
                relight_scalar_field(scalar_in, w, h, dx, eff_relief_depth, &layer_cfg.relight)
            } else {
                scalar_in.to_vec()
            };
            let img_b_owned: Vec<f32>;
            let img_b_slice: &[f32] = match aniso_image_b {
                Some(b) if b.len() == n => b,
                _ => {
                    img_b_owned = vec![0.0_f32; n];
                    &img_b_owned
                }
            };
            let flip_mode = side_setup
                .map(|s| s.aniso_flip_mode.as_str())
                .unwrap_or("smooth_blend");
            let cell_mm = side_setup.map(|s| s.aniso_flip_cell_mm).unwrap_or(0.50);
            let az_a = side_setup.map(|s| s.aniso_flip_angle_a_deg).unwrap_or(0.0);
            let az_b = side_setup.map(|s| s.aniso_flip_angle_b_deg).unwrap_or(90.0);
            let dark_thresh = side_setup
                .map(|s| s.aniso_flip_dark_thresh as f32)
                .unwrap_or(0.08);
            let skip_dark = side_setup.map(|s| s.aniso_flip_skip_dark).unwrap_or(false);
            compute_two_image_flip_field(
                &img_a,
                img_b_slice,
                w,
                h,
                dx,
                mask_in,
                flip_mode,
                cell_mm,
                az_a,
                az_b,
                dark_thresh,
                skip_dark,
            )
        } else {
            let (th, lum) = compute_anisotropic_field(
                scalar_in,
                mask_in,
                w,
                h,
                dx,
                eff_relief_depth,
                layer_cfg,
            );
            (th, mask_in.to_vec(), lum)
        }
    };

    let skip_dark_bg = op.aniso_skip_dark_bg && op.aniso_source != "preset";
    let dark_thresh = op.aniso_dark_threshold as f32;

    let (theta, eff_mask, luminance) = if let Some(layers) = valid_aniso_ov_layers {
        let mut acc_theta = vec![0.0_f32; n];
        let mut acc_mask = vec![0_u8; n];
        let mut acc_lum = vec![0.0_f32; n];
        let mut has_any = false;
        for lf in layers {
            let mut l_mask = vec![0_u8; n];
            for i in 0..n {
                if region_mask[i] != 0
                    && lf.mask[i] != 0
                    && (!skip_dark_bg || (lf.scalar[i].is_finite() && lf.scalar[i] > dark_thresh))
                {
                    l_mask[i] = 1;
                }
            }
            let mut l_cfg = cfg.clone();
            l_cfg.relight_enabled = false;
            l_cfg.island_random_enabled = lf.island_random_enabled;
            l_cfg.island_mode = lf.island_mode.clone();
            l_cfg.island_threshold = lf.island_threshold;
            l_cfg.island_seed = lf.island_seed;
            let (l_th, l_mk, l_lm) = eval_field(&lf.scalar, &l_mask, &l_cfg);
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
    } else {
        if skip_dark_bg {
            for i in 0..n {
                if region_mask[i] != 0
                    && !(base_norm[i].is_finite() && base_norm[i] > dark_thresh)
                {
                    region_mask[i] = 0;
                }
            }
        }
        eval_field(&base_norm, &region_mask, &cfg)
    };

    let stepover = op.stepover.max(0.01);
    let stitch_tol = op.aniso_stitch_tol_mm.max(0.0);
    let polylines = if op.aniso_algorithm == "streamlines" {
        generate_streamline_paths(&theta, &eff_mask, w, h, dx, stepover, stitch_tol)
    } else {
        generate_stripe_phasor_paths(&theta, &eff_mask, w, h, dx, stepover, stitch_tol)
    };

    if polylines.is_empty() {
        warnings.push("Anisotropic engrave generated no polylines inside the active region mask.".to_string());
        return (Vec::new(), warnings);
    }

    let safe_z = blank.safe_z.max(0.5);
    let skim_clear = blank.skim_clearance.max(0.2);
    let mut rim_has_z_var = false;
    let mut rim_z_vals: Vec<f32> = Vec::new();
    if is_rim_only {
        let mut rz_min = f32::INFINITY;
        let mut rz_max = f32::NEG_INFINITY;
        for i in 0..n {
            if eff_mask[i] != 0 {
                let zv = target_z[i];
                rim_z_vals.push(zv);
                if zv < rz_min {
                    rz_min = zv;
                }
                if zv > rz_max {
                    rz_max = zv;
                }
            }
        }
        if rz_max.is_finite() && rz_min.is_finite() && (rz_max - rz_min) > 1e-4 {
            rim_has_z_var = true;
        }
    }
    let drape_on_relief = if is_rim_only {
        op.aniso_drape_on_relief && rim_has_z_var
    } else {
        !is_flat_aniso_side && op.aniso_drape_on_relief
    };
    let has_flat_proud_rim = is_flat_aniso_side
        && side_setup.is_some_and(|s| s.add_coin_rim && s.rim_width > 0.0 && s.top_offset > 0.0);
    let flat_ref_z = if is_rim_only {
        if !is_flat_aniso_side && op.aniso_drape_on_relief && !rim_z_vals.is_empty() {
            rim_z_vals.sort_by(|a, b| a.total_cmp(b));
            rim_z_vals[rim_z_vals.len() / 2] as f64
        } else {
            -eff_face_depth
        }
    } else if is_flat_aniso_side {
        if has_flat_proud_rim {
            -(eff_face_depth + top_offset)
        } else {
            -eff_face_depth
        }
    } else {
        z_relief_top
    };
    let engrave_depth = op.aniso_engrave_depth_mm.max(0.0);
    let depth_mod = op.aniso_depth_mod_mm;

    let sample_z_at = |x: f64, y: f64| -> f64 {
        let base_z = if drape_on_relief {
            bilinear_sample(target_z, h, w, x0, y0, dx, x, y) as f64
        } else {
            flat_ref_z
        };
        let lum_v = if depth_mod.abs() > 1e-9 {
            bilinear_sample(&luminance, h, w, x0, y0, dx, x, y) as f64
        } else {
            0.0
        };
        base_z - (engrave_depth + depth_mod * lum_v)
    };

    let mut moves: Vec<ToolpathMove> = Vec::with_capacity(polylines.len() * 8);
    let mut prev_end: Option<(f64, f64)> = None;

    for poly in &polylines {
        if poly.len() < 2 {
            continue;
        }
        let (sx, sy) = poly[0];
        let sz = sample_z_at(sx, sy);

        if let Some((px, py)) = prev_end {
            let mut link_max_z = if drape_on_relief {
                max_z_along_link(target_z, h, w, x0, y0, dx, px, py, sx, sy) as f64
            } else {
                flat_ref_z.max(-eff_face_depth)
            };
            if is_rim_only {
                link_max_z = link_max_z.max(-eff_face_depth);
            }
            let travel_z = (link_max_z + skim_clear).min(safe_z);
            moves.push(ToolpathMove::new(MoveKind::Rapid, px, py, travel_z, ChainRole::Finish));
            moves.push(ToolpathMove::new(MoveKind::Skim, sx, sy, travel_z, ChainRole::Finish));
        } else {
            moves.push(ToolpathMove::new(MoveKind::Rapid, sx, sy, safe_z, ChainRole::Finish));
        }

        moves.push(ToolpathMove::new(MoveKind::Plunge, sx, sy, sz, ChainRole::Finish));

        for &(px, py) in &poly[1..] {
            let pz = sample_z_at(px, py);
            moves.push(ToolpathMove::new(MoveKind::Cut, px, py, pz, ChainRole::Finish));
        }
        prev_end = poly.last().copied();
    }

    if let Some((lx, ly)) = prev_end {
        moves.push(ToolpathMove::new(MoveKind::Rapid, lx, ly, safe_z, ChainRole::Finish));
    }

    (moves, warnings)
}

#[allow(clippy::too_many_arguments)]
pub async fn plan_operation_async(
    op: &OperationParams,
    tool: &ToolDefinition,
    target_z: &[f32],
    current_stock_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    face_depth: f64,
    side_setup: Option<&SideReliefSetup>,
    later_ops: Option<&[(OperationParams, ToolDefinition)]>,
    reachability_cache: Option<&mut ReachabilityCache>,
    accel: Option<&dyn AsyncComputeAccelerator>,
    norm_relief: Option<&[f32]>,
) -> OperationResult {
    plan_operation_async_with_aniso_b(
        op,
        tool,
        target_z,
        current_stock_z,
        grid,
        blank,
        face_depth,
        side_setup,
        later_ops,
        reachability_cache,
        accel,
        norm_relief,
        None,
        None,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn plan_operation_async_with_aniso_b(
    op: &OperationParams,
    tool: &ToolDefinition,
    target_z: &[f32],
    current_stock_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    face_depth: f64,
    side_setup: Option<&SideReliefSetup>,
    later_ops: Option<&[(OperationParams, ToolDefinition)]>,
    mut reachability_cache: Option<&mut ReachabilityCache>,
    accel: Option<&dyn AsyncComputeAccelerator>,
    norm_relief: Option<&[f32]>,
    aniso_image_b: Option<&[f32]>,
    aniso_overlay: Option<(&[f32], &[u8])>,
    aniso_overlay_layers: Option<&[AnisoOverlayLayerField]>,
) -> OperationResult {
    let n_cells = grid.ny * grid.nx;
    let eff_face_depth = if let Some(ss) = side_setup {
        if face_depth.abs() <= 1e-9 && ss.face_depth > 0.0 {
            ss.face_depth
        } else {
            face_depth
        }
    } else {
        face_depth
    };

    let mut stock_work = current_stock_z.to_vec();
    let mut planning_stock = if op.rest_machining {
        stock_work.clone()
    } else {
        vec![0.0_f32; n_cells]
    };
    if blank.rim_margin <= 1e-5 || (op.strategy == StrategyType::ChamferRim && op.chamfer_outer) {
        let neg_t = -(blank.thickness as f32);
        for i in 0..n_cells {
            if !grid.blank_mask[i] {
                planning_stock[i] = neg_t;
            }
        }
    }

    let chamfer_extra_depth = if op.strategy == StrategyType::ChamferRim {
        let half_a_est = if matches!(tool.tool_type, ToolType::VEngrave | ToolType::TaperedBall) {
            (0.5 * tool.included_angle_deg).clamp(5.0, 80.0).to_radians()
        } else {
            45.0_f64.to_radians()
        };
        (op.chamfer_width + op.chamfer_tip_offset) / half_a_est.tan().max(0.08)
    } else {
        0.0
    };

    let min_target_z = target_z
        .iter()
        .copied()
        .fold(0.0_f32, f32::min) as f64;
    let max_depth = min_target_z
        .min(-eff_face_depth)
        .min(-0.25)
        .abs()
        .max(eff_face_depth + chamfer_extra_depth)
        + op.stock_to_leave_z
        + 0.12;

    let cl_kernel = build_tool_kernel(tool, grid.dx, op.stock_to_leave_xy, max_depth, true);
    let phys_kernel = build_tool_kernel(tool, grid.dx, 0.0, max_depth, false);
    let phys_params = extract_tool_profile_params(tool, 0.0);

    let x0 = grid.xs[0] as f64;
    let y0 = grid.ys[0] as f64;
    let dx = grid.dx;
    let r_limit = (grid.cut_radius() - 0.1 * dx).max(0.5);
    let reverse_dir = resolve_cut_direction(op, Some(blank)) == "reverse";
    let outside_in = resolve_radial_direction(op, Some(blank)) == "outside_in";

    let mut chains: Vec<CutChain> = Vec::new();
    let mut pre_relief_passes: i32 = 0;
    let mut naive_cut_length_estimate = 0.0_f64;
    let mut rim_spec: Option<AnalyticalRimSpec> = None;
    let mut z_cl_interior: Option<Vec<f32>> = None;
    let mut rim_top_needs_cut = false;
    let z_cl: Vec<f32>;
    let contact_initial: Vec<f32>;

    let mut overload_segment_count: usize = 0;
    let mut max_radial_engagement_mm: f64 = 0.0;
    let mut op_warnings: Vec<String> = Vec::new();
    let mut direct_moves: Option<Vec<ToolpathMove>> = None;

    match op.strategy {
        StrategyType::AnisotropicEngrave => {
            let (amoves, warns) = plan_anisotropic_engrave_moves(
                op,
                tool,
                target_z,
                grid,
                blank,
                eff_face_depth,
                side_setup,
                norm_relief,
                aniso_image_b,
                aniso_overlay,
                aniso_overlay_layers,
            );
            direct_moves = Some(amoves);
            op_warnings = warns;
            z_cl = Vec::new();
            contact_initial = Vec::new();
        }
        StrategyType::ParametricCurve => {
            let (pmoves, ov_cnt, max_eng, warns) = plan_parametric_curve_moves(
                op,
                tool,
                target_z,
                &stock_work,
                grid,
                blank,
                eff_face_depth,
                &phys_params,
            );
            direct_moves = Some(pmoves);
            overload_segment_count = ov_cnt;
            max_radial_engagement_mm = max_eng;
            op_warnings = warns;
            z_cl = Vec::new();
            contact_initial = Vec::new();
        }
        StrategyType::FaceTop => {
            let z_face_target = -eff_face_depth + op.stock_to_leave_z;
            let r_tool = 0.5 * tool.diameter;
            let r_cut = grid.cut_radius();
            let has_rim = side_setup.is_some_and(|s| s.add_coin_rim && s.rim_width > 1e-4);
            let r_rim_inner = if has_rim {
                (r_cut - side_setup.unwrap().rim_width).max(0.0)
            } else {
                r_cut
            };
            let w_rim = if has_rim { r_cut - r_rim_inner } else { 0.0 };
            let r_rim_mid = if has_rim {
                0.5 * (r_rim_inner + r_cut)
            } else {
                r_cut
            };

            let (r_face_limit, r_face_ring) = if blank.rim_margin <= 1e-5 {
                let overhang = (0.35 * r_tool).min(0.6);
                let r_fl = grid.blank_radius() + overhang;
                let r_fr = (r_cut - 0.15 * tool.diameter)
                    .max(r_cut - r_tool + 0.05)
                    .min(r_fl)
                    .max(0.3);
                let mut z_cl_tmp = vec![-(blank.thickness as f32); n_cells];
                let r_lim_f = (r_fl + tool.diameter) as f32;
                let z_ft = z_face_target as f32;
                for i in 0..n_cells {
                    if grid.radius_map[i] <= r_lim_f {
                        z_cl_tmp[i] = z_ft;
                    }
                }
                z_cl = z_cl_tmp;
                (r_fl, r_fr)
            } else {
                let r_fl = (r_cut - r_tool - op.stock_to_leave_xy - 2e-4).max(0.3);
                let clamp_spec = AnalyticalRimSpec {
                    r_inner: r_cut,
                    z_rim_cl: op.stock_to_leave_z,
                    r_cut,
                    has_outer_clamp: true,
                    z_clamp_cl: op.stock_to_leave_z,
                    tool: tool.clone(),
                    radial_allowance: op.stock_to_leave_xy,
                };
                let rim_cl = evaluate_analytical_rim_cl(&grid.radius_map, &clamp_spec);
                let z_ft = z_face_target as f32;
                z_cl = rim_cl.into_iter().map(|v| v.max(z_ft)).collect();
                (r_fl, r_fl)
            };

            let face_rim_mode = if op.face_rim_mode.is_empty() {
                "single_ring"
            } else {
                op.face_rim_mode.as_str()
            };
            let can_single_ring = has_rim
                && (tool.diameter >= w_rim + 0.05)
                && (r_rim_mid <= r_face_limit + 1e-4)
                && ((r_rim_mid - r_tool) <= r_rim_inner - 0.02)
                && ((r_rim_mid + r_tool) >= r_cut - 1e-4);

            contact_initial = compute_surface_contact_z_with_accel_async(
                &planning_stock,
                grid.ny,
                grid.nx,
                &phys_kernel.di,
                &phys_kernel.dj,
                &phys_kernel.dz,
                accel,
            )
            .await;

            if z_face_target < -1e-4 {
                let total_depth = -z_face_target;
                let sd = op.max_stepdown.max(0.005);
                let mut levels = Vec::new();
                if let Some(final_sd) = op.face_final_stepdown {
                    if final_sd > 0.0 && final_sd < total_depth - 1e-6 {
                        let rough_depth = total_depth - final_sd;
                        let n_rough = ((rough_depth / sd - 1e-9).ceil() as usize).max(1);
                        let step_rough = rough_depth / (n_rough as f64);
                        for k in 0..n_rough {
                            levels.push(-((k + 1) as f64) * step_rough);
                        }
                        levels.push(z_face_target);
                    }
                }
                if levels.is_empty() {
                    let mut z_cur = -sd;
                    while z_cur > z_face_target + 1e-5 {
                        levels.push(z_cur);
                        z_cur -= sd;
                    }
                    if levels.is_empty() || (levels[levels.len() - 1] - z_face_target).abs() > 0.005 {
                        levels.push(z_face_target);
                    }
                }

                let r_face_mask_lim = (r_face_limit + 0.5 * dx) as f32;
                for (lvl_idx, &z_lvl) in levels.iter().enumerate() {
                    let contact_now = compute_surface_contact_z_with_accel_async(
                        &planning_stock,
                        grid.ny,
                        grid.nx,
                        &phys_kernel.di,
                        &phys_kernel.dj,
                        &phys_kernel.dz,
                        accel,
                    )
                    .await;
                    let z_eff_f64 = z_lvl.max(z_face_target);
                    let z_eff = z_eff_f64 as f32;
                    let mut any_need = false;
                    for i in 0..n_cells {
                        if grid.radius_map[i] <= r_face_mask_lim && (contact_now[i] - z_eff) > 0.005
                        {
                            any_need = true;
                            break;
                        }
                    }
                    if !any_need {
                        continue;
                    }

                    let is_final_level = lvl_idx + 1 == levels.len();
                    let raw_level_step = if is_final_level {
                        match op.face_final_stepover {
                            Some(v) if v > 0.0 => v,
                            _ => op.stepover,
                        }
                    } else {
                        op.stepover
                    };
                    let level_step = raw_level_step
                        .min((0.95 * tool.diameter).max(0.05))
                        .max(0.002);
                    let level_feed = if is_final_level {
                        match op.face_final_feed_xy {
                            Some(v) if v > 0.0 => Some(v),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let base_pg = (lvl_idx as i32) * 4;
                    let mut lvl_chains: Vec<CutChain> = Vec::new();

                    if face_rim_mode == "single_ring" && can_single_ring {
                        // Case A: Interior spiral strictly inside r_rim_inner + single pristine 360° rim ring at r_rim_mid
                        let r_spiral_outer = (r_rim_inner - r_tool).max(0.0);
                        let pg_int = if outside_in { base_pg + 1 } else { base_pg };
                        let pg_rim = if outside_in { base_pg } else { base_pg + 1 };

                        let int_chain = if r_spiral_outer > 0.05 {
                            build_flat_spiral_chain(
                                0.0,
                                r_spiral_outer,
                                level_step,
                                z_eff_f64,
                                grid,
                                outside_in,
                                reverse_dir,
                                pg_int,
                                true,
                                0.0,
                            )
                        } else if (r_rim_mid - r_tool) > -0.02 {
                            let r_center = (r_rim_inner * 0.25).min(0.12).max(0.05).min(r_face_limit);
                            build_flat_ring_chain(
                                r_center,
                                z_eff_f64,
                                grid,
                                reverse_dir,
                                pg_int,
                                15.0,
                                0.0,
                            )
                        } else {
                            None
                        };

                        let rim_chain = build_flat_ring_chain(
                            r_rim_mid,
                            z_eff_f64,
                            grid,
                            reverse_dir,
                            pg_rim,
                            15.0,
                            0.0,
                        );

                        if outside_in {
                            if let Some(c) = rim_chain {
                                lvl_chains.push(c);
                            }
                            if let Some(c) = int_chain {
                                lvl_chains.push(c);
                            }
                        } else {
                            if let Some(c) = int_chain {
                                lvl_chains.push(c);
                            }
                            if let Some(c) = rim_chain {
                                lvl_chains.push(c);
                            }
                        }
                    } else if (face_rim_mode == "fine_stepover"
                        || (face_rim_mode == "single_ring" && !can_single_ring))
                        && has_rim
                    {
                        // Case B: Interior spiral at level_step + finer circular spiral across rim zone + closing ring
                        let raw_rim_step = op.face_rim_stepover.unwrap_or_else(|| {
                            (((0.35 * raw_level_step) * 1000.0).round() / 1000.0).max(0.05)
                        });
                        let eff_rim_step = raw_rim_step.min(level_step).max(0.002);
                        let r_inner_zone = (r_rim_inner - r_tool).max(0.0).min(r_face_ring);
                        let pg_int = if outside_in { base_pg + 1 } else { base_pg };
                        let pg_rim = if outside_in { base_pg } else { base_pg + 1 };

                        let int_chain = if r_inner_zone > 0.05 {
                            build_flat_spiral_chain(
                                0.0,
                                r_inner_zone,
                                level_step,
                                z_eff_f64,
                                grid,
                                outside_in,
                                reverse_dir,
                                pg_int,
                                true,
                                0.0,
                            )
                        } else {
                            None
                        };

                        let r_fine_start = if r_inner_zone > 0.05 { r_inner_zone } else { 0.0 };
                        let rim_chain = if (r_face_ring - r_fine_start) > 1e-3 {
                            build_flat_spiral_chain(
                                r_fine_start,
                                r_face_ring,
                                eff_rim_step,
                                z_eff_f64,
                                grid,
                                outside_in,
                                reverse_dir,
                                pg_rim,
                                true,
                                0.0,
                            )
                        } else {
                            build_flat_ring_chain(
                                r_face_ring,
                                z_eff_f64,
                                grid,
                                reverse_dir,
                                pg_rim,
                                15.0,
                                0.0,
                            )
                        };

                        if outside_in {
                            if let Some(c) = rim_chain {
                                lvl_chains.push(c);
                            }
                            if let Some(c) = int_chain {
                                lvl_chains.push(c);
                            }
                        } else {
                            if let Some(c) = int_chain {
                                lvl_chains.push(c);
                            }
                            if let Some(c) = rim_chain {
                                lvl_chains.push(c);
                            }
                        }
                    } else {
                        // Case C: Standard continuous Archimedean spiral across [0, r_face_ring] + outer closing ring
                        if let Some(c) = build_flat_spiral_chain(
                            0.0,
                            r_face_ring,
                            level_step,
                            z_eff_f64,
                            grid,
                            outside_in,
                            reverse_dir,
                            base_pg,
                            true,
                            0.0,
                        ) {
                            lvl_chains.push(c);
                        }
                    }

                    if !lvl_chains.is_empty() {
                        if let Some(lf) = level_feed {
                            for c in &mut lvl_chains {
                                c.feed_override = Some(lf);
                            }
                        }
                        let segs_lvl = chains_to_segments(&lvl_chains);
                        if !segs_lvl.is_empty() {
                            stamp_toolpath_into_stock_with_accel_async(
                                &mut planning_stock,
                                grid.ny,
                                grid.nx,
                                &segs_lvl,
                                x0,
                                y0,
                                dx,
                                &phys_params,
                                accel,
                            )
                            .await;
                        }
                        chains.extend(lvl_chains);
                    }
                }
            }
        }

        StrategyType::ChamferRim => {
            let r_blank = grid.blank_radius();
            let r_cut = grid.cut_radius();
            let has_rim = side_setup.is_some_and(|s| s.add_coin_rim && s.rim_width > 0.0);

            let z_rim_top_nom = -eff_face_depth;
            let z_rim_plateau_nom = if let Some(ss) = side_setup {
                let z_relief_top = -(eff_face_depth + ss.top_offset);
                let z_bottom_nom = z_relief_top - ss.relief_depth;
                if (ss.rim_height_ratio - 1.0).abs() <= 1e-6 {
                    z_rim_top_nom
                } else {
                    z_bottom_nom + ss.rim_height_ratio * (z_rim_top_nom - z_bottom_nom)
                }
            } else {
                z_rim_top_nom
            };

            let z_rim_plateau = z_rim_plateau_nom + op.stock_to_leave_z;
            let r_inner = if has_rim {
                (r_cut - side_setup.unwrap().rim_width).max(0.0)
            } else {
                0.0
            };

            let r_shank = 0.5 * tool.diameter;
            let (r_tip, half_ang) =
                if matches!(tool.tool_type, ToolType::VEngrave | ToolType::TaperedBall) {
                    (
                        (0.5 * tool.tip_diameter).min(r_shank),
                        (0.5 * tool.included_angle_deg).clamp(5.0, 80.0).to_radians(),
                    )
                } else {
                    (0.0, 45.0_f64.to_radians())
                };

            let tan_a = half_ang.tan();
            let max_r_flute = (r_shank - 0.01).max(r_tip + 0.02);
            let w_full = op.chamfer_width.max(0.01).min((max_r_flute - r_tip).max(0.01));
            let delta = op
                .chamfer_tip_offset
                .min((r_shank - r_tip - w_full - 0.01).max(0.0))
                .max(0.0);

            let h_full = w_full / tan_a;
            let n_steps = ((h_full / op.max_stepdown.max(0.005)).ceil() as usize).max(1);

            let z_outer_top = if blank.rim_margin > 1e-5 {
                op.stock_to_leave_z
            } else if has_rim {
                z_rim_plateau
            } else {
                -eff_face_depth + op.stock_to_leave_z
            };

            let mut z_cl_tmp = vec![-(blank.thickness as f32); n_cells];
            let z_blank_val = (if has_rim { z_rim_plateau } else { z_outer_top }) as f32;
            for i in 0..n_cells {
                if grid.blank_mask[i] {
                    z_cl_tmp[i] = if blank.rim_margin > 1e-5 && !grid.cut_mask[i] {
                        z_outer_top as f32
                    } else {
                        z_blank_val
                    };
                }
            }

            contact_initial = compute_surface_contact_z_with_accel_async(
                &planning_stock,
                grid.ny,
                grid.nx,
                &phys_kernel.di,
                &phys_kernel.dj,
                &phys_kernel.dz,
                accel,
            )
            .await;

            let n_seg_chamfer = 720usize;
            let overlap_rad = 5.0_f64.to_radians();
            let chamfer_sweep = (if reverse_dir { -1.0 } else { 1.0 }) * (2.0 * PI + overlap_rad);
            let mut cur_angle = 0.0_f64;

            if op.chamfer_inner && has_rim {
                let interior_target = build_smooth_interior_target_z(target_z, grid, r_inner);
                let z_leave = op.stock_to_leave_z as f32;
                let interior_shifted: Vec<f32> =
                    interior_target.iter().map(|&v| v + z_leave).collect();
                let z_cl_int = compute_surface_contact_z_with_accel_async(
                    &interior_shifted,
                    grid.ny,
                    grid.nx,
                    &cl_kernel.di,
                    &cl_kernel.dj,
                    &cl_kernel.dz,
                    accel,
                )
                .await;
                let inner_lim = (r_inner - 0.5 * dx) as f32;
                for i in 0..n_cells {
                    if grid.radius_map[i] < inner_lim {
                        z_cl_tmp[i] = z_cl_int[i];
                    }
                }
                z_cl_interior = Some(z_cl_int);
            }
            z_cl = z_cl_tmp;

            let bevel_order = if outside_in {
                ["outer", "inner"]
            } else {
                ["inner", "outer"]
            };

            for (bevel_idx, bevel_kind) in bevel_order.iter().enumerate() {
                let grp_base = if bevel_idx == 0 { 0 } else { 100 };
                if *bevel_kind == "inner" {
                    if op.chamfer_inner && has_rim {
                        if let Some(ref z_int) = z_cl_interior {
                            let r_tool_in = r_inner - op.stock_to_leave_xy - r_tip - delta;
                            if r_tool_in > 0.25 {
                                let mut prev_end: Option<[f32; 2]> = None;
                                for m in 1..=n_steps {
                                    let w_step = w_full * ((m as f64) / (n_steps as f64));
                                    let z_nom = z_rim_plateau - (w_step + delta) / tan_a;
                                    let mut pts = Vec::with_capacity(n_seg_chamfer + 1);
                                    let mut any_cut = false;
                                    let mut last_th = cur_angle;
                                    for s in 0..=n_seg_chamfer {
                                        let th = cur_angle
                                            + chamfer_sweep * ((s as f64) / (n_seg_chamfer as f64));
                                        last_th = th;
                                        let mut x = (r_tool_in * th.cos()) as f32;
                                        let mut y = (r_tool_in * th.sin()) as f32;
                                        if s == 0 {
                                            if let Some(pe) = prev_end {
                                                x = pe[0];
                                                y = pe[1];
                                            }
                                        }
                                        let z_guard = bilinear_sample(
                                            z_int,
                                            grid.ny,
                                            grid.nx,
                                            x as f64,
                                            y as f64,
                                            x0,
                                            y0,
                                            dx,
                                        );
                                        let z = z_nom.max(z_guard) as f32;
                                        if (z as f64) < z_rim_plateau - 1e-4 {
                                            any_cut = true;
                                        }
                                        pts.push([x, y, z]);
                                    }
                                    if any_cut {
                                        let last = *pts.last().unwrap();
                                        prev_end = Some([last[0], last[1]]);
                                        cur_angle = last_th.rem_euclid(2.0 * PI);
                                        chains.push(CutChain {
                                            role: ChainRole::Chamfer,
                                            points: pts,
                                            reversible: false,
                                            decimate: false,
                                            priority: 2,
                                            pass_group: grp_base + (m as i32),
                                            exempt_stock_prune: true,
                                            feed_override: None,
                                        });
                                    }
                                }
                            }
                        }
                    }
                } else if op.chamfer_outer {
                    let max_grid_r = (grid.xs[0].abs().min(grid.xs[grid.nx - 1].abs()) as f64)
                        - 2.0 * dx;
                    let r_tool_out =
                        (r_blank + op.stock_to_leave_xy + r_tip + delta).min(max_grid_r);
                    if r_tool_out > 0.25 {
                        let mut prev_end: Option<[f32; 2]> = None;
                        for m in 1..=n_steps {
                            let w_step = w_full * ((m as f64) / (n_steps as f64));
                            let z_nom_out = z_outer_top - (w_step + delta) / tan_a;
                            if z_nom_out < z_outer_top - 1e-4 {
                                let mut pts = Vec::with_capacity(n_seg_chamfer + 1);
                                let mut last_th = cur_angle;
                                for s in 0..=n_seg_chamfer {
                                    let th = cur_angle
                                        + chamfer_sweep * ((s as f64) / (n_seg_chamfer as f64));
                                    last_th = th;
                                    let mut x = (r_tool_out * th.cos()) as f32;
                                    let mut y = (r_tool_out * th.sin()) as f32;
                                    if s == 0 {
                                        if let Some(pe) = prev_end {
                                            x = pe[0];
                                            y = pe[1];
                                        }
                                    }
                                    pts.push([x, y, z_nom_out as f32]);
                                }
                                let last = *pts.last().unwrap();
                                prev_end = Some([last[0], last[1]]);
                                cur_angle = last_th.rem_euclid(2.0 * PI);
                                chains.push(CutChain {
                                    role: ChainRole::Chamfer,
                                    points: pts,
                                    reversible: false,
                                    decimate: false,
                                    priority: 2,
                                    pass_group: grp_base + (m as i32),
                                    exempt_stock_prune: true,
                                    feed_override: None,
                                });
                            }
                        }
                    }
                }
            }
        }

        StrategyType::RimEngrave => {
            // Rim Engrave: drop-cutter concentric circular passes strictly on the rim annulus
            // (r_inner <= r <= r_outer), skipping untouched flat rim areas and using multi-depth stepdowns.
            let z_leave = op.stock_to_leave_z as f32;
            let neg_t = -(blank.thickness as f32);
            let mut target_shifted = vec![0.0_f32; n_cells];
            for i in 0..n_cells {
                if blank.rim_margin <= 1e-5 {
                    target_shifted[i] = if grid.blank_mask[i] {
                        target_z[i] + z_leave
                    } else {
                        neg_t
                    };
                } else {
                    target_shifted[i] = if grid.cut_mask[i] {
                        target_z[i] + z_leave
                    } else {
                        0.0
                    };
                }
            }

            z_cl = compute_surface_contact_z_with_accel_async(
                &target_shifted,
                grid.ny,
                grid.nx,
                &cl_kernel.di,
                &cl_kernel.dj,
                &cl_kernel.dz,
                accel,
            )
            .await;
            z_cl_interior = Some(z_cl.clone());
            contact_initial = compute_surface_contact_z_with_accel_async(
                &planning_stock,
                grid.ny,
                grid.nx,
                &phys_kernel.di,
                &phys_kernel.dj,
                &phys_kernel.dz,
                accel,
            )
            .await;

            let r_outer = r_limit.min(grid.cut_radius());
            let has_rim = side_setup.is_some_and(|s| s.add_coin_rim && s.rim_width > 1e-4);
            let r_inner = if has_rim {
                (grid.cut_radius() - side_setup.unwrap().rim_width).max(0.0)
            } else {
                r_outer
            };

            if has_rim && (r_outer - r_inner) > 1e-4 && r_outer > 0.1 {
                let skip_finished = op.skip_finished_areas;
                let rest_thresh = if skip_finished {
                    op.rest_threshold.max(1e-4) as f32
                } else {
                    -1e9_f32
                };
                let mut max_excess = 0.0_f32;
                for i in 0..n_cells {
                    if grid.cut_mask[i] {
                        let r = grid.radius_map[i] as f64;
                        if r >= r_inner && r <= r_outer {
                            let ex = contact_initial[i] - z_cl[i];
                            if ex > max_excess {
                                max_excess = ex;
                            }
                        }
                    }
                }

                if !skip_finished || max_excess > rest_thresh {
                    let stepdown = op.max_stepdown.max(0.005);
                    let n_levels = if op.smart_multi_depth && (max_excess as f64) > stepdown * 1.05 {
                        (((max_excess as f64) / stepdown).ceil() as usize).clamp(1, 64)
                    } else {
                        1
                    };

                    let eff_step = op.stepover.max(0.01);
                    let n_rings = (((r_outer - r_inner) / eff_step).ceil() as usize + 1).max(1);
                    let mut r_vals = Vec::with_capacity(n_rings);
                    if n_rings == 1 {
                        r_vals.push(0.5 * (r_inner + r_outer));
                    } else {
                        for k in 0..n_rings {
                            let frac = (k as f64) / ((n_rings - 1) as f64);
                            r_vals.push(r_inner + frac * (r_outer - r_inner));
                        }
                        if outside_in {
                            r_vals.reverse();
                        }
                    }

                    let ds = (0.5 * dx).max(0.02).min(0.08);
                    let mut z_lvl_grid = vec![0.0_f32; n_cells];
                    let mut rest_lvl_grid = vec![0.0_f32; n_cells];

                    for lvl in 0..n_levels {
                        let is_last = lvl + 1 == n_levels;
                        let prev_off = (lvl as f64 * stepdown) as f32;
                        let next_off = ((lvl + 1) as f64 * stepdown) as f32;
                        for i in 0..n_cells {
                            let z_prev = contact_initial[i] - prev_off;
                            let z_lvl = if is_last {
                                z_cl[i]
                            } else {
                                z_cl[i].max(contact_initial[i] - next_off)
                            };
                            z_lvl_grid[i] = z_lvl;
                            rest_lvl_grid[i] = z_prev - z_lvl;
                        }

                        let mut lvl_chains: Vec<CutChain> = Vec::new();
                        for &r_ring in &r_vals {
                            if r_ring <= 0.05 {
                                continue;
                            }
                            let n_seg = (((2.0 * PI * r_ring) / ds).ceil() as usize).max(72);
                            let mut xs_r = Vec::with_capacity(n_seg);
                            let mut ys_r = Vec::with_capacity(n_seg);
                            let mut zs_r = Vec::with_capacity(n_seg);
                            let mut active = Vec::with_capacity(n_seg);
                            let mut any_active = false;
                            let mut all_active = true;

                            for k in 0..n_seg {
                                let mut th = (2.0 * PI * (k as f64)) / (n_seg as f64);
                                if reverse_dir {
                                    th = -th;
                                }
                                let x = r_ring * th.cos();
                                let y = r_ring * th.sin();
                                let z = bilinear_sample(&z_lvl_grid, grid.ny, grid.nx, x, y, x0, y0, dx) as f32;
                                let rd = bilinear_sample(&rest_lvl_grid, grid.ny, grid.nx, x, y, x0, y0, dx) as f32;
                                let is_act = !skip_finished || rd > rest_thresh;
                                if is_act {
                                    any_active = true;
                                } else {
                                    all_active = false;
                                }
                                xs_r.push(x as f32);
                                ys_r.push(y as f32);
                                zs_r.push(z);
                                active.push(is_act);
                            }

                            if !skip_finished || all_active {
                                let ov_n = 3.min(n_seg);
                                let mut pts = Vec::with_capacity(n_seg + ov_n);
                                for k in 0..n_seg {
                                    pts.push([xs_r[k], ys_r[k], zs_r[k]]);
                                }
                                for k in 0..ov_n {
                                    pts.push([xs_r[k], ys_r[k], zs_r[k]]);
                                }
                                lvl_chains.push(CutChain {
                                    role: ChainRole::RestDetail,
                                    points: pts,
                                    reversible: false,
                                    decimate: true,
                                    priority: 0,
                                    pass_group: lvl as i32,
                                    exempt_stock_prune: false,
                                    feed_override: None,
                                });
                            } else if any_active {
                                let mut dilated = vec![false; n_seg];
                                for k in 0..n_seg {
                                    let prev_k = if k == 0 { n_seg - 1 } else { k - 1 };
                                    let next_k = if k + 1 == n_seg { 0 } else { k + 1 };
                                    dilated[k] = active[k] || active[prev_k] || active[next_k];
                                }
                                let mut runs = extract_true_runs(&dilated, 2, 2);
                                if runs.is_empty() {
                                    continue;
                                }
                                if runs.len() > 1 && runs[0].0 == 0 && runs[runs.len() - 1].1 == n_seg - 1 {
                                    let (s_last, e_last) = runs.pop().unwrap();
                                    let (s_first, e_first) = runs.remove(0);
                                    let mut pts = Vec::with_capacity((e_last - s_last + 1) + (e_first - s_first + 1));
                                    for k in s_last..=e_last {
                                        pts.push([xs_r[k], ys_r[k], zs_r[k]]);
                                    }
                                    for k in s_first..=e_first {
                                        pts.push([xs_r[k], ys_r[k], zs_r[k]]);
                                    }
                                    lvl_chains.push(CutChain {
                                        role: ChainRole::RestDetail,
                                        points: pts,
                                        reversible: true,
                                        decimate: true,
                                        priority: 0,
                                        pass_group: lvl as i32,
                                        exempt_stock_prune: false,
                                        feed_override: None,
                                    });
                                }
                                for (s_idx, e_idx) in runs {
                                    let mut pts = Vec::with_capacity(e_idx - s_idx + 1);
                                    for k in s_idx..=e_idx {
                                        pts.push([xs_r[k], ys_r[k], zs_r[k]]);
                                    }
                                    lvl_chains.push(CutChain {
                                        role: ChainRole::RestDetail,
                                        points: pts,
                                        reversible: true,
                                        decimate: true,
                                        priority: 0,
                                        pass_group: lvl as i32,
                                        exempt_stock_prune: false,
                                        feed_override: None,
                                    });
                                }
                            }
                        }

                        if !lvl_chains.is_empty() {
                            lvl_chains = order_chains_nearest_neighbor(lvl_chains);
                            chains.extend(lvl_chains);
                        }
                    }
                }
            }
        }

        // WaterlineRough, SpiralFinish, RasterFinish, RestDetail
        _ => {
            let has_rim = side_setup.is_some_and(|s| s.add_coin_rim && s.rim_width > 0.0);
            let mut interior_target_opt: Option<Vec<f32>> = None;
            let mut z_rim_plateau_opt: Option<f64> = None;
            let dx_key = (dx * 1e7).round() as i64;
            let t_sig = tool_reach_sig(tool);
            let xy_key = key_f64(op.stock_to_leave_xy);
            let z_key = key_f64(op.stock_to_leave_z);

            let mut z_cl_work: Vec<f32>;
            let mut z_cl_int_work: Vec<f32>;

            if has_rim {
                let ss = side_setup.unwrap();
                let r_cut = grid.cut_radius();
                let r_inner = (r_cut - ss.rim_width).max(0.0);
                let z_rim_top_nom = -ss.face_depth;
                let z_relief_top = -(ss.face_depth + ss.top_offset);
                let z_bottom_nom = z_relief_top - ss.relief_depth;
                let z_rim_plateau = if (ss.rim_height_ratio - 1.0).abs() <= 1e-6 {
                    z_rim_top_nom
                } else {
                    z_bottom_nom + ss.rim_height_ratio * (z_rim_top_nom - z_bottom_nom)
                };
                z_rim_plateau_opt = Some(z_rim_plateau);

                let z_rim_cl = z_rim_plateau + op.stock_to_leave_z;
                let spec = AnalyticalRimSpec {
                    r_inner,
                    z_rim_cl,
                    r_cut,
                    has_outer_clamp: blank.rim_margin > 1e-5,
                    z_clamp_cl: op.stock_to_leave_z,
                    tool: tool.clone(),
                    radial_allowance: op.stock_to_leave_xy,
                };

                let int_key = (dx_key, key_f64(r_inner));
                let interior_target = if let Some(cached) = reachability_cache
                    .as_deref()
                    .and_then(|c| c.interior_targets.get(&int_key))
                {
                    cached.clone()
                } else {
                    let built = build_smooth_interior_target_z(target_z, grid, r_inner);
                    if let Some(cache) = reachability_cache.as_deref_mut() {
                        cache.interior_targets.insert(int_key, built.clone());
                    }
                    built
                };

                let z_cl_int_key = (dx_key, t_sig.clone(), xy_key, z_key);
                z_cl_int_work = if let Some(cached) = reachability_cache
                    .as_deref()
                    .and_then(|c| c.z_cl_int.get(&z_cl_int_key))
                {
                    cached.clone()
                } else {
                    let z_leave = op.stock_to_leave_z as f32;
                    let shifted: Vec<f32> = interior_target.iter().map(|&v| v + z_leave).collect();
                    let computed = compute_surface_contact_z_with_accel_async(
                        &shifted,
                        grid.ny,
                        grid.nx,
                        &cl_kernel.di,
                        &cl_kernel.dj,
                        &cl_kernel.dz,
                        accel,
                    )
                    .await;
                    if let Some(cache) = reachability_cache.as_deref_mut() {
                        cache.z_cl_int.insert(z_cl_int_key, computed.clone());
                    }
                    computed
                };
                let z_cl_rim_grid = evaluate_analytical_rim_cl(&grid.radius_map, &spec);
                z_cl_work = z_cl_int_work
                    .iter()
                    .zip(z_cl_rim_grid.iter())
                    .map(|(&a, &b)| a.max(b))
                    .collect();

                interior_target_opt = Some(interior_target);
                rim_spec = Some(spec);
            } else {
                let z_cl_norim_key = (dx_key, t_sig.clone(), xy_key, z_key);
                z_cl_work = if let Some(cached) = reachability_cache
                    .as_deref()
                    .and_then(|c| c.z_cl_norim.get(&z_cl_norim_key))
                {
                    cached.clone()
                } else {
                    let z_leave = op.stock_to_leave_z as f32;
                    let mut shifted: Vec<f32> = target_z.iter().map(|&v| v + z_leave).collect();
                    if blank.rim_margin <= 1e-5 {
                        let neg_t = -(blank.thickness as f32);
                        for i in 0..n_cells {
                            if !grid.blank_mask[i] {
                                shifted[i] = neg_t;
                            }
                        }
                    } else {
                        for i in 0..n_cells {
                            if !grid.cut_mask[i] {
                                shifted[i] = 0.0;
                            }
                        }
                    }
                    let computed = compute_surface_contact_z_with_accel_async(
                        &shifted,
                        grid.ny,
                        grid.nx,
                        &cl_kernel.di,
                        &cl_kernel.dj,
                        &cl_kernel.dz,
                        accel,
                    )
                    .await;
                    if let Some(cache) = reachability_cache.as_deref_mut() {
                        cache.z_cl_norim.insert(z_cl_norim_key, computed.clone());
                    }
                    computed
                };
                z_cl_int_work = z_cl_work.clone();
            }

            contact_initial = compute_surface_contact_z_with_accel_async(
                &planning_stock,
                grid.ny,
                grid.nx,
                &phys_kernel.di,
                &phys_kernel.dj,
                &phys_kernel.dz,
                accel,
            )
            .await;

            let mut r_rim_contact = 0.0_f64;
            let mut z_rim_base = 0.0_f64;
            if let Some(ref spec) = rim_spec {
                let rim_w = (spec.r_cut - spec.r_inner).max(0.0);
                let in_pad = (1.5 * dx).max(0.05).min(0.35 * rim_w);
                let out_pad = (2.5 * dx).max(0.10).min(0.40 * rim_w);
                let r_p_lo = (spec.r_inner + in_pad) as f32;
                let r_p_hi = (spec.r_cut - out_pad) as f32;
                let mut excess_vals = Vec::new();
                for i in 0..n_cells {
                    if grid.cut_mask[i] {
                        let r = grid.radius_map[i];
                        if r >= r_p_lo && r <= r_p_hi {
                            let floor_z = (spec.z_rim_cl as f32).max(z_cl_work[i]);
                            excess_vals.push(planning_stock[i] - floor_z);
                        }
                    }
                }
                if excess_vals.is_empty() {
                    let r_fb = (spec.r_inner + 0.5 * dx) as f32;
                    for i in 0..n_cells {
                        if grid.cut_mask[i] && grid.radius_map[i] >= r_fb {
                            let floor_z = (spec.z_rim_cl as f32).max(z_cl_work[i]);
                            excess_vals.push(planning_stock[i] - floor_z);
                        }
                    }
                }
                if !excess_vals.is_empty() {
                    rim_top_needs_cut =
                        percentile_90(&mut excess_vals) > op.rest_threshold.max(0.012);
                }

                let nr_hi = (spec.r_inner - 0.25 * dx).max(dx) as f32;
                let nr_lo = (spec.r_inner - 2.5).max(0.0) as f32;
                let mut zb_near = f64::INFINITY;
                let mut zb_all = f64::INFINITY;
                for i in 0..n_cells {
                    if grid.cut_mask[i] {
                        let z = z_cl_int_work[i] as f64;
                        if z < zb_all {
                            zb_all = z;
                        }
                        let r = grid.radius_map[i];
                        if r < nr_hi && r >= nr_lo && z < zb_near {
                            zb_near = z;
                        }
                    }
                }
                z_rim_base = if zb_near.is_finite() {
                    zb_near
                } else if zb_all.is_finite() {
                    zb_all
                } else {
                    0.0
                };
                let h_full_rim = (spec.z_rim_cl - z_rim_base).max(0.0);
                r_rim_contact = r_limit.min(compute_rim_contact_radius(
                    spec.r_inner,
                    h_full_rim,
                    tool,
                    op.stock_to_leave_xy,
                ));
            }

            let orig_r_inner = rim_spec.as_ref().map(|s| s.r_inner);
            let mut draft_chains: Vec<CutChain> = Vec::new();
            let draft_rim_active = op.chamfer_rim_to_edge
                && matches!(
                    op.strategy,
                    StrategyType::SpiralFinish
                        | StrategyType::RasterFinish
                        | StrategyType::RestDetail
                )
                && matches!(tool.tool_type, ToolType::VEngrave | ToolType::TaperedBall)
                && rim_spec.is_some()
                && !rim_top_needs_cut;

            if draft_rim_active {
                if let Some(ref mut spec) = rim_spec {
                    let (r_inner_eff, r_tool_edge, target_z_floor_near_rim, h_draft, _) =
                        compute_drafted_rim_inner_radius(
                            spec.r_inner,
                            spec.z_rim_cl,
                            spec.r_cut,
                            target_z,
                            grid,
                            blank,
                            op,
                            tool,
                            z_rim_base,
                        );
                    spec.r_inner = r_inner_eff;
                    let z_cl_rim_grid = evaluate_analytical_rim_cl(&grid.radius_map, spec);
                    for i in 0..n_cells {
                        z_cl_work[i] = z_cl_int_work[i].max(z_cl_rim_grid[i]);
                    }
                    r_rim_contact = r_limit.min(compute_rim_contact_radius(
                        spec.r_inner,
                        h_draft,
                        tool,
                        op.stock_to_leave_xy,
                    ));
                    draft_chains = generate_rim_edge_draft_chains(
                        r_tool_edge,
                        spec.z_rim_cl,
                        target_z_floor_near_rim,
                        op.max_stepdown,
                        &z_cl_work,
                        grid,
                        reverse_dir,
                    );
                }
            }

            // Finish unreachable regions (when later ops exist)
            let mut eff_unreachable_step = op.stepover;
            let mut tighten_unreachable = false;
            let mut rim_annulus_unreachable = false;
            let mut later_r_rim_contact_max = 0.0_f64;

            if let Some(l_ops) = later_ops {
                if !l_ops.is_empty() && op.finish_unreachable_regions {
                    let (unreach_mask, later_min_step, later_r_max) =
                        compute_later_op_unreachability_async(
                            l_ops,
                            target_z,
                            grid,
                            blank,
                            max_depth,
                            r_limit,
                            orig_r_inner,
                            rim_spec
                                .as_ref()
                                .map(|s| s.r_cut)
                                .unwrap_or_else(|| grid.cut_radius()),
                            rim_spec
                                .as_ref()
                                .map(|s| s.has_outer_clamp)
                                .unwrap_or(blank.rim_margin > 1e-5),
                            interior_target_opt.as_deref(),
                            z_rim_plateau_opt,
                            rim_top_needs_cut,
                            reachability_cache.as_deref_mut(),
                            accel,
                        )
                        .await;
                    later_r_rim_contact_max = later_r_max;
                    if unreach_mask.iter().any(|&u| u) {
                        eff_unreachable_step = op.stepover.min(later_min_step);
                        tighten_unreachable = eff_unreachable_step < (op.stepover * 0.85);
                        let has_stock_leave =
                            op.stock_to_leave_xy.abs() > 1e-6 || op.stock_to_leave_z.abs() > 1e-6;
                        if has_stock_leave {
                            let cl_kernel_fin =
                                build_tool_kernel(tool, grid.dx, 0.0, max_depth, true);
                            if let (Some(ref mut spec), Some(ref int_tgt), Some(z_plat)) =
                                (rim_spec.as_mut(), interior_target_opt.as_ref(), z_rim_plateau_opt)
                            {
                                let z_cl_fin_int = compute_surface_contact_z_with_accel_async(
                                    int_tgt,
                                    grid.ny,
                                    grid.nx,
                                    &cl_kernel_fin.di,
                                    &cl_kernel_fin.dj,
                                    &cl_kernel_fin.dz,
                                    accel,
                                )
                                .await;
                                for i in 0..n_cells {
                                    if unreach_mask[i] {
                                        z_cl_int_work[i] = z_cl_int_work[i].min(z_cl_fin_int[i]);
                                    }
                                }
                                let nr_hi = (spec.r_inner - 0.25 * dx).max(dx) as f32;
                                let nr_lo = (spec.r_inner - 2.5).max(0.0) as f32;
                                let mut z_fin_base = f64::INFINITY;
                                for i in 0..n_cells {
                                    if grid.cut_mask[i] {
                                        let r = grid.radius_map[i];
                                        if r < nr_hi && r >= nr_lo {
                                            z_fin_base = z_fin_base.min(z_cl_int_work[i] as f64);
                                        }
                                    }
                                }
                                if !z_fin_base.is_finite() {
                                    z_fin_base = z_rim_base;
                                }
                                let h_fin = (z_plat - z_fin_base).max(0.0);
                                let r_rim_fin = r_limit.min(compute_rim_contact_radius(
                                    spec.r_inner,
                                    h_fin,
                                    tool,
                                    0.0,
                                ));
                                if !rim_top_needs_cut
                                    && later_r_rim_contact_max < (r_rim_fin - 1e-4)
                                {
                                    rim_annulus_unreachable = true;
                                    spec.z_rim_cl = z_plat;
                                    spec.z_clamp_cl = 0.0;
                                    spec.radial_allowance = 0.0;
                                    r_rim_contact = r_rim_fin;
                                }
                                let z_cl_rim_grid =
                                    evaluate_analytical_rim_cl(&grid.radius_map, spec);
                                for i in 0..n_cells {
                                    z_cl_work[i] = z_cl_int_work[i].max(z_cl_rim_grid[i]);
                                }
                            } else {
                                let mut target_fin = target_z.to_vec();
                                if blank.rim_margin <= 1e-5 {
                                    let neg_t = -(blank.thickness as f32);
                                    for i in 0..n_cells {
                                        if !grid.blank_mask[i] {
                                            target_fin[i] = neg_t;
                                        }
                                    }
                                } else {
                                    for i in 0..n_cells {
                                        if !grid.cut_mask[i] {
                                            target_fin[i] = 0.0;
                                        }
                                    }
                                }
                                let z_cl_fin = compute_surface_contact_z_with_accel_async(
                                    &target_fin,
                                    grid.ny,
                                    grid.nx,
                                    &cl_kernel_fin.di,
                                    &cl_kernel_fin.dj,
                                    &cl_kernel_fin.dz,
                                    accel,
                                )
                                .await;
                                for i in 0..n_cells {
                                    if unreach_mask[i] {
                                        z_cl_work[i] = z_cl_work[i].min(z_cl_fin[i]);
                                    }
                                }
                                z_cl_int_work = z_cl_work.clone();
                            }
                        } else if rim_spec.is_some()
                            && !rim_top_needs_cut
                            && later_r_rim_contact_max < (r_rim_contact - 1e-4)
                        {
                            rim_annulus_unreachable = true;
                        }
                    }
                }
            }

            let mut z_min_cut = 0.0_f64;
            for i in 0..n_cells {
                if grid.cut_mask[i] && (z_cl_work[i] as f64) < z_min_cut {
                    z_min_cut = z_cl_work[i] as f64;
                }
            }
            let total_depth_span = z_min_cut.abs();
            let naive_num_depths =
                ((total_depth_span / op.max_stepdown.max(1e-4)).ceil() as usize).max(1);
            let coin_cut_area = PI * r_limit * r_limit;
            naive_cut_length_estimate =
                (naive_num_depths as f64) * (coin_cut_area / op.stepover.max(1e-3));

            if op.strategy == StrategyType::WaterlineRough {
                if z_min_cut < -1e-4 {
                    let sd = op.max_stepdown.max(0.005);
                    let mut levels = Vec::new();
                    let mut z_cur = -sd;
                    while z_cur > z_min_cut + 1e-5 {
                        levels.push(z_cur);
                        z_cur -= sd;
                    }
                    if levels.is_empty() || (levels[levels.len() - 1] - z_min_cut).abs() > 0.015 {
                        levels.push(z_min_cut);
                    }
                    let slice_thresh = op.rest_threshold.max(0.01) as f32;

                    for (lvl_idx, &z_lvl) in levels.iter().enumerate() {
                        let contact_now = compute_surface_contact_z_with_accel_async(
                            &planning_stock,
                            grid.ny,
                            grid.nx,
                            &phys_kernel.di,
                            &phys_kernel.dj,
                            &phys_kernel.dz,
                            accel,
                        )
                        .await;
                        let z_lvl_f = z_lvl as f32;
                        let z_cut_thresh = (z_lvl + 0.35 * op.max_stepdown) as f32;
                        let mut z_slice = vec![0.0_f32; n_cells];
                        let mut slice_diff = vec![0.0_f32; n_cells];
                        let mut need_cut = vec![false; n_cells];
                        let mut any_need = false;
                        for i in 0..n_cells {
                            let zs = z_lvl_f.max(z_cl_work[i]);
                            let diff = contact_now[i] - zs;
                            z_slice[i] = zs;
                            slice_diff[i] = diff;
                            if grid.cut_mask[i] && z_cl_work[i] <= z_cut_thresh && diff > slice_thresh
                            {
                                need_cut[i] = true;
                                any_need = true;
                            }
                        }
                        if !any_need {
                            continue;
                        }

                        let ang = (op.raster_angle_deg + 90.0 * ((lvl_idx % 2) as f64)) % 180.0;
                        let below_rim_slice = rim_spec
                            .as_ref()
                            .is_some_and(|s| z_lvl < s.z_rim_cl - 1e-4);

                        let z_surf_lvl: Vec<f32> = if rim_spec.is_some() {
                            z_cl_int_work.iter().map(|&v| v.max(z_lvl_f)).collect()
                        } else {
                            z_slice.clone()
                        };

                        let mut lvl_chains = Vec::new();
                        let mut r_scan_lvl = r_limit;

                        if below_rim_slice {
                            if let Some(ref spec) = rim_spec {
                                let h_slice = (spec.z_rim_cl - z_lvl).max(0.0);
                                let r_slice_contact = r_limit.min(compute_rim_contact_radius(
                                    spec.r_inner,
                                    h_slice,
                                    tool,
                                    spec.radial_allowance,
                                ));
                                let rim_chains = generate_circular_rim_chains(
                                    r_slice_contact,
                                    &z_surf_lvl,
                                    grid,
                                    ChainRole::RoughLayer,
                                    Some(spec),
                                    Some(&slice_diff),
                                    slice_thresh as f64,
                                    0.0,
                                    true,
                                    lvl_idx as i32,
                                    Some(r_slice_contact),
                                    reverse_dir,
                                );
                                if !rim_chains.is_empty() {
                                    let segs_r = chains_to_segments(&rim_chains);
                                    if !segs_r.is_empty() {
                                        stamp_toolpath_into_stock_with_accel_async(
                                            &mut planning_stock,
                                            grid.ny,
                                            grid.nx,
                                            &segs_r,
                                            x0,
                                            y0,
                                            dx,
                                            &phys_params,
                                            accel,
                                        )
                                        .await;
                                    }
                                    if rim_chains.len() == 1 && !rim_chains[0].reversible {
                                        r_scan_lvl =
                                            (r_slice_contact - 0.55 * op.stepover).max(0.2);
                                    } else {
                                        r_scan_lvl = r_slice_contact;
                                    }
                                    lvl_chains.extend(rim_chains);

                                    let contact_after = compute_surface_contact_z_with_accel_async(
                                        &planning_stock,
                                        grid.ny,
                                        grid.nx,
                                        &phys_kernel.di,
                                        &phys_kernel.dj,
                                        &phys_kernel.dz,
                                        accel,
                                    )
                                    .await;
                                    any_need = false;
                                    for i in 0..n_cells {
                                        let c = grid.cut_mask[i]
                                            && z_cl_work[i] <= z_cut_thresh
                                            && (contact_after[i] - z_slice[i]) > slice_thresh;
                                        need_cut[i] = c;
                                        if c {
                                            any_need = true;
                                        }
                                    }
                                } else {
                                    r_scan_lvl = r_slice_contact;
                                }
                            }
                        }

                        if any_need && r_scan_lvl > 0.2 {
                            let mut scan_chains = generate_scanline_chains(
                                &z_surf_lvl,
                                &need_cut,
                                grid,
                                op.stepover,
                                ang,
                                ChainRole::RoughLayer,
                                r_scan_lvl,
                                true,
                                rim_spec.as_ref(),
                                Some(&z_cl_work),
                                lvl_idx as i32,
                                reverse_dir,
                                if rim_spec.is_some() {
                                    Some(&z_cl_int_work)
                                } else {
                                    None
                                },
                                !below_rim_slice,
                            );
                            if !scan_chains.is_empty() {
                                scan_chains = order_chains_nearest_neighbor(scan_chains);
                                let segs_s = chains_to_segments(&scan_chains);
                                if !segs_s.is_empty() {
                                    stamp_toolpath_into_stock_with_accel_async(
                                        &mut planning_stock,
                                        grid.ny,
                                        grid.nx,
                                        &segs_s,
                                        x0,
                                        y0,
                                        dx,
                                        &phys_params,
                                        accel,
                                    )
                                    .await;
                                }
                                lvl_chains.extend(scan_chains);
                            }
                        }

                        chains.extend(lvl_chains);
                    }
                }
            } else {
                // SpiralFinish, RasterFinish, or RestDetail
                let skip_finished =
                    op.skip_finished_areas || op.strategy == StrategyType::RestDetail;
                let mut contact_planning = contact_initial.clone();
                if !draft_chains.is_empty() {
                    let segs_draft = chains_to_segments(&draft_chains);
                    chains.extend(draft_chains);
                    if !segs_draft.is_empty() {
                        stamp_toolpath_into_stock_with_accel_async(
                            &mut planning_stock,
                            grid.ny,
                            grid.nx,
                            &segs_draft,
                            x0,
                            y0,
                            dx,
                            &phys_params,
                            accel,
                        )
                        .await;
                        contact_planning = compute_surface_contact_z_with_accel_async(
                            &planning_stock,
                            grid.ny,
                            grid.nx,
                            &phys_kernel.di,
                            &phys_kernel.dj,
                            &phys_kernel.dz,
                            accel,
                        )
                        .await;
                    }
                }

                let mut pre_chains = Vec::new();
                if op.smart_multi_depth {
                    let (pc, pc_cnt) = generate_smart_prerelief_passes_async(
                        &z_cl_work,
                        &contact_planning,
                        &mut planning_stock,
                        &phys_kernel,
                        tool,
                        grid,
                        op,
                        r_limit,
                        if rim_spec.is_some() {
                            Some(&z_cl_int_work)
                        } else {
                            None
                        },
                        rim_spec.as_ref(),
                        if rim_spec.is_some() && !rim_top_needs_cut {
                            Some(r_rim_contact)
                        } else {
                            None
                        },
                        reverse_dir,
                        rim_top_needs_cut,
                        accel,
                    )
                    .await;
                    pre_relief_passes = pc_cnt;
                    pre_chains = pc;
                    chains.extend(pre_chains.clone());
                }

                let rest_diff: Vec<f32> = contact_planning
                    .iter()
                    .zip(z_cl_work.iter())
                    .map(|(&c, &z)| c - z)
                    .collect();
                let main_role = if op.strategy == StrategyType::RestDetail {
                    ChainRole::RestDetail
                } else {
                    ChainRole::Finish
                };
                let z_main_surf: &[f32] = if rim_spec.is_some() {
                    &z_cl_int_work
                } else {
                    &z_cl_work
                };
                let main_grp = 10i32;

                if op.strategy == StrategyType::SpiralFinish {
                    let full_continuous = !skip_finished;
                    let mut spiral_stock = if skip_finished {
                        Some(planning_stock.clone())
                    } else {
                        None
                    };
                    let mut ring_chains: Vec<CutChain> = Vec::new();
                    let ring_grp = if outside_in { main_grp } else { main_grp + 1 };
                    let spiral_grp = if outside_in { main_grp + 1 } else { main_grp };
                    let mut tight_collar_used = false;
                    let mut r_innermost_collar = r_rim_contact;

                    if let Some(ref spec) = rim_spec {
                        if r_rim_contact > 0.25 {
                            if rim_annulus_unreachable && tighten_unreachable && !rim_top_needs_cut
                            {
                                tight_collar_used = true;
                                let r_collar_in = later_r_rim_contact_max.max(0.25);
                                let n_unreach_rings = (((r_rim_contact - r_collar_in)
                                    / eff_unreachable_step.max(0.01))
                                .ceil() as usize
                                    + 1)
                                .max(1);
                                let mut cur_ang = 0.0_f64;
                                for k_u in 0..n_unreach_rings {
                                    let r_k = r_rim_contact - (k_u as f64) * eff_unreachable_step;
                                    if r_k < (r_collar_in - 0.5 * eff_unreachable_step)
                                        || r_k <= 0.25
                                    {
                                        break;
                                    }
                                    let rc = generate_circular_rim_chains(
                                        r_k,
                                        z_main_surf,
                                        grid,
                                        main_role,
                                        Some(spec),
                                        if skip_finished {
                                            Some(&rest_diff)
                                        } else {
                                            None
                                        },
                                        if skip_finished {
                                            op.rest_threshold
                                        } else {
                                            0.0
                                        },
                                        cur_ang,
                                        true,
                                        ring_grp,
                                        Some(r_rim_contact),
                                        reverse_dir,
                                    );
                                    if !rc.is_empty() {
                                        let last_pt = *rc.last().unwrap().points.last().unwrap();
                                        cur_ang = (last_pt[1] as f64).atan2(last_pt[0] as f64);
                                        if rc.len() == 1 && !rc[0].reversible {
                                            r_innermost_collar = r_k;
                                        }
                                        ring_chains.extend(rc);
                                    }
                                }
                            } else {
                                ring_chains = generate_circular_rim_chains(
                                    r_rim_contact,
                                    z_main_surf,
                                    grid,
                                    main_role,
                                    Some(spec),
                                    if skip_finished {
                                        Some(&rest_diff)
                                    } else {
                                        None
                                    },
                                    if skip_finished {
                                        op.rest_threshold
                                    } else {
                                        0.0
                                    },
                                    0.0,
                                    true,
                                    ring_grp,
                                    Some(r_rim_contact),
                                    reverse_dir,
                                );
                            }
                            if skip_finished && !ring_chains.is_empty() {
                                if let Some(ref mut sp_stock) = spiral_stock {
                                    let segs_ring = chains_to_segments(&ring_chains);
                                    if !segs_ring.is_empty() {
                                        stamp_toolpath_into_stock_with_accel_async(
                                            sp_stock,
                                            grid.ny,
                                            grid.nx,
                                            &segs_ring,
                                            x0,
                                            y0,
                                            dx,
                                            &phys_params,
                                            accel,
                                        )
                                        .await;
                                    }
                                }
                            }
                        }
                    }

                    let r_spiral = if rim_spec.is_some() && !rim_top_needs_cut {
                        if tight_collar_used {
                            (r_innermost_collar - 0.55 * eff_unreachable_step).max(0.2)
                        } else if ring_chains.len() == 1 && !ring_chains[0].reversible {
                            (r_rim_contact - 0.55 * op.stepover).max(0.2)
                        } else {
                            r_rim_contact
                        }
                    } else if full_continuous && op.rest_machining {
                        let mut max_r = 0.0_f64;
                        let mut any_n = false;
                        for i in 0..n_cells {
                            if grid.cut_mask[i] && rest_diff[i] > 0.012 {
                                any_n = true;
                                max_r = max_r.max(grid.radius_map[i] as f64);
                            }
                        }
                        if any_n {
                            (max_r + 2.0 * op.stepover).min(r_limit)
                        } else {
                            r_limit
                        }
                    } else {
                        r_limit
                    };

                    let active_mask_opt = if skip_finished {
                        let rest_diff_sp = if !ring_chains.is_empty() {
                            if let Some(ref sp_stock) = spiral_stock {
                                let c_sp = compute_surface_contact_z_with_accel_async(
                                    sp_stock,
                                    grid.ny,
                                    grid.nx,
                                    &phys_kernel.di,
                                    &phys_kernel.dj,
                                    &phys_kernel.dz,
                                    accel,
                                )
                                .await;
                                c_sp.iter()
                                    .zip(z_cl_work.iter())
                                    .map(|(&c, &z)| c - z)
                                    .collect::<Vec<f32>>()
                            } else {
                                rest_diff.clone()
                            }
                        } else {
                            rest_diff.clone()
                        };
                        let thresh = op.rest_threshold as f32;
                        let raw_rest: Vec<bool> = (0..n_cells)
                            .map(|i| {
                                grid.cut_mask[i] && z_cl_work[i] < -1e-4 && rest_diff_sp[i] > thresh
                            })
                            .collect();
                        let dil_r = ((op.stepover / dx).round() as usize).clamp(1, 8);
                        let mut dil = dilate_bool_mask(&raw_rest, grid.ny, grid.nx, dil_r);
                        for i in 0..n_cells {
                            dil[i] &= grid.cut_mask[i];
                        }
                        Some(dil)
                    } else {
                        None
                    };

                    let mut spiral_chains = generate_spiral_chains(
                        z_main_surf,
                        active_mask_opt.as_deref(),
                        grid,
                        op.stepover,
                        outside_in,
                        r_spiral,
                        main_role,
                        rim_spec.as_ref(),
                        Some(&z_cl_work),
                        spiral_grp,
                        reverse_dir,
                        if rim_spec.is_some() {
                            Some(&z_cl_int_work)
                        } else {
                            None
                        },
                        rim_top_needs_cut,
                    );
                    if skip_finished && spiral_chains.len() > 2 {
                        spiral_chains = order_chains_nearest_neighbor(spiral_chains);
                    }

                    // Phase-align outer circular rim collar to spiral start/end
                    if !tight_collar_used && !ring_chains.is_empty() {
                        if let Some(ref spec) = rim_spec {
                            if r_rim_contact > 0.25 {
                                let anchor_theta = if outside_in {
                                    spiral_chains
                                        .first()
                                        .and_then(|c| c.points.first())
                                        .map(|p| (p[1] as f64).atan2(p[0] as f64))
                                        .unwrap_or(0.0)
                                } else {
                                    spiral_chains
                                        .last()
                                        .and_then(|c| c.points.last())
                                        .map(|p| (p[1] as f64).atan2(p[0] as f64))
                                        .unwrap_or(0.0)
                                };
                                ring_chains = generate_circular_rim_chains(
                                    r_rim_contact,
                                    z_main_surf,
                                    grid,
                                    main_role,
                                    Some(spec),
                                    if skip_finished {
                                        Some(&rest_diff)
                                    } else {
                                        None
                                    },
                                    if skip_finished {
                                        op.rest_threshold
                                    } else {
                                        0.0
                                    },
                                    anchor_theta,
                                    true,
                                    ring_grp,
                                    Some(r_rim_contact),
                                    reverse_dir,
                                );
                            }
                        }
                    }

                    if outside_in {
                        chains.extend(ring_chains);
                        chains.extend(spiral_chains);
                    } else {
                        chains.extend(spiral_chains);
                        chains.extend(ring_chains);
                    }
                } else {
                    // RasterFinish or RestDetail
                    let mut collar_chains: Vec<CutChain> = Vec::new();
                    let mut r_scan_main = r_limit;

                    if let Some(ref spec) = rim_spec {
                        if r_rim_contact > 0.25 {
                            if !rim_top_needs_cut {
                                let ring_step =
                                    op.stepover * if skip_finished { 0.85 } else { 1.0 };
                                let use_tight_rim = rim_annulus_unreachable && tighten_unreachable;
                                let max_collar = if skip_finished {
                                    let denom = if use_tight_rim {
                                        eff_unreachable_step
                                    } else {
                                        ring_step
                                    }
                                    .max(0.015);
                                    (((1.30 / denom).ceil() as usize) + 2)
                                        .clamp(4, if use_tight_rim { 64 } else { 36 })
                                } else if use_tight_rim {
                                    ((((r_rim_contact - later_r_rim_contact_max.max(0.25))
                                        / eff_unreachable_step.max(0.01))
                                    .ceil() as usize)
                                        + 2)
                                    .clamp(2, 64)
                                } else {
                                    2
                                };

                                let mut r_innermost_full: Option<f64> = None;
                                let mut cur_ang = 0.0_f64;
                                let mut had_active_ring = false;
                                let mut r_k = r_rim_contact;
                                let eff_rest_thresh = op.rest_threshold.max(0.008);

                                for k_ring in 0..max_collar {
                                    if r_k <= 0.25 {
                                        break;
                                    }
                                    let in_unreach_rim = use_tight_rim
                                        && r_k > (later_r_rim_contact_max
                                            - 0.5 * eff_unreachable_step);
                                    let step_k = if in_unreach_rim {
                                        eff_unreachable_step
                                    } else {
                                        ring_step
                                    };

                                    let mut emit_overlap_and_stop = false;
                                    if skip_finished && k_ring >= 1 {
                                        let mut d_max_k = 0.0_f64;
                                        for s in 0..90 {
                                            let th = (2.0 * PI) * ((s as f64) / 90.0);
                                            let d = bilinear_sample(
                                                &rest_diff,
                                                grid.ny,
                                                grid.nx,
                                                r_k * th.cos(),
                                                r_k * th.sin(),
                                                x0,
                                                y0,
                                                dx,
                                            );
                                            if d > d_max_k {
                                                d_max_k = d;
                                            }
                                        }
                                        if d_max_k <= eff_rest_thresh {
                                            if had_active_ring {
                                                emit_overlap_and_stop = true;
                                            } else if k_ring >= 2 {
                                                break;
                                            }
                                        }
                                    }

                                    let rc = generate_circular_rim_chains(
                                        r_k,
                                        z_main_surf,
                                        grid,
                                        main_role,
                                        Some(spec),
                                        if !skip_finished || emit_overlap_and_stop {
                                            None
                                        } else {
                                            Some(&rest_diff)
                                        },
                                        if !skip_finished || emit_overlap_and_stop {
                                            0.0
                                        } else {
                                            eff_rest_thresh
                                        },
                                        cur_ang,
                                        true,
                                        main_grp,
                                        Some(r_rim_contact),
                                        reverse_dir,
                                    );
                                    if rc.is_empty() {
                                        if emit_overlap_and_stop || (skip_finished && k_ring >= 2) {
                                            break;
                                        }
                                        r_k -= step_k;
                                        continue;
                                    }
                                    if !emit_overlap_and_stop {
                                        had_active_ring = true;
                                    }
                                    let last_pt = *rc.last().unwrap().points.last().unwrap();
                                    cur_ang = (last_pt[1] as f64).atan2(last_pt[0] as f64);
                                    if rc.len() == 1 && !rc[0].reversible {
                                        r_innermost_full = Some(r_k);
                                    }
                                    collar_chains.extend(rc);
                                    if emit_overlap_and_stop {
                                        break;
                                    }
                                    if !skip_finished && use_tight_rim && !in_unreach_rim {
                                        break;
                                    }
                                    r_k -= step_k;
                                }

                                if let Some(r_in_full) = r_innermost_full {
                                    let last_step = if use_tight_rim
                                        && r_in_full
                                            >= (later_r_rim_contact_max - eff_unreachable_step)
                                    {
                                        eff_unreachable_step
                                    } else {
                                        op.stepover
                                    };
                                    r_scan_main = (r_in_full - 0.55 * last_step).max(0.2);
                                } else {
                                    r_scan_main = r_rim_contact;
                                }
                            } else {
                                let rc = generate_circular_rim_chains(
                                    r_rim_contact,
                                    z_main_surf,
                                    grid,
                                    main_role,
                                    Some(spec),
                                    if skip_finished {
                                        Some(&rest_diff)
                                    } else {
                                        None
                                    },
                                    if skip_finished {
                                        op.rest_threshold.max(0.008)
                                    } else {
                                        0.0
                                    },
                                    0.0,
                                    true,
                                    main_grp,
                                    Some(r_rim_contact),
                                    reverse_dir,
                                );
                                collar_chains.extend(rc);
                            }
                        }
                    }

                    let mut prior_smooth = pre_chains;
                    prior_smooth.extend(collar_chains.iter().cloned());
                    chains.extend(collar_chains);

                    let active_mask_opt = if skip_finished {
                        let eff_thresh = op.rest_threshold.max(0.008) as f32;
                        let rem_diff = if !prior_smooth.is_empty() {
                            let mut stage_stock = planning_stock.clone();
                            let segs_sm = chains_to_segments(&prior_smooth);
                            if !segs_sm.is_empty() {
                                stamp_toolpath_into_stock_with_accel_async(
                                    &mut stage_stock,
                                    grid.ny,
                                    grid.nx,
                                    &segs_sm,
                                    x0,
                                    y0,
                                    dx,
                                    &phys_params,
                                    accel,
                                )
                                .await;
                            }
                            let c_after = compute_surface_contact_z_with_accel_async(
                                &stage_stock,
                                grid.ny,
                                grid.nx,
                                &phys_kernel.di,
                                &phys_kernel.dj,
                                &phys_kernel.dz,
                                accel,
                            )
                            .await;
                            c_after
                                .iter()
                                .zip(z_cl_work.iter())
                                .map(|(&c, &z)| c - z)
                                .collect::<Vec<f32>>()
                        } else {
                            rest_diff.clone()
                        };
                        let raw_rest: Vec<bool> = (0..n_cells)
                            .map(|i| {
                                grid.cut_mask[i] && z_cl_work[i] < -1e-4 && rem_diff[i] > eff_thresh
                            })
                            .collect();
                        if raw_rest.iter().any(|&b| b) {
                            let dil_r = ((0.85 * op.stepover / dx).round() as usize).clamp(1, 6);
                            let mut dil = dilate_bool_mask(&raw_rest, grid.ny, grid.nx, dil_r);
                            for i in 0..n_cells {
                                dil[i] &= grid.cut_mask[i];
                            }
                            Some(dil)
                        } else {
                            None
                        }
                    } else {
                        Some(
                            (0..n_cells)
                                .map(|i| grid.cut_mask[i] && z_cl_work[i] < -1e-4)
                                .collect(),
                        )
                    };

                    if let Some(active_mask) = active_mask_opt {
                        if r_scan_main > 0.2 && active_mask.iter().any(|&b| b) {
                            let mut main_chains = generate_scanline_chains(
                                z_main_surf,
                                &active_mask,
                                grid,
                                op.stepover,
                                op.raster_angle_deg,
                                main_role,
                                r_scan_main,
                                true,
                                rim_spec.as_ref(),
                                Some(&z_cl_work),
                                main_grp + 200,
                                reverse_dir,
                                if rim_spec.is_some() {
                                    Some(&z_cl_int_work)
                                } else {
                                    None
                                },
                                rim_top_needs_cut,
                            );
                            if skip_finished && main_chains.len() > 2 {
                                main_chains = order_chains_nearest_neighbor(main_chains);
                            }
                            chains.extend(main_chains);
                        }
                    }
                }
            }

            z_cl = z_cl_work;
            z_cl_interior = Some(z_cl_int_work);
        }
    }

    let moves = if let Some(dm) = direct_moves {
        dm
    } else {
        // Polar area mask clipping (if enabled)
        chains = clip_chains_to_polar_area_mask(chains, op);

        // Link chains into gouge-free moves
        let use_rim_for_link = rim_spec.is_some() && !rim_top_needs_cut;
        link_chains_into_moves(
            &chains,
            &contact_initial,
            &z_cl,
            grid,
            blank,
            op,
            if use_rim_for_link {
                z_cl_interior.as_deref()
            } else {
                None
            },
            if use_rim_for_link {
                rim_spec.as_ref()
            } else {
                None
            },
        )
    };

    // Stamp executed cut & plunge moves into stock_work
    let seg_arr = moves_to_cut_plunge_segments(&moves);
    if !seg_arr.is_empty() {
        stamp_toolpath_into_stock_with_accel_async(
            &mut stock_work,
            grid.ny,
            grid.nx,
            &seg_arr,
            x0,
            y0,
            dx,
            &phys_params,
            accel,
        )
        .await;
        if op.strategy == StrategyType::ChamferRim {
            for i in 0..n_cells {
                if !grid.blank_mask[i] {
                    stock_work[i] = current_stock_z[i];
                }
            }
        }
    }

    // Compute stats
    let rapid_feed = 2500.0_f64;
    let mut cut_dist = 0.0_f64;
    let mut pre_cut_dist = 0.0_f64;
    let mut main_cut_dist = 0.0_f64;
    let mut plunge_dist = 0.0_f64;
    let mut rapid_dist = 0.0_f64;

    let mut cut_time_min = 0.0_f64;
    let mut plunge_time_min = 0.0_f64;

    for w in moves.windows(2) {
        let d = ((w[1].x - w[0].x).powi(2)
            + (w[1].y - w[0].y).powi(2)
            + (w[1].z - w[0].z).powi(2))
        .sqrt();
        match w[1].kind {
            MoveKind::Cut => {
                cut_dist += d;
                cut_time_min += d / w[1].feed_override.unwrap_or(op.feed_xy).max(1.0);
                if w[1].role == ChainRole::PreRelief {
                    pre_cut_dist += d;
                } else {
                    main_cut_dist += d;
                }
            }
            MoveKind::Plunge => {
                plunge_dist += d;
                plunge_time_min += d / w[1].feed_override.unwrap_or(op.feed_z).max(1.0);
            }
            MoveKind::Rapid | MoveKind::Skim => rapid_dist += d,
        }
    }

    let est_minutes = cut_time_min + plunge_time_min + (rapid_dist / rapid_feed);
    let est_sec = est_minutes * 60.0 * 1.15;

    let mut vol_sum = 0.0_f64;
    let mut rest_thick = vec![0.0_f32; n_cells];
    let mut cut_cells = 0usize;
    let mut uncut_cells = 0usize;

    for i in 0..n_cells {
        if grid.blank_mask[i] {
            let removed = (current_stock_z[i] - stock_work[i]).max(0.0) as f64;
            vol_sum += removed;
        }
        if grid.cut_mask[i] {
            cut_cells += 1;
            let rt = (stock_work[i] - target_z[i]).max(0.0);
            rest_thick[i] = rt;
            if rt > 0.02 {
                uncut_cells += 1;
            }
        }
    }
    let vol_removed = vol_sum * dx * dx;
    let uncut_pct = 100.0 * (uncut_cells as f64) / (cut_cells.max(1) as f64);

    let saved_pct = if naive_cut_length_estimate > 1.0 && cut_dist < naive_cut_length_estimate {
        100.0 * (1.0 - cut_dist / naive_cut_length_estimate)
    } else {
        0.0
    };

    let stats = OperationStats {
        operation_id: op.id.clone(),
        operation_name: op.name.clone(),
        tool_name: tool.name.clone(),
        strategy: op.strategy.as_str().to_string(),
        cut_distance_mm: round1(cut_dist),
        rapid_distance_mm: round1(rapid_dist),
        plunge_distance_mm: round1(plunge_dist),
        estimated_time_sec: round1(est_sec),
        pre_relief_passes,
        pre_relief_cut_mm: round1(pre_cut_dist),
        main_cut_mm: round1(main_cut_dist),
        air_cut_saved_pct: round1(saved_pct.max(0.0)),
        volume_removed_mm3: round2(vol_removed),
        remaining_uncut_area_pct: round1(uncut_pct),
        overload_segment_count,
        max_radial_engagement_mm: round2(max_radial_engagement_mm),
        warnings: op_warnings,
    };

    OperationResult {
        op_id: op.id.clone(),
        moves,
        stats,
        stock_after: stock_work,
        rest_thickness: rest_thick,
        grid_nx: grid.nx,
        grid_ny: grid.ny,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_operation(
    op: &OperationParams,
    tool: &ToolDefinition,
    target_z: &[f32],
    current_stock_z: &[f32],
    grid: &CoinGrid,
    blank: &BlankSetup,
    face_depth: f64,
    side_setup: Option<&SideReliefSetup>,
    later_ops: Option<&[(OperationParams, ToolDefinition)]>,
    reachability_cache: Option<&mut ReachabilityCache>,
    accel: Option<&dyn ComputeAccelerator>,
) -> OperationResult {
    let adapter = SyncAcceleratorAdapter(accel);
    poll_ready(plan_operation_async(
        op,
        tool,
        target_z,
        current_stock_z,
        grid,
        blank,
        face_depth,
        side_setup,
        later_ops,
        reachability_cache,
        Some(&adapter),
        None,
    ))
}

// ---------------------------------------------------------------------------
// 3. Client Packing & Op-by-Op Streaming Pipeline
// ---------------------------------------------------------------------------

fn encode_f32_segs_b64(segs: &[f32]) -> String {
    if segs.is_empty() {
        return String::new();
    }
    let mut bytes = Vec::with_capacity(segs.len() * 4);
    for &v in segs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    BASE64_STANDARD.encode(&bytes)
}

pub fn pack_moves_for_client(moves: &[ToolpathMove]) -> PackedPaths {
    if moves.len() < 2 {
        return PackedPaths::default();
    }

    let mut cut_segs: Vec<f32> = Vec::new();
    let mut chamfer_segs: Vec<f32> = Vec::new();
    let mut pre_segs: Vec<f32> = Vec::new();
    let mut rapid_segs: Vec<f32> = Vec::new();
    let mut overload_segs: Vec<f32> = Vec::new();

    for w in moves.windows(2) {
        let coords = [
            w[0].x as f32,
            w[0].y as f32,
            w[0].z as f32,
            w[1].x as f32,
            w[1].y as f32,
            w[1].z as f32,
        ];
        if w[1].kind == MoveKind::Cut {
            match w[1].role {
                ChainRole::PreRelief => pre_segs.extend_from_slice(&coords),
                ChainRole::Chamfer => chamfer_segs.extend_from_slice(&coords),
                ChainRole::Overload => overload_segs.extend_from_slice(&coords),
                _ => cut_segs.extend_from_slice(&coords),
            }
        } else {
            rapid_segs.extend_from_slice(&coords);
        }
    }

    PackedPaths {
        cut_b64: encode_f32_segs_b64(&cut_segs),
        cut_seg_count: cut_segs.len() / 6,
        chamfer_b64: encode_f32_segs_b64(&chamfer_segs),
        chamfer_seg_count: chamfer_segs.len() / 6,
        prerelief_b64: encode_f32_segs_b64(&pre_segs),
        prerelief_seg_count: pre_segs.len() / 6,
        rapid_b64: encode_f32_segs_b64(&rapid_segs),
        rapid_seg_count: rapid_segs.len() / 6,
        overload_b64: encode_f32_segs_b64(&overload_segs),
        overload_seg_count: overload_segs.len() / 6,
    }
}

#[derive(Default, Clone, Copy)]
pub struct SideToolpathExtras<'a> {
    /// Optional pre-built target Z surface (e.g. with post-rim `rim_only` overlays applied).
    pub target_z_override: Option<&'a [f32]>,
    /// Optional second image grid (same shape as `norm_relief`) for `aniso_mapping_mode == "two_image_flip"`.
    pub aniso_image_b: Option<&'a [f32]>,
    /// Optional pre-evaluated `(op_id, scalar_norm, mask_u8)` for `blend == "anisotropic"` overlays.
    pub aniso_overlay_by_op: Option<&'a [(String, Vec<f32>, Vec<u8>)]>,
    /// Optional pre-evaluated per-layer `blend == "anisotropic"` overlay fields (preserving per-layer island randomization).
    pub aniso_overlay_layers_by_op: Option<&'a [(String, Vec<AnisoOverlayLayerField>)]>,
}

pub async fn generate_side_toolpaths_stream_async(
    project: &CoinProject,
    side: &str,
    norm_relief: &[f32],
    accel: Option<&dyn AsyncComputeAccelerator>,
    max_grid_side: usize,
    on_event: impl FnMut(ToolpathStreamEvent),
) -> Result<Vec<OperationResult>, String> {
    generate_side_toolpaths_stream_async_with_extras(
        project,
        side,
        norm_relief,
        SideToolpathExtras::default(),
        accel,
        max_grid_side,
        on_event,
    )
    .await
}

pub async fn generate_side_toolpaths_stream_async_with_extras(
    project: &CoinProject,
    side: &str,
    norm_relief: &[f32],
    extras: SideToolpathExtras<'_>,
    accel: Option<&dyn AsyncComputeAccelerator>,
    max_grid_side: usize,
    mut on_event: impl FnMut(ToolpathStreamEvent),
) -> Result<Vec<OperationResult>, String> {
    let side_setup = if side == "reverse" {
        &project.reverse
    } else {
        &project.obverse
    };
    let ops = if side == "reverse" {
        &project.operations_reverse
    } else {
        &project.operations_obverse
    };

    let grid = create_coin_grid(&project.blank, max_grid_side);
    let expected_len = grid.ny * grid.nx;
    if norm_relief.len() != expected_len {
        return Err(format!(
            "norm_relief length {} does not match grid {}x{} ({})",
            norm_relief.len(),
            grid.ny,
            grid.nx,
            expected_len
        ));
    }

    let target_z = match extras.target_z_override {
        Some(tz) if tz.len() == expected_len => tz.to_vec(),
        _ => build_target_surface_z(norm_relief, &grid, side_setup),
    };
    let (target_z_b64, target_grid_w, target_grid_h) =
        encode_grid_f32_b64(&target_z, grid.ny, grid.nx, DISPLAY_GRID_MAX_DIM);

    let tool_map: HashMap<&str, &ToolDefinition> = project
        .tools
        .iter()
        .map(|t| (t.id.as_str(), t))
        .collect();

    let run_ops: Vec<&OperationParams> = ops.iter().filter(|o| o.enabled).collect();
    for op in &run_ops {
        if !tool_map.contains_key(op.tool_id.as_str()) {
            return Err(format!(
                "Operation '{}' references unknown tool_id '{}'",
                op.id, op.tool_id
            ));
        }
    }

    let requested_dx = project.blank.grid_resolution;
    let effective_dx =
        compute_effective_grid_resolution(project.blank.diameter, requested_dx, max_grid_side);

    let warnings: Vec<String> = Vec::new();
    let total_ops = run_ops.len();

    on_event(ToolpathStreamEvent::Init {
        side: side.to_string(),
        total_ops,
        grid_width: target_grid_w,
        grid_height: target_grid_h,
        x_min: grid.xs[0] as f64,
        x_max: grid.xs[grid.nx - 1] as f64,
        y_min: grid.ys[0] as f64,
        y_max: grid.ys[grid.ny - 1] as f64,
        blank_diameter: project.blank.diameter,
        blank_thickness: project.blank.thickness,
        cut_radius: grid.cut_radius(),
        requested_grid_resolution: requested_dx,
        effective_grid_resolution: round6(effective_dx),
        face_depth: side_setup.face_depth,
        target_z_b64,
        reused_op_ids: Vec::new(),
        stale_op_ids: Vec::new(),
        warnings: warnings.clone(),
    });

    // Build later finishing ops list per operation index
    let mut later_ops_by_idx: Vec<Vec<(OperationParams, ToolDefinition)>> =
        vec![Vec::new(); total_ops];
    for i in 0..total_ops {
        for j in (i + 1)..total_ops {
            let later = run_ops[j];
            if matches!(
                later.strategy,
                StrategyType::SpiralFinish
                    | StrategyType::RasterFinish
                    | StrategyType::RestDetail
            ) {
                let t = tool_map[later.tool_id.as_str()];
                later_ops_by_idx[i].push(((*later).clone(), (*t).clone()));
            }
        }
    }

    let mut active_stock = vec![0.0_f32; expected_len];
    let mut reachability_cache = ReachabilityCache::default();
    let mut results = Vec::with_capacity(total_ops);
    let mut computed_op_ids = Vec::with_capacity(total_ops);

    for (i, &op) in run_ops.iter().enumerate() {
        let tool = tool_map[op.tool_id.as_str()];
        let later_slice = if later_ops_by_idx[i].is_empty() {
            None
        } else {
            Some(later_ops_by_idx[i].as_slice())
        };

        let op_aniso_ov = extras.aniso_overlay_by_op.and_then(|list| {
            list.iter()
                .find(|(oid, _, _)| oid == &op.id)
                .map(|(_, s, m)| (s.as_slice(), m.as_slice()))
        });
        let op_aniso_ov_layers = extras.aniso_overlay_layers_by_op.and_then(|list| {
            list.iter()
                .find(|(oid, _)| oid == &op.id)
                .map(|(_, layers)| layers.as_slice())
        });
        let res = plan_operation_async_with_aniso_b(
            op,
            tool,
            &target_z,
            &active_stock,
            &grid,
            &project.blank,
            side_setup.face_depth,
            Some(side_setup),
            later_slice,
            Some(&mut reachability_cache),
            accel,
            Some(norm_relief),
            extras.aniso_image_b,
            op_aniso_ov,
            op_aniso_ov_layers,
        )
        .await;
        active_stock = res.stock_after.clone();

        let (stock_b64, gw, gh) =
            encode_grid_f32_b64(&res.stock_after, grid.ny, grid.nx, DISPLAY_GRID_MAX_DIM);
        let (rest_b64, _, _) =
            encode_grid_f32_b64(&res.rest_thickness, grid.ny, grid.nx, DISPLAY_GRID_MAX_DIM);
        let payload = StreamOperationPayload {
            op_id: op.id.clone(),
            stats: res.stats.clone(),
            paths: pack_moves_for_client(&res.moves),
            stock_after_b64: stock_b64,
            rest_thickness_b64: rest_b64,
            grid_width: gw,
            grid_height: gh,
        };
        computed_op_ids.push(op.id.clone());

        on_event(ToolpathStreamEvent::Op {
            index: i,
            total_ops,
            cached: false,
            operation: payload,
        });

        results.push(res);
    }

    let total_time_sec: f64 = results.iter().map(|r| r.stats.estimated_time_sec).sum();
    let total_cut_mm: f64 = results.iter().map(|r| r.stats.cut_distance_mm).sum();

    on_event(ToolpathStreamEvent::Done {
        side: side.to_string(),
        total_estimated_time_sec: round1(total_time_sec),
        total_cut_distance_mm: round1(total_cut_mm),
        reused_op_ids: Vec::new(),
        computed_op_ids,
        stale_op_ids: Vec::new(),
        warnings,
    });

    Ok(results)
}

pub fn generate_side_toolpaths_stream(
    project: &CoinProject,
    side: &str,
    norm_relief: &[f32],
    accel: Option<&dyn ComputeAccelerator>,
    max_grid_side: usize,
    on_event: impl FnMut(ToolpathStreamEvent),
) -> Result<Vec<OperationResult>, String> {
    generate_side_toolpaths_stream_with_extras(
        project,
        side,
        norm_relief,
        SideToolpathExtras::default(),
        accel,
        max_grid_side,
        on_event,
    )
}

pub fn generate_side_toolpaths_stream_with_extras(
    project: &CoinProject,
    side: &str,
    norm_relief: &[f32],
    extras: SideToolpathExtras<'_>,
    accel: Option<&dyn ComputeAccelerator>,
    max_grid_side: usize,
    on_event: impl FnMut(ToolpathStreamEvent),
) -> Result<Vec<OperationResult>, String> {
    let adapter = SyncAcceleratorAdapter(accel);
    poll_ready(generate_side_toolpaths_stream_async_with_extras(
        project,
        side,
        norm_relief,
        extras,
        Some(&adapter),
        max_grid_side,
        on_event,
    ))
}

// ---------------------------------------------------------------------------
// 4. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::generate_procedural_coin_relief;
    use crate::kernels::CpuAccelerator;
    use crate::models::{default_coin_project, default_makera_tools};

    fn test_project_fast() -> (CoinProject, CoinGrid, Vec<f32>, Vec<f32>) {
        let mut proj = default_coin_project();
        proj.blank.diameter = 20.0;
        proj.blank.thickness = 2.5;
        proj.blank.rim_margin = 0.5;
        proj.blank.grid_resolution = 0.15;
        proj.obverse.relief_depth = 0.60;
        proj.obverse.face_depth = 0.20;
        proj.obverse.top_offset = 0.10;
        proj.obverse.add_coin_rim = true;
        proj.obverse.rim_width = 1.4;
        proj.obverse.smoothing_sigma = 0.2;

        let grid = create_coin_grid(&proj.blank, 201);
        let norm_relief =
            generate_procedural_coin_relief(&grid, "obverse", "Y", Some(&proj.obverse));
        let target_z = build_target_surface_z(&norm_relief, &grid, &proj.obverse);
        (proj, grid, norm_relief, target_z)
    }

    fn find_tool(id: &str) -> ToolDefinition {
        default_makera_tools()
            .into_iter()
            .find(|t| t.id == id)
            .expect("tool exists")
    }

    #[test]
    fn test_all_six_strategies_and_zero_gouge() {
        let (proj, grid, _norm_relief, target_z) = test_project_fast();
        let accel = CpuAccelerator;
        let n = grid.ny * grid.nx;
        let mut stock = vec![0.0_f32; n];

        let ops_and_tools: Vec<(OperationParams, ToolDefinition)> = vec![
            (
                OperationParams {
                    id: "op_face".into(),
                    name: "Face Top".into(),
                    tool_id: "t1_flat_3175".into(),
                    strategy: StrategyType::FaceTop,
                    stepover: 1.5,
                    max_stepdown: 0.10,
                    ..OperationParams::default()
                },
                find_tool("t1_flat_3175"),
            ),
            (
                OperationParams {
                    id: "op_rough".into(),
                    name: "Waterline Rough".into(),
                    tool_id: "t2_flat_150".into(),
                    strategy: StrategyType::WaterlineRough,
                    stepover: 0.70,
                    max_stepdown: 0.20,
                    stock_to_leave_z: 0.05,
                    stock_to_leave_xy: 0.05,
                    ..OperationParams::default()
                },
                find_tool("t2_flat_150"),
            ),
            (
                OperationParams {
                    id: "op_spiral".into(),
                    name: "Spiral Finish".into(),
                    tool_id: "t3_ball_100".into(),
                    strategy: StrategyType::SpiralFinish,
                    stepover: 0.25,
                    max_stepdown: 0.20,
                    smart_multi_depth: true,
                    ..OperationParams::default()
                },
                find_tool("t3_ball_100"),
            ),
            (
                OperationParams {
                    id: "op_raster".into(),
                    name: "Raster Finish".into(),
                    tool_id: "t3_ball_100".into(),
                    strategy: StrategyType::RasterFinish,
                    stepover: 0.30,
                    max_stepdown: 0.20,
                    smart_multi_depth: false,
                    ..OperationParams::default()
                },
                find_tool("t3_ball_100"),
            ),
            (
                OperationParams {
                    id: "op_rest".into(),
                    name: "Rest Detail".into(),
                    tool_id: "t5_vbit_020_30deg".into(),
                    strategy: StrategyType::RestDetail,
                    stepover: 0.18,
                    max_stepdown: 0.20,
                    rest_threshold: 0.015,
                    ..OperationParams::default()
                },
                find_tool("t5_vbit_020_30deg"),
            ),
            (
                OperationParams {
                    id: "op_chamfer".into(),
                    name: "Chamfer Rim".into(),
                    tool_id: "t18_chamfer_010_90deg".into(),
                    strategy: StrategyType::ChamferRim,
                    chamfer_inner: true,
                    chamfer_outer: true,
                    chamfer_width: 0.15,
                    chamfer_tip_offset: 0.05,
                    max_stepdown: 0.10,
                    ..OperationParams::default()
                },
                find_tool("t18_chamfer_010_90deg"),
            ),
        ];

        for (op, tool) in &ops_and_tools {
            let res = plan_operation(
                op,
                tool,
                &target_z,
                &stock,
                &grid,
                &proj.blank,
                proj.obverse.face_depth,
                Some(&proj.obverse),
                None,
                None,
                Some(&accel),
            );
            assert!(
                !res.moves.is_empty(),
                "Strategy {:?} should produce moves",
                op.strategy
            );
            assert!(
                res.stats.cut_distance_mm > 0.0,
                "Strategy {:?} should have positive cut distance",
                op.strategy
            );

            // Zero-gouge verification for non-chamfer strategies
            if op.strategy != StrategyType::ChamferRim {
                let mut max_gouge = 0.0_f32;
                for i in 0..n {
                    if grid.cut_mask[i] {
                        let gouge = target_z[i] - res.stock_after[i];
                        if gouge > max_gouge {
                            max_gouge = gouge;
                        }
                    }
                }
                assert!(
                    max_gouge <= 0.012,
                    "Strategy {:?} gouged target surface by {:.5} mm",
                    op.strategy,
                    max_gouge
                );
            }

            stock = res.stock_after;
        }
    }

    #[test]
    fn test_area_mask_r_min() {
        let (proj, grid, _norm_relief, target_z) = test_project_fast();
        let tool = find_tool("t3_ball_100");
        let r_min = 4.0;
        let op = OperationParams {
            id: "op_masked".into(),
            name: "Masked Spiral".into(),
            tool_id: tool.id.clone(),
            strategy: StrategyType::SpiralFinish,
            stepover: 0.30,
            max_stepdown: 0.20,
            smart_multi_depth: false,
            area_mask_enabled: true,
            area_mask_r_min: Some(r_min),
            area_mask_r_max: Some(7.5),
            area_mask_angle_min_deg: Some(300.0),
            area_mask_angle_max_deg: Some(60.0),
            ..OperationParams::default()
        };
        let stock = vec![0.0_f32; grid.ny * grid.nx];
        let res = plan_operation(
            &op,
            &tool,
            &target_z,
            &stock,
            &grid,
            &proj.blank,
            proj.obverse.face_depth,
            Some(&proj.obverse),
            None,
            None,
            None,
        );
        assert!(!res.moves.is_empty());
        let cut_moves: Vec<&ToolpathMove> = res
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(!cut_moves.is_empty());
        for m in cut_moves {
            let r = m.x.hypot(m.y);
            assert!(
                r >= r_min - 0.02 && r <= 7.5 + 0.02,
                "Cut move radius {r:.4} outside [{r_min}, 7.5]"
            );
            let deg = m.y.atan2(m.x).to_degrees().rem_euclid(360.0);
            assert!(
                deg >= 299.0 || deg <= 61.0,
                "Cut move angle {deg:.2} outside wrap-around [300, 60]"
            );
        }
    }

    #[test]
    fn test_area_mask_cartesian() {
        let (proj, grid, _norm_relief, target_z) = test_project_fast();
        let tool = find_tool("t3_ball_100");
        let op = OperationParams {
            id: "op_masked_xy".into(),
            name: "Masked Cartesian Spiral".into(),
            tool_id: tool.id.clone(),
            strategy: StrategyType::SpiralFinish,
            stepover: 0.30,
            max_stepdown: 0.20,
            smart_multi_depth: false,
            area_mask_enabled: true,
            area_mask_mode: AreaMaskMode::Cartesian,
            area_mask_x_min: Some(-4.0),
            area_mask_x_max: Some(6.0),
            area_mask_y_min: Some(-3.0),
            area_mask_y_max: Some(5.0),
            ..OperationParams::default()
        };
        let stock = vec![0.0_f32; grid.ny * grid.nx];
        let res = plan_operation(
            &op,
            &tool,
            &target_z,
            &stock,
            &grid,
            &proj.blank,
            proj.obverse.face_depth,
            Some(&proj.obverse),
            None,
            None,
            None,
        );
        assert!(!res.moves.is_empty());
        let cut_moves: Vec<&ToolpathMove> = res
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(!cut_moves.is_empty());
        for m in cut_moves {
            assert!(
                m.x >= -4.0 - 0.02 && m.x <= 6.0 + 0.02 && m.y >= -3.0 - 0.02 && m.y <= 5.0 + 0.02,
                "Cut move ({:.4}, {:.4}) outside Cartesian box [-4, 6] x [-3, 5]",
                m.x,
                m.y
            );
        }
    }

    #[test]
    fn test_chamfer_rim_to_edge_emits_draft_rings() {
        let (mut proj, _, _, _) = test_project_fast();
        proj.obverse.face_depth = 0.0;
        let grid = create_coin_grid(&proj.blank, 201);
        let norm_relief =
            generate_procedural_coin_relief(&grid, "obverse", "Y", Some(&proj.obverse));
        let target_z = build_target_surface_z(&norm_relief, &grid, &proj.obverse);

        let tool = find_tool("t5_vbit_020_30deg");
        let op = OperationParams {
            id: "op_vbit_draft".into(),
            name: "Spiral VBit Draft".into(),
            tool_id: tool.id.clone(),
            strategy: StrategyType::SpiralFinish,
            stepover: 0.25,
            max_stepdown: 0.20,
            smart_multi_depth: false,
            chamfer_rim_to_edge: true,
            ..OperationParams::default()
        };
        let stock = vec![0.0_f32; grid.ny * grid.nx];
        let res = plan_operation(
            &op,
            &tool,
            &target_z,
            &stock,
            &grid,
            &proj.blank,
            0.0,
            Some(&proj.obverse),
            None,
            None,
            None,
        );
        let packed = pack_moves_for_client(&res.moves);
        assert!(
            packed.chamfer_seg_count > 0,
            "chamfer_rim_to_edge should emit chamfer draft rings"
        );
        assert!(!packed.chamfer_b64.is_empty());
    }

    #[test]
    fn test_finish_unreachable_regions_reduces_rest() {
        let (mut proj, _, _, _) = test_project_fast();
        proj.obverse.face_depth = 0.0;
        let grid = create_coin_grid(&proj.blank, 151);
        let norm_relief =
            generate_procedural_coin_relief(&grid, "obverse", "Y", Some(&proj.obverse));
        let target_z = build_target_surface_z(&norm_relief, &grid, &proj.obverse);

        let ball = find_tool("t3_ball_100");
        let vbit = find_tool("t5_vbit_020_30deg");
        let later_op = OperationParams {
            id: "later_vbit".into(),
            name: "Later VBit".into(),
            tool_id: vbit.id.clone(),
            strategy: StrategyType::RestDetail,
            stepover: 0.07,
            max_stepdown: 0.15,
            ..OperationParams::default()
        };
        let op_ball = OperationParams {
            id: "ball_finish".into(),
            name: "Ball Finish".into(),
            tool_id: ball.id.clone(),
            strategy: StrategyType::SpiralFinish,
            stepover: 0.25,
            max_stepdown: 0.20,
            stock_to_leave_z: 0.06,
            stock_to_leave_xy: 0.06,
            smart_multi_depth: false,
            finish_unreachable_regions: true,
            ..OperationParams::default()
        };

        let stock = vec![0.0_f32; grid.ny * grid.nx];
        let mut cache = ReachabilityCache::default();
        let res = plan_operation(
            &op_ball,
            &ball,
            &target_z,
            &stock,
            &grid,
            &proj.blank,
            0.0,
            Some(&proj.obverse),
            Some(&[(later_op, vbit)]),
            Some(&mut cache),
            None,
        );
        assert!(!res.moves.is_empty());
        assert!(res.stats.cut_distance_mm > 0.0);
    }

    #[test]
    fn test_generate_side_toolpaths_stream_event_schema() {
        let (mut proj, _grid, norm_relief, _) = test_project_fast();
        proj.operations_obverse = vec![
            OperationParams {
                id: "obv_rough".into(),
                name: "Rough".into(),
                enabled: true,
                tool_id: "t2_flat_150".into(),
                strategy: StrategyType::WaterlineRough,
                stepover: 0.80,
                max_stepdown: 0.25,
                stock_to_leave_z: 0.05,
                stock_to_leave_xy: 0.05,
                ..OperationParams::default()
            },
            OperationParams {
                id: "obv_finish".into(),
                name: "Finish".into(),
                enabled: true,
                tool_id: "t3_ball_100".into(),
                strategy: StrategyType::SpiralFinish,
                stepover: 0.30,
                max_stepdown: 0.25,
                smart_multi_depth: false,
                ..OperationParams::default()
            },
        ];

        let accel = CpuAccelerator;
        let mut events: Vec<serde_json::Value> = Vec::new();
        let results = generate_side_toolpaths_stream(
            &proj,
            "obverse",
            &norm_relief,
            Some(&accel),
            201,
            |evt| {
                events.push(serde_json::to_value(&evt).expect("serialize event"));
            },
        )
        .expect("stream succeeds");

        assert_eq!(results.len(), 2);
        assert_eq!(events.len(), 4); // init + 2 ops + done

        assert_eq!(events[0]["event"], "init");
        assert_eq!(events[0]["side"], "obverse");
        assert_eq!(events[0]["total_ops"], 2);
        assert!(events[0]["target_z_b64"].as_str().unwrap().len() > 16);

        for idx in 0..2 {
            let ev = &events[idx + 1];
            assert_eq!(ev["event"], "op");
            assert_eq!(ev["index"], idx);
            assert_eq!(ev["total_ops"], 2);
            let op_obj = &ev["operation"];
            assert!(op_obj["op_id"].is_string());
            assert!(op_obj["stats"]["cut_distance_mm"].is_number());
            assert!(op_obj["paths"]["cut_b64"].is_string());
            assert!(op_obj["paths"]["chamfer_b64"].is_string());
            assert!(op_obj["paths"]["prerelief_b64"].is_string());
            assert!(op_obj["paths"]["rapid_b64"].is_string());
            assert!(op_obj["paths"]["cut_seg_count"].is_number());
            assert!(op_obj["paths"]["chamfer_seg_count"].is_number());
            assert!(op_obj["paths"]["prerelief_seg_count"].is_number());
            assert!(op_obj["paths"]["rapid_seg_count"].is_number());
            assert!(op_obj["stock_after_b64"].as_str().unwrap().len() > 16);
            assert!(op_obj["rest_thickness_b64"].as_str().unwrap().len() > 16);
            assert!(op_obj["grid_width"].as_u64().unwrap() > 0);
            assert!(op_obj["grid_height"].as_u64().unwrap() > 0);
        }

        assert_eq!(events[3]["event"], "done");
        assert_eq!(events[3]["side"], "obverse");
        assert!(events[3]["total_cut_distance_mm"].as_f64().unwrap() > 0.0);
        assert!(events[3]["total_estimated_time_sec"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn test_generate_side_toolpaths_stream_async_dispatches_accelerator() {
        use crate::kernels::{
            compute_surface_contact_z, compute_tool_achievable_surface, stamp_toolpath_into_stock,
            BoxFuture,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingAsyncAccel {
            contact_calls: AtomicUsize,
            achievable_calls: AtomicUsize,
            stamp_calls: AtomicUsize,
        }

        impl AsyncComputeAccelerator for CountingAsyncAccel {
            fn name(&self) -> &str {
                "counting-async-cpu"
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
                self.contact_calls.fetch_add(1, Ordering::Relaxed);
                let out = compute_surface_contact_z(heightfield, ny, nx, di, dj, dz);
                Box::pin(std::future::ready(Some(out)))
            }

            fn compute_tool_achievable_surface<'a>(
                &'a self,
                z_cl: &'a [f32],
                ny: usize,
                nx: usize,
                phys_kernel: &'a ToolKernel,
            ) -> BoxFuture<'a, Option<Vec<f32>>> {
                self.achievable_calls.fetch_add(1, Ordering::Relaxed);
                let out = compute_tool_achievable_surface(z_cl, ny, nx, phys_kernel);
                Box::pin(std::future::ready(Some(out)))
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
                self.stamp_calls.fetch_add(1, Ordering::Relaxed);
                stamp_toolpath_into_stock(stock_z, ny, nx, segments, x0, y0, dx, params);
                Box::pin(std::future::ready(true))
            }
        }

        let (mut proj, _grid, norm_relief, _) = test_project_fast();
        proj.operations_obverse = vec![
            OperationParams {
                id: "obv_rough".into(),
                name: "Rough".into(),
                enabled: true,
                tool_id: "t2_flat_150".into(),
                strategy: StrategyType::WaterlineRough,
                stepover: 0.80,
                max_stepdown: 0.25,
                stock_to_leave_z: 0.05,
                stock_to_leave_xy: 0.05,
                finish_unreachable_regions: true,
                ..OperationParams::default()
            },
            OperationParams {
                id: "obv_finish".into(),
                name: "Finish".into(),
                enabled: true,
                tool_id: "t3_ball_100".into(),
                strategy: StrategyType::SpiralFinish,
                stepover: 0.30,
                max_stepdown: 0.25,
                smart_multi_depth: false,
                ..OperationParams::default()
            },
        ];

        let sync_res = generate_side_toolpaths_stream(
            &proj,
            "obverse",
            &norm_relief,
            Some(&CpuAccelerator),
            201,
            |_| {},
        )
        .expect("sync stream succeeds");

        let counting = CountingAsyncAccel {
            contact_calls: AtomicUsize::new(0),
            achievable_calls: AtomicUsize::new(0),
            stamp_calls: AtomicUsize::new(0),
        };
        let async_res = poll_ready(generate_side_toolpaths_stream_async(
            &proj,
            "obverse",
            &norm_relief,
            Some(&counting),
            201,
            |_| {},
        ))
        .expect("async stream succeeds");

        assert!(counting.contact_calls.load(Ordering::Relaxed) > 0);
        assert!(counting.achievable_calls.load(Ordering::Relaxed) > 0);
        assert!(counting.stamp_calls.load(Ordering::Relaxed) > 0);
        assert_eq!(sync_res.len(), async_res.len());
        for (s, a) in sync_res.iter().zip(async_res.iter()) {
            assert_eq!(s.stats, a.stats);
            assert_eq!(s.stock_after, a.stock_after);
        }
    }

    fn make_parametric_test_setup() -> (BlankSetup, CoinGrid, Vec<f32>, Vec<f32>, ToolDefinition) {
        let blank = BlankSetup {
            diameter: 40.0,
            thickness: 3.0,
            rim_margin: 1.0,
            grid_resolution: 0.25,
            safe_z: 5.0,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 201);
        let n = grid.ny * grid.nx;
        let target_z = vec![-0.4_f32; n];
        let stock_z = vec![0.0_f32; n];
        let tool = ToolDefinition {
            id: "t_flat_100".into(),
            name: "1.0mm Flat".into(),
            tool_number: 1,
            tool_type: ToolType::Flat,
            category: Some(crate::models::ToolCategory::EndMill),
            diameter: 1.0,
            tip_diameter: 0.0,
            included_angle_deg: 30.0,
            flute_length: 4.0,
            flutes: 2,
            default_rpm: 12000,
            default_feed_xy: 300.0,
            default_feed_z: 100.0,
            default_stepdown: 0.1,
            default_stepover: 0.2,
            spring_loaded: false,
            material_presets: HashMap::new(),
        };
        (blank, grid, target_z, stock_z, tool)
    }

    #[test]
    fn test_parametric_closed_loop_multipass_stepdown() {
        let (blank, grid, target_z, stock_z, tool) = make_parametric_test_setup();
        let op = OperationParams {
            id: "op_param_loop".into(),
            name: "Closed Loop".into(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::ParametricCurve,
            stepover: 1.5, // wide stepover so no overload
            max_stepdown: 0.10,
            parametric_mode: "simple".into(),
            parametric_coord_mode: "polar".into(),
            parametric_units: "normalized".into(),
            parametric_z_ref: "blank".into(),
            parametric_z_mode: "depth_norm".into(),
            parametric_max_depth_mm: Some(0.30), // 3 passes of 0.10mm
            parametric_expr_a: "0.4".into(),
            parametric_expr_b: "tau * t".into(),
            parametric_expr_z: "1.0".into(),
            parametric_params: Vec::new(),
            parametric_t_min: 0.0,
            parametric_t_max: 1.0,
            parametric_curve_count: 1,
            parametric_chord_tol_mm: 0.05,
            parametric_clip_boundary: true,
            ..OperationParams::default()
        };

        let res = plan_operation(
            &op, &tool, &target_z, &stock_z, &grid, &blank, 0.0, None, None, None, None,
        );
        assert!(!res.moves.is_empty());
        // Closed loop must stay down between passes: only entry rapid(s) before first cut and 1 final retract rapid at end
        let first_cut = res.moves.iter().position(|m| m.kind == MoveKind::Cut).unwrap();
        let last_cut = res.moves.iter().rposition(|m| m.kind == MoveKind::Cut).unwrap();
        let mid_rapids = res.moves[first_cut..=last_cut]
            .iter()
            .filter(|m| m.kind == MoveKind::Rapid)
            .count();
        assert_eq!(mid_rapids, 0, "closed loop should not retract between passes");

        // Final depth reaches -0.30 mm and stock is stamped
        let min_z = res
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .map(|m| m.z)
            .fold(f64::INFINITY, f64::min);
        assert!((min_z - (-0.30)).abs() < 1e-4, "expected min_z=-0.30, got {min_z}");
        assert!(res.stats.volume_removed_mm3 > 1.0);
    }

    #[test]
    fn test_parametric_gap_retract() {
        let (blank, grid, target_z, stock_z, tool) = make_parametric_test_setup();
        // Dashed line: cuts on t in [0, 0.3] and [0.7, 1.0], gap (z=0) in middle
        let op = OperationParams {
            id: "op_param_gap".into(),
            name: "Dashed".into(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::ParametricCurve,
            stepover: 1.5,
            max_stepdown: 0.10,
            parametric_mode: "simple".into(),
            parametric_coord_mode: "cartesian".into(),
            parametric_units: "mm".into(),
            parametric_z_ref: "blank".into(),
            parametric_z_mode: "depth_norm".into(),
            parametric_max_depth_mm: Some(0.10),
            parametric_expr_a: "-10 + 20 * t".into(),
            parametric_expr_b: "0".into(),
            parametric_expr_z: "(t < 0.3 || t > 0.7) ? 1.0 : 0.0".into(),
            parametric_params: Vec::new(),
            parametric_t_min: 0.0,
            parametric_t_max: 1.0,
            parametric_curve_count: 1,
            parametric_chord_tol_mm: 0.05,
            ..OperationParams::default()
        };

        let res = plan_operation(
            &op, &tool, &target_z, &stock_z, &grid, &blank, 0.0, None, None, None, None,
        );
        let first_cut = res.moves.iter().position(|m| m.kind == MoveKind::Cut).unwrap();
        let last_cut = res.moves.iter().rposition(|m| m.kind == MoveKind::Cut).unwrap();
        let retract_rapids = res.moves[first_cut..=last_cut]
            .iter()
            .filter(|m| m.kind == MoveKind::Rapid && (m.z - blank.safe_z).abs() < 1e-4)
            .count();
        assert!(
            retract_rapids >= 1,
            "expected safe_z retract across non-cutting gap, got {retract_rapids}"
        );
    }

    #[test]
    fn test_parametric_boundary_and_area_mask_clip() {
        let (blank, grid, target_z, stock_z, tool) = make_parametric_test_setup();
        // Line from x=-30 to x=+30 with boundary clipping + cartesian area mask [-5, 5]
        let op = OperationParams {
            id: "op_param_clip".into(),
            name: "Clipped".into(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::ParametricCurve,
            stepover: 1.5,
            max_stepdown: 0.10,
            parametric_mode: "simple".into(),
            parametric_coord_mode: "cartesian".into(),
            parametric_units: "mm".into(),
            parametric_expr_a: "-30 + 60 * t".into(),
            parametric_expr_b: "0".into(),
            parametric_expr_z: "1.0".into(),
            parametric_params: Vec::new(),
            parametric_clip_boundary: true,
            area_mask_enabled: true,
            area_mask_mode: AreaMaskMode::Cartesian,
            area_mask_x_min: Some(-5.0),
            area_mask_x_max: Some(5.0),
            area_mask_y_min: Some(-2.0),
            area_mask_y_max: Some(2.0),
            ..OperationParams::default()
        };

        let res = plan_operation(
            &op, &tool, &target_z, &stock_z, &grid, &blank, 0.0, None, None, None, None,
        );
        let cut_moves: Vec<&ToolpathMove> =
            res.moves.iter().filter(|m| m.kind == MoveKind::Cut).collect();
        assert!(!cut_moves.is_empty());
        for mv in cut_moves {
            assert!(
                mv.x >= -5.01 && mv.x <= 5.01,
                "cut move x={} exceeded area mask [-5, 5]",
                mv.x
            );
            assert!(
                mv.x.hypot(mv.y) <= grid.cut_radius() + 0.02,
                "cut move exceeded cut_radius"
            );
        }
    }

    #[test]
    fn test_parametric_radial_engagement_throttle_and_warn() {
        let (blank, grid, target_z, stock_z, tool) = make_parametric_test_setup();
        // 1.0mm flat tool slotting full width (1.0mm) with stepover=0.30mm => overloaded!
        let mut op = OperationParams {
            id: "op_param_rad".into(),
            name: "Radial Check".into(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::ParametricCurve,
            stepover: 0.30,
            max_stepdown: 0.10,
            feed_xy: 400.0,
            feed_z: 100.0,
            parametric_mode: "script".into(),
            parametric_coord_mode: "cartesian".into(),
            parametric_units: "mm".into(),
            parametric_script_curves: Some(vec![vec![
                [-6.0, 0.0, 1.0],
                [-2.0, 0.0, 1.0],
                [2.0, 0.0, 1.0],
                [6.0, 0.0, 1.0],
            ]]),
            parametric_radial_check_mode: "throttle".into(),
            ..OperationParams::default()
        };

        let res_throttle = plan_operation(
            &op, &tool, &target_z, &stock_z, &grid, &blank, 0.0, None, None, None, None,
        );
        assert!(res_throttle.stats.overload_segment_count > 0);
        assert!(res_throttle.stats.max_radial_engagement_mm > 0.30 * 1.05);
        assert!(!res_throttle.stats.warnings.is_empty());
        let overloaded: Vec<&ToolpathMove> = res_throttle
            .moves
            .iter()
            .filter(|m| m.role == ChainRole::Overload)
            .collect();
        assert!(!overloaded.is_empty());
        for mv in &overloaded {
            let f = mv.feed_override.expect("throttle mode must set feed_override");
            assert!(
                f >= 400.0 * 0.25 - 1e-6 && f < 400.0,
                "expected throttled feed in [100, 400), got {f}"
            );
        }
        let packed = pack_moves_for_client(&res_throttle.moves);
        assert!(packed.overload_seg_count > 0);

        // Warn mode: still marks Overload role, does NOT throttle non-ramp cut moves
        op.parametric_radial_check_mode = "warn".into();
        let res_warn = plan_operation(
            &op, &tool, &target_z, &stock_z, &grid, &blank, 0.0, None, None, None, None,
        );
        assert!(res_warn.stats.overload_segment_count > 0);
        let unthrottled_overload = res_warn
            .moves
            .iter()
            .filter(|m| m.role == ChainRole::Overload && m.feed_override.is_none())
            .count();
        assert!(
            unthrottled_overload > 0,
            "warn mode should leave non-ramp overloaded moves unthrottled"
        );
    }

    #[test]
    fn test_anisotropic_engrave_flat_and_draped() {
        let blank = BlankSetup {
            diameter: 12.0,
            thickness: 3.0,
            rim_margin: 0.5,
            grid_resolution: 0.15,
            safe_z: 5.0,
            skim_clearance: 0.5,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 201);
        let n = grid.ny * grid.nx;
        let mut norm = vec![0.0_f32; n];
        for iy in 0..grid.ny {
            let y = grid.ys[iy] as f64;
            for ix in 0..grid.nx {
                let x = grid.xs[ix] as f64;
                if x.hypot(y) < 2.0 {
                    norm[iy * grid.nx + ix] = 0.8;
                }
            }
        }
        let mut side = SideReliefSetup::default();
        side.surface_mode = "anisotropic".to_string();
        side.face_depth = 0.1;
        side.top_offset = 0.10;
        side.relief_depth = 0.5;
        side.add_coin_rim = false;

        let target_z = build_target_surface_z(&norm, &grid, &side);
        for (idx, &in_cut) in grid.cut_mask.iter().enumerate() {
            if in_cut {
                assert!(
                    (target_z[idx] - (-0.1_f32)).abs() < 1e-5,
                    "flat aniso target_z should be -face_depth (-0.1), got {}",
                    target_z[idx]
                );
            }
        }
        let stock_z = vec![0.0_f32; n];
        let tool = ToolDefinition {
            id: "t_drag".into(),
            name: "Diamond Drag".into(),
            tool_number: 19,
            tool_type: ToolType::DiamondDrag,
            category: Some(crate::models::ToolCategory::Engraving),
            diameter: 3.175,
            tip_diameter: 0.05,
            included_angle_deg: 120.0,
            flute_length: 8.0,
            flutes: 1,
            default_rpm: 0,
            default_feed_xy: 600.0,
            default_feed_z: 150.0,
            default_stepdown: 0.03,
            default_stepover: 0.30,
            spring_loaded: true,
            material_presets: HashMap::new(),
        };

        // 1. Flat anisotropic side with stripe_phasor + sunburst preset
        let op_flat = OperationParams {
            id: "op_aniso_flat".into(),
            name: "Sunburst Drag".into(),
            tool_id: tool.id.clone(),
            strategy: StrategyType::AnisotropicEngrave,
            stepover: 0.35,
            rpm: 0,
            aniso_algorithm: "stripe_phasor".into(),
            aniso_source: "preset".into(),
            aniso_preset: "sunburst".into(),
            aniso_engrave_depth_mm: 0.05,
            ..OperationParams::default()
        };
        let res_flat = plan_operation(
            &op_flat,
            &tool,
            &target_z,
            &stock_z,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let cut_moves_flat: Vec<&ToolpathMove> = res_flat
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(!cut_moves_flat.is_empty());
        for mv in &cut_moves_flat {
            assert!(
                (mv.z - (-0.15)).abs() < 1e-4,
                "flat aniso cut Z should be -face_depth - engrave_depth = -0.15, got {}",
                mv.z
            );
        }

        // 2. Relief side with streamlines + field_only clearance
        side.surface_mode = "relief".to_string();
        let target_z = build_target_surface_z(&norm, &grid, &side);
        let op_drape = OperationParams {
            id: "op_aniso_drape".into(),
            name: "Field Streamlines".into(),
            tool_id: tool.id.clone(),
            strategy: StrategyType::AnisotropicEngrave,
            stepover: 0.35,
            rpm: 0,
            aniso_algorithm: "streamlines".into(),
            aniso_source: "preset".into(),
            aniso_preset: "concentric".into(),
            aniso_region_mask: "field_only".into(),
            aniso_clearance_mm: 0.4,
            aniso_engrave_depth_mm: 0.03,
            aniso_drape_on_relief: true,
            ..OperationParams::default()
        };
        let res_drape = plan_operation(
            &op_drape,
            &tool,
            &target_z,
            &stock_z,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let cut_moves_drape: Vec<&ToolpathMove> = res_drape
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(!cut_moves_drape.is_empty());
        for mv in &cut_moves_drape {
            let r = mv.x.hypot(mv.y);
            assert!(
                r >= 2.0,
                "field_only with clearance should avoid raised center island (r={r})"
            );
        }

        // 3. Flat anisotropic side with proud rim (`add_coin_rim=true`, `rim_width=1.5`, `top_offset=0.40`)
        side.surface_mode = "anisotropic".to_string();
        side.add_coin_rim = true;
        side.rim_width = 1.5;
        side.face_depth = 0.10;
        side.top_offset = 0.40;
        let r_inner = (grid.cut_radius() - side.rim_width).max(0.0);
        let target_z_proud = build_target_surface_z(&norm, &grid, &side);
        let mut saw_rim = false;
        let mut saw_inner = false;
        for (idx, &in_cut) in grid.cut_mask.iter().enumerate() {
            if !in_cut {
                continue;
            }
            if (grid.radius_map[idx] as f64) >= r_inner {
                saw_rim = true;
                assert!(
                    (target_z_proud[idx] - (-0.10_f32)).abs() < 1e-5,
                    "proud rim pixel should be at -0.10, got {}",
                    target_z_proud[idx]
                );
            } else {
                saw_inner = true;
                assert!(
                    (target_z_proud[idx] - (-0.50_f32)).abs() < 1e-5,
                    "recessed inner field pixel should be at -0.50, got {}",
                    target_z_proud[idx]
                );
            }
        }
        assert!(saw_rim && saw_inner);

        let op_proud = OperationParams {
            id: "op_aniso_proud".into(),
            name: "Proud Rim Drag".into(),
            tool_id: tool.id.clone(),
            strategy: StrategyType::AnisotropicEngrave,
            stepover: 0.35,
            rpm: 0,
            aniso_algorithm: "stripe_phasor".into(),
            aniso_source: "preset".into(),
            aniso_preset: "sunburst".into(),
            aniso_region_mask: "all".into(),
            aniso_clearance_mm: 0.25,
            aniso_engrave_depth_mm: 0.03,
            ..OperationParams::default()
        };
        let res_proud = plan_operation(
            &op_proud,
            &tool,
            &target_z_proud,
            &target_z_proud,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let cut_moves_proud: Vec<&ToolpathMove> = res_proud
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(!cut_moves_proud.is_empty());
        for mv in &cut_moves_proud {
            assert!(
                (mv.z - (-0.53)).abs() < 1e-4,
                "proud-rim aniso cut Z should be -0.53, got {}",
                mv.z
            );
            let r = mv.x.hypot(mv.y);
            assert!(
                r <= r_inner - 0.25 + grid.dx + 1e-3,
                "cut move at r={r:.3} intruded into proud rim wall (r_inner={r_inner:.3})"
            );
        }
        let skim_moves_proud: Vec<&ToolpathMove> = res_proud
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Skim)
            .collect();
        assert!(!skim_moves_proud.is_empty());
        for mv in &skim_moves_proud {
            assert!(
                mv.z > -0.10 + 1e-3,
                "skim move Z={} must clear proud rim top (-0.10)",
                mv.z
            );
        }
    }

    #[test]
    fn test_rim_engrave_cuts_strictly_on_rim_and_carves_stock() {
        use crate::geometry::apply_rim_only_overlay_to_z;

        let blank = BlankSetup {
            diameter: 26.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.15,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 513);
        let norm = vec![0.25_f32; grid.nx * grid.ny];
        let side = SideReliefSetup {
            face_depth: 0.10,
            top_offset: 0.10,
            relief_depth: 0.40,
            add_coin_rim: true,
            rim_width: 2.0,
            rim_height_ratio: 1.0,
            ..SideReliefSetup::default()
        };
        let mut target_z = build_target_surface_z(&norm, &grid, &side);
        let mut ov = vec![0.0_f32; grid.nx * grid.ny];
        for i in 0..grid.ny {
            for j in 0..grid.nx {
                let idx = i * grid.nx + j;
                ov[idx] = (0.5 + 0.5 * (grid.xs[j] as f64).sin()) as f32;
            }
        }
        apply_rim_only_overlay_to_z(&mut target_z, &ov, &grid, &side, "subtract", 0.12, false);

        let stock_before = vec![-(side.face_depth as f32); grid.nx * grid.ny];
        let tool = crate::models::default_coin_project()
            .tools
            .into_iter()
            .find(|t| t.id == "t14_vbit_010_60deg" || t.tool_type == ToolType::VEngrave)
            .expect("default_project must include t14_vbit_010_60deg");
        let op = OperationParams {
            id: "obv_op_rim_engrave".to_string(),
            name: "Rim Engrave".to_string(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::RimEngrave,
            stepover: 0.08,
            max_stepdown: 0.03,
            rpm: 9000,
            feed_xy: 300.0,
            feed_z: 50.0,
            rest_threshold: 0.01,
            skip_finished_areas: true,
            smart_multi_depth: true,
            ..OperationParams::default()
        };

        let res = plan_operation(
            &op,
            &tool,
            &target_z,
            &stock_before,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let r_outer = grid.cut_radius();
        let r_inner = r_outer - side.rim_width;
        let cut_moves: Vec<&ToolpathMove> = res
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(cut_moves.len() > 10, "expected non-empty rim_engrave cut moves");
        for mv in &cut_moves {
            let r = mv.x.hypot(mv.y);
            assert!(
                r >= r_inner - 1e-3 && r <= r_outer + 1e-3,
                "cut move r={r:.4} outside rim annulus [{r_inner:.4}, {r_outer:.4}]"
            );
        }
        let mut min_rim_stock = f32::INFINITY;
        for i in 0..grid.cut_mask.len() {
            if grid.cut_mask[i] {
                let r = grid.radius_map[i] as f64;
                if r >= r_inner + 0.1 && r <= r_outer - 0.1 {
                    min_rim_stock = min_rim_stock.min(res.stock_after[i]);
                }
            }
        }
        assert!(
            min_rim_stock < -(side.face_depth as f32) - 0.05,
            "expected rim stock to be carved below -0.15, got {min_rim_stock}"
        );
    }

    #[test]
    fn test_anisotropic_engrave_rim_only_flat_proud_rim_and_clearance() {
        let blank = BlankSetup {
            diameter: 28.0,
            thickness: 3.0,
            rim_margin: 0.5,
            grid_resolution: 0.15,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 513);
        let norm = vec![0.5_f32; grid.nx * grid.ny];
        let side = SideReliefSetup {
            surface_mode: "anisotropic".to_string(),
            face_depth: 0.10,
            top_offset: 0.35, // recessed inner floor at -0.45, proud rim top at -0.10
            relief_depth: 0.0,
            add_coin_rim: true,
            rim_width: 2.2,
            rim_height_ratio: 1.0,
            ..SideReliefSetup::default()
        };
        let target_z = build_target_surface_z(&norm, &grid, &side);
        let stock_before = vec![-(side.face_depth as f32); grid.nx * grid.ny];
        let tool = crate::models::default_coin_project()
            .tools
            .into_iter()
            .find(|t| t.tool_type == ToolType::DiamondDrag)
            .expect("default_project must include a diamond_drag tool");

        let op = OperationParams {
            id: "obv_op_aniso_rim".to_string(),
            name: "Aniso Rim".to_string(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::AnisotropicEngrave,
            stepover: 0.18,
            aniso_algorithm: "stripe_phasor".to_string(),
            aniso_engrave_depth_mm: 0.04,
            aniso_depth_mod_mm: 0.0,
            aniso_region_mask: "rim_only".to_string(),
            aniso_clearance_mm: 0.15,
            aniso_source: "preset".to_string(),
            aniso_preset: "sunburst".to_string(),
            aniso_preset_freq: 8.0,
            ..OperationParams::default()
        };

        let res = plan_operation(
            &op,
            &tool,
            &target_z,
            &stock_before,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let r_outer = grid.cut_radius(); // 13.5
        let r_inner = r_outer - side.rim_width; // 11.3
        let cut_moves: Vec<&ToolpathMove> = res
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(
            cut_moves.len() > 20,
            "expected non-empty rim_only anisotropic cut moves, got {}",
            cut_moves.len()
        );
        let expected_z = -(side.face_depth + op.aniso_engrave_depth_mm); // -0.14
        for mv in &cut_moves {
            let r = mv.x.hypot(mv.y);
            assert!(
                r >= r_inner - 0.15 && r <= r_outer + 0.15,
                "rim_only cut move r={r:.4} outside rim annulus [{r_inner:.4}, {r_outer:.4}]"
            );
            assert!(
                r >= r_inner - 0.15,
                "rim_only cut move leaked into inner field at r={r:.4}"
            );
            assert!(
                (mv.z - expected_z).abs() < 1e-3,
                "rim_only cut Z={:.4} must cut at proud rim top {expected_z:.4} (not recessed inner floor -{:.4})",
                mv.z,
                side.face_depth + side.top_offset + op.aniso_engrave_depth_mm
            );
        }

        // Excessive clearance (> rim_width / 2) must gracefully return empty without panicking
        let mut op_huge_clear = op.clone();
        op_huge_clear.aniso_clearance_mm = 5.0;
        let res_empty = plan_operation(
            &op_huge_clear,
            &tool,
            &target_z,
            &stock_before,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let cut_empty = res_empty
            .moves
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .count();
        assert_eq!(cut_empty, 0, "clearance > rim_width/2 should produce 0 cuts");
    }

    #[test]
    fn test_anisotropic_engrave_skip_dark_bg_three_zone_overlay() {
        let blank = BlankSetup {
            diameter: 40.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.25,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 513);
        let n = grid.nx * grid.ny;
        let mut norm = vec![0.0_f32; n];
        let mut ov_scalar = vec![0.0_f32; n];
        let mut ov_mask = vec![0_u8; n];

        for iy in 0..grid.ny {
            let y = grid.ys[iy] as f64;
            for ix in 0..grid.nx {
                let idx = iy * grid.nx + ix;
                if !grid.cut_mask[idx] {
                    continue;
                }
                let x = grid.xs[ix] as f64;
                let r = x.hypot(y);
                if r <= 5.0 {
                    // Zone 1: large center shape
                    norm[idx] = 0.9;
                } else {
                    // Field region (Zones 2 & 3)
                    ov_mask[idx] = 1;
                    let d_pos = (x - 11.0).hypot(y);
                    let d_neg = (x + 11.0).hypot(y);
                    if d_pos <= 3.0 || d_neg <= 3.0 {
                        // Zone 2: small background overlay shapes
                        ov_scalar[idx] = 0.85;
                    }
                }
            }
        }

        let side = SideReliefSetup {
            surface_mode: "anisotropic".to_string(),
            face_depth: 0.12,
            top_offset: 0.0,
            relief_depth: 0.0,
            add_coin_rim: false,
            ..SideReliefSetup::default()
        };
        let target_z = build_target_surface_z(&norm, &grid, &side);
        let tool = crate::models::default_coin_project()
            .tools
            .into_iter()
            .find(|t| t.tool_type == ToolType::DiamondDrag)
            .expect("default_project must include a diamond_drag tool");

        let ov_layer = AnisoOverlayLayerField {
            scalar: ov_scalar,
            mask: ov_mask,
            mask_mode: "field_only".to_string(),
            island_random_enabled: true,
            island_mode: "offset".to_string(),
            island_threshold: 0.12,
            island_seed: 42,
        };

        let op_skip = OperationParams {
            id: "obv_op_bg_shapes".to_string(),
            name: "Aniso BG Shapes".to_string(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::AnisotropicEngrave,
            stepover: 0.18,
            aniso_algorithm: "stripe_phasor".to_string(),
            aniso_engrave_depth_mm: 0.03,
            aniso_region_mask: "field_only".to_string(),
            aniso_field_threshold: 0.20,
            aniso_skip_dark_bg: true,
            aniso_dark_threshold: 0.12,
            aniso_clearance_mm: 0.0,
            aniso_source: "side_input".to_string(),
            ..OperationParams::default()
        };

        let (moves_skip, _warnings) = plan_anisotropic_engrave_moves(
            &op_skip,
            &tool,
            &target_z,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            Some(&norm),
            None,
            None,
            Some(std::slice::from_ref(&ov_layer)),
        );
        let cuts_skip: Vec<&ToolpathMove> = moves_skip
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .collect();
        assert!(
            cuts_skip.len() > 20,
            "expected cuts strictly inside Zone 2 shapes, got {}",
            cuts_skip.len()
        );
        let mut zone1_cuts = 0usize;
        let mut zone2_cuts = 0usize;
        let mut zone3_cuts = 0usize;
        for mv in &cuts_skip {
            let r = mv.x.hypot(mv.y);
            let d_min = (mv.x - 11.0).hypot(mv.y).min((mv.x + 11.0).hypot(mv.y));
            if r <= 5.0 {
                zone1_cuts += 1;
            } else if d_min <= 3.5 {
                zone2_cuts += 1;
            } else {
                zone3_cuts += 1;
            }
        }
        assert_eq!(zone1_cuts, 0, "Zone 1 (center shape) must have 0 cuts");
        assert_eq!(zone3_cuts, 0, "Zone 3 (empty flat background) must have 0 cuts");
        assert_eq!(zone2_cuts, cuts_skip.len());

        // Control: with aniso_skip_dark_bg = false, Zone 3 IS cut
        let mut op_no_skip = op_skip.clone();
        op_no_skip.aniso_skip_dark_bg = false;
        let (moves_all, _) = plan_anisotropic_engrave_moves(
            &op_no_skip,
            &tool,
            &target_z,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            Some(&norm),
            None,
            None,
            Some(std::slice::from_ref(&ov_layer)),
        );
        let zone3_no_skip = moves_all
            .iter()
            .filter(|m| m.kind == MoveKind::Cut)
            .filter(|m| {
                let r = m.x.hypot(m.y);
                let d_min = (m.x - 11.0).hypot(m.y).min((m.x + 11.0).hypot(m.y));
                r > 5.5 && d_min > 3.5
            })
            .count();
        assert!(
            zone3_no_skip > 20,
            "control without skip_dark_bg should cut in Zone 3, got {zone3_no_skip}"
        );
    }

    #[test]
    fn test_face_top_final_stepover_multi_level() {
        let blank = BlankSetup {
            diameter: 30.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.25,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 513);
        let n = grid.nx * grid.ny;
        let norm = vec![0.0_f32; n];
        let side = SideReliefSetup {
            face_depth: 0.20,
            top_offset: 0.0,
            relief_depth: 0.5,
            add_coin_rim: true,
            rim_width: 1.5,
            ..SideReliefSetup::default()
        };
        let target_z = build_target_surface_z(&norm, &grid, &side);
        let initial_stock = vec![0.0_f32; n];
        let tool = crate::models::default_coin_project()
            .tools
            .into_iter()
            .find(|t| t.tool_type == ToolType::Flat)
            .expect("default_project must include a flat endmill");

        let make_op = |final_step: Option<f64>| OperationParams {
            id: "obv_face_final_test".to_string(),
            name: "Face Top".to_string(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::FaceTop,
            stepover: 1.25,
            max_stepdown: 0.05,
            face_rim_mode: "single_ring".to_string(),
            face_rim_stepover: None,
            face_final_stepover: final_step,
            ..OperationParams::default()
        };

        let dist_by_level = |moves: &[ToolpathMove]| -> Vec<(f64, f64)> {
            let targets = [-0.05_f64, -0.10, -0.15, -0.20];
            let mut sums = vec![0.0_f64; targets.len()];
            let mut prev: Option<(f64, f64, f64)> = None;
            for m in moves {
                if let Some((px, py, pz)) = prev {
                    if m.kind == MoveKind::Cut && (m.z - pz).abs() < 1e-3 {
                        let d = (m.x - px).hypot(m.y - py);
                        for (idx, &zt) in targets.iter().enumerate() {
                            if (m.z - zt).abs() < 0.008 {
                                sums[idx] += d;
                                break;
                            }
                        }
                    }
                }
                prev = Some((m.x, m.y, m.z));
            }
            targets.into_iter().zip(sums).collect()
        };

        let res_fine = plan_operation(
            &make_op(Some(0.15)),
            &tool,
            &target_z,
            &initial_stock,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );
        let res_same = plan_operation(
            &make_op(None),
            &tool,
            &target_z,
            &initial_stock,
            &grid,
            &blank,
            side.face_depth,
            Some(&side),
            None,
            None,
            None,
        );

        let d_fine = dist_by_level(&res_fine.moves);
        let d_same = dist_by_level(&res_same.moves);

        // Intermediate Z levels (-0.05, -0.10, -0.15) must match baseline coarse stepover
        for i in 0..3 {
            assert!(
                d_fine[i].1 > 100.0,
                "intermediate level {:?} expected coarse cuts, got {:.2}",
                d_fine[i].0,
                d_fine[i].1
            );
            assert!(
                (d_fine[i].1 - d_same[i].1).abs() < 1e-2,
                "intermediate level {:?} should match baseline ({:.2} vs {:.2})",
                d_fine[i].0,
                d_fine[i].1,
                d_same[i].1
            );
        }

        // Final Z level (-0.20) with face_final_stepover=0.15 must be much finer (>> intermediate)
        let avg_inter = (d_fine[0].1 + d_fine[1].1 + d_fine[2].1) / 3.0;
        assert!(
            d_fine[3].1 > avg_inter * 4.0,
            "final level cut distance ({:.2}) should be >> intermediate ({:.2})",
            d_fine[3].1,
            avg_inter
        );
        // Baseline (face_final_stepover=None) keeps final level equal to intermediate levels
        assert!(
            (d_same[3].1 - d_same[0].1).abs() < 1e-2,
            "baseline final level ({:.2}) should match intermediate ({:.2})",
            d_same[3].1,
            d_same[0].1
        );

        // Stock stamping must cleanly reach -0.20 across the blank interior
        let max_err = grid
            .radius_map
            .iter()
            .enumerate()
            .filter(|(_, &r)| r <= 12.0)
            .map(|(i, _)| (res_fine.stock_after[i] + 0.20_f32).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 0.01,
            "stock_after should be stamped cleanly to -0.20 mm, max err={max_err:.4}"
        );
    }

    #[test]
    fn test_face_top_final_stepdown_and_feed_xy() {
        let mut proj = crate::models::default_coin_project();
        proj.blank = BlankSetup {
            diameter: 30.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.25,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&proj.blank, 513);
        let n = grid.nx * grid.ny;
        let norm = vec![0.0_f32; n];
        proj.obverse = SideReliefSetup {
            face_depth: 0.20,
            top_offset: 0.0,
            relief_depth: 0.5,
            add_coin_rim: true,
            rim_width: 1.5,
            ..SideReliefSetup::default()
        };
        let target_z = build_target_surface_z(&norm, &grid, &proj.obverse);
        let initial_stock = vec![0.0_f32; n];
        let tool = proj
            .tools
            .iter()
            .find(|t| t.tool_type == ToolType::Flat)
            .expect("default_project must include a flat endmill")
            .clone();

        let make_op = |final_feed: Option<f64>| OperationParams {
            id: "obv_face_final_sd_feed".to_string(),
            name: "Face Top".to_string(),
            enabled: true,
            tool_id: tool.id.clone(),
            strategy: StrategyType::FaceTop,
            stepover: 1.40,
            max_stepdown: 0.10,
            feed_xy: 300.0,
            feed_z: 100.0,
            face_rim_mode: "single_ring".to_string(),
            face_rim_stepover: None,
            face_final_stepover: Some(0.10),
            face_final_stepdown: Some(0.05),
            face_final_feed_xy: final_feed,
            ..OperationParams::default()
        };

        let op_fast = make_op(Some(600.0));
        let op_same = make_op(None);

        let res_fast = plan_operation(
            &op_fast,
            &tool,
            &target_z,
            &initial_stock,
            &grid,
            &proj.blank,
            proj.obverse.face_depth,
            Some(&proj.obverse),
            None,
            None,
            None,
        );
        let res_same = plan_operation(
            &op_same,
            &tool,
            &target_z,
            &initial_stock,
            &grid,
            &proj.blank,
            proj.obverse.face_depth,
            Some(&proj.obverse),
            None,
            None,
            None,
        );

        // Verify exact Z levels [-0.075, -0.150, -0.200]
        let mut z_levels: Vec<f64> = Vec::new();
        for m in &res_fast.moves {
            if m.kind == MoveKind::Cut && m.z < -1e-4 {
                if !z_levels.iter().any(|&z| (z - m.z).abs() < 1e-3) {
                    z_levels.push(m.z);
                }
            }
        }
        z_levels.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert_eq!(
            z_levels.len(),
            3,
            "expected exactly 3 Z levels [-0.075, -0.150, -0.200], got {z_levels:?}"
        );
        assert!((z_levels[0] - (-0.075)).abs() < 1e-3, "level 0 = {}", z_levels[0]);
        assert!((z_levels[1] - (-0.150)).abs() < 1e-3, "level 1 = {}", z_levels[1]);
        assert!((z_levels[2] - (-0.200)).abs() < 1e-3, "level 2 = {}", z_levels[2]);

        // Estimated time with faster final feed (600 vs 300) must be strictly lower
        assert!(
            res_fast.stats.estimated_time_sec < res_same.stats.estimated_time_sec * 0.8,
            "expected faster est time with F600 final pass ({:.1}s vs {:.1}s)",
            res_fast.stats.estimated_time_sec,
            res_same.stats.estimated_time_sec
        );

        // Export G-code and verify F300.0 on roughing passes (-0.075, -0.150) and F600.0 on final (-0.200)
        proj.operations_obverse = vec![op_fast.clone()];
        let files = crate::gcode::export_side_gcode(
            &proj,
            "obverse",
            std::slice::from_ref(&res_fast),
            None,
            None,
            false,
            0.0,
            true,
        );
        assert_eq!(files.len(), 1);
        let gcode = &files[0].content;

        let mut cur_z = proj.blank.safe_z;
        let mut cur_f = 0.0_f64;
        let mut rough_f300_count = 0usize;
        let mut final_f600_count = 0usize;
        let mut rough_bad_feed = 0usize;
        let mut final_bad_feed = 0usize;

        for line in gcode.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with("G1 ") {
                if trimmed.starts_with("G0 ") {
                    for tok in trimmed.split_whitespace() {
                        if let Some(z_str) = tok.strip_prefix('Z') {
                            if let Ok(z_val) = z_str.parse::<f64>() {
                                cur_z = z_val;
                            }
                        }
                    }
                }
                continue;
            }
            let mut has_xy = false;
            for tok in trimmed.split_whitespace() {
                if tok.starts_with('X') || tok.starts_with('Y') {
                    has_xy = true;
                } else if let Some(z_str) = tok.strip_prefix('Z') {
                    if let Ok(z_val) = z_str.parse::<f64>() {
                        cur_z = z_val;
                    }
                } else if let Some(f_str) = tok.strip_prefix('F') {
                    if let Ok(f_val) = f_str.parse::<f64>() {
                        cur_f = f_val;
                    }
                }
            }
            if has_xy {
                if (cur_z + 0.075).abs() < 0.002 || (cur_z + 0.150).abs() < 0.002 {
                    if (cur_f - 300.0).abs() < 0.5 {
                        rough_f300_count += 1;
                    } else {
                        rough_bad_feed += 1;
                    }
                } else if (cur_z + 0.200).abs() < 0.002 {
                    if (cur_f - 600.0).abs() < 0.5 {
                        final_f600_count += 1;
                    } else {
                        final_bad_feed += 1;
                    }
                }
            }
        }

        assert!(rough_f300_count > 10, "expected F300 roughing moves, got {rough_f300_count}");
        assert!(final_f600_count > 50, "expected F600 final moves, got {final_f600_count}");
        assert_eq!(rough_bad_feed, 0, "roughing passes had unexpected feedrate");
        assert_eq!(final_bad_feed, 0, "final pass had unexpected feedrate");
    }
}
