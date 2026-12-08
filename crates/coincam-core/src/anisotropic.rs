//! Anisotropic Appearance Fabrication core algorithms for CoinCAM.
//!
//! ## Physical Orientation & Shading Convention (shared with viewport Kajiya-Kay shader)
//! - Groove orientation `theta` is in `[0, PI)` radians (nematic: `theta` and `theta + PI`
//!   represent the same undirected groove tangent `T = (cos theta, sin theta, 0)`).
//! - Under top-down view `V = (0, 0, 1)` and light azimuth `light_az_rad` in XY, specular
//!   reflection from a micro-groove is **brightest** when the groove tangent is **perpendicular**
//!   to the light direction (`theta = light_az_rad + PI/2`) and **darkest** when **parallel**
//!   (`theta = light_az_rad`).
//! - Therefore, `"brightness"` mode maps normalized scalar brightness `v in [0, 1]` via:
//!   `theta = wrap_pi(light_az_rad + asin(sqrt(clamp(v, 0.0, 1.0))))`
//!   which satisfies `sin^2(theta - light_az_rad) == v`, matching a Kajiya-Kay anisotropic
//!   specular term proportional to `sin^2(theta - light_az)` linearly.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::f64::consts::PI;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const TWO_PI: f64 = 2.0 * PI;

fn default_45_f64() -> f64 {
    45.0
}
fn default_0_15_f64() -> f64 {
    0.15
}
fn default_0_70_f64() -> f64 {
    0.70
}
fn default_0_35_f64() -> f64 {
    0.35
}
fn default_24_f64() -> f64 {
    24.0
}
fn default_1_f64() -> f64 {
    1.0
}
fn default_90_f64() -> f64 {
    90.0
}
fn default_180_f64() -> f64 {
    180.0
}
fn default_6_f64() -> f64 {
    6.0
}
fn default_side_input() -> String {
    "side_input".to_string()
}
fn default_sunburst() -> String {
    "sunburst".to_string()
}
fn default_brightness() -> String {
    "brightness".to_string()
}
fn default_aniso_flip_mode() -> String {
    "smooth_blend".to_string()
}
fn default_0_50_f64() -> f64 {
    0.50
}
fn default_0_08_f32() -> f32 {
    0.08
}
fn default_island_mode() -> String {
    "offset".to_string()
}
fn default_0_12_f32() -> f32 {
    0.12
}
fn default_42_u32() -> u32 {
    42
}

/// Configuration for `compute_two_image_flip_field` (used by PyO3 & WASM JSON bindings).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TwoImageFlipConfig {
    #[serde(default = "default_aniso_flip_mode", alias = "aniso_flip_mode")]
    pub flip_mode: String,
    #[serde(default = "default_0_50_f64", alias = "aniso_flip_cell_mm")]
    pub cell_mm: f64,
    #[serde(default, alias = "aniso_flip_angle_a_deg")]
    pub angle_a_deg: f64,
    #[serde(default = "default_90_f64", alias = "aniso_flip_angle_b_deg")]
    pub angle_b_deg: f64,
    #[serde(default = "default_0_08_f32", alias = "aniso_flip_dark_thresh")]
    pub dark_thresh: f32,
    #[serde(default, alias = "aniso_flip_skip_dark")]
    pub skip_dark: bool,
}

impl Default for TwoImageFlipConfig {
    fn default() -> Self {
        Self {
            flip_mode: default_aniso_flip_mode(),
            cell_mm: 0.50,
            angle_a_deg: 0.0,
            angle_b_deg: 90.0,
            dark_thresh: 0.08,
            skip_dark: false,
        }
    }
}

/// Wrap an angle in radians into `[0, PI)`.
#[inline]
pub fn wrap_pi(angle: f64) -> f64 {
    let mut a = angle % PI;
    if a < 0.0 {
        a += PI;
    }
    if a >= PI {
        a -= PI;
    }
    a
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct RelightParams {
    #[serde(default = "default_45_f64")]
    pub azimuth_deg: f64,
    #[serde(default = "default_45_f64")]
    pub elevation_deg: f64,
    #[serde(default = "default_0_15_f64")]
    pub ambient: f64,
    #[serde(default = "default_0_70_f64")]
    pub diffuse: f64,
    #[serde(default = "default_0_35_f64")]
    pub specular: f64,
    #[serde(default = "default_24_f64")]
    pub shininess: f64,
    #[serde(default = "default_1_f64")]
    pub contrast: f64,
}

impl Default for RelightParams {
    fn default() -> Self {
        Self {
            azimuth_deg: 45.0,
            elevation_deg: 45.0,
            ambient: 0.15,
            diffuse: 0.70,
            specular: 0.35,
            shininess: 24.0,
            contrast: 1.0,
        }
    }
}

/// Configuration for `compute_anisotropic_field` (used by PyO3 & WASM JSON bindings).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AnisoFieldConfig {
    #[serde(default = "default_side_input")]
    pub source: String,
    #[serde(default = "default_sunburst")]
    pub preset: String,
    #[serde(default = "default_6_f64")]
    pub preset_freq: f64,
    #[serde(default = "default_brightness")]
    pub mapping_mode: String,
    #[serde(default = "default_90_f64")]
    pub light_azimuth_deg: f64,
    #[serde(default)]
    pub angle_min_deg: f64,
    #[serde(default = "default_180_f64")]
    pub angle_max_deg: f64,
    #[serde(default)]
    pub contour_perpendicular: bool,
    #[serde(default)]
    pub relight_enabled: bool,
    #[serde(default)]
    pub relight: RelightParams,
    // Optional flat relight overrides (convenience for callers passing flat JSON)
    #[serde(default)]
    pub relight_azimuth_deg: Option<f64>,
    #[serde(default)]
    pub relight_elevation_deg: Option<f64>,
    #[serde(default)]
    pub relight_ambient: Option<f64>,
    #[serde(default)]
    pub relight_diffuse: Option<f64>,
    #[serde(default)]
    pub relight_specular: Option<f64>,
    #[serde(default)]
    pub relight_shininess: Option<f64>,
    #[serde(default)]
    pub relight_contrast: Option<f64>,
    #[serde(default)]
    pub radius_mm: Option<f64>,
    #[serde(default, alias = "aniso_island_random_enabled")]
    pub island_random_enabled: bool,
    #[serde(default = "default_island_mode", alias = "aniso_island_mode")]
    pub island_mode: String,
    #[serde(default = "default_0_12_f32", alias = "aniso_island_threshold")]
    pub island_threshold: f32,
    #[serde(default = "default_42_u32", alias = "aniso_island_seed")]
    pub island_seed: u32,
}

impl Default for AnisoFieldConfig {
    fn default() -> Self {
        Self {
            source: default_side_input(),
            preset: default_sunburst(),
            preset_freq: 6.0,
            mapping_mode: default_brightness(),
            light_azimuth_deg: 90.0,
            angle_min_deg: 0.0,
            angle_max_deg: 180.0,
            contour_perpendicular: false,
            relight_enabled: false,
            relight: RelightParams::default(),
            relight_azimuth_deg: None,
            relight_elevation_deg: None,
            relight_ambient: None,
            relight_diffuse: None,
            relight_specular: None,
            relight_shininess: None,
            relight_contrast: None,
            radius_mm: None,
            island_random_enabled: false,
            island_mode: default_island_mode(),
            island_threshold: 0.12,
            island_seed: 42,
        }
    }
}

impl AnisoFieldConfig {
    pub fn effective_relight_params(&self) -> RelightParams {
        RelightParams {
            azimuth_deg: self.relight_azimuth_deg.unwrap_or(self.relight.azimuth_deg),
            elevation_deg: self
                .relight_elevation_deg
                .unwrap_or(self.relight.elevation_deg),
            ambient: self.relight_ambient.unwrap_or(self.relight.ambient),
            diffuse: self.relight_diffuse.unwrap_or(self.relight.diffuse),
            specular: self.relight_specular.unwrap_or(self.relight.specular),
            shininess: self.relight_shininess.unwrap_or(self.relight.shininess),
            contrast: self.relight_contrast.unwrap_or(self.relight.contrast),
        }
    }
}

// ============================================================================
// 1. Blinn-Phong Relighting of Scalar Heightfields
// ============================================================================

/// Evaluate Blinn-Phong shading on a normalized `[0, 1]` heightfield `grid` of shape `(h, w)`.
///
/// Surface normals are computed via central differences `(dz/dx, dz/dy)` using `res_mm` and
/// `relief_depth_mm`, evaluated with view vector `V = (0, 0, 1)`, contrast-adjusted around 0.5,
/// and clamped to `[0, 1]`.
pub fn relight_scalar_field(
    grid: &[f32],
    w: usize,
    h: usize,
    res_mm: f64,
    relief_depth_mm: f64,
    params: &RelightParams,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    if n == 0 || grid.len() < n {
        return Vec::new();
    }

    let dx = res_mm.max(1e-6);
    let depth = relief_depth_mm.max(0.0);

    let az = params.azimuth_deg.to_radians();
    let el = params.elevation_deg.clamp(0.0, 90.0).to_radians();
    let lx = el.cos() * az.cos();
    let ly = el.cos() * az.sin();
    let lz = el.sin();

    // Half-vector H = normalize(L + V) with V = (0, 0, 1)
    let hx_raw = lx;
    let hy_raw = ly;
    let hz_raw = lz + 1.0;
    let h_len = (hx_raw * hx_raw + hy_raw * hy_raw + hz_raw * hz_raw)
        .sqrt()
        .max(1e-12);
    let hx = hx_raw / h_len;
    let hy = hy_raw / h_len;
    let hz = hz_raw / h_len;

    let ambient = params.ambient;
    let diffuse = params.diffuse;
    let specular = params.specular;
    let shininess = params.shininess.max(1.0);
    let contrast = params.contrast;

    let compute_row = |iy: usize, row_out: &mut [f32]| {
        let ym = iy.saturating_sub(1);
        let yp = (iy + 1).min(h - 1);
        let span_y = ((yp - ym).max(1) as f64) * dx;
        let row_off = iy * w;
        let row_m = ym * w;
        let row_p = yp * w;

        for (ix, slot) in row_out.iter_mut().enumerate() {
            let xm = ix.saturating_sub(1);
            let xp = (ix + 1).min(w - 1);
            let span_x = ((xp - xm).max(1) as f64) * dx;

            let dz_dx = ((grid[row_off + xp] - grid[row_off + xm]) as f64 * depth) / span_x;
            let dz_dy = ((grid[row_p + ix] - grid[row_m + ix]) as f64 * depth) / span_y;

            let nx_raw = -dz_dx;
            let ny_raw = -dz_dy;
            let nz_raw = 1.0;
            let inv_len = 1.0 / (nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw).sqrt();
            let nx = nx_raw * inv_len;
            let ny = ny_raw * inv_len;
            let nz = nz_raw * inv_len;

            let ndotl = (nx * lx + ny * ly + nz * lz).max(0.0);
            let ndoth = (nx * hx + ny * hy + nz * hz).max(0.0);
            let spec = if ndotl > 0.0 && specular > 0.0 {
                specular * ndoth.powf(shininess)
            } else {
                0.0
            };

            let lit = ambient + diffuse * ndotl + spec;
            let contrasted = (0.5 + (lit - 0.5) * contrast).clamp(0.0, 1.0);
            *slot = contrasted as f32;
        }
    };

    let mut out = vec![0.0_f32; n];
    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(w)
            .enumerate()
            .for_each(|(iy, row)| compute_row(iy, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (iy, row) in out.chunks_mut(w).enumerate() {
            compute_row(iy, row);
        }
    }
    out
}

// ============================================================================
// 2. Orientation Field Mapping
// ============================================================================

/// Compute groove orientation field `theta` in `[0, PI)` radians per pixel.
///
/// Supported `mapping_mode` values:
/// - `"brightness"`: `theta = wrap_pi(light_az_rad + asin(sqrt(clamp(v, 0, 1))))`
///   (`v = 0` -> groove parallel to light -> darkest; `v = 1` -> perpendicular -> brightest).
/// - `"direct_angle"`: `theta = wrap_pi(deg2rad(angle_min_deg + v * (angle_max_deg - angle_min_deg)))`.
/// - `"contour_flow"`: Sobel gradient `(gx, gy)` -> tangent `atan2(gx, -gy)` (or `atan2(gy, gx)`
///   when `contour_perp` is true), smoothed via a double-angle vector field in flat regions.
#[allow(clippy::too_many_arguments)]
pub fn compute_orientation_field(
    scalar: &[f32],
    w: usize,
    h: usize,
    _res_mm: f64,
    mask: &[u8],
    mapping_mode: &str,
    light_az_deg: f64,
    angle_min_deg: f64,
    angle_max_deg: f64,
    contour_perp: bool,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    if n == 0 || scalar.len() < n {
        return Vec::new();
    }
    let has_mask = mask.len() >= n;
    let light_az_rad = light_az_deg.to_radians();

    match mapping_mode {
        "direct_angle" => {
            let mut out = vec![0.0_f32; n];
            let span = angle_max_deg - angle_min_deg;
            for i in 0..n {
                if has_mask && mask[i] == 0 {
                    out[i] = wrap_pi(light_az_rad) as f32;
                    continue;
                }
                let v = (scalar[i] as f64).clamp(0.0, 1.0);
                let deg = angle_min_deg + v * span;
                out[i] = wrap_pi(deg.to_radians()) as f32;
            }
            out
        }
        "contour_flow" => {
            // Compute Sobel gradient and encode as double-angle vector (mag * cos 2t, mag * sin 2t)
            let mut c2 = vec![0.0_f32; n];
            let mut s2 = vec![0.0_f32; n];

            let sample = |ix: isize, iy: isize| -> f64 {
                let cx = ix.clamp(0, (w - 1) as isize) as usize;
                let cy = iy.clamp(0, (h - 1) as isize) as usize;
                scalar[cy * w + cx] as f64
            };

            for iy in 0..h {
                let y = iy as isize;
                let row_off = iy * w;
                for ix in 0..w {
                    let x = ix as isize;
                    let idx = row_off + ix;
                    if has_mask && mask[idx] == 0 {
                        continue;
                    }
                    let tl = sample(x - 1, y - 1);
                    let tc = sample(x, y - 1);
                    let tr = sample(x + 1, y - 1);
                    let ml = sample(x - 1, y);
                    let mr = sample(x + 1, y);
                    let bl = sample(x - 1, y + 1);
                    let bc = sample(x, y + 1);
                    let br = sample(x + 1, y + 1);

                    let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
                    let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
                    let mag = gx.hypot(gy);
                    if mag > 1e-9 {
                        let ang = if contour_perp {
                            gy.atan2(gx)
                        } else {
                            gx.atan2(-gy)
                        };
                        let two_a = 2.0 * ang;
                        c2[idx] = (mag * two_a.cos()) as f32;
                        s2[idx] = (mag * two_a.sin()) as f32;
                    }
                }
            }

            // Smooth the double-angle field with a 2-pass separable box blur (radius 3)
            // so flat regions inherit coherent neighboring orientations.
            let c2_s = box_blur_2d(&c2, w, h, 3);
            let s2_s = box_blur_2d(&s2, w, h, 3);
            let c2_s2 = box_blur_2d(&c2_s, w, h, 3);
            let s2_s2 = box_blur_2d(&s2_s, w, h, 3);

            let fallback = wrap_pi(light_az_rad) as f32;
            let mut out = vec![fallback; n];
            for i in 0..n {
                if has_mask && mask[i] == 0 {
                    continue;
                }
                let vx = c2_s2[i] as f64;
                let vy = s2_s2[i] as f64;
                if vx * vx + vy * vy > 1e-12 {
                    out[i] = wrap_pi(0.5 * vy.atan2(vx)) as f32;
                }
            }
            out
        }
        _ => {
            // "brightness" (default): v=0 -> light_az (dark), v=1 -> light_az + PI/2 (bright)
            let mut out = vec![0.0_f32; n];
            for i in 0..n {
                if has_mask && mask[i] == 0 {
                    out[i] = wrap_pi(light_az_rad) as f32;
                    continue;
                }
                let v = (scalar[i] as f64).clamp(0.0, 1.0);
                let delta = v.sqrt().asin();
                out[i] = wrap_pi(light_az_rad + delta) as f32;
            }
            out
        }
    }
}

fn box_blur_2d(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if w == 0 || h == 0 || radius == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let mut tmp = vec![0.0_f32; w * h];
    // Horizontal pass
    for iy in 0..h {
        let row = &src[iy * w..(iy + 1) * w];
        let out_row = &mut tmp[iy * w..(iy + 1) * w];
        let mut acc = 0.0_f64;
        let mut cnt = 0usize;
        for kx in 0..=radius.min(w - 1) {
            acc += row[kx] as f64;
            cnt += 1;
        }
        out_row[0] = (acc / cnt as f64) as f32;
        for ix in 1..w {
            let add_idx = ix as isize + r;
            if add_idx < w as isize {
                acc += row[add_idx as usize] as f64;
                cnt += 1;
            }
            let sub_idx = ix as isize - r - 1;
            if sub_idx >= 0 {
                acc -= row[sub_idx as usize] as f64;
                cnt -= 1;
            }
            out_row[ix] = (acc / cnt.max(1) as f64) as f32;
        }
    }
    // Vertical pass
    let mut out = vec![0.0_f32; w * h];
    for ix in 0..w {
        let mut acc = 0.0_f64;
        let mut cnt = 0usize;
        for ky in 0..=radius.min(h - 1) {
            acc += tmp[ky * w + ix] as f64;
            cnt += 1;
        }
        out[ix] = (acc / cnt as f64) as f32;
        for iy in 1..h {
            let add_idx = iy as isize + r;
            if add_idx < h as isize {
                acc += tmp[add_idx as usize * w + ix] as f64;
                cnt += 1;
            }
            let sub_idx = iy as isize - r - 1;
            if sub_idx >= 0 {
                acc -= tmp[sub_idx as usize * w + ix] as f64;
                cnt -= 1;
            }
            out[iy * w + ix] = (acc / cnt.max(1) as f64) as f32;
        }
    }
    out
}

// ============================================================================
// 3. Procedural Preset Orientation Fields
// ============================================================================

/// Generate a procedural orientation field `theta` in `[0, PI)` radians.
///
/// Supported presets: `"sunburst"`, `"concentric"`, `"swirl"`, `"wave"`, `"checker"`, `"guilloche"`.
pub fn compute_preset_orientation_field(
    w: usize,
    h: usize,
    res_mm: f64,
    radius_mm: f64,
    preset: &str,
    freq: f64,
    light_az_deg: f64,
) -> Vec<f32> {
    let n = w.saturating_mul(h);
    if n == 0 {
        return Vec::new();
    }
    let dx = res_mm.max(1e-6);
    let r_ref = radius_mm.max(1e-3);
    let cx = 0.5 * (w.saturating_sub(1)) as f64;
    let cy = 0.5 * (h.saturating_sub(1)) as f64;
    let light_az_rad = light_az_deg.to_radians();
    let f = freq.max(0.1);

    let mut out = vec![0.0_f32; n];
    for iy in 0..h {
        let y = (iy as f64 - cy) * dx;
        let yn = y / r_ref;
        let row_off = iy * w;
        for ix in 0..w {
            let x = (ix as f64 - cx) * dx;
            let xn = x / r_ref;
            let rn = xn.hypot(yn);
            let phi = yn.atan2(xn);

            let theta = match preset {
                "concentric" => wrap_pi(phi + 0.5 * PI),
                "swirl" => wrap_pi(phi + 0.5 * PI - (0.35 + rn * f * 0.35)),
                "wave" => {
                    let mod_ang = 0.75 * (f * PI * xn).sin() * (0.5 * f * PI * yn).cos();
                    wrap_pi(light_az_rad + mod_ang)
                }
                "checker" => {
                    let gx = (xn * f).floor() as i64;
                    let gy = (yn * f).floor() as i64;
                    if ((gx + gy) & 1) == 0 {
                        wrap_pi(light_az_rad)
                    } else {
                        wrap_pi(light_az_rad + 0.5 * PI)
                    }
                }
                "guilloche" => {
                    let wave = 0.5 * (f * phi).sin() + 0.5 * (f * TWO_PI * rn).cos();
                    wrap_pi(phi + 0.5 * PI + 0.65 * wave)
                }
                // "sunburst" (default): radial rays from center
                _ => wrap_pi(phi),
            };
            out[row_off + ix] = theta as f32;
        }
    }
    out
}

/// High-level helper that evaluates `(theta, luminance)` from a scalar field, cut mask, and
/// `AnisoFieldConfig`. Used by both PyO3 and WASM bindings as well as `toolpath.rs`.
pub fn compute_anisotropic_field(
    scalar: &[f32],
    cut_mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    relief_depth_mm: f64,
    cfg: &AnisoFieldConfig,
) -> (Vec<f32>, Vec<f32>) {
    let n = w.saturating_mul(h);
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    if cfg.source == "preset" {
        let default_r = 0.5 * (w.min(h).saturating_sub(1)) as f64 * res_mm.max(1e-6);
        let radius_mm = cfg.radius_mm.unwrap_or(default_r).max(1e-3);
        let theta = compute_preset_orientation_field(
            w,
            h,
            res_mm,
            radius_mm,
            &cfg.preset,
            cfg.preset_freq,
            cfg.light_azimuth_deg,
        );
        let light_az_rad = cfg.light_azimuth_deg.to_radians();
        let has_mask = cut_mask.len() >= n;
        let mut lum = vec![0.0_f32; n];
        for i in 0..n {
            if has_mask && cut_mask[i] == 0 {
                continue;
            }
            let s = (theta[i] as f64 - light_az_rad).sin();
            lum[i] = (s * s).clamp(0.0, 1.0) as f32;
        }
        return (theta, lum);
    }

    let lum: Vec<f32> = if cfg.relight_enabled && relief_depth_mm > 1e-6 {
        let rp = cfg.effective_relight_params();
        relight_scalar_field(scalar, w, h, res_mm, relief_depth_mm, &rp)
    } else {
        scalar
            .iter()
            .take(n)
            .map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
            .collect()
    };

    let mut theta = compute_orientation_field(
        &lum,
        w,
        h,
        res_mm,
        cut_mask,
        &cfg.mapping_mode,
        cfg.light_azimuth_deg,
        cfg.angle_min_deg,
        cfg.angle_max_deg,
        cfg.contour_perpendicular,
    );

    if cfg.island_random_enabled {
        apply_island_random_orientation(
            &mut theta,
            &lum,
            cut_mask,
            w,
            h,
            res_mm,
            cfg.island_threshold,
            cfg.island_seed,
            &cfg.island_mode,
        );
    }

    (theta, lum)
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn hash_island_angle(seed: u32, qx: i32, qy: i32) -> f64 {
    let mut h = splitmix64(seed as u64);
    h = splitmix64(h ^ (qx as u32 as u64).wrapping_mul(0x9e37_79b1_85eb_ca87));
    h = splitmix64(h ^ (qy as u32 as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f));
    let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    wrap_pi(u * PI)
}

/// Assign each 8-connected foreground island (`mask[i] != 0 && scalar[i] > threshold`)
/// its own deterministic random groove orientation `delta_theta in [0, PI)`.
///
/// The random angle is derived from a splitmix64 hash of `(seed, qx, qy)` where
/// `(qx, qy)` is the island's physical coin-centered centroid quantized to `0.5 mm`
/// buckets, making the assignment invariant across preview, high-res toolpath, and WASM
/// grid resolutions.
///
/// - `mode == "flat"`: sets every pixel in the island to `delta_theta`.
/// - `mode == "offset"` (default): offsets every pixel by `wrap_pi(theta[i] + delta_theta)`.
/// Background pixels (`scalar[i] <= threshold`) are left untouched.
#[allow(clippy::too_many_arguments)]
pub fn apply_island_random_orientation(
    theta: &mut [f32],
    scalar: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    threshold: f32,
    seed: u32,
    mode: &str,
) {
    let n = w.saturating_mul(h);
    if n == 0 || theta.len() < n || scalar.len() < n {
        return;
    }
    let has_mask = mask.len() >= n;
    let dx = res_mm.max(1e-6);
    let half_w = 0.5 * (w.saturating_sub(1)) as f64;
    let half_h = 0.5 * (h.saturating_sub(1)) as f64;
    let is_flat = mode == "flat";

    let mut visited = vec![0_u8; n];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut component: Vec<usize> = Vec::new();

    for start in 0..n {
        if visited[start] != 0 {
            continue;
        }
        if has_mask && mask[start] == 0 {
            continue;
        }
        let sv = scalar[start];
        if !sv.is_finite() || sv <= threshold {
            continue;
        }

        visited[start] = 1;
        queue.clear();
        component.clear();
        queue.push_back(start);

        let mut sum_col: f64 = 0.0;
        let mut sum_row: f64 = 0.0;

        while let Some(idx) = queue.pop_front() {
            component.push(idx);
            let row = idx / w;
            let col = idx - row * w;
            sum_col += col as f64;
            sum_row += row as f64;

            let r_lo = row.saturating_sub(1);
            let r_hi = (row + 1).min(h - 1);
            let c_lo = col.saturating_sub(1);
            let c_hi = (col + 1).min(w - 1);

            for nr in r_lo..=r_hi {
                let row_off = nr * w;
                for nc in c_lo..=c_hi {
                    let nidx = row_off + nc;
                    if visited[nidx] != 0 {
                        continue;
                    }
                    if has_mask && mask[nidx] == 0 {
                        continue;
                    }
                    let nsv = scalar[nidx];
                    if nsv.is_finite() && nsv > threshold {
                        visited[nidx] = 1;
                        queue.push_back(nidx);
                    }
                }
            }
        }

        let count = component.len() as f64;
        if count <= 0.0 {
            continue;
        }
        let mean_col = sum_col / count;
        let mean_row = sum_row / count;
        let cx_mm = (mean_col - half_w) * dx;
        let cy_mm = (half_h - mean_row) * dx;
        let qx = (cx_mm * 2.0).round() as i32;
        let qy = (cy_mm * 2.0).round() as i32;
        let delta_theta = hash_island_angle(seed, qx, qy);

        if is_flat {
            let dt_f32 = delta_theta as f32;
            for &idx in &component {
                theta[idx] = dt_f32;
            }
        } else {
            for &idx in &component {
                theta[idx] = wrap_pi(theta[idx] as f64 + delta_theta) as f32;
            }
        }
    }
}

/// Compute a two-image directional ("flip") anisotropic orientation field that reveals
/// Image A under light azimuth `az_a_deg` and Image B under light azimuth `az_b_deg`.
///
/// Returns `(theta, out_mask, combined_lum)`:
/// - `theta`: groove tangent orientation in `[0, PI)` radians per pixel.
/// - `out_mask`: `0` outside `mask` or when `skip_dark && max(A, B) < dark_thresh`, else `1`.
/// - `combined_lum`: `max(A, B)` clamped to `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_two_image_flip_field(
    img_a: &[f32],
    img_b: &[f32],
    w: usize,
    h: usize,
    res_mm: f64,
    mask: &[u8],
    flip_mode: &str,
    cell_mm: f64,
    az_a_deg: f64,
    az_b_deg: f64,
    dark_thresh: f32,
    skip_dark: bool,
) -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let n = w.saturating_mul(h);
    if n == 0 || img_a.len() < n || img_b.len() < n {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let has_mask = mask.len() >= n;
    let dx = res_mm.max(1e-6);
    let eff_cell = cell_mm.max(1e-4);
    let cx = 0.5 * (w.saturating_sub(1)) as f64;
    let cy = 0.5 * (h.saturating_sub(1)) as f64;

    let az_a = az_a_deg.to_radians();
    let az_b = az_b_deg.to_radians();
    let theta_a = wrap_pi(az_a + 0.5 * PI);
    let theta_b = wrap_pi(az_b + 0.5 * PI);
    let fallback_theta = wrap_pi(az_a) as f32;

    // Shortest nematic arc from theta_b to theta_a in [-PI/2, PI/2)
    let mut delta_ba = theta_a - theta_b;
    while delta_ba >= 0.5 * PI {
        delta_ba -= PI;
    }
    while delta_ba < -0.5 * PI {
        delta_ba += PI;
    }

    let is_smooth = flip_mode != "adaptive_interleaved";
    let mut theta = vec![fallback_theta; n];
    let mut out_mask = vec![0_u8; n];
    let mut combined_lum = vec![0.0_f32; n];

    for iy in 0..h {
        let y_mm = (iy as f64 - cy) * dx;
        let cy_i = (y_mm / eff_cell).floor() as i64;
        let row_off = iy * w;
        for ix in 0..w {
            let idx = row_off + ix;
            if has_mask && mask[idx] == 0 {
                continue;
            }
            let a = if img_a[idx].is_finite() {
                (img_a[idx] as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let b = if img_b[idx].is_finite() {
                (img_b[idx] as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let max_ab = a.max(b);
            combined_lum[idx] = max_ab as f32;

            if skip_dark && (max_ab as f32) < dark_thresh {
                out_mask[idx] = 0;
                theta[idx] = fallback_theta;
                continue;
            }

            out_mask[idx] = 1;
            if is_smooth {
                let w_a = if a + b < 1e-4 {
                    0.5
                } else {
                    a.atan2(b) / (0.5 * PI)
                };
                theta[idx] = wrap_pi(theta_b + w_a * delta_ba) as f32;
            } else if a - b > 0.15 {
                theta[idx] = wrap_pi(az_a + a.sqrt().asin()) as f32;
            } else if b - a > 0.15 {
                theta[idx] = wrap_pi(az_b + b.sqrt().asin()) as f32;
            } else {
                let x_mm = (ix as f64 - cx) * dx;
                let cx_i = (x_mm / eff_cell).floor() as i64;
                if ((cx_i + cy_i) & 1) == 0 {
                    theta[idx] = wrap_pi(az_a + a.sqrt().asin()) as f32;
                } else {
                    theta[idx] = wrap_pi(az_b + b.sqrt().asin()) as f32;
                }
            }
        }
    }

    (theta, out_mask, combined_lum)
}

// ============================================================================
// 4. Region Masking with Exact Euclidean Clearance Erosion
// ============================================================================

/// Build a binary `u8` (`0` or `1`) region mask from `cut_mask` and normalized `base_relief_norm`.
///
/// - `"all"` / `"rim_only"`: returns `cut_mask` (normalized to `0`/`1`); radial rim/clearance
///   clipping is already applied when constructing `cut_mask`.
/// - `"field_only"`: pixels inside `cut_mask` where `base_relief_norm <= threshold`, eroded by
///   `clearance_mm` (exact Euclidean distance) from raised relief and outside `cut_mask`.
/// - `"model_only"`: pixels inside `cut_mask` where `base_relief_norm > threshold`, eroded by
///   `clearance_mm`.
#[allow(clippy::too_many_arguments)]
pub fn build_region_mask(
    cut_mask: &[u8],
    base_relief_norm: &[f32],
    w: usize,
    h: usize,
    res_mm: f64,
    region_mask: &str,
    threshold: f32,
    clearance_mm: f32,
) -> Vec<u8> {
    let n = w.saturating_mul(h);
    if n == 0 || cut_mask.len() < n {
        return Vec::new();
    }

    if region_mask == "all" || region_mask == "rim_only" || base_relief_norm.len() < n {
        return cut_mask[..n]
            .iter()
            .map(|&m| if m != 0 { 1 } else { 0 })
            .collect();
    }

    let want_model = region_mask == "model_only";
    let mut raw = vec![0_u8; n];
    for i in 0..n {
        if cut_mask[i] != 0 {
            let is_model = base_relief_norm[i] > threshold;
            if is_model == want_model {
                raw[i] = 1;
            }
        }
    }

    let clearance_px = (clearance_mm.max(0.0) as f64) / res_mm.max(1e-6);
    if clearance_px <= 1e-6 {
        return raw;
    }

    // Exact O(w*h) squared Euclidean Distance Transform (Felzenszwalb-Huttenlocher 2012)
    // Obstacle pixels (raw == 0) have distance 0; foreground pixels have +INF.
    let inf = 1e20_f32;
    let mut dt = vec![inf; n];
    for i in 0..n {
        if raw[i] == 0 {
            dt[i] = 0.0;
        }
    }

    // 1D EDT along rows
    let mut row_buf = vec![0.0_f32; w];
    let mut v = vec![0_usize; w.max(h)];
    let mut z = vec![0.0_f32; w.max(h) + 1];
    for iy in 0..h {
        let row_off = iy * w;
        edt_1d(&dt[row_off..row_off + w], &mut row_buf, &mut v, &mut z);
        dt[row_off..row_off + w].copy_from_slice(&row_buf);
    }

    // 1D EDT along columns
    let mut col_in = vec![0.0_f32; h];
    let mut col_out = vec![0.0_f32; h];
    for ix in 0..w {
        for iy in 0..h {
            col_in[iy] = dt[iy * w + ix];
        }
        edt_1d(&col_in, &mut col_out, &mut v, &mut z);
        for iy in 0..h {
            dt[iy * w + ix] = col_out[iy];
        }
    }

    let thresh_sq = (clearance_px * clearance_px) as f32;
    let mut eroded = vec![0_u8; n];
    for i in 0..n {
        if raw[i] != 0 && dt[i] > thresh_sq {
            eroded[i] = 1;
        }
    }
    eroded
}

/// 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        let qf = q as f32;
        loop {
            let r = v[k];
            let rf = r as f32;
            let s = ((fq + qf * qf) - (f[r] + rf * rf)) / (2.0 * (qf - rf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    k = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let r = v[k];
        let d = qf - r as f32;
        out[q] = d * d + f[r];
    }
}

// ============================================================================
// 5. Stripe Phasor Noise Path Generation
// ============================================================================

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
fn hash_2d_f64(ix: i32, iy: i32, seed: u32) -> f64 {
    let h = hash_u32(
        (ix as u32)
            .wrapping_mul(374_761_393)
            .wrapping_add((iy as u32).wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(2_246_822_519)),
    );
    (h as f64) / (u32::MAX as f64)
}

/// Bilinearly sample a nematic angle field `theta` in `[0, PI)` at world coordinates `(x, y)`
/// via double-angle `(cos 2t, sin 2t)` interpolation.
fn sample_theta_nematic(
    theta: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    x: f64,
    y: f64,
) -> Option<f64> {
    let cx = 0.5 * (w.saturating_sub(1)) as f64;
    let cy = 0.5 * (h.saturating_sub(1)) as f64;
    let fx = x / res_mm + cx;
    let fy = y / res_mm + cy;
    if fx < 0.0 || fy < 0.0 || fx > (w - 1) as f64 || fy > (h - 1) as f64 {
        return None;
    }
    let x0 = (fx.floor() as usize).min(w - 1);
    let y0 = (fy.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f64;
    let ty = fy - y0 as f64;

    let corners = [
        (y0 * w + x0, (1.0 - tx) * (1.0 - ty)),
        (y0 * w + x1, tx * (1.0 - ty)),
        (y1 * w + x0, (1.0 - tx) * ty),
        (y1 * w + x1, tx * ty),
    ];

    let mut c2 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let has_mask = mask.len() >= w * h;
    for &(idx, wt) in &corners {
        if has_mask && mask[idx] == 0 {
            continue;
        }
        let t2 = 2.0 * (theta[idx] as f64);
        c2 += wt * t2.cos();
        s2 += wt * t2.sin();
        w_sum += wt;
    }
    if w_sum <= 1e-9 {
        return None;
    }
    if c2 * c2 + s2 * s2 <= 1e-12 {
        // Fallback to nearest valid corner
        for &(idx, _) in &corners {
            if !has_mask || mask[idx] != 0 {
                return Some(wrap_pi(theta[idx] as f64));
            }
        }
        return None;
    }
    Some(wrap_pi(0.5 * s2.atan2(c2)))
}

#[inline]
fn sample_mask_world(mask: &[u8], w: usize, h: usize, res_mm: f64, x: f64, y: f64) -> bool {
    if mask.len() < w * h {
        return true;
    }
    let cx = 0.5 * (w.saturating_sub(1)) as f64;
    let cy = 0.5 * (h.saturating_sub(1)) as f64;
    let ix = (x / res_mm + cx).round() as isize;
    let iy = (y / res_mm + cy).round() as isize;
    if ix < 0 || iy < 0 || ix >= w as isize || iy >= h as isize {
        return false;
    }
    mask[(iy as usize) * w + (ix as usize)] != 0
}

struct PhasorKernel {
    cx: f64,
    cy: f64,
    nx: f64,
    ny: f64,
    phi: f64,
}

/// Generate evenly-spaced oriented micro-groove polylines using an Inria-inspired
/// nematic phasor-noise stripe field + branch-cut-safe marching squares.
#[allow(clippy::too_many_arguments)]
pub fn generate_stripe_phasor_paths(
    theta: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    stepover_mm: f64,
    stitch_tol_mm: f64,
) -> Vec<Vec<(f64, f64)>> {
    let n = w.saturating_mul(h);
    if n == 0 || theta.len() < n || stepover_mm <= 1e-5 {
        return Vec::new();
    }
    let has_mask = mask.len() >= n;
    let dx_in = res_mm.max(1e-6);

    // Find bounding box of active mask pixels in world coordinates
    let cx_in = 0.5 * (w.saturating_sub(1)) as f64;
    let cy_in = 0.5 * (h.saturating_sub(1)) as f64;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut any_mask = false;
    for iy in 0..h {
        let y = (iy as f64 - cy_in) * dx_in;
        let row_off = iy * w;
        for ix in 0..w {
            if !has_mask || mask[row_off + ix] != 0 {
                let x = (ix as f64 - cx_in) * dx_in;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
                any_mask = true;
            }
        }
    }
    if !any_mask {
        return Vec::new();
    }

    // Pad bounding box slightly for clean boundary contours
    let pad = (stepover_mm * 1.5).max(dx_in * 2.0);
    min_x -= pad;
    max_x += pad;
    min_y -= pad;
    max_y += pad;

    let span_x = (max_x - min_x).max(stepover_mm);
    let span_y = (max_y - min_y).max(stepover_mm);

    // Working grid resolution: strictly <= stepover / 3.5 so marching squares never
    // suffers Nyquist aliasing (independent of coarser input grid dx_in).
    let mut work_dx = stepover_mm / 3.5;
    let max_side = 1600.0_f64;
    if (span_x / work_dx) > max_side || (span_y / work_dx) > max_side {
        work_dx = (span_x.max(span_y)) / max_side;
    }
    // If stepover is so fine relative to coin size that even 1600 px would alias,
    // fall back cleanly to continuous Jobard-Lefer streamlines.
    if work_dx > stepover_mm / 2.6 {
        return generate_streamline_paths(
            theta,
            mask,
            w,
            h,
            res_mm,
            stepover_mm,
            stitch_tol_mm,
        );
    }
    let ww = ((span_x / work_dx).ceil() as usize + 1).clamp(4, 1602);
    let wh = ((span_y / work_dx).ceil() as usize + 1).clamp(4, 1602);

    // Scatter lightly jittered phasor kernels on a coarse grid
    let cell = (2.5 * stepover_mm).max(work_dx * 2.0);
    let sigma = 1.6 * stepover_mm;
    let inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
    let r_sup = 2.6 * sigma;
    let r_sup_sq = r_sup * r_sup;
    let k_wave = TWO_PI / stepover_mm;

    let k_pad = r_sup + cell;
    let k_x0 = ((min_x - k_pad) / cell).floor() as i32;
    let k_x1 = ((max_x + k_pad) / cell).ceil() as i32;
    let k_y0 = ((min_y - k_pad) / cell).floor() as i32;
    let k_y1 = ((max_y + k_pad) / cell).ceil() as i32;
    let k_nx = (k_x1 - k_x0 + 1).max(1) as usize;
    let k_ny = (k_y1 - k_y0 + 1).max(1) as usize;

    let mut kernels: Vec<Option<PhasorKernel>> = Vec::with_capacity(k_nx * k_ny);
    for ky in k_y0..=k_y1 {
        for kx in k_x0..=k_x1 {
            let jx = 0.35 + 0.30 * hash_2d_f64(kx, ky, 1);
            let jy = 0.35 + 0.30 * hash_2d_f64(kx, ky, 2);
            let px = (kx as f64 + jx) * cell;
            let py = (ky as f64 + jy) * cell;
            // Sample nearest/interpolated theta (allow slightly outside mask so borders have full support)
            let ang = sample_theta_nematic(theta, &[], w, h, dx_in, px, py);
            if let Some(t) = ang {
                let nx = -t.sin();
                let ny = t.cos();
                kernels.push(Some(PhasorKernel {
                    cx: px,
                    cy: py,
                    nx,
                    ny,
                    phi: 0.0,
                }));
            } else {
                kernels.push(None);
            }
        }
    }

    // Solve coherent nematic kernel phases via region-aware BFS initialization + Gauss-Seidel
    // relaxation so uniform & smooth regions produce continuous edge-to-edge stripes with minimal
    // phase dislocations, while sharp angle boundaries (e.g. Direct Angle contrast) stay crisp.
    let k_total = k_nx * k_ny;
    let mut u_re = vec![1.0_f64; k_total];
    let mut u_im = vec![0.0_f64; k_total];
    let mut visited = vec![false; k_total];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(k_total.min(4096));

    let transport_phase = |src: &PhasorKernel, dst: &PhasorKernel, sre: f64, sim: f64| -> (f64, f64, f64) {
        let dot_n = src.nx * dst.nx + src.ny * dst.ny;
        let (ax, ay, base_re, base_im) = if dot_n >= 0.0 {
            (0.5 * (dst.nx + src.nx), 0.5 * (dst.ny + src.ny), sre, sim)
        } else {
            (0.5 * (dst.nx - src.nx), 0.5 * (dst.ny - src.ny), sre, -sim)
        };
        let dphi = k_wave * ((dst.cx - src.cx) * ax + (dst.cy - src.cy) * ay);
        let (s, c) = dphi.sin_cos();
        (base_re * c - base_im * s, base_re * s + base_im * c, dot_n.abs())
    };

    // Start BFS from center outward so each coherent orientation region gets an exact spanning-tree phase
    let start_idx = (k_ny / 2) * k_nx + (k_nx / 2);
    let mut seed_order: Vec<usize> = Vec::with_capacity(k_total);
    if start_idx < k_total {
        seed_order.push(start_idx);
    }
    for idx in 0..k_total {
        if idx != start_idx {
            seed_order.push(idx);
        }
    }
    for seed in seed_order {
        if visited[seed] || kernels[seed].is_none() {
            continue;
        }
        visited[seed] = true;
        u_re[seed] = 1.0;
        u_im[seed] = 0.0;
        queue.push_back(seed);
        while let Some(cur) = queue.pop_front() {
            let Some(ref src) = kernels[cur] else {
                continue;
            };
            let cx_i = cur % k_nx;
            let cy_i = cur / k_nx;
            let sre = u_re[cur];
            let sim = u_im[cur];
            let neighbors = [
                (cx_i.wrapping_sub(1), cy_i, cx_i > 0),
                (cx_i + 1, cy_i, cx_i + 1 < k_nx),
                (cx_i, cy_i.wrapping_sub(1), cy_i > 0),
                (cx_i, cy_i + 1, cy_i + 1 < k_ny),
            ];
            for (nx_i, ny_i, ok) in neighbors {
                if !ok {
                    continue;
                }
                let nidx = ny_i * k_nx + nx_i;
                if visited[nidx] {
                    continue;
                }
                let Some(ref dst) = kernels[nidx] else {
                    continue;
                };
                let (tre, tim, abs_dot) = transport_phase(src, dst, sre, sim);
                if abs_dot < 0.35 {
                    continue;
                }
                visited[nidx] = true;
                let mag = tre.hypot(tim);
                if mag > 1e-12 {
                    u_re[nidx] = tre / mag;
                    u_im[nidx] = tim / mag;
                }
                queue.push_back(nidx);
            }
        }
    }

    // Gauss-Seidel relaxation to smooth any BFS seam on smoothly curving fields
    for _ in 0..24 {
        for cy_i in 0..k_ny {
            let row = cy_i * k_nx;
            for cx_i in 0..k_nx {
                let idx = row + cx_i;
                let Some(ref dst) = kernels[idx] else {
                    continue;
                };
                let mut acc_re = 0.25 * u_re[idx];
                let mut acc_im = 0.25 * u_im[idx];
                let neighbors = [
                    (cx_i.wrapping_sub(1), cy_i, cx_i > 0),
                    (cx_i + 1, cy_i, cx_i + 1 < k_nx),
                    (cx_i, cy_i.wrapping_sub(1), cy_i > 0),
                    (cx_i, cy_i + 1, cy_i + 1 < k_ny),
                ];
                for (nx_i, ny_i, ok) in neighbors {
                    if !ok {
                        continue;
                    }
                    let nidx = ny_i * k_nx + nx_i;
                    let Some(ref src) = kernels[nidx] else {
                        continue;
                    };
                    let (tre, tim, abs_dot) = transport_phase(src, dst, u_re[nidx], u_im[nidx]);
                    if abs_dot < 0.35 {
                        continue;
                    }
                    let w_nb = abs_dot * abs_dot;
                    acc_re += w_nb * tre;
                    acc_im += w_nb * tim;
                }
                let mag = acc_re.hypot(acc_im);
                if mag > 1e-12 {
                    u_re[idx] = acc_re / mag;
                    u_im[idx] = acc_im / mag;
                }
            }
        }
    }

    for (idx, k_opt) in kernels.iter_mut().enumerate() {
        if let Some(ref mut kern) = k_opt {
            kern.phi = u_im[idx].atan2(u_re[idx]);
        }
    }

    // Evaluate complex phasor field Z = (re, im) and local reference normal (nx, ny) on working grid
    let work_n = ww * wh;
    let mut z_re = vec![0.0_f32; work_n];
    let mut z_im = vec![0.0_f32; work_n];
    let mut ref_nx = vec![0.0_f32; work_n];
    let mut ref_ny = vec![1.0_f32; work_n];
    let mut work_mask = vec![0_u8; work_n];

    let search_cells = (r_sup / cell).ceil() as i32 + 1;

    let eval_row = |iy: usize,
                    re_row: &mut [f32],
                    im_row: &mut [f32],
                    nx_row: &mut [f32],
                    ny_row: &mut [f32],
                    m_row: &mut [u8]| {
        let py = min_y + iy as f64 * work_dx;
        let ciy = (py / cell).floor() as i32;
        for ix in 0..ww {
            let px = min_x + ix as f64 * work_dx;
            let in_m = sample_mask_world(mask, w, h, dx_in, px, py);
            m_row[ix] = if in_m { 1 } else { 0 };

            // Skip phasor evaluation for exterior pixels that cannot touch any active marching-squares cell
            if !in_m
                && !sample_mask_world(mask, w, h, dx_in, px - work_dx, py)
                && !sample_mask_world(mask, w, h, dx_in, px + work_dx, py)
                && !sample_mask_world(mask, w, h, dx_in, px, py - work_dx)
                && !sample_mask_world(mask, w, h, dx_in, px, py + work_dx)
            {
                continue;
            }

            let local_t = sample_theta_nematic(theta, &[], w, h, dx_in, px, py).unwrap_or(0.0);
            let rnx = -local_t.sin();
            let rny = local_t.cos();
            nx_row[ix] = rnx as f32;
            ny_row[ix] = rny as f32;

            let cix = (px / cell).floor() as i32;
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;

            let ky_start = (ciy - search_cells).max(k_y0);
            let ky_end = (ciy + search_cells).min(k_y1);
            let kx_start = (cix - search_cells).max(k_x0);
            let kx_end = (cix + search_cells).min(k_x1);

            for ky in ky_start..=ky_end {
                let k_row = (ky - k_y0) as usize * k_nx;
                for kx in kx_start..=kx_end {
                    let k_idx = k_row + (kx - k_x0) as usize;
                    let Some(ref kern) = kernels[k_idx] else {
                        continue;
                    };
                    let dxk = px - kern.cx;
                    let dyk = py - kern.cy;
                    let d2 = dxk * dxk + dyk * dyk;
                    if d2 >= r_sup_sq {
                        continue;
                    }
                    // Nematic alignment: flip wavevector + phase if kernel normal opposes local normal
                    // and downweight orthogonal kernels so sharp angle boundaries stay crisp
                    let dot_n = kern.nx * rnx + kern.ny * rny;
                    let w_align = dot_n * dot_n;
                    if w_align < 0.04 {
                        continue;
                    }
                    let w_tot = (-d2 * inv_two_sigma_sq).exp() * w_align;
                    let phase = if dot_n >= 0.0 {
                        k_wave * (dxk * kern.nx + dyk * kern.ny) + kern.phi
                    } else {
                        -(k_wave * (dxk * kern.nx + dyk * kern.ny) + kern.phi)
                    };
                    let (s, c) = phase.sin_cos();
                    sum_re += w_tot * c;
                    sum_im += w_tot * s;
                }
            }
            let mag = sum_re.hypot(sum_im);
            if mag > 1e-9 {
                re_row[ix] = (sum_re / mag) as f32;
                im_row[ix] = (sum_im / mag) as f32;
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        z_re.par_chunks_mut(ww)
            .zip(z_im.par_chunks_mut(ww))
            .zip(ref_nx.par_chunks_mut(ww))
            .zip(ref_ny.par_chunks_mut(ww))
            .zip(work_mask.par_chunks_mut(ww))
            .enumerate()
            .for_each(|(iy, ((((re_r, im_r), nx_r), ny_r), m_r))| {
                eval_row(iy, re_r, im_r, nx_r, ny_r, m_r);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for iy in 0..wh {
            let s = iy * ww;
            let e = s + ww;
            eval_row(
                iy,
                &mut z_re[s..e],
                &mut z_im[s..e],
                &mut ref_nx[s..e],
                &mut ref_ny[s..e],
                &mut work_mask[s..e],
            );
        }
    }

    // Marching squares for arg(Z) == 0 (Im(Z) == 0 with Re(Z) > 0), aligning corners nematically
    let mut segments: Vec<((f64, f64), (f64, f64))> = Vec::new();
    for iy in 0..(wh - 1) {
        let y0 = min_y + iy as f64 * work_dx;
        let y1 = y0 + work_dx;
        let r0 = iy * ww;
        let r1 = (iy + 1) * ww;
        for ix in 0..(ww - 1) {
            let i00 = r0 + ix;
            let i10 = r0 + ix + 1;
            let i11 = r1 + ix + 1;
            let i01 = r1 + ix;

            // Skip cells completely outside mask
            if work_mask[i00] == 0
                && work_mask[i10] == 0
                && work_mask[i11] == 0
                && work_mask[i01] == 0
            {
                continue;
            }

            let x0 = min_x + ix as f64 * work_dx;
            let x1 = x0 + work_dx;

            // Align corner complex values to corner 00's reference normal
            let n0x = ref_nx[i00];
            let n0y = ref_ny[i00];
            let align = |idx: usize| -> (f64, f64) {
                let dot = ref_nx[idx] * n0x + ref_ny[idx] * n0y;
                if dot >= 0.0 {
                    (z_re[idx] as f64, z_im[idx] as f64)
                } else {
                    (z_re[idx] as f64, -(z_im[idx] as f64))
                }
            };

            let (re00, im00) = (z_re[i00] as f64, z_im[i00] as f64);
            let (re10, im10) = align(i10);
            let (re11, im11) = align(i11);
            let (re01, im01) = align(i01);

            // Check the 4 cell edges for arg(Z) == 0 crossings (Im crosses 0 while Re > 0)
            let mut hits: [(f64, f64); 4] = [(0.0, 0.0); 4];
            let mut hit_count = 0usize;

            let mut check_edge = |ax: f64,
                                  ay: f64,
                                  rea: f64,
                                  ima: f64,
                                  bx: f64,
                                  by: f64,
                                  reb: f64,
                                  imb: f64| {
                // Opposite signs in Im (treat exact 0 as positive)
                let sa = ima >= 0.0;
                let sb = imb >= 0.0;
                if sa == sb {
                    return;
                }
                let denom = ima - imb;
                if denom.abs() < 1e-12 {
                    return;
                }
                let t = (ima / denom).clamp(0.0, 1.0);
                let re_mid = rea + t * (reb - rea);
                // Only keep arg(Z) == 0, reject arg(Z) == PI branch cut
                if re_mid <= 0.1 {
                    return;
                }
                if hit_count < 4 {
                    hits[hit_count] = (ax + t * (bx - ax), ay + t * (by - ay));
                    hit_count += 1;
                }
            };

            // Bottom, Right, Top, Left edges
            check_edge(x0, y0, re00, im00, x1, y0, re10, im10);
            check_edge(x1, y0, re10, im10, x1, y1, re11, im11);
            check_edge(x1, y1, re11, im11, x0, y1, re01, im01);
            check_edge(x0, y1, re01, im01, x0, y0, re00, im00);

            if hit_count == 2 {
                let mx = 0.5 * (hits[0].0 + hits[1].0);
                let my = 0.5 * (hits[0].1 + hits[1].1);
                if sample_mask_world(mask, w, h, dx_in, mx, my) {
                    segments.push((hits[0], hits[1]));
                }
            } else if hit_count == 4 {
                // Ambiguous saddle: pair (0,1) and (2,3)
                for pair in [(hits[0], hits[1]), (hits[2], hits[3])] {
                    let mx = 0.5 * (pair.0 .0 + pair.1 .0);
                    let my = 0.5 * (pair.0 .1 + pair.1 .1);
                    if sample_mask_world(mask, w, h, dx_in, mx, my) {
                        segments.push(pair);
                    }
                }
            }
        }
    }

    if segments.is_empty() {
        return Vec::new();
    }

    let raw_polys = chain_segments_into_polylines(&segments);
    let min_len = (0.5 * stepover_mm).max(0.02);
    let mut cleaned: Vec<Vec<(f64, f64)>> = Vec::with_capacity(raw_polys.len());
    for poly in raw_polys {
        let simp = rdp_simplify(&poly, 0.005);
        if polyline_length(&simp) >= min_len && simp.len() >= 2 {
            cleaned.push(simp);
        }
    }

    let stitched = if stitch_tol_mm > 1e-6 {
        stitch_polylines(cleaned, stitch_tol_mm, stepover_mm, mask, w, h, dx_in)
    } else {
        cleaned
    };

    tsp_order_polylines(stitched)
}

fn chain_segments_into_polylines(segments: &[((f64, f64), (f64, f64))]) -> Vec<Vec<(f64, f64)>> {
    let q = 1e4_f64; // 0.0001 mm quantization for exact grid-edge endpoint matching
    let key = |p: (f64, f64)| -> (i64, i64) { ((p.0 * q).round() as i64, (p.1 * q).round() as i64) };

    let mut adj: HashMap<(i64, i64), Vec<(usize, bool)>> = HashMap::with_capacity(segments.len() * 2);
    for (idx, &(a, b)) in segments.iter().enumerate() {
        adj.entry(key(a)).or_default().push((idx, true));
        adj.entry(key(b)).or_default().push((idx, false));
    }

    let mut used = vec![false; segments.len()];
    let mut polylines: Vec<Vec<(f64, f64)>> = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a, b) = segments[start_idx];
        let mut chain: VecDeque<(f64, f64)> = VecDeque::with_capacity(32);
        chain.push_back(a);
        chain.push_back(b);

        // Extend forward from back
        loop {
            let back = *chain.back().unwrap();
            let k = key(back);
            let mut next_seg = None;
            if let Some(list) = adj.get(&k) {
                for &(si, is_a) in list {
                    if !used[si] {
                        next_seg = Some((si, is_a));
                        break;
                    }
                }
            }
            if let Some((si, is_a)) = next_seg {
                used[si] = true;
                let (sa, sb) = segments[si];
                chain.push_back(if is_a { sb } else { sa });
            } else {
                break;
            }
        }

        // Extend backward from front
        loop {
            let front = *chain.front().unwrap();
            let k = key(front);
            let mut prev_seg = None;
            if let Some(list) = adj.get(&k) {
                for &(si, is_a) in list {
                    if !used[si] {
                        prev_seg = Some((si, is_a));
                        break;
                    }
                }
            }
            if let Some((si, is_a)) = prev_seg {
                used[si] = true;
                let (sa, sb) = segments[si];
                chain.push_front(if is_a { sb } else { sa });
            } else {
                break;
            }
        }

        polylines.push(chain.into_iter().collect());
    }

    polylines
}

// ============================================================================
// 6. Jobard-Lefer Evenly-Spaced Bidirectional RK2 Streamlines
// ============================================================================

struct SpatialHash {
    cell: f64,
    inv_cell: f64,
    buckets: HashMap<(i32, i32), Vec<(f64, f64, usize, usize)>>,
}

impl SpatialHash {
    fn new(cell: f64) -> Self {
        let c = cell.max(1e-4);
        Self {
            cell: c,
            inv_cell: 1.0 / c,
            buckets: HashMap::new(),
        }
    }

    #[inline]
    fn cell_of(&self, x: f64, y: f64) -> (i32, i32) {
        (
            (x * self.inv_cell).floor() as i32,
            (y * self.inv_cell).floor() as i32,
        )
    }

    fn insert(&mut self, x: f64, y: f64, curve_id: usize, sample_idx: usize) {
        let key = self.cell_of(x, y);
        self.buckets
            .entry(key)
            .or_default()
            .push((x, y, curve_id, sample_idx));
    }

    fn is_too_close(
        &self,
        x: f64,
        y: f64,
        d_test_sq: f64,
        self_curve: usize,
        self_idx: usize,
        self_excl: usize,
    ) -> bool {
        let (cx, cy) = self.cell_of(x, y);
        let r = ((d_test_sq.sqrt() / self.cell).ceil() as i32).max(1);
        for dy in -r..=r {
            for dx in -r..=r {
                if let Some(pts) = self.buckets.get(&(cx + dx, cy + dy)) {
                    for &(px, py, cid, sidx) in pts {
                        if cid == self_curve && self_idx.abs_diff(sidx) <= self_excl {
                            continue;
                        }
                        let ddx = x - px;
                        let ddy = y - py;
                        if ddx * ddx + ddy * ddy < d_test_sq {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

/// Generate evenly-spaced nematic streamlines using Jobard-Lefer seeding + bidirectional RK2.
#[allow(clippy::too_many_arguments)]
pub fn generate_streamline_paths(
    theta: &[f32],
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
    stepover_mm: f64,
    stitch_tol_mm: f64,
) -> Vec<Vec<(f64, f64)>> {
    let n = w.saturating_mul(h);
    if n == 0 || theta.len() < n || stepover_mm <= 1e-5 {
        return Vec::new();
    }
    let dx_in = res_mm.max(1e-6);
    let d_sep = stepover_mm.max(0.01);
    let d_test = 0.65 * d_sep;
    let d_test_sq = d_test * d_test;
    let d_sep_sq = (0.92 * d_sep) * (0.92 * d_sep);
    let ds = (d_sep * 0.35).min(0.08).max(0.005);
    let self_excl = ((d_test / ds).ceil() as usize) + 3;

    // Bounding box of active mask
    let cx_in = 0.5 * (w.saturating_sub(1)) as f64;
    let cy_in = 0.5 * (h.saturating_sub(1)) as f64;
    let has_mask = mask.len() >= n;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut any_mask = false;
    for iy in 0..h {
        let y = (iy as f64 - cy_in) * dx_in;
        let row_off = iy * w;
        for ix in 0..w {
            if !has_mask || mask[row_off + ix] != 0 {
                let x = (ix as f64 - cx_in) * dx_in;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }
                any_mask = true;
            }
        }
    }
    if !any_mask {
        return Vec::new();
    }

    let world_diag = (max_x - min_x).hypot(max_y - min_y).max(d_sep);
    let max_steps_dir = (((world_diag * 2.0) / ds).ceil() as usize).clamp(32, 4000);
    let seed_stride = ((d_sep / ds).round() as usize).max(1);

    let sample_dir = |x: f64, y: f64, prev: Option<(f64, f64)>| -> Option<(f64, f64)> {
        if !sample_mask_world(mask, w, h, dx_in, x, y) {
            return None;
        }
        let ang = sample_theta_nematic(theta, mask, w, h, dx_in, x, y)?;
        let mut vx = ang.cos();
        let mut vy = ang.sin();
        if let Some((px, py)) = prev {
            if vx * px + vy * py < 0.0 {
                vx = -vx;
                vy = -vy;
            }
        }
        Some((vx, vy))
    };

    let mut hash = SpatialHash::new(d_sep);
    let mut seed_queue: VecDeque<(f64, f64)> = VecDeque::new();

    // Build fallback grid seeds (center-first) so disconnected islands are all covered
    let mut grid_seeds: Vec<(f64, f64)> = Vec::new();
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);
    let seed_step = (1.5 * d_sep).max(dx_in);
    let mut y = min_y + 0.5 * seed_step;
    while y <= max_y {
        let mut x = min_x + 0.5 * seed_step;
        while x <= max_x {
            if sample_mask_world(mask, w, h, dx_in, x, y) {
                grid_seeds.push((x, y));
            }
            x += seed_step;
        }
        y += seed_step;
    }
    grid_seeds.sort_by(|a, b| {
        let da = (a.0 - mid_x).powi(2) + (a.1 - mid_y).powi(2);
        let db = (b.0 - mid_x).powi(2) + (b.1 - mid_y).powi(2);
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut grid_seed_idx = 0usize;
    let mut polylines: Vec<Vec<(f64, f64)>> = Vec::new();
    let min_len = (0.5 * d_sep).max(0.02);

    loop {
        // Pop next valid seed from Jobard-Lefer queue, else from fallback grid
        let seed = loop {
            if let Some((sx, sy)) = seed_queue.pop_front() {
                if sample_mask_world(mask, w, h, dx_in, sx, sy)
                    && !hash.is_too_close(sx, sy, d_sep_sq, usize::MAX, 0, 0)
                {
                    break Some((sx, sy));
                }
            } else if grid_seed_idx < grid_seeds.len() {
                let (sx, sy) = grid_seeds[grid_seed_idx];
                grid_seed_idx += 1;
                if !hash.is_too_close(sx, sy, d_sep_sq, usize::MAX, 0, 0) {
                    break Some((sx, sy));
                }
            } else {
                break None;
            }
        };

        let Some((sx, sy)) = seed else {
            break;
        };

        let Some(init_dir) = sample_dir(sx, sy, None) else {
            continue;
        };

        let curve_id = polylines.len();

        // Trace one direction using RK2 with nematic continuity
        let trace_dir = |start_dir: (f64, f64), hash: &SpatialHash| -> Vec<(f64, f64)> {
            let mut pts: Vec<(f64, f64)> = Vec::new();
            let mut px = sx;
            let mut py = sy;
            let mut prev_dir = start_dir;
            for step in 0..max_steps_dir {
                let Some(k1) = sample_dir(px, py, Some(prev_dir)) else {
                    break;
                };
                let mx = px + 0.5 * ds * k1.0;
                let my = py + 0.5 * ds * k1.1;
                let Some(k2) = sample_dir(mx, my, Some(k1)) else {
                    break;
                };
                let nx = px + ds * k2.0;
                let ny = py + ds * k2.1;
                if !sample_mask_world(mask, w, h, dx_in, nx, ny) {
                    break;
                }
                if hash.is_too_close(nx, ny, d_test_sq, curve_id, step + 1, self_excl) {
                    break;
                }
                // Self-collision check against earlier points of this branch
                let mut self_hit = false;
                if pts.len() > self_excl {
                    for &(ox, oy) in &pts[..pts.len() - self_excl] {
                        let ddx = nx - ox;
                        let ddy = ny - oy;
                        if ddx * ddx + ddy * ddy < d_test_sq {
                            self_hit = true;
                            break;
                        }
                    }
                }
                if self_hit {
                    break;
                }
                pts.push((nx, ny));
                px = nx;
                py = ny;
                prev_dir = k2;
            }
            pts
        };

        let fwd = trace_dir(init_dir, &hash);
        let bwd = trace_dir((-init_dir.0, -init_dir.1), &hash);

        let mut full: Vec<(f64, f64)> = Vec::with_capacity(bwd.len() + 1 + fwd.len());
        for &p in bwd.iter().rev() {
            full.push(p);
        }
        full.push((sx, sy));
        full.extend_from_slice(&fwd);

        if full.len() < 2 || polyline_length(&full) < min_len {
            // Still mark seed as occupied so we don't re-seed the same dead spot
            hash.insert(sx, sy, curve_id, 0);
            continue;
        }

        // Insert samples into spatial hash and enqueue normal-offset candidate seeds
        for (idx, &(px, py)) in full.iter().enumerate() {
            hash.insert(px, py, curve_id, idx);
            if idx % seed_stride == 0 {
                let (tx, ty) = if idx + 1 < full.len() {
                    let dx_t = full[idx + 1].0 - px;
                    let dy_t = full[idx + 1].1 - py;
                    let l = dx_t.hypot(dy_t).max(1e-9);
                    (dx_t / l, dy_t / l)
                } else {
                    let dx_t = px - full[idx - 1].0;
                    let dy_t = py - full[idx - 1].1;
                    let l = dx_t.hypot(dy_t).max(1e-9);
                    (dx_t / l, dy_t / l)
                };
                let nx = -ty;
                let ny = tx;
                seed_queue.push_back((px + d_sep * nx, py + d_sep * ny));
                seed_queue.push_back((px - d_sep * nx, py - d_sep * ny));
            }
        }

        let simp = rdp_simplify(&full, 0.005);
        if simp.len() >= 2 {
            polylines.push(simp);
        }
    }

    let stitched = if stitch_tol_mm > 1e-6 {
        stitch_polylines(polylines, stitch_tol_mm, d_sep, mask, w, h, dx_in)
    } else {
        polylines
    };

    tsp_order_polylines(stitched)
}

// ============================================================================
// Polyline Utilities: RDP Simplification, Stitching, TSP Ordering
// ============================================================================

fn polyline_length(pts: &[(f64, f64)]) -> f64 {
    let mut total = 0.0;
    for pair in pts.windows(2) {
        total += (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1);
    }
    total
}

fn rdp_simplify(pts: &[(f64, f64)], eps: f64) -> Vec<(f64, f64)> {
    if pts.len() <= 2 || eps <= 0.0 {
        return pts.to_vec();
    }
    let eps_sq = eps * eps;
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;

    let mut stack: Vec<(usize, usize)> = vec![(0, pts.len() - 1)];
    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = pts[start];
        let b = pts[end];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len_sq = dx * dx + dy * dy;

        let mut max_d2 = -1.0_f64;
        let mut max_idx = start;
        for (i, &p) in pts.iter().enumerate().take(end).skip(start + 1) {
            let d2 = if len_sq <= 1e-18 {
                (p.0 - a.0).powi(2) + (p.1 - a.1).powi(2)
            } else {
                let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len_sq).clamp(0.0, 1.0);
                let proj_x = a.0 + t * dx;
                let proj_y = a.1 + t * dy;
                (p.0 - proj_x).powi(2) + (p.1 - proj_y).powi(2)
            };
            if d2 > max_d2 {
                max_d2 = d2;
                max_idx = i;
            }
        }
        if max_d2 > eps_sq {
            keep[max_idx] = true;
            stack.push((start, max_idx));
            stack.push((max_idx, end));
        }
    }

    pts.iter()
        .enumerate()
        .filter_map(|(i, &p)| if keep[i] { Some(p) } else { None })
        .collect()
}

/// Sample the entire bridge segment `a -> b` at spacing `<= 0.5 * res_mm` (minimum 4 interior
/// samples) and return `true` only if EVERY sample lies inside `mask` (`mask != 0`).
fn segment_inside_mask(
    a: (f64, f64),
    b: (f64, f64),
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
) -> bool {
    if mask.len() < w.saturating_mul(h) {
        return true;
    }
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let dist = dx.hypot(dy);
    let step = (0.5 * res_mm.max(1e-6)).max(1e-6);
    let n_samples = ((dist / step).ceil() as usize).max(4);
    let denom = (n_samples + 1) as f64;
    for k in 1..=n_samples {
        let t = (k as f64) / denom;
        let sx = a.0 + t * dx;
        let sy = a.1 + t * dy;
        if !sample_mask_world(mask, w, h, res_mm, sx, sy) {
            return false;
        }
    }
    true
}

#[inline]
fn unit_dir(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let len = dx.hypot(dy);
    if len <= 1e-9 {
        None
    } else {
        Some((dx / len, dy / len))
    }
}

#[allow(clippy::too_many_arguments)]
fn stitch_polylines(
    mut polys: Vec<Vec<(f64, f64)>>,
    tol_mm: f64,
    stepover_mm: f64,
    mask: &[u8],
    w: usize,
    h: usize,
    res_mm: f64,
) -> Vec<Vec<(f64, f64)>> {
    if polys.len() <= 1 || tol_mm <= 1e-6 {
        return polys;
    }
    let tol_sq = tol_mm * tol_mm;
    let cross_groove_dist_thresh = 0.6 * stepover_mm.max(1e-6);
    let mut alive = vec![true; polys.len()];
    let mut out: Vec<Vec<(f64, f64)>> = Vec::with_capacity(polys.len());

    let eval_candidate = |cur_end: (f64, f64),
                          dir_a: Option<(f64, f64)>,
                          cand_start: (f64, f64),
                          dir_b: Option<(f64, f64)>|
     -> Option<f64> {
        let dx = cand_start.0 - cur_end.0;
        let dy = cand_start.1 - cur_end.1;
        let d2 = dx * dx + dy * dy;
        if d2 > tol_sq {
            return None;
        }
        let dist = d2.sqrt();

        // Directional / collinearity check & preference
        let mut penalty = 1.0_f64;
        if let (Some(da), Some(db)) = (dir_a, dir_b) {
            let dot_ab = da.0 * db.0 + da.1 * db.1;
            let (dot_a_br, dot_b_br) = if dist > 1e-6 {
                let bx = dx / dist;
                let by = dy / dist;
                (da.0 * bx + da.1 * by, db.0 * bx + db.1 * by)
            } else {
                (dot_ab, dot_ab)
            };

            // Reject perpendicular / non-collinear cross-groove jumps beyond 0.6 * stepover
            if dist > cross_groove_dist_thresh
                && (dot_ab <= 0.5 || dot_a_br <= 0.5 || dot_b_br <= 0.5)
            {
                return None;
            }

            // Strongly prefer collinear low-angle stitches aligned with bridge tangent
            let align = 0.5 * (dot_ab + 0.5 * (dot_a_br + dot_b_br));
            penalty = 1.0 + 2.0 * (1.0 - align.clamp(-1.0, 1.0));
        }

        // Dense bridge mask check guaranteeing zero off-mask crossings
        if !segment_inside_mask(cur_end, cand_start, mask, w, h, res_mm) {
            return None;
        }

        Some(dist * penalty)
    };

    for i in 0..polys.len() {
        if !alive[i] {
            continue;
        }
        alive[i] = false;
        let mut cur = std::mem::take(&mut polys[i]);

        // Greedily append best collinear in-mask polyline whose start or end is within tol_mm
        loop {
            if cur.is_empty() {
                break;
            }
            let end_pt = *cur.last().unwrap();
            let dir_a = if cur.len() >= 2 {
                unit_dir(cur[cur.len() - 2], end_pt)
            } else {
                None
            };
            let mut best_j = None;
            let mut best_rev = false;
            let mut best_score = f64::INFINITY;

            for j in (i + 1)..polys.len() {
                if !alive[j] || polys[j].is_empty() {
                    continue;
                }
                let pj = &polys[j];
                let s = pj[0];
                let e = *pj.last().unwrap();
                let dir_s = if pj.len() >= 2 {
                    unit_dir(pj[0], pj[1])
                } else {
                    None
                };
                if let Some(score) = eval_candidate(end_pt, dir_a, s, dir_s) {
                    if score < best_score {
                        best_score = score;
                        best_j = Some(j);
                        best_rev = false;
                    }
                }
                let dir_e = if pj.len() >= 2 {
                    unit_dir(e, pj[pj.len() - 2])
                } else {
                    None
                };
                if let Some(score) = eval_candidate(end_pt, dir_a, e, dir_e) {
                    if score < best_score {
                        best_score = score;
                        best_j = Some(j);
                        best_rev = true;
                    }
                }
            }

            if let Some(j) = best_j {
                alive[j] = false;
                let mut next_p = std::mem::take(&mut polys[j]);
                if best_rev {
                    next_p.reverse();
                }
                cur.extend(next_p);
            } else {
                break;
            }
        }
        out.push(cur);
    }
    out
}

fn tsp_order_polylines(mut polys: Vec<Vec<(f64, f64)>>) -> Vec<Vec<(f64, f64)>> {
    let n = polys.len();
    if n <= 1 {
        return polys;
    }
    let mut used = vec![false; n];
    let mut ordered: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n);
    let mut cur_x = 0.0_f64;
    let mut cur_y = 0.0_f64;

    for _ in 0..n {
        let mut best_idx = None;
        let mut best_rev = false;
        let mut best_d2 = f64::INFINITY;
        for (i, p) in polys.iter().enumerate() {
            if used[i] || p.is_empty() {
                continue;
            }
            let s = p[0];
            let e = *p.last().unwrap();
            let ds = (s.0 - cur_x).powi(2) + (s.1 - cur_y).powi(2);
            if ds < best_d2 {
                best_d2 = ds;
                best_idx = Some(i);
                best_rev = false;
            }
            let de = (e.0 - cur_x).powi(2) + (e.1 - cur_y).powi(2);
            if de < best_d2 {
                best_d2 = de;
                best_idx = Some(i);
                best_rev = true;
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        used[idx] = true;
        let mut p = std::mem::take(&mut polys[idx]);
        if best_rev {
            p.reverse();
        }
        if let Some(&last) = p.last() {
            cur_x = last.0;
            cur_y = last.1;
        }
        ordered.push(p);
    }
    ordered
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relight_scalar_field_slope_response() {
        // Build a simple dome heightfield (z = 1 - r^2)
        let w = 41usize;
        let h = 41usize;
        let res = 0.5_f64;
        let mut grid = vec![0.0_f32; w * h];
        for iy in 0..h {
            let y = (iy as f64 - 20.0) / 20.0;
            for ix in 0..w {
                let x = (ix as f64 - 20.0) / 20.0;
                let r2 = x * x + y * y;
                grid[iy * w + ix] = (1.0 - r2).max(0.0) as f32;
            }
        }
        // Light from +X (azimuth 0 deg, elevation 45 deg)
        let params = RelightParams {
            azimuth_deg: 0.0,
            elevation_deg: 45.0,
            ambient: 0.15,
            diffuse: 0.70,
            specular: 0.35,
            shininess: 24.0,
            contrast: 1.0,
        };
        let lit = relight_scalar_field(&grid, w, h, res, 1.0, &params);
        assert_eq!(lit.len(), w * h);
        for &v in &lit {
            assert!((0.0..=1.0).contains(&v));
        }
        // Right side of dome (+X) faces +X light -> brighter than left side (-X)
        let right = lit[20 * w + 30];
        let left = lit[20 * w + 10];
        assert!(
            right > left + 0.05,
            "expected +X slope ({right}) brighter than -X slope ({left})"
        );
    }

    #[test]
    fn test_orientation_mapping_brightness_and_direct_and_contour() {
        let w = 16usize;
        let h = 16usize;
        let mask = vec![1_u8; w * h];
        // Gradient in X: v goes 0..1
        let mut scalar = vec![0.0_f32; w * h];
        for iy in 0..h {
            for ix in 0..w {
                scalar[iy * w + ix] = ix as f32 / (w - 1) as f32;
            }
        }

        // Brightness mode with light_az = 90 deg (PI/2)
        let theta_b =
            compute_orientation_field(&scalar, w, h, 0.1, &mask, "brightness", 90.0, 0.0, 180.0, false);
        // v = 0 -> theta = wrap_pi(PI/2 + 0) = PI/2
        assert!((theta_b[0] as f64 - PI * 0.5).abs() < 1e-4);
        // v = 1 -> theta = wrap_pi(PI/2 + PI/2) = 0
        assert!(theta_b[w - 1].abs() < 1e-4 || (theta_b[w - 1] as f64 - PI).abs() < 1e-4);
        // Check physical identity: sin^2(theta - light_az) == v
        for ix in 0..w {
            let v = scalar[ix] as f64;
            let s = (theta_b[ix] as f64 - PI * 0.5).sin();
            assert!((s * s - v).abs() < 1e-4, "mismatch at ix={ix}");
        }

        // Direct angle mode: 0..180
        let theta_d = compute_orientation_field(
            &scalar, w, h, 0.1, &mask, "direct_angle", 0.0, 0.0, 180.0, false,
        );
        assert!(theta_d[0].abs() < 1e-4);
        assert!((theta_d[w / 2] as f64 - (8.0 / 15.0) * PI).abs() < 1e-3);

        // Contour flow on X-gradient: contours are vertical (theta ~ PI/2)
        let theta_c = compute_orientation_field(
            &scalar, w, h, 0.1, &mask, "contour_flow", 0.0, 0.0, 180.0, false,
        );
        let center_t = theta_c[8 * w + 8] as f64;
        assert!(
            (center_t - PI * 0.5).abs() < 0.05,
            "expected vertical contour (~1.57), got {center_t}"
        );
    }

    #[test]
    fn test_region_mask_with_clearance_erosion() {
        let w = 61usize;
        let h = 61usize;
        let res = 0.1_f64;
        let cut_mask = vec![1_u8; w * h];
        let mut relief = vec![0.0_f32; w * h];
        // Raised circular island of radius 10 px (1.0 mm) at center (30, 30)
        for iy in 0..h {
            for ix in 0..w {
                let d = ((ix as f64 - 30.0).hypot(iy as f64 - 30.0)) * res;
                if d <= 1.0 {
                    relief[iy * w + ix] = 0.5;
                }
            }
        }

        let field = build_region_mask(&cut_mask, &relief, w, h, res, "field_only", 0.08, 0.5);
        // Center is model -> 0
        assert_eq!(field[30 * w + 30], 0);
        // Point at r = 1.2 mm (inside 0.5mm clearance band around r=1.0mm island) -> 0
        assert_eq!(field[30 * w + 42], 0);
        // Point at r = 2.0 mm (outside clearance band, well inside border) -> 1
        assert_eq!(field[30 * w + 50], 1);

        let model = build_region_mask(&cut_mask, &relief, w, h, res, "model_only", 0.08, 0.3);
        // Center (r=0, 1.0mm from edge) -> 1
        assert_eq!(model[30 * w + 30], 1);
        // Near island edge (r=0.9mm, 0.1mm from edge < 0.3mm clearance) -> 0
        assert_eq!(model[30 * w + 39], 0);
    }

    #[test]
    fn test_stripe_phasor_generates_polylines_within_mask() {
        let w = 81usize;
        let h = 81usize;
        let res = 0.1_f64; // 8mm x 8mm
        let mut mask = vec![0_u8; w * h];
        for iy in 0..h {
            let y = (iy as f64 - 40.0) * res;
            for ix in 0..w {
                let x = (ix as f64 - 40.0) * res;
                if x.hypot(y) <= 3.5 {
                    mask[iy * w + ix] = 1;
                }
            }
        }
        let theta = compute_preset_orientation_field(w, h, res, 3.5, "sunburst", 6.0, 90.0);
        let paths = generate_stripe_phasor_paths(&theta, &mask, w, h, res, 0.25, 0.15);
        assert!(
            paths.len() >= 5,
            "expected multiple stripe phasor polylines, got {}",
            paths.len()
        );
        let total_len: f64 = paths.iter().map(|p| polyline_length(p)).sum();
        assert!(total_len > 20.0, "expected substantial groove length, got {total_len}");
    }

    #[test]
    fn test_streamlines_generates_evenly_spaced_polylines() {
        let w = 81usize;
        let h = 81usize;
        let res = 0.1_f64;
        let mut mask = vec![0_u8; w * h];
        for iy in 0..h {
            let y = (iy as f64 - 40.0) * res;
            for ix in 0..w {
                let x = (ix as f64 - 40.0) * res;
                if x.hypot(y) <= 3.5 {
                    mask[iy * w + ix] = 1;
                }
            }
        }
        let theta = compute_preset_orientation_field(w, h, res, 3.5, "concentric", 6.0, 90.0);
        let paths = generate_streamline_paths(&theta, &mask, w, h, res, 0.30, 0.15);
        assert!(
            paths.len() >= 5,
            "expected multiple streamline polylines, got {}",
            paths.len()
        );
        let total_len: f64 = paths.iter().map(|p| polyline_length(p)).sum();
        assert!(total_len > 30.0, "expected substantial streamline length, got {total_len}");
    }

    #[test]
    fn test_stitch_rejects_off_mask_crossing_even_when_midpoint_inside() {
        // Grid: 41x11, res = 0.1 mm -> x in [-2.0, 2.0], y in [-0.5, 0.5]
        let w = 41usize;
        let h = 11usize;
        let res = 0.1_f64;
        let mut mask = vec![1_u8; w * h];
        // Place a narrow vertical mask=0 barrier at x = -0.3 mm (ix = 17)
        // Bridge is from x = -0.5 to x = +0.5 -> midpoint x = 0.0 (ix = 20) IS inside mask,
        // but x = -0.3 is outside mask!
        for iy in 0..h {
            mask[iy * w + 17] = 0;
        }
        let polys = vec![
            vec![(-1.5, 0.0), (-0.5, 0.0)],
            vec![(0.5, 0.0), (1.5, 0.0)],
        ];
        let stitched = stitch_polylines(polys, 1.5, 0.25, &mask, w, h, res);
        assert_eq!(
            stitched.len(),
            2,
            "stitch must be rejected when any sample along bridge hits mask == 0"
        );
    }

    #[test]
    fn test_stitch_prefers_collinear_and_rejects_cross_groove_jump() {
        let w = 41usize;
        let h = 41usize;
        let res = 0.1_f64;
        let mask = vec![1_u8; w * h];
        let stepover = 0.25;

        // Groove A ends at (0.0, 0.0) heading +X.
        // Groove B is parallel at y = 0.25 (dist = 0.25 > 0.6 * 0.25 = 0.15) -> perpendicular jump!
        let cross_only = vec![
            vec![(-1.0, 0.0), (0.0, 0.0)],
            vec![(0.0, 0.25), (1.0, 0.25)],
        ];
        let res_cross = stitch_polylines(cross_only, 0.5, stepover, &mask, w, h, res);
        assert_eq!(
            res_cross.len(),
            2,
            "perpendicular cross-groove jump > 0.6*stepover must be rejected"
        );

        // Collinear continuation at (0.30, 0.0) heading +X -> must stitch cleanly!
        let with_collinear = vec![
            vec![(-1.0, 0.0), (0.0, 0.0)],
            vec![(0.0, 0.25), (1.0, 0.25)],
            vec![(0.30, 0.0), (1.0, 0.0)],
        ];
        let res_col = stitch_polylines(with_collinear, 0.5, stepover, &mask, w, h, res);
        assert_eq!(
            res_col.len(),
            2,
            "collinear continuation should stitch while parallel groove stays separate"
        );
        assert_eq!(res_col[0].len(), 4);
    }

    #[test]
    fn test_two_image_flip_field_modes_and_skip_dark() {
        let w = 16usize;
        let h = 16usize;
        let res = 0.25_f64;
        let mask = vec![1_u8; w * h];
        // Four quadrants:
        // Q0 (top-left): A=1, B=0
        // Q1 (top-right): A=0, B=1
        // Q2 (bot-left): A=1, B=1 (overlap)
        // Q3 (bot-right): A=0.02, B=0.02 (dark)
        let mut img_a = vec![0.0_f32; w * h];
        let mut img_b = vec![0.0_f32; w * h];
        for iy in 0..h {
            for ix in 0..w {
                let idx = iy * w + ix;
                match (ix >= 8, iy >= 8) {
                    (false, false) => {
                        img_a[idx] = 1.0;
                        img_b[idx] = 0.0;
                    }
                    (true, false) => {
                        img_a[idx] = 0.0;
                        img_b[idx] = 1.0;
                    }
                    (false, true) => {
                        img_a[idx] = 1.0;
                        img_b[idx] = 1.0;
                    }
                    (true, true) => {
                        img_a[idx] = 0.02;
                        img_b[idx] = 0.02;
                    }
                }
            }
        }

        // Smooth blend with az_a = 0 deg (theta_a = PI/2), az_b = 90 deg (theta_b = 0)
        let (th_s, m_s, lum_s) = compute_two_image_flip_field(
            &img_a, &img_b, w, h, res, &mask, "smooth_blend", 0.5, 0.0, 90.0, 0.08, true,
        );
        assert!((th_s[2 * w + 2] as f64 - 0.5 * PI).abs() < 1e-4);
        assert!(th_s[2 * w + 12].abs() < 1e-4 || (th_s[2 * w + 12] as f64 - PI).abs() < 1e-4);
        assert_eq!(m_s[2 * w + 2], 1);
        assert_eq!(m_s[12 * w + 12], 0, "dark region must be masked out when skip_dark=true");
        assert!((lum_s[2 * w + 2] - 1.0).abs() < 1e-5);

        // Adaptive interleaved
        let (th_i, m_i, _) = compute_two_image_flip_field(
            &img_a,
            &img_b,
            w,
            h,
            res,
            &mask,
            "adaptive_interleaved",
            0.5,
            0.0,
            90.0,
            0.08,
            true,
        );
        // Q0: A wins -> PI/2
        assert!((th_i[2 * w + 2] as f64 - 0.5 * PI).abs() < 1e-4);
        // Q1: B wins -> 0
        assert!(th_i[2 * w + 12].abs() < 1e-4 || (th_i[2 * w + 12] as f64 - PI).abs() < 1e-4);
        // Q2: overlap -> must contain BOTH theta_a (~PI/2) and theta_b (~0) cells
        let mut has_a_cell = false;
        let mut has_b_cell = false;
        for iy in 8..16 {
            for ix in 0..8 {
                let t = th_i[iy * w + ix] as f64;
                if (t - 0.5 * PI).abs() < 1e-3 {
                    has_a_cell = true;
                }
                if t.abs() < 1e-3 || (t - PI).abs() < 1e-3 {
                    has_b_cell = true;
                }
            }
        }
        assert!(has_a_cell && has_b_cell, "overlap region must interleave A and B angles");
        assert_eq!(m_i[12 * w + 12], 0);
    }

    #[test]
    fn test_apply_island_random_orientation_modes_seed_and_resolution_invariance() {
        // Build two spatially separated circular islands at (-5.0, 2.0) mm and (4.0, -3.0) mm
        // on two different resolutions (dx = 0.2 mm and dx = 0.1 mm) and verify:
        // 1. Two islands get different angles
        // 2. Pixels within each island are consistent (exact in flat, constant delta in offset)
        // 3. Background pixels remain untouched
        // 4. Different seeds produce different angles
        // 5. Coarse (dx=0.2) and fine (dx=0.1) resolutions produce the EXACT same angles per island
        let build_scene = |res_mm: f64| -> (usize, usize, Vec<f32>, Vec<u8>, Vec<f32>) {
            // Coin span [-10, 10] mm -> odd dimension so (w-1)/2 is exact center (0, 0)
            let half_steps = (10.0 / res_mm).round() as usize;
            let w = half_steps * 2 + 1;
            let h = half_steps * 2 + 1;
            let n = w * h;
            let mut scalar = vec![0.02_f32; n];
            let mask = vec![1_u8; n];
            let mut base_theta = vec![0.25_f32; n];
            for row in 0..h {
                let y_mm = (half_steps as f64 - row as f64) * res_mm;
                for col in 0..w {
                    let x_mm = (col as f64 - half_steps as f64) * res_mm;
                    let idx = row * w + col;
                    let d1 = ((x_mm + 5.0).powi(2) + (y_mm - 2.0).powi(2)).sqrt();
                    let d2 = ((x_mm - 4.0).powi(2) + (y_mm + 3.0).powi(2)).sqrt();
                    if d1 <= 1.6 {
                        scalar[idx] = 0.85;
                        base_theta[idx] = wrap_pi(0.3 + 0.1 * (x_mm + 5.0)) as f32;
                    } else if d2 <= 1.6 {
                        scalar[idx] = 0.75;
                        base_theta[idx] = wrap_pi(0.6 + 0.1 * (x_mm - 4.0)) as f32;
                    }
                }
            }
            (w, h, scalar, mask, base_theta)
        };

        let sample_at = |arr: &[f32], w: usize, h: usize, res_mm: f64, x_mm: f64, y_mm: f64| -> f32 {
            let half_w = 0.5 * (w - 1) as f64;
            let half_h = 0.5 * (h - 1) as f64;
            let col = (x_mm / res_mm + half_w).round() as usize;
            let row = (half_h - y_mm / res_mm).round() as usize;
            arr[row * w + col]
        };

        // Coarse (dx = 0.2)
        let (wc, hc, sc_c, mask_c, base_c) = build_scene(0.2);
        let mut flat_c = base_c.clone();
        apply_island_random_orientation(&mut flat_c, &sc_c, &mask_c, wc, hc, 0.2, 0.12, 42, "flat");

        let a1_c = sample_at(&flat_c, wc, hc, 0.2, -5.0, 2.0);
        let a1_c_edge = sample_at(&flat_c, wc, hc, 0.2, -4.4, 2.4);
        let a2_c = sample_at(&flat_c, wc, hc, 0.2, 4.0, -3.0);
        let a2_c_edge = sample_at(&flat_c, wc, hc, 0.2, 4.4, -2.6);
        let bg_c = sample_at(&flat_c, wc, hc, 0.2, 0.0, 0.0);

        assert!((a1_c - a1_c_edge).abs() < 1e-6, "island 1 pixels must be identical in flat mode");
        assert!((a2_c - a2_c_edge).abs() < 1e-6, "island 2 pixels must be identical in flat mode");
        assert!((a1_c - a2_c).abs() > 1e-2, "two islands must receive different random angles");
        assert!((bg_c - 0.25).abs() < 1e-6, "background pixel must remain unchanged");

        // Offset mode: preserves internal gradient + adds constant island delta
        let mut off_c = base_c.clone();
        apply_island_random_orientation(&mut off_c, &sc_c, &mask_c, wc, hc, 0.2, 0.12, 42, "offset");
        let base_a1 = sample_at(&base_c, wc, hc, 0.2, -5.0, 2.0) as f64;
        let off_a1 = sample_at(&off_c, wc, hc, 0.2, -5.0, 2.0) as f64;
        let expected_off_a1 = wrap_pi(base_a1 + a1_c as f64);
        assert!(
            (off_a1 - expected_off_a1).abs() < 1e-5,
            "offset mode must equal wrap_pi(base + delta_theta)"
        );
        assert!((sample_at(&off_c, wc, hc, 0.2, 0.0, 0.0) - 0.25).abs() < 1e-6);

        // Changing seed must change orientations
        let mut flat_seed2 = base_c.clone();
        apply_island_random_orientation(&mut flat_seed2, &sc_c, &mask_c, wc, hc, 0.2, 0.12, 777, "flat");
        let a1_s2 = sample_at(&flat_seed2, wc, hc, 0.2, -5.0, 2.0);
        assert!((a1_s2 - a1_c).abs() > 1e-2, "different seed must change island angle");

        // Fine (dx = 0.1): must produce EXACT same random angles for both islands!
        let (wf, hf, sc_f, mask_f, base_f) = build_scene(0.1);
        let mut flat_f = base_f.clone();
        apply_island_random_orientation(&mut flat_f, &sc_f, &mask_f, wf, hf, 0.1, 0.12, 42, "flat");
        let a1_f = sample_at(&flat_f, wf, hf, 0.1, -5.0, 2.0);
        let a2_f = sample_at(&flat_f, wf, hf, 0.1, 4.0, -3.0);
        assert!(
            (a1_f - a1_c).abs() < 1e-6,
            "island 1 angle must be resolution-invariant: coarse={a1_c}, fine={a1_f}"
        );
        assert!(
            (a2_f - a2_c).abs() < 1e-6,
            "island 2 angle must be resolution-invariant: coarse={a2_c}, fine={a2_f}"
        );
    }
}
