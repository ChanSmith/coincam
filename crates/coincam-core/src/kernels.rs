use crate::models::{ToolDefinition, ToolType};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub const TOOL_CODE_FLAT: i32 = 0;
pub const TOOL_CODE_BALL: i32 = 1;
pub const TOOL_CODE_V_ENGRAVE: i32 = 2;
pub const TOOL_CODE_TAPERED_BALL: i32 = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToolProfileParams {
    pub tool_type_code: i32,
    pub r_shank: f64,
    pub r_tip: f64,
    pub half_ang_rad: f64,
    pub radial_allowance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolKernel {
    pub di: Vec<i32>,
    pub dj: Vec<i32>,
    pub dz: Vec<f32>,
    pub effective_radius: f64,
    pub tool_type_code: i32,
    pub r_shank: f64,
    pub r_tip: f64,
    pub half_ang_rad: f64,
    pub radial_allowance: f64,
    pub max_active_depth: f64,
}

impl ToolKernel {
    pub fn profile_params(&self) -> ToolProfileParams {
        ToolProfileParams {
            tool_type_code: self.tool_type_code,
            r_shank: self.r_shank,
            r_tip: self.r_tip,
            half_ang_rad: self.half_ang_rad,
            radial_allowance: self.radial_allowance,
        }
    }
}

pub fn extract_tool_profile_params(
    tool: &ToolDefinition,
    radial_allowance: f64,
) -> ToolProfileParams {
    let r_shank = 0.5 * tool.diameter;
    let half_ang_rad = (0.5 * tool.included_angle_deg).max(0.5).to_radians();
    let a_xy = radial_allowance;

    match tool.tool_type {
        ToolType::Flat => ToolProfileParams {
            tool_type_code: TOOL_CODE_FLAT,
            r_shank,
            r_tip: 0.0,
            half_ang_rad,
            radial_allowance: a_xy,
        },
        ToolType::Ball => ToolProfileParams {
            tool_type_code: TOOL_CODE_BALL,
            r_shank,
            r_tip: 0.0,
            half_ang_rad,
            radial_allowance: a_xy,
        },
        ToolType::VEngrave | ToolType::DiamondDrag => {
            let r_tip = (0.5 * tool.tip_diameter).min(r_shank);
            ToolProfileParams {
                tool_type_code: TOOL_CODE_V_ENGRAVE,
                r_shank,
                r_tip,
                half_ang_rad,
                radial_allowance: a_xy,
            }
        }
        ToolType::TaperedBall => {
            let r_ball = (0.5 * tool.tip_diameter).max(0.01).min(r_shank);
            ToolProfileParams {
                tool_type_code: TOOL_CODE_TAPERED_BALL,
                r_shank,
                r_tip: r_ball,
                half_ang_rad,
                radial_allowance: a_xy,
            }
        }
    }
}

#[inline]
pub fn evaluate_tool_profile_scalar(r: f64, params: &ToolProfileParams) -> f64 {
    let r_lim = params.r_shank + params.radial_allowance;
    if r > r_lim + 1e-6 {
        return 1e9;
    }

    let mut rc = r - params.radial_allowance;
    if rc <= 0.0 {
        rc = 0.0;
    } else if rc > params.r_shank {
        rc = params.r_shank;
    }

    match params.tool_type_code {
        TOOL_CODE_FLAT => 0.0,
        TOOL_CODE_BALL => {
            let rad = if params.r_shank > 1e-5 {
                params.r_shank
            } else {
                1e-5
            };
            let rem = rad * rad - rc * rc;
            rad - if rem > 0.0 { rem.sqrt() } else { 0.0 }
        }
        TOOL_CODE_V_ENGRAVE => {
            if rc <= params.r_tip {
                0.0
            } else {
                (rc - params.r_tip) / params.half_ang_rad.tan()
            }
        }
        TOOL_CODE_TAPERED_BALL => {
            let r_ball = params.r_tip;
            let r_trans = r_ball * params.half_ang_rad.cos();
            if rc <= r_trans {
                let rem = r_ball * r_ball - rc * rc;
                r_ball - if rem > 0.0 { rem.sqrt() } else { 0.0 }
            } else {
                let z_trans = r_ball * (1.0 - params.half_ang_rad.sin());
                z_trans + (rc - r_trans) / params.half_ang_rad.tan()
            }
        }
        _ => 0.0,
    }
}

#[inline]
pub fn active_cut_radius_scalar(h_max: f64, params: &ToolProfileParams) -> f64 {
    if h_max <= 0.0 {
        return -1.0;
    }

    let r_core = match params.tool_type_code {
        TOOL_CODE_FLAT => params.r_shank,
        TOOL_CODE_BALL => {
            let rad = if params.r_shank > 1e-5 {
                params.r_shank
            } else {
                1e-5
            };
            if h_max >= rad {
                rad
            } else {
                let val = 2.0 * rad * h_max - h_max * h_max;
                if val > 0.0 {
                    val.sqrt()
                } else {
                    0.0
                }
            }
        }
        TOOL_CODE_V_ENGRAVE => {
            let rc = params.r_tip + h_max * params.half_ang_rad.tan();
            rc.min(params.r_shank)
        }
        TOOL_CODE_TAPERED_BALL => {
            let r_ball = params.r_tip;
            let r_trans = r_ball * params.half_ang_rad.cos();
            let z_trans = r_ball * (1.0 - params.half_ang_rad.sin());
            if h_max <= z_trans {
                let val = 2.0 * r_ball * h_max - h_max * h_max;
                if val > 0.0 {
                    val.sqrt()
                } else {
                    0.0
                }
            } else {
                let rc = r_trans + (h_max - z_trans) * params.half_ang_rad.tan();
                rc.min(params.r_shank)
            }
        }
        _ => params.r_shank,
    };

    let r_lim = params.r_shank + params.radial_allowance;
    let r_out = (r_core + params.radial_allowance).min(r_lim);
    r_out + 1e-5
}

pub fn evaluate_tool_profile_r(r: &[f32], tool: &ToolDefinition) -> Vec<f32> {
    let params = extract_tool_profile_params(tool, 0.0);
    let r_shank = params.r_shank;
    let mut out = vec![f32::INFINITY; r.len()];

    for (idx, &rv) in r.iter().enumerate() {
        let rd = rv as f64;
        if rd <= r_shank + 1e-6 {
            let rc = rd.clamp(0.0, r_shank);
            let tz = match params.tool_type_code {
                TOOL_CODE_FLAT => 0.0,
                TOOL_CODE_BALL => {
                    let rad = r_shank.max(1e-5);
                    rad - (rad * rad - rc * rc).max(0.0).sqrt()
                }
                TOOL_CODE_V_ENGRAVE => {
                    if rc <= params.r_tip {
                        0.0
                    } else {
                        (rc - params.r_tip) / params.half_ang_rad.tan()
                    }
                }
                TOOL_CODE_TAPERED_BALL => {
                    let r_ball = params.r_tip;
                    let r_trans = r_ball * params.half_ang_rad.cos();
                    let z_trans = r_ball * (1.0 - params.half_ang_rad.sin());
                    if rc <= r_trans {
                        let c = rc.min(r_ball);
                        r_ball - (r_ball * r_ball - c * c).max(0.0).sqrt()
                    } else {
                        z_trans + (rc - r_trans) / params.half_ang_rad.tan()
                    }
                }
                _ => 0.0,
            };
            out[idx] = tz as f32;
        }
    }
    out
}

pub fn build_tool_kernel(
    tool: &ToolDefinition,
    dx: f64,
    radial_allowance: f64,
    max_active_depth: f64,
    continuous_safety_pad: bool,
) -> ToolKernel {
    let params = extract_tool_profile_params(tool, radial_allowance);
    let r_shank_core = params.r_shank;
    let grid_pad = if continuous_safety_pad {
        std::f64::consts::SQRT_2 * dx
    } else {
        0.0
    };
    let r_eff_allowance = params.radial_allowance + grid_pad;
    let r_shank = r_shank_core + r_eff_allowance;
    let half_cells = (r_shank / dx).ceil() as i32;
    let z_cap = max_active_depth + 0.10;

    let mut entries: Vec<(i32, i32, f32, f64)> = Vec::new();
    let dx_f32 = dx as f32;
    let r_eff_allow_f32 = r_eff_allowance as f32;
    let r_shank_core_f32 = r_shank_core as f32;

    let core_params = ToolProfileParams {
        radial_allowance: 0.0,
        ..params
    };

    for ii in -half_cells..=half_cells {
        for jj in -half_cells..=half_cells {
            let rr_f32 = ((ii as f32) * dx_f32).hypot((jj as f32) * dx_f32);
            let rr = rr_f32 as f64;
            if rr > r_shank + 1e-5 {
                continue;
            }
            let r_core = (rr_f32 - r_eff_allow_f32).clamp(0.0, r_shank_core_f32) as f64;
            let dz_val = evaluate_tool_profile_scalar(r_core, &core_params);
            if !dz_val.is_finite() || dz_val >= 1e8 {
                continue;
            }
            let dz_f32 = dz_val as f32;
            if (dz_f32 as f64) <= z_cap || (ii == 0 && jj == 0) {
                entries.push((ii, jj, dz_f32, rr));
            }
        }
    }

    let eff_r = entries
        .iter()
        .map(|e| e.3)
        .fold(0.0_f64, f64::max)
        .max(if entries.is_empty() { dx } else { 0.0 });

    if entries.len() > 1 {
        entries.sort_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| {
                    let a_not_center = !(a.0 == 0 && a.1 == 0);
                    let b_not_center = !(b.0 == 0 && b.1 == 0);
                    a_not_center.cmp(&b_not_center)
                })
                .then_with(|| b.3.total_cmp(&a.3))
        });
    }

    let mut di = Vec::with_capacity(entries.len());
    let mut dj = Vec::with_capacity(entries.len());
    let mut dz = Vec::with_capacity(entries.len());
    for (i, j, z, _) in entries {
        di.push(i);
        dj.push(j);
        dz.push(z);
    }

    ToolKernel {
        di,
        dj,
        dz,
        effective_radius: eff_r,
        tool_type_code: params.tool_type_code,
        r_shank: params.r_shank,
        r_tip: params.r_tip,
        half_ang_rad: params.half_ang_rad,
        radial_allowance: params.radial_allowance,
        max_active_depth,
    }
}

fn van_herk_1d_slice(src: &[f32], dst: &mut [f32], radius: usize) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let w = 2 * radius + 1;
    if w >= n {
        let mut row_max = src[0];
        for &v in &src[1..] {
            if v > row_max {
                row_max = v;
            }
        }
        dst.fill(row_max);
        return;
    }

    let mut pref = vec![0.0_f32; n];
    let mut suff = vec![0.0_f32; n];

    let mut b0 = 0;
    while b0 < n {
        let b1 = (b0 + w).min(n);
        let mut cur = src[b0];
        pref[b0] = cur;
        for j in (b0 + 1)..b1 {
            let v = src[j];
            if v > cur {
                cur = v;
            }
            pref[j] = cur;
        }
        let mut cur2 = src[b1 - 1];
        suff[b1 - 1] = cur2;
        if b1 >= b0 + 2 {
            for j in (b0..=(b1 - 2)).rev() {
                let v = src[j];
                if v > cur2 {
                    cur2 = v;
                }
                suff[j] = cur2;
            }
        }
        b0 += w;
    }

    for j in 0..n {
        let left = j.saturating_sub(radius);
        let right = (j + radius).min(n - 1);
        if (left / w) == (right / w) {
            dst[j] = if left == 0 { pref[right] } else { suff[left] };
        } else {
            let a = suff[left];
            let b = pref[right];
            dst[j] = if a >= b { a } else { b };
        }
    }
}

pub fn van_herk_box_max_2d(heightfield: &[f32], ny: usize, nx: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || ny == 0 || nx == 0 {
        return heightfield.to_vec();
    }

    let mut horiz = vec![0.0_f32; ny * nx];

    #[cfg(feature = "parallel")]
    {
        horiz
            .par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, dst_row)| {
                let src_row = &heightfield[i * nx..(i + 1) * nx];
                van_herk_1d_slice(src_row, dst_row, radius);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            let src_row = &heightfield[i * nx..(i + 1) * nx];
            let dst_row = &mut horiz[i * nx..(i + 1) * nx];
            van_herk_1d_slice(src_row, dst_row, radius);
        }
    }

    // Transpose horiz (ny, nx) -> (nx, ny) for cache-friendly & lock-free vertical Van Herk
    let mut horiz_t = vec![0.0_f32; nx * ny];
    for i in 0..ny {
        let row = &horiz[i * nx..(i + 1) * nx];
        for j in 0..nx {
            horiz_t[j * ny + i] = row[j];
        }
    }

    let mut vert_t = vec![0.0_f32; nx * ny];
    #[cfg(feature = "parallel")]
    {
        vert_t
            .par_chunks_mut(ny)
            .enumerate()
            .for_each(|(j, dst_col)| {
                let src_col = &horiz_t[j * ny..(j + 1) * ny];
                van_herk_1d_slice(src_col, dst_col, radius);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for j in 0..nx {
            let src_col = &horiz_t[j * ny..(j + 1) * ny];
            let dst_col = &mut vert_t[j * ny..(j + 1) * ny];
            van_herk_1d_slice(src_col, dst_col, radius);
        }
    }

    let mut out = vec![0.0_f32; ny * nx];
    for j in 0..nx {
        let col = &vert_t[j * ny..(j + 1) * ny];
        for i in 0..ny {
            out[i * nx + j] = col[i];
        }
    }
    out
}

fn build_padded_and_w8_max(
    heightfield: &[f32],
    ny: usize,
    nx: usize,
    pad_top: usize,
    pad_bot: usize,
    pad_left: usize,
    pad_right: usize,
) -> (Vec<f32>, usize, usize, Vec<f32>, usize, usize) {
    let py = ny + pad_top + pad_bot;
    let px = nx + pad_left + pad_right;
    let mut h_pad = vec![0.0_f32; py * px];

    let fill_row = |r: usize, dst_row: &mut [f32]| {
        let src_i = if r < pad_top {
            0
        } else {
            (r - pad_top).min(ny - 1)
        };
        let src = &heightfield[src_i * nx..(src_i + 1) * nx];
        for (c, slot) in dst_row.iter_mut().enumerate() {
            let src_j = if c < pad_left {
                0
            } else {
                (c - pad_left).min(nx - 1)
            };
            *slot = src[src_j];
        }
    };

    #[cfg(feature = "parallel")]
    {
        h_pad
            .par_chunks_mut(px)
            .enumerate()
            .for_each(|(r, dst_row)| fill_row(r, dst_row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for r in 0..py {
            fill_row(r, &mut h_pad[r * px..(r + 1) * px]);
        }
    }

    let wx = px - 7;
    let wy = py - 7;
    let mut row8 = vec![0.0_f32; py * wx];

    let compute_row8 = |r: usize, dst: &mut [f32]| {
        let src = &h_pad[r * px..(r + 1) * px];
        let mut m2 = vec![0.0_f32; px - 1];
        for c in 0..(px - 1) {
            let a = src[c];
            let b = src[c + 1];
            m2[c] = if a >= b { a } else { b };
        }
        let mut m4 = vec![0.0_f32; px - 3];
        for c in 0..(px - 3) {
            let a = m2[c];
            let b = m2[c + 2];
            m4[c] = if a >= b { a } else { b };
        }
        for c in 0..wx {
            let a = m4[c];
            let b = m4[c + 4];
            dst[c] = if a >= b { a } else { b };
        }
    };

    #[cfg(feature = "parallel")]
    {
        row8.par_chunks_mut(wx)
            .enumerate()
            .for_each(|(r, dst)| compute_row8(r, dst));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for r in 0..py {
            compute_row8(r, &mut row8[r * wx..(r + 1) * wx]);
        }
    }

    let mut w8 = vec![0.0_f32; wy * wx];
    let compute_w8_row = |r: usize, dst: &mut [f32]| {
        let r0 = &row8[r * wx..(r + 1) * wx];
        let r1 = &row8[(r + 1) * wx..(r + 2) * wx];
        let r2 = &row8[(r + 2) * wx..(r + 3) * wx];
        let r3 = &row8[(r + 3) * wx..(r + 4) * wx];
        let r4 = &row8[(r + 4) * wx..(r + 5) * wx];
        let r5 = &row8[(r + 5) * wx..(r + 6) * wx];
        let r6 = &row8[(r + 6) * wx..(r + 7) * wx];
        let r7 = &row8[(r + 7) * wx..(r + 8) * wx];
        for c in 0..wx {
            let m01 = if r0[c] >= r1[c] { r0[c] } else { r1[c] };
            let m23 = if r2[c] >= r3[c] { r2[c] } else { r3[c] };
            let m45 = if r4[c] >= r5[c] { r4[c] } else { r5[c] };
            let m67 = if r6[c] >= r7[c] { r6[c] } else { r7[c] };
            let m03 = if m01 >= m23 { m01 } else { m23 };
            let m47 = if m45 >= m67 { m45 } else { m67 };
            dst[c] = if m03 >= m47 { m03 } else { m47 };
        }
    };

    #[cfg(feature = "parallel")]
    {
        w8.par_chunks_mut(wx)
            .enumerate()
            .for_each(|(r, dst)| compute_w8_row(r, dst));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for r in 0..wy {
            compute_w8_row(r, &mut w8[r * wx..(r + 1) * wx]);
        }
    }

    (h_pad, py, px, w8, wy, wx)
}

struct PackedKernelBlocks {
    di: Vec<i32>,
    dj: Vec<i32>,
    dz: Vec<f32>,
    b_di0: Vec<i32>,
    b_dj0: Vec<i32>,
    b_start: Vec<usize>,
    b_end: Vec<usize>,
    b_dz_min: Vec<f32>,
    b_full_flat: Vec<u8>,
}

fn pack_kernel_blocks_8x8(di: &[i32], dj: &[i32], dz: &[f32]) -> PackedKernelBlocks {
    let n_k = di.len();
    let min_di = *di.iter().min().unwrap();
    let min_dj = *dj.iter().min().unwrap();
    let max_di = *di.iter().max().unwrap();
    let max_dj = *dj.iter().max().unwrap();

    let nb_i = (((max_di - min_di) >> 3) + 1) as usize;
    let nb_j = (((max_dj - min_dj) >> 3) + 1) as usize;
    let n_grid = nb_i * nb_j;

    let mut tiles: Vec<Vec<(i32, i32, f32)>> = vec![Vec::new(); n_grid];
    for k in 0..n_k {
        let bi = ((di[k] - min_di) >> 3) as usize;
        let bj = ((dj[k] - min_dj) >> 3) as usize;
        tiles[bi * nb_j + bj].push((di[k], dj[k], dz[k]));
    }

    struct RawBlock {
        di0: i32,
        dj0: i32,
        dz_min: f32,
        has_center: bool,
        full_flat: u8,
        elems: Vec<(i32, i32, f32)>,
    }

    let mut blocks: Vec<RawBlock> = Vec::new();
    for bi in 0..nb_i {
        for bj in 0..nb_j {
            let mut elems = std::mem::take(&mut tiles[bi * nb_j + bj]);
            if elems.is_empty() {
                continue;
            }
            elems.sort_by(|a, b| {
                a.2.total_cmp(&b.2).then_with(|| {
                    let ac = a.0 == 0 && a.1 == 0;
                    let bc = b.0 == 0 && b.1 == 0;
                    bc.cmp(&ac)
                })
            });
            let di0 = min_di + ((bi as i32) << 3);
            let dj0 = min_dj + ((bj as i32) << 3);
            let dz_min = elems[0].2;
            let has_center = elems[0].0 == 0 && elems[0].1 == 0;
            let mut full_flat = 0u8;
            if elems.len() == 64 && elems[63].2 == dz_min {
                let mut seen = [false; 64];
                let mut unique_cnt = 0usize;
                for &(ei, ej, _) in &elems {
                    let loc = ((ei - di0) << 3) + (ej - dj0);
                    if (0..64).contains(&loc) && !seen[loc as usize] {
                        seen[loc as usize] = true;
                        unique_cnt += 1;
                    }
                }
                if unique_cnt == 64 {
                    full_flat = 1;
                }
            }
            blocks.push(RawBlock {
                di0,
                dj0,
                dz_min,
                has_center,
                full_flat,
                elems,
            });
        }
    }

    blocks.sort_by(|a, b| {
        a.dz_min
            .total_cmp(&b.dz_min)
            .then_with(|| b.has_center.cmp(&a.has_center))
    });

    let n_blocks = blocks.len();
    let mut out_di = Vec::with_capacity(n_k);
    let mut out_dj = Vec::with_capacity(n_k);
    let mut out_dz = Vec::with_capacity(n_k);
    let mut b_di0 = Vec::with_capacity(n_blocks);
    let mut b_dj0 = Vec::with_capacity(n_blocks);
    let mut b_start = Vec::with_capacity(n_blocks);
    let mut b_end = Vec::with_capacity(n_blocks);
    let mut b_dz_min = Vec::with_capacity(n_blocks);
    let mut b_full_flat = Vec::with_capacity(n_blocks);

    for blk in blocks {
        let s = out_di.len();
        for (ei, ej, ez) in blk.elems {
            out_di.push(ei);
            out_dj.push(ej);
            out_dz.push(ez);
        }
        let e = out_di.len();
        b_di0.push(blk.di0);
        b_dj0.push(blk.dj0);
        b_start.push(s);
        b_end.push(e);
        b_dz_min.push(blk.dz_min);
        b_full_flat.push(blk.full_flat);
    }

    PackedKernelBlocks {
        di: out_di,
        dj: out_dj,
        dz: out_dz,
        b_di0,
        b_dj0,
        b_start,
        b_end,
        b_dz_min,
        b_full_flat,
    }
}

pub fn compute_surface_contact_z(
    heightfield: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
) -> Vec<f32> {
    let n_k = di.len();
    if ny == 0 || nx == 0 {
        return Vec::new();
    }
    if n_k == 0 {
        return vec![-1e9_f32; ny * nx];
    }

    if n_k < 36 {
        let mut out = vec![0.0_f32; ny * nx];
        let ny_i = ny as i32;
        let nx_i = nx as i32;
        let eval_row = |i: usize, dst_row: &mut [f32]| {
            let i_i = i as i32;
            for (j, slot) in dst_row.iter_mut().enumerate() {
                let j_i = j as i32;
                let mut best = -1e9_f32;
                for k in 0..n_k {
                    let ii = (i_i + di[k]).clamp(0, ny_i - 1) as usize;
                    let jj = (j_i + dj[k]).clamp(0, nx_i - 1) as usize;
                    let val = heightfield[ii * nx + jj] - dz[k];
                    if val > best {
                        best = val;
                    }
                }
                *slot = best;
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
        return out;
    }

    let packed = pack_kernel_blocks_8x8(di, dj, dz);
    let min_b_di0 = *packed.b_di0.iter().min().unwrap();
    let max_b_di0 = *packed.b_di0.iter().max().unwrap();
    let min_b_dj0 = *packed.b_dj0.iter().min().unwrap();
    let max_b_dj0 = *packed.b_dj0.iter().max().unwrap();

    let pad_top = (-min_b_di0).max(0) as usize;
    let pad_bot = (max_b_di0 + 7).max(7) as usize;
    let pad_left = (-min_b_dj0).max(0) as usize;
    let pad_right = (max_b_dj0 + 7).max(7) as usize;

    let (h_pad, _py, px, w8, _wy, wx) =
        build_padded_and_w8_max(heightfield, ny, nx, pad_top, pad_bot, pad_left, pad_right);
    let max_r = di
        .iter()
        .map(|v| v.unsigned_abs() as usize)
        .chain(dj.iter().map(|v| v.unsigned_abs() as usize))
        .max()
        .unwrap_or(0);
    let box_max = van_herk_box_max_2d(heightfield, ny, nx, max_r);

    let n_blocks = packed.b_di0.len();
    let mut out = vec![0.0_f32; ny * nx];

    let eval_tiled_row = |i: usize, dst_row: &mut [f32]| {
        let ip = (i + pad_top) as i32;
        let box_row = &box_max[i * nx..(i + 1) * nx];
        for (j, slot) in dst_row.iter_mut().enumerate() {
            let upper_h = box_row[j];
            if upper_h <= -1e8 {
                *slot = -1e9_f32;
                continue;
            }
            let jp = (j + pad_left) as i32;
            let mut best = -1e9_f32;

            for b in 0..n_blocks {
                let dz0 = packed.b_dz_min[b];
                if upper_h - dz0 <= best {
                    break;
                }
                let wi = (ip + packed.b_di0[b]) as usize;
                let wj = (jp + packed.b_dj0[b]) as usize;
                let bh = w8[wi * wx + wj];
                if bh - dz0 <= best {
                    continue;
                }
                if packed.b_full_flat[b] != 0 {
                    let cand = bh - dz0;
                    if cand > best {
                        best = cand;
                    }
                    continue;
                }
                let s = packed.b_start[b];
                let e = packed.b_end[b];
                for k in s..e {
                    if bh - packed.dz[k] <= best {
                        break;
                    }
                    let hi = (ip + packed.di[k]) as usize;
                    let hj = (jp + packed.dj[k]) as usize;
                    let val = h_pad[hi * px + hj] - packed.dz[k];
                    if val > best {
                        best = val;
                    }
                }
            }
            *slot = best;
        }
    };

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, row)| eval_tiled_row(i, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            eval_tiled_row(i, &mut out[i * nx..(i + 1) * nx]);
        }
    }

    out
}

pub fn compute_tool_achievable_surface(
    z_cl: &[f32],
    ny: usize,
    nx: usize,
    phys_kernel: &ToolKernel,
) -> Vec<f32> {
    if phys_kernel.di.is_empty() {
        return z_cl.to_vec();
    }
    let neg_z: Vec<f32> = z_cl.iter().map(|&v| -v).collect();
    let neg_di: Vec<i32> = phys_kernel.di.iter().map(|&v| -v).collect();
    let neg_dj: Vec<i32> = phys_kernel.dj.iter().map(|&v| -v).collect();
    let mut neg_surface = compute_surface_contact_z(&neg_z, ny, nx, &neg_di, &neg_dj, &phys_kernel.dz);
    for v in &mut neg_surface {
        *v = -*v;
    }
    neg_surface
}

fn van_herk_box_max_2d_seq(heightfield: &[f32], ny: usize, nx: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || ny == 0 || nx == 0 {
        return heightfield.to_vec();
    }

    let mut horiz = vec![0.0_f32; ny * nx];
    for i in 0..ny {
        let src_row = &heightfield[i * nx..(i + 1) * nx];
        let dst_row = &mut horiz[i * nx..(i + 1) * nx];
        van_herk_1d_slice(src_row, dst_row, radius);
    }

    let mut horiz_t = vec![0.0_f32; nx * ny];
    for i in 0..ny {
        let row = &horiz[i * nx..(i + 1) * nx];
        for j in 0..nx {
            horiz_t[j * ny + i] = row[j];
        }
    }

    let mut vert_t = vec![0.0_f32; nx * ny];
    for j in 0..nx {
        let src_col = &horiz_t[j * ny..(j + 1) * ny];
        let dst_col = &mut vert_t[j * ny..(j + 1) * ny];
        van_herk_1d_slice(src_col, dst_col, radius);
    }

    let mut out = vec![0.0_f32; ny * nx];
    for j in 0..nx {
        let col = &vert_t[j * ny..(j + 1) * ny];
        for i in 0..ny {
            out[i * nx + j] = col[i];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_tile_padded_and_w8_max(
    heightfield: &[f32],
    ny: usize,
    nx: usize,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    pad_top: usize,
    pad_bot: usize,
    pad_left: usize,
    pad_right: usize,
    negate: bool,
) -> (Vec<f32>, usize, usize, Vec<f32>, usize, usize) {
    let tile_ny = i1 - i0;
    let tile_nx = j1 - j0;
    let py = tile_ny + pad_top + pad_bot;
    let px = tile_nx + pad_left + pad_right;
    let mut h_pad = vec![0.0_f32; py * px];

    let ny_max = (ny - 1) as i32;
    let nx_max = (nx - 1) as i32;
    let i0_i = i0 as i32;
    let j0_i = j0 as i32;
    let pt_i = pad_top as i32;
    let pl_i = pad_left as i32;

    for r in 0..py {
        let src_i = (i0_i + r as i32 - pt_i).clamp(0, ny_max) as usize;
        let src = &heightfield[src_i * nx..(src_i + 1) * nx];
        let dst = &mut h_pad[r * px..(r + 1) * px];
        if negate {
            for (c, slot) in dst.iter_mut().enumerate() {
                let src_j = (j0_i + c as i32 - pl_i).clamp(0, nx_max) as usize;
                *slot = -src[src_j];
            }
        } else {
            for (c, slot) in dst.iter_mut().enumerate() {
                let src_j = (j0_i + c as i32 - pl_i).clamp(0, nx_max) as usize;
                *slot = src[src_j];
            }
        }
    }

    let wx = px - 7;
    let wy = py - 7;
    let mut row8 = vec![0.0_f32; py * wx];
    let mut m2 = vec![0.0_f32; px - 1];
    let mut m4 = vec![0.0_f32; px - 3];

    for r in 0..py {
        let src = &h_pad[r * px..(r + 1) * px];
        for c in 0..(px - 1) {
            let a = src[c];
            let b = src[c + 1];
            m2[c] = if a >= b { a } else { b };
        }
        for c in 0..(px - 3) {
            let a = m2[c];
            let b = m2[c + 2];
            m4[c] = if a >= b { a } else { b };
        }
        let dst = &mut row8[r * wx..(r + 1) * wx];
        for c in 0..wx {
            let a = m4[c];
            let b = m4[c + 4];
            dst[c] = if a >= b { a } else { b };
        }
    }

    let mut w8 = vec![0.0_f32; wy * wx];
    for r in 0..wy {
        let r0 = &row8[r * wx..(r + 1) * wx];
        let r1 = &row8[(r + 1) * wx..(r + 2) * wx];
        let r2 = &row8[(r + 2) * wx..(r + 3) * wx];
        let r3 = &row8[(r + 3) * wx..(r + 4) * wx];
        let r4 = &row8[(r + 4) * wx..(r + 5) * wx];
        let r5 = &row8[(r + 5) * wx..(r + 6) * wx];
        let r6 = &row8[(r + 6) * wx..(r + 7) * wx];
        let r7 = &row8[(r + 7) * wx..(r + 8) * wx];
        let dst = &mut w8[r * wx..(r + 1) * wx];
        for c in 0..wx {
            let m01 = if r0[c] >= r1[c] { r0[c] } else { r1[c] };
            let m23 = if r2[c] >= r3[c] { r2[c] } else { r3[c] };
            let m45 = if r4[c] >= r5[c] { r4[c] } else { r5[c] };
            let m67 = if r6[c] >= r7[c] { r6[c] } else { r7[c] };
            let m03 = if m01 >= m23 { m01 } else { m23 };
            let m47 = if m45 >= m67 { m45 } else { m67 };
            dst[c] = if m03 >= m47 { m03 } else { m47 };
        }
    }

    (h_pad, py, px, w8, wy, wx)
}

enum AdaptiveTileOutput {
    Flat(f32),
    Active(Vec<f32>),
}

/// Adaptive sparse-tile morphological dilation (`is_erosion = false`) or erosion
/// (`is_erosion = true`).
///
/// Partitions `(ny, nx)` into `tile_side × tile_side` tiles. For each tile whose
/// halo-padded region (`±r_max_di`, `±r_max_dj`) is flat (`tile_max - tile_min <= 1e-4`),
/// the tile is filled directly in O(1) with `tile_max - dz_min` (dilation) or
/// `tile_min + dz_min` (erosion). Active tiles are processed in parallel using the
/// exact `8×8` block-pruned kernel so numerical error vs dense `compute_surface_contact_z`
/// is `0.0`.
///
/// Returns `(output, active_tiles, total_tiles)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_surface_contact_z_adaptive(
    h: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    is_erosion: bool,
    tile_side: usize,
) -> (Vec<f32>, usize, usize) {
    if ny == 0 || nx == 0 {
        return (Vec::new(), 0, 0);
    }
    let tile_side = tile_side.max(1);
    let n_tiles_y = ny.div_ceil(tile_side);
    let n_tiles_x = nx.div_ceil(tile_side);
    let total_tiles = n_tiles_y * n_tiles_x;

    let n_k = di.len();
    if n_k == 0 {
        let out = if is_erosion {
            h.to_vec()
        } else {
            vec![-1e9_f32; ny * nx]
        };
        return (out, 0, total_tiles);
    }

    let r_max_di = di
        .iter()
        .map(|v| v.unsigned_abs() as usize)
        .max()
        .unwrap_or(0);
    let r_max_dj = dj
        .iter()
        .map(|v| v.unsigned_abs() as usize)
        .max()
        .unwrap_or(0);
    let max_r = r_max_di.max(r_max_dj);
    let dz_min = dz.iter().copied().fold(f32::INFINITY, f32::min);

    let eff_di_owned: Vec<i32>;
    let eff_dj_owned: Vec<i32>;
    let (eff_di, eff_dj): (&[i32], &[i32]) = if is_erosion {
        eff_di_owned = di.iter().map(|&v| -v).collect();
        eff_dj_owned = dj.iter().map(|&v| -v).collect();
        (&eff_di_owned, &eff_dj_owned)
    } else {
        (di, dj)
    };

    let packed_opt = if n_k >= 36 {
        let packed = pack_kernel_blocks_8x8(eff_di, eff_dj, dz);
        let min_b_di0 = *packed.b_di0.iter().min().unwrap();
        let max_b_di0 = *packed.b_di0.iter().max().unwrap();
        let min_b_dj0 = *packed.b_dj0.iter().min().unwrap();
        let max_b_dj0 = *packed.b_dj0.iter().max().unwrap();
        let pad_top = (-min_b_di0).max(0) as usize;
        let pad_bot = (max_b_di0 + 7).max(7) as usize;
        let pad_left = (-min_b_dj0).max(0) as usize;
        let pad_right = (max_b_dj0 + 7).max(7) as usize;
        Some((packed, pad_top, pad_bot, pad_left, pad_right))
    } else {
        None
    };

    let ny_i = ny as i32;
    let nx_i = nx as i32;

    let process_tile = |tile_idx: usize| -> (usize, usize, usize, usize, AdaptiveTileOutput) {
        let ti = tile_idx / n_tiles_x;
        let tj = tile_idx % n_tiles_x;
        let i0 = ti * tile_side;
        let i1 = (i0 + tile_side).min(ny);
        let j0 = tj * tile_side;
        let j1 = (j0 + tile_side).min(nx);

        let hi0 = i0.saturating_sub(r_max_di);
        let hi1 = (i1 + r_max_di).min(ny);
        let hj0 = j0.saturating_sub(r_max_dj);
        let hj1 = (j1 + r_max_dj).min(nx);

        let mut tile_min = f32::INFINITY;
        let mut tile_max = f32::NEG_INFINITY;
        for i in hi0..hi1 {
            let row = &h[i * nx + hj0..i * nx + hj1];
            for &v in row {
                if v < tile_min {
                    tile_min = v;
                }
                if v > tile_max {
                    tile_max = v;
                }
            }
        }

        if tile_max - tile_min <= 1e-4 {
            let fill_val = if is_erosion {
                if n_k >= 36 && -tile_min <= -1e8 {
                    1e9_f32
                } else {
                    -((-tile_min - dz_min).max(-1e9_f32))
                }
            } else if n_k >= 36 && tile_max <= -1e8 {
                -1e9_f32
            } else {
                (tile_max - dz_min).max(-1e9_f32)
            };
            return (i0, i1, j0, j1, AdaptiveTileOutput::Flat(fill_val));
        }

        let tile_ny = i1 - i0;
        let tile_nx = j1 - j0;
        let mut tile_out = vec![0.0_f32; tile_ny * tile_nx];

        if let Some((ref packed, pad_top, pad_bot, pad_left, pad_right)) = packed_opt {
            let (h_pad, _py, px, w8, _wy, wx) = build_tile_padded_and_w8_max(
                h, ny, nx, i0, i1, j0, j1, pad_top, pad_bot, pad_left, pad_right, is_erosion,
            );

            // Tile-local box_max with exact clamped boundary matching dense van_herk_box_max_2d
            let by = tile_ny + 2 * max_r;
            let bx = tile_nx + 2 * max_r;
            let mut box_src = vec![0.0_f32; by * bx];
            let i0_i = i0 as i32;
            let j0_i = j0 as i32;
            let mr_i = max_r as i32;
            for r in 0..by {
                let src_i = (i0_i + r as i32 - mr_i).clamp(0, ny_i - 1) as usize;
                let src = &h[src_i * nx..(src_i + 1) * nx];
                let dst = &mut box_src[r * bx..(r + 1) * bx];
                if is_erosion {
                    for (c, slot) in dst.iter_mut().enumerate() {
                        let src_j = (j0_i + c as i32 - mr_i).clamp(0, nx_i - 1) as usize;
                        *slot = -src[src_j];
                    }
                } else {
                    for (c, slot) in dst.iter_mut().enumerate() {
                        let src_j = (j0_i + c as i32 - mr_i).clamp(0, nx_i - 1) as usize;
                        *slot = src[src_j];
                    }
                }
            }
            let box_max = van_herk_box_max_2d_seq(&box_src, by, bx, max_r);

            let n_blocks = packed.b_di0.len();
            for li in 0..tile_ny {
                let ip = (li + pad_top) as i32;
                let box_row = &box_max[(li + max_r) * bx..(li + max_r + 1) * bx];
                let dst_row = &mut tile_out[li * tile_nx..(li + 1) * tile_nx];
                for (lj, slot) in dst_row.iter_mut().enumerate() {
                    let upper_h = box_row[lj + max_r];
                    if upper_h <= -1e8 {
                        *slot = if is_erosion { 1e9_f32 } else { -1e9_f32 };
                        continue;
                    }
                    let jp = (lj + pad_left) as i32;
                    let mut best = -1e9_f32;

                    for b in 0..n_blocks {
                        let dz0 = packed.b_dz_min[b];
                        if upper_h - dz0 <= best {
                            break;
                        }
                        let wi = (ip + packed.b_di0[b]) as usize;
                        let wj = (jp + packed.b_dj0[b]) as usize;
                        let bh = w8[wi * wx + wj];
                        if bh - dz0 <= best {
                            continue;
                        }
                        if packed.b_full_flat[b] != 0 {
                            let cand = bh - dz0;
                            if cand > best {
                                best = cand;
                            }
                            continue;
                        }
                        let s = packed.b_start[b];
                        let e = packed.b_end[b];
                        for k in s..e {
                            if bh - packed.dz[k] <= best {
                                break;
                            }
                            let hi = (ip + packed.di[k]) as usize;
                            let hj = (jp + packed.dj[k]) as usize;
                            let val = h_pad[hi * px + hj] - packed.dz[k];
                            if val > best {
                                best = val;
                            }
                        }
                    }
                    *slot = if is_erosion { -best } else { best };
                }
            }
        } else {
            for li in 0..tile_ny {
                let i_i = (i0 + li) as i32;
                let dst_row = &mut tile_out[li * tile_nx..(li + 1) * tile_nx];
                for (lj, slot) in dst_row.iter_mut().enumerate() {
                    let j_i = (j0 + lj) as i32;
                    let mut best = -1e9_f32;
                    for k in 0..n_k {
                        let ii = (i_i + eff_di[k]).clamp(0, ny_i - 1) as usize;
                        let jj = (j_i + eff_dj[k]).clamp(0, nx_i - 1) as usize;
                        let hv = if is_erosion {
                            -h[ii * nx + jj]
                        } else {
                            h[ii * nx + jj]
                        };
                        let val = hv - dz[k];
                        if val > best {
                            best = val;
                        }
                    }
                    *slot = if is_erosion { -best } else { best };
                }
            }
        }

        (i0, i1, j0, j1, AdaptiveTileOutput::Active(tile_out))
    };

    #[cfg(feature = "parallel")]
    let tile_results: Vec<_> = (0..total_tiles).into_par_iter().map(process_tile).collect();
    #[cfg(not(feature = "parallel"))]
    let tile_results: Vec<_> = (0..total_tiles).map(process_tile).collect();

    let mut out = vec![0.0_f32; ny * nx];
    let mut active_tiles = 0usize;
    for (i0, i1, j0, j1, res) in tile_results {
        let tile_nx = j1 - j0;
        match res {
            AdaptiveTileOutput::Flat(val) => {
                for i in i0..i1 {
                    out[i * nx + j0..i * nx + j1].fill(val);
                }
            }
            AdaptiveTileOutput::Active(buf) => {
                active_tiles += 1;
                for (li, i) in (i0..i1).enumerate() {
                    out[i * nx + j0..i * nx + j1]
                        .copy_from_slice(&buf[li * tile_nx..(li + 1) * tile_nx]);
                }
            }
        }
    }

    (out, active_tiles, total_tiles)
}

fn build_tile16_max(stock_z: &[f32], ny: usize, nx: usize) -> (Vec<f32>, usize, usize, f64) {
    let ty = (ny + 15) >> 4;
    let tx = (nx + 15) >> 4;
    let mut tile_max = vec![0.0_f32; ty * tx];
    let mut row_maxes = vec![-1e30_f32; ty];

    let compute_tile_row = |ti: usize, dst_row: &mut [f32]| -> f32 {
        let i0 = ti << 4;
        let i1 = (i0 + 16).min(ny);
        let mut r_best = -1e30_f32;
        for (tj, slot) in dst_row.iter_mut().enumerate() {
            let j0 = tj << 4;
            let j1 = (j0 + 16).min(nx);
            let mut m = stock_z[i0 * nx + j0];
            for i in i0..i1 {
                let row = &stock_z[i * nx + j0..i * nx + j1];
                for &v in row {
                    if v > m {
                        m = v;
                    }
                }
            }
            *slot = m;
            if m > r_best {
                r_best = m;
            }
        }
        r_best
    };

    #[cfg(feature = "parallel")]
    {
        tile_max
            .par_chunks_mut(tx)
            .zip(row_maxes.par_iter_mut())
            .enumerate()
            .for_each(|(ti, (dst_row, rm))| {
                *rm = compute_tile_row(ti, dst_row);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for ti in 0..ty {
            row_maxes[ti] = compute_tile_row(ti, &mut tile_max[ti * tx..(ti + 1) * tx]);
        }
    }

    let g_max = row_maxes
        .iter()
        .copied()
        .fold(-1e30_f32, f32::max) as f64;
    (tile_max, ty, tx, g_max)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_continuous_segment_cut_z(
    gx: f64,
    gy: f64,
    cur_z: f64,
    xs: f64,
    ys: f64,
    zs: f64,
    dx_s: f64,
    dy_s: f64,
    dz_s: f64,
    len_sq: f64,
    inv_len_sq: f64,
    r_cut_sq: f64,
    params: &ToolProfileParams,
) -> f64 {
    let vx0 = gx - xs;
    let vy0 = gy - ys;

    if len_sq <= 1e-12 {
        let pz = if dz_s >= 0.0 { zs } else { zs + dz_s };
        if cur_z <= pz {
            return cur_z;
        }
        let r_sq = vx0 * vx0 + vy0 * vy0;
        if r_sq > r_cut_sq {
            return cur_z;
        }
        let prof = evaluate_tool_profile_scalar(r_sq.sqrt(), params);
        let cand = pz + prof;
        return if cand < cur_z { cand } else { cur_z };
    }

    let t_raw = (vx0 * dx_s + vy0 * dy_s) * inv_len_sq;
    let t_proj = t_raw.clamp(0.0, 1.0);

    if dz_s.abs() <= 1e-5 {
        let pz = zs + t_proj * dz_s;
        if cur_z <= pz {
            return cur_z;
        }
        let rx = vx0 - t_proj * dx_s;
        let ry = vy0 - t_proj * dy_s;
        let r_sq = rx * rx + ry * ry;
        if r_sq > r_cut_sq {
            return cur_z;
        }
        if params.tool_type_code == TOOL_CODE_FLAT && params.radial_allowance <= 0.0 {
            return if pz < cur_z { pz } else { cur_z };
        }
        if params.tool_type_code == TOOL_CODE_BALL && params.radial_allowance <= 0.0 {
            let rad = if params.r_shank > 1e-5 {
                params.r_shank
            } else {
                1e-5
            };
            let rem = rad * rad - r_sq;
            let cand = pz + rad - if rem > 0.0 { rem.sqrt() } else { 0.0 };
            return if cand < cur_z { cand } else { cur_z };
        }
        let prof = evaluate_tool_profile_scalar(r_sq.sqrt(), params);
        let cand = pz + prof;
        return if cand < cur_z { cand } else { cur_z };
    }

    let cross = vx0 * dy_s - vy0 * dx_s;
    let d_perp_sq = cross * cross * inv_len_sq;
    if d_perp_sq > r_cut_sq {
        return cur_z;
    }

    let dt_max = ((r_cut_sq - d_perp_sq) * inv_len_sq).sqrt();
    let t_lo = (t_raw - dt_max).max(0.0);
    let t_hi = (t_raw + dt_max).min(1.0);
    if t_lo > t_hi {
        return cur_z;
    }

    let mut best = cur_z;

    // 1. Closest-XY projection point t_proj
    let pz0 = zs + t_proj * dz_s;
    if pz0 < best {
        let rx0 = vx0 - t_proj * dx_s;
        let ry0 = vy0 - t_proj * dy_s;
        let r_sq0 = rx0 * rx0 + ry0 * ry0;
        if r_sq0 <= r_cut_sq {
            let c0 = pz0 + evaluate_tool_profile_scalar(r_sq0.sqrt(), params);
            if c0 < best {
                best = c0;
            }
        }
    }

    // 2. Deeper boundary of tool contact interval
    let t_deep = if dz_s < 0.0 { t_hi } else { t_lo };
    if (t_deep - t_proj).abs() > 1e-6 {
        let pzd = zs + t_deep * dz_s;
        if pzd < best {
            let rxd = vx0 - t_deep * dx_s;
            let ryd = vy0 - t_deep * dy_s;
            let r_sqd = rxd * rxd + ryd * ryd;
            if r_sqd <= r_cut_sq {
                let cd = pzd + evaluate_tool_profile_scalar(r_sqd.sqrt(), params);
                if cd < best {
                    best = cd;
                }
            }
        }
    }

    // 3. Swept-envelope tangency point for sloped 3D ball / conical / flat-tip moves
    if dz_s * dz_s > 0.0004 * len_sq {
        if params.tool_type_code == TOOL_CODE_BALL && params.radial_allowance <= 0.0 {
            let rad = if params.r_shank > 1e-5 {
                params.r_shank
            } else {
                1e-5
            };
            let rem_b = rad * rad - d_perp_sq;
            if rem_b > 0.0 {
                let s_opt = -(dz_s / (len_sq + dz_s * dz_s).sqrt()) * rem_b.sqrt();
                let t_opt = (t_raw + s_opt * inv_len_sq.sqrt()).clamp(t_lo, t_hi);
                let pzo = zs + t_opt * dz_s;
                if pzo < best {
                    let rxo = vx0 - t_opt * dx_s;
                    let ryo = vy0 - t_opt * dy_s;
                    let co = pzo + evaluate_tool_profile_scalar((rxo * rxo + ryo * ryo).sqrt(), params);
                    if co < best {
                        best = co;
                    }
                }
            }
        } else {
            let r_feat = (if params.r_tip > 0.0 {
                params.r_tip
            } else {
                params.r_shank
            }) + params.radial_allowance;
            let rem_f = r_feat * r_feat - d_perp_sq;
            if rem_f > 0.0 {
                let dt_f = (rem_f * inv_len_sq).sqrt();
                let t_tip = (if dz_s < 0.0 {
                    t_raw + dt_f
                } else {
                    t_raw - dt_f
                })
                .clamp(t_lo, t_hi);
                let pzt = zs + t_tip * dz_s;
                if pzt < best {
                    let rxt = vx0 - t_tip * dx_s;
                    let ryt = vy0 - t_tip * dy_s;
                    let ct = pzt + evaluate_tool_profile_scalar((rxt * rxt + ryt * ryt).sqrt(), params);
                    if ct < best {
                        best = ct;
                    }
                }
            }

            let t_mid = 0.5 * (t_proj + t_deep);
            let pzm = zs + t_mid * dz_s;
            if pzm < best {
                let rxm = vx0 - t_mid * dx_s;
                let rym = vy0 - t_mid * dy_s;
                let cm = pzm + evaluate_tool_profile_scalar((rxm * rxm + rym * rym).sqrt(), params);
                if cm < best {
                    best = cm;
                }
            }
        }
    }

    best
}

struct ActiveSegment {
    xs: f64,
    ys: f64,
    zs: f64,
    dx_s: f64,
    dy_s: f64,
    dz_s: f64,
    len_sq: f64,
    r_cut: f64,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
}

#[allow(clippy::too_many_arguments)]
fn stamp_few_segments_serial(
    stock_z: &mut [f32],
    ny: usize,
    nx: usize,
    segments: &[[f32; 6]],
    x0: f64,
    y0: f64,
    dx: f64,
    params: &ToolProfileParams,
) {
    let inv_dx = 1.0 / dx;
    let r_max = params.r_shank + params.radial_allowance + 1e-5;
    let ny_i = ny as isize;
    let nx_i = nx as isize;

    for seg in segments {
        let xs = seg[0] as f64;
        let ys = seg[1] as f64;
        let zs = seg[2] as f64;
        let xe = seg[3] as f64;
        let ye = seg[4] as f64;
        let ze = seg[5] as f64;

        let min_x = xs.min(xe);
        let max_x = xs.max(xe);
        let min_y = ys.min(ye);
        let max_y = ys.max(ye);

        let i0_s = ((((min_y - r_max) - y0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let i1_s = ((((max_y + r_max) - y0) * inv_dx + 1e-6).floor() as isize).min(ny_i - 1);
        let j0_s = ((((min_x - r_max) - x0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let j1_s = ((((max_x + r_max) - x0) * inv_dx + 1e-6).floor() as isize).min(nx_i - 1);
        if i0_s > i1_s || j0_s > j1_s {
            continue;
        }

        let z_min_s = zs.min(ze);
        let mut box_max = -1e30_f64;
        for i in (i0_s as usize)..=(i1_s as usize) {
            let row = &stock_z[i * nx + (j0_s as usize)..=i * nx + (j1_s as usize)];
            for &v in row {
                let vf = v as f64;
                if vf > box_max {
                    box_max = vf;
                }
            }
        }
        if z_min_s >= box_max {
            continue;
        }

        let r_cut = active_cut_radius_scalar(box_max - z_min_s, params);
        if r_cut < 0.0 {
            continue;
        }
        let r_cut_sq = r_cut * r_cut;

        let i0 = ((((min_y - r_cut) - y0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let i1 = ((((max_y + r_cut) - y0) * inv_dx + 1e-6).floor() as isize).min(ny_i - 1);
        let j0 = ((((min_x - r_cut) - x0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let j1 = ((((max_x + r_cut) - x0) * inv_dx + 1e-6).floor() as isize).min(nx_i - 1);
        if i0 > i1 || j0 > j1 {
            continue;
        }

        let dx_s = xe - xs;
        let dy_s = ye - ys;
        let dz_s = ze - zs;
        let len_sq = dx_s * dx_s + dy_s * dy_s;
        let inv_len_sq = if len_sq > 1e-12 { 1.0 / len_sq } else { 0.0 };
        let abs_dy = dy_s.abs();

        for i in (i0 as usize)..=(i1 as usize) {
            let gy = y0 + (i as f64) * dx;
            let vy0 = gy - ys;
            let (t_r0, t_r1) = if abs_dy <= 1e-9 {
                if vy0.abs() > r_cut {
                    continue;
                }
                (0.0, 1.0)
            } else {
                let ta = (vy0 - r_cut) / dy_s;
                let tb = (vy0 + r_cut) / dy_s;
                let lo = ta.min(tb).max(0.0);
                let hi = ta.max(tb).min(1.0);
                if lo > hi {
                    continue;
                }
                (lo, hi)
            };

            let xa = xs + t_r0 * dx_s;
            let xb = xs + t_r1 * dx_s;
            let rj0 = ((((xa.min(xb) - r_cut) - x0) * inv_dx - 1e-6).ceil() as isize).max(j0);
            let rj1 = ((((xa.max(xb) + r_cut) - x0) * inv_dx + 1e-6).floor() as isize).min(j1);
            if rj0 > rj1 {
                continue;
            }

            let row = &mut stock_z[i * nx..(i + 1) * nx];
            for j in (rj0 as usize)..=(rj1 as usize) {
                let cur_z = row[j] as f64;
                if cur_z <= z_min_s {
                    continue;
                }
                let gx = x0 + (j as f64) * dx;
                let new_z = eval_continuous_segment_cut_z(
                    gx, gy, cur_z, xs, ys, zs, dx_s, dy_s, dz_s, len_sq, inv_len_sq, r_cut_sq,
                    params,
                );
                if new_z < cur_z {
                    row[j] = new_z as f32;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn stamp_toolpath_into_stock(
    stock_z: &mut [f32],
    ny: usize,
    nx: usize,
    segments: &[[f32; 6]],
    x0: f64,
    y0: f64,
    dx: f64,
    params: &ToolProfileParams,
) {
    if segments.is_empty() || ny == 0 || nx == 0 {
        return;
    }

    let est_seg_cells = (segments.len() as f64) * ((2.0 * params.r_shank / dx.max(1e-5) + 3.0).powi(2));
    if segments.len() <= 64 && est_seg_cells < 250_000.0 {
        stamp_few_segments_serial(stock_z, ny, nx, segments, x0, y0, dx, params);
        return;
    }

    let (tile_max, ty, tx, g_max) = build_tile16_max(stock_z, ny, nx);
    let inv_dx = 1.0 / dx;
    let n_strips = (ny + 31) >> 5;
    let ny_i = ny as isize;
    let nx_i = nx as isize;

    let mut active: Vec<ActiveSegment> = Vec::with_capacity(segments.len());
    let mut strip_bins: Vec<Vec<usize>> = vec![Vec::new(); n_strips];

    for seg in segments {
        let xs = seg[0] as f64;
        let ys = seg[1] as f64;
        let zs = seg[2] as f64;
        let xe = seg[3] as f64;
        let ye = seg[4] as f64;
        let ze = seg[5] as f64;

        let z_min_s = zs.min(ze);
        if z_min_s >= g_max {
            continue;
        }
        let r_glob = active_cut_radius_scalar(g_max - z_min_s, params);
        if r_glob < 0.0 {
            continue;
        }

        let min_x = xs.min(xe);
        let max_x = xs.max(xe);
        let min_y = ys.min(ye);
        let max_y = ys.max(ye);

        let gi0 = (((min_y - r_glob) - y0) * inv_dx).floor() as isize;
        let gi1 = (((max_y + r_glob) - y0) * inv_dx).ceil() as isize;
        let gj0 = (((min_x - r_glob) - x0) * inv_dx).floor() as isize;
        let gj1 = (((max_x + r_glob) - x0) * inv_dx).ceil() as isize;
        if gi1 < 0 || gi0 >= ny_i || gj1 < 0 || gj0 >= nx_i {
            continue;
        }

        let ti0 = if gi0 < 0 { 0 } else { (gi0 >> 4) as usize }.min(ty - 1);
        let ti1 = ((gi1 >> 4).max(0) as usize).min(ty - 1);
        let tj0 = if gj0 < 0 { 0 } else { (gj0 >> 4) as usize }.min(tx - 1);
        let tj1 = ((gj1 >> 4).max(0) as usize).min(tx - 1);

        let mut loc_max = -1e30_f64;
        for ti in ti0..=ti1 {
            for tj in tj0..=tj1 {
                let v = tile_max[ti * tx + tj] as f64;
                if v > loc_max {
                    loc_max = v;
                }
            }
        }
        if z_min_s >= loc_max {
            continue;
        }

        let r_cut = active_cut_radius_scalar(loc_max - z_min_s, params);
        if r_cut < 0.0 {
            continue;
        }

        let i0_s = ((((min_y - r_cut) - y0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let i1_s = ((((max_y + r_cut) - y0) * inv_dx + 1e-6).floor() as isize).min(ny_i - 1);
        let j0_s = ((((min_x - r_cut) - x0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let j1_s = ((((max_x + r_cut) - x0) * inv_dx + 1e-6).floor() as isize).min(nx_i - 1);
        if i0_s > i1_s || j0_s > j1_s {
            continue;
        }

        let i0 = i0_s as usize;
        let i1 = i1_s as usize;
        let j0 = j0_s as usize;
        let j1 = j1_s as usize;

        let dx_s = xe - xs;
        let dy_s = ye - ys;
        let dz_s = ze - zs;
        let len_sq = dx_s * dx_s + dy_s * dy_s;

        let idx = active.len();
        active.push(ActiveSegment {
            xs,
            ys,
            zs,
            dx_s,
            dy_s,
            dz_s,
            len_sq,
            r_cut,
            i0,
            i1,
            j0,
            j1,
        });

        for st in (i0 >> 5)..=(i1 >> 5) {
            strip_bins[st].push(idx);
        }
    }

    if active.is_empty() {
        return;
    }

    let process_strip = |st: usize, strip_slice: &mut [f32]| {
        let bin = &strip_bins[st];
        if bin.is_empty() {
            return;
        }
        let row_lo = st << 5;
        let row_hi = (row_lo + 32).min(ny);

        for &k in bin {
            let s = &active[k];
            let r_cut_sq = s.r_cut * s.r_cut;
            let inv_len_sq = if s.len_sq > 1e-12 {
                1.0 / s.len_sq
            } else {
                0.0
            };
            let z_min_seg = if s.dz_s >= 0.0 {
                s.zs
            } else {
                s.zs + s.dz_s
            };
            let ii0 = s.i0.max(row_lo);
            let ii1 = s.i1.min(row_hi - 1);
            let abs_dy = s.dy_s.abs();

            for i in ii0..=ii1 {
                let gy = y0 + (i as f64) * dx;
                let vy0 = gy - s.ys;
                let (t_r0, t_r1) = if abs_dy <= 1e-9 {
                    if vy0.abs() > s.r_cut {
                        continue;
                    }
                    (0.0, 1.0)
                } else {
                    let ta = (vy0 - s.r_cut) / s.dy_s;
                    let tb = (vy0 + s.r_cut) / s.dy_s;
                    let lo = ta.min(tb).max(0.0);
                    let hi = ta.max(tb).min(1.0);
                    if lo > hi {
                        continue;
                    }
                    (lo, hi)
                };

                let xa = s.xs + t_r0 * s.dx_s;
                let xb = s.xs + t_r1 * s.dx_s;
                let rj0 = ((((xa.min(xb) - s.r_cut) - x0) * inv_dx - 1e-6).ceil() as isize)
                    .max(s.j0 as isize);
                let rj1 = ((((xa.max(xb) + s.r_cut) - x0) * inv_dx + 1e-6).floor() as isize)
                    .min(s.j1 as isize);
                if rj0 > rj1 {
                    continue;
                }

                let local_i = i - row_lo;
                let row = &mut strip_slice[local_i * nx..(local_i + 1) * nx];
                for j in (rj0 as usize)..=(rj1 as usize) {
                    let cur_z = row[j] as f64;
                    if cur_z <= z_min_seg {
                        continue;
                    }
                    let gx = x0 + (j as f64) * dx;
                    let new_z = eval_continuous_segment_cut_z(
                        gx, gy, cur_z, s.xs, s.ys, s.zs, s.dx_s, s.dy_s, s.dz_s, s.len_sq,
                        inv_len_sq, r_cut_sq, params,
                    );
                    if new_z < cur_z {
                        row[j] = new_z as f32;
                    }
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        stock_z
            .par_chunks_mut(32 * nx)
            .enumerate()
            .for_each(|(st, strip_slice)| process_strip(st, strip_slice));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (st, strip_slice) in stock_z.chunks_mut(32 * nx).enumerate() {
            process_strip(st, strip_slice);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn max_stock_removal_for_segments(
    stock_z: &[f32],
    ny: usize,
    nx: usize,
    segments: &[[f32; 6]],
    x0: f64,
    y0: f64,
    dx: f64,
    params: &ToolProfileParams,
) -> f64 {
    if segments.is_empty() || ny == 0 || nx == 0 {
        return 0.0;
    }

    let inv_dx = 1.0 / dx;
    let r_max = params.r_shank + params.radial_allowance + 1e-5;
    let ny_i = ny as isize;
    let nx_i = nx as isize;
    let mut max_rem = 0.0_f64;

    for seg in segments {
        let xs = seg[0] as f64;
        let ys = seg[1] as f64;
        let zs = seg[2] as f64;
        let xe = seg[3] as f64;
        let ye = seg[4] as f64;
        let ze = seg[5] as f64;

        let min_x = xs.min(xe);
        let max_x = xs.max(xe);
        let min_y = ys.min(ye);
        let max_y = ys.max(ye);

        let i0_s = ((((min_y - r_max) - y0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let i1_s = ((((max_y + r_max) - y0) * inv_dx + 1e-6).floor() as isize).min(ny_i - 1);
        let j0_s = ((((min_x - r_max) - x0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let j1_s = ((((max_x + r_max) - x0) * inv_dx + 1e-6).floor() as isize).min(nx_i - 1);
        if i0_s > i1_s || j0_s > j1_s {
            continue;
        }

        let z_min_s = zs.min(ze);
        let mut box_max = -1e30_f64;
        for i in (i0_s as usize)..=(i1_s as usize) {
            for j in (j0_s as usize)..=(j1_s as usize) {
                let v = stock_z[i * nx + j] as f64;
                if v > box_max {
                    box_max = v;
                }
            }
        }
        if box_max - z_min_s <= max_rem {
            continue;
        }

        let r_cut = active_cut_radius_scalar(box_max - z_min_s, params);
        if r_cut < 0.0 {
            continue;
        }
        let r_cut_sq = r_cut * r_cut;

        let i0 = ((((min_y - r_cut) - y0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let i1 = ((((max_y + r_cut) - y0) * inv_dx + 1e-6).floor() as isize).min(ny_i - 1);
        let j0 = ((((min_x - r_cut) - x0) * inv_dx - 1e-6).ceil() as isize).max(0);
        let j1 = ((((max_x + r_cut) - x0) * inv_dx + 1e-6).floor() as isize).min(nx_i - 1);
        if i0 > i1 || j0 > j1 {
            continue;
        }

        let dx_s = xe - xs;
        let dy_s = ye - ys;
        let dz_s = ze - zs;
        let len_sq = dx_s * dx_s + dy_s * dy_s;
        let inv_len_sq = if len_sq > 1e-12 { 1.0 / len_sq } else { 0.0 };
        let abs_dy = dy_s.abs();

        for i in (i0 as usize)..=(i1 as usize) {
            let gy = y0 + (i as f64) * dx;
            let vy0 = gy - ys;
            let (t_r0, t_r1) = if abs_dy <= 1e-9 {
                if vy0.abs() > r_cut {
                    continue;
                }
                (0.0, 1.0)
            } else {
                let ta = (vy0 - r_cut) / dy_s;
                let tb = (vy0 + r_cut) / dy_s;
                let lo = ta.min(tb).max(0.0);
                let hi = ta.max(tb).min(1.0);
                if lo > hi {
                    continue;
                }
                (lo, hi)
            };

            let xa = xs + t_r0 * dx_s;
            let xb = xs + t_r1 * dx_s;
            let rj0 = ((((xa.min(xb) - r_cut) - x0) * inv_dx - 1e-6).ceil() as isize).max(j0);
            let rj1 = ((((xa.max(xb) + r_cut) - x0) * inv_dx + 1e-6).floor() as isize).min(j1);
            if rj0 > rj1 {
                continue;
            }

            for j in (rj0 as usize)..=(rj1 as usize) {
                let cur_z = stock_z[i * nx + j] as f64;
                if cur_z - z_min_s <= max_rem {
                    continue;
                }
                let gx = x0 + (j as f64) * dx;
                let new_z = eval_continuous_segment_cut_z(
                    gx, gy, cur_z, xs, ys, zs, dx_s, dy_s, dz_s, len_sq, inv_len_sq, r_cut_sq,
                    params,
                );
                let rem = cur_z - new_z;
                if rem > max_rem {
                    max_rem = rem;
                }
            }
        }
    }

    max_rem
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn bilinear_sample(
    grid_z: &[f32],
    ny: usize,
    nx: usize,
    x: f64,
    y: f64,
    x0: f64,
    y0: f64,
    dx: f64,
) -> f64 {
    if ny == 0 || nx == 0 {
        return 0.0;
    }
    if ny == 1 && nx == 1 {
        return grid_z[0] as f64;
    }
    let fx = (x - x0) / dx;
    let fy = (y - y0) / dx;
    let mut j0 = fx.floor() as isize;
    let mut i0 = fy.floor() as isize;
    let mut du = fx - (j0 as f64);
    let mut dv = fy - (i0 as f64);

    if nx == 1 {
        j0 = 0;
        du = 0.0;
    } else if j0 < 0 {
        j0 = 0;
        du = 0.0;
    } else if j0 >= (nx as isize) - 1 {
        j0 = (nx as isize) - 2;
        du = 1.0;
    }

    if ny == 1 {
        i0 = 0;
        dv = 0.0;
    } else if i0 < 0 {
        i0 = 0;
        dv = 0.0;
    } else if i0 >= (ny as isize) - 1 {
        i0 = (ny as isize) - 2;
        dv = 1.0;
    }

    let iu = i0 as usize;
    let ju = j0 as usize;
    let iu1 = (iu + 1).min(ny - 1);
    let ju1 = (ju + 1).min(nx - 1);

    let z00 = grid_z[iu * nx + ju] as f64;
    let z10 = grid_z[iu * nx + ju1] as f64;
    let z01 = grid_z[iu1 * nx + ju] as f64;
    let z11 = grid_z[iu1 * nx + ju1] as f64;

    (1.0 - dv) * ((1.0 - du) * z00 + du * z10) + dv * ((1.0 - du) * z01 + du * z11)
}

#[allow(clippy::too_many_arguments)]
pub fn max_z_along_link(
    contact_z: &[f32],
    ny: usize,
    nx: usize,
    xs: f64,
    ys: f64,
    xe: f64,
    ye: f64,
    x0: f64,
    y0: f64,
    dx: f64,
) -> f64 {
    let dist = (xe - xs).hypot(ye - ys);
    let steps = ((dist / (0.5 * dx)).ceil() as usize).max(2);
    let mut highest = -1e9_f64;
    for k in 0..=steps {
        let t = (k as f64) / (steps as f64);
        let px = xs + t * (xe - xs);
        let py = ys + t * (ye - ys);
        let val = bilinear_sample(contact_z, ny, nx, px, py, x0, y0, dx);
        if val > highest {
            highest = val;
        }
    }
    highest
}

/// Optional GPU / SIMD compute accelerator trait so `coincam-gpu` can accelerate
/// morphological contact-Z dilation, achievable-surface erosion, and continuous stock stamping
/// transparently with exact CPU fallback.
pub trait ComputeAccelerator: Send + Sync {
    fn name(&self) -> &str;

    fn contact_z(
        &self,
        heightfield: &[f32],
        ny: usize,
        nx: usize,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
    ) -> Option<Vec<f32>>;

    fn achievable_surface(
        &self,
        z_cl: &[f32],
        ny: usize,
        nx: usize,
        phys_kernel: &ToolKernel,
    ) -> Option<Vec<f32>> {
        if phys_kernel.di.is_empty() {
            return Some(z_cl.to_vec());
        }
        let neg_z: Vec<f32> = z_cl.iter().map(|&v| -v).collect();
        let neg_di: Vec<i32> = phys_kernel.di.iter().map(|&v| -v).collect();
        let neg_dj: Vec<i32> = phys_kernel.dj.iter().map(|&v| -v).collect();
        let mut out = self.contact_z(&neg_z, ny, nx, &neg_di, &neg_dj, &phys_kernel.dz)?;
        for v in &mut out {
            *v = -*v;
        }
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn stamp_stock(
        &self,
        stock_z: &mut [f32],
        ny: usize,
        nx: usize,
        segments: &[[f32; 6]],
        x0: f64,
        y0: f64,
        dx: f64,
        params: &ToolProfileParams,
    ) -> bool;
}

#[derive(Default, Clone, Copy, Debug)]
pub struct CpuAccelerator;

impl ComputeAccelerator for CpuAccelerator {
    fn name(&self) -> &str {
        #[cfg(feature = "parallel")]
        {
            "cpu-rayon"
        }
        #[cfg(not(feature = "parallel"))]
        {
            "cpu-serial"
        }
    }

    fn contact_z(
        &self,
        heightfield: &[f32],
        ny: usize,
        nx: usize,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
    ) -> Option<Vec<f32>> {
        Some(compute_surface_contact_z(heightfield, ny, nx, di, dj, dz))
    }

    fn stamp_stock(
        &self,
        stock_z: &mut [f32],
        ny: usize,
        nx: usize,
        segments: &[[f32; 6]],
        x0: f64,
        y0: f64,
        dx: f64,
        params: &ToolProfileParams,
    ) -> bool {
        stamp_toolpath_into_stock(stock_z, ny, nx, segments, x0, y0, dx, params);
        true
    }
}

pub fn compute_surface_contact_z_with_accel(
    heightfield: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    accel: Option<&dyn ComputeAccelerator>,
) -> Vec<f32> {
    if let Some(a) = accel {
        if let Some(res) = a.contact_z(heightfield, ny, nx, di, dj, dz) {
            return res;
        }
    }
    compute_surface_contact_z(heightfield, ny, nx, di, dj, dz)
}

pub fn compute_tool_achievable_surface_with_accel(
    z_cl: &[f32],
    ny: usize,
    nx: usize,
    phys_kernel: &ToolKernel,
    accel: Option<&dyn ComputeAccelerator>,
) -> Vec<f32> {
    if let Some(a) = accel {
        if let Some(res) = a.achievable_surface(z_cl, ny, nx, phys_kernel) {
            return res;
        }
    }
    compute_tool_achievable_surface(z_cl, ny, nx, phys_kernel)
}

#[allow(clippy::too_many_arguments)]
pub fn stamp_toolpath_into_stock_with_accel(
    stock_z: &mut [f32],
    ny: usize,
    nx: usize,
    segments: &[[f32; 6]],
    x0: f64,
    y0: f64,
    dx: f64,
    params: &ToolProfileParams,
    accel: Option<&dyn ComputeAccelerator>,
) {
    if let Some(a) = accel {
        if a.stamp_stock(stock_z, ny, nx, segments, x0, y0, dx, params) {
            return;
        }
    }
    stamp_toolpath_into_stock(stock_z, ny, nx, segments, x0, y0, dx, params);
}

/// Boxed future alias without a `Send` bound so `wasm32` WebGPU futures are supported
/// without external proc-macro dependencies.
pub type BoxFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + 'a>>;

/// Async GPU / WebGPU compute accelerator trait for morphological contact-Z dilation,
/// achievable-surface erosion, and continuous stock stamping with exact CPU fallback.
pub trait AsyncComputeAccelerator {
    fn name(&self) -> &str;

    fn compute_surface_contact_z<'a>(
        &'a self,
        heightfield: &'a [f32],
        ny: usize,
        nx: usize,
        di: &'a [i32],
        dj: &'a [i32],
        dz: &'a [f32],
    ) -> BoxFuture<'a, Option<Vec<f32>>>;

    fn compute_tool_achievable_surface<'a>(
        &'a self,
        z_cl: &'a [f32],
        ny: usize,
        nx: usize,
        phys_kernel: &'a ToolKernel,
    ) -> BoxFuture<'a, Option<Vec<f32>>> {
        Box::pin(async move {
            if phys_kernel.di.is_empty() {
                return Some(z_cl.to_vec());
            }
            let neg_z: Vec<f32> = z_cl.iter().map(|&v| -v).collect();
            let neg_di: Vec<i32> = phys_kernel.di.iter().map(|&v| -v).collect();
            let neg_dj: Vec<i32> = phys_kernel.dj.iter().map(|&v| -v).collect();
            let mut out = self
                .compute_surface_contact_z(&neg_z, ny, nx, &neg_di, &neg_dj, &phys_kernel.dz)
                .await?;
            for v in &mut out {
                *v = -*v;
            }
            Some(out)
        })
    }

    #[allow(clippy::too_many_arguments)]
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
    ) -> BoxFuture<'a, bool>;
}

#[derive(Default, Clone, Copy, Debug)]
pub struct AsyncCpuAccelerator;

impl AsyncComputeAccelerator for AsyncCpuAccelerator {
    fn name(&self) -> &str {
        #[cfg(feature = "parallel")]
        {
            "cpu-rayon"
        }
        #[cfg(not(feature = "parallel"))]
        {
            "cpu-serial"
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
        let res = compute_surface_contact_z(heightfield, ny, nx, di, dj, dz);
        Box::pin(std::future::ready(Some(res)))
    }

    fn compute_tool_achievable_surface<'a>(
        &'a self,
        z_cl: &'a [f32],
        ny: usize,
        nx: usize,
        phys_kernel: &'a ToolKernel,
    ) -> BoxFuture<'a, Option<Vec<f32>>> {
        let res = compute_tool_achievable_surface(z_cl, ny, nx, phys_kernel);
        Box::pin(std::future::ready(Some(res)))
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
        stamp_toolpath_into_stock(stock_z, ny, nx, segments, x0, y0, dx, params);
        Box::pin(std::future::ready(true))
    }
}

/// Bridges a synchronous `ComputeAccelerator` into `AsyncComputeAccelerator` using
/// immediately-ready futures so sync and async toolpath planning share one implementation.
pub struct SyncAcceleratorAdapter<'a>(pub Option<&'a dyn ComputeAccelerator>);

impl AsyncComputeAccelerator for SyncAcceleratorAdapter<'_> {
    fn name(&self) -> &str {
        self.0.map_or("cpu-fallback", |a| a.name())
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
        let res = self
            .0
            .and_then(|a| a.contact_z(heightfield, ny, nx, di, dj, dz));
        Box::pin(std::future::ready(res))
    }

    fn compute_tool_achievable_surface<'a>(
        &'a self,
        z_cl: &'a [f32],
        ny: usize,
        nx: usize,
        phys_kernel: &'a ToolKernel,
    ) -> BoxFuture<'a, Option<Vec<f32>>> {
        let res = self
            .0
            .and_then(|a| a.achievable_surface(z_cl, ny, nx, phys_kernel));
        Box::pin(std::future::ready(res))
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
        let handled = self
            .0
            .is_some_and(|a| a.stamp_stock(stock_z, ny, nx, segments, x0, y0, dx, params));
        Box::pin(std::future::ready(handled))
    }
}

pub async fn compute_surface_contact_z_with_accel_async(
    heightfield: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    accel: Option<&dyn AsyncComputeAccelerator>,
) -> Vec<f32> {
    if let Some(a) = accel {
        if let Some(res) = a
            .compute_surface_contact_z(heightfield, ny, nx, di, dj, dz)
            .await
        {
            return res;
        }
    }
    compute_surface_contact_z(heightfield, ny, nx, di, dj, dz)
}

pub async fn compute_tool_achievable_surface_with_accel_async(
    z_cl: &[f32],
    ny: usize,
    nx: usize,
    phys_kernel: &ToolKernel,
    accel: Option<&dyn AsyncComputeAccelerator>,
) -> Vec<f32> {
    if let Some(a) = accel {
        if let Some(res) = a
            .compute_tool_achievable_surface(z_cl, ny, nx, phys_kernel)
            .await
        {
            return res;
        }
    }
    compute_tool_achievable_surface(z_cl, ny, nx, phys_kernel)
}

#[allow(clippy::too_many_arguments)]
pub async fn stamp_toolpath_into_stock_with_accel_async(
    stock_z: &mut [f32],
    ny: usize,
    nx: usize,
    segments: &[[f32; 6]],
    x0: f64,
    y0: f64,
    dx: f64,
    params: &ToolProfileParams,
    accel: Option<&dyn AsyncComputeAccelerator>,
) {
    if let Some(a) = accel {
        if a.stamp_toolpath_into_stock(stock_z, ny, nx, segments, x0, y0, dx, params)
            .await
        {
            return;
        }
    }
    stamp_toolpath_into_stock(stock_z, ny, nx, segments, x0, y0, dx, params);
}

#[cfg(test)]
mod adaptive_tests {
    use super::*;
    use crate::models::{ToolDefinition, ToolType};

    fn sample_ball_tool() -> ToolDefinition {
        ToolDefinition {
            id: "test_ball".to_string(),
            name: "Test Ball 1mm".to_string(),
            tool_number: 1,
            tool_type: ToolType::Ball,
            category: None,
            diameter: 1.0,
            tip_diameter: 0.0,
            included_angle_deg: 30.0,
            flute_length: 6.0,
            flutes: 2,
            default_rpm: 12000,
            default_feed_xy: 300.0,
            default_feed_z: 100.0,
            default_stepdown: 0.1,
            default_stepover: 0.1,
            spring_loaded: false,
            material_presets: Default::default(),
        }
    }

    #[test]
    fn test_adaptive_dilation_and_erosion_exact_match_and_skips_flat_tiles() {
        let ny = 192usize;
        let nx = 192usize;
        let mut h = vec![-0.8_f32; ny * nx];

        // Put a central circular bump only in the middle (leaving outer tiles completely flat)
        let cy = 96.0_f32;
        let cx = 96.0_f32;
        for i in 0..ny {
            for j in 0..nx {
                let dy = i as f32 - cy;
                let dx = j as f32 - cx;
                let r = dy.hypot(dx);
                if r < 24.0 {
                    h[i * nx + j] = -0.8 + 0.6 * (1.0 - r / 24.0);
                }
            }
        }

        let tool = sample_ball_tool();
        let kernel = build_tool_kernel(&tool, 0.05, 0.0, 1.0, false);
        assert!(kernel.di.len() >= 36, "kernel should exercise 8x8 block path");

        // Dilation
        let dense_dil =
            compute_surface_contact_z(&h, ny, nx, &kernel.di, &kernel.dj, &kernel.dz);
        let (adapt_dil, active_dil, total_dil) = compute_surface_contact_z_adaptive(
            &h, ny, nx, &kernel.di, &kernel.dj, &kernel.dz, false, 32,
        );
        assert_eq!(total_dil, 36);
        assert!(
            active_dil > 0 && active_dil < total_dil,
            "expected some active and some skipped flat tiles, got {active_dil}/{total_dil}"
        );
        let max_err_dil = dense_dil
            .iter()
            .zip(adapt_dil.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(max_err_dil, 0.0, "dilation max_abs_err must be 0.0");

        // Erosion
        let dense_ero = compute_tool_achievable_surface(&dense_dil, ny, nx, &kernel);
        let (adapt_ero, active_ero, total_ero) = compute_surface_contact_z_adaptive(
            &dense_dil, ny, nx, &kernel.di, &kernel.dj, &kernel.dz, true, 32,
        );
        assert_eq!(total_ero, 36);
        assert!(
            active_ero > 0 && active_ero < total_ero,
            "expected skipped flat tiles in erosion, got {active_ero}/{total_ero}"
        );
        let max_err_ero = dense_ero
            .iter()
            .zip(adapt_ero.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(max_err_ero, 0.0, "erosion max_abs_err must be 0.0");
    }
}
