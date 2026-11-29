use bytemuck::{Pod, Zeroable};

use crate::{GpuContext, GpuError, StampStockPipelines};

pub const TOOL_CODE_FLAT: i32 = 0;
pub const TOOL_CODE_BALL: i32 = 1;
pub const TOOL_CODE_V_ENGRAVE: i32 = 2;
pub const TOOL_CODE_TAPERED_BALL: i32 = 3;

const TILE_DIM: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct StampParams {
    ny: u32,
    nx: u32,
    tiles_x: u32,
    tool_code: u32,
    x0: f32,
    y0: f32,
    dx: f32,
    r_shank: f32,
    r_tip: f32,
    half_ang_rad: f32,
    tan_half_ang: f32,
    inv_tan_half_ang: f32,
    r_trans: f32,
    z_trans: f32,
    radial_allowance: f32,
    _pad0: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuSegment {
    xs: f32,
    ys: f32,
    zs: f32,
    dx_s: f32,
    dy_s: f32,
    dz_s: f32,
    len_sq: f32,
    r_cut_sq: f32,
}

pub(crate) fn create_pipelines(device: &wgpu::Device) -> StampStockPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coincam-stamp-stock-shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/stamp_stock.wgsl").into()),
    });

    let stamp_tiled = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("stamp_stock_tiled"),
        layout: None,
        module: &shader,
        entry_point: Some("stamp_stock_tiled"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    StampStockPipelines { stamp_tiled }
}

#[inline]
fn active_cut_radius(
    h_max: f64,
    tool_code: i32,
    r_shank: f64,
    r_tip: f64,
    half_ang_rad: f64,
    radial_allowance: f64,
) -> f64 {
    if h_max <= 0.0 {
        return -1.0;
    }
    let r_core = match tool_code {
        TOOL_CODE_FLAT => r_shank,
        TOOL_CODE_BALL => {
            let rad = r_shank.max(1e-5);
            if h_max >= rad {
                rad
            } else {
                (2.0 * rad * h_max - h_max * h_max).max(0.0).sqrt()
            }
        }
        TOOL_CODE_V_ENGRAVE => (r_tip + h_max * half_ang_rad.tan()).min(r_shank),
        TOOL_CODE_TAPERED_BALL => {
            let r_ball = r_tip;
            let r_trans = r_ball * half_ang_rad.cos();
            let z_trans = r_ball * (1.0 - half_ang_rad.sin());
            if h_max <= z_trans {
                (2.0 * r_ball * h_max - h_max * h_max).max(0.0).sqrt()
            } else {
                (r_trans + (h_max - z_trans) * half_ang_rad.tan()).min(r_shank)
            }
        }
        _ => r_shank,
    };

    let r_lim = r_shank + radial_allowance;
    let r_out = (r_core + radial_allowance).min(r_lim);
    r_out + 1e-5
}

#[inline]
fn point_to_aabb_dist_sq(px: f64, py: f64, ax0: f64, ay0: f64, ax1: f64, ay1: f64) -> f64 {
    let dx = if px < ax0 {
        ax0 - px
    } else if px > ax1 {
        px - ax1
    } else {
        0.0
    };
    let dy = if py < ay0 {
        ay0 - py
    } else if py > ay1 {
        py - ay1
    } else {
        0.0
    };
    dx * dx + dy * dy
}

#[inline]
fn point_to_seg_dist_sq(
    px: f64,
    py: f64,
    xs: f64,
    ys: f64,
    dx_s: f64,
    dy_s: f64,
    len_sq: f64,
) -> f64 {
    let vx = px - xs;
    let vy = py - ys;
    if len_sq <= 1e-12 {
        return vx * vx + vy * vy;
    }
    let t = ((vx * dx_s + vy * dy_s) / len_sq).clamp(0.0, 1.0);
    let rx = vx - t * dx_s;
    let ry = vy - t * dy_s;
    rx * rx + ry * ry
}

/// Exact squared distance between 2D segment `(xs, ys) -> (xe, ye)` and AABB `[ax0, ax1] x [ay0, ay1]`.
#[inline]
fn segment_aabb_dist_sq(
    xs: f64,
    ys: f64,
    xe: f64,
    ye: f64,
    dx_s: f64,
    dy_s: f64,
    len_sq: f64,
    ax0: f64,
    ay0: f64,
    ax1: f64,
    ay1: f64,
) -> f64 {
    // 1. Slab intersection test
    let mut tmin = 0.0f64;
    let mut tmax = 1.0f64;
    let mut intersects = true;

    if dx_s.abs() <= 1e-12 {
        if xs < ax0 || xs > ax1 {
            intersects = false;
        }
    } else {
        let inv = 1.0 / dx_s;
        let mut t1 = (ax0 - xs) * inv;
        let mut t2 = (ax1 - xs) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        tmin = tmin.max(t1);
        tmax = tmax.min(t2);
        if tmin > tmax {
            intersects = false;
        }
    }

    if intersects {
        if dy_s.abs() <= 1e-12 {
            if ys < ay0 || ys > ay1 {
                intersects = false;
            }
        } else {
            let inv = 1.0 / dy_s;
            let mut t1 = (ay0 - ys) * inv;
            let mut t2 = (ay1 - ys) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                intersects = false;
            }
        }
    }

    if intersects {
        return 0.0;
    }

    // 2. Non-intersecting: min over 2 endpoints -> AABB and 4 corners -> segment
    let mut best = point_to_aabb_dist_sq(xs, ys, ax0, ay0, ax1, ay1);
    best = best.min(point_to_aabb_dist_sq(xe, ye, ax0, ay0, ax1, ay1));
    best = best.min(point_to_seg_dist_sq(ax0, ay0, xs, ys, dx_s, dy_s, len_sq));
    best = best.min(point_to_seg_dist_sq(ax1, ay0, xs, ys, dx_s, dy_s, len_sq));
    best = best.min(point_to_seg_dist_sq(ax0, ay1, xs, ys, dx_s, dy_s, len_sq));
    best = best.min(point_to_seg_dist_sq(ax1, ay1, xs, ys, dx_s, dy_s, len_sq));
    best
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_stamp_stock_async(
    ctx: &GpuContext,
    stock_z: &mut [f32],
    ny: usize,
    nx: usize,
    segs: &[[f32; 6]],
    x0: f32,
    y0: f32,
    dx: f32,
    tool_code: i32,
    r_shank: f32,
    r_tip: f32,
    half_ang_rad: f32,
    radial_allowance: f32,
) -> Result<(), GpuError> {
    if stock_z.len() != ny * nx {
        return Err(GpuError::InvalidInput(format!(
            "stock_z len {} != ny*nx ({}*{})",
            stock_z.len(),
            ny,
            nx
        )));
    }
    if ny == 0 || nx == 0 || segs.is_empty() {
        return Ok(());
    }
    if dx <= 0.0 {
        return Err(GpuError::InvalidInput("dx must be positive".into()));
    }

    if let Some(tile_side) = ctx.choose_tile_side(ny, nx, 0) {
        let mut sy0 = 0usize;
        while sy0 < ny {
            let sy1 = (sy0 + tile_side).min(ny);
            let sub_ny = sy1 - sy0;

            let mut sx0 = 0usize;
            while sx0 < nx {
                let sx1 = (sx0 + tile_side).min(nx);
                let sub_nx = sx1 - sx0;

                let mut sub_stock = vec![0.0f32; sub_ny * sub_nx];
                for cy in 0..sub_ny {
                    let src_off = (sy0 + cy) * nx + sx0;
                    let dst_off = cy * sub_nx;
                    sub_stock[dst_off..dst_off + sub_nx]
                        .copy_from_slice(&stock_z[src_off..src_off + sub_nx]);
                }

                let sub_x0 = x0 + (sx0 as f32) * dx;
                let sub_y0 = y0 + (sy0 as f32) * dx;
                run_stamp_stock_single_async(
                    ctx,
                    &mut sub_stock,
                    sub_ny,
                    sub_nx,
                    segs,
                    sub_x0,
                    sub_y0,
                    dx,
                    tool_code,
                    r_shank,
                    r_tip,
                    half_ang_rad,
                    radial_allowance,
                )
                .await?;

                for cy in 0..sub_ny {
                    let src_off = cy * sub_nx;
                    let dst_off = (sy0 + cy) * nx + sx0;
                    stock_z[dst_off..dst_off + sub_nx]
                        .copy_from_slice(&sub_stock[src_off..src_off + sub_nx]);
                }

                sx0 = sx1;
            }
            sy0 = sy1;
        }
        Ok(())
    } else {
        run_stamp_stock_single_async(
            ctx,
            stock_z,
            ny,
            nx,
            segs,
            x0,
            y0,
            dx,
            tool_code,
            r_shank,
            r_tip,
            half_ang_rad,
            radial_allowance,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_stamp_stock_single_async(
    ctx: &GpuContext,
    stock_z: &mut [f32],
    ny: usize,
    nx: usize,
    segs: &[[f32; 6]],
    x0: f32,
    y0: f32,
    dx: f32,
    tool_code: i32,
    r_shank: f32,
    r_tip: f32,
    half_ang_rad: f32,
    radial_allowance: f32,
) -> Result<(), GpuError> {
    let tiles_y = ny.div_ceil(TILE_DIM);
    let tiles_x = nx.div_ceil(TILE_DIM);
    let n_tiles = tiles_y * tiles_x;

    // 1. Compute 64x64 coarse tile_max on CPU (cache-sequential, avoids extra GPU roundtrip)
    let mut tile_max = vec![f32::NEG_INFINITY; n_tiles];
    let mut global_max = f32::NEG_INFINITY;
    for ti in 0..tiles_y {
        let i0 = ti * TILE_DIM;
        let i1 = (i0 + TILE_DIM).min(ny);
        for tj in 0..tiles_x {
            let j0 = tj * TILE_DIM;
            let j1 = (j0 + TILE_DIM).min(nx);
            let mut m = f32::NEG_INFINITY;
            for i in i0..i1 {
                let row = &stock_z[i * nx + j0..i * nx + j1];
                for &v in row {
                    if v > m {
                        m = v;
                    }
                }
            }
            tile_max[ti * tiles_x + tj] = m;
            if m > global_max {
                global_max = m;
            }
        }
    }

    // 2. Cull segments and bin into 64x64 tiles via exact capsule-vs-tile-AABB overlap
    let x0_f64 = x0 as f64;
    let y0_f64 = y0 as f64;
    let dx_f64 = dx as f64;
    let inv_dx = 1.0 / dx_f64;
    let r_shank_f64 = r_shank as f64;
    let r_tip_f64 = r_tip as f64;
    let half_ang_f64 = half_ang_rad as f64;
    let rad_allow_f64 = radial_allowance as f64;
    let global_max_f64 = global_max as f64;

    let mut gpu_segs: Vec<GpuSegment> = Vec::new();
    let mut per_tile_ids: Vec<Vec<u32>> = vec![Vec::new(); n_tiles];

    for seg in segs {
        let xs = seg[0] as f64;
        let ys = seg[1] as f64;
        let zs = seg[2] as f64;
        let xe = seg[3] as f64;
        let ye = seg[4] as f64;
        let ze = seg[5] as f64;

        let z_min_s = zs.min(ze);
        if z_min_s >= global_max_f64 {
            continue;
        }

        let r_glob = active_cut_radius(
            global_max_f64 - z_min_s,
            tool_code,
            r_shank_f64,
            r_tip_f64,
            half_ang_f64,
            rad_allow_f64,
        );
        if r_glob < 0.0 {
            continue;
        }

        let min_x = xs.min(xe);
        let max_x = xs.max(xe);
        let min_y = ys.min(ye);
        let max_y = ys.max(ye);

        let gi0 = (((min_y - r_glob) - y0_f64) * inv_dx).floor() as isize;
        let gi1 = (((max_y + r_glob) - y0_f64) * inv_dx).ceil() as isize;
        let gj0 = (((min_x - r_glob) - x0_f64) * inv_dx).floor() as isize;
        let gj1 = (((max_x + r_glob) - x0_f64) * inv_dx).ceil() as isize;

        if gi1 < 0 || gi0 >= ny as isize || gj1 < 0 || gj0 >= nx as isize {
            continue;
        }

        let ti0 = (gi0.max(0) as usize) / TILE_DIM;
        let ti1 = ((gi1.min(ny as isize - 1) as usize) / TILE_DIM).min(tiles_y - 1);
        let tj0 = (gj0.max(0) as usize) / TILE_DIM;
        let tj1 = ((gj1.min(nx as isize - 1) as usize) / TILE_DIM).min(tiles_x - 1);

        let mut loc_max = f64::NEG_INFINITY;
        for ti in ti0..=ti1 {
            for tj in tj0..=tj1 {
                let v = tile_max[ti * tiles_x + tj] as f64;
                if v > loc_max {
                    loc_max = v;
                }
            }
        }
        if z_min_s >= loc_max {
            continue;
        }

        let r_cut = active_cut_radius(
            loc_max - z_min_s,
            tool_code,
            r_shank_f64,
            r_tip_f64,
            half_ang_f64,
            rad_allow_f64,
        );
        if r_cut < 0.0 {
            continue;
        }

        let r_cut_sq_pad = (r_cut + 1e-4) * (r_cut + 1e-4);
        let i0 = (((min_y - r_cut) - y0_f64) * inv_dx - 1e-6).ceil() as isize;
        let i1 = (((max_y + r_cut) - y0_f64) * inv_dx + 1e-6).floor() as isize;
        let j0 = (((min_x - r_cut) - x0_f64) * inv_dx - 1e-6).ceil() as isize;
        let j1 = (((max_x + r_cut) - x0_f64) * inv_dx + 1e-6).floor() as isize;
        if i1 < 0 || i0 >= ny as isize || j1 < 0 || j0 >= nx as isize {
            continue;
        }

        let ti0 = (i0.max(0) as usize) / TILE_DIM;
        let ti1 = ((i1.min(ny as isize - 1) as usize) / TILE_DIM).min(tiles_y - 1);
        let tj0 = (j0.max(0) as usize) / TILE_DIM;
        let tj1 = ((j1.min(nx as isize - 1) as usize) / TILE_DIM).min(tiles_x - 1);

        let dx_s = xe - xs;
        let dy_s = ye - ys;
        let dz_s = ze - zs;
        let len_sq = dx_s * dx_s + dy_s * dy_s;

        let seg_id = gpu_segs.len() as u32;
        let mut added_any = false;

        for ti in ti0..=ti1 {
            let py0 = ti * TILE_DIM;
            let py1 = ((ti + 1) * TILE_DIM - 1).min(ny - 1);
            let ay0 = y0_f64 + (py0 as f64) * dx_f64;
            let ay1 = y0_f64 + (py1 as f64) * dx_f64;

            for tj in tj0..=tj1 {
                let tid = ti * tiles_x + tj;
                if z_min_s >= tile_max[tid] as f64 {
                    continue;
                }
                let px0 = tj * TILE_DIM;
                let px1 = ((tj + 1) * TILE_DIM - 1).min(nx - 1);
                let ax0 = x0_f64 + (px0 as f64) * dx_f64;
                let ax1 = x0_f64 + (px1 as f64) * dx_f64;

                let d2 = segment_aabb_dist_sq(xs, ys, xe, ye, dx_s, dy_s, len_sq, ax0, ay0, ax1, ay1);
                if d2 <= r_cut_sq_pad {
                    per_tile_ids[tid].push(seg_id);
                    added_any = true;
                }
            }
        }

        if added_any {
            gpu_segs.push(GpuSegment {
                xs: seg[0],
                ys: seg[1],
                zs: seg[2],
                dx_s: dx_s as f32,
                dy_s: dy_s as f32,
                dz_s: dz_s as f32,
                len_sq: len_sq as f32,
                r_cut_sq: (r_cut * r_cut) as f32,
            });
        }
    }

    if gpu_segs.is_empty() {
        return Ok(());
    }

    // 3. Pack CSR arrays for non-empty tiles only
    let mut active_tiles: Vec<u32> = Vec::new();
    let mut tile_starts: Vec<u32> = Vec::new();
    let mut tile_counts: Vec<u32> = Vec::new();
    let mut tile_seg_ids: Vec<u32> = Vec::new();

    for (tid, list) in per_tile_ids.into_iter().enumerate() {
        if !list.is_empty() {
            active_tiles.push(tid as u32);
            tile_starts.push(tile_seg_ids.len() as u32);
            tile_counts.push(list.len() as u32);
            tile_seg_ids.extend_from_slice(&list);
        }
    }

    if active_tiles.is_empty() {
        return Ok(());
    }

    // 4. Upload buffers and dispatch zero-atomic tiled stamper
    let tan_half = half_ang_f64.tan();
    let inv_tan_half = if tan_half.abs() > 1e-9 {
        1.0 / tan_half
    } else {
        0.0
    };
    let r_trans = r_tip_f64 * half_ang_f64.cos();
    let z_trans = r_tip_f64 * (1.0 - half_ang_f64.sin());

    let params = StampParams {
        ny: ny as u32,
        nx: nx as u32,
        tiles_x: tiles_x as u32,
        tool_code: tool_code as u32,
        x0,
        y0,
        dx,
        r_shank,
        r_tip,
        half_ang_rad,
        tan_half_ang: tan_half as f32,
        inv_tan_half_ang: inv_tan_half as f32,
        r_trans: r_trans as f32,
        z_trans: z_trans as f32,
        radial_allowance,
        _pad0: 0.0,
    };

    let params_buf = ctx.create_uniform_init("stamp-params", &params);
    let segs_buf = ctx.create_storage_init("stamp-segs", &gpu_segs, wgpu::BufferUsages::STORAGE);
    let active_tiles_buf = ctx.create_storage_init(
        "stamp-active-tiles",
        &active_tiles,
        wgpu::BufferUsages::STORAGE,
    );
    let tile_starts_buf = ctx.create_storage_init(
        "stamp-tile-starts",
        &tile_starts,
        wgpu::BufferUsages::STORAGE,
    );
    let tile_counts_buf = ctx.create_storage_init(
        "stamp-tile-counts",
        &tile_counts,
        wgpu::BufferUsages::STORAGE,
    );
    let tile_seg_ids_buf = ctx.create_storage_init(
        "stamp-tile-seg-ids",
        &tile_seg_ids,
        wgpu::BufferUsages::STORAGE,
    );
    let stock_buf = ctx.create_storage_init(
        "stamp-stock-z",
        stock_z,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );

    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("stamp-stock-bg"),
        layout: &ctx.stamp_stock.stamp_tiled.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: segs_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: active_tiles_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tile_starts_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: tile_counts_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tile_seg_ids_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: stock_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("stamp-stock-encoder"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("stamp-stock-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.stamp_stock.stamp_tiled);
        pass.set_bind_group(0, &bg, &[]);
        // Each 64x64 tile has 8x8 workgroups of 8x8 threads
        pass.dispatch_workgroups(active_tiles.len() as u32, 8, 8);
    }
    ctx.queue.submit(Some(encoder.finish()));

    let updated = ctx.readback_f32_async(&stock_buf, ny * nx).await?;
    stock_z.copy_from_slice(&updated);
    Ok(())
}
