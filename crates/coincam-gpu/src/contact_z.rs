use bytemuck::{Pod, Zeroable};

use crate::{ContactZPipelines, GpuContext, GpuError};

const SMALL_RADIUS_MAX: usize = 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct OffsetItem {
    pub di: i32,
    pub dj: i32,
    pub dz: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct KernelBlock {
    pub di0: i32,
    pub dj0: i32,
    pub start: u32,
    pub end: u32,
    pub dz_min: f32,
    pub full_flat: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SmallParams {
    ny: u32,
    nx: u32,
    n_k: u32,
    radius: u32,
    is_erosion: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PrepParams {
    ny: u32,
    nx: u32,
    pad_top: u32,
    pad_left: u32,
    hp_ny: u32,
    hp_nx: u32,
    wy: u32,
    wx: u32,
    max_r: u32,
    is_erosion: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LargeParams {
    ny: u32,
    nx: u32,
    hp_nx: u32,
    wx: u32,
    pad_top: u32,
    pad_left: u32,
    n_blocks: u32,
    is_erosion: u32,
}

pub(crate) fn create_pipelines(device: &wgpu::Device) -> ContactZPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coincam-contact-z-shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/contact_z.wgsl").into()),
    });

    let make = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &shader,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    };

    ContactZPipelines {
        small: make("contact_z_small"),
        build_h_pad: make("build_h_pad"),
        build_row8: make("build_row8"),
        build_w8: make("build_w8"),
        build_box_horiz: make("build_box_horiz"),
        build_box_vert: make("build_box_vert"),
        large: make("contact_z_large"),
    }
}

/// Pack `(di, dj, dz)` into `8×8` spatial blocks sorted by `dz_min`, with `full_flat` collapse.
/// Mirrors `_pack_kernel_blocks_8x8` in `coincam/kernels.py`.
/// When `negate_offsets` is true (for erosion), `di` and `dj` are negated into the packed offsets.
pub fn pack_kernel_blocks_8x8(
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    negate_offsets: bool,
) -> (Vec<OffsetItem>, Vec<KernelBlock>, i32, i32, i32, i32) {
    let n_k = di.len();
    let sign = if negate_offsets { -1 } else { 1 };

    let mut min_di = i32::MAX;
    let mut max_di = i32::MIN;
    let mut min_dj = i32::MAX;
    let mut max_dj = i32::MIN;
    for k in 0..n_k {
        let oi = di[k] * sign;
        let oj = dj[k] * sign;
        min_di = min_di.min(oi);
        max_di = max_di.max(oi);
        min_dj = min_dj.min(oj);
        max_dj = max_dj.max(oj);
    }

    let nb_i = (((max_di - min_di) >> 3) + 1) as usize;
    let nb_j = (((max_dj - min_dj) >> 3) + 1) as usize;
    let n_grid = nb_i * nb_j;

    let mut counts = vec![0usize; n_grid];
    let mut tile_ids = vec![0usize; n_k];
    for k in 0..n_k {
        let oi = di[k] * sign;
        let oj = dj[k] * sign;
        let bi = ((oi - min_di) >> 3) as usize;
        let bj = ((oj - min_dj) >> 3) as usize;
        let tid = bi * nb_j + bj;
        tile_ids[k] = tid;
        counts[tid] += 1;
    }

    let mut tile_to_block = vec![usize::MAX; n_grid];
    let mut raw_di0 = Vec::new();
    let mut raw_dj0 = Vec::new();
    let mut raw_cnt = Vec::new();
    for bi in 0..nb_i {
        for bj in 0..nb_j {
            let tid = bi * nb_j + bj;
            if counts[tid] > 0 {
                tile_to_block[tid] = raw_di0.len();
                raw_di0.push(min_di + ((bi as i32) << 3));
                raw_dj0.push(min_dj + ((bj as i32) << 3));
                raw_cnt.push(counts[tid]);
            }
        }
    }
    let n_blocks = raw_di0.len();

    let mut raw_starts = vec![0usize; n_blocks];
    let mut acc = 0usize;
    for b in 0..n_blocks {
        raw_starts[b] = acc;
        acc += raw_cnt[b];
    }

    let mut write_pos = raw_starts.clone();
    let mut tmp = vec![OffsetItem::zeroed(); n_k];
    for k in 0..n_k {
        let b = tile_to_block[tile_ids[k]];
        let p = write_pos[b];
        tmp[p] = OffsetItem {
            di: di[k] * sign,
            dj: dj[k] * sign,
            dz: dz[k],
            _pad: 0,
        };
        write_pos[b] += 1;
    }

    let mut raw_dz_min = vec![0.0f32; n_blocks];
    let mut raw_has_center = vec![false; n_blocks];
    let mut raw_full_flat = vec![0u32; n_blocks];

    for b in 0..n_blocks {
        let s = raw_starts[b];
        let e = s + raw_cnt[b];
        tmp[s..e].sort_by(|a, b| {
            a.dz.total_cmp(&b.dz).then_with(|| {
                let ac = a.di == 0 && a.dj == 0;
                let bc = b.di == 0 && b.dj == 0;
                bc.cmp(&ac)
            })
        });

        raw_dz_min[b] = tmp[s].dz;
        if tmp[s].di == 0 && tmp[s].dj == 0 {
            raw_has_center[b] = true;
        }

        if raw_cnt[b] == 64 && tmp[e - 1].dz == tmp[s].dz {
            let mut seen = [false; 64];
            let mut unique_cnt = 0usize;
            let di0_b = raw_di0[b];
            let dj0_b = raw_dj0[b];
            for item in &tmp[s..e] {
                let loc = ((item.di - di0_b) << 3) + (item.dj - dj0_b);
                if (0..64).contains(&loc) && !seen[loc as usize] {
                    seen[loc as usize] = true;
                    unique_cnt += 1;
                }
            }
            if unique_cnt == 64 {
                raw_full_flat[b] = 1;
            }
        }
    }

    let mut b_order: Vec<usize> = (0..n_blocks).collect();
    b_order.sort_by(|&a, &b| {
        raw_dz_min[a]
            .total_cmp(&raw_dz_min[b])
            .then_with(|| raw_has_center[b].cmp(&raw_has_center[a]))
    });

    let mut out_offsets = Vec::with_capacity(n_k);
    let mut out_blocks = Vec::with_capacity(n_blocks);
    let mut min_b_di0 = i32::MAX;
    let mut max_b_di0 = i32::MIN;
    let mut min_b_dj0 = i32::MAX;
    let mut max_b_dj0 = i32::MIN;

    for &sb in &b_order {
        let rs = raw_starts[sb];
        let cnt = raw_cnt[sb];
        let start = out_offsets.len() as u32;
        out_offsets.extend_from_slice(&tmp[rs..rs + cnt]);
        let end = out_offsets.len() as u32;
        min_b_di0 = min_b_di0.min(raw_di0[sb]);
        max_b_di0 = max_b_di0.max(raw_di0[sb]);
        min_b_dj0 = min_b_dj0.min(raw_dj0[sb]);
        max_b_dj0 = max_b_dj0.max(raw_dj0[sb]);
        out_blocks.push(KernelBlock {
            di0: raw_di0[sb],
            dj0: raw_dj0[sb],
            start,
            end,
            dz_min: raw_dz_min[sb],
            full_flat: raw_full_flat[sb],
            _pad0: 0,
            _pad1: 0,
        });
    }

    (
        out_offsets,
        out_blocks,
        min_b_di0,
        max_b_di0,
        min_b_dj0,
        max_b_dj0,
    )
}

pub(crate) async fn run_contact_z_async(
    ctx: &GpuContext,
    h: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    is_erosion: bool,
) -> Result<Vec<f32>, GpuError> {
    if h.len() != ny * nx {
        return Err(GpuError::InvalidInput(format!(
            "heightfield len {} != ny*nx ({}*{})",
            h.len(),
            ny,
            nx
        )));
    }
    if di.len() != dj.len() || di.len() != dz.len() {
        return Err(GpuError::InvalidInput(
            "di, dj, dz must have identical lengths".into(),
        ));
    }
    if ny == 0 || nx == 0 {
        return Ok(Vec::new());
    }
    if di.is_empty() {
        return if is_erosion {
            Ok(h.to_vec())
        } else {
            Ok(vec![-1e9f32; ny * nx])
        };
    }

    let max_r = di
        .iter()
        .chain(dj.iter())
        .map(|&v| v.unsigned_abs() as usize)
        .max()
        .unwrap_or(0);

    if let Some(tile_side) = ctx.choose_tile_side(ny, nx, max_r) {
        run_contact_z_tiled_async(ctx, h, ny, nx, di, dj, dz, max_r, is_erosion, tile_side).await
    } else {
        run_contact_z_single_async(ctx, h, ny, nx, di, dj, dz, max_r, is_erosion).await
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_contact_z_tiled_async(
    ctx: &GpuContext,
    h: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    max_r: usize,
    is_erosion: bool,
    tile_side: usize,
) -> Result<Vec<f32>, GpuError> {
    let mut out = vec![0.0f32; ny * nx];

    // Pre-upload kernel buffers once across all super-tiles
    let prepared = PreparedKernel::new(ctx, di, dj, dz, max_r, is_erosion);

    let mut y0 = 0usize;
    while y0 < ny {
        let y1 = (y0 + tile_side).min(ny);
        let core_h = y1 - y0;
        let sub_ny = core_h + 2 * max_r;

        let mut x0 = 0usize;
        while x0 < nx {
            let x1 = (x0 + tile_side).min(nx);
            let core_w = x1 - x0;
            let sub_nx = core_w + 2 * max_r;

            // Extract halo-padded subgrid with exact outer-grid edge clamping
            let mut sub_h = vec![0.0f32; sub_ny * sub_nx];
            for sy in 0..sub_ny {
                let gy = (y0 as isize + sy as isize - max_r as isize)
                    .clamp(0, ny as isize - 1) as usize;
                let src_row = gy * nx;
                let dst_row = sy * sub_nx;
                for sx in 0..sub_nx {
                    let gx = (x0 as isize + sx as isize - max_r as isize)
                        .clamp(0, nx as isize - 1) as usize;
                    sub_h[dst_row + sx] = h[src_row + gx];
                }
            }

            let sub_out =
                run_contact_z_prepared_async(ctx, &sub_h, sub_ny, sub_nx, &prepared).await?;

            // Copy valid core back into full output
            for cy in 0..core_h {
                let src_off = (cy + max_r) * sub_nx + max_r;
                let dst_off = (y0 + cy) * nx + x0;
                out[dst_off..dst_off + core_w]
                    .copy_from_slice(&sub_out[src_off..src_off + core_w]);
            }

            x0 = x1;
        }
        y0 = y1;
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
async fn run_contact_z_single_async(
    ctx: &GpuContext,
    h: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    max_r: usize,
    is_erosion: bool,
) -> Result<Vec<f32>, GpuError> {
    let prepared = PreparedKernel::new(ctx, di, dj, dz, max_r, is_erosion);
    run_contact_z_prepared_async(ctx, h, ny, nx, &prepared).await
}

enum PreparedKernel {
    Small {
        offsets_buf: wgpu::Buffer,
        n_k: u32,
        max_r: u32,
        is_erosion: u32,
    },
    Large {
        offsets_buf: wgpu::Buffer,
        blocks_buf: wgpu::Buffer,
        n_blocks: u32,
        max_r: u32,
        pad_top: u32,
        pad_bot: u32,
        pad_left: u32,
        pad_right: u32,
        is_erosion: u32,
    },
}

impl PreparedKernel {
    fn new(
        ctx: &GpuContext,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
        max_r: usize,
        is_erosion: bool,
    ) -> Self {
        let is_erosion_u32 = u32::from(is_erosion);
        if max_r <= SMALL_RADIUS_MAX {
            let items: Vec<OffsetItem> = (0..di.len())
                .map(|k| OffsetItem {
                    di: di[k],
                    dj: dj[k],
                    dz: dz[k],
                    _pad: 0,
                })
                .collect();
            let offsets_buf = ctx.create_storage_init(
                "contact-z-small-offsets",
                &items,
                wgpu::BufferUsages::STORAGE,
            );
            PreparedKernel::Small {
                offsets_buf,
                n_k: items.len() as u32,
                max_r: max_r as u32,
                is_erosion: is_erosion_u32,
            }
        } else {
            let (offsets, blocks, min_b_di0, max_b_di0, min_b_dj0, max_b_dj0) =
                pack_kernel_blocks_8x8(di, dj, dz, is_erosion);
            let pad_top = (max_r as i32).max((-min_b_di0).max(0)) as u32;
            let pad_bot = (max_r as i32 + 7).max((max_b_di0 + 7).max(7)) as u32;
            let pad_left = (max_r as i32).max((-min_b_dj0).max(0)) as u32;
            let pad_right = (max_r as i32 + 7).max((max_b_dj0 + 7).max(7)) as u32;

            let offsets_buf = ctx.create_storage_init(
                "contact-z-large-offsets",
                &offsets,
                wgpu::BufferUsages::STORAGE,
            );
            let blocks_buf = ctx.create_storage_init(
                "contact-z-large-blocks",
                &blocks,
                wgpu::BufferUsages::STORAGE,
            );
            PreparedKernel::Large {
                offsets_buf,
                blocks_buf,
                n_blocks: blocks.len() as u32,
                max_r: max_r as u32,
                pad_top,
                pad_bot,
                pad_left,
                pad_right,
                is_erosion: is_erosion_u32,
            }
        }
    }
}

async fn run_contact_z_prepared_async(
    ctx: &GpuContext,
    h: &[f32],
    ny: usize,
    nx: usize,
    prepared: &PreparedKernel,
) -> Result<Vec<f32>, GpuError> {
    let n_elem = ny * nx;
    let out_bytes = (n_elem * std::mem::size_of::<f32>()) as u64;

    let h_in_buf = ctx.create_storage_init("contact-z-h-in", h, wgpu::BufferUsages::STORAGE);
    let h_out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("contact-z-h-out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("contact-z-encoder"),
        });

    match prepared {
        PreparedKernel::Small {
            offsets_buf,
            n_k,
            max_r,
            is_erosion,
        } => {
            let params = SmallParams {
                ny: ny as u32,
                nx: nx as u32,
                n_k: *n_k,
                radius: *max_r,
                is_erosion: *is_erosion,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let params_buf = ctx.create_uniform_init("contact-z-small-params", &params);
            let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("contact-z-small-bg"),
                layout: &ctx.contact_z.small.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: h_in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: offsets_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: h_out_buf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("contact-z-small-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.contact_z.small);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((nx as u32).div_ceil(16), (ny as u32).div_ceil(16), 1);
        }

        PreparedKernel::Large {
            offsets_buf,
            blocks_buf,
            n_blocks,
            max_r,
            pad_top,
            pad_bot,
            pad_left,
            pad_right,
            is_erosion,
        } => {
            let hp_ny = ny as u32 + *pad_top + *pad_bot;
            let hp_nx = nx as u32 + *pad_left + *pad_right;
            let wy = hp_ny - 7;
            let wx = hp_nx - 7;

            let hp_bytes = (hp_ny as u64) * (hp_nx as u64) * 4;
            let w8_bytes = (wy as u64) * (wx as u64) * 4;
            let scratch_bytes = ((hp_ny as u64) * (wx as u64)).max((wy as u64) * (nx as u64)) * 4;

            let h_pad_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact-z-h-pad"),
                size: hp_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let scratch_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact-z-scratch"),
                size: scratch_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let w8_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact-z-w8"),
                size: w8_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let box_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("contact-z-box"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let prep_params = PrepParams {
                ny: ny as u32,
                nx: nx as u32,
                pad_top: *pad_top,
                pad_left: *pad_left,
                hp_ny,
                hp_nx,
                wy,
                wx,
                max_r: *max_r,
                is_erosion: *is_erosion,
                _pad0: 0,
                _pad1: 0,
            };
            let prep_params_buf = ctx.create_uniform_init("contact-z-prep-params", &prep_params);

            let make_prep_bg = |pipeline: &wgpu::ComputePipeline,
                                src: &wgpu::Buffer,
                                dst: &wgpu::Buffer| {
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("contact-z-prep-bg"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: prep_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: dst.as_entire_binding(),
                        },
                    ],
                })
            };

            let bg_pad = make_prep_bg(&ctx.contact_z.build_h_pad, &h_in_buf, &h_pad_buf);
            let bg_row8 = make_prep_bg(&ctx.contact_z.build_row8, &h_pad_buf, &scratch_buf);
            let bg_w8 = make_prep_bg(&ctx.contact_z.build_w8, &scratch_buf, &w8_buf);
            let bg_box_h = make_prep_bg(&ctx.contact_z.build_box_horiz, &w8_buf, &scratch_buf);
            let bg_box_v = make_prep_bg(&ctx.contact_z.build_box_vert, &scratch_buf, &box_buf);

            let large_params = LargeParams {
                ny: ny as u32,
                nx: nx as u32,
                hp_nx,
                wx,
                pad_top: *pad_top,
                pad_left: *pad_left,
                n_blocks: *n_blocks,
                is_erosion: *is_erosion,
            };
            let large_params_buf = ctx.create_uniform_init("contact-z-large-params", &large_params);
            let bg_large = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("contact-z-large-bg"),
                layout: &ctx.contact_z.large.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: large_params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: h_pad_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w8_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: box_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: offsets_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: blocks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: h_out_buf.as_entire_binding(),
                    },
                ],
            });

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("contact-z-large-pipeline"),
                    timestamp_writes: None,
                });

                pass.set_pipeline(&ctx.contact_z.build_h_pad);
                pass.set_bind_group(0, &bg_pad, &[]);
                pass.dispatch_workgroups(hp_nx.div_ceil(16), hp_ny.div_ceil(16), 1);

                pass.set_pipeline(&ctx.contact_z.build_row8);
                pass.set_bind_group(0, &bg_row8, &[]);
                pass.dispatch_workgroups(wx.div_ceil(16), hp_ny.div_ceil(16), 1);

                pass.set_pipeline(&ctx.contact_z.build_w8);
                pass.set_bind_group(0, &bg_w8, &[]);
                pass.dispatch_workgroups(wx.div_ceil(16), wy.div_ceil(16), 1);

                pass.set_pipeline(&ctx.contact_z.build_box_horiz);
                pass.set_bind_group(0, &bg_box_h, &[]);
                pass.dispatch_workgroups((nx as u32).div_ceil(16), wy.div_ceil(16), 1);

                pass.set_pipeline(&ctx.contact_z.build_box_vert);
                pass.set_bind_group(0, &bg_box_v, &[]);
                pass.dispatch_workgroups((nx as u32).div_ceil(16), (ny as u32).div_ceil(16), 1);

                pass.set_pipeline(&ctx.contact_z.large);
                pass.set_bind_group(0, &bg_large, &[]);
                pass.dispatch_workgroups((nx as u32).div_ceil(8), (ny as u32).div_ceil(8), 1);
            }
        }
    }

    ctx.queue.submit(Some(encoder.finish()));
    ctx.readback_f32_async(&h_out_buf, n_elem).await
}
