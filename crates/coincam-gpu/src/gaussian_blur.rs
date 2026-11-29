use bytemuck::{Pod, Zeroable};

use crate::{GaussianBlurPipelines, GpuContext, GpuError};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BlurParams {
    ny: u32,
    nx: u32,
    radius: u32,
    _pad0: u32,
}

pub(crate) fn create_pipelines(device: &wgpu::Device) -> GaussianBlurPipelines {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("coincam-gaussian-blur-shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gaussian_blur.wgsl").into()),
    });

    let horiz = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_horiz"),
        layout: None,
        module: &shader,
        entry_point: Some("gaussian_horiz"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let vert = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gaussian_vert"),
        layout: None,
        module: &shader,
        entry_point: Some("gaussian_vert"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    GaussianBlurPipelines { horiz, vert }
}

#[inline]
fn reflect_index(idx: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let n_i = n as isize;
    let period = 2 * n_i;
    let mut m = idx % period;
    if m < 0 {
        m += period;
    }
    if m >= n_i {
        m = period - 1 - m;
    }
    m as usize
}

/// Build symmetric half-kernel Gaussian weights `w[0..=radius]` matching `scipy.ndimage.gaussian_filter` (`truncate = 4.0`).
fn build_gaussian_half_weights(sigma: f32) -> (usize, Vec<f32>) {
    let radius = (4.0 * sigma as f64 + 0.5) as usize;
    if radius == 0 {
        return (0, vec![1.0]);
    }
    let s2 = (sigma as f64) * (sigma as f64);
    let mut w64 = vec![0.0f64; radius + 1];
    w64[0] = 1.0;
    let mut sum = 1.0;
    for k in 1..=radius {
        let v = (-0.5 * (k * k) as f64 / s2).exp();
        w64[k] = v;
        sum += 2.0 * v;
    }
    let inv_sum = 1.0 / sum;
    let w32: Vec<f32> = w64.into_iter().map(|v| (v * inv_sum) as f32).collect();
    (radius, w32)
}

pub(crate) async fn run_gaussian_blur_async(
    ctx: &GpuContext,
    h: &[f32],
    ny: usize,
    nx: usize,
    sigma: f32,
) -> Result<Vec<f32>, GpuError> {
    if h.len() != ny * nx {
        return Err(GpuError::InvalidInput(format!(
            "heightfield len {} != ny*nx ({}*{})",
            h.len(),
            ny,
            nx
        )));
    }
    if ny == 0 || nx == 0 {
        return Ok(Vec::new());
    }
    if sigma <= 0.0 || !sigma.is_finite() {
        return Ok(h.to_vec());
    }

    let (radius, weights) = build_gaussian_half_weights(sigma);
    if radius == 0 {
        return Ok(h.to_vec());
    }

    let weights_buf = ctx.create_storage_init(
        "gaussian-weights",
        &weights,
        wgpu::BufferUsages::STORAGE,
    );

    if let Some(tile_side) = ctx.choose_tile_side(ny, nx, radius) {
        let mut out = vec![0.0f32; ny * nx];
        let mut y0 = 0usize;
        while y0 < ny {
            let y1 = (y0 + tile_side).min(ny);
            let core_h = y1 - y0;
            let sub_ny = core_h + 2 * radius;

            let mut x0 = 0usize;
            while x0 < nx {
                let x1 = (x0 + tile_side).min(nx);
                let core_w = x1 - x0;
                let sub_nx = core_w + 2 * radius;

                let mut sub_h = vec![0.0f32; sub_ny * sub_nx];
                for sy in 0..sub_ny {
                    let gy = reflect_index(y0 as isize + sy as isize - radius as isize, ny);
                    let src_row = gy * nx;
                    let dst_row = sy * sub_nx;
                    for sx in 0..sub_nx {
                        let gx = reflect_index(x0 as isize + sx as isize - radius as isize, nx);
                        sub_h[dst_row + sx] = h[src_row + gx];
                    }
                }

                let sub_out =
                    run_gaussian_blur_single_async(ctx, &sub_h, sub_ny, sub_nx, radius, &weights_buf)
                        .await?;

                for cy in 0..core_h {
                    let src_off = (cy + radius) * sub_nx + radius;
                    let dst_off = (y0 + cy) * nx + x0;
                    out[dst_off..dst_off + core_w]
                        .copy_from_slice(&sub_out[src_off..src_off + core_w]);
                }

                x0 = x1;
            }
            y0 = y1;
        }
        Ok(out)
    } else {
        run_gaussian_blur_single_async(ctx, h, ny, nx, radius, &weights_buf).await
    }
}

async fn run_gaussian_blur_single_async(
    ctx: &GpuContext,
    h: &[f32],
    ny: usize,
    nx: usize,
    radius: usize,
    weights_buf: &wgpu::Buffer,
) -> Result<Vec<f32>, GpuError> {
    let n_elem = ny * nx;
    let buf_bytes = (n_elem * std::mem::size_of::<f32>()) as u64;

    let params = BlurParams {
        ny: ny as u32,
        nx: nx as u32,
        radius: radius as u32,
        _pad0: 0,
    };
    let params_buf = ctx.create_uniform_init("gaussian-params", &params);
    let in_buf = ctx.create_storage_init("gaussian-in", h, wgpu::BufferUsages::STORAGE);
    let tmp_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gaussian-tmp"),
        size: buf_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gaussian-out"),
        size: buf_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bg_h = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian-horiz-bg"),
        layout: &ctx.gaussian_blur.horiz.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: in_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tmp_buf.as_entire_binding(),
            },
        ],
    });

    let bg_v = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gaussian-vert-bg"),
        layout: &ctx.gaussian_blur.vert.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tmp_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian-encoder"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gaussian-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.gaussian_blur.horiz);
        pass.set_bind_group(0, &bg_h, &[]);
        pass.dispatch_workgroups((nx as u32).div_ceil(256), ny as u32, 1);

        pass.set_pipeline(&ctx.gaussian_blur.vert);
        pass.set_bind_group(0, &bg_v, &[]);
        pass.dispatch_workgroups((nx as u32).div_ceil(16), (ny as u32).div_ceil(16), 1);
    }
    ctx.queue.submit(Some(encoder.finish()));

    ctx.readback_f32_async(&out_buf, n_elem).await
}
