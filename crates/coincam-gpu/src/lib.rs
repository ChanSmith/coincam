mod contact_z;
pub mod func;
mod gaussian_blur;
mod stamp_stock;

use std::fmt;
use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;

pub use contact_z::{pack_kernel_blocks_8x8, KernelBlock, OffsetItem};
pub use stamp_stock::{
    TOOL_CODE_BALL, TOOL_CODE_FLAT, TOOL_CODE_TAPERED_BALL, TOOL_CODE_V_ENGRAVE,
};

#[derive(Debug, Clone)]
pub enum GpuError {
    NoAdapter,
    DeviceRequest(String),
    InvalidInput(String),
    BufferMap(String),
    Compile(Vec<coincam_core::funcexpr::FuncError>),
    Cancelled,
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::NoAdapter => write!(f, "no compatible GPU adapter found"),
            GpuError::DeviceRequest(msg) => write!(f, "failed to request GPU device: {msg}"),
            GpuError::InvalidInput(msg) => write!(f, "invalid GPU input: {msg}"),
            GpuError::BufferMap(msg) => write!(f, "failed to map GPU buffer: {msg}"),
            GpuError::Compile(errs) => write!(
                f,
                "func compile error at {}",
                coincam_core::funcexpr::format_errors(errs)
            ),
            GpuError::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for GpuError {}

#[derive(Debug, Clone)]
pub struct AdapterInfoSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub max_storage_buffer_binding_size: u32,
    pub max_buffer_size: u64,
}

pub(crate) struct ContactZPipelines {
    pub small: wgpu::ComputePipeline,
    pub build_h_pad: wgpu::ComputePipeline,
    pub build_row8: wgpu::ComputePipeline,
    pub build_w8: wgpu::ComputePipeline,
    pub build_box_horiz: wgpu::ComputePipeline,
    pub build_box_vert: wgpu::ComputePipeline,
    pub large: wgpu::ComputePipeline,
}

pub(crate) struct StampStockPipelines {
    pub stamp_tiled: wgpu::ComputePipeline,
}

pub(crate) struct GaussianBlurPipelines {
    pub horiz: wgpu::ComputePipeline,
    pub vert: wgpu::ComputePipeline,
}

pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: AdapterInfoSummary,
    pub(crate) contact_z: ContactZPipelines,
    pub(crate) stamp_stock: StampStockPipelines,
    pub(crate) gaussian_blur: GaussianBlurPipelines,
    pub(crate) func_cache: Mutex<Vec<(u64, Arc<func::FuncPipeline>)>>,
    max_tile_side_override: Option<usize>,
}

impl GpuContext {
    /// Initialize GPU context asynchronously (works on both native Vulkan/DX12 and WASM WebGPU).
    pub async fn new_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("coincam-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter_limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| GpuError::DeviceRequest(e.to_string()))?;

        let device_limits = device.limits();
        let adapter_info = AdapterInfoSummary {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            max_storage_buffer_binding_size: device_limits.max_storage_buffer_binding_size,
            max_buffer_size: device_limits.max_buffer_size,
        };

        let contact_z = contact_z::create_pipelines(&device);
        let stamp_stock = stamp_stock::create_pipelines(&device);
        let gaussian_blur = gaussian_blur::create_pipelines(&device);

        Ok(Self {
            device,
            queue,
            adapter_info,
            contact_z,
            stamp_stock,
            gaussian_blur,
            func_cache: Mutex::new(Vec::new()),
            max_tile_side_override: None,
        })
    }

    /// Synchronous native constructor using `pollster::block_on`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_native() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    pub fn adapter_info(&self) -> &AdapterInfoSummary {
        &self.adapter_info
    }

    /// Force halo-padded super-tile streaming with a custom tile side (useful for testing).
    pub fn set_max_tile_side_override(&mut self, tile_side: Option<usize>) {
        self.max_tile_side_override = tile_side;
    }

    /// Decide whether a `(ny, nx)` grid with `halo` pixels per side needs super-tile streaming.
    /// Returns `Some(tile_side)` when tiling is required, or `None` for single-pass execution.
    pub(crate) fn choose_tile_side(&self, ny: usize, nx: usize, halo: usize) -> Option<usize> {
        if let Some(ts) = self.max_tile_side_override {
            let ts = ts.max(16);
            if ny > ts || nx > ts {
                return Some(ts);
            }
        }

        let max_binding = self.adapter_info.max_storage_buffer_binding_size as u64;
        let max_buf = self.adapter_info.max_buffer_size;
        let effective_limit = max_binding.min(max_buf);

        // Account for padded heightfield / w8 buffer size: (ny + 2*halo + 8) * (nx + 2*halo + 8) * 4
        let padded_bytes = ((ny + 2 * halo + 8) as u64)
            .saturating_mul((nx + 2 * halo + 8) as u64)
            .saturating_mul(4);

        if padded_bytes <= effective_limit {
            return None;
        }

        // Default super-tile side = 2048, shrinking if needed so (tile + 2*halo + 8)^2 * 4 <= limit
        let mut tile_side: usize = 2048;
        while tile_side > 128 {
            let tile_bytes = ((tile_side + 2 * halo + 8) as u64)
                .saturating_mul((tile_side + 2 * halo + 8) as u64)
                .saturating_mul(4);
            if tile_bytes <= effective_limit {
                break;
            }
            tile_side /= 2;
        }
        Some(tile_side)
    }

    pub(crate) fn create_storage_init<T: bytemuck::Pod>(
        &self,
        label: &str,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage,
            })
    }

    pub(crate) fn create_uniform_init<T: bytemuck::Pod>(
        &self,
        label: &str,
        data: &T,
    ) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(data),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    pub(crate) async fn readback_f32_async(
        &self,
        src_buf: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let byte_size = (count * std::mem::size_of::<f32>()) as u64;
        if byte_size == 0 {
            return Ok(Vec::new());
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("coincam-readback-staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("coincam-readback-copy"),
            });
        encoder.copy_buffer_to_buffer(src_buf, 0, &staging, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|e| GpuError::BufferMap(e.to_string()))?
                .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        }

        #[cfg(target_arch = "wasm32")]
        {
            let (tx, rx) = futures_channel::oneshot::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Poll);
            rx.await
                .map_err(|e| GpuError::BufferMap(e.to_string()))?
                .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        }

        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    // =========================================================================
    // Public Compute APIs
    // =========================================================================

    /// Grayscale morphological dilation:
    /// `out[i, j] = max_k ( h[clamp(i + di[k]), clamp(j + dj[k])] - dz[k] )`
    pub async fn compute_surface_contact_z_async(
        &self,
        h: &[f32],
        ny: usize,
        nx: usize,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        contact_z::run_contact_z_async(self, h, ny, nx, di, dj, dz, false).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_surface_contact_z(
        &self,
        h: &[f32],
        ny: usize,
        nx: usize,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        pollster::block_on(self.compute_surface_contact_z_async(h, ny, nx, di, dj, dz))
    }

    /// Grayscale morphological erosion (exact dual of `compute_surface_contact_z`):
    /// `out[i, j] = min_k ( z_cl[clamp(i - di[k]), clamp(j - dj[k])] + dz[k] )`
    pub async fn compute_tool_achievable_surface_async(
        &self,
        z_cl: &[f32],
        ny: usize,
        nx: usize,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        contact_z::run_contact_z_async(self, z_cl, ny, nx, di, dj, dz, true).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_tool_achievable_surface(
        &self,
        z_cl: &[f32],
        ny: usize,
        nx: usize,
        di: &[i32],
        dj: &[i32],
        dz: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        pollster::block_on(self.compute_tool_achievable_surface_async(z_cl, ny, nx, di, dj, dz))
    }

    /// Zero-atomic 64x64 tiled spatial-binned continuous toolpath stamper.
    #[allow(clippy::too_many_arguments)]
    pub async fn stamp_toolpath_into_stock_async(
        &self,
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
    ) -> Result<(), GpuError> {
        stamp_stock::run_stamp_stock_async(
            self,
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
            0.0,
        )
        .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn stamp_toolpath_into_stock(
        &self,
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
    ) -> Result<(), GpuError> {
        pollster::block_on(self.stamp_toolpath_into_stock_async(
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
        ))
    }

    /// Separable 2-pass 1D Gaussian blur (`mode='reflect'`, `truncate=4.0`).
    pub async fn gaussian_blur_2d_async(
        &self,
        h: &[f32],
        ny: usize,
        nx: usize,
        sigma: f32,
    ) -> Result<Vec<f32>, GpuError> {
        gaussian_blur::run_gaussian_blur_async(self, h, ny, nx, sigma).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn gaussian_blur_2d(
        &self,
        h: &[f32],
        ny: usize,
        nx: usize,
        sigma: f32,
    ) -> Result<Vec<f32>, GpuError> {
        pollster::block_on(self.gaussian_blur_2d_async(h, ny, nx, sigma))
    }
}
