//! Shader-mode function heightmaps: naga-based compile/check (with user line/col
//! mapping), WGSL <-> GLSL conversion, and TDR-safe chunked GPU grid evaluation.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use coincam_core::funcexpr::prelude::{assemble_glsl, assemble_wgsl, Assembled, PRELUDE_FN_NAMES};
use coincam_core::funcexpr::{self, check_param_names, CancelToken, FuncError, FuncMode, GridSpec};

use crate::{GpuContext, GpuError};

// ---------------------------------------------------------------------------
// Compile / check (no device needed)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ShaderBuild {
    /// Final WGSL source handed to wgpu (entry point `fc_main`).
    pub wgsl: String,
    pub assembled: Assembled,
    pub module: naga::Module,
    pub info: naga::valid::ModuleInfo,
}

fn map_loc(asm: &Assembled, loc: Option<naga::SourceLocation>, msg: String) -> FuncError {
    if let Some(l) = loc {
        if let Some(line) = asm.map_line(l.line_number) {
            return FuncError::new(line, l.line_position.max(1), msg);
        }
        // Error located in the generated wrapper.
        if msg.contains("height") {
            return FuncError::new(
                1,
                1,
                format!("missing or invalid entry point `height` (expected `fn height(c: Coords) -> f32` in WGSL or `float height(Coords c)` in GLSL): {msg}"),
            );
        }
        let where_ = if l.line_number <= asm.user_line0 { "prelude" } else { "driver" };
        let last = asm.user_lines.max(1);
        return FuncError::new(last, 1, format!("{msg} (reported in generated {where_} code)"));
    }
    FuncError::general(msg)
}

fn error_chain(e: &dyn std::error::Error) -> String {
    let mut s = e.to_string();
    let mut cur = e.source();
    while let Some(c) = cur {
        let t = c.to_string();
        if !s.contains(&t) {
            s.push_str(": ");
            s.push_str(&t);
        }
        cur = c.source();
    }
    s
}

fn validate(module: &naga::Module, asm: &Assembled) -> Result<naga::valid::ModuleInfo, Vec<FuncError>> {
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    v.validate(module).map_err(|e| {
        let msg = error_chain(e.as_inner());
        // prefer the innermost span that lands in user code
        let mut best: Option<naga::SourceLocation> = None;
        for (span, _label) in e.spans() {
            if !span.is_defined() {
                continue;
            }
            let loc = span.location(&asm.source);
            if asm.map_line(loc.line_number).is_some() {
                best = Some(loc);
                break;
            }
            if best.is_none() {
                best = Some(loc);
            }
        }
        vec![map_loc(asm, best, msg)]
    })
}

fn glsl_parse(asm: &Assembled) -> Result<naga::Module, Vec<FuncError>> {
    let mut fe = naga::front::glsl::Frontend::default();
    let opts = naga::front::glsl::Options::from(naga::ShaderStage::Compute);
    fe.parse(&opts, &asm.source).map_err(|errs| {
        errs.errors
            .iter()
            .map(|e| {
                let loc = if e.meta.is_defined() { Some(e.meta.location(&asm.source)) } else { None };
                map_loc(asm, loc, e.kind.to_string())
            })
            .collect()
    })
}

fn wgsl_parse(asm: &Assembled) -> Result<naga::Module, Vec<FuncError>> {
    naga::front::wgsl::parse_str(&asm.source).map_err(|e| {
        let mut msg = e.message().to_string();
        if let Some((_, label)) = e.labels().next() {
            if !label.is_empty() && !msg.contains(label) {
                msg = format!("{msg} ({label})");
            }
        }
        vec![map_loc(asm, e.location(&asm.source), msg)]
    })
}

fn check_height_present(module: &naga::Module, mode: FuncMode) -> Result<(), Vec<FuncError>> {
    let found = module.functions.iter().any(|(_, f)| f.name.as_deref() == Some("height"));
    if found {
        Ok(())
    } else {
        Err(vec![FuncError::new(
            1,
            1,
            match mode {
                FuncMode::Glsl => "missing entry point `float height(Coords c)`",
                _ => "missing entry point `fn height(c: Coords) -> f32`",
            },
        )])
    }
}

/// Assemble + parse + validate shader code. For GLSL the result is translated to WGSL.
pub fn build_shader(mode: FuncMode, code: &str, param_names: &[String]) -> Result<ShaderBuild, Vec<FuncError>> {
    let perr = check_param_names(param_names);
    if !perr.is_empty() {
        return Err(perr);
    }
    match mode {
        FuncMode::Simple => Err(vec![FuncError::general("Simple mode is evaluated on the CPU, not compiled as a shader")]),
        FuncMode::Wgsl => {
            let asm = assemble_wgsl(code, param_names, true);
            let module = wgsl_parse(&asm)?;
            check_height_present(&module, mode)?;
            let info = validate(&module, &asm)?;
            Ok(ShaderBuild { wgsl: asm.source.clone(), assembled: asm, module, info })
        }
        FuncMode::Glsl => {
            let asm = assemble_glsl(code, param_names, true);
            let mut module = glsl_parse(&asm)?;
            check_height_present(&module, mode)?;
            if let Some(ep) = module.entry_points.first_mut() {
                ep.name = "fc_main".to_string();
            }
            let info = validate(&module, &asm)?;
            let wgsl = naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
                .map_err(|e| vec![FuncError::general(format!("GLSL -> WGSL translation failed: {e}"))])?;
            Ok(ShaderBuild { wgsl, assembled: asm, module, info })
        }
    }
}

/// Check code in any mode. Returns `Ok(warnings)` or the list of errors.
pub fn check(mode: FuncMode, code: &str, param_names: &[String]) -> Result<Vec<String>, Vec<FuncError>> {
    match mode {
        FuncMode::Simple => funcexpr::check_simple(code, param_names).map(|_| Vec::new()),
        _ => {
            build_shader(mode, code, param_names)?;
            let mut w = Vec::new();
            if code.contains('^') {
                w.push("`^` is bitwise XOR in shader code; use pow(a, b) (or fc_pow) for powers".to_string());
            }
            Ok(w)
        }
    }
}

// ---------------------------------------------------------------------------
// Converters
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct ConvertResult {
    pub ok: bool,
    pub code: String,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Replace whole-identifier occurrences using `map`.
fn replace_idents(src: &str, map: &dyn Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < chars.len() && is_ident_char(chars[i]) {
                i += 1;
            }
            let word: String = chars[s..i].iter().collect();
            // don't touch member names after '.'
            let after_dot = s > 0 && chars[s - 1] == '.';
            match (after_dot, map(&word)) {
                (false, Some(r)) => out.push_str(&r),
                _ => out.push_str(&word),
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Extract top-level definitions (functions/structs/consts) whose name is in `names`
/// from naga backend output text.
fn extract_defs(text: &str, names: &[String], lang: FuncMode) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut k = 0;
    while k < lines.len() {
        let l = lines[k];
        let head = l.trim_end();
        let name = def_name(head, lang);
        if let Some(n) = name {
            let is_block = head.ends_with('{');
            let mut end = k;
            if is_block {
                while end < lines.len() && !(lines[end].starts_with('}')) {
                    end += 1;
                }
            }
            if names.iter().any(|x| x == &n) {
                out.push(lines[k..=end.min(lines.len() - 1)].join("\n"));
            }
            k = end + 1;
        } else {
            k += 1;
        }
    }
    out
}

fn def_name(line: &str, lang: FuncMode) -> Option<String> {
    if line.starts_with(' ') || line.starts_with('\t') || line.is_empty() {
        return None;
    }
    let toks: Vec<&str> = line
        .split(|c: char| !is_ident_char(c))
        .filter(|s| !s.is_empty())
        .collect();
    match lang {
        FuncMode::Wgsl => {
            if toks.len() >= 2 && matches!(toks[0], "fn" | "struct" | "const") {
                return Some(toks[1].to_string());
            }
            None
        }
        _ => {
            if toks.first() == Some(&"struct") && toks.len() >= 2 {
                return Some(toks[1].to_string());
            }
            if toks.first() == Some(&"const") && toks.len() >= 3 {
                return Some(toks[2].to_string());
            }
            if toks.len() >= 2 && line.contains('(') {
                return Some(toks[1].to_string());
            }
            None
        }
    }
}

/// Names of module items whose span lies in the user region.
fn user_item_names(module: &naga::Module, asm: &Assembled) -> Vec<String> {
    let in_user = |sp: naga::Span| {
        sp.is_defined() && {
            let r = sp.to_range().unwrap_or(0..0);
            r.start >= asm.user_start && r.start < asm.user_end
        }
    };
    let mut names = Vec::new();
    for (h, f) in module.functions.iter() {
        if let Some(n) = &f.name {
            if in_user(module.functions.get_span(h)) && !PRELUDE_FN_NAMES.contains(&n.as_str()) {
                names.push(n.clone());
            }
        }
    }
    for (h, c) in module.constants.iter() {
        if let Some(n) = &c.name {
            if in_user(module.constants.get_span(h)) {
                names.push(n.clone());
            }
        }
    }
    for (h, t) in module.types.iter() {
        if let Some(n) = &t.name {
            if in_user(module.types.get_span(h)) {
                names.push(n.clone());
            }
        }
    }
    names
}

fn unmangle(text: &str, user_names: &[String]) -> String {
    let mut known: Vec<String> = user_names.to_vec();
    known.extend(PRELUDE_FN_NAMES.iter().map(|s| s.to_string()));
    known.extend(funcexpr::COORD_NAMES.iter().map(|s| s.to_string()));
    replace_idents(text, &|w: &str| {
        if w.starts_with("_group_0_binding_1_") {
            return Some("P".into());
        }
        if let Some(base) = w.strip_suffix('_') {
            if known.iter().any(|k| k == base) {
                return Some(base.to_string());
            }
        }
        None
    })
}

fn naga_to_glsl(module: &naga::Module, info: &naga::valid::ModuleInfo) -> Result<String, String> {
    let mut out = String::new();
    let options = naga::back::glsl::Options {
        version: naga::back::glsl::Version::Desktop(450),
        ..Default::default()
    };
    let pipeline = naga::back::glsl::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "fc_main".to_string(),
        multiview: None,
    };
    let mut w = naga::back::glsl::Writer::new(
        &mut out,
        module,
        info,
        &options,
        &pipeline,
        naga::proc::BoundsCheckPolicies::default(),
    )
    .map_err(|e| e.to_string())?;
    w.write().map_err(|e| e.to_string())?;
    Ok(out)
}

/// Convert code between modes.
pub fn convert(code: &str, from: FuncMode, to: FuncMode, param_names: &[String]) -> ConvertResult {
    let fail = |e: String| ConvertResult { ok: false, code: String::new(), warnings: vec![], error: Some(e) };
    if from == to {
        return ConvertResult { ok: true, code: code.to_string(), warnings: vec![], error: None };
    }
    match (from, to) {
        (FuncMode::Simple, _) => match funcexpr::emit::simple_to_shader(code, param_names, to) {
            Ok(c) => {
                let mut warnings = Vec::new();
                if code.contains('^') || code.contains("**") {
                    warnings.push("`^` / `**` were converted to fc_pow() (shader `^` is bitwise XOR)".into());
                }
                if let Err(errs) = build_shader(to, &c, param_names) {
                    return ConvertResult {
                        ok: false,
                        code: c,
                        warnings,
                        error: Some(format!("generated code failed to compile: {}", funcexpr::format_errors(&errs))),
                    };
                }
                ConvertResult { ok: true, code: c, warnings, error: None }
            }
            Err(errs) => fail(format!("Simple code has errors: {}", funcexpr::format_errors(&errs))),
        },
        (_, FuncMode::Simple) => match funcexpr::emit::shader_to_simple(code, param_names, from) {
            Ok((c, w)) => ConvertResult { ok: true, code: c, warnings: w, error: None },
            Err(e) => fail(e),
        },
        (FuncMode::Wgsl, FuncMode::Glsl) | (FuncMode::Glsl, FuncMode::Wgsl) => {
            let build = match build_shader(from, code, param_names) {
                Ok(b) => b,
                Err(errs) => return fail(format!("source does not compile: {}", funcexpr::format_errors(&errs))),
            };
            let names = user_item_names(&build.module, &build.assembled);
            let text = if to == FuncMode::Glsl {
                match naga_to_glsl(&build.module, &build.info) {
                    Ok(t) => t,
                    Err(e) => return fail(format!("naga GLSL backend failed: {e}")),
                }
            } else {
                build.wgsl.clone()
            };
            let defs = extract_defs(&text, &names, to);
            if defs.is_empty() {
                return fail("could not locate the converted functions in naga output".into());
            }
            let body = unmangle(&defs.join("\n\n"), &names);
            let header = format!(
                "// Converted from {} by naga (comments and formatting are not preserved)\n",
                from.as_str().to_uppercase()
            );
            let out = format!("{header}{body}\n");
            let mut warnings = vec!["Comments and formatting are lost in WGSL <-> GLSL conversion (naga regenerates the code).".to_string()];
            if let Err(errs) = build_shader(to, &out, param_names) {
                warnings.push(format!("converted code needs manual fixes: {}", funcexpr::format_errors(&errs)));
                return ConvertResult { ok: false, code: out, warnings, error: Some("converted code does not compile".into()) };
            }
            ConvertResult { ok: true, code: out, warnings, error: None }
        }
        _ => fail("unsupported conversion".into()),
    }
}

// ---------------------------------------------------------------------------
// GPU evaluation
// ---------------------------------------------------------------------------

pub(crate) struct FuncPipeline {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FcGridU {
    nx: u32,
    ny: u32,
    cell0: u32,
    count: u32,
    ss: u32,
    flags: u32,
    stride: u32,
    has_base_z: u32,
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
    a: [f32; 6],
    rmm: f32,
    relief_depth_mm: f32,
}

#[derive(Clone, Debug, Default)]
pub struct GpuEvalInfo {
    pub chunks: u32,
    pub elapsed_ms: f64,
    pub probe_ms: f64,
    pub max_chunk_ms: f64,
}

/// Target wall time per dispatched chunk (well below the ~2 s Windows TDR limit).
pub const TARGET_CHUNK_MS: f64 = 50.0;
pub const PROBE_CELLS: usize = 64 * 64;

fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::OnceLock;
        static T0: OnceLock<std::time::Instant> = OnceLock::new();
        T0.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
    }
    #[cfg(target_arch = "wasm32")]
    {
        js_sys::Date::now()
    }
}

fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl GpuContext {
    async fn func_pipeline(&self, wgsl: &str) -> Result<Arc<FuncPipeline>, GpuError> {
        let key = hash_str(wgsl);
        if let Ok(cache) = self.func_cache.lock() {
            if let Some((_, p)) = cache.iter().find(|(k, _)| *k == key) {
                return Ok(p.clone());
            }
        }
        let dev = &self.device;
        dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("coincam-func-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.to_string().into()),
        });
        let uniform = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("coincam-func-bgl"),
            entries: &[
                uniform(0),
                uniform(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("coincam-func-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("coincam-func-pipeline"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("fc_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(err) = dev.pop_error_scope().await {
            return Err(GpuError::InvalidInput(format!("GPU shader compilation failed: {err}")));
        }
        let p = Arc::new(FuncPipeline { pipeline, bgl });
        if let Ok(mut cache) = self.func_cache.lock() {
            cache.insert(0, (key, p.clone()));
            cache.truncate(8);
        }
        Ok(p)
    }

    /// Evaluate a WGSL/GLSL function over the grid. Returns raw f32 values (ny*nx).
    #[allow(clippy::too_many_arguments)]
    pub async fn func_eval_grid_async(
        &self,
        mode: FuncMode,
        code: &str,
        param_names: &[String],
        param_values: &[f64],
        spec: &GridSpec,
        cancel: Option<&AtomicBool>,
        base_z: Option<&[f32]>,
        relief_depth_mm: f32,
    ) -> Result<(Vec<f32>, GpuEvalInfo), GpuError> {
        let token = CancelToken::new(cancel);
        spec.validate().map_err(GpuError::InvalidInput)?;
        if param_values.len() != param_names.len() {
            return Err(GpuError::InvalidInput(format!(
                "expected {} parameter value(s), got {}",
                param_names.len(),
                param_values.len()
            )));
        }
        let total = spec.nx * spec.ny;
        if let Some(bz) = base_z {
            if bz.len() != total {
                return Err(GpuError::InvalidInput(format!(
                    "base_z length ({}) must match nx*ny ({})",
                    bz.len(),
                    total
                )));
            }
        }
        let build = build_shader(mode, code, param_names).map_err(GpuError::Compile)?;
        let pipe = self.func_pipeline(&build.wgsl).await?;
        let t_start = now_ms();

        let limit_bytes = (self.adapter_info.max_storage_buffer_binding_size as u64)
            .min(self.adapter_info.max_buffer_size)
            .min(64 << 20);
        let max_chunk = ((limit_bytes / 4) as usize).max(PROBE_CELLS).min(total.max(1));

        let dev = &self.device;
        let grid_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("func-grid"),
            size: std::mem::size_of::<FcGridU>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut pvals: Vec<f32> = param_values.iter().map(|&v| v as f32).collect();
        if pvals.is_empty() {
            pvals.push(0.0);
        }
        while pvals.len() % 4 != 0 {
            pvals.push(0.0);
        }
        let param_buf = self.create_storage_init(
            "func-params",
            &pvals,
            wgpu::BufferUsages::UNIFORM,
        );
        let out_bytes = (max_chunk * 4) as u64;
        let out_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("func-out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let base_z_buf = if base_z.is_some() {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("func-base-z"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        } else {
            self.create_storage_init("func-base-z-dummy", &[0.0f32], wgpu::BufferUsages::STORAGE)
        };
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("func-staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("func-bg"),
            layout: &pipe.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: param_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: base_z_buf.as_entire_binding() },
            ],
        });

        let a = spec.affine;
        let mut u = FcGridU {
            nx: spec.nx as u32,
            ny: spec.ny as u32,
            cell0: 0,
            count: 0,
            ss: spec.supersample.max(1),
            flags: (spec.tile_input as u32) | ((spec.tile_mirror as u32) << 1),
            stride: 0,
            has_base_z: if base_z.is_some() { 1 } else { 0 },
            x0: spec.x0 as f32,
            y0: spec.y0 as f32,
            dx: spec.dx as f32,
            dy: spec.dy as f32,
            a: [a[0] as f32, a[1] as f32, a[2] as f32, a[3] as f32, a[4] as f32, a[5] as f32],
            rmm: spec.r_mm as f32,
            relief_depth_mm,
        };

        let mut out = vec![0.0f32; total];
        let mut info = GpuEvalInfo::default();
        let mut cell0 = 0usize;
        // First chunk is the 64x64-cell probe; later chunks are sized from measured throughput.
        let mut count = PROBE_CELLS.min(total).min(max_chunk);
        let max_groups_x: usize = 65535;
        while cell0 < total {
            if token.cancelled() {
                return Err(GpuError::Cancelled);
            }
            count = count.min(total - cell0).max(1);
            let groups = count.div_ceil(64);
            let gx = groups.min(max_groups_x);
            let gy = groups.div_ceil(gx);
            u.cell0 = cell0 as u32;
            u.count = count as u32;
            u.stride = (gx * 64) as u32;
            if let Some(bz) = base_z {
                self.queue.write_buffer(
                    &base_z_buf,
                    0,
                    bytemuck::cast_slice(&bz[cell0..cell0 + count]),
                );
            }
            self.queue.write_buffer(&grid_buf, 0, bytemuck::bytes_of(&u));
            let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("func-enc") });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("func-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipe.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(gx as u32, gy as u32, 1);
            }
            let bytes = (count * 4) as u64;
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, bytes);
            let t0 = now_ms();
            self.queue.submit(Some(enc.finish()));
            let slice = staging.slice(0..bytes);
            #[cfg(not(target_arch = "wasm32"))]
            {
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                // Poll the device between chunks (blocks until this chunk is done).
                self.device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|e| GpuError::BufferMap(e.to_string()))?
                    .map_err(|e| GpuError::BufferMap(e.to_string()))?;
            }
            #[cfg(target_arch = "wasm32")]
            {
                let (tx, rx) = futures_channel::oneshot::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                self.device.poll(wgpu::Maintain::Poll);
                rx.await
                    .map_err(|e| GpuError::BufferMap(e.to_string()))?
                    .map_err(|e| GpuError::BufferMap(e.to_string()))?;
            }
            {
                let mapped = slice.get_mapped_range();
                out[cell0..cell0 + count].copy_from_slice(bytemuck::cast_slice(&mapped));
            }
            staging.unmap();
            let dt = (now_ms() - t0).max(0.05);
            if info.chunks == 0 {
                info.probe_ms = dt;
            }
            info.max_chunk_ms = info.max_chunk_ms.max(dt);
            info.chunks += 1;
            cell0 += count;
            let rate = count as f64 / dt; // cells per ms
            let next = (rate * TARGET_CHUNK_MS) as usize;
            count = next.clamp(64, (count * 4).max(64)).min(max_chunk);
        }
        info.elapsed_ms = now_ms() - t_start;
        Ok((out, info))
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn func_eval_grid(
        &self,
        mode: FuncMode,
        code: &str,
        param_names: &[String],
        param_values: &[f64],
        spec: &GridSpec,
        cancel: Option<&AtomicBool>,
        base_z: Option<&[f32]>,
        relief_depth_mm: f32,
    ) -> Result<(Vec<f32>, GpuEvalInfo), GpuError> {
        pollster::block_on(self.func_eval_grid_async(
            mode,
            code,
            param_names,
            param_values,
            spec,
            cancel,
            base_z,
            relief_depth_mm,
        ))
    }
}
