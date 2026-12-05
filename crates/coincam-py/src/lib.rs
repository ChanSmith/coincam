use std::sync::OnceLock;

use coincam_core::anisotropic::{
    build_region_mask as core_build_region_mask,
    compute_anisotropic_field as core_compute_anisotropic_field,
    compute_two_image_flip_field as core_compute_two_image_flip_field,
    generate_streamline_paths as core_generate_streamline_paths,
    generate_stripe_phasor_paths as core_generate_stripe_phasor_paths, AnisoFieldConfig,
    TwoImageFlipConfig,
};
use coincam_core::bvh::MeshDropCutterBvh;
use coincam_core::funcexpr::{self, CancelToken, EvalError, FuncMode, GridSpec};
use coincam_core::geometry::gaussian_filter_2d as core_gaussian_filter_2d;
use coincam_core::kernels::{
    compute_surface_contact_z as core_compute_surface_contact_z,
    compute_surface_contact_z_adaptive as core_compute_surface_contact_z_adaptive,
    stamp_toolpath_into_stock as core_stamp_toolpath_into_stock, ToolProfileParams,
};
use coincam_gpu::func as gpu_func;
use coincam_gpu::{GpuContext, GpuError};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

static GPU_CTX: OnceLock<Option<GpuContext>> = OnceLock::new();

fn get_gpu_ctx() -> Option<&'static GpuContext> {
    GPU_CTX
        .get_or_init(|| {
            std::panic::catch_unwind(GpuContext::new_native)
                .ok()
                .and_then(|res| res.ok())
        })
        .as_ref()
}

fn core_compute_achievable(
    z_cl: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
) -> Vec<f32> {
    if ny == 0 || nx == 0 {
        return Vec::new();
    }
    if di.is_empty() {
        return z_cl.to_vec();
    }
    let neg_z: Vec<f32> = z_cl.iter().map(|&v| -v).collect();
    let neg_di: Vec<i32> = di.iter().map(|&v| -v).collect();
    let neg_dj: Vec<i32> = dj.iter().map(|&v| -v).collect();
    let mut neg_surface =
        core_compute_surface_contact_z(&neg_z, ny, nx, &neg_di, &neg_dj, dz);
    for v in &mut neg_surface {
        *v = -*v;
    }
    neg_surface
}

#[pyfunction]
fn backend_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let ctx = py.allow_threads(get_gpu_ctx);
    let dict = PyDict::new(py);
    dict.set_item("rust", true)?;
    match ctx {
        Some(gpu) => {
            let info = gpu.adapter_info();
            dict.set_item("gpu_available", true)?;
            dict.set_item("gpu_name", info.name.as_str())?;
            dict.set_item("gpu_backend", info.backend.as_str())?;
        }
        None => {
            dict.set_item("gpu_available", false)?;
            dict.set_item("gpu_name", "")?;
            dict.set_item("gpu_backend", "")?;
        }
    }
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (h, di, dj, dz, use_gpu = true))]
fn compute_surface_contact_z<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, f32>,
    di: PyReadonlyArray1<'py, i32>,
    dj: PyReadonlyArray1<'py, i32>,
    dz: PyReadonlyArray1<'py, f32>,
    use_gpu: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let h_view = h.as_array();
    let (ny, nx) = h_view.dim();

    let di_view = di.as_array();
    let dj_view = dj.as_array();
    let dz_view = dz.as_array();
    let k = di_view.len();
    if dj_view.len() != k || dz_view.len() != k {
        return Err(PyValueError::new_err(
            "di, dj, and dz must have the same length",
        ));
    }

    let h_std = h_view.as_standard_layout();
    let di_std = di_view.as_standard_layout();
    let dj_std = dj_view.as_standard_layout();
    let dz_std = dz_view.as_standard_layout();

    let h_slice = h_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("heightfield is not contiguous"))?;
    let di_slice = di_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("di is not contiguous"))?;
    let dj_slice = dj_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("dj is not contiguous"))?;
    let dz_slice = dz_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("dz is not contiguous"))?;

    let out = py.allow_threads(|| {
        if use_gpu {
            if let Some(gpu) = get_gpu_ctx() {
                if let Ok(res) =
                    gpu.compute_surface_contact_z(h_slice, ny, nx, di_slice, dj_slice, dz_slice)
                {
                    return res;
                }
            }
        }
        core_compute_surface_contact_z(h_slice, ny, nx, di_slice, dj_slice, dz_slice)
    });

    PyArray1::from_vec(py, out)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output: {e}")))
}

#[pyfunction]
#[pyo3(signature = (z_cl, di, dj, dz, use_gpu = true))]
fn compute_tool_achievable_surface<'py>(
    py: Python<'py>,
    z_cl: PyReadonlyArray2<'py, f32>,
    di: PyReadonlyArray1<'py, i32>,
    dj: PyReadonlyArray1<'py, i32>,
    dz: PyReadonlyArray1<'py, f32>,
    use_gpu: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let z_view = z_cl.as_array();
    let (ny, nx) = z_view.dim();

    let di_view = di.as_array();
    let dj_view = dj.as_array();
    let dz_view = dz.as_array();
    let k = di_view.len();
    if dj_view.len() != k || dz_view.len() != k {
        return Err(PyValueError::new_err(
            "di, dj, and dz must have the same length",
        ));
    }

    let z_std = z_view.as_standard_layout();
    let di_std = di_view.as_standard_layout();
    let dj_std = dj_view.as_standard_layout();
    let dz_std = dz_view.as_standard_layout();

    let z_slice = z_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("z_cl is not contiguous"))?;
    let di_slice = di_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("di is not contiguous"))?;
    let dj_slice = dj_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("dj is not contiguous"))?;
    let dz_slice = dz_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("dz is not contiguous"))?;

    let out = py.allow_threads(|| {
        if use_gpu {
            if let Some(gpu) = get_gpu_ctx() {
                if let Ok(res) = gpu.compute_tool_achievable_surface(
                    z_slice, ny, nx, di_slice, dj_slice, dz_slice,
                ) {
                    return res;
                }
            }
        }
        core_compute_achievable(z_slice, ny, nx, di_slice, dj_slice, dz_slice)
    });

    PyArray1::from_vec(py, out)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output: {e}")))
}

#[pyfunction]
#[pyo3(signature = (stock_z, segs, x0, y0, dx, tool_code, r_shank, r_tip, half_ang_rad, use_gpu = true, radial_allowance = 0.0))]
#[allow(clippy::too_many_arguments)]
fn stamp_toolpath_into_stock<'py>(
    py: Python<'py>,
    mut stock_z: PyReadwriteArray2<'py, f32>,
    segs: PyReadonlyArray2<'py, f32>,
    x0: f32,
    y0: f32,
    dx: f32,
    tool_code: i32,
    r_shank: f32,
    r_tip: f32,
    half_ang_rad: f32,
    use_gpu: bool,
    radial_allowance: f32,
) -> PyResult<()> {
    let shape = stock_z.shape();
    let ny = shape[0];
    let nx = shape[1];

    let segs_view = segs.as_array();
    let (m, cols) = segs_view.dim();
    if cols != 6 {
        return Err(PyValueError::new_err(format!(
            "segs must have shape (M, 6), got ({m}, {cols})"
        )));
    }
    if m == 0 || ny == 0 || nx == 0 {
        return Ok(());
    }

    let stock_slice = stock_z
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("stock_z must be C-contiguous float32"))?;

    let segs_std = segs_view.as_standard_layout();
    let segs_flat = segs_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("segs is not contiguous"))?;
    let (seg_chunks, rem) = segs_flat.as_chunks::<6>();
    debug_assert!(rem.is_empty());

    py.allow_threads(|| {
        if use_gpu && radial_allowance == 0.0 {
            if let Some(gpu) = get_gpu_ctx() {
                if gpu
                    .stamp_toolpath_into_stock(
                        stock_slice,
                        ny,
                        nx,
                        seg_chunks,
                        x0,
                        y0,
                        dx,
                        tool_code,
                        r_shank,
                        r_tip,
                        half_ang_rad,
                    )
                    .is_ok()
                {
                    return;
                }
            }
        }
        let params = ToolProfileParams {
            tool_type_code: tool_code,
            r_shank: r_shank as f64,
            r_tip: r_tip as f64,
            half_ang_rad: half_ang_rad as f64,
            radial_allowance: radial_allowance as f64,
        };
        core_stamp_toolpath_into_stock(
            stock_slice,
            ny,
            nx,
            seg_chunks,
            x0 as f64,
            y0 as f64,
            dx as f64,
            &params,
        );
    });

    Ok(())
}

#[pyfunction]
#[pyo3(signature = (h, sigma, use_gpu = true))]
fn gaussian_blur_2d<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, f32>,
    sigma: f32,
    use_gpu: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let h_view = h.as_array();
    let (ny, nx) = h_view.dim();
    let h_std = h_view.as_standard_layout();
    let h_slice = h_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("heightfield is not contiguous"))?;

    let out = py.allow_threads(|| {
        if use_gpu {
            if let Some(gpu) = get_gpu_ctx() {
                if let Ok(res) = gpu.gaussian_blur_2d(h_slice, ny, nx, sigma) {
                    return res;
                }
            }
        }
        core_gaussian_filter_2d(h_slice, ny, nx, sigma as f64)
    });

    PyArray1::from_vec(py, out)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output: {e}")))
}

#[pyfunction]
#[pyo3(signature = (h, di, dj, dz, is_erosion = false, tile_side = 128))]
fn compute_surface_contact_z_adaptive<'py>(
    py: Python<'py>,
    h: PyReadonlyArray2<'py, f32>,
    di: PyReadonlyArray1<'py, i32>,
    dj: PyReadonlyArray1<'py, i32>,
    dz: PyReadonlyArray1<'py, f32>,
    is_erosion: bool,
    tile_side: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, usize, usize)> {
    let h_view = h.as_array();
    let (ny, nx) = h_view.dim();

    let di_view = di.as_array();
    let dj_view = dj.as_array();
    let dz_view = dz.as_array();
    let k = di_view.len();
    if dj_view.len() != k || dz_view.len() != k {
        return Err(PyValueError::new_err(
            "di, dj, and dz must have the same length",
        ));
    }

    let h_std = h_view.as_standard_layout();
    let di_std = di_view.as_standard_layout();
    let dj_std = dj_view.as_standard_layout();
    let dz_std = dz_view.as_standard_layout();

    let h_slice = h_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("heightfield is not contiguous"))?;
    let di_slice = di_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("di is not contiguous"))?;
    let dj_slice = dj_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("dj is not contiguous"))?;
    let dz_slice = dz_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("dz is not contiguous"))?;

    let (out, active_tiles, total_tiles) = py.allow_threads(|| {
        core_compute_surface_contact_z_adaptive(
            h_slice, ny, nx, di_slice, dj_slice, dz_slice, is_erosion, tile_side,
        )
    });

    let arr = PyArray1::from_vec(py, out)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output: {e}")))?;
    Ok((arr, active_tiles, total_tiles))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eval_mesh_drop_cutter_points<'py>(
    py: Python<'py>,
    tris: PyReadonlyArray3<'py, f32>,
    pts_xy: PyReadonlyArray2<'py, f32>,
    tool_code: i32,
    r_shank: f32,
    r_tip: f32,
    half_ang_rad: f32,
    radial_allowance: f32,
    z_floor: f32,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let tris_view = tris.as_array();
    let (t_cnt, d1, d2) = tris_view.dim();
    if d1 != 3 || d2 != 3 {
        return Err(PyValueError::new_err(format!(
            "tris must have shape (T, 3, 3), got ({t_cnt}, {d1}, {d2})"
        )));
    }

    let pts_view = pts_xy.as_array();
    let (n_pts, cols) = pts_view.dim();
    if cols != 2 {
        return Err(PyValueError::new_err(format!(
            "pts_xy must have shape (N, 2), got ({n_pts}, {cols})"
        )));
    }

    let tris_std = tris_view.as_standard_layout();
    let pts_std = pts_view.as_standard_layout();

    let tris_flat = tris_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("tris is not contiguous"))?;
    let pts_flat = pts_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("pts_xy is not contiguous"))?;

    let (pts_chunks, pts_rem) = pts_flat.as_chunks::<2>();
    debug_assert!(pts_rem.is_empty());

    let params = ToolProfileParams {
        tool_type_code: tool_code,
        r_shank: r_shank as f64,
        r_tip: r_tip as f64,
        half_ang_rad: half_ang_rad as f64,
        radial_allowance: radial_allowance as f64,
    };

    let out = py.allow_threads(|| {
        let mut tri_vec: Vec<[[f32; 3]; 3]> = Vec::with_capacity(t_cnt);
        for chunk in tris_flat.chunks_exact(9) {
            tri_vec.push([
                [chunk[0], chunk[1], chunk[2]],
                [chunk[3], chunk[4], chunk[5]],
                [chunk[6], chunk[7], chunk[8]],
            ]);
        }
        let bvh = MeshDropCutterBvh::build(&tri_vec);
        bvh.eval_points(pts_chunks, params, z_floor)
    });

    Ok(PyArray1::from_vec(py, out))
}

// ============================================================================
// Function-based heightmaps
// ============================================================================

#[pyfunction]
fn func_gpu_available(py: Python<'_>) -> bool {
    py.allow_threads(get_gpu_ctx).is_some()
}

#[pyfunction]
fn func_cancel() {
    funcexpr::cancel_all();
}

#[pyfunction]
#[pyo3(signature = (mode = "simple"))]
fn func_prelude_names<'py>(py: Python<'py>, mode: &str) -> PyResult<Bound<'py, PyList>> {
    let m = FuncMode::parse(mode).map_err(PyValueError::new_err)?;
    let list = PyList::empty(py);
    for item in funcexpr::prelude_names(m) {
        let d = PyDict::new(py);
        d.set_item("name", item.name)?;
        d.set_item("kind", item.kind)?;
        d.set_item("sig", item.sig)?;
        d.set_item("doc", item.doc)?;
        list.append(d)?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(signature = (mode, code, param_names = None))]
fn func_check(
    py: Python<'_>,
    mode: &str,
    code: &str,
    param_names: Option<Vec<String>>,
) -> PyResult<Py<PyDict>> {
    let m = FuncMode::parse(mode).map_err(PyValueError::new_err)?;
    let pnames = param_names.unwrap_or_default();
    let res = py.allow_threads(|| gpu_func::check(m, code, &pnames));
    let dict = PyDict::new(py);
    match res {
        Ok(warnings) => {
            dict.set_item("ok", true)?;
            dict.set_item("errors", PyList::empty(py))?;
            dict.set_item("warnings", warnings)?;
        }
        Err(errs) => {
            let err_list = PyList::empty(py);
            for e in errs {
                let ed = PyDict::new(py);
                ed.set_item("line", e.line)?;
                ed.set_item("col", e.col)?;
                ed.set_item("message", e.msg)?;
                err_list.append(ed)?;
            }
            dict.set_item("ok", false)?;
            dict.set_item("errors", err_list)?;
            dict.set_item("warnings", PyList::empty(py))?;
        }
    }
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (code, from_mode, to_mode, param_names = None))]
fn func_convert(
    py: Python<'_>,
    code: &str,
    from_mode: &str,
    to_mode: &str,
    param_names: Option<Vec<String>>,
) -> PyResult<Py<PyDict>> {
    let fm = FuncMode::parse(from_mode).map_err(PyValueError::new_err)?;
    let tm = FuncMode::parse(to_mode).map_err(PyValueError::new_err)?;
    let pnames = param_names.unwrap_or_default();
    let r = py.allow_threads(|| gpu_func::convert(code, fm, tm, &pnames));
    let dict = PyDict::new(py);
    dict.set_item("ok", r.ok)?;
    dict.set_item("code", r.code)?;
    dict.set_item("warnings", r.warnings)?;
    dict.set_item("error", r.error)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (
    mode,
    code,
    param_names,
    param_values,
    nx,
    ny,
    x0,
    y0,
    dx,
    dy,
    affine,
    R_mm,
    tile_input = false,
    tile_mirror = false,
    supersample = 1,
    base_z = None,
    relief_depth_mm = 0.0
))]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn func_eval_grid<'py>(
    py: Python<'py>,
    mode: &str,
    code: &str,
    param_names: Vec<String>,
    param_values: Vec<f64>,
    nx: usize,
    ny: usize,
    x0: f64,
    y0: f64,
    dx: f64,
    dy: f64,
    affine: Vec<f64>,
    R_mm: f64,
    tile_input: bool,
    tile_mirror: bool,
    supersample: u32,
    base_z: Option<PyReadonlyArray2<'py, f32>>,
    relief_depth_mm: f32,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Py<PyDict>)> {
    let m = FuncMode::parse(mode).map_err(PyValueError::new_err)?;
    if affine.len() != 6 {
        return Err(PyValueError::new_err(format!(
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
        r_mm: R_mm,
        tile_input,
        tile_mirror,
        supersample,
    };
    spec.validate().map_err(PyValueError::new_err)?;

    let base_z_owned = match base_z {
        Some(bz) => {
            let view = bz.as_array();
            let (bz_ny, bz_nx) = view.dim();
            if bz_ny != ny || bz_nx != nx {
                return Err(PyValueError::new_err(format!(
                    "base_z shape ({bz_ny}, {bz_nx}) does not match grid ({ny}, {nx})"
                )));
            }
            Some(view.as_standard_layout().into_owned())
        }
        None => None,
    };
    let base_z_slice: Option<&[f32]> = match &base_z_owned {
        Some(arr) => Some(
            arr.as_slice()
                .ok_or_else(|| PyValueError::new_err("base_z is not contiguous"))?,
        ),
        None => None,
    };

    let t0 = std::time::Instant::now();
    let (data, backend): (Vec<f32>, &'static str) = match m {
        FuncMode::Simple => {
            let res = py.allow_threads(|| {
                let token = CancelToken::new(None);
                funcexpr::eval_simple_grid(
                    code,
                    &param_names,
                    &param_values,
                    &spec,
                    &token,
                    base_z_slice,
                    relief_depth_mm,
                )
            });
            let data = res.map_err(|e| match e {
                EvalError::Compile(_) | EvalError::Invalid(_) => {
                    PyValueError::new_err(e.to_string())
                }
                EvalError::Cancelled => PyRuntimeError::new_err("cancelled"),
            })?;
            (data, "cpu")
        }
        FuncMode::Wgsl | FuncMode::Glsl => {
            let gpu = py.allow_threads(get_gpu_ctx).ok_or_else(|| {
                PyRuntimeError::new_err(
                    "no GPU available on server for WGSL/GLSL evaluation",
                )
            })?;
            let res = py.allow_threads(|| {
                gpu.func_eval_grid(
                    m,
                    code,
                    &param_names,
                    &param_values,
                    &spec,
                    None,
                    base_z_slice,
                    relief_depth_mm,
                )
            });
            let (data, _info) = res.map_err(|e| match e {
                GpuError::Compile(_) | GpuError::InvalidInput(_) => {
                    PyValueError::new_err(e.to_string())
                }
                GpuError::Cancelled => PyRuntimeError::new_err("cancelled"),
                other => PyRuntimeError::new_err(other.to_string()),
            })?;
            (data, "gpu")
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let st = py.allow_threads(|| funcexpr::grid_stats(&spec, &data));

    let stats = PyDict::new(py);
    stats.set_item("min", st.min)?;
    stats.set_item("max", st.max)?;
    stats.set_item("nan_count", st.nan_count)?;
    stats.set_item("count", st.count)?;
    stats.set_item("min_all", st.min_all)?;
    stats.set_item("max_all", st.max_all)?;
    stats.set_item("nan_count_all", st.nan_count_all)?;
    stats.set_item("backend", backend)?;
    stats.set_item("elapsed_ms", elapsed_ms)?;

    let arr = PyArray1::from_vec(py, data)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape output: {e}")))?;
    Ok((arr, stats.unbind()))
}

#[pyfunction]
#[pyo3(signature = (
    expr_a,
    expr_b,
    expr_z,
    param_names = None,
    param_values = None,
    t_min = 0.0,
    t_max = 1.0,
    curve_count = 1,
    coord_mode = "polar",
    units = "normalized",
    R_mm = 19.5,
    chord_tol_mm = 0.02,
    max_points = 100000
))]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn parametric_eval_curves(
    py: Python<'_>,
    expr_a: &str,
    expr_b: &str,
    expr_z: &str,
    param_names: Option<Vec<String>>,
    param_values: Option<Vec<f64>>,
    t_min: f64,
    t_max: f64,
    curve_count: u32,
    coord_mode: &str,
    units: &str,
    R_mm: f64,
    chord_tol_mm: f64,
    max_points: usize,
) -> PyResult<Py<PyDict>> {
    let pnames = param_names.unwrap_or_default();
    let pvals = param_values.unwrap_or_default();
    let res = py.allow_threads(|| {
        funcexpr::eval_parametric_curves(
            expr_a,
            expr_b,
            expr_z,
            &pnames,
            &pvals,
            t_min,
            t_max,
            curve_count,
            coord_mode,
            units,
            R_mm,
            chord_tol_mm,
            max_points,
        )
    });
    let dict = PyDict::new(py);
    match res {
        Ok(eval_res) => {
            let py_curves = PyList::empty(py);
            for curve in eval_res.curves {
                let py_pts = PyList::empty(py);
                for pt in curve {
                    let py_pt = PyList::new(py, pt)?;
                    py_pts.append(py_pt)?;
                }
                py_curves.append(py_pts)?;
            }
            dict.set_item("ok", true)?;
            dict.set_item("curves", py_curves)?;
            dict.set_item("point_count", eval_res.point_count)?;
            dict.set_item("truncated", eval_res.truncated)?;
            dict.set_item("errors", PyList::empty(py))?;
        }
        Err(errs) => {
            let err_list = PyList::empty(py);
            for e in errs {
                let ed = PyDict::new(py);
                ed.set_item("field", e.field)?;
                ed.set_item("line", e.line)?;
                ed.set_item("col", e.col)?;
                ed.set_item("message", e.msg)?;
                err_list.append(ed)?;
            }
            dict.set_item("ok", false)?;
            dict.set_item("curves", PyList::empty(py))?;
            dict.set_item("point_count", 0usize)?;
            dict.set_item("truncated", false)?;
            dict.set_item("errors", err_list)?;
        }
    }
    Ok(dict.unbind())
}

// ============================================================================
// Anisotropic Appearance Fabrication
// ============================================================================

#[pyfunction]
#[pyo3(signature = (scalar, cut_mask, res_mm, relief_depth_mm, config_json = "{}"))]
fn compute_anisotropic_field_rs<'py>(
    py: Python<'py>,
    scalar: PyReadonlyArray2<'py, f32>,
    cut_mask: PyReadonlyArray2<'py, u8>,
    res_mm: f64,
    relief_depth_mm: f64,
    config_json: &str,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let sc_view = scalar.as_array();
    let (ny, nx) = sc_view.dim();
    let cm_view = cut_mask.as_array();
    if cm_view.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "cut_mask shape {:?} does not match scalar shape ({ny}, {nx})",
            cm_view.dim()
        )));
    }

    let cfg: AnisoFieldConfig = if config_json.trim().is_empty() {
        AnisoFieldConfig::default()
    } else {
        serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid config_json: {e}")))?
    };

    let sc_std = sc_view.as_standard_layout();
    let cm_std = cm_view.as_standard_layout();
    let sc_slice = sc_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("scalar is not contiguous"))?;
    let cm_slice = cm_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("cut_mask is not contiguous"))?;

    let (theta, lum) = py.allow_threads(|| {
        core_compute_anisotropic_field(sc_slice, cm_slice, nx, ny, res_mm, relief_depth_mm, &cfg)
    });

    let theta_arr = PyArray1::from_vec(py, theta)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape theta: {e}")))?;
    let lum_arr = PyArray1::from_vec(py, lum)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape luminance: {e}")))?;
    Ok((theta_arr, lum_arr))
}

#[pyfunction]
#[pyo3(signature = (img_a, img_b, mask, res_mm, config_json = "{}"))]
fn compute_two_image_flip_field_rs<'py>(
    py: Python<'py>,
    img_a: PyReadonlyArray2<'py, f32>,
    img_b: PyReadonlyArray2<'py, f32>,
    mask: PyReadonlyArray2<'py, u8>,
    res_mm: f64,
    config_json: &str,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray2<f32>>,
)> {
    let a_view = img_a.as_array();
    let (ny, nx) = a_view.dim();
    let b_view = img_b.as_array();
    if b_view.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "img_b shape {:?} does not match img_a shape ({ny}, {nx})",
            b_view.dim()
        )));
    }
    let m_view = mask.as_array();
    if m_view.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "mask shape {:?} does not match img_a shape ({ny}, {nx})",
            m_view.dim()
        )));
    }

    let cfg: TwoImageFlipConfig = if config_json.trim().is_empty() {
        TwoImageFlipConfig::default()
    } else {
        serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid config_json: {e}")))?
    };

    let a_std = a_view.as_standard_layout();
    let b_std = b_view.as_standard_layout();
    let m_std = m_view.as_standard_layout();
    let a_slice = a_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_a is not contiguous"))?;
    let b_slice = b_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("img_b is not contiguous"))?;
    let m_slice = m_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("mask is not contiguous"))?;

    let (theta, out_mask, lum) = py.allow_threads(|| {
        core_compute_two_image_flip_field(
            a_slice,
            b_slice,
            nx,
            ny,
            res_mm,
            m_slice,
            &cfg.flip_mode,
            cfg.cell_mm,
            cfg.angle_a_deg,
            cfg.angle_b_deg,
            cfg.dark_thresh,
            cfg.skip_dark,
        )
    });

    let theta_arr = PyArray1::from_vec(py, theta)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape theta: {e}")))?;
    let mask_arr = PyArray1::from_vec(py, out_mask)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape out_mask: {e}")))?;
    let lum_arr = PyArray1::from_vec(py, lum)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape luminance: {e}")))?;
    Ok((theta_arr, mask_arr, lum_arr))
}

#[pyfunction]
#[pyo3(signature = (cut_mask, base_relief_norm, res_mm, region_mask = "all", threshold = 0.08, clearance_mm = 0.25))]
fn build_anisotropic_region_mask_rs<'py>(
    py: Python<'py>,
    cut_mask: PyReadonlyArray2<'py, u8>,
    base_relief_norm: PyReadonlyArray2<'py, f32>,
    res_mm: f64,
    region_mask: &str,
    threshold: f32,
    clearance_mm: f32,
) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let cm_view = cut_mask.as_array();
    let (ny, nx) = cm_view.dim();
    let rel_view = base_relief_norm.as_array();
    if rel_view.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "base_relief_norm shape {:?} does not match cut_mask shape ({ny}, {nx})",
            rel_view.dim()
        )));
    }
    let cm_std = cm_view.as_standard_layout();
    let rel_std = rel_view.as_standard_layout();
    let cm_slice = cm_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("cut_mask is not contiguous"))?;
    let rel_slice = rel_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("base_relief_norm is not contiguous"))?;

    let out = py.allow_threads(|| {
        core_build_region_mask(
            cm_slice,
            rel_slice,
            nx,
            ny,
            res_mm,
            region_mask,
            threshold,
            clearance_mm,
        )
    });

    PyArray1::from_vec(py, out)
        .reshape([ny, nx])
        .map_err(|e| PyValueError::new_err(format!("failed to reshape region mask: {e}")))
}

#[pyfunction]
#[pyo3(signature = (theta, scalar, mask, res_mm, algorithm = "stripe_phasor", stepover_mm = 0.08, stitch_tol_mm = 0.15))]
#[allow(clippy::too_many_arguments)]
fn generate_anisotropic_paths_rs<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray2<'py, f32>,
    scalar: PyReadonlyArray2<'py, f32>,
    mask: PyReadonlyArray2<'py, u8>,
    res_mm: f64,
    algorithm: &str,
    stepover_mm: f64,
    stitch_tol_mm: f64,
) -> PyResult<Vec<Vec<(f64, f64)>>> {
    let th_view = theta.as_array();
    let (ny, nx) = th_view.dim();
    let sc_view = scalar.as_array();
    if sc_view.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "scalar shape {:?} does not match theta shape ({ny}, {nx})",
            sc_view.dim()
        )));
    }
    let m_view = mask.as_array();
    if m_view.dim() != (ny, nx) {
        return Err(PyValueError::new_err(format!(
            "mask shape {:?} does not match theta shape ({ny}, {nx})",
            m_view.dim()
        )));
    }

    let th_std = th_view.as_standard_layout();
    let m_std = m_view.as_standard_layout();
    let th_slice = th_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("theta is not contiguous"))?;
    let m_slice = m_std
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("mask is not contiguous"))?;

    let alg = algorithm.to_string();
    let polys = py.allow_threads(|| {
        if alg == "streamlines" {
            core_generate_streamline_paths(th_slice, m_slice, nx, ny, res_mm, stepover_mm, stitch_tol_mm)
        } else {
            core_generate_stripe_phasor_paths(th_slice, m_slice, nx, ny, res_mm, stepover_mm, stitch_tol_mm)
        }
    });

    Ok(polys)
}

#[pymodule]
fn _coincam_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(compute_surface_contact_z, m)?)?;
    m.add_function(wrap_pyfunction!(compute_surface_contact_z_adaptive, m)?)?;
    m.add_function(wrap_pyfunction!(compute_tool_achievable_surface, m)?)?;
    m.add_function(wrap_pyfunction!(stamp_toolpath_into_stock, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_blur_2d, m)?)?;
    m.add_function(wrap_pyfunction!(eval_mesh_drop_cutter_points, m)?)?;
    m.add_function(wrap_pyfunction!(func_check, m)?)?;
    m.add_function(wrap_pyfunction!(func_eval_grid, m)?)?;
    m.add_function(wrap_pyfunction!(func_cancel, m)?)?;
    m.add_function(wrap_pyfunction!(func_convert, m)?)?;
    m.add_function(wrap_pyfunction!(func_gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(func_prelude_names, m)?)?;
    m.add_function(wrap_pyfunction!(parametric_eval_curves, m)?)?;
    m.add_function(wrap_pyfunction!(compute_anisotropic_field_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_two_image_flip_field_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_anisotropic_region_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(generate_anisotropic_paths_rs, m)?)?;
    Ok(())
}
