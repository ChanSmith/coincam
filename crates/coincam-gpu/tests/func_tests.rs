use std::sync::atomic::AtomicBool;

use coincam_core::funcexpr::{
    check_simple, compile_simple, eval_simple_grid, grid_stats, CancelToken, EvalError, FuncMode,
    GridSpec,
};
use coincam_gpu::func as gpu_func;
use coincam_gpu::GpuContext;

fn make_grid(nx: usize, ny: usize, tile_input: bool, tile_mirror: bool, supersample: u32) -> GridSpec {
    let r_mm = 16.0;
    let x0 = -18.0;
    let y0 = -18.0;
    let dx = 36.0 / (nx.saturating_sub(1).max(1) as f64);
    let dy = 36.0 / (ny.saturating_sub(1).max(1) as f64);
    GridSpec {
        nx,
        ny,
        x0,
        y0,
        dx,
        dy,
        affine: [1.0 / r_mm, 0.0, 0.0, 0.0, 1.0 / r_mm, 0.0],
        r_mm,
        tile_input,
        tile_mirror,
        supersample,
    }
}

fn eval_one(code: &str, params: &[(&str, f64)], coords: [f64; 10]) -> f64 {
    let names: Vec<String> = params.iter().map(|(k, _)| (*k).to_string()).collect();
    let vals: Vec<f64> = params.iter().map(|(_, v)| *v).collect();
    let prog = compile_simple(code, &names).expect("compile failed");
    prog.eval_scalar(&coords, &vals)
}

#[test]
fn test_simple_parser_precedence_and_builtins() {
    let c = [0.25, -0.5, (0.25f64.hypot(-0.5)), (-0.5f64).atan2(0.25), 4.0, -8.0, 4.0f64.hypot(-8.0), 16.0, 0.0, 0.0];

    // Precedence: power right-assoc, binds tighter than unary minus
    assert!((eval_one("2^3^2", &[], c) - 512.0).abs() < 1e-12);
    assert!((eval_one("2**3**2", &[], c) - 512.0).abs() < 1e-12);
    assert!((eval_one("-2^2", &[], c) - (-4.0)).abs() < 1e-12);
    assert!((eval_one("(-2)^2", &[], c) - 4.0).abs() < 1e-12);
    assert!((eval_one("2^-3", &[], c) - 0.125).abs() < 1e-12);

    // Floor-mod with negative dividend
    assert!((eval_one("-1 % 3", &[], c) - 2.0).abs() < 1e-12);
    assert!((eval_one("mod(-1, 3)", &[], c) - 2.0).abs() < 1e-12);

    // Constants, comparisons, logical, ternary
    assert!((eval_one("tau - 2*pi", &[], c)).abs() < 1e-12);
    assert!((eval_one("log(e)", &[], c) - 1.0).abs() < 1e-12);
    assert_eq!(eval_one("x > 0 && y < 0 ? 10 : 20", &[], c), 10.0);
    assert_eq!(eval_one("x < 0 || y > 0 ? 10 : 20", &[], c), 20.0);
    assert_eq!(eval_one("!(x < 0) ? 3 : 4", &[], c), 3.0);

    // Locals + params + builtins
    let v = eval_one(
        "a = smoothstep(0, 1, r)\nb = clamp(mix(0.2, 0.8, a), 0, 1)\nb * amp + step(0, x) * 0.1",
        &[("amp", 2.0)],
        c,
    );
    assert!(v.is_finite() && v > 0.4 && v < 2.0);

    // Noise builtins produce finite values in expected ranges
    let n = eval_one("noise2(3*x, 3*y)", &[], c);
    let s = eval_one("simplex(3*x, 3*y)", &[], c);
    let f = eval_one("fbm(3*x, 3*y, 4)", &[], c);
    let vo = eval_one("voronoi(3*x, 3*y)", &[], c);
    assert!(n.is_finite() && n.abs() <= 1.5);
    assert!(s.is_finite() && s.abs() <= 1.5);
    assert!(f.is_finite() && f.abs() <= 1.5);
    assert!(vo.is_finite() && (0.0..=1.5).contains(&vo));

    // Line/col error reporting
    let errs = check_simple("a = 1\nb = unknown_var + 2\nb", &[]).unwrap_err();
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].line, 2);
    assert_eq!(errs[0].col, 5);
}

#[test]
fn test_converters_and_roundtrip() {
    let pnames = vec!["freq".to_string(), "amp".to_string()];
    let simple = "0.5 + amp * cos(freq * r) * (r < 1 ? 1 - r^2 : 0)";

    // Simple -> WGSL
    let wgsl = gpu_func::convert(simple, FuncMode::Simple, FuncMode::Wgsl, &pnames);
    assert!(wgsl.ok, "Simple->WGSL failed: {:?}", wgsl.error);
    assert!(wgsl.code.contains("fc_pow"));
    assert!(wgsl.code.contains("P.freq"));
    assert!(!wgsl.warnings.is_empty());

    // Simple -> GLSL
    let glsl = gpu_func::convert(simple, FuncMode::Simple, FuncMode::Glsl, &pnames);
    assert!(glsl.ok, "Simple->GLSL failed: {:?}", glsl.error);
    assert!(glsl.code.contains("float height(Coords c)"));
    assert!(glsl.code.contains("P.amp"));

    // WGSL -> GLSL -> WGSL via naga
    let wgsl_to_glsl = gpu_func::convert(&wgsl.code, FuncMode::Wgsl, FuncMode::Glsl, &pnames);
    assert!(wgsl_to_glsl.ok, "WGSL->GLSL failed: {:?}\n{}", wgsl_to_glsl.error, wgsl_to_glsl.code);
    assert!(wgsl_to_glsl.warnings.iter().any(|w| w.contains("Comments")));

    let glsl_to_wgsl = gpu_func::convert(&wgsl_to_glsl.code, FuncMode::Glsl, FuncMode::Wgsl, &pnames);
    assert!(glsl_to_wgsl.ok, "GLSL->WGSL failed: {:?}\n{}", glsl_to_wgsl.error, glsl_to_wgsl.code);

    // Advanced -> Simple succeeds on single `return <expr>;`
    let single_wgsl = "fn height(c: Coords) -> f32 {\n    return 0.5 + P.amp * sin(P.freq * c.r);\n}\n";
    let back = gpu_func::convert(single_wgsl, FuncMode::Wgsl, FuncMode::Simple, &pnames);
    assert!(back.ok, "WGSL->Simple failed: {:?}", back.error);
    assert!(check_simple(&back.code, &pnames).is_ok());

    // Advanced -> Simple rejects multi-statement body with clear message
    let multi_wgsl = "fn height(c: Coords) -> f32 {\n    let a = c.r * 2.0;\n    return sin(a);\n}\n";
    let fail = gpu_func::convert(multi_wgsl, FuncMode::Wgsl, FuncMode::Simple, &pnames);
    assert!(!fail.ok);
    assert!(fail.error.as_deref().unwrap_or("").contains("Simple mode"));
}

#[test]
fn test_shader_error_line_mapping() {
    // Error on user line 3 in WGSL
    let bad_wgsl = "fn height(c: Coords) -> f32 {\n    let a = c.r;\n    return a + nonexistent_sym;\n}\n";
    let errs = gpu_func::check(FuncMode::Wgsl, bad_wgsl, &[]).unwrap_err();
    assert!(!errs.is_empty());
    assert_eq!(errs[0].line, 3, "expected WGSL error on user line 3, got {:?}", errs);

    // Error on user line 3 in GLSL
    let bad_glsl = "float height(Coords c) {\n    float a = c.r;\n    return a + nonexistent_sym;\n}\n";
    let errs = gpu_func::check(FuncMode::Glsl, bad_glsl, &[]).unwrap_err();
    assert!(!errs.is_empty());
    assert_eq!(errs[0].line, 3, "expected GLSL error on user line 3, got {:?}", errs);
}

#[test]
fn test_tiling_and_cancel_cpu() {
    let spec_tile = make_grid(33, 33, true, true, 1);
    let token = CancelToken::new(None);
    let data = eval_simple_grid("x + 0.1 * tile_ix", &[], &[], &spec_tile, &token, None, 0.0).unwrap();
    let st = grid_stats(&spec_tile, &data);
    assert!(st.count > 0 && st.nan_count == 0);
    assert!(st.min.unwrap() < st.max.unwrap());

    // Cancel flag stops evaluation
    let flag = AtomicBool::new(true);
    let cancelled_token = CancelToken::new(Some(&flag));
    let res = eval_simple_grid("cos(10*r)", &[], &[], &spec_tile, &cancelled_token, None, 0.0);
    assert_eq!(res.unwrap_err(), EvalError::Cancelled);
}

#[test]
fn test_cpu_vs_gpu_parity_wgsl_and_glsl() {
    let Ok(gpu) = GpuContext::new_native() else {
        eprintln!("skipping GPU parity test: no GPU adapter");
        return;
    };

    let pnames = vec!["freq".to_string(), "mix_k".to_string()];
    let pvals = vec![5.0, 0.35];
    let expr = "0.3*cos(freq*r + theta) + 0.25*noise2(3*x, 3*y) + 0.2*simplex(2*x, 2*y) + 0.15*fbm(2*x, 2*y, 4) + 0.1*voronoi(3*x, 3*y) + (r < 0.8 ? mix_k * (x % 0.5) : -0.1 * (y^2))";

    let wgsl = gpu_func::convert(expr, FuncMode::Simple, FuncMode::Wgsl, &pnames);
    assert!(wgsl.ok, "Simple->WGSL: {:?}", wgsl.error);
    let glsl = gpu_func::convert(expr, FuncMode::Simple, FuncMode::Glsl, &pnames);
    assert!(glsl.ok, "Simple->GLSL: {:?}", glsl.error);

    for &(tile, mirror, ss) in &[(false, false, 1u32), (true, true, 2u32)] {
        let spec = make_grid(48, 48, tile, mirror, ss);
        let token = CancelToken::new(None);
        let cpu = eval_simple_grid(expr, &pnames, &pvals, &spec, &token, None, 0.0).unwrap();
        let (gpu_w, _iw) = gpu
            .func_eval_grid(FuncMode::Wgsl, &wgsl.code, &pnames, &pvals, &spec, None, None, 0.0)
            .expect("WGSL eval failed");
        let (gpu_g, _ig) = gpu
            .func_eval_grid(FuncMode::Glsl, &glsl.code, &pnames, &pvals, &spec, None, None, 0.0)
            .expect("GLSL eval failed");

        let max_diff_w = cpu
            .iter()
            .zip(gpu_w.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_g = cpu
            .iter()
            .zip(gpu_g.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_diff_w < 2e-4,
            "CPU vs WGSL max diff too large ({max_diff_w}) for tile={tile} mirror={mirror} ss={ss}"
        );
        assert!(
            max_diff_g < 2e-4,
            "CPU vs GLSL max diff too large ({max_diff_g}) for tile={tile} mirror={mirror} ss={ss}"
        );
    }

    // Multi-chunk grid (> 64*64 probe cells) to exercise chunked dispatch
    let spec_big = make_grid(128, 128, false, false, 1);
    let token = CancelToken::new(None);
    let cpu_big = eval_simple_grid("0.5 + 0.5*cos(8*r)", &[], &[], &spec_big, &token, None, 0.0).unwrap();
    let (gpu_big, info) = gpu
        .func_eval_grid(
            FuncMode::Wgsl,
            "fn height(c: Coords) -> f32 { return 0.5 + 0.5 * cos(8.0 * c.r); }",
            &[],
            &[],
            &spec_big,
            None,
            None,
            0.0,
        )
        .expect("chunked GPU eval failed");
    assert!(info.chunks >= 2, "expected >=2 chunks (probe + rest), got {}", info.chunks);
    let max_diff = cpu_big
        .iter()
        .zip(gpu_big.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "chunked max diff {max_diff}");
}

#[test]
fn test_base_z_and_z_mm_cpu_wgsl_glsl() {
    let Ok(gpu) = GpuContext::new_native() else {
        eprintln!("skipping GPU base_z test: no GPU adapter");
        return;
    };

    // Multi-chunk grid (> 64*64) to exercise chunked base_z slicing on GPU too
    let spec = make_grid(96, 96, false, false, 2);
    let total = spec.nx * spec.ny;
    let base_z: Vec<f32> = (0..total)
        .map(|idx| {
            let i = idx % spec.nx;
            let j = idx / spec.nx;
            ((i as f32 / spec.nx as f32) * 0.6 + (j as f32 / spec.ny as f32) * 0.4).clamp(0.0, 1.0)
        })
        .collect();
    let depth_mm = 0.85_f32;

    let expr = "0.4 * z + 0.3 * z_mm + 0.2 * sin(6 * r) * smoothstep(0.1, 0.7, z)";
    let wgsl = gpu_func::convert(expr, FuncMode::Simple, FuncMode::Wgsl, &[]);
    assert!(wgsl.ok, "Simple->WGSL with z/z_mm failed: {:?}", wgsl.error);
    let glsl = gpu_func::convert(expr, FuncMode::Simple, FuncMode::Glsl, &[]);
    assert!(glsl.ok, "Simple->GLSL with z/z_mm failed: {:?}", glsl.error);

    let token = CancelToken::new(None);
    let cpu = eval_simple_grid(expr, &[], &[], &spec, &token, Some(&base_z), depth_mm).unwrap();
    let (gpu_w, info_w) = gpu
        .func_eval_grid(FuncMode::Wgsl, &wgsl.code, &[], &[], &spec, None, Some(&base_z), depth_mm)
        .expect("WGSL base_z eval failed");
    let (gpu_g, _info_g) = gpu
        .func_eval_grid(FuncMode::Glsl, &glsl.code, &[], &[], &spec, None, Some(&base_z), depth_mm)
        .expect("GLSL base_z eval failed");

    assert!(info_w.chunks >= 2, "expected >=2 chunks for 96x96 grid");
    let max_diff_w = cpu
        .iter()
        .zip(gpu_w.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_diff_g = cpu
        .iter()
        .zip(gpu_g.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff_w < 1e-4, "CPU vs WGSL base_z max diff {max_diff_w}");
    assert!(max_diff_g < 1e-4, "CPU vs GLSL base_z max diff {max_diff_g}");

    // When base_z is None, c.z and c.z_mm must be 0.0 on CPU, WGSL, and GLSL
    let spec_sm = make_grid(16, 16, false, false, 1);
    let cpu_none = eval_simple_grid("z + z_mm + 0.25", &[], &[], &spec_sm, &token, None, depth_mm).unwrap();
    let (wgsl_none, _) = gpu
        .func_eval_grid(
            FuncMode::Wgsl,
            "fn height(c: Coords) -> f32 { return c.z + c.z_mm + 0.25; }",
            &[],
            &[],
            &spec_sm,
            None,
            None,
            depth_mm,
        )
        .unwrap();
    let (glsl_none, _) = gpu
        .func_eval_grid(
            FuncMode::Glsl,
            "float height(Coords c) { return c.z + c.z_mm + 0.25; }",
            &[],
            &[],
            &spec_sm,
            None,
            None,
            depth_mm,
        )
        .unwrap();
    for i in 0..cpu_none.len() {
        assert!((cpu_none[i] - 0.25).abs() < 1e-6);
        assert!((wgsl_none[i] - 0.25).abs() < 1e-6);
        assert!((glsl_none[i] - 0.25).abs() < 1e-6);
    }
}
