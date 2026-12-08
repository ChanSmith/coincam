use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use coincam_core::autolevel::{
    build_z_probe_gcode_lines, compute_inscribed_g32, compute_z_probe_xy,
    generate_circular_probe_gcode, generate_circular_probe_xy, parse_probe_log,
    warp_toolpath_moves, ThinPlateSplineSurface,
};
use coincam_core::gcode::export_side_gcode;
use coincam_core::geometry::{
    build_target_surface_z, compute_effective_grid_resolution, create_coin_grid,
    encode_grid_f32_b64, gaussian_filter_2d, generate_procedural_coin_relief,
    mesh_to_normalized_relief, parse_mesh_bytes, rasterize_triangles_max_z, summarize_mesh_bounds,
    MAX_GRID_SIDE,
};
use coincam_core::kernels::{
    build_tool_kernel, compute_surface_contact_z, compute_surface_contact_z_with_accel,
    compute_tool_achievable_surface, compute_tool_achievable_surface_with_accel,
    evaluate_tool_profile_r, extract_tool_profile_params, max_stock_removal_for_segments,
    max_z_along_link, stamp_toolpath_into_stock, stamp_toolpath_into_stock_with_accel,
    ComputeAccelerator, CpuAccelerator, ToolProfileParams,
};
use coincam_core::models::{
    default_coin_project, default_makera_tools, resolve_cut_direction, resolve_radial_direction,
    AutoLevelConfig, AutoLevelMode, BlankSetup, ChainRole, CoinProject, MoveKind, OperationParams,
    OperationResult, OperationStats, ProbePointMeasurement, SideReliefSetup,
    ToolCategory, ToolDefinition, ToolType, ToolpathMove,
};

#[test]
fn test_models_json_roundtrip_and_defaults() {
    let proj = default_coin_project();
    assert_eq!(proj.tools.len(), 20);
    assert_eq!(proj.tools[0].id, "t1_flat_3175");
    assert_eq!(proj.tools[17].id, "t18_chamfer_010_90deg");
    assert_eq!(proj.tools[17].category, Some(ToolCategory::Chamfer));
    assert_eq!(proj.operations_obverse.len(), 5);
    assert_eq!(proj.operations_reverse.len(), 5);
    assert_eq!(proj.operations_obverse[0].tool_id, "t1_flat_3175");
    assert_eq!(proj.operations_obverse[1].tool_id, "t1_flat_3175");
    assert_eq!(proj.operations_obverse[2].tool_id, "t12_ball_200");
    assert_eq!(proj.operations_obverse[3].tool_id, "t14_vbit_010_60deg");

    let json = serde_json::to_string_pretty(&proj).expect("serialize CoinProject");
    let decoded: CoinProject = serde_json::from_str(&json).expect("deserialize CoinProject");
    assert_eq!(proj, decoded);

    // Verify exact Python CoinCAM schema payload deserialization with optional fields
    let py_json = r#"{
        "name": "Test Medallion",
        "sync_common_relief": false,
        "sync_operations": true,
        "min_thickness_warn": 0.25,
        "blank": {
            "diameter": 38.0,
            "thickness": 3.2,
            "rim_margin": 0.5,
            "grid_resolution": 0.02,
            "two_sided": true,
            "flip_axis": "X",
            "material_preset": "copper",
            "safe_z": 6.0,
            "skim_clearance": 0.8,
            "default_cut_direction": "reverse",
            "default_radial_direction": "outside_in"
        },
        "operations_obverse": [
            {
                "id": "obv_custom",
                "name": "Custom V-Bit Finish",
                "enabled": true,
                "tool_id": "t5_vbit_020_30deg",
                "strategy": "spiral_finish",
                "finish_unreachable_regions": false,
                "chamfer_rim_to_edge": true,
                "area_mask_enabled": true,
                "area_mask_r_min": 2.0,
                "area_mask_r_max": 15.0,
                "area_mask_angle_min_deg": 0.0,
                "area_mask_angle_max_deg": 180.0,
                "cut_direction": "default",
                "radial_direction": "default"
            }
        ]
    }"#;
    let parsed: CoinProject = serde_json::from_str(py_json).expect("parse python schema");
    assert_eq!(parsed.blank.diameter, 38.0);
    assert_eq!(parsed.blank.flip_axis, "X");
    let op = &parsed.operations_obverse[0];
    assert!(!op.finish_unreachable_regions);
    assert!(op.chamfer_rim_to_edge);
    assert!(op.area_mask_enabled);
    assert_eq!(op.area_mask_r_min, Some(2.0));
    assert_eq!(op.area_mask_r_max, Some(15.0));
    assert_eq!(resolve_cut_direction(op, Some(&parsed.blank)), "reverse");
    assert_eq!(resolve_radial_direction(op, Some(&parsed.blank)), "outside_in");

    // Legacy spiral_outside_in fallback when radial_direction is default
    let mut op_legacy = OperationParams::default();
    op_legacy.spiral_outside_in = true;
    assert_eq!(resolve_radial_direction(&op_legacy, None), "outside_in");
}

fn naive_contact_z(
    heightfield: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
) -> Vec<f32> {
    let mut out = vec![-1e9_f32; ny * nx];
    let ny_i = ny as i32;
    let nx_i = nx as i32;
    for i in 0..ny {
        for j in 0..nx {
            let mut best = -1e9_f32;
            for k in 0..di.len() {
                let ii = (i as i32 + di[k]).clamp(0, ny_i - 1) as usize;
                let jj = (j as i32 + dj[k]).clamp(0, nx_i - 1) as usize;
                let val = heightfield[ii * nx + jj] - dz[k];
                if val > best {
                    best = val;
                }
            }
            out[i * nx + j] = best;
        }
    }
    out
}

#[test]
fn test_kernels_contact_z_and_achievable_surface_exact_parity() {
    let ny = 48usize;
    let nx = 52usize;
    let dx = 0.08;
    let mut hf = vec![0.0_f32; ny * nx];
    for i in 0..ny {
        for j in 0..nx {
            let x = (j as f64 - 25.0) * dx;
            let y = (i as f64 - 23.0) * dx;
            let r = x.hypot(y);
            let mut z = -0.8 + 0.5 * (-0.4 * r * r).exp() + 0.15 * (2.5 * x).sin() * (2.5 * y).cos();
            if r > 1.6 {
                z = 0.0; // sharp rim step
            }
            hf[i * nx + j] = z as f32;
        }
    }

    let tools = default_makera_tools();
    // Test all 4 tool types: flat (T2), ball (T3), v_engrave (T5), tapered_ball (T6)
    let test_ids = [
        "t2_flat_150",
        "t3_ball_100",
        "t5_vbit_020_30deg",
        "t6_taper_ball_025r",
    ];

    for tid in test_ids {
        let tool = tools.iter().find(|t| t.id == tid).unwrap();
        let kernel = build_tool_kernel(tool, dx, 0.0, 1.5, false);
        assert!(
            kernel.di.len() >= 36,
            "expected large kernel (>=36) for {tid}, got {}",
            kernel.di.len()
        );

        let fast = compute_surface_contact_z(&hf, ny, nx, &kernel.di, &kernel.dj, &kernel.dz);
        let brute = naive_contact_z(&hf, ny, nx, &kernel.di, &kernel.dj, &kernel.dz);

        let max_err = fast
            .iter()
            .zip(brute.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-6,
            "contact_z mismatch for {tid}: max_err={max_err}"
        );

        // Achievable surface (morphological erosion dual) must never gouge below hf!
        let achievable = compute_tool_achievable_surface(&fast, ny, nx, &kernel);
        for idx in 0..hf.len() {
            assert!(
                achievable[idx] >= hf[idx] - 1e-5,
                "gouge detected for {tid} at idx={idx}: achievable={} < target={}",
                achievable[idx],
                hf[idx]
            );
            assert!(
                achievable[idx] <= fast[idx] + 1e-5,
                "achievable > z_cl for {tid}"
            );
        }
    }

    // Check evaluate_tool_profile_r monotonically non-decreasing inside shank and +inf outside
    let vbit = tools.iter().find(|t| t.id == "t5_vbit_020_30deg").unwrap();
    let rs = [0.0_f32, 0.05, 0.10, 0.50, 1.0, 2.0];
    let prof = evaluate_tool_profile_r(&rs, vbit);
    assert_eq!(prof[0], 0.0);
    assert_eq!(prof[1], 0.0);
    assert!(prof[2].abs() < 1e-6, "prof[2]={}", prof[2]);
    assert!(prof[3] > 0.0 && prof[4] > prof[3]);
    assert!(prof[5].is_infinite());
}

#[test]
fn test_stamp_toolpath_and_accelerator_fallback() {
    let ny = 81usize;
    let nx = 81usize;
    let dx = 0.05;
    let x0 = -2.0;
    let y0 = -2.0;

    let ball = ToolDefinition {
        id: "ball1".to_string(),
        name: "1mm Ball".to_string(),
        tool_number: 3,
        tool_type: ToolType::Ball,
        category: Some(ToolCategory::BallNose),
        diameter: 1.0,
        tip_diameter: 0.0,
        included_angle_deg: 30.0,
        flute_length: 4.0,
        flutes: 2,
        default_rpm: 12000,
        default_feed_xy: 300.0,
        default_feed_z: 100.0,
        default_stepdown: 0.1,
        default_stepover: 0.1,
        spring_loaded: false,
        material_presets: Default::default(),
    };
    let params = extract_tool_profile_params(&ball, 0.0);

    // 1. Small batch (serial path): horizontal constant-Z cut from (-1, 0, -0.5) to (1, 0, -0.5)
    let mut stock_serial = vec![0.0_f32; ny * nx];
    let segs_small = [[-1.0_f32, 0.0, -0.5, 1.0, 0.0, -0.5]];
    let max_rem = max_stock_removal_for_segments(
        &stock_serial,
        ny,
        nx,
        &segs_small,
        x0,
        y0,
        dx,
        &params,
    );
    assert!((max_rem - 0.5).abs() < 1e-4, "max_rem={max_rem}");

    stamp_toolpath_into_stock(&mut stock_serial, ny, nx, &segs_small, x0, y0, dx, &params);
    // Center (0, 0) -> i=40, j=40 should be exactly -0.5
    assert!((stock_serial[40 * nx + 40] - (-0.5)).abs() < 1e-5);
    // Offset y = 0.3 (i=46, j=40): ball R=0.5 -> dz = 0.5 - sqrt(0.25 - 0.09) = 0.1 -> z = -0.4
    assert!((stock_serial[46 * nx + 40] - (-0.4)).abs() < 1e-4);
    // Outside radius y = 0.6 (i=52, j=40): untouched 0.0
    assert!((stock_serial[52 * nx + 40]).abs() < 1e-6);

    // 2. Large batch (>64 segments -> strip-binned parallel path): subdivide same segment into 80 pieces
    let mut stock_binned = vec![0.0_f32; ny * nx];
    let mut segs_large = Vec::new();
    let n_sub = 80;
    for k in 0..n_sub {
        let xa = -1.0 + 2.0 * (k as f32) / (n_sub as f32);
        let xb = -1.0 + 2.0 * ((k + 1) as f32) / (n_sub as f32);
        segs_large.push([xa, 0.0, -0.5, xb, 0.0, -0.5]);
    }
    stamp_toolpath_into_stock(&mut stock_binned, ny, nx, &segs_large, x0, y0, dx, &params);

    let max_diff = stock_serial
        .iter()
        .zip(stock_binned.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff < 1e-5, "serial vs binned diff={max_diff}");

    // 3. Test max_z_along_link
    let mut ridge = vec![-1.0_f32; ny * nx];
    for i in 0..ny {
        ridge[i * nx + 40] = -0.1; // vertical ridge at x=0
    }
    let peak = max_z_along_link(&ridge, ny, nx, -1.0, 0.0, 1.0, 0.0, x0, y0, dx);
    assert!((peak - (-0.1)).abs() < 1e-4, "peak={peak}");

    // 4. Test ComputeAccelerator trait with CpuAccelerator and a Noop fallback accelerator
    struct FallbackAccel;
    impl ComputeAccelerator for FallbackAccel {
        fn name(&self) -> &str {
            "noop-fallback"
        }
        fn contact_z(&self, _: &[f32], _: usize, _: usize, _: &[i32], _: &[i32], _: &[f32]) -> Option<Vec<f32>> {
            None
        }
        fn stamp_stock(&self, _: &mut [f32], _: usize, _: usize, _: &[[f32; 6]], _: f64, _: f64, _: f64, _: &ToolProfileParams) -> bool {
            false
        }
    }
    let cpu = CpuAccelerator;
    let fb = FallbackAccel;
    let kernel = build_tool_kernel(&ball, dx, 0.0, 1.0, false);
    let c1 = compute_surface_contact_z_with_accel(&stock_serial, ny, nx, &kernel.di, &kernel.dj, &kernel.dz, Some(&cpu));
    let c2 = compute_surface_contact_z_with_accel(&stock_serial, ny, nx, &kernel.di, &kernel.dj, &kernel.dz, Some(&fb));
    assert_eq!(c1, c2);
    let a1 = compute_tool_achievable_surface_with_accel(&c1, ny, nx, &kernel, Some(&cpu));
    let a2 = compute_tool_achievable_surface_with_accel(&c1, ny, nx, &kernel, Some(&fb));
    assert_eq!(a1, a2);
    let mut stock_fb = vec![0.0_f32; ny * nx];
    stamp_toolpath_into_stock_with_accel(&mut stock_fb, ny, nx, &segs_small, x0, y0, dx, &params, Some(&fb));
    assert_eq!(stock_fb, stock_serial);
}

fn make_binary_stl(tris: &[[[f32; 3]; 3]]) -> Vec<u8> {
    let mut buf = vec![0u8; 80];
    buf.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for tri in tris {
        // normal (0, 0, 1)
        buf.extend_from_slice(&0.0_f32.to_le_bytes());
        buf.extend_from_slice(&0.0_f32.to_le_bytes());
        buf.extend_from_slice(&1.0_f32.to_le_bytes());
        for v in tri {
            for &c in v {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        buf.extend_from_slice(&0u16.to_le_bytes());
    }
    buf
}

#[test]
fn test_geometry_stl_obj_rasterize_procedural_and_encode() {
    // Grid resolution clamping (MAX_GRID_SIDE = 16001 -> ~0.002626 mm for 40mm blank)
    assert_eq!(MAX_GRID_SIDE, 16001);
    let eff = compute_effective_grid_resolution(40.0, 0.0001, MAX_GRID_SIDE);
    assert!(eff > 0.0025 && eff < 0.003);

    let blank = BlankSetup {
        diameter: 20.0,
        thickness: 3.0,
        rim_margin: 0.5,
        grid_resolution: 0.25,
        ..BlankSetup::default()
    };
    let grid = create_coin_grid(&blank, MAX_GRID_SIDE);
    assert_eq!(grid.nx, grid.ny);
    let (ci, cj) = grid.xy_to_ij(0.0, 0.0);
    assert_eq!(ci as usize, grid.ny / 2);
    assert_eq!(cj as usize, grid.nx / 2);

    // Binary STL: 4-triangle pyramid centered at (0,0) spanning [-10, 10] with peak Z=5
    let pyramid = [
        [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 0.0, 5.0]],
        [[10.0, -10.0, 0.0], [10.0, 10.0, 0.0], [0.0, 0.0, 5.0]],
        [[10.0, 10.0, 0.0], [-10.0, 10.0, 0.0], [0.0, 0.0, 5.0]],
        [[-10.0, 10.0, 0.0], [-10.0, -10.0, 0.0], [0.0, 0.0, 5.0]],
    ];
    let stl_bytes = make_binary_stl(&pyramid);
    let parsed_bin = parse_mesh_bytes(&stl_bytes, "pyramid.stl").expect("parse binary stl");
    assert_eq!(parsed_bin.len(), 4);
    assert!(summarize_mesh_bounds(&parsed_bin).contains("20.0×20.0×5.0mm"));

    // ASCII STL
    let ascii_stl = b"solid tri\nfacet normal 0 0 1\nouter loop\nvertex -5 -5 0\nvertex 5 -5 0\nvertex 0 5 2\nendloop\nendfacet\nendsolid tri\n";
    let parsed_ascii = parse_mesh_bytes(ascii_stl, "tri.stl").expect("parse ascii stl");
    assert_eq!(parsed_ascii.len(), 1);

    // OBJ with quad fan
    let obj_bytes = b"v -5 -5 0\nv 5 -5 0\nv 5 5 1\nv -5 5 1\nf 1 2 3 4\n";
    let parsed_obj = parse_mesh_bytes(obj_bytes, "quad.obj").expect("parse obj");
    assert_eq!(parsed_obj.len(), 2);

    // Rasterize pyramid onto grid
    let setup = SideReliefSetup {
        add_coin_rim: true,
        rim_width: 1.5,
        relief_depth: 1.0,
        face_depth: 0.2,
        top_offset: 0.1,
        smoothing_sigma: 0.5,
        ..SideReliefSetup::default()
    };
    let norm = mesh_to_normalized_relief(&parsed_bin, &grid, &setup, "obverse", "Y", false);
    let center_idx = (grid.ny / 2) * grid.nx + (grid.nx / 2);
    assert!(norm[center_idx] > 0.95, "pyramid center should be near 1.0, got {}", norm[center_idx]);

    // Direct rasterizer test
    let zbuf = rasterize_triangles_max_z(
        &parsed_bin,
        grid.xs[0] as f64,
        grid.ys[0] as f64,
        grid.dx,
        grid.nx,
        grid.ny,
        -100.0,
    );
    assert!((zbuf[center_idx] - 5.0).abs() < 1e-3);

    // Procedural relief (obverse + reverse)
    let obv = generate_procedural_coin_relief(&grid, "obverse", "Y", Some(&setup));
    let rev = generate_procedural_coin_relief(&grid, "reverse", "Y", Some(&setup));
    assert!(obv.iter().copied().fold(0.0_f32, f32::max) > 0.8);
    assert!(rev.iter().copied().fold(0.0_f32, f32::max) > 0.6);

    // Gaussian filter preserves constant field
    let const_field = vec![0.42_f32; 25 * 25];
    let blurred = gaussian_filter_2d(&const_field, 25, 25, 1.2);
    for &v in &blurred {
        assert!((v - 0.42).abs() < 1e-5);
    }

    // Target surface Z
    let target_z = build_target_surface_z(&obv, &grid, &setup);
    // Outside cut_mask must be 0.0; rim must be at -face_depth = -0.2
    assert_eq!(target_z[0], 0.0);
    let r_cut = grid.cut_radius();
    let (ri, rj) = grid.xy_to_ij(r_cut - 0.5, 0.0);
    let rim_z = target_z[(ri as usize) * grid.nx + (rj as usize)];
    assert!((rim_z - (-0.2)).abs() < 1e-4, "rim_z={rim_z}");

    // Base64 grid encoding
    let (b64, w, h) = encode_grid_f32_b64(&target_z, grid.ny, grid.nx, 385);
    assert_eq!(w, grid.nx.min(385));
    assert_eq!(h, grid.ny.min(385));
    let raw = BASE64_STANDARD.decode(&b64).expect("decode b64");
    assert_eq!(raw.len(), w * h * 4);
}

#[test]
fn test_autolevel_g32_probe_parse_tps_and_warp() {
    let mut cfg = AutoLevelConfig::default();
    assert_eq!(cfg.mode, AutoLevelMode::None);
    cfg.mode = AutoLevelMode::InscribedG32;
    let g32 = compute_inscribed_g32(40.0, &cfg);
    assert!(g32.gcode_command.starts_with("G32 R1 X-13.081 Y-13.081"));
    assert_eq!(g32.probe_points_xy.len(), 25);
    for (x, y) in &g32.probe_points_xy {
        assert!(x.hypot(*y) <= g32.safe_radius + 1e-3);
    }

    let circ = generate_circular_probe_xy(40.0, &cfg);
    assert_eq!(circ[0], (0.0, 0.0));
    assert!(circ.len() > 10);
    let probe_nc = generate_circular_probe_gcode(40.0, &cfg, "obverse");
    assert!(probe_nc.contains("G38.2 Z-3.000"));

    let blank = BlankSetup::default();
    let side_setup = SideReliefSetup::default();
    assert_eq!(compute_z_probe_xy(&blank, Some(&side_setup), &cfg), (0.0, 0.0));
    let mut cfg_rim = cfg.clone();
    cfg_rim.z_probe_location = "rim".to_string();
    let (rx, ry) = compute_z_probe_xy(&blank, Some(&side_setup), &cfg_rim);
    assert!(rx > 15.0 && rx < 20.0 && ry == 0.0);

    let (z_lines, summary) = build_z_probe_gcode_lines(&blank, Some(&side_setup), &cfg);
    assert!(summary.contains("Center"));
    assert!(z_lines.iter().any(|l| l.contains("G10 L20 P1 Z0.0000")));
    assert!(z_lines
        .iter()
        .any(|l| l.contains("Keep Z-probe attached")));

    // Parse [PRB:...] log with MPos offset & one failed probe (:0)
    let log = "[PRB:100.0,200.0,-10.000:1]\n[PRB:110.0,200.0,-9.950:1]\n[PRB:105.0,205.0,-9.900:0]\n[PRB:100.0,210.0,-10.050:1]\n[PRB:90.0,200.0,-10.050:1]\n";
    let parsed = parse_probe_log(log, None).expect("parse PRB");
    assert_eq!(parsed.len(), 4);
    assert_eq!(parsed[0].x, 0.0);
    assert_eq!(parsed[0].y, 0.0);
    assert_eq!(parsed[0].z, Some(0.0));
    assert!((parsed[1].z.unwrap() - 0.05).abs() < 1e-5);

    // TPS exact tilted plane reproduction
    let plane_pts: Vec<ProbePointMeasurement> = circ
        .iter()
        .map(|&(x, y)| ProbePointMeasurement {
            x,
            y,
            z: Some(0.015 * x - 0.01 * y + 0.04),
        })
        .collect();
    let tps = ThinPlateSplineSurface::new(&plane_pts, 1e-7);
    assert_eq!(tps.mode, "tps");
    for &(tx, ty) in &[(0.0, 0.0), (5.5, -3.2), (-11.0, 7.4), (12.0, 12.0)] {
        let expected = 0.015 * tx - 0.01 * ty + 0.04;
        let got = tps.evaluate_point(tx, ty);
        assert!(
            (got - expected).abs() < 1e-4,
            "TPS plane error at ({tx},{ty}): got={got}, expected={expected}"
        );
    }

    // Warp toolpath moves (subdivision of long cut)
    let moves = vec![
        ToolpathMove::new(MoveKind::Rapid, 0.0, 0.0, 5.0, ChainRole::Finish),
        ToolpathMove::new(MoveKind::Plunge, 0.0, 0.0, -0.5, ChainRole::Finish),
        ToolpathMove::new(MoveKind::Cut, 2.0, 0.0, -0.5, ChainRole::Finish),
    ];
    let warped = warp_toolpath_moves(&moves, &tps, 0.5, 3.5);
    assert_eq!(warped.len(), 2 + 4); // 2.0mm / 0.5mm = 4 cut sub-segments
    let last = warped.last().unwrap();
    let expected_z = -0.5 + tps.evaluate_point(2.0, 0.0);
    assert!((last.z - expected_z).abs() < 1e-4);
}

#[test]
fn test_gcode_export_mkr_rim_zero_selected_ops_and_separate_files() {
    let mut proj = default_coin_project();
    proj.obverse.face_depth = 0.25;
    proj.autolevel.mode = AutoLevelMode::InscribedG32;
    proj.post.include_thumbnail = true;

    let res_face = OperationResult {
        op_id: "obv_op0_face".to_string(),
        moves: vec![
            ToolpathMove::new(MoveKind::Rapid, 0.0, 0.0, 5.0, ChainRole::Face),
            ToolpathMove::new(MoveKind::Plunge, 0.0, 0.0, -0.25, ChainRole::Face),
            ToolpathMove::new(MoveKind::Cut, 10.0, 0.0, -0.25, ChainRole::Face),
        ],
        stats: OperationStats {
            estimated_time_sec: 30.0,
            ..OperationStats::default()
        },
        stock_after: Vec::new(),
        rest_thickness: Vec::new(),
        grid_nx: 0,
        grid_ny: 0,
    };

    let res_finish = OperationResult {
        op_id: "obv_op2_finish".to_string(),
        moves: vec![
            ToolpathMove::new(MoveKind::Rapid, 1.0, 0.0, 5.0, ChainRole::Finish),
            ToolpathMove::new(MoveKind::Plunge, 1.0, 0.0, -1.0, ChainRole::Finish),
            ToolpathMove::new(MoveKind::Cut, 2.0, 0.0, -1.0, ChainRole::Finish),
        ],
        stats: OperationStats {
            estimated_time_sec: 120.5,
            ..OperationStats::default()
        },
        stock_after: Vec::new(),
        rest_thickness: Vec::new(),
        grid_nx: 0,
        grid_ny: 0,
    };

    // 1. Combined M6 export with zero_at_post_facing_rim=false
    let files_nom = export_side_gcode(
        &proj,
        "obverse",
        &[res_face.clone(), res_finish.clone()],
        Some("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"),
        None,
        false,
        0.0,
        false,
    );
    assert_eq!(files_nom.len(), 1);
    let nc_nom = &files_nom[0].content;
    assert!(nc_nom.contains(";@MKR|BEGIN"));
    assert!(nc_nom.contains(";@MKR|MACHINE|id=Z1|name=Makera Z1"));
    assert!(nc_nom.contains(";@MKR|END"));
    assert!(nc_nom.contains("G1 Z-1.0000"));
    assert!(!nc_nom.contains("obv_op0_face")); // disabled by default when selected_op_ids=None
    assert!(nc_nom.contains(";(thumbnail_image_begin)"));
    assert!(nc_nom.contains(";(thumbnail_image_end)"));

    // 2. zero_at_post_facing_rim=true shifts Z by +face_depth (+0.25mm -> -1.0 becomes -0.75)
    let files_rim = export_side_gcode(
        &proj,
        "obverse",
        &[res_face.clone(), res_finish.clone()],
        None,
        None,
        true,
        0.0,
        false,
    );
    assert_eq!(files_rim.len(), 1);
    assert!(files_rim[0].content.contains("G1 Z-0.7500"));
    assert!(files_rim[0]
        .content
        .contains("Post-Facing Rim Top (Z=0 shifted +0.2500mm"));
    assert!(files_rim[0]
        .auto_level_summary
        .contains("Z=0 at Post-Facing Rim (+0.2500mm)"));

    // 2b. skip_tool_change=true on single-tool export suppresses M6 while keeping G53 safe entry
    let files_skip = export_side_gcode(
        &proj,
        "obverse",
        &[res_finish.clone()],
        None,
        None,
        false,
        0.0,
        true,
    );
    assert_eq!(files_skip.len(), 1);
    assert!(!files_skip[0]
        .content
        .lines()
        .any(|l| !l.trim_start().starts_with(';') && l.contains("M6")));
    assert!(files_skip[0]
        .content
        .contains("; M6 SKIPPED (Tool already loaded & Z-calibrated)"));
    assert!(files_skip[0].content.contains("G53 G0 Z-1.0000"));

    // 3. selected_op_ids explicitly includes disabled face op + separate_files mode
    proj.post.tool_change_mode = "separate_files".to_string();
    let sel = vec!["obv_op0_face".to_string(), "obv_op2_finish".to_string()];
    let files_sep = export_side_gcode(
        &proj,
        "obverse",
        &[res_face, res_finish],
        None,
        Some(&sel),
        false,
        0.0,
        false,
    );
    assert_eq!(files_sep.len(), 2);
    assert!(files_sep[0].content.contains("G32 R1"));
    assert!(files_sep[1]
        .content
        .contains("Retaining active G32 leveling mesh from Operation 1"));
}
