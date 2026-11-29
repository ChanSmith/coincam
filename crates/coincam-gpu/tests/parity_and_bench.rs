use std::time::Instant;

use coincam_gpu::{
    GpuContext, TOOL_CODE_BALL, TOOL_CODE_FLAT, TOOL_CODE_TAPERED_BALL, TOOL_CODE_V_ENGRAVE,
};

// =============================================================================
// Synthetic Heightfield & Tool Kernel Builders (for deterministic testing)
// =============================================================================

fn make_synthetic_relief(ny: usize, nx: usize) -> Vec<f32> {
    let mut h = vec![0.0f32; ny * nx];
    let cy = 0.5 * (ny as f32 - 1.0);
    let cx = 0.5 * (nx as f32 - 1.0);
    let r_max = 0.45 * (ny.min(nx) as f32);
    for i in 0..ny {
        let dy = i as f32 - cy;
        for j in 0..nx {
            let dx = j as f32 - cx;
            let r = (dx * dx + dy * dy).sqrt();
            if r <= r_max {
                let norm_r = r / r_max;
                let wave = 0.45 * (dx * 0.08).sin() * (dy * 0.07).cos()
                    + 0.25 * ((dx + dy) * 0.13).sin()
                    + 0.30 * (1.0 - norm_r * norm_r);
                let rim = if norm_r > 0.90 { 0.8 } else { 0.0 };
                h[i * nx + j] = -2.0 + wave + rim;
            } else {
                h[i * nx + j] = -3.0;
            }
        }
    }
    h
}

/// Build a discrete tool kernel `(di, dj, dz)` with pixel radius `r_px`.
fn build_kernel(
    tool_code: i32,
    r_px: i32,
    dx: f32,
    r_tip: f32,
    half_ang_rad: f32,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let r_shank = (r_px as f32) * dx;
    let mut di = Vec::new();
    let mut dj = Vec::new();
    let mut dz = Vec::new();
    for oi in -r_px..=r_px {
        for oj in -r_px..=r_px {
            let r = (((oi * oi + oj * oj) as f32).sqrt()) * dx;
            if r <= r_shank + 1e-6 {
                let z = match tool_code {
                    TOOL_CODE_FLAT => 0.0,
                    TOOL_CODE_BALL => {
                        let rem = (r_shank * r_shank - r * r).max(0.0);
                        r_shank - rem.sqrt()
                    }
                    TOOL_CODE_V_ENGRAVE => {
                        if r <= r_tip {
                            0.0
                        } else {
                            (r - r_tip) / half_ang_rad.tan()
                        }
                    }
                    _ => 0.0,
                };
                di.push(oi);
                dj.push(oj);
                dz.push(z);
            }
        }
    }
    (di, dj, dz)
}

// =============================================================================
// Exact CPU Reference Implementations
// =============================================================================

fn cpu_contact_z(
    h: &[f32],
    ny: usize,
    nx: usize,
    di: &[i32],
    dj: &[i32],
    dz: &[f32],
    is_erosion: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; ny * nx];
    let ny_i = ny as i32;
    let nx_i = nx as i32;
    for i in 0..ny {
        for j in 0..nx {
            if !is_erosion {
                let mut best = -1e9f32;
                for k in 0..di.len() {
                    let ii = (i as i32 + di[k]).clamp(0, ny_i - 1) as usize;
                    let jj = (j as i32 + dj[k]).clamp(0, nx_i - 1) as usize;
                    let v = h[ii * nx + jj] - dz[k];
                    if v > best {
                        best = v;
                    }
                }
                out[i * nx + j] = best;
            } else {
                let mut best = 1e9f32;
                for k in 0..di.len() {
                    let ii = (i as i32 - di[k]).clamp(0, ny_i - 1) as usize;
                    let jj = (j as i32 - dj[k]).clamp(0, nx_i - 1) as usize;
                    let v = h[ii * nx + jj] + dz[k];
                    if v < best {
                        best = v;
                    }
                }
                out[i * nx + j] = best;
            }
        }
    }
    out
}

fn cpu_eval_tool_profile(
    r: f64,
    tool_code: i32,
    r_shank: f64,
    r_tip: f64,
    half_ang_rad: f64,
) -> f64 {
    if r > r_shank + 1e-6 {
        return 1e9;
    }
    let rc = r.clamp(0.0, r_shank);
    match tool_code {
        TOOL_CODE_FLAT => 0.0,
        TOOL_CODE_BALL => {
            let rad = r_shank.max(1e-5);
            rad - (rad * rad - rc * rc).max(0.0).sqrt()
        }
        TOOL_CODE_V_ENGRAVE => {
            if rc <= r_tip {
                0.0
            } else {
                (rc - r_tip) / half_ang_rad.tan()
            }
        }
        TOOL_CODE_TAPERED_BALL => {
            let r_ball = r_tip;
            let r_trans = r_ball * half_ang_rad.cos();
            if rc <= r_trans {
                r_ball - (r_ball * r_ball - rc * rc).max(0.0).sqrt()
            } else {
                let z_trans = r_ball * (1.0 - half_ang_rad.sin());
                z_trans + (rc - r_trans) / half_ang_rad.tan()
            }
        }
        _ => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_stamp_toolpath(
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
) {
    let r_shank_f = r_shank as f64;
    let r_tip_f = r_tip as f64;
    let half_ang_f = half_ang_rad as f64;
    let r_cut_sq = (r_shank_f + 1e-5) * (r_shank_f + 1e-5);

    for seg in segs {
        let xs = seg[0] as f64;
        let ys = seg[1] as f64;
        let zs = seg[2] as f64;
        let xe = seg[3] as f64;
        let ye = seg[4] as f64;
        let ze = seg[5] as f64;
        let dx_s = xe - xs;
        let dy_s = ye - ys;
        let dz_s = ze - zs;
        let len_sq = dx_s * dx_s + dy_s * dy_s;
        let inv_len_sq = if len_sq > 1e-12 { 1.0 / len_sq } else { 0.0 };

        for i in 0..ny {
            let gy = (y0 + (i as f32) * dx) as f64;
            let vy0 = gy - ys;
            for j in 0..nx {
                let gx = (x0 + (j as f32) * dx) as f64;
                let vx0 = gx - xs;
                let mut best = stock_z[i * nx + j] as f64;

                if len_sq <= 1e-12 {
                    let pz = if dz_s >= 0.0 { zs } else { zs + dz_s };
                    if best > pz {
                        let r_sq = vx0 * vx0 + vy0 * vy0;
                        if r_sq <= r_cut_sq {
                            let cand =
                                pz + cpu_eval_tool_profile(r_sq.sqrt(), tool_code, r_shank_f, r_tip_f, half_ang_f);
                            if cand < best {
                                best = cand;
                            }
                        }
                    }
                    stock_z[i * nx + j] = best as f32;
                    continue;
                }

                let t_raw = (vx0 * dx_s + vy0 * dy_s) * inv_len_sq;
                let t_proj = t_raw.clamp(0.0, 1.0);

                if dz_s.abs() <= 1e-5 {
                    let pz = zs + t_proj * dz_s;
                    if best > pz {
                        let rx = vx0 - t_proj * dx_s;
                        let ry = vy0 - t_proj * dy_s;
                        let r_sq = rx * rx + ry * ry;
                        if r_sq <= r_cut_sq {
                            let cand =
                                pz + cpu_eval_tool_profile(r_sq.sqrt(), tool_code, r_shank_f, r_tip_f, half_ang_f);
                            if cand < best {
                                best = cand;
                            }
                        }
                    }
                    stock_z[i * nx + j] = best as f32;
                    continue;
                }

                let cross = vx0 * dy_s - vy0 * dx_s;
                let d_perp_sq = cross * cross * inv_len_sq;
                if d_perp_sq > r_cut_sq {
                    continue;
                }
                let dt_max = ((r_cut_sq - d_perp_sq) * inv_len_sq).max(0.0).sqrt();
                let t_lo = (t_raw - dt_max).max(0.0);
                let t_hi = (t_raw + dt_max).min(1.0);
                if t_lo > t_hi {
                    continue;
                }

                // 1. t_proj
                let pz0 = zs + t_proj * dz_s;
                if pz0 < best {
                    let rx0 = vx0 - t_proj * dx_s;
                    let ry0 = vy0 - t_proj * dy_s;
                    let r_sq0 = rx0 * rx0 + ry0 * ry0;
                    if r_sq0 <= r_cut_sq {
                        let c0 = pz0
                            + cpu_eval_tool_profile(r_sq0.sqrt(), tool_code, r_shank_f, r_tip_f, half_ang_f);
                        best = best.min(c0);
                    }
                }

                // 2. t_deep
                let t_deep = if dz_s < 0.0 { t_hi } else { t_lo };
                if (t_deep - t_proj).abs() > 1e-6 {
                    let pzd = zs + t_deep * dz_s;
                    if pzd < best {
                        let rxd = vx0 - t_deep * dx_s;
                        let ryd = vy0 - t_deep * dy_s;
                        let r_sqd = rxd * rxd + ryd * ryd;
                        if r_sqd <= r_cut_sq {
                            let cd = pzd
                                + cpu_eval_tool_profile(r_sqd.sqrt(), tool_code, r_shank_f, r_tip_f, half_ang_f);
                            best = best.min(cd);
                        }
                    }
                }

                // 3. Swept-envelope tangency
                if dz_s * dz_s > 0.0004 * len_sq {
                    if tool_code == TOOL_CODE_BALL {
                        let rad = r_shank_f.max(1e-5);
                        let rem_b = rad * rad - d_perp_sq;
                        if rem_b > 0.0 {
                            let s_opt = -(dz_s / (len_sq + dz_s * dz_s).sqrt()) * rem_b.sqrt();
                            let t_opt = (t_raw + s_opt * inv_len_sq.sqrt()).clamp(t_lo, t_hi);
                            let pzo = zs + t_opt * dz_s;
                            if pzo < best {
                                let rxo = vx0 - t_opt * dx_s;
                                let ryo = vy0 - t_opt * dy_s;
                                let co = pzo
                                    + cpu_eval_tool_profile(
                                        (rxo * rxo + ryo * ryo).sqrt(),
                                        tool_code,
                                        r_shank_f,
                                        r_tip_f,
                                        half_ang_f,
                                    );
                                best = best.min(co);
                            }
                        }
                    } else {
                        let r_feat = if r_tip_f > 0.0 { r_tip_f } else { r_shank_f };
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
                                let ct = pzt
                                    + cpu_eval_tool_profile(
                                        (rxt * rxt + ryt * ryt).sqrt(),
                                        tool_code,
                                        r_shank_f,
                                        r_tip_f,
                                        half_ang_f,
                                    );
                                best = best.min(ct);
                            }
                        }
                        let t_mid = 0.5 * (t_proj + t_deep);
                        let pzm = zs + t_mid * dz_s;
                        if pzm < best {
                            let rxm = vx0 - t_mid * dx_s;
                            let rym = vy0 - t_mid * dy_s;
                            let cm = pzm
                                + cpu_eval_tool_profile(
                                    (rxm * rxm + rym * rym).sqrt(),
                                    tool_code,
                                    r_shank_f,
                                    r_tip_f,
                                    half_ang_f,
                                );
                            best = best.min(cm);
                        }
                    }
                }

                stock_z[i * nx + j] = best as f32;
            }
        }
    }
}

fn reflect_idx(idx: isize, n: usize) -> usize {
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

fn cpu_gaussian_blur_2d(h: &[f32], ny: usize, nx: usize, sigma: f32) -> Vec<f32> {
    let radius = (4.0 * sigma as f64 + 0.5) as usize;
    if radius == 0 {
        return h.to_vec();
    }
    let s2 = (sigma as f64) * (sigma as f64);
    let mut w = vec![0.0f64; radius + 1];
    w[0] = 1.0;
    let mut sum = 1.0;
    for k in 1..=radius {
        let v = (-0.5 * (k * k) as f64 / s2).exp();
        w[k] = v;
        sum += 2.0 * v;
    }
    for v in &mut w {
        *v /= sum;
    }

    let mut tmp = vec![0.0f64; ny * nx];
    for i in 0..ny {
        for j in 0..nx {
            let mut acc = w[0] * h[i * nx + j] as f64;
            for k in 1..=radius {
                let jl = reflect_idx(j as isize - k as isize, nx);
                let jr = reflect_idx(j as isize + k as isize, nx);
                acc += w[k] * (h[i * nx + jl] as f64 + h[i * nx + jr] as f64);
            }
            tmp[i * nx + j] = acc;
        }
    }

    let mut out = vec![0.0f32; ny * nx];
    for i in 0..ny {
        for j in 0..nx {
            let mut acc = w[0] * tmp[i * nx + j];
            for k in 1..=radius {
                let it = reflect_idx(i as isize - k as isize, ny);
                let ib = reflect_idx(i as isize + k as isize, ny);
                acc += w[k] * (tmp[it * nx + j] + tmp[ib * nx + j]);
            }
            out[i * nx + j] = acc as f32;
        }
    }
    out
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// =============================================================================
// Hardware Parity Tests
// =============================================================================

#[test]
fn test_contact_z_small_and_large_dilation_parity() {
    let gpu = GpuContext::new_native().expect("GPU init failed");
    println!("Adapter: {:?}", gpu.adapter_info());

    let (ny, nx) = (160, 180);
    let h = make_synthetic_relief(ny, nx);
    let dx = 0.05f32;
    let half_ang = 15.0f32.to_radians();

    for &(r_px, label) in &[(8, "small R=8"), (45, "large R=45")] {
        for &(code, tname) in &[
            (TOOL_CODE_FLAT, "flat"),
            (TOOL_CODE_BALL, "ball"),
            (TOOL_CODE_V_ENGRAVE, "v-bit"),
        ] {
            let (di, dj, dz) = build_kernel(code, r_px, dx, 0.05, half_ang);
            let cpu = cpu_contact_z(&h, ny, nx, &di, &dj, &dz, false);
            let out = gpu
                .compute_surface_contact_z(&h, ny, nx, &di, &dj, &dz)
                .expect("GPU dilation failed");
            let err = max_abs_err(&cpu, &out);
            println!("Dilation {label} ({tname}, K={}): max_abs_err = {err:.3e}", di.len());
            assert!(
                err < 1e-5,
                "Dilation {label} ({tname}) parity failed: err={err}"
            );
        }
    }
}

#[test]
fn test_tool_achievable_surface_erosion_parity() {
    let gpu = GpuContext::new_native().expect("GPU init failed");
    let (ny, nx) = (150, 170);
    let z_cl = make_synthetic_relief(ny, nx);
    let dx = 0.05f32;
    let half_ang = 15.0f32.to_radians();

    for &(r_px, label) in &[(8, "small R=8"), (45, "large R=45")] {
        for &(code, tname) in &[
            (TOOL_CODE_FLAT, "flat"),
            (TOOL_CODE_BALL, "ball"),
            (TOOL_CODE_V_ENGRAVE, "v-bit"),
        ] {
            let (di, dj, dz) = build_kernel(code, r_px, dx, 0.05, half_ang);
            let cpu = cpu_contact_z(&z_cl, ny, nx, &di, &dj, &dz, true);
            let out = gpu
                .compute_tool_achievable_surface(&z_cl, ny, nx, &di, &dj, &dz)
                .expect("GPU erosion failed");
            let err = max_abs_err(&cpu, &out);
            println!("Erosion {label} ({tname}, K={}): max_abs_err = {err:.3e}", di.len());
            assert!(
                err < 1e-5,
                "Erosion {label} ({tname}) parity failed: err={err}"
            );
        }
    }
}

#[test]
fn test_stamp_toolpath_all_four_tool_types_parity() {
    let gpu = GpuContext::new_native().expect("GPU init failed");
    let (ny, nx) = (160, 160);
    let dx = 0.05f32;
    let x0 = -4.0f32;
    let y0 = -4.0f32;

    // Mix of horizontal, diagonal, sloped 3D ramps, steep plunges, and point segments
    let segs: Vec<[f32; 6]> = vec![
        [-3.0, -2.5, -0.5, 3.0, -2.5, -0.5],     // constant-Z horizontal
        [-2.8, -1.5, -0.2, 2.75, 1.85, -1.4],    // sloped 3D diagonal ramp
        [2.5, -2.0, -1.2, -2.2, 2.4, -0.3],      // upward sloped 3D ramp
        [-1.0, 0.0, -0.1, -1.0, 0.0, -1.6],      // vertical plunge (len_sq == 0)
        [0.0, -3.2, -0.8, 0.2, 3.2, -1.1],       // steep diagonal
        [-3.5, 2.8, -0.6, 3.5, 2.8, -0.6],       // constant-Z near edge
        [1.2, 1.2, 0.5, 2.0, 2.0, 0.5],          // air move above stock (culled)
    ];

    let half_ang = 15.0f32.to_radians();
    let cases = [
        (TOOL_CODE_FLAT, "FLAT", 0.8f32, 0.0f32),
        (TOOL_CODE_BALL, "BALL", 0.8f32, 0.0f32),
        (TOOL_CODE_V_ENGRAVE, "V_ENGRAVE", 1.2f32, 0.1f32),
        (TOOL_CODE_TAPERED_BALL, "TAPERED_BALL", 1.2f32, 0.25f32),
    ];

    for (code, name, r_shank, r_tip) in cases {
        let mut cpu_stock = vec![0.0f32; ny * nx];
        let mut gpu_stock = vec![0.0f32; ny * nx];

        cpu_stamp_toolpath(
            &mut cpu_stock,
            ny,
            nx,
            &segs,
            x0,
            y0,
            dx,
            code,
            r_shank,
            r_tip,
            half_ang,
        );
        gpu.stamp_toolpath_into_stock(
            &mut gpu_stock,
            ny,
            nx,
            &segs,
            x0,
            y0,
            dx,
            code,
            r_shank,
            r_tip,
            half_ang,
        )
        .expect("GPU stamp failed");

        let mut max_e = 0.0f32;
        let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
        for i in 0..ny {
            for j in 0..nx {
                let c = cpu_stock[i * nx + j];
                let g = gpu_stock[i * nx + j];
                let e = (c - g).abs();
                if e > max_e {
                    max_e = e;
                    worst = (i, j, c, g);
                }
            }
        }
        let err = max_e;
        println!(
            "Stamp {name}: max_abs_err = {err:.3e} at ({}, {}) gx={:.4} gy={:.4} cpu={:.6} gpu={:.6}",
            worst.0,
            worst.1,
            x0 + worst.1 as f32 * dx,
            y0 + worst.0 as f32 * dx,
            worst.2,
            worst.3
        );
        assert!(err < 1e-4, "Stamp {name} parity failed: err={err}");
    }
}

#[test]
fn test_gaussian_blur_parity() {
    let gpu = GpuContext::new_native().expect("GPU init failed");
    let (ny, nx) = (180, 210);
    let h = make_synthetic_relief(ny, nx);

    for &sigma in &[1.2f32, 3.5f32] {
        let cpu = cpu_gaussian_blur_2d(&h, ny, nx, sigma);
        let out = gpu
            .gaussian_blur_2d(&h, ny, nx, sigma)
            .expect("GPU gaussian blur failed");
        let err = max_abs_err(&cpu, &out);
        println!("Gaussian blur sigma={sigma}: max_abs_err = {err:.3e}");
        assert!(err < 1e-5, "Gaussian blur sigma={sigma} failed: err={err}");
    }
}

#[test]
fn test_forced_tiled_dispatch_parity() {
    let mut gpu = GpuContext::new_native().expect("GPU init failed");
    let (ny, nx) = (300, 300);
    let h = make_synthetic_relief(ny, nx);
    let dx = 0.05f32;
    let half_ang = 15.0f32.to_radians();

    // 1. Dilation R=8 (small path) single vs tiled (tile_side = 128)
    let (di_s, dj_s, dz_s) = build_kernel(TOOL_CODE_BALL, 8, dx, 0.0, half_ang);
    let ref_dil_s = gpu.compute_surface_contact_z(&h, ny, nx, &di_s, &dj_s, &dz_s).unwrap();

    // 2. Dilation R=30 (large path) single vs tiled
    let (di_l, dj_l, dz_l) = build_kernel(TOOL_CODE_BALL, 30, dx, 0.0, half_ang);
    let ref_dil_l = gpu.compute_surface_contact_z(&h, ny, nx, &di_l, &dj_l, &dz_l).unwrap();

    // 3. Erosion R=30 single vs tiled
    let ref_ero_l = gpu.compute_tool_achievable_surface(&h, ny, nx, &di_l, &dj_l, &dz_l).unwrap();

    // 4. Gaussian blur single vs tiled
    let ref_blur = gpu.gaussian_blur_2d(&h, ny, nx, 2.5).unwrap();

    // 5. Stamp single vs tiled
    let segs = vec![
        [-5.0, -5.0, -0.3, 5.0, 5.0, -1.2],
        [-4.0, 4.0, -0.8, 4.0, -4.0, -0.8],
    ];
    let mut ref_stamp = vec![0.0f32; ny * nx];
    gpu.stamp_toolpath_into_stock(&mut ref_stamp, ny, nx, &segs, -7.5, -7.5, dx, TOOL_CODE_BALL, 0.8, 0.0, half_ang)
        .unwrap();

    // Force super-tile streaming with tile_side = 128 on 300x300 grid
    gpu.set_max_tile_side_override(Some(128));

    let tiled_dil_s = gpu.compute_surface_contact_z(&h, ny, nx, &di_s, &dj_s, &dz_s).unwrap();
    let tiled_dil_l = gpu.compute_surface_contact_z(&h, ny, nx, &di_l, &dj_l, &dz_l).unwrap();
    let tiled_ero_l = gpu.compute_tool_achievable_surface(&h, ny, nx, &di_l, &dj_l, &dz_l).unwrap();
    let tiled_blur = gpu.gaussian_blur_2d(&h, ny, nx, 2.5).unwrap();
    let mut tiled_stamp = vec![0.0f32; ny * nx];
    gpu.stamp_toolpath_into_stock(&mut tiled_stamp, ny, nx, &segs, -7.5, -7.5, dx, TOOL_CODE_BALL, 0.8, 0.0, half_ang)
        .unwrap();

    let e1 = max_abs_err(&ref_dil_s, &tiled_dil_s);
    let e2 = max_abs_err(&ref_dil_l, &tiled_dil_l);
    let e3 = max_abs_err(&ref_ero_l, &tiled_ero_l);
    let e4 = max_abs_err(&ref_blur, &tiled_blur);
    let e5 = max_abs_err(&ref_stamp, &tiled_stamp);

    println!("Forced tiled (128 on 300x300) errors: dil_R8={e1:.3e}, dil_R30={e2:.3e}, ero_R30={e3:.3e}, blur={e4:.3e}, stamp={e5:.3e}");
    assert!(e1 < 1e-5);
    assert!(e2 < 1e-5);
    assert!(e3 < 1e-5);
    assert!(e4 < 1e-5);
    assert!(e5 < 1e-5);
}

#[test]
fn bench_rx_7900_xtx_4205x4205() {
    let gpu = GpuContext::new_native().expect("GPU init failed");
    let info = gpu.adapter_info();
    println!(
        "=== RX 7900 XTX Benchmark on {} ({}, max_storage_binding={} MB) ===",
        info.name,
        info.backend,
        info.max_storage_buffer_binding_size / (1024 * 1024)
    );

    let (ny, nx) = (4205, 4205);
    let h = make_synthetic_relief(ny, nx);
    let dx = 0.01f32;
    let half_ang = 15.0f32.to_radians();

    // 1/32" flat endmill (R = 42 px at dx = 0.01 mm)
    let (di_flat, dj_flat, dz_flat) = build_kernel(TOOL_CODE_FLAT, 42, dx, 0.0, half_ang);
    // Warmup
    let _ = gpu
        .compute_surface_contact_z(&h, ny, nx, &di_flat, &dj_flat, &dz_flat)
        .expect("warmup failed");

    let t0 = Instant::now();
    let out_flat = gpu
        .compute_surface_contact_z(&h, ny, nx, &di_flat, &dj_flat, &dz_flat)
        .expect("1/32 flat dilation failed");
    let dt_flat_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "4205x4205 1/32\" flat (R=42, K={}): {:.2} ms (sample out[center]={:.4})",
        di_flat.len(),
        dt_flat_ms,
        out_flat[ny / 2 * nx + nx / 2]
    );

    // 2mm ball endmill (R = 102 px at dx = 0.01 mm)
    let (di_ball, dj_ball, dz_ball) = build_kernel(TOOL_CODE_BALL, 102, dx, 0.0, half_ang);
    let t1 = Instant::now();
    let out_ball = gpu
        .compute_surface_contact_z(&h, ny, nx, &di_ball, &dj_ball, &dz_ball)
        .expect("2mm ball dilation failed");
    let dt_ball_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        "4205x4205 2mm ball (R=102, K={}): {:.2} ms (sample out[center]={:.4})",
        di_ball.len(),
        dt_ball_ms,
        out_ball[ny / 2 * nx + nx / 2]
    );

    // Gaussian blur on 4205x4205
    let t2 = Instant::now();
    let out_blur = gpu
        .gaussian_blur_2d(&h, ny, nx, 2.0)
        .expect("gaussian blur failed");
    let dt_blur_ms = t2.elapsed().as_secs_f64() * 1000.0;
    println!(
        "4205x4205 Gaussian blur (sigma=2.0): {:.2} ms (sample out[center]={:.4})",
        dt_blur_ms,
        out_blur[ny / 2 * nx + nx / 2]
    );

    assert_eq!(out_flat.len(), ny * nx);
    assert_eq!(out_ball.len(), ny * nx);
    assert_eq!(out_blur.len(), ny * nx);
}
