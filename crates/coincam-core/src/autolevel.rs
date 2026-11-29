use crate::models::{
    AutoLevelConfig, AutoLevelMode, BlankSetup, MoveKind, ProbePointMeasurement, SideReliefSetup,
    ToolpathMove,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct InscribedG32Result {
    pub gcode_command: String,
    pub x0: f64,
    pub y0: f64,
    pub width_a: f64,
    pub length_b: f64,
    pub grid_points_x: usize,
    pub grid_points_y: usize,
    pub clearance_h: f64,
    pub safe_radius: f64,
    pub probe_points_xy: Vec<(f64, f64)>,
    pub coverage_area_pct: f64,
}

#[inline]
fn round_dp(val: f64, decimals: i32) -> f64 {
    let f = 10_f64.powi(decimals);
    let r = (val * f).round() / f;
    if r.abs() < 1e-12 {
        0.0
    } else {
        r
    }
}

pub fn compute_inscribed_g32(blank_diameter: f64, cfg: &AutoLevelConfig) -> InscribedG32Result {
    let r_blank = 0.5 * blank_diameter;
    let r_safe = (r_blank - cfg.edge_margin).max(1.0);
    let half_side = r_safe / std::f64::consts::SQRT_2;
    let span = 2.0 * half_side;
    let n = (cfg.g32_grid_points.max(2)) as usize;
    let h = cfg.probe_clearance_z;

    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for k in 0..n {
        let t = (k as f64) / ((n - 1) as f64);
        let v = -half_side + t * span;
        xs.push(v);
        ys.push(v);
    }

    let mut pts = Vec::with_capacity(n * n);
    for (j_idx, &yv) in ys.iter().enumerate() {
        if j_idx % 2 == 0 {
            for &xv in &xs {
                pts.push((round_dp(xv, 4), round_dp(yv, 4)));
            }
        } else {
            for &xv in xs.iter().rev() {
                pts.push((round_dp(xv, 4), round_dp(yv, 4)));
            }
        }
    }

    let cmd = format!(
        "G32 R1 X{:.3} Y{:.3} A{:.3} B{:.3} H{:.2} I{} J{}",
        -half_side, -half_side, span, span, h, n, n
    );
    let circle_area = std::f64::consts::PI * r_blank * r_blank;
    let square_area = span * span;
    let cov_pct = round_dp(100.0 * square_area / circle_area.max(1e-6), 1);

    InscribedG32Result {
        gcode_command: cmd,
        x0: round_dp(-half_side, 4),
        y0: round_dp(-half_side, 4),
        width_a: round_dp(span, 4),
        length_b: round_dp(span, 4),
        grid_points_x: n,
        grid_points_y: n,
        clearance_h: h,
        safe_radius: round_dp(r_safe, 4),
        probe_points_xy: pts,
        coverage_area_pct: cov_pct,
    }
}

pub fn compute_z_probe_xy(
    blank: &BlankSetup,
    side_setup: Option<&SideReliefSetup>,
    cfg: &AutoLevelConfig,
) -> (f64, f64) {
    let r_blank = 0.5 * blank.diameter;
    let loc = cfg.z_probe_location.as_str();

    if loc == "center" {
        return (0.0, 0.0);
    }

    if loc == "rim" {
        let r_cut = (r_blank - blank.rim_margin).max(0.5);
        let mut r_rim_mid = if let Some(s) = side_setup {
            if s.add_coin_rim && s.rim_width > 0.1 {
                (r_cut - 0.5 * s.rim_width.min(r_cut)).max(0.0)
            } else {
                (r_blank - cfg.edge_margin.max(0.8)).max(0.0)
            }
        } else {
            (r_blank - cfg.edge_margin.max(0.8)).max(0.0)
        };
        r_rim_mid = r_rim_mid.min((r_blank - 0.4).max(0.0));
        return (round_dp(r_rim_mid, 4), 0.0);
    }

    let mut px = cfg.z_probe_x;
    let mut py = cfg.z_probe_y;
    let r_max = (r_blank - 0.3).max(0.0);
    let rad = px.hypot(py);
    if rad > r_max && rad > 1e-9 {
        let scale = r_max / rad;
        px *= scale;
        py *= scale;
    }
    (round_dp(px, 4), round_dp(py, 4))
}

pub fn build_z_probe_gcode_lines(
    blank: &BlankSetup,
    side_setup: Option<&SideReliefSetup>,
    cfg: &AutoLevelConfig,
) -> (Vec<String>, String) {
    let (px, py) = compute_z_probe_xy(blank, side_setup, cfg);
    let loc_label = match cfg.z_probe_location.as_str() {
        "center" => "Center",
        "rim" => "Rim",
        "custom" => "Custom",
        other => other,
    };
    let offset = cfg.z_probe_offset;
    let fast_f = cfg.z_probe_fast_feed;
    let slow_f = cfg.z_probe_slow_feed;
    let max_depth = cfg.probe_max_depth;
    let retract_z = blank.safe_z.max(cfg.probe_clearance_z + offset);

    let summary = format!(
        "Z-Zero Probe @ X{px:.2} Y{py:.2} ({loc_label}, offset {offset:.2}mm)"
    );

    let mut lines = vec![
        format!(
            "; Z-Origin Probe: {loc_label} target X={px:.4} Y={py:.4}, puck/plate offset={offset:.4}mm"
        ),
        "; Ensure spindle is OFF before Z=0 probing".to_string(),
        "M5".to_string(),
        "; Clear any active bed-leveling mesh before Z=0 origin touch".to_string(),
        "M370".to_string(),
        format!("G0 X{px:.4} Y{py:.4}"),
    ];

    if cfg.z_probe_pause_prompt {
        lines.push(format!(
            "; Attach Z-probe lead/puck at X{px:.2} Y{py:.2}, then press Resume"
        ));
        lines.push("M0".to_string());
    }

    lines.extend([
        "; Stage 1: fast Z-probe search touch".to_string(),
        format!("G38.2 Z{max_depth:.3} F{fast_f:.1}"),
        "; Incremental mode for 1.0mm retract & slow precision touch".to_string(),
        "G91".to_string(),
        "G0 Z1.000".to_string(),
        "; Stage 2: slow latch touch for Z repeatability".to_string(),
        format!("G38.2 Z-2.000 F{slow_f:.1}"),
        "; Restore absolute positioning".to_string(),
        "G90".to_string(),
        format!("; Set G54 Z=0 accounting for {offset:.4}mm probe thickness"),
        format!("G10 L20 P1 Z{offset:.4}"),
        format!("G0 Z{retract_z:.3}"),
    ]);

    if cfg.z_probe_pause_prompt {
        if cfg.mode != AutoLevelMode::InscribedG32 {
            lines.push("; Detach Z-probe clip/puck before spindle start!".to_string());
            lines.push("M0".to_string());
        } else {
            lines.push(
                "; Keep Z-probe attached for upcoming Inscribed-Square G32 grid probe".to_string(),
            );
        }
    }

    (lines, summary)
}

pub fn generate_circular_probe_xy(
    blank_diameter: f64,
    cfg: &AutoLevelConfig,
) -> Vec<(f64, f64)> {
    let r_blank = 0.5 * blank_diameter;
    let r_safe = (r_blank - cfg.edge_margin).max(1.0);
    let rings = cfg.probe_rings.max(1) as usize;
    let outer_n = cfg.outer_ring_points.max(4) as usize;

    let mut pts = vec![(0.0, 0.0)];
    for m in 1..=rings {
        let frac = (m as f64) / (rings as f64);
        let rm = r_safe * frac;
        let min_pts = if m > 1 { 6 } else { 6.min(outer_n) };
        let n_ring = ((outer_n as f64 * frac).round() as usize).max(min_pts);
        let step = (2.0 * std::f64::consts::PI) / (n_ring as f64);

        if m % 2 == 0 {
            for k in (0..n_ring).rev() {
                let th = (k as f64) * step;
                pts.push((round_dp(rm * th.cos(), 4), round_dp(rm * th.sin(), 4)));
            }
        } else {
            for k in 0..n_ring {
                let th = (k as f64) * step;
                pts.push((round_dp(rm * th.cos(), 4), round_dp(rm * th.sin(), 4)));
            }
        }
    }
    pts
}

pub fn generate_circular_probe_gcode(
    blank_diameter: f64,
    cfg: &AutoLevelConfig,
    side_label: &str,
) -> String {
    let pts = generate_circular_probe_xy(blank_diameter, cfg);
    let zc = cfg.probe_clearance_z;
    let z_min = cfg.probe_max_depth;
    let feed = cfg.probe_feed;

    let mut lines = vec![
        format!(
            "; CoinCAM Circular Stock Auto-Leveling Probe Routine - {}",
            side_label.to_ascii_uppercase()
        ),
        format!(
            "; Blank Diameter: {:.2}mm | Safe Probe Radius: {:.2}mm",
            blank_diameter,
            0.5 * blank_diameter - cfg.edge_margin
        ),
        format!(
            "; Total Circular Probe Points: {} | Point #1 is Center X0 Y0",
            pts.len()
        ),
        "; Instructions: Zero X0 Y0 at coin blank center and approximate Z0 at top surface."
            .to_string(),
        "; Attach Z-Probe / 3D Probe, run this file, then copy console [PRB:...] log into CoinCAM."
            .to_string(),
        "G90 G21".to_string(),
        "M5".to_string(),
        "M370".to_string(),
        format!("G0 Z{zc:.3}"),
        String::new(),
    ];

    for (idx, &(px, py)) in pts.iter().enumerate() {
        lines.push(format!(
            "; --- Probe Point {}/{}: X={px:.3} Y={py:.3} ---",
            idx + 1,
            pts.len()
        ));
        lines.push(format!("G0 X{px:.4} Y{py:.4}"));
        lines.push(format!("G38.2 Z{z_min:.3} F{feed:.1}"));
        lines.push(format!("G0 Z{zc:.3}"));
    }

    lines.extend([
        String::new(),
        format!("G0 Z{:.3}", (zc + 5.0).max(10.0)),
        "G0 X0.0000 Y0.0000".to_string(),
        "M02".to_string(),
    ]);

    let mut out = lines.join("\n");
    out.push('\n');
    out
}

fn extract_prb_entries(log_text: &str) -> Vec<(f64, f64, f64, Option<i32>)> {
    let mut results = Vec::new();
    let lower = log_text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let orig = log_text;
    let mut pos = 0usize;

    while let Some(rel) = lower[pos..].find("prb") {
        let start = pos + rel;
        let mut cur = start + 3;
        while cur < bytes.len() && bytes[cur].is_ascii_whitespace() {
            cur += 1;
        }
        if cur >= bytes.len() || bytes[cur] != b':' {
            pos = start + 3;
            continue;
        }
        cur += 1;
        // Read until ']' or newline or end
        let mut end = cur;
        while end < bytes.len() && bytes[end] != b']' && bytes[end] != b'\n' && bytes[end] != b'\r' {
            end += 1;
        }
        let body = orig[cur..end].trim();
        let (coords_part, status_opt) = if let Some(colon_idx) = body.find(':') {
            let st_str = body[colon_idx + 1..].trim();
            let st_tok = st_str.split_whitespace().next().unwrap_or("");
            (&body[..colon_idx], st_tok.parse::<i32>().ok())
        } else {
            (body, None)
        };
        let nums: Vec<f64> = coords_part
            .split(',')
            .filter_map(|s| s.trim().parse::<f64>().ok())
            .collect();
        if nums.len() >= 3 {
            results.push((nums[0], nums[1], nums[2], status_opt));
        }
        pos = end.max(start + 3);
    }

    results
}

pub fn parse_probe_log(
    log_text: &str,
    expected_xy: Option<&[(f64, f64)]>,
) -> Result<Vec<ProbePointMeasurement>, String> {
    let prb_entries = extract_prb_entries(log_text);
    if !prb_entries.is_empty() {
        let mut raw_pts: Vec<(f64, f64, f64)> = Vec::new();
        for (rx, ry, rz, status) in prb_entries {
            if let Some(0) = status {
                continue;
            }
            raw_pts.push((rx, ry, rz));
        }
        if raw_pts.is_empty() {
            return Err(
                "Found [PRB:...] entries, but none reported a successful trigger (:1).".to_string(),
            );
        }

        let (mx0, my0, mz0) = raw_pts[0];
        let mut measurements = Vec::with_capacity(raw_pts.len());
        for (idx, (mx, my, mz)) in raw_pts.into_iter().enumerate() {
            let mut wx = mx - mx0;
            let mut wy = my - my0;
            let dz = mz - mz0;
            if let Some(exp) = expected_xy {
                if idx < exp.len() {
                    let (ex, ey) = exp[idx];
                    if (wx - ex).hypot(wy - ey) < 0.75 {
                        wx = ex;
                        wy = ey;
                    }
                }
            }
            measurements.push(ProbePointMeasurement {
                x: round_dp(wx, 4),
                y: round_dp(wy, 4),
                z: Some(round_dp(dz, 5)),
            });
        }
        return Ok(measurements);
    }

    // Fallback: CSV / whitespace `x, y, z` or single Z-per-line list
    let mut parsed_xyz: Vec<(f64, f64, f64)> = Vec::new();
    let mut single_zs: Vec<f64> = Vec::new();
    for raw_line in log_text.lines() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with(';')
            || line.starts_with('(')
            || line.to_ascii_lowercase().starts_with('x')
        {
            continue;
        }
        let parts: Vec<&str> = line
            .split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
            .filter(|p| !p.is_empty())
            .collect();
        let nums: Result<Vec<f64>, _> = parts.iter().map(|p| p.parse::<f64>()).collect();
        if let Ok(nums) = nums {
            if nums.len() >= 3 {
                parsed_xyz.push((nums[0], nums[1], nums[2]));
            } else if nums.len() == 1 {
                single_zs.push(nums[0]);
            }
        }
    }

    if !parsed_xyz.is_empty() {
        let z_ref = parsed_xyz[0].2;
        return Ok(parsed_xyz
            .into_iter()
            .map(|(px, py, pz)| ProbePointMeasurement {
                x: round_dp(px, 4),
                y: round_dp(py, 4),
                z: Some(round_dp(pz - z_ref, 5)),
            })
            .collect());
    }

    if !single_zs.is_empty() {
        if let Some(exp) = expected_xy {
            if single_zs.len() <= exp.len() {
                let z0 = single_zs[0];
                return Ok(single_zs
                    .into_iter()
                    .enumerate()
                    .map(|(k, z)| ProbePointMeasurement {
                        x: exp[k].0,
                        y: exp[k].1,
                        z: Some(round_dp(z - z0, 5)),
                    })
                    .collect());
            }
        }
    }

    Err("Could not parse probe measurements. Paste console output containing `[PRB:x,y,z:1]` lines or `x, y, z` rows.".to_string())
}

pub fn parse_probe_log_text(
    log_text: &str,
    expected_xy: Option<&[(f64, f64)]>,
) -> Result<Vec<ProbePointMeasurement>, String> {
    parse_probe_log(log_text, expected_xy)
}

/// Pure-Rust dense linear solver `A * x = b` via Gaussian elimination with partial pivoting.
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || a.len() != n {
        return None;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for r in (col + 1)..n {
            let v = a[r][col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if max_abs < 1e-14 || !max_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[r][col] = 0.0;
            for c in (col + 1)..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r][c] * x[c];
        }
        let val = sum / a[r][r];
        if !val.is_finite() {
            return None;
        }
        x[r] = val;
    }
    Some(x)
}

fn fit_plane_lstsq(pts: &[[f64; 2]], zs: &[f64]) -> [f64; 3] {
    // Normal equations: (P^T P) * a = P^T z where P = [1, x, y]
    let mut ata = vec![vec![0.0_f64; 3]; 3];
    let mut atb = vec![0.0_f64; 3];
    for (p, &z) in pts.iter().zip(zs.iter()) {
        let row = [1.0, p[0], p[1]];
        for r in 0..3 {
            atb[r] += row[r] * z;
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    if let Some(sol) = solve_linear_system(ata, atb) {
        [sol[0], sol[1], sol[2]]
    } else {
        let mean_z = if zs.is_empty() {
            0.0
        } else {
            zs.iter().sum::<f64>() / (zs.len() as f64)
        };
        [mean_z, 0.0, 0.0]
    }
}

#[derive(Clone, Debug)]
pub struct ThinPlateSplineSurface {
    pub mode: String,
    pub pts: Vec<[f64; 2]>,
    pub weights: Vec<f64>,
    pub affine: [f64; 3],
}

impl ThinPlateSplineSurface {
    pub fn new(measurements: &[ProbePointMeasurement], smoothing: f64) -> Self {
        let valid: Vec<(f64, f64, f64)> = measurements
            .iter()
            .filter_map(|m| m.z.map(|zv| (m.x, m.y, zv)))
            .collect();

        if valid.len() < 3 {
            let z_const = valid.first().map(|v| v.2).unwrap_or(0.0);
            return Self {
                mode: "flat".to_string(),
                pts: Vec::new(),
                weights: Vec::new(),
                affine: [z_const, 0.0, 0.0],
            };
        }

        // Deduplicate coincident XY points (rounded to 4 decimal places) by averaging Z
        let mut dedup: BTreeMap<(i64, i64), (f64, f64, f64, usize)> = BTreeMap::new();
        for (x, y, z) in valid {
            let kx = (x * 10000.0).round() as i64;
            let ky = (y * 10000.0).round() as i64;
            let entry = dedup.entry((kx, ky)).or_insert((0.0, 0.0, 0.0, 0));
            entry.0 += round_dp(x, 4);
            entry.1 += round_dp(y, 4);
            entry.2 += z;
            entry.3 += 1;
        }

        let mut pts = Vec::with_capacity(dedup.len());
        let mut zs = Vec::with_capacity(dedup.len());
        for (_, (sx, sy, sz, cnt)) in dedup {
            let c = cnt as f64;
            pts.push([sx / c, sy / c]);
            zs.push(sz / c);
        }

        let n = pts.len();
        if n < 3 {
            let z_const = zs.first().copied().unwrap_or(0.0);
            return Self {
                mode: "flat".to_string(),
                pts: Vec::new(),
                weights: Vec::new(),
                affine: [z_const, 0.0, 0.0],
            };
        }

        if n == 3 {
            let affine = fit_plane_lstsq(&pts, &zs);
            return Self {
                mode: "plane".to_string(),
                pts,
                weights: vec![0.0; n],
                affine,
            };
        }

        let dim = n + 3;
        let mut lhs = vec![vec![0.0_f64; dim]; dim];
        let mut rhs = vec![0.0_f64; dim];

        for i in 0..n {
            rhs[i] = zs[i];
            for j in 0..n {
                let dx = pts[i][0] - pts[j][0];
                let dy = pts[i][1] - pts[j][1];
                let r2 = dx * dx + dy * dy;
                let mut kval = if r2 > 1e-20 {
                    0.5 * r2 * r2.ln()
                } else {
                    0.0
                };
                if i == j {
                    kval += smoothing;
                }
                lhs[i][j] = kval;
            }
            lhs[i][n] = 1.0;
            lhs[i][n + 1] = pts[i][0];
            lhs[i][n + 2] = pts[i][1];

            lhs[n][i] = 1.0;
            lhs[n + 1][i] = pts[i][0];
            lhs[n + 2][i] = pts[i][1];
        }

        if let Some(sol) = solve_linear_system(lhs, rhs) {
            Self {
                mode: "tps".to_string(),
                pts,
                weights: sol[..n].to_vec(),
                affine: [sol[n], sol[n + 1], sol[n + 2]],
            }
        } else {
            let affine = fit_plane_lstsq(&pts, &zs);
            Self {
                mode: "plane".to_string(),
                pts,
                weights: vec![0.0; n],
                affine,
            }
        }
    }

    pub fn evaluate_point(&self, x: f64, y: f64) -> f64 {
        let mut val = self.affine[0] + self.affine[1] * x + self.affine[2] * y;
        if self.mode == "tps" && !self.pts.is_empty() {
            for (p, &w) in self.pts.iter().zip(self.weights.iter()) {
                let dx = x - p[0];
                let dy = y - p[1];
                let r2 = dx * dx + dy * dy;
                if r2 > 1e-20 {
                    val += 0.5 * r2 * r2.ln() * w;
                }
            }
        }
        val
    }

    pub fn evaluate_xy(&self, xs: &[f32], ys: &[f32]) -> Vec<f32> {
        xs.iter()
            .zip(ys.iter())
            .map(|(&x, &y)| self.evaluate_point(x as f64, y as f64) as f32)
            .collect()
    }
}

pub fn warp_toolpath_moves(
    moves: &[ToolpathMove],
    surface: &ThinPlateSplineSurface,
    max_segment_length: f64,
    safe_z_threshold: f64,
) -> Vec<ToolpathMove> {
    if moves.is_empty() || (surface.mode == "flat" && surface.affine[0].abs() < 1e-6) {
        return moves.to_vec();
    }

    let mut warped = Vec::with_capacity(moves.len());
    let max_len = max_segment_length.max(0.05);

    for (idx, mv) in moves.iter().enumerate() {
        if idx == 0 {
            let dz = surface.evaluate_point(mv.x, mv.y);
            let z_new = if mv.z < safe_z_threshold {
                mv.z + dz
            } else {
                mv.z.max(mv.z + dz)
            };
            warped.push(ToolpathMove::with_feed(
                mv.kind,
                mv.x,
                mv.y,
                z_new,
                mv.role,
                mv.feed_override,
            ));
            continue;
        }

        let prev = &moves[idx - 1];
        let dist_xy = (mv.x - prev.x).hypot(mv.y - prev.y);

        if matches!(mv.kind, MoveKind::Cut | MoveKind::Skim) && dist_xy > max_len {
            let n_sub = (dist_xy / max_len).ceil() as usize;
            for s in 1..=n_sub {
                let t = (s as f64) / (n_sub as f64);
                let sx = prev.x + t * (mv.x - prev.x);
                let sy = prev.y + t * (mv.y - prev.y);
                let sz = prev.z + t * (mv.z - prev.z);
                let sdz = surface.evaluate_point(sx, sy);
                warped.push(ToolpathMove::with_feed(
                    mv.kind,
                    sx,
                    sy,
                    sz + sdz,
                    mv.role,
                    mv.feed_override,
                ));
            }
        } else {
            let dz = surface.evaluate_point(mv.x, mv.y);
            let z_new = if mv.z >= safe_z_threshold && mv.kind == MoveKind::Rapid {
                mv.z.max(mv.z + dz)
            } else {
                mv.z + dz
            };
            warped.push(ToolpathMove::with_feed(
                mv.kind,
                mv.x,
                mv.y,
                z_new,
                mv.role,
                mv.feed_override,
            ));
        }
    }

    warped
}
