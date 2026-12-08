use crate::models::{BlankSetup, OverlayLayer, SideReliefSetup};
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

pub const MAX_GRID_SIDE: usize = 16001;

pub fn compute_effective_grid_resolution(
    diameter: f64,
    requested_dx: f64,
    max_grid_side: usize,
) -> f64 {
    let r_blank = (diameter * 0.5).max(0.0);
    let half = ((max_grid_side.saturating_sub(1)) / 2).saturating_sub(2);
    let max_inner_half = half.max(16);
    let min_safe_dx = (r_blank + 1.0) / (max_inner_half as f64);
    requested_dx.max(min_safe_dx)
}

#[derive(Clone, Debug)]
pub struct CoinGrid {
    pub diameter: f64,
    pub thickness: f64,
    pub rim_margin: f64,
    pub dx: f64,
    pub nx: usize,
    pub ny: usize,
    pub xs: Vec<f32>,
    pub ys: Vec<f32>,
    pub radius_map: Vec<f32>,
    pub blank_mask: Vec<bool>,
    pub cut_mask: Vec<bool>,
}

impl CoinGrid {
    pub fn shape(&self) -> (usize, usize) {
        (self.ny, self.nx)
    }

    pub fn blank_radius(&self) -> f64 {
        0.5 * self.diameter
    }

    pub fn cut_radius(&self) -> f64 {
        (0.5 * self.diameter - self.rim_margin).max(0.5)
    }

    pub fn xy_to_ij(&self, x: f64, y: f64) -> (isize, isize) {
        let j = ((x - (self.xs[0] as f64)) / self.dx).round() as isize;
        let i = ((y - (self.ys[0] as f64)) / self.dx).round() as isize;
        (i, j)
    }
}

pub fn create_coin_grid(blank: &BlankSetup, max_grid_side: usize) -> CoinGrid {
    let r_blank = 0.5 * blank.diameter;
    let dx = compute_effective_grid_resolution(blank.diameter, blank.grid_resolution, max_grid_side);
    let max_half_cells = ((max_grid_side.saturating_sub(1)) / 2).max(18);
    let req_half = (((r_blank + 1.0) / dx - 1e-9).ceil() as usize) + 2;
    let half_cells = req_half.min(max_half_cells) as i32;
    let n = (2 * half_cells + 1) as usize;

    let dx_f32 = dx as f32;
    let coords: Vec<f32> = (-half_cells..=half_cells)
        .map(|k| (k as f32) * dx_f32)
        .collect();

    let r_blank_lim = (r_blank + 1e-5) as f32;
    let r_cut = (r_blank - blank.rim_margin).max(0.5);
    let r_cut_lim = (r_cut + 1e-5) as f32;

    let mut radius_map = vec![0.0_f32; n * n];
    let mut blank_mask = vec![false; n * n];
    let mut cut_mask = vec![false; n * n];

    for i in 0..n {
        let y = coords[i];
        let row_off = i * n;
        for j in 0..n {
            let x = coords[j];
            let r = y.hypot(x);
            radius_map[row_off + j] = r;
            blank_mask[row_off + j] = r <= r_blank_lim;
            cut_mask[row_off + j] = r <= r_cut_lim;
        }
    }

    CoinGrid {
        diameter: blank.diameter,
        thickness: blank.thickness,
        rim_margin: blank.rim_margin,
        dx,
        nx: n,
        ny: n,
        xs: coords.clone(),
        ys: coords,
        radius_map,
        blank_mask,
        cut_mask,
    }
}

pub type Triangle3 = [[f32; 3]; 3];

pub fn parse_mesh_bytes(data: &[u8], filename: &str) -> Result<Vec<Triangle3>, String> {
    let ext = filename
        .rsplit('.')
        .next()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "stl".to_string());

    let raw_tris = if ext == "obj" {
        let text = String::from_utf8_lossy(data);
        parse_obj(&text)?
    } else {
        parse_stl(data)?
    };

    let tris: Vec<Triangle3> = raw_tris
        .into_iter()
        .filter(|tri| {
            tri.iter()
                .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
        })
        .collect();

    if tris.is_empty() {
        return Err("Mesh contains no finite triangles.".to_string());
    }
    Ok(tris)
}

pub fn summarize_mesh_bounds(tris: &[Triangle3]) -> String {
    if tris.is_empty() {
        return "0.0×0.0×0.0mm · 0 tris".to_string();
    }
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for tri in tris {
        for v in tri {
            for k in 0..3 {
                if v[k] < mins[k] {
                    mins[k] = v[k];
                }
                if v[k] > maxs[k] {
                    maxs[k] = v[k];
                }
            }
        }
    }
    let sx = (maxs[0] - mins[0]) as f64;
    let sy = (maxs[1] - mins[1]) as f64;
    let sz = (maxs[2] - mins[2]) as f64;
    format!("{sx:.1}×{sy:.1}×{sz:.1}mm · {} tris", format_with_commas(tris.len()))
}

fn format_with_commas(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn parse_stl(data: &[u8]) -> Result<Vec<Triangle3>, String> {
    let sample_len = data.len().min(2048);
    let head_lower = String::from_utf8_lossy(&data[..sample_len]).to_ascii_lowercase();
    let looks_ascii = head_lower.trim_start().starts_with("solid")
        && head_lower.contains("facet")
        && head_lower.contains("vertex");

    if !looks_ascii && data.len() >= 84 {
        let tri_count = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
        let max_possible = (data.len() - 84) / 50;
        if tri_count > 0 && tri_count <= max_possible {
            let mut tris = Vec::with_capacity(tri_count);
            for t in 0..tri_count {
                let off = 84 + t * 50;
                // Skip 12-byte normal; read 3 vertices (36 bytes)
                let v0 = read_vec3_le(data, off + 12);
                let v1 = read_vec3_le(data, off + 24);
                let v2 = read_vec3_le(data, off + 36);
                tris.push([v0, v1, v2]);
            }
            return Ok(tris);
        }
    }

    // ASCII STL parser
    let text = String::from_utf8_lossy(data);
    let mut verts: Vec<[f32; 3]> = Vec::new();
    for line in text.lines() {
        let s = line.trim();
        if s.len() >= 6 && s[..6].eq_ignore_ascii_case("vertex") {
            let mut parts = s.split_whitespace();
            let _kw = parts.next();
            if let (Some(x), Some(y), Some(z)) = (parts.next(), parts.next(), parts.next()) {
                if let (Ok(xf), Ok(yf), Ok(zf)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) {
                    verts.push([xf, yf, zf]);
                }
            }
        }
    }
    if verts.len() < 3 {
        return Err("STL file contains no valid triangles.".to_string());
    }
    let n_tri = verts.len() / 3;
    let mut tris = Vec::with_capacity(n_tri);
    for t in 0..n_tri {
        tris.push([verts[3 * t], verts[3 * t + 1], verts[3 * t + 2]]);
    }
    Ok(tris)
}

#[inline]
fn read_vec3_le(data: &[u8], off: usize) -> [f32; 3] {
    let x = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
    let y = f32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
    let z = f32::from_le_bytes([data[off + 8], data[off + 9], data[off + 10], data[off + 11]]);
    [x, y, z]
}

pub fn parse_obj(text: &str) -> Result<Vec<Triangle3>, String> {
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();

    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(rest) = s.strip_prefix("v ") {
            let mut parts = rest.split_whitespace();
            if let (Some(x), Some(y), Some(z)) = (parts.next(), parts.next(), parts.next()) {
                if let (Ok(xf), Ok(yf), Ok(zf)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) {
                    vertices.push([xf, yf, zf]);
                }
            }
        } else if let Some(rest) = s.strip_prefix("f ") {
            let mut idx: Vec<usize> = Vec::new();
            for tok in rest.split_whitespace() {
                let v_str = tok.split('/').next().unwrap_or("");
                if v_str.is_empty() {
                    continue;
                }
                if let Ok(vi) = v_str.parse::<isize>() {
                    let resolved = if vi < 0 {
                        (vertices.len() as isize + vi) as usize
                    } else {
                        (vi - 1) as usize
                    };
                    if resolved < vertices.len() {
                        idx.push(resolved);
                    }
                }
            }
            if idx.len() >= 3 {
                for k in 1..(idx.len() - 1) {
                    faces.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
        }
    }

    if vertices.is_empty() || faces.is_empty() {
        return Err("OBJ file contains no valid geometry.".to_string());
    }

    let mut tris = Vec::with_capacity(faces.len());
    for [a, b, c] in faces {
        tris.push([vertices[a], vertices[b], vertices[c]]);
    }
    Ok(tris)
}

/// Strip-binned barycentric Z-buffer triangle rasterizer returning top (+Z) heightmap.
pub fn rasterize_triangles_max_z(
    tris: &[Triangle3],
    x0: f64,
    y0: f64,
    dx: f64,
    nx: usize,
    ny: usize,
    empty_z: f32,
) -> Vec<f32> {
    let mut zbuf = vec![empty_z; ny * nx];
    if tris.is_empty() || ny == 0 || nx == 0 {
        return zbuf;
    }

    let inv_dx = 1.0 / dx;
    let n_strips = (ny + 31) >> 5;
    let mut strip_bins: Vec<Vec<usize>> = vec![Vec::new(); n_strips];

    struct TriPrep {
        ax: f64,
        ay: f64,
        az: f64,
        bx: f64,
        by: f64,
        bz: f64,
        cx: f64,
        cy: f64,
        cz: f64,
        inv_denom: f64,
        i_start: usize,
        i_end: usize,
        j_start: usize,
        j_end: usize,
    }

    let mut prepped: Vec<TriPrep> = Vec::with_capacity(tris.len());
    let nx_i = nx as isize;
    let ny_i = ny as isize;

    for tri in tris {
        let ax = tri[0][0] as f64;
        let ay = tri[0][1] as f64;
        let az = tri[0][2] as f64;
        let bx = tri[1][0] as f64;
        let by = tri[1][1] as f64;
        let bz = tri[1][2] as f64;
        let cx = tri[2][0] as f64;
        let cy = tri[2][1] as f64;
        let cz = tri[2][2] as f64;

        let denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        if denom.abs() < 1e-12 {
            continue;
        }
        let inv_denom = 1.0 / denom;

        let min_x = ax.min(bx).min(cx);
        let max_x = ax.max(bx).max(cx);
        let min_y = ay.min(by).min(cy);
        let max_y = ay.max(by).max(cy);

        let j_start_i = (((min_x - x0) * inv_dx).floor() as isize).max(0);
        let j_end_i = (((max_x - x0) * inv_dx).ceil() as isize).min(nx_i - 1);
        let i_start_i = (((min_y - y0) * inv_dx).floor() as isize).max(0);
        let i_end_i = (((max_y - y0) * inv_dx).ceil() as isize).min(ny_i - 1);

        if i_start_i > i_end_i || j_start_i > j_end_i {
            continue;
        }

        let i_start = i_start_i as usize;
        let i_end = i_end_i as usize;
        let j_start = j_start_i as usize;
        let j_end = j_end_i as usize;

        let idx = prepped.len();
        prepped.push(TriPrep {
            ax,
            ay,
            az,
            bx,
            by,
            bz,
            cx,
            cy,
            cz,
            inv_denom,
            i_start,
            i_end,
            j_start,
            j_end,
        });

        for st in (i_start >> 5)..=(i_end >> 5) {
            strip_bins[st].push(idx);
        }
    }

    let raster_strip = |st: usize, strip_slice: &mut [f32]| {
        let bin = &strip_bins[st];
        if bin.is_empty() {
            return;
        }
        let row_lo = st << 5;
        let row_hi = (row_lo + 32).min(ny);

        for &idx in bin {
            let t = &prepped[idx];
            let i0 = t.i_start.max(row_lo);
            let i1 = t.i_end.min(row_hi - 1);
            for i in i0..=i1 {
                let py = y0 + (i as f64) * dx;
                let local_i = i - row_lo;
                let row = &mut strip_slice[local_i * nx..(local_i + 1) * nx];
                for j in t.j_start..=t.j_end {
                    let px = x0 + (j as f64) * dx;
                    let w1 = ((t.by - t.cy) * (px - t.cx) + (t.cx - t.bx) * (py - t.cy)) * t.inv_denom;
                    if w1 < -1e-5 {
                        continue;
                    }
                    let w2 = ((t.cy - t.ay) * (px - t.cx) + (t.ax - t.cx) * (py - t.cy)) * t.inv_denom;
                    if w2 < -1e-5 {
                        continue;
                    }
                    let w3 = 1.0 - w1 - w2;
                    if w3 < -1e-5 {
                        continue;
                    }
                    let pz = (w1 * t.az + w2 * t.bz + w3 * t.cz) as f32;
                    if pz > row[j] {
                        row[j] = pz;
                    }
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        zbuf.par_chunks_mut(32 * nx)
            .enumerate()
            .for_each(|(st, strip)| raster_strip(st, strip));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (st, strip) in zbuf.chunks_mut(32 * nx).enumerate() {
            raster_strip(st, strip);
        }
    }

    zbuf
}

fn orient_mesh_up_axis(tris: &[Triangle3], up_axis: &str) -> Vec<Triangle3> {
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for tri in tris {
        for v in tri {
            for k in 0..3 {
                if v[k] < mins[k] {
                    mins[k] = v[k];
                }
                if v[k] > maxs[k] {
                    maxs[k] = v[k];
                }
            }
        }
    }

    let resolved = if up_axis == "auto" {
        let sx = (maxs[0] - mins[0]) as f64;
        let sy = (maxs[1] - mins[1]) as f64;
        let sz = (maxs[2] - mins[2]) as f64;
        let mut sorted = [sx, sy, sz];
        sorted.sort_by(|a, b| a.total_cmp(b));
        let min_s = sorted[0];
        let med_s = sorted[1];
        if min_s < 0.62 * med_s.max(1e-6) {
            if (sy - min_s).abs() < 1e-12 {
                "-Y"
            } else if (sx - min_s).abs() < 1e-12 {
                "+X"
            } else {
                "+Z"
            }
        } else {
            "+Z"
        }
    } else {
        up_axis
    };

    tris.iter()
        .map(|tri| {
            let mut out = [[0.0_f32; 3]; 3];
            for v in 0..3 {
                let (x, y, z) = (tri[v][0], tri[v][1], tri[v][2]);
                out[v] = match resolved {
                    "+Z" => [x, y, z],
                    "-Z" => [-x, y, -z],
                    "-Y" => [x, z, -y],
                    "+Y" => [-x, z, y],
                    "+X" => [y, z, x],
                    "-X" => [-y, z, -x],
                    _ => [x, y, z],
                };
            }
            out
        })
        .collect()
}

fn effective_inner_coin_diameter(grid: &CoinGrid, setup: &SideReliefSetup) -> f64 {
    let rim_inset = if setup.add_coin_rim {
        setup.rim_width
    } else {
        0.0
    };
    2.0 * (grid.cut_radius() - rim_inset).max(1.0)
}

pub fn mesh_to_normalized_relief(
    tris: &[Triangle3],
    grid: &CoinGrid,
    setup: &SideReliefSetup,
    extract_side: &str,
    flip_axis: &str,
    is_shared_two_sided_mesh: bool,
) -> Vec<f32> {
    if tris.is_empty() {
        return vec![0.0_f32; grid.ny * grid.nx];
    }

    let mut t = orient_mesh_up_axis(tris, &setup.mesh_up_axis);

    // Center in 3D before tilting
    let mut mins = [f32::INFINITY; 3];
    let mut maxs = [f32::NEG_INFINITY; 3];
    for tri in &t {
        for v in tri {
            for k in 0..3 {
                if v[k] < mins[k] {
                    mins[k] = v[k];
                }
                if v[k] > maxs[k] {
                    maxs[k] = v[k];
                }
            }
        }
    }
    let mid3 = [
        0.5 * (mins[0] + maxs[0]),
        0.5 * (mins[1] + maxs[1]),
        0.5 * (mins[2] + maxs[2]),
    ];
    for tri in &mut t {
        for v in tri.iter_mut() {
            v[0] -= mid3[0];
            v[1] -= mid3[1];
            v[2] -= mid3[2];
        }
    }

    // 3D pitch/roll
    if setup.mesh_tilt_x_deg.abs() > 1e-4 {
        let ax = setup.mesh_tilt_x_deg.to_radians();
        let (cx, sx) = (ax.cos() as f32, ax.sin() as f32);
        for tri in &mut t {
            for v in tri.iter_mut() {
                let y = v[1];
                let z = v[2];
                v[1] = y * cx - z * sx;
                v[2] = y * sx + z * cx;
            }
        }
    }

    if setup.mesh_tilt_y_deg.abs() > 1e-4 {
        let ay = setup.mesh_tilt_y_deg.to_radians();
        let (cy, sy) = (ay.cos() as f32, ay.sin() as f32);
        for tri in &mut t {
            for v in tri.iter_mut() {
                let x = v[0];
                let z = v[2];
                v[0] = x * cy + z * sy;
                v[2] = -x * sy + z * cy;
            }
        }
    }

    // Flip physical coin for reverse of shared 2-sided mesh
    if is_shared_two_sided_mesh && extract_side == "reverse" {
        for tri in &mut t {
            for v in tri.iter_mut() {
                v[2] = -v[2];
                if flip_axis == "Y" {
                    v[0] = -v[0];
                } else {
                    v[1] = -v[1];
                }
            }
        }
    }

    // Re-center XY and apply Scale -> Rotate -> Move
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    for tri in &t {
        for v in tri {
            min_x = min_x.min(v[0]);
            max_x = max_x.max(v[0]);
            min_y = min_y.min(v[1]);
            max_y = max_y.max(v[1]);
            min_z = min_z.min(v[2]);
        }
    }
    let cx0 = 0.5 * (min_x + max_x);
    let cy0 = 0.5 * (min_y + max_y);
    let span_xy = ((max_x - min_x) as f64)
        .max((max_y - min_y) as f64)
        .max(1e-6);
    let base_diam = effective_inner_coin_diameter(grid, setup);
    let scale_factor = (setup.scale_pct / 100.0) * (base_diam / span_xy);
    let sx_f = (scale_factor * setup.aspect_ratio_x) as f32;
    let sy_f = scale_factor as f32;

    if setup.tile_input {
        let tile_w = ((max_x - min_x) as f64) * scale_factor * setup.aspect_ratio_x;
        let tile_h = ((max_y - min_y) as f64) * scale_factor;
        if tile_w <= 1e-4 || tile_h <= 1e-4 {
            return vec![0.0_f32; grid.ny * grid.nx];
        }

        for tri in &mut t {
            for v in tri.iter_mut() {
                v[0] = (v[0] - cx0) * sx_f;
                v[1] = (v[1] - cy0) * sy_f;
            }
        }

        let max_tile_side = grid.nx.max(grid.ny).max(64) as f64;
        let eff_dx = grid
            .dx
            .min(0.5 * tile_w.min(tile_h))
            .max(tile_w.max(tile_h) / max_tile_side)
            .max(1e-6);
        let tile_nx = ((tile_w / eff_dx).floor() as usize + 1).max(2);
        let tile_ny = ((tile_h / eff_dx).floor() as usize + 1).max(2);
        let x0 = -0.5 * ((tile_nx - 1) as f64) * eff_dx;
        let y0 = -0.5 * ((tile_ny - 1) as f64) * eff_dx;

        let sentinel = min_z - 100.0;
        let raw_tile = rasterize_triangles_max_z(
            &t, x0, y0, eff_dx, tile_nx, tile_ny, sentinel,
        );

        let valid_thresh = sentinel + 10.0;
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        let mut any_valid = false;
        for &z in &raw_tile {
            if z > valid_thresh {
                any_valid = true;
                if z < vmin {
                    vmin = z;
                }
                if z > vmax {
                    vmax = z;
                }
            }
        }
        if !any_valid {
            return vec![0.0_f32; grid.ny * grid.nx];
        }

        let mut floor_pct = setup.z_floor_pct;
        if is_shared_two_sided_mesh && floor_pct < 1.0 {
            floor_pct = 50.0;
        }
        let z_floor_val = (vmin as f64) + (floor_pct / 100.0) * ((vmax - vmin) as f64);
        let span_z = ((vmax as f64) - z_floor_val).max(1e-6);

        let mut norm_tile = vec![0.0_f32; tile_ny * tile_nx];
        for idx in 0..raw_tile.len() {
            if raw_tile[idx] > valid_thresh {
                let v = (((raw_tile[idx] as f64) - z_floor_val) / span_z).clamp(0.0, 1.0);
                norm_tile[idx] = v as f32;
            }
        }
        return sample_norm_tile_to_grid(&norm_tile, tile_ny, tile_nx, tile_w, tile_h, grid, setup);
    }

    let do_rot = setup.rotate_deg.abs() > 1e-4;
    let (ca, sa) = if do_rot {
        let ang = setup.rotate_deg.to_radians();
        (ang.cos() as f32, ang.sin() as f32)
    } else {
        (1.0_f32, 0.0_f32)
    };
    let ox = setup.offset_x as f32;
    let oy = setup.offset_y as f32;

    for tri in &mut t {
        for v in tri.iter_mut() {
            let mut x = (v[0] - cx0) * sx_f;
            let mut y = (v[1] - cy0) * sy_f;
            if do_rot {
                let rx = x * ca - y * sa;
                let ry = x * sa + y * ca;
                x = rx;
                y = ry;
            }
            v[0] = x + ox;
            v[1] = y + oy;
        }
    }

    let sentinel = min_z - 100.0;
    let raw_z = rasterize_triangles_max_z(
        &t,
        grid.xs[0] as f64,
        grid.ys[0] as f64,
        grid.dx,
        grid.nx,
        grid.ny,
        sentinel,
    );

    let valid_thresh = sentinel + 10.0;
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    let mut any_valid = false;
    for &z in &raw_z {
        if z > valid_thresh {
            any_valid = true;
            if z < vmin {
                vmin = z;
            }
            if z > vmax {
                vmax = z;
            }
        }
    }
    if !any_valid {
        return vec![0.0_f32; grid.ny * grid.nx];
    }

    let mut floor_pct = setup.z_floor_pct;
    if is_shared_two_sided_mesh && floor_pct < 1.0 {
        floor_pct = 50.0;
    }
    let z_floor_val = (vmin as f64) + (floor_pct / 100.0) * ((vmax - vmin) as f64);
    let span_z = ((vmax as f64) - z_floor_val).max(1e-6);

    let mut norm = vec![0.0_f32; grid.ny * grid.nx];
    for idx in 0..raw_z.len() {
        if raw_z[idx] > valid_thresh && grid.cut_mask[idx] {
            let v = (((raw_z[idx] as f64) - z_floor_val) / span_z).clamp(0.0, 1.0);
            norm[idx] = v as f32;
        }
    }
    norm
}

fn sample_norm_tile_to_grid(
    tile: &[f32],
    ih: usize,
    iw: usize,
    span_w: f64,
    span_h: f64,
    grid: &CoinGrid,
    setup: &SideReliefSetup,
) -> Vec<f32> {
    let ny = grid.ny;
    let nx = grid.nx;
    let mut out = vec![0.0_f32; ny * nx];
    if ih == 0 || iw == 0 || tile.len() < ih * iw || span_w <= 1e-5 || span_h <= 1e-5 {
        return out;
    }

    let offset_x = setup.offset_x;
    let offset_y = setup.offset_y;
    let do_rot = setup.rotate_deg.abs() > 1e-4;
    let (ca, sa) = if do_rot {
        let ang = (-setup.rotate_deg).to_radians();
        (ang.cos(), ang.sin())
    } else {
        (1.0_f64, 0.0_f64)
    };
    let span_w_safe = span_w.max(1e-5);
    let span_h_safe = span_h.max(1e-5);
    let tile_input = setup.tile_input;
    let tile_mirror = setup.tile_mirror;
    let max_u = (iw - 1) as f64;
    let max_v = (ih - 1) as f64;
    let max_u_i = (iw - 1) as isize;
    let max_v_i = (ih - 1) as isize;

    let eval_row = |i: usize, dst_row: &mut [f32]| {
        let dy = (grid.ys[i] as f64) - offset_y;
        let mask_row = &grid.cut_mask[i * nx..(i + 1) * nx];
        for j in 0..nx {
            if !mask_row[j] {
                continue;
            }
            let dx = (grid.xs[j] as f64) - offset_x;
            let (lx, ly) = if do_rot {
                (dx * ca - dy * sa, dx * sa + dy * ca)
            } else {
                (dx, dy)
            };

            let mut u_norm = (lx / span_w_safe) + 0.5;
            let mut v_norm = (ly / span_h_safe) + 0.5;
            if tile_input {
                if tile_mirror {
                    let iu = u_norm.floor() as i64;
                    let fu = u_norm - (iu as f64);
                    u_norm = if (iu & 1) != 0 { 1.0 - fu } else { fu };
                    let iv = v_norm.floor() as i64;
                    let fv = v_norm - (iv as f64);
                    v_norm = if (iv & 1) != 0 { 1.0 - fv } else { fv };
                } else {
                    u_norm -= u_norm.floor();
                    v_norm -= v_norm.floor();
                }
            }

            let uu = u_norm * max_u;
            let vv = v_norm * max_v;
            if !tile_input && (uu < 0.0 || uu > max_u || vv < 0.0 || vv > max_v) {
                continue;
            }

            let u0 = uu.floor() as isize;
            let v0 = vv.floor() as isize;
            let u0_c = u0.clamp(0, max_u_i) as usize;
            let v0_c = v0.clamp(0, max_v_i) as usize;
            let u1_c = (u0 + 1).clamp(0, max_u_i) as usize;
            let v1_c = (v0 + 1).clamp(0, max_v_i) as usize;

            let du = (uu - (u0 as f64)).clamp(0.0, 1.0);
            let dv = (vv - (v0 as f64)).clamp(0.0, 1.0);

            let row0 = v0_c * iw;
            let row1 = v1_c * iw;
            let v00 = tile[row0 + u0_c] as f64;
            let v01 = tile[row0 + u1_c] as f64;
            let v10 = tile[row1 + u0_c] as f64;
            let v11 = tile[row1 + u1_c] as f64;
            let interp =
                (1.0 - dv) * ((1.0 - du) * v00 + du * v01) + dv * ((1.0 - du) * v10 + du * v11);
            dst_row[j] = interp.clamp(0.0, 1.0) as f32;
        }
    };

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, row)| eval_row(i, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            eval_row(i, &mut out[i * nx..(i + 1) * nx]);
        }
    }

    out
}

pub fn sample_image_relief_transformed(
    img_norm: &[f32],
    ih: usize,
    iw: usize,
    grid: &CoinGrid,
    setup: &SideReliefSetup,
) -> Vec<f32> {
    if ih == 0 || iw == 0 {
        return vec![0.0_f32; grid.ny * grid.nx];
    }
    let max_dim = iw.max(ih).max(1) as f64;
    let base_diam = effective_inner_coin_diameter(grid, setup);
    let scale = (setup.scale_pct / 100.0).max(1e-4);
    let span_w = base_diam * scale * ((iw as f64) / max_dim) * setup.aspect_ratio_x;
    let span_h = base_diam * scale * ((ih as f64) / max_dim);
    let mut out = sample_norm_tile_to_grid(img_norm, ih, iw, span_w, span_h, grid, setup);
    let floor_pct = setup.z_floor_pct;
    if floor_pct > 1e-6 {
        let f = (floor_pct / 100.0).clamp(0.0, 0.99);
        let inv_span = 1.0 / (1.0 - f).max(1e-6);
        for v in &mut out {
            let t = *v as f64;
            *v = if t <= f {
                0.0_f32
            } else {
                ((t - f) * inv_span).clamp(0.0, 1.0) as f32
            };
        }
    }
    out
}

pub fn generate_procedural_coin_relief(
    grid: &CoinGrid,
    side: &str,
    flip_axis: &str,
    setup: Option<&SideReliefSetup>,
) -> Vec<f32> {
    let mut offset_x = 0.0_f64;
    let mut offset_y = 0.0_f64;
    let mut do_rot = false;
    let mut ca = 1.0_f64;
    let mut sa = 0.0_f64;
    let mut inv_sc_x = 1.0_f64;
    let mut inv_sc_y = 1.0_f64;

    if let Some(s) = setup {
        offset_x = s.offset_x;
        offset_y = s.offset_y;
        if s.rotate_deg.abs() > 1e-4 {
            do_rot = true;
            let ang = (-s.rotate_deg).to_radians();
            ca = ang.cos();
            sa = ang.sin();
        }
        let sc = (s.scale_pct / 90.0).max(0.05);
        inv_sc_x = 1.0 / (sc * s.aspect_ratio_x);
        inv_sc_y = 1.0 / sc;
    }

    let ny = grid.ny;
    let nx = grid.nx;
    let r_cut = grid.cut_radius();
    let inv_rcut = 1.0 / r_cut;
    let is_obverse = side == "obverse";
    let flip_x = flip_axis == "Y";
    let pi = std::f64::consts::PI;
    let third_pi = pi / 3.0;
    let sixth_pi = pi / 6.0;
    let half_pi = 0.5 * pi;

    let mut out = vec![0.0_f32; ny * nx];

    let eval_row = |i: usize, dst_row: &mut [f32]| {
        let y_raw = (grid.ys[i] as f64) - offset_y;
        let mask_row = &grid.cut_mask[i * nx..(i + 1) * nx];
        for j in 0..nx {
            if !mask_row[j] {
                continue;
            }
            let x_raw = (grid.xs[j] as f64) - offset_x;
            let (rx, ry) = if do_rot {
                (x_raw * ca - y_raw * sa, x_raw * sa + y_raw * ca)
            } else {
                (x_raw, y_raw)
            };
            let mut xx = rx * inv_sc_x;
            let mut yy = ry * inv_sc_y;
            if !is_obverse {
                if flip_x {
                    xx = -xx;
                } else {
                    yy = -yy;
                }
            }
            let rn = xx.hypot(yy) * inv_rcut;
            if rn > 1.0 {
                continue;
            }
            let theta = yy.atan2(xx);
            let mut h: f64;
            if is_obverse {
                let f_r = (rn / 0.88).clamp(0.0, 1.0);
                h = 0.08 * f_r * f_r;

                let mut star_mod = 0.34 + 0.14 * (8.0 * theta).cos() + 0.04 * (16.0 * theta).cos();
                if star_mod < 0.05 {
                    star_mod = 0.05;
                }
                let star_height = (1.0 - rn / star_mod).clamp(0.0, 1.0);
                let v_star = 0.20 + 0.72 * star_height.powf(0.75);
                if v_star > h {
                    h = v_star;
                }

                let b_arg = 1.0 - (rn / 0.21).powi(2);
                let boss = b_arg.clamp(0.0, 1.0);
                let v_boss = 0.32 + 0.64 * boss.sqrt();
                if v_boss > h {
                    h = v_boss;
                }

                let g_arg = (rn - 0.155) / 0.012;
                h -= 0.38 * (-(g_arg * g_arg)).exp();

                let rb_arg = (rn - 0.68) / 0.055;
                let ring_band = (-(rb_arg * rb_arg)).exp();
                let c24 = (24.0 * theta).cos();
                let letter_blocks = if c24 > 0.0 { c24.powf(0.4) } else { 0.0 };
                let sc_arg = (rn - 0.68) / 0.014;
                let s48 = (48.0 * theta).sin();
                let serif_cut = 1.0 - 0.45 * (-(sc_arg * sc_arg)).exp() * (s48 * s48);
                let v_ring = 0.10 + 0.52 * ring_band * letter_blocks * serif_cut;
                if v_ring > h {
                    h = v_ring;
                }

                let db_arg = 1.0 - ((rn - 0.855) / 0.032).powi(2);
                if db_arg > 0.0 {
                    let dent_band = db_arg.min(1.0);
                    let c60 = (60.0 * theta).cos();
                    let denticles = if c60 > 0.0 { c60.sqrt() } else { 0.0 };
                    let v_dent = 0.12 + 0.48 * dent_band * denticles;
                    if v_dent > h {
                        h = v_dent;
                    }
                }

                let gm_arg = 1.0 - ((rn - 0.53) / 0.065).powi(2);
                let guilloche_mask = gm_arg.clamp(0.0, 1.0);
                let guilloche = 0.5 + 0.5 * (36.0 * theta + 18.0 * (6.0 * rn * pi).sin()).sin();
                let v_guil = 0.06 + 0.22 * guilloche_mask * guilloche;
                if v_guil > h {
                    h = v_guil;
                }
            } else {
                let f_r = (rn / 0.88).clamp(0.0, 1.0);
                h = 0.07 * f_r * f_r;

                let rays = 0.5 + 0.5 * (32.0 * theta).cos();
                let ray_env = (1.0 - (rn - 0.50).abs() / 0.34).clamp(0.0, 1.0);
                let v_ray = 0.08 + 0.24 * rays * ray_env;
                if v_ray > h {
                    h = v_ray;
                }

                let th_mod = theta - third_pi * (theta / third_pi).floor();
                let hex_r = rn / (0.30 / (th_mod - sixth_pi).cos());
                let hex_plate = ((1.0 - hex_r) * 8.0).clamp(0.0, 1.0);
                let dome = (1.0 - (rn / 0.30).powi(2)).clamp(0.0, 1.0) * 0.25;
                let mut crest = (0.58 + dome) * hex_plate;
                let cross_x = if yy.abs() < 0.18 * r_cut {
                    (-((xx / 0.22).powi(2))).exp()
                } else {
                    0.0
                };
                let cross_y = if xx.abs() < 0.18 * r_cut {
                    (-((yy / 0.22).powi(2))).exp()
                } else {
                    0.0
                };
                let c_max = cross_x.max(cross_y);
                crest -= 0.32 * c_max * hex_plate;
                if crest > h {
                    h = crest;
                }

                let wo_arg = (theta - half_pi) / 0.32;
                let wreath_open = 1.0 - (-(wo_arg * wo_arg)).exp();
                let wb_arg = (rn - 0.72) / 0.05;
                let wreath_band = (-(wb_arg * wb_arg)).exp() * wreath_open;
                let leaves = 0.55 + 0.45 * (28.0 * theta + 8.0 * wb_arg).sin();
                let v_wreath = 0.12 + 0.50 * wreath_band * leaves;
                if v_wreath > h {
                    h = v_wreath;
                }
            }

            dst_row[j] = h.clamp(0.0, 1.0) as f32;
        }
    };

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, row)| eval_row(i, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            eval_row(i, &mut out[i * nx..(i + 1) * nx]);
        }
    }

    out
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let mut i = idx;
    while i < 0 || i >= n {
        if i < 0 {
            i = -i - 1;
        }
        if i >= n {
            i = 2 * n - i - 1;
        }
    }
    i as usize
}

/// 2-pass separable Gaussian filter with reflect boundary mode matching `scipy.ndimage.gaussian_filter`.
pub fn gaussian_filter_2d(data: &[f32], ny: usize, nx: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 1e-6 || ny == 0 || nx == 0 {
        return data.to_vec();
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    if radius == 0 {
        return data.to_vec();
    }
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0_f64; klen];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0_f64;
    for k in 0..klen {
        let d = (k as isize - radius as isize) as f64;
        let w = (-d * d * inv_2s2).exp();
        kernel[k] = w;
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }

    // Pass 1: horizontal
    let mut tmp = vec![0.0_f32; ny * nx];
    let pass1_row = |i: usize, dst_row: &mut [f32]| {
        let src_row = &data[i * nx..(i + 1) * nx];
        for j in 0..nx {
            let mut acc = 0.0_f64;
            for (k, &w) in kernel.iter().enumerate() {
                let jj = reflect_index(j as isize + k as isize - radius as isize, nx);
                acc += (src_row[jj] as f64) * w;
            }
            dst_row[j] = acc as f32;
        }
    };

    #[cfg(feature = "parallel")]
    {
        tmp.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, row)| pass1_row(i, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            pass1_row(i, &mut tmp[i * nx..(i + 1) * nx]);
        }
    }

    // Pass 2: vertical
    let mut out = vec![0.0_f32; ny * nx];
    let pass2_row = |i: usize, dst_row: &mut [f32]| {
        for j in 0..nx {
            dst_row[j] = 0.0;
        }
        for (k, &w) in kernel.iter().enumerate() {
            let ii = reflect_index(i as isize + k as isize - radius as isize, ny);
            let src_row = &tmp[ii * nx..(ii + 1) * nx];
            let wf = w as f32;
            for j in 0..nx {
                dst_row[j] += src_row[j] * wf;
            }
        }
    };

    #[cfg(feature = "parallel")]
    {
        out.par_chunks_mut(nx)
            .enumerate()
            .for_each(|(i, row)| pass2_row(i, row));
    }
    #[cfg(not(feature = "parallel"))]
    {
        for i in 0..ny {
            pass2_row(i, &mut out[i * nx..(i + 1) * nx]);
        }
    }

    out
}

pub fn build_target_surface_z(
    norm_relief: &[f32],
    grid: &CoinGrid,
    setup: &SideReliefSetup,
) -> Vec<f32> {
    let z_rim_top = -setup.face_depth;
    if setup.surface_mode == "anisotropic" {
        let mut z_surf = vec![0.0_f32; norm_relief.len()];
        let z_rim = z_rim_top as f32;
        let has_proud_rim =
            setup.add_coin_rim && setup.rim_width > 0.0 && setup.top_offset > 0.0;
        let r_inner = if has_proud_rim {
            (grid.cut_radius() - setup.rim_width).max(0.0) as f32
        } else {
            0.0_f32
        };
        let z_inner = -(setup.face_depth + setup.top_offset) as f32;
        for idx in 0..norm_relief.len() {
            if grid.cut_mask[idx] {
                if has_proud_rim && grid.radius_map[idx] < r_inner {
                    z_surf[idx] = z_inner;
                } else {
                    z_surf[idx] = z_rim;
                }
            }
        }
        return z_surf;
    }

    let mut rel: Vec<f32> = if setup.invert_z {
        norm_relief.iter().map(|&v| 1.0 - v).collect()
    } else {
        norm_relief.to_vec()
    };

    if setup.smoothing_sigma > 0.05 {
        rel = gaussian_filter_2d(&rel, grid.ny, grid.nx, setup.smoothing_sigma);
    }

    let z_relief_top = -(setup.face_depth + setup.top_offset);
    let z_bottom = z_relief_top - setup.relief_depth;
    let z_span = z_relief_top - z_bottom;

    let r_cut = grid.cut_radius();
    let add_rim = setup.add_coin_rim && setup.rim_width > 0.0;
    let r_inner = (r_cut - setup.rim_width).max(0.0) as f32;
    let rim_top_eff = if (setup.rim_height_ratio - 1.0).abs() <= 1e-6 {
        z_rim_top as f32
    } else {
        (z_bottom + setup.rim_height_ratio * (z_rim_top - z_bottom)) as f32
    };

    let mut z_surf = vec![0.0_f32; rel.len()];
    for idx in 0..rel.len() {
        if !grid.cut_mask[idx] {
            z_surf[idx] = 0.0;
            continue;
        }
        let mut z = (z_bottom + (rel[idx] as f64) * z_span) as f32;
        if add_rim && grid.radius_map[idx] >= r_inner && rim_top_eff > z {
            z = rim_top_eff;
        }
        z_surf[idx] = z;
    }

    z_surf
}

/// Composite a single `mask_mode == "rim_only"` overlay layer directly onto `z_surf`
/// AFTER the raised coin rim has been built in `build_target_surface_z`.
///
/// Restricted strictly to `r >= r_inner && r <= r_blank` (within `grid.cut_mask`),
/// supporting `"subtract"` (deboss into rim top), `"add"` (emboss on rim),
/// `"max"`, and `"multiply"`.
pub fn apply_rim_only_overlay_to_z(
    z_surf: &mut [f32],
    ov_vals: &[f32],
    grid: &CoinGrid,
    setup: &SideReliefSetup,
    blend: &str,
    depth_mm: f64,
    is_signed: bool,
) {
    if blend == "anisotropic" {
        return;
    }
    if !setup.add_coin_rim || setup.rim_width <= 0.0 {
        return;
    }
    let n = z_surf.len();
    if n == 0 || ov_vals.len() != n || grid.radius_map.len() != n || grid.cut_mask.len() != n {
        return;
    }
    let r_blank = (grid.blank_radius() + 1e-4) as f32;
    let r_cut = grid.cut_radius();
    let rim_w = setup.rim_width.max(0.0);
    let r_inner = (r_cut - rim_w).max(0.0) as f32;
    let d = depth_mm as f32;

    for idx in 0..n {
        if !grid.cut_mask[idx] {
            continue;
        }
        let r = grid.radius_map[idx];
        if r < r_inner || r > r_blank {
            continue;
        }
        let ov = ov_vals[idx];
        if !ov.is_finite() {
            continue;
        }
        let z = z_surf[idx];
        z_surf[idx] = match blend {
            "subtract" => z - ov * d,
            "max" => z.max(z + ov * d),
            "multiply" => z - (1.0 - ov) * d,
            _ => {
                let delta = if is_signed {
                    (2.0 * ov - 1.0) * d
                } else {
                    ov * d
                };
                z + delta
            }
        };
    }
}

/// Evaluated per-layer scalar field, active mask, and per-island random orientation settings
/// for a single enabled `blend == "anisotropic"` overlay layer.
#[derive(Clone, Debug)]
pub struct AnisoOverlayLayerField {
    pub scalar: Vec<f32>,
    pub mask: Vec<u8>,
    pub mask_mode: String,
    pub island_random_enabled: bool,
    pub island_mode: String,
    pub island_threshold: f32,
    pub island_seed: u32,
}

/// Evaluate each enabled `blend == "anisotropic"` overlay layer individually in bottom-to-top
/// compositing order, preserving each layer's own per-island random orientation settings.
pub fn evaluate_anisotropic_overlay_layers<F>(
    base_norm: &[f32],
    grid: &CoinGrid,
    setup: &SideReliefSetup,
    region_filter: Option<&str>,
    clearance_mm: f64,
    mut eval_layer: F,
) -> Vec<AnisoOverlayLayerField>
where
    F: FnMut(&OverlayLayer, f64) -> Option<Vec<f32>>,
{
    let n = grid.ny * grid.nx;
    if n == 0 || base_norm.len() != n || grid.cut_mask.len() != n || grid.radius_map.len() != n {
        return Vec::new();
    }

    let layers: Vec<OverlayLayer> = setup
        .effective_overlay_layers()
        .into_iter()
        .filter(|l| {
            if l.blend != "anisotropic" {
                return false;
            }
            match region_filter {
                None => true,
                Some("rim_only") => l.mask_mode == "rim_only",
                Some("all") => l.mask_mode != "rim_only",
                Some(m) => l.mask_mode == m,
            }
        })
        .collect();

    if layers.is_empty() {
        return Vec::new();
    }

    let has_rim = setup.add_coin_rim && setup.rim_width > 0.0;
    let r_outer = grid.cut_radius();
    let r_inner = if has_rim {
        (r_outer - setup.rim_width).max(0.0)
    } else {
        r_outer
    };
    let eff_clear = clearance_mm.max(0.0);
    let r_rim_lo = (r_inner + eff_clear) as f32;
    let r_rim_hi = (r_outer - eff_clear) as f32;
    let r_inner_f32 = r_inner as f32;

    let mut out = Vec::with_capacity(layers.len());

    for layer in &layers {
        let base_r = if layer.mask_mode == "rim_only" || layer.source_type == "text" {
            r_outer.max(1.0)
        } else {
            r_inner.max(1.0)
        };
        let Some(ov_vals) = eval_layer(layer, base_r) else {
            continue;
        };
        if ov_vals.len() != n {
            continue;
        }

        let thresh = layer.field_threshold as f32;
        let is_rim = layer.mask_mode == "rim_only";
        let is_field = layer.mask_mode == "field_only";
        let is_model = layer.mask_mode == "model_only";

        let mut layer_scalar = vec![0.0_f32; n];
        let mut layer_mask = vec![0_u8; n];

        for idx in 0..n {
            if !grid.cut_mask[idx] {
                continue;
            }
            let r = grid.radius_map[idx];
            let active = if is_rim {
                has_rim && r_rim_lo < r_rim_hi && r >= r_rim_lo && r <= r_rim_hi
            } else {
                let in_inner = !has_rim || r < r_inner_f32;
                if !in_inner {
                    false
                } else if is_field {
                    base_norm[idx] <= thresh
                } else if is_model {
                    base_norm[idx] > thresh
                } else {
                    true
                }
            };
            if active {
                let v = ov_vals[idx];
                layer_scalar[idx] = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
                layer_mask[idx] = 1;
            }
        }
        out.push(AnisoOverlayLayerField {
            scalar: layer_scalar,
            mask: layer_mask,
            mask_mode: layer.mask_mode.clone(),
            island_random_enabled: layer.aniso_island_random_enabled,
            island_mode: layer.aniso_island_mode.clone(),
            island_threshold: layer.aniso_island_threshold as f32,
            island_seed: layer.aniso_island_seed,
        });
    }

    out
}

/// Evaluate enabled `blend == "anisotropic"` overlay layers and composite them into
/// `(aniso_scalar_norm: Vec<f32>, aniso_overlay_mask: Vec<u8>)` for the requested region.
///
/// - `region_filter = None`: combines all enabled `blend == "anisotropic"` layers on the side.
/// - `region_filter = Some("rim_only")`: selects only `mask_mode == "rim_only"` layers.
/// - `region_filter = Some("all")`: selects all non-`rim_only` layers.
/// - `region_filter = Some("field_only" | "model_only")`: selects layers with matching `mask_mode`.
///
/// `eval_layer(layer, base_radius_mm)` evaluates a single overlay layer into a `[0, 1]` `Vec<f32>`
/// of length `grid.ny * grid.nx` (supporting function, image, and text sources).
pub fn evaluate_anisotropic_overlay_field<F>(
    base_norm: &[f32],
    grid: &CoinGrid,
    setup: &SideReliefSetup,
    region_filter: Option<&str>,
    clearance_mm: f64,
    eval_layer: F,
) -> Option<(Vec<f32>, Vec<u8>)>
where
    F: FnMut(&OverlayLayer, f64) -> Option<Vec<f32>>,
{
    let per_layer = evaluate_anisotropic_overlay_layers(
        base_norm,
        grid,
        setup,
        region_filter,
        clearance_mm,
        eval_layer,
    );
    if per_layer.is_empty() {
        return None;
    }
    let n = grid.ny * grid.nx;
    let mut out_scalar = vec![0.0_f32; n];
    let mut out_mask = vec![0_u8; n];
    for lf in per_layer {
        for idx in 0..n {
            if lf.mask[idx] != 0 {
                out_scalar[idx] = lf.scalar[idx];
                out_mask[idx] = 1;
            }
        }
    }
    Some((out_scalar, out_mask))
}

/// Downsample 2D float32 array cleanly to at most `max_dim` (default 385) and encode as base64 little-endian f32 bytes.
pub fn encode_grid_f32_b64(
    arr: &[f32],
    ny: usize,
    nx: usize,
    max_dim: usize,
) -> (String, usize, usize) {
    if ny == 0 || nx == 0 || max_dim == 0 {
        return (String::new(), 0, 0);
    }
    let w = nx.min(max_dim);
    let h = ny.min(max_dim);

    let mut jj = Vec::with_capacity(w);
    if w == 1 {
        jj.push(0usize);
    } else {
        for c in 0..w {
            let idx = ((c as f64) * ((nx - 1) as f64) / ((w - 1) as f64)).round() as usize;
            jj.push(idx.min(nx - 1));
        }
    }

    let mut ii = Vec::with_capacity(h);
    if h == 1 {
        ii.push(0usize);
    } else {
        for r in 0..h {
            let idx = ((r as f64) * ((ny - 1) as f64) / ((h - 1) as f64)).round() as usize;
            ii.push(idx.min(ny - 1));
        }
    }

    let mut bytes = Vec::with_capacity(w * h * 4);
    for &r in &ii {
        let row_off = r * nx;
        for &c in &jj {
            bytes.extend_from_slice(&arr[row_off + c].to_le_bytes());
        }
    }

    let b64 = BASE64_STANDARD.encode(&bytes);
    (b64, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active_coverage_pct(norm: &[f32], grid: &CoinGrid) -> f64 {
        let mut inside = 0usize;
        let mut active = 0usize;
        for (i, &in_cut) in grid.cut_mask.iter().enumerate() {
            if in_cut {
                inside += 1;
                if norm[i] > 1e-4 {
                    active += 1;
                }
            }
        }
        if inside == 0 {
            0.0
        } else {
            100.0 * (active as f64) / (inside as f64)
        }
    }

    #[test]
    fn test_image_tiling_fills_coin_face() {
        let blank = BlankSetup {
            diameter: 40.0,
            grid_resolution: 0.25,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, MAX_GRID_SIDE);
        // Asymmetric ramp tile in [0.2, 1.0]
        let (ih, iw) = (16usize, 16usize);
        let mut img = vec![0.0_f32; ih * iw];
        for r in 0..ih {
            for c in 0..iw {
                img[r * iw + c] = 0.2 + 0.5 * (c as f32 / (iw - 1) as f32) + 0.3 * (r as f32 / (ih - 1) as f32);
            }
        }

        let setup_untiled = SideReliefSetup {
            scale_pct: 25.0,
            tile_input: false,
            ..SideReliefSetup::default()
        };
        let cov_untiled = active_coverage_pct(&sample_image_relief_transformed(&img, ih, iw, &grid, &setup_untiled), &grid);
        assert!(cov_untiled < 20.0, "expected untiled coverage < 20%, got {cov_untiled:.1}%");

        for &mirror in &[false, true] {
            let setup_tiled = SideReliefSetup {
                scale_pct: 25.0,
                tile_input: true,
                tile_mirror: mirror,
                ..SideReliefSetup::default()
            };
            let out = sample_image_relief_transformed(&img, ih, iw, &grid, &setup_tiled);
            let cov = active_coverage_pct(&out, &grid);
            assert!(cov > 90.0, "image tile_mirror={mirror}: expected coverage > 90%, got {cov:.1}%");
        }
    }

    #[test]
    fn test_mesh_tiling_fills_coin_face() {
        let blank = BlankSetup {
            diameter: 40.0,
            grid_resolution: 0.25,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, MAX_GRID_SIDE);
        // Simple 2-triangle slanted quad spanning [-5, 5] x [-5, 5] with Z in [0.5, 2.0]
        let tris: Vec<Triangle3> = vec![
            [[-5.0, -5.0, 0.5], [5.0, -5.0, 1.5], [5.0, 5.0, 2.0]],
            [[-5.0, -5.0, 0.5], [5.0, 5.0, 2.0], [-5.0, 5.0, 1.0]],
        ];

        let setup_untiled = SideReliefSetup {
            scale_pct: 25.0,
            tile_input: false,
            mesh_up_axis: "+Z".to_string(),
            ..SideReliefSetup::default()
        };
        let cov_untiled = active_coverage_pct(
            &mesh_to_normalized_relief(&tris, &grid, &setup_untiled, "obverse", "Y", false),
            &grid,
        );
        assert!(cov_untiled < 20.0, "expected untiled mesh coverage < 20%, got {cov_untiled:.1}%");

        for &mirror in &[false, true] {
            let setup_tiled = SideReliefSetup {
                scale_pct: 25.0,
                tile_input: true,
                tile_mirror: mirror,
                mesh_up_axis: "+Z".to_string(),
                ..SideReliefSetup::default()
            };
            let out = mesh_to_normalized_relief(&tris, &grid, &setup_tiled, "obverse", "Y", false);
            let cov = active_coverage_pct(&out, &grid);
            assert!(cov > 90.0, "mesh tile_mirror={mirror}: expected coverage > 90%, got {cov:.1}%");
        }
    }

    #[test]
    fn test_image_heightmap_z_floor_cutoff() {
        let blank = BlankSetup {
            diameter: 40.0,
            grid_resolution: 0.25,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, MAX_GRID_SIDE);
        // Horizontal linear ramp from 0.0 (left) to 1.0 (right)
        let (ih, iw) = (32usize, 32usize);
        let mut img = vec![0.0_f32; ih * iw];
        for r in 0..ih {
            for c in 0..iw {
                img[r * iw + c] = c as f32 / (iw - 1) as f32;
            }
        }

        // Untiled (50% scale so outer coin face is outside image footprint)
        let setup_base = SideReliefSetup {
            scale_pct: 50.0,
            tile_input: false,
            z_floor_pct: 0.0,
            ..SideReliefSetup::default()
        };
        let setup_cut = SideReliefSetup {
            z_floor_pct: 40.0,
            ..setup_base.clone()
        };
        let base = sample_image_relief_transformed(&img, ih, iw, &grid, &setup_base);
        let cut = sample_image_relief_transformed(&img, ih, iw, &grid, &setup_cut);

        let mut max_cut = 0.0_f32;
        for idx in 0..base.len() {
            let b = base[idx];
            let c = cut[idx];
            if c > max_cut {
                max_cut = c;
            }
            if !grid.cut_mask[idx] || b <= 0.4 + 1e-6 {
                assert!(c <= 1e-6, "expected clipped 0.0 for base={b}, got {c}");
            } else {
                let expected = ((b as f64 - 0.4) / 0.6).clamp(0.0, 1.0) as f32;
                assert!(
                    (c - expected).abs() < 1e-4,
                    "expected rescaled {expected} for base={b}, got {c}"
                );
            }
        }
        assert!(max_cut > 0.95, "expected peak near 1.0 after z_floor_pct, got {max_cut}");
        assert!(
            active_coverage_pct(&cut, &grid) < active_coverage_pct(&base, &grid) * 0.7,
            "expected z_floor_pct=40% to reduce active coverage"
        );

        // Tiled (both periodic and mirrored)
        for &mirror in &[false, true] {
            let setup_t_base = SideReliefSetup {
                scale_pct: 35.0,
                tile_input: true,
                tile_mirror: mirror,
                z_floor_pct: 0.0,
                ..SideReliefSetup::default()
            };
            let setup_t_cut = SideReliefSetup {
                z_floor_pct: 40.0,
                ..setup_t_base.clone()
            };
            let tb = sample_image_relief_transformed(&img, ih, iw, &grid, &setup_t_base);
            let tc = sample_image_relief_transformed(&img, ih, iw, &grid, &setup_t_cut);
            let mut tmax = 0.0_f32;
            for idx in 0..tb.len() {
                let b = tb[idx];
                let c = tc[idx];
                if c > tmax {
                    tmax = c;
                }
                let expected = if b <= 0.4 {
                    0.0_f32
                } else {
                    ((b as f64 - 0.4) / 0.6).clamp(0.0, 1.0) as f32
                };
                assert!(
                    (c - expected).abs() < 1e-4,
                    "tiled mirror={mirror}: expected {expected} for base={b}, got {c}"
                );
            }
            assert!(tmax > 0.95, "tiled mirror={mirror}: expected peak near 1.0, got {tmax}");
            assert!(
                active_coverage_pct(&tc, &grid) < active_coverage_pct(&tb, &grid) * 0.7,
                "tiled mirror={mirror}: expected z_floor_pct=40% to reduce active coverage"
            );
        }
    }

    #[test]
    fn test_rim_only_overlay_deboss_and_emboss() {
        let blank = BlankSetup {
            diameter: 40.0,
            grid_resolution: 0.5,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, MAX_GRID_SIDE);
        let setup = SideReliefSetup {
            add_coin_rim: true,
            rim_width: 2.0,
            face_depth: 0.2,
            top_offset: 0.1,
            relief_depth: 0.8,
            ..SideReliefSetup::default()
        };
        let n = grid.ny * grid.nx;
        let norm = vec![0.0_f32; n];
        let base_z = build_target_surface_z(&norm, &grid, &setup);

        // Uniform 1.0 overlay across entire grid
        let ov = vec![1.0_f32; n];
        let mut z_deboss = base_z.clone();
        apply_rim_only_overlay_to_z(&mut z_deboss, &ov, &grid, &setup, "subtract", 0.15, false);

        let mut z_emboss = base_z.clone();
        apply_rim_only_overlay_to_z(&mut z_emboss, &ov, &grid, &setup, "add", 0.10, false);

        let r_inner = (grid.cut_radius() - setup.rim_width) as f32;
        let r_blank = grid.blank_radius() as f32;
        let mut checked_rim = 0usize;
        let mut checked_inner = 0usize;
        for idx in 0..n {
            if !grid.cut_mask[idx] {
                continue;
            }
            let r = grid.radius_map[idx];
            if r >= r_inner && r <= r_blank + 1e-4 {
                checked_rim += 1;
                assert!(
                    (z_deboss[idx] - (base_z[idx] - 0.15)).abs() < 1e-5,
                    "rim pixel should be debossed by 0.15mm"
                );
                assert!(
                    (z_emboss[idx] - (base_z[idx] + 0.10)).abs() < 1e-5,
                    "rim pixel should be embossed by 0.10mm"
                );
            } else if r < r_inner - 1e-4 {
                checked_inner += 1;
                assert!(
                    (z_deboss[idx] - base_z[idx]).abs() < 1e-6,
                    "interior pixel must be untouched by rim_only deboss"
                );
                assert!(
                    (z_emboss[idx] - base_z[idx]).abs() < 1e-6,
                    "interior pixel must be untouched by rim_only emboss"
                );
            }
        }
        assert!(checked_rim > 10 && checked_inner > 10);
    }

    #[test]
    fn anisotropic_blend_leaves_target_z_flat_and_evaluates_rim_field() {
        let blank = BlankSetup {
            diameter: 40.0,
            thickness: 3.0,
            rim_margin: 0.0,
            grid_resolution: 0.5,
            ..BlankSetup::default()
        };
        let grid = create_coin_grid(&blank, 200);
        let mut layer = OverlayLayer::default();
        layer.id = "ov_aniso_rim".to_string();
        layer.enabled = true;
        layer.source_type = "function".to_string();
        layer.code = "sin(x)".to_string();
        layer.blend = "anisotropic".to_string();
        layer.mask_mode = "rim_only".to_string();
        layer.depth_mm = 0.2;

        let setup = SideReliefSetup {
            add_coin_rim: true,
            rim_width: 2.5,
            face_depth: 0.2,
            top_offset: 0.1,
            relief_depth: 0.8,
            func_overlays: vec![layer],
            ..SideReliefSetup::default()
        };
        let n = grid.ny * grid.nx;
        let norm = vec![0.0_f32; n];
        let base_z = build_target_surface_z(&norm, &grid, &setup);

        // 1. apply_rim_only_overlay_to_z must leave z_surf completely unchanged for blend="anisotropic"
        let ov_const = vec![1.0_f32; n];
        let mut z_after = base_z.clone();
        apply_rim_only_overlay_to_z(&mut z_after, &ov_const, &grid, &setup, "anisotropic", 0.2, false);
        for idx in 0..n {
            assert!(
                (z_after[idx] - base_z[idx]).abs() < 1e-6,
                "blend=anisotropic must not alter target_z"
            );
        }

        // 2. evaluate_anisotropic_overlay_field must produce varying scalar strictly on the rim annulus
        let res = evaluate_anisotropic_overlay_field(&norm, &grid, &setup, Some("rim_only"), 0.1, |_layer, base_r| {
            let mut vals = vec![0.0_f32; n];
            for iy in 0..grid.ny {
                for ix in 0..grid.nx {
                    let x_norm = (grid.xs[ix] as f64) / base_r;
                    vals[iy * grid.nx + ix] = (0.5 + 0.5 * x_norm.sin()) as f32;
                }
            }
            Some(vals)
        });
        let (scalar, mask) = res.expect("should evaluate anisotropic rim overlay");
        let r_inner = (grid.cut_radius() - setup.rim_width + 0.1) as f32;
        let r_outer = (grid.cut_radius() - 0.1) as f32;
        let mut active_cnt = 0usize;
        let mut s_min = f32::INFINITY;
        let mut s_max = f32::NEG_INFINITY;
        for idx in 0..n {
            let r = grid.radius_map[idx];
            if mask[idx] != 0 {
                assert!(grid.cut_mask[idx]);
                assert!(r >= r_inner - 1e-5 && r <= r_outer + 1e-5, "mask pixel outside rim annulus: r={r}");
                active_cnt += 1;
                s_min = s_min.min(scalar[idx]);
                s_max = s_max.max(scalar[idx]);
            }
        }
        assert!(active_cnt > 20, "expected active rim pixels, got {active_cnt}");
        assert!(s_max - s_min > 0.3, "expected varying scalar on rim, got [{s_min}, {s_max}]");
    }
}
