use crate::kernels::{
    evaluate_tool_profile_scalar, ToolProfileParams, TOOL_CODE_BALL, TOOL_CODE_FLAT,
    TOOL_CODE_TAPERED_BALL, TOOL_CODE_V_ENGRAVE,
};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

const BVH_LEAF_SIZE: usize = 8;
const INV_PHI: f64 = 0.618_033_988_749_894_9;
const INV_PHI2: f64 = 0.381_966_011_250_105_1;

/// Cache-friendly 32-byte 2D XY BVH node with Z upper-bound pruning.
#[derive(Clone, Copy, Debug)]
pub struct BvhNode {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub max_z: f32,
    /// Leaf: starting triangle index in `MeshDropCutterBvh::tris`.
    /// Internal: left child node index in `MeshDropCutterBvh::nodes`.
    pub left_or_first: u32,
    /// Internal: right child node index in `MeshDropCutterBvh::nodes`.
    pub right: u32,
    /// `0` for internal nodes; `> 0` for leaf triangle count.
    pub count: u32,
}

#[derive(Clone, Copy)]
struct TriMeta {
    idx: usize,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    max_z: f32,
    cx: f32,
    cy: f32,
}

/// 2D XY Bounding Volume Hierarchy for exact continuous drop-cutter evaluation
/// directly against coin-space triangle meshes.
#[derive(Clone, Debug)]
pub struct MeshDropCutterBvh {
    nodes: Vec<BvhNode>,
    tris: Vec<[[f32; 3]; 3]>,
    tri_bounds: Vec<[f32; 5]>, // [min_x, min_y, max_x, max_y, max_z]
}

impl MeshDropCutterBvh {
    /// Build a 2D XY BVH over coin-space triangles using median splits along
    /// the longest XY axis and leaf size 8.
    pub fn build(tris: &[[[f32; 3]; 3]]) -> Self {
        if tris.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris: Vec::new(),
                tri_bounds: Vec::new(),
            };
        }

        let mut meta: Vec<TriMeta> = tris
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let min_x = t[0][0].min(t[1][0]).min(t[2][0]);
                let max_x = t[0][0].max(t[1][0]).max(t[2][0]);
                let min_y = t[0][1].min(t[1][1]).min(t[2][1]);
                let max_y = t[0][1].max(t[1][1]).max(t[2][1]);
                let max_z = t[0][2].max(t[1][2]).max(t[2][2]);
                let cx = (t[0][0] + t[1][0] + t[2][0]) * (1.0 / 3.0);
                let cy = (t[0][1] + t[1][1] + t[2][1]) * (1.0 / 3.0);
                TriMeta {
                    idx,
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                    max_z,
                    cx,
                    cy,
                }
            })
            .collect();

        let est_nodes = (tris.len() / BVH_LEAF_SIZE).saturating_mul(2).max(1) + 4;
        let mut nodes = Vec::with_capacity(est_nodes);
        let mut ordered_tris = Vec::with_capacity(tris.len());
        let mut tri_bounds = Vec::with_capacity(tris.len());

        build_recursive(
            &mut meta,
            tris,
            &mut nodes,
            &mut ordered_tris,
            &mut tri_bounds,
        );

        Self {
            nodes,
            tris: ordered_tris,
            tri_bounds,
        }
    }

    pub fn num_triangles(&self) -> usize {
        self.tris.len()
    }

    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Evaluate exact continuous drop-cutter height at a single XY point.
    #[inline]
    pub fn eval_point(
        &self,
        px: f32,
        py: f32,
        params: &ToolProfileParams,
        z_floor: f32,
    ) -> f32 {
        if self.nodes.is_empty() {
            return z_floor;
        }

        let r_lim = (params.r_shank + params.radial_allowance) as f32 + 1e-5;
        let q_min_x = px - r_lim;
        let q_max_x = px + r_lim;
        let q_min_y = py - r_lim;
        let q_max_y = py + r_lim;

        let root = &self.nodes[0];
        if root.max_x < q_min_x
            || root.min_x > q_max_x
            || root.max_y < q_min_y
            || root.min_y > q_max_y
            || root.max_z <= z_floor
        {
            return z_floor;
        }

        let mut best = z_floor;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.max_z <= best {
                continue;
            }

            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                for idx in first..end {
                    let b = self.tri_bounds[idx];
                    if b[4] <= best
                        || b[2] < q_min_x
                        || b[0] > q_max_x
                        || b[3] < q_min_y
                        || b[1] > q_max_y
                    {
                        continue;
                    }
                    let z = eval_tool_vs_triangle(px, py, &self.tris[idx], params);
                    if z > best {
                        best = z;
                    }
                }
            } else {
                let li = node.left_or_first;
                let ri = node.right;
                let left = &self.nodes[li as usize];
                let right = &self.nodes[ri as usize];

                let hit_l = left.max_z > best
                    && left.max_x >= q_min_x
                    && left.min_x <= q_max_x
                    && left.max_y >= q_min_y
                    && left.min_y <= q_max_y;
                let hit_r = right.max_z > best
                    && right.max_x >= q_min_x
                    && right.min_x <= q_max_x
                    && right.max_y >= q_min_y
                    && right.min_y <= q_max_y;

                if hit_l && hit_r {
                    // Visit higher max_z child first to tighten `best` early
                    if left.max_z >= right.max_z {
                        stack[sp] = ri;
                        stack[sp + 1] = li;
                    } else {
                        stack[sp] = li;
                        stack[sp + 1] = ri;
                    }
                    sp += 2;
                } else if hit_l {
                    stack[sp] = li;
                    sp += 1;
                } else if hit_r {
                    stack[sp] = ri;
                    sp += 1;
                }
            }
        }

        best
    }

    /// Evaluate exact continuous drop-cutter heights for a batch of XY points.
    /// Parallelized with `rayon` when the `parallel` feature is enabled.
    pub fn eval_points(
        &self,
        pts_xy: &[[f32; 2]],
        params: ToolProfileParams,
        z_floor: f32,
    ) -> Vec<f32> {
        if pts_xy.is_empty() {
            return Vec::new();
        }
        if self.nodes.is_empty() {
            return vec![z_floor; pts_xy.len()];
        }

        #[cfg(feature = "parallel")]
        {
            pts_xy
                .par_iter()
                .map(|&[px, py]| self.eval_point(px, py, &params, z_floor))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            pts_xy
                .iter()
                .map(|&[px, py]| self.eval_point(px, py, &params, z_floor))
                .collect()
        }
    }
}

fn build_recursive(
    slice: &mut [TriMeta],
    src_tris: &[[[f32; 3]; 3]],
    nodes: &mut Vec<BvhNode>,
    ordered_tris: &mut Vec<[[f32; 3]; 3]>,
    tri_bounds: &mut Vec<[f32; 5]>,
) -> u32 {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;

    for m in slice.iter() {
        if m.min_x < min_x {
            min_x = m.min_x;
        }
        if m.min_y < min_y {
            min_y = m.min_y;
        }
        if m.max_x > max_x {
            max_x = m.max_x;
        }
        if m.max_y > max_y {
            max_y = m.max_y;
        }
        if m.max_z > max_z {
            max_z = m.max_z;
        }
    }

    let node_idx = nodes.len() as u32;
    if slice.len() <= BVH_LEAF_SIZE {
        let first = ordered_tris.len() as u32;
        for m in slice.iter() {
            ordered_tris.push(src_tris[m.idx]);
            tri_bounds.push([m.min_x, m.min_y, m.max_x, m.max_y, m.max_z]);
        }
        nodes.push(BvhNode {
            min_x,
            min_y,
            max_x,
            max_y,
            max_z,
            left_or_first: first,
            right: 0,
            count: slice.len() as u32,
        });
        return node_idx;
    }

    // Reserve slot for internal node
    nodes.push(BvhNode {
        min_x,
        min_y,
        max_x,
        max_y,
        max_z,
        left_or_first: 0,
        right: 0,
        count: 0,
    });

    let split_x = (max_x - min_x) >= (max_y - min_y);
    let mid = slice.len() / 2;
    if split_x {
        slice.select_nth_unstable_by(mid, |a, b| a.cx.total_cmp(&b.cx));
    } else {
        slice.select_nth_unstable_by(mid, |a, b| a.cy.total_cmp(&b.cy));
    }

    let (left_slice, right_slice) = slice.split_at_mut(mid);
    let left_idx = build_recursive(left_slice, src_tris, nodes, ordered_tris, tri_bounds);
    let right_idx = build_recursive(right_slice, src_tris, nodes, ordered_tris, tri_bounds);

    let node = &mut nodes[node_idx as usize];
    node.left_or_first = left_idx;
    node.right = right_idx;
    node_idx
}

/// Exact continuous drop-cutter evaluation of a tool profile positioned at `(px, py)`
/// against a single 3D triangle `tri`.
///
/// Returns `max_{(x, y) in tri, r <= r_lim} (z_tri(x, y) - T(r))`, or `f32::NEG_INFINITY`
/// if the triangle does not overlap the tool footprint.
#[inline]
pub fn eval_tool_vs_triangle(
    px: f32,
    py: f32,
    tri: &[[f32; 3]; 3],
    params: &ToolProfileParams,
) -> f32 {
    let r_lim = params.r_shank + params.radial_allowance;
    let r_lim_sq = r_lim * r_lim;

    let px = px as f64;
    let py = py as f64;

    let v0x = tri[0][0] as f64;
    let v0y = tri[0][1] as f64;
    let v0z = tri[0][2] as f64;
    let v1x = tri[1][0] as f64;
    let v1y = tri[1][1] as f64;
    let v1z = tri[1][2] as f64;
    let v2x = tri[2][0] as f64;
    let v2y = tri[2][1] as f64;
    let v2z = tri[2][2] as f64;

    let mut best = f64::NEG_INFINITY;

    // 1. Vertices
    let verts = [(v0x, v0y, v0z), (v1x, v1y, v1z), (v2x, v2y, v2z)];
    for &(vx, vy, vz) in &verts {
        let dx = vx - px;
        let dy = vy - py;
        let r_sq = dx * dx + dy * dy;
        if r_sq <= r_lim_sq + 1e-9 {
            let r = r_sq.sqrt().min(r_lim);
            let z = vz - evaluate_tool_profile_scalar(r, params);
            if z > best {
                best = z;
            }
        }
    }

    // 2. Edges: exact 1D maximization along P(t) = A + t*(B - A) intersected with disk r <= r_lim
    let edges = [(0usize, 1usize), (1, 2), (2, 0)];
    for &(ia, ib) in &edges {
        let (ax, ay, az) = verts[ia];
        let (bx, by, bz) = verts[ib];
        let dx = bx - ax;
        let dy = by - ay;
        let dz = bz - az;
        let a_q = dx * dx + dy * dy;
        if a_q <= 1e-18 {
            continue;
        }
        let fx = ax - px;
        let fy = ay - py;
        let b_q = fx * dx + fy * dy;
        let c_q = fx * fx + fy * fy;
        let disc = b_q * b_q - a_q * (c_q - r_lim_sq);
        if disc < 0.0 {
            continue;
        }
        let sqrt_disc = disc.sqrt();
        let t_lo = ((-b_q - sqrt_disc) / a_q).max(0.0);
        let t_hi = ((-b_q + sqrt_disc) / a_q).min(1.0);
        if t_lo > t_hi {
            continue;
        }

        if params.tool_type_code == TOOL_CODE_FLAT {
            let z_lo = az + t_lo * dz;
            let z_hi = az + t_hi * dz;
            let z_max = if z_lo >= z_hi { z_lo } else { z_hi };
            if z_max > best {
                best = z_max;
            }
            continue;
        }

        let eval_t = |t: f64| -> f64 {
            let ex = fx + t * dx;
            let ey = fy + t * dy;
            let r = ex.hypot(ey).min(r_lim);
            (az + t * dz) - evaluate_tool_profile_scalar(r, params)
        };

        let z_lo = eval_t(t_lo);
        if z_lo > best {
            best = z_lo;
        }
        let z_hi = eval_t(t_hi);
        if z_hi > best {
            best = z_hi;
        }
        let t_closest = (-b_q / a_q).clamp(t_lo, t_hi);
        let z_cl = eval_t(t_closest);
        if z_cl > best {
            best = z_cl;
        }

        // f(t) = az + t*dz - T(r(t)) is concave on [t_lo, t_hi], so golden-section search
        // converges to the exact global maximum.
        if t_hi - t_lo > 1e-12 {
            let mut lo = t_lo;
            let mut hi = t_hi;
            let mut c = lo + INV_PHI2 * (hi - lo);
            let mut d = lo + INV_PHI * (hi - lo);
            let mut fc = eval_t(c);
            let mut fd = eval_t(d);

            for _ in 0..28 {
                if fc < fd {
                    lo = c;
                    c = d;
                    fc = fd;
                    d = lo + INV_PHI * (hi - lo);
                    fd = eval_t(d);
                } else {
                    hi = d;
                    d = c;
                    fd = fc;
                    c = lo + INV_PHI2 * (hi - lo);
                    fc = eval_t(c);
                }
            }
            let z_opt = fc.max(fd).max(eval_t(0.5 * (lo + hi)));
            if z_opt > best {
                best = z_opt;
            }
        }
    }

    // 3. Triangle interior (plane center + analytic gradient tangency point)
    let e1x = v1x - v0x;
    let e1y = v1y - v0y;
    let e1z = v1z - v0z;
    let e2x = v2x - v0x;
    let e2y = v2y - v0y;
    let e2z = v2z - v0z;
    let det = e1x * e2y - e1y * e2x;

    if det.abs() > 1e-12 {
        let inv_det = 1.0 / det;
        let gx = (e1z * e2y - e2z * e1y) * inv_det;
        let gy = (e1x * e2z - e2x * e1z) * inv_det;

        let point_in_tri = |x: f64, y: f64| -> bool {
            let dxp = x - v0x;
            let dyp = y - v0y;
            let u = (dxp * e2y - dyp * e2x) * inv_det;
            let v = (e1x * dyp - e1y * dxp) * inv_det;
            u >= -1e-9 && v >= -1e-9 && (u + v) <= 1.0 + 1e-9
        };

        let z_plane = |x: f64, y: f64| -> f64 { v0z + gx * (x - v0x) + gy * (y - v0y) };

        // Check tool center (r = 0, T(0) = 0)
        if point_in_tri(px, py) {
            let z0 = z_plane(px, py);
            if z0 > best {
                best = z0;
            }
        }

        // Check analytic tangency / rim contact point along uphill plane gradient
        let g = gx.hypot(gy);
        if g > 1e-12 {
            let a = params.radial_allowance;
            let r_star = match params.tool_type_code {
                TOOL_CODE_FLAT => r_lim,
                TOOL_CODE_BALL => {
                    let rad = params.r_shank.max(1e-5);
                    let rc = rad * g / (1.0 + g * g).sqrt();
                    (a + rc).min(r_lim)
                }
                TOOL_CODE_V_ENGRAVE => {
                    let cot = 1.0 / params.half_ang_rad.tan();
                    if g >= cot {
                        r_lim
                    } else {
                        (a + params.r_tip).min(r_lim)
                    }
                }
                TOOL_CODE_TAPERED_BALL => {
                    let cot = 1.0 / params.half_ang_rad.tan();
                    if g >= cot {
                        r_lim
                    } else {
                        let rc = params.r_tip * g / (1.0 + g * g).sqrt();
                        (a + rc).min(r_lim)
                    }
                }
                _ => r_lim,
            };

            let cx = px + r_star * (gx / g);
            let cy = py + r_star * (gy / g);
            if point_in_tri(cx, cy) {
                let z = z_plane(cx, cy) - evaluate_tool_profile_scalar(r_star, params);
                if z > best {
                    best = z;
                }
            }
        }
    }

    best as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tilted ramp (`x in [-5, 0]`, slope `m`, ending at `z = 0` at `x = 0`)
    /// + vertical step (`x = 0`, `z: 0 -> step_z`)
    /// + flat upper plateau (`x in [0, 5]`, `z = step_z`).
    fn build_ramp_and_step_mesh(slope: f32, step_z: f32) -> Vec<[[f32; 3]; 3]> {
        let z_left = -5.0 * slope;
        let y0 = -5.0_f32;
        let y1 = 5.0_f32;

        vec![
            // Tilted ramp (2 triangles)
            [[-5.0, y0, z_left], [0.0, y0, 0.0], [0.0, y1, 0.0]],
            [[-5.0, y0, z_left], [0.0, y1, 0.0], [-5.0, y1, z_left]],
            // Vertical step wall at x = 0 (2 triangles)
            [[0.0, y0, 0.0], [0.0, y0, step_z], [0.0, y1, step_z]],
            [[0.0, y0, 0.0], [0.0, y1, step_z], [0.0, y1, 0.0]],
            // Flat upper plateau (2 triangles)
            [[0.0, y0, step_z], [5.0, y0, step_z], [5.0, y1, step_z]],
            [[0.0, y0, step_z], [5.0, y1, step_z], [0.0, y1, step_z]],
        ]
    }

    /// Exact analytical 1D drop-cutter height for the ramp (`x in [-5, 0]`, `z = slope * x`)
    /// + vertical step (`x = 0`, `z = step_z`) + flat plateau (`x in [0, 5]`, `z = step_z`).
    fn exact_ramp_step_height(
        px: f64,
        slope: f64,
        step_z: f64,
        params: &ToolProfileParams,
        z_floor: f64,
    ) -> f64 {
        let r_lim = params.r_shank + params.radial_allowance;
        let mut best = z_floor;

        // 1. Contribution from flat plateau + vertical step top edge (x in [0, 5], z = step_z)
        if px >= 0.0 && px <= 5.0 {
            best = best.max(step_z);
        } else if px < 0.0 && (-px) <= r_lim {
            best = best.max(step_z - evaluate_tool_profile_scalar(-px, params));
        }

        // 2. Contribution from tilted ramp (x in [-5, 0], z = slope * x)
        let x_lo = (px - r_lim).max(-5.0);
        let x_hi = (px + r_lim).min(0.0);
        if x_lo <= x_hi {
            // Exact optimal contact point on ramp along +x (uphill)
            let a = params.radial_allowance;
            let r_star = match params.tool_type_code {
                TOOL_CODE_FLAT => r_lim,
                TOOL_CODE_BALL => {
                    let rad = params.r_shank.max(1e-5);
                    (a + rad * slope / (1.0 + slope * slope).sqrt()).min(r_lim)
                }
                TOOL_CODE_V_ENGRAVE => {
                    let cot = 1.0 / params.half_ang_rad.tan();
                    if slope >= cot {
                        r_lim
                    } else {
                        (a + params.r_tip).min(r_lim)
                    }
                }
                TOOL_CODE_TAPERED_BALL => {
                    let cot = 1.0 / params.half_ang_rad.tan();
                    if slope >= cot {
                        r_lim
                    } else {
                        (a + params.r_tip * slope / (1.0 + slope * slope).sqrt()).min(r_lim)
                    }
                }
                _ => r_lim,
            };

            let x_opt = (px + r_star).clamp(x_lo, x_hi);
            for x in [x_lo, x_hi, x_opt] {
                let r = (x - px).abs().min(r_lim);
                let z = slope * x - evaluate_tool_profile_scalar(r, params);
                if z > best {
                    best = z;
                }
            }
        }

        best
    }

    #[test]
    fn test_bvh_ramp_and_step_all_four_tools() {
        let slope = 0.35_f32;
        let step_z = 0.5_f32;
        let z_floor = -3.0_f32;
        let tris = build_ramp_and_step_mesh(slope, step_z);
        let bvh = MeshDropCutterBvh::build(&tris);
        assert_eq!(bvh.num_triangles(), 6);

        // Sample points across ramp, vertical step transition, and flat plateau
        let pts: Vec<[f32; 2]> = (-40..=40)
            .map(|k| [k as f32 * 0.1, (k % 5) as f32 * 0.2])
            .collect();

        let cases = [
            (
                "FLAT",
                ToolProfileParams {
                    tool_type_code: TOOL_CODE_FLAT,
                    r_shank: 0.5,
                    r_tip: 0.0,
                    half_ang_rad: 15.0_f64.to_radians(),
                    radial_allowance: 0.0,
                },
            ),
            (
                "BALL",
                ToolProfileParams {
                    tool_type_code: TOOL_CODE_BALL,
                    r_shank: 0.5,
                    r_tip: 0.0,
                    half_ang_rad: 15.0_f64.to_radians(),
                    radial_allowance: 0.0,
                },
            ),
            (
                "V_ENGRAVE",
                ToolProfileParams {
                    tool_type_code: TOOL_CODE_V_ENGRAVE,
                    r_shank: 1.5,
                    r_tip: 0.1,
                    half_ang_rad: 15.0_f64.to_radians(),
                    radial_allowance: 0.0,
                },
            ),
            (
                "TAPERED_BALL",
                ToolProfileParams {
                    tool_type_code: TOOL_CODE_TAPERED_BALL,
                    r_shank: 1.5,
                    r_tip: 0.25,
                    half_ang_rad: 5.0_f64.to_radians(),
                    radial_allowance: 0.05,
                },
            ),
        ];

        for (name, params) in cases {
            let zs = bvh.eval_points(&pts, params, z_floor);
            assert_eq!(zs.len(), pts.len());
            let mut max_abs_err = 0.0_f64;
            let mut max_gouge = 0.0_f64;
            for (&[px, _py], &z_bvh) in pts.iter().zip(zs.iter()) {
                let z_exact = exact_ramp_step_height(
                    px as f64,
                    slope as f64,
                    step_z as f64,
                    &params,
                    z_floor as f64,
                );
                let err = (z_bvh as f64 - z_exact).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
                let gouge = z_exact - z_bvh as f64;
                if gouge > max_gouge {
                    max_gouge = gouge;
                }
            }
            assert!(
                max_abs_err < 1e-4,
                "{name}: max_abs_err={max_abs_err:.6e} exceeded 1e-4"
            );
            assert!(
                max_gouge < 1e-5,
                "{name}: gouge={max_gouge:.6e} detected (zero gouge required)"
            );
        }
    }

    #[test]
    fn test_bvh_steep_ramp_flank_contact() {
        // Steep ramp with slope = 4.0 > cot(30 deg) = 1.732 so V_ENGRAVE and TAPERED_BALL
        // contact on the conical flank / shank rim.
        let slope = 4.0_f32;
        let step_z = 0.5_f32;
        let z_floor = -25.0_f32;
        let tris = build_ramp_and_step_mesh(slope, step_z);
        let bvh = MeshDropCutterBvh::build(&tris);

        let pts: Vec<[f32; 2]> = (-30..=15).map(|k| [k as f32 * 0.1, 0.0]).collect();

        for (name, params) in [
            (
                "V_ENGRAVE_STEEP",
                ToolProfileParams {
                    tool_type_code: TOOL_CODE_V_ENGRAVE,
                    r_shank: 0.6,
                    r_tip: 0.05,
                    half_ang_rad: 30.0_f64.to_radians(),
                    radial_allowance: 0.0,
                },
            ),
            (
                "TAPERED_BALL_STEEP",
                ToolProfileParams {
                    tool_type_code: TOOL_CODE_TAPERED_BALL,
                    r_shank: 0.6,
                    r_tip: 0.15,
                    half_ang_rad: 30.0_f64.to_radians(),
                    radial_allowance: 0.0,
                },
            ),
        ] {
            let zs = bvh.eval_points(&pts, params, z_floor);
            for (&[px, _], &z_bvh) in pts.iter().zip(zs.iter()) {
                let z_exact = exact_ramp_step_height(
                    px as f64,
                    slope as f64,
                    step_z as f64,
                    &params,
                    z_floor as f64,
                );
                let err = (z_bvh as f64 - z_exact).abs();
                assert!(
                    err < 1e-4,
                    "{name} at x={px}: z_bvh={z_bvh}, z_exact={z_exact}, err={err}"
                );
            }
        }
    }

    #[test]
    fn test_bvh_empty_and_large_mesh_split() {
        let empty = MeshDropCutterBvh::build(&[]);
        let params = ToolProfileParams {
            tool_type_code: TOOL_CODE_BALL,
            r_shank: 0.5,
            r_tip: 0.0,
            half_ang_rad: 0.25,
            radial_allowance: 0.0,
        };
        assert_eq!(empty.eval_points(&[[0.0, 0.0]], params, -2.0), vec![-2.0]);

        // Build a 10x10 quad grid (200 triangles) to exercise multi-level BVH splits
        let mut tris = Vec::with_capacity(200);
        for i in 0..10 {
            for j in 0..10 {
                let x0 = j as f32;
                let x1 = (j + 1) as f32;
                let y0 = i as f32;
                let y1 = (i + 1) as f32;
                let z = 0.1 * (i + j) as f32;
                tris.push([[x0, y0, z], [x1, y0, z], [x1, y1, z]]);
                tris.push([[x0, y0, z], [x1, y1, z], [x0, y1, z]]);
            }
        }
        let bvh = MeshDropCutterBvh::build(&tris);
        assert!(bvh.num_nodes() > 1, "expected multi-node BVH");
        let z = bvh.eval_points(&[[5.5, 5.5], [100.0, 100.0]], params, -1.0);
        assert!((z[0] - 1.0).abs() < 1e-4, "expected 1.0, got {}", z[0]);
        assert_eq!(z[1], -1.0);
    }
}
