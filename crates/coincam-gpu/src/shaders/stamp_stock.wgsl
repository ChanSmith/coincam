// Zero-atomic 64x64 tiled spatial-binned continuous toolpath stamper.
// Each non-empty 64x64 tile is processed by 8x8 workgroups of 8x8 threads.
// Segments are staged in var<workgroup> in chunks of 64; each thread updates
// stock_z[idx] in registers and writes back once (zero atomics, deterministic).

const TOOL_CODE_FLAT: u32 = 0u;
const TOOL_CODE_BALL: u32 = 1u;
const TOOL_CODE_V_ENGRAVE: u32 = 2u;
const TOOL_CODE_TAPERED_BALL: u32 = 3u;

struct StampParams {
    ny: u32,
    nx: u32,
    tiles_x: u32,
    tool_code: u32,
    x0: f32,
    y0: f32,
    dx: f32,
    r_shank: f32,
    r_tip: f32,
    half_ang_rad: f32,
    tan_half_ang: f32,
    inv_tan_half_ang: f32,
    r_trans: f32,
    z_trans: f32,
    radial_allowance: f32,
    _pad0: f32,
};

struct GpuSegment {
    xs: f32,
    ys: f32,
    zs: f32,
    dx_s: f32,
    dy_s: f32,
    dz_s: f32,
    len_sq: f32,
    r_cut_sq: f32,
};

@group(0) @binding(0) var<uniform> params: StampParams;
@group(0) @binding(1) var<storage, read> segs: array<GpuSegment>;
@group(0) @binding(2) var<storage, read> active_tiles: array<u32>;
@group(0) @binding(3) var<storage, read> tile_starts: array<u32>;
@group(0) @binding(4) var<storage, read> tile_counts: array<u32>;
@group(0) @binding(5) var<storage, read> tile_seg_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> stock_z: array<f32>;

var<workgroup> smem_segs: array<GpuSegment, 64>;

fn eval_tool_profile(r: f32) -> f32 {
    let r_lim = params.r_shank + params.radial_allowance;
    if (r > r_lim + 1e-6) {
        return 1e9;
    }
    let rc = clamp(r - params.radial_allowance, 0.0, params.r_shank);

    if (params.tool_code == TOOL_CODE_FLAT) {
        return 0.0;
    }
    if (params.tool_code == TOOL_CODE_BALL) {
        let rad = max(params.r_shank, 1e-5);
        let rem = max(0.0, (rad - rc) * (rad + rc));
        return rad - sqrt(rem);
    }
    if (params.tool_code == TOOL_CODE_V_ENGRAVE) {
        if (rc <= params.r_tip) {
            return 0.0;
        }
        return (rc - params.r_tip) * params.inv_tan_half_ang;
    }
    if (params.tool_code == TOOL_CODE_TAPERED_BALL) {
        let r_ball = params.r_tip;
        if (rc <= params.r_trans) {
            let rem = max(0.0, (r_ball - rc) * (r_ball + rc));
            return r_ball - sqrt(rem);
        }
        return params.z_trans + (rc - params.r_trans) * params.inv_tan_half_ang;
    }
    return 0.0;
}

fn eval_continuous_segment_cut_z(gx: f32, gy: f32, cur_z: f32, s: GpuSegment) -> f32 {
    let vx0 = gx - s.xs;
    let vy0 = gy - s.ys;

    if (s.len_sq <= 1e-10) {
        let pz = select(s.zs + s.dz_s, s.zs, s.dz_s >= 0.0);
        if (cur_z <= pz) {
            return cur_z;
        }
        let r_sq = vx0 * vx0 + vy0 * vy0;
        if (r_sq > s.r_cut_sq) {
            return cur_z;
        }
        let cand = pz + eval_tool_profile(sqrt(r_sq));
        return min(cur_z, cand);
    }

    let inv_len_sq = 1.0 / s.len_sq;
    let t_raw = fma(vx0, s.dx_s, vy0 * s.dy_s) * inv_len_sq;
    let t_proj = clamp(t_raw, 0.0, 1.0);

    // Constant-Z segment fast path
    if (abs(s.dz_s) <= 1e-5) {
        let pz = s.zs + t_proj * s.dz_s;
        if (cur_z <= pz) {
            return cur_z;
        }
        let rx = vx0 - t_proj * s.dx_s;
        let ry = vy0 - t_proj * s.dy_s;
        let r_sq = rx * rx + ry * ry;
        if (r_sq > s.r_cut_sq) {
            return cur_z;
        }
        if (params.tool_code == TOOL_CODE_FLAT && params.radial_allowance <= 0.0) {
            return min(cur_z, pz);
        }
        if (params.tool_code == TOOL_CODE_BALL && params.radial_allowance <= 0.0) {
            let rad = max(params.r_shank, 1e-5);
            let r = min(sqrt(r_sq), rad);
            let rem = max(0.0, (rad - r) * (rad + r));
            let cand = pz + rad - sqrt(rem);
            return min(cur_z, cand);
        }
        let cand = pz + eval_tool_profile(sqrt(r_sq));
        return min(cur_z, cand);
    }

    // Sloped 3D segment
    let inv_len = sqrt(inv_len_sq);
    let cross = fma(vx0, s.dy_s, -vy0 * s.dx_s);
    let d_perp = abs(cross) * inv_len;
    let d_perp_sq = d_perp * d_perp;
    if (d_perp_sq > s.r_cut_sq) {
        return cur_z;
    }

    let r_cut = sqrt(s.r_cut_sq);
    let dt_max = sqrt(max(0.0, (r_cut - d_perp) * (r_cut + d_perp))) * inv_len;
    let t_lo = max(0.0, t_raw - dt_max);
    let t_hi = min(1.0, t_raw + dt_max);
    if (t_lo > t_hi) {
        return cur_z;
    }

    var best = cur_z;

    // 1. Closest-XY projection point t_proj
    let pz0 = s.zs + t_proj * s.dz_s;
    if (pz0 < best) {
        let rx0 = vx0 - t_proj * s.dx_s;
        let ry0 = vy0 - t_proj * s.dy_s;
        let r_sq0 = rx0 * rx0 + ry0 * ry0;
        if (r_sq0 <= s.r_cut_sq) {
            let c0 = pz0 + eval_tool_profile(sqrt(r_sq0));
            best = min(best, c0);
        }
    }

    // 2. Deeper boundary of tool contact interval
    let t_deep = select(t_lo, t_hi, s.dz_s < 0.0);
    if (abs(t_deep - t_proj) > 1e-6) {
        let pzd = s.zs + t_deep * s.dz_s;
        if (pzd < best) {
            let rxd = vx0 - t_deep * s.dx_s;
            let ryd = vy0 - t_deep * s.dy_s;
            let r_sqd = rxd * rxd + ryd * ryd;
            if (r_sqd <= s.r_cut_sq) {
                let cd = pzd + eval_tool_profile(sqrt(r_sqd));
                best = min(best, cd);
            }
        }
    }

    // 3. Swept-envelope tangency point for sloped 3D moves
    if (s.dz_s * s.dz_s > 0.0004 * s.len_sq) {
        if (params.tool_code == TOOL_CODE_BALL && params.radial_allowance <= 0.0) {
            let rad = max(params.r_shank, 1e-5);
            let rem_b = (rad - d_perp) * (rad + d_perp);
            if (rem_b > 0.0) {
                let s_opt = -(s.dz_s / sqrt(s.len_sq + s.dz_s * s.dz_s)) * sqrt(rem_b);
                let t_opt = clamp(t_raw + s_opt * inv_len, t_lo, t_hi);
                let pzo = s.zs + t_opt * s.dz_s;
                if (pzo < best) {
                    let rxo = vx0 - t_opt * s.dx_s;
                    let ryo = vy0 - t_opt * s.dy_s;
                    let co = pzo + eval_tool_profile(sqrt(rxo * rxo + ryo * ryo));
                    best = min(best, co);
                }
            }
        } else {
            let r_feat = select(params.r_shank, params.r_tip, params.r_tip > 0.0) + params.radial_allowance;
            let rem_f = (r_feat - d_perp) * (r_feat + d_perp);
            if (rem_f > 0.0) {
                let dt_f = sqrt(rem_f) * inv_len;
                let t_tip_raw = select(t_raw - dt_f, t_raw + dt_f, s.dz_s < 0.0);
                let t_tip = clamp(t_tip_raw, t_lo, t_hi);
                let pzt = s.zs + t_tip * s.dz_s;
                if (pzt < best) {
                    let rxt = vx0 - t_tip * s.dx_s;
                    let ryt = vy0 - t_tip * s.dy_s;
                    let ct = pzt + eval_tool_profile(sqrt(rxt * rxt + ryt * ryt));
                    best = min(best, ct);
                }
            }

            let t_mid = 0.5 * (t_proj + t_deep);
            let pzm = s.zs + t_mid * s.dz_s;
            if (pzm < best) {
                let rxm = vx0 - t_mid * s.dx_s;
                let rym = vy0 - t_mid * s.dy_s;
                let cm = pzm + eval_tool_profile(sqrt(rxm * rxm + rym * rym));
                best = min(best, cm);
            }
        }
    }

    return best;
}

@compute @workgroup_size(8, 8, 1)
fn stamp_stock_tiled(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let active_idx = wg_id.x;
    let tile_idx = active_tiles[active_idx];
    let ti = tile_idx / params.tiles_x;
    let tj = tile_idx % params.tiles_x;

    let py = ti * 64u + wg_id.y * 8u + local_id.y;
    let px = tj * 64u + wg_id.z * 8u + local_id.x;
    let in_bounds = (py < params.ny) && (px < params.nx);

    let out_idx = py * params.nx + px;
    var cur_z: f32 = 0.0;
    if (in_bounds) {
        cur_z = stock_z[out_idx];
    }

    let gx = params.x0 + f32(px) * params.dx;
    let gy = params.y0 + f32(py) * params.dx;

    let start = tile_starts[active_idx];
    let count = tile_counts[active_idx];
    let tid = local_id.y * 8u + local_id.x;

    for (var base: u32 = 0u; base < count; base += 64u) {
        let chunk_len = min(64u, count - base);
        if (tid < chunk_len) {
            let seg_id = tile_seg_ids[start + base + tid];
            smem_segs[tid] = segs[seg_id];
        }
        workgroupBarrier();

        if (in_bounds) {
            for (var k: u32 = 0u; k < chunk_len; k += 1u) {
                let s = smem_segs[k];
                let z_min_s = min(s.zs, s.zs + s.dz_s);
                if (cur_z <= z_min_s) {
                    continue;
                }
                cur_z = eval_continuous_segment_cut_z(gx, gy, cur_z, s);
            }
        }
        workgroupBarrier();
    }

    if (in_bounds) {
        stock_z[out_idx] = cur_z;
    }
}
