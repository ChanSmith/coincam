// Unified morphological dilation (is_erosion == 0) & erosion (is_erosion == 1) compute shaders.
// Supports both small-radius (R <= 20) 16x16 shared-memory halo path and
// large-radius (R > 20) 8x8 block-pruned hierarchy path (w8 + box_extrema + b_full_flat).

struct OffsetItem {
    di: i32,
    dj: i32,
    dz: f32,
    _pad: u32,
};

struct KernelBlock {
    di0: i32,
    dj0: i32,
    start: u32,
    end: u32,
    dz_min: f32,
    full_flat: u32,
    _pad0: u32,
    _pad1: u32,
};

struct SmallParams {
    ny: u32,
    nx: u32,
    n_k: u32,
    radius: u32,
    is_erosion: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct PrepParams {
    ny: u32,
    nx: u32,
    pad_top: u32,
    pad_left: u32,
    hp_ny: u32,
    hp_nx: u32,
    wy: u32,
    wx: u32,
    max_r: u32,
    is_erosion: u32,
    _pad0: u32,
    _pad1: u32,
};

struct LargeParams {
    ny: u32,
    nx: u32,
    hp_nx: u32,
    wx: u32,
    pad_top: u32,
    pad_left: u32,
    n_blocks: u32,
    is_erosion: u32,
};

// -----------------------------------------------------------------------------
// 1. Small-radius path (R <= 20): 16x16 workgroup with shared-memory halo
//    Max tile size: (16 + 40)^2 = 3136 f32s = 12,544 bytes (< 16 KB WebGPU limit)
// -----------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> small_params: SmallParams;
@group(0) @binding(1) var<storage, read> small_h_in: array<f32>;
@group(0) @binding(2) var<storage, read> small_offsets: array<OffsetItem>;
@group(0) @binding(3) var<storage, read_write> small_h_out: array<f32>;

var<workgroup> smem_tile: array<f32, 3136>;

@compute @workgroup_size(16, 16, 1)
fn contact_z_small(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let r = small_params.radius;
    let tile_w = 16u + 2u * r;
    let total = tile_w * tile_w;
    let base_y = i32(wg_id.y * 16u) - i32(r);
    let base_x = i32(wg_id.x * 16u) - i32(r);
    let ny_i = i32(small_params.ny);
    let nx_i = i32(small_params.nx);

    let tid = local_id.y * 16u + local_id.x;
    for (var idx = tid; idx < total; idx += 256u) {
        let sy = idx / tile_w;
        let sx = idx % tile_w;
        let gy = clamp(base_y + i32(sy), 0, ny_i - 1);
        let gx = clamp(base_x + i32(sx), 0, nx_i - 1);
        smem_tile[idx] = small_h_in[u32(gy) * small_params.nx + u32(gx)];
    }

    workgroupBarrier();

    let py = wg_id.y * 16u + local_id.y;
    let px = wg_id.x * 16u + local_id.x;
    if (py >= small_params.ny || px >= small_params.nx) {
        return;
    }

    let cy = i32(local_id.y + r);
    let cx = i32(local_id.x + r);
    let tw_i = i32(tile_w);
    let n_k = small_params.n_k;

    if (small_params.is_erosion == 0u) {
        var best: f32 = -1e9;
        for (var k: u32 = 0u; k < n_k; k += 1u) {
            let o = small_offsets[k];
            let v = smem_tile[u32((cy + o.di) * tw_i + (cx + o.dj))] - o.dz;
            best = max(best, v);
        }
        small_h_out[py * small_params.nx + px] = best;
    } else {
        var best: f32 = 1e9;
        for (var k: u32 = 0u; k < n_k; k += 1u) {
            let o = small_offsets[k];
            let v = smem_tile[u32((cy - o.di) * tw_i + (cx - o.dj))] + o.dz;
            best = min(best, v);
        }
        small_h_out[py * small_params.nx + px] = best;
    }
}

// -----------------------------------------------------------------------------
// 2. Large-radius prep passes (h_pad, row8, w8, box_horiz, box_vert)
// -----------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> prep_params: PrepParams;
@group(0) @binding(1) var<storage, read> prep_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> prep_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn build_h_pad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (r >= prep_params.hp_ny || c >= prep_params.hp_nx) {
        return;
    }
    let gy = clamp(i32(r) - i32(prep_params.pad_top), 0, i32(prep_params.ny) - 1);
    let gx = clamp(i32(c) - i32(prep_params.pad_left), 0, i32(prep_params.nx) - 1);
    prep_out[r * prep_params.hp_nx + c] = prep_in[u32(gy) * prep_params.nx + u32(gx)];
}

@compute @workgroup_size(16, 16, 1)
fn build_row8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (r >= prep_params.hp_ny || c >= prep_params.wx) {
        return;
    }
    let base = r * prep_params.hp_nx + c;
    let a0 = prep_in[base];
    let a1 = prep_in[base + 1u];
    let a2 = prep_in[base + 2u];
    let a3 = prep_in[base + 3u];
    let a4 = prep_in[base + 4u];
    let a5 = prep_in[base + 5u];
    let a6 = prep_in[base + 6u];
    let a7 = prep_in[base + 7u];
    if (prep_params.is_erosion == 0u) {
        let m0 = max(max(a0, a1), max(a2, a3));
        let m1 = max(max(a4, a5), max(a6, a7));
        prep_out[r * prep_params.wx + c] = max(m0, m1);
    } else {
        let m0 = min(min(a0, a1), min(a2, a3));
        let m1 = min(min(a4, a5), min(a6, a7));
        prep_out[r * prep_params.wx + c] = min(m0, m1);
    }
}

@compute @workgroup_size(16, 16, 1)
fn build_w8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (r >= prep_params.wy || c >= prep_params.wx) {
        return;
    }
    let wx = prep_params.wx;
    let a0 = prep_in[r * wx + c];
    let a1 = prep_in[(r + 1u) * wx + c];
    let a2 = prep_in[(r + 2u) * wx + c];
    let a3 = prep_in[(r + 3u) * wx + c];
    let a4 = prep_in[(r + 4u) * wx + c];
    let a5 = prep_in[(r + 5u) * wx + c];
    let a6 = prep_in[(r + 6u) * wx + c];
    let a7 = prep_in[(r + 7u) * wx + c];
    if (prep_params.is_erosion == 0u) {
        let m0 = max(max(a0, a1), max(a2, a3));
        let m1 = max(max(a4, a5), max(a6, a7));
        prep_out[r * wx + c] = max(m0, m1);
    } else {
        let m0 = min(min(a0, a1), min(a2, a3));
        let m1 = min(min(a4, a5), min(a6, a7));
        prep_out[r * wx + c] = min(m0, m1);
    }
}

// Horizontal (2*max_r + 1) sliding extrema over w8[r, c] -> box_tmp[r, j] (size wy * nx)
@compute @workgroup_size(16, 16, 1)
fn build_box_horiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let r = gid.y;
    if (r >= prep_params.wy || j >= prep_params.nx) {
        return;
    }
    let wx = prep_params.wx;
    let c_start = j + prep_params.pad_left - prep_params.max_r;
    let c_last = j + prep_params.pad_left + prep_params.max_r - 7u;
    let row_off = r * wx;

    if (prep_params.is_erosion == 0u) {
        var best = prep_in[row_off + c_last];
        for (var c = c_start; c < c_last; c += 8u) {
            best = max(best, prep_in[row_off + c]);
        }
        prep_out[r * prep_params.nx + j] = best;
    } else {
        var best = prep_in[row_off + c_last];
        for (var c = c_start; c < c_last; c += 8u) {
            best = min(best, prep_in[row_off + c]);
        }
        prep_out[r * prep_params.nx + j] = best;
    }
}

// Vertical (2*max_r + 1) sliding extrema over box_tmp[r, j] -> box_extrema[i, j] (size ny * nx)
@compute @workgroup_size(16, 16, 1)
fn build_box_vert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let i = gid.y;
    if (i >= prep_params.ny || j >= prep_params.nx) {
        return;
    }
    let nx = prep_params.nx;
    let r_start = i + prep_params.pad_top - prep_params.max_r;
    let r_last = i + prep_params.pad_top + prep_params.max_r - 7u;

    if (prep_params.is_erosion == 0u) {
        var best = prep_in[r_last * nx + j];
        for (var r = r_start; r < r_last; r += 8u) {
            best = max(best, prep_in[r * nx + j]);
        }
        prep_out[i * nx + j] = best;
    } else {
        var best = prep_in[r_last * nx + j];
        for (var r = r_start; r < r_last; r += 8u) {
            best = min(best, prep_in[r * nx + j]);
        }
        prep_out[i * nx + j] = best;
    }
}

// -----------------------------------------------------------------------------
// 3. Large-radius path (R > 20): 8x8 block-pruned hierarchy
// -----------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> large_params: LargeParams;
@group(0) @binding(1) var<storage, read> large_h_pad: array<f32>;
@group(0) @binding(2) var<storage, read> large_w8: array<f32>;
@group(0) @binding(3) var<storage, read> large_box: array<f32>;
@group(0) @binding(4) var<storage, read> large_offsets: array<OffsetItem>;
@group(0) @binding(5) var<storage, read> large_blocks: array<KernelBlock>;
@group(0) @binding(6) var<storage, read_write> large_h_out: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn contact_z_large(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let i = gid.y;
    if (i >= large_params.ny || j >= large_params.nx) {
        return;
    }

    let out_idx = i * large_params.nx + j;
    let upper_h = large_box[out_idx];
    let ip = i32(i + large_params.pad_top);
    let jp = i32(j + large_params.pad_left);
    let hp_nx = large_params.hp_nx;
    let wx = large_params.wx;
    let n_blocks = large_params.n_blocks;

    if (large_params.is_erosion == 0u) {
        if (upper_h <= -1e8) {
            large_h_out[out_idx] = -1e9;
            return;
        }
        var best: f32 = -1e9;
        for (var b: u32 = 0u; b < n_blocks; b += 1u) {
            let blk = large_blocks[b];
            let dz0 = blk.dz_min;
            if (upper_h - dz0 <= best) {
                break;
            }
            let bh = large_w8[u32(ip + blk.di0) * wx + u32(jp + blk.dj0)];
            if (bh - dz0 <= best) {
                continue;
            }
            if (blk.full_flat != 0u) {
                let cand = bh - dz0;
                if (cand > best) {
                    best = cand;
                }
                continue;
            }
            for (var k: u32 = blk.start; k < blk.end; k += 1u) {
                let o = large_offsets[k];
                if (bh - o.dz <= best) {
                    break;
                }
                let val = large_h_pad[u32(ip + o.di) * hp_nx + u32(jp + o.dj)] - o.dz;
                if (val > best) {
                    best = val;
                }
            }
        }
        large_h_out[out_idx] = best;
    } else {
        if (upper_h >= 1e8) {
            large_h_out[out_idx] = 1e9;
            return;
        }
        var best: f32 = 1e9;
        for (var b: u32 = 0u; b < n_blocks; b += 1u) {
            let blk = large_blocks[b];
            let dz0 = blk.dz_min;
            if (upper_h + dz0 >= best) {
                break;
            }
            let bh = large_w8[u32(ip + blk.di0) * wx + u32(jp + blk.dj0)];
            if (bh + dz0 >= best) {
                continue;
            }
            if (blk.full_flat != 0u) {
                let cand = bh + dz0;
                if (cand < best) {
                    best = cand;
                }
                continue;
            }
            for (var k: u32 = blk.start; k < blk.end; k += 1u) {
                let o = large_offsets[k];
                if (bh + o.dz >= best) {
                    break;
                }
                let val = large_h_pad[u32(ip + o.di) * hp_nx + u32(jp + o.dj)] + o.dz;
                if (val < best) {
                    best = val;
                }
            }
        }
        large_h_out[out_idx] = best;
    }
}
