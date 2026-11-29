// Separable 2-pass 1D Gaussian blur with SciPy-compatible `reflect` boundary mode.

struct BlurParams {
    ny: u32,
    nx: u32,
    radius: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: BlurParams;
@group(0) @binding(1) var<storage, read> in_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>; // length = radius + 1 (symmetric half-kernel)
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

var<workgroup> smem_row: array<f32, 512>;

fn reflect_index(idx: i32, n: i32) -> u32 {
    if (n <= 1) {
        return 0u;
    }
    let period = 2 * n;
    var m = idx % period;
    if (m < 0) {
        m += period;
    }
    if (m >= n) {
        m = period - 1 - m;
    }
    return u32(m);
}

@compute @workgroup_size(256, 1, 1)
fn gaussian_horiz(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.y;
    let r = params.radius;
    let nx = params.nx;
    let nx_i = i32(nx);
    let r_i = i32(r);

    if (r <= 128u) {
        let base_x = i32(wg_id.x * 256u) - r_i;
        let total = 256u + 2u * r;
        let row_off = row * nx;
        if (row < params.ny) {
            for (var idx = local_id.x; idx < total; idx += 256u) {
                let gx = reflect_index(base_x + i32(idx), nx_i);
                smem_row[idx] = in_buf[row_off + gx];
            }
        }
        workgroupBarrier();

        let x = wg_id.x * 256u + local_id.x;
        if (row >= params.ny || x >= nx) {
            return;
        }
        let cx = local_id.x + r;
        var acc = weights[0u] * smem_row[cx];
        for (var k: u32 = 1u; k <= r; k += 1u) {
            acc += weights[k] * (smem_row[cx - k] + smem_row[cx + k]);
        }
        out_buf[row_off + x] = acc;
    } else {
        let x = wg_id.x * 256u + local_id.x;
        if (row >= params.ny || x >= nx) {
            return;
        }
        let row_off = row * nx;
        let xi = i32(x);
        var acc = weights[0u] * in_buf[row_off + x];
        for (var k: u32 = 1u; k <= r; k += 1u) {
            let xl = reflect_index(xi - i32(k), nx_i);
            let xr = reflect_index(xi + i32(k), nx_i);
            acc += weights[k] * (in_buf[row_off + xl] + in_buf[row_off + xr]);
        }
        out_buf[row_off + x] = acc;
    }
}

@compute @workgroup_size(16, 16, 1)
fn gaussian_vert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (y >= params.ny || x >= params.nx) {
        return;
    }
    let ny_i = i32(params.ny);
    let nx = params.nx;
    let r = params.radius;
    let yi = i32(y);

    var acc = weights[0u] * in_buf[y * nx + x];
    for (var k: u32 = 1u; k <= r; k += 1u) {
        let yt = reflect_index(yi - i32(k), ny_i);
        let yb = reflect_index(yi + i32(k), ny_i);
        acc += weights[k] * (in_buf[yt * nx + x] + in_buf[yb * nx + x]);
    }
    out_buf[y * nx + x] = acc;
}
