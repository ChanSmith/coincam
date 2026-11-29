//! CPU reference implementations of the prelude noise functions. These mirror the
//! WGSL/GLSL prelude exactly (same integer hash, same gradients, same constants), so
//! the CPU Simple evaluator and the GPU shader agree to float precision.

#[inline]
pub fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

#[inline]
pub fn hash2(ix: i32, iy: i32) -> u32 {
    pcg((ix as u32) ^ pcg((iy as u32) ^ 0x9E37_79B9))
}

#[inline]
fn grad(ix: i32, iy: i32, fx: f64, fy: f64) -> f64 {
    let h = hash2(ix, iy);
    let gx = (h & 0xFFFF) as f64 / 32767.5 - 1.0;
    let gy = (h >> 16) as f64 / 32767.5 - 1.0;
    gx * fx + gy * fy
}

#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn to_i32(v: f64) -> i32 {
    // matches WGSL/GLSL->naga saturating f32 -> i32 conversion
    v as i32
}

pub fn noise2(x: f64, y: f64) -> f64 {
    let fx0 = x.floor();
    let fy0 = y.floor();
    let ix = to_i32(fx0);
    let iy = to_i32(fy0);
    let fx = x - fx0;
    let fy = y - fy0;
    let ux = fade(fx);
    let uy = fade(fy);
    let n00 = grad(ix, iy, fx, fy);
    let n10 = grad(ix.wrapping_add(1), iy, fx - 1.0, fy);
    let n01 = grad(ix, iy.wrapping_add(1), fx, fy - 1.0);
    let n11 = grad(ix.wrapping_add(1), iy.wrapping_add(1), fx - 1.0, fy - 1.0);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    nx0 + (nx1 - nx0) * uy
}

pub const SIMPLEX_F2: f64 = 0.366_025_403_784_438_6;
pub const SIMPLEX_G2: f64 = 0.211_324_865_405_187_1;
pub const SIMPLEX_SCALE: f64 = 45.0;

pub fn simplex(x: f64, y: f64) -> f64 {
    let s = (x + y) * SIMPLEX_F2;
    let i = (x + s).floor();
    let j = (y + s).floor();
    let t = (i + j) * SIMPLEX_G2;
    let x0 = x - (i - t);
    let y0 = y - (j - t);
    let (i1, j1) = if x0 > y0 { (1i32, 0i32) } else { (0, 1) };
    let x1 = x0 - i1 as f64 + SIMPLEX_G2;
    let y1 = y0 - j1 as f64 + SIMPLEX_G2;
    let x2 = x0 - 1.0 + 2.0 * SIMPLEX_G2;
    let y2 = y0 - 1.0 + 2.0 * SIMPLEX_G2;
    let ii = to_i32(i);
    let jj = to_i32(j);
    let mut n = 0.0;
    let t0 = 0.5 - x0 * x0 - y0 * y0;
    if t0 > 0.0 {
        let t0 = t0 * t0;
        n += t0 * t0 * grad(ii, jj, x0, y0);
    }
    let t1 = 0.5 - x1 * x1 - y1 * y1;
    if t1 > 0.0 {
        let t1 = t1 * t1;
        n += t1 * t1 * grad(ii.wrapping_add(i1), jj.wrapping_add(j1), x1, y1);
    }
    let t2 = 0.5 - x2 * x2 - y2 * y2;
    if t2 > 0.0 {
        let t2 = t2 * t2;
        n += t2 * t2 * grad(ii.wrapping_add(1), jj.wrapping_add(1), x2, y2);
    }
    SIMPLEX_SCALE * n
}

pub fn fbm(x: f64, y: f64, oct: f64) -> f64 {
    let o = if oct.is_nan() { 1.0 } else { oct.floor().clamp(1.0, 16.0) };
    let n = o as i32;
    let (mut px, mut py) = (x, y);
    let mut amp = 0.5;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for _ in 0..n {
        sum += amp * noise2(px, py);
        norm += amp;
        px = px * 2.0 + 17.125;
        py = py * 2.0 + 31.6875;
        amp *= 0.5;
    }
    sum / norm
}

pub fn voronoi(x: f64, y: f64) -> f64 {
    let cx = x.floor();
    let cy = y.floor();
    let ix = to_i32(cx);
    let iy = to_i32(cy);
    let fx = x - cx;
    let fy = y - cy;
    let mut d = 8.0f64;
    for j in -1i32..=1 {
        for i in -1i32..=1 {
            let h = hash2(ix.wrapping_add(i), iy.wrapping_add(j));
            let px = i as f64 + (h & 0xFFFF) as f64 / 65536.0 - fx;
            let py = j as f64 + (h >> 16) as f64 / 65536.0 - fy;
            d = d.min(px * px + py * py);
        }
    }
    d.sqrt()
}
