//! WGSL / GLSL prelude library + wrapper templates for shader-mode functions.
//! The noise functions are bit-for-bit ports of `noise.rs` (same hash & constants).

use super::COORD_NAMES;

pub const WGSL_PRELUDE: &str = r#"// ---- coincam function prelude (WGSL) ----
const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;
const E: f32 = 2.718281828459045;
fn fc_mod(a: f32, b: f32) -> f32 { return a - b * floor(a / b); }
fn fc_round(v: f32) -> f32 { return floor(v + 0.5); }
fn hypot(a: f32, b: f32) -> f32 { return sqrt(a * a + b * b); }
fn fc_pow(a: f32, b: f32) -> f32 {
    if (b == floor(b)) {
        if (abs(b) <= 32.0) {
            var n = i32(abs(b));
            var base = a;
            var acc = 1.0;
            loop {
                if (n == 0) { break; }
                if ((n & 1) == 1) { acc = acc * base; }
                base = base * base;
                n = n >> 1u;
            }
            if (b < 0.0) { return 1.0 / acc; }
            return acc;
        }
        let m = pow(abs(a), b);
        if (a < 0.0 && fc_mod(b, 2.0) == 1.0) { return -m; }
        return m;
    }
    return pow(a, b);
}
fn fc_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn fc_hash2(ix: i32, iy: i32) -> u32 {
    return fc_pcg(bitcast<u32>(ix) ^ fc_pcg(bitcast<u32>(iy) ^ 0x9E3779B9u));
}
fn fc_grad(ix: i32, iy: i32, fx: f32, fy: f32) -> f32 {
    let h = fc_hash2(ix, iy);
    let gx = f32(h & 0xFFFFu) / 32767.5 - 1.0;
    let gy = f32(h >> 16u) / 32767.5 - 1.0;
    return gx * fx + gy * fy;
}
fn fc_fade(t: f32) -> f32 { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
fn noise2(x: f32, y: f32) -> f32 {
    let fx0 = floor(x);
    let fy0 = floor(y);
    let ix = i32(fx0);
    let iy = i32(fy0);
    let fx = x - fx0;
    let fy = y - fy0;
    let ux = fc_fade(fx);
    let uy = fc_fade(fy);
    let n00 = fc_grad(ix, iy, fx, fy);
    let n10 = fc_grad(ix + 1, iy, fx - 1.0, fy);
    let n01 = fc_grad(ix, iy + 1, fx, fy - 1.0);
    let n11 = fc_grad(ix + 1, iy + 1, fx - 1.0, fy - 1.0);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    return nx0 + (nx1 - nx0) * uy;
}
fn simplex(x: f32, y: f32) -> f32 {
    let F2 = 0.3660254037844386;
    let G2 = 0.21132486540518713;
    let s = (x + y) * F2;
    let i = floor(x + s);
    let j = floor(y + s);
    let t = (i + j) * G2;
    let x0 = x - (i - t);
    let y0 = y - (j - t);
    var i1 = 0;
    var j1 = 1;
    if (x0 > y0) { i1 = 1; j1 = 0; }
    let x1 = x0 - f32(i1) + G2;
    let y1 = y0 - f32(j1) + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let y2 = y0 - 1.0 + 2.0 * G2;
    let ii = i32(i);
    let jj = i32(j);
    var n = 0.0;
    var t0 = 0.5 - x0 * x0 - y0 * y0;
    if (t0 > 0.0) { t0 = t0 * t0; n = n + t0 * t0 * fc_grad(ii, jj, x0, y0); }
    var t1 = 0.5 - x1 * x1 - y1 * y1;
    if (t1 > 0.0) { t1 = t1 * t1; n = n + t1 * t1 * fc_grad(ii + i1, jj + j1, x1, y1); }
    var t2 = 0.5 - x2 * x2 - y2 * y2;
    if (t2 > 0.0) { t2 = t2 * t2; n = n + t2 * t2 * fc_grad(ii + 1, jj + 1, x2, y2); }
    return 45.0 * n;
}
fn fbm(x: f32, y: f32, oct: f32) -> f32 {
    let n = i32(clamp(floor(oct), 1.0, 16.0));
    var px = x;
    var py = y;
    var amp = 0.5;
    var sum = 0.0;
    var norm = 0.0;
    for (var k = 0; k < n; k = k + 1) {
        sum = sum + amp * noise2(px, py);
        norm = norm + amp;
        px = px * 2.0 + 17.125;
        py = py * 2.0 + 31.6875;
        amp = amp * 0.5;
    }
    return sum / norm;
}
fn voronoi(x: f32, y: f32) -> f32 {
    let cx = floor(x);
    let cy = floor(y);
    let ix = i32(cx);
    let iy = i32(cy);
    let fx = x - cx;
    let fy = y - cy;
    var d = 8.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let h = fc_hash2(ix + i, iy + j);
            let px = f32(i) + f32(h & 0xFFFFu) / 65536.0 - fx;
            let py = f32(j) + f32(h >> 16u) / 65536.0 - fy;
            d = min(d, px * px + py * py);
        }
    }
    return sqrt(d);
}
"#;

pub const GLSL_PRELUDE: &str = r#"// ---- coincam function prelude (GLSL) ----
const float PI = 3.141592653589793;
const float TAU = 6.283185307179586;
const float E = 2.718281828459045;
float fc_mod(float a, float b) { return a - b * floor(a / b); }
float fc_round(float v) { return floor(v + 0.5); }
float hypot(float a, float b) { return sqrt(a * a + b * b); }
float atan2(float y, float x) { return atan(y, x); }
float fc_pow(float a, float b) {
    if (b == floor(b)) {
        if (abs(b) <= 32.0) {
            int n = int(abs(b));
            float base = a;
            float acc = 1.0;
            while (n != 0) {
                if ((n & 1) == 1) { acc = acc * base; }
                base = base * base;
                n = n >> 1;
            }
            if (b < 0.0) { return 1.0 / acc; }
            return acc;
        }
        float m = pow(abs(a), b);
        if (a < 0.0 && fc_mod(b, 2.0) == 1.0) { return -m; }
        return m;
    }
    return pow(a, b);
}
uint fc_pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
uint fc_hash2(int ix, int iy) {
    return fc_pcg(uint(ix) ^ fc_pcg(uint(iy) ^ 0x9E3779B9u));
}
float fc_grad(int ix, int iy, float fx, float fy) {
    uint h = fc_hash2(ix, iy);
    float gx = float(h & 0xFFFFu) / 32767.5 - 1.0;
    float gy = float(h >> 16u) / 32767.5 - 1.0;
    return gx * fx + gy * fy;
}
float fc_fade(float t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
float noise2(float x, float y) {
    float fx0 = floor(x);
    float fy0 = floor(y);
    int ix = int(fx0);
    int iy = int(fy0);
    float fx = x - fx0;
    float fy = y - fy0;
    float ux = fc_fade(fx);
    float uy = fc_fade(fy);
    float n00 = fc_grad(ix, iy, fx, fy);
    float n10 = fc_grad(ix + 1, iy, fx - 1.0, fy);
    float n01 = fc_grad(ix, iy + 1, fx, fy - 1.0);
    float n11 = fc_grad(ix + 1, iy + 1, fx - 1.0, fy - 1.0);
    float nx0 = n00 + (n10 - n00) * ux;
    float nx1 = n01 + (n11 - n01) * ux;
    return nx0 + (nx1 - nx0) * uy;
}
float simplex(float x, float y) {
    float F2 = 0.3660254037844386;
    float G2 = 0.21132486540518713;
    float s = (x + y) * F2;
    float i = floor(x + s);
    float j = floor(y + s);
    float t = (i + j) * G2;
    float x0 = x - (i - t);
    float y0 = y - (j - t);
    int i1 = 0;
    int j1 = 1;
    if (x0 > y0) { i1 = 1; j1 = 0; }
    float x1 = x0 - float(i1) + G2;
    float y1 = y0 - float(j1) + G2;
    float x2 = x0 - 1.0 + 2.0 * G2;
    float y2 = y0 - 1.0 + 2.0 * G2;
    int ii = int(i);
    int jj = int(j);
    float n = 0.0;
    float t0 = 0.5 - x0 * x0 - y0 * y0;
    if (t0 > 0.0) { t0 = t0 * t0; n = n + t0 * t0 * fc_grad(ii, jj, x0, y0); }
    float t1 = 0.5 - x1 * x1 - y1 * y1;
    if (t1 > 0.0) { t1 = t1 * t1; n = n + t1 * t1 * fc_grad(ii + i1, jj + j1, x1, y1); }
    float t2 = 0.5 - x2 * x2 - y2 * y2;
    if (t2 > 0.0) { t2 = t2 * t2; n = n + t2 * t2 * fc_grad(ii + 1, jj + 1, x2, y2); }
    return 45.0 * n;
}
float fbm(float x, float y, float oct) {
    int n = int(clamp(floor(oct), 1.0, 16.0));
    float px = x;
    float py = y;
    float amp = 0.5;
    float sum = 0.0;
    float norm = 0.0;
    for (int k = 0; k < n; k++) {
        sum = sum + amp * noise2(px, py);
        norm = norm + amp;
        px = px * 2.0 + 17.125;
        py = py * 2.0 + 31.6875;
        amp = amp * 0.5;
    }
    return sum / norm;
}
float voronoi(float x, float y) {
    float cx = floor(x);
    float cy = floor(y);
    int ix = int(cx);
    int iy = int(cy);
    float fx = x - cx;
    float fy = y - cy;
    float d = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            uint h = fc_hash2(ix + i, iy + j);
            float px = float(i) + float(h & 0xFFFFu) / 65536.0 - fx;
            float py = float(j) + float(h >> 16u) / 65536.0 - fy;
            d = min(d, px * px + py * py);
        }
    }
    return sqrt(d);
}
"#;

pub const WGSL_DRIVER: &str = r#"
// ---- coincam function driver (WGSL) ----
struct FcGrid {
    nx: u32, ny: u32, cell0: u32, count: u32, ss: u32, flags: u32, stride: u32, has_base_z: u32,
    x0: f32, y0: f32, dx: f32, dy: f32, a0: f32, a1: f32, a2: f32, a3: f32, a4: f32, a5: f32, rmm: f32, relief_depth_mm: f32,
}
@group(0) @binding(0) var<uniform> FC_G: FcGrid;
@group(0) @binding(2) var<storage, read_write> FC_OUT: array<f32>;
@group(0) @binding(3) var<storage, read> FC_BASE_Z: array<f32>;
fn fc_tile(u: f32, mirror: bool) -> vec2<f32> {
    let k = floor((u + 1.0) * 0.5);
    var l = u - 2.0 * k;
    if (mirror && fc_mod(k, 2.0) != 0.0) { l = -l; }
    return vec2<f32>(l, k);
}
fn fc_coords(fi: f32, fj: f32, local_idx: u32) -> Coords {
    let xm = FC_G.x0 + fi * FC_G.dx;
    let ym = FC_G.y0 + fj * FC_G.dy;
    var x = FC_G.a0 * xm + FC_G.a1 * ym + FC_G.a2;
    var y = FC_G.a3 * xm + FC_G.a4 * ym + FC_G.a5;
    var tix = 0.0;
    var tiy = 0.0;
    if ((FC_G.flags & 1u) != 0u) {
        let m = (FC_G.flags & 2u) != 0u;
        let tx = fc_tile(x, m);
        let ty = fc_tile(y, m);
        x = tx.x; tix = tx.y; y = ty.x; tiy = ty.y;
    }
    var bz = 0.0;
    if (FC_G.has_base_z != 0u) {
        bz = FC_BASE_Z[local_idx];
    }
    var cc: Coords;
    cc.x = x; cc.y = y; cc.r = sqrt(x * x + y * y); cc.theta = atan2(y, x);
    cc.x_mm = xm; cc.y_mm = ym; cc.r_mm = sqrt(xm * xm + ym * ym); cc.R_mm = FC_G.rmm;
    cc.tile_ix = tix; cc.tile_iy = tiy;
    cc.z = bz; cc.z_mm = bz * FC_G.relief_depth_mm;
    return cc;
}
@compute @workgroup_size(64)
fn fc_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let fc_l = gid.x + gid.y * FC_G.stride;
    if (fc_l >= FC_G.count) { return; }
    let cell = FC_G.cell0 + fc_l;
    let gi = cell % FC_G.nx;
    let gj = cell / FC_G.nx;
    let s = FC_G.ss;
    let inv = 1.0 / f32(s);
    var acc = 0.0;
    for (var sy = 0u; sy < s; sy = sy + 1u) {
        let fj = f32(gj) + (f32(sy) + 0.5) * inv - 0.5;
        for (var sx = 0u; sx < s; sx = sx + 1u) {
            let fi = f32(gi) + (f32(sx) + 0.5) * inv - 0.5;
            acc = acc + height(fc_coords(fi, fj, fc_l));
        }
    }
    FC_OUT[fc_l] = acc * inv * inv;
}
"#;

pub const GLSL_DRIVER: &str = r#"
// ---- coincam function driver (GLSL) ----
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std140, set = 0, binding = 0) uniform FcGrid {
    uint nx; uint ny; uint cell0; uint count; uint ss; uint flags; uint stride; uint has_base_z;
    float x0; float y0; float dx; float dy; float a0; float a1; float a2; float a3; float a4; float a5; float rmm; float relief_depth_mm;
} FC_G;
layout(std430, set = 0, binding = 2) buffer FcOut { float data[]; } FC_OUT;
layout(std430, set = 0, binding = 3) readonly buffer FcBaseZ { float data[]; } FC_BASE_Z;
vec2 fc_tile(float u, bool mirror) {
    float k = floor((u + 1.0) * 0.5);
    float l = u - 2.0 * k;
    if (mirror && fc_mod(k, 2.0) != 0.0) { l = -l; }
    return vec2(l, k);
}
Coords fc_coords(float fi, float fj, uint local_idx) {
    float xm = FC_G.x0 + fi * FC_G.dx;
    float ym = FC_G.y0 + fj * FC_G.dy;
    float x = FC_G.a0 * xm + FC_G.a1 * ym + FC_G.a2;
    float y = FC_G.a3 * xm + FC_G.a4 * ym + FC_G.a5;
    float tix = 0.0;
    float tiy = 0.0;
    if ((FC_G.flags & 1u) != 0u) {
        bool m = (FC_G.flags & 2u) != 0u;
        vec2 tx = fc_tile(x, m);
        vec2 ty = fc_tile(y, m);
        x = tx.x; tix = tx.y; y = ty.x; tiy = ty.y;
    }
    float bz = 0.0;
    if (FC_G.has_base_z != 0u) {
        bz = FC_BASE_Z.data[local_idx];
    }
    Coords cc;
    cc.x = x; cc.y = y; cc.r = sqrt(x * x + y * y); cc.theta = atan(y, x);
    cc.x_mm = xm; cc.y_mm = ym; cc.r_mm = sqrt(xm * xm + ym * ym); cc.R_mm = FC_G.rmm;
    cc.tile_ix = tix; cc.tile_iy = tiy;
    cc.z = bz; cc.z_mm = bz * FC_G.relief_depth_mm;
    return cc;
}
void main() {
    uint fc_l = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * FC_G.stride;
    if (fc_l >= FC_G.count) { return; }
    uint cell = FC_G.cell0 + fc_l;
    uint gi = cell % FC_G.nx;
    uint gj = cell / FC_G.nx;
    uint s = FC_G.ss;
    float inv = 1.0 / float(s);
    float acc = 0.0;
    for (uint sy = 0u; sy < s; sy++) {
        float fj = float(gj) + (float(sy) + 0.5) * inv - 0.5;
        for (uint sx = 0u; sx < s; sx++) {
            float fi = float(gi) + (float(sx) + 0.5) * inv - 0.5;
            acc = acc + height(fc_coords(fi, fj, fc_l));
        }
    }
    FC_OUT.data[fc_l] = acc * inv * inv;
}
"#;

/// Assembled full shader with the user code's position inside it.
#[derive(Clone, Debug)]
pub struct Assembled {
    pub source: String,
    /// 0-based line index where the user's line 1 starts.
    pub user_line0: u32,
    pub user_lines: u32,
    /// byte range of the user code in `source`
    pub user_start: usize,
    pub user_end: usize,
}

impl Assembled {
    /// Map a 1-based line in `source` to a 1-based user line, if inside user code.
    pub fn map_line(&self, line: u32) -> Option<u32> {
        if line > self.user_line0 && line <= self.user_line0 + self.user_lines {
            Some(line - self.user_line0)
        } else {
            None
        }
    }
}

fn coords_struct_wgsl() -> String {
    let fields: Vec<String> = COORD_NAMES.iter().map(|n| format!("{n}: f32")).collect();
    format!("struct Coords {{ {} }}\n", fields.join(", "))
}

fn coords_struct_glsl() -> String {
    let fields: Vec<String> = COORD_NAMES.iter().map(|n| format!("float {n};")).collect();
    format!("struct Coords {{ {} }};\n", fields.join(" "))
}

pub fn params_struct_wgsl(param_names: &[String]) -> String {
    let fields: Vec<String> = if param_names.is_empty() {
        vec!["fc_unused: f32".into()]
    } else {
        param_names.iter().map(|n| format!("{n}: f32")).collect()
    };
    format!(
        "struct FcParams {{ {} }}\n@group(0) @binding(1) var<uniform> P: FcParams;\n",
        fields.join(", ")
    )
}

pub fn params_block_glsl(param_names: &[String]) -> String {
    let fields: Vec<String> = if param_names.is_empty() {
        vec!["float fc_unused;".into()]
    } else {
        param_names.iter().map(|n| format!("float {n};")).collect()
    };
    format!("layout(std140, set = 0, binding = 1) uniform FcParams {{ {} }} P;\n", fields.join(" "))
}

fn assemble(header: String, user: &str, driver: &str) -> Assembled {
    let user_line0 = header.matches('\n').count() as u32;
    let mut source = header;
    let user_start = source.len();
    source.push_str(user);
    let user_end = source.len();
    if !user.ends_with('\n') {
        source.push('\n');
    }
    let user_lines = user.split('\n').count() as u32;
    source.push_str(driver);
    Assembled { source, user_line0, user_lines, user_start, user_end }
}

/// Full WGSL compute shader around user code (`fn height(c: Coords) -> f32`).
pub fn assemble_wgsl(user: &str, param_names: &[String], with_driver: bool) -> Assembled {
    let mut header = String::new();
    header.push_str(WGSL_PRELUDE);
    header.push_str(&coords_struct_wgsl());
    header.push_str(&params_struct_wgsl(param_names));
    header.push_str("// ---- user code ----\n");
    assemble(header, user, if with_driver { WGSL_DRIVER } else { "" })
}

/// Full GLSL 450 compute shader around user code (`float height(Coords c)`).
pub fn assemble_glsl(user: &str, param_names: &[String], with_driver: bool) -> Assembled {
    let mut header = String::from("#version 450\n");
    header.push_str(GLSL_PRELUDE);
    header.push_str(&coords_struct_glsl());
    header.push_str(&params_block_glsl(param_names));
    header.push_str("// ---- user code ----\n");
    let driver = if with_driver {
        GLSL_DRIVER.to_string()
    } else {
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;\nvoid main() {}\n".to_string()
    };
    assemble(header, user, &driver)
}

/// Names defined by the prelude/driver (not user functions).
pub const PRELUDE_FN_NAMES: &[&str] = &[
    "fc_mod", "fc_round", "hypot", "atan2", "fc_pow", "fc_pcg", "fc_hash2", "fc_grad", "fc_fade",
    "noise2", "simplex", "fbm", "voronoi", "fc_tile", "fc_coords", "fc_main", "main",
];

/// WGSL keywords + reserved words and GLSL keywords/types, plus shader builtins we
/// should never shadow with generated identifiers.
pub const RESERVED: &[&str] = &[
    // WGSL keywords
    "alias", "break", "case", "const", "const_assert", "continue", "continuing", "default",
    "diagnostic", "discard", "else", "enable", "false", "fn", "for", "if", "let", "loop",
    "override", "requires", "return", "struct", "switch", "true", "var", "while",
    // WGSL types
    "f32", "f16", "i32", "u32", "bool", "vec2", "vec3", "vec4", "mat2x2", "mat3x3", "mat4x4",
    "array", "atomic", "ptr", "sampler", "texture_2d",
    // WGSL reserved (subset most likely to collide)
    "NULL", "Self", "abstract", "active", "alignas", "alignof", "as", "asm", "async",
    "attribute", "auto", "await", "become", "cast", "catch", "class", "coherent",
    "column_major", "common", "compile", "concept", "constexpr", "crate", "debugger", "decltype",
    "delete", "demote", "do", "enum", "explicit", "export", "extends", "extern", "external",
    "fallthrough", "filter", "final", "finally", "friend", "from", "fxgroup", "get", "goto",
    "groupshared", "highp", "impl", "implements", "import", "inline", "instanceof", "interface",
    "layout", "lowp", "macro", "match", "mediump", "meta", "mod", "module", "move", "mut",
    "mutable", "namespace", "new", "nil", "noexcept", "noinline", "nointerpolation",
    "noperspective", "null", "nullptr", "of", "operator", "package", "packoffset", "partition",
    "pass", "patch", "pixelfragment", "precise", "precision", "premerge", "priv", "protected",
    "pub", "public", "readonly", "ref", "regardless", "register", "require", "resource",
    "restrict", "self", "set", "shared", "sizeof", "smooth", "snorm", "static", "std",
    "subroutine", "super", "target", "template", "this", "throw", "trait", "try", "type",
    "typedef", "typeid", "typename", "typeof", "union", "unless", "unorm", "unsafe", "unsized",
    "use", "using", "varying", "virtual", "volatile", "wgsl", "where", "with", "writeonly",
    "yield",
    // GLSL
    "float", "int", "uint", "double", "void", "in", "out", "inout", "uniform", "buffer",
    "centroid", "flat", "invariant", "sample", "input", "output", "half", "fixed", "long",
    "short", "unsigned", "dvec2", "ivec2", "uvec2", "bvec2", "mat2", "mat3", "mat4",
    "sampler2D", "image2D", "lowp", "superp", "noinline", "external", "hvec2",
];

/// Extra identifiers generated code must not shadow (builtins, prelude, wrapper names).
pub const AVOID: &[&str] = &[
    "select", "length", "distance", "dot", "cross", "normalize", "all", "any", "main", "P", "c",
    "PI", "TAU", "E", "Coords", "FcParams", "height", "pow", "mix", "step", "smoothstep",
    "clamp", "min", "max", "abs", "sign", "floor", "ceil", "round", "fract", "sqrt", "exp",
    "exp2", "log", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh",
    "tanh", "radians", "degrees", "hypot", "noise2", "simplex", "fbm", "voronoi", "trunc",
    "inverseSqrt", "inversesqrt", "bitcast",
];

pub fn is_reserved_word(s: &str) -> bool {
    RESERVED.contains(&s) || s.starts_with("gl_") || s.starts_with("__")
}

/// Whether a generated local name must be renamed to avoid collisions in shader code.
pub fn needs_rename(s: &str) -> bool {
    is_reserved_word(s) || AVOID.contains(&s) || s.starts_with("fc_")
}
