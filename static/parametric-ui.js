// CoinCAM — Parametric Toolpaths (`parametric_curve`) UI, Presets, Script Worker Runner & Live 3D Preview
// Renders inside the Operation Card whenever op.strategy === "parametric_curve".

const PREVIEW_DEBOUNCE_MS = 200;
const SCRIPT_TIMEOUT_MS = 2000;

export const DEFAULT_PARAMETRIC_FIELDS = Object.freeze({
  parametric_mode: "simple",
  parametric_coord_mode: "polar",
  parametric_units: "normalized",
  parametric_z_ref: "blank",
  parametric_z_mode: "depth_norm",
  parametric_max_depth_mm: null,
  parametric_expr_a: "0.2 + 0.72 * t + 0.06 * sin(petals * tau * t)",
  parametric_expr_b: "turns * tau * t + k * tau / max(N, 1)",
  parametric_expr_z: "0.35 + 0.65 * (0.5 + 0.5 * cos(petals * tau * t))",
  parametric_script: "",
  parametric_script_curves: null,
  parametric_params: [
    { name: "petals", value: 12, min: 1, max: 64, step: 1 },
    { name: "turns", value: 6, min: 1, max: 40, step: 1 },
  ],
  parametric_t_min: 0.0,
  parametric_t_max: 1.0,
  parametric_curve_count: 1,
  parametric_chord_tol_mm: 0.02,
  parametric_max_points: 100000,
  parametric_clip_boundary: true,
  parametric_radial_check_mode: "throttle",
});

export const PARAMETRIC_SIMPLE_PRESETS = {
  guilloche_rose: {
    label: "Guilloché Rose",
    mode: "simple",
    coord_mode: "polar",
    units: "normalized",
    z_mode: "depth_norm",
    expr_a: "0.2 + 0.72 * t + amp * sin(petals * tau * t)",
    expr_b: "turns * tau * t + k * tau / max(N, 1)",
    expr_z: "0.35 + 0.65 * (0.5 + 0.5 * cos(petals * tau * t))",
    t_min: 0,
    t_max: 1,
    curve_count: 1,
    chord_tol_mm: 0.02,
    params: [
      { name: "petals", value: 12, min: 1, max: 64, step: 1 },
      { name: "turns", value: 6, min: 1, max: 40, step: 1 },
      { name: "amp", value: 0.06, min: 0, max: 0.25, step: 0.005 },
    ],
  },
  spirograph: {
    label: "Spirograph (Epitrochoid)",
    mode: "simple",
    coord_mode: "cartesian",
    units: "normalized",
    z_mode: "depth_norm",
    expr_a: "((R + r_small) * cos(turns * tau * t) - d * cos(((R + r_small) / max(r_small, 0.02)) * turns * tau * t)) / (R + r_small + abs(d)) * 0.9",
    expr_b: "((R + r_small) * sin(turns * tau * t) - d * sin(((R + r_small) / max(r_small, 0.02)) * turns * tau * t)) / (R + r_small + abs(d)) * 0.9",
    expr_z: "0.65 + 0.35 * sin(turns * tau * t)",
    t_min: 0,
    t_max: 1,
    curve_count: 1,
    chord_tol_mm: 0.02,
    params: [
      { name: "R", value: 0.55, min: 0.1, max: 1.0, step: 0.01 },
      { name: "r_small", value: 0.22, min: 0.05, max: 0.6, step: 0.01 },
      { name: "d", value: 0.32, min: 0.02, max: 0.8, step: 0.01 },
      { name: "turns", value: 5, min: 1, max: 24, step: 1 },
    ],
  },
  concentric_waves: {
    label: "Concentric Wave Rings",
    mode: "simple",
    coord_mode: "polar",
    units: "normalized",
    z_mode: "depth_norm",
    expr_a: "0.12 + 0.78 * (k / max(N - 1, 1)) + amp * sin(waves * tau * t + k * twist)",
    expr_b: "tau * t",
    expr_z: "0.45 + 0.55 * (0.5 + 0.5 * cos(waves * tau * t + k * twist))",
    t_min: 0,
    t_max: 1,
    curve_count: 12,
    chord_tol_mm: 0.02,
    params: [
      { name: "waves", value: 12, min: 2, max: 48, step: 1 },
      { name: "amp", value: 0.03, min: 0, max: 0.15, step: 0.005 },
      { name: "twist", value: 0.35, min: -2, max: 2, step: 0.05 },
    ],
  },
  lissajous: {
    label: "Lissajous",
    mode: "simple",
    coord_mode: "cartesian",
    units: "normalized",
    z_mode: "depth_norm",
    expr_a: "scale * sin(fx * tau * t + phase * pi)",
    expr_b: "scale * sin(fy * tau * t)",
    expr_z: "0.5 + 0.5 * cos((fx + fy) * tau * t)",
    t_min: 0,
    t_max: 1,
    curve_count: 1,
    chord_tol_mm: 0.02,
    params: [
      { name: "fx", value: 5, min: 1, max: 20, step: 1 },
      { name: "fy", value: 4, min: 1, max: 20, step: 1 },
      { name: "phase", value: 0.5, min: 0, max: 2, step: 0.05 },
      { name: "scale", value: 0.88, min: 0.2, max: 1.0, step: 0.02 },
    ],
  },
  archimedean_spiral: {
    label: "Archimedean Spiral",
    mode: "simple",
    coord_mode: "polar",
    units: "normalized",
    z_mode: "depth_norm",
    expr_a: "r_start + (r_end - r_start) * t",
    expr_b: "turns * tau * t + k * tau / max(N, 1)",
    expr_z: "0.8",
    t_min: 0,
    t_max: 1,
    curve_count: 1,
    chord_tol_mm: 0.02,
    params: [
      { name: "turns", value: 10, min: 1, max: 60, step: 1 },
      { name: "r_start", value: 0.08, min: 0, max: 0.5, step: 0.02 },
      { name: "r_end", value: 0.92, min: 0.3, max: 1.0, step: 0.02 },
    ],
  },
  radial_sunburst: {
    label: "Radial Sunburst",
    mode: "simple",
    coord_mode: "polar",
    units: "normalized",
    z_mode: "depth_norm",
    expr_a: "r_inner + (r_outer - r_inner) * t",
    expr_b: "k * tau / max(N, 1) + twist * sin(pi * t)",
    expr_z: "0.2 + 0.8 * (1 - t)",
    t_min: 0,
    t_max: 1,
    curve_count: 24,
    chord_tol_mm: 0.02,
    params: [
      { name: "r_inner", value: 0.18, min: 0.02, max: 0.6, step: 0.02 },
      { name: "r_outer", value: 0.92, min: 0.4, max: 1.0, step: 0.02 },
      { name: "twist", value: 0.15, min: -1.5, max: 1.5, step: 0.05 },
    ],
  },
};

export const PARAMETRIC_SCRIPT_PRESETS = {
  hilbert: {
    label: "Hilbert Space-Filling Curve",
    mode: "script",
    coord_mode: "cartesian",
    units: "normalized",
    z_mode: "depth_norm",
    params: [
      { name: "order", value: 4, min: 1, max: 6, step: 1 },
      { name: "scale", value: 0.82, min: 0.2, max: 1.0, step: 0.02 },
    ],
    script: `function generate(ctx) {
  const order = Math.max(1, Math.min(6, Math.round(ctx.params.order ?? 4)));
  const scale = Number(ctx.params.scale ?? 0.82);
  const n = 1 << order;
  const total = n * n;

  function d2xy(s, d) {
    let x = 0, y = 0, t = d;
    for (let step = 1; step < s; step <<= 1) {
      const rx = 1 & (t >> 1);
      const ry = 1 & (t ^ rx);
      if (ry === 0) {
        if (rx === 1) {
          x = step - 1 - x;
          y = step - 1 - y;
        }
        const tmp = x; x = y; y = tmp;
      }
      x += step * rx;
      y += step * ry;
      t >>= 2;
    }
    return [x, y];
  }

  ctx.curve();
  for (let i = 0; i < total; i++) {
    const [gx, gy] = d2xy(n, i);
    const x = ((gx / (n - 1)) * 2 - 1) * scale;
    const y = ((gy / (n - 1)) * 2 - 1) * scale;
    ctx.addPoint(x, y, 0.85);
  }
}`,
  },
  dragon: {
    label: "Dragon Curve",
    mode: "script",
    coord_mode: "cartesian",
    units: "normalized",
    z_mode: "depth_norm",
    params: [
      { name: "order", value: 10, min: 2, max: 14, step: 1 },
      { name: "scale", value: 0.84, min: 0.2, max: 1.0, step: 0.02 },
    ],
    script: `function generate(ctx) {
  const order = Math.max(2, Math.min(14, Math.round(ctx.params.order ?? 10)));
  const scale = Number(ctx.params.scale ?? 0.84);
  let pts = [[0, 0], [1, 0]];
  for (let iter = 0; iter < order; iter++) {
    const next = [pts[0]];
    for (let i = 0; i < pts.length - 1; i++) {
      const [x0, y0] = pts[i];
      const [x1, y1] = pts[i + 1];
      const dx = x1 - x0;
      const dy = y1 - y0;
      const sign = (i % 2 === 0) ? 1 : -1;
      const mx = x0 + 0.5 * (dx - sign * dy);
      const my = y0 + 0.5 * (dy + sign * dx);
      next.push([mx, my], [x1, y1]);
    }
    pts = next;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [x, y] of pts) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const half = Math.max(0.5 * (maxX - minX), 0.5 * (maxY - minY), 1e-6);

  ctx.curve();
  for (let i = 0; i < pts.length; i++) {
    const x = ((pts[i][0] - cx) / half) * scale;
    const y = ((pts[i][1] - cy) / half) * scale;
    ctx.addPoint(x, y, 0.85);
  }
}`,
  },
  lorenz: {
    label: "Lorenz Attractor",
    mode: "script",
    coord_mode: "cartesian",
    units: "normalized",
    z_mode: "depth_norm",
    params: [
      { name: "steps", value: 3500, min: 500, max: 12000, step: 250 },
      { name: "sigma", value: 10, min: 2, max: 20, step: 0.5 },
      { name: "rho", value: 28, min: 10, max: 45, step: 0.5 },
      { name: "beta", value: 2.667, min: 0.5, max: 5, step: 0.05 },
      { name: "scale", value: 0.88, min: 0.2, max: 1.0, step: 0.02 },
    ],
    script: `function generate(ctx) {
  const steps = Math.max(200, Math.min(20000, Math.round(ctx.params.steps ?? 3500)));
  const sigma = Number(ctx.params.sigma ?? 10);
  const rho = Number(ctx.params.rho ?? 28);
  const beta = Number(ctx.params.beta ?? 2.667);
  const scale = Number(ctx.params.scale ?? 0.88);
  const dt = 0.008;

  let x = 0.1, y = 0.0, z = 0.0;
  const pts = [];
  for (let i = 0; i < steps + 200; i++) {
    const dx = sigma * (y - x);
    const dy = x * (rho - z) - y;
    const dz = x * y - beta * z;
    x += dx * dt;
    y += dy * dt;
    z += dz * dt;
    if (i >= 200) pts.push([x, z, y]);
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (const [px, py, pz] of pts) {
    if (px < minX) minX = px; if (px > maxX) maxX = px;
    if (py < minY) minY = py; if (py > maxY) maxY = py;
    if (pz < minZ) minZ = pz; if (pz > maxZ) maxZ = pz;
  }
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const half = Math.max(0.5 * (maxX - minX), 0.5 * (maxY - minY), 1e-6);
  const zSpan = Math.max(maxZ - minZ, 1e-6);

  ctx.curve();
  for (const [px, py, pz] of pts) {
    const nx = ((px - cx) / half) * scale;
    const ny = ((py - cy) / half) * scale;
    const nz = 0.25 + 0.75 * ((pz - minZ) / zSpan);
    ctx.addPoint(nx, ny, nz);
  }
}`,
  },
  clifford: {
    label: "Clifford Attractor",
    mode: "script",
    coord_mode: "cartesian",
    units: "normalized",
    z_mode: "depth_norm",
    params: [
      { name: "steps", value: 4000, min: 500, max: 15000, step: 250 },
      { name: "a", value: -1.4, min: -2.5, max: 2.5, step: 0.05 },
      { name: "b", value: 1.6, min: -2.5, max: 2.5, step: 0.05 },
      { name: "c", value: 1.0, min: -2.5, max: 2.5, step: 0.05 },
      { name: "d", value: 0.7, min: -2.5, max: 2.5, step: 0.05 },
      { name: "scale", value: 0.86, min: 0.2, max: 1.0, step: 0.02 },
    ],
    script: `function generate(ctx) {
  const steps = Math.max(200, Math.min(20000, Math.round(ctx.params.steps ?? 4000)));
  const a = Number(ctx.params.a ?? -1.4);
  const b = Number(ctx.params.b ?? 1.6);
  const c = Number(ctx.params.c ?? 1.0);
  const d = Number(ctx.params.d ?? 0.7);
  const scale = Number(ctx.params.scale ?? 0.86);

  let x = 0.1, y = 0.1;
  const pts = [];
  for (let i = 0; i < steps + 100; i++) {
    const nx = Math.sin(a * y) + c * Math.cos(a * x);
    const ny = Math.sin(b * x) + d * Math.cos(b * y);
    x = nx; y = ny;
    if (i >= 100) pts.push([x, y]);
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [px, py] of pts) {
    if (px < minX) minX = px; if (px > maxX) maxX = px;
    if (py < minY) minY = py; if (py > maxY) maxY = py;
  }
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const half = Math.max(0.5 * (maxX - minX), 0.5 * (maxY - minY), 1e-6);

  ctx.curve();
  for (let i = 0; i < pts.length; i++) {
    const nx = ((pts[i][0] - cx) / half) * scale;
    const ny = ((pts[i][1] - cy) / half) * scale;
    ctx.addPoint(nx, ny, 0.75);
  }
}`,
  },
};

export const ALL_PARAMETRIC_PRESETS = {
  ...PARAMETRIC_SIMPLE_PRESETS,
  ...PARAMETRIC_SCRIPT_PRESETS,
};

// --------------------------------------------------------------------------
// Model normalization
// --------------------------------------------------------------------------
function normalizeParamList(list, fallbackList) {
  const src = Array.isArray(list) ? list : fallbackList;
  return (src || [])
    .filter((p) => p && typeof p.name === "string")
    .map((p) => ({
      name: p.name,
      value: Number.isFinite(Number(p.value)) ? Number(p.value) : 0,
      min: Number.isFinite(Number(p.min)) ? Number(p.min) : 0,
      max: Number.isFinite(Number(p.max)) ? Number(p.max) : 1,
      step: Number(p.step) > 0 ? Number(p.step) : 0.01,
    }));
}

export function normalizeParametricOpFields(op) {
  if (!op) return op;
  op.parametric_mode = op.parametric_mode === "script" ? "script" : "simple";
  op.parametric_coord_mode = op.parametric_coord_mode === "cartesian" ? "cartesian" : "polar";
  op.parametric_units = op.parametric_units === "mm" ? "mm" : "normalized";
  op.parametric_z_ref = op.parametric_z_ref === "relief" ? "relief" : "blank";
  op.parametric_z_mode = op.parametric_z_mode === "raw_mm" ? "raw_mm" : "depth_norm";
  if (op.parametric_max_depth_mm === "" || op.parametric_max_depth_mm === undefined || op.parametric_max_depth_mm === null) {
    op.parametric_max_depth_mm = null;
  } else {
    const md = Number(op.parametric_max_depth_mm);
    op.parametric_max_depth_mm = Number.isFinite(md) && md > 0 ? Math.min(20, md) : null;
  }
  if (typeof op.parametric_expr_a !== "string") op.parametric_expr_a = DEFAULT_PARAMETRIC_FIELDS.parametric_expr_a;
  if (typeof op.parametric_expr_b !== "string") op.parametric_expr_b = DEFAULT_PARAMETRIC_FIELDS.parametric_expr_b;
  if (typeof op.parametric_expr_z !== "string") op.parametric_expr_z = DEFAULT_PARAMETRIC_FIELDS.parametric_expr_z;
  if (typeof op.parametric_script !== "string") op.parametric_script = "";
  if (op.parametric_script_curves !== null && !Array.isArray(op.parametric_script_curves)) {
    op.parametric_script_curves = null;
  }
  op.parametric_params = normalizeParamList(
    op.parametric_params,
    DEFAULT_PARAMETRIC_FIELDS.parametric_params.map((p) => ({ ...p }))
  );
  const tMin = Number(op.parametric_t_min);
  const tMax = Number(op.parametric_t_max);
  op.parametric_t_min = Number.isFinite(tMin) ? tMin : 0.0;
  op.parametric_t_max = Number.isFinite(tMax) ? tMax : 1.0;
  const cc = Math.round(Number(op.parametric_curve_count));
  op.parametric_curve_count = Number.isFinite(cc) ? Math.max(1, Math.min(2000, cc)) : 1;
  const tol = Number(op.parametric_chord_tol_mm);
  op.parametric_chord_tol_mm = Number.isFinite(tol) ? Math.max(0.002, Math.min(1.0, tol)) : 0.02;
  const mp = Math.round(Number(op.parametric_max_points));
  op.parametric_max_points = Number.isFinite(mp) ? Math.max(100, Math.min(500000, mp)) : 100000;
  op.parametric_clip_boundary = op.parametric_clip_boundary !== false;
  op.parametric_radial_check_mode = op.parametric_radial_check_mode === "warn" ? "warn" : "throttle";
  return op;
}

export function applyParametricPresetToOp(op, presetKey) {
  const preset = ALL_PARAMETRIC_PRESETS[presetKey];
  if (!op || !preset) return false;
  normalizeParametricOpFields(op);
  op.parametric_mode = preset.mode;
  op.parametric_coord_mode = preset.coord_mode || "polar";
  op.parametric_units = preset.units || "normalized";
  op.parametric_z_mode = preset.z_mode || "depth_norm";
  op.parametric_params = (preset.params || []).map((p) => ({ ...p }));
  if (preset.mode === "simple") {
    op.parametric_expr_a = preset.expr_a;
    op.parametric_expr_b = preset.expr_b;
    op.parametric_expr_z = preset.expr_z;
    op.parametric_t_min = preset.t_min ?? 0;
    op.parametric_t_max = preset.t_max ?? 1;
    op.parametric_curve_count = preset.curve_count ?? 1;
    op.parametric_chord_tol_mm = preset.chord_tol_mm ?? 0.02;
  } else {
    op.parametric_script = preset.script || "";
    op.parametric_script_curves = null;
  }
  return true;
}

// --------------------------------------------------------------------------
// Sandboxed JS Script Worker Runner with Timeout Guard (terminate & respawn)
// --------------------------------------------------------------------------
class ParametricScriptRunner {
  constructor() {
    this._worker = null;
    this._reqId = 0;
    this._active = null;
  }

  _spawn() {
    if (this._worker) return this._worker;
    if (typeof Worker === "undefined") {
      throw new Error("Web Workers are not supported in this environment");
    }
    this._worker = new Worker(new URL("./parametric-worker.js", import.meta.url), {
      type: "module",
    });
    this._worker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (!this._active || msg.id !== this._active.id) return;
      const cur = this._active;
      this._active = null;
      clearTimeout(cur.timer);
      cur.resolve({
        ok: Boolean(msg.ok),
        curves: Array.isArray(msg.curves) ? msg.curves : [],
        pointCount: Number(msg.pointCount) || 0,
        truncated: Boolean(msg.truncated),
        error: msg.error || null,
      });
    };
    this._worker.onerror = (ev) => {
      const cur = this._active;
      this._active = null;
      this._terminate();
      if (cur) {
        clearTimeout(cur.timer);
        cur.resolve({
          ok: false,
          curves: [],
          pointCount: 0,
          truncated: false,
          error: ev?.message || "Parametric script worker error",
        });
      }
    };
    return this._worker;
  }

  _terminate() {
    if (this._worker) {
      try {
        this._worker.terminate();
      } catch (_) {
        // ignore
      }
      this._worker = null;
    }
  }

  run(script, opts = {}) {
    const timeoutMs = Number(opts.timeoutMs) > 0 ? Number(opts.timeoutMs) : SCRIPT_TIMEOUT_MS;
    if (this._active) {
      // Cancel previous run cleanly
      const prev = this._active;
      this._active = null;
      clearTimeout(prev.timer);
      prev.resolve({ ok: false, curves: [], pointCount: 0, truncated: false, error: null, cancelled: true });
    }
    let worker;
    try {
      worker = this._spawn();
    } catch (err) {
      return Promise.resolve({
        ok: false,
        curves: [],
        pointCount: 0,
        truncated: false,
        error: err?.message || String(err),
      });
    }
    const id = ++this._reqId;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        if (this._active && this._active.id === id) {
          this._active = null;
          this._terminate(); // Terminate hung worker; next run respawns fresh
          resolve({
            ok: false,
            curves: [],
            pointCount: 0,
            truncated: false,
            error: `Script timed out after ${timeoutMs} ms (infinite loop guard)`,
          });
        }
      }, timeoutMs);
      this._active = { id, resolve, timer };
      worker.postMessage({
        id,
        script: String(script || ""),
        params: opts.params || {},
        R_mm: Number(opts.R_mm) || 18.0,
        coordMode: opts.coordMode || "polar",
        units: opts.units || "normalized",
        maxPoints: Number(opts.maxPoints) || 100000,
      });
    });
  }
}

const scriptRunner = new ParametricScriptRunner();

export function runParametricScript(script, opts = {}) {
  return scriptRunner.run(script, opts);
}

// --------------------------------------------------------------------------
// Shared UI Controller State
// --------------------------------------------------------------------------
const uiState = {
  ctx: null,
  editors: new Map(), // opId -> { view, container }
  previewTimer: null,
  previewSeq: 0,
  lastStatusByOp: new Map(), // opId -> { error, warnings, pointCount, curveCount }
  autoRunByOp: new Map(), // opId -> boolean (default true)
};

export function initParametricUI(ctx) {
  uiState.ctx = ctx || null;
}

export function destroyParametricEditors() {
  for (const [, entry] of uiState.editors.entries()) {
    try {
      entry.view?.destroy?.();
    } catch (_) {
      // ignore
    }
  }
  uiState.editors.clear();
}

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function computeMachinableRadiusMm(project, sideSetup) {
  const b = project?.blank || {};
  const cutR = Math.max(0.5, 0.5 * Number(b.diameter || 40) - Number(b.rim_margin || 0));
  const inset = sideSetup?.add_coin_rim ? Number(sideSetup.rim_width || 0) : 0;
  return Math.max(1.0, cutR - inset);
}

function paramsToMap(params) {
  const out = {};
  for (const p of params || []) {
    if (p && p.name) {
      const v = Number(p.value);
      out[p.name] = Number.isFinite(v) ? v : 0;
    }
  }
  return out;
}

function convertRawCurvesLocally(rawCurves, op, project, sideSetup) {
  const R_mm = computeMachinableRadiusMm(project, sideSetup);
  const faceDepth = Number(sideSetup?.face_depth || 0);
  const effMaxDepth =
    op.parametric_max_depth_mm != null && Number(op.parametric_max_depth_mm) > 0
      ? Number(op.parametric_max_depth_mm)
      : Number(op.max_stepdown || 0.1);
  const isPolar = op.parametric_coord_mode !== "cartesian";
  const isNorm = op.parametric_units !== "mm";
  const isDepthNorm = op.parametric_z_mode !== "raw_mm";

  const out = [];
  for (const curve of rawCurves || []) {
    if (!Array.isArray(curve) || curve.length < 2) continue;
    const pts = [];
    for (const pt of curve) {
      if (!Array.isArray(pt) || pt.length < 2) continue;
      const a = Number(pt[0]);
      const b = Number(pt[1]);
      const zv = pt.length >= 3 ? Number(pt[2]) : 1.0;
      if (!Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(zv)) continue;
      let x, y;
      if (isPolar) {
        const rMm = isNorm ? a * R_mm : a;
        x = rMm * Math.cos(b);
        y = rMm * Math.sin(b);
      } else {
        x = isNorm ? a * R_mm : a;
        y = isNorm ? b * R_mm : b;
      }
      const zMm = isDepthNorm
        ? -faceDepth - Math.max(0, Math.min(1, zv)) * effMaxDepth
        : zv;
      pts.push([x, y, zMm]);
    }
    if (pts.length >= 2) out.push(pts);
  }
  return out;
}

function updateCardStatusBanner(opId) {
  if (typeof document === "undefined") return;
  const el = document.querySelector(`[data-param-status-for="${opId}"]`);
  if (!el) return;
  const st = uiState.lastStatusByOp.get(opId);
  if (!st) {
    el.innerHTML = "";
    return;
  }
  const parts = [];
  if (st.error) {
    parts.push(`<div class="func-err">✖ ${esc(st.error)}</div>`);
  }
  for (const w of st.warnings || []) {
    parts.push(`<div class="func-warn">⚠ ${esc(w)}</div>`);
  }
  if (!st.error && st.pointCount > 0) {
    parts.push(
      `<div class="func-ok">✓ Preview: ${st.curveCount} curve${st.curveCount === 1 ? "" : "s"} · ${st.pointCount.toLocaleString()} pts</div>`
    );
  }
  el.innerHTML = parts.join("");
}

export async function refreshParametricPreview(op, { runScript = true } = {}) {
  if (!op || op.strategy !== "parametric_curve" || !uiState.ctx) return null;
  normalizeParametricOpFields(op);
  const seq = ++uiState.previewSeq;
  const project = uiState.ctx.getProject?.();
  const side = uiState.ctx.getActiveSide?.() || "obverse";
  const sideSetup = uiState.ctx.getSideSetup?.();
  const backend = uiState.ctx.getBackend?.();
  const R_mm = computeMachinableRadiusMm(project, sideSetup);

  if (op.parametric_mode === "script" && runScript) {
    const res = await runParametricScript(op.parametric_script, {
      params: paramsToMap(op.parametric_params),
      R_mm,
      coordMode: op.parametric_coord_mode,
      units: op.parametric_units,
      maxPoints: op.parametric_max_points,
    });
    if (seq !== uiState.previewSeq || res.cancelled) return null;
    if (!res.ok) {
      op.parametric_script_curves = null;
      uiState.lastStatusByOp.set(op.id, {
        error: res.error || "Script execution failed",
        warnings: [],
        pointCount: 0,
        curveCount: 0,
      });
      updateCardStatusBanner(op.id);
      uiState.ctx.onPreviewCurves?.([], { op });
      return null;
    }
    op.parametric_script_curves = res.curves;
    if (res.truncated) {
      uiState.lastStatusByOp.set(op.id, {
        error: null,
        warnings: [`Point cap reached (${op.parametric_max_points.toLocaleString()} pts)`],
        pointCount: res.pointCount,
        curveCount: res.curves.length,
      });
    }
  }

  let previewRes = null;
  if (backend && typeof backend.parametricPreview === "function" && project) {
    try {
      previewRes = await backend.parametricPreview({
        project,
        side,
        op_id: op.id,
        operation: op,
      });
    } catch (err) {
      if (op.parametric_mode === "script" && Array.isArray(op.parametric_script_curves)) {
        // Fallback to local conversion for script curves if backend preview endpoint isn't ready
        const localCurves = convertRawCurvesLocally(op.parametric_script_curves, op, project, sideSetup);
        let pts = 0;
        for (const c of localCurves) pts += c.length;
        previewRes = { ok: true, polylines: localCurves, curves: localCurves, point_count: pts, errors: [], warnings: [] };
      } else {
        previewRes = { ok: false, polylines: [], curves: [], errors: [{ message: err?.message || String(err) }], warnings: [] };
      }
    }
  } else if (op.parametric_mode === "script" && Array.isArray(op.parametric_script_curves)) {
    const localCurves = convertRawCurvesLocally(op.parametric_script_curves, op, project, sideSetup);
    let pts = 0;
    for (const c of localCurves) pts += c.length;
    previewRes = { ok: true, polylines: localCurves, curves: localCurves, point_count: pts, errors: [], warnings: [] };
  }

  if (seq !== uiState.previewSeq) return null;

  if (!previewRes) return null;

  const errs = Array.isArray(previewRes.errors) ? previewRes.errors : [];
  const errMsg =
    previewRes.error ||
    (errs.length > 0
      ? errs
          .map((e) => {
            if (typeof e === "string") return e;
            const prefix = e.field ? `[${e.field}] ` : "";
            const loc = e.line ? `L${e.line}:${e.col || 1} ` : "";
            return `${prefix}${loc}${e.message || e.msg || "Error"}`;
          })
          .join("; ")
      : null);

  const curves = Array.isArray(previewRes.polylines)
    ? previewRes.polylines
    : Array.isArray(previewRes.curves)
      ? previewRes.curves
      : [];
  let pointCount = Number(previewRes.point_count ?? previewRes.pointCount);
  if (!Number.isFinite(pointCount)) {
    pointCount = 0;
    for (const c of curves) pointCount += Array.isArray(c) ? c.length : 0;
  }

  uiState.lastStatusByOp.set(op.id, {
    error: errMsg,
    warnings: Array.isArray(previewRes.warnings) ? previewRes.warnings : [],
    pointCount,
    curveCount: curves.length,
  });
  updateCardStatusBanner(op.id);
  uiState.ctx.onPreviewCurves?.(curves, { op, meta: previewRes });
  return previewRes;
}

export function scheduleParametricPreview(op, { delayMs = PREVIEW_DEBOUNCE_MS, runScript = true } = {}) {
  if (uiState.previewTimer) clearTimeout(uiState.previewTimer);
  uiState.previewTimer = setTimeout(() => {
    uiState.previewTimer = null;
    refreshParametricPreview(op, { runScript });
  }, delayMs);
}

export function clearParametricPreview() {
  if (uiState.previewTimer) {
    clearTimeout(uiState.previewTimer);
    uiState.previewTimer = null;
  }
  uiState.ctx?.onPreviewCurves?.([], { op: null });
}

// --------------------------------------------------------------------------
// Operation Card HTML Builder & Event Binder
// --------------------------------------------------------------------------
export function buildParametricOpHtml(op) {
  normalizeParametricOpFields(op);
  const isScript = op.parametric_mode === "script";
  const isPolar = op.parametric_coord_mode !== "cartesian";
  const isNormUnits = op.parametric_units !== "mm";
  const isReliefRef = op.parametric_z_ref === "relief";
  const isRawZ = op.parametric_z_mode === "raw_mm";
  const autoRun = uiState.autoRunByOp.get(op.id) !== false;

  const simpleOpts = Object.entries(PARAMETRIC_SIMPLE_PRESETS)
    .map(([k, p]) => `<option value="${esc(k)}">${esc(p.label)}</option>`)
    .join("");
  const scriptOpts = Object.entries(PARAMETRIC_SCRIPT_PRESETS)
    .map(([k, p]) => `<option value="${esc(k)}">${esc(p.label)}</option>`)
    .join("");

  const labelA = isPolar ? "r(t, k)" : "x(t, k)";
  const labelB = isPolar ? "theta(t, k)" : "y(t, k)";
  const maxDepthPlaceholder = Number(op.max_stepdown || 0.1).toFixed(3);
  const maxDepthVal = op.parametric_max_depth_mm != null ? op.parametric_max_depth_mm : "";

  const paramsRows = (op.parametric_params || [])
    .map(
      (p, i) => `
        <tr data-pidx="${i}">
          <td><input type="text" class="param-p-name func-p-name" value="${esc(p.name)}" /></td>
          <td><input type="number" class="param-p-val" step="any" value="${esc(p.value)}" /></td>
          <td><input type="number" class="param-p-min" step="any" value="${esc(p.min)}" /></td>
          <td><input type="number" class="param-p-max" step="any" value="${esc(p.max)}" /></td>
          <td><input type="number" class="param-p-step" step="any" min="0.0001" value="${esc(p.step)}" /></td>
          <td><button type="button" class="btn btn-ghost btn-xs param-p-del" title="Remove parameter">✕</button></td>
        </tr>
      `
    )
    .join("");

  const slidersHtml = (op.parametric_params || [])
    .map(
      (p, i) => `
        <div class="slider-row" style="margin-bottom:4px;">
          <div class="row-between" style="font-size:11px;">
            <code>${esc(p.name)}</code>
            <span class="func-slider-val" data-param-slider-val="${i}">${esc(p.value)}</span>
          </div>
          <input type="range" class="param-p-slider" data-pidx="${i}" min="${esc(p.min)}" max="${esc(p.max)}" step="${esc(p.step)}" value="${esc(p.value)}" />
        </div>
      `
    )
    .join("");

  const modeSectionHtml = isScript
    ? `
      <div class="param-script-section">
        <div class="row-between" style="margin-bottom:4px;">
          <span class="func-hint" style="margin:0;">Define <code>function generate(ctx)</code> using <code>ctx.curve()</code>, <code>ctx.addPoint(a,b,z)</code>, <code>ctx.params</code></span>
          <div class="row-gap" style="gap:4px;">
            <label class="check-row small-check" style="margin:0;">
              <input type="checkbox" class="param-autorun" ${autoRun ? "checked" : ""} />
              <span>Auto-run</span>
            </label>
            <button type="button" class="btn btn-secondary btn-xs param-run-btn" title="Execute script in sandboxed worker &amp; update 3D preview">▶ Run</button>
          </div>
        </div>
        <div class="func-editor param-cm-host" data-param-editor-for="${esc(op.id)}"></div>
        <textarea class="func-code-fallback param-script-fallback" style="display:none;" spellcheck="false">${esc(op.parametric_script)}</textarea>
      </div>
    `
    : `
      <div class="param-expr-section">
        <label class="field" style="margin-bottom:5px;">
          <span><code>${labelA}</code></span>
          <input type="text" class="param-expr-a param-mono-input" spellcheck="false" value="${esc(op.parametric_expr_a)}" />
        </label>
        <label class="field" style="margin-bottom:5px;">
          <span><code>${labelB}</code></span>
          <input type="text" class="param-expr-b param-mono-input" spellcheck="false" value="${esc(op.parametric_expr_b)}" />
        </label>
        <label class="field" style="margin-bottom:6px;">
          <span><code>z(t, k)</code> <span class="muted-note" style="margin:0;">(${isRawZ ? "Raw mm Z ≤ 0" : "Normalized depth 0..1; ≤0 retracts"})</span></span>
          <input type="text" class="param-expr-z param-mono-input" spellcheck="false" value="${esc(op.parametric_expr_z)}" />
        </label>
        <div class="grid-4 param-domain-grid">
          <label class="field" style="margin-bottom:0;">
            <span>t min</span>
            <input type="number" class="param-t-min" step="0.1" value="${esc(op.parametric_t_min)}" />
          </label>
          <label class="field" style="margin-bottom:0;">
            <span>t max</span>
            <input type="number" class="param-t-max" step="0.1" value="${esc(op.parametric_t_max)}" />
          </label>
          <label class="field" style="margin-bottom:0;">
            <span>Curves N</span>
            <input type="number" class="param-curve-count" min="1" max="2000" step="1" value="${esc(op.parametric_curve_count)}" />
          </label>
          <label class="field" style="margin-bottom:0;">
            <span>Chord tol</span>
            <input type="number" class="param-chord-tol" min="0.002" max="1" step="0.005" value="${esc(op.parametric_chord_tol_mm)}" title="Max adaptive chord error in mm" />
          </label>
        </div>
        <div class="func-hint">Vars: <code>t</code>, <code>k</code> (0..N-1), <code>N</code>, <code>R_mm</code>, <code>pi</code>, <code>tau</code> + named params below.</div>
      </div>
    `;

  return `
    <div class="param-config-box" data-param-op-id="${esc(op.id)}">
      <div class="row-between" style="gap:6px; margin-bottom:6px; flex-wrap:wrap;">
        <div class="func-mode-toggle param-mode-toggle" role="group" aria-label="Parametric authoring mode">
          <button type="button" class="pill${!isScript ? " active" : ""}" data-param-mode="simple">Simple Expressions</button>
          <button type="button" class="pill${isScript ? " active" : ""}" data-param-mode="script">JS Script</button>
        </div>
        <select class="param-preset-select" aria-label="Parametric curve preset" style="flex:1; min-width:130px;">
          <option value="">Load Preset…</option>
          <optgroup label="Simple Expressions">${simpleOpts}</optgroup>
          <optgroup label="JS Script Curves">${scriptOpts}</optgroup>
        </select>
      </div>

      ${modeSectionHtml}

      <div class="func-errors param-status-banner" data-param-status-for="${esc(op.id)}"></div>

      <div class="param-common-grid grid-2" style="margin-top:8px;">
        <label class="field" style="margin-bottom:0;">
          <span>Coordinates</span>
          <select class="param-coord-mode">
            <option value="polar" ${isPolar ? "selected" : ""}>Polar (r, θ)</option>
            <option value="cartesian" ${!isPolar ? "selected" : ""}>Cartesian (x, y)</option>
          </select>
        </label>
        <label class="field" style="margin-bottom:0;">
          <span>XY / R Units</span>
          <select class="param-units">
            <option value="normalized" ${isNormUnits ? "selected" : ""}>Normalized (0..1 / ±1)</option>
            <option value="mm" ${!isNormUnits ? "selected" : ""}>Millimeters (mm)</option>
          </select>
        </label>
        <label class="field" style="margin-bottom:0;">
          <span>Z Reference</span>
          <select class="param-z-ref">
            <option value="blank" ${!isReliefRef ? "selected" : ""}>Faced Blank</option>
            <option value="relief" ${isReliefRef ? "selected" : ""}>Draped on Relief</option>
          </select>
        </label>
        <label class="field" style="margin-bottom:0;">
          <span>Z Mode</span>
          <select class="param-z-mode">
            <option value="depth_norm" ${!isRawZ ? "selected" : ""}>Normalized Depth (0..1)</option>
            <option value="raw_mm" ${isRawZ ? "selected" : ""}>Raw mm (Z ≤ 0)</option>
          </select>
        </label>
      </div>

      <div class="grid-2" style="margin-top:6px;">
        ${
          !isRawZ
            ? `
        <label class="field" style="margin-bottom:0;">
          <span>Max Cut Depth (mm) <span class="help-tip" data-tip="Depth mapped to z=1.0 in Normalized Depth mode. Defaults to Max Stepdown for single-pass engraving; deeper values trigger auto-stepdown.">?</span></span>
          <input type="number" class="param-max-depth" step="0.01" min="0.005" max="20" placeholder="Auto (${maxDepthPlaceholder})" value="${esc(maxDepthVal)}" />
        </label>
        `
            : `<div></div>`
        }
        <label class="field" style="margin-bottom:0;">
          <span>Radial Check <span class="help-tip" data-tip="Evaluates lateral engagement against simulated stock: Throttle Feed proportionally slows feedrate where engagement exceeds Stepover; Warn Only highlights overloaded segments.">?</span></span>
          <select class="param-radial-check">
            <option value="throttle" ${op.parametric_radial_check_mode !== "warn" ? "selected" : ""}>Throttle Feed</option>
            <option value="warn" ${op.parametric_radial_check_mode === "warn" ? "selected" : ""}>Warn Only</option>
          </select>
        </label>
      </div>

      <div class="row-between" style="margin-top:6px;">
        <label class="check-row small-check" style="margin:0;">
          <input type="checkbox" class="param-clip-boundary" ${op.parametric_clip_boundary !== false ? "checked" : ""} />
          <span>Clip to Rim &amp; Area Mask</span>
        </label>
        <button type="button" class="btn btn-ghost btn-xs param-preview-btn" title="Refresh live 3D curve preview in viewport">👁 Preview</button>
      </div>

      <div class="param-params-box" style="margin-top:8px;">
        <div class="row-between" style="margin-bottom:4px;">
          <span class="muted-note" style="margin:0; font-weight:600;">Parameters</span>
          <button type="button" class="btn btn-ghost btn-xs param-add-btn">+ Param</button>
        </div>
        ${
          (op.parametric_params || []).length > 0
            ? `
          <table class="func-params-table">
            <thead><tr><th>Name</th><th>Val</th><th>Min</th><th>Max</th><th>Step</th><th></th></tr></thead>
            <tbody>${paramsRows}</tbody>
          </table>
          <div class="func-sliders">${slidersHtml}</div>
        `
            : `<div class="muted-note" style="margin:2px 0;">No parameters yet. Click + Param to add a live slider.</div>`
        }
      </div>
    </div>

    <div class="grid-2" style="margin-top:6px;">
      <label class="field">
        <span>Stepover Limit (mm) <span class="help-tip" data-tip="Lateral engagement threshold for radial overload detection and feed throttling.">?</span></span>
        <input type="number" class="op-stepover" step="0.005" min="0.005" value="${op.stepover}" />
      </label>
      <label class="field">
        <span>Max Stepdown (mm) <span class="help-tip" data-tip="Maximum axial Z depth per progressive stepdown pass along the curve.">?</span></span>
        <input type="number" class="op-stepdown" step="0.005" min="0.005" value="${op.max_stepdown}" />
      </label>
    </div>
  `;
}

function buildScriptCompletionSource(op) {
  return (context) => {
    const word = context.matchBefore(/[A-Za-z_][\w.]*/);
    if (!word && !context.explicit) return null;
    const opts = [
      { label: "ctx.params", type: "property", detail: "object", info: "Named parameter values from the Parameters table" },
      { label: "ctx.R_mm", type: "property", detail: "number", info: "Machinable coin radius in mm" },
      { label: "ctx.coordMode", type: "property", detail: '"polar"|"cartesian"' },
      { label: "ctx.units", type: "property", detail: '"normalized"|"mm"' },
      { label: "ctx.PI", type: "constant", detail: "Math.PI" },
      { label: "ctx.TAU", type: "constant", detail: "2 * Math.PI" },
      { label: "ctx.curve()", type: "method", detail: "Start a new disconnected curve" },
      { label: "ctx.addPoint(a, b, z)", type: "method", detail: "Append point (r,θ,z) or (x,y,z)" },
      { label: "ctx.moveTo(a, b, z)", type: "method", detail: "Start new curve at point" },
      { label: "ctx.lineTo(a, b, z)", type: "method", detail: "Append point to current curve" },
    ];
    for (const p of op.parametric_params || []) {
      if (p?.name) {
        opts.push({ label: `ctx.params.${p.name}`, type: "variable", detail: `= ${p.value}` });
      }
    }
    return {
      from: word ? word.from : context.pos,
      options: opts,
      validFor: /^[\w.]*$/,
    };
  };
}

export function bindParametricOpCard(card, op, idx, callbacks) {
  const box = card.querySelector(".param-config-box");
  if (!box) return;
  normalizeParametricOpFields(op);

  const commit = ({ rerender = false, preview = true, runScript = true } = {}) => {
    callbacks.onOpChanged?.({ op, idx, rerender });
    if (preview) {
      scheduleParametricPreview(op, { runScript });
    }
  };

  // Mode toggle
  box.querySelectorAll("[data-param-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const nextMode = btn.dataset.paramMode === "script" ? "script" : "simple";
      if (op.parametric_mode === nextMode) return;
      op.parametric_mode = nextMode;
      if (nextMode === "script" && !String(op.parametric_script || "").trim()) {
        applyParametricPresetToOp(op, "hilbert");
      }
      commit({ rerender: true, preview: true, runScript: true });
    });
  });

  // Preset selector
  const presetSel = box.querySelector(".param-preset-select");
  if (presetSel) {
    presetSel.addEventListener("change", (e) => {
      const key = e.target.value;
      if (!key) return;
      if (applyParametricPresetToOp(op, key)) {
        commit({ rerender: true, preview: true, runScript: true });
      }
    });
  }

  // Simple expression inputs
  const exprA = box.querySelector(".param-expr-a");
  const exprB = box.querySelector(".param-expr-b");
  const exprZ = box.querySelector(".param-expr-z");
  if (exprA) {
    exprA.addEventListener("input", (e) => {
      op.parametric_expr_a = e.target.value;
      commit({ rerender: false, preview: true });
    });
  }
  if (exprB) {
    exprB.addEventListener("input", (e) => {
      op.parametric_expr_b = e.target.value;
      commit({ rerender: false, preview: true });
    });
  }
  if (exprZ) {
    exprZ.addEventListener("input", (e) => {
      op.parametric_expr_z = e.target.value;
      commit({ rerender: false, preview: true });
    });
  }

  const tMinEl = box.querySelector(".param-t-min");
  const tMaxEl = box.querySelector(".param-t-max");
  const countEl = box.querySelector(".param-curve-count");
  const tolEl = box.querySelector(".param-chord-tol");
  if (tMinEl) {
    tMinEl.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      op.parametric_t_min = Number.isFinite(v) ? v : 0;
      commit({ rerender: false, preview: true });
    });
  }
  if (tMaxEl) {
    tMaxEl.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      op.parametric_t_max = Number.isFinite(v) ? v : 1;
      commit({ rerender: false, preview: true });
    });
  }
  if (countEl) {
    countEl.addEventListener("change", (e) => {
      const v = Math.max(1, Math.min(2000, Math.round(Number(e.target.value) || 1)));
      op.parametric_curve_count = v;
      e.target.value = String(v);
      commit({ rerender: false, preview: true });
    });
  }
  if (tolEl) {
    tolEl.addEventListener("change", (e) => {
      const v = Math.max(0.002, Math.min(1.0, Number(e.target.value) || 0.02));
      op.parametric_chord_tol_mm = v;
      e.target.value = String(v);
      commit({ rerender: false, preview: true });
    });
  }

  // Script mode CodeMirror 6 editor or fallback textarea
  const cmHost = box.querySelector(".param-cm-host");
  const fallbackTa = box.querySelector(".param-script-fallback");
  const autoRunEl = box.querySelector(".param-autorun");
  const runBtn = box.querySelector(".param-run-btn");

  if (autoRunEl) {
    autoRunEl.addEventListener("change", (e) => {
      uiState.autoRunByOp.set(op.id, e.target.checked);
    });
  }
  if (runBtn) {
    runBtn.addEventListener("click", () => {
      refreshParametricPreview(op, { runScript: true });
    });
  }

  if (cmHost) {
    const prev = uiState.editors.get(op.id);
    if (prev) {
      try {
        prev.view?.destroy?.();
      } catch (_) {
        // ignore
      }
      uiState.editors.delete(op.id);
    }
    const CM = typeof window !== "undefined" ? window.CM : null;
    if (CM && CM.EditorView) {
      const view = new CM.EditorView({
        parent: cmHost,
        state: CM.EditorState.create({
          doc: String(op.parametric_script || ""),
          extensions: [
            CM.basicSetup,
            CM.EditorView.lineWrapping,
            CM.keymap.of([CM.indentWithTab]),
            CM.oneDark,
            CM.javascript(),
            CM.autocompletion({
              override: [buildScriptCompletionSource(op)],
              activateOnTyping: true,
            }),
            CM.EditorView.updateListener.of((upd) => {
              if (upd.docChanged) {
                op.parametric_script = upd.state.doc.toString();
                const shouldAuto = uiState.autoRunByOp.get(op.id) !== false;
                commit({ rerender: false, preview: shouldAuto, runScript: shouldAuto });
              }
            }),
            CM.EditorView.theme({
              "&": { fontSize: "12px", maxHeight: "260px" },
              ".cm-scroller": { fontFamily: "var(--font-mono)", minHeight: "120px" },
            }),
          ],
        }),
      });
      uiState.editors.set(op.id, { view, container: cmHost });
    } else if (fallbackTa) {
      cmHost.style.display = "none";
      fallbackTa.style.display = "block";
      fallbackTa.addEventListener("input", (e) => {
        op.parametric_script = e.target.value;
        const shouldAuto = uiState.autoRunByOp.get(op.id) !== false;
        commit({ rerender: false, preview: shouldAuto, runScript: shouldAuto });
      });
    }
  }

  // Common controls
  box.querySelector(".param-coord-mode")?.addEventListener("change", (e) => {
    op.parametric_coord_mode = e.target.value === "cartesian" ? "cartesian" : "polar";
    commit({ rerender: true, preview: true, runScript: true });
  });
  box.querySelector(".param-units")?.addEventListener("change", (e) => {
    op.parametric_units = e.target.value === "mm" ? "mm" : "normalized";
    commit({ rerender: false, preview: true, runScript: true });
  });
  box.querySelector(".param-z-ref")?.addEventListener("change", (e) => {
    op.parametric_z_ref = e.target.value === "relief" ? "relief" : "blank";
    commit({ rerender: false, preview: true, runScript: false });
  });
  box.querySelector(".param-z-mode")?.addEventListener("change", (e) => {
    op.parametric_z_mode = e.target.value === "raw_mm" ? "raw_mm" : "depth_norm";
    commit({ rerender: true, preview: true, runScript: false });
  });
  box.querySelector(".param-max-depth")?.addEventListener("change", (e) => {
    const raw = String(e.target.value ?? "").trim();
    if (raw === "") {
      op.parametric_max_depth_mm = null;
    } else {
      const v = Number(raw);
      op.parametric_max_depth_mm = Number.isFinite(v) && v > 0 ? Math.min(20, Math.max(0.005, v)) : null;
    }
    e.target.value = op.parametric_max_depth_mm != null ? String(op.parametric_max_depth_mm) : "";
    commit({ rerender: false, preview: true, runScript: false });
  });
  box.querySelector(".param-radial-check")?.addEventListener("change", (e) => {
    op.parametric_radial_check_mode = e.target.value === "warn" ? "warn" : "throttle";
    commit({ rerender: false, preview: false });
  });
  box.querySelector(".param-clip-boundary")?.addEventListener("change", (e) => {
    op.parametric_clip_boundary = e.target.checked;
    commit({ rerender: false, preview: true, runScript: false });
  });
  box.querySelector(".param-preview-btn")?.addEventListener("click", () => {
    refreshParametricPreview(op, { runScript: op.parametric_mode === "script" });
  });

  // Parameters table + live sliders
  box.querySelector(".param-add-btn")?.addEventListener("click", () => {
    const existing = new Set((op.parametric_params || []).map((p) => p.name));
    let n = 1;
    let name = `p${n}`;
    while (existing.has(name)) {
      n += 1;
      name = `p${n}`;
    }
    op.parametric_params.push({ name, value: 1, min: 0, max: 10, step: 0.1 });
    commit({ rerender: true, preview: true, runScript: true });
  });

  box.querySelectorAll("tbody tr[data-pidx]").forEach((tr) => {
    const pidx = Number(tr.dataset.pidx);
    const param = op.parametric_params[pidx];
    if (!param) return;

    tr.querySelector(".param-p-name")?.addEventListener("change", (e) => {
      const clean = String(e.target.value || "").trim().replace(/[^a-zA-Z0-9_]/g, "");
      if (clean) {
        param.name = clean;
        e.target.value = clean;
        commit({ rerender: true, preview: true, runScript: true });
      } else {
        e.target.value = param.name;
      }
    });
    tr.querySelector(".param-p-val")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      if (!Number.isFinite(v)) return;
      param.value = v;
      const slider = box.querySelector(`.param-p-slider[data-pidx="${pidx}"]`);
      if (slider) slider.value = String(v);
      const valSpan = box.querySelector(`[data-param-slider-val="${pidx}"]`);
      if (valSpan) valSpan.textContent = String(v);
      commit({ rerender: false, preview: true, runScript: true });
    });
    tr.querySelector(".param-p-min")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v)) {
        param.min = v;
        const slider = box.querySelector(`.param-p-slider[data-pidx="${pidx}"]`);
        if (slider) slider.min = String(v);
        commit({ rerender: false, preview: false });
      }
    });
    tr.querySelector(".param-p-max")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v)) {
        param.max = v;
        const slider = box.querySelector(`.param-p-slider[data-pidx="${pidx}"]`);
        if (slider) slider.max = String(v);
        commit({ rerender: false, preview: false });
      }
    });
    tr.querySelector(".param-p-step")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (Number.isFinite(v) && v > 0) {
        param.step = v;
        const slider = box.querySelector(`.param-p-slider[data-pidx="${pidx}"]`);
        if (slider) slider.step = String(v);
        commit({ rerender: false, preview: false });
      }
    });
    tr.querySelector(".param-p-del")?.addEventListener("click", () => {
      op.parametric_params.splice(pidx, 1);
      commit({ rerender: true, preview: true, runScript: true });
    });
  });

  box.querySelectorAll(".param-p-slider").forEach((slider) => {
    const pidx = Number(slider.dataset.pidx);
    const param = op.parametric_params[pidx];
    if (!param) return;
    slider.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      if (!Number.isFinite(v)) return;
      param.value = v;
      const valInput = box.querySelector(`tr[data-pidx="${pidx}"] .param-p-val`);
      if (valInput) valInput.value = String(v);
      const valSpan = box.querySelector(`[data-param-slider-val="${pidx}"]`);
      if (valSpan) valSpan.textContent = String(v);
      commit({ rerender: false, preview: true, runScript: true });
    });
  });

  updateCardStatusBanner(op.id);
}
