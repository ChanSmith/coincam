// CoinCAM — Function-based heightmap & overlay UI (Relief tab → Function source + Function Overlay)
// Vendored CodeMirror 6 (window.CM from /static/vendor/codemirror.bundle.js), parameter sliders,
// range badge, presets, convert buttons, live debounced preview and client-WebGPU raster fallback.

export const FUNC_MODES = ["simple", "wgsl", "glsl"];
const MODE_LABELS = { simple: "Simple", wgsl: "WGSL", glsl: "GLSL" };
const OVERLAY_BLEND_LABELS = {
  add: "Add",
  max: "Max",
  subtract: "Subtract",
  multiply: "Multiply",
  anisotropic: "Anisotropic (Flat Shimmer)",
};
const OVERLAY_BLEND_SHORT = {
  add: "Add",
  max: "Max",
  subtract: "Sub",
  multiply: "Mul",
  anisotropic: "Aniso",
};
const OVERLAY_MASK_SHORT = {
  all: "All",
  field_only: "Field",
  model_only: "Model",
  rim_only: "Rim",
};
const CURATED_COIN_FONTS = [
  "Georgia",
  "Times New Roman",
  "Garamond",
  "Cinzel",
  "Arial Black",
  "Impact",
  "Courier New",
];
const TEXT_RASTER_SIZE = 1024;
const PREVIEW_DEBOUNCE_MS = 300;

export const COORDS_FIELDS = ["x", "y", "r", "theta", "x_mm", "y_mm", "r_mm", "R_mm", "tile_ix", "tile_iy", "z", "z_mm"];
const SIMPLE_CONSTANTS = ["pi", "tau", "e"];
const FALLBACK_PRELUDE = [
  "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "sqrt", "abs", "sign",
  "floor", "ceil", "round", "fract", "mod", "min", "max", "clamp", "mix", "step", "smoothstep", "exp",
  "log", "log2", "pow", "noise2", "fbm", "voronoi",
];
const RESERVED_NAMES = new Set([...COORDS_FIELDS, ...SIMPLE_CONSTANTS, ...FALLBACK_PRELUDE, "c", "P", "fn", "let", "var", "return", "if", "else", "float", "int"]);

export const FUNC_PRESETS = {
  rings: {
    label: "Rings",
    code: "0.5 + 0.5*cos(tau*freq*r)",
    params: [{ name: "freq", value: 10, min: 1, max: 40, step: 0.5 }],
  },
  rosette: {
    label: "Rosette",
    code: "0.5 + 0.5*sin(petals*theta + twist*tau*r) * (1 - 0.6*r)",
    params: [
      { name: "petals", value: 12, min: 2, max: 48, step: 1 },
      { name: "twist", value: 1, min: -4, max: 4, step: 0.05 },
    ],
  },
  ripples: {
    label: "Ripples",
    code: "exp(-decay*r) * cos(tau*freq*r)",
    params: [
      { name: "freq", value: 6, min: 1, max: 30, step: 0.5 },
      { name: "decay", value: 2, min: 0, max: 8, step: 0.1 },
    ],
  },
  fbm: {
    label: "fBm Terrain",
    code: "fbm(x*scale, y*scale, oct)",
    params: [
      { name: "scale", value: 3, min: 0.5, max: 12, step: 0.1 },
      { name: "oct", value: 5, min: 1, max: 8, step: 1 },
    ],
  },
  guilloche: {
    label: "Guilloché",
    code: "0.5 + 0.5*cos(tau*lines*r + amp*sin(waves*theta))",
    params: [
      { name: "lines", value: 24, min: 4, max: 80, step: 1 },
      { name: "amp", value: 3, min: 0, max: 12, step: 0.1 },
      { name: "waves", value: 18, min: 1, max: 60, step: 1 },
    ],
  },
  hex: {
    label: "Hex Tiles",
    code: "smoothstep(-1.5, 3.0, cos(tau*scale*x) + cos(tau*scale*(0.5*x + 0.8660254*y)) + cos(tau*scale*(0.5*x - 0.8660254*y)))",
    params: [{ name: "scale", value: 5, min: 1, max: 20, step: 0.25 }],
  },
  hammered: {
    label: "Hammered",
    code: "voronoi(x * freq, y * freq)",
    params: [{ name: "freq", value: 8, min: 2, max: 32, step: 0.5 }],
  },
  linen: {
    label: "Linen",
    code: "0.5 + 0.25*cos(tau*freq*x) + 0.25*cos(tau*freq*y)",
    params: [{ name: "freq", value: 16, min: 2, max: 64, step: 1 }],
  },
  contours: {
    label: "Contours (z)",
    code: "0.5 + 0.5 * sin(freq * tau * z)",
    params: [{ name: "freq", value: 6, min: 1, max: 30, step: 0.5 }],
  },
};

export const DEFAULT_FUNC_CODE = FUNC_PRESETS.rings.code;
export const DEFAULT_FUNC_OVERLAY_CODE = "fbm(x * freq, y * freq, 4)";
export const DEFAULT_FUNC_OVERLAY_PARAMS = [{ name: "freq", value: 6.0, min: 1.0, max: 32.0, step: 0.5 }];

const shared = {
  ctx: null,
  bound: false,
  caps: null,
  capsPromise: null,
  rasterUploaded: new Set(),
  panels: {},
  overlayExpanded: false,
  selectedOverlayLayerId: { obverse: null, reverse: null },
  overlayThumbByKey: {},
  overlayInfoByKey: {},
  textThumbByKey: {},
  textInfoByKey: {},
  textRasterTimers: new Map(),
  textRasterSeq: new Map(),
  systemFontsLoaded: false,
  systemFonts: [],
  customFonts: [],
};

function $(id) {
  return typeof document !== "undefined" ? document.getElementById(id) : null;
}

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmt(v, digits = 3) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return String(Number(v.toFixed(digits)));
}

function activeSide() {
  return shared.ctx?.getSideSetup?.() || null;
}

function activeBackend() {
  return shared.ctx?.getBackend?.() || null;
}

function isWebBackend() {
  return activeBackend()?.mode === "web";
}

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

// --------------------------------------------------------------------------
// Model normalization
// --------------------------------------------------------------------------
export function normalizeFuncFields(s) {
  if (!s) return s;
  if (!FUNC_MODES.includes(s.func_mode)) s.func_mode = "simple";
  if (typeof s.func_code !== "string") s.func_code = DEFAULT_FUNC_CODE;
  const fallbackParams = s.func_code === DEFAULT_FUNC_CODE ? FUNC_PRESETS.rings.params.map((p) => ({ ...p })) : [];
  s.func_params = normalizeParamList(s.func_params, fallbackParams);
  if (!["auto", "unit", "signed", "fit", "custom"].includes(s.func_range_mode)) s.func_range_mode = "auto";
  if (!Number.isFinite(Number(s.func_range_min))) s.func_range_min = 0;
  if (!Number.isFinite(Number(s.func_range_max))) s.func_range_max = 1;
  s.func_range_min = Number(s.func_range_min);
  s.func_range_max = Number(s.func_range_max);
  const ss = Number(s.func_supersample);
  s.func_supersample = ss === 2 || ss === 4 ? ss : 1;
  return s;
}

function activeSideName() {
  return shared.ctx?.getActiveSide?.() === "reverse" ? "reverse" : "obverse";
}

function nextOverlayLayerId(existingLayers = []) {
  const used = new Set((existingLayers || []).map((l) => l?.id).filter(Boolean));
  let n = 1;
  while (used.has(`ov_${n}`)) n++;
  return `ov_${n}`;
}

export function createDefaultOverlayLayer(overrides = {}, existingLayers = []) {
  const idx = Array.isArray(existingLayers) ? existingLayers.length : 0;
  const id = overrides.id || nextOverlayLayerId(existingLayers);
  const name = overrides.name || `Overlay ${idx + 1}`;
  return normalizeOverlayLayer(
    {
      id,
      name,
      enabled: true,
      source_type: "function",
      image_filename: null,
      image_invert: false,
      mode: "simple",
      code: DEFAULT_FUNC_OVERLAY_CODE,
      params: DEFAULT_FUNC_OVERLAY_PARAMS.map((p) => ({ ...p })),
      blend: "add",
      depth_mm: 0.15,
      range_mode: "auto",
      range_min: 0.0,
      range_max: 1.0,
      clamp_mode: "clamp",
      mask_mode: "all",
      field_threshold: 0.08,
      field_feather: 0.05,
      scale_pct: 100.0,
      offset_x: 0.0,
      offset_y: 0.0,
      rotate_deg: 0.0,
      tile_input: false,
      tile_mirror: false,
      supersample: 1,
      text_content: "COINCAM",
      text_font: "Georgia",
      text_size_mm: 2.2,
      text_layout: "arc",
      text_arc_radius_mm: 18.5,
      text_arc_start_deg: 90.0,
      text_arc_flip: false,
      text_letter_spacing: 0.0,
      text_bold: true,
      text_italic: false,
      text_bevel_mm: 0.08,
      aniso_island_random_enabled: false,
      aniso_island_mode: "offset",
      aniso_island_threshold: 0.12,
      aniso_island_seed: 42,
      ...overrides,
    },
    idx
  );
}

export function normalizeOverlayLayer(raw, idx = 0) {
  const l = raw && typeof raw === "object" ? raw : {};
  l.id = typeof l.id === "string" && l.id.trim() ? l.id.trim() : `ov_${idx + 1}`;
  l.name = typeof l.name === "string" && l.name.trim() ? l.name : `Overlay ${idx + 1}`;
  l.enabled = Boolean(l.enabled ?? true);
  l.source_type = ["function", "image", "text"].includes(l.source_type) ? l.source_type : "function";
  l.image_filename =
    typeof l.image_filename === "string" && l.image_filename.trim() ? l.image_filename : null;
  l.image_invert = Boolean(l.image_invert ?? false);
  if (!FUNC_MODES.includes(l.mode)) l.mode = "simple";
  if (typeof l.code !== "string") l.code = DEFAULT_FUNC_OVERLAY_CODE;
  const fallbackParams =
    l.code === DEFAULT_FUNC_OVERLAY_CODE ? DEFAULT_FUNC_OVERLAY_PARAMS.map((p) => ({ ...p })) : [];
  l.params = normalizeParamList(l.params, fallbackParams);
  if (!["add", "max", "subtract", "multiply", "anisotropic"].includes(l.blend)) l.blend = "add";
  const depth = Number(l.depth_mm);
  l.depth_mm = Number.isFinite(depth) ? Math.min(20, Math.max(0, depth)) : 0.15;
  if (!["auto", "unit", "signed", "fit", "custom"].includes(l.range_mode)) l.range_mode = "auto";
  if (!Number.isFinite(Number(l.range_min))) l.range_min = 0;
  if (!Number.isFinite(Number(l.range_max))) l.range_max = 1;
  l.range_min = Number(l.range_min);
  l.range_max = Number(l.range_max);
  if (!["clamp", "autofit"].includes(l.clamp_mode)) l.clamp_mode = "clamp";
  const validMaskModes = ["all", "field_only", "model_only", "rim_only"];
  let maskMode = validMaskModes.includes(l.mask_mode) ? l.mask_mode : null;
  if (!maskMode) maskMode = l.field_only ? "field_only" : "all";
  l.mask_mode = maskMode;
  const thresh = Number(l.field_threshold);
  l.field_threshold = Number.isFinite(thresh) ? Math.min(1, Math.max(0, thresh)) : 0.08;
  const feather = Number(l.field_feather);
  l.field_feather = Number.isFinite(feather) ? Math.min(0.5, Math.max(0, feather)) : 0.05;
  const scale = Number(l.scale_pct);
  l.scale_pct = Number.isFinite(scale) ? Math.min(400, Math.max(5.01, scale)) : 100.0;
  const ox = Number(l.offset_x);
  l.offset_x = Number.isFinite(ox) ? Math.min(150, Math.max(-150, ox)) : 0.0;
  const oy = Number(l.offset_y);
  l.offset_y = Number.isFinite(oy) ? Math.min(150, Math.max(-150, oy)) : 0.0;
  const rot = Number(l.rotate_deg);
  l.rotate_deg = Number.isFinite(rot) ? Math.min(360, Math.max(-360, rot)) : 0.0;
  l.tile_input = Boolean(l.tile_input ?? false);
  l.tile_mirror = Boolean(l.tile_mirror ?? false);
  const ss = Number(l.supersample);
  l.supersample = ss === 2 || ss === 4 ? ss : 1;
  l.text_content = typeof l.text_content === "string" ? l.text_content : "COINCAM";
  l.text_font = typeof l.text_font === "string" && l.text_font.trim() ? l.text_font.trim() : "Georgia";
  const tSize = Number(l.text_size_mm);
  l.text_size_mm = Number.isFinite(tSize) ? Math.min(40, Math.max(0.2, tSize)) : 2.2;
  l.text_layout = l.text_layout === "straight" ? "straight" : "arc";
  const tRad = Number(l.text_arc_radius_mm);
  l.text_arc_radius_mm = Number.isFinite(tRad) ? Math.min(100, Math.max(0.5, tRad)) : 18.5;
  const tStart = Number(l.text_arc_start_deg);
  l.text_arc_start_deg = Number.isFinite(tStart) ? Math.min(360, Math.max(-360, tStart)) : 90.0;
  l.text_arc_flip = Boolean(l.text_arc_flip ?? false);
  const tSpace = Number(l.text_letter_spacing);
  l.text_letter_spacing = Number.isFinite(tSpace) ? Math.min(10, Math.max(-2, tSpace)) : 0.0;
  l.text_bold = l.text_bold === undefined ? true : Boolean(l.text_bold);
  l.text_italic = Boolean(l.text_italic ?? false);
  const tBevel = Number(l.text_bevel_mm);
  l.text_bevel_mm = Number.isFinite(tBevel) ? Math.min(2, Math.max(0, tBevel)) : 0.08;
  l.aniso_island_random_enabled = Boolean(l.aniso_island_random_enabled ?? false);
  l.aniso_island_mode = l.aniso_island_mode === "flat" ? "flat" : "offset";
  const islThresh = Number(l.aniso_island_threshold);
  l.aniso_island_threshold = Number.isFinite(islThresh) ? Math.min(1, Math.max(0, islThresh)) : 0.12;
  const islSeed = Math.round(Number(l.aniso_island_seed));
  l.aniso_island_seed = Number.isFinite(islSeed) ? Math.min(999999, Math.max(0, islSeed)) : 42;
  return l;
}

export function getSelectedOverlayLayer(s = activeSide(), sideName = activeSideName()) {
  if (!s || !Array.isArray(s.func_overlays) || s.func_overlays.length === 0) {
    shared.selectedOverlayLayerId[sideName] = null;
    return null;
  }
  const curId = shared.selectedOverlayLayerId[sideName];
  let found = curId ? s.func_overlays.find((l) => l && l.id === curId) : null;
  if (!found) {
    found = s.func_overlays[0];
    shared.selectedOverlayLayerId[sideName] = found.id;
  }
  return found;
}

function syncLegacyOverlayEnabledFlag(s) {
  if (!s) return;
  const layers = Array.isArray(s.func_overlays) ? s.func_overlays : [];
  s.func_overlay_enabled = layers.some((l) => Boolean(l && l.enabled));
}

export function normalizeFuncOverlayFields(s) {
  if (!s) return s;
  s.func_overlay_enabled = Boolean(s.func_overlay_enabled ?? false);
  s.func_overlay_source_type = s.func_overlay_source_type === "image" ? "image" : "function";
  s.func_overlay_image_filename =
    typeof s.func_overlay_image_filename === "string" && s.func_overlay_image_filename.trim()
      ? s.func_overlay_image_filename
      : null;
  s.func_overlay_image_invert = Boolean(s.func_overlay_image_invert ?? false);
  if (!FUNC_MODES.includes(s.func_overlay_mode)) s.func_overlay_mode = "simple";
  if (typeof s.func_overlay_code !== "string") s.func_overlay_code = DEFAULT_FUNC_OVERLAY_CODE;
  const fallbackParams =
    s.func_overlay_code === DEFAULT_FUNC_OVERLAY_CODE
      ? DEFAULT_FUNC_OVERLAY_PARAMS.map((p) => ({ ...p }))
      : [];
  s.func_overlay_params = normalizeParamList(s.func_overlay_params, fallbackParams);
  if (!["add", "max", "subtract", "multiply", "anisotropic"].includes(s.func_overlay_blend)) s.func_overlay_blend = "add";
  const depth = Number(s.func_overlay_depth_mm);
  s.func_overlay_depth_mm = Number.isFinite(depth) ? Math.min(20, Math.max(0, depth)) : 0.15;
  if (!["auto", "unit", "signed", "fit", "custom"].includes(s.func_overlay_range_mode)) {
    s.func_overlay_range_mode = "auto";
  }
  if (!Number.isFinite(Number(s.func_overlay_range_min))) s.func_overlay_range_min = 0;
  if (!Number.isFinite(Number(s.func_overlay_range_max))) s.func_overlay_range_max = 1;
  s.func_overlay_range_min = Number(s.func_overlay_range_min);
  s.func_overlay_range_max = Number(s.func_overlay_range_max);
  if (!["clamp", "autofit"].includes(s.func_overlay_clamp_mode)) s.func_overlay_clamp_mode = "clamp";
  const validMaskModes = ["all", "field_only", "model_only", "rim_only"];
  let maskMode = validMaskModes.includes(s.func_overlay_mask_mode) ? s.func_overlay_mask_mode : null;
  if (!maskMode) {
    maskMode = s.func_overlay_field_only ? "field_only" : "all";
  } else if (maskMode === "all" && s.func_overlay_field_only === true) {
    maskMode = "field_only";
  }
  s.func_overlay_mask_mode = maskMode;
  s.func_overlay_field_only = maskMode === "field_only";
  const thresh = Number(s.func_overlay_field_threshold);
  s.func_overlay_field_threshold = Number.isFinite(thresh) ? Math.min(1, Math.max(0, thresh)) : 0.08;
  const feather = Number(s.func_overlay_field_feather);
  s.func_overlay_field_feather = Number.isFinite(feather) ? Math.min(0.5, Math.max(0, feather)) : 0.05;
  const scale = Number(s.func_overlay_scale_pct);
  s.func_overlay_scale_pct = Number.isFinite(scale) ? Math.min(400, Math.max(5.01, scale)) : 100.0;
  const ox = Number(s.func_overlay_offset_x);
  s.func_overlay_offset_x = Number.isFinite(ox) ? Math.min(150, Math.max(-150, ox)) : 0.0;
  const oy = Number(s.func_overlay_offset_y);
  s.func_overlay_offset_y = Number.isFinite(oy) ? Math.min(150, Math.max(-150, oy)) : 0.0;
  const rot = Number(s.func_overlay_rotate_deg);
  s.func_overlay_rotate_deg = Number.isFinite(rot) ? Math.min(360, Math.max(-360, rot)) : 0.0;
  s.func_overlay_tile_input = Boolean(s.func_overlay_tile_input ?? false);
  s.func_overlay_tile_mirror = Boolean(s.func_overlay_tile_mirror ?? false);
  const ss = Number(s.func_overlay_supersample);
  s.func_overlay_supersample = ss === 2 || ss === 4 ? ss : 1;

  // Multi-layer stack: normalize existing array or auto-migrate legacy func_overlay_enabled: true
  if (Array.isArray(s.func_overlays) && s.func_overlays.length > 0) {
    const seen = new Set();
    s.func_overlays = s.func_overlays.map((raw, idx) => {
      const layer = normalizeOverlayLayer(raw, idx);
      if (seen.has(layer.id)) {
        layer.id = nextOverlayLayerId([...seen].map((id) => ({ id })));
      }
      seen.add(layer.id);
      return layer;
    });
  } else if (s.func_overlay_enabled) {
    s.func_overlays = [
      normalizeOverlayLayer(
        {
          id: "ov_1",
          name: "Overlay 1",
          enabled: true,
          source_type: s.func_overlay_source_type,
          image_filename: s.func_overlay_image_filename,
          image_invert: s.func_overlay_image_invert,
          mode: s.func_overlay_mode,
          code: s.func_overlay_code,
          params: (s.func_overlay_params || []).map((p) => ({ ...p })),
          blend: s.func_overlay_blend,
          depth_mm: s.func_overlay_depth_mm,
          range_mode: s.func_overlay_range_mode,
          range_min: s.func_overlay_range_min,
          range_max: s.func_overlay_range_max,
          clamp_mode: s.func_overlay_clamp_mode,
          mask_mode: s.func_overlay_mask_mode,
          field_threshold: s.func_overlay_field_threshold,
          field_feather: s.func_overlay_field_feather,
          scale_pct: s.func_overlay_scale_pct,
          offset_x: s.func_overlay_offset_x,
          offset_y: s.func_overlay_offset_y,
          rotate_deg: s.func_overlay_rotate_deg,
          tile_input: s.func_overlay_tile_input,
          tile_mirror: s.func_overlay_tile_mirror,
          supersample: s.func_overlay_supersample,
          aniso_island_random_enabled: Boolean(s.aniso_island_random_enabled ?? false),
          aniso_island_mode: s.aniso_island_mode === "flat" ? "flat" : "offset",
          aniso_island_threshold: s.aniso_island_threshold ?? 0.12,
          aniso_island_seed: s.aniso_island_seed ?? 42,
        },
        0
      ),
    ];
  } else {
    s.func_overlays = [];
  }

  syncLegacyOverlayEnabledFlag(s);
  return s;
}

// --------------------------------------------------------------------------
// Shared capabilities / helpers
// --------------------------------------------------------------------------
async function loadCapabilities() {
  if (shared.caps) return shared.caps;
  if (shared.capsPromise) return shared.capsPromise;
  shared.capsPromise = (async () => {
    let caps = null;
    try {
      const b = activeBackend();
      if (b?.funcCapabilities) caps = await b.funcCapabilities();
    } catch (_) {
      caps = null;
    }
    const rawCoords = Array.isArray(caps?.coords_fields) && caps.coords_fields.length ? caps.coords_fields : COORDS_FIELDS;
    shared.caps = {
      gpu: Boolean(caps?.gpu),
      prelude_names: Array.isArray(caps?.prelude_names) && caps.prelude_names.length ? caps.prelude_names : FALLBACK_PRELUDE,
      prelude_by_mode: caps?.prelude_by_mode || caps?.prelude || null,
      coords_fields: [...new Set([...rawCoords, "z", "z_mm"])],
      raster_default: Number(caps?.raster_default) || 4096,
      raster_max: Number(caps?.raster_max) || 8192,
      available: Boolean(caps),
      clientGpu: typeof navigator !== "undefined" && Boolean(navigator.gpu),
    };
    shared.capsPromise = null;
    for (const panel of Object.values(shared.panels)) {
      panel.updateBackendStatus();
      panel.updateHints();
    }
    return shared.caps;
  })();
  return shared.capsPromise;
}

function normalizePreludeEntries(list) {
  const out = [];
  for (const it of list || []) {
    if (typeof it === "string") out.push({ name: it, kind: "func" });
    else if (it && typeof it.name === "string") out.push({ name: it.name, kind: it.kind || "func", sig: it.sig, doc: it.doc });
  }
  return out;
}

async function runCheck(mode, code, params) {
  const b = activeBackend();
  if (!b?.funcCheck) return { ok: true, errors: [], warnings: [] };
  try {
    return await b.funcCheck({ mode, code, params });
  } catch (err) {
    return { ok: true, errors: [], warnings: [`Check unavailable: ${err?.message || err}`] };
  }
}

function errorsToDiagnostics(doc, errors) {
  const diags = [];
  for (const e of errors || []) {
    if (!(Number(e.line) >= 1)) continue;
    const lineNo = Math.min(Math.max(1, Number(e.line) || 1), doc.lines);
    const line = doc.line(lineNo);
    const col = Math.max(1, Number(e.col) || 1);
    const from = Math.min(line.from + col - 1, line.to);
    let to = from;
    const rest = doc.sliceString(from, line.to);
    const m = rest.match(/^[\w.]+/);
    to = Math.min(line.to, from + (m ? m[0].length : 1));
    if (to <= from) to = Math.min(doc.length, from + 1);
    diags.push({ from, to: Math.max(to, from), severity: "error", message: e.message || e.msg || "Error" });
  }
  return diags;
}

function rangeText(kind, mn, mx) {
  if (kind === "unit") return "[0, 1]";
  if (kind === "signed") return "[-1, 1]";
  if (kind === "custom") return `custom [${fmt(mn)}, ${fmt(mx)}]`;
  return `fit [${fmt(mn)}, ${fmt(mx)}]`;
}

function innerCoinRadiusMm(project, s) {
  const b = project?.blank || {};
  const cutR = Math.max(0.5, 0.5 * Number(b.diameter || 40) - Number(b.rim_margin || 0));
  const inset = s?.add_coin_rim ? Number(s.rim_width || 0) : 0;
  return Math.max(1, cutR - inset);
}

// --------------------------------------------------------------------------
// Reusable FunctionEditorPanel controller (instantiated for "source" & "overlay")
// --------------------------------------------------------------------------
export class FunctionEditorPanel {
  constructor({ target, prefix, addParamBtnId, fields, fallbackPreset = "rings" }) {
    this.target = target; // "source" | "overlay"
    this.prefix = prefix; // "func" | "funcOverlay"
    this.fields = fields;
    this.fallbackPreset = fallbackPreset;
    this.ids = {
      panel: `${prefix}Panel`,
      modeToggle: `${prefix}ModeToggle`,
      preset: `${prefix}Preset`,
      thumb: `${prefix}Thumb`,
      editor: `${prefix}Editor`,
      codeFallback: `${prefix}CodeFallback`,
      signatureHint: `${prefix}SignatureHint`,
      powHint: `${prefix}PowHint`,
      errors: `${prefix}Errors`,
      convertRow: `${prefix}ConvertRow`,
      convertMsg: `${prefix}ConvertMsg`,
      paramsTable: `${prefix}ParamsTable`,
      paramsBody: `${prefix}ParamsBody`,
      addParamBtn: addParamBtnId,
      paramSliders: `${prefix}ParamSliders`,
      sliderValPrefix: `${prefix}SliderVal`,
      rangeBadge: `${prefix}RangeBadge`,
      nanWarn: `${prefix}NanWarn`,
      rangeMode: `${prefix}RangeMode`,
      supersample: `${prefix}Supersample`,
      customRangeRow: `${prefix}CustomRangeRow`,
      rangeMin: `${prefix}RangeMin`,
      rangeMax: `${prefix}RangeMax`,
      rasterRow: `${prefix}RasterRow`,
      rasterRes: `${prefix}RasterRes`,
      backendStatus: `${prefix}BackendStatus`,
    };

    this.bound = false;
    this.view = null;
    this.cm = null;
    this.langCompartment = null;
    this.suppressEditorEvent = false;
    this.editTimer = null;
    this.previewSeq = 0;
    this.lastPreview = null;
    this.lastErrors = [];
    this.lastCheckWarnings = [];
    this.rasterInFlight = null;
    this.lastSyncedSide = null;
  }

  getTargetObj(s = activeSide()) {
    if (!s) return null;
    if (this.target === "overlay") return getSelectedOverlayLayer(s);
    return s;
  }

  getMode(s = activeSide()) {
    return this.getTargetObj(s)?.[this.fields.mode] || "simple";
  }

  setMode(s, v) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.mode] = v;
  }

  getCode(s = activeSide()) {
    return String(this.getTargetObj(s)?.[this.fields.code] ?? "");
  }

  setCode(s, v) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.code] = v;
  }

  getParams(s = activeSide()) {
    const t = this.getTargetObj(s);
    return Array.isArray(t?.[this.fields.params]) ? t[this.fields.params] : [];
  }

  setParams(s, list) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.params] = list;
  }

  paramNames(s = activeSide()) {
    return this.getParams(s).map((p) => p.name).filter(Boolean);
  }

  getRangeMode(s = activeSide()) {
    return this.getTargetObj(s)?.[this.fields.range_mode] || "auto";
  }

  setRangeMode(s, v) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.range_mode] = v;
  }

  getRangeMin(s = activeSide()) {
    return Number(this.getTargetObj(s)?.[this.fields.range_min] ?? 0);
  }

  setRangeMin(s, v) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.range_min] = v;
  }

  getRangeMax(s = activeSide()) {
    return Number(this.getTargetObj(s)?.[this.fields.range_max] ?? 1);
  }

  setRangeMax(s, v) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.range_max] = v;
  }

  getSupersample(s = activeSide()) {
    return Number(this.getTargetObj(s)?.[this.fields.supersample] || 1);
  }

  setSupersample(s, v) {
    const t = this.getTargetObj(s);
    if (t) t[this.fields.supersample] = v;
  }

  isActiveForRelief(s = activeSide()) {
    if (!s) return false;
    if (this.target === "overlay") return Boolean(this.getTargetObj(s)?.enabled);
    return s.source_type === "function";
  }

  designRadiusMm(project, s) {
    const innerR = innerCoinRadiusMm(project, s);
    const pct = this.target === "overlay" ? Number(this.getTargetObj(s)?.scale_pct ?? 100) : Number(s?.scale_pct ?? 100);
    return innerR * Math.max(pct / 100, 1e-4);
  }

  aspectRatio(s) {
    if (this.target === "overlay") return 1;
    return Number(s?.aspect_ratio_x ?? 1) || 1;
  }

  // ---- Autocomplete & lint ----
  completionOptions(mode) {
    const caps = shared.caps || { prelude_names: FALLBACK_PRELUDE, coords_fields: COORDS_FIELDS };
    const opts = [];
    const seen = new Set();
    const push = (o) => {
      if (seen.has(o.label)) return;
      seen.add(o.label);
      opts.push(o);
    };
    const prelude = normalizePreludeEntries(caps.prelude_by_mode?.[mode] || caps.prelude_names);
    const coordSet = new Set(caps.coords_fields);
    for (const p of prelude) {
      if (p.kind === "var" || coordSet.has(p.name)) continue;
      push({
        label: p.name,
        type: p.kind === "const" ? "constant" : "function",
        detail: p.sig || (p.kind === "const" ? "const" : "built-in"),
        info: p.doc || undefined,
      });
    }
    for (const n of mode === "simple" ? SIMPLE_CONSTANTS : ["PI", "TAU", "E"]) push({ label: n, type: "constant" });
    if (mode === "simple") {
      for (const f of caps.coords_fields) push({ label: f, type: "variable", detail: "coord" });
      for (const p of this.paramNames()) push({ label: p, type: "variable", detail: "param" });
    } else {
      for (const f of caps.coords_fields) push({ label: `c.${f}`, type: "property", detail: "Coords" });
      for (const p of this.paramNames()) push({ label: `P.${p}`, type: "property", detail: "param" });
      if (mode === "wgsl") {
        for (const k of ["fn", "let", "var", "return", "select", "f32", "i32", "vec2<f32>", "vec3<f32>", "Coords"]) {
          push({ label: k, type: "keyword" });
        }
      } else {
        for (const k of ["float", "int", "vec2", "vec3", "return", "Coords", "const"]) push({ label: k, type: "keyword" });
      }
    }
    return opts;
  }

  completionSource(context) {
    const word = context.matchBefore(/[A-Za-z_][\w.<>]*/);
    if (!word && !context.explicit) return null;
    const mode = this.getMode();
    return {
      from: word ? word.from : context.pos,
      options: this.completionOptions(mode),
      validFor: /^[\w.<>]*$/,
    };
  }

  renderErrors(res) {
    const box = $(this.ids.errors);
    if (!box) return;
    const errors = res?.errors || [];
    const warnings = res?.warnings || [];
    this.lastErrors = errors;
    if (!errors.length && !warnings.length) {
      box.innerHTML = "";
      return;
    }
    box.innerHTML =
      errors.map((e) => `<div class="func-err">✖ ${e.line ? `L${e.line}:${e.col || 1} ` : ""}${esc(e.message || e.msg)}</div>`).join("") +
      warnings.map((w) => `<div class="func-warn">⚠ ${esc(w)}</div>`).join("");
  }

  async lintSource(view) {
    const s = activeSide();
    if (!s) return [];
    const code = view.state.doc.toString();
    const res = await runCheck(this.getMode(s), code, this.getParams(s));
    if (view.state.doc.toString() !== code) return [];
    this.lastCheckWarnings = res?.warnings || [];
    this.renderErrors(res);
    return errorsToDiagnostics(view.state.doc, res?.errors || []);
  }

  // ---- CodeMirror 6 Editor ----
  languageFor(mode) {
    const CM = this.cm;
    if (!CM) return [];
    if (mode === "glsl") return CM.cpp();
    if (mode === "wgsl") return CM.rust();
    return CM.javascript();
  }

  createEditor() {
    if (this.view || typeof window === "undefined") return;
    const host = $(this.ids.editor);
    const CM = window.CM;
    const fallback = $(this.ids.codeFallback);
    if (!host) return;
    if (!CM || !CM.EditorView) {
      host.style.display = "none";
      if (fallback) {
        fallback.style.display = "block";
        if (!fallback.dataset.boundFallback) {
          fallback.dataset.boundFallback = "1";
          fallback.addEventListener("input", () => this.onCodeEdited(fallback.value));
        }
      }
      return;
    }
    this.cm = CM;
    this.langCompartment = new CM.Compartment();
    const s = activeSide();
    const mode = this.getMode(s);
    this.view = new CM.EditorView({
      parent: host,
      state: CM.EditorState.create({
        doc: this.getCode(s),
        extensions: [
          CM.basicSetup,
          CM.EditorView.lineWrapping,
          CM.keymap.of([CM.indentWithTab]),
          CM.oneDark,
          this.langCompartment.of(this.languageFor(mode)),
          CM.autocompletion({ override: [(ctx) => this.completionSource(ctx)], activateOnTyping: true }),
          CM.lintGutter(),
          CM.linter((view) => this.lintSource(view), { delay: 450 }),
          CM.EditorView.updateListener.of((upd) => {
            if (upd.docChanged && !this.suppressEditorEvent) {
              this.onCodeEdited(upd.state.doc.toString());
            }
          }),
          CM.EditorView.theme({
            "&": { fontSize: "12px", maxHeight: "320px" },
            ".cm-scroller": { fontFamily: "var(--font-mono)", minHeight: "90px" },
          }),
        ],
      }),
    });
  }

  setEditorCode(code, mode) {
    const fallback = $(this.ids.codeFallback);
    if (fallback && fallback.style.display !== "none" && fallback.value !== code) fallback.value = code;
    if (!this.view) return;
    const cur = this.view.state.doc.toString();
    const effects = [];
    if (mode && this.langCompartment) effects.push(this.langCompartment.reconfigure(this.languageFor(mode)));
    this.suppressEditorEvent = true;
    try {
      this.view.dispatch({
        changes: cur !== code ? { from: 0, to: cur.length, insert: code } : undefined,
        effects,
      });
    } finally {
      this.suppressEditorEvent = false;
    }
    if (this.cm?.forceLinting) this.cm.forceLinting(this.view);
  }

  onCodeEdited(code) {
    const s = activeSide();
    if (!s) return;
    this.setCode(s, code);
    this.updateHints();
    this.scheduleCommit();
  }

  // ---- Hints & Convert buttons ----
  updateHints() {
    const s = activeSide();
    if (!s) return;
    const mode = this.getMode(s);
    const sig = $(this.ids.signatureHint);
    if (sig) {
      const pnames = this.paramNames(s);
      const zExtraSimple = this.target === "overlay" ? " z z_mm" : "";
      const zExtraShader = this.target === "overlay" ? " c.z c.z_mm" : "";
      if (mode === "simple") {
        sig.innerHTML = `Expression in <code>x y r theta x_mm y_mm r_mm R_mm tile_ix tile_iy${zExtraSimple}</code>${pnames.length ? ` + params <code>${esc(pnames.join(" "))}</code>` : ""} · <code>^</code>/<code>**</code> power · <code>%</code> floor-mod · <code>c ? a : b</code>`;
      } else if (mode === "wgsl") {
        sig.innerHTML = `Define <code>fn height(c: Coords) -&gt; f32</code> (helpers allowed above) · fields <code>c.x c.y c.r c.theta c.x_mm${zExtraShader} …</code>${pnames.length ? ` · params <code>${esc(pnames.map((p) => "P." + p).join(" "))}</code>` : ""}`;
      } else {
        sig.innerHTML = `Define <code>float height(Coords c)</code> (helpers allowed above) · fields <code>c.x c.y c.r c.theta c.x_mm${zExtraShader} …</code>${pnames.length ? ` · params <code>${esc(pnames.map((p) => "P." + p).join(" "))}</code>` : ""}`;
      }
    }
    const pow = $(this.ids.powHint);
    if (pow) pow.style.display = mode === "simple" && /\^/.test(this.getCode(s)) ? "block" : "none";
    this.renderConvertButtons();
  }

  renderConvertButtons() {
    const row = $(this.ids.convertRow);
    const s = activeSide();
    if (!row || !s) return;
    const mode = this.getMode(s);
    const targets = FUNC_MODES.filter((m) => m !== mode);
    row.innerHTML =
      `<span class="func-convert-label">Convert from ${MODE_LABELS[mode]}:</span>` +
      targets
        .map(
          (t) =>
            `<button type="button" class="btn btn-ghost btn-xs" data-func-convert="${t}" title="Convert the current ${MODE_LABELS[mode]} code to ${MODE_LABELS[t]}${
              mode === "simple" ? " (AST-based, ^ → pow())" : t === "simple" ? " (only if the body is a single return <expr>;)" : " (via naga — comments/formatting are lost)"
            }">${MODE_LABELS[mode]} → ${MODE_LABELS[t]}</button>`
        )
        .join("");
  }

  async convertTo(targetMode, { silent = false } = {}) {
    const s = activeSide();
    if (!s || targetMode === this.getMode(s)) return { ok: true };
    const msg = $(this.ids.convertMsg);
    const b = activeBackend();
    if (!b?.funcConvert) {
      if (msg) msg.textContent = "Conversion is unavailable on this backend.";
      return { ok: false, error: "Conversion unavailable" };
    }
    const from = this.getMode(s);
    let res;
    try {
      res = await b.funcConvert({ from_mode: from, to_mode: targetMode, code: this.getCode(s), params: this.getParams(s) });
    } catch (err) {
      res = { ok: false, error: err?.message || String(err) };
    }
    if (!res?.ok) {
      if (msg && !silent) {
        msg.innerHTML = `<span class="func-err">✖ ${MODE_LABELS[from]} → ${MODE_LABELS[targetMode]}: ${esc(res?.error || "conversion failed")}</span>`;
      }
      return res || { ok: false };
    }
    this.setMode(s, targetMode);
    this.setCode(s, String(res.code || ""));
    const warns = res.warnings || [];
    if (msg) {
      msg.innerHTML =
        `<span class="func-ok">✔ Converted ${MODE_LABELS[from]} → ${MODE_LABELS[targetMode]}</span>` +
        warns.map((w) => `<div class="func-warn">⚠ ${esc(w)}</div>`).join("");
    }
    this.syncModeToggle();
    this.setEditorCode(this.getCode(s), targetMode);
    this.updateHints();
    this.updateBackendStatus();
    this.scheduleCommit({ immediate: true });
    return res;
  }

  async onModeToggle(targetMode) {
    const s = activeSide();
    if (!s || targetMode === this.getMode(s)) return;
    const res = await this.convertTo(targetMode, { silent: true });
    if (res?.ok) return;
    const reason = res?.error || "conversion failed";
    const presetLabel = FUNC_PRESETS[this.fallbackPreset]?.label || "Rings";
    const keep =
      typeof confirm === "function"
        ? confirm(
            `Can't convert ${MODE_LABELS[this.getMode(s)]} → ${MODE_LABELS[targetMode]}:\n${reason}\n\nSwitch to ${MODE_LABELS[targetMode]} and load the ${presetLabel} preset instead?`
          )
        : false;
    if (!keep) {
      const msg = $(this.ids.convertMsg);
      if (msg) msg.innerHTML = `<span class="func-err">✖ ${esc(reason)}</span>`;
      return;
    }
    this.setMode(s, "simple");
    await this.applyPreset(this.fallbackPreset, { targetMode });
  }

  async applyPreset(key, { targetMode = null } = {}) {
    const preset = FUNC_PRESETS[key];
    const s = activeSide();
    if (!preset || !s) return;
    const wanted = targetMode || this.getMode(s) || "simple";
    this.setParams(s, preset.params.map((p) => ({ ...p })));
    this.setCode(s, preset.code);
    this.setMode(s, "simple");
    if (this.getRangeMode(s) === "custom") this.setRangeMode(s, "auto");
    if (wanted !== "simple") {
      const res = await this.convertTo(wanted, { silent: true });
      if (!res?.ok) {
        const msg = $(this.ids.convertMsg);
        if (msg) msg.innerHTML = `<span class="func-warn">⚠ Preset loaded as Simple (conversion to ${MODE_LABELS[wanted]} failed: ${esc(res?.error || "unavailable")})</span>`;
      } else {
        const msg = $(this.ids.convertMsg);
        if (msg) msg.innerHTML = `<span class="func-ok">✔ Loaded preset “${esc(preset.label)}” (${MODE_LABELS[wanted]})</span>`;
      }
    }
    this.syncFromProject(s, { force: true });
    this.scheduleCommit({ immediate: true });
  }

  syncModeToggle() {
    const s = activeSide();
    const mode = this.getMode(s);
    document.querySelectorAll?.(`#${this.ids.modeToggle} [data-func-mode]`).forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.funcMode === mode);
    });
  }

  // ---- Parameters table & sliders ----
  renderParams() {
    const s = activeSide();
    const body = $(this.ids.paramsBody);
    const sliders = $(this.ids.paramSliders);
    if (!s || !body || !sliders) return;
    const params = this.getParams(s);
    body.innerHTML = params
      .map(
        (p, i) => `<tr data-idx="${i}">
          <td><input type="text" class="func-p-name" data-k="name" value="${esc(p.name)}" spellcheck="false" /></td>
          <td><input type="number" data-k="value" value="${p.value}" step="any" /></td>
          <td><input type="number" data-k="min" value="${p.min}" step="any" /></td>
          <td><input type="number" data-k="max" value="${p.max}" step="any" /></td>
          <td><input type="number" data-k="step" value="${p.step}" step="any" min="0" /></td>
          <td><button type="button" class="btn btn-ghost btn-xs" data-del="${i}" title="Remove parameter">✕</button></td>
        </tr>`
      )
      .join("");
    sliders.innerHTML = params
      .map(
        (p, i) => `<div class="slider-field func-slider" data-idx="${i}">
          <div class="row-between"><span><code>${esc(p.name)}</code></span><span class="func-slider-val" id="${this.ids.sliderValPrefix}${i}">${fmt(p.value, 4)}</span></div>
          <input type="range" data-slider="${i}" min="${Math.min(p.min, p.value)}" max="${Math.max(p.max, p.value)}" step="${p.step}" value="${p.value}" />
        </div>`
      )
      .join("");
  }

  validParamName(name, idx) {
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) return "must be an identifier (letters, digits, _)";
    if (RESERVED_NAMES.has(name)) return "is a reserved / built-in name";
    if (this.getParams().some((p, i) => i !== idx && p.name === name)) return "is already used";
    return null;
  }

  onParamTableChange(ev) {
    const input = ev.target;
    const tr = input.closest?.("tr[data-idx]");
    const s = activeSide();
    if (!tr || !s) return;
    const idx = Number(tr.dataset.idx);
    const params = this.getParams(s);
    const p = params[idx];
    const k = input.dataset.k;
    if (!p || !k) return;
    if (k === "name") {
      const name = input.value.trim();
      const why = this.validParamName(name, idx);
      if (why) {
        input.classList.add("invalid");
        input.title = `“${name}” ${why}`;
        return;
      }
      input.classList.remove("invalid");
      input.title = "";
      p.name = name;
    } else {
      const v = Number(input.value);
      if (!Number.isFinite(v)) return;
      if (k === "step" && v <= 0) return;
      p[k] = v;
      if (k === "min" && p.max < v) p.max = v;
      if (k === "max" && p.min > v) p.min = v;
    }
    this.renderParams();
    this.updateHints();
    if (k === "name" && this.view && this.cm?.forceLinting) this.cm.forceLinting(this.view);
    this.scheduleCommit();
  }

  onSliderInput(ev) {
    const el = ev.target;
    if (!el?.dataset || el.dataset.slider === undefined) return;
    const s = activeSide();
    const idx = Number(el.dataset.slider);
    const p = this.getParams(s)[idx];
    if (!p) return;
    p.value = Number(el.value);
    const lbl = $(`${this.ids.sliderValPrefix}${idx}`);
    if (lbl) lbl.textContent = fmt(p.value, 4);
    const row = document.querySelector?.(`#${this.ids.paramsBody} tr[data-idx="${idx}"] input[data-k="value"]`);
    if (row) row.value = p.value;
    this.scheduleCommit();
  }

  addParam() {
    const s = activeSide();
    if (!s) return;
    let n = 1;
    let name = "a";
    const used = new Set(this.paramNames(s));
    const letters = "abkmnqsuvw";
    for (const ch of letters) {
      if (!used.has(ch) && !RESERVED_NAMES.has(ch)) {
        name = ch;
        break;
      }
      name = null;
    }
    while (!name || used.has(name)) name = `p${n++}`;
    this.getParams(s).push({ name, value: 1, min: 0, max: 10, step: 0.1 });
    this.renderParams();
    this.updateHints();
    this.scheduleCommit();
  }

  // ---- Range / supersample controls ----
  syncRangeControls({ force = false } = {}) {
    const s = activeSide();
    if (!s) return;
    const setVal = (id, v) => {
      const el = $(id);
      if (!el) return;
      if (!force && typeof document !== "undefined" && document.activeElement === el) return;
      el.value = v;
    };
    setVal(this.ids.rangeMode, this.getRangeMode(s));
    setVal(this.ids.supersample, String(this.getSupersample(s)));
    setVal(this.ids.rangeMin, this.getRangeMin(s));
    setVal(this.ids.rangeMax, this.getRangeMax(s));
    const row = $(this.ids.customRangeRow);
    if (row) row.style.display = this.getRangeMode(s) === "custom" ? "" : "none";
  }

  onRangeControlsChange() {
    const s = activeSide();
    if (!s) return;
    this.setRangeMode(s, $(this.ids.rangeMode)?.value || "auto");
    this.setSupersample(s, Number($(this.ids.supersample)?.value) || 1);
    const mn = Number($(this.ids.rangeMin)?.value);
    const mx = Number($(this.ids.rangeMax)?.value);
    if (Number.isFinite(mn)) this.setRangeMin(s, mn);
    if (Number.isFinite(mx)) this.setRangeMax(s, mx);
    if (this.getRangeMode(s) === "custom" && this.getRangeMax(s) <= this.getRangeMin(s)) {
      this.setRangeMax(s, this.getRangeMin(s) + 1e-3);
    }
    this.syncRangeControls({ force: false });
    this.scheduleCommit({ immediate: true });
  }

  renderPreviewResult(res) {
    const badge = $(this.ids.rangeBadge);
    const nan = $(this.ids.nanWarn);
    const thumb = $(this.ids.thumb);
    const s = activeSide();
    if (!res) return;
    if (badge) {
      if (res.ok === false && res.errors?.length) {
        badge.textContent = "Detected: — (fix errors)";
        badge.classList.add("func-badge-error");
      } else if (res.needs_client_raster && !Number.isFinite(res.actual_min)) {
        badge.textContent = "Detected: … (rendering in browser GPU)";
        badge.classList.remove("func-badge-error");
      } else {
        badge.classList.remove("func-badge-error");
        const det = rangeText(res.detected_range, res.range_min, res.range_max);
        const rm = s ? this.getRangeMode(s) : "auto";
        const prefix = rm !== "auto" ? `Using: ${rangeText(rm === "custom" ? "custom" : rm, res.range_min, res.range_max)} · ` : "";
        badge.textContent = `${prefix}Detected: ${det} (actual ${fmt(res.actual_min)}–${fmt(res.actual_max)})`;
      }
    }
    if (nan) {
      const n = Number(res.nan_count) || 0;
      nan.style.display = n > 0 ? "block" : "none";
      nan.textContent = n > 0 ? `⚠ ${n.toLocaleString()} NaN/Inf samples (r ≤ 1) mapped to the range minimum` : "";
    }
    if (thumb) {
      if (res.thumbnail_png_b64) {
        const b64 = String(res.thumbnail_png_b64);
        thumb.src = b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;
        thumb.style.visibility = "visible";
      } else if (res.thumbnail_data_url) {
        thumb.src = res.thumbnail_data_url;
        thumb.style.visibility = "visible";
      } else if (res.thumbnail_rgba && res.width && res.height && typeof document !== "undefined") {
        const cv = document.createElement("canvas");
        cv.width = res.width;
        cv.height = res.height;
        const g = cv.getContext("2d");
        const px = res.thumbnail_rgba instanceof Uint8ClampedArray ? res.thumbnail_rgba : new Uint8ClampedArray(res.thumbnail_rgba);
        g.putImageData(new ImageData(px, res.width, res.height), 0, 0);
        thumb.src = cv.toDataURL("image/png");
        thumb.style.visibility = "visible";
      }
    }
    if (res.errors?.length) this.renderErrors(res);
    else if (Array.isArray(res.warnings)) {
      const extra = res.warnings.filter((w) => !/nan/i.test(String(w)));
      this.renderErrors({ errors: [], warnings: [...new Set([...(this.lastCheckWarnings || []), ...extra])] });
    }
    const backendLabels = {
      rust: "evaluated by Rust",
      python: "evaluated by Python fallback",
      raster: "sampled from uploaded browser raster",
      missing_raster: "waiting for browser raster",
      gpu: "evaluated on server GPU",
      cpu: "evaluated on CPU",
    };
    if (res.backend) this.updateBackendStatus(backendLabels[res.backend] || String(res.backend));
  }

  updateBackendStatus(extra = "") {
    const el = $(this.ids.backendStatus);
    const rasterRow = $(this.ids.rasterRow);
    const s = activeSide();
    if (!el) return;
    const caps = shared.caps;
    const mode = this.getMode(s);
    const web = isWebBackend();
    let txt;
    if (web) {
      txt = mode === "simple" ? "Engine: Rust evaluator (WASM, in browser)" : caps?.clientGpu ? "Engine: WebGPU (in browser)" : "⚠ WGSL/GLSL needs WebGPU — not available in this browser";
    } else if (!caps) {
      txt = "Engine: server";
    } else if (mode === "simple") {
      txt = "Engine: server Rust CPU evaluator";
    } else if (caps.gpu) {
      txt = "Engine: server GPU compute shader";
    } else {
      txt = caps.clientGpu
        ? "Server has no GPU → rendering in this browser via WebGPU and uploading the raster"
        : "⚠ Server has no GPU and this browser lacks WebGPU — WGSL/GLSL can't be evaluated (use Simple mode)";
    }
    el.textContent = extra ? `${txt} · ${extra}` : txt;
    if (rasterRow) rasterRow.style.display = !web && caps && !caps.gpu && mode !== "simple" ? "" : "none";
  }

  // ---- Commit / preview orchestration ----
  scheduleCommit({ immediate = false } = {}) {
    if (this.editTimer) clearTimeout(this.editTimer);
    this.editTimer = setTimeout(() => {
      this.editTimer = null;
      this.commit();
    }, immediate ? 30 : PREVIEW_DEBOUNCE_MS);
  }

  commit() {
    const s = activeSide();
    if (!s) return;
    if (this.target === "source" && s.source_type !== "function") return;
    if (this.target === "overlay" && !this.getTargetObj(s)) return;
    try {
      if (this.target === "overlay") {
        const layer = this.getTargetObj(s);
        shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(layer?.enabled) });
      } else {
        shared.ctx?.onFuncChange?.();
      }
    } catch (_) {
      // ignore host refresh errors
    }
    this.requestPreview();
  }

  rasterRes() {
    const v = Number($(this.ids.rasterRes)?.value) || shared.caps?.raster_default || 4096;
    return Math.min(Math.max(256, v), shared.caps?.raster_max || 8192);
  }

  async requestPreview() {
    const s = activeSide();
    const b = activeBackend();
    if (!s || !b?.funcPreview) return null;
    if (this.target === "source" && s.source_type !== "function") return null;
    const layer = this.target === "overlay" ? this.getTargetObj(s) : null;
    if (this.target === "overlay" && (!layer || (layer.source_type || "function") === "image")) return null;
    const seq = ++this.previewSeq;
    const project = shared.ctx.getProject();
    const sideName = shared.ctx.getActiveSide();
    let res;
    try {
      const req = { project, side: sideName, size: 160, target: this.target };
      if (layer?.id) req.layer_id = layer.id;
      res = await b.funcPreview(req);
    } catch (err) {
      res = { ok: false, errors: [{ line: 0, col: 0, message: err?.message || String(err) }] };
    }
    if (seq !== this.previewSeq) return null;
    this.lastPreview = res;
    this.renderPreviewResult(res);
    if (res?.needs_client_raster && res.raster_key && !shared.rasterUploaded.has(res.raster_key)) {
      await this.renderAndUploadRaster(s, res.raster_key, seq);
    }
    return res;
  }

  async renderAndUploadRaster(s, key, seq) {
    const b = activeBackend();
    if (!b?.funcRenderRaster || !b?.funcUploadRaster) {
      this.updateBackendStatus("browser raster fallback unavailable");
      return;
    }
    if (this.rasterInFlight === key) return;
    this.rasterInFlight = key;
    const size = this.rasterRes();
    const project = shared.ctx.getProject();
    const Rd = this.designRadiusMm(project, s);
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    this.updateBackendStatus(`rendering ${size}² raster in browser…`);
    try {
      const out = await b.funcRenderRaster({
        mode: this.getMode(s),
        code: this.getCode(s),
        params: this.getParams(s),
        size,
        R_mm: Rd,
        aspect: this.aspectRatio(s),
        supersample: this.getSupersample(s),
      });
      if (seq !== this.previewSeq && this.lastPreview?.raster_key !== key) return;
      this.updateBackendStatus(`uploading ${size}² raster…`);
      await b.funcUploadRaster({ key, width: out.width, height: out.height, data: out.data });
      shared.rasterUploaded.add(key);
      const dt = ((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0) / 1000;
      this.updateBackendStatus(`browser raster ${size}² uploaded (${dt.toFixed(1)} s)`);
      try {
        if (this.target === "overlay") {
          const layer = this.getTargetObj(s);
          shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(layer?.enabled) });
        } else {
          shared.ctx?.onFuncChange?.();
        }
      } catch (_) {
        // ignore
      }
      this.requestPreview();
    } catch (err) {
      this.updateBackendStatus(`browser raster failed: ${err?.message || err}`);
      shared.ctx?.showToast?.(`⚠ Browser GPU raster failed: ${err?.message || err}`, "error");
    } finally {
      if (this.rasterInFlight === key) this.rasterInFlight = null;
    }
  }

  syncFromProject(s, { force = false, visible = true } = {}) {
    if (!s || !visible) return;
    if (this.target === "overlay" && !this.getTargetObj(s)) return;
    this.createEditor();
    const sideName = shared.ctx?.getActiveSide?.() || null;
    const syncKey = this.target === "overlay" ? `${sideName}:${this.getTargetObj(s)?.id || ""}` : sideName;
    const sideChanged = syncKey !== this.lastSyncedSide;
    this.lastSyncedSide = syncKey;
    const editorHasFocus = this.view && this.view.hasFocus;
    if (force || sideChanged || !editorHasFocus) {
      this.setEditorCode(this.getCode(s), this.getMode(s));
    }
    this.syncModeToggle();
    const tableFocused =
      typeof document !== "undefined" &&
      document.activeElement &&
      document.activeElement.closest?.(`#${this.ids.panel} table, #${this.ids.paramSliders}`);
    if (force || sideChanged || !tableFocused) this.renderParams();
    this.syncRangeControls({ force });
    this.updateHints();
    this.updateBackendStatus();
    if (sideChanged || force) {
      const msg = $(this.ids.convertMsg);
      if (msg) msg.innerHTML = "";
      this.requestPreview();
    }
  }

  bindEvents() {
    if (this.bound || typeof document === "undefined") return;
    this.bound = true;
    document.querySelectorAll(`#${this.ids.modeToggle} [data-func-mode]`).forEach((btn) => {
      btn.addEventListener("click", () => this.onModeToggle(btn.dataset.funcMode));
    });
    $(this.ids.preset)?.addEventListener("change", async (e) => {
      const key = e.target.value;
      e.target.value = "";
      if (key) await this.applyPreset(key);
    });
    $(this.ids.convertRow)?.addEventListener("click", (e) => {
      const btn = e.target.closest?.("[data-func-convert]");
      if (btn) this.convertTo(btn.dataset.funcConvert);
    });
    const body = $(this.ids.paramsBody);
    body?.addEventListener("change", (ev) => this.onParamTableChange(ev));
    body?.addEventListener("click", (e) => {
      const del = e.target.closest?.("[data-del]");
      const s = activeSide();
      if (!del || !s) return;
      this.getParams(s).splice(Number(del.dataset.del), 1);
      this.renderParams();
      this.updateHints();
      if (this.view && this.cm?.forceLinting) this.cm.forceLinting(this.view);
      this.scheduleCommit();
    });
    $(this.ids.paramSliders)?.addEventListener("input", (ev) => this.onSliderInput(ev));
    $(this.ids.addParamBtn)?.addEventListener("click", () => this.addParam());
    for (const id of [this.ids.rangeMode, this.ids.supersample, this.ids.rangeMin, this.ids.rangeMax]) {
      $(id)?.addEventListener("change", () => this.onRangeControlsChange());
    }
    $(this.ids.rasterRes)?.addEventListener("change", () => {
      shared.rasterUploaded.clear();
      this.scheduleCommit({ immediate: true });
    });
  }
}

function getSourcePanel() {
  if (!shared.panels.source) {
    shared.panels.source = new FunctionEditorPanel({
      target: "source",
      prefix: "func",
      addParamBtnId: "btnFuncAddParam",
      fallbackPreset: "rings",
      fields: {
        mode: "func_mode",
        code: "func_code",
        params: "func_params",
        range_mode: "func_range_mode",
        range_min: "func_range_min",
        range_max: "func_range_max",
        supersample: "func_supersample",
      },
    });
  }
  return shared.panels.source;
}

function getOverlayPanel() {
  if (!shared.panels.overlay) {
    shared.panels.overlay = new FunctionEditorPanel({
      target: "overlay",
      prefix: "funcOverlay",
      addParamBtnId: "btnFuncOverlayAddParam",
      fallbackPreset: "hammered",
      fields: {
        mode: "mode",
        code: "code",
        params: "params",
        range_mode: "range_mode",
        range_min: "range_min",
        range_max: "range_max",
        supersample: "supersample",
      },
    });
  }
  return shared.panels.overlay;
}

// --------------------------------------------------------------------------
// Multi-Layer Overlay Stack UI (header + layer stack list + shared selected-layer editor)
// --------------------------------------------------------------------------
function overlayCacheKey(sideName, layerId) {
  return layerId ? `${sideName}:${layerId}` : sideName;
}

function updateOverlayBadge(s) {
  const badge = $("funcOverlayBadge");
  if (!badge || !s) return;
  const layers = Array.isArray(s.func_overlays) ? s.func_overlays : [];
  const activeCount = layers.filter((l) => Boolean(l && l.enabled)).length;
  if (activeCount === 0) {
    badge.textContent = "Off";
    badge.classList.remove("active");
    return;
  }
  badge.textContent = `${activeCount} active`;
  badge.classList.add("active");
}

function renderOverlayLayerList(s) {
  const listEl = $("funcOverlayLayerList");
  const emptyEl = $("funcOverlayEmptyState");
  const editorEl = $("funcOverlayLayerEditor");
  if (!s) return;
  const layers = Array.isArray(s.func_overlays) ? s.func_overlays : [];
  const selected = getSelectedOverlayLayer(s);

  if (emptyEl) emptyEl.style.display = layers.length === 0 ? "block" : "none";
  if (editorEl) editorEl.style.display = layers.length > 0 && selected ? "block" : "none";
  if (!listEl) return;

  if (layers.length === 0) {
    listEl.innerHTML = "";
    return;
  }

  listEl.innerHTML = layers
    .map((layer, idx) => {
      const isSelected = selected && layer.id === selected.id;
      const maskShort = OVERLAY_MASK_SHORT[layer.mask_mode] || "All";
      const blendShort = OVERLAY_BLEND_SHORT[layer.blend] || "Add";
      const srcShort = layer.source_type === "image" ? "Img" : layer.source_type === "text" ? "Txt" : "Fn";
      const srcTitle =
        layer.source_type === "image" ? "Texture Image" : layer.source_type === "text" ? "Text" : "Function";
      const rowCls = [
        "func-overlay-layer-row",
        isSelected ? "selected" : "",
        layer.enabled ? "" : "disabled",
      ]
        .filter(Boolean)
        .join(" ");
      return `<div class="${rowCls}" data-layer-id="${esc(layer.id)}">
        <input type="checkbox" class="ov-layer-enable" data-layer-enable="${esc(layer.id)}" ${layer.enabled ? "checked" : ""} title="Enable or disable this overlay layer" />
        <input type="text" class="ov-layer-name" data-layer-name="${esc(layer.id)}" value="${esc(layer.name)}" title="Click to select or rename layer" />
        <span class="ov-layer-pills">
          <span class="ov-pill ov-pill-mask-${esc(layer.mask_mode)}" title="Mask: ${esc(maskShort)}">${esc(maskShort)}</span>
          <span class="ov-pill ov-pill-blend" title="Blend: ${esc(OVERLAY_BLEND_LABELS[layer.blend] || blendShort)}">${esc(blendShort)}</span>
          <span class="ov-pill ov-pill-src-${esc(layer.source_type)}" title="Source: ${esc(srcTitle)}">${esc(srcShort)}</span>
        </span>
        <span class="ov-layer-actions">
          <button type="button" class="ov-act-btn" data-layer-up="${esc(layer.id)}" ${idx === 0 ? "disabled" : ""} title="Move layer up">↑</button>
          <button type="button" class="ov-act-btn" data-layer-down="${esc(layer.id)}" ${idx === layers.length - 1 ? "disabled" : ""} title="Move layer down">↓</button>
          <button type="button" class="ov-act-btn" data-layer-dup="${esc(layer.id)}" title="Duplicate layer">⧉</button>
          <button type="button" class="ov-act-btn ov-act-del" data-layer-del="${esc(layer.id)}" title="Delete layer">✕</button>
        </span>
      </div>`;
    })
    .join("");
}

// --------------------------------------------------------------------------
// Text Overlay Rasterizer (1024x1024 offscreen canvas, 1:1 coin mm mapping)
// --------------------------------------------------------------------------
function computeCoinRadii(s = activeSide()) {
  const proj = shared.ctx?.getProject?.();
  const blank = proj?.blank || {};
  const rOuter = Math.max(0.5, 0.5 * Number(blank.diameter || 40) - Number(blank.rim_margin || 0));
  const rimWidth = s?.add_coin_rim ? Math.max(0, Number(s.rim_width || 0)) : 0;
  const rInner = Math.max(1.0, rOuter - rimWidth);
  return {
    rOuter,
    rInner,
    rCut: rOuter,
    rimCenter: Number(((rInner + rOuter) / 2).toFixed(2)),
    fieldRadius: Number((0.78 * rInner).toFixed(2)),
  };
}

function populateSystemFontsDatalist() {
  const dl = $("systemFontsList");
  if (!dl) return;
  const seen = new Set();
  const ordered = [];
  const add = (name) => {
    const clean = String(name || "").trim();
    if (!clean) return;
    const key = clean.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    ordered.push(clean);
  };
  for (const f of shared.customFonts) add(f);
  for (const f of CURATED_COIN_FONTS) add(f);
  for (const f of shared.systemFonts) add(f);
  dl.innerHTML = ordered.map((f) => `<option value="${esc(f)}"></option>`).join("");
}

async function loadSystemFontsOnce() {
  if (shared.systemFontsLoaded) return;
  shared.systemFontsLoaded = true;
  populateSystemFontsDatalist();
  try {
    const b = activeBackend();
    if (typeof b?.getSystemFonts === "function") {
      const res = await b.getSystemFonts();
      if (Array.isArray(res?.fonts) && res.fonts.length > 0) {
        shared.systemFonts = res.fonts;
        populateSystemFontsDatalist();
      }
    }
  } catch (_) {
    // Non-fatal; curated presets + custom font upload remain available
  }
}

async function handleCustomFontFile(file) {
  if (!file) return;
  if (typeof FontFace !== "function" || typeof document === "undefined" || !document.fonts) {
    shared.ctx?.showToast?.("Browser FontFace API is unavailable.", "error");
    return;
  }
  try {
    const buf = await file.arrayBuffer();
    const rawBase = String(file.name || "CustomFont").replace(/\.[^.]+$/, "").trim();
    const family = rawBase.replace(/["'\\]/g, "") || "CustomFont";
    const face = new FontFace(family, buf);
    const loaded = await face.load();
    document.fonts.add(loaded);
    if (!shared.customFonts.includes(family)) {
      shared.customFonts.unshift(family);
    }
    populateSystemFontsDatalist();
    const fontInput = $("funcOverlayTextFont");
    if (fontInput) fontInput.value = family;
    const s = activeSide();
    const layer = getSelectedOverlayLayer(s);
    if (s && layer) {
      layer.text_font = family;
      scheduleOverlayTextRasterSync(s, layer, { immediate: true });
    }
    shared.ctx?.showToast?.(`Loaded custom font: ${family}`, "success");
  } catch (err) {
    shared.ctx?.showToast?.(`Failed to load font: ${err?.message || err}`, "error");
  }
}

function drawTextLayerGlyphs(ctx, layer, W, H, pxPerMm) {
  const textRaw = String(layer.text_content ?? "");
  if (!textRaw.trim()) return;
  const cx = W * 0.5;
  const cy = H * 0.5;
  const fontSizePx = Math.max(4, Number(layer.text_size_mm || 2.2) * pxPerMm);
  const weight = layer.text_bold ? "bold " : "";
  const style = layer.text_italic ? "italic " : "";
  const family = String(layer.text_font || "Georgia").replace(/"/g, "");
  ctx.font = `${style}${weight}${fontSizePx.toFixed(2)}px "${family}", Georgia, serif`;
  ctx.fillStyle = "#ffffff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  const letterSpacingPx = Number(layer.text_letter_spacing || 0) * pxPerMm;

  if (layer.text_layout === "straight") {
    const lines = textRaw.split(/\r?\n/);
    const lineHeight = fontSizePx * 1.22;
    const startY = cy - ((lines.length - 1) * lineHeight) * 0.5;
    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      const y = startY + li * lineHeight;
      if (Math.abs(letterSpacingPx) < 0.05) {
        ctx.fillText(line, cx, y);
      } else {
        const chars = Array.from(line);
        const advances = chars.map((ch, idx) => {
          if (idx === 0) return ctx.measureText(ch).width;
          const pairW = ctx.measureText(chars[idx - 1] + ch).width;
          const prevW = ctx.measureText(chars[idx - 1]).width;
          return Math.max(0.5, pairW - prevW);
        });
        const totalW =
          advances.reduce((acc, v) => acc + v, 0) + Math.max(0, chars.length - 1) * letterSpacingPx;
        let curX = cx - totalW * 0.5;
        for (let i = 0; i < chars.length; i++) {
          const w = advances[i];
          ctx.fillText(chars[i], curX + w * 0.5, y);
          curX += w + letterSpacingPx;
        }
      }
    }
    return;
  }

  // Curved Arc layout (single line; collapse newlines to spaces)
  const line = textRaw.replace(/\r?\n/g, " ");
  const chars = Array.from(line);
  if (chars.length === 0) return;

  const radiusPx = Math.max(8, Number(layer.text_arc_radius_mm || 18.5) * pxPerMm);
  const advances = chars.map((ch, idx) => {
    if (idx === 0) return ctx.measureText(ch).width;
    const pairW = ctx.measureText(chars[idx - 1] + ch).width;
    const prevW = ctx.measureText(chars[idx - 1]).width;
    return Math.max(0.5, pairW - prevW);
  });
  const totalLen =
    advances.reduce((acc, v) => acc + v, 0) + Math.max(0, chars.length - 1) * letterSpacingPx;
  const totalAngle = totalLen / radiusPx;

  // Coin angle: 90° = top (+Y), 270° = bottom (-Y), 0° = right (+X).
  // Canvas angle (Y down): canvasRad = -coinDeg * PI / 180.
  const startDeg = Number.isFinite(Number(layer.text_arc_start_deg)) ? Number(layer.text_arc_start_deg) : 90.0;
  const centerCanvasRad = (-startDeg * Math.PI) / 180.0;
  const flip = Boolean(layer.text_arc_flip);
  const dir = flip ? -1 : 1; // top arc goes clockwise (+); bottom upright arc goes CCW (-)
  let curAngle = centerCanvasRad - dir * (totalAngle * 0.5);

  for (let i = 0; i < chars.length; i++) {
    const w = advances[i];
    const halfStep = (w * 0.5) / radiusPx;
    const charAngle = curAngle + dir * halfStep;
    const x = cx + radiusPx * Math.cos(charAngle);
    const y = cy + radiusPx * Math.sin(charAngle);
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(flip ? charAngle - Math.PI * 0.5 : charAngle + Math.PI * 0.5);
    ctx.fillText(chars[i], 0, 0);
    ctx.restore();
    curAngle += dir * ((w + letterSpacingPx) / radiusPx);
  }
}

async function renderOverlayTextCanvas(layer, s = activeSide()) {
  if (typeof document === "undefined") return null;
  const W = TEXT_RASTER_SIZE;
  const H = TEXT_RASTER_SIZE;
  const { rCut } = computeCoinRadii(s);
  const diamMm = Math.max(1.0, 2.0 * rCut);
  const pxPerMm = W / diamMm;

  const glyphCanvas = document.createElement("canvas");
  glyphCanvas.width = W;
  glyphCanvas.height = H;
  const gctx = glyphCanvas.getContext("2d");
  if (!gctx) return null;
  gctx.clearRect(0, 0, W, H);
  drawTextLayerGlyphs(gctx, layer, W, H, pxPerMm);

  const outCanvas = document.createElement("canvas");
  outCanvas.width = W;
  outCanvas.height = H;
  const ctx = outCanvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, W, H);

  const bevelMm = Math.max(0, Number(layer.text_bevel_mm) || 0);
  const bevelPx = Math.min(24, bevelMm * pxPerMm);
  if (bevelPx > 0.35) {
    // Smooth multi-ring bevel ramp: wide soft wall + mid transition + crisp plateau
    ctx.save();
    ctx.filter = `blur(${bevelPx.toFixed(2)}px)`;
    ctx.globalAlpha = 0.50;
    ctx.drawImage(glyphCanvas, 0, 0);
    ctx.filter = `blur(${(bevelPx * 0.45).toFixed(2)}px)`;
    ctx.globalAlpha = 0.75;
    ctx.drawImage(glyphCanvas, 0, 0);
    ctx.filter = "none";
    ctx.globalAlpha = 1.0;
    ctx.drawImage(glyphCanvas, 0, 0);
    ctx.restore();
  } else {
    ctx.drawImage(glyphCanvas, 0, 0);
  }

  const imgData = ctx.getImageData(0, 0, W, H).data;
  const float32 = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    float32[i] = imgData[i * 4] / 255.0;
  }

  const pngBlob = await new Promise((resolve) => {
    outCanvas.toBlob((blob) => resolve(blob), "image/png");
  });

  // Compact 160x160 thumbnail for sidebar preview
  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = 160;
  thumbCanvas.height = 160;
  const tctx = thumbCanvas.getContext("2d");
  let thumbUrl = null;
  if (tctx) {
    tctx.drawImage(outCanvas, 0, 0, 160, 160);
    // Subtle circular coin rim guide on thumbnail only (not in exported raster!)
    const { rInner, rOuter } = computeCoinRadii(s);
    const scaleT = 80 / Math.max(0.5, rOuter);
    tctx.strokeStyle = "rgba(255, 200, 80, 0.35)";
    tctx.lineWidth = 1;
    tctx.beginPath();
    tctx.arc(80, 80, Math.max(2, rInner * scaleT), 0, Math.PI * 2);
    tctx.stroke();
    thumbUrl = thumbCanvas.toDataURL("image/png");
  }

  return {
    width: W,
    height: H,
    diamMm,
    float32,
    pngBlob,
    thumbUrl,
  };
}

function updateOverlayTextUI(s) {
  if (!s) return;
  const layer = getSelectedOverlayLayer(s);
  if (!layer || layer.source_type !== "text") return;
  const sideName = activeSideName();
  const cacheKey = overlayCacheKey(sideName, layer.id);
  const thumb = $("funcOverlayTextThumb");
  if (thumb) {
    const src = shared.textThumbByKey[cacheKey] || null;
    if (src) {
      thumb.src = src;
      thumb.style.visibility = "visible";
    } else {
      thumb.removeAttribute("src");
      thumb.style.visibility = "hidden";
    }
  }
  const infoEl = $("funcOverlayTextInfo");
  if (infoEl) {
    const { rOuter } = computeCoinRadii(s);
    infoEl.textContent =
      shared.textInfoByKey[cacheKey] ||
      `${TEXT_RASTER_SIZE}×${TEXT_RASTER_SIZE} px · Ø${(2 * rOuter).toFixed(1)} mm (1:1)`;
  }
}

function scheduleOverlayTextRasterSync(s, layer, { immediate = false } = {}) {
  if (!s || !layer || layer.source_type !== "text") return;
  const sideName = activeSideName();
  const layerId = layer.id;
  const cacheKey = overlayCacheKey(sideName, layerId);

  const prevTimer = shared.textRasterTimers.get(cacheKey);
  if (prevTimer) {
    clearTimeout(prevTimer);
    shared.textRasterTimers.delete(cacheKey);
  }

  const run = async () => {
    shared.textRasterTimers.delete(cacheKey);
    const seq = (shared.textRasterSeq.get(cacheKey) || 0) + 1;
    shared.textRasterSeq.set(cacheKey, seq);

    try {
      const rendered = await renderOverlayTextCanvas(layer, s);
      if (!rendered) return;
      if (shared.textRasterSeq.get(cacheKey) !== seq) return;

      if (rendered.thumbUrl) {
        shared.textThumbByKey[cacheKey] = rendered.thumbUrl;
      }
      shared.textInfoByKey[cacheKey] = `${rendered.width}×${rendered.height} px · Ø${rendered.diamMm.toFixed(1)} mm (1:1)`;
      if (activeSideName() === sideName && getSelectedOverlayLayer(activeSide())?.id === layerId) {
        updateOverlayTextUI(s);
      }

      const b = activeBackend();
      if (typeof b?.uploadOverlayTextRaster === "function" && rendered.pngBlob) {
        const res = await b.uploadOverlayTextRaster(
          sideName,
          layerId,
          rendered.pngBlob,
          rendered.float32,
          rendered.width,
          rendered.height
        );
        if (shared.textRasterSeq.get(cacheKey) !== seq) return;
        layer.image_filename = res?.filename || `${sideName}_${layerId}_text.png`;
        try {
          shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(layer.enabled) });
        } catch (_) {
          // ignore host refresh errors
        }
      }
    } catch (err) {
      shared.ctx?.showToast?.(`Text overlay raster sync failed: ${err?.message || err}`, "error");
    }
  };

  if (immediate) {
    run();
  } else {
    shared.textRasterTimers.set(cacheKey, setTimeout(run, 180));
  }
}

function updateOverlayImageUI(s) {
  if (!s) return;
  const layer = getSelectedOverlayLayer(s);
  const sideName = activeSideName();
  const layerId = layer?.id || null;
  const cacheKey = overlayCacheKey(sideName, layerId);
  const filename = layer?.image_filename || null;

  const fnEl = $("funcOverlayImageFilename");
  if (fnEl) {
    fnEl.textContent = filename || "No texture image loaded";
    fnEl.classList.toggle("empty", !filename);
    fnEl.title = filename || "";
  }
  const clearBtn = $("btnClearOverlayImage");
  if (clearBtn) clearBtn.style.display = filename ? "" : "none";

  const infoEl = $("funcOverlayImageInfo");
  if (infoEl) {
    const cachedInfo = filename ? shared.overlayInfoByKey[cacheKey] || shared.overlayInfoByKey[sideName] : "";
    infoEl.textContent = cachedInfo || "PNG, JPG, WebP, BMP, or TIFF (grayscale height)";
  }

  const thumb = $("funcOverlayImageThumb");
  if (thumb) {
    const src = filename ? shared.overlayThumbByKey[cacheKey] || shared.overlayThumbByKey[sideName] : null;
    if (src) {
      thumb.src = src;
      thumb.style.visibility = "visible";
    } else {
      thumb.removeAttribute("src");
      thumb.style.visibility = "hidden";
      if (filename && typeof activeBackend()?.getOverlayImageThumbnail === "function") {
        activeBackend()
          .getOverlayImageThumbnail(sideName, layerId)
          .then((meta) => {
            if (!meta?.thumbnail_data_url) return;
            shared.overlayThumbByKey[cacheKey] = meta.thumbnail_data_url;
            if (meta.width && meta.height) {
              shared.overlayInfoByKey[cacheKey] = `${meta.width} × ${meta.height} px`;
            }
            if (activeSideName() === sideName && getSelectedOverlayLayer(activeSide())?.id === layerId) {
              const curThumb = $("funcOverlayImageThumb");
              if (curThumb && getSelectedOverlayLayer(activeSide())?.image_filename) {
                curThumb.src = meta.thumbnail_data_url;
                curThumb.style.visibility = "visible";
              }
              const curInfo = $("funcOverlayImageInfo");
              if (curInfo && shared.overlayInfoByKey[cacheKey]) {
                curInfo.textContent = shared.overlayInfoByKey[cacheKey];
              }
            }
          })
          .catch(() => {});
      }
    }
  }
}

function syncOverlaySourcePanels(layer) {
  const srcType = layer?.source_type || "function";
  const isImage = srcType === "image";
  const isText = srcType === "text";
  const isFunc = !isImage && !isText;
  const btnFunc = $("btnOverlaySrcFunc");
  const btnImg = $("btnOverlaySrcImage");
  const btnText = $("btnOverlaySrcText");
  if (btnFunc) btnFunc.classList.toggle("active", isFunc);
  if (btnImg) btnImg.classList.toggle("active", isImage);
  if (btnText) btnText.classList.toggle("active", isText);
  const funcPanel = $("funcOverlayPanel");
  const imgPanel = $("funcOverlayImagePanel");
  const textPanel = $("funcOverlayTextPanel");
  if (funcPanel) funcPanel.style.display = isFunc ? "block" : "none";
  if (imgPanel) imgPanel.style.display = isImage ? "block" : "none";
  if (textPanel) textPanel.style.display = isText ? "block" : "none";
  if (isText) {
    loadSystemFontsOnce();
  }
}

function setOverlayExpanded(expanded) {
  shared.overlayExpanded = Boolean(expanded);
  const body = $("funcOverlayBody");
  const btn = $("btnToggleFuncOverlay");
  const chev = $("funcOverlayChevron");
  if (body) body.style.display = shared.overlayExpanded ? "block" : "none";
  if (btn) btn.setAttribute("aria-expanded", shared.overlayExpanded ? "true" : "false");
  if (chev) chev.textContent = shared.overlayExpanded ? "▾" : "▸";
  if (shared.overlayExpanded) {
    const s = activeSide();
    if (s) {
      normalizeFuncOverlayFields(s);
      renderOverlayLayerList(s);
      const layer = getSelectedOverlayLayer(s);
      if (layer) {
        syncOverlaySourcePanels(layer);
        updateOverlayImageUI(s);
        updateOverlayTextUI(s);
        if (layer.source_type === "function") {
          getOverlayPanel().syncFromProject(s, { force: true, visible: true });
        }
      }
    }
  }
}

function syncSelectedLayerEditorFromProject(s, { force = false } = {}) {
  const layer = getSelectedOverlayLayer(s);
  if (!layer) return;
  const setVal = (id, v) => {
    const el = $(id);
    if (!el) return;
    if (el.type === "checkbox") {
      el.checked = Boolean(v);
      return;
    }
    if (!force && typeof document !== "undefined" && document.activeElement === el) return;
    el.value = v;
  };
  setVal("funcOverlayBlend", layer.blend);
  setVal("funcOverlayDepthMm", layer.depth_mm);
  setVal("funcOverlayClampMode", layer.clamp_mode);
  setVal("funcOverlayMaskMode", layer.mask_mode);
  setVal("funcOverlayFieldThreshold", layer.field_threshold);
  setVal("funcOverlayFieldFeather", layer.field_feather);
  setVal("funcOverlayScalePct", layer.scale_pct);
  setVal("funcOverlayOffsetX", layer.offset_x ?? 0);
  setVal("funcOverlayOffsetY", layer.offset_y ?? 0);
  setVal("funcOverlayRotateDeg", layer.rotate_deg ?? 0);
  setVal("funcOverlayTileInput", layer.tile_input);
  setVal("funcOverlayTileMirror", layer.tile_mirror);
  setVal("funcOverlayImageInvert", layer.image_invert);
  setVal("funcOverlayAnisoIslandRandomEnabled", Boolean(layer.aniso_island_random_enabled));
  setVal("funcOverlayAnisoIslandMode", layer.aniso_island_mode === "flat" ? "flat" : "offset");
  setVal("funcOverlayAnisoIslandThreshold", layer.aniso_island_threshold ?? 0.12);
  setVal("funcOverlayAnisoIslandSeed", layer.aniso_island_seed ?? 42);

  // Text Overlay fields
  setVal("funcOverlayTextContent", layer.text_content ?? "");
  setVal("funcOverlayTextLayout", layer.text_layout || "arc");
  setVal("funcOverlayTextFont", layer.text_font || "Georgia");
  setVal("funcOverlayTextBold", layer.text_bold !== false);
  setVal("funcOverlayTextItalic", Boolean(layer.text_italic));
  setVal("funcOverlayTextSizeMm", layer.text_size_mm ?? 2.2);
  setVal("funcOverlayTextLetterSpacing", layer.text_letter_spacing ?? 0.0);
  setVal("funcOverlayTextBevelMm", layer.text_bevel_mm ?? 0.08);
  setVal("funcOverlayTextArcRadiusMm", layer.text_arc_radius_mm ?? 18.5);
  setVal("funcOverlayTextArcStartDeg", layer.text_arc_start_deg ?? 90.0);
  setVal("funcOverlayTextArcFlip", Boolean(layer.text_arc_flip));

  const fieldRow = $("funcOverlayFieldRow");
  if (fieldRow) {
    fieldRow.style.display = layer.mask_mode === "field_only" || layer.mask_mode === "model_only" ? "" : "none";
  }
  updateOverlayAnisoDepthUI(layer);
  const mirrorRow = $("funcOverlayTileMirrorRow");
  if (mirrorRow) mirrorRow.style.display = layer.tile_input ? "" : "none";
  const textArcRow = $("funcOverlayTextArcRow");
  if (textArcRow) textArcRow.style.display = layer.text_layout === "straight" ? "none" : "block";

  syncOverlaySourcePanels(layer);
  updateOverlayImageUI(s);
  updateOverlayTextUI(s);
  if (shared.overlayExpanded && layer.source_type === "function") {
    getOverlayPanel().syncFromProject(s, { force, visible: true });
  }
  if (layer.source_type === "text") {
    const cacheKey = overlayCacheKey(activeSideName(), layer.id);
    if (!shared.textThumbByKey[cacheKey]) {
      renderOverlayTextCanvas(layer, s)
        .then((rendered) => {
          if (!rendered) return;
          if (rendered.thumbUrl) shared.textThumbByKey[cacheKey] = rendered.thumbUrl;
          shared.textInfoByKey[cacheKey] = `${rendered.width}×${rendered.height} px · Ø${rendered.diamMm.toFixed(1)} mm (1:1)`;
          if (getSelectedOverlayLayer(activeSide())?.id === layer.id) {
            updateOverlayTextUI(s);
          }
        })
        .catch(() => {});
    }
  }
}

function syncOverlayControlsFromProject(s, { force = false } = {}) {
  if (!s) return;
  normalizeFuncOverlayFields(s);
  renderOverlayLayerList(s);
  updateOverlayBadge(s);
  if (s.func_overlays.length > 0 && s.func_overlay_enabled && !shared.overlayExpanded) {
    // Auto-expand when loading a side that has active overlays
    setOverlayExpanded(true);
    syncSelectedLayerEditorFromProject(s, { force: true });
    return;
  }
  syncSelectedLayerEditorFromProject(s, { force });
}

export function readFuncOverlayFromDOM(s) {
  if (!s) return s;
  readOverlayControlsIntoSide(s);
  return s;
}

function updateOverlayAnisoDepthUI(layer) {
  const isAniso = Boolean(layer && layer.blend === "anisotropic");
  const depthInput = $("funcOverlayDepthMm");
  const depthField = $("funcOverlayDepthField");
  const noteEl = $("funcOverlayAnisoDepthNote");
  const islandWrap = $("funcOverlayAnisoIslandWrap");
  const islandBox = $("funcOverlayAnisoIslandBox");
  if (depthInput) {
    depthInput.disabled = isAniso;
    depthInput.style.opacity = isAniso ? "0.45" : "";
  }
  if (depthField) {
    depthField.classList.toggle("dimmed", isAniso);
  }
  if (noteEl) {
    noteEl.style.display = isAniso ? "block" : "none";
  }
  if (islandWrap) {
    islandWrap.style.display = isAniso ? "block" : "none";
  }
  if (islandBox) {
    islandBox.style.display = isAniso && Boolean(layer?.aniso_island_random_enabled) ? "block" : "none";
  }
}

function readOverlayControlsIntoSide(s) {
  if (!s) return;
  normalizeFuncOverlayFields(s);
  const layer = getSelectedOverlayLayer(s);
  if (!layer) {
    syncLegacyOverlayEnabledFlag(s);
    return;
  }
  const blendEl = $("funcOverlayBlend");
  if (blendEl && ["add", "max", "subtract", "multiply", "anisotropic"].includes(blendEl.value)) {
    layer.blend = blendEl.value;
  }
  const depthEl = $("funcOverlayDepthMm");
  if (depthEl) {
    const v = Number(depthEl.value);
    if (Number.isFinite(v)) layer.depth_mm = Math.min(20, Math.max(0, v));
  }
  const clampEl = $("funcOverlayClampMode");
  if (clampEl && ["clamp", "autofit"].includes(clampEl.value)) {
    layer.clamp_mode = clampEl.value;
  }
  const maskModeEl = $("funcOverlayMaskMode");
  if (maskModeEl && ["all", "field_only", "model_only", "rim_only"].includes(maskModeEl.value)) {
    layer.mask_mode = maskModeEl.value;
  }
  const threshEl = $("funcOverlayFieldThreshold");
  if (threshEl) {
    const v = Number(threshEl.value);
    if (Number.isFinite(v)) layer.field_threshold = Math.min(1, Math.max(0, v));
  }
  const featherEl = $("funcOverlayFieldFeather");
  if (featherEl) {
    const v = Number(featherEl.value);
    if (Number.isFinite(v)) layer.field_feather = Math.min(0.5, Math.max(0, v));
  }
  const scaleEl = $("funcOverlayScalePct");
  if (scaleEl) {
    const v = Number(scaleEl.value);
    if (Number.isFinite(v)) layer.scale_pct = Math.min(400, Math.max(5.01, v));
  }
  const oxEl = $("funcOverlayOffsetX");
  if (oxEl) {
    const v = Number(oxEl.value);
    if (Number.isFinite(v)) layer.offset_x = Math.min(150, Math.max(-150, v));
  }
  const oyEl = $("funcOverlayOffsetY");
  if (oyEl) {
    const v = Number(oyEl.value);
    if (Number.isFinite(v)) layer.offset_y = Math.min(150, Math.max(-150, v));
  }
  const rotEl = $("funcOverlayRotateDeg");
  if (rotEl) {
    const v = Number(rotEl.value);
    if (Number.isFinite(v)) layer.rotate_deg = Math.min(360, Math.max(-360, v));
  }
  const tileEl = $("funcOverlayTileInput");
  if (tileEl) layer.tile_input = Boolean(tileEl.checked);
  const mirrorEl = $("funcOverlayTileMirror");
  if (mirrorEl) layer.tile_mirror = Boolean(mirrorEl.checked);
  const invertImgEl = $("funcOverlayImageInvert");
  if (invertImgEl) layer.image_invert = Boolean(invertImgEl.checked);

  // Text overlay controls
  const txtContentEl = $("funcOverlayTextContent");
  if (txtContentEl) layer.text_content = String(txtContentEl.value ?? "");
  const txtLayoutEl = $("funcOverlayTextLayout");
  if (txtLayoutEl) layer.text_layout = txtLayoutEl.value === "straight" ? "straight" : "arc";
  const txtFontEl = $("funcOverlayTextFont");
  if (txtFontEl && txtFontEl.value.trim()) layer.text_font = txtFontEl.value.trim();
  const txtBoldEl = $("funcOverlayTextBold");
  if (txtBoldEl) layer.text_bold = Boolean(txtBoldEl.checked);
  const txtItalicEl = $("funcOverlayTextItalic");
  if (txtItalicEl) layer.text_italic = Boolean(txtItalicEl.checked);
  const txtSizeEl = $("funcOverlayTextSizeMm");
  if (txtSizeEl) {
    const v = Number(txtSizeEl.value);
    if (Number.isFinite(v)) layer.text_size_mm = Math.min(40, Math.max(0.2, v));
  }
  const txtSpaceEl = $("funcOverlayTextLetterSpacing");
  if (txtSpaceEl) {
    const v = Number(txtSpaceEl.value);
    if (Number.isFinite(v)) layer.text_letter_spacing = Math.min(10, Math.max(-2, v));
  }
  const txtBevelEl = $("funcOverlayTextBevelMm");
  if (txtBevelEl) {
    const v = Number(txtBevelEl.value);
    if (Number.isFinite(v)) layer.text_bevel_mm = Math.min(2, Math.max(0, v));
  }
  const txtRadEl = $("funcOverlayTextArcRadiusMm");
  if (txtRadEl) {
    const v = Number(txtRadEl.value);
    if (Number.isFinite(v)) layer.text_arc_radius_mm = Math.min(100, Math.max(0.5, v));
  }
  const txtStartEl = $("funcOverlayTextArcStartDeg");
  if (txtStartEl) {
    const v = Number(txtStartEl.value);
    if (Number.isFinite(v)) layer.text_arc_start_deg = Math.min(360, Math.max(-360, v));
  }
  const txtFlipEl = $("funcOverlayTextArcFlip");
  if (txtFlipEl) layer.text_arc_flip = Boolean(txtFlipEl.checked);

  // Per-Island Random Orientation controls (blend == "anisotropic")
  const anisoIslEnEl = $("funcOverlayAnisoIslandRandomEnabled");
  if (anisoIslEnEl) layer.aniso_island_random_enabled = Boolean(anisoIslEnEl.checked);
  const anisoIslModeEl = $("funcOverlayAnisoIslandMode");
  if (anisoIslModeEl && ["offset", "flat"].includes(anisoIslModeEl.value)) {
    layer.aniso_island_mode = anisoIslModeEl.value;
  }
  const anisoIslThreshEl = $("funcOverlayAnisoIslandThreshold");
  if (anisoIslThreshEl) {
    const v = Number(anisoIslThreshEl.value);
    if (Number.isFinite(v)) layer.aniso_island_threshold = Math.min(1, Math.max(0, v));
  }
  const anisoIslSeedEl = $("funcOverlayAnisoIslandSeed");
  if (anisoIslSeedEl) {
    const v = Math.round(Number(anisoIslSeedEl.value));
    if (Number.isFinite(v)) layer.aniso_island_seed = Math.min(999999, Math.max(0, v));
  }

  syncLegacyOverlayEnabledFlag(s);
}

// ---- Layer Stack CRUD ----
function selectOverlayLayer(layerId) {
  const s = activeSide();
  if (!s || !Array.isArray(s.func_overlays)) return;
  const found = s.func_overlays.find((l) => l && l.id === layerId);
  if (!found) return;
  const sideName = activeSideName();
  if (shared.selectedOverlayLayerId[sideName] === layerId) return;
  shared.selectedOverlayLayerId[sideName] = layerId;
  renderOverlayLayerList(s);
  syncSelectedLayerEditorFromProject(s, { force: true });
}

export function addOverlayLayer() {
  const s = activeSide();
  if (!s) return null;
  normalizeFuncOverlayFields(s);
  let defaultMask = "all";
  if (s.func_overlays.length >= 1) {
    const firstMask = s.func_overlays[0]?.mask_mode;
    if (firstMask === "field_only") defaultMask = "model_only";
    else if (firstMask === "model_only") defaultMask = "field_only";
  }
  const layer = createDefaultOverlayLayer({ mask_mode: defaultMask }, s.func_overlays);
  s.func_overlays.push(layer);
  syncLegacyOverlayEnabledFlag(s);
  shared.selectedOverlayLayerId[activeSideName()] = layer.id;
  if (!shared.overlayExpanded) setOverlayExpanded(true);
  renderOverlayLayerList(s);
  updateOverlayBadge(s);
  syncSelectedLayerEditorFromProject(s, { force: true });
  try {
    shared.ctx?.onOverlayChange?.({ refreshRelief: true });
  } catch (_) {
    // ignore host refresh errors
  }
  return layer;
}

function moveOverlayLayer(layerId, delta) {
  const s = activeSide();
  if (!s || !Array.isArray(s.func_overlays)) return;
  const idx = s.func_overlays.findIndex((l) => l && l.id === layerId);
  const targetIdx = idx + delta;
  if (idx < 0 || targetIdx < 0 || targetIdx >= s.func_overlays.length) return;
  const [item] = s.func_overlays.splice(idx, 1);
  s.func_overlays.splice(targetIdx, 0, item);
  renderOverlayLayerList(s);
  try {
    shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(s.func_overlay_enabled) });
  } catch (_) {}
}

function duplicateOverlayLayer(layerId) {
  const s = activeSide();
  if (!s || !Array.isArray(s.func_overlays)) return;
  const idx = s.func_overlays.findIndex((l) => l && l.id === layerId);
  if (idx < 0) return;
  const orig = s.func_overlays[idx];
  const clone = normalizeOverlayLayer(
    {
      ...orig,
      id: nextOverlayLayerId(s.func_overlays),
      name: orig.name,
      params: (orig.params || []).map((p) => ({ ...p })),
      image_filename: null,
    },
    idx + 1
  );
  s.func_overlays.splice(idx + 1, 0, clone);
  syncLegacyOverlayEnabledFlag(s);
  shared.selectedOverlayLayerId[activeSideName()] = clone.id;
  renderOverlayLayerList(s);
  updateOverlayBadge(s);
  syncSelectedLayerEditorFromProject(s, { force: true });
  try {
    shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(clone.enabled) });
  } catch (_) {}
}

async function deleteOverlayLayer(layerId) {
  const s = activeSide();
  if (!s || !Array.isArray(s.func_overlays)) return;
  const idx = s.func_overlays.findIndex((l) => l && l.id === layerId);
  if (idx < 0) return;
  const removed = s.func_overlays[idx];
  const wasEnabled = Boolean(removed?.enabled);
  s.func_overlays.splice(idx, 1);
  syncLegacyOverlayEnabledFlag(s);

  const sideName = activeSideName();
  const cacheKey = overlayCacheKey(sideName, layerId);
  delete shared.overlayThumbByKey[cacheKey];
  delete shared.overlayInfoByKey[cacheKey];
  if (removed?.image_filename && typeof activeBackend()?.clearOverlayImage === "function") {
    activeBackend().clearOverlayImage(sideName, layerId).catch(() => {});
  }

  if (shared.selectedOverlayLayerId[sideName] === layerId) {
    const next = s.func_overlays[Math.min(idx, s.func_overlays.length - 1)] || null;
    shared.selectedOverlayLayerId[sideName] = next ? next.id : null;
  }
  renderOverlayLayerList(s);
  updateOverlayBadge(s);
  if (s.func_overlays.length > 0) {
    syncSelectedLayerEditorFromProject(s, { force: true });
  }
  try {
    shared.ctx?.onOverlayChange?.({ refreshRelief: wasEnabled });
  } catch (_) {}
}

function toggleOverlayLayerEnabled(layerId, enabled) {
  const s = activeSide();
  if (!s || !Array.isArray(s.func_overlays)) return;
  const layer = s.func_overlays.find((l) => l && l.id === layerId);
  if (!layer) return;
  layer.enabled = Boolean(enabled);
  syncLegacyOverlayEnabledFlag(s);
  renderOverlayLayerList(s);
  updateOverlayBadge(s);
  try {
    shared.ctx?.onOverlayChange?.({ refreshRelief: true });
  } catch (_) {}
}

function renameOverlayLayer(layerId, name) {
  const s = activeSide();
  if (!s || !Array.isArray(s.func_overlays)) return;
  const layer = s.func_overlays.find((l) => l && l.id === layerId);
  if (!layer) return;
  const trimmed = String(name || "").trim();
  if (trimmed) layer.name = trimmed;
  try {
    shared.ctx?.onOverlayChange?.({ refreshRelief: false });
  } catch (_) {}
}

async function handleOverlayImageUpload(file) {
  if (!file) return;
  const s = activeSide();
  const b = activeBackend();
  if (!s || !b?.uploadOverlayImage) {
    shared.ctx?.showToast?.("Overlay image upload is unavailable on this backend.", "error");
    return;
  }
  normalizeFuncOverlayFields(s);
  let layer = getSelectedOverlayLayer(s);
  if (!layer) {
    layer = addOverlayLayer();
  }
  if (!layer) return;
  const sideName = activeSideName();
  const layerId = layer.id;
  const cacheKey = overlayCacheKey(sideName, layerId);
  try {
    const res = await b.uploadOverlayImage(sideName, file, layerId);
    layer.source_type = "image";
    layer.image_filename = res?.filename || file.name;
    layer.enabled = true;
    syncLegacyOverlayEnabledFlag(s);

    if (res?.thumbnail_png_b64) {
      const b64 = String(res.thumbnail_png_b64);
      shared.overlayThumbByKey[cacheKey] = b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;
    } else if (res?.thumbnail_data_url) {
      shared.overlayThumbByKey[cacheKey] = res.thumbnail_data_url;
    }
    if (res?.width && res?.height) {
      shared.overlayInfoByKey[cacheKey] = `${res.width} × ${res.height} px`;
    }

    renderOverlayLayerList(s);
    syncOverlaySourcePanels(layer);
    updateOverlayImageUI(s);
    updateOverlayBadge(s);
    if (!shared.overlayExpanded) setOverlayExpanded(true);
    shared.ctx?.onOverlayChange?.({ refreshRelief: true });
    shared.ctx?.showToast?.(`Loaded overlay texture: ${layer.image_filename}`, "success");
  } catch (err) {
    shared.ctx?.showToast?.(`Overlay image upload failed: ${err?.message || err}`, "error");
  }
}

async function handleOverlayImageClear() {
  const s = activeSide();
  const b = activeBackend();
  if (!s) return;
  const layer = getSelectedOverlayLayer(s);
  if (!layer) return;
  const sideName = activeSideName();
  const layerId = layer.id;
  const cacheKey = overlayCacheKey(sideName, layerId);
  try {
    if (b?.clearOverlayImage) {
      await b.clearOverlayImage(sideName, layerId);
    }
    layer.image_filename = null;
    delete shared.overlayThumbByKey[cacheKey];
    delete shared.overlayInfoByKey[cacheKey];
    const fileInput = $("funcOverlayImageFile");
    if (fileInput) fileInput.value = "";
    renderOverlayLayerList(s);
    updateOverlayImageUI(s);
    updateOverlayBadge(s);
    shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(layer.enabled) });
    shared.ctx?.showToast?.("Cleared overlay texture image.", "info");
  } catch (err) {
    shared.ctx?.showToast?.(`Failed to clear overlay image: ${err?.message || err}`, "error");
  }
}

function bindOverlayControlEvents() {
  $("btnToggleFuncOverlay")?.addEventListener("click", () => {
    setOverlayExpanded(!shared.overlayExpanded);
  });

  $("btnAddOverlayLayer")?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    addOverlayLayer();
  });

  const listEl = $("funcOverlayLayerList");
  if (listEl) {
    listEl.addEventListener("click", (ev) => {
      const upBtn = ev.target.closest?.("[data-layer-up]");
      if (upBtn) {
        ev.stopPropagation();
        moveOverlayLayer(upBtn.dataset.layerUp, -1);
        return;
      }
      const downBtn = ev.target.closest?.("[data-layer-down]");
      if (downBtn) {
        ev.stopPropagation();
        moveOverlayLayer(downBtn.dataset.layerDown, 1);
        return;
      }
      const dupBtn = ev.target.closest?.("[data-layer-dup]");
      if (dupBtn) {
        ev.stopPropagation();
        duplicateOverlayLayer(dupBtn.dataset.layerDup);
        return;
      }
      const delBtn = ev.target.closest?.("[data-layer-del]");
      if (delBtn) {
        ev.stopPropagation();
        deleteOverlayLayer(delBtn.dataset.layerDel);
        return;
      }
      if (ev.target.closest?.("[data-layer-enable]")) return;
      const row = ev.target.closest?.("[data-layer-id]");
      if (row) selectOverlayLayer(row.dataset.layerId);
    });
    listEl.addEventListener("change", (ev) => {
      const chk = ev.target.closest?.("[data-layer-enable]");
      if (chk) {
        toggleOverlayLayerEnabled(chk.dataset.layerEnable, chk.checked);
        return;
      }
      const nameInput = ev.target.closest?.("[data-layer-name]");
      if (nameInput) {
        renameOverlayLayer(nameInput.dataset.layerName, nameInput.value);
      }
    });
    listEl.addEventListener("focusin", (ev) => {
      const nameInput = ev.target.closest?.("[data-layer-name]");
      if (nameInput) {
        selectOverlayLayer(nameInput.dataset.layerName);
      }
    });
  }

  const onOverlayControlChange = ({ affectsPreview = false, maskChanged = false, anisoOnly = false } = {}) => {
    const s = activeSide();
    if (!s) return;
    const prevLayer = getSelectedOverlayLayer(s);
    const prevMask = prevLayer?.mask_mode;
    readOverlayControlsIntoSide(s);
    const layer = getSelectedOverlayLayer(s);
    if (!layer) return;

    // Auto-default blend="subtract" (deboss into rim top) when switching a Text layer to rim_only (unless already anisotropic)
    if (
      maskChanged &&
      layer.source_type === "text" &&
      layer.mask_mode === "rim_only" &&
      prevMask !== "rim_only" &&
      layer.blend !== "anisotropic"
    ) {
      layer.blend = "subtract";
      const blendEl = $("funcOverlayBlend");
      if (blendEl) blendEl.value = "subtract";
    }

    updateOverlayAnisoDepthUI(layer);

    const fieldRow = $("funcOverlayFieldRow");
    if (fieldRow) {
      fieldRow.style.display = layer.mask_mode === "field_only" || layer.mask_mode === "model_only" ? "" : "none";
    }
    const mirrorRow = $("funcOverlayTileMirrorRow");
    if (mirrorRow) mirrorRow.style.display = layer.tile_input ? "" : "none";
    renderOverlayLayerList(s);
    updateOverlayBadge(s);
    try {
      shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(layer.enabled) && !anisoOnly, anisoOnly });
    } catch (_) {
      // ignore host refresh errors
    }
    if (affectsPreview && shared.overlayExpanded && layer.source_type === "function") {
      getOverlayPanel().requestPreview();
    }
  };

  const setOverlaySourceType = (srcType) => {
    const s = activeSide();
    const layer = getSelectedOverlayLayer(s);
    if (!s || !layer) return;
    const next = srcType === "image" ? "image" : srcType === "text" ? "text" : "function";
    if (layer.source_type === next) return;
    layer.source_type = next;
    if (next === "text") {
      if (!layer.text_content) layer.text_content = "COINCAM";
      const radii = computeCoinRadii(s);
      if (layer.mask_mode === "rim_only") {
        if (layer.blend !== "anisotropic") layer.blend = "subtract";
        layer.text_arc_radius_mm = radii.rimCenter;
      } else if (!Number.isFinite(Number(layer.text_arc_radius_mm)) || Number(layer.text_arc_radius_mm) <= 0) {
        layer.text_arc_radius_mm = radii.fieldRadius;
      }
    }
    renderOverlayLayerList(s);
    syncSelectedLayerEditorFromProject(s, { force: true });
    updateOverlayBadge(s);
    if (next === "function" && shared.overlayExpanded) {
      getOverlayPanel().syncFromProject(s, { force: true, visible: true });
    } else if (next === "text") {
      scheduleOverlayTextRasterSync(s, layer, { immediate: true });
    }
    try {
      shared.ctx?.onOverlayChange?.({ refreshRelief: Boolean(layer.enabled) && !anisoOnly, anisoOnly });
    } catch (_) {
      // ignore host refresh errors
    }
  };

  $("btnOverlaySrcFunc")?.addEventListener("click", () => setOverlaySourceType("function"));
  $("btnOverlaySrcImage")?.addEventListener("click", () => setOverlaySourceType("image"));
  $("btnOverlaySrcText")?.addEventListener("click", () => setOverlaySourceType("text"));

  $("funcOverlayBlend")?.addEventListener("change", () => onOverlayControlChange());
  $("funcOverlayDepthMm")?.addEventListener("change", () => onOverlayControlChange());
  $("funcOverlayClampMode")?.addEventListener("change", () => onOverlayControlChange());
  $("funcOverlayMaskMode")?.addEventListener("change", () => onOverlayControlChange({ maskChanged: true }));
  $("funcOverlayFieldThreshold")?.addEventListener("change", () => onOverlayControlChange());
  $("funcOverlayFieldFeather")?.addEventListener("change", () => onOverlayControlChange());
  $("funcOverlayScalePct")?.addEventListener("change", () => onOverlayControlChange({ affectsPreview: true }));
  let xformTimer = null;
  const scheduleOverlayXformChange = () => {
    if (xformTimer) clearTimeout(xformTimer);
    xformTimer = setTimeout(() => {
      xformTimer = null;
      onOverlayControlChange({ affectsPreview: true });
    }, 150);
  };
  for (const id of ["funcOverlayOffsetX", "funcOverlayOffsetY", "funcOverlayRotateDeg"]) {
    const el = $(id);
    el?.addEventListener("input", scheduleOverlayXformChange);
    el?.addEventListener("change", () => {
      if (xformTimer) {
        clearTimeout(xformTimer);
        xformTimer = null;
      }
      onOverlayControlChange({ affectsPreview: true });
    });
  }
  $("funcOverlayTileInput")?.addEventListener("change", () => onOverlayControlChange({ affectsPreview: true }));
  $("funcOverlayTileMirror")?.addEventListener("change", () => onOverlayControlChange({ affectsPreview: true }));
  $("funcOverlayImageInvert")?.addEventListener("change", () => onOverlayControlChange());

  // Per-Island Random Orientation controls (blend == "anisotropic")
  $("funcOverlayAnisoIslandRandomEnabled")?.addEventListener("change", () =>
    onOverlayControlChange({ anisoOnly: true })
  );
  $("funcOverlayAnisoIslandMode")?.addEventListener("change", () =>
    onOverlayControlChange({ anisoOnly: true })
  );
  for (const id of ["funcOverlayAnisoIslandThreshold", "funcOverlayAnisoIslandSeed"]) {
    const el = $(id);
    el?.addEventListener("input", () => onOverlayControlChange({ anisoOnly: true }));
    el?.addEventListener("change", () => onOverlayControlChange({ anisoOnly: true }));
  }
  $("btnFuncOverlayAnisoIslandReroll")?.addEventListener("click", () => {
    const newSeed = 1 + Math.floor(Math.random() * 99999);
    const seedEl = $("funcOverlayAnisoIslandSeed");
    if (seedEl) seedEl.value = String(newSeed);
    const s = activeSide();
    const layer = getSelectedOverlayLayer(s);
    if (layer) layer.aniso_island_seed = newSeed;
    onOverlayControlChange({ anisoOnly: true });
  });

  // Text Overlay controls
  const onTextControlInput = ({ immediate = false } = {}) => {
    const s = activeSide();
    if (!s) return;
    readOverlayControlsIntoSide(s);
    const layer = getSelectedOverlayLayer(s);
    if (!layer || layer.source_type !== "text") return;
    const textArcRow = $("funcOverlayTextArcRow");
    if (textArcRow) textArcRow.style.display = layer.text_layout === "straight" ? "none" : "block";
    scheduleOverlayTextRasterSync(s, layer, { immediate });
  };

  for (const id of [
    "funcOverlayTextContent",
    "funcOverlayTextFont",
    "funcOverlayTextSizeMm",
    "funcOverlayTextLetterSpacing",
    "funcOverlayTextBevelMm",
    "funcOverlayTextArcRadiusMm",
    "funcOverlayTextArcStartDeg",
  ]) {
    const el = $(id);
    el?.addEventListener("input", () => onTextControlInput({ immediate: false }));
    el?.addEventListener("change", () => onTextControlInput({ immediate: true }));
  }
  for (const id of ["funcOverlayTextLayout", "funcOverlayTextBold", "funcOverlayTextItalic", "funcOverlayTextArcFlip"]) {
    $(id)?.addEventListener("change", () => onTextControlInput({ immediate: true }));
  }

  $("btnTextSnapRim")?.addEventListener("click", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    const s = activeSide();
    const layer = getSelectedOverlayLayer(s);
    if (!s || !layer) return;
    const { rimCenter } = computeCoinRadii(s);
    layer.text_arc_radius_mm = rimCenter;
    const el = $("funcOverlayTextArcRadiusMm");
    if (el) el.value = String(rimCenter);
    scheduleOverlayTextRasterSync(s, layer, { immediate: true });
  });

  $("btnTextSnapField")?.addEventListener("click", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    const s = activeSide();
    const layer = getSelectedOverlayLayer(s);
    if (!s || !layer) return;
    const { fieldRadius } = computeCoinRadii(s);
    layer.text_arc_radius_mm = fieldRadius;
    const el = $("funcOverlayTextArcRadiusMm");
    if (el) el.value = String(fieldRadius);
    scheduleOverlayTextRasterSync(s, layer, { immediate: true });
  });

  const fontFileInput = $("funcOverlayFontFile");
  $("btnOverlayLoadFont")?.addEventListener("click", () => fontFileInput?.click());
  fontFileInput?.addEventListener("change", (ev) => {
    const file = ev.target?.files?.[0];
    if (file) handleCustomFontFile(file);
    if (ev.target) ev.target.value = "";
  });

  const fileInput = $("funcOverlayImageFile");
  $("btnUploadOverlayImage")?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", (ev) => {
    const file = ev.target?.files?.[0];
    if (file) handleOverlayImageUpload(file);
    if (ev.target) ev.target.value = "";
  });
  $("btnClearOverlayImage")?.addEventListener("click", () => handleOverlayImageClear());

  const dropzone = $("funcOverlayImageDropzone");
  if (dropzone) {
    dropzone.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("drag-over");
    });
    dropzone.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dropzone.classList.remove("drag-over");
      const file = ev.dataTransfer?.files?.[0];
      if (file) handleOverlayImageUpload(file);
    });
  }
}

// --------------------------------------------------------------------------
// Public sync + init API
// --------------------------------------------------------------------------
export function syncFunctionUIFromProject(s, { force = false } = {}) {
  if (!s) return;
  const panel = $("funcPanel");
  const isFunc = s.source_type === "function";
  if (panel) panel.style.display = isFunc ? "block" : "none";
  const useBtn = $("btnUseFunction");
  if (useBtn) useBtn.classList.toggle("active", isFunc);
  if (isFunc) {
    normalizeFuncFields(s);
    getSourcePanel().syncFromProject(s, { force, visible: true });
  }
  syncOverlayControlsFromProject(s, { force });
}

export function useFunctionSource() {
  const s = activeSide();
  if (!s) return;
  const wasFunction = s.source_type === "function";
  s.source_type = "function";
  if (!wasFunction && (s.scale_pct == null || Number(s.scale_pct) === 90)) {
    s.scale_pct = 100;
  }
  if (!s.func_code) {
    s.func_code = FUNC_PRESETS.rings.code;
    s.func_params = FUNC_PRESETS.rings.params.map((p) => ({ ...p }));
    s.func_mode = "simple";
  }
  normalizeFuncFields(s);
  shared.ctx?.onSourceChanged?.();
  syncFunctionUIFromProject(s, { force: true });
  getSourcePanel().scheduleCommit({ immediate: true });
}

export async function requestFuncPreview(target = "source") {
  const panel = target === "overlay" ? getOverlayPanel() : getSourcePanel();
  return panel.requestPreview();
}

export function initFunctionUI(ctx) {
  shared.ctx = ctx;
  if (shared.bound || typeof document === "undefined") return;
  shared.bound = true;
  loadCapabilities();
  $("btnUseFunction")?.addEventListener("click", () => useFunctionSource());
  getSourcePanel().bindEvents();
  getOverlayPanel().bindEvents();
  bindOverlayControlEvents();
}

export function functionSourceSummary(s) {
  if (!s || s.source_type !== "function") return "";
  const first = String(s.func_code || "").split("\n").find((l) => l.trim()) || "";
  const short = first.length > 38 ? `${first.slice(0, 36)}…` : first;
  return `FUNCTION (${MODE_LABELS[s.func_mode] || "Simple"}): ${short}`;
}
