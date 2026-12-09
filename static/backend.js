// CoinCAM Dual-Mode Frontend Transport Layer
// Supports BOTH:
//   1. Server Offload Mode (`HttpCamBackend`) — 100% parity with FastAPI server (/api/*)
//   2. Web-Only Browser Mode (`WasmCamBackend`) — IndexedDB + OPFS + Dedicated Web Worker (WASM/WebGPU)

const IDB_NAME = "coincam_db";
const IDB_VERSION = 2;
const IDB_STORE_KV = "kv";
const IDB_STORE_ASSETS = "assets";
const IDB_STORE_PROJECTS = "projects";

const KV_PROJECT_KEY = "current_project";
const KV_TOOLS_KEY = "tool_library";
const KV_ASSET_META_KEY = "asset_meta";
const KV_ACTIVE_PROJECT_ID_KEY = "active_project_id";

const SERVER_MAX_GRID_SIDE = 16001;
const WEB_MAX_GRID_SIDE = 1001;

let _fflatePromise = null;
async function loadFflate() {
  if (!_fflatePromise) {
    _fflatePromise = (async () => {
      try {
        const url = new URL("./vendor/fflate.mjs", import.meta.url).href;
        return await import(url);
      } catch (_) {
        try {
          return await import("./vendor/fflate.mjs");
        } catch (err2) {
          _fflatePromise = null;
          throw new Error(`ZIP support (fflate) unavailable: ${err2?.message || err2}`);
        }
      }
    })();
  }
  return _fflatePromise;
}

function generateProjectId(name) {
  const slug = sanitizeFilename(name, "coin_project")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 32) || "coin_project";
  const rand = Math.floor(Math.random() * 0xffffff)
    .toString(16)
    .padStart(6, "0");
  return `${slug}_${rand}`;
}

function deepCloneJson(obj) {
  return obj == null ? obj : JSON.parse(JSON.stringify(obj));
}

export function normalizeFolderPath(folder) {
  if (folder === null || folder === undefined) return "";
  const raw = String(folder).replace(/\\/g, "/");
  const segments = [];
  for (const part of raw.split("/")) {
    const trimmed = part.trim();
    if (!trimmed || trimmed === "." || trimmed === "..") continue;
    const safe = trimmed.replace(/[^a-zA-Z0-9 _&-]+/g, "").replace(/\s+/g, " ").trim();
    if (safe) segments.push(safe);
  }
  let joined = segments.join("/");
  if (joined.length > 120) {
    joined = joined.slice(0, 120).replace(/\/+$/, "").trim();
  }
  return joined;
}

function collectSortedFolders(items) {
  const set = new Set();
  for (const item of items || []) {
    const norm = normalizeFolderPath(item?.folder ?? item?.project?.folder ?? "");
    if (!norm) continue;
    const parts = norm.split("/");
    for (let i = 1; i <= parts.length; i++) {
      set.add(parts.slice(0, i).join("/"));
    }
  }
  return Array.from(set).sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
}

function summarizeProjectMeta(rec) {
  return {
    id: rec.id,
    name: rec.name || rec.project?.name || "Untitled Coin",
    folder: normalizeFolderPath(rec.folder ?? rec.project?.folder ?? ""),
    is_template: Boolean(rec.is_template),
    is_example: Boolean(rec.is_example ?? rec.project?.is_example ?? false),
    template_description: String(rec.template_description || ""),
    created_at: rec.created_at || new Date().toISOString(),
    updated_at: rec.updated_at || new Date().toISOString(),
    blank_diameter_mm: Number(rec.blank_diameter_mm ?? rec.project?.blank?.diameter ?? 40.0),
    has_obverse_asset: Boolean(rec.has_obverse_asset),
    has_reverse_asset: Boolean(rec.has_reverse_asset),
  };
}

async function extractHttpErrorDetail(res, fallback) {
  let detail = fallback || `HTTP ${res.status}`;
  try {
    const errData = await res.json();
    if (errData?.detail) {
      detail =
        typeof errData.detail === "string"
          ? errData.detail
          : JSON.stringify(errData.detail);
    }
  } catch (_) {
    // Ignore non-JSON error bodies
  }
  return detail;
}

function parseContentDispositionFilename(disp, fallback) {
  const raw = String(disp || "");
  const match = raw.match(/filename\*?=(?:UTF-8''|"?)([^";]+)"?/i);
  return match && match[1] ? match[1] : fallback;
}

// Minimal RPC client for a dedicated cam-worker.js instance (used by the Server Offload backend
// to render WGSL/GLSL function rasters with browser WebGPU when the server has no GPU).
class CamWorkerRpc {
  constructor() {
    this._worker = null;
    this._id = 0;
    this._pending = new Map();
  }

  _ensure() {
    if (this._worker) return this._worker;
    if (typeof Worker === "undefined") {
      throw new Error("Web Workers are not supported in this environment");
    }
    this._worker = new Worker(new URL("./cam-worker.js", import.meta.url), { type: "module" });
    this._worker.onmessage = (ev) => {
      const msg = ev.data || {};
      const entry = this._pending.get(msg.id);
      if (!entry || msg.stream) return;
      this._pending.delete(msg.id);
      if (msg.ok) entry.resolve(msg.result);
      else {
        const err = new Error(msg.error?.message || "Worker compute failed");
        if (msg.error?.code) err.code = msg.error.code;
        entry.reject(err);
      }
    };
    this._worker.onerror = (ev) => {
      const err = new Error(ev?.message || "CoinCAM worker crashed");
      for (const [, entry] of this._pending.entries()) entry.reject(err);
      this._pending.clear();
      this._worker = null;
    };
    return this._worker;
  }

  call(type, payload = {}) {
    const worker = this._ensure();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      worker.postMessage({ id, type, payload });
    });
  }
}

async function postJson(url, body, fallbackMsg) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(await extractHttpErrorDetail(res, fallbackMsg));
  }
  return res.json();
}

function sanitizeFilename(name, fallback) {
  const clean = String(name || fallback || "coincam_project")
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return clean || fallback || "coincam_project";
}

function _makeFallbackTool({
  id,
  name,
  tool_number,
  tool_type,
  category,
  diameter,
  flute_length,
  flutes,
  stepover,
  al,
  brass,
  copper,
  silver = null,
  gold = null,
  tip_diameter = 0.0,
  included_angle_deg = 30.0,
  spring_loaded = false,
}) {
  const [alRpm, alFxy, alFz, alDoc] = al;
  const [brRpm, brFxy, brFz, brDoc] = brass;
  const [cuRpm, cuFxy, cuFz, cuDoc] = copper;
  const [agRpm, agFxy, agFz, agDoc] = silver || copper;
  const [auRpm, auFxy, auFz, auDoc] = gold || copper;
  return {
    id,
    name,
    tool_number,
    tool_type,
    category,
    spring_loaded,
    diameter,
    tip_diameter,
    included_angle_deg,
    flute_length,
    flutes,
    default_rpm: brRpm,
    default_feed_xy: brFxy,
    default_feed_z: brFz,
    default_stepdown: brDoc,
    default_stepover: stepover,
    material_presets: {
      aluminum: { rpm: alRpm, feed_xy: alFxy, feed_z: alFz, stepdown: alDoc, stepover },
      brass: { rpm: brRpm, feed_xy: brFxy, feed_z: brFz, stepdown: brDoc, stepover },
      copper: { rpm: cuRpm, feed_xy: cuFxy, feed_z: cuFz, stepdown: cuDoc, stepover },
      silver: { rpm: agRpm, feed_xy: agFxy, feed_z: agFz, stepdown: agDoc, stepover },
      gold: { rpm: auRpm, feed_xy: auFxy, feed_z: auFz, stepdown: auDoc, stepover },
    },
  };
}

function buildFallbackDefaultTools() {
  return [
    _makeFallbackTool({ id: "t1_flat_3175", name: '3.175×12mm (1/8") Flat Endmill (Metal)', tool_number: 1, tool_type: "flat", category: "end_mill", diameter: 3.175, flute_length: 12.0, flutes: 1, stepover: 1.25, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t2_flat_150", name: "1.5×6mm Flat Endmill (Metal)", tool_number: 2, tool_type: "flat", category: "end_mill", diameter: 1.5, flute_length: 6.0, flutes: 1, stepover: 0.60, al: [12000, 500.0, 200.0, 0.10], brass: [12000, 300.0, 100.0, 0.05], copper: [12000, 300.0, 100.0, 0.05] }),
    _makeFallbackTool({ id: "t3_ball_100", name: "1.0×3mm Ball-Nose Endmill (Metal)", tool_number: 3, tool_type: "ball", category: "ball_nose", diameter: 1.0, flute_length: 3.0, flutes: 2, stepover: 0.12, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 500.0, 200.0, 0.10], copper: [12000, 500.0, 200.0, 0.10] }),
    _makeFallbackTool({ id: "t4_ball_050", name: "0.5×2mm Ball-Nose Endmill (Metal Fine)", tool_number: 4, tool_type: "ball", category: "ball_nose", diameter: 0.5, flute_length: 2.0, flutes: 2, stepover: 0.06, al: [12000, 400.0, 150.0, 0.10], brass: [12000, 350.0, 120.0, 0.06], copper: [12000, 350.0, 120.0, 0.06] }),
    _makeFallbackTool({ id: "t5_vbit_020_30deg", name: "0.2mm×30° Engraving Bit (Metal)", tool_number: 5, tool_type: "v_engrave", category: "engraving", diameter: 3.175, tip_diameter: 0.20, included_angle_deg: 30.0, flute_length: 8.0, flutes: 1, stepover: 0.07, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t6_taper_ball_025r", name: "0.5mm (R0.25) 20° Tapered Ball (Metal)", tool_number: 6, tool_type: "tapered_ball", category: "ball_nose", diameter: 3.175, tip_diameter: 0.50, included_angle_deg: 20.0, flute_length: 12.0, flutes: 2, stepover: 0.06, al: [12000, 500.0, 180.0, 0.15], brass: [12000, 400.0, 150.0, 0.10], copper: [12000, 400.0, 150.0, 0.10] }),
    _makeFallbackTool({ id: "t7_flat_250", name: "2.5×12mm Flat Endmill (Metal)", tool_number: 7, tool_type: "flat", category: "end_mill", diameter: 2.5, flute_length: 12.0, flutes: 1, stepover: 1.00, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t8_flat_200", name: "2.0×8mm Flat Endmill (Metal)", tool_number: 8, tool_type: "flat", category: "end_mill", diameter: 2.0, flute_length: 8.0, flutes: 1, stepover: 0.80, al: [12000, 500.0, 200.0, 0.15], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t9_flat_100", name: "1.0×3mm Flat Endmill (Metal)", tool_number: 9, tool_type: "flat", category: "end_mill", diameter: 1.0, flute_length: 3.0, flutes: 1, stepover: 0.40, al: [12000, 500.0, 200.0, 0.10], brass: [12000, 300.0, 100.0, 0.05], copper: [12000, 300.0, 100.0, 0.05] }),
    _makeFallbackTool({ id: "t10_ball_3175", name: '3.175×10mm (1/8") Ball-Nose Endmill (Metal)', tool_number: 10, tool_type: "ball", category: "ball_nose", diameter: 3.175, flute_length: 10.0, flutes: 2, stepover: 0.40, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 500.0, 200.0, 0.10], copper: [12000, 500.0, 200.0, 0.10] }),
    _makeFallbackTool({ id: "t11_ball_250", name: "2.5×7.5mm Ball-Nose Endmill (Metal)", tool_number: 11, tool_type: "ball", category: "ball_nose", diameter: 2.5, flute_length: 7.5, flutes: 2, stepover: 0.30, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 500.0, 200.0, 0.10], copper: [12000, 500.0, 200.0, 0.10] }),
    _makeFallbackTool({ id: "t12_ball_200", name: "2.0×6mm Ball-Nose Endmill (Metal)", tool_number: 12, tool_type: "ball", category: "ball_nose", diameter: 2.0, flute_length: 6.0, flutes: 2, stepover: 0.24, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 500.0, 200.0, 0.10], copper: [12000, 500.0, 200.0, 0.10] }),
    _makeFallbackTool({ id: "t13_ball_150", name: "1.5×4.5mm Ball-Nose Endmill (Metal)", tool_number: 13, tool_type: "ball", category: "ball_nose", diameter: 1.5, flute_length: 4.5, flutes: 2, stepover: 0.18, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 500.0, 200.0, 0.10], copper: [12000, 500.0, 200.0, 0.10] }),
    _makeFallbackTool({ id: "t14_vbit_010_60deg", name: "0.1mm×60° Engraving Bit (Metal)", tool_number: 14, tool_type: "v_engrave", category: "engraving", diameter: 3.175, tip_diameter: 0.10, included_angle_deg: 60.0, flute_length: 2.6, flutes: 1, stepover: 0.05, al: [12000, 500.0, 200.0, 0.05], brass: [9000, 250.0, 50.0, 0.0125], copper: [12000, 300.0, 50.0, 0.025], silver: [12000, 300.0, 100.0, 0.10], gold: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t15_vbit_030_30deg", name: "0.3mm×30° Engraving Bit (Metal)", tool_number: 15, tool_type: "v_engrave", category: "engraving", diameter: 3.175, tip_diameter: 0.30, included_angle_deg: 30.0, flute_length: 8.0, flutes: 1, stepover: 0.10, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t16_vbit_040_30deg", name: "0.4mm×30° Engraving Bit (Metal)", tool_number: 16, tool_type: "v_engrave", category: "engraving", diameter: 3.175, tip_diameter: 0.40, included_angle_deg: 30.0, flute_length: 8.0, flutes: 1, stepover: 0.14, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t17_vbit_050_30deg", name: "0.5mm×30° Engraving Bit (Metal)", tool_number: 17, tool_type: "v_engrave", category: "engraving", diameter: 3.175, tip_diameter: 0.50, included_angle_deg: 30.0, flute_length: 8.0, flutes: 1, stepover: 0.18, al: [12000, 500.0, 200.0, 0.20], brass: [12000, 300.0, 100.0, 0.10], copper: [12000, 300.0, 100.0, 0.10] }),
    _makeFallbackTool({ id: "t18_chamfer_010_90deg", name: "0.1mm×90° Chamfering Bit (Metal)", tool_number: 18, tool_type: "v_engrave", category: "chamfer", diameter: 3.175, tip_diameter: 0.10, included_angle_deg: 90.0, flute_length: 6.0, flutes: 2, stepover: 0.08, al: [12000, 600.0, 200.0, 0.20], brass: [12000, 500.0, 200.0, 0.10], copper: [12000, 500.0, 200.0, 0.10] }),
    _makeFallbackTool({ id: "diamond_drag_rigid", name: "Diamond Drag (Rigid / Non-Spring)", tool_number: 19, tool_type: "diamond_drag", category: "engraving", spring_loaded: false, diameter: 3.175, tip_diameter: 0.05, included_angle_deg: 90.0, flute_length: 10.0, flutes: 1, stepover: 0.10, al: [0, 600.0, 150.0, 0.03], brass: [0, 600.0, 150.0, 0.03], copper: [0, 600.0, 150.0, 0.03] }),
    _makeFallbackTool({ id: "diamond_drag_spring", name: "Diamond Drag (Spring-Loaded)", tool_number: 20, tool_type: "diamond_drag", category: "engraving", spring_loaded: true, diameter: 3.175, tip_diameter: 0.05, included_angle_deg: 90.0, flute_length: 10.0, flutes: 1, stepover: 0.10, al: [0, 800.0, 200.0, 0.50], brass: [0, 800.0, 200.0, 0.50], copper: [0, 800.0, 200.0, 0.50] }),
  ];
}

function buildFallbackDefaultSideSetup() {
  return {
    enabled: true,
    source_type: "procedural",
    source_filename: null,
    shared_two_sided: false,
    mesh_info: null,
    surface_mode: "relief",
    aniso_mapping_mode: "direct_angle",
    aniso_light_azimuth_deg: 90.0,
    aniso_angle_min_deg: 0.0,
    aniso_angle_max_deg: 180.0,
    aniso_contour_perpendicular: false,
    aniso_relight_enabled: false,
    aniso_relight_azimuth_deg: 45.0,
    aniso_relight_elevation_deg: 45.0,
    aniso_relight_ambient: 0.15,
    aniso_relight_diffuse: 0.7,
    aniso_relight_specular: 0.35,
    aniso_relight_shininess: 24.0,
    aniso_relight_contrast: 1.0,
    aniso_flip_mode: "smooth_blend",
    aniso_flip_cell_mm: 0.50,
    aniso_flip_angle_a_deg: 0.0,
    aniso_flip_angle_b_deg: 90.0,
    aniso_flip_dark_thresh: 0.08,
    aniso_flip_skip_dark: false,
    aniso_image_b_filename: null,
    aniso_image_b_scale_pct: 100.0,
    aniso_image_b_offset_x: 0.0,
    aniso_image_b_offset_y: 0.0,
    aniso_image_b_rotate_deg: 0.0,
    aniso_image_b_invert: false,
    aniso_island_random_enabled: false,
    aniso_island_mode: "offset",
    aniso_island_threshold: 0.12,
    aniso_island_seed: 42,
    face_depth: 0.175,
    top_offset: 0.125,
    relief_depth: 0.9,
    add_coin_rim: true,
    rim_width: 1.3,
    rim_height_ratio: 1.0,
    smoothing_sigma: 0.1,
    invert_z: false,
    scale_pct: 100.0,
    offset_x: 0.0,
    offset_y: 0.0,
    rotate_deg: 0.0,
    aspect_ratio_x: 1.0,
    mesh_up_axis: "auto",
    z_floor_pct: 0.0,
    mesh_tilt_x: 0.0,
    mesh_tilt_y: 0.0,
    func_overlay_enabled: false,
    func_overlay_source_type: "function",
    func_overlay_image_filename: null,
    func_overlay_image_invert: false,
    func_overlay_mask_mode: "all",
    func_overlay_field_only: false,
    func_overlays: [],
  };
}

function buildFallbackDefaultOps(prefix) {
  return [
    {
      id: `${prefix}_op0_face`,
      name: "Face Blank Top",
      enabled: true,
      tool_id: "t1_flat_3175",
      strategy: "face_top",
      cut_direction: "default",
      radial_direction: "default",
      stepover: 1.25,
      max_stepdown: 0.10,
      stock_to_leave_z: 0.0,
      stock_to_leave_xy: 0.0,
      rest_machining: true,
      smart_multi_depth: false,
      skip_finished_areas: false,
      finish_unreachable_regions: true,
      chamfer_rim_to_edge: false,
      face_rim_mode: "single_ring",
      face_rim_stepover: null,
      face_final_stepover: null,
      face_final_stepdown: null,
      face_final_feed_xy: null,
      area_mask_enabled: false,
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      rest_threshold: 0.01,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      rpm: 12000,
      feed_xy: 300.0,
      feed_z: 100.0,
    },
    {
      id: `${prefix}_op1_rough`,
      name: "Bulk Roughing",
      enabled: true,
      tool_id: "t1_flat_3175",
      strategy: "waterline_rough",
      cut_direction: "default",
      radial_direction: "default",
      stepover: 1.25,
      max_stepdown: 0.10,
      stock_to_leave_z: 0.05,
      stock_to_leave_xy: 0.05,
      rest_machining: true,
      smart_multi_depth: true,
      skip_finished_areas: false,
      finish_unreachable_regions: true,
      chamfer_rim_to_edge: false,
      face_rim_mode: "single_ring",
      face_rim_stepover: null,
      face_final_stepover: null,
      face_final_stepdown: null,
      face_final_feed_xy: null,
      area_mask_enabled: false,
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      rest_threshold: 0.025,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      rpm: 12000,
      feed_xy: 300.0,
      feed_z: 100.0,
    },
    {
      id: `${prefix}_op2_finish`,
      name: "Spiral Semi/Finish",
      enabled: true,
      tool_id: "t12_ball_200",
      strategy: "spiral_finish",
      cut_direction: "default",
      radial_direction: "default",
      stepover: 0.24,
      max_stepdown: 0.1,
      stock_to_leave_z: 0.0125,
      stock_to_leave_xy: 0.0125,
      rest_machining: true,
      smart_multi_depth: true,
      skip_finished_areas: false,
      finish_unreachable_regions: true,
      chamfer_rim_to_edge: false,
      face_rim_mode: "single_ring",
      face_rim_stepover: null,
      face_final_stepover: null,
      face_final_stepdown: null,
      face_final_feed_xy: null,
      area_mask_enabled: false,
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      rest_threshold: 0.02,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      rpm: 12000,
      feed_xy: 500.0,
      feed_z: 200.0,
    },
    {
      id: `${prefix}_op3_detail`,
      name: "Rest Micro-Engrave",
      enabled: true,
      tool_id: "t14_vbit_010_60deg",
      strategy: "rest_detail",
      cut_direction: "default",
      radial_direction: "default",
      stepover: 0.05,
      max_stepdown: 0.0125,
      stock_to_leave_z: 0.0,
      stock_to_leave_xy: 0.0,
      rest_machining: true,
      smart_multi_depth: true,
      skip_finished_areas: true,
      finish_unreachable_regions: true,
      chamfer_rim_to_edge: false,
      face_rim_mode: "single_ring",
      face_rim_stepover: null,
      face_final_stepover: null,
      face_final_stepdown: null,
      face_final_feed_xy: null,
      area_mask_enabled: false,
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      rest_threshold: 0.025,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      rpm: 9000,
      feed_xy: 350.0,
      feed_z: 50.0,
    },
    {
      id: `${prefix}_op_chamfer_rim`,
      name: "Rim Chamfer",
      enabled: false,
      tool_id: "t18_chamfer_010_90deg",
      strategy: "chamfer_rim",
      cut_direction: "default",
      radial_direction: "default",
      stepover: 0.08,
      max_stepdown: 0.1,
      stock_to_leave_z: 0.0,
      stock_to_leave_xy: 0.0,
      rest_machining: true,
      smart_multi_depth: false,
      skip_finished_areas: false,
      finish_unreachable_regions: true,
      chamfer_rim_to_edge: false,
      chamfer_inner: true,
      chamfer_outer: false,
      chamfer_width: 0.15,
      chamfer_tip_offset: 0.08,
      area_mask_enabled: false,
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      rest_threshold: 0.02,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      rpm: 12000,
      feed_xy: 500.0,
      feed_z: 200.0,
    },
  ];
}

function buildFallbackDefaultProject() {
  return {
    name: "Brass Medallion Coin",
    sync_common_relief: true,
    sync_operations: true,
    min_thickness_warn: 0.2,
    blank: {
      diameter: 40.0,
      thickness: 3.0,
      rim_margin: 0.0,
      grid_resolution: 0.01,
      two_sided: true,
      flip_axis: "Y",
      material_preset: "brass",
      safe_z: 5.0,
      skim_clearance: 0.6,
      default_cut_direction: "normal",
      default_radial_direction: "inside_out",
      finish_surface_mode: "uniform",
    },
    obverse: buildFallbackDefaultSideSetup(),
    reverse: buildFallbackDefaultSideSetup(),
    tools: buildFallbackDefaultTools(),
    operations_obverse: buildFallbackDefaultOps("obv"),
    operations_reverse: buildFallbackDefaultOps("rev"),
    autolevel: {
      mode: "none",
      edge_margin: 1.5,
      clearance_z: 3.0,
      g32_points: 5,
      probe_rings: 2,
      outer_ring_points: 12,
      probe_feed: 60.0,
      probe_depth: -3.0,
      z_probe_enabled: false,
      z_probe_location: "center",
      z_probe_x: 0.0,
      z_probe_y: 0.0,
      z_probe_offset: 0.0,
      z_probe_fast_feed: 100.0,
      z_probe_slow_feed: 25.0,
      z_probe_pause_prompt: true,
      measurements_obverse: [],
      measurements_reverse: [],
    },
    post: {
      tool_change_mode: "m6_combined",
      safe_z: 5.0,
      skim_clearance: 1.0,
      spindle_warmup_sec: 2.0,
      air_assist: false,
      return_g28: true,
      include_thumbnail: true,
      include_coincam_tags: true,
      default_cut_direction: "normal",
      default_radial_direction: "inside_out",
    },
  };
}

// ============================================================================
// SERVER OFFLOAD HTTP BACKEND (FastAPI server at /api/*)
// ============================================================================

export class HttpCamBackend {
  constructor({ baseUrl = "", initialProject = null } = {}) {
    this.mode = "server";
    this._baseUrl = String(baseUrl || "").replace(/\/+$/, "");
    this._initialProject = initialProject;

    this.machine = {
      listPorts: async () => {
        const res = await fetch(this._url("/api/machine/ports"));
        if (!res.ok) {
          throw new Error(await extractHttpErrorDetail(res, "Failed to list serial ports"));
        }
        return res.json();
      },
      status: async () => {
        const res = await fetch(this._url("/api/machine/status"));
        if (!res.ok) {
          throw new Error(await extractHttpErrorDetail(res, "Failed to get machine status"));
        }
        return res.json();
      },
      connect: async (req) => {
        const res = await fetch(this._url("/api/machine/connect"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Failed to connect to Makera Z1");
        }
        return data;
      },
      disconnect: async () => {
        const res = await fetch(this._url("/api/machine/disconnect"), { method: "POST" });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Failed to disconnect Makera Z1");
        }
        return data;
      },
      startProbe: async (req) => {
        const res = await fetch(this._url("/api/machine/probe/start"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Cannot start live probe");
        }
        return data;
      },
      abortProbe: async () => {
        const res = await fetch(this._url("/api/machine/probe/abort"), { method: "POST" });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Failed to abort live probe");
        }
        return data;
      },
    };
  }

  _url(path) {
    return `${this._baseUrl}${path}`;
  }

  capabilities() {
    return {
      maxGridSide: SERVER_MAX_GRID_SIDE,
      hasLiveMachine: true,
      hasMonitor: true,
      computeEngine: "native",
    };
  }

  async getProject() {
    if (this._initialProject) {
      const proj = this._initialProject;
      this._initialProject = null;
      return proj;
    }
    const res = await fetch(this._url("/api/project"));
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Failed to load project"));
    }
    return res.json();
  }

  async saveProject(project) {
    const res = await fetch(this._url("/api/project"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(project),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, `HTTP ${res.status}`));
    }
    return res.json();
  }

  async saveTools(tools) {
    const res = await fetch(this._url("/api/tools"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tools }),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, `HTTP ${res.status}`));
    }
    return res.json();
  }

  async resetDefaultTools(mode = "merge") {
    const res = await fetch(
      this._url(`/api/tools/reset-defaults?mode=${encodeURIComponent(mode)}`),
      { method: "POST" }
    );
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Failed to restore Makera default tools");
    }
    return data;
  }

  async getAssetStatus() {
    const res = await fetch(this._url("/api/asset-status"));
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Failed to fetch asset status"));
    }
    return res.json();
  }

  async exportProject(project, includeModels) {
    const res = await fetch(this._url("/api/project/export"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project, include_models: Boolean(includeModels) }),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Project export failed"));
    }
    const blob = await res.blob();
    const fallbackExt = includeModels ? "coincam.zip" : "coincam.json";
    const filename = parseContentDispositionFilename(
      res.headers.get("Content-Disposition"),
      `project.${fallbackExt}`
    );
    return { blob, filename };
  }

  async importProject(file) {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(this._url("/api/project/import"), {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Project import failed");
    }
    return data;
  }

  // ---- Project Library & Templates ----
  async listProjects() {
    const res = await fetch(this._url("/api/projects"));
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Failed to list projects"));
    }
    return res.json();
  }

  async saveProjectToLibrary(
    project,
    {
      projectId = null,
      saveAs = false,
      name = null,
      isTemplate = null,
      templateDescription = null,
      folder = null,
      setActive = true,
    } = {}
  ) {
    const body = {
      project,
      project_id: projectId ?? null,
      save_as: Boolean(saveAs),
      name: name ?? null,
      is_template: isTemplate === null || isTemplate === undefined ? null : Boolean(isTemplate),
      template_description:
        templateDescription === null || templateDescription === undefined
          ? null
          : String(templateDescription),
      set_active: setActive !== false,
    };
    if (folder !== null && folder !== undefined) {
      body.folder = normalizeFolderPath(folder);
    }
    return postJson(this._url("/api/projects"), body, "Failed to save project to library");
  }

  async createNewProject({ name = "Untitled Coin", templateId = null, includeAssets = true, folder = "" } = {}) {
    return postJson(
      this._url("/api/projects/new"),
      {
        name: String(name || "Untitled Coin"),
        template_id: templateId || null,
        include_assets: includeAssets !== false,
        folder: normalizeFolderPath(folder),
      },
      "Failed to create new project"
    );
  }

  async openProject(projectId) {
    const res = await fetch(
      this._url(`/api/projects/${encodeURIComponent(String(projectId))}/open`),
      { method: "POST" }
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to open project");
    }
    return data;
  }

  async updateProjectMeta(projectId, { name, isTemplate, templateDescription, folder } = {}) {
    const body = {};
    if (name !== undefined) body.name = String(name);
    if (isTemplate !== undefined) body.is_template = Boolean(isTemplate);
    if (templateDescription !== undefined) body.template_description = String(templateDescription);
    if (folder !== undefined) body.folder = normalizeFolderPath(folder);
    const res = await fetch(
      this._url(`/api/projects/${encodeURIComponent(String(projectId))}`),
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to update project metadata");
    }
    return data;
  }

  async duplicateProject(projectId, name = null, { folder = null } = {}) {
    const body = { name: name || null };
    if (folder !== null && folder !== undefined) {
      body.folder = normalizeFolderPath(folder);
    }
    return postJson(
      this._url(`/api/projects/${encodeURIComponent(String(projectId))}/duplicate`),
      body,
      "Failed to duplicate project"
    );
  }

  async deleteProject(projectId) {
    const res = await fetch(
      this._url(`/api/projects/${encodeURIComponent(String(projectId))}`),
      { method: "DELETE" }
    );
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to delete project");
    }
    return data;
  }

  async importProjectToLibrary(file, { openAfter = true } = {}) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("open_after", openAfter ? "true" : "false");
    const res = await fetch(this._url("/api/projects/import"), {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to import project into library");
    }
    return data;
  }

  async exportLibraryBackup() {
    const res = await fetch(this._url("/api/projects/export-library"));
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Library backup export failed"));
    }
    const blob = await res.blob();
    const filename = parseContentDispositionFilename(
      res.headers.get("Content-Disposition"),
      "coincam_library_backup.zip"
    );
    return { blob, filename };
  }

  async importLibraryBackup(file) {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(this._url("/api/projects/import-library"), {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Library backup import failed");
    }
    return data;
  }

  async previewRelief(project, side) {
    const res = await fetch(this._url("/api/preview-relief"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project, side }),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Relief preview failed"));
    }
    return res.json();
  }

  async uploadRelief(file, side, preserveSettings = false) {
    const fd = new FormData();
    fd.append("file", file);
    const qs = preserveSettings
      ? `?side=${encodeURIComponent(side)}&preserve_settings=true`
      : `?side=${encodeURIComponent(side)}`;
    const res = await fetch(this._url(`/api/upload-relief${qs}`), {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Upload failed");
    }
    return data;
  }

  async uploadOverlayImage(side, file, layerId = null) {
    const fd = new FormData();
    fd.append("file", file);
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const layerQs = layerId ? `&layer_id=${encodeURIComponent(layerId)}` : "";
    const qs = `?side=${encodeURIComponent(sideKey)}${layerQs}`;
    const res = await fetch(this._url(`/api/upload-overlay-image${qs}`), {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Overlay image upload failed");
    }
    return data;
  }

  async clearOverlayImage(side, layerId = null) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const layerQs = layerId ? `&layer_id=${encodeURIComponent(layerId)}` : "";
    const qs = `?side=${encodeURIComponent(sideKey)}${layerQs}`;
    const res = await fetch(this._url(`/api/overlay-image${qs}`), {
      method: "DELETE",
    });
    const data = await res.json().catch(() => ({ ok: res.ok }));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to clear overlay image");
    }
    return data;
  }

  async getSystemFonts() {
    const url = this._baseUrl ? `${this._baseUrl}/api/system-fonts` : "./api/system-fonts";
    try {
      const res = await fetch(url);
      if (!res.ok) return { fonts: [] };
      const data = await res.json();
      return { fonts: Array.isArray(data?.fonts) ? data.fonts : [] };
    } catch (_) {
      return { fonts: [] };
    }
  }

  async uploadOverlayTextRaster(side, layerId, pngBlob, _float32Array = null, _w = 0, _h = 0) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const lid = String(layerId || "ov_1");
    const fd = new FormData();
    const filename = `${sideKey}_${lid}_text.png`;
    fd.append("file", pngBlob, filename);
    const url = this._baseUrl
      ? `${this._baseUrl}/api/upload/overlay-text-raster/${encodeURIComponent(sideKey)}/${encodeURIComponent(lid)}`
      : `./api/upload/overlay-text-raster/${encodeURIComponent(sideKey)}/${encodeURIComponent(lid)}`;
    const res = await fetch(url, {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Overlay text raster upload failed");
    }
    return data;
  }

  // ---- Function-based heightmaps ----
  async funcCapabilities() {
    const res = await fetch(this._url("/api/function/capabilities"));
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Function capabilities unavailable"));
    }
    return res.json();
  }

  async funcCheck(req) {
    return postJson(this._url("/api/function/check"), req, "Function check failed");
  }

  async funcConvert(req) {
    return postJson(this._url("/api/function/convert"), req, "Function conversion failed");
  }

  async funcPreview(req) {
    const body = { ...(req || {}), target: req?.target === "overlay" ? "overlay" : "source" };
    if (req?.layer_id != null) body.layer_id = req.layer_id;
    return postJson(this._url("/api/function/preview"), body, "Function preview failed");
  }

  // ---- Parametric toolpath live 3D curve preview ----
  async parametricPreview(req) {
    return postJson(this._url("/api/parametric/preview"), req || {}, "Parametric curve preview failed");
  }

  // ---- Anisotropic Appearance Fabrication ----
  async getAnisotropicField(side, opId = null) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const qs = opId ? `?op_id=${encodeURIComponent(String(opId))}` : "";
    const url = this._baseUrl
      ? `${this._baseUrl}/api/preview/anisotropic-field/${encodeURIComponent(sideKey)}${qs}`
      : `./api/preview/anisotropic-field/${encodeURIComponent(sideKey)}${qs}`;
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Anisotropic field preview failed"));
    }
    return res.json();
  }

  async uploadAnisoImage(side, opId, file) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const fd = new FormData();
    fd.append("file", file);
    const url = this._baseUrl
      ? `${this._baseUrl}/api/upload/aniso-image/${encodeURIComponent(sideKey)}/${encodeURIComponent(String(opId))}`
      : `./api/upload/aniso-image/${encodeURIComponent(sideKey)}/${encodeURIComponent(String(opId))}`;
    const res = await fetch(url, {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Anisotropic image upload failed");
    }
    return data;
  }

  async uploadAnisoImageB(side, file) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const fd = new FormData();
    fd.append("file", file);
    const url = this._baseUrl
      ? `${this._baseUrl}/api/upload/aniso-image-b/${encodeURIComponent(sideKey)}`
      : `./api/upload/aniso-image-b/${encodeURIComponent(sideKey)}`;
    const res = await fetch(url, {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Anisotropic Image B upload failed");
    }
    return data;
  }

  async funcRenderRaster(req) {
    if (!this._rasterWorker) this._rasterWorker = new CamWorkerRpc();
    const out = await this._rasterWorker.call("func-render-raster", req);
    return {
      width: out.width,
      height: out.height,
      data: out.data instanceof Float32Array ? out.data : new Float32Array(out.data),
    };
  }

  async funcUploadRaster({ key, width, height, data }) {
    const qs = `?key=${encodeURIComponent(key)}&width=${width}&height=${height}`;
    const res = await fetch(this._url(`/api/function/upload-raster${qs}`), {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: data instanceof Float32Array ? data : new Float32Array(data),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Raster upload failed"));
    }
    return res.json();
  }

  async resetProcedural(side) {
    const res = await fetch(
      this._url(`/api/reset-procedural?side=${encodeURIComponent(side)}`),
      { method: "POST" }
    );
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Reset procedural failed");
    }
    return data;
  }

  async generateToolpathsStream(req, onEvent, signal) {
    let cancelSent = false;
    const notifyServerCancel = () => {
      if (cancelSent) return;
      cancelSent = true;
      fetch(this._url("/api/generate-toolpaths/cancel"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ side: req?.side }),
      }).catch(() => {});
    };

    if (signal) {
      if (signal.aborted) {
        notifyServerCancel();
        throw new DOMException("Aborted", "AbortError");
      }
      signal.addEventListener("abort", notifyServerCancel, { once: true });
    }

    try {
      const res = await fetch(this._url("/api/generate-toolpaths-stream"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
        signal,
      });
      if (!res.ok) {
        throw new Error(await extractHttpErrorDetail(res, "Toolpath generation failed"));
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line) continue;
            onEvent(JSON.parse(line));
          }
        }
        if (done) {
          const tail = buffer.trim();
          if (tail) {
            onEvent(JSON.parse(tail));
          }
          break;
        }
      }
    } finally {
      if (signal) {
        signal.removeEventListener("abort", notifyServerCancel);
      }
    }
  }

  async inspectNcImport(file, side) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("side", String(side || "obverse"));
    const res = await fetch(this._url("/api/import-nc/inspect"), {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Failed to inspect .NC file"));
    }
    return res.json();
  }

  async getPathOptStatus(side) {
    const res = await fetch(
      this._url(`/api/path-opt/status?side=${encodeURIComponent(String(side || "obverse"))}`)
    );
    if (!res.ok) {
      return { side: String(side || "obverse"), pending_op_ids: [], optimized: {} };
    }
    return res.json();
  }

  async importNcStream(file, side, onEvent, signal, { priorMode = "reuse_or_raw" } = {}) {
    let cancelSent = false;
    const notifyServerCancel = () => {
      if (cancelSent) return;
      cancelSent = true;
      fetch(this._url("/api/generate-toolpaths/cancel"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ side }),
      }).catch(() => {});
    };

    if (signal) {
      if (signal.aborted) {
        notifyServerCancel();
        throw new DOMException("Aborted", "AbortError");
      }
      signal.addEventListener("abort", notifyServerCancel, { once: true });
    }

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("side", String(side || "obverse"));
      fd.append("prior_mode", String(priorMode || "reuse_or_raw"));
      const res = await fetch(this._url("/api/import-nc-stream"), {
        method: "POST",
        body: fd,
        signal,
      });
      if (!res.ok) {
        throw new Error(await extractHttpErrorDetail(res, "Failed to import .NC file"));
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (value) {
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line) continue;
            onEvent(JSON.parse(line));
          }
        }
        if (done) {
          const tail = buffer.trim();
          if (tail) {
            onEvent(JSON.parse(tail));
          }
          break;
        }
      }
    } finally {
      if (signal) {
        signal.removeEventListener("abort", notifyServerCancel);
      }
    }
  }

  async exportGcode(req) {
    const res = await fetch(this._url("/api/export-gcode"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "G-code export failed");
    }
    return data;
  }

  async exportAnisotropicSvg(side, { opId = null, includeOutline = true, project = null } = {}) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const body = {
      op_id: opId || null,
      include_outline: includeOutline !== false,
    };
    if (project) body.project = project;
    const res = await fetch(this._url(`/api/export-anisotropic-svg/${sideKey}`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data?.detail || "Anisotropic SVG export failed");
    }
    return data;
  }

  async downloadGcode(req) {
    const res = await fetch(this._url("/api/download-gcode"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "G-code download failed"));
    }
    const blob = await res.blob();
    const filename = parseContentDispositionFilename(
      res.headers.get("Content-Disposition"),
      `coincam_${req?.side || "obverse"}.nc`
    );
    return { blob, filename };
  }

  async previewAutoLevel(req) {
    const res = await fetch(this._url("/api/autolevel/preview"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    if (!res.ok) {
      throw new Error(await extractHttpErrorDetail(res, "Auto-level preview failed"));
    }
    return res.json();
  }

  async probeGcode(req) {
    const res = await fetch(this._url("/api/autolevel/probe-gcode"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Probe G-code generation failed");
    }
    return data;
  }

  async parseProbeLog(req) {
    const res = await fetch(this._url("/api/autolevel/parse-log"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Failed to parse probe log");
    }
    return data;
  }

  async getZ1Status(monitorUrl = null) {
    const cleanUrl = monitorUrl ? String(monitorUrl).trim() : "";
    const qs = cleanUrl ? `?url=${encodeURIComponent(cleanUrl)}` : "";
    const res = await fetch(this._url(`/api/z1/status${qs}`), {
      method: "GET",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      const detail = await extractHttpErrorDetail(res, `HTTP ${res.status}`);
      return {
        reachable: false,
        connected: false,
        state: "Offline",
        is_idle: false,
        badge: "Offline",
        z1_monitor_url: cleanUrl || "http://127.0.0.1:8421",
        raw: null,
        error: detail,
      };
    }
    return res.json();
  }

  async sendZ1Job(payload) {
    const res = await fetch(this._url("/api/z1/send-job"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail =
        (data && (data.detail || data.error)) || `Send to Z1 failed (HTTP ${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async sendZ1JobAsync(payload) {
    const res = await fetch(this._url("/api/z1/send-job-async"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail =
        (data && (data.detail || data.error)) || `Async send to Z1 failed (HTTP ${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async generateZCalibration(payload) {
    const res = await fetch(this._url("/api/z-calibration/generate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail =
        (data && (data.detail || data.error)) || `Z-calibration generation failed (HTTP ${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async sendZCalibrationToZ1(payload) {
    const res = await fetch(this._url("/api/z-calibration/send-z1"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail =
        (data && (data.detail || data.error)) || `Send Z-calibration to Z1 failed (HTTP ${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async getZ1JobStatus(jobId, monitorUrl = null) {
    const cleanUrl = monitorUrl ? String(monitorUrl).trim() : "";
    const qs = cleanUrl ? `?url=${encodeURIComponent(cleanUrl)}` : "";
    const res = await fetch(
      this._url(`/api/z1/job-status/${encodeURIComponent(String(jobId))}${qs}`),
      {
        method: "GET",
        headers: { Accept: "application/json" },
      }
    );
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail =
        (data && (data.detail || data.error)) || `Poll Z1 job status failed (HTTP ${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  async cancelZ1Job(jobId, monitorUrl = null) {
    const cleanUrl = monitorUrl ? String(monitorUrl).trim() : "";
    const qs = cleanUrl ? `?url=${encodeURIComponent(cleanUrl)}` : "";
    const res = await fetch(
      this._url(`/api/z1/job-cancel/${encodeURIComponent(String(jobId))}${qs}`),
      {
        method: "POST",
        headers: { Accept: "application/json" },
      }
    );
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const detail =
        (data && (data.detail || data.error)) || `Cancel Z1 upload failed (HTTP ${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }
}

// ============================================================================
// WEB-ONLY BROWSER BACKEND (IndexedDB + OPFS + Dedicated Worker)
// ============================================================================

export class WasmCamBackend {
  constructor() {
    this.mode = "web";
    this._hasWebGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
    this._computeEngine = this._hasWebGpu ? "webgpu" : "wasm-cpu";
    this._dbPromise = null;
    this._worker = null;
    this._workerReqId = 0;
    this._pending = new Map();
    this._assetsHydrated = false;
    this._cachedProject = null;
    this._examplesManifestPromise = null;
    this.machine = null;
  }

  capabilities() {
    return {
      maxGridSide: WEB_MAX_GRID_SIDE,
      hasLiveMachine: false,
      hasMonitor: false,
      computeEngine: this._computeEngine,
    };
  }

  // ---- IndexedDB Helpers ----
  _openDb() {
    if (this._dbPromise) return this._dbPromise;
    if (typeof indexedDB === "undefined") {
      return Promise.resolve(null);
    }
    this._dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(IDB_NAME, IDB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE_KV)) {
          db.createObjectStore(IDB_STORE_KV);
        }
        if (!db.objectStoreNames.contains(IDB_STORE_ASSETS)) {
          db.createObjectStore(IDB_STORE_ASSETS);
        }
        if (!db.objectStoreNames.contains(IDB_STORE_PROJECTS)) {
          db.createObjectStore(IDB_STORE_PROJECTS, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error("IndexedDB open failed"));
    });
    return this._dbPromise;
  }

  async _idbGet(storeName, key) {
    const db = await this._openDb();
    if (!db) return undefined;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readonly");
      const req = tx.objectStore(storeName).get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async _idbGetAll(storeName) {
    const db = await this._openDb();
    if (!db) return [];
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readonly");
      const req = tx.objectStore(storeName).getAll();
      req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
      req.onerror = () => reject(req.error);
    });
  }

  async _idbPut(storeName, key, value) {
    const db = await this._openDb();
    if (!db) return;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readwrite");
      tx.objectStore(storeName).put(value, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async _idbPutRecord(storeName, value) {
    const db = await this._openDb();
    if (!db) return;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readwrite");
      tx.objectStore(storeName).put(value);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  async _idbDelete(storeName, key) {
    const db = await this._openDb();
    if (!db) return;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(storeName, "readwrite");
      tx.objectStore(storeName).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  }

  // ---- OPFS + IndexedDB Blob Fallback for Binary Assets ----
  async _getOpfsAssetsDir(create = false) {
    try {
      if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {
        return null;
      }
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle("assets", { create });
    } catch (_) {
      return null;
    }
  }

  async _writeRawAssetKey(key, bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    let wroteOpfs = false;
    const dir = await this._getOpfsAssetsDir(true);
    if (dir) {
      try {
        const fh = await dir.getFileHandle(key, { create: true });
        const writable = await fh.createWritable();
        await writable.write(u8);
        await writable.close();
        wroteOpfs = true;
      } catch (_) {
        wroteOpfs = false;
      }
    }
    if (!wroteOpfs) {
      await this._idbPut(IDB_STORE_ASSETS, key, new Blob([u8]));
    } else {
      await this._idbDelete(IDB_STORE_ASSETS, key).catch(() => {});
    }
    return wroteOpfs ? "opfs" : "idb";
  }

  async _readRawAssetKey(key) {
    const dir = await this._getOpfsAssetsDir(false);
    if (dir) {
      try {
        const fh = await dir.getFileHandle(key);
        const file = await fh.getFile();
        return new Uint8Array(await file.arrayBuffer());
      } catch (_) {
        // Fall through to IDB fallback
      }
    }
    const blob = await this._idbGet(IDB_STORE_ASSETS, key);
    if (blob && typeof blob.arrayBuffer === "function") {
      return new Uint8Array(await blob.arrayBuffer());
    }
    if (blob instanceof Uint8Array) return blob;
    return null;
  }

  async _deleteRawAssetKey(key) {
    const dir = await this._getOpfsAssetsDir(false);
    if (dir) {
      try {
        await dir.removeEntry(key);
      } catch (_) {
        // ignore missing entry
      }
    }
    await this._idbDelete(IDB_STORE_ASSETS, key).catch(() => {});
  }

  async _writeAssetBytes(side, bytes, meta) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const storage = await this._writeRawAssetKey(side, u8);
    const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
    allMeta[side] = {
      filename: meta?.filename || `${side}.stl`,
      source_type: meta?.source_type || "mesh",
      shared_two_sided: Boolean(meta?.shared_two_sided),
      size: u8.byteLength,
      storage,
    };
    await this._idbPut(IDB_STORE_KV, KV_ASSET_META_KEY, allMeta);
  }

  async _readAssetBytes(side) {
    return this._readRawAssetKey(side);
  }

  async _deleteAssetBytes(side) {
    await this._deleteRawAssetKey(side);
    const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
    delete allMeta[side];
    await this._idbPut(IDB_STORE_KV, KV_ASSET_META_KEY, allMeta);
  }

  // ---- Dedicated Worker Lifecycle & RPC ----
  _ensureWorker() {
    if (this._worker) return this._worker;
    if (typeof Worker === "undefined") {
      throw new Error("Web Workers are not supported in this environment");
    }
    this._worker = new Worker(new URL("./cam-worker.js", import.meta.url), {
      type: "module",
    });
    this._worker.onmessage = (ev) => {
      const msg = ev.data || {};
      const entry = this._pending.get(msg.id);
      if (!entry) return;
      if (msg.stream) {
        try {
          entry.onEvent?.(msg.event);
        } catch (err) {
          this._pending.delete(msg.id);
          entry.reject(err);
        }
        return;
      }
      this._pending.delete(msg.id);
      if (msg.ok) {
        entry.resolve(msg.result);
      } else {
        const err = new Error(msg.error?.message || "Worker compute failed");
        if (msg.error?.code) err.code = msg.error.code;
        entry.reject(err);
      }
    };
    const resetCrashedWorker = (errMsg) => {
      const err = new Error(errMsg || "CoinCAM worker crashed");
      try {
        this._worker?.terminate?.();
      } catch (_) {
        // ignore
      }
      this._worker = null;
      this._assetsHydrated = false;
      for (const [, entry] of this._pending.entries()) {
        entry.reject(err);
      }
      this._pending.clear();
    };
    this._worker.onerror = (ev) => {
      resetCrashedWorker(ev?.message || "CoinCAM worker crashed");
    };
    this._worker.onmessageerror = () => {
      resetCrashedWorker("CoinCAM worker message serialization failed");
    };
    return this._worker;
  }

  _terminateWorkerForCancel(reason = "Toolpath generation cancelled") {
    try {
      this._worker?.terminate?.();
    } catch (_) {
      // ignore
    }
    this._worker = null;
    this._assetsHydrated = false;
    const abortErr = new DOMException(reason, "AbortError");
    for (const [, entry] of this._pending.entries()) {
      entry.reject(abortErr);
    }
    this._pending.clear();
  }

  _callWorker(
    type,
    payload = {},
    { onEvent = null, signal = null, transfer = [], terminateOnAbort = false } = {}
  ) {
    const worker = this._ensureWorker();
    const id = ++this._workerReqId;
    return new Promise((resolve, reject) => {
      let onAbort = null;
      const cleanup = () => {
        if (signal && onAbort) {
          signal.removeEventListener("abort", onAbort);
        }
      };
      this._pending.set(id, {
        onEvent,
        resolve: (val) => {
          cleanup();
          resolve(val);
        },
        reject: (err) => {
          cleanup();
          reject(err);
        },
      });
      if (signal) {
        if (signal.aborted) {
          this._pending.delete(id);
          reject(new DOMException("Aborted", "AbortError"));
          return;
        }
        onAbort = () => {
          if (terminateOnAbort) {
            // Hard-terminate the worker so synchronous WASM compute stops immediately
            // and cannot block subsequent preview/UI calls behind a zombie queue.
            this._terminateWorkerForCancel("Toolpath generation cancelled");
          } else {
            worker.postMessage({ type: "cancel", payload: { targetId: id } });
            this._pending.delete(id);
            reject(new DOMException("Aborted", "AbortError"));
          }
        };
        signal.addEventListener("abort", onAbort, { once: true });
      }
      worker.postMessage({ id, type, payload }, transfer);
    });
  }

  async _ensureAssetsHydrated() {
    if (this._assetsHydrated) return;
    this._assetsHydrated = true;
    try {
      const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
      const assets = {};
      for (const side of ["obverse", "reverse"]) {
        const bytes = await this._readAssetBytes(side);
        if (bytes && bytes.byteLength > 0) {
          assets[side] = {
            filename: allMeta[side]?.filename || `${side}.stl`,
            shared_two_sided: Boolean(allMeta[side]?.shared_two_sided),
            bytes,
          };
        }
      }
      if (assets.obverse || assets.reverse) {
        await this._callWorker("hydrate-assets", { assets });
      }
      const project = this._cachedProject || (await this._idbGet(IDB_STORE_KV, KV_PROJECT_KEY).catch(() => null));
      for (const side of ["obverse", "reverse"]) {
        const legacyRec = await this._idbGet(IDB_STORE_ASSETS, `overlay_image_${side}`).catch(() => null);
        if (legacyRec && legacyRec.data && legacyRec.width > 0 && legacyRec.height > 0) {
          const data = legacyRec.data instanceof Float32Array ? legacyRec.data : new Float32Array(legacyRec.data);
          await this._callWorker("set-overlay-image", {
            side,
            layer_id: null,
            width: legacyRec.width,
            height: legacyRec.height,
            filename: legacyRec.filename || `${side}_overlay.png`,
            data,
          });
        }
        const layers = Array.isArray(project?.[side]?.func_overlays) ? project[side].func_overlays : [];
        for (const layer of layers) {
          if (!layer || !layer.id) continue;
          const rec = await this._idbGet(IDB_STORE_ASSETS, this._overlayImageIdbKey(side, layer.id)).catch(() => null);
          if (rec && rec.data && rec.width > 0 && rec.height > 0) {
            const data = rec.data instanceof Float32Array ? rec.data : new Float32Array(rec.data);
            await this._callWorker("set-overlay-image", {
              side,
              layer_id: layer.id,
              width: rec.width,
              height: rec.height,
              filename: rec.filename || `${side}_${layer.id}_overlay.png`,
              data,
            });
          }
        }
        const sideOps = Array.isArray(project?.[side === "reverse" ? "operations_reverse" : "operations_obverse"])
          ? project[side === "reverse" ? "operations_reverse" : "operations_obverse"]
          : [];
        for (const op of sideOps) {
          if (!op || !op.id || !op.aniso_image_filename) continue;
          const idbKey = this._anisoImageIdbKey(side, op.id);
          const metaRec = await this._idbGet(IDB_STORE_ASSETS, `${idbKey}:meta`).catch(() => null);
          const rawBytes = await this._readRawAssetKey(idbKey).catch(() => null);
          if (metaRec && metaRec.data && metaRec.width > 0 && metaRec.height > 0) {
            const data = metaRec.data instanceof Float32Array ? metaRec.data : new Float32Array(metaRec.data);
            await this._callWorker("set-aniso-image", {
              side,
              op_id: op.id,
              width: metaRec.width,
              height: metaRec.height,
              filename: metaRec.filename || op.aniso_image_filename,
              data,
              bytes: rawBytes,
            });
          }
        }
        if (project?.[side]?.aniso_image_b_filename) {
          const bKey = this._anisoImageBIdbKey(side);
          const bMeta = await this._idbGet(IDB_STORE_ASSETS, `${bKey}:meta`).catch(() => null);
          const bRaw = await this._readRawAssetKey(bKey).catch(() => null);
          if (bMeta && bMeta.data && bMeta.width > 0 && bMeta.height > 0) {
            const data = bMeta.data instanceof Float32Array ? bMeta.data : new Float32Array(bMeta.data);
            await this._callWorker("set-aniso-image-b", {
              side,
              width: bMeta.width,
              height: bMeta.height,
              filename: bMeta.filename || project[side].aniso_image_b_filename,
              data,
              bytes: bRaw,
            });
          }
        }
      }
    } catch (_) {
      // Non-fatal hydration failure
    }
  }

  async probeWorkerCapabilities() {
    try {
      const caps = await this._callWorker("capabilities");
      if (caps?.computeEngine) {
        this._computeEngine = caps.computeEngine;
      }
      return caps;
    } catch (_) {
      return null;
    }
  }

  // ---- Persistence ----
  async getProject() {
    let project = await this._idbGet(IDB_STORE_KV, KV_PROJECT_KEY);
    const savedTools = await this._idbGet(IDB_STORE_KV, KV_TOOLS_KEY);

    if (!project) {
      let existingProjects = [];
      try {
        existingProjects = await this._idbGetAll(IDB_STORE_PROJECTS);
      } catch (_) {
        existingProjects = [];
      }
      if (existingProjects.length === 0) {
        try {
          const opened = await this.openProject("example_snowflake_sparkle");
          if (opened?.project) {
            project = opened.project;
          }
        } catch (_) {
          // Fall back to default blank project if manifest/example is unavailable
        }
      }
    }
    if (!project) {
      try {
        project = await this._callWorker("default-project");
      } catch (_) {
        project = buildFallbackDefaultProject();
      }
    }
    if (Array.isArray(savedTools) && savedTools.length > 0) {
      project.tools = savedTools;
    }
    this._cachedProject = project;
    return project;
  }

  async saveProject(project) {
    const activeId = (await this._idbGet(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY)) || null;
    if (activeId && project?.project_id && project.project_id !== activeId) {
      const err = new Error(
        `Stale project update rejected: payload project_id=${project.project_id} does not match active_project_id=${activeId}.`
      );
      err.status = 409;
      throw err;
    }
    this._cachedProject = project;
    await this._idbPut(IDB_STORE_KV, KV_PROJECT_KEY, project);
    if (Array.isArray(project?.tools)) {
      await this._idbPut(IDB_STORE_KV, KV_TOOLS_KEY, project.tools);
    }
    if (project && !project.is_template && !project.is_example && project.project_id) {
      try {
        const existing = await this._idbGet(IDB_STORE_PROJECTS, project.project_id);
        if (existing && !existing.is_template && !existing.is_example) {
          existing.name = project.name || existing.name;
          existing.folder = normalizeFolderPath(project.folder ?? existing.folder ?? "");
          existing.updated_at = new Date().toISOString();
          existing.blank_diameter_mm = Number(project.blank?.diameter ?? existing.blank_diameter_mm ?? 40.0);
          existing.project = deepCloneJson(project);
          await this._idbPutRecord(IDB_STORE_PROJECTS, existing);
        }
      } catch (_) {
        // Non-fatal library sync
      }
    }
    return project;
  }

  async saveTools(tools) {
    await this._idbPut(IDB_STORE_KV, KV_TOOLS_KEY, tools);
    if (this._cachedProject) {
      this._cachedProject.tools = tools;
      await this._idbPut(IDB_STORE_KV, KV_PROJECT_KEY, this._cachedProject);
    }
    return { tools };
  }

  async resetDefaultTools(mode = "merge") {
    let defaultTools;
    try {
      const res = await this._callWorker("default-tools");
      defaultTools = Array.isArray(res?.tools) ? res.tools : Array.isArray(res) ? res : null;
    } catch (_) {
      defaultTools = null;
    }
    if (!defaultTools) {
      defaultTools = buildFallbackDefaultTools();
    }

    const existing = (await this._idbGet(IDB_STORE_KV, KV_TOOLS_KEY)) || this._cachedProject?.tools || [];
    let merged;
    if (mode === "replace") {
      merged = defaultTools;
    } else {
      const byId = new Map(existing.map((t) => [t.id, t]));
      for (const dt of defaultTools) {
        byId.set(dt.id, dt);
      }
      merged = Array.from(byId.values());
    }

    await this._idbPut(IDB_STORE_KV, KV_TOOLS_KEY, merged);
    if (this._cachedProject) {
      this._cachedProject.tools = merged;
      await this._idbPut(IDB_STORE_KV, KV_PROJECT_KEY, this._cachedProject);
      return { project: this._cachedProject, tools: merged };
    }
    return { tools: merged };
  }

  async getAssetStatus() {
    const project = this._cachedProject || (await this._idbGet(IDB_STORE_KV, KV_PROJECT_KEY));
    const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
    const statusFor = async (side) => {
      const setup = project?.[side] || {};
      const meta = allMeta[side] || null;
      const sourceType = setup.source_type || (meta ? meta.source_type : "procedural");
      let loaded = sourceType === "procedural" || sourceType === "function";
      if (!loaded) {
        const bytes = await this._readAssetBytes(side);
        loaded = Boolean(bytes && bytes.byteLength > 0);
      }
      return {
        source_type: sourceType,
        source_filename: setup.source_filename || meta?.filename || null,
        shared_two_sided: Boolean(setup.shared_two_sided || meta?.shared_two_sided),
        loaded,
      };
    };
    return {
      obverse: await statusFor("obverse"),
      reverse: await statusFor("reverse"),
    };
  }

  async _collectActiveOverlayRecords(project) {
    const out = [];
    for (const side of ["obverse", "reverse"]) {
      const legacyKey = this._overlayImageIdbKey(side, null);
      const legacyRec = await this._idbGet(IDB_STORE_ASSETS, legacyKey).catch(() => null);
      if (legacyRec && (legacyRec.raw_bytes || legacyRec.data)) {
        out.push({ side, layerId: null, idbKey: legacyKey, rec: legacyRec });
      }
      const layers = Array.isArray(project?.[side]?.func_overlays) ? project[side].func_overlays : [];
      for (const layer of layers) {
        if (!layer || !layer.id) continue;
        const key = this._overlayImageIdbKey(side, layer.id);
        const rec = await this._idbGet(IDB_STORE_ASSETS, key).catch(() => null);
        if (rec && (rec.raw_bytes || rec.data)) {
          out.push({ side, layerId: String(layer.id), idbKey: key, rec });
        }
      }
    }
    return out;
  }

  async _overlayRecordToPngBytes(rec) {
    if (rec?.raw_bytes instanceof Uint8Array && rec.raw_bytes.byteLength > 0) {
      return rec.raw_bytes;
    }
    if (rec?.raw_bytes && rec.raw_bytes.buffer) {
      return new Uint8Array(rec.raw_bytes);
    }
    if (typeof document === "undefined" || !rec?.data || !(rec.width > 0) || !(rec.height > 0)) {
      return null;
    }
    const w = rec.width;
    const h = rec.height;
    const data = rec.data instanceof Float32Array ? rec.data : new Float32Array(rec.data);
    const cv = document.createElement("canvas");
    cv.width = w;
    cv.height = h;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(w, h);
    const px = img.data;
    for (let y = 0; y < h; y++) {
      const srcRow = (h - 1 - y) * w;
      for (let x = 0; x < w; x++) {
        const g = Math.max(0, Math.min(255, Math.round((data[srcRow + x] || 0) * 255)));
        const o = (y * w + x) * 4;
        px[o] = g;
        px[o + 1] = g;
        px[o + 2] = g;
        px[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    const blob = await new Promise((resolve) => cv.toBlob(resolve, "image/png"));
    if (!blob) return null;
    return new Uint8Array(await blob.arrayBuffer());
  }

  _extFromFilename(filename, fallback) {
    const raw = String(filename || "");
    const idx = raw.lastIndexOf(".");
    if (idx !== -1) {
      const ext = raw.slice(idx + 1).toLowerCase().replace(/[^a-z0-9]/g, "");
      if (ext) return ext;
    }
    return fallback;
  }

  async _buildProjectZipFiles(project, { obvBytes, obvMeta, revBytes, revMeta, overlays = [] } = {}) {
    const { strToU8 } = await loadFflate();
    const files = {};
    const manifest = {};
    files["project.json"] = strToU8(JSON.stringify(project, null, 2));

    const obvSetup = project?.obverse || {};
    const revSetup = project?.reverse || {};
    const obvValid = Boolean(
      obvBytes && obvBytes.byteLength > 0 && obvSetup.source_type !== "procedural" && obvSetup.source_type !== "function"
    );
    const revValid = Boolean(
      revBytes && revBytes.byteLength > 0 && revSetup.source_type !== "procedural" && revSetup.source_type !== "function"
    );

    const sameBytes =
      obvValid &&
      revValid &&
      (obvMeta?.shared_two_sided || revMeta?.shared_two_sided || obvSetup.shared_two_sided || revSetup.shared_two_sided) &&
      obvBytes.byteLength === revBytes.byteLength &&
      obvBytes.every((b, i) => b === revBytes[i]);

    if (obvValid) {
      const origName = obvMeta?.filename || obvSetup.source_filename || "front_model.stl";
      const kind = obvSetup.source_type === "heightmap" ? "image" : "mesh";
      const ext = this._extFromFilename(origName, kind === "mesh" ? "stl" : "png");
      const arc = `front_model.${ext}`;
      files[arc] = obvBytes;
      manifest.obverse = {
        archive_filename: arc,
        original_filename: origName,
        kind,
        shared_two_sided: Boolean(obvMeta?.shared_two_sided || obvSetup.shared_two_sided),
      };
      if (sameBytes) {
        manifest.reverse = {
          archive_filename: arc,
          original_filename: revMeta?.filename || revSetup.source_filename || origName,
          kind: revSetup.source_type === "heightmap" ? "image" : "mesh",
          shared_two_sided: Boolean(revMeta?.shared_two_sided || revSetup.shared_two_sided),
        };
      }
    }

    if (revValid && !manifest.reverse) {
      const origName = revMeta?.filename || revSetup.source_filename || "back_model.stl";
      const kind = revSetup.source_type === "heightmap" ? "image" : "mesh";
      const ext = this._extFromFilename(origName, kind === "mesh" ? "stl" : "png");
      const arc = `back_model.${ext}`;
      files[arc] = revBytes;
      manifest.reverse = {
        archive_filename: arc,
        original_filename: origName,
        kind,
        shared_two_sided: Boolean(revMeta?.shared_two_sided || revSetup.shared_two_sided),
      };
    }

    if (overlays.length > 0) {
      manifest.overlays = [];
      for (const ov of overlays) {
        const imgBytes = await this._overlayRecordToPngBytes(ov.rec);
        if (!imgBytes || imgBytes.byteLength === 0) continue;
        const origName = ov.rec?.filename || `${ov.side}_overlay.png`;
        const ext = this._extFromFilename(origName, "png");
        const layerPart = ov.layerId ? `_${sanitizeFilename(ov.layerId, "layer")}` : "";
        const arc = `assets/overlay_${ov.side}${layerPart}.${ext}`;
        files[arc] = imgBytes;
        manifest.overlays.push({
          side: ov.side,
          layer_id: ov.layerId || null,
          archive_filename: arc,
          original_filename: origName,
        });
      }
    }

    files["manifest.json"] = strToU8(JSON.stringify(manifest, null, 2));
    return files;
  }

  async _parseProjectBundleBytes(bytes, filename = "project.coincam.zip") {
    const lower = String(filename || "").toLowerCase();
    const isZip =
      lower.endsWith(".zip") ||
      (bytes.byteLength >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04);

    if (!isZip) {
      const text = new TextDecoder().decode(bytes);
      let project = JSON.parse(text);
      if (project && typeof project === "object" && project.project && !project.blank) {
        project = project.project;
      }
      return { project, reliefAssets: {}, overlayAssets: [] };
    }

    const { unzipSync, strFromU8 } = await loadFflate();
    const entries = unzipSync(bytes);
    const names = Object.keys(entries);

    // Find project.json (at root or inside a single top-level folder)
    const projEntryName =
      names.find((n) => n === "project.json") ||
      names.find((n) => n.endsWith("/project.json"));
    if (!projEntryName) {
      throw new Error("Archive is missing project.json.");
    }
    const prefix = projEntryName.slice(0, projEntryName.length - "project.json".length);
    let project = JSON.parse(strFromU8(entries[projEntryName]).replace(/^\uFEFF/, ""));
    if (project && typeof project === "object" && project.project && !project.blank) {
      project = project.project;
    }

    let manifest = {};
    const manifestName = `${prefix}manifest.json`;
    if (entries[manifestName]) {
      try {
        const parsed = JSON.parse(strFromU8(entries[manifestName]).replace(/^\uFEFF/, ""));
        if (parsed && typeof parsed === "object") manifest = parsed;
      } catch (_) {
        // ignore malformed manifest
      }
    }

    const findEntry = (arc) => {
      if (!arc) return null;
      if (entries[arc]) return arc;
      if (entries[`${prefix}${arc}`]) return `${prefix}${arc}`;
      return null;
    };

    const reliefAssets = {};
    for (const side of ["obverse", "reverse"]) {
      const setup = project?.[side] || {};
      if (setup.source_type === "procedural" || setup.source_type === "function") {
        continue;
      }
      const mEntry = manifest[side];
      let arcName =
        typeof mEntry === "string"
          ? mEntry
          : mEntry?.archive_filename || mEntry?.file || null;
      let origName =
        (typeof mEntry === "object" && mEntry?.original_filename) ||
        setup.source_filename ||
        null;
      let sharedFlag =
        typeof mEntry === "object" && "shared_two_sided" in mEntry
          ? Boolean(mEntry.shared_two_sided)
          : Boolean(setup.shared_two_sided);

      let resolved = findEntry(arcName);
      if (!resolved) {
        const fallbackPrefixes =
          side === "obverse"
            ? ["front_model.", "assets/obverse_", "assets/front_model."]
            : ["back_model.", "assets/reverse_", "assets/back_model."];
        resolved =
          names.find((n) => {
            const rel = n.startsWith(prefix) ? n.slice(prefix.length) : n;
            const low = rel.toLowerCase();
            return fallbackPrefixes.some((p) => low.startsWith(p));
          }) || null;
        if (!resolved && side === "reverse" && sharedFlag) {
          resolved =
            names.find((n) => {
              const rel = n.startsWith(prefix) ? n.slice(prefix.length) : n;
              return rel.toLowerCase().startsWith("front_model.");
            }) || null;
        }
      }
      if (resolved && entries[resolved] && entries[resolved].byteLength > 0) {
        const fname = origName || resolved.split("/").pop() || `${side}.stl`;
        const ext = this._extFromFilename(fname, "stl");
        const isImg = ["png", "tif", "tiff", "jpg", "jpeg", "webp", "bmp"].includes(ext);
        reliefAssets[side] = {
          bytes: entries[resolved],
          filename: fname,
          source_type: setup.source_type || (isImg ? "heightmap" : "mesh"),
          shared_two_sided: sharedFlag,
        };
      }
    }

    const overlayAssets = [];
    if (Array.isArray(manifest.overlays)) {
      for (const ov of manifest.overlays) {
        const resolved = findEntry(ov?.archive_filename);
        if (!resolved || !entries[resolved]?.byteLength) continue;
        overlayAssets.push({
          side: ov.side === "reverse" ? "reverse" : "obverse",
          layer_id: ov.layer_id || null,
          filename: ov.original_filename || resolved.split("/").pop() || "overlay.png",
          bytes: entries[resolved],
        });
      }
    }

    return { project, reliefAssets, overlayAssets };
  }

  async _clearActiveWorkspaceOverlays() {
    for (const side of ["obverse", "reverse"]) {
      await this._idbDelete(IDB_STORE_ASSETS, this._overlayImageIdbKey(side, null)).catch(() => {});
      const layers = Array.isArray(this._cachedProject?.[side]?.func_overlays)
        ? this._cachedProject[side].func_overlays
        : [];
      for (const layer of layers) {
        if (layer?.id) {
          await this._idbDelete(IDB_STORE_ASSETS, this._overlayImageIdbKey(side, layer.id)).catch(() => {});
        }
      }
    }
  }

  async _applyWorkspaceAssets(
    project,
    { reliefAssets = {}, overlayAssets = [], anisoImageBAssets = {}, anisoOpAssets = [], clearMissing = true } = {}
  ) {
    if (clearMissing) {
      await this._clearActiveWorkspaceOverlays();
      for (const side of ["obverse", "reverse"]) {
        const bKey = this._anisoImageBIdbKey(side);
        await this._deleteRawAssetKey(bKey).catch(() => {});
        await this._idbDelete(IDB_STORE_ASSETS, `${bKey}:meta`).catch(() => {});
      }
    }
    for (const side of ["obverse", "reverse"]) {
      const a = reliefAssets[side];
      if (a && a.bytes && a.bytes.byteLength > 0) {
        await this._writeAssetBytes(side, a.bytes, a);
      } else if (clearMissing) {
        await this._deleteAssetBytes(side);
      }
    }
    for (const ov of overlayAssets) {
      const sideKey = ov.side === "reverse" ? "reverse" : "obverse";
      const idbKey = this._overlayImageIdbKey(sideKey, ov.layer_id || null);
      if (ov.rec) {
        await this._idbPut(IDB_STORE_ASSETS, idbKey, ov.rec);
      } else if (ov.bytes && ov.bytes.byteLength > 0) {
        try {
          const blob = new Blob([ov.bytes]);
          const decoded = await this._decodeOverlayImageToGrayscale(blob);
          await this._idbPut(IDB_STORE_ASSETS, idbKey, {
            filename: ov.filename || `${sideKey}_overlay.png`,
            width: decoded.width,
            height: decoded.height,
            data: decoded.data,
            thumbnail_data_url: decoded.thumbnail_data_url,
            raw_bytes: ov.bytes,
          });
        } catch (_) {
          // Non-fatal in headless/Node environments without Canvas
        }
      }
    }
    for (const side of ["obverse", "reverse"]) {
      const bItem = anisoImageBAssets?.[side];
      if (!bItem) continue;
      const bKey = this._anisoImageBIdbKey(side);
      if (bItem.meta && bItem.meta.data && bItem.meta.width > 0 && bItem.meta.height > 0) {
        if (bItem.bytes && bItem.bytes.byteLength > 0) {
          await this._writeRawAssetKey(bKey, bItem.bytes).catch(() => {});
        }
        await this._idbPut(IDB_STORE_ASSETS, `${bKey}:meta`, bItem.meta);
      } else if (bItem.bytes && bItem.bytes.byteLength > 0) {
        try {
          const decoded = await this._decodeOverlayImageToGrayscale(new Blob([bItem.bytes]));
          await this._writeRawAssetKey(bKey, bItem.bytes).catch(() => {});
          await this._idbPut(IDB_STORE_ASSETS, `${bKey}:meta`, {
            filename: bItem.filename || `${side}_aniso_b.png`,
            width: decoded.width,
            height: decoded.height,
            data: decoded.data,
            thumbnail_data_url: decoded.thumbnail_data_url,
          });
        } catch (_) {
          // Non-fatal in headless/Node environments without Canvas
        }
      }
    }
    for (const item of anisoOpAssets || []) {
      if (!item || !item.op_id) continue;
      const sideKey = item.side === "reverse" ? "reverse" : "obverse";
      const idbKey = this._anisoImageIdbKey(sideKey, item.op_id);
      if (item.meta && item.meta.data && item.meta.width > 0 && item.meta.height > 0) {
        if (item.bytes && item.bytes.byteLength > 0) {
          await this._writeRawAssetKey(idbKey, item.bytes).catch(() => {});
        }
        await this._idbPut(IDB_STORE_ASSETS, `${idbKey}:meta`, item.meta);
      } else if (item.bytes && item.bytes.byteLength > 0) {
        try {
          const decoded = await this._decodeOverlayImageToGrayscale(new Blob([item.bytes]));
          await this._writeRawAssetKey(idbKey, item.bytes).catch(() => {});
          await this._idbPut(IDB_STORE_ASSETS, `${idbKey}:meta`, {
            filename: item.filename || `${sideKey}_${item.op_id}_aniso.png`,
            width: decoded.width,
            height: decoded.height,
            data: decoded.data,
            thumbnail_data_url: decoded.thumbnail_data_url,
          });
        } catch (_) {
          // Non-fatal in headless/Node environments without Canvas
        }
      }
    }

    this._cachedProject = project;
    this._assetsHydrated = false;
    try {
      const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
      const workerAssets = {};
      for (const side of ["obverse", "reverse"]) {
        const bytes = await this._readAssetBytes(side);
        if (bytes && bytes.byteLength > 0) {
          workerAssets[side] = {
            filename: allMeta[side]?.filename || `${side}.stl`,
            shared_two_sided: Boolean(allMeta[side]?.shared_two_sided),
            bytes,
          };
        }
      }
      await this._callWorker("hydrate-assets", { assets: workerAssets, clearOverlays: true });
      const activeOverlays = await this._collectActiveOverlayRecords(project);
      for (const ov of activeOverlays) {
        if (ov.rec?.data && ov.rec.width > 0 && ov.rec.height > 0) {
          const data = ov.rec.data instanceof Float32Array ? ov.rec.data : new Float32Array(ov.rec.data);
          await this._callWorker("set-overlay-image", {
            side: ov.side,
            layer_id: ov.layerId || null,
            width: ov.rec.width,
            height: ov.rec.height,
            filename: ov.rec.filename || `${ov.side}_overlay.png`,
            data,
          });
        }
      }
      for (const side of ["obverse", "reverse"]) {
        const bKey = this._anisoImageBIdbKey(side);
        const bMeta = await this._idbGet(IDB_STORE_ASSETS, `${bKey}:meta`).catch(() => null);
        const bRaw = await this._readRawAssetKey(bKey).catch(() => null);
        if (bMeta && bMeta.data && bMeta.width > 0 && bMeta.height > 0) {
          const data = bMeta.data instanceof Float32Array ? bMeta.data : new Float32Array(bMeta.data);
          await this._callWorker("set-aniso-image-b", {
            side,
            width: bMeta.width,
            height: bMeta.height,
            filename: bMeta.filename || project?.[side]?.aniso_image_b_filename || `${side}_aniso_b.png`,
            data,
            bytes: bRaw,
          });
        }
        const sideOps = Array.isArray(project?.[side === "reverse" ? "operations_reverse" : "operations_obverse"])
          ? project[side === "reverse" ? "operations_reverse" : "operations_obverse"]
          : [];
        for (const op of sideOps) {
          if (!op || !op.id || !op.aniso_image_filename) continue;
          const idbKey = this._anisoImageIdbKey(side, op.id);
          const metaRec = await this._idbGet(IDB_STORE_ASSETS, `${idbKey}:meta`).catch(() => null);
          const rawBytes = await this._readRawAssetKey(idbKey).catch(() => null);
          if (metaRec && metaRec.data && metaRec.width > 0 && metaRec.height > 0) {
            const data = metaRec.data instanceof Float32Array ? metaRec.data : new Float32Array(metaRec.data);
            await this._callWorker("set-aniso-image", {
              side,
              op_id: op.id,
              width: metaRec.width,
              height: metaRec.height,
              filename: metaRec.filename || op.aniso_image_filename,
              data,
              bytes: rawBytes,
            });
          }
        }
      }
      this._assetsHydrated = true;
    } catch (_) {
      // Worker may not be initialized in unit tests
    }
  }

  async exportProject(project, includeModels) {
    this._cachedProject = project;
    const baseName = sanitizeFilename(project?.name, "coincam_project");
    if (!includeModels) {
      const blob = new Blob([JSON.stringify(project, null, 2)], {
        type: "application/json;charset=utf-8",
      });
      return { blob, filename: `${baseName}.coincam.json` };
    }
    const { zipSync } = await loadFflate();
    const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
    const obvBytes = await this._readAssetBytes("obverse");
    const revBytes = await this._readAssetBytes("reverse");
    const overlays = await this._collectActiveOverlayRecords(project);
    const files = await this._buildProjectZipFiles(project, {
      obvBytes,
      obvMeta: allMeta.obverse,
      revBytes,
      revMeta: allMeta.reverse,
      overlays,
    });
    const zipped = zipSync(files, { level: 6 });
    return {
      blob: new Blob([zipped], { type: "application/zip" }),
      filename: `${baseName}.coincam.zip`,
    };
  }

  async importProject(file) {
    const filename = file?.name || "project.coincam.json";
    const bytes = new Uint8Array(await file.arrayBuffer());
    const { project, reliefAssets, overlayAssets } = await this._parseProjectBundleBytes(bytes, filename);
    const hasRelief = Boolean(reliefAssets.obverse || reliefAssets.reverse);
    if (hasRelief || overlayAssets.length > 0) {
      await this._applyWorkspaceAssets(project, {
        reliefAssets,
        overlayAssets,
        clearMissing: filename.toLowerCase().endsWith(".zip"),
      });
    }
    await this.saveProject(project);
    return {
      project,
      asset_status: await this.getAssetStatus(),
    };
  }

  // ---- Built-In Showcase Examples (./examples/manifest.json) ----
  async _loadExamplesManifest() {
    if (this._examplesManifestPromise) return this._examplesManifestPromise;
    this._examplesManifestPromise = (async () => {
      if (typeof fetch !== "function") return [];
      try {
        const res = await fetch("./examples/manifest.json", {
          method: "GET",
          headers: { Accept: "application/json" },
        });
        if (!res.ok) return [];
        const data = await res.json();
        const rawList = Array.isArray(data?.examples)
          ? data.examples
          : Array.isArray(data)
          ? data
          : [];
        return rawList
          .filter((e) => e && e.id && e.project_path)
          .map((e) => ({
            id: String(e.id),
            name: String(e.name || e.id),
            folder: normalizeFolderPath(e.folder || "Examples"),
            is_template: true,
            is_example: true,
            template_description: String(e.template_description || ""),
            created_at: e.created_at || "",
            updated_at: e.updated_at || "",
            blank_diameter_mm: Number(e.blank_diameter_mm ?? 40.0),
            has_obverse_asset: Boolean(e.assets?.relief?.obverse),
            has_reverse_asset: Boolean(e.assets?.relief?.reverse),
            project_path: String(e.project_path).replace(/^\/+/, ""),
            assets: e.assets && typeof e.assets === "object" ? e.assets : {},
          }));
      } catch (_) {
        return [];
      }
    })();
    return this._examplesManifestPromise;
  }

  async _findExampleEntry(projectId) {
    if (!projectId) return null;
    const list = await this._loadExamplesManifest();
    return list.find((e) => e.id === projectId) || null;
  }

  async _fetchExampleBytes(relPath) {
    const clean = String(relPath || "").replace(/^\/+/, "");
    const res = await fetch(`./examples/${clean}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch example asset "./examples/${clean}" (HTTP ${res.status})`);
    }
    return new Uint8Array(await res.arrayBuffer());
  }

  async _fetchExampleBundle(entry) {
    const cleanProjPath = String(entry.project_path || "").replace(/^\/+/, "");
    const res = await fetch(`./examples/${cleanProjPath}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch example project "${entry.name}" (HTTP ${res.status})`);
    }
    const project = await res.json();
    project.project_id = entry.id;
    project.name = entry.name || project.name || "Untitled Example";
    project.folder = normalizeFolderPath(entry.folder || project.folder || "Examples");
    project.is_example = true;
    project.is_template = true;
    project.template_description = String(entry.template_description || project.template_description || "");

    const assets = entry.assets && typeof entry.assets === "object" ? entry.assets : {};
    const reliefAssets = {};
    if (assets.relief && typeof assets.relief === "object") {
      for (const side of ["obverse", "reverse"]) {
        const relPath = assets.relief[side];
        if (!relPath) continue;
        const bytes = await this._fetchExampleBytes(relPath);
        const fname = String(relPath).split("/").pop() || `${side}.png`;
        const ext = this._extFromFilename(fname, "png");
        const isImg = ["png", "tif", "tiff", "jpg", "jpeg", "webp", "bmp"].includes(ext);
        reliefAssets[side] = {
          bytes,
          filename: project?.[side]?.source_filename || fname,
          source_type: project?.[side]?.source_type || (isImg ? "heightmap" : "mesh"),
          shared_two_sided: Boolean(project?.[side]?.shared_two_sided),
        };
      }
    }

    const overlayAssets = [];
    if (Array.isArray(assets.overlay_images)) {
      for (const ov of assets.overlay_images) {
        const relPath = ov?.path || ov?.file;
        if (!relPath) continue;
        const bytes = await this._fetchExampleBytes(relPath);
        overlayAssets.push({
          side: ov.side === "reverse" ? "reverse" : "obverse",
          layer_id: ov.layer_id || null,
          filename: ov.filename || String(relPath).split("/").pop() || "overlay.png",
          bytes,
        });
      }
    } else if (assets.overlay_images && typeof assets.overlay_images === "object") {
      for (const [key, relPath] of Object.entries(assets.overlay_images)) {
        if (!relPath) continue;
        const idx = key.indexOf(":");
        const side = (idx >= 0 ? key.slice(0, idx) : key) === "reverse" ? "reverse" : "obverse";
        const layerId = idx >= 0 ? key.slice(idx + 1) || null : null;
        const bytes = await this._fetchExampleBytes(relPath);
        overlayAssets.push({
          side,
          layer_id: layerId,
          filename: String(relPath).split("/").pop() || `${side}_overlay.png`,
          bytes,
        });
      }
    }

    const anisoImageBAssets = {};
    const anisoOpAssets = [];
    if (assets.aniso_images && typeof assets.aniso_images === "object") {
      for (const [key, relPath] of Object.entries(assets.aniso_images)) {
        if (!relPath) continue;
        const idx = key.indexOf(":");
        const side = (idx >= 0 ? key.slice(0, idx) : key) === "reverse" ? "reverse" : "obverse";
        const sub = idx >= 0 ? key.slice(idx + 1) : "image_b";
        const bytes = await this._fetchExampleBytes(relPath);
        const filename = String(relPath).split("/").pop() || `${side}_${sub}.png`;
        if (sub === "image_b") {
          anisoImageBAssets[side] = { bytes, filename };
        } else if (sub) {
          anisoOpAssets.push({ side, op_id: sub, bytes, filename });
        }
      }
    }

    return { project, reliefAssets, overlayAssets, anisoImageBAssets, anisoOpAssets };
  }

  async _storeBundleAssetsToProject(projectId, { reliefAssets = {}, overlayAssets = [], anisoImageBAssets = {} } = {}) {
    const assetMeta = { obverse: null, reverse: null };
    for (const side of ["obverse", "reverse"]) {
      const a = reliefAssets[side];
      if (a && a.bytes && a.bytes.byteLength > 0) {
        await this._writeRawAssetKey(this._projAssetKey(projectId, side), a.bytes);
        assetMeta[side] = {
          filename: a.filename,
          source_type: a.source_type,
          shared_two_sided: Boolean(a.shared_two_sided),
          size: a.bytes.byteLength,
        };
      }
    }
    const overlayKeys = [];
    for (const ov of overlayAssets) {
      if (!ov?.bytes?.byteLength) continue;
      try {
        const decoded = await this._decodeOverlayImageToGrayscale(new Blob([ov.bytes]));
        const k = ov.layer_id ? `overlay_${ov.side}_${ov.layer_id}` : `overlay_${ov.side}`;
        await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(projectId, k), {
          filename: ov.filename,
          width: decoded.width,
          height: decoded.height,
          data: decoded.data,
          thumbnail_data_url: decoded.thumbnail_data_url,
          raw_bytes: ov.bytes,
        });
        overlayKeys.push({ side: ov.side, layer_id: ov.layer_id || null });
      } catch (_) {
        // ignore decode failure in non-DOM envs
      }
    }
    for (const side of ["obverse", "reverse"]) {
      const bItem = anisoImageBAssets?.[side];
      if (!bItem?.bytes?.byteLength) continue;
      try {
        const decoded = await this._decodeOverlayImageToGrayscale(new Blob([bItem.bytes]));
        await this._writeRawAssetKey(this._projAssetKey(projectId, `aniso_b_${side}`), bItem.bytes);
        await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(projectId, `aniso_b_${side}:meta`), {
          filename: bItem.filename || `${side}_aniso_b.png`,
          width: decoded.width,
          height: decoded.height,
          data: decoded.data,
          thumbnail_data_url: decoded.thumbnail_data_url,
        });
      } catch (_) {
        // ignore decode failure in non-DOM envs
      }
    }
    return {
      asset_meta: assetMeta,
      has_obverse_asset: Boolean(assetMeta.obverse),
      has_reverse_asset: Boolean(assetMeta.reverse),
      overlay_keys: overlayKeys,
    };
  }

  // ---- Project Library & Templates (IndexedDB + OPFS) ----
  async _ensureLibraryMigrated() {
    const existing = await this._idbGetAll(IDB_STORE_PROJECTS);
    if (existing.length > 0) return existing;
    const current = this._cachedProject || (await this._idbGet(IDB_STORE_KV, KV_PROJECT_KEY));
    if (!current || current.is_example) return [];
    const now = new Date().toISOString();
    const id = current.project_id || generateProjectId(current.name || "Brass Medallion Coin");
    const migrated = deepCloneJson(current);
    migrated.project_id = id;
    migrated.folder = normalizeFolderPath(migrated.folder || "");
    migrated.is_template = Boolean(migrated.is_template);
    migrated.is_example = false;
    migrated.template_description = String(migrated.template_description || "");
    await this._snapshotActiveAssetsToProject(id, migrated);
    const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
    const obvBytes = await this._readAssetBytes("obverse");
    const revBytes = await this._readAssetBytes("reverse");
    const overlays = await this._collectActiveOverlayRecords(migrated);
    const rec = {
      id,
      name: migrated.name || "Untitled Coin",
      folder: migrated.folder,
      is_template: migrated.is_template,
      is_example: false,
      template_description: migrated.template_description,
      created_at: now,
      updated_at: now,
      blank_diameter_mm: Number(migrated.blank?.diameter ?? 40.0),
      has_obverse_asset: Boolean(obvBytes && obvBytes.byteLength > 0),
      has_reverse_asset: Boolean(revBytes && revBytes.byteLength > 0),
      project: migrated,
      asset_meta: {
        obverse: obvBytes?.byteLength ? allMeta.obverse || null : null,
        reverse: revBytes?.byteLength ? allMeta.reverse || null : null,
      },
      overlay_keys: overlays.map((o) => ({ side: o.side, layer_id: o.layerId || null })),
    };
    await this._idbPutRecord(IDB_STORE_PROJECTS, rec);
    await this._idbPut(IDB_STORE_KV, KV_PROJECT_KEY, migrated);
    await this._idbPut(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY, id);
    this._cachedProject = migrated;
    return [rec];
  }

  _projAssetKey(projectId, key) {
    return `proj_${projectId}_${key}`;
  }

  async _snapshotActiveAssetsToProject(projectId, project, prevRecord = null) {
    // Delete old overlay keys if replacing
    if (prevRecord && Array.isArray(prevRecord.overlay_keys)) {
      for (const ok of prevRecord.overlay_keys) {
        const k = ok.layer_id ? `overlay_${ok.side}_${ok.layer_id}` : `overlay_${ok.side}`;
        await this._idbDelete(IDB_STORE_ASSETS, this._projAssetKey(projectId, k)).catch(() => {});
      }
    }
    const obvBytes = await this._readAssetBytes("obverse");
    if (obvBytes && obvBytes.byteLength > 0) {
      await this._writeRawAssetKey(this._projAssetKey(projectId, "obverse"), obvBytes);
    } else {
      await this._deleteRawAssetKey(this._projAssetKey(projectId, "obverse"));
    }
    const revBytes = await this._readAssetBytes("reverse");
    if (revBytes && revBytes.byteLength > 0) {
      await this._writeRawAssetKey(this._projAssetKey(projectId, "reverse"), revBytes);
    } else {
      await this._deleteRawAssetKey(this._projAssetKey(projectId, "reverse"));
    }
    const overlays = await this._collectActiveOverlayRecords(project);
    const savedOverlayKeys = [];
    for (const ov of overlays) {
      const k = ov.layerId ? `overlay_${ov.side}_${ov.layerId}` : `overlay_${ov.side}`;
      await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(projectId, k), ov.rec);
      savedOverlayKeys.push({ side: ov.side, layer_id: ov.layerId || null });
    }
    for (const side of ["obverse", "reverse"]) {
      const bKey = this._anisoImageBIdbKey(side);
      const bBytes = await this._readRawAssetKey(bKey).catch(() => null);
      const bMeta = await this._idbGet(IDB_STORE_ASSETS, `${bKey}:meta`).catch(() => null);
      if (bBytes && bBytes.byteLength > 0) {
        await this._writeRawAssetKey(this._projAssetKey(projectId, `aniso_b_${side}`), bBytes);
      } else {
        await this._deleteRawAssetKey(this._projAssetKey(projectId, `aniso_b_${side}`));
      }
      if (bMeta) {
        await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(projectId, `aniso_b_${side}:meta`), bMeta);
      } else {
        await this._idbDelete(IDB_STORE_ASSETS, this._projAssetKey(projectId, `aniso_b_${side}:meta`)).catch(() => {});
      }
    }
    return {
      has_obverse_asset: Boolean(obvBytes && obvBytes.byteLength > 0),
      has_reverse_asset: Boolean(revBytes && revBytes.byteLength > 0),
      overlay_keys: savedOverlayKeys,
    };
  }

  async _deleteProjectAssets(projectId, record = null) {
    await this._deleteRawAssetKey(this._projAssetKey(projectId, "obverse"));
    await this._deleteRawAssetKey(this._projAssetKey(projectId, "reverse"));
    for (const side of ["obverse", "reverse"]) {
      await this._deleteRawAssetKey(this._projAssetKey(projectId, `aniso_b_${side}`));
      await this._idbDelete(IDB_STORE_ASSETS, this._projAssetKey(projectId, `aniso_b_${side}:meta`)).catch(() => {});
    }
    if (record && Array.isArray(record.overlay_keys)) {
      for (const ok of record.overlay_keys) {
        const k = ok.layer_id ? `overlay_${ok.side}_${ok.layer_id}` : `overlay_${ok.side}`;
        await this._idbDelete(IDB_STORE_ASSETS, this._projAssetKey(projectId, k)).catch(() => {});
      }
    }
  }

  async _copyProjectAssets(srcId, dstId, srcRecord) {
    const obvBytes = await this._readRawAssetKey(this._projAssetKey(srcId, "obverse"));
    if (obvBytes && obvBytes.byteLength > 0) {
      await this._writeRawAssetKey(this._projAssetKey(dstId, "obverse"), obvBytes);
    }
    const revBytes = await this._readRawAssetKey(this._projAssetKey(srcId, "reverse"));
    if (revBytes && revBytes.byteLength > 0) {
      await this._writeRawAssetKey(this._projAssetKey(dstId, "reverse"), revBytes);
    }
    for (const side of ["obverse", "reverse"]) {
      const bBytes = await this._readRawAssetKey(this._projAssetKey(srcId, `aniso_b_${side}`)).catch(() => null);
      if (bBytes && bBytes.byteLength > 0) {
        await this._writeRawAssetKey(this._projAssetKey(dstId, `aniso_b_${side}`), bBytes);
      }
      const bMeta = await this._idbGet(IDB_STORE_ASSETS, this._projAssetKey(srcId, `aniso_b_${side}:meta`)).catch(() => null);
      if (bMeta) {
        await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(dstId, `aniso_b_${side}:meta`), bMeta);
      }
    }
    const copiedOverlayKeys = [];
    if (srcRecord && Array.isArray(srcRecord.overlay_keys)) {
      for (const ok of srcRecord.overlay_keys) {
        const k = ok.layer_id ? `overlay_${ok.side}_${ok.layer_id}` : `overlay_${ok.side}`;
        const rec = await this._idbGet(IDB_STORE_ASSETS, this._projAssetKey(srcId, k)).catch(() => null);
        if (rec) {
          await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(dstId, k), rec);
          copiedOverlayKeys.push({ side: ok.side, layer_id: ok.layer_id || null });
        }
      }
    }
    return {
      has_obverse_asset: Boolean(obvBytes && obvBytes.byteLength > 0),
      has_reverse_asset: Boolean(revBytes && revBytes.byteLength > 0),
      overlay_keys: copiedOverlayKeys,
    };
  }

  async listProjects() {
    const records = await this._ensureLibraryMigrated();
    const activeId = (await this._idbGet(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY)) || null;
    const userSummaries = records
      .map(summarizeProjectMeta)
      .sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
    const userIds = new Set(userSummaries.map((p) => p.id));
    const examples = await this._loadExamplesManifest();
    const exampleSummaries = examples
      .filter((e) => !userIds.has(e.id))
      .map((e) => summarizeProjectMeta(e));
    const projects = [...userSummaries, ...exampleSummaries];
    const folders = collectSortedFolders(projects);
    return { projects, folders, active_project_id: activeId };
  }

  async saveProjectToLibrary(
    project,
    {
      projectId = null,
      saveAs = false,
      name = null,
      isTemplate = null,
      templateDescription = null,
      folder = null,
      setActive = true,
    } = {}
  ) {
    await this._ensureLibraryMigrated();
    const now = new Date().toISOString();
    const cloned = deepCloneJson(project);
    const effectiveName = (name && String(name).trim()) || cloned.name || "Untitled Coin";
    cloned.name = effectiveName;

    let targetId = saveAs ? null : projectId || cloned.project_id || null;
    if (!saveAs && (cloned.is_example || (targetId && (await this._findExampleEntry(targetId))))) {
      throw new Error("Built-in showcase examples are read-only. Use Save As to save an editable copy.");
    }
    let existing = targetId ? await this._idbGet(IDB_STORE_PROJECTS, targetId) : null;
    if (!targetId) {
      targetId = generateProjectId(effectiveName);
    }

    cloned.project_id = targetId;
    cloned.is_example = false;
    if (isTemplate !== null && isTemplate !== undefined) {
      cloned.is_template = Boolean(isTemplate);
    } else if (existing) {
      cloned.is_template = Boolean(existing.is_template);
    } else if (saveAs) {
      cloned.is_template = false;
    } else {
      cloned.is_template = Boolean(cloned.is_template);
    }
    if (templateDescription !== null && templateDescription !== undefined) {
      cloned.template_description = String(templateDescription);
    } else if (existing && cloned.template_description === undefined) {
      cloned.template_description = String(existing.template_description || "");
    } else {
      cloned.template_description = String(cloned.template_description || "");
    }
    if (folder !== null && folder !== undefined) {
      cloned.folder = normalizeFolderPath(folder);
    } else if (existing) {
      cloned.folder = normalizeFolderPath(existing.folder ?? cloned.folder ?? "");
    } else {
      cloned.folder = normalizeFolderPath(cloned.folder || "");
    }

    const snap = await this._snapshotActiveAssetsToProject(targetId, cloned, existing);
    const allMeta = (await this._idbGet(IDB_STORE_KV, KV_ASSET_META_KEY)) || {};
    const rec = {
      id: targetId,
      name: effectiveName,
      folder: cloned.folder,
      is_template: cloned.is_template,
      is_example: false,
      template_description: cloned.template_description,
      created_at: existing?.created_at || now,
      updated_at: now,
      blank_diameter_mm: Number(cloned.blank?.diameter ?? 40.0),
      has_obverse_asset: snap.has_obverse_asset,
      has_reverse_asset: snap.has_reverse_asset,
      project: cloned,
      asset_meta: {
        obverse: snap.has_obverse_asset ? allMeta.obverse || null : null,
        reverse: snap.has_reverse_asset ? allMeta.reverse || null : null,
      },
      overlay_keys: snap.overlay_keys,
    };

    await this._idbPutRecord(IDB_STORE_PROJECTS, rec);
    let activeId = (await this._idbGet(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY)) || null;
    if (setActive !== false) {
      activeId = targetId;
      await this._idbPut(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY, targetId);
      await this.saveProject(cloned);
    }

    return {
      project: cloned,
      meta: summarizeProjectMeta(rec),
      active_project_id: activeId,
    };
  }

  async createNewProject({ name = "Untitled Coin", templateId = null, includeAssets = true, folder = "" } = {}) {
    await this._ensureLibraryMigrated();
    const now = new Date().toISOString();
    const cleanName = String(name || "Untitled Coin").trim() || "Untitled Coin";
    const normFolder = normalizeFolderPath(folder);
    const newId = generateProjectId(cleanName);
    let proj;
    let assetMeta = { obverse: null, reverse: null };
    let copySnap = { has_obverse_asset: false, has_reverse_asset: false, overlay_keys: [] };

    if (templateId) {
      const tplRec = await this._idbGet(IDB_STORE_PROJECTS, templateId);
      const exampleEntry = !tplRec ? await this._findExampleEntry(templateId) : null;
      if (!tplRec && !exampleEntry) {
        throw new Error(`Template "${templateId}" not found.`);
      }
      if (exampleEntry) {
        const bundle = await this._fetchExampleBundle(exampleEntry);
        proj = deepCloneJson(bundle.project);
        proj.name = cleanName;
        proj.project_id = newId;
        proj.folder = normFolder;
        proj.is_example = false;
        proj.is_template = false;
        proj.template_description = "";
        if (includeAssets !== false) {
          const stored = await this._storeBundleAssetsToProject(newId, bundle);
          assetMeta = stored.asset_meta;
          copySnap = {
            has_obverse_asset: stored.has_obverse_asset,
            has_reverse_asset: stored.has_reverse_asset,
            overlay_keys: stored.overlay_keys,
          };
        } else {
          for (const side of ["obverse", "reverse"]) {
            const s = proj[side];
            if (!s) continue;
            if (s.source_type === "mesh" || s.source_type === "heightmap") {
              s.source_type = "procedural";
              s.source_filename = null;
              s.shared_two_sided = false;
              s.mesh_info = null;
            }
            s.aniso_image_b_filename = null;
            s.func_overlay_image_filename = null;
            if (Array.isArray(s.func_overlays)) {
              for (const layer of s.func_overlays) {
                if (layer && (layer.source_type === "image" || layer.source_type === "text")) {
                  layer.image_filename = null;
                }
              }
            }
          }
        }
      } else {
        proj = deepCloneJson(tplRec.project);
        proj.name = cleanName;
        proj.project_id = newId;
        proj.folder = normFolder;
        proj.is_example = false;
        proj.is_template = false;
        proj.template_description = "";

        if (includeAssets !== false) {
          copySnap = await this._copyProjectAssets(templateId, newId, tplRec);
          assetMeta = deepCloneJson(tplRec.asset_meta || { obverse: null, reverse: null });
        } else {
          for (const side of ["obverse", "reverse"]) {
            const s = proj[side];
            if (!s) continue;
            if (s.source_type === "mesh" || s.source_type === "heightmap") {
              s.source_type = "procedural";
              s.source_filename = null;
              s.shared_two_sided = false;
              s.mesh_info = null;
            }
            s.aniso_image_b_filename = null;
            s.func_overlay_image_filename = null;
            if (Array.isArray(s.func_overlays)) {
              for (const layer of s.func_overlays) {
                if (layer && layer.source_type === "image") {
                  layer.image_filename = null;
                }
              }
            }
          }
        }
      }
    } else {
      try {
        proj = await this._callWorker("default-project");
      } catch (_) {
        proj = buildFallbackDefaultProject();
      }
      const savedTools = await this._idbGet(IDB_STORE_KV, KV_TOOLS_KEY);
      if (Array.isArray(savedTools) && savedTools.length > 0) {
        proj.tools = savedTools;
      }
      proj.name = cleanName;
      proj.project_id = newId;
      proj.folder = normFolder;
      proj.is_example = false;
      proj.is_template = false;
      proj.template_description = "";
    }

    const rec = {
      id: newId,
      name: cleanName,
      folder: normFolder,
      is_template: false,
      is_example: false,
      template_description: "",
      created_at: now,
      updated_at: now,
      blank_diameter_mm: Number(proj.blank?.diameter ?? 40.0),
      has_obverse_asset: copySnap.has_obverse_asset,
      has_reverse_asset: copySnap.has_reverse_asset,
      project: proj,
      asset_meta: assetMeta,
      overlay_keys: copySnap.overlay_keys,
    };
    await this._idbPutRecord(IDB_STORE_PROJECTS, rec);
    return this.openProject(newId);
  }

  async openProject(projectId) {
    await this._ensureLibraryMigrated();
    const rec = await this._idbGet(IDB_STORE_PROJECTS, projectId);
    if (!rec) {
      const exampleEntry = await this._findExampleEntry(projectId);
      if (!exampleEntry) {
        throw new Error(`Project "${projectId}" not found.`);
      }
      const bundle = await this._fetchExampleBundle(exampleEntry);
      const proj = bundle.project;
      const savedTools = await this._idbGet(IDB_STORE_KV, KV_TOOLS_KEY);
      if (Array.isArray(savedTools) && savedTools.length > 0 && (!Array.isArray(proj.tools) || proj.tools.length === 0)) {
        proj.tools = savedTools;
      }
      await this._applyWorkspaceAssets(proj, {
        reliefAssets: bundle.reliefAssets,
        overlayAssets: bundle.overlayAssets,
        anisoImageBAssets: bundle.anisoImageBAssets,
        anisoOpAssets: bundle.anisoOpAssets,
        clearMissing: true,
      });
      await this._idbPut(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY, exampleEntry.id);
      this._cachedProject = proj;
      await this._idbPut(IDB_STORE_KV, KV_PROJECT_KEY, proj);
      return {
        ok: true,
        project: proj,
        meta: summarizeProjectMeta(exampleEntry),
        asset_status: await this.getAssetStatus(),
        active_project_id: exampleEntry.id,
      };
    }

    const proj = deepCloneJson(rec.project);
    proj.project_id = rec.id;
    proj.name = rec.name || proj.name;
    proj.folder = normalizeFolderPath(rec.folder ?? proj.folder ?? "");
    proj.is_example = false;
    proj.is_template = Boolean(rec.is_template);
    proj.template_description = String(rec.template_description || "");

    const savedTools = await this._idbGet(IDB_STORE_KV, KV_TOOLS_KEY);
    if (Array.isArray(savedTools) && savedTools.length > 0 && (!Array.isArray(proj.tools) || proj.tools.length === 0)) {
      proj.tools = savedTools;
    }

    const reliefAssets = {};
    for (const side of ["obverse", "reverse"]) {
      const bytes = await this._readRawAssetKey(this._projAssetKey(rec.id, side));
      if (bytes && bytes.byteLength > 0) {
        const m = rec.asset_meta?.[side] || {};
        reliefAssets[side] = {
          bytes,
          filename: m.filename || proj?.[side]?.source_filename || `${side}.stl`,
          source_type: m.source_type || proj?.[side]?.source_type || "mesh",
          shared_two_sided: Boolean(m.shared_two_sided ?? proj?.[side]?.shared_two_sided),
        };
      }
    }

    const overlayAssets = [];
    if (Array.isArray(rec.overlay_keys)) {
      for (const ok of rec.overlay_keys) {
        const k = ok.layer_id ? `overlay_${ok.side}_${ok.layer_id}` : `overlay_${ok.side}`;
        const ovRec = await this._idbGet(IDB_STORE_ASSETS, this._projAssetKey(rec.id, k)).catch(() => null);
        if (ovRec) {
          overlayAssets.push({ side: ok.side, layer_id: ok.layer_id || null, rec: ovRec });
        }
      }
    }

    const anisoImageBAssets = {};
    for (const side of ["obverse", "reverse"]) {
      const bBytes = await this._readRawAssetKey(this._projAssetKey(rec.id, `aniso_b_${side}`)).catch(() => null);
      const bMeta = await this._idbGet(IDB_STORE_ASSETS, this._projAssetKey(rec.id, `aniso_b_${side}:meta`)).catch(() => null);
      if (bMeta || (bBytes && bBytes.byteLength > 0)) {
        anisoImageBAssets[side] = {
          bytes: bBytes,
          meta: bMeta,
          filename: bMeta?.filename || proj?.[side]?.aniso_image_b_filename || `${side}_aniso_b.png`,
        };
      }
    }

    await this._applyWorkspaceAssets(proj, { reliefAssets, overlayAssets, anisoImageBAssets, clearMissing: true });
    await this._idbPut(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY, rec.id);
    await this.saveProject(proj);

    return {
      ok: true,
      project: proj,
      meta: summarizeProjectMeta(rec),
      asset_status: await this.getAssetStatus(),
      active_project_id: rec.id,
    };
  }

  async updateProjectMeta(projectId, { name, isTemplate, templateDescription, folder } = {}) {
    await this._ensureLibraryMigrated();
    if (await this._findExampleEntry(projectId)) {
      throw new Error("Built-in showcase examples are read-only.");
    }
    const rec = await this._idbGet(IDB_STORE_PROJECTS, projectId);
    if (!rec) {
      throw new Error(`Project "${projectId}" not found.`);
    }
    if (name !== undefined) {
      const clean = String(name).trim() || rec.name;
      rec.name = clean;
      if (rec.project) rec.project.name = clean;
    }
    if (isTemplate !== undefined) {
      rec.is_template = Boolean(isTemplate);
      if (rec.project) rec.project.is_template = rec.is_template;
    }
    if (templateDescription !== undefined) {
      rec.template_description = String(templateDescription);
      if (rec.project) rec.project.template_description = rec.template_description;
    }
    if (folder !== undefined) {
      rec.folder = normalizeFolderPath(folder);
      if (rec.project) rec.project.folder = rec.folder;
    }
    rec.updated_at = new Date().toISOString();
    await this._idbPutRecord(IDB_STORE_PROJECTS, rec);

    const activeId = await this._idbGet(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY);
    if (activeId === projectId && this._cachedProject) {
      this._cachedProject.name = rec.name;
      this._cachedProject.is_template = rec.is_template;
      this._cachedProject.template_description = rec.template_description;
      this._cachedProject.folder = normalizeFolderPath(rec.folder || "");
      await this._idbPut(IDB_STORE_KV, KV_PROJECT_KEY, this._cachedProject);
    }

    return { meta: summarizeProjectMeta(rec), project: rec.project };
  }

  async duplicateProject(projectId, name = null, { folder = null } = {}) {
    await this._ensureLibraryMigrated();
    const src = await this._idbGet(IDB_STORE_PROJECTS, projectId);
    if (!src) {
      const exampleEntry = await this._findExampleEntry(projectId);
      if (!exampleEntry) {
        throw new Error(`Project "${projectId}" not found.`);
      }
      const bundle = await this._fetchExampleBundle(exampleEntry);
      const now = new Date().toISOString();
      const newName = (name && String(name).trim()) || exampleEntry.name;
      const newId = generateProjectId(newName);
      const targetFolder = folder !== null && folder !== undefined ? normalizeFolderPath(folder) : "";
      const cloned = deepCloneJson(bundle.project);
      cloned.project_id = newId;
      cloned.name = newName;
      cloned.folder = targetFolder;
      cloned.is_example = false;
      cloned.is_template = false;
      cloned.template_description = "";

      const stored = await this._storeBundleAssetsToProject(newId, bundle);
      const rec = {
        id: newId,
        name: newName,
        folder: targetFolder,
        is_template: false,
        is_example: false,
        template_description: "",
        created_at: now,
        updated_at: now,
        blank_diameter_mm: Number(cloned.blank?.diameter ?? 40.0),
        has_obverse_asset: stored.has_obverse_asset,
        has_reverse_asset: stored.has_reverse_asset,
        project: cloned,
        asset_meta: stored.asset_meta,
        overlay_keys: stored.overlay_keys,
      };
      await this._idbPutRecord(IDB_STORE_PROJECTS, rec);
      return { meta: summarizeProjectMeta(rec) };
    }
    const now = new Date().toISOString();
    const newName = (name && String(name).trim()) || src.name;
    const newId = generateProjectId(newName);
    const targetFolder =
      folder !== null && folder !== undefined
        ? normalizeFolderPath(folder)
        : normalizeFolderPath(src.folder ?? src.project?.folder ?? "");
    const cloned = deepCloneJson(src.project);
    cloned.project_id = newId;
    cloned.name = newName;
    cloned.folder = targetFolder;
    cloned.is_example = false;
    cloned.is_template = false;
    cloned.template_description = "";

    const snap = await this._copyProjectAssets(projectId, newId, src);
    const rec = {
      id: newId,
      name: newName,
      folder: targetFolder,
      is_template: false,
      is_example: false,
      template_description: "",
      created_at: now,
      updated_at: now,
      blank_diameter_mm: Number(cloned.blank?.diameter ?? 40.0),
      has_obverse_asset: snap.has_obverse_asset,
      has_reverse_asset: snap.has_reverse_asset,
      project: cloned,
      asset_meta: deepCloneJson(src.asset_meta || { obverse: null, reverse: null }),
      overlay_keys: snap.overlay_keys,
    };
    await this._idbPutRecord(IDB_STORE_PROJECTS, rec);
    return { meta: summarizeProjectMeta(rec) };
  }

  async deleteProject(projectId) {
    await this._ensureLibraryMigrated();
    if (await this._findExampleEntry(projectId)) {
      throw new Error("Built-in showcase examples cannot be deleted.");
    }
    const rec = await this._idbGet(IDB_STORE_PROJECTS, projectId);
    if (rec) {
      await this._deleteProjectAssets(projectId, rec);
      await this._idbDelete(IDB_STORE_PROJECTS, projectId);
    }
    let activeId = (await this._idbGet(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY)) || null;
    if (activeId === projectId) {
      activeId = null;
      await this._idbDelete(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY).catch(() => {});
    }
    return { deleted: Boolean(rec), active_project_id: activeId };
  }

  async importProjectToLibrary(file, { openAfter = true } = {}) {
    await this._ensureLibraryMigrated();
    const filename = file?.name || "project.coincam.json";
    const bytes = new Uint8Array(await file.arrayBuffer());
    const { project, reliefAssets, overlayAssets } = await this._parseProjectBundleBytes(bytes, filename);
    const now = new Date().toISOString();
    const cleanName = String(project?.name || filename.replace(/\.(coincam\.)?(json|zip)$/i, "") || "Imported Coin").trim();
    const newId = generateProjectId(cleanName);
    project.project_id = newId;
    project.name = cleanName;
    project.folder = normalizeFolderPath(project.folder || "");
    project.is_example = false;
    project.is_template = Boolean(project.is_template);
    project.template_description = String(project.template_description || "");

    const assetMeta = { obverse: null, reverse: null };
    for (const side of ["obverse", "reverse"]) {
      const a = reliefAssets[side];
      if (a && a.bytes && a.bytes.byteLength > 0) {
        await this._writeRawAssetKey(this._projAssetKey(newId, side), a.bytes);
        assetMeta[side] = {
          filename: a.filename,
          source_type: a.source_type,
          shared_two_sided: Boolean(a.shared_two_sided),
          size: a.bytes.byteLength,
        };
      }
    }

    const overlayKeys = [];
    for (const ov of overlayAssets) {
      try {
        const decoded = await this._decodeOverlayImageToGrayscale(new Blob([ov.bytes]));
        const k = ov.layer_id ? `overlay_${ov.side}_${ov.layer_id}` : `overlay_${ov.side}`;
        await this._idbPut(IDB_STORE_ASSETS, this._projAssetKey(newId, k), {
          filename: ov.filename,
          width: decoded.width,
          height: decoded.height,
          data: decoded.data,
          thumbnail_data_url: decoded.thumbnail_data_url,
          raw_bytes: ov.bytes,
        });
        overlayKeys.push({ side: ov.side, layer_id: ov.layer_id || null });
      } catch (_) {
        // ignore decode failure in non-DOM envs
      }
    }

    const rec = {
      id: newId,
      name: cleanName,
      folder: project.folder,
      is_template: project.is_template,
      is_example: false,
      template_description: project.template_description,
      created_at: now,
      updated_at: now,
      blank_diameter_mm: Number(project.blank?.diameter ?? 40.0),
      has_obverse_asset: Boolean(assetMeta.obverse),
      has_reverse_asset: Boolean(assetMeta.reverse),
      project,
      asset_meta: assetMeta,
      overlay_keys: overlayKeys,
    };
    await this._idbPutRecord(IDB_STORE_PROJECTS, rec);

    if (openAfter !== false) {
      return this.openProject(newId);
    }
    const activeId = (await this._idbGet(IDB_STORE_KV, KV_ACTIVE_PROJECT_ID_KEY)) || null;
    return {
      project,
      meta: summarizeProjectMeta(rec),
      asset_status: await this.getAssetStatus(),
      active_project_id: activeId,
    };
  }

  async exportLibraryBackup() {
    const records = await this._ensureLibraryMigrated();
    const { zipSync, strToU8 } = await loadFflate();
    const files = {};
    const index = [];

    for (const rec of records) {
      const meta = summarizeProjectMeta(rec);
      index.push(meta);
      const base = `projects/${rec.id}/`;
      files[`${base}meta.json`] = strToU8(JSON.stringify(meta, null, 2));

      const obvBytes = await this._readRawAssetKey(this._projAssetKey(rec.id, "obverse"));
      const revBytes = await this._readRawAssetKey(this._projAssetKey(rec.id, "reverse"));
      const overlays = [];
      if (Array.isArray(rec.overlay_keys)) {
        for (const ok of rec.overlay_keys) {
          const k = ok.layer_id ? `overlay_${ok.side}_${ok.layer_id}` : `overlay_${ok.side}`;
          const ovRec = await this._idbGet(IDB_STORE_ASSETS, this._projAssetKey(rec.id, k)).catch(() => null);
          if (ovRec) {
            overlays.push({ side: ok.side, layerId: ok.layer_id || null, rec: ovRec });
          }
        }
      }
      const subFiles = await this._buildProjectZipFiles(rec.project, {
        obvBytes,
        obvMeta: rec.asset_meta?.obverse,
        revBytes,
        revMeta: rec.asset_meta?.reverse,
        overlays,
      });
      for (const [k, v] of Object.entries(subFiles)) {
        files[`${base}${k}`] = v;
      }
    }

    files["library_manifest.json"] = strToU8(
      JSON.stringify({ version: 1, exported_at: new Date().toISOString(), projects: index }, null, 2)
    );
    const zipped = zipSync(files, { level: 6 });
    const stamp = new Date().toISOString().slice(0, 10);
    return {
      blob: new Blob([zipped], { type: "application/zip" }),
      filename: `coincam_library_${stamp}.zip`,
    };
  }

  async importLibraryBackup(file) {
    await this._ensureLibraryMigrated();
    const { unzipSync, zipSync, strFromU8 } = await loadFflate();
    const bytes = new Uint8Array(await file.arrayBuffer());
    const entries = unzipSync(bytes);
    const names = Object.keys(entries);

    // Group entries by projects/<id>/
    const byId = new Map();
    for (const name of names) {
      const match = name.match(/^projects\/([^/]+)\/(.+)$/);
      if (!match) continue;
      const [, pid, rel] = match;
      if (!byId.has(pid)) byId.set(pid, {});
      byId.get(pid)[rel] = entries[name];
    }

    let importedCount = 0;
    for (const [, subEntries] of byId.entries()) {
      if (!subEntries["project.json"]) continue;
      let meta = null;
      if (subEntries["meta.json"]) {
        try {
          meta = JSON.parse(strFromU8(subEntries["meta.json"]).replace(/^\uFEFF/, ""));
        } catch (_) {}
      }
      // Re-pack just this project's sub-entries and reuse importProjectToLibrary
      const subZip = zipSync(subEntries, { level: 0 });
      const subFile = {
        name: `${meta?.name || "imported"}.coincam.zip`,
        arrayBuffer: async () => subZip.buffer.slice(subZip.byteOffset, subZip.byteOffset + subZip.byteLength),
      };
      const res = await this.importProjectToLibrary(subFile, { openAfter: false });
      if (meta && res?.meta?.id) {
        await this.updateProjectMeta(res.meta.id, {
          name: meta.name,
          isTemplate: Boolean(meta.is_template),
          templateDescription: String(meta.template_description || ""),
          folder: normalizeFolderPath(meta.folder || ""),
        });
      }
      importedCount++;
    }

    const listed = await this.listProjects();
    return { imported_count: importedCount, projects: listed.projects };
  }

  // ---- Pure Compute (Worker) ----
  async previewRelief(project, side) {
    this._cachedProject = project;
    await this._ensureAssetsHydrated();
    return this._callWorker("preview-relief", { project, side });
  }

  async uploadRelief(file, side, preserveSettings = false) {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const filename = file?.name || "model.stl";
    const ext = filename.split(".").pop()?.toLowerCase() || "";
    const isImg = ["png", "tif", "tiff", "jpg", "jpeg", "webp", "bmp"].includes(ext);
    const sourceType = isImg ? "heightmap" : "mesh";

    if (side === "both") {
      await this._writeAssetBytes("obverse", bytes, {
        filename,
        source_type: sourceType,
        shared_two_sided: true,
      });
      await this._writeAssetBytes("reverse", bytes, {
        filename,
        source_type: sourceType,
        shared_two_sided: true,
      });
    } else {
      await this._writeAssetBytes(side, bytes, {
        filename,
        source_type: sourceType,
        shared_two_sided: false,
      });
    }
    this._assetsHydrated = true;

    const res = await this._callWorker("upload-relief", {
      project: this._cachedProject,
      side,
      filename,
      bytes,
      preserve_settings: Boolean(preserveSettings),
    });
    if (res?.project) {
      await this.saveProject(res.project);
    }
    return res;
  }

  async _decodeOverlayImageToGrayscale(file) {
    const MAX_DIM = 4096;
    let source = null;
    let cleanup = () => {};
    if (typeof createImageBitmap === "function") {
      source = await createImageBitmap(file);
      cleanup = () => {
        try {
          source.close?.();
        } catch (_) {}
      };
    } else if (typeof Image !== "undefined" && typeof URL !== "undefined" && URL.createObjectURL) {
      const url = URL.createObjectURL(file);
      cleanup = () => URL.revokeObjectURL(url);
      source = await new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("Failed to decode overlay image"));
        img.src = url;
      });
    } else {
      throw new Error("Image decoding is not supported in this environment");
    }
    try {
      const natW = Math.max(1, Number(source.width) || 1);
      const natH = Math.max(1, Number(source.height) || 1);
      const scale = Math.min(1, MAX_DIM / Math.max(natW, natH));
      const width = Math.max(1, Math.round(natW * scale));
      const height = Math.max(1, Math.round(natH * scale));
      if (typeof document === "undefined") {
        throw new Error("Canvas is not available for image decoding");
      }
      const cv = document.createElement("canvas");
      cv.width = width;
      cv.height = height;
      const ctx = cv.getContext("2d");
      ctx.drawImage(source, 0, 0, width, height);
      const rgba = ctx.getImageData(0, 0, width, height).data;
      // WASM set_overlay_image expects row 0 = bottom (-Y) to match decode_image_to_float_array
      const data = new Float32Array(width * height);
      for (let y = 0; y < height; y++) {
        const dstRow = (height - 1 - y) * width;
        const srcRow = y * width;
        for (let x = 0; x < width; x++) {
          const p = (srcRow + x) * 4;
          data[dstRow + x] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) / 255.0;
        }
      }

      // Build compact grayscale thumbnail (max 160px, row 0 = top +Y)
      const thumbScale = Math.min(1, 160 / Math.max(width, height));
      const tw = Math.max(1, Math.round(width * thumbScale));
      const th = Math.max(1, Math.round(height * thumbScale));
      const tcv = document.createElement("canvas");
      tcv.width = tw;
      tcv.height = th;
      const tctx = tcv.getContext("2d");
      const tImg = tctx.createImageData(tw, th);
      const td = tImg.data;
      for (let ty = 0; ty < th; ty++) {
        const sy = Math.min(height - 1, Math.floor((ty + 0.5) * (height / th)));
        const srcRow = (height - 1 - sy) * width;
        for (let tx = 0; tx < tw; tx++) {
          const sx = Math.min(width - 1, Math.floor((tx + 0.5) * (width / tw)));
          const g = Math.max(0, Math.min(255, Math.round(data[srcRow + sx] * 255)));
          const o = (ty * tw + tx) * 4;
          td[o] = g;
          td[o + 1] = g;
          td[o + 2] = g;
          td[o + 3] = 255;
        }
      }
      tctx.putImageData(tImg, 0, 0);
      const thumbnail_data_url = tcv.toDataURL("image/png");
      return { width, height, data, thumbnail_data_url };
    } finally {
      cleanup();
    }
  }

  _overlayImageIdbKey(sideKey, layerId = null) {
    return layerId ? `overlay_image_${sideKey}:${layerId}` : `overlay_image_${sideKey}`;
  }

  async uploadOverlayImage(side, file, layerId = null) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const filename = file?.name || `${sideKey}_overlay.png`;
    let rawBytes = null;
    try {
      if (file && typeof file.arrayBuffer === "function") {
        rawBytes = new Uint8Array(await file.arrayBuffer());
      }
    } catch (_) {
      rawBytes = null;
    }
    const decoded = await this._decodeOverlayImageToGrayscale(file);
    const idbKey = this._overlayImageIdbKey(sideKey, layerId);
    await this._idbPut(IDB_STORE_ASSETS, idbKey, {
      filename,
      width: decoded.width,
      height: decoded.height,
      data: decoded.data,
      thumbnail_data_url: decoded.thumbnail_data_url,
      raw_bytes: rawBytes,
    });
    await this._callWorker("set-overlay-image", {
      side: sideKey,
      layer_id: layerId || null,
      width: decoded.width,
      height: decoded.height,
      filename,
      data: decoded.data,
    });
    return {
      ok: true,
      side: sideKey,
      layer_id: layerId || null,
      filename,
      width: decoded.width,
      height: decoded.height,
      thumbnail_data_url: decoded.thumbnail_data_url,
    };
  }

  async clearOverlayImage(side, layerId = null) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const idbKey = this._overlayImageIdbKey(sideKey, layerId);
    await this._idbDelete(IDB_STORE_ASSETS, idbKey).catch(() => {});
    await this._callWorker("clear-overlay-image", { side: sideKey, layer_id: layerId || null });
    return { ok: true, side: sideKey, layer_id: layerId || null };
  }

  async getSystemFonts() {
    return { fonts: [] };
  }

  async uploadOverlayTextRaster(side, layerId, pngBlob, float32Array, width, height) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const lid = layerId ? String(layerId) : null;
    const filename = `${sideKey}_${lid || "text"}_text.png`;
    let rawBytes = null;
    try {
      if (pngBlob && typeof pngBlob.arrayBuffer === "function") {
        rawBytes = new Uint8Array(await pngBlob.arrayBuffer());
      }
    } catch (_) {
      rawBytes = null;
    }
    const w = Math.max(1, Math.round(Number(width) || 0));
    const h = Math.max(1, Math.round(Number(height) || 0));
    const data = float32Array instanceof Float32Array ? float32Array : new Float32Array(float32Array || 0);
    const idbKey = this._overlayImageIdbKey(sideKey, lid);
    await this._idbPut(IDB_STORE_ASSETS, idbKey, {
      filename,
      width: w,
      height: h,
      data,
      thumbnail_data_url: null,
      raw_bytes: rawBytes,
    });
    await this._callWorker("set-overlay-image", {
      side: sideKey,
      layer_id: lid,
      width: w,
      height: h,
      filename,
      data,
    });
    return {
      ok: true,
      side: sideKey,
      layer_id: lid,
      filename,
      width: w,
      height: h,
    };
  }

  async getOverlayImageThumbnail(side, layerId = null) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    let rec = await this._idbGet(IDB_STORE_ASSETS, this._overlayImageIdbKey(sideKey, layerId)).catch(() => null);
    if (!rec && layerId) {
      rec = await this._idbGet(IDB_STORE_ASSETS, this._overlayImageIdbKey(sideKey, null)).catch(() => null);
    }
    if (!rec) return null;
    return {
      filename: rec.filename || null,
      width: rec.width || 0,
      height: rec.height || 0,
      thumbnail_data_url: rec.thumbnail_data_url || null,
    };
  }

  async resetProcedural(side) {
    await this._deleteAssetBytes(side);
    const res = await this._callWorker("reset-procedural", {
      project: this._cachedProject,
      side,
    });
    if (res?.project) {
      await this.saveProject(res.project);
    }
    return res;
  }

  async generateToolpathsStream(req, onEvent, signal) {
    if (req?.project) this._cachedProject = req.project;
    await this._ensureAssetsHydrated();
    await this._callWorker("generate-toolpaths", req, {
      onEvent,
      signal,
      terminateOnAbort: true,
    });
  }

  async inspectNcImport(_file, _side) {
    throw new Error(
      "Importing .NC files into cached toolpaths requires the local CoinCAM Python server (not supported in standalone browser/WASM mode)."
    );
  }

  async getPathOptStatus(side) {
    return { side: String(side || "obverse"), pending_op_ids: [], optimized: {} };
  }

  async importNcStream(_file, _side, _onEvent, _signal, _opts) {
    throw new Error(
      "Importing .NC files into cached toolpaths requires the local CoinCAM Python server (not supported in standalone browser/WASM mode)."
    );
  }

  async exportGcode(req) {
    if (req?.project) this._cachedProject = req.project;
    return this._callWorker("export-gcode", req);
  }

  async exportAnisotropicSvg(side, { opId = null, includeOutline = true, project = null } = {}) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const proj = project || this._cachedProject || (await this.getProject());
    if (proj) this._cachedProject = proj;
    return this._callWorker("export-anisotropic-svg", {
      project: proj,
      side: sideKey,
      op_id: opId || null,
      include_outline: includeOutline !== false,
    });
  }

  async downloadGcode(req) {
    if (req?.project) this._cachedProject = req.project;
    const res = await this._callWorker("download-gcode", req);
    const bytes = res.bytes instanceof Uint8Array ? res.bytes : new Uint8Array(res.bytes || 0);
    return {
      blob: new Blob([bytes], { type: res.mimeType || "text/plain;charset=utf-8" }),
      filename: res.filename || `coincam_${req?.side || "obverse"}.nc`,
    };
  }

  // ---- Function-based heightmaps (WASM evaluator / WebGPU in worker) ----
  async funcCapabilities() {
    return this._callWorker("func-capabilities", {});
  }

  async funcCheck(req) {
    return this._callWorker("func-check", req);
  }

  async funcConvert(req) {
    return this._callWorker("func-convert", req);
  }

  async funcPreview(req) {
    if (req?.project) this._cachedProject = req.project;
    return this._callWorker("func-preview", req);
  }

  // ---- Parametric toolpath live 3D curve preview (WASM in worker) ----
  async parametricPreview(req) {
    if (req?.project) this._cachedProject = req.project;
    return this._callWorker("parametric-preview", req);
  }

  // ---- Anisotropic Appearance Fabrication (WASM in worker + OPFS/IDB) ----
  _anisoImageIdbKey(sideKey, opId) {
    return `aniso_image_${sideKey}:${String(opId || "default")}`;
  }

  _anisoImageBIdbKey(sideKey) {
    return `aniso_image_b_${sideKey}`;
  }

  async getAnisotropicField(side, opId = null, project = null) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    if (project) this._cachedProject = project;
    await this._ensureAssetsHydrated();
    return this._callWorker("compute-anisotropic-field", {
      project: this._cachedProject,
      side: sideKey,
      op_id: opId || null,
    });
  }

  async uploadAnisoImage(side, opId, file) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const filename = file?.name || `${sideKey}_${opId || "aniso"}.png`;
    let rawBytes = null;
    try {
      if (file && typeof file.arrayBuffer === "function") {
        rawBytes = new Uint8Array(await file.arrayBuffer());
      }
    } catch (_) {
      rawBytes = null;
    }
    const decoded = await this._decodeOverlayImageToGrayscale(file);
    const idbKey = this._anisoImageIdbKey(sideKey, opId);
    if (rawBytes && rawBytes.byteLength > 0) {
      await this._writeRawAssetKey(idbKey, rawBytes).catch(() => {});
    }
    await this._idbPut(IDB_STORE_ASSETS, `${idbKey}:meta`, {
      filename,
      width: decoded.width,
      height: decoded.height,
      data: decoded.data,
      thumbnail_data_url: decoded.thumbnail_data_url,
    });
    await this._callWorker("set-aniso-image", {
      side: sideKey,
      op_id: String(opId || ""),
      width: decoded.width,
      height: decoded.height,
      filename,
      data: decoded.data,
      bytes: rawBytes,
    });
    return {
      ok: true,
      side: sideKey,
      op_id: String(opId || ""),
      filename,
      width: decoded.width,
      height: decoded.height,
      thumbnail_data_url: decoded.thumbnail_data_url,
    };
  }

  async uploadAnisoImageB(side, file) {
    const sideKey = side === "reverse" ? "reverse" : "obverse";
    const filename = file?.name || `${sideKey}_aniso_b.png`;
    let rawBytes = null;
    try {
      if (file && typeof file.arrayBuffer === "function") {
        rawBytes = new Uint8Array(await file.arrayBuffer());
      }
    } catch (_) {
      rawBytes = null;
    }
    const decoded = await this._decodeOverlayImageToGrayscale(file);
    const idbKey = this._anisoImageBIdbKey(sideKey);
    if (rawBytes && rawBytes.byteLength > 0) {
      await this._writeRawAssetKey(idbKey, rawBytes).catch(() => {});
    }
    await this._idbPut(IDB_STORE_ASSETS, `${idbKey}:meta`, {
      filename,
      width: decoded.width,
      height: decoded.height,
      data: decoded.data,
      thumbnail_data_url: decoded.thumbnail_data_url,
    });
    await this._callWorker("set-aniso-image-b", {
      side: sideKey,
      width: decoded.width,
      height: decoded.height,
      filename,
      data: decoded.data,
      bytes: rawBytes,
    });
    return {
      ok: true,
      side: sideKey,
      filename,
      width: decoded.width,
      height: decoded.height,
      thumbnail_data_url: decoded.thumbnail_data_url,
    };
  }

  // ---- Auto-Leveling ----
  async previewAutoLevel(req) {
    return this._callWorker("preview-autolevel", req);
  }

  async probeGcode(req) {
    return this._callWorker("probe-gcode", req);
  }

  async parseProbeLog(req) {
    return this._callWorker("parse-probe-log", req);
  }

  // ---- Makera Z1 Direct Send (Requires Server Offload) ----
  async getZ1Status(monitorUrl = null) {
    const cleanUrl = monitorUrl ? String(monitorUrl).trim() : "";
    return {
      reachable: false,
      connected: false,
      state: "Offline",
      is_idle: false,
      badge: "Offline",
      z1_monitor_url: cleanUrl || "http://127.0.0.1:8421",
      raw: null,
      error: "Server Offload required (run local CoinCAM server to connect to Makera Z1)",
    };
  }

  async sendZ1Job(_payload) {
    throw new Error(
      "Sending jobs to Makera Z1 requires the local CoinCAM Python server (Server Offload mode)."
    );
  }

  async generateZCalibration(payload) {
    return generateZCalibrationGcodeClient(payload);
  }

  async sendZCalibrationToZ1(_payload) {
    throw new Error(
      "Sending jobs to Makera Z1 requires the local CoinCAM Python server (Server Offload mode)."
    );
  }
}

export function generateZCalibrationGcodeClient(req) {
  const project = req?.project || {};
  const side = req?.side === "reverse" ? "reverse" : "obverse";
  const sideSetup = side === "reverse" ? project.reverse || {} : project.obverse || {};
  const blank = project.blank || { diameter: 38.0, thickness: 3.0, safe_z: 3.0 };
  const post = project.post || { use_air_assist: false, spindle_warmup_sec: 0, return_g28_at_end: true };
  const al = project.autolevel || { mode: "none" };
  const opsCfg = side === "reverse" ? project.operations_reverse || [] : project.operations_obverse || [];
  const tools = Array.isArray(project.tools) ? project.tools : [];
  if (tools.length === 0) {
    throw new Error("Project has no tools defined.");
  }

  const toolMap = new Map(tools.map((t) => [t.id, t]));
  let tool = req?.tool_id ? toolMap.get(req.tool_id) : null;
  let matchedOp = null;
  if (tool) {
    matchedOp = opsCfg.find((o) => o && o.tool_id === tool.id) || null;
  } else {
    for (const op of opsCfg) {
      if (op && op.enabled && toolMap.has(op.tool_id)) {
        const strat = String(op.strategy || "").toLowerCase();
        if (strat.includes("finish") || strat.includes("face") || strat.includes("skim")) {
          tool = toolMap.get(op.tool_id);
          matchedOp = op;
          break;
        }
      }
    }
    if (!tool) {
      const firstOp = opsCfg.find((o) => o && o.enabled && toolMap.has(o.tool_id));
      if (firstOp) {
        tool = toolMap.get(firstOp.tool_id);
        matchedOp = firstOp;
      } else {
        tool = tools[0];
      }
    }
  }

  const faceDepth = Number(sideSetup.face_depth) || 0.0;
  const topOffset = Number(sideSetup.top_offset) || 0.0;
  const isProudRim = Boolean(sideSetup.add_coin_rim) && (Number(sideSetup.rim_width) || 0) > 0 && topOffset > 0;
  const refSurface = req?.ref_surface === "rim" ? "rim" : "flat_field";
  const refZNominal = refSurface === "rim" ? -faceDepth : isProudRim ? -(faceDepth + topOffset) : -faceDepth;
  const zeroAtRim = Boolean(req?.zero_at_post_facing_rim);
  const rimZShift = zeroAtRim && faceDepth > 0 ? faceDepth : 0.0;
  const refZ = Number((refZNominal + rimZShift).toFixed(6));

  const startOff = Math.max(-1.0, Math.min(2.0, Number(req?.start_offset_mm ?? 0.05)));
  const endOff = Math.max(-1.0, Math.min(2.0, Number(req?.end_offset_mm ?? -0.05)));
  const step = Math.max(0.001, Math.min(0.5, Number(req?.step_mm ?? 0.01)));
  const span = Math.abs(startOff - endOff);
  const nIntervals = Math.floor(span / step + 1e-9);
  if (nIntervals > 500) {
    throw new Error(
      `Z-Skim Calibration step count (${nIntervals + 1}) exceeds maximum of 501 steps. Narrow the offset range or increase step_mm.`
    );
  }
  const dir = startOff >= endOff ? -1.0 : 1.0;
  const offsets = [];
  for (let i = 0; i <= nIntervals; i++) {
    offsets.push(Number((startOff + dir * i * step).toFixed(6)));
  }
  if (Math.abs(offsets[offsets.length - 1] - endOff) > 1e-6) {
    offsets.push(Number(endOff.toFixed(6)));
  }
  const steps = offsets.map((off, idx) => ({
    index: idx + 1,
    offset_mm: off,
    z_mm: Number((refZ + off).toFixed(6)),
  }));

  const patchX = Number(req?.patch_x_mm) || 0.0;
  const patchY = Number(req?.patch_y_mm) || 0.0;
  const patchDiam = Math.max(1.0, Math.min(15.0, Number(req?.patch_diameter_mm ?? 4.0)));
  const patchR = 0.5 * patchDiam;
  const pauseMode = req?.pause_mode === "dwell" ? "dwell" : "m0";
  const skipM6 = Boolean(req?.skip_tool_change);

  const ttype = String(tool.tool_type || "").toLowerCase();
  const isDiamondDrag = ttype === "diamond_drag";
  const rpm = isDiamondDrag ? 0 : Math.max(0, Math.round(Number(matchedOp?.rpm ?? tool.default_rpm ?? 16000)));
  const feedXY = Number(matchedOp?.feed_xy ?? tool.default_feed_xy ?? 240.0) || 240.0;
  const feedZ = Number(matchedOp?.feed_z ?? tool.default_feed_z ?? 80.0) || 80.0;
  const effToolD = Math.max(
    0.05,
    (ttype === "v_engrave" || ttype === "tapered_ball" || isDiamondDrag) && Number(tool.tip_diameter) > 0
      ? Number(tool.tip_diameter)
      : Number(tool.diameter) || 1.0
  );
  const stepover =
    matchedOp && Number(matchedOp.stepover) > 0
      ? Math.min(Number(matchedOp.stepover), Math.max(0.05, 0.5 * effToolD))
      : Math.max(0.05, Math.min(0.45 * effToolD, 0.5));

  const maxCenterR = Math.max(0.0, patchR - 0.5 * effToolD);
  const effectiveSafeZ = Math.max(0.5, (Number(blank.safe_z) || 3.0) + rimZShift);

  const spiralPts = [];
  if (maxCenterR < 0.05) {
    const tinyR = Math.min(0.05, 0.25 * patchR);
    const segs = 16;
    for (let k = 0; k <= segs; k++) {
      const ang = (2.0 * Math.PI * k) / segs;
      spiralPts.push([patchX + tinyR * Math.cos(ang), patchY + tinyR * Math.sin(ang)]);
    }
  } else {
    const nTurns = Math.max(1.0, maxCenterR / Math.max(0.02, stepover));
    const thetaEnd = 2.0 * Math.PI * nTurns;
    const totalSegs = Math.max(24, Math.ceil(nTurns * 24));
    for (let k = 1; k <= totalSegs; k++) {
      const t = k / totalSegs;
      const theta = t * thetaEnd;
      const r = t * maxCenterR;
      spiralPts.push([patchX + r * Math.cos(theta), patchY + r * Math.sin(theta)]);
    }
    const ringSegs = 32;
    for (let k = 1; k <= ringSegs; k++) {
      const ang = thetaEnd + (2.0 * Math.PI * k) / ringSegs;
      spiralPts.push([patchX + maxCenterR * Math.cos(ang), patchY + maxCenterR * Math.sin(ang)]);
    }
  }

  const fmtSigned = (v, d = 4) => `${v >= 0 ? "+" : ""}${v.toFixed(d)}`;
  const tNum = Number(tool.tool_number) || 1;
  const cleanToolName = String(tool.name || `T${tNum}`).replace(/[\r\n|]/g, " ").trim();
  const projName = String(project.name || "CoinCAM").replace(/[\r\n]/g, " ").trim();
  const slug = projName.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "coin_job";

  const lines = [
    `; Program  : ${projName} - ${side.toUpperCase()} Z-Skim Calibration`,
    "; Generator: CoinCAM for Makera Z1 - Z-Skim Calibration Pass (Web Mode)",
    `; Blank    : Circular D=${(Number(blank.diameter) || 38).toFixed(2)}mm, Thickness=${(Number(blank.thickness) || 3).toFixed(2)}mm`,
    `; Tool Req : T${tNum}: ${cleanToolName} (D=${tool.diameter}mm)`,
    `; Patch    : Center=(${patchX.toFixed(3)}, ${patchY.toFixed(3)})mm, D=${patchDiam.toFixed(2)}mm, Ref=${refSurface} (Z=${refZ.toFixed(4)}mm)`,
    `; Steps    : ${steps.length} steps (${fmtSigned(steps[0].offset_mm)} -> ${fmtSigned(steps[steps.length - 1].offset_mm)}mm by ${step.toFixed(4)}mm), Pause=${pauseMode.toUpperCase()}`,
    "",
    "G90 G21 G54",
  ];
  if (String(al.mode || "none").toLowerCase() === "none") {
    lines.push("M370 ; Clear active bed-leveling mesh");
  }
  lines.push(";@MKR|TOOLPATH_START|toolpath_number=1");
  lines.push("");
  lines.push(`; T${tNum}-${cleanToolName}`);
  lines.push("; Operation: Z-Skim Calibration");
  lines.push("");
  if (skipM6) {
    lines.push("; M6 SKIPPED (Tool already loaded & Z-calibrated)");
  } else {
    lines.push(`T${tNum} M6`);
  }
  if (post.use_air_assist) {
    lines.push("M7");
  }
  lines.push("G53 G0 Z-1.0000");
  lines.push(`G0 X${patchX.toFixed(4)} Y${patchY.toFixed(4)}`);
  if (isDiamondDrag || rpm <= 0) {
    lines.push("M5 ; Spindle OFF (Diamond Drag Bit)");
  } else {
    lines.push(`S${rpm} M3`);
    if (Number(post.spindle_warmup_sec) > 0.05) {
      lines.push(`G4 P${Number(post.spindle_warmup_sec).toFixed(1)}`);
    }
  }
  const highZ = Math.max(15.0, effectiveSafeZ);
  if (highZ > effectiveSafeZ + 1e-4) {
    lines.push(`G0 Z${highZ.toFixed(4)}`);
  }
  lines.push(`G0 Z${effectiveSafeZ.toFixed(4)}`);

  for (const st of steps) {
    lines.push("");
    lines.push(
      `; === CALIBRATION STEP ${st.index}/${steps.length}: offset = ${fmtSigned(st.offset_mm)} mm (Z = ${st.z_mm.toFixed(4)} mm) ===`
    );
    lines.push(`G0 X${patchX.toFixed(4)} Y${patchY.toFixed(4)}`);
    lines.push(`G1 Z${st.z_mm.toFixed(4)} F${feedZ.toFixed(1)}`);
    spiralPts.forEach(([sx, sy], idx) => {
      lines.push(
        idx === 0
          ? `G1 X${sx.toFixed(4)} Y${sy.toFixed(4)} F${feedXY.toFixed(1)}`
          : `G1 X${sx.toFixed(4)} Y${sy.toFixed(4)}`
      );
    });
    lines.push(`G0 Z${effectiveSafeZ.toFixed(4)}`);
    if (pauseMode === "dwell") {
      lines.push(`G4 P5 ; Dwell 5s to inspect patch (offset ${fmtSigned(st.offset_mm)}mm)`);
    } else {
      lines.push(`M0 ; Inspect patch (offset ${fmtSigned(st.offset_mm)}mm) — Resume for next step or Stop`);
    }
  }

  lines.push("");
  if (post.use_air_assist) lines.push("M9");
  lines.push("M05");
  if (post.return_g28_at_end !== false) lines.push("G28");
  lines.push("M02");

  const content = lines.join("\n") + "\n";
  const filename = `${slug}_${side}_z_cal_T${tNum}.nc`;
  let summary = `Z-Skim Calibration (${steps.length} steps: ${fmtSigned(steps[0].offset_mm)} → ${fmtSigned(steps[steps.length - 1].offset_mm)} mm by ${step.toFixed(4)} mm, ref=${refSurface} @ Z=${refZ.toFixed(4)} mm)`;
  if (skipM6) summary = `M6 Skipped · ${summary}`;
  return {
    ok: true,
    side,
    filename,
    content,
    line_count: lines.length,
    summary,
    ref_surface: refSurface,
    ref_z_mm: refZ,
    rim_z_shift_mm: rimZShift,
    step_count: steps.length,
    steps,
  };
}

// ============================================================================
// AUTO-DETECTION FACTORY
// ============================================================================

function getExplicitModeOverride() {
  if (typeof window !== "undefined") {
    if (window.__COINCAM_MODE__ === "web" || window.__COINCAM_MODE__ === "server") {
      return window.__COINCAM_MODE__;
    }
    try {
      const params = new URLSearchParams(window.location.search || "");
      const q = (params.get("mode") || "").toLowerCase();
      if (q === "web" || q === "server") {
        return q;
      }
    } catch (_) {
      // ignore invalid URLSearchParams
    }
  }
  return null;
}

export async function createCamBackend({ probeTimeoutMs = 700 } = {}) {
  const override = getExplicitModeOverride();
  if (override === "web") {
    return new WasmCamBackend();
  }
  if (override === "server") {
    return new HttpCamBackend();
  }
  if (typeof location !== "undefined" && location.protocol === "file:") {
    return new WasmCamBackend();
  }

  // Fast probe GET /api/project (700ms timeout) to detect live FastAPI server
  if (typeof fetch === "function") {
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), probeTimeoutMs) : null;
    try {
      const res = await fetch("/api/project", {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller?.signal,
      });
      if (res.ok) {
        const ct = (res.headers.get("content-type") || "").toLowerCase();
        if (!ct || ct.includes("application/json")) {
          const data = await res.json();
          if (data && typeof data === "object" && data.blank && data.obverse) {
            return new HttpCamBackend({ initialProject: data });
          }
        }
      }
    } catch (_) {
      // Server unreachable, timed out, or returned non-JSON HTML fallback
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  return new WasmCamBackend();
}
