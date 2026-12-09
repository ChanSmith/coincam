// CoinCAM Web Worker — Dual-Mode Web-Only Compute Engine (WASM / WebGPU)
// Loads ./wasm/coincam_wasm.js (built via `wasm-pack build --target web --release --out-dir ../../static/wasm`)
// and executes relief rasterization, stock-aware toolpath streaming, G-code export, and auto-leveling
// off the main UI thread.

const WASM_MODULE_URL = new URL("./wasm/coincam_wasm.js", import.meta.url).href;
const WASM_NOT_BUILT_MSG = "Web-only WASM engine not built yet — run wasm-pack build";
const WASM_MAX_GRID_SIDE = 1001;

const HAS_WEBGPU = typeof navigator !== "undefined" && Boolean(navigator.gpu);

let wasmModule = null;
let wasmInitPromise = null;
let wasmLoadError = null;
let gpuInfo = null;
let computeEngine = HAS_WEBGPU ? "webgpu" : "wasm-cpu";

// In-memory cache of raw uploaded model/image asset bytes per side (hydrated from OPFS / IndexedDB)
const assetStore = {
  obverse: null, // { filename: string, bytes: Uint8Array, shared_two_sided: boolean }
  reverse: null,
};

// In-memory cache of grayscale [0,1] Float32Array overlay texture images keyed by `${side}:${layerId}` (or `${side}` for legacy)
const overlayImageStore = new Map();

// In-memory cache of separate anisotropic op images keyed by `${side}:${opId}`
const anisoImageStore = new Map();

// In-memory cache of Two-Image Flip Image B per side (`obverse` | `reverse`)
const anisoImageBStore = new Map();

// Active cancellation flags keyed by request id
const cancelledRequests = new Set();

function makeWasmNotBuiltError(cause) {
  const err = new Error(WASM_NOT_BUILT_MSG);
  err.code = "WASM_NOT_BUILT";
  if (cause) err.cause = String(cause?.message || cause);
  return err;
}

function parseMaybeJson(val) {
  if (typeof val === "string") {
    return JSON.parse(val);
  }
  return val;
}

async function ensureWasmLoaded() {
  if (wasmModule) return wasmModule;
  if (wasmInitPromise) return wasmInitPromise;

  wasmInitPromise = (async () => {
    try {
      const mod = await import(WASM_MODULE_URL);
      if (typeof mod.default === "function") {
        await mod.default();
      }
      if (typeof mod.init_gpu === "function") {
        try {
          gpuInfo = parseMaybeJson(await mod.init_gpu());
          computeEngine = gpuInfo?.gpu_available ? "webgpu" : "wasm-cpu";
        } catch (_) {
          gpuInfo = {
            gpu_available: false,
            gpu_name: null,
            gpu_backend: null,
            compute_engine: "wasm-cpu",
          };
          computeEngine = "wasm-cpu";
        }
      } else {
        computeEngine = HAS_WEBGPU ? "webgpu" : "wasm-cpu";
      }

      // Sync any already-hydrated assets into the WASM module session cache
      if (typeof mod.set_relief_asset === "function") {
        for (const side of ["obverse", "reverse"]) {
          const entry = assetStore[side];
          if (entry && entry.bytes && entry.bytes.byteLength > 0) {
            try {
              mod.set_relief_asset(side, entry.filename, entry.bytes);
            } catch (_) {
              // Ignore non-mesh assets during background hydration
            }
          }
        }
      }

      // Sync any already-hydrated overlay texture images into the WASM module session cache
      if (typeof mod.set_overlay_image_for_layer === "function" || typeof mod.set_overlay_image === "function") {
        for (const [key, ov] of overlayImageStore.entries()) {
          if (!ov || !ov.data || !(ov.width > 0) || !(ov.height > 0)) continue;
          try {
            const colonIdx = key.indexOf(":");
            if (colonIdx !== -1 && typeof mod.set_overlay_image_for_layer === "function") {
              const side = key.slice(0, colonIdx);
              const layerId = key.slice(colonIdx + 1);
              mod.set_overlay_image_for_layer(side, layerId, ov.width, ov.height, ov.data);
            } else if (typeof mod.set_overlay_image === "function") {
              const side = colonIdx !== -1 ? key.slice(0, colonIdx) : key;
              mod.set_overlay_image(side, ov.width, ov.height, ov.data);
            }
          } catch (_) {
            // Ignore overlay sync errors during startup
          }
        }
      }

      // Sync any already-hydrated anisotropic op images into WASM if supported
      if (typeof mod.set_aniso_image === "function") {
        for (const [key, img] of anisoImageStore.entries()) {
          if (!img || !img.data || !(img.width > 0) || !(img.height > 0)) continue;
          try {
            const colonIdx = key.indexOf(":");
            const side = colonIdx !== -1 ? key.slice(0, colonIdx) : key;
            const opId = colonIdx !== -1 ? key.slice(colonIdx + 1) : "";
            mod.set_aniso_image(side, opId, img.width, img.height, img.data);
          } catch (_) {
            // Ignore aniso image sync errors during startup
          }
        }
      }

      // Sync any already-hydrated Two-Image Flip Image B into WASM if supported
      if (typeof mod.set_aniso_image_b === "function") {
        for (const [side, img] of anisoImageBStore.entries()) {
          if (!img || !img.data || !(img.width > 0) || !(img.height > 0)) continue;
          try {
            mod.set_aniso_image_b(side, img.width, img.height, img.data);
          } catch (_) {
            // Ignore Image B sync errors during startup
          }
        }
      }

      wasmModule = mod;
      wasmLoadError = null;
      return mod;
    } catch (err) {
      wasmLoadError = err;
      wasmInitPromise = null;
      throw makeWasmNotBuiltError(err);
    }
  })();

  return wasmInitPromise;
}

function sanitizeFilename(name, fallback) {
  const clean = String(name || fallback || "coincam_project")
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return clean || fallback || "coincam_project";
}

function buildAssetStatusSummary(project) {
  const buildSide = (side) => {
    const setup = project?.[side] || {};
    const entry = assetStore[side];
    const sourceType = setup.source_type || (entry ? "mesh" : "procedural");
    return {
      source_type: sourceType,
      source_filename: setup.source_filename || entry?.filename || null,
      shared_two_sided: Boolean(setup.shared_two_sided || entry?.shared_two_sided),
      loaded:
        sourceType === "procedural" || sourceType === "function"
          ? true
          : Boolean(entry && entry.bytes && entry.bytes.byteLength > 0),
    };
  };
  return {
    obverse: buildSide("obverse"),
    reverse: buildSide("reverse"),
  };
}

// Minimal CRC32 + Stored ZIP writer for multi-file G-code bundles in Web-Only mode
const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildStoredZip(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.filename);
    const dataBytes =
      entry.bytes instanceof Uint8Array
        ? entry.bytes
        : encoder.encode(String(entry.content || ""));
    const crc = crc32(dataBytes);
    const size = dataBytes.length;

    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0, true);
    lv.setUint16(8, 0, true); // stored (no compression)
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    localHeader.set(nameBytes, 30);

    localParts.push(localHeader, dataBytes);

    const centralHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    centralHeader.set(nameBytes, 46);
    centralParts.push(centralHeader);

    offset += localHeader.length + dataBytes.length;
  }

  let centralSize = 0;
  for (const part of centralParts) centralSize += part.length;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const totalSize = offset + centralSize + eocd.length;
  const out = new Uint8Array(totalSize);
  let pos = 0;
  for (const part of localParts) {
    out.set(part, pos);
    pos += part.length;
  }
  for (const part of centralParts) {
    out.set(part, pos);
    pos += part.length;
  }
  out.set(eocd, pos);
  return out;
}

// ---------------------------------------------------------------------------
// Function-based heightmaps (Simple → Rust CPU evaluator in WASM; WGSL/GLSL → WebGPU)
// ---------------------------------------------------------------------------
const FUNC_COORDS_FIELDS = ["x", "y", "r", "theta", "x_mm", "y_mm", "r_mm", "R_mm", "tile_ix", "tile_iy", "z", "z_mm"];
const FUNC_RASTER_DEFAULT = 2048;
const FUNC_RASTER_PREVIEW = 512;
const funcRasterSig = { obverse: null, reverse: null, obverse_overlay: null, reverse_overlay: null };

function funcParamArrays(params) {
  const list = Array.isArray(params) ? params.filter((p) => p && p.name) : [];
  return {
    namesJson: JSON.stringify(list.map((p) => String(p.name))),
    values: new Float32Array(list.map((p) => Number(p.value) || 0)),
  };
}

function requireFn(mod, name) {
  if (typeof mod[name] !== "function") {
    const err = new Error(`WASM engine is missing ${name}() — rebuild static/wasm with function heightmap support`);
    err.code = "WASM_FUNC_MISSING";
    throw err;
  }
  return mod[name];
}

function normalizeEvalOutput(out) {
  let res = parseMaybeJson(out);
  if (res instanceof Float32Array) return { data: res, min: NaN, max: NaN, nan_count: 0 };
  if (Array.isArray(res) && res.length >= 1) {
    const stats = parseMaybeJson(res[1]) || {};
    return { data: res[0], ...stats };
  }
  const data = res?.data instanceof Float32Array ? res.data : new Float32Array(res?.data || 0);
  const stats = parseMaybeJson(res?.stats) || res || {};
  return {
    data,
    min: Number(stats.min),
    max: Number(stats.max),
    nan_count: Number(stats.nan_count) || 0,
  };
}

async function funcEvalGrid(mod, g) {
  const fn = requireFn(mod, "func_eval_grid");
  const { namesJson, values } = funcParamArrays(g.params);
  const baseZ = g.base_z instanceof Float32Array ? g.base_z : g.base_z ? new Float32Array(g.base_z) : undefined;
  const reliefDepthMm = Number.isFinite(Number(g.relief_depth_mm)) ? Number(g.relief_depth_mm) : 0.0;
  let out = fn(
    g.mode,
    g.code,
    namesJson,
    values,
    g.nx,
    g.ny,
    g.x0,
    g.y0,
    g.dx,
    g.dy,
    new Float64Array(g.affine),
    g.R_mm,
    Boolean(g.tile_input),
    Boolean(g.tile_mirror),
    Number(g.supersample) || 1,
    baseZ,
    reliefDepthMm
  );
  if (out && typeof out.then === "function") out = await out;
  return normalizeEvalOutput(out);
}

function funcDesignRadius(project, setup) {
  const b = project?.blank || {};
  const cutR = Math.max(0.5, 0.5 * Number(b.diameter || 40) - Number(b.rim_margin || 0));
  const inset = setup?.add_coin_rim ? Number(setup.rim_width || 0) : 0;
  const innerD = 2 * Math.max(1, cutR - inset);
  return (innerD / 2) * Math.max(Number(setup?.scale_pct ?? 100) / 100, 1e-4);
}

// Coin mm (X, Y) → normalized design (x, y): (lx, ly) = rot(-deg)(X - ox, Y - oy); x = lx/(R*asp), y = ly/R
function funcAffine(project, setup) {
  const R = funcDesignRadius(project, setup);
  const asp = Number(setup?.aspect_ratio_x ?? 1) || 1;
  const th = (Number(setup?.rotate_deg || 0) * Math.PI) / 180;
  const ox = Number(setup?.offset_x || 0);
  const oy = Number(setup?.offset_y || 0);
  const ct = Math.cos(th);
  const st = Math.sin(th);
  const a = ct / (R * asp);
  const b = st / (R * asp);
  const d = -st / R;
  const e = ct / R;
  return { R, affine: [a, b, -(a * ox + b * oy), d, e, -(d * ox + e * oy)] };
}

// Raster over the normalized design square [-1,1]² (row 0 = y=-1, col 0 = x=-1, pixel centers),
// expressed in local design mm so x_mm/y_mm/r_mm are meaningful (exact when offset/rotation are 0).
async function funcRenderRaster(mod, req) {
  const N = Math.max(16, Math.min(8192, Math.round(Number(req.size) || FUNC_RASTER_DEFAULT)));
  const R = Number(req.R_mm) || 1;
  const asp = Number(req.aspect) || 1;
  const sx = R * asp;
  const out = await funcEvalGrid(mod, {
    mode: req.mode,
    code: req.code,
    params: req.params,
    nx: N,
    ny: N,
    x0: (-1 + 1 / N) * sx,
    y0: (-1 + 1 / N) * R,
    dx: (2 * sx) / N,
    dy: (2 * R) / N,
    affine: [1 / sx, 0, 0, 0, 1 / R, 0],
    R_mm: R,
    tile_input: false,
    tile_mirror: false,
    supersample: req.supersample || 1,
  });
  return { width: N, height: N, data: out.data, min: out.min, max: out.max, nan_count: out.nan_count };
}

function funcRasterSignature(project, setup, size = FUNC_RASTER_PREVIEW) {
  return JSON.stringify([
    size,
    setup.func_mode,
    setup.func_code,
    (setup.func_params || []).map((p) => [p.name, p.value]),
    funcDesignRadius(project, setup),
    setup.aspect_ratio_x ?? 1,
    setup.func_supersample || 1,
  ]);
}

function effectiveOverlayLayers(setup) {
  if (!setup) return [];
  if (Array.isArray(setup.func_overlays) && setup.func_overlays.length > 0) {
    return setup.func_overlays.filter((l) => l && l.enabled !== false);
  }
  if (setup.func_overlay_enabled) {
    return [
      {
        id: "legacy",
        name: "Overlay 1",
        enabled: true,
        source_type: setup.func_overlay_source_type || "function",
        image_filename: setup.func_overlay_image_filename || null,
        image_invert: Boolean(setup.func_overlay_image_invert),
        mode: setup.func_overlay_mode || "simple",
        code: setup.func_overlay_code ?? "",
        params: setup.func_overlay_params || [],
        blend: setup.func_overlay_blend || "add",
        depth_mm: setup.func_overlay_depth_mm ?? 0.15,
        range_mode: setup.func_overlay_range_mode || "auto",
        range_min: setup.func_overlay_range_min ?? 0,
        range_max: setup.func_overlay_range_max ?? 1,
        clamp_mode: setup.func_overlay_clamp_mode || "clamp",
        mask_mode: setup.func_overlay_mask_mode || (setup.func_overlay_field_only ? "field_only" : "all"),
        field_threshold: setup.func_overlay_field_threshold ?? 0.08,
        field_feather: setup.func_overlay_field_feather ?? 0.05,
        scale_pct: setup.func_overlay_scale_pct ?? 100,
        offset_x: Number(setup.func_overlay_offset_x || 0),
        offset_y: Number(setup.func_overlay_offset_y || 0),
        rotate_deg: Number(setup.func_overlay_rotate_deg || 0),
        tile_input: Boolean(setup.func_overlay_tile_input),
        tile_mirror: Boolean(setup.func_overlay_tile_mirror),
        supersample: setup.func_overlay_supersample || 1,
      },
    ];
  }
  return [];
}

function resolveOverlayPreviewLayer(setup, layerId) {
  if (Array.isArray(setup?.func_overlays) && setup.func_overlays.length > 0) {
    if (layerId) {
      const found = setup.func_overlays.find((l) => l && l.id === layerId);
      if (found) return found;
    }
    return setup.func_overlays[0];
  }
  return {
    id: layerId || "legacy",
    source_type: setup?.func_overlay_source_type || "function",
    mode: setup?.func_overlay_mode || "simple",
    code: setup?.func_overlay_code ?? "",
    params: setup?.func_overlay_params || [],
    range_mode: setup?.func_overlay_range_mode || "auto",
    range_min: setup?.func_overlay_range_min ?? 0,
    range_max: setup?.func_overlay_range_max ?? 1,
    scale_pct: setup?.func_overlay_scale_pct ?? 100,
    offset_x: Number(setup?.func_overlay_offset_x || 0),
    offset_y: Number(setup?.func_overlay_offset_y || 0),
    rotate_deg: Number(setup?.func_overlay_rotate_deg || 0),
    tile_input: Boolean(setup?.func_overlay_tile_input),
    tile_mirror: Boolean(setup?.func_overlay_tile_mirror),
    supersample: setup?.func_overlay_supersample || 1,
  };
}

function funcOverlayDesignRadius(project, setup, layer = null) {
  const b = project?.blank || {};
  const cutR = Math.max(0.5, 0.5 * Number(b.diameter || 40) - Number(b.rim_margin || 0));
  const inset = setup?.add_coin_rim ? Number(setup.rim_width || 0) : 0;
  const innerD = 2 * Math.max(1, cutR - inset);
  const scalePct = layer ? layer.scale_pct ?? 100 : setup?.func_overlay_scale_pct ?? 100;
  return (innerD / 2) * Math.max(Number(scalePct) / 100, 1e-4);
}

function funcOverlayAffine(project, setup, layer = null) {
  const R = funcOverlayDesignRadius(project, setup, layer);
  const ox = Number(layer ? layer.offset_x ?? 0 : setup?.func_overlay_offset_x ?? 0) || 0;
  const oy = Number(layer ? layer.offset_y ?? 0 : setup?.func_overlay_offset_y ?? 0) || 0;
  const deg = Number(layer ? layer.rotate_deg ?? 0 : setup?.func_overlay_rotate_deg ?? 0) || 0;
  const th = (deg * Math.PI) / 180;
  const ct = Math.cos(th);
  const st = Math.sin(th);
  const a = ct / R;
  const b = st / R;
  const d = -st / R;
  const e = ct / R;
  return { R, affine: [a, b, -(a * ox + b * oy), d, e, -(d * ox + e * oy)] };
}

function funcOverlayLayerRasterSignature(project, setup, layer, size = FUNC_RASTER_PREVIEW) {
  return JSON.stringify([
    size,
    layer.mode,
    layer.code,
    (layer.params || []).map((p) => [p.name, p.value]),
    funcOverlayDesignRadius(project, setup, layer),
    layer.supersample || 1,
  ]);
}

function funcOverlayLayerRasterKey(mod, layer, side) {
  if (typeof mod.func_raster_key === "function") {
    try {
      const { namesJson, values } = funcParamArrays(layer.params);
      const k = mod.func_raster_key(layer.mode, String(layer.code || ""), namesJson, values);
      if (k) return String(k);
    } catch (_) {
      // fall back to side_overlay-keyed raster
    }
  }
  return layer?.id && layer.id !== "legacy" ? `${side}_overlay_${layer.id}` : `${side}_overlay`;
}

// Web-Only: the sync Rust relief pipeline can't await WebGPU, so WGSL/GLSL sides (and all active overlay layers)
// are rendered here and registered via set_func_raster(key, w, h, data) before preview / toolpath generation.
async function ensureFuncRasters(mod, project, { rasterSize = FUNC_RASTER_PREVIEW } = {}) {
  if (!project || typeof mod.set_func_raster !== "function") return;
  const size = Math.max(128, Math.min(FUNC_RASTER_DEFAULT, Math.round(Number(rasterSize) || FUNC_RASTER_PREVIEW)));
  for (const side of ["obverse", "reverse"]) {
    const setup = project[side];
    if (!setup) continue;
    if (setup.source_type === "function" && setup.func_mode && setup.func_mode !== "simple") {
      const sig = funcRasterSignature(project, setup, size);
      if (funcRasterSig[side] !== sig) {
        const ras = await funcRenderRaster(mod, {
          mode: setup.func_mode,
          code: setup.func_code,
          params: setup.func_params,
          size,
          R_mm: funcDesignRadius(project, setup),
          aspect: setup.aspect_ratio_x ?? 1,
          supersample: setup.func_supersample || 1,
        });
        mod.set_func_raster(funcRasterKey(mod, setup, side), ras.width, ras.height, ras.data);
        funcRasterSig[side] = sig;
      }
    }
    const activeLayers = effectiveOverlayLayers(setup);
    for (const layer of activeLayers) {
      if ((layer.source_type || "function") !== "function") continue;
      if (!layer.mode || layer.mode === "simple") continue;
      const ovSlot = `${side}_overlay_${layer.id || "legacy"}`;
      const ovSig = funcOverlayLayerRasterSignature(project, setup, layer, size);
      if (funcRasterSig[ovSlot] !== ovSig) {
        const ras = await funcRenderRaster(mod, {
          mode: layer.mode,
          code: layer.code,
          params: layer.params,
          size,
          R_mm: funcOverlayDesignRadius(project, setup, layer),
          aspect: 1,
          supersample: layer.supersample || 1,
        });
        mod.set_func_raster(funcOverlayLayerRasterKey(mod, layer, side), ras.width, ras.height, ras.data);
        funcRasterSig[ovSlot] = ovSig;
      }
    }
  }
}

function funcRasterKey(mod, setup, side) {
  if (typeof mod.func_raster_key === "function") {
    try {
      const { namesJson, values } = funcParamArrays(setup.func_params);
      const k = mod.func_raster_key(setup.func_mode, String(setup.func_code || ""), namesJson, values);
      if (k) return String(k);
    } catch (_) {
      // fall back to side-keyed raster
    }
  }
  return side;
}

function detectFuncRange(setup, stats) {
  const mn = Number(stats.min);
  const mx = Number(stats.max);
  const tol = 1e-6;
  const mode = setup.func_range_mode || "auto";
  if (mode === "unit") return { detected: "unit", lo: 0, hi: 1 };
  if (mode === "signed") return { detected: "signed", lo: -1, hi: 1 };
  if (mode === "custom") return { detected: "custom", lo: Number(setup.func_range_min) || 0, hi: Number(setup.func_range_max) || 1 };
  if (!Number.isFinite(mn) || !Number.isFinite(mx)) return { detected: "unit", lo: 0, hi: 1 };
  if (mode === "auto") {
    if (mn >= -tol && mx <= 1 + tol) return { detected: "unit", lo: 0, hi: 1 };
    if (mn >= -1 - tol && mx <= 1 + tol) return { detected: "signed", lo: -1, hi: 1 };
  }
  return { detected: "fit", lo: mn, hi: mx > mn ? mx : mn + 1e-9 };
}

function autoDetectedKind(stats) {
  const mn = Number(stats.min);
  const mx = Number(stats.max);
  const tol = 1e-6;
  if (!Number.isFinite(mn) || !Number.isFinite(mx)) return "unit";
  if (mn >= -tol && mx <= 1 + tol) return "unit";
  if (mn >= -1 - tol && mx <= 1 + tol) return "signed";
  return "fit";
}

function decodeBase64Float32(b64) {
  if (!b64 || typeof atob !== "function") return null;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function buildOverlayPreviewBaseZ(mod, project, side, N) {
  if (typeof mod.preview_relief_json !== "function") return null;
  try {
    const cloned = JSON.parse(JSON.stringify(project || {}));
    if (!cloned[side]) cloned[side] = {};
    cloned[side].func_overlay_enabled = false;
    cloned[side].func_overlays = [];
    const entry = side === "reverse" ? assetStore.reverse : assetStore.obverse;
    const raw = mod.preview_relief_json(
      JSON.stringify(cloned),
      side,
      entry?.bytes || undefined,
      entry?.filename || undefined
    );
    const parsed = parseMaybeJson(raw);
    const w = Number(parsed?.grid_width) || 0;
    const h = Number(parsed?.grid_height) || 0;
    const zArr = decodeBase64Float32(parsed?.target_z_b64);
    if (!zArr || w < 2 || h < 2 || zArr.length < w * h) return null;
    const zTop = Number(parsed.z_relief_top);
    const zBot = Number(parsed.z_bottom);
    const span = Number.isFinite(zTop - zBot) && Math.abs(zTop - zBot) > 1e-6 ? zTop - zBot : 1.0;
    const out = new Float32Array(N * N);
    for (let j = 0; j < N; j++) {
      const fy = (j / Math.max(1, N - 1)) * (h - 1);
      const y0 = Math.floor(fy);
      const y1 = Math.min(h - 1, y0 + 1);
      const ty = fy - y0;
      for (let i = 0; i < N; i++) {
        const fx = (i / Math.max(1, N - 1)) * (w - 1);
        const x0 = Math.floor(fx);
        const x1 = Math.min(w - 1, x0 + 1);
        const tx = fx - x0;
        const z00 = zArr[y0 * w + x0];
        const z10 = zArr[y0 * w + x1];
        const z01 = zArr[y1 * w + x0];
        const z11 = zArr[y1 * w + x1];
        const z = (1 - ty) * ((1 - tx) * z00 + tx * z10) + ty * ((1 - tx) * z01 + tx * z11);
        const norm = (z - zBot) / span;
        out[j * N + i] = Number.isFinite(norm) ? Math.min(1, Math.max(0, norm)) : 0;
      }
    }
    return out;
  } catch (_) {
    return null;
  }
}

async function funcPreview(mod, payload) {
  const project = payload?.project || {};
  const side = payload?.side === "reverse" ? "reverse" : "obverse";
  const target = payload?.target === "overlay" ? "overlay" : "source";
  const setup = project[side] || {};
  if (target === "source" && typeof mod.func_preview_json === "function") {
    let out = mod.func_preview_json(JSON.stringify(project), side, Number(payload?.size) || 160);
    if (out && typeof out.then === "function") out = await out;
    return parseMaybeJson(out);
  }
  const isOverlay = target === "overlay";
  const ovLayer = isOverlay ? resolveOverlayPreviewLayer(setup, payload?.layer_id || null) : null;
  const mode = (isOverlay ? ovLayer.mode : setup.func_mode) || "simple";
  const code = String((isOverlay ? ovLayer.code : setup.func_code) || "");
  const params = isOverlay ? ovLayer.params : setup.func_params;
  const rangeSetup = isOverlay
    ? {
        func_range_mode: ovLayer.range_mode || "auto",
        func_range_min: ovLayer.range_min ?? 0,
        func_range_max: ovLayer.range_max ?? 1,
      }
    : setup;
  if (typeof mod.func_check === "function") {
    const chk = parseMaybeJson(mod.func_check(mode, code, funcParamArrays(params).namesJson));
    if (chk && chk.ok === false) return { ok: false, errors: chk.errors || [], warnings: chk.warnings || [] };
  }
  const N = Math.max(32, Math.min(512, Number(payload?.size) || 160));
  const Rb = 0.5 * Number(project?.blank?.diameter || 40);
  const cutR = Math.max(0.5, Rb - Number(project?.blank?.rim_margin || 0));
  const dx = (2 * Rb) / N;
  const { R, affine } = isOverlay ? funcOverlayAffine(project, setup, ovLayer) : funcAffine(project, setup);
  let baseZ = null;
  if (isOverlay) {
    baseZ = payload?.base_z
      ? payload.base_z instanceof Float32Array
        ? payload.base_z
        : new Float32Array(payload.base_z)
      : buildOverlayPreviewBaseZ(mod, project, side, N);
  }
  const out = await funcEvalGrid(mod, {
    mode,
    code,
    params,
    nx: N,
    ny: N,
    x0: -Rb + dx / 2,
    y0: -Rb + dx / 2,
    dx,
    dy: dx,
    affine,
    R_mm: R,
    tile_input: isOverlay ? ovLayer.tile_input : setup.tile_input,
    tile_mirror: isOverlay ? ovLayer.tile_mirror : setup.tile_mirror,
    supersample: 1,
    base_z: baseZ,
    relief_depth_mm: isOverlay ? Number(setup.relief_depth ?? 0.8) : 0.0,
  });
  const data = out.data;
  let stats = out;
  if (!Number.isFinite(stats.min) || !Number.isFinite(stats.max)) {
    // compute stats over r <= 1 (normalized design radius)
    let mn = Infinity;
    let mx = -Infinity;
    let nan = 0;
    for (let j = 0; j < N; j++) {
      const Y = -Rb + dx * (j + 0.5);
      for (let i = 0; i < N; i++) {
        const X = -Rb + dx * (i + 0.5);
        const x = affine[0] * X + affine[1] * Y + affine[2];
        const y = affine[3] * X + affine[4] * Y + affine[5];
        if (x * x + y * y > 1) continue;
        const v = data[j * N + i];
        if (!Number.isFinite(v)) nan++;
        else {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
    }
    stats = { min: mn, max: mx, nan_count: nan };
  }
  const rng = detectFuncRange(rangeSetup, stats);
  const span = rng.hi - rng.lo || 1;
  const rgba = new Uint8ClampedArray(N * N * 4);
  for (let row = 0; row < N; row++) {
    const j = N - 1 - row; // image top = +Y
    const Y = -Rb + dx * (j + 0.5);
    for (let i = 0; i < N; i++) {
      const X = -Rb + dx * (i + 0.5);
      const o = (row * N + i) * 4;
      if (X * X + Y * Y > cutR * cutR) {
        rgba[o + 3] = 0;
        continue;
      }
      let v = data[j * N + i];
      v = Number.isFinite(v) ? (v - rng.lo) / span : 0;
      v = Math.min(1, Math.max(0, v));
      if (!isOverlay && setup.invert_z) v = 1 - v;
      const g = Math.round(v * 255);
      rgba[o] = g;
      rgba[o + 1] = g;
      rgba[o + 2] = g;
      rgba[o + 3] = 255;
    }
  }
  return {
    ok: true,
    errors: [],
    detected_range: rangeSetup.func_range_mode === "auto" || !rangeSetup.func_range_mode ? rng.detected : autoDetectedKind(stats),
    range_min: rng.lo,
    range_max: rng.hi,
    actual_min: stats.min,
    actual_max: stats.max,
    nan_count: stats.nan_count || 0,
    thumbnail_rgba: rgba,
    width: N,
    height: N,
    needs_client_raster: false,
    raster_key: null,
  };
}

// ---------------------------------------------------------------------------
// Parametric curve live 3D preview (WASM `parametric_eval_curves` / script curves)
// ---------------------------------------------------------------------------
function parametricMachinableRadius(project, sideSetup) {
  const b = project?.blank || {};
  const cutR = Math.max(0.5, 0.5 * Number(b.diameter || 40) - Number(b.rim_margin || 0));
  const inset = sideSetup?.add_coin_rim ? Number(sideSetup.rim_width || 0) : 0;
  return Math.max(1.0, cutR - inset);
}

function mapParametricZAndClip(curves, op, project, sideSetup) {
  const faceDepth = Number(sideSetup?.face_depth || 0);
  const effMaxDepth =
    op.parametric_max_depth_mm != null && Number(op.parametric_max_depth_mm) > 0
      ? Number(op.parametric_max_depth_mm)
      : Number(op.max_stepdown || 0.1);
  const isDepthNorm = op.parametric_z_mode !== "raw_mm";
  const clipR = op.parametric_clip_boundary !== false
    ? parametricMachinableRadius(project, sideSetup)
    : 0.5 * Number(project?.blank?.diameter || 40);
  const clipR2 = clipR * clipR + 1e-6;

  const out = [];
  let pointCount = 0;
  for (const curve of curves || []) {
    if (!Array.isArray(curve) || curve.length < 2) continue;
    let seg = [];
    for (const pt of curve) {
      if (!Array.isArray(pt) || pt.length < 2) continue;
      const x = Number(pt[0]);
      const y = Number(pt[1]);
      const zv = pt.length >= 3 ? Number(pt[2]) : 1.0;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(zv)) {
        if (seg.length >= 2) {
          out.push(seg);
          pointCount += seg.length;
        }
        seg = [];
        continue;
      }
      const isGap = isDepthNorm ? zv <= 1e-6 : zv > 1e-6;
      const outside = x * x + y * y > clipR2;
      if (isGap || outside) {
        if (seg.length >= 2) {
          out.push(seg);
          pointCount += seg.length;
        }
        seg = [];
        continue;
      }
      const zMm = isDepthNorm
        ? -faceDepth - Math.max(0, Math.min(1, zv)) * effMaxDepth
        : zv;
      seg.push([x, y, zMm]);
    }
    if (seg.length >= 2) {
      out.push(seg);
      pointCount += seg.length;
    }
  }
  return { curves: out, pointCount };
}

async function parametricPreview(mod, payload) {
  const project = payload?.project || {};
  const side = payload?.side === "reverse" ? "reverse" : "obverse";
  const sideSetup = project[side] || {};
  const ops = side === "reverse" ? project.operations_reverse : project.operations_obverse;
  const op =
    payload?.operation ||
    payload?.op ||
    (Array.isArray(ops) ? ops.find((o) => o && o.id === payload?.op_id) : null) ||
    {};

  if (typeof mod.parametric_preview_json === "function") {
    let out = mod.parametric_preview_json(JSON.stringify(payload || {}));
    if (out && typeof out.then === "function") out = await out;
    return parseMaybeJson(out);
  }

  const R_mm = parametricMachinableRadius(project, sideSetup);
  const coordMode = op.parametric_coord_mode === "cartesian" ? "cartesian" : "polar";
  const units = op.parametric_units === "mm" ? "mm" : "normalized";

  if (op.parametric_mode === "script") {
    const rawCurves = Array.isArray(op.parametric_script_curves) ? op.parametric_script_curves : [];
    const converted = [];
    for (const c of rawCurves) {
      if (!Array.isArray(c) || c.length < 2) continue;
      const pts = [];
      for (const pt of c) {
        if (!Array.isArray(pt) || pt.length < 2) continue;
        const a = Number(pt[0]);
        const b = Number(pt[1]);
        const zv = pt.length >= 3 ? Number(pt[2]) : 1.0;
        let x, y;
        if (coordMode === "polar") {
          const rMm = units === "normalized" ? a * R_mm : a;
          x = rMm * Math.cos(b);
          y = rMm * Math.sin(b);
        } else {
          x = units === "normalized" ? a * R_mm : a;
          y = units === "normalized" ? b * R_mm : b;
        }
        pts.push([x, y, zv]);
      }
      if (pts.length >= 2) converted.push(pts);
    }
    const mapped = mapParametricZAndClip(converted, op, project, sideSetup);
    return {
      ok: true,
      polylines: mapped.curves,
      curves: mapped.curves,
      curve_count: mapped.curves.length,
      point_count: mapped.pointCount,
      errors: [],
      warnings: [],
    };
  }

  const fn = requireFn(mod, "parametric_eval_curves");
  const paramList = Array.isArray(op.parametric_params)
    ? op.parametric_params.filter((p) => p && p.name)
    : [];
  const namesJson = JSON.stringify(paramList.map((p) => String(p.name)));
  const valuesF64 = new Float64Array(paramList.map((p) => Number(p.value) || 0));

  let rawOut = fn(
    String(op.parametric_expr_a ?? ""),
    String(op.parametric_expr_b ?? ""),
    String(op.parametric_expr_z ?? "1"),
    namesJson,
    valuesF64,
    Number(op.parametric_t_min ?? 0),
    Number(op.parametric_t_max ?? 1),
    Math.max(1, Math.round(Number(op.parametric_curve_count ?? 1))),
    coordMode,
    units,
    R_mm,
    Math.max(0.002, Number(op.parametric_chord_tol_mm ?? 0.02)),
    Math.max(100, Math.round(Number(op.parametric_max_points ?? 100000)))
  );
  if (rawOut && typeof rawOut.then === "function") rawOut = await rawOut;
  const parsed = parseMaybeJson(rawOut) || {};
  if (parsed.ok === false || (Array.isArray(parsed.errors) && parsed.errors.length > 0)) {
    return {
      ok: false,
      curves: [],
      point_count: 0,
      errors: parsed.errors || (parsed.error ? [{ message: parsed.error }] : []),
      warnings: parsed.warnings || [],
    };
  }
  const evalCurves = Array.isArray(parsed.curves) ? parsed.curves : Array.isArray(parsed) ? parsed : [];
  const mapped = mapParametricZAndClip(evalCurves, op, project, sideSetup);
  return {
    ok: true,
    polylines: mapped.curves,
    curves: mapped.curves,
    curve_count: mapped.curves.length,
    point_count: mapped.pointCount,
    errors: [],
    warnings: parsed.warnings || [],
  };
}

async function handleRequest(id, type, payload) {
  switch (type) {
    case "func-capabilities": {
      const mod = await ensureWasmLoaded();
      let names = [];
      let fields = FUNC_COORDS_FIELDS;
      if (typeof mod.func_prelude_names === "function") {
        const byMode = {};
        for (const m of ["simple", "wgsl", "glsl"]) {
          try {
            const raw = parseMaybeJson(mod.func_prelude_names(m));
            if (Array.isArray(raw)) byMode[m] = raw;
          } catch (_) {
            // ignore
          }
        }
        names = byMode.simple || [];
        return {
          gpu: HAS_WEBGPU && (gpuInfo ? Boolean(gpuInfo.gpu_available) : true),
          rust: typeof mod.func_eval_grid === "function",
          prelude_names: names,
          prelude_by_mode: byMode,
          coords_fields: fields,
          modes: ["simple", "wgsl", "glsl"],
          raster_default: FUNC_RASTER_DEFAULT,
          raster_max: 8192,
        };
      }
      return {
        gpu: HAS_WEBGPU && (gpuInfo ? Boolean(gpuInfo.gpu_available) : true),
        rust: typeof mod.func_eval_grid === "function",
        prelude_names: names,
        coords_fields: fields,
        modes: ["simple", "wgsl", "glsl"],
        raster_default: FUNC_RASTER_DEFAULT,
        raster_max: 8192,
      };
    }

    case "func-check": {
      const mod = await ensureWasmLoaded();
      const fn = requireFn(mod, "func_check");
      let out = fn(payload?.mode || "simple", String(payload?.code || ""), funcParamArrays(payload?.params).namesJson);
      if (out && typeof out.then === "function") out = await out;
      const res = parseMaybeJson(out) || {};
      return {
        ok: res.ok !== false,
        errors: (res.errors || []).map((e) => ({ line: e.line, col: e.col, message: e.message || e.msg })),
        warnings: res.warnings || [],
      };
    }

    case "func-convert": {
      const mod = await ensureWasmLoaded();
      const fn = requireFn(mod, "func_convert");
      let out = fn(
        String(payload?.code || ""),
        payload?.from_mode || "simple",
        payload?.to_mode || "wgsl",
        funcParamArrays(payload?.params).namesJson
      );
      if (out && typeof out.then === "function") out = await out;
      return parseMaybeJson(out);
    }

    case "func-preview": {
      const mod = await ensureWasmLoaded();
      return funcPreview(mod, payload);
    }

    case "func-render-raster": {
      const mod = await ensureWasmLoaded();
      return funcRenderRaster(mod, payload || {});
    }

    case "set-overlay-image": {
      const side = payload?.side === "reverse" ? "reverse" : "obverse";
      const layerId = payload?.layer_id ? String(payload.layer_id) : null;
      const key = layerId ? `${side}:${layerId}` : side;
      const width = Math.max(1, Math.round(Number(payload?.width) || 0));
      const height = Math.max(1, Math.round(Number(payload?.height) || 0));
      const filename = String(payload?.filename || `${side}_overlay.png`);
      const data =
        payload?.data instanceof Float32Array ? payload.data : new Float32Array(payload?.data || 0);
      overlayImageStore.set(key, { filename, width, height, data });
      const mod = await ensureWasmLoaded();
      if (layerId && typeof mod.set_overlay_image_for_layer === "function") {
        mod.set_overlay_image_for_layer(side, layerId, width, height, data);
      } else if (typeof mod.set_overlay_image === "function") {
        mod.set_overlay_image(side, width, height, data);
      }
      return { ok: true, side, layer_id: layerId, width, height, filename };
    }

    case "clear-overlay-image": {
      const side = payload?.side === "reverse" ? "reverse" : "obverse";
      const layerId = payload?.layer_id ? String(payload.layer_id) : null;
      const key = layerId ? `${side}:${layerId}` : side;
      overlayImageStore.delete(key);
      const mod = await ensureWasmLoaded();
      if (layerId && typeof mod.clear_overlay_image_for_layer === "function") {
        mod.clear_overlay_image_for_layer(side, layerId);
      } else if (typeof mod.clear_overlay_image === "function") {
        mod.clear_overlay_image(side);
      }
      return { ok: true, side, layer_id: layerId };
    }

    case "parametric-preview": {
      const mod = await ensureWasmLoaded();
      return parametricPreview(mod, payload || {});
    }

    case "set-aniso-image": {
      const side = payload?.side === "reverse" ? "reverse" : "obverse";
      const opId = String(payload?.op_id || "");
      const key = `${side}:${opId}`;
      const width = Math.max(1, Math.round(Number(payload?.width) || 0));
      const height = Math.max(1, Math.round(Number(payload?.height) || 0));
      const filename = String(payload?.filename || `${side}_${opId}_aniso.png`);
      const data =
        payload?.data instanceof Float32Array ? payload.data : new Float32Array(payload?.data || 0);
      const bytes =
        payload?.bytes instanceof Uint8Array
          ? payload.bytes
          : payload?.bytes
          ? new Uint8Array(payload.bytes)
          : null;
      anisoImageStore.set(key, { filename, width, height, data, bytes });
      try {
        const mod = await ensureWasmLoaded();
        if (typeof mod.set_aniso_image === "function") {
          mod.set_aniso_image(side, opId, width, height, data);
        }
      } catch (_) {
        // Non-fatal if WASM is not yet loaded or doesn't expose set_aniso_image
      }
      return { ok: true, side, op_id: opId, width, height, filename };
    }

    case "set-aniso-image-b": {
      const side = payload?.side === "reverse" ? "reverse" : "obverse";
      const width = Math.max(1, Math.round(Number(payload?.width) || 0));
      const height = Math.max(1, Math.round(Number(payload?.height) || 0));
      const filename = String(payload?.filename || `${side}_aniso_b.png`);
      const data =
        payload?.data instanceof Float32Array ? payload.data : new Float32Array(payload?.data || 0);
      const bytes =
        payload?.bytes instanceof Uint8Array
          ? payload.bytes
          : payload?.bytes
          ? new Uint8Array(payload.bytes)
          : null;
      anisoImageBStore.set(side, { filename, width, height, data, bytes });
      try {
        const mod = await ensureWasmLoaded();
        if (typeof mod.set_aniso_image_b === "function") {
          mod.set_aniso_image_b(side, width, height, data);
        }
      } catch (_) {
        // Non-fatal if WASM is not yet loaded or doesn't expose set_aniso_image_b
      }
      return { ok: true, side, width, height, filename };
    }

    case "compute-anisotropic-field": {
      const mod = await ensureWasmLoaded();
      const side = payload?.side === "reverse" ? "reverse" : "obverse";
      const opId = payload?.op_id ? String(payload.op_id) : undefined;
      const project = payload?.project || {};
      const projectJson = JSON.stringify(project);
      const entry = side === "reverse" ? assetStore.reverse : assetStore.obverse;
      try {
        await ensureFuncRasters(mod, project, { rasterSize: FUNC_RASTER_PREVIEW });
      } catch (_) {
        // Non-fatal in preview if WebGPU is unavailable; continue with available relief/overlays
      }
      const fn =
        typeof mod.compute_anisotropic_field_json === "function"
          ? mod.compute_anisotropic_field_json
          : typeof mod.compute_anisotropic_field_wasm === "function"
          ? mod.compute_anisotropic_field_wasm
          : null;
      if (!fn) {
        const err = new Error("WASM engine is missing compute_anisotropic_field_json()");
        err.code = "WASM_ANISO_MISSING";
        throw err;
      }
      let out = fn(
        projectJson,
        side,
        opId,
        entry?.bytes || undefined,
        entry?.filename || undefined
      );
      if (out && typeof out.then === "function") out = await out;
      return parseMaybeJson(out);
    }

    case "init":
    case "capabilities": {
      let wasmLoaded = Boolean(wasmModule);
      if (!wasmLoaded) {
        try {
          await ensureWasmLoaded();
          wasmLoaded = true;
        } catch (_) {
          wasmLoaded = false;
        }
      }
      return {
        ok: wasmLoaded,
        hasWebGpu: HAS_WEBGPU,
        gpuAvailable: Boolean(gpuInfo?.gpu_available),
        gpuName: gpuInfo?.gpu_name || null,
        gpuBackend: gpuInfo?.gpu_backend || null,
        wasmLoaded,
        computeEngine,
        maxGridSide: WASM_MAX_GRID_SIDE,
        wasmError: wasmLoaded ? null : WASM_NOT_BUILT_MSG,
      };
    }

    case "hydrate-assets": {
      const items = payload?.assets || {};
      if (payload?.clearOverlays) {
        overlayImageStore.clear();
        anisoImageStore.clear();
        anisoImageBStore.clear();
        if (wasmModule && typeof wasmModule.clear_overlay_image === "function") {
          for (const side of ["obverse", "reverse"]) {
            try {
              wasmModule.clear_overlay_image(side);
            } catch (_) {
              // ignore
            }
          }
        }
        if (wasmModule && typeof wasmModule.clear_aniso_image_b === "function") {
          try {
            wasmModule.clear_aniso_image_b("all");
          } catch (_) {
            // ignore
          }
        }
      }
      for (const side of ["obverse", "reverse"]) {
        const item = items[side];
        if (item && item.bytes) {
          const bytes =
            item.bytes instanceof Uint8Array ? item.bytes : new Uint8Array(item.bytes);
          assetStore[side] = {
            filename: item.filename || `${side}.stl`,
            bytes,
            shared_two_sided: Boolean(item.shared_two_sided),
          };
          if (wasmModule && typeof wasmModule.set_relief_asset === "function") {
            try {
              wasmModule.set_relief_asset(side, assetStore[side].filename, bytes);
            } catch (_) {
              // Ignore non-mesh assets
            }
          }
        } else {
          assetStore[side] = null;
          if (wasmModule && typeof wasmModule.clear_relief_asset === "function") {
            try {
              wasmModule.clear_relief_asset(side);
            } catch (_) {
              // ignore
            }
          }
        }
      }
      return { ok: true };
    }

    case "default-project": {
      const mod = await ensureWasmLoaded();
      return parseMaybeJson(mod.default_project_json());
    }

    case "default-tools": {
      const mod = await ensureWasmLoaded();
      return parseMaybeJson(mod.default_tools_json());
    }

    case "preview-relief": {
      const mod = await ensureWasmLoaded();
      const side = payload?.side === "reverse" ? "reverse" : "obverse";
      const projectJson = JSON.stringify(payload?.project || {});
      const entry = side === "reverse" ? assetStore.reverse : assetStore.obverse;
      let funcWarning = null;
      try {
        await ensureFuncRasters(mod, payload?.project, { rasterSize: FUNC_RASTER_PREVIEW });
      } catch (err) {
        funcWarning = err?.message || String(err);
      }
      const out = mod.preview_relief_json(
        projectJson,
        side,
        entry?.bytes || undefined,
        entry?.filename || undefined
      );
      const parsed = parseMaybeJson(out);
      if (parsed && !parsed.asset_status) {
        parsed.asset_status = buildAssetStatusSummary(payload?.project);
      }
      if (parsed && funcWarning) {
        parsed.func_warning = funcWarning;
      }
      return parsed;
    }

    case "upload-relief": {
      const side = payload?.side || "obverse";
      const preserveSettings = Boolean(payload?.preserve_settings);
      const filename = String(payload?.filename || "model.stl");
      const bytes =
        payload?.bytes instanceof Uint8Array
          ? payload.bytes
          : new Uint8Array(payload?.bytes || 0);

      if (side === "both") {
        assetStore.obverse = { filename, bytes, shared_two_sided: true };
        assetStore.reverse = { filename, bytes, shared_two_sided: true };
      } else {
        assetStore[side] = { filename, bytes, shared_two_sided: false };
      }

      const mod = await ensureWasmLoaded();
      const projectJson = JSON.stringify(payload?.project || {});
      const out = mod.upload_relief_json(projectJson, side, bytes, filename, preserveSettings);
      const parsed = parseMaybeJson(out);
      if (parsed && !parsed.asset_status) {
        parsed.asset_status = buildAssetStatusSummary(parsed.project || payload?.project);
      }
      return parsed;
    }

    case "reset-procedural": {
      const side = payload?.side || "obverse";
      if (side === "both") {
        assetStore.obverse = null;
        assetStore.reverse = null;
      } else {
        assetStore[side] = null;
      }

      const mod = await ensureWasmLoaded();
      const out = mod.reset_procedural_json(JSON.stringify(payload?.project || {}), side);
      const parsed = parseMaybeJson(out);
      if (parsed && !parsed.asset_status) {
        parsed.asset_status = buildAssetStatusSummary(parsed.project || payload?.project);
      }
      return parsed;
    }

    case "generate-toolpaths": {
      cancelledRequests.delete(id);
      self.postMessage({
        id,
        stream: true,
        event: {
          event: "preparing",
          message: "Preparing relief, overlays & toolpaths…",
        },
      });
      // Yield a macrotask so the main thread can paint the progress UI before heavy sync WASM work
      await new Promise((r) => setTimeout(r, 0));
      if (cancelledRequests.has(id)) {
        cancelledRequests.delete(id);
        throw new Error("Toolpath generation cancelled");
      }
      const mod = await ensureWasmLoaded();
      const reqJson = JSON.stringify(payload || {});
      await ensureFuncRasters(mod, payload?.project, { rasterSize: FUNC_RASTER_DEFAULT });

      const emitEvent = (rawEvt) => {
        if (cancelledRequests.has(id)) {
          throw new Error("Toolpath generation cancelled");
        }
        const evt = parseMaybeJson(rawEvt);
        self.postMessage({ id, stream: true, event: evt });
      };

      await mod.generate_toolpaths_stream(
        reqJson,
        assetStore.obverse?.bytes || undefined,
        assetStore.obverse?.filename || undefined,
        assetStore.reverse?.bytes || undefined,
        assetStore.reverse?.filename || undefined,
        emitEvent
      );
      cancelledRequests.delete(id);
      return { streamed: true };
    }

    case "export-gcode": {
      const mod = await ensureWasmLoaded();
      const out = mod.export_gcode_json(JSON.stringify(payload || {}));
      return parseMaybeJson(out);
    }

    case "export-anisotropic-svg": {
      const mod = await ensureWasmLoaded();
      if (typeof mod.export_anisotropic_svg_json !== "function") {
        throw new Error("WASM engine is missing export_anisotropic_svg_json()");
      }
      const out = mod.export_anisotropic_svg_json(JSON.stringify(payload || {}));
      return parseMaybeJson(out);
    }

    case "download-gcode": {
      const mod = await ensureWasmLoaded();
      const exp = parseMaybeJson(mod.export_gcode_json(JSON.stringify(payload || {})));
      const files = Array.isArray(exp?.files) ? exp.files : [];
      if (files.length === 0) {
        throw new Error("No G-code files generated");
      }
      if (files.length === 1) {
        const encoder = new TextEncoder();
        return {
          bytes: encoder.encode(String(files[0].content || "")),
          mimeType: "text/plain;charset=utf-8",
          filename: files[0].filename || `coincam_${payload?.side || "obverse"}.nc`,
        };
      }
      const zipBytes = buildStoredZip(
        files.map((f, idx) => ({
          filename: f.filename || `op_${idx + 1}.nc`,
          content: String(f.content || ""),
        }))
      );
      const baseName = sanitizeFilename(payload?.project?.name, "coincam");
      return {
        bytes: zipBytes,
        mimeType: "application/zip",
        filename: `${baseName}_${payload?.side || "obverse"}_gcode.zip`,
      };
    }

    case "preview-autolevel": {
      const mod = await ensureWasmLoaded();
      return parseMaybeJson(mod.preview_autolevel_json(JSON.stringify(payload || {})));
    }

    case "probe-gcode": {
      const mod = await ensureWasmLoaded();
      return parseMaybeJson(mod.probe_gcode_json(JSON.stringify(payload || {})));
    }

    case "parse-probe-log": {
      const mod = await ensureWasmLoaded();
      return parseMaybeJson(mod.parse_probe_log_json(JSON.stringify(payload || {})));
    }

    case "export-project": {
      const project = payload?.project || {};
      const includeModels = Boolean(payload?.include_models);
      const baseName = sanitizeFilename(project.name, "coincam_project");
      if (!includeModels) {
        const encoder = new TextEncoder();
        return {
          bytes: encoder.encode(JSON.stringify(project, null, 2)),
          mimeType: "application/json;charset=utf-8",
          filename: `${baseName}.coincam.json`,
        };
      }
      const entries = [
        {
          filename: "project.json",
          content: JSON.stringify(project, null, 2),
        },
      ];
      if (assetStore.obverse?.bytes?.byteLength) {
        entries.push({
          filename: `assets/obverse_${sanitizeFilename(assetStore.obverse.filename, "obverse.stl")}`,
          bytes: assetStore.obverse.bytes,
        });
      }
      if (assetStore.reverse?.bytes?.byteLength) {
        entries.push({
          filename: `assets/reverse_${sanitizeFilename(assetStore.reverse.filename, "reverse.stl")}`,
          bytes: assetStore.reverse.bytes,
        });
      }
      return {
        bytes: buildStoredZip(entries),
        mimeType: "application/zip",
        filename: `${baseName}.coincam.zip`,
      };
    }

    case "import-project": {
      const filename = String(payload?.filename || "project.coincam.json");
      const bytes =
        payload?.bytes instanceof Uint8Array
          ? payload.bytes
          : new Uint8Array(payload?.bytes || 0);
      if (filename.toLowerCase().endsWith(".json")) {
        const text = new TextDecoder().decode(bytes);
        const project = JSON.parse(text);
        return {
          project,
          asset_status: buildAssetStatusSummary(project),
          extracted_assets: null,
        };
      }
      throw new Error("ZIP project import is not supported in Web-Only mode; import a .coincam.json file.");
    }

    default:
      throw new Error(`Unknown cam-worker command: ${type}`);
  }
}

// Serialize async WASM/WebGPU requests inside the worker so concurrent
// func-preview + preview-relief calls never collide on WebGPU error scopes or WASM state.
let workerRequestChain = Promise.resolve();
const COALESCE_TYPES = new Set(["preview-relief", "compute-anisotropic-field"]);
const latestRequestIdByType = new Map();

self.onmessage = (ev) => {
  const msg = ev.data || {};
  const { id, type, payload } = msg;

  if (type === "cancel") {
    if (payload?.targetId !== undefined) {
      cancelledRequests.add(payload.targetId);
    } else if (id !== undefined) {
      cancelledRequests.add(id);
    }
    return;
  }

  if (COALESCE_TYPES.has(type)) {
    latestRequestIdByType.set(type, id);
  }

  workerRequestChain = workerRequestChain
    .then(async () => {
      if (COALESCE_TYPES.has(type) && latestRequestIdByType.get(type) !== id) {
        self.postMessage({ id, ok: true, result: { superseded: true } });
        return;
      }
      const result = await handleRequest(id, type, payload);
      const transfer = [];
      if (result && result.bytes instanceof Uint8Array && result.bytes.buffer instanceof ArrayBuffer) {
        transfer.push(result.bytes.buffer);
      }
      if (
        result &&
        result.data instanceof Float32Array &&
        result.data.buffer instanceof ArrayBuffer &&
        result.data.byteOffset === 0 &&
        result.data.buffer.byteLength === result.data.byteLength
      ) {
        transfer.push(result.data.buffer);
      }
      if (result && result.thumbnail_rgba instanceof Uint8ClampedArray && result.thumbnail_rgba.buffer instanceof ArrayBuffer) {
        transfer.push(result.thumbnail_rgba.buffer);
      }
      self.postMessage({ id, ok: true, result }, transfer);
    })
    .catch((err) => {
      self.postMessage({
        id,
        ok: false,
        error: {
          message: err?.message || String(err),
          code: err?.code || "WORKER_ERROR",
        },
      });
    });
};
