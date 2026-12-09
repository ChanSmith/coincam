import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { createCamBackend, normalizeFolderPath } from "./backend.js";
import {
  initFunctionUI,
  syncFunctionUIFromProject,
  functionSourceSummary,
  readFuncOverlayFromDOM,
  normalizeFuncOverlayFields,
} from "./function-ui.js";
import {
  initParametricUI,
  normalizeParametricOpFields,
  buildParametricOpHtml,
  bindParametricOpCard,
  destroyParametricEditors,
  scheduleParametricPreview,
  clearParametricPreview,
} from "./parametric-ui.js";

let backend = null;

function getActiveBackend() {
  if (typeof backend !== "undefined" && backend) return backend;
  if (typeof globalThis !== "undefined" && globalThis.__COINCAM_BACKEND__) {
    return globalThis.__COINCAM_BACKEND__;
  }
  return null;
}

// Use true CNC Z-up coordinates everywhere: X right, Y back, Z up (Z=0 is coin blank top)
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const MATERIAL_COLORS = {
  brass:    { base: new THREE.Color(0xd9a84e), metalness: 0.62, roughness: 0.34 },
  copper:   { base: new THREE.Color(0xc86d51), metalness: 0.64, roughness: 0.34 },
  silver:   { base: new THREE.Color(0xd8dee9), metalness: 0.70, roughness: 0.28 },
  gold:     { base: new THREE.Color(0xfbbf24), metalness: 0.72, roughness: 0.26 },
  aluminum: { base: new THREE.Color(0xbec8d4), metalness: 0.55, roughness: 0.38 },
};

const MATERIAL_LABELS = {
  aluminum: "Aluminum",
  brass: "Brass",
  copper: "Copper",
  silver: "Silver",
  gold: "Gold",
  default: "Default",
};

const PRESET_MAT_OPTIONS = [
  { key: "aluminum", label: "Aluminum" },
  { key: "brass", label: "Brass" },
  { key: "copper", label: "Copper" },
  { key: "silver", label: "Silver" },
  { key: "gold", label: "Gold" },
  { key: "default", label: "Default" },
];

const TOOL_CATEGORIES = [
  { key: "end_mill", label: "End Mills", singular: "end mill", addLabel: "+ End Mill" },
  { key: "ball_nose", label: "Ball Nose Mills", singular: "ball nose mill", addLabel: "+ Ball Mill" },
  { key: "engraving", label: "Engraving Bits", singular: "engraving bit", addLabel: "+ Engraving Bit" },
  { key: "chamfer", label: "Chamfering Bits", singular: "chamfer bit", addLabel: "+ Chamfer Bit" },
];

const VALID_TOOL_CATEGORIES = new Set(TOOL_CATEGORIES.map((c) => c.key));

const STRATEGY_LABELS = {
  face_top: "Face",
  waterline_rough: "Rough",
  spiral_finish: "Spiral",
  raster_finish: "Raster",
  rest_detail: "Detail",
  chamfer_rim: "Rim Chamfer",
  rim_engrave: "Rim Engrave",
  parametric_curve: "Parametric",
  anisotropic_engrave: "Anisotropic",
};

function isRadialStrategy(strategy) {
  return (
    strategy === "spiral_finish" ||
    strategy === "chamfer_rim" ||
    strategy === "rim_engrave" ||
    strategy === "face_top"
  );
}

function getOpRadialMode(op) {
  if (!op) return "default";
  return op.radial_direction || (op.spiral_outside_in ? "outside_in" : "default");
}

const Z1_MONITOR_URL_STORAGE_KEY = "coincam_z1_monitor_url";
const DEFAULT_Z1_MONITOR_URL = "http://127.0.0.1:8421";
const AUTOSAVE_STORAGE_KEY = "coincam_autosave_enabled";

function loadAutoSaveEnabled() {
  try {
    if (typeof localStorage !== "undefined") {
      const raw = localStorage.getItem(AUTOSAVE_STORAGE_KEY);
      if (raw === "false" || raw === "0") return false;
      if (raw === "true" || raw === "1") return true;
    }
  } catch (_) {
    // ignore storage errors
  }
  return true;
}

const state = {
  project: null,
  activeProjectId: null,
  autoSaveEnabled: loadAutoSaveEnabled(),
  hasUnsavedChanges: false,
  projectLibrary: [],
  projectFolders: [],
  customProjectFolders: new Set(),
  projectBrowserTab: "all",
  projectBrowserFolder: "__ALL__",
  projectBrowserSearch: "",
  selectedNewTemplateId: null,
  activeSide: "obverse",
  activeStage: "target", // "target" | "blank" | op_id
  reliefPreview: null,
  camData: { obverse: null, reverse: null },
  staleOpIds: { obverse: new Set(), reverse: new Set() },
  pathOpt: {
    obverse: { pending: new Set(), optimized: {} },
    reverse: { pending: new Set(), optimized: {} },
  },
  assetStatus: {
    obverse: { source_type: "procedural", source_filename: null, shared_two_sided: false, loaded: true },
    reverse: { source_type: "procedural", source_filename: null, shared_two_sided: false, loaded: true },
  },
  savedCommonBeforeLink: null,
  savedOpsBeforeLink: null,
  collapsedOps: new Set(),
  expandedAreaMaskOps: new Set(),
  activeAreaMaskOpId: null,
  areaDragSelect: null,
  parametricPreviewCurves: [],
  parametricPreviewOpId: null,
  collapsedTools: new Set(),
  collapsedToolGroups: new Set(),
  toolsCollapseInitialized: false,
  toolPresetTab: new Map(),
  autolevelPreview: null,
  exportedFiles: [],
  activeExportFileIdx: 0,
  lastExportThumbnailB64: null,
  exportSubsetSelected: { obverse: null, reverse: null },
  z1Status: {
    reachable: false,
    connected: false,
    state: "Offline",
    is_idle: false,
    badge: "Offline",
    z1_monitor_url: DEFAULT_Z1_MONITOR_URL,
    raw: null,
    error: null,
    checked: false,
  },
  z1Sending: false,
  z1ActiveJobId: null,
  z1ActiveJobMonitorUrl: null,
  z1CancelRequested: false,
  z1ActiveJobCancelable: false,
  z1ModalSource: "topbar",
  activeExportFilter: null,
  exportZeroAtPostFacingRim: false,
  exportZOffsetMm: 0.0,
  exportSkipToolChange: false,
  liveProbeTimer: null,
  previewTimer: null,
  previewInFlight: false,
  previewQueued: false,
  isGenerating: false,
  genAbortController: null,
  timelineEntries: [],
  timelineTotalSegs: 0,
  timelineFrac: 1.0,
  timelinePlaying: false,
  timelineLastTs: 0,
  timelineRafId: null,
  anisoPreviewMode: "brdf", // "brdf" | "colorwheel" | "standard"
  anisoViewLightAz: 90.0,
  anisoViewLightEl: 42.0,
  anisoViewContrast: 1.15,
  anisoLightGizmoVisible: true,
  anisoSweepRunning: false,
  anisoSweepMode: "orbit_light", // "orbit_light" | "rotate_coin"
  anisoSweepCoinAngleRad: 0.0,
  anisoSweepLastTs: 0,
  anisoField: null,
  anisoFieldTimer: null,
  anisoFieldInFlight: false,
  anisoFieldQueued: false,
  anisoShaderMat: null,
  anisoRelightExpanded: false,
};

function decodeFloat32B64(b64) {
  if (!b64) return new Float32Array(0);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function decodeUint8B64(b64) {
  if (!b64) return new Uint8Array(0);
  if (b64 instanceof Uint8Array) return b64;
  if (Array.isArray(b64)) return new Uint8Array(b64);
  const bin = atob(String(b64));
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function defaultAnisoDepthForTool(tool) {
  if (tool && tool.tool_type === "diamond_drag") {
    return tool.spring_loaded ? 0.50 : 0.03;
  }
  return 0.05;
}

function normalizeSideAnisoFields(s) {
  if (!s) return;
  if (s.surface_mode !== "anisotropic") s.surface_mode = "relief";
  if (!["brightness", "direct_angle", "contour_flow", "two_image_flip"].includes(s.aniso_mapping_mode)) {
    s.aniso_mapping_mode = "direct_angle";
  }
  s.aniso_light_azimuth_deg = parseNum(s.aniso_light_azimuth_deg, 90.0);
  s.aniso_angle_min_deg = parseNum(s.aniso_angle_min_deg, 0.0);
  s.aniso_angle_max_deg = parseNum(s.aniso_angle_max_deg, 180.0);
  s.aniso_contour_perpendicular = Boolean(s.aniso_contour_perpendicular);
  s.aniso_relight_enabled = s.aniso_relight_enabled === undefined ? false : Boolean(s.aniso_relight_enabled);
  s.aniso_relight_azimuth_deg = parseNum(s.aniso_relight_azimuth_deg, 45.0);
  s.aniso_relight_elevation_deg = parseNum(s.aniso_relight_elevation_deg, 45.0);
  s.aniso_relight_ambient = parseNum(s.aniso_relight_ambient, 0.15);
  s.aniso_relight_diffuse = parseNum(s.aniso_relight_diffuse, 0.70);
  s.aniso_relight_specular = parseNum(s.aniso_relight_specular, 0.35);
  s.aniso_relight_shininess = parseNum(s.aniso_relight_shininess, 24.0);
  s.aniso_relight_contrast = parseNum(s.aniso_relight_contrast, 1.0);
  if (!["adaptive_interleaved", "smooth_blend"].includes(s.aniso_flip_mode)) {
    s.aniso_flip_mode = "smooth_blend";
  }
  s.aniso_flip_cell_mm = parseNum(s.aniso_flip_cell_mm, 0.50);
  s.aniso_flip_angle_a_deg = parseNum(s.aniso_flip_angle_a_deg, 0.0);
  s.aniso_flip_angle_b_deg = parseNum(s.aniso_flip_angle_b_deg, 90.0);
  s.aniso_flip_dark_thresh = parseNum(s.aniso_flip_dark_thresh, 0.08);
  s.aniso_flip_skip_dark = Boolean(s.aniso_flip_skip_dark);
  s.aniso_image_b_filename =
    typeof s.aniso_image_b_filename === "string" && s.aniso_image_b_filename.trim()
      ? s.aniso_image_b_filename
      : null;
  s.aniso_image_b_scale_pct = parseNum(s.aniso_image_b_scale_pct, 100.0);
  s.aniso_image_b_offset_x = parseNum(s.aniso_image_b_offset_x, 0.0);
  s.aniso_image_b_offset_y = parseNum(s.aniso_image_b_offset_y, 0.0);
  s.aniso_image_b_rotate_deg = parseNum(s.aniso_image_b_rotate_deg, 0.0);
  s.aniso_image_b_invert = Boolean(s.aniso_image_b_invert);
  s.aniso_island_random_enabled = Boolean(s.aniso_island_random_enabled);
  if (!["offset", "flat"].includes(s.aniso_island_mode)) {
    s.aniso_island_mode = "offset";
  }
  s.aniso_island_threshold = Math.max(0.0, Math.min(1.0, parseNum(s.aniso_island_threshold, 0.12)));
  s.aniso_island_seed = Math.max(0, Math.min(999999, Math.round(parseNum(s.aniso_island_seed, 42))));
}

function normalizeOpAnisoFields(op) {
  if (!op) return;
  if (!["stripe_phasor", "streamlines"].includes(op.aniso_algorithm)) {
    op.aniso_algorithm = "stripe_phasor";
  }
  op.aniso_engrave_depth_mm = parseNum(op.aniso_engrave_depth_mm, 0.03);
  op.aniso_depth_mod_mm = parseNum(op.aniso_depth_mod_mm, 0.0);
  if (!["all", "field_only", "model_only", "rim_only"].includes(op.aniso_region_mask)) {
    op.aniso_region_mask = "all";
  }
  op.aniso_field_threshold = parseNum(op.aniso_field_threshold, 0.08);
  op.aniso_skip_dark_bg = Boolean(op.aniso_skip_dark_bg);
  op.aniso_dark_threshold = clampNum(parseNum(op.aniso_dark_threshold, 0.12), 0.0, 1.0);
  op.aniso_clearance_mm = parseNum(op.aniso_clearance_mm, 0.25);
  if (!["side_input", "preset", "image"].includes(op.aniso_source)) {
    op.aniso_source = "side_input";
  }
  if (!["sunburst", "concentric", "swirl", "wave", "checker", "guilloche"].includes(op.aniso_preset)) {
    op.aniso_preset = "sunburst";
  }
  op.aniso_preset_freq = parseNum(op.aniso_preset_freq, 6.0);
  if (op.aniso_image_filename === undefined) op.aniso_image_filename = null;
  if (op.aniso_mapping_mode === undefined) op.aniso_mapping_mode = null;
  if (op.aniso_light_azimuth_deg === undefined) op.aniso_light_azimuth_deg = null;
  op.aniso_stitch_tol_mm = parseNum(op.aniso_stitch_tol_mm, 0.15);
  op.aniso_drape_on_relief = op.aniso_drape_on_relief !== false;
}

function ensureDiamondDragTools(project) {
  if (!project || !Array.isArray(project.tools)) return;
  const maxSlot = project.tools.reduce((m, t) => Math.max(m, parseNum(t.tool_number, 0)), 0);
  let nextSlot = Math.min(99, maxSlot + 1);
  const ensureOne = (spec) => {
    if (!project.tools.some((t) => t.id === spec.id)) {
      project.tools.push({ ...spec, tool_number: nextSlot });
      nextSlot = Math.min(99, nextSlot + 1);
    }
  };
  ensureOne({
    id: "diamond_drag_rigid",
    name: "Diamond Drag (Rigid / Non-Spring)",
    category: "engraving",
    tool_type: "diamond_drag",
    spring_loaded: false,
    diameter: 3.175,
    tip_diameter: 0.05,
    included_angle_deg: 120.0,
    flute_length: 10.0,
    flutes: 1,
    default_rpm: 0,
    default_feed_xy: 350.0,
    default_feed_z: 100.0,
    default_stepdown: 0.03,
    default_stepover: 0.08,
    material_presets: {
      aluminum: { rpm: 0, feed_xy: 420.0, feed_z: 120.0, stepdown: 0.03, stepover: 0.08 },
      brass: { rpm: 0, feed_xy: 350.0, feed_z: 100.0, stepdown: 0.03, stepover: 0.08 },
      copper: { rpm: 0, feed_xy: 320.0, feed_z: 90.0, stepdown: 0.03, stepover: 0.08 },
      silver: { rpm: 0, feed_xy: 340.0, feed_z: 100.0, stepdown: 0.03, stepover: 0.08 },
      gold: { rpm: 0, feed_xy: 340.0, feed_z: 100.0, stepdown: 0.03, stepover: 0.08 },
    },
  });
  ensureOne({
    id: "diamond_drag_spring",
    name: "Diamond Drag (Spring-Loaded)",
    category: "engraving",
    tool_type: "diamond_drag",
    spring_loaded: true,
    diameter: 3.175,
    tip_diameter: 0.05,
    included_angle_deg: 120.0,
    flute_length: 10.0,
    flutes: 1,
    default_rpm: 0,
    default_feed_xy: 400.0,
    default_feed_z: 120.0,
    default_stepdown: 0.50,
    default_stepover: 0.08,
    material_presets: {
      aluminum: { rpm: 0, feed_xy: 450.0, feed_z: 140.0, stepdown: 0.50, stepover: 0.08 },
      brass: { rpm: 0, feed_xy: 400.0, feed_z: 120.0, stepdown: 0.50, stepover: 0.08 },
      copper: { rpm: 0, feed_xy: 360.0, feed_z: 100.0, stepdown: 0.50, stepover: 0.08 },
      silver: { rpm: 0, feed_xy: 380.0, feed_z: 110.0, stepdown: 0.50, stepover: 0.08 },
      gold: { rpm: 0, feed_xy: 380.0, feed_z: 110.0, stepdown: 0.50, stepover: 0.08 },
    },
  });
}

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatDuration(sec) {
  if (!sec || sec < 1) return "<1s";
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  if (m >= 60) {
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m`;
  }
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function formatByteSize(bytes) {
  const n = Math.max(0, Number(bytes) || 0);
  if (n < 1024) return `${Math.round(n)} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function setBusy(busy, msg = "Working...") {
  const el = document.getElementById("busyOverlay");
  const msgEl = document.getElementById("busyMessage");
  if (msgEl) msgEl.textContent = msg;
  if (el) el.style.display = busy ? "flex" : "none";
}

const _viewportActivities = new Map();
const _viewportActivityTimers = new Map();

function _renderViewportBusyPill() {
  const pill = document.getElementById("viewportBusyPill");
  const textEl = document.getElementById("viewportBusyText");
  if (!pill || !textEl) return;
  if (_viewportActivities.size === 0) {
    pill.style.display = "none";
    return;
  }
  const latestMsg = Array.from(_viewportActivities.values()).pop() || "Updating preview…";
  textEl.textContent = latestMsg;
  pill.style.display = "inline-flex";
}

function setViewportActivity(key, active, msg = "Updating preview…", { delayMs = 0 } = {}) {
  const existingTimer = _viewportActivityTimers.get(key);
  if (existingTimer) {
    clearTimeout(existingTimer);
    _viewportActivityTimers.delete(key);
  }
  if (!active) {
    _viewportActivities.delete(key);
    _renderViewportBusyPill();
    return;
  }
  if (delayMs > 0) {
    const t = setTimeout(() => {
      _viewportActivityTimers.delete(key);
      _viewportActivities.set(key, msg);
      _renderViewportBusyPill();
    }, delayMs);
    _viewportActivityTimers.set(key, t);
  } else {
    _viewportActivities.set(key, msg);
    _renderViewportBusyPill();
  }
}

function showToast(msg, level = "info") {
  const wrap = document.getElementById("toastContainer");
  if (!wrap) return;
  const item = document.createElement("div");
  item.className =
    level === "error"
      ? "toast-msg toast-error"
      : level === "warn"
      ? "toast-msg toast-warn"
      : "toast-msg";
  if (level === "error") {
    item.style.borderColor = "var(--danger)";
  } else if (level === "warn") {
    item.style.borderColor = "#f59e0b";
  }
  item.textContent = msg;
  wrap.appendChild(item);
  requestAnimationFrame(() => item.classList.add("visible"));
  const durationMs = level === "warn" ? 6000 : level === "error" ? 4200 : 2600;
  setTimeout(() => {
    item.classList.remove("visible");
    setTimeout(() => item.remove(), 200);
  }, durationMs);
}

function toast(msg, level = "info") {
  showToast(msg, level);
}

function generateUniqueId(prefix, existingItems = []) {
  const used = new Set(existingItems.map((x) => x.id));
  let candidate = "";
  do {
    candidate = `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
  } while (used.has(candidate));
  return candidate;
}

function fmtCompactNum(val, fallback = 0.1) {
  const n = Number.isFinite(Number(val)) ? Number(val) : fallback;
  return parseFloat(n.toFixed(3)).toString();
}

function getToolCategory(t) {
  if (!t) return "end_mill";
  if (t.category && VALID_TOOL_CATEGORIES.has(t.category)) {
    return t.category;
  }
  if (t.tool_type === "flat") return "end_mill";
  if (t.tool_type === "ball" || t.tool_type === "tapered_ball") return "ball_nose";
  if (t.tool_type === "diamond_drag") return "engraving";
  if (t.tool_type === "v_engrave") {
    if (
      String(t.name || "").toLowerCase().includes("chamfer") ||
      Number(t.included_angle_deg) >= 80
    ) {
      return "chamfer";
    }
    return "engraving";
  }
  return "end_mill";
}

function formatToolGeometryTag(t) {
  const d = fmtCompactNum(t.diameter, 3.175);
  if (t.tool_type === "flat") return `Flat Ø${d}`;
  if (t.tool_type === "ball") return `Ball Ø${d}`;
  if (t.tool_type === "diamond_drag") {
    return t.spring_loaded ? "Diamond Drag (Spring)" : "Diamond Drag (Rigid)";
  }
  const ang = fmtCompactNum(t.included_angle_deg, 30);
  const tip = fmtCompactNum(t.tip_diameter, 0.1);
  if (t.tool_type === "v_engrave") {
    if (getToolCategory(t) === "chamfer") return `Chamfer ${ang}° Ø${tip}`;
    return `V ${ang}° Ø${tip}`;
  }
  return `Taper ${ang}° Ø${tip}`;
}

// ============================================================================
// THREE.JS 3D VIEWPORT SETUP (WITH STUDIO PMREM ENVIRONMENT)
// ============================================================================
const container = document.getElementById("threeContainer");
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(38, 1, 0.2, 1000);
camera.position.set(0, -50, 48);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
container.appendChild(renderer.domElement);

// Studio environment reflections so metallic coins show crisp micro-relief detail!
const pmremGenerator = new THREE.PMREMGenerator(renderer);
scene.environment = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.75;

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 0, -0.5);

// High-contrast grazing studio lighting to bring out shallow coin reliefs
const hemiLight = new THREE.HemisphereLight(0xe0f2fe, 0x1e293b, 0.75);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfffbeb, 2.2);
keyLight.position.set(32, -38, 30);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 1.1);
fillLight.position.set(-36, 32, 22);
scene.add(fillLight);

// Reference XY Grid below blank bottom
const refGrid = new THREE.GridHelper(100, 20, 0x334155, 0x1e293b);
refGrid.rotation.x = Math.PI / 2;
refGrid.position.z = -3.05;
scene.add(refGrid);

// Origin Axes triad at (0,0,0.05)
const axesHelper = new THREE.AxesHelper(8);
axesHelper.position.z = 0.05;
scene.add(axesHelper);

// Scene Groups
const coinGroup = new THREE.Group();
const toolpathGroup = new THREE.Group();
const toolMarkerGroup = new THREE.Group();
const probeGroup = new THREE.Group();
const areaMaskOverlayGroup = new THREE.Group();
const parametricPreviewGroup = new THREE.Group();
const anisoLightGizmoGroup = new THREE.Group();
anisoLightGizmoGroup.visible = false;
scene.add(coinGroup);
scene.add(toolpathGroup);
scene.add(toolMarkerGroup);
scene.add(probeGroup);
scene.add(areaMaskOverlayGroup);
scene.add(parametricPreviewGroup);
scene.add(anisoLightGizmoGroup);

const anisoLightGizmoParts = {
  orbGroup: null,
  rayLine: null,
  rayPositions: null,
  arrowCone: null,
  azRing: null,
  dropLine: null,
  dropPositions: null,
  radialLine: null,
  radialPositions: null,
  groundDot: null,
  upVec: new THREE.Vector3(0, 1, 0),
  tmpDir: new THREE.Vector3(),
};

(function initAnisoLightGizmo() {
  // Glowing warm-gold Light Orb (bright core + amber mid-glow + translucent outer halo)
  const orbGroup = new THREE.Group();
  const coreMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.4, 24, 18),
    new THREE.MeshBasicMaterial({ color: 0xfffbeb })
  );
  const midGlowMesh = new THREE.Mesh(
    new THREE.SphereGeometry(1.9, 24, 18),
    new THREE.MeshBasicMaterial({
      color: 0xfde047,
      transparent: true,
      opacity: 0.52,
      depthWrite: false,
    })
  );
  const outerHaloMesh = new THREE.Mesh(
    new THREE.SphereGeometry(2.8, 24, 18),
    new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    })
  );
  orbGroup.add(coreMesh, midGlowMesh, outerHaloMesh);
  anisoLightGizmoGroup.add(orbGroup);

  // Crisp light-ray line from orb toward coin center (0, 0, 0)
  const rayPositions = new Float32Array(6);
  const rayGeom = new THREE.BufferGeometry();
  rayGeom.setAttribute("position", new THREE.BufferAttribute(rayPositions, 3));
  const rayMat = new THREE.LineBasicMaterial({
    color: 0xfbbf24,
    transparent: true,
    opacity: 0.88,
  });
  const rayLine = new THREE.Line(rayGeom, rayMat);
  rayLine.frustumCulled = false;
  anisoLightGizmoGroup.add(rayLine);

  // Small arrowhead cone pointing toward coin center (0, 0, 0)
  const arrowGeom = new THREE.ConeGeometry(0.75, 2.2, 18);
  const arrowMat = new THREE.MeshBasicMaterial({
    color: 0xfde047,
    transparent: true,
    opacity: 0.92,
  });
  const arrowCone = new THREE.Mesh(arrowGeom, arrowMat);
  anisoLightGizmoGroup.add(arrowCone);

  // Horizontal azimuth reference ring at z = 0 (unit circle scaled by orbitR)
  const ringSegs = 96;
  const ringPts = [];
  for (let i = 0; i <= ringSegs; i++) {
    const a = (i / ringSegs) * Math.PI * 2;
    ringPts.push(new THREE.Vector3(Math.cos(a), Math.sin(a), 0));
  }
  const azRingGeom = new THREE.BufferGeometry().setFromPoints(ringPts);
  const azRingMat = new THREE.LineBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.28,
  });
  const azRing = new THREE.Line(azRingGeom, azRingMat);
  anisoLightGizmoGroup.add(azRing);

  // Vertical drop-line from orb (lx, ly, lz) straight down to XY plane (lx, ly, 0)
  const dropPositions = new Float32Array(6);
  const dropGeom = new THREE.BufferGeometry();
  dropGeom.setAttribute("position", new THREE.BufferAttribute(dropPositions, 3));
  const dropMat = new THREE.LineBasicMaterial({
    color: 0xfbbf24,
    transparent: true,
    opacity: 0.42,
  });
  const dropLine = new THREE.Line(dropGeom, dropMat);
  dropLine.frustumCulled = false;
  anisoLightGizmoGroup.add(dropLine);

  // Subtle horizontal azimuth radial line on z = 0 from origin to ground projection (lx, ly, 0)
  const radialPositions = new Float32Array(6);
  const radialGeom = new THREE.BufferGeometry();
  radialGeom.setAttribute("position", new THREE.BufferAttribute(radialPositions, 3));
  const radialMat = new THREE.LineBasicMaterial({
    color: 0xf59e0b,
    transparent: true,
    opacity: 0.3,
  });
  const radialLine = new THREE.Line(radialGeom, radialMat);
  radialLine.frustumCulled = false;
  anisoLightGizmoGroup.add(radialLine);

  // Small ground-plane anchor dot at (lx, ly, 0)
  const groundDot = new THREE.Mesh(
    new THREE.SphereGeometry(0.45, 12, 10),
    new THREE.MeshBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.75,
    })
  );
  anisoLightGizmoGroup.add(groundDot);

  anisoLightGizmoParts.orbGroup = orbGroup;
  anisoLightGizmoParts.rayLine = rayLine;
  anisoLightGizmoParts.rayPositions = rayPositions;
  anisoLightGizmoParts.arrowCone = arrowCone;
  anisoLightGizmoParts.azRing = azRing;
  anisoLightGizmoParts.dropLine = dropLine;
  anisoLightGizmoParts.dropPositions = dropPositions;
  anisoLightGizmoParts.radialLine = radialLine;
  anisoLightGizmoParts.radialPositions = radialPositions;
  anisoLightGizmoParts.groundDot = groundDot;
})();

function updateAnisoLightGizmo() {
  if (!anisoLightGizmoParts.orbGroup) return;
  const visible =
    typeof shouldShowAnisoViewport === "function" &&
    shouldShowAnisoViewport() &&
    state.anisoPreviewMode === "brdf" &&
    Boolean(state.anisoLightGizmoVisible);
  anisoLightGizmoGroup.visible = visible;
  if (!visible) return;

  const coinRadius = Math.max(5.0, (Number(state.project?.blank?.diameter) || 40.0) * 0.5);
  const orbitR = Math.max(18.0, coinRadius * 1.38);

  const azRad = (Number(state.anisoViewLightAz || 0) * Math.PI) / 180.0;
  const elRad = (Number(state.anisoViewLightEl || 42) * Math.PI) / 180.0;

  // Exact match with shader L = (cos(el)*cos(az), cos(el)*sin(az), sin(el)) in Z-up world space
  const dirX = Math.cos(elRad) * Math.cos(azRad);
  const dirY = Math.cos(elRad) * Math.sin(azRad);
  const dirZ = Math.sin(elRad);

  const lx = dirX * orbitR;
  const ly = dirY * orbitR;
  const lz = dirZ * orbitR;

  anisoLightGizmoParts.orbGroup.position.set(lx, ly, lz);

  // Ray line from orb toward coin center, stopping cleanly at arrowhead base
  const arrowTipDist = Math.max(2.2, coinRadius * 0.14);
  const arrowHalfH = 1.1;
  const arrowCenterDist = arrowTipDist + arrowHalfH;
  const rayStartDist = Math.max(arrowCenterDist + 1.2, orbitR - 1.5);
  const rp = anisoLightGizmoParts.rayPositions;
  rp[0] = dirX * rayStartDist;
  rp[1] = dirY * rayStartDist;
  rp[2] = dirZ * rayStartDist;
  rp[3] = dirX * arrowCenterDist;
  rp[4] = dirY * arrowCenterDist;
  rp[5] = dirZ * arrowCenterDist;
  anisoLightGizmoParts.rayLine.geometry.attributes.position.needsUpdate = true;

  // Arrowhead cone positioned near coin center, pointing inward (-dir) toward (0, 0, 0)
  anisoLightGizmoParts.arrowCone.position.set(
    dirX * arrowCenterDist,
    dirY * arrowCenterDist,
    dirZ * arrowCenterDist
  );
  anisoLightGizmoParts.tmpDir.set(-dirX, -dirY, -dirZ).normalize();
  anisoLightGizmoParts.arrowCone.quaternion.setFromUnitVectors(
    anisoLightGizmoParts.upVec,
    anisoLightGizmoParts.tmpDir
  );

  // Horizontal azimuth ring at z = 0 scaled to orbitR
  anisoLightGizmoParts.azRing.scale.set(orbitR, orbitR, 1);
  anisoLightGizmoParts.azRing.position.set(0, 0, 0.06);

  // Vertical drop-line from orb down to XY plane (z = 0.06)
  const dp = anisoLightGizmoParts.dropPositions;
  dp[0] = lx;
  dp[1] = ly;
  dp[2] = lz;
  dp[3] = lx;
  dp[4] = ly;
  dp[5] = 0.06;
  anisoLightGizmoParts.dropLine.geometry.attributes.position.needsUpdate = true;

  // Radial ground line on XY plane from origin to ground projection (lx, ly, 0.06)
  const radP = anisoLightGizmoParts.radialPositions;
  radP[0] = 0;
  radP[1] = 0;
  radP[2] = 0.06;
  radP[3] = lx;
  radP[4] = ly;
  radP[5] = 0.06;
  anisoLightGizmoParts.radialLine.geometry.attributes.position.needsUpdate = true;

  anisoLightGizmoParts.groundDot.position.set(lx, ly, 0.06);
}

function resetAnisoCoinRotation() {
  state.anisoSweepCoinAngleRad = 0.0;
  if (coinGroup) coinGroup.rotation.z = 0.0;
  if (toolpathGroup) toolpathGroup.rotation.z = 0.0;
}

function updateAnisoSweepUI() {
  const gizmoBtn = document.getElementById("anisoGizmoToggle");
  if (gizmoBtn) {
    const on = Boolean(state.anisoLightGizmoVisible);
    gizmoBtn.classList.toggle("active", on);
    gizmoBtn.setAttribute("aria-pressed", on ? "true" : "false");
  }
  const sweepBtn = document.getElementById("anisoSweepToggle");
  if (sweepBtn) {
    const running = Boolean(state.anisoSweepRunning);
    sweepBtn.textContent = running ? "⏸ Stop" : "▶ Sweep";
    sweepBtn.classList.toggle("active", running);
    sweepBtn.classList.toggle("sweep-running", running);
    sweepBtn.setAttribute("aria-pressed", running ? "true" : "false");
  }
  const modeSel = document.getElementById("anisoSweepMode");
  if (modeSel && modeSel.value !== state.anisoSweepMode) {
    modeSel.value = state.anisoSweepMode;
  }
}

function stopAnisoSweep() {
  state.anisoSweepRunning = false;
  state.anisoSweepLastTs = 0;
  resetAnisoCoinRotation();
  updateAnisoSweepUI();
}

(function initToolMarker() {
  toolMarkerGroup.visible = false;
  const coneHeight = 3.2;
  const coneGeom = new THREE.ConeGeometry(0.55, coneHeight, 24);
  coneGeom.rotateX(-Math.PI / 2);
  coneGeom.translate(0, 0, coneHeight * 0.5);
  const coneMat = new THREE.MeshStandardMaterial({
    color: 0xfacc15,
    emissive: 0x78350f,
    emissiveIntensity: 0.45,
    metalness: 0.7,
    roughness: 0.25,
  });
  toolMarkerGroup.add(new THREE.Mesh(coneGeom, coneMat));

  const shankGeom = new THREE.CylinderGeometry(0.45, 0.45, 4.0, 20);
  shankGeom.rotateX(Math.PI / 2);
  shankGeom.translate(0, 0, coneHeight + 2.0);
  const shankMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0e7490,
    emissiveIntensity: 0.35,
    metalness: 0.5,
    roughness: 0.3,
  });
  toolMarkerGroup.add(new THREE.Mesh(shankGeom, shankMat));

  const ringGeom = new THREE.RingGeometry(0.35, 0.62, 24);
  ringGeom.translate(0, 0, 0.04);
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.85,
  });
  toolMarkerGroup.add(new THREE.Mesh(ringGeom, ringMat));
})();

function updateToolMarker(x, y, z, visible = true) {
  if (typeof toolMarkerGroup === "undefined") return;
  toolMarkerGroup.position.set(x || 0, y || 0, z || 0);
  toolMarkerGroup.visible = Boolean(visible);
}

function resizeViewport() {
  const w = container.clientWidth || 800;
  const h = container.clientHeight || 600;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
}
window.addEventListener("resize", resizeViewport);

function animate(ts) {
  requestAnimationFrame(animate);
  if (state.anisoSweepRunning) {
    const canSweep =
      typeof shouldShowAnisoViewport === "function" &&
      shouldShowAnisoViewport() &&
      state.anisoPreviewMode === "brdf";
    if (!canSweep) {
      stopAnisoSweep();
    } else {
      const now = typeof ts === "number" ? ts : performance.now();
      const dt = state.anisoSweepLastTs > 0 ? Math.min(0.1, Math.max(0, (now - state.anisoSweepLastTs) / 1000.0)) : 0;
      state.anisoSweepLastTs = now;
      if (dt > 0) {
        const degDelta = dt * 45.0;
        if (state.anisoSweepMode === "rotate_coin") {
          state.anisoSweepCoinAngleRad = (state.anisoSweepCoinAngleRad + (degDelta * Math.PI) / 180.0) % (Math.PI * 2);
          coinGroup.rotation.z = state.anisoSweepCoinAngleRad;
          toolpathGroup.rotation.z = state.anisoSweepCoinAngleRad;
        } else {
          if (state.anisoSweepCoinAngleRad !== 0) resetAnisoCoinRotation();
          state.anisoViewLightAz = (Number(state.anisoViewLightAz || 0) + degDelta) % 360.0;
          const azEl = document.getElementById("anisoViewLightAz");
          const azVal = document.getElementById("anisoViewLightAzVal");
          const roundedAz = Math.round(state.anisoViewLightAz) % 360;
          if (azEl) azEl.value = String(roundedAz);
          if (azVal) azVal.textContent = `${roundedAz}°`;
          updateAnisoShaderUniforms();
        }
      }
    }
  }
  controls.update();
  renderer.render(scene, camera);
}

function disposeGroup(grp) {
  while (grp.children.length > 0) {
    const obj = grp.children.pop();
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
  }
}

function buildAnnularCapMesh(rInnerVal, rOuterVal, zVal, shadeVal, matCfg, segs = 192) {
  if (rOuterVal - rInnerVal < 1e-4) return null;
  const geom = new THREE.RingGeometry(rInnerVal, rOuterVal, segs, 1);
  geom.translate(0, 0, zVal);
  const col = new THREE.Color(
    Math.min(1.0, matCfg.base.r * shadeVal),
    Math.min(1.0, matCfg.base.g * shadeVal),
    Math.min(1.0, matCfg.base.b * shadeVal)
  );
  const mat = new THREE.MeshStandardMaterial({
    color: col,
    metalness: matCfg.metalness,
    roughness: matCfg.roughness,
    side: THREE.DoubleSide,
  });
  return new THREE.Mesh(geom, mat);
}

function buildVerticalStepWallMesh(
  rWall,
  zLowVal,
  zHighVal,
  shadeLow,
  shadeHigh,
  matCfg,
  faceInward = true,
  segs = 192
) {
  const z0 = Math.min(zLowVal, zHighVal);
  const z1 = Math.max(zLowVal, zHighVal);
  if (z1 - z0 < 1e-4 || rWall <= 0.05) return null;

  const vCount = (segs + 1) * 2;
  const pos = new Float32Array(vCount * 3);
  const nrm = new Float32Array(vCount * 3);
  const col = new Float32Array(vCount * 3);

  const c0r = Math.min(1.0, matCfg.base.r * shadeLow);
  const c0g = Math.min(1.0, matCfg.base.g * shadeLow);
  const c0b = Math.min(1.0, matCfg.base.b * shadeLow);
  const c1r = Math.min(1.0, matCfg.base.r * shadeHigh);
  const c1g = Math.min(1.0, matCfg.base.g * shadeHigh);
  const c1b = Math.min(1.0, matCfg.base.b * shadeHigh);
  const nSign = faceInward ? -1.0 : 1.0;

  for (let k = 0; k <= segs; k++) {
    const th = (k / segs) * Math.PI * 2;
    const ct = Math.cos(th);
    const st = Math.sin(th);
    const b = 2 * k * 3;
    const t = (2 * k + 1) * 3;
    pos[b] = rWall * ct;
    pos[b + 1] = rWall * st;
    pos[b + 2] = z0;
    pos[t] = rWall * ct;
    pos[t + 1] = rWall * st;
    pos[t + 2] = z1;

    nrm[b] = nSign * ct;
    nrm[b + 1] = nSign * st;
    nrm[b + 2] = 0.0;
    nrm[t] = nSign * ct;
    nrm[t + 1] = nSign * st;
    nrm[t + 2] = 0.0;

    col[b] = c0r;
    col[b + 1] = c0g;
    col[b + 2] = c0b;
    col[t] = c1r;
    col[t + 1] = c1g;
    col[t + 2] = c1b;
  }

  const idxArr = new Uint16Array(segs * 6);
  for (let k = 0; k < segs; k++) {
    const b0 = 2 * k;
    const t0 = b0 + 1;
    const b1 = b0 + 2;
    const t1 = b0 + 3;
    const o = k * 6;
    if (faceInward) {
      idxArr[o] = b0;
      idxArr[o + 1] = t1;
      idxArr[o + 2] = b1;
      idxArr[o + 3] = b0;
      idxArr[o + 4] = t0;
      idxArr[o + 5] = t1;
    } else {
      idxArr[o] = b0;
      idxArr[o + 1] = b1;
      idxArr[o + 2] = t1;
      idxArr[o + 3] = b0;
      idxArr[o + 4] = t1;
      idxArr[o + 5] = t0;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geom.setIndex(new THREE.BufferAttribute(idxArr, 1));

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    metalness: matCfg.metalness,
    roughness: Math.min(0.48, matCfg.roughness + 0.05),
    side: THREE.DoubleSide,
  });
  return new THREE.Mesh(geom, mat);
}

function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return 0.0;
  if (n === 1) return sorted[0];
  const pos = Math.max(0.0, Math.min(n - 1, q * (n - 1)));
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

// Analyze radial stock height profile on simulated-stock stages with an active coin rim.
// Recovers sub-cell axisymmetric rim wall / bevel profile across 360 deg and locates the
// clean interior toe radius rRimToe strictly inside steep rim cliffs/cones/fillets.
function analyzeSimulatedPolarRimProfile(
  zArr,
  vertexR,
  gw,
  gh,
  rInner,
  cutR,
  radius,
  cellSize
) {
  if (!zArr || zArr.length !== gw * gh || rInner <= 0.35 || cutR - rInner <= 1e-4) {
    return null;
  }

  const rProfileMin = Math.max(0.0, rInner - 0.90);
  const drBin = Math.max(0.025, Math.min(0.032, 0.18 * cellSize));
  const nBins = Math.max(8, Math.ceil((radius - rProfileMin) / drBin) + 1);
  const bins = Array.from({ length: nBins }, () => []);

  const rCapLo = Math.min(cutR - 0.02, rInner + 0.05);
  const rCapHi = Math.max(
    rCapLo + 0.04,
    Math.min(cutR - 0.02, Math.max(rInner + 0.15, cutR - 0.15))
  );
  const rPockLo = Math.max(0.0, rInner - 0.65);
  const rPockHi = Math.max(rPockLo + 0.05, Math.max(0.05, rInner - 0.25));

  const capSamples = [];
  const pocketSamples = [];
  const total = gw * gh;

  for (let idx = 0; idx < total; idx++) {
    const r = vertexR[idx];
    if (r < Math.min(rProfileMin, rPockLo) || r > radius + 0.25 * drBin) continue;
    const zv = zArr[idx];
    if (!Number.isFinite(zv)) continue;

    if (r >= rProfileMin && r <= radius + 0.25 * drBin) {
      const b = Math.min(nBins - 1, Math.max(0, Math.floor((r - rProfileMin) / drBin)));
      bins[b].push(zv);
    }
    if (r >= rCapLo && r <= rCapHi) {
      capSamples.push(zv);
    } else if (r >= rPockLo && r <= rPockHi) {
      pocketSamples.push(zv);
    }
  }

  if (capSamples.length < 4 || pocketSamples.length < 4) return null;
  capSamples.sort((a, b) => a - b);
  pocketSamples.sort((a, b) => a - b);

  const zRimCapMed = quantileSorted(capSamples, 0.5);
  const zPocketMed = quantileSorted(pocketSamples, 0.5);
  const zPocketQ20 = quantileSorted(pocketSamples, 0.2);
  const rimStepMed = zRimCapMed - zPocketMed;
  const rimStepRef = rimStepMed > 0.03 ? rimStepMed : zRimCapMed - zPocketQ20;
  if (rimStepRef <= 0.03) {
    return null;
  }
  const zPocketFloorEst = rimStepMed > 0.03 ? zPocketMed : zPocketQ20;

  const binMed = new Float32Array(nBins);
  const hasBin = new Uint8Array(nBins);
  for (let b = 0; b < nBins; b++) {
    const arr = bins[b];
    if (arr.length > 0) {
      arr.sort((x, y) => x - y);
      binMed[b] = quantileSorted(arr, 0.5);
      hasBin[b] = 1;
    }
  }

  let firstValid = -1;
  for (let b = 0; b < nBins; b++) {
    if (hasBin[b]) {
      firstValid = b;
      break;
    }
  }
  if (firstValid < 0) return null;
  for (let b = 0; b < firstValid; b++) binMed[b] = binMed[firstValid];

  let prevValid = firstValid;
  for (let b = firstValid + 1; b < nBins; b++) {
    if (hasBin[b]) {
      if (b > prevValid + 1) {
        const z0 = binMed[prevValid];
        const z1 = binMed[b];
        const span = b - prevValid;
        for (let k = prevValid + 1; k < b; k++) {
          binMed[k] = z0 + ((k - prevValid) / span) * (z1 - z0);
        }
      }
      prevValid = b;
    }
  }
  for (let b = prevValid + 1; b < nBins; b++) binMed[b] = binMed[prevValid];

  // Guard outermost ~blank_mask boundary bins against nearest-neighbor bounce on Op 5 outer chamfer
  const rGuardStart = radius - Math.max(0.045, 0.35 * cellSize);
  const rTrendLo = Math.max(rInner + 0.05, rGuardStart - 0.14);
  const bGuard = Math.max(2, Math.min(nBins - 1, Math.floor((rGuardStart - rProfileMin) / drBin)));
  const bTrendLo = Math.max(0, Math.min(bGuard - 1, Math.floor((rTrendLo - rProfileMin) / drBin)));
  let outerChamferExactZ = null;
  let outerChamferGuardR = radius;
  if (bGuard > bTrendLo) {
    const bevelSlope = (binMed[bGuard] - binMed[bTrendLo]) / ((bGuard - bTrendLo) * drBin);
    if (bevelSlope < -0.2 && binMed[bGuard] < zRimCapMed - 0.012) {
      const rG = rProfileMin + (bGuard + 0.5) * drBin;
      outerChamferGuardR = rG;
      outerChamferExactZ = Math.max(
        Math.min(zPocketFloorEst, zRimCapMed - 2.0),
        binMed[bGuard] + bevelSlope * (radius - rG)
      );
      for (let b = bGuard + 1; b < nBins; b++) {
        const rB = Math.min(radius, rProfileMin + (b + 0.5) * drBin);
        const zExtrap = binMed[bGuard] + bevelSlope * (rB - rG);
        binMed[b] = Math.max(
          Math.min(zPocketFloorEst, zRimCapMed - 2.0),
          Math.min(binMed[b - 1], zExtrap)
        );
      }
    } else {
      for (let b = bGuard + 1; b < nBins; b++) {
        if (!hasBin[b] || bins[b].length < 8) {
          binMed[b] = binMed[b - 1];
        }
      }
    }
  }

  // Walk radially inward from rInner through Z_med(r_bin) to find steep rim-wall toe radius rRimToe
  const rToeSearchMin = Math.max(0.2, rInner - 0.72);
  const bInner = Math.min(nBins - 2, Math.max(1, Math.floor((rInner - rProfileMin) / drBin)));
  const bMin = Math.max(1, Math.floor((rToeSearchMin - rProfileMin) / drBin));
  const zUpperShelfThresh = zRimCapMed - 0.22 * rimStepRef;

  let bToe = bInner;
  let bSteepFoot = bInner;
  let gentleRun = 0;

  for (let b = bInner; b >= bMin; b--) {
    const s1 = (binMed[b + 1] - binMed[b]) / drBin;
    const s2 = (binMed[Math.min(nBins - 1, b + 1)] - binMed[Math.max(0, b - 1)]) / (2.0 * drBin);
    const slope = Math.max(s1, s2);

    if (binMed[b] >= zUpperShelfThresh) {
      bToe = b - 1;
      bSteepFoot = b - 1;
      gentleRun = 0;
      continue;
    }

    if (slope > 1.5) {
      bToe = b - 1;
      if (slope > 2.4) bSteepFoot = b - 1;
      gentleRun = 0;
    } else if (binMed[b] > zPocketFloorEst + 0.025 && slope > 0.65 && gentleRun === 0) {
      bToe = b - 1;
      gentleRun = 1;
    } else {
      gentleRun += 1;
      if (gentleRun >= 2) break;
    }
  }

  const rawToeR = rProfileMin + (bToe + 0.5) * drBin;
  const rawSteepFootR = rProfileMin + (bSteepFoot + 0.5) * drBin;
  let rRimToe = Math.min(rawToeR, rawSteepFootR - Math.max(drBin, 0.38 * cellSize));
  rRimToe = Math.min(rRimToe, rInner - 0.55 * cellSize);
  rRimToe = Math.max(Math.max(0.2, rInner - 0.75), rRimToe);

  const evalProfileZ = (rQuery) => {
    if (outerChamferExactZ !== null && rQuery >= outerChamferGuardR) {
      const span = Math.max(1e-5, radius - outerChamferGuardR);
      const t = Math.max(0.0, Math.min(1.0, (rQuery - outerChamferGuardR) / span));
      return binMed[bGuard] * (1.0 - t) + outerChamferExactZ * t;
    }
    const pos = (rQuery - rProfileMin) / drBin - 0.5;
    if (pos <= 0) return binMed[0];
    if (pos >= nBins - 1) return binMed[nBins - 1];
    const b0 = Math.floor(pos);
    const t = pos - b0;
    return binMed[b0] * (1.0 - t) + binMed[b0 + 1] * t;
  };

  const keyRadii = [rRimToe];
  if (rInner > rRimToe + 0.008 && rInner < radius - 0.008) keyRadii.push(rInner);
  if (cutR > rRimToe + 0.008 && cutR < radius - 0.008 && Math.abs(cutR - rInner) > 0.008) {
    keyRadii.push(cutR);
  }
  keyRadii.push(radius);
  keyRadii.sort((a, b) => a - b);

  const rRings = [keyRadii[0]];
  const drFine = Math.max(0.02, Math.min(0.03, 0.85 * drBin));
  const drCoarse = 0.085;

  for (let segIdx = 0; segIdx < keyRadii.length - 1; segIdx++) {
    const rA = keyRadii[segIdx];
    const rB = keyRadii[segIdx + 1];
    let cur = rA;
    while (cur < rB - 1e-5) {
      const nearFeature =
        cur <= rInner + 0.36 ||
        Math.abs(cur - cutR) <= 0.36 ||
        cur >= radius - 0.36;
      const localSlope =
        Math.abs(evalProfileZ(cur + drBin) - evalProfileZ(cur - drBin)) / (2.0 * drBin);
      const step = nearFeature || localSlope > 0.08 ? drFine : drCoarse;
      let next = cur + step;
      if (rB - next < 0.45 * step) {
        next = rB;
      }
      rRings.push(next);
      cur = next;
    }
  }

  const mRings = rRings.length;
  const zRings = new Float32Array(mRings);
  for (let k = 0; k < mRings; k++) {
    let zp = evalProfileZ(rRings[k]);
    if (Math.abs(zp - zRimCapMed) < 0.002) zp = zRimCapMed;
    zRings[k] = zp;
  }
  const zToeBase = zRings[0];
  for (let k = 1; k < mRings; k++) {
    if (rRings[k] < rInner && Math.abs(zRings[k] - zToeBase) < 0.0018) {
      zRings[k] = zToeBase;
    } else {
      break;
    }
  }

  return {
    rRimToe,
    zToeBase: zRings[0],
    zRimCapMed,
    zOuterEdge: zRings[mRings - 1],
    rRings: Float32Array.from(rRings),
    zRings,
    evalProfileZ,
  };
}

function buildPolarSimulatedRimMesh({
  simProfile,
  sampleToeZAtAngle,
  restArr,
  vertexR,
  gw,
  gh,
  xMin,
  xMax,
  yMin,
  yMax,
  rInner,
  cutR,
  cellSize,
  zLow,
  zSpan,
  zExag,
  effThickness,
  matCfg,
  segs = 256,
}) {
  const { rRings, zRings, rRimToe, zRimCapMed, evalProfileZ } = simProfile;
  const mRings = rRings.length;
  if (mRings < 2) return null;

  const rMidRim = 0.5 * (rInner + cutR);
  const baseCol = matCfg.base;
  const cliffLimit = 0.28 * zSpan;

  const samplePolarRest = (rVal, qx, qy) => {
    if (!restArr) return 0.0;
    const fx = Math.max(0.0, Math.min(gw - 1.000001, ((qx - xMin) / (xMax - xMin)) * (gw - 1)));
    const fy = Math.max(0.0, Math.min(gh - 1.000001, ((qy - yMin) / (yMax - yMin)) * (gh - 1)));
    const j0 = Math.floor(fx);
    const i0 = Math.floor(fy);
    const tx = fx - j0;
    const ty = fy - i0;
    const cIdxs = [i0 * gw + j0, i0 * gw + j0 + 1, (i0 + 1) * gw + j0, (i0 + 1) * gw + j0 + 1];
    const ws = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
    const outerSide = rVal >= rInner;
    let wSum = 0.0;
    let vSum = 0.0;
    for (let c = 0; c < 4; c++) {
      const cIdx = cIdxs[c];
      if ((vertexR[cIdx] >= rInner) === outerSide) {
        wSum += ws[c];
        vSum += ws[c] * restArr[cIdx];
      }
    }
    if (wSum > 1e-5) return vSum / wSum;
    return (
      ws[0] * restArr[cIdxs[0]] +
      ws[1] * restArr[cIdxs[1]] +
      ws[2] * restArr[cIdxs[2]] +
      ws[3] * restArr[cIdxs[3]]
    );
  };

  // Precompute radial Laplacian shading per profile ring matching rebuildCoinMesh's palette
  const ringLap = new Float32Array(mRings);
  for (let k = 0; k < mRings; k++) {
    const rVal = rRings[k];
    const zVal = zRings[k];
    const onFlatCap = rVal >= rInner - 1e-3 && Math.abs(zVal - zRimCapMed) < 0.02;
    if (!onFlatCap) {
      let zIn = evalProfileZ(Math.max(rRimToe, rVal - cellSize));
      let zOut = evalProfileZ(Math.min(rRings[mRings - 1], rVal + cellSize));
      if (Math.abs(zIn - zVal) > cliffLimit) zIn = zVal;
      if (Math.abs(zOut - zVal) > cliffLimit) zOut = zVal;
      const avgNbr = 0.5 * (zIn + zOut);
      ringLap[k] = Math.max(-0.18, Math.min(0.18, ((zVal - avgNbr) / zSpan) * 2.4));
    }
  }

  const cosArr = new Float64Array(segs);
  const sinArr = new Float64Array(segs);
  const zToeTheta = new Float32Array(segs);
  const dTheta = (Math.PI * 2.0) / segs;

  for (let s = 0; s < segs; s++) {
    const th = s * dTheta;
    cosArr[s] = Math.cos(th);
    sinArr[s] = Math.sin(th);
    zToeTheta[s] = sampleToeZAtAngle(th);
  }

  // Split vertex rows across sharp radial slope creases (> ~19.5 deg) so machined rim caps
  // and 45-deg chamfers get crisp edge normals while curved ball fillets stay silky-smooth.
  const stripAngles = new Float32Array(mRings - 1);
  for (let k = 0; k < mRings - 1; k++) {
    const dr = Math.max(1e-6, rRings[k + 1] - rRings[k]);
    const dz = (zRings[k + 1] - zRings[k]) * zExag;
    stripAngles[k] = Math.atan2(dz, dr);
  }

  const bands = [];
  let bandStart = 0;
  for (let k = 1; k < mRings - 1; k++) {
    if (Math.abs(stripAngles[k] - stripAngles[k - 1]) > 0.34) {
      bands.push([bandStart, k]);
      bandStart = k;
    }
  }
  bands.push([bandStart, mRings - 1]);

  let totalRows = 2; // 2 rows for watertight under-floor vertical micro-skirt at rRimToe
  for (let b = 0; b < bands.length; b++) {
    totalRows += bands[b][1] - bands[b][0] + 1;
  }

  const vCount = totalRows * segs;
  const pos = new Float32Array(vCount * 3);
  const col = new Float32Array(vCount * 3);
  const idxList = [];

  const writeColor = (vIdx, rVal, qx, qy, zRaw, lapVal) => {
    const hNorm = Math.max(0.0, Math.min(1.0, (zRaw - zLow) / zSpan));
    const shade = 0.72 + 0.34 * hNorm + lapVal;
    let cr = Math.min(1.0, baseCol.r * shade);
    let cg = Math.min(1.0, baseCol.g * shade);
    let cb = Math.min(1.0, baseCol.b * shade);
    if (restArr) {
      const rv = samplePolarRest(rVal, qx, qy);
      if (rv > 0.02) {
        const t = Math.min(1.0, (rv - 0.02) / 0.45);
        const hr = 0.98;
        const hg = 0.42 * (1.0 - 0.7 * t);
        const hb = 0.08;
        const mix = 0.35 + 0.65 * t;
        cr = cr * (1.0 - mix) + hr * mix;
        cg = cg * (1.0 - mix) + hg * mix;
        cb = cb * (1.0 - mix) + hb * mix;
      }
    }
    const cOff = vIdx * 3;
    col[cOff] = cr;
    col[cOff + 1] = cg;
    col[cOff + 2] = cb;
  };

  // 1. Watertight inward micro-skirt at rRimToe (seals Cartesian tuck seam from every camera angle)
  for (let s = 0; s < segs; s++) {
    const qx = rRimToe * cosArr[s];
    const qy = rRimToe * sinArr[s];
    const zRaw = zToeTheta[s];
    const zTop = zRaw * zExag;
    const zBot = Math.max(-effThickness + 0.02, zTop - 0.035);
    const bV = s;
    const tV = segs + s;
    pos[bV * 3] = qx;
    pos[bV * 3 + 1] = qy;
    pos[bV * 3 + 2] = zBot;
    pos[tV * 3] = qx;
    pos[tV * 3 + 1] = qy;
    pos[tV * 3 + 2] = zTop;
    writeColor(bV, rRimToe, qx, qy, zRaw, ringLap[0]);
    writeColor(tV, rRimToe, qx, qy, zRaw, ringLap[0]);
  }
  for (let s = 0; s < segs; s++) {
    const s1 = (s + 1) % segs;
    const b0 = s;
    const b1 = s1;
    const t0 = segs + s;
    const t1 = segs + s1;
    idxList.push(b0, t1, b1, b0, t0, t1);
  }

  // 2. Smooth polar annular profile bands from rRimToe out to blank radius
  let rowCursor = 2;
  for (let b = 0; b < bands.length; b++) {
    const [k0, k1] = bands[b];
    const bandRows = k1 - k0 + 1;
    for (let rk = 0; rk < bandRows; rk++) {
      const k = k0 + rk;
      const rVal = rRings[k];
      const zProf = zRings[k];
      const lapVal = ringLap[k];
      const rowBase = (rowCursor + rk) * segs;
      for (let s = 0; s < segs; s++) {
        const qx = rVal * cosArr[s];
        const qy = rVal * sinArr[s];
        const zRaw =
          k === 0
            ? zToeTheta[s]
            : rVal <= rMidRim
            ? Math.max(zToeTheta[s], zProf)
            : zProf;
        const vIdx = rowBase + s;
        pos[vIdx * 3] = qx;
        pos[vIdx * 3 + 1] = qy;
        pos[vIdx * 3 + 2] = zRaw * zExag;
        writeColor(vIdx, rVal, qx, qy, zRaw, lapVal);
      }
    }
    for (let rk = 0; rk < bandRows - 1; rk++) {
      const r0Base = (rowCursor + rk) * segs;
      const r1Base = (rowCursor + rk + 1) * segs;
      for (let s = 0; s < segs; s++) {
        const s1 = (s + 1) % segs;
        const v00 = r0Base + s;
        const v01 = r0Base + s1;
        const v10 = r1Base + s;
        const v11 = r1Base + s1;
        idxList.push(v00, v10, v11, v00, v11, v01);
      }
    }
    rowCursor += bandRows;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geom.setIndex(new THREE.BufferAttribute(new Uint32Array(idxList), 1));
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    metalness: matCfg.metalness,
    roughness: matCfg.roughness,
    side: THREE.DoubleSide,
  });
  return new THREE.Mesh(geom, mat);
}

function shouldShowAnisoViewport() {
  if (!state.project) return false;
  const s = getSideSetup();
  if (s && s.surface_mode === "anisotropic") return true;
  if (sideHasEnabledAnisotropicOverlay(state.activeSide)) return true;
  const ops = getSideOps();
  return ops.some((o) => o && o.enabled && o.strategy === "anisotropic_engrave");
}

function getActiveAnisoPreviewOpId() {
  const ops = getSideOps();
  if (state.activeStage && state.activeStage !== "target" && state.activeStage !== "blank") {
    const stageIdx = ops.findIndex((o) => o && o.id === state.activeStage);
    if (stageIdx >= 0) {
      const anisoSoFar = ops
        .slice(0, stageIdx + 1)
        .filter((o) => o && o.enabled && o.strategy === "anisotropic_engrave");
      if (anisoSoFar.length === 1) return anisoSoFar[0].id;
      return null;
    }
  }
  // On Target Relief / All Ops, pass null so backend composites ALL active anisotropic regions
  // (main surface_mode="anisotropic" field + enabled anisotropic_engrave ops + blend="anisotropic" overlays).
  return null;
}

function updateAnisoExportButtonVisibility() {
  const btn = document.getElementById("btnExportAnisoSvg");
  if (!btn) return;
  const ops = state.project ? getSideOps() : [];
  const hasEnabledAniso = ops.some(
    (o) => o && o.enabled && o.strategy === "anisotropic_engrave"
  );
  btn.style.display = hasEnabledAniso ? "" : "none";
}

async function exportAnisotropicSvgAction({ opId = null, includeOutline = true } = {}) {
  if (!state.project) return;
  const side = state.activeSide;
  const camSide = state.camData?.[side];
  const hasCachedOps = Boolean(
    camSide && Array.isArray(camSide.operations) && camSide.operations.length > 0
  );
  if (!hasCachedOps) {
    showToast("Generate toolpaths first before exporting SVG.", "warn");
    return;
  }
  if (opId) {
    const hasOp = camSide.operations.some((o) => o && o.op_id === opId);
    if (!hasOp) {
      showToast("Generate toolpaths for this operation first before exporting SVG.", "warn");
      return;
    }
  }
  try {
    const res = await backend.exportAnisotropicSvg(side, {
      opId,
      includeOutline,
      project: state.project,
    });
    const svgText = String(res?.svg || "");
    if (!svgText) {
      showToast("No anisotropic SVG paths were generated.", "warn");
      return;
    }
    const filename = res?.filename || `coincam_${side}_anisotropic.svg`;
    const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    const polyCount = Number(res?.polyline_count || 0).toLocaleString();
    const opCount = Number(res?.op_count || 1);
    const opLabel = opCount === 1 ? "1 op" : `${opCount} ops`;
    showToast(`Exported ${filename} (${polyCount} polylines, ${opLabel})`, "success");
  } catch (err) {
    showToast(err?.message || "Anisotropic SVG export failed.", "error");
  }
}

function updateAnisoViewportBarUI() {
  updateAnisoExportButtonVisibility();
  const bar = document.getElementById("anisoViewportBar");
  if (!bar) return;
  const visible = shouldShowAnisoViewport();
  bar.style.display = visible ? "flex" : "none";
  if (!visible || state.anisoPreviewMode !== "brdf") {
    if (state.anisoSweepRunning || state.anisoSweepCoinAngleRad !== 0) {
      stopAnisoSweep();
    }
  }
  if (!visible) {
    updateAnisoLightGizmo();
    return;
  }

  const modeWrap = document.getElementById("anisoPreviewModeToggle");
  if (modeWrap) {
    modeWrap.querySelectorAll("button[data-aniso-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.anisoMode === state.anisoPreviewMode);
    });
  }
  const slidersWrap = document.getElementById("anisoVpSliders");
  if (slidersWrap) {
    slidersWrap.style.display = state.anisoPreviewMode === "brdf" ? "flex" : "none";
  }
  const azEl = document.getElementById("anisoViewLightAz");
  const azVal = document.getElementById("anisoViewLightAzVal");
  if (azEl) azEl.value = String(Math.round(state.anisoViewLightAz));
  if (azVal) azVal.textContent = `${Math.round(state.anisoViewLightAz)}°`;

  const elEl = document.getElementById("anisoViewLightEl");
  const elVal = document.getElementById("anisoViewLightElVal");
  if (elEl) elEl.value = String(Math.round(state.anisoViewLightEl));
  if (elVal) elVal.textContent = `${Math.round(state.anisoViewLightEl)}°`;

  const cEl = document.getElementById("anisoViewContrast");
  const cVal = document.getElementById("anisoViewContrastVal");
  if (cEl) cEl.value = String(state.anisoViewContrast);
  if (cVal) cVal.textContent = Number(state.anisoViewContrast).toFixed(2);

  const flipBtnsWrap = document.getElementById("anisoFlipViewBtns");
  if (flipBtnsWrap) {
    const s = state.project ? getSideSetup() : null;
    const isFlip = s?.aniso_mapping_mode === "two_image_flip";
    flipBtnsWrap.style.display = isFlip ? "inline-flex" : "none";
    if (isFlip) {
      const angA = ((Number(s.aniso_flip_angle_a_deg ?? 0) % 360) + 360) % 360;
      const angB = ((Number(s.aniso_flip_angle_b_deg ?? 90) % 360) + 360) % 360;
      const curAz = ((Number(state.anisoViewLightAz ?? 90) % 360) + 360) % 360;
      const diffDeg = (a, b) => Math.min(Math.abs(a - b), 360 - Math.abs(a - b));
      const btnA = document.getElementById("anisoViewABtn");
      const btnB = document.getElementById("anisoViewBBtn");
      if (btnA) {
        btnA.classList.toggle("active", diffDeg(curAz, angA) < 3);
        btnA.title = `Snap Light Azimuth to Image A angle (${Math.round(angA)}°)`;
      }
      if (btnB) {
        btnB.classList.toggle("active", diffDeg(curAz, angB) < 3);
        btnB.title = `Snap Light Azimuth to Image B angle (${Math.round(angB)}°)`;
      }
    }
  }

  updateAnisoSweepUI();
  updateAnisoLightGizmo();
}

function updateAnisoShaderUniforms() {
  updateAnisoLightGizmo();
  const mat = state.anisoShaderMat;
  if (!mat || !mat.uniforms) return;
  mat.uniforms.uMode.value = state.anisoPreviewMode === "colorwheel" ? 1 : 0;
  mat.uniforms.uLightAz.value = (state.anisoViewLightAz * Math.PI) / 180.0;
  mat.uniforms.uLightEl.value = (state.anisoViewLightEl * Math.PI) / 180.0;
  mat.uniforms.uContrast.value = state.anisoViewContrast;
  mat.uniformsNeedUpdate = true;
}

function buildAnisotropicCoinShaderMaterial(field, matCfg, coinRadius) {
  const w = Math.max(2, Number(field?.width) || 0);
  const h = Math.max(2, Number(field?.height) || 0);
  const thetaU8 = field?.theta_u8 || decodeUint8B64(field?.theta_b64);
  const maskU8 = field?.mask_u8 || decodeUint8B64(field?.mask_b64);
  const lumU8 = field?.luminance_u8 || decodeUint8B64(field?.luminance_b64);
  if (!thetaU8 || thetaU8.length < w * h) return null;

  // Pack (0.5 + 0.5*cos(2*theta), 0.5 + 0.5*sin(2*theta), mask, luminance) into RGBA
  // so hardware LinearFilter interpolates groove angles smoothly without 0/PI seam artifacts!
  const packed = new Uint8Array(w * h * 4);
  const hasMask = maskU8 && maskU8.length >= w * h;
  const hasLum = lumU8 && lumU8.length >= w * h;
  for (let i = 0; i < w * h; i++) {
    const theta = (thetaU8[i] / 255.0) * Math.PI;
    const twoTheta = theta * 2.0;
    const o = i * 4;
    packed[o] = Math.max(0, Math.min(255, Math.round((0.5 + 0.5 * Math.cos(twoTheta)) * 255)));
    packed[o + 1] = Math.max(0, Math.min(255, Math.round((0.5 + 0.5 * Math.sin(twoTheta)) * 255)));
    packed[o + 2] = hasMask ? (maskU8[i] > 0 ? 255 : 0) : 255;
    packed[o + 3] = hasLum ? lumU8[i] : 180;
  }

  const tex = new THREE.DataTexture(packed, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.flipY = false;
  tex.needsUpdate = true;

  const fieldRadius = Math.max(0.5, Number(field?.radius_mm) || coinRadius || 20.0);
  const xMin = Number.isFinite(Number(field?.x_min)) ? Number(field.x_min) : -fieldRadius;
  const xMax = Number.isFinite(Number(field?.x_max)) ? Number(field.x_max) : fieldRadius;
  const yMin = Number.isFinite(Number(field?.y_min)) ? Number(field.y_min) : -fieldRadius;
  const yMax = Number.isFinite(Number(field?.y_max)) ? Number(field.y_max) : fieldRadius;
  const baseColor = matCfg?.base ? matCfg.base.clone() : new THREE.Color(0xd9a84e);

  const mat = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: 1,
    polygonOffsetUnits: 1,
    uniforms: {
      uAnisoTex: { value: tex },
      uAnisoBounds: { value: new THREE.Vector4(xMin, xMax, yMin, yMax) },
      uAnisoSize: { value: new THREE.Vector2(w, h) },
      uBaseColor: { value: baseColor },
      uMetalness: { value: matCfg?.metalness ?? 0.65 },
      uRoughness: { value: matCfg?.roughness ?? 0.32 },
      uLightAz: { value: (state.anisoViewLightAz * Math.PI) / 180.0 },
      uLightEl: { value: (state.anisoViewLightEl * Math.PI) / 180.0 },
      uContrast: { value: state.anisoViewContrast },
      uMode: { value: state.anisoPreviewMode === "colorwheel" ? 1 : 0 },
    },
    vertexShader: `
      attribute vec3 color;
      varying vec3 vColor;
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vLocalX;
      varying vec3 vLocalY;
      void main() {
        vColor = color;
        vLocalPos = position;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        mat3 nm = mat3(modelMatrix);
        vec3 wn = nm * normal;
        vWorldNormal = length(wn) > 1e-5 ? normalize(wn) : normalize(nm * vec3(0.0, 0.0, 1.0));
        vLocalX = normalize(nm * vec3(1.0, 0.0, 0.0));
        vLocalY = normalize(nm * vec3(0.0, 1.0, 0.0));
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform sampler2D uAnisoTex;
      uniform vec4 uAnisoBounds;
      uniform vec2 uAnisoSize;
      uniform vec3 uBaseColor;
      uniform float uMetalness;
      uniform float uRoughness;
      uniform float uLightAz;
      uniform float uLightEl;
      uniform float uContrast;
      uniform int uMode;

      varying vec3 vColor;
      varying vec3 vLocalPos;
      varying vec3 vWorldPos;
      varying vec3 vWorldNormal;
      varying vec3 vLocalX;
      varying vec3 vLocalY;

      vec3 hsv2rgb(vec3 c) {
        vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
        vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
        return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
      }

      // GGX / Trowbridge-Reitz normal distribution + Smith-GGX geometry visibility for 3D relief PBR
      float dGGX(float ndh, float roughness) {
        float a = max(roughness * roughness, 0.04);
        float a2 = a * a;
        float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
        return a2 / (3.14159265 * d * d + 1e-5);
      }

      float vSmithGGX(float ndl, float ndv, float roughness) {
        float r = roughness + 1.0;
        float k = (r * r) * 0.125;
        float gl = ndl / (ndl * (1.0 - k) + k + 1e-5);
        float gv = ndv / (ndv * (1.0 - k) + k + 1e-5);
        return (gl * gv) / (4.0 * ndl * ndv + 1e-4);
      }

      // Procedural studio softbox environment matching Standard 3D RoomEnvironment
      vec3 sampleStudioEnv(vec3 R, vec3 L, float roughness) {
        float up = clamp(R.z * 0.5 + 0.5, 0.0, 1.0);
        // Dark slate studio floor below horizon, neutral-cool softbox ceiling above
        vec3 env = mix(vec3(0.04, 0.06, 0.10), vec3(0.36, 0.44, 0.54), smoothstep(0.32, 0.85, up));
        // Overhead studio softbox strip
        float topBox = pow(max(R.z, 0.0), mix(5.0, 1.6, roughness));
        env += vec3(0.28, 0.30, 0.34) * topBox;
        // Warm key-side studio reflection panel aligned with virtual light L
        float keyPanel = pow(max(dot(R, L), 0.0), mix(14.0, 3.0, roughness));
        env += vec3(0.75, 0.68, 0.58) * keyPanel;
        // Cool opposing studio fill panel
        vec3 coolDir = normalize(vec3(-L.x * 0.85 - L.y * 0.35, -L.y * 0.85 + L.x * 0.35, 0.52));
        float coolPanel = pow(max(dot(R, coolDir), 0.0), mix(10.0, 2.5, roughness));
        env += vec3(0.24, 0.36, 0.56) * coolPanel;
        return env;
      }

      // Match Three.js ACESFilmicToneMapping (exposure 1.08) + Linear-to-sRGB output
      vec3 acesToneMap(vec3 x) {
        x *= 1.08;
        const float a = 2.51;
        const float b = 0.03;
        const float c = 2.43;
        const float d = 0.59;
        const float e = 0.14;
        return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
      }

      vec3 linearToSrgb(vec3 c) {
        c = max(c, vec3(0.0));
        return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
      }

      void main() {
        vec3 N = length(vWorldNormal) > 1e-5 ? normalize(vWorldNormal) : vec3(0.0, 0.0, 1.0);
        if (!gl_FrontFacing) N = -N;
        vec3 V = normalize(cameraPosition - vWorldPos);

        // Primary controllable virtual light (drives both anisotropic shimmer & 3D relief lighting)
        vec3 L = normalize(vec3(
          cos(uLightEl) * cos(uLightAz),
          cos(uLightEl) * sin(uLightAz),
          sin(uLightEl)
        ));
        // Secondary cool fill light + warm grazing opposing rim light so shadowed relief never crushes
        vec3 L2 = normalize(vec3(-L.x * 0.65, -L.y * 0.65, 0.72));
        vec3 LFill = normalize(vec3(-L.x * 0.85 - L.y * 0.35, -L.y * 0.85 + L.x * 0.35, 0.48));
        vec3 LRim = normalize(vec3(-L.x * 0.35 + L.y * 0.88, -L.y * 0.35 - L.x * 0.88, 0.28));

        vec3 H = normalize(L + V);
        vec3 H2 = normalize(L2 + V);
        vec3 HFill = normalize(LFill + V);
        vec3 HRim = normalize(LRim + V);

        float ndl = max(dot(N, L), 0.0);
        float ndl2 = max(dot(N, L2), 0.0);
        float ndlFill = max(dot(N, LFill), 0.0);
        float ndlRim = max(dot(N, LRim), 0.0);
        float ndv = max(dot(N, V), 0.02);
        float ndh = max(dot(N, H), 0.0);
        float ndhFill = max(dot(N, HFill), 0.0);
        float ndhRim = max(dot(N, HRim), 0.0);

        // Rich PBR metallic lighting in linear space for unmasked 3D relief (mask == 0 on hybrid coins)
        const float invPi = 0.318309886;
        float rough = clamp(uRoughness, 0.14, 0.85);
        float metal = clamp(uMetalness, 0.0, 1.0);
        // Safe fallback to uBaseColor if vertex color attribute is ever zeroed
        vec3 albedo = dot(vColor, vColor) > 1e-5 ? max(vColor, vec3(0.0)) : uBaseColor;
        // Recover vertex cavity / Laplacian AO factor baked into vColor by rebuildCoinMesh()
        float baseLum = max(dot(uBaseColor, vec3(0.2126, 0.7152, 0.0722)), 1e-4);
        float vertLum = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
        float cavityAO = clamp(vertLum / baseLum, 0.38, 1.32);

        vec3 F0 = mix(vec3(0.04), albedo, metal);
        vec3 kD = (1.0 - F0) * (1.0 - metal * 0.70);

        // Schlick Fresnel for key light and environment
        float vdh = max(dot(V, H), 0.0);
        vec3 FKey = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
        vec3 FEnv = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - ndv, 4.0);

        // 1. Primary warm key light (Lambert / PI diffuse + Smith-GGX metallic specular)
        vec3 keySpec = FKey * dGGX(ndh, rough) * vSmithGGX(ndl, ndv, rough) * ndl;
        vec3 keyCol = vec3(1.0, 0.97, 0.90) * 2.6;
        vec3 isoLinear = (kD * albedo * invPi * ndl + keySpec * cavityAO) * keyCol;

        // 2. Soft cool sky/ground hemisphere fill light (Z-up)
        float hemi = clamp(N.z * 0.5 + 0.5, 0.0, 1.0);
        vec3 hemiLightCol = mix(vec3(0.05, 0.08, 0.14), vec3(0.55, 0.70, 0.92), hemi);
        isoLinear += albedo * (1.0 - 0.55 * metal) * hemiLightCol * 0.16 * cavityAO;

        // 3. Cool opposing fill light + warm grazing rim light
        float fillRough = min(0.9, rough + 0.18);
        float fillSpec = dGGX(ndhFill, fillRough) * vSmithGGX(ndlFill, ndv, fillRough) * ndlFill;
        isoLinear += (kD * albedo * invPi * ndlFill + F0 * fillSpec * cavityAO) * vec3(0.58, 0.77, 1.0) * 0.45;
        float rimRough = min(0.9, rough + 0.15);
        float rimSpec = dGGX(ndhRim, rimRough) * vSmithGGX(ndlRim, ndv, rimRough) * ndlRim;
        isoLinear += (kD * albedo * invPi * ndlRim * 0.50 + F0 * rimSpec * cavityAO) * vec3(1.0, 0.86, 0.68) * 0.35;

        // 4. Studio softbox environment reflections along reflect(-V, N)
        vec3 R = reflect(-V, N);
        vec3 envCol = sampleStudioEnv(R, L, rough);
        isoLinear += FEnv * envCol * (0.28 + 0.28 * metal) * cavityAO;

        // ACES filmic tone map + linear-to-sRGB so 3D relief matches Standard 3D & rim/wall meshes
        vec3 isoColor = linearToSrgb(acesToneMap(isoLinear));

        // Sample orientation field at exact coin local XY using grid bounds (x_min, x_max, y_min, y_max)
        // with half-texel center alignment so the BRDF texture rotates with the coin geometry & rim.
        vec2 uvNorm = (vLocalPos.xy - uAnisoBounds.xz) / max(uAnisoBounds.yw - uAnisoBounds.xz, vec2(1e-5));
        float inBounds = step(0.0, uvNorm.x) * step(uvNorm.x, 1.0) * step(0.0, uvNorm.y) * step(uvNorm.y, 1.0);
        vec2 uv = (0.5 + clamp(uvNorm, 0.0, 1.0) * (uAnisoSize - 1.0)) / uAnisoSize;
        vec4 f = texture2D(uAnisoTex, uv);
        vec2 cs2 = f.rg * 2.0 - 1.0;
        float theta = 0.5 * atan(cs2.y, cs2.x);
        if (theta < 0.0) theta += 3.14159265;
        float mask = smoothstep(0.15, 0.85, f.b) * inBounds;

        if (uMode == 1) {
          // Orientation Color-Wheel: map theta in [0, PI] smoothly to HSV hue (2*theta / 2*PI)
          // Unmasked 3D relief (mask == 0) remains richly 3D-lit in sRGB alongside the vivid wheel
          float hue = fract(theta / 3.14159265);
          vec3 wheel = hsv2rgb(vec3(hue, 0.82, 0.90)) * (0.68 + 0.30 * ndl + 0.10 * ndlFill);
          gl_FragColor = vec4(mix(isoColor, wheel, mask), 1.0);
          return;
        }

        // Kajiya-Kay / anisotropic GGX brushed-metal reflection
        // Transform local groove tangent T0 = (cos(theta), sin(theta), 0) into world space & project onto N
        vec3 T0 = cos(theta) * vLocalX + sin(theta) * vLocalY;
        vec3 T = T0 - N * dot(T0, N);
        float tLen = length(T);
        T = tLen > 1e-4 ? T / tLen : vec3(1.0, 0.0, 0.0);

        float dotTH = clamp(dot(T, H), -1.0, 1.0);
        float sinTH = sqrt(max(0.0, 1.0 - dotTH * dotTH));
        float dotTH2 = clamp(dot(T, H2), -1.0, 1.0);
        float sinTH2 = sqrt(max(0.0, 1.0 - dotTH2 * dotTH2));

        // Specular lobe peaks sharply when H is perpendicular to groove tangent T
        float sharpExp = mix(6.0, 44.0, clamp(uContrast * 0.42, 0.0, 1.0));
        float broadExp = mix(2.2, 11.0, clamp(uContrast * 0.35, 0.0, 1.0));
        float anisoSpec1 = pow(sinTH, sharpExp) * (0.75 + 1.25 * uContrast);
        float anisoSpec2 = pow(sinTH, broadExp) * 0.30;
        float anisoFill = pow(sinTH2, broadExp) * 0.10;

        // Subtle grazing Fresnel boost
        float fresnel = pow(1.0 - ndv, 3.0) * 0.10;

        // Linear-space brushed metal shading with cavity AO & 3D slope fill so draped 3D relief
        // stays sculpted while matching isoColor's ACES + sRGB metal palette seamlessly
        vec3 anisoAlbedo = mix(uBaseColor, albedo, 0.65);
        float aoMod = mix(1.0, cavityAO, 0.55);
        vec3 brushedBase = anisoAlbedo * (0.04 + 0.14 * ndl + 0.03 * ndl2 + 0.04 * ndlFill);
        vec3 brushedSpec = mix(anisoAlbedo, vec3(1.0), 0.28) * (anisoSpec1 + anisoSpec2 + anisoFill) * (0.35 + 0.65 * ndl) * aoMod;
        vec3 anisoLinear = brushedBase + brushedSpec + anisoAlbedo * fresnel * aoMod;
        vec3 anisoColor = linearToSrgb(acesToneMap(anisoLinear));

        gl_FragColor = vec4(mix(isoColor, anisoColor, mask), 1.0);
      }
    `,
  });
  mat._anisoTexture = tex;
  return mat;
}

function scheduleAnisotropicFieldRefresh(delayMs = 90) {
  updateAnisoViewportBarUI();
  if (!shouldShowAnisoViewport()) {
    state.anisoField = null;
    if (state.anisoShaderMat) {
      rebuildCoinMesh();
    }
    return;
  }
  if (state.anisoFieldTimer) clearTimeout(state.anisoFieldTimer);
  state.anisoFieldTimer = setTimeout(() => {
    runCoalescedAnisotropicFieldRefresh();
  }, delayMs);
}

async function runCoalescedAnisotropicFieldRefresh() {
  if (!shouldShowAnisoViewport()) return;
  if (state.anisoFieldInFlight) {
    state.anisoFieldQueued = true;
    return;
  }
  state.anisoFieldInFlight = true;
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  const isWeb = activeBackend?.mode === "web";
  setViewportActivity("aniso", true, "Computing anisotropic field…", { delayMs: isWeb ? 0 : 180 });
  try {
    readFormIntoProject();
    const opId = getActiveAnisoPreviewOpId();
    let fieldData = null;
    if (activeBackend && typeof activeBackend.getAnisotropicField === "function") {
      if (activeBackend.mode === "server") {
        // Ensure server has the latest project settings before GET /api/preview/anisotropic-field/{side}
        try {
          await activeBackend.saveProject(state.project);
        } catch (_) {
          // Non-fatal; continue fetching field
        }
      }
      fieldData = await activeBackend.getAnisotropicField(state.activeSide, opId, state.project);
    }
    if (fieldData && !fieldData.superseded && (fieldData.theta_b64 || fieldData.theta_u8)) {
      state.anisoField = {
        ...fieldData,
        requested_op_id: opId ?? null,
        theta_u8: fieldData.theta_u8 || decodeUint8B64(fieldData.theta_b64),
        mask_u8: fieldData.mask_u8 || decodeUint8B64(fieldData.mask_b64),
        luminance_u8: fieldData.luminance_u8 || decodeUint8B64(fieldData.luminance_b64),
      };
      rebuildCoinMesh();
    }
  } catch (_) {
    // Gracefully keep standard 3D view if backend endpoint is unavailable
  } finally {
    setViewportActivity("aniso", false);
    state.anisoFieldInFlight = false;
    if (state.anisoFieldQueued) {
      state.anisoFieldQueued = false;
      runCoalescedAnisotropicFieldRefresh();
    }
  }
}

// Build circular coin 3D surface + raised rim geometry + cylindrical outer wall
function rebuildCoinMesh() {
  if (state.anisoShaderMat && state.anisoShaderMat._anisoTexture) {
    try {
      state.anisoShaderMat._anisoTexture.dispose();
    } catch (_) {}
  }
  state.anisoShaderMat = null;
  disposeGroup(coinGroup);
  if (!state.project) return;

  const diam = state.project.blank.diameter;
  const radius = diam * 0.5;
  updateAnisoLightGizmo();
  const thickness = state.project.blank.thickness;
  const zExag = parseFloat(document.getElementById("visualZExag")?.value || "1") || 1.0;
  const matCfg = MATERIAL_COLORS[state.project.blank.material_preset] || MATERIAL_COLORS.brass;

  const camSide = state.camData[state.activeSide];
  const baseMeta = camSide || state.reliefPreview;
  if (!baseMeta) return;

  const sideSetup = getSideSetup();
  const isBlankStage = state.activeStage === "blank";
  const isTargetStage = !isBlankStage && (state.activeStage === "target" || !camSide);

  // On simulated stock stages ("After N"), show anisotropic BRDF shimmer only once an anisotropic_engrave op has run.
  let stageHasAnisoGrooves = isTargetStage;
  if (!isTargetStage && !isBlankStage && camSide && Array.isArray(camSide.operations)) {
    const activeOpIdx = camSide.operations.findIndex((o) => o.op_id === state.activeStage);
    if (activeOpIdx >= 0) {
      const sideOps = getSideOps();
      for (let oi = 0; oi <= activeOpIdx; oi++) {
        const opEntry = camSide.operations[oi];
        const opCfg = sideOps.find((x) => x.id === opEntry.op_id);
        if ((opCfg?.strategy || opEntry.stats?.strategy) === "anisotropic_engrave") {
          stageHasAnisoGrooves = true;
          break;
        }
      }
    }
  }

  // When the user selects Anisotropic Shimmer (BRDF) or Orientation Color-Wheel on a stage with
  // anisotropic grooves, never let Rest-Stock Map (e.g. ball-nose Face Top scallop cusps > 0.02 mm)
  // suppress the anisotropic shader. Users inspecting rest stock can switch to Standard 3D or Face Top.
  const useAnisoShader =
    !isBlankStage &&
    stageHasAnisoGrooves &&
    shouldShowAnisoViewport() &&
    state.anisoPreviewMode !== "standard" &&
    state.anisoField &&
    (state.anisoField.theta_u8 || state.anisoField.theta_b64);

  let zArr = null;
  let restArr = null;
  let gw = baseMeta.grid_width;
  let gh = baseMeta.grid_height;

  if (isBlankStage) {
    gw = 121;
    gh = 121;
    zArr = new Float32Array(gw * gh);
  } else if (isTargetStage) {
    zArr = decodeFloat32B64(baseMeta.target_z_b64);
  } else {
    const opEntry = camSide.operations.find((o) => o.op_id === state.activeStage);
    if (opEntry) {
      gw = opEntry.grid_width;
      gh = opEntry.grid_height;
      zArr = decodeFloat32B64(opEntry.stock_after_b64);
      if (!useAnisoShader && document.getElementById("chkRestHeatmap").checked) {
        restArr = decodeFloat32B64(opEntry.rest_thickness_b64);
      }
    } else {
      zArr = decodeFloat32B64(baseMeta.target_z_b64);
    }
  }

  const cutR = Math.min(
    radius,
    Math.max(0.5, baseMeta.cut_radius ?? radius - (state.project.blank.rim_margin || 0))
  );
  const cutR2 = cutR * cutR;
  const hasMargin = cutR < radius - 1e-4;
  const hasRim = Boolean(
    !isBlankStage &&
      sideSetup.add_coin_rim &&
      (sideSetup.rim_width || 0) > 1e-4 &&
      cutR - sideSetup.rim_width > 0.35
  );
  const rInner = hasRim ? cutR - sideSetup.rim_width : cutR;

  const isFlatAnisoSide = sideSetup.surface_mode === "anisotropic";
  const hasFlatAnisoProudRim = Boolean(
    isFlatAnisoSide &&
      sideSetup.add_coin_rim &&
      (sideSetup.rim_width || 0) > 1e-4 &&
      (sideSetup.top_offset || 0) > 1e-6
  );
  const zRimTopNominal = -(sideSetup.face_depth || 0);
  const zReliefTopNominal = isFlatAnisoSide
    ? hasFlatAnisoProudRim
      ? zRimTopNominal - (sideSetup.top_offset || 0)
      : zRimTopNominal
    : zRimTopNominal - (sideSetup.top_offset || 0);
  const zBottomNominal = isFlatAnisoSide
    ? zReliefTopNominal
    : zReliefTopNominal - (sideSetup.relief_depth || 0);
  const rimHeightRatio = sideSetup.rim_height_ratio ?? 1.0;
  const rimTopRaw = isFlatAnisoSide
    ? zRimTopNominal
    : zBottomNominal + rimHeightRatio * (zRimTopNominal - zBottomNominal);

  const xMin = baseMeta.x_min;
  const xMax = baseMeta.x_max;
  const yMin = baseMeta.y_min;
  const yMax = baseMeta.y_max;
  const cellSize = Math.max(
    (xMax - xMin) / Math.max(1, gw - 1),
    (yMax - yMin) / Math.max(1, gh - 1)
  );

  // Precompute grid coordinates and exact vertex radii once for O(1) stencil lookups
  const xs = new Float32Array(gw);
  const ys = new Float32Array(gh);
  for (let j = 0; j < gw; j++) xs[j] = xMin + (j / Math.max(1, gw - 1)) * (xMax - xMin);
  for (let i = 0; i < gh; i++) ys[i] = yMin + (i / Math.max(1, gh - 1)) * (yMax - yMin);

  const sideHasRimOnlyOverlay = Boolean(
    hasRim &&
      ((Array.isArray(sideSetup.func_overlays) &&
        sideSetup.func_overlays.length > 0 &&
        sideSetup.func_overlays.some((l) => l && l.enabled !== false && l.mask_mode === "rim_only")) ||
        ((!Array.isArray(sideSetup.func_overlays) || sideSetup.func_overlays.length === 0) &&
          sideSetup.func_overlay_enabled &&
          sideSetup.func_overlay_mask_mode === "rim_only"))
  );

  const vertexR = new Float32Array(gw * gh);
  let zLow = 0.0;
  let zHigh = -1e9;
  let rimZMin = 1e9;
  let rimZMax = -1e9;
  let rimZCount = 0;
  let edgeSum = 0.0;
  let edgeCount = 0;
  let perimSum = 0.0;
  let perimCount = 0;
  const rEdgeLow = 0.93 * radius;
  const rPerimLow = Math.max(0.0, radius - Math.max(1.25 * cellSize, 0.08));
  const rimCheckIn = rInner + Math.min(0.5 * cellSize, 0.25 * Math.max(0, cutR - rInner));
  const rimCheckOut = cutR - Math.min(0.5 * cellSize, 0.25 * Math.max(0, cutR - rInner));

  const validGrid = zArr.length === gw * gh;
  for (let i = 0; i < gh; i++) {
    const y = ys[i];
    const y2 = y * y;
    const rowOff = i * gw;
    for (let j = 0; j < gw; j++) {
      const x = xs[j];
      const r2 = x * x + y2;
      const r = Math.sqrt(r2);
      const idx = rowOff + j;
      vertexR[idx] = r;
      if (!isBlankStage && validGrid) {
        const zv = zArr[idx];
        if (r2 <= cutR2) {
          if (zv < zLow) zLow = zv;
          if (zv > zHigh) zHigh = zv;
        }
        if (hasRim && r >= rimCheckIn && r <= rimCheckOut) {
          if (zv < rimZMin) rimZMin = zv;
          if (zv > rimZMax) rimZMax = zv;
          rimZCount += 1;
        }
        if (r >= rEdgeLow && r <= radius) {
          edgeSum += zv;
          edgeCount += 1;
        }
        if (r >= rPerimLow && r <= radius) {
          perimSum += zv;
          perimCount += 1;
        }
      }
    }
  }
  const opsForSide = getSideOps();
  const hasRimOnlyAnisoOp = Boolean(
    hasRim &&
      useAnisoShader &&
      Array.isArray(opsForSide) &&
      opsForSide.some(
        (o) =>
          o &&
          o.enabled !== false &&
          o.strategy === "anisotropic_engrave" &&
          o.aniso_region_mask === "rim_only"
      )
  );
  const rimHasRelief = Boolean(
    hasRim &&
      !isBlankStage &&
      (sideHasRimOnlyOverlay ||
        hasRimOnlyAnisoOp ||
        (rimZCount >= 8 && rimZMax - rimZMin > 0.008))
  );
  if (isTargetStage && hasRim) {
    if (rimTopRaw > zHigh) zHigh = rimTopRaw;
    if (zBottomNominal < zLow) zLow = zBottomNominal;
  }

  const simPolarProfile =
    !isTargetStage && !isBlankStage && validGrid && hasRim && !rimHasRelief
      ? analyzeSimulatedPolarRimProfile(zArr, vertexR, gw, gh, rInner, cutR, radius, cellSize)
      : null;
  const hasSimPolarRim = Boolean(simPolarProfile);

  let edgeRawZ = 0.0;
  if (!isBlankStage) {
    if (isTargetStage) {
      if (!hasMargin) {
        edgeRawZ = hasRim ? rimTopRaw : edgeCount > 0 ? edgeSum / edgeCount : 0.0;
      }
    } else if (hasSimPolarRim) {
      edgeRawZ = simPolarProfile.zOuterEdge;
    } else if (perimCount > 0) {
      edgeRawZ = perimSum / perimCount;
    } else if (!hasMargin && edgeCount > 0) {
      edgeRawZ = edgeSum / edgeCount;
    }
  }
  const edgeZ = edgeRawZ * zExag;
  const zSpan = Math.max(zHigh - zLow, 0.02);
  const effThickness = Math.max(thickness, Math.abs(zLow) * zExag + 0.4);
  refGrid.position.z = -effThickness - 0.05;

  // On "target" stage AND simulated-stock stages with a flat raised rim step, bound the Cartesian
  // relief grid inside rField (rInner / rRimToe) and render clean polar geometry outside rField.
  // When the rim carries engraved/embossed relief (`rimHasRelief`), keep the Cartesian grid across
  // the full rim (`rField = cutR`) so `rim_only` overlays and Rim Engrave cuts render directly on the rim!
  const usePolarTargetRim = isTargetStage && hasRim && !rimHasRelief;
  const rField = isTargetStage
    ? usePolarTargetRim
      ? rInner
      : cutR
    : hasSimPolarRim
    ? simPolarProfile.rRimToe
    : radius;
  const hasPolarOuterRing = (isTargetStage || hasSimPolarRim) && rField < radius - 1e-4;
  const wallTopRaw = usePolarTargetRim ? rimTopRaw : 0.0;

  let sampleSimToeZAtAngle = null;
  if (hasSimPolarRim) {
    const zToeLookup = new Float32Array(gw * gh);
    const zToeBase = simPolarProfile.zToeBase;
    const zCapMax = simPolarProfile.zRimCapMed;
    for (let i = 0; i < gh; i++) {
      const rowOff = i * gw;
      for (let j = 0; j < gw; j++) {
        const idx = rowOff + j;
        if (vertexR[idx] <= rField) {
          zToeLookup[idx] = Math.max(zArr[idx], zToeBase);
        } else {
          let sumIn = 0.0;
          let wIn = 0.0;
          for (let di = -1; di <= 1; di++) {
            const ni = i + di;
            if (ni < 0 || ni >= gh) continue;
            for (let dj = -1; dj <= 1; dj++) {
              const nj = j + dj;
              if (nj < 0 || nj >= gw) continue;
              const nIdx = ni * gw + nj;
              if (vertexR[nIdx] <= rField) {
                const w = di !== 0 && dj !== 0 ? 0.7071 : 1.0;
                sumIn += w * zArr[nIdx];
                wIn += w;
              }
            }
          }
          zToeLookup[idx] = wIn > 0.0 ? Math.max(sumIn / wIn, zToeBase) : zToeBase;
        }
      }
    }

    const sampleGridToe = (qx, qy) => {
      const fx = Math.max(0.0, Math.min(gw - 1.000001, ((qx - xMin) / (xMax - xMin)) * (gw - 1)));
      const fy = Math.max(0.0, Math.min(gh - 1.000001, ((qy - yMin) / (yMax - yMin)) * (gh - 1)));
      const j0 = Math.floor(fx);
      const i0 = Math.floor(fy);
      const tx = fx - j0;
      const ty = fy - i0;
      const i0Off = i0 * gw;
      const i1Off = (i0 + 1) * gw;
      const z0 = zToeLookup[i0Off + j0] * (1.0 - tx) + zToeLookup[i0Off + j0 + 1] * tx;
      const z1 = zToeLookup[i1Off + j0] * (1.0 - tx) + zToeLookup[i1Off + j0 + 1] * tx;
      return z0 * (1.0 - ty) + z1 * ty;
    };

    const clampToeZ = (zVal) => {
      const zClamped = Math.min(zCapMax, Math.max(zToeBase, zVal));
      return Math.abs(zClamped - zToeBase) < 0.002 ? zToeBase : zClamped;
    };

    const samplePointToeZ = (theta) =>
      clampToeZ(sampleGridToe(rField * Math.cos(theta), rField * Math.sin(theta)));

    const polarSegStep = (Math.PI * 2.0) / 256.0;
    sampleSimToeZAtAngle = (theta, dilateChord = true) => {
      let zMax = samplePointToeZ(theta);
      if (!dilateChord) return zMax;
      for (let m = -3; m <= 3; m++) {
        if (m === 0) continue;
        const zSub = samplePointToeZ(theta + (m / 3.0) * polarSegStep);
        if (zSub > zMax) zMax = zSub;
      }
      return zMax > zToeBase + 0.002 ? Math.min(zCapMax, zMax + 0.0008) : zToeBase;
    };
  }

  const positions = new Float32Array(gw * gh * 3);
  const colors = new Float32Array(gw * gh * 3);
  const insideVertex = new Uint8Array(gw * gh);
  const baseCol = matCfg.base;

  for (let i = 0; i < gh; i++) {
    const y = ys[i];
    const rowOff = i * gw;
    for (let j = 0; j < gw; j++) {
      const x = xs[j];
      const idx = rowOff + j;
      const r = vertexR[idx];

      let px = x;
      let py = y;
      let rawZ = validGrid ? zArr[idx] || 0.0 : 0.0;
      let restVal = restArr ? restArr[idx] : 0.0;

      if (r <= rField) {
        insideVertex[idx] = 1;
        // On simulated stock without polar rim reconstruction, radially snap rim-top / margin-top
        // vertices within 0.42 * cellSize onto the true circle radius so the lip stays round.
        if (!isTargetStage && !isBlankStage && !hasSimPolarRim && r > 1e-4) {
          if (hasRim && r >= rInner && r <= rInner + 0.42 * cellSize && Math.abs(rawZ - rimTopRaw) < 0.035) {
            px = (x / r) * rInner;
            py = (y / r) * rInner;
          } else if (hasMargin && r >= cutR && r <= cutR + 0.42 * cellSize && Math.abs(rawZ) < 0.025) {
            px = (x / r) * cutR;
            py = (y / r) * cutR;
          }
        }
      } else if (hasSimPolarRim) {
        let cntIn = 0;
        let restInSum = 0.0;
        for (let di = -1; di <= 1; di++) {
          const ni = i + di;
          if (ni < 0 || ni >= gh) continue;
          for (let dj = -1; dj <= 1; dj++) {
            const nj = j + dj;
            if (nj < 0 || nj >= gw) continue;
            const nIdx = ni * gw + nj;
            if (vertexR[nIdx] <= rField) {
              cntIn += 1;
              if (restArr) restInSum += restArr[nIdx];
            }
          }
        }
        if (cntIn > 0) {
          rawZ = sampleSimToeZAtAngle(Math.atan2(y, x), false) - 0.001;
          restVal = restArr ? restInSum / cntIn : 0.0;
          const tuckR = Math.min(radius, rField + 0.005);
          px = (x / (r || 1)) * tuckR;
          py = (y / (r || 1)) * tuckR;
        } else {
          rawZ = simPolarProfile.zToeBase;
          restVal = 0.0;
          px = (x / (r || 1)) * rField;
          py = (y / (r || 1)) * rField;
        }
      } else if (hasPolarOuterRing) {
        // Sample interior relief Z from 8-connected interior neighbors so boundary quads stay horizontal
        // right up to the vertical circular wall instead of sloping up to the rim!
        let sumIn = 0.0;
        let cntIn = 0;
        for (let di = -1; di <= 1; di++) {
          const ni = i + di;
          if (ni < 0 || ni >= gh) continue;
          for (let dj = -1; dj <= 1; dj++) {
            const nj = j + dj;
            if (nj < 0 || nj >= gw) continue;
            const nIdx = ni * gw + nj;
            if (vertexR[nIdx] <= rField) {
              sumIn += zArr[nIdx];
              cntIn += 1;
            }
          }
        }
        rawZ = cntIn > 0 ? Math.min(wallTopRaw, sumIn / cntIn) : zBottomNominal;
        const tuckR = rawZ < wallTopRaw - 1e-3 ? Math.min(radius, rField + 0.008) : rField;
        px = (x / (r || 1)) * tuckR;
        py = (y / (r || 1)) * tuckR;
      } else {
        // Clamp exterior vertices cleanly onto the exact circular blank perimeter at edgeZ
        px = (x / (r || 1)) * radius;
        py = (y / (r || 1)) * radius;
        rawZ = edgeRawZ;
      }

      const pz = rawZ * zExag;
      positions[idx * 3] = px;
      positions[idx * 3 + 1] = py;
      positions[idx * 3 + 2] = pz;

      // Subtle antiqued coin relief depth + cliff-aware cavity shading (never bleeds dark halos onto flat rim!)
      let shade = 1.0;
      if (!isBlankStage && (r <= cutR || ((isTargetStage || hasSimPolarRim) && insideVertex[idx]))) {
        const hNorm = Math.max(0.0, Math.min(1.0, (rawZ - zLow) / zSpan));
        let lap = 0.0;
        const onFlatRimTop = !rimHasRelief && hasRim && r >= rInner - 1e-3 && Math.abs(rawZ - rimTopRaw) < 0.02;
        if (!onFlatRimTop && i > 0 && i < gh - 1 && j > 0 && j < gw - 1) {
          const nIdxs = [idx - gw, idx + gw, idx - 1, idx + 1];
          let nbrSum = 0.0;
          const cliffLimit = 0.28 * zSpan;
          for (let k = 0; k < 4; k++) {
            const nIdx = nIdxs[k];
            const nR = vertexR[nIdx];
            const nZ = zArr[nIdx];
            if (nR > rField || Math.abs(nZ - rawZ) > cliffLimit) {
              nbrSum += rawZ;
            } else {
              nbrSum += nZ;
            }
          }
          const avgNbr = 0.25 * nbrSum;
          lap = Math.max(-0.18, Math.min(0.18, ((rawZ - avgNbr) / zSpan) * 3.2));
        }
        shade = 0.72 + 0.34 * hNorm + lap;
      }

      let cr = Math.min(1.0, baseCol.r * shade);
      let cg = Math.min(1.0, baseCol.g * shade);
      let cb = Math.min(1.0, baseCol.b * shade);

      if (restArr && restVal > 0.02) {
        const t = Math.min(1.0, (restVal - 0.02) / 0.45);
        const hr = 0.98;
        const hg = 0.42 * (1.0 - 0.7 * t);
        const hb = 0.08;
        const mix = 0.35 + 0.65 * t;
        cr = cr * (1 - mix) + hr * mix;
        cg = cg * (1 - mix) + hg * mix;
        cb = cb * (1 - mix) + hb * mix;
      }
      colors[idx * 3] = cr;
      colors[idx * 3 + 1] = cg;
      colors[idx * 3 + 2] = cb;
    }
  }

  const indices = [];
  for (let i = 0; i < gh - 1; i++) {
    for (let j = 0; j < gw - 1; j++) {
      const a = i * gw + j;
      const b = a + 1;
      const c = (i + 1) * gw + j;
      const d = c + 1;
      if (insideVertex[a] || insideVertex[b] || insideVertex[c] || insideVertex[d]) {
        if (insideVertex[a] || insideVertex[b] || insideVertex[d]) indices.push(a, b, d);
        if (insideVertex[a] || insideVertex[d] || insideVertex[c]) indices.push(a, d, c);
      }
    }
  }

  const topGeom = new THREE.BufferGeometry();
  topGeom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  topGeom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  topGeom.setIndex(indices);
  topGeom.computeVertexNormals();

  let topMat = null;
  if (useAnisoShader) {
    topMat = buildAnisotropicCoinShaderMaterial(state.anisoField, matCfg, radius);
    if (topMat) {
      state.anisoShaderMat = topMat;
    }
  }
  if (!topMat) {
    topMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      metalness: matCfg.metalness,
      roughness: matCfg.roughness,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: 1,
      polygonOffsetUnits: 1,
    });
  }
  coinGroup.add(new THREE.Mesh(topGeom, topMat));

  // Polar rim cap and inner rim wall on "target" stage (when rim is flat) and simulated-stock stages
  if (isTargetStage) {
    const zFloorWallBot = Math.max(-effThickness + 0.02, Math.min(zLow, zBottomNominal) * zExag - 0.015);
    if (usePolarTargetRim) {
      const hNormRim = Math.max(0.0, Math.min(1.0, (rimTopRaw - zLow) / zSpan));
      const shadeRim = 0.72 + 0.34 * hNormRim;
      const zRimExag = rimTopRaw * zExag;

      const rimCap = buildAnnularCapMesh(rInner, cutR, zRimExag, shadeRim, matCfg, 192);
      if (rimCap) coinGroup.add(rimCap);

      const rimWall = buildVerticalStepWallMesh(
        rInner,
        zFloorWallBot,
        zRimExag,
        0.68,
        shadeRim * 0.96,
        matCfg,
        true,
        192
      );
      if (rimWall) coinGroup.add(rimWall);
    }

    if (hasMargin) {
      const marginCap = buildAnnularCapMesh(cutR, radius, 0.0, 1.0, matCfg, 192);
      if (marginCap) coinGroup.add(marginCap);

      const zOuterStepBot = usePolarTargetRim ? rimTopRaw * zExag : zFloorWallBot;
      const marginWall = buildVerticalStepWallMesh(
        cutR,
        zOuterStepBot,
        0.0,
        0.74,
        0.96,
        matCfg,
        true,
        192
      );
      if (marginWall) coinGroup.add(marginWall);
    }
  } else if (hasSimPolarRim) {
    const simRimMesh = buildPolarSimulatedRimMesh({
      simProfile: simPolarProfile,
      sampleToeZAtAngle: sampleSimToeZAtAngle,
      restArr,
      vertexR,
      gw,
      gh,
      xMin,
      xMax,
      yMin,
      yMax,
      rInner,
      cutR,
      cellSize,
      zLow,
      zSpan,
      zExag,
      effThickness,
      matCfg,
      segs: 256,
    });
    if (simRimMesh) coinGroup.add(simRimMesh);
  }

  // Cylindrical coin blank outer wall ONLY (`openEnded = true` so NO top cap covers the Z<0 relief!)
  const wallHeight = Math.max(0.2, effThickness + edgeZ);
  const cylSegs = hasSimPolarRim ? 256 : 128;
  const cylGeom = new THREE.CylinderGeometry(radius, radius, wallHeight, cylSegs, 1, true);
  cylGeom.rotateX(Math.PI / 2);
  cylGeom.translate(0, 0, (edgeZ - effThickness) * 0.5);
  const sideMat = new THREE.MeshStandardMaterial({
    color: matCfg.base.clone().multiplyScalar(0.84),
    metalness: matCfg.metalness,
    roughness: Math.min(0.55, matCfg.roughness + 0.12),
    side: THREE.DoubleSide,
  });
  coinGroup.add(new THREE.Mesh(cylGeom, sideMat));

  // Solid bottom cap at Z = -effThickness
  const botGeom = new THREE.CircleGeometry(radius, cylSegs);
  botGeom.rotateX(Math.PI);
  botGeom.translate(0, 0, -effThickness);
  coinGroup.add(new THREE.Mesh(botGeom, sideMat));

  // Inner rim boundary guide line when raised rim is enabled
  if (hasRim) {
    const innerPts = [];
    const zInnerRing = rimTopRaw * zExag + 0.012;
    for (let k = 0; k <= 192; k++) {
      const th = (k / 192) * Math.PI * 2;
      innerPts.push(new THREE.Vector3(Math.cos(th) * rInner, Math.sin(th) * rInner, zInnerRing));
    }
    const innerGeom = new THREE.BufferGeometry().setFromPoints(innerPts);
    const innerMat = new THREE.LineBasicMaterial({ color: 0xfef3c7, transparent: true, opacity: 0.28 });
    coinGroup.add(new THREE.Line(innerGeom, innerMat));
  }

  // Machinable boundary guide ring at Z = edgeZ + 0.02
  const ringPts = [];
  const zCutRing = (hasMargin ? 0.0 : edgeZ) + 0.02;
  for (let k = 0; k <= 160; k++) {
    const th = (k / 160) * Math.PI * 2;
    ringPts.push(new THREE.Vector3(Math.cos(th) * cutR, Math.sin(th) * cutR, zCutRing));
  }
  const ringGeom = new THREE.BufferGeometry().setFromPoints(ringPts);
  const ringMat = new THREE.LineBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.55 });
  coinGroup.add(new THREE.Line(ringGeom, ringMat));

  // If top of blank was faced below Z=0, show faint Z=0 raw stock reference ring
  if (edgeZ < -0.005) {
    const rawPts = [];
    for (let k = 0; k <= 160; k++) {
      const th = (k / 160) * Math.PI * 2;
      rawPts.push(new THREE.Vector3(Math.cos(th) * radius, Math.sin(th) * radius, 0.0));
    }
    const rawGeom = new THREE.BufferGeometry().setFromPoints(rawPts);
    const rawMat = new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.38 });
    coinGroup.add(new THREE.Line(rawGeom, rawMat));
  }

  updateAreaMaskOverlay();
}

function updateAreaMaskOverlay() {
  if (typeof areaMaskOverlayGroup === "undefined" || !state.project) return;
  disposeGroup(areaMaskOverlayGroup);

  const ops = getSideOps() || [];
  let activeOp = null;
  if (state.activeAreaMaskOpId) {
    activeOp = ops.find((o) => o.id === state.activeAreaMaskOpId && o.area_mask_enabled);
  }
  if (!activeOp) {
    activeOp = ops.find((o) => o.enabled && o.area_mask_enabled) || ops.find((o) => o.area_mask_enabled);
  }
  if (!activeOp) return;

  const rOuterBlank = 0.5 * (state.project?.blank?.diameter || 40);

  const zExag = parseFloat(document.getElementById("visualZExag")?.value || "1") || 1.0;
  const sideSetup = getSideSetup();
  let surfaceZ = 0.0;
  if (state.activeStage !== "blank" && sideSetup) {
    surfaceZ = -(sideSetup.face_depth || 0) * zExag;
  }
  const zOverlay = surfaceZ + 0.08;
  const zLine = zOverlay + 0.005;

  const fillMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const borderMat = new THREE.LineBasicMaterial({
    color: 0x7dd3fc,
    transparent: true,
    opacity: 0.95,
  });

  if (activeOp.area_mask_mode === "cartesian") {
    const xMinRaw = activeOp.area_mask_x_min != null ? Number(activeOp.area_mask_x_min) : -rOuterBlank;
    const xMaxRaw = activeOp.area_mask_x_max != null ? Number(activeOp.area_mask_x_max) : rOuterBlank;
    const yMinRaw = activeOp.area_mask_y_min != null ? Number(activeOp.area_mask_y_min) : -rOuterBlank;
    const yMaxRaw = activeOp.area_mask_y_max != null ? Number(activeOp.area_mask_y_max) : rOuterBlank;

    const xMin = Math.max(-rOuterBlank, Math.min(rOuterBlank, Number.isFinite(xMinRaw) ? xMinRaw : -rOuterBlank));
    const xMax = Math.max(-rOuterBlank, Math.min(rOuterBlank, Number.isFinite(xMaxRaw) ? xMaxRaw : rOuterBlank));
    const yMin = Math.max(-rOuterBlank, Math.min(rOuterBlank, Number.isFinite(yMinRaw) ? yMinRaw : -rOuterBlank));
    const yMax = Math.max(-rOuterBlank, Math.min(rOuterBlank, Number.isFinite(yMaxRaw) ? yMaxRaw : rOuterBlank));

    if (xMax > xMin + 1e-4 && yMax > yMin + 1e-4) {
      const fillGeom = new THREE.PlaneGeometry(xMax - xMin, yMax - yMin);
      fillGeom.translate((xMin + xMax) / 2, (yMin + yMax) / 2, zOverlay);
      areaMaskOverlayGroup.add(new THREE.Mesh(fillGeom, fillMat));

      const rectPts = [
        new THREE.Vector3(xMin, yMin, zLine),
        new THREE.Vector3(xMax, yMin, zLine),
        new THREE.Vector3(xMax, yMax, zLine),
        new THREE.Vector3(xMin, yMax, zLine),
      ];
      areaMaskOverlayGroup.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(rectPts), borderMat));
    }
    return;
  }

  const rMin = Math.max(0, Number(activeOp.area_mask_r_min ?? 0) || 0);
  const rMaxRaw = activeOp.area_mask_r_max != null ? Number(activeOp.area_mask_r_max) : rOuterBlank;
  const rMax = Math.min(rOuterBlank, Number.isFinite(rMaxRaw) ? rMaxRaw : rOuterBlank);
  if (rMax <= rMin + 1e-4) return;

  const hasAngleMask =
    activeOp.area_mask_angle_min_deg != null || activeOp.area_mask_angle_max_deg != null;
  let aMinDeg = activeOp.area_mask_angle_min_deg != null ? Number(activeOp.area_mask_angle_min_deg) : 0;
  let aMaxDeg = activeOp.area_mask_angle_max_deg != null ? Number(activeOp.area_mask_angle_max_deg) : 360;
  if (!Number.isFinite(aMinDeg)) aMinDeg = 0;
  if (!Number.isFinite(aMaxDeg)) aMaxDeg = 360;

  let spanDeg = hasAngleMask ? aMaxDeg - aMinDeg : 360;
  if (hasAngleMask && spanDeg <= 0) {
    spanDeg = ((aMaxDeg - aMinDeg) % 360 + 360) % 360;
    if (spanDeg === 0 && aMinDeg !== aMaxDeg) spanDeg = 360;
  }
  spanDeg = Math.min(360, spanDeg);
  if (spanDeg <= 1e-4) return;

  const thetaStart = (aMinDeg * Math.PI) / 180;
  const thetaLength = (spanDeg * Math.PI) / 180;
  const isFullCircle = spanDeg >= 359.999;

  const segs = Math.max(24, Math.round((spanDeg / 360) * 160));
  const fillGeom = new THREE.RingGeometry(
    Math.max(0.001, rMin),
    rMax,
    segs,
    1,
    thetaStart,
    thetaLength
  );
  fillGeom.translate(0, 0, zOverlay);
  areaMaskOverlayGroup.add(new THREE.Mesh(fillGeom, fillMat));

  const buildArcPoints = (r) => {
    const pts = [];
    for (let k = 0; k <= segs; k++) {
      const th = thetaStart + (k / segs) * thetaLength;
      pts.push(new THREE.Vector3(Math.cos(th) * r, Math.sin(th) * r, zLine));
    }
    return pts;
  };

  if (rMin > 0.01) {
    const innerGeom = new THREE.BufferGeometry().setFromPoints(buildArcPoints(rMin));
    areaMaskOverlayGroup.add(new THREE.Line(innerGeom, borderMat));
  }

  if (rMax < rOuterBlank - 0.01 || !isFullCircle) {
    const outerGeom = new THREE.BufferGeometry().setFromPoints(buildArcPoints(rMax));
    areaMaskOverlayGroup.add(new THREE.Line(outerGeom, borderMat));
  }

  if (!isFullCircle) {
    const endRad = thetaStart + thetaLength;
    const edge1Pts = [
      new THREE.Vector3(Math.cos(thetaStart) * rMin, Math.sin(thetaStart) * rMin, zLine),
      new THREE.Vector3(Math.cos(thetaStart) * rMax, Math.sin(thetaStart) * rMax, zLine),
    ];
    const edge2Pts = [
      new THREE.Vector3(Math.cos(endRad) * rMin, Math.sin(endRad) * rMin, zLine),
      new THREE.Vector3(Math.cos(endRad) * rMax, Math.sin(endRad) * rMax, zLine),
    ];
    areaMaskOverlayGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(edge1Pts), borderMat));
    areaMaskOverlayGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(edge2Pts), borderMat));
  }
}

function updateTimelineBarVisibility() {
  const bar = document.getElementById("timelineBar");
  if (!bar) return;
  const camSide = state.camData[state.activeSide];
  const hasOps = Boolean(camSide && camSide.operations && camSide.operations.length > 0);
  bar.style.display = hasOps && !state.isGenerating ? "flex" : "none";
}

function stopTimelinePlayback() {
  state.timelinePlaying = false;
  if (state.timelineRafId !== null) {
    cancelAnimationFrame(state.timelineRafId);
    state.timelineRafId = null;
  }
  const btn = document.getElementById("btnTimelinePlay");
  if (btn) btn.textContent = "▶";
}

function stepTimelinePlayback(now) {
  if (!state.timelinePlaying) return;
  const dt = Math.min(0.1, Math.max(0, (now - state.timelineLastTs) / 1000));
  state.timelineLastTs = now;
  const speed = parseFloat(document.getElementById("timelineSpeed")?.value || "16") || 16;
  const camSide = state.camData[state.activeSide];
  const estTimeSec = Number(camSide?.total_estimated_time_sec) || 0;
  const legacyBaseDurationSec =
    estTimeSec > 0
      ? Math.max(12, Math.min(45, estTimeSec / 30))
      : Math.max(12, Math.min(40, (state.timelineTotalSegs || 6000) / 1500));
  const baseDurationSec = legacyBaseDurationSec * 16;
  const nextFrac = Math.min(1.0, state.timelineFrac + (dt * speed) / baseDurationSec);
  applyTimelineFraction(nextFrac, { syncStage: true });
  if (nextFrac >= 1.0) {
    stopTimelinePlayback();
    applyTimelineFraction(1.0, { syncStage: true });
  } else {
    state.timelineRafId = requestAnimationFrame(stepTimelinePlayback);
  }
}

function startTimelinePlayback() {
  if (!state.timelineEntries || state.timelineEntries.length === 0) return;
  if (state.timelineFrac >= 0.9999) {
    state.timelineFrac = 0.0;
  }
  state.timelinePlaying = true;
  state.timelineLastTs = performance.now();
  const btn = document.getElementById("btnTimelinePlay");
  if (btn) btn.textContent = "⏸";
  state.timelineRafId = requestAnimationFrame(stepTimelinePlayback);
}

function applyTimelineFraction(frac, { syncStage = true, skipStockRebuild = false } = {}) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(frac) ? frac : 1.0));
  state.timelineFrac = clamped;

  const slider = document.getElementById("timelineSlider");
  if (slider) slider.value = String(Math.round(clamped * 1000));

  const readout = document.getElementById("timelineReadout");
  const entries = state.timelineEntries || [];
  if (entries.length === 0 || state.timelineTotalSegs === 0) {
    if (readout) readout.textContent = `${Math.round(clamped * 100)}%`;
    updateToolMarker(0, 0, 0, false);
    return;
  }

  const showAllOps = !syncStage && state.activeStage === "target";
  const showNoOps = (!syncStage && state.activeStage === "blank") || (syncStage && clamped <= 0);

  let opIdx = 0;
  let localU = 0;
  const stageIdx =
    !syncStage && state.activeStage !== "target" && state.activeStage !== "blank"
      ? entries.findIndex((e) => e.opId === state.activeStage)
      : -1;

  if (stageIdx >= 0) {
    opIdx = stageIdx;
    const activeEntry = entries[opIdx];
    const span = activeEntry.endFrac - activeEntry.startFrac;
    if (clamped >= activeEntry.endFrac - 1e-12) {
      localU = 1;
    } else if (clamped <= activeEntry.startFrac + 1e-12) {
      localU = 0;
    } else {
      localU = span > 1e-12 ? Math.max(0, Math.min(1, (clamped - activeEntry.startFrac) / span)) : 1;
    }
  } else if (clamped <= 0) {
    opIdx = 0;
    localU = 0;
  } else if (clamped >= 1) {
    opIdx = entries.length - 1;
    localU = 1;
  } else {
    opIdx = entries.length - 1;
    for (let i = 0; i < entries.length; i++) {
      if (clamped <= entries[i].endFrac + 1e-12) {
        opIdx = i;
        break;
      }
    }
    const activeEntry = entries[opIdx];
    const span = activeEntry.endFrac - activeEntry.startFrac;
    localU = span > 1e-12 ? Math.max(0, Math.min(1, (clamped - activeEntry.startFrac) / span)) : 1;
  }

  let markerX = 0;
  let markerY = 0;
  let markerZ = 0;
  let hasMarkerPos = false;

  if (showNoOps) {
    for (let i = 0; i < entries.length; i++) {
      for (const seg of entries[i].segments) {
        seg.lineSeg.geometry.setDrawRange(0, 0);
      }
    }
  } else if (showAllOps) {
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      if (i < opIdx || clamped >= 1) {
        for (const seg of entry.segments) {
          seg.lineSeg.geometry.setDrawRange(0, seg.segCount * 2);
        }
        if (entry.segments.length > 0) {
          const lastSeg = entry.segments[entry.segments.length - 1];
          const base = (lastSeg.segCount - 1) * 6;
          markerX = lastSeg.positions[base + 3];
          markerY = lastSeg.positions[base + 4];
          markerZ = lastSeg.positions[base + 5];
          hasMarkerPos = true;
        }
      } else if (i > opIdx) {
        for (const seg of entry.segments) {
          seg.lineSeg.geometry.setDrawRange(0, 0);
        }
      } else {
        const targetSegs = Math.floor(localU * entry.totalSegs);
        let remaining = targetSegs;
        for (const seg of entry.segments) {
          const drawSegs = Math.max(0, Math.min(seg.segCount, remaining));
          seg.lineSeg.geometry.setDrawRange(0, drawSegs * 2);
          if (drawSegs > 0) {
            const base = (drawSegs - 1) * 6;
            markerX = seg.positions[base + 3];
            markerY = seg.positions[base + 4];
            markerZ = seg.positions[base + 5];
            hasMarkerPos = true;
          }
          remaining -= drawSegs;
        }
      }
    }
  } else {
    // Single-operation stage or timeline scrub/playback: show ONLY opIdx's toolpaths
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i];
      if (i !== opIdx) {
        for (const seg of entry.segments) {
          seg.lineSeg.geometry.setDrawRange(0, 0);
        }
      } else {
        const targetSegs =
          clamped >= 1 || localU >= 1 - 1e-12
            ? entry.totalSegs
            : Math.floor(localU * entry.totalSegs);
        let remaining = targetSegs;
        for (const seg of entry.segments) {
          const drawSegs = Math.max(0, Math.min(seg.segCount, remaining));
          seg.lineSeg.geometry.setDrawRange(0, drawSegs * 2);
          if (drawSegs > 0) {
            const base = (drawSegs - 1) * 6;
            markerX = seg.positions[base + 3];
            markerY = seg.positions[base + 4];
            markerZ = seg.positions[base + 5];
            hasMarkerPos = true;
          }
          remaining -= drawSegs;
        }
      }
    }
  }

  const showMarker = !showNoOps && hasMarkerPos && clamped > 0 && (clamped < 1 || state.timelinePlaying);
  updateToolMarker(markerX, markerY, markerZ, showMarker);

  const activeEntry = entries[opIdx];
  const pct = Math.round(clamped * 100);
  if (readout) {
    if (showNoOps) {
      readout.textContent = `Raw Blank · 0%`;
    } else if (showAllOps) {
      readout.textContent = `All Ops (${entries.length}) · ${pct}%`;
    } else {
      readout.textContent = `Op ${opIdx}: ${activeEntry.label} · ${pct}%`;
    }
  }

  if (syncStage) {
    const desiredStage = clamped <= 0 ? "blank" : activeEntry.opId;
    if (desiredStage !== state.activeStage) {
      state.activeStage = desiredStage;
      const pills = document.querySelectorAll("#stagePills .pill");
      pills.forEach((pill) => {
        pill.classList.toggle("active", pill.dataset.stage === desiredStage);
      });
      if (!skipStockRebuild) {
        rebuildCoinMesh();
      }
    }
  }
}

function setTimelineFraction(frac, opts = {}) {
  applyTimelineFraction(frac, opts);
}

function rebuildToolpathLines() {
  disposeGroup(toolpathGroup);
  state.timelineEntries = [];
  state.timelineTotalSegs = 0;

  const camSide = state.camData[state.activeSide];
  if (!camSide || !camSide.operations || camSide.operations.length === 0) {
    updateToolMarker(0, 0, 0, false);
    updateTimelineBarVisibility();
    rebuildParametricPreviewLines();
    return;
  }

  const zExag = parseFloat(document.getElementById("visualZExag")?.value || "1") || 1.0;
  const showCut = document.getElementById("chkShowCut").checked;
  const showPre = document.getElementById("chkShowPreRelief").checked;
  const showRapid = document.getElementById("chkShowRapids").checked;

  // Render every Float32 segment directly with zero decimation so circular arcs & micro-relief stay exact
  const buildRoleSegments = (role, b64, colorHex, opacity, zLift = 0.015) => {
    const arr = decodeFloat32B64(b64);
    if (arr.length < 6) return null;
    for (let k = 2; k < arr.length; k += 3) {
      arr[k] = (arr[k] < 0 ? arr[k] * zExag : arr[k]) + zLift;
    }
    const segCount = Math.floor(arr.length / 6);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    geom.setDrawRange(0, segCount * 2);
    const mat = new THREE.LineBasicMaterial({
      color: colorHex,
      transparent: opacity < 1.0,
      opacity,
    });
    const lineSeg = new THREE.LineSegments(geom, mat);
    lineSeg.renderOrder = 2;
    toolpathGroup.add(lineSeg);
    return { role, lineSeg, positions: arr, segCount };
  };

  const sideOps = getSideOps();
  const rolePalette = {
    chamfer: 0xfacc15,
    pre_relief: 0xf59e0b,
    overload: 0xff5722,
    rapid: 0xa855f7,
  };
  const cutPalette = [0x38bdf8, 0x22d3ee, 0x34d399, 0xa3e635];

  let totalSegs = 0;
  camSide.operations.forEach((op, idx) => {
    const opCfg = sideOps.find((x) => x.id === op.op_id);
    const strategy = opCfg?.strategy || op.stats?.strategy;
    const isChamferOp = strategy === "chamfer_rim";
    const isAnisoOp = strategy === "anisotropic_engrave";
    const cutCol = isChamferOp ? rolePalette.chamfer : cutPalette[idx % cutPalette.length];
    const segments = [];

    // Anisotropic micro-grooves sit below the nominal coin surface (z_base - engrave_depth - depth_mod * lum)
    // while simulated stock preserves the nominal surface. Lift cut segments above the surface mesh by the
    // scaled groove depth so the opaque coin mesh never Z-occludes the toolpaths.
    let anisoZLift = 0;
    if (isAnisoOp) {
      anisoZLift =
        ((Number(opCfg?.aniso_engrave_depth_mm) || 0.03) +
          Math.max(0, Number(opCfg?.aniso_depth_mod_mm) || 0.0)) *
          zExag +
        0.06;
      // Lift anisotropic cut segments cleanly above the currently rendered coin surface
      // (Target Relief or active simulated-stock stage, e.g. when Face Top was omitted).
      if (op.paths?.cut_b64) {
        const activeOpEntry =
          state.activeStage && state.activeStage !== "target" && state.activeStage !== "blank"
            ? camSide.operations.find((o) => o.op_id === state.activeStage)
            : null;
        const surfaceB64 =
          state.activeStage === "target"
            ? camSide.target_z_b64
            : activeOpEntry?.stock_after_b64 || op.stock_after_b64;
        const surfGw =
          state.activeStage === "target"
            ? camSide.grid_width
            : activeOpEntry?.grid_width || op.grid_width || camSide.grid_width;
        const surfGh =
          state.activeStage === "target"
            ? camSide.grid_height
            : activeOpEntry?.grid_height || op.grid_height || camSide.grid_height;
        if (surfaceB64) {
          const surfArr = decodeFloat32B64(surfaceB64);
          const cutArr = decodeFloat32B64(op.paths.cut_b64);
          if (surfArr.length > 0 && cutArr.length >= 6) {
            const xMin = camSide.x_min;
            const xMax = camSide.x_max;
            const yMin = camSide.y_min;
            const yMax = camSide.y_max;
            const xSpan = xMax - xMin;
            const ySpan = yMax - yMin;
            const hasValidSurfGrid =
              surfGw >= 2 &&
              surfGh >= 2 &&
              surfArr.length === surfGw * surfGh &&
              xSpan > 1e-6 &&
              ySpan > 1e-6;
            const isAnisoSurface = state.project?.[state.activeSide]?.surface_mode === "anisotropic";
            const isRimOnlyAniso = opCfg?.aniso_region_mask === "rim_only";

            if (hasValidSurfGrid && isRimOnlyAniso) {
              // Scan the rim annulus for the highest rendered rim crest (and nominal -face_depth)
              // so anisotropic rim grooves sit cleanly above the proud rim top mesh.
              const radius = (state.project?.blank?.diameter || 40) * 0.5;
              const cutR = Math.min(
                radius,
                Math.max(0.5, camSide.cut_radius ?? radius - (state.project?.blank?.rim_margin || 0))
              );
              const sideSetup = getSideSetup();
              const hasRim = Boolean(
                sideSetup?.add_coin_rim &&
                  (sideSetup.rim_width || 0) > 1e-4 &&
                  cutR - sideSetup.rim_width > 0.35
              );
              const rInner = hasRim ? cutR - sideSetup.rim_width : 0.0;
              const rInner2 = rInner * rInner;
              const cutR2 = cutR * cutR;
              let rimSurfMax = -(Number(sideSetup?.face_depth) || 0);
              for (let i = 0; i < surfGh; i++) {
                const y = yMin + (i / (surfGh - 1)) * ySpan;
                const y2 = y * y;
                if (y2 > cutR2) continue;
                const rowOff = i * surfGw;
                for (let j = 0; j < surfGw; j++) {
                  const x = xMin + (j / (surfGw - 1)) * xSpan;
                  const r2 = x * x + y2;
                  if (r2 >= rInner2 && r2 <= cutR2) {
                    const zv = surfArr[rowOff + j];
                    if (zv > rimSurfMax) rimSurfMax = zv;
                  }
                }
              }
              let cutMin = Infinity;
              for (let k = 2; k < cutArr.length; k += 3) {
                if (cutArr[k] < cutMin) cutMin = cutArr[k];
              }
              if (Number.isFinite(rimSurfMax) && Number.isFinite(cutMin)) {
                const surfDispZ = rimSurfMax < 0 ? rimSurfMax * zExag : rimSurfMax;
                const cutDispZ = cutMin < 0 ? cutMin * zExag : cutMin;
                anisoZLift = Math.max(anisoZLift, surfDispZ - cutDispZ + 0.06);
              }
            } else if (hasValidSurfGrid && isAnisoSurface) {
              // Scan the machined interior face (excluding outer margin / raised rim) for the highest
              // stock crest so ball-nose / tapered-ball Face Top scallop cusps never bury toolpath lines.
              const radius = (state.project?.blank?.diameter || 40) * 0.5;
              const cutR = Math.min(
                radius,
                Math.max(0.5, camSide.cut_radius ?? radius - (state.project?.blank?.rim_margin || 0))
              );
              const sideSetup = getSideSetup();
              const hasRim = Boolean(
                sideSetup?.add_coin_rim &&
                  (sideSetup.rim_width || 0) > 1e-4 &&
                  cutR - sideSetup.rim_width > 0.35
              );
              const rInner = hasRim ? cutR - sideSetup.rim_width : cutR;
              const cellSize = Math.max(xSpan / (surfGw - 1), ySpan / (surfGh - 1));
              const safeR = Math.max(0.5, rInner - cellSize);
              const safeR2 = safeR * safeR;

              let surfMax = -Infinity;
              for (let i = 0; i < surfGh; i++) {
                const y = yMin + (i / (surfGh - 1)) * ySpan;
                const y2 = y * y;
                if (y2 > safeR2) continue;
                const rowOff = i * surfGw;
                for (let j = 0; j < surfGw; j++) {
                  const x = xMin + (j / (surfGw - 1)) * xSpan;
                  if (x * x + y2 <= safeR2) {
                    const zv = surfArr[rowOff + j];
                    if (zv > surfMax) surfMax = zv;
                  }
                }
              }
              if (!Number.isFinite(surfMax)) {
                surfMax = surfArr[Math.floor(surfArr.length / 2)];
              }
              let cutMin = Infinity;
              for (let k = 2; k < cutArr.length; k += 3) {
                if (cutArr[k] < cutMin) cutMin = cutArr[k];
              }
              if (Number.isFinite(surfMax) && Number.isFinite(cutMin)) {
                const surfDispZ = surfMax < 0 ? surfMax * zExag : surfMax;
                const cutDispZ = cutMin < 0 ? cutMin * zExag : cutMin;
                anisoZLift = Math.max(0.06, surfDispZ - cutDispZ + 0.06);
              }
            } else if (hasValidSurfGrid) {
              // Hybrid coin: sample local rendered surface Z along every cut vertex and segment midpoint
              // so ball-nose cusps under grooves are cleared without being inflated by tall 3D relief elsewhere.
              const invX = (surfGw - 1) / xSpan;
              const invY = (surfGh - 1) / ySpan;
              const maxJ = surfGw - 2;
              const maxI = surfGh - 2;
              const sampleBilinear = (qx, qy) => {
                const fx = Math.max(0, Math.min(surfGw - 1.000001, (qx - xMin) * invX));
                const fy = Math.max(0, Math.min(surfGh - 1.000001, (qy - yMin) * invY));
                const j0 = Math.min(maxJ, Math.floor(fx));
                const i0 = Math.min(maxI, Math.floor(fy));
                const tx = fx - j0;
                const ty = fy - i0;
                const r0 = i0 * surfGw + j0;
                const r1 = r0 + surfGw;
                const z0 = surfArr[r0] * (1 - tx) + surfArr[r0 + 1] * tx;
                const z1 = surfArr[r1] * (1 - tx) + surfArr[r1 + 1] * tx;
                return z0 * (1 - ty) + z1 * ty;
              };
              let maxDelta = -Infinity;
              for (let k = 0; k + 5 < cutArr.length; k += 6) {
                const x0 = cutArr[k], y0 = cutArr[k + 1], z0 = cutArr[k + 2];
                const x1 = cutArr[k + 3], y1 = cutArr[k + 4], z1 = cutArr[k + 5];
                const s0 = sampleBilinear(x0, y0);
                const s1 = sampleBilinear(x1, y1);
                const sm = sampleBilinear((x0 + x1) * 0.5, (y0 + y1) * 0.5);
                const zm = (z0 + z1) * 0.5;
                const d0 = (s0 < 0 ? s0 * zExag : s0) - (z0 < 0 ? z0 * zExag : z0);
                const d1 = (s1 < 0 ? s1 * zExag : s1) - (z1 < 0 ? z1 * zExag : z1);
                const dm = (sm < 0 ? sm * zExag : sm) - (zm < 0 ? zm * zExag : zm);
                const segMax = Math.max(d0, d1, dm);
                if (segMax > maxDelta) maxDelta = segMax;
              }
              if (Number.isFinite(maxDelta)) {
                anisoZLift = Math.max(anisoZLift, maxDelta + 0.06);
              }
            } else {
              const surfCenter = surfArr[Math.floor(surfArr.length / 2)];
              let cutMin = Infinity;
              for (let k = 2; k < cutArr.length; k += 3) {
                if (cutArr[k] < cutMin) cutMin = cutArr[k];
              }
              if (Number.isFinite(surfCenter) && Number.isFinite(cutMin)) {
                const surfDispZ = surfCenter < 0 ? surfCenter * zExag : surfCenter;
                const cutDispZ = cutMin < 0 ? cutMin * zExag : cutMin;
                if (isAnisoSurface) {
                  anisoZLift = Math.max(0.06, surfDispZ - cutDispZ + 0.06);
                } else {
                  anisoZLift = Math.max(anisoZLift, surfDispZ - cutDispZ + 0.06);
                }
              }
            }
          }
        }
      }
    }
    const cutZLift = isChamferOp ? 0.022 : isAnisoOp ? anisoZLift : 0.015;

    if (showCut && op.paths?.cut_b64) {
      const seg = buildRoleSegments("cut", op.paths.cut_b64, cutCol, isChamferOp ? 0.96 : 0.9, cutZLift);
      if (seg) segments.push(seg);
    }
    if (showCut && op.paths?.overload_b64) {
      const seg = buildRoleSegments("overload", op.paths.overload_b64, rolePalette.overload, 0.98, 0.028);
      if (seg) segments.push(seg);
    }
    if (showCut && op.paths?.chamfer_b64 && op.paths.chamfer_b64 !== op.paths?.cut_b64) {
      const seg = buildRoleSegments("chamfer", op.paths.chamfer_b64, rolePalette.chamfer, 0.96, 0.022);
      if (seg) segments.push(seg);
    }
    if (showPre && op.paths?.prerelief_b64) {
      const seg = buildRoleSegments("prerelief", op.paths.prerelief_b64, rolePalette.pre_relief, 0.95, 0.025);
      if (seg) segments.push(seg);
    }
    if (showRapid && op.paths?.rapid_b64) {
      const seg = buildRoleSegments("rapid", op.paths.rapid_b64, rolePalette.rapid, 0.42, 0.01);
      if (seg) segments.push(seg);
    }

    const opSegs = segments.reduce((sum, s) => sum + s.segCount, 0);
    totalSegs += opSegs;
    state.timelineEntries.push({
      opId: op.op_id,
      label: opCfg ? opCfg.name : op.op_id,
      segments,
      totalSegs: opSegs,
      startFrac: 0,
      endFrac: 1,
    });
  });

  state.timelineTotalSegs = totalSegs;
  if (totalSegs > 0) {
    let cumSegs = 0;
    for (const entry of state.timelineEntries) {
      entry.startFrac = cumSegs / totalSegs;
      cumSegs += entry.totalSegs;
      entry.endFrac = cumSegs / totalSegs;
    }
  }

  let targetFrac = state.timelineFrac;
  if (state.isGenerating || state.activeStage === "target") {
    targetFrac = 1.0;
  } else if (state.activeStage === "blank") {
    targetFrac = 0.0;
  } else {
    const stageEntry = state.timelineEntries.find((e) => e.opId === state.activeStage);
    if (stageEntry && !state.timelinePlaying) {
      targetFrac = stageEntry.endFrac;
    }
  }
  applyTimelineFraction(targetFrac, { syncStage: false, skipStockRebuild: true });
  updateTimelineBarVisibility();
  rebuildParametricPreviewLines();
}

function rebuildParametricPreviewLines() {
  if (typeof parametricPreviewGroup === "undefined" || !parametricPreviewGroup) return;
  disposeGroup(parametricPreviewGroup);
  const showCutEl = document.getElementById("chkShowCut");
  if (showCutEl && !showCutEl.checked) return;

  if (state.parametricPreviewOpId) {
    const sideOps = getSideOps();
    const previewOp = sideOps.find((x) => x.id === state.parametricPreviewOpId);
    if (!previewOp || !previewOp.enabled || previewOp.strategy !== "parametric_curve") return;
    const camSide = state.camData[state.activeSide];
    const staleSet = state.staleOpIds[state.activeSide];
    const hasFreshGeneratedPath =
      Boolean(camSide?.operations?.some((o) => o.op_id === previewOp.id)) &&
      !(staleSet && staleSet.has(previewOp.id));
    if (hasFreshGeneratedPath) return;
  }

  const curves = state.parametricPreviewCurves;
  if (!Array.isArray(curves) || curves.length === 0) return;

  const zExag = parseFloat(document.getElementById("visualZExag")?.value || "1") || 1.0;
  const zLift = 0.035;
  let segCount = 0;
  for (const c of curves) {
    if (Array.isArray(c) && c.length >= 2) segCount += c.length - 1;
  }
  if (segCount === 0) return;

  const positions = new Float32Array(segCount * 6);
  let ptr = 0;
  for (const c of curves) {
    if (!Array.isArray(c) || c.length < 2) continue;
    for (let i = 0; i < c.length - 1; i++) {
      const p0 = c[i];
      const p1 = c[i + 1];
      if (!Array.isArray(p0) || !Array.isArray(p1) || p0.length < 3 || p1.length < 3) continue;
      const z0 = (p0[2] < 0 ? p0[2] * zExag : p0[2]) + zLift;
      const z1 = (p1[2] < 0 ? p1[2] * zExag : p1[2]) + zLift;
      positions[ptr++] = p0[0];
      positions[ptr++] = p0[1];
      positions[ptr++] = z0;
      positions[ptr++] = p1[0];
      positions[ptr++] = p1[1];
      positions[ptr++] = z1;
    }
  }
  const used = ptr < positions.length ? positions.subarray(0, ptr) : positions;
  if (used.length < 6) return;
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(used, 3));
  const mat = new THREE.LineBasicMaterial({
    color: 0x2dd4bf,
    transparent: true,
    opacity: 0.92,
  });
  parametricPreviewGroup.add(new THREE.LineSegments(geom, mat));
}

function rebuildProbeOverlay() {
  disposeGroup(probeGroup);
  if (!document.getElementById("chkShowProbe").checked) return;

  const zPlane = 0.08;

  // 1. Standalone Z-Height Origin Probe (Z = 0) target marker (cyan ring + gold touch point)
  if (state.project?.autolevel?.z_probe_enabled) {
    const zp = resolveZProbeInfo();
    const zx = zp.x;
    const zy = zp.y;
    const zExag = parseFloat(document.getElementById("visualZExag")?.value || "1") || 1.0;
    const sideSetup = getSideSetup();
    let surfaceZ = 0.0;
    if (state.activeStage !== "blank" && sideSetup) {
      surfaceZ = -(sideSetup.face_depth || 0) * zExag;
    }
    const zMark = Math.max(surfaceZ + 0.11, 0.11);

    const ringGeom = new THREE.RingGeometry(0.82, 1.12, 48);
    ringGeom.translate(zx, zy, zMark);
    probeGroup.add(
      new THREE.Mesh(
        ringGeom,
        new THREE.MeshBasicMaterial({
          color: 0x22d3ee,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.95,
        })
      )
    );

    const sphereGeom = new THREE.SphereGeometry(0.46, 18, 18);
    const sphereMesh = new THREE.Mesh(
      sphereGeom,
      new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
    );
    sphereMesh.position.set(zx, zy, zMark + 0.04);
    probeGroup.add(sphereMesh);

    const tickIn = 1.18;
    const tickOut = 1.75;
    const stemTop = zMark + 3.2;
    const crossVerts = new Float32Array([
      zx - tickOut, zy, zMark, zx - tickIn, zy, zMark,
      zx + tickIn, zy, zMark, zx + tickOut, zy, zMark,
      zx, zy - tickOut, zMark, zx, zy - tickIn, zMark,
      zx, zy + tickIn, zMark, zx, zy + tickOut, zMark,
      zx, zy, zMark + 0.45, zx, zy, stemTop,
    ]);
    const crossGeom = new THREE.BufferGeometry();
    crossGeom.setAttribute("position", new THREE.BufferAttribute(crossVerts, 3));
    probeGroup.add(
      new THREE.LineSegments(
        crossGeom,
        new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.92 })
      )
    );

    const coneGeom = new THREE.ConeGeometry(0.42, 0.95, 16);
    coneGeom.rotateX(-Math.PI / 2);
    const coneMesh = new THREE.Mesh(
      coneGeom,
      new THREE.MeshBasicMaterial({ color: 0xfbbf24 })
    );
    coneMesh.position.set(zx, zy, zMark + 1.05);
    probeGroup.add(coneMesh);
  }

  // 2. Surface Auto-Leveling overlay
  const al = state.autolevelPreview;
  if (!al || al.mode === "none") return;

  if (al.mode === "inscribed_g32") {
    const g = al.inscribed_g32;
    const cPts = [];
    for (let k = 0; k <= 96; k++) {
      const th = (k / 96) * Math.PI * 2;
      cPts.push(new THREE.Vector3(Math.cos(th) * g.safe_radius, Math.sin(th) * g.safe_radius, zPlane));
    }
    probeGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(cPts),
        new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.5 })
      )
    );
    const x0 = g.x0, y0 = g.y0, x1 = x0 + g.width_a, y1 = y0 + g.length_b;
    const sqPts = [
      new THREE.Vector3(x0, y0, zPlane),
      new THREE.Vector3(x1, y0, zPlane),
      new THREE.Vector3(x1, y1, zPlane),
      new THREE.Vector3(x0, y1, zPlane),
      new THREE.Vector3(x0, y0, zPlane),
    ];
    probeGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(sqPts),
        new THREE.LineBasicMaterial({ color: 0x34d399 })
      )
    );
    const dotGeom = new THREE.SphereGeometry(0.32, 12, 12);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0x10b981 });
    g.points_xy.forEach(([px, py]) => {
      const m = new THREE.Mesh(dotGeom, dotMat);
      m.position.set(px, py, zPlane);
      probeGroup.add(m);
    });
  } else {
    const cp = al.circular_probe;
    const cPts = [];
    for (let k = 0; k <= 96; k++) {
      const th = (k / 96) * Math.PI * 2;
      cPts.push(new THREE.Vector3(Math.cos(th) * cp.safe_radius, Math.sin(th) * cp.safe_radius, zPlane));
    }
    probeGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(cPts),
        new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.75 })
      )
    );

    const measuredMap = new Map();
    (cp.measurements || []).forEach((m) => {
      measuredMap.set(`${m.x.toFixed(2)},${m.y.toFixed(2)}`, m.z);
    });

    const dotGeom = new THREE.SphereGeometry(0.36, 14, 14);
    cp.points_xy.forEach(([px, py]) => {
      const key = `${px.toFixed(2)},${py.toFixed(2)}`;
      const hasZ = measuredMap.has(key);
      const dz = hasZ ? measuredMap.get(key) : 0.0;
      const col = hasZ ? (dz >= 0 ? 0x10b981 : 0x38bdf8) : 0x94a3b8;
      const m = new THREE.Mesh(dotGeom, new THREE.MeshBasicMaterial({ color: col }));
      m.position.set(px, py, hasZ ? 1.5 + dz * 20.0 : zPlane);
      probeGroup.add(m);
    });

    if (cp.warp_grid_b64 && cp.warp_grid_w > 2) {
      const wArr = decodeFloat32B64(cp.warp_grid_b64);
      const ww = cp.warp_grid_w;
      const wh = cp.warp_grid_h;
      const rBlank = state.project.blank.diameter * 0.5;
      const pos = [];
      const cols = [];
      const idxs = [];
      for (let i = 0; i < wh; i++) {
        const y = -rBlank + (i / (wh - 1)) * (2 * rBlank);
        for (let j = 0; j < ww; j++) {
          const x = -rBlank + (j / (ww - 1)) * (2 * rBlank);
          const dz = wArr[i * ww + j] || 0;
          pos.push(x, y, 1.5 + dz * 20.0);
          const norm = Math.max(-1, Math.min(1, dz / 0.08));
          cols.push(0.2 + 0.7 * Math.max(0, norm), 0.75 - 0.3 * Math.abs(norm), 0.3 + 0.7 * Math.max(0, -norm));
        }
      }
      for (let i = 0; i < wh - 1; i++) {
        for (let j = 0; j < ww - 1; j++) {
          const x = -rBlank + ((j + 0.5) / (ww - 1)) * (2 * rBlank);
          const y = -rBlank + ((i + 0.5) / (wh - 1)) * (2 * rBlank);
          if (x * x + y * y <= rBlank * rBlank) {
            const a = i * ww + j;
            idxs.push(a, a + 1, a + ww + 1, a, a + ww + 1, a + ww);
          }
        }
      }
      const wg = new THREE.BufferGeometry();
      wg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      wg.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
      wg.setIndex(idxs);
      probeGroup.add(
        new THREE.Mesh(
          wg,
          new THREE.MeshBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.32,
            side: THREE.DoubleSide,
          })
        )
      );
    }
  }
}

// ============================================================================
// INTERACTIVE VIEWPORT DRAG-TO-MOVE (SHIFT+DRAG) & ALT+SCROLL TO SCALE
// ============================================================================
const raycaster = new THREE.Raycaster();
const coinTopPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
let shiftDragState = null;

function screenEventToCoinXY(ev) {
  const rect = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(
    ((ev.clientX - rect.left) / rect.width) * 2 - 1,
    -((ev.clientY - rect.top) / rect.height) * 2 + 1
  );
  raycaster.setFromCamera(ndc, camera);
  const hit = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(coinTopPlane, hit)) {
    return { x: hit.x, y: hit.y };
  }
  return null;
}

function setCameraView(mode) {
  if (typeof controls === "undefined" || typeof camera === "undefined") return;
  controls.target.set(0, 0, -0.5);
  if (mode === "top") camera.position.set(0, -0.01, 68);
  else if (mode === "side") camera.position.set(0, -68, 2);
  else camera.position.set(0, -50, 48);
  controls.update();
}

function updateAreaSelectBannerText(mode) {
  const txt = document.getElementById("areaSelectBannerText");
  if (!txt) return;
  txt.textContent =
    mode === "cartesian"
      ? "Drag on the coin to select Cartesian X/Y region"
      : "Drag on the coin to select Polar R/θ region";
}

function startAreaMaskDragSelect(opId) {
  const ops = getSideOps() || [];
  const op = ops.find((o) => o.id === opId);
  if (!op) return;
  op.area_mask_enabled = true;
  const mode = op.area_mask_mode === "cartesian" ? "cartesian" : "polar";
  state.areaDragSelect = {
    opId,
    mode,
    dragging: false,
    startPt: null,
    lastPt: null,
    prevBounds: {
      area_mask_r_min: op.area_mask_r_min ?? null,
      area_mask_r_max: op.area_mask_r_max ?? null,
      area_mask_angle_min_deg: op.area_mask_angle_min_deg ?? null,
      area_mask_angle_max_deg: op.area_mask_angle_max_deg ?? null,
      area_mask_x_min: op.area_mask_x_min ?? null,
      area_mask_x_max: op.area_mask_x_max ?? null,
      area_mask_y_min: op.area_mask_y_min ?? null,
      area_mask_y_max: op.area_mask_y_max ?? null,
    },
  };
  state.activeAreaMaskOpId = opId;
  setCameraView("top");
  if (typeof controls !== "undefined") controls.enabled = false;
  if (typeof renderer !== "undefined" && renderer?.domElement) {
    renderer.domElement.style.cursor = "crosshair";
  }
  updateAreaSelectBannerText(mode);
  const banner = document.getElementById("areaSelectBanner");
  if (banner) banner.style.display = "flex";
  renderOperationsList();
  updateAreaMaskOverlay();
}

function stopAreaMaskDragSelect({ commit = false } = {}) {
  const drag = state.areaDragSelect;
  if (!drag) return;
  state.areaDragSelect = null;
  if (typeof controls !== "undefined") controls.enabled = true;
  if (typeof renderer !== "undefined" && renderer?.domElement) {
    renderer.domElement.style.cursor = "";
  }
  const banner = document.getElementById("areaSelectBanner");
  if (banner) banner.style.display = "none";

  const ops = getSideOps() || [];
  const idx = ops.findIndex((o) => o.id === drag.opId);
  const op = idx >= 0 ? ops[idx] : null;

  if (!commit && drag.dragging && op && drag.prevBounds) {
    Object.assign(op, drag.prevBounds);
  }

  if (commit && op) {
    syncActiveOpsToOppositeIfLinked();
    invalidateActiveAndSyncedOpsFrom(idx);
    renderOperationsList();
    updateAreaMaskOverlay();
    scheduleSyncProjectToServer(0);
    if (op.area_mask_mode === "cartesian") {
      showToast(
        `Area mask set: X [${op.area_mask_x_min}, ${op.area_mask_x_max}] · Y [${op.area_mask_y_min}, ${op.area_mask_y_max}] mm`
      );
    } else if (op.area_mask_angle_min_deg != null && op.area_mask_angle_max_deg != null) {
      showToast(
        `Area mask set: R [${op.area_mask_r_min}, ${op.area_mask_r_max}] mm · θ [${op.area_mask_angle_min_deg}°, ${op.area_mask_angle_max_deg}°]`
      );
    } else {
      showToast(`Area mask set: R [${op.area_mask_r_min}, ${op.area_mask_r_max}] mm (360°)`);
    }
  } else {
    renderOperationsList();
    updateAreaMaskOverlay();
  }
}

function clampCoinXY(pt) {
  const rOuterBlank = 0.5 * (state.project?.blank?.diameter || 40);
  return {
    x: Math.max(-rOuterBlank, Math.min(rOuterBlank, pt.x)),
    y: Math.max(-rOuterBlank, Math.min(rOuterBlank, pt.y)),
  };
}

function applyAreaDragBounds(op, startPt, curPt, mode) {
  const round05 = (v) => Math.round(v * 20) / 20;
  const rOuterBlank = 0.5 * (state.project?.blank?.diameter || 40);
  const { x: x0, y: y0 } = startPt;
  const { x: x1, y: y1 } = curPt;
  if (mode === "cartesian") {
    op.area_mask_x_min = round05(Math.min(x0, x1));
    op.area_mask_x_max = round05(Math.max(x0, x1));
    op.area_mask_y_min = round05(Math.min(y0, y1));
    op.area_mask_y_max = round05(Math.max(y0, y1));
  } else {
    const r0 = Math.hypot(x0, y0);
    const r1 = Math.hypot(x1, y1);
    const a0 = ((Math.atan2(y0, x0) * 180) / Math.PI + 360) % 360;
    const a1 = ((Math.atan2(y1, x1) * 180) / Math.PI + 360) % 360;
    op.area_mask_r_min = r0 < 0.8 && r1 > r0 ? 0 : round05(Math.min(r0, r1));
    op.area_mask_r_max = round05(Math.min(rOuterBlank, Math.max(r0, r1)));
    const dAng = ((a1 - a0 + 540) % 360) - 180;
    if (Math.abs(dAng) >= 8 && Math.min(r0, r1) >= 0.8) {
      let aMin = Math.round(dAng >= 0 ? a0 : a1) % 360;
      let aMax = Math.round(dAng >= 0 ? a1 : a0) % 360;
      if (aMax === aMin) aMax = (aMin + 1) % 360;
      op.area_mask_angle_min_deg = aMin;
      op.area_mask_angle_max_deg = aMax;
      state.expandedAreaMaskOps.add(op.id);
    } else {
      op.area_mask_angle_min_deg = null;
      op.area_mask_angle_max_deg = null;
    }
  }
}

renderer.domElement.addEventListener("pointerdown", (ev) => {
  if (state.areaDragSelect && ev.button === 0 && state.project) {
    const rawPt = screenEventToCoinXY(ev);
    if (rawPt) {
      const pt = clampCoinXY(rawPt);
      state.areaDragSelect.dragging = true;
      state.areaDragSelect.startPt = pt;
      state.areaDragSelect.lastPt = pt;
      if (typeof renderer.domElement.setPointerCapture === "function") {
        try {
          renderer.domElement.setPointerCapture(ev.pointerId);
        } catch {}
      }
      ev.preventDefault();
      return;
    }
  }
  if (ev.shiftKey && ev.button === 0 && state.project) {
    const pt = screenEventToCoinXY(ev);
    if (pt) {
      const s = getSideSetup();
      controls.enabled = false;
      shiftDragState = {
        startHitX: pt.x,
        startHitY: pt.y,
        origOffsetX: s.offset_x || 0,
        origOffsetY: s.offset_y || 0,
      };
      ev.preventDefault();
    }
  }
});

renderer.domElement.addEventListener("pointermove", (ev) => {
  const drag = state.areaDragSelect;
  if (!drag || !drag.dragging || !drag.startPt || !state.project) return;
  const rawPt = screenEventToCoinXY(ev);
  if (!rawPt) return;
  const pt = clampCoinXY(rawPt);
  drag.lastPt = pt;
  const op = (getSideOps() || []).find((o) => o.id === drag.opId);
  if (!op) return;
  applyAreaDragBounds(op, drag.startPt, pt, drag.mode);
  updateAreaMaskOverlay();
});

renderer.domElement.addEventListener("pointerup", (ev) => {
  const drag = state.areaDragSelect;
  if (!drag || !drag.dragging || !drag.startPt || !state.project) return;
  if (typeof renderer.domElement.releasePointerCapture === "function") {
    try {
      renderer.domElement.releasePointerCapture(ev.pointerId);
    } catch {}
  }
  const rawPt = screenEventToCoinXY(ev);
  const pt = rawPt ? clampCoinXY(rawPt) : drag.lastPt || drag.startPt;
  const dist = Math.hypot(pt.x - drag.startPt.x, pt.y - drag.startPt.y);
  const op = (getSideOps() || []).find((o) => o.id === drag.opId);
  if (dist > 0.2 && op) {
    applyAreaDragBounds(op, drag.startPt, pt, drag.mode);
    stopAreaMaskDragSelect({ commit: true });
  } else {
    if (op && drag.prevBounds) Object.assign(op, drag.prevBounds);
    drag.dragging = false;
    drag.startPt = null;
    drag.lastPt = null;
    updateAreaMaskOverlay();
  }
});

window.addEventListener("pointermove", (ev) => {
  if (!shiftDragState || !state.project) return;
  const pt = screenEventToCoinXY(ev);
  if (!pt) return;
  const s = getSideSetup();
  s.offset_x = Number((shiftDragState.origOffsetX + (pt.x - shiftDragState.startHitX)).toFixed(2));
  s.offset_y = Number((shiftDragState.origOffsetY + (pt.y - shiftDragState.startHitY)).toFixed(2));
  document.getElementById("offsetXNum").value = s.offset_x;
  document.getElementById("offsetXRange").value = s.offset_x;
  document.getElementById("offsetYNum").value = s.offset_y;
  document.getElementById("offsetYRange").value = s.offset_y;
  scheduleLiveReliefRefresh();
});

window.addEventListener("pointerup", () => {
  if (shiftDragState) {
    shiftDragState = null;
    controls.enabled = true;
  }
});

renderer.domElement.addEventListener(
  "wheel",
  (ev) => {
    if (ev.altKey && state.project) {
      ev.preventDefault();
      ev.stopPropagation();
      const s = getSideSetup();
      const factor = ev.deltaY < 0 ? 1.05 : 0.95;
      s.scale_pct = Math.max(5, Math.min(400, Math.round((s.scale_pct || 100) * factor)));
      document.getElementById("scalePctNum").value = s.scale_pct;
      document.getElementById("scalePctRange").value = s.scale_pct;
      scheduleLiveReliefRefresh();
    }
  },
  { passive: false }
);

// ============================================================================
// UI BINDING & STATE SYNCHRONIZATION
// ============================================================================
function getSideSetup() {
  return state.activeSide === "obverse" ? state.project.obverse : state.project.reverse;
}

function resolveOpRadialDirection(op) {
  if (!op) return "inside_out";
  if (op.radial_direction === "outside_in") return "outside_in";
  if (op.radial_direction === "inside_out") return "inside_out";
  if (op.spiral_outside_in) return "outside_in";
  return state.project?.blank?.default_radial_direction === "outside_in" ? "outside_in" : "inside_out";
}

function normalizeOpAreaMaskFields(op) {
  if (!op) return op;
  op.area_mask_enabled = Boolean(op.area_mask_enabled);
  op.area_mask_mode = op.area_mask_mode === "cartesian" ? "cartesian" : "polar";
  op.area_mask_r_min = op.area_mask_r_min ?? null;
  op.area_mask_r_max = op.area_mask_r_max ?? null;
  op.area_mask_angle_min_deg = op.area_mask_angle_min_deg ?? null;
  op.area_mask_angle_max_deg = op.area_mask_angle_max_deg ?? null;
  op.area_mask_x_min = op.area_mask_x_min ?? null;
  op.area_mask_x_max = op.area_mask_x_max ?? null;
  op.area_mask_y_min = op.area_mask_y_min ?? null;
  op.area_mask_y_max = op.area_mask_y_max ?? null;
  return op;
}

function getOpsForSide(sideName) {
  if (!state.project) return [];
  return sideName === "obverse"
    ? state.project.operations_obverse
    : state.project.operations_reverse;
}

function getSideOps() {
  return getOpsForSide(state.activeSide);
}

function isCommonSynced() {
  if (!state.project) return true;
  return state.project.sync_common_relief !== false;
}

function isOpsSynced() {
  return !state.project || state.project.sync_operations !== false;
}

function stripOpSidePrefix(opId) {
  return String(opId || "").replace(/^(?:obv_|rev_)+/, "");
}

function normalizeOpEnabledFlag(op) {
  if (!op || typeof op !== "object") return;
  if (typeof op.enabled === "string") {
    op.enabled = op.enabled.trim().toLowerCase() !== "false";
  } else {
    op.enabled = op.enabled !== false;
  }
}

function cloneOpsForSide(sourceOps, targetSide) {
  const prefix = targetSide === "obverse" ? "obv" : "rev";
  // Exclude per-side `rim_engrave` and `rim_only` anisotropic operations from cross-side syncing
  // so Obverse & Reverse independently manage their own rim passes based on each side's overlays.
  const filteredSource = (sourceOps || []).filter(
    (o) =>
      o &&
      o.strategy !== "rim_engrave" &&
      !(o.strategy === "anisotropic_engrave" && o.aniso_region_mask === "rim_only")
  );
  const clonedSource = JSON.parse(JSON.stringify(filteredSource));
  const usedIds = new Set();

  const cloned = clonedSource.map((clonedOp, idx) => {
    const srcId = (filteredSource[idx]?.id) || clonedOp.id;
    const base = stripOpSidePrefix(srcId) || `op${idx + 1}`;
    let nextId = `${prefix}_${base}`;
    let dupIdx = 2;
    while (usedIds.has(nextId)) {
      nextId = `${prefix}_${base}_${dupIdx++}`;
    }
    usedIds.add(nextId);
    clonedOp.id = nextId;
    normalizeOpEnabledFlag(clonedOp);

    if (
      !isCommonSynced() &&
      clonedOp.strategy === "face_top" &&
      clonedOp.enabled &&
      state.project?.[targetSide]
    ) {
      clonedOp.enabled = (state.project[targetSide].face_depth || 0) > 1e-4;
    }
    clonedOp.finish_unreachable_regions = clonedOp.finish_unreachable_regions ?? true;
    clonedOp.chamfer_rim_to_edge = clonedOp.chamfer_rim_to_edge ?? false;
    clonedOp.face_rim_mode = clonedOp.face_rim_mode || "single_ring";
    clonedOp.face_rim_stepover = clonedOp.face_rim_stepover ?? null;
    clonedOp.face_final_stepover = clonedOp.face_final_stepover ?? null;
    clonedOp.face_final_stepdown = clonedOp.face_final_stepdown ?? null;
    clonedOp.face_final_feed_xy = clonedOp.face_final_feed_xy ?? null;
    normalizeOpAreaMaskFields(clonedOp);
    if (typeof normalizeParametricOpFields === "function") {
      normalizeParametricOpFields(clonedOp);
    }

    if (state.collapsedOps.has(srcId)) {
      state.collapsedOps.add(clonedOp.id);
    } else {
      state.collapsedOps.delete(clonedOp.id);
    }
    if (state.expandedAreaMaskOps?.has?.(srcId)) {
      state.expandedAreaMaskOps.add(clonedOp.id);
    } else {
      state.expandedAreaMaskOps?.delete?.(clonedOp.id);
    }

    return clonedOp;
  });

  // Preserve target side's own independent `rim_engrave` operations (re-inserted before `chamfer_rim` or at end)
  const existingTargetOps = state.project?.[`operations_${targetSide}`];
  if (Array.isArray(existingTargetOps)) {
    const targetRimOps = existingTargetOps.filter((o) => o && o.strategy === "rim_engrave");
    if (targetRimOps.length > 0) {
      const chIdx = cloned.findIndex((o) => o.strategy === "chamfer_rim");
      const insertAt = chIdx >= 0 ? chIdx : cloned.length;
      cloned.splice(insertAt, 0, ...JSON.parse(JSON.stringify(targetRimOps)));
    }
  }

  return cloned;
}

function updateOpsLinkUI() {
  const header = document.getElementById("opsHeader") || document.querySelector("#tab-ops .ops-header");
  const tabOps = document.getElementById("tab-ops");
  const btnToggle = document.getElementById("btnToggleOpsLink");
  const btnSwap = document.getElementById("btnSwapSyncedOps");
  const hintEl = document.getElementById("opsLinkHint");
  if (!btnToggle || !btnSwap || !state.project) return;

  const linked = isOpsSynced();
  if (header) header.classList.toggle("unlinked", !linked);
  if (tabOps) tabOps.classList.toggle("unlinked", !linked);

  btnToggle.classList.toggle("linked", linked);
  btnToggle.classList.toggle("unlinked", !linked);
  btnToggle.textContent = linked ? "🔗 Linked across sides" : "🔓 Unlinked (per-side)";
  btnToggle.title = linked
    ? "Operations are synced across Obverse and Reverse. Click to unlink and customize passes per side independently."
    : "Operations are currently independent per side. Click to relink across Obverse and Reverse.";

  if (hintEl) {
    const sideLabel = state.activeSide === "obverse" ? "Obverse" : "Reverse";
    hintEl.textContent = linked
      ? "Synced across Obverse & Reverse"
      : `Per-side passes (${sideLabel} independent)`;
  }

  if (linked && state.savedOpsBeforeLink) {
    const sideLabel = state.savedOpsBeforeLink.fromSide === "obverse" ? "Obverse" : "Reverse";
    btnSwap.style.display = "inline-flex";
    btnSwap.title = `Apply saved ${sideLabel} operations instead`;
  } else {
    btnSwap.style.display = "none";
  }
}

function clearSideCamData(sideName) {
  state.camData[sideName] = null;
  state.staleOpIds[sideName]?.clear();
  if (state.pathOpt?.[sideName]) {
    state.pathOpt[sideName].pending.clear();
    state.pathOpt[sideName].optimized = {};
  }
  if (typeof stopPathOptPolling === "function" && pathOptPollSide === sideName) {
    stopPathOptPolling();
  }
}

function clearAllCamData() {
  clearSideCamData("obverse");
  clearSideCamData("reverse");
}

function invalidateOpsFromIndex(sideName, fromOpIdx) {
  const camSide = state.camData[sideName];
  const staleSet = state.staleOpIds[sideName];
  if (!camSide) {
    if (staleSet) staleSet.clear();
    return;
  }

  const sideOps = getOpsForSide(sideName);
  const clampedIdx = Math.max(0, Math.min(sideOps.length, fromOpIdx));
  const validUpstreamIds = new Set(
    sideOps
      .slice(0, clampedIdx)
      .filter((o) => o.enabled)
      .map((o) => o.id)
  );

  camSide.operations = (camSide.operations || []).filter(
    (entry) => validUpstreamIds.has(entry.op_id) && !(staleSet && staleSet.has(entry.op_id))
  );
  const retainedSet = new Set(camSide.operations.map((entry) => entry.op_id));
  if (state.pathOpt?.[sideName]) {
    for (const opId of Array.from(state.pathOpt[sideName].pending)) {
      if (!retainedSet.has(opId)) state.pathOpt[sideName].pending.delete(opId);
    }
    for (const opId of Object.keys(state.pathOpt[sideName].optimized)) {
      if (!retainedSet.has(opId)) delete state.pathOpt[sideName].optimized[opId];
    }
  }

  if (staleSet) {
    staleSet.clear();
    sideOps.forEach((o) => {
      if (o.enabled && !retainedSet.has(o.id)) {
        staleSet.add(o.id);
      }
    });
  }

  camSide.total_estimated_time_sec = Number(
    camSide.operations
      .reduce((acc, o) => acc + (Number(o.stats?.estimated_time_sec) || 0), 0)
      .toFixed(2)
  );
  camSide.total_cut_distance_mm = Number(
    camSide.operations
      .reduce((acc, o) => acc + (Number(o.stats?.cut_distance_mm) || 0), 0)
      .toFixed(2)
  );

  if (sideName === state.activeSide) {
    if (
      state.activeStage !== "target" &&
      state.activeStage !== "blank" &&
      !retainedSet.has(state.activeStage)
    ) {
      const lastRetained = camSide.operations[camSide.operations.length - 1];
      state.activeStage = lastRetained ? lastRetained.op_id : "target";
    }
    renderStagePills();
    rebuildCoinMesh();
    rebuildToolpathLines();
    updateHudSummary();
  }
}

function invalidateActiveAndSyncedOpsFrom(fromOpIdx) {
  invalidateOpsFromIndex(state.activeSide, fromOpIdx);
  if (isOpsSynced() && state.project) {
    const oppSide = state.activeSide === "obverse" ? "reverse" : "obverse";
    invalidateOpsFromIndex(oppSide, fromOpIdx);
  }
}

function invalidateOpsUsingTool(toolId) {
  if (!state.project || !toolId) return;
  ["obverse", "reverse"].forEach((sideName) => {
    const sideOps = getOpsForSide(sideName);
    const firstIdx = sideOps.findIndex((o) => o.enabled && o.tool_id === toolId);
    if (firstIdx >= 0) {
      invalidateOpsFromIndex(sideName, firstIdx);
    }
  });
}

function syncActiveOpsToOppositeIfLinked() {
  state.savedOpsBeforeLink = null;
  if (isOpsSynced() && state.project) {
    const oppSide = state.activeSide === "obverse" ? "reverse" : "obverse";
    state.project[`operations_${oppSide}`] = cloneOpsForSide(getSideOps(), oppSide);
  }
  updateOpsLinkUI();
}

function findPreferredChamferTool() {
  const tools = state.project?.tools || [];
  return (
    tools.find((t) => t.id === "t18_chamfer_010_90deg") ||
    tools.find((t) => getToolCategory(t) === "chamfer") ||
    tools.find((t) => t.tool_type === "v_engrave") ||
    tools[0] ||
    null
  );
}

function findChamferOpForSide(sideName) {
  const ops = getOpsForSide(sideName);
  return ops ? ops.find((o) => o.strategy === "chamfer_rim") || null : null;
}

function findPreferredRimEngraveTool() {
  const tools = state.project?.tools || [];
  return (
    tools.find((t) => t.id === "t14_vbit_010_60deg") ||
    tools.find((t) => t.tool_type === "v_engrave") ||
    tools[0] ||
    null
  );
}

function getEnabledOverlayLayersForSide(sideName) {
  const setup = state.project?.[sideName];
  if (!setup) return [];
  if (Array.isArray(setup.func_overlays) && setup.func_overlays.length > 0) {
    return setup.func_overlays.filter((l) => l && l.enabled !== false);
  }
  if (setup.func_overlay_enabled) {
    const effMask =
      setup.func_overlay_mask_mode === "all" && setup.func_overlay_field_only
        ? "field_only"
        : setup.func_overlay_mask_mode || "all";
    return [
      {
        enabled: true,
        blend: setup.func_overlay_blend || "add",
        mask_mode: effMask,
      },
    ];
  }
  return [];
}

function sideHasEnabledAnisotropicOverlay(sideName, maskMode = null) {
  const setup = state.project?.[sideName];
  if (!setup) return false;
  const hasRim = Boolean(setup.add_coin_rim && (Number(setup.rim_width) || 0) > 1e-4);
  const layers = getEnabledOverlayLayersForSide(sideName).filter((l) => l.blend === "anisotropic");
  if (!layers.length) return false;
  if (maskMode === "rim_only") {
    return hasRim && layers.some((l) => l.mask_mode === "rim_only");
  }
  if (maskMode === "non_rim") {
    return layers.some((l) => l.mask_mode !== "rim_only");
  }
  if (maskMode) {
    return layers.some((l) => l.mask_mode === maskMode);
  }
  return layers.some((l) => (l.mask_mode === "rim_only" ? hasRim : true));
}

function sideHasEnabledRimOnlyOverlay(sideName) {
  const setup = state.project?.[sideName];
  if (!setup) return false;
  if (!setup.add_coin_rim || (Number(setup.rim_width) || 0) <= 1e-4) return false;
  // Only Z-blend rim_only overlays (add/subtract/max/multiply) need Rim Engrave;
  // blend === "anisotropic" uses Anisotropic Engrave instead.
  return getEnabledOverlayLayersForSide(sideName).some(
    (l) => l.mask_mode === "rim_only" && l.blend !== "anisotropic"
  );
}

function syncRimEngraveOpForSide(sideName) {
  if (!state.project) return false;
  const opsKey = `operations_${sideName}`;
  const ops = state.project[opsKey];
  if (!Array.isArray(ops)) return false;

  const prefix = sideName === "obverse" ? "obv" : "rev";
  const autoId = `${prefix}_op_rim_engrave`;
  const hasRimOverlay = sideHasEnabledRimOnlyOverlay(sideName);

  if (hasRimOverlay) {
    const existing = ops.find((o) => o && o.strategy === "rim_engrave");
    if (existing) {
      if (existing.id === autoId && !existing.enabled) {
        existing.enabled = true;
        return true;
      }
      return false;
    }
    const rimTool = findPreferredRimEngraveTool();
    const newOp = {
      id: autoId,
      name: "Rim Engrave",
      enabled: true,
      tool_id: rimTool ? rimTool.id : "t14_vbit_010_60deg",
      strategy: "rim_engrave",
      stepover: 0.05,
      max_stepdown: 0.025,
      stock_to_leave_xy: 0.0,
      stock_to_leave_z: 0.0,
      rest_machining: true,
      smart_multi_depth: true,
      skip_finished_areas: true,
      rest_threshold: 0.01,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      cut_direction: "default",
      radial_direction: "default",
      rpm: 9000,
      feed_xy: 300.0,
      feed_z: 50.0,
      chamfer_inner: true,
      chamfer_outer: false,
      chamfer_width: 0.15,
      chamfer_tip_offset: 0.08,
      finish_unreachable_regions: true,
      chamfer_rim_to_edge: false,
      face_rim_mode: "single_ring",
      face_rim_stepover: null,
      face_final_stepover: null,
      face_final_stepdown: null,
      face_final_feed_xy: null,
    };
    normalizeOpAreaMaskFields(newOp);
    const chIdx = ops.findIndex((o) => o && o.strategy === "chamfer_rim");
    if (chIdx >= 0) {
      ops.splice(chIdx, 0, newOp);
    } else {
      ops.push(newOp);
    }
    return true;
  } else {
    const autoOp = ops.find((o) => o && o.id === autoId && o.strategy === "rim_engrave");
    if (autoOp && autoOp.enabled) {
      autoOp.enabled = false;
      return true;
    }
    return false;
  }
}

function syncAnisoOverlayOpsForSide(sideName) {
  if (!state.project) return false;
  const opsKey = `operations_${sideName}`;
  const ops = state.project[opsKey];
  if (!Array.isArray(ops)) return false;

  const prefix = sideName === "obverse" ? "obv" : "rev";
  const autoRimId = `${prefix}_op_aniso_rim`;
  const autoOverlayId = `${prefix}_op_aniso_overlay`;
  let changed = false;

  const pickDragToolId = () => {
    ensureDiamondDragTools(state.project);
    const tools = Array.isArray(state.project.tools) ? state.project.tools : [];
    const rigid = tools.find((t) => t && t.id === "diamond_drag_rigid");
    if (rigid) return rigid.id;
    const anyDrag = tools.find((t) => t && t.tool_type === "diamond_drag");
    return anyDrag ? anyDrag.id : "diamond_drag_rigid";
  };

  const makeAnisoOp = (id, name, regionMask, clearanceMm) => {
    const newOp = {
      id,
      name,
      enabled: true,
      tool_id: pickDragToolId(),
      strategy: "anisotropic_engrave",
      stepover: 0.08,
      max_stepdown: 0.05,
      stock_to_leave_xy: 0.0,
      stock_to_leave_z: 0.0,
      rest_machining: false,
      smart_multi_depth: false,
      skip_finished_areas: false,
      rest_threshold: 0.01,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      cut_direction: "default",
      radial_direction: "default",
      rpm: 0,
      feed_xy: 350.0,
      feed_z: 120.0,
      chamfer_inner: true,
      chamfer_outer: false,
      chamfer_width: 0.15,
      chamfer_tip_offset: 0.08,
      finish_unreachable_regions: false,
      chamfer_rim_to_edge: false,
      face_rim_mode: "single_ring",
      face_rim_stepover: null,
      face_final_stepover: null,
      face_final_stepdown: null,
      face_final_feed_xy: null,
      aniso_algorithm: "stripe_phasor",
      aniso_engrave_depth_mm: 0.03,
      aniso_depth_mod_mm: 0.0,
      aniso_region_mask: regionMask,
      aniso_field_threshold: 0.08,
      aniso_skip_dark_bg: false,
      aniso_dark_threshold: 0.12,
      aniso_clearance_mm: clearanceMm,
      aniso_source: "side_input",
      aniso_preset: "sunburst",
      aniso_preset_freq: 6.0,
      aniso_image_filename: null,
      aniso_mapping_mode: null,
      aniso_light_azimuth_deg: null,
      aniso_stitch_tol_mm: 0.15,
      aniso_drape_on_relief: regionMask !== "rim_only",
    };
    normalizeOpAreaMaskFields(newOp);
    normalizeOpAnisoFields(newOp);
    return newOp;
  };

  // 1. Rim-only anisotropic overlay -> auto-manage `${prefix}_op_aniso_rim`
  const hasRimAniso = sideHasEnabledAnisotropicOverlay(sideName, "rim_only");
  if (hasRimAniso) {
    const existing = ops.find(
      (o) => o && o.strategy === "anisotropic_engrave" && o.aniso_region_mask === "rim_only"
    );
    if (existing) {
      if (existing.id === autoRimId && !existing.enabled) {
        existing.enabled = true;
        changed = true;
      }
    } else {
      const newOp = makeAnisoOp(autoRimId, "Anisotropic Engrave (Rim)", "rim_only", 0.10);
      const chIdx = ops.findIndex((o) => o && o.strategy === "chamfer_rim");
      if (chIdx >= 0) ops.splice(chIdx, 0, newOp);
      else ops.push(newOp);
      changed = true;
    }
  } else {
    const autoRimOp = ops.find((o) => o && o.id === autoRimId && o.strategy === "anisotropic_engrave");
    if (autoRimOp && autoRimOp.enabled) {
      autoRimOp.enabled = false;
      changed = true;
    }
  }

  // 2. Non-rim anisotropic overlays (`field_only` / `model_only` / `all`) -> auto-manage `${prefix}_op_aniso_overlay`
  const nonRimLayers = getEnabledOverlayLayersForSide(sideName).filter(
    (l) => l.blend === "anisotropic" && l.mask_mode !== "rim_only"
  );
  if (nonRimLayers.length > 0) {
    const distinctMasks = [...new Set(nonRimLayers.map((l) => l.mask_mode || "all"))];
    const targetMask = distinctMasks.length === 1 ? distinctMasks[0] : "all";
    const existing = ops.find(
      (o) => o && o.strategy === "anisotropic_engrave" && o.aniso_region_mask !== "rim_only"
    );
    if (existing) {
      if (existing.id === autoOverlayId) {
        if (!existing.enabled) {
          existing.enabled = true;
          changed = true;
        }
        if (existing.aniso_region_mask !== targetMask) {
          existing.aniso_region_mask = targetMask;
          changed = true;
        }
      }
    } else {
      const newOp = makeAnisoOp(
        autoOverlayId,
        "Anisotropic Engrave (Overlay)",
        targetMask,
        0.25
      );
      const chIdx = ops.findIndex((o) => o && o.strategy === "chamfer_rim");
      if (chIdx >= 0) ops.splice(chIdx, 0, newOp);
      else ops.push(newOp);
      changed = true;
    }
  } else {
    const autoOvOp = ops.find(
      (o) => o && o.id === autoOverlayId && o.strategy === "anisotropic_engrave"
    );
    if (autoOvOp && autoOvOp.enabled) {
      autoOvOp.enabled = false;
      changed = true;
    }
  }

  return changed;
}

function ensureChamferOpForSide(sideName) {
  const ops = getOpsForSide(sideName);
  let chOp = ops.find((o) => o.strategy === "chamfer_rim");
  if (!chOp) {
    const chTool = findPreferredChamferTool();
    const cutPreset = getToolCutPreset(chTool, state.project?.blank?.material_preset);
    const allOps = [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ];
    const prefix = sideName === "obverse" ? "obv" : "rev";
    const baseId = `${prefix}_op_chamfer_rim`;
    chOp = {
      id: allOps.some((o) => o.id === baseId) ? generateUniqueId(`${prefix}_op_chamfer`, allOps) : baseId,
      name: "Rim Chamfer",
      enabled: false,
      tool_id: chTool ? chTool.id : "t18_chamfer_010_90deg",
      strategy: "chamfer_rim",
      cut_direction: "default",
      radial_direction: "default",
      stepover: parseNum(cutPreset.stepover, 0.08),
      max_stepdown: parseNum(cutPreset.stepdown, 0.10),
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
      area_mask_mode: "polar",
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      area_mask_x_min: null,
      area_mask_x_max: null,
      area_mask_y_min: null,
      area_mask_y_max: null,
      rest_threshold: 0.02,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      chamfer_inner: true,
      chamfer_outer: false,
      chamfer_width: 0.15,
      chamfer_tip_offset: 0.08,
      rpm: cutPreset.rpm,
      feed_xy: cutPreset.feed_xy,
      feed_z: cutPreset.feed_z,
    };
    ops.push(chOp);
  }
  return chOp;
}

function syncLinkedChamferFromOp(sourceOp) {
  if (!state.project || !sourceOp || sourceOp.strategy !== "chamfer_rim") return;
  if (!isCommonSynced() && !isOpsSynced()) return;
  const activePrimary = findChamferOpForSide(state.activeSide);
  if (activePrimary && activePrimary.id !== sourceOp.id) return;

  const oppSide = state.activeSide === "obverse" ? "reverse" : "obverse";
  const oppOp = ensureChamferOpForSide(oppSide);
  oppOp.enabled = Boolean(sourceOp.enabled);
  oppOp.chamfer_inner = sourceOp.chamfer_inner !== false;
  oppOp.chamfer_outer = Boolean(sourceOp.chamfer_outer);
  oppOp.chamfer_width = parseNum(sourceOp.chamfer_width, 0.15);
  oppOp.chamfer_tip_offset = parseNum(sourceOp.chamfer_tip_offset, 0.08);
  const oppIdx = getOpsForSide(oppSide).indexOf(oppOp);
  if (oppIdx >= 0) {
    invalidateOpsFromIndex(oppSide, oppIdx);
  }
}

async function zeroClampMarginAction() {
  document.getElementById("blankMargin").value = "0";
  clearAllCamData();
  state.activeStage = "target";
  readFormIntoProject({ commitFocused: true });
  syncFormFromProject();
  scheduleSyncProjectToServer(0);
  await refreshReliefPreview();
  rebuildToolpathLines();
}

function syncCommonChamferInputsFromOps({ force = false } = {}) {
  if (!state.project) return;
  const innerEl = document.getElementById("commonChamferInner");
  const outerEl = document.getElementById("commonChamferOuter");
  const widthEl = document.getElementById("commonChamferWidth");
  const warnEl = document.getElementById("commonChamferMarginWarn");
  if (!innerEl || !outerEl || !widthEl) return;

  const chOp = findChamferOpForSide(state.activeSide);
  const inner = Boolean(chOp && chOp.enabled && chOp.chamfer_inner !== false);
  const outer = Boolean(chOp && chOp.enabled && chOp.chamfer_outer);
  const width = chOp ? parseNum(chOp.chamfer_width, 0.15) : 0.15;

  setInputValueUnlessFocused(innerEl, inner, { force });
  setInputValueUnlessFocused(outerEl, outer, { force });
  setInputValueUnlessFocused(widthEl, width, { force });

  if (warnEl) {
    const margin = parseNum(state.project.blank?.rim_margin, 0);
    if (outer && margin > 1e-4) {
      warnEl.style.display = "flex";
      warnEl.innerHTML = `
        <span>⚠ Outer chamfer overhangs <strong>Ø${state.project.blank.diameter.toFixed(1)} mm</strong> perimeter (Margin <code>${margin.toFixed(2)} mm</code>) — clamps must clear edge.</span>
        <button type="button" class="btn btn-ghost btn-xs js-zero-margin-common">Set Margin = 0</button>
      `;
      const zBtn = warnEl.querySelector(".js-zero-margin-common");
      if (zBtn) zBtn.addEventListener("click", zeroClampMarginAction);
    } else {
      warnEl.style.display = "none";
      warnEl.innerHTML = "";
    }
  }
}

function extractCommonValues(sideSetup, explicitSideName = null) {
  const sideName =
    explicitSideName || (sideSetup === state.project?.reverse ? "reverse" : "obverse");
  const chOp = findChamferOpForSide(sideName);
  return {
    face_depth: sideSetup.face_depth ?? 0.0,
    top_offset: sideSetup.top_offset ?? 0.1,
    rim_width: sideSetup.rim_width ?? 1.6,
    add_coin_rim: Boolean(sideSetup.add_coin_rim),
    chamfer: chOp
      ? {
          present: true,
          enabled: Boolean(chOp.enabled),
          chamfer_inner: chOp.chamfer_inner !== false,
          chamfer_outer: Boolean(chOp.chamfer_outer),
          chamfer_width: parseNum(chOp.chamfer_width, 0.15),
          chamfer_tip_offset: parseNum(chOp.chamfer_tip_offset, 0.08),
        }
      : { present: false },
  };
}

function syncFacingPassForSide(sideName, faceDepthVal) {
  const ops = sideName === "obverse" ? state.project.operations_obverse : state.project.operations_reverse;
  let faceOp = ops.find((o) => o.strategy === "face_top");
  if (faceDepthVal > 1e-4) {
    if (!faceOp) {
      const prefix = sideName === "obverse" ? "obv" : "rev";
      const flatTool = state.project.tools.find((t) => t.tool_type === "flat") || state.project.tools[0];
      const cutPreset = getToolCutPreset(flatTool, state.project?.blank?.material_preset);
      faceOp = {
        id: `${prefix}_op0_face`,
        name: "Face Blank Top",
        enabled: true,
        tool_id: flatTool ? flatTool.id : "t1_flat_3175",
        strategy: "face_top",
        cut_direction: "default",
        radial_direction: "default",
        stepover: flatTool ? Math.max(0.5, +(parseNum(flatTool.diameter, 3.175) * 0.48).toFixed(2)) : 1.5,
        max_stepdown: parseNum(cutPreset.stepdown, 0.2),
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
        area_mask_mode: "polar",
        area_mask_r_min: null,
        area_mask_r_max: null,
        area_mask_angle_min_deg: null,
        area_mask_angle_max_deg: null,
        area_mask_x_min: null,
        area_mask_x_max: null,
        area_mask_y_min: null,
        area_mask_y_max: null,
        rest_threshold: 0.01,
        raster_angle_deg: 0.0,
        spiral_outside_in: false,
        rpm: cutPreset.rpm,
        feed_xy: cutPreset.feed_xy,
        feed_z: cutPreset.feed_z,
      };
      ops.unshift(faceOp);
    } else {
      faceOp.enabled = true;
      faceOp.face_rim_mode = faceOp.face_rim_mode || "single_ring";
      faceOp.face_rim_stepover = faceOp.face_rim_stepover ?? null;
      faceOp.face_final_stepover = faceOp.face_final_stepover ?? null;
      faceOp.face_final_stepdown = faceOp.face_final_stepdown ?? null;
      faceOp.face_final_feed_xy = faceOp.face_final_feed_xy ?? null;
    }
  } else if (faceOp) {
    faceOp.enabled = false;
  }
}

function syncFacingPassWithDepth(faceDepthVal) {
  if (isCommonSynced()) {
    syncFacingPassForSide("obverse", faceDepthVal);
    syncFacingPassForSide("reverse", faceDepthVal);
    if (isOpsSynced()) {
      syncActiveOpsToOppositeIfLinked();
    }
  } else {
    syncFacingPassForSide(state.activeSide, faceDepthVal);
    if (isOpsSynced()) {
      syncActiveOpsToOppositeIfLinked();
    }
  }
}

function applyCommonValuesToSide(sideName, vals, forceSyncFaceOp = false) {
  const setup = sideName === "obverse" ? state.project.obverse : state.project.reverse;
  setup.face_depth = vals.face_depth;
  setup.top_offset = vals.top_offset;
  setup.rim_width = vals.rim_width;
  setup.add_coin_rim = Boolean(vals.add_coin_rim);
  if (forceSyncFaceOp) {
    syncFacingPassForSide(sideName, setup.face_depth);
  }
  if (vals.chamfer && vals.chamfer.present) {
    const chOp = ensureChamferOpForSide(sideName);
    chOp.enabled = Boolean(vals.chamfer.enabled);
    chOp.chamfer_inner = vals.chamfer.chamfer_inner !== false;
    chOp.chamfer_outer = Boolean(vals.chamfer.chamfer_outer);
    chOp.chamfer_width = parseNum(vals.chamfer.chamfer_width, 0.15);
    chOp.chamfer_tip_offset = parseNum(vals.chamfer.chamfer_tip_offset, 0.08);
  }
}

function updateCommonLinkUI() {
  const card = document.getElementById("commonRimCard");
  const btnToggle = document.getElementById("btnToggleCommonLink");
  const btnSwap = document.getElementById("btnSwapCommonRelief");
  if (!card || !btnToggle || !btnSwap || !state.project) return;

  const linked = isCommonSynced();
  card.classList.toggle("unlinked", !linked);
  btnToggle.classList.toggle("linked", linked);
  btnToggle.classList.toggle("unlinked", !linked);
  btnToggle.textContent = linked ? "🔗 Linked across sides" : "🔓 Unlinked (per-side)";

  if (linked && state.savedCommonBeforeLink) {
    const sideLabel = state.savedCommonBeforeLink.fromSide === "obverse" ? "Obverse" : "Reverse";
    btnSwap.style.display = "inline-flex";
    btnSwap.title = `Apply saved ${sideLabel} settings instead`;
  } else {
    btnSwap.style.display = "none";
  }
}

function updateAssetStatusUI() {
  if (!state.project) return;
  const s = getSideSetup();
  const st = state.assetStatus?.[state.activeSide];
  const badge = document.getElementById("currentSourceBadge");
  const banner = document.getElementById("missingModelBanner");
  const bannerTitle = document.getElementById("missingModelTitle");
  const replaceBtn = document.getElementById("btnReplaceKeepSettings");

  const isCustom = s.source_type === "mesh" || s.source_type === "heightmap";
  const isMissing = Boolean(isCustom && st && st.loaded === false);
  const fname = s.source_filename || st?.source_filename || "Unloaded file";
  const sharedTag = s.shared_two_sided || st?.shared_two_sided ? " · 2-Sided" : "";

  if (badge) {
    badge.classList.toggle("source-missing", isMissing);
    if (s.source_type === "procedural") {
      badge.textContent = `Built-in Test Medallion (${state.activeSide})`;
    } else if (s.source_type === "function") {
      badge.textContent =
        typeof functionSourceSummary === "function"
          ? functionSourceSummary(s)
          : `FUNCTION (${String(s.func_mode || "simple").toUpperCase()})`;
    } else if (isMissing) {
      badge.textContent = `⚠ ${s.source_type.toUpperCase()} (Missing): ${fname}${sharedTag}`;
    } else {
      badge.textContent = `${s.source_type.toUpperCase()}: ${fname}${sharedTag}`;
    }
  }

  if (banner && bannerTitle) {
    if (isMissing) {
      bannerTitle.textContent = `Missing model file: ${fname}`;
      banner.style.display = "flex";
    } else {
      banner.style.display = "none";
    }
  }

  if (replaceBtn) {
    replaceBtn.style.display = isCustom && !isMissing ? "inline-flex" : "none";
  }
}

function computeMinThicknessInfo() {
  const p = state.project;
  const b = p.blank;
  const obv = p.obverse;
  const rev = p.reverse;
  const sideDepth = (s) => {
    if (!s || s.enabled === false) return 0;
    if (s.surface_mode === "anisotropic") {
      const proudRecess =
        s.add_coin_rim && (s.rim_width || 0) > 1e-4 ? s.top_offset || 0 : 0;
      return (s.face_depth || 0) + proudRecess;
    }
    return (s.face_depth || 0) + (s.top_offset || 0) + (s.relief_depth || 0);
  };
  const depthObv = sideDepth(obv);
  const depthRev = b.two_sided ? sideDepth(rev) : 0;
  const minThickness = b.thickness - depthObv - depthRev;
  const warnThreshold = p.min_thickness_warn ?? 0.20;

  let level = "ok";
  let summaryText = `Min Thickness: ${minThickness.toFixed(2)} mm`;
  let hudHtml = `<span>Min Thickness: <strong>${minThickness.toFixed(2)} mm</strong></span>`;

  if (minThickness <= 0) {
    level = "danger";
    summaryText = `🛑 Min Thickness: ${minThickness.toFixed(2)} mm — cuts completely through blank!`;
    hudHtml = `<span class="thickness-danger">🛑 Min Thickness: <strong>${minThickness.toFixed(2)} mm</strong></span>`;
  } else if (minThickness < warnThreshold) {
    level = "caution";
    summaryText = `⚠️ Min Thickness: ${minThickness.toFixed(2)} mm — below ${warnThreshold.toFixed(2)} mm caution threshold`;
    hudHtml = `<span class="thickness-caution">⚠️ Min Thickness: <strong>${minThickness.toFixed(2)} mm</strong></span>`;
  }

  return { depthObv, depthRev, minThickness, warnThreshold, level, summaryText, hudHtml };
}

function formatInputNumberValue(val) {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    return val;
  }
  if (Object.is(val, -0) || Math.abs(val) < 1e-12) {
    return "0";
  }
  return val.toFixed(8).replace(/(\.\d*?[1-9])0+$|\.0+$/, "$1");
}

function setInputValueUnlessFocused(elOrId, val, { force = false } = {}) {
  const el = typeof elOrId === "string" ? document.getElementById(elOrId) : elOrId;
  if (!el) return false;
  if (!force && typeof document !== "undefined" && document.activeElement === el) {
    return false;
  }
  if (el.type === "checkbox" || el.type === "radio") {
    el.checked = Boolean(val);
  } else if (typeof val === "number") {
    el.value = formatInputNumberValue(val);
  } else {
    el.value = val ?? "";
  }
  return true;
}

const VALID_FINISH_SURFACE_MODES = new Set(["uniform", "adaptive_tiles", "bvh_mesh"]);
function normalizeFinishSurfaceMode(val) {
  if (typeof getActiveBackend === "function" && getActiveBackend()?.mode === "web") {
    return "uniform";
  }
  return VALID_FINISH_SURFACE_MODES.has(val) ? val : "uniform";
}

function syncSettingsModalFromProject({ force = false } = {}) {
  const p = state.project;
  if (!p) return;
  p.blank.finish_surface_mode = normalizeFinishSurfaceMode(p.blank.finish_surface_mode);
  setInputValueUnlessFocused("gridRes", p.blank.grid_resolution, { force });
  setInputValueUnlessFocused("finishSurfaceMode", p.blank.finish_surface_mode, { force });
  setInputValueUnlessFocused("defaultCutDirection", p.blank.default_cut_direction || "normal", {
    force,
  });
  setInputValueUnlessFocused(
    "defaultRadialDirection",
    p.blank.default_radial_direction || "inside_out",
    { force }
  );
  setInputValueUnlessFocused("safeZ", p.blank.safe_z, { force });
  setInputValueUnlessFocused("skimClearance", p.blank.skim_clearance, { force });
  setInputValueUnlessFocused("flipAxis", p.blank.flip_axis, { force });
  setInputValueUnlessFocused("minThicknessWarn", p.min_thickness_warn ?? 0.20, { force });
}

function syncFormFromProject({ force = false } = {}) {
  const p = state.project;
  if (!p) return;

  if (p.sync_common_relief === undefined) p.sync_common_relief = true;
  if (p.sync_operations === undefined) p.sync_operations = true;
  if (p.min_thickness_warn === undefined) p.min_thickness_warn = 0.20;
  if (p.blank) {
    p.blank.finish_surface_mode = normalizeFinishSurfaceMode(p.blank.finish_surface_mode);
  }
  ensureDiamondDragTools(p);
  normalizeSideAnisoFields(p.obverse);
  normalizeSideAnisoFields(p.reverse);
  for (const op of [...(p.operations_obverse || []), ...(p.operations_reverse || [])]) {
    normalizeOpEnabledFlag(op);
    op.finish_unreachable_regions = op.finish_unreachable_regions ?? true;
    op.chamfer_rim_to_edge = op.chamfer_rim_to_edge ?? false;
    op.face_rim_mode = op.face_rim_mode || "single_ring";
    op.face_rim_stepover = op.face_rim_stepover ?? null;
    op.face_final_stepover = op.face_final_stepover ?? null;
    op.face_final_stepdown = op.face_final_stepdown ?? null;
    op.face_final_feed_xy = op.face_final_feed_xy ?? null;
    normalizeOpAreaMaskFields(op);
    normalizeOpAnisoFields(op);
    if (typeof normalizeParametricOpFields === "function") {
      normalizeParametricOpFields(op);
    }
  }

  setInputValueUnlessFocused("projName", p.name, { force });
  setInputValueUnlessFocused("blankDiameter", p.blank.diameter, { force });
  setInputValueUnlessFocused("blankThickness", p.blank.thickness, { force });
  setInputValueUnlessFocused("blankMargin", p.blank.rim_margin, { force });
  setInputValueUnlessFocused("materialPreset", p.blank.material_preset, { force });
  setInputValueUnlessFocused("twoSidedCheck", p.blank.two_sided, { force });
  syncSettingsModalFromProject({ force });

  const revBtn = document.getElementById("reverseSideBtn");
  revBtn.style.display = p.blank.two_sided ? "inline-block" : "none";
  revBtn.textContent = `Reverse (Back · Flip ${p.blank.flip_axis})`;

  const s = getSideSetup();
  normalizeSideAnisoFields(s);
  document.getElementById("reliefSideLabel").textContent = state.activeSide.toUpperCase();
  syncAnisoSidePanelFromSetup(s, { force });
  updateAssetStatusUI();

  // Update slider max travel dynamically with blank diameter
  const halfSpan = Math.round(p.blank.diameter * 0.65);
  document.getElementById("offsetXRange").min = -halfSpan;
  document.getElementById("offsetXRange").max = halfSpan;
  document.getElementById("offsetYRange").min = -halfSpan;
  document.getElementById("offsetYRange").max = halfSpan;

  // Transform controls
  const defaultScalePct = 100;
  setInputValueUnlessFocused("scalePctNum", s.scale_pct ?? defaultScalePct, { force });
  setInputValueUnlessFocused("scalePctRange", s.scale_pct ?? defaultScalePct, { force });
  setInputValueUnlessFocused("offsetXNum", s.offset_x ?? 0, { force });
  setInputValueUnlessFocused("offsetXRange", s.offset_x ?? 0, { force });
  setInputValueUnlessFocused("offsetYNum", s.offset_y ?? 0, { force });
  setInputValueUnlessFocused("offsetYRange", s.offset_y ?? 0, { force });
  setInputValueUnlessFocused("rotateDegNum", s.rotate_deg ?? 0, { force });
  setInputValueUnlessFocused("rotateDegRange", s.rotate_deg ?? 0, { force });
  setInputValueUnlessFocused("aspectRatioX", s.aspect_ratio_x ?? 1.0, { force });

  // 3D Mesh orientation box (mesh-only) and Z Cutoff / Floor Clip (mesh, image heightmap, function)
  const meshBox = document.getElementById("meshOrientationBox");
  meshBox.style.display = s.source_type === "mesh" ? "block" : "none";
  const zFloorField = document.getElementById("zFloorClipField");
  if (zFloorField) {
    const supportsZFloor =
      s.source_type === "mesh" || s.source_type === "heightmap" || s.source_type === "function";
    zFloorField.style.display = supportsZFloor ? "block" : "none";
  }
  setInputValueUnlessFocused("meshUpAxis", s.mesh_up_axis || "auto", { force });
  setInputValueUnlessFocused("zFloorPctNum", s.z_floor_pct ?? 0, { force });
  setInputValueUnlessFocused("zFloorPctRange", s.z_floor_pct ?? 0, { force });
  setInputValueUnlessFocused("meshTiltX", s.mesh_tilt_x_deg ?? 0, { force });
  setInputValueUnlessFocused("meshTiltY", s.mesh_tilt_y_deg ?? 0, { force });

  setInputValueUnlessFocused("faceDepth", s.face_depth ?? 0.0, { force });
  setInputValueUnlessFocused("reliefDepth", s.relief_depth, { force });
  setInputValueUnlessFocused("topOffset", s.top_offset, { force });
  setInputValueUnlessFocused("rimWidth", s.rim_width, { force });
  document.getElementById("rimWidth").disabled = !s.add_coin_rim;
  document.getElementById("rimWidth").style.opacity = s.add_coin_rim ? "1" : "0.45";
  setInputValueUnlessFocused("smoothingSigma", s.smoothing_sigma, { force });
  setInputValueUnlessFocused("addCoinRim", s.add_coin_rim, { force });
  setInputValueUnlessFocused("invertZ", s.invert_z, { force });
  const tileInputEnabled = Boolean(s.tile_input ?? false);
  const tileMirrorEnabled = Boolean(s.tile_mirror ?? false);
  setInputValueUnlessFocused("tileInput", tileInputEnabled, { force });
  setInputValueUnlessFocused("tileMirror", tileMirrorEnabled, { force });
  const tileMirrorRow = document.getElementById("tileMirrorRow");
  if (tileMirrorRow) {
    tileMirrorRow.style.display = tileInputEnabled ? "" : "none";
  }
  if (typeof syncFunctionUIFromProject === "function") {
    syncFunctionUIFromProject(s, { force });
  }
  syncCommonChamferInputsFromOps({ force });
  updateCommonLinkUI();
  updateOpsLinkUI();
  updateGridResIndicator(p.blank.grid_resolution);
  updateZStackSummary();
  updateHudSummary();

  // Probing & Auto-leveling
  const al = p.autolevel;
  al.z_probe_enabled = Boolean(al.z_probe_enabled);
  al.z_probe_location = al.z_probe_location || "center";
  al.z_probe_x = parseNum(al.z_probe_x, 0.0);
  al.z_probe_y = parseNum(al.z_probe_y, 0.0);
  al.z_probe_offset = Math.max(0.0, parseNum(al.z_probe_offset, 0.0));
  al.z_probe_pause_prompt = al.z_probe_pause_prompt !== false;
  al.z_probe_fast_feed = parseNum(al.z_probe_fast_feed, 100.0);
  al.z_probe_slow_feed = parseNum(al.z_probe_slow_feed, 25.0);

  setInputValueUnlessFocused("zProbeEnabled", al.z_probe_enabled, { force });
  setInputValueUnlessFocused("zProbeLocation", al.z_probe_location, { force });
  setInputValueUnlessFocused("zProbeX", al.z_probe_x, { force });
  setInputValueUnlessFocused("zProbeY", al.z_probe_y, { force });
  setInputValueUnlessFocused("zProbeOffset", al.z_probe_offset, { force });
  setInputValueUnlessFocused("zProbeFastFeed", al.z_probe_fast_feed, { force });
  setInputValueUnlessFocused("zProbeSlowFeed", al.z_probe_slow_feed, { force });
  setInputValueUnlessFocused("zProbePausePrompt", al.z_probe_pause_prompt, { force });

  document.querySelectorAll('input[name="alMode"]').forEach((r) => {
    setInputValueUnlessFocused(r, r.value === al.mode, { force });
  });
  setInputValueUnlessFocused("alEdgeMargin", al.edge_margin, { force });
  setInputValueUnlessFocused("alClearanceZ", al.probe_clearance_z, { force });
  setInputValueUnlessFocused("alG32Points", al.g32_grid_points, { force });
  setInputValueUnlessFocused("alProbeRings", al.probe_rings, { force });
  setInputValueUnlessFocused("alOuterPoints", al.outer_ring_points, { force });
  setInputValueUnlessFocused("alProbeFeed", al.probe_feed, { force });
  setInputValueUnlessFocused("alProbeDepth", al.probe_max_depth, { force });
  updateZProbeUI();
  updateAutoLevelSubpanels();

  // Post-processor
  if (p.post.include_thumbnail === undefined) p.post.include_thumbnail = true;
  if (p.post.include_coincam_tags === undefined) p.post.include_coincam_tags = true;
  setInputValueUnlessFocused("postToolMode", p.post.tool_change_mode, { force });
  setInputValueUnlessFocused("postWarmup", p.post.spindle_warmup_sec, { force });
  setInputValueUnlessFocused("postAirAssist", p.post.use_air_assist, { force });
  setInputValueUnlessFocused("postReturnG28", p.post.return_g28_at_end, { force });
  setInputValueUnlessFocused("postIncludeThumbnail", p.post.include_thumbnail !== false, { force });
  setInputValueUnlessFocused("modalIncludeThumbnail", p.post.include_thumbnail !== false, { force });
  setInputValueUnlessFocused("modalIncludeCoincamTags", p.post.include_coincam_tags !== false, { force });

  if (!state.toolsCollapseInitialized && Array.isArray(p.tools)) {
    p.tools.forEach((t) => state.collapsedTools.add(t.id));
    state.toolsCollapseInitialized = true;
  }

  renderOperationsList();
  renderToolLibrary();
  renderStagePills();
  updateAnisoViewportBarUI();
}

function syncAnisoSidePanelFromSetup(s, { force = false } = {}) {
  if (!s) return;
  const isAniso = s.surface_mode === "anisotropic";
  const toggleWrap = document.getElementById("surfaceModeToggle");
  if (toggleWrap) {
    toggleWrap.querySelectorAll("button[data-surface-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.surfaceMode === (isAniso ? "anisotropic" : "relief"));
    });
  }
  const panel = document.getElementById("anisoAppearancePanel");
  if (panel) {
    panel.style.display = isAniso ? "block" : "none";
  }
  if (!isAniso) return;

  const mapMode = s.aniso_mapping_mode || "brightness";
  setInputValueUnlessFocused("anisoMappingMode", mapMode, { force });
  setInputValueUnlessFocused("anisoLightAzimuthNum", s.aniso_light_azimuth_deg ?? 90.0, { force });
  setInputValueUnlessFocused("anisoLightAzimuthRange", s.aniso_light_azimuth_deg ?? 90.0, { force });
  setInputValueUnlessFocused("anisoAngleMin", s.aniso_angle_min_deg ?? 0.0, { force });
  setInputValueUnlessFocused("anisoAngleMax", s.aniso_angle_max_deg ?? 180.0, { force });
  setInputValueUnlessFocused("anisoContourPerp", Boolean(s.aniso_contour_perpendicular), { force });

  const lightAzRow = document.getElementById("anisoLightAzRow");
  const directRow = document.getElementById("anisoDirectAngleRow");
  const contourRow = document.getElementById("anisoContourFlowRow");
  const flipBox = document.getElementById("anisoTwoImageFlipBox");
  if (lightAzRow) lightAzRow.style.display = mapMode === "brightness" ? "block" : "none";
  if (directRow) directRow.style.display = mapMode === "direct_angle" ? "grid" : "none";
  if (contourRow) contourRow.style.display = mapMode === "contour_flow" ? "block" : "none";
  if (flipBox) flipBox.style.display = mapMode === "two_image_flip" ? "block" : "none";

  // Two-Image Flip fields
  const imgBBadge = document.getElementById("anisoImageBFilename");
  if (imgBBadge) {
    const fnB = s.aniso_image_b_filename || null;
    imgBBadge.textContent = fnB || "No Image B";
    imgBBadge.title = fnB || "";
    imgBBadge.classList.toggle("empty", !fnB);
  }
  setInputValueUnlessFocused("anisoImageBInvert", Boolean(s.aniso_image_b_invert), { force });
  setInputValueUnlessFocused("anisoImageBScalePct", s.aniso_image_b_scale_pct ?? 100.0, { force });
  setInputValueUnlessFocused("anisoImageBOffsetX", s.aniso_image_b_offset_x ?? 0.0, { force });
  setInputValueUnlessFocused("anisoImageBOffsetY", s.aniso_image_b_offset_y ?? 0.0, { force });
  setInputValueUnlessFocused("anisoImageBRotateDeg", s.aniso_image_b_rotate_deg ?? 0.0, { force });
  const flipMode = s.aniso_flip_mode === "adaptive_interleaved" ? "adaptive_interleaved" : "smooth_blend";
  setInputValueUnlessFocused("anisoFlipMode", flipMode, { force });
  setInputValueUnlessFocused("anisoFlipCellMm", s.aniso_flip_cell_mm ?? 0.50, { force });
  setInputValueUnlessFocused("anisoFlipAngleA", s.aniso_flip_angle_a_deg ?? 0.0, { force });
  setInputValueUnlessFocused("anisoFlipAngleB", s.aniso_flip_angle_b_deg ?? 90.0, { force });
  setInputValueUnlessFocused("anisoFlipSkipDark", Boolean(s.aniso_flip_skip_dark), { force });
  setInputValueUnlessFocused("anisoFlipDarkThresh", s.aniso_flip_dark_thresh ?? 0.08, { force });
  const cellWrap = document.getElementById("anisoFlipCellWrap");
  if (cellWrap) {
    cellWrap.style.opacity = flipMode === "adaptive_interleaved" ? "1" : "0.45";
  }

  // Per-Island Random Direction fields
  const islandEnabled = Boolean(s.aniso_island_random_enabled);
  setInputValueUnlessFocused("anisoIslandRandomEnabled", islandEnabled, { force });
  const islandMode = s.aniso_island_mode === "flat" ? "flat" : "offset";
  setInputValueUnlessFocused("anisoIslandMode", islandMode, { force });
  setInputValueUnlessFocused("anisoIslandThreshold", s.aniso_island_threshold ?? 0.12, { force });
  setInputValueUnlessFocused("anisoIslandSeed", s.aniso_island_seed ?? 42, { force });
  const islandBox = document.getElementById("anisoIslandRandomBox");
  if (islandBox) islandBox.style.display = islandEnabled ? "block" : "none";

  // 3D Model Relighting Shader sub-panel: auto-shown when source is mesh, toggleable for heightmap/function
  const relightBox = document.getElementById("anisoRelightBox");
  const relightBody = document.getElementById("anisoRelightBody");
  const relightBtn = document.getElementById("btnToggleAnisoRelight");
  const showRelightBox =
    s.source_type === "mesh" ||
    s.source_type === "heightmap" ||
    s.source_type === "function" ||
    s.source_type === "procedural";
  if (relightBox) relightBox.style.display = showRelightBox ? "block" : "none";
  setInputValueUnlessFocused("anisoRelightEnabled", s.aniso_relight_enabled !== false, { force });
  setInputValueUnlessFocused("anisoRelightAzimuth", s.aniso_relight_azimuth_deg ?? 45.0, { force });
  setInputValueUnlessFocused("anisoRelightElevation", s.aniso_relight_elevation_deg ?? 45.0, { force });
  setInputValueUnlessFocused("anisoRelightAmbient", s.aniso_relight_ambient ?? 0.15, { force });
  setInputValueUnlessFocused("anisoRelightDiffuse", s.aniso_relight_diffuse ?? 0.70, { force });
  setInputValueUnlessFocused("anisoRelightSpecular", s.aniso_relight_specular ?? 0.35, { force });
  setInputValueUnlessFocused("anisoRelightShininess", s.aniso_relight_shininess ?? 24.0, { force });
  setInputValueUnlessFocused("anisoRelightContrast", s.aniso_relight_contrast ?? 1.0, { force });

  const expanded = s.source_type === "mesh" ? true : Boolean(state.anisoRelightExpanded);
  if (relightBody) relightBody.style.display = expanded && s.aniso_relight_enabled !== false ? "block" : "none";
  if (relightBtn) {
    relightBtn.textContent = expanded ? "▾" : "▸";
    relightBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
  }

  // Auto-suggest banner if side is Flat Anisotropic but ops still contain 3D relief ops & no anisotropic op
  const suggestBanner = document.getElementById("anisoOpsSuggestBanner");
  if (suggestBanner) {
    const ops = getSideOps();
    const hasAnisoOp = ops.some((o) => o && o.enabled && o.strategy === "anisotropic_engrave");
    const has3dReliefOp = ops.some(
      (o) =>
        o &&
        o.enabled &&
        ["waterline_rough", "spiral_finish", "raster_finish", "rest_detail"].includes(o.strategy)
    );
    suggestBanner.style.display = !hasAnisoOp && has3dReliefOp ? "flex" : "none";
  }
}

function configureFlatAnisotropicOps() {
  if (!state.project) return;
  ensureDiamondDragTools(state.project);
  const sideKey = state.activeSide === "reverse" ? "operations_reverse" : "operations_obverse";
  const prefix = state.activeSide === "reverse" ? "rev" : "obv";
  const existingOps = getSideOps();
  const s = getSideSetup();

  const existingFace = existingOps.find((o) => o.strategy === "face_top");
  const existingChamfer = existingOps.find((o) => o.strategy === "chamfer_rim");
  const dragTool =
    state.project.tools.find((t) => t.id === "diamond_drag_rigid") ||
    state.project.tools.find((t) => t.tool_type === "diamond_drag") ||
    state.project.tools[0];
  const flatTool =
    state.project.tools.find((t) => t.tool_type === "flat") || state.project.tools[0];

  const faceOp = existingFace
    ? JSON.parse(JSON.stringify(existingFace))
    : {
        id: `${prefix}_op_face`,
        name: "Face Blank Top",
        enabled: (s.face_depth || 0) > 1e-4,
        tool_id: flatTool.id,
        strategy: "face_top",
        cut_direction: "default",
        radial_direction: "default",
        stepover: 1.4,
        max_stepdown: 0.15,
        stock_to_leave_z: 0.0,
        stock_to_leave_xy: 0.0,
        rest_machining: false,
        smart_multi_depth: false,
        skip_finished_areas: false,
        finish_unreachable_regions: true,
        chamfer_rim_to_edge: false,
        face_rim_mode: "single_ring",
        face_rim_stepover: null,
        face_final_stepover: null,
        face_final_stepdown: null,
        face_final_feed_xy: null,
        rest_threshold: 0.02,
        raster_angle_deg: 0.0,
        spiral_outside_in: false,
        rpm: 12000,
        feed_xy: 350.0,
        feed_z: 100.0,
      };
  normalizeOpAreaMaskFields(faceOp);
  normalizeOpAnisoFields(faceOp);

  const hasProudRim = Boolean(
    s.add_coin_rim && (s.rim_width || 0) > 1e-4 && (s.top_offset || 0) > 1e-6
  );

  const anisoOp = {
    id: `${prefix}_op_aniso`,
    name: "Anisotropic Engrave",
    enabled: true,
    tool_id: dragTool.id,
    strategy: "anisotropic_engrave",
    cut_direction: "default",
    radial_direction: "default",
    stepover: 0.08,
    max_stepdown: defaultAnisoDepthForTool(dragTool),
    stock_to_leave_z: 0.0,
    stock_to_leave_xy: 0.0,
    rest_machining: false,
    smart_multi_depth: false,
    skip_finished_areas: false,
    finish_unreachable_regions: false,
    chamfer_rim_to_edge: false,
    rest_threshold: 0.02,
    raster_angle_deg: 0.0,
    spiral_outside_in: false,
    rpm: dragTool.tool_type === "diamond_drag" ? 0 : 12000,
    feed_xy: parseNum(dragTool.default_feed_xy, 350.0),
    feed_z: parseNum(dragTool.default_feed_z, 100.0),
    aniso_algorithm: "stripe_phasor",
    aniso_engrave_depth_mm: defaultAnisoDepthForTool(dragTool),
    aniso_depth_mod_mm: 0.0,
    aniso_region_mask: "all",
    aniso_field_threshold: 0.08,
    aniso_skip_dark_bg: false,
    aniso_dark_threshold: 0.12,
    aniso_clearance_mm: hasProudRim ? 0.25 : 0.0,
    aniso_source: "side_input",
    aniso_preset: "sunburst",
    aniso_preset_freq: 6.0,
    aniso_image_filename: null,
    aniso_mapping_mode: null,
    aniso_light_azimuth_deg: null,
    aniso_stitch_tol_mm: 0.15,
    aniso_drape_on_relief: false,
  };
  normalizeOpAreaMaskFields(anisoOp);
  normalizeOpAnisoFields(anisoOp);

  const nextOps = [faceOp];
  if (hasProudRim) {
    const pocketOp = {
      id: `${prefix}_op_pocket`,
      name: "Inner Field Pocket",
      enabled: true,
      tool_id: flatTool.id,
      strategy: "waterline_rough",
      cut_direction: "default",
      radial_direction: "default",
      stepover: Math.min(1.0, Math.max(0.25, (flatTool.diameter || 3.175) * 0.4)),
      max_stepdown: parseNum(flatTool.default_stepdown, 0.15),
      stock_to_leave_z: 0.0,
      stock_to_leave_xy: 0.0,
      rest_machining: true,
      smart_multi_depth: true,
      skip_finished_areas: false,
      finish_unreachable_regions: false,
      chamfer_rim_to_edge: false,
      rest_threshold: 0.015,
      raster_angle_deg: 0.0,
      spiral_outside_in: false,
      rpm: parseNum(flatTool.default_rpm, 12000),
      feed_xy: parseNum(flatTool.default_feed_xy, 300.0),
      feed_z: parseNum(flatTool.default_feed_z, 100.0),
    };
    normalizeOpAreaMaskFields(pocketOp);
    normalizeOpAnisoFields(pocketOp);
    nextOps.push(pocketOp);
  }
  nextOps.push(anisoOp);
  if (existingChamfer) {
    const chCopy = JSON.parse(JSON.stringify(existingChamfer));
    normalizeOpAreaMaskFields(chCopy);
    normalizeOpAnisoFields(chCopy);
    nextOps.push(chCopy);
  }

  state.project[sideKey] = nextOps;
  syncActiveOpsToOppositeIfLinked();
  clearSideCamData(state.activeSide);
  if (isOpsSynced()) clearAllCamData();
  syncFormFromProject({ force: true });
  syncProjectToServer();
  scheduleAnisotropicFieldRefresh(40);
  showToast(
    hasProudRim
      ? `Configured Flat Anisotropic ops (Face + Inner Pocket ${(s.top_offset || 0).toFixed(2)} mm + Rigid Diamond Drag)`
      : "Configured Flat Anisotropic ops (Rigid Diamond Drag @ 0.03 mm)"
  );
}

function parseNum(val, fallback) {
  const v = parseFloat(val);
  return Number.isFinite(v) ? v : fallback;
}

function clampNum(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function isTransientNumericInput(el, min = -Infinity, max = Infinity) {
  if (!el || typeof document === "undefined" || document.activeElement !== el) {
    return false;
  }
  const raw = String(el.value ?? "").trim();
  if (
    raw === "" ||
    raw === "-" ||
    raw === "+" ||
    raw === "." ||
    raw === "-." ||
    raw === "+." ||
    raw.endsWith(".")
  ) {
    return true;
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    return true;
  }
  if (num < min || num > max) {
    return true;
  }
  return false;
}

function readBoundedNum(
  elOrId,
  {
    fallback = 0,
    min = -Infinity,
    max = Infinity,
    currentVal = undefined,
    commitFocused = false,
    integer = false,
  } = {}
) {
  const el = typeof elOrId === "string" ? document.getElementById(elOrId) : elOrId;
  const safeCurrent = Number.isFinite(Number(currentVal))
    ? clampNum(integer ? Math.round(Number(currentVal)) : Number(currentVal), min, max)
    : clampNum(integer ? Math.round(fallback) : fallback, min, max);
  if (!el) return safeCurrent;

  if (!commitFocused && isTransientNumericInput(el, min, max)) {
    return safeCurrent;
  }

  const raw = String(el.value ?? "").trim();
  if (raw === "" || raw === "-" || raw === "+" || raw === "." || raw === "-." || raw === "+.") {
    return safeCurrent;
  }
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) {
    return safeCurrent;
  }
  const val = integer ? Math.round(parsed) : parsed;
  return clampNum(val, min, max);
}

function getCommittedFieldValue(id) {
  const p = state.project;
  if (!p) return undefined;
  const s = getSideSetup();
  const al = p.autolevel || {};
  const post = p.post || {};
  switch (id) {
    case "projName":
      return p.name;
    case "blankDiameter":
      return p.blank.diameter;
    case "blankThickness":
      return p.blank.thickness;
    case "blankMargin":
      return p.blank.rim_margin;
    case "gridRes":
      return p.blank.grid_resolution;
    case "finishSurfaceMode":
      return normalizeFinishSurfaceMode(p.blank.finish_surface_mode);
    case "materialPreset":
      return p.blank.material_preset;
    case "flipAxis":
      return p.blank.flip_axis;
    case "twoSidedCheck":
      return p.blank.two_sided;
    case "safeZ":
      return p.blank.safe_z;
    case "skimClearance":
      return p.blank.skim_clearance;
    case "minThicknessWarn":
      return p.min_thickness_warn;
    case "defaultCutDirection":
      return p.blank.default_cut_direction;
    case "defaultRadialDirection":
      return p.blank.default_radial_direction;
    case "scalePctNum":
      return s.scale_pct;
    case "offsetXNum":
      return s.offset_x;
    case "offsetYNum":
      return s.offset_y;
    case "rotateDegNum":
      return s.rotate_deg;
    case "aspectRatioX":
      return s.aspect_ratio_x;
    case "zFloorPctNum":
      return s.z_floor_pct;
    case "meshTiltX":
      return s.mesh_tilt_x_deg;
    case "meshTiltY":
      return s.mesh_tilt_y_deg;
    case "faceDepth":
      return s.face_depth ?? 0.0;
    case "topOffset":
      return s.top_offset;
    case "rimWidth":
      return s.rim_width;
    case "addCoinRim":
      return s.add_coin_rim;
    case "reliefDepth":
      return s.relief_depth;
    case "smoothingSigma":
      return s.smoothing_sigma;
    case "invertZ":
      return s.invert_z;
    case "tileInput":
      return Boolean(s.tile_input ?? false);
    case "tileMirror":
      return Boolean(s.tile_mirror ?? false);
    case "zProbeX":
      return al.z_probe_x;
    case "zProbeY":
      return al.z_probe_y;
    case "zProbeOffset":
      return al.z_probe_offset;
    case "zProbeFastFeed":
      return al.z_probe_fast_feed;
    case "zProbeSlowFeed":
      return al.z_probe_slow_feed;
    case "alEdgeMargin":
      return al.edge_margin;
    case "alClearanceZ":
      return al.probe_clearance_z;
    case "alG32Points":
      return al.g32_grid_points;
    case "alProbeRings":
      return al.probe_rings;
    case "alOuterPoints":
      return al.outer_ring_points;
    case "alProbeFeed":
      return al.probe_feed;
    case "alProbeDepth":
      return al.probe_max_depth;
    case "postWarmup":
      return post.spindle_warmup_sec;
    default:
      return undefined;
  }
}

function normalizeCommittedInput(elOrId, fieldId) {
  const el = typeof elOrId === "string" ? document.getElementById(elOrId) : elOrId;
  if (!el) return;
  const committed = getCommittedFieldValue(fieldId || el.id);
  if (committed === undefined) return;
  setInputValueUnlessFocused(el, committed, { force: true });
}

function getToolCutPreset(tool, materialKey) {
  if (!tool) {
    return { rpm: 12000, feed_xy: 300, feed_z: 100, stepdown: 0.15, stepover: 0.15 };
  }
  const isDrag = tool.tool_type === "diamond_drag";
  const fallback = {
    rpm: isDrag ? 0 : Math.round(parseNum(tool.default_rpm, 12000)),
    feed_xy: parseNum(tool.default_feed_xy, 300),
    feed_z: parseNum(tool.default_feed_z, 100),
    stepdown: parseNum(tool.default_stepdown, isDrag ? (tool.spring_loaded ? 0.50 : 0.03) : 0.15),
    stepover: parseNum(tool.default_stepover, isDrag ? 0.08 : 0.15),
  };
  const matPreset =
    materialKey && materialKey !== "default" ? tool.material_presets?.[materialKey] : null;
  if (!matPreset) return fallback;
  return {
    rpm: isDrag ? 0 : Math.round(parseNum(matPreset.rpm, fallback.rpm)),
    feed_xy: parseNum(matPreset.feed_xy, fallback.feed_xy),
    feed_z: parseNum(matPreset.feed_z, fallback.feed_z),
    stepdown: parseNum(matPreset.stepdown, fallback.stepdown),
    stepover: parseNum(matPreset.stepover, fallback.stepover),
  };
}

function applyToolPresetToOp(op, tool, materialKey) {
  if (!op || !tool) return;
  const matKey = materialKey || state.project?.blank?.material_preset || "brass";
  const preset = getToolCutPreset(tool, matKey);
  op.rpm = tool.tool_type === "diamond_drag" ? 0 : preset.rpm;
  op.feed_xy = preset.feed_xy;
  op.feed_z = preset.feed_z;
  op.max_stepdown = preset.stepdown;
  op.stepover =
    op.strategy === "face_top"
      ? Math.max(0.5, +(parseNum(tool.diameter, 3.175) * 0.48).toFixed(2))
      : preset.stepover;
  if (op.strategy === "anisotropic_engrave") {
    op.aniso_engrave_depth_mm = defaultAnisoDepthForTool(tool);
  }
}

function updateToolPresetValue(tool, presetKey, field, newVal) {
  if (!tool.material_presets || typeof tool.material_presets !== "object") {
    tool.material_presets = {};
  }
  const defFieldMap = {
    rpm: "default_rpm",
    feed_xy: "default_feed_xy",
    feed_z: "default_feed_z",
    stepdown: "default_stepdown",
    stepover: "default_stepover",
  };
  const defKey = defFieldMap[field];
  if (presetKey === "default") {
    tool[defKey] = newVal;
    return;
  }
  if (!tool.material_presets[presetKey]) {
    tool.material_presets[presetKey] = {
      rpm: Math.round(parseNum(tool.default_rpm, 12000)),
      feed_xy: parseNum(tool.default_feed_xy, 300),
      feed_z: parseNum(tool.default_feed_z, 100),
      stepdown: parseNum(tool.default_stepdown, 0.15),
      stepover: parseNum(tool.default_stepover, 0.15),
    };
  }
  const prevPresetObj = tool.material_presets[presetKey];
  const defWasMatching =
    presetKey === "brass" &&
    Math.abs(parseNum(tool[defKey], 0) - parseNum(prevPresetObj[field], 0)) < 1e-6;
  tool.material_presets[presetKey][field] = newVal;
  if (defWasMatching) {
    tool[defKey] = newVal;
  }
}

let projectSaveSeq = 0;
let projectSaveTimer = null;
let projectLoadEpoch = 0;
let inFlightProjectSavePromise = null;

function cancelPendingProjectSync() {
  if (projectSaveTimer) {
    clearTimeout(projectSaveTimer);
    projectSaveTimer = null;
  }
  ++projectSaveSeq;
}

async function flushPendingAutoSaveBeforeSwitch() {
  if (state.project && shouldAutoSaveProject()) {
    if (projectSaveTimer || state.hasUnsavedChanges) {
      await syncProjectToServer({ readForm: true, commitFocused: true, force: false });
    }
  }
  if (inFlightProjectSavePromise) {
    try {
      await inFlightProjectSavePromise;
    } catch (_) {
      // ignore failed background save before switching
    }
  }
}

function shouldAutoSaveProject() {
  if (!state.project) return false;
  if (state.project.is_template || state.project.is_example) return false;
  return Boolean(state.autoSaveEnabled);
}

function updateProjectStatusBadges() {
  if (typeof document === "undefined") return;
  const isExample = Boolean(state.project?.is_example);
  const isTemplate = Boolean(state.project?.is_template && !isExample);
  const tplBadge = document.getElementById("activeTemplateBadge");
  if (tplBadge) {
    tplBadge.style.display = isTemplate ? "inline-flex" : "none";
  }
  const exBadge = document.getElementById("activeExampleBadge");
  if (exBadge) {
    exBadge.style.display = isExample ? "inline-flex" : "none";
  }
  const unsavedBadge = document.getElementById("unsavedBadge");
  if (unsavedBadge) {
    unsavedBadge.style.display = state.hasUnsavedChanges ? "inline-flex" : "none";
  }
  const chkAuto = document.getElementById("chkAutoSaveProjects");
  if (chkAuto) {
    chkAuto.checked = Boolean(state.autoSaveEnabled);
  }
}

function markProjectUnsaved() {
  state.hasUnsavedChanges = true;
  updateProjectStatusBadges();
}

function scheduleSyncProjectToServer(delayMs = 200) {
  if (projectSaveTimer) {
    clearTimeout(projectSaveTimer);
    projectSaveTimer = null;
  }
  if (!shouldAutoSaveProject()) {
    if (state.project) {
      readFormIntoProject({ commitFocused: false });
      markProjectUnsaved();
    }
    return undefined;
  }
  if (delayMs <= 0) {
    return syncProjectToServer();
  }
  const scheduledEpoch = projectLoadEpoch;
  projectSaveTimer = setTimeout(() => {
    projectSaveTimer = null;
    if (scheduledEpoch !== projectLoadEpoch) return;
    syncProjectToServer();
  }, delayMs);
  return undefined;
}

async function syncProjectToServer({ readForm = true, commitFocused = false, force = false } = {}) {
  if (!state.project) return;
  if (projectSaveTimer) {
    clearTimeout(projectSaveTimer);
    projectSaveTimer = null;
  }
  if (readForm) {
    readFormIntoProject({ commitFocused });
  }
  if (!force && !shouldAutoSaveProject()) {
    markProjectUnsaved();
    return;
  }
  if (!state.project.project_id && state.activeProjectId) {
    state.project.project_id = state.activeProjectId;
  }
  const seq = ++projectSaveSeq;
  const epoch = projectLoadEpoch;
  const runSave = async () => {
    try {
      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      if (activeBackend) {
        await activeBackend.saveProject(state.project);
        if (seq === projectSaveSeq && epoch === projectLoadEpoch) {
          state.hasUnsavedChanges = false;
          updateProjectStatusBadges();
        }
        return;
      }
      const res = await fetch("/api/project", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.project),
      });
      if (!res.ok) {
        let detail = `HTTP ${res.status}`;
        try {
          const errData = await res.json();
          if (errData?.detail) {
            detail =
              typeof errData.detail === "string"
                ? errData.detail
                : JSON.stringify(errData.detail);
          }
        } catch (_) {
          // Ignore non-JSON error body
        }
        if (seq === projectSaveSeq && epoch === projectLoadEpoch && res.status !== 409) {
          toast(`⚠ Project save failed: ${detail}`, "error");
        }
      } else if (seq === projectSaveSeq && epoch === projectLoadEpoch) {
        state.hasUnsavedChanges = false;
        updateProjectStatusBadges();
      }
    } catch (err) {
      if (
        typeof getActiveBackend === "function" &&
        getActiveBackend() &&
        seq === projectSaveSeq &&
        epoch === projectLoadEpoch &&
        err?.message
      ) {
        toast(`⚠ Project save failed: ${err.message}`, "error");
      }
    }
  };
  const p = runSave();
  inFlightProjectSavePromise = p;
  try {
    await p;
  } finally {
    if (inFlightProjectSavePromise === p) {
      inFlightProjectSavePromise = null;
    }
  }
}

let toolsSaveSeq = 0;
let toolsSaveTimer = null;

function scheduleSaveToolsLibrary(delayMs = 250) {
  if (toolsSaveTimer) {
    clearTimeout(toolsSaveTimer);
  }
  toolsSaveTimer = setTimeout(() => {
    toolsSaveTimer = null;
    saveToolsLibrary();
  }, delayMs);
}

async function saveToolsLibrary() {
  if (!state.project) return;
  if (toolsSaveTimer) {
    clearTimeout(toolsSaveTimer);
    toolsSaveTimer = null;
  }
  const reqSeq = ++toolsSaveSeq;
  try {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend) {
      const data = await activeBackend.saveTools(state.project.tools);
      if (reqSeq !== toolsSaveSeq) return;
      if (Array.isArray(data?.tools) && Array.isArray(state.project?.tools)) {
        const srvById = new Map(data.tools.map((st) => [st.id, st]));
        state.project.tools.forEach((localTool) => {
          const srvTool = srvById.get(localTool.id);
          if (!localTool.category && srvTool?.category) {
            localTool.category = srvTool.category;
          }
        });
      }
      return;
    }
    const res = await fetch("/api/tools", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tools: state.project.tools }),
    });
    if (res.ok) {
      const data = await res.json();
      if (reqSeq !== toolsSaveSeq) return;
      if (Array.isArray(data.tools) && Array.isArray(state.project?.tools)) {
        const srvById = new Map(data.tools.map((st) => [st.id, st]));
        state.project.tools.forEach((localTool) => {
          const srvTool = srvById.get(localTool.id);
          if (!localTool.category && srvTool?.category) {
            localTool.category = srvTool.category;
          }
        });
      }
      return;
    }
    let detail = `HTTP ${res.status}`;
    try {
      const errData = await res.json();
      if (errData?.detail) {
        detail =
          typeof errData.detail === "string"
            ? errData.detail
            : JSON.stringify(errData.detail);
      }
    } catch (_) {
      // Ignore non-JSON error body
    }
    if (reqSeq === toolsSaveSeq) {
      showToast(`⚠ Tool library save failed: ${detail}`);
    }
    return;
  } catch (err) {
    if (typeof getActiveBackend === "function" && getActiveBackend() && reqSeq === toolsSaveSeq && err?.message) {
      showToast(`⚠ Tool library save failed: ${err.message}`);
      return;
    }
    // Fallback to project sync if /api/tools is unavailable
  }
  if (reqSeq === toolsSaveSeq) {
    await syncProjectToServer();
  }
}

async function resetMakeraDefaultsAction() {
  if (!state.project) return;
  if (toolsSaveTimer) {
    clearTimeout(toolsSaveTimer);
    toolsSaveTimer = null;
  }
  ++toolsSaveSeq;
  cancelPendingProjectSync();
  try {
    setBusy(true, "Restoring official Makera metal bits & presets...");
    const prevToolIds = new Set(state.project.tools.map((t) => t.id));
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let data;
    if (activeBackend) {
      data = await activeBackend.resetDefaultTools("merge");
    } else {
      const res = await fetch("/api/tools/reset-defaults?mode=merge", { method: "POST" });
      data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to restore Makera default tools");
      }
    }
    if (data.project) {
      state.project = data.project;
    for (const op of [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ]) {
      normalizeOpEnabledFlag(op);
    }
    } else if (Array.isArray(data.tools)) {
      state.project.tools = data.tools;
    }
    state.project.tools.forEach((t) => {
      if (!prevToolIds.has(t.id)) state.collapsedTools.add(t.id);
    });
    syncFormFromProject({ force: Boolean(data.project) });
    showToast(`✓ Restored Makera metal bits & presets (${state.project.tools.length} tools)`);
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
  }
}

const MAX_CAM_GRID_SIDE = 16001;

function getActiveMaxGridSide() {
  const b = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  const cap = b && typeof b.capabilities === "function" ? b.capabilities()?.maxGridSide : null;
  return Number.isFinite(cap) && cap >= 257 ? Math.floor(cap) : MAX_CAM_GRID_SIDE;
}

function computeMinSafeGridRes(diameter) {
  const maxSide = getActiveMaxGridSide();
  const halfCells = Math.max(128, (maxSide - 5) / 2);
  return (Math.max(5.001, Number(diameter) || 40) * 0.5 + 1.0) / halfCells;
}

function formatGridResMm(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "0.010";
  return n.toFixed(5).replace(/(\.\d{3,}?)0+$/, "$1");
}

function updateGridResIndicator(resOverride) {
  const badge = document.getElementById("gridResBadge");
  const warnEl = document.getElementById("gridResWarn");
  if (!state.project || !badge || !warnEl) return;

  const res =
    resOverride !== undefined && Number.isFinite(Number(resOverride)) && Number(resOverride) > 0
      ? Number(resOverride)
      : Number(state.project.blank?.grid_resolution) || 0.01;
  const diameter = Math.max(5.001, Number(state.project.blank?.diameter) || 40);
  const minSafeDx = computeMinSafeGridRes(diameter);

  badge.classList.remove("res-std", "res-coarse");

  const applyQuickGridRes = async (nextValStr) => {
    const gridEl = document.getElementById("gridRes");
    if (gridEl) {
      gridEl.value = nextValStr;
    }
    clearAllCamData();
    state.activeStage = "target";
    readFormIntoProject({ commitFocused: true });
    normalizeCommittedInput("gridRes", "gridRes");
    updateGridResIndicator(state.project.blank.grid_resolution);
    renderOperationsList();
    renderStagePills();
    updateHudSummary();
    scheduleSyncProjectToServer(0);
    await refreshReliefPreview();
    rebuildToolpathLines();
  };

  if (res < minSafeDx - 1e-8) {
    badge.textContent = "Ultra-Fine (Grid Cap)";
    badge.classList.add("res-coarse");
    const diamLabel = Number(diameter).toFixed(1).replace(/\.0$/, "");
    const minSafeBtnVal = Math.min(0.25, Math.ceil(minSafeDx * 100000) / 100000);
    const minSafeDisp = minSafeDx.toFixed(4);
    const minSafeBtnLabel = formatGridResMm(minSafeBtnVal);
    const maxSideLabel = getActiveMaxGridSide().toLocaleString();
    warnEl.style.display = "block";
    warnEl.innerHTML = `
      <div style="margin-bottom:6px;">
        Requested <strong>${formatGridResMm(res)} mm</strong> exceeds the ${maxSideLabel}×${maxSideLabel} RAM grid cap on a Ø${diamLabel} mm blank — toolpaths will run at <strong>${minSafeDisp} mm</strong> (Makera Z1 step is ~0.002 mm).
      </div>
      <div class="row-gap" style="justify-content:flex-end;">
        <button type="button" class="btn btn-ghost btn-xs js-use-min-safe-grid">Use ${minSafeBtnLabel} mm</button>
        <button type="button" class="btn btn-ghost btn-xs js-reset-z1-grid">Reset to 0.010 mm</button>
      </div>
    `;
    const btnSafe = warnEl.querySelector(".js-use-min-safe-grid");
    if (btnSafe) {
      btnSafe.addEventListener("click", () => applyQuickGridRes(String(minSafeBtnVal)));
    }
    const btnReset = warnEl.querySelector(".js-reset-z1-grid");
    if (btnReset) {
      btnReset.addEventListener("click", () => applyQuickGridRes("0.01"));
    }
  } else if (res <= 0.0151) {
    badge.textContent = "Ultra-Fine Z1";
    warnEl.style.display = "none";
    warnEl.innerHTML = "";
  } else if (res <= 0.0401) {
    badge.textContent = "Fine";
    badge.classList.add("res-std");
    warnEl.style.display = "none";
    warnEl.innerHTML = "";
  } else if (res <= 0.0501) {
    badge.textContent = "Standard";
    badge.classList.add("res-std");
    warnEl.style.display = "none";
    warnEl.innerHTML = "";
  } else {
    badge.textContent = "Coarse";
    badge.classList.add("res-coarse");
    const fmt = formatGridResMm(res);
    warnEl.style.display = "flex";
    warnEl.innerHTML = `
      <span>Coarse CAM grid (<strong>${fmt} mm</strong>) — 0.010 mm recommended for Makera Z1 (±0.01 mm accuracy, 0.002 mm repeatability).</span>
      <button type="button" class="btn btn-ghost btn-xs js-set-fine-grid">Use 0.010 mm</button>
    `;
    const btn = warnEl.querySelector(".js-set-fine-grid");
    if (btn) {
      btn.addEventListener("click", () => applyQuickGridRes("0.01"));
    }
  }
}

function updateZStackSummary() {
  const el = document.getElementById("zStackSummary");
  if (!el || !state.project) return;
  const s = getSideSetup();
  const b = state.project.blank;
  const zRim = -(s.face_depth || 0);
  const zPeak = zRim - (s.top_offset || 0);
  const zFloor = zPeak - (s.relief_depth || 0);
  const rimLabel = s.add_coin_rim ? "Rim/Faced" : s.face_depth > 1e-4 ? "Faced" : "Stock/Rim";

  const isFlatAniso = s.surface_mode === "anisotropic";
  const hasFlatProudRim = Boolean(
    isFlatAniso && s.add_coin_rim && (s.rim_width || 0) > 1e-4 && (s.top_offset || 0) > 1e-6
  );

  let html;
  if (isFlatAniso) {
    if (hasFlatProudRim) {
      html = `<div>Z Levels: Raw <code>0.00</code> → Proud Rim <code>${zRim.toFixed(2)}</code> → Flat Field <code>${zPeak.toFixed(2)} mm</code></div>`;
    } else {
      html = `<div>Z Levels: Raw <code>0.00</code> → Flat Surface <code>${zRim.toFixed(2)} mm</code> <span class="muted">(flush)</span></div>`;
    }
  } else {
    html = `<div>Z Levels: Raw <code>0.00</code> → ${rimLabel} <code>${zRim.toFixed(2)}</code> → Relief Peak <code>${zPeak.toFixed(2)}</code> → Floor <code>${zFloor.toFixed(2)} mm</code></div>`;
  }

  const cutDiam = Math.max(1.0, b.diameter - 2.0 * (b.rim_margin || 0));
  if (s.add_coin_rim && (s.rim_width || 0) > 1e-4) {
    const innerDiam = Math.max(0.0, cutDiam - 2.0 * s.rim_width);
    const stepNote =
      isFlatAniso && hasFlatProudRim
        ? ` · proud step <code>${(s.top_offset || 0).toFixed(2)} mm</code>`
        : "";
    html += `<div class="zstack-sub">Raised rim: <code>Ø${innerDiam.toFixed(2)} mm</code> inner / <code>Ø${cutDiam.toFixed(2)} mm</code> outer${stepNote}</div>`;
  }

  const thk = computeMinThicknessInfo();
  html += `<div class="thickness-row thickness-${thk.level}">${escapeHtml(thk.summaryText)}</div>`;

  if ((s.face_depth || 0) > 1e-4 && (b.rim_margin || 0) > 1e-4) {
    html += `
      <div class="zstack-warn">
        <span>Clamp Margin (${b.rim_margin.toFixed(2)} mm) leaves outer edge unfaced.</span>
        <button type="button" class="btn btn-ghost btn-xs js-zero-clamp-margin">Set Margin = 0</button>
      </div>
    `;
  }
  el.innerHTML = html;

  const zeroBtn = el.querySelector(".js-zero-clamp-margin");
  if (zeroBtn) {
    zeroBtn.addEventListener("click", zeroClampMarginAction);
  }
}

function readFormIntoProject({ commitFocused = false } = {}) {
  const p = state.project;
  if (!p) return;

  const projNameEl = document.getElementById("projName");
  if (projNameEl) {
    const rawName = projNameEl.value.trim();
    if (
      !commitFocused &&
      typeof document !== "undefined" &&
      document.activeElement === projNameEl &&
      rawName === ""
    ) {
      p.name = p.name || "Coin Job";
    } else {
      p.name = rawName || p.name || "Coin Job";
    }
  }

  p.blank.diameter = readBoundedNum("blankDiameter", {
    fallback: 40.0,
    min: 5.001,
    max: 200.0,
    currentVal: p.blank.diameter,
    commitFocused,
  });
  p.blank.thickness = readBoundedNum("blankThickness", {
    fallback: 3.0,
    min: 0.501,
    max: 50.0,
    currentVal: p.blank.thickness,
    commitFocused,
  });
  p.blank.rim_margin = readBoundedNum("blankMargin", {
    fallback: 0.0,
    min: 0.0,
    max: 20.0,
    currentVal: p.blank.rim_margin,
    commitFocused,
  });
  p.blank.grid_resolution = readBoundedNum("gridRes", {
    fallback: 0.01,
    min: 0.00005,
    max: 0.25,
    currentVal: p.blank.grid_resolution,
    commitFocused,
  });
  p.blank.finish_surface_mode = normalizeFinishSurfaceMode(
    document.getElementById("finishSurfaceMode")?.value
  );
  p.blank.default_cut_direction =
    document.getElementById("defaultCutDirection").value || "normal";
  p.blank.default_radial_direction =
    document.getElementById("defaultRadialDirection").value || "inside_out";
  p.blank.safe_z = readBoundedNum("safeZ", {
    fallback: 5.0,
    min: 0.501,
    max: 50.0,
    currentVal: p.blank.safe_z,
    commitFocused,
  });
  p.blank.skim_clearance = readBoundedNum("skimClearance", {
    fallback: 0.6,
    min: 0.101,
    max: 10.0,
    currentVal: p.blank.skim_clearance,
    commitFocused,
  });
  p.blank.material_preset = document.getElementById("materialPreset").value || "brass";
  p.blank.flip_axis = document.getElementById("flipAxis").value || "Y";
  p.blank.two_sided = document.getElementById("twoSidedCheck").checked;
  p.min_thickness_warn = readBoundedNum("minThicknessWarn", {
    fallback: 0.20,
    min: 0.0,
    max: 10.0,
    currentVal: p.min_thickness_warn,
    commitFocused,
  });

  const s = getSideSetup();
  s.scale_pct = readBoundedNum("scalePctNum", {
    fallback: 100.0,
    min: 5.001,
    max: 400.0,
    currentVal: s.scale_pct,
    commitFocused,
  });
  s.offset_x = readBoundedNum("offsetXNum", {
    fallback: 0.0,
    min: -150.0,
    max: 150.0,
    currentVal: s.offset_x,
    commitFocused,
  });
  s.offset_y = readBoundedNum("offsetYNum", {
    fallback: 0.0,
    min: -150.0,
    max: 150.0,
    currentVal: s.offset_y,
    commitFocused,
  });
  s.rotate_deg = readBoundedNum("rotateDegNum", {
    fallback: 0.0,
    min: -360.0,
    max: 360.0,
    currentVal: s.rotate_deg,
    commitFocused,
  });
  s.aspect_ratio_x = readBoundedNum("aspectRatioX", {
    fallback: 1.0,
    min: 0.101,
    max: 10.0,
    currentVal: s.aspect_ratio_x,
    commitFocused,
  });
  s.mesh_up_axis = document.getElementById("meshUpAxis").value || "auto";
  s.z_floor_pct = readBoundedNum("zFloorPctNum", {
    fallback: 0.0,
    min: 0.0,
    max: 95.0,
    currentVal: s.z_floor_pct,
    commitFocused,
  });
  s.mesh_tilt_x_deg = readBoundedNum("meshTiltX", {
    fallback: 0.0,
    min: -180.0,
    max: 180.0,
    currentVal: s.mesh_tilt_x_deg,
    commitFocused,
  });
  s.mesh_tilt_y_deg = readBoundedNum("meshTiltY", {
    fallback: 0.0,
    min: -180.0,
    max: 180.0,
    currentVal: s.mesh_tilt_y_deg,
    commitFocused,
  });

  const commonVals = {
    face_depth: readBoundedNum("faceDepth", {
      fallback: 0.0,
      min: 0.0,
      max: 10.0,
      currentVal: s.face_depth ?? 0.0,
      commitFocused,
    }),
    top_offset: readBoundedNum("topOffset", {
      fallback: 0.1,
      min: 0.0,
      max: 10.0,
      currentVal: s.top_offset,
      commitFocused,
    }),
    rim_width: readBoundedNum("rimWidth", {
      fallback: 1.5,
      min: 0.0,
      max: 10.0,
      currentVal: s.rim_width,
      commitFocused,
    }),
    add_coin_rim: document.getElementById("addCoinRim").checked,
  };
  if (isCommonSynced()) {
    applyCommonValuesToSide("obverse", commonVals, false);
    applyCommonValuesToSide("reverse", commonVals, false);
  } else {
    applyCommonValuesToSide(state.activeSide, commonVals, false);
  }

  s.relief_depth = readBoundedNum("reliefDepth", {
    fallback: 0.8,
    min: 0.021,
    max: 20.0,
    currentVal: s.relief_depth,
    commitFocused,
  });
  s.smoothing_sigma = readBoundedNum("smoothingSigma", {
    fallback: 0.35,
    min: 0.0,
    max: 5.0,
    currentVal: s.smoothing_sigma,
    commitFocused,
  });
  s.invert_z = document.getElementById("invertZ").checked;
  s.tile_input = Boolean(document.getElementById("tileInput")?.checked);
  s.tile_mirror = Boolean(document.getElementById("tileMirror")?.checked);

  // Anisotropic Appearance fields
  const anisoMapEl = document.getElementById("anisoMappingMode");
  if (anisoMapEl) {
    s.aniso_mapping_mode = anisoMapEl.value || "brightness";
  }
  s.aniso_light_azimuth_deg = readBoundedNum("anisoLightAzimuthNum", {
    fallback: 90.0,
    min: 0.0,
    max: 360.0,
    currentVal: s.aniso_light_azimuth_deg ?? 90.0,
    commitFocused,
  });
  s.aniso_angle_min_deg = readBoundedNum("anisoAngleMin", {
    fallback: 0.0,
    min: 0.0,
    max: 180.0,
    currentVal: s.aniso_angle_min_deg ?? 0.0,
    commitFocused,
  });
  s.aniso_angle_max_deg = readBoundedNum("anisoAngleMax", {
    fallback: 180.0,
    min: 0.0,
    max: 180.0,
    currentVal: s.aniso_angle_max_deg ?? 180.0,
    commitFocused,
  });
  const anisoContourEl = document.getElementById("anisoContourPerp");
  if (anisoContourEl) s.aniso_contour_perpendicular = Boolean(anisoContourEl.checked);

  // Two-Image Flip fields
  const anisoImgBInvEl = document.getElementById("anisoImageBInvert");
  if (anisoImgBInvEl) s.aniso_image_b_invert = Boolean(anisoImgBInvEl.checked);
  s.aniso_image_b_scale_pct = readBoundedNum("anisoImageBScalePct", {
    fallback: 100.0,
    min: 5.0,
    max: 400.0,
    currentVal: s.aniso_image_b_scale_pct ?? 100.0,
    commitFocused,
  });
  s.aniso_image_b_offset_x = readBoundedNum("anisoImageBOffsetX", {
    fallback: 0.0,
    min: -150.0,
    max: 150.0,
    currentVal: s.aniso_image_b_offset_x ?? 0.0,
    commitFocused,
  });
  s.aniso_image_b_offset_y = readBoundedNum("anisoImageBOffsetY", {
    fallback: 0.0,
    min: -150.0,
    max: 150.0,
    currentVal: s.aniso_image_b_offset_y ?? 0.0,
    commitFocused,
  });
  s.aniso_image_b_rotate_deg = readBoundedNum("anisoImageBRotateDeg", {
    fallback: 0.0,
    min: -360.0,
    max: 360.0,
    currentVal: s.aniso_image_b_rotate_deg ?? 0.0,
    commitFocused,
  });
  const flipModeEl = document.getElementById("anisoFlipMode");
  if (flipModeEl && ["adaptive_interleaved", "smooth_blend"].includes(flipModeEl.value)) {
    s.aniso_flip_mode = flipModeEl.value;
  }
  s.aniso_flip_cell_mm = readBoundedNum("anisoFlipCellMm", {
    fallback: 0.50,
    min: 0.05,
    max: 10.0,
    currentVal: s.aniso_flip_cell_mm ?? 0.50,
    commitFocused,
  });
  s.aniso_flip_angle_a_deg = readBoundedNum("anisoFlipAngleA", {
    fallback: 0.0,
    min: 0.0,
    max: 360.0,
    currentVal: s.aniso_flip_angle_a_deg ?? 0.0,
    commitFocused,
  });
  s.aniso_flip_angle_b_deg = readBoundedNum("anisoFlipAngleB", {
    fallback: 90.0,
    min: 0.0,
    max: 360.0,
    currentVal: s.aniso_flip_angle_b_deg ?? 90.0,
    commitFocused,
  });
  const flipSkipDarkEl = document.getElementById("anisoFlipSkipDark");
  if (flipSkipDarkEl) s.aniso_flip_skip_dark = Boolean(flipSkipDarkEl.checked);
  s.aniso_flip_dark_thresh = readBoundedNum("anisoFlipDarkThresh", {
    fallback: 0.08,
    min: 0.0,
    max: 1.0,
    currentVal: s.aniso_flip_dark_thresh ?? 0.08,
    commitFocused,
  });

  // Per-Island Random Direction fields
  const islandEnEl = document.getElementById("anisoIslandRandomEnabled");
  if (islandEnEl) s.aniso_island_random_enabled = Boolean(islandEnEl.checked);
  const islandModeEl = document.getElementById("anisoIslandMode");
  if (islandModeEl && ["offset", "flat"].includes(islandModeEl.value)) {
    s.aniso_island_mode = islandModeEl.value;
  }
  s.aniso_island_threshold = readBoundedNum("anisoIslandThreshold", {
    fallback: 0.12,
    min: 0.0,
    max: 1.0,
    currentVal: s.aniso_island_threshold ?? 0.12,
    commitFocused,
  });
  s.aniso_island_seed = Math.round(
    readBoundedNum("anisoIslandSeed", {
      fallback: 42,
      min: 0,
      max: 999999,
      currentVal: s.aniso_island_seed ?? 42,
      commitFocused,
    })
  );
  const anisoRelightEl = document.getElementById("anisoRelightEnabled");
  if (anisoRelightEl) s.aniso_relight_enabled = Boolean(anisoRelightEl.checked);
  s.aniso_relight_azimuth_deg = readBoundedNum("anisoRelightAzimuth", {
    fallback: 45.0,
    min: 0.0,
    max: 360.0,
    currentVal: s.aniso_relight_azimuth_deg ?? 45.0,
    commitFocused,
  });
  s.aniso_relight_elevation_deg = readBoundedNum("anisoRelightElevation", {
    fallback: 45.0,
    min: 5.0,
    max: 90.0,
    currentVal: s.aniso_relight_elevation_deg ?? 45.0,
    commitFocused,
  });
  s.aniso_relight_ambient = readBoundedNum("anisoRelightAmbient", {
    fallback: 0.15,
    min: 0.0,
    max: 1.0,
    currentVal: s.aniso_relight_ambient ?? 0.15,
    commitFocused,
  });
  s.aniso_relight_diffuse = readBoundedNum("anisoRelightDiffuse", {
    fallback: 0.70,
    min: 0.0,
    max: 2.0,
    currentVal: s.aniso_relight_diffuse ?? 0.70,
    commitFocused,
  });
  s.aniso_relight_specular = readBoundedNum("anisoRelightSpecular", {
    fallback: 0.35,
    min: 0.0,
    max: 2.0,
    currentVal: s.aniso_relight_specular ?? 0.35,
    commitFocused,
  });
  s.aniso_relight_shininess = readBoundedNum("anisoRelightShininess", {
    fallback: 24.0,
    min: 1.0,
    max: 128.0,
    currentVal: s.aniso_relight_shininess ?? 24.0,
    commitFocused,
  });
  s.aniso_relight_contrast = readBoundedNum("anisoRelightContrast", {
    fallback: 1.0,
    min: 0.2,
    max: 3.0,
    currentVal: s.aniso_relight_contrast ?? 1.0,
    commitFocused,
  });

  if (typeof readFuncOverlayFromDOM === "function") {
    readFuncOverlayFromDOM(s);
  }

  p.autolevel.z_probe_enabled = document.getElementById("zProbeEnabled").checked;
  p.autolevel.z_probe_location = document.getElementById("zProbeLocation").value || "center";
  p.autolevel.z_probe_x = readBoundedNum("zProbeX", {
    fallback: 0.0,
    min: -100.0,
    max: 100.0,
    currentVal: p.autolevel.z_probe_x,
    commitFocused,
  });
  p.autolevel.z_probe_y = readBoundedNum("zProbeY", {
    fallback: 0.0,
    min: -100.0,
    max: 100.0,
    currentVal: p.autolevel.z_probe_y,
    commitFocused,
  });
  p.autolevel.z_probe_offset = readBoundedNum("zProbeOffset", {
    fallback: 0.0,
    min: 0.0,
    max: 50.0,
    currentVal: p.autolevel.z_probe_offset,
    commitFocused,
  });
  p.autolevel.z_probe_fast_feed = readBoundedNum("zProbeFastFeed", {
    fallback: 100.0,
    min: 6.0,
    max: 500.0,
    currentVal: p.autolevel.z_probe_fast_feed,
    commitFocused,
  });
  p.autolevel.z_probe_slow_feed = readBoundedNum("zProbeSlowFeed", {
    fallback: 25.0,
    min: 2.5,
    max: 200.0,
    currentVal: p.autolevel.z_probe_slow_feed,
    commitFocused,
  });
  p.autolevel.z_probe_pause_prompt = document.getElementById("zProbePausePrompt").checked;

  const checkedMode = document.querySelector('input[name="alMode"]:checked');
  if (checkedMode) p.autolevel.mode = checkedMode.value;
  p.autolevel.edge_margin = readBoundedNum("alEdgeMargin", {
    fallback: 1.5,
    min: 0.2,
    max: 15.0,
    currentVal: p.autolevel.edge_margin,
    commitFocused,
  });
  p.autolevel.probe_clearance_z = readBoundedNum("alClearanceZ", {
    fallback: 3.0,
    min: 0.501,
    max: 20.0,
    currentVal: p.autolevel.probe_clearance_z,
    commitFocused,
  });
  p.autolevel.g32_grid_points = readBoundedNum("alG32Points", {
    fallback: 5,
    min: 2,
    max: 15,
    currentVal: p.autolevel.g32_grid_points,
    commitFocused,
    integer: true,
  });
  p.autolevel.probe_rings = readBoundedNum("alProbeRings", {
    fallback: 2,
    min: 1,
    max: 5,
    currentVal: p.autolevel.probe_rings,
    commitFocused,
    integer: true,
  });
  p.autolevel.outer_ring_points = readBoundedNum("alOuterPoints", {
    fallback: 12,
    min: 4,
    max: 36,
    currentVal: p.autolevel.outer_ring_points,
    commitFocused,
    integer: true,
  });
  p.autolevel.probe_feed = readBoundedNum("alProbeFeed", {
    fallback: 60.0,
    min: 5.001,
    max: 500.0,
    currentVal: p.autolevel.probe_feed,
    commitFocused,
  });
  p.autolevel.probe_max_depth = readBoundedNum("alProbeDepth", {
    fallback: -3.0,
    min: -20.0,
    max: -0.201,
    currentVal: p.autolevel.probe_max_depth,
    commitFocused,
  });

  p.post.tool_change_mode = document.getElementById("postToolMode").value || "m6_combined";
  p.post.spindle_warmup_sec = readBoundedNum("postWarmup", {
    fallback: 0.0,
    min: 0.0,
    max: 15.0,
    currentVal: p.post.spindle_warmup_sec,
    commitFocused,
  });
  p.post.use_air_assist = document.getElementById("postAirAssist").checked;
  p.post.return_g28_at_end = document.getElementById("postReturnG28").checked;
  p.post.include_thumbnail = document.getElementById("postIncludeThumbnail").checked;
  setInputValueUnlessFocused("modalIncludeThumbnail", p.post.include_thumbnail);
}

function renderOperationsList() {
  if (typeof destroyParametricEditors === "function") {
    destroyParametricEditors();
  }
  updateAnisoExportButtonVisibility();
  const wrap = document.getElementById("operationsList");
  wrap.innerHTML = "";
  const ops = getSideOps();
  const camSide = state.camData[state.activeSide];
  const globalDir = state.project?.blank?.default_cut_direction || "normal";
  const defaultLabel = globalDir === "reverse" ? "Default (Reversed)" : "Default (Standard)";
  const globalRadial = state.project?.blank?.default_radial_direction || "inside_out";
  const defaultRadialLabel =
    globalRadial === "outside_in" ? "Default (Out → In)" : "Default (In → Out)";

  ops.forEach((op, idx) => {
    const isCollapsed = state.collapsedOps.has(op.id);
    const isChamfer = op.strategy === "chamfer_rim";
    const isParametric = op.strategy === "parametric_curve";
    const isAniso = op.strategy === "anisotropic_engrave";
    const isRadial = isRadialStrategy(op.strategy);
    if (isAniso) normalizeOpAnisoFields(op);
    const opCutDir = op.cut_direction || "default";
    const effectiveCutDir =
      op.cut_direction === "default" || !op.cut_direction ? globalDir : op.cut_direction;
    const opRadialMode = getOpRadialMode(op);
    const effectiveRadialDir = opRadialMode === "default" ? globalRadial : opRadialMode;
    const card = document.createElement("div");
    card.className = `op-card ${op.enabled ? "" : "disabled-op"} ${isCollapsed ? "collapsed" : ""}`.trim();

    const assignedTool = state.project.tools.find((t) => t.id === op.tool_id);
    const tSlot = assignedTool ? `T${assignedTool.tool_number}` : "T?";
    const stratShort = STRATEGY_LABELS[op.strategy] || op.strategy;

    const groupedToolOpts = TOOL_CATEGORIES.map((cat) => {
      const catTools = state.project.tools.filter((t) => getToolCategory(t) === cat.key);
      if (catTools.length === 0) return "";
      const opts = catTools
        .map(
          (t) =>
            `<option value="${escapeHtml(t.id)}" ${t.id === op.tool_id ? "selected" : ""}>T${t.tool_number}: ${escapeHtml(t.name)}</option>`
        )
        .join("");
      return `<optgroup label="${escapeHtml(cat.label)}">${opts}</optgroup>`;
    }).join("");

    const staleSet = state.staleOpIds[state.activeSide];
    const opEntry = camSide?.operations?.find((o) => o.op_id === op.id);
    const isOpStale = Boolean(
      camSide && op.enabled && (!opEntry || (staleSet && staleSet.has(op.id)))
    );
    const isOpCached = Boolean(camSide && op.enabled && opEntry && !isOpStale);
    const opStat = isOpCached ? opEntry.stats : null;

    let cacheBadgeHtml = "";
    const optState = state.pathOpt?.[state.activeSide];
    const optPending = Boolean(isOpCached && optState?.pending?.has(op.id));
    const optInfo = isOpCached ? optState?.optimized?.[op.id] : null;
    if (optPending) {
      cacheBadgeHtml = `<span class="op-cache-badge opt-pending" title="Background TSP optimizer is refining rapid ordering for this pass">⚡ Optimizing paths…</span>`;
    } else if (optInfo && (Number(optInfo.saved_rapid_mm) > 0.5 || Number(optInfo.saved_time_sec) > 0.05)) {
      const savedSec = Number(optInfo.saved_time_sec) || 0;
      const savedMm = Number(optInfo.saved_rapid_mm) || 0;
      const tLabel = savedSec >= 60 ? formatDuration(savedSec) : `${savedSec.toFixed(1)}s`;
      const rLabel = savedMm >= 1000 ? `${(savedMm / 1000).toFixed(2)} m` : `${Math.round(savedMm)} mm`;
      cacheBadgeHtml = `<span class="op-cache-badge opt-done" title="Background path optimizer reduced rapid travel by ${savedMm.toFixed(1)} mm (${savedSec.toFixed(1)}s) without changing cut geometry">⚡ Saved ${escapeHtml(tLabel)} / ${escapeHtml(rLabel)} rapid</span>`;
    } else if (isOpCached) {
      cacheBadgeHtml = `<span class="op-cache-badge cached" title="Pass toolpaths &amp; 3D virtual stock are cached in memory">✓ Cached</span>`;
    } else if (isOpStale) {
      cacheBadgeHtml = `<span class="op-cache-badge stale" title="Pass needs regeneration to reflect recent changes">↻ Needs Regen</span>`;
    }

    let summaryBadgeText = "";
    if (isChamfer) {
      const chIn = op.chamfer_inner !== false;
      const chOut = Boolean(op.chamfer_outer);
      const edgeTag = chIn && chOut ? "Inner+Outer" : chIn ? "Inner" : chOut ? "Outer" : "None";
      const wTag = `${fmtCompactNum(op.chamfer_width, 0.15)}mm`;
      summaryBadgeText = opStat
        ? `${tSlot} · Rim Chamfer (${edgeTag} · ${wTag}) · ${formatDuration(opStat.estimated_time_sec)}`
        : `${tSlot} · Rim Chamfer (${edgeTag} · ${wTag})`;
    } else if (isParametric) {
      const pTag =
        op.parametric_mode === "script"
          ? "Script"
          : op.parametric_coord_mode === "cartesian"
            ? "XY"
            : "Polar";
      summaryBadgeText = opStat
        ? `${tSlot} · Parametric (${pTag}) · ${formatDuration(opStat.estimated_time_sec)}`
        : `${tSlot} · Parametric (${pTag})`;
    } else if (isAniso) {
      const algoTag = op.aniso_algorithm === "streamlines" ? "Streamlines" : "Phasor";
      const regTag =
        op.aniso_region_mask === "field_only"
          ? "Field"
          : op.aniso_region_mask === "model_only"
          ? "Model"
          : op.aniso_region_mask === "rim_only"
          ? "Rim"
          : "Full";
      summaryBadgeText = opStat
        ? `${tSlot} · Aniso (${algoTag} · ${regTag}) · ${formatDuration(opStat.estimated_time_sec)}`
        : `${tSlot} · Aniso (${algoTag} · ${regTag} · ${fmtCompactNum(op.stepover, 0.08)}mm)`;
    } else {
      summaryBadgeText = opStat
        ? `${tSlot} · ${stratShort} · ${formatDuration(opStat.estimated_time_sec)}`
        : `${tSlot} · ${stratShort} · ${fmtCompactNum(op.stepover, 0.1)}mm`;
    }
    if (effectiveCutDir === "reverse") {
      summaryBadgeText += " · Rev";
    }
    if (isRadial && effectiveRadialDir === "outside_in") {
      summaryBadgeText += " · Out→In";
    }

    let statsHtml = "";
    if (opStat) {
      const overloadSegs = Number(opStat.overload_segment_count ?? opStat.overload_segments ?? 0);
      const maxEngMm = Number(opStat.max_radial_engagement_mm ?? opStat.max_engaged_mm ?? 0);
      const overloadPct = Number(opStat.overload_pct ?? 0);
      const overloadBadgeHtml =
        overloadSegs > 0 || overloadPct > 0
          ? `<span class="stat-tag overload" title="Radial engagement exceeded stepover on ${overloadSegs} segment(s)">⚠ Overload: ${overloadSegs} seg${overloadSegs === 1 ? "" : "s"}${maxEngMm > 0 ? ` (max ${maxEngMm.toFixed(2)}mm)` : ""}${overloadPct > 0 ? ` · ${overloadPct.toFixed(1)}%` : ""}</span>`
          : "";
      statsHtml = `
        <div class="op-stats-bar">
          <span class="stat-tag">⏱ ${formatDuration(opStat.estimated_time_sec)}</span>
          <span class="stat-tag">Cut ${(opStat.cut_distance_mm / 1000).toFixed(2)}m</span>
          ${
            opStat.pre_relief_passes > 0
              ? `<span class="stat-tag prerelief">⚡ ${opStat.pre_relief_passes} Smart Pre-Relief Pass${opStat.pre_relief_passes > 1 ? "es" : ""}</span>`
              : ""
          }
          ${overloadBadgeHtml}
          ${
            opStat.air_cut_saved_pct > 2
              ? `<span class="stat-tag saved">✓ ${opStat.air_cut_saved_pct}% Air-Cut Saved</span>`
              : ""
          }
          <span class="stat-tag">Vol ${opStat.volume_removed_mm3} mm³</span>
        </div>
      `;
    }

    const sideSetup = getSideSetup();
    const rimMarginVal = parseNum(state.project.blank.rim_margin, 0);
    const showOuterChamferMarginWarn = isChamfer && Boolean(op.chamfer_outer) && rimMarginVal > 1e-4;
    const showMissingRaisedRimNote =
      isChamfer && op.chamfer_inner !== false && !sideSetup.add_coin_rim;

    const hasCoinRim = Boolean(sideSetup.add_coin_rim);
    const rimWidthVal = parseNum(sideSetup.rim_width, 0);
    const bitDiam = assignedTool ? parseNum(assignedTool.diameter, 0) : 0;
    const faceRimMode = op.face_rim_mode || "single_ring";
    const singleRingNeedsFallback = bitDiam < rimWidthVal + 0.05 || rimMarginVal > 1e-4;
    const showFaceRimStepover =
      faceRimMode === "fine_stepover" ||
      (faceRimMode === "single_ring" && singleRingNeedsFallback);

    let faceFinalStepHtml = "";
    if (op.strategy === "face_top") {
      const faceFinalStepVal = op.face_final_stepover != null ? op.face_final_stepover : "";
      const faceFinalDepthVal = op.face_final_stepdown != null ? op.face_final_stepdown : "";
      const faceFinalFeedVal = op.face_final_feed_xy != null ? op.face_final_feed_xy : "";
      faceFinalStepHtml = `
        <div class="grid-3" style="margin-top:6px;">
          <label class="field" style="margin-bottom:0;">
            <span>Final Z Stepover (mm) <span class="help-tip" data-tip="Optional finer stepover (mm) for the final facing Z pass only; leave blank to use Stepover">?</span></span>
            <input type="number" class="op-face-final-stepover" min="0.005" max="15" step="0.01" placeholder="Same" value="${escapeHtml(faceFinalStepVal)}" />
          </label>
          <label class="field" style="margin-bottom:0;">
            <span>Final Z Depth (mm) <span class="help-tip" data-tip="Optional depth (mm) reserved for the final facing Z pass; remaining roughing depth is split evenly by Max Stepdown. Leave blank for uniform stepdown.">?</span></span>
            <input type="number" class="op-face-final-stepdown" min="0.005" max="10" step="0.01" placeholder="Auto" value="${escapeHtml(faceFinalDepthVal)}" />
          </label>
          <label class="field" style="margin-bottom:0;">
            <span>Final Z Feed (mm/m) <span class="help-tip" data-tip="Optional XY feedrate (mm/min) for the final facing Z pass only; leave blank to use Feed XY">?</span></span>
            <input type="number" class="op-face-final-feed" min="10" max="5000" step="10" placeholder="Same" value="${escapeHtml(faceFinalFeedVal)}" />
          </label>
        </div>
      `;
    }

    let faceRimHtml = "";
    if (op.strategy === "face_top" && hasCoinRim) {
      const rimStepVal = op.face_rim_stepover != null ? op.face_rim_stepover : "";
      let rimStatusNote = "";
      if (faceRimMode === "single_ring") {
        if (!singleRingNeedsFallback) {
          rimStatusNote = `✓ Ø${bitDiam.toFixed(2)} mm covers ${rimWidthVal.toFixed(2)} mm rim in 1 circular pass`;
        } else if (bitDiam < rimWidthVal + 0.05) {
          rimStatusNote = `Bit narrower than rim (Ø${bitDiam.toFixed(2)} mm &lt; ${rimWidthVal.toFixed(2)} mm) — auto-uses fine stepover`;
        } else {
          rimStatusNote = `Clamp Margin (${rimMarginVal.toFixed(2)} mm) active — auto-uses fine stepover`;
        }
      } else if (faceRimMode === "fine_stepover") {
        rimStatusNote = `Tightens spiral stepover over the ${rimWidthVal.toFixed(2)} mm rim band (Auto if blank).`;
      } else {
        rimStatusNote = `Uses uniform spiral stepover across the full coin face and rim.`;
      }

      faceRimHtml = `
        <div class="${showFaceRimStepover ? "grid-2" : ""}" style="margin-top:6px;">
          <label class="field" style="margin-bottom:0;">
            <span>Rim Finish Mode <span class="help-tip" data-tip="Controls how the raised coin rim top is finished during the facing pass: Single Circular Rim Pass sweeps the rim cleanly in one circular ring when the bit is wider than the rim; Fine Rim Stepover tightens stepover over the rim band; Standard Spiral uses uniform stepover.">?</span></span>
            <select class="op-face-rim-mode">
              <option value="single_ring" ${faceRimMode === "single_ring" ? "selected" : ""}>Single Circular Rim Pass (Auto)</option>
              <option value="fine_stepover" ${faceRimMode === "fine_stepover" ? "selected" : ""}>Fine Rim Stepover</option>
              <option value="standard" ${faceRimMode === "standard" ? "selected" : ""}>Standard Spiral</option>
            </select>
          </label>
          ${
            showFaceRimStepover
              ? `
          <label class="field" style="margin-bottom:0;">
            <span>Rim Stepover (mm) <span class="help-tip" data-tip="Radial stepover used in the rim band when Fine Rim Stepover is active or when Single Circular Rim Pass falls back. Leave blank for Auto.">?</span></span>
            <input type="number" class="op-face-rim-stepover" min="0.02" max="10" step="0.05" placeholder="Auto" value="${escapeHtml(rimStepVal)}" />
          </label>
          `
              : ""
          }
        </div>
        <div class="muted-note" style="margin-top:4px;">${rimStatusNote}</div>
      `;
    }

    const isDragTool = assignedTool?.tool_type === "diamond_drag";
    const isReliefSide = sideSetup.surface_mode !== "anisotropic";
    const anisoReg = op.aniso_region_mask || "all";
    const anisoSrc = op.aniso_source || "side_input";

    const anisoSpecificHtml = isAniso
      ? `
        <div class="aniso-op-box">
          <div class="aniso-op-section-title">✦ Anisotropic Engrave Settings</div>
          <label class="field">
            <span>Curve Algorithm <span class="help-tip" data-tip="Stripe Field / Phasor (Inria) generates dense parallel grating stripes aligned to the orientation field; Evenly-Spaced Streamlines integrates continuous curves along the field.">?</span></span>
            <select class="op-aniso-algo">
              <option value="stripe_phasor" ${op.aniso_algorithm !== "streamlines" ? "selected" : ""}>Stripe Field / Phasor (Inria)</option>
              <option value="streamlines" ${op.aniso_algorithm === "streamlines" ? "selected" : ""}>Evenly-Spaced Streamlines</option>
            </select>
          </label>
          <div class="grid-2">
            <label class="field">
              <span>Line Spacing (Stepover mm) <span class="help-tip" data-tip="Center-to-center spacing between adjacent micro-grooves (typically 0.05–0.12 mm for brushed-metal luster).">?</span></span>
              <input type="number" class="op-stepover" step="0.005" min="0.01" max="2.0" value="${parseNum(op.stepover, 0.08)}" />
            </label>
            <label class="field">
              <span>Engrave Depth (mm) <span class="help-tip" data-tip="Cut/scribe depth below surface. Auto-defaults to 0.03 mm for Rigid Diamond Drag, 0.50 mm for Spring-Loaded Diamond Drag, and 0.05 mm for spinning V-bit/ballnose.">?</span></span>
              <input type="number" class="op-aniso-depth" step="0.005" min="0.005" max="3.0" value="${parseNum(op.aniso_engrave_depth_mm, defaultAnisoDepthForTool(assignedTool))}" />
            </label>
            <label class="field">
              <span>Depth Modulation (mm) <span class="help-tip" data-tip="Optional extra depth modulation proportional to input luminance (0.0 for pure orientation-driven reflection).">?</span></span>
              <input type="number" class="op-aniso-depth-mod" step="0.005" min="0" max="0.5" value="${parseNum(op.aniso_depth_mod_mm, 0.0)}" />
            </label>
            <label class="field">
              <span>Endpoint Stitch Tol (mm) <span class="help-tip" data-tip="Connects nearby curve endpoints within this distance without retracting to reduce rapids.">?</span></span>
              <input type="number" class="op-aniso-stitch" step="0.01" min="0" max="2.0" value="${parseNum(op.aniso_stitch_tol_mm, 0.15)}" />
            </label>
          </div>

          <div class="aniso-op-section-title">Hybrid / Region Mask</div>
          <label class="field">
            <span>Region Mask <span class="help-tip" data-tip="Engrave the entire coin face, only the flat background field around a 3D relief, only on top of the raised 3D model, or strictly on the raised coin rim annulus.">?</span></span>
            <select class="op-aniso-region">
              <option value="all" ${anisoReg === "all" ? "selected" : ""}>All / Full Coin</option>
              <option value="field_only" ${anisoReg === "field_only" ? "selected" : ""}>Field / Background Only</option>
              <option value="model_only" ${anisoReg === "model_only" ? "selected" : ""}>Model Only</option>
              <option value="rim_only" ${anisoReg === "rim_only" ? "selected" : ""}>Rim Only</option>
            </select>
          </label>
          ${
            anisoReg === "rim_only"
              ? `
          <label class="field">
            <span>Rim Edge Clearance (mm) <span class="help-tip" data-tip="Inward safety margin from both the inner and outer rim edges so grooves stay cleanly on the rim top.">?</span></span>
            <input type="number" class="op-aniso-clearance" step="0.02" min="0" max="5.0" value="${parseNum(op.aniso_clearance_mm, 0.10)}" />
          </label>
          `
              : anisoReg !== "all"
              ? `
          <div class="grid-2">
            <label class="field">
              <span>Field Threshold <span class="help-tip" data-tip="Normalized relief height (0–1) separating flat background field from raised 3D model.">?</span></span>
              <input type="number" class="op-aniso-thresh" step="0.01" min="0" max="1" value="${parseNum(op.aniso_field_threshold, 0.08)}" />
            </label>
            <label class="field">
              <span>Edge Clearance (mm) <span class="help-tip" data-tip="Safety inset around the raised relief walls and coin rim so grooves stay crisp without hitting relief walls.">?</span></span>
              <input type="number" class="op-aniso-clearance" step="0.02" min="0" max="5.0" value="${parseNum(op.aniso_clearance_mm, 0.25)}" />
            </label>
          </div>
          `
              : ""
          }
          <label class="check-row small-check" style="margin-top:4px; margin-bottom:${op.aniso_skip_dark_bg ? "4px" : "6px"};">
            <input type="checkbox" class="op-aniso-skip-dark" ${op.aniso_skip_dark_bg ? "checked" : ""} />
            <span>Skip Dark Background (Overlay / Shape Only) <span class="help-tip" data-tip="Only engrave pixels where the active overlay or image scalar exceeds the Dark Threshold, leaving flat dark background areas completely unengraved.">?</span></span>
          </label>
          ${
            op.aniso_skip_dark_bg
              ? `
          <label class="field" style="margin-bottom:6px;">
            <span>Dark Background Threshold <span class="help-tip" data-tip="Minimum brightness/scalar (0.00–1.00) required to engrave. Pixels at or below this threshold stay smooth unengraved metal.">?</span></span>
            <input type="number" class="op-aniso-dark-thresh" step="0.02" min="0" max="1" value="${parseNum(op.aniso_dark_threshold, 0.12)}" />
          </label>
          `
              : ""
          }
          ${
            isReliefSide
              ? `
          <label class="check-row small-check" style="margin-top:2px; margin-bottom:6px;">
            <input type="checkbox" class="op-aniso-drape" ${op.aniso_drape_on_relief !== false ? "checked" : ""} />
            <span>Drape grooves onto 3D Relief surface <span class="help-tip" data-tip="Projects Z along the 3D relief heightmap instead of engraving at a constant flat Z.">?</span></span>
          </label>
          `
              : ""
          }

          <div class="aniso-op-section-title">Orientation Source</div>
          <label class="field">
            <span>Orientation Source <span class="help-tip" data-tip="Use the side's main design input, a built-in procedural guilloché/sunburst pattern, or upload a separate image just for this anisotropic pass.">?</span></span>
            <select class="op-aniso-source">
              <option value="side_input" ${anisoSrc === "side_input" ? "selected" : ""}>Use Side Input</option>
              <option value="preset" ${anisoSrc === "preset" ? "selected" : ""}>Procedural Preset</option>
              <option value="image" ${anisoSrc === "image" ? "selected" : ""}>Separate Image</option>
            </select>
          </label>
          ${
            anisoSrc === "preset"
              ? `
          <div class="grid-2">
            <label class="field" style="margin-bottom:0;">
              <span>Preset Pattern</span>
              <select class="op-aniso-preset">
                <option value="sunburst" ${op.aniso_preset === "sunburst" ? "selected" : ""}>Sunburst</option>
                <option value="concentric" ${op.aniso_preset === "concentric" ? "selected" : ""}>Concentric</option>
                <option value="swirl" ${op.aniso_preset === "swirl" ? "selected" : ""}>Swirl</option>
                <option value="wave" ${op.aniso_preset === "wave" ? "selected" : ""}>Wave</option>
                <option value="checker" ${op.aniso_preset === "checker" ? "selected" : ""}>Checker</option>
                <option value="guilloche" ${op.aniso_preset === "guilloche" ? "selected" : ""}>Guilloché</option>
              </select>
            </label>
            <label class="field" style="margin-bottom:0;">
              <span>Frequency</span>
              <input type="number" class="op-aniso-preset-freq" step="0.5" min="0.5" max="40" value="${parseNum(op.aniso_preset_freq, 6.0)}" />
            </label>
          </div>
          `
              : anisoSrc === "image"
              ? `
          <div class="aniso-img-row">
            <input type="file" class="op-aniso-img-input" accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,image/*" hidden />
            <span class="aniso-img-name" title="${escapeHtml(op.aniso_image_filename || "No image uploaded")}">${escapeHtml(op.aniso_image_filename || "No separate image loaded")}</span>
            <button type="button" class="btn btn-secondary btn-xs op-aniso-img-btn">📂 Upload Image</button>
          </div>
          <div class="grid-2">
            <label class="field" style="margin-bottom:0;">
              <span>Mapping Override</span>
              <select class="op-aniso-map-override">
                <option value="" ${!op.aniso_mapping_mode ? "selected" : ""}>Inherit Side</option>
                <option value="brightness" ${op.aniso_mapping_mode === "brightness" ? "selected" : ""}>Brightness → Shading</option>
                <option value="direct_angle" ${op.aniso_mapping_mode === "direct_angle" ? "selected" : ""}>Direct Angle</option>
                <option value="contour_flow" ${op.aniso_mapping_mode === "contour_flow" ? "selected" : ""}>Edge / Contour Flow</option>
                <option value="two_image_flip" ${op.aniso_mapping_mode === "two_image_flip" ? "selected" : ""}>Two-Image Flip (A ↔ B)</option>
              </select>
            </label>
            <label class="field" style="margin-bottom:0;">
              <span>Light Az Override (°)</span>
              <input type="number" class="op-aniso-az-override" step="1" min="0" max="360" placeholder="Inherit" value="${op.aniso_light_azimuth_deg != null ? escapeHtml(op.aniso_light_azimuth_deg) : ""}" />
            </label>
          </div>
          `
              : ""
          }
        </div>
      `
      : "";

    const strategySpecificHtml = isAniso
      ? anisoSpecificHtml
      : isParametric
      ? (typeof buildParametricOpHtml === "function" ? buildParametricOpHtml(op) : "")
      : isChamfer
      ? `
        <div class="chamfer-config-box">
          <div class="chamfer-edge-row">
            <label class="check-row" style="margin-top:0;">
              <input type="checkbox" class="op-chamfer-inner" ${op.chamfer_inner !== false ? "checked" : ""} />
              <span>Inner Rim Edge</span>
            </label>
            <label class="check-row" style="margin-top:0;">
              <input type="checkbox" class="op-chamfer-outer" ${op.chamfer_outer ? "checked" : ""} />
              <span>Outer Rim Edge</span>
            </label>
          </div>
          <div class="grid-2">
            <label class="field" style="margin-bottom:0;">
              <span>Bevel Width (mm) <span class="help-tip" data-tip="Horizontal width of the chamfer bevel cut along the top edge of the rim.">?</span></span>
              <input type="number" class="op-chamfer-width" step="0.001" min="0.01" max="2.0" value="${parseNum(op.chamfer_width, 0.15)}" />
            </label>
            <label class="field" style="margin-bottom:0;">
              <span>Tip Offset (mm) <span class="help-tip" data-tip="Shifts the tool slightly past its flat tip so cutting happens cleanly on the angled flute.">?</span></span>
              <input type="number" class="op-chamfer-tip-off" step="0.001" min="0" max="1.0" value="${parseNum(op.chamfer_tip_offset, 0.08)}" />
            </label>
          </div>
          ${
            showOuterChamferMarginWarn
              ? `
            <div class="chamfer-margin-warn">
              <span>⚠ Outer rim chamfer overhangs the <strong>Ø${state.project.blank.diameter.toFixed(1)} mm</strong> coin perimeter (Clamp Margin <code>${rimMarginVal.toFixed(2)} mm</code>) — top clamps must clear the outer edge.</span>
              <button type="button" class="btn btn-ghost btn-xs op-zero-margin-btn">Set Margin = 0</button>
            </div>
          `
              : ""
          }
          ${
            showMissingRaisedRimNote
              ? `<div class="muted-note" style="margin:2px 0 0 0;">Note: Raised protective coin rim is currently disabled on this side, so Inner Rim Edge will be skipped unless enabled in Blank &amp; Model.</div>`
              : ""
          }
        </div>

        <div class="grid-2">
          <label class="field">
            <span>Max Stepdown (mm) <span class="help-tip" data-tip="Maximum axial Z depth cut per circular chamfer pass.">?</span></span>
            <input type="number" class="op-stepdown" step="0.001" min="0.005" value="${op.max_stepdown}" />
          </label>
          <label class="field">
            <span>Leave Z / XY (mm) <span class="help-tip" data-tip="Optional clearance stock left uncut on the rim chamfer bevel (0 for final finish bevel).">?</span></span>
            <input type="number" class="op-leavez" step="0.001" min="0" value="${op.stock_to_leave_z}" />
          </label>
        </div>
      `
      : `
        <div class="grid-3">
          <label class="field">
            <span>Stepover (mm) <span class="help-tip" data-tip="Lateral distance between adjacent toolpath passes. Smaller stepover gives a smoother surface finish.">?</span></span>
            <input type="number" class="op-stepover" step="0.001" min="0.005" value="${op.stepover}" />
          </label>
          <label class="field">
            <span>Max Stepdown (mm) <span class="help-tip" data-tip="Maximum axial Z depth the tool cuts in one pass. Smart Multi-Depth adds localized pre-relief passes wherever remaining stock exceeds this depth.">?</span></span>
            <input type="number" class="op-stepdown" step="0.001" min="0.005" value="${op.max_stepdown}" />
          </label>
          ${
            op.strategy === "face_top"
              ? `
            <label class="field">
              <span>Face Skim (mm) <span class="help-tip" data-tip="Total depth skimmed off Z=0 across the coin blank (synced with Face Skim Depth in Blank &amp; Model tab).">?</span></span>
              <input type="number" class="op-facedepth" step="0.001" min="0" max="5" value="${getSideSetup().face_depth ?? 0}" />
            </label>
          `
              : `
            <label class="field">
              <span>Leave Z / XY (mm) <span class="help-tip" data-tip="Material left uncut for later finishing passes to clean up (typically 0.05–0.10 mm for roughing, 0 for finishing).">?</span></span>
              <input type="number" class="op-leavez" step="0.01" min="0" value="${op.stock_to_leave_z}" />
            </label>
          `
          }
        </div>

        <div class="rest-box">
          ${
            op.strategy !== "face_top"
              ? `
          <label class="check-row" style="margin-top:0;">
            <input type="checkbox" class="op-rest" ${op.rest_machining ? "checked" : ""} />
            <span><strong>Track Prior Virtual Stock</strong> (no air-cutting) <span class="help-tip" data-tip="Skips areas already cleared by prior tools and rapids down directly to remaining stock instead of air-cutting from Z=0.">?</span></span>
          </label>
          `
              : ""
          }
          ${
            op.strategy === "face_top"
              ? `
            <div class="muted-note" style="margin-top:0;">
              ${
                (state.project.blank.rim_margin || 0) <= 1e-4
                  ? `Faces <strong>full Ø${state.project.blank.diameter.toFixed(1)} mm</strong> coin top (including rim) flat to <code>Z = -${(getSideSetup().face_depth || 0).toFixed(2)} mm</code>.`
                  : `Stops inside Clamp Margin (<code>${state.project.blank.rim_margin.toFixed(2)} mm</code> inset). Set Clamp Margin = 0 to face outer rim too.`
              }
            </div>
            ${faceFinalStepHtml}
            ${faceRimHtml}
          `
              : op.strategy !== "waterline_rough"
              ? `
            <label class="check-row small-check">
              <input type="checkbox" class="op-smartmd" ${op.smart_multi_depth ? "checked" : ""} />
              <span><strong>Smart Multi-Depth:</strong> pre-relieve ONLY crevices &gt; Max Stepdown <span class="help-tip" data-tip="Generates localized progressive stepdown passes inside narrow crevices that larger roughing bits couldn't reach, without re-cutting open areas.">?</span></span>
            </label>
            <div class="row-between" style="margin-top:4px;">
              <label class="check-row small-check" style="margin:0;">
                <input type="checkbox" class="op-skipfin" ${op.skip_finished_areas || op.strategy === "rest_detail" ? "checked" : ""} ${op.strategy === "rest_detail" ? "disabled" : ""} />
                <span>Skip already-finished surfaces <span class="help-tip" data-tip="Skips open areas where the previous tool already came within the Rest Threshold (mm) of the final target surface.">?</span></span>
              </label>
              <input type="number" class="op-thresh" step="0.001" min="0.001" value="${op.rest_threshold}" style="width:70px;" title="Rest stock threshold (mm)" />
            </div>
          `
              : ""
          }
          ${
            ["spiral_finish", "raster_finish", "rest_detail", "waterline_rough"].includes(op.strategy)
              ? `
            <label class="check-row small-check">
              <input type="checkbox" class="op-finish-unreachable" ${op.finish_unreachable_regions !== false ? "checked" : ""} />
              <span>Auto-finish areas later bits can't reach <span class="help-tip" data-tip="Overrides Leave XY/Z to 0 and tightens stepover locally in rim corners / steep walls that later passes (like a 60° V-bit) cannot reach without gouging.">?</span></span>
            </label>
          `
              : ""
          }
          ${
            ["spiral_finish", "raster_finish", "rest_detail"].includes(op.strategy) &&
            (assignedTool?.tool_type === "v_engrave" || assignedTool?.tool_type === "tapered_ball") &&
            Boolean(getSideSetup().add_coin_rim)
              ? `
            <label class="check-row small-check">
              <input type="checkbox" class="op-chamfer-rim-to-edge" ${op.chamfer_rim_to_edge ? "checked" : ""} />
              <span>Draft/chamfer inner rim to edge <span class="help-tip" data-tip="Progressively steps down along the inner rim wall at the V-bit's angle as a first step, allowing this finishing pass to reach all the way to the rim edge.">?</span></span>
            </label>
          `
              : ""
          }
        </div>
      `;

    const areaMaskEnabled = Boolean(op.area_mask_enabled);
    const areaMaskMode = op.area_mask_mode === "cartesian" ? "cartesian" : "polar";
    const areaMaskAdvOpen = Boolean(state.expandedAreaMaskOps?.has?.(op.id));
    const areaMaskDraggingThis = Boolean(state.areaDragSelect && state.areaDragSelect.opId === op.id);
    const areaMaskRadialDir = resolveOpRadialDirection(op);
    const rMinVal = op.area_mask_r_min != null ? op.area_mask_r_min : "";
    const rMaxVal = op.area_mask_r_max != null ? op.area_mask_r_max : "";
    const angMinVal = op.area_mask_angle_min_deg != null ? op.area_mask_angle_min_deg : "";
    const angMaxVal = op.area_mask_angle_max_deg != null ? op.area_mask_angle_max_deg : "";
    const xMinVal = op.area_mask_x_min != null ? op.area_mask_x_min : "";
    const xMaxVal = op.area_mask_x_max != null ? op.area_mask_x_max : "";
    const yMinVal = op.area_mask_y_min != null ? op.area_mask_y_min : "";
    const yMaxVal = op.area_mask_y_max != null ? op.area_mask_y_max : "";

    const primaryRadiusHtml =
      areaMaskRadialDir === "outside_in"
        ? `
          <label class="area-mask-inline-field">
            <span>Max R (mm)</span>
            <input type="number" class="op-area-r-max" min="0" max="100" step="0.01" placeholder="Edge" value="${escapeHtml(rMaxVal)}" />
          </label>
        `
        : `
          <label class="area-mask-inline-field">
            <span>Min R (mm)</span>
            <input type="number" class="op-area-r-min" min="0" max="100" step="0.01" placeholder="0" value="${escapeHtml(rMinVal)}" />
          </label>
        `;

    const areaMaskBodyHtml =
      areaMaskMode === "cartesian"
        ? `
            <div class="area-mask-grid">
              <label class="field">
                <span>Min X (mm)</span>
                <input type="number" class="op-area-x-min" min="-100" max="100" step="0.25" placeholder="-R" value="${escapeHtml(xMinVal)}" />
              </label>
              <label class="field">
                <span>Max X (mm)</span>
                <input type="number" class="op-area-x-max" min="-100" max="100" step="0.25" placeholder="+R" value="${escapeHtml(xMaxVal)}" />
              </label>
              <label class="field">
                <span>Min Y (mm)</span>
                <input type="number" class="op-area-y-min" min="-100" max="100" step="0.25" placeholder="-R" value="${escapeHtml(yMinVal)}" />
              </label>
              <label class="field">
                <span>Max Y (mm)</span>
                <input type="number" class="op-area-y-max" min="-100" max="100" step="0.25" placeholder="+R" value="${escapeHtml(yMaxVal)}" />
              </label>
            </div>
          `
        : areaMaskAdvOpen
          ? `
            <div class="area-mask-toolbar">
              <span class="area-mask-mode-hint">${areaMaskRadialDir === "outside_in" ? "Outside → Inside" : "Inside → Outside"}</span>
              <div class="area-mask-toolbar-btns">
                <button type="button" class="btn btn-ghost btn-xs op-area-adv-btn">Advanced ▴</button>
              </div>
            </div>
            <div class="area-mask-grid">
              <label class="field">
                <span>Min R (mm)</span>
                <input type="number" class="op-area-r-min" min="0" max="100" step="0.25" placeholder="0" value="${escapeHtml(rMinVal)}" />
              </label>
              <label class="field">
                <span>Max R (mm)</span>
                <input type="number" class="op-area-r-max" min="0" max="100" step="0.25" placeholder="Edge" value="${escapeHtml(rMaxVal)}" />
              </label>
              <label class="field">
                <span>Min Angle (°)</span>
                <input type="number" class="op-area-ang-min" min="0" max="360" step="5" placeholder="0°" value="${escapeHtml(angMinVal)}" />
              </label>
              <label class="field">
                <span>Max Angle (°)</span>
                <input type="number" class="op-area-ang-max" min="0" max="360" step="5" placeholder="360°" value="${escapeHtml(angMaxVal)}" />
              </label>
            </div>
          `
          : `
            <div class="area-mask-inline-row">
              ${primaryRadiusHtml}
              <div class="area-mask-toolbar-btns">
                <button type="button" class="btn btn-ghost btn-xs op-area-adv-btn">Advanced ▾</button>
              </div>
            </div>
          `;

    const areaMaskHtml = `
      <div class="area-mask-box${areaMaskEnabled ? " active" : ""}">
        <div class="area-mask-header">
          <label class="check-row small-check" style="margin:0;">
            <input type="checkbox" class="op-area-mask-toggle" ${areaMaskEnabled ? "checked" : ""} />
            <span>Area Mask (Resume / Subset) <span class="help-tip" data-tip="Restricts this pass to a Polar (R/θ) or Cartesian (X/Y) region to resume an interrupted job or re-cut one area.">?</span></span>
          </label>
        </div>
        ${
          areaMaskEnabled
            ? `
            <div class="area-mask-controls-row">
              <select class="op-area-mode" aria-label="Area mask coordinate mode">
                <option value="polar" ${areaMaskMode === "polar" ? "selected" : ""}>Polar (R / θ)</option>
                <option value="cartesian" ${areaMaskMode === "cartesian" ? "selected" : ""}>Cartesian (X / Y)</option>
              </select>
              <div class="area-mask-toolbar-btns">
                <button type="button" class="btn btn-ghost btn-xs op-area-drag-btn${areaMaskDraggingThis ? " active" : ""}" title="Switch to top-down view and drag on the coin to select the masked region">⬚ Drag Select</button>
                <button type="button" class="btn btn-ghost btn-xs op-area-clear-btn" title="Clear active mode area mask bounds">Clear</button>
              </div>
            </div>
            ${areaMaskBodyHtml}
          `
            : ""
        }
      </div>
    `;

    card.innerHTML = `
      <div class="op-top">
        <div class="op-header-left">
          <button type="button" class="collapse-chevron op-collapse" title="${isCollapsed ? "Expand operation" : "Collapse operation"}">${isCollapsed ? "▸" : "▾"}</button>
          <input type="checkbox" class="op-enable" ${op.enabled ? "checked" : ""} title="Enable pass" />
          ${
            isCollapsed
              ? `<button type="button" class="op-collapsed-summary" title="Expand ${escapeHtml(op.name)}">
                   <span class="op-collapsed-name">${escapeHtml(op.name)}</span>
                   <span class="op-summary-badge">${escapeHtml(summaryBadgeText)}</span>
                 </button>`
              : `<input type="text" class="op-title-input" value="${escapeHtml(op.name)}" />`
          }
        </div>
        ${cacheBadgeHtml}
        <div class="op-actions">
          ${isAniso ? `<button type="button" class="btn btn-ghost btn-xs op-export-aniso-svg" title="Export 1:1 mm continuous-polyline SVG for this anisotropic operation">⬇ SVG</button>` : ""}
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-regen" title="Regenerate this pass (and any uncomputed passes above it)">↻</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-dup" title="Duplicate operation">⧉</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-up" title="Move Up" ${idx === 0 ? "disabled" : ""}>↑</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-down" title="Move Down" ${idx === ops.length - 1 ? "disabled" : ""}>↓</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-del" title="Remove Pass">✕</button>
        </div>
      </div>

      <div class="op-body">
        <div class="grid-2">
          <div class="field">
            <span class="label-row">
              <span>Cutting Tool <span class="help-tip" data-tip="Selects a 1/8&quot; shank tool from your Tool Library and loads its feeds &amp; speeds for your current blank material.">?</span></span>
              <button type="button" class="btn btn-ghost btn-xs op-preset-btn" title="Reload RPM, feeds, stepdown &amp; stepover from this tool's preset for the current blank material">↺ Preset</button>
            </span>
            <select class="op-tool">${groupedToolOpts}</select>
          </div>
          <label class="field">
            <span>Strategy <span class="help-tip" data-tip="Toolpath pattern: Flat Facing levels the blank top; Waterline Z-Roughing clears bulk stock in layers; Archimedean Spiral and Circular Raster finish 3D surfaces; Rest-Only Micro-Engraving cleans fine details; Rim Chamfer bevels the inner/outer rim edges.">?</span></span>
            <select class="op-strategy">
              <option value="face_top" ${op.strategy === "face_top" ? "selected" : ""}>Flat Facing Pass (Skim Top)</option>
              <option value="waterline_rough" ${op.strategy === "waterline_rough" ? "selected" : ""}>Waterline Z-Roughing</option>
              <option value="spiral_finish" ${op.strategy === "spiral_finish" ? "selected" : ""}>Archimedean Spiral Finish</option>
              <option value="raster_finish" ${op.strategy === "raster_finish" ? "selected" : ""}>Circular Raster Finish</option>
              <option value="rest_detail" ${op.strategy === "rest_detail" ? "selected" : ""}>Rest-Only Micro-Engraving</option>
              <option value="rim_engrave" ${op.strategy === "rim_engrave" ? "selected" : ""}>Rim Engrave (Text / Pattern)</option>
              <option value="chamfer_rim" ${op.strategy === "chamfer_rim" ? "selected" : ""}>Rim Chamfer (Inner / Outer)</option>
              <option value="parametric_curve" ${op.strategy === "parametric_curve" ? "selected" : ""}>Parametric Curve (f(t))</option>
              <option value="anisotropic_engrave" ${op.strategy === "anisotropic_engrave" ? "selected" : ""}>✦ Anisotropic Engrave</option>
            </select>
          </label>
        </div>

        <div class="grid-2">
          <label class="field"${isRadial ? "" : ' style="grid-column: span 2;"'}>
            <span>Cutting Direction <span class="help-tip" data-tip="XY cutting traversal direction for this pass. Reversed flips CW↔CCW contour, spiral, and chamfer orbits plus raster sweep while keeping top-down Z stepdowns. Default inherits from ⚙ Machine &amp; Global Settings.">?</span></span>
            <select class="op-cut-dir">
              <option value="default" ${opCutDir === "default" ? "selected" : ""}>${defaultLabel}</option>
              <option value="normal" ${opCutDir === "normal" ? "selected" : ""}>Standard (CCW / Climb)</option>
              <option value="reverse" ${opCutDir === "reverse" ? "selected" : ""}>Reversed (CW / Conventional)</option>
            </select>
          </label>
          ${
            isRadial
              ? `
          <label class="field">
            <span>Radial Order <span class="help-tip" data-tip="Radial progression from center ↔ edge for Flat Facing, Archimedean Spiral &amp; Rim Chamfer passes: Inside → Outside spirals from coin center to rim (and chamfers inner rim before outer rim); Outside → Inside starts at the outer edge and works inward. Default inherits from ⚙ Machine &amp; Global Settings.">?</span></span>
            <select class="op-radial-dir">
              <option value="default" ${opRadialMode === "default" ? "selected" : ""}>${defaultRadialLabel}</option>
              <option value="inside_out" ${opRadialMode === "inside_out" ? "selected" : ""}>Inside → Outside</option>
              <option value="outside_in" ${opRadialMode === "outside_in" ? "selected" : ""}>Outside → Inside</option>
            </select>
          </label>
          `
              : ""
          }
        </div>

        ${strategySpecificHtml}

        ${areaMaskHtml}

        <div class="grid-3">
          <label class="field">
            <span>${isDragTool ? 'Spindle RPM <span class="rpm-disabled-note">(OFF / M5)</span>' : 'Spindle RPM <span class="help-tip" data-tip="Spindle rotation speed in RPM (up to ~12,000–13,000 RPM on Makera Z1).">?</span>'}</span>
            <input type="number" class="op-rpm${isDragTool ? " op-rpm-disabled" : ""}" step="500" min="${isDragTool ? "0" : "1000"}" max="30000" value="${isDragTool ? 0 : op.rpm}" ${isDragTool ? 'disabled title="0 (Spindle OFF / M5) — Diamond Drag bits run with spindle OFF"' : ""} />
          </label>
          <label class="field">
            <span>Feed XY (mm/m) <span class="help-tip" data-tip="Horizontal cutting feedrate in mm/min.">?</span></span>
            <input type="number" class="op-feedxy" step="25" min="5" value="${op.feed_xy}" />
          </label>
          <label class="field">
            <span>Plunge F (mm/m) <span class="help-tip" data-tip="Vertical Z plunge feedrate in mm/min when entering metal.">?</span></span>
            <input type="number" class="op-feedz" step="10" min="2" value="${op.feed_z}" />
          </label>
        </div>
        ${statsHtml}
      </div>
    `;

    const toggleCollapse = () => {
      const willCollapse = !state.collapsedOps.has(op.id);
      if (willCollapse) state.collapsedOps.add(op.id);
      else state.collapsedOps.delete(op.id);
      if (isOpsSynced()) {
        const oppPrefix = state.activeSide === "obverse" ? "rev" : "obv";
        const oppId = `${oppPrefix}_${stripOpSidePrefix(op.id)}`;
        if (willCollapse) state.collapsedOps.add(oppId);
        else state.collapsedOps.delete(oppId);
      }
      renderOperationsList();
    };

    card.querySelector(".op-collapse").addEventListener("click", toggleCollapse);
    const collapsedSummaryBtn = card.querySelector(".op-collapsed-summary");
    if (collapsedSummaryBtn) {
      collapsedSummaryBtn.addEventListener("click", toggleCollapse);
    }
    const anisoSvgBtn = card.querySelector(".op-export-aniso-svg");
    if (anisoSvgBtn) {
      anisoSvgBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await exportAnisotropicSvgAction({ opId: op.id, includeOutline: true });
      });
    }

    card.querySelector(".op-enable").addEventListener("change", async (e) => {
      op.enabled = e.target.checked;
      if (op.strategy === "face_top") {
        const s = getSideSetup();
        let nextDepth = s.face_depth || 0.0;
        if (op.enabled && nextDepth <= 1e-4) {
          nextDepth = 0.15;
        } else if (!op.enabled && nextDepth > 1e-4) {
          nextDepth = 0.0;
        }
        state.savedCommonBeforeLink = null;
        if (isCommonSynced()) {
          state.project.obverse.face_depth = nextDepth;
          state.project.reverse.face_depth = nextDepth;
          syncFacingPassForSide("obverse", nextDepth);
          syncFacingPassForSide("reverse", nextDepth);
          clearAllCamData();
        } else {
          s.face_depth = nextDepth;
          syncFacingPassForSide(state.activeSide, nextDepth);
          clearSideCamData(state.activeSide);
        }
        syncActiveOpsToOppositeIfLinked();
        document.getElementById("faceDepth").value = nextDepth;
        updateCommonLinkUI();
        updateZStackSummary();
        updateHudSummary();
        state.activeStage = "target";
        renderStagePills();
        renderOperationsList();
        await refreshReliefPreview();
        rebuildToolpathLines();
        syncProjectToServer();
        return;
      } else if (op.strategy === "chamfer_rim") {
        if (op.enabled && !op.chamfer_inner && !op.chamfer_outer) {
          op.chamfer_inner = true;
        }
        state.savedCommonBeforeLink = null;
        syncLinkedChamferFromOp(op);
      }
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      syncCommonChamferInputsFromOps();
      renderOperationsList();
      rebuildParametricPreviewLines();
      updateAnisoViewportBarUI();
      if (op.strategy === "anisotropic_engrave") {
        scheduleAnisotropicFieldRefresh(60);
      }
      syncProjectToServer();
    });

    const syncRenamedOpInCamStats = () => {
      const curEntry = state.camData[state.activeSide]?.operations?.find((o) => o.op_id === op.id);
      if (curEntry?.stats) curEntry.stats.operation_name = op.name;
      if (isOpsSynced()) {
        const oppSide = state.activeSide === "obverse" ? "reverse" : "obverse";
        const oppPrefix = oppSide === "obverse" ? "obv" : "rev";
        const oppId = `${oppPrefix}_${stripOpSidePrefix(op.id)}`;
        const oppEntry = state.camData[oppSide]?.operations?.find((o) => o.op_id === oppId);
        if (oppEntry?.stats) oppEntry.stats.operation_name = op.name;
      }
    };

    const titleInput = card.querySelector(".op-title-input");
    if (titleInput) {
      titleInput.addEventListener("input", (e) => {
        const trimmed = e.target.value.trim();
        if (trimmed) {
          op.name = trimmed;
        }
        syncActiveOpsToOppositeIfLinked();
        syncRenamedOpInCamStats();
      });
      titleInput.addEventListener("change", (e) => {
        const trimmed = e.target.value.trim();
        if (trimmed) {
          op.name = trimmed;
        }
        e.target.value = op.name;
        syncActiveOpsToOppositeIfLinked();
        syncRenamedOpInCamStats();
        renderStagePills();
        syncProjectToServer();
      });
    }

    card.querySelector(".op-tool").addEventListener("change", (e) => {
      op.tool_id = e.target.value;
      const t = state.project.tools.find((x) => x.id === op.tool_id);
      if (t) {
        applyToolPresetToOp(op, t, state.project.blank.material_preset);
      }
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      renderOperationsList();
      syncProjectToServer();
    });

    card.querySelector(".op-preset-btn").addEventListener("click", () => {
      const t = state.project.tools.find((x) => x.id === op.tool_id);
      if (!t) return;
      const matKey = state.project.blank.material_preset;
      applyToolPresetToOp(op, t, matKey);
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      renderOperationsList();
      syncProjectToServer();
      showToast(`Loaded ${MATERIAL_LABELS[matKey] || "Tool"} preset from T${t.tool_number}`);
    });

    card.querySelector(".op-strategy").addEventListener("change", async (e) => {
      op.strategy = e.target.value;
      if (op.strategy === "rest_detail") op.skip_finished_areas = true;
      if (op.strategy === "rim_engrave") {
        op.skip_finished_areas = true;
        op.smart_multi_depth = true;
        op.stepover = 0.05;
        op.max_stepdown = 0.025;
        op.rest_threshold = 0.01;
        op.stock_to_leave_xy = 0.0;
        op.stock_to_leave_z = 0.0;
        op.rpm = 9000;
        op.feed_xy = 300;
        op.feed_z = 50;
        const rimTool = findPreferredRimEngraveTool();
        if (rimTool) {
          op.tool_id = rimTool.id;
        }
      }
      if (op.strategy === "parametric_curve") {
        if (typeof normalizeParametricOpFields === "function") {
          normalizeParametricOpFields(op);
        }
        if (typeof scheduleParametricPreview === "function") {
          scheduleParametricPreview(op, { delayMs: 80, runScript: true });
        }
      }
      if (op.strategy === "anisotropic_engrave") {
        normalizeOpAnisoFields(op);
        ensureDiamondDragTools(state.project);
        const curTool = state.project.tools.find((x) => x.id === op.tool_id);
        if (!curTool || curTool.tool_type !== "diamond_drag") {
          const dragTool =
            state.project.tools.find((x) => x.id === "diamond_drag_rigid") ||
            state.project.tools.find((x) => x.tool_type === "diamond_drag");
          if (dragTool) {
            op.tool_id = dragTool.id;
            applyToolPresetToOp(op, dragTool, state.project.blank.material_preset);
          }
        }
        const finalTool = state.project.tools.find((x) => x.id === op.tool_id);
        op.aniso_engrave_depth_mm = defaultAnisoDepthForTool(finalTool);
        if (!Number.isFinite(Number(op.stepover)) || Number(op.stepover) > 0.5) {
          op.stepover = 0.08;
        }
      }
      if (op.strategy === "chamfer_rim") {
        op.chamfer_inner ??= true;
        op.chamfer_outer ??= false;
        op.chamfer_width = parseNum(op.chamfer_width, 0.15);
        op.chamfer_tip_offset = parseNum(op.chamfer_tip_offset, 0.08);
        const curTool = state.project.tools.find((x) => x.id === op.tool_id);
        if (!curTool || (getToolCategory(curTool) !== "chamfer" && curTool.tool_type !== "v_engrave")) {
          const chTool = findPreferredChamferTool();
          if (chTool) {
            op.tool_id = chTool.id;
            applyToolPresetToOp(op, chTool, state.project.blank.material_preset);
          }
        }
        syncLinkedChamferFromOp(op);
      }
      if (op.strategy === "face_top") {
        op.stock_to_leave_z = 0;
        op.stock_to_leave_xy = 0;
        op.face_rim_mode = op.face_rim_mode || "single_ring";
        op.face_rim_stepover = op.face_rim_stepover ?? null;
        op.face_final_stepover = op.face_final_stepover ?? null;
        op.face_final_stepdown = op.face_final_stepdown ?? null;
        op.face_final_feed_xy = op.face_final_feed_xy ?? null;
        const s = getSideSetup();
        if (op.enabled && (s.face_depth || 0) <= 1e-4) {
          state.savedCommonBeforeLink = null;
          if (isCommonSynced()) {
            state.project.obverse.face_depth = 0.15;
            state.project.reverse.face_depth = 0.15;
            syncFacingPassForSide("obverse", 0.15);
            syncFacingPassForSide("reverse", 0.15);
            clearAllCamData();
          } else {
            s.face_depth = 0.15;
            clearSideCamData(state.activeSide);
          }
          syncActiveOpsToOppositeIfLinked();
          document.getElementById("faceDepth").value = 0.15;
          updateCommonLinkUI();
          updateZStackSummary();
          updateHudSummary();
          state.activeStage = "target";
          renderStagePills();
          syncCommonChamferInputsFromOps();
          renderOperationsList();
          await refreshReliefPreview();
          rebuildToolpathLines();
          syncProjectToServer();
          return;
        }
      }
      if (op.strategy !== "parametric_curve" && state.parametricPreviewOpId === op.id) {
        if (typeof clearParametricPreview === "function") {
          clearParametricPreview();
        } else {
          state.parametricPreviewCurves = [];
          state.parametricPreviewOpId = null;
        }
      }
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      syncCommonChamferInputsFromOps();
      renderOperationsList();
      rebuildParametricPreviewLines();
      updateAnisoViewportBarUI();
      if (op.strategy === "anisotropic_engrave") {
        scheduleAnisotropicFieldRefresh(60);
      }
      syncProjectToServer();
    });

    card.querySelector(".op-cut-dir").addEventListener("change", (e) => {
      op.cut_direction = e.target.value;
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      renderOperationsList();
      syncProjectToServer();
    });

    const radialDirEl = card.querySelector(".op-radial-dir");
    if (radialDirEl) {
      radialDirEl.addEventListener("change", (e) => {
        op.radial_direction = e.target.value;
        op.spiral_outside_in = e.target.value === "outside_in";
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }

    const chInEl = card.querySelector(".op-chamfer-inner");
    const chOutEl = card.querySelector(".op-chamfer-outer");
    if (chInEl && chOutEl) {
      const onChamferEdgeChange = () => {
        op.chamfer_inner = chInEl.checked;
        op.chamfer_outer = chOutEl.checked;
        op.enabled = Boolean(op.chamfer_inner || op.chamfer_outer);
        state.savedCommonBeforeLink = null;
        syncLinkedChamferFromOp(op);
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        syncCommonChamferInputsFromOps();
        renderOperationsList();
        syncProjectToServer();
      };
      chInEl.addEventListener("change", onChamferEdgeChange);
      chOutEl.addEventListener("change", onChamferEdgeChange);
    }

    const chWidthEl = card.querySelector(".op-chamfer-width");
    if (chWidthEl) {
      chWidthEl.addEventListener("change", (e) => {
        op.chamfer_width = Math.max(0.02, Math.min(2.0, parseNum(e.target.value, 0.15)));
        state.savedCommonBeforeLink = null;
        syncLinkedChamferFromOp(op);
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        syncCommonChamferInputsFromOps();
        renderOperationsList();
        syncProjectToServer();
      });
    }

    const chTipOffEl = card.querySelector(".op-chamfer-tip-off");
    if (chTipOffEl) {
      chTipOffEl.addEventListener("change", (e) => {
        op.chamfer_tip_offset = Math.max(0.0, Math.min(1.0, parseNum(e.target.value, 0.08)));
        e.target.value = op.chamfer_tip_offset;
        state.savedCommonBeforeLink = null;
        syncLinkedChamferFromOp(op);
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }

    const zeroMarginBtn = card.querySelector(".op-zero-margin-btn");
    if (zeroMarginBtn) {
      zeroMarginBtn.addEventListener("click", zeroClampMarginAction);
    }

    const stp = card.querySelector(".op-stepover");
    if (stp) {
      stp.addEventListener("change", (e) => {
        op.stepover = Math.max(0.002, parseNum(e.target.value, 0.1));
        e.target.value = op.stepover;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    const std = card.querySelector(".op-stepdown");
    if (std) {
      std.addEventListener("change", (e) => {
        op.max_stepdown = Math.max(0.005, parseNum(e.target.value, 0.1));
        e.target.value = op.max_stepdown;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    const lvz = card.querySelector(".op-leavez");
    if (lvz) {
      lvz.addEventListener("change", (e) => {
        const v = Math.max(0.0, parseNum(e.target.value, 0));
        op.stock_to_leave_z = v;
        op.stock_to_leave_xy = v;
        e.target.value = v;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    const fdp = card.querySelector(".op-facedepth");
    if (fdp) {
      fdp.addEventListener("change", async (e) => {
        const v = Math.max(0.0, parseNum(e.target.value, 0));
        const s = getSideSetup();
        state.savedCommonBeforeLink = null;
        if (isCommonSynced()) {
          state.project.obverse.face_depth = v;
          state.project.reverse.face_depth = v;
          syncFacingPassForSide("obverse", v);
          syncFacingPassForSide("reverse", v);
          clearAllCamData();
        } else {
          s.face_depth = v;
          syncFacingPassForSide(state.activeSide, v);
          clearSideCamData(state.activeSide);
        }
        syncActiveOpsToOppositeIfLinked();
        document.getElementById("faceDepth").value = v;
        updateCommonLinkUI();
        updateZStackSummary();
        updateHudSummary();
        state.activeStage = "target";
        renderStagePills();
        renderOperationsList();
        await refreshReliefPreview();
        rebuildToolpathLines();
        syncProjectToServer();
      });
    }
    const faceRimModeEl = card.querySelector(".op-face-rim-mode");
    if (faceRimModeEl) {
      faceRimModeEl.addEventListener("change", (e) => {
        const val = e.target.value;
        op.face_rim_mode = ["single_ring", "fine_stepover", "standard"].includes(val)
          ? val
          : "single_ring";
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }
    const faceRimStepEl = card.querySelector(".op-face-rim-stepover");
    if (faceRimStepEl) {
      faceRimStepEl.addEventListener("change", (e) => {
        const raw = String(e.target.value ?? "").trim();
        if (raw === "") {
          op.face_rim_stepover = null;
        } else {
          const parsed = Number(raw);
          op.face_rim_stepover = Number.isFinite(parsed)
            ? Math.max(0.02, Math.min(10, parsed))
            : null;
        }
        e.target.value = op.face_rim_stepover != null ? String(op.face_rim_stepover) : "";
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }
    const faceFinalStepEl = card.querySelector(".op-face-final-stepover");
    if (faceFinalStepEl) {
      faceFinalStepEl.addEventListener("change", (e) => {
        const raw = String(e.target.value ?? "").trim();
        if (raw === "") {
          op.face_final_stepover = null;
        } else {
          const parsed = parseFloat(raw);
          op.face_final_stepover =
            Number.isFinite(parsed) && parsed > 0
              ? Math.max(0.005, Math.min(15, parsed))
              : null;
        }
        e.target.value = op.face_final_stepover != null ? String(op.face_final_stepover) : "";
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }
    const faceFinalStepdownEl = card.querySelector(".op-face-final-stepdown");
    if (faceFinalStepdownEl) {
      faceFinalStepdownEl.addEventListener("change", (e) => {
        const raw = String(e.target.value ?? "").trim();
        if (raw === "") {
          op.face_final_stepdown = null;
        } else {
          const parsed = parseFloat(raw);
          op.face_final_stepdown =
            Number.isFinite(parsed) && parsed > 0
              ? Math.max(0.005, Math.min(10, parsed))
              : null;
        }
        e.target.value = op.face_final_stepdown != null ? String(op.face_final_stepdown) : "";
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }
    const faceFinalFeedEl = card.querySelector(".op-face-final-feed");
    if (faceFinalFeedEl) {
      faceFinalFeedEl.addEventListener("change", (e) => {
        const raw = String(e.target.value ?? "").trim();
        if (raw === "") {
          op.face_final_feed_xy = null;
        } else {
          const parsed = parseFloat(raw);
          op.face_final_feed_xy =
            Number.isFinite(parsed) && parsed > 0
              ? Math.max(10, Math.min(5000, parsed))
              : null;
        }
        e.target.value = op.face_final_feed_xy != null ? String(op.face_final_feed_xy) : "";
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }
    const rst = card.querySelector(".op-rest");
    if (rst) {
      rst.addEventListener("change", (e) => {
        op.rest_machining = e.target.checked;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    const smd = card.querySelector(".op-smartmd");
    if (smd) {
      smd.addEventListener("change", (e) => {
        op.smart_multi_depth = e.target.checked;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    const skf = card.querySelector(".op-skipfin");
    if (skf) {
      skf.addEventListener("change", (e) => {
        op.skip_finished_areas = e.target.checked;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    const fur = card.querySelector(".op-finish-unreachable");
    if (fur) {
      fur.addEventListener("change", (e) => {
        op.finish_unreachable_regions = e.target.checked;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }
    const crte = card.querySelector(".op-chamfer-rim-to-edge");
    if (crte) {
      crte.addEventListener("change", (e) => {
        op.chamfer_rim_to_edge = e.target.checked;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        scheduleSyncProjectToServer();
      });
    }

    const areaMaskToggle = card.querySelector(".op-area-mask-toggle");
    if (areaMaskToggle) {
      areaMaskToggle.addEventListener("change", (e) => {
        op.area_mask_enabled = e.target.checked;
        if (op.area_mask_enabled) {
          state.activeAreaMaskOpId = op.id;
        } else {
          if (state.areaDragSelect?.opId === op.id) {
            stopAreaMaskDragSelect({ commit: false });
          }
          if (state.activeAreaMaskOpId === op.id) {
            state.activeAreaMaskOpId = null;
          }
        }
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        updateAreaMaskOverlay();
        scheduleSyncProjectToServer();
      });
    }

    const areaModeSelect = card.querySelector(".op-area-mode");
    if (areaModeSelect) {
      areaModeSelect.addEventListener("change", (e) => {
        op.area_mask_mode = e.target.value === "cartesian" ? "cartesian" : "polar";
        state.activeAreaMaskOpId = op.id;
        if (state.areaDragSelect?.opId === op.id) {
          state.areaDragSelect.mode = op.area_mask_mode;
          updateAreaSelectBannerText(op.area_mask_mode);
        }
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        updateAreaMaskOverlay();
        scheduleSyncProjectToServer();
      });
    }

    const areaDragBtn = card.querySelector(".op-area-drag-btn");
    if (areaDragBtn) {
      areaDragBtn.addEventListener("click", () => {
        if (state.areaDragSelect?.opId === op.id) {
          stopAreaMaskDragSelect({ commit: false });
        } else {
          startAreaMaskDragSelect(op.id);
        }
      });
    }

    const areaAdvBtn = card.querySelector(".op-area-adv-btn");
    if (areaAdvBtn) {
      areaAdvBtn.addEventListener("click", () => {
        if (state.expandedAreaMaskOps.has(op.id)) {
          state.expandedAreaMaskOps.delete(op.id);
        } else {
          state.expandedAreaMaskOps.add(op.id);
        }
        state.activeAreaMaskOpId = op.id;
        renderOperationsList();
        updateAreaMaskOverlay();
      });
    }

    const areaClearBtn = card.querySelector(".op-area-clear-btn");
    if (areaClearBtn) {
      areaClearBtn.addEventListener("click", () => {
        if (op.area_mask_mode === "cartesian") {
          op.area_mask_x_min = null;
          op.area_mask_x_max = null;
          op.area_mask_y_min = null;
          op.area_mask_y_max = null;
        } else {
          op.area_mask_r_min = null;
          op.area_mask_r_max = null;
          op.area_mask_angle_min_deg = null;
          op.area_mask_angle_max_deg = null;
        }
        state.activeAreaMaskOpId = op.id;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        updateAreaMaskOverlay();
        scheduleSyncProjectToServer();
      });
    }

    const parseNullableAreaNum = (raw, minVal, maxVal) => {
      const s = String(raw ?? "").trim();
      if (s === "") return null;
      const v = Number(s);
      if (!Number.isFinite(v)) return null;
      return Math.max(minVal, Math.min(maxVal, v));
    };

    const bindAreaMaskInput = (selector, field, minVal, maxVal) => {
      const el = card.querySelector(selector);
      if (!el) return;
      el.addEventListener("input", (e) => {
        op[field] = parseNullableAreaNum(e.target.value, minVal, maxVal);
        state.activeAreaMaskOpId = op.id;
        updateAreaMaskOverlay();
      });
      el.addEventListener("change", (e) => {
        const val = parseNullableAreaNum(e.target.value, minVal, maxVal);
        op[field] = val;
        e.target.value = val != null ? String(val) : "";
        state.activeAreaMaskOpId = op.id;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        updateAreaMaskOverlay();
        scheduleSyncProjectToServer();
      });
    };

    bindAreaMaskInput(".op-area-r-min", "area_mask_r_min", 0, 100);
    bindAreaMaskInput(".op-area-r-max", "area_mask_r_max", 0, 100);
    bindAreaMaskInput(".op-area-ang-min", "area_mask_angle_min_deg", 0, 360);
    bindAreaMaskInput(".op-area-ang-max", "area_mask_angle_max_deg", 0, 360);
    bindAreaMaskInput(".op-area-x-min", "area_mask_x_min", -100, 100);
    bindAreaMaskInput(".op-area-x-max", "area_mask_x_max", -100, 100);
    bindAreaMaskInput(".op-area-y-min", "area_mask_y_min", -100, 100);
    bindAreaMaskInput(".op-area-y-max", "area_mask_y_max", -100, 100);

    if (isParametric && typeof bindParametricOpCard === "function") {
      bindParametricOpCard(card, op, idx, {
        onOpChanged: ({ rerender = false } = {}) => {
          syncActiveOpsToOppositeIfLinked();
          invalidateActiveAndSyncedOpsFrom(idx);
          if (rerender) {
            renderOperationsList();
          }
          scheduleSyncProjectToServer(150);
        },
      });
    }

    if (isAniso) {
      const commitAnisoOp = ({ rerender = false, refreshField = true } = {}) => {
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        if (rerender) renderOperationsList();
        syncProjectToServer();
        if (refreshField) scheduleAnisotropicFieldRefresh(80);
      };

      const bindAnisoField = (selector, handler, opts = {}) => {
        const el = card.querySelector(selector);
        if (!el) return;
        el.addEventListener("change", (e) => {
          handler(e);
          commitAnisoOp(opts);
        });
      };

      bindAnisoField(".op-aniso-algo", (e) => {
        op.aniso_algorithm = e.target.value === "streamlines" ? "streamlines" : "stripe_phasor";
      }, { rerender: false, refreshField: false });

      bindAnisoField(".op-aniso-depth", (e) => {
        op.aniso_engrave_depth_mm = clampNum(parseNum(e.target.value, 0.03), 0.005, 3.0);
        e.target.value = op.aniso_engrave_depth_mm;
      }, { rerender: false, refreshField: false });

      bindAnisoField(".op-aniso-depth-mod", (e) => {
        op.aniso_depth_mod_mm = clampNum(parseNum(e.target.value, 0.0), 0.0, 0.5);
        e.target.value = op.aniso_depth_mod_mm;
      }, { rerender: false, refreshField: false });

      bindAnisoField(".op-aniso-stitch", (e) => {
        op.aniso_stitch_tol_mm = clampNum(parseNum(e.target.value, 0.15), 0.0, 2.0);
        e.target.value = op.aniso_stitch_tol_mm;
      }, { rerender: false, refreshField: false });

      const bindAnisoLiveNumber = (selector, onInputVal, onCommit) => {
        const el = card.querySelector(selector);
        if (!el) return;
        el.addEventListener("input", (e) => {
          const val = parseFloat(e.target.value);
          if (Number.isFinite(val)) {
            onInputVal(val);
            syncActiveOpsToOppositeIfLinked();
            invalidateActiveAndSyncedOpsFrom(idx);
            scheduleSyncProjectToServer(150);
            scheduleAnisotropicFieldRefresh(80);
          }
        });
        el.addEventListener("change", (e) => {
          onCommit(e);
          commitAnisoOp({ rerender: false, refreshField: true });
        });
      };

      bindAnisoField(".op-aniso-region", (e) => {
        const prev = op.aniso_region_mask || "all";
        op.aniso_region_mask = ["all", "field_only", "model_only", "rim_only"].includes(e.target.value)
          ? e.target.value
          : "all";
        if (
          op.aniso_region_mask === "rim_only" &&
          prev !== "rim_only" &&
          (op.aniso_clearance_mm == null || Math.abs(Number(op.aniso_clearance_mm) - 0.25) < 1e-6)
        ) {
          op.aniso_clearance_mm = 0.10;
        }
      }, { rerender: true, refreshField: true });

      bindAnisoLiveNumber(
        ".op-aniso-thresh",
        (val) => {
          op.aniso_field_threshold = clampNum(val, 0.0, 1.0);
        },
        (e) => {
          op.aniso_field_threshold = clampNum(parseNum(e.target.value, 0.08), 0.0, 1.0);
          e.target.value = op.aniso_field_threshold;
        }
      );

      bindAnisoLiveNumber(
        ".op-aniso-clearance",
        (val) => {
          op.aniso_clearance_mm = clampNum(val, 0.0, 5.0);
        },
        (e) => {
          op.aniso_clearance_mm = clampNum(parseNum(e.target.value, 0.0), 0.0, 5.0);
          e.target.value = op.aniso_clearance_mm;
        }
      );

      bindAnisoField(".op-aniso-skip-dark", (e) => {
        op.aniso_skip_dark_bg = Boolean(e.target.checked);
      }, { rerender: true, refreshField: true });

      bindAnisoLiveNumber(
        ".op-aniso-dark-thresh",
        (val) => {
          op.aniso_dark_threshold = clampNum(val, 0.0, 1.0);
        },
        (e) => {
          op.aniso_dark_threshold = clampNum(parseNum(e.target.value, 0.12), 0.0, 1.0);
          e.target.value = op.aniso_dark_threshold;
        }
      );

      bindAnisoField(".op-aniso-drape", (e) => {
        op.aniso_drape_on_relief = Boolean(e.target.checked);
      }, { rerender: false, refreshField: false });

      bindAnisoField(".op-aniso-source", (e) => {
        op.aniso_source = ["side_input", "preset", "image"].includes(e.target.value)
          ? e.target.value
          : "side_input";
      }, { rerender: true, refreshField: true });

      bindAnisoField(".op-aniso-preset", (e) => {
        op.aniso_preset = e.target.value || "sunburst";
      }, { rerender: false, refreshField: true });

      bindAnisoField(".op-aniso-preset-freq", (e) => {
        op.aniso_preset_freq = clampNum(parseNum(e.target.value, 6.0), 0.5, 40.0);
        e.target.value = op.aniso_preset_freq;
      }, { rerender: false, refreshField: true });

      bindAnisoField(".op-aniso-map-override", (e) => {
        op.aniso_mapping_mode = e.target.value ? e.target.value : null;
      }, { rerender: false, refreshField: true });

      bindAnisoField(".op-aniso-az-override", (e) => {
        const raw = String(e.target.value || "").trim();
        op.aniso_light_azimuth_deg = raw === "" ? null : clampNum(parseNum(raw, 90.0), 0.0, 360.0);
      }, { rerender: false, refreshField: true });

      const anisoImgBtn = card.querySelector(".op-aniso-img-btn");
      const anisoImgInput = card.querySelector(".op-aniso-img-input");
      if (anisoImgBtn && anisoImgInput) {
        anisoImgBtn.addEventListener("click", () => anisoImgInput.click());
        anisoImgInput.addEventListener("change", async (e) => {
          const file = e.target.files?.[0];
          if (!file) return;
          e.target.value = "";
          const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
          if (!activeBackend || typeof activeBackend.uploadAnisoImage !== "function") {
            showToast("Anisotropic image upload is not supported by active backend", "error");
            return;
          }
          try {
            const res = await activeBackend.uploadAnisoImage(state.activeSide, op.id, file);
            op.aniso_image_filename = res?.filename || file.name;
            commitAnisoOp({ rerender: true, refreshField: true });
            showToast(`Loaded anisotropic image: ${op.aniso_image_filename}`);
          } catch (err) {
            showToast(`Anisotropic image upload failed: ${err?.message || err}`, "error");
          }
        });
      }
    }

    if (op.area_mask_enabled) {
      card.addEventListener("mouseenter", () => {
        if (state.activeAreaMaskOpId !== op.id) {
          state.activeAreaMaskOpId = op.id;
          updateAreaMaskOverlay();
        }
      });
      card.addEventListener("focusin", () => {
        if (state.activeAreaMaskOpId !== op.id) {
          state.activeAreaMaskOpId = op.id;
          updateAreaMaskOverlay();
        }
      });
    }
    const thr = card.querySelector(".op-thresh");
    if (thr) {
      thr.addEventListener("change", (e) => {
        op.rest_threshold = Math.max(0.002, parseNum(e.target.value, 0.02));
        e.target.value = op.rest_threshold;
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        syncProjectToServer();
      });
    }
    card.querySelector(".op-rpm").addEventListener("change", (e) => {
      const curTool = state.project.tools.find((x) => x.id === op.tool_id);
      if (curTool && curTool.tool_type === "diamond_drag") {
        op.rpm = 0;
      } else {
        op.rpm = Math.max(1000, Math.min(30000, Math.round(parseNum(e.target.value, 12000))));
      }
      e.target.value = op.rpm;
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      renderOperationsList();
      syncProjectToServer();
    });
    card.querySelector(".op-feedxy").addEventListener("change", (e) => {
      op.feed_xy = Math.max(2, parseNum(e.target.value, 300));
      e.target.value = op.feed_xy;
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      renderOperationsList();
      syncProjectToServer();
    });
    card.querySelector(".op-feedz").addEventListener("change", (e) => {
      op.feed_z = Math.max(2, parseNum(e.target.value, 100));
      e.target.value = op.feed_z;
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      renderOperationsList();
      syncProjectToServer();
    });

    card.querySelector(".op-regen").addEventListener("click", async () => {
      if (!op.enabled) {
        op.enabled = true;
        if (op.strategy === "face_top") {
          const s = getSideSetup();
          if ((s.face_depth || 0) <= 1e-4) {
            const nextDepth = 0.15;
            state.savedCommonBeforeLink = null;
            if (isCommonSynced()) {
              state.project.obverse.face_depth = nextDepth;
              state.project.reverse.face_depth = nextDepth;
              syncFacingPassForSide("obverse", nextDepth);
              syncFacingPassForSide("reverse", nextDepth);
              clearAllCamData();
            } else {
              s.face_depth = nextDepth;
              syncFacingPassForSide(state.activeSide, nextDepth);
              clearSideCamData(state.activeSide);
            }
            document.getElementById("faceDepth").value = nextDepth;
            updateCommonLinkUI();
            updateZStackSummary();
            updateHudSummary();
            await refreshReliefPreview();
          }
        } else if (op.strategy === "chamfer_rim") {
          if (!op.chamfer_inner && !op.chamfer_outer) {
            op.chamfer_inner = true;
          }
          state.savedCommonBeforeLink = null;
          syncLinkedChamferFromOp(op);
          syncCommonChamferInputsFromOps();
        }
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        renderOperationsList();
        await syncProjectToServer();
      }
      await generateToolpathsAction({ upToOpId: op.id, forceTargetOp: true });
    });

    card.querySelector(".op-dup").addEventListener("click", () => {
      const copy = JSON.parse(JSON.stringify(op));
      copy.finish_unreachable_regions = copy.finish_unreachable_regions ?? true;
      copy.chamfer_rim_to_edge = copy.chamfer_rim_to_edge ?? false;
      copy.face_rim_mode = copy.face_rim_mode || "single_ring";
      copy.face_rim_stepover = copy.face_rim_stepover ?? null;
      copy.face_final_stepover = copy.face_final_stepover ?? null;
      copy.face_final_stepdown = copy.face_final_stepdown ?? null;
      copy.face_final_feed_xy = copy.face_final_feed_xy ?? null;
      normalizeOpAreaMaskFields(copy);
      const allOps = [
        ...(state.project.operations_obverse || []),
        ...(state.project.operations_reverse || []),
      ];
      const sidePrefix = state.activeSide === "obverse" ? "obv" : "rev";
      copy.id = generateUniqueId(`${sidePrefix}_op`, allOps);
      ops.splice(idx + 1, 0, copy);
      state.collapsedOps.delete(copy.id);
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx + 1);
      syncCommonChamferInputsFromOps();
      renderOperationsList();
      syncProjectToServer();
      showToast(`Duplicated "${copy.name}"`);
    });

    card.querySelector(".op-up").addEventListener("click", () => {
      if (idx > 0) {
        [ops[idx - 1], ops[idx]] = [ops[idx], ops[idx - 1]];
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx - 1);
        syncCommonChamferInputsFromOps();
        renderOperationsList();
        syncProjectToServer();
      }
    });
    card.querySelector(".op-down").addEventListener("click", () => {
      if (idx < ops.length - 1) {
        [ops[idx + 1], ops[idx]] = [ops[idx], ops[idx + 1]];
        syncActiveOpsToOppositeIfLinked();
        invalidateActiveAndSyncedOpsFrom(idx);
        syncCommonChamferInputsFromOps();
        renderOperationsList();
        syncProjectToServer();
      }
    });
    card.querySelector(".op-del").addEventListener("click", () => {
      state.collapsedOps.delete(op.id);
      state.expandedAreaMaskOps.delete(op.id);
      if (state.activeAreaMaskOpId === op.id) state.activeAreaMaskOpId = null;
      if (state.parametricPreviewOpId === op.id) {
        if (typeof clearParametricPreview === "function") {
          clearParametricPreview();
        } else {
          state.parametricPreviewCurves = [];
          state.parametricPreviewOpId = null;
          rebuildParametricPreviewLines();
        }
      }
      if (isOpsSynced()) {
        const oppPrefix = state.activeSide === "obverse" ? "rev" : "obv";
        state.collapsedOps.delete(`${oppPrefix}_${stripOpSidePrefix(op.id)}`);
        state.expandedAreaMaskOps.delete(`${oppPrefix}_${stripOpSidePrefix(op.id)}`);
      }
      ops.splice(idx, 1);
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(idx);
      syncCommonChamferInputsFromOps();
      renderOperationsList();
      updateAreaMaskOverlay();
      syncProjectToServer();
    });

    wrap.appendChild(card);
  });
  updateAreaMaskOverlay();
}

function createNewToolForCategory(categoryKey = "engraving") {
  if (!state.project) return;
  const maxSlot = state.project.tools.reduce((m, t) => Math.max(m, parseNum(t.tool_number, 0)), 0);
  const nextNum = Math.min(99, maxSlot + 1);

  let cfg = null;
  if (categoryKey === "end_mill") {
    cfg = {
      name: `Flat Endmill T${nextNum}`,
      tool_type: "flat",
      category: "end_mill",
      diameter: 3.175,
      tip_diameter: 0.0,
      included_angle_deg: 0.0,
      flute_length: 8.0,
      flutes: 1,
      rpm: 12000,
      feed_xy: 350,
      feed_z: 120,
      stepdown: 0.15,
      stepover: 1.2,
    };
  } else if (categoryKey === "ball_nose") {
    cfg = {
      name: `Ball-Nose Mill T${nextNum}`,
      tool_type: "ball",
      category: "ball_nose",
      diameter: 1.0,
      tip_diameter: 1.0,
      included_angle_deg: 0.0,
      flute_length: 4.0,
      flutes: 2,
      rpm: 12000,
      feed_xy: 450,
      feed_z: 180,
      stepdown: 0.12,
      stepover: 0.12,
    };
  } else if (categoryKey === "chamfer") {
    cfg = {
      name: `Chamfer Bit 90° T${nextNum}`,
      tool_type: "v_engrave",
      category: "chamfer",
      diameter: 3.175,
      tip_diameter: 0.1,
      included_angle_deg: 90.0,
      flute_length: 8.0,
      flutes: 1,
      rpm: 12000,
      feed_xy: 500,
      feed_z: 200,
      stepdown: 0.10,
      stepover: 0.08,
    };
  } else {
    cfg = {
      name: `Engraving V-Bit T${nextNum}`,
      tool_type: "v_engrave",
      category: "engraving",
      diameter: 3.175,
      tip_diameter: 0.2,
      included_angle_deg: 30.0,
      flute_length: 8.0,
      flutes: 1,
      rpm: 12000,
      feed_xy: 300,
      feed_z: 100,
      stepdown: 0.08,
      stepover: 0.05,
    };
  }

  const newTool = {
    id: generateUniqueId("tool", state.project.tools),
    name: cfg.name,
    tool_number: nextNum,
    tool_type: cfg.tool_type,
    category: cfg.category,
    diameter: cfg.diameter,
    tip_diameter: cfg.tip_diameter,
    included_angle_deg: cfg.included_angle_deg,
    flute_length: cfg.flute_length,
    flutes: cfg.flutes,
    default_rpm: cfg.rpm,
    default_feed_xy: cfg.feed_xy,
    default_feed_z: cfg.feed_z,
    default_stepdown: cfg.stepdown,
    default_stepover: cfg.stepover,
    material_presets: {
      aluminum: { rpm: cfg.rpm, feed_xy: Math.round(cfg.feed_xy * 1.15), feed_z: cfg.feed_z, stepdown: +(cfg.stepdown * 1.25).toFixed(2), stepover: cfg.stepover },
      brass: { rpm: cfg.rpm, feed_xy: cfg.feed_xy, feed_z: cfg.feed_z, stepdown: cfg.stepdown, stepover: cfg.stepover },
      copper: { rpm: cfg.rpm, feed_xy: Math.round(cfg.feed_xy * 0.9), feed_z: Math.max(40, Math.round(cfg.feed_z * 0.85)), stepdown: +(cfg.stepdown * 0.85).toFixed(2), stepover: cfg.stepover },
      silver: { rpm: cfg.rpm, feed_xy: cfg.feed_xy, feed_z: cfg.feed_z, stepdown: cfg.stepdown, stepover: cfg.stepover },
      gold: { rpm: cfg.rpm, feed_xy: cfg.feed_xy, feed_z: cfg.feed_z, stepdown: cfg.stepdown, stepover: cfg.stepover },
    },
  };

  state.project.tools.push(newTool);
  state.collapsedToolGroups.delete(cfg.category);
  state.collapsedTools.delete(newTool.id);
  renderToolLibrary();
  renderOperationsList();
  saveToolsLibrary();
  showToast(`Added "${newTool.name}"`);
}

function buildToolItemElement(t, idx, blankMat) {
  const getLiveTool = () => state.project?.tools?.find((x) => x.id === t.id) || t;
  const getLiveIdx = () => {
    const found = state.project?.tools?.findIndex((x) => x.id === t.id);
    return found !== undefined && found >= 0 ? found : idx;
  };
  const isCollapsed = state.collapsedTools.has(t.id);
  const activePresetKey = state.toolPresetTab.get(t.id) || blankMat;
  const activePreset = getToolCutPreset(t, activePresetKey);
  const geomTag = formatToolGeometryTag(t);
  const fluteLenVal = parseNum(t.flute_length, 10.0);
  const flutesVal = Math.max(1, Math.round(parseNum(t.flutes, 1)));
  const toolCat = getToolCategory(t);
  const selectedTypeVal = t.tool_type === "v_engrave" && toolCat === "chamfer" ? "chamfer" : t.tool_type;

  const div = document.createElement("div");
  div.className = `tool-item ${isCollapsed ? "collapsed" : ""}`.trim();

  const presetPillsHtml = PRESET_MAT_OPTIONS.map((m) => {
    const isAct = m.key === activePresetKey;
    const isBlank = m.key === blankMat;
    return `<button type="button" class="mat-pill ${isAct ? "active" : ""} ${isBlank ? "current-blank-mat" : ""}" data-mat="${m.key}" title="${isBlank ? `${m.label} (current coin blank material)` : `Edit ${m.label} cutting preset`}">${m.label}</button>`;
  }).join("");

  div.innerHTML = `
    <div class="tool-header">
      <button type="button" class="tool-header-toggle" title="${isCollapsed ? "Expand tool geometry &amp; material presets" : "Collapse tool card"}">
        <span class="collapse-chevron-glyph">${isCollapsed ? "▸" : "▾"}</span>
        <span class="tool-slot-pill">T${t.tool_number}</span>
        <span class="tool-header-name">${escapeHtml(t.name)}</span>
        <span class="tool-geom-tag">${escapeHtml(geomTag)}</span>
      </button>
      <div class="tool-actions">
        <button type="button" class="btn btn-ghost btn-xs icon-action-btn tl-dup" title="Duplicate tool">⧉</button>
        <button type="button" class="btn btn-ghost btn-xs icon-action-btn tl-del" title="Delete tool" ${state.project.tools.length <= 1 ? "disabled" : ""}>✕</button>
      </div>
    </div>

    <div class="tool-body">
      <div class="tool-subblock">
        <div class="tool-subblock-title">Geometry &amp; Slot</div>
        <label class="field">
          <span>Tool Name</span>
          <input type="text" class="tl-name" value="${escapeHtml(t.name)}" />
        </label>
        <div class="grid-3">
          <label class="field">
            <span>Slot T# <span class="help-tip" data-tip="Tool slot number emitted in T# M6 tool-change commands.">?</span></span>
            <input type="number" class="tl-num" min="1" max="99" value="${t.tool_number}" />
          </label>
          <label class="field">
            <span>Type <span class="help-tip" data-tip="Cutter tip profile and Tool Library category.">?</span></span>
            <select class="tl-type">
              <option value="flat" ${selectedTypeVal === "flat" ? "selected" : ""}>Flat Endmill</option>
              <option value="ball" ${selectedTypeVal === "ball" ? "selected" : ""}>Ball Nose</option>
              <option value="tapered_ball" ${selectedTypeVal === "tapered_ball" ? "selected" : ""}>Tapered Ball</option>
              <option value="v_engrave" ${selectedTypeVal === "v_engrave" ? "selected" : ""}>V-Bit / Engrave</option>
              <option value="chamfer" ${selectedTypeVal === "chamfer" ? "selected" : ""}>Chamfer Bit</option>
              <option value="diamond_drag" ${selectedTypeVal === "diamond_drag" ? "selected" : ""}>Diamond Drag Bit</option>
            </select>
          </label>
          <label class="field">
            <span>Outer Ø (mm) <span class="help-tip" data-tip="Outer cutting diameter in mm (e.g. 3.175 mm for 1/8&quot; endmills, V-bits, and chamfer bits, or ball diameter for straight ball-nose bits).">?</span></span>
            <input type="number" class="tl-diam" step="0.05" min="0.05" value="${t.diameter}" />
          </label>
        </div>
        ${
          t.tool_type === "diamond_drag"
            ? `
        <label class="check-row" style="margin-top:2px; margin-bottom:6px;">
          <input type="checkbox" class="tl-spring-loaded" ${t.spring_loaded ? "checked" : ""} />
          <span><strong>Spring-Loaded</strong> (preloaded diamond stylus; default depth 0.50 mm vs 0.03 mm rigid)</span>
        </label>
        `
            : ""
        }
        <div class="grid-2">
          <label class="field" style="margin-bottom:${t.tool_type === "v_engrave" || t.tool_type === "tapered_ball" ? "6px" : "0"};">
            <span>Flute Len (mm) <span class="help-tip" data-tip="Maximum cutting flute length in mm.">?</span></span>
            <input type="number" class="tl-flute-len" step="0.5" min="0.2" value="${fluteLenVal}" />
          </label>
          <label class="field" style="margin-bottom:${t.tool_type === "v_engrave" || t.tool_type === "tapered_ball" ? "6px" : "0"};">
            <span>Flutes <span class="help-tip" data-tip="Number of cutting flutes (1-flute is standard on Makera metal bits for clean chip evacuation).">?</span></span>
            <input type="number" class="tl-flutes" step="1" min="1" max="8" value="${flutesVal}" />
          </label>
        </div>
        ${
          t.tool_type === "v_engrave" || t.tool_type === "tapered_ball"
            ? `
          <div class="grid-2">
            <label class="field" style="margin-bottom:0;">
              <span>Tip Ø (mm) <span class="help-tip" data-tip="${t.tool_type === "v_engrave" ? "Flat tip width at the point of the V-bit / chamfer bit (e.g. 0.10–0.20 mm)." : "Spherical ball tip diameter of the tapered ball-nose bit (2 × tip radius)."}">?</span></span>
              <input type="number" class="tl-tip" step="0.02" min="0" value="${parseNum(t.tip_diameter, 0.1)}" />
            </label>
            <label class="field" style="margin-bottom:0;">
              <span>Angle (°) <span class="help-tip" data-tip="Full included cone angle between opposite flutes (e.g. 90° for a 45° chamfer bit, 30° for fine engraving).">?</span></span>
              <input type="number" class="tl-ang" step="1" min="1" max="160" value="${parseNum(t.included_angle_deg, 30)}" />
            </label>
          </div>
        `
            : ""
        }
      </div>

      <div class="tool-subblock tool-presets-block">
        <div class="row-between">
          <span class="tool-subblock-title" style="margin:0;">
            Default Feeds &amp; Speeds
            <span class="help-tip" data-tip="Per-material cutting presets saved globally with this tool. Assigned passes auto-load the preset matching your coin blank material.">?</span>
          </span>
          <button type="button" class="btn btn-ghost btn-xs op-preset-btn tl-apply-ops" title="Copy these ${MATERIAL_LABELS[activePresetKey] || "Default"} feeds &amp; speeds to operations currently using T${t.tool_number}">↻ Apply to Ops</button>
        </div>
        <div class="mat-preset-bar">${presetPillsHtml}</div>
        <div class="grid-3">
          <label class="field">
            <span>${t.tool_type === "diamond_drag" ? 'Spindle RPM <span class="rpm-disabled-note">(OFF / M5)</span>' : "Spindle RPM"}</span>
            <input type="number" class="tl-rpm${t.tool_type === "diamond_drag" ? " tl-rpm-disabled" : ""}" step="500" min="${t.tool_type === "diamond_drag" ? "0" : "1000"}" max="30000" value="${t.tool_type === "diamond_drag" ? 0 : activePreset.rpm}" ${t.tool_type === "diamond_drag" ? 'disabled title="0 (Spindle OFF / M5) — Diamond Drag bits run with spindle OFF"' : ""} />
          </label>
          <label class="field">
            <span>Feed XY (mm/m)</span>
            <input type="number" class="tl-feedxy" step="25" min="5" value="${activePreset.feed_xy}" />
          </label>
          <label class="field">
            <span>Plunge Z (mm/m)</span>
            <input type="number" class="tl-feedz" step="10" min="2" value="${activePreset.feed_z}" />
          </label>
        </div>
        <div class="grid-2">
          <label class="field" style="margin-bottom:0;">
            <span>Stepdown (mm)</span>
            <input type="number" class="tl-stepdown" step="0.02" min="0.005" value="${activePreset.stepdown}" />
          </label>
          <label class="field" style="margin-bottom:0;">
            <span>Stepover (mm)</span>
            <input type="number" class="tl-stepover" step="0.02" min="0.002" value="${activePreset.stepover}" />
          </label>
        </div>
      </div>
    </div>
  `;

  div.querySelector(".tool-header-toggle").addEventListener("click", () => {
    const cur = getLiveTool();
    if (state.collapsedTools.has(cur.id)) state.collapsedTools.delete(cur.id);
    else state.collapsedTools.add(cur.id);
    renderToolLibrary();
  });

  div.querySelector(".tl-dup").addEventListener("click", () => {
    const cur = getLiveTool();
    const liveIdx = getLiveIdx();
    const curCat = getToolCategory(cur);
    const copy = JSON.parse(JSON.stringify(cur));
    copy.id = generateUniqueId("tool", state.project.tools);
    copy.category = curCat;
    const maxNum = state.project.tools.reduce((m, x) => Math.max(m, parseNum(x.tool_number, 0)), 0);
    copy.tool_number = Math.min(99, maxNum + 1);
    const insertAt = liveIdx >= 0 ? liveIdx + 1 : state.project.tools.length;
    state.project.tools.splice(insertAt, 0, copy);
    state.collapsedToolGroups.delete(curCat);
    state.collapsedTools.delete(copy.id);
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
    showToast(`Duplicated "${copy.name}" as T${copy.tool_number}`);
  });

  div.querySelector(".tl-del").addEventListener("click", () => {
    if (state.project.tools.length <= 1) return;
    const cur = getLiveTool();
    const liveIdx = getLiveIdx();
    if (liveIdx < 0) return;
    const allOps = [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ];
    const usingOps = allOps.filter((o) => o.tool_id === cur.id);
    if (usingOps.length > 0) {
      const ok = window.confirm(
        `"${cur.name}" is currently assigned to ${usingOps.length} operation(s). Delete it and reassign those passes to another tool?`
      );
      if (!ok) return;
    }
    const firstIdxBySide = {
      obverse: getOpsForSide("obverse").findIndex((o) => o.tool_id === cur.id),
      reverse: getOpsForSide("reverse").findIndex((o) => o.tool_id === cur.id),
    };
    const delIdx = getLiveIdx();
    if (delIdx >= 0) {
      state.project.tools.splice(delIdx, 1);
    }
    state.collapsedTools.delete(cur.id);
    state.toolPresetTab.delete(cur.id);
    if (usingOps.length > 0 && state.project.tools.length > 0) {
      const fallbackTool = state.project.tools[0];
      usingOps.forEach((o) => {
        o.tool_id = fallbackTool.id;
        applyToolPresetToOp(o, fallbackTool, state.project.blank.material_preset);
      });
      state.savedOpsBeforeLink = null;
      ["obverse", "reverse"].forEach((sideName) => {
        if (firstIdxBySide[sideName] >= 0) {
          invalidateOpsFromIndex(sideName, firstIdxBySide[sideName]);
        }
      });
      updateOpsLinkUI();
    }
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
    if (usingOps.length > 0) {
      syncProjectToServer();
    }
  });

  const syncCachedToolNameInPlace = (toolObj) => {
    ["obverse", "reverse"].forEach((sideName) => {
      const camSide = state.camData[sideName];
      if (!camSide || !camSide.operations) return;
      const sideOps = getOpsForSide(sideName);
      camSide.operations.forEach((entry) => {
        const cfg = sideOps.find((o) => o.id === entry.op_id);
        if (cfg && cfg.tool_id === toolObj.id && entry.stats) {
          entry.stats.tool_name = toolObj.name;
        }
      });
    });
  };

  const nameInputEl = div.querySelector(".tl-name");
  const headerNameEl = div.querySelector(".tool-header-name");
  nameInputEl.addEventListener("input", (e) => {
    const cur = getLiveTool();
    const trimmed = e.target.value.trim();
    if (trimmed.length > 0) {
      cur.category = getToolCategory(cur);
      cur.name = trimmed;
      if (headerNameEl) headerNameEl.textContent = cur.name;
      syncCachedToolNameInPlace(cur);
      renderOperationsList();
      scheduleSaveToolsLibrary(250);
    }
  });
  nameInputEl.addEventListener("change", (e) => {
    const cur = getLiveTool();
    const trimmed = e.target.value.trim();
    if (trimmed.length > 0) {
      cur.category = getToolCategory(cur);
      cur.name = trimmed;
    }
    e.target.value = cur.name;
    if (headerNameEl) headerNameEl.textContent = cur.name;
    syncCachedToolNameInPlace(cur);
    renderOperationsList();
    saveToolsLibrary();
  });

  div.querySelector(".tl-num").addEventListener("change", (e) => {
    const cur = getLiveTool();
    cur.tool_number = Math.max(1, Math.min(99, Math.round(parseNum(e.target.value, 1))));
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
  });
  div.querySelector(".tl-type").addEventListener("change", (e) => {
    const cur = getLiveTool();
    const val = e.target.value;
    if (val === "chamfer") {
      cur.tool_type = "v_engrave";
      cur.category = "chamfer";
      if (parseNum(cur.included_angle_deg, 0) < 60) {
        cur.included_angle_deg = 90;
      }
      if (!Number.isFinite(Number(cur.tip_diameter)) || Number(cur.tip_diameter) <= 0) {
        cur.tip_diameter = 0.1;
      }
    } else if (val === "v_engrave") {
      cur.tool_type = "v_engrave";
      cur.category = "engraving";
      if (parseNum(cur.included_angle_deg, 0) <= 0) {
        cur.included_angle_deg = 30;
      }
    } else if (val === "diamond_drag") {
      cur.tool_type = "diamond_drag";
      cur.category = "engraving";
      cur.spring_loaded = Boolean(cur.spring_loaded);
      cur.default_rpm = 0;
      if (cur.material_presets && typeof cur.material_presets === "object") {
        for (const k of Object.keys(cur.material_presets)) {
          if (cur.material_presets[k]) cur.material_presets[k].rpm = 0;
        }
      }
      if (parseNum(cur.included_angle_deg, 0) <= 0) {
        cur.included_angle_deg = 120;
      }
    } else if (val === "flat") {
      cur.tool_type = "flat";
      cur.category = "end_mill";
    } else {
      cur.tool_type = val;
      cur.category = "ball_nose";
      if (val === "tapered_ball" && parseNum(cur.included_angle_deg, 0) <= 0) {
        cur.included_angle_deg = 10;
      }
    }
    state.collapsedToolGroups.delete(cur.category);
    invalidateOpsUsingTool(cur.id);
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
  });
  const springEl = div.querySelector(".tl-spring-loaded");
  if (springEl) {
    springEl.addEventListener("change", (e) => {
      const cur = getLiveTool();
      cur.spring_loaded = Boolean(e.target.checked);
      const defDepth = cur.spring_loaded ? 0.50 : 0.03;
      cur.default_stepdown = defDepth;
      invalidateOpsUsingTool(cur.id);
      renderToolLibrary();
      renderOperationsList();
      saveToolsLibrary();
    });
  }
  div.querySelector(".tl-diam").addEventListener("change", (e) => {
    const cur = getLiveTool();
    cur.diameter = Math.max(0.05, parseNum(e.target.value, 3.175));
    invalidateOpsUsingTool(cur.id);
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
  });
  div.querySelector(".tl-flute-len").addEventListener("change", (e) => {
    const cur = getLiveTool();
    cur.flute_length = Math.max(0.2, parseNum(e.target.value, 10.0));
    invalidateOpsUsingTool(cur.id);
    renderOperationsList();
    saveToolsLibrary();
  });
  div.querySelector(".tl-flutes").addEventListener("change", (e) => {
    const cur = getLiveTool();
    cur.flutes = Math.max(1, Math.min(8, Math.round(parseNum(e.target.value, 1))));
    saveToolsLibrary();
  });
  const tipEl = div.querySelector(".tl-tip");
  if (tipEl) {
    tipEl.addEventListener("change", (e) => {
      const cur = getLiveTool();
      cur.tip_diameter = Math.max(0, parseNum(e.target.value, 0));
      invalidateOpsUsingTool(cur.id);
      renderToolLibrary();
      renderOperationsList();
      saveToolsLibrary();
    });
  }
  const angEl = div.querySelector(".tl-ang");
  if (angEl) {
    angEl.addEventListener("change", (e) => {
      const cur = getLiveTool();
      cur.included_angle_deg = Math.max(1, Math.min(160, parseNum(e.target.value, 30)));
      invalidateOpsUsingTool(cur.id);
      renderToolLibrary();
      renderOperationsList();
      saveToolsLibrary();
    });
  }

  div.querySelectorAll(".mat-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const cur = getLiveTool();
      state.toolPresetTab.set(cur.id, pill.dataset.mat);
      renderToolLibrary();
    });
  });

  div.querySelector(".tl-rpm").addEventListener("change", (e) => {
    const cur = getLiveTool();
    const curPreset = getToolCutPreset(cur, activePresetKey);
    const val =
      cur.tool_type === "diamond_drag"
        ? 0
        : Math.max(1000, Math.min(30000, Math.round(parseNum(e.target.value, curPreset.rpm))));
    updateToolPresetValue(cur, activePresetKey, "rpm", val);
    saveToolsLibrary();
  });
  div.querySelector(".tl-feedxy").addEventListener("change", (e) => {
    const cur = getLiveTool();
    const curPreset = getToolCutPreset(cur, activePresetKey);
    const val = Math.max(2, parseNum(e.target.value, curPreset.feed_xy));
    updateToolPresetValue(cur, activePresetKey, "feed_xy", val);
    saveToolsLibrary();
  });
  div.querySelector(".tl-feedz").addEventListener("change", (e) => {
    const cur = getLiveTool();
    const curPreset = getToolCutPreset(cur, activePresetKey);
    const val = Math.max(2, parseNum(e.target.value, curPreset.feed_z));
    updateToolPresetValue(cur, activePresetKey, "feed_z", val);
    saveToolsLibrary();
  });
  div.querySelector(".tl-stepdown").addEventListener("change", (e) => {
    const cur = getLiveTool();
    const curPreset = getToolCutPreset(cur, activePresetKey);
    const val = Math.max(0.005, parseNum(e.target.value, curPreset.stepdown));
    updateToolPresetValue(cur, activePresetKey, "stepdown", val);
    saveToolsLibrary();
  });
  div.querySelector(".tl-stepover").addEventListener("change", (e) => {
    const cur = getLiveTool();
    const curPreset = getToolCutPreset(cur, activePresetKey);
    const val = Math.max(0.002, parseNum(e.target.value, curPreset.stepover));
    updateToolPresetValue(cur, activePresetKey, "stepover", val);
    saveToolsLibrary();
  });

  div.querySelector(".tl-apply-ops").addEventListener("click", () => {
    const cur = getLiveTool();
    const targetOps = [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ].filter((o) => o.tool_id === cur.id);
    if (targetOps.length === 0) {
      showToast(`No operations currently use T${cur.tool_number}`);
      return;
    }
    targetOps.forEach((o) => applyToolPresetToOp(o, cur, activePresetKey));
    state.savedOpsBeforeLink = null;
    invalidateOpsUsingTool(cur.id);
    updateOpsLinkUI();
    renderOperationsList();
    syncProjectToServer();
    showToast(
      `Applied ${MATERIAL_LABELS[activePresetKey] || "Default"} preset to ${targetOps.length} pass${targetOps.length > 1 ? "es" : ""}`
    );
  });

  return div;
}

function renderToolLibrary() {
  const wrap = document.getElementById("toolLibraryList");
  wrap.innerHTML = "";
  const blankMat = state.project?.blank?.material_preset || "brass";
  const tools = state.project?.tools || [];

  const grouped = new Map(TOOL_CATEGORIES.map((c) => [c.key, []]));
  tools.forEach((t, idx) => {
    const catKey = getToolCategory(t);
    grouped.get(catKey).push({ t, idx });
  });

  const anyExpandedCard = tools.some(
    (t) => !state.collapsedTools.has(t.id) && !state.collapsedToolGroups.has(getToolCategory(t))
  );
  const btnCollapseAll = document.getElementById("btnCollapseAllTools");
  if (btnCollapseAll) {
    btnCollapseAll.title = anyExpandedCard
      ? "Collapse all expanded tool cards to compact rows (click again to collapse category sections)"
      : "Collapse all 4 tool category sections down to headers";
  }

  TOOL_CATEGORIES.forEach((cat) => {
    const entries = grouped.get(cat.key) || [];
    const groupCollapsed = state.collapsedToolGroups.has(cat.key);
    const section = document.createElement("div");
    section.className = `tool-group ${groupCollapsed ? "collapsed" : ""}`.trim();
    section.dataset.category = cat.key;

    section.innerHTML = `
      <div class="tool-group-header">
        <button type="button" class="tool-group-toggle" title="${groupCollapsed ? `Expand ${cat.label}` : `Collapse ${cat.label}`}">
          <span class="collapse-chevron-glyph">${groupCollapsed ? "▸" : "▾"}</span>
          <span class="tool-group-title">${escapeHtml(cat.label)}</span>
          <span class="tool-group-count">${entries.length}</span>
        </button>
        <button type="button" class="btn btn-ghost btn-xs tool-group-add" title="Add new ${escapeHtml(cat.singular)}">${escapeHtml(cat.addLabel)}</button>
      </div>
      <div class="tool-group-body"></div>
    `;

    section.querySelector(".tool-group-toggle").addEventListener("click", () => {
      if (state.collapsedToolGroups.has(cat.key)) state.collapsedToolGroups.delete(cat.key);
      else state.collapsedToolGroups.add(cat.key);
      renderToolLibrary();
    });

    section.querySelector(".tool-group-add").addEventListener("click", () => {
      createNewToolForCategory(cat.key);
    });

    const bodyEl = section.querySelector(".tool-group-body");
    if (entries.length === 0) {
      const emptyEl = document.createElement("div");
      emptyEl.className = "tool-group-empty";
      emptyEl.textContent = "No tools in this section";
      bodyEl.appendChild(emptyEl);
    } else {
      entries.forEach(({ t, idx }) => {
        bodyEl.appendChild(buildToolItemElement(t, idx, blankMat));
      });
    }

    wrap.appendChild(section);
  });
}

function renderStagePills() {
  const bar = document.getElementById("stagePills");
  bar.innerHTML = "";

  const stages = [
    { id: "target", label: "Target Relief", title: "View exact 3D target coin geometry & all enabled toolpaths" },
    { id: "blank", label: "Raw Blank", title: "View unmachined circular coin blank at Z = 0" },
  ];
  const camSide = state.camData[state.activeSide];
  if (camSide && camSide.operations) {
    const sideOps = getSideOps();
    const shortStrat = {
      face_top: "Face Top",
      waterline_rough: "Roughing",
      spiral_finish: "Spiral Finish",
      raster_finish: "Raster Finish",
      rest_detail: "Rest Detail",
      rim_engrave: "Rim Engrave",
      chamfer_rim: "Rim Chamfer",
      parametric_curve: "Parametric",
      anisotropic_engrave: "Anisotropic",
    };
    camSide.operations.forEach((o, i) => {
      const cfg = sideOps.find((x) => x.id === o.op_id);
      const tag = cfg ? shortStrat[cfg.strategy] || `Pass ${i}` : `Pass ${i}`;
      const extraChamferSegs =
        o.paths?.chamfer_b64 && o.paths.chamfer_b64 !== o.paths?.cut_b64
          ? o.paths?.chamfer_seg_count || 0
          : 0;
      const segs = (o.paths?.cut_seg_count || 0) + extraChamferSegs + (o.paths?.prerelief_seg_count || 0);
      stages.push({
        id: o.op_id,
        label: `After ${i}: ${tag}`,
        title: `${cfg ? cfg.name : tag} — ${segs.toLocaleString()} cutting segments`,
      });
    });
  }

  stages.forEach((st) => {
    const b = document.createElement("button");
    b.className = `pill ${state.activeStage === st.id ? "active" : ""}`;
    b.dataset.stage = st.id;
    b.textContent = st.label;
    if (st.title) b.title = st.title;
    b.addEventListener("click", () => {
      stopTimelinePlayback();
      state.activeStage = st.id;
      renderStagePills();
      rebuildCoinMesh();
      if (shouldShowAnisoViewport()) {
        const desiredOpId = getActiveAnisoPreviewOpId() ?? null;
        if (!state.anisoField || (state.anisoField.requested_op_id ?? null) !== desiredOpId) {
          scheduleAnisotropicFieldRefresh(20);
        }
      }
      if (state.timelineEntries && state.timelineEntries.length > 0) {
        if (st.id === "target") {
          setTimelineFraction(1.0, { syncStage: false, skipStockRebuild: true });
        } else if (st.id === "blank") {
          setTimelineFraction(0.0, { syncStage: false, skipStockRebuild: true });
        } else {
          const entry = state.timelineEntries.find((e) => e.opId === st.id);
          if (entry) {
            setTimelineFraction(entry.endFrac, { syncStage: false, skipStockRebuild: true });
          } else {
            rebuildToolpathLines();
          }
        }
      } else {
        rebuildToolpathLines();
      }
    });
    bar.appendChild(b);
  });
}

function computeClientZProbeInfo() {
  const p = state.project;
  if (!p) {
    return {
      enabled: false,
      location: "center",
      x: 0.0,
      y: 0.0,
      offset: 0.0,
      command_preview: "",
    };
  }
  const al = p.autolevel || {};
  const blank = p.blank || { diameter: 40.0, rim_margin: 0.0 };
  const sideSetup = getSideSetup();
  const rBlank = 0.5 * parseNum(blank.diameter, 40.0);
  const rCut = Math.max(0.5, rBlank - Math.max(0.0, parseNum(blank.rim_margin, 0.0)));
  const loc = al.z_probe_location || "center";

  let px = 0.0;
  let py = 0.0;
  if (loc === "rim") {
    let rRimMid = 0.0;
    if (sideSetup && sideSetup.add_coin_rim && parseNum(sideSetup.rim_width, 0.0) > 0.1) {
      const rw = Math.min(parseNum(sideSetup.rim_width, 1.5), rCut);
      rRimMid = Math.max(0.0, rCut - 0.5 * rw);
    } else {
      rRimMid = Math.max(0.0, rBlank - Math.max(parseNum(al.edge_margin, 1.5), 0.8));
    }
    rRimMid = Math.min(rRimMid, Math.max(0.0, rBlank - 0.4));
    px = Number(rRimMid.toFixed(4));
    py = 0.0;
  } else if (loc === "custom") {
    const cx = parseNum(al.z_probe_x, 0.0);
    const cy = parseNum(al.z_probe_y, 0.0);
    const dist = Math.hypot(cx, cy);
    const maxR = Math.max(0.0, rBlank - 0.3);
    if (dist > maxR && dist > 1e-6) {
      px = Number(((cx / dist) * maxR).toFixed(4));
      py = Number(((cy / dist) * maxR).toFixed(4));
    } else {
      px = Number(cx.toFixed(4));
      py = Number(cy.toFixed(4));
    }
  }

  const offset = Math.max(0.0, parseNum(al.z_probe_offset, 0.0));
  const fastF = Math.max(6.0, parseNum(al.z_probe_fast_feed, 100.0));
  const slowF = Math.max(2.5, parseNum(al.z_probe_slow_feed, 25.0));
  const maxDepth = parseNum(al.probe_max_depth, -3.0);
  const cmdPreview =
    `G0 X${px.toFixed(2)} Y${py.toFixed(2)} → G38.2 Z${maxDepth.toFixed(1)} F${fastF.toFixed(0)} / F${slowF.toFixed(0)} → G10 L20 P1 Z${offset.toFixed(3)}`;

  return {
    enabled: Boolean(al.z_probe_enabled),
    location: loc,
    x: px,
    y: py,
    offset,
    command_preview: cmdPreview,
  };
}

function resolveZProbeInfo() {
  const fallback = computeClientZProbeInfo();
  const srv = state.autolevelPreview?.z_probe;
  if (
    srv &&
    srv.location === fallback.location &&
    Number.isFinite(Number(srv.x)) &&
    Number.isFinite(Number(srv.y))
  ) {
    const sameCustom =
      fallback.location !== "custom" ||
      (Math.abs(Number(srv.x) - fallback.x) < 0.05 && Math.abs(Number(srv.y) - fallback.y) < 0.05);
    if (sameCustom) {
      return {
        enabled: fallback.enabled,
        location: srv.location || fallback.location,
        x: Number(srv.x),
        y: Number(srv.y),
        offset: Number.isFinite(Number(srv.offset)) ? Number(srv.offset) : fallback.offset,
        command_preview: srv.command_preview || fallback.command_preview,
      };
    }
  }
  return fallback;
}

function updateZProbeUI() {
  if (!state.project) return;
  const al = state.project.autolevel || {};
  const enabled = Boolean(al.z_probe_enabled);
  const loc = al.z_probe_location || "center";
  const offset = Math.max(0.0, parseNum(al.z_probe_offset, 0.0));

  const card = document.getElementById("zProbeCard");
  const badge = document.getElementById("zProbeStateBadge");
  const body = document.getElementById("zProbeConfigBody");
  const customRow = document.getElementById("zProbeCustomXYRow");
  const bareBtn = document.getElementById("btnZProbeBareCoin");
  const pill = document.getElementById("zProbePreviewPill");
  const note = document.getElementById("zProbeModeNote");

  if (card) card.classList.toggle("zprobe-active", enabled);
  if (badge) {
    badge.classList.toggle("active", enabled);
    badge.textContent = enabled ? "Auto Z = 0" : "Manual Z0";
  }
  if (note) {
    note.innerHTML = enabled
      ? "Calibrates Tool 1 (<code>T# M6</code>), then two-touch probes <code>Z = 0</code> on the coin before any auto-leveling or cutting."
      : "Off = set <code>Z = 0</code> manually in Makera Controller before starting. Enable below to probe <code>Z = 0</code> automatically on the coin at job start (after calibrating <code>T# M6</code>).";
  }
  if (body) {
    body.style.display = enabled ? "block" : "none";
  }
  if (customRow) {
    customRow.style.display = loc === "custom" ? "grid" : "none";
  }
  if (bareBtn) {
    const isBare = offset <= 1e-6;
    bareBtn.classList.toggle("is-bare-active", isBare);
    bareBtn.textContent = isBare ? "✓ 0 = Bare Metal Touch" : "0 = Bare Metal Touch";
  }
  if (pill) {
    const zp = resolveZProbeInfo();
    const locLabel =
      zp.location === "rim"
        ? "Raised Rim (+X)"
        : zp.location === "custom"
        ? "Custom XY"
        : "Coin Center";
    const touchTag =
      zp.offset <= 1e-6
        ? "Bare metal touch (0.00 mm)"
        : `Puck offset ${zp.offset.toFixed(2)} mm`;
    const coordHdr = `Target: ${locLabel} (X${zp.x.toFixed(2)}, Y${zp.y.toFixed(2)}) · ${touchTag}`;
    const cmdText = String(zp.command_preview || "").trim();
    pill.textContent = cmdText ? `${coordHdr}\n${cmdText}` : coordHdr;
  }
}

function formatProbingModalSummary(rawSummary) {
  const text = String(rawSummary || "").trim();
  if (!text) return "Probing & Auto-Leveling: Manual Z=0 · Auto-Leveling Disabled";
  if (/^(probing|z-zero|z\s*=\s*0)/i.test(text)) return `Probing & Auto-Leveling: ${text.replace(/^Probing\s*&\s*Auto-Leveling:\s*/i, "")}`;
  return `Probing & Auto-Leveling: ${text}`;
}

function updateAutoLevelSubpanels() {
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  const hasLiveMachine = !activeBackend || activeBackend.capabilities().hasLiveMachine !== false;
  let mode = state.project?.autolevel?.mode || "none";
  if (!hasLiveMachine && mode === "live_z1_probe") {
    mode = "offline_circular";
  }
  document.getElementById("alPanelG32").style.display = mode === "inscribed_g32" ? "block" : "none";
  document.getElementById("alPanelPolarCfg").style.display =
    mode === "offline_circular" || mode === "live_z1_probe" ? "block" : "none";
  document.getElementById("alPanelOffline").style.display = mode === "offline_circular" ? "block" : "none";
  document.getElementById("alPanelLive").style.display =
    hasLiveMachine && mode === "live_z1_probe" ? "block" : "none";
}

// ============================================================================
// API CALLS & LIVE STREAMING TRANSFORM PREVIEW
// ============================================================================
function scheduleLiveReliefRefresh() {
  const hadCam = Boolean(state.camData[state.activeSide]);
  clearSideCamData(state.activeSide);
  if (state.activeStage !== "target") {
    state.activeStage = "target";
  }
  if (hadCam) {
    renderOperationsList();
    renderStagePills();
    rebuildToolpathLines();
  }
  if (state.previewTimer) clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(runCoalescedReliefPreview, 45);
}

async function runCoalescedReliefPreview() {
  if (state.previewInFlight) {
    state.previewQueued = true;
    return;
  }
  state.previewInFlight = true;
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  const isWeb = activeBackend?.mode === "web";
  setViewportActivity("relief", true, "Updating relief preview…", { delayMs: isWeb ? 0 : 180 });
  try {
    readFormIntoProject();
    let previewData = null;
    if (activeBackend) {
      previewData = await activeBackend.previewRelief(state.project, state.activeSide);
    } else {
      const res = await fetch("/api/preview-relief", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: state.project, side: state.activeSide }),
      });
      if (res.ok) {
        previewData = await res.json();
      }
    }
    if (previewData && !previewData.superseded) {
      state.reliefPreview = previewData;
      if (state.reliefPreview.asset_status) {
        state.assetStatus = state.reliefPreview.asset_status;
      }
      updateAssetStatusUI();
      updateCoverageLabel();
      updateHudSummary();
      rebuildCoinMesh();
      if (shouldShowAnisoViewport()) {
        scheduleAnisotropicFieldRefresh(40);
      }
      if (previewData.func_warning) {
        showToast(`⚠ Shader preview unavailable: ${previewData.func_warning}`, "warning");
      }
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      // Worker reset on cancel — ignore silently
    } else if (err?.code === "WASM_NOT_BUILT") {
      showToast(`⚠ ${err.message}`, "error");
    } else if (err?.message) {
      showToast(`⚠ Preview error: ${err.message}`, "error");
    }
  } finally {
    setViewportActivity("relief", false);
    state.previewInFlight = false;
    if (state.previewQueued) {
      state.previewQueued = false;
      runCoalescedReliefPreview();
    }
  }
}

function updateCoverageLabel() {
  const s = getSideSetup();
  const st = state.assetStatus?.[state.activeSide];
  const isMissing = (s.source_type === "mesh" || s.source_type === "heightmap") && st && st.loaded === false;
  const cov = state.reliefPreview?.active_coverage_pct;
  const infoParts = [];
  if (s.mesh_info) infoParts.push(s.mesh_info);
  if (isMissing) {
    infoParts.push("Model file not loaded yet");
  } else if (cov !== undefined && s.source_type !== "procedural") {
    infoParts.push(`Covers ${cov}% of coin face`);
  }
  document.getElementById("sourceCoverageInfo").textContent = infoParts.join(" · ");
}

async function exportProjectAction(includeModels) {
  try {
    readFormIntoProject({ commitFocused: true });
    setBusy(true, includeModels ? "Packaging project bundle (.zip)..." : "Saving project settings (.json)...");
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let blob;
    let fname;
    if (activeBackend) {
      const exported = await activeBackend.exportProject(state.project, Boolean(includeModels));
      blob = exported.blob;
      fname = exported.filename;
    } else {
      const res = await fetch("/api/project/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: state.project, include_models: Boolean(includeModels) }),
      });
      if (!res.ok) {
        let detail = "Project export failed";
        try {
          const err = await res.json();
          detail = err.detail || detail;
        } catch (_) {
          // ignore JSON parse failure
        }
        throw new Error(detail);
      }
      blob = await res.blob();
      const disp = res.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename\*?=(?:UTF-8''|"?)([^";]+)"?/i);
      const fallbackExt = includeModels ? "coincam.zip" : "coincam.json";
      fname = match ? match[1] : `project.${fallbackExt}`;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fname;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
  }
}

async function applyLoadedProjectData(data) {
  if (!data || !data.project) return;
  cancelPendingProjectSync();
  ++projectLoadEpoch;
  state.project = data.project;
  state.activeProjectId = data.active_project_id || data.meta?.id || state.project.project_id || null;
  if (state.activeProjectId && !state.project.project_id) {
    state.project.project_id = state.activeProjectId;
  }
  if (data.meta && data.meta.is_template !== undefined) {
    state.project.is_template = Boolean(data.meta.is_template);
  }
  if (data.meta && data.meta.is_example !== undefined) {
    state.project.is_example = Boolean(data.meta.is_example);
  } else {
    state.project.is_example = Boolean(state.project.is_example);
  }
  if (data.meta && data.meta.folder !== undefined) {
    state.project.folder = normalizeFolderPath(data.meta.folder);
  } else {
    state.project.folder = normalizeFolderPath(state.project.folder || "");
  }
  if (data.meta && data.meta.template_description !== undefined) {
    state.project.template_description = String(data.meta.template_description || "");
  }
  for (const op of [
    ...(state.project.operations_obverse || []),
    ...(state.project.operations_reverse || []),
  ]) {
    normalizeOpEnabledFlag(op);
  }
  if (state.project.sync_common_relief === undefined) state.project.sync_common_relief = true;
  if (state.project.sync_operations === undefined) state.project.sync_operations = true;
  if (state.project.min_thickness_warn === undefined) state.project.min_thickness_warn = 0.20;
  if (state.project.post && state.project.post.include_thumbnail === undefined) {
    state.project.post.include_thumbnail = true;
  }
  if (state.project.post && state.project.post.include_coincam_tags === undefined) {
    state.project.post.include_coincam_tags = true;
  }
  state.savedCommonBeforeLink = null;
  state.savedOpsBeforeLink = null;
  state.exportSubsetSelected = { obverse: null, reverse: null };
  state.activeExportFilter = null;
  state.collapsedOps.clear();
  state.collapsedToolGroups.clear();
  state.collapsedTools.clear();
  if (Array.isArray(state.project.tools)) {
    state.project.tools.forEach((t) => state.collapsedTools.add(t.id));
    state.toolsCollapseInitialized = true;
  }
  state.toolPresetTab.clear();
  if (data.asset_status) {
    state.assetStatus = data.asset_status;
  }
  clearAllCamData();
  state.activeStage = "target";
  if (!state.project.blank.two_sided && state.activeSide === "reverse") {
    state.activeSide = "obverse";
    document.querySelectorAll(".side-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.side === "obverse");
    });
  }
  if (typeof normalizeFuncOverlayFields === "function") {
    normalizeFuncOverlayFields(state.project.obverse);
    normalizeFuncOverlayFields(state.project.reverse);
  }
  state.hasUnsavedChanges = false;
  updateProjectStatusBadges();
  syncFormFromProject({ force: true });
  await refreshReliefPreview();
  rebuildToolpathLines();
}

async function importProjectAction(file, { toLibrary = true } = {}) {
  await flushPendingAutoSaveBeforeSwitch();
  if (toolsSaveTimer) {
    clearTimeout(toolsSaveTimer);
    toolsSaveTimer = null;
  }
  ++toolsSaveSeq;
  cancelPendingProjectSync();
  ++projectLoadEpoch;
  try {
    setBusy(true, `Importing project ${file.name}...`);
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let data;
    if (activeBackend && toLibrary && typeof activeBackend.importProjectToLibrary === "function") {
      data = await activeBackend.importProjectToLibrary(file, { openAfter: true });
    } else if (activeBackend) {
      data = await activeBackend.importProject(file);
    } else {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/project/import", {
        method: "POST",
        body: fd,
      });
      data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Project import failed");
      }
    }
    await applyLoadedProjectData(data);
    toast(`Imported "${state.project?.name || file.name}"`, "success");
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
  }
}

async function saveCurrentProjectNow({ silent = false } = {}) {
  if (!state.project) return false;
  if (state.project.is_example) {
    if (!silent) {
      toast("Built-in showcase examples are read-only — save an editable copy.", "info");
      openSaveAsModal({ asTemplate: false });
    }
    return false;
  }
  readFormIntoProject({ commitFocused: true });
  cancelPendingProjectSync();
  try {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend && typeof activeBackend.saveProjectToLibrary === "function") {
      const res = await activeBackend.saveProjectToLibrary(state.project, {
        projectId: state.project.project_id || state.activeProjectId || null,
        saveAs: false,
        name: state.project.name || "Untitled Coin",
        isTemplate: Boolean(state.project.is_template),
        templateDescription: state.project.template_description || "",
        folder: normalizeFolderPath(state.project.folder || ""),
        setActive: true,
      });
      if (res?.project) {
        state.project.project_id = res.project.project_id || res.meta?.id || state.project.project_id;
        state.project.is_template = Boolean(res.project.is_template);
        state.project.is_example = false;
        state.project.folder = normalizeFolderPath(res.project.folder ?? res.meta?.folder ?? state.project.folder ?? "");
        state.project.template_description = String(res.project.template_description || "");
      }
      state.activeProjectId = res?.active_project_id || res?.meta?.id || state.project.project_id || null;
      state.hasUnsavedChanges = false;
      updateProjectStatusBadges();
      if (!silent) {
        const kind = state.project.is_template ? "template" : "project";
        toast(`Saved ${kind} "${state.project.name}"`, "success");
      }
      return true;
    }
    await syncProjectToServer({ readForm: false, force: true });
    if (!silent) {
      toast(`Saved "${state.project.name}"`, "success");
    }
    return true;
  } catch (err) {
    toast(`Save failed: ${err?.message || err}`, "error");
    return false;
  }
}

let _unsavedModalResolver = null;
function resolveUnsavedModal(choice) {
  const modal = document.getElementById("unsavedChangesModal");
  if (modal) modal.style.display = "none";
  const fn = _unsavedModalResolver;
  _unsavedModalResolver = null;
  if (fn) fn(choice);
}

async function confirmUnsavedChangesBefore(actionLabel = "continue") {
  if (!state.hasUnsavedChanges) return true;
  const modal = document.getElementById("unsavedChangesModal");
  if (!modal) return true;
  const msgEl = document.getElementById("unsavedChangesMessage");
  if (msgEl) {
    const name = state.project?.name || "current project";
    if (state.project?.is_example) {
      msgEl.textContent = `You have unsaved edits to built-in example "${name}". Save a copy to your library before you ${actionLabel}?`;
    } else {
      const kind = state.project?.is_template ? "template" : "project";
      msgEl.textContent = `You have unsaved changes to ${kind} "${name}". Save before you ${actionLabel}?`;
    }
  }
  modal.style.display = "flex";
  const choice = await new Promise((resolve) => {
    _unsavedModalResolver = resolve;
  });
  if (choice === "save") {
    return saveCurrentProjectNow();
  }
  if (choice === "discard") {
    state.hasUnsavedChanges = false;
    updateProjectStatusBadges();
    return true;
  }
  return false;
}

function addFolderAndPrefixes(targetSet, folder) {
  const norm = normalizeFolderPath(folder);
  if (!norm) return;
  const parts = norm.split("/");
  for (let i = 1; i <= parts.length; i++) {
    targetSet.add(parts.slice(0, i).join("/"));
  }
}

function syncProjectFoldersDatalist() {
  const dl = document.getElementById("projectFoldersDatalist");
  if (!dl) return;
  const folders = Array.isArray(state.projectFolders) ? state.projectFolders : [];
  dl.innerHTML = folders
    .map((f) => `<option value="${escapeHtmlSafe(f)}"></option>`)
    .join("");
}

let _saveAsModeTemplate = false;
function openSaveAsModal({ asTemplate = false } = {}) {
  if (!state.project) return;
  readFormIntoProject({ commitFocused: true });
  _saveAsModeTemplate = Boolean(asTemplate);
  const modal = document.getElementById("saveAsModal");
  const titleEl = document.getElementById("saveAsModalTitle");
  const labelEl = document.getElementById("saveAsNameLabel");
  const nameInput = document.getElementById("saveAsNameInput");
  const folderInput = document.getElementById("saveAsFolderInput");
  const descWrap = document.getElementById("saveAsDescWrap");
  const descInput = document.getElementById("saveAsDescInput");
  if (!modal || !nameInput) return;

  if (titleEl) titleEl.textContent = asTemplate ? "📋 Save as Template…" : "💾 Save Project As…";
  if (labelEl) labelEl.textContent = asTemplate ? "Template Name" : "Project Name";
  nameInput.value = asTemplate
    ? `${state.project.name || "Coin"} Template`
    : (state.project.name || "Coin");
  if (folderInput) {
    const defaultFolder = state.project.is_example
      ? ""
      : normalizeFolderPath(state.project.folder || "");
    folderInput.value = defaultFolder;
  }
  if (descWrap) descWrap.style.display = asTemplate ? "block" : "none";
  if (descInput) descInput.value = asTemplate ? String(state.project.template_description || "") : "";

  syncProjectFoldersDatalist();
  if (!state.projectFolders || state.projectFolders.length === 0) {
    refreshProjectLibraryList().catch(() => {});
  }

  modal.style.display = "flex";
  setTimeout(() => {
    nameInput.focus();
    nameInput.select();
  }, 20);
}

async function confirmSaveAsModal() {
  const modal = document.getElementById("saveAsModal");
  const nameInput = document.getElementById("saveAsNameInput");
  const folderInput = document.getElementById("saveAsFolderInput");
  const descInput = document.getElementById("saveAsDescInput");
  const name = String(nameInput?.value || "").trim();
  if (!name) {
    toast("Please enter a name.", "error");
    return;
  }
  const folder = normalizeFolderPath(folderInput?.value || "");
  const desc = _saveAsModeTemplate ? String(descInput?.value || "").trim() : "";
  if (modal) modal.style.display = "none";
  cancelPendingProjectSync();

  try {
    setBusy(true, _saveAsModeTemplate ? "Saving template..." : "Saving project copy...");
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (!activeBackend || typeof activeBackend.saveProjectToLibrary !== "function") {
      throw new Error("Project library is unavailable.");
    }
    const res = await activeBackend.saveProjectToLibrary(state.project, {
      projectId: null,
      saveAs: true,
      name,
      isTemplate: _saveAsModeTemplate,
      templateDescription: desc,
      folder,
      setActive: true,
    });
    if (res?.project) {
      state.project.project_id = res.project.project_id || res.meta?.id;
      state.project.name = res.project.name || name;
      state.project.folder = normalizeFolderPath(res.project.folder ?? res.meta?.folder ?? folder);
      state.project.is_example = false;
      state.project.is_template = Boolean(res.project.is_template);
      state.project.template_description = String(res.project.template_description || "");
    }
    if (folder) {
      addFolderAndPrefixes(state.customProjectFolders, folder);
    }
    state.activeProjectId = res?.active_project_id || res?.meta?.id || state.project.project_id;
    state.hasUnsavedChanges = false;
    const projNameEl = document.getElementById("projName");
    if (projNameEl) projNameEl.value = state.project.name;
    updateProjectStatusBadges();
    toast(
      _saveAsModeTemplate ? `Saved template "${name}"` : `Saved project "${name}"`,
      "success"
    );
  } catch (err) {
    toast(`Save failed: ${err?.message || err}`, "error");
  } finally {
    setBusy(false);
  }
}

function formatRelativeTime(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return "";
  const diffSec = Math.round((Date.now() - dt.getTime()) / 1000);
  if (diffSec < 60) return "just now";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  if (diffSec < 86400 * 7) return `${Math.floor(diffSec / 86400)}d ago`;
  return dt.toLocaleDateString();
}

function escapeHtmlSafe(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function refreshProjectLibraryList() {
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  if (!activeBackend || typeof activeBackend.listProjects !== "function") return;
  const res = await activeBackend.listProjects();
  state.projectLibrary = Array.isArray(res?.projects) ? res.projects : [];
  const folderSet = new Set();
  if (Array.isArray(res?.folders)) {
    for (const f of res.folders) addFolderAndPrefixes(folderSet, f);
  }
  for (const item of state.projectLibrary) {
    if (item?.folder) addFolderAndPrefixes(folderSet, item.folder);
  }
  if (state.customProjectFolders instanceof Set) {
    for (const f of state.customProjectFolders) addFolderAndPrefixes(folderSet, f);
  }
  state.projectFolders = Array.from(folderSet).sort((a, b) =>
    a.localeCompare(b, undefined, { sensitivity: "base" })
  );
  syncProjectFoldersDatalist();
  if (res?.active_project_id) {
    state.activeProjectId = res.active_project_id;
  }
}

function renderProjectFolderBar() {
  const chipsEl = document.getElementById("projFolderChips");
  if (!chipsEl) return;
  const selected = state.projectBrowserFolder ?? "__ALL__";
  const folders = Array.isArray(state.projectFolders) ? state.projectFolders : [];
  const chips = [
    `<button type="button" class="proj-folder-chip ${selected === "__ALL__" ? "active" : ""}" data-folder="__ALL__">All Folders</button>`,
    `<button type="button" class="proj-folder-chip ${selected === "" ? "active" : ""}" data-folder="">Root</button>`,
    ...folders.map((folder) => {
      const isExampleFolder = folder === "Examples" || folder.startsWith("Examples/");
      const label = folder.split("/").join(" / ");
      const isSel = selected === folder;
      return `<button type="button" class="proj-folder-chip ${isExampleFolder ? "is-example-folder" : ""} ${isSel ? "active" : ""}" data-folder="${escapeHtmlSafe(folder)}" title="${escapeHtmlSafe(folder)}">📁 ${escapeHtmlSafe(label)}</button>`;
    }),
  ];
  chipsEl.innerHTML = chips.join("");
}

function renderProjectBrowserList() {
  renderProjectFolderBar();
  const listEl = document.getElementById("projBrowserList");
  if (!listEl) return;

  const tab = state.projectBrowserTab || "all";
  const selectedFolder = state.projectBrowserFolder ?? "__ALL__";
  const q = String(state.projectBrowserSearch || "").trim().toLowerCase();
  const filtered = (state.projectLibrary || []).filter((item) => {
    const isExample = Boolean(item.is_example);
    const isTemplate = Boolean(item.is_template);
    if (tab === "projects" && (isTemplate || isExample)) return false;
    if (tab === "templates" && (!isTemplate || isExample)) return false;
    if (tab === "examples" && !isExample) return false;
    const itemFolder = normalizeFolderPath(item.folder || "");
    if (selectedFolder !== "__ALL__") {
      if (selectedFolder === "") {
        if (itemFolder !== "") return false;
      } else if (itemFolder !== selectedFolder && !itemFolder.startsWith(`${selectedFolder}/`)) {
        return false;
      }
    }
    if (q) {
      const hay = `${item.name || ""} ${item.template_description || ""} ${itemFolder}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    const kindLabel =
      tab === "templates"
        ? "templates"
        : tab === "projects"
        ? "projects"
        : tab === "examples"
        ? "examples"
        : "projects, templates, or examples";
    const folderNote =
      selectedFolder === "__ALL__"
        ? ""
        : selectedFolder === ""
        ? " in Root"
        : ` in "${escapeHtmlSafe(selectedFolder)}"`;
    listEl.innerHTML = `<div class="proj-empty-state">No ${kindLabel} found${folderNote}${
      q ? ` matching "${escapeHtmlSafe(q)}"` : ""
    }.</div>`;
    return;
  }

  const activeId = state.activeProjectId || state.project?.project_id || null;
  listEl.innerHTML = filtered
    .map((item) => {
      const isActive = activeId && item.id === activeId;
      const isExample = Boolean(item.is_example);
      const itemFolder = normalizeFolderPath(item.folder || "");
      const diam = Number(item.blank_diameter_mm || 40).toFixed(1).replace(/\.0$/, "");
      const updated = formatRelativeTime(item.updated_at);
      const exampleBadge = isExample
        ? `<span class="proj-status-pill is-example" style="margin-left:0;">EXAMPLE</span>`
        : "";
      const tplBadge =
        !isExample && item.is_template
          ? `<span class="proj-status-pill is-template" style="margin-left:0;">TEMPLATE</span>`
          : "";
      const folderBadge = itemFolder
        ? `<span class="proj-folder-badge" title="${escapeHtmlSafe(itemFolder)}">📁 ${escapeHtmlSafe(itemFolder)}</span>`
        : "";
      const activeBadge = isActive
        ? `<span class="proj-card-active-pill">Active</span>`
        : "";
      const descHtml = item.template_description
        ? `<div class="proj-card-desc">${escapeHtmlSafe(item.template_description)}</div>`
        : "";
      const userActionsHtml = isExample
        ? ""
        : `
            <button type="button" class="btn btn-ghost btn-xs" data-proj-action="move" data-proj-id="${escapeHtmlSafe(item.id)}" title="Move to folder">Move</button>
            <button type="button" class="btn btn-ghost btn-xs" data-proj-action="rename" data-proj-id="${escapeHtmlSafe(item.id)}" title="Rename">Rename</button>
            <button type="button" class="btn btn-ghost btn-xs" data-proj-action="toggle-template" data-proj-id="${escapeHtmlSafe(item.id)}" title="${item.is_template ? "Convert back to regular project" : "Mark as reusable template"}">${item.is_template ? "Unmark Tpl" : "Template"}</button>
            <button type="button" class="btn btn-ghost btn-xs" data-proj-action="delete" data-proj-id="${escapeHtmlSafe(item.id)}" title="Delete" style="color:#f87171;">✕</button>
          `;
      return `
        <div class="proj-card ${isActive ? "is-active" : ""} ${isExample ? "is-example" : ""}" data-proj-id="${escapeHtmlSafe(item.id)}">
          <div class="proj-card-main">
            <div class="proj-card-title-row">
              <span class="proj-card-name">${escapeHtmlSafe(item.name || "Untitled Coin")}</span>
              ${exampleBadge}
              ${tplBadge}
              ${folderBadge}
              ${activeBadge}
            </div>
            <div class="proj-card-meta">
              <span>Ø ${diam} mm</span>
              ${updated ? `<span>Updated ${escapeHtmlSafe(updated)}</span>` : ""}
            </div>
            ${descHtml}
          </div>
          <div class="proj-card-actions">
            <button type="button" class="btn btn-primary btn-xs" data-proj-action="open" data-proj-id="${escapeHtmlSafe(item.id)}">Open</button>
            <button type="button" class="btn btn-secondary btn-xs" data-proj-action="duplicate" data-proj-id="${escapeHtmlSafe(item.id)}" title="${isExample ? "Save an editable copy to your library" : "Duplicate"}">Copy</button>
            ${userActionsHtml}
          </div>
        </div>
      `;
    })
    .join("");
}

async function openProjectBrowserModal(options = {}) {
  const modal = document.getElementById("projectBrowserModal");
  if (!modal) return;
  if (options && typeof options.tab === "string") {
    state.projectBrowserTab = options.tab;
    document.querySelectorAll("#projBrowserTabs .proj-tab-btn").forEach((b) => {
      b.classList.toggle("active", (b.dataset.projTab || "all") === options.tab);
    });
  }
  if (options && typeof options.folder === "string") {
    state.projectBrowserFolder = options.folder;
  }
  if (options && options.clearSearch) {
    state.projectBrowserSearch = "";
    const searchInput = document.getElementById("projBrowserSearch");
    if (searchInput) searchInput.value = "";
  }
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  const badge = document.getElementById("projBrowserStorageBadge");
  if (badge) {
    badge.textContent =
      activeBackend?.mode === "web"
        ? "Browser Storage (IndexedDB)"
        : "Server Library (projects/)";
  }
  modal.style.display = "flex";
  const listEl = document.getElementById("projBrowserList");
  if (listEl) {
    listEl.innerHTML = `<div class="proj-empty-state">Loading library…</div>`;
  }
  try {
    await refreshProjectLibraryList();
    renderProjectBrowserList();
  } catch (err) {
    if (listEl) {
      listEl.innerHTML = `<div class="proj-empty-state">Failed to load library: ${escapeHtmlSafe(err?.message || err)}</div>`;
    }
  }
}

async function handleProjectBrowserAction(action, projectId) {
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  if (!activeBackend) return;
  const item = (state.projectLibrary || []).find((p) => p.id === projectId);

  if (action === "open") {
    await flushPendingAutoSaveBeforeSwitch();
    const ok = await confirmUnsavedChangesBefore("open another project");
    if (!ok) return;
    if (toolsSaveTimer) {
      clearTimeout(toolsSaveTimer);
      toolsSaveTimer = null;
    }
    ++toolsSaveSeq;
    cancelPendingProjectSync();
    ++projectLoadEpoch;
    const modal = document.getElementById("projectBrowserModal");
    if (modal) modal.style.display = "none";
    try {
      setBusy(true, `Opening "${item?.name || projectId}"...`);
      const data = await activeBackend.openProject(projectId);
      await applyLoadedProjectData(data);
      toast(
        state.project?.is_example
          ? `Opened example "${state.project.name}" (read-only; use Save As to save a copy)`
          : state.project?.is_template
          ? `Opened template "${state.project.name}" (auto-save paused)`
          : `Opened "${state.project?.name || projectId}"`,
        "success"
      );
    } catch (err) {
      toast(`Failed to open project: ${err?.message || err}`, "error");
    } finally {
      setBusy(false);
    }
    return;
  }

  if (action === "duplicate") {
    try {
      await activeBackend.duplicateProject(projectId);
      await refreshProjectLibraryList();
      renderProjectBrowserList();
      toast(`Duplicated "${item?.name || projectId}"`, "success");
    } catch (err) {
      toast(`Duplicate failed: ${err?.message || err}`, "error");
    }
    return;
  }

  if (action === "move") {
    if (item?.is_example) return;
    const rawFolder = window.prompt(
      "Move project to folder (slash-separated, e.g. Holiday/2026; leave blank for Root):",
      item?.folder || ""
    );
    if (rawFolder === null) return;
    const nextFolder = normalizeFolderPath(rawFolder);
    try {
      await activeBackend.updateProjectMeta(projectId, { folder: nextFolder });
      if (state.project && (state.activeProjectId === projectId || state.project.project_id === projectId)) {
        state.project.folder = nextFolder;
      }
      if (nextFolder) {
        addFolderAndPrefixes(state.customProjectFolders, nextFolder);
      }
      await refreshProjectLibraryList();
      renderProjectBrowserList();
      toast(
        nextFolder ? `Moved "${item?.name || projectId}" to "${nextFolder}"` : `Moved "${item?.name || projectId}" to Root`,
        "success"
      );
    } catch (err) {
      toast(`Move failed: ${err?.message || err}`, "error");
    }
    return;
  }

  if (action === "rename") {
    if (item?.is_example) return;
    const nextName = window.prompt("Rename project:", item?.name || "");
    if (nextName === null || !nextName.trim()) return;
    try {
      await activeBackend.updateProjectMeta(projectId, { name: nextName.trim() });
      if (state.project && (state.activeProjectId === projectId || state.project.project_id === projectId)) {
        state.project.name = nextName.trim();
        const projNameEl = document.getElementById("projName");
        if (projNameEl) projNameEl.value = state.project.name;
      }
      await refreshProjectLibraryList();
      renderProjectBrowserList();
      toast(`Renamed to "${nextName.trim()}"`, "success");
    } catch (err) {
      toast(`Rename failed: ${err?.message || err}`, "error");
    }
    return;
  }

  if (action === "toggle-template") {
    if (item?.is_example) return;
    const nextIsTpl = !Boolean(item?.is_template);
    try {
      await activeBackend.updateProjectMeta(projectId, { isTemplate: nextIsTpl });
      if (state.project && (state.activeProjectId === projectId || state.project.project_id === projectId)) {
        state.project.is_template = nextIsTpl;
        updateProjectStatusBadges();
      }
      await refreshProjectLibraryList();
      renderProjectBrowserList();
      toast(
        nextIsTpl ? `Marked "${item?.name}" as a Template` : `Converted "${item?.name}" to a regular project`,
        "success"
      );
    } catch (err) {
      toast(`Update failed: ${err?.message || err}`, "error");
    }
    return;
  }

  if (action === "delete") {
    if (item?.is_example) return;
    if (!window.confirm(`Delete "${item?.name || projectId}"? This cannot be undone.`)) {
      return;
    }
    try {
      const res = await activeBackend.deleteProject(projectId);
      if (state.activeProjectId === projectId) {
        state.activeProjectId = res?.active_project_id || null;
        if (state.project && state.project.project_id === projectId) {
          state.project.project_id = null;
        }
      }
      await refreshProjectLibraryList();
      renderProjectBrowserList();
      toast(`Deleted "${item?.name || projectId}"`, "success");
    } catch (err) {
      toast(`Delete failed: ${err?.message || err}`, "error");
    }
  }
}

function renderNewProjectTemplatePicker() {
  const grid = document.getElementById("newProjTemplateList");
  const incWrap = document.getElementById("newProjIncludeAssetsWrap");
  if (!grid) return;

  const templates = (state.projectLibrary || []).filter((p) => p.is_template);
  const selectedId = state.selectedNewTemplateId;

  const cards = [
    `<button type="button" class="template-option ${!selectedId ? "selected" : ""}" data-tpl-id="">
      <div class="template-option-head">
        <span class="template-option-title">◎ Default Blank Coin</span>
      </div>
      <div class="template-option-meta">Built-in · Ø 40 mm Brass</div>
      <div class="template-option-desc">Standard 40 mm circular coin blank with default facing, roughing, finishing &amp; V-bit detail operations.</div>
    </button>`,
    ...templates.map((tpl) => {
      const isSel = selectedId === tpl.id;
      const diam = Number(tpl.blank_diameter_mm || 40).toFixed(1).replace(/\.0$/, "");
      const badgeHtml = tpl.is_example
        ? `<span class="proj-status-pill is-example" style="margin-left:0;">EXAMPLE</span>`
        : `<span class="proj-status-pill is-template" style="margin-left:0;">TEMPLATE</span>`;
      return `<button type="button" class="template-option ${isSel ? "selected" : ""}" data-tpl-id="${escapeHtmlSafe(tpl.id)}">
        <div class="template-option-head">
          <span class="template-option-title">${escapeHtmlSafe(tpl.name)}</span>
          ${badgeHtml}
        </div>
        <div class="template-option-meta">Ø ${diam} mm${tpl.has_obverse_asset || tpl.has_reverse_asset ? " · Includes models" : ""}</div>
        ${tpl.template_description ? `<div class="template-option-desc">${escapeHtmlSafe(tpl.template_description)}</div>` : ""}
      </button>`;
    }),
  ];

  grid.innerHTML = cards.join("");
  if (incWrap) {
    incWrap.style.display = selectedId ? "flex" : "none";
  }
}

async function openNewProjectModal() {
  await flushPendingAutoSaveBeforeSwitch();
  const ok = await confirmUnsavedChangesBefore("create a new project");
  if (!ok) return;
  const browserModal = document.getElementById("projectBrowserModal");
  if (browserModal) browserModal.style.display = "none";

  const modal = document.getElementById("newProjectModal");
  const nameInput = document.getElementById("newProjNameInput");
  const folderInput = document.getElementById("newProjFolderInput");
  const chkInc = document.getElementById("chkNewProjIncludeAssets");
  if (!modal) return;

  state.selectedNewTemplateId = null;
  if (nameInput) nameInput.value = "Untitled Coin";
  if (folderInput) {
    const selFolder = state.projectBrowserFolder;
    const prefill =
      selFolder && selFolder !== "__ALL__" && selFolder !== "Examples" && !selFolder.startsWith("Examples/")
        ? selFolder
        : "";
    folderInput.value = prefill;
  }
  if (chkInc) chkInc.checked = true;
  modal.style.display = "flex";

  try {
    await refreshProjectLibraryList();
  } catch (_) {
    // non-fatal; still show default blank coin
  }
  renderNewProjectTemplatePicker();
  if (nameInput) {
    setTimeout(() => {
      nameInput.focus();
      nameInput.select();
    }, 20);
  }
}

async function confirmCreateNewProject() {
  const modal = document.getElementById("newProjectModal");
  const nameInput = document.getElementById("newProjNameInput");
  const folderInput = document.getElementById("newProjFolderInput");
  const chkInc = document.getElementById("chkNewProjIncludeAssets");
  const name = String(nameInput?.value || "Untitled Coin").trim() || "Untitled Coin";
  const folder = normalizeFolderPath(folderInput?.value || "");
  const templateId = state.selectedNewTemplateId || null;
  const includeAssets = chkInc ? Boolean(chkInc.checked) : true;
  if (modal) modal.style.display = "none";
  if (toolsSaveTimer) {
    clearTimeout(toolsSaveTimer);
    toolsSaveTimer = null;
  }
  ++toolsSaveSeq;
  cancelPendingProjectSync();
  ++projectLoadEpoch;

  try {
    setBusy(true, `Creating "${name}"...`);
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (!activeBackend || typeof activeBackend.createNewProject !== "function") {
      throw new Error("Project creation is unavailable.");
    }
    const data = await activeBackend.createNewProject({ name, templateId, includeAssets, folder });
    if (folder) {
      addFolderAndPrefixes(state.customProjectFolders, folder);
    }
    await applyLoadedProjectData(data);
    toast(`Created project "${state.project?.name || name}"`, "success");
  } catch (err) {
    toast(`Failed to create project: ${err?.message || err}`, "error");
  } finally {
    setBusy(false);
  }
}

async function exportLibraryBackupAction() {
  try {
    setBusy(true, "Packaging library backup (.zip)...");
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (!activeBackend || typeof activeBackend.exportLibraryBackup !== "function") {
      throw new Error("Library backup export is unavailable.");
    }
    const { blob, filename } = await activeBackend.exportLibraryBackup();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename || "coincam_library_backup.zip";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
    toast(`Exported library backup (${a.download})`, "success");
  } catch (err) {
    toast(`Library export failed: ${err?.message || err}`, "error");
  } finally {
    setBusy(false);
  }
}

async function importLibraryBackupAction(file) {
  if (!file) return;
  try {
    setBusy(true, `Restoring library from ${file.name}...`);
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (!activeBackend || typeof activeBackend.importLibraryBackup !== "function") {
      throw new Error("Library backup import is unavailable.");
    }
    const res = await activeBackend.importLibraryBackup(file);
    await refreshProjectLibraryList();
    renderProjectBrowserList();
    toast(`Imported ${res?.imported_count ?? 0} project(s) from backup`, "success");
  } catch (err) {
    toast(`Library restore failed: ${err?.message || err}`, "error");
  } finally {
    setBusy(false);
  }
}

async function refreshReliefPreview() {
  await runCoalescedReliefPreview();
  await refreshAutoLevelPreview();
}

async function refreshAutoLevelPreview() {
  readFormIntoProject();
  updateZProbeUI();
  rebuildProbeOverlay();
  try {
    const req = {
      blank: state.project.blank,
      autolevel: state.project.autolevel,
      side: state.activeSide,
      side_setup: getSideSetup(),
    };
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let data;
    if (activeBackend) {
      data = await activeBackend.previewAutoLevel(req);
    } else {
      const res = await fetch("/api/autolevel/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      });
      if (!res.ok) return;
      data = await res.json();
    }
    state.autolevelPreview = data;

    document.getElementById("g32CommandPreview").textContent = data.inscribed_g32.command;
    document.getElementById("g32CoverageNote").textContent =
      `Inscribed ${data.inscribed_g32.width_a.toFixed(1)}×${data.inscribed_g32.length_b.toFixed(1)}mm square stays ≥${state.project.autolevel.edge_margin}mm inside coin edge (${data.inscribed_g32.coverage_area_pct}% circle area).`;

    const cp = data.circular_probe;
    if (cp.measured_count >= 3) {
      document.getElementById("offlineProbeStatus").textContent =
        `✓ 3D TPS Warp Active: ${cp.measured_count} circular points (ΔZ span = ${cp.z_span_mm.toFixed(4)} mm)`;
    } else {
      document.getElementById("offlineProbeStatus").textContent =
        `Pattern: ${cp.points_xy.length} circular points inside R=${cp.safe_radius.toFixed(1)}mm (0 measured).`;
    }

    updateZProbeUI();
    rebuildProbeOverlay();
  } catch (_) {
    // Client-side Z-probe fallback already rendered
  }
}

function cancelToolpathGeneration() {
  if (!state.isGenerating || !state.genAbortController) return;
  const cancelBtn = document.getElementById("btnCancelGenerate");
  const progressLabel = document.getElementById("genProgressLabel");
  if (cancelBtn) {
    cancelBtn.disabled = true;
    cancelBtn.textContent = "Cancelling...";
  }
  if (progressLabel) {
    progressLabel.textContent = "Cancelling...";
  }
  state.genAbortController.abort();
}

let pathOptPollTimer = null;
let pathOptPollSide = null;
let pathOptPollToken = 0;

function stopPathOptPolling() {
  if (pathOptPollTimer) {
    clearTimeout(pathOptPollTimer);
    pathOptPollTimer = null;
  }
  pathOptPollSide = null;
  ++pathOptPollToken;
}

function reconcileCamSideTotals(sideName) {
  const camSide = state.camData?.[sideName];
  if (!camSide || !Array.isArray(camSide.operations)) return;
  const enabledIdSet = new Set(
    getOpsForSide(sideName)
      .filter((o) => o && o.enabled)
      .map((o) => o.id)
  );
  if (enabledIdSet.size > 0 || getOpsForSide(sideName).length > 0) {
    camSide.operations = camSide.operations.filter((o) => enabledIdSet.has(o.op_id));
  }
  camSide.total_estimated_time_sec = Number(
    camSide.operations
      .reduce((acc, o) => acc + (Number(o?.stats?.estimated_time_sec) || 0), 0)
      .toFixed(2)
  );
  camSide.total_cut_distance_mm = Number(
    camSide.operations
      .reduce((acc, o) => acc + (Number(o?.stats?.cut_distance_mm) || 0), 0)
      .toFixed(2)
  );
}

function applyPathOptStatusPayload(sideName, data) {
  const camSide = state.camData?.[sideName];
  const optState = state.pathOpt?.[sideName];
  if (!camSide || !optState || !data) return { hasPending: false, changed: false };

  const pendingList = Array.isArray(data.pending_op_ids) ? data.pending_op_ids : [];
  const prevPendingKey = Array.from(optState.pending).sort().join(",");
  optState.pending = new Set(pendingList);
  const nextPendingKey = Array.from(optState.pending).sort().join(",");
  let changed = prevPendingKey !== nextPendingKey;
  let pathsUpdated = false;

  const optimizedMap = data.optimized && typeof data.optimized === "object" ? data.optimized : {};
  for (const [opId, info] of Object.entries(optimizedMap)) {
    if (!info || typeof info !== "object") continue;
    const prev = optState.optimized[opId];
    const sig = info.step_sig ?? `${info.saved_rapid_mm}:${info.saved_time_sec}`;
    if (prev && prev.step_sig === sig) continue;

    const opEntry = (camSide.operations || []).find((o) => o.op_id === opId);
    if (!opEntry) continue;

    if (info.paths) {
      opEntry.paths = info.paths;
      pathsUpdated = true;
    }
    if (info.stats) {
      opEntry.stats = info.stats;
    }
    optState.optimized[opId] = {
      step_sig: sig,
      saved_rapid_mm: Number(info.saved_rapid_mm) || 0,
      saved_time_sec: Number(info.saved_time_sec) || 0,
    };
    changed = true;
  }

  if (pathsUpdated) {
    reconcileCamSideTotals(sideName);
  }
  if (changed && sideName === state.activeSide) {
    if (pathsUpdated) {
      rebuildToolpathLines();
    }
    updateHudSummary();
    renderOperationsList();
  }
  return { hasPending: pendingList.length > 0, changed };
}

function startPathOptPolling(sideName) {
  stopPathOptPolling();
  if (!sideName || !state.camData?.[sideName]) return;
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  if (activeBackend && typeof activeBackend.getPathOptStatus !== "function") return;
  const token = ++pathOptPollToken;
  pathOptPollSide = sideName;

  const pollOnce = async () => {
    if (token !== pathOptPollToken || pathOptPollSide !== sideName || state.isGenerating) return;
    if (!state.camData?.[sideName]) {
      stopPathOptPolling();
      return;
    }
    try {
      let data = null;
      if (activeBackend && typeof activeBackend.getPathOptStatus === "function") {
        data = await activeBackend.getPathOptStatus(sideName);
      } else {
        const res = await fetch(`/api/path-opt/status?side=${encodeURIComponent(sideName)}`);
        if (res.ok) data = await res.json();
      }
      if (token !== pathOptPollToken || pathOptPollSide !== sideName || state.isGenerating) return;
      const { hasPending } = applyPathOptStatusPayload(sideName, data);
      if (hasPending) {
        pathOptPollTimer = setTimeout(pollOnce, 600);
      } else {
        stopPathOptPolling();
      }
    } catch (_) {
      stopPathOptPolling();
    }
  };

  pollOnce();
}

async function generateToolpathsAction(options = {}) {
  if (state.isGenerating) return;
  stopPathOptPolling();
  const forceRegenerate = Boolean(options && options.forceRegenerate);
  const upToOpId = options && options.upToOpId ? String(options.upToOpId) : null;
  const forceTargetOp = Boolean(options && options.forceTargetOp);

  const progressBar = document.getElementById("genProgressBar");
  const progressLabel = document.getElementById("genProgressLabel");
  const progressPct = document.getElementById("genProgressPct");
  const progressFill = document.getElementById("genProgressFill");
  const progressCycleTime = document.getElementById("genProgressCycleTime");
  const cancelBtn = document.getElementById("btnCancelGenerate");

  const setGenProgressCycleTime = (sec) => {
    if (!progressCycleTime) return;
    if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) {
      progressCycleTime.textContent = "Computed cycle time: —";
      return;
    }
    const totalSec = Math.max(0, Number(sec));
    progressCycleTime.textContent = `Computed cycle time: ${formatEstMinutesLabel(totalSec)} (${formatDuration(totalSec)})`;
  };

  const setGenProgress = (label, pct, cycleSec) => {
    const clampedPct = Math.max(0, Math.min(100, Math.round(pct)));
    if (progressLabel) progressLabel.textContent = label;
    if (progressPct) progressPct.textContent = `${clampedPct}%`;
    if (progressFill) progressFill.style.width = `${clampedPct}%`;
    if (cycleSec !== undefined) {
      setGenProgressCycleTime(cycleSec);
    }
  };

  const abortController = new AbortController();
  let wasCancelled = false;

  const finalizeCancelled = () => {
    if (wasCancelled) return;
    wasCancelled = true;
    const camSide = state.camData[state.activeSide];
    state.isGenerating = false;
    if (camSide && Array.isArray(camSide.operations) && camSide.operations.length > 0) {
      state.activeStage = camSide.operations[camSide.operations.length - 1].op_id;
    } else {
      state.activeStage = "target";
    }
    if (progressBar) progressBar.style.display = "none";
    renderOperationsList();
    renderStagePills();
    updateHudSummary();
    setTimelineFraction(1.0, { syncStage: false, skipStockRebuild: true });
    updateTimelineBarVisibility();
    showToast("Toolpath generation cancelled");
  };

  try {
    readFormIntoProject({ commitFocused: true });
    stopTimelinePlayback();
    state.isGenerating = true;
    state.genAbortController = abortController;
    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "✕ Cancel";
    }
    updateTimelineBarVisibility();

    const sideOps = getSideOps();
    const enabledOps = sideOps.filter((o) => Boolean(o && o.enabled));
    let plannedOps = enabledOps;
    if (upToOpId) {
      const targetIdx = enabledOps.findIndex((o) => o.id === upToOpId);
      if (targetIdx >= 0) {
        plannedOps = enabledOps.slice(0, targetIdx + 1);
      }
    }

    const getComputingLabel = (doneCount, totalOps) => {
      if (totalOps <= 0) return "Preparing...";
      if (doneCount >= totalOps) return `Finalizing ${totalOps}/${totalOps}...`;
      const nextOp = plannedOps[doneCount];
      const nextName = nextOp ? (nextOp.name || nextOp.id) : `Pass ${doneCount + 1}`;
      return `Computing ${doneCount + 1}/${totalOps}: ${nextName}...`;
    };

    if (progressBar) progressBar.style.display = "block";
    setGenProgress(getComputingLabel(0, plannedOps.length), 0, null);

    const targetSide = state.activeSide;
    const genReq = {
      project: state.project,
      side: targetSide,
      force_regenerate: forceRegenerate,
      up_to_op_id: upToOpId,
      force_target_op: forceTargetOp,
    };

    let finalData = null;

    const handleStreamEvent = (evt) => {
      if (wasCancelled) return;
      const kind = evt && (evt.event || evt.type);
      if (!kind) return;
      if (kind === "cancelled") {
        finalizeCancelled();
        return;
      }
      if (kind === "error") {
        throw new Error(evt.detail || "Toolpath generation failed");
      }
      if (kind === "preparing") {
        if (progressBar) progressBar.style.display = "block";
        setGenProgress(evt.message || "Preparing relief, overlays & toolpaths…", 2, null);
        return;
      }
      if (kind === "init") {
        state.camData[targetSide] = {
          ...evt,
          operations: [],
          total_estimated_time_sec: 0,
          total_cut_distance_mm: 0,
        };
        state.staleOpIds[targetSide] = new Set(evt.stale_op_ids || []);
        state.isGenerating = true;
        state.timelineEntries = [];
        state.timelineTotalSegs = 0;
        state.timelineFrac = 1.0;
        updateToolMarker(0, 0, 0, false);
        updateTimelineBarVisibility();
        if (progressBar) progressBar.style.display = "block";
        const totalOps = evt.total_ops || plannedOps.length || 0;
        setGenProgress(getComputingLabel(0, totalOps), 0, null);
        renderStagePills();
        return;
      }
      if (kind === "op") {
        const camSide = state.camData[targetSide];
        const op = evt.operation;
        if (camSide && op) {
          const existingIdx = camSide.operations.findIndex((o) => o && o.op_id === op.op_id);
          if (existingIdx >= 0) {
            camSide.operations[existingIdx] = op;
          } else {
            camSide.operations.push(op);
          }
          camSide.total_estimated_time_sec = camSide.operations.reduce(
            (acc, o) => acc + (Number(o?.stats?.estimated_time_sec) || 0),
            0
          );
          camSide.total_cut_distance_mm = camSide.operations.reduce(
            (acc, o) => acc + (Number(o?.stats?.cut_distance_mm) || 0),
            0
          );
          state.staleOpIds[targetSide].delete(op.op_id);
          if (state.activeSide === targetSide) {
            state.activeStage = op.op_id;
          }

          const totalOps = Math.max(
            1,
            evt.total_ops || camSide.total_ops || plannedOps.length || camSide.operations.length
          );
          const doneCount = Math.max(
            camSide.operations.length,
            (typeof evt.index === "number" ? evt.index : camSide.operations.length - 1) + 1
          );
          const pct = Math.min(100, (doneCount / totalOps) * 100);
          setGenProgress(
            getComputingLabel(doneCount, totalOps),
            pct,
            camSide.total_estimated_time_sec
          );

          renderStagePills();
          rebuildCoinMesh();
          rebuildToolpathLines();
          updateHudSummary();
        }
        return;
      }
      if (kind === "done") {
        const camSide = state.camData[targetSide] || { operations: [] };
        camSide.total_estimated_time_sec = evt.total_estimated_time_sec ?? camSide.total_estimated_time_sec ?? 0;
        camSide.total_cut_distance_mm = evt.total_cut_distance_mm ?? camSide.total_cut_distance_mm ?? 0;
        camSide.reused_op_ids = evt.reused_op_ids || [];
        camSide.computed_op_ids = evt.computed_op_ids || [];
        camSide.stale_op_ids = evt.stale_op_ids || [];
        camSide.warnings = evt.warnings || [];
        state.camData[targetSide] = camSide;
        reconcileCamSideTotals(targetSide);
        state.staleOpIds[targetSide] = new Set(evt.stale_op_ids || []);
        if (state.pathOpt?.[targetSide]) {
          state.pathOpt[targetSide].pending.clear();
        }
        state.isGenerating = false;

        if (state.activeSide === targetSide) {
          if (upToOpId && camSide.operations.some((o) => o.op_id === upToOpId)) {
            state.activeStage = upToOpId;
          } else if (camSide.operations.length > 0) {
            state.activeStage = camSide.operations[camSide.operations.length - 1].op_id;
          } else {
            state.activeStage = "target";
          }
        }

        setGenProgressCycleTime(camSide.total_estimated_time_sec);
        if (progressBar) progressBar.style.display = "none";
        renderOperationsList();
        renderStagePills();
        updateHudSummary();
        setTimelineFraction(1.0, { syncStage: false, skipStockRebuild: true });
        updateTimelineBarVisibility();
        finalData = camSide;
        startPathOptPolling(targetSide);
      }
    };

    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend) {
      await activeBackend.generateToolpathsStream(genReq, handleStreamEvent, abortController.signal);
    } else {
      const notifyFallbackCancel = () => {
        fetch("/api/generate-toolpaths/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ side: genReq.side }),
        }).catch(() => {});
      };
      abortController.signal.addEventListener("abort", notifyFallbackCancel, { once: true });
      try {
        const res = await fetch("/api/generate-toolpaths-stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(genReq),
          signal: abortController.signal,
        });
        if (!res.ok) {
          let errMsg = "Toolpath generation failed";
          try {
            const err = await res.json();
            errMsg = err.detail || errMsg;
          } catch (_) {
            // fallback to default message
          }
          throw new Error(errMsg);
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
              handleStreamEvent(JSON.parse(line));
            }
          }
          if (done) {
            const tail = buffer.trim();
            if (tail) {
              handleStreamEvent(JSON.parse(tail));
            }
            break;
          }
        }
      } finally {
        abortController.signal.removeEventListener("abort", notifyFallbackCancel);
      }
    }

    if (finalData && !wasCancelled) {
      const computedCount = Array.isArray(finalData.computed_op_ids) ? finalData.computed_op_ids.length : 0;
      const reusedCount = Array.isArray(finalData.reused_op_ids) ? finalData.reused_op_ids.length : 0;
      if (computedCount > 0 && reusedCount > 0) {
        showToast(
          `✓ Regenerated ${computedCount} pass${computedCount > 1 ? "es" : ""} · Reused ${reusedCount} cached`
        );
      } else if (computedCount === 0 && reusedCount > 0) {
        showToast(`✓ All ${reusedCount} pass${reusedCount > 1 ? "es" : ""} up to date (cached)`);
      } else if (forceRegenerate && computedCount > 0) {
        showToast(`✓ Force regenerated ${computedCount} pass${computedCount > 1 ? "es" : ""}`);
      } else if (upToOpId && computedCount > 0) {
        showToast(`✓ Regenerated ${computedCount} pass${computedCount > 1 ? "es" : ""}`);
      }
    }
  } catch (err) {
    if (err?.name === "AbortError" || abortController.signal.aborted) {
      finalizeCancelled();
    } else {
      alert(err.message);
    }
  } finally {
    state.isGenerating = false;
    state.genAbortController = null;
    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "✕ Cancel";
    }
    if (progressBar) progressBar.style.display = "none";
    updateTimelineBarVisibility();
  }
}

function promptImportNcPriorMode(inspectData) {
  const modal = document.getElementById("importNcPriorModal");
  const listEl = document.getElementById("importNcPriorList");
  const summaryEl = document.getElementById("importNcPriorSummary");
  const btnGen = document.getElementById("btnImportNcGenMissing");
  const btnRaw = document.getElementById("btnImportNcRawBlank");
  const btnCancel = document.getElementById("btnImportNcCancel");
  const btnCloseX = document.getElementById("btnCloseImportNcPriorX");
  const missing = Array.isArray(inspectData?.missing_prior_ops) ? inspectData.missing_prior_ops : [];
  if (!modal || !btnGen || !btnRaw || missing.length === 0) {
    return Promise.resolve("reuse_or_raw");
  }

  if (summaryEl) {
    const fname = inspectData?.filename || "imported.nc";
    summaryEl.textContent = `${fname} starts mid-pipeline (${missing.length} prior enabled pass${missing.length > 1 ? "es" : ""} not cached yet).`;
  }
  if (listEl) {
    listEl.innerHTML = missing
      .map((op) => {
        const stratLabel = STRATEGY_LABELS[op.strategy] || op.strategy || "";
        return `<li><strong>${escapeHtml(op.name || op.id)}</strong>${stratLabel ? ` <span class="muted-note">(${escapeHtml(stratLabel)})</span>` : ""}</li>`;
      })
      .join("");
  }

  modal.style.display = "flex";
  return new Promise((resolve) => {
    const cleanup = (choice) => {
      modal.style.display = "none";
      btnGen.removeEventListener("click", onGen);
      btnRaw.removeEventListener("click", onRaw);
      btnCancel?.removeEventListener("click", onCancel);
      btnCloseX?.removeEventListener("click", onCancel);
      modal.removeEventListener("click", onBackdrop);
      resolve(choice);
    };
    const onGen = () => cleanup("generate_missing");
    const onRaw = () => cleanup("raw_blank");
    const onCancel = () => cleanup(null);
    const onBackdrop = (ev) => {
      if (ev.target === modal) cleanup(null);
    };
    btnGen.addEventListener("click", onGen);
    btnRaw.addEventListener("click", onRaw);
    btnCancel?.addEventListener("click", onCancel);
    btnCloseX?.addEventListener("click", onCancel);
    modal.addEventListener("click", onBackdrop);
  });
}

async function importNcToCacheAction(file) {
  if (!file) return;
  if (state.isGenerating) {
    showToast("Wait for current generation or import to finish first.", "warn");
    return;
  }

  const filename = file.name || "imported.nc";
  let priorMode = "reuse_or_raw";
  try {
    readFormIntoProject({ commitFocused: true });
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let inspectData = null;
    if (activeBackend && typeof activeBackend.inspectNcImport === "function") {
      inspectData = await activeBackend.inspectNcImport(file, state.activeSide);
    } else {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("side", state.activeSide);
      const res = await fetch("/api/import-nc/inspect", { method: "POST", body: fd });
      if (res.ok) {
        inspectData = await res.json();
      }
    }
    if (inspectData && Array.isArray(inspectData.missing_prior_ops) && inspectData.missing_prior_ops.length > 0) {
      const chosen = await promptImportNcPriorMode(inspectData);
      if (!chosen) return;
      priorMode = chosen;
    }
  } catch (err) {
    if (err?.message && err.message.includes("requires the local CoinCAM Python server")) {
      alert(err.message);
      return;
    }
  }

  stopPathOptPolling();
  const progressBar = document.getElementById("genProgressBar");
  const progressLabel = document.getElementById("genProgressLabel");
  const progressPct = document.getElementById("genProgressPct");
  const progressFill = document.getElementById("genProgressFill");
  const progressCycleTime = document.getElementById("genProgressCycleTime");
  const cancelBtn = document.getElementById("btnCancelGenerate");

  const setImportProgressCycleTime = (sec) => {
    if (!progressCycleTime) return;
    if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) {
      progressCycleTime.textContent = "Computed cycle time: —";
      return;
    }
    const totalSec = Math.max(0, Number(sec));
    progressCycleTime.textContent = `Computed cycle time: ${formatEstMinutesLabel(totalSec)} (${formatDuration(totalSec)})`;
  };

  const setImportProgress = (label, pct, cycleSec) => {
    const clampedPct = Math.max(0, Math.min(100, Math.round(pct)));
    if (progressLabel) progressLabel.textContent = label;
    if (progressPct) progressPct.textContent = `${clampedPct}%`;
    if (progressFill) progressFill.style.width = `${clampedPct}%`;
    if (cycleSec !== undefined) {
      setImportProgressCycleTime(cycleSec);
    }
  };

  const abortController = new AbortController();
  let wasCancelled = false;

  const finalizeCancelled = () => {
    if (wasCancelled) return;
    wasCancelled = true;
    const camSide = state.camData[state.activeSide];
    state.isGenerating = false;
    if (camSide && Array.isArray(camSide.operations) && camSide.operations.length > 0) {
      state.activeStage = camSide.operations[camSide.operations.length - 1].op_id;
    } else {
      state.activeStage = "target";
    }
    if (progressBar) progressBar.style.display = "none";
    renderOperationsList();
    renderStagePills();
    updateHudSummary();
    setTimelineFraction(1.0, { syncStage: false, skipStockRebuild: true });
    updateTimelineBarVisibility();
    showToast(".NC import cancelled");
  };

  try {
    readFormIntoProject({ commitFocused: true });
    stopTimelinePlayback();
    state.isGenerating = true;
    state.genAbortController = abortController;
    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "✕ Cancel";
    }
    updateTimelineBarVisibility();

    if (progressBar) progressBar.style.display = "block";
    setImportProgress(`Importing & simulating ${filename}...`, 0, null);

    const importSide = state.activeSide;
    let finalData = null;

    const handleStreamEvent = (evt) => {
      if (wasCancelled) return;
      const kind = evt && (evt.event || evt.type);
      if (!kind) return;
      if (kind === "cancelled") {
        finalizeCancelled();
        return;
      }
      if (kind === "error") {
        throw new Error(evt.detail || "Failed to import .NC file");
      }
      if (kind === "init") {
        state.camData[importSide] = {
          ...evt,
          operations: [],
          total_estimated_time_sec: 0,
          total_cut_distance_mm: 0,
        };
        state.staleOpIds[importSide] = new Set(evt.stale_op_ids || []);
        state.isGenerating = true;
        state.timelineEntries = [];
        state.timelineTotalSegs = 0;
        state.timelineFrac = 1.0;
        updateToolMarker(0, 0, 0, false);
        updateTimelineBarVisibility();
        if (progressBar) progressBar.style.display = "block";
        setImportProgress(`Importing & simulating ${filename}...`, 0, null);
        renderStagePills();
        return;
      }
      if (kind === "op") {
        const camSide = state.camData[importSide];
        const op = evt.operation;
        if (camSide && op) {
          const existingIdx = camSide.operations.findIndex((o) => o && o.op_id === op.op_id);
          if (existingIdx >= 0) {
            camSide.operations[existingIdx] = op;
          } else {
            camSide.operations.push(op);
          }
          camSide.total_estimated_time_sec = camSide.operations.reduce(
            (acc, o) => acc + (Number(o?.stats?.estimated_time_sec) || 0),
            0
          );
          camSide.total_cut_distance_mm = camSide.operations.reduce(
            (acc, o) => acc + (Number(o?.stats?.cut_distance_mm) || 0),
            0
          );
          state.staleOpIds[importSide].delete(op.op_id);
          if (state.activeSide === importSide) {
            state.activeStage = op.op_id;
          }

          const totalOps = Math.max(
            1,
            evt.total_ops || camSide.total_ops || camSide.operations.length
          );
          const doneCount = Math.max(
            camSide.operations.length,
            (typeof evt.index === "number" ? evt.index : camSide.operations.length - 1) + 1
          );
          const pct = Math.min(100, (doneCount / totalOps) * 100);
          setImportProgress(
            `Importing & simulating ${filename} (${doneCount}/${totalOps})...`,
            pct,
            camSide.total_estimated_time_sec
          );

          renderStagePills();
          rebuildCoinMesh();
          rebuildToolpathLines();
          updateHudSummary();
        }
        return;
      }
      if (kind === "done") {
        const camSide = state.camData[importSide] || { operations: [] };
        camSide.total_estimated_time_sec = evt.total_estimated_time_sec ?? camSide.total_estimated_time_sec ?? 0;
        camSide.total_cut_distance_mm = evt.total_cut_distance_mm ?? camSide.total_cut_distance_mm ?? 0;
        camSide.reused_op_ids = evt.reused_op_ids || [];
        camSide.computed_op_ids = evt.computed_op_ids || [];
        camSide.stale_op_ids = evt.stale_op_ids || [];
        camSide.warnings = evt.warnings || [];
        state.camData[importSide] = camSide;
        reconcileCamSideTotals(importSide);
        state.staleOpIds[importSide] = new Set(evt.stale_op_ids || []);
        state.isGenerating = false;

        if (state.activeSide === importSide) {
          if (camSide.operations.length > 0) {
            state.activeStage = camSide.operations[camSide.operations.length - 1].op_id;
          } else {
            state.activeStage = "target";
          }
        }

        setImportProgressCycleTime(camSide.total_estimated_time_sec);
        if (progressBar) progressBar.style.display = "none";
        renderOperationsList();
        renderStagePills();
        rebuildCoinMesh();
        rebuildToolpathLines();
        updateHudSummary();
        setTimelineFraction(1.0, { syncStage: false, skipStockRebuild: true });
        updateTimelineBarVisibility();
        finalData = camSide;
      }
    };

    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend && typeof activeBackend.importNcStream === "function") {
      await activeBackend.importNcStream(file, state.activeSide, handleStreamEvent, abortController.signal, {
        priorMode,
      });
    } else {
      const notifyFallbackCancel = () => {
        fetch("/api/generate-toolpaths/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ side: state.activeSide }),
        }).catch(() => {});
      };
      abortController.signal.addEventListener("abort", notifyFallbackCancel, { once: true });
      try {
        const fd = new FormData();
        fd.append("file", file);
        fd.append("side", state.activeSide);
        fd.append("prior_mode", priorMode);
        const res = await fetch("/api/import-nc-stream", {
          method: "POST",
          body: fd,
          signal: abortController.signal,
        });
        if (!res.ok) {
          let errMsg = "Failed to import .NC file";
          try {
            const err = await res.json();
            errMsg = err.detail || errMsg;
          } catch (_) {
            // fallback to default message
          }
          throw new Error(errMsg);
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
              handleStreamEvent(JSON.parse(line));
            }
          }
          if (done) {
            const tail = buffer.trim();
            if (tail) {
              handleStreamEvent(JSON.parse(tail));
            }
            break;
          }
        }
      } finally {
        abortController.signal.removeEventListener("abort", notifyFallbackCancel);
      }
    }

    if (finalData && !wasCancelled) {
      const passCount = Array.isArray(finalData.operations) ? finalData.operations.length : 0;
      showToast(
        `✓ Imported ${passCount} pass${passCount === 1 ? "" : "es"} from ${filename} into cache`
      );
      if (Array.isArray(finalData.warnings) && finalData.warnings.length > 0) {
        finalData.warnings.forEach((w) => {
          if (w) showToast(`⚠ ${w}`, "warn");
        });
      }
    }
  } catch (err) {
    if (err?.name === "AbortError" || abortController.signal.aborted) {
      finalizeCancelled();
    } else {
      alert(err.message);
    }
  } finally {
    state.isGenerating = false;
    state.genAbortController = null;
    if (cancelBtn) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "✕ Cancel";
    }
    if (progressBar) progressBar.style.display = "none";
    updateTimelineBarVisibility();
  }
}

function updateHudSummary() {
  if (!state.project) return;
  const b = state.project.blank;
  const s = getSideSetup();
  const camSide = state.camData[state.activeSide];
  const staleCount = state.staleOpIds[state.activeSide]?.size || 0;
  const thk = computeMinThicknessInfo();
  const zOriginHtml = state.project.autolevel?.z_probe_enabled
    ? `<span>Z0: <strong>Auto-Probe</strong></span>`
    : "";
  let metricHtml = `Relief: <strong>${s.relief_depth.toFixed(2)} mm deep</strong> · Click <strong>Generate Toolpaths</strong> to compute rest-machining`;
  if (camSide) {
    if (camSide.operations && camSide.operations.length > 0) {
      const staleNote =
        staleCount > 0
          ? ` <span class="hud-stale-note">· ↻ ${staleCount} pass${staleCount > 1 ? "es" : ""} need regen</span>`
          : "";
      metricHtml = `Est. Cycle Time: <strong>${formatDuration(camSide.total_estimated_time_sec)}</strong> · Total Cut: <strong>${(camSide.total_cut_distance_mm / 1000).toFixed(2)} m</strong>${staleNote}`;
    } else if (staleCount > 0) {
      metricHtml = `Relief: <strong>${s.relief_depth.toFixed(2)} mm deep</strong> · <span class="hud-stale-note">↻ ${staleCount} pass${staleCount > 1 ? "es" : ""} need regen</span>`;
    }
  }
  document.getElementById("hudStats").innerHTML = `
    <span>Blank: <strong>Ø${b.diameter.toFixed(1)} × ${b.thickness.toFixed(1)} mm</strong></span>
    ${thk.hudHtml}
    ${zOriginHtml}
    <span>Side: <strong>${state.activeSide.toUpperCase()}</strong></span>
    <span>${metricHtml}</span>
  `;
}

// ============================================================================
// EVENT LISTENERS
// ============================================================================
function bindSliderPair(rangeId, numId, onUpdate) {
  const rEl = document.getElementById(rangeId);
  const nEl = document.getElementById(numId);
  rEl.addEventListener("input", () => {
    nEl.value = rEl.value;
    onUpdate();
    scheduleSyncProjectToServer(250);
  });
  rEl.addEventListener("change", () => {
    readFormIntoProject({ commitFocused: true });
    normalizeCommittedInput(nEl, numId);
    rEl.value = nEl.value;
    scheduleSyncProjectToServer(150);
  });
  nEl.addEventListener("input", () => {
    if (!isTransientNumericInput(nEl)) {
      rEl.value = nEl.value;
    }
    onUpdate();
    scheduleSyncProjectToServer(250);
  });
  nEl.addEventListener("change", () => {
    readFormIntoProject({ commitFocused: true });
    normalizeCommittedInput(nEl, numId);
    rEl.value = nEl.value;
    onUpdate();
    scheduleSyncProjectToServer(150);
  });
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".side-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      readFormIntoProject({ commitFocused: true });
      stopTimelinePlayback();
      stopPathOptPolling();
      state.activeSide = btn.dataset.side;
      state.anisoField = null;
      document.querySelectorAll(".side-btn").forEach((b) => b.classList.toggle("active", b === btn));
      state.activeStage = state.camData[state.activeSide]?.operations?.slice(-1)[0]?.op_id || "target";
      state.timelineFrac = 1.0;
      syncFormFromProject();
      await refreshReliefPreview();
      rebuildToolpathLines();
      updateAreaMaskOverlay();
      if (state.camData[state.activeSide]) {
        startPathOptPolling(state.activeSide);
      }
    });
  });

  // Side Surface Mode Toggle (3D Relief vs Flat Anisotropic)
  const surfaceModeToggle = document.getElementById("surfaceModeToggle");
  if (surfaceModeToggle) {
    surfaceModeToggle.querySelectorAll("button[data-surface-mode]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!state.project) return;
        const nextMode = btn.dataset.surfaceMode === "anisotropic" ? "anisotropic" : "relief";
        const s = getSideSetup();
        if (s.surface_mode === nextMode) return;
        s.surface_mode = nextMode;
        state.anisoField = null;
        clearSideCamData(state.activeSide);
        state.activeStage = "target";
        syncFormFromProject({ force: true });
        await syncProjectToServer();
        await refreshReliefPreview();
        rebuildToolpathLines();
        updateAnisoViewportBarUI();
        if (shouldShowAnisoViewport()) {
          scheduleAnisotropicFieldRefresh(30);
        }
      });
    });
  }

  const onSetFlatAnisoOps = () => configureFlatAnisotropicOps();
  document.getElementById("btnSetFlatAnisoOps")?.addEventListener("click", onSetFlatAnisoOps);
  document.getElementById("btnApplySuggestedAnisoOps")?.addEventListener("click", onSetFlatAnisoOps);

  const onAnisoSideParamChanged = ({ syncPanel = false } = {}) => {
    readFormIntoProject();
    const s = getSideSetup();
    if (syncPanel) {
      syncAnisoSidePanelFromSetup(s, { force: false });
    }
    clearSideCamData(state.activeSide);
    scheduleSyncProjectToServer(140);
    scheduleAnisotropicFieldRefresh(90);
  };

  document.getElementById("anisoMappingMode")?.addEventListener("change", () => {
    onAnisoSideParamChanged({ syncPanel: true });
    updateAnisoViewportBarUI();
  });
  bindSliderPair("anisoLightAzimuthRange", "anisoLightAzimuthNum", () => {
    const az = parseNum(document.getElementById("anisoLightAzimuthNum")?.value, 90.0);
    state.anisoViewLightAz = az;
    updateAnisoViewportBarUI();
    updateAnisoShaderUniforms();
    onAnisoSideParamChanged({ syncPanel: false });
  });
  ["anisoAngleMin", "anisoAngleMax"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", () => onAnisoSideParamChanged());
  });
  document.getElementById("anisoContourPerp")?.addEventListener("change", () =>
    onAnisoSideParamChanged()
  );

  // Two-Image Flip (A ↔ B) controls & Image B upload
  const anisoImgBFileEl = document.getElementById("anisoImageBFile");
  document.getElementById("btnUploadAnisoImageB")?.addEventListener("click", () => {
    anisoImgBFileEl?.click();
  });
  anisoImgBFileEl?.addEventListener("change", async (e) => {
    const file = e.target?.files?.[0];
    if (e.target) e.target.value = "";
    if (!file) return;
    const b = getActiveBackend();
    if (!b || typeof b.uploadAnisoImageB !== "function") {
      showToast("Image B upload is unavailable on this backend.", "error");
      return;
    }
    try {
      const res = await b.uploadAnisoImageB(state.activeSide, file);
      const s = getSideSetup();
      if (s) {
        s.aniso_image_b_filename = res?.filename || file.name;
        syncAnisoSidePanelFromSetup(s, { force: true });
      }
      clearSideCamData(state.activeSide);
      scheduleSyncProjectToServer(80);
      scheduleAnisotropicFieldRefresh(40);
      showToast(`Loaded Image B: ${res?.filename || file.name}`, "success");
    } catch (err) {
      showToast(`Image B upload failed: ${err?.message || err}`, "error");
    }
  });
  document.getElementById("anisoFlipMode")?.addEventListener("change", () =>
    onAnisoSideParamChanged({ syncPanel: true })
  );
  ["anisoImageBInvert", "anisoFlipSkipDark"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", () => onAnisoSideParamChanged());
  });
  [
    "anisoImageBScalePct",
    "anisoImageBOffsetX",
    "anisoImageBOffsetY",
    "anisoImageBRotateDeg",
    "anisoFlipCellMm",
    "anisoFlipAngleA",
    "anisoFlipAngleB",
    "anisoFlipDarkThresh",
  ].forEach((id) => {
    const el = document.getElementById(id);
    el?.addEventListener("change", () => {
      onAnisoSideParamChanged();
      if (id === "anisoFlipAngleA" || id === "anisoFlipAngleB") {
        updateAnisoViewportBarUI();
      }
    });
  });

  document.getElementById("anisoRelightEnabled")?.addEventListener("change", () =>
    onAnisoSideParamChanged({ syncPanel: true })
  );

  // Per-Island Random Direction controls
  const onAnisoIslandChanged = ({ syncPanel = false } = {}) => {
    readFormIntoProject();
    const s = getSideSetup();
    if (syncPanel && s) {
      syncAnisoSidePanelFromSetup(s, { force: false });
    }
    clearSideCamData(state.activeSide);
    scheduleSyncProjectToServer(140);
    scheduleAnisotropicFieldRefresh(60);
  };
  document.getElementById("anisoIslandRandomEnabled")?.addEventListener("change", () =>
    onAnisoIslandChanged({ syncPanel: true })
  );
  document.getElementById("anisoIslandMode")?.addEventListener("change", () =>
    onAnisoIslandChanged()
  );
  ["anisoIslandThreshold", "anisoIslandSeed"].forEach((id) => {
    document.getElementById(id)?.addEventListener("input", () => onAnisoIslandChanged());
    document.getElementById(id)?.addEventListener("change", () => onAnisoIslandChanged());
  });
  document.getElementById("btnAnisoIslandReroll")?.addEventListener("click", () => {
    const newSeed = 1 + Math.floor(Math.random() * 99999);
    const seedEl = document.getElementById("anisoIslandSeed");
    if (seedEl) seedEl.value = String(newSeed);
    const s = getSideSetup();
    if (s) s.aniso_island_seed = newSeed;
    clearSideCamData(state.activeSide);
    scheduleSyncProjectToServer(140);
    scheduleAnisotropicFieldRefresh(60);
  });
  document.getElementById("btnToggleAnisoRelight")?.addEventListener("click", () => {
    state.anisoRelightExpanded = !state.anisoRelightExpanded;
    syncAnisoSidePanelFromSetup(getSideSetup(), { force: false });
  });
  [
    "anisoRelightAzimuth",
    "anisoRelightElevation",
    "anisoRelightAmbient",
    "anisoRelightDiffuse",
    "anisoRelightSpecular",
    "anisoRelightShininess",
    "anisoRelightContrast",
  ].forEach((id) => {
    document.getElementById(id)?.addEventListener("input", () => onAnisoSideParamChanged());
    document.getElementById(id)?.addEventListener("change", () => onAnisoSideParamChanged());
  });

  // Interactive 3D Viewport Anisotropic BRDF Preview Controls
  const anisoPreviewToggle = document.getElementById("anisoPreviewModeToggle");
  if (anisoPreviewToggle) {
    anisoPreviewToggle.querySelectorAll("button[data-aniso-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.anisoMode || "brdf";
        if (state.anisoPreviewMode === nextMode) return;
        const wasStandard = state.anisoPreviewMode === "standard";
        state.anisoPreviewMode = nextMode;
        updateAnisoViewportBarUI();
        if (nextMode === "standard" || wasStandard || !state.anisoShaderMat) {
          rebuildCoinMesh();
          if (nextMode !== "standard" && !state.anisoField) {
            scheduleAnisotropicFieldRefresh(20);
          }
        } else {
          updateAnisoShaderUniforms();
        }
      });
    });
  }

  document.getElementById("anisoViewLightAz")?.addEventListener("input", (e) => {
    state.anisoViewLightAz = parseNum(e.target.value, 90.0);
    const valEl = document.getElementById("anisoViewLightAzVal");
    if (valEl) valEl.textContent = `${Math.round(state.anisoViewLightAz)}°`;
    updateAnisoShaderUniforms();
  });
  document.getElementById("anisoViewLightEl")?.addEventListener("input", (e) => {
    state.anisoViewLightEl = parseNum(e.target.value, 42.0);
    const valEl = document.getElementById("anisoViewLightElVal");
    if (valEl) valEl.textContent = `${Math.round(state.anisoViewLightEl)}°`;
    updateAnisoShaderUniforms();
  });
  document.getElementById("anisoViewContrast")?.addEventListener("input", (e) => {
    state.anisoViewContrast = parseNum(e.target.value, 1.15);
    const valEl = document.getElementById("anisoViewContrastVal");
    if (valEl) valEl.textContent = Number(state.anisoViewContrast).toFixed(2);
    updateAnisoShaderUniforms();
  });

  document.getElementById("anisoGizmoToggle")?.addEventListener("click", () => {
    state.anisoLightGizmoVisible = !state.anisoLightGizmoVisible;
    updateAnisoSweepUI();
    updateAnisoLightGizmo();
  });

  document.getElementById("anisoSweepToggle")?.addEventListener("click", () => {
    if (state.anisoSweepRunning) {
      stopAnisoSweep();
    } else {
      state.anisoSweepRunning = true;
      state.anisoSweepLastTs = performance.now();
      updateAnisoSweepUI();
    }
  });

  const snapAnisoFlipView = (which) => {
    if (state.anisoSweepRunning) {
      stopAnisoSweep();
    }
    const s = state.project ? getSideSetup() : null;
    const targetAz =
      which === "B"
        ? parseNum(s?.aniso_flip_angle_b_deg, 90.0)
        : parseNum(s?.aniso_flip_angle_a_deg, 0.0);
    state.anisoViewLightAz = ((targetAz % 360) + 360) % 360;
    updateAnisoViewportBarUI();
    updateAnisoShaderUniforms();
  };
  document.getElementById("anisoViewABtn")?.addEventListener("click", () => snapAnisoFlipView("A"));
  document.getElementById("anisoViewBBtn")?.addEventListener("click", () => snapAnisoFlipView("B"));

  document.getElementById("anisoSweepMode")?.addEventListener("change", (e) => {
    const nextMode = e.target.value === "rotate_coin" ? "rotate_coin" : "orbit_light";
    state.anisoSweepMode = nextMode;
    if (nextMode === "orbit_light") {
      resetAnisoCoinRotation();
    }
    state.anisoSweepLastTs = performance.now();
    updateAnisoSweepUI();
  });

  // Live Move / Scale / Rotate / Z-Clip Slider Pairs
  bindSliderPair("scalePctRange", "scalePctNum", scheduleLiveReliefRefresh);
  bindSliderPair("offsetXRange", "offsetXNum", scheduleLiveReliefRefresh);
  bindSliderPair("offsetYRange", "offsetYNum", scheduleLiveReliefRefresh);
  bindSliderPair("rotateDegRange", "rotateDegNum", scheduleLiveReliefRefresh);
  bindSliderPair("zFloorPctRange", "zFloorPctNum", scheduleLiveReliefRefresh);

  document.getElementById("btnCenterModel").addEventListener("click", () => {
    document.getElementById("offsetXNum").value = 0;
    document.getElementById("offsetXRange").value = 0;
    document.getElementById("offsetYNum").value = 0;
    document.getElementById("offsetYRange").value = 0;
    scheduleLiveReliefRefresh();
    scheduleSyncProjectToServer(150);
  });

  document.getElementById("btnResetTransform").addEventListener("click", () => {
    const resetScale = getSideSetup()?.source_type === "mesh" ? 88 : 100;
    document.getElementById("scalePctNum").value = resetScale;
    document.getElementById("scalePctRange").value = resetScale;
    document.getElementById("offsetXNum").value = 0;
    document.getElementById("offsetXRange").value = 0;
    document.getElementById("offsetYNum").value = 0;
    document.getElementById("offsetYRange").value = 0;
    document.getElementById("rotateDegNum").value = 0;
    document.getElementById("rotateDegRange").value = 0;
    document.getElementById("aspectRatioX").value = 1.0;
    document.getElementById("meshTiltX").value = 0;
    document.getElementById("meshTiltY").value = 0;
    scheduleLiveReliefRefresh();
    scheduleSyncProjectToServer(150);
  });

  document.getElementById("btnRotMinus90").addEventListener("click", () => {
    const cur = parseFloat(document.getElementById("rotateDegNum").value) || 0;
    const next = ((cur - 90 + 540) % 360) - 180;
    document.getElementById("rotateDegNum").value = next;
    document.getElementById("rotateDegRange").value = next;
    scheduleLiveReliefRefresh();
    scheduleSyncProjectToServer(150);
  });

  document.getElementById("btnRotPlus90").addEventListener("click", () => {
    const cur = parseFloat(document.getElementById("rotateDegNum").value) || 0;
    const next = ((cur + 90 + 540) % 360) - 180;
    document.getElementById("rotateDegNum").value = next;
    document.getElementById("rotateDegRange").value = next;
    scheduleLiveReliefRefresh();
    scheduleSyncProjectToServer(150);
  });

  ["aspectRatioX", "meshUpAxis", "meshTiltX", "meshTiltY"].forEach((id) => {
    document.getElementById(id).addEventListener("change", (e) => {
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);
      scheduleSyncProjectToServer(150);
      if (id === "aspectRatioX" || getSideSetup()?.source_type === "mesh") {
        scheduleLiveReliefRefresh();
      }
    });
  });

  const projNameEl = document.getElementById("projName");
  projNameEl.addEventListener("input", () => {
    readFormIntoProject();
    scheduleSyncProjectToServer(250);
  });
  projNameEl.addEventListener("change", (e) => {
    readFormIntoProject({ commitFocused: true });
    normalizeCommittedInput(e.target, "projName");
    scheduleSyncProjectToServer(0);
  });

  ["safeZ", "skimClearance", "minThicknessWarn"].forEach((id) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      readFormIntoProject();
      if (id === "minThicknessWarn") {
        updateZStackSummary();
        updateHudSummary();
      }
      scheduleSyncProjectToServer(250);
    });
    el.addEventListener("change", (e) => {
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);
      if (id === "safeZ" || id === "skimClearance") {
        clearAllCamData();
        if (state.activeStage !== "target" && state.activeStage !== "blank") {
          state.activeStage = "target";
          rebuildCoinMesh();
        }
        renderOperationsList();
        renderStagePills();
        rebuildToolpathLines();
        updateHudSummary();
      } else if (id === "minThicknessWarn") {
        updateZStackSummary();
        updateHudSummary();
      }
      scheduleSyncProjectToServer(0);
    });
  });

  document.getElementById("defaultCutDirection").addEventListener("change", () => {
    readFormIntoProject({ commitFocused: true });
    ["obverse", "reverse"].forEach((sideName) => {
      const sideOps = getOpsForSide(sideName);
      const idx = sideOps.findIndex((op) => op.enabled && (op.cut_direction || "default") === "default");
      if (idx >= 0) {
        invalidateOpsFromIndex(sideName, idx);
      }
    });
    renderOperationsList();
    scheduleSyncProjectToServer(0);
  });

  document.getElementById("defaultRadialDirection").addEventListener("change", () => {
    readFormIntoProject({ commitFocused: true });
    ["obverse", "reverse"].forEach((sideName) => {
      const sideOps = getOpsForSide(sideName);
      const idx = sideOps.findIndex(
        (op) => op.enabled && isRadialStrategy(op.strategy) && getOpRadialMode(op) === "default"
      );
      if (idx >= 0) {
        invalidateOpsFromIndex(sideName, idx);
      }
    });
    renderOperationsList();
    scheduleSyncProjectToServer(0);
  });

  document.getElementById("finishSurfaceMode").addEventListener("change", () => {
    readFormIntoProject({ commitFocused: true });
    clearAllCamData();
    if (state.activeStage !== "target" && state.activeStage !== "blank") {
      state.activeStage = "target";
      rebuildCoinMesh();
    }
    renderOperationsList();
    renderStagePills();
    rebuildToolpathLines();
    updateHudSummary();
    scheduleSyncProjectToServer(0);
  });

  // Header Gear Icon Settings Modal
  const settingsModal = document.getElementById("settingsModal");
  let settingsPreviewDirty = false;
  const snapshotSettingsValues = () => {
    const p = state.project;
    if (!p) return "";
    return JSON.stringify({
      grid_resolution: p.blank.grid_resolution,
      finish_surface_mode: normalizeFinishSurfaceMode(p.blank.finish_surface_mode),
      flip_axis: p.blank.flip_axis,
      safe_z: p.blank.safe_z,
      skim_clearance: p.blank.skim_clearance,
      min_thickness_warn: p.min_thickness_warn,
      default_cut_direction: p.blank.default_cut_direction,
      default_radial_direction: p.blank.default_radial_direction,
    });
  };
  const closeSettingsModal = () => {
    if (state.project) {
      const activeEl =
        typeof document !== "undefined" &&
        document.activeElement &&
        settingsModal.contains(document.activeElement)
          ? document.activeElement
          : null;
      if (activeEl && typeof activeEl.blur === "function") {
        activeEl.blur();
      }
      const hadPendingSync = Boolean(projectSaveTimer);
      const prevGridRes = state.project.blank.grid_resolution;
      const prevFinishSurfaceMode = normalizeFinishSurfaceMode(
        state.project.blank.finish_surface_mode
      );
      const prevFlipAxis = state.project.blank.flip_axis;
      const prevSafeZ = state.project.blank.safe_z;
      const prevSkim = state.project.blank.skim_clearance;
      const prevSnap = snapshotSettingsValues();

      readFormIntoProject({ commitFocused: true });
      const nextSnap = snapshotSettingsValues();
      const committedChanged = prevSnap !== nextSnap;

      syncSettingsModalFromProject({ force: true });
      updateGridResIndicator(state.project.blank.grid_resolution);
      updateZStackSummary();
      updateHudSummary();

      const revBtn = document.getElementById("reverseSideBtn");
      if (revBtn) {
        revBtn.textContent = `Reverse (Back · Flip ${state.project.blank.flip_axis})`;
      }

      const needAllCamClear =
        state.project.blank.grid_resolution !== prevGridRes ||
        normalizeFinishSurfaceMode(state.project.blank.finish_surface_mode) !==
          prevFinishSurfaceMode ||
        state.project.blank.safe_z !== prevSafeZ ||
        state.project.blank.skim_clearance !== prevSkim ||
        settingsPreviewDirty;
      const flipAxisChanged = state.project.blank.flip_axis !== prevFlipAxis;
      const needPreviewRefresh =
        state.project.blank.grid_resolution !== prevGridRes ||
        flipAxisChanged ||
        settingsPreviewDirty;
      settingsPreviewDirty = false;

      if (needAllCamClear) {
        clearAllCamData();
        if (state.activeStage !== "target" && state.activeStage !== "blank") {
          state.activeStage = "target";
        }
        renderOperationsList();
        renderStagePills();
        rebuildToolpathLines();
        updateHudSummary();
      } else if (flipAxisChanged) {
        clearSideCamData("reverse");
        if (state.activeSide === "reverse") {
          if (state.activeStage !== "target" && state.activeStage !== "blank") {
            state.activeStage = "target";
          }
          renderOperationsList();
          renderStagePills();
          rebuildToolpathLines();
          updateHudSummary();
        }
      }
      if (hadPendingSync || committedChanged) {
        syncProjectToServer({ readForm: false });
      }
      if (needPreviewRefresh) {
        refreshReliefPreview();
      }
    }
    settingsModal.style.display = "none";
  };
  document.getElementById("btnOpenSettings").addEventListener("click", () => {
    const focusInSettings =
      typeof document !== "undefined" &&
      Boolean(document.activeElement && settingsModal.contains(document.activeElement));
    syncFormFromProject({ force: !focusInSettings });
    settingsModal.style.display = "flex";
  });
  document.getElementById("btnCloseSettings").addEventListener("click", closeSettingsModal);
  document.getElementById("btnCloseSettings2").addEventListener("click", closeSettingsModal);
  settingsModal.addEventListener("click", (e) => {
    if (e.target === settingsModal) closeSettingsModal();
  });

  // Save / Load Project, Generate Toolpaths & Export G-Code Dropdown Controls
  const saveMenuBtn = document.getElementById("btnSaveProjectMenu");
  const saveDropdown = document.getElementById("saveProjectDropdown");
  const saveWrap = document.getElementById("saveProjectMenuWrap");
  const generateWrap = document.getElementById("generateMenuWrap");
  const generateMenuBtn = document.getElementById("btnGenerateMenu");
  const generateDropdown = document.getElementById("generateDropdown");
  const exportWrap = document.getElementById("exportMenuWrap");
  const exportMenuBtn = document.getElementById("btnExportMenu");
  const exportDropdown = document.getElementById("exportDropdown");

  saveMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = saveDropdown.style.display !== "none";
    if (generateDropdown) generateDropdown.style.display = "none";
    if (exportDropdown) exportDropdown.style.display = "none";
    saveDropdown.style.display = open ? "none" : "flex";
  });
  generateMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = generateDropdown.style.display !== "none";
    if (saveDropdown) saveDropdown.style.display = "none";
    if (exportDropdown) exportDropdown.style.display = "none";
    generateDropdown.style.display = open ? "none" : "flex";
  });
  exportMenuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = exportDropdown.style.display !== "none";
    if (saveDropdown) saveDropdown.style.display = "none";
    if (generateDropdown) generateDropdown.style.display = "none";
    exportDropdown.style.display = open ? "none" : "flex";
  });
  document.addEventListener("click", (e) => {
    if (saveWrap && !saveWrap.contains(e.target)) {
      saveDropdown.style.display = "none";
    }
    if (generateWrap && !generateWrap.contains(e.target)) {
      generateDropdown.style.display = "none";
    }
    if (exportWrap && !exportWrap.contains(e.target)) {
      exportDropdown.style.display = "none";
    }
  });
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && String(e.key || "").toLowerCase() === "s") {
      e.preventDefault();
      if (saveDropdown) saveDropdown.style.display = "none";
      saveCurrentProjectNow();
      return;
    }
    if (e.key === "Escape") {
      if (state.areaDragSelect) {
        stopAreaMaskDragSelect({ commit: false });
      }
      saveDropdown.style.display = "none";
      if (generateDropdown) generateDropdown.style.display = "none";
      if (exportDropdown) exportDropdown.style.display = "none";
      const unsavedModal = document.getElementById("unsavedChangesModal");
      if (unsavedModal && unsavedModal.style.display !== "none") {
        resolveUnsavedModal("cancel");
        return;
      }
      const saveAsModal = document.getElementById("saveAsModal");
      if (saveAsModal && saveAsModal.style.display !== "none") {
        saveAsModal.style.display = "none";
        return;
      }
      const newProjModal = document.getElementById("newProjectModal");
      if (newProjModal && newProjModal.style.display !== "none") {
        newProjModal.style.display = "none";
        return;
      }
      const browserModal = document.getElementById("projectBrowserModal");
      if (browserModal && browserModal.style.display !== "none") {
        browserModal.style.display = "none";
        return;
      }
      if (settingsModal.style.display !== "none") closeSettingsModal();
      const subsetModal = document.getElementById("exportSubsetModal");
      if (subsetModal && subsetModal.style.display !== "none") {
        subsetModal.style.display = "none";
      }
      const zCalModal = document.getElementById("zCalModal");
      if (zCalModal && zCalModal.style.display !== "none") {
        zCalModal.style.display = "none";
        return;
      }
      const z1Modal = document.getElementById("z1SendModal");
      if (z1Modal && z1Modal.style.display !== "none") {
        z1Modal.style.display = "none";
        return;
      }
      const gModal = document.getElementById("gcodeModal");
      if (gModal && gModal.style.display !== "none") {
        gModal.style.display = "none";
        state.lastExportThumbnailB64 = null;
        state.activeExportFilter = null;
      }
    }
  });

  window.addEventListener("beforeunload", (e) => {
    if (state.hasUnsavedChanges) {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  // Topbar New / Projects / Save dropdown actions
  const btnNewProject = document.getElementById("btnNewProject");
  if (btnNewProject) {
    btnNewProject.addEventListener("click", () => openNewProjectModal());
  }
  const btnOpenProjects = document.getElementById("btnOpenProjects");
  if (btnOpenProjects) {
    btnOpenProjects.addEventListener("click", () => openProjectBrowserModal());
  }
  const btnOpenExamples = document.getElementById("btnOpenExamples");
  if (btnOpenExamples) {
    btnOpenExamples.addEventListener("click", () =>
      openProjectBrowserModal({ tab: "examples", folder: "__ALL__", clearSearch: true })
    );
  }
  const btnSaveProjectNow = document.getElementById("btnSaveProjectNow");
  if (btnSaveProjectNow) {
    btnSaveProjectNow.addEventListener("click", async () => {
      saveDropdown.style.display = "none";
      await saveCurrentProjectNow();
    });
  }
  const btnSaveProjectAs = document.getElementById("btnSaveProjectAs");
  if (btnSaveProjectAs) {
    btnSaveProjectAs.addEventListener("click", () => {
      saveDropdown.style.display = "none";
      openSaveAsModal({ asTemplate: false });
    });
  }
  const btnSaveAsTemplate = document.getElementById("btnSaveAsTemplate");
  if (btnSaveAsTemplate) {
    btnSaveAsTemplate.addEventListener("click", () => {
      saveDropdown.style.display = "none";
      openSaveAsModal({ asTemplate: true });
    });
  }
  const chkAutoSave = document.getElementById("chkAutoSaveProjects");
  if (chkAutoSave) {
    chkAutoSave.checked = Boolean(state.autoSaveEnabled);
    chkAutoSave.addEventListener("change", () => {
      state.autoSaveEnabled = Boolean(chkAutoSave.checked);
      try {
        if (typeof localStorage !== "undefined") {
          localStorage.setItem(AUTOSAVE_STORAGE_KEY, state.autoSaveEnabled ? "true" : "false");
        }
      } catch (_) {}
      updateProjectStatusBadges();
      if (state.autoSaveEnabled && !state.project?.is_template && !state.project?.is_example && state.hasUnsavedChanges) {
        saveCurrentProjectNow({ silent: true });
      }
      toast(
        state.autoSaveEnabled
          ? "Auto-save enabled for regular projects"
          : "Auto-save paused — use Save (Ctrl+S) to persist changes",
        "info"
      );
    });
  }
  const autoSaveWrap = document.getElementById("autoSaveToggleWrap");
  if (autoSaveWrap) {
    autoSaveWrap.addEventListener("click", (e) => e.stopPropagation());
  }

  document.getElementById("btnSaveProjectJson").addEventListener("click", async () => {
    saveDropdown.style.display = "none";
    await exportProjectAction(false);
  });
  document.getElementById("btnSaveProjectZip").addEventListener("click", async () => {
    saveDropdown.style.display = "none";
    await exportProjectAction(true);
  });
  const btnImportProjectFile = document.getElementById("btnImportProjectFile");
  if (btnImportProjectFile) {
    btnImportProjectFile.addEventListener("click", async () => {
      saveDropdown.style.display = "none";
      const ok = await confirmUnsavedChangesBefore("import a project file");
      if (!ok) return;
      document.getElementById("projectFileInput")?.click();
    });
  }
  document.getElementById("projectFileInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const browserModal = document.getElementById("projectBrowserModal");
      if (browserModal) browserModal.style.display = "none";
      await importProjectAction(file, { toLibrary: true });
    } finally {
      e.target.value = "";
    }
  });

  // Project Browser Modal wiring
  const projectBrowserModal = document.getElementById("projectBrowserModal");
  const closeProjectBrowser = () => {
    if (projectBrowserModal) projectBrowserModal.style.display = "none";
  };
  document.getElementById("btnCloseProjectBrowser")?.addEventListener("click", closeProjectBrowser);
  projectBrowserModal?.addEventListener("click", (e) => {
    if (e.target === projectBrowserModal) closeProjectBrowser();
  });
  document.querySelectorAll("#projBrowserTabs .proj-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.projectBrowserTab = btn.dataset.projTab || "all";
      document.querySelectorAll("#projBrowserTabs .proj-tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderProjectBrowserList();
    });
  });
  document.getElementById("projBrowserSearch")?.addEventListener("input", (e) => {
    state.projectBrowserSearch = e.target.value || "";
    renderProjectBrowserList();
  });
  document.getElementById("projFolderChips")?.addEventListener("click", (e) => {
    const chip = e.target.closest("[data-folder]");
    if (!chip) return;
    state.projectBrowserFolder = chip.dataset.folder ?? "__ALL__";
    renderProjectBrowserList();
  });
  document.getElementById("btnBrowserNewFolder")?.addEventListener("click", () => {
    const raw = window.prompt("New folder path (slash-separated, e.g. Holiday/Brass):", "");
    if (raw === null) return;
    const norm = normalizeFolderPath(raw);
    if (!norm) {
      toast("Please enter a valid folder name.", "error");
      return;
    }
    addFolderAndPrefixes(state.customProjectFolders, norm);
    const folderSet = new Set(state.projectFolders || []);
    addFolderAndPrefixes(folderSet, norm);
    state.projectFolders = Array.from(folderSet).sort((a, b) =>
      a.localeCompare(b, undefined, { sensitivity: "base" })
    );
    state.projectBrowserFolder = norm;
    syncProjectFoldersDatalist();
    renderProjectBrowserList();
    toast(`Selected folder "${norm}"`, "success");
  });
  document.getElementById("projBrowserList")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-proj-action]");
    if (!btn) return;
    const action = btn.dataset.projAction;
    const projectId = btn.dataset.projId;
    if (action && projectId) {
      handleProjectBrowserAction(action, projectId);
    }
  });
  document.getElementById("btnBrowserNewProject")?.addEventListener("click", () => openNewProjectModal());
  document.getElementById("btnBrowserImportFile")?.addEventListener("click", async () => {
    const ok = await confirmUnsavedChangesBefore("import a project file");
    if (!ok) return;
    document.getElementById("projectFileInput")?.click();
  });
  document.getElementById("btnBrowserExportLibrary")?.addEventListener("click", () => exportLibraryBackupAction());
  document.getElementById("btnBrowserImportLibrary")?.addEventListener("click", () => {
    document.getElementById("libraryBackupInput")?.click();
  });
  document.getElementById("libraryBackupInput")?.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      await importLibraryBackupAction(file);
    } finally {
      e.target.value = "";
    }
  });

  // New Project Modal wiring
  const newProjectModal = document.getElementById("newProjectModal");
  const closeNewProject = () => {
    if (newProjectModal) newProjectModal.style.display = "none";
  };
  document.getElementById("btnCloseNewProject")?.addEventListener("click", closeNewProject);
  document.getElementById("btnCancelNewProject")?.addEventListener("click", closeNewProject);
  newProjectModal?.addEventListener("click", (e) => {
    if (e.target === newProjectModal) closeNewProject();
  });
  document.getElementById("newProjTemplateList")?.addEventListener("click", (e) => {
    const card = e.target.closest(".template-option");
    if (!card) return;
    state.selectedNewTemplateId = card.dataset.tplId || null;
    renderNewProjectTemplatePicker();
  });
  document.getElementById("btnConfirmNewProject")?.addEventListener("click", () => confirmCreateNewProject());
  document.getElementById("newProjNameInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      confirmCreateNewProject();
    }
  });

  // Save As / Save as Template Modal wiring
  const saveAsModal = document.getElementById("saveAsModal");
  const closeSaveAs = () => {
    if (saveAsModal) saveAsModal.style.display = "none";
  };
  document.getElementById("btnCloseSaveAs")?.addEventListener("click", closeSaveAs);
  document.getElementById("btnCancelSaveAs")?.addEventListener("click", closeSaveAs);
  saveAsModal?.addEventListener("click", (e) => {
    if (e.target === saveAsModal) closeSaveAs();
  });
  document.getElementById("btnConfirmSaveAs")?.addEventListener("click", () => confirmSaveAsModal());
  document.getElementById("saveAsNameInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      confirmSaveAsModal();
    }
  });

  // Unsaved Changes Confirmation Modal wiring
  const unsavedModal = document.getElementById("unsavedChangesModal");
  document.getElementById("btnCloseUnsavedModal")?.addEventListener("click", () => resolveUnsavedModal("cancel"));
  document.getElementById("btnUnsavedCancel")?.addEventListener("click", () => resolveUnsavedModal("cancel"));
  document.getElementById("btnUnsavedDiscard")?.addEventListener("click", () => resolveUnsavedModal("discard"));
  document.getElementById("btnUnsavedSave")?.addEventListener("click", () => resolveUnsavedModal("save"));
  unsavedModal?.addEventListener("click", (e) => {
    if (e.target === unsavedModal) resolveUnsavedModal("cancel");
  });

  // Common Rim & Facing Link/Unlink + Reverse/Swap
  document.getElementById("btnToggleCommonLink").addEventListener("click", async () => {
    if (!state.project) return;
    readFormIntoProject();
    if (isCommonSynced()) {
      state.project.sync_common_relief = false;
      state.savedCommonBeforeLink = null;
      updateCommonLinkUI();
      syncProjectToServer();
    } else {
      const curSide = state.activeSide;
      const oppSide = curSide === "obverse" ? "reverse" : "obverse";
      const curVals = extractCommonValues(state.project[curSide]);
      const oppVals = extractCommonValues(state.project[oppSide]);
      state.savedCommonBeforeLink = { fromSide: curSide, values: curVals };
      state.project.sync_common_relief = true;
      applyCommonValuesToSide("obverse", oppVals, true);
      applyCommonValuesToSide("reverse", oppVals, true);
      clearAllCamData();
      state.activeStage = "target";
      syncFormFromProject();
      await refreshReliefPreview();
      rebuildToolpathLines();
      syncProjectToServer();
    }
  });

  document.getElementById("btnSwapCommonRelief").addEventListener("click", async () => {
    if (!state.project || !isCommonSynced() || !state.savedCommonBeforeLink) return;
    const prevSide = state.savedCommonBeforeLink.fromSide === "obverse" ? "reverse" : "obverse";
    const prevVals = extractCommonValues(getSideSetup());
    const nextVals = state.savedCommonBeforeLink.values;
    applyCommonValuesToSide("obverse", nextVals, true);
    applyCommonValuesToSide("reverse", nextVals, true);
    state.savedCommonBeforeLink = { fromSide: prevSide, values: prevVals };
    clearAllCamData();
    state.activeStage = "target";
    syncFormFromProject();
    await refreshReliefPreview();
    rebuildToolpathLines();
    syncProjectToServer();
  });

  // Operations Pipeline Link/Unlink + Reverse/Swap
  const syncCommonFaceDepthFromLinkedOps = () => {
    if (!state.project || !isCommonSynced()) return false;
    const faceOp = state.project.operations_obverse.find((o) => o.strategy === "face_top");
    const curDepth = state.project.obverse.face_depth || 0.0;
    if (faceOp && faceOp.enabled && curDepth <= 1e-4) {
      state.project.obverse.face_depth = 0.15;
      state.project.reverse.face_depth = 0.15;
      return true;
    }
    if ((!faceOp || !faceOp.enabled) && curDepth > 1e-4) {
      state.project.obverse.face_depth = 0.0;
      state.project.reverse.face_depth = 0.0;
      return true;
    }
    return false;
  };

  document.getElementById("btnToggleOpsLink").addEventListener("click", async () => {
    if (!state.project) return;
    readFormIntoProject();
    if (isOpsSynced()) {
      state.project.sync_operations = false;
      state.savedOpsBeforeLink = null;
      updateOpsLinkUI();
      syncProjectToServer();
    } else {
      const curSide = state.activeSide;
      const oppSide = curSide === "obverse" ? "reverse" : "obverse";
      state.savedOpsBeforeLink = {
        fromSide: curSide,
        ops: JSON.parse(JSON.stringify(getOpsForSide(curSide))),
      };
      const oppOps = JSON.parse(JSON.stringify(getOpsForSide(oppSide)));
      state.project.sync_operations = true;
      state.project.operations_obverse = cloneOpsForSide(oppOps, "obverse");
      state.project.operations_reverse = cloneOpsForSide(oppOps, "reverse");
      const faceDepthChanged = syncCommonFaceDepthFromLinkedOps();
      syncCommonChamferInputsFromOps();
      clearAllCamData();
      state.activeStage = "target";
      syncFormFromProject();
      rebuildCoinMesh();
      rebuildToolpathLines();
      syncProjectToServer();
      if (faceDepthChanged) {
        await refreshReliefPreview();
      }
    }
  });

  document.getElementById("btnSwapSyncedOps").addEventListener("click", async () => {
    if (!state.project || !isOpsSynced() || !state.savedOpsBeforeLink) return;
    const prevSide = state.savedOpsBeforeLink.fromSide === "obverse" ? "reverse" : "obverse";
    const prevOps = JSON.parse(JSON.stringify(getSideOps()));
    const nextOps = state.savedOpsBeforeLink.ops;
    state.project.operations_obverse = cloneOpsForSide(nextOps, "obverse");
    state.project.operations_reverse = cloneOpsForSide(nextOps, "reverse");
    state.savedOpsBeforeLink = { fromSide: prevSide, ops: prevOps };
    const faceDepthChanged = syncCommonFaceDepthFromLinkedOps();
    syncCommonChamferInputsFromOps();
    clearAllCamData();
    state.activeStage = "target";
    syncFormFromProject();
    rebuildCoinMesh();
    rebuildToolpathLines();
    syncProjectToServer();
    if (faceDepthChanged) {
      await refreshReliefPreview();
    }
  });

  const commonFieldIds = ["faceDepth", "topOffset", "rimWidth", "addCoinRim"];
  commonFieldIds.forEach((id) => {
    document.getElementById(id).addEventListener("change", async (e) => {
      state.savedCommonBeforeLink = null;
      if (isCommonSynced()) {
        clearAllCamData();
      } else {
        clearSideCamData(state.activeSide);
      }
      state.activeStage = "target";
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);
      if (id === "faceDepth") {
        syncFacingPassWithDepth(getSideSetup().face_depth || 0.0);
      }
      syncFormFromProject();
      if (id === "addCoinRim") {
        renderOperationsList();
      }
      scheduleSyncProjectToServer(150);
      await refreshReliefPreview();
      if (shouldShowAnisoViewport()) {
        scheduleAnisotropicFieldRefresh(40);
      }
      rebuildToolpathLines();
    });
  });

  // Common Rim Edge Chamfer Quick Controls (synced with Rim Chamfer op & linked sides)
  const applyCommonChamferChange = (changedField) => {
    if (!state.project) return;
    state.savedCommonBeforeLink = null;
    const inner = document.getElementById("commonChamferInner").checked;
    const outer = document.getElementById("commonChamferOuter").checked;
    const width = Math.max(
      0.02,
      Math.min(2.0, parseNum(document.getElementById("commonChamferWidth").value, 0.15))
    );
    document.getElementById("commonChamferWidth").value = width;

    const targetSides =
      isCommonSynced() || isOpsSynced() ? ["obverse", "reverse"] : [state.activeSide];
    targetSides.forEach((sideName) => {
      const chOp = ensureChamferOpForSide(sideName);
      chOp.chamfer_width = width;
      if (changedField === "width" && !inner && !outer) {
        chOp.enabled = false;
      } else {
        chOp.chamfer_inner = inner;
        chOp.chamfer_outer = outer;
        chOp.enabled = Boolean(inner || outer);
      }
    });
    if (isOpsSynced()) {
      syncActiveOpsToOppositeIfLinked();
    }
    targetSides.forEach((sideName) => {
      const sideOps = getOpsForSide(sideName);
      const chIdx = sideOps.findIndex((o) => o.strategy === "chamfer_rim");
      if (chIdx >= 0) {
        invalidateOpsFromIndex(sideName, chIdx);
      }
    });

    updateCommonLinkUI();
    syncCommonChamferInputsFromOps();
    renderOperationsList();
    syncProjectToServer();
  };

  document
    .getElementById("commonChamferInner")
    .addEventListener("change", () => applyCommonChamferChange("inner"));
  document
    .getElementById("commonChamferOuter")
    .addEventListener("change", () => applyCommonChamferChange("outer"));
  document
    .getElementById("commonChamferWidth")
    .addEventListener("change", () => applyCommonChamferChange("width"));

  // Blank & Per-Side Setup Parameters
  const gridResEl = document.getElementById("gridRes");
  gridResEl.addEventListener("input", () => {
    const raw = String(gridResEl.value ?? "").trim();
    const num = raw === "" ? NaN : Number(raw);
    if (Number.isFinite(num) && num > 0) {
      updateGridResIndicator(num);
    }
    settingsPreviewDirty = true;
    readFormIntoProject();
    scheduleSyncProjectToServer(250);
  });

  const blankDiameterEl = document.getElementById("blankDiameter");
  blankDiameterEl.addEventListener("input", () => {
    readFormIntoProject();
    updateGridResIndicator(state.project?.blank?.grid_resolution ?? 0.01);
    updateZStackSummary();
    updateHudSummary();
    if (typeof syncZ1ProbeInputs === "function") syncZ1ProbeInputs();
    scheduleSyncProjectToServer(250);
  });

  const setupInputs = [
    "blankDiameter", "blankThickness", "blankMargin", "gridRes",
    "materialPreset", "flipAxis", "twoSidedCheck",
    "reliefDepth", "smoothingSigma", "invertZ", "tileInput", "tileMirror"
  ];
  setupInputs.forEach((id) => {
    document.getElementById(id).addEventListener("change", async (e) => {
      if (id === "tileInput") {
        const tileMirrorRow = document.getElementById("tileMirrorRow");
        if (tileMirrorRow) {
          tileMirrorRow.style.display = e.target.checked ? "" : "none";
        }
      }
      if (id === "gridRes" || id === "flipAxis") {
        settingsPreviewDirty = false;
      }
      const prevMaterial = state.project?.blank?.material_preset;
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);

      const materialChanged =
        id === "materialPreset" && state.project.blank.material_preset !== prevMaterial;
      let camInvalidated = false;
      if (
        id === "blankDiameter" ||
        id === "blankThickness" ||
        id === "blankMargin" ||
        id === "gridRes"
      ) {
        clearAllCamData();
        camInvalidated = true;
        if ((id === "blankDiameter" || id === "blankMargin") && typeof syncZ1ProbeInputs === "function") {
          syncZ1ProbeInputs();
        }
      } else if (id === "flipAxis") {
        clearSideCamData("reverse");
        if (state.activeSide === "reverse") camInvalidated = true;
      } else if (id === "materialPreset") {
        if (materialChanged) {
          clearAllCamData();
          camInvalidated = true;
        }
      } else if (id === "tileMirror") {
        if (getSideSetup()?.tile_input) {
          clearSideCamData(state.activeSide);
          camInvalidated = true;
        }
      } else if (id !== "twoSidedCheck") {
        clearSideCamData(state.activeSide);
        camInvalidated = true;
      }
      if (camInvalidated) {
        state.activeStage = "target";
      }
      if (materialChanged) {
        const newMat = state.project.blank.material_preset;
        state.toolPresetTab.clear();
        state.savedOpsBeforeLink = null;
        clearAllCamData();
        const allOps = [
          ...(state.project.operations_obverse || []),
          ...(state.project.operations_reverse || []),
        ];
        allOps.forEach((op) => {
          const tool = state.project.tools.find((t) => t.id === op.tool_id);
          if (tool) applyToolPresetToOp(op, tool, newMat);
        });
        showToast(`Loaded ${MATERIAL_LABELS[newMat] || newMat} tool presets across operations`);
      }

      const p = state.project;
      const revBtn = document.getElementById("reverseSideBtn");
      revBtn.style.display = p.blank.two_sided ? "inline-block" : "none";
      revBtn.textContent = `Reverse (Back · Flip ${p.blank.flip_axis})`;

      const halfSpan = Math.round(p.blank.diameter * 0.65);
      document.getElementById("offsetXRange").min = -halfSpan;
      document.getElementById("offsetXRange").max = halfSpan;
      document.getElementById("offsetYRange").min = -halfSpan;
      document.getElementById("offsetYRange").max = halfSpan;

      if (!p.blank.two_sided && state.activeSide === "reverse") {
        state.activeSide = "obverse";
        document.querySelectorAll(".side-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.side === "obverse");
        });
        syncFormFromProject();
      } else {
        updateGridResIndicator(p.blank.grid_resolution);
        updateZStackSummary();
        updateHudSummary();
        renderOperationsList();
        if (materialChanged) {
          renderToolLibrary();
        }
        renderStagePills();
      }

      if (id === "twoSidedCheck" || id === "invertZ" || id === "tileInput" || id === "tileMirror") {
        scheduleSyncProjectToServer(150);
      } else {
        scheduleSyncProjectToServer(0);
      }
      await refreshReliefPreview();
      rebuildToolpathLines();
    });
  });

  // Upload Mesh / Heightmap (saves current form edits first!)
  document.getElementById("btnUploadModel").addEventListener("click", () => {
    document.getElementById("reliefFileInput").click();
  });

  document.getElementById("reliefFileInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const both = document.getElementById("uploadBothSides").checked;
    const targetSide = both ? "both" : state.activeSide;
    try {
      setBusy(true, `Importing ${file.name}...`);
      // Persist current UI parameters before uploading so nothing gets overwritten!
      await syncProjectToServer({ commitFocused: true });

      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      let data;
      if (activeBackend) {
        data = await activeBackend.uploadRelief(file, targetSide, false);
      } else {
        const fd = new FormData();
        fd.append("file", file);
        const res = await fetch(`/api/upload-relief?side=${targetSide}`, { method: "POST", body: fd });
        data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Upload failed");
        }
      }
      state.project = data.project;
    for (const op of [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ]) {
      normalizeOpEnabledFlag(op);
    }
      if (data.asset_status) state.assetStatus = data.asset_status;
      if (targetSide === "both") clearAllCamData();
      else clearSideCamData(targetSide);
      state.activeStage = "target";
      syncFormFromProject();
      scheduleSyncProjectToServer(0);
      await refreshReliefPreview();
      rebuildToolpathLines();
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  });

  // Relocate / Replace File WITHOUT resetting any settings (preserve_settings=true)
  const triggerRelocateUpload = () => {
    document.getElementById("relocateFileInput").click();
  };
  document.getElementById("btnRelocateMissingModel").addEventListener("click", triggerRelocateUpload);
  document.getElementById("btnReplaceKeepSettings").addEventListener("click", triggerRelocateUpload);

  document.getElementById("relocateFileInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const s = getSideSetup();
    const st = state.assetStatus?.[state.activeSide];
    const isShared = Boolean(s.shared_two_sided || st?.shared_two_sided);
    const ext = file.name.split(".").pop()?.toLowerCase() || "";
    const isImgExt = ["png", "tif", "tiff", "jpg", "jpeg", "webp"].includes(ext);
    const targetSide = isShared && !isImgExt ? "both" : state.activeSide;
    try {
      setBusy(true, `Loading ${file.name} (preserving all settings)...`);
      await syncProjectToServer({ commitFocused: true });

      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      let data;
      if (activeBackend) {
        data = await activeBackend.uploadRelief(file, targetSide, true);
      } else {
        const fd = new FormData();
        fd.append("file", file);
        const res = await fetch(
          `/api/upload-relief?side=${targetSide}&preserve_settings=true`,
          { method: "POST", body: fd }
        );
        data = await res.json();
        if (!res.ok) {
          throw new Error(data.detail || "Relocate upload failed");
        }
      }
      state.project = data.project;
    for (const op of [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ]) {
      normalizeOpEnabledFlag(op);
    }
      if (data.asset_status) state.assetStatus = data.asset_status;
      if (targetSide === "both") clearAllCamData();
      else clearSideCamData(targetSide);
      state.activeStage = "target";
      syncFormFromProject();
      scheduleSyncProjectToServer(0);
      await refreshReliefPreview();
      rebuildToolpathLines();
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  });

  document.getElementById("btnResetProcedural").addEventListener("click", async () => {
    cancelPendingProjectSync();
    try {
      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      let data;
      if (activeBackend) {
        data = await activeBackend.resetProcedural(state.activeSide);
      } else {
        const res = await fetch(`/api/reset-procedural?side=${state.activeSide}`, { method: "POST" });
        data = await res.json();
      }
      state.project = data.project;
    for (const op of [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ]) {
      normalizeOpEnabledFlag(op);
    }
      if (data.asset_status) state.assetStatus = data.asset_status;
      clearSideCamData(state.activeSide);
      state.activeStage = "target";
      syncFormFromProject({ force: true });
      scheduleSyncProjectToServer(0);
      await refreshReliefPreview();
      rebuildToolpathLines();
    } catch (err) {
      alert(err.message);
    }
  });

  document.getElementById("btnExpandAllOps").addEventListener("click", () => {
    if (isOpsSynced()) {
      state.collapsedOps.clear();
    } else {
      getSideOps().forEach((op) => state.collapsedOps.delete(op.id));
    }
    renderOperationsList();
  });

  document.getElementById("btnCollapseAllOps").addEventListener("click", () => {
    getSideOps().forEach((op) => state.collapsedOps.add(op.id));
    if (isOpsSynced()) {
      const oppSide = state.activeSide === "obverse" ? "reverse" : "obverse";
      getOpsForSide(oppSide).forEach((op) => state.collapsedOps.add(op.id));
    }
    renderOperationsList();
  });

  const btnAddParametricOp = document.getElementById("btnAddParametricOp");
  if (btnAddParametricOp) {
    btnAddParametricOp.addEventListener("click", () => {
      const ops = getSideOps();
      const prefTool =
        state.project.tools.find((t) => t.tool_type === "v_engrave" && getToolCategory(t) === "engraving") ||
        state.project.tools.find((t) => t.tool_type === "ball") ||
        state.project.tools[state.project.tools.length - 1] ||
        state.project.tools[0];
      const allOps = [
        ...(state.project.operations_obverse || []),
        ...(state.project.operations_reverse || []),
      ];
      const sidePrefix = state.activeSide === "obverse" ? "obv" : "rev";
      const newOp = {
        id: generateUniqueId(`${sidePrefix}_op_param`, allOps),
        name: "Parametric Curve Engraving",
        enabled: true,
        tool_id: prefTool.id,
        strategy: "parametric_curve",
        cut_direction: "default",
        radial_direction: "default",
        stepover: 0.08,
        max_stepdown: 0.08,
        stock_to_leave_z: 0,
        stock_to_leave_xy: 0,
        rest_machining: false,
        smart_multi_depth: false,
        skip_finished_areas: false,
        finish_unreachable_regions: false,
        chamfer_rim_to_edge: false,
        face_rim_mode: "single_ring",
        face_rim_stepover: null,
        face_final_stepover: null,
        face_final_stepdown: null,
        face_final_feed_xy: null,
        area_mask_enabled: false,
        area_mask_mode: "polar",
        area_mask_r_min: null,
        area_mask_r_max: null,
        area_mask_angle_min_deg: null,
        area_mask_angle_max_deg: null,
        area_mask_x_min: null,
        area_mask_x_max: null,
        area_mask_y_min: null,
        area_mask_y_max: null,
        rest_threshold: 0.02,
        raster_angle_deg: 0,
        spiral_outside_in: false,
        rpm: 13000,
        feed_xy: 260,
        feed_z: 80,
      };
      applyToolPresetToOp(newOp, prefTool, state.project.blank.material_preset);
      if (typeof normalizeParametricOpFields === "function") {
        normalizeParametricOpFields(newOp);
      }
      ops.push(newOp);
      state.collapsedOps.delete(newOp.id);
      syncActiveOpsToOppositeIfLinked();
      invalidateActiveAndSyncedOpsFrom(ops.length - 1);
      renderOperationsList();
      syncProjectToServer();
      if (typeof scheduleParametricPreview === "function") {
        scheduleParametricPreview(newOp, { delayMs: 80, runScript: true });
      }
    });
  }

  document.getElementById("btnAddOp").addEventListener("click", () => {
    const ops = getSideOps();
    const defTool = state.project.tools[state.project.tools.length - 1] || state.project.tools[0];
    const allOps = [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ];
    const sidePrefix = state.activeSide === "obverse" ? "obv" : "rev";
    const newOp = {
      id: generateUniqueId(`${sidePrefix}_op`, allOps),
      name: "Additional Detail Pass",
      enabled: true,
      tool_id: defTool.id,
      strategy: "rest_detail",
      cut_direction: "default",
      radial_direction: "default",
      stepover: 0.05,
      max_stepdown: 0.08,
      stock_to_leave_z: 0,
      stock_to_leave_xy: 0,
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
      area_mask_mode: "polar",
      area_mask_r_min: null,
      area_mask_r_max: null,
      area_mask_angle_min_deg: null,
      area_mask_angle_max_deg: null,
      area_mask_x_min: null,
      area_mask_x_max: null,
      area_mask_y_min: null,
      area_mask_y_max: null,
      rest_threshold: 0.02,
      raster_angle_deg: 0,
      spiral_outside_in: false,
      rpm: 12000,
      feed_xy: 300,
      feed_z: 100,
    };
    applyToolPresetToOp(newOp, defTool, state.project.blank.material_preset);
    ops.push(newOp);
    state.collapsedOps.delete(newOp.id);
    syncActiveOpsToOppositeIfLinked();
    invalidateActiveAndSyncedOpsFrom(ops.length - 1);
    renderOperationsList();
    syncProjectToServer();
  });

  document.getElementById("btnExpandAllTools").addEventListener("click", () => {
    state.collapsedToolGroups.clear();
    state.collapsedTools.clear();
    renderToolLibrary();
  });

  document.getElementById("btnCollapseAllTools").addEventListener("click", () => {
    const tools = state.project?.tools || [];
    const anyExpandedCard = tools.some(
      (t) => !state.collapsedTools.has(t.id) && !state.collapsedToolGroups.has(getToolCategory(t))
    );
    tools.forEach((t) => state.collapsedTools.add(t.id));
    if (!anyExpandedCard) {
      TOOL_CATEGORIES.forEach((c) => state.collapsedToolGroups.add(c.key));
    }
    renderToolLibrary();
  });

  document.getElementById("btnResetMakeraTools").addEventListener("click", resetMakeraDefaultsAction);

  document.getElementById("btnAddTool").addEventListener("click", () => {
    createNewToolForCategory("engraving");
  });

  document.getElementById("btnPreviewRelief").addEventListener("click", refreshReliefPreview);
  document.getElementById("btnGenerate").addEventListener("click", () => {
    if (generateDropdown) generateDropdown.style.display = "none";
    generateToolpathsAction({ forceRegenerate: false });
  });
  document.getElementById("btnGenerateSmart").addEventListener("click", () => {
    generateDropdown.style.display = "none";
    generateToolpathsAction({ forceRegenerate: false });
  });
  document.getElementById("btnForceRegenerateAll").addEventListener("click", () => {
    generateDropdown.style.display = "none";
    generateToolpathsAction({ forceRegenerate: true });
  });
  const btnCancelGenerate = document.getElementById("btnCancelGenerate");
  if (btnCancelGenerate) {
    btnCancelGenerate.addEventListener("click", cancelToolpathGeneration);
  }

  document.getElementById("chkRestHeatmap").addEventListener("change", rebuildCoinMesh);
  document.getElementById("chkShowCut").addEventListener("change", rebuildToolpathLines);
  document.getElementById("chkShowPreRelief").addEventListener("change", rebuildToolpathLines);
  document.getElementById("chkShowRapids").addEventListener("change", rebuildToolpathLines);

  document.getElementById("btnTimelinePlay").addEventListener("click", () => {
    if (state.timelinePlaying) {
      stopTimelinePlayback();
    } else {
      startTimelinePlayback();
    }
  });
  document.getElementById("timelineSlider").addEventListener("input", (e) => {
    stopTimelinePlayback();
    const val = parseFloat(e.target.value);
    const frac = Number.isFinite(val) ? Math.max(0, Math.min(1, val / 1000)) : 1.0;
    applyTimelineFraction(frac, { syncStage: true });
  });
  document.getElementById("timelineSpeed").addEventListener("change", () => {
    // Speed is read dynamically by stepTimelinePlayback
  });
  document.getElementById("chkShowProbe").addEventListener("change", rebuildProbeOverlay);
  document.getElementById("visualZExag").addEventListener("change", () => {
    rebuildCoinMesh();
    rebuildToolpathLines();
    rebuildProbeOverlay();
    rebuildParametricPreviewLines();
  });

  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setCameraView(btn.dataset.cam);
    });
  });

  const btnCancelAreaSelect = document.getElementById("btnCancelAreaSelect");
  if (btnCancelAreaSelect) {
    btnCancelAreaSelect.addEventListener("click", () => {
      stopAreaMaskDragSelect({ commit: false });
    });
  }

  // Z-Height Origin Probe (Z = 0) Controls
  const handleZProbeChange = async () => {
    readFormIntoProject({ commitFocused: true });
    updateZProbeUI();
    updateHudSummary();
    rebuildProbeOverlay();
    scheduleSyncProjectToServer(0);
    await refreshAutoLevelPreview();
  };

  ["zProbeEnabled", "zProbeLocation", "zProbePausePrompt"].forEach((id) => {
    document.getElementById(id).addEventListener("change", handleZProbeChange);
  });

  ["zProbeX", "zProbeY", "zProbeOffset", "zProbeFastFeed", "zProbeSlowFeed"].forEach((id) => {
    const el = document.getElementById(id);
    el.addEventListener("input", () => {
      readFormIntoProject();
      updateZProbeUI();
      rebuildProbeOverlay();
      scheduleSyncProjectToServer(250);
    });
    el.addEventListener("change", async (e) => {
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);
      await handleZProbeChange();
    });
  });

  document.getElementById("btnZProbeBareCoin").addEventListener("click", async () => {
    document.getElementById("zProbeOffset").value = "0.00";
    await handleZProbeChange();
  });

  document.querySelectorAll('input[name="alMode"]').forEach((r) => {
    r.addEventListener("change", async () => {
      readFormIntoProject({ commitFocused: true });
      updateAutoLevelSubpanels();
      scheduleSyncProjectToServer(0);
      await refreshAutoLevelPreview();
    });
  });

  ["alEdgeMargin", "alClearanceZ", "alG32Points", "alProbeRings", "alOuterPoints", "alProbeFeed", "alProbeDepth"].forEach((id) => {
    document.getElementById(id).addEventListener("change", async (e) => {
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);
      scheduleSyncProjectToServer(0);
      await refreshAutoLevelPreview();
    });
  });

  document.getElementById("btnDownloadProbeNc").addEventListener("click", async () => {
    readFormIntoProject({ commitFocused: true });
    try {
      const req = {
        blank: state.project.blank,
        autolevel: state.project.autolevel,
        side: state.activeSide,
      };
      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      let data;
      if (activeBackend) {
        data = await activeBackend.probeGcode(req);
      } else {
        const res = await fetch("/api/autolevel/probe-gcode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        data = await res.json();
      }
      const blob = new Blob([data.gcode], { type: "text/plain" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = data.filename;
      a.click();
    } catch (err) {
      alert(err.message);
    }
  });

  document.getElementById("btnSampleProbeLog").addEventListener("click", async () => {
    await refreshAutoLevelPreview();
    const pts = state.autolevelPreview.circular_probe.points_xy;
    const lines = pts.map(([wx, wy]) => {
      const mx = 145.2 + wx;
      const my = -92.4 + wy;
      const mz = -18.5 + 0.0024 * wx - 0.0016 * wy - 0.018 * ((wx * wx + wy * wy) / 400.0);
      return `[PRB:${mx.toFixed(4)},${my.toFixed(4)},${mz.toFixed(4)}:1]`;
    });
    document.getElementById("probeLogInput").value = lines.join("\n");
    document.getElementById("btnParseProbeLog").click();
  });

  document.getElementById("btnParseProbeLog").addEventListener("click", async () => {
    readFormIntoProject({ commitFocused: true });
    const logText = document.getElementById("probeLogInput").value;
    try {
      const req = {
        blank_diameter: state.project.blank.diameter,
        autolevel: state.project.autolevel,
        side: state.activeSide,
        log_text: logText,
      };
      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      let data;
      if (activeBackend) {
        data = await activeBackend.parseProbeLog(req);
      } else {
        const res = await fetch("/api/autolevel/parse-log", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        data = await res.json();
        if (!res.ok) {
          alert(data.detail || "Failed to parse probe log");
          return;
        }
      }
      if (state.activeSide === "obverse") state.project.autolevel.measurements_obverse = data.measurements;
      else state.project.autolevel.measurements_reverse = data.measurements;
      await refreshAutoLevelPreview();
    } catch (err) {
      alert(err.message || "Failed to parse probe log");
    }
  });

  document.getElementById("z1ConnType").addEventListener("change", (e) => {
    const v = e.target.value;
    document.getElementById("z1SerialRow").style.display = v === "serial" ? "flex" : "none";
    document.getElementById("z1WifiRow").style.display = v === "wifi" ? "grid" : "none";
  });

  document.getElementById("btnRefreshPorts").addEventListener("click", refreshSerialPorts);

  document.getElementById("btnZ1Connect").addEventListener("click", async () => {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend && !activeBackend.machine) {
      alert("Live Makera Z1 connection is unavailable in Web-Only mode.");
      return;
    }
    const cType = document.getElementById("z1ConnType").value;
    const req = {
      connection_type: cType,
      serial_port: document.getElementById("z1SerialPort").value || "COM3",
      wifi_host: document.getElementById("z1WifiHost").value || "192.168.1.100",
      wifi_port: parseInt(document.getElementById("z1WifiPort").value, 10) || 2222,
    };
    try {
      let data;
      if (activeBackend?.machine) {
        data = await activeBackend.machine.connect(req);
      } else {
        const res = await fetch("/api/machine/connect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        data = await res.json();
        if (!res.ok) {
          alert(data.detail || "Failed to connect to Makera Z1");
          return;
        }
      }
      updateMachineStatusUI(data);
    } catch (err) {
      alert(err.message || "Failed to connect to Makera Z1");
    }
  });

  document.getElementById("btnZ1Disconnect").addEventListener("click", async () => {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend && !activeBackend.machine) return;
    try {
      const data = activeBackend?.machine
        ? await activeBackend.machine.disconnect()
        : await (await fetch("/api/machine/disconnect", { method: "POST" })).json();
      updateMachineStatusUI(data);
    } catch (err) {
      alert(err.message || "Failed to disconnect Makera Z1");
    }
  });

  document.getElementById("btnStartLiveProbe").addEventListener("click", async () => {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend && !activeBackend.machine) {
      alert("Live Makera Z1 probing is unavailable in Web-Only mode.");
      return;
    }
    readFormIntoProject({ commitFocused: true });
    const req = {
      blank_diameter: state.project.blank.diameter,
      autolevel: state.project.autolevel,
      side: state.activeSide,
    };
    try {
      let data;
      if (activeBackend?.machine) {
        data = await activeBackend.machine.startProbe(req);
      } else {
        const res = await fetch("/api/machine/probe/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(req),
        });
        data = await res.json();
        if (!res.ok) {
          alert(data.detail || "Cannot start live probe");
          return;
        }
      }
      updateMachineStatusUI(data);
      startPollingLiveProbe();
    } catch (err) {
      alert(err.message || "Cannot start live probe");
    }
  });

  document.getElementById("btnAbortLiveProbe").addEventListener("click", async () => {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    if (activeBackend && !activeBackend.machine) return;
    try {
      const data = activeBackend?.machine
        ? await activeBackend.machine.abortProbe()
        : await (await fetch("/api/machine/probe/abort", { method: "POST" })).json();
      updateMachineStatusUI(data);
    } catch (err) {
      alert(err.message || "Failed to abort live probe");
    }
  });

  // Post-Processor Controls
  ["postToolMode", "postWarmup", "postAirAssist", "postReturnG28"].forEach((id) => {
    document.getElementById(id).addEventListener("change", (e) => {
      readFormIntoProject({ commitFocused: true });
      normalizeCommittedInput(e.target, id);
      scheduleSyncProjectToServer(0);
    });
  });

  document.getElementById("postIncludeThumbnail").addEventListener("change", (e) => {
    const include = Boolean(e.target.checked);
    if (state.project && state.project.post) {
      state.project.post.include_thumbnail = include;
    }
    document.getElementById("modalIncludeThumbnail").checked = include;
    syncProjectToServer();
  });

  document.getElementById("modalIncludeThumbnail").addEventListener("change", async (e) => {
    const include = Boolean(e.target.checked);
    document.getElementById("postIncludeThumbnail").checked = include;
    if (state.project && state.project.post) {
      state.project.post.include_thumbnail = include;
    }
    syncProjectToServer();
    if (state.project) {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });

  const modalIncludeCoincamTagsEl = document.getElementById("modalIncludeCoincamTags");
  if (modalIncludeCoincamTagsEl) {
    modalIncludeCoincamTagsEl.addEventListener("change", async (e) => {
      const include = Boolean(e.target.checked);
      if (state.project && state.project.post) {
        state.project.post.include_coincam_tags = include;
      }
      scheduleSyncProjectToServer(0);
      if (state.project) {
        await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
      }
    });
  }

  document.getElementById("modalZeroAtPostFacingRim").addEventListener("change", async (e) => {
    state.exportZeroAtPostFacingRim = Boolean(e.target.checked);
    syncZeroAtPostFacingRimControls();
    if (state.project) {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });

  document.getElementById("subsetZeroAtPostFacingRim").addEventListener("change", (e) => {
    state.exportZeroAtPostFacingRim = Boolean(e.target.checked);
    syncZeroAtPostFacingRimControls();
  });

  document.getElementById("z1ZeroAtPostFacingRim")?.addEventListener("change", async (e) => {
    state.exportZeroAtPostFacingRim = Boolean(e.target.checked);
    syncZeroAtPostFacingRimControls();
    renderZ1ExportScopeSummary();
    const gm = document.getElementById("gcodeModal");
    if (state.project && gm && gm.style.display !== "none") {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });

  document.getElementById("z1AutoZProbe")?.addEventListener("change", () => {
    syncZ1ProbeInputs();
  });

  document.getElementById("subsetSkipToolChange")?.addEventListener("change", (e) => {
    state.exportSkipToolChange = Boolean(e.target.checked);
    syncZeroAtPostFacingRimControls();
  });
  document.getElementById("modalSkipToolChange")?.addEventListener("change", async (e) => {
    state.exportSkipToolChange = Boolean(e.target.checked);
    syncZeroAtPostFacingRimControls();
    if (state.project) {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });
  document.getElementById("z1SkipToolChange")?.addEventListener("change", async (e) => {
    state.exportSkipToolChange = Boolean(e.target.checked);
    syncZeroAtPostFacingRimControls();
    renderZ1ExportScopeSummary();
    const gm = document.getElementById("gcodeModal");
    if (state.project && gm && gm.style.display !== "none") {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });

  const parseExportZOffsetInput = (el) => {
    const raw = String(el?.value ?? "").trim();
    if (raw === "" || raw === "-" || raw === "." || raw === "-.") return null;
    const val = Number(raw);
    if (!Number.isFinite(val)) return null;
    return Math.max(-10, Math.min(10, val));
  };

  document.getElementById("subsetExportZOffset").addEventListener("input", (e) => {
    const parsed = parseExportZOffsetInput(e.target);
    if (parsed !== null) state.exportZOffsetMm = parsed;
  });
  document.getElementById("subsetExportZOffset").addEventListener("change", (e) => {
    const parsed = parseExportZOffsetInput(e.target);
    state.exportZOffsetMm = parsed ?? 0.0;
    syncZeroAtPostFacingRimControls();
  });

  document.getElementById("modalExportZOffset").addEventListener("input", (e) => {
    const parsed = parseExportZOffsetInput(e.target);
    if (parsed !== null) state.exportZOffsetMm = parsed;
  });
  document.getElementById("modalExportZOffset").addEventListener("change", async (e) => {
    const parsed = parseExportZOffsetInput(e.target);
    state.exportZOffsetMm = parsed ?? 0.0;
    syncZeroAtPostFacingRimControls();
    if (state.project) {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });

  document.getElementById("z1ExportZOffset")?.addEventListener("input", (e) => {
    const parsed = parseExportZOffsetInput(e.target);
    if (parsed !== null) {
      state.exportZOffsetMm = parsed;
      renderZ1ExportScopeSummary();
    }
  });
  document.getElementById("z1ExportZOffset")?.addEventListener("change", async (e) => {
    const parsed = parseExportZOffsetInput(e.target);
    state.exportZOffsetMm = parsed ?? 0.0;
    syncZeroAtPostFacingRimControls();
    renderZ1ExportScopeSummary();
    const gm = document.getElementById("gcodeModal");
    if (state.project && gm && gm.style.display !== "none") {
      await refreshExportGcodeModal({ openModal: false, preserveActiveTab: true, freshCapture: false });
    }
  });

  const exportAllComputedAction = async () => {
    if (exportDropdown) exportDropdown.style.display = "none";
    state.activeExportFilter = null;
    state.lastExportThumbnailB64 = null;
    state.exportZeroAtPostFacingRim = false;
    state.exportZOffsetMm = 0.0;
    state.exportSkipToolChange = false;
    await refreshExportGcodeModal({ openModal: true, preserveActiveTab: false, freshCapture: true });
  };

  document.getElementById("btnExportGcode").addEventListener("click", exportAllComputedAction);
  document.getElementById("btnExportAllComputed").addEventListener("click", exportAllComputedAction);
  document.getElementById("btnExportSubsetDialog").addEventListener("click", () => {
    if (exportDropdown) exportDropdown.style.display = "none";
    openExportSubsetModal();
  });
  document.getElementById("btnExportAnisoSvg")?.addEventListener("click", async () => {
    if (exportDropdown) exportDropdown.style.display = "none";
    await exportAnisotropicSvgAction({ opId: null, includeOutline: true });
  });

  document.getElementById("btnOpenZCalModal")?.addEventListener("click", () => {
    if (exportDropdown) exportDropdown.style.display = "none";
    openZCalModal();
  });
  document.getElementById("btnZ1OpenZCal")?.addEventListener("click", () => {
    closeZ1SendModal();
    openZCalModal();
  });
  const zCalModalEl = document.getElementById("zCalModal");
  if (zCalModalEl) {
    zCalModalEl.addEventListener("click", (e) => {
      if (e.target === zCalModalEl) closeZCalModal();
    });
  }
  document.getElementById("btnCloseZCalModal")?.addEventListener("click", () => closeZCalModal());
  document.getElementById("btnCloseZCalModal2")?.addEventListener("click", () => closeZCalModal());
  for (const id of [
    "zCalToolId",
    "zCalRefSurface",
    "zCalPatchX",
    "zCalPatchY",
    "zCalPatchDiameter",
    "zCalStartOffset",
    "zCalEndOffset",
    "zCalStepMm",
    "zCalPauseMode",
    "zCalZeroAtPostFacingRim",
    "zCalSkipToolChange",
  ]) {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener("input", () => updateZCalStepReadout());
      el.addEventListener("change", () => updateZCalStepReadout());
    }
  }
  document.getElementById("btnZCalPreview")?.addEventListener("click", () => generateZCalAction({ download: false }));
  document.getElementById("btnZCalDownload")?.addEventListener("click", () => generateZCalAction({ download: true }));
  document.getElementById("btnZCalSendToZ1")?.addEventListener("click", () => sendZCalToZ1Action());

  const btnImportNc = document.getElementById("btnImportNc");
  const ncImportInput = document.getElementById("ncImportInput");
  if (btnImportNc && ncImportInput) {
    btnImportNc.addEventListener("click", () => {
      if (exportDropdown) exportDropdown.style.display = "none";
      ncImportInput.value = "";
      ncImportInput.click();
    });
    ncImportInput.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      await importNcToCacheAction(file);
    });
  }

  const exportSubsetModal = document.getElementById("exportSubsetModal");
  const closeSubsetModal = () => {
    exportSubsetModal.style.display = "none";
  };
  document.getElementById("btnCloseSubsetModal").addEventListener("click", () => closeSubsetModal());
  document.getElementById("btnCloseSubsetModalX").addEventListener("click", () => closeSubsetModal());
  exportSubsetModal.addEventListener("click", (e) => {
    if (e.target === exportSubsetModal) closeSubsetModal();
  });

  document.getElementById("btnSubsetSelectAll").addEventListener("click", () => {
    const entries = getComputedOperationsForSide(state.activeSide);
    const rec = ensureSubsetSelectionRecord(state.activeSide, entries);
    entries.forEach((entry) => rec.selected.add(entry.op_id));
    renderExportSubsetModalList();
  });

  document.getElementById("btnSubsetSelectNone").addEventListener("click", () => {
    const entries = getComputedOperationsForSide(state.activeSide);
    const rec = ensureSubsetSelectionRecord(state.activeSide, entries);
    rec.selected.clear();
    renderExportSubsetModalList();
  });

  document.getElementById("btnConfirmSubsetExport").addEventListener("click", async () => {
    const entries = getComputedOperationsForSide(state.activeSide);
    if (entries.length === 0) {
      closeSubsetModal();
      showToast("No computed toolpaths yet for this side — click Generate Toolpaths first.");
      return;
    }
    const rec = ensureSubsetSelectionRecord(state.activeSide, entries);
    const selectedOpIds = entries
      .filter((entry) => rec.selected.has(entry.op_id))
      .map((entry) => entry.op_id);
    if (selectedOpIds.length === 0) return;

    closeSubsetModal({ resetZero: false });
    state.activeExportFilter = {
      side: state.activeSide,
      selectedOpIds,
      totalComputed: entries.length,
      onlyCached: true,
    };
    state.lastExportThumbnailB64 = null;
    await refreshExportGcodeModal({ openModal: true, preserveActiveTab: false, freshCapture: true });
  });

  const gcodeModal = document.getElementById("gcodeModal");
  const closeModal = () => {
    gcodeModal.style.display = "none";
    state.lastExportThumbnailB64 = null;
    state.activeExportFilter = null;
  };
  document.getElementById("btnCloseModal").addEventListener("click", closeModal);
  document.getElementById("btnCloseModal2").addEventListener("click", closeModal);
  gcodeModal.addEventListener("click", (e) => {
    if (e.target === gcodeModal) closeModal();
  });

  // Send to Makera Z1 wiring
  const btnSendToZ1 = document.getElementById("btnSendToZ1");
  if (btnSendToZ1) {
    btnSendToZ1.addEventListener("click", () => {
      if (exportDropdown) exportDropdown.style.display = "none";
      openZ1SendModal({ source: "topbar" });
    });
  }
  const btnModalSendToZ1 = document.getElementById("btnModalSendToZ1");
  if (btnModalSendToZ1) {
    btnModalSendToZ1.addEventListener("click", () => {
      openZ1SendModal({ source: "gcodeModal" });
    });
  }
  const z1SendModal = document.getElementById("z1SendModal");
  if (z1SendModal) {
    z1SendModal.addEventListener("click", (e) => {
      if (e.target === z1SendModal) closeZ1SendModal();
    });
  }
  const btnCloseZ1SendModal = document.getElementById("btnCloseZ1SendModal");
  if (btnCloseZ1SendModal) {
    btnCloseZ1SendModal.addEventListener("click", closeZ1SendModal);
  }
  const btnCloseZ1SendModal2 = document.getElementById("btnCloseZ1SendModal2");
  if (btnCloseZ1SendModal2) {
    btnCloseZ1SendModal2.addEventListener("click", closeZ1SendModal);
  }
  const btnZ1RefreshStatus = document.getElementById("btnZ1RefreshStatus");
  if (btnZ1RefreshStatus) {
    btnZ1RefreshStatus.addEventListener("click", () => {
      const urlEl = document.getElementById("z1MonitorUrlInput");
      if (urlEl) saveZ1MonitorUrl(urlEl.value);
      refreshZ1Status({ silent: false });
    });
  }
  const z1MonitorUrlInput = document.getElementById("z1MonitorUrlInput");
  if (z1MonitorUrlInput) {
    z1MonitorUrlInput.addEventListener("change", () => {
      saveZ1MonitorUrl(z1MonitorUrlInput.value);
      refreshZ1Status({ silent: false });
    });
  }
  const z1ProbeModeEl = document.getElementById("z1ProbeMode");
  if (z1ProbeModeEl) {
    z1ProbeModeEl.addEventListener("change", () => {
      syncZ1ProbeInputs();
    });
  }
  const btnZ1CancelUpload = document.getElementById("btnZ1CancelUpload");
  if (btnZ1CancelUpload) {
    btnZ1CancelUpload.addEventListener("click", () => {
      cancelActiveZ1Upload();
    });
  }
  const btnZ1UploadOnly = document.getElementById("btnZ1UploadOnly");
  if (btnZ1UploadOnly) {
    btnZ1UploadOnly.addEventListener("click", () => {
      submitZ1Job({ start: false });
    });
  }
  const btnZ1UploadAndRun = document.getElementById("btnZ1UploadAndRun");
  if (btnZ1UploadAndRun) {
    btnZ1UploadAndRun.addEventListener("click", () => {
      submitZ1Job({ start: true });
    });
  }

  document.getElementById("btnConfirmDownload").addEventListener("click", async () => {
    try {
      readFormIntoProject({ commitFocused: true });
      const includeThumb = state.project.post.include_thumbnail !== false;
      let thumbB64 = null;
      if (includeThumb) {
        if (!state.lastExportThumbnailB64) {
          state.lastExportThumbnailB64 = captureViewportThumbnailBase64();
        }
        thumbB64 = state.lastExportThumbnailB64;
      }
      const activeFilter =
        state.activeExportFilter && state.activeExportFilter.side === state.activeSide
          ? state.activeExportFilter
          : null;
      const payload = {
        project: state.project,
        side: state.activeSide,
        thumbnail_png_b64: includeThumb ? thumbB64 : null,
        zero_at_post_facing_rim: Boolean(state.exportZeroAtPostFacingRim),
        z_offset_mm: Number(state.exportZOffsetMm) || 0.0,
        include_coincam_tags: state.project.post.include_coincam_tags !== false,
        skip_tool_change: Boolean(state.exportSkipToolChange),
      };
      if (activeFilter) {
        payload.selected_op_ids = activeFilter.selectedOpIds;
        payload.only_cached = Boolean(activeFilter.onlyCached);
      }
      const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
      let blob;
      let fname;
      if (activeBackend) {
        const dl = await activeBackend.downloadGcode(payload);
        blob = dl.blob;
        fname = dl.filename || `coincam_${state.activeSide}.nc`;
      } else {
        const res = await fetch("/api/download-gcode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          let detail = "G-code download failed";
          try {
            const err = await res.json();
            detail = err.detail || detail;
          } catch (_) {
            // ignore parse failure
          }
          throw new Error(detail);
        }
        blob = await res.blob();
        const disp = res.headers.get("Content-Disposition") || "";
        const match = disp.match(/filename="([^"]+)"/);
        fname = match ? match[1] : `coincam_${state.activeSide}.nc`;
      }
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = fname;
      a.click();
      closeModal();
    } catch (err) {
      alert(err.message);
    }
  });
}

function captureViewportThumbnailBase64() {
  const srcCanvas = renderer?.domElement;
  if (!srcCanvas || !renderer || !scene || !camera) return null;

  const W = 800;
  const H = 600;
  let offscreen;
  let ctx;
  try {
    offscreen = document.createElement("canvas");
    offscreen.width = W;
    offscreen.height = H;
    ctx = offscreen.getContext("2d");
    if (!ctx || typeof ctx.fillRect !== "function" || typeof ctx.drawImage !== "function") {
      return null;
    }
  } catch {
    return null;
  }

  // 1. Save full scene/camera/controls/renderer state so live viewport never jumps or flickers
  const prevPos = camera.position?.clone
    ? camera.position.clone()
    : { x: camera.position.x, y: camera.position.y, z: camera.position.z };
  const prevQuat = camera.quaternion?.clone
    ? camera.quaternion.clone()
    : camera.quaternion
      ? {
          x: camera.quaternion.x,
          y: camera.quaternion.y,
          z: camera.quaternion.z,
          w: camera.quaternion.w,
        }
      : null;
  const prevRot = camera.rotation?.clone ? camera.rotation.clone() : null;
  const prevUp = camera.up?.clone
    ? camera.up.clone()
    : { x: camera.up.x, y: camera.up.y, z: camera.up.z };
  const prevZoom = Number.isFinite(camera.zoom) ? camera.zoom : 1;
  const prevAspect = Number.isFinite(camera.aspect) ? camera.aspect : 1;
  const prevNear = Number.isFinite(camera.near) ? camera.near : 0.2;
  const prevFar = Number.isFinite(camera.far) ? camera.far : 1000;

  const prevTarget = controls?.target
    ? controls.target.clone
      ? controls.target.clone()
      : { x: controls.target.x, y: controls.target.y, z: controls.target.z }
    : null;

  const prevPixelRatio =
    typeof renderer.getPixelRatio === "function" ? renderer.getPixelRatio() : 1;
  const prevSize = typeof THREE.Vector2 === "function" ? new THREE.Vector2() : { x: 0, y: 0 };
  if (typeof renderer.getSize === "function") {
    renderer.getSize(prevSize);
  }
  const restoreW =
    Number(prevSize.x) > 0
      ? Number(prevSize.x)
      : Number(srcCanvas.clientWidth) || Number(srcCanvas.width) || W;
  const restoreH =
    Number(prevSize.y) > 0
      ? Number(prevSize.y)
      : Number(srcCanvas.clientHeight) || Number(srcCanvas.height) || H;

  const savedVisibility = new Map();
  const setTempVisible = (obj, vis) => {
    if (!obj || typeof obj !== "object") return;
    if (!savedVisibility.has(obj)) {
      savedVisibility.set(obj, obj.visible ?? true);
    }
    obj.visible = vis;
  };
  const isLightObj = (obj) =>
    Boolean(
      obj &&
        (obj.isLight ||
          obj === hemiLight ||
          obj === keyLight ||
          obj === fillLight ||
          (typeof THREE.Light === "function" && obj instanceof THREE.Light))
    );
  const isLineHelperObj = (obj) =>
    Boolean(
      obj &&
        (obj.isLine ||
          obj.isLineSegments ||
          (typeof THREE.Line === "function" && obj instanceof THREE.Line) ||
          (typeof THREE.LineSegments === "function" && obj instanceof THREE.LineSegments))
    );

  try {
    // Hide all non-coin overlays/helpers (toolpaths, probe overlays, reference grid, axes, guide rings)
    for (const helper of [toolpathGroup, probeGroup, refGrid, axesHelper]) {
      setTempVisible(helper, false);
    }
    if (Array.isArray(scene.children)) {
      for (const child of scene.children) {
        if (child === coinGroup) {
          setTempVisible(coinGroup, true);
        } else if (!isLightObj(child)) {
          setTempVisible(child, false);
        }
      }
    }
    setTempVisible(coinGroup, true);
    if (coinGroup && Array.isArray(coinGroup.children)) {
      for (const child of coinGroup.children) {
        if (isLineHelperObj(child)) {
          setTempVisible(child, false);
        }
      }
    }

    // 2. Position camera directly top-down (+Z looking straight down at (0, 0, 0)) & fill 96% of 800x600 height
    const fallbackRadius = Math.max(1, 0.5 * (Number(state?.project?.blank?.diameter) || 40));
    const fallbackThickness = Math.max(0.5, Number(state?.project?.blank?.thickness) || 3);
    let coinRadius = fallbackRadius;
    let maxZ = 0;
    let minZ = -fallbackThickness;

    if (typeof THREE.Box3 === "function" && coinGroup) {
      const box = new THREE.Box3();
      if (typeof box.expandByObject === "function" && Array.isArray(coinGroup.children)) {
        coinGroup.updateMatrixWorld?.(true);
        for (const child of coinGroup.children) {
          if (child && child.visible !== false && !isLineHelperObj(child)) {
            box.expandByObject(child);
          }
        }
      }
      if (
        (!box.min || !Number.isFinite(box.min.x) || box.min.x > box.max.x) &&
        typeof box.setFromObject === "function"
      ) {
        box.setFromObject(coinGroup);
      }
      if (
        box &&
        box.min &&
        box.max &&
        Number.isFinite(box.min.x) &&
        Number.isFinite(box.max.x) &&
        Number.isFinite(box.min.y) &&
        Number.isFinite(box.max.y) &&
        box.max.x > box.min.x &&
        box.max.y > box.min.y
      ) {
        const rx = Math.max(
          Math.abs(box.min.x),
          Math.abs(box.max.x),
          0.5 * (box.max.x - box.min.x)
        );
        const ry = Math.max(
          Math.abs(box.min.y),
          Math.abs(box.max.y),
          0.5 * (box.max.y - box.min.y)
        );
        const rBox = Math.max(rx, ry);
        if (rBox > 0.1) {
          coinRadius = rBox;
        }
        if (Number.isFinite(box.max.z)) maxZ = box.max.z;
        if (Number.isFinite(box.min.z)) minZ = box.min.z;
      }
    }

    const fovDeg = Number(camera.fov) || 38;
    const fovRad = THREE.MathUtils?.degToRad
      ? THREE.MathUtils.degToRad(fovDeg)
      : (fovDeg * Math.PI) / 180;
    const halfFovTan = Math.max(1e-4, Math.tan(fovRad * 0.5));
    const fillFraction = 0.96;
    const halfHeightAtTopZ = coinRadius / fillFraction;
    const dist = maxZ + halfHeightAtTopZ / halfFovTan;
    const coinDepthSpan = Math.max(fallbackThickness, maxZ - minZ);

    camera.aspect = W / H;
    camera.zoom = 1;
    camera.near = Math.max(0.1, dist - maxZ - coinDepthSpan - 5);
    camera.far = Math.max(camera.near + 50, dist - minZ + 50);
    camera.up.set(0, 1, 0);
    camera.position.set(0, 0, dist);
    camera.lookAt(0, 0, 0);
    if (typeof camera.updateMatrixWorld === "function") camera.updateMatrixWorld(true);
    if (typeof camera.updateProjectionMatrix === "function") camera.updateProjectionMatrix();

    if (typeof renderer.setPixelRatio === "function") renderer.setPixelRatio(1);
    if (typeof renderer.setSize === "function") renderer.setSize(W, H, false);
    renderer.render(scene, camera);

    ctx.fillStyle = "#11151d";
    ctx.fillRect(0, 0, W, H);
    ctx.drawImage(srcCanvas, 0, 0, W, H);

    if (typeof offscreen.toDataURL !== "function") return null;
    const dataUrl = offscreen.toDataURL("image/png");
    if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:image/png;base64,")) {
      return null;
    }
    const b64 = dataUrl.slice("data:image/png;base64,".length).trim();
    return b64.length > 0 ? b64 : null;
  } catch {
    return null;
  } finally {
    // 3. Restore all visibility flags, renderer size/pixelRatio, camera, controls, and live buffer
    for (const [obj, vis] of savedVisibility.entries()) {
      obj.visible = vis;
    }

    if (typeof renderer.setPixelRatio === "function") {
      renderer.setPixelRatio(prevPixelRatio);
    }
    if (typeof renderer.setSize === "function") {
      renderer.setSize(restoreW, restoreH, false);
    }

    if (camera.position?.copy && prevPos) camera.position.copy(prevPos);
    else if (camera.position && prevPos) {
      camera.position.set(prevPos.x, prevPos.y, prevPos.z);
    }

    if (camera.up?.copy && prevUp) camera.up.copy(prevUp);
    else if (camera.up && prevUp) {
      camera.up.set(prevUp.x, prevUp.y, prevUp.z);
    }

    if (prevRot && camera.rotation?.copy) {
      camera.rotation.copy(prevRot);
    }
    if (prevQuat && camera.quaternion?.copy) {
      camera.quaternion.copy(prevQuat);
    } else if (prevQuat && camera.quaternion) {
      camera.quaternion.x = prevQuat.x;
      camera.quaternion.y = prevQuat.y;
      camera.quaternion.z = prevQuat.z;
      camera.quaternion.w = prevQuat.w;
    }

    camera.zoom = prevZoom;
    camera.aspect = prevAspect;
    camera.near = prevNear;
    camera.far = prevFar;
    if (typeof camera.updateMatrixWorld === "function") camera.updateMatrixWorld(true);
    if (typeof camera.updateProjectionMatrix === "function") camera.updateProjectionMatrix();

    if (controls?.target && prevTarget) {
      if (typeof controls.target.copy === "function") {
        controls.target.copy(prevTarget);
      } else if (typeof controls.target.set === "function") {
        controls.target.set(prevTarget.x, prevTarget.y, prevTarget.z);
      } else {
        controls.target.x = prevTarget.x;
        controls.target.y = prevTarget.y;
        controls.target.z = prevTarget.z;
      }
    }

    try {
      renderer.render(scene, camera);
    } catch {
      // Ignore secondary error during cleanup render
    }
  }
}

function getComputedOperationsForSide(sideName) {
  const camSide = state.camData?.[sideName];
  if (!camSide || !Array.isArray(camSide.operations) || camSide.operations.length === 0) {
    return [];
  }
  const sideOps = getOpsForSide(sideName);
  const orderMap = new Map(sideOps.map((o, idx) => [o.id, idx]));
  return camSide.operations
    .slice()
    .sort(
      (a, b) =>
        (orderMap.has(a.op_id) ? orderMap.get(a.op_id) : 9999) -
        (orderMap.has(b.op_id) ? orderMap.get(b.op_id) : 9999)
    );
}

function ensureSubsetSelectionRecord(sideName, computedEntries) {
  let rec = state.exportSubsetSelected[sideName];
  if (!rec) {
    rec = { selected: new Set(), seen: new Set() };
    state.exportSubsetSelected[sideName] = rec;
  }
  const currentIds = new Set(computedEntries.map((e) => e.op_id));
  for (const existingId of Array.from(rec.selected)) {
    if (!currentIds.has(existingId)) {
      rec.selected.delete(existingId);
    }
  }
  for (const entry of computedEntries) {
    if (!rec.seen.has(entry.op_id)) {
      rec.seen.add(entry.op_id);
      rec.selected.add(entry.op_id);
    }
  }
  return rec;
}

function formatEstMinutesLabel(sec) {
  const s = Math.max(0, Number(sec) || 0);
  if (s <= 0) return "0 min";
  const mins = s / 60;
  if (mins < 0.1) return "<0.1 min";
  if (mins < 10) return `~${mins.toFixed(1)} min`;
  return `~${Math.round(mins)} min`;
}

function updateExportSubsetFooterSummary(computedEntries, rec) {
  const totalCount = computedEntries.length;
  let selectedCount = 0;
  let totalSec = 0;
  computedEntries.forEach((entry) => {
    if (rec.selected.has(entry.op_id)) {
      selectedCount += 1;
      totalSec += Number(entry.stats?.estimated_time_sec) || 0;
    }
  });
  const summaryEl = document.getElementById("exportSubsetSummary");
  if (summaryEl) {
    summaryEl.innerHTML =
      selectedCount > 0
        ? `<strong>${selectedCount} of ${totalCount}</strong> path${totalCount === 1 ? "" : "s"} selected · Est. <strong>${formatEstMinutesLabel(totalSec)}</strong> (${formatDuration(totalSec)})`
        : `<strong>0 of ${totalCount}</strong> paths selected — check at least one path to export`;
  }
  const btnConfirm = document.getElementById("btnConfirmSubsetExport");
  if (btnConfirm) {
    btnConfirm.disabled = selectedCount === 0;
  }
}

function renderExportSubsetModalList() {
  const sideName = state.activeSide;
  const entries = getComputedOperationsForSide(sideName);
  const rec = ensureSubsetSelectionRecord(sideName, entries);
  const sideOps = getOpsForSide(sideName);
  const staleSet = state.staleOpIds[sideName];

  const sideBadge = document.getElementById("exportSubsetSideBadge");
  if (sideBadge) {
    sideBadge.textContent = sideName.toUpperCase();
  }

  const computedIds = new Set(entries.map((e) => e.op_id));
  const uncomputedEnabledCount = sideOps.filter(
    (o) => o.enabled && (!computedIds.has(o.id) || (staleSet && staleSet.has(o.id)))
  ).length;
  const infoNote = document.getElementById("exportSubsetInfoNote");
  if (infoNote) {
    if (uncomputedEnabledCount > 0) {
      infoNote.innerHTML = `<strong>${entries.length}</strong> computed pass${entries.length === 1 ? "" : "es"} in memory · <span class="hud-stale-note">${uncomputedEnabledCount} edited/new pass${uncomputedEnabledCount === 1 ? "" : "es"} not yet generated</span>`;
    } else {
      infoNote.innerHTML = `<strong>${entries.length}</strong> computed pass${entries.length === 1 ? "" : "es"} in memory`;
    }
  }

  const listEl = document.getElementById("exportSubsetList");
  listEl.innerHTML = "";

  entries.forEach((entry, idx) => {
    const opCfg = sideOps.find((o) => o.id === entry.op_id);
    const tool = state.project?.tools?.find((t) => t.id === opCfg?.tool_id);
    const stat = entry.stats || {};
    const opName = opCfg?.name || stat.operation_name || entry.op_id;
    const toolBadge = tool
      ? `T${tool.tool_number} · ${tool.name}`
      : stat.tool_name || "Tool";
    const stratKey = opCfg?.strategy || stat.strategy || "";
    const stratLabel = STRATEGY_LABELS[stratKey] || stratKey;
    const cutMeters = ((Number(stat.cut_distance_mm) || 0) / 1000).toFixed(2);
    const rapidMeters = ((Number(stat.rapid_distance_mm) || 0) / 1000).toFixed(2);
    const estSec = Number(stat.estimated_time_sec) || 0;
    const isModified = Boolean(staleSet && staleSet.has(entry.op_id));
    const isDisabledInPipeline = Boolean(opCfg && !opCfg.enabled);
    const checked = rec.selected.has(entry.op_id);

    let statusBadgeHtml = "";
    if (isModified) {
      statusBadgeHtml = `<span class="op-cache-badge stale" title="Operation parameters were modified since this cached path was computed">↻ Modified</span>`;
    } else if (isDisabledInPipeline) {
      statusBadgeHtml = `<span class="op-cache-badge stale" title="Currently unchecked in Operations pipeline, but cached path is still available">Disabled in pipeline</span>`;
    }

    const row = document.createElement("div");
    row.className = `subset-op-row ${checked ? "is-selected" : "is-unselected"}`;
    row.innerHTML = `
      <label class="subset-op-label">
        <input type="checkbox" class="js-subset-op-check" ${checked ? "checked" : ""} />
        <div class="subset-op-main">
          <div class="subset-op-title-row">
            <span class="subset-op-index">#${idx}</span>
            <span class="subset-op-name">${escapeHtml(opName)}</span>
            ${statusBadgeHtml}
          </div>
          <div class="subset-op-meta">
            <span class="subset-tool-badge">${escapeHtml(toolBadge)}</span>
            ${stratLabel ? `<span class="subset-stat-chip">${escapeHtml(stratLabel)}</span>` : ""}
            <span class="subset-stat-chip">Cut ${cutMeters} m · Rapid ${rapidMeters} m</span>
            <span class="subset-stat-chip">⏱ ${formatEstMinutesLabel(estSec)} (${formatDuration(estSec)})</span>
          </div>
        </div>
      </label>
      <button type="button" class="btn btn-ghost btn-xs subset-from-here-btn js-subset-from-here" title="Select this pass and all remaining computed passes below it">From here ↓</button>
    `;

    const chk = row.querySelector(".js-subset-op-check");
    chk.addEventListener("change", () => {
      if (chk.checked) {
        rec.selected.add(entry.op_id);
      } else {
        rec.selected.delete(entry.op_id);
      }
      row.classList.toggle("is-selected", chk.checked);
      row.classList.toggle("is-unselected", !chk.checked);
      updateExportSubsetFooterSummary(entries, rec);
    });

    const fromHereBtn = row.querySelector(".js-subset-from-here");
    fromHereBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      rec.selected.clear();
      for (let k = idx; k < entries.length; k++) {
        rec.selected.add(entries[k].op_id);
      }
      renderExportSubsetModalList();
    });

    listEl.appendChild(row);
  });

  updateExportSubsetFooterSummary(entries, rec);
}

function syncZeroAtPostFacingRimControls() {
  const checked = Boolean(state.exportZeroAtPostFacingRim);
  const zOffset = Number(state.exportZOffsetMm) || 0.0;
  const faceDepth = Number(getSideSetup()?.face_depth) || 0;
  const hintText = faceDepth > 0 ? `(+${faceDepth.toFixed(2)} mm)` : "";
  for (const [chkId, hintId] of [
    ["subsetZeroAtPostFacingRim", "subsetZeroAtPostFacingRimHint"],
    ["modalZeroAtPostFacingRim", "modalZeroAtPostFacingRimHint"],
    ["z1ZeroAtPostFacingRim", "z1ZeroAtPostFacingRimHint"],
  ]) {
    const chk = document.getElementById(chkId);
    if (chk) chk.checked = checked;
    const hint = document.getElementById(hintId);
    if (hint) hint.textContent = hintText;
  }
  for (const offId of ["subsetExportZOffset", "modalExportZOffset", "z1ExportZOffset"]) {
    const inp = document.getElementById(offId);
    if (inp && (typeof document === "undefined" || document.activeElement !== inp)) {
      inp.value = String(zOffset);
    }
  }
  const skipM6 = Boolean(state.exportSkipToolChange);
  for (const skipId of ["subsetSkipToolChange", "modalSkipToolChange", "z1SkipToolChange"]) {
    const chk = document.getElementById(skipId);
    if (chk) chk.checked = skipM6;
  }
}

function openExportSubsetModal() {
  const entries = getComputedOperationsForSide(state.activeSide);
  if (entries.length === 0) {
    showToast("No computed toolpaths yet for this side — click Generate Toolpaths first.");
    return;
  }
  syncZeroAtPostFacingRimControls();
  renderExportSubsetModalList();
  document.getElementById("exportSubsetModal").style.display = "flex";
}

async function refreshExportGcodeModal({
  openModal = true,
  preserveActiveTab = false,
  freshCapture = false,
} = {}) {
  try {
    readFormIntoProject({ commitFocused: true });
    const includeThumb = state.project.post.include_thumbnail !== false;
    const includeCoincamTags = state.project.post.include_coincam_tags !== false;
    document.getElementById("modalIncludeThumbnail").checked = includeThumb;
    const tagsChkEl = document.getElementById("modalIncludeCoincamTags");
    if (tagsChkEl) tagsChkEl.checked = includeCoincamTags;
    syncZeroAtPostFacingRimControls();

    let thumbB64 = null;
    if (includeThumb) {
      if (freshCapture || !state.lastExportThumbnailB64) {
        state.lastExportThumbnailB64 = captureViewportThumbnailBase64();
      }
      thumbB64 = state.lastExportThumbnailB64;
    }

    const activeFilter =
      state.activeExportFilter && state.activeExportFilter.side === state.activeSide
        ? state.activeExportFilter
        : null;
    const payload = {
      project: state.project,
      side: state.activeSide,
      thumbnail_png_b64: includeThumb ? thumbB64 : null,
      zero_at_post_facing_rim: Boolean(state.exportZeroAtPostFacingRim),
      z_offset_mm: Number(state.exportZOffsetMm) || 0.0,
      include_coincam_tags: includeCoincamTags,
      skip_tool_change: Boolean(state.exportSkipToolChange),
    };
    if (activeFilter) {
      payload.selected_op_ids = activeFilter.selectedOpIds;
      payload.only_cached = Boolean(activeFilter.onlyCached);
    }

    setBusy(true, "Post-processing Makera Z1 G-code...");
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let data;
    if (activeBackend) {
      data = await activeBackend.exportGcode(payload);
    } else {
      const res = await fetch("/api/export-gcode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "G-code export failed");
    }

    const deltaEl = document.getElementById("modalCoincamTagsDelta");
    const tagsLabel =
      document.getElementById("modalIncludeCoincamTagsLabel") || tagsChkEl?.closest("label");
    const baseTagsTitle =
      "Embeds compact ;@COINCAM| operation & role transition comments so this .NC file can be losslessly re-imported into cached toolpaths.";
    const deltaBytes = Number(data?.tag_bytes_delta);
    const bytesWith = Number(data?.bytes_with_tags);
    const bytesWithout = Number(data?.bytes_without_tags);
    if (deltaEl) {
      if (Number.isFinite(deltaBytes) && deltaBytes > 0) {
        deltaEl.textContent = `(+${formatByteSize(deltaBytes)})`;
      } else {
        deltaEl.textContent = "";
      }
    }
    if (tagsLabel) {
      if (
        Number.isFinite(bytesWith) &&
        Number.isFinite(bytesWithout) &&
        Number.isFinite(deltaBytes)
      ) {
        const deltaStr = deltaBytes > 0 ? ` (+${formatByteSize(deltaBytes)})` : "";
        tagsLabel.title = `${baseTagsTitle}\nWith tags: ${formatByteSize(bytesWith)} · Without tags: ${formatByteSize(bytesWithout)}${deltaStr}`;
      } else {
        tagsLabel.title = baseTagsTitle;
      }
    }

    state.exportedFiles = data.files || [];
    if (preserveActiveTab && state.exportedFiles.length > 0) {
      state.activeExportFileIdx = Math.min(
        state.activeExportFileIdx,
        state.exportedFiles.length - 1
      );
    } else {
      state.activeExportFileIdx = 0;
    }
    const sideUpper = state.activeSide.toUpperCase();
    document.getElementById("gcodeModalTitle").textContent = activeFilter
      ? `Makera Z1 G-Code Export (${activeFilter.selectedOpIds.length} of ${activeFilter.totalComputed} paths) — ${sideUpper}`
      : `Makera Z1 G-Code — ${sideUpper}`;
    document.getElementById("gcodeAutoLevelSummary").textContent = formatProbingModalSummary(
      data.auto_level_summary
    );
    renderGcodeModalTabs();
    if (openModal) {
      document.getElementById("gcodeModal").style.display = "flex";
      if (typeof refreshZ1Status === "function") {
        refreshZ1Status({ silent: true });
      }
    }
  } catch (err) {
    alert(err.message);
  } finally {
    setBusy(false);
  }
}

function formatGcodePreviewContent(rawContent) {
  const content = String(rawContent || "");
  const beginMarker = ";(thumbnail_image_begin)";
  const markerIdx = content.indexOf(beginMarker);
  if (markerIdx === -1) {
    return content.length > 35000
      ? content.slice(0, 35000) + "\n\n... (Preview truncated; full G-code included on download) ..."
      : content;
  }

  const gcodePart = content.slice(0, markerIdx).replace(/\s+$/, "");
  const gcodePreview =
    gcodePart.length > 35000
      ? gcodePart.slice(0, 35000) + "\n\n... (Preview truncated; full G-code included on download) ..."
      : gcodePart;

  const thumbLines = content
    .slice(markerIdx)
    .replace(/\r\n/g, "\n")
    .split("\n")
    .filter((ln) => ln.length > 0);
  const endIdx = thumbLines.findIndex((ln) => ln.trim() === ";(thumbnail_image_end)");
  const b64Lines = endIdx > 0 ? thumbLines.slice(1, endIdx) : thumbLines.slice(1);
  const endLine = endIdx >= 0 ? thumbLines[endIdx] : ";(thumbnail_image_end)";

  let compactThumbLines;
  if (b64Lines.length > 3) {
    const omittedCount = b64Lines.length - 3;
    compactThumbLines = [
      beginMarker,
      b64Lines[0],
      b64Lines[1],
      `; ... (${omittedCount} base64 PNG lines omitted in preview — full 800×600 thumbnail included in download) ...`,
      b64Lines[b64Lines.length - 1],
      endLine,
    ];
  } else {
    compactThumbLines = [beginMarker, ...b64Lines, endLine];
  }

  return gcodePreview
    ? `${gcodePreview}\n${compactThumbLines.join("\n")}`
    : compactThumbLines.join("\n");
}

function renderGcodeModalTabs() {
  const tabs = document.getElementById("gcodeFileTabs");
  tabs.innerHTML = "";
  state.exportedFiles.forEach((f, idx) => {
    const b = document.createElement("button");
    b.className = `pill ${idx === state.activeExportFileIdx ? "active" : ""}`;
    b.textContent = f.filename;
    b.addEventListener("click", () => {
      state.activeExportFileIdx = idx;
      renderGcodeModalTabs();
    });
    tabs.appendChild(b);
  });
  const active = state.exportedFiles[state.activeExportFileIdx];
  if (active) {
    if (active.auto_level_summary) {
      document.getElementById("gcodeAutoLevelSummary").textContent = formatProbingModalSummary(
        active.auto_level_summary
      );
    }
    const rawContent = String(active.content || "");
    const hasThumb = rawContent.includes(";(thumbnail_image_begin)");
    document.getElementById("gcodePreviewBox").textContent = formatGcodePreviewContent(rawContent);
    document.getElementById("gcodeLineCount").textContent = `${active.filename} — ${active.line_count.toLocaleString()} G-code lines${hasThumb ? " · 800×600 thumbnail embedded" : ""}`;
  }
}

async function refreshSerialPorts() {
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  if (activeBackend && (!activeBackend.capabilities().hasLiveMachine || !activeBackend.machine)) {
    return;
  }
  const data = activeBackend?.machine
    ? await activeBackend.machine.listPorts()
    : await (await fetch("/api/machine/ports")).json();
  const sel = document.getElementById("z1SerialPort");
  sel.innerHTML = "";
  if (!data.ports || data.ports.length === 0) {
    sel.innerHTML = `<option value="COM3">No USB COM ports detected (COM3)</option>`;
  } else {
    data.ports.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.device;
      opt.textContent = `${p.device} — ${p.description}`;
      sel.appendChild(opt);
    });
  }
}

function updateMachineStatusUI(st) {
  const badge = document.getElementById("z1LiveProbeStatusBadge");
  if (!badge) return;
  if (!st.connected) {
    badge.textContent = "Disconnected";
    return;
  }
  const prb = st.probe;
  if (prb.running) {
    badge.textContent = `Probing Circular Blank: Point ${prb.current_index} / ${prb.total_points}...`;
  } else if (prb.error) {
    badge.textContent = `Error: ${prb.error}`;
  } else if (prb.completed) {
    badge.textContent = `✓ Connected (${st.target}) — Probed ${prb.measurements.length} pts!`;
  } else {
    badge.textContent = `✓ Connected: ${st.target}`;
  }
}

// ============================================================================
// SEND TO MAKERA Z1 (z1-monitor BRIDGE INTEGRATION)
// ============================================================================
function getSavedZ1MonitorUrl() {
  try {
    if (typeof localStorage !== "undefined") {
      const saved = (localStorage.getItem(Z1_MONITOR_URL_STORAGE_KEY) || "").trim();
      if (saved) return saved;
    }
  } catch (_) {
    // ignore storage access errors
  }
  return DEFAULT_Z1_MONITOR_URL;
}

function saveZ1MonitorUrl(url) {
  const clean = String(url || "").trim() || DEFAULT_Z1_MONITOR_URL;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(Z1_MONITOR_URL_STORAGE_KEY, clean);
    }
  } catch (_) {
    // ignore storage access errors
  }
  return clean;
}

function computeZ1RimCenterCoords() {
  const blank = state.project?.blank || {};
  const diameter = Number(blank.diameter) || 40.0;
  const rimMargin = Math.max(0, Number(blank.rim_margin) || 0.0);
  const rMid = Math.max(0, diameter / 2 - rimMargin / 2);
  return { x: Number(rMid.toFixed(3)), y: 0 };
}

function syncZ1ProbeInputs() {
  if (typeof document === "undefined") return;
  const autoProbeEl = document.getElementById("z1AutoZProbe");
  const autoZProbe = autoProbeEl ? Boolean(autoProbeEl.checked) : true;
  const probeSection = document.getElementById("z1ProbeTargetSection");
  const probeWarn = document.getElementById("z1AutoZProbeWarn");
  if (probeSection) {
    probeSection.classList.toggle("is-dimmed", !autoZProbe);
  }
  if (probeWarn) {
    probeWarn.style.display = autoZProbe ? "none" : "block";
  }

  const modeEl = document.getElementById("z1ProbeMode");
  const xEl = document.getElementById("z1ProbeX");
  const yEl = document.getElementById("z1ProbeY");
  const hintEl = document.getElementById("z1ProbeTargetHint");
  const mode = modeEl ? modeEl.value || "origin" : "origin";

  if (mode === "origin") {
    if (xEl) {
      xEl.value = "0.00";
      xEl.readOnly = true;
    }
    if (yEl) {
      yEl.value = "0.00";
      yEl.readOnly = true;
    }
    if (hintEl) {
      hintEl.textContent =
        "Probes at Work Origin (0.00, 0.00 mm). Independent of Z=0 at Post-Facing Rim.";
    }
  } else if (mode === "rim") {
    const rim = computeZ1RimCenterCoords();
    if (xEl) {
      xEl.value = rim.x.toFixed(2);
      xEl.readOnly = true;
    }
    if (yEl) {
      yEl.value = "0.00";
      yEl.readOnly = true;
    }
    if (hintEl) {
      hintEl.textContent = `Probes coin rim center at (${rim.x.toFixed(2)}, 0.00 mm) = (Ø/2 − margin/2, 0). Independent of Z=0 at Post-Facing Rim.`;
    }
  } else {
    if (xEl) {
      xEl.readOnly = false;
      if (xEl.value === "" || !Number.isFinite(Number(xEl.value))) {
        xEl.value = "0.00";
      }
    }
    if (yEl) {
      yEl.readOnly = false;
      if (yEl.value === "" || !Number.isFinite(Number(yEl.value))) {
        yEl.value = "0.00";
      }
    }
    if (hintEl) {
      hintEl.textContent =
        "Probes at custom work coordinates (X, Y) in mm. Independent of Z=0 at Post-Facing Rim.";
    }
  }
}

function renderZ1ExportScopeSummary() {
  if (typeof document === "undefined") return;
  const el = document.getElementById("z1ExportScopeSummary");
  if (!el) return;

  const sideUpper = String(state.activeSide || "obverse").toUpperCase();
  const fromGcodeModal = state.z1ModalSource === "gcodeModal";
  const activeFilter =
    fromGcodeModal &&
    state.activeExportFilter &&
    state.activeExportFilter.side === state.activeSide
      ? state.activeExportFilter
      : null;

  const scopeLabel = activeFilter
    ? `Selected subset (${activeFilter.selectedOpIds.length} of ${activeFilter.totalComputed} cached ops)`
    : "All enabled cached operations";

  const activeFile =
    fromGcodeModal && Array.isArray(state.exportedFiles) && state.exportedFiles.length > 0
      ? state.exportedFiles[state.activeExportFileIdx] || state.exportedFiles[0]
      : null;
  const filePart =
    activeFile && state.exportedFiles.length > 1
      ? ` · File: <code>${escapeHtml(activeFile.filename)}</code> (#${(state.activeExportFileIdx || 0) + 1}/${state.exportedFiles.length})`
      : "";

  const faceDepth = Number(getSideSetup()?.face_depth) || 0;
  const zeroAtRim = Boolean(state.exportZeroAtPostFacingRim);
  const zOffset = Number(state.exportZOffsetMm) || 0;
  const rimShiftLabel = zeroAtRim
    ? `<strong>ON</strong>${faceDepth > 0 ? ` (+${faceDepth.toFixed(2)} mm)` : ""}`
    : "OFF";
  const zOffPart =
    Math.abs(zOffset) > 1e-6
      ? ` · Export Z Offset: <strong>${zOffset > 0 ? "+" : ""}${zOffset.toFixed(2)} mm</strong>`
      : " · Export Z Offset: 0.00 mm";

  el.innerHTML =
    `<div><strong>Export Scope (${escapeHtml(sideUpper)}):</strong> ${escapeHtml(scopeLabel)}${filePart}</div>` +
    `<div class="z1-scope-muted">Z=0 at Post-Facing Rim: ${rimShiftLabel}${zOffPart} · <em>Z-Probe Target below is independent of this shift.</em></div>`;
}

function setZ1SendFeedback(text, level = "info") {
  if (typeof document === "undefined") return;
  const el = document.getElementById("z1SendFeedback");
  if (!el) return;
  const msg = String(text || "").trim();
  if (!msg) {
    el.style.display = "none";
    el.textContent = "";
    el.className = "z1-send-feedback";
    return;
  }
  el.textContent = msg;
  el.className = `z1-send-feedback is-${level}`;
  el.style.display = "block";
}

function setZ1UploadProgress(info) {
  if (typeof document === "undefined") return;
  const box = document.getElementById("z1UploadProgress");
  if (!box) return;
  if (!info) {
    box.style.display = "none";
    const fill = document.getElementById("z1UploadBarFill");
    if (fill) {
      fill.style.width = "0%";
      fill.classList.remove("is-indeterminate", "is-success", "is-warn", "is-error");
    }
    return;
  }
  const stageEl = document.getElementById("z1UploadStage");
  const pctEl = document.getElementById("z1UploadPct");
  const fillEl = document.getElementById("z1UploadBarFill");
  const metaEl = document.getElementById("z1UploadMeta");

  const indeterminate = Boolean(info.indeterminate);
  const rawPct = Number(info.pct);
  const clampedPct = Number.isFinite(rawPct) ? Math.max(0, Math.min(100, rawPct)) : 0;

  if (stageEl) stageEl.textContent = String(info.stageText || "Uploading…");
  if (pctEl) pctEl.textContent = indeterminate ? "…" : `${Math.round(clampedPct)}%`;
  if (fillEl) {
    fillEl.classList.remove("is-indeterminate", "is-success", "is-warn", "is-error");
    if (indeterminate) {
      fillEl.classList.add("is-indeterminate");
      fillEl.style.width = "100%";
    } else {
      fillEl.style.width = `${clampedPct.toFixed(1)}%`;
    }
    if (info.tone === "success") fillEl.classList.add("is-success");
    else if (info.tone === "warn") fillEl.classList.add("is-warn");
    else if (info.tone === "error") fillEl.classList.add("is-error");
  }
  if (metaEl) {
    const meta = String(info.metaText || "").trim();
    metaEl.textContent = meta;
    metaEl.style.display = meta ? "block" : "none";
  }
  box.style.display = "block";
}

function formatZ1Bytes(n) {
  const num = Number(n);
  if (!Number.isFinite(num) || num < 0) return "0 B";
  return typeof formatByteSize === "function" ? formatByteSize(num) : `${Math.round(num)} B`;
}

function describeZ1UploadProgress(task, { start = false, filename = "", fallbackBytesTotal = 0 } = {}) {
  const stage = String(task?.stage || task?.status || "").toLowerCase();
  const fname = String(task?.filename || filename || "").trim();
  const bytesSent = Math.max(0, Number(task?.bytes_sent) || 0);
  const bytesTotal = Math.max(0, Number(task?.bytes_total) || Number(fallbackBytesTotal) || 0);
  const blocksDone = Math.max(0, Number(task?.blocks_done) || 0);
  const blocksTotal = Math.max(0, Number(task?.blocks_total) || 0);
  const rawPct = Number(task?.pct);
  const pct = Number.isFinite(rawPct)
    ? Math.max(0, Math.min(100, rawPct))
    : bytesTotal > 0
      ? Math.max(0, Math.min(100, (bytesSent / bytesTotal) * 100))
      : 0;

  if ((task?.cancel_requested || state.z1CancelRequested) && stage !== "cancelled" && stage !== "completed" && stage !== "failed") {
    return {
      stageText: "Cancelling upload…",
      pct,
      indeterminate: true,
      tone: "warn",
      metaText:
        bytesTotal > 0
          ? `${formatZ1Bytes(bytesSent)} / ${formatZ1Bytes(bytesTotal)} · waiting for Makera Z1 transfer to abort`
          : "Waiting for Makera Z1 transfer to abort",
    };
  }

  if (stage === "checking_md5") {
    return {
      stageText: "Checking MD5…",
      pct: 0,
      indeterminate: true,
      metaText: fname
        ? `Checking if ${fname}${bytesTotal > 0 ? ` (${formatZ1Bytes(bytesTotal)})` : ""} already matches Z1 SD card`
        : "Checking MD5 hash on Makera Z1 SD card",
    };
  }

  if (stage === "uploading") {
    const pctInt = Math.round(pct);
    const stageText =
      bytesTotal > 0
        ? `Uploading ${pctInt}% (${formatZ1Bytes(bytesSent)} / ${formatZ1Bytes(bytesTotal)})…`
        : `Uploading ${pctInt}%…`;
    const metaParts = [];
    if (fname) metaParts.push(fname);
    if (blocksTotal > 0) metaParts.push(`Block ${blocksDone} / ${blocksTotal}`);
    return {
      stageText,
      pct,
      indeterminate: false,
      metaText: metaParts.join(" · "),
    };
  }

  if (stage === "starting") {
    return {
      stageText: "Starting job on Makera Z1…",
      pct: 100,
      indeterminate: true,
      metaText: fname ? `Starting ${fname} on Makera Z1` : "Starting playback on Makera Z1",
    };
  }

  if (stage === "completed") {
    return {
      stageText: task?.skipped_md5
        ? "MD5 matched — upload skipped"
        : task?.started
          ? "Uploaded & started on Makera Z1"
          : "Upload complete",
      pct: 100,
      indeterminate: false,
      tone: "success",
      metaText: fname && bytesTotal > 0 ? `${fname} (${formatZ1Bytes(bytesTotal)})` : fname,
    };
  }

  if (stage === "cancelled") {
    return {
      stageText: "Upload cancelled",
      pct,
      indeterminate: false,
      tone: "warn",
      metaText: fname ? `Aborted upload of ${fname}` : "Upload aborted",
    };
  }

  if (stage === "failed") {
    return {
      stageText: "Upload failed",
      pct,
      indeterminate: false,
      tone: "error",
      metaText: String(task?.error || ""),
    };
  }

  return {
    stageText: start ? "Uploading .NC & starting job on Makera Z1…" : "Uploading .NC to Makera Z1 SD card…",
    pct,
    indeterminate: true,
    metaText: fname,
  };
}

function updateZ1StatusUI(st) {
  if (typeof document === "undefined") return;
  const status = st || state.z1Status || {};
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  const isWeb = activeBackend?.mode === "web";

  const isIdle = !isWeb && Boolean(status.is_idle);
  const isConnected = !isWeb && Boolean(status.reachable && status.connected);
  const statusClass = isIdle ? "is-idle" : isConnected ? "is-busy" : "is-offline";
  const badgeText = isWeb
    ? "Offline"
    : status.badge || (isIdle ? "Connected / Idle" : isConnected ? "Busy" : "Offline");

  for (const id of ["z1StatusBadge", "z1ModalStatusBadge"]) {
    const pill = document.getElementById(id);
    if (!pill) continue;
    pill.textContent = badgeText;
    pill.classList.remove("is-idle", "is-busy", "is-offline");
    pill.classList.add(statusClass);
  }

  const tipSuffix = isWeb
    ? "Server Offload required (run local CoinCAM server to connect to Makera Z1)"
    : isIdle
      ? `Makera Z1 ready (${status.z1_monitor_url || DEFAULT_Z1_MONITOR_URL})`
      : isConnected
        ? `Makera Z1 is ${status.state || "Busy"} — Upload Only available; Upload & Run requires Idle`
        : status.error
          ? `z1-monitor offline (${status.error}) — click to configure URL or refresh`
          : "z1-monitor offline — click to configure URL or refresh";

  for (const id of ["btnSendToZ1", "btnModalSendToZ1"]) {
    const btn = document.getElementById(id);
    if (!btn) continue;
    btn.classList.remove("is-idle", "is-busy", "is-offline");
    btn.classList.add(statusClass);
    btn.title = `Send .NC job to Makera Z1 — ${tipSuffix}`;
  }

  const btnCancelUpload = document.getElementById("btnZ1CancelUpload");
  if (btnCancelUpload) {
    const showCancel = Boolean(state.z1Sending && state.z1ActiveJobId);
    btnCancelUpload.style.display = showCancel ? "" : "none";
    const canCancel = Boolean(
      showCancel && state.z1ActiveJobCancelable !== false && !state.z1CancelRequested
    );
    btnCancelUpload.disabled = !canCancel;
    btnCancelUpload.textContent = state.z1CancelRequested ? "Cancelling…" : "✕ Cancel Upload";
  }

  const btnUploadOnly = document.getElementById("btnZ1UploadOnly");
  if (btnUploadOnly) {
    btnUploadOnly.disabled = Boolean(state.z1Sending || !isConnected);
    btnUploadOnly.title = isConnected
      ? "Upload unmodified .NC file to Z1 SD card without starting playback"
      : isWeb
        ? "Server Offload mode required"
        : "Makera Z1 is offline or unreachable";
  }

  const btnUploadAndRun = document.getElementById("btnZ1UploadAndRun");
  if (btnUploadAndRun) {
    btnUploadAndRun.disabled = Boolean(state.z1Sending || !isIdle);
    btnUploadAndRun.title = isIdle
      ? "Upload unmodified .NC file and start machining on Makera Z1"
      : isConnected
        ? `Upload & Run disabled while machine state is "${status.state || "Busy"}" (must be Idle)`
        : isWeb
          ? "Server Offload mode required"
          : "Makera Z1 is offline or unreachable (must be Connected / Idle)";
  }
}

async function refreshZ1Status({ silent = false } = {}) {
  const urlInput = typeof document !== "undefined" ? document.getElementById("z1MonitorUrlInput") : null;
  const monitorUrl = (urlInput && urlInput.value.trim()) || getSavedZ1MonitorUrl();
  const refreshBtn = typeof document !== "undefined" ? document.getElementById("btnZ1RefreshStatus") : null;
  if (refreshBtn && !silent) {
    refreshBtn.disabled = true;
    refreshBtn.textContent = "↻ Checking…";
  }

  try {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let data;
    if (activeBackend && typeof activeBackend.getZ1Status === "function") {
      data = await activeBackend.getZ1Status(monitorUrl);
    } else if (typeof fetch === "function") {
      const qs = monitorUrl ? `?url=${encodeURIComponent(monitorUrl)}` : "";
      const res = await fetch(`/api/z1/status${qs}`, {
        method: "GET",
        headers: { Accept: "application/json" },
      });
      data = res.ok
        ? await res.json()
        : {
            reachable: false,
            connected: false,
            state: "Offline",
            is_idle: false,
            badge: "Offline",
            z1_monitor_url: monitorUrl,
            raw: null,
            error: `HTTP ${res.status}`,
          };
    } else {
      data = {
        reachable: false,
        connected: false,
        state: "Offline",
        is_idle: false,
        badge: "Offline",
        z1_monitor_url: monitorUrl,
        raw: null,
        error: "Fetch unavailable",
      };
    }
    state.z1Status = { ...data, checked: true };
  } catch (err) {
    state.z1Status = {
      reachable: false,
      connected: false,
      state: "Offline",
      is_idle: false,
      badge: "Offline",
      z1_monitor_url: monitorUrl,
      raw: null,
      error: err?.message || "Unable to reach z1-monitor",
      checked: true,
    };
  } finally {
    if (refreshBtn && !silent) {
      refreshBtn.disabled = false;
      refreshBtn.textContent = "↻ Refresh";
    }
    updateZ1StatusUI(state.z1Status);
  }
  return state.z1Status;
}

function openZ1SendModal({ source = "topbar" } = {}) {
  if (typeof document === "undefined") return;
  const modal = document.getElementById("z1SendModal");
  if (!modal) return;
  state.z1ModalSource = source;

  const urlEl = document.getElementById("z1MonitorUrlInput");
  if (urlEl) {
    urlEl.value = getSavedZ1MonitorUrl();
  }
  if (!state.z1Sending) {
    setZ1SendFeedback("");
    setZ1UploadProgress(null);
  }
  syncZeroAtPostFacingRimControls();
  syncZ1ProbeInputs();
  renderZ1ExportScopeSummary();
  updateZ1StatusUI(state.z1Status);
  modal.style.display = "flex";
  refreshZ1Status({ silent: false });
}

function closeZ1SendModal() {
  if (typeof document === "undefined") return;
  const modal = document.getElementById("z1SendModal");
  if (modal) modal.style.display = "none";
}

function setZCalFeedback(message, level = "info") {
  const el = document.getElementById("zCalFeedback");
  if (!el) return;
  if (!message) {
    el.style.display = "none";
    el.textContent = "";
    el.className = "z1-send-feedback";
    return;
  }
  el.textContent = message;
  el.className = `z1-send-feedback is-${level}`;
  el.style.display = "block";
}

function populateZCalToolSelect() {
  const sel = document.getElementById("zCalToolId");
  if (!sel || !state.project) return;
  const prevVal = sel.value;
  const tools = Array.isArray(state.project.tools) ? state.project.tools : [];
  sel.innerHTML = "";
  for (const t of tools) {
    const opt = document.createElement("option");
    opt.value = t.id;
    opt.textContent = `T${t.tool_number} — ${t.name} (D=${t.diameter}mm)`;
    sel.appendChild(opt);
  }
  if (prevVal && tools.some((t) => t.id === prevVal)) {
    sel.value = prevVal;
    return;
  }
  // Default: first enabled finish/face op's tool, or first enabled op's tool
  const sideOps = getSideOps();
  const finishOp = sideOps.find(
    (o) => o && o.enabled && /finish|face|skim/i.test(String(o.strategy || ""))
  );
  const fallbackOp = finishOp || sideOps.find((o) => o && o.enabled);
  if (fallbackOp && tools.some((t) => t.id === fallbackOp.tool_id)) {
    sel.value = fallbackOp.tool_id;
  }
}

function readZCalParams() {
  const toolId = document.getElementById("zCalToolId")?.value || null;
  const refSurface = document.getElementById("zCalRefSurface")?.value === "rim" ? "rim" : "flat_field";
  const patchX = Number(document.getElementById("zCalPatchX")?.value ?? 0) || 0;
  const patchY = Number(document.getElementById("zCalPatchY")?.value ?? 0) || 0;
  const patchDiam = Math.max(1.0, Math.min(15.0, Number(document.getElementById("zCalPatchDiameter")?.value ?? 4.0) || 4.0));
  const startOff = Math.max(-1.0, Math.min(2.0, Number(document.getElementById("zCalStartOffset")?.value ?? 0.05)));
  const endOff = Math.max(-1.0, Math.min(2.0, Number(document.getElementById("zCalEndOffset")?.value ?? -0.05)));
  const stepMm = Math.max(0.001, Math.min(0.5, Number(document.getElementById("zCalStepMm")?.value ?? 0.01) || 0.01));
  const pauseMode = document.getElementById("zCalPauseMode")?.value === "dwell" ? "dwell" : "m0";
  const zeroAtRim = Boolean(document.getElementById("zCalZeroAtPostFacingRim")?.checked);
  const skipM6 = Boolean(document.getElementById("zCalSkipToolChange")?.checked);
  return {
    tool_id: toolId,
    ref_surface: refSurface,
    patch_x_mm: patchX,
    patch_y_mm: patchY,
    patch_diameter_mm: patchDiam,
    start_offset_mm: Number.isFinite(startOff) ? startOff : 0.05,
    end_offset_mm: Number.isFinite(endOff) ? endOff : -0.05,
    step_mm: Number.isFinite(stepMm) ? stepMm : 0.01,
    pause_mode: pauseMode,
    zero_at_post_facing_rim: zeroAtRim,
    skip_tool_change: skipM6,
  };
}

function updateZCalStepReadout() {
  const readout = document.getElementById("zCalStepReadout");
  if (!readout) return;
  const p = readZCalParams();
  const sideSetup = getSideSetup() || {};
  const faceDepth = Number(sideSetup.face_depth) || 0;
  const topOffset = Number(sideSetup.top_offset) || 0;
  const isProudRim = Boolean(sideSetup.add_coin_rim) && (Number(sideSetup.rim_width) || 0) > 0 && topOffset > 0;
  const refZNom = p.ref_surface === "rim" ? -faceDepth : isProudRim ? -(faceDepth + topOffset) : -faceDepth;
  const rimShift = p.zero_at_post_facing_rim && faceDepth > 0 ? faceDepth : 0;
  const refZ = refZNom + rimShift;

  const span = Math.abs(p.start_offset_mm - p.end_offset_mm);
  const nIntervals = Math.floor(span / p.step_mm + 1e-9);
  const dir = p.start_offset_mm >= p.end_offset_mm ? -1 : 1;
  const lastVal = p.start_offset_mm + dir * nIntervals * p.step_mm;
  const extraEnd = Math.abs(lastVal - p.end_offset_mm) > 1e-6 ? 1 : 0;
  const count = nIntervals + 1 + extraEnd;
  const fmtS = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
  if (count > 501) {
    readout.classList.add("is-warn");
    readout.textContent = `⚠ ${count} steps exceeds max 501 — narrow offset range or increase step size`;
  } else {
    readout.classList.remove("is-warn");
    readout.textContent =
      `${count} step${count === 1 ? "" : "s"}: ${fmtS(p.start_offset_mm)} → ${fmtS(p.end_offset_mm)} mm by ${p.step_mm.toFixed(3)} mm ` +
      `(Ref Z = ${refZ.toFixed(3)} mm, cut Z = ${(refZ + p.start_offset_mm).toFixed(3)} → ${(refZ + p.end_offset_mm).toFixed(3)} mm)`;
  }
}

function openZCalModal() {
  if (typeof document === "undefined") return;
  const modal = document.getElementById("zCalModal");
  if (!modal) return;
  readFormIntoProject({ commitFocused: true });
  populateZCalToolSelect();
  const rimChk = document.getElementById("zCalZeroAtPostFacingRim");
  if (rimChk) rimChk.checked = Boolean(state.exportZeroAtPostFacingRim);
  const skipChk = document.getElementById("zCalSkipToolChange");
  if (skipChk) skipChk.checked = false;
  const previewBox = document.getElementById("zCalPreviewBox");
  if (previewBox) {
    previewBox.style.display = "none";
    previewBox.textContent = "";
  }
  setZCalFeedback("");
  const sendBtn = document.getElementById("btnZCalSendToZ1");
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  if (sendBtn && activeBackend && activeBackend.mode === "web") {
    sendBtn.style.display = "none";
  } else if (sendBtn) {
    sendBtn.style.display = "";
  }
  updateZCalStepReadout();
  modal.style.display = "flex";
}

function closeZCalModal() {
  if (typeof document === "undefined") return;
  const modal = document.getElementById("zCalModal");
  if (modal) modal.style.display = "none";
}

async function generateZCalAction({ download = false } = {}) {
  if (!state.project) return;
  readFormIntoProject({ commitFocused: true });
  const p = readZCalParams();
  const payload = {
    project: state.project,
    side: state.activeSide,
    ...p,
  };
  setZCalFeedback("Generating Z-Skim Calibration G-code…", "info");
  try {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let data;
    if (activeBackend && typeof activeBackend.generateZCalibration === "function") {
      data = await activeBackend.generateZCalibration(payload);
    } else {
      const res = await fetch("/api/z-calibration/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Z-calibration generation failed");
    }
    const previewBox = document.getElementById("zCalPreviewBox");
    if (previewBox) {
      previewBox.textContent = data.content || "";
      previewBox.style.display = "block";
    }
    setZCalFeedback(
      `Generated ${data.filename} (${data.line_count} lines, ${data.step_count} steps).`,
      "success"
    );
    if (download && data.content) {
      const blob = new Blob([data.content], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = data.filename || `coincam_${state.activeSide}_z_cal.nc`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }
  } catch (err) {
    setZCalFeedback(err?.message || "Failed to generate Z-Skim Calibration G-code.", "error");
  }
}

async function sendZCalToZ1Action() {
  if (!state.project) return;
  readFormIntoProject({ commitFocused: true });
  const p = readZCalParams();
  const monitorUrl = getSavedZ1MonitorUrl();
  const payload = {
    project: state.project,
    side: state.activeSide,
    ...p,
    z1_monitor_url: monitorUrl,
    auto_z_probe: false,
    auto_blow: Boolean(document.getElementById("z1AutoBlow")?.checked ?? true),
    start: false,
  };
  setZCalFeedback("Uploading Z-Skim Calibration .NC to Makera Z1 (auto_z_probe=OFF)…", "info");
  try {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let res;
    if (activeBackend && typeof activeBackend.sendZCalibrationToZ1 === "function") {
      res = await activeBackend.sendZCalibrationToZ1(payload);
    } else {
      const httpRes = await fetch("/api/z-calibration/send-z1", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      res = await httpRes.json();
      if (!httpRes.ok) throw new Error(res.detail || res.error || "Send to Z1 failed");
    }
    if (res && res.ok) {
      setZCalFeedback(
        `Uploaded ${res.filename} (${res.bytes_sent} bytes) to Makera Z1 SD card (active G54 preserved).`,
        "success"
      );
    } else {
      setZCalFeedback(res?.error || "Z1 upload returned not-ok status.", "error");
    }
  } catch (err) {
    setZCalFeedback(err?.message || "Failed to upload Z-Skim Calibration to Z1.", "error");
  }
}

async function cancelActiveZ1Upload() {
  const jobId = state.z1ActiveJobId;
  if (!state.z1Sending || !jobId || state.z1CancelRequested) return;
  state.z1CancelRequested = true;
  updateZ1StatusUI(state.z1Status);
  setZ1SendFeedback("Cancelling upload on Makera Z1…", "warn");

  try {
    const monitorUrl = state.z1ActiveJobMonitorUrl || getSavedZ1MonitorUrl();
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    let res;
    if (activeBackend && typeof activeBackend.cancelZ1Job === "function") {
      res = await activeBackend.cancelZ1Job(jobId, monitorUrl);
    } else {
      const cleanUrl = monitorUrl ? String(monitorUrl).trim() : "";
      const qs = cleanUrl ? `?url=${encodeURIComponent(cleanUrl)}` : "";
      const httpRes = await fetch(`/api/z1/job-cancel/${encodeURIComponent(String(jobId))}${qs}`, {
        method: "POST",
        headers: { Accept: "application/json" },
      });
      res = await httpRes.json().catch(() => ({}));
      if (!httpRes.ok) {
        throw new Error(res?.detail || res?.error || `Cancel failed (HTTP ${httpRes.status})`);
      }
    }
    if (res && res.ok === false && res.error) {
      setZ1SendFeedback(`Cancel notice: ${res.error}`, "warn");
    }
  } catch (err) {
    setZ1SendFeedback(`Cancel request error: ${err?.message || "Failed to cancel upload"}`, "warn");
  } finally {
    updateZ1StatusUI(state.z1Status);
  }
}

async function submitZ1Job({ start = false } = {}) {
  if (state.z1Sending) return;
  if (!state.project) {
    setZ1SendFeedback("Project is not loaded yet.", "error");
    return;
  }
  if (start && !state.z1Status?.is_idle) {
    setZ1SendFeedback("Machine must be Connected / Idle before starting Upload & Run.", "error");
    return;
  }

  const probeMode = document.getElementById("z1ProbeMode")?.value || "origin";
  let probeX = null;
  let probeY = null;
  if (probeMode === "custom") {
    probeX = Number(document.getElementById("z1ProbeX")?.value);
    probeY = Number(document.getElementById("z1ProbeY")?.value);
    if (!Number.isFinite(probeX) || !Number.isFinite(probeY)) {
      setZ1SendFeedback("Enter valid numeric Probe X and Probe Y coordinates (in mm).", "error");
      return;
    }
  }

  const autoZProbe = Boolean(document.getElementById("z1AutoZProbe")?.checked ?? true);
  const autoBlow = Boolean(document.getElementById("z1AutoBlow")?.checked ?? true);
  const displayX = document.getElementById("z1ProbeX")?.value || "0.00";
  const displayY = document.getElementById("z1ProbeY")?.value || "0.00";

  const zOffInputEl = document.getElementById("z1ExportZOffset");
  if (zOffInputEl) {
    const rawZOff = String(zOffInputEl.value ?? "").trim();
    const parsedZOff = rawZOff === "" ? 0.0 : Number(rawZOff);
    if (!Number.isFinite(parsedZOff) || parsedZOff < -10 || parsedZOff > 10) {
      setZ1SendFeedback("Enter a valid numeric Z Offset between -10 and +10 mm.", "error");
      return;
    }
    state.exportZOffsetMm = parsedZOff;
    syncZeroAtPostFacingRimControls();
    renderZ1ExportScopeSummary();
  }

  const fromGcodeModal = state.z1ModalSource === "gcodeModal";
  const activeFilter =
    fromGcodeModal &&
    state.activeExportFilter &&
    state.activeExportFilter.side === state.activeSide
      ? state.activeExportFilter
      : null;

  const faceDepth = Number(getSideSetup()?.face_depth) || 0;
  const zeroAtRim = Boolean(state.exportZeroAtPostFacingRim);
  const zOffset = Number(state.exportZOffsetMm) || 0.0;
  const rimShiftMm = zeroAtRim && faceDepth > 0 ? faceDepth : 0.0;
  const totalZShiftMm = rimShiftMm + zOffset;
  const fmtSignedMm = (v) => `${v > 0 ? "+" : ""}${v.toFixed(2)} mm`;

  if (start) {
    const sideUpper = String(state.activeSide || "obverse").toUpperCase();
    const rimLine = zeroAtRim
      ? `ON${faceDepth > 0 ? ` (+${faceDepth.toFixed(2)} mm)` : ""}`
      : "OFF";
    const zOffsetLine =
      Math.abs(zOffset) > 1e-6
        ? `${fmtSignedMm(zOffset)}${rimShiftMm > 0 ? ` (total Z shift: ${fmtSignedMm(totalZShiftMm)})` : ""}`
        : "0.00 mm";
    let opsLine = "All enabled cached operations";
    if (activeFilter && Array.isArray(activeFilter.selectedOpIds)) {
      const sideOps = getSideOps();
      const names = activeFilter.selectedOpIds.map((oid) => {
        const found = sideOps.find((o) => o && o.id === oid);
        return found?.name || oid;
      });
      opsLine = `Subset (${names.length} of ${activeFilter.totalComputed}): ${names.join(", ")}`;
    }
    const confirmMsg =
      `Start machining on Makera Z1 now?\n\n` +
      `Side: ${sideUpper}\n` +
      `Operations: ${opsLine}\n` +
      `Auto Z-Probe: ${autoZProbe ? `ON (${probeMode} @ X=${displayX}, Y=${displayY} mm)` : "OFF (active G54 work zero; soft-limit check runs)"}\n` +
      `Auto-Blow: ${autoBlow ? "ON" : "OFF"}\n` +
      `Zero at Post-Facing Rim: ${rimLine}\n` +
      `Export Z Offset: ${zOffsetLine}\n` +
      `Skip Tool Change (M6): ${state.exportSkipToolChange ? "ON (single-tool only — tool already loaded & calibrated)" : "OFF"}\n\n` +
      `Confirm blank is clamped, correct tool is loaded, and enclosure is clear.`;
    if (typeof window !== "undefined" && typeof window.confirm === "function") {
      if (!window.confirm(confirmMsg)) {
        return;
      }
    }
  }

  readFormIntoProject({ commitFocused: true });

  const urlEl = document.getElementById("z1MonitorUrlInput");
  const monitorUrl = saveZ1MonitorUrl(urlEl ? urlEl.value : getSavedZ1MonitorUrl());

  const payload = {
    project: state.project,
    side: state.activeSide,
    only_cached: true,
    op_ids: activeFilter ? activeFilter.selectedOpIds : null,
    zero_at_post_facing_rim: Boolean(state.exportZeroAtPostFacingRim),
    z_offset_mm: Number(state.exportZOffsetMm) || 0.0,
    include_coincam_tags: state.project?.post?.include_coincam_tags !== false,
    skip_tool_change: Boolean(state.exportSkipToolChange),
    file_index: fromGcodeModal ? Number(state.activeExportFileIdx) || 0 : 0,
    z1_monitor_url: monitorUrl,
    auto_z_probe: autoZProbe,
    auto_blow: autoBlow,
    start: Boolean(start),
    probe_mode: probeMode,
    probe_x: probeMode === "custom" ? probeX : null,
    probe_y: probeMode === "custom" ? probeY : null,
  };

  state.z1Sending = true;
  state.z1ActiveJobId = null;
  state.z1ActiveJobMonitorUrl = monitorUrl;
  state.z1CancelRequested = false;
  state.z1ActiveJobCancelable = false;
  updateZ1StatusUI(state.z1Status);
  setZ1UploadProgress({
    stageText: "Preparing .NC job…",
    pct: 0,
    indeterminate: true,
    metaText: "Exporting G-code & submitting to z1-monitor",
  });
  setZ1SendFeedback(
    start ? "Uploading .NC & starting job on Makera Z1…" : "Uploading .NC to Makera Z1 SD card…",
    "info"
  );

  try {
    const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
    const useAsyncApi = activeBackend
      ? typeof activeBackend.sendZ1JobAsync === "function" &&
        typeof activeBackend.getZ1JobStatus === "function"
      : true;

    let res;
    if (useAsyncApi) {
      let initRes;
      if (activeBackend && typeof activeBackend.sendZ1JobAsync === "function") {
        initRes = await activeBackend.sendZ1JobAsync(payload);
      } else {
        const httpRes = await fetch("/api/z1/send-job-async", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const json = await httpRes.json().catch(() => ({}));
        if (!httpRes.ok) {
          throw new Error(json?.detail || json?.error || `Send to Z1 failed (HTTP ${httpRes.status})`);
        }
        initRes = json;
      }

      if (!initRes || !initRes.ok) {
        const errMsg =
          initRes?.error ||
          `z1-monitor rejected job${initRes?.status_code ? ` (HTTP ${initRes.status_code})` : ""}`;
        setZ1UploadProgress({
          stageText: "Upload failed",
          pct: 0,
          indeterminate: false,
          tone: "error",
          metaText: errMsg,
        });
        setZ1SendFeedback(`Error: ${errMsg}`, "error");
        return;
      }

      const jobMeta = {
        filename: initRes.filename,
        bytes_total: Number(initRes.bytes_total) || Number(initRes.bytes_sent) || 0,
        probe_mode: initRes.probe_mode,
        probe_x: initRes.probe_x,
        probe_y: initRes.probe_y,
        xmin: initRes.xmin,
        ymin: initRes.ymin,
        z_probe_offset_x: initRes.z_probe_offset_x,
        z_probe_offset_y: initRes.z_probe_offset_y,
        z1_monitor_url: initRes.z1_monitor_url || monitorUrl,
      };

      const initStatus = String(initRes.status || initRes.stage || "").toLowerCase();
      const isInitTerminal =
        !initRes.job_id ||
        initStatus === "completed" ||
        initStatus === "cancelled" ||
        initStatus === "failed";

      if (isInitTerminal) {
        res = {
          ...jobMeta,
          ...initRes,
          bytes_sent: Number(initRes.bytes_total) || Number(initRes.bytes_sent) || jobMeta.bytes_total,
        };
      } else {
        state.z1ActiveJobId = initRes.job_id;
        state.z1ActiveJobMonitorUrl = jobMeta.z1_monitor_url;
        state.z1CancelRequested = Boolean(initRes.cancel_requested);
        state.z1ActiveJobCancelable = initRes.cancelable !== false;
        updateZ1StatusUI(state.z1Status);

        const initProgress = describeZ1UploadProgress(initRes, {
          start,
          filename: jobMeta.filename,
          fallbackBytesTotal: jobMeta.bytes_total,
        });
        setZ1UploadProgress(initProgress);
        setZ1SendFeedback(initProgress.stageText, state.z1CancelRequested ? "warn" : "info");

        const pollJobStatus = async (jobId, url) => {
          if (activeBackend && typeof activeBackend.getZ1JobStatus === "function") {
            return activeBackend.getZ1JobStatus(jobId, url);
          }
          const cleanUrl = url ? String(url).trim() : "";
          const qs = cleanUrl ? `?url=${encodeURIComponent(cleanUrl)}` : "";
          const httpRes = await fetch(
            `/api/z1/job-status/${encodeURIComponent(String(jobId))}${qs}`,
            { method: "GET", headers: { Accept: "application/json" } }
          );
          const json = await httpRes.json().catch(() => ({}));
          if (!httpRes.ok) {
            throw new Error(json?.detail || json?.error || `Poll failed (HTTP ${httpRes.status})`);
          }
          return json;
        };

        let consecutivePollErrors = 0;
        let lastPoll = initRes;
        while (true) {
          await new Promise((resolve) => setTimeout(resolve, 400));
          let pollRes;
          try {
            pollRes = await pollJobStatus(state.z1ActiveJobId, jobMeta.z1_monitor_url);
            consecutivePollErrors = 0;
          } catch (pollErr) {
            consecutivePollErrors += 1;
            if (consecutivePollErrors >= 5) {
              throw pollErr;
            }
            continue;
          }

          if (!pollRes) {
            consecutivePollErrors += 1;
            if (consecutivePollErrors >= 5) {
              throw new Error("Lost contact with z1-monitor while polling upload progress.");
            }
            continue;
          }

          // Transient network error wrapped by z1_client (status_code === null)
          if (pollRes.ok === false && pollRes.status_code == null && pollRes.status === "failed") {
            consecutivePollErrors += 1;
            if (consecutivePollErrors < 5) {
              continue;
            }
          }

          lastPoll = pollRes;
          if (pollRes.cancel_requested) {
            state.z1CancelRequested = true;
          }
          state.z1ActiveJobCancelable = pollRes.cancelable !== false;
          updateZ1StatusUI(state.z1Status);

          const progressView = describeZ1UploadProgress(pollRes, {
            start,
            filename: jobMeta.filename,
            fallbackBytesTotal: jobMeta.bytes_total,
          });
          setZ1UploadProgress(progressView);

          const stLower = String(pollRes.status || pollRes.stage || "").toLowerCase();
          if (stLower === "completed" || stLower === "cancelled" || stLower === "failed") {
            res = {
              ...jobMeta,
              ...pollRes,
              filename: pollRes.filename || jobMeta.filename,
              bytes_sent:
                Number(pollRes.bytes_total) || Number(pollRes.bytes_sent) || jobMeta.bytes_total,
            };
            break;
          }
          setZ1SendFeedback(progressView.stageText, state.z1CancelRequested ? "warn" : "info");
        }
        if (!res) {
          res = { ...jobMeta, ...lastPoll };
        }
      }
    } else if (activeBackend && typeof activeBackend.sendZ1Job === "function") {
      // Clean fallback for backends/mocks that only implement synchronous sendZ1Job
      res = await activeBackend.sendZ1Job(payload);
    } else {
      const httpRes = await fetch("/api/z1/send-job", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await httpRes.json().catch(() => ({}));
      if (!httpRes.ok) {
        throw new Error(json?.detail || json?.error || `Send to Z1 failed (HTTP ${httpRes.status})`);
      }
      res = json;
    }

    if (res && (res.cancelled || String(res.status || "").toLowerCase() === "cancelled")) {
      setZ1UploadProgress(
        describeZ1UploadProgress(
          { ...res, status: "cancelled", stage: "cancelled" },
          { start, filename: res.filename, fallbackBytesTotal: res.bytes_total || res.bytes_sent }
        )
      );
      setZ1SendFeedback("Upload cancelled. No job was started on Makera Z1.", "warn");
      if (typeof showToast === "function") {
        showToast("Makera Z1 upload cancelled", "warn");
      }
      refreshZ1Status({ silent: true });
      return;
    }

    if (!res || !res.ok || String(res.status || "").toLowerCase() === "failed") {
      const errMsg =
        res?.error ||
        `z1-monitor rejected job${res?.status_code ? ` (HTTP ${res.status_code})` : ""}`;
      setZ1UploadProgress(
        describeZ1UploadProgress(
          { ...res, status: "failed", stage: "failed", error: errMsg },
          { start, filename: res?.filename, fallbackBytesTotal: res?.bytes_total || res?.bytes_sent }
        )
      );
      setZ1SendFeedback(`Error: ${errMsg}`, "error");
      return;
    }

    const displayBytes =
      Number(res.bytes_total) || Number(res.bytes_sent) || 0;
    setZ1UploadProgress(
      describeZ1UploadProgress(
        { ...res, status: "completed", stage: "completed", pct: 100 },
        { start, filename: res.filename, fallbackBytesTotal: displayBytes }
      )
    );

    const bytesLabel = formatZ1Bytes(displayBytes);
    const uploadLine = res.skipped_md5
      ? `✓ Skipped upload — identical file already on SD (MD5 match): ${res.filename} (${bytesLabel})`
      : `✓ Uploaded to Z1 SD card: ${res.filename} (${bytesLabel})`;
    const runLine = res.started
      ? "▶ Playback started on Makera Z1."
      : "⏸ Uploaded only (playback not started).";
    const probeLine = `Probe (${res.probe_mode}): target (${Number(res.probe_x).toFixed(2)}, ${Number(res.probe_y).toFixed(2)} mm) · bbox min (${Number(res.xmin).toFixed(2)}, ${Number(res.ymin).toFixed(2)}) · offsets (${Number(res.z_probe_offset_x).toFixed(2)}, ${Number(res.z_probe_offset_y).toFixed(2)} mm)`;
    const zShiftNote =
      Math.abs(totalZShiftMm) > 1e-6
        ? `\nZ Shift Applied: ${fmtSignedMm(totalZShiftMm)} (Rim: ${zeroAtRim ? `+${rimShiftMm.toFixed(2)} mm` : "OFF"}, Z Offset: ${fmtSignedMm(zOffset)})`
        : "";

    setZ1SendFeedback(`${uploadLine}\n${runLine}\n${probeLine}${zShiftNote}`, "success");
    if (typeof showToast === "function") {
      showToast(
        res.started
          ? `Sent & started ${res.filename} on Makera Z1`
          : `Uploaded ${res.filename} to Makera Z1`,
        "success"
      );
    }
    if (res.started) {
      refreshZ1Status({ silent: true });
    }
  } catch (err) {
    const errMsg = err?.message || "Failed to send job to Makera Z1";
    setZ1UploadProgress({
      stageText: "Upload failed",
      pct: 0,
      indeterminate: false,
      tone: "error",
      metaText: errMsg,
    });
    setZ1SendFeedback(`Error: ${errMsg}`, "error");
  } finally {
    state.z1Sending = false;
    state.z1ActiveJobId = null;
    state.z1ActiveJobMonitorUrl = null;
    state.z1CancelRequested = false;
    state.z1ActiveJobCancelable = false;
    updateZ1StatusUI(state.z1Status);
  }
}

function startPollingLiveProbe() {
  const activeBackend = typeof getActiveBackend === "function" ? getActiveBackend() : null;
  if (activeBackend && !activeBackend.machine) return;
  if (state.liveProbeTimer) clearInterval(state.liveProbeTimer);
  state.liveProbeTimer = setInterval(async () => {
    const st = activeBackend?.machine
      ? await activeBackend.machine.status()
      : await (await fetch("/api/machine/status")).json();
    updateMachineStatusUI(st);
    if (st.probe.measurements && st.probe.measurements.length > 0) {
      if (state.activeSide === "obverse") state.project.autolevel.measurements_obverse = st.probe.measurements;
      else state.project.autolevel.measurements_reverse = st.probe.measurements;
      await refreshAutoLevelPreview();
    }
    if (!st.probe.running) {
      clearInterval(state.liveProbeTimer);
      state.liveProbeTimer = null;
    }
  }, 300);
}

// ============================================================================
// FLOATING HELP TOOLTIPS
// ============================================================================
function initFloatingTooltips() {
  const tipEl = document.createElement("div");
  tipEl.className = "floating-tooltip";
  document.body.appendChild(tipEl);

  let activeTarget = null;

  function showTip(target) {
    const text = target.getAttribute("data-tip");
    if (!text) return;
    activeTarget = target;
    tipEl.textContent = text;
    tipEl.classList.add("visible");

    const rect = target.getBoundingClientRect();
    const tipRect = tipEl.getBoundingClientRect();
    let left = rect.right + 8;
    let top = rect.top + rect.height / 2 - tipRect.height / 2;

    if (left + tipRect.width > window.innerWidth - 10) {
      left = Math.max(10, rect.left - tipRect.width - 8);
    }
    top = Math.max(10, Math.min(window.innerHeight - tipRect.height - 10, top));

    tipEl.style.left = `${left}px`;
    tipEl.style.top = `${top}px`;
  }

  function hideTip() {
    activeTarget = null;
    tipEl.classList.remove("visible");
  }

  document.addEventListener("mouseover", (e) => {
    const target = e.target.closest(".help-tip");
    if (target) showTip(target);
  });
  document.addEventListener("mouseout", (e) => {
    if (activeTarget && e.target.closest(".help-tip") === activeTarget) {
      hideTip();
    }
  });
  document.addEventListener("pointerdown", hideTip);
  document.addEventListener("scroll", hideTip, true);
}

function applyBackendCapabilitiesUI(activeBackend) {
  const caps = activeBackend?.capabilities ? activeBackend.capabilities() : {
    maxGridSide: MAX_CAM_GRID_SIDE,
    hasLiveMachine: true,
    hasMonitor: true,
    computeEngine: "native",
  };
  const isWeb = activeBackend?.mode === "web";

  const modeBadge = document.getElementById("runtimeModeBadge");
  if (modeBadge) {
    if (isWeb) {
      const engLabel = caps.computeEngine === "webgpu" ? "WebGPU" : "WASM";
      modeBadge.textContent = `Web-Only (${engLabel})`;
      modeBadge.title = `Zero-server browser mode (${engLabel} worker · max grid ${caps.maxGridSide.toLocaleString()}×${caps.maxGridSide.toLocaleString()})`;
    } else {
      modeBadge.textContent = "Server Offload";
      modeBadge.title = `Server Offload native backend (max grid ${caps.maxGridSide.toLocaleString()}×${caps.maxGridSide.toLocaleString()})`;
    }
    modeBadge.style.display = "inline-block";
  }

  const z1SendWrap = document.getElementById("z1SendTopbarWrap");
  if (z1SendWrap) {
    z1SendWrap.style.display = !caps.hasMonitor || isWeb ? "none" : "";
  }

  for (const z1BtnId of ["btnModalSendToZ1", "btnZCalSendToZ1"]) {
    const z1Btn = document.getElementById(z1BtnId);
    if (z1Btn) {
      z1Btn.style.display = !caps.hasMonitor || isWeb ? "none" : "";
    }
  }

  const finishSurfaceSel = document.getElementById("finishSurfaceMode");
  if (finishSurfaceSel) {
    for (const opt of Array.from(finishSurfaceSel.options || [])) {
      if (opt.value === "adaptive_tiles" || opt.value === "bvh_mesh") {
        opt.hidden = isWeb;
        opt.disabled = isWeb;
      }
    }
    if (isWeb && finishSurfaceSel.value !== "uniform") {
      finishSurfaceSel.value = "uniform";
    }
    finishSurfaceSel.title = isWeb
      ? "Web mode uses Uniform Heightmap (fast core subset; run Local Server Mode for Adaptive Sparse Tiles or Direct Mesh BVH)"
      : "";
  }

  const btnOpenMonitor = document.getElementById("btnOpenMonitor");
  if (btnOpenMonitor) {
    if (!caps.hasMonitor) {
      btnOpenMonitor.style.display = "none";
    } else {
      btnOpenMonitor.style.display = "";
      if (window.location.protocol === "http:" || window.location.protocol === "https:") {
        btnOpenMonitor.href = `${window.location.protocol}//${window.location.hostname || "127.0.0.1"}:8421/monitor`;
      }
    }
  }

  const btnImportNc = document.getElementById("btnImportNc");
  if (btnImportNc) {
    btnImportNc.style.display = !caps.hasMonitor || isWeb ? "none" : "";
  }

  const rotaryLink = document.querySelector('.mode-nav a[href*="rotary"]');
  if (rotaryLink) {
    rotaryLink.style.display = !caps.hasMonitor || isWeb ? "none" : "";
  }

  const btnOpenExamples = document.getElementById("btnOpenExamples");
  if (btnOpenExamples) {
    btnOpenExamples.style.display = isWeb ? "" : "none";
  }

  const storageBadge = document.getElementById("projBrowserStorageBadge");
  if (storageBadge) {
    storageBadge.textContent = isWeb
      ? "Browser Storage (IndexedDB)"
      : "Server Library (projects/)";
  }

  const liveCard = document.getElementById("alModeCardLive");
  const livePanel = document.getElementById("alPanelLive");
  if (!caps.hasLiveMachine) {
    if (liveCard) liveCard.style.display = "none";
    if (livePanel) livePanel.style.display = "none";
    const liveRadio = liveCard?.querySelector('input[type="radio"]');
    if (liveRadio) liveRadio.disabled = true;
  } else {
    if (liveCard) liveCard.style.display = "";
    const liveRadio = liveCard?.querySelector('input[type="radio"]');
    if (liveRadio) liveRadio.disabled = false;
  }

  if (typeof updateZ1StatusUI === "function") {
    updateZ1StatusUI(state.z1Status);
  }
}

// ============================================================================
// INITIALIZE APPLICATION
// ============================================================================
async function init() {
  backend = await createCamBackend();
  if (typeof window !== "undefined") {
    window.__COINCAM_BACKEND__ = backend;
  }
  applyBackendCapabilitiesUI(backend);
  initFloatingTooltips();
  resizeViewport();
  animate();
  bindEvents();
  if (typeof initFunctionUI === "function") {
    initFunctionUI({
      getProject: () => state.project,
      getSideSetup: () => (state.project ? getSideSetup() : null),
      getActiveSide: () => state.activeSide,
      getBackend: () => getActiveBackend(),
      showToast: (msg, level) => showToast(msg, level),
      onSourceChanged: () => {
        const s = getSideSetup();
        if (s) {
          const sc = s.scale_pct ?? 100;
          const scNum = document.getElementById("scalePctNum");
          const scRange = document.getElementById("scalePctRange");
          if (scNum) scNum.value = sc;
          if (scRange) scRange.value = sc;
        }
        const meshBox = document.getElementById("meshOrientationBox");
        if (meshBox) meshBox.style.display = "none";
        const zFloorField = document.getElementById("zFloorClipField");
        if (zFloorField) zFloorField.style.display = "block";
        updateAssetStatusUI();
        updateCoverageLabel();
      },
      onFuncChange: () => {
        clearSideCamData(state.activeSide);
        updateAssetStatusUI();
        scheduleSyncProjectToServer(150);
        scheduleLiveReliefRefresh();
      },
      onOverlayChange: ({ refreshRelief = true, anisoOnly = false } = {}) => {
        const rimOpChanged = syncRimEngraveOpForSide(state.activeSide);
        const anisoOpChanged = syncAnisoOverlayOpsForSide(state.activeSide);
        const opsChanged = rimOpChanged || anisoOpChanged;
        if (opsChanged) {
          renderOperationsList();
          updateHudSummary();
        }
        if (refreshRelief || opsChanged || anisoOnly) {
          clearSideCamData(state.activeSide);
          state.activeStage = "target";
        }
        updateAnisoViewportBarUI();
        scheduleSyncProjectToServer(140);
        if (refreshRelief && !anisoOnly) {
          scheduleLiveReliefRefresh();
        }
        scheduleAnisotropicFieldRefresh(anisoOnly ? 60 : 120);
      },
    });
  }
  if (typeof initParametricUI === "function") {
    initParametricUI({
      getProject: () => state.project,
      getSideSetup: () => (state.project ? getSideSetup() : null),
      getActiveSide: () => state.activeSide,
      getBackend: () => getActiveBackend(),
      onPreviewCurves: (curves, info = {}) => {
        state.parametricPreviewCurves = Array.isArray(curves) ? curves : [];
        state.parametricPreviewOpId = info?.op?.id ?? null;
        rebuildParametricPreviewLines();
      },
    });
  }

  const caps = backend.capabilities();
  const isWeb = backend?.mode === "web";
  if (isWeb) {
    setBusy(true, "Loading CoinCAM WebAssembly engine…");
  }
  try {
    if (caps.hasLiveMachine) {
      await refreshSerialPorts().catch(() => {});
    }

    if (isWeb) {
      setBusy(true, "Loading project & assets…");
    }
    const [proj, assetStatus] = await Promise.all([
      backend.getProject(),
      backend.getAssetStatus().catch(() => null),
    ]);
    state.project = proj;
    if (isWeb && state.project?.blank) {
      state.project.blank.finish_surface_mode = "uniform";
    }
    state.activeProjectId = state.project?.project_id || null;
    state.hasUnsavedChanges = false;
    if (!caps.hasLiveMachine && state.project?.autolevel?.mode === "live_z1_probe") {
      state.project.autolevel.mode = "offline_circular";
    }
    if (state.project.post && state.project.post.include_thumbnail === undefined) {
      state.project.post.include_thumbnail = true;
    }
    if (state.project.post && state.project.post.include_coincam_tags === undefined) {
      state.project.post.include_coincam_tags = true;
    }
    if (state.project.sync_operations === undefined) {
      state.project.sync_operations = true;
    }
    for (const op of [
      ...(state.project.operations_obverse || []),
      ...(state.project.operations_reverse || []),
    ]) {
      normalizeOpEnabledFlag(op);
    }
    if (
      state.project.sync_operations &&
      (!Array.isArray(state.project.operations_reverse) || state.project.operations_reverse.length === 0)
    ) {
      state.project.operations_reverse = cloneOpsForSide(
        state.project.operations_obverse,
        "reverse"
      );
    }
    if (assetStatus) {
      state.assetStatus = assetStatus;
    }
    if (typeof normalizeFuncOverlayFields === "function") {
      normalizeFuncOverlayFields(state.project.obverse);
      normalizeFuncOverlayFields(state.project.reverse);
    }
    syncFormFromProject({ force: true });
    updateProjectStatusBadges();
    if (typeof syncZ1ProbeInputs === "function") {
      syncZ1ProbeInputs();
    }
    if (backend?.mode !== "web" && typeof refreshZ1Status === "function") {
      refreshZ1Status({ silent: true });
    }
    if (isWeb) {
      setBusy(true, "Rendering initial 3D relief preview…");
    }
    await refreshReliefPreview();
  } finally {
    if (isWeb) {
      setBusy(false);
    }
  }
}

init();
