import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

// True CNC Z-up coordinates: X = rotary axis, Y = cross, Z = spindle vertical up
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
  { key: "end_mill", label: "End Mills", addLabel: "+ End Mill" },
  { key: "ball_nose", label: "Ball Nose Mills", addLabel: "+ Ball Mill" },
  { key: "engraving", label: "Engraving Bits", addLabel: "+ Engraving Bit" },
  { key: "chamfer", label: "Chamfering Bits", addLabel: "+ Chamfer Bit" },
];
const VALID_TOOL_CATEGORIES = new Set(TOOL_CATEGORIES.map((c) => c.key));

const ROTARY_STRATEGIES = [
  { value: "rotary_roughing", label: "Rotary Roughing (Multi-Pass Stock Clearing)", short: "Rough" },
  { value: "rotary_spiral", label: "Continuous Spiral Finish (Helical A-Axis)", short: "Spiral" },
  { value: "rotary_axial", label: "Axial Raster Finish (Along X-Axis)", short: "Axial" },
  { value: "rotary_rest_detail", label: "Rotary Rest Detail (Uncut Pockets)", short: "Rest Detail" },
];

const PRESET_LABELS = {
  fluted_column: "Fluted Column",
  helical_ring: "Helical Ring",
  knurled_cylinder: "Knurled Cylinder",
  chess_pawn: "Chess Pawn",
};

const state = {
  project: null,
  tools: [],
  targetGrid: null,
  activeStage: "target", // "target" | "raw" | op_id
  opResults: [], // streamed { op_id, op_name, strategy, tool_name, stats, stock_grid, moves }
  totalCycleTimeSec: 0,
  collapsedOps: new Set(),
  collapsedTools: new Set(),
  collapsedToolGroups: new Set(),
  toolPresetTab: new Map(),
  exportedFiles: [],
  activeExportFileIdx: 0,
  previewTimer: null,
  previewInFlight: false,
  previewQueued: false,
  saveProjectTimer: null,
  isGenerating: false,
  genAbortController: null,
  timelineEntries: [],
  timelineTotalSegs: 0,
  timelineFrac: 1.0,
  timelinePlaying: false,
  timelineLastTs: 0,
  timelineRafId: null,
  cameraInitialized: false,
};

// ============================================================================
// UTILITY HELPERS
// ============================================================================
function decodeFloat32B64(b64) {
  if (!b64) return new Float32Array(0);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function decodeUint8B64(b64) {
  if (!b64) return new Uint8Array(0);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function decodeRolesB64(b64, expectedCount) {
  if (!b64) return new Uint8Array(expectedCount || 0);
  const bytes = decodeUint8B64(b64);
  if (expectedCount && bytes.length === expectedCount * 4) {
    // Handle Int32 / Float32 encoded roles defensively
    const f32 = new Float32Array(bytes.buffer);
    const i32 = new Int32Array(bytes.buffer);
    const out = new Uint8Array(expectedCount);
    const looksFloat = f32.length > 0 && Number.isFinite(f32[0]) && f32[0] >= 0 && f32[0] <= 10 && Math.abs(i32[0]) > 10;
    for (let i = 0; i < expectedCount; i++) {
      out[i] = looksFloat ? Math.round(f32[i]) : i32[i] & 0xff;
    }
    return out;
  }
  return bytes;
}

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function parseNum(val, fallback) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function fmtCompactNum(val, fallback = 0.1) {
  const n = Number.isFinite(Number(val)) ? Number(val) : fallback;
  return parseFloat(n.toFixed(3)).toString();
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

function generateUniqueId(prefix, existingItems = []) {
  const used = new Set(existingItems.map((x) => x.id));
  let candidate = "";
  do {
    candidate = `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
  } while (used.has(candidate));
  return candidate;
}

function setBusy(busy, msg = "Working...") {
  const el = document.getElementById("busyOverlay");
  const msgEl = document.getElementById("busyMessage");
  if (msgEl) msgEl.textContent = msg;
  if (el) el.style.display = busy ? "flex" : "none";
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
  if (level === "error") item.style.borderColor = "var(--danger)";
  else if (level === "warn") item.style.borderColor = "#f59e0b";
  item.textContent = msg;
  wrap.appendChild(item);
  requestAnimationFrame(() => item.classList.add("visible"));
  const durationMs = level === "warn" ? 5500 : level === "error" ? 4200 : 2600;
  setTimeout(() => {
    item.classList.remove("visible");
    setTimeout(() => item.remove(), 200);
  }, durationMs);
}

function getToolCategory(t) {
  if (!t) return "end_mill";
  if (t.category && VALID_TOOL_CATEGORIES.has(t.category)) return t.category;
  if (t.tool_type === "flat") return "end_mill";
  if (t.tool_type === "ball" || t.tool_type === "tapered_ball") return "ball_nose";
  if (t.tool_type === "v_engrave") {
    if (String(t.name || "").toLowerCase().includes("chamfer") || Number(t.included_angle_deg) >= 80) {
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
  const ang = fmtCompactNum(t.included_angle_deg, 30);
  const tip = fmtCompactNum(t.tip_diameter, 0.1);
  if (t.tool_type === "v_engrave") {
    return getToolCategory(t) === "chamfer" ? `Chamfer ${ang}° Ø${tip}` : `V ${ang}° Ø${tip}`;
  }
  return `Taper ${ang}° Ø${tip}`;
}

function getToolCutPreset(tool, matKey) {
  const fallback = {
    rpm: parseNum(tool?.default_rpm, 12000),
    feed_xy: parseNum(tool?.default_feed_xy, 300),
    feed_z: parseNum(tool?.default_feed_z, 100),
    stepdown: parseNum(tool?.default_stepdown, 0.15),
    stepover: parseNum(tool?.default_stepover, 0.25),
  };
  if (!tool || !matKey || matKey === "default") return fallback;
  const p = tool.material_presets?.[matKey];
  if (!p) return fallback;
  return {
    rpm: parseNum(p.rpm, fallback.rpm),
    feed_xy: parseNum(p.feed_xy, fallback.feed_xy),
    feed_z: parseNum(p.feed_z, fallback.feed_z),
    stepdown: parseNum(p.stepdown, fallback.stepdown),
    stepover: parseNum(p.stepover, fallback.stepover),
  };
}

function getStrategyShort(strategy) {
  return ROTARY_STRATEGIES.find((s) => s.value === strategy)?.short || strategy;
}

// ============================================================================
// FLOATING HELP TOOLTIPS
// ============================================================================
(function initTooltips() {
  const tipEl = document.createElement("div");
  tipEl.className = "floating-tooltip";
  document.body.appendChild(tipEl);

  let activeTarget = null;
  function positionTip(target) {
    const rect = target.getBoundingClientRect();
    const tw = tipEl.offsetWidth || 240;
    const th = tipEl.offsetHeight || 50;
    let left = rect.left + rect.width / 2 - tw / 2;
    let top = rect.top - th - 8;
    if (left < 8) left = 8;
    if (left + tw > window.innerWidth - 8) left = window.innerWidth - tw - 8;
    if (top < 8) top = rect.bottom + 8;
    tipEl.style.left = `${left}px`;
    tipEl.style.top = `${top}px`;
  }

  document.addEventListener("mouseover", (e) => {
    const target = e.target?.closest?.(".help-tip[data-tip]");
    if (!target) return;
    activeTarget = target;
    tipEl.textContent = target.getAttribute("data-tip") || "";
    tipEl.classList.add("visible");
    positionTip(target);
  });

  document.addEventListener("mouseout", (e) => {
    if (!activeTarget) return;
    if (!e.relatedTarget || !activeTarget.contains(e.relatedTarget)) {
      activeTarget = null;
      tipEl.classList.remove("visible");
    }
  });
})();

// ============================================================================
// THREE.JS 3D CYLINDRICAL VIEWPORT
// ============================================================================
const container = document.getElementById("threeContainer");
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(38, 1, 0.2, 2000);
camera.position.set(30, -68, 42);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
container.appendChild(renderer.domElement);

const pmremGenerator = new THREE.PMREMGenerator(renderer);
scene.environment = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.78;

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(30, 0, 0);

const hemiLight = new THREE.HemisphereLight(0xe0f2fe, 0x1e293b, 0.75);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfffbeb, 2.2);
keyLight.position.set(45, -55, 55);
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x93c5fd, 1.15);
fillLight.position.set(-40, 48, 30);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xfde68a, 0.65);
rimLight.position.set(20, 35, -45);
scene.add(rimLight);

const refGrid = new THREE.GridHelper(160, 32, 0x334155, 0x1e293b);
refGrid.rotation.x = Math.PI / 2;
refGrid.position.set(30, 0, -24);
scene.add(refGrid);

// Scene Groups
const cylinderGroup = new THREE.Group();
const chuckGroup = new THREE.Group();
const toolpathGroup = new THREE.Group();
const toolMarkerGroup = new THREE.Group();
scene.add(cylinderGroup);
scene.add(chuckGroup);
scene.add(toolpathGroup);
scene.add(toolMarkerGroup);

// Animated 3D Endmill / Spindle Cutter Cone
(function initToolMarker() {
  toolMarkerGroup.visible = false;
  const coneHeight = 4.2;
  const coneGeom = new THREE.ConeGeometry(0.7, coneHeight, 24);
  // Tip at (0,0,0), base at +Z so orienting local +Z along radial outward vector points tip inward to cut!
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

  const shankGeom = new THREE.CylinderGeometry(0.65, 0.65, 6.0, 20);
  shankGeom.rotateX(Math.PI / 2);
  shankGeom.translate(0, 0, coneHeight + 3.0);
  const shankMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0e7490,
    emissiveIntensity: 0.35,
    metalness: 0.55,
    roughness: 0.28,
  });
  toolMarkerGroup.add(new THREE.Mesh(shankGeom, shankMat));

  const ringGeom = new THREE.RingGeometry(0.45, 0.85, 24);
  ringGeom.translate(0, 0, 0.06);
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0x22d3ee,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.9,
  });
  toolMarkerGroup.add(new THREE.Mesh(ringGeom, ringMat));
})();

const _upVec = new THREE.Vector3(0, 0, 1);
const _radVec = new THREE.Vector3();

function updateToolMarkerRotary(x, r, aDeg, visible = true) {
  if (!visible) {
    toolMarkerGroup.visible = false;
    return;
  }
  const aRad = (aDeg * Math.PI) / 180;
  const sinA = Math.sin(aRad);
  const cosA = Math.cos(aRad);
  toolMarkerGroup.position.set(x, r * sinA, r * cosA);
  _radVec.set(0, sinA, cosA).normalize();
  toolMarkerGroup.quaternion.setFromUnitVectors(_upVec, _radVec);
  toolMarkerGroup.visible = true;
}

function disposeGroup(group) {
  while (group.children.length > 0) {
    const obj = group.children[0];
    group.remove(obj);
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
  }
}

function resizeViewport() {
  const w = container.clientWidth || 800;
  const h = container.clientHeight || 600;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener("resize", resizeViewport);
resizeViewport();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();

function setCameraPreset(preset) {
  const stockLen = state.project?.stock?.length || 60;
  const stockRad = (state.project?.stock?.diameter || 25) * 0.5;
  const xMin = state.targetGrid?.x_min ?? 0;
  const xMax = state.targetGrid?.x_max ?? stockLen;
  const cx = 0.5 * (xMin + xMax);
  const span = Math.max(stockLen, stockRad * 4, 30);
  const dist = span * 1.45;

  controls.target.set(cx, 0, 0);
  if (preset === "iso") {
    camera.position.set(cx + dist * 0.52, -dist * 0.82, dist * 0.56);
  } else if (preset === "side") {
    camera.position.set(cx, -dist * 1.05, 0.01);
  } else if (preset === "end") {
    camera.position.set(cx + dist * 1.15, 0, 0.01);
  } else if (preset === "top") {
    camera.position.set(cx, -0.01, dist * 1.1);
  }
  controls.update();
}

// ============================================================================
// CYLINDRICAL MESH & CHUCK / TAILSTOCK BUILDERS
// ============================================================================
function rebuildChuckAndAxis(grid) {
  disposeGroup(chuckGroup);
  const show = document.getElementById("chkShowChuck")?.checked ?? true;
  chuckGroup.visible = show;
  if (!show) return;

  const stockLen = state.project?.stock?.length || 60;
  const stockRad = grid?.stock_radius ?? (state.project?.stock?.diameter || 25) * 0.5;
  const xMin = grid?.x_min ?? 0;
  const xMax = grid?.x_max ?? stockLen;
  const machMin = grid?.machinable_x_min ?? xMin + (state.project?.stock?.chuck_margin_x || 8);
  const machMax = grid?.machinable_x_max ?? xMax - (state.project?.stock?.tailstock_margin_x || 4);

  // Update reference grid position below cylinder
  const cx = 0.5 * (xMin + xMax);
  refGrid.position.set(cx, 0, -(stockRad + 10));

  // 1. Semi-transparent 3-jaw rotary chuck on -X end
  const chuckR = Math.max(stockRad * 1.55, stockRad + 7.5);
  const chuckDepth = Math.max(14, Math.min(26, stockLen * 0.3));
  const chuckBodyMat = new THREE.MeshStandardMaterial({
    color: 0x475569,
    metalness: 0.75,
    roughness: 0.35,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  const chuckBodyGeom = new THREE.CylinderGeometry(chuckR, chuckR * 1.04, chuckDepth, 36);
  chuckBodyGeom.rotateZ(Math.PI / 2);
  chuckBodyGeom.translate(xMin - chuckDepth * 0.5, 0, 0);
  chuckGroup.add(new THREE.Mesh(chuckBodyGeom, chuckBodyMat));

  // 3 radial clamping jaws at 0°, 120°, 240°
  const jawLen = Math.max(4.5, Math.min(10, (state.project?.stock?.chuck_margin_x || 8) * 0.85));
  const jawThick = Math.max(2.6, chuckR * 0.22);
  const jawHeight = Math.max(3.5, chuckR - stockRad + 2.0);
  const jawMat = new THREE.MeshStandardMaterial({
    color: 0x94a3b8,
    metalness: 0.8,
    roughness: 0.3,
    transparent: true,
    opacity: 0.58,
  });
  for (let k = 0; k < 3; k++) {
    const ang = (k * 2 * Math.PI) / 3;
    const jawGeom = new THREE.BoxGeometry(jawLen, jawThick, jawHeight);
    const jawMesh = new THREE.Mesh(jawGeom, jawMat);
    const rCenter = stockRad + jawHeight * 0.5 - 0.6;
    jawMesh.position.set(xMin + jawLen * 0.35, rCenter * Math.sin(ang), rCenter * Math.cos(ang));
    jawMesh.rotation.x = -ang;
    chuckGroup.add(jawMesh);
  }

  // 2. Tailstock live center on +X end
  const coneLen = Math.max(8, Math.min(16, stockRad * 1.1));
  const tailMat = new THREE.MeshStandardMaterial({
    color: 0x64748b,
    metalness: 0.72,
    roughness: 0.32,
    transparent: true,
    opacity: 0.48,
    depthWrite: false,
  });
  const tailConeGeom = new THREE.ConeGeometry(Math.max(4.5, stockRad * 0.45), coneLen, 24);
  // Point cone tip toward -X (touching xMax)
  tailConeGeom.rotateZ(Math.PI / 2);
  tailConeGeom.translate(xMax + coneLen * 0.5, 0, 0);
  chuckGroup.add(new THREE.Mesh(tailConeGeom, tailMat));

  const tailBarrelGeom = new THREE.CylinderGeometry(Math.max(5.5, stockRad * 0.55), Math.max(5.5, stockRad * 0.55), 12, 24);
  tailBarrelGeom.rotateZ(Math.PI / 2);
  tailBarrelGeom.translate(xMax + coneLen + 6, 0, 0);
  chuckGroup.add(new THREE.Mesh(tailBarrelGeom, tailMat));

  // 3. Machinable boundary guide rings at machMin and machMax
  const ringMat = new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.65 });
  const ringR = stockRad + 0.35;
  for (const xRing of [machMin, machMax]) {
    if (xRing > xMin + 0.1 && xRing < xMax - 0.1) {
      const pts = [];
      for (let s = 0; s <= 96; s++) {
        const th = (s / 96) * Math.PI * 2;
        pts.push(new THREE.Vector3(xRing, ringR * Math.sin(th), ringR * Math.cos(th)));
      }
      chuckGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
    }
  }

  // 4. X-axis rotary centerline indicator
  const axisPts = [
    new THREE.Vector3(xMin - chuckDepth - 6, 0, 0),
    new THREE.Vector3(xMax + coneLen + 18, 0, 0),
  ];
  const axisMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.72 });
  chuckGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(axisPts), axisMat));

  // Small origin axes triad at (xMin, 0, 0)
  const axes = new THREE.AxesHelper(Math.max(8, stockRad * 0.9));
  axes.position.set(xMin, 0, 0);
  chuckGroup.add(axes);
}

function buildCylinderEndCap(xPos, nTheta, radiiEdge, baseCol, matCfg, outwardSign) {
  const vCount = nTheta + 1; // index 0 is center (xPos, 0, 0)
  const pos = new Float32Array(vCount * 3);
  const col = new Float32Array(vCount * 3);
  const idx = new Uint32Array(nTheta * 3);

  pos[0] = xPos;
  pos[1] = 0;
  pos[2] = 0;
  col[0] = baseCol.r * 0.84;
  col[1] = baseCol.g * 0.84;
  col[2] = baseCol.b * 0.84;

  for (let i = 0; i < nTheta; i++) {
    const th = (i / nTheta) * Math.PI * 2;
    const r = radiiEdge[i];
    const v = i + 1;
    pos[v * 3] = xPos;
    pos[v * 3 + 1] = r * Math.sin(th);
    pos[v * 3 + 2] = r * Math.cos(th);
    col[v * 3] = baseCol.r * 0.92;
    col[v * 3 + 1] = baseCol.g * 0.92;
    col[v * 3 + 2] = baseCol.b * 0.92;

    const vNext = ((i + 1) % nTheta) + 1;
    if (outwardSign > 0) {
      idx[i * 3] = 0;
      idx[i * 3 + 1] = vNext;
      idx[i * 3 + 2] = v;
    } else {
      idx[i * 3] = 0;
      idx[i * 3 + 1] = v;
      idx[i * 3 + 2] = vNext;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geom.setIndex(new THREE.BufferAttribute(idx, 1));
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    metalness: matCfg.metalness,
    roughness: matCfg.roughness,
    side: THREE.DoubleSide,
  });
  return new THREE.Mesh(geom, mat);
}

function getActiveGridForStage() {
  const stockRad = (state.project?.stock?.diameter || 25) * 0.5;
  const stockLen = state.project?.stock?.length || 60;

  if (state.activeStage === "raw") {
    const nTheta = 96;
    const nX = 48;
    const radii = new Float32Array(nTheta * nX);
    radii.fill(stockRad);
    return {
      n_theta: nTheta,
      n_x: nX,
      x_min: state.targetGrid?.x_min ?? 0,
      x_max: state.targetGrid?.x_max ?? stockLen,
      stock_radius: stockRad,
      machinable_x_min: state.targetGrid?.machinable_x_min ?? (state.project?.stock?.chuck_margin_x || 8),
      machinable_x_max: state.targetGrid?.machinable_x_max ?? (stockLen - (state.project?.stock?.tailstock_margin_x || 4)),
      min_r: stockRad,
      max_r: stockRad,
      radiiArr: radii,
      restArr: null,
    };
  }

  if (state.activeStage !== "target") {
    const opRes = state.opResults.find((o) => o.op_id === state.activeStage);
    if (opRes && opRes.stock_grid) {
      const g = opRes.stock_grid;
      return {
        ...g,
        radiiArr: decodeFloat32B64(g.radii_b64),
        restArr: g.rest_b64 ? decodeFloat32B64(g.rest_b64) : null,
      };
    }
  }

  if (!state.targetGrid) return null;
  return {
    ...state.targetGrid,
    radiiArr: decodeFloat32B64(state.targetGrid.radii_b64),
    restArr: state.targetGrid.rest_b64 ? decodeFloat32B64(state.targetGrid.rest_b64) : null,
  };
}

function rebuildCylinderMesh() {
  disposeGroup(cylinderGroup);
  const grid = getActiveGridForStage();
  if (!grid || !grid.radiiArr || grid.radiiArr.length === 0) return;

  const nTheta = grid.n_theta;
  const nX = grid.n_x;
  const xMin = grid.x_min;
  const xMax = grid.x_max;
  const radii = grid.radiiArr;
  const showHeat = document.getElementById("chkRestHeatmap")?.checked ?? true;
  const restArr = showHeat && state.activeStage !== "target" && state.activeStage !== "raw" ? grid.restArr : null;

  const matCfg = MATERIAL_COLORS[state.project?.stock?.material_preset] || MATERIAL_COLORS.brass;
  const baseCol = matCfg.base;

  const minR = Number.isFinite(grid.min_r) ? grid.min_r : Math.min(...radii.slice(0, Math.min(radii.length, 4096)));
  const maxR = Number.isFinite(grid.max_r) ? grid.max_r : grid.stock_radius || 12.5;
  const rSpan = Math.max(0.05, maxR - minR);

  const cosArr = new Float32Array(nTheta);
  const sinArr = new Float32Array(nTheta);
  for (let i = 0; i < nTheta; i++) {
    const th = (i / nTheta) * Math.PI * 2;
    sinArr[i] = Math.sin(th);
    cosArr[i] = Math.cos(th);
  }

  const xCoords = new Float32Array(nX);
  for (let j = 0; j < nX; j++) {
    xCoords[j] = nX > 1 ? xMin + (j / (nX - 1)) * (xMax - xMin) : xMin;
  }

  const vCount = nTheta * nX;
  const pos = new Float32Array(vCount * 3);
  const col = new Float32Array(vCount * 3);
  const leftEdgeR = new Float32Array(nTheta);
  const rightEdgeR = new Float32Array(nTheta);

  for (let i = 0; i < nTheta; i++) {
    const s = sinArr[i];
    const c = cosArr[i];
    const rowOff = i * nX;
    for (let j = 0; j < nX; j++) {
      const idx = rowOff + j;
      const r = Math.max(0.05, radii[idx] || 0.05);
      if (j === 0) leftEdgeR[i] = r;
      if (j === nX - 1) rightEdgeR[i] = r;

      const pOff = idx * 3;
      pos[pOff] = xCoords[j];
      pos[pOff + 1] = r * s;
      pos[pOff + 2] = r * c;

      const hNorm = Math.max(0, Math.min(1, (r - minR) / rSpan));
      const shade = 0.72 + 0.34 * hNorm;
      let cr = Math.min(1, baseCol.r * shade);
      let cg = Math.min(1, baseCol.g * shade);
      let cb = Math.min(1, baseCol.b * shade);

      if (restArr && idx < restArr.length) {
        const rv = restArr[idx];
        if (rv > 0.025) {
          const t = Math.min(1.0, (rv - 0.025) / 0.8);
          const hr = 0.98;
          const hg = 0.44 * (1.0 - 0.72 * t);
          const hb = 0.08;
          const mix = 0.35 + 0.65 * t;
          cr = cr * (1 - mix) + hr * mix;
          cg = cg * (1 - mix) + hg * mix;
          cb = cb * (1 - mix) + hb * mix;
        }
      }
      col[pOff] = cr;
      col[pOff + 1] = cg;
      col[pOff + 2] = cb;
    }
  }

  // Seamless periodic triangle index buffer across 0°/360° seam
  const quadCount = nTheta * (nX - 1);
  const indices = new Uint32Array(quadCount * 6);
  let ptr = 0;
  for (let i = 0; i < nTheta; i++) {
    const iNext = (i + 1) % nTheta;
    const row0 = i * nX;
    const row1 = iNext * nX;
    for (let j = 0; j < nX - 1; j++) {
      const v00 = row0 + j;
      const v01 = row0 + j + 1;
      const v10 = row1 + j;
      const v11 = row1 + j + 1;
      indices[ptr++] = v00;
      indices[ptr++] = v01;
      indices[ptr++] = v11;
      indices[ptr++] = v00;
      indices[ptr++] = v11;
      indices[ptr++] = v10;
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    metalness: matCfg.metalness,
    roughness: matCfg.roughness,
    side: THREE.DoubleSide,
  });
  cylinderGroup.add(new THREE.Mesh(geom, mat));

  // Closed crisp end caps at xMin (-X) and xMax (+X)
  cylinderGroup.add(buildCylinderEndCap(xMin, nTheta, leftEdgeR, baseCol, matCfg, -1));
  cylinderGroup.add(buildCylinderEndCap(xMax, nTheta, rightEdgeR, baseCol, matCfg, +1));

  rebuildChuckAndAxis(grid);

  if (!state.cameraInitialized) {
    state.cameraInitialized = true;
    setCameraPreset("iso");
  }
}

// ============================================================================
// 3D WRAPPED TOOLPATH RENDERING & TIMELINE SCRUBBING
// ============================================================================
function rebuildToolpaths3D() {
  disposeGroup(toolpathGroup);
  state.timelineEntries = [];
  state.timelineTotalSegs = 0;

  const showCut = document.getElementById("chkShowCut")?.checked ?? true;
  const showPre = document.getElementById("chkShowPreRelief")?.checked ?? true;
  const showRapids = document.getElementById("chkShowRapids")?.checked ?? false;

  if (!state.opResults || state.opResults.length === 0) {
    updateTimelineBarVisibility();
    updateToolMarkerRotary(0, 0, 0, false);
    return;
  }

  const stockRad = state.targetGrid?.stock_radius ?? (state.project?.stock?.diameter || 25) * 0.5;
  const zOrigin = state.project?.stock?.z_origin || "centerline";

  let globalSegCursor = 0;

  for (const opRes of state.opResults) {
    const moves = opRes.moves;
    if (!moves || !moves.x_b64) continue;
    const xs = decodeFloat32B64(moves.x_b64);
    const zs = decodeFloat32B64(moves.z_b64);
    const as = decodeFloat32B64(moves.a_b64);
    const count = Math.min(xs.length, zs.length, as.length);
    if (count < 2) continue;
    const roles = decodeRolesB64(moves.role_b64, count);

    // Detect whether z values are centerline radius (positive ~stockRad) or surface-relative
    let maxZ = -1e9;
    for (let k = 0; k < Math.min(count, 256); k++) {
      if (zs[k] > maxZ) maxZ = zs[k];
    }
    const zOffset = zOrigin === "surface" && maxZ <= stockRad * 0.65 && maxZ < 5.0 ? stockRad : 0.0;

    // Build ordered per-segment runs grouped by role so timeline scrubbing draws in exact execution order!
    const runs = []; // { role, pts: [x0,y0,z0, x1,y1,z1, ...], meta: [x1, r1, a1, ...] }
    let curRun = null;

    const pushSegment = (role, x0, r0, a0, x1, r1, a1) => {
      // Subdivide large angular steps so rotary arcs wrap smoothly around the cylinder
      const dA = a1 - a0;
      const steps = Math.max(1, Math.min(24, Math.ceil(Math.abs(dA) / 6.0)));
      if (!curRun || curRun.role !== role) {
        curRun = { role, pts: [], meta: [] };
        runs.push(curRun);
      }
      let px = x0;
      let pr = r0;
      let pa = a0;
      const rad0 = (pa * Math.PI) / 180;
      let py = pr * Math.sin(rad0);
      let pz = pr * Math.cos(rad0);

      for (let s = 1; s <= steps; s++) {
        const u = s / steps;
        const nx = x0 + (x1 - x0) * u;
        const nr = r0 + (r1 - r0) * u;
        const na = a0 + dA * u;
        const nRad = (na * Math.PI) / 180;
        const ny = nr * Math.sin(nRad);
        const nz = nr * Math.cos(nRad);
        curRun.pts.push(px, py, pz, nx, ny, nz);
        curRun.meta.push(nx, nr, na);
        px = nx;
        py = ny;
        pz = nz;
      }
    };

    for (let k = 1; k < count; k++) {
      const role = roles[k];
      if (role === 0 && !showRapids) continue;
      if (role === 2 && !showPre) continue;
      if (role !== 0 && role !== 2 && !showCut) continue;

      const r0 = Math.max(0.1, zs[k - 1] + zOffset);
      const r1 = Math.max(0.1, zs[k] + zOffset);
      pushSegment(role, xs[k - 1], r0, as[k - 1], xs[k], r1, as[k]);
    }

    const segments = [];
    let opTotalSegs = 0;

    for (const run of runs) {
      const segCount = run.meta.length / 3;
      if (segCount <= 0) continue;
      const posArr = new Float32Array(run.pts);
      const metaArr = new Float32Array(run.meta);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));

      let color = 0x22d3ee;
      let opacity = 0.9;
      if (run.role === 0) {
        color = 0xa855f7;
        opacity = 0.42;
      } else if (run.role === 2) {
        color = 0xf59e0b;
        opacity = 0.92;
      }

      const mat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity,
      });
      const lineSeg = new THREE.LineSegments(geom, mat);
      toolpathGroup.add(lineSeg);

      segments.push({ lineSeg, segCount, meta: metaArr, role: run.role });
      opTotalSegs += segCount;
    }

    if (opTotalSegs > 0) {
      state.timelineEntries.push({
        opId: opRes.op_id,
        opName: opRes.op_name,
        segments,
        totalSegs: opTotalSegs,
        startSeg: globalSegCursor,
        endSeg: globalSegCursor + opTotalSegs,
      });
      globalSegCursor += opTotalSegs;
    }
  }

  state.timelineTotalSegs = globalSegCursor;
  for (const entry of state.timelineEntries) {
    entry.startFrac = globalSegCursor > 0 ? entry.startSeg / globalSegCursor : 0;
    entry.endFrac = globalSegCursor > 0 ? entry.endSeg / globalSegCursor : 1;
  }

  updateTimelineBarVisibility();
  applyTimelineFraction(state.timelineFrac, { syncStage: false });
}

function updateTimelineBarVisibility() {
  const bar = document.getElementById("timelineBar");
  if (!bar) return;
  const hasOps = state.opResults.length > 0 && state.timelineTotalSegs > 0;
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
  const baseDurationSec = Math.max(40, Math.min(320, (state.timelineTotalSegs || 4000) / 120));
  const nextFrac = Math.min(1.0, state.timelineFrac + (dt * speed) / baseDurationSec);
  applyTimelineFraction(nextFrac, { syncStage: true });
  if (nextFrac >= 1.0) {
    stopTimelinePlayback();
  } else {
    state.timelineRafId = requestAnimationFrame(stepTimelinePlayback);
  }
}

function startTimelinePlayback() {
  if (!state.timelineEntries.length) return;
  if (state.timelineFrac >= 0.9999) state.timelineFrac = 0.0;
  state.timelinePlaying = true;
  state.timelineLastTs = performance.now();
  const btn = document.getElementById("btnTimelinePlay");
  if (btn) btn.textContent = "⏸";
  state.timelineRafId = requestAnimationFrame(stepTimelinePlayback);
}

function applyTimelineFraction(frac, { syncStage = false } = {}) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(frac) ? frac : 1.0));
  state.timelineFrac = clamped;

  const slider = document.getElementById("timelineSlider");
  if (slider) slider.value = String(Math.round(clamped * 1000));

  const readout = document.getElementById("timelineReadout");
  const entries = state.timelineEntries;
  if (!entries.length || state.timelineTotalSegs === 0) {
    if (readout) readout.textContent = `${Math.round(clamped * 100)}%`;
    updateToolMarkerRotary(0, 0, 0, false);
    return;
  }

  const stageOpIdx =
    !syncStage && state.activeStage !== "target" && state.activeStage !== "raw"
      ? entries.findIndex((e) => e.opId === state.activeStage)
      : -1;

  const hideAll = !syncStage && state.activeStage === "raw";

  let markerX = 0;
  let markerR = 0;
  let markerA = 0;
  let hasMarker = false;
  let activeLabel = "";

  if (hideAll || clamped <= 0) {
    for (const entry of entries) {
      for (const seg of entry.segments) seg.lineSeg.geometry.setDrawRange(0, 0);
    }
    if (readout) readout.textContent = "0%";
    updateToolMarkerRotary(0, 0, 0, false);
    return;
  }

  const targetGlobalSeg = Math.floor(clamped * state.timelineTotalSegs);

  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    const isVisibleByStage = stageOpIdx < 0 || i === stageOpIdx;

    if (!isVisibleByStage) {
      for (const seg of entry.segments) seg.lineSeg.geometry.setDrawRange(0, 0);
      continue;
    }

    let opSegBudget = entry.totalSegs;
    if (stageOpIdx < 0) {
      opSegBudget = Math.max(0, Math.min(entry.totalSegs, targetGlobalSeg - entry.startSeg));
    } else {
      opSegBudget = Math.floor(clamped * entry.totalSegs);
    }

    let remaining = opSegBudget;
    for (const seg of entry.segments) {
      const drawSegs = Math.max(0, Math.min(seg.segCount, remaining));
      seg.lineSeg.geometry.setDrawRange(0, drawSegs * 2);
      if (drawSegs > 0) {
        const mOff = (drawSegs - 1) * 3;
        markerX = seg.meta[mOff];
        markerR = seg.meta[mOff + 1];
        markerA = seg.meta[mOff + 2];
        hasMarker = true;
        activeLabel = entry.opName;
      }
      remaining -= drawSegs;
    }
  }

  const pct = Math.round(clamped * 100);
  if (readout) {
    readout.textContent = activeLabel
      ? `${pct}% · ${activeLabel} (A${markerA.toFixed(0)}°)`
      : `${pct}%`;
  }
  updateToolMarkerRotary(markerX, markerR, markerA, hasMarker && clamped < 0.9999);
}

// ============================================================================
// STAGE PILLS & HUD
// ============================================================================
function renderStagePills() {
  const wrap = document.getElementById("stagePills");
  if (!wrap) return;
  wrap.innerHTML = "";

  const basePills = [
    { id: "target", label: "Target Model" },
    { id: "raw", label: "Raw Cylinder" },
  ];
  state.opResults.forEach((op, idx) => {
    basePills.push({ id: op.op_id, label: `After Op ${idx + 1}: ${op.op_name}` });
  });

  if (!basePills.some((p) => p.id === state.activeStage)) {
    state.activeStage = "target";
  }

  for (const p of basePills) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `pill ${state.activeStage === p.id ? "active" : ""}`;
    btn.dataset.stage = p.id;
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      state.activeStage = p.id;
      renderStagePills();
      rebuildCylinderMesh();
      applyTimelineFraction(state.timelineFrac, { syncStage: false });
    });
    wrap.appendChild(btn);
  }
}

function updateHudAndSummaries() {
  if (!state.project) return;
  const st = state.project.stock;
  const machLen = Math.max(0, st.length - st.chuck_margin_x - st.tailstock_margin_x);
  const stockR = st.diameter * 0.5;

  const dimEl = document.getElementById("hudStockDim");
  if (dimEl) dimEl.textContent = `Ø${st.diameter.toFixed(1)} × ${st.length.toFixed(1)} mm`;

  const origEl = document.getElementById("hudZOrigin");
  if (origEl) {
    origEl.textContent = st.z_origin === "surface" ? "Surface (Z0 = Outer Ø)" : "Centerline (Z0 = Axis)";
  }

  const sumPill = document.getElementById("rotStockSummary");
  if (sumPill) {
    sumPill.textContent = `R=${stockR.toFixed(2)}mm · Machinable X: ${st.chuck_margin_x.toFixed(1)}..${(st.length - st.tailstock_margin_x).toFixed(1)}mm (${machLen.toFixed(1)}mm) · Core ≥ ${st.min_core_radius.toFixed(1)}mm`;
  }

  const hudMetric = document.getElementById("hudSummaryMetric");
  if (hudMetric) {
    if (state.opResults.length > 0) {
      hudMetric.innerHTML = `Computed <strong>${state.opResults.length}</strong> pass(es) · Est. Cycle: <strong>${formatDuration(state.totalCycleTimeSec)}</strong>`;
    } else {
      hudMetric.innerHTML = `Click <strong>Generate Toolpaths</strong> to simulate 4th-axis rotary machining`;
    }
  }
}

// ============================================================================
// FORM BINDING & PROJECT SYNC
// ============================================================================
function populateFormFromProject() {
  if (!state.project) return;
  const p = state.project;
  const st = p.stock;
  const src = p.source;
  const post = p.post;

  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.value = String(v ?? "");
  };
  const setChk = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.checked = Boolean(v);
  };

  setVal("rotProjName", p.name);
  setVal("rotDiameter", st.diameter);
  setVal("rotLength", st.length);
  setVal("rotChuckMargin", st.chuck_margin_x);
  setVal("rotTailstockMargin", st.tailstock_margin_x);
  setVal("rotMinCoreRadius", st.min_core_radius);
  setVal("rotMaterialPreset", st.material_preset);
  setVal("rotZOrigin", st.z_origin);
  setVal("rotGridRes", st.grid_resolution);
  setVal("rotSafeZ", st.safe_z);
  setVal("rotSkimClearance", st.skim_clearance);

  setVal("rotReliefDepth", src.relief_depth);
  setVal("rotWrapRepeats", src.wrap_repeats);
  setVal("rotAngleOffset", src.angle_offset_deg);
  setVal("rotOffsetX", src.offset_x);
  setVal("rotScaleX", src.scale_x_pct);
  setVal("rotSmoothing", src.smoothing_sigma);
  setVal("rotMeshAxis", src.mesh_axis);
  setChk("rotInvert", src.invert);

  setVal("rotPostToolMode", post.tool_change_mode);
  setVal("rotPostFeedMode", post.feed_mode);
  setVal("rotPostADir", post.a_axis_direction);
  setVal("rotPostWarmup", post.spindle_warmup_sec);
  setChk("rotPostContinuousA", post.continuous_a);
  setChk("rotPostAirAssist", post.air_assist);
  setChk("rotPostReturnG28", post.return_g28);

  updateSourceBadgeUI();
  updateHudAndSummaries();
}

function updateSourceBadgeUI() {
  if (!state.project) return;
  const src = state.project.source;
  const badge = document.getElementById("rotSourceBadge");
  const info = document.getElementById("rotSourceInfo");

  if (badge) {
    if (src.source_type === "procedural") {
      badge.textContent = `Procedural: ${PRESET_LABELS[src.procedural_preset] || src.procedural_preset}`;
    } else if (src.source_type === "mesh") {
      badge.textContent = `3D Mesh: ${src.source_filename || "Uploaded STL/OBJ"}`;
    } else {
      badge.textContent = `Heightmap: ${src.source_filename || "Uploaded Image"}`;
    }
  }
  if (info) {
    info.textContent = src.mesh_info || "";
  }

  document.querySelectorAll("#rotPresetGrid .preset-btn").forEach((btn) => {
    const isAct = src.source_type === "procedural" && btn.dataset.preset === src.procedural_preset;
    btn.classList.toggle("active", isAct);
  });
}

function readFormIntoProject() {
  if (!state.project) return;
  const st = state.project.stock;
  const src = state.project.source;
  const post = state.project.post;

  const num = (id, fb, minV = -Infinity, maxV = Infinity) => {
    const el = document.getElementById(id);
    if (!el) return fb;
    const n = parseFloat(el.value);
    if (!Number.isFinite(n)) return fb;
    return Math.max(minV, Math.min(maxV, n));
  };

  state.project.name = document.getElementById("rotProjName")?.value?.trim() || "Makera Z1 Rotary Relief";
  st.diameter = num("rotDiameter", st.diameter, 4.1, 120);
  st.length = num("rotLength", st.length, 5.1, 300);
  st.chuck_margin_x = num("rotChuckMargin", st.chuck_margin_x, 0, 100);
  st.tailstock_margin_x = num("rotTailstockMargin", st.tailstock_margin_x, 0, 100);
  st.min_core_radius = num("rotMinCoreRadius", st.min_core_radius, 0.5, 50);
  st.material_preset = document.getElementById("rotMaterialPreset")?.value || st.material_preset;
  st.z_origin = document.getElementById("rotZOrigin")?.value || st.z_origin;
  st.grid_resolution = num("rotGridRes", st.grid_resolution, 0.02, 0.5);
  st.safe_z = num("rotSafeZ", st.safe_z, 0.6, 50);
  st.skim_clearance = num("rotSkimClearance", st.skim_clearance, 0.2, 20);

  src.relief_depth = num("rotReliefDepth", src.relief_depth, 0.06, 50);
  src.wrap_repeats = Math.round(num("rotWrapRepeats", src.wrap_repeats, 1, 16));
  src.angle_offset_deg = num("rotAngleOffset", src.angle_offset_deg, -360, 360);
  src.offset_x = num("rotOffsetX", src.offset_x, -200, 200);
  src.scale_x_pct = num("rotScaleX", src.scale_x_pct, 5.1, 400);
  src.smoothing_sigma = num("rotSmoothing", src.smoothing_sigma, 0, 10);
  src.mesh_axis = document.getElementById("rotMeshAxis")?.value || src.mesh_axis;
  src.invert = Boolean(document.getElementById("rotInvert")?.checked);

  post.tool_change_mode = document.getElementById("rotPostToolMode")?.value || post.tool_change_mode;
  post.feed_mode = document.getElementById("rotPostFeedMode")?.value || post.feed_mode;
  post.a_axis_direction = parseInt(document.getElementById("rotPostADir")?.value || "1", 10) === -1 ? -1 : 1;
  post.spindle_warmup_sec = num("rotPostWarmup", post.spindle_warmup_sec, 0, 15);
  post.continuous_a = Boolean(document.getElementById("rotPostContinuousA")?.checked);
  post.air_assist = Boolean(document.getElementById("rotPostAirAssist")?.checked);
  post.return_g28 = Boolean(document.getElementById("rotPostReturnG28")?.checked);
}

async function saveProjectToServer() {
  if (!state.project) return;
  try {
    const res = await fetch("/api/rotary/project", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.project),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      console.error("Failed to save rotary project:", err.detail || res.status);
    }
  } catch (err) {
    console.error("Failed to save rotary project:", err);
  }
}

function scheduleProjectSave() {
  if (state.saveProjectTimer) clearTimeout(state.saveProjectTimer);
  state.saveProjectTimer = setTimeout(() => {
    state.saveProjectTimer = null;
    saveProjectToServer();
  }, 220);
}

function schedulePreviewRefresh(delayMs = 260) {
  if (state.previewTimer) clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(() => {
    state.previewTimer = null;
    refreshRotaryPreview({ silent: true });
  }, delayMs);
}

async function refreshRotaryPreview({ silent = false } = {}) {
  if (state.previewInFlight) {
    state.previewQueued = true;
    return;
  }
  state.previewInFlight = true;
  if (!silent) setBusy(true, "Building 3D cylindrical relief...");
  try {
    await saveProjectToServer();
    const res = await fetch("/api/rotary/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.project),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Preview failed (${res.status})`);
    }
    const data = await res.json();
    if (data.grid) {
      state.targetGrid = data.grid;
      if (state.activeStage !== "raw") state.activeStage = "target";
      renderStagePills();
      rebuildCylinderMesh();
    }
    if (data.backend) renderBackendBadge(data.backend);
  } catch (err) {
    showToast(`Preview error: ${err.message}`, "error");
  } finally {
    state.previewInFlight = false;
    if (!silent) setBusy(false);
    if (state.previewQueued) {
      state.previewQueued = false;
      refreshRotaryPreview({ silent: true });
    }
  }
}

// ============================================================================
// OPERATIONS PIPELINE RENDERER
// ============================================================================
function applyToolPresetToOp(op, tool, matKey) {
  if (!op || !tool) return;
  const preset = getToolCutPreset(tool, matKey);
  op.rpm = preset.rpm;
  op.feed_xy = preset.feed_xy;
  op.feed_z = preset.feed_z;
  op.stepdown = preset.stepdown;
  op.stepover = preset.stepover;
}

function renderOperationsList() {
  const wrap = document.getElementById("rotaryOpsList");
  if (!wrap || !state.project) return;
  wrap.innerHTML = "";

  const ops = state.project.operations || [];
  const matKey = state.project.stock?.material_preset || "brass";

  ops.forEach((op, idx) => {
    const isCollapsed = state.collapsedOps.has(op.id);
    const assignedTool = state.tools.find((t) => t.id === op.tool_id) || state.tools[0];
    const opRes = state.opResults.find((r) => r.op_id === op.id);

    const card = document.createElement("div");
    card.className = `op-card ${!op.enabled ? "disabled-op" : ""} ${isCollapsed ? "collapsed" : ""}`.trim();

    const toolOptsHtml = state.tools
      .map((t) => `<option value="${escapeHtml(t.id)}" ${t.id === op.tool_id ? "selected" : ""}>T${t.tool_number} · ${escapeHtml(t.name)}</option>`)
      .join("");

    const stratOptsHtml = ROTARY_STRATEGIES.map(
      (s) => `<option value="${s.value}" ${s.value === op.strategy ? "selected" : ""}>${escapeHtml(s.label)}</option>`
    ).join("");

    let statsHtml = "";
    if (opRes && opRes.stats) {
      const st = opRes.stats;
      const cycle = st.estimated_time_sec ?? st.cycle_time_sec ?? 0;
      const movesN = st.move_count ?? st.total_moves ?? 0;
      const preN = st.pre_relief_moves ?? st.pre_relief_count ?? 0;
      statsHtml = `
        <div class="op-stats-bar">
          ${opRes.cached ? `<span class="stat-tag" title="Reused from upstream rotary cache">⚡ Cached</span>` : ""}
          <span class="stat-tag">⏱ ${formatDuration(cycle)}</span>
          <span class="stat-tag">Moves: ${movesN.toLocaleString()}</span>
          ${preN > 0 ? `<span class="stat-tag prerelief">Pre-Relief: ${preN.toLocaleString()}</span>` : ""}
        </div>
      `;
    }

    card.innerHTML = `
      <div class="op-top">
        <div class="op-header-left">
          <input type="checkbox" class="op-enable" ${op.enabled ? "checked" : ""} title="Enable or disable this rotary pass" />
          <button type="button" class="collapse-chevron op-collapse" title="${isCollapsed ? "Expand" : "Collapse"}">${isCollapsed ? "▸" : "▾"}</button>
          ${
            isCollapsed
              ? `<button type="button" class="op-collapsed-summary">
                   <span class="op-collapsed-name">${escapeHtml(op.name)}</span>
                   <span class="rotary-strategy-badge">${escapeHtml(getStrategyShort(op.strategy))}</span>
                   ${assignedTool ? `<span class="op-summary-badge">T${assignedTool.tool_number}</span>` : ""}
                 </button>`
              : `<input type="text" class="op-title-input" value="${escapeHtml(op.name)}" />`
          }
        </div>
        <div class="op-actions">
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-run-here" title="Generate up to this pass (reusing cached upstream passes)" ${!op.enabled ? "disabled" : ""}>⚡</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-up" title="Move Up" ${idx === 0 ? "disabled" : ""}>↑</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-down" title="Move Down" ${idx === ops.length - 1 ? "disabled" : ""}>↓</button>
          <button type="button" class="btn btn-ghost btn-xs icon-action-btn op-del" title="Delete Pass" ${ops.length <= 1 ? "disabled" : ""}>✕</button>
        </div>
      </div>

      <div class="op-body">
        <label class="field">
          <span>Rotary Strategy</span>
          <select class="op-strategy">${stratOptsHtml}</select>
        </label>
        <div class="row-between" style="align-items:flex-end; gap:6px;">
          <label class="field" style="flex:1;">
            <span>Tool (Shared Library)</span>
            <select class="op-tool">${toolOptsHtml}</select>
          </label>
          <button type="button" class="btn btn-ghost btn-xs op-preset-btn op-load-preset" style="margin-bottom:7px; height:28px;" title="Auto-fill RPM, feeds, stepdown &amp; stepover from selected tool's ${MATERIAL_LABELS[matKey] || matKey} preset">↻ Preset</button>
        </div>

        <div class="grid-3">
          <label class="field">
            <span>Stepover (mm)</span>
            <input type="number" class="op-stepover" step="0.02" min="0.01" max="20" value="${op.stepover}" />
          </label>
          <label class="field">
            <span>Stepdown (mm)</span>
            <input type="number" class="op-stepdown" step="0.05" min="0.01" max="20" value="${op.stepdown}" />
          </label>
          <label class="field">
            <span>Stock Leave (mm)</span>
            <input type="number" class="op-stock-leave" step="0.02" min="0" max="10" value="${op.stock_to_leave}" />
          </label>
        </div>

        <div class="grid-3">
          <label class="field">
            <span>RPM</span>
            <input type="number" class="op-rpm" step="500" min="1000" max="30000" value="${op.rpm}" />
          </label>
          <label class="field">
            <span>Feed XY (mm/m)</span>
            <input type="number" class="op-feedxy" step="25" min="5" value="${op.feed_xy}" />
          </label>
          <label class="field">
            <span>Feed Z (mm/m)</span>
            <input type="number" class="op-feedz" step="10" min="5" value="${op.feed_z}" />
          </label>
        </div>

        <div class="rest-box">
          <div class="grid-2" style="align-items:center;">
            <label class="check-row" style="margin-top:0;">
              <input type="checkbox" class="op-pre-relief" ${op.smart_pre_relief ? "checked" : ""} />
              <span>Smart Pre-Relief</span>
            </label>
            <label class="field" style="margin-bottom:0;">
              <span>Rest Threshold (mm)</span>
              <input type="number" class="op-rest-thresh" step="0.01" min="0.005" max="2" value="${op.rest_threshold}" />
            </label>
          </div>
        </div>

        ${statsHtml}
      </div>
    `;

    const opId = op.id;
    const getLiveOps = () => state.project?.operations || [];
    const getLiveOp = () => getLiveOps().find((o) => o.id === opId);

    card.querySelector(".op-enable").addEventListener("change", (e) => {
      const liveOp = getLiveOp();
      if (!liveOp) return;
      liveOp.enabled = e.target.checked;
      card.classList.toggle("disabled-op", !liveOp.enabled);
      scheduleProjectSave();
    });

    const toggleCollapse = () => {
      if (state.collapsedOps.has(opId)) state.collapsedOps.delete(opId);
      else state.collapsedOps.add(opId);
      renderOperationsList();
    };
    card.querySelector(".op-collapse").addEventListener("click", toggleCollapse);
    card.querySelector(".op-collapsed-summary")?.addEventListener("click", toggleCollapse);

    card.querySelector(".op-title-input")?.addEventListener("change", (e) => {
      const liveOp = getLiveOp();
      if (!liveOp) return;
      liveOp.name = e.target.value.trim() || liveOp.name;
      scheduleProjectSave();
    });

    card.querySelector(".op-strategy").addEventListener("change", (e) => {
      const liveOp = getLiveOp();
      if (!liveOp) return;
      liveOp.strategy = e.target.value;
      scheduleProjectSave();
    });

    card.querySelector(".op-tool").addEventListener("change", (e) => {
      const liveOp = getLiveOp();
      if (!liveOp) return;
      liveOp.tool_id = e.target.value;
      const t = state.tools.find((x) => x.id === liveOp.tool_id);
      if (t) {
        applyToolPresetToOp(liveOp, t, state.project.stock?.material_preset || "brass");
        renderOperationsList();
      }
      scheduleProjectSave();
    });

    card.querySelector(".op-load-preset").addEventListener("click", () => {
      const liveOp = getLiveOp();
      if (!liveOp) return;
      const t = state.tools.find((x) => x.id === liveOp.tool_id);
      if (t) {
        const curMat = state.project.stock?.material_preset || "brass";
        applyToolPresetToOp(liveOp, t, curMat);
        renderOperationsList();
        scheduleProjectSave();
        showToast(`Loaded ${MATERIAL_LABELS[curMat] || curMat} preset from T${t.tool_number}`);
      }
    });

    const bindNum = (sel, key, minV, maxV, isInt = false) => {
      card.querySelector(sel).addEventListener("change", (e) => {
        const liveOp = getLiveOp();
        if (!liveOp) return;
        const v = isInt ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
        if (Number.isFinite(v)) {
          liveOp[key] = Math.max(minV, Math.min(maxV, v));
          scheduleProjectSave();
        }
      });
    };
    bindNum(".op-stepover", "stepover", 0.006, 20);
    bindNum(".op-stepdown", "stepdown", 0.006, 20);
    bindNum(".op-stock-leave", "stock_to_leave", 0, 10);
    bindNum(".op-rpm", "rpm", 1000, 30000, true);
    bindNum(".op-feedxy", "feed_xy", 5, 10000);
    bindNum(".op-feedz", "feed_z", 5, 5000);
    bindNum(".op-rest-thresh", "rest_threshold", 0.002, 2);

    card.querySelector(".op-pre-relief").addEventListener("change", (e) => {
      const liveOp = getLiveOp();
      if (!liveOp) return;
      liveOp.smart_pre_relief = e.target.checked;
      scheduleProjectSave();
    });

    card.querySelector(".op-run-here")?.addEventListener("click", () => {
      generateRotaryToolpaths({ upToOpId: opId });
    });

    card.querySelector(".op-up").addEventListener("click", () => {
      const liveOps = getLiveOps();
      const curIdx = liveOps.findIndex((o) => o.id === opId);
      if (curIdx > 0) {
        [liveOps[curIdx - 1], liveOps[curIdx]] = [liveOps[curIdx], liveOps[curIdx - 1]];
        renderOperationsList();
        scheduleProjectSave();
      }
    });

    card.querySelector(".op-down").addEventListener("click", () => {
      const liveOps = getLiveOps();
      const curIdx = liveOps.findIndex((o) => o.id === opId);
      if (curIdx >= 0 && curIdx < liveOps.length - 1) {
        [liveOps[curIdx + 1], liveOps[curIdx]] = [liveOps[curIdx], liveOps[curIdx + 1]];
        renderOperationsList();
        scheduleProjectSave();
      }
    });

    card.querySelector(".op-del").addEventListener("click", () => {
      const liveOps = getLiveOps();
      const curIdx = liveOps.findIndex((o) => o.id === opId);
      if (liveOps.length <= 1 || curIdx < 0) return;
      state.collapsedOps.delete(opId);
      liveOps.splice(curIdx, 1);
      renderOperationsList();
      scheduleProjectSave();
    });

    wrap.appendChild(card);
  });
}

function addNewRotaryOperation() {
  if (!state.project) return;
  const fallbackTool = state.tools[0];
  const matKey = state.project.stock?.material_preset || "brass";
  const preset = getToolCutPreset(fallbackTool, matKey);
  const newOp = {
    id: generateUniqueId("rotary_op", state.project.operations),
    name: `Rotary Pass ${state.project.operations.length + 1}`,
    enabled: true,
    strategy: "rotary_spiral",
    tool_id: fallbackTool ? fallbackTool.id : "t1_flat_3175",
    stepover: preset.stepover,
    stepdown: preset.stepdown,
    stock_to_leave: 0.0,
    rpm: preset.rpm,
    feed_xy: preset.feed_xy,
    feed_z: preset.feed_z,
    cut_direction: "normal",
    smart_pre_relief: true,
    rest_threshold: 0.04,
  };
  state.project.operations.push(newOp);
  renderOperationsList();
  scheduleProjectSave();
  showToast(`Added "${newOp.name}"`);
}

// ============================================================================
// SHARED GLOBAL TOOL LIBRARY (/api/tools)
// ============================================================================
async function saveToolsLibrary() {
  if (!state.tools.length) return;
  try {
    const res = await fetch("/api/tools", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tools: state.tools }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showToast(`Tool save failed: ${err.detail || res.status}`, "error");
    }
  } catch (err) {
    showToast(`Tool save failed: ${err.message}`, "error");
  }
}

function createNewToolForCategory(categoryKey = "end_mill") {
  const maxSlot = state.tools.reduce((m, t) => Math.max(m, parseNum(t.tool_number, 0)), 0);
  const nextNum = Math.min(99, maxSlot + 1);

  const presetsByCat = {
    end_mill: { name: `Flat Endmill T${nextNum}`, tool_type: "flat", diameter: 3.175, tip_diameter: 0, included_angle_deg: 0, flute_length: 8, flutes: 1, rpm: 12000, feed_xy: 350, feed_z: 120, stepdown: 0.15, stepover: 1.0 },
    ball_nose: { name: `Ball-Nose Mill T${nextNum}`, tool_type: "ball", diameter: 1.5, tip_diameter: 1.5, included_angle_deg: 0, flute_length: 6, flutes: 2, rpm: 12000, feed_xy: 450, feed_z: 180, stepdown: 0.15, stepover: 0.18 },
    chamfer: { name: `Chamfer Bit 90° T${nextNum}`, tool_type: "v_engrave", diameter: 3.175, tip_diameter: 0.1, included_angle_deg: 90, flute_length: 8, flutes: 1, rpm: 12000, feed_xy: 500, feed_z: 200, stepdown: 0.10, stepover: 0.08 },
    engraving: { name: `Engraving V-Bit T${nextNum}`, tool_type: "v_engrave", diameter: 3.175, tip_diameter: 0.2, included_angle_deg: 30, flute_length: 8, flutes: 1, rpm: 12000, feed_xy: 300, feed_z: 100, stepdown: 0.08, stepover: 0.06 },
  };
  const cfg = presetsByCat[categoryKey] || presetsByCat.end_mill;
  const newTool = {
    id: generateUniqueId("tool", state.tools),
    name: cfg.name,
    tool_number: nextNum,
    tool_type: cfg.tool_type,
    category: categoryKey,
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
  state.tools.push(newTool);
  state.collapsedToolGroups.delete(categoryKey);
  state.collapsedTools.delete(newTool.id);
  renderToolLibrary();
  renderOperationsList();
  saveToolsLibrary();
  showToast(`Added "${newTool.name}" to shared library`);
}

function buildToolItemElement(t) {
  const matKey = state.project?.stock?.material_preset || "brass";
  const isCollapsed = state.collapsedTools.has(t.id);
  const activePresetKey = state.toolPresetTab.get(t.id) || matKey;
  const activePreset = getToolCutPreset(t, activePresetKey);
  const geomTag = formatToolGeometryTag(t);
  const toolCat = getToolCategory(t);
  const selectedTypeVal = t.tool_type === "v_engrave" && toolCat === "chamfer" ? "chamfer" : t.tool_type;

  const div = document.createElement("div");
  div.className = `tool-item ${isCollapsed ? "collapsed" : ""}`.trim();

  const presetPillsHtml = PRESET_MAT_OPTIONS.map((m) => {
    const isAct = m.key === activePresetKey;
    const isMat = m.key === matKey;
    return `<button type="button" class="mat-pill ${isAct ? "active" : ""} ${isMat ? "current-blank-mat" : ""}" data-mat="${m.key}">${m.label}</button>`;
  }).join("");

  div.innerHTML = `
    <div class="tool-header">
      <button type="button" class="tool-header-toggle">
        <span class="collapse-chevron-glyph">${isCollapsed ? "▸" : "▾"}</span>
        <span class="tool-slot-pill">T${t.tool_number}</span>
        <span class="tool-header-name">${escapeHtml(t.name)}</span>
        <span class="tool-geom-tag">${escapeHtml(geomTag)}</span>
      </button>
      <div class="tool-actions">
        <button type="button" class="btn btn-ghost btn-xs icon-action-btn tl-del" title="Delete tool" ${state.tools.length <= 1 ? "disabled" : ""}>✕</button>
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
            <span>Slot T#</span>
            <input type="number" class="tl-num" min="1" max="99" value="${t.tool_number}" />
          </label>
          <label class="field">
            <span>Type</span>
            <select class="tl-type">
              <option value="flat" ${selectedTypeVal === "flat" ? "selected" : ""}>Flat Endmill</option>
              <option value="ball" ${selectedTypeVal === "ball" ? "selected" : ""}>Ball Nose</option>
              <option value="tapered_ball" ${selectedTypeVal === "tapered_ball" ? "selected" : ""}>Tapered Ball</option>
              <option value="v_engrave" ${selectedTypeVal === "v_engrave" ? "selected" : ""}>V-Bit / Engrave</option>
              <option value="chamfer" ${selectedTypeVal === "chamfer" ? "selected" : ""}>Chamfer Bit</option>
            </select>
          </label>
          <label class="field">
            <span>Outer Ø (mm)</span>
            <input type="number" class="tl-diam" step="0.05" min="0.05" value="${t.diameter}" />
          </label>
        </div>
        ${
          t.tool_type === "v_engrave" || t.tool_type === "tapered_ball"
            ? `<div class="grid-2">
                 <label class="field" style="margin-bottom:0;">
                   <span>Tip Ø (mm)</span>
                   <input type="number" class="tl-tip" step="0.02" min="0" value="${parseNum(t.tip_diameter, 0.1)}" />
                 </label>
                 <label class="field" style="margin-bottom:0;">
                   <span>Angle (°)</span>
                   <input type="number" class="tl-ang" step="1" min="1" max="160" value="${parseNum(t.included_angle_deg, 30)}" />
                 </label>
               </div>`
            : ""
        }
      </div>

      <div class="tool-subblock tool-presets-block">
        <div class="row-between">
          <span class="tool-subblock-title" style="margin:0;">Material Feeds &amp; Speeds</span>
          <button type="button" class="btn btn-ghost btn-xs op-preset-btn tl-apply-ops" title="Apply these feeds to rotary ops using T${t.tool_number}">↻ Apply to Ops</button>
        </div>
        <div class="mat-preset-bar">${presetPillsHtml}</div>
        <div class="grid-3">
          <label class="field"><span>RPM</span><input type="number" class="tl-rpm" step="500" min="1000" max="30000" value="${activePreset.rpm}" /></label>
          <label class="field"><span>Feed XY</span><input type="number" class="tl-feedxy" step="25" min="5" value="${activePreset.feed_xy}" /></label>
          <label class="field"><span>Feed Z</span><input type="number" class="tl-feedz" step="10" min="2" value="${activePreset.feed_z}" /></label>
        </div>
        <div class="grid-2">
          <label class="field" style="margin-bottom:0;"><span>Stepdown</span><input type="number" class="tl-stepdown" step="0.02" min="0.005" value="${activePreset.stepdown}" /></label>
          <label class="field" style="margin-bottom:0;"><span>Stepover</span><input type="number" class="tl-stepover" step="0.02" min="0.002" value="${activePreset.stepover}" /></label>
        </div>
      </div>
    </div>
  `;

  div.querySelector(".tool-header-toggle").addEventListener("click", () => {
    if (state.collapsedTools.has(t.id)) state.collapsedTools.delete(t.id);
    else state.collapsedTools.add(t.id);
    renderToolLibrary();
  });

  div.querySelector(".tl-del").addEventListener("click", () => {
    if (state.tools.length <= 1) return;
    const idx = state.tools.findIndex((x) => x.id === t.id);
    if (idx < 0) return;
    state.tools.splice(idx, 1);
    state.collapsedTools.delete(t.id);
    const fallback = state.tools[0];
    if (state.project?.operations && fallback) {
      state.project.operations.forEach((o) => {
        if (o.tool_id === t.id) o.tool_id = fallback.id;
      });
    }
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
    scheduleProjectSave();
  });

  div.querySelector(".tl-name").addEventListener("change", (e) => {
    t.name = e.target.value.trim() || t.name;
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
  });

  div.querySelector(".tl-num").addEventListener("change", (e) => {
    const v = parseInt(e.target.value, 10);
    if (Number.isFinite(v) && v >= 1 && v <= 99) {
      t.tool_number = v;
      renderToolLibrary();
      renderOperationsList();
      saveToolsLibrary();
    }
  });

  div.querySelector(".tl-type").addEventListener("change", (e) => {
    const val = e.target.value;
    if (val === "chamfer") {
      t.tool_type = "v_engrave";
      t.category = "chamfer";
      if (!t.included_angle_deg || t.included_angle_deg < 60) t.included_angle_deg = 90;
    } else {
      t.tool_type = val;
      t.category = val === "flat" ? "end_mill" : val === "v_engrave" ? "engraving" : "ball_nose";
    }
    renderToolLibrary();
    renderOperationsList();
    saveToolsLibrary();
  });

  div.querySelector(".tl-diam").addEventListener("change", (e) => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v > 0.02) {
      t.diameter = v;
      renderToolLibrary();
      saveToolsLibrary();
    }
  });

  div.querySelector(".tl-tip")?.addEventListener("change", (e) => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v >= 0) {
      t.tip_diameter = v;
      saveToolsLibrary();
    }
  });

  div.querySelector(".tl-ang")?.addEventListener("change", (e) => {
    const v = parseFloat(e.target.value);
    if (Number.isFinite(v) && v >= 1 && v <= 160) {
      t.included_angle_deg = v;
      saveToolsLibrary();
    }
  });

  div.querySelectorAll(".mat-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.toolPresetTab.set(t.id, pill.dataset.mat);
      renderToolLibrary();
    });
  });

  const updatePresetField = (field, val) => {
    if (!Number.isFinite(val)) return;
    const key = state.toolPresetTab.get(t.id) || matKey;
    if (key === "default") {
      t[`default_${field}`] = val;
    } else {
      if (!t.material_presets) t.material_presets = {};
      if (!t.material_presets[key]) t.material_presets[key] = { ...getToolCutPreset(t, "default") };
      t.material_presets[key][field] = val;
    }
    saveToolsLibrary();
  };

  div.querySelector(".tl-rpm").addEventListener("change", (e) => updatePresetField("rpm", parseInt(e.target.value, 10)));
  div.querySelector(".tl-feedxy").addEventListener("change", (e) => updatePresetField("feed_xy", parseFloat(e.target.value)));
  div.querySelector(".tl-feedz").addEventListener("change", (e) => updatePresetField("feed_z", parseFloat(e.target.value)));
  div.querySelector(".tl-stepdown").addEventListener("change", (e) => updatePresetField("stepdown", parseFloat(e.target.value)));
  div.querySelector(".tl-stepover").addEventListener("change", (e) => updatePresetField("stepover", parseFloat(e.target.value)));

  div.querySelector(".tl-apply-ops").addEventListener("click", () => {
    const key = state.toolPresetTab.get(t.id) || matKey;
    let count = 0;
    (state.project?.operations || []).forEach((op) => {
      if (op.tool_id === t.id) {
        applyToolPresetToOp(op, t, key);
        count++;
      }
    });
    if (count > 0) {
      renderOperationsList();
      scheduleProjectSave();
      showToast(`Updated ${count} rotary pass(es) with T${t.tool_number} ${MATERIAL_LABELS[key] || key} preset`);
    } else {
      showToast(`No rotary operations currently use T${t.tool_number}`, "warn");
    }
  });

  return div;
}

function renderToolLibrary() {
  const wrap = document.getElementById("toolLibraryList");
  if (!wrap) return;
  wrap.innerHTML = "";

  const grouped = new Map(TOOL_CATEGORIES.map((c) => [c.key, []]));
  state.tools.forEach((t) => {
    const cat = getToolCategory(t);
    (grouped.get(cat) || grouped.get("end_mill")).push(t);
  });

  for (const cat of TOOL_CATEGORIES) {
    const items = grouped.get(cat.key) || [];
    const groupCollapsed = state.collapsedToolGroups.has(cat.key);

    const sec = document.createElement("div");
    sec.className = `tool-group ${groupCollapsed ? "collapsed" : ""}`.trim();
    sec.innerHTML = `
      <div class="tool-group-header">
        <button type="button" class="tool-group-toggle">
          <span class="collapse-chevron-glyph">${groupCollapsed ? "▸" : "▾"}</span>
          <span class="tool-group-title">${escapeHtml(cat.label)}</span>
          <span class="tool-group-count">${items.length}</span>
        </button>
        <button type="button" class="btn btn-ghost btn-xs tool-group-add">${escapeHtml(cat.addLabel)}</button>
      </div>
      <div class="tool-group-body"></div>
    `;

    sec.querySelector(".tool-group-toggle").addEventListener("click", () => {
      if (state.collapsedToolGroups.has(cat.key)) state.collapsedToolGroups.delete(cat.key);
      else state.collapsedToolGroups.add(cat.key);
      renderToolLibrary();
    });
    sec.querySelector(".tool-group-add").addEventListener("click", () => createNewToolForCategory(cat.key));

    const body = sec.querySelector(".tool-group-body");
    if (items.length === 0) {
      body.innerHTML = `<div class="muted-note" style="margin:4px 0;">No tools in this group.</div>`;
    } else {
      items.forEach((t) => body.appendChild(buildToolItemElement(t)));
    }
    wrap.appendChild(sec);
  }
}

// ============================================================================
// STREAMING NDJSON TOOLPATH GENERATION
// ============================================================================
function showProgressBar(visible, pct = 0, label = "Preparing rotary toolpaths...", cycleText = "Computed cycle time: —") {
  const bar = document.getElementById("genProgressBar");
  if (!bar) return;
  bar.style.display = visible ? "block" : "none";
  if (visible) {
    document.getElementById("genProgressPct").textContent = `${Math.round(pct)}%`;
    document.getElementById("genProgressFill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
    document.getElementById("genProgressLabel").textContent = label;
    document.getElementById("genProgressCycleTime").textContent = cycleText;
  }
}

async function generateRotaryToolpaths({
  forceRegenerate = false,
  upToOpId = null,
  forceTargetOp = false,
} = {}) {
  if (state.isGenerating) return;
  stopTimelinePlayback();
  readFormIntoProject();
  await saveProjectToServer();

  state.isGenerating = true;
  state.opResults = [];
  state.totalCycleTimeSec = 0;
  state.timelineFrac = 1.0;
  renderStagePills();
  rebuildToolpaths3D();

  const btnGen = document.getElementById("btnGenerate");
  const btnCancel = document.getElementById("btnCancelGenerate");
  if (btnGen) btnGen.disabled = true;
  if (btnCancel) btnCancel.disabled = false;

  showProgressBar(
    true,
    2,
    forceRegenerate
      ? "Force-recomputing all 4th-axis rotary passes..."
      : "Starting 4th-axis rotary CAM engine (reusing cached passes)..."
  );
  state.genAbortController = new AbortController();

  try {
    const res = await fetch("/api/rotary/generate-toolpaths-stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        project: state.project,
        force_regenerate: Boolean(forceRegenerate),
        up_to_op_id: upToOpId,
        force_target_op: Boolean(forceTargetOp),
      }),
      signal: state.genAbortController.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Generation failed (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) continue;
        let ev;
        try {
          ev = JSON.parse(line);
        } catch {
          continue;
        }

        if (ev.event === "progress") {
          const elapsedStr = Number.isFinite(ev.elapsed_sec) ? `Elapsed ${ev.elapsed_sec.toFixed(1)}s · ` : "";
          const cycleStr = ev.computed_cycle_time_sec > 0 ? formatDuration(ev.computed_cycle_time_sec) : "—";
          showProgressBar(
            true,
            ev.pct ?? 0,
            ev.message || "Computing rotary toolpaths...",
            `${elapsedStr}Computed cycle time: ${cycleStr}`
          );
        } else if (ev.event === "op_result") {
          const existingIdx = state.opResults.findIndex((o) => o && o.op_id === ev.op_id);
          if (existingIdx >= 0) {
            state.opResults[existingIdx] = ev;
          } else {
            state.opResults.push(ev);
          }
          state.totalCycleTimeSec = state.opResults.reduce(
            (acc, o) => acc + (Number(o?.stats?.estimated_time_sec ?? o?.stats?.cycle_time_sec) || 0),
            0
          );
          state.activeStage = ev.op_id;
          renderStagePills();
          renderOperationsList();
          rebuildCylinderMesh();
          rebuildToolpaths3D();
          updateHudAndSummaries();
        } else if (ev.event === "done") {
          if (Number.isFinite(ev.total_cycle_time_sec)) {
            state.totalCycleTimeSec = ev.total_cycle_time_sec;
          }
          if (ev.backend) renderBackendBadge(ev.backend);
          const reusedN = Array.isArray(ev.reused_op_ids) ? ev.reused_op_ids.length : 0;
          const computedN = Array.isArray(ev.computed_op_ids) ? ev.computed_op_ids.length : state.opResults.length;
          const cacheNote = reusedN > 0 ? ` (${reusedN} cached, ${computedN} computed)` : "";
          showProgressBar(true, 100, "Rotary toolpaths complete!", `Total cycle time: ${formatDuration(state.totalCycleTimeSec)}${cacheNote}`);
          showToast(`Ready: ${state.opResults.length} rotary pass(es)${cacheNote} · ${formatDuration(state.totalCycleTimeSec)}`);
        } else if (ev.event === "cancelled") {
          showToast(ev.message || "Rotary toolpath generation cancelled", "warn");
        } else if (ev.event === "error") {
          throw new Error(ev.detail || "Rotary CAM generation error");
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      showToast(`Generation error: ${err.message}`, "error");
    }
  } finally {
    state.isGenerating = false;
    state.genAbortController = null;
    if (btnGen) btnGen.disabled = false;
    setTimeout(() => {
      if (!state.isGenerating) showProgressBar(false);
    }, 650);
    updateTimelineBarVisibility();
    updateHudAndSummaries();
  }
}

async function cancelRotaryGeneration() {
  const btnCancel = document.getElementById("btnCancelGenerate");
  if (btnCancel) btnCancel.disabled = true;
  try {
    await fetch("/api/rotary/generate-toolpaths/cancel", { method: "POST" });
  } catch {
    // ignore
  }
  if (state.genAbortController) {
    state.genAbortController.abort();
  }
}

// ============================================================================
// G-CODE EXPORT MODAL & DOWNLOAD
// ============================================================================
function renderGcodeModalTab(idx) {
  state.activeExportFileIdx = idx;
  const files = state.exportedFiles || [];
  const tabsEl = document.getElementById("gcodeFileTabs");
  const boxEl = document.getElementById("gcodePreviewBox");
  const countEl = document.getElementById("gcodeLineCount");

  if (tabsEl) {
    tabsEl.innerHTML = "";
    files.forEach((f, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pill ${i === idx ? "active" : ""}`;
      btn.textContent = f.filename;
      btn.addEventListener("click", () => renderGcodeModalTab(i));
      tabsEl.appendChild(btn);
    });
  }
  const activeFile = files[idx];
  if (boxEl) {
    boxEl.textContent = activeFile ? activeFile.content : "(No G-code generated)";
  }
  if (countEl) {
    countEl.textContent = activeFile
      ? `${activeFile.filename} · ${(activeFile.line_count || 0).toLocaleString()} lines`
      : "";
  }
}

function getModalExportZOffset() {
  const el = document.getElementById("modalExportZOffset");
  const v = el ? parseFloat(el.value) : 0;
  return Number.isFinite(v) ? Math.max(-10, Math.min(10, v)) : 0;
}

async function openGcodeExportModal({ selectedOpIds = null, zOffset = null } = {}) {
  readFormIntoProject();
  await saveProjectToServer();
  state.exportSelectedOpIds = Array.isArray(selectedOpIds) ? selectedOpIds : null;
  const zOffEl = document.getElementById("modalExportZOffset");
  if (zOffEl && zOffset !== null && Number.isFinite(zOffset)) {
    zOffEl.value = String(zOffset);
  }
  const activeZOff = getModalExportZOffset();
  setBusy(true, "Exporting Makera Z1 4th-axis G-code...");
  try {
    const payload = {
      project: state.project,
      z_offset: activeZOff,
    };
    if (state.exportSelectedOpIds) {
      payload.selected_op_ids = state.exportSelectedOpIds;
    }
    const res = await fetch("/api/rotary/export-gcode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Export failed (${res.status})`);
    }
    const data = await res.json();
    state.exportedFiles = data.files || [];
    const sumEl = document.getElementById("gcodeSummaryNote");
    if (sumEl) sumEl.textContent = data.summary || `${state.exportedFiles.length} file(s) ready`;
    renderGcodeModalTab(0);
    document.getElementById("gcodeModal").style.display = "flex";
  } catch (err) {
    showToast(`Export error: ${err.message}`, "error");
  } finally {
    setBusy(false);
  }
}

async function downloadGcodeFiles() {
  try {
    const payload = {
      project: state.project,
      z_offset: getModalExportZOffset(),
    };
    if (state.exportSelectedOpIds) {
      payload.selected_op_ids = state.exportSelectedOpIds;
    }
    const res = await fetch("/api/rotary/download-gcode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Download failed (${res.status})`);
    }
    const blob = await res.blob();
    const disp = res.headers.get("Content-Disposition") || "";
    const match = disp.match(/filename="?([^"]+)"?/i);
    const filename = match ? match[1] : state.exportedFiles[0]?.filename || "rotary_toolpath.nc";
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    // Reset export Z offset back to 0 after download (matching CoinCAM)
    const zOffEl = document.getElementById("modalExportZOffset");
    if (zOffEl) zOffEl.value = "0";
    const subZOffEl = document.getElementById("subsetExportZOffset");
    if (subZOffEl) subZOffEl.value = "0";
    showToast(`Downloaded ${filename}`);
  } catch (err) {
    showToast(`Download error: ${err.message}`, "error");
  }
}

// ============================================================================
// EXPORT SELECTED PATHS (SUBSET) MODAL & PROJECT SAVE/LOAD
// ============================================================================
function updateSubsetModalSummary() {
  const checks = Array.from(document.querySelectorAll("#exportSubsetList input[type='checkbox']"));
  const checked = checks.filter((c) => c.checked);
  const sumEl = document.getElementById("exportSubsetSummary");
  if (sumEl) sumEl.textContent = `${checked.length} of ${checks.length} paths selected`;
  const confirmBtn = document.getElementById("btnConfirmSubsetExport");
  if (confirmBtn) confirmBtn.disabled = checked.length === 0;
}

function openExportSubsetModal() {
  if (!state.opResults || state.opResults.length === 0) {
    showToast("Generate rotary toolpaths first before selecting a subset to export.", "warn");
    return;
  }
  const listEl = document.getElementById("exportSubsetList");
  const infoEl = document.getElementById("exportSubsetInfoNote");
  if (!listEl) return;
  listEl.innerHTML = "";
  if (infoEl) infoEl.textContent = `${state.opResults.length} computed rotary pass(es) in cache`;

  state.opResults.forEach((res, idx) => {
    const cycle = res.stats?.estimated_time_sec ?? res.stats?.cycle_time_sec ?? 0;
    const movesN = res.stats?.move_count ?? 0;
    const row = document.createElement("label");
    row.className = "subset-op-row";
    row.innerHTML = `
      <input type="checkbox" value="${escapeHtml(res.op_id)}" checked />
      <div style="flex:1; min-width:0;">
        <div><strong>${idx + 1}. ${escapeHtml(res.op_name || res.op_id)}</strong></div>
        <div class="muted-note" style="margin:0;">${escapeHtml(res.tool_name || "")} · ⏱ ${formatDuration(cycle)} · ${movesN.toLocaleString()} moves</div>
      </div>
    `;
    row.querySelector("input").addEventListener("change", updateSubsetModalSummary);
    listEl.appendChild(row);
  });

  const subZOffEl = document.getElementById("subsetExportZOffset");
  if (subZOffEl) subZOffEl.value = "0";
  updateSubsetModalSummary();
  document.getElementById("exportSubsetModal").style.display = "flex";
}

async function saveRotaryProjectBundle(fmt = "json") {
  readFormIntoProject();
  await saveProjectToServer();
  try {
    const res = await fetch(`/api/rotary/project/export?fmt=${encodeURIComponent(fmt)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.project),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Save failed (${res.status})`);
    }
    const blob = await res.blob();
    const disp = res.headers.get("Content-Disposition") || "";
    const match = disp.match(/filename="?([^"]+)"?/i);
    const filename = match ? match[1] : `rotary_project.${fmt}`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`Saved ${filename}`);
  } catch (err) {
    showToast(`Save error: ${err.message}`, "error");
  }
}

async function loadRotaryProjectFile(file) {
  if (!file) return;
  setBusy(true, `Loading rotary project ${file.name}...`);
  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/rotary/project/import", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Load failed (${res.status})`);
    }
    const data = await res.json();
    if (data.project) {
      state.project = data.project;
      state.opResults = [];
      state.totalCycleTimeSec = 0;
      populateFormFromProject();
      renderOperationsList();
    }
    if (data.grid) {
      state.targetGrid = data.grid;
      state.activeStage = "target";
      renderStagePills();
      rebuildCylinderMesh();
      rebuildToolpaths3D();
      updateTimelineBarVisibility();
      updateHudAndSummaries();
    }
    showToast(`Loaded rotary project: ${state.project?.name || file.name}`);
  } catch (err) {
    showToast(`Load error: ${err.message}`, "error");
  } finally {
    setBusy(false);
  }
}

// ============================================================================
// BACKEND BADGE & UPLOAD / PRESET HANDLERS
// ============================================================================
function renderBackendBadge(info) {
  const badge = document.getElementById("runtimeModeBadge");
  if (!badge || !info) return;
  const hasGpu = Boolean(info.gpu_available || info.gpu);
  const label = info.label || info.active_backend || info.backend || (hasGpu ? "RUST + GPU" : info.rust ? "RUST" : "PYTHON");
  badge.textContent = String(label).toUpperCase();
  badge.style.display = "inline-flex";
  if (info.detail || info.gpu_name) {
    badge.title = info.detail || `Active backend: ${label} (${info.gpu_name || ""})`;
  }
}

async function selectProceduralPreset(preset) {
  setBusy(true, `Loading ${PRESET_LABELS[preset] || preset}...`);
  try {
    const res = await fetch("/api/rotary/reset-procedural", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Preset failed (${res.status})`);
    }
    const data = await res.json();
    if (data.project) {
      state.project = data.project;
      populateFormFromProject();
    }
    if (data.grid) {
      state.targetGrid = data.grid;
      state.activeStage = "target";
      renderStagePills();
      rebuildCylinderMesh();
    }
    showToast(`Loaded procedural preset: ${PRESET_LABELS[preset] || preset}`);
  } catch (err) {
    showToast(`Preset error: ${err.message}`, "error");
  } finally {
    setBusy(false);
  }
}

async function uploadRotarySourceFile(file) {
  if (!file) return;
  setBusy(true, `Uploading & unwrapping ${file.name}...`);
  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/rotary/upload-source", {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Upload failed (${res.status})`);
    }
    const data = await res.json();
    if (data.project) {
      state.project = data.project;
      populateFormFromProject();
    }
    if (data.grid) {
      state.targetGrid = data.grid;
      state.activeStage = "target";
      renderStagePills();
      rebuildCylinderMesh();
    }
    showToast(`Loaded ${data.filename || file.name}`);
  } catch (err) {
    showToast(`Upload error: ${err.message}`, "error");
  } finally {
    setBusy(false);
  }
}

// ============================================================================
// EVENT WIRING & INITIALIZATION
// ============================================================================
function wireEventListeners() {
  // Sidebar tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    });
  });

  // Topbar dropdown menus helper
  const closeAllDropdowns = () => {
    ["saveProjectDropdown", "generateDropdown", "exportDropdown"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.style.display = "none";
    });
  };
  const bindDropdown = (btnId, menuId) => {
    document.getElementById(btnId)?.addEventListener("click", (e) => {
      e.stopPropagation();
      const menu = document.getElementById(menuId);
      if (!menu) return;
      const isOpen = menu.style.display !== "none";
      closeAllDropdowns();
      menu.style.display = isOpen ? "none" : "flex";
    });
  };
  bindDropdown("btnSaveProjectMenu", "saveProjectDropdown");
  bindDropdown("btnGenerateMenu", "generateDropdown");
  bindDropdown("btnExportMenu", "exportDropdown");
  document.addEventListener("click", closeAllDropdowns);

  // Project Load & Save
  const projInput = document.getElementById("projectFileInput");
  document.getElementById("btnLoadProject")?.addEventListener("click", () => projInput?.click());
  projInput?.addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) loadRotaryProjectFile(f);
    e.target.value = "";
  });
  document.getElementById("btnSaveProjectJson")?.addEventListener("click", () => {
    closeAllDropdowns();
    saveRotaryProjectBundle("json");
  });
  document.getElementById("btnSaveProjectZip")?.addEventListener("click", () => {
    closeAllDropdowns();
    saveRotaryProjectBundle("zip");
  });

  // Topbar actions
  document.getElementById("btnRefreshModel")?.addEventListener("click", () => {
    readFormIntoProject();
    refreshRotaryPreview({ silent: false });
  });
  document.getElementById("btnGenerate")?.addEventListener("click", () => generateRotaryToolpaths({ forceRegenerate: false }));
  document.getElementById("btnGenerateSmart")?.addEventListener("click", () => {
    closeAllDropdowns();
    generateRotaryToolpaths({ forceRegenerate: false });
  });
  document.getElementById("btnForceRegenerateAll")?.addEventListener("click", () => {
    closeAllDropdowns();
    generateRotaryToolpaths({ forceRegenerate: true });
  });
  document.getElementById("btnCancelGenerate")?.addEventListener("click", cancelRotaryGeneration);
  document.getElementById("btnExportGcode")?.addEventListener("click", () => openGcodeExportModal({ selectedOpIds: null }));
  document.getElementById("btnExportAllComputed")?.addEventListener("click", () => {
    closeAllDropdowns();
    openGcodeExportModal({ selectedOpIds: null });
  });
  document.getElementById("btnExportSubsetDialog")?.addEventListener("click", () => {
    closeAllDropdowns();
    openExportSubsetModal();
  });

  // Stock & source inputs -> live preview refresh
  const previewInputIds = [
    "rotDiameter", "rotLength", "rotChuckMargin", "rotTailstockMargin",
    "rotMinCoreRadius", "rotGridRes", "rotReliefDepth", "rotWrapRepeats",
    "rotAngleOffset", "rotOffsetX", "rotScaleX", "rotSmoothing", "rotMeshAxis", "rotInvert",
  ];
  previewInputIds.forEach((id) => {
    document.getElementById(id)?.addEventListener("change", () => {
      readFormIntoProject();
      updateHudAndSummaries();
      schedulePreviewRefresh(220);
    });
  });

  document.getElementById("rotMaterialPreset")?.addEventListener("change", () => {
    readFormIntoProject();
    rebuildCylinderMesh();
    renderToolLibrary();
    renderOperationsList();
    scheduleProjectSave();
  });

  const saveOnlyIds = [
    "rotProjName", "rotZOrigin", "rotSafeZ", "rotSkimClearance",
    "rotPostToolMode", "rotPostFeedMode", "rotPostADir", "rotPostWarmup",
    "rotPostContinuousA", "rotPostAirAssist", "rotPostReturnG28",
  ];
  saveOnlyIds.forEach((id) => {
    document.getElementById(id)?.addEventListener("change", () => {
      readFormIntoProject();
      updateHudAndSummaries();
      scheduleProjectSave();
    });
  });

  // Procedural presets
  document.querySelectorAll("#rotPresetGrid .preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectProceduralPreset(btn.dataset.preset));
  });

  // File upload
  const fileInput = document.getElementById("rotSourceFileInput");
  document.getElementById("btnUploadRotarySource")?.addEventListener("click", () => fileInput?.click());
  fileInput?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) uploadRotarySourceFile(file);
    e.target.value = "";
  });

  // Operations toolbar
  document.getElementById("btnAddRotaryOp")?.addEventListener("click", addNewRotaryOperation);
  document.getElementById("btnExpandAllOps")?.addEventListener("click", () => {
    state.collapsedOps.clear();
    renderOperationsList();
  });
  document.getElementById("btnCollapseAllOps")?.addEventListener("click", () => {
    (state.project?.operations || []).forEach((o) => state.collapsedOps.add(o.id));
    renderOperationsList();
  });

  // Shared Tool Library toolbar
  document.getElementById("btnAddTool")?.addEventListener("click", () => createNewToolForCategory("end_mill"));
  document.getElementById("btnExpandAllTools")?.addEventListener("click", () => {
    state.collapsedTools.clear();
    state.collapsedToolGroups.clear();
    renderToolLibrary();
  });
  document.getElementById("btnCollapseAllTools")?.addEventListener("click", () => {
    state.tools.forEach((t) => state.collapsedTools.add(t.id));
    renderToolLibrary();
  });
  document.getElementById("btnResetMakeraTools")?.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/tools/reset-defaults?mode=merge", { method: "POST" });
      if (!res.ok) throw new Error(`Reset failed (${res.status})`);
      const data = await res.json();
      if (Array.isArray(data.tools)) {
        state.tools = data.tools;
        renderToolLibrary();
        renderOperationsList();
        showToast("Restored official Makera default tools (shared library)");
      }
    } catch (err) {
      showToast(`Reset tools failed: ${err.message}`, "error");
    }
  });

  // Viewport layer toggles
  document.getElementById("chkRestHeatmap")?.addEventListener("change", rebuildCylinderMesh);
  document.getElementById("chkShowChuck")?.addEventListener("change", () => rebuildChuckAndAxis(getActiveGridForStage()));
  ["chkShowCut", "chkShowPreRelief", "chkShowRapids"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", rebuildToolpaths3D);
  });

  // Camera preset buttons
  document.querySelectorAll(".cam-buttons [data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => setCameraPreset(btn.dataset.cam));
  });

  // Timeline controls
  document.getElementById("btnTimelinePlay")?.addEventListener("click", () => {
    if (state.timelinePlaying) stopTimelinePlayback();
    else startTimelinePlayback();
  });
  document.getElementById("timelineSlider")?.addEventListener("input", (e) => {
    stopTimelinePlayback();
    const frac = parseFloat(e.target.value) / 1000;
    applyTimelineFraction(frac, { syncStage: false });
  });

  // Subset export modal
  const closeSubsetModal = () => {
    document.getElementById("exportSubsetModal").style.display = "none";
  };
  document.getElementById("btnCloseSubsetModal")?.addEventListener("click", closeSubsetModal);
  document.getElementById("btnCloseSubsetModalX")?.addEventListener("click", closeSubsetModal);
  document.getElementById("exportSubsetModal")?.addEventListener("click", (e) => {
    if (e.target.id === "exportSubsetModal") closeSubsetModal();
  });
  document.getElementById("btnSubsetSelectAll")?.addEventListener("click", () => {
    document.querySelectorAll("#exportSubsetList input[type='checkbox']").forEach((c) => { c.checked = true; });
    updateSubsetModalSummary();
  });
  document.getElementById("btnSubsetSelectNone")?.addEventListener("click", () => {
    document.querySelectorAll("#exportSubsetList input[type='checkbox']").forEach((c) => { c.checked = false; });
    updateSubsetModalSummary();
  });
  document.getElementById("btnConfirmSubsetExport")?.addEventListener("click", () => {
    const ids = Array.from(document.querySelectorAll("#exportSubsetList input[type='checkbox']:checked")).map((c) => c.value);
    if (!ids.length) return;
    const zOff = parseFloat(document.getElementById("subsetExportZOffset")?.value || "0") || 0;
    closeSubsetModal();
    openGcodeExportModal({ selectedOpIds: ids, zOffset: zOff });
  });

  // G-code modal close, Z-offset re-preview & download
  const closeModal = () => {
    document.getElementById("gcodeModal").style.display = "none";
  };
  document.getElementById("btnCloseModal")?.addEventListener("click", closeModal);
  document.getElementById("btnCloseModal2")?.addEventListener("click", closeModal);
  document.getElementById("gcodeModal")?.addEventListener("click", (e) => {
    if (e.target.id === "gcodeModal") closeModal();
  });
  document.getElementById("modalExportZOffset")?.addEventListener("change", () => {
    openGcodeExportModal({ selectedOpIds: state.exportSelectedOpIds });
  });
  document.getElementById("btnConfirmDownload")?.addEventListener("click", downloadGcodeFiles);
}

async function init() {
  wireEventListeners();
  setBusy(true, "Loading 4th-Axis Rotary CAM...");
  try {
    const [toolsRes, projRes, backendRes] = await Promise.all([
      fetch("/api/tools"),
      fetch("/api/rotary/project"),
      fetch("/api/rotary/backend-info").catch(() => null),
    ]);

    if (toolsRes.ok) {
      const td = await toolsRes.json();
      state.tools = Array.isArray(td.tools) ? td.tools : [];
      state.tools.forEach((t) => state.collapsedTools.add(t.id));
    }

    if (projRes.ok) {
      const pd = await projRes.json();
      state.project = pd.project;
      if (pd.backend) renderBackendBadge(pd.backend);
    }

    if (backendRes && backendRes.ok) {
      renderBackendBadge(await backendRes.json());
    }

    populateFormFromProject();
    renderOperationsList();
    renderToolLibrary();
    renderStagePills();

    await refreshRotaryPreview({ silent: true });
  } catch (err) {
    showToast(`Initialization error: ${err.message}`, "error");
  } finally {
    setBusy(false);
  }
}

init();
