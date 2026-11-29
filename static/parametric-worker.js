// CoinCAM — Isolated Sandboxed Web Worker for Parametric Toolpath JS Script Mode
// Executes user-authored `function generate(ctx) { ... }` with network/storage APIs shadowed.
// Timeout enforcement is handled by the caller (terminating & respawning this worker on timeout).

const MAX_POINTS_HARD_CAP = 500000;
const MAX_CURVES_HARD_CAP = 10000;

function runSandboxedScript(script, opts = {}) {
  const params = Object.freeze({ ...(opts.params || {}) });
  const R_mm = Number.isFinite(Number(opts.R_mm)) ? Number(opts.R_mm) : 18.0;
  const coordMode = opts.coordMode === "cartesian" ? "cartesian" : "polar";
  const units = opts.units === "mm" ? "mm" : "normalized";
  const maxPoints = Math.max(
    100,
    Math.min(MAX_POINTS_HARD_CAP, Math.round(Number(opts.maxPoints) || 100000))
  );

  const curves = [];
  let currentCurve = null;
  let pointCount = 0;
  let truncated = false;

  const ensureCurve = () => {
    if (!currentCurve) {
      if (curves.length >= MAX_CURVES_HARD_CAP) {
        truncated = true;
        return null;
      }
      currentCurve = [];
      curves.push(currentCurve);
    }
    return currentCurve;
  };

  const pushPoint = (a, b, z = 1.0) => {
    if (pointCount >= maxPoints) {
      truncated = true;
      return;
    }
    const na = Number(a);
    const nb = Number(b);
    const nz = Number(z);
    if (!Number.isFinite(na) || !Number.isFinite(nb) || !Number.isFinite(nz)) {
      return;
    }
    const c = ensureCurve();
    if (!c) return;
    c.push([na, nb, nz]);
    pointCount += 1;
  };

  const startNewCurve = () => {
    if (curves.length >= MAX_CURVES_HARD_CAP) {
      truncated = true;
      currentCurve = null;
      return;
    }
    if (currentCurve && currentCurve.length === 0) {
      return;
    }
    currentCurve = [];
    curves.push(currentCurve);
  };

  const ctx = Object.freeze({
    params,
    R_mm,
    coordMode,
    units,
    PI: Math.PI,
    TAU: Math.PI * 2,
    curve() {
      startNewCurve();
    },
    addPoint(a, b, z = 1.0) {
      pushPoint(a, b, z);
    },
    moveTo(a, b, z = 1.0) {
      startNewCurve();
      pushPoint(a, b, z);
    },
    lineTo(a, b, z = 1.0) {
      pushPoint(a, b, z);
    },
  });

  // Shadow network, worker, storage, and global escape hatches inside the runner scope.
  const src = String(script || "");
  const wrapped = `
    "use strict";
    ${src}
    if (typeof generate !== "function") {
      throw new Error("Script must define function generate(ctx) { ... }");
    }
    return generate(ctx);
  `;

  const runner = new Function(
    "ctx",
    "fetch",
    "XMLHttpRequest",
    "importScripts",
    "WebSocket",
    "EventSource",
    "indexedDB",
    "caches",
    "navigator",
    "self",
    "globalThis",
    "postMessage",
    "Worker",
    "SharedWorker",
    "BroadcastChannel",
    wrapped
  );

  runner(
    ctx,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined,
    undefined
  );

  const nonEmptyCurves = curves.filter((c) => c.length >= 2);
  let finalPoints = 0;
  for (const c of nonEmptyCurves) finalPoints += c.length;

  return {
    ok: true,
    curves: nonEmptyCurves,
    pointCount: finalPoints,
    truncated,
    error: null,
  };
}

if (typeof self !== "undefined" && typeof self.postMessage === "function") {
  self.onmessage = (ev) => {
    const msg = ev.data || {};
    const { id, script, params, R_mm, coordMode, units, maxPoints } = msg;
    try {
      const res = runSandboxedScript(script, {
        params,
        R_mm,
        coordMode,
        units,
        maxPoints,
      });
      self.postMessage({ id, ...res });
    } catch (err) {
      self.postMessage({
        id,
        ok: false,
        curves: [],
        pointCount: 0,
        truncated: false,
        error: err?.message ? String(err.message) : String(err),
      });
    }
  };
}
