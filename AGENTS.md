# CoinCAM Workspace Rules & Invariants

Concise checklist of recurring CoinCAM 3D viewport, overlay, toolpath, and build invariants. Verify every applicable item before finishing a change.

## 1. 3D Viewport vs. Backend Parity (`static/app.js`)

- [ ] **No hidden rim geometry:** Inspect `rebuildCoinMesh()` for separate polar caps (`rimCap`, `simRimMesh`, `rField = rInner`) that can clip or mask `target_z_b64` / `stock_after_b64` edits on the rim annulus.
- [ ] **No Z-occluded toolpaths:** Inspect `rebuildToolpathLines()` for Z-occlusion / Z-fighting on shallow or sub-surface passes. Lift toolpath lines above the active stage's rendered surface crest, accounting for `zExag`, unfaced `Z=0` stock, and ball-nose scallop cusps.
- [ ] **Exact grid UV bounds:** Never map overlay or anisotropic textures using `radius_mm`; always compute UVs from exact grid bounds `(x_min, x_max, y_min, y_max)`.
- [ ] **Preserve explicit shaders:** Never let `Rest-Stock Map` cusps silently disable or override explicit viewport shaders (`Anisotropic Shimmer`, `Orientation Color-Wheel`).

## 2. End-to-End Overlay / Strategy / Surface-Mode Checklist

Whenever adding or modifying an overlay source, mask mode, surface mode, or operation strategy, verify **all 6 layers**:

1. **Models & Cache Signatures**
   - [ ] Update both `coincam/models.py` and `crates/coincam-core/src/models.rs`.
   - [ ] Include all new/changed fields in `server.py` (`_canonical_side_setup_for_env_sig` and `_compute_op_calc_sig`) so stale cache hits cannot occur.
2. **Geometry & Preview**
   - [ ] Keep `coincam/geometry.py`, `crates/coincam-core/src/geometry.rs`, `server.py`, and `coincam-wasm` in lockstep.
3. **Toolpath & Stock Stamping**
   - [ ] Update `coincam/toolpath.py` and `crates/coincam-core/src/toolpath.rs`.
   - [ ] Verify the operation actually reaches and stamps the target `(r, z)` region (e.g., rim annulus vs. inner field).
   - [ ] Wire `opt_plan` / `path_optimizer.py` when applicable.
4. **Frontend UI (`static/app.js`)**
   - [ ] Null-guard every `card.querySelector(...)` in `renderOperationsList()` and `buildToolItemElement()` so strategy-specific cards can never throw and abort rendering.
5. **G-code & Cache Safety**
   - [ ] Commit `local_steps` + `is_gen_active` atomically under `SESSION._lock`.
   - [ ] Emit `G0 Z<safe_z>` before any initial `G0 X Y` rapid move.
   - [ ] Emit `G54` work offset.
   - [ ] Emit `M5` (never `M3`) for `diamond_drag` or `rpm == 0`.
6. **Dual-Mode Parity & Build Hygiene**
   - [ ] Rebuild `_coincam_rs` using `.venv\Scripts\python.exe`.
   - [ ] Rebuild `static/wasm` with `+simd128` enabled.
   - [ ] **Always delete `static/wasm/.gitignore`** after running `wasm-pack build`.

## 3. Mandatory Verification & Operational Guardrails

- [ ] **Never touch live services or user data:** Never stop, start, or restart servers on ports `8420` or `8421`. Never modify `.coincam_cache/*` or `projects/*`; isolate all tests in `tmp_path`.
- [ ] **Run Rust tests:** `cargo test`
- [ ] **Run targeted Python tests:** `pytest` assertions verifying actual `(r, z)` cut & preview coverage (not just non-empty output).
- [ ] **Syntax-check frontend JS:** `node --input-type=module --check <file>` on every modified `static/*.js` file.
