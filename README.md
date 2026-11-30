# CoinCAM for Makera Z1

**CoinCAM** is a purpose-built 3D coin relief CAM & circular stock auto-leveling application for the **Makera Z1** (and Carvera / Smoothieware CNCs), designed to eliminate the biggest pain points of Makera Studio when machining fine two-sided coins.

> **Try it now in your browser (no install required):** [**https://chansmith.github.io/coincam/**](https://chansmith.github.io/coincam/) — runs 100% client-side via WebAssembly.

---

## Quick Start

### Browser Web App (Zero-Install WASM)

Open [**https://chansmith.github.io/coincam/**](https://chansmith.github.io/coincam/) directly in any modern browser to run CoinCAM locally via WebAssembly with no Python installation required.

### Launchers (Local vs. LAN)

- **Windows:**
  - Local only (`127.0.0.1:8420`): run `restart_local_only.bat`
  - Local network (LAN): run `restart_lan.bat`
- **Linux / macOS:**
  - Local only (`127.0.0.1:8420`): `./restart_local_only.sh`
  - Local network (LAN): `./restart_lan.sh`
- **LAN Configuration (`lan.config`):**
  - On first run, `restart_lan.bat` / `restart_lan.sh` automatically creates a gitignored `lan.config` in the repo root defaulting to `HOST=0.0.0.0` and `PORT=8420`.
  - Edit `lan.config` to bind to a specific LAN IP (e.g. `HOST=192.168.1.50`) or custom port without affecting git status.
- **Direct Python:**
  ```powershell
  .\.venv\Scripts\python.exe run.py
  ```

This starts the local CAM engine at `http://127.0.0.1:8420` and opens the interactive 3D WebGL workspace in your browser.

### Static-Site Mode (WASM, No Backend Required)

CoinCAM also runs completely client-side in the browser using the bundled WebAssembly CAM engine in `static/wasm/` — serve the `static/` directory from any static host (e.g., GitHub Pages or `python -m http.server -d static`) for zero-install CAM generation without the Python server.

---

## Key Capabilities

### 1. True 3D Stock-Aware Rest-Machining & Smart Multi-Depth Pre-Relief
- **Live Virtual Stock Heightfield:** Every toolpath pass updates a high-resolution 3D virtual stock model (`NumPy` + parallel `Numba` morphological & swept-tool kernels) using the true geometry of each tool (**Flat Endmill**, **Ball-Nose**, **Conical V-Engraving Bit**, and **Tapered Ball-Nose**).
- **Smart Multi-Depth Pre-Relief (No Air-Cutting, No Snapped Tips):**
  - Instead of re-cutting empty air across 90% of the coin when step-down is enabled on a smaller tool, CoinCAM computes exact 3D tool-contact engagement against remaining stock (`Z_contact - Z_CL`).
  - Wherever narrow pockets, lettering, or tight inner corners couldn't be entered by the roughing bit and exceed `Max Stepdown`, CoinCAM automatically generates **localized progressive pre-relief passes strictly inside those overloaded crevices**, stepping down safely pass-by-pass before running a single continuous finishing pass!
- **Rest-Only Micro-Engraving (`REST_DETAIL`):** Fine V-engraving bits (e.g. `0.15mm–0.20mm` 20°–30° bits) skip all broad coin surfaces already finished by the ball-nose tool and machine *only* the tight serifs, grooves, and micro-details.
- **Stock-Aware Rapid Plunges & Skim Links:** Plunges rapid (`G0`) down to `0.35mm` above the **actual remaining stock height** at that `(X, Y)` coordinate rather than slow-feeding from `Z=+2mm` through already-roughed air.

### 2. Circular Coin Blank Auto-Leveling (All 3 Modes)
1. **Safe Inscribed-Square Firmware `G32` (Single `.nc` file):** Computes the largest square strictly inside `(Blank Radius - Edge Margin)` (`s = R_safe / √2`) so Makera's rectangular `G32` command never drops off the corners of round coin blanks.
2. **Two-Step Offline Circular Probe:** Exports a concentric polar `G38.2` probing `.nc` file covering the full circular blank, parses Smoothieware `[PRB:x,y,z:1]` console logs (automatically cancelling `G54` machine coordinate offsets via center point `(0,0)`), fits a smooth **Thin-Plate Spline (TPS)** 3D surface, and warps every cutting segment in Z (`M370` disables redundant firmware grid leveling).
3. **Direct Makera Z1 Live Probe:** Connects directly to your Makera Z1 over **USB Serial (`COMx`)** or **Wi-Fi TCP (`IP:2222`)** (plus a built-in Z1 Simulator), probes concentric circular rings live in the 3D viewport, and bakes exact 3D Z-compensation into exported `.nc` files.

### 3. Two-Sided Coin Workflow & Model Formats
- **Inputs:** Binary/ASCII **STL**, Wavefront **OBJ**, and 8-bit/16-bit **PNG / TIFF / JPEG** grayscale heightmaps.
- **Two-Sided Flip Registration:** Load separate Obverse & Reverse designs, or extract both `+Z` (Obverse) and `-Z` (Reverse, automatically mirrored across your chosen `X` or `Y` flip axis) from a single two-sided 3D coin mesh.
- **Makera Z1 Post-Processor:** Export either a single combined `.nc` using `T# M6` (triggers Makera Z1's quick-lever swap & automatic tool-length setter) or separate `.nc` files per tool bundled in a `.zip`.

---

## License & Disclaimer

- **Authors:** ChanSmith + Antigravity
- **License:** Licensed under the [MIT License](LICENSE) (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party notices).
- **References:** See [REFERENCES.md](REFERENCES.md) for the academic papers and open-source inspiration behind CoinCAM's Anisotropic Appearance Fabrication.

> *Disclaimer: This is an independent personal project. The views, opinions, and code expressed here are solely those of the authors and do not represent the views, policies, or endorsements of the author's employer.*
