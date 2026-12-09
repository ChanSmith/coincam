from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import coincam.server as server_mod
from coincam.autolevel import (
    ThinPlateSplineSurface,
    build_z_probe_gcode_lines,
    compute_inscribed_g32,
    compute_z_probe_xy,
    generate_circular_probe_gcode,
    generate_circular_probe_xy,
    parse_probe_log_text,
    warp_toolpath_moves,
)
from coincam.gcode import export_side_gcode
from coincam.geometry import build_target_surface_z, create_coin_grid
from coincam.models import (
    AutoLevelConfig,
    AutoLevelMode,
    BlankSetup,
    CoinProject,
    MaterialCutPreset,
    OperationParams,
    PostProcessorConfig,
    ProbePointMeasurement,
    SideReliefSetup,
    StrategyType,
    ToolCategory,
    ToolDefinition,
    ToolType,
    resolve_radial_direction,
)
from coincam.server import (
    CACHE_DIR,
    WorkspaceSession,
    app,
    build_default_operations,
    build_default_project,
    build_default_tools,
    clone_operations_for_side,
    infer_tool_category,
)
from coincam.toolpath import ToolpathMove, plan_operation


def _snapshot_real_cache_files() -> dict[str, tuple[int, str]]:
    """Record (size, sha256) of user files in `.coincam_cache` so pytest guarantees zero mutation."""
    snap: dict[str, tuple[int, str]] = {}
    for name in (
        "project.json",
        "tools_library.json",
        "assets_meta.json",
        "asset_obverse.bin",
        "asset_reverse.bin",
    ):
        p = CACHE_DIR / name
        if p.exists():
            raw = p.read_bytes()
            snap[name] = (len(raw), hashlib.sha256(raw).hexdigest())
    return snap


@pytest.fixture(autouse=True)
def isolated_workspace_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate every test into a temporary cache directory so `.coincam_cache` is never overwritten."""
    before = _snapshot_real_cache_files()
    tmp_cache = tmp_path / "coincam_test_cache"
    monkeypatch.setenv("COINCAM_CACHE_DIR", str(tmp_cache))

    prev_session = server_mod.SESSION
    server_mod.SESSION = WorkspaceSession(cache_dir=tmp_cache, persist=True)
    try:
        yield tmp_cache
    finally:
        server_mod.SESSION.machine.disconnect()
        server_mod.SESSION = prev_session
        after = _snapshot_real_cache_files()
        assert after == before, "Running pytest modified files inside real `.coincam_cache`!"


def test_gouge_free_and_smart_rest_machining():
    """
    Verify that:
    1. A 3.175mm roughing bit clears broad areas without gouging narrow 0.5mm grooves.
    2. A 0.6mm ball bit with Smart Multi-Depth pre-relieves ONLY the narrow groove in safe
       stepdowns (saving >75% air-cutting vs naive multi-depth!) before finishing.
    3. A 0.2mm V-bit in REST_DETAIL mode skips >80% of the coin already finished by the ball bit.
    """
    blank = BlankSetup(diameter=30.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.08)
    grid = create_coin_grid(blank)

    # Synthetic target coin: broad recessed basin at Z = -0.90mm, PLUS a narrow 0.7mm-wide
    # circular micro-trench at radius 7.0mm going down to Z = -1.35mm, and a central raised
    # pillar with a 0.8mm wide slot that a 3.175mm flat tool CANNOT enter!
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)

    target_z = np.full(grid.shape, -0.90, dtype=np.float32)
    # Raised central boss (radius 5mm) at Z = -0.10mm
    boss_mask = rr <= 5.0
    target_z[boss_mask] = -0.10
    # Narrow 0.9mm slot right through the raised boss down to Z = -1.10mm!
    # 3.175mm roughing tool CANNOT fit inside a 0.9mm slot!
    narrow_slot = (np.abs(yy) <= 0.45) & (np.abs(xx) <= 4.2)
    target_z[narrow_slot] = -1.10
    # Even narrower 0.35mm micro-groove ring at radius 9.5mm down to Z = -1.25mm (only 0.2mm V-bit fits!)
    micro_ring = np.abs(rr - 9.5) <= 0.18
    target_z[micro_ring] = -1.25

    # Keep outer margin at Z=0
    target_z[~grid.cut_mask] = 0.0

    t_rough = ToolDefinition(
        id="t1", name="3.175 Flat", tool_number=1, tool_type=ToolType.FLAT, diameter=3.175
    )
    t_ball = ToolDefinition(
        id="t2", name="0.6 Ball", tool_number=2, tool_type=ToolType.BALL, diameter=0.6
    )
    t_vbit = ToolDefinition(
        id="t3",
        name="0.15 V-Bit 25deg",
        tool_number=3,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.15,
        included_angle_deg=25.0,
    )

    stock0 = np.zeros(grid.shape, dtype=np.float32)

    # Op 1: Roughing
    op1 = OperationParams(
        id="op1",
        name="Rough",
        tool_id="t1",
        strategy=StrategyType.WATERLINE_ROUGH,
        stepover=1.2,
        max_stepdown=0.35,
        stock_to_leave_z=0.05,
        stock_to_leave_xy=0.05,
    )
    res1 = plan_operation(op1, t_rough, target_z, stock0, grid, blank)

    # Check gouge freedom (within discrete grid tolerance)
    gouge = (target_z - res1.stock_after)[grid.cut_mask]
    assert float(gouge.max()) < 0.06, f"Roughing gouged target by {gouge.max()}mm!"

    # Verify the narrow 0.9mm slot inside the boss was NOT cleared by the 3.175mm endmill
    slot_center_stock = float(res1.stock_after[narrow_slot].mean())
    assert slot_center_stock > -0.20, "3.175mm endmill impossibly entered a 0.9mm slot!"

    # Op 2: 0.6mm Ball-Nose with Smart Multi-Depth (max_stepdown = 0.18mm)
    # Since narrow_slot still has ~1.0mm of uncut stock while broad basin only has ~0.05mm,
    # Smart Multi-Depth MUST run localized pre_relief passes ONLY on the slot + walls!
    op2 = OperationParams(
        id="op2",
        name="Ball Finish",
        tool_id="t2",
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.15,
        max_stepdown=0.18,
        rest_machining=True,
        smart_multi_depth=True,
        skip_finished_areas=False,
    )
    res2 = plan_operation(op2, t_ball, target_z, res1.stock_after, grid, blank)

    assert res2.stats.pre_relief_passes >= 3, "Expected progressive pre-relief passes in narrow slot!"
    assert res2.stats.pre_relief_cut_mm < 0.35 * res2.stats.main_cut_mm, (
        "Pre-relief passes cut too much area instead of staying localized to un-roughed crevices!"
    )
    assert res2.stats.air_cut_saved_pct > 65.0, (
        f"Expected >65% air-cut savings vs naive multi-depth, got {res2.stats.air_cut_saved_pct}%"
    )
    # Verify 0.6mm ball cleared the 0.9mm slot!
    assert float(res2.stock_after[narrow_slot].min()) < -0.95

    # Op 3: 0.15mm V-Engraving Bit in REST_DETAIL mode
    op3 = OperationParams(
        id="op3",
        name="Micro V-Detail",
        tool_id="t3",
        strategy=StrategyType.REST_DETAIL,
        stepover=0.07,
        max_stepdown=0.08,
        rest_machining=True,
        smart_multi_depth=True,
        skip_finished_areas=True,
        rest_threshold=0.03,
    )
    res3 = plan_operation(op3, t_vbit, target_z, res2.stock_after, grid, blank)
    assert res3.stats.air_cut_saved_pct > 75.0, (
        f"REST_DETAIL should skip broad finished regions (>75% saved), got {res3.stats.air_cut_saved_pct}%"
    )
    # Verify micro_ring was engraved deeper than Op 2 left it
    assert float(res3.stock_after[micro_ring].min()) < float(res2.stock_after[micro_ring].min()) - 0.08


def test_circular_autolevel_all_three_modes():
    diam = 40.0
    cfg = AutoLevelConfig(
        mode=AutoLevelMode.INSCRIBED_G32,
        edge_margin=1.5,
        g32_grid_points=5,
        probe_rings=2,
        outer_ring_points=12,
    )

    # Mode 1: Inscribed-Square G32 stays strictly inside R = 20 - 1.5 = 18.5mm
    g32 = compute_inscribed_g32(diam, cfg)
    assert "G32 R1" in g32.gcode_command
    for px, py in g32.probe_points_xy:
        assert math.hypot(px, py) <= 18.5001, f"G32 corner ({px}, {py}) went outside safe coin blank circle!"

    # Mode 2: Circular probe G-code & [PRB:...] log parsing with arbitrary MPos offset + TPS Z-warp
    circ_xy = generate_circular_probe_xy(diam, cfg)
    assert circ_xy[0] == (0.0, 0.0)
    for px, py in circ_xy:
        assert math.hypot(px, py) <= 18.5001

    probe_nc = generate_circular_probe_gcode(diam, cfg, "obverse")
    assert "G38.2" in probe_nc and "M370" in probe_nc

    # Simulate tilted coin plane dz(x, y) = 0.005*x - 0.003*y with MPos offset (210, -115, -31.2)
    fake_log = "\n".join(
        f"[PRB:{210.0 + x:.4f},{-115.0 + y:.4f},{-31.2 + 0.005 * x - 0.003 * y:.4f}:1]\nok"
        for (x, y) in circ_xy
    )
    parsed = parse_probe_log_text(fake_log, expected_xy=circ_xy)
    assert len(parsed) == len(circ_xy)
    assert abs(parsed[0].z) < 1e-6  # Center (0,0) normalized to 0.0

    tps = ThinPlateSplineSurface(parsed)
    pred = tps.evaluate_point(10.0, -8.0)
    expected = 0.005 * 10.0 - 0.003 * (-8.0)
    assert abs(pred - expected) < 1e-3, f"TPS plane recovery error: {pred} vs {expected}"


def test_api_endpoints_stl_png_and_live_z1_probe():
    client = TestClient(app)

    # 1. Fetch default project
    r = client.get("/api/project")
    assert r.status_code == 200
    proj = r.json()

    # 2. Upload 16-bit grayscale PNG heightmap
    img_arr = np.linspace(0, 65535, 128 * 128, dtype=np.uint16).reshape(128, 128)
    buf_png = io.BytesIO()
    Image.fromarray(img_arr).save(buf_png, format="PNG")
    buf_png.seek(0)
    r_up = client.post(
        "/api/upload-relief?side=obverse",
        files={"file": ("test_relief.png", buf_png.read(), "image/png")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["kind"] == "heightmap"

    # 3. Upload binary STL to both sides (two-sided coin extraction)
    # Build minimal 2-triangle binary STL pyramid
    tris = np.array(
        [
            [[-10.0, -10.0, 0.0], [10.0, -10.0, 0.0], [0.0, 10.0, 1.2]],
            [[-10.0, -10.0, 0.0], [0.0, 10.0, -1.0], [10.0, -10.0, 0.0]],
        ],
        dtype=np.float32,
    )
    stl_buf = bytearray(80 + 4 + 2 * 50)
    struct.pack_into("<I", stl_buf, 80, 2)
    for idx in range(2):
        off = 84 + idx * 50
        for v in range(3):
            struct.pack_into("<fff", stl_buf, off + 12 + v * 12, *tris[idx, v])
    r_stl = client.post(
        "/api/upload-relief?side=both",
        files={"file": ("coin_2sided.stl", bytes(stl_buf), "application/sla")},
    )
    assert r_stl.status_code == 200
    assert r_stl.json()["triangles"] == 2

    # Reset back to procedural medallion for full CAM + G-code test
    client.post("/api/reset-procedural?side=both")

    # 4. Mode 3 Live Makera Z1 Simulator Probing
    r_conn = client.post("/api/machine/connect", json={"connection_type": "simulator"})
    assert r_conn.status_code == 200
    assert r_conn.json()["connected"] is True

    proj = client.get("/api/project").json()
    proj["autolevel"]["mode"] = "live_z1_probe"
    proj["autolevel"]["probe_rings"] = 1
    proj["autolevel"]["outer_ring_points"] = 6
    r_prb = client.post(
        "/api/machine/probe/start",
        json={
            "blank_diameter": proj["blank"]["diameter"],
            "autolevel": proj["autolevel"],
            "side": "obverse",
        },
    )
    assert r_prb.status_code == 200

    # Wait for simulated live circular probing to complete
    for _ in range(40):
        st = client.get("/api/machine/status").json()
        if not st["probe"]["running"]:
            break
        time.sleep(0.1)
    assert st["probe"]["completed"] is True
    assert len(st["probe"]["measurements"]) == 7  # center + 6 outer ring points

    # 5. Generate toolpaths & export Z-warped Makera Z1 G-code
    proj = client.get("/api/project").json()
    proj["blank"]["grid_resolution"] = 0.12  # fast test resolution
    r_gen = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r_gen.status_code == 200
    gen_data = r_gen.json()
    assert len(gen_data["operations"]) == 3

    r_nc = client.post("/api/export-gcode", json={"project": proj, "side": "obverse"})
    assert r_nc.status_code == 200
    nc_data = r_nc.json()
    assert nc_data["file_count"] == 1
    gcode_txt = nc_data["files"][0]["content"]
    assert "T1 M6" in gcode_txt
    assert "T3 M6" in gcode_txt
    assert "T5 M6" in gcode_txt
    assert "M370" in gcode_txt
    assert "3D Circular Surface Warp" in gcode_txt

    client.post("/api/machine/disconnect")


def test_mesh_orientation_and_move_scale_transforms():
    """
    Verify that:
    1. Upright Y-thin reliefs (modeled in XZ plane) auto-orient to face +Z properly.
    2. Single-sided reliefs preserve their full height [0, 1] without clipping the lower half.
    3. Move (offset_x, offset_y), Scale (scale_pct), and Rotate (rotate_deg) shift the relief accurately.
    """
    from coincam.geometry import mesh_to_normalized_relief
    from coincam.models import SideReliefSetup

    blank = BlankSetup(diameter=40.0, thickness=3.0, rim_margin=0.5, grid_resolution=0.15)
    grid = create_coin_grid(blank)

    # Create an upright relief in XZ plane (X: -10..10, Z: -10..10, Y thickness: -2..0 pointing toward -Y!)
    tris_xz = np.array(
        [
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, -2.0, 10.0]],
            [[-10.0, 0.0, 10.0], [-10.0, 0.0, -10.0], [0.0, -2.0, 10.0]],
            [[10.0, 0.0, -10.0], [10.0, 0.0, 10.0], [0.0, -2.0, 10.0]],
        ],
        dtype=np.float32,
    )
    setup = SideReliefSetup(
        source_type="mesh",
        scale_pct=80.0,
        offset_x=0.0,
        offset_y=0.0,
        mesh_up_axis="auto",
        add_coin_rim=False,
    )
    norm_centered = mesh_to_normalized_relief(tris_xz, grid, setup=setup)
    cov = float((norm_centered[grid.cut_mask] > 0.01).mean())
    assert cov > 0.25, f"Upright XZ mesh failed auto-orientation onto coin face (coverage={cov})!"
    assert float(norm_centered.max()) > 0.98

    # Shift +5.0mm in X and shrink to 40% scale
    setup_moved = setup.model_copy(update={"offset_x": 5.0, "scale_pct": 40.0})
    norm_moved = mesh_to_normalized_relief(tris_xz, grid, setup=setup_moved)
    xx, _ = np.meshgrid(grid.xs, grid.ys)
    mask_moved = norm_moved > 0.05
    centroid_x = float(xx[mask_moved].mean())
    assert 3.5 < centroid_x < 6.5, f"Expected moved relief X centroid near +5mm, got {centroid_x}"
    assert float(mask_moved.mean()) < float((norm_centered > 0.05).mean()) * 0.4


def test_cache_isolation_protects_real_coincam_cache(
    isolated_workspace_cache: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Ensure both our temp-cache fixture and WorkspaceSession's built-in pytest detection
    prevent any test or TestClient call from touching `.coincam_cache/`.
    """
    client = TestClient(app)
    proj = client.get("/api/project").json()
    proj["name"] = "Temp Isolated Pytest Job"
    r_save = client.post("/api/project", json=proj)
    assert r_save.status_code == 200
    assert (isolated_workspace_cache / "project.json").exists()

    # Even if COINCAM_CACHE_DIR is unset, WorkspaceSession() under pytest must disable persistence to CACHE_DIR
    monkeypatch.delenv("COINCAM_CACHE_DIR", raising=False)
    default_test_ws = WorkspaceSession()
    assert default_test_ws.persist is False
    assert default_test_ws._effective_cache_dir() is None


@pytest.mark.parametrize("rim_margin", [0.0, 0.5])
def test_analytical_circular_rim_and_zero_ridge_toolpaths(rim_margin: float):
    """
    Verify:
    1. `build_target_surface_z` creates:
       - Exact flat rim top at Z = -0.15 (`z_rim_top = -face_depth`),
       - Highest interior relief peak at Z = -0.25 (`top_offset = 0.10 mm` below rim top),
       - Base floor at Z = -0.85 (`z_relief_top - relief_depth`),
       - Sharp vertical circular step at `r_inner = r_cut - rim_width` with ZERO beveled ramp
         or Gaussian smoothing bleed between `r_inner - 0.15` and `r_inner + 0.15`.
    2. `plan_operation` across `FACE_TOP`, `WATERLINE_ROUGH`, `SPIRAL_FINISH`, and `REST_DETAIL`:
       - `FACE_TOP` skims the coin top (including rim when `rim_margin=0`, and inside `r_cut`
         without gouging outer clamp margin when `rim_margin=0.5`) flat to `Z = -0.15`.
       - All relief passes remain strictly gouge-free on the sharp vertical rim wall
         (`stock_after` on `r >= r_inner + 0.08` stays at `-0.15`).
       - Circular rim cleanup passes sweep true geometric circles (`max(r) - min(r) < 1e-4 mm`)
         across all 360° with smooth, ridge-free constant Z (`max(z) - min(z) < 0.005 mm`).
    """
    blank = BlankSetup(diameter=30.0, thickness=3.0, rim_margin=rim_margin, grid_resolution=0.03)
    grid = create_coin_grid(blank)
    setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=1.6,
        face_depth=0.15,
        top_offset=0.10,
        relief_depth=0.60,
        smoothing_sigma=0.45,
    )

    r_cut = grid.cut_radius
    r_inner = r_cut - setup.rim_width

    # Smooth central dome reaching 1.0 at center (0, 0) and 0.0 on the flat field approaching r_inner
    norm_relief = np.clip(1.0 - (grid.radius_map / (0.55 * r_inner)) ** 2, 0.0, 1.0).astype(np.float32)
    # Force exact peak = 1.0 over a small central plateau so smoothing_sigma preserves exact Z = -0.25 peak
    norm_relief[grid.radius_map <= 0.6] = 1.0

    target_z = build_target_surface_z(norm_relief, grid, setup)

    # 1. Verify exact Z-stack heights & sharp vertical circular step at r_inner
    rim_mask = grid.cut_mask & (grid.radius_map >= r_inner + 0.04)
    interior_mask = grid.radius_map <= (r_inner - 0.04)

    assert np.allclose(target_z[rim_mask], -0.15, atol=1e-5), "Rim top must sit flat at Z = -0.15mm!"
    assert abs(float(target_z[interior_mask].max()) - (-0.25)) < 1e-4, (
        f"Expected highest interior relief peak at Z = -0.25mm, got {target_z[interior_mask].max()}"
    )
    assert abs(float(target_z[interior_mask].min()) - (-0.85)) < 1e-5, (
        f"Expected coin base floor at Z = -0.85mm, got {target_z[interior_mask].min()}"
    )

    # Check points straddling r_inner: r_inner - 0.15 must be at base floor (-0.85), r_inner + 0.15 at rim top (-0.15)
    just_inside = (grid.radius_map >= (r_inner - 0.17)) & (grid.radius_map <= (r_inner - 0.13))
    just_outside = (grid.radius_map >= (r_inner + 0.13)) & (grid.radius_map <= (r_inner + 0.17))
    assert np.any(just_inside) and np.any(just_outside)
    assert np.allclose(target_z[just_inside], -0.85, atol=1e-4), (
        f"Found unwanted bevel/blur inside r_inner: {target_z[just_inside].min()}..{target_z[just_inside].max()}"
    )
    assert np.allclose(target_z[just_outside], -0.15, atol=1e-5), (
        f"Found unwanted bevel/blur outside r_inner: {target_z[just_outside].min()}..{target_z[just_outside].max()}"
    )

    # 2. Plan FACE_TOP -> WATERLINE_ROUGH -> SPIRAL_FINISH -> REST_DETAIL
    t_flat = ToolDefinition(id="tf", name="3.175 Flat", tool_number=1, tool_type=ToolType.FLAT, diameter=3.175)
    t_ball = ToolDefinition(id="tb", name="1.0 Ball", tool_number=2, tool_type=ToolType.BALL, diameter=1.0)
    t_vbit = ToolDefinition(
        id="tv",
        name="0.2 V-Bit 30deg",
        tool_number=3,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.20,
        included_angle_deg=30.0,
    )

    stock0 = np.zeros(grid.shape, dtype=np.float32)

    # Pass 0: Flat Facing Pass (FACE_TOP)
    op_face = OperationParams(
        id="op_face",
        name="0. Face Blank Top",
        tool_id="tf",
        strategy=StrategyType.FACE_TOP,
        stepover=1.40,
        max_stepdown=0.20,
    )
    res_face = plan_operation(
        op_face, t_flat, target_z, stock0, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )
    faced_zone = grid.cut_mask & (grid.radius_map <= (r_cut - 0.06))
    assert np.allclose(res_face.stock_after[faced_zone], -0.15, atol=1e-4), (
        f"FACE_TOP failed to machine coin top & rim flat to -0.15mm: "
        f"[{res_face.stock_after[faced_zone].min()}, {res_face.stock_after[faced_zone].max()}]"
    )
    if rim_margin == 0.0:
        full_blank_zone = grid.blank_mask & (grid.radius_map <= (grid.blank_radius - 0.05))
        assert np.allclose(res_face.stock_after[full_blank_zone], -0.15, atol=1e-4)
    else:
        clamp_guard = grid.blank_mask & (grid.radius_map >= (r_cut + 0.08))
        assert np.allclose(res_face.stock_after[clamp_guard], 0.0, atol=1e-5), (
            "FACE_TOP gouged into protected outer clamp margin!"
        )

    # Pass 1: Waterline Z-Roughing
    op_rough = OperationParams(
        id="op_rough",
        name="1. Rough",
        tool_id="tf",
        strategy=StrategyType.WATERLINE_ROUGH,
        stepover=1.20,
        max_stepdown=0.35,
        stock_to_leave_z=0.05,
        stock_to_leave_xy=0.05,
    )
    res_rough = plan_operation(
        op_rough, t_flat, target_z, res_face.stock_after, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )

    # Pass 2: Archimedean Spiral Finish
    op_spiral = OperationParams(
        id="op_spiral",
        name="2. Spiral Finish",
        tool_id="tb",
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.14,
        max_stepdown=0.20,
        rest_machining=True,
        smart_multi_depth=True,
    )
    res_spiral = plan_operation(
        op_spiral, t_ball, target_z, res_rough.stock_after, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )

    # Pass 3: Rest-Only Micro-Engraving (cleans ball-nose fillet at base of sharp vertical rim wall!)
    op_detail = OperationParams(
        id="op_detail",
        name="3. Rest Detail",
        tool_id="tv",
        strategy=StrategyType.REST_DETAIL,
        stepover=0.07,
        max_stepdown=0.10,
        rest_machining=True,
        smart_multi_depth=True,
        skip_finished_areas=True,
        rest_threshold=0.02,
    )
    res_detail = plan_operation(
        op_detail, t_vbit, target_z, res_spiral.stock_after, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )

    # Verify sharp vertical rim wall & flat rim plateau remain 100% gouge-free across every pass
    rim_wall_guard = grid.cut_mask & (grid.radius_map >= (r_inner + 0.08)) & (grid.radius_map <= (r_cut - 0.06))
    for stage_name, stage_res in (
        ("rough", res_rough),
        ("spiral", res_spiral),
        ("detail", res_detail),
    ):
        rim_after = stage_res.stock_after[rim_wall_guard]
        assert float(rim_after.min()) >= -0.1505 and float(rim_after.max()) <= -0.1495, (
            f"{stage_name} gouged or left stock on raised circular rim: [{rim_after.min()}, {rim_after.max()}]"
        )

    # 3. Verify zero Cartesian stair-step ridges on circular rim cleanup passes (Spiral & Rest Detail)
    for stage_name, stage_res, expected_r_contact in (
        ("spiral", res_spiral, r_inner - 0.5 * t_ball.diameter),
        ("detail", res_detail, r_inner - (0.5 * t_vbit.tip_diameter + 0.70 * math.tan(math.radians(15.0)))),
    ):
        circ_chains = [c for c in stage_res.chains if (not c.decimate) and c.points.shape[0] >= 360]
        assert len(circ_chains) >= 1, f"Expected true 360° circular rim pass on {stage_name}!"

        outer_ring = max(circ_chains, key=lambda c: float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()))
        pts = outer_ring.points
        radii = np.hypot(pts[:, 0], pts[:, 1])
        zs = pts[:, 2]
        angles = np.arctan2(pts[:, 1], pts[:, 0])

        # True geometric circle at expected analytical contact radius
        assert float(radii.max() - radii.min()) < 1e-4, (
            f"{stage_name} rim ring is not a true circle: r span = {radii.max() - radii.min()}"
        )
        assert abs(float(radii.mean()) - expected_r_contact) < 0.02, (
            f"{stage_name} rim contact radius {radii.mean():.4f} != expected {expected_r_contact:.4f}"
        )
        # Spans all 4 quadrants around 360°
        for q_cond in (
            (pts[:, 0] > 0) & (pts[:, 1] > 0),
            (pts[:, 0] < 0) & (pts[:, 1] > 0),
            (pts[:, 0] < 0) & (pts[:, 1] < 0),
            (pts[:, 0] > 0) & (pts[:, 1] < 0),
        ):
            assert np.any(q_cond), f"{stage_name} circular rim ring missed a quadrant (angles={angles.min()}..{angles.max()})!"

        # Zero Z stair-step ridges around 360°
        z_variation = float(zs.max() - zs.min())
        assert z_variation < 0.005, (
            f"{stage_name} rim ring has Z ridges ({z_variation:.5f} mm >= 0.005 mm)!"
        )
        assert abs(float(zs.mean()) - (-0.85)) < 0.005, (
            f"{stage_name} rim ring Z={zs.mean():.4f} did not reach coin base floor -0.85mm!"
        )

    # Also inspect final finishing moves (`res_spiral.moves`) on that constant-radius circle to confirm linker kept all arc segments
    cut_pts = np.array(
        [(m.x, m.y, m.z) for m in res_spiral.moves if m.kind == "cut" and m.role == "finish"],
        dtype=np.float32,
    )
    cut_r = np.hypot(cut_pts[:, 0], cut_pts[:, 1])
    r_target_spiral = r_inner - 0.5 * t_ball.diameter
    on_rim_circle = np.abs(cut_r - r_target_spiral) < 0.002
    assert int(on_rim_circle.sum()) >= 360, "Linked spiral moves lost circular rim cleanup segments!"
    assert float(cut_pts[on_rim_circle, 2].max() - cut_pts[on_rim_circle, 2].min()) < 0.005


def test_makera_z1_10um_precision_and_split_stage_scaling():
    """
    Verify Makera Z1 precision settings (#6):
    - Default `BlankSetup.grid_resolution == 0.01` (10 µm) and `ge=0.005` (5 µm).
    - `/api/preview-relief` caps viewport preview spacing (`>= 0.08 mm`) for interactive speed.
    - `/api/generate-toolpaths` runs `FACE_TOP` & `WATERLINE_ROUGH` on `0.04 mm` roughing grid
      and resamples virtual stock onto the full `0.01 mm` fine grid for `SPIRAL_FINISH` & `REST_DETAIL`
      quickly (< 8s warm for full 4-op pipeline).
    """
    assert BlankSetup().grid_resolution == pytest.approx(0.01)
    assert BlankSetup(grid_resolution=0.005).grid_resolution == pytest.approx(0.005)

    client = TestClient(app)
    proj = client.get("/api/project").json()
    assert proj["blank"]["grid_resolution"] == pytest.approx(0.01)

    proj["blank"]["diameter"] = 28.0
    proj["blank"]["rim_margin"] = 0.0
    proj["obverse"]["face_depth"] = 0.15
    proj["obverse"]["top_offset"] = 0.10
    proj["obverse"]["relief_depth"] = 0.60
    proj["obverse"]["rim_width"] = 1.6
    proj["operations_obverse"][0]["enabled"] = True  # Enable 0. Face Blank Top

    # Fast preview check
    t_prev = time.perf_counter()
    r_prev = client.post("/api/preview-relief", json={"project": proj, "side": "obverse"})
    dt_prev = time.perf_counter() - t_prev
    assert r_prev.status_code == 200
    prev_data = r_prev.json()
    assert prev_data["cam_grid_resolution"] == pytest.approx(0.01)
    assert prev_data["preview_grid_resolution"] >= 0.08
    assert prev_data["z_rim_top"] == pytest.approx(-0.15)
    assert prev_data["z_relief_top"] == pytest.approx(-0.25)
    assert prev_data["z_bottom"] == pytest.approx(-0.85)
    assert dt_prev < 1.5

    # Warm up Numba JIT on coarse resolution once before timing 0.01mm pipeline
    warm_proj = client.get("/api/project").json()
    warm_proj["blank"]["diameter"] = 20.0
    warm_proj["blank"]["grid_resolution"] = 0.10
    warm_proj["obverse"]["face_depth"] = 0.15
    warm_proj["operations_obverse"][0]["enabled"] = True
    assert client.post("/api/generate-toolpaths", json={"project": warm_proj, "side": "obverse"}).status_code == 200

    # Time full 4-op 0.01mm (10 µm) Makera Z1 pipeline
    t0 = time.perf_counter()
    r_gen = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    dt_gen = time.perf_counter() - t0
    assert r_gen.status_code == 200, r_gen.text
    gen_data = r_gen.json()
    assert len(gen_data["operations"]) == 4
    assert dt_gen < 8.0, f"Expected 0.01mm 4-op pipeline < 8.0s warm, took {dt_gen:.2f}s"

    # Verify roughing/facing used 0.04mm grid (~755x755) while finishing/detail used 0.01mm grid (~3005x3005)
    cached = server_mod.SESSION.cached_results["obverse"]
    assert len(cached) == 4
    assert cached[0].stats.strategy == "face_top"
    assert cached[1].stats.strategy == "waterline_rough"
    assert cached[2].stats.strategy == "spiral_finish"
    assert cached[3].stats.strategy == "rest_detail"
    assert cached[0].stock_after.shape[0] < 900
    assert cached[1].stock_after.shape[0] < 900
    assert cached[2].stock_after.shape[0] > 2800
    assert cached[3].stock_after.shape[0] > 2800

    # Export G-code and verify all passes & tool changes are emitted cleanly
    r_nc = client.post("/api/export-gcode", json={"project": proj, "side": "obverse"})
    assert r_nc.status_code == 200
    gcode = r_nc.json()["files"][0]["content"]
    assert "Face Blank Top" in gcode
    assert "T1 M6" in gcode and "T3 M6" in gcode and "T5 M6" in gcode


def _make_binary_stl_bytes(z_top: float = 1.4, z_bot: float = 0.0) -> bytes:
    """Create a compact binary STL mesh with non-zero relief on +Z (and optional -Z back)."""
    tris_list = [
        [[-8.0, -8.0, 0.0], [8.0, -8.0, 0.0], [0.0, 8.0, z_top]],
        [[-8.0, 8.0, 0.0], [-8.0, -8.0, 0.0], [0.0, 8.0, z_top]],
        [[8.0, -8.0, 0.0], [8.0, 8.0, 0.0], [0.0, 8.0, z_top]],
    ]
    if z_bot < 0.0:
        tris_list.extend(
            [
                [[-8.0, -8.0, 0.0], [0.0, 8.0, z_bot], [8.0, -8.0, 0.0]],
                [[-8.0, 8.0, 0.0], [0.0, 8.0, z_bot], [-8.0, -8.0, 0.0]],
            ]
        )
    tris = np.array(tris_list, dtype=np.float32)
    n_tri = tris.shape[0]
    buf = bytearray(80 + 4 + n_tri * 50)
    struct.pack_into("<I", buf, 80, n_tri)
    for idx in range(n_tri):
        off = 84 + idx * 50
        for v in range(3):
            struct.pack_into("<fff", buf, off + 12 + v * 12, *tris[idx, v])
    return bytes(buf)


def _make_heightmap_png_bytes(size: int = 96) -> bytes:
    yy, xx = np.mgrid[-1.0 : 1.0 : complex(size), -1.0 : 1.0 : complex(size)]
    dome = np.clip(1.0 - (xx**2 + yy**2), 0.0, 1.0)
    arr = (dome * 65535.0).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_project_json_export_import_and_relocate_preserve_settings():
    """
    Verify:
    1. Exporting `.json` (`include_models=False`) saves all custom placement, Z-stack,
       `sync_common_relief`, and `min_thickness_warn` settings without embedding model bytes.
    2. Importing `.json` into a clean session (without the asset loaded) preserves
       `setup.source_type` ("mesh") and `setup.source_filename` (NOT wiped to "procedural"),
       reports `asset_status["obverse"]["loaded"] is False` on both `/api/asset-status` and
       `/api/preview-relief`, and renders a flat placeholder inside the rim until relocated.
    3. Uploading/relocating the model via `/api/upload-relief?side=obverse&preserve_settings=true`
       restores `loaded is True` and active relief coverage while keeping 100% of custom
       transform & depth settings untouched.
    4. Importing `.json` when a matching filename + kind is already in memory reuses the asset.
    """
    client = TestClient(app)
    stl_bytes = _make_binary_stl_bytes(z_top=1.5)

    # Upload STL on obverse first (default upload resets transforms)
    r_up = client.post(
        "/api/upload-relief?side=obverse",
        files={"file": ("beskar_emblem.stl", stl_bytes, "application/sla")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["asset_status"]["obverse"]["loaded"] is True

    # Apply custom transform, common rim/facing, and project-level settings
    proj = client.get("/api/project").json()
    proj["name"] = "Beskar Signet 38mm"
    proj["sync_common_relief"] = True
    proj["min_thickness_warn"] = 0.25
    proj["blank"]["diameter"] = 38.0
    proj["blank"]["thickness"] = 2.8

    obv = proj["obverse"]
    obv["scale_pct"] = 73.5
    obv["aspect_ratio_x"] = 1.12
    obv["offset_x"] = 2.4
    obv["offset_y"] = -1.6
    obv["rotate_deg"] = 35.0
    obv["mesh_up_axis"] = "+Z"
    obv["mesh_tilt_x_deg"] = 4.5
    obv["mesh_tilt_y_deg"] = -2.5
    obv["z_floor_pct"] = 14.0
    obv["face_depth"] = 0.15
    obv["top_offset"] = 0.12
    obv["relief_depth"] = 0.65
    obv["rim_width"] = 1.8
    obv["add_coin_rim"] = True

    # Synced common fields on reverse too
    rev = proj["reverse"]
    rev["face_depth"] = 0.15
    rev["top_offset"] = 0.12
    rev["rim_width"] = 1.8
    rev["add_coin_rim"] = True

    # Export settings-only .coincam.json
    r_exp = client.post("/api/project/export", json={"project": proj, "include_models": False})
    assert r_exp.status_code == 200
    assert "application/json" in r_exp.headers["content-type"]
    assert "beskar_signet_38mm.coincam.json" in r_exp.headers.get("content-disposition", "")
    exported_json_bytes = r_exp.content
    parsed_export = json.loads(exported_json_bytes.decode("utf-8"))
    assert parsed_export["obverse"]["source_type"] == "mesh"
    assert parsed_export["obverse"]["source_filename"] == "beskar_emblem.stl"
    assert parsed_export["obverse"]["scale_pct"] == pytest.approx(73.5)

    # Clear all in-memory assets by resetting to procedural, simulating a fresh session without the STL
    r_rst = client.post("/api/reset-procedural?side=both")
    assert r_rst.status_code == 200
    assert server_mod.SESSION.assets == {}

    # Import settings-only .json
    r_imp = client.post(
        "/api/project/import",
        files={"file": ("beskar_signet_38mm.coincam.json", exported_json_bytes, "application/json")},
    )
    assert r_imp.status_code == 200
    imp_data = r_imp.json()
    assert imp_data["ok"] is True
    assert imp_data["format"] == "json"

    # Verify source_type & source_filename were NOT wiped to procedural, and loaded is False
    imp_obv = imp_data["project"]["obverse"]
    assert imp_obv["source_type"] == "mesh"
    assert imp_obv["source_filename"] == "beskar_emblem.stl"
    assert imp_data["asset_status"]["obverse"]["loaded"] is False
    assert imp_data["asset_status"]["obverse"]["source_type"] == "mesh"
    assert imp_data["asset_status"]["obverse"]["source_filename"] == "beskar_emblem.stl"
    assert imp_data["asset_status"]["reverse"]["loaded"] is True  # procedural reverse is always loaded

    # Check GET /api/asset-status and POST /api/preview-relief also preserve missing-model metadata
    st_check = client.get("/api/asset-status").json()
    assert st_check["obverse"]["loaded"] is False
    assert st_check["obverse"]["source_filename"] == "beskar_emblem.stl"

    r_prev_missing = client.post(
        "/api/preview-relief", json={"project": imp_data["project"], "side": "obverse"}
    )
    assert r_prev_missing.status_code == 200
    prev_missing = r_prev_missing.json()
    assert prev_missing["asset_status"]["obverse"]["loaded"] is False
    assert prev_missing["active_coverage_pct"] == pytest.approx(0.0)
    proj_after_prev = client.get("/api/project").json()
    assert proj_after_prev["obverse"]["source_type"] == "mesh"
    assert proj_after_prev["obverse"]["source_filename"] == "beskar_emblem.stl"

    # Now relocate/load the STL using preserve_settings=true (even from a relocated filename)
    r_reloc = client.post(
        "/api/upload-relief?side=obverse&preserve_settings=true",
        files={"file": ("relocated_beskar_emblem.stl", stl_bytes, "application/sla")},
    )
    assert r_reloc.status_code == 200
    reloc_data = r_reloc.json()
    assert reloc_data["asset_status"]["obverse"]["loaded"] is True
    assert reloc_data["asset_status"]["obverse"]["source_filename"] == "relocated_beskar_emblem.stl"

    # Verify 100% of custom transform, depth, rim, and project settings remained untouched!
    reloc_proj = reloc_data["project"]
    assert reloc_proj["sync_common_relief"] is True
    assert reloc_proj["min_thickness_warn"] == pytest.approx(0.25)
    assert reloc_proj["blank"]["diameter"] == pytest.approx(38.0)
    assert reloc_proj["blank"]["thickness"] == pytest.approx(2.8)

    ro = reloc_proj["obverse"]
    assert ro["source_type"] == "mesh"
    assert ro["source_filename"] == "relocated_beskar_emblem.stl"
    assert ro["scale_pct"] == pytest.approx(73.5)
    assert ro["aspect_ratio_x"] == pytest.approx(1.12)
    assert ro["offset_x"] == pytest.approx(2.4)
    assert ro["offset_y"] == pytest.approx(-1.6)
    assert ro["rotate_deg"] == pytest.approx(35.0)
    assert ro["mesh_up_axis"] == "+Z"
    assert ro["mesh_tilt_x_deg"] == pytest.approx(4.5)
    assert ro["mesh_tilt_y_deg"] == pytest.approx(-2.5)
    assert ro["z_floor_pct"] == pytest.approx(14.0)
    assert ro["face_depth"] == pytest.approx(0.15)
    assert ro["top_offset"] == pytest.approx(0.12)
    assert ro["relief_depth"] == pytest.approx(0.65)
    assert ro["rim_width"] == pytest.approx(1.8)
    assert ro["add_coin_rim"] is True

    # Verify preview now renders real non-zero relief coverage
    r_prev_loaded = client.post("/api/preview-relief", json={"project": reloc_proj, "side": "obverse"})
    assert r_prev_loaded.status_code == 200
    assert r_prev_loaded.json()["active_coverage_pct"] > 5.0
    assert r_prev_loaded.json()["asset_status"]["obverse"]["loaded"] is True

    # Also verify re-importing JSON when matching filename is already loaded reuses the in-memory asset
    reloc_exp = client.post("/api/project/export", json={"project": reloc_proj, "include_models": False})
    r_reimp = client.post(
        "/api/project/import",
        files={"file": ("same_session.coincam.json", reloc_exp.content, "application/json")},
    )
    assert r_reimp.status_code == 200
    assert r_reimp.json()["asset_status"]["obverse"]["loaded"] is True


def test_project_zip_export_import_distinct_and_shared_models():
    """
    Verify `.coincam.zip` bundle export & import (`include_models=True`):
    1. Distinct Obverse STL + Reverse PNG heightmap:
       - Zip contains `project.json`, `manifest.json`, `front_model.stl`, and `back_model.png`.
       - After resetting to procedural, importing the `.zip` restores both models (`loaded == True`),
         original filenames, and 100% of custom settings, and preview + toolpath generation succeed.
    2. Shared 2-Sided STL (`side=both`):
       - Sets `shared_two_sided == True` on both sides.
       - Zip deduplicates the shared mesh into `front_model.stl` referenced by both sides in `manifest.json`.
       - Importing after reset restores `shared_two_sided == True` and `loaded == True` on both sides.
    """
    client = TestClient(app)
    front_stl = _make_binary_stl_bytes(z_top=1.6)
    back_png = _make_heightmap_png_bytes(size=96)

    # --- Part A: Distinct Obverse Mesh + Reverse Heightmap ---
    assert (
        client.post(
            "/api/upload-relief?side=obverse",
            files={"file": ("secret_path_front_dragon.stl", front_stl, "application/sla")},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/upload-relief?side=reverse",
            files={"file": ("secret_path_back_crest.png", back_png, "image/png")},
        ).status_code
        == 200
    )

    proj = client.get("/api/project").json()
    proj["name"] = "Dragon Crest Bundle"
    proj["sync_common_relief"] = False
    proj["min_thickness_warn"] = 0.30
    proj["blank"]["diameter"] = 32.0
    proj["blank"]["grid_resolution"] = 0.12  # fast resolution for toolpath test
    proj["obverse"]["scale_pct"] = 78.0
    proj["obverse"]["offset_x"] = 1.5
    proj["obverse"]["face_depth"] = 0.10
    proj["obverse"]["top_offset"] = 0.08
    proj["obverse"]["relief_depth"] = 0.70
    proj["reverse"]["scale_pct"] = 84.0
    proj["reverse"]["rotate_deg"] = -22.5
    proj["reverse"]["face_depth"] = 0.05
    proj["reverse"]["top_offset"] = 0.15
    proj["reverse"]["relief_depth"] = 0.55

    r_zip = client.post("/api/project/export", json={"project": proj, "include_models": True})
    assert r_zip.status_code == 200
    assert "application/zip" in r_zip.headers["content-type"]
    assert "dragon_crest_bundle.coincam.zip" in r_zip.headers.get("content-disposition", "")
    zip_bytes = r_zip.content

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {"project.json", "manifest.json", "front_model.stl", "back_model.png"}.issubset(names)
        # Ensure user's original filenames are NOT exposed as zip entry filenames
        assert "secret_path_front_dragon.stl" not in names
        assert "secret_path_back_crest.png" not in names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["obverse"]["archive_filename"] == "front_model.stl"
        assert manifest["obverse"]["original_filename"] == "secret_path_front_dragon.stl"
        assert manifest["reverse"]["archive_filename"] == "back_model.png"
        assert manifest["reverse"]["original_filename"] == "secret_path_back_crest.png"

    # Reset session completely to procedural
    client.post("/api/reset-procedural?side=both")
    assert server_mod.SESSION.assets == {}

    # Import .zip bundle
    r_imp = client.post(
        "/api/project/import",
        files={"file": ("dragon_crest_bundle.coincam.zip", zip_bytes, "application/zip")},
    )
    assert r_imp.status_code == 200
    imp = r_imp.json()
    assert imp["ok"] is True
    assert imp["format"] == "zip"
    assert imp["asset_status"]["obverse"]["loaded"] is True
    assert imp["asset_status"]["reverse"]["loaded"] is True
    assert imp["asset_status"]["obverse"]["source_filename"] == "secret_path_front_dragon.stl"
    assert imp["asset_status"]["reverse"]["source_filename"] == "secret_path_back_crest.png"

    restored = imp["project"]
    assert restored["sync_common_relief"] is False
    assert restored["min_thickness_warn"] == pytest.approx(0.30)
    assert restored["obverse"]["scale_pct"] == pytest.approx(78.0)
    assert restored["obverse"]["offset_x"] == pytest.approx(1.5)
    assert restored["reverse"]["scale_pct"] == pytest.approx(84.0)
    assert restored["reverse"]["rotate_deg"] == pytest.approx(-22.5)

    # Verify immediate preview + toolpath generation on BOTH restored sides
    for side in ("obverse", "reverse"):
        rp = client.post("/api/preview-relief", json={"project": restored, "side": side})
        assert rp.status_code == 200
        assert rp.json()["active_coverage_pct"] > 5.0
        rg = client.post("/api/generate-toolpaths", json={"project": restored, "side": side})
        assert rg.status_code == 200
        assert len(rg.json()["operations"]) >= 3

    # --- Part B: Shared 2-Sided STL (`side=both`) ---
    two_sided_stl = _make_binary_stl_bytes(z_top=1.3, z_bot=-1.1)
    r_both = client.post(
        "/api/upload-relief?side=both",
        files={"file": ("coin_2sided_master.stl", two_sided_stl, "application/sla")},
    )
    assert r_both.status_code == 200
    both_proj = r_both.json()["project"]
    assert both_proj["obverse"]["shared_two_sided"] is True
    assert both_proj["reverse"]["shared_two_sided"] is True
    both_proj["obverse"]["scale_pct"] = 81.5
    both_proj["reverse"]["scale_pct"] = 81.5
    both_proj["blank"]["grid_resolution"] = 0.12

    r_zip2 = client.post("/api/project/export", json={"project": both_proj, "include_models": True})
    assert r_zip2.status_code == 200
    zip2_bytes = r_zip2.content

    with zipfile.ZipFile(io.BytesIO(zip2_bytes), "r") as zf2:
        names2 = set(zf2.namelist())
        assert "front_model.stl" in names2
        assert "back_model.stl" not in names2  # Shared 2-sided bytes deduplicated to front_model.stl
        m2 = json.loads(zf2.read("manifest.json").decode("utf-8"))
        assert m2["obverse"]["archive_filename"] == "front_model.stl"
        assert m2["reverse"]["archive_filename"] == "front_model.stl"
        assert m2["obverse"]["shared_two_sided"] is True
        assert m2["reverse"]["shared_two_sided"] is True

    client.post("/api/reset-procedural?side=both")
    r_imp2 = client.post(
        "/api/project/import",
        files={"file": ("shared_coin.coincam.zip", zip2_bytes, "application/zip")},
    )
    assert r_imp2.status_code == 200
    imp2 = r_imp2.json()
    for side in ("obverse", "reverse"):
        assert imp2["asset_status"][side]["loaded"] is True
        assert imp2["asset_status"][side]["shared_two_sided"] is True
        assert imp2["asset_status"][side]["source_filename"] == "coin_2sided_master.stl"
        assert imp2["project"][side]["scale_pct"] == pytest.approx(81.5)
        rp2 = client.post("/api/preview-relief", json={"project": imp2["project"], "side": side})
        assert rp2.status_code == 200
        assert rp2.json()["active_coverage_pct"] > 5.0


def test_makera_metal_tool_library_presets_and_legacy_migration(tmp_path: Path):
    """
    Verify:
    1. `build_default_tools()` contains the 18 Makera Z1 1/8" metal-cutting bits with exact
       Makera Wiki speeds/feeds (`aluminum`, `brass`, `copper`, plus `silver` & `gold`),
       unique IDs and `tool_number` slots, and Brass defaults.
    2. Legacy default tool IDs (`t1_flat_3175`..`t6_taper_ball_025r`) and default operations
       remain 100% valid and use Makera Z1 Brass speeds/feeds (12,000 RPM).
    3. First-run `WorkspaceSession` migration upgrades pre-`material_presets` legacy tools,
       preserves custom user tools, adds `T7..T18`, and writes `tools_library.json` cleanly.
    """
    tools = build_default_tools()
    assert len(tools) == 20

    ids = [t.id for t in tools]
    slots = [t.tool_number for t in tools]
    assert len(ids) == len(set(ids)), "Duplicate tool IDs in build_default_tools()!"
    assert len(slots) == len(set(slots)), "Duplicate tool_number slots in build_default_tools()!"

    by_id = {t.id: t for t in tools}
    legacy_ids = {
        "t1_flat_3175",
        "t2_flat_150",
        "t3_ball_100",
        "t4_ball_050",
        "t5_vbit_020_30deg",
        "t6_taper_ball_025r",
    }
    assert legacy_ids.issubset(by_id.keys())

    # Every tool must carry aluminum, brass, copper, silver, gold presets at Z1-safe RPM (12,000, or 0 for diamond drag)
    for t in tools:
        assert {"aluminum", "brass", "copper", "silver", "gold"}.issubset(t.material_presets.keys())
        for mat_key in ("aluminum", "brass", "copper", "silver", "gold"):
            p = t.material_presets[mat_key]
            if t.tool_type == ToolType.DIAMOND_DRAG:
                assert p.rpm == 0, f"{t.id} {mat_key} Diamond Drag RPM must be 0, got {p.rpm}!"
            else:
                assert 1000 <= p.rpm <= 13000, f"{t.id} {mat_key} RPM {p.rpm} exceeds Makera Z1 spindle limit!"
        br = t.material_presets["brass"]
        assert t.default_rpm == br.rpm
        assert t.default_feed_xy == pytest.approx(br.feed_xy)
        assert t.default_feed_z == pytest.approx(br.feed_z)
        assert t.default_stepdown == pytest.approx(br.stepdown)
        assert t.default_stepover == pytest.approx(br.stepover)

    # Exact Makera Wiki table spot-checks (RPM / Feed / PFeed / DOC)
    t1 = by_id["t1_flat_3175"]
    assert (t1.flutes, t1.flute_length) == (1, pytest.approx(12.0))
    assert (
        t1.material_presets["aluminum"].rpm,
        t1.material_presets["aluminum"].feed_xy,
        t1.material_presets["aluminum"].feed_z,
        t1.material_presets["aluminum"].stepdown,
    ) == (12000, pytest.approx(500.0), pytest.approx(200.0), pytest.approx(0.20))
    assert (
        t1.material_presets["brass"].rpm,
        t1.material_presets["brass"].feed_xy,
        t1.material_presets["brass"].feed_z,
        t1.material_presets["brass"].stepdown,
    ) == (12000, pytest.approx(300.0), pytest.approx(100.0), pytest.approx(0.10))
    assert (
        t1.material_presets["copper"].rpm,
        t1.material_presets["copper"].feed_xy,
        t1.material_presets["copper"].feed_z,
        t1.material_presets["copper"].stepdown,
    ) == (12000, pytest.approx(300.0), pytest.approx(100.0), pytest.approx(0.10))

    t2 = by_id["t2_flat_150"]
    assert t2.material_presets["aluminum"].stepdown == pytest.approx(0.10)
    assert t2.material_presets["brass"].stepdown == pytest.approx(0.05)
    assert t2.material_presets["copper"].stepdown == pytest.approx(0.05)

    t8 = by_id["t8_flat_200"]
    assert t8.material_presets["aluminum"].stepdown == pytest.approx(0.15)
    assert t8.material_presets["brass"].stepdown == pytest.approx(0.10)

    t3 = by_id["t3_ball_100"]
    assert t3.flutes == 2
    assert (
        t3.material_presets["brass"].rpm,
        t3.material_presets["brass"].feed_xy,
        t3.material_presets["brass"].feed_z,
        t3.material_presets["brass"].stepdown,
    ) == (12000, pytest.approx(500.0), pytest.approx(200.0), pytest.approx(0.10))

    t5 = by_id["t5_vbit_020_30deg"]
    assert (t5.tip_diameter, t5.included_angle_deg) == (pytest.approx(0.20), pytest.approx(30.0))
    assert (t5.material_presets["brass"].feed_xy, t5.material_presets["brass"].feed_z) == (
        pytest.approx(300.0),
        pytest.approx(100.0),
    )

    t18 = by_id["t18_chamfer_010_90deg"]
    assert (t18.included_angle_deg, t18.flutes) == (pytest.approx(90.0), 2)
    assert t18.material_presets["aluminum"].feed_xy == pytest.approx(600.0)
    assert t18.material_presets["brass"].feed_xy == pytest.approx(500.0)

    # Default operations reference valid tools and Z1-safe RPM speeds (9,000–12,000 RPM)
    for side_ops in (build_default_operations("obv"), build_default_operations("rev")):
        for op in side_ops:
            assert op.tool_id in by_id
            assert 9000 <= op.rpm <= 12000

    # First-run migration check on a legacy project.json without tools_library.json
    mig_dir = tmp_path / "legacy_migration_cache"
    mig_dir.mkdir(parents=True, exist_ok=True)
    legacy_proj = build_default_project()
    legacy_proj.tools = [
        ToolDefinition(
            id="t1_flat_3175",
            name="Old Legacy 18k Flat",
            tool_number=1,
            tool_type=ToolType.FLAT,
            diameter=3.175,
            default_rpm=18000,
            default_feed_xy=800.0,
            default_feed_z=220.0,
            default_stepdown=0.35,
            default_stepover=1.25,
            material_presets={},
        ),
        ToolDefinition(
            id="tool_user_legacy_custom",
            name="User Custom 0.12mm Pyramid",
            tool_number=7,
            tool_type=ToolType.V_ENGRAVE,
            diameter=3.175,
            tip_diameter=0.12,
            included_angle_deg=25.0,
            default_rpm=12000,
            default_feed_xy=240.0,
            default_feed_z=80.0,
        ),
    ]
    (mig_dir / "project.json").write_text(legacy_proj.model_dump_json(indent=2), encoding="utf-8")

    mig_ws = WorkspaceSession(cache_dir=mig_dir, persist=True)
    try:
        mig_by_id = {t.id: t for t in mig_ws.project.tools}
        assert len(mig_ws.project.tools) == 21  # 20 Makera defaults (incl. 2 Diamond Drag) + 1 preserved custom user tool
        assert mig_by_id["t1_flat_3175"].default_rpm == 12000
        assert "brass" in mig_by_id["t1_flat_3175"].material_presets
        assert "tool_user_legacy_custom" in mig_by_id
        assert mig_by_id["tool_user_legacy_custom"].tip_diameter == pytest.approx(0.12)
        # Slot collision at T7 resolved cleanly so all 19 tool_numbers are unique
        mig_slots = [t.tool_number for t in mig_ws.project.tools]
        assert len(mig_slots) == len(set(mig_slots))
        assert (mig_dir / "tools_library.json").exists()
    finally:
        mig_ws.machine.disconnect()


def test_global_persistent_tools_api_and_project_import_merge(isolated_workspace_cache: Path):
    """
    Verify:
    1. `POST /api/tools` persists custom/duplicated tools & per-material presets into
       `tools_library.json` inside the isolated `COINCAM_CACHE_DIR`, and `GET /api/tools`
       (plus a freshly initialized `WorkspaceSession`) returns them.
    2. Importing a saved `.coincam.json` or `.coincam.zip` project via `POST /api/project/import`
       preserves the imported project's operation tools (and their custom geometry/presets)
       AND merges in the user's global custom tools from `tools_library.json` instead of wiping them!
    """
    client = TestClient(app)

    # 1. Build exported .json and .zip projects BEFORE adding a new global custom tool.
    # Give the exported project its own project-specific operation tool (`tool_proj_die_vbit`)
    # and a customized `t1_flat_3175` feedrate to verify project-specific tool specs survive import!
    stl_bytes = _make_binary_stl_bytes(z_top=1.2)
    assert (
        client.post(
            "/api/upload-relief?side=obverse",
            files={"file": ("mint_die.stl", stl_bytes, "application/sla")},
        ).status_code
        == 200
    )

    proj_to_save = client.get("/api/project").json()
    proj_to_save["name"] = "Archived Mint Die"
    proj_to_save["blank"]["grid_resolution"] = 0.12
    # Customize t1_flat_3175 inside this archived project
    proj_to_save["tools"][0]["default_feed_xy"] = 275.0
    proj_to_save["tools"][0]["material_presets"]["brass"]["feed_xy"] = 275.0
    # Add a project-specific tool referenced by obverse detail pass (using slot T21)
    proj_special_tool = {
        "id": "tool_proj_die_vbit",
        "name": "Project Die 15deg Engraver",
        "tool_number": 21,
        "tool_type": "v_engrave",
        "diameter": 3.175,
        "tip_diameter": 0.08,
        "included_angle_deg": 15.0,
        "flute_length": 6.0,
        "flutes": 1,
        "default_rpm": 12000,
        "default_feed_xy": 220.0,
        "default_feed_z": 75.0,
        "default_stepdown": 0.06,
        "default_stepover": 0.04,
        "material_presets": {
            "aluminum": {"rpm": 12000, "feed_xy": 320.0, "feed_z": 110.0, "stepdown": 0.08, "stepover": 0.04},
            "brass": {"rpm": 12000, "feed_xy": 220.0, "feed_z": 75.0, "stepdown": 0.06, "stepover": 0.04},
            "copper": {"rpm": 12000, "feed_xy": 200.0, "feed_z": 70.0, "stepdown": 0.05, "stepover": 0.04},
        },
    }
    proj_to_save["tools"].append(proj_special_tool)
    proj_to_save["operations_obverse"][-1]["tool_id"] = "tool_proj_die_vbit"

    saved_json_bytes = client.post(
        "/api/project/export", json={"project": proj_to_save, "include_models": False}
    ).content
    saved_zip_bytes = client.post(
        "/api/project/export", json={"project": proj_to_save, "include_models": True}
    ).content

    # 2. Now reset workspace back to default Makera tools + add TWO global custom/duplicated user tools
    # via POST /api/tools (intentionally giving one of them T19 to also test slot collision handling!).
    base_tools = [t.model_dump() for t in build_default_tools()]
    global_dup_tool = {
        "id": "tool_global_dup_ball03",
        "name": "0.3mm Ultra-Fine Ball (Global Custom)",
        "tool_number": 21,  # intentionally collides with tool_proj_die_vbit's T21!
        "tool_type": "ball",
        "diameter": 0.30,
        "tip_diameter": 0.0,
        "included_angle_deg": 30.0,
        "flute_length": 1.5,
        "flutes": 2,
        "default_rpm": 12000,
        "default_feed_xy": 260.0,
        "default_feed_z": 90.0,
        "default_stepdown": 0.04,
        "default_stepover": 0.03,
        "material_presets": {
            "aluminum": {"rpm": 12000, "feed_xy": 310.0, "feed_z": 110.0, "stepdown": 0.05, "stepover": 0.03},
            "brass": {"rpm": 12000, "feed_xy": 260.0, "feed_z": 90.0, "stepdown": 0.04, "stepover": 0.03},
            "copper": {"rpm": 12000, "feed_xy": 240.0, "feed_z": 80.0, "stepdown": 0.04, "stepover": 0.03},
        },
    }
    # Reset current project ops to defaults first so tool_proj_die_vbit isn't active before POST /api/tools
    fresh_proj = build_default_project().model_dump()
    assert client.post("/api/project", json=fresh_proj).status_code == 200

    r_post_tools = client.post("/api/tools", json={"tools": [*base_tools, global_dup_tool]})
    assert r_post_tools.status_code == 200
    assert r_post_tools.json()["ok"] is True

    lib_file = isolated_workspace_cache / "tools_library.json"
    assert lib_file.exists(), "POST /api/tools must write tools_library.json to COINCAM_CACHE_DIR!"
    disk_lib = json.loads(lib_file.read_text(encoding="utf-8"))
    assert any(t["id"] == "tool_global_dup_ball03" for t in disk_lib["tools"])

    r_get_tools = client.get("/api/tools")
    assert r_get_tools.status_code == 200
    fetched_ids = {t["id"] for t in r_get_tools.json()["tools"]}
    assert "tool_global_dup_ball03" in fetched_ids

    # Confirm restarting WorkspaceSession on the same cache_dir reloads the global custom tool
    reloaded_ws = WorkspaceSession(cache_dir=isolated_workspace_cache, persist=True)
    try:
        assert any(t.id == "tool_global_dup_ball03" for t in reloaded_ws.project.tools)
    finally:
        reloaded_ws.machine.disconnect()

    # 3. Import the archived `.coincam.json` (which did NOT contain `tool_global_dup_ball03`)
    r_imp_json = client.post(
        "/api/project/import",
        files={"file": ("archived_mint_die.coincam.json", saved_json_bytes, "application/json")},
    )
    assert r_imp_json.status_code == 200
    imp_json_tools = {t["id"]: t for t in r_imp_json.json()["project"]["tools"]}
    assert "tool_proj_die_vbit" in imp_json_tools, "Imported project's operation tool must be preserved!"
    assert "tool_global_dup_ball03" in imp_json_tools, (
        "Global custom tool from tools_library.json was wiped out by JSON project import!"
    )
    assert imp_json_tools["t1_flat_3175"]["default_feed_xy"] == pytest.approx(275.0)
    assert r_imp_json.json()["project"]["operations_obverse"][-1]["tool_id"] == "tool_proj_die_vbit"
    # Verify slot collision on T19 was resolved without duplicate tool_numbers
    json_slots = [t["tool_number"] for t in r_imp_json.json()["project"]["tools"]]
    assert len(json_slots) == len(set(json_slots))

    # 4. Reset library to have another global custom tool, then import `.coincam.zip`
    global_dup_tool_2 = {
        **global_dup_tool,
        "id": "tool_global_dup_chamfer60",
        "name": "60deg Micro Chamfer (Global Custom)",
        "tool_number": 24,
    }
    assert (
        client.post("/api/tools", json={"tools": [*base_tools, global_dup_tool, global_dup_tool_2]}).status_code
        == 200
    )

    r_imp_zip = client.post(
        "/api/project/import",
        files={"file": ("archived_mint_die.coincam.zip", saved_zip_bytes, "application/zip")},
    )
    assert r_imp_zip.status_code == 200
    imp_zip = r_imp_zip.json()
    imp_zip_tools = {t["id"]: t for t in imp_zip["project"]["tools"]}
    assert imp_zip["asset_status"]["obverse"]["loaded"] is True
    assert "tool_proj_die_vbit" in imp_zip_tools
    assert "tool_global_dup_ball03" in imp_zip_tools
    assert "tool_global_dup_chamfer60" in imp_zip_tools
    assert imp_zip_tools["t1_flat_3175"]["material_presets"]["brass"]["feed_xy"] == pytest.approx(275.0)

    # Generating toolpaths on the imported .zip project (which uses tool_proj_die_vbit) must succeed cleanly
    r_gen = client.post("/api/generate-toolpaths", json={"project": imp_zip["project"], "side": "obverse"})
    assert r_gen.status_code == 200


def test_reset_default_tools_merge_and_replace_modes(isolated_workspace_cache: Path):
    """
    Verify `POST /api/tools/reset-defaults`:
    1. `mode=merge` restores modified and deleted Makera default tools (`T1..T18`) back to official
       Makera Wiki presets while preserving ALL user custom tools (both active and unused).
    2. `mode=replace` resets to `build_default_tools()`, drops unused custom tools, AND retains any
       custom tool currently referenced by `operations_obverse` or `operations_reverse` so active
       operations never break!
    """
    client = TestClient(app)
    proj = client.get("/api/project").json()

    # Modify t1_flat_3175, delete t7_flat_250, and add two custom tools (one active, one unused)
    modified_tools = []
    for t in proj["tools"]:
        if t["id"] == "t7_flat_250":
            continue  # simulate user deleting a default tool
        if t["id"] == "t1_flat_3175":
            t["name"] = "Accidentally Edited T1"
            t["default_rpm"] = 9000
            t["material_presets"]["brass"]["feed_xy"] = 123.0
        modified_tools.append(t)

    custom_active = {
        "id": "tool_custom_active_engraver",
        "name": "Custom Active 0.15mm V-Bit",
        "tool_number": 25,
        "tool_type": "v_engrave",
        "diameter": 3.175,
        "tip_diameter": 0.15,
        "included_angle_deg": 20.0,
        "flute_length": 6.0,
        "flutes": 1,
        "default_rpm": 12000,
        "default_feed_xy": 250.0,
        "default_feed_z": 85.0,
        "default_stepdown": 0.07,
        "default_stepover": 0.05,
        "material_presets": {
            "brass": MaterialCutPreset(rpm=12000, feed_xy=250.0, feed_z=85.0, stepdown=0.07, stepover=0.05).model_dump()
        },
    }
    custom_unused = {
        "id": "tool_custom_unused_ball",
        "name": "Custom Unused 0.4mm Ball",
        "tool_number": 26,
        "tool_type": "ball",
        "diameter": 0.40,
        "tip_diameter": 0.0,
        "included_angle_deg": 30.0,
        "flute_length": 2.0,
        "flutes": 2,
        "default_rpm": 12000,
        "default_feed_xy": 300.0,
        "default_feed_z": 100.0,
        "default_stepdown": 0.05,
        "default_stepover": 0.04,
        "material_presets": {},
    }
    modified_tools.extend([custom_active, custom_unused])
    proj["tools"] = modified_tools
    proj["operations_obverse"][-1]["tool_id"] = "tool_custom_active_engraver"
    proj["blank"]["grid_resolution"] = 0.12
    assert client.post("/api/project", json=proj).status_code == 200

    # 1. mode=merge restores t1_flat_3175 & t7_flat_250 AND keeps both custom tools
    r_merge = client.post("/api/tools/reset-defaults?mode=merge")
    assert r_merge.status_code == 200
    merge_tools = {t["id"]: t for t in r_merge.json()["tools"]}
    assert "t7_flat_250" in merge_tools, "mode=merge must restore deleted Makera default tool!"
    assert merge_tools["t1_flat_3175"]["default_rpm"] == 12000
    assert merge_tools["t1_flat_3175"]["material_presets"]["brass"]["feed_xy"] == pytest.approx(300.0)
    assert "tool_custom_active_engraver" in merge_tools
    assert "tool_custom_unused_ball" in merge_tools

    # Confirm persisted tools_library.json reflects mode=merge
    disk_after_merge = json.loads((isolated_workspace_cache / "tools_library.json").read_text(encoding="utf-8"))
    disk_merge_ids = {t["id"] for t in disk_after_merge["tools"]}
    assert {"t7_flat_250", "tool_custom_active_engraver", "tool_custom_unused_ball"}.issubset(disk_merge_ids)

    # 2. mode=replace removes unused custom tool, restores defaults, AND retains active custom tool!
    r_replace = client.post("/api/tools/reset-defaults?mode=replace")
    assert r_replace.status_code == 200
    rep_data = r_replace.json()
    rep_tools = {t["id"]: t for t in rep_data["tools"]}
    assert "tool_custom_unused_ball" not in rep_tools, "mode=replace should drop unreferenced custom tools!"
    assert "tool_custom_active_engraver" in rep_tools, (
        "mode=replace must retain custom tool referenced by active operations!"
    )
    assert len(rep_tools) == 21  # 20 defaults (18 Makera + 2 Diamond Drag) + 1 retained active custom tool
    assert "diamond_drag_rigid" in rep_tools
    assert "diamond_drag_spring" in rep_tools

    # Active operation referencing `tool_custom_active_engraver` still generates toolpaths cleanly!
    r_gen = client.post("/api/generate-toolpaths", json={"project": rep_data["project"], "side": "obverse"})
    assert r_gen.status_code == 200


def test_tool_library_categories_and_legacy_inference(tmp_path: Path):
    """
    Verify Tool Library Categories (#27 / #29):
    1. All 18 default Makera tools have explicit `ToolCategory`:
       - `t18_chamfer_010_90deg` -> `chamfer`
       - Flat mills -> `end_mill`
       - Straight & tapered ball mills -> `ball_nose`
       - 30° / 60° V-bits -> `engraving`
    2. Legacy/imported tools with `category=None` auto-infer their category accurately
       without breaking `tools_library.json`.
    """
    tools = build_default_tools()
    assert len(tools) == 20
    by_id = {t.id: t for t in tools}

    expected_end_mills = {"t1_flat_3175", "t2_flat_150", "t7_flat_250", "t8_flat_200", "t9_flat_100"}
    expected_ball_nose = {
        "t3_ball_100",
        "t4_ball_050",
        "t6_taper_ball_025r",
        "t10_ball_3175",
        "t11_ball_250",
        "t12_ball_200",
        "t13_ball_150",
    }
    expected_engraving = {
        "t5_vbit_020_30deg",
        "t14_vbit_010_60deg",
        "t15_vbit_030_30deg",
        "t16_vbit_040_30deg",
        "t17_vbit_050_30deg",
        "diamond_drag_rigid",
        "diamond_drag_spring",
    }
    expected_chamfer = {"t18_chamfer_010_90deg"}

    assert expected_end_mills | expected_ball_nose | expected_engraving | expected_chamfer == set(by_id.keys())

    for tid in expected_end_mills:
        assert by_id[tid].category == ToolCategory.END_MILL, f"{tid} should have category=end_mill"
    for tid in expected_ball_nose:
        assert by_id[tid].category == ToolCategory.BALL_NOSE, f"{tid} should have category=ball_nose"
    for tid in expected_engraving:
        assert by_id[tid].category == ToolCategory.ENGRAVING, f"{tid} should have category=engraving"
    for tid in expected_chamfer:
        assert by_id[tid].category == ToolCategory.CHAMFER, f"{tid} should have category=chamfer"

    # Unit-check `infer_tool_category` for legacy tools with category=None
    legacy_samples = [
        (ToolDefinition(id="leg_flat", name="Legacy Flat", tool_type=ToolType.FLAT, diameter=2.0), ToolCategory.END_MILL),
        (ToolDefinition(id="leg_ball", name="Legacy Ball", tool_type=ToolType.BALL, diameter=1.0), ToolCategory.BALL_NOSE),
        (
            ToolDefinition(
                id="leg_tball",
                name="Legacy Tapered Ball",
                tool_type=ToolType.TAPERED_BALL,
                diameter=3.175,
                tip_diameter=0.4,
                included_angle_deg=15.0,
            ),
            ToolCategory.BALL_NOSE,
        ),
        (
            ToolDefinition(
                id="leg_v30",
                name="Legacy 30deg V-Bit",
                tool_type=ToolType.V_ENGRAVE,
                diameter=3.175,
                tip_diameter=0.2,
                included_angle_deg=30.0,
            ),
            ToolCategory.ENGRAVING,
        ),
        (
            ToolDefinition(
                id="leg_v90",
                name="Legacy 90deg Spotter",
                tool_type=ToolType.V_ENGRAVE,
                diameter=3.175,
                tip_diameter=0.1,
                included_angle_deg=90.0,
            ),
            ToolCategory.CHAMFER,
        ),
        (
            ToolDefinition(
                id="leg_ch60",
                name="Custom 60deg Edge Chamfer Mill",
                tool_type=ToolType.V_ENGRAVE,
                diameter=3.175,
                tip_diameter=0.1,
                included_angle_deg=60.0,
            ),
            ToolCategory.CHAMFER,
        ),
    ]
    for legacy_tool, expected_cat in legacy_samples:
        assert legacy_tool.category is None
        assert infer_tool_category(legacy_tool) == expected_cat

    # Persist a pre-category `tools_library.json` (category omitted / None) and verify WorkspaceSession upgrades cleanly
    cat_dir = tmp_path / "legacy_cat_cache"
    cat_dir.mkdir(parents=True, exist_ok=True)
    raw_legacy_tools = []
    for t, _ in legacy_samples:
        d = t.model_dump(mode="json")
        d.pop("category", None)
        raw_legacy_tools.append(d)
    (cat_dir / "tools_library.json").write_text(
        json.dumps({"version": 1, "tools": raw_legacy_tools}, indent=2),
        encoding="utf-8",
    )

    ws = WorkspaceSession(cache_dir=cat_dir, persist=True)
    try:
        ws_by_id = {t.id: t for t in ws.project.tools}
        for legacy_tool, expected_cat in legacy_samples:
            assert ws_by_id[legacy_tool.id].category == expected_cat

        # Confirm upgraded `tools_library.json` on disk remains valid JSON with explicit categories
        disk_payload = json.loads((cat_dir / "tools_library.json").read_text(encoding="utf-8"))
        disk_by_id = {item["id"]: item for item in disk_payload["tools"]}
        for legacy_tool, expected_cat in legacy_samples:
            assert disk_by_id[legacy_tool.id]["category"] == expected_cat.value
    finally:
        ws.machine.disconnect()


def test_chamfer_rim_conical_geometry_inner_outer_and_gcode():
    """
    Verify exact conical flute-offset Rim Edge Chamfering (`StrategyType.CHAMFER_RIM`):
    Setup:
      - 40mm coin (`rim_margin = 0.0`, `face_depth = 0.10`, `rim_width = 1.6` -> `r_inner = 18.4mm`,
        `r_outer = 20.0mm`, `z_rim = -0.10mm`, `skim_clearance = 0.60mm`).
      - 90° chamfer bit with `0.10mm` flat tip (`r_tip = 0.05mm`), `chamfer_width = 0.15mm`,
        `chamfer_tip_offset = 0.08mm`.
    Checks:
      1. Inner Only (`chamfer_inner=True, chamfer_outer=False`):
         - Exact circular cutting radius `r_tool_in = 18.4 - 0.05 - 0.08 = 18.27mm` (within 1 µm)
           and final depth `z_tool = -0.10 - (0.15 + 0.08) / tan(45°) = -0.33mm` (within 1 µm).
         - Carves clean 45° bevel on inner rim edge of `stock_after` (`18.40 < r < 18.55`) without
           gouging the rim plateau at `r > 18.55mm`, plus protects shallow interior floors via `z_cl_interior`.
      2. Outer Only (`chamfer_inner=False, chamfer_outer=True`):
         - Exact circular cutting radius `r_tool_out = 20.0 + 0.05 + 0.08 = 20.13mm` (within 1 µm)
           and final depth `z_tool = -0.33mm` (within 1 µm).
         - Carves outer rim bevel (`19.85 < r <= 20.0`) with zero NaNs and untouched out-of-blank stock.
      3. Both Inner + Outer (`chamfer_inner=True, chamfer_outer=True`):
         - Emits both circular passes, safely skims ABOVE `z_rim_plateau + skim_clearance` (`+0.50mm`)
           when transiting across the rim from inner to outer, respects `max_stepdown` (`chamfer_width=0.25`,
           `max_stepdown=0.10` -> 3 axial passes per edge), runs on the fine CAM grid in `/api/generate-toolpaths`,
           and post-processes cleanly into valid Makera G-code (`/api/export-gcode`).
    """
    blank = BlankSetup(
        diameter=40.0,
        thickness=3.0,
        rim_margin=0.0,
        grid_resolution=0.02,
        skim_clearance=0.60,
    )
    grid = create_coin_grid(blank)
    setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=1.6,
        face_depth=0.10,
        top_offset=0.10,
        relief_depth=0.60,
    )
    assert grid.cut_radius == pytest.approx(20.0)
    r_inner = grid.cut_radius - setup.rim_width
    r_outer = grid.blank_radius
    assert r_inner == pytest.approx(18.4)
    assert r_outer == pytest.approx(20.0)

    # Target relief: central medallion dome inside r <= 12mm, flat coin field (-0.80mm) near r_inner,
    # sharp raised rim plateau at Z = -0.10mm across [18.4, 20.0]
    norm_relief = np.clip(1.0 - (grid.radius_map / 12.0) ** 2, 0.0, 1.0).astype(np.float32)
    target_z = build_target_surface_z(norm_relief, grid, setup)

    # Prior stock after facing + relief finishing: matches target_z inside blank, 0.0 outside blank
    stock_prior = np.where(grid.blank_mask, target_z, np.float32(0.0)).astype(np.float32)

    chamfer_tool = ToolDefinition(
        id="t18_chamfer_010_90deg",
        name="0.1mm×90° Chamfering Bit (Metal)",
        tool_number=18,
        tool_type=ToolType.V_ENGRAVE,
        category=ToolCategory.CHAMFER,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=90.0,
        flute_length=6.0,
        flutes=2,
        default_rpm=12000,
        default_feed_xy=500.0,
        default_feed_z=200.0,
    )

    # --- 1. INNER ONLY ---
    op_inner = OperationParams(
        id="op_chamfer_in",
        name="5. Rim Chamfer (Inner)",
        enabled=True,
        tool_id=chamfer_tool.id,
        strategy=StrategyType.CHAMFER_RIM,
        stepover=0.08,
        max_stepdown=0.20,  # single axial pass for w = 0.15mm
        chamfer_inner=True,
        chamfer_outer=False,
        chamfer_width=0.15,
        chamfer_tip_offset=0.08,
        rpm=12000,
        feed_xy=500.0,
        feed_z=200.0,
    )
    res_in = plan_operation(
        op_inner, chamfer_tool, target_z, stock_prior, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )
    assert len(res_in.chains) == 1
    in_cut_pts = np.array([(m.x, m.y, m.z) for m in res_in.moves if m.kind == "cut"], dtype=np.float64)
    assert in_cut_pts.shape[0] >= 720
    in_radii = np.hypot(in_cut_pts[:, 0], in_cut_pts[:, 1])
    in_zs = in_cut_pts[:, 2]
    assert np.max(np.abs(in_radii - 18.27)) < 1e-3, (
        f"Expected inner chamfer radius 18.270mm (±1µm), got [{in_radii.min():.6f}, {in_radii.max():.6f}]"
    )
    assert np.max(np.abs(in_zs - (-0.33))) < 1e-3, (
        f"Expected inner chamfer depth -0.330mm (±1µm), got [{in_zs.min():.6f}, {in_zs.max():.6f}]"
    )

    # Verify inner bevel carved into stock_after on 18.41 <= r <= 18.52 and ZERO gouge on plateau r > 18.55 + dx
    inner_bevel_band = grid.blank_mask & (grid.radius_map >= 18.42) & (grid.radius_map <= 18.51)
    assert float(res_in.stock_after[inner_bevel_band].mean()) < -0.14, "Inner rim bevel was not carved into stock_after!"
    assert float(res_in.stock_after[inner_bevel_band].min()) >= -0.26, "Inner rim bevel cut deeper than 0.15mm bevel!"

    plateau_guard_in = grid.blank_mask & (grid.radius_map >= 18.58) & (grid.radius_map <= 19.96)
    assert np.allclose(res_in.stock_after[plateau_guard_in], -0.10, atol=1e-4), (
        f"Inner chamfer gouged rim plateau outside 18.55mm: min={res_in.stock_after[plateau_guard_in].min()}"
    )

    # Verify shallow-relief floor gouge protection (`z_cl_interior` clamp)
    shallow_setup = setup.model_copy(update={"top_offset": 0.02, "relief_depth": 0.06})  # coin floor at -0.18mm > -0.33mm!
    shallow_target = build_target_surface_z(np.zeros(grid.shape, dtype=np.float32), grid, shallow_setup)
    shallow_stock = np.where(grid.blank_mask, shallow_target, np.float32(0.0)).astype(np.float32)
    res_shallow = plan_operation(
        op_inner,
        chamfer_tool,
        shallow_target,
        shallow_stock,
        grid,
        blank,
        face_depth=shallow_setup.face_depth,
        side_setup=shallow_setup,
    )
    shallow_cut_zs = np.array([m.z for m in res_shallow.moves if m.kind == "cut"], dtype=np.float64)
    assert float(shallow_cut_zs.min()) >= -0.1805, (
        f"Chamfer tip plunged below shallow coin floor (-0.18mm): min Z = {shallow_cut_zs.min():.4f}!"
    )

    # --- 2. OUTER ONLY ---
    op_outer = op_inner.model_copy(
        update={
            "id": "op_chamfer_out",
            "name": "5. Rim Chamfer (Outer)",
            "chamfer_inner": False,
            "chamfer_outer": True,
        }
    )
    res_out = plan_operation(
        op_outer, chamfer_tool, target_z, stock_prior, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )
    assert len(res_out.chains) == 1
    out_cut_pts = np.array([(m.x, m.y, m.z) for m in res_out.moves if m.kind == "cut"], dtype=np.float64)
    assert out_cut_pts.shape[0] >= 720
    out_radii = np.hypot(out_cut_pts[:, 0], out_cut_pts[:, 1])
    out_zs = out_cut_pts[:, 2]
    assert np.max(np.abs(out_radii - 20.13)) < 1e-3, (
        f"Expected outer chamfer radius 20.130mm (±1µm), got [{out_radii.min():.6f}, {out_radii.max():.6f}]"
    )
    assert np.max(np.abs(out_zs - (-0.33))) < 1e-3, (
        f"Expected outer chamfer depth -0.330mm (±1µm), got [{out_zs.min():.6f}, {out_zs.max():.6f}]"
    )
    assert np.all(np.isfinite(res_out.stock_after)), "Outer chamfer produced NaNs/Infs in stock_after!"
    assert np.array_equal(res_out.stock_after[~grid.blank_mask], stock_prior[~grid.blank_mask]), (
        "Outer chamfer mutated cells outside physical blank_mask!"
    )

    outer_bevel_band = grid.blank_mask & (grid.radius_map >= 19.88) & (grid.radius_map <= 19.99)
    assert float(res_out.stock_after[outer_bevel_band].mean()) < -0.14, "Outer rim bevel was not carved into stock_after!"
    plateau_guard_out = grid.blank_mask & (grid.radius_map >= 18.44) & (grid.radius_map <= 19.82)
    assert np.allclose(res_out.stock_after[plateau_guard_out], -0.10, atol=1e-4), (
        f"Outer chamfer gouged inner/mid rim plateau: min={res_out.stock_after[plateau_guard_out].min()}"
    )

    # --- 3. BOTH INNER + OUTER, SAFE RIM TRANSIT, MULTI-STEPDOWN, AND G-CODE EXPORT ---
    op_both_multi = op_inner.model_copy(
        update={
            "id": "op_chamfer_both",
            "name": "5. Rim Chamfer",
            "chamfer_inner": True,
            "chamfer_outer": True,
            "chamfer_width": 0.25,
            "max_stepdown": 0.10,  # ceil(0.25 / 0.10) == 3 axial passes on inner + 3 on outer = 6 chains!
        }
    )
    res_both = plan_operation(
        op_both_multi, chamfer_tool, target_z, stock_prior, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )
    assert len(res_both.chains) == 6, f"Expected 3 inner + 3 outer = 6 axial chamfer rings, got {len(res_both.chains)}"

    expected_step_zs = [-0.10 - (0.25 * (m / 3.0) + 0.08) for m in (1, 2, 3)]
    for idx_step, exp_z in enumerate(expected_step_zs):
        ch_in = res_both.chains[idx_step]
        ch_out = res_both.chains[3 + idx_step]
        assert np.max(np.abs(np.hypot(ch_in.points[:, 0], ch_in.points[:, 1]) - 18.27)) < 1e-3
        assert np.max(np.abs(ch_in.points[:, 2] - exp_z)) < 1e-3
        assert np.max(np.abs(np.hypot(ch_out.points[:, 0], ch_out.points[:, 1]) - 20.13)) < 1e-3
        assert np.max(np.abs(ch_out.points[:, 2] - exp_z)) < 1e-3

    # Check inner -> outer rim-crossing link move safely skims above z_rim_plateau + skim_clearance = -0.10 + 0.60 = +0.50mm
    crossing_segments = []
    for k in range(1, len(res_both.moves)):
        m0, m1 = res_both.moves[k - 1], res_both.moves[k]
        r0, r1 = math.hypot(m0.x, m0.y), math.hypot(m1.x, m1.y)
        if min(r0, r1) < 18.4 and max(r0, r1) > 20.0:
            crossing_segments.append((m0, m1))
    assert len(crossing_segments) >= 1, "Expected transit move from inner rim ring (18.27mm) to outer rim ring (20.13mm)!"
    min_skim_expected = -setup.face_depth + blank.skim_clearance - 1e-3  # +0.50mm
    for m0, m1 in crossing_segments:
        assert m1.kind in ("skim", "rapid")
        assert m0.z >= min_skim_expected and m1.z >= min_skim_expected, (
            f"Inner->outer chamfer transit did not clear raised rim plateau safely: z=({m0.z:.4f} -> {m1.z:.4f})"
        )

    # Full API `/api/generate-toolpaths` (confirming fine-grid execution) + `/api/export-gcode`
    client = TestClient(app)
    proj = client.get("/api/project").json()
    proj["blank"]["diameter"] = 40.0
    proj["blank"]["rim_margin"] = 0.0
    proj["blank"]["grid_resolution"] = 0.02  # finer than 0.04mm roughing grid to verify fine-stage execution!
    proj["obverse"]["face_depth"] = 0.10
    proj["obverse"]["rim_width"] = 1.6
    proj["obverse"]["add_coin_rim"] = True
    # Enable Face Top + Rim Chamfer (both edges) for crisp end-to-end API + G-code check
    for op_dict in proj["operations_obverse"]:
        if op_dict["strategy"] == "face_top":
            op_dict["enabled"] = True
        elif op_dict["strategy"] == "chamfer_rim":
            op_dict["enabled"] = True
            op_dict["chamfer_inner"] = True
            op_dict["chamfer_outer"] = True
            op_dict["chamfer_width"] = 0.15
            op_dict["chamfer_tip_offset"] = 0.08
        else:
            op_dict["enabled"] = False

    r_gen = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r_gen.status_code == 200, r_gen.text
    gen_ops = r_gen.json()["operations"]
    assert len(gen_ops) == 2
    assert gen_ops[1]["stats"]["strategy"] == "chamfer_rim"
    assert gen_ops[1]["paths"]["cut_seg_count"] >= 1400

    # Confirm `chamfer_rim` ran on the fine 0.02mm grid (~2105x2105) rather than 0.04mm roughing grid (~1055x1055)
    cached_obv = server_mod.SESSION.cached_results["obverse"]
    assert cached_obv[0].stats.strategy == "face_top"
    assert cached_obv[1].stats.strategy == "chamfer_rim"
    assert cached_obv[0].stock_after.shape[0] < 1200
    assert cached_obv[1].stock_after.shape[0] > 2000

    r_nc = client.post("/api/export-gcode", json={"project": proj, "side": "obverse"})
    assert r_nc.status_code == 200, r_nc.text
    gcode_txt = r_nc.json()["files"][0]["content"]
    assert "Rim Chamfer" in gcode_txt
    assert "Strategy : chamfer_rim" in gcode_txt
    assert "T18 M6" in gcode_txt
    assert "Z-0.3300" in gcode_txt
    assert "M05" in gcode_txt
    assert "M02" in gcode_txt


def test_chamfer_rim_legacy_project_migration(tmp_path: Path):
    """
    Confirm existing persisted projects and exported `.coincam.json` / `.coincam.zip` bundles
    created before `StrategyType.CHAMFER_RIM` existed automatically receive the disabled
    `"5. Rim Chamfer"` pass on both Obverse and Reverse on session load and `/api/project/import`.
    """
    legacy_proj = build_default_project()
    legacy_proj.operations_obverse = [
        op for op in legacy_proj.operations_obverse if op.strategy != StrategyType.CHAMFER_RIM
    ]
    legacy_proj.operations_reverse = [
        op for op in legacy_proj.operations_reverse if op.strategy != StrategyType.CHAMFER_RIM
    ]
    assert len(legacy_proj.operations_obverse) == 4
    assert len(legacy_proj.operations_reverse) == 4

    # 1. Session startup migration from persisted `project.json`
    mig_cache = tmp_path / "pre_chamfer_session"
    mig_cache.mkdir(parents=True, exist_ok=True)
    legacy_json_text = legacy_proj.model_dump_json(indent=2)
    (mig_cache / "project.json").write_text(legacy_json_text, encoding="utf-8")

    ws = WorkspaceSession(cache_dir=mig_cache, persist=True)
    try:
        for side_ops in (ws.project.operations_obverse, ws.project.operations_reverse):
            chamfer_ops = [o for o in side_ops if o.strategy == StrategyType.CHAMFER_RIM]
            assert len(chamfer_ops) == 1
            ch = chamfer_ops[0]
            assert ch.name == "Rim Chamfer"
            assert ch.enabled is False
            assert ch.tool_id == "t18_chamfer_010_90deg"
            assert ch.chamfer_inner is True
            assert ch.chamfer_outer is False
            assert ch.chamfer_width == pytest.approx(0.15)
            assert ch.chamfer_tip_offset == pytest.approx(0.08)
    finally:
        ws.machine.disconnect()

    # 2. `/api/project/import` migration for both `.coincam.json` and `.coincam.zip`
    client = TestClient(app)
    r_imp_json = client.post(
        "/api/project/import",
        files={"file": ("legacy_no_chamfer.coincam.json", legacy_json_text.encode("utf-8"), "application/json")},
    )
    assert r_imp_json.status_code == 200
    imp_j = r_imp_json.json()["project"]
    for key in ("operations_obverse", "operations_reverse"):
        ch_list = [o for o in imp_j[key] if o["strategy"] == "chamfer_rim"]
        assert len(ch_list) == 1
        assert ch_list[0]["name"] == "Rim Chamfer"
        assert ch_list[0]["enabled"] is False
        assert ch_list[0]["tool_id"] == "t18_chamfer_010_90deg"

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", legacy_json_text)
        zf.writestr("manifest.json", "{}")
    r_imp_zip = client.post(
        "/api/project/import",
        files={"file": ("legacy_no_chamfer.coincam.zip", zip_buf.getvalue(), "application/zip")},
    )
    assert r_imp_zip.status_code == 200
    imp_z = r_imp_zip.json()["project"]
    for key in ("operations_obverse", "operations_reverse"):
        ch_list = [o for o in imp_z[key] if o["strategy"] == "chamfer_rim"]
        assert len(ch_list) == 1
        assert ch_list[0]["name"] == "Rim Chamfer"
        assert ch_list[0]["enabled"] is False


def test_custom_tool_sequential_rename_and_property_persistence(isolated_workspace_cache: Path):
    """
    Verify sequential `POST /api/tools` updates for newly created/duplicated custom tools:
    1. Creating a custom tool (`category="engraving"`) persists to `tools_library.json` and `project.json`.
    2. Subsequently renaming the custom tool (even with `"Chamfer"` in its name) and updating its
       material preset (`rpm`) and geometry (`flutes`) persists BOTH the custom name AND updated
       properties without unexpectedly flipping explicit `category`, and survives a fresh
       `WorkspaceSession` reload.
    """
    client = TestClient(app)
    initial_tools = client.get("/api/tools").json()["tools"]
    assert len(initial_tools) == 20

    new_custom = {
        "id": "tool_custom_seq_vbit",
        "name": "Engraving V-Bit T21",
        "tool_number": 21,
        "tool_type": "v_engrave",
        "category": "engraving",
        "diameter": 3.175,
        "tip_diameter": 0.2,
        "included_angle_deg": 30.0,
        "flute_length": 8.0,
        "flutes": 1,
        "default_rpm": 12000,
        "default_feed_xy": 300.0,
        "default_feed_z": 100.0,
        "default_stepdown": 0.08,
        "default_stepover": 0.05,
        "material_presets": {
            "aluminum": {"rpm": 12000, "feed_xy": 345.0, "feed_z": 100.0, "stepdown": 0.10, "stepover": 0.05},
            "brass": {"rpm": 12000, "feed_xy": 300.0, "feed_z": 100.0, "stepdown": 0.08, "stepover": 0.05},
            "copper": {"rpm": 12000, "feed_xy": 270.0, "feed_z": 85.0, "stepdown": 0.07, "stepover": 0.05},
            "silver": {"rpm": 12000, "feed_xy": 300.0, "feed_z": 100.0, "stepdown": 0.08, "stepover": 0.05},
            "gold": {"rpm": 12000, "feed_xy": 300.0, "feed_z": 100.0, "stepdown": 0.08, "stepover": 0.05},
        },
    }

    # Step 1: Create custom tool
    r1 = client.post("/api/tools", json={"tools": [*initial_tools, new_custom]})
    assert r1.status_code == 200
    assert r1.json()["ok"] is True

    # Step 2: Rename custom tool + edit RPM & flutes in subsequent saves
    new_custom["name"] = "20° Relief Detailer (Chamfer-Safe)"
    r2 = client.post("/api/tools", json={"tools": [*initial_tools, new_custom]})
    assert r2.status_code == 200

    new_custom["flutes"] = 2
    new_custom["default_rpm"] = 11500
    new_custom["material_presets"]["brass"]["rpm"] = 11500
    r3 = client.post("/api/tools", json={"tools": [*initial_tools, new_custom]})
    assert r3.status_code == 200

    # Verify API state (`GET /api/tools` + `GET /api/project`)
    api_tools_by_id = {t["id"]: t for t in client.get("/api/tools").json()["tools"]}
    proj_tools_by_id = {t["id"]: t for t in client.get("/api/project").json()["tools"]}
    for mapping in (api_tools_by_id, proj_tools_by_id):
        saved = mapping["tool_custom_seq_vbit"]
        assert saved["name"] == "20° Relief Detailer (Chamfer-Safe)"
        assert saved["category"] == "engraving"
        assert saved["flutes"] == 2
        assert saved["default_rpm"] == 11500
        assert saved["material_presets"]["brass"]["rpm"] == 11500

    # Verify disk files (`tools_library.json` + `project.json`) and fresh WorkspaceSession reload
    lib_disk = json.loads((isolated_workspace_cache / "tools_library.json").read_text(encoding="utf-8"))
    proj_disk = json.loads((isolated_workspace_cache / "project.json").read_text(encoding="utf-8"))
    for disk_tools in (lib_disk["tools"], proj_disk["tools"]):
        by_id = {t["id"]: t for t in disk_tools}
        assert by_id["tool_custom_seq_vbit"]["name"] == "20° Relief Detailer (Chamfer-Safe)"
        assert by_id["tool_custom_seq_vbit"]["category"] == "engraving"
        assert by_id["tool_custom_seq_vbit"]["flutes"] == 2
        assert by_id["tool_custom_seq_vbit"]["material_presets"]["brass"]["rpm"] == 11500

    reloaded_ws = WorkspaceSession(cache_dir=isolated_workspace_cache, persist=True)
    try:
        reloaded_by_id = {t.id: t for t in reloaded_ws.project.tools}
        reloaded_tool = reloaded_by_id["tool_custom_seq_vbit"]
        assert reloaded_tool.name == "20° Relief Detailer (Chamfer-Safe)"
        assert reloaded_tool.category == ToolCategory.ENGRAVING
        assert reloaded_tool.flutes == 2
        assert reloaded_tool.default_rpm == 11500
        assert reloaded_tool.material_presets["brass"].rpm == 11500
    finally:
        reloaded_ws.machine.disconnect()


def _make_fast_test_project_for_probing() -> CoinProject:
    """Create a fast multi-tool project (T1 rough + T3 spiral finish) for G-code probing verification."""
    proj = build_default_project()
    proj.blank.diameter = 40.0
    proj.blank.rim_margin = 0.5
    proj.blank.grid_resolution = 0.12
    proj.obverse.add_coin_rim = True
    proj.obverse.rim_width = 1.6
    for op in proj.operations_obverse:
        op.enabled = op.strategy in (StrategyType.WATERLINE_ROUGH, StrategyType.SPIRAL_FINISH)
    return proj


def test_standalone_z_probe_gcode_sequence_and_disabled_default():
    """
    Verify:
    1. Disabled default (`z_probe_enabled=False`):
       - Backwards-compatible default config and legacy JSON deserialization without `z_probe_*` keys.
       - With `z_probe_enabled=False, mode=AutoLevelMode.NONE`, exported G-code emits zero `G38.2`,
         zero `G10 L20`, zero `M0`, and standard per-operation `T# M6`.
    2. Standalone Z-Height Probing (`z_probe_enabled=True, mode=AutoLevelMode.NONE`):
       - Emits `M5` + `T1 M6` tool calibration BEFORE `G38.2` probing.
       - Does NOT emit a duplicate `T1 M6` right after probing on Operation 1, while still emitting
         `T3 M6` when switching to Operation 2!
       - Emits two-stage fast + slow `G38.2` touch (`F100.0` -> `G91` / `G0 Z1.000` / `G38.2 Z-2.000 F25.0` -> `G90`),
         `G10 L20 P1 Z0.0000`, and both attach + detach `M0` safety pauses strictly BEFORE `M3` spindle start!
       - Respects `z_probe_pause_prompt=False` by omitting `M0` pauses while retaining two-touch probing.
    """
    assert AutoLevelConfig().z_probe_enabled is False
    legacy_al = AutoLevelConfig.model_validate({"mode": "none", "edge_margin": 1.5})
    assert legacy_al.z_probe_enabled is False
    assert legacy_al.z_probe_location == "center"
    assert legacy_al.z_probe_offset == pytest.approx(0.0)

    client = TestClient(app)
    proj = _make_fast_test_project_for_probing()

    # Generate multi-tool toolpaths once (Op 1 = T1 roughing, Op 2 = T3 spiral finish)
    r_gen = client.post("/api/generate-toolpaths", json={"project": proj.model_dump(), "side": "obverse"})
    assert r_gen.status_code == 200, r_gen.text
    op_results = server_mod.SESSION.cached_results["obverse"]
    assert len(op_results) == 2

    # --- A. Disabled Default (`z_probe_enabled=False, mode=AutoLevelMode.NONE`) ---
    proj.autolevel.z_probe_enabled = False
    proj.autolevel.mode = AutoLevelMode.NONE
    disabled_files = export_side_gcode(proj, "obverse", op_results)
    assert len(disabled_files) == 1
    nc_off = disabled_files[0].content
    assert "G38.2" not in nc_off
    assert "G10 L20" not in nc_off
    assert not any(ln.strip() == "M0" for ln in nc_off.splitlines())
    assert disabled_files[0].auto_level_summary == "Auto-leveling disabled (flat nominal Z)"
    assert sum(1 for ln in nc_off.splitlines() if ln.startswith("T1 M6")) == 1
    assert sum(1 for ln in nc_off.splitlines() if ln.startswith("T3 M6")) == 1

    # --- B. Standalone Z-Height Probing (`z_probe_enabled=True, mode=AutoLevelMode.NONE`) ---
    proj.autolevel.z_probe_enabled = True
    proj.autolevel.z_probe_location = "center"
    proj.autolevel.z_probe_offset = 0.0
    proj.autolevel.z_probe_fast_feed = 110.0
    proj.autolevel.z_probe_slow_feed = 20.0
    proj.autolevel.z_probe_pause_prompt = True
    proj.autolevel.mode = AutoLevelMode.NONE

    r_exp = client.post("/api/export-gcode", json={"project": proj.model_dump(), "side": "obverse"})
    assert r_exp.status_code == 200, r_exp.text
    exp_json = r_exp.json()
    assert "Z-Zero Probe @ X0.00 Y0.00" in exp_json["auto_level_summary"]
    assert "Auto-leveling disabled" in exp_json["auto_level_summary"]

    nc = exp_json["files"][0]["content"]
    lines = nc.splitlines()
    assert "G32 " not in nc

    # Exact 1x T1 M6 (before probing — NOT duplicated in Op 1!) and 1x T3 M6 (in Op 2)
    t1_indices = [i for i, ln in enumerate(lines) if ln.startswith("T1 M6")]
    t3_indices = [i for i, ln in enumerate(lines) if ln.startswith("T3 M6")]
    assert len(t1_indices) == 1, f"Expected exactly one T1 M6 (no duplicate in Op 1), got lines {t1_indices}"
    assert len(t3_indices) == 1

    idx_t1 = t1_indices[0]
    idx_xy = next(i for i, ln in enumerate(lines) if ln == "G0 X0.0000 Y0.0000")
    m0_attach_indices = [
        i for i, ln in enumerate(lines) if ln.strip() == "M0" and i > 0 and "Attach" in lines[i - 1]
    ]
    m0_detach_indices = [
        i for i, ln in enumerate(lines) if ln.strip() == "M0" and i > 0 and "Detach" in lines[i - 1]
    ]
    g38_fast_indices = [i for i, ln in enumerate(lines) if ln.startswith("G38.2 Z-3.000 F110.0")]
    idx_g91 = next(i for i, ln in enumerate(lines) if ln.startswith("G91"))
    idx_retract_1mm = next(i for i, ln in enumerate(lines) if ln == "G0 Z1.000")
    g38_slow_indices = [i for i, ln in enumerate(lines) if ln.startswith("G38.2 Z-2.000 F20.0")]
    idx_g90_restore = next(i for i, ln in enumerate(lines) if i > idx_g91 and ln.startswith("G90"))
    idx_g10 = next(i for i, ln in enumerate(lines) if ln.startswith("G10 L20 P1 Z0.0000"))
    idx_first_m3 = next(i for i, ln in enumerate(lines) if " M3 " in ln or ln.endswith(" M3"))

    assert len(m0_attach_indices) == 1
    assert len(m0_detach_indices) == 1
    assert len(g38_fast_indices) == 1
    assert len(g38_slow_indices) == 1

    # Strict chronological ordering:
    # T1 M6 -> G0 X0 Y0 -> M0 Attach -> Fast G38.2 -> G91 -> G0 Z1 -> Slow G38.2 -> G90 -> G10 L20 -> M0 Detach -> S... M3 -> T3 M6
    assert (
        idx_t1
        < idx_xy
        < m0_attach_indices[0]
        < g38_fast_indices[0]
        < idx_g91
        < idx_retract_1mm
        < g38_slow_indices[0]
        < idx_g90_restore
        < idx_g10
        < m0_detach_indices[0]
        < idx_first_m3
        < t3_indices[0]
    )

    # Also check `z_probe_pause_prompt=False` omits M0 pauses cleanly
    proj.autolevel.z_probe_pause_prompt = False
    no_pause_nc = export_side_gcode(proj, "obverse", op_results)[0].content
    assert not any(ln.strip() == "M0" for ln in no_pause_nc.splitlines())
    assert "G38.2 Z-3.000 F110.0" in no_pause_nc
    assert "G10 L20 P1 Z0.0000" in no_pause_nc


def test_z_probe_target_locations_puck_offset_and_preview_api():
    """
    Verify Z-Probe Target Locations (`center`, `rim`, `custom`), puck thickness offset (`G10 L20`),
    and `/api/autolevel/preview` JSON contract:
    - `center` -> `(0.0, 0.0)` (`G0 X0.0000 Y0.0000`).
    - `rim` -> mid-rim along `+X` (`r_cut - 0.5 * rim_width`, strictly `< r_blank`, including outer-edge safety clamp).
    - `custom` -> exact `(z_probe_x, z_probe_y)` inside blank, and radially clamped strictly `< r_blank` if outside.
    - Non-zero `z_probe_offset` (e.g. `15.0` mm puck) -> `G10 L20 P1 Z15.0000` and safe retract `>= 18.0` mm.
    """
    blank = BlankSetup(diameter=40.0, thickness=3.0, rim_margin=0.5, safe_z=5.0)
    r_blank = 0.5 * blank.diameter  # 20.0 mm
    r_cut = r_blank - blank.rim_margin  # 19.5 mm
    side_setup = SideReliefSetup(add_coin_rim=True, rim_width=1.6)

    # 1. Center -> X0.0000 Y0.0000
    cfg_center = AutoLevelConfig(mode=AutoLevelMode.NONE, z_probe_enabled=True, z_probe_location="center")
    assert compute_z_probe_xy(blank, side_setup, cfg_center) == (pytest.approx(0.0), pytest.approx(0.0))
    center_lines, _ = build_z_probe_gcode_lines(blank, side_setup, cfg_center)
    assert "G0 X0.0000 Y0.0000" in center_lines

    # 2. Rim -> r_cut - 0.5 * rim_width = 19.5 - 0.8 = 18.7 mm on +X, strictly inside r_blank (20.0 mm)
    cfg_rim = AutoLevelConfig(mode=AutoLevelMode.NONE, z_probe_enabled=True, z_probe_location="rim")
    rx, ry = compute_z_probe_xy(blank, side_setup, cfg_rim)
    assert rx == pytest.approx(r_cut - 0.5 * side_setup.rim_width)  # 18.7000
    assert ry == pytest.approx(0.0)
    assert 0.0 < rx < r_blank
    rim_lines, _ = build_z_probe_gcode_lines(blank, side_setup, cfg_rim)
    assert f"G0 X{rx:.4f} Y0.0000" in rim_lines

    # Rim outer-edge safety clamp when rim_margin=0 and ultra-narrow rim_width=0.2mm: still strictly inside r_blank!
    zero_margin_blank = BlankSetup(diameter=40.0, rim_margin=0.0)
    thin_rim_setup = SideReliefSetup(add_coin_rim=True, rim_width=0.2)
    rx_clamped, ry_clamped = compute_z_probe_xy(zero_margin_blank, thin_rim_setup, cfg_rim)
    assert rx_clamped <= r_blank - 0.4 + 1e-6
    assert rx_clamped < r_blank
    assert ry_clamped == pytest.approx(0.0)

    # 3. Custom XY + 15.0 mm Puck Offset
    cfg_custom_puck = AutoLevelConfig(
        mode=AutoLevelMode.NONE,
        z_probe_enabled=True,
        z_probe_location="custom",
        z_probe_x=-6.25,
        z_probe_y=4.50,
        z_probe_offset=15.0,
        probe_clearance_z=3.0,
    )
    cx, cy = compute_z_probe_xy(blank, side_setup, cfg_custom_puck)
    assert (cx, cy) == (pytest.approx(-6.25), pytest.approx(4.50))
    puck_lines, puck_summary = build_z_probe_gcode_lines(blank, side_setup, cfg_custom_puck)
    assert "G0 X-6.2500 Y4.5000" in puck_lines
    assert any(ln.startswith("G10 L20 P1 Z15.0000") for ln in puck_lines)
    assert "G0 Z18.000" in puck_lines  # max(safe_z=5.0, clearance_z=3.0 + offset=15.0) = 18.0mm
    assert "15.00mm" in puck_summary

    # Out-of-bounds custom XY clamps radially strictly inside r_blank
    cfg_outside = cfg_custom_puck.model_copy(update={"z_probe_x": 30.0, "z_probe_y": 40.0})
    ox, oy = compute_z_probe_xy(blank, side_setup, cfg_outside)
    assert math.hypot(ox, oy) == pytest.approx(r_blank - 0.3, abs=1e-3)
    assert math.hypot(ox, oy) < r_blank

    # 4. Verify `POST /api/autolevel/preview` returns matching `z_probe` contract
    client = TestClient(app)
    r_prev_rim = client.post(
        "/api/autolevel/preview",
        json={
            "blank": blank.model_dump(),
            "autolevel": cfg_rim.model_dump(),
            "side": "obverse",
            "side_setup": side_setup.model_dump(),
        },
    )
    assert r_prev_rim.status_code == 200, r_prev_rim.text
    zp_rim = r_prev_rim.json()["z_probe"]
    assert zp_rim["enabled"] is True
    assert zp_rim["location"] == "rim"
    assert zp_rim["x"] == pytest.approx(18.7)
    assert zp_rim["y"] == pytest.approx(0.0)
    assert zp_rim["offset"] == pytest.approx(0.0)
    assert "G38.2" in zp_rim["command_preview"] and "G10 L20 P1 Z0.000" in zp_rim["command_preview"]

    r_prev_puck = client.post(
        "/api/autolevel/preview",
        json={
            "blank": blank.model_dump(),
            "autolevel": cfg_custom_puck.model_dump(),
            "side": "obverse",
            "side_setup": side_setup.model_dump(),
        },
    )
    assert r_prev_puck.status_code == 200
    zp_puck = r_prev_puck.json()["z_probe"]
    assert zp_puck["location"] == "custom"
    assert (zp_puck["x"], zp_puck["y"]) == (pytest.approx(-6.25), pytest.approx(4.50))
    assert zp_puck["offset"] == pytest.approx(15.0)
    assert "Z15.000" in zp_puck["command_preview"]


def test_z_probe_combined_with_inscribed_g32_and_separate_files():
    """
    Verify:
    1. Combined `z_probe_enabled=True` + `AutoLevelMode.INSCRIBED_G32` (`m6_combined`):
       - `T1 M6` calibrates Tool 1 first (no duplicate `T1 M6` in Op 1).
       - `M0` attach prompt -> two-stage `G38.2` -> `G10 L20 P1` sets `Z=0` first.
       - `G32 R1 ...` runs next WITHOUT forcing an intermediate detach/re-attach `M0` in between!
       - Detach-probe `M0` prompt appears AFTER `G32` finishes and strictly BEFORE `M3` spindle start!
    2. `tool_change_mode="separate_files"` (both with `INSCRIBED_G32` and standalone `NONE`):
       - File #1 includes `T1 M6` + `Z=0` probing (and `G32` when enabled) without duplicate `T1 M6`.
       - File #2+ retains the probed `G54` Z0 (and `G32` mesh) WITHOUT re-probing (`G38.2`, `G10 L20`,
         `G32`, or `M0` absent from File #2+) over an already-machined coin center, while calibrating `T3 M6`.
    """
    client = TestClient(app)
    proj = _make_fast_test_project_for_probing()
    assert client.post("/api/generate-toolpaths", json={"project": proj.model_dump(), "side": "obverse"}).status_code == 200
    op_results = server_mod.SESSION.cached_results["obverse"]
    assert len(op_results) == 2

    # --- 1. Combined `z_probe_enabled=True` + `INSCRIBED_G32` (`m6_combined`) ---
    proj.autolevel.z_probe_enabled = True
    proj.autolevel.z_probe_location = "rim"
    proj.autolevel.z_probe_offset = 0.0
    proj.autolevel.z_probe_pause_prompt = True
    proj.autolevel.mode = AutoLevelMode.INSCRIBED_G32
    proj.post.tool_change_mode = "m6_combined"

    combined_files = export_side_gcode(proj, "obverse", op_results)
    assert len(combined_files) == 1
    comb_lines = combined_files[0].content.splitlines()
    assert "Z-Zero Probe @ X18.70 Y0.00" in combined_files[0].auto_level_summary
    assert "Inscribed-Square Firmware G32" in combined_files[0].auto_level_summary

    t1_idxs = [i for i, ln in enumerate(comb_lines) if ln.startswith("T1 M6")]
    assert len(t1_idxs) == 1, "Op 1 must not emit a duplicate T1 M6 after Z-probe + G32!"

    idx_t1 = t1_idxs[0]
    m0_all = [i for i, ln in enumerate(comb_lines) if ln.strip() == "M0"]
    assert len(m0_all) == 2, f"Expected exactly 2 M0 pauses (1 attach before G38.2, 1 detach after G32), got {len(m0_all)}"
    idx_m0_attach, idx_m0_detach = m0_all
    assert idx_m0_attach > 0 and "Attach" in comb_lines[idx_m0_attach - 1]
    assert idx_m0_detach > 0 and "Detach" in comb_lines[idx_m0_detach - 1]

    idx_g38_fast = next(i for i, ln in enumerate(comb_lines) if ln.startswith("G38.2 Z-3.000"))
    idx_g38_slow = next(i for i, ln in enumerate(comb_lines) if ln.startswith("G38.2 Z-2.000"))
    idx_g10 = next(i for i, ln in enumerate(comb_lines) if ln.startswith("G10 L20 P1 Z0.0000"))
    idx_g32 = next(i for i, ln in enumerate(comb_lines) if ln.startswith("G32 R1 "))
    idx_m3 = next(i for i, ln in enumerate(comb_lines) if " M3 " in ln or ln.endswith(" M3"))

    assert idx_t1 < idx_m0_attach < idx_g38_fast < idx_g38_slow < idx_g10 < idx_g32 < idx_m0_detach < idx_m3

    # --- 2. `separate_files` mode (with `z_probe_enabled=True` + `INSCRIBED_G32` and with `NONE`) ---
    for al_mode in (AutoLevelMode.INSCRIBED_G32, AutoLevelMode.NONE):
        proj.autolevel.mode = al_mode
        proj.autolevel.z_probe_location = "center"
        proj.post.tool_change_mode = "separate_files"

        sep_files = export_side_gcode(proj, "obverse", op_results)
        assert len(sep_files) == 2

        f1_lines = sep_files[0].content.splitlines()
        f2_lines = sep_files[1].content.splitlines()

        # File #1 calibrates T1 once, probes Z=0 (and runs G32 if INSCRIBED_G32), then starts cutting
        assert sum(1 for ln in f1_lines if ln.startswith("T1 M6")) == 1
        assert any(ln.startswith("G38.2 ") for ln in f1_lines)
        assert any(ln.startswith("G10 L20 P1 ") for ln in f1_lines)
        if al_mode == AutoLevelMode.INSCRIBED_G32:
            assert any(ln.startswith("G32 R1 ") for ln in f1_lines)

        # File #2 calibrates T3 M6, retains G54 Z=0, and NEVER re-probes over machined coin stock!
        assert "; Retaining probed G54 Z=0 origin from Operation 1" in f2_lines
        assert sum(1 for ln in f2_lines if ln.startswith("T3 M6")) == 1
        assert not any(ln.startswith("G38.2") for ln in f2_lines)
        assert not any(ln.startswith("G10 L20") for ln in f2_lines)
        assert not any(ln.startswith("G32 ") for ln in f2_lines)
        assert not any(ln.strip() == "M0" for ln in f2_lines)


def test_sync_operations_default_and_clone_operations_for_side_both_sides():
    """
    Verify:
    1. `CoinProject().sync_operations` and `build_default_project().sync_operations` default to `True`,
       and `GET /api/project` exposes `sync_operations: True` with matching `obv_*` / `rev_*` operations.
    2. `clone_operations_for_side` deep-clones every `OperationParams` field (including `chamfer_*`,
       speeds/feeds, strategy, stock-to-leave, rest flags, and order) with distinct `obv_*` vs `rev_*`
       IDs (deduplicating repeated base IDs) and respects per-side `face_depth` on `FACE_TOP` when
       `sync_common_relief=False`.
    3. Toolpath generation (`/api/generate-toolpaths`) succeeds independently on both Obverse and Reverse
       using cloned operations without `op_id` collisions.
    """
    assert CoinProject().sync_operations is True
    default_proj = build_default_project()
    assert default_proj.sync_operations is True

    client = TestClient(app)
    api_proj = client.get("/api/project").json()
    assert api_proj["sync_operations"] is True
    assert [
        {k: v for k, v in op.items() if k != "id"} for op in api_proj["operations_obverse"]
    ] == [
        {k: v for k, v in op.items() if k != "id"} for op in api_proj["operations_reverse"]
    ]

    custom_source_ops = [
        OperationParams(
            id="rev_op0_face",
            name="0. Custom Skim Pass",
            enabled=True,
            tool_id="t1_flat_3175",
            strategy=StrategyType.FACE_TOP,
            stepover=1.45,
            max_stepdown=0.18,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=False,
            skip_finished_areas=False,
            rest_threshold=0.015,
            raster_angle_deg=15.0,
            spiral_outside_in=False,
            rpm=11500,
            feed_xy=420.0,
            feed_z=140.0,
        ),
        OperationParams(
            id="obv_op1_rough",
            name="1. Heavy Brass Rough",
            enabled=True,
            tool_id="t1_flat_3175",
            strategy=StrategyType.WATERLINE_ROUGH,
            stepover=1.10,
            max_stepdown=0.22,
            stock_to_leave_z=0.06,
            stock_to_leave_xy=0.06,
            rest_machining=True,
            smart_multi_depth=False,
            skip_finished_areas=False,
            rest_threshold=0.025,
            raster_angle_deg=0.0,
            spiral_outside_in=True,
            rpm=11800,
            feed_xy=360.0,
            feed_z=110.0,
        ),
        OperationParams(
            id="op_finish_custom",
            name="2. Fine Spiral Finish",
            enabled=True,
            tool_id="t3_ball_100",
            strategy=StrategyType.SPIRAL_FINISH,
            stepover=0.16,
            max_stepdown=0.14,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=False,
            rest_threshold=0.018,
            raster_angle_deg=45.0,
            spiral_outside_in=True,
            rpm=12000,
            feed_xy=480.0,
            feed_z=180.0,
        ),
        # Duplicate base ID ("op_finish_custom") to verify per-side ID deduplication
        OperationParams(
            id="rev_op_finish_custom",
            name="3. Selective Micro Detail",
            enabled=False,
            tool_id="t5_vbit_020_30deg",
            strategy=StrategyType.REST_DETAIL,
            stepover=0.06,
            max_stepdown=0.07,
            stock_to_leave_z=0.0,
            stock_to_leave_xy=0.0,
            rest_machining=True,
            smart_multi_depth=True,
            skip_finished_areas=True,
            rest_threshold=0.012,
            raster_angle_deg=30.0,
            spiral_outside_in=False,
            rpm=12000,
            feed_xy=285.0,
            feed_z=95.0,
        ),
        OperationParams(
            id="obv_op_chamfer_rim",
            name="4. Custom Dual Rim Chamfer",
            enabled=True,
            tool_id="t18_chamfer_010_90deg",
            strategy=StrategyType.CHAMFER_RIM,
            stepover=0.07,
            max_stepdown=0.09,
            stock_to_leave_z=0.01,
            stock_to_leave_xy=0.01,
            rest_machining=True,
            smart_multi_depth=False,
            skip_finished_areas=False,
            rest_threshold=0.02,
            chamfer_inner=True,
            chamfer_outer=True,
            chamfer_width=0.22,
            chamfer_tip_offset=0.11,
            rpm=11200,
            feed_xy=460.0,
            feed_z=175.0,
        ),
    ]

    obv_cloned = clone_operations_for_side(custom_source_ops, "obverse")
    rev_cloned = clone_operations_for_side(custom_source_ops, "reverse")

    obv_ids = [op.id for op in obv_cloned]
    rev_ids = [op.id for op in rev_cloned]
    assert all(i.startswith("obv_") for i in obv_ids)
    assert all(i.startswith("rev_") for i in rev_ids)
    assert len(set(obv_ids)) == len(custom_source_ops)
    assert len(set(rev_ids)) == len(custom_source_ops)
    assert set(obv_ids).isdisjoint(set(rev_ids))

    # Every non-ID field (including chamfer_*, speeds/feeds, strategy, order) matches exactly
    expected_dump = [op.model_dump(exclude={"id"}) for op in custom_source_ops]
    assert [op.model_dump(exclude={"id"}) for op in obv_cloned] == expected_dump
    assert [op.model_dump(exclude={"id"}) for op in rev_cloned] == expected_dump

    # Deep-clone isolation check
    obv_cloned[0].name = "Mutated Obverse Copy"
    obv_cloned[-1].chamfer_width = 0.99
    assert custom_source_ops[0].name == "0. Custom Skim Pass"
    assert rev_cloned[0].name == "0. Custom Skim Pass"
    assert custom_source_ops[-1].chamfer_width == pytest.approx(0.22)
    assert rev_cloned[-1].chamfer_width == pytest.approx(0.22)

    # Edge case: when `sync_common_relief=False`, FACE_TOP enabled follows target_setup.face_depth > 1e-4
    unlinked_rev_no_face = SideReliefSetup(face_depth=0.0)
    unlinked_rev_with_face = SideReliefSetup(face_depth=0.15)
    rev_no_face_ops = clone_operations_for_side(
        custom_source_ops, "reverse", target_setup=unlinked_rev_no_face, sync_common_relief=False
    )
    assert rev_no_face_ops[0].enabled is False
    rev_with_face_ops = clone_operations_for_side(
        rev_no_face_ops, "reverse", target_setup=unlinked_rev_with_face, sync_common_relief=False
    )
    assert rev_with_face_ops[0].enabled is True

    # Verify independent toolpath generation on BOTH Obverse and Reverse
    proj = build_default_project()
    proj.sync_operations = True
    proj.blank.diameter = 32.0
    proj.blank.rim_margin = 0.0
    proj.blank.grid_resolution = 0.14
    proj.obverse.face_depth = 0.15
    proj.reverse.face_depth = 0.15
    proj.operations_obverse = clone_operations_for_side(custom_source_ops, "obverse")
    proj.operations_reverse = clone_operations_for_side(custom_source_ops, "reverse")

    r_obv = client.post("/api/generate-toolpaths", json={"project": proj.model_dump(), "side": "obverse"})
    assert r_obv.status_code == 200, r_obv.text
    obv_gen = r_obv.json()
    assert len(obv_gen["operations"]) == 4  # 4 enabled passes (FACE_TOP, ROUGH, SPIRAL, CHAMFER_RIM)
    assert all(o["op_id"].startswith("obv_") for o in obv_gen["operations"])

    r_rev = client.post("/api/generate-toolpaths", json={"project": proj.model_dump(), "side": "reverse"})
    assert r_rev.status_code == 200, r_rev.text
    rev_gen = r_rev.json()
    assert len(rev_gen["operations"]) == 4
    assert all(o["op_id"].startswith("rev_") for o in rev_gen["operations"])

    # Both sides stay independently cached with distinct op_ids
    assert [r.op_id for r in server_mod.SESSION.cached_results["obverse"]] == [
        o["op_id"] for o in obv_gen["operations"]
    ]
    assert [r.op_id for r in server_mod.SESSION.cached_results["reverse"]] == [
        o["op_id"] for o in rev_gen["operations"]
    ]


def test_legacy_project_sync_operations_migration_persisted_json_and_zip(
    isolated_workspace_cache: Path,
):
    """
    Verify legacy project migration when `"sync_operations"` is absent in raw JSON:
    1. Legacy project with customized Obverse ops and untouched default Reverse ops upgrades with
       `sync_operations=True` and mirrors Obverse ops onto Reverse (with `rev_*` IDs) across:
       - Persisted `project.json` startup (`WorkspaceSession`),
       - `POST /api/project/import` (`.coincam.json`), and
       - `POST /api/project/import` (`.coincam.zip`).
    2. Legacy project where BOTH Obverse and Reverse have distinct custom edits upgrades with
       `sync_operations=False` and preserves 100% of Reverse's custom operations without data loss.
    3. Projects that already explicitly store `"sync_operations": false` retain `False` even when
       Obverse and Reverse operations happen to match.
    """
    client = TestClient(app)

    # --- Case 1: Customized Obverse + Untouched Default Reverse -> `sync_operations=True` & mirrored ---
    legacy_obv_custom = build_default_project().model_dump()
    legacy_obv_custom.pop("sync_operations", None)
    assert "sync_operations" not in legacy_obv_custom

    # Customize Obverse operations (custom names, stepover, RPM/feeds, enabled chamfer + extra pass)
    legacy_obv_custom["operations_obverse"][1]["name"] = "1. Custom Brass Roughing"
    legacy_obv_custom["operations_obverse"][1]["stepover"] = 0.92
    legacy_obv_custom["operations_obverse"][1]["rpm"] = 11400
    legacy_obv_custom["operations_obverse"][2]["stepover"] = 0.11
    legacy_obv_custom["operations_obverse"][2]["feed_xy"] = 445.0
    legacy_obv_custom["operations_obverse"][-1]["enabled"] = True
    legacy_obv_custom["operations_obverse"][-1]["chamfer_inner"] = True
    legacy_obv_custom["operations_obverse"][-1]["chamfer_outer"] = True
    legacy_obv_custom["operations_obverse"][-1]["chamfer_width"] = 0.24
    legacy_obv_custom["operations_obverse"][-1]["chamfer_tip_offset"] = 0.10
    legacy_obv_custom["operations_obverse"].append(
        {
            "id": "obv_op_extra_polish",
            "name": "6. Extra Fine Engraving Pass",
            "enabled": True,
            "tool_id": "t14_vbit_010_60deg",
            "strategy": "rest_detail",
            "stepover": 0.04,
            "max_stepdown": 0.06,
            "stock_to_leave_z": 0.0,
            "stock_to_leave_xy": 0.0,
            "rest_machining": True,
            "smart_multi_depth": True,
            "skip_finished_areas": True,
            "rest_threshold": 0.015,
            "raster_angle_deg": 0.0,
            "spiral_outside_in": False,
            "chamfer_inner": True,
            "chamfer_outer": False,
            "chamfer_width": 0.15,
            "chamfer_tip_offset": 0.08,
            "rpm": 12000,
            "feed_xy": 260.0,
            "feed_z": 80.0,
        }
    )
    # Leave `operations_reverse` as untouched defaults (even pre-chamfer 4-op legacy defaults!)
    legacy_obv_custom["operations_reverse"] = [
        op for op in legacy_obv_custom["operations_reverse"] if op["strategy"] != "chamfer_rim"
    ]
    legacy_case1_json = json.dumps(legacy_obv_custom, indent=2)

    # 1a. Persisted `project.json` startup migration
    case1_cache = isolated_workspace_cache / "legacy_case1"
    case1_cache.mkdir(parents=True, exist_ok=True)
    (case1_cache / "project.json").write_text(legacy_case1_json, encoding="utf-8")
    ws1 = WorkspaceSession(cache_dir=case1_cache, persist=True)
    try:
        assert ws1.project.sync_operations is True
        assert len(ws1.project.operations_obverse) == 6
        assert len(ws1.project.operations_reverse) == 6
        assert all(op.id.startswith("obv_") for op in ws1.project.operations_obverse)
        assert all(op.id.startswith("rev_") for op in ws1.project.operations_reverse)
        assert [op.model_dump(exclude={"id"}) for op in ws1.project.operations_reverse] == [
            op.model_dump(exclude={"id"}) for op in ws1.project.operations_obverse
        ]
        assert ws1.project.operations_reverse[1].name == "1. Custom Brass Roughing"
        assert ws1.project.operations_reverse[-2].chamfer_width == pytest.approx(0.24)
        assert ws1.project.operations_reverse[-2].chamfer_outer is True
        assert ws1.project.operations_reverse[-1].name == "6. Extra Fine Engraving Pass"
        persisted_disk_1 = json.loads((case1_cache / "project.json").read_text(encoding="utf-8"))
        assert persisted_disk_1["sync_operations"] is True
    finally:
        ws1.machine.disconnect()

    # 1b. `/api/project/import` for `.coincam.json` and `.coincam.zip`
    r_imp1_json = client.post(
        "/api/project/import",
        files={"file": ("legacy_obv_edited.coincam.json", legacy_case1_json.encode("utf-8"), "application/json")},
    )
    assert r_imp1_json.status_code == 200
    p_imp1_json = r_imp1_json.json()["project"]
    assert p_imp1_json["sync_operations"] is True
    assert len(p_imp1_json["operations_reverse"]) == 6
    assert [
        {k: v for k, v in op.items() if k != "id"} for op in p_imp1_json["operations_reverse"]
    ] == [
        {k: v for k, v in op.items() if k != "id"} for op in p_imp1_json["operations_obverse"]
    ]

    zip_buf1 = io.BytesIO()
    with zipfile.ZipFile(zip_buf1, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", legacy_case1_json)
        zf.writestr("manifest.json", "{}")
    r_imp1_zip = client.post(
        "/api/project/import",
        files={"file": ("legacy_obv_edited.coincam.zip", zip_buf1.getvalue(), "application/zip")},
    )
    assert r_imp1_zip.status_code == 200
    p_imp1_zip = r_imp1_zip.json()["project"]
    assert p_imp1_zip["sync_operations"] is True
    assert p_imp1_zip["operations_reverse"][-1]["name"] == "6. Extra Fine Engraving Pass"

    # --- Case 2: BOTH Obverse and Reverse have distinct custom edits -> `sync_operations=False` ---
    legacy_both_custom = build_default_project().model_dump()
    legacy_both_custom.pop("sync_operations", None)
    legacy_both_custom["operations_obverse"][1]["name"] = "Obverse Heavy Rough"
    legacy_both_custom["operations_obverse"][1]["stepover"] = 0.88

    legacy_both_custom["operations_reverse"][1]["name"] = "Reverse Delicate Rough"
    legacy_both_custom["operations_reverse"][1]["stepover"] = 0.65
    legacy_both_custom["operations_reverse"][2]["name"] = "Reverse Ultra-Smooth Spiral"
    legacy_both_custom["operations_reverse"][2]["stepover"] = 0.08
    legacy_both_custom["operations_reverse"][2]["rpm"] = 10500
    legacy_both_custom["operations_reverse"][-1]["enabled"] = True
    legacy_both_custom["operations_reverse"][-1]["chamfer_width"] = 0.29
    legacy_case2_json = json.dumps(legacy_both_custom, indent=2)

    # 2a. Persisted `project.json` startup preserves `sync_operations=False` and Reverse edits
    case2_cache = isolated_workspace_cache / "legacy_case2"
    case2_cache.mkdir(parents=True, exist_ok=True)
    (case2_cache / "project.json").write_text(legacy_case2_json, encoding="utf-8")
    ws2 = WorkspaceSession(cache_dir=case2_cache, persist=True)
    try:
        assert ws2.project.sync_operations is False
        assert ws2.project.operations_obverse[1].name == "Obverse Heavy Rough"
        assert ws2.project.operations_obverse[1].stepover == pytest.approx(0.88)
        assert ws2.project.operations_reverse[1].name == "Reverse Delicate Rough"
        assert ws2.project.operations_reverse[1].stepover == pytest.approx(0.65)
        assert ws2.project.operations_reverse[2].name == "Reverse Ultra-Smooth Spiral"
        assert ws2.project.operations_reverse[2].stepover == pytest.approx(0.08)
        assert ws2.project.operations_reverse[2].rpm == 10500
        assert ws2.project.operations_reverse[-1].chamfer_width == pytest.approx(0.29)
    finally:
        ws2.machine.disconnect()

    # 2b. `/api/project/import` for `.coincam.json` and `.coincam.zip` preserves `sync_operations=False`
    r_imp2_json = client.post(
        "/api/project/import",
        files={"file": ("legacy_both_edited.coincam.json", legacy_case2_json.encode("utf-8"), "application/json")},
    )
    assert r_imp2_json.status_code == 200
    p_imp2_json = r_imp2_json.json()["project"]
    assert p_imp2_json["sync_operations"] is False
    assert p_imp2_json["operations_obverse"][1]["name"] == "Obverse Heavy Rough"
    assert p_imp2_json["operations_reverse"][1]["name"] == "Reverse Delicate Rough"
    assert p_imp2_json["operations_reverse"][2]["stepover"] == pytest.approx(0.08)
    assert p_imp2_json["operations_reverse"][-1]["chamfer_width"] == pytest.approx(0.29)

    zip_buf2 = io.BytesIO()
    with zipfile.ZipFile(zip_buf2, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", legacy_case2_json)
        zf.writestr("manifest.json", "{}")
    r_imp2_zip = client.post(
        "/api/project/import",
        files={"file": ("legacy_both_edited.coincam.zip", zip_buf2.getvalue(), "application/zip")},
    )
    assert r_imp2_zip.status_code == 200
    p_imp2_zip = r_imp2_zip.json()["project"]
    assert p_imp2_zip["sync_operations"] is False
    assert p_imp2_zip["operations_reverse"][2]["name"] == "Reverse Ultra-Smooth Spiral"

    # --- Case 3: Explicit `"sync_operations": false` in saved JSON stays `False` ---
    explicit_unlinked = build_default_project().model_dump()
    explicit_unlinked["sync_operations"] = False
    r_imp3 = client.post(
        "/api/project/import",
        files={
            "file": (
                "explicit_unlinked.coincam.json",
                json.dumps(explicit_unlinked).encode("utf-8"),
                "application/json",
            )
        },
    )
    assert r_imp3.status_code == 200
    assert r_imp3.json()["project"]["sync_operations"] is False


def test_incremental_prefix_cached_toolpaths_project_post_and_single_op_regen():
    """
    Verify Phase 2 incremental prefix-cached toolpath generation:
    1. Initial 4-op generation computes `[op0, op1, op2, op3]` (`reused_op_ids == []`).
    2. `POST /api/project` and `POST /api/tools` (including display-only `op.name` / `tool.name` edits)
       preserve the in-memory prefix cache (`reused_op_ids == [op0, op1, op2, op3]`, `computed_op_ids == []`)
       while updating cached `stats.operation_name` / `stats.tool_name` in-place.
    3. Editing op #3 (`op2`, index 2) + `POST /api/project` beforehand reuses `[op0, op1]` and
       recomputes only `[op2, op3]`, yielding bit-for-bit identical `stock_after` arrays to a
       `force_regenerate=True` scratch run (`reused_op_ids == []`).
    4. Single-op regenerate (`up_to_op_id=op2, force_target_op=True`):
       - Reuses clean upstream `[op0, op1]` (or recomputes dirty upstream prerequisites if edited),
       - Forces `op2` to regenerate,
       - Leaves downstream `[op3]` in `stale_op_ids`, and
       - Subsequent `POST /api/export-gcode` automatically reuses `[op0, op1, op2]` and finishes `op3`
         so exported G-code includes all 4 enabled passes!
    5. External environment changes (`blank.diameter`, `side_setup.relief_depth`) invalidate `env_sig`
       and recompute all enabled passes.
    """
    client = TestClient(app)
    proj = client.get("/api/project").json()
    proj["blank"]["diameter"] = 30.0
    proj["blank"]["rim_margin"] = 0.0
    proj["blank"]["grid_resolution"] = 0.12
    proj["obverse"]["face_depth"] = 0.15
    proj["reverse"]["face_depth"] = 0.15
    proj["operations_obverse"][0]["enabled"] = True  # 0. Face Blank Top
    proj["operations_obverse"][1]["finish_unreachable_regions"] = False
    proj["operations_reverse"][0]["enabled"] = True

    enabled_ids = [o["id"] for o in proj["operations_obverse"] if o["enabled"]]
    assert len(enabled_ids) == 4
    op0, op1, op2, op3 = enabled_ids

    # 1. Cold initial 4-op run
    r_init = client.post(
        "/api/generate-toolpaths",
        json={"project": proj, "side": "obverse"},
    )
    assert r_init.status_code == 200, r_init.text
    d_init = r_init.json()
    assert d_init["reused_op_ids"] == []
    assert d_init["computed_op_ids"] == [op0, op1, op2, op3]
    assert d_init["stale_op_ids"] == []

    # 2. Display-only `op.name` & `tool.name` edits via `POST /api/project` + `POST /api/tools`
    #    must NOT wipe prefix cache!
    proj["operations_obverse"][1]["name"] = "1. Renamed Roughing Pass"
    proj["tools"][0]["name"] = '3.175mm (1/8") Custom Named Flat'
    assert client.post("/api/project", json=proj).status_code == 200
    assert client.post("/api/tools", json={"tools": proj["tools"]}).status_code == 200

    r_cached = client.post(
        "/api/generate-toolpaths",
        json={"project": proj, "side": "obverse"},
    )
    assert r_cached.status_code == 200
    d_cached = r_cached.json()
    assert d_cached["reused_op_ids"] == [op0, op1, op2, op3]
    assert d_cached["computed_op_ids"] == []
    assert d_cached["stale_op_ids"] == []
    assert d_cached["operations"][1]["stats"]["operation_name"] == "1. Renamed Roughing Pass"
    assert d_cached["operations"][1]["stats"]["tool_name"] == '3.175mm (1/8") Custom Named Flat'

    # 3. Edit op #3 (`op2`, index 2) -> POST /api/project -> generate:
    #    must reuse [op0, op1] and compute [op2, op3] with exact stock_after parity vs scratch!
    proj["operations_obverse"][2]["stepover"] = 0.18
    assert client.post("/api/project", json=proj).status_code == 200

    r_inc = client.post(
        "/api/generate-toolpaths",
        json={"project": proj, "side": "obverse", "force_regenerate": False},
    )
    assert r_inc.status_code == 200
    d_inc = r_inc.json()
    assert d_inc["reused_op_ids"] == [op0, op1]
    assert d_inc["computed_op_ids"] == [op2, op3]
    assert d_inc["stale_op_ids"] == []
    inc_stocks = [res.stock_after.copy() for res in server_mod.SESSION.cached_results["obverse"]]
    inc_move_counts = [len(res.moves) for res in server_mod.SESSION.cached_results["obverse"]]

    # Force Regenerate All (`force_regenerate=True`) recomputes all 4 passes and matches bit-for-bit
    r_force = client.post(
        "/api/generate-toolpaths",
        json={"project": proj, "side": "obverse", "force_regenerate": True},
    )
    assert r_force.status_code == 200
    d_force = r_force.json()
    assert d_force["reused_op_ids"] == []
    assert d_force["computed_op_ids"] == [op0, op1, op2, op3]
    assert d_force["stale_op_ids"] == []
    scratch_stocks = [res.stock_after for res in server_mod.SESSION.cached_results["obverse"]]
    scratch_move_counts = [len(res.moves) for res in server_mod.SESSION.cached_results["obverse"]]
    assert inc_move_counts == scratch_move_counts
    for s_inc, s_scr in zip(inc_stocks, scratch_stocks):
        assert np.array_equal(s_inc, s_scr)

    # 4a. Single-op regenerate (`up_to_op_id=op2, force_target_op=True`) with clean upstream [op0, op1]
    r_single = client.post(
        "/api/generate-toolpaths",
        json={
            "project": proj,
            "side": "obverse",
            "force_regenerate": False,
            "up_to_op_id": op2,
            "force_target_op": True,
        },
    )
    assert r_single.status_code == 200
    d_single = r_single.json()
    assert d_single["reused_op_ids"] == [op0, op1]
    assert d_single["computed_op_ids"] == [op2]
    assert d_single["stale_op_ids"] == [op3]
    assert [o["op_id"] for o in d_single["operations"]] == [op0, op1, op2]

    # 4b. Single-op regenerate on `op2` when prerequisite `op1` is ALSO dirty -> reuses [op0], computes [op1, op2]
    proj["operations_obverse"][1]["stepover"] = 1.05
    r_single_dirty_prereq = client.post(
        "/api/generate-toolpaths",
        json={
            "project": proj,
            "side": "obverse",
            "force_regenerate": False,
            "up_to_op_id": op2,
            "force_target_op": True,
        },
    )
    assert r_single_dirty_prereq.status_code == 200
    d_sdp = r_single_dirty_prereq.json()
    assert d_sdp["reused_op_ids"] == [op0]
    assert d_sdp["computed_op_ids"] == [op1, op2]
    assert d_sdp["stale_op_ids"] == [op3]
    assert len(server_mod.SESSION.cached_results["obverse"]) == 3

    # 4c. Exporting G-code right after partial single-op regen automatically finishes `op3`!
    r_exp = client.post("/api/export-gcode", json={"project": proj, "side": "obverse"})
    assert r_exp.status_code == 200, r_exp.text
    assert len(server_mod.SESSION.cached_results["obverse"]) == 4
    exported_nc = r_exp.json()["files"][0]["content"]
    assert "Face Blank Top" in exported_nc
    assert "1. Renamed Roughing Pass" in exported_nc
    assert "T1 M6" in exported_nc and "T3 M6" in exported_nc and "T5 M6" in exported_nc

    # Subsequent generate confirms all 4 passes are now warm in cache!
    r_after_exp = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r_after_exp.status_code == 200
    assert r_after_exp.json()["reused_op_ids"] == [op0, op1, op2, op3]
    assert r_after_exp.json()["computed_op_ids"] == []

    # Invalid/disabled `up_to_op_id` returns HTTP 400 cleanly
    r_bad_op = client.post(
        "/api/generate-toolpaths",
        json={"project": proj, "side": "obverse", "up_to_op_id": "obv_op_chamfer_rim"},
    )
    assert r_bad_op.status_code == 400

    # 5. External changes (`blank.diameter` & `obverse.relief_depth`) invalidate `env_sig` -> full recompute
    proj["blank"]["diameter"] = 31.5
    r_env_blank = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r_env_blank.status_code == 200
    assert r_env_blank.json()["reused_op_ids"] == []
    assert r_env_blank.json()["computed_op_ids"] == [op0, op1, op2, op3]

    proj["obverse"]["relief_depth"] = 0.72
    r_env_relief = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r_env_relief.status_code == 200
    assert r_env_relief.json()["reused_op_ids"] == []
    assert r_env_relief.json()["computed_op_ids"] == [op0, op1, op2, op3]


def test_makera_studio_gcode_format_and_safe_entry_sequence():
    """
    Verify Makera Studio `.nc` format compliance & safe perimeter XY-first entry sequence:
    1. Zero `%` lines and zero `(` or `)` characters on any non-`;`-comment line (every comment starts
       with `;`, and every executable G/M/T/S line has zero inline comments — even when tool/op names
       contain `(1/8")`, `(Metal)`, `×`, `°`, `[flat]`).
    2. Preamble emits `G90 G21` and omits `G54`, `G17`, and `M370` when `autolevel.mode == NONE` and
       `z_probe_enabled == False`, while emitting `M370` (still without `G54`/`G17`) when
       `INSCRIBED_G32`, `OFFLINE_CIRCULAR`/`LIVE_Z1_PROBE`, or `z_probe_enabled=True` is active.
    3. Operation 1 (`FACE_TOP` starting near coin edge) emits `T1 M6` (with NO preceding `M5`), then
       `G0 X... Y...` to the perimeter entry point strictly BEFORE `S... M3` and strictly BEFORE any
       `G0 Z...` descent (`G0 Z15.0000` -> `G0 Z5.0000` -> `G0 Z...` -> `G1 Z...`), never moving Z at `(0, 0)`.
    4. Same-tool transition (`Op 0` `T1` -> `Op 1` `T1`) omits redundant `T1 M6` and `M5`, while
       cross-tool transition (`T1` -> `T3`) emits `M9` (when `use_air_assist=True`) + `M5` before
       `T3 M6`, then `M7` -> `G0 X... Y...` -> `S... M3` -> `G0 Z15.0000` -> `G0 Z{safe_z}`.
    5. Explicit `G0 `/`G1 ` on every motion line, zero 3-axis diagonal rapids (orthogonal XY/Z split),
       `skim` feed `<= 1200.0` (`F1000.0`), `spindle_warmup_sec > 0` -> `G4 P...` (never `G4 S...`),
       and footer ending with `M05`, `G28` (when enabled), and `M02`.
    """
    import dataclasses
    import re

    def _assert_pure_makera_nc_format(nc_text: str) -> list[str]:
        raw_lines = nc_text.splitlines()
        assert len(raw_lines) > 10
        assert "%" not in nc_text, "Makera `.nc` output must contain zero `%` start/end lines!"

        exec_lines: list[str] = []
        for line_no, raw in enumerate(raw_lines, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith(";"):
                continue
            assert "M30" not in stripped, f"Line {line_no} used `M30` instead of `M02`: {raw!r}"
            assert "(" not in stripped and ")" not in stripped, (
                f"Line {line_no} contains parenthetical text on executable line: {raw!r}"
            )
            assert ";" not in stripped, f"Line {line_no} contains inline trailing `;` comment: {raw!r}"
            assert not stripped.startswith(("X", "Y", "Z", "F")), (
                f"Line {line_no} is a bare coordinate/feed line without explicit G0/G1: {raw!r}"
            )
            assert not stripped.startswith("G4 S"), (
                f"Line {line_no} used Smoothieware-conflicting `G4 S...` instead of `G4 P...`: {raw!r}"
            )

            tokens = stripped.split()
            head = tokens[0]
            # Any motion line (other than G32/G38.2/G10 probing/WCS commands) must start with explicit G0 or G1
            has_xyz = any(tok.startswith(("X", "Y", "Z")) for tok in tokens[1:])
            if has_xyz and head not in ("G32", "G38.2", "G10"):
                assert head in ("G0", "G1"), (
                    f"Line {line_no} moves XYZ without explicit `G0 `/`G1 ` prefix: {raw!r}"
                )
            if head == "G0":
                has_z_tok = any(tok.startswith("Z") for tok in tokens[1:])
                has_xy_tok = any(tok.startswith(("X", "Y")) for tok in tokens[1:])
                assert not (has_z_tok and has_xy_tok), (
                    f"Line {line_no} is a forbidden 3-axis diagonal rapid: {raw!r}"
                )
            exec_lines.append(stripped)
        return exec_lines

    assert PostProcessorConfig().spindle_warmup_sec == pytest.approx(0.0)

    client = TestClient(app)
    proj = build_default_project()
    proj.blank.diameter = 40.0
    proj.blank.rim_margin = 0.0
    proj.blank.safe_z = 5.0
    proj.blank.grid_resolution = 0.14
    proj.obverse.face_depth = 0.10
    proj.obverse.add_coin_rim = True
    proj.obverse.rim_width = 1.6

    # Ensure tool & operation names contain tricky parentheses, quotes, multiplication, degree & bracket chars
    by_tid = {t.id: t for t in proj.tools}
    by_tid["t1_flat_3175"].name = '3.175×12mm (1/8") Flat Endmill (Metal) [flat]'
    by_tid["t3_ball_100"].name = '1.0mm×30° Ball-Nose (1/8" Shank) (Metal)'

    # Enable 3 operations: Op 0 (T1 FACE_TOP), Op 1 (T1 WATERLINE_ROUGH -> same-tool), Op 2 (T3 SPIRAL_FINISH -> cross-tool)
    for op in proj.operations_obverse:
        if op.strategy == StrategyType.FACE_TOP:
            op.enabled = True
            op.name = '0. Face Blank Top (1/8" Flat) [flat]'
            op.tool_id = "t1_flat_3175"
        elif op.strategy == StrategyType.WATERLINE_ROUGH:
            op.enabled = True
            op.name = '1. Bulk Roughing (1/8" Flat)'
            op.tool_id = "t1_flat_3175"
        elif op.strategy == StrategyType.SPIRAL_FINISH:
            op.enabled = True
            op.name = "2. Fine Spiral 1.0mm×30° (Metal)"
            op.tool_id = "t3_ball_100"
        else:
            op.enabled = False

    r_gen = client.post("/api/generate-toolpaths", json={"project": proj.model_dump(), "side": "obverse"})
    assert r_gen.status_code == 200, r_gen.text
    op_results = server_mod.SESSION.cached_results["obverse"]
    assert len(op_results) == 3
    assert [r.stats.strategy for r in op_results] == ["face_top", "waterline_rough", "spiral_finish"]

    # Confirm Op 0 (`FACE_TOP`) starts near the coin blank perimeter (far from X0 Y0 center!)
    ex0, ey0 = float(op_results[0].moves[0].x), float(op_results[0].moves[0].y)
    ex1, ey1 = float(op_results[1].moves[0].x), float(op_results[1].moves[0].y)
    ex2, ey2 = float(op_results[2].moves[0].x), float(op_results[2].moves[0].y)
    assert math.hypot(ex0, ey0) > 15.0, f"Expected FACE_TOP entry near coin perimeter, got ({ex0}, {ey0})"

    # --- 1 & 2. Preamble & Auto-Leveling `G90 G21` / `M370` Matrix ---
    proj.autolevel.mode = AutoLevelMode.NONE
    proj.autolevel.z_probe_enabled = False
    proj.post = PostProcessorConfig(
        tool_change_mode="m6_combined",
        use_air_assist=False,
        spindle_warmup_sec=0.0,
        return_g28_at_end=True,
    )
    nc_none = export_side_gcode(proj, "obverse", op_results)[0].content
    exec_none = _assert_pure_makera_nc_format(nc_none)
    assert exec_none[0] == "G90 G21"
    assert not any(ln.startswith(("G54", "G17", "M370", "G4 ")) for ln in exec_none)

    # Verify M370 IS emitted (still with G90 G21 and zero G54/G17) across active leveling / Z-probe modes
    for mode_case, z_prb, meas in (
        (AutoLevelMode.INSCRIBED_G32, False, []),
        (AutoLevelMode.OFFLINE_CIRCULAR, False, []),  # <3 probe points fallback
        (
            AutoLevelMode.LIVE_Z1_PROBE,
            False,
            [
                ProbePointMeasurement(x=0.0, y=0.0, z=0.0),
                ProbePointMeasurement(x=15.0, y=0.0, z=0.03),
                ProbePointMeasurement(x=-10.0, y=12.0, z=-0.02),
                ProbePointMeasurement(x=-10.0, y=-12.0, z=0.01),
            ],
        ),
        (AutoLevelMode.NONE, True, []),
    ):
        proj_case = proj.model_copy(deep=True)
        proj_case.autolevel.mode = mode_case
        proj_case.autolevel.z_probe_enabled = z_prb
        proj_case.autolevel.measurements_obverse = meas
        nc_case = export_side_gcode(proj_case, "obverse", op_results)[0].content
        exec_case = _assert_pure_makera_nc_format(nc_case)
        assert exec_case[0] == "G90 G21"
        assert "M370" in exec_case
        assert not any(ln.startswith(("G54", "G17")) for ln in exec_case)

    # Standalone circular probe G-code also obeys pure `;` comments, zero `%`, `G90 G21`, `M370`, `M02`
    circ_probe_nc = generate_circular_probe_gcode(40.0, proj.autolevel, "obverse")
    exec_circ_probe = _assert_pure_makera_nc_format(circ_probe_nc)
    assert exec_circ_probe[0] == "G90 G21"
    assert "M370" in exec_circ_probe
    assert exec_circ_probe[-1] == "M02"

    # --- 3. Operation 1 Safe Perimeter Entry Sequence (NEVER moves Z at X0 Y0!) ---
    # Expected exact start of exec_none:
    #   [0] G90 G21
    #   [1] T1 M6                  (NO preceding M5!)
    #   [2] G0 X{ex0} Y{ey0}       (XY to perimeter strictly BEFORE S... M3 and BEFORE any Z move!)
    #   [3] S12000 M3
    #   [4] G0 Z15.0000
    #   [5] G0 Z5.0000
    #   [6] G0 Z...                (rapid approach above stock at perimeter XY)
    #   [7] G1 Z... F...           (plunge at perimeter XY)
    assert exec_none[1] == "T1 M6"
    assert exec_none[2] == f"G0 X{ex0:.4f} Y{ey0:.4f}"
    assert exec_none[3] == "S12000 M3"
    assert exec_none[4] == "G0 Z15.0000"
    assert exec_none[5] == "G0 Z5.0000"
    assert exec_none[6].startswith("G0 Z")
    assert exec_none[7].startswith("G1 Z")

    # Simulate tool XY across exec_none to guarantee zero Z motion ever happens at unpositioned (0, 0)
    sim_x: float | None = None
    sim_y: float | None = None
    for ln in exec_none:
        toks = ln.split()
        if toks[0] in ("G0", "G1"):
            for tok in toks[1:]:
                if tok.startswith("X"):
                    sim_x = float(tok[1:])
                elif tok.startswith("Y"):
                    sim_y = float(tok[1:])
                elif tok.startswith("Z"):
                    assert sim_x is not None and sim_y is not None, (
                        f"Z motion occurred before initial XY positioning: {ln!r}"
                    )

    # Also verify that when `z_probe_enabled=True` pre-calibrates `T1 M6` in the preamble,
    # Operation 1 still moves horizontally to `(ex0, ey0)` strictly BEFORE `S12000 M3` -> `G0 Z15.0000` -> `G0 Z5.0000`
    proj_zp = proj.model_copy(deep=True)
    proj_zp.autolevel.z_probe_enabled = True
    nc_zp = export_side_gcode(proj_zp, "obverse", op_results)[0].content
    exec_zp = _assert_pure_makera_nc_format(nc_zp)
    assert exec_zp.count("T1 M6") == 1
    idx_detach_m0 = max(i for i, ln in enumerate(exec_zp) if ln == "M0")
    assert exec_zp[idx_detach_m0 + 1] == f"G0 X{ex0:.4f} Y{ey0:.4f}"
    assert exec_zp[idx_detach_m0 + 2] == "S12000 M3"
    assert exec_zp[idx_detach_m0 + 3] == "G0 Z15.0000"
    assert exec_zp[idx_detach_m0 + 4] == "G0 Z5.0000"

    # --- 4. Same-Tool (`T1` -> `T1`) vs Cross-Tool (`T1` -> `T3`) Transitions + Air Assist + Warmup `G4 P...` ---
    proj_air = proj.model_copy(deep=True)
    proj_air.post = PostProcessorConfig(
        tool_change_mode="m6_combined",
        use_air_assist=True,
        spindle_warmup_sec=1.5,
        return_g28_at_end=True,
    )
    nc_air = export_side_gcode(proj_air, "obverse", op_results)[0].content
    exec_air = _assert_pure_makera_nc_format(nc_air)
    raw_air = nc_air.splitlines()

    idx_op0_hdr = next(i for i, ln in enumerate(raw_air) if ln.startswith("; Operation: 0."))
    idx_op1_hdr = next(i for i, ln in enumerate(raw_air) if ln.startswith("; Operation: 1."))
    idx_op2_hdr = next(i for i, ln in enumerate(raw_air) if ln.startswith("; Operation: 2."))

    # Op 0 (`T1` initial): NO preceding M5/M9, emits `T1 M6` -> `M7` -> `G0 X... Y...` -> `S12000 M3` -> `G4 P1.5` -> `G0 Z15` -> `G0 Z5`
    pre_op0_exec = [ln.strip() for ln in raw_air[:idx_op0_hdr] if ln.strip() and not ln.strip().startswith(";")]
    assert pre_op0_exec == ["G90 G21"]
    op0_exec = [
        ln.strip() for ln in raw_air[idx_op0_hdr:idx_op1_hdr] if ln.strip() and not ln.strip().startswith(";")
    ]
    assert op0_exec[:7] == [
        "T1 M6",
        "M7",
        f"G0 X{ex0:.4f} Y{ey0:.4f}",
        "S12000 M3",
        "G4 P1.5",
        "G0 Z15.0000",
        "G0 Z5.0000",
    ]
    # No duplicate G0 Z5.0000 at end of Op 0
    assert not (op0_exec[-1] == "G0 Z5.0000" and op0_exec[-2] == "G0 Z5.0000")

    # Op 1 (`T1` same-tool transition): NO redundant `T1 M6`, NO `M5`/`M9`/`M7` before Op 1;
    # note `M9` + `M5` at the very tail of `raw_air[idx_op1_hdr:idx_op2_hdr]` belong to Op 2's cross-tool swap!
    op1_to_op2_exec = [
        ln.strip() for ln in raw_air[idx_op1_hdr:idx_op2_hdr] if ln.strip() and not ln.strip().startswith(";")
    ]
    assert "T1 M6" not in op1_to_op2_exec
    assert "M7" not in op1_to_op2_exec
    # Op 1 starts immediately with horizontal XY move (already at safe_z=5.0 from Op 0 end) -> S12000 M3 -> G4 P1.5
    assert op1_to_op2_exec[:3] == [
        f"G0 X{ex1:.4f} Y{ey1:.4f}",
        "S12000 M3",
        "G4 P1.5",
    ]
    # Only the final two lines right before Op 2's header are `M9` and `M5` for the T1 -> T3 tool change!
    assert "M5" not in op1_to_op2_exec[:-2]
    assert "M9" not in op1_to_op2_exec[:-2]
    assert op1_to_op2_exec[-2:] == ["M9", "M5"]

    # Op 2 (`T3` cross-tool transition): `T3 M6` -> `M7` -> `G0 X... Y...` -> `S12000 M3` -> `G4 P1.5` -> `G0 Z15.0000` -> `G0 Z5.0000`
    op2_and_ftr_exec = [
        ln.strip() for ln in raw_air[idx_op2_hdr:] if ln.strip() and not ln.strip().startswith(";")
    ]
    assert op2_and_ftr_exec[:7] == [
        "T3 M6",
        "M7",
        f"G0 X{ex2:.4f} Y{ey2:.4f}",
        "S12000 M3",
        "G4 P1.5",
        "G0 Z15.0000",
        "G0 Z5.0000",
    ]

    # --- 5. Skim Feed <= 1200, Orthogonal Rapid Splitting, and Footer Variants ---
    assert any(mv.kind == "skim" for res in op_results for mv in res.moves), (
        "Expected at least one `skim` link move across the 3 operations to verify skim feedrate!"
    )
    exec_none_text = "\n".join(exec_none)
    assert "F1000.0" in exec_none_text
    assert "F2200" not in exec_none_text
    feed_vals = [float(m.group(1)) for m in re.finditer(r"\bF([0-9]+(?:\.[0-9]+)?)", exec_none_text)]
    assert len(feed_vals) > 0
    assert max(feed_vals) <= 1200.0, f"Feedrate {max(feed_vals)} exceeded Makera Z1 1200 mm/min limit!"

    # Verify footer with air assist + G28, without air assist + G28, and with return_g28_at_end=False
    assert exec_air[-4:] == ["M9", "M05", "G28", "M02"]
    assert exec_none[-3:] == ["M05", "G28", "M02"]

    proj_no_g28 = proj.model_copy(deep=True)
    proj_no_g28.post.return_g28_at_end = False
    exec_no_g28 = _assert_pure_makera_nc_format(export_side_gcode(proj_no_g28, "obverse", op_results)[0].content)
    assert exec_no_g28[-2:] == ["M05", "M02"]
    assert "G28" not in exec_no_g28

    # Explicitly test 3-axis rapid orthogonal splitting (downward XY-then-Z vs upward Z-then-XY) & no duplicate safe_z
    synth_moves = [
        ToolpathMove("rapid", 8.0, -6.0, 1.2, "finish"),   # From initial (8, -6, 5.0) -> Z-only rapid G0 Z1.2000
        ToolpathMove("plunge", 8.0, -6.0, -0.2, "finish"),
        ToolpathMove("cut", 9.0, -6.0, -0.2, "finish"),
        ToolpathMove("rapid", -7.5, 4.5, 5.0, "finish"),   # Upward 3-axis rapid -> MUST emit G0 Z5.0000 THEN G0 X-7.5 Y4.5!
        ToolpathMove("rapid", -3.0, 2.0, 0.8, "finish"),   # Downward 3-axis rapid -> MUST emit G0 X-3.0 Y2.0 THEN G0 Z0.8000!
        ToolpathMove("skim", -2.0, 2.0, 0.8, "finish"),    # Skim -> G1 X-2.0000 F1000.0
        ToolpathMove("rapid", -2.0, 2.0, 5.0, "finish"),   # Already ends at safe_z=5.0 -> NO duplicate G0 Z5.0000!
    ]
    synth_res = dataclasses.replace(op_results[0], moves=synth_moves, chains=[])
    nc_synth = export_side_gcode(proj, "obverse", [synth_res])[0].content
    exec_synth = _assert_pure_makera_nc_format(nc_synth)

    idx_up_z = next(i for i, ln in enumerate(exec_synth) if i > 6 and ln == "G0 Z5.0000")
    assert exec_synth[idx_up_z + 1] == "G0 X-7.5000 Y4.5000", (
        f"Upward 3-axis rapid must retract Z before XY: got {exec_synth[idx_up_z:idx_up_z + 3]}"
    )
    assert exec_synth[idx_up_z + 2] == "G0 X-3.0000 Y2.0000"
    assert exec_synth[idx_up_z + 3] == "G0 Z0.8000", (
        f"Downward 3-axis rapid must move XY before descending Z: got {exec_synth[idx_up_z + 2:idx_up_z + 5]}"
    )
    assert exec_synth[idx_up_z + 4] == "G1 X-2.0000 F1000.0"
    assert exec_synth[idx_up_z + 5 :] == ["G0 Z5.0000", "M05", "G28", "M02"]


def test_makera_mkr_structured_metadata_all_tools_materials_and_modes():
    """
    Verify official Makera Studio `;@MKR|` structured metadata comments across:
    1. Exact `;@MKR|BEGIN` ... `;@MKR|END` header ordering (`SCHEMA|v=1.0.0`, `MACHINE|id=Z1|name=Makera Z1`,
       `MATERIAL`, `STOCK`, `ORIGIN|id=2|type_name=topCenter|x=0|y=0|z=<thickness/2>`,
       `CAM|id=MakeraStudio|name=MakeraStudio|v=0.1.3.0`, `UNIT|value=mm`, `MAXFEEDRATE|value=1200`,
       sorted unique `TOOL|...` entries, `TIME|seconds=<sum:.2f>`, `TOOLPATH|number=1..K|...`, `;@MKR|END`),
       followed immediately by CoinCAM `; Program  : ...` / `; Generator: CoinCAM ...` comments before `G90 G21`.
    2. Material mapping across `brass`, `copper`, `aluminum`, `silver`, `gold` (plus `aluminium` & custom fallback).
    3. Exact `;@MKR|TOOL|...` type & geometry fields across ALL 5 tool types (`FLAT`, `BALL`, `CHAMFER`,
       `V_ENGRAVE`, `TAPERED_BALL`), plus pipe `|` / newline sanitization in custom tool & operation names
       and `[T#]` prefix deduplication in `;@MKR|TOOLPATH|...`.
    4. Per-operation `;@MKR|TOOLPATH_START|toolpath_number=1..K` and `; T<n>-<tool.name>` markers, cross-tool
       transitions placing `M9` (when `use_air_assist=True`) before `;@MKR|TOOLPATH_START` and `M5` cleanly
       after `;@MKR|TOOLPATH_START` before `T<n> M6` (with zero inline comments on executable lines),
       and `separate_files` mode emitting valid per-file `;@MKR|` headers & 1-based toolpath numbering.
    """
    from coincam.toolpath import OperationResult, OperationStats

    def _dummy_op_result(op_id: str, op_name: str, tool_name: str, strategy: str, x0: float, est_sec: float) -> OperationResult:
        moves = [
            ToolpathMove("rapid", x0, -10.0, 2.0, "finish"),
            ToolpathMove("plunge", x0, -10.0, -0.25, "finish"),
            ToolpathMove("cut", x0 + 2.0, -10.0, -0.25, "finish"),
            ToolpathMove("rapid", x0 + 2.0, -10.0, 5.0, "finish"),
        ]
        stats = OperationStats(
            operation_id=op_id,
            operation_name=op_name,
            tool_name=tool_name,
            strategy=strategy,
            cut_distance_mm=2.0,
            rapid_distance_mm=8.0,
            plunge_distance_mm=2.25,
            estimated_time_sec=est_sec,
            pre_relief_passes=0,
            pre_relief_cut_mm=0.0,
            main_cut_mm=2.0,
            air_cut_saved_pct=0.0,
            volume_removed_mm3=0.1,
            remaining_uncut_area_pct=0.0,
        )
        stock = np.zeros((16, 16), dtype=np.float32)
        return OperationResult(
            op_id=op_id,
            moves=moves,
            chains=[],
            stats=stats,
            stock_after=stock,
            rest_thickness=stock,
        )

    # Configure all 5 tool variants (deliberately assigned unsorted tool numbers across operations to test sorting)
    t_flat = ToolDefinition(
        id="t_flat",
        name='1/32" | Squre End\n4 flute',
        tool_number=5,
        tool_type=ToolType.FLAT,
        category=ToolCategory.END_MILL,
        diameter=0.794,
        tip_diameter=0.794,
        included_angle_deg=0.0,
        flute_length=1.984,
    )
    t_ball = ToolDefinition(
        id="t_ball",
        name="3.175*1*3mm Ball Nose(Metal)",
        tool_number=2,
        tool_type=ToolType.BALL,
        category=ToolCategory.BALL_NOSE,
        diameter=1.0,
        tip_diameter=1.0,
        included_angle_deg=0.0,
        flute_length=3.0,
    )
    t_vbit = ToolDefinition(
        id="t_vbit",
        name="3.175*0.3mm*30º Engraving(Metal)",
        tool_number=3,
        tool_type=ToolType.V_ENGRAVE,
        category=ToolCategory.ENGRAVING,
        diameter=3.175,
        tip_diameter=0.3,
        included_angle_deg=30.0,
        flute_length=5.0,
    )
    t_taper = ToolDefinition(
        id="t_taper",
        name="Tapered | Ball 0.25mm*15º",
        tool_number=4,
        tool_type=ToolType.TAPERED_BALL,
        category=ToolCategory.BALL_NOSE,
        diameter=3.175,
        tip_diameter=0.25,
        included_angle_deg=15.0,
        flute_length=12.0,
    )
    t_chamfer = ToolDefinition(
        id="t_chamfer",
        name="3.175mm*90º Chamfer | Bit",
        tool_number=6,
        tool_type=ToolType.V_ENGRAVE,
        category=ToolCategory.CHAMFER,
        diameter=3.175,
        tip_diameter=0.1,
        included_angle_deg=90.0,
        flute_length=1.6,
    )

    # 6 operations exercising:
    # - Op 1 (T5 FLAT) -> Op 2 (T5 FLAT, same-tool, already prefixed with `[T5]`)
    # - Op 3 (T2 BALL, cross-tool) -> Op 4 (T3 V_ENGRAVE, cross-tool with `|` in op name)
    # - Op 5 (T4 TAPERED_BALL, cross-tool) -> Op 6 (T6 CHAMFER, cross-tool)
    ops = [
        OperationParams(id="op1", name="Face | Top\r\nSkim", enabled=True, tool_id="t_flat", strategy=StrategyType.FACE_TOP),
        OperationParams(id="op2", name="[T5]3D Relief Rough", enabled=True, tool_id="t_flat", strategy=StrategyType.WATERLINE_ROUGH),
        OperationParams(id="op3", name="Ball Spiral Finish", enabled=True, tool_id="t_ball", strategy=StrategyType.SPIRAL_FINISH),
        OperationParams(id="op4", name="Micro V | Detail", enabled=True, tool_id="t_vbit", strategy=StrategyType.REST_DETAIL),
        OperationParams(id="op5", name="Tapered Ball Polish", enabled=True, tool_id="t_taper", strategy=StrategyType.SPIRAL_FINISH),
        OperationParams(id="op6", name="[T6]2D Chamfer | Rim", enabled=True, tool_id="t_chamfer", strategy=StrategyType.CHAMFER_RIM),
    ]
    est_times = [42.50, 310.25, 480.00, 195.125, 220.00, 34.125]  # exact sum = 1282.00s
    op_results = [
        _dummy_op_result(op.id, op.name, op.tool_id, op.strategy.value, -12.0 + idx * 2.0, est_s)
        for idx, (op, est_s) in enumerate(zip(ops, est_times))
    ]

    proj = build_default_project()
    proj.name = "Makera Metadata Coin"
    proj.blank.diameter = 40.0
    proj.blank.thickness = 3.0
    proj.blank.safe_z = 5.0
    proj.blank.material_preset = "brass"
    proj.autolevel.mode = AutoLevelMode.NONE
    proj.autolevel.z_probe_enabled = False
    proj.post = PostProcessorConfig(
        tool_change_mode="m6_combined",
        use_air_assist=True,
        spindle_warmup_sec=0.0,
        return_g28_at_end=True,
        include_thumbnail=False,
    )
    proj.tools = [t_flat, t_ball, t_vbit, t_taper, t_chamfer]
    proj.operations_obverse = ops

    files = export_side_gcode(proj, "obverse", op_results)
    assert len(files) == 1
    raw_lines = files[0].content.splitlines()

    # --- 1. Exact `;@MKR|BEGIN` ... `;@MKR|END` Header Ordering & Tool/Op Geometry ---
    end_idx = raw_lines.index(";@MKR|END")
    mkr_header = raw_lines[: end_idx + 1]
    expected_mkr_header = [
        ";@MKR|BEGIN",
        ";@MKR|SCHEMA|v=1.0.0",
        ";@MKR|MACHINE|id=Z1|name=Makera Z1",
        ";@MKR|MATERIAL|id=|name3=other|name1=Copper Alloys|name2=Brass",
        ";@MKR|STOCK|id=cuboid|length=40|width=40|height=3|diameter=40",
        ";@MKR|ORIGIN|id=2|type_name=topCenter|x=0|y=0|z=1.5",
        ";@MKR|CAM|id=MakeraStudio|name=MakeraStudio|v=0.1.3.0",
        ";@MKR|UNIT|value=mm",
        ";@MKR|MAXFEEDRATE|value=1200",
        # Sorted ascending by tool_number (T2, T3, T4, T5, T6) with exact 15 pipe-delimited tokens each:
        ";@MKR|TOOL|number=2|id=|name=3.175*1*3mm Ball Nose(Metal)|type=Ball Nose|handlediameter=3.175|sticklength=0|shoulderlength=3|flutelength=3|diameter=1|tipdiameter=0|cornerradius=0.5|angle=0|halfAngle=0",
        ";@MKR|TOOL|number=3|id=|name=3.175*0.3mm*30º Engraving(Metal)|type=Engraving|handlediameter=3.175|sticklength=0|shoulderlength=0|flutelength=5|diameter=3.175|tipdiameter=0.3|cornerradius=0|angle=0|halfAngle=15",
        ";@MKR|TOOL|number=4|id=|name=Tapered / Ball 0.25mm*15º|type=Engraving|handlediameter=3.175|sticklength=0|shoulderlength=0|flutelength=12|diameter=3.175|tipdiameter=0.25|cornerradius=0.125|angle=0|halfAngle=7.5",
        ';@MKR|TOOL|number=5|id=|name=1/32" / Squre End 4 flute|type=Flat End|handlediameter=3.175|sticklength=0|shoulderlength=1.984|flutelength=1.984|diameter=0.794|tipdiameter=0.794|cornerradius=0|angle=0|halfAngle=0',
        ";@MKR|TOOL|number=6|id=|name=3.175mm*90º Chamfer / Bit|type=V-Bit|handlediameter=3.175|sticklength=0|shoulderlength=0|flutelength=1.6|diameter=3.175|tipdiameter=0.1|cornerradius=0|angle=90|halfAngle=0",
        ";@MKR|TIME|seconds=1282.00",
        ";@MKR|TOOLPATH|number=1|tool_number=5|name=[T5]Face / Top Skim",
        ";@MKR|TOOLPATH|number=2|tool_number=5|name=[T5]3D Relief Rough",
        ";@MKR|TOOLPATH|number=3|tool_number=2|name=[T2]Ball Spiral Finish",
        ";@MKR|TOOLPATH|number=4|tool_number=3|name=[T3]Micro V / Detail",
        ";@MKR|TOOLPATH|number=5|tool_number=4|name=[T4]Tapered Ball Polish",
        ";@MKR|TOOLPATH|number=6|tool_number=6|name=[T6]2D Chamfer / Rim",
        ";@MKR|END",
    ]
    assert mkr_header == expected_mkr_header

    # Verify pipe sanitization preserved exact field count across every TOOL (15) and TOOLPATH (5) header line
    for ln in mkr_header:
        if ln.startswith(";@MKR|TOOL|"):
            assert len(ln.split("|")) == 15, f"Broken pipe delimiter count in TOOL metadata: {ln!r}"
        elif ln.startswith(";@MKR|TOOLPATH|"):
            assert len(ln.split("|")) == 5, f"Broken pipe delimiter count in TOOLPATH metadata: {ln!r}"
            assert not ln.split("|")[-1].startswith("name=[T5][T5]")
            assert not ln.split("|")[-1].startswith("name=[T6][T6]")

    # CoinCAM human-readable `; Program` / `; Generator` comments appear right after `;@MKR|END` before `G90 G21`
    assert raw_lines[end_idx + 1].startswith("; Program  : Makera Metadata Coin - OBVERSE")
    assert raw_lines[end_idx + 2].startswith("; Generator: CoinCAM for Makera Z1")
    idx_g90 = raw_lines.index("G90 G21")
    assert idx_g90 > end_idx + 2

    # --- 2. Material Mapping (`brass`, `copper`, `aluminum`, `silver`, `gold`) & Non-Integer Stock/Origin ---
    expected_materials = {
        "brass": ";@MKR|MATERIAL|id=|name3=other|name1=Copper Alloys|name2=Brass",
        "copper": ";@MKR|MATERIAL|id=|name3=other|name1=Copper Alloys|name2=Copper",
        "aluminum": ";@MKR|MATERIAL|id=|name3=other|name1=Aluminum Alloys|name2=Aluminum",
        "silver": ";@MKR|MATERIAL|id=|name3=other|name1=Precious Metals|name2=Silver",
        "gold": ";@MKR|MATERIAL|id=|name3=other|name1=Precious Metals|name2=Gold",
    }
    for mat_key, expected_mat_line in expected_materials.items():
        proj_mat = proj.model_copy(deep=True)
        proj_mat.blank.material_preset = mat_key  # type: ignore[assignment]
        proj_mat.blank.diameter = 38.5
        proj_mat.blank.thickness = 2.8
        mat_lines = export_side_gcode(proj_mat, "obverse", op_results[:1])[0].content.splitlines()
        assert mat_lines[3] == expected_mat_line
        assert mat_lines[4] == ";@MKR|STOCK|id=cuboid|length=38.5|width=38.5|height=2.8|diameter=38.5"
        assert mat_lines[5] == ";@MKR|ORIGIN|id=2|type_name=topCenter|x=0|y=0|z=1.4"

    # Also verify 60° chamfer bit with `ToolCategory.CHAMFER` still maps to `type=V-Bit|...|angle=60|halfAngle=0`
    proj_ch60 = proj.model_copy(deep=True)
    proj_ch60.tools[-1].included_angle_deg = 60.0
    proj_ch60.tools[-1].name = "3.175mm*60º Chamfer"
    ch60_lines = export_side_gcode(proj_ch60, "obverse", [op_results[-1]])[0].content.splitlines()
    assert (
        ";@MKR|TOOL|number=6|id=|name=3.175mm*60º Chamfer|type=V-Bit|handlediameter=3.175|sticklength=0|"
        "shoulderlength=0|flutelength=1.6|diameter=3.175|tipdiameter=0.1|cornerradius=0|angle=60|halfAngle=0"
    ) in ch60_lines

    # --- 3. Per-Operation `;@MKR|TOOLPATH_START`, `; T<n>-<tool.name>`, and Cross-Tool `M5` Placement ---
    tp_starts = [ln for ln in raw_lines if ln.startswith(";@MKR|TOOLPATH_START|")]
    assert tp_starts == [f";@MKR|TOOLPATH_START|toolpath_number={k}" for k in range(1, 7)]

    # Op 1 (first op in file): `;@MKR|TOOLPATH_START|toolpath_number=1` -> blank -> `; T5-...` -> ... -> `T5 M6` (NO preceding M5!)
    idx_tp1 = raw_lines.index(";@MKR|TOOLPATH_START|toolpath_number=1")
    assert raw_lines[idx_tp1 - 1] == "G90 G21"
    assert raw_lines[idx_tp1 + 1] == ""
    assert raw_lines[idx_tp1 + 2] == '; T5-1/32" / Squre End 4 flute'
    assert raw_lines[idx_tp1 + 6] == "T5 M6"

    # Op 2 (same-tool T5 -> T5): `;@MKR|TOOLPATH_START|toolpath_number=2` -> blank -> `; T5-...`, NO `M9`, NO `M5`, NO `T5 M6`
    idx_tp2 = raw_lines.index(";@MKR|TOOLPATH_START|toolpath_number=2")
    idx_tp3 = raw_lines.index(";@MKR|TOOLPATH_START|toolpath_number=3")
    assert raw_lines[idx_tp2 - 1] != "M9"
    assert raw_lines[idx_tp2 + 1] == ""
    assert raw_lines[idx_tp2 + 2] == '; T5-1/32" / Squre End 4 flute'
    op2_slice = raw_lines[idx_tp2 : idx_tp3 - 1]  # exclude M9 right before tp3
    assert "M5" not in op2_slice
    assert "T5 M6" not in op2_slice

    # Op 3 (cross-tool T5 -> T2 with air assist): `M9` BEFORE `;@MKR|TOOLPATH_START|toolpath_number=3`,
    # `M5` IMMEDIATELY AFTER `;@MKR|TOOLPATH_START|toolpath_number=3`, then blank, `; T2-...`, blank, `T2 M6`!
    assert raw_lines[idx_tp3 - 1] == "M9"
    assert raw_lines[idx_tp3 + 1] == "M5"
    assert raw_lines[idx_tp3 + 2] == ""
    assert raw_lines[idx_tp3 + 3] == "; T2-3.175*1*3mm Ball Nose(Metal)"
    assert raw_lines[idx_tp3 + 7] == "T2 M6"
    assert raw_lines[idx_tp3 + 8] == "M7"

    # Verify every executable line in the entire file has zero inline `;` or `(...)` comments
    for ln in raw_lines:
        s = ln.strip()
        if s and not s.startswith(";"):
            assert ";" not in s and "(" not in s and ")" not in s, f"Impure executable line: {ln!r}"

    # --- 4. `separate_files` Mode Per-File `;@MKR|` Headers & 1-Based Toolpath Numbering ---
    proj_sep = proj.model_copy(deep=True)
    proj_sep.post.tool_change_mode = "separate_files"
    sep_files = export_side_gcode(proj_sep, "obverse", op_results)
    assert len(sep_files) == 6

    expected_tool_nums = [5, 5, 2, 3, 4, 6]
    for f_idx, (gf, exp_tnum, exp_est) in enumerate(zip(sep_files, expected_tool_nums, est_times)):
        flines = gf.content.splitlines()
        assert flines[0] == ";@MKR|BEGIN"
        f_end = flines.index(";@MKR|END")
        f_hdr = flines[: f_end + 1]
        f_tools = [ln for ln in f_hdr if ln.startswith(";@MKR|TOOL|")]
        f_tps = [ln for ln in f_hdr if ln.startswith(";@MKR|TOOLPATH|")]
        assert len(f_tools) == 1
        assert f_tools[0].startswith(f";@MKR|TOOL|number={exp_tnum}|")
        assert f";@MKR|TIME|seconds={exp_est:.2f}" in f_hdr
        assert len(f_tps) == 1
        assert f_tps[0].startswith(f";@MKR|TOOLPATH|number=1|tool_number={exp_tnum}|name=[T{exp_tnum}]")
        f_tp_starts = [ln for ln in flines if ln.startswith(";@MKR|TOOLPATH_START|")]
        assert f_tp_starts == [";@MKR|TOOLPATH_START|toolpath_number=1"], (
            f"Separate file #{f_idx + 1} must emit 1-based toolpath_number=1, got {f_tp_starts}"
        )


def test_nc_thumbnail_embedding_fallback_client_normalization_and_opt_out():
    """
    Verify embedded `800×600` RGBA PNG thumbnail behavior across `PostProcessorConfig`,
    `export_side_gcode`, `POST /api/export-gcode`, and `POST /api/download-gcode`:
    1. `PostProcessorConfig().include_thumbnail is True` by default (and default `/api/project` returns `True`).
    2. With `include_thumbnail=True` and `thumbnail_png_b64=None` (server fallback):
       - Output ends immediately after `M02` with `;(thumbnail_image_begin)`, `;`-prefixed base64 lines
         (`<= 100` base64 chars per line, every non-final line `== 100` base64 chars), and
         `;(thumbnail_image_end)` as the very final line.
       - Reassembling and base64-decoding produces a valid `PIL.Image` with `format == "PNG"`,
         `size == (800, 600)`, `mode == "RGBA"`, `#11151d` corners `(17, 21, 29, 255)`, and non-uniform
         shaded metallic coin pixels inside the centered disc.
    3. With `include_thumbnail=True` and a custom-sized client `thumbnail_png_b64` (e.g. `320×240` RGB PNG
       and `400×200` wide RGB data-URI passed via `POST /api/export-gcode` and `POST /api/download-gcode`):
       - Normalized cleanly into a valid `(800, 600)` `"RGBA"` PNG centered on `#11151d` inside
         `;(thumbnail_image_begin)` ... `;(thumbnail_image_end)`.
       - Corrupt `thumbnail_png_b64` falls back gracefully to the `(800, 600)` RGBA server coin renderer.
    4. With `include_thumbnail=False`:
       - Neither `;(thumbnail_image_begin)` nor `;(thumbnail_image_end)` appears in `/api/export-gcode`
         or `/api/download-gcode` (both `m6_combined` `.nc` and `separate_files` `.zip`), even if a valid
         `thumbnail_png_b64` is supplied, and the final line is `M02`.
    """
    import base64

    def _extract_and_decode_nc_thumbnail(nc_text: str) -> Image.Image:
        raw_lines = nc_text.splitlines()
        idx_m02 = raw_lines.index("M02")
        assert raw_lines[idx_m02 + 1] == ";(thumbnail_image_begin)", (
            f"Expected `;(thumbnail_image_begin)` immediately after `M02`, got {raw_lines[idx_m02 + 1]!r}"
        )
        assert raw_lines[-1] == ";(thumbnail_image_end)", (
            f"Expected `;(thumbnail_image_end)` as final line of `.nc`, got {raw_lines[-1]!r}"
        )
        b64_comment_lines = raw_lines[idx_m02 + 2 : -1]
        assert len(b64_comment_lines) >= 10, "Expected multi-line base64 PNG payload!"

        chunks: list[str] = []
        for i, ln in enumerate(b64_comment_lines):
            assert ln.startswith(";"), f"Thumbnail base64 line #{i} missing `;` prefix: {ln!r}"
            payload = ln[1:]
            assert 1 <= len(payload) <= 100, f"Thumbnail line #{i} invalid length {len(payload)}: {ln!r}"
            if i < len(b64_comment_lines) - 1:
                assert len(payload) == 100, (
                    f"Non-final thumbnail base64 line #{i} must be exactly 100 chars, got {len(payload)}"
                )
            chunks.append(payload)

        full_b64 = "".join(chunks)
        assert full_b64.startswith("iVBORw0KGgo"), f"Expected PNG magic base64 prefix, got {full_b64[:20]!r}"
        png_bytes = base64.b64decode(full_b64, validate=True)
        img = Image.open(io.BytesIO(png_bytes))
        img.load()
        assert img.format == "PNG"
        assert img.size == (800, 600)
        assert img.mode == "RGBA"
        return img

    # 1. Default `PostProcessorConfig().include_thumbnail` is True
    assert PostProcessorConfig().include_thumbnail is True

    client = TestClient(app)
    proj = client.get("/api/project").json()
    assert proj["post"]["include_thumbnail"] is True

    # Configure a fast two-op procedural job so `stock_after` has genuine 3D relief
    proj["blank"]["diameter"] = 34.0
    proj["blank"]["thickness"] = 3.0
    proj["blank"]["rim_margin"] = 0.0
    proj["blank"]["grid_resolution"] = 0.14
    proj["blank"]["material_preset"] = "brass"
    proj["obverse"]["face_depth"] = 0.10
    proj["obverse"]["relief_depth"] = 0.70
    proj["obverse"]["add_coin_rim"] = True
    for op in proj["operations_obverse"]:
        op["enabled"] = op["strategy"] in ("waterline_rough", "spiral_finish")

    r_gen = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r_gen.status_code == 200, r_gen.text

    # --- 2. Server-Side Fallback (`include_thumbnail=True`, `thumbnail_png_b64=None`) ---
    r_exp_fb = client.post(
        "/api/export-gcode",
        json={"project": proj, "side": "obverse", "thumbnail_png_b64": None},
    )
    assert r_exp_fb.status_code == 200, r_exp_fb.text
    fb_data = r_exp_fb.json()
    assert fb_data["file_count"] == 1
    assert fb_data["files"][0]["has_thumbnail"] is True
    fb_nc = fb_data["files"][0]["content"]
    assert fb_data["files"][0]["line_count"] == len(fb_nc.splitlines())

    fb_img = _extract_and_decode_nc_thumbnail(fb_nc)
    fb_arr = np.asarray(fb_img)
    assert fb_arr.shape == (600, 800, 4)

    # Outer corners sit on exact `#11151d` dark background `(17, 21, 29, 255)`
    for cy, cx in ((5, 5), (5, 794), (594, 5), (594, 794)):
        assert tuple(int(v) for v in fb_arr[cy, cx]) == (17, 21, 29, 255)

    # Centered coin disc (`x=250..550, y=150..450`) has rich non-uniform shaded brass pixels (`R > B`, `std > 8`)
    coin_patch = fb_arr[150:450, 250:550, :3].astype(np.float32)
    assert float(coin_patch.std()) > 8.0, f"Expected non-uniform shaded coin relief, got std={coin_patch.std()}"
    assert float(coin_patch[:, :, 0].mean()) > float(coin_patch[:, :, 2].mean()) + 20.0, (
        "Expected warm metallic brass tint (mean R > mean B) on fallback coin thumbnail!"
    )
    assert np.all(fb_arr[:, :, 3] == 255)

    # Corrupt client base64 string gracefully falls back to valid `(800, 600)` RGBA server coin thumbnail
    r_exp_corrupt = client.post(
        "/api/export-gcode",
        json={"project": proj, "side": "obverse", "thumbnail_png_b64": "not-a-valid-png!!!"},
    )
    assert r_exp_corrupt.status_code == 200
    corrupt_fb_img = _extract_and_decode_nc_thumbnail(r_exp_corrupt.json()["files"][0]["content"])
    assert corrupt_fb_img.size == (800, 600) and corrupt_fb_img.mode == "RGBA"

    # --- 3. Custom-Sized Client `thumbnail_png_b64` Normalization (`320×240` RGB & `400×200` Wide RGB) ---
    # 3a. `320×240` (exact 4:3) bright emerald RGB PNG `(24, 196, 118)` passed as raw base64 to `/api/export-gcode`
    rgb_320x240 = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb_320x240[:, :] = (24, 196, 118)
    rgb_320x240[60:180, 80:240] = (235, 180, 48)  # golden inner rectangle
    buf_320 = io.BytesIO()
    Image.fromarray(rgb_320x240, mode="RGB").save(buf_320, format="PNG")
    b64_320_raw = base64.b64encode(buf_320.getvalue()).decode("ascii")

    r_exp_client = client.post(
        "/api/export-gcode",
        json={"project": proj, "side": "obverse", "thumbnail_png_b64": b64_320_raw},
    )
    assert r_exp_client.status_code == 200
    norm_320_img = _extract_and_decode_nc_thumbnail(r_exp_client.json()["files"][0]["content"])
    norm_320_arr = np.asarray(norm_320_img)
    # Center pixel (300, 400) is golden `(235, 180, 48, 255)` and outer frame (20, 20) is emerald `(24, 196, 118, 255)`
    assert np.allclose(norm_320_arr[300, 400], [235, 180, 48, 255], atol=3)
    assert np.allclose(norm_320_arr[20, 20], [24, 196, 118, 255], atol=3)

    # 3b. `400×200` (2:1 wide aspect) RGB PNG with `data:image/png;base64,` prefix via `POST /api/download-gcode`:
    #     aspect-fits to `800×400` centered at `y=100..500` with `#11151d` letterbox bars at `y=0..99` & `y=500..599`!
    rgb_400x200 = np.full((200, 400, 3), (62, 138, 242), dtype=np.uint8)
    buf_400 = io.BytesIO()
    Image.fromarray(rgb_400x200, mode="RGB").save(buf_400, format="PNG")
    data_uri_400 = "data:image/png;base64," + base64.b64encode(buf_400.getvalue()).decode("ascii")

    r_dl_client = client.post(
        "/api/download-gcode",
        json={"project": proj, "side": "obverse", "thumbnail_png_b64": data_uri_400},
    )
    assert r_dl_client.status_code == 200
    dl_nc_text = r_dl_client.content.decode("utf-8")
    norm_400_img = _extract_and_decode_nc_thumbnail(dl_nc_text)
    norm_400_arr = np.asarray(norm_400_img)
    # Top/bottom letterbox bars are `#11151d` `(17, 21, 29, 255)`, while center `(300, 400)` is `(62, 138, 242, 255)`
    assert tuple(int(v) for v in norm_400_arr[20, 400]) == (17, 21, 29, 255)
    assert tuple(int(v) for v in norm_400_arr[580, 400]) == (17, 21, 29, 255)
    assert np.allclose(norm_400_arr[300, 400], [62, 138, 242, 255], atol=3)

    # --- 4. Opt-Out (`include_thumbnail=False`) Omits Thumbnail Completely ---
    proj_no_thumb = json.loads(json.dumps(proj))
    proj_no_thumb["post"]["include_thumbnail"] = False

    # 4a. Single combined `.nc` via `/api/export-gcode` and `/api/download-gcode` (even WITH `thumbnail_png_b64` supplied!)
    r_exp_off = client.post(
        "/api/export-gcode",
        json={"project": proj_no_thumb, "side": "obverse", "thumbnail_png_b64": b64_320_raw},
    )
    assert r_exp_off.status_code == 200
    off_file = r_exp_off.json()["files"][0]
    assert off_file["has_thumbnail"] is False
    assert ";(thumbnail_image_begin)" not in off_file["content"]
    assert ";(thumbnail_image_end)" not in off_file["content"]
    assert off_file["content"].splitlines()[-1] == "M02"

    r_dl_off = client.post(
        "/api/download-gcode",
        json={"project": proj_no_thumb, "side": "obverse", "thumbnail_png_b64": b64_320_raw},
    )
    assert r_dl_off.status_code == 200
    dl_off_text = r_dl_off.content.decode("utf-8")
    assert ";(thumbnail_image_begin)" not in dl_off_text
    assert ";(thumbnail_image_end)" not in dl_off_text
    assert dl_off_text.splitlines()[-1] == "M02"

    # 4b. `separate_files` `.zip` bundle via `/api/download-gcode` with `include_thumbnail=False` vs `True`
    proj_no_thumb["post"]["tool_change_mode"] = "separate_files"
    r_zip_off = client.post(
        "/api/download-gcode",
        json={"project": proj_no_thumb, "side": "obverse", "thumbnail_png_b64": b64_320_raw},
    )
    assert r_zip_off.status_code == 200
    assert "application/zip" in r_zip_off.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(r_zip_off.content), "r") as zf:
        names = zf.namelist()
        assert len(names) == 2
        for name in names:
            member_nc = zf.read(name).decode("utf-8")
            assert member_nc.startswith(";@MKR|BEGIN\n")
            assert ";(thumbnail_image_begin)" not in member_nc
            assert ";(thumbnail_image_end)" not in member_nc
            assert member_nc.splitlines()[-1] == "M02"


def _chain_xy_length_mm(pts: np.ndarray) -> float:
    if pts.shape[0] < 2:
        return 0.0
    diffs = np.diff(pts[:, :2], axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def test_continuous_subpixel_tool_stamping_rotational_smoothness():
    """
    #70 Regression: `stamp_toolpath_into_stock` uses exact continuous 3D point-to-segment
    distance stamping rather than integer pixel-center snapping, eliminating radial staircase
    ruffling on circular rims and curved walls across all angles `theta`.
    """
    from coincam.kernels import bilinear_sample, stamp_toolpath_into_stock

    blank = BlankSetup(diameter=22.0, thickness=3.0, rim_margin=0.5, grid_resolution=0.02)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    r2_int = np.rint(((xx / grid.dx) ** 2) + ((yy / grid.dx) ** 2)).astype(np.int64)

    # Analytical 720-segment closed circular path at r = 8.0 mm, Z = -0.50 mm
    thetas = np.linspace(0.0, 2.0 * math.pi, 721, dtype=np.float64)
    r_path = 8.0
    z_path = -0.50
    circle_poly = np.column_stack(
        (r_path * np.cos(thetas), r_path * np.sin(thetas), np.full_like(thetas, z_path))
    ).astype(np.float32)

    # 1. Ball-nose 1.0 mm continuous stamping rotational invariance
    ball_tool = ToolDefinition(
        id="t_ball_1mm",
        name="1.0mm Ball",
        tool_number=1,
        tool_type=ToolType.BALL,
        diameter=1.0,
    )
    stock_ball = np.zeros(grid.shape, dtype=np.float32)
    stamp_toolpath_into_stock(stock_ball, circle_poly, grid=grid, tool=ball_tool)

    groove_band = (grid.radius_map >= 7.55) & (grid.radius_map <= 8.45)
    uniq_r2, inv_idx, counts = np.unique(r2_int[groove_band], return_inverse=True, return_counts=True)
    vals_band = stock_ball[groove_band].astype(np.float64)
    sum_v = np.bincount(inv_idx, weights=vals_band)
    sum_v2 = np.bincount(inv_idx, weights=vals_band * vals_band)
    rich_rings = counts >= 16
    assert int(np.count_nonzero(rich_rings)) >= 100
    means = sum_v[rich_rings] / counts[rich_rings]
    variances = np.maximum(0.0, sum_v2[rich_rings] / counts[rich_rings] - means * means)
    max_ring_std = float(np.sqrt(variances).max())
    assert max_ring_std < 0.002, f"Circular ball stamp showed pixel staircase std={max_ring_std:.6f} mm"

    sample_angles = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float64)
    x0_f, y0_f, dx_f = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)
    for r_probe in (7.65, 7.80, 8.00, 8.20, 8.35):
        zs_ring = np.array(
            [
                bilinear_sample(
                    stock_ball,
                    float(r_probe * math.cos(th)),
                    float(r_probe * math.sin(th)),
                    x0_f,
                    y0_f,
                    dx_f,
                )
                for th in sample_angles
            ],
            dtype=np.float64,
        )
        assert float(np.std(zs_ring)) < 0.002
        if abs(r_probe - 8.00) < 1e-6:
            assert abs(float(np.mean(zs_ring)) - z_path) < 0.001

    # 2. V-Engraving bit (0.10 mm tip, 30 deg included) rotational invariance
    v_tool = ToolDefinition(
        id="t_v_01",
        name="0.1mm 30deg V-Bit",
        tool_number=2,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=30.0,
    )
    stock_v = np.zeros(grid.shape, dtype=np.float32)
    stamp_toolpath_into_stock(stock_v, circle_poly, grid=grid, tool=v_tool)

    v_band = (grid.radius_map >= 7.84) & (grid.radius_map <= 8.16)
    _, inv_v, cnt_v = np.unique(r2_int[v_band], return_inverse=True, return_counts=True)
    vals_v = stock_v[v_band].astype(np.float64)
    sv = np.bincount(inv_v, weights=vals_v)
    sv2 = np.bincount(inv_v, weights=vals_v * vals_v)
    rich_v = cnt_v >= 16
    assert int(np.count_nonzero(rich_v)) >= 25
    mean_v = sv[rich_v] / cnt_v[rich_v]
    std_v_max = float(np.sqrt(np.maximum(0.0, sv2[rich_v] / cnt_v[rich_v] - mean_v * mean_v)).max())
    assert std_v_max < 0.002, f"Circular V-bit stamp showed angular staircase std={std_v_max:.6f} mm"


def test_zero_redundant_rim_micro_plunges_and_gouge_safety():
    """
    #70 Regression: Planning `WATERLINE_ROUGH`, `RASTER_FINISH`, `SPIRAL_FINISH`, and `REST_DETAIL`
    on a coin with `add_coin_rim=True` and interior relief features:
      a) Never gouges `target_z` or `z_cl` beyond `0.002 mm` numerical tolerance.
      b) Emits smooth analytical circular rim collars FIRST and trims interior scanlines so there is
         no storm of short `< 0.4 mm` chord-tip plunge-and-retract chains near `r_rim_contact`.
    """
    from coincam.kernels import (
        bilinear_sample,
        build_tool_kernel,
        compute_surface_contact_z,
        extract_tool_profile_params,
    )
    from coincam.toolpath import (
        AnalyticalRimSpec,
        _build_smooth_interior_target_z,
        evaluate_analytical_rim_cl,
    )

    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.03)
    side_setup = SideReliefSetup(
        enabled=True,
        source_type="procedural",
        relief_depth=0.80,
        face_depth=0.0,
        top_offset=0.10,
        add_coin_rim=True,
        rim_width=1.2,
        rim_height_ratio=1.0,
    )
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr_grid = grid.radius_map
    theta_grid = np.arctan2(yy, xx)
    # Smooth interior relief features (central star + concentric ring inside r <= 7.8 mm) surrounded
    # by a clean flat field out to the circular coin rim at r_inner = 9.8 mm
    norm_rel = np.clip(
        0.85 * np.clip(1.0 - (rr_grid / 4.5) ** 2, 0.0, 1.0) * (0.65 + 0.35 * np.cos(8.0 * theta_grid))
        + 0.45 * np.exp(-(((rr_grid - 6.2) / 0.55) ** 2)),
        0.0,
        1.0,
    ).astype(np.float32)
    target_z = build_target_surface_z(norm_rel, grid, side_setup)

    t_rough = ToolDefinition(
        id="t_r",
        name="3.175mm Flat",
        tool_number=1,
        tool_type=ToolType.FLAT,
        diameter=3.175,
    )
    t_ball = ToolDefinition(
        id="t_b",
        name="0.8mm Ball",
        tool_number=2,
        tool_type=ToolType.BALL,
        diameter=0.8,
    )
    t_vbit = ToolDefinition(
        id="t_v",
        name="0.2mm 30deg V-Bit",
        tool_number=3,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.20,
        included_angle_deg=30.0,
    )

    op_rough = OperationParams(
        id="op_rough",
        name="Roughing",
        tool_id=t_rough.id,
        strategy=StrategyType.WATERLINE_ROUGH,
        stepover=1.0,
        max_stepdown=0.35,
        stock_to_leave_z=0.05,
        stock_to_leave_xy=0.08,
    )
    op_raster = OperationParams(
        id="op_raster",
        name="Raster Finish",
        tool_id=t_ball.id,
        strategy=StrategyType.RASTER_FINISH,
        stepover=0.12,
        max_stepdown=0.25,
        smart_multi_depth=True,
    )
    op_spiral = OperationParams(
        id="op_spiral",
        name="Spiral Finish",
        tool_id=t_ball.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.12,
        max_stepdown=0.25,
        smart_multi_depth=True,
    )
    op_rest = OperationParams(
        id="op_rest",
        name="Rest Detail",
        tool_id=t_vbit.id,
        strategy=StrategyType.REST_DETAIL,
        stepover=0.05,
        max_stepdown=0.15,
        smart_multi_depth=True,
        skip_finished_areas=True,
        rest_threshold=0.02,
    )

    stock0 = np.zeros(grid.shape, dtype=np.float32)
    res_rough = plan_operation(op_rough, t_rough, target_z, stock0, grid, blank, side_setup=side_setup)
    res_raster = plan_operation(
        op_raster, t_ball, target_z, res_rough.stock_after, grid, blank, side_setup=side_setup
    )
    res_spiral = plan_operation(
        op_spiral, t_ball, target_z, res_rough.stock_after, grid, blank, side_setup=side_setup
    )
    res_rest = plan_operation(
        op_rest, t_vbit, target_z, res_raster.stock_after, grid, blank, side_setup=side_setup
    )

    r_cut = grid.cut_radius
    r_inner = r_cut - float(side_setup.rim_width)
    x0_f, y0_f, dx_f = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)

    cases = [
        ("WATERLINE_ROUGH", op_rough, t_rough, stock0, res_rough),
        ("RASTER_FINISH", op_raster, t_ball, res_rough.stock_after, res_raster),
        ("SPIRAL_FINISH", op_spiral, t_ball, res_rough.stock_after, res_spiral),
        ("REST_DETAIL", op_rest, t_vbit, res_raster.stock_after, res_rest),
    ]

    for label, op, tool, stock_in, res in cases:
        # (a) Zero gouging on `stock_after` and against exact `z_cl`
        gouge_target = float((target_z[grid.cut_mask] - res.stock_after[grid.cut_mask]).max())
        assert gouge_target <= 0.002, f"{label} gouged target_z by {gouge_target:.5f} mm"

        actively_cut = grid.cut_mask & (res.stock_after < (stock_in - 1e-5))
        assert np.any(actively_cut), f"{label} did not remove any material"
        gouge_allowance = float(
            ((target_z[actively_cut] + float(op.stock_to_leave_z)) - res.stock_after[actively_cut]).max()
        )
        assert gouge_allowance <= 0.002, f"{label} violated stock_to_leave_z by {gouge_allowance:.5f} mm"

        max_depth = float(abs(float(target_z.min())) + op.stock_to_leave_z + 0.15)
        cl_kernel = build_tool_kernel(
            tool=tool,
            dx=grid.dx,
            radial_allowance=op.stock_to_leave_xy,
            max_active_depth=max_depth,
            continuous_safety_pad=True,
        )
        rim_spec = AnalyticalRimSpec(
            r_inner=r_inner,
            z_rim_cl=float(op.stock_to_leave_z),
            r_cut=r_cut,
            has_outer_clamp=True,
            z_clamp_cl=float(op.stock_to_leave_z),
            tool=tool,
            radial_allowance=float(op.stock_to_leave_xy),
        )
        interior_target = _build_smooth_interior_target_z(target_z, grid, r_inner)
        z_cl_in = compute_surface_contact_z(
            (interior_target + np.float32(op.stock_to_leave_z)).astype(np.float32),
            cl_kernel.di,
            cl_kernel.dj,
            cl_kernel.dz,
        )
        z_cl = np.maximum(z_cl_in, evaluate_analytical_rim_cl(grid.radius_map, rim_spec)).astype(np.float32)

        cut_pts = np.array(
            [[m.x, m.y, m.z] for m in res.moves if m.kind == "cut"],
            dtype=np.float32,
        )
        assert cut_pts.shape[0] > 20
        r_pts = np.hypot(cut_pts[:, 0], cut_pts[:, 1])
        z_cl_in_sampled = np.array(
            [bilinear_sample(z_cl_in, float(p[0]), float(p[1]), x0_f, y0_f, dx_f) for p in cut_pts],
            dtype=np.float32,
        )
        z_cl_rim_exact = evaluate_analytical_rim_cl(np.maximum(0.0, r_pts - 2e-4), rim_spec)
        z_cl_exact = np.maximum(z_cl_in_sampled, z_cl_rim_exact)
        max_cl_violation = float((z_cl_exact - cut_pts[:, 2]).max())
        assert max_cl_violation <= 0.002, f"{label} cut move violated z_cl by {max_cl_violation:.5f} mm"

        # (b) Zero storm of short `< 0.4 mm` chord-tip plunge-and-retract chains near `r_rim_contact`
        t_code, r_shank, r_tip, half_ang_rad, a_xy = extract_tool_profile_params(tool, op.stock_to_leave_xy)
        z_near = float(np.median(z_cl_in[(grid.radius_map >= r_inner - 1.5) & (grid.radius_map < r_inner - 0.2)]))
        depth_rim = max(0.0, float(rim_spec.z_rim_cl) - z_near)
        if t_code == 0:  # FLAT
            r_eff = r_shank + a_xy
        elif t_code == 1:  # BALL
            r_b = r_shank
            r_eff = (math.sqrt(max(0.0, 2.0 * r_b * depth_rim - depth_rim * depth_rim)) if depth_rim < r_b else r_b) + a_xy
        else:
            r_eff = min(r_shank, r_tip + depth_rim * math.tan(half_ang_rad)) + a_xy
        r_rim_contact = max(0.5, r_inner - r_eff)
        rim_band_half = max(0.10, 0.8 * float(op.stepover))

        short_rim_chains = 0
        long_rim_chains = 0
        for ch in res.chains:
            if ch.points.shape[0] == 0:
                continue
            rs = np.hypot(ch.points[:, 0], ch.points[:, 1])
            if np.any(np.abs(rs - r_rim_contact) <= rim_band_half):
                xy_len = _chain_xy_length_mm(ch.points)
                if xy_len < 0.40:
                    short_rim_chains += 1
                elif xy_len > 15.0:
                    long_rim_chains += 1

        assert long_rim_chains >= 1, f"{label} missing continuous analytical circular rim collar chain"
        assert short_rim_chains <= 2, (
            f"{label} emitted {short_rim_chains} short (<0.4 mm) rim micro-plunge chains near r={r_rim_contact:.2f} mm"
        )


def test_smooth_interior_cliff_boss_and_unruffled_rest_detail():
    """
    #70 Regression: On a coin with a flat `-0.85 mm` field rising sharply across a curved circular
    cliff wall at `r = 6.0 mm` to `-0.15 mm`, running `WATERLINE_ROUGH` -> `RASTER_FINISH` -> `REST_DETAIL`:
      a) Produces an unruffled circular cliff wall & toe fillet with very low angular Z variance.
      b) `REST_DETAIL` cleans the cliff fillet with smooth continuous contour chains rather than
         dozens of tiny `< 0.15 mm` 1-to-2-point plunge nibbles.
    """
    from coincam.kernels import bilinear_sample

    blank = BlankSetup(diameter=22.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.025)
    side_setup = SideReliefSetup(
        enabled=True,
        source_type="procedural",
        relief_depth=0.85,
        face_depth=0.0,
        top_offset=0.15,
        add_coin_rim=True,
        rim_width=1.0,
        rim_height_ratio=1.0,
    )
    grid = create_coin_grid(blank)
    rr = grid.radius_map

    # Flat recessed field at -0.85 mm rising sharply across curved circular wall at r = 6.0 mm to -0.15 mm
    boss_wall = -0.85 + 0.70 * 0.5 * (1.0 - np.tanh((rr - 6.0) / 0.04))
    r_inner_rim = grid.cut_radius - float(side_setup.rim_width)  # 9.0 mm
    rim_wall = 0.5 * (1.0 + np.tanh((rr - r_inner_rim) / 0.03))
    target_z = np.maximum(boss_wall, -0.85 + 0.85 * rim_wall).astype(np.float32)
    target_z = np.where(grid.cut_mask, target_z, 0.0).astype(np.float32)

    t_rough = ToolDefinition(
        id="t_r2", name="2.0mm Flat", tool_number=1, tool_type=ToolType.FLAT, diameter=2.0
    )
    t_ball = ToolDefinition(
        id="t_b1", name="1.0mm Ball", tool_number=2, tool_type=ToolType.BALL, diameter=1.0
    )
    t_vbit = ToolDefinition(
        id="t_v01",
        name="0.1mm 20deg V-Bit",
        tool_number=3,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=20.0,
    )

    op_rough = OperationParams(
        id="c_rough",
        name="Rough",
        tool_id=t_rough.id,
        strategy=StrategyType.WATERLINE_ROUGH,
        stepover=0.75,
        max_stepdown=0.35,
        stock_to_leave_z=0.04,
        stock_to_leave_xy=0.06,
    )
    op_finish = OperationParams(
        id="c_finish",
        name="Raster Finish",
        tool_id=t_ball.id,
        strategy=StrategyType.RASTER_FINISH,
        stepover=0.12,
        max_stepdown=0.25,
        smart_multi_depth=True,
    )
    op_rest = OperationParams(
        id="c_rest",
        name="Rest Detail",
        tool_id=t_vbit.id,
        strategy=StrategyType.REST_DETAIL,
        stepover=0.04,
        max_stepdown=0.15,
        smart_multi_depth=True,
        skip_finished_areas=True,
        rest_threshold=0.015,
    )

    stock0 = np.zeros(grid.shape, dtype=np.float32)
    res_rough = plan_operation(op_rough, t_rough, target_z, stock0, grid, blank, side_setup=side_setup)
    res_finish = plan_operation(
        op_finish, t_ball, target_z, res_rough.stock_after, grid, blank, side_setup=side_setup
    )
    res_rest = plan_operation(
        op_rest, t_vbit, target_z, res_finish.stock_after, grid, blank, side_setup=side_setup
    )

    # Zero gouging across entire cut_mask
    assert float((target_z[grid.cut_mask] - res_finish.stock_after[grid.cut_mask]).max()) <= 0.002
    assert float((target_z[grid.cut_mask] - res_rest.stock_after[grid.cut_mask]).max()) <= 0.002

    # (a) Angular Z smoothness along curved cliff fillet & toe after pipeline completion
    #     (`RASTER_FINISH` smooths its 0.5mm-radius ball toe at r >= 6.32 mm; `REST_DETAIL` smooths
    #     the tight V-bit fillet all the way in to r = 6.18..6.60 mm with no coarse pixel staircase!)
    angles = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False, dtype=np.float64)
    x0_f, y0_f, dx_f = float(grid.xs[0]), float(grid.ys[0]), float(grid.dx)

    for r_ball_toe in (6.35, 6.45, 6.55):
        zs_fin = np.array(
            [
                bilinear_sample(
                    res_finish.stock_after,
                    float(r_ball_toe * math.cos(th)),
                    float(r_ball_toe * math.sin(th)),
                    x0_f,
                    y0_f,
                    dx_f,
                )
                for th in angles
            ],
            dtype=np.float64,
        )
        assert float(np.std(zs_fin)) < 0.015, (
            f"RASTER_FINISH left ruffled ball toe at r={r_ball_toe} mm (std={float(np.std(zs_fin)):.5f} mm)"
        )

    for r_fillet in (6.20, 6.28, 6.38, 6.50):
        zs_rst = np.array(
            [
                bilinear_sample(
                    res_rest.stock_after,
                    float(r_fillet * math.cos(th)),
                    float(r_fillet * math.sin(th)),
                    x0_f,
                    y0_f,
                    dx_f,
                )
                for th in angles
            ],
            dtype=np.float64,
        )
        assert float(np.std(zs_rst)) < 0.010, (
            f"REST_DETAIL left ruffled cliff fillet at r={r_fillet} mm (std={float(np.std(zs_rst)):.5f} mm)"
        )

    # Confirm V-bit actually cleared the ball-nose fillet at r = 6.20 mm deeper toward -0.85 mm
    z_fin_620 = float(
        np.mean(
            [
                bilinear_sample(res_finish.stock_after, float(6.20 * math.cos(th)), float(6.20 * math.sin(th)), x0_f, y0_f, dx_f)
                for th in angles
            ]
        )
    )
    z_rst_620 = float(
        np.mean(
            [
                bilinear_sample(res_rest.stock_after, float(6.20 * math.cos(th)), float(6.20 * math.sin(th)), x0_f, y0_f, dx_f)
                for th in angles
            ]
        )
    )
    assert z_rst_620 < z_fin_620 - 0.06, "REST_DETAIL failed to machine the uncut 1.0mm ball-nose cliff fillet"
    assert abs(z_rst_620 - (-0.85)) < 0.005, f"REST_DETAIL did not reach -0.85mm pocket floor at r=6.20mm (got {z_rst_620:.4f}mm)"

    # (b) Inspect REST_DETAIL chains around the boss cliff (5.5 <= r <= 6.8 mm) and outer rim fillet:
    #     smooth continuous contour chains (> 20 mm) and NO storm of tiny (< 0.15 mm) plunge nibbles!
    boss_chains = []
    tiny_boss_nibbles = 0
    tiny_total_nibbles = 0
    smooth_boss_contours = 0
    for ch in res_rest.chains:
        if ch.points.shape[0] == 0:
            continue
        xy_len = _chain_xy_length_mm(ch.points)
        if xy_len < 0.15:
            tiny_total_nibbles += 1
        rs = np.hypot(ch.points[:, 0], ch.points[:, 1])
        if np.any((rs >= 5.5) & (rs <= 6.8)):
            boss_chains.append(xy_len)
            if xy_len < 0.15:
                tiny_boss_nibbles += 1
            if xy_len >= 20.0:
                smooth_boss_contours += 1

    assert smooth_boss_contours >= 2, (
        f"Expected smooth continuous boss fillet contours (>=20 mm), got lengths={boss_chains}"
    )
    assert tiny_boss_nibbles <= 2, (
        f"REST_DETAIL emitted {tiny_boss_nibbles} tiny (<0.15 mm) plunge nibbles on cliff fillet!"
    )
    assert tiny_total_nibbles <= 2, (
        f"REST_DETAIL emitted {tiny_total_nibbles} total tiny (<0.15 mm) plunge nibbles across boss & rim fillets!"
    )


def test_top_down_frame_filling_thumbnail_and_frontend_capture():
    """
    #73 Regression:
      - Backend `render_coin_thumbnail_png_bytes()` renders an `800×600` RGBA PNG with the circular
        coin directly top-down, centered at `(400, 300)`, and spanning `>= 93%` (`>= 558 px`, ~`576 px`)
        of the `600 px` frame height.
      - `_normalize_client_thumbnail_to_rgba_800x600()` passes `800×600` client PNGs through 1:1
        without extra shrinking or padding.
      - Frontend `static/app.js` passes `node --input-type=module --check` and `captureViewportThumbnailBase64()`
        positions camera top-down at `(0, 0, dist)`, hides non-coin overlays, and restores state in `finally`.
    """
    import base64
    import shutil
    import subprocess

    from coincam.gcode import (
        THUMBNAIL_BG_RGBA,
        _normalize_client_thumbnail_to_rgba_800x600,
        render_coin_thumbnail_png_bytes,
    )

    project = build_default_project()
    project.blank.diameter = 32.0
    project.blank.grid_resolution = 0.10

    png_bytes = render_coin_thumbnail_png_bytes(project, "obverse", [])
    with Image.open(io.BytesIO(png_bytes)) as im:
        assert im.size == (800, 600)
        assert im.mode == "RGBA"
        arr = np.asarray(im)

    bg = np.array(THUMBNAIL_BG_RGBA, dtype=np.uint8)
    non_bg = np.any(arr != bg, axis=2)
    ys_nz, xs_nz = np.nonzero(non_bg)
    assert ys_nz.size > 100_000

    x_min, x_max = int(xs_nz.min()), int(xs_nz.max())
    y_min, y_max = int(ys_nz.min()), int(ys_nz.max())
    span_w = x_max - x_min + 1
    span_h = y_max - y_min + 1
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    assert abs(cx - 399.5) <= 2.0, f"Coin horizontally off-center: cx={cx:.2f}"
    assert abs(cy - 299.5) <= 2.0, f"Coin vertically off-center: cy={cy:.2f}"
    assert 558 <= span_h <= 596, f"Coin height {span_h}px outside [558, 596]px (>=93% of 600px)"
    assert 558 <= span_w <= 596, f"Coin width {span_w}px outside [558, 596]px (circular aspect)"

    # Exact 1:1 passthrough of an 800x600 client RGBA PNG
    b64_exact = base64.b64encode(png_bytes).decode("ascii")
    norm_exact = _normalize_client_thumbnail_to_rgba_800x600(b64_exact)
    assert norm_exact is not None and norm_exact.size == (800, 600)
    assert np.array_equal(np.asarray(norm_exact), arr)

    # Frontend ESM syntax check + VM behavioral verification of captureViewportThumbnailBase64()
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to verify static/app.js"
    app_js_path = Path(__file__).resolve().parent.parent / "static" / "app.js"
    app_js_src = app_js_path.read_bytes()

    chk = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_src,
        capture_output=True,
    )
    assert chk.returncode == 0, f"static/app.js syntax error: {chk.stderr.decode('utf-8', 'replace')}"

    vm_script = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const start = src.indexOf("function captureViewportThumbnailBase64()");
if (start < 0) throw new Error("captureViewportThumbnailBase64 not found");
let depth = 0, end = -1;
for (let i = start; i < src.length; i++) {
  if (src[i] === "{") depth++;
  else if (src[i] === "}") {
    depth--;
    if (depth === 0) { end = i + 1; break; }
  }
}
const fnCode = src.slice(start, end);

class Vec3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
  set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
  copy(v) { this.x = v.x; this.y = v.y; this.z = v.z; return this; }
  clone() { return new Vec3(this.x, this.y, this.z); }
}
class Quat {
  constructor(x = 0, y = 0, z = 0, w = 1) { this.x = x; this.y = y; this.z = z; this.w = w; }
  copy(q) { this.x = q.x; this.y = q.y; this.z = q.z; this.w = q.w; return this; }
  clone() { return new Quat(this.x, this.y, this.z, this.w); }
}
class Vec2 { constructor(x = 0, y = 0) { this.x = x; this.y = y; } }
class Box3 {
  constructor() { this.min = new Vec3(Infinity, Infinity, Infinity); this.max = new Vec3(-Infinity, -Infinity, -Infinity); }
  expandByObject(o) {
    if (o._bounds) {
      this.min.x = Math.min(this.min.x, o._bounds.minX);
      this.max.x = Math.max(this.max.x, o._bounds.maxX);
      this.min.y = Math.min(this.min.y, o._bounds.minY);
      this.max.y = Math.max(this.max.y, o._bounds.maxY);
      this.min.z = Math.min(this.min.z, o._bounds.minZ);
      this.max.z = Math.max(this.max.z, o._bounds.maxZ);
    }
  }
}

const coinMesh = { visible: true, _bounds: { minX: -20, maxX: 20, minY: -20, maxY: 20, minZ: -3, maxZ: 0 } };
const guideRing = { visible: true, isLine: true };
const coinGroup = { visible: true, children: [coinMesh, guideRing], updateMatrixWorld() {} };
const toolpathGroup = { visible: true };
const probeGroup = { visible: true };
const refGrid = { visible: true };
const axesHelper = { visible: true };
const hemiLight = { visible: true, isLight: true };
const keyLight = { visible: true, isLight: true };
const fillLight = { visible: true, isLight: true };
const scene = { children: [coinGroup, toolpathGroup, probeGroup, refGrid, hemiLight, keyLight, fillLight] };

let lookAtArgs = null;
const camera = {
  fov: 38,
  aspect: 1.6,
  zoom: 1.35,
  near: 0.2,
  far: 800,
  position: new Vec3(28, -36, 30),
  up: new Vec3(0, 0, 1),
  quaternion: new Quat(0.2, 0.3, 0.1, 0.9),
  rotation: new Vec3(0.4, -0.2, 0.1),
  lookAt(x, y, z) { lookAtArgs = [x, y, z]; this.quaternion.set ? null : (this.quaternion.x = 0); },
  updateMatrixWorld() {},
  updateProjectionMatrix() {},
};
let controlsUpdated = false;
const controls = { target: new Vec3(2, -1, -0.5), update() { controlsUpdated = true; } };

const renderSnapshots = [];
const setSizeCalls = [];
let curW = 1280, curH = 800, curPR = 2;
const renderer = {
  domElement: { width: 2560, height: 1600, clientWidth: 1280, clientHeight: 800 },
  getPixelRatio() { return curPR; },
  setPixelRatio(pr) { curPR = pr; },
  getSize(v) { v.x = curW; v.y = curH; return v; },
  setSize(w, h, updateStyle) { curW = w; curH = h; setSizeCalls.push([w, h, updateStyle]); },
  render() {
    renderSnapshots.push({
      camPos: camera.position.clone(),
      camUp: camera.up.clone(),
      aspect: camera.aspect,
      pr: curPR,
      w: curW,
      h: curH,
      coinVis: coinGroup.visible && coinMesh.visible,
      ringVis: guideRing.visible,
      tpVis: toolpathGroup.visible,
      probeVis: probeGroup.visible,
      gridVis: refGrid.visible,
      lightsVis: hemiLight.visible && keyLight.visible && fillLight.visible,
    });
  },
};

const document = {
  createElement(tag) {
    if (tag !== "canvas") throw new Error("unexpected tag " + tag);
    return {
      width: 0,
      height: 0,
      getContext() { return { fillStyle: "", fillRect() {}, drawImage() {} }; },
      toDataURL() { return "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="; },
    };
  },
};

const sandbox = {
  THREE: { Vector2: Vec2, Box3, MathUtils: { degToRad: (d) => (d * Math.PI) / 180 } },
  renderer, scene, camera, controls,
  coinGroup, toolpathGroup, probeGroup, refGrid, axesHelper,
  hemiLight, keyLight, fillLight,
  state: { project: { blank: { diameter: 40, thickness: 3 } } },
  document,
};
vm.createContext(sandbox);
vm.runInContext(fnCode, sandbox);
const outB64 = sandbox.captureViewportThumbnailBase64();
const expectedDist = (20 / 0.96) / Math.tan((38 * Math.PI) / 360);
const snap = renderSnapshots[0];
const restoreSnap = renderSnapshots[renderSnapshots.length - 1];
const result = {
  okB64: typeof outB64 === "string" && outB64.length > 10,
  snapCount: renderSnapshots.length,
  topDownX: snap.camPos.x,
  topDownY: snap.camPos.y,
  distErr: Math.abs(snap.camPos.z - expectedDist),
  upY: snap.camUp.y,
  lookAtArgs,
  aspect: snap.aspect,
  coinVis: snap.coinVis,
  overlaysHidden: !snap.ringVis && !snap.tpVis && !snap.probeVis && !snap.gridVis,
  lightsVis: snap.lightsVis,
  restoreLiveRender: renderSnapshots.length === 2 && restoreSnap.w === 1280 && restoreSnap.h === 800 && restoreSnap.tpVis && restoreSnap.ringVis,
  controlsUpdated,
  allStyleFalse: setSizeCalls.every((c) => c[2] === false),
  restoredCam: camera.position.x === 28 && camera.position.y === -36 && camera.position.z === 30,
  restoredUp: camera.up.z === 1 && camera.up.y === 0,
  restoredSize: curW === 1280 && curH === 800 && curPR === 2,
  restoredVis: toolpathGroup.visible && probeGroup.visible && refGrid.visible && guideRing.visible,
};
process.stdout.write(JSON.stringify(result));
"""
    vm_run = subprocess.run(
        [node_bin, "-e", vm_script, str(app_js_path)],
        capture_output=True,
        text=True,
    )
    assert vm_run.returncode == 0, f"VM check failed: {vm_run.stderr}"
    res_vm = json.loads(vm_run.stdout)
    assert res_vm["okB64"] is True
    assert res_vm["snapCount"] == 2
    assert res_vm["restoreLiveRender"] is True
    assert res_vm["topDownX"] == 0 and res_vm["topDownY"] == 0
    assert res_vm["distErr"] < 1e-6
    assert res_vm["upY"] == 1
    assert res_vm["lookAtArgs"] == [0, 0, 0]
    assert abs(res_vm["aspect"] - (800.0 / 600.0)) < 1e-6
    assert res_vm["coinVis"] is True
    assert res_vm["overlaysHidden"] is True
    assert res_vm["lightsVis"] is True
    assert res_vm["controlsUpdated"] is False
    assert res_vm["allStyleFalse"] is True
    assert res_vm["restoredCam"] is True
    assert res_vm["restoredUp"] is True
    assert res_vm["restoredSize"] is True
    assert res_vm["restoredVis"] is True


def test_subset_gcode_export_selected_ops_and_only_cached():
    """
    #77 / #81 / #91 Regression:
      - `POST /api/export-gcode` and `POST /api/download-gcode` with `only_cached=True` return `400`
        when no toolpaths have been generated yet, without computing toolpaths or mutating `op.enabled`.
      - With cached multi-op toolpaths, `selected_op_ids` exports ONLY the selected subset in
        operation order, updating `;@MKR|TOOL`, `;@MKR|TIME`, and `;@MKR|TOOLPATH` (`1..K`) cleanly
        while leaving `op.enabled` untouched on both the request payload and `SESSION.project`.
    """
    client = TestClient(app)

    project = build_default_project()
    project.blank.diameter = 16.0
    project.blank.grid_resolution = 0.20
    project.obverse.face_depth = 0.10
    project.post.include_thumbnail = False
    project.post.tool_change_mode = "m6_combined"

    # Keep first 3 distinct operations enabled (Face Top [T1], Rough [T1], Finish [T2])
    ops = project.operations_obverse
    assert len(ops) >= 3
    for idx, op in enumerate(ops):
        op.enabled = idx < 3
        if idx == 1:
            op.stepover = max(op.stepover, 1.0)
        elif idx == 2:
            op.stepover = max(op.stepover, 0.35)

    proj_dict = project.model_dump(mode="json")
    op_ids_enabled = [op["id"] for op in proj_dict["operations_obverse"] if op["enabled"]]
    assert len(op_ids_enabled) == 3

    # 1. `only_cached=True` before `/api/generate-toolpaths` must return 400
    r_uncached = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "selected_op_ids": [op_ids_enabled[2]],
            "only_cached": True,
        },
    )
    assert r_uncached.status_code == 400
    assert "cache" in r_uncached.json()["detail"].lower()

    r_dl_uncached = client.post(
        "/api/download-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "selected_op_ids": [op_ids_enabled[2]],
            "only_cached": True,
        },
    )
    assert r_dl_uncached.status_code == 400

    # 2. Populate toolpath cache
    r_gen = client.post(
        "/api/generate-toolpaths",
        json={"project": proj_dict, "side": "obverse", "force_regenerate": True},
    )
    assert r_gen.status_code == 200
    assert len(server_mod.SESSION.cached_results.get("obverse", [])) == 3

    # Full 3-op export baseline
    r_full = client.post(
        "/api/export-gcode",
        json={"project": proj_dict, "side": "obverse", "only_cached": True},
    )
    assert r_full.status_code == 200
    full_nc = r_full.json()["files"][0]["content"]
    full_tp_lines = [ln for ln in full_nc.splitlines() if ln.startswith(";@MKR|TOOLPATH|")]
    assert len(full_tp_lines) == 3
    full_time_line = next(ln for ln in full_nc.splitlines() if ln.startswith(";@MKR|TIME|seconds="))
    full_time_sec = float(full_time_line.split("seconds=", 1)[1])

    # 3. Subset export of ONLY the 3rd op (`op_ids_enabled[2]`) via `/api/export-gcode` & `/api/download-gcode`
    target_op = proj_dict["operations_obverse"][2]
    target_tool = next(t for t in proj_dict["tools"] if t["id"] == target_op["tool_id"])
    t_num_expected = int(target_tool["tool_number"])

    r_sub = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "selected_op_ids": [target_op["id"]],
            "only_cached": True,
        },
    )
    assert r_sub.status_code == 200
    sub_nc = r_sub.json()["files"][0]["content"]

    sub_tool_lines = [ln for ln in sub_nc.splitlines() if ln.startswith(";@MKR|TOOL|")]
    assert len(sub_tool_lines) == 1
    assert f";@MKR|TOOL|number={t_num_expected}|" in sub_tool_lines[0]

    sub_tp_lines = [ln for ln in sub_nc.splitlines() if ln.startswith(";@MKR|TOOLPATH|")]
    assert len(sub_tp_lines) == 1
    assert sub_tp_lines[0].startswith(f";@MKR|TOOLPATH|number=1|tool_number={t_num_expected}|")
    assert target_op["name"] in sub_tp_lines[0]
    assert proj_dict["operations_obverse"][0]["name"] not in sub_nc
    assert proj_dict["operations_obverse"][1]["name"] not in sub_nc

    sub_time_line = next(ln for ln in sub_nc.splitlines() if ln.startswith(";@MKR|TIME|seconds="))
    sub_time_sec = float(sub_time_line.split("seconds=", 1)[1])
    assert 0.0 < sub_time_sec < full_time_sec

    r_dl_sub = client.post(
        "/api/download-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "selected_op_ids": [target_op["id"]],
            "only_cached": True,
        },
    )
    assert r_dl_sub.status_code == 200
    assert r_dl_sub.content.decode("utf-8") == sub_nc

    # Verify zero mutation of `op.enabled` on session project
    sess_enabled = [op.enabled for op in server_mod.SESSION.project.operations_obverse[:3]]
    assert sess_enabled == [True, True, True]

    # Empty/non-matching `selected_op_ids` returns 400
    r_empty_sel = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "selected_op_ids": ["nonexistent_op_id"],
            "only_cached": True,
        },
    )
    assert r_empty_sel.status_code == 400


def test_rest_detail_no_smart_multidepth_spike_free_and_plunge_routing():
    """
    Regression test for `#173`–`#177` (Rest-Only Micro-Engraving with `rest_machining=True`,
    `smart_multi_depth=False` after a larger ball-nose pass on steep curved + straight cliff walls):
    1. Direct unit check on `_enforce_polyline_gouge_safe_z_numba`: chord straddling a `0.005 mm`
       vertical cliff clamps up to `max(zm)` without catapulting the upper cliff vertex above `max(z_cl)`.
    2. End-to-end `REST_DETAIL` (`0.794 mm` flat endmill, `rest_machining=True`, `smart_multi_depth=False`,
       `stock_to_leave_z=0.05`, `stock_to_leave_xy=0.05`) on fine subgrid-active resolution (`dx=0.01 mm`,
       `stride=2`) following `FACE_TOP` (`3.175 mm` flat) + `SPIRAL_FINISH` (`2.0 mm` ball-nose):
       - Zero `cut` moves exceed `max(z_cl) + 1e-4` (no vertical air spikes above plateau/rim).
       - Zero wild sawtooth Z oscillations (`\\/`/`/\\` cliff jumps) along curved cheek and straight
         T-visor cliff contours, and clean removal of the `2.0 mm` ball-fillet stock wedge at wall toes.
       - Sloped-wall intermediate `z_iso` contour chains execute in monotonic top-down Z order (`z_hi -> z_lo`).
       - `server_mod._pack_moves_for_client` routes `"plunge"` moves to `rapid_b64` (never `cut_b64`),
         while `export_side_gcode` still emits safe feed-rate `G1` plunges for every plunge move.
    """
    import base64
    import re

    from coincam.kernels import bilinear_sample, build_tool_kernel, compute_surface_contact_z
    from coincam.toolpath import (
        _enforce_polyline_gouge_safe_z_numba,
        _generate_steep_cliff_and_fillet_contours,
    )

    # -------------------------------------------------------------------------
    # 1. Direct `_enforce_polyline_gouge_safe_z_numba` Cliff-Chord Catapult Check
    # -------------------------------------------------------------------------
    dx_fine = 0.005
    nx_u, ny_u = 60, 60
    x0_u, y0_u = -0.15, -0.15
    z_cl_cliff = np.full((ny_u, nx_u), -1.20, dtype=np.float32)
    # Sharp 1-pixel (0.005 mm) vertical cliff at x <= 0.005 rising to -0.30 mm plateau
    xs_u = x0_u + np.arange(nx_u, dtype=np.float32) * dx_fine
    z_cl_cliff[:, xs_u <= 0.005] = -0.30

    # Chord from cliff top (x=0.0, z=-0.3245) to floor (x=0.045, z=-1.0392) plus upstream neighbor
    pts_test = np.array(
        [
            [-0.040, 0.0, -0.3000],
            [0.000, 0.0, -0.3245],
            [0.045, 0.0, -1.0392],
            [0.090, 0.0, -1.1950],
        ],
        dtype=np.float32,
    )
    _enforce_polyline_gouge_safe_z_numba(pts_test, z_cl_cliff, x0_u, y0_u, dx_fine)

    max_allowed_z = float(z_cl_cliff.max()) + 1e-4  # -0.2999 mm
    assert float(pts_test[:, 2].max()) <= max_allowed_z, (
        f"_enforce_polyline_gouge_safe_z_numba catapulted vertex to Z={pts_test[:, 2].max():.5f} > {max_allowed_z:.5f}!"
    )
    # Every dense interior sample along every chord must remain 100% gouge-safe
    for k in range(pts_test.shape[0] - 1):
        for q in np.linspace(0.0, 1.0, 129):
            mx = float((1.0 - q) * pts_test[k, 0] + q * pts_test[k + 1, 0])
            my = float((1.0 - q) * pts_test[k, 1] + q * pts_test[k + 1, 1])
            mz = float((1.0 - q) * pts_test[k, 2] + q * pts_test[k + 1, 2])
            zm = float(bilinear_sample(z_cl_cliff, mx, my, x0_u, y0_u, dx_fine))
            assert mz >= zm - 1e-4, f"Chord gouged z_cl at q={q:.3f}: mz={mz:.5f} < zm={zm:.5f}"

    # -------------------------------------------------------------------------
    # 2. Steep Curved Boss + Straight T-Visor Slot + Sloped Ramp (`dx=0.01`, `stride=2`)
    # -------------------------------------------------------------------------
    blank = BlankSetup(diameter=16.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.01)
    grid = create_coin_grid(blank)
    setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=1.1,
        face_depth=0.25,
        top_offset=0.10,
        relief_depth=0.90,
        smoothing_sigma=0.0,
    )
    # Interior plateau Z = -0.35 mm, floor Z = -1.25 mm, rim Z = -0.25 mm
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)
    r_inner = grid.cut_radius - setup.rim_width

    norm_relief = np.zeros(grid.shape, dtype=np.float32)
    # Curved shield/helmet boss (radius 4.6 mm) with sharp vertical outer cliff
    boss_mask = rr <= 4.6
    norm_relief[boss_mask] = 1.0
    # Straight vertical T-visor slot cut all the way to floor (-1.25 mm) through the boss
    visor_vert = (np.abs(xx) <= 0.95) & (yy >= -3.8) & (yy <= 2.2)
    visor_horiz = (np.abs(xx) <= 3.3) & (yy >= 1.0) & (yy <= 2.4)
    norm_relief[visor_vert | visor_horiz] = 0.0
    # Genuinely sloped ramp lobe (`grad ~ 1.35`, between 0.80 and 2.2) in -Y crescent so sloped `z_iso` levels exist
    ramp_band = (yy <= -4.6) & (yy >= -5.35) & (np.abs(xx) <= 2.4) & (rr <= r_inner - 0.3)
    ramp_val = np.clip(1.0 - ((-4.6 - yy) / 0.70), 0.0, 1.0)
    norm_relief[ramp_band] = np.maximum(norm_relief[ramp_band], ramp_val[ramp_band].astype(np.float32))

    target_z = build_target_surface_z(norm_relief, grid, setup)

    t_flat_big = ToolDefinition(
        id="t_face", name="3.175mm Flat", tool_number=1, tool_type=ToolType.FLAT, diameter=3.175
    )
    t_ball_200 = ToolDefinition(
        id="t_ball2", name="2.0mm Ball", tool_number=2, tool_type=ToolType.BALL, diameter=2.0
    )
    t_flat_micro = ToolDefinition(
        id="t_micro",
        name='1/32" (0.794mm) Flat Micro',
        tool_number=3,
        tool_type=ToolType.FLAT,
        diameter=0.794,
        feed_rate=420.0,
        plunge_rate=135.0,
    )

    stock0 = np.zeros(grid.shape, dtype=np.float32)

    op_face = OperationParams(
        id="op_face",
        name="0. Face Blank Top",
        tool_id=t_flat_big.id,
        strategy=StrategyType.FACE_TOP,
        stepover=1.4,
        max_stepdown=0.30,
    )
    res_face = plan_operation(
        op_face, t_flat_big, target_z, stock0, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )

    # 2.0mm ball-nose pass leaves ~0.55..0.62mm uncut fillet wedge at every vertical wall toe
    op_ball = OperationParams(
        id="op_ball",
        name="1. 2.0mm Ball Finish",
        tool_id=t_ball_200.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.28,
        max_stepdown=0.50,
        stock_to_leave_z=0.05,
        stock_to_leave_xy=0.05,
        rest_machining=True,
        smart_multi_depth=False,
    )
    res_ball = plan_operation(
        op_ball, t_ball_200, target_z, res_face.stock_after, grid, blank, face_depth=setup.face_depth, side_setup=setup
    )

    # User scenario: Rest-only micro-engrave (`0.794mm` flat) with `rest_machining=True` & `smart_multi_depth=False`
    op_rest = OperationParams(
        id="op_rest_nosmd",
        name="2. Rest-Only Micro-Engrave 1/32 Square",
        tool_id=t_flat_micro.id,
        strategy=StrategyType.REST_DETAIL,
        stepover=0.32,
        max_stepdown=0.05,
        feed_xy=420.0,
        feed_z=135.0,
        stock_to_leave_z=0.05,
        stock_to_leave_xy=0.05,
        rest_machining=True,
        smart_multi_depth=False,
        skip_finished_areas=True,
        rest_threshold=0.02,
    )
    res_rest = plan_operation(
        op_rest,
        t_flat_micro,
        target_z,
        res_ball.stock_after,
        grid,
        blank,
        face_depth=setup.face_depth,
        side_setup=setup,
    )

    # Compute exact `z_cl` ceiling for `t_flat_micro` with `stock_to_leave_xy=0.05`, `stock_to_leave_z=0.05`
    eff_target_z = (target_z + op_rest.stock_to_leave_z).astype(np.float32)
    cl_kern = build_tool_kernel(
        t_flat_micro, grid.dx, radial_allowance=op_rest.stock_to_leave_xy, continuous_safety_pad=True
    )
    z_cl_micro = compute_surface_contact_z(eff_target_z, cl_kern.di, cl_kern.dj, cl_kern.dz)
    interior_z_cl_max = float(z_cl_micro[grid.cut_mask].max())  # -0.20 mm (rim top -0.25 + 0.05)
    boss_z_cl_max = float(z_cl_micro[grid.radius_map <= (r_inner - 0.5)].max())  # -0.30 mm (-0.35 + 0.05)

    cut_moves = [m for m in res_rest.moves if m.kind == "cut"]
    assert len(cut_moves) > 50, "Expected non-empty REST_DETAIL cut moves on 2.0mm ball-fillet stock!"

    # 2a. Zero `cut` moves exceed `max(z_cl) + 1e-4` (and interior cuts never spike above boss plateau `-0.30`)
    max_cut_z = max(float(m.z) for m in cut_moves)
    assert max_cut_z <= interior_z_cl_max + 1e-4, (
        f"REST_DETAIL cut move spiked above max(z_cl)={interior_z_cl_max:.4f} to Z={max_cut_z:.4f}!"
    )
    inner_cut_zs = [
        float(m.z) for m in cut_moves if math.hypot(float(m.x), float(m.y)) <= (r_inner - 0.6)
    ]
    assert len(inner_cut_zs) > 30
    assert max(inner_cut_zs) <= boss_z_cl_max + 1e-4, (
        f"Interior REST_DETAIL cut move spiked above boss z_cl={boss_z_cl_max:.4f} to Z={max(inner_cut_zs):.4f}!"
    )

    # Gouge-freedom on `stock_after` vs `eff_target_z` (accounting for FACE_TOP having already skimmed
    # the outer `-0.25 mm` rim flat before `stock_to_leave_z=0.05` relief ops ran)
    rest_self_gouge = (np.minimum(eff_target_z, res_ball.stock_after) - res_rest.stock_after)[grid.cut_mask]
    assert float(rest_self_gouge.max()) < 0.02, (
        f"REST_DETAIL cut below effective target surface by {rest_self_gouge.max():.4f} mm!"
    )
    inner_gouge = (eff_target_z - res_rest.stock_after)[grid.radius_map <= (r_inner - 0.10)]
    assert float(inner_gouge.max()) < 0.02, (
        f"REST_DETAIL gouged interior effective target surface by {inner_gouge.max():.4f} mm!"
    )

    # 2b. Zero wild sawtooth Z oscillations along contiguous cut chains + clean ball-fillet toe removal
    cut_runs: list[np.ndarray] = []
    cur_run: list[tuple[float, float, float]] = []
    for mv in res_rest.moves:
        if mv.kind == "cut":
            cur_run.append((float(mv.x), float(mv.y), float(mv.z)))
        else:
            if len(cur_run) >= 6:
                cut_runs.append(np.array(cur_run, dtype=np.float32))
            cur_run = []
    if len(cur_run) >= 6:
        cut_runs.append(np.array(cur_run, dtype=np.float32))
    assert len(cut_runs) >= 3

    wild_sawtooth_flips = 0
    for run_pts in cut_runs:
        dz = np.diff(run_pts[:, 2])
        # Count back-and-forth cliff jumps where consecutive steps swing > 0.12 mm in opposite directions
        for idx in range(len(dz) - 1):
            if abs(float(dz[idx])) > 0.12 and abs(float(dz[idx + 1])) > 0.12 and (dz[idx] * dz[idx + 1] < 0):
                wild_sawtooth_flips += 1
    assert wild_sawtooth_flips == 0, (
        f"Detected {wild_sawtooth_flips} wild sawtooth Z cliff oscillations in REST_DETAIL!"
    )

    # Verify ball-fillet stock wedge at outer curved boss toe (r in [4.6 + 0.46, 4.6 + 0.92], away from ramp/visor)
    # was thick before `res_rest` and cleanly removed by `res_rest` without uncut scallop lobes!
    curved_toe_zone = (
        (rr >= 5.06)
        & (rr <= 5.50)
        & (yy >= -2.5)
        & (yy <= 2.5)
        & (np.abs(xx) >= 2.0)
    )
    assert int(curved_toe_zone.sum()) > 200
    pre_fillet_excess = (res_ball.stock_after - eff_target_z)[curved_toe_zone]
    post_fillet_excess = (res_rest.stock_after - eff_target_z)[curved_toe_zone]
    assert float(pre_fillet_excess.max()) > 0.30, "Expected 2.0mm ball-nose to leave >0.30mm toe fillet!"
    assert float(post_fillet_excess.mean()) < 0.03, (
        f"Curved boss toe still has uncut ball-fillet stock (mean={post_fillet_excess.mean():.4f}mm)!"
    )
    assert float((post_fillet_excess > 0.05).mean()) == 0.0, (
        "Curved boss toe has periodic uncut scallop lobes (>0.05mm residual stock)!"
    )

    # 2c. Top-down Z-level ordering on steep/sloped wall contours (`z_hi -> z_lo`)
    raw_rest_mask = (res_ball.stock_after - eff_target_z) > op_rest.rest_threshold
    steep_chains, _ = _generate_steep_cliff_and_fillet_contours(
        z_surface=z_cl_micro,
        z_cl_guard=z_cl_micro,
        grid=grid,
        role="finish",
        stepover=op_rest.stepover,
        max_stepdown=op_rest.max_stepdown,
        r_max=5.90,
        rim_spec=None,
        raw_rest_mask=raw_rest_mask,
        pass_group=10,
        smart_multi_depth=False,
        tool=t_flat_micro,
    )
    assert len(steep_chains) >= 2
    # Group chains by `pass_group`; verify pass_groups are strictly non-decreasing in list order,
    # and all group median Zs descend monotonically top-down (`z_hi -> z_lo`)!
    pass_groups_seq = [ch.pass_group for ch in steep_chains]
    assert pass_groups_seq == sorted(pass_groups_seq), "Contour pass_groups must stay in monotonic execution order!"

    all_group_zs: list[float] = []
    elevated_group_zs: list[float] = []
    seen_grps: list[int] = []
    for ch in steep_chains:
        if ch.pass_group not in seen_grps:
            grp_pts = np.vstack([c.points for c in steep_chains if c.pass_group == ch.pass_group])
            med_z = float(np.median(grp_pts[:, 2]))
            all_group_zs.append(med_z)
            # Elevated sloped-wall `z_iso` levels sit strictly above the `-1.20 mm` pocket floor
            if med_z > -1.16:
                elevated_group_zs.append(med_z)
            seen_grps.append(ch.pass_group)
    assert len(elevated_group_zs) >= 5, f"Expected >=5 elevated sloped-wall z_iso levels, got {elevated_group_zs}"
    for i in range(len(all_group_zs) - 1):
        assert all_group_zs[i] >= all_group_zs[i + 1] - 0.005, (
            f"Z-levels scrambled bottom-up instead of top-down: {all_group_zs}"
        )

    # 2d. `_pack_moves_for_client` routes `"plunge"` to `rapid_b64` (NOT `cut_b64`),
    #     while `export_side_gcode` still emits feed-rate `G1` plunges!
    plunge_indices = [k for k in range(1, len(res_rest.moves)) if res_rest.moves[k].kind == "plunge"]
    assert len(plunge_indices) >= 1, "Expected >=1 plunge move in REST_DETAIL operation!"

    packed = server_mod._pack_moves_for_client(res_rest)
    expected_cut_segs = sum(
        1 for m in res_rest.moves[1:] if m.kind == "cut" and m.role != "pre_relief"
    )
    expected_rapid_segs = sum(1 for m in res_rest.moves[1:] if m.kind != "cut")
    assert packed["cut_seg_count"] == expected_cut_segs
    assert packed["rapid_seg_count"] == expected_rapid_segs

    cut_floats = np.frombuffer(base64.b64decode(packed["cut_b64"]), dtype=np.float32).reshape(-1, 6)
    rapid_floats = np.frombuffer(base64.b64decode(packed["rapid_b64"]), dtype=np.float32).reshape(-1, 6)
    assert cut_floats.shape[0] == expected_cut_segs
    assert rapid_floats.shape[0] == expected_rapid_segs
    # Every start & end Z in `cut_b64` must be strictly <= max(z_cl) + 1e-4 (zero air-plunge spikes in cyan mesh!)
    assert float(max(cut_floats[:, 2].max(), cut_floats[:, 5].max())) <= interior_z_cl_max + 1e-4

    # Verify first plunge segment appears verbatim inside `rapid_floats` and NOT inside `cut_floats`
    p_idx = plunge_indices[0]
    m_prev, m_plunge = res_rest.moves[p_idx - 1], res_rest.moves[p_idx]
    plunge_vec = np.array(
        [m_prev.x, m_prev.y, m_prev.z, m_plunge.x, m_plunge.y, m_plunge.z], dtype=np.float32
    )
    assert np.any(np.all(np.isclose(rapid_floats, plunge_vec, atol=1e-5), axis=1)), (
        "Expected plunge segment to be packed into rapid_b64!"
    )
    assert not np.any(np.all(np.isclose(cut_floats, plunge_vec, atol=1e-5), axis=1)), (
        "Plunge segment must NOT be packed into cut_b64!"
    )

    # Verify `export_side_gcode` still emits safe feed-rate `G1` plunges (`F135.0`), never `G0 Z` plunges into stock
    proj = CoinProject(
        name="Rest Spike Check",
        blank=blank,
        obverse=setup,
        tools=[t_flat_big, t_ball_200, t_flat_micro],
        operations_obverse=[op_rest],
        autolevel=AutoLevelConfig(mode=AutoLevelMode.NONE, z_probe_enabled=False),
    )
    nc_files = export_side_gcode(proj, "obverse", [res_rest])
    assert len(nc_files) == 1
    nc_txt = nc_files[0].content
    plunge_z_str = f"Z{m_plunge.z:.4f}"
    plunge_f_str = f"F{op_rest.feed_z:.1f}"
    assert re.search(rf"^G1\s+.*{re.escape(plunge_z_str)}\b.*{re.escape(plunge_f_str)}\b", nc_txt, re.MULTILINE) is not None, (
        f"Expected G1 feedrate plunge to {plunge_z_str} at {plunge_f_str} in exported G-code!"
    )
    assert re.search(rf"^G0\s+.*{re.escape(plunge_z_str)}\b", nc_txt, re.MULTILINE) is None


def test_cut_direction_models_inheritance_and_legacy_project_compat():
    """
    Verify:
    1. `BlankSetup.default_cut_direction` defaults to `"normal"` and `OperationParams.cut_direction`
       defaults to `"default"`.
    2. `resolve_cut_direction(op, blank)` resolves accurately across all 6 combinations of
       `blank.default_cut_direction` (`"normal"`, `"reverse"`) × `op.cut_direction`
       (`"default"`, `"normal"`, `"reverse"`), including overriding back to `"normal"` when
       `blank.default_cut_direction == "reverse"`, plus `blank=None` fallback.
    3. Legacy `CoinProject` JSON payloads without `default_cut_direction` or `cut_direction`
       (including real `.coincam_cache/project.json` read-only) validate cleanly with `"normal"`
       and `"default"`.
    """
    from coincam.models import resolve_cut_direction
    from coincam.server import _is_untouched_default_reverse_ops, _ops_equal_ignoring_id

    b_default = BlankSetup()
    assert b_default.default_cut_direction == "normal"

    op_default = OperationParams(
        id="op_t", name="Test Op", tool_id="t1", strategy=StrategyType.SPIRAL_FINISH
    )
    assert op_default.cut_direction == "default"
    assert resolve_cut_direction(op_default, None) == "normal"

    expected_matrix = {
        ("normal", "default"): "normal",
        ("normal", "normal"): "normal",
        ("normal", "reverse"): "reverse",
        ("reverse", "default"): "reverse",
        ("reverse", "normal"): "normal",
        ("reverse", "reverse"): "reverse",
    }
    for (blank_dir, op_dir), expected_eff in expected_matrix.items():
        b_cfg = BlankSetup(default_cut_direction=blank_dir)
        op_cfg = op_default.model_copy(update={"cut_direction": op_dir})
        actual_eff = resolve_cut_direction(op_cfg, b_cfg)
        assert actual_eff == expected_eff, (
            f"resolve_cut_direction(blank={blank_dir!r}, op={op_dir!r}) -> {actual_eff!r}, "
            f"expected {expected_eff!r}"
        )

    # Strip new fields from a serialized CoinProject to simulate legacy project.json
    legacy_raw = build_default_project().model_dump(mode="json")
    legacy_raw["blank"].pop("default_cut_direction", None)
    for key in ("operations_obverse", "operations_reverse"):
        for op_dict in legacy_raw[key]:
            op_dict.pop("cut_direction", None)

    loaded_legacy = CoinProject.model_validate(legacy_raw)
    assert loaded_legacy.blank.default_cut_direction == "normal"
    assert len(loaded_legacy.operations_obverse) > 0
    assert all(o.cut_direction == "default" for o in loaded_legacy.operations_obverse)
    assert all(o.cut_direction == "default" for o in loaded_legacy.operations_reverse)
    assert _is_untouched_default_reverse_ops(loaded_legacy) is True

    # Verify _ops_equal_ignoring_id distinguishes cut_direction changes
    mod_ops = [o.model_copy(deep=True) for o in loaded_legacy.operations_obverse]
    assert _ops_equal_ignoring_id(loaded_legacy.operations_obverse, mod_ops) is True
    mod_ops[0].cut_direction = "reverse"
    assert _ops_equal_ignoring_id(loaded_legacy.operations_obverse, mod_ops) is False

    # Read-only check against actual `.coincam_cache/project.json` if present
    real_proj_file = CACHE_DIR / "project.json"
    if real_proj_file.is_file():
        real_raw = json.loads(real_proj_file.read_text(encoding="utf-8"))
        validated_real = CoinProject.model_validate(real_raw)
        assert validated_real.blank.default_cut_direction in ("normal", "reverse")
        for o in validated_real.operations_obverse + validated_real.operations_reverse:
            assert o.cut_direction in ("default", "normal", "reverse")


def _signed_angular_sweep_rad(pts: np.ndarray, cx: float = 0.0, cy: float = 0.0) -> float:
    """Unwrapped signed polar angular sweep around (cx, cy): > 0 is CCW, < 0 is CW."""
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx).astype(np.float64)
    dang = np.arctan2(np.sin(np.diff(ang)), np.cos(np.diff(ang)))
    return float(dang.sum())


def _signed_shoelace_area(pts: np.ndarray) -> float:
    """Signed 2D polygon area (> 0 CCW, < 0 CW)."""
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return float(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def _consecutive_pass_group_mean_zs(chains, role_filter: str | None = None) -> list[tuple[int, float]]:
    """Return [(pass_group, mean_z), ...] for consecutive pass_group runs."""
    groups: list[tuple[int, float]] = []
    cur_grp: int | None = None
    cur_zs: list[np.ndarray] = []
    for ch in chains:
        if role_filter is not None and ch.role != role_filter:
            continue
        if cur_grp is None or ch.pass_group != cur_grp:
            if cur_grp is not None and cur_zs:
                all_z = np.concatenate(cur_zs)
                groups.append((cur_grp, float(all_z.mean())))
            cur_grp = ch.pass_group
            cur_zs = [ch.points[:, 2]]
        else:
            cur_zs.append(ch.points[:, 2])
    if cur_grp is not None and cur_zs:
        all_z = np.concatenate(cur_zs)
        groups.append((cur_grp, float(all_z.mean())))
    return groups


def _assert_cnc_z_plunge_and_gouge_safety(
    res,
    guard_z: np.ndarray | None,
    guard_mask: np.ndarray | None,
    gouge_tol: float = 0.05,
    label: str = "",
) -> None:
    """
    Verify strict CNC Z-safety invariants:
    1. Every `plunge` move travels downward (`z_curr <= z_prev + 1e-5`) — never inverted upward!
    2. Virtual stock after cutting never gouges below `guard_z - gouge_tol` on `guard_mask`.
    """
    plunge_count = 0
    for k in range(1, len(res.moves)):
        m0, m1 = res.moves[k - 1], res.moves[k]
        if m1.kind == "plunge":
            plunge_count += 1
            assert m1.z <= m0.z + 1e-5, (
                f"[{label}] Inverted upward plunge detected at move {k}: "
                f"z={m0.z:.5f} -> {m1.z:.5f}!"
            )
    assert plunge_count >= 1, f"[{label}] Expected at least 1 plunge move!"

    if guard_z is not None and guard_mask is not None and np.any(guard_mask):
        max_gouge = float((guard_z - res.stock_after)[guard_mask].max())
        assert max_gouge <= gouge_tol, (
            f"[{label}] Toolpath gouged target guard by {max_gouge:.5f} mm > {gouge_tol:.5f} mm!"
        )


def test_all_six_strategies_cut_direction_reversal_and_top_down_z_safety():
    """
    Verify across ALL 6 `StrategyType` strategies:
    1. `FACE_TOP` (multi-stepdown + `blank.default_cut_direction` inheritance & override)
    2. `CHAMFER_RIM` (multi-stepdown inner + outer bevels)
    3. `WATERLINE_ROUGH` (multi-stepdown rim collars + closed boss contours + scanlines)
    4. `SPIRAL_FINISH` (both `spiral_outside_in=False` and `spiral_outside_in=True`)
    5. `RASTER_FINISH` (rim collars + cliff contours + raster scanlines)
    6. `REST_DETAIL` (both `smart_multi_depth=True` pre-relief passes and
       `smart_multi_depth=False` sloped multi-Z-level + open clipped cliff contours through NN ordering)
    that:
    - Effective `"normal"` vs `"reverse"` genuinely reverses XY cutting direction (CCW <-> CW on
      circular collars, chamfers, spirals, closed contours, and directed open clipped cliff contours;
      opposite lateral `v` progression and initial `u` stroke on scanlines).
    - `_order_chains_nearest_neighbor` NEVER flips directed open clipped cliff contours back!
    - Multi-stepdown Z progression remains strictly top-down (`z_high -> z_low`), plunges never
      invert into upward cuts, and zero gouges occur below `target_z - tol`.
    """
    blank_norm = BlankSetup(
        diameter=24.0,
        thickness=3.0,
        rim_margin=0.4,
        grid_resolution=0.05,
        default_cut_direction="normal",
    )
    blank_rev = blank_norm.model_copy(update={"default_cut_direction": "reverse"})
    grid = create_coin_grid(blank_norm)

    setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=1.4,
        face_depth=0.30,
        top_offset=0.10,
        relief_depth=0.70,
        smoothing_sigma=0.0,
    )
    # Rim top Z = -0.30 mm, boss plateau Z = -0.40 mm, basin floor Z = -1.10 mm
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)
    r_inner = grid.cut_radius - setup.rim_width

    norm_relief = np.zeros(grid.shape, dtype=np.float32)
    # Raised central boss (r <= 4.2 mm) + sloped outer skirt (4.2 < r <= 4.9 mm)
    norm_relief[rr <= 4.2] = 1.0
    skirt_mask = (rr > 4.2) & (rr <= 4.9)
    norm_relief[skirt_mask] = np.clip(1.0 - (rr[skirt_mask] - 4.2) / 0.70, 0.0, 1.0).astype(np.float32)
    # Narrow 0.85 mm slot through boss down to floor (unreachable by 3.175 mm rougher!)
    slot_mask = (np.abs(yy) <= 0.42) & (np.abs(xx) <= 3.5)
    norm_relief[slot_mask] = 0.0

    target_z = build_target_surface_z(norm_relief, grid, setup)
    stock0 = np.zeros(grid.shape, dtype=np.float32)

    t_flat = ToolDefinition(id="t_flat", name="3.175 Flat", tool_number=1, tool_type=ToolType.FLAT, diameter=3.175)
    t_ball = ToolDefinition(id="t_ball", name="0.8 Ball", tool_number=2, tool_type=ToolType.BALL, diameter=0.8)
    t_vbit = ToolDefinition(
        id="t_vbit",
        name="0.2 V-Bit 30deg",
        tool_number=3,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.20,
        included_angle_deg=30.0,
    )
    t_chamfer = ToolDefinition(
        id="t_cham",
        name="90deg Chamfer",
        tool_number=4,
        tool_type=ToolType.V_ENGRAVE,
        category=ToolCategory.CHAMFER,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=90.0,
    )

    # -------------------------------------------------------------------------
    # 1. FACE_TOP (3 Z stepdowns: -0.12, -0.24, -0.30) + Inheritance & Override
    # -------------------------------------------------------------------------
    op_face_norm = OperationParams(
        id="op_face",
        name="0. Face Top",
        tool_id="t_flat",
        strategy=StrategyType.FACE_TOP,
        stepover=1.30,
        max_stepdown=0.12,
        raster_angle_deg=0.0,
        cut_direction="normal",
    )
    op_face_rev = op_face_norm.model_copy(update={"cut_direction": "reverse"})
    op_face_def = op_face_norm.model_copy(update={"cut_direction": "default"})

    res_face_n = plan_operation(
        op_face_norm, t_flat, target_z, stock0, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    res_face_r = plan_operation(
        op_face_rev, t_flat, target_z, stock0, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    # Inherited reverse via blank_rev + "default", and explicit override back to "normal" on blank_rev
    res_face_inh_r = plan_operation(
        op_face_def, t_flat, target_z, stock0, grid, blank_rev, face_depth=setup.face_depth, side_setup=setup
    )
    res_face_ovr_n = plan_operation(
        op_face_norm, t_flat, target_z, stock0, grid, blank_rev, face_depth=setup.face_depth, side_setup=setup
    )
    assert [(m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_face_inh_r.moves] == [
        (m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_face_r.moves
    ]
    assert [(m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_face_ovr_n.moves] == [
        (m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_face_n.moves
    ]

    face_guard = np.where(grid.cut_mask, np.float32(-setup.face_depth), np.float32(0.0))
    for lbl, r_f, sign_exp in (("face_norm", res_face_n, 1.0), ("face_rev", res_face_r, -1.0)):
        _assert_cnc_z_plunge_and_gouge_safety(r_f, face_guard, grid.blank_mask, gouge_tol=0.02, label=lbl)
        grp_zs = _consecutive_pass_group_mean_zs(r_f.chains)
        # Group by Z-level (each level may emit interior + rim spiral pass groups at the same Z)
        lvl_zs: list[float] = []
        for _, z_m in grp_zs:
            if not lvl_zs or abs(z_m - lvl_zs[-1]) > 1e-3:
                lvl_zs.append(z_m)
        assert len(lvl_zs) == 3, f"[{lbl}] Expected 3 stepdown Z levels, got {lvl_zs} (from {grp_zs})"
        assert lvl_zs[0] > lvl_zs[1] + 0.08 > lvl_zs[2] + 0.12, (
            f"[{lbl}] FACE_TOP stepdowns not strictly top-down: {lvl_zs}"
        )
        assert len(r_f.chains) >= 3
        for fc in r_f.chains:
            sw = _signed_angular_sweep_rad(fc.points)
            assert sw * sign_exp > 6.0, f"[{lbl}] Circular/spiral face chain sweep {sw:.3f} wrong direction!"

    # -------------------------------------------------------------------------
    # 2. CHAMFER_RIM (Multi-stepdown inner + outer bevels)
    # -------------------------------------------------------------------------
    op_cham_n = OperationParams(
        id="op_cham",
        name="5. Rim Chamfer",
        tool_id="t_cham",
        strategy=StrategyType.CHAMFER_RIM,
        max_stepdown=0.07,
        chamfer_inner=True,
        chamfer_outer=True,
        chamfer_width=0.18,
        chamfer_tip_offset=0.06,
        cut_direction="normal",
    )
    op_cham_r = op_cham_n.model_copy(update={"cut_direction": "reverse"})
    res_cham_n = plan_operation(
        op_cham_n, t_chamfer, target_z, res_face_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    res_cham_r = plan_operation(
        op_cham_r, t_chamfer, target_z, res_face_r.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    for lbl, r_c, sign_exp in (("chamfer_norm", res_cham_n, 1.0), ("chamfer_rev", res_cham_r, -1.0)):
        _assert_cnc_z_plunge_and_gouge_safety(r_c, None, None, label=lbl)
        in_chs = [c for c in r_c.chains if float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) < grid.cut_radius]
        out_chs = [c for c in r_c.chains if float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) > grid.cut_radius]
        assert len(in_chs) >= 3 and len(out_chs) >= 3
        for edge_name, edge_chs in (("inner", in_chs), ("outer", out_chs)):
            z_means = [float(c.points[:, 2].mean()) for c in edge_chs]
            for k in range(1, len(z_means)):
                assert z_means[k] < z_means[k - 1] - 0.02, (
                    f"[{lbl}:{edge_name}] Chamfer stepdowns not strictly top-down: {z_means}"
                )
            for c in edge_chs:
                sw = _signed_angular_sweep_rad(c.points)
                assert sw * sign_exp > 6.2, f"[{lbl}:{edge_name}] Chamfer sweep {sw:.3f} wrong direction!"
        # Verify seamless step_plunge_in_place between depths occurred
        in_place_plunges = sum(
            1
            for k in range(1, len(r_c.moves))
            if r_c.moves[k].kind == "plunge"
            and math.hypot(r_c.moves[k].x - r_c.moves[k - 1].x, r_c.moves[k].y - r_c.moves[k - 1].y) <= 1e-3
            and r_c.moves[k - 1].kind == "cut"
        )
        assert in_place_plunges >= 2, f"[{lbl}] Expected seamless in-place chamfer stepdown plunges!"

    # -------------------------------------------------------------------------
    # 3. WATERLINE_ROUGH (Multi-stepdown rim collars + closed boss contours + scanlines)
    # -------------------------------------------------------------------------
    op_rough_n = OperationParams(
        id="op_rough",
        name="1. Rough",
        tool_id="t_flat",
        strategy=StrategyType.WATERLINE_ROUGH,
        stepover=1.10,
        max_stepdown=0.25,
        stock_to_leave_z=0.04,
        stock_to_leave_xy=0.04,
        raster_angle_deg=0.0,
        cut_direction="normal",
    )
    op_rough_r = op_rough_n.model_copy(update={"cut_direction": "reverse"})
    res_rough_n = plan_operation(
        op_rough_n, t_flat, target_z, res_face_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    res_rough_r = plan_operation(
        op_rough_r, t_flat, target_z, res_face_r.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    for lbl, r_w, sign_exp in (("rough_norm", res_rough_n, 1.0), ("rough_rev", res_rough_r, -1.0)):
        _assert_cnc_z_plunge_and_gouge_safety(r_w, target_z, grid.cut_mask, gouge_tol=0.05, label=lbl)
        grp_zs = _consecutive_pass_group_mean_zs(r_w.chains)
        assert len(grp_zs) >= 3
        for k in range(1, len(grp_zs)):
            assert grp_zs[k][1] < grp_zs[k - 1][1] - 0.05, (
                f"[{lbl}] WATERLINE_ROUGH layer Z not strictly top-down: {grp_zs}"
            )
        rim_chs = [c for c in r_w.chains if c.priority >= 2 and not c.reversible]
        assert len(rim_chs) >= 2
        for rc in rim_chs:
            sw = _signed_angular_sweep_rad(rc.points)
            assert sw * sign_exp > 6.0, f"[{lbl}] Waterline rim collar sweep {sw:.3f} wrong direction!"

    # Closed boss waterline contour around central island (priority == 1, closed loop) flips winding
    closed_w_n = [
        c
        for c in res_rough_n.chains
        if c.priority == 1 and math.hypot(c.points[0, 0] - c.points[-1, 0], c.points[0, 1] - c.points[-1, 1]) < 0.25
    ]
    closed_w_r = [
        c
        for c in res_rough_r.chains
        if c.priority == 1 and math.hypot(c.points[0, 0] - c.points[-1, 0], c.points[0, 1] - c.points[-1, 1]) < 0.25
    ]
    assert len(closed_w_n) >= 1 and len(closed_w_r) >= 1
    area_w_n = _signed_shoelace_area(closed_w_n[0].points)
    area_w_r = _signed_shoelace_area(closed_w_r[0].points)
    assert abs(area_w_n) > 25.0 and abs(area_w_r) > 25.0
    assert area_w_n * area_w_r < 0.0, (
        f"Closed waterline contour winding did not reverse: area_norm={area_w_n:.2f}, area_rev={area_w_r:.2f}"
    )

    # First roughing scanline reverses initial lateral (v) side and longitudinal (u) travel
    w_scan_n = next(c for c in res_rough_n.chains if c.priority == 0)
    w_scan_r = next(c for c in res_rough_r.chains if c.priority == 0)
    vec_w_n = w_scan_n.points[-1, :2] - w_scan_n.points[0, :2]
    vec_w_r = w_scan_r.points[-1, :2] - w_scan_r.points[0, :2]
    assert float(np.dot(w_scan_n.points[0, :2], w_scan_r.points[0, :2])) < -1.0
    cos_w = float(np.dot(vec_w_n, vec_w_r) / (np.linalg.norm(vec_w_n) * np.linalg.norm(vec_w_r)))
    assert cos_w < -0.99

    # -------------------------------------------------------------------------
    # 4. SPIRAL_FINISH (both `spiral_outside_in=False` and `spiral_outside_in=True`)
    # -------------------------------------------------------------------------
    for outside_in in (False, True):
        op_sp_n = OperationParams(
            id=f"op_sp_{outside_in}",
            name="2. Spiral Finish",
            tool_id="t_ball",
            strategy=StrategyType.SPIRAL_FINISH,
            stepover=0.18,
            max_stepdown=0.25,
            rest_machining=True,
            smart_multi_depth=False,
            skip_finished_areas=False,
            spiral_outside_in=outside_in,
            cut_direction="normal",
        )
        op_sp_r = op_sp_n.model_copy(update={"cut_direction": "reverse"})
        res_sp_n = plan_operation(
            op_sp_n, t_ball, target_z, res_rough_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
        )
        res_sp_r = plan_operation(
            op_sp_r, t_ball, target_z, res_rough_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
        )
        for lbl, r_s, rim_sign in (
            (f"spiral_oi{outside_in}_norm", res_sp_n, 1.0),
            (f"spiral_oi{outside_in}_rev", res_sp_r, -1.0),
        ):
            _assert_cnc_z_plunge_and_gouge_safety(r_s, target_z, grid.cut_mask, gouge_tol=0.05, label=lbl)
            rim_s = [c for c in r_s.chains if c.priority >= 2]
            assert len(rim_s) == 1
            assert _signed_angular_sweep_rad(rim_s[0].points) * rim_sign > 6.0

        sp_main_n = max(res_sp_n.chains, key=lambda c: c.points.shape[0])
        sp_main_r = max(res_sp_r.chains, key=lambda c: c.points.shape[0])
        sw_sp_n = _signed_angular_sweep_rad(sp_main_n.points)
        sw_sp_r = _signed_angular_sweep_rad(sp_main_r.points)
        assert abs(sw_sp_n) > 80.0 and abs(sw_sp_r) > 80.0
        if not outside_in:
            # Center-out: normal = CCW (+), reverse = CW (-), both start near r=0 and end near r_rim
            assert sw_sp_n > 80.0 and sw_sp_r < -80.0
            for sp_c in (sp_main_n, sp_main_r):
                assert math.hypot(float(sp_c.points[0, 0]), float(sp_c.points[0, 1])) < 0.25
                assert math.hypot(float(sp_c.points[-1, 0]), float(sp_c.points[-1, 1])) > 8.0
        else:
            # Outside-in: normal = (-theta sweep), reverse = (+theta sweep), both start near r_rim and end near r=0
            assert sw_sp_n < -80.0 and sw_sp_r > 80.0
            for sp_c in (sp_main_n, sp_main_r):
                assert math.hypot(float(sp_c.points[0, 0]), float(sp_c.points[0, 1])) > 8.0
                assert math.hypot(float(sp_c.points[-1, 0]), float(sp_c.points[-1, 1])) < 0.25

    # -------------------------------------------------------------------------
    # 5. RASTER_FINISH (Rim collar + interior cliff contours + full raster scanlines)
    # -------------------------------------------------------------------------
    op_ras_n = OperationParams(
        id="op_ras",
        name="2b. Raster Finish",
        tool_id="t_ball",
        strategy=StrategyType.RASTER_FINISH,
        stepover=0.22,
        max_stepdown=0.25,
        rest_machining=True,
        smart_multi_depth=False,
        skip_finished_areas=False,
        raster_angle_deg=0.0,
        cut_direction="normal",
    )
    op_ras_r = op_ras_n.model_copy(update={"cut_direction": "reverse"})
    res_ras_n = plan_operation(
        op_ras_n, t_ball, target_z, res_rough_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    res_ras_r = plan_operation(
        op_ras_r, t_ball, target_z, res_rough_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    for lbl, r_rf, rim_sign in (("raster_norm", res_ras_n, 1.0), ("raster_rev", res_ras_r, -1.0)):
        _assert_cnc_z_plunge_and_gouge_safety(r_rf, target_z, grid.cut_mask, gouge_tol=0.05, label=lbl)
        rim_rf = [c for c in r_rf.chains if c.priority >= 2 and not c.reversible]
        assert len(rim_rf) >= 1
        for rc in rim_rf:
            assert _signed_angular_sweep_rad(rc.points) * rim_sign > 6.0

    ras_closed_n = [
        c
        for c in res_ras_n.chains
        if c.priority == 1 and math.hypot(c.points[0, 0] - c.points[-1, 0], c.points[0, 1] - c.points[-1, 1]) < 0.20
    ]
    ras_closed_r = [
        c
        for c in res_ras_r.chains
        if c.priority == 1 and math.hypot(c.points[0, 0] - c.points[-1, 0], c.points[0, 1] - c.points[-1, 1]) < 0.20
    ]
    assert len(ras_closed_n) >= 1 and len(ras_closed_r) >= 1
    ras_outer_n = max(ras_closed_n, key=lambda c: c.points.shape[0])
    ras_outer_r = max(ras_closed_r, key=lambda c: c.points.shape[0])
    assert abs(_signed_shoelace_area(ras_outer_n.points)) > 40.0
    assert _signed_shoelace_area(ras_outer_n.points) * _signed_shoelace_area(ras_outer_r.points) < 0.0

    ras_scan0_n = next(c for c in res_ras_n.chains if c.priority == 0)
    ras_scan0_r = next(c for c in res_ras_r.chains if c.priority == 0)
    assert float(ras_scan0_n.points[0, 1]) < -6.0 and float(ras_scan0_r.points[0, 1]) > 6.0
    assert (float(ras_scan0_n.points[-1, 0]) - float(ras_scan0_n.points[0, 0])) > 1.0
    assert (float(ras_scan0_r.points[-1, 0]) - float(ras_scan0_r.points[0, 0])) < -1.0

    # -------------------------------------------------------------------------
    # 6a. REST_DETAIL with `smart_multi_depth=True` (localized pre-relief passes + top-down Z)
    # -------------------------------------------------------------------------
    op_det_smd_n = OperationParams(
        id="op_det_smd",
        name="3a. Rest Detail SmartMD",
        tool_id="t_vbit",
        strategy=StrategyType.REST_DETAIL,
        stepover=0.10,
        max_stepdown=0.14,
        rest_machining=True,
        smart_multi_depth=True,
        skip_finished_areas=True,
        rest_threshold=0.025,
        cut_direction="normal",
    )
    op_det_smd_r = op_det_smd_n.model_copy(update={"cut_direction": "reverse"})
    # Run directly after roughing so narrow 0.85mm slot has ~0.70mm uncut stock (> 4x max_stepdown!)
    res_det_smd_n = plan_operation(
        op_det_smd_n, t_vbit, target_z, res_rough_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    res_det_smd_r = plan_operation(
        op_det_smd_r, t_vbit, target_z, res_rough_n.stock_after, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    for lbl, r_d, rim_sign in (("detail_smd_norm", res_det_smd_n, 1.0), ("detail_smd_rev", res_det_smd_r, -1.0)):
        _assert_cnc_z_plunge_and_gouge_safety(r_d, target_z, grid.cut_mask, gouge_tol=0.05, label=lbl)
        assert r_d.stats.pre_relief_passes >= 2, f"[{lbl}] Expected >=2 smart pre-relief passes!"
        # Pre-relief chains must all execute strictly BEFORE main rest_detail chains
        roles_seq = [c.role for c in r_d.chains]
        last_pre_idx = max(i for i, rl in enumerate(roles_seq) if rl == "pre_relief")
        first_main_idx = min(i for i, rl in enumerate(roles_seq) if rl == "rest_detail")
        assert last_pre_idx < first_main_idx, f"[{lbl}] Pre-relief chains interleaved after main pass!"
        pre_grps = _consecutive_pass_group_mean_zs(r_d.chains, role_filter="pre_relief")
        assert len(pre_grps) >= 2
        for k in range(1, len(pre_grps)):
            assert pre_grps[k][0] > pre_grps[k - 1][0], (
                f"[{lbl}] Smart pre-relief pass_groups out of order: {pre_grps}"
            )
        # Inside the narrow central boss slot (`r < 3.5`), Z steps strictly top-down on every pre-relief pass
        slot_pre_zs: list[tuple[int, float]] = []
        for grp_id, _ in pre_grps:
            slot_pts_z = [
                c.points[np.hypot(c.points[:, 0], c.points[:, 1]) < 3.5, 2]
                for c in r_d.chains
                if c.role == "pre_relief" and c.pass_group == grp_id
            ]
            slot_pts_z = [z_arr for z_arr in slot_pts_z if z_arr.size > 0]
            if slot_pts_z:
                slot_pre_zs.append((grp_id, float(np.concatenate(slot_pts_z).min())))
        assert len(slot_pre_zs) >= 2
        for k in range(1, len(slot_pre_zs)):
            assert slot_pre_zs[k][1] < slot_pre_zs[k - 1][1] - 0.05, (
                f"[{lbl}] Narrow-slot smart pre-relief Z not strictly top-down: {slot_pre_zs}"
            )
        rim_d = [c for c in r_d.chains if c.role == "rest_detail" and c.priority >= 2 and not c.reversible]
        assert len(rim_d) >= 1
        for rc in rim_d:
            assert _signed_angular_sweep_rad(rc.points) * rim_sign > 6.0

    # Pre-relief boundary contours (`role == "pre_relief"`, `priority == 1`) also reverse winding
    pre_c_n = [c for c in res_det_smd_n.chains if c.role == "pre_relief" and c.priority == 1]
    pre_c_r = [c for c in res_det_smd_r.chains if c.role == "pre_relief" and c.priority == 1]
    assert len(pre_c_n) >= 1 and len(pre_c_r) >= 1
    pre_p0_n = max([c for c in pre_c_n if c.pass_group == pre_c_n[0].pass_group], key=lambda c: c.points.shape[0])
    pre_p0_r = max([c for c in pre_c_r if c.pass_group == pre_c_r[0].pass_group], key=lambda c: c.points.shape[0])
    assert _signed_shoelace_area(pre_p0_n.points) * _signed_shoelace_area(pre_p0_r.points) < 0.0

    # -------------------------------------------------------------------------
    # 6b. REST_DETAIL with `smart_multi_depth=False` + Open Clipped Cliff Contours (NN Ordering)
    # -------------------------------------------------------------------------
    # Build clean circular boss with sloped wall (`r: 4.5 -> 5.2`) and leave uncut rest stock ONLY
    # in 3 separated 55° angular sectors so cliff & fillet contours split into >=3 open subchains,
    # triggering `_order_chains_nearest_neighbor(z_ch)` (`len(z_ch) > 2`)!
    norm_open = np.zeros(grid.shape, dtype=np.float32)
    norm_open[rr <= 4.5] = 1.0
    slope_ring = (rr > 4.5) & (rr <= 5.1)
    norm_open[slope_ring] = np.clip(1.0 - (rr[slope_ring] - 4.5) / 0.60, 0.0, 1.0).astype(np.float32)
    target_open = build_target_surface_z(norm_open, grid, setup)

    ang_deg_grid = (np.degrees(np.arctan2(yy, xx)) + 360.0) % 360.0
    three_sectors = (
        ((ang_deg_grid >= 15.0) & (ang_deg_grid <= 75.0))
        | ((ang_deg_grid >= 135.0) & (ang_deg_grid <= 195.0))
        | ((ang_deg_grid >= 255.0) & (ang_deg_grid <= 315.0))
    )
    boss_toe_band = (rr >= 4.4) & (rr <= 5.6) & three_sectors
    stock_open = target_open.copy()
    stock_open[boss_toe_band] = np.minimum(np.float32(-setup.face_depth), target_open[boss_toe_band] + np.float32(0.18))

    op_det_open_n = OperationParams(
        id="op_det_open",
        name="3b. Rest Detail Open Cliffs",
        tool_id="t_vbit",
        strategy=StrategyType.REST_DETAIL,
        stepover=0.08,
        max_stepdown=0.10,
        rest_machining=True,
        smart_multi_depth=False,
        skip_finished_areas=True,
        rest_threshold=0.02,
        cut_direction="normal",
    )
    op_det_open_r = op_det_open_n.model_copy(update={"cut_direction": "reverse"})
    res_open_n = plan_operation(
        op_det_open_n, t_vbit, target_open, stock_open, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    res_open_r = plan_operation(
        op_det_open_r, t_vbit, target_open, stock_open, grid, blank_norm, face_depth=setup.face_depth, side_setup=setup
    )
    _assert_cnc_z_plunge_and_gouge_safety(res_open_n, target_open, grid.cut_mask, gouge_tol=0.05, label="open_norm")
    _assert_cnc_z_plunge_and_gouge_safety(res_open_r, target_open, grid.cut_mask, gouge_tol=0.05, label="open_rev")

    open_cliff_n = [
        c
        for c in res_open_n.chains
        if c.priority == 1
        and math.hypot(c.points[0, 0] - c.points[-1, 0], c.points[0, 1] - c.points[-1, 1]) > 0.5
        and 4.0 <= float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) <= 6.2
    ]
    open_cliff_r = [
        c
        for c in res_open_r.chains
        if c.priority == 1
        and math.hypot(c.points[0, 0] - c.points[-1, 0], c.points[0, 1] - c.points[-1, 1]) > 0.5
        and 4.0 <= float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) <= 6.2
    ]
    assert len(open_cliff_n) >= 6 and len(open_cliff_r) >= 6, (
        f"Expected >=6 open clipped cliff/toe subchains across 3 sectors, got {len(open_cliff_n)} and {len(open_cliff_r)}"
    )

    # Split open clipped subchains into sloped-wall `z_iso` arcs (`field=z_surface`, above floor)
    # and flat-floor `d_iso` toe-fillet arcs (`field=dist_full`, on Z=-1.10 floor).
    # Within each family, 100% of open 3-sector arcs must share one consistent angular direction
    # (zero chains flipped backward by `_order_chains_nearest_neighbor`!), and flip to the exact
    # opposite angular direction when `cut_direction="reverse"`!
    wall_open_n = [c for c in open_cliff_n if float(c.points[:, 2].mean()) > -1.08]
    wall_open_r = [c for c in open_cliff_r if float(c.points[:, 2].mean()) > -1.08]
    toe_open_n = [c for c in open_cliff_n if float(c.points[:, 2].mean()) <= -1.09]
    toe_open_r = [c for c in open_cliff_r if float(c.points[:, 2].mean()) <= -1.09]

    assert len(wall_open_n) >= 6 and len(wall_open_r) >= 6
    assert len(toe_open_n) >= 6 and len(toe_open_r) >= 6

    wall_sw_n = [_signed_angular_sweep_rad(c.points) for c in wall_open_n]
    wall_sw_r = [_signed_angular_sweep_rad(c.points) for c in wall_open_r]
    assert all(sw > 0.10 for sw in wall_sw_n), f"NN flipped normal wall open arc(s): {wall_sw_n}"
    assert all(sw < -0.10 for sw in wall_sw_r), f"NN flipped reverse wall open arc(s): {wall_sw_r}"

    toe_sw_n = [_signed_angular_sweep_rad(c.points) for c in toe_open_n]
    toe_sw_r = [_signed_angular_sweep_rad(c.points) for c in toe_open_r]
    assert all(sw < -0.50 for sw in toe_sw_n), f"NN flipped normal toe open arc(s): {toe_sw_n}"
    assert all(sw > 0.50 for sw in toe_sw_r), f"NN flipped reverse toe open arc(s): {toe_sw_r}"

    # Verify sloped-wall multi-Z-level contour groups (`z_iso` levels before toe rings) still step top-down
    sloped_grp_n = _consecutive_pass_group_mean_zs(wall_open_n)
    sloped_grp_r = _consecutive_pass_group_mean_zs(wall_open_r)
    assert len(sloped_grp_n) >= 2 and len(sloped_grp_r) >= 2
    for grp_seq in (sloped_grp_n, sloped_grp_r):
        for k in range(1, len(grp_seq)):
            assert grp_seq[k][1] <= grp_seq[k - 1][1] + 0.01, (
                f"Sloped multi-Z cliff levels not top-down: {grp_seq}"
            )


def test_cut_direction_server_cache_signatures_and_api_roundtrip():
    """
    Verify:
    1. `_compute_side_env_sig` does NOT change when `blank.default_cut_direction` flips
       (STL/heightmap rasterization cache stays warm).
    2. `_compute_op_calc_sig` DOES change when effective cut direction flips (via `op.cut_direction`
       or via `blank.default_cut_direction` when `op.cut_direction == "default"`), and does NOT
       change for an op explicitly pinned to `op.cut_direction = "normal"` or `"reverse"` when
       `blank.default_cut_direction` flips.
    3. Incremental `/api/generate-toolpaths` reuses `SideCamCache.fine_target_z` AND upstream ops
       pinned to `"normal"`, while invalidating and recomputing the first op with `"default"` plus
       its downstream rest-machining passes.
    4. `POST /api/project`, `GET /api/project`, `/api/project/export`, and `/api/project/import`
       round-trip `blank.default_cut_direction` and per-op `cut_direction`.
    """
    from coincam.server import _compute_op_calc_sig, _compute_side_env_sig

    proj = build_default_project()
    tool_map = {t.id: t for t in proj.tools}

    proj_rev = proj.model_copy(deep=True)
    proj_rev.blank.default_cut_direction = "reverse"

    # 1. Heightmap environment signature stays identical when default_cut_direction flips
    env_sig_norm = _compute_side_env_sig(proj, "obverse", server_mod.SESSION.assets)
    env_sig_rev = _compute_side_env_sig(proj_rev, "obverse", server_mod.SESSION.assets)
    assert env_sig_norm == env_sig_rev

    # 2. Per-op calculation signature behavior
    op_def = proj.operations_obverse[1].model_copy(update={"cut_direction": "default"})
    op_pin_norm = op_def.model_copy(update={"cut_direction": "normal"})
    op_pin_rev = op_def.model_copy(update={"cut_direction": "reverse"})
    t_op = tool_map[op_def.tool_id]

    sig_def_b_norm = _compute_op_calc_sig(op_def, t_op, proj.blank)
    sig_def_b_rev = _compute_op_calc_sig(op_def, t_op, proj_rev.blank)
    sig_pin_norm_b_norm = _compute_op_calc_sig(op_pin_norm, t_op, proj.blank)
    sig_pin_norm_b_rev = _compute_op_calc_sig(op_pin_norm, t_op, proj_rev.blank)
    sig_pin_rev_b_norm = _compute_op_calc_sig(op_pin_rev, t_op, proj.blank)
    sig_pin_rev_b_rev = _compute_op_calc_sig(op_pin_rev, t_op, proj_rev.blank)

    assert sig_def_b_norm != sig_def_b_rev
    assert sig_def_b_norm == sig_pin_norm_b_norm == sig_pin_norm_b_rev
    assert sig_def_b_rev == sig_pin_rev_b_norm == sig_pin_rev_b_rev

    # 3. API round-trip & incremental cache reuse via TestClient
    client = TestClient(app)
    api_proj = client.get("/api/project").json()
    assert api_proj["blank"]["default_cut_direction"] == "normal"
    assert all(o["cut_direction"] == "default" for o in api_proj["operations_obverse"])

    # Configure fast 3-op pipeline:
    #   Op 0 (rough): pinned "normal"
    #   Op 1 (spiral): "default" (inherits blank.default_cut_direction)
    #   Op 2 (rest_detail): pinned "normal" (downstream of Op 1)
    api_proj["blank"]["diameter"] = 18.0
    api_proj["blank"]["grid_resolution"] = 0.08
    api_proj["blank"]["default_cut_direction"] = "normal"
    api_proj["sync_operations"] = False

    enabled_obv = [o for o in api_proj["operations_obverse"] if o["enabled"]]
    assert len(enabled_obv) == 3
    enabled_obv[0]["cut_direction"] = "normal"
    enabled_obv[1]["cut_direction"] = "default"
    enabled_obv[2]["cut_direction"] = "normal"
    api_proj["operations_reverse"][1]["cut_direction"] = "reverse"

    r_save = client.post("/api/project", json=api_proj)
    assert r_save.status_code == 200
    r_get = client.get("/api/project")
    assert r_get.status_code == 200
    got = r_get.json()
    assert got["blank"]["default_cut_direction"] == "normal"
    got_en = [o for o in got["operations_obverse"] if o["enabled"]]
    assert [o["cut_direction"] for o in got_en] == ["normal", "default", "normal"]
    assert got["operations_reverse"][1]["cut_direction"] == "reverse"

    # Run 1 (`default_cut_direction = "normal"`)
    r_gen1 = client.post("/api/generate-toolpaths", json={"project": got, "side": "obverse"})
    assert r_gen1.status_code == 200
    cache1 = server_mod.SESSION.cam_cache["obverse"]
    fine_target_id_1 = id(cache1.fine_target_z)
    res0_ref = cache1.steps[0].result
    res1_ref = cache1.steps[1].result
    res2_ref = cache1.steps[2].result

    # Flip shared `default_cut_direction` to `"reverse"` and regenerate incrementally
    got["blank"]["default_cut_direction"] = "reverse"
    r_gen2 = client.post("/api/generate-toolpaths", json={"project": got, "side": "obverse"})
    assert r_gen2.status_code == 200
    cache2 = server_mod.SESSION.cam_cache["obverse"]
    assert id(cache2.fine_target_z) == fine_target_id_1, "Heightmap cache was unexpectedly invalidated!"
    assert cache2.steps[0].result is res0_ref, "Upstream op pinned to cut_direction='normal' should stay cached!"
    assert cache2.steps[1].result is not res1_ref, "Op with cut_direction='default' failed to recompute!"
    assert cache2.steps[2].result is not res2_ref, "Downstream rest-machining op failed to recompute!"

    # Confirm Op 1 spiral actually flipped orbital sweep from CCW (+) to CW (-)
    sp_chain_1 = max(res1_ref.chains, key=lambda c: c.points.shape[0])
    sp_chain_2 = max(cache2.steps[1].result.chains, key=lambda c: c.points.shape[0])
    assert _signed_angular_sweep_rad(sp_chain_1.points) > 40.0
    assert _signed_angular_sweep_rad(sp_chain_2.points) < -40.0

    # Export & re-import `.coincam.json` round-trip check
    r_exp = client.post("/api/project/export", json={"project": got, "include_models": False})
    assert r_exp.status_code == 200
    r_imp = client.post(
        "/api/project/import",
        files={"file": ("cut_dir_roundtrip.coincam.json", r_exp.content, "application/json")},
    )
    assert r_imp.status_code == 200
    imp_proj = r_imp.json()["project"]
    assert imp_proj["blank"]["default_cut_direction"] == "reverse"
    imp_en = [o for o in imp_proj["operations_obverse"] if o["enabled"]]
    assert [o["cut_direction"] for o in imp_en] == ["normal", "default", "normal"]
    assert imp_proj["operations_reverse"][1]["cut_direction"] == "reverse"


def test_cut_direction_frontend_syntax_dom_ids_and_bindings():
    """
    Verify:
    1. `node --input-type=module --check < static/app.js` passes with exit code 0.
    2. `#defaultCutDirection` exists inside `#settingsModal` in `static/index.html` with
       `"normal"` and `"reverse"` options, and every static `document.getElementById("...")`
       in `static/app.js` resolves to an existing ID in `static/index.html`.
    3. `static/app.js` wires `#defaultCutDirection` in `syncFormFromProject`, `readFormIntoProject`,
       and its `change` listener (invalidating from the first `"default"` op on both sides),
       wires `.op-cut-dir` + `· Rev` summary indicator in `renderOperationsList`, and initializes
       `cut_direction: "default"` in all 3 JS op-creation sites.
    """
    import re
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"
    app_js_path = static_dir / "app.js"
    index_html_path = static_dir / "index.html"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to verify static/app.js"

    app_js_bytes = app_js_path.read_bytes()
    chk = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_bytes,
        capture_output=True,
    )
    assert chk.returncode == 0, f"static/app.js syntax error:\n{chk.stderr.decode('utf-8', 'replace')}"

    app_js = app_js_bytes.decode("utf-8")
    index_html = index_html_path.read_text(encoding="utf-8")

    # Check HTML `#defaultCutDirection` select & options inside `#settingsModal`
    html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', index_html))
    assert "defaultCutDirection" in html_ids
    assert "settingsModal" in html_ids

    sel_match = re.search(
        r'<select\s+id=["\']defaultCutDirection["\'][^>]*>(.*?)</select>',
        index_html,
        flags=re.DOTALL,
    )
    assert sel_match is not None, "Missing <select id='defaultCutDirection'> in static/index.html"
    opt_vals = re.findall(r'<option\s+value=["\']([^"\']+)["\']', sel_match.group(1))
    assert opt_vals == ["normal", "reverse"]

    # Every literal DOM ID helper call in `static/app.js` must exist in `static/index.html`
    js_literal_ids = set(
        re.findall(
            r'(?:document\.getElementById|setInputValueUnlessFocused|readBoundedNum|normalizeCommittedInput)\(\s*["\']([^"\']+)["\']',
            app_js,
        )
    )
    missing_ids = sorted(js_literal_ids - html_ids)
    assert missing_ids == [], f"static/app.js references missing HTML IDs: {missing_ids}"
    assert "defaultCutDirection" in js_literal_ids

    # Check JS bindings for `#defaultCutDirection`, `.op-cut-dir`, `· Rev` indicator, and 3 op factories
    assert re.search(
        r'setInputValueUnlessFocused\(\s*"defaultCutDirection"\s*,\s*p\.blank\.default_cut_direction\s*\|\|\s*"normal"',
        app_js,
    )
    assert re.search(
        r'p\.blank\.default_cut_direction\s*=\s*document\.getElementById\("defaultCutDirection"\)\.value\s*\|\|\s*"normal"',
        app_js,
    )
    assert 'document.getElementById("defaultCutDirection").addEventListener("change"' in app_js
    assert 'invalidateOpsFromIndex(sideName, idx)' in app_js

    assert 'class="op-cut-dir"' in app_js
    assert 'card.querySelector(".op-cut-dir").addEventListener("change"' in app_js
    assert 'op.cut_direction = e.target.value;' in app_js
    assert 'summaryBadgeText += " · Rev"' in app_js

    factory_init_matches = re.findall(r'\bcut_direction:\s*["\']default["\']', app_js)
    assert len(factory_init_matches) >= 3, (
        f"Expected cut_direction: 'default' in all 3 JS op-creation sites, found {len(factory_init_matches)}"
    )


def test_radial_direction_models_inheritance_and_legacy_spiral_outside_in_compat():
    """
    Verify:
    1. Default `BlankSetup.default_radial_direction == "inside_out"` and
       `OperationParams.radial_direction == "default"` (`spiral_outside_in == False`).
    2. `resolve_radial_direction(op, blank)` across all 6 combinations of
       `blank.default_radial_direction` ("inside_out", "outside_in") x
       `op.radial_direction` ("default", "inside_out", "outside_in"), including overriding
       back to `"inside_out"` when `blank.default_radial_direction == "outside_in"`,
       plus `blank=None` fallback.
    3. Legacy `OperationParams(..., spiral_outside_in=True)` (without `radial_direction`)
       upgrades to `radial_direction == "outside_in"`, `OperationParams(..., spiral_outside_in=False)`
       keeps `radial_direction == "default"`, explicit `radial_direction` keeps `spiral_outside_in`
       synchronized, and `op.model_copy(update={"spiral_outside_in": True})` still resolves to `"outside_in"`.
    4. Legacy serialized `CoinProject` without `default_radial_direction` or `radial_direction`
       validates cleanly while preserving `_is_untouched_default_reverse_ops`.
    """
    from coincam.server import _is_untouched_default_reverse_ops, _ops_equal_ignoring_id

    b_def = BlankSetup()
    assert b_def.default_radial_direction == "inside_out"

    op_def = OperationParams(
        id="op_rad_test",
        name="Spiral Test",
        tool_id="t3_ball_100",
        strategy=StrategyType.SPIRAL_FINISH,
    )
    assert op_def.radial_direction == "default"
    assert op_def.spiral_outside_in is False
    assert resolve_radial_direction(op_def, None) == "inside_out"

    proj_def = build_default_project()
    assert proj_def.blank.default_radial_direction == "inside_out"
    for op in proj_def.operations_obverse + proj_def.operations_reverse:
        assert op.radial_direction == "default"
        assert op.spiral_outside_in is False

    # All 6 combinations of blank.default_radial_direction x op.radial_direction
    expected_matrix = {
        ("inside_out", "default"): "inside_out",
        ("inside_out", "inside_out"): "inside_out",
        ("inside_out", "outside_in"): "outside_in",
        ("outside_in", "default"): "outside_in",
        ("outside_in", "inside_out"): "inside_out",
        ("outside_in", "outside_in"): "outside_in",
    }
    for (blank_rad, op_rad), expected_eff in expected_matrix.items():
        b = BlankSetup(default_radial_direction=blank_rad)
        o = OperationParams(
            id="op_m",
            name="Matrix Op",
            tool_id="t3_ball_100",
            strategy=StrategyType.SPIRAL_FINISH,
            radial_direction=op_rad,
        )
        actual_eff = resolve_radial_direction(o, b)
        assert actual_eff == expected_eff, (
            f"resolve_radial_direction(blank={blank_rad!r}, op={op_rad!r}) -> {actual_eff!r}, "
            f"expected {expected_eff!r}"
        )
        assert o.spiral_outside_in is (op_rad == "outside_in")

    # Legacy `spiral_outside_in=True` (without `radial_direction`) upgrades to `radial_direction == "outside_in"`
    op_leg_true = OperationParams(
        id="op_leg_t",
        name="Legacy True",
        tool_id="t3_ball_100",
        strategy=StrategyType.SPIRAL_FINISH,
        spiral_outside_in=True,
    )
    assert op_leg_true.radial_direction == "outside_in"
    assert op_leg_true.spiral_outside_in is True
    assert resolve_radial_direction(op_leg_true, BlankSetup(default_radial_direction="inside_out")) == "outside_in"

    # Legacy `spiral_outside_in=False` (without `radial_direction`) stays `"default"` so blank inheritance works
    op_leg_false = OperationParams(
        id="op_leg_f",
        name="Legacy False",
        tool_id="t3_ball_100",
        strategy=StrategyType.SPIRAL_FINISH,
        spiral_outside_in=False,
    )
    assert op_leg_false.radial_direction == "default"
    assert op_leg_false.spiral_outside_in is False
    assert resolve_radial_direction(op_leg_false, BlankSetup(default_radial_direction="inside_out")) == "inside_out"
    assert resolve_radial_direction(op_leg_false, BlankSetup(default_radial_direction="outside_in")) == "outside_in"

    # Explicit `radial_direction` overrides contradictory `spiral_outside_in` in input dict
    op_explicit_in = OperationParams(
        id="op_exp_in",
        name="Explicit Inside-Out",
        tool_id="t3_ball_100",
        strategy=StrategyType.SPIRAL_FINISH,
        radial_direction="inside_out",
        spiral_outside_in=True,
    )
    assert op_explicit_in.radial_direction == "inside_out"
    assert op_explicit_in.spiral_outside_in is False
    assert resolve_radial_direction(op_explicit_in, BlankSetup(default_radial_direction="outside_in")) == "inside_out"

    # `model_copy(update={"spiral_outside_in": True})` (bypasses Pydantic validators) still resolves to `"outside_in"`
    op_copy_oi = op_def.model_copy(update={"spiral_outside_in": True})
    assert op_copy_oi.radial_direction == "default"
    assert resolve_radial_direction(op_copy_oi, BlankSetup(default_radial_direction="inside_out")) == "outside_in"

    # Simulate legacy `project.json` missing `default_radial_direction` and `radial_direction`
    legacy_raw = build_default_project().model_dump(mode="json")
    legacy_raw["blank"].pop("default_radial_direction", None)
    for key in ("operations_obverse", "operations_reverse"):
        for op_dict in legacy_raw[key]:
            op_dict.pop("radial_direction", None)

    loaded_legacy = CoinProject.model_validate(legacy_raw)
    assert loaded_legacy.blank.default_radial_direction == "inside_out"
    assert all(o.radial_direction == "default" for o in loaded_legacy.operations_obverse)
    assert all(o.radial_direction == "default" for o in loaded_legacy.operations_reverse)
    assert _is_untouched_default_reverse_ops(loaded_legacy) is True

    # Also test legacy JSON where one op had `"spiral_outside_in": True` and no `"radial_direction"`
    legacy_oi_raw = json.loads(json.dumps(legacy_raw))
    legacy_oi_raw["operations_obverse"][2]["spiral_outside_in"] = True
    loaded_legacy_oi = CoinProject.model_validate(legacy_oi_raw)
    assert loaded_legacy_oi.operations_obverse[2].radial_direction == "outside_in"
    assert loaded_legacy_oi.operations_obverse[2].spiral_outside_in is True

    # `_ops_equal_ignoring_id` distinguishes `radial_direction` changes
    mod_ops = [o.model_copy(deep=True) for o in loaded_legacy.operations_obverse]
    assert _ops_equal_ignoring_id(loaded_legacy.operations_obverse, mod_ops) is True
    mod_ops[2].radial_direction = "outside_in"
    assert _ops_equal_ignoring_id(loaded_legacy.operations_obverse, mod_ops) is False

    # Read-only check against actual `.coincam_cache/project.json` if present
    real_proj_file = CACHE_DIR / "project.json"
    if real_proj_file.is_file():
        real_raw = json.loads(real_proj_file.read_text(encoding="utf-8"))
        validated_real = CoinProject.model_validate(real_raw)
        assert validated_real.blank.default_radial_direction in ("inside_out", "outside_in")
        for o in validated_real.operations_obverse + validated_real.operations_reverse:
            assert o.radial_direction in ("default", "inside_out", "outside_in")


def test_spiral_finish_four_way_radial_and_cut_direction_matrix_and_smart_multidepth():
    """
    Verify on a coin with a raised rim (`add_coin_rim=True`):
    1. Full continuous `SPIRAL_FINISH` across all 4 orthogonal combinations of
       `radial_direction` ("inside_out" vs "outside_in") x `cut_direction` ("normal" CCW vs "reverse" CW):
       - `inside_out`: starts near coin center (`r_first < 0.8 mm`), spirals outward, and finishes
         with the outer circular rim collar (`r_last ≈ r_rim_contact`) seamlessly linked without a
         cross-coin rapid or Safe-Z retract!
       - `outside_in`: starts with the outer circular rim collar (`r_first ≈ r_rim_contact`), steps
         inward onto the outer spiral start without a cross-coin rapid, and spirals continuously
         inward to coin center (`r_last < 0.8 mm`)!
       - CW vs CCW angular sweep (`cut_direction` "normal" vs "reverse") works independently in both
         `inside_out` and `outside_in`.
       - `blank.default_radial_direction` inheritance and per-op override back to `"inside_out"`
         produce identical toolpaths.
    2. `SPIRAL_FINISH` with `smart_multi_depth=True` across all 4 combinations:
       - 2-ring concentric pre-relief rim collar runs inner->outer (`r_ring_0 < r_ring_1`) when
         `inside_out` and outer->inner (`r_ring_0 > r_ring_1`) when `outside_in`.
       - Progressive Z safety is strictly top-down and zero gouging occurs.
    """
    blank_in_out = BlankSetup(
        diameter=24.0,
        thickness=3.0,
        rim_margin=0.4,
        grid_resolution=0.05,
        default_cut_direction="normal",
        default_radial_direction="inside_out",
    )
    blank_out_in = blank_in_out.model_copy(update={"default_radial_direction": "outside_in"})
    grid = create_coin_grid(blank_in_out)

    setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=1.4,
        face_depth=0.25,
        top_offset=0.10,
        relief_depth=0.75,
        smoothing_sigma=0.0,
    )
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)
    r_inner = grid.cut_radius - setup.rim_width

    norm_relief = np.zeros(grid.shape, dtype=np.float32)
    norm_relief[rr <= 4.0] = 1.0
    skirt = (rr > 4.0) & (rr <= 4.7)
    norm_relief[skirt] = np.clip(1.0 - (rr[skirt] - 4.0) / 0.70, 0.0, 1.0).astype(np.float32)
    # Narrow 0.85mm slot through central boss unreachable by 3.175mm rougher
    norm_relief[(np.abs(yy) <= 0.42) & (np.abs(xx) <= 3.4)] = 0.0

    target_z = build_target_surface_z(norm_relief, grid, setup)
    stock0 = np.zeros(grid.shape, dtype=np.float32)

    t_flat = ToolDefinition(id="t_flat", name="3.175 Flat", tool_number=1, tool_type=ToolType.FLAT, diameter=3.175)
    t_ball = ToolDefinition(id="t_ball", name="0.8 Ball", tool_number=2, tool_type=ToolType.BALL, diameter=0.8)
    r_rim_contact_expected = r_inner - 0.5 * t_ball.diameter

    # Skim top and rough so rim top is clean while deep rim fillet & central slot remain for t_ball
    op_face = OperationParams(
        id="op_f",
        name="0. Face",
        tool_id="t_flat",
        strategy=StrategyType.FACE_TOP,
        stepover=1.40,
        max_stepdown=0.15,
    )
    res_face = plan_operation(
        op_face, t_flat, target_z, stock0, grid, blank_in_out, face_depth=setup.face_depth, side_setup=setup
    )
    op_rough = OperationParams(
        id="op_r",
        name="1. Rough",
        tool_id="t_flat",
        strategy=StrategyType.WATERLINE_ROUGH,
        stepover=1.15,
        max_stepdown=0.25,
        stock_to_leave_z=0.05,
        stock_to_leave_xy=0.05,
    )
    res_rough = plan_operation(
        op_rough,
        t_flat,
        target_z,
        res_face.stock_after,
        grid,
        blank_in_out,
        face_depth=setup.face_depth,
        side_setup=setup,
    )

    # -------------------------------------------------------------------------
    # Part A: Full Continuous `SPIRAL_FINISH` (`smart_multi_depth=False`) 4-Way Matrix
    # -------------------------------------------------------------------------
    results_4way = {}
    for rad_dir in ("inside_out", "outside_in"):
        for cut_dir in ("normal", "reverse"):
            op_sp = OperationParams(
                id=f"sp_{rad_dir}_{cut_dir}",
                name="2. Spiral Finish",
                tool_id="t_ball",
                strategy=StrategyType.SPIRAL_FINISH,
                stepover=0.18,
                max_stepdown=0.30,
                rest_machining=True,
                smart_multi_depth=False,
                skip_finished_areas=False,
                radial_direction=rad_dir,
                cut_direction=cut_dir,
            )
            res_sp = plan_operation(
                op_sp,
                t_ball,
                target_z,
                res_rough.stock_after,
                grid,
                blank_in_out,
                face_depth=setup.face_depth,
                side_setup=setup,
            )
            results_4way[(rad_dir, cut_dir)] = res_sp
            lbl = f"spiral_{rad_dir}_{cut_dir}"
            _assert_cnc_z_plunge_and_gouge_safety(res_sp, target_z, grid.cut_mask, gouge_tol=0.05, label=lbl)

            assert len(res_sp.chains) == 2, f"[{lbl}] Expected [spiral, rim] or [rim, spiral], got {len(res_sp.chains)}"
            cut_moves = [m for m in res_sp.moves if m.kind == "cut"]
            assert len(cut_moves) > 200
            r_first = math.hypot(cut_moves[0].x, cut_moves[0].y)
            r_last = math.hypot(cut_moves[-1].x, cut_moves[-1].y)

            # Verify phase-aligned transition between spiral and rim collar has zero cross-coin
            # rapid or Safe-Z retract (XY step between spiral and rim is ~0.55 * stepover = 0.10 mm!)
            first_cut_idx = next(i for i, m in enumerate(res_sp.moves) if m.kind == "cut")
            last_cut_idx = max(i for i, m in enumerate(res_sp.moves) if m.kind == "cut")
            mid_moves = res_sp.moves[first_cut_idx : last_cut_idx + 1]
            horiz_rapids = [
                mid_moves[k]
                for k in range(1, len(mid_moves))
                if mid_moves[k].kind == "rapid"
                and math.hypot(mid_moves[k].x - mid_moves[k - 1].x, mid_moves[k].y - mid_moves[k - 1].y) > 1e-3
            ]
            assert horiz_rapids == [], (
                f"[{lbl}] Expected zero horizontal rapid moves during spiral<->rim pass, found: {horiz_rapids[:3]}"
            )
            assert all(m.z < blank_in_out.safe_z - 1.0 for m in mid_moves), (
                f"[{lbl}] Unexpected full Safe-Z retract during spiral<->rim pass!"
            )
            max_mid_xy_step = max(
                math.hypot(mid_moves[k].x - mid_moves[k - 1].x, mid_moves[k].y - mid_moves[k - 1].y)
                for k in range(1, len(mid_moves))
            )
            assert max_mid_xy_step < 1.5, (
                f"[{lbl}] Unexpected cross-coin jump of {max_mid_xy_step:.3f} mm during cutting!"
            )
            link_xy_dist = math.hypot(
                float(res_sp.chains[1].points[0, 0] - res_sp.chains[0].points[-1, 0]),
                float(res_sp.chains[1].points[0, 1] - res_sp.chains[0].points[-1, 1]),
            )
            assert link_xy_dist == pytest.approx(0.55 * op_sp.stepover, abs=0.05), (
                f"[{lbl}] Expected phase-aligned radial step ~{0.55 * op_sp.stepover:.3f} mm between "
                f"chains[0] end and chains[1] start, got {link_xy_dist:.3f} mm!"
            )

            rim_sign = 1.0 if cut_dir == "normal" else -1.0
            if rad_dir == "inside_out":
                # Spiral (`priority == 1`) FIRST near center -> Rim collar (`priority == 2`) LAST at r_rim_contact
                sp_chain, rim_chain = res_sp.chains[0], res_sp.chains[1]
                assert sp_chain.priority == 1 and rim_chain.priority >= 2
                assert r_first < 0.8, f"[{lbl}] Expected inside_out to start near center, got r_first={r_first:.3f}"
                assert r_last == pytest.approx(r_rim_contact_expected, abs=0.06), (
                    f"[{lbl}] Expected inside_out to finish on outer rim collar {r_rim_contact_expected:.3f}, got {r_last:.3f}"
                )
                # Spiral angular sweep: normal = CCW (+), reverse = CW (-)
                assert _signed_angular_sweep_rad(sp_chain.points) * rim_sign > 80.0
            else:
                # Rim collar (`priority == 2`) FIRST at r_rim_contact -> Spiral (`priority == 1`) SECOND into center
                rim_chain, sp_chain = res_sp.chains[0], res_sp.chains[1]
                assert rim_chain.priority >= 2 and sp_chain.priority == 1
                assert r_first == pytest.approx(r_rim_contact_expected, abs=0.06), (
                    f"[{lbl}] Expected outside_in to start on outer rim collar {r_rim_contact_expected:.3f}, got {r_first:.3f}"
                )
                assert r_last < 0.8, f"[{lbl}] Expected outside_in to finish near center, got r_last={r_last:.3f}"
                # Outside-in spiral winds inward: normal = (-theta), reverse = (+theta)
                assert _signed_angular_sweep_rad(sp_chain.points) * (-rim_sign) > 80.0

            # Outer circular rim collar always orbits CCW (+) for normal and CW (-) for reverse
            assert _signed_angular_sweep_rad(rim_chain.points) * rim_sign > 6.0

    # Inheritance from `blank_out_in` via `radial_direction="default"` and explicit override back to `"inside_out"`
    op_sp_def = OperationParams(
        id="sp_inh",
        name="2. Spiral Default",
        tool_id="t_ball",
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.18,
        max_stepdown=0.30,
        rest_machining=True,
        smart_multi_depth=False,
        skip_finished_areas=False,
        radial_direction="default",
        cut_direction="normal",
    )
    op_sp_ovr_in = op_sp_def.model_copy(update={"radial_direction": "inside_out"})
    res_inh_oi = plan_operation(
        op_sp_def, t_ball, target_z, res_rough.stock_after, grid, blank_out_in, face_depth=setup.face_depth, side_setup=setup
    )
    res_ovr_io = plan_operation(
        op_sp_ovr_in, t_ball, target_z, res_rough.stock_after, grid, blank_out_in, face_depth=setup.face_depth, side_setup=setup
    )
    assert [(m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_inh_oi.moves] == [
        (m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5))
        for m in results_4way[("outside_in", "normal")].moves
    ]
    assert [(m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_ovr_io.moves] == [
        (m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5))
        for m in results_4way[("inside_out", "normal")].moves
    ]

    # -------------------------------------------------------------------------
    # Part B: `SPIRAL_FINISH` with `smart_multi_depth=True` (2-ring pre-relief collar + top-down Z)
    # -------------------------------------------------------------------------
    for rad_dir in ("inside_out", "outside_in"):
        for cut_dir in ("normal", "reverse"):
            op_smd = OperationParams(
                id=f"sp_smd_{rad_dir}_{cut_dir}",
                name="2. Spiral SmartMD",
                tool_id="t_ball",
                strategy=StrategyType.SPIRAL_FINISH,
                stepover=0.18,
                max_stepdown=0.18,
                rest_machining=True,
                smart_multi_depth=True,
                skip_finished_areas=False,
                radial_direction=rad_dir,
                cut_direction=cut_dir,
            )
            # Run directly after `res_face.stock_after` so both concentric pre-relief rim collar rings
            # (`k_pre = 0` and `k_pre = 1`) AND interior pre-relief contours/scanlines are active!
            res_smd = plan_operation(
                op_smd,
                t_ball,
                target_z,
                res_face.stock_after,
                grid,
                blank_in_out,
                face_depth=setup.face_depth,
                side_setup=setup,
            )
            lbl = f"spiral_smd_{rad_dir}_{cut_dir}"
            _assert_cnc_z_plunge_and_gouge_safety(res_smd, target_z, grid.cut_mask, gouge_tol=0.05, label=lbl)
            assert res_smd.stats.pre_relief_passes >= 2, f"[{lbl}] Expected >=2 pre-relief passes!"

            # All pre-relief chains execute before main finish chains, with strictly increasing pass_group
            roles_seq = [c.role for c in res_smd.chains]
            assert max(i for i, r in enumerate(roles_seq) if r == "pre_relief") < min(
                i for i, r in enumerate(roles_seq) if r == "finish"
            )
            pre_grps = _consecutive_pass_group_mean_zs(res_smd.chains, role_filter="pre_relief")
            assert len(pre_grps) >= 2
            for k in range(1, len(pre_grps)):
                assert pre_grps[k][0] > pre_grps[k - 1][0]
                assert pre_grps[k][1] < pre_grps[k - 1][1] - 0.03, (
                    f"[{lbl}] Pre-relief Z passes not top-down: {pre_grps}"
                )

            # Check 2-ring concentric pre-relief collar radial order on first pre-relief pass
            grp0 = pre_grps[0][0]
            pre_rim_rings = [
                c
                for c in res_smd.chains
                if c.role == "pre_relief" and c.pass_group == grp0 and c.priority >= 2 and not c.reversible
            ]
            assert len(pre_rim_rings) == 2, (
                f"[{lbl}] Expected 2 concentric pre-relief rim collar rings on pass {grp0}, got {len(pre_rim_rings)}"
            )
            r_ring_0 = float(np.hypot(pre_rim_rings[0].points[:, 0], pre_rim_rings[0].points[:, 1]).mean())
            r_ring_1 = float(np.hypot(pre_rim_rings[1].points[:, 0], pre_rim_rings[1].points[:, 1]).mean())
            rim_sign = 1.0 if cut_dir == "normal" else -1.0
            for rc in pre_rim_rings:
                assert _signed_angular_sweep_rad(rc.points) * rim_sign > 6.0
            if rad_dir == "inside_out":
                assert r_ring_0 < r_ring_1 - 0.10, (
                    f"[{lbl}] Expected pre-relief collar inner->outer, got r0={r_ring_0:.3f}, r1={r_ring_1:.3f}"
                )
            else:
                assert r_ring_0 > r_ring_1 + 0.10, (
                    f"[{lbl}] Expected pre-relief collar outer->inner, got r0={r_ring_0:.3f}, r1={r_ring_1:.3f}"
                )


def test_chamfer_rim_four_way_radial_and_cut_direction_matrix_and_z_floor_guard():
    """
    Verify `CHAMFER_RIM` with both `chamfer_inner=True` and `chamfer_outer=True` and multiple Z stepdowns
    across all 4 orthogonal combinations of `radial_direction` ("inside_out" vs "outside_in") x
    `cut_direction` ("normal" CCW vs "reverse" CW):
    1. `inside_out`: ALL inner bevel cuts (`r < r_inner`) execute strictly BEFORE ALL outer bevel cuts
       (`r > r_blank`), while each bevel steps strictly top-down in Z (`z_high -> z_low`).
    2. `outside_in`: ALL outer bevel cuts (`r > r_blank`) execute strictly BEFORE ALL inner bevel cuts
       (`r < r_inner`), while each bevel still steps strictly top-down in Z AND the inner bevel still
       respects the interior `z_cl` safety floor (lifting cleanly over raised relief near `r_inner`)!
    3. Default inheritance from `blank.default_radial_direction` and per-op override on `CHAMFER_RIM`.
    """
    blank_io = BlankSetup(
        diameter=24.0,
        thickness=3.0,
        rim_margin=0.0,
        grid_resolution=0.05,
        default_cut_direction="normal",
        default_radial_direction="inside_out",
    )
    blank_oi = blank_io.model_copy(update={"default_radial_direction": "outside_in"})
    grid = create_coin_grid(blank_io)
    r_blank = blank_io.diameter * 0.5

    setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=1.4,
        face_depth=0.20,
        top_offset=0.04,
        relief_depth=0.75,
        smoothing_sigma=0.0,
    )
    r_inner = grid.cut_radius - setup.rim_width
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)
    ang_deg = (np.degrees(np.arctan2(yy, xx)) + 360.0) % 360.0

    # Place a high interior relief tab right up against `r_inner` in sector [20°, 70°]
    # (`z = -0.24 mm`, higher than deepest nominal chamfer Z `-0.46 mm`!) so `z_cl_interior`
    # MUST actively guard and lift the inner chamfer in that sector!
    norm_relief = np.zeros(grid.shape, dtype=np.float32)
    high_tab = (rr >= (r_inner - 1.2)) & (rr <= r_inner) & (ang_deg >= 20.0) & (ang_deg <= 70.0)
    norm_relief[high_tab] = 1.0

    target_z = build_target_surface_z(norm_relief, grid, setup)
    stock_skimmed = np.full(grid.shape, np.float32(-setup.face_depth), dtype=np.float32)

    t_chamfer = ToolDefinition(
        id="t_cham",
        name="90deg Chamfer",
        tool_number=4,
        tool_type=ToolType.V_ENGRAVE,
        category=ToolCategory.CHAMFER,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=90.0,
    )

    interior_guard_mask = grid.radius_map < (r_inner - 0.10)
    ref_moves = {}

    for rad_dir in ("inside_out", "outside_in"):
        for cut_dir in ("normal", "reverse"):
            op_ch = OperationParams(
                id=f"ch_{rad_dir}_{cut_dir}",
                name="5. Rim Chamfer",
                tool_id="t_cham",
                strategy=StrategyType.CHAMFER_RIM,
                max_stepdown=0.07,
                chamfer_inner=True,
                chamfer_outer=True,
                chamfer_width=0.20,
                chamfer_tip_offset=0.06,
                radial_direction=rad_dir,
                cut_direction=cut_dir,
            )
            res_ch = plan_operation(
                op_ch,
                t_chamfer,
                target_z,
                stock_skimmed,
                grid,
                blank_io,
                face_depth=setup.face_depth,
                side_setup=setup,
            )
            lbl = f"chamfer_{rad_dir}_{cut_dir}"
            # Verify zero upward plunges AND zero gouging of the high interior relief tab inside `r < r_inner`!
            _assert_cnc_z_plunge_and_gouge_safety(
                res_ch, target_z, interior_guard_mask, gouge_tol=0.03, label=lbl
            )
            ref_moves[(rad_dir, cut_dir)] = res_ch.moves

            in_indices = [
                i
                for i, c in enumerate(res_ch.chains)
                if float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) < r_inner
            ]
            out_indices = [
                i
                for i, c in enumerate(res_ch.chains)
                if float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) > r_blank
            ]
            assert len(in_indices) >= 3 and len(out_indices) >= 3
            assert len(in_indices) + len(out_indices) == len(res_ch.chains)

            cut_moves = [m for m in res_ch.moves if m.kind == "cut"]
            in_move_idxs = [i for i, m in enumerate(cut_moves) if math.hypot(m.x, m.y) < r_inner]
            out_move_idxs = [i for i, m in enumerate(cut_moves) if math.hypot(m.x, m.y) > r_blank]
            assert len(in_move_idxs) > 500 and len(out_move_idxs) > 500

            if rad_dir == "inside_out":
                assert max(in_indices) < min(out_indices), (
                    f"[{lbl}] Expected all inner bevel chains before outer bevel chains!"
                )
                assert max(in_move_idxs) < min(out_move_idxs), (
                    f"[{lbl}] Expected all inner bevel cuts before outer bevel cuts!"
                )
            else:
                assert max(out_indices) < min(in_indices), (
                    f"[{lbl}] Expected all outer bevel chains before inner bevel chains!"
                )
                assert max(out_move_idxs) < min(in_move_idxs), (
                    f"[{lbl}] Expected all outer bevel cuts before inner bevel cuts!"
                )

            # Each bevel independently steps strictly top-down in Z and sweeps in expected CW/CCW direction
            sign_exp = 1.0 if cut_dir == "normal" else -1.0
            in_chs = [res_ch.chains[i] for i in in_indices]
            out_chs = [res_ch.chains[i] for i in out_indices]
            for edge_name, edge_chs in (("inner", in_chs), ("outer", out_chs)):
                z_mins = [float(c.points[:, 2].min()) for c in edge_chs]
                for k in range(1, len(z_mins)):
                    assert z_mins[k] < z_mins[k - 1] - 0.03, (
                        f"[{lbl}:{edge_name}] Bevel Z steps not strictly top-down: {z_mins}"
                    )
                for c in edge_chs:
                    sw = _signed_angular_sweep_rad(c.points)
                    assert sw * sign_exp > 6.2, f"[{lbl}:{edge_name}] Wrong angular sweep {sw:.3f}!"

            # Deepest inner bevel ring MUST actively lift over the [20°, 70°] high interior relief tab
            deepest_in_pts = in_chs[-1].points
            z_span_inner = float(deepest_in_pts[:, 2].max() - deepest_in_pts[:, 2].min())
            assert z_span_inner > 0.08, (
                f"[{lbl}] Inner chamfer failed to lift over interior z_cl floor (z_span={z_span_inner:.4f})!"
            )

    # Verify `"default"` inheritance from `blank_oi` and per-op override back to `"inside_out"`
    op_ch_def = OperationParams(
        id="ch_def",
        name="5. Rim Chamfer Default",
        tool_id="t_cham",
        strategy=StrategyType.CHAMFER_RIM,
        max_stepdown=0.07,
        chamfer_inner=True,
        chamfer_outer=True,
        chamfer_width=0.20,
        chamfer_tip_offset=0.06,
        radial_direction="default",
        cut_direction="reverse",
    )
    op_ch_ovr_io = op_ch_def.model_copy(update={"radial_direction": "inside_out"})
    res_ch_inh_oi = plan_operation(
        op_ch_def, t_chamfer, target_z, stock_skimmed, grid, blank_oi, face_depth=setup.face_depth, side_setup=setup
    )
    res_ch_ovr_io = plan_operation(
        op_ch_ovr_io, t_chamfer, target_z, stock_skimmed, grid, blank_oi, face_depth=setup.face_depth, side_setup=setup
    )
    assert [(m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_ch_inh_oi.moves] == [
        (m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5))
        for m in ref_moves[("outside_in", "reverse")]
    ]
    assert [(m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5)) for m in res_ch_ovr_io.moves] == [
        (m.kind, round(m.x, 5), round(m.y, 5), round(m.z, 5))
        for m in ref_moves[("inside_out", "reverse")]
    ]


def test_radial_direction_server_cache_signatures_and_api_roundtrip():
    """
    Verify:
    1. Flipping `blank.default_radial_direction`:
       - Does NOT change `_compute_side_env_sig` (heightmap cache stays warm).
       - Does NOT change `_compute_op_calc_sig` for `FACE_TOP`, `WATERLINE_ROUGH`,
         `RASTER_FINISH`, or `REST_DETAIL`.
       - DOES change `_compute_op_calc_sig` for `"default"` `SPIRAL_FINISH` and `CHAMFER_RIM`.
       - Does NOT change `_compute_op_calc_sig` for a `SPIRAL_FINISH` or `CHAMFER_RIM`
         explicitly pinned to `radial_direction="inside_out"` or `"outside_in"`.
    2. `/api/project`, `/api/project/export`, `/api/project/import`, and incremental
       `/api/generate-toolpaths` round-trip and selectively invalidate only affected passes.
    """
    from coincam.server import _compute_op_calc_sig, _compute_side_env_sig

    proj = build_default_project()
    tool_map = {t.id: t for t in proj.tools}

    proj_oi = proj.model_copy(deep=True)
    proj_oi.blank.default_radial_direction = "outside_in"

    # 1. Heightmap environment signature stays identical
    assert _compute_side_env_sig(proj, "obverse", server_mod.SESSION.assets) == _compute_side_env_sig(
        proj_oi, "obverse", server_mod.SESSION.assets
    )

    # 2. Non-radial strategies (`WATERLINE_ROUGH`, `RASTER_FINISH`, `REST_DETAIL`) do NOT change sig
    op_face = proj.operations_obverse[0]
    op_rough = proj.operations_obverse[1]
    op_spiral = proj.operations_obverse[2]
    op_detail = proj.operations_obverse[3]
    op_chamfer = proj.operations_obverse[4]
    op_raster = op_spiral.model_copy(update={"strategy": StrategyType.RASTER_FINISH})

    for non_rad_op in (op_rough, op_raster, op_detail):
        t_nr = tool_map[non_rad_op.tool_id]
        assert _compute_op_calc_sig(non_rad_op, t_nr, proj.blank) == _compute_op_calc_sig(
            non_rad_op, t_nr, proj_oi.blank
        ), f"Non-radial strategy {non_rad_op.strategy} should not change sig when default_radial_direction flips!"

    # `"default"` `FACE_TOP`, `SPIRAL_FINISH`, and `CHAMFER_RIM` DO change sig; pinned ops do NOT
    for rad_op in (op_face, op_spiral, op_chamfer):
        t_r = tool_map[rad_op.tool_id]
        op_d = rad_op.model_copy(update={"radial_direction": "default", "spiral_outside_in": False})
        op_pin_io = rad_op.model_copy(update={"radial_direction": "inside_out", "spiral_outside_in": False})
        op_pin_oi = rad_op.model_copy(update={"radial_direction": "outside_in", "spiral_outside_in": True})

        sig_d_io = _compute_op_calc_sig(op_d, t_r, proj.blank)
        sig_d_oi = _compute_op_calc_sig(op_d, t_r, proj_oi.blank)
        sig_pin_io_b_io = _compute_op_calc_sig(op_pin_io, t_r, proj.blank)
        sig_pin_io_b_oi = _compute_op_calc_sig(op_pin_io, t_r, proj_oi.blank)
        sig_pin_oi_b_io = _compute_op_calc_sig(op_pin_oi, t_r, proj.blank)
        sig_pin_oi_b_oi = _compute_op_calc_sig(op_pin_oi, t_r, proj_oi.blank)

        assert sig_d_io != sig_d_oi
        assert sig_d_io == sig_pin_io_b_io == sig_pin_io_b_oi
        assert sig_d_oi == sig_pin_oi_b_io == sig_pin_oi_b_oi

    # 3. API round-trip & incremental cache reuse via TestClient
    client = TestClient(app)
    api_proj = client.get("/api/project").json()
    assert api_proj["blank"]["default_radial_direction"] == "inside_out"
    assert all(o["radial_direction"] == "default" for o in api_proj["operations_obverse"])

    # Enable Rim Chamfer (inner + outer) and configure fast pipeline:
    #   Step 0: WATERLINE_ROUGH (`radial_direction="default"`, non-radial -> stays cached!)
    #   Step 1: SPIRAL_FINISH (`radial_direction="default"` -> recomputes when blank flips!)
    #   Step 2: REST_DETAIL (downstream of Step 1 -> recomputes when Step 1 recomputes!)
    #   Step 3: CHAMFER_RIM (`radial_direction="default"` -> recomputes when blank flips!)
    api_proj["blank"]["diameter"] = 18.0
    api_proj["blank"]["rim_margin"] = 0.0
    api_proj["blank"]["grid_resolution"] = 0.08
    api_proj["blank"]["default_radial_direction"] = "inside_out"
    api_proj["sync_operations"] = False

    api_proj["operations_obverse"][4]["enabled"] = True
    api_proj["operations_obverse"][4]["chamfer_inner"] = True
    api_proj["operations_obverse"][4]["chamfer_outer"] = True
    api_proj["operations_reverse"][2]["radial_direction"] = "outside_in"

    r_save = client.post("/api/project", json=api_proj)
    assert r_save.status_code == 200
    got = client.get("/api/project").json()
    assert got["blank"]["default_radial_direction"] == "inside_out"
    assert got["operations_reverse"][2]["radial_direction"] == "outside_in"
    assert got["operations_reverse"][2]["spiral_outside_in"] is True

    # Run 1 (`default_radial_direction = "inside_out"`)
    r_gen1 = client.post("/api/generate-toolpaths", json={"project": got, "side": "obverse"})
    assert r_gen1.status_code == 200
    cache1 = server_mod.SESSION.cam_cache["obverse"]
    assert len(cache1.steps) == 4
    fine_target_id_1 = id(cache1.fine_target_z)
    res_rough_1 = cache1.steps[0].result
    res_spiral_1 = cache1.steps[1].result
    res_detail_1 = cache1.steps[2].result
    res_chamfer_1 = cache1.steps[3].result

    # Flip shared `default_radial_direction` to `"outside_in"` -> `WATERLINE_ROUGH` stays cached!
    got["blank"]["default_radial_direction"] = "outside_in"
    r_gen2 = client.post("/api/generate-toolpaths", json={"project": got, "side": "obverse"})
    assert r_gen2.status_code == 200
    cache2 = server_mod.SESSION.cam_cache["obverse"]
    assert id(cache2.fine_target_z) == fine_target_id_1
    assert cache2.steps[0].result is res_rough_1, "WATERLINE_ROUGH must remain cached when default_radial_direction flips!"
    assert cache2.steps[1].result is not res_spiral_1, "Default SPIRAL_FINISH must recompute!"
    assert cache2.steps[2].result is not res_detail_1, "Downstream REST_DETAIL must recompute!"
    assert cache2.steps[3].result is not res_chamfer_1, "Default CHAMFER_RIM must recompute!"

    # Confirm Step 1 main finish spiral reversed radial start/end and Step 3 chamfer reversed inner/outer order
    sp1_cuts = [m for m in res_spiral_1.moves if m.kind == "cut" and m.role == "finish"]
    sp2_cuts = [m for m in cache2.steps[1].result.moves if m.kind == "cut" and m.role == "finish"]
    assert math.hypot(sp1_cuts[0].x, sp1_cuts[0].y) < 0.8
    assert math.hypot(sp1_cuts[-1].x, sp1_cuts[-1].y) > 6.5
    assert math.hypot(sp2_cuts[0].x, sp2_cuts[0].y) > 6.5
    assert math.hypot(sp2_cuts[-1].x, sp2_cuts[-1].y) < 0.8

    # Also verify pinning Step 1 to `radial_direction="outside_in"` keeps Steps 0, 1, 2 cached when blank flips back!
    res_spiral_2 = cache2.steps[1].result
    res_detail_2 = cache2.steps[2].result
    res_chamfer_2 = cache2.steps[3].result
    got["operations_obverse"][2]["radial_direction"] = "outside_in"
    got["blank"]["default_radial_direction"] = "inside_out"
    r_gen3 = client.post("/api/generate-toolpaths", json={"project": got, "side": "obverse"})
    assert r_gen3.status_code == 200
    cache3 = server_mod.SESSION.cam_cache["obverse"]
    assert cache3.steps[0].result is res_rough_1, "WATERLINE_ROUGH must stay cached!"
    assert cache3.steps[1].result is res_spiral_2, "Pinned SPIRAL_FINISH ('outside_in') must stay cached!"
    assert cache3.steps[2].result is res_detail_2, "Downstream REST_DETAIL must stay cached when upstream stayed cached!"
    assert cache3.steps[3].result is not res_chamfer_2, "Default CHAMFER_RIM must recompute back to inside_out!"
    got["blank"]["default_radial_direction"] = "outside_in"

    ch1_cuts = [m for m in res_chamfer_1.moves if m.kind == "cut"]
    ch2_cuts = [m for m in res_chamfer_2.moves if m.kind == "cut"]
    ch3_cuts = [m for m in cache3.steps[3].result.moves if m.kind == "cut"]
    assert math.hypot(ch1_cuts[0].x, ch1_cuts[0].y) < 8.0 < math.hypot(ch1_cuts[-1].x, ch1_cuts[-1].y)
    assert math.hypot(ch2_cuts[0].x, ch2_cuts[0].y) > 9.0 > math.hypot(ch2_cuts[-1].x, ch2_cuts[-1].y)
    assert math.hypot(ch3_cuts[0].x, ch3_cuts[0].y) < 8.0 < math.hypot(ch3_cuts[-1].x, ch3_cuts[-1].y)

    # Export & re-import `.coincam.json` round-trip check
    r_exp = client.post("/api/project/export", json={"project": got, "include_models": False})
    assert r_exp.status_code == 200
    r_imp = client.post(
        "/api/project/import",
        files={"file": ("radial_dir_roundtrip.coincam.json", r_exp.content, "application/json")},
    )
    assert r_imp.status_code == 200
    imp_proj = r_imp.json()["project"]
    assert imp_proj["blank"]["default_radial_direction"] == "outside_in"
    assert imp_proj["operations_reverse"][2]["radial_direction"] == "outside_in"
    assert imp_proj["operations_reverse"][2]["spiral_outside_in"] is True


def test_radial_direction_frontend_syntax_dom_ids_and_bindings():
    """
    Verify:
    1. `node --input-type=module --check < static/app.js` passes with exit code 0.
    2. `#defaultRadialDirection` exists inside `#settingsModal` in `static/index.html` with
       `"inside_out"` and `"outside_in"` options, and 100% static `document.getElementById("...")`
       parity holds between `static/app.js` and `static/index.html`.
    3. `static/app.js` wires `#defaultRadialDirection`, `isRadialStrategy`, `getOpRadialMode`,
       `.op-radial-dir`, `· Out→In` collapsed summary badge, `spiral_outside_in` sync, and
       `radial_direction: "default"` in all 3 JS op-creation sites.
    """
    import re
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"
    app_js_path = static_dir / "app.js"
    index_html_path = static_dir / "index.html"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to verify static/app.js"

    app_js_bytes = app_js_path.read_bytes()
    chk = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_bytes,
        capture_output=True,
    )
    assert chk.returncode == 0, f"static/app.js syntax error:\n{chk.stderr.decode('utf-8', 'replace')}"

    app_js = app_js_bytes.decode("utf-8")
    index_html = index_html_path.read_text(encoding="utf-8")

    # Check HTML `#defaultRadialDirection` select & options inside `#settingsModal`
    html_ids = set(re.findall(r'\bid=["\']([^"\']+)["\']', index_html))
    assert "defaultRadialDirection" in html_ids
    assert "settingsModal" in html_ids

    sel_match = re.search(
        r'<select\s+id=["\']defaultRadialDirection["\'][^>]*>(.*?)</select>',
        index_html,
        flags=re.DOTALL,
    )
    assert sel_match is not None, "Missing <select id='defaultRadialDirection'> in static/index.html"
    opt_vals = re.findall(r'<option\s+value=["\']([^"\']+)["\']', sel_match.group(1))
    assert opt_vals == ["inside_out", "outside_in"]

    # Every literal DOM ID helper call in `static/app.js` must exist in `static/index.html`
    js_literal_ids = set(
        re.findall(
            r'(?:document\.getElementById|setInputValueUnlessFocused|readBoundedNum|normalizeCommittedInput)\(\s*["\']([^"\']+)["\']',
            app_js,
        )
    )
    missing_ids = sorted(js_literal_ids - html_ids)
    assert missing_ids == [], f"static/app.js references missing HTML IDs: {missing_ids}"
    assert "defaultRadialDirection" in js_literal_ids

    # Check JS bindings for `#defaultRadialDirection`, `.op-radial-dir`, `Out→In` badge, and 3 op factories
    assert re.search(
        r'setInputValueUnlessFocused\(\s*"defaultRadialDirection"\s*,\s*p\.blank\.default_radial_direction\s*\|\|\s*"inside_out"',
        app_js,
    )
    assert re.search(
        r'p\.blank\.default_radial_direction\s*=\s*document\.getElementById\("defaultRadialDirection"\)\.value\s*\|\|\s*"inside_out"',
        app_js,
    )
    assert 'document.getElementById("defaultRadialDirection").addEventListener("change"' in app_js
    assert "function isRadialStrategy(strategy)" in app_js
    assert "function getOpRadialMode(op)" in app_js
    assert 'class="op-radial-dir"' in app_js
    assert 'card.querySelector(".op-radial-dir")' in app_js
    assert "op.radial_direction = e.target.value;" in app_js
    assert 'op.spiral_outside_in = e.target.value === "outside_in";' in app_js
    assert 'summaryBadgeText += " · Out→In"' in app_js

    factory_init_matches = re.findall(r'\bradial_direction:\s*["\']default["\']', app_js)
    assert len(factory_init_matches) >= 3, (
        f"Expected radial_direction: 'default' in all 3 JS op-creation sites, found {len(factory_init_matches)}"
    )


def test_coincam_decoupled_from_monitor_redirect_and_http_gcode_bridge(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verify Stage 2 CoinCAM <-> standalone `z1-monitor` (`:8421`) decoupling, HTTP G-code bridge,
    and `#btnConfirmDownload` auto-closing `#gcodeModal` on download:
      1. `coincam/monitor`, `static/monitor.*`, `xteink_firmware`, and `xteink_crosspoint_plugin`
         no longer exist inside `coincam`, and zero Python files in `coincam/` import `coincam.monitor`.
      2. `GET /monitor` and `GET /monitor/` redirect (`307`) to `http://testserver:8421/monitor`
         (preserving query string) and respect `Z1_MONITOR_URL` env override without doubling `/monitor`.
      3. `_push_exported_gcode_to_monitor` with an unreachable loopback port returns cleanly without
         raising, AND with a local `http.server.HTTPServer` mock on `127.0.0.1:<ephemeral>` (`wait=True`)
         delivers exact JSON `{filename, content, source: "coincam", select: True/False}` to
         `/api/monitor/load-nc`.
      4. `node --input-type=module --check < static/app.js` passes, `#btnOpenMonitor` points to
         `:8421/monitor` dynamically for LAN hosts, and `#btnConfirmDownload` automatically closes
         `#gcodeModal` when download triggers while keeping `#gcodeModal` open if an error occurs first.
    """
    import ast
    import http.server
    import re
    import shutil
    import socket
    import subprocess
    import threading
    from types import SimpleNamespace

    from coincam.server import _push_exported_gcode_to_monitor

    repo_root = Path(__file__).resolve().parent.parent
    coincam_pkg = repo_root / "coincam"
    static_dir = repo_root / "static"

    # 1. Extracted monitor directories/files removed & zero `coincam.monitor` imports in `coincam/*.py`
    assert not (coincam_pkg / "monitor").exists()
    assert not (repo_root / "xteink_firmware").exists()
    assert not (repo_root / "xteink_crosspoint_plugin").exists()
    assert list(static_dir.glob("monitor.*")) == []

    py_files = sorted(coincam_pkg.rglob("*.py"))
    assert len(py_files) >= 8
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("coincam.monitor"), f"{py_path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                assert mod_name != "monitor" and not mod_name.startswith("monitor.") and not mod_name.startswith(
                    "coincam.monitor"
                ), f"{py_path} imports from {mod_name}"

    # 2. `GET /monitor` and `GET /monitor/` -> `307` redirect to standalone `:8421/monitor`
    client = TestClient(app)
    monkeypatch.delenv("Z1_MONITOR_URL", raising=False)

    r_mon = client.get("/monitor", follow_redirects=False)
    assert r_mon.status_code == 307
    assert r_mon.headers["location"] == "http://testserver:8421/monitor"

    r_mon_slash = client.get("/monitor/?tab=2", follow_redirects=False)
    assert r_mon_slash.status_code == 307
    assert r_mon_slash.headers["location"] == "http://testserver:8421/monitor?tab=2"

    monkeypatch.setenv("Z1_MONITOR_URL", "http://192.168.1.77:9421")
    r_env1 = client.get("/monitor", follow_redirects=False)
    assert r_env1.status_code == 307
    assert r_env1.headers["location"] == "http://192.168.1.77:9421/monitor"

    monkeypatch.setenv("Z1_MONITOR_URL", "http://192.168.1.77:9421/monitor/")
    r_env2 = client.get("/monitor?view=timeline", follow_redirects=False)
    assert r_env2.status_code == 307
    assert r_env2.headers["location"] == "http://192.168.1.77:9421/monitor?view=timeline"
    monkeypatch.delenv("Z1_MONITOR_URL", raising=False)

    # Embedded `/api/monitor/*` routes are no longer mounted on `coincam.server.app`
    assert client.get("/api/monitor/status").status_code == 404

    # 3a. Unreachable loopback port returns cleanly without raising
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]

    sample_files = [
        SimpleNamespace(filename="coin_obverse_t1.nc", content="G21\nG90\nM30\n"),
        SimpleNamespace(filename="coin_obverse_t2.nc", content="G21\nG90\nG0 Z5.0\nM30\n"),
    ]
    _push_exported_gcode_to_monitor(
        sample_files,
        monitor_base_url=f"http://127.0.0.1:{closed_port}",
        wait=True,
    )

    # 3b. Local `http.server.HTTPServer` mock receives exact JSON payloads at `/api/monitor/load-nc`
    received_requests: list[tuple[str, str, dict]] = []

    class _MockMonitorHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            received_requests.append((self.path, ctype, json.loads(raw_body.decode("utf-8"))))
            resp_bytes = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    httpd = http.server.HTTPServer(("127.0.0.1", 0), _MockMonitorHandler)
    mock_port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    try:
        # Without `Z1_MONITOR_URL` in pytest, default `monitor_base_url=None` makes zero stray calls
        _push_exported_gcode_to_monitor(sample_files, monitor_base_url=None, wait=True)
        assert received_requests == []

        # Explicit `monitor_base_url` (`wait=True`) pushes exact JSON payloads with `select=(idx == 0)`
        _push_exported_gcode_to_monitor(
            sample_files,
            monitor_base_url=f"http://127.0.0.1:{mock_port}",
            wait=True,
        )
        assert len(received_requests) == 2
        assert received_requests[0][0] == "/api/monitor/load-nc"
        assert "application/json" in received_requests[0][1].lower()
        assert received_requests[0][2] == {
            "filename": "coin_obverse_t1.nc",
            "content": "G21\nG90\nM30\n",
            "source": "coincam",
            "select": True,
        }
        assert received_requests[1][0] == "/api/monitor/load-nc"
        assert received_requests[1][2] == {
            "filename": "coin_obverse_t2.nc",
            "content": "G21\nG90\nG0 Z5.0\nM30\n",
            "source": "coincam",
            "select": False,
        }
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=2.0)

    # 4. `node --input-type=module --check < static/app.js`, `#btnOpenMonitor` `:8421/monitor`,
    #    and `#btnConfirmDownload` auto-closing `#gcodeModal` on successful download
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to verify static/app.js"

    app_js_path = static_dir / "app.js"
    index_html_path = static_dir / "index.html"
    app_js_bytes = app_js_path.read_bytes()

    chk = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_bytes,
        capture_output=True,
    )
    assert chk.returncode == 0, f"static/app.js syntax error:\n{chk.stderr.decode('utf-8', 'replace')}"

    app_js = app_js_bytes.decode("utf-8")
    index_html = index_html_path.read_text(encoding="utf-8")

    btn_mon_match = re.search(r'<a\b[^>]*\bid=["\']btnOpenMonitor["\'][^>]*>', index_html)
    assert btn_mon_match is not None, "Missing #btnOpenMonitor anchor in static/index.html"
    btn_mon_tag = btn_mon_match.group(0)
    assert 'href="http://127.0.0.1:8421/monitor"' in btn_mon_tag
    assert 'target="_blank"' in btn_mon_tag
    assert 'rel="noopener"' in btn_mon_tag
    assert 'title="Open Standalone Makera Z1 Monitor (:8421)"' in btn_mon_tag
    assert (
        'btnOpenMonitor.href = `${window.location.protocol}//${window.location.hostname || "127.0.0.1"}:8421/monitor`'
        in app_js
    )

    # Verify `#btnConfirmDownload` click handler in Node VM:
    # - Error response (`!res.ok`) alerts without triggering download or closing `#gcodeModal`
    # - Success response (`res.ok`) triggers `<a download>` click AND closes `#gcodeModal`
    vm_dl_script = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");

const anchor = 'const gcodeModal = document.getElementById("gcodeModal");';
const startIdx = src.indexOf(anchor);
if (startIdx < 0) throw new Error("Missing gcodeModal block");
const endMarker = '\n}\n\nfunction captureViewportThumbnailBase64()';
const endIdx = src.indexOf(endMarker, startIdx);
if (endIdx < 0) throw new Error("Missing end of bindEvents block");
const snippet = src.slice(startIdx, endIdx);

const handlers = {};
const gcodeModalEl = {
  style: { display: "flex" },
  addEventListener: (ev, fn) => { handlers["modal_" + ev] = fn; },
};
let clickedDownloads = [];
let alerts = [];
let nextFetchOk = false;

const sandbox = {
  state: {
    project: { post: { include_thumbnail: false } },
    activeSide: "obverse",
    lastExportThumbnailB64: "cached_b64",
    activeExportFilter: { side: "obverse", selectedOpIds: ["op1"], onlyCached: true },
  },
  readFormIntoProject: () => {},
  captureViewportThumbnailBase64: () => "thumb_b64",
  document: {
    getElementById: (id) => {
      if (id === "gcodeModal") return gcodeModalEl;
      return {
        addEventListener: (ev, fn) => { handlers[id + "_" + ev] = fn; },
      };
    },
    createElement: (tag) => ({
      tag,
      href: "",
      download: "",
      click() { clickedDownloads.push({ href: this.href, download: this.download }); },
    }),
  },
  fetch: async () => {
    if (!nextFetchOk) {
      return {
        ok: false,
        json: async () => ({ detail: "Simulated export failure" }),
      };
    }
    return {
      ok: true,
      headers: { get: (k) => (k === "Content-Disposition" ? 'attachment; filename="medallion_obv.nc"' : "") },
      blob: async () => ({ size: 12 }),
    };
  },
  URL: { createObjectURL: () => "blob:mock-nc" },
  alert: (msg) => { alerts.push(msg); },
};

vm.runInNewContext(snippet, sandbox);

(async () => {
  const onConfirm = handlers["btnConfirmDownload_click"];
  if (typeof onConfirm !== "function") throw new Error("Missing btnConfirmDownload click listener");

  // Case 1: Error before download -> modal stays open ("flex"), no download triggered
  nextFetchOk = false;
  await onConfirm();
  const afterErr = {
    display: gcodeModalEl.style.display,
    downloads: clickedDownloads.length,
    alerts: alerts.slice(),
    filterKept: sandbox.state.activeExportFilter !== null,
  };

  // Case 2: Successful download -> download triggered AND modal closes ("none")
  nextFetchOk = true;
  await onConfirm();
  const afterOk = {
    display: gcodeModalEl.style.display,
    downloads: clickedDownloads.slice(),
    thumbCleared: sandbox.state.lastExportThumbnailB64 === null,
    filterCleared: sandbox.state.activeExportFilter === null,
  };

  process.stdout.write(JSON.stringify({ afterErr, afterOk }));
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
"""
    dl_vm = subprocess.run(
        [node_bin, "-e", vm_dl_script, str(app_js_path)],
        capture_output=True,
        text=True,
    )
    assert dl_vm.returncode == 0, f"btnConfirmDownload VM check failed:\n{dl_vm.stderr}"
    dl_res = json.loads(dl_vm.stdout)
    assert dl_res["afterErr"] == {
        "display": "flex",
        "downloads": 0,
        "alerts": ["Simulated export failure"],
        "filterKept": True,
    }
    assert dl_res["afterOk"] == {
        "display": "none",
        "downloads": [{"href": "blob:mock-nc", "download": "medallion_obv.nc"}],
        "thumbCleared": True,
        "filterCleared": True,
    }


def test_grid_resolution_50nm_bounds_and_max_grid_side_oom_cap():
    """
    Verify 100× lower `BlankSetup.grid_resolution` floor (`0.00005 mm`) and `MAX_GRID_SIDE = 10001` RAM cap:
      1. `BlankSetup(diameter=40.0, grid_resolution=0.00005)` and `0.25` validate cleanly;
         `0.00004` and `0.26` raise `ValidationError`.
      2. `compute_effective_grid_resolution` returns sub-`0.005 mm` effective spacing on small blanks
         (`0.00005` when uncapped, `~0.00070 mm < 0.005 mm` on `Ø5.001 mm` at `10001` cap,
         `~0.00220 mm` on `Ø20.0 mm`) and `~0.00420 mm` on `Ø40.0 mm`.
      3. `create_coin_grid(BlankSetup(diameter=d, grid_resolution=0.00005))` guards IEEE-754 rounding so
         `grid.xx.shape[0] <= MAX_GRID_SIDE` (`10001`) strictly across `[5.001, 20.0, 40.0, 200.0]`.
    """
    import gc

    from pydantic import ValidationError

    from coincam.geometry import MAX_GRID_SIDE, compute_effective_grid_resolution

    assert MAX_GRID_SIDE == 16001
    max_inner_half = float((MAX_GRID_SIDE - 1) // 2 - 2)  # 7998.0

    b_min = BlankSetup(diameter=40.0, grid_resolution=0.00005)
    assert b_min.grid_resolution == pytest.approx(0.00005)
    b_max = BlankSetup(diameter=40.0, grid_resolution=0.25)
    assert b_max.grid_resolution == pytest.approx(0.25)

    with pytest.raises(ValidationError):
        BlankSetup(diameter=40.0, grid_resolution=0.00004)
    with pytest.raises(ValidationError):
        BlankSetup(diameter=40.0, grid_resolution=0.26)

    # Effective grid resolution checks across blank diameters against MAX_GRID_SIDE (16001)
    assert compute_effective_grid_resolution(5.001, 0.00005, max_grid_side=150001) == pytest.approx(0.00005)
    assert compute_effective_grid_resolution(5.001, 0.001) == pytest.approx(0.001)
    eff_5 = compute_effective_grid_resolution(5.001, 0.00005)
    assert eff_5 < 0.005
    assert eff_5 == pytest.approx((2.5005 + 1.0) / max_inner_half, rel=1e-9)

    eff_20 = compute_effective_grid_resolution(20.0, 0.00005)
    assert eff_20 < 0.005
    assert eff_20 == pytest.approx((10.0 + 1.0) / max_inner_half, rel=1e-9)

    eff_40 = compute_effective_grid_resolution(40.0, 0.00005)
    assert eff_40 == pytest.approx((20.0 + 1.0) / max_inner_half, rel=1e-9)
    assert 0.00262 < eff_40 < 0.00264

    eff_200 = compute_effective_grid_resolution(200.0, 0.00005)
    assert eff_200 == pytest.approx((100.0 + 1.0) / max_inner_half, rel=1e-9)

    # Stress-test IEEE-754 boundary rounding across dense diameters with compact `max_grid_side`
    # (avoids allocating multi-GB 16001×16001 arrays inside pytest while verifying exact cap math)
    for custom_side in (301, 501, 1001):
        for diam in (5.001, 7.3, 13.7, 20.0, 38.1, 40.0, 77.7, 125.0, 200.0):
            cg = create_coin_grid(
                BlankSetup(diameter=diam, grid_resolution=0.00005),
                max_grid_side=custom_side,
            )
            assert cg.xx.shape == (custom_side, custom_side)
            assert cg.yy.shape == (custom_side, custom_side)
            assert cg.shape[0] <= custom_side
            assert cg.dx == pytest.approx(
                compute_effective_grid_resolution(diam, 0.00005, max_grid_side=custom_side)
            )
            del cg
        gc.collect()


def test_grid_resolution_and_settings_server_persistence_and_cap_warnings(
    isolated_workspace_cache: Path,
):
    """
    Verify server persistence in isolated `WorkspaceSession` (`tmp_path`) & toolpath cap warnings:
      1. `POST /api/project` with `grid_resolution=0.00005` round-trips `0.00005` in `GET /api/project`,
         writes `0.00005` to `isolated_workspace_cache / "project.json"`, and reloads cleanly in a new
         `WorkspaceSession` (and modern coarse values like `0.15` also survive reload).
      2. `POST /api/preview-relief` with updated `grid_resolution` and `safe_z` persists both to
         `isolated_workspace_cache / "project.json"`.
      3. `POST /api/generate-toolpaths` when `grid_resolution` is finer than `min_safe_dx` emits a clear
         `warnings` entry reporting the capped effective grid spacing and `10,001×10,001` RAM limit.
    """
    from coincam.geometry import compute_effective_grid_resolution

    client = TestClient(app)
    proj_json_path = isolated_workspace_cache / "project.json"

    # 1. POST /api/project with 0.00005 round-trips and persists to disk
    proj = client.get("/api/project").json()
    proj["blank"]["diameter"] = 40.0
    proj["blank"]["grid_resolution"] = 0.00005
    r_save = client.post("/api/project", json=proj)
    assert r_save.status_code == 200
    assert r_save.json()["blank"]["grid_resolution"] == pytest.approx(0.00005)

    got = client.get("/api/project").json()
    assert got["blank"]["grid_resolution"] == pytest.approx(0.00005)
    assert proj_json_path.exists()
    disk_data = json.loads(proj_json_path.read_text(encoding="utf-8"))
    assert disk_data["blank"]["grid_resolution"] == pytest.approx(0.00005)

    reloaded_ws = WorkspaceSession(cache_dir=isolated_workspace_cache, persist=True)
    try:
        assert reloaded_ws.project.blank.grid_resolution == pytest.approx(0.00005)
    finally:
        reloaded_ws.machine.disconnect()

    # Modern coarse resolution (0.15 mm on a project that already has FACE_TOP) must also survive reload
    got["blank"]["grid_resolution"] = 0.15
    assert client.post("/api/project", json=got).status_code == 200
    reloaded_coarse = WorkspaceSession(cache_dir=isolated_workspace_cache, persist=True)
    try:
        assert reloaded_coarse.project.blank.grid_resolution == pytest.approx(0.15)
    finally:
        reloaded_coarse.machine.disconnect()

    # 2. POST /api/preview-relief with updated grid_resolution & safe_z also persists to project.json
    got["blank"]["grid_resolution"] = 0.001
    got["blank"]["safe_z"] = 7.25
    r_prev = client.post("/api/preview-relief", json={"project": got, "side": "obverse"})
    assert r_prev.status_code == 200
    prev_body = r_prev.json()
    assert prev_body["cam_grid_resolution"] == pytest.approx(0.001)
    assert prev_body["effective_cam_grid_resolution"] == pytest.approx(
        compute_effective_grid_resolution(40.0, 0.001), abs=1e-5
    )

    disk_after_preview = json.loads(proj_json_path.read_text(encoding="utf-8"))
    assert disk_after_preview["blank"]["grid_resolution"] == pytest.approx(0.001)
    assert disk_after_preview["blank"]["safe_z"] == pytest.approx(7.25)

    # 3. POST /api/generate-toolpaths emits cap warning and effective_grid_resolution when capped
    # Keep only roughing enabled (`FACE_TOP` disabled, `WATERLINE_ROUGH` runs on 0.04mm split rough grid)
    # while `ref_grid` exercises the 10001x10001 capped fine grid quickly.
    cap_proj = client.get("/api/project").json()
    cap_proj["blank"]["diameter"] = 20.0
    cap_proj["blank"]["grid_resolution"] = 0.00005
    for idx, op in enumerate(cap_proj["operations_obverse"]):
        op["enabled"] = op["strategy"] == "waterline_rough"
    r_gen = client.post("/api/generate-toolpaths", json={"project": cap_proj, "side": "obverse"})
    assert r_gen.status_code == 200, r_gen.text
    gen_body = r_gen.json()
    expected_eff = compute_effective_grid_resolution(20.0, 0.00005)
    assert gen_body["requested_grid_resolution"] == pytest.approx(0.00005)
    assert gen_body["effective_grid_resolution"] == pytest.approx(expected_eff, abs=1e-5)
    assert any("capped at" in w and "16,001×16,001" in w for w in gen_body["warnings"]), gen_body["warnings"]
    server_mod.SESSION.invalidate_side_cache("both")


def test_grid_resolution_frontend_html_syntax_and_live_sync_vm(tmp_path: Path):
    """
    Verify `static/index.html` and `static/app.js` `#gridRes` & `#settingsModal` synchronization:
      1. `static/index.html` `#gridRes` has `min="0.00005"`, `max="0.25"`, `step="any"`.
      2. `node --input-type=module --check < static/app.js` passes cleanly.
      3. Behavioral Node VM execution against real `static/app.js` functions & `bindEvents()` listeners:
         - Typing intermediate prefixes (`"0"`, `"0."`, `"0.000"`, `"0.0000"`) in focused `#gridRes`
           does NOT snap `#gridRes.value` or overwrite `document.activeElement` when `input`,
           `readFormIntoProject()`, or `syncFormFromProject()` runs.
         - Entering `"0.00005"` or `"0.001"` in `#gridRes` and firing `change` keeps `#gridRes.value`
           at `"0.00005"` / `"0.001"`, sets `state.project.blank.grid_resolution` to `0.00005` / `0.001`,
           sends `POST /api/project` even when NO mesh is loaded (`assetStatus.obverse.loaded === false`),
           and shows the `10,001×10,001` RAM grid-cap notice in `#gridResWarn` on a `40 mm` blank.
         - Editing `#gridRes` (`"0.0005"`) and `#safeZ` (`"8.5"`) inside `#settingsModal` and calling
           `closeSettingsModal()` (via `#btnCloseSettings2` without a prior `change` event) commits and
           flushes `POST /api/project` immediately.
    """
    import re
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"
    app_js_path = static_dir / "app.js"
    index_html_path = static_dir / "index.html"

    index_html = index_html_path.read_text(encoding="utf-8")
    grid_input_match = re.search(r'<input\b[^>]*\bid=["\']gridRes["\'][^>]*>', index_html)
    assert grid_input_match is not None, "Missing #gridRes input in static/index.html"
    grid_tag = grid_input_match.group(0)
    assert 'min="0.00005"' in grid_tag
    assert 'max="0.25"' in grid_tag
    assert 'step="any"' in grid_tag

    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to verify static/app.js"

    app_js_bytes = app_js_path.read_bytes()
    chk = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_bytes,
        capture_output=True,
    )
    assert chk.returncode == 0, f"static/app.js syntax error:\n{chk.stderr.decode('utf-8', 'replace')}"

    default_proj_json = build_default_project().model_dump_json()

    vm_script = r"""
const fs = require("fs");
const vm = require("vm");

const src = fs.readFileSync(process.argv[2], "utf8");
const initialProject = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

const s1 = src.indexOf("function getSideSetup()");
const e1 = src.indexOf("\nfunction renderOperationsList()");
const s2 = src.indexOf("function bindSliderPair(");
const e2 = src.indexOf("\nfunction captureViewportThumbnailBase64()");
if (s1 < 0 || e1 < 0 || s2 < 0 || e2 < 0) {
  throw new Error(`Slice markers missing: ${s1}, ${e1}, ${s2}, ${e2}`);
}
const extracted = src.slice(s1, e1) + "\n" + src.slice(s2, e2);

function makeClassList() {
  const set = new Set();
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => {
      const next = force === undefined ? !set.has(c) : Boolean(force);
      if (next) set.add(c);
      else set.delete(c);
      return next;
    },
    contains: (c) => set.has(c),
  };
}

const elements = new Map();
let activeEl = null;

function getOrCreateEl(id) {
  if (!elements.has(id)) {
    const listeners = {};
    const el = {
      id,
      type: id.toLowerCase().includes("check") || id === "addCoinRim" || id === "invertZ"
        || id === "zProbeEnabled" || id === "zProbePausePrompt" || id === "postAirAssist"
        || id === "postReturnG28" || id === "postIncludeThumbnail" || id === "modalIncludeThumbnail"
        || id === "commonChamferInner" || id === "commonChamferOuter" || id === "uploadBothSides"
        ? "checkbox"
        : "text",
      value: "",
      checked: false,
      disabled: false,
      textContent: "",
      innerHTML: "",
      dataset: {},
      files: [],
      style: { display: id === "settingsModal" ? "none" : "" },
      classList: makeClassList(),
      _listeners: listeners,
      addEventListener(ev, fn) {
        if (!listeners[ev]) listeners[ev] = [];
        listeners[ev].push(fn);
      },
      async dispatch(ev, extra = {}) {
        const list = listeners[ev] || [];
        for (const fn of list) {
          await fn({ target: el, stopPropagation() {}, preventDefault() {}, ...extra });
        }
      },
      focus() { activeEl = el; },
      blur() { if (activeEl === el) activeEl = null; },
      contains(other) {
        if (other === el) return true;
        if (id === "settingsModal" && other) {
          return [
            "gridRes", "flipAxis", "safeZ", "skimClearance",
            "minThicknessWarn", "defaultCutDirection", "defaultRadialDirection",
            "btnCloseSettings", "btnCloseSettings2"
          ].includes(other.id);
        }
        return false;
      },
      querySelector() { return null; },
      querySelectorAll() { return []; },
      click() {},
    };
    elements.set(id, el);
  }
  return elements.get(id);
}

const postedProjects = [];
const windowListeners = {};

// Configure unloaded mesh state ("NO mesh loaded") on obverse
initialProject.obverse.source_type = "mesh";
initialProject.obverse.source_filename = "unloaded_coin.stl";
initialProject.blank.diameter = 40.0;
initialProject.blank.grid_resolution = 0.01;

const sandbox = {
  MATERIAL_LABELS: { brass: "Brass", copper: "Copper", silver: "Silver", aluminum: "Aluminum", gold: "Gold" },
  STRATEGY_LABELS: {},
  state: {
    project: initialProject,
    activeSide: "obverse",
    activeStage: "target",
    reliefPreview: null,
    camData: { obverse: null, reverse: null },
    staleOpIds: { obverse: new Set(), reverse: new Set() },
    assetStatus: {
      obverse: { source_type: "mesh", source_filename: "unloaded_coin.stl", shared_two_sided: false, loaded: false },
      reverse: { source_type: "procedural", source_filename: null, shared_two_sided: false, loaded: false },
    },
    savedCommonBeforeLink: null,
    savedOpsBeforeLink: null,
    collapsedOps: new Set(),
    collapsedTools: new Set(),
    collapsedToolGroups: new Set(),
    toolsCollapseInitialized: true,
    toolPresetTab: new Map(),
    autolevelPreview: null,
    exportedFiles: [],
    activeExportFileIdx: 0,
    lastExportThumbnailB64: null,
    exportSubsetSelected: { obverse: null, reverse: null },
    activeExportFilter: null,
    liveProbeTimer: null,
    previewTimer: null,
    previewInFlight: false,
    previewQueued: false,
  },
  document: {
    get activeElement() { return activeEl; },
    getElementById: (id) => getOrCreateEl(id),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
    createElement: (tag) => ({ tag, href: "", download: "", style: {}, classList: makeClassList(), click() {} }),
  },
  window: {
    addEventListener: (ev, fn) => { windowListeners[ev] = fn; },
    location: { protocol: "http:", hostname: "127.0.0.1" },
  },
  fetch: async (url, opts = {}) => {
    if (url === "/api/project" && opts.method === "POST") {
      const body = JSON.parse(opts.body);
      postedProjects.push(body);
      return { ok: true, status: 200, json: async () => body };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  },
  setTimeout: (fn) => {
    const token = { fn, cleared: false };
    sandbox._timers.push(token);
    return token;
  },
  clearTimeout: (token) => {
    if (token) token.cleared = true;
  },
  _timers: [],
  escapeHtml: (v) => String(v ?? ""),
  toast: () => {},
  showToast: () => {},
  setBusy: () => {},
  isRadialStrategy: (st) => st === "spiral_finish" || st === "chamfer_rim",
  getOpRadialMode: (op) => (op && op.radial_direction) || "default",
  getToolCategory: () => "end_mill",
  ensureDiamondDragTools: () => {},
  normalizeSideAnisoFields: () => {},
  normalizeOpAnisoFields: () => {},
  syncAnisoUI: () => {},
  scheduleAnisoFieldRefresh: () => {},
  updateAnisoViewportControls: () => {},
  updateAnisoViewportBarUI: () => {},
  generateUniqueId: (p) => p + "_new",
  renderOperationsList: () => {},
  renderToolLibrary: () => {},
  renderStagePills: () => {},
  updateZProbeUI: () => {},
  updateAutoLevelSubpanels: () => {},
  updateHudSummary: () => {},
  rebuildCoinMesh: () => {},
  rebuildToolpathLines: () => {},
  rebuildProbeOverlay: () => {},
  scheduleLiveReliefRefresh: () => {},
  refreshReliefPreview: async () => {},
  refreshAutoLevelPreview: async () => {},
  exportProjectAction: async () => {},
  importProjectAction: async () => {},
  generateToolpathsAction: async () => {},
  openExportSubsetModal: () => {},
  renderExportSubsetModalList: () => {},
  refreshExportGcodeModal: async () => {},
  refreshSerialPorts: async () => {},
  updateMachineStatusUI: () => {},
  startPollingLiveProbe: () => {},
  captureViewportThumbnailBase64: () => null,
  URL: { createObjectURL: () => "blob:x", revokeObjectURL: () => {} },
  alert: () => {},
};

vm.runInNewContext(
  extracted + "\nglobalThis.__exports = { syncFormFromProject, readFormIntoProject, bindEvents, updateGridResIndicator };",
  sandbox
);

const { syncFormFromProject, readFormIntoProject, bindEvents } = sandbox.__exports;

(async () => {
  syncFormFromProject({ force: true });
  bindEvents();

  const gridResEl = getOrCreateEl("gridRes");
  const safeZEl = getOrCreateEl("safeZ");
  const warnEl = getOrCreateEl("gridResWarn");
  const badgeEl = getOrCreateEl("gridResBadge");
  const btnOpen = getOrCreateEl("btnOpenSettings");
  const btnDone = getOrCreateEl("btnCloseSettings2");
  const settingsModal = getOrCreateEl("settingsModal");

  await btnOpen.dispatch("click");

  // 1. Mid-typing transient prefixes while `#gridRes` is focused
  gridResEl.focus();
  const midTypingSnapshots = [];
  for (const prefix of ["0", "0.", "0.000", "0.0000"]) {
    gridResEl.value = prefix;
    await gridResEl.dispatch("input");
    readFormIntoProject();
    syncFormFromProject(); // Must NOT clobber focused #gridRes!
    midTypingSnapshots.push({
      prefix,
      domValue: gridResEl.value,
      stillFocused: sandbox.document.activeElement === gridResEl,
      projectVal: sandbox.state.project.blank.grid_resolution,
    });
  }

  // 2a. Commit 0.00005 via `change` with NO mesh loaded
  postedProjects.length = 0;
  gridResEl.value = "0.00005";
  await gridResEl.dispatch("input");
  gridResEl.blur();
  await gridResEl.dispatch("change");
  const after50nm = {
    domValue: gridResEl.value,
    projectVal: sandbox.state.project.blank.grid_resolution,
    postCount: postedProjects.length,
    postedVal: postedProjects.length ? postedProjects[postedProjects.length - 1].blank.grid_resolution : null,
    badge: badgeEl.textContent,
    warnDisplay: warnEl.style.display,
    warnHtml: warnEl.innerHTML,
  };

  // 2b. Commit 0.001 via `change` with NO mesh loaded
  postedProjects.length = 0;
  gridResEl.focus();
  gridResEl.value = "0.001";
  await gridResEl.dispatch("input");
  gridResEl.blur();
  await gridResEl.dispatch("change");
  const after1um = {
    domValue: gridResEl.value,
    projectVal: sandbox.state.project.blank.grid_resolution,
    postCount: postedProjects.length,
    postedVal: postedProjects.length ? postedProjects[postedProjects.length - 1].blank.grid_resolution : null,
    badge: badgeEl.textContent,
    warnDisplay: warnEl.style.display,
    warnHtml: warnEl.innerHTML,
  };

  // 3. Edit `#gridRes` ("0.0005") and `#safeZ` ("8.5") and click `Done` (`closeSettingsModal`) WITHOUT firing `change`
  postedProjects.length = 0;
  await btnOpen.dispatch("click");
  safeZEl.focus();
  safeZEl.value = "8.5";
  await safeZEl.dispatch("input");
  gridResEl.focus();
  gridResEl.value = "0.0005";
  await gridResEl.dispatch("input");
  await btnDone.dispatch("click");
  const afterModalClose = {
    modalDisplay: settingsModal.style.display,
    domGridRes: gridResEl.value,
    domSafeZ: safeZEl.value,
    projectGridRes: sandbox.state.project.blank.grid_resolution,
    projectSafeZ: sandbox.state.project.blank.safe_z,
    postCount: postedProjects.length,
    postedGridRes: postedProjects.length ? postedProjects[postedProjects.length - 1].blank.grid_resolution : null,
    postedSafeZ: postedProjects.length ? postedProjects[postedProjects.length - 1].blank.safe_z : null,
  };

  process.stdout.write(JSON.stringify({ midTypingSnapshots, after50nm, after1um, afterModalClose }));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    vm_script_path = tmp_path / "gridres_vm_harness.cjs"
    proj_json_path = tmp_path / "default_proj.json"
    vm_script_path.write_text(vm_script, encoding="utf-8")
    proj_json_path.write_text(default_proj_json, encoding="utf-8")

    vm_proc = subprocess.run(
        [node_bin, str(vm_script_path), str(app_js_path), str(proj_json_path)],
        capture_output=True,
        text=True,
    )
    assert vm_proc.returncode == 0, f"gridRes VM test failed:\n{vm_proc.stderr}"
    out = json.loads(vm_proc.stdout)

    # 1. Intermediate typing prefixes never snapped or lost focus
    for snap in out["midTypingSnapshots"]:
        assert snap["domValue"] == snap["prefix"], f"Mid-typing prefix snapped: {snap}"
        assert snap["stillFocused"] is True
        assert snap["projectVal"] == pytest.approx(0.01)

    # 2a. 0.00005 committed cleanly, posted /api/project without mesh, and showed RAM cap warning
    assert out["after50nm"]["domValue"] == "0.00005"
    assert out["after50nm"]["projectVal"] == pytest.approx(0.00005)
    assert out["after50nm"]["postCount"] >= 1
    assert out["after50nm"]["postedVal"] == pytest.approx(0.00005)
    assert "Grid Cap" in out["after50nm"]["badge"]
    assert out["after50nm"]["warnDisplay"] == "block"
    assert "0.00005 mm" in out["after50nm"]["warnHtml"]
    assert "16,001×16,001" in out["after50nm"]["warnHtml"]
    assert "0.0026 mm" in out["after50nm"]["warnHtml"]

    # 2b. 0.001 committed cleanly, posted /api/project without mesh, and showed RAM cap warning
    assert out["after1um"]["domValue"] == "0.001"
    assert out["after1um"]["projectVal"] == pytest.approx(0.001)
    assert out["after1um"]["postCount"] >= 1
    assert out["after1um"]["postedVal"] == pytest.approx(0.001)
    assert "Grid Cap" in out["after1um"]["badge"]
    assert out["after1um"]["warnDisplay"] == "block"
    assert "0.001 mm" in out["after1um"]["warnHtml"]
    assert "0.0026 mm" in out["after1um"]["warnHtml"]

    # 3. `closeSettingsModal()` flushed uncommitted edits immediately via POST /api/project
    assert out["afterModalClose"]["modalDisplay"] == "none"
    assert out["afterModalClose"]["domGridRes"] == "0.0005"
    assert out["afterModalClose"]["domSafeZ"] == "8.5"
    assert out["afterModalClose"]["projectGridRes"] == pytest.approx(0.0005)
    assert out["afterModalClose"]["projectSafeZ"] == pytest.approx(8.5)
    assert out["afterModalClose"]["postCount"] >= 1
    assert out["afterModalClose"]["postedGridRes"] == pytest.approx(0.0005)
    assert out["afterModalClose"]["postedSafeZ"] == pytest.approx(8.5)


def test_rim_edge_toolpath_no_cartesian_gouge_sawtooth_or_prerelief_pokes():
    """
    Regression test for rim-edge CAM toolpath artifacts (`add_coin_rim=True`):
      1. Runs roughing (`WATERLINE_ROUGH` 1/8" Flat) -> semi-finish (`SPIRAL_FINISH` 2.0mm Ball)
         -> `REST_DETAIL` (`1/32"` Flat, `smart_multi_depth=True`) -> `SPIRAL_FINISH` (`0.1mm 15°` V-bit)
         on a coin with a central medallion boss and a flat outer coin field up to `r_inner`.
      2. Asserts `REST_DETAIL` `pre_relief` passes around the ball-endmill rim fillet emit smooth
         concentric full-circle collar rings without jagged `Z` jumps (`max_adj_dz < 0.002 mm`,
         `z_ptp < 0.03 mm`, zero octagonal pixel-kernel spikes) and `0` stray `wall_pre` / scanline
         pokes into the cleared circular rim fillet.
      3. Asserts `SPIRAL_FINISH` (`0.1mm 15°` V-bit) outer spiral and collar turns near `r_inner`
         maintain uniform floor `Z` (`std < 1e-4`, max Z spike `< 0.001 mm`, zero Cartesian
         `z_cl_rim_grid` beat deflections) and zero analytical or simulated rim/relief gouges.
    """
    from coincam.server import _encode_grid_f32
    from coincam.toolpath import AnalyticalRimSpec, evaluate_analytical_rim_cl

    blank = BlankSetup(
        diameter=40.0,
        thickness=3.0,
        rim_margin=0.0,
        grid_resolution=0.015,
    )
    setup = SideReliefSetup(
        face_depth=0.25,
        top_offset=0.10,
        relief_depth=0.90,
        add_coin_rim=True,
        rim_width=1.30,
        rim_height_ratio=1.0,
    )
    grid = create_coin_grid(blank)
    r_inner = grid.cut_radius - setup.rim_width  # 20.0 - 1.3 = 18.70 mm

    # Central medallion boss inside r <= 6.0 mm; completely flat coin field across r in [7.0, 18.70)
    norm_relief = np.clip(1.0 - (grid.radius_map / 5.8) ** 2, 0.0, 1.0).astype(np.float32)
    target_z = build_target_surface_z(norm_relief, grid, setup)

    # Verify `_encode_grid_f32` default `max_dim = 385`
    _, enc_w, enc_h = _encode_grid_f32(target_z, src_grid=grid, bounds_grid=grid)
    assert (enc_w, enc_h) == (385, 385)

    tool_flat_rough = ToolDefinition(
        id="t_rough_3175",
        name='1/8" Flat Endmill',
        tool_type=ToolType.FLAT,
        diameter=3.175,
        flute_length=12.0,
    )
    tool_ball_200 = ToolDefinition(
        id="t_ball_200",
        name="2.0mm Ball Endmill",
        tool_type=ToolType.BALL,
        diameter=2.0,
        flute_length=8.0,
    )
    tool_flat_080 = ToolDefinition(
        id="t_flat_0794",
        name='1/32" Flat Endmill',
        tool_type=ToolType.FLAT,
        diameter=0.794,
        flute_length=4.0,
    )
    tool_vbit_15 = ToolDefinition(
        id="t_vbit_010_15",
        name="0.1mm 15deg V-Bit",
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=15.0,
        flute_length=10.0,
    )

    ops_and_tools = [
        (
            OperationParams(
                id="op_face",
                name="0. Face Top",
                strategy=StrategyType.FACE_TOP,
                tool_id=tool_flat_rough.id,
                stepover=1.5,
                max_stepdown=0.25,
                stock_to_leave_z=0.0,
                stock_to_leave_xy=0.0,
                rest_machining=True,
            ),
            tool_flat_rough,
        ),
        (
            OperationParams(
                id="op_rough",
                name="1. Waterline Rough",
                strategy=StrategyType.WATERLINE_ROUGH,
                tool_id=tool_flat_rough.id,
                stepover=1.2,
                max_stepdown=0.45,
                stock_to_leave_z=0.08,
                stock_to_leave_xy=0.10,
                rest_machining=True,
            ),
            tool_flat_rough,
        ),
        (
            OperationParams(
                id="op_ball",
                name="2. Ball Semi-Finish",
                strategy=StrategyType.SPIRAL_FINISH,
                tool_id=tool_ball_200.id,
                stepover=0.15,
                max_stepdown=0.40,
                stock_to_leave_z=0.05,
                stock_to_leave_xy=0.05,
                rest_machining=True,
                smart_multi_depth=False,
            ),
            tool_ball_200,
        ),
        (
            OperationParams(
                id="op_rest_flat",
                name='3. Rest Detail (1/32" Flat)',
                strategy=StrategyType.REST_DETAIL,
                tool_id=tool_flat_080.id,
                stepover=0.28,
                max_stepdown=0.08,
                stock_to_leave_z=0.05,
                stock_to_leave_xy=0.05,
                rest_machining=True,
                smart_multi_depth=True,
                skip_finished_areas=True,
                rest_threshold=0.02,
            ),
            tool_flat_080,
        ),
        (
            OperationParams(
                id="op_vbit_spiral",
                name="4. Spiral Finish (0.1mm 15deg V-bit)",
                strategy=StrategyType.SPIRAL_FINISH,
                tool_id=tool_vbit_15.id,
                stepover=0.06,
                max_stepdown=0.15,
                stock_to_leave_z=0.0,
                stock_to_leave_xy=0.0,
                rest_machining=True,
                smart_multi_depth=False,
                skip_finished_areas=False,
            ),
            tool_vbit_15,
        ),
    ]

    stock = np.zeros(grid.shape, dtype=np.float32)
    results: dict[str, object] = {}

    for op, tool in ops_and_tools:
        res = plan_operation(
            op=op,
            tool=tool,
            target_z=target_z,
            current_stock_z=stock,
            grid=grid,
            blank=blank,
            face_depth=setup.face_depth,
            side_setup=setup,
        )
        stock = res.stock_after
        results[op.id] = res

        # Zero simulated stock gouges across entire machinable area on every operation
        max_gouge = float(np.maximum(0.0, target_z[grid.cut_mask] - stock[grid.cut_mask]).max())
        assert max_gouge < 1.5e-3, f"Gouge {max_gouge:.5f} mm detected in {op.name}"

    # 1. Inspect Op 3 (`1/32"` Flat `REST_DETAIL`, `smart_multi_depth=True`) pre-relief passes near rim fillet
    res_rest = results["op_rest_flat"]
    pre_chains = [c for c in res_rest.chains if c.role == "pre_relief"]
    rim_pre_rings = [
        c
        for c in pre_chains
        if c.priority == 2
        and not c.reversible
        and float(np.hypot(c.points[:, 0], c.points[:, 1]).mean()) > (r_inner - 1.50)
    ]
    assert len(rim_pre_rings) >= 6, f"Expected adaptive multi-depth pre-relief collar rings, got {len(rim_pre_rings)}"

    for idx_r, ring_ch in enumerate(rim_pre_rings):
        pts = ring_ch.points
        rr = np.hypot(pts[:, 0], pts[:, 1])
        zs = pts[:, 2]
        assert pts.shape[0] >= 360, f"Pre-relief collar ring {idx_r} fragmented ({pts.shape[0]} pts)"
        assert float(rr.std()) < 1e-3, f"Collar ring {idx_r} non-circular: r_std={float(rr.std()):.6f}"
        max_adj_dz = float(np.abs(np.diff(zs)).max())
        z_ptp = float(zs.max() - zs.min())
        assert max_adj_dz < 0.002 and z_ptp < 0.03, (
            f"Jagged Z jump / octagonal pixel ripple on pre-relief ring {idx_r} (r={float(rr.mean()):.3f}): "
            f"max_adj_dz={max_adj_dz:.6f}, z_ptp={z_ptp:.6f}"
        )

    # Zero non-collar `wall_pre` or short scanline `pre_relief` pokes into the rim fillet zone (`r > r_inner - 1.35`)
    rim_ring_ids = {id(c) for c in rim_pre_rings}
    rim_fillet_pokes = []
    for c in pre_chains:
        if id(c) in rim_ring_ids:
            continue
        max_r_c = float(np.hypot(c.points[:, 0], c.points[:, 1]).max())
        if max_r_c > (r_inner - 1.35):
            rim_fillet_pokes.append((c.priority, c.points.shape[0], max_r_c))
    assert rim_fillet_pokes == [], (
        f"Expected 0 non-collar pre-relief pokes into rim fillet, found {len(rim_fillet_pokes)}: {rim_fillet_pokes[:5]}"
    )

    # 2. Inspect Op 4 (`0.1mm 15°` V-bit `SPIRAL_FINISH`) outer turns near `r_inner`
    res_vbit = results["op_vbit_spiral"]
    rim_spec_vbit = AnalyticalRimSpec(
        r_inner=r_inner,
        z_rim_cl=-setup.face_depth,
        r_cut=grid.cut_radius,
        has_outer_clamp=False,
        z_clamp_cl=0.0,
        tool=tool_vbit_15,
        radial_allowance=0.0,
    )

    outer_cut_zs: list[float] = []
    max_rim_gouge = 0.0
    for mv in res_vbit.moves:
        if mv.kind in ("cut", "plunge"):
            r_mv = math.hypot(mv.x, mv.y)
            z_req = float(evaluate_analytical_rim_cl(np.array([r_mv], dtype=np.float32), rim_spec_vbit)[0])
            if mv.z < z_req - 1e-4:
                max_rim_gouge = max(max_rim_gouge, z_req - mv.z)
            if mv.kind == "cut" and (r_inner - 1.20) <= r_mv <= (r_inner - 0.15):
                outer_cut_zs.append(mv.z)

    assert max_rim_gouge == 0.0, f"Analytical rim gouge {max_rim_gouge:.6f} mm in V-bit spiral finish"
    assert len(outer_cut_zs) >= 500, f"Expected dense outer spiral points near rim, got {len(outer_cut_zs)}"

    outer_z_arr = np.array(outer_cut_zs, dtype=np.float64)
    z_floor_expected = -(setup.face_depth + setup.top_offset + setup.relief_depth)  # -1.25 mm
    outer_z_std = float(outer_z_arr.std())
    max_z_spike = float(np.abs(outer_z_arr - z_floor_expected).max())
    assert outer_z_std < 1e-4, f"Outer V-bit spiral Z std {outer_z_std:.6f} >= 1e-4 mm"
    assert max_z_spike < 1e-3, (
        f"Cartesian gouge-guard Z sawtooth spike {max_z_spike:.6f} mm >= 0.001 mm on outer V-bit spiral"
    )


def test_simulated_stock_polar_rim_wall_eliminates_cartesian_spikes(tmp_path: Path):
    """
    Frontend JS regression test executing real `rebuildCoinMesh` from `static/app.js` in Node VM:
      1. `node --input-type=module --check < static/app.js` exits `0`.
      2. Tests simulated-stock grids (`385×385` and `281×281`) on a `40 mm` coin (`rInner = 18.700 mm`):
         - Sub-cell conical 15° V-bit rim wall (`r in [18.568, 18.700]`, `Z: -1.25 -> -0.25`),
           asserting `0` steep diagonal Cartesian spike triangles inside `topGeom` (`r < rInner`),
           smooth 256-segment polar rim wall mesh, watertight seam without poke-through, and crisp
           flat rim cap normals (`nz == 1.0`).
         - Conical V-bit rim wall + local relief cliff meeting the rim + rest-material heatmap mode.
         - Flat unpocketed `Op 0` Face Top stock (`Z = -0.25` everywhere), asserting polar rim wall
           is NOT emitted (`hasSimPolarRim === false`) and flat disk renders cleanly.
         - `Op 5` chamfered rim (`45°` inner bevel `[18.70, 18.90]` + `45°` outer bevel `[19.80, 20.00]`),
           asserting `0` Cartesian wall spikes and watertight outer cylinder lip alignment (`|cylTopZ - polarOuterZ| < 1e-4`).
         - `Target` and `Blank` stages remain intact.
    """
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    app_js_path = repo_root / "static" / "app.js"
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to verify static/app.js"

    app_js_bytes = app_js_path.read_bytes()
    chk = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_bytes,
        capture_output=True,
    )
    assert chk.returncode == 0, f"static/app.js syntax error:\n{chk.stderr.decode('utf-8', 'replace')}"

    vm_script = r"""
const fs = require("fs");
const vm = require("vm");

const appSrc = fs.readFileSync(process.argv[2], "utf8");
const s0 = appSrc.indexOf("function disposeGroup(");
const e0 = appSrc.indexOf("\nfunction rebuildToolpathLines()");
if (s0 < 0 || e0 < 0) {
  throw new Error(`Slice markers missing in static/app.js: ${s0}, ${e0}`);
}
const meshCode = appSrc.slice(s0, e0);

function decodeFloat32B64(b64) {
  const buf = Buffer.from(b64, "base64");
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}
function encodeFloat32B64(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
}

class Color {
  constructor(r = 1, g = 1, b = 1) {
    if (arguments.length === 1 && typeof r === "number" && r > 1) {
      this.r = ((r >> 16) & 255) / 255;
      this.g = ((r >> 8) & 255) / 255;
      this.b = (r & 255) / 255;
    } else {
      this.r = r; this.g = g; this.b = b;
    }
  }
  clone() { return new Color(this.r, this.g, this.b); }
  multiplyScalar(s) { this.r *= s; this.g *= s; this.b *= s; return this; }
}

class Vector3 {
  constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z; }
}

class BufferAttribute {
  constructor(array, itemSize) {
    this.array = array;
    this.itemSize = itemSize;
    this.count = array.length / itemSize;
  }
}

class BufferGeometry {
  constructor() {
    this.type = "BufferGeometry";
    this.attributes = {};
    this.index = null;
  }
  setAttribute(name, attr) { this.attributes[name] = attr; return this; }
  getAttribute(name) { return this.attributes[name]; }
  setIndex(idx) {
    this.index = idx instanceof BufferAttribute ? idx : new BufferAttribute(Uint32Array.from(idx), 1);
    return this;
  }
  setFromPoints(pts) {
    const arr = new Float32Array(pts.length * 3);
    for (let i = 0; i < pts.length; i++) {
      arr[i * 3] = pts[i].x; arr[i * 3 + 1] = pts[i].y; arr[i * 3 + 2] = pts[i].z;
    }
    this.setAttribute("position", new BufferAttribute(arr, 3));
    return this;
  }
  computeVertexNormals() {
    const posAttr = this.attributes.position;
    if (!posAttr) return;
    const pos = posAttr.array;
    const norm = new Float32Array(pos.length);
    const idx = this.index ? this.index.array : null;
    const triCount = idx ? idx.length / 3 : posAttr.count / 3;
    for (let t = 0; t < triCount; t++) {
      const i0 = idx ? idx[t * 3] : t * 3;
      const i1 = idx ? idx[t * 3 + 1] : t * 3 + 1;
      const i2 = idx ? idx[t * 3 + 2] : t * 3 + 2;
      const ax = pos[i0 * 3], ay = pos[i0 * 3 + 1], az = pos[i0 * 3 + 2];
      const bx = pos[i1 * 3] - ax, by = pos[i1 * 3 + 1] - ay, bz = pos[i1 * 3 + 2] - az;
      const cx = pos[i2 * 3] - ax, cy = pos[i2 * 3 + 1] - ay, cz = pos[i2 * 3 + 2] - az;
      const nx = by * cz - bz * cy;
      const ny = bz * cx - bx * cz;
      const nz = bx * cy - by * cx;
      norm[i0 * 3] += nx; norm[i0 * 3 + 1] += ny; norm[i0 * 3 + 2] += nz;
      norm[i1 * 3] += nx; norm[i1 * 3 + 1] += ny; norm[i1 * 3 + 2] += nz;
      norm[i2 * 3] += nx; norm[i2 * 3 + 1] += ny; norm[i2 * 3 + 2] += nz;
    }
    for (let v = 0; v < posAttr.count; v++) {
      const x = norm[v * 3], y = norm[v * 3 + 1], z = norm[v * 3 + 2];
      const l = Math.hypot(x, y, z) || 1.0;
      norm[v * 3] = x / l; norm[v * 3 + 1] = y / l; norm[v * 3 + 2] = z / l;
    }
    this.setAttribute("normal", new BufferAttribute(norm, 3));
  }
  rotateX(angle) {
    const pos = this.attributes.position?.array;
    if (!pos) return this;
    const c = Math.cos(angle), s = Math.sin(angle);
    for (let i = 0; i < pos.length; i += 3) {
      const y = pos[i + 1], z = pos[i + 2];
      pos[i + 1] = y * c - z * s;
      pos[i + 2] = y * s + z * c;
    }
    return this;
  }
  translate(dx, dy, dz) {
    const pos = this.attributes.position?.array;
    if (!pos) return this;
    for (let i = 0; i < pos.length; i += 3) {
      pos[i] += dx; pos[i + 1] += dy; pos[i + 2] += dz;
    }
    return this;
  }
  dispose() {}
}

class CylinderGeometry extends BufferGeometry {
  constructor(rTop, rBot, height, radialSegments = 64, heightSegments = 1, openEnded = false) {
    super();
    this.type = "CylinderGeometry";
    const verts = [];
    for (let y = 0; y <= heightSegments; y++) {
      const v = y / heightSegments;
      const py = (0.5 - v) * height;
      const r = rTop * (1 - v) + rBot * v;
      for (let x = 0; x <= radialSegments; x++) {
        const u = (x / radialSegments) * Math.PI * 2;
        verts.push(-r * Math.sin(u), py, r * Math.cos(u));
      }
    }
    this.setAttribute("position", new BufferAttribute(new Float32Array(verts), 3));
  }
}

class CircleGeometry extends BufferGeometry {
  constructor(radius, segments = 64) {
    super();
    this.type = "CircleGeometry";
    const verts = [0, 0, 0];
    for (let s = 0; s <= segments; s++) {
      const u = (s / segments) * Math.PI * 2;
      verts.push(radius * Math.cos(u), radius * Math.sin(u), 0);
    }
    this.setAttribute("position", new BufferAttribute(new Float32Array(verts), 3));
  }
}

class RingGeometry extends BufferGeometry {
  constructor(rIn, rOut, thetaSegments = 64) {
    super();
    this.type = "RingGeometry";
    const verts = [];
    for (let s = 0; s <= thetaSegments; s++) {
      const u = (s / thetaSegments) * Math.PI * 2;
      verts.push(rIn * Math.cos(u), rIn * Math.sin(u), 0, rOut * Math.cos(u), rOut * Math.sin(u), 0);
    }
    this.setAttribute("position", new BufferAttribute(new Float32Array(verts), 3));
  }
}

class MeshStandardMaterial { constructor(opts) { Object.assign(this, opts); } dispose() {} }
class LineBasicMaterial { constructor(opts) { Object.assign(this, opts); } dispose() {} }
class Mesh { constructor(geometry, material) { this.isMesh = true; this.geometry = geometry; this.material = material; } }
class Line { constructor(geometry, material) { this.isLine = true; this.geometry = geometry; this.material = material; } }

const coinGroup = { children: [], add(o) { this.children.push(o); } };
let heatmapChecked = false;

const sandbox = {
  decodeFloat32B64,
  THREE: {
    Color, Vector3, BufferAttribute, BufferGeometry,
    CylinderGeometry, CircleGeometry, RingGeometry,
    MeshStandardMaterial, LineBasicMaterial, Mesh, Line, DoubleSide: 2,
  },
  MATERIAL_COLORS: {
    brass: { base: new Color(0xd4af37), metalness: 0.55, roughness: 0.34 },
  },
  coinGroup,
  refGrid: { position: { z: 0 } },
  state: {
    project: {
      blank: { diameter: 40.0, thickness: 3.0, rim_margin: 0.0, material_preset: "brass" },
      obverse: {
        add_coin_rim: true,
        rim_width: 1.30,
        face_depth: 0.25,
        top_offset: 0.10,
        relief_depth: 0.90,
        rim_height_ratio: 1.0,
      },
    },
    activeSide: "obverse",
    activeStage: "target",
    camData: { obverse: null },
    reliefPreview: null,
  },
  getSideSetup: () => sandbox.state.project.obverse,
  getSideOps: () => [],
  document: {
    getElementById(id) {
      if (id === "visualZExag") return { value: "1" };
      if (id === "chkRestHeatmap") return { checked: heatmapChecked };
      return { value: "", checked: false };
    },
  },
};

vm.runInNewContext(
  meshCode + "\nglobalThis.__exports = { rebuildCoinMesh, analyzeSimulatedPolarRimProfile };",
  sandbox
);
const { rebuildCoinMesh } = sandbox.__exports;

function inspectCurrentScene(radius, rInner) {
  const meshes = coinGroup.children.filter((c) => c.isMesh);
  const topMesh = meshes[0];
  const topPos = topMesh.geometry.attributes.position.array;
  const topIdx = topMesh.geometry.index.array;

  let cartesianSpikeTris = 0;
  let maxTopZNearRim = -1e9;
  let maxTopR = 0.0;
  for (let t = 0; t < topIdx.length; t += 3) {
    const i0 = topIdx[t], i1 = topIdx[t + 1], i2 = topIdx[t + 2];
    const r0 = Math.hypot(topPos[i0 * 3], topPos[i0 * 3 + 1]);
    const r1 = Math.hypot(topPos[i1 * 3], topPos[i1 * 3 + 1]);
    const r2 = Math.hypot(topPos[i2 * 3], topPos[i2 * 3 + 1]);
    const z0 = topPos[i0 * 3 + 2], z1 = topPos[i1 * 3 + 2], z2 = topPos[i2 * 3 + 2];
    const rMax = Math.max(r0, r1, r2);
    if (rMax > maxTopR) maxTopR = rMax;
    if (rMax >= rInner - 0.35) {
      const dz = Math.max(z0, z1, z2) - Math.min(z0, z1, z2);
      if (dz > 0.15) cartesianSpikeTris += 1;
      maxTopZNearRim = Math.max(maxTopZNearRim, z0, z1, z2);
    }
  }

  const cylIdx = meshes.findIndex((m) => m.geometry.type === "CylinderGeometry");
  const cylPos = meshes[cylIdx].geometry.attributes.position.array;
  let cylTopZ = -1e9;
  let cylEdgeRadiusErr = 0.0;
  for (let i = 0; i < cylPos.length; i += 3) {
    if (cylPos[i + 2] > cylTopZ) cylTopZ = cylPos[i + 2];
    const rC = Math.hypot(cylPos[i], cylPos[i + 1]);
    cylEdgeRadiusErr = Math.max(cylEdgeRadiusErr, Math.abs(rC - radius));
  }

  let hasPolarSimMesh = false;
  let polarOuterZMin = null;
  let polarOuterZMax = null;
  let minCapNz = null;
  let maxSeamPokeThrough = -1e9;

  if (cylIdx === 2) {
    hasPolarSimMesh = true;
    const pGeom = meshes[1].geometry;
    const pPos = pGeom.attributes.position.array;
    const pNrm = pGeom.attributes.normal.array;
    polarOuterZMin = 1e9;
    polarOuterZMax = -1e9;
    minCapNz = 1e9;

    // Build angular toe Z lookup from polar mesh's first profile ring (row index 2, segs = 256)
    const segs = 256;
    const rRimToe = Math.hypot(pPos[segs * 3], pPos[segs * 3 + 1]);
    for (let i = 0; i < pPos.length; i += 3) {
      const rP = Math.hypot(pPos[i], pPos[i + 1]);
      const zP = pPos[i + 2];
      if (Math.abs(rP - radius) < 1e-3) {
        if (zP < polarOuterZMin) polarOuterZMin = zP;
        if (zP > polarOuterZMax) polarOuterZMax = zP;
      }
      if (rP >= rInner + 0.25 && rP <= radius - 0.25 && Math.abs(zP - (-0.25)) < 1e-3) {
        const nz = Math.abs(pNrm[i + 2]);
        if (nz < minCapNz) minCapNz = nz;
      }
    }

    // Verify tucked Cartesian vertices outside rRimToe never poke above polar toe height
    for (let v = 0; v < topPos.length; v += 3) {
      const rV = Math.hypot(topPos[v], topPos[v + 1]);
      if (rV >= rRimToe - 1e-4) {
        let th = Math.atan2(topPos[v + 1], topPos[v]);
        if (th < 0) th += Math.PI * 2;
        const sIdx = Math.round((th / (Math.PI * 2)) * segs) % segs;
        const zPolarToe = pPos[(segs + sIdx) * 3 + 2];
        const diff = topPos[v + 2] - zPolarToe;
        if (diff > maxSeamPokeThrough) maxSeamPokeThrough = diff;
      }
    }
  }

  return {
    meshCount: meshes.length,
    hasPolarSimMesh,
    cartesianSpikeTris,
    maxTopR,
    maxTopZNearRim,
    cylTopZ,
    cylEdgeRadiusErr,
    polarOuterZMin,
    polarOuterZMax,
    minCapNz,
    maxSeamPokeThrough,
  };
}

const out = {};
const radius = 20.0;
const rInner = 18.70;
const xMin = -21.02, xMax = 21.02;

for (const dim of [281, 385]) {
  const gw = dim, gh = dim;
  const targetArr = new Float32Array(gw * gh);
  const op0FlatArr = new Float32Array(gw * gh);
  const op4ConicalArr = new Float32Array(gw * gh);
  const op4ReliefArr = new Float32Array(gw * gh);
  const op4RestArr = new Float32Array(gw * gh);
  const op5ChamferArr = new Float32Array(gw * gh);

  const rConeToe = 18.568;
  const coneSlope = (-0.25 - (-1.25)) / (rInner - rConeToe);

  for (let i = 0; i < gh; i++) {
    const y = xMin + (i / (gh - 1)) * (xMax - xMin);
    for (let j = 0; j < gw; j++) {
      const x = xMin + (j / (gw - 1)) * (xMax - xMin);
      const r = Math.hypot(x, y);
      const th = Math.atan2(y, x);
      const idx = i * gw + j;

      targetArr[idx] = r > radius ? 0.0 : r >= rInner ? -0.25 : -1.25;
      op0FlatArr[idx] = r > radius + 0.55 ? 0.0 : -0.25;

      // Steep sub-cell 15deg V-bit conical rim wall r in [18.568, 18.700], Z: -1.25 -> -0.25
      let zCone = -1.25;
      if (r > radius + 0.55) zCone = 0.0;
      else if (r >= rInner) zCone = -0.25;
      else if (r > rConeToe) zCone = -1.25 + (r - rConeToe) * coneSlope;
      op4ConicalArr[idx] = zCone;

      // Relief touching the rim across a 40deg wedge near +Y, plus rest-stock on inner wall
      let zRel = zCone;
      if (r <= rInner && Math.abs(th - Math.PI * 0.5) < 0.35 && r >= 16.5) {
        zRel = Math.max(zRel, -0.55);
      }
      op4ReliefArr[idx] = zRel;
      op4RestArr[idx] = (r >= rConeToe && r < rInner) ? 0.35 : 0.0;

      // Op 5: 45deg inner bevel [18.70, 18.90] and 45deg outer bevel [19.80, 20.00]
      let zChamf = zCone;
      if (r >= rInner && r <= radius) {
        if (r < rInner + 0.20) {
          zChamf = -0.45 + (r - rInner);
        } else if (r > radius - 0.20) {
          zChamf = -0.25 - (r - (radius - 0.20));
        } else {
          zChamf = -0.25;
        }
      } else if (r > radius) {
        zChamf = r <= radius + 0.55 ? -0.25 : 0.0;
      }
      op5ChamferArr[idx] = zChamf;
    }
  }

  sandbox.state.camData.obverse = {
    grid_width: gw,
    grid_height: gh,
    x_min: xMin,
    x_max: xMax,
    y_min: xMin,
    y_max: xMax,
    cut_radius: radius,
    target_z_b64: encodeFloat32B64(targetArr),
    operations: [
      {
        op_id: "op0_face",
        grid_width: gw,
        grid_height: gh,
        stock_after_b64: encodeFloat32B64(op0FlatArr),
        rest_thickness_b64: encodeFloat32B64(new Float32Array(gw * gh)),
      },
      {
        op_id: "op4_vbit",
        grid_width: gw,
        grid_height: gh,
        stock_after_b64: encodeFloat32B64(op4ConicalArr),
        rest_thickness_b64: encodeFloat32B64(op4RestArr),
      },
      {
        op_id: "op4_relief_rim",
        grid_width: gw,
        grid_height: gh,
        stock_after_b64: encodeFloat32B64(op4ReliefArr),
        rest_thickness_b64: encodeFloat32B64(op4RestArr),
      },
      {
        op_id: "op5_chamfer",
        grid_width: gw,
        grid_height: gh,
        stock_after_b64: encodeFloat32B64(op5ChamferArr),
        rest_thickness_b64: encodeFloat32B64(new Float32Array(gw * gh)),
      },
    ],
  };

  const dimRes = {};
  for (const [key, stage, hm] of [
    ["blank", "blank", false],
    ["target", "target", false],
    ["op0_face", "op0_face", false],
    ["op4_vbit", "op4_vbit", false],
    ["op4_vbit_heatmap", "op4_vbit", true],
    ["op4_relief_rim_heatmap", "op4_relief_rim", true],
    ["op5_chamfer", "op5_chamfer", false],
  ]) {
    heatmapChecked = hm;
    sandbox.state.activeStage = stage;
    rebuildCoinMesh();
    dimRes[key] = inspectCurrentScene(radius, rInner);
  }
  out[String(dim)] = dimRes;
}

process.stdout.write(JSON.stringify(out));
"""
    harness_path = tmp_path / "polar_rim_vm_test.cjs"
    harness_path.write_text(vm_script, encoding="utf-8")

    proc = subprocess.run(
        [node_bin, str(harness_path), str(app_js_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Polar rim VM test failed:\n{proc.stderr}"
    res = json.loads(proc.stdout)

    for dim_key in ("281", "385"):
        d = res[dim_key]

        # Blank & Target preserved
        assert d["blank"]["meshCount"] == 3
        assert d["blank"]["hasPolarSimMesh"] is False
        assert d["target"]["meshCount"] == 5
        assert d["target"]["hasPolarSimMesh"] is False

        # Flat Op 0 Face Top: no pocket -> simple flat disk, no polar wall mesh
        assert d["op0_face"]["hasPolarSimMesh"] is False
        assert d["op0_face"]["meshCount"] == 3
        assert d["op0_face"]["cartesianSpikeTris"] == 0
        assert d["op0_face"]["cylTopZ"] == pytest.approx(-0.25, abs=1e-4)

        # Op 4 Conical V-bit rim wall (r in [18.568, 18.700], Z: -1.25 -> -0.25): 0 Cartesian spikes!
        for k_vbit in ("op4_vbit", "op4_vbit_heatmap"):
            v = d[k_vbit]
            assert v["hasPolarSimMesh"] is True
            assert v["meshCount"] == 4
            assert v["cartesianSpikeTris"] == 0, f"Cartesian wall spikes on {dim_key} {k_vbit}: {v}"
            assert v["maxTopR"] < r_inner_expected(18.568)
            assert v["maxTopZNearRim"] == pytest.approx(-1.25, abs=2e-3)
            assert v["maxSeamPokeThrough"] <= 0.0, f"Cartesian seam poke-through on {dim_key}: {v}"
            assert v["minCapNz"] == pytest.approx(1.0, abs=1e-4)
            assert v["cylEdgeRadiusErr"] < 1e-4
            assert v["polarOuterZMin"] == pytest.approx(-0.25, abs=2e-3)
            assert v["polarOuterZMax"] == pytest.approx(-0.25, abs=2e-3)
            assert abs(v["cylTopZ"] - v["polarOuterZMax"]) < 1e-4

        # Op 4 with local relief cliff touching the rim + heatmap: zero seam poke-through
        vr = d["op4_relief_rim_heatmap"]
        assert vr["hasPolarSimMesh"] is True
        assert vr["maxSeamPokeThrough"] <= 0.0
        assert abs(vr["cylTopZ"] - vr["polarOuterZMax"]) < 1e-4

        # Op 5 Chamfered Rim (inner + outer 45deg bevels): 0 spikes & watertight outer cylinder lip
        vc = d["op5_chamfer"]
        assert vc["hasPolarSimMesh"] is True
        assert vc["cartesianSpikeTris"] == 0
        assert vc["maxSeamPokeThrough"] <= 0.0
        assert vc["polarOuterZMax"] == pytest.approx(-0.45, abs=0.025)
        assert abs(vc["polarOuterZMax"] - vc["polarOuterZMin"]) < 1e-5
        assert abs(vc["cylTopZ"] - vc["polarOuterZMax"]) < 1e-4


def r_inner_expected(r_cone_toe: float) -> float:
    return r_cone_toe + 0.01


def test_export_gcode_zero_at_post_facing_rim_shifts_z_and_defaults_off(isolated_workspace_cache):
    """
    Verify `zero_at_post_facing_rim` defaults to False everywhere, and when enabled:
    - shifts all G-code toolpath Z moves (cut, plunge, skim, retract) by +face_depth
    - raises safe retract Z to blank.safe_z + face_depth
    - does NOT mutate cached OperationResult moves
    - documents the shift in auto_level_summary and G-code header comments
    - is honored by both /api/export-gcode and /api/download-gcode.
    """
    import inspect
    from coincam.server import ExportGcodeRequest
    from coincam.toolpath import OperationResult, OperationStats

    proj = build_default_project()
    proj.obverse.face_depth = 0.25
    proj.obverse.top_offset = 0.10
    proj.obverse.relief_depth = 0.90
    proj.blank.safe_z = 5.0
    proj.post.include_thumbnail = False
    proj.autolevel.mode = AutoLevelMode.NONE
    proj.autolevel.z_probe_enabled = False

    # Default parameter & request model checks
    sig = inspect.signature(export_side_gcode)
    assert sig.parameters["zero_at_post_facing_rim"].default is False
    default_req = ExportGcodeRequest(project=proj)
    assert default_req.zero_at_post_facing_rim is False

    op = proj.operations_obverse[0]
    op.enabled = True
    for other in proj.operations_obverse[1:]:
        other.enabled = False

    raw_moves = [
        ToolpathMove(x=0.0, y=0.0, z=5.0, kind="rapid"),
        ToolpathMove(x=1.0, y=0.0, z=-0.25, kind="plunge"),
        ToolpathMove(x=2.0, y=0.0, z=-0.25, kind="cut"),
        ToolpathMove(x=2.0, y=0.0, z=1.0, kind="skim"),
        ToolpathMove(x=3.0, y=0.0, z=1.0, kind="rapid"),
        ToolpathMove(x=3.0, y=0.0, z=-1.25, kind="plunge"),
        ToolpathMove(x=4.0, y=0.0, z=-1.25, kind="cut"),
        ToolpathMove(x=4.0, y=0.0, z=5.0, kind="rapid"),
    ]
    expected_orig_zs = [mv.z for mv in raw_moves]

    dummy_grid = np.zeros((4, 4), dtype=np.float32)
    op_res = OperationResult(
        op_id=op.id,
        moves=raw_moves,
        chains=[],
        stats=OperationStats(
            operation_id=op.id,
            operation_name=op.name,
            tool_name="Test Tool",
            strategy=op.strategy.value,
            cut_distance_mm=10.0,
            rapid_distance_mm=5.0,
            plunge_distance_mm=2.0,
            estimated_time_sec=12.0,
            pre_relief_passes=0,
            pre_relief_cut_mm=0.0,
            main_cut_mm=10.0,
            air_cut_saved_pct=0.0,
            volume_removed_mm3=1.0,
            remaining_uncut_area_pct=0.0,
        ),
        stock_after=dummy_grid,
        rest_thickness=dummy_grid,
    )
    server_mod.SESSION.cached_results["obverse"] = [op_res]

    # 1. Direct export_side_gcode default (False) vs True
    files_default = export_side_gcode(proj, "obverse", [op_res])
    files_false = export_side_gcode(proj, "obverse", [op_res], zero_at_post_facing_rim=False)
    assert len(files_default) == 1
    assert files_default[0].content == files_false[0].content
    default_nc = files_default[0].content
    assert "Z-0.2500" in default_nc
    assert "Z-1.2500" in default_nc
    assert "G0 Z5.0000" in default_nc
    assert "Origin=Center Top X0 Y0 Z0" in default_nc
    assert "Z=0 at Post-Facing Rim" not in files_default[0].auto_level_summary

    files_shifted = export_side_gcode(proj, "obverse", [op_res], zero_at_post_facing_rim=True)
    assert len(files_shifted) == 1
    shifted_nc = files_shifted[0].content
    assert "Z0.0000" in shifted_nc
    assert "Z-1.0000" in shifted_nc
    assert "Z1.2500" in shifted_nc
    assert "G0 Z5.2500" in shifted_nc
    assert "Z-0.2500" not in shifted_nc
    assert "Z-1.2500" not in shifted_nc
    assert "Z=0 at Post-Facing Rim (+0.2500mm)" in files_shifted[0].auto_level_summary
    assert "Origin=Post-Facing Rim Top (Z=0 shifted +0.2500mm from un-faced stock top)" in shifted_nc

    # Original cached OperationResult moves must remain completely unmutated
    assert [mv.z for mv in op_res.moves] == pytest.approx(expected_orig_zs)

    # 2. HTTP endpoints /api/export-gcode and /api/download-gcode
    client = TestClient(app)
    proj_dict = proj.model_dump()

    r_def = client.post(
        "/api/export-gcode",
        json={"project": proj_dict, "side": "obverse", "only_cached": True},
    )
    assert r_def.status_code == 200
    j_def = r_def.json()
    assert j_def["zero_at_post_facing_rim"] is False
    assert j_def["z_shift_mm"] == pytest.approx(0.0)
    assert j_def["files"][0]["content"] == default_nc

    r_sh = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": True,
        },
    )
    assert r_sh.status_code == 200
    j_sh = r_sh.json()
    assert j_sh["zero_at_post_facing_rim"] is True
    assert j_sh["z_shift_mm"] == pytest.approx(0.25)
    assert "Z=0 at Post-Facing Rim (+0.2500mm)" in j_sh["auto_level_summary"]
    assert j_sh["files"][0]["content"] == shifted_nc

    r_dl_def = client.post(
        "/api/download-gcode",
        json={"project": proj_dict, "side": "obverse", "only_cached": True},
    )
    assert r_dl_def.status_code == 200
    assert r_dl_def.text == default_nc

    r_dl_sh = client.post(
        "/api/download-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": True,
        },
    )
    assert r_dl_sh.status_code == 200
    assert r_dl_sh.text == shifted_nc

    # Also verify extra export z_offset_mm (e.g. -0.05 mm to shift cuts deeper/down)
    # works both standalone and combined with zero_at_post_facing_rim=True without regenerating paths.
    r_off = client.post(
        "/api/export-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": True,
            "z_offset_mm": -0.05,
        },
    )
    assert r_off.status_code == 200
    j_off = r_off.json()
    assert j_off["zero_at_post_facing_rim"] is True
    assert j_off["z_offset_mm"] == pytest.approx(-0.05)
    assert j_off["z_shift_mm"] == pytest.approx(0.20)
    assert "Export Z Offset (-0.0500mm)" in j_off["auto_level_summary"]
    off_nc = j_off["files"][0]["content"]
    assert "Z-0.0500" in off_nc
    assert "Z1.2000" in off_nc
    assert "Z-1.0500" in off_nc
    assert "Z5.2000" in off_nc

    r_dl_off = client.post(
        "/api/download-gcode",
        json={
            "project": proj_dict,
            "side": "obverse",
            "only_cached": True,
            "zero_at_post_facing_rim": True,
            "z_offset_mm": -0.05,
        },
    )
    assert r_dl_off.status_code == 200
    assert r_dl_off.text == off_nc

    # Still unmutated after HTTP calls
    assert [mv.z for mv in server_mod.SESSION.cached_results["obverse"][0].moves] == pytest.approx(
        expected_orig_zs
    )


def test_export_zero_at_post_facing_rim_ui_controls_and_default_off():
    """Verify UI checkboxes exist, are unchecked by default, and app.js passes syntax + wiring checks."""
    import re
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    html_text = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
    app_js_text = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    for elem_id in ("subsetZeroAtPostFacingRim", "modalZeroAtPostFacingRim"):
        match = re.search(rf'<input\b[^>]*id="{elem_id}"[^>]*>', html_text)
        assert match is not None, f"Missing #{elem_id} checkbox in static/index.html"
        assert "checked" not in match.group(0).lower(), f"#{elem_id} must NOT be checked by default"

    for off_id in ("subsetExportZOffset", "modalExportZOffset"):
        match = re.search(rf'<input\b[^>]*id="{off_id}"[^>]*>', html_text)
        assert match is not None, f"Missing #{off_id} input in static/index.html"
        assert 'value="0"' in match.group(0), f"#{off_id} must default to 0"

    assert "exportZeroAtPostFacingRim: false" in app_js_text
    assert "exportZOffsetMm: 0.0" in app_js_text
    assert len(re.findall(r"zero_at_post_facing_rim\s*:", app_js_text)) >= 2
    assert len(re.findall(r"z_offset_mm\s*:", app_js_text)) >= 2
    assert 'getElementById("modalZeroAtPostFacingRim")' in app_js_text
    assert 'getElementById("subsetZeroAtPostFacingRim")' in app_js_text
    assert 'getElementById("modalExportZOffset")' in app_js_text
    assert 'getElementById("subsetExportZOffset")' in app_js_text
    assert "state.exportZeroAtPostFacingRim = false" in app_js_text
    assert "state.exportZOffsetMm = 0.0" in app_js_text

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_text,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"



def test_later_vbit_lookahead_overrides_leave_and_tightens_stepover_in_unreachable_rim():
    """
    Verify Feature 1 (later-op unreachable-region lookahead):
    1/32" Flat (stock_to_leave_xy/z=0.05, stepover=0.25) followed by 0.1mm 60 deg V-bit (stepover=0.04):
    - With finish_unreachable_regions=True:
      * Rim annulus [r_vbit_contact, r_flat_contact] cuts to 0 leave (finished target_z).
      * Open center preserves ~0.05 mm stock-to-leave.
      * Collar ring spacing in the unreachable rim matches 0.04 mm while center spiral stays ~0.25 mm.
      * 0 gouges anywhere on cut_mask.
    - With finish_unreachable_regions=False:
      * Stock-to-leave 0.05 mm is preserved in the rim annulus.
    """
    from coincam.toolpath import _compute_rim_contact_radius

    blank = BlankSetup(
        diameter=10.0,
        thickness=3.0,
        grid_resolution=0.02,
        rim_margin=0.0,
    )
    grid = create_coin_grid(blank)
    # Flat floor at -0.90 mm inside r_inner=4.10 mm, raised rim at 0.0 mm
    r_inner = 4.10
    side_setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=0.90,
        relief_depth=0.90,
        top_offset=0.0,
        face_depth=0.0,
    )
    target_z = np.where(grid.radius_map >= r_inner, 0.0, -0.90).astype(np.float32)
    initial_stock = np.zeros_like(target_z, dtype=np.float32)

    flat_tool = ToolDefinition(
        id="t_flat_1_32",
        name='1/32" Flat',
        tool_type=ToolType.FLAT,
        diameter=0.79375,
        flute_length=3.175,
    )
    vbit_tool = ToolDefinition(
        id="t_vbit_01_60",
        name="0.1mm 60deg V-bit",
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.1,
        included_angle_deg=60.0,
        flute_length=6.0,
    )

    op1_on = OperationParams(
        id="op1_flat",
        name="1/32 Flat Pre-Finish",
        enabled=True,
        tool_id=flat_tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.25,
        max_stepdown=2.0,
        stock_to_leave_xy=0.05,
        stock_to_leave_z=0.05,
        smart_multi_depth=False,
        skip_finished_areas=False,
        finish_unreachable_regions=True,
    )
    op2_vbit = OperationParams(
        id="op2_vbit",
        name="V-bit Finish",
        enabled=True,
        tool_id=vbit_tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.04,
        max_stepdown=2.0,
        stock_to_leave_xy=0.0,
        stock_to_leave_z=0.0,
        smart_multi_depth=False,
        skip_finished_areas=False,
    )

    res_on = plan_operation(
        op=op1_on,
        tool=flat_tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
        later_ops=[(op2_vbit, vbit_tool)],
    )

    r_flat_contact = _compute_rim_contact_radius(r_inner, 0.90, flat_tool, 0.0)
    r_vbit_contact = _compute_rim_contact_radius(r_inner, 0.90, vbit_tool, 0.0)
    assert r_flat_contact > r_vbit_contact + 0.10

    # Zero gouges anywhere
    max_gouge = float((target_z[grid.cut_mask] - res_on.stock_after[grid.cut_mask]).max())
    assert max_gouge <= 1e-3, f"Unexpected gouge: {max_gouge}"

    # Unreachable rim annulus is cut to 0 leave (finished target_z)
    annulus_mask = (
        grid.cut_mask
        & (grid.radius_map >= (r_vbit_contact + 0.03))
        & (grid.radius_map <= (r_flat_contact - 0.03))
    )
    assert np.any(annulus_mask)
    annulus_err = np.abs(res_on.stock_after[annulus_mask] - target_z[annulus_mask])
    assert float(np.max(annulus_err)) < 0.005, f"Expected 0 leave in rim annulus, got max err {np.max(annulus_err)}"

    # Open center preserves ~0.05 mm stock-to-leave
    center_mask = grid.cut_mask & (grid.radius_map <= (r_vbit_contact - 0.6))
    assert np.any(center_mask)
    center_leave = res_on.stock_after[center_mask] - target_z[center_mask]
    assert float(np.median(center_leave)) == pytest.approx(0.05, abs=0.01)

    # Check collar ring spacing (~0.04 mm) vs center spiral spacing (~0.25 mm)
    cut_moves = [mv for mv in res_on.moves if mv.kind != "rapid" and mv.z < -0.5]
    # Collar rings are constant-radius circles in [r_vbit_contact, r_flat_contact];
    # cluster distinct radii (rounded to 0.005 mm) in the collar band
    all_radii_in_collar = sorted(
        {
            round(math.hypot(mv.x, mv.y) / 0.005) * 0.005
            for mv in cut_moves
            if math.hypot(mv.x, mv.y) >= (r_vbit_contact - 0.02)
        },
        reverse=True,
    )
    # Deduplicate near-identical radii (< 0.015 mm apart)
    collar_radii: list[float] = []
    for r_val in all_radii_in_collar:
        if not collar_radii or (collar_radii[-1] - r_val) > 0.015:
            collar_radii.append(r_val)
    assert len(collar_radii) >= 4, f"Expected multiple tight collar rings, got {collar_radii}"
    collar_steps = [collar_radii[k] - collar_radii[k + 1] for k in range(len(collar_radii) - 1)]
    assert float(np.median(collar_steps)) == pytest.approx(0.04, abs=0.008)

    # Center spiral crossings on +X axis (wider tolerance for decimated spiral vertices)
    x_crossings = sorted(
        {
            round(math.hypot(mv.x, mv.y), 2)
            for mv in cut_moves
            if mv.x > 0.3 and abs(mv.y) < 0.20
        },
        reverse=True,
    )
    center_radii = [r for r in x_crossings if 0.5 < r < (r_vbit_contact - 0.5)]
    assert len(center_radii) >= 3, f"Expected center spiral crossings, got {center_radii}"
    center_steps = [center_radii[k] - center_radii[k + 1] for k in range(len(center_radii) - 1)]
    assert float(np.median(center_steps)) == pytest.approx(0.25, abs=0.05)

    # With finish_unreachable_regions=False, 0.05 mm leave is preserved in the rim annulus
    op1_off = op1_on.model_copy(update={"finish_unreachable_regions": False})
    res_off = plan_operation(
        op=op1_off,
        tool=flat_tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
        later_ops=[(op2_vbit, vbit_tool)],
    )
    annulus_leave_off = res_off.stock_after[annulus_mask] - target_z[annulus_mask]
    assert float(np.median(annulus_leave_off)) == pytest.approx(0.05, abs=0.01)


def test_vbit_chamfer_rim_to_edge_progressive_draft_and_full_reach():
    """
    Verify Feature 2 (chamfer_rim_to_edge):
    0.1mm 60 deg V-bit SPIRAL_FINISH with chamfer_rim_to_edge=True vs False:
    - Emits progressive multi-stepdown rim-draft rings before spiral finish.
    - Extends finishing out to >= r_inner - r_tip - 0.05.
    - Stamps drafted rim into stock_after with 0 interior relief gouges.
    """
    blank = BlankSetup(
        diameter=10.0,
        thickness=3.0,
        grid_resolution=0.02,
        rim_margin=0.0,
    )
    grid = create_coin_grid(blank)
    r_inner = 4.10
    side_setup = SideReliefSetup(
        add_coin_rim=True,
        rim_width=0.90,
        relief_depth=0.90,
        top_offset=0.0,
        face_depth=0.0,
    )
    # Interior floor at -0.90 mm with a raised interior relief boss (r <= 1.5 mm at -0.25 mm)
    target_z = np.where(
        grid.radius_map >= r_inner,
        0.0,
        np.where(grid.radius_map <= 1.5, -0.25, -0.90),
    ).astype(np.float32)
    initial_stock = np.zeros_like(target_z, dtype=np.float32)

    vbit_tool = ToolDefinition(
        id="t_vbit_01_60",
        name="0.1mm 60deg V-bit",
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.1,
        included_angle_deg=60.0,
        flute_length=6.0,
    )
    r_tip = 0.5 * vbit_tool.tip_diameter

    op_off = OperationParams(
        id="op_vbit_off",
        name="V-bit Finish (draft off)",
        enabled=True,
        tool_id=vbit_tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.04,
        max_stepdown=0.25,
        stock_to_leave_xy=0.0,
        stock_to_leave_z=0.0,
        smart_multi_depth=False,
        skip_finished_areas=False,
        chamfer_rim_to_edge=False,
    )
    op_on = op_off.model_copy(update={"id": "op_vbit_on", "name": "V-bit Finish (draft on)", "chamfer_rim_to_edge": True})

    res_off = plan_operation(
        op=op_off,
        tool=vbit_tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    res_on = plan_operation(
        op=op_on,
        tool=vbit_tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )

    cut_on = [mv for mv in res_on.moves if mv.kind != "rapid" and mv.z < -0.05]
    cut_on_deep = [mv for mv in res_on.moves if mv.kind != "rapid" and mv.z < -0.50]
    cut_off_deep = [mv for mv in res_off.moves if mv.kind != "rapid" and mv.z < -0.50]
    max_r_on = max(math.hypot(mv.x, mv.y) for mv in cut_on_deep)
    max_r_off = max(math.hypot(mv.x, mv.y) for mv in cut_off_deep)

    # With chamfer_rim_to_edge=True, reaches all the way to r_inner - r_tip even at full floor depth
    assert max_r_on >= (r_inner - r_tip - 0.05), f"Expected reach >= {r_inner - r_tip - 0.05}, got {max_r_on}"
    assert max_r_on > max_r_off + 0.35

    # Verify progressive multi-stepdown draft rings occur at the start of the cut moves
    r_edge_expected = r_inner - r_tip
    first_finish_idx = next(
        i for i, mv in enumerate(cut_on) if math.hypot(mv.x, mv.y) < (r_edge_expected - 0.15)
    )
    draft_moves = cut_on[:first_finish_idx]
    assert len(draft_moves) > 100, "Expected progressive draft ring moves before spiral finish"
    draft_zs = sorted({round(mv.z, 3) for mv in draft_moves}, reverse=True)
    assert len(draft_zs) >= 3, f"Expected >= 3 progressive stepdown levels, got {draft_zs}"
    for k in range(len(draft_zs) - 1):
        step = draft_zs[k] - draft_zs[k + 1]
        assert step <= op_on.max_stepdown + 1e-3, f"Draft stepdown {step} exceeded max_stepdown {op_on.max_stepdown}"

    # Zero interior relief gouges
    interior_mask = grid.cut_mask & (grid.radius_map < (r_inner - 0.1))
    max_gouge = float((target_z[interior_mask] - res_on.stock_after[interior_mask]).max())
    assert max_gouge <= 1e-3, f"Interior relief gouge detected: {max_gouge}"

    # Drafted rim region in stock_after is actually cut deeper than when chamfer_rim_to_edge=False
    draft_zone = grid.cut_mask & (grid.radius_map >= 3.65) & (grid.radius_map <= 4.02)
    assert float(res_on.stock_after[draft_zone].mean()) < float(res_off.stock_after[draft_zone].mean()) - 0.15


def test_vbit_rim_options_ui_controls_and_syntax():
    """Verify .op-finish-unreachable and .op-chamfer-rim-to-edge UI controls and static/app.js syntax."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    app_js_text = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    assert ".op-finish-unreachable" in app_js_text
    assert ".op-chamfer-rim-to-edge" in app_js_text
    assert "finish_unreachable_regions: true" in app_js_text
    assert "chamfer_rim_to_edge: false" in app_js_text

    # Default OperationParams values
    op_default = OperationParams(id="d", name="d", tool_id="t", strategy=StrategyType.SPIRAL_FINISH)
    assert op_default.finish_unreachable_regions is True
    assert op_default.chamfer_rim_to_edge is False

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_text,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"



def test_operation_polar_area_mask_radius_and_angle_clipping():
    """Verify polar area mask clipping for r_min, r_max, wrap-around angles, stock_after, and cache invalidation."""
    # Default OperationParams area mask fields
    op_default = OperationParams(id="mask_def", name="mask_def", tool_id="t1", strategy=StrategyType.SPIRAL_FINISH)
    assert op_default.area_mask_enabled is False
    assert op_default.area_mask_r_min is None
    assert op_default.area_mask_r_max is None
    assert op_default.area_mask_angle_min_deg is None
    assert op_default.area_mask_angle_max_deg is None

    blank = BlankSetup(diameter=10.0, thickness=2.0, rim_margin=0.0, grid_resolution=0.05)
    side_setup = SideReliefSetup(face_depth=0.0, top_offset=0.0, relief_depth=0.4, rim_width=0.5, add_coin_rim=False)
    grid = create_coin_grid(blank)

    target_z = np.zeros_like(grid.radius_map, dtype=np.float32)
    target_z[grid.cut_mask] = -0.4
    initial_stock = np.zeros_like(grid.radius_map, dtype=np.float32)

    tool = ToolDefinition(
        id="t_ball",
        name="0.2mm Ball",
        tool_type=ToolType.TAPERED_BALL,
        diameter=0.2,
        tip_diameter=0.2,
        included_angle_deg=0.0,
        flute_length=2.0,
    )

    # 1. SPIRAL_FINISH (inside_out) with area_mask_r_min=3.0
    op_rmin = OperationParams(
        id="op_rmin",
        name="Spiral R Min",
        tool_id=tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        radial_direction="inside_out",
        stepover=0.15,
        max_stepdown=0.5,
        stock_to_leave_xy=0.0,
        stock_to_leave_z=0.0,
        smart_multi_depth=False,
        skip_finished_areas=False,
        area_mask_enabled=True,
        area_mask_r_min=3.0,
    )
    res_rmin = plan_operation(
        op=op_rmin,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    cut_moves_rmin = [mv for mv in res_rmin.moves if mv.kind in ("cut", "plunge")]
    assert len(cut_moves_rmin) > 20
    assert all(math.hypot(mv.x, mv.y) >= 2.99 for mv in cut_moves_rmin), "Found cut/plunge move inside r_min=3.0"
    center_mask = grid.cut_mask & (grid.radius_map < 2.8)
    assert np.any(center_mask)
    assert np.allclose(res_rmin.stock_after[center_mask], initial_stock[center_mask], atol=1e-5), (
        "Center r < 2.8 should remain uncut in stock_after"
    )

    # 2. SPIRAL_FINISH (outside_in) with area_mask_r_max=2.5
    op_rmax = OperationParams(
        id="op_rmax",
        name="Spiral R Max",
        tool_id=tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        radial_direction="outside_in",
        stepover=0.15,
        max_stepdown=0.5,
        stock_to_leave_xy=0.0,
        stock_to_leave_z=0.0,
        smart_multi_depth=False,
        skip_finished_areas=False,
        area_mask_enabled=True,
        area_mask_r_max=2.5,
    )
    res_rmax = plan_operation(
        op=op_rmax,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    cut_moves_rmax = [mv for mv in res_rmax.moves if mv.kind in ("cut", "plunge")]
    assert len(cut_moves_rmax) > 20
    assert all(math.hypot(mv.x, mv.y) <= 2.51 for mv in cut_moves_rmax), "Found cut/plunge move outside r_max=2.5"

    # 3. Wrap-around angular sector 315°..45° (x > 0 wedge)
    op_ang = OperationParams(
        id="op_ang",
        name="Spiral Wedge 315..45",
        tool_id=tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        radial_direction="inside_out",
        stepover=0.15,
        max_stepdown=0.5,
        stock_to_leave_xy=0.0,
        stock_to_leave_z=0.0,
        smart_multi_depth=False,
        skip_finished_areas=False,
        area_mask_enabled=True,
        area_mask_r_min=1.0,
        area_mask_angle_min_deg=315.0,
        area_mask_angle_max_deg=45.0,
    )
    res_ang = plan_operation(
        op=op_ang,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    cut_moves_ang = [mv for mv in res_ang.moves if mv.kind in ("cut", "plunge")]
    assert len(cut_moves_ang) > 20
    for mv in cut_moves_ang:
        ang_deg = math.degrees(math.atan2(mv.y, mv.x))
        assert -45.2 <= ang_deg <= 45.2, f"Move ({mv.x:.3f}, {mv.y:.3f}) at {ang_deg:.2f}° outside [-45°, +45°]"

    # 4. Cache invalidation via /api/generate-toolpaths when area_mask_r_min changes
    client = TestClient(app)
    proj = client.get("/api/project").json()
    proj["blank"]["diameter"] = 12.0
    proj["blank"]["grid_resolution"] = 0.12
    for op_item in proj["operations_obverse"]:
        op_item["enabled"] = op_item["strategy"] == "spiral_finish"
        if op_item["enabled"]:
            op_item["area_mask_enabled"] = True
            op_item["area_mask_r_min"] = 2.0

    r1 = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    spiral_1 = next(o for o in d1["operations"] if o["stats"]["strategy"] == "spiral_finish")
    spiral_id = spiral_1["op_id"]
    assert spiral_id in d1["computed_op_ids"]

    r2 = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r2.status_code == 200, r2.text
    d2 = r2.json()
    assert spiral_id in d2["reused_op_ids"]
    assert spiral_id not in d2["computed_op_ids"]

    for op_item in proj["operations_obverse"]:
        if op_item["strategy"] == "spiral_finish":
            op_item["area_mask_r_min"] = 4.0

    r3 = client.post("/api/generate-toolpaths", json={"project": proj, "side": "obverse"})
    assert r3.status_code == 200, r3.text
    d3 = r3.json()
    spiral_3 = next(o for o in d3["operations"] if o["op_id"] == spiral_id)
    assert spiral_id in d3["computed_op_ids"]
    assert spiral_id not in d3["reused_op_ids"]
    assert spiral_3["stats"]["cut_distance_mm"] < spiral_1["stats"]["cut_distance_mm"]


def test_operation_area_mask_ui_direction_default_and_overlay():
    """Verify area mask UI selectors, direction-aware default field, overlay function, and static/app.js syntax."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    app_js_text = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    for token in (
        ".op-area-mask-toggle",
        ".op-area-adv-btn",
        ".op-area-r-min",
        ".op-area-r-max",
        ".op-area-ang-min",
        ".op-area-ang-max",
        "updateAreaMaskOverlay",
    ):
        assert token in app_js_text, f"Missing {token!r} in static/app.js"

    # Direction-aware primary radius field: outside_in -> Max R (.op-area-r-max), inside_out -> Min R (.op-area-r-min)
    idx_dir = app_js_text.index('areaMaskRadialDir === "outside_in"')
    snippet = app_js_text[idx_dir : idx_dir + 450]
    assert ".op-area-r-max" in snippet or "op-area-r-max" in snippet
    assert ".op-area-r-min" in snippet or "op-area-r-min" in snippet
    assert snippet.index("op-area-r-max") < snippet.index("op-area-r-min")

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js_text,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"



def test_generate_toolpaths_stream_ndjson_events_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify POST /api/generate-toolpaths-stream emits NDJSON init/op/done events matching /api/generate-toolpaths."""
    from fastapi.testclient import TestClient

    ws = WorkspaceSession(cache_dir=tmp_path, persist=True)
    monkeypatch.setattr(server_mod, "SESSION", ws)
    client = TestClient(server_mod.app)

    proj = ws.project.model_copy(deep=True)
    proj.blank.grid_resolution = 0.25
    # Keep first 2 enabled operations so test executes quickly while testing multi-op streaming
    enabled_ops = [op for op in proj.operations_obverse if op.enabled][:2]
    assert len(enabled_ops) >= 2
    proj.operations_obverse = enabled_ops

    payload = {
        "project": proj.model_dump(mode="json"),
        "side": "obverse",
        "force_regenerate": True,
    }

    with client.stream("POST", "/api/generate-toolpaths-stream", json=payload) as stream_res:
        assert stream_res.status_code == 200
        assert stream_res.headers.get("content-type", "").startswith("application/x-ndjson")
        events = [
            json.loads(line)
            for line in stream_res.iter_lines()
            if line and line.strip()
        ]

    assert len(events) == 2 + len(enabled_ops)
    init_evt = events[0]
    op_evts = events[1:-1]
    done_evt = events[-1]

    assert init_evt["event"] == "init"
    assert init_evt["side"] == "obverse"
    assert init_evt["total_ops"] == len(enabled_ops)

    for idx, (op_evt, expected_op) in enumerate(zip(op_evts, enabled_ops)):
        assert op_evt["event"] == "op"
        assert op_evt["index"] == idx
        assert op_evt["total_ops"] == len(enabled_ops)
        assert op_evt["cached"] is False
        op_data = op_evt["operation"]
        assert op_data["op_id"] == expected_op.id
        for key in ("paths", "stock_after_b64", "rest_thickness_b64", "stats"):
            assert key in op_data

    assert done_evt["event"] == "done"
    assert done_evt["side"] == "obverse"
    assert done_evt["computed_op_ids"] == [o.id for o in enabled_ops]
    assert done_evt["reused_op_ids"] == []

    # Repeat stream without force_regenerate should reuse cached ops
    cached_payload = {**payload, "force_regenerate": False}
    with client.stream("POST", "/api/generate-toolpaths-stream", json=cached_payload) as cached_res:
        assert cached_res.status_code == 200
        cached_events = [
            json.loads(line)
            for line in cached_res.iter_lines()
            if line and line.strip()
        ]
    assert all(e["cached"] is True for e in cached_events[1:-1])
    assert cached_events[-1]["reused_op_ids"] == [o.id for o in enabled_ops]

    # Compare against non-streaming POST /api/generate-toolpaths
    sync_res = client.post("/api/generate-toolpaths", json=payload)
    assert sync_res.status_code == 200
    sync_data = sync_res.json()

    assert sync_data["side"] == init_evt["side"]
    assert sync_data["grid_width"] == init_evt["grid_width"]
    assert sync_data["grid_height"] == init_evt["grid_height"]
    assert sync_data["total_estimated_time_sec"] == done_evt["total_estimated_time_sec"]
    assert sync_data["total_cut_distance_mm"] == done_evt["total_cut_distance_mm"]
    assert [o["op_id"] for o in sync_data["operations"]] == [
        e["operation"]["op_id"] for e in op_evts
    ]


def test_live_stream_and_timeline_ui_controls_and_syntax():
    """Verify streaming progress & timeline DOM controls, app.js bindings, and ES module syntax."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    index_html = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    for dom_id in (
        "genProgressBar",
        "genProgressCycleTime",
        "btnCancelGenerate",
        "timelineBar",
        "timelineSlider",
        "btnTimelinePlay",
        "timelineSpeed",
    ):
        assert f'id="{dom_id}"' in index_html, f"Missing #{dom_id} in static/index.html"
    assert "Computed cycle time:" in index_html, "Missing 'Computed cycle time:' readout in static/index.html"

    for token in (
        "setDrawRange",
        "/api/generate-toolpaths-stream",
        "toolMarkerGroup",
        "getReader",
        "plannedOps",
        "plannedOps[doneCount]",
        "Finalizing",
        "genProgressCycleTime",
        "Computed cycle time:",
        "cancelToolpathGeneration",
        "AbortController",
    ):
        assert token in app_js, f"Missing {token!r} in static/app.js"
    assert "Computing ${doneOps}/${totalOps}" not in app_js, (
        "Progress label must advance to the next computing op (doneCount + 1), not the just-finished op"
    )

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"





def test_rust_gpu_backend_parity_with_numba(monkeypatch: pytest.MonkeyPatch):
    """
    Verify Rust + RX 7900 XTX GPU backend is active and that `compute_surface_contact_z`,
    `compute_tool_achievable_surface`, and `stamp_toolpath_into_stock` match across
    `gpu`, `rust_cpu`, and `numba` within 1e-3 mm.
    """
    import _coincam_rs
    from coincam.kernels import (
        build_tool_kernel,
        compute_surface_contact_z,
        compute_tool_achievable_surface,
        get_backend_info,
        stamp_toolpath_into_stock,
    )

    assert _coincam_rs is not None
    info = get_backend_info()
    assert info["rust"] is True
    assert info["gpu_available"] is True
    assert "7900" in info["gpu_name"].upper(), f"Expected RX 7900 XTX GPU, got {info['gpu_name']!r}"

    ny, nx = 160, 160
    dx = 0.05
    x0, y0 = -4.0, -4.0
    xs = x0 + np.arange(nx, dtype=np.float32) * dx
    ys = y0 + np.arange(ny, dtype=np.float32) * dx
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy)

    heightfield = (
        -0.85
        + 0.55 * np.exp(-0.22 * rr * rr)
        + 0.12 * np.sin(1.4 * xx) * np.cos(1.1 * yy)
    ).astype(np.float32)
    heightfield[np.abs(yy) < 0.25] -= 0.15

    tool = ToolDefinition(
        id="t_parity_ball",
        name="1.0mm Ball Parity",
        tool_number=2,
        tool_type=ToolType.BALL,
        diameter=1.0,
    )
    kernel = build_tool_kernel(tool, dx=dx, radial_allowance=0.0, max_active_depth=2.0)

    # Multi-segment 3D toolpath covering flat, sloped, and diagonal moves
    thetas = np.linspace(0.0, 4.0 * np.pi, 96, dtype=np.float32)
    radii = np.linspace(0.4, 3.0, 96, dtype=np.float32)
    px = radii * np.cos(thetas)
    py = radii * np.sin(thetas)
    pz = (-0.25 - 0.35 * (radii / 3.0) + 0.08 * np.sin(3.0 * thetas)).astype(np.float32)
    segments = np.column_stack([px[:-1], py[:-1], pz[:-1], px[1:], py[1:], pz[1:]]).astype(np.float32)

    contact_results: dict[str, np.ndarray] = {}
    achievable_results: dict[str, np.ndarray] = {}
    stamp_results: dict[str, np.ndarray] = {}

    for backend_name in ("gpu", "rust_cpu", "numba"):
        monkeypatch.setenv("COINCAM_BACKEND", backend_name)
        z_cl = compute_surface_contact_z(heightfield, kernel.di, kernel.dj, kernel.dz)
        z_ach = compute_tool_achievable_surface(z_cl, kernel)
        stock = np.zeros((ny, nx), dtype=np.float32)
        stamp_toolpath_into_stock(stock, segments, x0, y0, dx, tool)
        contact_results[backend_name] = z_cl
        achievable_results[backend_name] = z_ach
        stamp_results[backend_name] = stock

    for label, res_map in (
        ("compute_surface_contact_z", contact_results),
        ("compute_tool_achievable_surface", achievable_results),
        ("stamp_toolpath_into_stock", stamp_results),
    ):
        diff_gpu_numba = float(np.max(np.abs(res_map["gpu"] - res_map["numba"])))
        diff_cpu_numba = float(np.max(np.abs(res_map["rust_cpu"] - res_map["numba"])))
        diff_gpu_cpu = float(np.max(np.abs(res_map["gpu"] - res_map["rust_cpu"])))
        assert diff_gpu_numba < 1e-3, f"{label} gpu vs numba max diff {diff_gpu_numba}"
        assert diff_cpu_numba < 1e-3, f"{label} rust_cpu vs numba max diff {diff_cpu_numba}"
        assert diff_gpu_cpu < 1e-3, f"{label} gpu vs rust_cpu max diff {diff_gpu_cpu}"


def test_dual_mode_web_only_wasm_bundle_and_transport_syntax():
    """
    Verify dual-mode Web-Only WASM bundle, transport/worker JS ES module syntax,
    and `#runtimeModeBadge` DOM element in `static/index.html`.
    """
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"

    wasm_bin = static_dir / "wasm" / "coincam_wasm_bg.wasm"
    assert wasm_bin.exists() and wasm_bin.stat().st_size > 0, f"Missing or empty {wasm_bin}"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check JS ES modules"

    for rel_path in (
        "backend.js",
        "cam-worker.js",
        "wasm/coincam_wasm.js",
    ):
        js_path = static_dir / rel_path
        assert js_path.exists() and js_path.stat().st_size > 0, f"Missing or empty {js_path}"
        js_src = js_path.read_text(encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--input-type=module", "--check"],
            input=js_src,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"node syntax check failed for static/{rel_path}:\n{proc.stderr}"

    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    assert 'id="runtimeModeBadge"' in index_html, "Missing #runtimeModeBadge in static/index.html"


def test_default_op_names_timeline_isolation_speed_and_server_offload_ui():
    """
    Verify:
      1. Default op names (`build_default_operations`) have no leading numeric prefix (`^\\d+\\.\\s`).
      2. `#timelineSpeed` in `static/index.html` has options `1`..`128` with `16` default selected.
      3. `renderStagePills` uses 0-based `After ${i}:` labels and `applyTimelineFraction` isolates
         only the active op (`i !== opIdx` -> `setDrawRange(0, 0)`) on non-target stages/timeline.
      4. `"Server Offload"` runtime label & `16001` / `4205` grid caps are wired in UI/backend JS.
      5. `static/wasm/coincam_wasm.js` and `static/wasm/coincam_wasm_bg.wasm` exist and
         `node --input-type=module --check` passes on all JS modules in `static/`.
    """
    import re
    import shutil
    import subprocess

    # 1. Default op names have no leading numeric prefix
    for side_prefix in ("obv", "rev"):
        ops = build_default_operations(side_prefix)
        assert len(ops) >= 4
        for op in ops:
            assert not re.match(r"^\d+\.\s", op.name), (
                f"Default op name should not have leading numeric prefix: {op.name!r}"
            )

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    backend_js = (static_dir / "backend.js").read_text(encoding="utf-8")

    # 2. #timelineSpeed options 1..128 with 16 selected
    speed_match = re.search(
        r'<select\b[^>]*\bid=["\']timelineSpeed["\'][^>]*>(.*?)</select>',
        index_html,
        flags=re.DOTALL,
    )
    assert speed_match is not None, "Missing #timelineSpeed select in static/index.html"
    speed_block = speed_match.group(1)
    option_vals = re.findall(r'<option\b[^>]*\bvalue=["\'](\d+)["\'][^>]*>', speed_block)
    assert option_vals == ["1", "2", "4", "8", "16", "32", "64", "128"], f"Unexpected #timelineSpeed options: {option_vals}"
    assert re.search(r'<option\b[^>]*\bvalue=["\']16["\'][^>]*\bselected\b', speed_block), (
        "Expected 16× to be the default selected option in #timelineSpeed"
    )
    assert "16,001×16,001" in index_html, "Expected 16,001×16,001 grid cap note in static/index.html"

    # 3. 0-based stage pills (`After ${i}:`), single-op isolation in `applyTimelineFraction`, 16× slower base playback
    assert "label: `After ${i}: ${tag}`" in app_js, "Expected 0-based `After ${i}: ${tag}` in renderStagePills"
    assert "if (i !== opIdx)" in app_js, "Expected single-op isolation (`i !== opIdx`) in applyTimelineFraction"
    assert "const showAllOps = !syncStage && state.activeStage === \"target\";" in app_js
    assert "legacyBaseDurationSec * 16" in app_js, "Expected 16× slower base playback duration in stepTimelinePlayback"

    # 4. Server Offload label and grid caps (16001 server, 1001 fast core WASM)
    assert 'modeBadge.textContent = "Server Offload"' in app_js
    assert "const MAX_CAM_GRID_SIDE = 16001;" in app_js
    assert "const SERVER_MAX_GRID_SIDE = 16001;" in backend_js
    assert "const WEB_MAX_GRID_SIDE = 1001;" in backend_js
    worker_js = (static_dir / "cam-worker.js").read_text(encoding="utf-8")
    assert "const WASM_MAX_GRID_SIDE = 1001;" in worker_js
    assert 'event: "preparing"' in worker_js
    assert "terminateOnAbort: true" in backend_js
    assert "viewportBusyPill" in app_js
    assert '"btnModalSendToZ1", "btnZCalSendToZ1"' in app_js
    assert not (static_dir / "wasm" / ".gitignore").exists()

    # 5. WASM artifacts exist and all JS ES modules pass `node --input-type=module --check`
    assert (static_dir / "wasm" / "coincam_wasm.js").is_file()
    assert (static_dir / "wasm" / "coincam_wasm_bg.wasm").is_file()
    assert (static_dir / "wasm" / "coincam_wasm_bg.wasm").stat().st_size > 100_000

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check JS ES modules"
    for rel_path in ("app.js", "backend.js", "cam-worker.js", "wasm/coincam_wasm.js"):
        js_src = (static_dir / rel_path).read_text(encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--input-type=module", "--check"],
            input=js_src,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"node syntax check failed for static/{rel_path}:\n{proc.stderr}"


def test_finish_surface_mode_adaptive_tiles_and_bvh_mesh_end_to_end():
    """
    End-to-end verification of Option #2 (`adaptive_tiles`) and Option #3 (`bvh_mesh`):
      1. `BlankSetup.finish_surface_mode` defaults to `"uniform"`, accepts `"uniform"`,
         `"adaptive_tiles"`, `"bvh_mesh"`, and rejects invalid strings.
      2. `adaptive_tiles` produces bit-identical `compute_surface_contact_z`,
         `compute_tool_achievable_surface`, and `plan_operation` toolpaths (`max_abs_err == 0.0`)
         compared to `uniform`, with 0 gouges.
      3. `bvh_mesh` via `eval_mesh_drop_cutter_points` + `plan_operation(..., mesh_tris_coin=...)`
         on a tilted/stepped STL triangle mesh produces exact continuous drop-cutter heights
         with 0 gouges, `_build_coin_space_mesh_tris` matches `target_z` on a closed 3D mesh
         with `z_floor_pct > 0` and falls back to `None` when `invert_z=True` or `smoothing_sigma > 0`.
      4. `_compute_side_env_sig` and `/api/generate-toolpaths` invalidate cache when
         `finish_surface_mode` changes.
    """
    from fastapi.testclient import TestClient
    from pydantic import ValidationError
    import coincam.server as server_mod
    from coincam.kernels import (
        build_tool_kernel,
        compute_surface_contact_z,
        compute_tool_achievable_surface,
        eval_mesh_drop_cutter_points,
    )
    from coincam.geometry import mesh_to_normalized_relief, _rasterize_triangles_max_z

    # 1. Model validation
    assert BlankSetup().finish_surface_mode == "uniform"
    for mode in ("uniform", "adaptive_tiles", "bvh_mesh"):
        b_ok = BlankSetup(finish_surface_mode=mode)
        assert b_ok.finish_surface_mode == mode
    with pytest.raises(ValidationError):
        BlankSetup(finish_surface_mode="invalid_mode")

    # Helper: build a tilted + stepped closed 3D box/ramp mesh in raw STL coordinates
    def _make_tilted_stepped_mesh() -> np.ndarray:
        # Two rectangular blocks side-by-side inside [-10, 10] x [-10, 10]:
        # Left half x in [-10, 0]: tilted ramp z = 2.0 + 0.08 * (x + 10)  (from 2.0 to 2.8)
        # Right half x in [0, 10]: flat higher step at z = 3.2
        # Plus a flat bottom face at z = 0.0 (closed solid pedestal to exercise z_floor_pct & invert_z)
        tris = [
            # Left tilted top (x in [-10, 0], y in [-10, 10])
            [[-10.0, -10.0, 2.0], [0.0, -10.0, 2.8], [0.0, 10.0, 2.8]],
            [[-10.0, -10.0, 2.0], [0.0, 10.0, 2.8], [-10.0, 10.0, 2.0]],
            # Right stepped plateau top (x in [0, 10], y in [-10, 10])
            [[0.0, -10.0, 3.2], [10.0, -10.0, 3.2], [10.0, 10.0, 3.2]],
            [[0.0, -10.0, 3.2], [10.0, 10.0, 3.2], [0.0, 10.0, 3.2]],
            # Bottom face at z = 0.0
            [[-10.0, -10.0, 0.0], [10.0, 10.0, 0.0], [10.0, -10.0, 0.0]],
            [[-10.0, -10.0, 0.0], [-10.0, 10.0, 0.0], [10.0, 10.0, 0.0]],
        ]
        return np.array(tris, dtype=np.float32)

    raw_tris = _make_tilted_stepped_mesh()
    blank_u = BlankSetup(
        diameter=24.0,
        thickness=3.0,
        rim_margin=0.5,
        grid_resolution=0.05,
        finish_surface_mode="uniform",
    )
    blank_a = blank_u.model_copy(update={"finish_surface_mode": "adaptive_tiles"})
    blank_b = blank_u.model_copy(update={"finish_surface_mode": "bvh_mesh"})

    setup = SideReliefSetup(
        source_type="mesh",
        source_filename="tilted_step.stl",
        relief_depth=0.6,
        face_depth=0.1,
        top_offset=0.05,
        scale_pct=90.0,
        z_floor_pct=10.0,
        add_coin_rim=True,
        rim_width=1.0,
        rim_height_ratio=1.0,
        smoothing_sigma=0.0,
    )
    grid = create_coin_grid(blank_u)
    norm = mesh_to_normalized_relief(raw_tris, grid, setup, extract_side="obverse", flip_axis="Y")
    target_z = build_target_surface_z(norm, grid, setup)

    tool_v = ToolDefinition(
        id="t_vbit_test",
        name="0.2mm 60deg V-Bit",
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.2,
        included_angle_deg=60.0,
        flute_length=10.0,
    )
    op_fin = OperationParams(
        id="op_fin_modes",
        name="Spiral Finish",
        tool_id=tool_v.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.25,
        max_stepdown=0.8,
        stock_to_leave_z=0.0,
        stock_to_leave_xy=0.0,
        rest_machining=False,
        skip_finished_areas=False,
    )

    # 2. Kernel & plan_operation parity: uniform vs adaptive_tiles
    kern = build_tool_kernel(tool_v, grid.dx, radial_allowance=0.0)
    z_cl_u = compute_surface_contact_z(target_z, kern.di, kern.dj, kern.dz, adaptive_tiles=False)
    z_cl_a = compute_surface_contact_z(target_z, kern.di, kern.dj, kern.dz, adaptive_tiles=True)
    assert float(np.max(np.abs(z_cl_u - z_cl_a))) == 0.0, "adaptive_tiles z_cl must match uniform exactly"

    ach_u = compute_tool_achievable_surface(z_cl_u, kern, adaptive_tiles=False)
    ach_a = compute_tool_achievable_surface(z_cl_a, kern, adaptive_tiles=True)
    assert float(np.max(np.abs(ach_u - ach_a))) == 0.0, "adaptive_tiles achievable surface must match uniform"

    stock_in = np.full(grid.shape, -setup.face_depth, dtype=np.float32)
    res_u = plan_operation(op_fin, tool_v, target_z, stock_in.copy(), grid, blank_u, face_depth=setup.face_depth, side_setup=setup)
    res_a = plan_operation(op_fin, tool_v, target_z, stock_in.copy(), grid, blank_a, face_depth=setup.face_depth, side_setup=setup)

    assert len(res_u.moves) == len(res_a.moves) and len(res_u.moves) > 100
    xyz_u = np.array([[m.x, m.y, m.z] for m in res_u.moves], dtype=np.float32)
    xyz_a = np.array([[m.x, m.y, m.z] for m in res_a.moves], dtype=np.float32)
    assert float(np.max(np.abs(xyz_u - xyz_a))) == 0.0, "adaptive_tiles toolpath must match uniform bit-for-bit"
    gouge_a = (target_z - res_a.stock_after)[grid.cut_mask]
    assert float(gouge_a.max()) <= 0.005, f"adaptive_tiles gouged target by {gouge_a.max():.6f} mm"

    # 3. Direct BVH drop-cutter (`eval_mesh_drop_cutter_points` + `_build_coin_space_mesh_tris` + `plan_operation`)
    saved_project = server_mod.SESSION.project
    saved_assets = dict(server_mod.SESSION.assets)
    saved_cache = dict(server_mod.SESSION.cam_cache)
    try:
        proj_b = CoinProject(
            name="BVH Mode Test",
            blank=blank_b,
            obverse=setup,
            tools=[tool_v],
            operations_obverse=[op_fin],
        )
        server_mod.SESSION.project = proj_b
        server_mod.SESSION.assets["obverse"] = server_mod.UploadedAsset(
            kind="mesh",
            filename="tilted_step.stl",
            raw_bytes=b"synthetic-stl",
            parsed_tris=raw_tris,
            shared_two_sided=False,
        )
        server_mod.SESSION.cam_cache.clear()

        # Verify `_build_coin_space_mesh_tris` Z-scale parity with `target_z` on closed solid + z_floor_pct > 0
        mesh_tris_coin = server_mod._build_coin_space_mesh_tris("obverse", proj_b, setup, grid)
        assert mesh_tris_coin is not None and mesh_tris_coin.shape == raw_tris.shape
        ny, nx = grid.shape
        z_floor = -(setup.face_depth + setup.top_offset + setup.relief_depth)
        raw_c = _rasterize_triangles_max_z(
            mesh_tris_coin, float(grid.xs[0]), float(grid.ys[0]), float(grid.dx), nx, ny, -100.0
        )
        raw_c = np.maximum(raw_c, z_floor)
        r_inner = grid.cut_radius - setup.rim_width - 0.5
        inner_mask = (grid.radius_map <= r_inner) & (raw_c > -50.0)
        assert int(inner_mask.sum()) > 1000
        assert float(np.max(np.abs(raw_c[inner_mask] - target_z[inner_mask]))) < 1e-4

        # Verify fallback to None when invert_z=True or smoothing_sigma > 0
        assert server_mod._build_coin_space_mesh_tris(
            "obverse", proj_b, setup.model_copy(update={"invert_z": True}), grid
        ) is None
        assert server_mod._build_coin_space_mesh_tris(
            "obverse", proj_b, setup.model_copy(update={"smoothing_sigma": 0.5}), grid
        ) is None

        # Direct continuous drop-cutter evaluation on the tilted ramp & flat plateau
        sample_pts = np.array(
            [[-4.0, 0.0], [-2.0, 0.0], [3.0, 0.0], [5.0, 0.0]], dtype=np.float32
        )
        z_bvh_pts = eval_mesh_drop_cutter_points(
            mesh_tris_coin, sample_pts, tool_v, radial_allowance=0.0, z_floor=z_floor
        )
        assert z_bvh_pts is not None and z_bvh_pts.shape == (4,)
        # Ramp slopes upward from x=-4 -> x=-2, and right plateau (x=3, x=5) sits at z_relief_top
        assert float(z_bvh_pts[1]) > float(z_bvh_pts[0]) + 0.02
        z_relief_top = -(setup.face_depth + setup.top_offset)
        assert abs(float(z_bvh_pts[2]) - z_relief_top) < 1e-4
        assert abs(float(z_bvh_pts[3]) - z_relief_top) < 1e-4

        res_b = plan_operation(
            op_fin,
            tool_v,
            target_z,
            stock_in.copy(),
            grid,
            blank_b,
            face_depth=setup.face_depth,
            side_setup=setup,
            mesh_tris_coin=mesh_tris_coin,
        )
        assert len(res_b.moves) > 100
        gouge_b = (target_z - res_b.stock_after)[grid.cut_mask]
        assert float(gouge_b.max()) <= 0.005, f"bvh_mesh gouged target by {gouge_b.max():.6f} mm"

        # 4. Cache invalidation via `_compute_side_env_sig` & `/api/generate-toolpaths`
        sig_u = server_mod._compute_side_env_sig(
            proj_b.model_copy(update={"blank": blank_u}), "obverse", server_mod.SESSION.assets
        )
        sig_a = server_mod._compute_side_env_sig(
            proj_b.model_copy(update={"blank": blank_a}), "obverse", server_mod.SESSION.assets
        )
        sig_b = server_mod._compute_side_env_sig(
            proj_b.model_copy(update={"blank": blank_b}), "obverse", server_mod.SESSION.assets
        )
        assert len({sig_u, sig_a, sig_b}) == 3, "Each finish_surface_mode must produce a unique env_sig"

        client = TestClient(server_mod.app)
        p_u = proj_b.model_copy(update={"blank": blank_u}).model_dump(mode="json")
        p_a = proj_b.model_copy(update={"blank": blank_a}).model_dump(mode="json")
        p_b = proj_b.model_copy(update={"blank": blank_b}).model_dump(mode="json")

        r1 = client.post("/api/generate-toolpaths", json={"project": p_u, "side": "obverse"})
        assert r1.status_code == 200, r1.text
        assert op_fin.id in r1.json()["computed_op_ids"]
        assert op_fin.id not in r1.json()["reused_op_ids"]

        # Same mode hits cache
        r2 = client.post("/api/generate-toolpaths", json={"project": p_u, "side": "obverse"})
        assert r2.status_code == 200, r2.text
        assert op_fin.id in r2.json()["reused_op_ids"]
        assert op_fin.id not in r2.json()["computed_op_ids"]

        # Switching to adaptive_tiles invalidates cache
        r3 = client.post("/api/generate-toolpaths", json={"project": p_a, "side": "obverse"})
        assert r3.status_code == 200, r3.text
        assert op_fin.id in r3.json()["computed_op_ids"]
        assert op_fin.id not in r3.json()["reused_op_ids"]

        # Switching to bvh_mesh invalidates cache
        r4 = client.post("/api/generate-toolpaths", json={"project": p_b, "side": "obverse"})
        assert r4.status_code == 200, r4.text
        assert op_fin.id in r4.json()["computed_op_ids"]
        assert op_fin.id not in r4.json()["reused_op_ids"]
    finally:
        server_mod.SESSION.project = saved_project
        server_mod.SESSION.assets = saved_assets
        server_mod.SESSION.cam_cache = saved_cache


def test_finish_surface_mode_ui_controls_and_syntax():
    """
    Verify:
      1. `#finishSurfaceMode` with all 3 options (`uniform`, `adaptive_tiles`, `bvh_mesh`)
         exists in `static/index.html`.
      2. `static/app.js` wires `finish_surface_mode` across state normalization, form sync,
         change handling, and settings modal dirty-tracking.
      3. `node --input-type=module --check` exits 0 on `static/app.js`.
    """
    import re
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    static_dir = repo_root / "static"
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")

    sel_match = re.search(
        r'<select\b[^>]*\bid=["\']finishSurfaceMode["\'][^>]*>(.*?)</select>',
        index_html,
        flags=re.DOTALL,
    )
    assert sel_match is not None, "Missing #finishSurfaceMode select in static/index.html"
    opt_vals = re.findall(r'<option\b[^>]*\bvalue=["\']([^"\']+)["\'][^>]*>', sel_match.group(1))
    assert opt_vals == ["uniform", "adaptive_tiles", "bvh_mesh"], f"Unexpected #finishSurfaceMode options: {opt_vals}"

    for token in (
        "VALID_FINISH_SURFACE_MODES",
        "normalizeFinishSurfaceMode",
        "finish_surface_mode",
        'getElementById("finishSurfaceMode")',
        "prevFinishSurfaceMode",
    ):
        assert token in app_js, f"Missing expected finish_surface_mode wiring token in static/app.js: {token}"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"




def test_face_top_archimedean_spiral_single_ring_and_fine_rim_stepover():
    """
    Verify circular / Archimedean spiral FACE_TOP strategy:
      1. `single_ring` mode with 3.175 mm flat endmill on a 1.30 mm rim emits a single circular
         pass at r_rim_mid, keeps the interior spiral strictly inside r <= r_rim_inner - R_tool + 1e-2,
         and faces 100% of the blank to z_face_target.
      2. `fine_stepover` mode tightens radial stepover across the rim zone relative to the interior
         while achieving 100% blank coverage.
      3. Narrow-bit auto-fallback (0.79 mm flat endmill on 1.30 mm rim with `face_rim_mode="single_ring"`)
         cleanly faces 100% of the rim without leaving uncut strips.
      4. `inside_out` vs `outside_in` and `normal` vs `reverse` directions work cleanly on FACE_TOP.
    """
    blank = BlankSetup(
        diameter=12.0,
        thickness=3.0,
        rim_margin=0.0,
        grid_resolution=0.05,
        safe_z=3.0,
    )
    side = SideReliefSetup(
        relief_depth=0.5,
        top_offset=0.05,
        face_depth=0.20,
        add_coin_rim=True,
        rim_width=1.30,
    )
    grid = create_coin_grid(blank)
    target_z = np.full(grid.shape, -0.20, dtype=np.float32)
    initial_stock = np.zeros(grid.shape, dtype=np.float32)
    z_face_target = -0.20

    r_cut = float(grid.cut_radius)
    r_rim_inner = r_cut - float(side.rim_width)
    r_rim_mid = 0.5 * (r_rim_inner + r_cut)

    tool_wide = ToolDefinition(
        id="flat_3175",
        name="3.175mm Flat",
        tool_type=ToolType.FLAT,
        diameter=3.175,
        flute_length=12.0,
    )
    r_tool_wide = 0.5 * tool_wide.diameter

    tool_narrow = ToolDefinition(
        id="flat_079",
        name="0.79mm Flat",
        tool_type=ToolType.FLAT,
        diameter=0.79,
        flute_length=6.0,
    )

    def _extract_cut_runs(moves: list[ToolpathMove]) -> list[list[tuple[float, float, float]]]:
        runs: list[list[tuple[float, float, float]]] = []
        cur: list[tuple[float, float, float]] = []
        for mv in moves:
            if mv.kind == "cut" and abs(float(mv.z) - z_face_target) <= 0.015:
                cur.append((float(mv.x), float(mv.y), float(mv.z)))
            else:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
        if len(cur) >= 2:
            runs.append(cur)
        return runs

    # 1. single_ring mode with 3.175 mm bit on 1.30 mm rim (inside_out, normal)
    op_single_in = OperationParams(
        id="face_single_in",
        name="Face Single In",
        tool_id=tool_wide.id,
        strategy=StrategyType.FACE_TOP,
        stepover=1.20,
        max_stepdown=0.25,
        radial_direction="inside_out",
        cut_direction="normal",
        face_rim_mode="single_ring",
    )
    res_single_in = plan_operation(
        op_single_in,
        tool_wide,
        target_z,
        initial_stock.copy(),
        grid,
        blank,
        face_depth=side.face_depth,
        side_setup=side,
    )
    runs_in = _extract_cut_runs(res_single_in.moves)
    assert len(runs_in) == 2, f"Expected 2 cut runs (interior spiral + single rim ring), got {len(runs_in)}"

    int_run, rim_run = runs_in[0], runs_in[1]
    int_radii = np.array([math.hypot(x, y) for x, y, _ in int_run], dtype=np.float64)
    rim_radii = np.array([math.hypot(x, y) for x, y, _ in rim_run], dtype=np.float64)

    # Interior spiral stays strictly inside r_rim_inner - R_tool (never enters remaining rim)
    assert float(int_radii.max()) <= (r_rim_inner - r_tool_wide) + 1e-2, (
        f"Interior spiral intruded into rim: max_r={int_radii.max():.4f}, "
        f"limit={r_rim_inner - r_tool_wide:.4f}"
    )
    assert float(int_radii[0]) < 0.25, f"inside_out interior spiral should start near center, got r={int_radii[0]:.4f}"

    # Single circular rim ring centered on r_rim_mid with >= 360 deg sweep
    assert float(np.max(np.abs(rim_radii - r_rim_mid))) <= 1e-2, (
        f"Rim ring drifted from r_rim_mid={r_rim_mid:.4f}: range=[{rim_radii.min():.4f}, {rim_radii.max():.4f}]"
    )
    rim_ang = np.unwrap(np.arctan2([y for _, y, _ in rim_run], [x for x, _, _ in rim_run]))
    rim_sweep = float(rim_ang[-1] - rim_ang[0])
    assert rim_sweep >= 2.0 * math.pi - 0.05, f"Expected full >=360 deg CCW rim pass, got {math.degrees(rim_sweep):.1f} deg"

    # 100% blank coverage to z_face_target
    max_stock_single = float(np.max(res_single_in.stock_after[grid.blank_mask]))
    assert max_stock_single <= z_face_target + 0.005, (
        f"single_ring left uncut stock: max_z={max_stock_single:.4f} (target {z_face_target:.4f})"
    )

    # 2. fine_stepover mode tightens radial stepover across the rim zone + 100% coverage
    op_fine = OperationParams(
        id="face_fine",
        name="Face Fine Rim",
        tool_id=tool_wide.id,
        strategy=StrategyType.FACE_TOP,
        stepover=1.20,
        max_stepdown=0.25,
        radial_direction="inside_out",
        cut_direction="normal",
        face_rim_mode="fine_stepover",
        face_rim_stepover=0.25,
    )
    res_fine = plan_operation(
        op_fine,
        tool_wide,
        target_z,
        initial_stock.copy(),
        grid,
        blank,
        face_depth=side.face_depth,
        side_setup=side,
    )
    assert len(res_fine.chains) == 2, f"Expected 2 chains (interior + fine rim spiral), got {len(res_fine.chains)}"

    def _effective_radial_step_per_rev(pts: np.ndarray) -> float:
        xs = pts[:, 0].astype(np.float64)
        ys = pts[:, 1].astype(np.float64)
        rs = np.hypot(xs, ys)
        angs = np.unwrap(np.arctan2(ys, xs))
        # Exclude the constant-radius outer closing ring
        r_max = float(rs.max())
        spiral_mask = rs < (r_max - 1e-3)
        rs_s = rs[spiral_mask]
        angs_s = angs[spiral_mask]
        d_r = abs(float(rs_s[-1] - rs_s[0]))
        d_rev = abs(float(angs_s[-1] - angs_s[0])) / (2.0 * math.pi)
        return d_r / max(d_rev, 1e-6)

    step_int = _effective_radial_step_per_rev(res_fine.chains[0].points)
    step_rim = _effective_radial_step_per_rev(res_fine.chains[1].points)
    assert step_rim < step_int * 0.5, (
        f"fine_stepover should tighten rim radial stepover vs interior: "
        f"rim={step_rim:.4f} mm/rev vs interior={step_int:.4f} mm/rev"
    )
    max_stock_fine = float(np.max(res_fine.stock_after[grid.blank_mask]))
    assert max_stock_fine <= z_face_target + 0.005, (
        f"fine_stepover left uncut stock: max_z={max_stock_fine:.4f}"
    )

    # 3. Narrow-bit auto-fallback (0.79 mm bit on 1.30 mm rim with face_rim_mode="single_ring")
    op_narrow = OperationParams(
        id="face_narrow_fallback",
        name="Face Narrow Fallback",
        tool_id=tool_narrow.id,
        strategy=StrategyType.FACE_TOP,
        stepover=0.50,
        max_stepdown=0.25,
        radial_direction="inside_out",
        cut_direction="normal",
        face_rim_mode="single_ring",
    )
    res_narrow = plan_operation(
        op_narrow,
        tool_narrow,
        target_z,
        initial_stock.copy(),
        grid,
        blank,
        face_depth=side.face_depth,
        side_setup=side,
    )
    assert len(res_narrow.chains) == 2, (
        f"Narrow-bit fallback should emit interior + fine rim spiral, got {len(res_narrow.chains)}"
    )
    # Confirm the rim chain spans multiple radii (spiral fallback, not a single constant-R ring)
    narrow_rim_pts = res_narrow.chains[1].points
    narrow_rim_rs = np.hypot(narrow_rim_pts[:, 0].astype(np.float64), narrow_rim_pts[:, 1].astype(np.float64))
    assert float(narrow_rim_rs.max() - narrow_rim_rs.min()) > 0.30, (
        f"Narrow-bit fallback should spiral across rim zone, got delta_r={narrow_rim_rs.max() - narrow_rim_rs.min():.4f}"
    )
    max_stock_narrow = float(np.max(res_narrow.stock_after[grid.blank_mask]))
    assert max_stock_narrow <= z_face_target + 0.005, (
        f"Narrow-bit auto-fallback left uncut rim strips: max_z={max_stock_narrow:.4f}"
    )

    # 4. outside_in + reverse cut direction
    op_single_out_rev = OperationParams(
        id="face_single_out_rev",
        name="Face Single Out Rev",
        tool_id=tool_wide.id,
        strategy=StrategyType.FACE_TOP,
        stepover=1.20,
        max_stepdown=0.25,
        radial_direction="outside_in",
        cut_direction="reverse",
        face_rim_mode="single_ring",
    )
    res_out_rev = plan_operation(
        op_single_out_rev,
        tool_wide,
        target_z,
        initial_stock.copy(),
        grid,
        blank,
        face_depth=side.face_depth,
        side_setup=side,
    )
    runs_out_rev = _extract_cut_runs(res_out_rev.moves)
    assert len(runs_out_rev) == 2
    rim_first_rs = np.array([math.hypot(x, y) for x, y, _ in runs_out_rev[0]], dtype=np.float64)
    int_second_rs = np.array([math.hypot(x, y) for x, y, _ in runs_out_rev[1]], dtype=np.float64)

    # outside_in orders rim pass BEFORE interior spiral, and spirals inward to center
    assert float(np.max(np.abs(rim_first_rs - r_rim_mid))) <= 1e-2, (
        "outside_in should execute rim ring first"
    )
    assert float(int_second_rs[0]) > float(int_second_rs[-1]) + 1.0, (
        f"outside_in interior spiral should travel inward: start_r={int_second_rs[0]:.3f}, end_r={int_second_rs[-1]:.3f}"
    )

    # reverse cut direction sweeps CW (negative angle delta) vs normal CCW (positive angle delta)
    rim_rev_ang = np.unwrap(
        np.arctan2([y for _, y, _ in runs_out_rev[0]], [x for x, _, _ in runs_out_rev[0]])
    )
    rim_rev_sweep = float(rim_rev_ang[-1] - rim_rev_ang[0])
    assert rim_rev_sweep <= -(2.0 * math.pi - 0.05), (
        f"Expected full >=360 deg CW rim pass in reverse mode, got {math.degrees(rim_rev_sweep):.1f} deg"
    )
    max_stock_out_rev = float(np.max(res_out_rev.stock_after[grid.blank_mask]))
    assert max_stock_out_rev <= z_face_target + 0.005


def test_face_top_rim_mode_ui_controls_and_syntax():
    """
    Verify:
      1. `static/app.js` renders and wires `.op-face-rim-mode` and `.op-face-rim-stepover`
         and enables Radial Order on `face_top`.
      2. `node --input-type=module --check` exits 0 on `static/app.js`.
    """
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    for token in (
        'class="op-face-rim-mode"',
        'class="op-face-rim-stepover"',
        'querySelector(".op-face-rim-mode")',
        'querySelector(".op-face-rim-stepover")',
        'value="single_ring"',
        'value="fine_stepover"',
        'value="standard"',
        'strategy === "face_top"',
        "face_rim_mode",
        "face_rim_stepover",
    ):
        assert token in app_js, f"Missing expected FACE_TOP rim-mode UI token in static/app.js: {token}"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"


def test_export_coincam_tags_option_size_delta_and_nc_import_stream_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Verify:
      1. `PostProcessorConfig.include_coincam_tags` defaults to True (user addendum #380/#382)
         and is toggleable to False with exact UTF-8 `tag_bytes_delta`, `bytes_with_tags`,
         and `bytes_without_tags`.
      2. `;@COINCAM|OP|` and `;@COINCAM|ROLE|` appear ONLY when `include_coincam_tags=True`.
      3. `POST /api/import-nc-stream` on an isolated `WorkspaceSession(cache_dir=tmp_path)`
         streams `init`, N `op` events (with `paths`, `stock_after_b64`, `rest_thickness_b64`),
         and `done`, populates `SESSION.cached_results[side]` and `SESSION.cam_cache[side].steps`,
         and accurately reverses `zero_at_post_facing_rim=True` Z=0 shift in re-simulated stock.
      4. Baked TPS warp `.nc` produces a warning on import.
    """
    assert PostProcessorConfig().include_coincam_tags is True

    blank = BlankSetup(
        diameter=12.0,
        thickness=2.0,
        grid_resolution=0.08,
        safe_z=3.0,
    )
    side_setup = SideReliefSetup(
        relief_depth=0.45,
        face_depth=0.25,
        border_width=0.6,
        rim_height_mode="flush",
    )
    t_flat = ToolDefinition(
        id="t_flat_nc",
        name="3.175mm Flat",
        tool_number=1,
        tool_type=ToolType.FLAT,
        category=ToolCategory.END_MILL,
        diameter=3.175,
        flute_length=12.0,
    )
    t_ball = ToolDefinition(
        id="t_ball_nc",
        name="1.0mm Ball",
        tool_number=2,
        tool_type=ToolType.BALL,
        category=ToolCategory.BALL_NOSE,
        diameter=1.0,
        flute_length=6.0,
    )
    op_face = OperationParams(
        id="op_face_nc",
        name="Face Top",
        tool_id=t_flat.id,
        strategy=StrategyType.FACE_TOP,
        stepover=1.5,
        max_stepdown=0.25,
        feed_xy=600.0,
        feed_z=150.0,
        rpm=12000,
    )
    op_finish = OperationParams(
        id="op_finish_nc",
        name="Spiral Finish",
        tool_id=t_ball.id,
        strategy=StrategyType.SPIRAL_FINISH,
        stepover=0.35,
        max_stepdown=0.5,
        feed_xy=450.0,
        feed_z=120.0,
        rpm=16000,
    )
    proj = CoinProject(
        name="NcImportRoundtrip",
        blank=blank,
        obverse=side_setup,
        reverse=side_setup.model_copy(deep=True),
        tools=[t_flat, t_ball],
        operations_obverse=[op_face, op_finish],
        operations_reverse=[],
        post=PostProcessorConfig(
            tool_change_mode="m6_combined",
            include_thumbnail=False,
        ),
    )

    export_session = WorkspaceSession(cache_dir=tmp_path / "export_cache")
    export_session.project = proj.model_copy(deep=True)
    monkeypatch.setattr(server_mod, "SESSION", export_session)

    client = TestClient(app)

    # Generate toolpaths once on the synthetic side
    gen_resp = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": True},
    )
    assert gen_resp.status_code == 200, gen_resp.text

    # Export WITHOUT tags vs WITH tags
    r_no_tags = client.post(
        "/api/export-gcode",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "only_cached": True,
            "include_coincam_tags": False,
        },
    )
    assert r_no_tags.status_code == 200, r_no_tags.text
    d_no = r_no_tags.json()

    r_with_tags = client.post(
        "/api/export-gcode",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "only_cached": True,
            "include_coincam_tags": True,
        },
    )
    assert r_with_tags.status_code == 200, r_with_tags.text
    d_yes = r_with_tags.json()

    assert d_no["include_coincam_tags"] is False
    assert d_yes["include_coincam_tags"] is True

    nc_no = d_no["files"][0]["content"]
    nc_yes = d_yes["files"][0]["content"]
    utf8_no = len(nc_no.encode("utf-8"))
    utf8_yes = len(nc_yes.encode("utf-8"))

    assert d_no["tag_bytes_delta"] > 0
    assert d_no["tag_bytes_delta"] == d_yes["tag_bytes_delta"]
    assert d_no["bytes_without_tags"] == utf8_no
    assert d_no["bytes_with_tags"] == utf8_yes
    assert d_yes["bytes_without_tags"] == utf8_no
    assert d_yes["bytes_with_tags"] == utf8_yes
    assert utf8_yes - utf8_no == d_yes["tag_bytes_delta"]

    assert ";@COINCAM|OP|" not in nc_no
    assert ";@COINCAM|ROLE|" not in nc_no
    assert ";@COINCAM|OP|" in nc_yes
    assert ";@COINCAM|ROLE|" in nc_yes

    # Export WITH tags + zero_at_post_facing_rim=True
    r_rim = client.post(
        "/api/export-gcode",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "only_cached": True,
            "include_coincam_tags": True,
            "zero_at_post_facing_rim": True,
        },
    )
    assert r_rim.status_code == 200, r_rim.text
    nc_rim = r_rim.json()["files"][0]["content"]
    assert "Post-Facing Rim Top (Z=0 shifted +0.2500mm" in nc_rim

    def _import_and_parse_ndjson(nc_content: str, fname: str, cache_subdir: str):
        imp_session = WorkspaceSession(cache_dir=tmp_path / cache_subdir)
        imp_session.project = proj.model_copy(deep=True)
        monkeypatch.setattr(server_mod, "SESSION", imp_session)
        resp = client.post(
            "/api/import-nc-stream",
            files={"file": (fname, nc_content.encode("utf-8"), "text/plain")},
            data={"side": "obverse"},
        )
        assert resp.status_code == 200, resp.text
        events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        return imp_session, events

    # 1) Round-trip standard tagged .nc
    sess_std, evts_std = _import_and_parse_ndjson(nc_yes, "roundtrip_std.nc", "import_std")
    assert evts_std[0]["event"] == "init"
    op_evts_std = [e for e in evts_std if e["event"] == "op"]
    assert len(op_evts_std) == 2
    assert evts_std[-1]["event"] == "done"
    for oe in op_evts_std:
        op_payload = oe["operation"]
        assert "paths" in op_payload and isinstance(op_payload["paths"], dict)
        assert op_payload["stock_after_b64"]
        assert op_payload["rest_thickness_b64"]

    assert len(sess_std.cached_results["obverse"]) == 2
    assert len(sess_std.cam_cache["obverse"].steps) == 2

    # 2) Round-trip rim-shifted (zero_at_post_facing_rim=True) tagged .nc
    sess_rim, evts_rim = _import_and_parse_ndjson(nc_rim, "roundtrip_rim.nc", "import_rim")
    assert evts_rim[0]["event"] == "init"
    assert evts_rim[0]["z_shift_mm"] == pytest.approx(0.25, abs=1e-4)
    op_evts_rim = [e for e in evts_rim if e["event"] == "op"]
    assert len(op_evts_rim) == 2
    assert evts_rim[-1]["event"] == "done"
    assert len(sess_rim.cached_results["obverse"]) == 2
    assert len(sess_rim.cam_cache["obverse"].steps) == 2

    # Re-simulated stock_after matches cut depth and reversed rim Z=0 shift
    grid = sess_rim.cam_cache["obverse"].fine_grid
    assert grid is not None
    face_stock_rim = sess_rim.cached_results["obverse"][0].stock_after
    face_stock_std = sess_std.cached_results["obverse"][0].stock_after
    fin_stock_rim = sess_rim.cached_results["obverse"][1].stock_after
    fin_stock_std = sess_std.cached_results["obverse"][1].stock_after

    assert float(np.median(face_stock_rim[grid.blank_mask])) == pytest.approx(-0.25, abs=0.01)
    assert float(np.max(np.abs(face_stock_rim[grid.blank_mask] - face_stock_std[grid.blank_mask]))) < 0.01
    assert float(np.max(np.abs(fin_stock_rim[grid.blank_mask] - fin_stock_std[grid.blank_mask]))) < 0.01
    assert float(np.min(fin_stock_rim[grid.cut_mask])) < -0.35

    # 3) Baked TPS warp .nc produces a warning on import
    proj_warp = proj.model_copy(deep=True)
    proj_warp.autolevel = AutoLevelConfig(
        mode=AutoLevelMode.OFFLINE_CIRCULAR,
        z_probe_enabled=False,
        measurements_obverse=[
            ProbePointMeasurement(x=-4.0, y=0.0, z=0.02),
            ProbePointMeasurement(x=4.0, y=0.0, z=-0.02),
            ProbePointMeasurement(x=0.0, y=-4.0, z=0.01),
            ProbePointMeasurement(x=0.0, y=4.0, z=-0.01),
        ],
    )
    monkeypatch.setattr(server_mod, "SESSION", export_session)
    r_warp = client.post(
        "/api/export-gcode",
        json={
            "project": proj_warp.model_dump(mode="json"),
            "side": "obverse",
            "only_cached": True,
            "include_coincam_tags": True,
        },
    )
    assert r_warp.status_code == 200, r_warp.text
    nc_warp = r_warp.json()["files"][0]["content"]
    assert "CoinCAM 3D Circular Surface Warp" in nc_warp

    _, evts_warp = _import_and_parse_ndjson(nc_warp, "roundtrip_warp.nc", "import_warp")
    assert evts_warp[0]["event"] == "init"
    assert evts_warp[0]["has_baked_tps_warp"] is True
    assert any("warp" in w.lower() or "tps" in w.lower() for w in evts_warp[0]["warnings"])
    assert any("warp" in w.lower() or "tps" in w.lower() for w in evts_warp[-1]["warnings"])


def test_coincam_tags_and_nc_import_ui_controls_and_syntax():
    """
    Verify:
      1. `static/index.html` exposes `#modalIncludeCoincamTags`, `#modalCoincamTagsDelta`,
         `#btnImportNc`, and `#ncImportInput`.
      2. `node --input-type=module --check` exits 0 on `static/app.js` and `static/backend.js`.
    """
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    index_html = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="modalIncludeCoincamTags"',
        'id="modalCoincamTagsDelta"',
        'id="btnImportNc"',
        'id="ncImportInput"',
    ):
        assert token in index_html, f"Missing expected UI control in static/index.html: {token}"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static JS modules"
    for rel_path in ("static/app.js", "static/backend.js"):
        src = (repo_root / rel_path).read_text(encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--input-type=module", "--check"],
            input=src,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"node syntax check failed for {rel_path}:\n{proc.stderr}"


def test_operation_cartesian_area_mask_clipping_and_cache_invalidation():
    """Verify Cartesian X/Y area mask clipping, untouched outside stock, and _compute_op_calc_sig invalidation."""
    op_default = OperationParams(id="mask_cart_def", name="mask_cart_def", tool_id="t1", strategy=StrategyType.SPIRAL_FINISH)
    assert op_default.area_mask_mode == "polar"
    assert op_default.area_mask_x_min is None
    assert op_default.area_mask_x_max is None
    assert op_default.area_mask_y_min is None
    assert op_default.area_mask_y_max is None

    blank = BlankSetup(diameter=10.0, thickness=2.0, rim_margin=0.0, grid_resolution=0.05)
    side_setup = SideReliefSetup(face_depth=0.0, top_offset=0.0, relief_depth=0.4, rim_width=0.5, add_coin_rim=False)
    grid = create_coin_grid(blank)

    target_z = np.zeros_like(grid.radius_map, dtype=np.float32)
    target_z[grid.cut_mask] = -0.4
    initial_stock = np.zeros_like(grid.radius_map, dtype=np.float32)

    tool = ToolDefinition(
        id="t_ball_cart",
        name="0.2mm Ball",
        tool_type=ToolType.TAPERED_BALL,
        diameter=0.2,
        tip_diameter=0.2,
        included_angle_deg=0.0,
        flute_length=2.0,
    )

    op_cart = OperationParams(
        id="op_cart_box",
        name="Spiral Cartesian Box",
        tool_id=tool.id,
        strategy=StrategyType.SPIRAL_FINISH,
        radial_direction="inside_out",
        stepover=0.15,
        max_stepdown=0.5,
        stock_to_leave_xy=0.0,
        stock_to_leave_z=0.0,
        smart_multi_depth=False,
        skip_finished_areas=False,
        area_mask_enabled=True,
        area_mask_mode="cartesian",
        area_mask_x_min=-1.0,
        area_mask_x_max=2.5,
        area_mask_y_min=0.5,
        area_mask_y_max=3.0,
    )
    res_cart = plan_operation(
        op=op_cart,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock.copy(),
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    cut_moves = [mv for mv in res_cart.moves if mv.kind in ("cut", "plunge")]
    assert len(cut_moves) > 20
    for mv in cut_moves:
        assert -1.01 <= mv.x <= 2.51, f"Cut/plunge X={mv.x:.4f} outside [-1.01, 2.51]"
        assert 0.49 <= mv.y <= 3.01, f"Cut/plunge Y={mv.y:.4f} outside [0.49, 3.01]"

    # Stock well outside the Cartesian box (with > tool radius clearance) must remain untouched
    xs_2d, ys_2d = np.meshgrid(grid.xs, grid.ys)
    outside_box = grid.cut_mask & ((xs_2d < -1.3) | (xs_2d > 2.8) | (ys_2d < 0.2) | (ys_2d > 3.3))
    assert np.any(outside_box)
    assert np.allclose(res_cart.stock_after[outside_box], initial_stock[outside_box], atol=1e-5), (
        "Stock outside Cartesian area mask box was unexpectedly modified"
    )
    # Stock well inside the box must be cut
    inside_box = grid.cut_mask & (xs_2d > -0.5) & (xs_2d < 2.0) & (ys_2d > 1.0) & (ys_2d < 2.5)
    assert np.any(inside_box)
    assert float(np.min(res_cart.stock_after[inside_box])) < -0.2

    # Cache signature invalidation when switching polar <-> cartesian or editing x_min
    sig_cart = server_mod._compute_op_calc_sig(op_cart, tool, blank)
    op_polar = op_cart.model_copy(update={"area_mask_mode": "polar"})
    sig_polar = server_mod._compute_op_calc_sig(op_polar, tool, blank)
    assert sig_cart != sig_polar, "_compute_op_calc_sig did not change when switching area_mask_mode"

    op_cart_shifted = op_cart.model_copy(update={"area_mask_x_min": -0.5})
    sig_shifted = server_mod._compute_op_calc_sig(op_cart_shifted, tool, blank)
    assert sig_cart != sig_shifted, "_compute_op_calc_sig did not change when editing area_mask_x_min"


def test_operation_area_mask_cartesian_and_drag_select_ui_syntax():
    """Verify Cartesian area mask controls, drag-select banner/handler, and static/app.js ES module syntax."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    index_html = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    assert 'id="areaSelectBanner"' in index_html, "Missing #areaSelectBanner in static/index.html"
    assert "areaSelectBanner" in app_js, "Missing areaSelectBanner reference in static/app.js"

    for token in (
        ".op-area-mode",
        ".op-area-drag-btn",
        ".op-area-x-min",
        ".op-area-x-max",
        ".op-area-y-min",
        ".op-area-y-max",
        "startAreaMaskDragSelect",
    ):
        assert token in app_js, f"Missing expected UI token in static/app.js: {token}"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"


def test_relief_tile_input_and_mirror_for_image_and_mesh():
    """Verify relief tile_input & tile_mirror for image depthmaps, 3D meshes, and env_sig invalidation."""
    from coincam.geometry import (
        _effective_inner_coin_diameter,
        create_coin_grid,
        mesh_to_normalized_relief,
        sample_image_relief_transformed,
    )
    from coincam.models import BlankSetup, CoinProject, SideReliefSetup
    import coincam.server as server_mod

    blank = BlankSetup(diameter=40.0, thickness=3.0, rim_margin=0.5, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    cut_mask = grid.cut_mask
    cut_count = int(np.count_nonzero(cut_mask))
    assert cut_count > 100

    # 1. Image depthmap with an asymmetric linear ramp in [0.2, 1.0]
    ih, iw = 32, 32
    u = np.linspace(0.2, 1.0, iw, dtype=np.float32)
    v = np.linspace(0.2, 1.0, ih, dtype=np.float32)
    img_norm = 0.7 * u[None, :] + 0.3 * v[:, None]

    base_setup = SideReliefSetup(
        source_type="heightmap",
        scale_pct=25.0,
        add_coin_rim=False,
        tile_input=False,
        tile_mirror=False,
    )
    tiled_setup = base_setup.model_copy(update={"tile_input": True, "tile_mirror": False})
    mirror_setup = base_setup.model_copy(update={"tile_input": True, "tile_mirror": True})

    rel_single = sample_image_relief_transformed(img_norm, grid, setup=base_setup)
    rel_tiled = sample_image_relief_transformed(img_norm, grid, setup=tiled_setup)
    rel_mirror = sample_image_relief_transformed(img_norm, grid, setup=mirror_setup)

    assert np.all(np.isfinite(rel_single))
    assert np.all(np.isfinite(rel_tiled))
    assert np.all(np.isfinite(rel_mirror))

    # Outer region of coin field must be 0.0 when tile_input=False
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    outer_ring = cut_mask & (np.hypot(xx, yy) > 12.0)
    assert np.any(outer_ring)
    assert float(np.max(rel_single[outer_ring])) == 0.0

    cov_single = 100.0 * float(np.count_nonzero(rel_single[cut_mask] > 1e-4)) / cut_count
    cov_tiled = 100.0 * float(np.count_nonzero(rel_tiled[cut_mask] > 1e-4)) / cut_count
    cov_mirror = 100.0 * float(np.count_nonzero(rel_mirror[cut_mask] > 1e-4)) / cut_count

    assert cov_single < 20.0, f"Expected low single-tile coverage, got {cov_single:.1f}%"
    assert cov_tiled > 95.0, f"Expected near-full tiled coverage, got {cov_tiled:.1f}%"
    assert cov_mirror > 95.0, f"Expected near-full mirrored coverage, got {cov_mirror:.1f}%"

    # Check symmetric mirrored transitions across tile boundary x = +span_w / 2
    span_w = _effective_inner_coin_diameter(grid, base_setup) * 0.25
    boundary_x = 0.5 * span_w
    mid_y_idx = int(np.argmin(np.abs(grid.ys)))
    left_idx = int(np.argmin(np.abs(grid.xs - (boundary_x - 0.5))))
    right_idx = int(np.argmin(np.abs(grid.xs - (boundary_x + 0.5))))

    # In mirrored mode, values equidistant across the tile boundary are symmetric (nearly equal)
    mirror_diff = abs(float(rel_mirror[mid_y_idx, left_idx]) - float(rel_mirror[mid_y_idx, right_idx]))
    # In non-mirrored periodic mode, there is a sharp wrap jump from high (~0.9) to low (~0.2)
    tiled_diff = abs(float(rel_tiled[mid_y_idx, left_idx]) - float(rel_tiled[mid_y_idx, right_idx]))
    assert mirror_diff < 0.12, f"Expected symmetric boundary in tile_mirror=True, got diff={mirror_diff:.4f}"
    assert tiled_diff > 0.35, f"Expected periodic wrap jump in tile_mirror=False, got diff={tiled_diff:.4f}"
    assert float(np.max(np.abs(rel_tiled - rel_mirror))) > 0.3

    # 2. 3D mesh (asymmetric sloped quad in [-1, 1]^2 with Z in [0.2, 1.0])
    tris = np.array(
        [
            [[-1.0, -1.0, 0.2], [1.0, -1.0, 1.0], [1.0, 1.0, 0.9]],
            [[-1.0, -1.0, 0.2], [1.0, 1.0, 0.9], [-1.0, 1.0, 0.4]],
        ],
        dtype=np.float32,
    )
    mesh_base = SideReliefSetup(
        source_type="mesh",
        scale_pct=25.0,
        add_coin_rim=False,
        tile_input=False,
        tile_mirror=False,
    )
    mesh_tiled = mesh_base.model_copy(update={"tile_input": True, "tile_mirror": False})
    mesh_mirror = mesh_base.model_copy(update={"tile_input": True, "tile_mirror": True})

    m_single = mesh_to_normalized_relief(tris, grid, setup=mesh_base)
    m_tiled = mesh_to_normalized_relief(tris, grid, setup=mesh_tiled)
    m_mirror = mesh_to_normalized_relief(tris, grid, setup=mesh_mirror)

    assert np.all(np.isfinite(m_single))
    assert np.all(np.isfinite(m_tiled))
    assert np.all(np.isfinite(m_mirror))

    m_cov_single = 100.0 * float(np.count_nonzero(m_single[cut_mask] > 1e-4)) / cut_count
    m_cov_tiled = 100.0 * float(np.count_nonzero(m_tiled[cut_mask] > 1e-4)) / cut_count
    m_cov_mirror = 100.0 * float(np.count_nonzero(m_mirror[cut_mask] > 1e-4)) / cut_count

    assert m_cov_single < 20.0, f"Expected low single-mesh coverage, got {m_cov_single:.1f}%"
    assert m_cov_tiled > 90.0, f"Expected near-full tiled mesh coverage, got {m_cov_tiled:.1f}%"
    assert m_cov_mirror > 90.0, f"Expected near-full mirrored mesh coverage, got {m_cov_mirror:.1f}%"
    assert float(np.max(np.abs(m_tiled - m_mirror))) > 0.2

    # 3. _compute_side_env_sig invalidation when toggling tile_input or tile_mirror
    proj_base = CoinProject(blank=blank, obverse=base_setup)
    proj_tiled = CoinProject(blank=blank, obverse=tiled_setup)
    proj_mirror = CoinProject(blank=blank, obverse=mirror_setup)

    sig_base = server_mod._compute_side_env_sig(proj_base, "obverse", {})
    sig_tiled = server_mod._compute_side_env_sig(proj_tiled, "obverse", {})
    sig_mirror = server_mod._compute_side_env_sig(proj_mirror, "obverse", {})

    assert sig_base != sig_tiled, "_compute_side_env_sig did not change when toggling tile_input"
    assert sig_tiled != sig_mirror, "_compute_side_env_sig did not change when toggling tile_mirror"
    assert sig_base != sig_mirror


def test_relief_tile_input_ui_controls_and_syntax():
    """Verify #tileInput, #tileMirror, #tileMirrorRow UI controls, JS bindings, and static/app.js syntax."""
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    index_html = (repo_root / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (repo_root / "static" / "app.js").read_text(encoding="utf-8")

    for html_token in ('id="tileInput"', 'id="tileMirror"', 'id="tileMirrorRow"'):
        assert html_token in index_html, f"Missing {html_token} in static/index.html"

    for js_token in ("tile_input", "tile_mirror", "tileInput", "tileMirror", "tileMirrorRow"):
        assert js_token in app_js, f"Missing {js_token} in static/app.js"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required to syntax-check static/app.js"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "--check"],
        input=app_js,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"node syntax check failed for static/app.js:\n{proc.stderr}"












# ---------------------------------------------------------------------------
# Function-based heightmaps (source_type == "function")
# ---------------------------------------------------------------------------


def _fn_setup(**kw) -> SideReliefSetup:
    base = dict(source_type="function", func_mode="simple", func_params=[], smoothing_sigma=0.0)
    base.update(kw)
    return SideReliefSetup(**base)


def test_function_range_detection_auto_unit_signed_fit_and_custom():
    from coincam.geometry import function_relief_result

    grid = create_coin_grid(BlankSetup(diameter=20.0, grid_resolution=0.1))

    res_unit = function_relief_result(grid, _fn_setup(func_code="0.5 + 0.5*cos(6*tau*r)"))
    assert res_unit.range_info.detected == "unit"
    assert (res_unit.range_info.lo, res_unit.range_info.hi) == (0.0, 1.0)

    res_signed = function_relief_result(grid, _fn_setup(func_code="sin(x*10)"))
    assert res_signed.range_info.detected == "signed"
    assert (res_signed.range_info.lo, res_signed.range_info.hi) == (-1.0, 1.0)
    assert res_signed.range_info.actual_min < -0.99 and res_signed.range_info.actual_max > 0.99

    res_fit = function_relief_result(grid, _fn_setup(func_code="x*5 + 2"))
    assert res_fit.range_info.detected == "fit"
    assert abs(res_fit.range_info.lo - (-3.0)) < 1e-6 and abs(res_fit.range_info.hi - 7.0) < 1e-6
    # Fit spans the full [0, 1] relief within r <= 1
    assert float(res_fit.norm.max()) > 0.99

    # Tolerance: values within 1e-7 of [0, 1] still classify as unit
    from coincam.function_relief import classify_range

    assert classify_range(-1e-7, 1.0 + 1e-7)[0] == "unit"
    assert classify_range(-0.5, 0.5)[0] == "signed"
    assert classify_range(-1.01, 0.5)[0] == "fit"

    # Custom range clamps: raw x*5+2 in [-3, 7], custom [0, 1] -> clamped to {0..1}
    # Phase-1 nit fix: `detected` always stores classify_range(vmin, vmax), `mode` stores applied mode.
    res_custom = function_relief_result(
        grid, _fn_setup(func_code="x*5 + 2", func_range_mode="custom", func_range_min=0.0, func_range_max=1.0)
    )
    assert res_custom.range_info.detected == "fit"
    assert res_custom.range_info.mode == "custom"
    vals = res_custom.norm[grid.cut_mask]
    assert float(vals.min()) == 0.0 and float(vals.max()) == 1.0
    assert float((vals == 1.0).mean()) > 0.3  # large clamped plateau

    # Manual override [0,1] on a signed function clamps negatives to 0
    res_forced = function_relief_result(grid, _fn_setup(func_code="sin(x*10)", func_range_mode="unit"))
    assert res_forced.range_info.detected == "signed"
    assert res_forced.range_info.mode == "unit"
    assert float((res_forced.norm[grid.cut_mask] == 0.0).mean()) > 0.3

    # NaN/Inf -> range minimum with a count
    res_nan = function_relief_result(grid, _fn_setup(func_code="r < 0.3 ? 0/0 : r"))
    assert res_nan.nan_count > 0 and res_nan.range_info.nan_count > 0
    centre_i, centre_j = grid.xy_to_ij(0.0, 0.0)
    assert float(res_nan.norm[centre_i, centre_j]) == 0.0
    assert np.isfinite(res_nan.norm).all()


def test_function_placement_matches_image_affine_and_tiling():
    from coincam import function_relief as fr
    from coincam.geometry import (
        _effective_inner_coin_diameter,
        function_relief_result,
        sample_image_relief_transformed,
    )

    grid = create_coin_grid(BlankSetup(diameter=24.0, grid_resolution=0.1))
    place = dict(scale_pct=55.0, offset_x=2.0, offset_y=-1.5, rotate_deg=30.0, aspect_ratio_x=1.4)

    # A horizontal gradient image (value = u) must match the function (x+1)/2 placed identically.
    iw = 513
    img = np.tile(np.linspace(0.0, 1.0, iw, dtype=np.float32)[None, :], (iw, 1))
    setup_img = SideReliefSetup(source_type="heightmap", **place)
    img_rel = sample_image_relief_transformed(img, grid, setup=setup_img)
    res = function_relief_result(grid, _fn_setup(func_code="(x + 1) * 0.5", func_range_mode="unit", **place))
    inside = (img_rel > 0.02) & (img_rel < 0.98)
    assert inside.sum() > 1000
    assert float(np.abs(res.norm[inside] - img_rel[inside]).max()) < 5e-3

    # Explicit affine: design point (1, 0) sits at offset + R*aspect along the rotated +X axis
    setup = _fn_setup(func_code="x", **place)
    base_diam = _effective_inner_coin_diameter(grid, setup)
    ctx = fr.make_context(setup, base_diam)
    R = 0.5 * base_diam * 0.55
    assert abs(ctx.R_mm - R) < 1e-9
    ang = math.radians(30.0)
    X = 2.0 + R * 1.4 * math.cos(ang)
    Y = -1.5 + R * 1.4 * math.sin(ang)
    env = fr.build_coords_env(np.array([X]), np.array([Y]), ctx.affine, ctx.R_mm, False, False, {})
    assert abs(float(env["x"][0]) - 1.0) < 1e-9 and abs(float(env["y"][0])) < 1e-9
    assert abs(float(env["r_mm"][0]) - math.hypot(X, Y)) < 1e-9

    # Tiling: periodic wrap repeats with period 2 in design x; mirror reflects alternate cells
    t_set = _fn_setup(func_code="x", scale_pct=20.0, tile_input=True)
    ctx_t = fr.make_context(t_set, base_diam)
    Rt = ctx_t.R_mm
    pts_x = np.array([0.3 * Rt, 0.3 * Rt + 2.0 * Rt, 0.3 * Rt - 2.0 * Rt])
    raw = fr.eval_raw_grid(ctx_t, pts_x, np.array([0.0]))
    assert np.allclose(raw[0], raw[0, 0], atol=1e-5)
    m_set = _fn_setup(func_code="x", scale_pct=20.0, tile_input=True, tile_mirror=True)
    ctx_m = fr.make_context(m_set, base_diam)
    raw_m = fr.eval_raw_grid(ctx_m, np.array([0.5 * Rt, 1.5 * Rt]), np.array([0.0]))
    assert abs(float(raw_m[0, 0]) - 0.5) < 1e-5 and abs(float(raw_m[0, 1]) - 0.5) < 1e-5
    env_t = fr.build_coords_env(np.array([2.5 * Rt]), np.array([0.0]), ctx_t.affine, Rt, True, False, {})
    assert float(env_t["tile_ix"][0]) == 1.0

    # Tiled function fills the whole face; untiled with small scale only the centre
    full = function_relief_result(grid, _fn_setup(func_code="0.5+0.5*cos(tau*x)*cos(tau*y)", scale_pct=20.0, tile_input=True))
    assert float((full.norm[grid.cut_mask] > 0.02).mean()) > 0.5


def test_function_supersample_and_bvh_fallback():
    from coincam.geometry import function_relief_result

    grid = create_coin_grid(BlankSetup(diameter=16.0, grid_resolution=0.2))
    a = function_relief_result(grid, _fn_setup(func_code="x", func_range_mode="signed", func_supersample=1))
    b = function_relief_result(grid, _fn_setup(func_code="x", func_range_mode="signed", func_supersample=4))
    # Linear function: supersampling the cell average equals the centre value
    assert float(np.abs(a.norm - b.norm)[grid.cut_mask].max()) < 1e-4
    c = function_relief_result(grid, _fn_setup(func_code="0.5+0.5*sin(40*x)", func_supersample=4))
    d = function_relief_result(grid, _fn_setup(func_code="0.5+0.5*sin(40*x)", func_supersample=1))
    assert float(np.abs(c.norm - d.norm)[grid.cut_mask].max()) > 1e-3

    proj = build_default_project()
    proj.blank.finish_surface_mode = "bvh_mesh"
    proj.obverse = _fn_setup(func_code="r")
    assert server_mod._build_coin_space_mesh_tris("obverse", proj, proj.obverse, grid) is None
    # CAM/preview relief path evaluates the function directly at whatever grid is requested
    for res_mm in (0.2, 0.07):
        g = create_coin_grid(BlankSetup(diameter=16.0, grid_resolution=res_mm))
        norm = server_mod.SESSION.get_norm_relief("obverse", g, project=proj)
        assert norm.shape == g.shape
        i, j = g.xy_to_ij(3.0, 0.0)
        R = 0.5 * (2.0 * (g.cut_radius - proj.obverse.rim_width)) * proj.obverse.scale_pct / 100.0
        assert abs(float(norm[i, j]) - math.hypot(float(g.xs[j]), float(g.ys[i])) / R) < 1e-4


def test_function_env_sig_invalidation_and_project_persistence():
    from coincam.models import FunctionParam
    from coincam.server import _compute_side_env_sig

    proj = build_default_project()
    proj.obverse = _fn_setup(func_code="0.5+0.5*cos(k*r)", func_params=[{"name": "k", "value": 4.0, "min": 0, "max": 9, "step": 1}])
    base = _compute_side_env_sig(proj, "obverse", {})
    seen = {base}
    for upd in (
        {"func_code": "0.5+0.5*cos(k*r*2)"},
        {"func_mode": "wgsl"},
        {"func_params": [FunctionParam(name="k", value=5.0, min=0, max=9, step=1)]},
        {"func_range_mode": "fit"},
        {"func_range_mode": "custom", "func_range_min": -2.0},
        {"func_supersample": 2},
    ):
        p2 = proj.model_copy(deep=True)
        p2.obverse = proj.obverse.model_copy(update=upd)
        sig = _compute_side_env_sig(p2, "obverse", {})
        assert sig not in seen, f"env sig did not change for {upd}"
        seen.add(sig)

    # JSON round-trip keeps every function field
    dumped = json.loads(proj.model_dump_json())
    back = CoinProject.model_validate(dumped)
    for k in ("source_type", "func_mode", "func_code", "func_params", "func_range_mode",
              "func_range_min", "func_range_max", "func_supersample"):
        assert getattr(back.obverse, k) == getattr(proj.obverse, k)

    # Defaults: sensible Simple rings expression with a parameter
    d = SideReliefSetup()
    assert d.func_mode == "simple" and "r" in d.func_code and d.func_params


def test_function_endpoints_check_convert_capabilities_preview():
    client = TestClient(app)
    caps = client.get("/api/function/capabilities").json()
    assert isinstance(caps["gpu"], bool) and "sin" in caps["prelude_names"] and "theta" in caps["coords_fields"]

    bad = client.post("/api/function/check", json={"mode": "simple", "code": "a = 1\nsin(a) + foo", "params": []}).json()
    assert bad["ok"] is False and bad["errors"][0]["line"] == 2 and bad["errors"][0]["col"] == 10
    good = client.post(
        "/api/function/check",
        json={"mode": "simple", "code": "r^2 * k", "params": [{"name": "k", "value": 1, "min": 0, "max": 2, "step": 0.1}]},
    ).json()
    assert good["ok"] is True and any("pow" in w for w in good["warnings"])

    conv = client.post(
        "/api/function/convert",
        json={"from_mode": "simple", "to_mode": "wgsl", "code": "r > 0.5 ? x^2 : y % 2", "params": []},
    ).json()
    assert conv["ok"] is True
    assert "fn height(c: Coords) -> f32" in conv["code"] and "pow(" in conv["code"] and "select(" in conv["code"]
    conv_g = client.post(
        "/api/function/convert", json={"from_mode": "simple", "to_mode": "glsl", "code": "2*r", "params": []}
    ).json()
    assert conv_g["ok"] and "float height(Coords c)" in conv_g["code"]
    # WGSL <-> GLSL via naga when Rust backend is available
    from coincam import function_relief as fr

    if fr.rust_has("func_convert"):
        w2g = client.post(
            "/api/function/convert",
            json={"from_mode": "wgsl", "to_mode": "glsl", "code": conv["code"], "params": []},
        ).json()
        assert w2g["ok"] and "height(" in w2g["code"] and w2g["warnings"]
        g2w = client.post(
            "/api/function/convert",
            json={"from_mode": "glsl", "to_mode": "wgsl", "code": conv_g["code"], "params": []},
        ).json()
        assert g2w["ok"] and "fn height(" in g2w["code"] and g2w["warnings"]
    back = client.post(
        "/api/function/convert",
        json={"from_mode": "wgsl", "to_mode": "simple", "code": "fn height(c: Coords) -> f32 {\n  return c.r * 2.0;\n}", "params": []},
    ).json()
    assert back["ok"] and back["code"].strip().replace(" ", "") in ("r*2", "r*2.0", "(r*2)", "(r*2.0)")
    multi = client.post(
        "/api/function/convert",
        json={"from_mode": "wgsl", "to_mode": "simple",
              "code": "fn height(c: Coords) -> f32 {\n  let a = c.r;\n  return a;\n}", "params": []},
    ).json()
    assert multi["ok"] is False and multi["error"]

    proj = build_default_project()
    proj.blank.grid_resolution = 0.1
    proj.obverse = _fn_setup(func_code="sin(x*8)")
    prev = client.post("/api/function/preview", json={"project": proj.model_dump(mode="json"), "side": "obverse", "size": 64}).json()
    assert prev["ok"] is True and prev["detected_range"] == "signed"
    assert prev["range_min"] == -1.0 and prev["range_max"] == 1.0
    assert -1.0 <= prev["actual_min"] < -0.9 and 0.9 < prev["actual_max"] <= 1.0
    assert prev["nan_count"] == 0 and prev["needs_client_raster"] is False
    png = Image.open(io.BytesIO(__import__("base64").b64decode(prev["thumbnail_png_b64"])))
    assert png.size == (prev["width"], prev["height"]) and png.mode == "L"

    err = client.post(
        "/api/function/preview",
        json={"project": proj.model_copy(update={"obverse": _fn_setup(func_code="sin(")}).model_dump(mode="json"), "side": "obverse"},
    ).json()
    assert err["ok"] is False and err["errors"]

    # Main relief preview uses the function directly
    r_prev = client.post("/api/preview-relief", json={"project": proj.model_dump(mode="json"), "side": "obverse"})
    assert r_prev.status_code == 200
    body = r_prev.json()
    assert body["active_coverage_pct"] > 30.0
    assert body["asset_status"]["obverse"]["source_type"] == "function"
    assert body["asset_status"]["obverse"]["loaded"] is True


def test_function_upload_raster_fallback_path(monkeypatch: pytest.MonkeyPatch):
    from coincam import function_relief as fr
    from coincam.server import _compute_side_env_sig

    # Force the "server has no GPU" path regardless of the machine
    monkeypatch.setattr(fr, "gpu_available", lambda: False)
    fr.clear_rasters()
    client = TestClient(app)

    code = "fn height(c: Coords) -> f32 {\n  return c.x;\n}\n"
    proj = build_default_project()
    proj.blank.grid_resolution = 0.1
    proj.obverse = _fn_setup(func_mode="wgsl", func_code=code)
    pj = proj.model_dump(mode="json")
    sig_before = _compute_side_env_sig(proj, "obverse", {})

    prev = client.post("/api/function/preview", json={"project": pj, "side": "obverse", "size": 48}).json()
    assert prev["needs_client_raster"] is True
    key = prev["raster_key"]
    assert key == fr.raster_key("wgsl", code, [])

    n = 256
    centres = (-1.0 + 2.0 * (np.arange(n) + 0.5) / n).astype(np.float32)
    raster = np.tile(centres[None, :], (n, 1)).astype("<f4")  # value = x, row 0 = y=-1
    bad = client.post(f"/api/function/upload-raster?key={key}&width={n}&height={n}", content=b"\0" * 16)
    assert bad.status_code == 400
    up = client.post(
        f"/api/function/upload-raster?key={key}&width={n}&height={n}",
        content=raster.tobytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert up.status_code == 200, up.text
    upj = up.json()
    assert upj["ok"] and upj["nan_count"] == 0 and abs(upj["actual_max"] - centres[-1]) < 1e-6

    prev2 = client.post("/api/function/preview", json={"project": pj, "side": "obverse", "size": 48}).json()
    assert prev2["needs_client_raster"] is False and prev2["backend"] == "raster"
    assert prev2["detected_range"] == "signed"
    assert _compute_side_env_sig(proj, "obverse", {}) != sig_before

    # Server bilinear sampling of the raster matches the analytic Simple function `x`
    from coincam.geometry import function_relief_result

    grid = create_coin_grid(BlankSetup(diameter=20.0, grid_resolution=0.1))
    place = dict(scale_pct=70.0, rotate_deg=15.0, offset_x=1.0)
    ras = function_relief_result(grid, _fn_setup(func_mode="wgsl", func_code=code, func_range_mode="signed", **place))
    ana = function_relief_result(grid, _fn_setup(func_code="x", func_range_mode="signed", **place))
    assert ras.backend == "raster"
    # Compare strictly inside the raster's [-1,1]^2 domain (outside = range minimum)
    inside = (ana.norm > 0.01) & (ana.norm < 0.99) & (ras.norm > 0.0)
    assert inside.sum() > 1000
    assert float(np.abs(ras.norm[inside] - ana.norm[inside]).max()) < 5e-3
    fr.clear_rasters()


def test_function_adaptive_tiles_cam():
    # adaptive_tiles finish mode works end-to-end on a function-based relief
    proj = build_default_project()
    proj.blank.diameter = 16.0
    proj.blank.grid_resolution = 0.2
    proj.blank.finish_surface_mode = "adaptive_tiles"
    proj.obverse = _fn_setup(func_code="0.5 + 0.5*cos(4*tau*r)")
    grid = create_coin_grid(proj.blank)
    norm = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj)
    target_z = build_target_surface_z(norm, grid, proj.obverse)
    tool = next(t for t in proj.tools if t.tool_type == ToolType.BALL)
    op = OperationParams(
        id="fn_fin",
        name="Fn Finish",
        strategy=StrategyType.RASTER_FINISH,
        tool_id=tool.id,
        stepover=0.5,
        feed_xy=600.0,
        feed_z=200.0,
        rpm=12000,
    )
    stock = np.zeros_like(target_z)
    res = plan_operation(op, tool, target_z, stock, grid, proj.blank)
    assert len(res.moves) > 10
    assert float(res.stock_after[grid.cut_mask].min()) < -0.1


def test_function_gpu_shader_if_available():
    from coincam import function_relief as fr
    from coincam.geometry import function_relief_result

    if not (fr.gpu_available() and fr.rust_has("func_eval_grid")):
        pytest.skip("No server GPU / Rust func_eval_grid available")

    grid = create_coin_grid(BlankSetup(diameter=16.0, grid_resolution=0.2))
    wgsl_code = "fn height(c: Coords) -> f32 {\n  return 0.5 + 0.5 * cos(P.rings * TAU * c.r);\n}\n"
    glsl_code = "float height(Coords c) {\n  return 0.5 + 0.5 * cos(P.rings * TAU * c.r);\n}\n"
    params = [{"name": "rings", "value": 4.0, "min": 1.0, "max": 20.0, "step": 1.0}]
    ref = function_relief_result(grid, _fn_setup(func_code="0.5 + 0.5*cos(rings*tau*r)", func_params=params))
    w_res = function_relief_result(grid, _fn_setup(func_mode="wgsl", func_code=wgsl_code, func_params=params))
    g_res = function_relief_result(grid, _fn_setup(func_mode="glsl", func_code=glsl_code, func_params=params))
    assert w_res.backend == "rust" and g_res.backend == "rust"
    assert float(np.abs(w_res.norm - ref.norm)[grid.cut_mask].max()) < 1e-3
    assert float(np.abs(g_res.norm - ref.norm)[grid.cut_mask].max()) < 1e-3


# ---------------------------------------------------------------------------
# Phase 2: Function Overlay tests
# ---------------------------------------------------------------------------


def test_overlay_blend_modes_add_max_subtract_multiply():
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter

    blank = BlankSetup(diameter=20.0, grid_resolution=0.2)
    grid = create_coin_grid(blank)
    cm = grid.cut_mask

    # Base relief: flat 0.5 everywhere inside cut_mask, plus a raised portrait peak (0.9) at center
    base = np.where(cm, 0.5, 0.0).astype(np.float32)
    peak_mask = cm & (grid.radius_map < 2.0)
    base[peak_mask] = 0.9

    # 1. "add" with signed range [-1, 1]: sin(x*8) has positive & negative lobes -> delta = (2*ov - 1)*w
    s_add_signed = SideReliefSetup(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="sin(x * 8)",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=0.2,
        func_overlay_range_mode="auto",
    )
    inner_d = _effective_inner_coin_diameter(grid, s_add_signed)
    out_signed = apply_function_overlay(base, grid, s_add_signed, blank, inner_d)
    flat_ring = cm & ~peak_mask
    assert float(out_signed[flat_ring].max()) > 0.68  # 0.5 + 0.2
    assert float(out_signed[flat_ring].min()) < 0.32  # 0.5 - 0.2

    # 2. "add" with unit range [0, 1]: always >= base (emboss only)
    s_add_unit = s_add_signed.model_copy(
        update={"func_overlay_code": "0.5 + 0.5 * sin(x * 8)", "func_overlay_range_mode": "unit"}
    )
    out_unit = apply_function_overlay(base, grid, s_add_unit, blank, inner_d)
    assert float((out_unit[flat_ring] - base[flat_ring]).min()) >= -1e-6
    assert float((out_unit[flat_ring] - base[flat_ring]).max()) > 0.18

    # 3. "max": preserves portrait peaks (0.9) while filling lower background (0.0 -> up to w=0.3)
    base_bg = np.where(peak_mask, 0.9, 0.0).astype(np.float32)
    s_max = SideReliefSetup(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="1.0",
        func_overlay_params=[],
        func_overlay_blend="max",
        func_overlay_depth_mm=0.3,
        func_overlay_range_mode="unit",
    )
    out_max = apply_function_overlay(base_bg, grid, s_max, blank, inner_d)
    assert np.allclose(out_max[peak_mask], 0.9, atol=1e-5)
    assert np.allclose(out_max[flat_ring], 0.3, atol=1e-5)

    # 4. "subtract": carves into base relief
    s_sub = s_max.model_copy(update={"func_overlay_blend": "subtract", "func_overlay_depth_mm": 0.2})
    out_sub = apply_function_overlay(base, grid, s_sub, blank, inner_d)
    assert np.allclose(out_sub[flat_ring], 0.3, atol=1e-5)
    assert np.allclose(out_sub[peak_mask], 0.7, atol=1e-5)

    # 5. "multiply": base * (1 + mask * (ov - 1) * clamp(w, 0, 1))
    # With ov=0.5 everywhere and w=0.6: factor = 1 + (0.5 - 1)*0.6 = 0.7 -> 0.5*0.7=0.35, 0.9*0.7=0.63
    s_mul = SideReliefSetup(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="0.5",
        func_overlay_params=[],
        func_overlay_blend="multiply",
        func_overlay_depth_mm=0.6,
        func_overlay_range_mode="unit",
    )
    out_mul = apply_function_overlay(base, grid, s_mul, blank, inner_d)
    assert np.allclose(out_mul[flat_ring], 0.35, atol=1e-5)
    assert np.allclose(out_mul[peak_mask], 0.63, atol=1e-5)


def test_overlay_field_only_smoothstep_and_clamp_vs_autofit():
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter

    blank = BlankSetup(diameter=20.0, grid_resolution=0.2)
    grid = create_coin_grid(blank)
    cm = grid.cut_mask

    # Three zones: field (0.02), transition midpoint (0.105), raised portrait (0.80)
    base = np.zeros(grid.shape, dtype=np.float32)
    z_field = cm & (grid.radius_map >= 5.0)
    z_mid = cm & (grid.radius_map >= 2.5) & (grid.radius_map < 5.0)
    z_peak = cm & (grid.radius_map < 2.5)
    base[z_field] = 0.02
    base[z_mid] = 0.105  # thresh=0.08, feather=0.05 -> t=0.5 -> smoothstep=0.5 -> mask=0.5
    base[z_peak] = 0.80

    setup = SideReliefSetup(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="1.0",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=0.2,
        func_overlay_range_mode="unit",
        func_overlay_field_only=True,
        func_overlay_field_threshold=0.08,
        func_overlay_field_feather=0.05,
    )
    inner_d = _effective_inner_coin_diameter(grid, setup)
    out = apply_function_overlay(base, grid, setup, blank, inner_d)
    assert np.allclose(out[z_field], 0.02 + 0.2, atol=1e-5)
    assert np.allclose(out[z_mid], 0.105 + 0.1, atol=1e-5)
    assert np.allclose(out[z_peak], 0.80, atol=1e-5)

    # Hard threshold when feather == 0
    setup_hard = setup.model_copy(update={"func_overlay_field_feather": 0.0})
    out_hard = apply_function_overlay(base, grid, setup_hard, blank, inner_d)
    assert np.allclose(out_hard[z_field], 0.22, atol=1e-5)
    assert np.allclose(out_hard[z_mid], 0.105, atol=1e-5)

    # Clamp vs Autofit: base=0.8 + ov=x*0.5 -> spans [0.3, 1.3] before fit
    base_hi = np.where(cm, 0.8, 0.0).astype(np.float32)
    s_clamp = SideReliefSetup(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="x",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=0.5,
        func_overlay_range_mode="signed",
        func_overlay_clamp_mode="clamp",
    )
    out_clamp = apply_function_overlay(base_hi, grid, s_clamp, blank, inner_d)
    assert float(out_clamp[cm].min()) > 0.2  # NOT rescaled to 0
    assert float((out_clamp[cm] == 1.0).mean()) > 0.2  # clipped plateau at 1.0

    s_fit = s_clamp.model_copy(update={"func_overlay_clamp_mode": "autofit"})
    out_fit = apply_function_overlay(base_hi, grid, s_fit, blank, inner_d)
    assert abs(float(out_fit[cm].min()) - 0.0) < 1e-5
    assert abs(float(out_fit[cm].max()) - 1.0) < 1e-5
    assert float((out_fit[cm] == 1.0).mean()) < 0.05  # smooth linear ramp, no clipped plateau


def test_overlay_independent_scaling_invert_z_and_bvh_fallback():
    blank = BlankSetup(diameter=20.0, grid_resolution=0.2, finish_surface_mode="bvh_mesh")
    grid = create_coin_grid(blank)
    proj = build_default_project()
    proj.blank = blank

    # Base has large offset & rotation, but overlay uses independent coin-centered affine!
    proj.obverse = SideReliefSetup(
        source_type="function",
        func_code="0.0",
        func_params=[],
        func_range_mode="unit",
        scale_pct=40.0,
        offset_x=4.0,
        offset_y=-3.0,
        rotate_deg=45.0,
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="r",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=1.0,
        func_overlay_range_mode="unit",
        func_overlay_scale_pct=100.0,
    )
    norm_100 = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj)
    # Coin center (0, 0) must have r=0 regardless of base offset_x=4, offset_y=-3!
    ci, cj = grid.xy_to_ij(0.0, 0.0)
    assert float(norm_100[ci, cj]) < 0.03

    # Scaling overlay to 50% doubles r at the same physical distance
    proj_50 = proj.model_copy(deep=True)
    proj_50.obverse.func_overlay_scale_pct = 50.0
    norm_50 = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj_50)
    pi, pj = grid.xy_to_ij(2.0, 0.0)
    assert abs(float(norm_50[pi, pj]) - 2.0 * float(norm_100[pi, pj])) < 1e-4

    # Base invert_z=True inverts base (0.0 -> 1.0) BEFORE overlay, and overlay is NOT inverted!
    # With base=0.0 -> inverted=1.0, subtract ov=1.0 with w=0.2 -> norm=0.8 everywhere inside cut_mask.
    proj_inv = proj.model_copy(deep=True)
    proj_inv.obverse.invert_z = True
    proj_inv.obverse.func_overlay_code = "1.0"
    proj_inv.obverse.func_overlay_blend = "subtract"
    proj_inv.obverse.func_overlay_depth_mm = 0.2
    norm_inv = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj_inv)
    assert np.allclose(norm_inv[grid.cut_mask], 0.8, atol=1e-5)
    # build_target_surface_z must NOT double-invert when func_overlay_enabled=True
    target_z = build_target_surface_z(norm_inv, grid, proj_inv.obverse)
    z_expected = -(proj_inv.obverse.face_depth + proj_inv.obverse.top_offset) - 0.2
    assert abs(float(target_z[ci, cj]) - z_expected) < 1e-4

    # bvh_mesh fallback: _build_coin_space_mesh_tris returns None whenever func_overlay_enabled is True
    proj_mesh = build_default_project()
    proj_mesh.blank.finish_surface_mode = "bvh_mesh"
    proj_mesh.obverse = SideReliefSetup(source_type="mesh", smoothing_sigma=0.0, func_overlay_enabled=True)
    assert server_mod._build_coin_space_mesh_tris("obverse", proj_mesh, proj_mesh.obverse, grid) is None


def test_overlay_env_sig_and_preview_endpoint(monkeypatch: pytest.MonkeyPatch):
    from coincam import function_relief as fr
    from coincam.models import FunctionParam
    from coincam.server import _compute_side_env_sig

    proj = build_default_project()
    proj.blank.grid_resolution = 0.15
    proj.obverse.func_overlay_enabled = True
    base_sig = _compute_side_env_sig(proj, "obverse", {})
    seen = {base_sig}
    for upd in (
        {"func_overlay_enabled": False},
        {"func_overlay_code": "sin(x * freq)"},
        {"func_overlay_params": [FunctionParam(name="freq", value=12.0, min=1.0, max=32.0, step=0.5)]},
        {"func_overlay_blend": "max"},
        {"func_overlay_depth_mm": 0.25},
        {"func_overlay_range_mode": "signed"},
        {"func_overlay_clamp_mode": "autofit"},
        {"func_overlay_field_only": True},
        {"func_overlay_field_threshold": 0.15},
        {"func_overlay_field_feather": 0.1},
        {"func_overlay_scale_pct": 60.0},
        {"func_overlay_tile_input": True},
        {"func_overlay_tile_mirror": True},
        {"func_overlay_supersample": 2},
    ):
        p2 = proj.model_copy(deep=True)
        p2.obverse = proj.obverse.model_copy(update=upd)
        sig = _compute_side_env_sig(p2, "obverse", {})
        assert sig not in seen, f"env_sig did not change for overlay update {upd}"
        seen.add(sig)

    # /api/function/preview with target="overlay"
    client = TestClient(app)
    proj.obverse.func_overlay_code = "sin(x * 8)"
    proj.obverse.func_overlay_params = []
    proj.obverse.invert_z = True  # must NOT invert overlay thumbnail
    resp = client.post(
        "/api/function/preview",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "size": 64, "target": "overlay"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True and body["target"] == "overlay"
    assert body["detected_range"] == "signed" and body["range_mode"] == "signed"
    assert body["range_min"] == -1.0 and body["range_max"] == 1.0
    assert body["needs_client_raster"] is False
    png = Image.open(io.BytesIO(__import__("base64").b64decode(body["thumbnail_png_b64"])))
    assert png.size == (body["width"], body["height"]) and png.mode == "L"

    # Shader overlay without server GPU -> needs_client_raster + env_sig invalidation on upload
    monkeypatch.setattr(fr, "gpu_available", lambda: False)
    fr.clear_rasters()
    wgsl_code = "fn height(c: Coords) -> f32 {\n  return 0.5 + 0.5 * c.x;\n}\n"
    proj_gpu = proj.model_copy(deep=True)
    proj_gpu.obverse.func_overlay_mode = "wgsl"
    proj_gpu.obverse.func_overlay_code = wgsl_code
    proj_gpu.obverse.func_overlay_params = []
    sig_no_ras = _compute_side_env_sig(proj_gpu, "obverse", {})
    prev_no = client.post(
        "/api/function/preview",
        json={"project": proj_gpu.model_dump(mode="json"), "side": "obverse", "size": 48, "target": "overlay"},
    ).json()
    assert prev_no["needs_client_raster"] is True
    assert prev_no["raster_key"] == fr.overlay_raster_key(proj_gpu.obverse)

    n = 256
    centres = (0.5 + 0.5 * (-1.0 + 2.0 * (np.arange(n) + 0.5) / n)).astype(np.float32)
    raster = np.tile(centres[None, :], (n, 1)).astype("<f4")
    up = client.post(
        f"/api/function/upload-raster?key={prev_no['raster_key']}&width={n}&height={n}",
        content=raster.tobytes(),
        headers={"Content-Type": "application/octet-stream"},
    )
    assert up.status_code == 200
    assert _compute_side_env_sig(proj_gpu, "obverse", {}) != sig_no_ras
    prev_yes = client.post(
        "/api/function/preview",
        json={"project": proj_gpu.model_dump(mode="json"), "side": "obverse", "size": 48, "target": "overlay"},
    ).json()
    assert prev_yes["needs_client_raster"] is False and prev_yes["backend"] == "raster"
    assert prev_yes["detected_range"] == "unit"
    fr.clear_rasters()


def test_overlay_texture_image_upload_scale_tile_invert_and_env_sig():
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter
    from coincam.server import _compute_side_env_sig

    client = TestClient(app)
    server_mod.SESSION.overlay_images.clear()
    try:
        # Create a 32x32 horizontal gradient PNG (left=0, right=255)
        grad = np.tile(np.linspace(0, 255, 32, dtype=np.uint8)[None, :], (32, 1))
        buf = io.BytesIO()
        Image.fromarray(grad, mode="L").save(buf, format="PNG")
        png_bytes = buf.getvalue()

        # Upload via POST /api/upload-overlay-image?side=obverse
        up = client.post(
            "/api/upload-overlay-image?side=obverse",
            files={"file": ("linen_tex.png", png_bytes, "image/png")},
        )
        assert up.status_code == 200
        body = up.json()
        assert body["ok"] is True
        assert body["side"] == "obverse"
        assert body["filename"] == "linen_tex.png"
        assert body["width"] == 32 and body["height"] == 32
        thumb = Image.open(io.BytesIO(__import__("base64").b64decode(body["thumbnail_png_b64"])))
        assert thumb.mode == "L" and thumb.size[0] > 0 and thumb.size[1] > 0
        assert server_mod.SESSION.project.obverse.func_overlay_source_type == "image"
        assert server_mod.SESSION.project.obverse.func_overlay_image_filename == "linen_tex.png"
        assert "obverse" in server_mod.SESSION.overlay_images

        # Verify env_sig changes with image upload, invert, and delete
        proj = build_default_project()
        proj.blank = BlankSetup(diameter=20.0, grid_resolution=0.25)
        proj.obverse = SideReliefSetup(
            source_type="function",
            func_code="0.0",
            func_params=[],
            func_range_mode="unit",
            offset_x=3.5,
            rotate_deg=35.0,
            relief_depth=1.0,
            func_overlay_enabled=True,
            func_overlay_source_type="image",
            func_overlay_image_filename="linen_tex.png",
            func_overlay_blend="add",
            func_overlay_depth_mm=1.0,
            func_overlay_scale_pct=100.0,
        )
        sig_img = _compute_side_env_sig(proj, "obverse", {}, server_mod.SESSION.overlay_images)
        proj_inv = proj.model_copy(deep=True)
        proj_inv.obverse.func_overlay_image_invert = True
        sig_inv = _compute_side_env_sig(proj_inv, "obverse", {}, server_mod.SESSION.overlay_images)
        sig_no_img = _compute_side_env_sig(proj, "obverse", {}, {})
        assert len({sig_img, sig_inv, sig_no_img}) == 3

        # Coin-centered horizontal gradient (independent of base offset/rotation): right > left
        grid = create_coin_grid(proj.blank)
        norm_img = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj)
        i0, j_left = grid.xy_to_ij(-4.0, 0.0)
        _, j_right = grid.xy_to_ij(4.0, 0.0)
        assert float(norm_img[i0, j_right]) > float(norm_img[i0, j_left]) + 0.35

        # Invert flips gradient: left > right
        norm_inv = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj_inv)
        assert float(norm_inv[i0, j_left]) > float(norm_inv[i0, j_right]) + 0.35
        assert abs(float(norm_img[i0, j_right]) + float(norm_inv[i0, j_right]) - 1.0) < 1e-4

        # Scaling to 40% without tiling -> outside tile is 0; with tiling -> repeats across coin
        proj_small = proj.model_copy(deep=True)
        proj_small.obverse.func_overlay_scale_pct = 40.0
        proj_small.obverse.func_overlay_tile_input = False
        norm_small = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj_small)
        _, j_far = grid.xy_to_ij(6.0, 0.0)
        assert float(norm_small[i0, j_far]) < 1e-4

        proj_tile = proj_small.model_copy(deep=True)
        proj_tile.obverse.func_overlay_tile_input = True
        norm_tile = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj_tile)
        assert float(norm_tile[i0, j_far]) > 0.1

        # Mirror tiling differs from standard tiling at adjacent tile positions
        proj_mirror = proj_tile.model_copy(deep=True)
        proj_mirror.obverse.func_overlay_tile_mirror = True
        norm_mirror = server_mod.SESSION.get_norm_relief("obverse", grid, project=proj_mirror)
        assert not np.allclose(norm_tile[grid.cut_mask], norm_mirror[grid.cut_mask])

        # DELETE /api/overlay-image clears stored image -> returns base_norm unchanged
        dl = client.delete("/api/overlay-image?side=obverse")
        assert dl.status_code == 200 and dl.json() == {"ok": True, "side": "obverse"}
        assert "obverse" not in server_mod.SESSION.overlay_images
        base = np.where(grid.cut_mask, 0.42, 0.0).astype(np.float32)
        inner_d = _effective_inner_coin_diameter(grid, proj.obverse)
        unchanged = apply_function_overlay(base, grid, proj.obverse, proj.blank, inner_d, overlay_image=None)
        assert np.allclose(unchanged, base, atol=1e-6)
    finally:
        server_mod.SESSION.overlay_images.clear()


def test_overlay_mask_mode_model_only_vs_field_only():
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter
    from coincam.server import _compute_side_env_sig

    blank = BlankSetup(diameter=20.0, grid_resolution=0.2)
    grid = create_coin_grid(blank)
    cm = grid.cut_mask

    base = np.zeros(grid.shape, dtype=np.float32)
    z_field = cm & (grid.radius_map >= 5.0)
    z_mid = cm & (grid.radius_map >= 2.5) & (grid.radius_map < 5.0)
    z_peak = cm & (grid.radius_map < 2.5)
    base[z_field] = 0.02
    base[z_mid] = 0.105  # thresh=0.08, feather=0.05 -> t=0.5 -> smoothstep=0.5
    base[z_peak] = 0.70

    common = dict(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="1.0",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=0.2,
        func_overlay_range_mode="unit",
        func_overlay_field_threshold=0.08,
        func_overlay_field_feather=0.05,
    )
    inner_d = _effective_inner_coin_diameter(grid, SideReliefSetup(**common))

    # model_only: flat field untouched, midpoint gets half, raised model gets full overlay
    s_model = SideReliefSetup(**common, func_overlay_mask_mode="model_only")
    out_model = apply_function_overlay(base, grid, s_model, blank, inner_d)
    assert np.allclose(out_model[z_field], 0.02, atol=1e-5)
    assert np.allclose(out_model[z_mid], 0.105 + 0.1, atol=1e-5)
    assert np.allclose(out_model[z_peak], 0.70 + 0.2, atol=1e-5)

    # Hard threshold (feather=0) in model_only: base > thresh gets 1.0, base <= thresh gets 0.0
    s_model_hard = s_model.model_copy(update={"func_overlay_field_feather": 0.0})
    out_model_hard = apply_function_overlay(base, grid, s_model_hard, blank, inner_d)
    assert np.allclose(out_model_hard[z_field], 0.02, atol=1e-5)
    assert np.allclose(out_model_hard[z_mid], 0.105 + 0.2, atol=1e-5)
    assert np.allclose(out_model_hard[z_peak], 0.70 + 0.2, atol=1e-5)

    # field_only via new field: flat field gets full, raised model untouched
    s_field = SideReliefSetup(**common, func_overlay_mask_mode="field_only")
    out_field = apply_function_overlay(base, grid, s_field, blank, inner_d)
    assert np.allclose(out_field[z_field], 0.02 + 0.2, atol=1e-5)
    assert np.allclose(out_field[z_mid], 0.105 + 0.1, atol=1e-5)
    assert np.allclose(out_field[z_peak], 0.70, atol=1e-5)

    # env_sig differentiates all / field_only / model_only
    p = build_default_project()
    p.obverse = s_model
    sig_m = _compute_side_env_sig(p, "obverse", {})
    p.obverse = s_field
    sig_f = _compute_side_env_sig(p, "obverse", {})
    p.obverse = s_model.model_copy(update={"func_overlay_mask_mode": "all"})
    sig_a = _compute_side_env_sig(p, "obverse", {})
    assert len({sig_m, sig_f, sig_a}) == 3


def test_overlay_z_and_z_mm_expressions_and_preview():
    from coincam import function_relief as fr
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter

    blank = BlankSetup(diameter=20.0, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    cm = grid.cut_mask

    # Stepped base relief: 0.2 on outer ring, 0.8 on inner disk, relief_depth=2.0 mm
    base = np.zeros(grid.shape, dtype=np.float32)
    outer = cm & (grid.radius_map >= 4.0)
    inner = cm & (grid.radius_map < 4.0)
    base[outer] = 0.2
    base[inner] = 0.8

    # Simple CPU: overlay = z (unit range), add depth 0.5mm on relief_depth=2.0mm -> w=0.25
    # outer: 0.2 + 0.25*0.2 = 0.25 ; inner: 0.8 + 0.25*0.8 = 1.0
    s_z = SideReliefSetup(
        relief_depth=2.0,
        func_overlay_enabled=True,
        func_overlay_code="z",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=0.5,
        func_overlay_range_mode="unit",
    )
    inner_d = _effective_inner_coin_diameter(grid, s_z)
    out_z = apply_function_overlay(base, grid, s_z, blank, inner_d)
    assert np.allclose(out_z[outer], 0.25, atol=1e-4)
    assert np.allclose(out_z[inner], 1.0, atol=1e-4)

    # Simple CPU: z_mm = z * relief_depth (0.4mm outer, 1.6mm inner); custom range [0, 2.0] -> [0.2, 0.8]
    s_zmm = s_z.model_copy(
        update={
            "func_overlay_code": "z_mm",
            "func_overlay_range_mode": "custom",
            "func_overlay_range_min": 0.0,
            "func_overlay_range_max": 2.0,
        }
    )
    out_zmm = apply_function_overlay(base, grid, s_zmm, blank, inner_d)
    assert np.allclose(out_zmm[outer], 0.25, atol=1e-4)
    assert np.allclose(out_zmm[inner], 1.0, atol=1e-4)

    # Capabilities endpoint exposes z & z_mm
    client = TestClient(app)
    caps = client.get("/api/function/capabilities").json()
    assert "z" in caps["coords_fields"] and "z_mm" in caps["coords_fields"]
    simple_names = {e["name"] for e in caps["prelude"]["simple"]}
    assert "z" in simple_names and "z_mm" in simple_names

    # /api/function/preview with target="overlay" uses base_norm so z_mm range badge matches relief_depth!
    proj = build_default_project()
    proj.blank = blank
    proj.obverse = SideReliefSetup(
        source_type="function",
        func_code="1.0 - r",
        func_params=[],
        func_range_mode="unit",
        relief_depth=2.5,
        func_overlay_enabled=True,
        func_overlay_code="z_mm",
        func_overlay_params=[],
        func_overlay_range_mode="auto",
    )
    resp = client.post(
        "/api/function/preview",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "size": 48, "target": "overlay"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["detected_range"] == "fit"
    assert body["actual_max"] is not None and body["actual_max"] > 2.0
    assert body["actual_min"] is not None and body["actual_min"] < 0.5

    # GPU WGSL test when Rust base_z + GPU are available
    if fr.gpu_available() and fr._rust_supports_base_z():
        s_wgsl = s_z.model_copy(
            update={
                "func_overlay_mode": "wgsl",
                "func_overlay_code": "fn height(c: Coords) -> f32 {\n    return c.z_mm * 0.5;\n}\n",
            }
        )
        out_wgsl = apply_function_overlay(base, grid, s_wgsl, blank, inner_d)
        assert np.allclose(out_wgsl[outer], 0.25, atol=1e-3)
        assert np.allclose(out_wgsl[inner], 1.0, atol=1e-3)


def test_overlay_stack_field_and_model_separation():
    """2 stacked layers (field_only + model_only) cleanly separate against orig_base without bleed."""
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter, build_target_surface_z
    from coincam.models import OverlayLayer

    blank = BlankSetup(diameter=20.0, grid_resolution=0.2)
    grid = create_coin_grid(blank)
    # Flat field (r > 4mm) at 0.0, raised model (r <= 4mm) at 0.5
    base = np.where(grid.cut_mask & (grid.radius_map <= 4.0), 0.5, 0.0).astype(np.float32)

    # Layer 1 raises flat field by +0.30 (well above field_threshold=0.08!).
    # Layer 2 is model_only (+0.20) — must NOT bleed onto the field even though layer 1 raised field to 0.30!
    layer_bg = OverlayLayer(
        id="ov_bg",
        name="Field Pattern",
        enabled=True,
        source_type="function",
        code="1.0",
        params=[],
        blend="add",
        depth_mm=0.30,
        range_mode="unit",
        mask_mode="field_only",
        field_threshold=0.08,
        field_feather=0.0,
    )
    layer_model = OverlayLayer(
        id="ov_model",
        name="Model Texture",
        enabled=True,
        source_type="function",
        code="1.0",
        params=[],
        blend="add",
        depth_mm=0.20,
        range_mode="unit",
        mask_mode="model_only",
        field_threshold=0.08,
        field_feather=0.0,
    )
    setup = SideReliefSetup(
        relief_depth=1.0,
        func_overlays=[layer_bg, layer_model],
    )
    assert setup.has_active_overlays() is True
    assert [l.id for l in setup.effective_overlay_layers()] == ["ov_bg", "ov_model"]

    inner_d = _effective_inner_coin_diameter(grid, setup)
    out = apply_function_overlay(base, grid, setup, blank, inner_d)

    field_sel = grid.cut_mask & (grid.radius_map > 4.5)
    model_sel = grid.cut_mask & (grid.radius_map < 3.5)
    assert np.allclose(out[field_sel], 0.30, atol=1e-4), "Layer 2 bled into field_only region!"
    assert np.allclose(out[model_sel], 0.70, atol=1e-4), "Layer 1 bled into model_only region!"

    # build_target_surface_z respects has_active_overlays() so invert_z is not applied twice
    setup_inv = setup.model_copy(update={"invert_z": True, "smoothing_sigma": 0.0, "add_coin_rim": False})
    z_inv = build_target_surface_z(out, grid, setup_inv)
    setup_noinv = setup.model_copy(update={"invert_z": False, "smoothing_sigma": 0.0, "add_coin_rim": False})
    z_noinv = build_target_surface_z(out, grid, setup_noinv)
    assert np.allclose(z_inv[grid.cut_mask], z_noinv[grid.cut_mask], atol=1e-5)


def test_overlay_stack_mixed_image_and_function_endpoints():
    """Mixed image + function stack with per-layer upload/delete endpoints and invert footprint parity."""
    import io
    from PIL import Image
    from fastapi.testclient import TestClient
    import coincam.server as server_mod
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter
    from coincam.models import OverlayLayer
    from coincam.server import _compute_side_env_sig, app, build_default_project

    client = TestClient(app)
    orig_proj = server_mod.SESSION.project.model_copy(deep=True)
    server_mod.SESSION.overlay_images.clear()
    try:
        # Prepare a 32x32 uniform mid-gray (0.0 on left, 1.0 on right) PNG
        grad = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
        buf = io.BytesIO()
        Image.fromarray(grad, mode="L").save(buf, format="PNG")
        png_bytes = buf.getvalue()

        layer_img = OverlayLayer(
            id="ov_img",
            name="Image Layer",
            enabled=True,
            source_type="image",
            blend="add",
            depth_mm=0.40,
            mask_mode="field_only",
            field_threshold=0.08,
            field_feather=0.0,
            scale_pct=40.0,
            tile_input=False,
            image_invert=True,
        )
        layer_fn = OverlayLayer(
            id="ov_fn",
            name="Func Layer",
            enabled=True,
            source_type="function",
            code="1.0",
            params=[],
            blend="add",
            depth_mm=0.25,
            range_mode="unit",
            mask_mode="model_only",
            field_threshold=0.08,
            field_feather=0.0,
        )
        proj = build_default_project()
        proj.blank = BlankSetup(diameter=20.0, grid_resolution=0.25)
        proj.obverse = SideReliefSetup(
            source_type="function",
            func_code="r < 0.25 ? 0.5 : 0.0",
            func_params=[],
            func_range_mode="unit",
            relief_depth=1.0,
            scale_pct=100.0,
            func_overlays=[layer_img, layer_fn],
        )
        server_mod.SESSION.project = proj.model_copy(deep=True)

        # Upload image specifically for layer_id=ov_img
        up = client.post(
            "/api/upload-overlay-image?side=obverse&layer_id=ov_img",
            files={"file": ("tex_layer.png", png_bytes, "image/png")},
        )
        assert up.status_code == 200
        body = up.json()
        assert body["ok"] is True
        assert body["layer_id"] == "ov_img"
        assert body["filename"] == "tex_layer.png"
        assert "obverse:ov_img" in server_mod.SESSION.overlay_images
        assert server_mod.SESSION.project.obverse.func_overlays[0].image_filename == "tex_layer.png"
        assert server_mod.SESSION.project.obverse.func_overlays[0].source_type == "image"

        # env_sig hashes per-layer image
        sig_with = _compute_side_env_sig(
            server_mod.SESSION.project, "obverse", {}, server_mod.SESSION.overlay_images
        )
        sig_without = _compute_side_env_sig(server_mod.SESSION.project, "obverse", {}, {})
        assert sig_with != sig_without

        # Verify image_invert=True with tile_input=False and scale_pct=40% ONLY inverts inside footprint!
        grid = create_coin_grid(proj.blank)
        norm = server_mod.SESSION.get_norm_relief("obverse", grid, project=server_mod.SESSION.project)
        i0, j_far = grid.xy_to_ij(6.5, 0.0)
        assert float(norm[i0, j_far]) < 1e-4, "Inverted non-tiled image leaked outside footprint!"
        # Inside center (model_only, r < 0.25) gets base 0.5 + fn layer 0.25 = 0.75
        i_c, j_c = grid.xy_to_ij(0.0, 0.0)
        assert abs(float(norm[i_c, j_c]) - 0.75) < 1e-3

        # Delete per-layer image
        dl = client.delete("/api/overlay-image?side=obverse&layer_id=ov_img")
        assert dl.status_code == 200
        assert dl.json() == {"ok": True, "side": "obverse", "layer_id": "ov_img"}
        assert "obverse:ov_img" not in server_mod.SESSION.overlay_images
        assert server_mod.SESSION.project.obverse.func_overlays[0].image_filename is None
    finally:
        server_mod.SESSION.overlay_images.clear()
        server_mod.SESSION.project = orig_proj


def test_overlay_stack_legacy_compat_and_preview_layer_id():
    """Legacy func_overlay_enabled auto-compat + POST /api/function/preview with target='overlay' & layer_id."""
    from fastapi.testclient import TestClient
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter
    from coincam.models import OverlayLayer
    from coincam.server import app, build_default_project

    blank = BlankSetup(diameter=20.0, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    base = np.where(grid.cut_mask, 0.2, 0.0).astype(np.float32)

    # 1. Legacy setup with empty func_overlays synthesizes id="legacy"
    legacy = SideReliefSetup(
        relief_depth=1.0,
        func_overlay_enabled=True,
        func_overlay_code="1.0",
        func_overlay_params=[],
        func_overlay_blend="add",
        func_overlay_depth_mm=0.3,
        func_overlay_range_mode="unit",
    )
    eff = legacy.effective_overlay_layers()
    assert len(eff) == 1 and eff[0].id == "legacy"
    assert legacy.has_active_overlays() is True
    out_legacy = apply_function_overlay(base, grid, legacy, blank, _effective_inner_coin_diameter(grid, legacy))
    assert np.allclose(out_legacy[grid.cut_mask], 0.5, atol=1e-4)

    # 2. When func_overlays is non-empty with all layers disabled, legacy flag does NOT activate
    disabled_stack = legacy.model_copy(
        update={"func_overlays": [OverlayLayer(id="ov_1", enabled=False, code="1.0", params=[])]}
    )
    assert disabled_stack.has_active_overlays() is False
    assert disabled_stack.effective_overlay_layers() == []

    # 3. POST /api/function/preview with target="overlay" and explicit layer_id
    client = TestClient(app)
    proj = build_default_project()
    proj.blank = blank
    proj.obverse = SideReliefSetup(
        source_type="function",
        func_code="1.0 - r",
        func_params=[],
        func_range_mode="unit",
        relief_depth=2.0,
        func_overlays=[
            OverlayLayer(id="ov_1", name="Layer 1", code="0.25", params=[], range_mode="auto"),
            OverlayLayer(id="ov_2", name="Layer 2", code="z_mm * 2.0", params=[], range_mode="auto"),
        ],
    )
    r1 = client.post(
        "/api/function/preview",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "size": 48,
            "target": "overlay",
            "layer_id": "ov_1",
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["ok"] is True
    assert b1["layer_id"] == "ov_1"
    assert abs(b1["actual_max"] - 0.25) < 1e-3

    r2 = client.post(
        "/api/function/preview",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "size": 48,
            "target": "overlay",
            "layer_id": "ov_2",
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["ok"] is True
    assert b2["layer_id"] == "ov_2"
    assert b2["detected_range"] == "fit"
    assert b2["actual_max"] is not None and b2["actual_max"] > 3.5


def test_overlay_offset_and_rotation():
    """OverlayLayer offset_x/offset_y/rotate_deg shift & rotate both Function and Image overlays and invalidate cache sig."""
    from fastapi.testclient import TestClient
    from coincam.function_relief import apply_function_overlay
    from coincam.geometry import _effective_inner_coin_diameter
    from coincam.models import OverlayLayer
    from coincam.server import _compute_side_env_sig, app, build_default_project

    blank = BlankSetup(diameter=20.0, rim_margin=0.5, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    base = np.zeros(grid.shape, dtype=np.float32)

    # 1. Function overlay: directional gradient `0.5 + 0.5 * x` (high at +x, low at -x)
    # With offset_x=+3.0, offset_y=+2.0, the design origin moves to (X=+3, Y=+2) where x=0 -> value=0.5
    # With rotate_deg=+90, +x axis rotates to +Y (top of coin), so (X=0, Y=+4) has x>0 (>0.7) while (X=+4, Y=0) has x=0 (~0.5)
    layer_fn_shift = OverlayLayer(
        id="fn_shift",
        source_type="function",
        code="clamp(0.5 + 0.5 * x, 0.0, 1.0)",
        params=[],
        range_mode="unit",
        blend="add",
        depth_mm=1.0,
        scale_pct=100.0,
        offset_x=3.0,
        offset_y=2.0,
        rotate_deg=0.0,
    )
    setup_fn_shift = SideReliefSetup(
        relief_depth=1.0,
        add_coin_rim=False,
        func_overlays=[layer_fn_shift],
    )
    inner_d = _effective_inner_coin_diameter(grid, setup_fn_shift)
    out_fn_shift = apply_function_overlay(base, grid, setup_fn_shift, blank, inner_d)
    # At shifted center (3, 2): x=0 -> 0.5; at (0, 2): x = -3/R < 0 -> < 0.4; at (6, 2): x = +3/R > 0 -> > 0.6
    i_c, j_c = grid.xy_to_ij(3.0, 2.0)
    i_l, j_l = grid.xy_to_ij(0.0, 2.0)
    i_r, j_r = grid.xy_to_ij(6.0, 2.0)
    assert abs(float(out_fn_shift[i_c, j_c]) - 0.5) < 0.03
    assert float(out_fn_shift[i_l, j_l]) < 0.40
    assert float(out_fn_shift[i_r, j_r]) > 0.60

    layer_fn_rot = layer_fn_shift.model_copy(update={"offset_x": 0.0, "offset_y": 0.0, "rotate_deg": 90.0})
    setup_fn_rot = setup_fn_shift.model_copy(update={"func_overlays": [layer_fn_rot]})
    out_fn_rot = apply_function_overlay(base, grid, setup_fn_rot, blank, inner_d)
    # Rotated +90 deg CCW: design +x maps to coin +Y
    i_top, j_top = grid.xy_to_ij(0.0, 5.0)
    i_bot, j_bot = grid.xy_to_ij(0.0, -5.0)
    i_right, j_right = grid.xy_to_ij(5.0, 0.0)
    assert float(out_fn_rot[i_top, j_top]) > 0.70
    assert float(out_fn_rot[i_bot, j_bot]) < 0.30
    assert abs(float(out_fn_rot[i_right, j_right]) - 0.5) < 0.03

    # 2. Image overlay: horizontal ramp from 0 (left) to 1 (right), scaled to 50%
    ramp = np.tile(np.linspace(0.0, 1.0, 64, dtype=np.float32), (64, 1))
    layer_img_shift = OverlayLayer(
        id="img_shift",
        source_type="image",
        blend="add",
        depth_mm=1.0,
        scale_pct=50.0,
        offset_x=3.0,
        offset_y=1.0,
        rotate_deg=0.0,
    )
    setup_img_shift = SideReliefSetup(
        relief_depth=1.0,
        add_coin_rim=False,
        func_overlays=[layer_img_shift],
    )
    out_img_shift = apply_function_overlay(
        base, grid, setup_img_shift, blank, inner_d, overlay_images={"img_shift": ramp}
    )
    # At shifted center (3, 1): ramp ~ 0.5; at (5.5, 1) (right half of shifted image): > 0.7; at (-5, 1) (outside): 0
    ic2, jc2 = grid.xy_to_ij(3.0, 1.0)
    ir2, jr2 = grid.xy_to_ij(5.5, 1.0)
    io2, jo2 = grid.xy_to_ij(-5.0, 1.0)
    assert abs(float(out_img_shift[ic2, jc2]) - 0.5) < 0.05
    assert float(out_img_shift[ir2, jr2]) > 0.70
    assert float(out_img_shift[io2, jo2]) < 1e-4

    layer_img_rot = layer_img_shift.model_copy(update={"offset_x": 0.0, "offset_y": 0.0, "rotate_deg": 90.0})
    setup_img_rot = setup_img_shift.model_copy(update={"func_overlays": [layer_img_rot]})
    out_img_rot = apply_function_overlay(
        base, grid, setup_img_rot, blank, inner_d, overlay_images={"img_shift": ramp}
    )
    # Rotated +90 deg CCW: bright right side of ramp moves to +Y (top)
    it2, jt2 = grid.xy_to_ij(0.0, 3.0)
    ib2, jb2 = grid.xy_to_ij(0.0, -3.0)
    assert float(out_img_rot[it2, jt2]) > 0.70
    assert float(out_img_rot[ib2, jb2]) < 0.30

    # 3. Legacy fields pass through effective_overlay_layers()
    legacy_xform = SideReliefSetup(
        func_overlay_enabled=True,
        func_overlay_offset_x=2.0,
        func_overlay_offset_y=-1.5,
        func_overlay_rotate_deg=45.0,
    )
    eff = legacy_xform.effective_overlay_layers()
    assert len(eff) == 1
    assert eff[0].offset_x == 2.0 and eff[0].offset_y == -1.5 and eff[0].rotate_deg == 45.0

    # 4. Cache invalidation via _compute_side_env_sig
    proj0 = build_default_project()
    proj0.blank = blank
    proj0.obverse = setup_fn_shift.model_copy(
        update={"func_overlays": [layer_fn_shift.model_copy(update={"offset_x": 0.0, "offset_y": 0.0, "rotate_deg": 0.0})]}
    )
    sig0 = _compute_side_env_sig(proj0, "obverse", {})
    proj_ox = proj0.model_copy(
        update={"obverse": proj0.obverse.model_copy(update={"func_overlays": [layer_fn_shift.model_copy(update={"offset_x": 2.0, "offset_y": 0.0, "rotate_deg": 0.0})]})}
    )
    proj_oy = proj0.model_copy(
        update={"obverse": proj0.obverse.model_copy(update={"func_overlays": [layer_fn_shift.model_copy(update={"offset_x": 0.0, "offset_y": -2.0, "rotate_deg": 0.0})]})}
    )
    proj_rot = proj0.model_copy(
        update={"obverse": proj0.obverse.model_copy(update={"func_overlays": [layer_fn_shift.model_copy(update={"offset_x": 0.0, "offset_y": 0.0, "rotate_deg": 30.0})]})}
    )
    assert _compute_side_env_sig(proj_ox, "obverse", {}) != sig0
    assert _compute_side_env_sig(proj_oy, "obverse", {}) != sig0
    assert _compute_side_env_sig(proj_rot, "obverse", {}) != sig0

    # 5. POST /api/function/preview (target="overlay") reflects offset/rotation
    client = TestClient(app)
    r_prev = client.post(
        "/api/function/preview",
        json={
            "project": proj_rot.model_dump(mode="json"),
            "side": "obverse",
            "size": 48,
            "target": "overlay",
            "layer_id": "fn_shift",
        },
    )
    assert r_prev.status_code == 200
    assert r_prev.json()["ok"] is True


# ---------------------------------------------------------------------------
# Phase 3: Parametric Toolpaths (`PARAMETRIC_CURVE`) tests
# ---------------------------------------------------------------------------


def _make_parametric_test_env(
    *,
    diameter: float = 40.0,
    rim_margin: float = 0.5,
    dx: float = 0.10,
    add_rim: bool = True,
    rim_width: float = 1.6,
    face_depth: float = 0.0,
):
    blank = BlankSetup(
        diameter=diameter,
        thickness=3.0,
        rim_margin=rim_margin,
        grid_resolution=dx,
        safe_z=5.0,
    )
    side_setup = SideReliefSetup(
        source_type="procedural",
        add_coin_rim=add_rim,
        rim_width=rim_width,
        face_depth=face_depth,
        top_offset=0.10,
        relief_depth=0.80,
    )
    grid = create_coin_grid(blank)
    target_z = np.full(grid.shape, -face_depth, dtype=np.float32)
    stock_z = np.full(grid.shape, -face_depth, dtype=np.float32)
    tool = ToolDefinition(
        id="t_vbit",
        name="0.2mm 30deg V-Bit",
        tool_number=5,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.20,
        included_angle_deg=30.0,
        flute_length=8.0,
    )
    return blank, side_setup, grid, target_z, stock_z, tool


def test_parametric_polar_and_cartesian_and_families():
    from coincam.parametric import compute_machinable_radius_mm, evaluate_parametric_curves

    blank, side_setup, grid, target_z, stock_z, tool = _make_parametric_test_env()
    r_mm = compute_machinable_radius_mm(grid, side_setup)
    assert math.isclose(r_mm, 0.5 * 40.0 - 0.5 - 1.6, abs_tol=1e-4)

    # Polar curve family N = 3 (3 concentric circles at r = 0.25, 0.5, 0.75)
    op_polar = OperationParams(
        id="op_par_polar",
        name="Polar Family",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_mode="simple",
        parametric_coord_mode="polar",
        parametric_units="normalized",
        parametric_expr_a="0.25 + 0.25 * k",
        parametric_expr_b="tau * t",
        parametric_expr_z="0.8",
        parametric_curve_count=3,
        parametric_chord_tol_mm=0.05,
        parametric_params=[],
    )
    ev = evaluate_parametric_curves(op_polar, r_mm, prefer_rust=False)
    assert not ev.errors
    assert len(ev.curves) == 3
    for k, c in enumerate(ev.curves):
        radii = np.hypot(c[:, 0], c[:, 1])
        expected_r = (0.25 + 0.25 * k) * r_mm
        assert np.allclose(radii, expected_r, atol=1e-3)

    res = plan_operation(
        op=op_polar,
        tool=tool,
        target_z=target_z,
        current_stock_z=stock_z,
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    assert res.stats.cut_distance_mm > 50.0
    # At least 3 safe_z retracts (between 3 separate curves + final retract)
    safe_rapids = [m for m in res.moves if m.kind == "rapid" and m.z >= blank.safe_z - 1e-3]
    assert len(safe_rapids) >= 4
    # Stock must be stamped
    assert float(res.stock_after.min()) < -0.05

    # Cartesian mode in mm units
    op_cart = OperationParams(
        id="op_par_cart",
        name="Cartesian Line",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_mode="simple",
        parametric_coord_mode="cartesian",
        parametric_units="mm",
        parametric_expr_a="-5.0 + 10.0 * t",
        parametric_expr_b="2.0 * sin(tau * t)",
        parametric_expr_z="1.0",
        parametric_params=[],
    )
    ev_c = evaluate_parametric_curves(op_cart, r_mm, prefer_rust=False)
    assert not ev_c.errors and len(ev_c.curves) == 1
    assert math.isclose(float(ev_c.curves[0][0, 0]), -5.0, abs_tol=1e-4)
    assert math.isclose(float(ev_c.curves[0][-1, 0]), 5.0, abs_tol=1e-4)

    # Syntax / unknown variable error returns structured field error
    op_err = op_cart.model_copy(update={"parametric_expr_b": "unknown_var * t"})
    ev_err = evaluate_parametric_curves(op_err, r_mm, prefer_rust=False)
    assert ev_err.errors and ev_err.errors[0]["field"] == "b"


def test_parametric_z_ref_blank_vs_relief_and_raw_mm():
    blank, side_setup, grid, _, _, tool = _make_parametric_test_env(face_depth=0.20)
    # Sloped relief: Z = -0.20 at x=-10, Z = -0.70 at x=+10
    target_z = (-0.45 - 0.025 * grid.xx).astype(np.float32)
    stock_z = target_z.copy()

    op_relief = OperationParams(
        id="op_par_relief",
        name="Draped Line",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_coord_mode="cartesian",
        parametric_units="mm",
        parametric_z_ref="relief",
        parametric_z_mode="depth_norm",
        parametric_max_depth_mm=0.08,
        parametric_expr_a="-10.0 + 20.0 * t",
        parametric_expr_b="0.0",
        parametric_expr_z="1.0",
        parametric_params=[],
    )
    res_rel = plan_operation(
        op=op_relief,
        tool=tool,
        target_z=target_z,
        current_stock_z=stock_z,
        grid=grid,
        blank=blank,
        face_depth=0.20,
        side_setup=side_setup,
    )
    cut_moves = [m for m in res_rel.moves if m.kind == "cut"]
    assert cut_moves
    left_pts = [m for m in cut_moves if m.x < -8.0]
    right_pts = [m for m in cut_moves if m.x > 8.0]
    assert left_pts and right_pts
    # Left end should be near -0.20 - 0.08 = -0.28; right end near -0.70 - 0.08 = -0.78
    assert max(m.z for m in left_pts) > min(m.z for m in right_pts) + 0.35

    # Blank Z ref ignores relief slope and cuts at -face_depth - 0.08 = -0.28 everywhere
    op_blank = op_relief.model_copy(update={"parametric_z_ref": "blank"})
    res_blk = plan_operation(
        op=op_blank,
        tool=tool,
        target_z=target_z,
        current_stock_z=np.full(grid.shape, -0.20, dtype=np.float32),
        grid=grid,
        blank=blank,
        face_depth=0.20,
        side_setup=side_setup,
    )
    blk_cuts = [m for m in res_blk.moves if m.kind == "cut"]
    assert blk_cuts
    assert abs(min(m.z for m in blk_cuts) - (-0.28)) < 0.01

    # Raw mm mode: z > 0 is a non-cutting gap, z <= 0 cuts directly
    op_raw = op_blank.model_copy(
        update={
            "parametric_z_mode": "raw_mm",
            "parametric_expr_z": "-0.05 if 0 else (t < 0.4 ? -0.06 : (t > 0.6 ? -0.06 : 0.2))",
        }
    )
    # Use valid ternary syntax
    op_raw = op_blank.model_copy(
        update={
            "parametric_z_mode": "raw_mm",
            "parametric_expr_z": "(t < 0.4 || t > 0.6) ? -0.06 : 0.2",
        }
    )
    res_raw = plan_operation(
        op=op_raw,
        tool=tool,
        target_z=target_z,
        current_stock_z=np.full(grid.shape, -0.20, dtype=np.float32),
        grid=grid,
        blank=blank,
        face_depth=0.20,
        side_setup=side_setup,
    )
    # Gap in [0.4, 0.6] splits into 2 cutting segments with a safe_z retract between them
    rapids_hi = [m for m in res_raw.moves if m.kind == "rapid" and m.z >= blank.safe_z - 1e-3]
    assert len(rapids_hi) >= 3


def test_parametric_multipass_stepdown_and_closed_loop_ramp():
    blank, side_setup, grid, target_z, stock_z, tool = _make_parametric_test_env()

    # Closed circle at r=6mm, total depth 0.30mm with max_stepdown=0.10mm -> 3 passes
    op_closed = OperationParams(
        id="op_par_closed",
        name="Deep Closed Loop",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_coord_mode="polar",
        parametric_units="mm",
        parametric_z_ref="blank",
        parametric_z_mode="depth_norm",
        parametric_max_depth_mm=0.30,
        parametric_expr_a="6.0",
        parametric_expr_b="tau * t",
        parametric_expr_z="1.0",
        parametric_chord_tol_mm=0.05,
        parametric_params=[],
    )
    res = plan_operation(
        op=op_closed,
        tool=tool,
        target_z=target_z,
        current_stock_z=stock_z,
        grid=grid,
        blank=blank,
        side_setup=side_setup,
    )
    assert res.stats.pre_relief_passes == 2  # 3 total passes -> 2 pre-relief + 1 finish
    # Closed loop stays down between passes: only 1 plunge total!
    plunges = [m for m in res.moves if m.kind == "plunge"]
    assert len(plunges) == 1
    # Final cut depth reaches -0.30mm
    cut_zs = [m.z for m in res.moves if m.kind == "cut"]
    assert min(cut_zs) <= -0.299
    # Stock stamped to ~ -0.30mm
    assert float(res.stock_after.min()) <= -0.29


def test_parametric_gap_retracts_and_boundary_area_mask_clipping():
    blank, side_setup, grid, target_z, stock_z, tool = _make_parametric_test_env()
    r_mm = 0.5 * 40.0 - 0.5 - 1.6  # 17.9 mm

    # Gap retract in depth_norm (sin wave goes <= 0 twice)
    op_gap = OperationParams(
        id="op_par_gap",
        name="Dashed Line",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_coord_mode="cartesian",
        parametric_units="mm",
        parametric_expr_a="-10.0 + 20.0 * t",
        parametric_expr_b="0.0",
        parametric_expr_z="sin(2.0 * tau * t)",
        parametric_params=[],
    )
    res_gap = plan_operation(
        op=op_gap, tool=tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    plunges = [m for m in res_gap.moves if m.kind == "plunge"]
    assert len(plunges) >= 2

    # Boundary clipping: line extending from x=-25 to +25 mm
    op_clip = OperationParams(
        id="op_par_clip",
        name="Clipped Line",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_coord_mode="cartesian",
        parametric_units="mm",
        parametric_expr_a="-25.0 + 50.0 * t",
        parametric_expr_b="0.0",
        parametric_expr_z="1.0",
        parametric_clip_boundary=True,
        parametric_params=[],
    )
    res_clip = plan_operation(
        op=op_clip, tool=tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    cut_xs = [abs(m.x) for m in res_clip.moves if m.kind == "cut"]
    assert cut_xs and max(cut_xs) <= r_mm + 0.02
    assert max(cut_xs) >= r_mm - 0.15  # exact crossing interpolation near R_mm

    # With clip_boundary=False, extends past R_mm up to blank_radius (20.0 mm)
    op_noclip = op_clip.model_copy(update={"parametric_clip_boundary": False})
    res_noclip = plan_operation(
        op=op_noclip, tool=tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    cut_xs_nc = [abs(m.x) for m in res_noclip.moves if m.kind == "cut"]
    assert max(cut_xs_nc) > r_mm + 1.0 and max(cut_xs_nc) <= 20.02

    # Area mask clipping (Cartesian x in [-4, 4])
    op_mask = op_clip.model_copy(
        update={
            "area_mask_enabled": True,
            "area_mask_mode": "cartesian",
            "area_mask_x_min": -4.0,
            "area_mask_x_max": 4.0,
        }
    )
    res_mask = plan_operation(
        op=op_mask, tool=tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    cut_xs_m = [abs(m.x) for m in res_mask.moves if m.kind == "cut"]
    assert cut_xs_m and max(cut_xs_m) <= 4.02


def test_parametric_radial_overload_detection_and_feed_throttling():
    blank, side_setup, grid, target_z, stock_z, _ = _make_parametric_test_env()
    # Wide flat endmill (1.5mm) with narrow stepover (0.3mm) -> full-slot cut triggers overload!
    flat_tool = ToolDefinition(
        id="t_flat_150",
        name="1.5mm Flat",
        tool_number=2,
        tool_type=ToolType.FLAT,
        diameter=1.5,
        flute_length=6.0,
    )
    op_thr = OperationParams(
        id="op_par_ov",
        name="Overload Throttle",
        tool_id=flat_tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.30,
        max_stepdown=0.10,
        feed_xy=400.0,
        feed_z=100.0,
        parametric_coord_mode="cartesian",
        parametric_units="mm",
        parametric_expr_a="-8.0 + 16.0 * t",
        parametric_expr_b="0.0",
        parametric_expr_z="1.0",
        parametric_radial_check_mode="throttle",
        parametric_params=[],
    )
    res_thr = plan_operation(
        op=op_thr, tool=flat_tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    assert res_thr.stats.overload_segments > 0
    assert res_thr.stats.max_engaged_mm > 0.30 * 1.05
    assert res_thr.stats.overload_pct > 0.0
    ov_moves = [m for m in res_thr.moves if m.kind == "cut" and m.role == "overload"]
    assert ov_moves
    # Feed throttled proportionally, floored at 25% of feed_xy (100.0)
    assert all(m.feed is not None and 99.0 <= m.feed < 400.0 for m in ov_moves)

    # Export G-code and verify throttled F-word is emitted
    proj = CoinProject(
        blank=blank,
        obverse=side_setup,
        tools=[flat_tool],
        operations_obverse=[op_thr],
    )
    files = export_side_gcode(proj, "obverse", [res_thr])
    assert files and "F100.0" in files[0].content

    # Warn mode: still detects overload & tags role, but keeps full feed_xy
    op_warn = op_thr.model_copy(update={"parametric_radial_check_mode": "warn"})
    res_warn = plan_operation(
        op=op_warn, tool=flat_tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    assert res_warn.stats.overload_segments > 0
    warn_ov = [m for m in res_warn.moves if m.kind == "cut" and m.role == "overload"]
    assert warn_ov and all(m.feed is not None and math.isclose(m.feed, 400.0, abs_tol=1e-2) for m in warn_ov)


def test_parametric_script_mode_curves_and_preview_endpoint():
    from coincam.server import _compute_op_calc_sig, app

    blank, side_setup, grid, target_z, stock_z, tool = _make_parametric_test_env()
    script_square = [
        [[-0.3, -0.3, 1.0], [0.3, -0.3, 1.0], [0.3, 0.3, 1.0], [-0.3, 0.3, 1.0], [-0.3, -0.3, 1.0]]
    ]
    op_script = OperationParams(
        id="op_par_script",
        name="Script Square",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        stepover=0.5,
        max_stepdown=0.10,
        parametric_mode="script",
        parametric_coord_mode="cartesian",
        parametric_units="normalized",
        parametric_script_curves=script_square,
        parametric_params=[],
    )
    res_sc = plan_operation(
        op=op_script, tool=tool, target_z=target_z, current_stock_z=stock_z,
        grid=grid, blank=blank, side_setup=side_setup,
    )
    assert res_sc.stats.cut_distance_mm > 20.0
    assert float(res_sc.stock_after.min()) < -0.08

    # Cache key invalidates when parametric fields change
    sig0 = _compute_op_calc_sig(op_script, tool, blank)
    sig1 = _compute_op_calc_sig(
        op_script.model_copy(update={"parametric_max_depth_mm": 0.25}), tool, blank
    )
    sig2 = _compute_op_calc_sig(
        op_script.model_copy(update={"parametric_script_curves": [[[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]]]}),
        tool,
        blank,
    )
    assert len({sig0, sig1, sig2}) == 3

    # /api/parametric/preview endpoint
    proj = CoinProject(
        blank=blank,
        obverse=side_setup,
        tools=[tool],
        operations_obverse=[op_script],
    )
    client = TestClient(app)
    resp = client.post(
        "/api/parametric/preview",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "op_id": op_script.id},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["curve_count"] == 1
    assert body["point_count"] >= 5
    assert body["backend"] == "script"

    # /api/parametric/preview in simple + relief mode
    op_simple = OperationParams(
        id="op_par_simple_prev",
        name="Simple Relief Preview",
        tool_id=tool.id,
        strategy=StrategyType.PARAMETRIC_CURVE,
        parametric_mode="simple",
        parametric_z_ref="relief",
        parametric_chord_tol_mm=0.1,
    )
    resp2 = client.post(
        "/api/parametric/preview",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "operation": op_simple.model_dump(mode="json"),
        },
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["ok"] is True and body2["curve_count"] >= 1 and body2["point_count"] > 10

    # /api/generate-toolpaths includes overload fields in paths & stats
    gen_resp = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": True},
    )
    assert gen_resp.status_code == 200
    gen_body = gen_resp.json()
    assert len(gen_body["operations"]) == 1
    op_out = gen_body["operations"][0]
    assert "overload_b64" in op_out["paths"]
    assert "overload_seg_count" in op_out["paths"]
    assert "overload_segments" in op_out["stats"]
    assert "max_engaged_mm" in op_out["stats"]
    assert "overload_pct" in op_out["stats"]


def test_image_heightmap_z_floor_cutoff():
    """Verify z_floor_pct clips and rescales image heightmaps identically to meshes/functions (untiled & tiled)."""
    from coincam.geometry import sample_image_relief_transformed

    blank = BlankSetup(diameter=40.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.25)
    grid = create_coin_grid(blank)

    # Horizontal ramp from 0.0 (left) to 1.0 (right)
    iw, ih = 32, 32
    ramp = np.tile(np.linspace(0.0, 1.0, iw, dtype=np.float32), (ih, 1))

    # 1. Untiled (50% scale so outer coin area is outside image footprint)
    setup_base = SideReliefSetup(source_type="heightmap", scale_pct=50.0, tile_input=False, z_floor_pct=0.0)
    setup_cut = setup_base.model_copy(update={"z_floor_pct": 40.0})
    base = sample_image_relief_transformed(ramp, grid, setup=setup_base)
    cut = sample_image_relief_transformed(ramp, grid, setup=setup_cut)

    expected = np.clip((base - np.float32(0.4)) / np.float32(0.6), 0.0, 1.0).astype(np.float32)
    assert np.allclose(cut, expected, atol=1e-5)
    # Outside image footprint & outside cut_mask stay strictly 0.0
    assert float(cut[~grid.cut_mask].max()) == 0.0
    assert float(cut[base == 0.0].max()) == 0.0
    assert float(cut.max()) > 0.95
    assert float((cut > 1e-4).sum()) < 0.7 * float((base > 1e-4).sum())

    # 2. Tiled (periodic & mirrored)
    for mirror in (False, True):
        st_base = SideReliefSetup(
            source_type="heightmap",
            scale_pct=35.0,
            tile_input=True,
            tile_mirror=mirror,
            z_floor_pct=0.0,
        )
        st_cut = st_base.model_copy(update={"z_floor_pct": 40.0})
        tb = sample_image_relief_transformed(ramp, grid, setup=st_base)
        tc = sample_image_relief_transformed(ramp, grid, setup=st_cut)
        texp = np.clip((tb - np.float32(0.4)) / np.float32(0.6), 0.0, 1.0).astype(np.float32)
        assert np.allclose(tc, texp, atol=1e-5)
        assert float(tc.max()) > 0.95
        assert float((tc > 1e-4).sum()) < 0.7 * float((tb > 1e-4).sum())

    # 3. End-to-end via API upload + preview-relief with PNG heightmap
    buf = io.BytesIO()
    img_u8 = (ramp * 255.0).round().astype(np.uint8)
    Image.fromarray(img_u8, mode="L").save(buf, format="PNG")
    client = TestClient(app)
    up = client.post(
        "/api/upload-relief?side=obverse",
        files={"file": ("ramp.png", buf.getvalue(), "image/png")},
    )
    assert up.status_code == 200
    proj = up.json()["project"]
    assert proj["obverse"]["source_type"] == "heightmap"
    assert proj["obverse"]["z_floor_pct"] == 0.0

    prev0 = client.post("/api/preview-relief", json={"project": proj, "side": "obverse"})
    assert prev0.status_code == 200
    cov0 = prev0.json()["active_coverage_pct"]

    proj["obverse"]["z_floor_pct"] = 40.0
    prev40 = client.post("/api/preview-relief", json={"project": proj, "side": "obverse"})
    assert prev40.status_code == 200
    body40 = prev40.json()
    assert body40["active_coverage_pct"] < cov0 * 0.75
    assert abs(body40["z_max"] - body40["z_rim_top"]) < 0.05



def test_enabled_sync_backend_load_and_generation():
    """Item 2: Verify op.enabled stays strictly synced across load/save/import/generation/export."""
    from coincam.server import SESSION

    client = TestClient(app)
    proj = build_default_project()
    proj.blank.diameter = 20.0
    proj.blank.grid_resolution = 0.25
    proj.obverse.source_type = "procedural"
    proj.obverse.face_depth = 0.10

    # Enable ONLY the middle operation (roughing); disable face_top & finishing & rest & chamfer
    for op in proj.operations_obverse:
        op.enabled = op.strategy == StrategyType.WATERLINE_ROUGH
    enabled_ids = [op.id for op in proj.operations_obverse if op.enabled]
    disabled_ids = [op.id for op in proj.operations_obverse if not op.enabled]
    assert len(enabled_ids) == 1 and len(disabled_ids) >= 2

    # 1. POST /api/project -> GET /api/project preserves exact op.enabled booleans
    r_post = client.post("/api/project", json=proj.model_dump(mode="json"))
    assert r_post.status_code == 200
    r_get = client.get("/api/project")
    assert r_get.status_code == 200
    loaded = CoinProject.model_validate(r_get.json())
    assert [(o.id, o.enabled) for o in loaded.operations_obverse] == [
        (o.id, o.enabled) for o in proj.operations_obverse
    ]

    # 2. POST /api/project/import (JSON) preserves exact op.enabled booleans
    r_imp = client.post(
        "/api/project/import",
        files={"file": ("sync_test.coincam.json", proj.model_dump_json().encode("utf-8"), "application/json")},
    )
    assert r_imp.status_code == 200
    imp_proj = CoinProject.model_validate(r_imp.json()["project"])
    assert [(o.id, o.enabled) for o in imp_proj.operations_obverse] == [
        (o.id, o.enabled) for o in proj.operations_obverse
    ]

    # 3. Generate toolpaths: ONLY enabled op runs and total_estimated_time_sec matches exact sum
    r_gen = client.post(
        "/api/generate-toolpaths",
        json={"project": imp_proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": True},
    )
    assert r_gen.status_code == 200
    body = r_gen.json()
    assert [op["op_id"] for op in body["operations"]] == enabled_ids
    assert [r.op_id for r in SESSION.cached_results["obverse"]] == enabled_ids
    expected_time = round(sum(op["stats"]["estimated_time_sec"] for op in body["operations"]), 1)
    assert body["total_estimated_time_sec"] == expected_time

    # 4. If an op is disabled afterward, only_cached=True G-code export must exclude it
    imp_proj_all_off = imp_proj.model_copy(deep=True)
    for op in imp_proj_all_off.operations_obverse:
        op.enabled = False
    r_exp = client.post(
        "/api/export-gcode",
        json={"project": imp_proj_all_off.model_dump(mode="json"), "side": "obverse", "only_cached": True},
    )
    assert r_exp.status_code == 400


def test_cache_allowlist_preserves_reused_ops():
    """Item 1 & Item 3: Function placement_affine 100% bounds & allowlisted edits keep 100% cache reuse."""
    from coincam.function_relief import placement_affine, relief_radius_mm
    from coincam.models import OverlayLayer
    from coincam.server import CACHE_ALLOWLIST

    # Item 1 check: at scale_pct=100%, [-1, 1]^2 maps exactly to [-R_mm, R_mm]^2 where R_mm = inner_diam / 2
    inner_diam = 36.0
    fn_setup = SideReliefSetup(source_type="function", scale_pct=100.0)
    R_mm = relief_radius_mm(inner_diam, fn_setup)
    assert abs(R_mm - 18.0) < 1e-9
    a, b, c, d, e, f = placement_affine(fn_setup, R_mm)
    assert abs(a * R_mm + b * 0.0 + c - 1.0) < 1e-9
    assert abs(d * 0.0 + e * R_mm + f - 1.0) < 1e-9
    assert abs(a * (-R_mm) + b * 0.0 + c - (-1.0)) < 1e-9

    assert len(CACHE_ALLOWLIST) > 0

    client = TestClient(app)
    proj = build_default_project()
    proj.blank.diameter = 20.0
    proj.blank.grid_resolution = 0.25
    proj.obverse.source_type = "procedural"
    proj.obverse.face_depth = 0.10
    for op in proj.operations_obverse:
        op.enabled = op.strategy in (StrategyType.FACE_TOP, StrategyType.WATERLINE_ROUGH)
    expected_op_ids = [op.id for op in proj.operations_obverse if op.enabled]
    assert len(expected_op_ids) == 2

    # Initial generation populates cache
    r1 = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": True},
    )
    assert r1.status_code == 200
    assert r1.json()["computed_op_ids"] == expected_op_ids

    # Apply every allowlisted edit that must NEVER invalidate obverse cache
    edited = proj.model_copy(deep=True)
    edited.name = "Renamed Project"
    edited.sync_common_relief = not edited.sync_common_relief
    edited.sync_operations = not edited.sync_operations
    edited.min_thickness_warn = 0.55
    edited.blank.material_preset = "aluminum"
    edited.blank.two_sided = not edited.blank.two_sided
    edited.blank.flip_axis = "X" if edited.blank.flip_axis == "Y" else "Y"
    # Post-processor & autolevel edits
    edited.post.use_air_assist = not edited.post.use_air_assist
    edited.post.spindle_warmup_sec = 4.0
    edited.post.include_thumbnail = not edited.post.include_thumbnail
    edited.post.include_coincam_tags = not edited.post.include_coincam_tags
    edited.autolevel.g32_grid_points = 7
    edited.autolevel.z_probe_enabled = not edited.autolevel.z_probe_enabled
    # Active tool non-geometric & material preset edits + unused tool geometry edit
    active_tool_ids = {op.tool_id for op in edited.operations_obverse if op.enabled}
    for t in edited.tools:
        if t.id in active_tool_ids:
            t.name = f"{t.name} (renamed)"
            t.default_rpm = 18000
            t.default_feed_xy = 450.0
            if t.material_presets:
                for preset in t.material_presets.values():
                    preset.rpm = 19000
        else:
            t.diameter = min(10.0, t.diameter + 0.5)
    # Op rename
    for op in edited.operations_obverse:
        op.name = f"{op.name} [v2]"
    # Opposite side edits
    edited.reverse.relief_depth = 1.4
    edited.reverse.face_depth = 0.25
    edited.reverse.scale_pct = 75.0
    # Source-type-irrelevant fields on obverse (procedural mode)
    edited.obverse.mesh_up_axis = "+Y"
    edited.obverse.mesh_tilt_x_deg = 12.5
    edited.obverse.mesh_tilt_y_deg = -7.5
    edited.obverse.shared_two_sided = True
    edited.obverse.func_mode = "wgsl"
    edited.obverse.func_code = "sin(x * 10.0)"
    edited.obverse.func_range_min = -2.0
    edited.obverse.func_range_max = 3.0
    edited.obverse.func_supersample = 4
    edited.obverse.tile_input = False
    edited.obverse.tile_mirror = True
    edited.obverse.func_overlay_enabled = False
    edited.obverse.func_overlay_code = "cos(y * 5.0)"
    edited.obverse.func_overlays = [OverlayLayer(id="ov_disabled", name="Off", enabled=False, depth_mm=0.9)]
    edited.obverse.source_filename = "ignored_display_name.png"
    edited.obverse.mesh_info = "12345 tris"

    r2 = client.post(
        "/api/generate-toolpaths",
        json={"project": edited.model_dump(mode="json"), "side": "obverse", "force_regenerate": False},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["reused_op_ids"] == expected_op_ids
    assert b2["computed_op_ids"] == []


def test_import_nc_inspect_and_prior_modes():
    """Item 4: Inspect subset .nc with missing/cached prior ops and test reuse_or_raw / generate_missing / raw_blank."""
    from coincam.server import SESSION

    client = TestClient(app)
    proj = build_default_project()
    proj.blank.diameter = 20.0
    proj.blank.grid_resolution = 0.25
    proj.obverse.source_type = "procedural"
    proj.obverse.face_depth = 0.15
    for op in proj.operations_obverse:
        op.enabled = op.strategy in (
            StrategyType.FACE_TOP,
            StrategyType.WATERLINE_ROUGH,
            StrategyType.SPIRAL_FINISH,
        )
    enabled_ops = [op for op in proj.operations_obverse if op.enabled]
    assert len(enabled_ops) == 3
    op0, op1, op2 = enabled_ops

    # Generate all 3 ops and export ONLY Op 1 (middle op) to .nc
    r_gen = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": True},
    )
    assert r_gen.status_code == 200
    r_exp = client.post(
        "/api/export-gcode",
        json={
            "project": proj.model_dump(mode="json"),
            "side": "obverse",
            "only_cached": True,
            "selected_op_ids": [op1.id],
            "include_coincam_tags": True,
        },
    )
    assert r_exp.status_code == 200
    nc_bytes = r_exp.json()["files"][0]["content"].encode("utf-8")

    # Case A: Op 0 is already cached -> inspect reports cached_prior_ops=[op0], missing_prior_ops=[]
    r_ins_cached = client.post(
        "/api/import-nc/inspect",
        data={"side": "obverse"},
        files={"file": ("op1_only.nc", nc_bytes, "text/plain")},
    )
    assert r_ins_cached.status_code == 200
    ins_a = r_ins_cached.json()
    assert ins_a["ok"] is True
    assert [m["op_id"] for m in ins_a["matched_ops"]] == [op1.id]
    assert [c["id"] for c in ins_a["cached_prior_ops"]] == [op0.id]
    assert ins_a["missing_prior_ops"] == []
    assert ins_a["can_reuse_cached_prior"] is True

    # Import with prior_mode="reuse_or_raw" reuses Op 0 and chains seamlessly for Op 2!
    r_stream_a = client.post(
        "/api/import-nc-stream",
        data={"side": "obverse", "prior_mode": "reuse_or_raw"},
        files={"file": ("op1_only.nc", nc_bytes, "text/plain")},
    )
    assert r_stream_a.status_code == 200
    evts_a = [json.loads(line) for line in r_stream_a.text.splitlines() if line.strip()]
    done_a = next(e for e in evts_a if e["event"] == "done")
    assert done_a["reused_op_ids"] == [op0.id]
    assert done_a["imported_op_ids"] == [op1.id]
    assert done_a["stale_op_ids"] == [op2.id]

    # Downstream generation reuses BOTH Op 0 and Op 1 and only computes Op 2
    r_chain_a = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": False},
    )
    assert r_chain_a.status_code == 200
    assert r_chain_a.json()["reused_op_ids"] == [op0.id, op1.id]
    assert r_chain_a.json()["computed_op_ids"] == [op2.id]

    # Case B: Clear cache -> inspect reports missing_prior_ops=[op0]
    SESSION.invalidate_side_cache("obverse")
    r_ins_miss = client.post(
        "/api/import-nc/inspect",
        data={"side": "obverse"},
        files={"file": ("op1_only.nc", nc_bytes, "text/plain")},
    )
    assert r_ins_miss.status_code == 200
    ins_b = r_ins_miss.json()
    assert [m["id"] for m in ins_b["missing_prior_ops"]] == [op0.id]
    assert ins_b["cached_prior_ops"] == []
    assert ins_b["can_reuse_cached_prior"] is False

    # Import with prior_mode="generate_missing" generates Op 0 first, simulates Op 1 on it, preserves chain!
    r_stream_b = client.post(
        "/api/import-nc-stream",
        data={"side": "obverse", "prior_mode": "generate_missing"},
        files={"file": ("op1_only.nc", nc_bytes, "text/plain")},
    )
    assert r_stream_b.status_code == 200
    evts_b = [json.loads(line) for line in r_stream_b.text.splitlines() if line.strip()]
    op_evts_b = [e for e in evts_b if e["event"] == "op"]
    assert len(op_evts_b) == 2
    assert op_evts_b[0]["operation"]["op_id"] == op0.id and op_evts_b[0]["imported"] is False
    assert op_evts_b[1]["operation"]["op_id"] == op1.id and op_evts_b[1]["imported"] is True
    done_b = next(e for e in evts_b if e["event"] == "done")
    assert done_b["imported_op_ids"] == [op1.id]
    assert op0.id in done_b["computed_op_ids"]

    r_chain_b = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": False},
    )
    assert r_chain_b.status_code == 200
    assert r_chain_b.json()["reused_op_ids"] == [op0.id, op1.id]
    assert r_chain_b.json()["computed_op_ids"] == [op2.id]

    # Case C: Clear cache and import with prior_mode="raw_blank" -> only Op 1 imported
    SESSION.invalidate_side_cache("obverse")
    r_stream_c = client.post(
        "/api/import-nc-stream",
        data={"side": "obverse", "prior_mode": "raw_blank"},
        files={"file": ("op1_only.nc", nc_bytes, "text/plain")},
    )
    assert r_stream_c.status_code == 200
    evts_c = [json.loads(line) for line in r_stream_c.text.splitlines() if line.strip()]
    op_evts_c = [e for e in evts_c if e["event"] == "op"]
    assert [e["operation"]["op_id"] for e in op_evts_c] == [op1.id]


def test_path_opt_background_swap_and_status(monkeypatch):
    """Item 5: Background path optimizer swaps result in-place without changing step_sig or stock_after."""
    import sys
    import time
    import types
    from coincam.server import SESSION
    from coincam.toolpath import OperationResult, OperationStats

    client = TestClient(app)
    proj = build_default_project()
    proj.blank.diameter = 20.0
    proj.blank.grid_resolution = 0.25
    proj.obverse.source_type = "procedural"
    for op in proj.operations_obverse:
        op.enabled = op.strategy == StrategyType.WATERLINE_ROUGH
    op0 = next(op for op in proj.operations_obverse if op.enabled)

    r1 = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": True},
    )
    assert r1.status_code == 200

    step = SESSION.cam_cache["obverse"].steps[0]
    orig_sig = step.step_sig
    orig_stock_id = id(step.stock_after)
    orig_rapid = step.result.stats.rapid_distance_mm
    orig_time = step.result.stats.estimated_time_sec

    # Provide a deterministic fast fake deep optimizer
    def _fake_deep_opt(result, cancel_event=None, time_budget_s=2.5):
        if cancel_event is not None and cancel_event.is_set():
            return None
        new_stats = OperationStats(**{
            **result.stats.__dict__,
            "rapid_distance_mm": max(0.0, round(result.stats.rapid_distance_mm - 12.5, 2)),
            "estimated_time_sec": max(0.1, round(result.stats.estimated_time_sec - 2.5, 2)),
        })
        new_res = OperationResult(
            op_id=result.op_id,
            moves=None,
            chains=result.chains,
            stats=new_stats,
            stock_after=result.stock_after,
            rest_thickness=result.rest_thickness,
            move_xyz=result.move_xyz,
            move_kind=result.move_kind,
            move_role=result.move_role,
        )
        return {"result": new_res, "saved_rapid_mm": 12.5, "saved_time_sec": 2.5}

    fake_mod = types.ModuleType("coincam.path_optimizer")
    fake_mod.optimize_operation_result_deep = _fake_deep_opt
    monkeypatch.setitem(sys.modules, "coincam.path_optimizer", fake_mod)
    monkeypatch.setattr(step.result, "opt_plan", {"mock": True}, raising=False)
    SESSION.cancel_path_opt("obverse")

    scheduled = SESSION.schedule_path_optimization("obverse", op0.id, orig_sig, step.result, force=True)
    assert scheduled is True

    # Poll /api/path-opt/status until background thread completes (< 2s)
    status_body = None
    for _ in range(40):
        resp = client.get("/api/path-opt/status?side=obverse")
        assert resp.status_code == 200
        status_body = resp.json()
        if op0.id in status_body["optimized"] and not status_body["pending_op_ids"]:
            break
        time.sleep(0.05)

    assert status_body is not None
    assert status_body["side"] == "obverse"
    assert status_body["pending_op_ids"] == []
    assert op0.id in status_body["optimized"]
    opt_entry = status_body["optimized"][op0.id]
    assert opt_entry["step_sig"] == orig_sig
    assert opt_entry["saved_rapid_mm"] == 12.5
    assert opt_entry["saved_time_sec"] == 2.5
    assert "stats" in opt_entry and "paths" in opt_entry

    # Cache step_sig and stock_after are untouched; result & cached_results swapped in-place
    assert step.step_sig == orig_sig
    assert id(step.stock_after) == orig_stock_id
    assert step.result.stats.rapid_distance_mm < orig_rapid or orig_rapid == 0.0
    assert step.result.stats.estimated_time_sec < orig_time
    assert SESSION.cached_results["obverse"][0] is step.result

    # Subsequent generation still reuses the op 100% without recomputing!
    r2 = client.post(
        "/api/generate-toolpaths",
        json={"project": proj.model_dump(mode="json"), "side": "obverse", "force_regenerate": False},
    )
    assert r2.status_code == 200
    assert r2.json()["reused_op_ids"] == [op0.id]
    assert r2.json()["computed_op_ids"] == []


def test_image_upload_and_reset_default_scale_100():
    """All image uploads (heightmap, overlay, aniso Image B) and procedural reset default to 100% scale."""
    from coincam.models import OverlayLayer

    setup_def = SideReliefSetup()
    assert setup_def.scale_pct == pytest.approx(100.0)
    assert setup_def.func_overlay_scale_pct == pytest.approx(100.0)
    assert setup_def.aniso_image_b_scale_pct == pytest.approx(100.0)
    assert OverlayLayer().scale_pct == pytest.approx(100.0)

    client = TestClient(app)

    # Pre-set a non-default scale to verify fresh image upload resets it to 100.0 (not 90.0)
    proj = client.get("/api/project").json()
    proj["obverse"]["scale_pct"] = 75.0
    assert client.post("/api/project", json=proj).status_code == 200

    img_arr = np.linspace(0, 255, 32 * 32, dtype=np.uint8).reshape(32, 32)
    buf = io.BytesIO()
    Image.fromarray(img_arr, mode="L").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    # 1. Side heightmap image upload -> scale_pct == 100.0
    r_hm = client.post(
        "/api/upload-relief?side=obverse",
        files={"file": ("heightmap.png", png_bytes, "image/png")},
    )
    assert r_hm.status_code == 200
    assert r_hm.json()["kind"] == "heightmap"
    assert r_hm.json()["project"]["obverse"]["scale_pct"] == pytest.approx(100.0)

    # 2. Overlay image upload -> func_overlay_scale_pct == 100.0
    r_ov = client.post(
        "/api/upload-overlay-image?side=obverse",
        files={"file": ("overlay.png", png_bytes, "image/png")},
    )
    assert r_ov.status_code == 200
    proj_after_ov = client.get("/api/project").json()
    assert proj_after_ov["obverse"]["func_overlay_scale_pct"] == pytest.approx(100.0)

    # 3. Anisotropic Image B upload -> aniso_image_b_scale_pct == 100.0
    r_b = client.post(
        "/api/upload/aniso-image-b/obverse",
        files={"file": ("flip_b.png", png_bytes, "image/png")},
    )
    assert r_b.status_code == 200
    proj_after_b = client.get("/api/project").json()
    assert proj_after_b["obverse"]["aniso_image_b_scale_pct"] == pytest.approx(100.0)

    # 4. Reset procedural -> scale_pct == 100.0 on both sides
    proj_after_b["obverse"]["scale_pct"] = 60.0
    proj_after_b["reverse"]["scale_pct"] = 60.0
    assert client.post("/api/project", json=proj_after_b).status_code == 200
    r_rst = client.post("/api/reset-procedural?side=both")
    assert r_rst.status_code == 200
    assert r_rst.json()["project"]["obverse"]["scale_pct"] == pytest.approx(100.0)
    assert r_rst.json()["project"]["reverse"]["scale_pct"] == pytest.approx(100.0)


def test_face_top_final_stepover_multi_level():
    """Verify Face Top uses normal stepover on intermediate Z levels and face_final_stepover on the final Z level."""
    from coincam.geometry import build_target_surface_z, create_coin_grid
    from coincam.models import BlankSetup, OperationParams, SideReliefSetup, StrategyType
    from coincam.server import _compute_op_calc_sig
    from coincam.toolpath import plan_operation

    proj = build_default_project()
    tool = next(t for t in proj.tools if t.tool_type.value == "flat")
    blank = BlankSetup(diameter=30.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    norm = np.zeros(grid.shape, dtype=np.float32)
    side = SideReliefSetup(
        face_depth=0.20,
        top_offset=0.0,
        relief_depth=0.5,
        add_coin_rim=True,
        rim_width=1.5,
    )
    target_z = build_target_surface_z(norm, grid, side)
    initial_stock = np.zeros(grid.shape, dtype=np.float32)

    def _make_op(final_step):
        return OperationParams(
            id="obv_face_final_test",
            name="Face Top",
            enabled=True,
            tool_id=tool.id,
            strategy=StrategyType.FACE_TOP,
            stepover=1.25,
            max_stepdown=0.05,
            face_rim_mode="single_ring",
            face_rim_stepover=None,
            face_final_stepover=final_step,
        )

    def _dist_by_level(moves):
        targets = [-0.05, -0.10, -0.15, -0.20]
        sums = [0.0] * len(targets)
        prev = None
        for m in moves:
            if prev is not None and m.kind == "cut" and abs(m.z - prev[2]) < 1e-3:
                d = float(np.hypot(m.x - prev[0], m.y - prev[1]))
                for idx, zt in enumerate(targets):
                    if abs(m.z - zt) < 0.008:
                        sums[idx] += d
                        break
            prev = (m.x, m.y, m.z)
        return sums

    op_fine = _make_op(0.15)
    op_same = _make_op(None)

    # Cache signature must include face_final_stepover
    sig_fine = _compute_op_calc_sig(op_fine, tool, blank)
    sig_same = _compute_op_calc_sig(op_same, tool, blank)
    assert sig_fine != sig_same

    res_fine = plan_operation(
        op=op_fine,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock,
        grid=grid,
        blank=blank,
        face_depth=side.face_depth,
        side_setup=side,
    )
    res_same = plan_operation(
        op=op_same,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock,
        grid=grid,
        blank=blank,
        face_depth=side.face_depth,
        side_setup=side,
    )

    d_fine = _dist_by_level(res_fine.moves)
    d_same = _dist_by_level(res_same.moves)

    for i in range(3):
        assert d_fine[i] > 100.0
        assert d_fine[i] == pytest.approx(d_same[i], abs=1e-2)

    avg_inter = sum(d_fine[:3]) / 3.0
    assert d_fine[3] > avg_inter * 4.0
    assert d_same[3] == pytest.approx(d_same[0], abs=1e-2)

    # Stock stamping must reach -0.20 cleanly across the interior
    interior = grid.radius_map <= 12.0
    assert float(np.max(np.abs(res_fine.stock_after[interior] + 0.20))) < 0.01


def test_face_top_final_stepdown_and_feed_xy():
    """Verify Face Top face_final_stepdown Z-level scheduling and face_final_feed_xy G-code/time wiring."""
    from coincam.gcode import export_side_gcode
    from coincam.geometry import build_target_surface_z, create_coin_grid
    from coincam.models import BlankSetup, OperationParams, SideReliefSetup, StrategyType
    from coincam.server import _compute_op_calc_sig
    from coincam.toolpath import plan_operation

    proj = build_default_project()
    tool = next(t for t in proj.tools if t.tool_type.value == "flat")
    proj.blank = BlankSetup(diameter=30.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.25)
    grid = create_coin_grid(proj.blank)
    norm = np.zeros(grid.shape, dtype=np.float32)
    proj.obverse = SideReliefSetup(
        face_depth=0.20,
        top_offset=0.0,
        relief_depth=0.5,
        add_coin_rim=True,
        rim_width=1.5,
    )
    target_z = build_target_surface_z(norm, grid, proj.obverse)
    initial_stock = np.zeros(grid.shape, dtype=np.float32)

    def _make_op(final_sd=0.05, final_feed=600.0):
        return OperationParams(
            id="obv_face_final_sd_feed",
            name="Face Top",
            enabled=True,
            tool_id=tool.id,
            strategy=StrategyType.FACE_TOP,
            stepover=1.40,
            max_stepdown=0.10,
            feed_xy=300.0,
            feed_z=100.0,
            face_rim_mode="single_ring",
            face_rim_stepover=None,
            face_final_stepover=0.10,
            face_final_stepdown=final_sd,
            face_final_feed_xy=final_feed,
        )

    op_fast = _make_op(final_sd=0.05, final_feed=600.0)
    op_same_feed = _make_op(final_sd=0.05, final_feed=None)
    op_uniform_sd = _make_op(final_sd=None, final_feed=600.0)

    # Cache signature must include both face_final_stepdown and face_final_feed_xy
    sig_fast = _compute_op_calc_sig(op_fast, tool, proj.blank)
    sig_same_feed = _compute_op_calc_sig(op_same_feed, tool, proj.blank)
    sig_uniform_sd = _compute_op_calc_sig(op_uniform_sd, tool, proj.blank)
    assert sig_fast != sig_same_feed
    assert sig_fast != sig_uniform_sd

    res_fast = plan_operation(
        op=op_fast,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock,
        grid=grid,
        blank=proj.blank,
        face_depth=proj.obverse.face_depth,
        side_setup=proj.obverse,
    )
    res_same_feed = plan_operation(
        op=op_same_feed,
        tool=tool,
        target_z=target_z,
        current_stock_z=initial_stock,
        grid=grid,
        blank=proj.blank,
        face_depth=proj.obverse.face_depth,
        side_setup=proj.obverse,
    )

    # Exact Z levels: [-0.075, -0.150, -0.200]
    z_levels = []
    for m in res_fast.moves:
        if m.kind == "cut" and m.z < -1e-4:
            if not any(abs(z - m.z) < 1e-3 for z in z_levels):
                z_levels.append(m.z)
    z_levels.sort(reverse=True)
    assert len(z_levels) == 3, f"expected 3 Z levels, got {z_levels}"
    assert z_levels[0] == pytest.approx(-0.075, abs=1e-3)
    assert z_levels[1] == pytest.approx(-0.150, abs=1e-3)
    assert z_levels[2] == pytest.approx(-0.200, abs=1e-3)

    # Estimated time must reflect the faster final Z feed (600 vs 300)
    assert res_fast.stats.estimated_time_sec < res_same_feed.stats.estimated_time_sec * 0.8

    # Export G-code and verify F300.0 on roughing passes (-0.075, -0.150) and F600.0 on final (-0.200)
    proj.operations_obverse = [op_fast]
    files = export_side_gcode(proj, "obverse", [res_fast], skip_tool_change=True)
    assert len(files) == 1
    gcode = files[0].content

    cur_z = proj.blank.safe_z
    cur_f = 0.0
    rough_f300 = 0
    final_f600 = 0
    rough_bad = 0
    final_bad = 0

    for line in gcode.splitlines():
        s = line.strip()
        if s.startswith("G0 "):
            for tok in s.split():
                if tok.startswith("Z"):
                    cur_z = float(tok[1:])
            continue
        if not s.startswith("G1 "):
            continue
        has_xy = False
        for tok in s.split():
            if tok.startswith(("X", "Y")):
                has_xy = True
            elif tok.startswith("Z"):
                cur_z = float(tok[1:])
            elif tok.startswith("F"):
                cur_f = float(tok[1:])
        if has_xy:
            if abs(cur_z + 0.075) < 0.002 or abs(cur_z + 0.150) < 0.002:
                if abs(cur_f - 300.0) < 0.5:
                    rough_f300 += 1
                else:
                    rough_bad += 1
            elif abs(cur_z + 0.200) < 0.002:
                if abs(cur_f - 600.0) < 0.5:
                    final_f600 += 1
                else:
                    final_bad += 1

    assert rough_f300 > 10
    assert final_f600 > 50
    assert rough_bad == 0
    assert final_bad == 0

    # Stock stamping must reach -0.20 cleanly across the interior
    interior = grid.radius_map <= 12.0
    assert float(np.max(np.abs(res_fast.stock_after[interior] + 0.20))) < 0.01


