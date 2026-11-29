from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import coincam.rotary_routes as rotary_routes_mod
import coincam.server as server_mod
from coincam.kernels import build_tool_kernel, get_backend_info
from coincam.models import ToolDefinition, ToolType
from coincam.rotary_gcode import export_rotary_gcode
from coincam.rotary_geometry import (
    RotaryGrid,
    build_rotary_target_grid,
    pack_rotary_grid_preview,
    periodic_gaussian_smooth,
)
from coincam.rotary_models import (
    RotaryOperationParams,
    RotaryPostConfig,
    RotaryProject,
    RotarySourceSetup,
    RotaryStockSetup,
    RotaryStrategyType,
    build_default_rotary_project,
)
from coincam.rotary_toolpath import (
    ROLE_CUT,
    ROLE_PLUNGE,
    ROLE_PRE_RELIEF,
    ROLE_RAPID,
    RotaryMove,
    compute_rotary_achievable_surface,
    compute_rotary_contact_z,
    pack_rotary_moves_soa,
    plan_rotary_operation,
    stamp_rotary_moves_into_stock,
)
from coincam.server import CACHE_DIR, WorkspaceSession, app, build_default_tools


def _snapshot_real_cache_files() -> dict[str, tuple[int, str]]:
    """Snapshot user files in `.coincam_cache` to guarantee zero mutation during tests."""
    snap: dict[str, tuple[int, str]] = {}
    for name in (
        "project.json",
        "tools_library.json",
        "assets_meta.json",
        "rotary_project.json",
        "rotary_source_meta.json",
    ):
        p = CACHE_DIR / name
        if p.exists():
            raw = p.read_bytes()
            snap[name] = (len(raw), hashlib.sha256(raw).hexdigest())
    return snap


@pytest.fixture(autouse=True)
def isolated_rotary_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate both main CoinCAM SESSION and ROTARY_SESSION into a temp cache dir."""
    before = _snapshot_real_cache_files()
    tmp_cache = tmp_path / "rotary_test_cache"
    monkeypatch.setenv("COINCAM_CACHE_DIR", str(tmp_cache))

    prev_session = server_mod.SESSION
    new_session = WorkspaceSession(cache_dir=tmp_cache, persist=True)
    server_mod.SESSION = new_session

    prev_rotary = rotary_routes_mod.ROTARY_SESSION
    fresh_rotary = rotary_routes_mod.RotarySession()
    fresh_rotary.configure(
        get_tools=server_mod.get_shared_tools,
        get_cache_dir=new_session._effective_cache_dir,
    )
    rotary_routes_mod.ROTARY_SESSION = fresh_rotary

    try:
        yield tmp_cache
    finally:
        new_session.machine.disconnect()
        server_mod.SESSION = prev_session
        rotary_routes_mod.ROTARY_SESSION = prev_rotary
        after = _snapshot_real_cache_files()
        assert after == before, "Running rotary tests mutated files inside real `.coincam_cache`!"


def _make_rotary_cylinder_stl_bytes(
    length: float = 40.0,
    base_radius: float = 10.0,
    lobe_amp: float = 2.0,
    n_lobes: int = 4,
    n_theta: int = 36,
    n_x: int = 12,
) -> bytes:
    """Build a closed ribbed cylinder binary STL aligned along the X-axis."""
    xs = np.linspace(0.0, length, n_x, dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float32)

    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    for ix in range(n_x - 1):
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            t0, t1 = float(thetas[it]), float(thetas[it_next])
            r0 = base_radius + lobe_amp * math.cos(n_lobes * t0)
            r1 = base_radius + lobe_amp * math.cos(n_lobes * t1)
            p00 = (x0, r0 * math.sin(t0), r0 * math.cos(t0))
            p01 = (x0, r1 * math.sin(t1), r1 * math.cos(t1))
            p10 = (x1, r0 * math.sin(t0), r0 * math.cos(t0))
            p11 = (x1, r1 * math.sin(t1), r1 * math.cos(t1))
            tris.append((p00, p10, p11))
            tris.append((p00, p11, p01))

    n_tri = len(tris)
    buf = bytearray(80 + 4 + n_tri * 50)
    struct.pack_into("<I", buf, 80, n_tri)
    for idx, (v0, v1, v2) in enumerate(tris):
        off = 84 + idx * 50
        struct.pack_into("<fff", buf, off + 12, *v0)
        struct.pack_into("<fff", buf, off + 24, *v1)
        struct.pack_into("<fff", buf, off + 36, *v2)
    return bytes(buf)


def _make_rotary_heightmap_png_bytes(width: int = 128, height: int = 64) -> bytes:
    """Create a periodic 16-bit grayscale heightmap PNG with sinusoidal bands."""
    u = np.linspace(0.0, 2.0 * math.pi, width, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, math.pi, height, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    pattern = 0.5 + 0.5 * np.cos(3.0 * uu) * np.sin(vv)
    arr = np.clip(pattern * 65535.0, 0.0, 65535.0).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. RotaryProject & Default Pipeline Creation
# ---------------------------------------------------------------------------


def test_default_rotary_project_uses_shared_tool_library():
    tools = build_default_tools()
    tool_ids = {t.id for t in tools}
    proj = build_default_rotary_project(tools)

    assert isinstance(proj, RotaryProject)
    assert proj.stock.diameter == pytest.approx(25.0)
    assert proj.stock.length == pytest.approx(60.0)
    assert proj.stock.rotary_axis == "X"
    assert proj.stock.z_origin == "centerline"
    assert len(proj.operations) == 3

    strategies = [op.strategy for op in proj.operations]
    assert strategies == [
        RotaryStrategyType.ROTARY_ROUGHING,
        RotaryStrategyType.ROTARY_SPIRAL,
        RotaryStrategyType.ROTARY_REST_DETAIL,
    ]
    for op in proj.operations:
        assert op.enabled is True
        assert op.tool_id in tool_ids, f"Op {op.name} tool_id '{op.tool_id}' missing from shared library"

    # Verify serialization round-trip
    restored = RotaryProject.model_validate_json(proj.model_dump_json())
    assert restored == proj


# ---------------------------------------------------------------------------
# 2. Procedural Presets, Heightmap Wrapping, and STL Cylindrical Unwrapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset",
    ["fluted_column", "helical_ring", "knurled_cylinder", "chess_pawn"],
)
def test_all_procedural_rotary_presets_and_preview_pack(preset: str):
    tools = build_default_tools()
    proj = build_default_rotary_project(tools)
    proj.stock.grid_resolution = 0.25
    proj.source.source_type = "procedural"
    proj.source.procedural_preset = preset
    proj.source.relief_depth = 3.0

    grid = build_rotary_target_grid(proj)
    assert isinstance(grid, RotaryGrid)
    assert grid.radii.dtype == np.float32
    assert grid.n_theta >= 36 and grid.n_x >= 16
    assert np.all(np.isfinite(grid.radii))

    # Clamped safely above min_core_radius and not exceeding stock_radius
    assert float(grid.radii.min()) >= proj.stock.min_core_radius - 1e-4
    assert float(grid.radii.max()) <= grid.stock_radius + 1e-4

    # Must have actual carved relief variation inside the machinable zone
    mach_mask = (grid.x_coords >= grid.machinable_x_min) & (grid.x_coords <= grid.machinable_x_max)
    mach_radii = grid.radii[:, mach_mask]
    relief_span = float(mach_radii.max() - mach_radii.min())
    assert relief_span > 0.5, f"Preset '{preset}' produced nearly flat relief (span={relief_span:.4f}mm)"

    # Chuck and tailstock margins stay at full stock_radius
    if proj.stock.chuck_margin_x > 1.0:
        chuck_mask = grid.x_coords < (grid.machinable_x_min - 0.5)
        if np.any(chuck_mask):
            assert np.allclose(grid.radii[:, chuck_mask], grid.stock_radius, atol=1e-3)

    # Preview packing decodes cleanly back to float32 array of shape (n_theta, n_x)
    packed = pack_rotary_grid_preview(grid, max_theta=90, max_x=120)
    assert packed["n_theta"] <= 90 and packed["n_x"] <= 120
    raw = base64.b64decode(packed["radii_b64"])
    arr = np.frombuffer(raw, dtype="<f4").reshape(packed["n_theta"], packed["n_x"])
    assert np.all(np.isfinite(arr))
    assert packed["min_r"] == pytest.approx(float(arr.min()), abs=1e-3)
    assert packed["max_r"] == pytest.approx(float(arr.max()), abs=1e-3)


def test_heightmap_wrapping_and_periodic_smoothing():
    tools = build_default_tools()
    proj = build_default_rotary_project(tools)
    proj.stock.grid_resolution = 0.25
    proj.source = RotarySourceSetup(
        source_type="heightmap",
        source_filename="wave.png",
        relief_depth=2.5,
        wrap_repeats=2,
        angle_offset_deg=45.0,
        smoothing_sigma=1.5,
    )
    png_bytes = _make_rotary_heightmap_png_bytes()
    grid = build_rotary_target_grid(proj, raw_bytes=png_bytes, filename="wave.png")

    mach_mask = (grid.x_coords >= grid.machinable_x_min) & (grid.x_coords <= grid.machinable_x_max)
    mach_radii = grid.radii[:, mach_mask]
    assert float(mach_radii.max() - mach_radii.min()) > 0.8

    # Seam continuity across 0°/360° boundary (row 0 vs row -1)
    seam_diff = float(np.abs(mach_radii[0] - mach_radii[-1]).mean())
    interior_diff = float(np.abs(mach_radii[1] - mach_radii[0]).mean())
    assert seam_diff <= max(interior_diff * 2.5, 0.15), (
        f"Seam discontinuity across 0/360: seam_diff={seam_diff:.4f}, interior_diff={interior_diff:.4f}"
    )

    # Periodic Gaussian smooth preserves seam continuity on a step placed at theta=0
    n_t, n_x = 64, 32
    test_field = np.zeros((n_t, n_x), dtype=np.float32)
    test_field[0, :] = 10.0
    test_field[-1, :] = 10.0
    smoothed = periodic_gaussian_smooth(test_field, sigma=2.0)
    assert smoothed.shape == test_field.shape
    assert np.allclose(smoothed[0, :], smoothed[-1, :], atol=1e-4)
    assert float(smoothed[1, 16]) == pytest.approx(float(smoothed[-2, 16]), abs=1e-4)


def test_stl_mesh_cylindrical_unwrapping():
    tools = build_default_tools()
    proj = build_default_rotary_project(tools)
    proj.stock.diameter = 26.0
    proj.stock.length = 50.0
    proj.stock.grid_resolution = 0.30
    proj.source = RotarySourceSetup(
        source_type="mesh",
        source_filename="ribbed_cylinder.stl",
        relief_depth=3.0,
        mesh_axis="X",
    )
    stl_bytes = _make_rotary_cylinder_stl_bytes(length=40.0, base_radius=10.0, lobe_amp=2.0, n_lobes=4)
    grid = build_rotary_target_grid(proj, raw_bytes=stl_bytes, filename="ribbed_cylinder.stl")

    mach_mask = (grid.x_coords >= grid.machinable_x_min) & (grid.x_coords <= grid.machinable_x_max)
    mach_radii = grid.radii[:, mach_mask]
    assert np.all(np.isfinite(mach_radii))
    assert float(mach_radii.min()) >= proj.stock.min_core_radius - 1e-4
    assert float(mach_radii.max() - mach_radii.min()) > 1.0, "STL unwrapping lost radial lobe modulation!"


# ---------------------------------------------------------------------------
# 3. Rust/GPU Engine Integration & Periodic 0°/360° Seam-Free Kernels
# ---------------------------------------------------------------------------


def test_rust_gpu_backend_and_periodic_seam_free_kernels():
    info = get_backend_info()
    assert isinstance(info, dict)
    assert "rust" in info and "gpu_available" in info
    assert isinstance(info["rust"], bool)
    assert isinstance(info["gpu_available"], bool)

    # Build a cylinder with a raised boss straddling the 0°/360° seam (theta near 0 and near 360)
    stock = RotaryStockSetup(diameter=24.0, length=40.0, chuck_margin_x=4.0, tailstock_margin_x=4.0, grid_resolution=0.25)
    proj = RotaryProject(stock=stock, source=RotarySourceSetup(source_type="procedural", procedural_preset="fluted_column"))
    grid = build_rotary_target_grid(proj)

    n_theta, n_x = grid.shape
    radii = np.full((n_theta, n_x), 9.0, dtype=np.float32)
    # Place a symmetric boss centered right on the 0°/360° wrap boundary
    x_mid = n_x // 2
    radii[0:4, x_mid - 4 : x_mid + 5] = 11.5
    radii[n_theta - 4 : n_theta, x_mid - 4 : x_mid + 5] = 11.5

    ball_tool = ToolDefinition(id="tb", name="2.0 Ball", tool_number=2, tool_type=ToolType.BALL, diameter=2.0)
    kernel = build_tool_kernel(ball_tool, grid.ds)

    z_cl = compute_rotary_contact_z(radii, kernel, grid.ds)
    assert z_cl.shape == radii.shape
    assert np.all(np.isfinite(z_cl))
    # Row 0 and row -1 are mirror-symmetric across the seam -> contact Z must match
    assert np.allclose(z_cl[0, :], z_cl[-1, :], atol=1e-3), (
        f"compute_rotary_contact_z broke periodicity across 0°/360° seam: max diff={np.abs(z_cl[0]-z_cl[-1]).max()}"
    )

    ach = compute_rotary_achievable_surface(z_cl, kernel, grid.ds)
    assert ach.shape == radii.shape
    assert np.allclose(ach[0, :], ach[-1, :], atol=1e-3)

    # Stamp a circumferential cut crossing 355° -> 365° (wrapping across 0°/360°)
    vstock = np.full((n_theta, n_x), grid.stock_radius, dtype=np.float32)
    x_pos = float(grid.x_coords[x_mid])
    wrap_moves = [
        RotaryMove(x=x_pos, z=grid.stock_radius + 3.0, a=350.0, role=ROLE_RAPID),
        RotaryMove(x=x_pos, z=10.0, a=350.0, role=ROLE_PLUNGE),
    ] + [
        RotaryMove(x=x_pos, z=10.0, a=350.0 + float(k), role=ROLE_CUT)
        for k in range(1, 21)
    ]
    stamped = stamp_rotary_moves_into_stock(vstock, wrap_moves, grid, ball_tool)
    assert stamped.shape == vstock.shape
    # Both theta=0° (row 0) and theta=359° (row -1) at x_mid must be cut down near 10.0mm
    assert float(stamped[0, x_mid]) < 10.3, f"Stamping missed theta=0° seam: {stamped[0, x_mid]}"
    assert float(stamped[-1, x_mid]) < 10.3, f"Stamping missed theta=360° seam: {stamped[-1, x_mid]}"


# ---------------------------------------------------------------------------
# 4. All 4 Rotary Strategies & Virtual Stock Carryover
# ---------------------------------------------------------------------------


def test_all_four_rotary_strategies_and_virtual_stock_reduction():
    tools = build_default_tools()
    tools_by_id = {t.id: t for t in tools}
    proj = build_default_rotary_project(tools)
    proj.stock.diameter = 24.0
    proj.stock.length = 44.0
    proj.stock.grid_resolution = 0.25
    proj.source.procedural_preset = "fluted_column"
    proj.source.relief_depth = 2.8

    grid = build_rotary_target_grid(proj)
    stock0 = np.full(grid.shape, grid.stock_radius, dtype=np.float32)

    rough_op, spiral_op, rest_op = proj.operations
    axial_op = RotaryOperationParams(
        id="rotary_axial_test",
        name="Rotary Axial Finish",
        enabled=True,
        strategy=RotaryStrategyType.ROTARY_AXIAL,
        tool_id=spiral_op.tool_id,
        stepover=0.45,
        stepdown=0.40,
        stock_to_leave=0.0,
        rpm=spiral_op.rpm,
        feed_xy=spiral_op.feed_xy,
        feed_z=spiral_op.feed_z,
        smart_pre_relief=True,
    )

    # 1. Rotary Roughing
    res_rough = plan_rotary_operation(
        rough_op, tools_by_id[rough_op.tool_id], grid, stock0, proj.stock
    )
    assert len(res_rough.moves) > 20
    assert res_rough.stats.move_count == len(res_rough.moves)
    assert res_rough.stats.estimated_time_sec > 0.5
    assert res_rough.stats.estimated_time_sec < 36000.0
    assert float(res_rough.stock_after.mean()) < float(stock0.mean()) - 0.1
    assert all(math.isfinite(m.a) and math.isfinite(m.x) and math.isfinite(m.z) for m in res_rough.moves)

    # 2. Rotary Spiral Finish (chained from roughing virtual stock)
    res_spiral = plan_rotary_operation(
        spiral_op, tools_by_id[spiral_op.tool_id], grid, res_rough.stock_after, proj.stock
    )
    assert len(res_spiral.moves) > 50
    assert res_spiral.stats.estimated_time_sec > 0.5
    # Spiral advances continuously past 360 degrees
    max_a = max(m.a for m in res_spiral.moves)
    assert max_a > 360.0, f"Expected continuous multi-turn spiral A > 360°, got {max_a}"
    assert float(res_spiral.stock_after.mean()) <= float(res_rough.stock_after.mean())

    # 3. Rotary Axial Finish (tested from roughing virtual stock)
    res_axial = plan_rotary_operation(
        axial_op, tools_by_id[axial_op.tool_id], grid, res_rough.stock_after, proj.stock
    )
    assert len(res_axial.moves) > 30
    assert res_axial.stats.estimated_time_sec > 0.5
    assert float(res_axial.stock_after.mean()) < float(res_rough.stock_after.mean())

    # 4. Rotary Rest Detail (chained from spiral virtual stock)
    res_rest = plan_rotary_operation(
        rest_op, tools_by_id[rest_op.tool_id], grid, res_spiral.stock_after, proj.stock
    )
    assert res_rest.stats.estimated_time_sec >= 0.0
    assert res_rest.stock_after.shape == grid.shape
    assert float(res_rest.stock_after.mean()) <= float(res_spiral.stock_after.mean()) + 1e-4

    # Verify SOA move packing round-trip
    soa = pack_rotary_moves_soa(res_spiral.moves)
    assert soa["count"] == len(res_spiral.moves)
    xs = np.frombuffer(base64.b64decode(soa["x_b64"]), dtype="<f4")
    zs = np.frombuffer(base64.b64decode(soa["z_b64"]), dtype="<f4")
    a_vals = np.frombuffer(base64.b64decode(soa["a_b64"]), dtype="<f4")
    roles = np.frombuffer(base64.b64decode(soa["role_b64"]), dtype=np.uint8)
    assert len(xs) == len(zs) == len(a_vals) == len(roles) == len(res_spiral.moves)
    assert set(int(r) for r in np.unique(roles)).issubset({ROLE_RAPID, ROLE_PLUNGE, ROLE_CUT, ROLE_PRE_RELIEF})


# ---------------------------------------------------------------------------
# 5. Makera Z1 4-Axis G-Code Export
# ---------------------------------------------------------------------------


def test_makera_z1_rotary_gcode_modes_and_z_origins():
    tools = build_default_tools()
    tools_by_id = {t.id: t for t in tools}
    proj = build_default_rotary_project(tools)
    proj.stock.diameter = 24.0
    proj.stock.length = 40.0
    proj.stock.grid_resolution = 0.30
    proj.operations = proj.operations[:2]  # Rough + Spiral for fast G-code check

    grid = build_rotary_target_grid(proj)
    vstock = np.full(grid.shape, grid.stock_radius, dtype=np.float32)
    results = []
    for op in proj.operations:
        res = plan_rotary_operation(op, tools_by_id[op.tool_id], grid, vstock, proj.stock)
        vstock = res.stock_after.copy()
        results.append(res)

    # Mode A: m6_combined + g94_scaled + centerline Z-origin
    proj.post = RotaryPostConfig(tool_change_mode="m6_combined", feed_mode="g94_scaled")
    proj.stock.z_origin = "centerline"
    files_g94 = export_rotary_gcode(proj, results, tools_by_id)
    assert len(files_g94) == 1
    nc_g94 = next(iter(files_g94.values()))
    assert "G21 G90 G17" in nc_g94
    assert "G94" in nc_g94
    assert "G93" not in nc_g94
    assert "M6" in nc_g94
    assert "M30" in nc_g94
    assert re.search(r"\bA-?\d+\.\d+", nc_g94), "Expected A-axis words in G94 rotary G-code!"
    # Safe Z in centerline mode = stock_radius (12) + safe_z (5) = 17.0000
    assert "Z17.0000" in nc_g94

    # Mode B: separate_files + g93_inverse_time + surface Z-origin
    proj.post = RotaryPostConfig(tool_change_mode="separate_files", feed_mode="g93_inverse_time")
    proj.stock.z_origin = "surface"
    files_g93 = export_rotary_gcode(proj, results, tools_by_id)
    assert len(files_g93) == 2
    for fname, nc_g93 in files_g93.items():
        assert fname.endswith(".nc")
        assert "G93" in nc_g93
        assert "G94" in nc_g93  # Restores G94 before rapids & footer
        assert re.search(r"\bA-?\d+\.\d+", nc_g93), f"Missing A-axis words in {fname}"
        # Safe Z in surface mode = +safe_z = 5.0000
        assert "Z5.0000" in nc_g93
        # Cut Z values in surface mode must be negative (below stock outer surface)
        z_vals = [float(m.group(1)) for m in re.finditer(r"G1[^\n]*\bZ(-?\d+\.\d+)", nc_g93)]
        assert z_vals and min(z_vals) < 0.0, f"Expected negative surface-origin cut Z in {fname}"


# ---------------------------------------------------------------------------
# 6. FastAPI TestClient Integration Tests
# ---------------------------------------------------------------------------


def test_rotary_fastapi_endpoints_streaming_and_shared_tools_sync():
    client = TestClient(app)

    # 1. GET /rotary serves HTML UI
    r_page = client.get("/rotary")
    assert r_page.status_code == 200
    assert "text/html" in r_page.headers["content-type"]
    assert "rotary" in r_page.text.lower()

    # 2. Backend info
    r_info = client.get("/api/rotary/backend-info")
    assert r_info.status_code == 200
    binfo = r_info.json()
    assert "rust" in binfo and "gpu_available" in binfo

    # 3. GET & POST /api/rotary/project
    r_get = client.get("/api/rotary/project")
    assert r_get.status_code == 200
    data = r_get.json()
    assert "project" in data and "backend" in data
    proj = data["project"]
    proj["name"] = "Pytest Rotary Column"
    proj["stock"]["grid_resolution"] = 0.25
    proj["stock"]["length"] = 42.0

    r_post = client.post("/api/rotary/project", json=proj)
    assert r_post.status_code == 200
    assert r_post.json()["project"]["name"] == "Pytest Rotary Column"

    # 4. POST /api/rotary/preview
    r_prev = client.post("/api/rotary/preview", json=proj)
    assert r_prev.status_code == 200
    prev = r_prev.json()
    assert "grid" in prev
    assert prev["grid"]["n_theta"] > 0 and prev["grid"]["n_x"] > 0
    assert len(prev["grid"]["radii_b64"]) > 64

    # 5. Upload PNG heightmap & STL mesh, then reset to procedural
    png_bytes = _make_rotary_heightmap_png_bytes(64, 32)
    r_png = client.post(
        "/api/rotary/upload-source",
        files={"file": ("bands.png", png_bytes, "image/png")},
    )
    assert r_png.status_code == 200
    assert r_png.json()["source_type"] == "heightmap"

    stl_bytes = _make_rotary_cylinder_stl_bytes(n_theta=24, n_x=8)
    r_stl = client.post(
        "/api/rotary/upload-source",
        files={"file": ("part.stl", stl_bytes, "application/sla")},
    )
    assert r_stl.status_code == 200
    assert r_stl.json()["source_type"] == "mesh"

    r_reset = client.post("/api/rotary/reset-procedural", json={"preset": "helical_ring"})
    assert r_reset.status_code == 200
    assert r_reset.json()["project"]["source"]["source_type"] == "procedural"
    assert r_reset.json()["project"]["source"]["procedural_preset"] == "helical_ring"

    # 6. Shared /api/tools sync: add a custom tool and use it in a rotary operation
    tools_before = client.get("/api/tools").json()["tools"]
    custom_tool = {
        "id": "rotary_custom_ball_15",
        "name": "1.5mm Custom Rotary Ball",
        "tool_number": 9,
        "tool_type": "ball",
        "diameter": 1.5,
        "flutes": 2,
        "default_rpm": 14000,
        "default_feed_xy": 320.0,
        "default_feed_z": 100.0,
        "default_stepdown": 0.3,
        "default_stepover": 0.2,
    }
    r_tools = client.post("/api/tools", json={"tools": tools_before + [custom_tool]})
    assert r_tools.status_code == 200

    proj_sync = client.get("/api/rotary/project").json()["project"]
    proj_sync["stock"]["grid_resolution"] = 0.28
    proj_sync["operations"][1]["tool_id"] = "rotary_custom_ball_15"

    # 7. Streaming NDJSON toolpath generation
    events = []
    with client.stream("POST", "/api/rotary/generate-toolpaths-stream", json=proj_sync) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line and line.strip():
                events.append(json.loads(line))

    event_types = [e["event"] for e in events]
    assert "progress" in event_types
    assert event_types.count("op_result") == 3
    assert event_types[-1] == "done"

    done_evt = events[-1]
    assert done_evt["ops_count"] == 3
    assert done_evt["total_cycle_time_sec"] > 0.0

    op_evts = [e for e in events if e["event"] == "op_result"]
    assert op_evts[1]["tool_name"] == "1.5mm Custom Rotary Ball"
    for oe in op_evts:
        assert "stock_grid" in oe and "moves" in oe and "stats" in oe
        assert oe["moves"]["count"] >= 0

    # 8. Export G-code (JSON preview) & download-gcode (.nc and .zip)
    r_exp = client.post("/api/rotary/export-gcode", json={"project": proj_sync, "only_cached": True})
    assert r_exp.status_code == 200
    exp_data = r_exp.json()
    assert len(exp_data["files"]) == 1
    assert "T9 M6" in exp_data["files"][0]["content"]
    assert re.search(r"\bA-?\d+\.\d+", exp_data["files"][0]["content"])

    r_dl_single = client.post("/api/rotary/download-gcode", json={"project": proj_sync, "only_cached": True})
    assert r_dl_single.status_code == 200
    assert ".nc" in r_dl_single.headers.get("content-disposition", "")

    proj_sep = json.loads(json.dumps(proj_sync))
    proj_sep["post"]["tool_change_mode"] = "separate_files"
    r_dl_zip = client.post("/api/rotary/download-gcode", json={"project": proj_sep, "only_cached": True})
    assert r_dl_zip.status_code == 200
    assert "application/zip" in r_dl_zip.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(r_dl_zip.content), "r") as zf:
        names = zf.namelist()
        assert len(names) >= 2
        assert all(n.endswith(".nc") for n in names)


def test_rotary_smart_caching_subset_export_z_offset_and_bundle():
    client = TestClient(app)

    def _stream_gen(payload: dict):
        evts = []
        with client.stream("POST", "/api/rotary/generate-toolpaths-stream", json=payload) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line and line.strip():
                    evts.append(json.loads(line))
        return evts

    proj = client.get("/api/rotary/project").json()["project"]
    proj["stock"]["grid_resolution"] = 0.28
    proj["stock"]["length"] = 40.0

    # 1. Force full compute -> 0 reused, 3 computed
    ev1 = _stream_gen({"project": proj, "force_regenerate": True})
    done1 = ev1[-1]
    assert done1["event"] == "done"
    assert done1["reused_op_ids"] == []
    assert len(done1["computed_op_ids"]) == 3

    # 2. Re-run with identical project -> all 3 reused from cache!
    ev2 = _stream_gen({"project": proj, "force_regenerate": False})
    done2 = ev2[-1]
    assert len(done2["reused_op_ids"]) == 3
    assert done2["computed_op_ids"] == []
    op_ev2 = [e for e in ev2 if e["event"] == "op_result"]
    assert all(e["cached"] is True for e in op_ev2)

    # 3. Edit Op 2 (index 1) -> Op 1 reused, Op 2 & Op 3 recomputed!
    proj_mod = json.loads(json.dumps(proj))
    proj_mod["operations"][1]["stepover"] = round(float(proj_mod["operations"][1]["stepover"]) * 1.25, 4)
    ev3 = _stream_gen({"project": proj_mod, "force_regenerate": False})
    done3 = ev3[-1]
    assert done3["reused_op_ids"] == [proj_mod["operations"][0]["id"]]
    assert done3["computed_op_ids"] == [proj_mod["operations"][1]["id"], proj_mod["operations"][2]["id"]]

    # 4. Subset export (only Op 2) + Z-offset (-0.25mm) without regenerating
    op2_id = proj_mod["operations"][1]["id"]
    r_sub_0 = client.post(
        "/api/rotary/export-gcode",
        json={"project": proj_mod, "only_cached": True, "selected_op_ids": [op2_id], "z_offset": 0.0},
    )
    r_sub_off = client.post(
        "/api/rotary/export-gcode",
        json={"project": proj_mod, "only_cached": True, "selected_op_ids": [op2_id], "z_offset": -0.25},
    )
    assert r_sub_0.status_code == 200 and r_sub_off.status_code == 200
    nc_0 = r_sub_0.json()["files"][0]["content"]
    nc_off = r_sub_off.json()["files"][0]["content"]
    assert "Z-Offset : -0.2500mm" in nc_off
    assert proj_mod["operations"][1]["name"] in nc_off
    assert proj_mod["operations"][0]["name"] not in nc_off
    z0_vals = [float(m.group(1)) for m in re.finditer(r"G1[^\n]*\bZ(-?\d+\.\d+)", nc_0)]
    zoff_vals = [float(m.group(1)) for m in re.finditer(r"G1[^\n]*\bZ(-?\d+\.\d+)", nc_off)]
    assert z0_vals and len(z0_vals) == len(zoff_vals)
    assert np.allclose(np.array(zoff_vals) - np.array(z0_vals), -0.25, atol=1e-3)

    # 5. Project Export (.json and .zip) & Import round-trip
    r_exp_json = client.post("/api/rotary/project/export?fmt=json", json=proj_mod)
    assert r_exp_json.status_code == 200
    assert ".json" in r_exp_json.headers.get("content-disposition", "")

    r_exp_zip = client.post("/api/rotary/project/export?fmt=zip", json=proj_mod)
    assert r_exp_zip.status_code == 200
    assert "application/zip" in r_exp_zip.headers["content-type"]

    r_imp = client.post(
        "/api/rotary/project/import",
        files={"file": ("saved_rotary.zip", r_exp_zip.content, "application/zip")},
    )
    assert r_imp.status_code == 200
    imp_data = r_imp.json()
    assert imp_data["project"]["name"] == proj_mod["name"]
    assert imp_data["grid"]["n_theta"] > 0

