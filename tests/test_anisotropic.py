from __future__ import annotations

import base64
import hashlib
import io
import math
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import coincam.server as server_mod
from coincam.gcode import export_side_gcode
from coincam.geometry import build_target_surface_z, create_coin_grid
from coincam.models import (
    BlankSetup,
    CoinProject,
    OperationParams,
    PostProcessorConfig,
    SideReliefSetup,
    StrategyType,
    ToolCategory,
    ToolType,
)
from coincam.server import (
    CACHE_DIR,
    WorkspaceSession,
    app,
    build_default_tools,
)
from coincam.toolpath import plan_operation


def _snapshot_real_cache_files() -> dict[str, tuple[int, str]]:
    """Record (size, sha256) of user files in `.coincam_cache` so pytest guarantees zero mutation."""
    snap: dict[str, tuple[int, str]] = {}
    if not CACHE_DIR.exists():
        return snap
    for name in (
        "project.json",
        "tools_library.json",
        "assets_meta.json",
        "asset_obverse.bin",
        "asset_reverse.bin",
        "aniso_images_meta.json",
    ):
        p = CACHE_DIR / name
        if p.exists():
            raw = p.read_bytes()
            snap[name] = (len(raw), hashlib.sha256(raw).hexdigest())
    return snap


@pytest.fixture(autouse=True)
def isolated_workspace_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate every test into a temporary cache directory so `.coincam_cache` is never touched."""
    before = _snapshot_real_cache_files()
    tmp_cache = tmp_path / "coincam_aniso_test_cache"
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


def test_default_diamond_drag_tools():
    """Verify both built-in Diamond Drag tools exist with exact spring, RPM, and stepdown presets."""
    tools = build_default_tools()
    by_id = {t.id: t for t in tools}

    assert "diamond_drag_rigid" in by_id
    assert "diamond_drag_spring" in by_id

    rigid = by_id["diamond_drag_rigid"]
    assert rigid.tool_type == ToolType.DIAMOND_DRAG
    assert rigid.category == ToolCategory.ENGRAVING
    assert rigid.spring_loaded is False
    assert rigid.default_rpm == 0
    assert rigid.default_stepdown == pytest.approx(0.03)

    spring = by_id["diamond_drag_spring"]
    assert spring.tool_type == ToolType.DIAMOND_DRAG
    assert spring.category == ToolCategory.ENGRAVING
    assert spring.spring_loaded is True
    assert spring.default_rpm == 0
    assert spring.default_stepdown == pytest.approx(0.50)


def test_gcode_spindle_off_for_diamond_drag_and_on_for_vbit():
    """
    Verify G-code export:
    - `diamond_drag_rigid` and `diamond_drag_spring` emit `M5` / Spindle OFF and ZERO `M3` commands.
    - Spinning V-bit on `anisotropic_engrave` emits `M3 S...`.
    """
    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.20)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    norm_relief = np.clip(0.5 + 0.4 * (xx / max(grid.cut_radius, 1.0)), 0.0, 1.0).astype(np.float32)
    setup = SideReliefSetup(
        surface_mode="anisotropic",
        add_coin_rim=False,
        face_depth=0.05,
        top_offset=0.05,
    )
    target_z = build_target_surface_z(norm_relief, grid, setup)
    stock0 = np.zeros(grid.shape, dtype=np.float32)

    all_tools = build_default_tools()
    tools_by_id = {t.id: t for t in all_tools}
    post = PostProcessorConfig(single_file=True, include_comments=True)

    # 1. Non-spinning Diamond Drag tools (both rigid and spring-loaded)
    for tid in ("diamond_drag_rigid", "diamond_drag_spring"):
        tool = tools_by_id[tid]
        op = OperationParams(
            id=f"op_{tid}",
            name=f"Aniso {tid}",
            tool_id=tid,
            strategy=StrategyType.ANISOTROPIC_ENGRAVE,
            stepover=0.45,
            rpm=0,
            feed_xy=600.0,
            feed_z=150.0,
            aniso_algorithm="stripe_phasor",
            aniso_engrave_depth_mm=0.03 if not tool.spring_loaded else 0.50,
            aniso_source="side_input",
        )
        res = plan_operation(
            op,
            tool,
            target_z,
            stock0,
            grid,
            blank,
            face_depth=setup.face_depth,
            side_setup=setup,
            norm_relief=norm_relief,
        )
        assert any(m.kind == "cut" for m in res.moves), f"Expected cutting moves for {tid}"

        proj = CoinProject(
            name=f"Test_{tid}",
            blank=blank,
            obverse=setup,
            tools=all_tools,
            operations_obverse=[op],
            post=post,
        )
        files = export_side_gcode(project=proj, side="obverse", op_results=[res])
        assert len(files) == 1
        nc = files[0].content
        assert "M5" in nc, f"Expected M5 spindle-off command for {tid}"
        assert "Spindle OFF" in nc, f"Expected Spindle OFF comment for {tid}"
        # Strip comments before checking for any M3 command
        code_lines = [line.split(";", 1)[0].strip() for line in nc.splitlines()]
        m3_lines = [ln for ln in code_lines if re.search(r"\bM0?3\b", ln)]
        assert len(m3_lines) == 0, f"Diamond Drag tool {tid} MUST NOT emit M3! Found: {m3_lines}"

    # 2. Spinning V-bit on anisotropic_engrave MUST emit M3 S...
    vbit = tools_by_id["t5_vbit_020_30deg"]
    op_v = OperationParams(
        id="op_aniso_vbit",
        name="Aniso V-Bit",
        tool_id=vbit.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.45,
        rpm=12000,
        feed_xy=300.0,
        feed_z=100.0,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=0.05,
        aniso_source="side_input",
    )
    res_v = plan_operation(
        op_v,
        vbit,
        target_z,
        stock0,
        grid,
        blank,
        face_depth=setup.face_depth,
        side_setup=setup,
        norm_relief=norm_relief,
    )
    assert any(m.kind == "cut" for m in res_v.moves)
    proj_v = CoinProject(
        name="Test_VBit_Aniso",
        blank=blank,
        obverse=setup,
        tools=all_tools,
        operations_obverse=[op_v],
        post=post,
    )
    files_v = export_side_gcode(project=proj_v, side="obverse", op_results=[res_v])
    nc_v = files_v[0].content
    assert re.search(r"\bS12000\s+M3\b|\bM3\s+S12000\b", nc_v), (
        "Spinning V-bit on anisotropic_engrave must emit S12000 M3 (or M3 S12000)!"
    )


@pytest.mark.parametrize("algorithm", ["stripe_phasor", "streamlines"])
@pytest.mark.parametrize(
    "mapping_mode,relight_enabled",
    [
        ("brightness", False),
        ("direct_angle", False),
        ("contour_flow", False),
        ("brightness", True),
    ],
)
def test_flat_anisotropic_side_algorithms_and_mapping_modes(
    algorithm: str,
    mapping_mode: str,
    relight_enabled: bool,
):
    """
    Verify Flat Anisotropic side (`surface_mode='anisotropic'`):
    - Both `stripe_phasor` and `streamlines` produce valid non-empty toolpaths.
    - Target surface sits at `-face_depth` (ignoring `top_offset`).
    - Cut Z matches `-face_depth - aniso_engrave_depth_mm` (NOT subtracting `top_offset`).
    - Works across `brightness`, `direct_angle`, `contour_flow`, and 3D relighting enabled.
    """
    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.20)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)
    # Smooth gradient + dome so gradients and relighting are non-degenerate
    norm_relief = np.clip(
        0.5 * (1.0 - rr / max(grid.cut_radius, 1.0)) + 0.35 * (xx / max(grid.cut_radius, 1.0)) + 0.25,
        0.0,
        1.0,
    ).astype(np.float32)

    face_depth = 0.10
    top_offset = 0.05
    engrave_depth = 0.03
    expected_z = -(face_depth + engrave_depth)

    setup = SideReliefSetup(
        source_type="mesh" if relight_enabled else "heightmap",
        surface_mode="anisotropic",
        add_coin_rim=False,
        face_depth=face_depth,
        top_offset=top_offset,
        relief_depth=0.60,
        aniso_mapping_mode=mapping_mode,
        aniso_light_azimuth_deg=90.0,
        aniso_relight_enabled=relight_enabled,
        aniso_relight_azimuth_deg=45.0,
        aniso_relight_elevation_deg=45.0,
    )
    target_z = build_target_surface_z(norm_relief, grid, setup)
    assert np.allclose(target_z[grid.cut_mask], -face_depth, atol=1e-5), (
        f"Flat anisotropic target_z should be -face_depth ({-face_depth}), got "
        f"[{target_z[grid.cut_mask].min():.4f}, {target_z[grid.cut_mask].max():.4f}]"
    )
    # Faced stock sits at -face_depth inside cut_mask
    stock0 = np.where(grid.cut_mask, np.float32(-face_depth), np.float32(0.0)).astype(np.float32)
    tool = {t.id: t for t in build_default_tools()}["diamond_drag_rigid"]

    op = OperationParams(
        id=f"op_{algorithm}_{mapping_mode}",
        name=f"Flat {algorithm} {mapping_mode}",
        tool_id=tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.45,
        rpm=0,
        feed_xy=600.0,
        feed_z=150.0,
        aniso_algorithm=algorithm,
        aniso_engrave_depth_mm=engrave_depth,
        aniso_depth_mod_mm=0.0,
        aniso_source="side_input",
    )

    res = plan_operation(
        op,
        tool,
        target_z,
        stock0,
        grid,
        blank,
        face_depth=face_depth,
        side_setup=setup,
        norm_relief=norm_relief,
    )

    cut_moves = [m for m in res.moves if m.kind == "cut"]
    assert len(cut_moves) > 0, f"No cut moves produced for {algorithm}/{mapping_mode}"
    for m in cut_moves:
        assert math.isfinite(m.x) and math.isfinite(m.y) and math.isfinite(m.z)
        assert abs(m.z - expected_z) < 1e-3, (
            f"Expected flat anisotropic cut Z={expected_z:.4f}, got {m.z:.4f}"
        )
    assert float(res.rest_thickness.max()) < 1e-4, (
        f"Expected zero rest thickness on faced flat anisotropic blank, got {float(res.rest_thickness.max()):.4f}"
    )


def test_hybrid_relief_anisotropic_background_stays_outside_relief():
    """
    Verify Hybrid Relief + Anisotropic Background (`surface_mode='relief'`,
    `aniso_region_mask='field_only'`, `aniso_clearance_mm=0.3`, `aniso_source='preset'`):
    cutting moves MUST stay strictly outside the raised relief region!
    """
    blank = BlankSetup(diameter=26.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.15)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)

    boss_radius = 5.0
    norm_relief = np.zeros(grid.shape, dtype=np.float32)
    norm_relief[rr <= boss_radius] = 1.0

    setup = SideReliefSetup(
        surface_mode="relief",
        add_coin_rim=False,
        face_depth=0.05,
        top_offset=0.05,
        relief_depth=0.60,
    )
    target_z = build_target_surface_z(norm_relief, grid, setup)
    stock0 = target_z.copy()
    tool = {t.id: t for t in build_default_tools()}["diamond_drag_rigid"]

    op = OperationParams(
        id="op_hybrid_bg",
        name="Hybrid Sunburst Background",
        tool_id=tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.40,
        rpm=0,
        feed_xy=600.0,
        feed_z=150.0,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=0.03,
        aniso_region_mask="field_only",
        aniso_field_threshold=0.08,
        aniso_clearance_mm=0.30,
        aniso_source="preset",
        aniso_preset="sunburst",
        aniso_preset_freq=6.0,
    )

    res = plan_operation(
        op,
        tool,
        target_z,
        stock0,
        grid,
        blank,
        face_depth=setup.face_depth,
        side_setup=setup,
        norm_relief=norm_relief,
    )

    cut_moves = [m for m in res.moves if m.kind == "cut"]
    assert len(cut_moves) > 0, "Expected non-empty background anisotropic cuts!"

    min_cut_r = min(math.hypot(m.x, m.y) for m in cut_moves)
    assert min_cut_r > boss_radius, (
        f"Hybrid field_only anisotropic cut entered raised relief boss (r={min_cut_r:.3f} <= {boss_radius})!"
    )


def test_anisotropic_api_preview_and_image_upload(isolated_workspace_cache: Path):
    """
    Verify FastAPI anisotropic endpoints (strictly isolated in `tmp_path`):
    - `GET /api/preview/anisotropic-field/obverse` returns valid base64 `theta_b64`, `mask_b64`, `luminance_b64`.
    - `POST /api/upload/aniso-image/obverse/<op_id>` accepts PNG upload, persists in temp cache, and updates op.
    """
    client = TestClient(app)

    # 1. Preview anisotropic field on default obverse side
    r_prev = client.get("/api/preview/anisotropic-field/obverse")
    assert r_prev.status_code == 200
    data = r_prev.json()
    w = int(data["width"])
    h = int(data["height"])
    assert w > 0 and h > 0
    assert w <= 257 and h <= 257

    for key in ("theta_b64", "mask_b64", "luminance_b64"):
        assert key in data and isinstance(data[key], str) and len(data[key]) > 0
        decoded = base64.b64decode(data[key])
        assert len(decoded) == w * h, f"{key} decoded length {len(decoded)} != {w * h}"

    assert data["surface_mode"] in ("relief", "anisotropic")
    assert data["mapping_mode"] in ("brightness", "direct_angle", "contour_flow")

    # 2. Add an anisotropic_engrave op and upload a separate anisotropic image to it
    proj = client.get("/api/project").json()
    op_id = "op_test_aniso_upload"
    proj["operations_obverse"].append(
        {
            "id": op_id,
            "name": "Aniso Image Test",
            "enabled": True,
            "tool_id": "diamond_drag_rigid",
            "strategy": "anisotropic_engrave",
            "stepover": 0.25,
            "rpm": 0,
            "feed_xy": 600.0,
            "feed_z": 150.0,
            "aniso_source": "image",
        }
    )
    assert client.post("/api/project", json=proj).status_code == 200

    # Create a 64x64 synthetic grayscale gradient PNG in memory
    grad = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    buf = io.BytesIO()
    Image.fromarray(grad, mode="L").save(buf, format="PNG")
    buf.seek(0)

    r_up = client.post(
        f"/api/upload/aniso-image/obverse/{op_id}",
        files={"file": ("sun_pattern.png", buf.read(), "image/png")},
    )
    assert r_up.status_code == 200
    up_data = r_up.json()
    assert up_data["ok"] is True
    assert up_data["side"] == "obverse"
    assert up_data["op_id"] == op_id
    assert up_data["filename"] == "sun_pattern.png"
    assert up_data["width"] == 64
    assert up_data["height"] == 64
    assert isinstance(up_data.get("thumbnail_png_b64"), str) and len(up_data["thumbnail_png_b64"]) > 0

    # Persisted strictly in temp cache
    assert (isolated_workspace_cache / "aniso_images_meta.json").exists()

    # Subsequent preview targeting this op_id succeeds with valid base64 buffers
    r_prev2 = client.get(f"/api/preview/anisotropic-field/obverse?op_id={op_id}")
    assert r_prev2.status_code == 200
    data2 = r_prev2.json()
    assert data2["op_id"] == op_id
    assert len(base64.b64decode(data2["theta_b64"])) == data2["width"] * data2["height"]


def test_flat_anisotropic_model_only_region_mask_toolpath_and_preview(isolated_workspace_cache: Path):
    """
    Verify Flat Anisotropic (`surface_mode='anisotropic'`) honors `aniso_region_mask='model_only'`,
    `aniso_field_threshold=0.20`, and `aniso_clearance_mm=0.0` in BOTH:
    - Toolpath generation (`plan_operation`): cuts exist inside bright center shape (`norm > 0.20`)
      and ZERO cuts occur in dark background (`norm <= 0.20`).
    - Preview endpoint (`GET /api/preview/anisotropic-field/obverse`): `mask == 0` in dark
      background and `mask == 255` inside the bright center shape.
    """
    # 1. Toolpath verification with synthetic dark-background + bright-center-shape norm_relief
    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.15)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    rr = np.hypot(xx, yy)

    shape_radius = 4.5
    norm_relief = np.zeros(grid.shape, dtype=np.float32)
    # Bright center shape (> 0.20) on dark background (0.0)
    norm_relief[rr <= shape_radius] = np.clip(
        0.55 + 0.35 * (xx[rr <= shape_radius] / shape_radius), 0.25, 1.0
    ).astype(np.float32)

    setup = SideReliefSetup(
        source_type="heightmap",
        surface_mode="anisotropic",
        add_coin_rim=False,
        face_depth=0.05,
        top_offset=0.0,
    )
    target_z = build_target_surface_z(norm_relief, grid, setup)
    stock0 = np.where(grid.cut_mask, np.float32(-setup.face_depth), np.float32(0.0)).astype(np.float32)
    tool = {t.id: t for t in build_default_tools()}["diamond_drag_rigid"]

    op = OperationParams(
        id="op_flat_aniso_model_only",
        name="Flat Aniso Model Only",
        tool_id=tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.35,
        rpm=0,
        feed_xy=600.0,
        feed_z=150.0,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=0.03,
        aniso_region_mask="model_only",
        aniso_field_threshold=0.20,
        aniso_clearance_mm=0.0,
        aniso_source="side_input",
    )

    res = plan_operation(
        op,
        tool,
        target_z,
        stock0,
        grid,
        blank,
        face_depth=setup.face_depth,
        side_setup=setup,
        norm_relief=norm_relief,
    )

    cut_moves = [m for m in res.moves if m.kind == "cut"]
    assert len(cut_moves) > 0, "Expected non-empty cuts inside bright center shape!"

    # Verify every cut point lies inside the bright shape (with tiny grid-interp tolerance)
    # and ZERO cuts occur in the dark background (r > shape_radius + dx)
    tol_mm = float(grid.dx) * 1.5
    bg_cuts = [m for m in cut_moves if math.hypot(m.x, m.y) > shape_radius + tol_mm]
    assert len(bg_cuts) == 0, (
        f"Expected ZERO cuts in dark background (r > {shape_radius + tol_mm:.2f}), "
        f"found {len(bg_cuts)} (max r={max(math.hypot(m.x, m.y) for m in bg_cuts):.3f})"
    )
    assert any(math.hypot(m.x, m.y) < shape_radius * 0.7 for m in cut_moves), (
        "Expected cuts well inside the bright center shape!"
    )

    # 2. API preview verification via /api/preview/anisotropic-field/obverse
    client = TestClient(app)
    # Create 128x128 synthetic PNG: dark background (0) + bright center disk (230)
    img_sz = 128
    yy_i, xx_i = np.mgrid[0:img_sz, 0:img_sz]
    cx = (img_sz - 1) * 0.5
    cy = (img_sz - 1) * 0.5
    rr_i = np.hypot(xx_i - cx, yy_i - cy)
    img_arr = np.where(rr_i <= img_sz * 0.18, 230, 0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_arr, mode="L").save(buf, format="PNG")
    buf.seek(0)

    r_up = client.post(
        "/api/upload-relief?side=obverse",
        files={"file": ("bright_shape.png", buf.read(), "image/png")},
    )
    assert r_up.status_code == 200

    proj = client.get("/api/project").json()
    proj["blank"]["diameter"] = 24.0
    proj["blank"]["rim_margin"] = 1.0
    proj["obverse"]["surface_mode"] = "anisotropic"
    proj["obverse"]["add_coin_rim"] = False
    proj["obverse"]["invert_z"] = False
    proj["operations_obverse"] = [
        {
            "id": "op_flat_aniso_preview",
            "name": "Flat Aniso Model Only Preview",
            "enabled": True,
            "tool_id": "diamond_drag_rigid",
            "strategy": "anisotropic_engrave",
            "stepover": 0.20,
            "rpm": 0,
            "feed_xy": 600.0,
            "feed_z": 150.0,
            "aniso_region_mask": "model_only",
            "aniso_field_threshold": 0.20,
            "aniso_clearance_mm": 0.0,
            "aniso_source": "side_input",
        }
    ]
    assert client.post("/api/project", json=proj).status_code == 200

    r_prev = client.get("/api/preview/anisotropic-field/obverse")
    assert r_prev.status_code == 200
    pdata = r_prev.json()
    assert pdata["surface_mode"] == "anisotropic"
    assert pdata["op_id"] == "op_flat_aniso_preview"

    pw = int(pdata["width"])
    ph = int(pdata["height"])
    mask_grid = np.frombuffer(base64.b64decode(pdata["mask_b64"]), dtype=np.uint8).reshape((ph, pw))
    pxs = np.linspace(float(pdata["x_min"]), float(pdata["x_max"]), pw)
    pys = np.linspace(float(pdata["y_min"]), float(pdata["y_max"]), ph)
    pxx, pyy = np.meshgrid(pxs, pys)
    prr = np.hypot(pxx, pyy)

    # Center of coin is inside the bright shape -> mask MUST be 255
    center_mask = mask_grid[prr <= 1.5]
    assert center_mask.size > 0
    assert np.all(center_mask == 255), (
        f"Expected mask == 255 inside bright center shape, got unique={np.unique(center_mask)}"
    )

    # Outer dark background ring (well outside shape, inside cut radius 11.0 mm) -> mask MUST be 0
    bg_mask = mask_grid[(prr >= 7.0) & (prr <= 10.0)]
    assert bg_mask.size > 0
    assert np.all(bg_mask == 0), (
        f"Expected mask == 0 in dark background, got unique={np.unique(bg_mask)}"
    )


def test_flat_anisotropic_proud_rim_recess_and_engrave_z():
    """
    Verify Proud Rim support on a Flat Anisotropic side (`surface_mode='anisotropic'`):
    - When `add_coin_rim=True`, `rim_width=1.5`, `top_offset=0.40`, `face_depth=0.10`:
      - Rim pixels (`r >= r_inner`) have `target_z == -0.10`.
      - Inner field pixels (`r < r_inner`) have `target_z == -0.50`.
      - `Anisotropic Engrave` (`engrave_depth=0.03`, `clearance=0.25`) cuts at `Z == -0.53`
        strictly inside `r < r_inner`, with all skim retracts safely above `-0.10`.
    - When `top_offset=0.0` with `add_coin_rim=True`, surface stays flush at `-0.10`
      and engrave cuts at `-0.13`.
    """
    blank = BlankSetup(
        diameter=24.0,
        thickness=3.0,
        rim_margin=1.0,
        grid_resolution=0.20,
        safe_z=3.0,
        skim_clearance=0.5,
    )
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    norm_relief = np.clip(0.5 + 0.4 * (xx / max(grid.cut_radius, 1.0)), 0.0, 1.0).astype(np.float32)

    face_depth = 0.10
    top_offset = 0.40
    rim_width = 1.5
    engrave_depth = 0.03
    clearance_mm = 0.25
    r_inner = grid.cut_radius - rim_width

    setup = SideReliefSetup(
        source_type="heightmap",
        surface_mode="anisotropic",
        add_coin_rim=True,
        rim_width=rim_width,
        face_depth=face_depth,
        top_offset=top_offset,
        relief_depth=0.60,
        aniso_mapping_mode="brightness",
    )
    target_z = build_target_surface_z(norm_relief, grid, setup)

    rim_mask = grid.cut_mask & (grid.radius_map >= r_inner)
    inner_mask = grid.cut_mask & (grid.radius_map < r_inner)
    assert np.any(rim_mask) and np.any(inner_mask)
    assert np.allclose(target_z[rim_mask], -face_depth, atol=1e-5), (
        f"Proud rim pixels should be at {-face_depth:.3f}, got "
        f"[{target_z[rim_mask].min():.4f}, {target_z[rim_mask].max():.4f}]"
    )
    assert np.allclose(target_z[inner_mask], -(face_depth + top_offset), atol=1e-5), (
        f"Recessed inner field pixels should be at {-(face_depth + top_offset):.3f}, got "
        f"[{target_z[inner_mask].min():.4f}, {target_z[inner_mask].max():.4f}]"
    )

    tool = {t.id: t for t in build_default_tools()}["diamond_drag_rigid"]
    op = OperationParams(
        id="op_proud_rim_aniso",
        name="Proud Rim Aniso",
        tool_id=tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.40,
        rpm=0,
        feed_xy=600.0,
        feed_z=150.0,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=engrave_depth,
        aniso_depth_mod_mm=0.0,
        aniso_region_mask="all",
        aniso_clearance_mm=clearance_mm,
        aniso_source="side_input",
    )
    stock0 = target_z.copy()
    res = plan_operation(
        op,
        tool,
        target_z,
        stock0,
        grid,
        blank,
        face_depth=face_depth,
        side_setup=setup,
        norm_relief=norm_relief,
    )

    cut_moves = [m for m in res.moves if m.kind == "cut"]
    assert len(cut_moves) > 0, "Expected cut moves inside recessed inner field"
    expected_cut_z = -(face_depth + top_offset + engrave_depth)
    for m in cut_moves:
        r = math.hypot(m.x, m.y)
        assert abs(m.z - expected_cut_z) < 1e-3, (
            f"Expected proud-rim aniso cut Z={expected_cut_z:.4f}, got {m.z:.4f}"
        )
        assert r <= r_inner - clearance_mm + grid.dx + 1e-3, (
            f"Cut move at r={r:.3f} intruded into proud rim wall (r_inner={r_inner:.3f}, clearance={clearance_mm:.3f})"
        )

    skim_moves = [m for m in res.moves if m.kind == "skim"]
    assert len(skim_moves) > 0, "Expected skim retract moves between grooves"
    for m in skim_moves:
        assert m.z > -face_depth + 1e-3, (
            f"Skim retract Z={m.z:.4f} MUST clear proud rim top ({-face_depth:.4f})"
        )

    # Flush case: top_offset == 0.0 -> flush at -face_depth, cut at -(face_depth + engrave_depth)
    setup_flush = setup.model_copy(update={"top_offset": 0.0})
    target_z_flush = build_target_surface_z(norm_relief, grid, setup_flush)
    assert np.allclose(target_z_flush[grid.cut_mask], -face_depth, atol=1e-5)
    res_flush = plan_operation(
        op,
        tool,
        target_z_flush,
        target_z_flush.copy(),
        grid,
        blank,
        face_depth=face_depth,
        side_setup=setup_flush,
        norm_relief=norm_relief,
    )
    cut_moves_flush = [m for m in res_flush.moves if m.kind == "cut"]
    assert len(cut_moves_flush) > 0
    for m in cut_moves_flush:
        assert abs(m.z - (-(face_depth + engrave_depth))) < 1e-3


def test_anisotropic_opt_plan_and_deep_optimizer_relink():
    """Verify `_generate_anisotropic_engrave` attaches `opt_plan` and `optimize_operation_result_deep` relinks cleanly."""
    from coincam.path_optimizer import (
        OptimizableChain,
        OptimizableGroup,
        OptimizablePlan,
        optimize_operation_result_deep,
    )

    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.15)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    norm_relief = np.clip(0.5 + 0.5 * np.sin(xx * 0.5) * np.cos(yy * 0.5), 0.0, 1.0).astype(np.float32)

    setup = SideReliefSetup(
        source_type="heightmap",
        surface_mode="anisotropic",
        add_coin_rim=False,
        face_depth=0.05,
        top_offset=0.0,
    )
    target_z = build_target_surface_z(norm_relief, grid, setup)
    tool = {t.id: t for t in build_default_tools()}["diamond_drag_rigid"]
    op = OperationParams(
        id="op_aniso_opt",
        name="Aniso Opt Test",
        tool_id=tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.40,
        rpm=0,
        feed_xy=600.0,
        feed_z=150.0,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=0.03,
        aniso_stitch_tol_mm=0.0,
    )

    res = plan_operation(
        op, tool, target_z, target_z.copy(), grid, blank,
        face_depth=0.05, side_setup=setup, norm_relief=norm_relief,
    )
    assert res.opt_plan is not None
    assert res.opt_plan.mode == "anisotropic"
    assert res.opt_plan.skim_z > 0.0
    assert len(res.chains) >= 2

    # Scramble chain order artificially to guarantee deep optimizer finds a real rapid saving
    rng = np.random.default_rng(42)
    scrambled_chains = list(res.chains)
    rng.shuffle(scrambled_chains)
    from coincam.path_optimizer import _link_anisotropic_chains_into_moves_soa
    from coincam.toolpath import _compute_move_stats_numba
    from dataclasses import replace as dc_replace

    m_xyz, m_kind, m_role, m_feed = _link_anisotropic_chains_into_moves_soa(
        scrambled_chains, res.opt_plan.safe_z, res.opt_plan.skim_z, op.feed_xy, op.feed_z
    )
    cd, pcd, mcd, pd, rd = _compute_move_stats_numba(m_xyz, m_kind, m_role)
    scrambled_stats = dc_replace(res.stats, rapid_distance_mm=round(float(rd), 1))
    scrambled_plan = OptimizablePlan(
        groups=[
            OptimizableGroup(
                pass_group=0,
                priority=0,
                role="finish",
                chains=[OptimizableChain.from_cut_chain(c) for c in scrambled_chains],
                allow_reorder=True,
            )
        ],
        safe_z=res.opt_plan.safe_z,
        skim_clearance=blank.skim_clearance,
        feed_xy=op.feed_xy,
        feed_z=op.feed_z,
        op=op,
        blank=blank,
        tool_diameter=tool.diameter,
        mode="anisotropic",
        skim_z=res.opt_plan.skim_z,
    )
    scrambled_res = dc_replace(
        res,
        chains=scrambled_chains,
        stats=scrambled_stats,
        move_xyz=m_xyz,
        move_kind=m_kind,
        move_role=m_role,
        move_feed=m_feed,
        opt_plan=scrambled_plan,
    )

    opt_out = optimize_operation_result_deep(scrambled_res, time_budget_s=1.0)
    assert opt_out is not None
    assert opt_out["saved_rapid_mm"] > 0.5
    new_res = opt_out["result"]
    assert new_res.op_id == op.id
    assert new_res.move_feed is not None
    assert new_res.move_feed.shape[0] == new_res.move_xyz.shape[0]
    assert new_res.stats.rapid_distance_mm < scrambled_res.stats.rapid_distance_mm


def test_two_image_flip_anisotropic_field_and_upload_endpoint(isolated_workspace_cache: Path):
    """Verify two_image_flip field computation (Rust + NumPy fallback) and POST /api/upload/aniso-image-b/{side}."""
    from coincam.toolpath import _compute_two_image_flip_field_py, compute_anisotropic_field

    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.20)
    grid = create_coin_grid(blank)
    xx, yy = np.meshgrid(grid.xs, grid.ys)

    # Image A bright on left half, Image B bright on right half, dark in bottom-center
    img_a = np.where(xx < 0.0, 0.9, 0.02).astype(np.float32)
    img_b = np.where(xx >= 0.0, 0.9, 0.02).astype(np.float32)
    img_a[yy < -6.0] = 0.01
    img_b[yy < -6.0] = 0.01

    for flip_mode in ("adaptive_interleaved", "smooth_blend"):
        setup = SideReliefSetup(
            source_type="heightmap",
            surface_mode="anisotropic",
            aniso_mapping_mode="two_image_flip",
            aniso_flip_mode=flip_mode,
            aniso_flip_cell_mm=0.50,
            aniso_flip_angle_a_deg=0.0,
            aniso_flip_angle_b_deg=90.0,
            aniso_flip_dark_thresh=0.08,
            aniso_flip_skip_dark=True,
            add_coin_rim=False,
        )
        theta_rs, mask_rs, lum_rs = compute_anisotropic_field(
            img_a, grid, setup, aniso_image_b_norm=img_b
        )
        # Verify pure-NumPy fallback matches Rust output tightly
        base_mask = np.where(grid.cut_mask, np.uint8(1), np.uint8(0))
        theta_py, mask_py, lum_py = _compute_two_image_flip_field_py(
            img_a, img_b, base_mask, grid, setup
        )
        assert np.array_equal(mask_rs, mask_py)
        assert np.allclose(lum_rs, lum_py, atol=1e-4)
        # Active pixels should agree closely on angle (modulo pi)
        active = mask_rs > 0
        assert np.any(active)
        ang_diff = np.abs(np.sin(theta_rs[active] - theta_py[active]))
        assert float(np.max(ang_diff)) < 1e-3
        # Dark strip (yy < -6.0) must be masked out when skip_dark=True
        dark_in_cut = grid.cut_mask & (yy < -6.5)
        assert np.all(mask_rs[dark_in_cut] == 0)

    # Test HTTP upload endpoint & preview endpoint
    client = TestClient(app)
    img_bytes = io.BytesIO()
    Image.fromarray(np.full((64, 64), 200, dtype=np.uint8), mode="L").save(img_bytes, format="PNG")
    img_bytes.seek(0)

    r_up = client.post(
        "/api/upload/aniso-image-b/obverse",
        files={"file": ("second_angle.png", img_bytes.read(), "image/png")},
    )
    assert r_up.status_code == 200
    data = r_up.json()
    assert data["ok"] is True
    assert data["side"] == "obverse"
    assert data["filename"] == "second_angle.png"
    assert server_mod.SESSION.project.obverse.aniso_image_b_filename == "second_angle.png"
    assert "obverse:image_b" in server_mod.SESSION.aniso_images

    server_mod.SESSION.project.obverse.surface_mode = "anisotropic"
    server_mod.SESSION.project.obverse.aniso_mapping_mode = "two_image_flip"
    r_prev = client.get("/api/preview/anisotropic-field/obverse")
    assert r_prev.status_code == 200
    assert r_prev.json()["mapping_mode"] == "two_image_flip"


def test_text_overlay_rim_only_and_system_fonts(isolated_workspace_cache: Path):
    """Verify GET /api/system-fonts, POST /api/upload/overlay-text-raster, and rim_only post-rim compositing."""
    from coincam.models import OverlayLayer

    client = TestClient(app)

    # 1. GET /api/system-fonts
    r_fonts = client.get("/api/system-fonts")
    assert r_fonts.status_code == 200
    fonts = r_fonts.json()["fonts"]
    assert isinstance(fonts, list) and len(fonts) > 0
    assert len(fonts) == len({f.lower() for f in fonts}), "Font list must be deduplicated"

    # 2. POST /api/upload/overlay-text-raster/{side}/{layer_id}
    layer_id = "ov_rim_text"
    server_mod.SESSION.project.obverse.func_overlays = [
        OverlayLayer(
            id=layer_id,
            name="Rim Text",
            enabled=True,
            source_type="text",
            mask_mode="rim_only",
            blend="subtract",
            depth_mm=0.12,
            text_content="LIBERTY 2026",
            text_font="Georgia",
        )
    ]
    # Build a solid white 128x128 PNG raster
    png_buf = io.BytesIO()
    Image.fromarray(np.full((128, 128), 255, dtype=np.uint8), mode="L").save(png_buf, format="PNG")
    png_buf.seek(0)

    r_up = client.post(
        f"/api/upload/overlay-text-raster/obverse/{layer_id}",
        files={"file": ("rim_text.png", png_buf.read(), "image/png")},
    )
    assert r_up.status_code == 200
    up_body = r_up.json()
    assert up_body["ok"] is True
    assert up_body["layer_id"] == layer_id
    assert f"obverse:{layer_id}" in server_mod.SESSION.overlay_images

    # 3. Verify build_target_surface_z composites rim_only AFTER raised coin rim (subtract & add)
    blank = BlankSetup(diameter=30.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.20)
    grid = create_coin_grid(blank)
    norm_flat = np.zeros(grid.shape, dtype=np.float32)
    r_inner = float(grid.cut_radius) - 2.0  # rim_width=2.0 -> r_inner=13.0, r_cut=15.0
    rim_mask = grid.cut_mask & (grid.radius_map >= r_inner + 0.3) & (grid.radius_map <= float(grid.cut_radius) - 0.3)
    field_mask = grid.cut_mask & (grid.radius_map <= r_inner - 0.5)
    ov_imgs = {layer_id: np.ones((64, 64), dtype=np.float32)}

    # Subtract (deboss) on rim
    setup_sub = SideReliefSetup(
        add_coin_rim=True,
        rim_width=2.0,
        face_depth=0.20,
        top_offset=0.10,
        relief_depth=0.80,
        func_overlays=[
            OverlayLayer(
                id=layer_id,
                enabled=True,
                source_type="text",
                mask_mode="rim_only",
                blend="subtract",
                depth_mm=0.12,
            )
        ],
    )
    z_sub = build_target_surface_z(norm_flat, grid, setup_sub, overlay_images=ov_imgs)
    # Rim top is -0.20; debossed by 0.12 -> -0.32; inner field untouched at -(0.20+0.10+0.80) = -1.10
    assert np.allclose(z_sub[rim_mask], -0.32, atol=1e-3)
    assert np.allclose(z_sub[field_mask], -1.10, atol=1e-3)

    # Add (emboss) on rim
    setup_add = setup_sub.model_copy(
        update={
            "func_overlays": [
                setup_sub.func_overlays[0].model_copy(update={"blend": "add", "depth_mm": 0.10})
            ]
        }
    )
    z_add = build_target_surface_z(norm_flat, grid, setup_add, overlay_images=ov_imgs)
    # Rim top is -0.20; embossed by +0.10 -> -0.10; inner field untouched at -1.10
    assert np.allclose(z_add[rim_mask], -0.10, atol=1e-3)
    assert np.allclose(z_add[field_mask], -1.10, atol=1e-3)


def test_anisotropic_rim_only_toolpath_and_preview():
    """
    Verify `aniso_region_mask == "rim_only"`:
    1. On a Flat Anisotropic coin with a proud rim (`top_offset > 0`), cuts strictly on the
       rim annulus (`r_inner <= r <= r_outer`) at exact proud rim Z (`-face_depth - engrave_depth_mm`),
       NEVER down at the recessed inner floor (`-(face_depth + top_offset)`), with ZERO cuts in
       the inner field and `opt_plan` wired.
    2. Gracefully returns empty moves without crashing when clearance exceeds half rim width.
    3. `GET /api/preview/anisotropic-field/obverse` returns `mask == 255` on the rim annulus
       and `0` in the inner field.
    """
    blank = BlankSetup(diameter=28.0, thickness=3.0, rim_margin=0.5, grid_resolution=0.15)
    grid = create_coin_grid(blank)
    norm_flat = np.full(grid.shape, 0.5, dtype=np.float32)
    setup = SideReliefSetup(
        surface_mode="anisotropic",
        add_coin_rim=True,
        rim_width=2.2,
        face_depth=0.10,
        top_offset=0.35,  # recessed inner floor at -0.45, proud rim top at -0.10
    )
    target_z = build_target_surface_z(norm_flat, grid, setup)
    stock0 = np.full(grid.shape, -0.10, dtype=np.float32)

    tools_by_id = {t.id: t for t in build_default_tools()}
    drag_tool = tools_by_id["diamond_drag_rigid"]

    op_rim = OperationParams(
        id="obv_op_aniso_rim_only",
        name="Aniso Rim Only",
        enabled=True,
        tool_id=drag_tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.18,
        aniso_algorithm="stripe_phasor",
        aniso_engrave_depth_mm=0.04,
        aniso_depth_mod_mm=0.0,
        aniso_region_mask="rim_only",
        aniso_clearance_mm=0.15,
        aniso_source="preset",
        aniso_preset="sunburst",
        aniso_preset_freq=8.0,
        rpm=0,
        feed_xy=300.0,
        feed_z=60.0,
    )

    res = plan_operation(
        op=op_rim,
        tool=drag_tool,
        target_z=target_z,
        current_stock_z=stock0,
        grid=grid,
        blank=blank,
        face_depth=setup.face_depth,
        side_setup=setup,
        norm_relief=norm_flat,
    )

    r_outer = float(grid.cut_radius)  # 13.5
    r_inner = r_outer - float(setup.rim_width)  # 11.3
    cut_idx = np.flatnonzero(res.move_kind == 2)  # MoveKind.CUT == 2
    assert cut_idx.size > 20, f"expected >20 rim_only cut moves, got {cut_idx.size}"

    cut_xyz = res.move_xyz[cut_idx]
    cut_r = np.hypot(cut_xyz[:, 0], cut_xyz[:, 1])
    cut_z = cut_xyz[:, 2]

    # All cuts strictly on the rim annulus, ZERO cuts in the inner field
    assert float(cut_r.min()) >= r_inner - 0.15, f"cut leaked into inner field: min r={cut_r.min():.4f}, r_inner={r_inner:.4f}"
    assert float(cut_r.max()) <= r_outer + 0.15, f"cut exceeded r_outer: max r={cut_r.max():.4f}, r_outer={r_outer:.4f}"
    assert int(np.sum(cut_r < r_inner - 0.15)) == 0

    # Cuts at exact proud rim Z (-0.10 - 0.04 = -0.14), NOT recessed inner floor (-0.49)
    expected_z = -(setup.face_depth + op_rim.aniso_engrave_depth_mm)
    assert np.allclose(cut_z, expected_z, atol=1e-3), (
        f"expected cut Z={expected_z:.4f}, got range [{cut_z.min():.4f}, {cut_z.max():.4f}]"
    )
    assert res.opt_plan is not None and res.opt_plan.mode == "anisotropic"

    # Excessive clearance (> rim_width / 2) gracefully produces 0 cuts without crashing
    op_huge_clear = op_rim.model_copy(update={"aniso_clearance_mm": 5.0})
    res_empty = plan_operation(
        op=op_huge_clear,
        tool=drag_tool,
        target_z=target_z,
        current_stock_z=stock0,
        grid=grid,
        blank=blank,
        face_depth=setup.face_depth,
        side_setup=setup,
        norm_relief=norm_flat,
    )
    assert int(np.sum(res_empty.move_kind == 2)) == 0

    # Preview API: /api/preview/anisotropic-field/obverse returns mask == 255 on rim and 0 in inner field
    client = TestClient(app)
    with server_mod.SESSION._lock:
        server_mod.SESSION.project.blank = blank
        server_mod.SESSION.project.obverse = setup
        server_mod.SESSION.project.operations_obverse = [op_rim]

    resp = client.get("/api/preview/anisotropic-field/obverse", params={"op_id": op_rim.id})
    assert resp.status_code == 200
    body = resp.json()
    w, h = int(body["width"]), int(body["height"])
    mask_arr = np.frombuffer(base64.b64decode(body["mask_b64"]), dtype=np.uint8).reshape((h, w))
    xs = np.linspace(float(body["x_min"]), float(body["x_max"]), w)
    ys = np.linspace(float(body["y_min"]), float(body["y_max"]), h)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy)

    rim_mid = (rr >= r_inner + 0.5) & (rr <= r_outer - 0.5)
    inner_field = rr <= r_inner - 0.5
    assert np.any(rim_mid) and np.all(mask_arr[rim_mid] == 255), "expected mask == 255 on rim annulus"
    assert np.any(inner_field) and np.all(mask_arr[inner_field] == 0), "expected mask == 0 in inner field"


def test_anisotropic_blend_overlay_rim_only_flat_shimmer_and_toolpath(isolated_workspace_cache: Path):
    """
    Verify OverlayLayer.blend == "anisotropic" with `sin(x)` on `mask_mode="rim_only"`:
    - target_z stays completely flat on the rim (`max |z - (-face_depth)| < 1e-6`)
    - `/api/preview/anisotropic-field/obverse` produces varying theta with mask == 255 strictly on the rim
    - `anisotropic_engrave` generates non-empty toolpaths strictly on the rim annulus at `-face_depth - engrave_depth_mm`
    - `clone_operations_for_side` excludes `rim_only` anisotropic ops from cross-side cloning
    """
    from coincam.geometry import build_target_surface_z
    from coincam.models import OverlayLayer, ToolDefinition
    from coincam.server import clone_operations_for_side

    blank = BlankSetup(diameter=40.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    ov_layer = OverlayLayer(
        id="ov_aniso_sin_rim",
        name="Sin Rim Shimmer",
        enabled=True,
        source_type="function",
        mode="simple",
        code="sin(x)",
        params=[],
        blend="anisotropic",
        depth_mm=0.25,
        mask_mode="rim_only",
    )
    setup = SideReliefSetup(
        source_type="procedural",
        surface_mode="relief",
        add_coin_rim=True,
        rim_width=3.0,
        rim_height_ratio=1.0,
        face_depth=0.15,
        top_offset=0.10,
        relief_depth=0.80,
        aniso_mapping_mode="direct_angle",
        func_overlays=[ov_layer],
    )
    r_outer = float(grid.cut_radius)
    r_inner = r_outer - float(setup.rim_width)

    # 1. target_z must be completely flat on the rim at -face_depth
    norm_base = np.zeros(grid.shape, dtype=np.float32)
    target_z = build_target_surface_z(norm_base, grid, setup)
    rim_mask = grid.cut_mask & (grid.radius_map >= r_inner + 1e-4) & (grid.radius_map <= r_outer)
    assert np.any(rim_mask)
    max_rim_err = float(np.max(np.abs(target_z[rim_mask] - (-float(setup.face_depth)))))
    assert max_rim_err < 1e-6, f"blend='anisotropic' altered rim target_z: max_err={max_rim_err}"

    # 2. Preview API /api/preview/anisotropic-field/obverse produces varying theta & mask == 255 on rim
    drag_tool = ToolDefinition(
        id="diamond_drag_rigid",
        name="Diamond Drag Rigid",
        tool_type=ToolType.DIAMOND_DRAG,
        diameter=3.175,
        tip_diameter=0.1,
        included_angle_deg=90.0,
        default_rpm=0,
        default_feed_xy=350.0,
        default_feed_z=120.0,
    )
    op_rim = OperationParams(
        id="obv_op_aniso_rim",
        name="Anisotropic Rim (Diamond Drag)",
        enabled=True,
        tool_id=drag_tool.id,
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.20,
        rpm=0,
        feed_xy=350.0,
        feed_z=120.0,
        aniso_source="side_input",
        aniso_region_mask="rim_only",
        aniso_clearance_mm=0.10,
        aniso_engrave_depth_mm=0.03,
        aniso_drape_on_relief=False,
    )

    client = TestClient(app)
    with server_mod.SESSION._lock:
        server_mod.SESSION.project.blank = blank
        server_mod.SESSION.project.obverse = setup
        server_mod.SESSION.project.operations_obverse = [op_rim]

    resp = client.get("/api/preview/anisotropic-field/obverse")
    assert resp.status_code == 200
    body = resp.json()
    w, h = int(body["width"]), int(body["height"])
    theta_u8 = np.frombuffer(base64.b64decode(body["theta_b64"]), dtype=np.uint8).reshape((h, w))
    mask_arr = np.frombuffer(base64.b64decode(body["mask_b64"]), dtype=np.uint8).reshape((h, w))
    xs = np.linspace(float(body["x_min"]), float(body["x_max"]), w)
    ys = np.linspace(float(body["y_min"]), float(body["y_max"]), h)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy)

    rim_mid = (rr >= r_inner + 0.5) & (rr <= r_outer - 0.5)
    inner_field = rr <= r_inner - 0.5
    assert np.any(rim_mid) and np.all(mask_arr[rim_mid] == 255), "expected mask == 255 on rim annulus"
    assert np.any(inner_field) and np.all(mask_arr[inner_field] == 0), "expected mask == 0 in inner field"
    theta_rim = theta_u8[rim_mid]
    assert int(theta_rim.max()) - int(theta_rim.min()) >= 40, (
        f"expected varying theta from sin(x) on rim, got [{theta_rim.min()}, {theta_rim.max()}]"
    )

    # 3. anisotropic_engrave generates non-empty toolpaths strictly on the rim annulus at -face_depth - engrave_depth_mm
    stock0 = np.full(grid.shape, np.float32(-setup.face_depth), dtype=np.float32)
    res = plan_operation(
        op=op_rim,
        tool=drag_tool,
        target_z=target_z,
        current_stock_z=stock0,
        grid=grid,
        blank=blank,
        face_depth=setup.face_depth,
        side_setup=setup,
        norm_relief=norm_base,
    )
    assert res.move_xyz is not None and res.move_kind is not None
    cut_pts = res.move_xyz[res.move_kind == 2]
    assert cut_pts.shape[0] > 30, f"expected non-empty rim anisotropic cuts, got {cut_pts.shape[0]}"
    cut_r = np.hypot(cut_pts[:, 0], cut_pts[:, 1])
    cut_z = cut_pts[:, 2]
    assert float(cut_r.min()) >= r_inner - 0.15, f"cut leaked into inner field: min r={cut_r.min():.4f}"
    assert float(cut_r.max()) <= r_outer + 0.15, f"cut exceeded r_outer: max r={cut_r.max():.4f}"
    expected_z = -(setup.face_depth + op_rim.aniso_engrave_depth_mm)
    assert np.allclose(cut_z, expected_z, atol=1e-3), (
        f"expected cut Z={expected_z:.4f}, got [{cut_z.min():.4f}, {cut_z.max():.4f}]"
    )
    assert res.opt_plan is not None and res.opt_plan.mode == "anisotropic"

    # 4. clone_operations_for_side must exclude rim_only anisotropic ops
    cloned_rev = clone_operations_for_side([op_rim], "reverse")
    assert len(cloned_rev) == 0, "rim_only anisotropic_engrave op must not clone across sides"


def test_composite_anisotropic_preview_main_field_and_rim_overlay():
    """
    When a side has BOTH a main anisotropic texture (`surface_mode="anisotropic"`)
    AND a `rim_only` `blend="anisotropic"` overlay (`sin(x)`), `GET /api/preview/anisotropic-field/obverse`
    must composite BOTH regions:
    - `mask == 255` AND non-constant `theta` in the inner field (`r < r_inner`)
    - `mask == 255` AND non-constant `theta` in the rim annulus (`r_inner < r < r_outer`)
    """
    from coincam.models import OverlayLayer

    blank = BlankSetup(diameter=26.0, thickness=3.0, rim_margin=1.0, grid_resolution=0.25)
    grid = create_coin_grid(blank)
    r_outer = float(grid.cut_radius)
    rim_width = 3.0
    r_inner = r_outer - rim_width

    rim_ov = OverlayLayer(
        id="ov_rim_aniso_comp",
        name="Rim Sin(x)",
        enabled=True,
        source_type="function",
        mode="simple",
        code="sin(x)",
        params=[],
        blend="anisotropic",
        depth_mm=0.25,
        mask_mode="rim_only",
    )
    setup = SideReliefSetup(
        source_type="procedural",
        procedural_preset="star_emblem",
        surface_mode="anisotropic",
        add_coin_rim=True,
        rim_width=rim_width,
        rim_height_ratio=1.0,
        face_depth=0.15,
        top_offset=0.10,
        relief_depth=0.80,
        aniso_mapping_mode="direct_angle",
        func_overlays=[rim_ov],
    )

    client = TestClient(app)
    with server_mod.SESSION._lock:
        server_mod.SESSION.project.blank = blank
        server_mod.SESSION.project.obverse = setup
        server_mod.SESSION.project.operations_obverse = []

    resp = client.get("/api/preview/anisotropic-field/obverse")
    assert resp.status_code == 200
    body = resp.json()
    w, h = int(body["width"]), int(body["height"])
    theta_u8 = np.frombuffer(base64.b64decode(body["theta_b64"]), dtype=np.uint8).reshape((h, w))
    mask_arr = np.frombuffer(base64.b64decode(body["mask_b64"]), dtype=np.uint8).reshape((h, w))
    xs = np.linspace(float(body["x_min"]), float(body["x_max"]), w)
    ys = np.linspace(float(body["y_min"]), float(body["y_max"]), h)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.hypot(xx, yy)

    inner_field = rr <= r_inner - 0.5
    rim_mid = (rr >= r_inner + 0.5) & (rr <= r_outer - 0.5)
    assert np.any(inner_field) and np.all(mask_arr[inner_field] == 255), (
        "expected mask == 255 across inner field from surface_mode='anisotropic'"
    )
    assert np.any(rim_mid) and np.all(mask_arr[rim_mid] == 255), (
        "expected mask == 255 across rim annulus from rim_only blend='anisotropic' overlay"
    )
    theta_inner = theta_u8[inner_field]
    theta_rim = theta_u8[rim_mid]
    assert int(theta_inner.max()) - int(theta_inner.min()) >= 30, (
        f"expected non-constant theta in inner field, got [{theta_inner.min()}, {theta_inner.max()}]"
    )
    assert int(theta_rim.max()) - int(theta_rim.min()) >= 40, (
        f"expected non-constant theta on rim annulus, got [{theta_rim.min()}, {theta_rim.max()}]"
    )

    # Also verify with both an inner-field anisotropic_engrave op and a rim_only op:
    # - side-level preview (op_id=None) composites BOTH inner field and rim annulus
    # - specific op_id=<rim_op> isolates only the rim annulus
    op_inner = OperationParams(
        id="obv_op_aniso_inner",
        name="Aniso Inner",
        enabled=True,
        tool_id="diamond_drag_rigid",
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.25,
        rpm=0,
        feed_xy=350.0,
        feed_z=120.0,
        aniso_source="side_input",
        aniso_region_mask="all",
        aniso_clearance_mm=0.0,
    )
    op_rim = OperationParams(
        id="obv_op_aniso_rim",
        name="Aniso Rim",
        enabled=True,
        tool_id="diamond_drag_rigid",
        strategy=StrategyType.ANISOTROPIC_ENGRAVE,
        stepover=0.25,
        rpm=0,
        feed_xy=350.0,
        feed_z=120.0,
        aniso_source="side_input",
        aniso_region_mask="rim_only",
        aniso_clearance_mm=0.10,
    )
    with server_mod.SESSION._lock:
        server_mod.SESSION.project.operations_obverse = [op_inner, op_rim]

    resp_all = client.get("/api/preview/anisotropic-field/obverse")
    assert resp_all.status_code == 200
    body_all = resp_all.json()
    mask_all = np.frombuffer(base64.b64decode(body_all["mask_b64"]), dtype=np.uint8).reshape((h, w))
    theta_all = np.frombuffer(base64.b64decode(body_all["theta_b64"]), dtype=np.uint8).reshape((h, w))
    assert np.all(mask_all[inner_field] == 255)
    assert np.all(mask_all[rim_mid] == 255)
    assert int(theta_all[inner_field].max()) - int(theta_all[inner_field].min()) >= 30
    assert int(theta_all[rim_mid].max()) - int(theta_all[rim_mid].min()) >= 40

    resp_rim_only = client.get("/api/preview/anisotropic-field/obverse", params={"op_id": op_rim.id})
    assert resp_rim_only.status_code == 200
    body_rim = resp_rim_only.json()
    mask_rim_only = np.frombuffer(base64.b64decode(body_rim["mask_b64"]), dtype=np.uint8).reshape((h, w))
    assert np.all(mask_rim_only[rim_mid] == 255)
    assert np.all(mask_rim_only[inner_field] == 0)



