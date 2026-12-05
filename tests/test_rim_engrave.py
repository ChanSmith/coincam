"""Tests for rim_only overlays in target_z / /api/preview-relief and StrategyType.RIM_ENGRAVE."""

import base64
import numpy as np
from fastapi.testclient import TestClient

from coincam.geometry import build_target_surface_z, create_coin_grid
from coincam.models import (
    BlankSetup,
    CoinProject,
    OperationParams,
    OverlayLayer,
    SideReliefSetup,
    StrategyType,
    ToolDefinition,
    ToolType,
)
from coincam.server import SESSION, app, build_default_project, clone_operations_for_side
from coincam.toolpath import MOVE_KIND_CUT, plan_operation


def _vbit_010_60deg() -> ToolDefinition:
    return ToolDefinition(
        id="t14_vbit_010_60deg",
        name="0.1mm×60° Engraving Bit (Metal)",
        tool_number=14,
        tool_type=ToolType.V_ENGRAVE,
        diameter=3.175,
        tip_diameter=0.10,
        included_angle_deg=60.0,
        flute_length=12.0,
    )


def test_rim_only_sin_x_modifies_target_z_and_preview_relief(monkeypatch):
    """
    `sin(x)` function overlay with `mask_mode='rim_only'` must modify `target_z`
    strictly on the rim annulus (in both relief and anisotropic modes) and appear
    in `/api/preview-relief` `target_z_b64`.
    """
    blank = BlankSetup(diameter=30.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.15)
    grid = create_coin_grid(blank)
    norm = np.full(grid.shape, 0.25, dtype=np.float32)

    base_setup = SideReliefSetup(
        source_type="procedural",
        surface_mode="relief",
        face_depth=0.10,
        top_offset=0.10,
        relief_depth=0.50,
        add_coin_rim=True,
        rim_width=2.5,
        rim_height_ratio=1.0,
    )
    rim_layer = OverlayLayer(
        id="ov_rim_sin",
        name="Rim Sine",
        enabled=True,
        source_type="function",
        mode="simple",
        code="sin(x)",
        blend="subtract",
        depth_mm=0.15,
        mask_mode="rim_only",
    )
    setup_with_rim = base_setup.model_copy(update={"func_overlays": [rim_layer]})

    z_base = build_target_surface_z(norm, grid, base_setup)
    z_rim = build_target_surface_z(norm, grid, setup_with_rim)

    r_outer = grid.cut_radius
    r_inner = r_outer - base_setup.rim_width
    rim_mask = grid.cut_mask & (grid.radius_map >= r_inner + 0.1) & (grid.radius_map <= r_outer - 0.1)
    inner_mask = grid.cut_mask & (grid.radius_map < r_inner - 0.1)

    # Interior must be completely untouched
    assert np.allclose(z_rim[inner_mask], z_base[inner_mask], atol=1e-6)
    # Rim must be debossed below flat rim top with clear sin(x) modulation
    rim_delta = z_base[rim_mask] - z_rim[rim_mask]
    assert float(rim_delta.max()) > 0.10
    assert float(z_rim[rim_mask].max() - z_rim[rim_mask].min()) > 0.10

    # Also verify anisotropic mode (proud rim AND flush rim)
    for top_off in (0.20, 0.0):
        aniso_setup = setup_with_rim.model_copy(
            update={"surface_mode": "anisotropic", "top_offset": top_off}
        )
        z_aniso = build_target_surface_z(norm, grid, aniso_setup)
        assert float(z_aniso[rim_mask].max() - z_aniso[rim_mask].min()) > 0.10

    # Verify `/api/preview-relief` returns target_z_b64 containing the rim_only engraving
    monkeypatch.setattr(SESSION, "_save_persisted_session", lambda **kwargs: None)
    orig_proj = SESSION.project
    try:
        proj = build_default_project()
        proj.blank = blank
        proj.obverse = setup_with_rim
        client = TestClient(app)
        resp = client.post(
            "/api/preview-relief",
            json={"project": proj.model_dump(mode="json"), "side": "obverse"},
        )
        assert resp.status_code == 200
        data = resp.json()
        raw = base64.b64decode(data["target_z_b64"])
        gw, gh = data["grid_width"], data["grid_height"]
        z_prev = np.frombuffer(raw, dtype=np.float32).reshape((gh, gw))
        xs = np.linspace(data["x_min"], data["x_max"], gw)
        ys = np.linspace(data["y_min"], data["y_max"], gh)
        xx, yy = np.meshgrid(xs, ys)
        rr = np.hypot(xx, yy)
        prev_rim = (rr >= r_inner + 0.15) & (rr <= r_outer - 0.15)
        assert float(z_prev[prev_rim].max() - z_prev[prev_rim].min()) > 0.08
    finally:
        SESSION.project = orig_proj


def test_rim_engrave_toolpath_cuts_strictly_on_rim_and_carves_stock():
    """
    `StrategyType.RIM_ENGRAVE` must generate non-empty cut moves strictly on the
    rim annulus (`r_inner <= r <= r_outer`), carve `remaining_stock` on the rim,
    and skip completely when the rim is already flat.
    """
    blank = BlankSetup(diameter=26.0, thickness=3.0, rim_margin=0.0, grid_resolution=0.12)
    grid = create_coin_grid(blank)
    norm = np.full(grid.shape, 0.2, dtype=np.float32)

    rim_layer = OverlayLayer(
        id="ov_rim_sin",
        name="Rim Sine",
        enabled=True,
        source_type="function",
        mode="simple",
        code="sin(x)",
        blend="subtract",
        depth_mm=0.12,
        mask_mode="rim_only",
    )
    side_setup = SideReliefSetup(
        source_type="procedural",
        surface_mode="relief",
        face_depth=0.10,
        top_offset=0.10,
        relief_depth=0.40,
        add_coin_rim=True,
        rim_width=2.0,
        rim_height_ratio=1.0,
        func_overlays=[rim_layer],
    )
    target_z = build_target_surface_z(norm, grid, side_setup)
    tool = _vbit_010_60deg()

    # Starting stock: already faced to -0.10 mm across the blank
    stock_before = np.full(grid.shape, -float(side_setup.face_depth), dtype=np.float32)

    op = OperationParams(
        id="obv_op_rim_engrave",
        name="Rim Engrave (0.1mm 60°)",
        enabled=True,
        tool_id=tool.id,
        strategy=StrategyType.RIM_ENGRAVE,
        stepover=0.08,
        max_stepdown=0.03,
        rpm=9000,
        feed_xy=300.0,
        feed_z=50.0,
        rest_threshold=0.01,
        skip_finished_areas=True,
        smart_multi_depth=True,
    )

    result = plan_operation(
        op=op,
        tool=tool,
        target_z=target_z,
        current_stock_z=stock_before,
        grid=grid,
        blank=blank,
        face_depth=side_setup.face_depth,
        side_setup=side_setup,
    )

    r_outer = grid.cut_radius
    r_inner = r_outer - side_setup.rim_width

    cut_mask_moves = result.move_kind == MOVE_KIND_CUT
    cut_xyz = result.move_xyz[cut_mask_moves]
    assert cut_xyz.shape[0] > 10, "Expected non-empty rim_engrave cut moves"

    # Every cut move must lie strictly on the rim annulus [r_inner, r_outer]
    cut_rs = np.hypot(cut_xyz[:, 0], cut_xyz[:, 1])
    assert float(cut_rs.min()) >= r_inner - 1e-3, f"Cut move inside rim inner radius: min r={float(cut_rs.min()):.4f} < {r_inner:.4f}"
    assert float(cut_rs.max()) <= r_outer + 1e-3, f"Cut move outside rim outer radius: max r={float(cut_rs.max()):.4f} > {r_outer:.4f}"

    # Remaining stock on the rim must be carved below the faced rim top
    rim_mask = grid.cut_mask & (grid.radius_map >= r_inner + 0.1) & (grid.radius_map <= r_outer - 0.1)
    inner_mask = grid.cut_mask & (grid.radius_map < r_inner - 0.3)
    assert float(result.stock_after[rim_mask].min()) < -float(side_setup.face_depth) - 0.05
    # Interior stock must be untouched
    assert np.allclose(result.stock_after[inner_mask], stock_before[inner_mask], atol=1e-5)

    # Flat rim (no rim_only overlay) with skip_finished_areas=True should emit 0 cut moves
    flat_setup = side_setup.model_copy(update={"func_overlays": []})
    flat_target = build_target_surface_z(norm, grid, flat_setup)
    flat_result = plan_operation(
        op=op,
        tool=tool,
        target_z=flat_target,
        current_stock_z=stock_before,
        grid=grid,
        blank=blank,
        face_depth=flat_setup.face_depth,
        side_setup=flat_setup,
    )
    flat_cuts = int((flat_result.move_kind == MOVE_KIND_CUT).sum())
    assert flat_cuts == 0, f"Expected 0 cut moves on already-flat rim, got {flat_cuts}"


def test_clone_operations_excludes_rim_engrave():
    """Cross-side operation syncing must exclude per-side `rim_engrave` operations."""
    proj = build_default_project()
    rim_op = OperationParams(
        id="obv_op_rim_engrave",
        name="Rim Engrave (0.1mm 60°)",
        enabled=True,
        tool_id="t14_vbit_010_60deg",
        strategy=StrategyType.RIM_ENGRAVE,
    )
    obv_ops = list(proj.operations_obverse) + [rim_op]
    rev_ops = clone_operations_for_side(obv_ops, "reverse", proj.reverse, proj.sync_common_relief)
    assert not any(o.strategy == StrategyType.RIM_ENGRAVE for o in rev_ops)
