import math
import threading
import time
from typing import List

import numpy as np
import pytest

from coincam.geometry import CoinGrid, create_coin_grid
from coincam.models import BlankSetup, OperationParams, StrategyType, ToolDefinition, ToolType
from coincam.path_optimizer import (
    OptimizableChain,
    OptimizableGroup,
    OptimizablePlan,
    build_optimizable_plan,
    is_closed_loop,
    optimize_operation_result_deep,
)
from coincam.toolpath import (
    CutChain,
    OperationResult,
    OperationStats,
    _compute_move_stats_numba,
    _link_chains_into_moves_soa,
    _nn_order_numba,
    _order_chains_nearest_neighbor,
    plan_operation,
)


def _make_grid(diameter: float = 30.0, dx: float = 0.25) -> CoinGrid:
    blank = BlankSetup(diameter=diameter, thickness=3.0, rim_margin=1.0, grid_resolution=dx)
    return create_coin_grid(blank)


def _total_hop_xy(chains: List[CutChain]) -> float:
    total = 0.0
    for i in range(len(chains) - 1):
        ax, ay = float(chains[i].points[-1, 0]), float(chains[i].points[-1, 1])
        bx, by = float(chains[i + 1].points[0, 0]), float(chains[i + 1].points[0, 1])
        total += math.hypot(bx - ax, by - ay)
    return total


def _total_cut_len(chains: List[CutChain]) -> float:
    total = 0.0
    for ch in chains:
        pts = ch.points
        if pts.shape[0] >= 2:
            d = np.diff(pts.astype(np.float64), axis=0)
            total += float(np.sqrt((d * d).sum(axis=1)).sum())
    return total


def _make_closed_circle_chain(
    cx: float,
    cy: float,
    radius: float,
    z: float,
    start_angle: float = 0.0,
    n_pts: int = 32,
    role: str = "rough_layer",
    reversible: bool = False,
    pass_group: int = 0,
    priority: int = 1,
) -> CutChain:
    angles = np.linspace(start_angle, start_angle + 2.0 * math.pi, n_pts + 1, dtype=np.float32)
    pts = np.empty((n_pts + 1, 3), dtype=np.float32)
    pts[:, 0] = cx + radius * np.cos(angles)
    pts[:, 1] = cy + radius * np.sin(angles)
    pts[:, 2] = z
    pts[-1] = pts[0]
    return CutChain(
        role=role,  # type: ignore[arg-type]
        points=pts,
        reversible=reversible,
        decimate=False,
        priority=priority,
        pass_group=pass_group,
    )


def _build_synthetic_result(
    chains: List[CutChain],
    grid: CoinGrid,
    blank: BlankSetup,
    op: OperationParams,
    tool_diameter: float = 1.0,
) -> OperationResult:
    contact_z = np.zeros(grid.blank_mask.shape, dtype=np.float32)
    z_cl = np.full(grid.blank_mask.shape, -1.5, dtype=np.float32)
    move_xyz, move_kind, move_role = _link_chains_into_moves_soa(
        chains=chains,
        contact_z_before_op=contact_z,
        z_cl=z_cl,
        grid=grid,
        blank=blank,
        op=op,
    )
    cut_d, pre_d, main_d, plunge_d, rapid_d = _compute_move_stats_numba(move_xyz, move_kind, move_role)
    est_sec = ((cut_d / op.feed_xy) + (plunge_d / op.feed_z) + (rapid_d / 2500.0)) * 60.0 * 1.15
    stats = OperationStats(
        operation_id=op.id,
        operation_name=op.name,
        tool_name="Test Tool",
        strategy=op.strategy.value,
        cut_distance_mm=round(float(cut_d), 1),
        rapid_distance_mm=round(float(rapid_d), 1),
        plunge_distance_mm=round(float(plunge_d), 1),
        estimated_time_sec=round(float(est_sec), 1),
        pre_relief_passes=0,
        pre_relief_cut_mm=round(float(pre_d), 1),
        main_cut_mm=round(float(main_d), 1),
        air_cut_saved_pct=0.0,
        volume_removed_mm3=10.0,
        remaining_uncut_area_pct=5.0,
    )
    plan = build_optimizable_plan(
        chains=chains,
        contact_z_before_op=contact_z,
        z_cl=z_cl,
        grid=grid,
        blank=blank,
        op=op,
        tool_diameter=tool_diameter,
        min_group_chains=2,
    )
    assert plan is not None
    stock_after = np.zeros(grid.blank_mask.shape, dtype=np.float32)
    rest_thick = np.zeros(grid.blank_mask.shape, dtype=np.float32)
    return OperationResult(
        op_id=op.id,
        moves=None,
        chains=chains,
        stats=stats,
        stock_after=stock_after,
        rest_thickness=rest_thick,
        move_xyz=move_xyz,
        move_kind=move_kind,
        move_role=move_role,
        opt_plan=plan,
    )


def test_inline_two_opt_beats_or_equals_nn_and_respects_reversibility():
    rng = np.random.default_rng(42)
    # Build 60 scattered chains with mixed reversibility
    chains: List[CutChain] = []
    for i in range(60):
        x0, y0 = rng.uniform(-12.0, 12.0, size=2)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        length = rng.uniform(0.8, 2.5)
        x1 = x0 + length * math.cos(ang)
        y1 = y0 + length * math.sin(ang)
        pts = np.array([[x0, y0, -0.3], [x1, y1, -0.3]], dtype=np.float32)
        chains.append(CutChain(role="rough_layer", points=pts, reversible=(i % 4 != 0)))

    # Pure NN baseline
    n = len(chains)
    starts = np.array([[c.points[0, 0], c.points[0, 1]] for c in chains], dtype=np.float32)
    ends = np.array([[c.points[-1, 0], c.points[-1, 1]] for c in chains], dtype=np.float32)
    rev = np.array([c.reversible for c in chains], dtype=np.bool_)
    nn_order, nn_flips = _nn_order_numba(starts, ends, rev)
    nn_chains = [
        CutChain(
            role=chains[int(nn_order[k])].role,
            points=(chains[int(nn_order[k])].points[::-1].copy() if nn_flips[k] else chains[int(nn_order[k])].points),
            reversible=chains[int(nn_order[k])].reversible,
        )
        for k in range(n)
    ]
    nn_hop = _total_hop_xy(nn_chains)

    # Warm up Numba JIT, then time inline NN + 2-opt
    _ = _order_chains_nearest_neighbor(chains)
    t0 = time.perf_counter()
    opt_chains = _order_chains_nearest_neighbor(chains)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    opt_hop = _total_hop_xy(opt_chains)
    assert opt_hop <= nn_hop + 1e-4
    assert elapsed_ms < 100.0
    assert abs(_total_cut_len(opt_chains) - _total_cut_len(chains)) < 1e-3

    # Verify non-reversible chains kept exact start->end orientation
    nonrev_orig = {
        (round(float(c.points[0, 0]), 4), round(float(c.points[0, 1]), 4), round(float(c.points[-1, 0]), 4), round(float(c.points[-1, 1]), 4))
        for c in chains
        if not c.reversible
    }
    nonrev_opt = {
        (round(float(c.points[0, 0]), 4), round(float(c.points[0, 1]), 4), round(float(c.points[-1, 0]), 4), round(float(c.points[-1, 1]), 4))
        for c in opt_chains
        if not c.reversible
    }
    assert nonrev_orig == nonrev_opt


def test_deep_optimizer_closed_loop_seam_rotation():
    grid = _make_grid(diameter=30.0, dx=0.25)
    blank = BlankSetup(diameter=30.0, thickness=3.0, safe_z=3.0, skim_clearance=0.5)
    op = OperationParams(
        id="op_seam",
        name="Seam Test",
        strategy=StrategyType.WATERLINE_ROUGH,
        tool_id="t1",
        stepover=0.25,
        max_stepdown=0.3,
        feed_xy=600.0,
        feed_z=200.0,
    )

    # Place 6 closed circles in a row along X, each with its seam on the FAR (wrong) side
    centers = [(-10.0, 0.0), (-6.0, 0.0), (-2.0, 0.0), (2.0, 0.0), (6.0, 0.0), (10.0, 0.0)]
    chains: List[CutChain] = []
    for idx, (cx, cy) in enumerate(centers):
        # Alternate top/bottom far seams so seam rotation alone saves substantial rapid distance
        ang = math.pi * 0.5 if (idx % 2 == 0) else -math.pi * 0.5
        ch = _make_closed_circle_chain(cx, cy, radius=1.5, z=-0.3, start_angle=ang, reversible=False, pass_group=0)
        assert is_closed_loop(ch.points)
        chains.append(ch)

    orig_cut = _total_cut_len(chains)
    res = _build_synthetic_result(chains, grid, blank, op, tool_diameter=0.8)

    out = optimize_operation_result_deep(res, time_budget_s=2.0)
    assert out is not None
    assert out["saved_rapid_mm"] > 0.5
    assert out["saved_time_sec"] > 0.0
    new_res: OperationResult = out["result"]
    assert new_res.stats.rapid_distance_mm < res.stats.rapid_distance_mm
    assert abs(_total_cut_len(new_res.chains) - orig_cut) < 0.05
    # Winding direction of every non-reversible closed loop must remain CCW (positive signed area)
    for ch in new_res.chains:
        pts = ch.points
        x = pts[:, 0].astype(np.float64)
        y = pts[:, 1].astype(np.float64)
        signed_area = 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
        assert signed_area > 0.0


def test_deep_optimizer_disjoint_pocket_grouping_preserves_z_precedence():
    grid = _make_grid(diameter=34.0, dx=0.25)
    blank = BlankSetup(diameter=34.0, thickness=3.0, safe_z=3.0, skim_clearance=0.5)
    op = OperationParams(
        id="op_pockets",
        name="Multi-Island Waterline",
        strategy=StrategyType.WATERLINE_ROUGH,
        tool_id="t1",
        stepover=0.25,
        max_stepdown=0.25,
        feed_xy=600.0,
        feed_z=200.0,
    )

    # 3 spatially disjoint pockets separated by > 12 mm across 4 Z-levels
    pocket_centers = [(-9.0, -7.0), (9.0, -7.0), (0.0, 9.0)]
    z_levels = [-0.25, -0.50, -0.75, -1.00]
    chains: List[CutChain] = []
    for lvl_idx, z_val in enumerate(z_levels):
        for cx, cy in pocket_centers:
            # 2 scanline chains per pocket per Z-level
            for dy in (-0.3, 0.3):
                pts = np.array(
                    [[cx - 1.2, cy + dy, z_val], [cx + 1.2, cy + dy, z_val]],
                    dtype=np.float32,
                )
                chains.append(
                    CutChain(
                        role="rough_layer",
                        points=pts,
                        reversible=True,
                        decimate=False,
                        priority=0,
                        pass_group=lvl_idx,
                    )
                )

    orig_cut = _total_cut_len(chains)
    res = _build_synthetic_result(chains, grid, blank, op, tool_diameter=1.0)

    t0 = time.perf_counter()
    out = optimize_operation_result_deep(res, time_budget_s=2.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert out is not None
    # Eliminating cross-coin hops across 4 Z-levels saves > 80 mm of rapid travel!
    assert out["saved_rapid_mm"] > 50.0
    new_res: OperationResult = out["result"]
    assert new_res.stock_after is res.stock_after
    assert new_res.rest_thickness is res.rest_thickness
    assert abs(_total_cut_len(new_res.chains) - orig_cut) < 0.05

    # Verify strict Z-level precedence within each pocket (pass_group monotonically non-decreasing)
    def _pocket_id(ch: CutChain) -> int:
        mx = float(ch.points[:, 0].mean())
        my = float(ch.points[:, 1].mean())
        dists = [math.hypot(mx - cx, my - cy) for cx, cy in pocket_centers]
        return int(np.argmin(dists))

    last_pg_per_pocket = {}
    for ch in new_res.chains:
        pid = _pocket_id(ch)
        if pid in last_pg_per_pocket:
            assert ch.pass_group >= last_pg_per_pocket[pid], (
                f"Z-level precedence violated in pocket {pid}: {ch.pass_group} < {last_pg_per_pocket[pid]}"
            )
        last_pg_per_pocket[pid] = ch.pass_group


def test_deep_optimizer_respects_cancel_event():
    grid = _make_grid(diameter=30.0, dx=0.25)
    blank = BlankSetup(diameter=30.0, thickness=3.0, safe_z=3.0, skim_clearance=0.5)
    op = OperationParams(
        id="op_cancel",
        name="Cancel Test",
        strategy=StrategyType.WATERLINE_ROUGH,
        tool_id="t1",
        stepover=0.25,
        max_stepdown=0.3,
        feed_xy=600.0,
        feed_z=200.0,
    )
    chains = [
        _make_closed_circle_chain(float(x), 0.0, 1.0, -0.3, start_angle=math.pi * 0.5)
        for x in (-10, -6, -2, 2, 6, 10)
    ]
    res = _build_synthetic_result(chains, grid, blank, op)

    cancel = threading.Event()
    cancel.set()
    t0 = time.perf_counter()
    out = optimize_operation_result_deep(res, cancel_event=cancel, time_budget_s=2.5)
    assert out is None
    assert (time.perf_counter() - t0) < 0.2


def test_end_to_end_waterline_attaches_opt_plan_and_optimizes():
    grid = _make_grid(diameter=24.0, dx=0.2)
    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, safe_z=3.0, skim_clearance=0.5)
    # 4 distinct circular pockets recessed to -0.8 mm in a flat coin
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    target_z = np.zeros(grid.blank_mask.shape, dtype=np.float32)
    for cx, cy in [(-5.0, -5.0), (5.0, -5.0), (-5.0, 5.0), (5.0, 5.0)]:
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        target_z = np.where(dist < 2.2, np.float32(-0.8), target_z)
    current_stock = np.zeros(grid.blank_mask.shape, dtype=np.float32)

    tool = ToolDefinition(
        id="t_em",
        name="1mm End Mill",
        tool_number=1,
        tool_type=ToolType.FLAT,
        diameter=1.0,
        flute_length=6.0,
    )
    op = OperationParams(
        id="op_wl_e2e",
        name="Waterline 4-Pocket",
        strategy=StrategyType.WATERLINE_ROUGH,
        tool_id=tool.id,
        stepover=0.35,
        max_stepdown=0.25,
        feed_xy=600.0,
        feed_z=200.0,
        smart_multi_depth=True,
    )

    res = plan_operation(
        op=op,
        tool=tool,
        target_z=target_z,
        current_stock_z=current_stock,
        grid=grid,
        blank=blank,
    )
    assert res.opt_plan is not None
    assert isinstance(res.opt_plan, OptimizablePlan)
    assert any(len(g.chains) >= 4 for g in res.opt_plan.groups)

    t0 = time.perf_counter()
    out = optimize_operation_result_deep(res, time_budget_s=2.5)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert out is not None
    assert out["saved_rapid_mm"] > 0.5
    new_res: OperationResult = out["result"]
    assert new_res.move_xyz is not None and new_res.move_xyz.shape[0] > 0
    assert new_res.stats.rapid_distance_mm < res.stats.rapid_distance_mm
    assert new_res.stats.estimated_time_sec < res.stats.estimated_time_sec
    # Exact cut chain geometry length is preserved (any small cut_distance_mm delta comes only from
    # newly-unlocked gouge-free stay-down links replacing retract+rapid+plunge transitions)
    assert abs(_total_cut_len(new_res.chains) - _total_cut_len(res.chains)) < 0.05
    assert len(new_res.moves) == new_res.move_xyz.shape[0]


def test_end_to_end_smart_multi_depth_rest_detail_opt_plan():
    grid = _make_grid(diameter=24.0, dx=0.2)
    blank = BlankSetup(diameter=24.0, thickness=3.0, rim_margin=1.0, safe_z=3.0, skim_clearance=0.5)
    xx, yy = np.meshgrid(grid.xs, grid.ys)
    target_z = np.zeros(grid.blank_mask.shape, dtype=np.float32)
    for cx, cy in [(-5.0, -5.0), (5.0, -5.0), (-5.0, 5.0), (5.0, 5.0)]:
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        target_z = np.where(dist < 2.0, np.float32(-0.6), target_z)
    current_stock = np.zeros(grid.blank_mask.shape, dtype=np.float32)

    tool = ToolDefinition(
        id="t_ball",
        name="0.8mm Ball",
        tool_number=2,
        tool_type=ToolType.BALL,
        diameter=0.8,
        flute_length=4.0,
    )
    op = OperationParams(
        id="op_rest_smd",
        name="Smart Multi-Depth Rest",
        strategy=StrategyType.REST_DETAIL,
        tool_id=tool.id,
        stepover=0.25,
        max_stepdown=0.2,
        feed_xy=500.0,
        feed_z=150.0,
        smart_multi_depth=True,
        skip_finished_areas=True,
    )

    res = plan_operation(
        op=op,
        tool=tool,
        target_z=target_z,
        current_stock_z=current_stock,
        grid=grid,
        blank=blank,
    )
    assert res.opt_plan is not None
    t0 = time.perf_counter()
    out = optimize_operation_result_deep(res, time_budget_s=2.5)
    assert (time.perf_counter() - t0) < 5.0
    if out is not None:
        new_res: OperationResult = out["result"]
        assert out["saved_rapid_mm"] > 0.5
        assert new_res.stats.rapid_distance_mm < res.stats.rapid_distance_mm
        assert abs(_total_cut_len(new_res.chains) - _total_cut_len(res.chains)) < 0.05

